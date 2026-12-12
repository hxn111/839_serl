#!/usr/bin/env python3

import time
from functools import partial

import gym
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints

from agentlace.data.data_store import QueuedDataStore
from agentlace.trainer import TrainerClient, TrainerServer
from serl_launcher.utils.launcher import (
    make_sac_agent,
    make_trainer_config,
    make_wandb_logger,
    make_replay_buffer,
)

from gym.wrappers.record_episode_statistics import RecordEpisodeStatistics
from serl_launcher.agents.continuous.sac import SACAgent
from serl_launcher.common.evaluation import evaluate
from serl_launcher.utils.timer_utils import Timer

import franka_sim

FLAGS = flags.FLAGS

flags.DEFINE_string("env", "HalfCheetah-v4", "Name of environment.")
flags.DEFINE_string("agent", "sac", "Name of agent.")
flags.DEFINE_string("exp_name", None, "Name of the experiment for wandb logging.")
flags.DEFINE_integer("max_traj_length", 100, "Maximum length of trajectory.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_bool("save_model", False, "Whether to save model.")
flags.DEFINE_integer("batch_size", 256, "Batch size.")
flags.DEFINE_integer("critic_actor_ratio", 8, "critic to actor update ratio.")

flags.DEFINE_integer("max_steps", 1000000, "Maximum number of training steps.")
flags.DEFINE_integer("replay_buffer_capacity", 1000000, "Replay buffer capacity.")

flags.DEFINE_integer("random_steps", 300, "Sample random actions for this many steps.")
flags.DEFINE_integer("training_starts", 300, "Training starts after this step.")
flags.DEFINE_integer("steps_per_update", 30, "Number of steps per update the server.")

flags.DEFINE_integer("log_period", 10, "Logging period.")
flags.DEFINE_float(
    "takeover_penalty", None,
    "Intervention only (condition c2). When the human takes over, also store "
    "the policy's overridden action as a terminal transition with this "
    "reward, so the critic learns that actions which trigger a takeover are "
    "bad. Off by default.",
)
flags.DEFINE_float(
    "lockstep_utd", None,
    "Fix the learner-update to env-step ratio (e.g. 1.0) instead of letting "
    "learner and actor run at whatever speed the machine allows: the learner "
    "waits for data and the actor waits for the learner. Makes runs "
    "comparable under any machine load (used by sweep.py). Pass the same "
    "value and --training_starts to the learner and the actor.",
)
flags.DEFINE_integer("eval_period", 2000, "Evaluation period.")
flags.DEFINE_integer("eval_n_trajs", 5, "Number of trajectories for evaluation.")

# flag to indicate if this is a leaner or a actor
flags.DEFINE_boolean("learner", False, "Is this a learner or a trainer.")
flags.DEFINE_boolean("actor", False, "Is this a learner or a trainer.")
flags.DEFINE_boolean("render", False, "Render the environment.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_integer("checkpoint_period", 0, "Period to save checkpoints.")
flags.DEFINE_string("checkpoint_path", None, "Path to save checkpoints.")

flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging

flags.DEFINE_string("log_rlds_path", None, "Path to save RLDS logs.")
flags.DEFINE_string("preload_rlds_path", None, "Path to preload RLDS data.")
flags.DEFINE_string(
    "demo_path", None, "Demo transitions (.pkl). Enables RLPD 50/50 demo/online sampling."
)
flags.DEFINE_enum(
    "safety", "none", ["none", "shield", "intervention"],
    "Safety layer around the cup (PandaPickPlaceCup* envs): none = penalty only.",
)
flags.DEFINE_float(
    "safety_penalty", 0.0,
    "Extra reward added when the shield modifies an action / an intervention starts (e.g. -0.1).",
)
flags.DEFINE_integer(
    "intervention_delay", 0, "Policy steps between the trigger and the human taking over."
)
flags.DEFINE_string(
    "init_checkpoint", None,
    "Start from this checkpoint directory (latest step in it) instead of a "
    "fresh agent: weights, target critic, optimizer state and temperature. "
    "The online buffer still starts empty. Used for stage 2 (fine-tuning a "
    "stage-1 policy); pass it to both the learner and the actor.",
)
flags.DEFINE_integer(
    "port", 5488,
    "Learner<->actor port (also uses port+1). Give each concurrent run its own, e.g. 5488, 5498.",
)


# State-based envs with dict observations that need flattening.
STATE_ENVS = (
    "PandaPickCube-v0",
    "PandaPickPlaceCup-v0",
    "PandaPickPlaceCupRandCup-v0",
    "PandaPickPlaceCupContext-v0",
    "PandaPickPlaceCupContextPref-v0",
)
CONTEXT_ENVS = ("PandaPickPlaceCupContext-v0", "PandaPickPlaceCupContextPref-v0")


def wrap_safety(env, safety):
    from franka_sim.envs.safety_wrappers import (
        ContextInterventionWrapper,
        ContextShieldWrapper,
        CupInterventionWrapper,
        CupShieldWrapper,
    )

    # On context tasks the layers also enforce the context (b2 / c1).
    ctx = FLAGS.env in CONTEXT_ENVS
    if safety == "shield":
        cls = ContextShieldWrapper if ctx else CupShieldWrapper
        return cls(env, penalty=FLAGS.safety_penalty)
    if safety == "intervention":
        cls = ContextInterventionWrapper if ctx else CupInterventionWrapper
        return cls(env, delay=FLAGS.intervention_delay, penalty=FLAGS.safety_penalty)
    return env


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


##############################################################################


def actor(agent: SACAgent, data_store, env, sampling_rng, intvn_data_store=None):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    client = TrainerClient(
        "actor_env",
        FLAGS.ip,
        make_trainer_config(FLAGS.port, FLAGS.port + 1),
        data_stores={"actor_env": data_store, "actor_env_intvn": intvn_data_store}
        if intvn_data_store is not None
        else {"actor_env": data_store},
        wait_for_server=True,
    )

    # Function to update the agent with new params
    def update_params(params):
        nonlocal agent
        agent = agent.replace(state=agent.state.replace(params=params))

    client.recv_network_callback(update_params)

    # Eval envs, logged as "eval/..." (with the safety layer, as deployed) and
    # "eval_raw/..." (bare policy, only when a layer is used). Context tasks
    # are evaluated per context: "eval_c1/...", "eval_c2/...".
    contexts = [1, 2] if FLAGS.env in CONTEXT_ENVS else [None]
    eval_envs = {}
    for c in contexts:
        base = gym.make(FLAGS.env, context=c) if c else gym.make(FLAGS.env)
        if FLAGS.env in STATE_ENVS:
            base = gym.wrappers.FlattenObservation(base)
        suffix = f"_c{c}" if c else ""
        eval_envs["eval" + suffix] = RecordEpisodeStatistics(
            wrap_safety(base, FLAGS.safety)
        )
        if FLAGS.safety != "none":
            eval_envs["eval_raw" + suffix] = RecordEpisodeStatistics(base)

    # Seed the env layouts (cube / cup positions) and the random-action phase,
    # so --seed changes them. Eval uses its own layout stream.
    obs, _ = env.reset(seed=FLAGS.seed)
    env.action_space.seed(FLAGS.seed)
    for e in eval_envs.values():
        e.reset(seed=FLAGS.seed + 100_000)
    done = False

    # Training-time safety stats (every episode, not just eval).
    train_episodes = train_hits = train_successes = 0
    train_shield_steps = train_interventions = train_intervened_steps = 0
    ctx_stats = {c: {"episodes": 0, "pref_successes": 0, "rule_broken": 0} for c in (1, 2)}

    # training loop
    timer = Timer()
    running_return = 0.0
    for step in tqdm.tqdm(range(FLAGS.max_steps), dynamic_ncols=True):
        timer.tick("total")

        with timer.context("sample_actions"):
            if step < FLAGS.random_steps:
                actions = env.action_space.sample()
            else:
                sampling_rng, key = jax.random.split(sampling_rng)
                actions = agent.sample_actions(
                    observations=jax.device_put(obs),
                    seed=key,
                    deterministic=False,
                )
                actions = np.asarray(jax.device_get(actions))

        # Step environment
        with timer.context("step_env"):

            next_obs, reward, done, truncated, info = env.step(actions)
            next_obs = np.asarray(next_obs, dtype=np.float32)
            reward = np.asarray(reward, dtype=np.float32)

            running_return += reward

            # Store what was actually executed (the safety layer may have
            # changed the policy's action).
            transition = dict(
                observations=obs,
                actions=info.get("executed_action", actions),
                next_observations=next_obs,
                rewards=reward,
                masks=1.0 - done,
                dones=done or truncated,
            )
            data_store.insert(transition)
            # HIL-SERL: human (intervention) steps also go to the demo buffer.
            if info.get("intervened", False) and intvn_data_store is not None:
                intvn_data_store.insert(transition)
            # c2: the action the human overrode is otherwise never stored, so
            # the critic would never learn it was bad. Store it once, as a
            # terminal transition with the penalty (online buffer only).
            if FLAGS.takeover_penalty is not None and "policy_action" in info:
                data_store.insert(
                    dict(
                        observations=obs,
                        actions=info["policy_action"],
                        next_observations=next_obs,
                        rewards=np.float32(FLAGS.takeover_penalty),
                        masks=0.0,
                        dones=True,
                    )
                )
            train_shield_steps += int(info.get("shield_active", False))
            train_interventions += int(info.get("intervention_started", False))
            train_intervened_steps += int(info.get("intervened", False))

            obs = next_obs
            if done or truncated:
                train_episodes += 1
                train_hits += int(info.get("cup_hit", False))
                train_successes += int(info.get("success", False))
                if "cup_hit" in info:
                    extra = {}
                    if "context" in info:
                        cs = ctx_stats[info["context"]]
                        cs["episodes"] += 1
                        cs["pref_successes"] += int(info["pref_success"])
                        cs["rule_broken"] += int(info["rule_broken"])
                        for c, cs in ctx_stats.items():
                            extra[f"c{c}_cum_pref_successes"] = cs["pref_successes"]
                            extra[f"c{c}_cum_rule_broken"] = cs["rule_broken"]
                            extra[f"c{c}_episodes"] = cs["episodes"]
                        extra["episode_pref_success"] = int(info["pref_success"])
                    client.request(
                        "send-stats",
                        {
                            "train": {
                                **extra,
                                "episodes": train_episodes,
                                "env_steps": step + 1,
                                "episode_return": float(running_return),
                                "episode_cup_hit": int(info["cup_hit"]),
                                "episode_success": int(info["success"]),
                                "cum_cup_hits": train_hits,
                                "cum_successes": train_successes,
                                "hit_rate": train_hits / train_episodes,
                                "cum_shield_steps": train_shield_steps,
                                "cum_interventions": train_interventions,
                                "cum_intervened_steps": train_intervened_steps,
                            }
                        },
                    )
                running_return = 0.0
                obs, _ = env.reset()

        if FLAGS.render:
            env.render()

        if step % FLAGS.steps_per_update == 0:
            client.update()

        # Lockstep: don't get more than `slack` env steps ahead of the learner.
        if FLAGS.lockstep_utd and step > FLAGS.training_starts and step % 50 == 0:
            slack = 500
            while True:
                resp = client.request("send-stats", {})
                if not resp or "update_steps" not in resp:
                    break  # learner gone / not answering: don't block
                if step - FLAGS.training_starts <= resp["update_steps"] / FLAGS.lockstep_utd + slack:
                    break
                client.update()
                time.sleep(0.02)

        if step % FLAGS.eval_period == 0:
            stats = {}
            with timer.context("eval"):
                for name, e in eval_envs.items():
                    stats[name] = evaluate(
                        policy_fn=partial(agent.sample_actions, argmax=True),
                        env=e,
                        num_episodes=FLAGS.eval_n_trajs,
                    )
            client.request("send-stats", stats)

        timer.tock("total")

        if step % FLAGS.log_period == 0:
            stats = {"timer": timer.get_average_times()}
            client.request("send-stats", stats)

    # Send the last transitions (otherwise the learner, in lockstep, waits for them).
    client.update()
    print_green("actor done")


##############################################################################


def mix_batches(online, demo, n_minibatches):
    """Interleave so each of the n_minibatches used by update_high_utd is half
    online and half demo (plain concatenation would make some minibatches
    all-demo and the rest all-online)."""

    def mix(a, b):
        a = a.reshape(n_minibatches, -1, *a.shape[1:])
        b = b.reshape(n_minibatches, -1, *b.shape[1:])
        m = jnp.concatenate([a, b], axis=1)
        return m.reshape(-1, *m.shape[2:])

    return jax.tree.map(mix, online, demo)


def learner(
    rng,
    agent: SACAgent,
    replay_buffer,
    replay_iterator,
    demo_iterator=None,
    demo_buffer=None,
    env_for_buffers=None,
):
    """
    The learner loop, which runs when "--learner" is set to True.
    """
    # set up wandb and logging
    wandb_logger = make_wandb_logger(
        project="serl_dev",
        description=FLAGS.exp_name or FLAGS.env,
        debug=FLAGS.debug,
    )

    # To track the step in the training loop
    update_steps = 0

    def stats_callback(type: str, payload: dict) -> dict:
        """Callback for when server receives stats request."""
        assert type == "send-stats", f"Invalid request type: {type}"
        if wandb_logger is not None and payload:
            wandb_logger.log(payload, step=update_steps)
        # The actor uses this to stay in lockstep (--lockstep_utd).
        return {"update_steps": update_steps}

    # Create server
    server = TrainerServer(
        make_trainer_config(FLAGS.port, FLAGS.port + 1), request_callback=stats_callback
    )
    server.register_data_store("actor_env", replay_buffer)
    if FLAGS.safety == "intervention":
        # Without demos there is no demo buffer; intervention steps then only
        # go to the online buffer (the actor sends them there too).
        server.register_data_store(
            "actor_env_intvn",
            demo_buffer
            if demo_buffer is not None
            else make_replay_buffer(env_for_buffers, capacity=1, type="replay_buffer"),
        )
    server.start(threaded=True)

    # Loop to wait until replay_buffer is filled
    pbar = tqdm.tqdm(
        total=FLAGS.training_starts,
        initial=len(replay_buffer),
        desc="Filling up replay buffer",
        position=0,
        leave=True,
    )
    while len(replay_buffer) < FLAGS.training_starts:
        pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
        time.sleep(1)
    pbar.update(len(replay_buffer) - pbar.n)  # Update progress bar
    pbar.close()

    # send the initial network to the actor
    server.publish_network(agent.state.params)
    print_green("sent initial network to actor")

    # wait till the replay buffer is filled with enough data
    timer = Timer()

    # show replay buffer progress bar during training
    pbar = tqdm.tqdm(
        total=FLAGS.replay_buffer_capacity,
        initial=len(replay_buffer),
        desc="replay buffer",
    )

    for step in tqdm.tqdm(range(FLAGS.max_steps), dynamic_ncols=True, desc="learner"):
        # Lockstep: at most lockstep_utd updates per env step collected.
        if FLAGS.lockstep_utd:
            waited_since, n = time.time(), len(replay_buffer)
            while update_steps >= FLAGS.lockstep_utd * (len(replay_buffer) - FLAGS.training_starts):
                time.sleep(0.005)
                if len(replay_buffer) != n:
                    waited_since, n = time.time(), len(replay_buffer)
                elif time.time() - waited_since > 300:
                    break  # actor finished or died: stop
            else:
                waited_since = None
            if waited_since is not None:
                print_green("no new data from the actor for 5 min; stopping")
                break

        # Train the networks
        with timer.context("sample_replay_buffer"):
            batch = next(replay_iterator)
            if demo_iterator is not None:
                batch = mix_batches(
                    batch, next(demo_iterator), FLAGS.critic_actor_ratio
                )

        with timer.context("train"):
            agent, update_info = agent.update_high_utd(batch, utd_ratio=FLAGS.critic_actor_ratio)
            agent = jax.block_until_ready(agent)

            # publish the updated network
            server.publish_network(agent.state.params)

        if update_steps % FLAGS.log_period == 0 and wandb_logger:
            wandb_logger.log(update_info, step=update_steps)
            wandb_logger.log({"timer": timer.get_average_times()}, step=update_steps)
            if demo_buffer is not None:
                wandb_logger.log(
                    {"buffers": {"online": len(replay_buffer), "demo": len(demo_buffer)}},
                    step=update_steps,
                )

        if FLAGS.checkpoint_period and update_steps % FLAGS.checkpoint_period == 0:
            assert FLAGS.checkpoint_path is not None
            checkpoints.save_checkpoint(
                FLAGS.checkpoint_path, agent.state, step=update_steps, keep=20
            )

        pbar.update(len(replay_buffer) - pbar.n)  # update replay buffer bar
        if demo_buffer is not None and update_steps % 5000 == 0:
            print_green(f"buffers: online {len(replay_buffer)}, demo {len(demo_buffer)}")
        update_steps += 1

    # Final checkpoint (max_steps is usually not a multiple of the period).
    if FLAGS.checkpoint_path is not None:
        checkpoints.save_checkpoint(
            FLAGS.checkpoint_path, agent.state, step=update_steps, keep=20, overwrite=True
        )
    print_green(f"learner done: {update_steps} updates")


##############################################################################


def main(_):
    devices = jax.local_devices()
    num_devices = len(devices)
    sharding = jax.sharding.PositionalSharding(devices)
    assert FLAGS.batch_size % num_devices == 0

    # seed
    rng = jax.random.PRNGKey(FLAGS.seed)

    # create env and load dataset
    if FLAGS.render:
        env = gym.make(FLAGS.env, render_mode="human")
    else:
        env = gym.make(FLAGS.env)

    if FLAGS.env in STATE_ENVS:
        env = gym.wrappers.FlattenObservation(env)

    rng, sampling_rng = jax.random.split(rng)
    agent: SACAgent = make_sac_agent(
        seed=FLAGS.seed,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
    )

    if FLAGS.init_checkpoint:
        import os

        path = os.path.abspath(FLAGS.init_checkpoint)
        step = checkpoints.latest_checkpoint(path)
        assert step is not None, f"no checkpoint in {path}"
        n_in = agent.state.params["modules_actor"]["network"]["Dense_0"]["kernel"].shape[0]
        state = checkpoints.restore_checkpoint(path, agent.state)
        n_ck = state.params["modules_actor"]["network"]["Dense_0"]["kernel"].shape[0]
        assert n_ck == n_in, f"{path} expects {n_ck}-dim observations, {FLAGS.env} has {n_in}"
        agent = agent.replace(state=state)
        print_green(f"initialised from {step}")

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    agent: SACAgent = jax.device_put(
        jax.tree.map(jnp.array, agent), sharding.replicate()
    )

    if FLAGS.learner:
        sampling_rng = jax.device_put(sampling_rng, device=sharding.replicate())
        replay_buffer = make_replay_buffer(
            env,
            capacity=FLAGS.replay_buffer_capacity,
            rlds_logger_path=FLAGS.log_rlds_path,
            type="replay_buffer",
            preload_rlds_path=FLAGS.preload_rlds_path,
        )
        # With demos, half of every batch comes from each buffer (RLPD).
        total_batch = FLAGS.batch_size * FLAGS.critic_actor_ratio
        online_batch = total_batch // 2 if FLAGS.demo_path else total_batch
        replay_iterator = replay_buffer.get_iterator(
            sample_args={"batch_size": online_batch},
            device=sharding.replicate(),
        )

        demo_iterator = demo_buffer = None
        if FLAGS.demo_path:
            import pickle

            with open(FLAGS.demo_path, "rb") as f:
                demos = pickle.load(f)
            # Interventions are appended to the demo buffer, so leave room.
            capacity = len(demos)
            if FLAGS.safety == "intervention":
                capacity += FLAGS.replay_buffer_capacity
            demo_buffer = make_replay_buffer(env, capacity=capacity, type="replay_buffer")
            for transition in demos:
                demo_buffer.insert(transition)
            demo_iterator = demo_buffer.get_iterator(
                sample_args={"batch_size": total_batch - online_batch},
                device=sharding.replicate(),
            )
            print_green(f"loaded {len(demo_buffer)} demo transitions from {FLAGS.demo_path}")

        # learner loop
        print_green("starting learner loop")
        learner(
            sampling_rng,
            agent,
            replay_buffer,
            replay_iterator=replay_iterator,
            demo_iterator=demo_iterator,
            demo_buffer=demo_buffer,
            env_for_buffers=env,
        )

    elif FLAGS.actor:
        sampling_rng = jax.device_put(sampling_rng, sharding.replicate())
        data_store = QueuedDataStore(2000)  # the queue size on the actor
        intvn_data_store = (
            QueuedDataStore(2000) if FLAGS.safety == "intervention" else None
        )

        # actor loop
        print_green(f"starting actor loop (safety: {FLAGS.safety})")
        actor(
            agent, data_store, wrap_safety(env, FLAGS.safety), sampling_rng,
            intvn_data_store=intvn_data_store,
        )

    else:
        raise NotImplementedError("Must be either a learner or an actor")


if __name__ == "__main__":
    app.run(main)
