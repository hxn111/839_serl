"""Watch a trained policy for the cup tasks in a live MuJoCo viewer.

  python play_checkpoint.py --checkpoint_path checkpoints/a1_<date_time> --step 400000
  python play_checkpoint.py --checkpoint_path checkpoints/a1_<date_time>   # latest

Context tasks (a2 / b2 / c1 checkpoints):
  python play_checkpoint.py --env PandaPickPlaceCupContextPref-v0 --checkpoint_path ...
  Press 1 (go over the cup) or 2 (go around it) in the viewer to set the context.
  It applies immediately, also mid-episode. --context 1/2 sets the starting one.
  --safety shield / intervention plays with the safety layer (as deployed in
  b2 / c1); --safety escape plays the shield with its deadlock escape
  (condition d'); the default plays the bare policy.

Two-stage study: conditions a / d / d' are the stage-1 policy played with
--safety none / shield / escape, e.g.
  python play_checkpoint.py --checkpoint_path checkpoints/stage100/s1_s0 --safety escape --context 2
Use --seed 5000 to see the evaluation layouts.

Viewer: Tab / [ ] switch cameras, Space pauses, close the window to quit.
"""

import os

# Only take the GPU memory needed (JAX otherwise grabs 75% of it, which
# blocks training runs started while this viewer is open).
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import time

import gym
import mujoco
import mujoco.viewer
import numpy as np
from absl import app, flags
from flax.training import checkpoints

import franka_sim  # noqa: F401  (registers the envs)
from serl_launcher.utils.launcher import make_sac_agent

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "env", None,
    "Env the checkpoint was trained on. Default: picked from the checkpoint "
    "folder name (a1/b1/c0 -> RandCup, a2 -> ContextPref, b2/c1 -> Context).",
)
flags.DEFINE_string("checkpoint_path", None, "Checkpoint directory.", required=True)
flags.DEFINE_integer("step", None, "Checkpoint step (default: latest).")
flags.DEFINE_integer("episodes", 10, "Number of episodes.")
flags.DEFINE_integer("seed", 1000, "Seed of the first episode's cube position.")
flags.DEFINE_float("speed", 1.0, "Playback speed (1.0 = real time).")
flags.DEFINE_bool("front_camera", True, "Start in the third-person 'front' camera.")
flags.DEFINE_enum("context", "random", ["random", "1", "2"], "Starting context (context envs).")
flags.DEFINE_enum("safety", "none", ["none", "shield", "escape", "intervention"],
                  "Safety layer to play with. escape = context shield + deadlock escape "
                  "(condition d'; context envs only).")

CONTEXT_ENVS = ("PandaPickPlaceCupContext-v0", "PandaPickPlaceCupContextPref-v0")
ENV_BY_COND = {
    "a1": "PandaPickPlaceCupRandCup-v0", "b1": "PandaPickPlaceCupRandCup-v0",
    "c0": "PandaPickPlaceCupRandCup-v0", "a2": "PandaPickPlaceCupContextPref-v0",
    "b2": "PandaPickPlaceCupContext-v0", "c1": "PandaPickPlaceCupContext-v0",
    "c2": "PandaPickPlaceCupContext-v0",
    # two-stage study (s2b fine-tunes in ContextPref; the policy input is the same)
    "s1": "PandaPickPlaceCupContext-v0", "s2b": "PandaPickPlaceCupContextPref-v0",
    "s2c": "PandaPickPlaceCupContext-v0", "s2c1": "PandaPickPlaceCupContext-v0",
    "s2s": "PandaPickPlaceCupContext-v0",
}
NAMES = {1: "1 = OVER the cup", 2: "2 = AROUND the cup"}


def main(_):
    if FLAGS.env is None:
        cond = os.path.basename(os.path.normpath(FLAGS.checkpoint_path)).split("_")[0]
        if cond not in ENV_BY_COND:
            raise SystemExit(f"can't tell the env from '{FLAGS.checkpoint_path}'; pass --env")
        FLAGS.env = ENV_BY_COND[cond]
        print(f"env: {FLAGS.env} (from checkpoint name '{cond}')")
    is_ctx = FLAGS.env in CONTEXT_ENVS
    env = gym.wrappers.FlattenObservation(gym.make(FLAGS.env))
    s = env.unwrapped
    if FLAGS.safety != "none":
        from franka_sim.envs import safety_wrappers as sw

        if FLAGS.safety == "shield":
            env = (sw.ContextShieldWrapper if is_ctx else sw.CupShieldWrapper)(env)
        elif FLAGS.safety == "escape":
            if not is_ctx:
                raise SystemExit("--safety escape needs a context env")
            env = sw.ContextShieldEscapeWrapper(env)
        else:
            env = (sw.ContextInterventionWrapper if is_ctx else sw.CupInterventionWrapper)(env)

    agent = make_sac_agent(
        seed=0,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
    )
    path = os.path.abspath(FLAGS.checkpoint_path)
    state = checkpoints.restore_checkpoint(path, agent.state, step=FLAGS.step)
    agent = agent.replace(state=state)
    want = env.observation_space.shape[0]
    got = np.shape(state.params["modules_actor"]["network"]["Dense_0"]["kernel"])[0]
    if got != want:
        raise SystemExit(
            f"checkpoint expects {got}-dim observations but {FLAGS.env} gives {want}: "
            "wrong --env for this checkpoint (context envs have 18, RandCup 16).")
    print(f"loaded step {FLAGS.step or checkpoints.latest_checkpoint(path)}")

    # Keys 1 / 2 set the context. (The viewer also uses number keys to show /
    # hide geom groups; that is undone every frame below.)
    pressed = []

    def key_callback(keycode):
        if keycode in (ord("1"), ord("2")):
            pressed.append(keycode - ord("0"))

    viewer = mujoco.viewer.launch_passive(
        s._model, s._data, key_callback=key_callback if is_ctx else None
    )
    geomgroup = viewer.opt.geomgroup.copy()
    if FLAGS.front_camera:
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FIXED
        viewer.cam.fixedcamid = s._model.camera("front").id
    if is_ctx:
        print("Press 1 (over) or 2 (around) in the viewer to set the context.")

    context = None if FLAGS.context == "random" else int(FLAGS.context)
    successes = hits = rule_ok = 0
    for ep in range(FLAGS.episodes):
        opts = {"context": context} if (is_ctx and context) else None
        obs, info = env.reset(seed=FLAGS.seed + ep, options=opts)
        if is_ctx:
            print(f"ep {ep}: context {NAMES[s._context]}")
        ret, first_success = 0.0, None
        for t in range(200):
            if not viewer.is_running():
                return
            while pressed:
                context = pressed.pop(0)
                s.set_context(context)
                obs = gym.spaces.flatten(s.observation_space, s._compute_observation())
                print(f"   -> context set to {NAMES[context]} (step {t})")
            action = np.asarray(agent.sample_actions(observations=obs, argmax=True))
            obs, r, term, trunc, info = env.step(action)
            ret += r
            if info["success"] and first_success is None:
                first_success = t
            with viewer.lock():
                viewer.opt.geomgroup[:] = geomgroup
            viewer.sync()
            time.sleep(s.control_dt / FLAGS.speed)
            if term or trunc:
                break
        successes += info["success"]
        hits += info["cup_hit"]
        line = (
            f"ep {ep}: {'SUCCESS' if info['success'] else 'fail'}"
            f"{'  CUP HIT' if info['cup_hit'] else ''} | return {ret:6.1f}"
            f" | placed at step {first_success}"
        )
        if is_ctx:
            rule_ok += info["rule_ok"]
            path = "passed OVER" if info["passed_over"] else (
                "went AROUND" if not info["rule_broken"] else "was above the cup")
            line += f" | cube {path} -> rule for c={info['context']} {'OK' if info['rule_ok'] else 'BROKEN'}"
        print(line)
        time.sleep(1.0)

    print(f"\n{successes}/{FLAGS.episodes} placed, {hits} cup hits"
          + (f", {rule_ok}/{FLAGS.episodes} followed the context rule" if is_ctx else ""))
    viewer.close()


if __name__ == "__main__":
    app.run(main)
