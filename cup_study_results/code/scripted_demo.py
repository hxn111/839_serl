"""Scripted pick-and-place policy for PandaPickPlaceCup-v0.

Watch it live:      python scripted_demo.py --view
Save a video:       python scripted_demo.py --video demo.mp4 --episodes 3
Just report stats:  python scripted_demo.py --episodes 20
Go around the cup:  python scripted_demo.py --env PandaPickPlaceCupRandCup-v0 --mode around --view
Record demos:       python scripted_demo.py --record demos.pkl --successes 20 --noise 0.01
Context demos:      python scripted_demo.py --env PandaPickPlaceCupContextPref-v0 --mode auto \
                        --record ctx_demos.pkl --successes 20 --noise 0.01
Unlabelled demos (both paths, path independent of the context; used by the study):
  python scripted_demo.py --env PandaPickPlaceCupRandCup-v0 --mode mixed \
      --record mixed_randcup_40_demos.pkl --successes 20 --noise 0.01 --seed 1000
  python scripted_demo.py --env PandaPickPlaceCupContext-v0 --mode mixed \
      --record mixed_ctx_40_demos.pkl --pref_record mixed_ctx_pref_40_demos.pkl \
      --successes 20 --noise 0.01 --seed 1000

The policy is a small state machine that moves the end-effector target
(mocap) through waypoints, using the env's own action space, so its actions
are valid training data:

  approach  above the cube, 10 cm up, gripper open
  descend   to grasp height
  grasp     close the gripper and wait for the fingers to settle
  lift      straight up to carry height (20 cm, clears the 10 cm cup)
  carry     straight line to above the plate centre, at carry height
  lower     down to just above the plate
  release   open the gripper and wait
  retreat   move up and away so the cube rests on the plate alone
"""

import time

import gym
import mujoco
import mujoco.viewer
import numpy as np
from absl import app, flags

import franka_sim  # noqa: F401  (registers the envs)
from franka_sim.envs.safety_wrappers import around_points

FLAGS = flags.FLAGS
flags.DEFINE_string("env", "PandaPickPlaceCup-v0", "Env id, e.g. PandaPickPlaceCupRandCup-v0.")
flags.DEFINE_integer("episodes", 3, "Number of episodes to run.")
flags.DEFINE_integer("seed", 0, "Seed for cube positions.")
flags.DEFINE_bool("view", False, "Show the episodes live in a MuJoCo viewer.")
flags.DEFINE_string("video", None, "Save the episodes to this .mp4 file.")
flags.DEFINE_float("noise", 0.0, "Std of Gaussian noise added to waypoints (m).")
flags.DEFINE_string("record", None, "Save successful episodes as demo transitions (.pkl).")
flags.DEFINE_integer("successes", 20, "With --record: number of successful episodes to save.")
flags.DEFINE_enum(
    "mode", "over", ["over", "around", "auto", "mixed"],
    "Carry the cube over the cup or around it; auto = follow the env's context "
    "(PandaPickPlaceCupContext*: c=1 over, c=2 around). With --record and auto, "
    "--successes is per context. mixed = both paths, --successes of each, with "
    "the context (context envs) drawn independently of the path: equal numbers "
    "of over/c=1, over/c=2, around/c=1, around/c=2, so the demos show the two "
    "ways past the cup but not which one each context wants.",
)
flags.DEFINE_string(
    "pref_record", None,
    "With --mode mixed on PandaPickPlaceCupContext-v0: also save the same "
    "episodes as played in PandaPickPlaceCupContextPref-v0 (condition a2's "
    "rewards; an over/c=2 episode ends with -1 when the cube overlaps the cup).",
)

CARRY_Z = 0.20  # Carry height of the fingertip centre (cube bottom ~18 cm).
GRASP_Z = 0.015  # Fingertip centre height when grasping the 3.5 cm cube.
MAX_ACTION = 0.3  # Max |action| per axis -> 3 cm target move per step.
REACHED = 0.01  # Waypoint reached when the fingertips are within 1 cm.
VIA_REACHED = 0.02  # Looser for pass-through points of the detour.

# "around" mode: carry low and pass the cup on a circle around its axis.
AROUND_Z = 0.06  # Fingertip height while going around (cube bottom ~4 cm,
#                  below the 10 cm cup top, so it clearly goes around).
# Over/around rule, on the cube centre's horizontal distance to the cup axis:
OVER_DIST = 0.0325  # c=1 needs min distance < cup radius (cube above the cup).
AROUND_DIST = 0.0325 + 0.0175 * np.sqrt(2)  # c=2 needs it always > this
#                                             (cube never overlaps the cup).


class ScriptedPickPlace:
    """Waypoint state machine. Call reset(obs) per episode, then act(env)."""

    def __init__(self, mode="over"):
        self.mode = mode

    def reset(self, env, rng):
        s = env.unwrapped
        cube = s._data.sensor("block_pos").data.copy()
        cup = s._data.sensor("cup_pos").data[:2].copy()
        plate = s._plate_xy.copy()
        jitter = lambda: rng.normal(0.0, FLAGS.noise, 2) if FLAGS.noise else 0.0
        # (name, xyz target or None to hold position, gripper action, wait steps)
        self.phases = [
            ("approach", np.r_[cube[:2] + jitter(), 0.10], -1.0, 0),
            ("descend", np.r_[cube[:2], GRASP_Z], -1.0, 0),
            ("grasp", None, 1.0, 12),
        ]
        if self.mode == "over":
            # Through a point right above the cup, so the cube passes over it
            # (the cup can be up to 3 cm off the straight cube->plate line).
            self.phases += [
                ("lift", np.r_[cube[:2], CARRY_Z], 1.0, 0),
                ("over", np.r_[cup + jitter(), CARRY_Z], 1.0, 0),
                ("carry", np.r_[plate + jitter(), CARRY_Z], 1.0, 0),
            ]
        else:
            self.phases += [("lift", np.r_[cube[:2], AROUND_Z], 1.0, 0)]
            for k, p in enumerate(around_points(cube[:2], cup, plate)):
                self.phases.append((f"around{k}", np.r_[p + jitter(), AROUND_Z], 1.0, 0))
            self.phases.append(("carry", np.r_[plate + jitter(), AROUND_Z], 1.0, 0))
        self.phases += [
            ("lower", np.r_[plate, 0.045], 1.0, 0),
            ("release", None, -1.0, 12),
            ("retreat", np.r_[plate, 0.15], -1.0, 0),
        ]
        self.i, self.wait, self.goal = 0, 0, None
        self._enter_phase(env)

    def _enter_phase(self, env):
        _, target, _, wait = self.phases[self.i]
        if target is not None:
            self.goal = target
        elif self.goal is None:
            self.goal = env.unwrapped._data.mocap_pos[0].copy()
        self.wait = wait

    @property
    def phase(self):
        return self.phases[self.i][0]

    def act(self, env):
        s = env.unwrapped
        _, target, grip, _ = self.phases[self.i]

        # Phase transition: waypoint reached, or hold-time elapsed.
        tcp = s._data.sensor("2f85/pinch_pos").data
        done = (
            self.wait <= 0
            and np.linalg.norm(tcp - self.goal)
            < (VIA_REACHED if self.phase.startswith(("around", "over")) else REACHED)
            if target is not None
            else self.wait <= 0
        )
        if done and self.i < len(self.phases) - 1:
            self.i += 1
            self._enter_phase(env)
            _, target, grip, _ = self.phases[self.i]
        self.wait -= 1

        # Move the mocap target toward the goal, limited per step. The action
        # is a delta on the mocap target scaled by action_scale (0.1 m).
        delta = (self.goal - s._data.mocap_pos[0]) / s._action_scale[0]
        return np.r_[np.clip(delta, -MAX_ACTION, MAX_ACTION), grip].astype(np.float32)


def side_by_side_frame(env, renderers):
    s = env.unwrapped
    front, overview, cam = renderers
    front.update_scene(s._data, camera="front")
    overview.update_scene(s._data, camera=cam)
    return np.concatenate([front.render(), overview.render()], axis=1)


def main(_):
    # Same observation format as training (async_sac_state_sim.py flattens it).
    env = gym.wrappers.FlattenObservation(gym.make(FLAGS.env))
    s = env.unwrapped
    rng = np.random.default_rng(FLAGS.seed)
    policy = ScriptedPickPlace("over" if FLAGS.mode == "mixed" else FLAGS.mode)
    modes = ["over", "around"] if FLAGS.mode in ("auto", "mixed") else [FLAGS.mode]
    is_ctx = "Context" in FLAGS.env
    # mixed: (path, context) combos to fill equally, context independent of path.
    combos = [(m, c) for m in modes for c in ((1, 2) if is_ctx else (None,))]
    per_combo = {k: 0 for k in combos}
    target_combo = FLAGS.successes * len(modes) // len(combos)
    env2 = demos2 = None
    if FLAGS.pref_record:
        assert FLAGS.mode == "mixed" and FLAGS.env == "PandaPickPlaceCupContext-v0"
        env2 = gym.wrappers.FlattenObservation(gym.make("PandaPickPlaceCupContextPref-v0"))
        demos2 = []

    frames, renderers = [], None
    if FLAGS.video:
        s._model.vis.global_.offwidth = 640
        s._model.vis.global_.offheight = 480
        cam = mujoco.MjvCamera()
        cam.lookat[:] = [0.35, 0.0, 0.05]
        cam.distance, cam.azimuth, cam.elevation = 1.3, 215, -30
        renderers = (
            mujoco.Renderer(s._model, 480, 640),
            mujoco.Renderer(s._model, 480, 640),
            cam,
        )

    viewer = mujoco.viewer.launch_passive(s._model, s._data) if FLAGS.view else None

    successes, hits, demos, n_run = 0, 0, [], 0
    per_mode = {m: 0 for m in modes}  # rule-following successes per mode
    n_episodes = 10 * FLAGS.successes * len(modes) if FLAGS.record else FLAGS.episodes
    for ep in range(n_episodes):
        if FLAGS.record and all(n >= FLAGS.successes for n in per_mode.values()):
            break
        n_run += 1
        opts, combo = None, None
        if FLAGS.mode == "mixed":
            combo = min(combos, key=lambda k: per_combo[k])
            policy.mode = combo[0]
            opts = {"context": combo[1]} if combo[1] else None
        obs, reset_info = env.reset(seed=FLAGS.seed + ep, options=opts)
        if env2 is not None:
            obs2, _ = env2.reset(seed=FLAGS.seed + ep, options=opts)
            assert np.allclose(obs, obs2), "pref env layout differs"
            episode2, done2 = [], False
        if FLAGS.mode == "auto":
            c = reset_info.get("context", 0)
            assert c in (1, 2), "--mode auto needs a PandaPickPlaceCupContext* env"
            policy.mode = "over" if c == 1 else "around"
        policy.reset(env, rng)
        ret, phase_log, episode = 0.0, [], []
        min_cup_dist = np.inf
        for t in range(10_000):
            action = policy.act(env)
            next_obs, r, term, trunc, info = env.step(action)
            ret += r
            if env2 is not None and not done2:
                nobs2, r2, term2, trunc2, _ = env2.step(action)
                episode2.append(dict(
                    observations=np.asarray(obs2, dtype=np.float32), actions=action,
                    next_observations=np.asarray(nobs2, dtype=np.float32),
                    rewards=np.asarray(r2, dtype=np.float32),
                    masks=1.0 - term2, dones=term2 or trunc2 or term or trunc,
                ))
                obs2, done2 = nobs2, term2 or trunc2
            # Same fields and dtypes as the actor sends to the learner.
            episode.append(
                dict(
                    observations=np.asarray(obs, dtype=np.float32),
                    actions=action,
                    next_observations=np.asarray(next_obs, dtype=np.float32),
                    rewards=np.asarray(r, dtype=np.float32),
                    masks=1.0 - term,
                    dones=term or trunc,
                )
            )
            obs = next_obs
            min_cup_dist = min(
                min_cup_dist,
                np.linalg.norm(
                    s._data.sensor("block_pos").data[:2] - s._data.sensor("cup_pos").data[:2]
                ),
            )
            if not phase_log or phase_log[-1][0] != policy.phase:
                phase_log.append((policy.phase, t))
            if viewer is not None:
                if not viewer.is_running():
                    return
                viewer.sync()
                time.sleep(s.control_dt)
            if renderers is not None and t % 2 == 0:  # 25 fps video
                frames.append(side_by_side_frame(env, renderers))
            if term or trunc:
                break
        path = (
            "OVER" if min_cup_dist < OVER_DIST
            else "AROUND" if min_cup_dist > AROUND_DIST
            else "neither"
        )
        follows = path == policy.mode.upper()
        if "rule_ok" in info and FLAGS.mode != "mixed":  # context env: use its own rule check
            assert info["rule_ok"] == follows or path == "neither", (info, path)
            follows = info["rule_ok"]
        good = info["success"] and not info["cup_hit"] and follows
        successes += good
        hits += info["cup_hit"]
        if FLAGS.mode == "mixed":
            if good and per_combo[combo] < target_combo:
                demos.extend(episode)
                per_combo[combo] += 1
                per_mode[policy.mode] += 1
                if env2 is not None:
                    demos2.extend(episode2)
        elif good and per_mode[policy.mode] < FLAGS.successes or (good and not FLAGS.record):
            demos.extend(episode)
            per_mode[policy.mode] += 1
        phases = " -> ".join(f"{p}@{t}" for p, t in phase_log)
        print(
            f"ep {ep} [{policy.mode}{'' if not combo or combo[1] is None else f' c={combo[1]}'}]: {'SUCCESS' if info['success'] else 'fail'}"
            f"{'  CUP HIT' if info['cup_hit'] else ''} | path {path} "
            f"(min cube-cup {min_cup_dist * 100:.1f} cm) | steps {t + 1} "
            f"| return {ret:6.1f}\n   {phases}"
        )
        if viewer is not None:
            time.sleep(1.0)

    print(f"\n{successes}/{n_run} successes, {hits} cup hits")
    if FLAGS.record:
        import pickle

        with open(FLAGS.record, "wb") as f:
            pickle.dump(demos, f)
        print(f"saved {len(demos)} transitions ({per_mode} episodes) to {FLAGS.record}")
        if FLAGS.mode == "mixed":
            print(f"   per (path, context): {per_combo}")
        if demos2 is not None:
            with open(FLAGS.pref_record, "wb") as f:
                pickle.dump(demos2, f)
            print(f"saved {len(demos2)} transitions (same episodes, a2 rewards) to {FLAGS.pref_record}")
    if FLAGS.video:
        import imageio

        imageio.mimsave(FLAGS.video, frames, fps=25)
        print(f"video saved to {FLAGS.video}")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    app.run(main)
