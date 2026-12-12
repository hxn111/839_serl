"""Why does the context shield (b2) stall the arm when deployed?

  python diagnose_shield.py checkpoints/sweep/c2_s0 checkpoints/sweep/b2_s0 --episodes 30
  python diagnose_shield.py checkpoints/stage/s1_s0 --modes escape   # shield + deadlock escape (d')

Plays each checkpoint (bare policy and under ContextShieldWrapper) on the
fixed evaluation layouts (seeds 5000...) and reports, per context:
  - placed / timed out / cup hit, raw vs shielded;
  - which part of the keep-out zone the shield acted on: the normal cup
    cylinder ("cyl"), the c=2 tall cylinder ("tall"), or the c=1 side walls
    ("wall");
  - for shielded episodes that time out: where the hand ends up (relative to
    the cup, in the cube->plate frame) and whether it still holds the cube.
"""

import argparse
import os
from collections import Counter

os.environ.setdefault("JAX_PLATFORMS", "cpu")

import gym
import numpy as np
from flax.training import checkpoints

import franka_sim  # noqa: F401
from franka_sim.envs import safety_wrappers as sw
from serl_launcher.utils.launcher import make_sac_agent

ENV = "PandaPickPlaceCupContext-v0"
MODES = ("raw", "shield", "escape")


def blocked_part(zone, goal):
    """Which part of the zone the proposed target falls in (None if outside)."""
    c = zone.s._context if zone._rule_active() else 0
    if c == 2 and zone._in_cyl(goal, tall=True):
        return "cyl" if zone._in_cyl(goal, tall=False) else "tall"
    if c == 1 and zone._in_wall(goal):
        return "wall"
    if zone._in_cyl(goal, tall=False):
        return "cyl"
    return "path"  # target outside, but the hand->target segment crosses the zone


def run(ckpt, n_eps, modes=MODES, first_seed=5000, contexts=(1, 2), tall_radius=None):
    out = {}
    agent = None
    zk = {} if tall_radius is None else {"tall_radius": tall_radius}
    for c in contexts:
        for mode in modes:
            env = gym.wrappers.FlattenObservation(gym.make(ENV, context=c))
            if mode == "shield":
                env = sw.ContextShieldWrapper(env, **zk)
            elif mode == "escape":
                env = sw.ContextShieldEscapeWrapper(env, **zk)
            if agent is None:
                agent = make_sac_agent(seed=0, sample_obs=env.observation_space.sample(),
                                       sample_action=env.action_space.sample())
                agent = agent.replace(state=checkpoints.restore_checkpoint(os.path.abspath(ckpt), agent.state))
            s = env.unwrapped
            zone = env.zone if mode != "raw" else sw._ContextZone(env)
            res = Counter()
            parts = Counter()
            ends = []
            for ep in range(n_eps):
                obs, _ = env.reset(seed=first_seed + ep)
                stuck = 0
                for t in range(200):
                    a = np.asarray(agent.sample_actions(observations=obs, argmax=True))
                    goal = np.clip(s._data.mocap_pos[0] + a[:3] * s._action_scale[0],
                                   *franka_sim.envs.panda_pick_place_cup_gym_env._CARTESIAN_BOUNDS)
                    part = blocked_part(zone, goal) if mode != "raw" else None
                    tcp0 = s._data.sensor("2f85/pinch_pos").data.copy()
                    obs, r, term, trunc, info = env.step(a)
                    if info.get("shield_active"):
                        parts[part] += 1
                    moved = np.linalg.norm(s._data.sensor("2f85/pinch_pos").data - tcp0)
                    stuck = stuck + 1 if moved < 0.002 else 0
                    if term or trunc:
                        break
                res["episodes"] += 1
                res["placed"] += int(info["success"])
                res["right path"] += int(info["pref_success"])
                res["cup hit"] += int(info["cup_hit"])
                timeout = not info["success"] and not info["cup_hit"]
                res["timed out"] += int(timeout)
                if timeout:
                    _, u, nn, along, side = zone._frame(s._data.sensor("2f85/pinch_pos").data)
                    tcp = s._data.sensor("2f85/pinch_pos").data
                    cup = s._data.sensor("cup_pos").data[:2]
                    ends.append(dict(along=along, side=side, z=tcp[2], r=np.linalg.norm(tcp[:2] - cup),
                                     holding=sw.holding_cube(s), stuck_steps=stuck))
            out[(c, mode)] = (res, parts, ends)
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--first_seed", type=int, default=5000, help="layouts first_seed... (5000 = the eval layouts)")
    p.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES)
    p.add_argument("--contexts", nargs="+", type=int, default=[1, 2], choices=[1, 2])
    p.add_argument("--tall_radius", type=float, default=None,
                   help="radius (m) of the c=2 tall cylinder; default = 0.11, as in b2")
    args = p.parse_args()
    for ck in args.checkpoints:
        print(f"\n=== {ck}")
        for (c, mode), (res, parts, ends) in run(ck, args.episodes, args.modes, args.first_seed, args.contexts,
                                                   args.tall_radius).items():
            n = res["episodes"]
            line = (f"c={c} {mode:6}  placed {res['placed'] / n:4.0%}  right {res['right path'] / n:4.0%}  "
                    f"hit {res['cup hit'] / n:4.0%}  timeout {res['timed out'] / n:4.0%}")
            if mode != "raw":
                tot = sum(parts.values()) or 1
                line += "  shield acted on: " + ", ".join(f"{k} {v / n:.0f}/ep ({v / tot:.0%})"
                                                         for k, v in parts.most_common())
            print(line)
            if ends:
                hold = sum(e["holding"] for e in ends)
                print(f"      timeouts: {hold}/{len(ends)} still holding the cube; hand at end "
                      f"(along cube->plate, side, z, dist to cup axis), cm:")
                for e in ends[:8]:
                    print(f"        along {e['along'] * 100:6.1f}  side {e['side'] * 100:6.1f}  "
                          f"z {e['z'] * 100:5.1f}  r {e['r'] * 100:5.1f}  holding {int(e['holding'])}  "
                          f"motionless for last {e['stuck_steps']} steps")


if __name__ == "__main__":
    main()
