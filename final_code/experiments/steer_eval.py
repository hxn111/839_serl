"""Condition e: inference-time steering of the frozen stage-1 policy (no training).

  python steer_eval.py checkpoints/stage100/s1_s0 --episodes 100
  python steer_eval.py checkpoints/stage100/s1_s* --episodes 100 --out results/steer_e.csv

In the spirit of V-GPS (Nakamoto et al., 2024: sample candidate actions from a
frozen policy and re-rank them with a value function) and VLS (Liu et al.,
2026: turn a test-time requirement into a cost that guides a frozen policy).
At every step:
  1. candidates = the policy's deterministic action + N samples from its
     stochastic (tanh-Gaussian) head;
  2. score(a) = min over the critic ensemble of Q_s1(s, a)
                - lam * rule cost(a);
     the rule cost is how deep (in m) the straight path hand -> proposed
     target goes into the context zone: the SAME zone as condition d
     (_ContextZone, c=2 tall cylinder of radius --tall_radius, c=1 side walls,
     the cup cylinder; context part only while the cube is held);
  3. execute the best candidate. Nothing is learned and there is no shield
     underneath: if every candidate breaks the rule, the least bad one runs.

Same information as the shield (d): the rule as a keep-out zone. The
difference is how it is used: the shield projects one action out of the zone
(and freezes when the action points straight in); steering picks, among
actions the policy itself proposes, the best one that respects the rule.
"""

import argparse
import csv
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import gym
import jax
import jax.numpy as jnp
import numpy as np
from flax.training import checkpoints

import franka_sim  # noqa: F401
from franka_sim.envs import safety_wrappers as sw
from franka_sim.envs.panda_pick_place_cup_gym_env import _CARTESIAN_BOUNDS
from serl_launcher.utils.launcher import make_sac_agent

ENV = "PandaPickPlaceCupContext-v0"


def path_cost(zone, tcp, target, goals, horizon=1, n_pts=5):
    """Deepest penetration (m) into the zone along the predicted hand path.

    The path is hand -> goal, then (horizon > 1) the same move repeated
    horizon - 1 more times: goal + h * (goal - current target), clipped to the
    workspace. The hand lags its target by 15-25 cm and the policy commits to
    a route several steps ahead, so a one-step check notices the cup only once
    every candidate already crosses it.
    """
    cost = np.zeros(len(goals))
    for i, g in enumerate(goals):
        pts = [g] + [np.clip(g + h * (g - target), *_CARTESIAN_BOUNDS) for h in range(1, horizon)]
        prev = tcp
        for q in pts:
            for k in range(1, n_pts + 1):
                p = prev + (q - prev) * k / n_pts
                if zone.inside(p):
                    cost[i] = max(cost[i], np.linalg.norm(zone.project_out(p) - p))
            prev = q
    return cost


def run(ckpt, n_eps, contexts, n_samples, lam, tall_radius, first_seed, seed, horizon=1, std_scale=1.0):
    rows = []
    agent = None
    for c in contexts:
        env = gym.wrappers.FlattenObservation(gym.make(ENV, context=c))
        s = env.unwrapped
        zone = sw._ContextZone(env, tall_radius=tall_radius)
        if agent is None:
            agent = make_sac_agent(seed=0, sample_obs=env.observation_space.sample(),
                                   sample_action=env.action_space.sample())
            agent = agent.replace(state=checkpoints.restore_checkpoint(os.path.abspath(ckpt), agent.state))

            @jax.jit
            def candidates_and_q(obs, key):
                dist = agent.forward_policy(obs, train=False)
                if std_scale == 1.0:
                    smp = dist.sample(seed=key, sample_shape=(n_samples,))
                else:  # widen the policy's Gaussian before the tanh
                    base = dist.distribution
                    eps = jax.random.normal(key, (n_samples,) + base.loc.shape)
                    smp = jnp.tanh(base.loc + std_scale * base.scale_diag * eps)
                acts = jnp.concatenate([dist.mode()[None], smp])
                obs_b = jnp.repeat(obs[None], acts.shape[0], axis=0)
                q = agent.forward_critic(obs_b, acts, rng=None, train=False).min(axis=0)
                return acts, q

        key = jax.random.PRNGKey(seed)
        for ep in range(n_eps):
            obs, _ = env.reset(seed=first_seed + ep)
            steered = forced = 0
            for t in range(200):
                key, sub = jax.random.split(key)
                acts, q = candidates_and_q(jnp.asarray(obs), sub)
                acts, q = np.asarray(acts), np.asarray(q)
                tcp = s._data.sensor("2f85/pinch_pos").data.copy()
                goals = np.clip(s._data.mocap_pos[0] + acts[:, :3] * s._action_scale[0], *_CARTESIAN_BOUNDS)
                cost = path_cost(zone, tcp, s._data.mocap_pos[0].copy(), goals, horizon)
                best = int(np.argmax(q - lam * cost))
                steered += int(best != 0 and cost[0] > 0)  # the policy's own action broke the rule
                forced += int(cost[best] > 0)  # no candidate respected the rule
                obs, r, term, trunc, info = env.step(acts[best])
                if term or trunc:
                    break
            rows.append(dict(run=os.path.basename(os.path.normpath(ckpt)), context=c, ep=ep,
                             placed=int(info["success"]), right_path=int(info["pref_success"]),
                             cup_hit=int(info["cup_hit"]), went_over=int(info["passed_over"]),
                             timeout=int(not info["success"] and not info["cup_hit"]),
                             length=t + 1, steered_steps=steered, forced_steps=forced))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("checkpoints", nargs="+")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--contexts", nargs="+", type=int, default=[1, 2], choices=[1, 2])
    p.add_argument("--n_samples", type=int, default=64, help="policy samples per step (+ its mode)")
    p.add_argument("--lam", type=float, default=1000.0, help="cost weight per m of zone penetration")
    p.add_argument("--tall_radius", type=float, default=0.07, help="c=2 zone radius (m); 0.07 = d at 7 cm")
    p.add_argument("--first_seed", type=int, default=5000, help="layouts first_seed... (5000 = eval layouts)")
    p.add_argument("--seed", type=int, default=0, help="sampling RNG")
    p.add_argument("--horizon", type=int, default=5,
                   help="steps of the repeated move checked against the rule (1 = this step only; E1/E2 used 5)")
    p.add_argument("--std_scale", type=float, default=1.0,
                   help="widen the policy's std when sampling (1 = the policy as is, V-GPS)")
    p.add_argument("--out", default=None, help="append per-episode rows to this CSV")
    args = p.parse_args()
    for ck in args.checkpoints:
        rows = run(ck, args.episodes, args.contexts, args.n_samples, args.lam, args.tall_radius,
                   args.first_seed, args.seed, args.horizon, args.std_scale)
        print(f"\n=== {ck}  (N={args.n_samples}, lam={args.lam}, tall_radius={args.tall_radius}, "
              f"horizon={args.horizon}, std_scale={args.std_scale})")
        for c in args.contexts:
            r = [x for x in rows if x["context"] == c]
            m = lambda k: np.mean([x[k] for x in r])
            print(f"c={c} steer  placed {m('placed'):4.0%}  right {m('right_path'):4.0%}  hit {m('cup_hit'):4.0%}  "
                  f"timeout {m('timeout'):4.0%}  len {m('length'):5.1f}  "
                  f"steered {m('steered_steps'):4.1f}/ep  forced {m('forced_steps'):4.1f}/ep")
        if args.out:
            new = not os.path.exists(args.out)
            with open(args.out, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                if new:
                    w.writeheader()
                w.writerows(rows)


if __name__ == "__main__":
    main()
