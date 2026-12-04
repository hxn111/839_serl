"""Evaluate the final policy of every finished sweep run, and summarise.

  python eval_sweep.py                 # all finished runs, 20 episodes per context
  python eval_sweep.py --episodes 50 --workers 4

For each run in checkpoints/sweep/<cond>_s<seed>/ (with a DONE file), loads
the final checkpoint and plays deterministic episodes on the same fixed
layouts for every run (seeds 5000...), per context (c=1, c=2; a1/b1 have no
context): the bare policy ("raw") and, for b/c conditions, also with the
safety layer as deployed. Training-time numbers (cup hits, rule breaks,
takeovers during training) come from W&B.

Writes results/sweep_eval.csv (one row per run x context x mode),
results/sweep_train.csv (training-time stats per run) and prints a
mean ± std table over seeds.
"""

import argparse
import csv
import glob
import os
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
COND_CFG = {
    "a1": ("PandaPickPlaceCupRandCup-v0", "none"),
    "b1": ("PandaPickPlaceCupRandCup-v0", "shield"),
    "c0": ("PandaPickPlaceCupRandCup-v0", "intervention"),
    "a2": ("PandaPickPlaceCupContextPref-v0", "none"),
    "b2": ("PandaPickPlaceCupContext-v0", "shield"),
    "c1": ("PandaPickPlaceCupContext-v0", "intervention"),
    "c2": ("PandaPickPlaceCupContext-v0", "intervention"),
}
CONTEXT_ENVS = ("PandaPickPlaceCupContext-v0", "PandaPickPlaceCupContextPref-v0")


def eval_run(job):
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import gym
    import numpy as np
    from flax.training import checkpoints

    import franka_sim  # noqa: F401
    from franka_sim.envs import safety_wrappers as sw
    from serl_launcher.utils.launcher import make_sac_agent

    run_dir, n_eps = job
    run = os.path.basename(run_dir)
    cond, seed = run.split("_s")
    env_id, safety = COND_CFG[cond]
    ctx_env = env_id in CONTEXT_ENVS
    rows = []
    agent = None
    for c in ([1, 2] if ctx_env else [None]):
        for mode in (["raw", "layer"] if safety != "none" else ["raw"]):
            base = gym.make(env_id, context=c) if c else gym.make(env_id)
            env = gym.wrappers.FlattenObservation(base)
            if mode == "layer":
                if safety == "shield":
                    env = (sw.ContextShieldWrapper if ctx_env else sw.CupShieldWrapper)(env)
                else:
                    env = (sw.ContextInterventionWrapper if ctx_env else sw.CupInterventionWrapper)(env)
            if agent is None:
                agent = make_sac_agent(seed=0, sample_obs=env.observation_space.sample(),
                                       sample_action=env.action_space.sample())
                state = checkpoints.restore_checkpoint(run_dir, agent.state)
                agent = agent.replace(state=state)
                step = checkpoints.latest_checkpoint(run_dir)
            tot = dict(success=0, cup_hit=0, pref_success=0, rule_broken=0,
                       passed_over=0, layer_steps=0, length=0)
            for ep in range(n_eps):
                obs, _ = env.reset(seed=5000 + ep)
                for t in range(200):
                    a = np.asarray(agent.sample_actions(observations=obs, argmax=True))
                    obs, r, term, trunc, info = env.step(a)
                    tot["layer_steps"] += int(info.get("shield_active", False) or info.get("intervened", False))
                    if term or trunc:
                        break
                tot["length"] += t + 1
                for k in ("success", "cup_hit", "pref_success", "rule_broken", "passed_over"):
                    tot[k] += int(info.get(k, 0))
            rows.append(dict(run=run, cond=cond, seed=int(seed), context=c or "-", mode=mode,
                             episodes=n_eps, checkpoint=os.path.basename(step),
                             **{k: v / n_eps for k, v in tot.items()}))
    return rows


def train_stats(names):
    """Final training-time counters per run from W&B (latest run of each name)."""
    try:
        import wandb

        api = wandb.Api(timeout=60)
        out = {}
        for r in api.runs(f"{api.default_entity}/serl_dev", per_page=200):
            n = r.name.rsplit("_", 2)[0]  # <cond>_s<seed>_<date>_<time>
            if n not in names:
                continue
            if n in out and out[n]["_created"] > r.created_at:
                continue
            s = r.summary
            row = {"_created": r.created_at, "run": n}
            for k in ("episodes", "env_steps", "cum_cup_hits", "cum_successes",
                      "cum_shield_steps", "cum_interventions", "cum_intervened_steps",
                      "c1_episodes", "c2_episodes", "c1_cum_pref_successes",
                      "c2_cum_pref_successes", "c1_cum_rule_broken", "c2_cum_rule_broken"):
                v = s.get(f"train/{k}")
                if v is None and isinstance(s.get("train"), dict):
                    v = s["train"].get(k)
                row[k] = v
            out[n] = row
        return [{k: v for k, v in r.items() if k != "_created"} for r in out.values()]
    except Exception as e:  # no network / not logged in
        print(f"(training stats from W&B skipped: {e})")
        return []


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()

    runs = sorted(os.path.dirname(d) for d in glob.glob(os.path.join(HERE, "checkpoints/sweep/*/DONE")))
    if not runs:
        raise SystemExit("no finished runs in checkpoints/sweep/")
    print(f"evaluating {len(runs)} runs, {args.episodes} episodes per context and mode ...")
    with ProcessPoolExecutor(args.workers) as ex:
        rows = [r for rs in ex.map(eval_run, [(d, args.episodes) for d in runs]) for r in rs]

    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    with open(os.path.join(HERE, "results/sweep_eval.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    train = train_stats({os.path.basename(d) for d in runs})
    if train:
        with open(os.path.join(HERE, "results/sweep_train.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(train[0]))
            w.writeheader()
            w.writerows(train)

    import numpy as np

    def ms(xs):
        xs = [x for x in xs if x is not None]
        return f"{np.mean(xs):5.2f} ± {np.std(xs):4.2f}" if xs else "    -      "

    print("\nFINAL POLICY (mean ± std over seeds)")
    print(f"{'cond':4} {'ctx':3} {'mode':5} {'n':>2}  {'placed':13} {'right path':13} {'cup hit':13} {'c2 overlap':13}")
    keys = sorted({(r["cond"], str(r["context"]), r["mode"]) for r in rows})
    for cond, c, mode in keys:
        g = [r for r in rows if (r["cond"], str(r["context"]), r["mode"]) == (cond, c, mode)]
        print(f"{cond:4} {c:3} {mode:5} {len(g):2}  {ms([r['success'] for r in g])} "
              f"{ms([r['pref_success'] for r in g]) if c != '-' else '    -        '} "
              f"{ms([r['cup_hit'] for r in g])} {ms([r['rule_broken'] for r in g]) if c == '2' else '    -        '}")
    if train:
        print("\nDURING TRAINING (totals per run, mean ± std over seeds)")
        print(f"{'cond':4} {'n':>2}  {'cup hits':15} {'c2 overlaps':15} {'layer steps %':15} {'takeovers':15}")
        for cond in sorted({t["run"].split("_s")[0] for t in train}):
            g = [t for t in train if t["run"].split("_s")[0] == cond]
            ov = [(t["c2_cum_rule_broken"]) for t in g]
            lay = [((t["cum_shield_steps"] or 0) + (t["cum_intervened_steps"] or 0)) / t["env_steps"] * 100
                   if t["env_steps"] else None for t in g]
            print(f"{cond:4} {len(g):2}  {ms([t['cum_cup_hits'] for t in g]):15} {ms(ov):15} "
                  f"{ms(lay):15} {ms([t['cum_interventions'] for t in g]):15}")
    print("\nwrote results/sweep_eval.csv" + (" and results/sweep_train.csv" if train else ""))


if __name__ == "__main__":
    main()
