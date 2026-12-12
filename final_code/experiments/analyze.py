"""Analyse finished sweep runs, e.g. seed 0 of every condition.

  python analyze.py                          # seed 0, every condition that is done
  python analyze.py --seeds 0 1 2            # more seeds (mean ± std over seeds)
  python analyze.py --final_episodes 100 --curve_episodes 10 --ckpt_every 40000
  python analyze.py --from_dir results/analysis_s01234 --seeds 0 1 2 3 4   # offline, from the CSVs

Three parts, all on finished runs (checkpoints/sweep/<cond>_s<seed>/DONE):

1. Final policy: the last checkpoint plays --final_episodes episodes per
   context on fixed layouts (seeds 5000...), the bare policy ("raw") and, for
   b/c, with the safety layer. Rates come with 95% Wilson intervals, and key
   pairs of conditions are compared with Fisher's exact test (with one seed,
   this is episode-to-episode noise only, not seed-to-seed).
2. Learning curves: every --ckpt_every checkpoint, bare policy,
   --curve_episodes episodes per context (the first layouts of the same set).
3. Training: what happened while training (cup hits, c=2 overlaps, layer use,
   takeovers, success), binned every 20k env steps, from W&B.

Output in results/analysis_s<seeds>/:
  episodes.csv   one row per evaluated episode
  final.csv      final-policy rates per condition x context x mode
  contrasts.csv  condition pairs: rates, Fisher p (pooled episodes), Welch p (across seeds)
  training.csv   training curves per run (20k-step bins)
  training_history.csv   cumulative training counters at every logged episode (from W&B)
  summary.md     the tables
  report.html    the tables + charts (open in a browser)
Evaluated checkpoints are cached in results/analysis_cache/, so rerunning
after more runs finish only evaluates the new ones.
"""

import argparse
import csv
import glob
import json
import math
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
    # Two-stage study (TODO.md). s1 is trained without a layer; its "layer"
    # mode is evaluated with the context shield = condition d (eval only),
    # its "escape" mode with the shield + deadlock escape = condition d'
    # (ContextShieldEscapeWrapper), and its bare policy = condition a.
    "s1": ("PandaPickPlaceCupContext-v0", "shield"),
    "s2b": ("PandaPickPlaceCupContextPref-v0", "none"),
    "s2c": ("PandaPickPlaceCupContext-v0", "intervention"),
    "s2c1": ("PandaPickPlaceCupContext-v0", "intervention"),
    "s2s": ("PandaPickPlaceCupContext-v0", "shield"),  # FB1: fine-tuned with the context shield
}
CONTEXT_ENVS = ("PandaPickPlaceCupContext-v0", "PandaPickPlaceCupContextPref-v0")
STAGE2 = ("s2b", "s2c", "s2c1", "s2s")
COND_ORDER = ["a1", "b1", "c0", "a2", "b2", "c1", "c2", "s1", "s2b", "s2c", "s2c1", "s2s"]
# Pairs compared on the final policy (raw): what each design choice buys.
CONTRASTS = [("a1", "b1"), ("a2", "b2"), ("a2", "c1"), ("a2", "c2"), ("b2", "c2"), ("c1", "c2"),
             ("s1", "s2b"), ("s1", "s2c"), ("s1", "s2c1"), ("s2b", "s2c"), ("s2c", "s2c1"),
             ("s1", "s2s"), ("s2b", "s2s"), ("s2s", "s2c")]
EP_FIELDS = ["run", "cond", "seed", "step", "context", "mode", "ep", "success", "cup_hit",
             "pref_success", "went_over", "overlapped", "layer_steps", "length", "min_cup_dist"]

_agents = {}  # per worker process: obs dim -> agent (reused across checkpoints)


def ckpt_step(path):
    return int(os.path.basename(path).split("_")[-1])


def eval_ckpt(job):
    """Play one checkpoint; returns one dict per episode."""
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    import gym
    import numpy as np
    from flax.training import checkpoints

    import franka_sim  # noqa: F401
    from franka_sim.envs import safety_wrappers as sw
    from serl_launcher.utils.launcher import make_sac_agent

    run_dir, step, n_eps, modes = job
    run = os.path.basename(run_dir)
    cond, seed = run.split("_s")
    env_id, safety = COND_CFG[cond]
    ctx_env = env_id in CONTEXT_ENVS
    out = []
    agent = None
    for c in ([1, 2] if ctx_env else [None]):
        for mode in modes:
            if mode == "layer" and safety == "none":
                continue
            if mode == "escape" and not (safety == "shield" and ctx_env):
                continue
            base = gym.make(env_id, context=c) if c else gym.make(env_id)
            env = gym.wrappers.FlattenObservation(base)
            if mode == "escape":  # context shield + deadlock escape (condition d')
                env = sw.ContextShieldEscapeWrapper(env)
            elif mode == "layer":
                if safety == "shield":
                    env = (sw.ContextShieldWrapper if ctx_env else sw.CupShieldWrapper)(env)
                else:
                    env = (sw.ContextInterventionWrapper if ctx_env else sw.CupInterventionWrapper)(env)
            if agent is None:
                dim = env.observation_space.shape[0]
                if dim not in _agents:
                    _agents[dim] = make_sac_agent(seed=0, sample_obs=env.observation_space.sample(),
                                                  sample_action=env.action_space.sample())
                agent = _agents[dim]
                state = checkpoints.restore_checkpoint(run_dir, agent.state, step=step)
                agent = agent.replace(state=state)
            u = env.unwrapped
            for ep in range(n_eps):
                obs, _ = env.reset(seed=5000 + ep)
                layer = 0
                min_d = math.inf
                info = {}
                for t in range(200):
                    a = np.asarray(agent.sample_actions(observations=obs, argmax=True))
                    obs, r, term, trunc, info = env.step(a)
                    layer += int(info.get("shield_active", False) or info.get("intervened", False))
                    min_d = min(min_d, float(u._block_cup_xy_dist()))
                    if term or trunc:
                        break
                out.append(dict(
                    run=run, cond=cond, seed=int(seed), step=step, context=c or "-", mode=mode,
                    ep=ep, success=int(info.get("success", False)),
                    cup_hit=int(info.get("cup_hit", False)),
                    pref_success=int(info["pref_success"]) if "pref_success" in info else "",
                    went_over=int(u._passed_over), overlapped=int(u._overlapped),
                    layer_steps=layer, length=t + 1, min_cup_dist=round(min_d, 4)))
    return out


def run_jobs(runs, args):
    cache = os.path.join(HERE, "results", "analysis_cache" + ("" if args.sweep == "sweep" else "_" + args.sweep))
    os.makedirs(cache, exist_ok=True)
    jobs, rows = [], []
    for d in runs:
        steps = sorted(ckpt_step(p) for p in glob.glob(os.path.join(d, "checkpoint_*")))
        final = steps[-1]
        for s in steps:
            if s == final:
                modes = ("raw", "layer", "escape") if os.path.basename(d).startswith("s1_") else ("raw", "layer")
                job = (d, s, args.final_episodes, modes)
            elif s % args.ckpt_every == 0 and (s > 0 or os.path.basename(d).split("_s")[0] in STAGE2):
                # (a stage-2 run's step 0 = the stage-1 policy it started from)
                job = (d, s, args.curve_episodes, ("raw",))
            else:
                continue
            f = os.path.join(cache, f"{os.path.basename(d)}_{s}_{job[2]}_{'-'.join(job[3])}.json")
            if os.path.exists(f):
                rows += json.load(open(f))
            else:
                jobs.append((job, f))
    if jobs:
        print(f"evaluating {len(jobs)} checkpoints with {args.workers} workers "
              f"({len(rows) and 'rest from cache' or 'nothing cached'}) ...", flush=True)
        with ProcessPoolExecutor(args.workers) as ex:
            for i, ((job, f), res) in enumerate(zip(jobs, ex.map(eval_ckpt, [j for j, _ in jobs]))):
                json.dump(res, open(f, "w"))
                rows += res
                print(f"  {i + 1}/{len(jobs)} {os.path.basename(job[0])} @ {job[1]}", flush=True)
    return rows


def train_curves(runs, bin_size=20_000, raw_out=None, prefix=""):
    """(Stage-2 runs use 5k bins.)"""
    """Training-time curves per run from W&B (latest W&B run of each name).
    raw_out (a list), if given, receives every logged training episode."""
    try:
        import wandb

        api = wandb.Api(timeout=60)
        latest = {}
        for r in api.runs(f"{api.default_entity}/serl_dev", per_page=200):
            n = r.name.rsplit("_", 2)[0]
            if prefix:
                if not n.startswith(prefix):
                    continue
                n = n[len(prefix):]
            if n in runs and (n not in latest or latest[n].created_at < r.created_at):
                latest[n] = r
    except Exception as e:
        print(f"(training curves from W&B skipped: {e})")
        return []
    base = ["env_steps", "episodes", "cum_cup_hits", "cum_successes", "cum_shield_steps",
            "cum_interventions", "cum_intervened_steps"]
    ctx = ["c1_episodes", "c2_episodes", "c1_cum_pref_successes", "c2_cum_pref_successes",
           "c2_cum_rule_broken"]
    out = []
    for n, r in sorted(latest.items()):
        cond = n.split("_s")[0]
        keys = base + (ctx if COND_CFG[cond][0] in CONTEXT_ENVS else [])
        hist = [{k: h.get(f"train/{k}") for k in keys}
                for h in r.scan_history(keys=[f"train/{k}" for k in keys], page_size=5000)]
        hist = sorted((h for h in hist if None not in h.values()), key=lambda h: h["env_steps"])
        if not hist:
            continue
        if raw_out is not None:
            raw_out += [dict(run=n, cond=cond, seed=int(n.split("_s")[1]), **h) for h in hist]
        prev = {k: 0 for k in keys}
        b = 5_000 if cond in STAGE2 else bin_size
        edges = list(range(b, hist[-1]["env_steps"] + b, b))
        i = 0
        for e in edges:
            cur = prev
            while i < len(hist) and hist[i]["env_steps"] <= e:
                cur = hist[i]
                i += 1
            d = {k: cur[k] - prev[k] for k in keys}
            div = lambda a, b: a / b if b else None
            row = dict(run=n, cond=cond, seed=int(n.split("_s")[1]), env_steps=e,
                       episodes=d["episodes"],
                       placed=div(d["cum_successes"], d["episodes"]),
                       cup_hit=div(d["cum_cup_hits"], d["episodes"]),
                       layer_frac=div(d["cum_shield_steps"] + d["cum_intervened_steps"], d["env_steps"]),
                       takeovers_per_ep=div(d["cum_interventions"], d["episodes"]),
                       cum_cup_hits=cur["cum_cup_hits"], cum_takeovers=cur["cum_interventions"],
                       cum_layer_steps=cur["cum_shield_steps"] + cur["cum_intervened_steps"])
            if "c1_episodes" in d:
                row.update(c1_right=div(d["c1_cum_pref_successes"], d["c1_episodes"]),
                           c2_right=div(d["c2_cum_pref_successes"], d["c2_episodes"]),
                           c2_overlap=div(d["c2_cum_rule_broken"], d["c2_episodes"]),
                           cum_c2_overlaps=cur["c2_cum_rule_broken"])
            out.append(row)
            prev = cur
    return out


# ---------------------------------------------------------------- statistics

def wilson(k, n, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (max(0.0, c - h), min(1.0, c + h))


def fisher(k1, n1, k2, n2):
    from scipy.stats import fisher_exact

    return fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])[1]


def mean(xs):
    xs = [x for x in xs if x is not None and x == x]
    return sum(xs) / len(xs) if xs else None


def std(xs):
    xs = [x for x in xs if x is not None and x == x]
    if len(xs) < 2:
        return None
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


# Final-policy metrics: (name, how to compute it from a list of episodes, applies to).
def m_right(eps):
    e = [x for x in eps if x["pref_success"] != ""]
    return (sum(x["pref_success"] for x in e), len(e)) if e else None


METRICS = [
    ("placed", lambda e: (sum(x["success"] for x in e), len(e))),
    ("right path", m_right),
    ("cup hit", lambda e: (sum(x["cup_hit"] for x in e), len(e))),
    ("went over", lambda e: (sum(x["went_over"] for x in e), len(e))),
]


def final_table(eps):
    """Rows: cond x context x mode, with k/n, rate, CI, and seed spread."""
    final = {}
    for x in eps:
        final.setdefault(x["run"], 0)
        final[x["run"]] = max(final[x["run"]], x["step"])
    fe = [x for x in eps if x["step"] == final[x["run"]]]
    rows = []
    groups = sorted({(x["cond"], str(x["context"]), x["mode"]) for x in fe},
                    key=lambda g: (COND_ORDER.index(g[0]), g[1], g[2] != "raw"))
    for cond, c, mode in groups + [(cond, "all", mode) for cond, mode in
                                   sorted({(x["cond"], x["mode"]) for x in fe if x["context"] != "-"},
                                          key=lambda g: (COND_ORDER.index(g[0]), g[1] != "raw"))]:
        g = [x for x in fe if x["cond"] == cond and x["mode"] == mode and (c == "all" or str(x["context"]) == c)]
        row = dict(cond=cond, context=c, mode=mode, seeds=len({x["seed"] for x in g}), episodes=len(g))
        for name, f in METRICS:
            kn = f(g)
            if kn is None:
                continue
            k, n = kn
            lo, hi = wilson(k, n)
            per_seed = []
            for s in sorted({x["seed"] for x in g}):
                ks = f([x for x in g if x["seed"] == s])
                per_seed.append(ks[0] / ks[1] if ks and ks[1] else None)
            row[name] = dict(k=k, n=n, p=k / n, lo=lo, hi=hi, seed_std=std(per_seed))
        row["layer steps/ep"] = mean([x["layer_steps"] for x in g])
        if c in ("2", "all"):
            go = [x for x in g if not x["went_over"] and x["success"]]
            row["clearance (around, cm)"] = mean([x["min_cup_dist"] * 100 for x in go])
        rows.append(row)
    return rows, fe


def contrasts(fe):
    out = []
    for a, b in CONTRASTS:
        A = [x for x in fe if x["cond"] == a and x["mode"] == "raw"]
        B = [x for x in fe if x["cond"] == b and x["mode"] == "raw"]
        if not A or not B:
            continue
        for name, f in METRICS[:3]:
            ka, kb = f(A), f(B)
            if not ka or not kb:
                continue
            row = dict(pair=f"{a} vs {b}", metric=name, a=ka[0] / ka[1], b=kb[0] / kb[1],
                       n=f"{ka[1]}/{kb[1]}", p=fisher(ka[0], ka[1], kb[0], kb[1]), p_seeds=None)
            # Across seeds: one rate per seed, Welch's t-test (the seed is the unit).
            sa, sb = per_seed_rates(A, f), per_seed_rates(B, f)
            if len(sa) > 1 and len(sb) > 1:
                from scipy.stats import ttest_ind

                row.update(a_std=std(sa), b_std=std(sb), seeds=f"{len(sa)}/{len(sb)}")
                if std(sa) or std(sb):
                    row["p_seeds"] = float(ttest_ind(sa, sb, equal_var=False).pvalue)
                else:
                    row["p_seeds"] = 1.0 if mean(sa) == mean(sb) else 0.0
            out.append(row)
    return out


def per_seed_rates(eps, f):
    out = []
    for s in sorted({x["seed"] for x in eps}):
        kn = f([x for x in eps if x["seed"] == s])
        if kn and kn[1]:
            out.append(kn[0] / kn[1])
    return out


def curve_points(eps):
    """Checkpoint curves: cond -> metric -> [(step, mean over seeds)]."""
    raw = [x for x in eps if x["mode"] == "raw"]
    out = {}
    for cond in sorted({x["cond"] for x in raw}, key=COND_ORDER.index):
        cur = {}
        for name, sel in (("placed", None), ("right path c=1", "1"), ("right path c=2", "2"),
                          ("cup hit", None)):
            pts = []
            for s in sorted({x["step"] for x in raw if x["cond"] == cond}):
                vals = []
                for seed in sorted({x["seed"] for x in raw if x["cond"] == cond}):
                    g = [x for x in raw if x["cond"] == cond and x["step"] == s and x["seed"] == seed
                         and (sel is None or str(x["context"]) == sel)]
                    if not g:
                        continue
                    if name.startswith("right"):
                        kn = m_right(g)
                        if kn:
                            vals.append(kn[0] / kn[1])
                    else:
                        key = "success" if name == "placed" else "cup_hit"
                        vals.append(mean([x[key] for x in g]))
                if vals:
                    pts.append([s, mean(vals)])
            if pts:
                cur[name] = pts
        out[cond] = cur
    return out


def train_points(train):
    out = {}
    for cond in sorted({t["cond"] for t in train}, key=COND_ORDER.index):
        g = [t for t in train if t["cond"] == cond]
        cur = {}
        for name, key in (("placed", "placed"), ("right path c=1", "c1_right"),
                          ("right path c=2", "c2_right"), ("cup hit", "cup_hit"),
                          ("c=2 overlap", "c2_overlap"), ("layer active (% of steps)", "layer_frac"),
                          ("takeovers / episode", "takeovers_per_ep")):
            pts = []
            for s in sorted({t["env_steps"] for t in g}):
                v = mean([t.get(key) for t in g if t["env_steps"] == s])
                if v is not None:
                    pts.append([s, v * (100 if key == "layer_frac" else 1)])
            if pts and any(p[1] for p in pts):
                cur[name] = pts
        out[cond] = cur
    return out


def train_totals(train):
    rows = []
    for cond in sorted({t["cond"] for t in train}, key=COND_ORDER.index):
        per_run = {}
        for t in train:
            if t["cond"] == cond:
                per_run[t["run"]] = t  # last bin = totals
        first80 = []
        for run in per_run:
            hit = [t["env_steps"] for t in train if t["run"] == run and (t["placed"] or 0) >= 0.8]
            first80.append(hit[0] if hit else None)
        eps = {run: sum(t["episodes"] for t in train if t["run"] == run) for run in per_run}
        steps = {run: per_run[run]["env_steps"] for run in per_run}
        rows.append(dict(
            cond=cond, seeds=len(per_run),
            episodes=mean(list(eps.values())),
            cup_hits=[per_run[r]["cum_cup_hits"] for r in per_run],
            c2_overlaps=[per_run[r].get("cum_c2_overlaps") for r in per_run],
            layer_pct=[per_run[r]["cum_layer_steps"] / steps[r] * 100 for r in per_run],
            takeovers=[per_run[r]["cum_takeovers"] for r in per_run],
            steps_to_80=first80,
            last100k_placed=[mean([t["placed"] for t in train if t["run"] == r
                                   and t["env_steps"] > steps[r] - 100_000]) for r in per_run],
        ))
    return rows


# ---------------------------------------------------------------- output

def fmt_rate(m):
    if not m:
        return "-"
    s = f"{m['p'] * 100:3.0f}% [{m['lo'] * 100:.0f}–{m['hi'] * 100:.0f}]"
    if m["seed_std"] is not None:
        s += f" ±{m['seed_std'] * 100:.0f}"
    return s


def fmt_ms(xs, scale=1.0, nd=0):
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m, s = mean(xs) * scale, std(xs)
    return f"{m:.{nd}f}" + (f" ± {s * scale:.{nd}f}" if s is not None else "")


def md_table(head, rows):
    return "\n".join(["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
                     + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows])


def build_tables(final_rows, con, totals, seeds):
    multi = len(seeds) > 1
    t1 = md_table(
        ["cond", "ctx", "mode", "eps", "placed", "right path", "cup hit", "went over",
         "layer steps/ep", "clearance around (cm)"],
        [[r["cond"], r["context"], r["mode"], r["episodes"], fmt_rate(r.get("placed")),
          fmt_rate(r.get("right path")), fmt_rate(r.get("cup hit")), fmt_rate(r.get("went over")),
          f"{r['layer steps/ep']:.1f}" if r["mode"] != "raw" else "-",
          f"{r['clearance (around, cm)']:.1f}" if r.get("clearance (around, cm)") else "-"]
         for r in final_rows])
    star = lambda p: f"{p:.3f}" + (" *" if p < 0.05 else "")
    if multi:
        t2 = md_table(["pair (raw)", "metric", "first (±std seeds)", "second (±std seeds)", "seeds",
                       "p across seeds (Welch)", "p pooled episodes (Fisher)"],
                      [[c["pair"], c["metric"], f"{c['a'] * 100:.0f}% ±{(c.get('a_std') or 0) * 100:.0f}",
                        f"{c['b'] * 100:.0f}% ±{(c.get('b_std') or 0) * 100:.0f}", c.get("seeds", "-"),
                        star(c["p_seeds"]) if c["p_seeds"] is not None else "-", star(c["p"])] for c in con])
    else:
        t2 = md_table(["pair (raw)", "metric", "first", "second", "episodes", "Fisher p"],
                      [[c["pair"], c["metric"], f"{c['a'] * 100:.0f}%", f"{c['b'] * 100:.0f}%", c["n"],
                        star(c["p"])] for c in con])
    t3 = md_table(
        ["cond", "seeds", "episodes", "cup hits", "c=2 overlaps", "layer active %", "takeovers",
         "env steps to 80% placed", "placed, last 100k"],
        [[t["cond"], t["seeds"], f"{t['episodes']:.0f}", fmt_ms(t["cup_hits"]), fmt_ms(t["c2_overlaps"]),
          fmt_ms(t["layer_pct"], nd=1), fmt_ms(t["takeovers"]),
          (fmt_ms(t["steps_to_80"], 1 / 1000) + "k"
           + (f" ({sum(x is not None for x in t['steps_to_80'])}/{len(t['steps_to_80'])} seeds)"
              if None in t["steps_to_80"] else "")) if any(t["steps_to_80"]) else "never",
          fmt_ms(t["last100k_placed"], 100) + "%"] for t in totals])
    note = ("Rates: % [95% Wilson interval over episodes]" + (" ±std over seeds" if multi else "")
            + ". 'right path' = placed and took the path the context asks for (c=1 over, c=2 around); "
              "'all' pools both contexts. 'went over' = the cube passed over the cup at some point. "
              "'clearance around' = closest cube–cup distance (xy) in successful around-the-cup episodes.")
    if multi:
        note += (" Condition pairs: the across-seed test (one rate per seed, Welch's t-test) is the one "
                 "to report; the pooled Fisher test treats all episodes as independent and overstates "
                 "certainty when seeds differ.")
    else:
        note += (" With one seed, intervals and Fisher p-values only capture episode-to-episode noise "
                 "for this one trained policy, not how much a condition varies between seeds.")
    return t1, t2, t3, note


HTML = """<!DOCTYPE html><html><head><meta charset="utf-8"><title>__TITLE__</title>
<style>
.viz-root{color-scheme:light;--surface-1:#fff;--text-primary:#191919;--text-secondary:#666;--grid:#e6e6e6;
--s1:#257de0;--s2:#f47230;--s3:#00b894;--s4:#f2a600;--s5:#ee7fac;--s6:#008a17;--s7:#6a4ce2;
font:14px/1.45 system-ui,sans-serif;background:var(--surface-1);color:var(--text-primary);margin:0;padding:24px 32px}
@media (prefers-color-scheme:dark){:root:where(:not([data-theme="light"])) .viz-root{color-scheme:dark;
--surface-1:#191919;--text-primary:#efefef;--text-secondary:#9c9c9c;--grid:#333;
--s1:#338ced;--s2:#e76624;--s3:#00a888;--s4:#d28e05;--s5:#e24d8b;--s6:#0aac23;--s7:#9887ef}}
h1{font-size:22px;margin:0 0 4px}h2{font-size:17px;margin:28px 0 8px}.sub{color:var(--text-secondary)}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin:6px 0}
td,th{padding:3px 10px;border-bottom:1px solid var(--grid);text-align:left;white-space:nowrap}
th{color:var(--text-secondary);font-weight:600}
.grid{display:flex;flex-wrap:wrap;gap:18px}.panel{width:330px}.panel h3{font-size:13px;margin:0 0 2px;font-weight:600}
.legend{display:flex;gap:16px;flex-wrap:wrap;margin:6px 0 10px;color:var(--text-primary)}
.legend span::before{content:"";display:inline-block;width:14px;height:3px;border-radius:2px;
background:var(--c);vertical-align:middle;margin-right:6px}
svg text{fill:var(--text-secondary);font-size:10px}.tip{position:fixed;pointer-events:none;background:var(--surface-1);
border:1px solid var(--grid);border-radius:6px;padding:6px 8px;font-size:12px;box-shadow:0 2px 8px #0003;display:none}
.note{color:var(--text-secondary);max-width:1000px}
</style></head><body class="viz-root">
<h1>__TITLE__</h1><div class="sub">__SUB__</div>
<h2>Final policy</h2>__T1__<p class="note">__NOTE__</p>
<h2>Condition pairs (final policy, bare)</h2>__T2__
<h2>During training</h2>__T3__
<h2>Learning curves: checkpoints, bare policy on fixed layouts</h2><div class="legend" id="lg1"></div><div class="grid" id="ck"></div>
<h2>Learning curves: training episodes (20k-step bins, policy + safety layer)</h2><div class="legend" id="lg2"></div><div class="grid" id="tr"></div>
<div class="tip" id="tip"></div>
<script>
const CK=__CK__, TR=__TR__, ORDER=["a1","b1","c0","a2","b2","c1","c2"];
const color=c=>`var(--s${ORDER.indexOf(c)+1})`;
function legend(id,data){document.getElementById(id).innerHTML=Object.keys(data).map(c=>`<span style="--c:${color(c)}">${c}</span>`).join("")}
function charts(id,data){
  const metrics=[...new Set(Object.values(data).flatMap(o=>Object.keys(o)))];
  const host=document.getElementById(id), tip=document.getElementById("tip");
  for(const m of metrics){
    const ser=Object.entries(data).filter(([c,o])=>o[m]).map(([c,o])=>[c,o[m]]);
    const xs=ser.flatMap(s=>s[1].map(p=>p[0])), ys=ser.flatMap(s=>s[1].map(p=>p[1]));
    const pct=!m.includes("%")&&!m.includes("/"); const W=330,H=200,L=38,R=8,T=8,B=24;
    const xmax=Math.max(...xs), ymax=pct?1:Math.max(1e-9,...ys)*1.1;
    const X=x=>L+(W-L-R)*x/xmax, Y=y=>T+(H-T-B)*(1-y/ymax);
    let g="";for(let i=0;i<=4;i++){const v=ymax*i/4;g+=`<line x1=${L} x2=${W-R} y1=${Y(v)} y2=${Y(v)} stroke="var(--grid)"/>`+
      `<text x=${L-4} y=${Y(v)+3} text-anchor="end">${pct?Math.round(v*100)+"%":v.toFixed(v<10?1:0)}</text>`}
    for(let i=0;i<=4;i++){const v=xmax*i/4;g+=`<text x=${X(v)} y=${H-8} text-anchor="middle">${Math.round(v/1000)}k</text>`}
    for(const[c,p] of ser)g+=`<polyline fill="none" stroke="${color(c)}" stroke-width="2" stroke-linejoin="round" points="${p.map(q=>X(q[0])+","+Y(q[1])).join(" ")}"/>`;
    const d=document.createElement("div");d.className="panel";
    d.innerHTML=`<h3>${m}</h3><svg width=${W} height=${H}>${g}<line id="x" y1=${T} y2=${H-B} stroke="var(--text-secondary)" visibility="hidden"/><rect x=${L} y=${T} width=${W-L-R} height=${H-T-B} fill="transparent"/></svg>`;
    host.appendChild(d);
    const svg=d.querySelector("svg"), xl=d.querySelector("#x");
    svg.addEventListener("mousemove",e=>{const r=svg.getBoundingClientRect();const xv=(e.clientX-r.left-L)/(W-L-R)*xmax;
      const sx=[...new Set(xs)].sort((a,b)=>a-b);const nx=sx.reduce((a,b)=>Math.abs(b-xv)<Math.abs(a-xv)?b:a);
      xl.setAttribute("x1",X(nx));xl.setAttribute("x2",X(nx));xl.setAttribute("visibility","visible");
      tip.innerHTML=`<b>${Math.round(nx/1000)}k steps</b><br>`+ser.map(([c,p])=>{const q=p.find(q=>q[0]==nx);
        return q?`<span style="color:${color(c)}">━</span> ${c}: ${pct?Math.round(q[1]*100)+"%":q[1].toFixed(2)}`:""}).filter(Boolean).join("<br>");
      tip.style.display="block";tip.style.left=e.clientX+14+"px";tip.style.top=e.clientY+14+"px"});
    svg.addEventListener("mouseleave",()=>{tip.style.display="none";xl.setAttribute("visibility","hidden")});
  }}
legend("lg1",CK);charts("ck",CK);legend("lg2",TR);charts("tr",TR);
</script></body></html>"""


def md_to_html(t):
    lines = t.strip().split("\n")
    cell = lambda l, tag: "".join(f"<{tag}>{c.strip()}</{tag}>" for c in l.strip("|").split("|"))
    return ("<table><tr>" + cell(lines[0], "th") + "</tr>"
            + "".join("<tr>" + cell(l, "td") + "</tr>" for l in lines[2:]) + "</table>")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", nargs="+", type=int, default=None,
                   help="Default: 0 (with --from_dir: every seed in the CSVs).")
    p.add_argument("--conds", nargs="+", default=COND_ORDER)
    p.add_argument("--final_episodes", type=int, default=100, help="Per context and mode.")
    p.add_argument("--curve_episodes", type=int, default=10, help="Per context, per checkpoint.")
    p.add_argument("--ckpt_every", type=int, default=40_000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--no_wandb", action="store_true")
    p.add_argument("--sweep", default="sweep", help="Runs in checkpoints/<sweep>/ (two-stage study: stage).")
    p.add_argument("--from_dir", help="Rebuild the tables and report from the CSVs in this folder "
                   "(no sim, no checkpoints, no W&B needed); --seeds/--conds then filter the data.")
    args = p.parse_args()

    if args.from_dir:
        return offline(args)
    args.seeds = args.seeds if args.seeds is not None else [0]

    runs = sorted(os.path.dirname(d) for d in glob.glob(os.path.join(HERE, "checkpoints", args.sweep, "*/DONE")))
    runs = [d for d in runs if os.path.basename(d).split("_s")[0] in args.conds
            and int(os.path.basename(d).split("_s")[1]) in args.seeds]
    if not runs:
        raise SystemExit(f"no finished runs for these seeds/conditions in checkpoints/{args.sweep}/")
    names = [os.path.basename(d) for d in runs]
    print("runs:", " ".join(names))

    eps = run_jobs(runs, args)
    history = []
    train = [] if args.no_wandb else train_curves(set(names), raw_out=history,
                                                     prefix="" if args.sweep in ("sweep", "stage") else args.sweep + "-")
    final_rows, fe = final_table(eps)
    con = contrasts(fe)
    totals = train_totals(train) if train else []

    out = os.path.join(HERE, "results", ("" if args.sweep == "sweep" else args.sweep + "_")
                       + "analysis_s" + "".join(map(str, sorted(args.seeds))))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "episodes.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=EP_FIELDS)
        w.writeheader()
        w.writerows(eps)
    if train:
        with open(os.path.join(out, "training.csv"), "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in train for k in r))
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(train)
        with open(os.path.join(out, "training_history.csv"), "w", newline="") as f:
            keys = list(dict.fromkeys(k for r in history for k in r))
            w = csv.DictWriter(f, fieldnames=keys, restval="")
            w.writeheader()
            w.writerows(history)

    write_report(out, eps, train, final_rows, con, totals, args.seeds, names, history,
                 f"Final policy: {args.final_episodes} episodes per context and mode; "
                 f"curves: {args.curve_episodes} per context every {args.ckpt_every // 1000}k updates.")


def offline(args):
    """Rebuild summary.md, final.csv and report.html from episodes.csv + training.csv."""
    d = args.from_dir

    def num(v):
        if v in ("", None):
            return None
        try:
            return int(v)
        except ValueError:
            try:
                return float(v)
            except ValueError:
                return v

    eps = []
    for r in csv.DictReader(open(os.path.join(d, "episodes.csv"))):
        x = {k: (num(v) if k not in ("run", "cond", "mode") else v) for k, v in r.items()}
        x["pref_success"] = "" if x["pref_success"] is None else x["pref_success"]
        eps.append(x)
    if args.seeds is None:
        args.seeds = sorted({x["seed"] for x in eps})
    eps = [x for x in eps if x["cond"] in args.conds and x["seed"] in args.seeds]
    tp = os.path.join(d, "training.csv")
    train = []
    if os.path.exists(tp):
        train = [{k: (num(v) if k not in ("run", "cond") else v) for k, v in r.items()}
                 for r in csv.DictReader(open(tp))]
        train = [t for t in train if t["cond"] in args.conds and t["seed"] in args.seeds]
    hp = os.path.join(d, "training_history.csv")
    history = []
    if os.path.exists(hp):
        history = [{k: (num(v) if k not in ("run", "cond") else v) for k, v in r.items()}
                   for r in csv.DictReader(open(hp))]
        history = [h for h in history if h["cond"] in args.conds and h["seed"] in args.seeds]
    if not eps:
        raise SystemExit(f"no episodes for these seeds/conditions in {d}/episodes.csv")
    seeds = sorted({x["seed"] for x in eps})
    names = sorted({x["run"] for x in eps}, key=lambda n: (int(n.split("_s")[1]), COND_ORDER.index(n.split("_s")[0])))
    final_rows, fe = final_table(eps)
    write_report(d, eps, train, final_rows, contrasts(fe), train_totals(train) if train else [],
                 seeds, names, history, "Rebuilt from episodes.csv / training.csv.")


def stage2_report(out, eps, history, target=0.9):
    """Two-stage study: per-seed change from the stage-1 policy, and the cost
    (env steps, takeovers, violations) of reaching `target` right path."""
    s2 = sorted({x["run"] for x in eps if x["cond"] in STAGE2},
                key=lambda n: (COND_ORDER.index(n.split("_s")[0]), int(n.split("_s")[1])))
    if not s2:
        return ""
    raw = [x for x in eps if x["mode"] == "raw"]
    last = {}
    for x in eps:
        last[x["run"]] = max(last.get(x["run"], 0), x["step"])

    def rates(g):
        out = {}
        for c in (1, 2):
            kn = m_right([x for x in g if x["context"] == c])
            out[f"c{c}"] = kn[0] / kn[1] if kn and kn[1] else None
        kn = m_right(g)
        out["all"] = kn[0] / kn[1] if kn and kn[1] else None
        out["hit"] = mean([x["cup_hit"] for x in g])
        return out

    rows = []
    for run in s2:
        cond, seed = run.split("_s")
        seed = int(seed)
        before = rates([x for x in raw if x["run"] == f"s1_s{seed}" and x["step"] == last.get(f"s1_s{seed}")])
        after = rates([x for x in raw if x["run"] == run and x["step"] == last[run]])
        # Checkpoint curve (bare policy, both contexts pooled).
        curve = []
        for st in sorted({x["step"] for x in raw if x["run"] == run}):
            curve.append((st, rates([x for x in raw if x["run"] == run and x["step"] == st])["all"]))
        hit_step = next((st for st, r in curve if r is not None and r >= target), None)
        # Single checkpoints are noisy (c=1 swings 45-95% between neighbours):
        # also report the mean over the last 4 checkpoints (all their episodes).
        tail_steps = sorted({x["step"] for x in raw if x["run"] == run})[-4:]
        tail = rates([x for x in raw if x["run"] == run and x["step"] in tail_steps])
        h = sorted((y for y in history if y["run"] == run), key=lambda y: y["env_steps"])

        def at(env_steps):
            past = [y for y in h if y["env_steps"] <= env_steps]
            return past[-1] if past else None

        env_at = hit_step + 1000 if hit_step is not None else None  # lockstep: env ≈ updates + training_starts
        y90 = at(env_at) if env_at is not None else None
        yend = h[-1] if h else None
        g = lambda y, k: (y.get(k) or 0) if y else None
        rows.append(dict(
            run=run, cond=cond, seed=seed,
            before_c1=before["c1"], before_c2=before["c2"], before_hit=before["hit"],
            after_c1=after["c1"], after_c2=after["c2"], after_hit=after["hit"],
            last4_c1=tail["c1"], last4_c2=tail["c2"], last4_hit=tail["hit"],
            steps_to_target=env_at, takeovers_to_target=g(y90, "cum_interventions"),
            violations_to_target=(g(y90, "cum_cup_hits") + g(y90, "c2_cum_rule_broken")) if y90 else None,
            total_takeovers=g(yend, "cum_interventions"), total_cup_hits=g(yend, "cum_cup_hits"),
            total_c2_overlaps=g(yend, "c2_cum_rule_broken"), total_env_steps=g(yend, "env_steps")))
    with open(os.path.join(out, "stage2.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    pct = lambda v: "-" if v is None else f"{v * 100:.0f}%"
    t_seed = md_table(
        ["run", "right c=1: s1 → s2", "right c=2: s1 → s2", "cup hit: s1 → s2",
         "s2, mean of last 4 checkpoints: right c=1 / c=2 / hit"],
        [[r["run"], f"{pct(r['before_c1'])} → {pct(r['after_c1'])}", f"{pct(r['before_c2'])} → {pct(r['after_c2'])}",
          f"{pct(r['before_hit'])} → {pct(r['after_hit'])}",
          f"{pct(r['last4_c1'])} / {pct(r['last4_c2'])} / {pct(r['last4_hit'])}"] for r in rows])
    cost = []
    for cond in [c for c in STAGE2 if any(r["cond"] == c for r in rows)]:
        g = [r for r in rows if r["cond"] == cond]
        reached = [r for r in g if r["steps_to_target"] is not None]
        cost.append([cond, f"{len(reached)}/{len(g)}",
                     fmt_ms([r["steps_to_target"] for r in reached], 1 / 1000) + "k" if reached else "-",
                     fmt_ms([r["takeovers_to_target"] for r in reached]) if cond not in ("s2b", "s2s") else "-",
                     fmt_ms([r["violations_to_target"] for r in reached]) if reached else "-",
                     fmt_ms([r["total_takeovers"] for r in g]) if cond not in ("s2b", "s2s") else "-",
                     fmt_ms([r["total_cup_hits"] for r in g]), fmt_ms([r["total_c2_overlaps"] for r in g])])
    t_cost = md_table([
        "cond", f"seeds reaching {target:.0%}", "env steps to it", "takeovers to it",
        "violations to it (hits + c=2 overlaps)", "takeovers, whole fine-tune", "cup hits, whole fine-tune",
        "c=2 overlaps, whole fine-tune"], cost)
    return (f"\n## Two-stage study: stage 2 against its stage-1 start\n\n"
            f"Bare policy, final checkpoint, per seed (s1 = the stage-1 policy each fine-tune started from; "
            f"in the final-policy table above, s1 raw = condition a, s1 layer = condition d (shield), s1 escape = condition d' (shield + deadlock escape)).\n\n{t_seed}\n\n"
            f"### Cost of learning the preference\n\n'Reaching {target:.0%}' = first 5k checkpoint whose bare policy "
            f"takes the right path in ≥{target:.0%} of the curve episodes (both contexts pooled). Env steps include the "
            f"1000 collected before updates start. Takeovers and violations are counted during fine-tuning up to that "
            f"point (from the training log).\n\n{t_cost}\n")


def stage_html(md):
    if not md:
        return ""
    out, buf = [], []
    for line in md.split("\n"):
        if line.startswith("|"):
            buf.append(line)
            continue
        if buf:
            out.append(md_to_html("\n".join(buf)))
            buf = []
        if line.startswith("### "):
            out.append(f"<h3>{line[4:]}</h3>")
        elif line.startswith("## "):
            out.append(f"<h2>{line[3:]}</h2>")
        elif line.strip():
            out.append(f"<p class=note>{line}</p>")
    if buf:
        out.append(md_to_html("\n".join(buf)))
    return "\n".join(out)


def write_report(out, eps, train, final_rows, con, totals, seeds, names, history, sub_extra):
    with open(os.path.join(out, "final.csv"), "w", newline="") as f:
        flat = [{**{k: v for k, v in r.items() if not isinstance(v, dict)},
                 **{f"{m} {s}": r[m][s] for m in r if isinstance(r[m], dict) for s in ("k", "n", "p", "lo", "hi", "seed_std")}}
                for r in final_rows]
        keys = list(dict.fromkeys(k for r in flat for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(flat)
    # One row per run x context x mode (final checkpoint): the unit for seed-level stats.
    last = {}
    for x in eps:
        last[x["run"]] = max(last.get(x["run"], 0), x["step"])
    fe = [x for x in eps if x["step"] == last[x["run"]]]
    per_run = []
    for run in sorted(last, key=lambda n: (COND_ORDER.index(n.split("_s")[0]), int(n.split("_s")[1]))):
        g0 = [x for x in fe if x["run"] == run]
        ctxs = sorted({str(x["context"]) for x in g0})
        for c in ctxs + (["all"] if ctxs != ["-"] else []):
            for mode in sorted({x["mode"] for x in g0}, key=lambda m: m != "raw"):
                g = [x for x in g0 if x["mode"] == mode and (c == "all" or str(x["context"]) == c)]
                rr = m_right(g)
                per_run.append(dict(
                    run=run, cond=g[0]["cond"], seed=g[0]["seed"], step=last[run], context=c, mode=mode,
                    episodes=len(g), placed=mean([x["success"] for x in g]),
                    right_path=rr[0] / rr[1] if rr else "", cup_hit=mean([x["cup_hit"] for x in g]),
                    went_over=mean([x["went_over"] for x in g]),
                    layer_steps_per_ep=mean([x["layer_steps"] for x in g])))
    with open(os.path.join(out, "per_run.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(per_run[0]))
        w.writeheader()
        w.writerows(per_run)
    with open(os.path.join(out, "contrasts.csv"), "w", newline="") as f:
        keys = list(dict.fromkeys(k for r in con for k in r))
        w = csv.DictWriter(f, fieldnames=keys, restval="")
        w.writeheader()
        w.writerows(con)
    t1, t2, t3, note = build_tables(final_rows, con, totals, seeds)
    title = f"Cup study, seed{'s' if len(seeds) > 1 else ''} {', '.join(map(str, seeds))}"
    sub = f"{len(names)} runs: {' '.join(names)}. {sub_extra}"
    md = f"# {title}\n\n{sub}\n\n## Final policy\n\n{t1}\n\n{note}\n\n## Condition pairs (final policy, bare)\n\n{t2}\n"
    if totals:
        md += f"\n## During training\n\n{t3}\n"
    stage_md = stage2_report(out, eps, history)
    md += stage_md
    open(os.path.join(out, "summary.md"), "w").write(md)
    html = (HTML.replace("__TITLE__", title).replace("__SUB__", sub).replace("__T1__", md_to_html(t1))
            .replace("__NOTE__", note).replace("__T2__", md_to_html(t2))
            .replace("__T3__", (md_to_html(t3) if totals else "<p class=note>(no W&B data)</p>")
                     + stage_html(stage_md))
            .replace("__CK__", json.dumps(curve_points(eps))).replace("__TR__", json.dumps(train_points(train))))
    open(os.path.join(out, "report.html"), "w").write(html)
    print("\n" + md)
    print(f"\nwrote {out}: summary.md, report.html, final.csv, contrasts.csv")


if __name__ == "__main__":
    main()
