"""Figures for the final-project slides (W&B-like style), from the analysis CSVs.

  python make_figures.py --out figures

Condition names follow the slides:
  Study 0: A0 = a1 (penalty), B0 = b1 (shield)
  Study 1: A1 = a2 (reward), B1 = b2 (shield), C1 = c1 (intervention), C2 = c2 (+ penalty)
  Study 2: start = s1, FA1 = s2b (reward fine-tune), FB1 = s2s (shield fine-tune), FC1 = s2c1 (intervention fine-tune),
           FC2 = s2c (intervention + penalty fine-tune)
Colors follow the mechanism on every figure: reward blue, shield orange,
intervention aqua, intervention + penalty violet, start / reference gray.
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
R1 = os.path.join(HERE, "results/analysis_s01234")  # study 0 + 1 (from scratch, 400k)
R2 = os.path.join(HERE, "results/stage100_analysis_s01234")  # study 2 (fine-tune)

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, TEXT, TEXT2, GRID = "#8c8c8c", "#191919", "#666666", "#e6e6e6"
COLOR = {"a1": BLUE, "b1": ORANGE, "a2": BLUE, "b2": ORANGE, "c1": AQUA, "c2": VIOLET,
         "s1": GRAY, "s2b": BLUE, "s2s": ORANGE, "s2c1": AQUA, "s2c": VIOLET}
S2 = ("s2b", "s2s", "s2c1", "s2c")  # study-2 conditions, plotted when present in the data
NAME = {"a1": "A0 penalty", "b1": "B0 shield", "a2": "A1 reward", "b2": "B1 shield",
        "c1": "C1 intervention", "c2": "C2 + penalty", "s1": "Start", "s2b": "FA1 reward",
        "s2s": "FB1 shield", "s2c1": "FC1 intervention", "s2c": "FC2 intervention + penalty"}


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 13, "axes.titlesize": 14,
        "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 10,
        "axes.edgecolor": "#cccccc", "axes.labelcolor": TEXT2, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 1, "grid.linestyle": "-",
        "xtick.color": TEXT2, "ytick.color": TEXT2, "xtick.major.size": 0, "ytick.major.size": 0,
        "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
        "lines.linewidth": 2.2, "lines.solid_capstyle": "round", "figure.dpi": 100,
        "savefig.dpi": 200, "savefig.bbox": "tight", "savefig.facecolor": "white",
    })


def kfmt(ax, axis="x"):
    f = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v / 1000:.0f}k" if v else "0")
    (ax.xaxis if axis == "x" else ax.yaxis).set_major_formatter(f)


def pct(ax):
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


def band(ax, x, runs, color, label, end_label=True, fmt="{:.0f}", dy=0):
    """W&B-style line: mean over seeds, min-max shaded."""
    runs = np.asarray(runs, dtype=float)
    m = np.nanmean(runs, 0)
    ax.fill_between(x, np.nanmin(runs, 0), np.nanmax(runs, 0), color=color, alpha=0.12, lw=0)
    ax.plot(x, m, color=color, label=label)
    if end_label:
        ax.plot(x[-1], m[-1], "o", color=color, ms=7, mec="white", mew=2, zorder=5)
        ax.annotate(fmt.format(m[-1]), (x[-1], m[-1]), xytext=(8, dy), textcoords="offset points",
                    va="center", color=TEXT, fontsize=12)
    return m


def legend_top(ax, ncol=4):
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.08), ncol=ncol, handlelength=1.6,
              columnspacing=1.4, fontsize=12, borderaxespad=0)


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"))
    plt.close(fig)
    print("wrote", name)


def on_grid(hist, cond, col, grid):
    """Per-run cumulative counter interpolated onto a common env-step grid."""
    rows = []
    for _, g in hist[hist.cond == cond].groupby("run"):
        g = g.sort_values("env_steps")
        y = g[col].fillna(0).values
        # runs stop within ~100 steps of the last grid point: hold the last value
        rows.append(np.interp(grid, np.r_[0, g.env_steps], np.r_[0, y], right=y[-1]))
    return np.array(rows)


def per_bin(train, cond, col):
    t = train[train.cond == cond].pivot(index="env_steps", columns="run", values=col).sort_index()
    return t.index.values, t.values.T


# ---------------------------------------------------------------- study 0
def study0(out):
    hist = pd.read_csv(f"{R1}/training_history.csv")
    train = pd.read_csv(f"{R1}/training.csv")
    grid = np.arange(0, 400001, 5000)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.28})
    for c in ("a1", "b1"):
        band(a, grid, on_grid(hist, c, "cum_cup_hits", grid), COLOR[c], NAME[c])
        x, y = per_bin(train, c, "placed")
        band(b, x, y, COLOR[c], NAME[c], fmt="{:.0%}")
    a.set_title("Cup hits during training (cumulative)")
    b.set_title("Placed during training (per 20k steps)")
    pct(b)
    b.set_ylim(0, 1.05)
    for ax in (a, b):
        kfmt(ax)
        ax.set_xlabel("Env steps")
        ax.set_xlim(0, 430000)
    legend_top(a)
    save(fig, out, "s0_training_hits_placed")


# ---------------------------------------------------------------- study 1
def study1(out):
    train = pd.read_csv(f"{R1}/training.csv")
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for c in ("c1", "c2"):
        x, y = per_bin(train, c, "takeovers_per_ep")
        band(ax, x, y, COLOR[c], NAME[c], fmt="{:.1f}")
    ax.set_title("Human takeovers per episode during training")
    ax.set_xlabel("Env steps")
    kfmt(ax)
    ax.set_xlim(0, 440000)
    ax.set_ylim(bottom=0)
    legend_top(ax)
    save(fig, out, "s1_takeovers")

    # bare policy vs with its layer
    p = pd.read_csv(f"{R1}/per_run.csv")
    p = p[p.context == "all"]
    conds = ["a2", "b2", "c1", "c2"]
    raw = [p[(p.cond == c) & (p["mode"] == "raw")].right_path.values for c in conds]
    lay = [p[(p.cond == c) & (p["mode"] == "layer")].right_path.values for c in conds]
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    x = np.arange(len(conds))
    w = 0.34
    for i, c in enumerate(conds):
        pairs = (((-w / 2 - 0.01, lay[i], 0.35), (w / 2 + 0.01, raw[i], 1.0)) if len(lay[i])
                 else ((0.0, raw[i], 1.0),))
        for off, vals, alpha in pairs:
            m = vals.mean()
            ax.bar(x[i] + off, m, w, color=COLOR[c], alpha=alpha, zorder=3)
            ax.scatter(np.full(len(vals), x[i] + off), vals, s=14, color=TEXT, alpha=0.45, zorder=4, lw=0)
            ax.text(x[i] + off, max(m, vals.max()) + 0.025, f"{m:.0%}", ha="center", va="bottom",
                    color=TEXT, fontsize=12, fontweight="bold")
    ax.set_xticks(x, [NAME[c] + ("\n(no layer)" if not len(lay[i]) else "") for i, c in enumerate(conds)])
    ax.set_ylim(0, 1.15)
    pct(ax)
    ax.grid(axis="x", visible=False)
    ax.set_title("Right path: with the layer vs the policy alone")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GRAY, alpha=0.35, label="with its layer (shield / human)"),
                       Patch(color=GRAY, label="policy alone (layer removed)")],
              loc="lower left", bbox_to_anchor=(0, 1.08), ncol=2, fontsize=12, borderaxespad=0)
    ax.text(1.0, -0.16, "dots = seeds", transform=ax.transAxes, ha="right", color=TEXT2, fontsize=10)
    save(fig, out, "s1_layer_vs_alone")


# ---------------------------------------------------------------- study 2
def study2(out):
    e = pd.read_csv(f"{R2}/episodes.csv")
    e = e[e["mode"] == "raw"]
    e["context"] = e.context.astype(str)
    start = e[(e.cond == "s1") & (e.step == 199000)]
    ref = pd.read_csv(f"{R1}/per_run.csv")
    ref = ref[(ref.cond == "c2") & (ref["mode"] == "raw")]
    ref["context"] = ref.context.astype(str)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), sharey=True, gridspec_kw={"wspace": 0.12})
    # (x, dy) of the "start" label and end-label offsets (points) per context, to avoid the lines
    place = {1: dict(start=(1500, -0.06), dy={"s2b": 0, "s2s": 0, "s2c1": 0, "s2c": 0}),
             2: dict(start=(52000, 0.025), dy={"s2b": -9, "s2s": -8, "s2c1": 8, "s2c": 9})}
    s2 = [c for c in S2 if (e.cond == c).any()]
    for ax, ctx, title in ((axes[0], 1, "Context 1: go OVER the cup"),
                           (axes[1], 2, "Context 2: go AROUND the cup")):
        s0 = start[start.context == str(ctx)].groupby("seed").pref_success.mean()
        for c in s2:
            d = e[(e.cond == c) & (e.context == str(ctx))]
            t = d.groupby(["step", "seed"]).pref_success.mean().unstack("seed")
            x = np.r_[0, t.index.values]
            y = np.vstack([s0.reindex(t.columns).values, t.values]).T
            band(ax, x, y, COLOR[c], NAME[c], fmt="{:.0%}", dy=place[ctx]["dy"][c])
        ax.axhline(s0.mean(), color=GRAY, lw=1.6, ls=(0, (4, 3)))
        sx, sdy = place[ctx]["start"]
        ax.text(sx, s0.mean() + sdy, f"start (no preference): {s0.mean():.0%}", color=TEXT2, fontsize=11,
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
        r = ref[ref.context == str(ctx)].right_path.mean()
        ax.axhline(r, color=COLOR["c2"], lw=1.4, ls=(0, (1, 2.5)), alpha=0.8)
        ax.text(1500, r - 0.065, f"C2 from scratch, 400k: {r:.0%}", color=TEXT2, fontsize=11,
                bbox=dict(fc="white", ec="none", pad=1, alpha=0.85))
        ax.set_title(title)
        ax.set_xlabel("Fine-tune env steps")
        kfmt(ax)
        ax.set_xlim(0, 112000)
        ax.set_ylim(0, 1.05)
        pct(ax)
    axes[0].set_ylabel("Right path (policy alone)")
    legend_top(axes[0], ncol=len(s2))
    save(fig, out, "s2_finetune_curves")

    hist = pd.read_csv(f"{R2}/training_history.csv")
    hist["violations"] = hist.cum_cup_hits.fillna(0) + hist.c2_cum_rule_broken.fillna(0)
    grid = np.arange(0, 100001, 2000)
    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"wspace": 0.28})
    for c in s2:
        band(a, grid, on_grid(hist, c, "violations", grid), COLOR[c], NAME[c], dy={"s2s": -8, "s2c1": 8}.get(c, 0))
    for c in [c for c in s2 if c not in ("s2b", "s2s")]:  # takeovers: intervention conditions only
        band(b, grid, on_grid(hist, c, "cum_interventions", grid), COLOR[c], NAME[c])
    a.set_title("Violations while fine-tuning (cumulative)")
    a.text(0, -0.22, "violations = cup hits + context-2 passes over the cup", transform=a.transAxes,
           color=TEXT2, fontsize=10)
    b.set_title("Human takeovers (cumulative)")
    for ax in (a, b):
        kfmt(ax)
        ax.set_xlabel("Fine-tune env steps")
        ax.set_xlim(0, 112000)
        ax.set_ylim(bottom=0)
    legend_top(a, ncol=len(s2))
    b.legend(loc="upper left", fontsize=11)
    save(fig, out, "s2_violations_takeovers")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    style()
    study0(args.out)
    study1(args.out)
    study2(args.out)
    study3(args.out)




# ---------------------------------------------------------------- study 3
def study3_table():
    """Per seed x context outcome rates for the no-training layers (7 cm zone) and references."""
    import glob
    import re
    rows = []
    e = pd.read_csv(f"{R2}/episodes.csv")
    e["context"] = e.context.astype(str)
    e["timeout"] = (1 - e.success) * (1 - e.cup_hit)

    def add(name, df):
        for (seed, ctx), g in df.groupby(["seed", "context"]):
            rows.append(dict(method=name, seed=int(seed), context=str(ctx), placed=g.success.mean(),
                             right=g.pref_success.mean(), hit=g.cup_hit.mean(), timeout=g.timeout.mean()))

    add("Policy alone", e[(e.cond == "s1") & (e.step == 199000) & (e["mode"] == "raw")])
    add("FC2 (fine-tuned)", e[(e.cond == "s2c") & (e.step == 99000) & (e["mode"] == "raw")])
    # D1 / D1 + escape: context 1 from the analysis (zone unchanged), context 2 with the 7 cm zone
    for name, mode, tag in (("D1 shield", "layer", "shield"), ("D1 + escape", "escape", "escape")):
        add(name, e[(e.cond == "s1") & (e.step == 199000) & (e["mode"] == mode) & (e.context == "1")])
        for f in sorted(glob.glob(os.path.join(HERE, "logs/tall7/s1_s*.log"))):
            seed = int(re.findall(r"s1_s(\d)", f)[0])
            for line in open(f):
                m = re.match(rf"c=2 {tag}\s+placed\s+(\d+)%\s+right\s+(\d+)%\s+hit\s+(\d+)%\s+timeout\s+(\d+)%", line)
                if m:
                    p, r, h, t = (int(v) / 100 for v in m.groups())
                    rows.append(dict(method=name, seed=seed, context="2", placed=p, right=r, hit=h, timeout=t))
    for name, pat in (("E1 steering", "e_s*.csv"), ("E2 steering, wider", "eplus_s*.csv")):
        for f in sorted(glob.glob(os.path.join(HERE, "results/steer", pat))):
            d = pd.read_csv(f)
            d["seed"] = int(d.run.iloc[0][-1])
            d["context"] = d.context.astype(str)
            d = d.rename(columns={"placed": "success", "right_path": "pref_success"})
            d["timeout"] = (1 - d.success) * (1 - d.cup_hit)
            add(name, d)
    t = pd.DataFrame(rows)
    t["wrong"] = t.placed - t.right
    return t


METHODS = ["Policy alone", "D1 shield", "D1 + escape", "E1 steering", "E2 steering, wider", "FC2 (fine-tuned)"]


def study3(out):
    t = study3_table()
    t.to_csv(os.path.join(out, "s3_outcomes_per_seed.csv"), index=False)
    seg = [("right", "#008a17", "right path"), ("wrong", "#bdbdbd", "placed, wrong path"),
           ("timeout", "#4d4d4d", "stuck / timed out"), ("hit", "#ec4647", "cup hit")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True, gridspec_kw={"wspace": 0.12})
    for ax, ctx, title in ((axes[0], "1", "Context 1: go OVER"), (axes[1], "2", "Context 2: go AROUND")):
        m = t[t.context == ctx].groupby("method")[["right", "wrong", "timeout", "hit"]].mean().reindex(METHODS)
        y = np.arange(len(METHODS))[::-1]
        left = np.zeros(len(METHODS))
        for k, col, lab in seg:
            v = m[k].values
            ax.barh(y, v, left=left, height=0.6, color=col, label=lab, edgecolor="white", linewidth=2)
            for yi, li, vi in zip(y, left, v):
                if vi >= 0.08:
                    ax.text(li + vi / 2, yi, f"{vi:.0%}", ha="center", va="center", fontsize=11,
                            color="white" if k in ("right", "timeout", "hit") else TEXT)
            left += v
        ax.set_yticks(y, METHODS)
        ax.tick_params(axis="y", labelleft=(ctx == "1"))
        ax.set_axisbelow(True)
        ax.set_xlim(0, 1.0)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="y", visible=False)
        ax.set_title(title)
    axes[0].legend(loc="lower left", bbox_to_anchor=(0, 1.1), ncol=4, fontsize=12, borderaxespad=0)
    fig.text(0.5, -0.04, "Same stage-1 policy in every row except FC2; no training. 5 seeds x 100 episodes per "
             "context. Keep-out zone 7 cm in context 2.", ha="center", color=TEXT2, fontsize=10.5)
    save(fig, out, "s3_outcomes")
    # summary table for the slide (pooled over contexts: mean over seeds of the per-seed pooled rate)
    s = t.groupby(["method", "seed"])[["placed", "right", "hit", "timeout"]].mean().groupby("method")
    tab = s.mean().join(s.std(), rsuffix="_std").reindex(METHODS)
    ctx = t.groupby(["method", "context"]).right.mean().unstack().reindex(METHODS)
    tab["c1_right"], tab["c2_right"] = ctx["1"], ctx["2"]
    print(tab.round(3).to_string())
    tab.round(4).to_csv(os.path.join(out, "s3_summary.csv"))


if __name__ == "__main__":
    main()
