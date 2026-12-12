"""Concept diagrams for the slides (matplotlib, no data).

  python make_diagrams.py --out figures

  diagram_where_preference.png   where the preference enters (Study 1: A1 / B1 / C1 / C2)
  diagram_timeline.png           Study 2 / 3 design: stage 1, fine-tunes, no-training layers
  diagram_deploy_layers.png      Study 3: shield, shield + escape, steering
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
GRAY, TEXT, TEXT2, LIGHT = "#8c8c8c", "#191919", "#666666", "#f2f2f2"
RED = "#c0392b"
plt.rcParams.update({"font.family": "DejaVu Sans"})


def box(ax, xy, w, h, text, fc=LIGHT, ec="none", color=TEXT, size=13, weight="bold", r=0.08):
    ax.add_patch(FancyBboxPatch((xy[0] - w / 2, xy[1] - h / 2), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                fc=fc, ec=ec, lw=1.5))
    ax.text(*xy, text, ha="center", va="center", color=color, fontsize=size, fontweight=weight)


def arrow(ax, a, b, color=TEXT2, lw=1.8, style="-|>", rad=0.0, ls="-"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle=style, mutation_scale=16, color=color, lw=lw,
                                 connectionstyle=f"arc3,rad={rad}", linestyle=ls, shrinkA=2, shrinkB=2))


def tag(ax, xy, text, color, ha="left"):
    ax.text(*xy, text, ha=ha, va="center", fontsize=11.5, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.35,rounding_size=0.2", fc="white", ec=color, lw=2))


def save(fig, out, name):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def where_preference(out):
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.6)
    ax.axis("off")
    P, L, E, B = (1.5, 3.0), (5.5, 3.0), (9.9, 3.0), (5.5, 0.75)
    box(ax, P, 2.2, 1.0, "Policy\n(SAC)")
    box(ax, L, 2.2, 1.0, "Layer\n(optional)", fc="white", ec=GRAY)
    box(ax, E, 2.8, 1.0, "Robot + cup task")
    box(ax, B, 2.6, 0.75, "Replay buffer", size=12)
    arrow(ax, (P[0] + 1.1, P[1]), (L[0] - 1.1, L[1]))
    ax.text((P[0] + L[0]) / 2, P[1] - 0.3, "action", ha="center", color=TEXT2, fontsize=11)
    arrow(ax, (L[0] + 1.1, L[1]), (E[0] - 1.4, E[1]))
    ax.text((L[0] + E[0]) / 2 + 0.15, L[1] - 0.3, "executed action", ha="center", color=TEXT2, fontsize=11)
    # observation loop over the top
    ax.plot([E[0], E[0]], [E[1] + 0.5, 4.95], color=TEXT2, lw=1.8)
    ax.plot([E[0], P[0]], [4.95, 4.95], color=TEXT2, lw=1.8)
    arrow(ax, (P[0], 4.95), (P[0], P[1] + 0.5))
    ax.text((P[0] + E[0]) / 2, 5.1, "state + context c  (c = 1: go over,  c = 2: go around)", ha="center",
            color=TEXT2, fontsize=11)
    # transitions to the buffer, training back to the policy
    ax.plot([E[0], E[0]], [E[1] - 0.5, B[1]], color=TEXT2, lw=1.8)
    arrow(ax, (E[0], B[1]), (B[0] + 1.3, B[1]))
    ax.text(E[0] + 0.12, 1.55, "transition\n+ reward", ha="left", va="center", color=TEXT2, fontsize=11)
    ax.plot([B[0] - 1.3, P[0]], [B[1], B[1]], color=TEXT2, lw=1.8)
    arrow(ax, (P[0], B[1]), (P[0], P[1] - 0.5))
    ax.text(P[0] - 0.12, 1.55, "train", ha="right", va="center", color=TEXT2, fontsize=11)
    # where each condition puts the preference
    tag(ax, (L[0], 4.25), "B1: shield blocks moves that break the rule", ORANGE, ha="center")
    tag(ax, (L[0] - 1.0, 1.95), "C1: human takes over\nand corrects the path", AQUA, ha="center")
    tag(ax, (E[0] + 0.15, 0.25), "A1: preference written into the reward", BLUE, ha="center")
    ax.annotate("", xy=(B[0] + 0.85, B[1] + 0.38), xytext=(L[0] + 0.85, L[1] - 0.5),
                arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=2.2, ls="--", mutation_scale=16))
    tag(ax, (P[0] - 0.9, 0.25), "C2: C1 + overridden action stored with reward -1", VIOLET)
    save(fig, out, "diagram_where_preference")


def timeline(out):
    fig, ax = plt.subplots(figsize=(13, 5.4))
    ax.set_xlim(-10, 520)
    ax.set_ylim(-0.6, 6.4)
    ax.axis("off")
    # Study 1 reference bar
    ax.add_patch(FancyBboxPatch((0, 5.5), 400, 0.5, boxstyle="round,pad=0,rounding_size=0.1", fc=LIGHT, ec="none"))
    ax.text(6, 5.75, "Study 1: preference known from the start, trained from scratch (400k)", va="center",
            fontsize=12, color=TEXT)
    # stage 1
    ax.add_patch(FancyBboxPatch((0, 3.0), 196, 1.1, boxstyle="round,pad=0,rounding_size=0.1", fc="#e0e0e0", ec="none"))
    ax.text(98, 3.75, "Stage 1 (200k)", ha="center", fontsize=13, fontweight="bold", color=TEXT)
    ax.text(98, 3.32, "cup penalty only; it sees c,\nbut the reward ignores c", ha="center", va="center",
            fontsize=10.5, color=TEXT2, linespacing=1.2)
    ax.plot([200], [3.55], "o", color=TEXT, ms=11, zorder=5)
    ax.text(98, 2.8, "its final checkpoint starts every branch", ha="center", va="top", fontsize=10.5,
            color=TEXT2)
    # study 2 branches
    br = [("FA1  fine-tune with the preference reward", BLUE, ""),
          ("FB1  fine-tune with the shield", ORANGE, "  (not run)"),
          ("FC1  fine-tune with human takeovers", AQUA, "  (seed 0 only)"),
          ("FC2  takeovers + penalty -1", VIOLET, "")]
    ax.text(208, 5.05, "Study 2: preference found later, fine-tune 100k", fontsize=12, fontweight="bold")
    for i, (lab, col, note) in enumerate(br):
        y = 4.6 - i * 0.42
        ax.plot([200, 208], [3.55, y], color=col, lw=1.6)
        ax.add_patch(FancyBboxPatch((208, y - 0.16), 100, 0.32, boxstyle="round,pad=0,rounding_size=0.08",
                                    fc=col, ec="none", alpha=0.35 if note else 0.9))
        ax.text(314, y, lab + note, va="center", fontsize=11, color=TEXT)
    # study 3
    ax.text(208, 2.05, "Study 3: robot already at home, no training (a layer at deployment)", fontsize=12,
            fontweight="bold")
    for i, (lab, col) in enumerate((("D1  shield", ORANGE), ("D1 + deadlock escape", ORANGE),
                                    ("E1 / E2  steering", AQUA))):
        y = 1.6 - i * 0.42
        ax.plot([200, 212], [3.55, y], color=col, lw=1.6)
        ax.plot([212], [y], marker="D", ms=8, color=col)
        ax.text(222, y, lab, va="center", fontsize=11, color=TEXT)
    for x in (0, 100, 200, 300, 400):
        ax.plot([x, x], [-0.05, 0.08], color=TEXT2, lw=1)
        ax.text(x, -0.2, f"{x}k" if x else "0", ha="center", va="top", fontsize=11, color=TEXT2)
    ax.plot([0, 400], [0.0, 0.0], color=TEXT2, lw=1)
    ax.text(410, 0.0, "env steps", va="center", fontsize=11, color=TEXT2)
    save(fig, out, "diagram_timeline")


def deploy_layers(out):
    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.8), gridspec_kw={"wspace": 0.25})
    zone_r = 1.0
    for ax, title, sub in zip(axes, ("D1  shield", "D1 + deadlock escape", "E1 / E2  steering"),
                              ("cuts the part of a move that enters\nthe zone; a head-on move leaves\nnothing, so the arm is stuck",
                               "stuck for 3 steps: a scripted\ndetour takes over, then hands\ncontrol back to the policy",
                               "sample many actions from the policy,\nscore Q(s, a) - cost(rule),\nrun the best one")):
        ax.set_xlim(-2.6, 2.6)
        ax.set_ylim(-2.0, 2.0)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.add_patch(Circle((0, 0), zone_r, color=ORANGE, alpha=0.15, lw=0))
        ax.add_patch(Circle((0, 0), 0.45, color=RED))
        ax.text(0, 0, "cup", ha="center", va="center", color="white", fontsize=10, fontweight="bold")
        ax.set_title(title, loc="left", fontsize=14, fontweight="bold", pad=52)
        ax.text(0, 1.03, sub, transform=ax.transAxes, va="bottom", fontsize=10.5, color=TEXT2)
    hand = np.array([-1.65, 0.0])
    # shield
    ax = axes[0]
    ax.plot(*hand, "o", color=TEXT, ms=10)
    arrow(ax, hand, (-0.55, 0.0), color=GRAY, lw=2, ls="--")
    ax.text(-1.1, 0.25, "policy's move", ha="center", fontsize=10, color=TEXT2)
    ax.plot(-zone_r, 0, "X", color=TEXT, ms=13, mec="white")
    ax.text(-1.05, -0.45, "executed: nothing\n(pinned at the edge)", ha="center", va="top", fontsize=10, color=TEXT)
    # escape
    ax = axes[1]
    ax.plot(-zone_r - 0.02, 0, "o", color=TEXT, ms=10)
    th = np.linspace(np.pi, 2 * np.pi, 40)
    r = zone_r + 0.12
    ax.plot(r * np.cos(th), r * np.sin(th), color=ORANGE, lw=3)
    arrow(ax, (r * np.cos(th[-3]), r * np.sin(th[-3])), (r, 0.05), color=ORANGE, lw=3)
    ax.text(0, -1.45, "scripted detour", ha="center", fontsize=10.5, color=TEXT)
    arrow(ax, (r, 0.05), (2.2, 0.05), color=GRAY, lw=2, ls="--")
    ax.text(1.75, 0.3, "policy again", ha="center", fontsize=10, color=TEXT2)
    # steering
    ax = axes[2]
    ax.plot(*hand, "o", color=TEXT, ms=10)
    rng = np.random.default_rng(3)
    for ang in np.r_[np.linspace(-0.5, 0.5, 9)]:
        d = np.array([np.cos(ang), np.sin(ang)]) * 1.25
        end = hand + d
        # does the 3-step extension cross the zone?
        crosses = abs(np.sin(ang)) < 0.36
        if crosses:
            ax.plot([hand[0], end[0]], [hand[1], end[1]], color=GRAY, lw=1.4, alpha=0.7)
            ax.plot(*end, "x", color=RED, ms=7, mew=2)
        else:
            best = ang < -0.43
            ax.plot([hand[0], end[0]], [hand[1], end[1]], color=AQUA if best else GRAY, lw=3 if best else 1.4)
            if best:
                ax.text(end[0] + 0.1, end[1] - 0.15, "chosen", fontsize=10.5, color=TEXT, va="top")
    ax.text(-1.65, 0.9, "candidates from the policy", ha="center", fontsize=10, color=TEXT2)
    ax.text(0.3, -1.75, "x = predicted path enters the zone", ha="center", fontsize=10, color=TEXT2)
    save(fig, out, "diagram_deploy_layers")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    where_preference(args.out)
    timeline(args.out)
    deploy_layers(args.out)


if __name__ == "__main__":
    main()
