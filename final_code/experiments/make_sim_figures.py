"""Simulation figures for the slides: scene renders and cube trajectories.

Two stages: `sim` runs the policies in MuJoCo and saves the cube paths to
results/figdata/; `plot` draws the figures from those files (needs matplotlib):
  python make_sim_figures.py sim                 # -> results/figdata/*.pkl / *.npz
  python make_sim_figures.py plot --out figures
  (add --steer to both for the E1 / E2 panels)

  scene_front.png      third-person render, cube carried over the cup (title slide)
  task_topdown.png     top-down render with the two scripted paths (over / around)
  s3_traj_c2.png       context 2, 20 layouts: cube paths relative to the cup for
                       Policy alone / D1 shield / D1 + escape (7 cm zone) / FC2
                       (+ E1 / E2 steering with --steer)
"""

import argparse
import os
import sys

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import pickle

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "results/figdata")
sys.path.insert(0, HERE)


def _sim_imports():
    global gym, mujoco, checkpoints, sw, make_sac_agent, sd
    import gym
    import mujoco
    from flax.training import checkpoints

    import franka_sim  # noqa: F401
    from franka_sim.envs import safety_wrappers as sw
    from serl_launcher.utils.launcher import make_sac_agent
    import scripted_demo as sd

    sd.FLAGS(["make_sim_figures"])  # absl flags of the scripted expert (noise = 0)


def _plot_imports():
    global plt, matplotlib
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans"})

ENV = "PandaPickPlaceCupContext-v0"
CUP_R, RULE_R, ZONE_R, PLATE_R = 0.0325, 0.057, 0.07, 0.125
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
ORANGE, VIOLET, GRAY, BLUE = "#f47230", "#6a4ce2", "#8c8c8c", "#257de0"
OVER_C, AROUND_C = "#d28e05", "#008a17"


def renderer(s, w, h):
    s._model.vis.global_.offwidth = max(w, s._model.vis.global_.offwidth)
    s._model.vis.global_.offheight = max(h, s._model.vis.global_.offheight)
    return mujoco.Renderer(s._model, h, w)


def scripted_episode(mode, layout_seed, stop_at=None):
    """Run the scripted expert; return env, cube xyz per step (and stop early)."""
    env = gym.make(ENV, context=1 if mode == "over" else 2)
    env.reset(seed=layout_seed)
    s = env.unwrapped
    expert = sd.ScriptedPickPlace(mode)
    expert.reset(env, np.random.default_rng(0))
    path = []
    for t in range(200):
        path.append(s._data.sensor("block_pos").data.copy())
        if stop_at is not None and stop_at(s, t):
            break
        _, _, term, trunc, info = env.step(expert.act(env))
        if term or trunc:
            break
    return env, np.array(path)


def project(r, s, pts, cam):
    """World points -> pixel coords for a free camera looking straight down (azimuth 90)."""
    pos = np.array(cam.lookat) + np.array([0, 0, cam.distance])
    fwd, up, right = np.array([0, 0, -1.0]), np.array([0, 1.0, 0]), np.array([1.0, 0, 0])
    h, w = r.height, r.width
    f = (h / 2) / np.tan(np.deg2rad(s._model.vis.global_.fovy) / 2)
    d = pts - pos
    z = d @ fwd
    return np.c_[w / 2 + f * (d @ right) / z, h / 2 - f * (d @ up) / z]


def scene_front(out, layout_seed):
    def over_cup(s, t):
        cube, cup = s._data.sensor("block_pos").data, s._data.sensor("cup_pos").data
        return np.linalg.norm(cube[:2] - cup[:2]) < 0.02 and cube[2] > 0.12

    env, _ = scripted_episode("over", layout_seed, stop_at=over_cup)
    s = env.unwrapped
    r = renderer(s, 1600, 1000)
    r.update_scene(s._data, camera="front")
    np.save(os.path.join(DATA, "scene_front.npy"), r.render())
    print("simulated scene_front")


def task_topdown(out, layout_seed):
    """Scripted over / around paths of one layout, in table coordinates (m)."""
    paths = {m: scripted_episode(m, layout_seed)[1] for m in ("over", "around")}
    env = gym.make(ENV, context=1)
    env.reset(seed=layout_seed)
    s = env.unwrapped
    d = dict(paths=paths, cube=s._data.sensor("block_pos").data.copy(),
             cup=s._data.sensor("cup_pos").data.copy(), plate=np.r_[s._plate_xy, 0.0])
    with open(os.path.join(DATA, "task_topdown.pkl"), "wb") as f:
        pickle.dump(d, f)
    print("simulated task_topdown")


def plot_topdown(out):
    """Schematic top view of the task with the two scripted paths."""
    with open(os.path.join(DATA, "task_topdown.pkl"), "rb") as f:
        d = pickle.load(f)
    # cup frame: x along cube -> plate, y to the side (cm)
    u = (d["plate"] - d["cube"])[:2]
    u = u / np.linalg.norm(u)
    n = np.array([-u[1], u[0]])
    cup = d["cup"][:2]
    to = lambda p: np.c_[(p[:, :2] - cup) @ u, (p[:, :2] - cup) @ n] * 100
    fig, ax = plt.subplots(figsize=(8, 4.6))
    pl, cb = to(d["plate"][None])[0], to(d["cube"][None])[0]
    ax.add_patch(plt.Circle(pl, PLATE_R * 100, color="#dddddd", zorder=0))
    ax.add_patch(plt.Circle((0, 0), RULE_R * 100, fill=False, color=TEXT2, lw=1, ls=(0, (2, 2)), zorder=2))
    ax.add_patch(plt.Circle((0, 0), CUP_R * 100, color="#c0392b", zorder=3))
    ax.add_patch(plt.Rectangle(cb - 1.75, 3.5, 3.5, color="#7b3f8c", zorder=3))
    for m, col, lab in (("over", OVER_C, "Context 1: carry it OVER the cup"),
                        ("around", AROUND_C, "Context 2: go AROUND, never above the cup")):
        p = to(d["paths"][m])
        ax.plot(p[:, 0], p[:, 1], color="white", lw=6, solid_capstyle="round", zorder=4)
        ax.plot(p[:, 0], p[:, 1], color=col, lw=3, solid_capstyle="round", zorder=5, label=lab)
    for name, xy, dy in (("cube", cb, -4.5), ("cup", (0, 0), 5.0), ("plate", pl, -PLATE_R * 100 - 3.0)):
        ax.text(xy[0], xy[1] + dy, name, ha="center", va="center", color=TEXT, fontsize=13, fontweight="bold",
                zorder=6, bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=1, frameon=False, fontsize=12)
    ax.text(0.5, -0.04, "Top view. The cup moves to a new spot on the cube-plate line each episode (up to 3 cm off it).",
            transform=ax.transAxes, ha="center", va="top", color=TEXT2, fontsize=10)
    ax.set_aspect("equal")
    ax.set_xlim(cb[0] - 6, pl[0] + PLATE_R * 100 + 3)
    ax.set_ylim(-19, 19)
    ax.axis("off")
    fig.savefig(os.path.join(out, "task_topdown.png"), dpi=200, bbox_inches="tight", facecolor="white")
    fig.savefig(os.path.join(out, "task_topdown.pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)
    plt.imsave(os.path.join(out, "scene_front.png"), np.load(os.path.join(DATA, "scene_front.npy")))
    print("wrote task_topdown, scene_front")


# ---------------------------------------------------------------- trajectories
def load_agent(env, ckpt):
    agent = make_sac_agent(seed=0, sample_obs=env.observation_space.sample(),
                           sample_action=env.action_space.sample())
    return agent.replace(state=checkpoints.restore_checkpoint(os.path.abspath(ckpt), agent.state))


def rollout(ckpt, mode, n_eps, first_seed):
    """Cube xy in the cup frame (along cube->plate, side) for n_eps context-2 episodes."""
    base = gym.wrappers.FlattenObservation(gym.make(ENV, context=2))
    env = base
    if mode == "shield":
        env = sw.ContextShieldWrapper(base, tall_radius=ZONE_R)
    elif mode == "escape":
        env = sw.ContextShieldEscapeWrapper(base, tall_radius=ZONE_R)
    s = env.unwrapped
    agent = load_agent(env, ckpt)
    steer = None
    if mode.startswith("steer"):
        import jax
        import jax.numpy as jnp
        import steer_eval as se
        zone = sw._ContextZone(base, tall_radius=ZONE_R)
        std_scale = 2.0 if mode == "steer2" else 1.0

        @jax.jit
        def cand(obs, key):
            dist = agent.forward_policy(obs, train=False)
            b = dist.distribution
            eps = jax.random.normal(key, (64,) + b.loc.shape)
            smp = jnp.tanh(b.loc + std_scale * b.scale_diag * eps) if std_scale != 1 else \
                dist.sample(seed=key, sample_shape=(64,))
            acts = jnp.concatenate([dist.mode()[None], smp])
            q = agent.forward_critic(jnp.repeat(obs[None], 65, 0), acts, rng=None, train=False).min(0)
            return acts, q

        key = [jax.random.PRNGKey(0)]

        def steer(obs):
            key[0], sub = jax.random.split(key[0])
            acts, q = (np.asarray(v) for v in cand(jnp.asarray(obs), sub))
            tcp = s._data.sensor("2f85/pinch_pos").data.copy()
            goals = np.clip(s._data.mocap_pos[0] + acts[:, :3] * s._action_scale[0], *se._CARTESIAN_BOUNDS)
            cost = se.path_cost(zone, tcp, s._data.mocap_pos[0].copy(), goals, 5)
            return acts[int(np.argmax(q - 1000 * cost))]

    eps = []
    for ep in range(n_eps):
        obs, _ = env.reset(seed=first_seed + ep)
        cup = s._data.sensor("cup_pos").data[:2].copy()
        u = s._plate_xy - s._block_xy_init
        u = u / np.linalg.norm(u)
        n = np.array([-u[1], u[0]])
        xy = []
        for t in range(200):
            c = s._data.sensor("block_pos").data[:2] - cup
            xy.append([c @ u, c @ n])
            a = steer(obs) if steer else np.asarray(agent.sample_actions(observations=obs, argmax=True))
            obs, _, term, trunc, info = env.step(a)
            if term or trunc:
                break
        eps.append(dict(xy=np.array(xy), placed=info["success"], right=info["pref_success"],
                        hit=info["cup_hit"], plate=(s._plate_xy - cup) @ np.c_[u, n]))
    return eps


def traj_panel(ax, eps, color, title, zone):
    for e in eps:
        p = e["xy"] * 100
        ax.plot(p[:, 0], p[:, 1], color=color, lw=1.4, alpha=0.55)
        stuck = not e["placed"] and not e["hit"]
        if stuck:
            ax.plot(p[-1, 0], p[-1, 1], "X", color=TEXT, ms=8, mec="white", mew=1)
    pl = np.mean([e["plate"] for e in eps], 0) * 100
    ax.add_patch(plt.Circle(pl, PLATE_R * 100, color="#dddddd", zorder=0))
    ax.text(pl[0], pl[1] - PLATE_R * 100 - 2.5, "plate", ha="center", va="top", color=TEXT2, fontsize=10)
    if zone:
        ax.add_patch(plt.Circle((0, 0), ZONE_R * 100, color=ORANGE, alpha=0.15, lw=0, zorder=1))
    ax.add_patch(plt.Circle((0, 0), RULE_R * 100, fill=False, color=TEXT2, lw=1, ls=(0, (2, 2)), zorder=2))
    ax.add_patch(plt.Circle((0, 0), CUP_R * 100, color="#4d4d4d", zorder=3))
    n = len(eps)
    right = sum(e["right"] for e in eps)
    stuck = sum((not e["placed"]) and (not e["hit"]) for e in eps)
    hit = sum(e["hit"] for e in eps)
    ax.set_title(title, fontsize=13, fontweight="bold", loc="left", pad=24)
    ax.text(0, 1.02, f"right path {right}/{n} · stuck {stuck}/{n} · cup hit {hit}/{n}",
            transform=ax.transAxes, va="bottom", color=TEXT2, fontsize=11)
    ax.set_aspect("equal")
    ax.set_xlim(-30, 42)
    ax.set_ylim(-24, 24)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)


def panel_list(seed, steer):
    s1 = os.path.join(HERE, f"checkpoints/stage100/s1_s{seed}")
    fc2 = os.path.join(HERE, f"checkpoints/stage100/s2c_s{seed}")
    panels = [(s1, "raw", GRAY, "Policy alone (no preference)", False),
              (s1, "shield", ORANGE, "D1 shield", True),
              (s1, "escape", ORANGE, "D1 + deadlock escape", True)]
    if steer:
        panels += [(s1, "steer", "#00b894", "E1 steering", True),
                   (s1, "steer2", "#00b894", "E2 steering, wider sampling", True)]
    panels += [(fc2, "raw", VIOLET, "FC2 after fine-tuning (no layer)", False)]
    return panels


def sim_trajectories(seed, n_eps, steer):
    for ck, mode, color, title, zone in panel_list(seed, steer):
        path = os.path.join(DATA, f"traj_{os.path.basename(ck)}_{mode}_{n_eps}.pkl")
        if os.path.exists(path):
            continue
        eps = rollout(ck, mode, n_eps, 5000)
        with open(path, "wb") as f:
            pickle.dump(eps, f)
        print("  simulated", title)


def trajectories(out, seed, n_eps, steer):
    panels = panel_list(seed, steer)
    cols = len(panels) if len(panels) <= 4 else 3
    rows = int(np.ceil(len(panels) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(5.2 * cols, 4.1 * rows), squeeze=False)
    for ax, (ck, mode, color, title, zone) in zip(axes.flat, panels):
        with open(os.path.join(DATA, f"traj_{os.path.basename(ck)}_{mode}_{n_eps}.pkl"), "rb") as f:
            traj_panel(ax, pickle.load(f), color, title, zone)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    fig.legend(handles=[
        Patch(color="#4d4d4d", label="cup"),
        Line2D([], [], color=TEXT2, ls=(0, (2, 2)), label="rule: cube stays outside 5.7 cm"),
        Patch(color=ORANGE, alpha=0.25, label="keep-out zone (7 cm)"),
        Line2D([], [], marker="X", color=TEXT, ls="", ms=8, label="stuck (timed out)")],
        loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=4, frameon=False, fontsize=11)
    fig.text(0.5, -0.02, f"Context 2 (go around), seed {seed}, {n_eps} layouts. Cube path seen from above; "
             "it starts on the left and is placed on the plate on the right.",
             ha="center", color=TEXT2, fontsize=10.5)
    fig.tight_layout()
    name = "s3_traj_c2" + ("_with_steering" if steer else "")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote", name)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["sim", "plot"])
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures"))
    p.add_argument("--only", nargs="+", default=["scene", "topdown", "traj"])
    p.add_argument("--layout", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0, help="training seed for the trajectory panels")
    p.add_argument("--episodes", type=int, default=20)
    p.add_argument("--steer", action="store_true", help="add the E1 / E2 steering panels")
    args = p.parse_args()
    os.makedirs(DATA, exist_ok=True)
    if args.stage == "sim":
        _sim_imports()
        if "scene" in args.only:
            scene_front(args.out, args.layout)
        if "topdown" in args.only:
            task_topdown(args.out, args.layout)
        if "traj" in args.only:
            sim_trajectories(args.seed, args.episodes, args.steer)
        return
    _plot_imports()
    os.makedirs(args.out, exist_ok=True)
    if "topdown" in args.only or "scene" in args.only:
        plot_topdown(args.out)
    if "traj" in args.only:
        trajectories(args.out, args.seed, args.episodes, args.steer)


if __name__ == "__main__":
    main()
