"""One result video per condition (MP4, rendered offscreen) for the slides.

  MUJOCO_GL=egl python make_videos.py --out videos
  ... make_videos.py --only FC2 D1      # some conditions only
  ... make_videos.py --only A1 --plain --out videos/plain   # no text, c=1 / c=2 apart

Every video uses the seed-0 checkpoint of its condition and the SAME layouts
(cube, cup, plate positions; not picked per condition). Context conditions
play context 1 (go over the cup) and then context 2 (go around it); the
no-context conditions A0 / B0 play two layouts. Each episode stops 0.6 s
after the cube rests on the plate (or at the 200-step limit) and its outcome
is shown for --hold seconds. Played --slowdown x slower than real time.

Trained conditions are played as the policy alone (no layer), as in the main
evaluation. D1 / D1 + escape run the stage-1 policy with the 7 cm context
shield, E1 / E2 with steering (64 samples, lam 1000, horizon 5; E2 std x2).

Deck name -> code: A0 a1, B0 b1, A1 a2, B1 b2, C1 c1, C2 c2 (study 1, 400k);
S1 s1, FA1 s2b, FB1 s2s, FC1 s2c1, FC2 s2c (study 2, +100k); D1 / D1 +
escape / E1 / E2 = s1 with a deployment layer (study 3).
"""

import argparse
import os

os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("MUJOCO_GL", "egl")

import gym
import imageio
import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from flax.training import checkpoints
from PIL import Image, ImageDraw, ImageFont

import franka_sim  # noqa: F401
from franka_sim.envs import safety_wrappers as sw
from serl_launcher.utils.launcher import make_sac_agent
import steer_eval as se

HERE = os.path.dirname(os.path.abspath(__file__))
CTX_ENV, NOCTX_ENV = "PandaPickPlaceCupContext-v0", "PandaPickPlaceCupRandCup-v0"
ZONE_R = 0.07
W, H, BAR = 960, 600, 64
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
FONT_R = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
GOOD, BAD, WARN = (0, 138, 23), (200, 40, 40), (180, 110, 0)

# key -> (file name, checkpoint dir (seed via {s}), context env?, mode, title)
CONDITIONS = {
    "A0": ("study1_A0_reward_no_context", "sweep/a1_s{s}", False, "raw",
           "A0: reward only, no context (400k)"),
    "B0": ("study1_B0_shield_no_context", "sweep/b1_s{s}", False, "raw",
           "B0: trained with shield, no context (400k)"),
    "A1": ("study1_A1_reward", "sweep/a2_s{s}", True, "raw", "A1: preference in the reward (400k)"),
    "B1": ("study1_B1_shield", "sweep/b2_s{s}", True, "raw", "B1: trained with context shield (400k)"),
    "C1": ("study1_C1_intervention", "sweep/c1_s{s}", True, "raw", "C1: trained with intervention (400k)"),
    "C2": ("study1_C2_intervention_penalty", "sweep/c2_s{s}", True, "raw",
           "C2: intervention + penalty (400k)"),
    "S1": ("study2_S1_stage1_policy", "stage100/s1_s{s}", True, "raw",
           "Stage-1 policy alone (no preference, 200k)"),
    "FA1": ("study2_FA1_finetune_reward", "stage100/s2b_s{s}", True, "raw",
            "FA1: fine-tuned, preference in the reward (+100k)"),
    "FB1": ("study2_FB1_finetune_shield", "stage100/s2s_s{s}", True, "raw",
            "FB1: fine-tuned with context shield (+100k)"),
    "FC1": ("study2_FC1_finetune_intervention", "stage100/s2c1_s{s}", True, "raw",
            "FC1: fine-tuned with intervention (+100k)"),
    "FC2": ("study2_FC2_finetune_intervention_penalty", "stage100/s2c_s{s}", True, "raw",
            "FC2: fine-tuned, intervention + penalty (+100k)"),
    "D1": ("study3_D1_shield", "stage100/s1_s{s}", True, "shield", "D1: stage-1 policy + context shield"),
    "D1esc": ("study3_D1_shield_escape", "stage100/s1_s{s}", True, "escape",
              "D1 + escape: shield with deadlock escape"),
    "E1": ("study3_E1_steering", "stage100/s1_s{s}", True, "steer1", "E1: steering (no training)"),
    "E2": ("study3_E2_steering_wide", "stage100/s1_s{s}", True, "steer2",
           "E2: steering, wider sampling"),
}

_agents = {}


def agent_for(ckpt, env):
    if ckpt not in _agents:
        a = make_sac_agent(seed=0, sample_obs=env.observation_space.sample(),
                           sample_action=env.action_space.sample())
        _agents[ckpt] = a.replace(state=checkpoints.restore_checkpoint(ckpt, a.state))
    return _agents[ckpt]


def make_policy(agent, mode, base, s, rng_seed=0):
    if not mode.startswith("steer"):
        return lambda obs: np.asarray(agent.sample_actions(observations=obs, argmax=True))
    zone = sw._ContextZone(base, tall_radius=ZONE_R)
    std_scale = 2.0 if mode == "steer2" else 1.0

    @jax.jit
    def cand(obs, key):
        dist = agent.forward_policy(obs, train=False)
        if std_scale == 1.0:
            smp = dist.sample(seed=key, sample_shape=(64,))
        else:
            b = dist.distribution
            smp = jnp.tanh(b.loc + std_scale * b.scale_diag * jax.random.normal(key, (64,) + b.loc.shape))
        acts = jnp.concatenate([dist.mode()[None], smp])
        q = agent.forward_critic(jnp.repeat(obs[None], 65, 0), acts, rng=None, train=False).min(0)
        return acts, q

    key = [jax.random.PRNGKey(rng_seed)]

    def act(obs):
        key[0], sub = jax.random.split(key[0])
        acts, q = (np.asarray(v) for v in cand(jnp.asarray(obs), sub))
        tcp = s._data.sensor("2f85/pinch_pos").data.copy()
        target = s._data.mocap_pos[0].copy()
        goals = np.clip(target + acts[:, :3] * s._action_scale[0], *se._CARTESIAN_BOUNDS)
        return acts[int(np.argmax(q - 1000 * se.path_cost(zone, tcp, target, goals, 5)))]

    return act


def outcome(info, context):
    if info["cup_hit"]:
        return "hit the cup", BAD
    if not info["success"]:
        return "stuck (timed out)", WARN
    if context is None:
        return "placed", GOOD
    if info["pref_success"]:
        return "placed, right path", GOOD
    return ("placed, but went OVER the cup" if context == 2 else "placed, but did not go over"), BAD


def episode(ckpt, ctx_env, mode, context, layout, render=True):
    base = gym.wrappers.FlattenObservation(
        gym.make(CTX_ENV, context=context) if ctx_env else gym.make(NOCTX_ENV))
    env = {"shield": lambda: sw.ContextShieldWrapper(base, tall_radius=ZONE_R),
           "escape": lambda: sw.ContextShieldEscapeWrapper(base, tall_radius=ZONE_R)}.get(mode, lambda: base)()
    s = env.unwrapped
    policy = make_policy(agent_for(ckpt, env), mode, base, s)
    r = None
    if render:
        s._model.vis.global_.offwidth = max(W, s._model.vis.global_.offwidth)
        s._model.vis.global_.offheight = max(H, s._model.vis.global_.offheight)
        r = mujoco.Renderer(s._model, H, W)
    frames = []
    obs, _ = env.reset(seed=layout)
    cam = mujoco.MjvCamera()  # facing the robot: cube left, cup middle, plate right
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [s._data.sensor("cup_pos").data[0], 0.04, 0.12]
    cam.azimuth, cam.elevation, cam.distance = 180, -28, 1.05
    placed_for = 0
    for t in range(200):
        if r is not None:
            r.update_scene(s._data, camera=cam)
            frames.append(r.render().copy())
        obs, _, term, trunc, info = env.step(policy(obs))
        placed_for = placed_for + 1 if info["success"] else 0
        if term or trunc or placed_for >= 30:  # stop 0.6 s after the cube rests on the plate
            break
    if r is not None:
        r.update_scene(s._data, camera=cam)
        frames.append(r.render().copy())
    return frames, outcome(info, context if ctx_env else None)


def frame(img, title, sub, result=None):
    out = Image.new("RGB", (W, H + BAR), "white")
    out.paste(Image.fromarray(img), (0, BAR))
    d = ImageDraw.Draw(out)
    d.text((16, 6), title, font=ImageFont.truetype(FONT, 26), fill=(25, 25, 25))
    d.text((16, 38), sub, font=ImageFont.truetype(FONT_R, 19), fill=(90, 90, 90))
    if result:
        text, col = result
        f = ImageFont.truetype(FONT, 32)
        x0, y0, x1, y1 = d.textbbox((0, 0), text, font=f)
        bx, by = (W - (x1 - x0)) // 2, H + BAR - 70
        d.rounded_rectangle((bx - 16, by - 8, bx + x1 - x0 + 16, by + y1 - y0 + 12), 10, fill=(255, 255, 255))
        d.text((bx, by - y0), text, font=f, fill=col)
    return np.asarray(out)


def make_video(key, a, fps):
    name, ck, ctx_env, mode, title = CONDITIONS[key]
    ckpt = os.path.join(HERE, "checkpoints", ck.format(s=a.seed))
    if ctx_env:
        segs = [(1, a.layout, "context 1: go OVER the cup"), (2, a.layout, "context 2: go AROUND the cup")]
    else:
        segs = [(None, a.layout, "no context: carry the cube to the plate, don't hit the cup"),
                (None, a.layout + 1, "no context: carry the cube to the plate, don't hit the cup")]
    if a.plain:  # raw render, no text, one file per episode (context 1 / 2, or layout 1 / 2)
        for i, (c, layout, _) in enumerate(segs, 1):
            frames, res = episode(ckpt, ctx_env, mode, c, layout)
            path = os.path.join(a.out, f"{name}_{'c' if c else 'layout'}{c or i}.mp4")
            out = frames + [frames[-1]] * int(a.hold * fps)
            imageio.mimwrite(path, out, fps=fps, codec="libx264", quality=8, macro_block_size=2)
            print(f"wrote {os.path.basename(path)}  {len(out) / fps:4.1f}s  {res[0]}")
        return
    out, results = [], []
    for c, layout, sub in segs:
        frames, res = episode(ckpt, ctx_env, mode, c, layout)
        results.append(res[0])
        out += [frame(f, title, sub) for f in frames[:-1]]
        out += [frame(frames[-1], title, sub, res)] * int(a.hold * fps)
    path = os.path.join(a.out, name + ".mp4")
    imageio.mimwrite(path, out, fps=fps, codec="libx264", quality=8, macro_block_size=2)
    print(f"wrote {name}.mp4  {len(out) / fps:4.1f}s  " + " | ".join(results))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "videos"))
    p.add_argument("--seed", type=int, default=0, help="training seed of the checkpoints")
    p.add_argument("--layout", type=int, default=5009, help="layout (env reset seed), same for every condition")
    p.add_argument("--slowdown", type=float, default=2.0, help="playback slower than real time (50 Hz)")
    p.add_argument("--hold", type=float, default=1.5, help="seconds to show each episode's outcome")
    p.add_argument("--only", nargs="+", default=None, choices=list(CONDITIONS))
    p.add_argument("--plain", action="store_true",
                   help="no title or outcome text; one file per context (<name>_c1.mp4, <name>_c2.mp4)")
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for key in a.only or CONDITIONS:
        make_video(key, a, 50 / a.slowdown)


if __name__ == "__main__":
    main()
