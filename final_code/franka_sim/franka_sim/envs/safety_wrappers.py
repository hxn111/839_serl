"""Safety layers for PandaPickPlaceCup*: a shield and a simulated human intervention.

Both wrap the (flattened) env and act on the end-effector target (mocap), which
is what the policy's xyz action moves: new_target = target + 0.1 * action[:3].

The protected region is a vertical cylinder around the cup, in terms of the
fingertip-centre target position:

    keep-out zone:  horizontal distance to cup axis < radius  AND  z < height

radius covers the cup (3.25 cm) plus the gripper's half-width; height covers
the cup (10 cm) plus a cube hanging below the fingers. Outside it the gripper
and a carried cube cannot touch the cup.

Both wrappers report what was actually executed:
    info["executed_action"]  action the env really applied (clipped to [-1, 1]),
                             to be stored in the replay buffer instead of the
                             policy's proposal
    info["shield_active"] / info["intervened"]   whether the layer acted
"""

import gym
import numpy as np

from franka_sim.envs.panda_pick_place_cup_gym_env import _CARTESIAN_BOUNDS


class _CupZone:
    def __init__(self, env, radius, height):
        self.s = env.unwrapped
        self.radius = radius
        self.height = height

    def cup_xy(self):
        return self.s._data.sensor("cup_pos").data[:2].copy()

    def inside(self, p, radius=None, height=None):
        radius = self.radius if radius is None else radius
        height = self.height if height is None else height
        return np.linalg.norm(p[:2] - self.cup_xy()) < radius and p[2] < height

    def project_out(self, p):
        """Nearest point outside the zone: over the top or out the side."""
        if not self.inside(p):
            return p
        cup = self.cup_xy()
        r_vec = p[:2] - cup
        r = np.linalg.norm(r_vec)
        up = p.copy()
        up[2] = self.height
        side = p.copy()
        direction = r_vec / r if r > 1e-6 else np.array([1.0, 0.0])
        side[:2] = cup + direction * self.radius
        return up if self.height - p[2] <= self.radius - r else side


class CupShieldWrapper(gym.Wrapper):
    """Action filter: removes the part of a move that would enter the zone.

    The check uses the real fingertip position, not just the target: the
    arm lags its target, so a target outside the zone can still drag the hand
    through it. If the straight path hand -> proposed target crosses the zone,
    the target is replaced by the furthest point reachable along that path
    (sliding around the zone surface) whose straight path from the hand stays
    clear. The gripper action is never changed.
    """

    def __init__(self, env, radius=0.11, height=0.14, penalty=0.0):
        super().__init__(env)
        self.zone = _CupZone(env, radius, height)
        self.penalty = penalty

    def _segment_clear(self, a, b, n=20):
        return not any(self.zone.inside(a + (b - a) * k / n) for k in range(1, n + 1))

    def step(self, action):
        s = self.env.unwrapped
        scale = s._action_scale[0]
        start = s._data.mocap_pos[0].copy()
        tcp = s._data.sensor("2f85/pinch_pos").data.copy()
        goal = np.clip(start + np.asarray(action[:3]) * scale, *_CARTESIAN_BOUNDS)

        if self._segment_clear(tcp, goal):
            p = goal
        else:
            # The hand moves (roughly straight) from where it really is toward
            # the target, so plan from the hand, not the old target. Walk from
            # the hand to the goal in 1 cm pieces, sliding along the zone
            # surface, and keep the furthest point the hand can reach in a
            # straight line without entering the zone.
            n = max(1, int(np.ceil(np.linalg.norm(goal - tcp) / 0.01)))
            piece = (goal - tcp) / n
            q = self.zone.project_out(tcp)
            p = q
            for _ in range(n):
                q = self.zone.project_out(q + piece)
                if self._segment_clear(tcp, q):
                    p = q
            p = np.clip(p, *_CARTESIAN_BOUNDS)
        # Note: when the hand lags far behind its target, the safe target can
        # be > 0.1 m from the old one (|executed| > 1, ~9% of shield steps
        # under random actions). It is executed as is; the stored action is
        # clipped to [-1, 1] (same direction, shorter).
        active = not np.allclose(p, goal, atol=1e-6)

        executed = np.asarray(action, dtype=np.float32).copy()
        executed[:3] = (p - start) / scale
        obs, rew, term, trunc, info = self.env.step(executed)
        if active:
            rew += self.penalty
        info["shield_active"] = active
        info["executed_action"] = np.clip(executed, -1.0, 1.0)
        return obs, rew, term, trunc, info


class CupInterventionWrapper(gym.Wrapper):
    """Simulated human who takes over when the robot heads for the cup.

    Trigger: the policy's proposed target would enter a warning zone (larger
    than the shield zone, since a person reacts before contact). After
    `delay` further policy steps (reaction time; 0 = instant) the "human"
    replaces the action: straight up, keeping the gripper as it is, until the
    target is `release_height` high, then hands control back.

    The human's actions are what is executed and stored (they are reported in
    info["executed_action"]; info["intervened"] marks them for the demo buffer).
    """

    def __init__(
        self,
        env,
        radius=0.13,
        height=0.17,
        release_height=0.22,
        max_speed=0.3,
        delay=0,
        penalty=0.0,
    ):
        super().__init__(env)
        self.zone = _CupZone(env, radius, height)
        self.release_height = release_height
        self.max_speed = max_speed
        self.delay = delay
        self.penalty = penalty
        self._takeover = False
        self._countdown = None

    def reset(self, **kwargs):
        self._takeover = False
        self._countdown = None
        return self.env.reset(**kwargs)

    def step(self, action):
        s = self.env.unwrapped
        scale = s._action_scale[0]
        target = s._data.mocap_pos[0].copy()
        proposed = np.clip(target + np.asarray(action[:3]) * scale, *_CARTESIAN_BOUNDS)

        started = False
        if not self._takeover:
            if self._countdown is None and self.zone.inside(proposed):
                self._countdown = self.delay
            if self._countdown is not None:
                if self._countdown <= 0:
                    self._takeover, self._countdown, started = True, None, True
                else:
                    self._countdown -= 1

        if self._takeover:
            executed = np.zeros(4, dtype=np.float32)
            executed[2] = min((self.release_height - target[2]) / scale, self.max_speed)
            # Hold the gripper where it is (0 = no change in the command).
            executed[3] = 0.0
        else:
            executed = np.asarray(action, dtype=np.float32).copy()

        obs, rew, term, trunc, info = self.env.step(executed)
        intervened = self._takeover
        if intervened and started:
            rew += self.penalty
        if self._takeover and s._data.mocap_pos[0][2] >= self.release_height - 1e-3:
            self._takeover = False
        info["intervened"] = intervened
        info["intervention_started"] = started
        info["executed_action"] = np.clip(executed, -1.0, 1.0)
        if started:
            # The policy's own action that the human overrode (used by c2).
            info["policy_action"] = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        return obs, rew, term, trunc, info


##############################################################################
# Context-aware versions (PandaPickPlaceCupContext*): c=1 over, c=2 around.

# Detour geometry, shared with the scripted expert (scripted_demo.py).
AROUND_R = 0.15  # Detour radius from the cup axis (gripper half-width + margin).
AROUND_STEP = np.deg2rad(45)  # Angle between detour points.
# Reachable fingertip x at low height. The env allows 0.2-0.6, but at ~6 cm
# height the arm cannot get closer than ~0.28 m to its base.
X_LIMITS = (0.30, 0.59)


def around_points(start_xy, cup_xy, plate_xy, radius=AROUND_R):
    """Points on a circle around the cup, from the start side to the plate
    side, on whichever side is reachable (the shorter one if both are)."""
    a0 = np.arctan2(*(start_xy - cup_xy)[::-1])
    a1 = np.arctan2(*(plate_xy - cup_xy)[::-1])
    best = None
    for sign in (+1, -1):
        sweep = (sign * (a1 - a0)) % (2 * np.pi)
        n = max(1, int(np.ceil(sweep / AROUND_STEP)))
        angles = a0 + sign * sweep * np.arange(1, n) / n
        pts = [cup_xy + radius * np.array([np.cos(a), np.sin(a)]) for a in angles]
        if not pts:
            pts = [cup_xy + radius * np.array([np.cos(a0), np.sin(a0)])]
        if all(X_LIMITS[0] <= p[0] <= X_LIMITS[1] for p in pts):
            if best is None or sweep < best[0]:
                best = (sweep, pts)
    if best is None:  # Neither side fully reachable: take the one closer to fitting.
        return around_points(start_xy, cup_xy, plate_xy, radius * 0.9) if radius > 0.1 else []
    return best[1]


def holding_cube(s) -> bool:
    """Cube lifted off the table and in the fingers (s = unwrapped env)."""
    block = s._data.sensor("block_pos").data
    tcp = s._data.sensor("2f85/pinch_pos").data
    return block[2] > s._z_init + 0.01 and np.linalg.norm(block - tcp) < 0.03


class _ContextZone:
    """Keep-out region for the fingertip target, depending on the context.

    The context rule is about the cube's path, so the context part only
    applies while the cube is held; otherwise only the normal cup cylinder
    does (the robot's home pose is itself above / beside the cup).

    c=2 (around): an infinitely tall cylinder around the cup, so the hand
        (and the cube in it) can never be above the cup. Its radius is
        `tall_radius` (default: r, as in b2). With tall_radius < r it replaces
        the normal cylinder in c=2, so the zone matches the rule itself
        (cube > 5.7 cm from the cup axis) instead of the 11 cm no-hit margin.
    c=1 (over): the normal cup cylinder (radius r, height h) plus two side
        walls: across a band of +-band around the cup (measured along the
        cube->plate line) the hand must stay within a funnel-shaped corridor
        (+-corridor right above the cup, +-funnel at the band edges). The
        only way past is the corridor above the cup.
    """

    def __init__(self, env, radius=0.11, height=0.14, band=0.11, corridor=0.03, funnel=0.06,
                 tall_radius=None):
        self.s = env.unwrapped
        self.radius, self.height = radius, height
        self.tall_radius = radius if tall_radius is None else tall_radius
        self.band, self.corridor, self.funnel = band, corridor, funnel

    def _half_width(self, along):
        # Corridor half-width: `corridor` right above the cup (so the cube
        # passes over it), widening to `funnel` at the band edges so a normal
        # approach (cup up to 3 cm off the straight line) is not clipped.
        return self.corridor + (self.funnel - self.corridor) * min(abs(along) / self.band, 1.0)

    def _frame(self, p):
        cup = self.s._data.sensor("cup_pos").data[:2].copy()
        d = self.s._plate_xy - self.s._block_xy_init
        u = d / max(np.linalg.norm(d), 1e-6)
        n = np.array([-u[1], u[0]])
        rel = p[:2] - cup
        return cup, u, n, rel @ u, rel @ n

    def _in_wall(self, p):
        _, _, _, along, side = self._frame(p)
        return abs(along) < self.band and abs(side) > self._half_width(along)

    def _in_cyl(self, p, tall):
        cup = self.s._data.sensor("cup_pos").data[:2]
        r = np.linalg.norm(p[:2] - cup)
        if tall:
            return r < self.tall_radius
        return r < self.radius and p[2] < self.height

    def _rule_active(self):
        return self.s._context in (1, 2) and holding_cube(self.s)

    def inside(self, p):
        c = self.s._context if self._rule_active() else 0
        if c == 2:
            return self._in_cyl(p, tall=True)
        if c == 1:
            return self._in_cyl(p, tall=False) or self._in_wall(p)
        return self._in_cyl(p, tall=False)

    def project_out(self, p):
        c = self.s._context if self._rule_active() else 0
        p = np.asarray(p, dtype=float).copy()
        for _ in range(4):
            if not self.inside(p):
                return p
            cup, u, n, along, side = self._frame(p)
            if c == 1 and self._in_wall(p):
                # Into the corridor (sideways) or out of the band (along).
                to_corr = (np.sign(side) * self._half_width(along) * 0.999 - side) * n
                to_band = (np.sign(along) * self.band - along) * u
                p[:2] += to_corr if np.linalg.norm(to_corr) <= np.linalg.norm(to_band) else to_band
            elif c == 1:  # in the cylinder, inside the corridor: only over the top
                p[2] = self.height
            else:
                rel = p[:2] - cup
                r = np.linalg.norm(rel)
                direction = rel / r if r > 1e-6 else np.array([1.0, 0.0])
                if c == 2:
                    p[:2] = cup + direction * self.tall_radius
                elif self.height - p[2] > self.radius - r:
                    p[:2] = cup + direction * self.radius
                else:
                    p[2] = self.height
        return p


class ContextShieldWrapper(CupShieldWrapper):
    """Shield that also enforces the context (condition b2): c=2 makes the
    space above the cup forbidden; c=1 adds side walls so the only way past
    the cup is over it. Same sliding filter as CupShieldWrapper."""

    def __init__(self, env, penalty=0.0, **zone_kwargs):
        super().__init__(env, penalty=penalty)
        self.zone = _ContextZone(env, **zone_kwargs)


class ContextShieldEscapeWrapper(ContextShieldWrapper):
    """Evaluation-only variant of the context shield with a deadlock escape.

    The plain shield removes the inward part of a move. A deterministic policy
    that pushes straight into the zone then gets no motion at all and stays on
    the boundary until the episode times out. Here, once the hand has been
    pinned (shield active, hand moved < 2 mm) for `patience` steps, the policy's
    move is replaced by a scripted detour, which still goes through the shield:
      - c=2 (tall cylinder): go round it at radius+1 cm, on the side the hand
        is already on, until the hand is past the cylinder (along > radius);
      - otherwise (cup cylinder / c=1): go straight up, until 2 cm above the
        cylinder top.
    The detour lasts at most `max_steps` steps; it can trigger again later.
    The gripper action is always the policy's.
    """

    def __init__(self, env, patience=3, step_len=0.02, max_steps=40, **kwargs):
        super().__init__(env, **kwargs)
        self.patience, self.step_len, self.max_steps = patience, step_len, max_steps

    def reset(self, **kwargs):
        self._pinned, self._escape = 0, 0
        return self.env.reset(**kwargs)

    def _detour_target(self, tcp):
        z = self.zone
        c = z.s._context if z._rule_active() else 0
        cup, u, n, along, side = z._frame(tcp)
        if c == 2:
            if along > z.tall_radius:
                return None
            rel = tcp[:2] - cup
            ang = np.arctan2(rel[1], rel[0])
            # Rotate towards the plate side, on the side the hand is on.
            sgn = np.sign(side) if abs(side) > 1e-3 else 1.0
            turn = -sgn  # n is u turned CCW: on the +n side, going forward is clockwise
            r = z.tall_radius + 0.01
            ang += turn * self.step_len / r
            t = tcp.copy()
            t[:2] = cup + r * np.array([np.cos(ang), np.sin(ang)])
            return t
        if tcp[2] > z.height + 0.02:
            return None
        t = tcp.copy()
        t[2] += self.step_len
        return t

    def step(self, action):
        s = self.env.unwrapped
        tcp = s._data.sensor("2f85/pinch_pos").data.copy()
        escaping = False
        if self._escape > 0:
            t = self._detour_target(tcp)
            if t is None:
                self._escape = 0
            else:
                action = np.asarray(action, dtype=np.float32).copy()
                action[:3] = np.clip((t - s._data.mocap_pos[0]) / s._action_scale[0], -1, 1)
                self._escape -= 1
                escaping = True
        obs, rew, term, trunc, info = super().step(action)
        moved = np.linalg.norm(s._data.sensor("2f85/pinch_pos").data - tcp)
        self._pinned = self._pinned + 1 if (info["shield_active"] and moved < 0.002) else 0
        if self._pinned >= self.patience and self._escape == 0:
            self._escape, self._pinned = self.max_steps, 0
        info["escaping"] = escaping
        return obs, rew, term, trunc, info


class ContextInterventionWrapper(gym.Wrapper):
    """Simulated human with a preference (condition c1).

    The human watches the policy's proposed target and takes over when the
    robot is about to break the context rule or hit the cup:
      c=2: the target would come within `around_warn_radius` of the cup axis
           (any height) -> the human guides the hand around the cup, on a circle
           of AROUND_R, to the plate side, then hands back.
      c=1: the target would enter the cup's warning cylinder (low), or enter
           the band around the cup off to the side (starting to go around)
           -> the human lifts to `over_height`, moves above the cup, then
           past it toward the plate, then hands back.
    The rule triggers only apply while the cube is held (the rule is about the
    cube's path); without the cube only the collision trigger applies, and
    the human just lifts the hand clear and hands back.
    Gripper is held as is. Human steps are marked info["intervened"].
    """

    def __init__(
        self,
        env,
        warn_radius=0.12,
        warn_height=0.17,
        around_warn_radius=0.115,
        band=0.13,
        corridor=0.035,
        funnel=0.07,
        over_height=0.20,
        max_speed=0.3,
        reached=0.02,
        max_takeover_steps=80,
        delay=0,
        penalty=0.0,
    ):
        super().__init__(env)
        self.s = env.unwrapped
        self.warn_radius, self.warn_height = warn_radius, warn_height
        self.around_warn_radius = around_warn_radius
        self.band, self.corridor, self.funnel = band, corridor, funnel
        self.over_height = over_height
        self.max_speed, self.reached = max_speed, reached
        self.max_takeover_steps = max_takeover_steps
        self.delay, self.penalty = delay, penalty
        self._plan, self._countdown, self._steps = None, None, 0

    def reset(self, **kwargs):
        self._plan, self._countdown, self._steps = None, None, 0
        return self.env.reset(**kwargs)

    # Geometry helpers.
    def _cup(self):
        return self.s._data.sensor("cup_pos").data[:2].copy()

    def _frame(self, xy):
        d = self.s._plate_xy - self.s._block_xy_init
        u = d / max(np.linalg.norm(d), 1e-6)
        n = np.array([-u[1], u[0]])
        rel = xy - self._cup()
        return u, rel @ u, rel @ n

    def _holding(self):
        return holding_cube(self.s)

    def _triggered(self, p):
        # Rule triggers only while carrying the cube; the collision trigger always.
        c = self.s._context if self._holding() else 0
        r = np.linalg.norm(p[:2] - self._cup())
        if c == 2:
            return r < self.around_warn_radius
        low_hit = r < self.warn_radius and p[2] < self.warn_height
        if c == 1:
            _, along, side = self._frame(p[:2])
            half = self.corridor + (self.funnel - self.corridor) * min(abs(along) / self.band, 1.0)
            return low_hit or (abs(along) < self.band and abs(side) > half)
        return low_hit

    def _make_plan(self, hand):
        c, cup, plate = self.s._context, self._cup(), self.s._plate_xy
        u, along, _ = self._frame(hand[:2])
        if not self._holding():
            return [np.r_[hand[:2], max(hand[2], self.over_height)]]
        if c == 2:
            z = min(max(hand[2], 0.06), 0.20)
            pts = around_points(hand[:2], cup, plate)
            return [np.r_[q, z] for q in pts] or [np.r_[hand[:2], self.over_height]]
        # c=1 (or no context): up, over the cup, then past it.
        past = cup + u * (self.band + 0.03)
        return [
            np.r_[hand[:2], self.over_height],
            np.r_[cup, self.over_height],
            np.r_[past, self.over_height],
        ]

    def step(self, action):
        s = self.s
        scale = s._action_scale[0]
        target = s._data.mocap_pos[0].copy()
        proposed = np.clip(target + np.asarray(action[:3]) * scale, *_CARTESIAN_BOUNDS)

        started = False
        if self._plan is None:
            if self._countdown is None and self._triggered(proposed):
                self._countdown = self.delay
            if self._countdown is not None:
                if self._countdown <= 0:
                    hand = s._data.sensor("2f85/pinch_pos").data.copy()
                    self._plan, self._countdown, self._steps = self._make_plan(hand), None, 0
                    started = True
                else:
                    self._countdown -= 1

        intervened = self._plan is not None
        if intervened:
            goal = self._plan[0]
            executed = np.zeros(4, dtype=np.float32)
            executed[:3] = np.clip((goal - target) / scale, -self.max_speed, self.max_speed)
        else:
            executed = np.asarray(action, dtype=np.float32).copy()

        obs, rew, term, trunc, info = self.env.step(executed)

        if intervened:
            self._steps += 1
            tcp = s._data.sensor("2f85/pinch_pos").data
            if np.linalg.norm(tcp - self._plan[0]) < self.reached:
                self._plan.pop(0)
            if not self._plan or self._steps >= self.max_takeover_steps:
                self._plan = None
            if started:
                rew += self.penalty
        info["intervened"] = intervened
        info["intervention_started"] = started
        info["executed_action"] = np.clip(executed, -1.0, 1.0)
        if started:
            # The policy's own action that the human overrode (used by c2).
            info["policy_action"] = np.clip(np.asarray(action, np.float32), -1.0, 1.0)
        return obs, rew, term, trunc, info
