"""Pick a 3.5 cm cube and place it on a 25 cm plate without touching a cup.

Scene (robot base at the origin, metres; robot mounted on a table at z=0):
  * cube   3.5 cm, randomized on the -y side of the workspace every reset
  * plate  25 cm diameter, 1 cm thick, static, fixed at _PLATE_XY (+y side)
  * cup    6.5 cm diameter, 10 cm tall, free body, fixed at _CUP_XY, between
           the cube region and the plate so it is in the way

With ``randomize_cup=True`` the cup is resampled each reset, anywhere on the
straight cube->plate line (+-3 cm sideways), plate still fixed. With
``randomize_obstacles=True`` the plate is resampled too.

Any contact between the cup and anything other than the table/floor (robot
links, gripper, or the carried cube) counts as a hit: the episode terminates
with reward ``_HIT_PENALTY``.

Context (``context="random"``, 1 or 2): which way to pass the cup.
  c=1 over:   the cube must pass above the cup at some point
              (horizontal cube-centre to cup-axis distance < cup radius).
  c=2 around: the cube must never be above the cup
              (that distance always > cup radius + cube half-diagonal).
The context is in the observation (one-hot, state/context) and the rule is
reported in info. With ``preference_reward=True`` it is also in the reward:
  c=2: the cube entering the space above the cup is treated like a cup hit
       (reward -1, episode ends).
  c=1: progress is staged (first toward the space above the cup, then toward
       the plate), and the lowering reward and success reward only count after
       the cube has passed over the cup.
"""

from pathlib import Path
from typing import Any, Dict, Literal, Tuple

import gym
import mujoco
import numpy as np
from gym import spaces

from franka_sim.controllers import opspace
from franka_sim.mujoco_gym_env import GymRenderingSpec, MujocoGymEnv

_HERE = Path(__file__).parent
_XML_PATH = _HERE / "xmls" / "arena_pick_place_cup.xml"
_PANDA_HOME = np.asarray((0, -0.785, 0, -2.35, 0, 1.57, np.pi / 4))
_CARTESIAN_BOUNDS = np.asarray([[0.2, -0.3, 0], [0.6, 0.3, 0.5]])

# Object geometry (must match the XML).
_CUBE_HALF = 0.0175
_PLATE_RADIUS = 0.125
_PLATE_TOP = 0.01
_CUP_RADIUS = 0.0325
_CUP_HALF_HEIGHT = 0.05

# Fixed obstacle layout, xy (used unless randomize_obstacles=True).
_PLATE_XY = np.asarray([0.42, 0.22])
_CUP_XY = np.asarray([0.42, 0.0])

# Reset sampling regions, xy.
_CUBE_BOUNDS = np.asarray([[0.30, -0.25], [0.50, -0.15]])
_PLATE_BOUNDS = np.asarray([[0.35, 0.19], [0.50, 0.24]])
_CUP_LATERAL_JITTER = 0.03  # Sideways offset from the cube->plate line.
_CUP_MIN_GAP = 0.04  # Min free space between cup and cube / plate edge.
# Min cup-centre to cube-centre distance: the open gripper (fixed orientation,
# fingers along y) is ~15 cm wide, so a closer cup cannot be avoided when
# descending onto the cube.
_CUP_MIN_FROM_CUBE = 0.14

# Reward.
_LIFT_CLEARANCE = 0.15  # Lift needed to carry the cube over the 10 cm cup.
_LOWER_RANGE = 0.20  # Over the plate, lowering credit grows over the last 20 cm.
_RELEASE_THRESHOLD = 0.3  # Gripper command below this counts as released.
_HIT_PENALTY = -1.0

# Context rule, on the horizontal cube-centre to cup-axis distance.
_OVER_DIST = _CUP_RADIUS  # c=1: cube above the cup.
_AROUND_DIST = _CUP_RADIUS + _CUBE_HALF * np.sqrt(2)  # c=2: never overlap.


class PandaPickPlaceCupGymEnv(MujocoGymEnv):
    metadata = {"render_modes": ["rgb_array", "human"]}

    def __init__(
        self,
        action_scale: np.ndarray = np.asarray([0.1, 1]),
        seed: int = 0,
        control_dt: float = 0.02,
        physics_dt: float = 0.002,
        time_limit: float = 10.0,
        render_spec: GymRenderingSpec = GymRenderingSpec(),
        render_mode: Literal["rgb_array", "human"] = "rgb_array",
        image_obs: bool = False,
        randomize_obstacles: bool = False,
        randomize_cup: bool = False,
        context=None,
        preference_reward: bool = False,
    ):
        assert context in (None, "random", 1, 2), context
        assert not preference_reward or context is not None
        self._context_cfg = context
        self._preference_reward = preference_reward
        self._context = 0  # 0 = no context
        self._action_scale = action_scale
        self._randomize_obstacles = randomize_obstacles
        self._randomize_cup = randomize_cup

        super().__init__(
            xml_path=_XML_PATH,
            seed=seed,
            control_dt=control_dt,
            physics_dt=physics_dt,
            time_limit=time_limit,
            render_spec=render_spec,
        )

        self.metadata = {
            "render_modes": ["human", "rgb_array"],
            "render_fps": int(np.round(1.0 / self.control_dt)),
        }

        self.render_mode = render_mode
        self.camera_id = (0, 1)
        self.image_obs = image_obs

        # Caching.
        self._panda_dof_ids = np.asarray(
            [self._model.joint(f"joint{i}").id for i in range(1, 8)]
        )
        self._panda_ctrl_ids = np.asarray(
            [self._model.actuator(f"actuator{i}").id for i in range(1, 8)]
        )
        self._gripper_ctrl_id = self._model.actuator("fingers_actuator").id
        self._pinch_site_id = self._model.site("pinch").id
        self._plate_body_id = self._model.body("plate").id
        self._cup_geom_id = self._model.geom("cup").id
        # Cup may rest on these without it counting as a hit.
        self._support_geom_ids = {
            self._model.geom("floor").id,
            self._model.geom("table").id,
        }

        def box(n):
            return spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)

        state = {
            "panda/tcp_pos": box(3),
            "panda/tcp_vel": box(3),
            "panda/gripper_pos": box(1),
        }
        if self.image_obs:
            img = spaces.Box(
                low=0,
                high=255,
                shape=(render_spec.height, render_spec.width, 3),
                dtype=np.uint8,
            )
            self.observation_space = spaces.Dict(
                {
                    "state": spaces.Dict(state),
                    "images": spaces.Dict({"front": img, "wrist": img}),
                }
            )
        else:
            state.update(
                {"block_pos": box(3), "cup_pos": box(3), "plate_pos": box(3)}
            )
            if context is not None:
                state["context"] = box(2)
            self.observation_space = spaces.Dict({"state": spaces.Dict(state)})

        self.action_space = spaces.Box(
            low=-np.ones(4), high=np.ones(4), dtype=np.float32
        )

        from gymnasium.envs.mujoco.mujoco_rendering import MujocoRenderer

        self._viewer = MujocoRenderer(
            self.model,
            self.data,
            width=render_spec.width,
            height=render_spec.height,
        )
        self._viewer.render(self.render_mode)

    # Gym API.

    def reset(
        self, seed=None, options=None, **kwargs
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
        if seed is not None:
            self._random = np.random.RandomState(seed)

        mujoco.mj_resetData(self._model, self._data)

        # Arm to home, mocap target on the current TCP.
        self._data.qpos[self._panda_dof_ids] = _PANDA_HOME
        mujoco.mj_forward(self._model, self._data)
        self._data.mocap_pos[0] = self._data.sensor("2f85/pinch_pos").data

        cube_xy, plate_xy, cup_xy = self._sample_layout()

        self._model.body_pos[self._plate_body_id] = (*plate_xy, 0.0)
        self._set_free_body("block", cube_xy, _CUBE_HALF)
        self._set_free_body("cup", cup_xy, _CUP_HALF_HEIGHT)
        mujoco.mj_forward(self._model, self._data)

        self._block_xy_init = np.asarray(cube_xy, dtype=float).copy()
        self._z_init = self._data.sensor("block_pos").data[2]
        self._plate_xy = plate_xy
        self._plate_dist_init = max(self._block_plate_xy_dist(), 1e-3)

        # Context: options={"context": c} > fixed config > random.
        if self._context_cfg is not None:
            if options and options.get("context") is not None:
                self._context = int(options["context"])
            elif self._context_cfg == "random":
                self._context = int(self._random.choice([1, 2]))
            else:
                self._context = self._context_cfg
        cup_xy = self._data.sensor("cup_pos").data[:2]
        block_xy = self._data.sensor("block_pos").data[:2]
        self._cup_dist_init = max(float(np.linalg.norm(block_xy - cup_xy)), 1e-3)
        self._cup_plate_dist = max(float(np.linalg.norm(cup_xy - plate_xy)), 1e-3)
        self._passed_over = False
        self._overlapped = False

        return self._compute_observation(), {"context": self._context}

    def set_context(self, c: int) -> None:
        """Change the context mid-episode (final tests / keyboard)."""
        assert self._context_cfg is not None and c in (1, 2)
        self._context = c

    def step(
        self, action: np.ndarray
    ) -> Tuple[Dict[str, np.ndarray], float, bool, bool, Dict[str, Any]]:
        x, y, z, grasp = action

        pos = self._data.mocap_pos[0].copy()
        dpos = np.asarray([x, y, z]) * self._action_scale[0]
        self._data.mocap_pos[0] = np.clip(pos + dpos, *_CARTESIAN_BOUNDS)

        g = self._data.ctrl[self._gripper_ctrl_id] / 255
        ng = np.clip(g + grasp * self._action_scale[1], 0.0, 1.0)
        self._data.ctrl[self._gripper_ctrl_id] = ng * 255

        cup_hit = False
        for _ in range(self._n_substeps):
            tau = opspace(
                model=self._model,
                data=self._data,
                site_id=self._pinch_site_id,
                dof_ids=self._panda_dof_ids,
                pos=self._data.mocap_pos[0],
                ori=self._data.mocap_quat[0],
                joint=_PANDA_HOME,
                gravity_comp=True,
            )
            self._data.ctrl[self._panda_ctrl_ids] = tau
            mujoco.mj_step(self._model, self._data)
            # Check every substep so brief grazes are not missed.
            cup_hit = cup_hit or self._cup_touched()

        obs = self._compute_observation()
        success = self._is_success()

        # Context rule bookkeeping.
        d = self._block_cup_xy_dist()
        newly_overlapped = d < _AROUND_DIST and not self._overlapped
        self._overlapped |= d < _AROUND_DIST
        self._passed_over |= d < _OVER_DIST
        rule_ok = (self._context == 1 and self._passed_over) or (
            self._context == 2 and not self._overlapped
        )
        pref = self._preference_reward
        rule_violation = pref and self._context == 2 and newly_overlapped

        if cup_hit or rule_violation:
            rew = _HIT_PENALTY
        elif success and (not pref or self._context != 1 or self._passed_over):
            rew = 1.0
        else:
            rew = self._shaped_reward()

        terminated = cup_hit or rule_violation or self.time_limit_exceeded()
        info = {"success": success, "cup_hit": cup_hit}
        if self._context_cfg is not None:
            info.update(
                context=self._context,
                rule_ok=rule_ok,
                rule_broken=bool(self._context == 2 and self._overlapped),
                pref_success=bool(success and rule_ok),
                passed_over=self._passed_over,
            )
        return obs, rew, terminated, False, info

    def render(self):
        frames = []
        for cam_id in self.camera_id:
            self._viewer.camera_id = cam_id
            frames.append(self._viewer.render(render_mode="rgb_array"))
        return frames

    # Helpers.

    def _sample_layout(self):
        """Cube on -y, plate on +y, cup in between on the straight path."""
        rng = self._random
        if not (self._randomize_obstacles or self._randomize_cup):
            return rng.uniform(*_CUBE_BOUNDS), _PLATE_XY.copy(), _CUP_XY.copy()

        # Closest the cup centre may be to the cube / plate centre.
        min_from_cube = _CUP_MIN_FROM_CUBE
        min_from_plate = _CUP_RADIUS + _PLATE_RADIUS + _CUP_MIN_GAP
        for _ in range(100):
            cube = rng.uniform(*_CUBE_BOUNDS)
            if self._randomize_obstacles:
                plate = rng.uniform(*_PLATE_BOUNDS)
            else:
                plate = _PLATE_XY.copy()
            d = plate - cube
            dist = np.linalg.norm(d)
            u = d / dist
            normal = np.array([-u[1], u[0]])
            # Anywhere along the free stretch of the cube->plate line, plus a
            # small sideways offset; always within 5 cm of the straight path,
            # so a low straight carry always hits it.
            s = rng.uniform(min_from_cube, dist - min_from_plate)
            cup = cube + s * u + rng.uniform(-1, 1) * _CUP_LATERAL_JITTER * normal

            gap_cube = np.linalg.norm(cup - cube) - _CUP_RADIUS - _CUBE_HALF * np.sqrt(2)
            gap_plate = np.linalg.norm(cup - plate) - _CUP_RADIUS - _PLATE_RADIUS
            far_from_cube = np.linalg.norm(cup - cube) >= _CUP_MIN_FROM_CUBE
            if far_from_cube and gap_cube > _CUP_MIN_GAP and gap_plate > _CUP_MIN_GAP:
                return cube, plate, cup
        raise RuntimeError("Could not sample a valid cube/plate/cup layout.")

    def _set_free_body(self, joint: str, xy: np.ndarray, z: float) -> None:
        qpos = self._data.jnt(joint).qpos
        qpos[:3] = (*xy, z)
        qpos[3:] = (1, 0, 0, 0)

    def _cup_touched(self) -> bool:
        for i in range(self._data.ncon):
            c = self._data.contact[i]
            if self._cup_geom_id in (c.geom1, c.geom2):
                other = c.geom2 if c.geom1 == self._cup_geom_id else c.geom1
                if other not in self._support_geom_ids:
                    return True
        return False

    def _block_cup_xy_dist(self) -> float:
        block_xy = self._data.sensor("block_pos").data[:2]
        cup_xy = self._data.sensor("cup_pos").data[:2]
        return float(np.linalg.norm(block_xy - cup_xy))

    def _block_plate_xy_dist(self) -> float:
        block_xy = self._data.sensor("block_pos").data[:2]
        return float(np.linalg.norm(block_xy - self._plate_xy))

    def _is_success(self) -> bool:
        """Cube resting fully on the plate and released by the gripper."""
        block_z = self._data.sensor("block_pos").data[2]
        on_plate = self._block_plate_xy_dist() < _PLATE_RADIUS - _CUBE_HALF
        resting = block_z < _PLATE_TOP + _CUBE_HALF + 0.01
        released = self._data.ctrl[self._gripper_ctrl_id] / 255 < _RELEASE_THRESHOLD
        return bool(on_plate and resting and released)

    def _shaped_reward(self) -> float:
        """Dense reward in [0, 0.8]; success (1.0) always beats it.

        Stages: reach (0.1) -> lift (0.2) -> carry toward plate (0.35) ->
        lower onto plate (0.15) -> release = success (1.0).
        """
        block_pos = self._data.sensor("block_pos").data
        tcp_pos = self._data.sensor("2f85/pinch_pos").data
        plate_dist = self._block_plate_xy_dist()
        over_plate = plate_dist < _PLATE_RADIUS - _CUBE_HALF
        lift = block_pos[2] - self._z_init

        r_reach = np.exp(-20 * np.linalg.norm(block_pos - tcp_pos))
        # Over the plate, lowering the cube should not lose the lift reward.
        r_lift = 1.0 if over_plate else np.clip(lift / _LIFT_CLEARANCE, 0.0, 1.0)
        # Linear progress toward the plate: every cm counts the same, so the
        # carry has a usable gradient from the start (exp(-10 d) was ~flat far
        # from the plate). Only counted once the cube is off the table.
        # c=1 with preference reward: the plate only counts once the cube has
        # passed over the cup; before that, progress is toward the cup.
        staged = self._preference_reward and self._context == 1
        if staged and not self._passed_over:
            over_plate = False
            r_lift = np.clip(lift / _LIFT_CLEARANCE, 0.0, 1.0)
            cup_dist = self._block_cup_xy_dist()
            progress = 0.5 * np.clip(1.0 - cup_dist / self._cup_dist_init, 0.0, 1.0)
        elif staged:
            progress = 0.5 + 0.5 * np.clip(1.0 - plate_dist / self._cup_plate_dist, 0.0, 1.0)
        else:
            progress = np.clip(1.0 - plate_dist / self._plate_dist_init, 0.0, 1.0)
        r_progress = progress if (lift > 0.02 or over_plate) else 0.0

        # Over the plate only: reward bringing the cube down onto it, so
        # hovering high above the plate is worth less than setting it down,
        # and success is one gripper-open action away.
        rest_z = _PLATE_TOP + _CUBE_HALF
        r_lower = (
            np.clip(1.0 - (block_pos[2] - rest_z) / _LOWER_RANGE, 0.0, 1.0)
            if over_plate
            else 0.0
        )

        return float(
            0.1 * r_reach + 0.2 * r_lift + 0.35 * r_progress + 0.15 * r_lower
        )

    def _compute_observation(self) -> dict:
        obs = {"state": {}}
        obs["state"]["panda/tcp_pos"] = (
            self._data.sensor("2f85/pinch_pos").data.astype(np.float32)
        )
        obs["state"]["panda/tcp_vel"] = (
            self._data.sensor("2f85/pinch_vel").data.astype(np.float32)
        )
        obs["state"]["panda/gripper_pos"] = np.array(
            self._data.ctrl[self._gripper_ctrl_id] / 255, dtype=np.float32
        )

        if self.image_obs:
            obs["images"] = {}
            obs["images"]["front"], obs["images"]["wrist"] = self.render()
        else:
            for name in ("block_pos", "cup_pos", "plate_pos"):
                obs["state"][name] = self._data.sensor(name).data.astype(np.float32)
            if self._context_cfg is not None:
                obs["state"]["context"] = np.eye(2, dtype=np.float32)[self._context - 1]

        if self.render_mode == "human":
            self._viewer.render(self.render_mode)

        return obs


if __name__ == "__main__":
    env = PandaPickPlaceCupGymEnv(render_mode="human")
    env.reset()
    for _ in range(200):
        env.step(np.random.uniform(-1, 1, 4))
    env.close()
