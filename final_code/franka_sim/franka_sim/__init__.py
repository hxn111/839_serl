from franka_sim.mujoco_gym_env import GymRenderingSpec, MujocoGymEnv

__all__ = [
    "MujocoGymEnv",
    "GymRenderingSpec",
]

from gym.envs.registration import register

# gym 0.26's passive env checker uses np.bool8, which was removed in NumPy 2.
register(
    id="PandaPickCube-v0",
    entry_point="franka_sim.envs:PandaPickCubeGymEnv",
    max_episode_steps=100,
    disable_env_checker=True,
)
register(
    id="PandaPickCubeVision-v0",
    entry_point="franka_sim.envs:PandaPickCubeGymEnv",
    max_episode_steps=100,
    kwargs={"image_obs": True},
    disable_env_checker=True,
)
# Pick-and-place needs more steps than pick: reach, lift over cup, carry, lower.
register(
    id="PandaPickPlaceCup-v0",
    entry_point="franka_sim.envs:PandaPickPlaceCupGymEnv",
    max_episode_steps=200,
    disable_env_checker=True,
)
# Same, but the cup is placed somewhere new on the cube->plate path each reset.
register(
    id="PandaPickPlaceCupRandCup-v0",
    entry_point="franka_sim.envs:PandaPickPlaceCupGymEnv",
    max_episode_steps=200,
    kwargs={"randomize_cup": True},
    disable_env_checker=True,
)
# Context c (1 = pass over the cup, 2 = go around it) in the observation,
# random each episode; the rule is reported in info.
register(
    id="PandaPickPlaceCupContext-v0",
    entry_point="franka_sim.envs:PandaPickPlaceCupGymEnv",
    max_episode_steps=200,
    kwargs={"randomize_cup": True, "context": "random"},
    disable_env_checker=True,
)
# Same, with the preference also in the reward (condition a2).
register(
    id="PandaPickPlaceCupContextPref-v0",
    entry_point="franka_sim.envs:PandaPickPlaceCupGymEnv",
    max_episode_steps=200,
    kwargs={"randomize_cup": True, "context": "random", "preference_reward": True},
    disable_env_checker=True,
)
register(
    id="PandaPickPlaceCupVision-v0",
    entry_point="franka_sim.envs:PandaPickPlaceCupGymEnv",
    max_episode_steps=200,
    kwargs={"image_obs": True},
    disable_env_checker=True,
)
