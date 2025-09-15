# envs/procgen_cl.py

import gymnasium
from procgen import ProcgenEnv
import numpy as np

class ProcgenContinual:
    def __init__(self, num_envs=1, start_level=0, num_levels=5, distribution_mode="easy"):
        self.env = ProcgenEnv(
            num_envs=num_envs,
            env_name="coinrun",  # or "miner", "dodgeball", etc.
            start_level=start_level,
            num_levels=num_levels,
            distribution_mode=distribution_mode
        )
        self.env = gymnasium.wrappers.NormalizeObservation(self.env)
        self.env = gymnasium.wrappers.TransformObservation(self.env, lambda obs: obs.astype(np.float32))
        self.env = gymnasium.wrappers.RecordEpisodeStatistics(self.env)
        self.num_envs = num_envs

    def reset(self):
        obs = self.env.reset()
        return obs[0]  # Return first env obs for simplicity

    def step(self, action):
        obs, reward, done, info = self.env.step([action])  # Wrap action in list
        return obs[0], reward[0], done[0], False, info[0]

    @property
    def observation_space(self):
        return self.env.observation_space['rgb']  # Or 'state' if using state observations

    @property
    def action_space(self):
        return self.env.action_space
