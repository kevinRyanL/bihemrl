# envs/language_wrapper.py

import gymnasium
import numpy as np

TASKS = {
    "pick_red_block": "Pick up the red block.",
    "place_blue_tray": "Place the block on the blue tray.",
    "stack_blocks": "Stack the green block on the red block."
}

class LanguageGroundedEnv(gymnasium.Wrapper):
    def __init__(self, env, task_encoder):
        super().__init__(env)
        self.task_encoder = task_encoder
        self.task_list = list(TASKS.keys())
        self.current_task = None
        self.task_emb = None

    def reset_task(self, task_name=None):
        if task_name is None:
            self.current_task = np.random.choice(self.task_list)
        else:
            self.current_task = task_name
        self.task_emb = self.task_encoder.encode(TASKS[self.current_task])
        obs = self.env.reset()
        return obs, self.task_emb

    def reset(self):
        return self.reset_task()

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        # Optional: LLM-based reward shaping
        reward = self._shape_reward(obs, reward)
        return obs, reward, done, truncated, info

    def _shape_reward(self, obs, base_reward):
        # Use LLM to generate reward from state description (optional)
        # For now, return base reward
        return base_reward