# envs/metaworld_cl.py

import metaworld
import random
import numpy as np

class MetaWorldContinual:
    def __init__(self, benchmark_name="ML10", seed=1):
        self.benchmark = metaworld.ML10() if benchmark_name == "ML10" else metaworld.ML45()
        self.seed = seed
        self.task_iter = None
        self.env = None
        self.task = None
        self.task_list = list(self.benchmark.train_classes.keys())
        random.seed(seed)
        random.shuffle(self.task_list)
        self.task_index = 0

    def reset_task(self):
        if self.task_index >= len(self.task_list):
            self.task_index = 0
            random.shuffle(self.task_list)  # Reshuffle for continual learning

        task_name = self.task_list[self.task_index]
        env_cls = self.benchmark.train_classes[task_name]
        self.env = env_cls()
        task = random.choice([t for t in self.benchmark.train_tasks if t.env_name == task_name])
        self.env.set_task(task)
        self.task = task
        self.task_index += 1
        return task_name

    def reset(self):
        return self.env.reset()[0]

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        return obs, reward, done, False, info  # truncated=False for Gymnasium

    def render(self):
        return self.env.render()

    def close(self):
        if self.env:
            self.env.close()

    @property
    def observation_space(self):
        return self.env.observation_space

    @property
    def action_space(self):
        return self.env.action_space