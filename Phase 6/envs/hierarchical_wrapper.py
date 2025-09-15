# envs/hierarchical_wrapper.py

import gymnasium
from core.hrl.llm_planner import LLMPlanner
from envs.vision_language_wrapper import VisionLanguageGroundedEnv

class HierarchicalEnv(gymnasium.Wrapper):
    def __init__(self, base_env, planner, master_instruction):
        super().__init__(base_env)
        self.planner = planner
        self.master_instruction = master_instruction
        self.subgoals = planner.decompose_instruction(master_instruction)
        self.current_subgoal_idx = 0
        self.max_subgoals = len(self.subgoals)

    def reset(self, **kwargs):
        self.current_subgoal_idx = 0
        obs = self.env.reset(**kwargs)
        self._set_current_subgoal()
        return obs

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # Check if current subgoal is achieved (simplified: time-based)
        if self._is_subgoal_achieved():
            self.current_subgoal_idx += 1
            if self.current_subgoal_idx < self.max_subgoals:
                self._set_current_subgoal()
            else:
                done = True  # All subgoals completed

        # Hierarchical reward shaping
        hierarchical_reward = reward + (self.current_subgoal_idx * 10)  # Bonus for progress

        return obs, hierarchical_reward, done, truncated, info

    def _set_current_subgoal(self):
        if self.current_subgoal_idx < self.max_subgoals:
            subgoal = self.subgoals[self.current_subgoal_idx]
            print(f"🎯 New subgoal: {subgoal}")
            # Update environment instruction
            if hasattr(self.env, 'instruction'):
                self.env.instruction = subgoal
                self.env.text_emb = self.env.vlm_encoder.encode_text(subgoal)

    def _is_subgoal_achieved(self):
        # Simplified: achieve subgoal every 50 steps
        # In practice: use CLIP similarity or task success detector
        return (self.env.step_count % 50 == 0) if hasattr(self.env, 'step_count') else False