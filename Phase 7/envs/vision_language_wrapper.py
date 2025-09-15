# envs/vision_language_wrapper.py — Updated

class VisionLanguageGroundedEnv(gymnasium.Wrapper):
    def __init__(self, env, vlm_encoder, object_detector, instruction="Pick up the red block"):
        super().__init__(env)
        self.vlm_encoder = vlm_encoder
        self.object_detector = object_detector  # 👈 NEW
        self.instruction = instruction
        self.text_emb = self.vlm_encoder.encode_text(instruction)

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        
        # If obs is image, run object detection + grounding
        if isinstance(obs, np.ndarray) and len(obs.shape) == 3:
            best_bbox, best_score, annotated_image = self.object_detector.detect_and_ground(obs, self.instruction)
            
            # Shape reward based on detection confidence
            shaped_reward = reward + 0.5 * best_score  # Stronger reward for correct object
            
            # Update observation to include annotations (for debugging)
            obs = annotated_image
        else:
            shaped_reward = reward

        return obs, shaped_reward, done, truncated, info