# envs/vision_language_wrapper.py

import gymnasium
import numpy as np
from PIL import Image
from core.vlm.vision_language_encoder import VisionLanguageEncoder

class VisionLanguageGroundedEnv(gymnasium.Wrapper):
    def __init__(self, env, vlm_encoder, instruction="Pick up the red block"):
        super().__init__(env)
        self.vlm_encoder = vlm_encoder
        self.instruction = instruction
        self.text_emb = self.vlm_encoder.encode_text(instruction)

        # Assume image observation (e.g., from camera)
        self.observation_space = gymnasium.spaces.Box(
            low=0, high=255, shape=(3, 224, 224), dtype=np.uint8
        )

    def reset(self, **kwargs):
        obs = self.env.reset(**kwargs)
        image_obs = self._process_image(obs)
        return image_obs

    def step(self, action):
        obs, reward, done, truncated, info = self.env.step(action)
        image_obs = self._process_image(obs)
        
        # Shape reward using CLIP similarity
        image_emb = self.vlm_encoder.encode_image(image_obs.unsqueeze(0))
        similarity = self.vlm_encoder.similarity(image_emb, self.text_emb)
        shaped_reward = reward + 0.1 * similarity.item()  # Bonus for alignment

        return image_obs, shaped_reward, done, truncated, info

    def _process_image(self, obs):
        # Convert to PIL, resize, preprocess for CLIP
        if isinstance(obs, np.ndarray):
            if len(obs.shape) == 3 and obs.shape[0] == 3:  # CHW
                obs = obs.transpose(1, 2, 0)  # to HWC
            img = Image.fromarray(obs.astype(np.uint8))
        else:
            img = obs  # Assume PIL Image
        img = img.resize((224, 224))
        return self.vlm_encoder.preprocess(img).unsqueeze(0).squeeze(0)