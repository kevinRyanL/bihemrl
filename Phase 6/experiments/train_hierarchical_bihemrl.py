# experiments/train_hierarchical_bihemrl.py

from envs.hierarchical_wrapper import HierarchicalEnv
from core.vlm.vision_language_encoder import VisionLanguageEncoder
from core.hrl.llm_planner import LLMPlanner
from core.agent import BiHemRLAgent
import torch

def main():
    # Initialize components
    vlm_encoder = VisionLanguageEncoder()
    planner = LLMPlanner()
    base_env = gymnasium.make("FetchPickAndPlace-v2")  # Or real camera feed
    vision_env = VisionLanguageGroundedEnv(base_env, vlm_encoder)
    master_instruction = "Pick up the red block and put it on the blue tray"
    env = HierarchicalEnv(vision_env, planner, master_instruction)

    # Initialize agent
    obs_shape = (3, 224, 224)  # Image input
    action_dim = env.action_space.shape[0]
    task_emb_dim = 512  # CLIP embedding size
    agent = BiHemRLAgent(obs_shape, action_dim, task_emb_dim, config, is_image=True)

    # Training loop
    for episode in range(1000):
        obs = env.reset()
        done = False
        while not done:
            # Get current task embedding from environment
            task_emb = env.env.text_emb if hasattr(env.env, 'text_emb') else torch.randn(512)
            action, α = agent.act(obs, task_emb.cpu().numpy())
            next_obs, reward, done, truncated, info = env.step(action)
            obs = next_obs