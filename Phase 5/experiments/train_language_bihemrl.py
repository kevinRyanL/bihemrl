# experiments/train_language_bihemrl.py

from envs.language_wrapper import LanguageGroundedEnv
from core.llm.task_encoder import LLMTaskEncoder
from core.agent import BiHemRLAgent

def main():
    # Initialize
    base_env = gymnasium.make("FetchPickAndPlace-v2")  # Or Meta-World
    task_encoder = LLMTaskEncoder()
    env = LanguageGroundedEnv(base_env, task_encoder)

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]
    task_emb_dim = 384  # From all-MiniLM-L6-v2

    agent = BiHemRLAgent(obs_dim, action_dim, task_emb_dim, config)

    for episode in range(1000):
        obs, task_emb = env.reset_task()
        done = False
        while not done:
            action, α = agent.act(obs, task_emb)
            next_obs, reward, done, truncated, info = env.step(action)
            # Store (obs, task_emb, action, reward, ...) in batch
            # Update agent with task_emb
            obs = next_obs