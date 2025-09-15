# experiments/train_metaworld.py

import numpy as np
from envs.metaworld_cl import MetaWorldContinual
from core.agent import BiHemRLAgent
from utils.config import load_config
import torch

def main():
    config = load_config("configs/metaworld.yaml")  # Create this config
    env = MetaWorldContinual(benchmark_name="ML10", seed=42)
    task_name = env.reset_task()
    print(f"Starting task: {task_name}")

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]  # Continuous!

    # ⚠️ UPDATE: For continuous action space, use Gaussian policy (not Categorical)
    # We'll handle this in Phase 3. For now, let's stick to discrete for simplicity.
    # OR: Use ML1 (discrete-like via goal completion) or modify for continuous.

    # TEMP: Use simplified discrete wrapper or switch to ML1 reacher for prototyping
    agent = BiHemRLAgent(obs_dim, action_dim, config)

    total_timesteps = 0
    episode_rewards = []

    for episode in range(2000):
        if episode % 50 == 0 and episode > 0:
            task_name = env.reset_task()
            print(f"Switched to task: {task_name}")

        obs = env.reset()
        done = False
        episode_reward = 0
        batch = {
            'obs': [], 'actions': [], 'rewards': [],
            'dones': [], 'next_obs': [], 'log_probs': []
        }

        while not done:
            action, α = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # For continuous actions, you'll need to modify act() to return mean/std
            batch['obs'].append(obs)
            batch['actions'].append(action)
            batch['rewards'].append(reward)
            batch['dones'].append(done)
            batch['next_obs'].append(next_obs)

            obs = next_obs
            episode_reward += reward
            total_timesteps += 1

            if len(batch['obs']) >= config['training']['steps_per_update']:
                agent.update(batch)
                batch = {k: [] for k in batch}

        agent.record_rh_reward(episode_reward)
        agent.reset_arbiter()
        episode_rewards.append(episode_reward)

        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode}, Task: {task_name}, Avg Reward: {avg_reward:.2f}")

        if total_timesteps > config['training']['total_timesteps']:
            break

    env.close()

if __name__ == "__main__":
    main()