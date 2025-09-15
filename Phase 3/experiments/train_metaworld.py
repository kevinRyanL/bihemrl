# experiments/train_metaworld_continuous.py

import numpy as np
import torch
from envs.metaworld_cl import MetaWorldContinual
from core.agent import BiHemRLAgent
from utils.config import load_config

def main():
    config = load_config("configs/metaworld.yaml")
    env = MetaWorldContinual(benchmark_name="ML1", seed=42)  # Start with ML1 for simplicity
    task_name = env.reset_task()
    print(f"Starting task: {task_name}")

    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]  # e.g., 4 for reacher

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
        batch = {'obs': [], 'actions': [], 'rewards': [], 'dones': [], 'next_obs': [], 'log_probs': []}

        while not done:
            action, α = agent.act(obs)  # Returns numpy array
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Convert action to tensor for logging
            action_tensor = torch.FloatTensor(action).unsqueeze(0)

            # Get log_prob for PPO
            with torch.no_grad():
                state_tensor = torch.FloatTensor(obs).unsqueeze(0)
                if torch.rand(1).item() < α:
                    _, log_prob, _, _ = agent.lh.get_action_and_value(state_tensor, action_tensor)
                else:
                    _, log_prob, _, _ = agent.rh.get_action_and_value(state_tensor, action_tensor)

            batch['obs'].append(obs)
            batch['actions'].append(action)
            batch['rewards'].append(reward)
            batch['dones'].append(done)
            batch['next_obs'].append(next_obs)
            batch['log_probs'].append(log_prob.item())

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

    env.close()

if __name__ == "__main__":
    main()