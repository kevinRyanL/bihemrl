import gymnasium as gym
import numpy as np
from core.agent import BiHemRLAgent
from utils.config import load_config
import torch

def main():
    config = load_config()
    env = gym.make(config['env']['name'])
    obs_dim = env.observation_space.shape[0]
    action_dim = env.action_space.n

    agent = BiHemRLAgent(obs_dim, action_dim, config)

    total_timesteps = 0
    episode_rewards = []

    for episode in range(1000):
        obs, _ = env.reset()
        done = False
        episode_reward = 0
        batch = {'obs': [], 'actions': [], 'rewards': [], 'dones': [], 'next_obs': []}

        while not done:
            action, α = agent.act(obs)
            next_obs, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            batch['obs'].append(obs)
            batch['actions'].append(action)
            batch['rewards'].append(reward)
            batch['dones'].append(done)
            batch['next_obs'].append(next_obs)

            obs = next_obs
            episode_reward += reward
            total_timesteps += 1

            if len(batch['obs']) >= config['training']['steps_per_update']:
                agent.update({
                    'obs': torch.FloatTensor(batch['obs']),
                    'actions': batch['actions'],
                    'rewards': batch['rewards'],
                    'dones': batch['dones'],
                    'next_obs': batch['next_obs']
                })
                batch = {'obs': [], 'actions': [], 'rewards': [], 'dones': [], 'next_obs': []}

        agent.record_rh_reward(episode_reward)
        agent.reset_arbiter()
        episode_rewards.append(episode_reward)

        if episode % 10 == 0:
            avg_reward = np.mean(episode_rewards[-10:])
            print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}")

        if total_timesteps > config['training']['total_timesteps']:
            break

    env.close()

if __name__ == "__main__":
    main()