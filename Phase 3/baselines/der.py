# baselines/der.py

import random
import torch
import torch.nn as nn
from torch.distributions import Categorical
from utils.gae import compute_gae
from baselines.ppo import PPOAgent

class PPONetwork(nn.Module):
    def __init__(self, obs_dim, action_dim):
        super().__init__()
        self.fc1 = nn.Linear(obs_dim, 64)
        self.fc2 = nn.Linear(64, 64)
        self.action_head = nn.Linear(64, action_dim)
        self.value_head = nn.Linear(64, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.relu(self.fc2(x))
        action_probs = torch.softmax(self.action_head(x), dim=-1)
        state_values = self.value_head(x)
        return action_probs, state_values

class PPOAgent:
    def __init__(self, obs_dim, action_dim, config):
        self.config = config
        self.network = PPONetwork(obs_dim, action_dim)
        self.optimizer = torch.optim.Adam(self.network.parameters(), lr=config['lr'])
        self.gamma = config['gamma']
        self.lam = config['lam']
        self.epsilon = config['epsilon']
        self.beta = config['beta']

    def update(self, batch):
        obs = batch['obs']
        actions = batch['actions']
        rewards = batch['rewards']
        dones = batch['dones']
        next_obs = batch['next_obs']

        # Compute advantage estimates
        with torch.no_grad():
            _, next_state_values = self.network(next_obs)
            target_values = rewards + self.gamma * next_state_values.squeeze() * (1 - dones)
            _, state_values = self.network(obs)
            advantages = target_values - state_values.squeeze()

        # Convert to tensor
        obs = torch.FloatTensor(obs)
        actions = torch.LongTensor(actions)
        advantages = torch.FloatTensor(advantages)
        target_values = torch.FloatTensor(target_values)

        # Update policy and value networks
        self.optimizer.zero_grad()
        action_probs, state_values = self.network(obs)
        dist = Categorical(action_probs)
        log_probs = dist.log_prob(actions)
        entropy = dist.entropy().mean()

        # Policy loss
        policy_loss = -(log_probs * advantages.detach()).mean()

        # Value loss
        value_loss = (target_values - state_values.squeeze()).pow(2).mean()

        # Total loss
        loss = policy_loss + 0.5 * value_loss - 0.01 * entropy
        loss.backward()
        self.optimizer.step()

class DERAgent(PPOAgent):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__(obs_dim, action_dim, config)
        self.replay_buffer = []
        self.buffer_size = 10000

    def add_to_buffer(self, obs, action, reward, done, next_obs):
        if len(self.replay_buffer) >= self.buffer_size:
            self.replay_buffer.pop(0)
        self.replay_buffer.append((obs, action, reward, done, next_obs))

    def sample_from_buffer(self, batch_size):
        if len(self.replay_buffer) < batch_size:
            return None
        samples = random.sample(self.replay_buffer, batch_size)
        obs, actions, rewards, dones, next_obs = zip(*samples)
        return {
            'obs': torch.FloatTensor(obs),
            'actions': torch.LongTensor(actions),
            'rewards': list(rewards),
            'dones': list(dones),
            'next_obs': torch.FloatTensor(next_obs)
        }

    def update(self, batch):
        # Update on current batch
        super().update(batch)

        # Update on replay batch
        replay_batch = self.sample_from_buffer(32)
        if replay_batch:
            super().update(replay_batch)

        # Add current batch to buffer
        for i in range(len(batch['obs'])):
            self.add_to_buffer(
                batch['obs'][i],
                batch['actions'][i],
                batch['rewards'][i],
                batch['dones'][i],
                batch['next_obs'][i]
            )
