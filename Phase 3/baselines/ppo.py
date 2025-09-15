# baselines/ppo.py

import torch
import torch.nn as nn
from torch.distributions import Categorical
from utils.gae import compute_gae
from core.hemispheres.ppo_network import PPONetwork

class PPOAgent:
    def __init__(self, obs_dim, action_dim, config):
        self.config = config
        self.network = PPONetwork(obs_dim, action_dim)
        self.opt = torch.optim.Adam(self.network.parameters(), lr=config['agent']['lr'])

    def act(self, obs):
        obs = torch.FloatTensor(obs).unsqueeze(0)
        with torch.no_grad():
            action, log_prob, _, _ = self.network.get_action_and_value(obs)
        return action.item(), log_prob.item()

    def update(self, batch):
        obs = torch.FloatTensor(batch['obs'])
        actions = torch.LongTensor(batch['actions'])
        rewards = batch['rewards']
        dones = batch['dones']
        next_obs = torch.FloatTensor(batch['next_obs'])

        with torch.no_grad():
            _, _, _, values = self.network.get_action_and_value(obs)
            _, _, _, next_value = self.network.get_action_and_value(next_obs[-1].unsqueeze(0))
            values = values.squeeze().tolist()
            next_value = next_value.item()

        advantages, returns = compute_gae(rewards, values, dones, next_value)

        for epoch in range(self.config['training']['epochs_per_batch']):
            _, log_probs, entropy, values_pred = self.network.get_action_and_value(obs, actions)
            values_pred = values_pred.squeeze()

            ratio = torch.exp(log_probs - torch.FloatTensor(batch['log_probs']))
            clipped_ratio = torch.clamp(ratio, 1 - 0.2, 1 + 0.2)
            policy_loss = -torch.min(ratio * advantages, clipped_ratio * advantages).mean()
            value_loss = 0.5 * (returns - values_pred).pow(2).mean()
            entropy_loss = -entropy.mean()

            loss = policy_loss + 0.5 * value_loss + 0.01 * entropy_loss

            self.opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.network.parameters(), 0.5)
            self.opt.step()
