# core/hemispheres/ppo_network.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Normal

class PPONetwork(nn.Module):
    def __init__(self, obs_dim, action_dim, hidden_dim=256):  # Increased for continuous
        super().__init__()
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )
        # Actor head (mean and log_std)
        self.actor_mean = nn.Linear(hidden_dim, action_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))  # Learnable log std
        # Critic head
        self.critic = nn.Linear(hidden_dim, 1)

    def forward(self, x):
        features = self.backbone(x)
        mean = self.actor_mean(features)
        value = self.critic(features)
        return mean, value

    def get_action_and_value(self, x, action=None):
        mean, value = self.forward(x)
        log_std = self.actor_logstd.expand_as(mean)
        std = torch.exp(log_std)
        dist = Normal(mean, std)

        if action is None:
            action = dist.sample()
        
        log_prob = dist.log_prob(action).sum(-1)  # Sum over action dimensions
        entropy = dist.entropy().sum(-1)
        return action, log_prob, entropy, value

    def evaluate_actions(self, x, action):
        mean, value = self.forward(x)
        log_std = self.actor_logstd.expand_as(mean)
        std = torch.exp(log_std)
        dist = Normal(mean, std)
        log_prob = dist.log_prob(action).sum(-1)
        entropy = dist.entropy().sum(-1)
        return log_prob, entropy, value