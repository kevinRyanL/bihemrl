import torch
import torch.nn as nn
from torch.distributions import Categorical

class RightHemisphere(nn.Module):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__()
        self.config = config
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.actor = nn.Linear(128, action_dim)
        self.critic = nn.Linear(128, 1)
        self.opt = torch.optim.Adam(self.parameters(), lr=config['agent']['rh_lr'])

    def forward(self, x):
        features = self.net(x)
        logits = self.actor(features)
        value = self.critic(features)
        return logits, value

    def policy(self, x):
        logits, _ = self.forward(x)
        return Categorical(logits=logits)

    def modulate_lr(self, td_error):
        """Modulate learning rate based on TD error magnitude"""
        mean_td = td_error.abs().mean().item()
        lr = self.config['agent']['rh_lr'] * (1 + mean_td)  # Scale up for high error
        for param_group in self.opt.param_groups:
            param_group['lr'] = lr