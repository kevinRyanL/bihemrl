# core/hemispheres/right_hemisphere.py

import torch
import torch.nn as nn
from .ppo_network import PPONetwork

class RightHemisphere(PPONetwork):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__(obs_dim, action_dim, hidden_dim=128)
        self.config = config
        self.opt = torch.optim.Adam(self.parameters(), lr=config['agent']['rh_lr'])

    def modulate_lr(self, td_error):
        mean_td = td_error.abs().mean().item()
        lr = self.config['agent']['rh_lr'] * (1 + mean_td)
        for param_group in self.opt.param_groups:
            param_group['lr'] = lr