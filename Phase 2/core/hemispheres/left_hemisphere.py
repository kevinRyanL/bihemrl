# core/hemispheres/left_hemisphere.py

import torch
import torch.nn as nn
from .ppo_network import PPONetwork

class LeftHemisphere(PPONetwork):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__(obs_dim, action_dim, hidden_dim=64)
        self.config = config
        self.fisher_info = {}
        self.opt = torch.optim.Adam(self.parameters(), lr=config['agent']['lh_lr'])

    def update_fisher_info(self, dataloader):
        self.fisher_info = {}
        for name, param in self.named_parameters():
            self.fisher_info[name] = torch.zeros_like(param.data)

        self.eval()
        for batch in dataloader:
            self.opt.zero_grad()
            obs = batch['obs']
            logits, _ = self.forward(obs)
            prob = torch.softmax(logits, dim=-1)
            log_prob = torch.log_softmax(logits, dim=-1)
            entropy = -(prob * log_prob).sum(-1).mean()
            entropy.backward()

            for name, param in self.named_parameters():
                if param.grad is not None:
                    self.fisher_info[name] += param.grad.data ** 2 / len(dataloader)
        self.train()

    def ewc_loss(self, old_params):
        loss = 0
        for name, param in self.named_parameters():
            if name in old_params and name in self.fisher_info:
                fisher = self.fisher_info[name]
                old_param = old_params[name]
                loss += (fisher * (param - old_param) ** 2).sum()
        return loss * 0.1  # EWC lambda