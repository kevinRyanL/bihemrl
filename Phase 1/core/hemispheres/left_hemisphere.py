import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical

class LeftHemisphere(nn.Module):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__()
        self.config = config
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 64),
            nn.Tanh()
        )
        self.actor = nn.Linear(64, action_dim)
        self.critic = nn.Linear(64, 1)
        self.fisher_info = {}  # For EWC
        self.opt = torch.optim.Adam(self.parameters(), lr=config['agent']['lh_lr'])

    def forward(self, x):
        features = self.net(x)
        logits = self.actor(features)
        value = self.critic(features)
        return logits, value

    def policy(self, x):
        logits, _ = self.forward(x)
        return Categorical(logits=logits)

    def update_fisher_info(self, dataloader):
        """Compute Fisher Information Matrix for EWC (simplified diagonal)"""
        self.fisher_info = {}
        for name, param in self.named_parameters():
            self.fisher_info[name] = torch.zeros_like(param.data)

        self.eval()
        for batch in dataloader:
            self.opt.zero_grad()
            obs = batch['obs']
            logits, _ = self.forward(obs)
            prob = F.softmax(logits, dim=-1)
            log_prob = F.log_softmax(logits, dim=-1)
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
        return loss