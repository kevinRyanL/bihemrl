# baselines/ewc_ppo.py
from baselines.ppo import PPOAgent

class EWCPPOAgent(PPOAgent):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__(obs_dim, action_dim, config)
        self.fisher_info = {}
        self.optimal_params = {}

    def update_fisher_info(self, dataloader):
        # Same as LeftHemisphere
        pass

    def ewc_loss(self):
        loss = 0
        for name, param in self.network.named_parameters():
            if name in self.fisher_info:
                fisher = self.fisher_info[name]
                opt_param = self.optimal_params[name]
                loss += (fisher * (param - opt_param) ** 2).sum()
        return loss * 1000  # lambda

    def update(self, batch):
        super().update(batch)  # Call PPO update
        # After update, if task changed, compute fisher and save optimal params
        # Implement task boundary detection as needed
