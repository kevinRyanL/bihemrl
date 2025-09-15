# core/agent.py — Updated act() method

def act(self, state):
    state = torch.FloatTensor(state).unsqueeze(0)
    π_lh_mean, _ = self.lh(state)
    π_rh_mean, _ = self.rh(state)

    # Sample from Gaussian (using current std)
    with torch.no_grad():
        log_std_lh = self.lh.actor_logstd.expand_as(π_lh_mean)
        std_lh = torch.exp(log_std_lh)
        dist_lh = Normal(π_lh_mean, std_lh)

        log_std_rh = self.rh.actor_logstd.expand_as(π_rh_mean)
        std_rh = torch.exp(log_std_rh)
        dist_rh = Normal(π_rh_mean, std_rh)

        # Dummy TD error and novelty
        td_error = torch.tensor([0.1])
        novelty = torch.tensor([0.0])

        α = self.arbiter(state, dist_lh.mean, dist_rh.mean, td_error, novelty)
        α = α.item()

        if torch.rand(1).item() < α:
            action = dist_lh.sample()
        else:
            action = dist_rh.sample()

    return action.squeeze(0).numpy(), α  # Return numpy array for environment


  # core/agent.py — Updated update() method

  # core/agent.py — Add ablation flags

class BiHemRLAgent:
    def __init__(self, obs_dim, action_dim, config):
        self.config = config
        self.use_only_rh = config.get('agent', {}).get('use_only_rh', False)
        self.fixed_alpha = config.get('agent', {}).get('fixed_alpha', None)
        # ... rest unchanged

    def act(self, state):
        if self.use_only_rh:
            state = torch.FloatTensor(state).unsqueeze(0)
            with torch.no_grad():
                mean, _ = self.rh(state)
                log_std = self.rh.actor_logstd.expand_as(mean)
                std = torch.exp(log_std)
                dist = Normal(mean, std)
                action = dist.sample()
            return action.squeeze(0).numpy(), 1.0  # Always RH

        # ... existing code

        if self.fixed_alpha is not None:
            α = self.fixed_alpha
        else:
            α = self.arbiter(state, dist_lh.mean, dist_rh.mean, td_error, novelty).item()

        # ... rest unchanged