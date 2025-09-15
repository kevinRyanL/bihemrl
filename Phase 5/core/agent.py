# core/agent.py — Modified BiHemRLAgent

class BiHemRLAgent:
    def __init__(self, obs_dim, action_dim, task_emb_dim, config):
        self.task_emb_dim = task_emb_dim
        # Modify networks to accept obs + task_emb
        total_input_dim = obs_dim + task_emb_dim
        self.lh = LeftHemisphere(total_input_dim, action_dim, config)
        self.rh = RightHemisphere(total_input_dim, action_dim, config)
        # ... rest unchanged

    def _concat_obs_task(self, obs, task_emb):
        if isinstance(obs, np.ndarray):
            obs = torch.FloatTensor(obs)
        if len(obs.shape) == 1:
            obs = obs.unsqueeze(0)
        if len(task_emb.shape) == 1:
            task_emb = task_emb.unsqueeze(0)
        return torch.cat([obs, task_emb.expand(obs.size(0), -1)], dim=-1)

    def act(self, obs, task_emb):
        state = self._concat_obs_task(obs, task_emb)
        # ... rest of act() unchanged, using `state` instead of `obs`

    def update(self, batch, task_emb):
        obs = torch.FloatTensor(batch['obs'])
        state = self._concat_obs_task(obs, task_emb)
        # ... rest of update() using `state`
