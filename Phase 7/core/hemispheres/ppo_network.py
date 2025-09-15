# core/hemispheres/ppo_network.py — Updated for images

class PPONetwork(nn.Module):
    def __init__(self, obs_shape, action_dim, is_image=False, hidden_dim=256):
        super().__init__()
        self.is_image = is_image

        if is_image:
            # CNN backbone for images
            self.backbone = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=8, stride=4),
                nn.ReLU(),
                nn.Conv2d(32, 64, kernel_size=4, stride=2),
                nn.ReLU(),
                nn.Conv2d(64, 64, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.Flatten(),
                nn.Linear(64 * 7 * 7, hidden_dim),
                nn.ReLU()
            )
            input_dim = hidden_dim
        else:
            # MLP for vector observations
            self.backbone = nn.Sequential(
                nn.Linear(obs_shape[0], hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU()
            )
            input_dim = hidden_dim

        self.actor_mean = nn.Linear(input_dim, action_dim)
        self.actor_logstd = nn.Parameter(torch.zeros(1, action_dim))
        self.critic = nn.Linear(input_dim, 1)