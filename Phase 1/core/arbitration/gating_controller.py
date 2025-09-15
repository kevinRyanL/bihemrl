import torch
import torch.nn as nn

class GatingController(nn.Module):
    def __init__(self, obs_dim, hidden_dim=64):
        super().__init__()
        self.lstm = nn.LSTM(obs_dim + 3, hidden_dim, batch_first=True)  # +3 for kl, td, novelty
        self.fc = nn.Linear(hidden_dim, 1)
        self.hidden = None

    def forward(self, state, lh_policy, rh_policy, td_error, novelty):
        with torch.no_grad():
            π_lh = lh_policy(state).probs
            π_rh = rh_policy(state).probs
            kl_div = (π_lh * (π_lh.log() - π_rh.log())).sum(-1, keepdim=True)  # KL divergence

        x = torch.cat([state, kl_div, td_error.unsqueeze(-1), novelty.unsqueeze(-1)], dim=-1)
        x = x.unsqueeze(1)  # Add sequence dim for LSTM

        if self.hidden is None:
            output, self.hidden = self.lstm(x)
        else:
            output, self.hidden = self.lstm(x, self.hidden)

        α = torch.sigmoid(self.fc(output)).squeeze(-1)
        return α

    def reset(self):
        self.hidden = None