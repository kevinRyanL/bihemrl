import torch
from .hemispheres.left_hemisphere import LeftHemisphere
from .hemispheres.right_hemisphere import RightHemisphere
from .arbitration.gating_controller import GatingController
from .consolidation.knowledge_transfer import KnowledgeTransfer

class BiHemRLAgent:
    def __init__(self, obs_dim, action_dim, config):
        self.config = config
        self.lh = LeftHemisphere(obs_dim, action_dim, config)
        self.rh = RightHemisphere(obs_dim, action_dim, config)
        self.arbiter = GatingController(obs_dim)
        self.consolidator = KnowledgeTransfer(config)
        self.rh_episode_rewards = []

    def act(self, state):
        state = torch.FloatTensor(state).unsqueeze(0)
        π_lh = self.lh.policy(state)
        π_rh = self.rh.policy(state)

        # Dummy TD error and novelty for now
        td_error = torch.tensor([0.1])
        novelty = torch.tensor([0.0])

        α = self.arbiter(state, π_lh, π_rh, td_error, novelty)
        α = α.item()

        if torch.rand(1).item() < α:
            action = π_lh.sample()
        else:
            action = π_rh.sample()

        return action.item(), α

    def update(self, batch):
        # Simplified: update RH, check consolidation
        obs = torch.FloatTensor(batch['obs'])
        actions = torch.LongTensor(batch['actions'])
        rewards = torch.FloatTensor(batch['rewards'])
        dones = torch.FloatTensor(batch['dones'])
        next_obs = torch.FloatTensor(batch['next_obs'])

        # Compute TD error for RH
        with torch.no_grad():
            _, next_values = self.rh(next_obs)
            targets = rewards + self.config['agent']['gamma'] * next_values * (1 - dones)
        _, values = self.rh(obs)
        td_error = targets - values.squeeze()

        # Update RH with modulated LR
        self.rh.modulate_lr(td_error)
        self.rh.opt.zero_grad()
        logits, values = self.rh(obs)
        dist = torch.distributions.Categorical(logits=logits)
        log_probs = dist.log_prob(actions)
        advantages = td_error.detach()
        policy_loss = -(log_probs * advantages).mean()
        value_loss = td_error.pow(2).mean()
        loss = policy_loss + 0.5 * value_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.rh.parameters(), self.config['agent']['max_grad_norm'])
        self.rh.opt.step()

        # Add to consolidation buffer
        for i in range(len(obs)):
            self.consolidator.add_to_buffer(obs[i], actions[i].item(), rewards[i].item())

        # Check for consolidation
        if len(self.rh_episode_rewards) > 0:
            avg_reward = sum(self.rh_episode_rewards[-10:]) / min(10, len(self.rh_episode_rewards))
            if self.consolidator.should_transfer(avg_reward):
                self.consolidator.transfer(self.rh, self.lh)

    def reset_arbiter(self):
        self.arbiter.reset()

    def record_rh_reward(self, reward):
        self.rh_episode_rewards.append(reward)