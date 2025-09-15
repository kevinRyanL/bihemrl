# baselines/der.py

import random

class DERAgent(PPOAgent):
    def __init__(self, obs_dim, action_dim, config):
        super().__init__(obs_dim, action_dim, config)
        self.replay_buffer = []
        self.buffer_size = 10000

    def add_to_buffer(self, obs, action, reward, done, next_obs):
        if len(self.replay_buffer) >= self.buffer_size:
            self.replay_buffer.pop(0)
        self.replay_buffer.append((obs, action, reward, done, next_obs))

    def sample_from_buffer(self, batch_size):
        if len(self.replay_buffer) < batch_size:
            return None
        samples = random.sample(self.replay_buffer, batch_size)
        obs, actions, rewards, dones, next_obs = zip(*samples)
        return {
            'obs': torch.FloatTensor(obs),
            'actions': torch.LongTensor(actions),
            'rewards': list(rewards),
            'dones': list(dones),
            'next_obs': torch.FloatTensor(next_obs)
        }

    def update(self, batch):
        # Update on current batch
        super().update(batch)

        # Update on replay batch
        replay_batch = self.sample_from_buffer(32)
        if replay_batch:
            super().update(replay_batch)

        # Add current batch to buffer
        for i in range(len(batch['obs'])):
            self.add_to_buffer(
                batch['obs'][i],
                batch['actions'][i],
                batch['rewards'][i],
                batch['dones'][i],
                batch['next_obs'][i]
            )