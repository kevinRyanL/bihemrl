import torch
import torch.nn.functional as F

class KnowledgeTransfer:
    def __init__(self, config):
        self.threshold = config['training']['consolidation_threshold']
        self.replay_buffer = []
        self.max_buffer_size = 1000

    def should_transfer(self, rh_avg_reward):
        return rh_avg_reward > self.threshold

    def add_to_buffer(self, obs, action, reward):
        if len(self.replay_buffer) >= self.max_buffer_size:
            self.replay_buffer.pop(0)
        self.replay_buffer.append((obs, action, reward))

    def transfer(self, rh, lh, batch_size=32):
        if len(self.replay_buffer) < batch_size:
            return

        # Sample from buffer
        indices = torch.randint(0, len(self.replay_buffer), (batch_size,))
        obs_batch = torch.stack([self.replay_buffer[i][0] for i in indices])
        action_batch = torch.tensor([self.replay_buffer[i][1] for i in indices])

        # Distill RH policy into LH
        lh.opt.zero_grad()
        with torch.no_grad():
            rh_logits, _ = rh(obs_batch)
            rh_probs = F.softmax(rh_logits, dim=-1)

        lh_logits, _ = lh(obs_batch)
        lh_probs = F.softmax(lh_logits, dim=-1)

        # KL divergence loss (RH -> LH)
        kl_loss = (rh_probs * (rh_probs.log() - lh_probs.log())).sum(-1).mean()
        ewc_loss = lh.ewc_loss({name: param.data.clone() for name, param in lh.named_parameters()})
        total_loss = kl_loss + 0.1 * ewc_loss  # Weight EWC

        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(lh.parameters(), lh.config['agent']['max_grad_norm'])
        lh.opt.step()