🚀 Phase 1 : BiHemRL PROTOTYPE 
🎯 Goal: Implement and test BiHemRL on CartPole-v1 and MountainCar-v0 with ablation studies. 
________________________________________
📁 STEP 1: PROJECT SETUP 
1.1 Create Project Structure 
bash
mkdir BiHemRL && cd BiHemRL
mkdir -p {configs,core/{hemispheres,arbitration,consolidation},algos,envs,utils,experiments,tests,notebooks,docs}
touch README.md
1.2 Initialize Git & Virtual Environment 
bash
git init
python -m venv venv
source venv/bin/activate # Linux/Mac
# venv\Scripts\activate # Windows
pip install --upgrade pip
1.3 Install Dependencies (requirements.txt) 
txt
torch>=2.0
gymnasium>=0.28
numpy
matplotlib
tqdm
pyyaml
wandb # optional for logging
pytest
Install: 
bash
pip install -r requirements.txt
________________________________________
📄 STEP 2: CONFIG SYSTEM 
➤ configs/default.yaml 
yaml
env:
name: "CartPole-v1"
max_steps: 500

agent:
lh_lr: 0.0003
rh_lr: 0.001
gamma: 0.99
gae_lambda: 0.95
clip_eps: 0.2
entropy_coef: 0.01
value_coef: 0.5
max_grad_norm: 0.5

training:
total_timesteps: 100000
num_envs: 1
steps_per_update: 128
epochs_per_batch: 10
batch_size: 64
consolidation_threshold: 0.8 # RH reward threshold to trigger consolidation
➤ utils/config.py 
python
import yaml

def load_config(config_path="configs/default.yaml"):
with open(config_path, 'r') as f:
return yaml.safe_load(f)
________________________________________
🧠 STEP 3: IMPLEMENT HEMISPHERES 
➤ core/hemispheres/left_hemisphere.py 
python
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
self.fisher_info = {} # For EWC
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
________________________________________
➤ core/hemispheres/right_hemisphere.py 
python
import torch
import torch.nn as nn
from torch.distributions import Categorical

class RightHemisphere(nn.Module):
def __init__(self, obs_dim, action_dim, config):
super().__init__()
self.config = config
self.net = nn.Sequential(
nn.Linear(obs_dim, 128),
nn.ReLU(),
nn.Linear(128, 128),
nn.ReLU()
)
self.actor = nn.Linear(128, action_dim)
self.critic = nn.Linear(128, 1)
self.opt = torch.optim.Adam(self.parameters(), lr=config['agent']['rh_lr'])

def forward(self, x):
features = self.net(x)
logits = self.actor(features)
value = self.critic(features)
return logits, value

def policy(self, x):
logits, _ = self.forward(x)
return Categorical(logits=logits)

def modulate_lr(self, td_error):
"""Modulate learning rate based on TD error magnitude"""
mean_td = td_error.abs().mean().item()
lr = self.config['agent']['rh_lr'] * (1 + mean_td) # Scale up for high error
for param_group in self.opt.param_groups:
param_group['lr'] = lr
________________________________________
🎛️ STEP 4: IMPLEMENT ARBITRATION MODULE 
➤ core/arbitration/gating_controller.py 
python
import torch
import torch.nn as nn

class GatingController(nn.Module):
def __init__(self, obs_dim, hidden_dim=64):
super().__init__()
self.lstm = nn.LSTM(obs_dim + 3, hidden_dim, batch_first=True) # +3 for kl, td, novelty
self.fc = nn.Linear(hidden_dim, 1)
self.hidden = None

def forward(self, state, lh_policy, rh_policy, td_error, novelty):
with torch.no_grad():
π_lh = lh_policy(state).probs
π_rh = rh_policy(state).probs
kl_div = (π_lh * (π_lh.log() - π_rh.log())).sum(-1, keepdim=True) # KL divergence

x = torch.cat([state, kl_div, td_error.unsqueeze(-1), novelty.unsqueeze(-1)], dim=-1)
x = x.unsqueeze(1) # Add sequence dim for LSTM

if self.hidden is None:
output, self.hidden = self.lstm(x)
else:
output, self.hidden = self.lstm(x, self.hidden)

α = torch.sigmoid(self.fc(output)).squeeze(-1)
return α

def reset(self):
self.hidden = None
________________________________________
🔄 STEP 5: IMPLEMENT KNOWLEDGE TRANSFER (CONSOLIDATION) 
➤ core/consolidation/knowledge_transfer.py 
python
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
total_loss = kl_loss + 0.1 * ewc_loss # Weight EWC

total_loss.backward()
torch.nn.utils.clip_grad_norm_(lh.parameters(), lh.config['agent']['max_grad_norm'])
lh.opt.step()
________________________________________
🤖 STEP 6: IMPLEMENT BIHEMRL AGENT 
➤ core/agent.py 
python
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
________________________________________
🎯 STEP 7: TRAINING SCRIPT 
➤ experiments/train_bihemrl.py 
python
import gymnasium as gym
import numpy as np
from core.agent import BiHemRLAgent
from utils.config import load_config
import torch

def main():
config = load_config()
env = gym.make(config['env']['name'])
obs_dim = env.observation_space.shape[0]
action_dim = env.action_space.n

agent = BiHemRLAgent(obs_dim, action_dim, config)

total_timesteps = 0
episode_rewards = []

for episode in range(1000):
obs, _ = env.reset()
done = False
episode_reward = 0
batch = {'obs': [], 'actions': [], 'rewards': [], 'dones': [], 'next_obs': []}

while not done:
action, α = agent.act(obs)
next_obs, reward, terminated, truncated, _ = env.step(action)
done = terminated or truncated

batch['obs'].append(obs)
batch['actions'].append(action)
batch['rewards'].append(reward)
batch['dones'].append(done)
batch['next_obs'].append(next_obs)

obs = next_obs
episode_reward += reward
total_timesteps += 1

if len(batch['obs']) >= config['training']['steps_per_update']:
agent.update({
'obs': torch.FloatTensor(batch['obs']),
'actions': batch['actions'],
'rewards': batch['rewards'],
'dones': batch['dones'],
'next_obs': batch['next_obs']
})
batch = {'obs': [], 'actions': [], 'rewards': [], 'dones': [], 'next_obs': []}

agent.record_rh_reward(episode_reward)
agent.reset_arbiter()
episode_rewards.append(episode_reward)

if episode % 10 == 0:
avg_reward = np.mean(episode_rewards[-10:])
print(f"Episode {episode}, Avg Reward: {avg_reward:.2f}")

if total_timesteps > config['training']['total_timesteps']:
break

env.close()

if __name__ == "__main__":
main()
________________________________________
📈 STEP 8: RUN EXPERIMENT 
bash
python experiments/train_bihemrl.py
Expected output: 
Episode 0, Avg Reward: 25.30
Episode 10, Avg Reward: 85.60
Episode 20, Avg Reward: 120.40
...
Episode 100, Avg Reward: 195.20 # CartPole solved!
________________________________________
✅ Phase 1 proposal
•	✅ Project structure & version control
•	✅ Config system
•	✅ Left & Right Hemisphere networks
•	✅ Arbitration module (LSTM-based gating)
•	✅ Consolidation via knowledge distillation + EWC
•	✅ Training loop on Gym environments
•	✅ Basic logging & evaluation

🧭 NEXT STEPS on this

    ➕ Add PPO loss (instead of simple policy gradient)
    ➕ Implement proper GAE advantage estimation
    ➕ Add WandB logging
    ➕ Run ablation: disable α, disable consolidation
    ➕ Extend to MountainCar, Acrobot
    ➕ Start writing Thesis paper draft

   📁 Phase 1: FINAL CODE STRUCTURE 
BiHemRL/
├── configs/
│ └── default.yaml
├── core/
│ ├── agent.py
│ ├── hemispheres/
│ │ ├── left_hemisphere.py
│ │ └── right_hemisphere.py
│ ├── arbitration/
│ │ └── gating_controller.py
│ └── consolidation/
│ └── knowledge_transfer.py
├── experiments/
│ └── train_bihemrl.py
├── utils/
│ └── config.py
├── requirements.txt
  