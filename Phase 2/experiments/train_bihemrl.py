# experiments/train_bihemrl.py — inside episode loop




log_probs = []

while not done:
    state_tensor = torch.FloatTensor(obs).unsqueeze(0)
    with torch.no_grad():
        if torch.rand(1).item() < α:
            action, log_prob, _, _ = self.lh.get_action_and_value(state_tensor)
        else:
            action, log_prob, _, _ = self.rh.get_action_and_value(state_tensor)
    action = action.item()
    log_prob = log_prob.item()

    next_obs, reward, terminated, truncated, _ = env.step(action)
    done = terminated or truncated

    batch['obs'].append(obs)
    batch['actions'].append(action)
    batch['rewards'].append(reward)
    batch['dones'].append(done)
    batch['next_obs'].append(next_obs)
    batch['log_probs'].append(log_prob)  # 👈 NEW

    log_probs.append(log_prob)
    obs = next_obs
    episode_reward += reward