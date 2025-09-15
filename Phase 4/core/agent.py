# core/agent.py

class BiHemRLAgent:
    def __init__(self, ...):
        self.engagement_log = []  # Store (timestep, task_id, α)

    def act(self, state):
        # ... existing code
        self.engagement_log.append({
            'step': len(self.engagement_log),
            'task_id': getattr(self, 'current_task_id', 0),
            'alpha': α,
            'reward': getattr(self, 'last_reward', 0)
        })
        return action, α