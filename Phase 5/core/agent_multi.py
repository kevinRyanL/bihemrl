# core/agent_multi.py

class BiHemRLAgentMulti:
    def __init__(self, num_agents, obs_dim, action_dim, config):
        self.agents = [BiHemRLAgent(obs_dim, action_dim, config) for _ in range(num_agents)]

    def act(self, obs_list):
        actions = []
        for i, obs in enumerate(obs_list):
            action, b1 = self.agents[i].act(obs)
            actions.append(action)
        return actions
