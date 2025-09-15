# experiments/neuro_validation.py

from core.agent import BiHemRLAgent
from envs.metaworld_cl import MetaWorldContinual
from utils.neuro_alignment import compute_alignment, load_fmri_data

def main():
    env = MetaWorldContinual("ML10")
    agent = BiHemRLAgent(env.observation_space.shape[0], env.action_space.shape[0], config)

    # Train on 5 tasks
    for task_id in range(5):
        env.reset_task()
        agent.current_task_id = task_id
        # Train for 100 episodes
        for episode in range(100):
            # ... training loop (abbreviated)
            pass

    # Load fMRI data for this task sequence
    fmri_data = load_fmri_data(task_id=0)  # Simplified

    # Compute alignment
    correlation = compute_alignment(agent.engagement_log, fmri_data)
    print(f"Neuro-alignment correlation: {correlation:.3f}")

if __name__ == "__main__":
    main()
