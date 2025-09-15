# experiments/hpo_bihemrl.py

import optuna
import yaml
import subprocess
import os

def objective(trial):
    # Define search space
    config = {
        'agent': {
            'lh_lr': trial.suggest_float('lh_lr', 1e-5, 1e-3, log=True),
            'rh_lr': trial.suggest_float('rh_lr', 1e-4, 3e-3, log=True),
            'entropy_coef': trial.suggest_float('entropy_coef', 0.001, 0.1),
            'clip_eps': trial.suggest_float('clip_eps', 0.1, 0.3),
        },
        'training': {
            'consolidation_threshold': trial.suggest_int('consolidation_threshold', 1000, 3000),
            'steps_per_update': trial.suggest_categorical('steps_per_update', [1024, 2048, 4096]),
        }
    }

    # Save trial config
    config_path = f"configs/trial_{trial.number}.yaml"
    with open(config_path, 'w') as f:
        yaml.dump(config, f)

    # Run training (set max episodes to 500 for speed)
    cmd = f"python experiments/train_metaworld_continuous.py --config {config_path} --max_episodes 500"
    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)

    # Parse final average reward (youll need to modify train script to output this)
    # For now, simulate reward
    avg_reward = 1500 + trial.number * 10  # Replace with actual metric extraction

    return avg_reward

if __name__ == "__main__":
    study = optuna.create_study(direction='maximize')
    study.optimize(objective, n_trials=50)

    print("Best trial:")
    trial = study.best_trial
    print(f"  Value: {trial.value}")
    print("  Params: ")
    for key, value in trial.params.items():
        print(f"    {key}: {value}")

    # Save best config
    with open("configs/best_hparams.yaml", 'w') as f:
        yaml.dump({'agent': trial.params}, f)
