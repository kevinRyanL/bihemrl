# experiments/ablation_study.py

import os
import subprocess

CONFIGS = [
    ("Full BiHemRL", "configs/metaworld.yaml"),
    ("No Arbitration", "configs/ablation_no_arbitration.yaml"),
    ("No Consolidation", "configs/ablation_no_consolidation.yaml"),
    ("Single Hemisphere (RH)", "configs/ablation_single_hemisphere.yaml")
]

def run_ablation(name, config_path):
    print(f"\n🚀 Running: {name}")
    cmd = f"python experiments/train_metaworld_continuous.py --config {config_path}"
    os.system(cmd)

if __name__ == "__main__":
    for name, config_path in CONFIGS:
        run_ablation(name, config_path)