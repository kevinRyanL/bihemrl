# utils/export_onnx.py

import torch
from core.agent import BiHemRLAgent

def export_policy_to_onnx(agent, obs_dim, task_emb_dim, filepath="bihemrl_policy.onnx"):
    agent.rh.eval()  # Use RH for deployment (most adaptive)
    
    # Dummy input: [obs + task_emb]
    dummy_obs = torch.randn(1, obs_dim)
    dummy_task_emb = torch.randn(1, task_emb_dim)
    dummy_input = torch.cat([dummy_obs, dummy_task_emb], dim=-1)

    torch.onnx.export(
        agent.rh,
        dummy_input,
        filepath,
        input_names=["state"],
        output_names=["action_mean"],
        dynamic_axes={"state": {0: "batch"}},
        opset_version=13
    )
    print(f"✅ Exported to {filepath}")