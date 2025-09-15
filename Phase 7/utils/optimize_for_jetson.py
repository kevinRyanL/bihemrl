# utils/optimize_for_jetson.py

import torch
import torch_tensorrt

def optimize_policy_for_jetson(policy_path="bihemrl_policy.onnx", precision="fp16"):
    # Load ONNX model
    model = torch.onnx.load(policy_path)
    
    # Compile with TensorRT
    trt_model = torch_tensorrt.compile(
        model,
        inputs=[torch_tensorrt.Input((1, 256))],  # Adjust input shape
        enabled_precisions={torch.half} if precision == "fp16" else {torch.float},
        workspace_size=1 << 30,  # 1 GB
        min_block_size=3
    )
    
    # Save optimized model
    torch.jit.save(trt_model, f"bihemrl_policy_{precision}_trt.ts")
    print(f"✅ Saved TensorRT model: bihemrl_policy_{precision}_trt.ts")

# Run optimization
optimize_policy_for_jetson()