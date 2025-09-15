# experiments/train_object_detection_bihemrl.py

from core.perception.object_detector import ObjectDetectorWithGrounding
from envs.vision_language_wrapper import VisionLanguageGroundedEnv

def main():
    vlm_encoder = VisionLanguageEncoder()
    object_detector = ObjectDetectorWithGrounding()  # Uses YOLOv8 + CLIP
    
    base_env = gymnasium.make("FetchPickAndPlace-v2")
    env = VisionLanguageGroundedEnv(base_env, vlm_encoder, object_detector, "red block")
    
    # Initialize agent (same as before)
    obs_shape = (3, 224, 224)
    action_dim = env.action_space.shape[0]
    task_emb_dim = 512
    agent = BiHemRLAgent(obs_shape, action_dim, task_emb_dim, config, is_image=True)

    # Training loop (same structure)
    for episode in range(1000):
        obs = env.reset()
        done = False
        while not done:
            task_emb = env.text_emb.cpu().numpy()
            action, α = agent.act(obs, task_emb)
            obs, reward, done, truncated, info = env.step(action)