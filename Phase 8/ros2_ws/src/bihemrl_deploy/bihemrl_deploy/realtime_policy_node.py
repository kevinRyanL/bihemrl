# ros2_ws/src/bihemrl_deploy/bihemrl_deploy/realtime_policy_node.py

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from sensor_msgs.msg import Image, JointState
from cv_bridge import CvBridge
import torch
import numpy as np
import time

class RealtimeBiHemRLNode(Node):
    def __init__(self):
        super().__init__('realtime_bihemrl_node')
        
        # QoS for real-time
        qos_profile = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=1
        )

        self.image_sub = self.create_subscription(
            Image, '/camera/color/image_raw', self.image_callback, qos_profile)
        self.joint_sub = self.create_subscription(
            JointState, '/joint_states', self.joint_callback, qos_profile)
        self.action_pub = self.create_publisher(JointState, '/scaled_joint_trajectory_controller/joint_trajectory', 10)

        self.bridge = CvBridge()
        self.policy = torch.jit.load('bihemrl_policy_fp16_trt.ts').half().cuda()
        self.policy.eval()

        self.latest_image = None
        self.latest_joints = None
        self.task_emb = np.random.randn(512).astype(np.float16)  # From CLIP

        # Real-time thread
        self.create_timer(0.02, self.control_loop)  # 50 Hz

    def image_callback(self, msg):
        cv_image = self.bridge.imgmsg_to_cv2(msg, "bgr8")
        # Resize and preprocess for policy (simplified)
        resized = cv2.resize(cv_image, (224, 224))
        self.latest_image = resized.astype(np.float16) / 255.0

    def joint_callback(self, msg):
        self.latest_joints = np.array(msg.position, dtype=np.float16)

    def control_loop(self):
        if self.latest_image is None or self.latest_joints is None:
            return

        start_time = time.time()

        # Concatenate joints + image features (simplified: use flattened image)
        # In practice: use CNN backbone
        obs = np.concatenate([
            self.latest_joints,
            self.latest_image.flatten()
        ][:256]).astype(np.float16)  # Truncate to fit input size

        state = np.concatenate([obs, self.task_emb]).astype(np.float16)
        state_tensor = torch.from_numpy(state).unsqueeze(0).cuda().half()

        # Inference
        with torch.no_grad():
            action_mean = self.policy(state_tensor)[0].cpu().numpy()

        # Publish action
        action_msg = JointState()
        action_msg.position = action_mean.tolist()[:6]  # UR5 has 6 joints
        self.action_pub.publish(action_msg)

        latency = (time.time() - start_time) * 1000
        self.get_logger().info(f'Latency: {latency:.1f}ms', throttle_duration_sec=1)