# ros2_ws/src/bihemrl_deploy/bihemrl_deploy/lifecycle_policy_node.py

from rclpy.lifecycle import LifecycleNode, TransitionCallbackReturn
from rclpy.lifecycle.node import LifecycleState

class LifecycleBiHemRLNode(LifecycleNode):
    def __init__(self):
        super().__init__('lifecycle_bihemrl_node')
        self.policy = None

    def on_configure(self, state: LifecycleState) -> TransitionCallbackReturn:
        try:
            self.policy = torch.jit.load('bihemrl_policy_fp16_trt.ts').cuda().half()
            self.policy.eval()
            self.get_logger().info("Policy loaded successfully")
            return TransitionCallbackReturn.SUCCESS
        except Exception as e:
            self.get_logger().error(f"Failed to load policy: {e}")
            return TransitionCallbackReturn.ERROR

    def on_activate(self, state: LifecycleState) -> TransitionCallbackReturn:
        # Start subscribers/publishers
        self.image_sub = self.create_subscription(Image, '/camera/image', self.callback, 10)
        return super().on_activate(state)

    def on_deactivate(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.destroy_subscription(self.image_sub)
        return super().on_deactivate(state)

    def on_cleanup(self, state: LifecycleState) -> TransitionCallbackReturn:
        self.policy = None
        return TransitionCallbackReturn.SUCCESS