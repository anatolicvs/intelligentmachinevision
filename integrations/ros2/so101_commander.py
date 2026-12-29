"""ROS 2 node: move the SO-101 to a joint target with a cosine profile.

  subscribes  /joint_states         sensor_msgs/JointState   measured position [rad]
  publishes   /so101/joint_command  sensor_msgs/JointState   position target [rad]

The node reads the measured pose first. Then it sends a smooth target from that
pose to the goal. It exits with status 0 when all joints are inside the
tolerance, and with status 1 on a timeout.

Run (from the repository root, with so101_sim_node.py in a second shell):
  pixi run -e ros python integrations/ros2/so101_commander.py
"""

import math
import sys

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState

# Hover pose of the SO-101 pick task, in rad. Gripper open.
# Source: mujoco_playground/robots/so101/real/constant.py:101-103.
GOAL = {
    "shoulder_pan": -0.192,
    "shoulder_lift": -0.262,
    "elbow_flex": 0.253,
    "wrist_flex": 1.13,
    "wrist_roll": 0.0793,
    "gripper": 0.80,
}
MOVE_SECONDS = 2.0
SETTLE_SECONDS = 3.0
TOLERANCE_RAD = 0.05
COMMAND_HZ = 50.0


class So101Commander(Node):
    def __init__(self) -> None:
        super().__init__("so101_commander")
        self.start = None      # measured pose at the first message
        self.measured = {}     # newest measured pose
        self.t = 0.0           # time since the first command, in seconds
        self.result = None     # exit status, set when the move ends
        self.pub = self.create_publisher(JointState, "/so101/joint_command", 10)
        self.create_subscription(JointState, "/joint_states", self.on_state, 10)
        self.create_timer(1.0 / COMMAND_HZ, self.on_timer)

    def on_state(self, msg: JointState) -> None:
        self.measured = dict(zip(msg.name, msg.position))
        if self.start is None and all(name in self.measured for name in GOAL):
            self.start = dict(self.measured)
            self.get_logger().info("first joint state received, the move starts")

    def on_timer(self) -> None:
        if self.start is None or self.result is not None:
            return
        self.t += 1.0 / COMMAND_HZ
        # Cosine profile: s goes from 0 to 1 with zero speed at both ends.
        s = 0.5 * (1.0 - math.cos(math.pi * min(self.t / MOVE_SECONDS, 1.0)))
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = list(GOAL)
        msg.position = [self.start[n] + s * (GOAL[n] - self.start[n]) for n in GOAL]
        self.pub.publish(msg)

        if self.t < MOVE_SECONDS:
            return
        error = max(abs(self.measured[n] - GOAL[n]) for n in GOAL)
        if error < TOLERANCE_RAD:
            self.get_logger().info(f"goal reached, largest joint error {error:.4f} rad")
            self.result = 0
        elif self.t > MOVE_SECONDS + SETTLE_SECONDS:
            self.get_logger().error(f"timeout, largest joint error {error:.4f} rad")
            self.result = 1


def main() -> None:
    rclpy.init()
    node = So101Commander()
    while rclpy.ok() and node.result is None:
        rclpy.spin_once(node, timeout_sec=0.1)
    result = 1 if node.result is None else node.result
    node.destroy_node()
    rclpy.try_shutdown()
    sys.exit(result)


if __name__ == "__main__":
    main()
