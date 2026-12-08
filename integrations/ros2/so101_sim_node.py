"""ROS 2 node: the SO-101 arm in MuJoCo behind standard ROS topics.

The node owns the simulator. Other nodes see only topics, as with a real arm:

  publishes   /joint_states         sensor_msgs/JointState   50 Hz   position [rad], velocity [rad/s]
  subscribes  /so101/joint_command  sensor_msgs/JointState           position target [rad]

The MJCF position actuators (a PD loop) track the target. A real driver node
with the same two topics can replace this node; no other node changes.

Run (from the repository root):
  pixi run -e ros python integrations/ros2/so101_sim_node.py
"""

import pathlib

import mujoco
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import JointState

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENE = ROOT / "third_party" / "mujoco_menagerie" / "robotstudio_so101" / "scene.xml"
PUBLISH_HZ = 50.0


class So101Sim(Node):
    def __init__(self) -> None:
        super().__init__("so101_sim")
        self.declare_parameter("scene", str(SCENE))
        scene = self.get_parameter("scene").get_parameter_value().string_value
        self.model = mujoco.MjModel.from_xml_path(scene)
        self.data = mujoco.MjData(self.model)

        # One actuator for each joint. Read names and limits from the model.
        m = self.model
        self.joint_ids = [int(m.actuator_trnid[a, 0]) for a in range(m.nu)]
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in self.joint_ids]
        self.qadr = [int(m.jnt_qposadr[j]) for j in self.joint_ids]
        self.vadr = [int(m.jnt_dofadr[j]) for j in self.joint_ids]
        self.ctrl_min = m.actuator_ctrlrange[:, 0].copy()
        self.ctrl_max = m.actuator_ctrlrange[:, 1].copy()
        self.data.ctrl[:] = self.data.qpos[self.qadr]  # hold the start pose

        self.substeps = max(1, round(1.0 / PUBLISH_HZ / m.opt.timestep))
        self.pub = self.create_publisher(JointState, "/joint_states", 10)
        self.create_subscription(JointState, "/so101/joint_command", self.on_command, 10)
        self.create_timer(1.0 / PUBLISH_HZ, self.on_timer)
        self.get_logger().info(
            f"joints {self.names}, physics step {m.opt.timestep} s, {self.substeps} steps for each message"
        )

    def on_command(self, msg: JointState) -> None:
        """Stores the position target. Unknown joint names are ignored."""
        for name, position in zip(msg.name, msg.position):
            if name in self.names:
                i = self.names.index(name)
                self.data.ctrl[i] = float(np.clip(position, self.ctrl_min[i], self.ctrl_max[i]))

    def on_timer(self) -> None:
        """Advances the physics by one publish period, then publishes the joint state."""
        for _ in range(self.substeps):
            mujoco.mj_step(self.model, self.data)
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = self.names
        msg.position = [float(self.data.qpos[a]) for a in self.qadr]
        msg.velocity = [float(self.data.qvel[a]) for a in self.vadr]
        self.pub.publish(msg)


def main() -> None:
    rclpy.init()
    node = So101Sim()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
