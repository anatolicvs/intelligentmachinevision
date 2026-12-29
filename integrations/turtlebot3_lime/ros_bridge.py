"""The simulated robot behind the ROS 2 topics of the upstream tutorials.

Upstream connects Isaac Sim to ROS 2 with Action Graphs (tutorials 06 to 09 and 12,
`isaac/common/graphs.py`). This node gives the MuJoCo robot the same topic names and frames.
A ROS 2 program of upstream that needs only these topics then runs with this simulator.

Run in the environment `ros`, from the repository root:

    pixi run --frozen -e ros python -m integrations.turtlebot3_lime.ros_bridge

| Topic | Type | Direction | Upstream graph |
|---|---|---|---|
| /clock | rosgraph_msgs/Clock | out | graphs.py:25 |
| /cmd_vel | geometry_msgs/Twist | in | graphs.py:45 |
| /odom, /tf (odom -> base_footprint) | nav_msgs/Odometry, tf2_msgs/TFMessage | out | graphs.py:84 |
| /joint_states, /isaac_joint_states | sensor_msgs/JointState | out | graphs.py:84 |
| /isaac_joint_commands | sensor_msgs/JointState | in | graphs.py:143 |
| /scan (frame base_scan, -1 for no return) | sensor_msgs/LaserScan | out | graphs.py:277 |
| /imu (frame imu_link) | sensor_msgs/Imu | out | graphs.py:316 |

The camera topics are not here.
"""

import math

import rclpy
from geometry_msgs.msg import TransformStamped, Twist
from nav_msgs.msg import Odometry
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, LaserScan
from tf2_msgs.msg import TFMessage

from . import room
from .model import ARM_JOINTS, GRIPPER_JOINT, GRIPPER_MIMIC_JOINT, LIDAR_HZ, LIDAR_MAX, LIDAR_MIN, LIDAR_SAMPLES, WHEEL_JOINTS
from .sim import DT, LimeSim

JOINTS = (*WHEEL_JOINTS, *ARM_JOINTS, GRIPPER_JOINT, GRIPPER_MIMIC_JOINT)


class LimeBridge(Node):
    def __init__(self, world=None):
        super().__init__("lime_mujoco")
        self.sim = LimeSim(world=room.world_xml(objects=False) if world is None else world)
        m = self.sim.model
        self.q = [m.joint(j).qposadr[0] for j in JOINTS]
        self.v = [m.joint(j).dofadr[0] for j in JOINTS]
        self.clock = self.create_publisher(Clock, "/clock", 10)
        self.odom = self.create_publisher(Odometry, "/odom", 10)
        self.tf = self.create_publisher(TFMessage, "/tf", 10)
        self.joints = [self.create_publisher(JointState, topic, 10) for topic in ("/joint_states", "/isaac_joint_states")]
        self.scan = self.create_publisher(LaserScan, "/scan", 10)
        self.imu = self.create_publisher(Imu, "/imu", 10)
        self.create_subscription(Twist, "/cmd_vel", self.on_cmd_vel, 10)
        self.create_subscription(JointState, "/isaac_joint_commands", self.on_joint_command, 10)
        self.cycles, self.scan_every = 0, round(1.0 / (LIDAR_HZ * DT))
        self.create_timer(DT, self.on_timer)  # one control cycle of the simulation for each 1/60 s of wall time

    def on_cmd_vel(self, msg):
        self.sim.cmd_vel(msg.linear.x, msg.angular.z)

    def on_joint_command(self, msg):
        targets = dict(zip(msg.name, msg.position))
        if all(name in targets for name in ARM_JOINTS):
            self.sim.set_arm([targets[name] for name in ARM_JOINTS])
        if GRIPPER_JOINT in targets:
            self.sim.gripper(targets[GRIPPER_JOINT])

    def stamp(self):
        seconds = self.sim.time
        msg = Clock()
        msg.clock.sec, msg.clock.nanosec = int(seconds), int((seconds % 1.0) * 1e9)
        return msg.clock

    def on_timer(self):
        sim = self.sim
        sim.step()
        self.cycles += 1
        now = self.stamp()
        self.clock.publish(Clock(clock=now))

        x, y, yaw = sim.pose()
        v, w = sim.body_velocity()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = now, "odom", "base_footprint"
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(yaw / 2.0), math.cos(yaw / 2.0)
        odom.twist.twist.linear.x, odom.twist.twist.angular.z = v, w
        self.odom.publish(odom)
        transform = TransformStamped()
        transform.header, transform.child_frame_id = odom.header, "base_footprint"
        transform.transform.translation.x, transform.transform.translation.y = x, y
        transform.transform.rotation = odom.pose.pose.orientation
        self.tf.publish(TFMessage(transforms=[transform]))

        state = JointState()
        state.header.stamp, state.name = now, list(JOINTS)
        state.position = [float(p) for p in sim.data.qpos[self.q]]
        state.velocity = [float(p) for p in sim.data.qvel[self.v]]
        for publisher in self.joints:
            publisher.publish(state)

        gyro, accel = sim.imu()
        imu = Imu()
        imu.header.stamp, imu.header.frame_id = now, "imu_link"
        imu.orientation = odom.pose.pose.orientation
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = (float(g) for g in gyro)
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = (float(a) for a in accel)
        self.imu.publish(imu)

        if self.cycles % self.scan_every == 0:
            scan = LaserScan()
            scan.header.stamp, scan.header.frame_id = now, "base_scan"
            scan.angle_min, scan.angle_increment = 0.0, 2.0 * math.pi / LIDAR_SAMPLES
            scan.angle_max = 2.0 * math.pi - scan.angle_increment
            scan.scan_time, scan.range_min, scan.range_max = 1.0 / LIDAR_HZ, LIDAR_MIN, LIDAR_MAX
            scan.ranges = [float(r) for r in sim.scan()]
            self.scan.publish(scan)


def main():
    rclpy.init()
    node = LimeBridge()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
