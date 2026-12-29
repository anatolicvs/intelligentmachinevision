"""Smoke test of the ROS 2 bridge: the checks of upstream tutorials 06, 07 and 09 on the MuJoCo robot.

Run in the environment `ros`, from the repository root:

    pixi run --frozen -e ros python -m integrations.turtlebot3_lime.ros_smoke

It starts the bridge and the node `scan_fix.py` of upstream, unchanged. Then it drives the
robot with /cmd_vel for 3 simulated seconds and reads the topics. It prints PASS or FAIL for
each check. The ROS traffic stays on this computer.
"""

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
os.environ.setdefault("ROS_DOMAIN_ID", str(os.getuid() % 100 + 1))
os.environ.setdefault("ROS_LOG_DIR", tempfile.mkdtemp(prefix="lime_ros_log_"))

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Imu, JointState, LaserScan
from tf2_msgs.msg import TFMessage

from .urdf import UPSTREAM, upstream_available

SCAN_FIX = UPSTREAM / "ros2_ws" / "src" / "lime_isaac_bringup" / "scripts" / "scan_fix.py"


class Probe(Node):
    def __init__(self):
        super().__init__("lime_smoke")
        self.last = {}
        for topic, kind in (("/clock", Clock), ("/odom", Odometry), ("/tf", TFMessage), ("/joint_states", JointState),
                            ("/imu", Imu), ("/isaac_joint_states", JointState)):
            self.create_subscription(kind, topic, lambda msg, topic=topic: self.last.__setitem__(topic, msg), 10)
        for topic in ("/scan", "/scan_fixed"):
            self.create_subscription(LaserScan, topic, lambda msg, topic=topic: self.last.__setitem__(topic, msg),
                                     qos_profile_sensor_data)
        self.cmd = self.create_publisher(Twist, "/cmd_vel", 10)

    def sim_time(self):
        clock = self.last["/clock"].clock
        return clock.sec + clock.nanosec * 1e-9

    def spin_until(self, done, timeout=20.0):
        end = self.get_clock().now().nanoseconds + int(timeout * 1e9)
        while not done() and self.get_clock().now().nanoseconds < end:
            rclpy.spin_once(self, timeout_sec=0.05)
        return done()


def main():
    children = [subprocess.Popen([sys.executable, "-m", "integrations.turtlebot3_lime.ros_bridge"])]
    with_fix = upstream_available()
    if with_fix:
        children.append(subprocess.Popen([sys.executable, str(SCAN_FIX)]))
    rclpy.init()
    probe, results, record = Probe(), [], []

    def report(name, ok, detail):
        results.append(ok)
        record.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"[lime_ros][test] {name}: {'PASS' if ok else 'FAIL'} ({detail})", flush=True)

    try:
        needed = ["/clock", "/odom", "/tf", "/joint_states", "/imu", "/scan"] + (["/scan_fixed"] if with_fix else [])
        ready = probe.spin_until(lambda: all(t in probe.last for t in needed), timeout=40.0)
        report("topics arrive", ready, f"seen: {sorted(probe.last)}")
        if not ready:
            return 1
        start_time, start = probe.sim_time(), probe.last["/odom"].pose.pose.position
        x0, y0 = start.x, start.y
        command = Twist()
        command.linear.x = 0.2
        probe.spin_until(lambda: probe.cmd.publish(command) or probe.sim_time() - start_time >= 3.0)
        probe.cmd.publish(Twist())
        stop_time = probe.sim_time()
        probe.spin_until(lambda: probe.sim_time() - stop_time >= 0.5)
        odom = probe.last["/odom"]
        distance = math.hypot(odom.pose.pose.position.x - x0, odom.pose.pose.position.y - y0)
        report("/clock runs", probe.sim_time() > start_time + 3.0, f"simulated time {probe.sim_time():.1f} s")
        report("/cmd_vel 0.2 m/s for 3 s drives 0.6 m", abs(distance - 0.6) < 0.06, f"{distance:.3f} m on /odom")
        transform = probe.last["/tf"].transforms[0]
        report("/tf has odom -> base_footprint", (transform.header.frame_id, transform.child_frame_id) == ("odom", "base_footprint")
               and abs(transform.transform.translation.x - odom.pose.pose.position.x) < 0.02, f"x {transform.transform.translation.x:.3f} m")
        joints = probe.last["/joint_states"]
        report("/joint_states has the 10 moving joints", len(joints.name) == 10 and "wheel_left_joint" in joints.name
               and abs(joints.position[joints.name.index("wheel_left_joint")] - distance / 0.06) < 1.0,
               f"wheel_left_joint turned {joints.position[joints.name.index('wheel_left_joint')]:.2f} rad")
        imu = probe.last["/imu"]
        report("/imu shows gravity", abs(imu.linear_acceleration.z - 9.81) < 0.3 and imu.header.frame_id == "imu_link",
               f"a_z {imu.linear_acceleration.z:.2f} m/s^2")
        scan = probe.last["/scan"]
        holes = sum(r < 0 for r in scan.ranges)
        report("/scan has 360 beams and -1 for no return", len(scan.ranges) == 360 and holes > 0 and scan.header.frame_id == "base_scan",
               f"{holes} beams without return")
        if with_fix:
            fixed = probe.last["/scan_fixed"]
            report("upstream scan_fix.py turns each -1 into inf", all(r >= fixed.range_min for r in fixed.ranges)
                   and sum(math.isinf(r) for r in fixed.ranges) > 0, f"{sum(math.isinf(r) for r in fixed.ranges)} inf, 0 negative")
    finally:
        probe.destroy_node()
        rclpy.try_shutdown()
        for child in children:
            child.send_signal(signal.SIGINT)  # both nodes stop cleanly on Ctrl+C
        for child in children:
            try:
                child.wait(timeout=5)
            except subprocess.TimeoutExpired:
                child.kill()
    print(f"[lime_ros][test] {'PASS' if all(results) else 'FAIL'}: {sum(results)} of {len(results)} checks", flush=True)
    out = Path(__file__).resolve().parent / "results" / "ros_smoke.json"
    out.write_text(json.dumps({"passed": sum(results), "checks": record}, indent=1) + "\n")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
