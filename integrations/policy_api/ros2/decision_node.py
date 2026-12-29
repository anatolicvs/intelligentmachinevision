# SPDX-License-Identifier: Apache-2.0
"""Decision node: converts the latest ground target into a safe velocity command on /decision/cmd.

    python -m integrations.policy_api.ros2.decision_node --ros-args -p control_hz:=20.0 -p max_age_s:=0.5

Subscribes to /geometry/pile_ground (geometry_msgs/PointStamped, frame "ground", x = X lateral m, y = Y forward m)
and runs a periodic control timer at `control_hz`. On each tick it checks freshness with freshness.admit:
  - fresh target (now - capture_t <= max_age_s): proportional heading + forward approach TwistStamped
  - missing or stale target: zero TwistStamped (safe stop)

The output header stamp equals the capture stamp of the frame used (or wall time before the first frame), so
downstream monitors and experiments.py can measure end-to-end decision age directly from /decision/cmd.
"""

from __future__ import annotations

import math
import time

import rclpy
from geometry_msgs.msg import PointStamped, TwistStamped
from rclpy.node import Node

from integrations.policy_api import freshness
from integrations.policy_api.ros2 import common

DEFAULTS = {
    "control_hz": 20.0,
    "max_age_s": 0.5,
    "stop_dist_m": 1.5,
    "k_v": 0.5,
    "k_yaw": 1.2,
    "max_speed": 2.0,
    "max_omega": 1.0,
    "qos_reliability": "best_effort",
    "qos_depth": 1,
    "executor": "single",
}


def compute_twist(x: float, y: float, stop_dist_m: float = 1.5, k_v: float = 0.5, k_yaw: float = 1.2,
                  max_speed: float = 2.0, max_omega: float = 1.0) -> tuple[float, float]:
    """Proportional approach command (vx m/s, wz rad/s) toward ground point (X right, Y forward).

    In ROS base_link FLU axes (x forward, y left, z up), a target to the right (X > 0) requires a clockwise turn
    (wz < 0), so heading error alpha = atan2(X, Y) maps to wz = -k_yaw * alpha.
    """
    if not (math.isfinite(x) and math.isfinite(y)) or y <= 0.0:
        return 0.0, 0.0
    dist = math.hypot(x, y)
    alpha = math.atan2(x, y)
    wz = max(-max_omega, min(max_omega, -k_yaw * alpha))
    vx = 0.0 if dist <= stop_dist_m else max(0.0, min(max_speed, k_v * (dist - stop_dist_m)))
    return float(vx), float(wz)


class Decision(Node):
    def __init__(self):
        super().__init__("decision")
        self.p = common.declare(self, DEFAULTS)
        self.latest = None           # (capture_t, key, stamp_msg, recv_t, X, Y)
        self.stale_stops = 0
        self.ticks = 0
        q = common.qos(self.p["qos_reliability"], self.p["qos_depth"])
        self.create_subscription(PointStamped, common.TOPIC_GROUND, self.on_ground, q)
        self.pub = self.create_publisher(TwistStamped, common.TOPIC_CMD, common.qos("best_effort", 1))
        period = 1.0 / max(1e-3, float(self.p["control_hz"]))
        self.timer = self.create_timer(period, self.on_tick)
        self.log = common.JsonlLog("decision")
        self.get_logger().info(f"control {self.p['control_hz']} Hz, max_age_s {self.p['max_age_s']}, "
                               f"QoS {self.p['qos_reliability']} depth {self.p['qos_depth']}")

    def on_ground(self, msg: PointStamped) -> None:
        t_recv = time.time()
        cap_t = common.from_stamp(msg.header.stamp)
        key = common.stamp_key(msg.header.stamp)
        if self.latest is None or key >= self.latest[1]:
            self.latest = (cap_t, key, msg.header.stamp, t_recv, float(msg.point.x), float(msg.point.y))

    def on_tick(self) -> None:
        now = time.time()
        self.ticks += 1
        max_age = float(self.p["max_age_s"])
        gate = None if max_age <= 0.0 else max_age
        cmd = TwistStamped()
        cmd.header.frame_id = "base_link"
        if self.latest is None:
            cmd.header.stamp = common.to_stamp(now)
            self.pub.publish(cmd)
            self.log.add(tick=self.ticks, tick_t=now, key=None, capture_t=None, age_s=None,
                         fresh=False, vx=0.0, wz=0.0, why="no target")
            return
        cap_t, key, stamp_msg, recv_t, x, y = self.latest
        age_s = now - cap_t
        fresh = freshness.admit(cap_t, now, gate)
        cmd.header.stamp = stamp_msg
        if fresh:
            vx, wz = compute_twist(x, y, float(self.p["stop_dist_m"]), float(self.p["k_v"]),
                                   float(self.p["k_yaw"]), float(self.p["max_speed"]), float(self.p["max_omega"]))
            why = "ok"
        else:
            vx, wz = 0.0, 0.0
            self.stale_stops += 1
            why = "stale"
        cmd.twist.linear.x = vx
        cmd.twist.angular.z = wz
        self.pub.publish(cmd)
        self.log.add(tick=self.ticks, tick_t=now, key=key, capture_t=cap_t, recv_t=recv_t,
                     age_s=age_s, fresh=fresh, vx=vx, wz=wz, X=x, Y=y, why=why)


def main() -> None:
    rclpy.init()
    node = Decision()
    common.spin(node, node.p["executor"])


if __name__ == "__main__":
    main()
