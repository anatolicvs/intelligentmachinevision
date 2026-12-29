# SPDX-License-Identifier: Apache-2.0
"""Geometry node: maps the pile pixel to a point on the flat ground with geometry.pixel_to_ground.

    python -m integrations.policy_api.ros2.geometry_node --ros-args -p cam_height:=2.0 -p pitch_deg:=30.0

Intrinsics (f, cx, cy) come from the newest CameraInfo; the mounting (height above the ground, pitch) is a
parameter, as a static transform would give it on a machine. Output: geometry_msgs/PointStamped on
/geometry/pile_ground, frame "ground": x = X (lateral, m), y = Y (forward, m), z = 0. The stamp stays the capture
stamp. A pixel at or above the horizon has no ground point: the node publishes nothing and counts it.
"""

from __future__ import annotations

import math
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo

from integrations.policy_api import geometry
from integrations.policy_api.ros2 import common

DEFAULTS = {"cam_height": 2.0, "pitch_deg": 30.0, "qos_reliability": "best_effort", "qos_depth": 1,
            "executor": "single"}


class Geometry(Node):
    def __init__(self):
        super().__init__("geometry")
        self.p = common.declare(self, DEFAULTS)
        self.cam = None
        q = common.qos(self.p["qos_reliability"], self.p["qos_depth"])
        self.create_subscription(CameraInfo, common.TOPIC_INFO, self.on_info, q)
        self.create_subscription(PointStamped, common.TOPIC_PIXEL, self.on_pixel, q)
        self.pub = self.create_publisher(PointStamped, common.TOPIC_GROUND, q)
        self.log = common.JsonlLog("geometry")
        self.above_horizon = 0

    def on_info(self, msg: CameraInfo) -> None:
        k = msg.k
        f, cx, cy = float(k[0]), float(k[2]), float(k[5])
        if self.cam is None or (self.cam.f, self.cam.cx, self.cam.cy) != (f, cx, cy):
            self.cam = geometry.Camera(f=f, cx=cx, cy=cy, height=float(self.p["cam_height"]),
                                       pitch=math.radians(self.p["pitch_deg"]))

    def on_pixel(self, msg: PointStamped) -> None:
        t_recv = time.time()
        if self.cam is None or msg.point.z < 0:
            self.log.add(key=common.stamp_key(msg.header.stamp), t_recv=t_recv, t_pub=None, why="no camera or box")
            return
        x, y = geometry.pixel_to_ground(self.cam, msg.point.x, msg.point.y)
        if not (np.isfinite(x) and np.isfinite(y)):
            self.above_horizon += 1
            self.log.add(key=common.stamp_key(msg.header.stamp), t_recv=t_recv, t_pub=None, why="above horizon")
            return
        out = PointStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "ground"
        out.point.x, out.point.y = float(x), float(y)
        self.pub.publish(out)
        self.log.add(key=common.stamp_key(msg.header.stamp), t_recv=t_recv, t_pub=time.time(), X=float(x),
                     Y=float(y))


def main() -> None:
    rclpy.init()
    node = Geometry()
    common.spin(node, node.p["executor"])


if __name__ == "__main__":
    main()
