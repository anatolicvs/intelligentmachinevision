# SPDX-License-Identifier: Apache-2.0
"""Camera node: replays the loader video at camera pace as sensor_msgs/Image and CameraInfo.

    python -m integrations.policy_api.ros2.camera_node --ros-args -p fps:=30.0 -p width:=1280 -p height:=720

Frame i is due at start + i / fps (frames.Replay). Its header stamp is that due time on the wall clock: the
capture time. The node preloads `seconds` of video, so decoding never delays a frame, and loops at the end.
CameraInfo carries the intrinsics of geometry.Camera.assumed (f = w / 2, a 90 degree field of view), the same
assumption as the prototype; the mounting (height, pitch) is a parameter of the geometry node.
"""

from __future__ import annotations

import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from integrations.policy_api import frames, geometry
from integrations.policy_api.ros2 import common

DEFAULTS = {"source": "video", "seconds": 20.0, "width": 1280, "height": 720, "fps": 30.0, "duration": 0.0,
            "wait_sub_s": 3.0, "qos_reliability": "best_effort", "qos_depth": 1}


class Camera(Node):
    def __init__(self):
        super().__init__("camera")
        self.p = common.declare(self, DEFAULTS)
        w, h = int(self.p["width"]), int(self.p["height"])
        if self.p["source"] == "video":
            self.frames, rate = common.video_frames(common.video_path(), self.p["seconds"], w, h)
        else:
            count = max(1, int(round(self.p["seconds"] * self.p["fps"])))
            self.frames, rate = common.synthetic_frames(count, w, h), self.p["fps"]
        q = common.qos(self.p["qos_reliability"], self.p["qos_depth"])
        self.pub = self.create_publisher(Image, common.TOPIC_IMAGE, q)
        self.pub_info = self.create_publisher(CameraInfo, common.TOPIC_INFO, q)
        cam = geometry.Camera.assumed(w, h)
        self.info = CameraInfo(width=w, height=h, distortion_model="plumb_bob", d=[0.0] * 5,
                               k=[cam.f, 0.0, cam.cx, 0.0, cam.f, cam.cy, 0.0, 0.0, 1.0],
                               p=[cam.f, 0.0, cam.cx, 0.0, 0.0, cam.f, cam.cy, 0.0, 0.0, 0.0, 1.0, 0.0])
        self.info.header.frame_id = "camera"
        self.log = common.JsonlLog("camera")
        self.get_logger().info(f"{len(self.frames)} frames of {w} x {h} ({self.p['source']} at {rate:.1f} frames/s), "
                               f"publish at {self.p['fps']} frames/s, QoS {self.p['qos_reliability']} "
                               f"depth {self.p['qos_depth']}")

    def _wait_for_subscribers(self) -> None:
        wait_s = float(self.p["wait_sub_s"])
        if wait_s <= 0.0:
            return
        deadline = time.monotonic() + wait_s
        while rclpy.ok() and time.monotonic() < deadline:
            if self.pub.get_subscription_count() > 0:
                time.sleep(0.1)
                return
            time.sleep(0.02)

    def run(self) -> None:
        self._wait_for_subscribers()
        rep = frames.Replay(self.p["fps"])
        offset = time.time() - time.monotonic()          # wall clock = monotonic + offset, fixed for the run
        n = len(self.frames)
        i = 0
        while rclpy.ok():
            late = rep.wait(i)
            stamp = rep.due(i) + offset
            if self.p["duration"] and stamp - (rep.start + offset) >= self.p["duration"]:
                break
            rgb = self.frames[i % n]
            t0 = time.time()
            msg = Image(height=rgb.shape[0], width=rgb.shape[1], encoding="rgb8", is_bigendian=0,
                        step=rgb.shape[1] * 3, data=rgb.tobytes())
            msg.header.stamp = common.to_stamp(stamp)
            msg.header.frame_id = "camera"
            t1 = time.time()
            self.pub.publish(msg)
            t2 = time.time()
            self.info.header.stamp = msg.header.stamp
            self.pub_info.publish(self.info)
            self.log.add(key=common.stamp_key(msg.header.stamp), i=i, stamp=stamp, late=late, t_build=t1 - t0,
                         t_pub=t2, publish_s=t2 - t1, bytes=len(msg.data))
            i += 1


def main() -> None:
    rclpy.init()
    node = Camera()
    try:
        node.run()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.log.close()
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
