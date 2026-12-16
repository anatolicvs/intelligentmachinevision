# SPDX-License-Identifier: Apache-2.0
"""Perception node: finds the pile in each camera image it takes and publishes its ground-contact pixel.

    python -m integrations.policy_api.ros2.perception_node --ros-args -p backend:=stub -p service_ms:=100.0
    python -m integrations.policy_api.ros2.perception_node --ros-args -p backend:=florence -p vision:=trt_fp16

Output: geometry_msgs/PointStamped on /perception/pile_pixel: x = u, y = v (pixels of the received image) of the
bottom center of the pile box (the rule of schema.plan), z = 1; z = -1 when the detector finds no pile.
The stamp is the capture stamp of the image.

Backends:
  stub      a stand-in with a fixed service time: it waits `service_ms` (sleep: the GIL is free, as in a GPU
            call; spin: the GIL is held, as in pure-Python work) and returns the pixel `stub_pixel`. The
            experiments use it to set the consumer speed exactly.
  florence  the Florence-2-large detector of florence.py ("pile of gravel" prompt, beam `beams`) on the GPU; the
            vision encoder in PyTorch FP16 or a TensorRT engine of edge/ (vision:=trt_fp16, trt_int8_entropy).
            Needs the packages of the edge environment: EDGE_SITE_PACKAGES names its site-packages folder.
"""

from __future__ import annotations

import os
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Image

from integrations.policy_api.ros2 import common

DEFAULTS = {"backend": "stub", "service_ms": 50.0, "stub_work": "sleep", "stub_pixel": [640.0, 520.0],
            "vision": "torch_fp16", "beams": 1, "machine": "wheel_loader", "target_object": "pile",
            "qos_reliability": "best_effort", "qos_depth": 1, "executor": "single", "callback_group": "auto"}


def box_bottom_center(box) -> tuple[float, float]:
    """Bottom center (u, v) of a pixel box [x0, y0, x1, y1], matching schema.plan ground-contact convention."""
    from integrations.policy_api import schema

    x0, y0, x1, y1 = schema.normalize_box(box)
    return (x0 + x1) / 2.0, float(y1)


class FlorenceDetector:
    """Florence-2 detection of a target object in one RGB frame; the vision encoder can be a TensorRT engine."""

    def __init__(self, vision: str, beams: int, machine: str = "wheel_loader", target_object: str = "pile"):
        extra = os.environ.get("EDGE_SITE_PACKAGES")
        if extra and extra not in sys.path:
            sys.path.append(extra)          # after the ROS packages, so that ROS keeps its own numpy
        import torch

        from integrations.policy_api import florence
        from integrations.policy_api.edge import bench, export, trt_engine

        if machine not in florence.PHRASES or target_object not in florence.PHRASES[machine]:
            raise ValueError(f"unknown target ({machine!r}, {target_object!r})")
        self.torch = torch
        self.prompt = florence.TASK + florence.PHRASES[machine][target_object]
        self.task = florence.TASK
        self.proc, self.model = export.load_florence("float16", "sdpa")
        self.eng = None
        if vision.startswith("trt_"):
            self.eng = trt_engine.Engine(trt_engine.engine_path(vision.split("_", 1)[1]), profile=0)

            def fn(x):
                y = self.eng(x)
                self.eng.stream.synchronize()
                return y
            bench.patch_vision(self.model, fn)
        self.beams = beams

    def __call__(self, rgb: np.ndarray):
        from PIL import Image as PImage

        h, w = rgb.shape[:2]
        enc = self.proc(text=[self.prompt], images=[PImage.fromarray(rgb)], return_tensors="pt").to("cuda")
        enc["pixel_values"] = enc["pixel_values"].half()
        with self.torch.no_grad():
            gen = self.model.generate(**enc, max_new_tokens=32, num_beams=self.beams, do_sample=False)
        text = self.proc.batch_decode(gen, skip_special_tokens=False)[0]
        res = self.proc.post_process_generation(text, task=self.task, image_size=(w, h))[self.task]
        b = res.get("bboxes") or []
        if not b:
            return None
        return box_bottom_center(b[0])


class Perception(Node):
    def __init__(self):
        super().__init__("perception")
        from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup

        self.p = common.declare(self, DEFAULTS)
        self.detector = FlorenceDetector(
            self.p["vision"], int(self.p["beams"]), self.p["machine"], self.p["target_object"]
        ) if self.p["backend"] == "florence" else None
        cg_kind = self.p["callback_group"]
        if cg_kind == "auto":
            cg_kind = "reentrant" if self.p["executor"] == "multi" else "mutually_exclusive"
        self.cb_group = ReentrantCallbackGroup() if cg_kind == "reentrant" else MutuallyExclusiveCallbackGroup()
        q = common.qos(self.p["qos_reliability"], self.p["qos_depth"])
        self.sub = self.create_subscription(Image, common.TOPIC_IMAGE, self.on_image, q,
                                            callback_group=self.cb_group)
        self.pub = self.create_publisher(PointStamped, common.TOPIC_PIXEL, q)
        self.log = common.JsonlLog("perception")
        self.get_logger().info(f"backend {self.p['backend']}, QoS {self.p['qos_reliability']} depth "
                               f"{self.p['qos_depth']}, executor {self.p['executor']}, cb_group {cg_kind}")

    def detect(self, rgb: np.ndarray):
        if self.detector is not None:
            return self.detector(rgb)
        s = self.p["service_ms"] / 1e3
        if self.p["stub_work"] == "spin":
            common.busy_wait(s)
        else:
            time.sleep(s)
        return tuple(self.p["stub_pixel"])

    def on_image(self, msg: Image) -> None:
        t_recv = time.time()
        arr = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width, 3)
        rgb = arr[:, :, ::-1] if msg.encoding == "bgr8" else arr
        t_conv = time.time()
        px = self.detect(rgb)
        t_done = time.time()
        out = PointStamped()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = "camera_pixels"
        if px is None:
            out.point.z = -1.0
        else:
            out.point.x, out.point.y, out.point.z = float(px[0]), float(px[1]), 1.0
        self.pub.publish(out)
        self.log.add(key=common.stamp_key(msg.header.stamp), t_recv=t_recv, convert_s=t_conv - t_recv,
                     detect_s=t_done - t_conv, t_pub=time.time(), found=px is not None,
                     u=None if px is None else float(px[0]), v=None if px is None else float(px[1]))


def main() -> None:
    rclpy.init()
    node = Perception()
    common.spin(node, node.p["executor"])


if __name__ == "__main__":
    main()
