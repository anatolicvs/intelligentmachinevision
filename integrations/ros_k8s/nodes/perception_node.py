# SPDX-License-Identifier: Apache-2.0
"""Perception node: finds the bright block in each image and publishes its center in pixels.

The detector is the mean position of all bright pixels. INFERENCE_MS adds the time that a neural network would need.
"""
import time

import numpy as np
from geometry_msgs.msg import PointStamped
from robot_common import POD, TOPIC_IMAGE, TOPIC_TARGET, VERSION, Health, Log, image_qos, qos, run, setting, to_ns
from rclpy.node import Node
from sensor_msgs.msg import Image


class Perception(Node):
    def __init__(self):
        super().__init__("perception")
        time.sleep(setting("WARMUP_S", 0.0))      # the time to load a model
        self.log, self.count = Log("perception"), 0
        self.last_in = self.last_out = float("-inf")
        self.delay = setting("INFERENCE_MS", 10.0) / 1000
        self.pub = self.create_publisher(PointStamped, TOPIC_TARGET, qos())
        self.create_subscription(Image, TOPIC_IMAGE, self.on_image, image_qos())
        self.health = Health(self, self.ready, lambda: time.monotonic() - self.last_in)
        self.log.add(event="up")

    def ready(self):
        """Ready: a fresh result went out, and at least one reader is connected to the topic."""
        age, readers = time.monotonic() - self.last_out, self.pub.get_subscription_count()
        return age < 1.0 and readers > 0, f"last result {age:.2f} s ago, {readers} readers"

    def on_image(self, msg):
        self.last_in = time.monotonic()
        time.sleep(self.delay)
        image = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.width)
        rows, cols = np.nonzero(image > 127)
        out = PointStamped()
        out.header.stamp, out.header.frame_id = msg.header.stamp, f"{VERSION}/{POD}"
        out.point.x, out.point.y, out.point.z = float(cols.mean()), float(rows.mean()), 1.0
        self.pub.publish(out)
        self.count += 1
        self.last_out = time.monotonic()
        self.log.add(event="target", stamp=to_ns(msg.header.stamp), x=out.point.x)


run(Perception)
