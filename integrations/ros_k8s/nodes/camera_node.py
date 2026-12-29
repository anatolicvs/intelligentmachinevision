# SPDX-License-Identifier: Apache-2.0
"""Camera node: publishes a synthetic gray image with one bright block that moves from left to right."""
import time

import numpy as np
from robot_common import TOPIC_IMAGE, Health, Log, image_qos, run, setting, to_ns
from rclpy.node import Node
from sensor_msgs.msg import Image

WIDTH, HEIGHT, BLOCK = 160, 120, 16


class Camera(Node):
    def __init__(self):
        super().__init__("camera")
        self.log, self.count, self.last = Log("camera"), 0, 0.0
        self.pub = self.create_publisher(Image, TOPIC_IMAGE, image_qos())
        self.health = Health(self, self.ready, lambda: 0.0)
        self.create_timer(1.0 / setting("CAMERA_HZ", 20.0), self.tick)

    def ready(self):
        return time.monotonic() - self.last < 1.0, f"{self.count} frames, {self.pub.get_subscription_count()} readers"

    def tick(self):
        image = np.zeros((HEIGHT, WIDTH), np.uint8)
        x = (3 * self.count) % (WIDTH - BLOCK)
        image[52:52 + BLOCK, x:x + BLOCK] = 255
        msg = Image(width=WIDTH, height=HEIGHT, step=WIDTH, encoding="mono8", data=image.tobytes())
        msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), "camera"
        self.pub.publish(msg)
        self.count += 1
        self.last = time.monotonic()
        self.log.add(event="frame", stamp=to_ns(msg.header.stamp), x=x + (BLOCK - 1) / 2)


run(Camera)
