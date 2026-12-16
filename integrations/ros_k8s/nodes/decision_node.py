# SPDX-License-Identifier: Apache-2.0
"""Decision node: turns the newest target into a speed command, and stops the robot when the target is old."""
import time

from geometry_msgs.msg import PointStamped, TwistStamped
from robot_common import TOPIC_CMD, TOPIC_TARGET, Health, Log, qos, run, setting, to_ns
from rclpy.node import Node


class Decision(Node):
    def __init__(self):
        super().__init__("decision")
        self.log, self.target, self.seen = Log("decision"), None, float("-inf")
        self.newest, self.moving = 0, None
        self.max_age = setting("MAX_AGE_S", 0.5)
        self.pub = self.create_publisher(TwistStamped, TOPIC_CMD, qos())
        self.create_subscription(PointStamped, TOPIC_TARGET, self.on_target, qos())
        self.health = Health(self, self.ready, lambda: time.monotonic() - self.seen)
        self.create_timer(1.0 / setting("CONTROL_HZ", 20.0), self.tick)
        self.log.add(event="up")

    def ready(self):
        age = time.monotonic() - self.seen
        return age < 1.0, f"last target {age:.2f} s ago"

    def on_target(self, msg):
        stamp = to_ns(msg.header.stamp)
        fresh = stamp > self.newest          # two perception pods can send the same frame: use the first answer
        if fresh:
            self.newest, self.target, self.seen = stamp, msg, time.monotonic()
        self.log.add(event="target", stamp=stamp, source=msg.header.frame_id, x=msg.point.x, fresh=fresh)

    def tick(self):
        """Steer to the block: 80 is the image center. No fresh target: zero speed."""
        moving = time.monotonic() - self.seen < self.max_age
        cmd = TwistStamped()
        if self.target is not None:
            cmd.header.stamp = self.target.header.stamp
        if moving:
            cmd.twist.linear.x = 0.5
            cmd.twist.angular.z = (80.0 - self.target.point.x) / 80.0
        self.pub.publish(cmd)
        if moving != self.moving:
            self.moving = moving
            self.log.add(event="moving" if moving else "stopped")


run(Decision)
