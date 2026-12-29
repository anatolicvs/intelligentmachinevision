"""Differential drive: the map between a body velocity and two wheel speeds, and odometry.

The robot has two driven wheels on one axle. A forward speed v and a turn rate w of the body
fix the two wheel speeds, and the two wheel speeds fix v and w. Upstream uses this map in
tutorials 04 to 07 (`DifferentialController`, `isaac/04_hello_robot.py:61`).
"""

import math

from .urdf import load_facts

_FACTS = load_facts()
# The wheel radius is the radius of the wheel collider of the URDF. The wheel base is the distance
# between the two wheel joints. Upstream names the same numbers in isaac/common/lime.py:9-11.
WHEEL_RADIUS = _FACTS["links"]["wheel_left_link"]["collision"][0]["radius"]  # m
WHEEL_BASE = _FACTS["joints"]["wheel_left_joint"]["xyz"][1] - _FACTS["joints"]["wheel_right_joint"]["xyz"][1]  # m
MAX_WHEEL_SPEED = _FACTS["joints"]["wheel_left_joint"]["limit"]["velocity"]  # rad/s
MAX_SPEED = MAX_WHEEL_SPEED * WHEEL_RADIUS  # m/s, both wheels at the limit
MAX_TURN_RATE = 2.0 * MAX_SPEED / WHEEL_BASE  # rad/s, the wheels at the limit in opposite directions


def wheel_speeds(v, w, radius=WHEEL_RADIUS, base=WHEEL_BASE):
    """Body velocity (v in m/s, w in rad/s, left turn positive) -> (left, right) wheel speed in rad/s."""
    return (v - w * base / 2.0) / radius, (v + w * base / 2.0) / radius


def body_velocity(left, right, radius=WHEEL_RADIUS, base=WHEEL_BASE):
    """(left, right) wheel speed in rad/s -> (v, w). The inverse of `wheel_speeds`."""
    return radius * (left + right) / 2.0, radius * (right - left) / base


def limit_wheel_speeds(left, right, limit=MAX_WHEEL_SPEED):
    """Scales both speeds by one factor when one of them is over the limit. The path curvature stays."""
    largest = max(abs(left), abs(right))
    if largest <= limit:
        return left, right
    return left * limit / largest, right * limit / largest


def integrate(pose, d_left, d_right, radius=WHEEL_RADIUS, base=WHEEL_BASE):
    """New pose (x, y, yaw) after the wheels turned by d_left and d_right radians.

    The step is exact for constant wheel speeds: the robot moves on a circle arc.
    """
    x, y, yaw = pose
    ds = radius * (d_left + d_right) / 2.0  # length of the arc
    dyaw = radius * (d_right - d_left) / base
    if abs(dyaw) < 1e-12:
        return x + ds * math.cos(yaw), y + ds * math.sin(yaw), yaw
    r = ds / dyaw  # radius of the arc
    return (x + r * (math.sin(yaw + dyaw) - math.sin(yaw)),
            y - r * (math.cos(yaw + dyaw) - math.cos(yaw)),
            yaw + dyaw)


class Odometry:
    """Dead reckoning from the two wheel angles. It knows nothing about slip."""

    def __init__(self, pose=(0.0, 0.0, 0.0), radius=WHEEL_RADIUS, base=WHEEL_BASE):
        self.pose, self.radius, self.base, self.last = tuple(pose), radius, base, None

    def update(self, left_angle, right_angle):
        if self.last is not None:
            self.pose = integrate(self.pose, left_angle - self.last[0], right_angle - self.last[1],
                                  self.radius, self.base)
        self.last = (left_angle, right_angle)
        return self.pose


def wrap(angle):
    """The same angle in -pi to pi."""
    return (angle + math.pi) % (2.0 * math.pi) - math.pi
