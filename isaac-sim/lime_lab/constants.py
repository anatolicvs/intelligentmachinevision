"""Geometry, limits and sensor values of the TurtleBot3 Lime, and the layout of lime_room.

Source: the submodule ``third_party/turtlebot3-lime-isaac-sim`` (URDF, SRDF, ``isaac/common/lime.py``,
``isaac/common/sensors.py``, ``isaac/common/scene.py`` and ``mission.py``).
A comment marks each value that the lab sets itself.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

# Repository paths
ISAAC_SIM_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ISAAC_SIM_DIR.parent
UPSTREAM_LIME_DIR = REPO_ROOT / "third_party" / "turtlebot3-lime-isaac-sim"
UPSTREAM_ISAAC_DIR = UPSTREAM_LIME_DIR / "isaac"
LIME_URDF = UPSTREAM_LIME_DIR / "assets" / "urdf" / "turtlebot3_lime.urdf"
LIME_TUNED_USD = UPSTREAM_LIME_DIR / "assets" / "usd" / "turtlebot3_lime_tuned.usda"
LIME_ROOM_USD = UPSTREAM_LIME_DIR / "assets" / "scenes" / "lime_room.usda"
FASTDDS_XML = UPSTREAM_LIME_DIR / "config" / "fastdds.xml"
RL_DIR = REPO_ROOT / "reinforcement_learning"

# Mobile base: differential drive with XM430-W210 wheel servos
WHEEL_JOINTS = ["wheel_left_joint", "wheel_right_joint"]
WHEEL_RADIUS = 0.06          # m
WHEEL_BASE = 0.29425         # m (wheels at y = +-0.147125 m)
MAX_WHEEL_SPEED = 8.063      # rad/s
MAX_LINEAR_SPEED = 0.35      # m/s, limit of this lab (MAX_WHEEL_SPEED gives 0.48 m/s)
MAX_ANGULAR_SPEED = 1.50     # rad/s, limit of this lab
ROBOT_RADIUS = 0.21          # m, collision circle of the twin, set by this lab (rear corners of FOOTPRINT: 0.26 m)
# Nav2 footprint (back, front, half width) in base_footprint [m]
FOOTPRINT = (-0.205, 0.075, 0.165)

# 6-DoF OpenManipulator SARA arm and gripper. The right finger mimics the left finger.
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
GRIPPER_JOINT = "gripper_left_joint"
GRIPPER_MIMIC_JOINT = "gripper_right_joint"
GRIPPER_OPEN = 0.019         # m
GRIPPER_CLOSED = -0.010      # m

# SRDF home pose. Upstream lowers joint3 from 1.87 to 1.80, because the URDF limit is 1.8567.
ARM_HOME = np.array([0.0, -1.10, 1.80, 0.0, 0.98, 0.0], dtype=np.float64)
ARM_CARRY = np.array([0.0, -0.30, 1.20, 0.0, 1.00, 0.0], dtype=np.float64)
ARM_REACH_DEMO = np.array([0.0, -0.60, 0.30, 0.0, 1.20, 0.0], dtype=np.float64)

# Joint limits of mission.py [rad]: the URDF limits, rounded towards zero
ARM_JOINT_LIMITS = np.array(
    [
        [-2.82, 2.82],
        [-1.69, 1.76],
        [-1.75, 1.85],
        [-1.57, 1.57],
        [-1.66, 1.78],
        [-2.82, 2.82],
    ],
    dtype=np.float64,
)

# Arm geometry of mission.py in base_footprint
SHOULDER_X = -0.024          # m
SHOULDER_Z = 0.2065          # m
L1 = 0.124                   # m (upper arm)
L2 = 0.1045                  # m (forearm)
L3 = 0.1625                  # m (wrist to end_effector_link)

# PhysX drive gains of 03_tune_robot.py [N*m/rad, N*m*s/rad, N*m]
ARM_STIFFNESS = 200.0
ARM_DAMPING = 10.0
ARM_MAX_TORQUE = 4.1         # XM430-W350 stall torque

# Sensors (isaac/common/sensors.py)
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_HFOV = 1.211          # rad (69.4 deg, RealSense D435)
CAMERA_FX = CAMERA_WIDTH / (2.0 * math.tan(CAMERA_HFOV / 2.0))
CAMERA_FY = CAMERA_FX
CAMERA_MOUNT_BASE = np.array([0.075, 0.0, 0.058], dtype=np.float64)  # m. The URDF has x = 0.059.

LIDAR_HZ = 5.0
LIDAR_SAMPLES = 360
LIDAR_MIN_RANGE = 0.12       # m
LIDAR_MAX_RANGE = 3.50       # m
LIDAR_HEIGHT = 0.16          # m above floor
LIDAR_NOISE_STD = 0.03       # m, the range accuracy that Lime Tutorial 09 gives for the sensor model

IMU_OFFSET_Z = 0.033         # m above base_link
GRAVITY = 9.81               # m/s^2

# lime_room (isaac/common/scene.py)
ROOM_X = (-2.0, 4.0)         # 6 m wide
ROOM_Y = (-2.5, 2.5)         # 5 m deep
WALL_HEIGHT = 0.60           # m
WALL_THICKNESS = 0.10        # m

# Static box obstacles: (name, cx, cy, sx, sy, sz)
OBSTACLES = [
    ("Pillar", 2.0, -1.2, 0.4, 0.4, 0.6),
    ("Crate", 2.6, 1.3, 0.7, 0.4, 0.4),
    ("Divider", 1.2, 1.9, 0.1, 1.2, 0.6),
]

# YCB objects on the floor: (name, x, y, yaw_deg, half_height, radius, coco_class).
# This lab sets the radii. The bowl is scaled by 1.5, as in Lime Tutorial 13.
SCENE_OBJECTS = [
    ("Mug", 0.70, 0.18, -60.0, 0.041, 0.055, "cup"),
    ("Banana", 0.80, -0.12, 20.0, 0.019, 0.095, "banana"),
    ("Bowl", 1.00, 0.40, 0.0, 0.042, 0.120, "bowl"),
    ("Bottle", 0.95, -0.38, 30.0, 0.096, 0.045, "bottle"),
]

# Landmarks (x, y) of the range-bearing sensor, set by this lab: three obstacle centres and four points near the
# corners. The room has no objects at these points: the sensor model reads the coordinates.
ROOM_LANDMARKS = np.array(
    [
        [2.0, -1.2],   # Pillar
        [2.6, 1.3],    # Crate
        [1.2, 1.9],    # Divider
        [-1.9, 2.4],   # north-west
        [-1.9, -2.4],  # south-west
        [3.9, 2.4],    # north-east
        [3.9, -2.4],   # south-east
    ],
    dtype=np.float64,
)

# Waypoints of the mapping tour (ROUTE in isaac/14_slam.py). The tour passes every obstacle on both sides.
SLAM_TOUR_ROUTE = [
    (0.3, -0.9),
    (1.3, -1.9),
    (3.2, -1.8),
    (3.3, 0.2),
    (3.4, 1.9),
    (1.8, 1.95),
    (1.7, 0.7),
    (-0.8, 1.2),
    (-0.9, -1.2),
    (0.0, -0.4),
]


def all_room_boxes(include_cone: bool = False) -> list[tuple[str, float, float, float, float, float]]:
    """Walls and obstacles as (name, cx, cy, sx, sy, sz) in metres. The boxes stand on the floor."""
    (x0, x1), (y0, y1), t, h = ROOM_X, ROOM_Y, WALL_THICKNESS, WALL_HEIGHT
    boxes = [
        ("Wall_North", (x0 + x1) / 2.0, y1 + t / 2.0, x1 - x0 + 2 * t, t, h),
        ("Wall_South", (x0 + x1) / 2.0, y0 - t / 2.0, x1 - x0 + 2 * t, t, h),
        ("Wall_East", x1 + t / 2.0, (y0 + y1) / 2.0, t, y1 - y0, h),
        ("Wall_West", x0 - t / 2.0, (y0 + y1) / 2.0, t, y1 - y0, h),
        *OBSTACLES,
    ]
    if include_cone:
        boxes.append(("TrafficCone", 1.2, -0.3, 0.34, 0.34, 0.46))
    return boxes
