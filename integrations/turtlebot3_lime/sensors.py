"""Pure functions for the three sensors of the robot: the 2D lidar, the camera and its depth image.

Nothing here needs a simulator. `sim.py` makes the raw data. Upstream makes the same data with
Isaac Sim in tutorials 08 and 09 (`isaac/common/sensors.py`).
"""

import math

import numpy as np

from .model import CAMERA_HEIGHT, CAMERA_HFOV, CAMERA_WIDTH, LIDAR_MAX, LIDAR_MIN, LIDAR_SAMPLES

NO_RETURN = -1.0  # what the simulated lidar of upstream writes for a beam that hit nothing


def beam_angles(samples=LIDAR_SAMPLES):
    """The angle of each beam in the lidar frame, counter-clockwise from the x axis, in rad."""
    return 2.0 * math.pi * np.arange(samples) / samples


def to_scan(distances, range_min=LIDAR_MIN, range_max=LIDAR_MAX):
    """Raw hit distances (-1 for no hit) -> ranges as upstream publishes them: out of range becomes -1."""
    ranges = np.asarray(distances, dtype=float).copy()
    ranges[(ranges < range_min) | (ranges > range_max)] = NO_RETURN
    return ranges


def scan_fix(ranges, range_min=LIDAR_MIN):
    """The rule of upstream `scan_fix.py:29`: each reading below `range_min` becomes +inf.

    ROS (REP 117) says that +inf means "no return". A mapper that drops only inf and NaN reads
    -1 as a distance. It then puts a point 1 m behind the sensor on each empty beam.
    """
    ranges = np.asarray(ranges, dtype=float)
    return np.where(ranges >= range_min, ranges, np.inf)


def scan_points(ranges, pose, lidar_offset=(0.0, 0.0), naive=False):
    """World points (N, 2) of a scan taken at pose (x, y, yaw).

    naive=False  uses only the finite readings that are zero or more.
    naive=True   uses each finite reading as a distance, the way a mapper does that knows only inf and NaN.
    """
    ranges = np.asarray(ranges, dtype=float)
    keep = np.isfinite(ranges) if naive else np.isfinite(ranges) & (ranges >= 0.0)
    angles = beam_angles(len(ranges))[keep] + pose[2]
    ox = pose[0] + lidar_offset[0] * math.cos(pose[2]) - lidar_offset[1] * math.sin(pose[2])
    oy = pose[1] + lidar_offset[0] * math.sin(pose[2]) + lidar_offset[1] * math.cos(pose[2])
    return np.stack([ox + ranges[keep] * np.cos(angles), oy + ranges[keep] * np.sin(angles)], axis=1)


def intrinsics(width=CAMERA_WIDTH, height=CAMERA_HEIGHT, hfov=CAMERA_HFOV):
    """The pinhole matrix K of the camera. Square pixels, the center in the middle of the image."""
    f = (width / 2.0) / math.tan(hfov / 2.0)
    return np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])


def unproject(depth, K, mask=None):
    """Depth image (meters along the view axis) -> points (N, 3) in the optical frame.

    The optical frame of ROS: z forward, x right, y down. Same formula as upstream `mission.py:163`.
    """
    v, u = np.nonzero(mask if mask is not None else np.isfinite(depth))
    z = depth[v, u]
    return np.stack([(u + 0.5 - K[0, 2]) * z / K[0, 0], (v + 0.5 - K[1, 2]) * z / K[1, 1], z], axis=1)


def project(points, K):
    """Points (N, 3) in the optical frame -> pixel coordinates (N, 2). The inverse of `unproject`."""
    points = np.asarray(points, dtype=float)
    return np.stack([K[0, 0] * points[:, 0] / points[:, 2] + K[0, 2] - 0.5,
                     K[1, 1] * points[:, 1] / points[:, 2] + K[1, 2] - 0.5], axis=1)


def to_world(points, rotation, position):
    """Points in a sensor frame -> world frame. `rotation` holds the frame axes as columns."""
    return np.asarray(points) @ np.asarray(rotation).T + np.asarray(position)
