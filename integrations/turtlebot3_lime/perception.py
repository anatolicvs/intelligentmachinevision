"""From camera pixels to a place on the floor: where an object is and how it lies.

Upstream finds the pixels of an object with a YOLO detector (tutorial 10) and turns them into
floor positions in `ros2_ws/src/lime_isaac_bringup/scripts/mission.py`. The detector does not run
here. The lesson takes the pixels of an object from the simulator. The geometry after that step
is the upstream geometry.
"""

import math

import numpy as np

from . import sensors

FLOOR_BAND = (0.006, 0.40)  # m: drop the floor and all that is higher than the things on it (mission.py:168)
CLUSTER_RADIUS = 0.25  # m: drop points far from the median point (mission.py:172)


def filter_points(points, band=FLOOR_BAND, radius=CLUSTER_RADIUS):
    """Keeps the world points in the height band and near their median."""
    points = points[(points[:, 2] > band[0]) & (points[:, 2] < band[1])]
    if len(points) == 0:
        return points
    return points[np.linalg.norm(points[:, :2] - np.median(points[:, :2], axis=0), axis=1) < radius]


def locate(sim, name, min_pixels=20):
    """Looks for the body `name` in one camera frame.

    Returns None when the camera does not see it. Else a dict with the world points (N, 3) of
    its visible surface, the floor position of the camera, and the number of pixels.
    """
    _rgb, depth, body = sim.camera()
    mask = (body == sim.model.body(name).id) & (depth > 0.05) & (depth < 3.0)  # depth limits: mission.py:160
    if mask.sum() < min_pixels:
        return None
    rotation, position = sim.camera_frame()
    points = filter_points(sensors.to_world(sensors.unproject(depth, sensors.intrinsics(), mask), rotation, position))
    if len(points) < min_pixels:
        return None
    return {"points": points, "camera": position[:2].copy(), "pixels": int(mask.sum())}


def long_object(points):
    """A lying long object: (center on the floor, direction of its long axis in rad).

    The long axis is the direction in which the points spread most. The center is the middle
    between the two ends, not the mean: the near end has more pixels. Rule of mission.py:310-322.
    """
    xy = np.asarray(points)[:, :2]
    mean = xy.mean(axis=0)
    values, vectors = np.linalg.eigh(np.cov((xy - mean).T))
    axis = vectors[:, np.argmax(values)]
    normal = np.array([-axis[1], axis[0]])
    along, across = (xy - mean) @ axis, (xy - mean) @ normal
    middle = (np.percentile(along, 2) + np.percentile(along, 98)) / 2.0
    at_middle = np.abs(along - middle) < 0.02  # the slice in the middle: a banana is curved
    center = mean + middle * axis + np.median(across[at_middle]) * normal
    return center, math.atan2(axis[1], axis[0])


def round_object(points, camera):
    """A round object seen from the side: (center on the floor, radius).

    The camera sees only the front. The radius is half of the visible width. The center is one
    radius behind the front surface, along the view line. Rule of mission.py:325-336.
    """
    xy, camera = np.asarray(points)[:, :2], np.asarray(camera)
    ray = np.median(xy, axis=0) - camera
    ray /= np.linalg.norm(ray)
    side = np.array([-ray[1], ray[0]])
    along, across = (xy - camera) @ ray, (xy - camera) @ side
    radius = (np.percentile(across, 98) - np.percentile(across, 2)) / 2.0
    front = np.percentile(along, 5)
    middle = (np.percentile(across, 98) + np.percentile(across, 2)) / 2.0
    return camera + (front + radius) * ray + middle * side, float(radius)
