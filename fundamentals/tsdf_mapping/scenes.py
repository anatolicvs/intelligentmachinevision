"""Scenes, camera poses and a depth-noise model for the mapping lab.

Two scenes:
- a ball above a floor: the true distance to the nearest surface has a formula, thus each step has an exact check;
- the SO-101 scene of the other labs: the arm, the floor and the green box.
"""

from __future__ import annotations

import mujoco
import numpy as np

from fundamentals.gpu_physics import so101

BALL_CENTER = np.array([0.0, 0.0, 0.15])
BALL_RADIUS = 0.08
BALL_SCENE = f"""
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.05"/>
    <geom name="ball" type="sphere" size="{BALL_RADIUS}" pos="{BALL_CENTER[0]} {BALL_CENTER[1]} {BALL_CENTER[2]}"/>
  </worldbody>
</mujoco>
"""


def ball_scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    model = mujoco.MjModel.from_xml_string(BALL_SCENE)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def ball_scene_distance(points: np.ndarray) -> np.ndarray:
    """The exact distance to the nearest surface in the ball scene: the floor plane or the ball."""
    points = np.asarray(points, dtype=float)
    to_floor = points[..., 2]
    to_ball = np.linalg.norm(points - BALL_CENTER, axis=-1) - BALL_RADIUS
    return np.minimum(to_floor, to_ball)


def ring_poses(center, radius: float, height: float, count: int, start_angle: float = 0.0):
    """Camera poses on a circle around `center`, all looking at it. Returns a list of (rotation, position)."""
    center = np.asarray(center, dtype=float)
    poses = []
    for angle in start_angle + np.arange(count) * 2.0 * np.pi / count:
        position = center + np.array([radius * np.cos(angle), radius * np.sin(angle), height])
        poses.append((so101.look_at_rotation(position, center), position))
    return poses


def add_depth_noise(depth: np.ndarray, sigma_at_1m: float, rng: np.random.Generator) -> np.ndarray:
    """A simple depth-camera noise model: the standard deviation grows with the square of the depth.

    Our model, not from a source: stereo and structured-light cameras behave about like this.
    `sigma_at_1m` is the standard deviation in meters at a depth of 1 m.
    """
    noisy = depth + rng.normal(0.0, 1.0, depth.shape) * sigma_at_1m * depth**2
    return np.where(depth > 0.0, np.maximum(noisy, 1e-3), 0.0)


def arm_body_ids(model: mujoco.MjModel) -> set[int]:
    """All bodies of the arm: the body `base` and each body below it."""
    base = model.body("base").id
    ids = set()
    for body in range(model.nbody):
        b = body
        while b != 0:
            if b == base:
                ids.add(body)
                break
            b = int(model.body_parentid[b])
    return ids


def capture(model: mujoco.MjModel, data: mujoco.MjData, poses, intrinsic, resolution: tuple[int, int],
            max_depth: float = 2.0, hide_bodies: set[int] | None = None, sigma_at_1m: float = 0.0,
            seed: int = 0) -> list[np.ndarray]:
    """One depth image for each camera pose.

    `hide_bodies`: pixels that see one of these bodies get the value 0 ("no depth").
    A mapping system must not put the robot itself into the obstacle map. With ray casting we
    know which geom each pixel sees, thus the robot mask is exact.
    """
    rng = np.random.default_rng(seed)
    images = []
    for rotation, position in poses:
        depth, geom = so101.ray_cast_depth(model, data, rotation, position, intrinsic, resolution, max_depth,
                                           return_geom=True)
        if hide_bodies:
            body_of_pixel = np.where(geom >= 0, model.geom_bodyid[np.maximum(geom, 0)], -1)
            depth = np.where(np.isin(body_of_pixel, list(hide_bodies)), 0.0, depth)
        if sigma_at_1m > 0.0:
            depth = add_depth_noise(depth, sigma_at_1m, rng)
        images.append(depth)
    return images
