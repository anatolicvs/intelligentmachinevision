"""Step 4 of the map: use it. How far is the arm from the nearest obstacle?

Plain words. Replace each link of the arm by a few balls. Read the ESDF at the center of
each ball. Distance minus ball radius is the free space around that ball. The smallest value
over all balls is the clearance of the arm. Below zero means "collision".
A motion planner such as cuMotion asks this question thousands of times for each plan.
"""

from __future__ import annotations

import mujoco
import numpy as np

from fundamentals.tsdf_mapping.tsdf import VoxelGrid, sample

COLLISION_GROUP = 3  # the primitive collision geoms of the SO-101 model are in geom group 3
# The links that move through the workspace. The base and the shoulder stay 24 mm above the floor all the time.
MOVING_LINKS = ("upper_arm", "lower_arm", "wrist", "gripper", "camera_mount", "moving_jaw_so101_v1")


def link_geoms(model: mujoco.MjModel, links: tuple[str, ...] = MOVING_LINKS) -> list[int]:
    """The collision geoms of the named links."""
    bodies = {model.body(name).id for name in links}
    return [g for g in range(model.ngeom)
            if int(model.geom_bodyid[g]) in bodies and int(model.geom_group[g]) == COLLISION_GROUP]


def box_spheres(half_sizes: np.ndarray) -> tuple[np.ndarray, float]:
    """Balls inside a box. Radius: the smallest half size. Centers: a grid along the two longer sides.

    The center spacing is at most one radius. Between two balls the box face then stays covered to
    within 0.13 radius (r - sqrt(r^2 - (r/2)^2)). Touching balls (spacing 2 r) leave a gap of 1 radius.
    """
    half_sizes = np.asarray(half_sizes, dtype=float)
    radius = float(half_sizes.min())
    axes = []
    for h in half_sizes:
        reach = h - radius
        count = int(np.ceil(2.0 * reach / radius - 1e-9)) + 1 if reach > 1e-9 else 1
        axes.append(np.linspace(-reach, reach, count) if count > 1 else np.zeros(1))
    centers = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    return centers, radius


def arm_spheres(model: mujoco.MjModel, links: tuple[str, ...] = MOVING_LINKS) -> list[dict]:
    """A ball model of the arm links from their box, sphere and capsule collision geoms."""
    spheres = []
    for geom in link_geoms(model, links):
        kind, size = int(model.geom_type[geom]), model.geom_size[geom]
        if kind == mujoco.mjtGeom.mjGEOM_BOX:
            centers, radius = box_spheres(size)
        elif kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            centers, radius = np.zeros((1, 3)), float(size[0])
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            count = int(np.ceil(size[1] / size[0])) + 1
            centers = np.stack([np.zeros(count), np.zeros(count), np.linspace(-size[1], size[1], count)], axis=1)
            radius = float(size[0])
        else:
            continue
        spheres.append({"geom": geom, "centers": centers, "radius": radius})
    return spheres


def sphere_positions(data: mujoco.MjData, spheres: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """World centers (n, 3) and radii (n,) of all balls for the present state in `data`."""
    centers, radii = [], []
    for item in spheres:
        rotation = data.geom_xmat[item["geom"]].reshape(3, 3)
        centers.append(item["centers"] @ rotation.T + data.geom_xpos[item["geom"]])
        radii.append(np.full(len(item["centers"]), item["radius"]))
    return np.concatenate(centers), np.concatenate(radii)


def clearance(grid: VoxelGrid, distance_field: np.ndarray, centers: np.ndarray, radii: np.ndarray) -> float:
    """The smallest (distance to the nearest obstacle - ball radius) over all balls. Meters."""
    distances = sample(grid, distance_field, centers, outside=np.inf)
    return float(np.min(distances - radii))


def true_clearance(model: mujoco.MjModel, data: mujoco.MjData, obstacle_geoms: list[int],
                   links: tuple[str, ...] = MOVING_LINKS, floor_height: float = 0.0) -> float:
    """The exact distance between the collision geoms of the arm links and the obstacles, from MuJoCo geometry.

    `mujoco.mj_geomDistance` gives the distance between two convex geoms (negative: they overlap).
    The floor is a plane: its distance is the lowest point of each arm geom above `floor_height`.
    """
    best = np.inf
    for geom in link_geoms(model, links):
        for obstacle in obstacle_geoms:
            if int(model.geom_type[obstacle]) == mujoco.mjtGeom.mjGEOM_PLANE:
                best = min(best, lowest_point(model, data, geom) - floor_height)
            else:
                best = min(best, mujoco.mj_geomDistance(model, data, geom, obstacle, 1.0, None))
    return float(best)


def lowest_point(model: mujoco.MjModel, data: mujoco.MjData, geom: int) -> float:
    """The z coordinate of the lowest point of a box, sphere or capsule geom."""
    kind, size = int(model.geom_type[geom]), model.geom_size[geom]
    position, rotation = data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3)
    if kind == mujoco.mjtGeom.mjGEOM_BOX:
        return float(position[2] - np.abs(rotation[2]) @ size)
    if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
        return float(position[2] - size[0])
    if kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return float(position[2] - abs(rotation[2, 2]) * size[1] - size[0])
    return float(position[2] - model.geom_rbound[geom])
