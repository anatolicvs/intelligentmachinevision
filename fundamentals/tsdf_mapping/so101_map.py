"""The mapping chain on the SO-101 table: depth views, a map without the robot, and the clearance of a motion.

Plain words. A depth camera moves around the table and takes pictures. The robot is in each
picture, but the map must hold only the obstacles: the pixels that show the arm are removed.
Then we move the arm in a "dry run" and read from the map how much free space it has.
We compare this with the exact answer from the geometry of the simulator.
"""

from __future__ import annotations

import mujoco
import numpy as np

from fundamentals.gpu_physics import so101
from fundamentals.tsdf_mapping import collision, esdf, scenes, tsdf

BOX_POSITION = np.array([0.25, 0.0, 0.03])  # we put the green box where the arm can reach it
WORKSPACE = (np.array([-0.10, -0.40, -0.05]), np.array([0.60, 0.40, 0.45]))  # the mapped volume [m]
RING_CENTER = np.array([0.25, 0.0, 0.05])
START_POSE = np.zeros(6)
END_POSE = np.array([0.0, 1.0, 0.3, 0.9, 0.0, 0.0])  # the gripper goes down, into the box and the floor
RESOLUTION = (160, 120)
FIELD_OF_VIEW = 60.0  # degrees, vertical


def scene() -> tuple[mujoco.MjModel, mujoco.MjData]:
    """The SO-101 scene with the arm at the start pose and the box at BOX_POSITION."""
    model = so101.load(overview_camera=False)
    data = mujoco.MjData(model)
    data.qpos[:] = model.qpos0
    data.qpos[6:9] = BOX_POSITION
    mujoco.mj_forward(model, data)
    return model, data


def build_map(voxel_size: float = 0.01, views: int = 12, hide_arm: bool = True, sigma_at_1m: float = 0.0,
              seed: int = 0) -> dict:
    """Fuse `views` depth images from a ring of cameras into a TSDF of the table."""
    model, data = scene()
    intrinsic = so101.pinhole(FIELD_OF_VIEW, RESOLUTION)
    poses = scenes.ring_poses(RING_CENTER, radius=0.65, height=0.45, count=views)
    hidden = scenes.arm_body_ids(model) if hide_arm else None
    images = scenes.capture(model, data, poses, intrinsic, RESOLUTION, max_depth=3.0, hide_bodies=hidden,
                            sigma_at_1m=sigma_at_1m, seed=seed)
    grid = tsdf.VoxelGrid.from_bounds(*WORKSPACE, voxel_size)
    for (rotation, position), depth in zip(poses, images):
        tsdf.integrate(grid, depth, intrinsic, rotation, position)
    return {"grid": grid, "model": model, "data": data, "poses": poses, "images": images, "intrinsic": intrinsic}


def approach_path(steps: int = 41) -> np.ndarray:
    """Joint angles of a straight motion in joint space from START_POSE to END_POSE."""
    return START_POSE + np.linspace(0.0, 1.0, steps)[:, None] * (END_POSE - START_POSE)


def clearance_along_path(grid: tsdf.VoxelGrid, distance_field: np.ndarray, model: mujoco.MjModel,
                         path: np.ndarray) -> dict:
    """For each pose of the path: the clearance from the map and the exact clearance from the geometry."""
    data = mujoco.MjData(model)
    spheres = collision.arm_spheres(model)
    obstacles = [model.geom("floor").id, model.geom("box").id]
    from_map, exact = [], []
    for q in path:
        data.qpos[:] = model.qpos0
        data.qpos[6:9] = BOX_POSITION
        data.qpos[:6] = q
        mujoco.mj_forward(model, data)
        centers, radii = collision.sphere_positions(data, spheres)
        from_map.append(collision.clearance(grid, distance_field, centers, radii))
        exact.append(collision.true_clearance(model, data, obstacles))
    from_map, exact = np.array(from_map), np.array(exact)

    def first_contact(values: np.ndarray) -> int:
        below = np.nonzero(values < 0.0)[0]
        return int(below[0]) if len(below) else -1

    return {"from_map": from_map, "exact": exact, "first_contact_map": first_contact(from_map),
            "first_contact_exact": first_contact(exact), "balls": int(len(radii))}


def main() -> None:
    result = build_map(0.01, 12)
    grid = result["grid"]
    field = esdf.esdf(grid)
    print(f"map: {grid.shape} voxels of {grid.voxel_size * 1000:.0f} mm, {grid.observed.mean() * 100:.0f} % seen")
    check = clearance_along_path(grid, field, result["model"], approach_path())
    near = (check["exact"] > -0.02) & (check["exact"] < 0.10)
    print(f"arm model: {check['balls']} balls")
    print(f"first contact on the path: pose {check['first_contact_map']} from the map, pose {check['first_contact_exact']} exact")
    print(f"clearance error near contact: mean {np.abs(check['from_map'] - check['exact'])[near].mean() * 1000:.1f} mm, "
          f"max {np.abs(check['from_map'] - check['exact'])[near].max() * 1000:.1f} mm")


if __name__ == "__main__":
    main()
