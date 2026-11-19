"""Step 2 of the map: from the TSDF to an ESDF (Euclidean signed distance field), a slice and a cost map.

Plain words. The TSDF knows the distance to a surface only in a thin band around it
(four voxels by default). A planner needs the distance to the nearest obstacle everywhere:
"how far can I move before I touch something?" That field is the ESDF.

nvblox marks the voxels on a surface as "sites" and then finds, for each voxel, the nearest
site on the GPU. Here SciPy does the same search with an exact Euclidean distance transform.
Defaults: third_party/nvblox/nvblox/include/nvblox/integrators/esdf_integrator_params.h
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from fundamentals.tsdf_mapping.tsdf import VoxelGrid

ESDF_MAX_DISTANCE = 2.0  # line 47: esdf_integrator_max_distance_m
ESDF_MIN_WEIGHT = 1e-4  # line 50: esdf_integrator_min_weight
ESDF_MAX_SITE_DISTANCE_VOXELS = 1.0  # line 53: esdf_integrator_max_site_distance_vox


def surface_sites(grid: VoxelGrid, min_weight: float = ESDF_MIN_WEIGHT,
                  max_site_distance_voxels: float = ESDF_MAX_SITE_DISTANCE_VOXELS) -> np.ndarray:
    """Voxels that we have seen and that lie on a surface: |TSDF| is at most one voxel."""
    seen = grid.weight >= min_weight
    return seen & (np.abs(grid.distance) <= max_site_distance_voxels * grid.voxel_size)


def esdf(grid: VoxelGrid, max_distance: float = ESDF_MAX_DISTANCE, min_weight: float = ESDF_MIN_WEIGHT,
         max_site_distance_voxels: float = ESDF_MAX_SITE_DISTANCE_VOXELS) -> np.ndarray:
    """Distance from each voxel to the nearest surface voxel, in meters. Negative inside an object.

    A voxel that the camera never saw has no sign information. It gets the positive distance
    to the nearest known surface. Use `grid.observed` to tell "free" from "unknown".
    """
    sites = surface_sites(grid, min_weight, max_site_distance_voxels)
    if not sites.any():
        return np.full(grid.shape, max_distance, dtype=np.float32)
    distance = ndimage.distance_transform_edt(~sites, sampling=grid.voxel_size)
    inside = (grid.weight >= min_weight) & (grid.distance < 0.0)
    signed = np.where(inside, -distance, distance)
    return np.clip(signed, -max_distance, max_distance).astype(np.float32)


def horizontal_slice(grid: VoxelGrid, field_values: np.ndarray, height: float) -> np.ndarray:
    """The values of a field on the horizontal plane z = height. Shape (nx, ny)."""
    k = int(np.clip(np.round((height - grid.origin[2]) / grid.voxel_size - 0.5), 0, grid.shape[2] - 1))
    return field_values[:, :, k]


def obstacle_slice(grid: VoxelGrid, distance_field: np.ndarray, min_height: float, max_height: float) -> np.ndarray:
    """The smallest distance in a height range, for each (x, y) cell: a 2D distance map for a mobile robot.

    nvblox makes such a slice for the Nav2 cost map (parameters esdf_slice_min_height, esdf_slice_max_height).
    """
    k0 = int(np.clip(np.floor((min_height - grid.origin[2]) / grid.voxel_size), 0, grid.shape[2] - 1))
    k1 = int(np.clip(np.ceil((max_height - grid.origin[2]) / grid.voxel_size), k0 + 1, grid.shape[2]))
    return distance_field[:, :, k0:k1].min(axis=2)


def cost_map(distance_2d: np.ndarray, robot_radius: float, inflation_radius: float, scaling: float = 10.0) -> np.ndarray:
    """A cost from 0 to 254 for each cell, like the inflation layer of Nav2.

    254: the robot center cannot be here (distance at most the robot radius).
    Then the cost falls with exp(-scaling * (distance - robot_radius)) and is 0 beyond the inflation radius.
    """
    cost = 253.0 * np.exp(-scaling * (distance_2d - robot_radius))
    cost = np.where(distance_2d <= robot_radius, 254.0, cost)
    return np.where(distance_2d > inflation_radius, 0.0, cost).astype(np.uint8)
