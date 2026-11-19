"""Step 1 of the map: fuse depth images into a TSDF (truncated signed distance field).

Plain words. Cut the space into small cubes (voxels). Each voxel stores two numbers:
its distance to the nearest surface along the view ray, and how sure we are (a weight).
In front of a surface the distance is positive, behind it negative, and exactly zero on it.
Each new depth image updates the voxels that the camera sees. Many noisy images give one clean map.

The update rule is the rule of nvblox, line by line
(third_party/nvblox/nvblox/include/nvblox/integrators/internal/cuda/impl/projective_tsdf_integrator_impl.cuh:32-106).
nvblox runs it in CUDA for the voxels of 8 x 8 x 8 blocks in a hash table. Here it is NumPy on a dense grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Defaults of nvblox v0.0.10: third_party/nvblox/nvblox/include/nvblox/integrators/projective_integrator_params.h
TRUNCATION_VOXELS = 4.0  # line 38: projective_integrator_truncation_distance_vox
MAX_WEIGHT = 5.0  # line 51: projective_integrator_max_weight
MAX_INTEGRATION_DISTANCE = 7.0  # line 26: projective_integrator_max_integration_distance_m
WEIGHTING = "inverse_square"  # line 45: the default weighting mode
VOXELS_PER_BLOCK_SIDE = 8  # third_party/nvblox/nvblox/include/nvblox/map/blox.h:36


@dataclass
class VoxelGrid:
    """A box of voxels. `origin` is the corner of voxel (0, 0, 0) in world coordinates, in meters."""

    origin: np.ndarray
    voxel_size: float
    shape: tuple[int, int, int]
    distance: np.ndarray = field(default=None, repr=False)  # signed distance to the surface [m]
    weight: np.ndarray = field(default=None, repr=False)  # 0 means "never seen"

    def __post_init__(self) -> None:
        self.origin = np.asarray(self.origin, dtype=float)
        if self.distance is None:
            self.distance = np.zeros(self.shape, dtype=np.float32)
        if self.weight is None:
            self.weight = np.zeros(self.shape, dtype=np.float32)

    @classmethod
    def from_bounds(cls, lower, upper, voxel_size: float) -> "VoxelGrid":
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        shape = tuple(int(n) for n in np.ceil((upper - lower) / voxel_size))
        return cls(lower, voxel_size, shape)

    def centers(self) -> np.ndarray:
        """World coordinates of all voxel centers, shape (nx, ny, nz, 3)."""
        axes = [self.origin[k] + (np.arange(self.shape[k]) + 0.5) * self.voxel_size for k in range(3)]
        return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)

    @property
    def observed(self) -> np.ndarray:
        return self.weight > 0.0

    def to_index(self, points: np.ndarray) -> np.ndarray:
        """Continuous voxel coordinates of world points (0.0 is the center of voxel 0)."""
        return (np.asarray(points, dtype=float) - self.origin) / self.voxel_size - 0.5

    def block_count(self) -> int:
        """How many 8 x 8 x 8 blocks hold one observed voxel or more. nvblox allocates only such blocks."""
        n = VOXELS_PER_BLOCK_SIDE
        pad = [(0, (-s) % n) for s in self.shape]
        seen = np.pad(self.observed, pad)
        blocks = seen.reshape(seen.shape[0] // n, n, seen.shape[1] // n, n, seen.shape[2] // n, n)
        return int(blocks.any(axis=(1, 3, 5)).sum())


def measurement_weight(measured_depth: np.ndarray, voxel_depth: np.ndarray, truncation: float,
                       weighting: str = WEIGHTING) -> np.ndarray:
    """How much one observation counts.

    "constant": each observation counts 1.
    "inverse_square": 1 / depth^2. A depth camera is less exact far away, thus a far observation counts less.
    Source: nvblox/include/nvblox/integrators/internal/impl/weighting_function_impl.h (computeInverseSquare).
    """
    if weighting == "constant":
        return np.ones_like(voxel_depth)
    if weighting != "inverse_square":
        raise ValueError("weighting must be 'constant' or 'inverse_square'")
    weight = 1.0 / np.maximum(voxel_depth, 1e-2) ** 2
    weight = np.where(voxel_depth <= 1e-2, 1.0, weight)  # very near the camera: weight 1
    return np.where(voxel_depth - measured_depth >= truncation, 0.0, weight)  # far behind the surface: no vote


def project(points_world: np.ndarray, intrinsic, rotation: np.ndarray, position: np.ndarray):
    """World points to pixels. Returns (column u, row v, depth z). MuJoCo camera: x right, y up, view along -z."""
    fx, fy, cx, cy = intrinsic
    p_cam = (points_world - np.asarray(position)) @ np.asarray(rotation)  # world to camera frame
    z = -p_cam[:, 2]  # depth along the optical axis
    safe = np.where(z > 1e-9, z, np.inf)
    u = fx * p_cam[:, 0] / safe + cx
    v = cy - fy * p_cam[:, 1] / safe  # image rows go down, the camera y axis goes up
    return u, v, z


def integrate(grid: VoxelGrid, depth: np.ndarray, intrinsic, rotation: np.ndarray, position: np.ndarray,
              truncation_voxels: float = TRUNCATION_VOXELS, max_weight: float = MAX_WEIGHT,
              max_distance: float = MAX_INTEGRATION_DISTANCE, weighting: str = WEIGHTING) -> int:
    """Fuse one depth image into the grid. Returns the number of voxels that changed.

    For each voxel: project its center into the image, read the measured depth of that pixel,
    and compare with the depth of the voxel itself.
    """
    truncation = truncation_voxels * grid.voxel_size
    height, width = depth.shape
    u, v, voxel_depth = project(grid.centers().reshape(-1, 3), intrinsic, rotation, position)
    col, row = np.floor(u).astype(np.int64), np.floor(v).astype(np.int64)  # nearest pixel
    in_image = (voxel_depth > 1e-6) & (col >= 0) & (col < width) & (row >= 0) & (row < height)
    in_image &= voxel_depth <= max_distance

    measured = np.zeros_like(voxel_depth)
    measured[in_image] = depth[row[in_image], col[in_image]]

    # --- the nvblox update rule ---------------------------------------------------------------
    ok = in_image & (measured > 0.0)  # ignore pixels with no depth
    distance_to_surface = measured - voxel_depth  # positive: the voxel is in front of the surface
    ok &= distance_to_surface >= -truncation  # far behind the surface: we know nothing, leave it
    w_new = measurement_weight(measured, voxel_depth, truncation, weighting)
    ok &= w_new > 0.0

    d_old = grid.distance.reshape(-1)
    w_old = grid.weight.reshape(-1)
    fused = (distance_to_surface[ok] * w_new[ok] + d_old[ok] * w_old[ok]) / (w_new[ok] + w_old[ok])
    d_old[ok] = np.clip(fused, -truncation, truncation)  # the "T" of TSDF: truncate
    w_old[ok] = np.minimum(w_new[ok] + w_old[ok], max_weight)  # a cap keeps the map able to change
    return int(ok.sum())


def sample(grid: VoxelGrid, field_values: np.ndarray, points: np.ndarray, outside: float = np.nan) -> np.ndarray:
    """Read a voxel field at world points with trilinear interpolation."""
    from scipy import ndimage

    index = grid.to_index(np.atleast_2d(points)).T
    return ndimage.map_coordinates(field_values, index, order=1, mode="constant", cval=outside)
