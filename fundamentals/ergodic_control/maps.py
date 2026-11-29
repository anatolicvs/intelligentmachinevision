"""Grids, target densities and the Lime room map for the ergodic-control lesson.

Plain words. A target density says where the robot must spend its time. On a grid it is one number for
each cell, and the numbers times the cell area add up to 1 (paper section 4.2.1, page 41).

The obstacle map is the occupancy grid of the TurtleBot3 Lime room (isaac-sim/lime_lab/mapping.py
`build_ground_truth_grid`). The distance to the nearest obstacle is a Euclidean distance transform, the same
operation as fundamentals/tsdf_mapping/esdf.py `esdf`. The cost map is fundamentals/tsdf_mapping/esdf.py
`cost_map`: a cell with cost 254 is closed for the robot center.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage

from fundamentals.tsdf_mapping.esdf import cost_map

REPO_ROOT = Path(__file__).resolve().parents[2]


def lime_modules():
    """Imports isaac-sim/lime_lab (NumPy and SciPy only). Returns (constants, kinematics, mapping)."""
    lime_dir = str(REPO_ROOT / "isaac-sim")
    if lime_dir not in sys.path:
        sys.path.insert(0, lime_dir)
    from lime_lab import constants, kinematics, mapping  # noqa: PLC0415

    return constants, kinematics, mapping


@dataclass
class Grid2D:
    """A grid of square cells. Arrays have shape (rows, cols) = (y, x), like the Lime occupancy grid."""

    origin: tuple          # (x, y) of the lower left corner in meters
    resolution: float      # cell side in meters
    shape: tuple           # (rows, cols)

    @property
    def lower(self) -> np.ndarray:
        return np.array(self.origin, dtype=float)

    @property
    def upper(self) -> np.ndarray:
        return self.lower + self.resolution * np.array([self.shape[1], self.shape[0]], dtype=float)

    @property
    def cell_area(self) -> float:
        return self.resolution**2

    def centers(self) -> np.ndarray:
        """Cell centers, shape (rows, cols, 2) with (x, y) in the last axis."""
        rows, cols = np.indices(self.shape)
        return np.stack([self.origin[0] + (cols + 0.5) * self.resolution,
                         self.origin[1] + (rows + 0.5) * self.resolution], axis=-1)

    def cell(self, xy) -> tuple:
        """(row, col) of the cell that holds the point. The result is clipped to the grid."""
        col = int(np.clip(np.floor((xy[0] - self.origin[0]) / self.resolution), 0, self.shape[1] - 1))
        row = int(np.clip(np.floor((xy[1] - self.origin[1]) / self.resolution), 0, self.shape[0] - 1))
        return row, col

    def cells(self, xy) -> tuple:
        """Vector form of `cell` for points of shape (N, 2). Returns (rows, cols)."""
        xy = np.asarray(xy, dtype=float)
        cols = np.clip(np.floor((xy[:, 0] - self.origin[0]) / self.resolution).astype(int), 0, self.shape[1] - 1)
        rows = np.clip(np.floor((xy[:, 1] - self.origin[1]) / self.resolution).astype(int), 0, self.shape[0] - 1)
        return rows, cols

    def bilinear(self, field: np.ndarray, xy) -> float:
        """The value of a cell-centered field at a point, by bilinear interpolation."""
        fx = (xy[0] - self.origin[0]) / self.resolution - 0.5
        fy = (xy[1] - self.origin[1]) / self.resolution - 0.5
        return float(ndimage.map_coordinates(field, [[fy], [fx]], order=1, mode="nearest")[0])


@dataclass
class Workspace:
    """A grid, the cells the robot center may use, and the cells that hold an obstacle."""

    grid: Grid2D
    free: np.ndarray        # True: the robot center may be here
    occupied: np.ndarray    # True: an obstacle or a wall
    distance: np.ndarray    # meters to the nearest occupied cell
    name: str = "workspace"

    def is_free(self, xy) -> bool:
        lower, upper = self.grid.lower, self.grid.upper
        if not (lower[0] <= xy[0] < upper[0] and lower[1] <= xy[1] < upper[1]):
            return False
        return bool(self.free[self.grid.cell(xy)])

    def free_bounds(self):
        """(lower, upper) corners of the box around the free cells: the rectangle of the Fourier basis."""
        rows = np.nonzero(self.free.any(axis=1))[0]
        cols = np.nonzero(self.free.any(axis=0))[0]
        res, origin = self.grid.resolution, self.grid.lower
        lower = origin + res * np.array([cols[0], rows[0]], dtype=float)
        upper = origin + res * np.array([cols[-1] + 1, rows[-1] + 1], dtype=float)
        return lower, upper

    def segment_free(self, a, b) -> bool:
        """True if each cell on the straight segment from a to b is free for the robot center."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        n = max(2, int(np.ceil(np.linalg.norm(b - a) / (0.5 * self.grid.resolution))) + 1)
        points = a + np.linspace(0.0, 1.0, n)[:, None] * (b - a)
        lower, upper = self.grid.lower, self.grid.upper
        if np.any(points < lower) or np.any(points >= upper):
            return False
        rows, cols = self.grid.cells(points)
        return bool(self.free[rows, cols].all())

    def normalize(self, density: np.ndarray, mask: np.ndarray | None = None) -> np.ndarray:
        """Sets the density to zero outside the mask and scales it to integrate to 1."""
        mask = self.free if mask is None else mask
        out = np.where(mask, np.maximum(density, 0.0), 0.0)
        return out / (out.sum() * self.grid.cell_area)


def empty_room(lower=(-2.0, -2.5), upper=(4.0, 2.5), resolution: float = 0.05) -> Workspace:
    """A rectangle with no obstacle. The default size is the floor of the Lime room: 6 m x 5 m."""
    cols = int(round((upper[0] - lower[0]) / resolution))
    rows = int(round((upper[1] - lower[1]) / resolution))
    grid = Grid2D((float(lower[0]), float(lower[1])), float(resolution), (rows, cols))
    free = np.ones((rows, cols), dtype=bool)
    # Distance to the wall of the rectangle.
    centers = grid.centers()
    distance = np.minimum.reduce([centers[..., 0] - lower[0], upper[0] - centers[..., 0],
                                  centers[..., 1] - lower[1], upper[1] - centers[..., 1]])
    return Workspace(grid, free, ~free, distance, name="empty_room")


def lime_room(robot_radius: float | None = None, include_cone: bool = False) -> Workspace:
    """The Lime room with its walls, pillar, crate and divider. Cells of 0.05 m.

    A cell is free for the robot center if the Nav2-style cost of `esdf.cost_map` is below 254,
    which means: the distance to the nearest obstacle is larger than the robot radius (Lime: 0.21 m).
    """
    constants, _, mapping = lime_modules()
    radius = constants.ROBOT_RADIUS if robot_radius is None else robot_radius
    occupied, free_floor, ox, oy, res = mapping.build_ground_truth_grid(include_cone=include_cone)
    occupied = occupied | ~free_floor                      # outside the room counts as a wall
    distance = ndimage.distance_transform_edt(~occupied, sampling=res)
    cost = cost_map(distance, robot_radius=radius, inflation_radius=radius + 0.3)
    free = free_floor & (cost < 254)
    grid = Grid2D((float(ox), float(oy)), float(res), occupied.shape)
    return Workspace(grid, free, occupied, distance, name="lime_room")


# --- target densities ---------------------------------------------------------------------------------

@dataclass
class GaussianMixture:
    """A mixture of 2D Gaussians: the standard target of the paper figures and of the notebooks."""

    means: np.ndarray       # (M, 2)
    covariances: np.ndarray  # (M, 2, 2)
    weights: np.ndarray     # (M,)

    def pdf(self, points) -> np.ndarray:
        points = np.asarray(points, dtype=float)
        total = np.zeros(points.shape[:-1])
        for mean, cov, weight in zip(self.means, self.covariances, self.weights):
            diff = points - mean
            inv = np.linalg.inv(cov)
            exponent = -0.5 * np.einsum("...i,ij,...j->...", diff, inv, diff)
            total += weight * np.exp(exponent) / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))
        return total


def random_mixture(rng: np.random.Generator, lower, upper, components: int = 3,
                   sigma_range=(0.06, 0.14), margin: float = 0.15) -> GaussianMixture:
    """A random mixture inside the rectangle. Sigmas and the margin are fractions of the shorter side."""
    lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    side = float(np.min(upper - lower))
    means = rng.uniform(lower + margin * side, upper - margin * side, size=(components, 2))
    covariances = []
    for _ in range(components):
        s1, s2 = rng.uniform(*sigma_range, size=2) * side
        angle = rng.uniform(0.0, np.pi)
        rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
        covariances.append(rot @ np.diag([s1**2, s2**2]) @ rot.T)
    weights = rng.dirichlet(np.full(components, 4.0))
    return GaussianMixture(means, np.array(covariances), weights)


def density_on_grid(workspace: Workspace, pdf, uniform_share: float = 0.0, mask: np.ndarray | None = None):
    """Evaluates `pdf` on the cell centers and normalizes it on the mask (default: the free cells).

    uniform_share mixes in a flat density, so that each cell keeps some probability.
    """
    mask = workspace.free if mask is None else mask
    density = workspace.normalize(pdf(workspace.grid.centers()), mask)
    if uniform_share > 0.0:
        flat = workspace.normalize(np.ones(workspace.grid.shape), mask)
        density = (1.0 - uniform_share) * density + uniform_share * flat
    return density


def disc_kernel(radius: float, resolution: float) -> np.ndarray:
    """A 0/1 disc of the given radius on the grid: the footprint of the sensor."""
    half = int(np.ceil(radius / resolution))
    yy, xx = np.mgrid[-half:half + 1, -half:half + 1]
    return (np.hypot(xx, yy) * resolution <= radius).astype(float)


def detection_density(workspace: Workspace, belief: np.ndarray, sensor_radius: float) -> np.ndarray:
    """Where the robot center must spend time to see the belief mass (ours).

    Value at a cell: the belief mass inside the sensor disc around the cell. Then the density is cut to the
    cells that the robot center may use, and normalized.
    """
    kernel = disc_kernel(sensor_radius, workspace.grid.resolution)
    seen = ndimage.convolve(belief, kernel, mode="constant", cval=0.0)
    return workspace.normalize(seen, workspace.free)
