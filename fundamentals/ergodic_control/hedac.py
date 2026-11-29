"""Heat equation driven area coverage (HEDAC) on a grid with obstacles. Paper section 4.4.4, pages 70-73.

Plain words. Paint the cells that still need visits with "heat": much heat where the target is high and the
robot has been little. Let the heat spread through the free space; it cannot pass a wall. The robot walks
uphill in the heat. Because the heat flows around obstacles, the uphill direction leads around them too.

    coverage error   e = (K_sigma * q) - c_sigma                     equations (4.83) to (4.85)
    source           mu = max(e, 0)^2   or   mu = q exp(-c)           equations (4.88), (4.89)
    potential        k Laplace(psi) - psi + mu = 0                    equation (4.87)
    walls            the normal derivative of psi is zero             equation (4.90), page 74 for obstacles
    grid form        5-point Laplacian, one sparse LU factorization   equations (4.91) to (4.95)

Sign. Equation (4.86) prints s' = -grad psi. With (4.87) as printed, psi is positive and largest where
coverage is missing, so the robot must move along +grad psi. The notebook code does the same (cell 7).
`tests/test_ergodic_control.py::test_hedac_moves_up_the_potential` checks this.

Ours: the constant speed along the gradient (the notebook does this too), the heading law for the
differential-drive robot, and the use of the Lime occupancy grid as the obstacle map.

Idea shown in: third_party/ergodic-control-sandbox/notebooks/hedac_ergodic_control.ipynb, cells 3, 6 and 7.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import splu

from fundamentals.ergodic_control.maps import Workspace


def neumann_laplacian(free: np.ndarray, resolution: float) -> sparse.csr_matrix:
    """The 5-point Laplacian (4.91) on the free cells. A missing neighbor (wall, obstacle) adds no flux (4.93)."""
    index = -np.ones(free.shape, dtype=int)
    index[free] = np.arange(int(free.sum()))
    rows, cols, values = [], [], []
    for axis, shift in ((0, 1), (0, -1), (1, 1), (1, -1)):
        neighbor = np.roll(index, -shift, axis=axis)
        valid = free & (neighbor >= 0)
        edge = [slice(None)] * 2                      # np.roll wraps around: cut the wrapped row or column
        edge[axis] = -1 if shift == 1 else 0
        valid[tuple(edge)] = False
        here, there = index[valid], neighbor[valid]
        rows += [here, here]
        cols += [there, here]
        values += [np.ones(len(here)), -np.ones(len(here))]
    n = int(free.sum())
    matrix = sparse.coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n))
    return matrix.tocsr() / resolution**2


class Hedac:
    """The HEDAC potential field for one target density on a workspace."""

    def __init__(self, workspace: Workspace, target: np.ndarray, diffusion: float = 0.05,
                 agent_sigma: float = 0.15, source: str = "relu2", exp_gain: float = 1.0):
        self.ws, self.grid, self.free = workspace, workspace.grid, workspace.free
        self.diffusion = diffusion          # k of (4.87) in m^2: large k means a far-sighted robot
        self.agent_sigma = agent_sigma      # sigma of the kernel (4.82) in meters
        self.source, self.exp_gain = source, exp_gain
        laplacian = neumann_laplacian(self.free, self.grid.resolution)
        system = sparse.identity(laplacian.shape[0], format="csc") - diffusion * laplacian.tocsc()
        self.lu = splu(system.tocsc())      # factorize once (4.94), solve at each step (4.95)
        self.target = workspace.normalize(target, self.free)
        self.target_smooth = workspace.normalize(self._smooth(self.target), self.free)      # (4.84)
        self.coverage_time = np.zeros(self.grid.shape)       # integral of the kernel over time, (4.85)
        self.time = 0.0
        self.psi = np.zeros(self.grid.shape)
        self.gradient = np.zeros(self.grid.shape + (2,))
        self._centers = self.grid.centers()

    def _smooth(self, field: np.ndarray) -> np.ndarray:
        """Gaussian smoothing that ignores the cells that are not free."""
        sigma = self.agent_sigma / self.grid.resolution
        mass = ndimage.gaussian_filter(np.where(self.free, field, 0.0), sigma, mode="constant")
        norm = ndimage.gaussian_filter(self.free.astype(float), sigma, mode="constant")
        return np.where(self.free, mass / np.maximum(norm, 1e-9), 0.0)

    def deposit(self, position, dt: float) -> None:
        """Adds the kernel K_sigma around the robot for a time dt: one term of the integral (4.85)."""
        res, sigma = self.grid.resolution, self.agent_sigma
        half = int(np.ceil(3.0 * sigma / res))
        row, col = self.grid.cell(position)
        r0, r1 = max(0, row - half), min(self.grid.shape[0], row + half + 1)
        c0, c1 = max(0, col - half), min(self.grid.shape[1], col + half + 1)
        offset = self._centers[r0:r1, c0:c1] - np.asarray(position, dtype=float)
        patch = np.exp(-0.5 * np.sum(offset**2, axis=-1) / sigma**2) * self.free[r0:r1, c0:c1]
        total = patch.sum() * self.grid.cell_area
        if total > 0.0:
            self.coverage_time[r0:r1, c0:c1] += patch / total * dt
        self.time += dt

    def coverage(self) -> np.ndarray:
        """c_sigma(x, t): the smoothed time average of the robot positions, as a density."""
        total = self.coverage_time.sum() * self.grid.cell_area
        return self.coverage_time / total if total > 0.0 else self.coverage_time

    def source_term(self) -> np.ndarray:
        if self.source == "relu2":
            error = self.target_smooth - self.coverage()                   # (4.83)
            return np.maximum(error, 0.0) ** 2                             # (4.88)
        if self.source == "exp":
            return self.target_smooth * np.exp(-self.exp_gain * self.coverage_time)     # (4.89)
        raise ValueError(f"unknown source: {self.source}")

    def solve(self) -> np.ndarray:
        """Solves (4.92) for psi and stores its gradient. Returns psi on the grid."""
        mu = self.source_term()
        scale = mu[self.free].max()
        if scale > 0.0:
            mu = mu / scale                 # the scale of mu does not change the direction of the gradient
        self.psi = np.zeros(self.grid.shape)
        self.psi[self.free] = self.lu.solve(mu[self.free])
        self.gradient = self._gradient(self.psi)
        return self.psi

    def _gradient(self, psi: np.ndarray) -> np.ndarray:
        """Central differences. A neighbor that is not free takes the value of the cell itself (4.93)."""
        padded = np.pad(psi, 1, mode="edge")
        free = np.pad(self.free, 1, mode="constant", constant_values=False)
        center = padded[1:-1, 1:-1]

        def side(row_shift, col_shift):
            rows = slice(1 + row_shift, padded.shape[0] - 1 + row_shift)
            cols = slice(1 + col_shift, padded.shape[1] - 1 + col_shift)
            return np.where(free[rows, cols], padded[rows, cols], center)

        gx = (side(0, 1) - side(0, -1)) / (2.0 * self.grid.resolution)
        gy = (side(1, 0) - side(-1, 0)) / (2.0 * self.grid.resolution)
        return np.where(self.free[..., None], np.stack([gx, gy], axis=-1), 0.0)

    def direction(self, position) -> np.ndarray:
        """The unit vector along +grad psi at the position (zero if the gradient is zero)."""
        g = np.array([self.grid.bilinear(self.gradient[..., 0], position),
                      self.grid.bilinear(self.gradient[..., 1], position)])
        norm = np.linalg.norm(g)
        return g / norm if norm > 1e-15 else np.zeros(2)


class HedacController:
    """`control(k, x)`: deposit the position, solve for psi, move along +grad psi at full speed."""

    def __init__(self, hedac: Hedac, system, dt: float, solve_every: int = 1, steer_gain: float = 3.0,
                 sign: float = 1.0):
        self.hedac, self.system, self.dt = hedac, system, dt
        self.solve_every, self.steer_gain = solve_every, steer_gain
        self.sign = sign                    # -1.0 follows equation (4.86) as printed; only the sign test uses it

    def control(self, k: int, x) -> np.ndarray:
        self.hedac.deposit(x[:2], self.dt)
        if k % self.solve_every == 0:
            self.hedac.solve()
        direction = self.sign * self.hedac.direction(x[:2])
        if self.system.name == "single_integrator":
            return self.system.v_max * direction
        if self.system.name == "lime_diff_drive":
            if not direction.any():
                return np.zeros(2)
            return self.system.steer(x, direction, gain=self.steer_gain)
        raise ValueError(f"HEDAC needs first-order dynamics (paper page 77); no law for {self.system.name}")
