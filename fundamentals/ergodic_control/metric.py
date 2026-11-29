"""The Fourier ergodic metric. Paper section 4.3.1, equations (4.1) to (4.7), pages 44-45.

Plain words. A trajectory is "ergodic" for a target density q when the share of time it spends in each
region equals the share of q in that region. The metric measures the mismatch. It compares two lists of
numbers: the cosine (Fourier) coefficients of q, and the time average of the same cosines along the trajectory.

Symbols follow the paper (the notebooks of the sandbox swap c and phi):
    f_k    basis function, equation (4.1)        h_k   its normalizer, equation (4.2)
    c_k    coefficient of the target q, (4.3)    phi_k coefficient of the trajectory, (4.6)
    lam_k  weight (1 + |k|^2)^(-(d+1)/2), (4.7)  D     the metric, sum of lam_k (phi_k - c_k)^2, (4.7)

Ours, not from the paper: the factor `area` of `normalized=True` (it makes numbers of rooms of different size
comparable), and `iid_expected_metric` (the value that N independent samples of q give on average).
"""

from __future__ import annotations

import numpy as np


class FourierBasis:
    """Cosine basis on the rectangle [lower, upper] in d dimensions, with `num_k` indices for each dimension."""

    def __init__(self, lower, upper, num_k: int = 10):
        self.lower = np.asarray(lower, dtype=float)
        self.upper = np.asarray(upper, dtype=float)
        self.size = self.upper - self.lower                     # L_1 .. L_d of equation (4.1)
        self.d = self.lower.size
        self.area = float(np.prod(self.size))
        counts = [num_k] * self.d if np.isscalar(num_k) else list(num_k)
        mesh = np.meshgrid(*[np.arange(n) for n in counts], indexing="ij")
        self.k = np.stack([m.ravel() for m in mesh], axis=1)    # (K, d) index vectors
        self.freq = self.k * np.pi / self.size                  # k_i pi / L_i
        # Equation (4.2): the L2 norm of the cosine product. A factor L_i for k_i = 0, else L_i / 2.
        self.hk = np.sqrt(np.prod(np.where(self.k == 0, self.size, self.size / 2.0), axis=1))
        # Equation (4.7): low frequencies (large shapes) count more than high frequencies (fine detail).
        self.lam = (1.0 + np.sum(self.k**2, axis=1)) ** (-(self.d + 1) / 2.0)

    @property
    def n_coefficients(self) -> int:
        return len(self.k)

    # --- basis functions -------------------------------------------------------------------------

    def eval(self, x) -> np.ndarray:
        """f_k(x), equation (4.1). x has shape (..., d). Returns shape (..., K)."""
        arg = (np.asarray(x, dtype=float)[..., None, :] - self.lower) * self.freq
        return np.prod(np.cos(arg), axis=-1) / self.hk

    def grad(self, x) -> np.ndarray:
        """The gradient of f_k with respect to x. Returns shape (..., K, d)."""
        arg = (np.asarray(x, dtype=float)[..., None, :] - self.lower) * self.freq
        cos, sin = np.cos(arg), np.sin(arg)
        out = np.empty_like(cos)
        for i in range(self.d):
            others = np.prod(np.delete(cos, i, axis=-1), axis=-1)
            out[..., i] = -self.freq[:, i] * sin[..., i] * others
        return out / self.hk[:, None]

    # --- coefficients of the target, equation (4.3) ----------------------------------------------

    def grid(self, n: int = 100):
        """Cell centers of an n x ... x n grid on the rectangle, and the cell volume."""
        axes = [self.lower[i] + (np.arange(n) + 0.5) * self.size[i] / n for i in range(self.d)]
        mesh = np.meshgrid(*axes, indexing="ij")
        return np.stack([m.ravel() for m in mesh], axis=1), self.area / n**self.d

    def coefficients_from_values(self, points, values, cell_volume: float) -> np.ndarray:
        """c_k = integral of f_k q, by the midpoint rule. `values` is q at `points`; it is normalized here."""
        values = np.asarray(values, dtype=float)
        values = values / (values.sum() * cell_volume)          # section 4.2.1: q must integrate to 1
        return self.eval(points).T @ values * cell_volume

    def coefficients_from_density(self, pdf, n: int = 100) -> np.ndarray:
        """c_k for a density function `pdf(points) -> values` (section 4.2.2), on an n^d grid."""
        points, volume = self.grid(n)
        return self.coefficients_from_values(points, pdf(points), volume)

    def coefficients_from_samples(self, samples) -> np.ndarray:
        """c_k for a target given as samples (section 4.2.3): the mean of f_k over the samples."""
        return self.eval(samples).mean(axis=0)

    def uniform_coefficients(self) -> np.ndarray:
        """c_k of the uniform density: only k = 0 is not zero, and c_0 = 1 / sqrt(area)."""
        c = np.zeros(self.n_coefficients)
        c[0] = 1.0 / np.sqrt(self.area)
        return c

    # --- coefficients of the trajectory, equation (4.6) ------------------------------------------

    def trajectory_coefficients(self, points) -> np.ndarray:
        """phi_k = (1/T) integral of f_k(s(t)) dt, for equally spaced samples of the trajectory."""
        return self.eval(points).mean(axis=0)

    def running_coefficients(self, points) -> np.ndarray:
        """phi_k(t) of equation (4.72) for each prefix of the trajectory. Shape (N, K)."""
        values = self.eval(points)
        return np.cumsum(values, axis=0) / np.arange(1, len(values) + 1)[:, None]

    # --- the metric, equation (4.7) ---------------------------------------------------------------

    def metric(self, phi, c, normalized: bool = False):
        """D = sum_k lam_k (phi_k - c_k)^2. `phi` may have leading dimensions.

        normalized=True multiplies by the area. The result then equals the metric of the same problem
        scaled to the unit square, which is the domain of the paper figures and of the notebooks.
        """
        value = np.sum(self.lam * (np.asarray(phi) - c) ** 2, axis=-1)
        return value * self.area if normalized else value

    def trajectory_metric(self, points, c, normalized: bool = False) -> float:
        return float(self.metric(self.trajectory_coefficients(points), c, normalized))

    def metric_over_time(self, points, c, normalized: bool = False) -> np.ndarray:
        """The metric of each prefix points[:n], n = 1 .. N."""
        return self.metric(self.running_coefficients(points), c, normalized)

    def metric_gradient(self, points, c, normalized: bool = False):
        """D and its gradient with respect to each trajectory point, equations (4.55) and (4.56).

        Returns (D, grad) with grad of shape (N, d):  grad_t = (2/N) sum_k lam_k (phi_k - c_k) grad f_k(x_t).
        The factor 1/N is the discrete form of 1/T.
        """
        points = np.asarray(points, dtype=float)
        diff = self.trajectory_coefficients(points) - c
        weights = self.lam * diff
        grad = 2.0 / len(points) * np.einsum("k,tkd->td", weights, self.grad(points))
        value = float(np.sum(weights * diff))
        if normalized:
            return value * self.area, grad * self.area
        return value, grad

    def reconstruct(self, coefficients, points) -> np.ndarray:
        """Equation (4.4): the density that the coefficients describe, at `points`."""
        return self.eval(points) @ coefficients

    # --- a reference value (ours) -----------------------------------------------------------------

    def iid_expected_metric(self, points, values, cell_volume: float, n_samples, normalized: bool = False):
        """The mean of D for `n_samples` independent samples of q.

        Derivation (ours). phi_k is the mean of N independent values f_k(X_i), so E[phi_k] = c_k and
        Var[phi_k] = Var_q[f_k] / N. Therefore E[D] = (1/N) sum_k lam_k Var_q[f_k]: D falls as 1/N and the
        distance sqrt(D) falls as 1/sqrt(N).
        """
        values = np.asarray(values, dtype=float)
        values = values / (values.sum() * cell_volume)
        basis = self.eval(points)
        mean = basis.T @ values * cell_volume
        second = (basis**2).T @ values * cell_volume
        floor = float(np.sum(self.lam * (second - mean**2)))
        if normalized:
            floor *= self.area
        return floor / np.asarray(n_samples, dtype=float)


class CoverageStatistics:
    """The running time average of f_k along a trajectory: the recursive update of equation (4.77)."""

    def __init__(self, basis: FourierBasis):
        self.basis = basis
        self.integral = np.zeros(basis.n_coefficients)   # integral of f_k(s(tau)) dtau
        self.time = 0.0

    def add(self, position, dt: float) -> np.ndarray:
        """Adds the current position for a time dt. Returns phi_k(t + dt)."""
        self.integral += self.basis.eval(position) * dt
        self.time += dt
        return self.integral / self.time

    @property
    def phi(self) -> np.ndarray:
        return self.integral / max(self.time, 1e-12)
