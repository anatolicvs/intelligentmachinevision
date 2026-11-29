"""Odometry motion model and range-bearing sensor model, with their Jacobians.

All functions broadcast over leading axes: a pose array of shape (N, 3) gives N results.
Noise is named by its role (`alpha`, `meas_cov`). The course names it Q or R, see the README, "Words".

Sources (course PDF pages, third_party/_web/freiburg_ss23/files/):
- Odometry model and its sampler: slides/06-motion-models.pdf p24 (lines 2-7).
  `sample(b)` draws with standard deviation b (same deck p22), so `odometry_std` returns standard deviations.
- Range-bearing model: slides/07-sensor-models.pdf p34 (lines 2-3).
- Jacobian with respect to the landmark: fastSLAM_framework/code/fastslam.py:89-93.
- Inverse model (landmark from one reading): exercises/solutions/09/sheet09sol.pdf p3-4.
- Jacobians G_R and G_z of the inverse model: slides/13-slam.pdf p27.
"""

from __future__ import annotations

import numpy as np

from ._repo import wrap_angle

#: Motion noise of sheet 09, eq. (1); also fastSLAM_framework/code/fastslam.py:61.
ALPHA_SHEET09 = (0.1, 0.1, 0.05, 0.05)
#: Measurement noise of sheet 09, eq. (2): variances of range [m^2] and bearing [rad^2].
MEAS_COV_SHEET09 = np.diag([1.0, 0.1])
#: Measurement noise in the framework stub fastslam.py:102 (differs from the sheet).
MEAS_COV_FRAMEWORK = np.diag([0.1, 0.1])


def odometry_std(u: np.ndarray, alpha=ALPHA_SHEET09) -> np.ndarray:
    """Standard deviations of (rot1, trans, rot2) for odometry u = (rot1, trans, rot2). L06 p24 lines 2-4."""
    u = np.asarray(u, dtype=float)
    a1, a2, a3, a4 = alpha
    r1, t, r2 = np.abs(u[..., 0]), np.abs(u[..., 1]), np.abs(u[..., 2])
    return np.stack([a1 * r1 + a2 * t, a3 * t + a4 * (r1 + r2), a1 * r2 + a2 * t], axis=-1)


def odometry_cov(u: np.ndarray, alpha=ALPHA_SHEET09) -> np.ndarray:
    """Diagonal covariance of the odometry noise in control space (the matrix U of L13 p22)."""
    return np.diag(odometry_std(u, alpha) ** 2)


def motion(pose: np.ndarray, u: np.ndarray) -> np.ndarray:
    """Noise-free odometry motion x' = f(x, u). L06 p24 lines 5-7. Heading wrapped to [-pi, pi)."""
    pose = np.asarray(pose, dtype=float)
    u = np.asarray(u, dtype=float)
    th = pose[..., 2] + u[..., 0]
    out = np.empty(np.broadcast_shapes(pose.shape, u.shape))
    out[..., 0] = pose[..., 0] + u[..., 1] * np.cos(th)
    out[..., 1] = pose[..., 1] + u[..., 1] * np.sin(th)
    out[..., 2] = wrap_angle(pose[..., 2] + u[..., 0] + u[..., 2])
    return out


def sample_motion(poses: np.ndarray, u: np.ndarray, alpha, rng: np.random.Generator) -> np.ndarray:
    """Draw one new pose for each row of `poses` (sample_motion_model, L06 p24). Shape (N, 3)."""
    poses = np.atleast_2d(poses)
    std = odometry_std(u, alpha)
    noisy = np.asarray(u, dtype=float) + rng.standard_normal((poses.shape[0], 3)) * std
    return motion(poses, noisy)


def motion_jacobians(pose: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """G = df/dpose (3x3) and V = df/du (3x3) of `motion`. They are F_x and F_u of L13 p22."""
    th = pose[2] + u[0]
    c, s, t = np.cos(th), np.sin(th), u[1]
    G = np.array([[1.0, 0.0, -t * s], [0.0, 1.0, t * c], [0.0, 0.0, 1.0]])
    V = np.array([[-t * s, c, 0.0], [t * c, s, 0.0], [1.0, 0.0, 1.0]])
    return G, V


def observe(pose: np.ndarray, landmark: np.ndarray) -> np.ndarray:
    """Expected (range, bearing) of `landmark` seen from `pose`. L07 p34 lines 2-3. Bearing wrapped."""
    pose = np.asarray(pose, dtype=float)
    landmark = np.asarray(landmark, dtype=float)
    dx = landmark[..., 0] - pose[..., 0]
    dy = landmark[..., 1] - pose[..., 1]
    return np.stack([np.hypot(dx, dy), wrap_angle(np.arctan2(dy, dx) - pose[..., 2])], axis=-1)


def observe_jacobian_landmark(pose: np.ndarray, landmark: np.ndarray) -> np.ndarray:
    """dh/dlandmark, shape (..., 2, 2). Same formula as fastslam.py:89-93."""
    dx = landmark[..., 0] - pose[..., 0]
    dy = landmark[..., 1] - pose[..., 1]
    q = dx * dx + dy * dy
    r = np.sqrt(q)
    H = np.empty(np.broadcast_shapes(dx.shape) + (2, 2))
    H[..., 0, 0] = dx / r
    H[..., 0, 1] = dy / r
    H[..., 1, 0] = -dy / q
    H[..., 1, 1] = dx / q
    return H


def observe_jacobian_pose(pose: np.ndarray, landmark: np.ndarray) -> np.ndarray:
    """dh/dpose, shape (..., 2, 3). The pose block of the EKF-SLAM Jacobian."""
    Hl = observe_jacobian_landmark(pose, landmark)
    Hp = np.empty(Hl.shape[:-1] + (3,))
    Hp[..., :2] = -Hl
    Hp[..., 0, 2] = 0.0
    Hp[..., 1, 2] = -1.0
    return Hp


def inverse_observe(pose: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Landmark position from one (range, bearing) reading: h^-1 of the algorithm, line 7."""
    pose = np.asarray(pose, dtype=float)
    z = np.asarray(z, dtype=float)
    a = pose[..., 2] + z[..., 1]
    return np.stack([pose[..., 0] + z[..., 0] * np.cos(a), pose[..., 1] + z[..., 0] * np.sin(a)], axis=-1)


def inverse_observe_jacobians(pose: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """G_R = dg/dpose (2x3) and G_z = dg/dz (2x2) of `inverse_observe` (L13 p27)."""
    a = pose[2] + z[1]
    c, s, r = np.cos(a), np.sin(a), z[0]
    G_R = np.array([[1.0, 0.0, -r * s], [0.0, 1.0, r * c]])
    G_z = np.array([[c, -r * s], [s, r * c]])
    return G_R, G_z


def innovation(z: np.ndarray, z_hat: np.ndarray) -> np.ndarray:
    """z - z_hat with the bearing difference wrapped (misc_tools.py:7-8 `angle_diff`)."""
    d = np.asarray(z, dtype=float) - np.asarray(z_hat, dtype=float)
    d[..., 1] = wrap_angle(d[..., 1])
    return d


def inv2(S: np.ndarray) -> np.ndarray:
    """Inverse of a stack of 2x2 matrices, closed form."""
    det = S[..., 0, 0] * S[..., 1, 1] - S[..., 0, 1] * S[..., 1, 0]
    out = np.empty_like(S)
    out[..., 0, 0] = S[..., 1, 1] / det
    out[..., 1, 1] = S[..., 0, 0] / det
    out[..., 0, 1] = -S[..., 0, 1] / det
    out[..., 1, 0] = -S[..., 1, 0] / det
    return out


def det2(S: np.ndarray) -> np.ndarray:
    """Determinant of a stack of 2x2 matrices."""
    return S[..., 0, 0] * S[..., 1, 1] - S[..., 0, 1] * S[..., 1, 0]


def gaussian_loglik2(nu: np.ndarray, S: np.ndarray) -> np.ndarray:
    """log N(nu; 0, S) for 2D innovations. The log of line 18 of the algorithm (fastSLAM_algorithm.pdf p4)."""
    Si = inv2(S)
    maha = np.einsum("...i,...ij,...j->...", nu, Si, nu)
    return -0.5 * maha - np.log(2.0 * np.pi) - 0.5 * np.log(det2(S))
