"""Tests of the NumPy splatting reference: covariance algebra, projection Jacobian, compositing."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from integrations.anysplat import splat_math as S


def test_quaternion_matches_scipy():
    rng = np.random.default_rng(0)
    q = rng.normal(size=(20, 4))
    R = S.quat_wxyz_to_mat(q)
    ref = Rotation.from_quat(np.roll(q, -1, axis=1)).as_matrix()  # scipy wants x, y, z, w
    assert np.allclose(R, ref, atol=1e-12)


def test_covariance_is_rotated_diagonal():
    rng = np.random.default_rng(1)
    s = rng.uniform(0.1, 2, (10, 3))
    q = rng.normal(size=(10, 4))
    C = S.covariance_3d(s, q)
    for Ci, si, qi in zip(C, s, q):
        w, V = np.linalg.eigh(Ci)
        assert np.allclose(np.sort(w), np.sort(si**2))  # eigenvalues = squared scales
        assert np.allclose(Ci, Ci.T)


def test_jacobian_matches_finite_difference():
    fx, fy = 300.0, 280.0
    mu = np.array([[0.3, -0.2, 2.5]])
    J = S.projection_jacobian(mu, fx, fy)[0]

    def proj(p):
        return np.array([fx * p[0] / p[2], fy * p[1] / p[2]])

    eps = 1e-6
    Jn = np.stack([(proj(mu[0] + eps * e) - proj(mu[0] - eps * e)) / (2 * eps) for e in np.eye(3)], 1)
    assert np.allclose(J, Jn, atol=1e-5)


def test_projected_covariance_matches_monte_carlo():
    """Sigma' = J W Sigma W^T J^T is the covariance of projected samples (small Gaussian, far away)."""
    rng = np.random.default_rng(2)
    K = np.array([[400.0, 0, 200], [0, 400.0, 150], [0, 0, 1]])
    view = np.eye(4)
    view[:3, :3] = Rotation.from_rotvec([0.1, -0.2, 0.05]).as_matrix()
    view[:3, 3] = [0.1, 0.2, 0.3]
    mean = np.array([[0.2, -0.1, 6.0]])
    cov = S.covariance_3d(np.array([[0.02, 0.05, 0.01]]), np.array([[0.9, 0.1, 0.3, -0.2]]))
    _, cov2d, _ = S.project_gaussians(mean, cov, view, K, eps2d=0.0)
    X = rng.multivariate_normal(mean[0], cov[0], 400_000)
    Xc = X @ view[:3, :3].T + view[:3, 3]
    uv = np.stack([K[0, 0] * Xc[:, 0] / Xc[:, 2], K[1, 1] * Xc[:, 1] / Xc[:, 2]], 1)
    assert np.allclose(np.cov(uv.T), cov2d[0], rtol=0.03, atol=0.01)


def test_compositing_order_and_transmittance():
    c, T = S.composite_1d([0.5, 0.5], [1.0, 0.0], background=0.0)
    assert c == pytest.approx(0.5) and T == pytest.approx(0.25)
    c2, _ = S.composite_1d([0.5, 0.5], [0.0, 1.0], background=0.0)
    assert c2 == pytest.approx(0.25)  # the back Gaussian sees only half the light


def test_rasterize_single_gaussian_peak():
    K = np.array([[50.0, 0, 16], [0, 50.0, 16], [0, 0, 1]])
    img, dep, alpha = S.rasterize(np.array([[0.0, 0.0, 2.0]]), np.array([[1.0, 0, 0, 0]]),
                                  np.array([[0.05, 0.05, 0.05]]), np.array([0.8]), np.array([[1.0, 0.5, 0.0]]),
                                  np.eye(4), K, 32, 32)
    y, x = np.unravel_index(np.argmax(alpha), alpha.shape)
    assert (x, y) in [(15, 15), (15, 16), (16, 15), (16, 16)]
    # centre at u = v = 16; the nearest pixel centres are 0.5 px away in x and y
    var = (50.0 * 0.05 / 2.0) ** 2 + 0.3  # (f s / z)^2 + eps2d
    assert alpha.max() == pytest.approx(0.8 * np.exp(-0.5 * (0.25 + 0.25) / var))
    assert np.allclose(dep[y, x] / alpha[y, x], 2.0)
