"""Tests of rl/physics.py: mixer, rate loop, Dryden turbulence, rotor drag.

    python -m pytest -q integrations/drone_mujoco/rl/tests/test_physics.py
"""

import math

import numpy as np
import pytest

from integrations.drone_mujoco.rl import physics as P
from integrations.drone_mujoco.rl.x2_gate_env import EnvConfig, _base_model


@pytest.fixture(scope="module")
def geom():
    return P.X2Geometry.from_model(_base_model(EnvConfig()))


def test_geometry_from_model(geom):
    assert geom.mass == pytest.approx(1.325)
    np.testing.assert_allclose(np.abs(geom.rotor_xy), [[0.14, 0.18]] * 4, atol=1e-12)
    np.testing.assert_allclose(geom.yaw_coeff, [-0.0201, 0.0201, -0.0201, 0.0201])
    np.testing.assert_allclose(geom.alloc @ geom.mixer, np.eye(4), atol=1e-9)
    assert np.linalg.matrix_rank(geom.alloc) == 4


def test_mixer_reproduces_wrench_without_saturation(geom):
    ctrl = P.RateController(geom)
    wrench = np.array([[13.0, 0.2, -0.1, 0.02]])
    thrusts = ctrl.mix(wrench[:, 0], wrench[:, 1:])
    np.testing.assert_allclose(thrusts @ geom.alloc.T, wrench, atol=1e-9)


def test_mixer_yaw_has_lowest_priority(geom):
    """A large yaw torque must not raise the total thrust or change roll and pitch torques."""
    ctrl = P.RateController(geom)
    thrust, tau = np.array([13.0]), np.array([[0.1, 0.0, 0.5]])
    out = ctrl.mix(thrust, tau)
    w = out @ geom.alloc.T
    assert np.all(out >= 0) and np.all(out <= geom.thrust_max)
    assert w[0, 0] == pytest.approx(13.0)
    assert w[0, 1] == pytest.approx(0.1)
    assert 0 < w[0, 3] < 0.5
    naive = np.clip(np.array([[13.0, 0.1, 0.0, 0.5]]) @ geom.mixer.T, 0, geom.thrust_max)
    assert (naive @ geom.alloc.T)[0, 0] > 13.5  # plain clipping lifts the drone


def test_rate_loop_drives_error_down(geom):
    ctrl = P.RateController(geom)
    hover = np.array([geom.mass * P.G])
    t = ctrl(hover, np.array([[1.0, 0.0, 0.0]]), np.zeros((1, 3)))
    tau = (t @ geom.alloc.T)[0, 1:]
    assert tau[0] > 0 and abs(tau[1]) < 1e-9


def test_dryden_params_units():
    L, sig = P.dryden_params(np.array([1.0]), np.array([15 * P.KNOT]))
    h_ft = 1.0 / P.FT
    assert L[0, 2] == pytest.approx(1.0)
    assert L[0, 0] == pytest.approx(h_ft / (0.177 + 0.000823 * h_ft) ** 1.2 * P.FT)
    assert sig[0, 2] == pytest.approx(0.1 * 15 * P.KNOT)
    assert sig[0, 0] / sig[0, 2] == pytest.approx(1 / (0.177 + 0.000823 * h_ft) ** 0.4)


def test_dryden_stationary_std_and_u_correlation():
    """Long run: the std of u, v, w matches sigma within 10 %; u has the correlation exp(-V tau / L)."""
    n, dt = 400, 0.02
    rng = np.random.default_rng(0)
    w = P.DrydenWind(n, dt, rng)
    idx = np.arange(n)
    h = np.full(n, 1.0)
    w20 = np.full(n, 15 * P.KNOT)
    w.reset(idx, np.tile([3.0, 0.0, 0.0], (n, 1)), w20, h)
    steps = 1500
    U, V, W = np.zeros((steps, n)), np.zeros((steps, n)), np.zeros((steps, n))
    for k in range(steps):
        out = w.step(np.zeros((n, 3)), h) - w.mean
        U[k], V[k], W[k] = out[:, 0], out[:, 1], out[:, 2]
    L, sig = P.dryden_params(h[:1], w20[:1])
    for series, s in ((U, sig[0, 0]), (V, sig[0, 1]), (W, sig[0, 2])):
        assert series.std() == pytest.approx(s, rel=0.1)
    lag = 25  # 0.5 s
    rho = np.mean(U[:-lag] * U[lag:]) / U.var()
    assert rho == pytest.approx(math.exp(-3.0 * lag * dt / L[0, 0]), abs=0.05)


def test_rotor_drag_opposes_motion():
    R = np.eye(3)[None]
    f = P.rotor_drag_force(np.array([1.325]), R, np.array([[2.0, 0.0, 1.0]]), np.array([[0.4, 0.4, 0.0]]))
    np.testing.assert_allclose(f, [[-1.325 * 0.4 * 2.0, 0.0, 0.0]])


def test_quat_to_mat_matches_mujoco():
    import mujoco

    q = np.random.default_rng(1).normal(size=(5, 4))
    q /= np.linalg.norm(q, axis=1, keepdims=True)
    for i in range(5):
        m = np.zeros(9)
        mujoco.mju_quat2Mat(m, q[i])
        np.testing.assert_allclose(P.quat_to_mat_batch(q[i : i + 1])[0], m.reshape(3, 3), atol=1e-12)
