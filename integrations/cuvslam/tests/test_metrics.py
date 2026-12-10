# SPDX-License-Identifier: Apache-2.0
import numpy as np

from integrations.cuvslam import metrics as m


def _random_rot(rng):
    q = rng.normal(size=4)
    return m.quat_xyzw_to_matrix(q)


def test_quaternion_round_trip():
    rng = np.random.default_rng(3)
    for _ in range(20):
        rot = _random_rot(rng)
        assert np.allclose(m.quat_xyzw_to_matrix(m.matrix_to_quat_xyzw(rot)), rot, atol=1e-12)


def test_dead_reckoning_with_exact_imu_follows_the_trajectory():
    # Constant yaw rate and a circle in the horizontal plane: exact specific force and angular rate.
    w, r, dt, n = 0.5, 2.0, 1e-3, 4001
    t = np.arange(n) * dt
    pose0 = np.eye(4)
    pose0[:3, 3] = [r, 0, 1]
    gyro = np.tile([0.0, 0.0, w], (n, 1))
    accel = np.zeros((n, 3))
    for k in range(n):
        rk = m.so3_exp(np.array([0, 0, w * t[k]]))
        a_world = -r * w * w * np.array([np.cos(w * t[k]), np.sin(w * t[k]), 0])
        accel[k] = rk.T @ (a_world - m.GRAVITY)
    poses = m.imu_dead_reckoning(t, gyro, accel, pose0, vel0=[0, r * w, 0])
    end = poses[-1][:3, 3]
    assert np.linalg.norm(end - [r * np.cos(w * t[-1]), r * np.sin(w * t[-1]), 1]) < 5e-3
