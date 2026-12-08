"""Tests of the pure rig functions (NumPy only). Run from the repository root:

  pixi run --frozen -e ros python -m pytest -q -p no:cacheprovider integrations/plain_slam/tests/test_rig.py
"""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from integrations.plain_slam import rig

CFG = rig.PathConfig()
LIDAR = rig.LidarConfig()


def test_so3_exp_and_log_are_inverse():
    rng = np.random.default_rng(0)
    phi = rng.normal(0.0, 0.8, (200, 3))
    phi *= np.minimum(1.0, 3.0 / np.linalg.norm(phi, axis=1))[:, None]     # the log is unique below pi
    rot = rig.so3_exp(phi)
    assert np.allclose(rot @ np.swapaxes(rot, -1, -2), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(rot), 1.0, atol=1e-12)
    assert np.allclose(rig.so3_log(rot), phi, atol=1e-9)
    assert np.allclose(rig.so3_exp(np.zeros(3)), np.eye(3))
    tiny = np.array([1e-10, -2e-10, 3e-10])
    assert np.allclose(rig.so3_log(rig.so3_exp(tiny)), tiny, atol=1e-15)


def test_quaternion_and_matrix_are_inverse_and_w_is_not_negative():
    rng = np.random.default_rng(1)
    rot = rig.so3_exp(rng.normal(0.0, 1.5, (300, 3)))
    quat = rig.quat_from_rot(rot)
    assert np.allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-12)
    assert np.all(quat[:, 3] >= 0.0)
    assert np.allclose(rig.rot_from_quat(quat), rot, atol=1e-12)
    # A yaw of 90 degrees: (x, y, z, w) = (0, 0, sin 45, cos 45).
    assert np.allclose(rig.quat_from_rot(rig.rot_z(math.pi / 2)), [0, 0, math.sqrt(0.5), math.sqrt(0.5)])


def test_the_rig_is_still_during_the_rest_at_the_start_and_at_the_end():
    t = np.linspace(0.0, CFG.t_rest, 50)
    pos, rot = rig.pose_at(CFG, t)
    assert np.ptp(pos, axis=0).max() == 0.0
    assert np.abs(rot - rot[0]).max() == 0.0
    gyro, accel = rig.ideal_imu(CFG, t[1:-1])
    assert np.abs(gyro).max() < 1e-12
    # At rest the accelerometer measures gravity only: norm 9.79, along world z.
    assert np.allclose(np.linalg.norm(accel, axis=1), rig.G_NODE, atol=1e-9)
    assert np.allclose(np.einsum("nij,nj->ni", rot[1:-1], accel), [0.0, 0.0, rig.G_NODE], atol=1e-9)
    t_end = np.linspace(CFG.duration - CFG.t_tail + 0.01, CFG.duration, 20)
    pos_end, _ = rig.pose_at(CFG, t_end)
    assert np.ptp(pos_end, axis=0).max() < 1e-12


def test_the_start_tilt_is_the_configured_roll_and_pitch():
    _, rot = rig.pose_at(CFG, 0.0)
    yaw = math.atan2(rot[1, 0], rot[0, 0])
    # Heading +y, plus 0.58 degrees: lap two is nearer to the center, so the path turns inward a little.
    assert math.isclose(math.degrees(yaw), 90.583, abs_tol=1e-3)
    assert np.allclose(rot, rig.rot_z(yaw) @ rig.rot_y(CFG.pitch0) @ rig.rot_x(CFG.roll0), atol=1e-12)


def test_the_path_makes_the_configured_laps_and_lap_two_is_inside_lap_one():
    assert math.isclose(float(rig.path_angle(CFG, CFG.duration)), 2.0 * math.pi * CFG.laps, rel_tol=1e-12)
    # Time of one full lap at cruise. The ramp-up costs half a ramp time.
    t_lap = CFG.t_rest + 0.5 * CFG.t_ramp + 2.0 * math.pi / CFG.theta_rate
    assert math.isclose(float(rig.path_angle(CFG, t_lap)), 2.0 * math.pi, rel_tol=1e-12)
    p0, _ = rig.pose_at(CFG, 0.0)
    p1, _ = rig.pose_at(CFG, t_lap)
    assert np.allclose(p1[:2], (1.0 - CFG.shrink_per_lap) * p0[:2], atol=1e-9)
    assert 0.5 < np.linalg.norm(p1[:2] - p0[:2]) < 1.0      # the revisit passes 0.62 m from the start


def test_path_speed_and_rates_stay_in_the_range_of_a_hand_held_rig():
    t = np.linspace(0.0, CFG.duration, 8001)
    _, _, vel, acc, omega = rig.true_kinematics(CFG, t)
    assert 2.0 < np.linalg.norm(vel, axis=1).max() < 2.4          # m/s
    assert np.linalg.norm(acc, axis=1).max() < 1.0                # m/s^2
    assert np.degrees(np.linalg.norm(omega, axis=1).max()) < 30.0  # deg/s
    assert 125.0 < rig.path_length(CFG) < 140.0


def test_finite_difference_kinematics_match_a_smaller_step():
    t = np.linspace(1.0, CFG.duration - 1.0, 400)
    _, _, v1, a1, w1 = rig.true_kinematics(CFG, t, h=1e-3)
    _, _, v2, a2, w2 = rig.true_kinematics(CFG, t, h=2.5e-4)
    assert np.abs(v1 - v2).max() < 1e-6
    assert np.abs(a1 - a2).max() < 1e-5
    assert np.abs(w1 - w2).max() < 1e-6


def test_imu_integration_returns_the_true_path():
    """The ideal IMU, integrated with the update rule of the node, gives the true motion back.

    Measured on 10 s of the path (12.5 m), no noise: 1.05 cm at 200 Hz and 0.10 cm at 2000 Hz.
    The rule is of first order: ten times the rate gives a tenth of the error.
    """
    t0, span = CFG.t_rest + 5.0, 10.0
    p0, r0, v0, _, _ = rig.true_kinematics(CFG, t0)
    p_true, _ = rig.pose_at(CFG, t0 + span)
    errors = {}
    for rate in (200.0, 2000.0):
        dt = 1.0 / rate
        n = int(round(span * rate))
        # A sample in the middle of each step: the phase that scan_starts() gives the node.
        gyro, accel = rig.ideal_imu(CFG, t0 + dt * (np.arange(n) + 0.5))
        pos, _, _ = rig.integrate_imu(gyro, accel, dt, p0, r0, v0)
        errors[rate] = float(np.linalg.norm(pos[-1] - p_true))
    assert 0.008 < errors[200.0] < 0.013        # m after 10 s
    assert 0.0008 < errors[2000.0] < 0.0013
    assert math.isclose(errors[200.0] / errors[2000.0], 10.0, rel_tol=0.05)
    # A sample at the start of each step is four times worse at 200 Hz: 4.2 cm.
    gyro, accel = rig.ideal_imu(CFG, t0 + 0.005 * np.arange(2000))
    pos, _, _ = rig.integrate_imu(gyro, accel, 0.005, p0, r0, v0)
    assert 0.035 < float(np.linalg.norm(pos[-1] - p_true)) < 0.048
    # A wrong gravity constant of 0.02 m/s^2 (9.81 against 9.79) costs 0.5 * 0.02 * 10^2 = 1 m in 10 s.
    gyro, accel = rig.ideal_imu(CFG, t0 + 0.005 * (np.arange(2000) + 0.5), gravity=9.81)
    pos, _, _ = rig.integrate_imu(gyro, accel, 0.005, p0, r0, v0, gravity=9.79)
    assert math.isclose(float(np.linalg.norm(pos[-1] - p_true)), 1.0, rel_tol=0.03)


def test_imu_errors_with_scale_zero_change_nothing_and_a_seed_repeats():
    gyro = np.zeros((1000, 3))
    accel = np.tile([0.0, 0.0, rig.G_NODE], (1000, 1))
    g0, a0, bg0, ba0 = rig.add_imu_errors(gyro, accel, 0.005, rig.ImuNoise(), 0.0, np.random.default_rng(3))
    assert np.array_equal(g0, gyro) and np.array_equal(a0, accel) and not bg0.any() and not ba0.any()
    one = rig.add_imu_errors(gyro, accel, 0.005, rig.ImuNoise(), 1.0, np.random.default_rng(3))
    two = rig.add_imu_errors(gyro, accel, 0.005, rig.ImuNoise(), 1.0, np.random.default_rng(3))
    other = rig.add_imu_errors(gyro, accel, 0.005, rig.ImuNoise(), 1.0, np.random.default_rng(4))
    assert all(np.array_equal(a, b) for a, b in zip(one, two))
    assert not np.array_equal(one[0], other[0])


def test_imu_white_noise_and_bias_have_the_configured_size():
    noise = rig.ImuNoise()
    n = 200000
    rng = np.random.default_rng(5)
    gyro, accel, bg, ba = rig.add_imu_errors(np.zeros((n, 3)), np.zeros((n, 3)), 0.005, noise, 2.0, rng)
    # Readings minus bias = white noise with twice the base standard deviation.
    assert np.allclose((gyro - bg).std(axis=0), 2.0 * noise.gyro_white, rtol=0.02)
    assert np.allclose((accel - ba).std(axis=0), 2.0 * noise.accel_white, rtol=0.02)
    # The bias walk over the 1000 s of this series: sigma = walk * sqrt(time), here for one draw of 3 axes.
    drift = np.abs(bg[-1] - bg[0])
    assert np.all(drift < 5.0 * 2.0 * noise.gyro_walk * math.sqrt(n * 0.005))
    starts = np.array([rig.add_imu_errors(np.zeros((1, 3)), np.zeros((1, 3)), 0.005, noise, 1.0,
                                          np.random.default_rng(s))[2][0] for s in range(400)])
    assert np.allclose(starts.std(axis=0), noise.gyro_bias, rtol=0.15)


def test_lidar_directions_are_unit_vectors_in_firing_order():
    dirs = rig.column_directions(LIDAR)
    assert dirs.shape == (LIDAR.columns, LIDAR.rings, 3)
    assert np.allclose(np.linalg.norm(dirs, axis=-1), 1.0)
    assert np.allclose(dirs[0, LIDAR.rings // 2 - 1 : LIDAR.rings // 2 + 1, 1], 0.0)     # column 0 looks along +x
    assert np.allclose(np.degrees(np.arcsin(dirs[0, [0, -1], 2])), [-22.5, 22.5])
    quarter = dirs[LIDAR.columns // 4]
    assert np.allclose(quarter[:, 0], 0.0, atol=1e-12) and np.all(quarter[:, 1] > 0.0)   # a quarter turn: +y
    flat = rig.column_directions(dataclasses.replace(LIDAR, rings=1))
    assert flat.shape == (LIDAR.columns, 1, 3) and np.allclose(flat[..., 2], 0.0)          # 1 ring = 2D scanner


def test_each_scan_holds_twenty_imu_samples_and_its_two_ends_are_no_imu_times():
    imu_rate = 200.0
    starts = rig.scan_starts(CFG.duration, LIDAR, imu_rate)
    assert len(starts) == 1127
    assert np.allclose(np.diff(starts), LIDAR.period)
    imu_t = np.arange(int(round(CFG.duration * imu_rate)) + 1) / imu_rate
    for start in starts[[0, 1, 500, -1]]:
        cols = rig.column_times(LIDAR, start)
        first, last = cols[0], cols[-1]
        inside = (imu_t >= first) & (imu_t <= last)      # the window rule of lio_3d_interface.cpp:165-173
        assert inside.sum() == 20
        assert np.abs(cols[[0, -1], None] - imu_t[None, :]).min() > 1e-4      # no tie at the window ends
        assert last < start + LIDAR.period


def test_point_array_has_the_layout_that_the_node_parses():
    assert rig.POINT_DTYPE.itemsize == 24
    assert [rig.POINT_DTYPE.fields[n][1] for n in ("x", "y", "z", "intensity", "timestamp")] == [0, 4, 8, 12, 16]
    ranges = np.full((LIDAR.columns, LIDAR.rings), 5.0)
    ranges[3, 4] = -1.0                 # no return
    ranges[7, 0] = 0.1                  # below the minimum range
    ranges[9, 9] = 100.0                # above the maximum range
    cosines = np.full_like(ranges, 0.5)
    pts = rig.points_from_ranges(LIDAR, ranges, cosines, 1.7e9 + 12.0025, 0.0, np.random.default_rng(0))
    assert pts.shape == (LIDAR.columns * LIDAR.rings - 3,)
    assert np.all(np.diff(pts["timestamp"]) >= 0.0)                     # time order
    assert math.isclose(pts["timestamp"][0], 1.7e9 + 12.0025, abs_tol=1e-6)
    assert pts["timestamp"][-1] - pts["timestamp"][0] < LIDAR.period
    assert np.allclose(np.sqrt(pts["x"] ** 2 + pts["y"] ** 2 + pts["z"] ** 2), 5.0, atol=1e-5)
    assert np.allclose(pts["intensity"], 50.0)
    assert len(pts.tobytes()) == 24 * len(pts)


def test_range_noise_moves_a_point_along_its_ray_only():
    ranges = np.full((LIDAR.columns, LIDAR.rings), 8.0)
    pts = rig.points_from_ranges(LIDAR, ranges, np.ones_like(ranges), 0.0, 0.03, np.random.default_rng(7))
    xyz = np.stack([pts["x"], pts["y"], pts["z"]], -1).astype(np.float64)
    r = np.linalg.norm(xyz, axis=1)
    assert math.isclose(r.std(), 0.03, rel_tol=0.05) and math.isclose(r.mean(), 8.0, abs_tol=1e-3)
    dirs = rig.column_directions(LIDAR).reshape(-1, 3)
    assert np.abs(xyz / r[:, None] - dirs).max() < 1e-6


def test_lidar_pose_applies_the_mount_offset():
    pos, rot = rig.pose_at(CFG, 20.0)
    lp, lr = rig.lidar_poses(CFG, LIDAR, 20.0)
    assert np.allclose(lp, pos + rot @ np.array(LIDAR.t_bl))
    assert np.allclose(lr, rot)


def test_stamp_helpers_round_to_nanoseconds():
    assert rig.stamp_to_ns(12.0025) == 12_002_500_000
    # A float64 near 1.7e9 s has steps of 238 ns: a Unix stamp keeps 0.25 microseconds.
    assert abs(rig.stamp_to_ns(1.7e9 + 0.0025) - 1_700_000_000_002_500_000) < 250
    assert rig.ns_to_sec_nsec(1_700_000_000_002_500_000) == (1_700_000_000, 2_500_000)
    with pytest.raises(ValueError):
        rig.stamp_to_ns("a")
