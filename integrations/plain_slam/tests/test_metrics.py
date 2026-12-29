"""Tests of the trajectory metrics (NumPy only)."""

from __future__ import annotations

import math

import numpy as np

from integrations.plain_slam import metrics, rig


def _trajectory(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0.0, 40.0, n)
    pos = np.stack([8.0 * np.cos(0.2 * t), 5.0 * np.sin(0.2 * t), 0.3 * np.sin(0.7 * t)], -1)
    rot = rig.rot_z(0.2 * t + math.pi / 2) @ rig.rot_y(0.05 * np.sin(t)) @ rig.rot_x(0.03 * np.cos(t))
    return t, pos, rot, rng


def test_rigid_align_finds_a_known_transform_and_ate_is_zero():
    _, pos, _, rng = _trajectory()
    rot = rig.so3_exp(rng.normal(0.0, 0.7, 3))
    trans = np.array([3.0, -2.0, 0.5])
    moved = pos @ rot.T + trans
    r_fit, t_fit = metrics.rigid_align(pos, moved)
    assert np.allclose(r_fit, rot, atol=1e-10) and np.allclose(t_fit, trans, atol=1e-9)
    result = metrics.ate(pos, moved)
    assert result["rmse"] < 1e-9 and result["max"] < 1e-9
    assert math.isclose(np.linalg.det(r_fit), 1.0, abs_tol=1e-12)        # a rotation, no mirror


def test_ate_of_independent_noise_is_its_standard_deviation():
    _, pos, _, rng = _trajectory(n=20000)
    noisy = pos + rng.normal(0.0, 0.05, pos.shape)
    # Each axis has sigma 0.05: the 3D error has the root mean square 0.05 * sqrt(3).
    assert math.isclose(metrics.ate(noisy, pos)["rmse"], 0.05 * math.sqrt(3.0), rel_tol=0.02)


def test_ate_does_not_see_a_wrong_start_frame_but_it_sees_a_scale_error():
    _, pos, _, _ = _trajectory()
    assert metrics.ate(1.02 * pos, pos)["rmse"] > 0.05
    assert metrics.ate(pos @ rig.rot_z(1.0).T + 5.0, pos)["rmse"] < 1e-9


def test_rpe_is_zero_for_a_moved_copy_and_measures_a_yaw_drift():
    t, pos, rot, rng = _trajectory()
    r0 = rig.so3_exp(rng.normal(0.0, 0.5, 3))
    pairs = metrics.pairs_by_time(t, t[10] - t[0], 1e-6)
    same = metrics.rpe(pos @ r0.T + 1.0, r0 @ rot, pos, rot, pairs)
    assert same["trans_rmse"] < 1e-9 and same["rot_mean_deg"] < 1e-6 and same["pairs"] == len(t) - 10
    # A heading drift of 0.01 rad/s about world z: each pair of 1.0025 s turns by 0.5744 degrees more.
    drift = rig.rot_z(0.01 * (t - t[0])) @ rot
    res = metrics.rpe(pos, drift, pos, rot, pairs)
    assert math.isclose(res["rot_mean_deg"], math.degrees(0.01 * (t[10] - t[0])), rel_tol=1e-6)
    assert math.isclose(res["rot_max_deg"], res["rot_mean_deg"], rel_tol=1e-6)
    # A speed error of 2 %: each pair is 2 % of its true step too long.
    step = np.linalg.norm(pos[pairs[1]] - pos[pairs[0]], axis=1)
    res = metrics.rpe(1.02 * pos, rot, pos, rot, pairs)
    assert math.isclose(res["trans_rmse"], 0.02 * math.sqrt(np.mean(step**2)), rel_tol=1e-9)


def test_pairs_by_time_skips_a_lost_scan():
    t = np.arange(50) * 0.1
    i, j = metrics.pairs_by_time(t, 1.0, 0.025)
    assert len(i) == 40 and np.all(j - i == 10)
    kept = np.delete(t, 25)                      # one scan is lost
    i, j = metrics.pairs_by_time(kept, 1.0, 0.025)
    assert len(i) == 38                          # 2 pairs go away, no pair has a wrong time step
    assert np.allclose(kept[j] - kept[i], 1.0)


def test_start_aligned_error_is_zero_at_the_start_and_grows_with_a_drift():
    t, pos, rot, _ = _trajectory()
    drifted = pos + np.outer(t - t[0], [0.01, 0.0, 0.0])           # 1 cm/s along x
    err = metrics.start_aligned_error(drifted, rot, pos, rot)
    assert err[0] == 0.0 and math.isclose(err[-1], 0.01 * (t[-1] - t[0]), rel_tol=1e-9)
    assert np.all(np.diff(err) > 0.0)


def test_rotation_error_uses_the_alignment_rotation():
    _, _, rot, rng = _trajectory()
    r0 = rig.so3_exp(rng.normal(0.0, 0.4, 3))
    assert metrics.rotation_error_deg(r0.T @ rot, rot, r0).max() < 1e-6
    off = metrics.rotation_error_deg(rot @ rig.rot_x(math.radians(2.0)), rot)
    assert np.allclose(off, 2.0, atol=1e-6)


def test_interpolation_gives_the_analytic_pose_between_samples():
    cfg = rig.PathConfig()
    t_ref = np.arange(0.0, 30.0, 0.005)
    pos, rot = rig.pose_at(cfg, t_ref)
    t = np.array([3.0012, 10.1025, 20.0037, 29.9])
    p_i, r_i = metrics.interpolate_poses(t_ref, pos, rig.quat_from_rot(rot), t)
    p_true, r_true = rig.pose_at(cfg, t)
    assert np.abs(p_i - p_true).max() < 1e-5                 # 5 ms steps: below 0.01 mm
    assert metrics.rotation_error_deg(r_i, r_true).max() < 1e-4
    # A time outside the truth takes the nearest end.
    p_out, _ = metrics.interpolate_poses(t_ref, pos, rig.quat_from_rot(rot), np.array([-1.0, 99.0]))
    assert np.allclose(p_out, pos[[0, -1]])


def test_slerp_takes_the_short_way():
    q0 = rig.quat_from_rot(rig.rot_z(0.0))
    q1 = -rig.quat_from_rot(rig.rot_z(0.2))                  # the same rotation, other sign
    mid = metrics.slerp(q0[None], q1[None], np.array([0.5]))
    assert np.allclose(rig.rot_from_quat(mid)[0], rig.rot_z(0.1), atol=1e-12)


def test_summary_gives_the_student_t_interval():
    s = metrics.summary([1.0, 2.0, 3.0, 4.0, 5.0])
    assert s["n"] == 5 and s["mean"] == 3.0
    assert math.isclose(s["std"], math.sqrt(2.5))
    assert math.isclose(s["ci95"], 2.776 * math.sqrt(2.5) / math.sqrt(5.0))
    assert (s["min"], s["max"]) == (1.0, 5.0)
    assert metrics.summary([2.0, None, float("nan")])["n"] == 1
    assert metrics.summary([])["n"] == 0 and math.isnan(metrics.summary([])["mean"])


def test_path_length_of_a_square():
    square = np.array([[0, 0, 0], [2, 0, 0], [2, 2, 0], [0, 2, 0], [0, 0, 0]], dtype=float)
    assert metrics.path_length(square) == 8.0
