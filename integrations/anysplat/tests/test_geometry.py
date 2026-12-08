"""Tests of geometry.py against independent computations (scipy rotations, brute force, closed forms)."""

import math

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from integrations.anysplat import geometry as G


def random_poses(rng, n):
    T = np.tile(np.eye(4), (n, 1, 1))
    T[:, :3, :3] = Rotation.random(n, random_state=rng.integers(1 << 30)).as_matrix()
    T[:, :3, 3] = rng.normal(0, 2, (n, 3))
    return T


def sim3_pose(s, R, t, T):
    return G.apply_sim3_to_pose(s, R, t, T)


def test_rot_angle_matches_scipy():
    rng = np.random.default_rng(0)
    for _ in range(50):
        r = Rotation.random(random_state=rng.integers(1 << 30))
        assert G.rot_angle_deg(r.as_matrix()) == pytest.approx(np.degrees(r.magnitude()), abs=1e-6)


@pytest.mark.parametrize("n", [3, 5, 20])
def test_umeyama_recovers_similarity(n):
    rng = np.random.default_rng(n)
    src = rng.normal(0, 1, (n, 3))
    R = Rotation.random(random_state=1).as_matrix()
    s, t = 2.7, np.array([0.3, -1.0, 4.0])
    dst = s * src @ R.T + t
    s2, R2, t2 = G.umeyama_sim3(src, dst)
    assert s2 == pytest.approx(s, rel=1e-9)
    assert np.allclose(R2, R, atol=1e-9)
    assert np.allclose(t2, t, atol=1e-9)


@pytest.mark.parametrize("n", [2, 3, 8])
def test_pose_alignment_removes_gauge_and_scale(n):
    """Predicted poses = true poses in another world (any rotation, translation, scale): zero error."""
    rng = np.random.default_rng(10 + n)
    T_true = random_poses(rng, n)
    R = Rotation.random(random_state=7).as_matrix()
    s, t = 0.13, np.array([5.0, 1.0, -2.0])
    T_pred = np.stack([sim3_pose(s, R, t, T) for T in T_true])
    s2, R2, t2 = G.align_sim3_poses(T_true, T_pred)
    assert s2 == pytest.approx(s, rel=1e-9) and np.allclose(R2, R, atol=1e-9) and np.allclose(t2, t, atol=1e-9)
    e = G.pose_errors_after_sim3(T_true, T_pred)
    assert e["ate_rmse_m"] < 1e-9 and e["rot_err_mean_deg"] < 1e-5
    rre, rta = G.relative_pose_errors(T_true, T_pred)
    assert np.all(rre < 1e-5) and np.all(rta < 1e-5)
    assert G.pose_auc(rre, rta, 5) == pytest.approx(1.0)


def test_relative_errors_see_a_rotation_offset():
    rng = np.random.default_rng(3)
    T_true = random_poses(rng, 4)
    T_pred = T_true.copy()
    dR = Rotation.from_rotvec([0, 0, math.radians(10)]).as_matrix()
    T_pred[3, :3, :3] = T_pred[3, :3, :3] @ dR  # camera 3 turned by 10 degrees about its own z
    rre, _ = G.relative_pose_errors(T_true, T_pred)
    # pairs (0,3), (1,3), (2,3) have 10 degrees, the others 0
    assert np.allclose(sorted(rre), [0, 0, 0, 10, 10, 10], atol=1e-4)


def test_pose_auc_matches_upstream_histogram_definition():
    rng = np.random.default_rng(4)
    rre, rta = rng.uniform(0, 40, 200), rng.uniform(0, 40, 200)
    err = np.maximum(rre, rta)
    hist, _ = np.histogram(err, bins=np.arange(31))
    upstream = np.mean(np.cumsum(hist / len(err)))  # upstream src/utils/pose.py:163-169
    assert G.pose_auc(rre, rta, 30) == pytest.approx(upstream, abs=1e-12)


def test_translation_sign_ambiguity():
    T_true = np.tile(np.eye(4), (2, 1, 1))
    T_true[1, :3, 3] = [1.0, 0, 0]
    T_pred = T_true.copy()
    T_pred[1, :3, 3] = [-1.0, 0, 0]  # baseline points the other way
    _, rta = G.relative_pose_errors(T_true, T_pred, sign_ambiguity=True)
    _, rta_raw = G.relative_pose_errors(T_true, T_pred, sign_ambiguity=False)
    assert rta[0] == pytest.approx(0.0) and rta_raw[0] == pytest.approx(180.0)


def test_depth_errors_scale_and_median():
    rng = np.random.default_rng(5)
    d = rng.uniform(1, 10, (20, 20))
    e = G.depth_errors(d, 3.0 * d)  # median scale removes the factor
    assert e["absrel"] == pytest.approx(0.0, abs=1e-12) and e["delta1"] == 1.0
    e2 = G.depth_errors(d, 1.1 * d, scale=1.0)
    assert e2["absrel"] == pytest.approx(0.1) and e2["delta1"] == 1.0


def test_intrinsics_and_fov():
    K = np.array([[400.0, 0, 224], [0, 400.0, 224], [0, 0, 1]])
    Kp = np.array([[420.0, 0, 224], [0, 380.0, 230], [0, 0, 1]])
    e = G.intrinsics_errors(K, Kp)
    assert e["fx_rel_err"] == pytest.approx(0.05) and e["fy_rel_err"] == pytest.approx(-0.05)
    assert e["pp_err_px"] == pytest.approx(6.0)
    assert G.fov_deg(224.0, 448.0) == pytest.approx(90.0)


def test_look_at_and_mujoco_frame():
    T = G.look_at_cv([0, 0, 0], [1, 0, 0])
    assert np.allclose(T[:3, 2], [1, 0, 0])  # z forward
    assert np.allclose(T[:3, 1], [0, 0, -1])  # y down
    # a MuJoCo camera looks along its -z with y up
    xmat = T[:3, :3] @ G.MJ_TO_CV
    assert np.allclose(G.mujoco_cam_to_cv_pose(np.zeros(3), xmat.reshape(-1)), T)


def test_mean_ci95():
    m, lo, hi = G.mean_ci95([1.0, 2.0, 3.0, 4.0])
    assert m == 2.5 and lo < 2.5 < hi
    assert hi - m == pytest.approx(3.182446305284263 * np.std([1, 2, 3, 4], ddof=1) / 2)
