# SPDX-License-Identifier: Apache-2.0
"""Point matching, RANSAC/MAGSAC two-view geometry, outlier robustness, and degenerate point configurations."""

import math

import numpy as np
import pytest

from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import matching as M
from integrations.policy_api.cv import scene as S

cv2 = pytest.importorskip("cv2")
K = S.INTR.K


def _synthetic_3d_correspondences(n: int = 80, seed: int = 0, noise_px: float = 0.0, outlier_frac: float = 0.0):
    """Project 3D points into two known camera poses, with optional pixel noise and uniform outliers."""
    rng = np.random.default_rng(seed)
    t_wc1 = cam.machine_pose(0.0, 0.0, 0.0) @ cam.camera_mount(1.5, math.radians(5.0))
    t_wc2 = cam.machine_pose(1.2, 0.3, math.radians(8.0)) @ cam.camera_mount(1.5, math.radians(5.0))
    r21, t21 = S.relative_pose(t_wc1, t_wc2)

    pts_c1 = np.column_stack([
        rng.uniform(-4.0, 4.0, n),
        rng.uniform(-2.0, 2.0, n),
        rng.uniform(5.0, 22.0, n),
    ])
    pts_c2 = pts_c1 @ r21.T + t21
    p1 = cam.project(S.INTR, pts_c1)
    p2 = cam.project(S.INTR, pts_c2)
    if noise_px > 0:
        p1 = p1 + rng.normal(0.0, noise_px, p1.shape)
        p2 = p2 + rng.normal(0.0, noise_px, p2.shape)
    n_out = int(round(n * outlier_frac))
    if n_out > 0:
        p2[:n_out] = np.column_stack([rng.uniform(0, 1280, n_out), rng.uniform(0, 720, n_out)])
    return p1, p2, r21, t21


@pytest.mark.parametrize("estimator", ["ransac", "magsac"])
def test_two_view_recovers_pose_from_clean_3d_correspondences(estimator):
    p1, p2, r_gt, t_gt = _synthetic_3d_correspondences(n=80, seed=1)
    g = M.two_view(p1, p2, K, ransac_px=1.0, estimator=estimator)
    assert g["R"] is not None and g["t"] is not None
    assert g["e_inliers"] >= 75
    err = M.pose_errors(g["R"], g["t"], r_gt, t_gt)
    assert err["rot_err_deg"] < 0.1
    assert err["t_dir_err_deg"] < 0.2


@pytest.mark.parametrize("estimator", ["ransac", "magsac"])
def test_two_view_robust_to_50_percent_outliers(estimator):
    p1, p2, r_gt, t_gt = _synthetic_3d_correspondences(n=120, seed=2, noise_px=0.25, outlier_frac=0.5)
    g = M.two_view(p1, p2, K, ransac_px=2.0, estimator=estimator)
    assert g["R"] is not None and g["t"] is not None
    err = M.pose_errors(g["R"], g["t"], r_gt, t_gt)
    assert err["rot_err_deg"] < 1.0
    assert err["t_dir_err_deg"] < 3.0
    assert g["e_inlier_ratio"] == pytest.approx(0.5, abs=0.12)


@pytest.mark.parametrize("estimator", ["ransac", "magsac"])
def test_two_view_degenerate_inputs_never_crash(estimator):
    rng = np.random.default_rng(3)
    p_strip = np.column_stack([np.linspace(100, 1100, 30), np.full(30, 360.0)])
    gx, gy = np.meshgrid(np.linspace(200, 1000, 8), np.linspace(150, 600, 6))
    p_grid = np.column_stack([gx.ravel(), gy.ravel()])
    p_same = np.full((20, 2), 500.0)
    p_rand = rng.uniform([100, 100], [1100, 600], (40, 2))
    p_nan = p_rand.copy()
    p_nan[0] = np.nan

    for a, b in [
        (np.zeros((0, 2)), np.zeros((0, 2))),
        (p_rand[:3], p_rand[:3] + [5.0, 2.0]),
        (p_strip, p_strip + [5.0, 0.0]),
        (p_same, p_same),
        (p_grid, p_grid + [10.0, 5.0]),
        (p_rand, p_rand),
        (p_rand, p_nan),
    ]:
        res = M.two_view(a, b, K, estimator=estimator)
        assert set(("n_matches", "h_inliers", "e_inliers", "h_inlier_ratio", "e_inlier_ratio")).issubset(res)
        assert 0.0 <= res["h_inlier_ratio"] <= 1.0
        assert 0.0 <= res["e_inlier_ratio"] <= 1.0
        if res["t"] is not None:
            assert np.all(np.isfinite(res["t"]))
            assert np.linalg.norm(res["t"]) == pytest.approx(1.0, abs=1e-6)
        if "h_mask" in res:
            assert len(res["h_mask"]) == len(a)
        if "e_mask" in res:
            assert len(res["e_mask"]) == len(a)


def test_two_view_4_points_homography_only_and_validation():
    src = np.array([[100.0, 100.0], [500.0, 120.0], [480.0, 420.0], [120.0, 400.0]])
    dst = src + np.array([20.0, -15.0])
    g = M.two_view(src, dst, K)
    assert g["H"] is not None and g["h_inliers"] == 4
    assert g["R"] is None and g["e_inliers"] == 0
    with pytest.raises(ValueError):
        M.two_view(src, dst, K, estimator="unknown")
    with pytest.raises(ValueError):
        M.two_view(src, dst, K, ransac_px=0.0)
    with pytest.raises(ValueError):
        M.two_view(src, dst[:3], K)


@pytest.mark.parametrize("method", ["orb", "sift"])
def test_opencv_match_on_shifted_textured_image_and_masks(method):
    rng = np.random.default_rng(4)
    # Textured image: smoothed noise + circles so both ORB and SIFT find stable features.
    base = (cv2.GaussianBlur(rng.uniform(0, 255, (240, 320)).astype(np.float32), (5, 5), 1.0)).astype(np.uint8)
    for _ in range(40):
        cv2.circle(base, (int(rng.integers(20, 300)), int(rng.integers(20, 220))), int(rng.integers(4, 12)),
                   int(rng.integers(0, 255)), -1)
    rgb1 = np.repeat(base[:, :, None], 3, axis=2)
    m_shift = np.array([[1.0, 0.0, 12.0], [0.0, 1.0, -6.0]], dtype=np.float32)
    rgb2 = cv2.warpAffine(rgb1, m_shift, (320, 240))

    res = M.opencv_match(rgb1, rgb2, method=method, ratio=0.8, max_kp=1000)
    assert len(res["pts1"]) >= 20
    # Ratio 1.0 keeps at least as many matches as 0.75.
    res_all = M.opencv_match(rgb1, rgb2, method=method, ratio=1.0, max_kp=1000)
    assert len(res_all["pts1"]) >= len(res["pts1"])

    # Empty mask produces 0 matches cleanly.
    zero_mask = np.zeros((240, 320), dtype=bool)
    res_empty = M.opencv_match(rgb1, rgb2, method=method, mask1=zero_mask, mask2=zero_mask)
    assert len(res_empty["pts1"]) == 0 and res_empty["pts1"].shape == (0, 2)

    # Flat uniform image produces 0 matches cleanly.
    flat = np.full((240, 320, 3), 128, dtype=np.uint8)
    res_flat = M.opencv_match(flat, flat, method=method)
    assert len(res_flat["pts1"]) == 0


def test_true_flow_and_evaluate_pair_on_small_synthetic_scene():
    sc = S.Scene(S.default_boxes(), seed=0)
    poses = S.trajectory(12)
    size = (320, 180)
    intr = S.INTR.resized(size[0] / S.SIZE[0], size[1] / S.SIZE[1])
    img1, depth1, _ = sc.render(poses[0], intr=intr, size=size, supersample=1, rng=np.random.default_rng(0))
    img2, _, _ = sc.render(poses[10], intr=intr, size=size, supersample=1, rng=np.random.default_rng(1))
    r21, t21 = S.relative_pose(poses[0], poses[10])
    flow = lambda p: M.true_flow(p, depth1, poses[0], poses[10], intr)
    row = M.evaluate_pair(img1, img2, intr.K, method="sift", ratio=0.8, ransac_px=1.5,
                          gt={"R": r21, "t": t21, "flow": flow})
    assert row["n_matches"] >= 30
    assert row["match_precision"] > 0.6
    assert row["e_inlier_precision"] > 0.7
    assert row["e_inlier_precision"] >= row["match_precision"]
    assert row["rot_err_deg"] < 1.0
    assert row["t_dir_err_deg"] < 10.0

    # Empty point flow works cleanly.
    assert M.true_flow(np.zeros((0, 2)), depth1, poses[0], poses[10], intr).shape == (0, 2)
    assert M.correct_fraction(np.zeros((0, 2)), np.zeros((0, 2)), np.zeros((0, 2))) is None
