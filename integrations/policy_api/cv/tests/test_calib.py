# SPDX-License-Identifier: Apache-2.0
"""Zhang's method by hand against the truth camera, OpenCV calibration, rendered boards and degenerate sets."""

import math

import numpy as np
import pytest

from integrations.policy_api.cv import calib as C
from integrations.policy_api.cv import camera as cam

cv2 = pytest.importorskip("cv2")
PINHOLE = cam.Intrinsics(C.TRUTH.fx, C.TRUTH.fy, C.TRUTH.cx, C.TRUTH.cy)


def _views(n, seed, mode="general", intr=PINHOLE):
    rng = np.random.default_rng(seed)
    fixed = C._axis_angle([1.0, 0.4, 0.0], math.radians(30.0))
    views = [C.random_view(rng, mode=mode, fixed_r=fixed) for _ in range(n)]
    return [C.board_points()] * n, [C.project_view(r, t, intr=intr) for r, t in views]


def test_dlt_homography_matches_opencv():
    obj, img = _views(1, 0)
    h_ours = C.dlt_homography(obj[0][:, :2], img[0])
    h_cv, _ = cv2.findHomography(obj[0][:, :2], img[0], 0)
    def mapped(h):
        q = np.column_stack([obj[0][:, :2], np.ones(len(img[0]))]) @ h.T
        return q[:, :2] / q[:, 2:]
    assert np.abs(mapped(h_ours) - img[0]).max() < 1e-6     # exact data: the DLT is exact
    assert np.abs(mapped(h_cv) - img[0]).max() < 1e-3       # OpenCV refines in single precision


def test_closed_form_recovers_the_pinhole_camera_from_three_views():
    obj, img = _views(3, 1)
    z = C.zhang_closed_form(obj, img)
    assert z["ok"]
    for k in ("fx", "fy", "cx", "cy"):
        assert z[k] == pytest.approx(getattr(PINHOLE, k), abs=1e-4)
    assert z["skew"] == pytest.approx(0.0, abs=1e-6)


def test_two_views_need_the_zero_skew_row():
    obj, img = _views(2, 2)
    v = C.zhang_system([C.dlt_homography(o[:, :2], i) for o, i in zip(obj, img)])
    assert v.shape == (4, 6)                        # four equations for five unknowns: not enough
    z = C.zhang_closed_form(obj, img, zero_skew=True)
    assert z["ok"] and z["fx"] == pytest.approx(PINHOLE.fx, abs=1e-3)


@pytest.mark.parametrize("mode", ["parallel", "fronto"])
def test_parallel_boards_give_rank_two(mode):
    obj, img = _views(10, 3, mode)
    sv = np.linalg.svd(C.zhang_system([C.dlt_homography(o[:, :2], i) for o, i in zip(obj, img)]), compute_uv=False)
    assert sv[2] / sv[0] < 1e-8                     # ten views, still only two independent equations


def test_opencv_recovers_the_distorted_truth_without_noise():
    obj, img = _views(10, 4, intr=C.TRUTH)
    res = C.calibrate(obj, img)
    assert res["ok"] and res["rms_px"] < 1e-3
    e = C.errors(res)
    assert abs(e["fx"]) < 0.05 and abs(e["cx"]) < 0.05 and abs(e["k1"]) < 1e-4


def test_rendered_board_corners_are_subpixel_accurate():
    rng = np.random.default_rng(5)
    r, t = C.random_view(rng)
    truth = C.project_view(r, t)
    corners = C.detect_corners(C.render_board(r, t, rng=rng), truth)
    assert corners is not None
    assert np.sqrt(np.mean(np.sum((corners - truth) ** 2, 1))) < 0.2


def test_zhang_closed_form_edge_cases_never_crash():
    obj, img = _views(3, 7)
    assert C.zhang_closed_form([], [])["ok"] is False
    assert C.zhang_closed_form([], [])["reason"] == "no_views"
    assert C.zhang_closed_form(obj[:2], img[:1])["reason"] == "mismatched_views"

    # Underdetermined: 1 view (2 equations) and 2 views without zero_skew (4 equations).
    r1 = C.zhang_closed_form(obj[:1], img[:1])
    assert r1["ok"] is False and r1["reason"] == "underdetermined" and len(r1["singular_values"]) == 2
    r2 = C.zhang_closed_form(obj[:2], img[:2], zero_skew=False)
    assert r2["ok"] is False and r2["reason"] == "underdetermined" and len(r2["singular_values"]) == 4

    # Degenerate point sets: coincident, collinear, non-finite, too few points.
    assert C.zhang_closed_form(obj, [np.zeros_like(img[0])] * 3)["ok"] is False
    collinear = [np.column_stack([np.arange(len(img[0]), dtype=float), np.zeros(len(img[0]))])] * 3
    assert C.zhang_closed_form(obj, collinear)["ok"] is False
    assert C.zhang_closed_form(obj, [np.full_like(img[0], np.nan)] * 3)["ok"] is False
    assert C.zhang_closed_form([o[:3] for o in obj], [i[:3] for i in img])["ok"] is False

    # Parallel and fronto-parallel sets are rank-deficient (rank 2 < 5).
    p_obj, p_img = _views(6, 8, mode="parallel")
    rp = C.zhang_closed_form(p_obj, p_img)
    assert rp["ok"] is False and rp["reason"] == "rank_deficient" and len(rp["singular_values"]) == 6


def test_normalize_points_and_zhang_system_edge_cases():
    with pytest.raises(ValueError):
        C.normalize_points(np.ones((5, 2)))
    with pytest.raises(ValueError):
        C.normalize_points(np.array([[0.0, np.nan], [1.0, 2.0]]))
    with pytest.raises(ValueError):
        C.dlt_homography(np.zeros((3, 2)), np.zeros((3, 2)))
    assert C.zhang_system([]).shape == (0, 6)
    assert C.zhang_system([], zero_skew=True).shape == (1, 6)
    with pytest.raises(ValueError):
        C.zhang_system([np.zeros((3, 3))])


def test_degenerate_run_and_summarize():
    row = C._degenerate_run(("parallel", 45.0, 5, 0.5, 9001))
    assert len(row["v_singular_values_noise_free"]) == 6
    s = C.summarize([row])
    assert s["runs"] == 1
    if row["ok"]:
        assert "rms_px" in s and "ray_err_px" in s and "heldout_rms_px" not in s
