# SPDX-License-Identifier: Apache-2.0
"""Tests of the NumPy stereo VO: each stage against an independent computation (own code).

Run from the repository root:  python -m pytest -q integrations/stereo_vo/tests
All random data is seeded, so every test is deterministic (false-failure probability 0).
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import ndimage

from integrations.stereo_vo.numpy_vo import frontend as fe
from integrations.stereo_vo.numpy_vo.geometry import (StereoCamera, hat, invert, local, make_pose, retract, so3_exp,
                                                      so3_log, to_camera)
from integrations.stereo_vo.numpy_vo.pnp import estimate_motion, kabsch, ransac_iterations, refine
from integrations.stereo_vo.numpy_vo.window_ba import SlidingWindowBA, huber_cost, huber_weight

CAM = StereoCamera(240.0, 240.0, 319.5, 239.5, 0.075)   # the drone rig of the cuVSLAM lesson


def random_pose(rng, angle=0.2, shift=0.5):
    return make_pose(so3_exp(rng.normal(0, angle, 3)), rng.normal(0, shift, 3))


# ----------------------------------------------------------------------------- geometry
def test_so3_exp_log_round_trip():
    rng = np.random.default_rng(1)
    for _ in range(200):
        w = rng.normal(0, 1, 3)
        w *= min(1.0, 3.0 / np.linalg.norm(w))       # angles below pi
        assert np.allclose(so3_log(so3_exp(w)), w, atol=1e-9)
        R = so3_exp(w)
        assert np.allclose(R.T @ R, np.eye(3), atol=1e-12) and abs(np.linalg.det(R) - 1) < 1e-12


def test_retract_and_local_are_inverse():
    rng = np.random.default_rng(2)
    T = random_pose(rng)
    d = rng.normal(0, 0.3, 6)
    assert np.allclose(local(T, retract(T, d)), d, atol=1e-9)


def test_back_projection_inverts_stereo_projection():
    rng = np.random.default_rng(3)
    p = np.column_stack([rng.uniform(-2, 2, 100), rng.uniform(-1, 1, 100), rng.uniform(0.5, 15, 100)])
    uL, uR, v = CAM.project_stereo(p).T
    z = CAM.depth(uL - uR)
    assert np.allclose(CAM.back_project(uL, v, z), p, atol=1e-9)


def test_stereo_jacobians_match_finite_differences():
    rng = np.random.default_rng(4)
    T = random_pose(rng)
    L = T[:3, :3] @ np.array([0.3, -0.2, 3.0]) + T[:3, 3]           # in front of the camera
    pc = to_camera(T, L[None])[0]
    Jpi = CAM.stereo_jacobian(pc[None])[0]
    Jpose = Jpi @ np.hstack([hat(pc), -np.eye(3)])                  # window_ba.py convention
    Jland = Jpi @ T[:3, :3].T
    f = lambda TT, LL: CAM.project_stereo(to_camera(TT, LL[None]))[0]
    h = 1e-6
    num_pose = np.column_stack([(f(retract(T, e), L) - f(retract(T, -e), L)) / (2 * h) for e in h * np.eye(6)])
    num_land = np.column_stack([(f(T, L + e) - f(T, L - e)) / (2 * h) for e in h * np.eye(3)])
    # Central differences: truncation error of order h^2 = 1e-12 times a third derivative; round-off near 1e-8.
    assert np.allclose(Jpose, num_pose, atol=1e-5) and np.allclose(Jland, num_land, atol=1e-5)


# ----------------------------------------------------------------------------- front end
def smooth_texture(seed, shape=(240, 320), sigma=2.0):
    rng = np.random.default_rng(seed)
    img = ndimage.gaussian_filter(rng.uniform(0, 1, shape), sigma)
    return ((img - img.min()) / (img.max() - img.min())).astype(np.float32)


def shifted(img, dx, dy):
    """The image content moved by (dx, dy) px, by spline interpolation (independent of frontend.sample)."""
    return ndimage.shift(img, (dy, dx), order=3, mode="nearest").astype(np.float32)


@pytest.mark.parametrize("dx,dy", [(0.37, -0.81), (3.6, 2.2), (11.4, -6.3)])
def test_lucas_kanade_recovers_a_known_shift(dx, dy):
    # A texture with a correlation length of 4 px: the coarse levels of the pyramid still see it.
    img = smooth_texture(5, sigma=4.0)
    a, b = fe.pyramid(img), fe.pyramid(shifted(img, dx, dy))
    pts = np.array([[x, y] for x in range(60, 261, 40) for y in range(60, 181, 40)], float)
    out, ok = fe.lucas_kanade(a, b, pts)
    assert ok.all()
    assert np.abs(out - pts - [dx, dy]).max() < 0.05


def test_round_trip_check_rejects_a_patch_that_changed():
    img = smooth_texture(6)
    moved = shifted(img, 2.0, 1.0)
    moved[100:140, 140:180] = smooth_texture(7)[100:140, 140:180]   # a new object covers one feature
    feats = fe.Features(np.array([[160.0, 120.0], [60.0, 60.0], [250.0, 180.0]]), np.arange(3))
    tracked, src = fe.Tracker().track(fe.pyramid(img), fe.pyramid(moved), feats)
    assert 0 not in src and {1, 2} <= set(src.tolist())


def test_stereo_match_gives_the_depth_of_a_fronto_parallel_plane():
    left = smooth_texture(8, (240, 320), sigma=4.0)
    disparity = 6.25                                   # a plane at z = fx b / d = 18 / 6.25 = 2.88 m
    right = shifted(left, -disparity, 0.0)             # the right camera sees the scene shifted left
    cam = StereoCamera(240.0, 240.0, 159.5, 119.5, 0.075)
    pts = np.array([[x, y] for x in range(40, 281, 30) for y in range(40, 201, 30)], float)
    ru, pc = fe.stereo_match(fe.pyramid(left), fe.pyramid(right), pts, cam, max_depth=80.0)
    assert np.isfinite(ru).all()
    assert np.abs(pc[:, 2] - 18.0 / disparity).max() < 0.02


def test_detect_keeps_the_spacing_and_the_border():
    img = smooth_texture(9)
    existing = np.array([[100.0, 100.0]])
    new = fe.detect(img, existing, 200)
    allp = np.vstack([existing, new])
    d = np.linalg.norm(allp[:, None] - allp[None], axis=2) + 1e9 * np.eye(len(allp))
    assert len(new) > 50 and d.min() > fe.MIN_SPACING_PX - 1.5       # disk mask on whole pixels
    assert (new >= fe.BORDER_PX).all() and (new[:, 0] < img.shape[1] - fe.BORDER_PX).all()


# ----------------------------------------------------------------------------- RANSAC and PnP
def test_ransac_iterations_formula():
    # Fischler and Bolles (1981), section III: w = 0.5, n = 4, z = 0.9 gives log(0.1) / log(15/16) = 35.7 samples.
    assert ransac_iterations(0.5, 4, 0.9, 1000) == 36
    assert ransac_iterations(0.5, 5, 0.999, 100) == 100          # 217.6 is above OpenCV's cap of 100
    assert ransac_iterations(1.0, 3, 0.999, 100) == 0


def test_ransac_iterations_reach_the_confidence_in_a_monte_carlo_run():
    # 20,000 seeded trials of n draws of 3-point samples at w = 0.6. The empirical rate of "at least one clean
    # sample" has a standard error of sqrt(0.99 * 0.01 / 20000) = 0.0007; the band 0.99 +- 0.004 is 5.7 errors wide.
    n = ransac_iterations(0.6, 3, 0.99, 1000)
    rng = np.random.default_rng(10)
    clean = (rng.uniform(size=(20000, n, 3)) < 0.6).all(axis=2).any(axis=1)
    assert abs(clean.mean() - 0.99) < 0.004 or clean.mean() > 0.99


def test_kabsch_recovers_a_rigid_motion():
    rng = np.random.default_rng(11)
    T = random_pose(rng, 0.5, 1.0)
    P = rng.normal(0, 2, (10, 3))
    R, t = kabsch(P, P @ T[:3, :3].T + T[:3, 3])
    assert np.allclose(R, T[:3, :3], atol=1e-10) and np.allclose(t, T[:3, 3], atol=1e-10)


def test_motion_with_outliers():
    rng = np.random.default_rng(12)
    motion = make_pose(so3_exp([0.02, -0.05, 0.01]), np.array([0.05, -0.02, 0.3]))   # T_prev_curr
    T_cp = invert(motion)
    P = np.column_stack([rng.uniform(-3, 3, 300), rng.uniform(-2, 2, 300), rng.uniform(1.5, 12, 300)])
    Q = P @ T_cp[:3, :3].T + T_cp[:3, 3]
    uv = CAM.project_left(Q) + rng.normal(0, 0.2, (300, 2))
    bad = rng.choice(300, 90, replace=False)                                          # 30 % gross errors
    uv[bad] += rng.uniform(-60, 60, (90, 2))
    Qd = Q.copy()
    Qd[bad] += rng.normal(0, 0.5, (90, 3))
    est = estimate_motion(CAM, P, uv, Qd, threshold_px=2.0, rng=np.random.default_rng(0))
    assert est is not None
    assert len(set(est.inliers.tolist()) & set(bad.tolist())) <= 3            # a random shift of 60 px rarely lands within 2 px
    err = local(motion, est.T_prev_curr)
    assert np.linalg.norm(err[:3]) < 2e-3 and np.linalg.norm(err[3:]) < 5e-3


def test_refine_reaches_zero_error_without_noise():
    rng = np.random.default_rng(13)
    T = random_pose(rng, 0.05, 0.2)
    P = np.column_stack([rng.uniform(-2, 2, 50), rng.uniform(-1, 1, 50), rng.uniform(2, 8, 50)])
    uv = CAM.project_left(P @ T[:3, :3].T + T[:3, 3])
    R, t = refine(CAM, so3_exp([0.01, 0.0, -0.01]) @ T[:3, :3], T[:3, 3] + 0.05, P, uv, iterations=30)
    assert np.allclose(R, T[:3, :3], atol=1e-8) and np.allclose(t, T[:3, 3], atol=1e-7)


# ----------------------------------------------------------------------------- bundle adjustment
def test_huber_weight_is_the_derivative_ratio():
    # IRLS weight w(s) = rho'(s) / s; central differences of the cost.
    s = np.linspace(0.05, 5, 50)
    k, h = 1.345, 1e-6
    d = (huber_cost(s + h, k) - huber_cost(s - h, k)) / (2 * h)
    assert np.allclose(huber_weight(s, k), d / s, atol=1e-6)


def test_schur_solve_equals_the_dense_solve():
    rng = np.random.default_rng(14)
    nf, nl = 3, 7
    J = rng.normal(0, 1, (60, 6 * nf + 3 * nl))
    H = J.T @ J + 0.1 * np.eye(6 * nf + 3 * nl)
    for j in range(nl):                                   # landmarks are not coupled with each other
        for i in range(nl):
            if i != j:
                H[6 * nf + 3 * i:6 * nf + 3 * i + 3, 6 * nf + 3 * j:6 * nf + 3 * j + 3] = 0
    b = rng.normal(0, 1, 6 * nf + 3 * nl)
    Hpp = H[:6 * nf, :6 * nf]
    Hpl = H[:6 * nf, 6 * nf:].reshape(nf, 6, nl, 3).transpose(0, 2, 1, 3)
    Hll = np.stack([H[6 * nf + 3 * j:6 * nf + 3 * j + 3, 6 * nf + 3 * j:6 * nf + 3 * j + 3] for j in range(nl)])
    dp, dl = SlidingWindowBA.solve(Hpp, Hpl, Hll, b[:6 * nf].reshape(nf, 6), b[6 * nf:].reshape(nl, 3), lam=0.0)
    dense = np.linalg.solve(H + 1e-9 * 0, -b)
    assert np.allclose(np.concatenate([dp.ravel(), dl.ravel()]), dense, atol=1e-6)


def synthetic_window(rng, frames=6, landmarks=120):
    """A camera moving forward and sideways past random points; stereo pixels without noise."""
    poses = [make_pose(so3_exp([0.0, 0.03 * k, 0.0]), np.array([0.05 * k, 0.0, 0.25 * k])) for k in range(frames)]
    pts = np.column_stack([rng.uniform(-3, 3, landmarks), rng.uniform(-1.5, 1.5, landmarks), rng.uniform(4, 10, landmarks)])
    return poses, pts


def test_window_converges_to_the_truth_from_a_perturbed_start():
    rng = np.random.default_rng(15)
    poses, pts = synthetic_window(rng)
    ba = SlidingWindowBA(CAM, lag=10, max_factors=10_000, iterations=30)
    ba.reset(0, poses[0])
    for k, T in enumerate(poses):
        ba.poses[k] = retract(T, rng.normal(0, [0.01] * 3 + [0.03] * 3)) if k else T.copy()
        ba.obs[k] = {}
        z = CAM.project_stereo(to_camera(T, pts))
        for j in range(len(pts)):
            ba.obs[k][j] = z[j]
    for j, p in enumerate(pts):
        ba.landmarks[j] = p + rng.normal(0, 0.05, 3)
    ba._optimise()
    for k, T in enumerate(poses):
        e = local(T, ba.poses[k])
        assert np.linalg.norm(e) < 1e-6, (k, e)


def test_window_bookkeeping_on_a_synthetic_sequence():
    # add_frame over 15 frames with exact stereo pixels: the window keeps lag + 1 frames, landmarks need two
    # sightings, and the refined poses stay on the truth.
    rng = np.random.default_rng(16)
    poses, pts = synthetic_window(rng, frames=15, landmarks=200)
    ba = SlidingWindowBA(CAM, lag=10, max_factors=150)
    ba.reset(0, poses[0])
    ids = np.arange(len(pts))
    for k, T in enumerate(poses):
        z = CAM.project_stereo(to_camera(T, pts))
        out = ba.add_frame(k, T if k == 0 else retract(T, np.full(6, 1e-3)), None if k == 0 else invert(poses[k - 1]) @ T,
                           ids, z[:, [0, 2]], z[:, 1], to_camera(T, pts))
        if k == 0:
            assert out["new_landmarks"] == 0
        if k == 1:
            assert out["new_landmarks"] == 75 and out["stereo_factors"] == 150   # cap: 75 tracks x 2 sightings
        assert np.linalg.norm(local(T, out["pose"])) < 1e-6
    assert len(ba.poses) == 11 and min(ba.poses) == 4


def test_pipeline_on_a_rendered_wall():
    """End to end: a stereo camera moves 0.6 m in front of a textured wall; the VO must find the motion."""
    from integrations.stereo_vo.numpy_vo.pipeline import Config, StereoVO

    tex = smooth_texture(17, (900, 1200), sigma=1.5)
    cam = StereoCamera(240.0, 240.0, 159.5, 119.5, 0.075)
    wall_z, scale = 3.0, 0.004                         # the wall at z = 3 m; one texture pixel is 4 mm

    def render(cx_world, cz_world):
        ys, xs = np.mgrid[0:240, 0:320].astype(float)
        z = wall_z - cz_world
        X = (xs - cam.cx) * z / cam.fx + cx_world
        Y = (ys - cam.cy) * z / cam.fy
        return ndimage.map_coordinates(tex, [Y / scale + 450, X / scale + 600], order=1, mode="nearest").astype(np.float32)

    truth = [(0.01 * k, 0.02 * k) for k in range(30)]
    for ba in (False, True):
        vo = StereoVO(Config(cam.fx, cam.fy, cam.cx, cam.cy, cam.baseline, bundle_adjustment=ba))
        for x, zc in truth:
            r = vo.process(render(x, zc), render(x + cam.baseline, zc))
        # 0.6 m forward and 0.29 m to the right; the error after 30 frames stays below 1 cm.
        assert np.linalg.norm(r.pose[:3, 3] - [truth[-1][0], 0.0, truth[-1][1]]) < 0.01, (ba, r.pose[:3, 3])
        assert math.degrees(np.linalg.norm(so3_log(r.pose[:3, :3]))) < 0.3
