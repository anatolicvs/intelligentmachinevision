# SPDX-License-Identifier: Apache-2.0
"""Motion from 3D-2D matches with RANSAC (own code), the stage PnpMotion of twin_vo.

twin_vo (src/motion/pnp_motion.cpp:18-50) calls cv::solvePnPRansac with SOLVEPNP_ITERATIVE: 5-point EPnP samples,
at most 100 iterations, confidence 0.999, an inlier when the reprojection error is at most 2 px
(OpenCV 4.12 calib3d/src/solvepnp.cpp:255-267, ptsetreg.cpp:55-75 and 93). Then Levenberg-Marquardt on the inliers.

This file keeps the same scoring, threshold, confidence and cap, but takes a smaller minimal sample:
three matches that have a stereo depth in both frames give a 3D-3D fit (Kabsch with SVD, as in
interactive_math/robotics/12_icp_procrustes.py). Each hypothesis is still scored by the 2D reprojection error
in the current left image. The refinement is Levenberg-Marquardt on the reprojection error of all inliers.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from integrations.stereo_vo.numpy_vo.geometry import StereoCamera, hat, invert, make_pose, so3_exp

SAMPLE = 3


def ransac_iterations(inlier_ratio: float, sample: int, confidence: float, cap: int) -> int:
    """Samples needed so that one is all-inlier with probability `confidence`: log(1-p) / log(1-w^s).

    The rounding and the cap follow cv::RANSACUpdateNumIters (OpenCV ptsetreg.cpp:55-75).
    """
    w = min(max(inlier_ratio, 0.0), 1.0)
    num = math.log(max(1.0 - confidence, 1e-300))
    denom_arg = 1.0 - w**sample
    if denom_arg < 1e-300:
        return 0
    denom = math.log(denom_arg)
    if denom >= 0 or -num >= cap * (-denom):
        return cap
    return int(round(num / denom))


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotation R and shift t that minimise sum |R p + t - q|^2 (SVD with the reflection guard)."""
    mp, mq = P.mean(0), Q.mean(0)
    W = (Q - mq).T @ (P - mp)
    U, _, Vt = np.linalg.svd(W)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mq - R @ mp


def reprojection_sq(cam: StereoCamera, R: np.ndarray, t: np.ndarray, P: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Squared reprojection error in the left image of the points P moved by (R, t); inf behind the camera."""
    pc = P @ R.T + t
    with np.errstate(divide="ignore", invalid="ignore"):
        e = cam.project_left(pc) - uv
        out = (e * e).sum(1)
    return np.where(pc[:, 2] > 1e-6, out, np.inf)


def refine(cam: StereoCamera, R: np.ndarray, t: np.ndarray, P: np.ndarray, uv: np.ndarray,
           iterations: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Levenberg-Marquardt on sum |pi(R p + t) - u|^2 with a left perturbation (R, t) <- Exp(w) (R, t) + rho."""
    lam = 1e-3
    cost = float(np.sum(reprojection_sq(cam, R, t, P, uv)))
    for _ in range(iterations):
        pc = P @ R.T + t
        r = (cam.project_left(pc) - uv).reshape(-1)
        Jp = cam.left_jacobian(pc)                        # (n, 2, 3)
        J = np.concatenate([Jp @ -hat(pc), Jp], axis=2)    # d pc / d w = -[pc]x, d pc / d rho = I
        J = J.reshape(-1, 6)
        H, g = J.T @ J, J.T @ r
        improved = False
        for _ in range(8):
            delta = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            dR = so3_exp(delta[:3])
            R_new, t_new = dR @ R, dR @ t + delta[3:]
            new_cost = float(np.sum(reprojection_sq(cam, R_new, t_new, P, uv)))
            if new_cost < cost:
                R, t, cost, lam, improved = R_new, t_new, new_cost, max(lam / 10.0, 1e-9), True
                break
            lam *= 10.0
        if not improved or np.linalg.norm(delta) < 1e-10:
            break
    return R, t


@dataclass
class MotionEstimate:
    T_prev_curr: np.ndarray   # camera motion: the current camera pose in the previous camera frame
    inliers: np.ndarray       # indices into the input matches
    iterations: int


def estimate_motion(cam: StereoCamera, P_prev: np.ndarray, uv_curr: np.ndarray, Q_curr: np.ndarray,
                    threshold_px: float = 2.0, min_inliers: int = 30, confidence: float = 0.999, cap: int = 100,
                    rng: np.random.Generator | None = None) -> MotionEstimate | None:
    """RANSAC motion from previous-frame 3D points, their current pixels and (where known) their current 3D points.

    P_prev (n, 3): points in the previous left camera (metres). uv_curr (n, 2): their pixels now.
    Q_curr (n, 3): the same points in the current left camera from stereo; z = 0 where there is no depth.
    None when there are fewer than min_inliers matches or inliers (twin_vo pnp_motion.cpp:20 and :27).
    """
    rng = np.random.default_rng(0) if rng is None else rng
    n = len(P_prev)
    if n < min_inliers:
        return None
    both = np.flatnonzero(Q_curr[:, 2] > 0)
    if len(both) < SAMPLE:
        return None
    th2 = threshold_px * threshold_px
    best_count, best = -1, None
    niters, it = cap, 0
    while it < niters:
        it += 1
        idx = rng.choice(both, SAMPLE, replace=False)
        A = P_prev[idx]
        if np.linalg.norm(np.cross(A[1] - A[0], A[2] - A[0])) < 1e-6:   # collinear sample: no unique fit
            continue
        R, t = kabsch(A, Q_curr[idx])
        inl = reprojection_sq(cam, R, t, P_prev, uv_curr) <= th2
        count = int(inl.sum())
        if count > max(best_count, SAMPLE - 1):
            best_count, best = count, (R, t, inl)
            niters = min(niters, ransac_iterations(count / n, SAMPLE, confidence, cap))
    if best is None or best_count < min_inliers:
        return None
    R, t, inl = best
    R, t = refine(cam, R, t, P_prev[inl], uv_curr[inl])
    inl = reprojection_sq(cam, R, t, P_prev, uv_curr) <= th2
    if inl.sum() < min_inliers:
        return None
    T_curr_prev = make_pose(R, t)
    return MotionEstimate(invert(T_curr_prev), np.flatnonzero(inl), it)
