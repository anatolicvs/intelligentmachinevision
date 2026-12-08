"""Gravity, scale and origin of a COLMAP scene in the course frame (z up, metres).

COLMAP gives poses up to a similarity: no gravity, no metric scale. This module finds
X_course = s * R_a @ X_colmap + t_a in four steps:

1. Up guess: the mean "up" axis of all capture cameras. People hold a camera upright, so the
   image up axis (-y of an OpenCV camera, in the world) points against gravity on average.
2. Floor: RANSAC planes over the sparse points whose normal lies within max_tilt_deg of the up guess
   and that lie below the median camera; the plane with the most inliers wins; a least-squares fit
   on its inliers refines it. Its normal, turned toward the cameras, is the new z axis.
3. Scale: s = camera_height_m / median camera height above that floor (in COLMAP units).
   camera_height_m is an assumption of the capture (a hand-held camera near eye level). A capture
   with metric depth (ViPE, prepare_vipe.py) replaces this assumption: camera_height_m=None keeps s = 1.
4. Origin: the floor point below the mean camera centre. The x axis: the horizontal part of the
   mean view direction, so +x of the course looks into the scene.
"""

from __future__ import annotations

import numpy as np


def fit_plane(P: np.ndarray) -> tuple[np.ndarray, float]:
    """Least-squares plane n . x + d = 0 through points P (n, 3); |n| = 1."""
    c = P.mean(axis=0)
    _, _, vt = np.linalg.svd(P - c, full_matrices=False)
    n = vt[-1]
    return n, -float(n @ c)


def ransac_floor(points: np.ndarray, up: np.ndarray, below: float, thresh: float, iters: int = 2000,
                 max_tilt_deg: float = 20.0, seed: int = 0) -> tuple[np.ndarray, float, np.ndarray]:
    """Plane with the most inliers among planes nearly normal to up and below the height `below` along up."""
    rng = np.random.default_rng(seed)
    cand = points[points @ up < below]
    best, best_n, best_d = None, None, None
    cos_max = np.cos(np.radians(max_tilt_deg))
    for _ in range(iters):
        s = cand[rng.choice(len(cand), 3, replace=False)]
        n = np.cross(s[1] - s[0], s[2] - s[0])
        norm = np.linalg.norm(n)
        if norm < 1e-12:
            continue
        n /= norm
        if n @ up < 0:
            n = -n
        if n @ up < cos_max:
            continue
        d = -float(n @ s[0])
        inl = np.abs(points @ n + d) < thresh
        if best is None or inl.sum() > best.sum():
            best, best_n, best_d = inl, n, d
    if best is None:
        raise RuntimeError("no floor plane found")
    n, d = fit_plane(points[best])
    if n @ up < 0:
        n, d = -n, -d
    return n, d, best


def align_scene(R_wc: np.ndarray, t_wc: np.ndarray, points: np.ndarray, camera_height_m: float | None = 1.5,
                thresh_frac: float = 0.01, seed: int = 0) -> dict:
    """Similarity (s, R_a, t_a) from COLMAP to the course frame, plus diagnostics.

    R_wc, t_wc: world-to-camera poses (n, 3, 3), (n, 3) in OpenCV axes. points: sparse points (m, 3).
    camera_height_m: assumed median camera height (m); None for a metric capture (s = 1).
    thresh_frac: RANSAC inlier distance as a fraction of the scene extent (90th percentile radius of the cameras).
    """
    C = -np.einsum("nji,nj->ni", R_wc, t_wc)  # camera centres
    up_cams = -R_wc[:, 1, :]  # world direction of the image up axis (-y_cam)
    up0 = up_cams.mean(axis=0)
    up0 /= np.linalg.norm(up0)
    extent = float(np.percentile(np.linalg.norm(C - C.mean(0), axis=1), 90))
    below = float(np.median(C @ up0))
    n, d, inl = ransac_floor(points, up0, below, thresh_frac * extent, seed=seed)
    heights = C @ n + d  # camera heights above the floor, COLMAP units
    s = 1.0 if camera_height_m is None else camera_height_m / float(np.median(heights))
    z = n
    view = R_wc[:, 2, :].mean(axis=0)  # mean optical axis (+z_cam) in the world
    x = view - (view @ z) * z
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    R_a = np.stack([x, y, z])  # rows: course axes in COLMAP coordinates -> R_a @ X maps COLMAP to course
    c0 = C.mean(axis=0)
    origin = c0 - (c0 @ n + d) * n  # floor point below the mean camera
    t_a = -s * R_a @ origin
    tilt = float(np.degrees(np.arccos(np.clip(up0 @ n, -1, 1))))
    return {
        "s": s,
        "R_a": R_a,
        "t_a": t_a,
        "floor_inliers": int(inl.sum()),
        "points": int(len(points)),
        "up_guess_vs_floor_deg": tilt,
        "camera_height_colmap_median": float(np.median(heights)),
        "camera_height_m_assumed": camera_height_m,
        "camera_height_m_median": float(np.median(heights)) * s,
        "camera_height_m_p10_p90": [float(np.percentile(heights, 10) * s), float(np.percentile(heights, 90) * s)],
        "camera_radius_m_p90": extent * s,
    }


def to_course(al: dict, X: np.ndarray) -> np.ndarray:
    return al["s"] * (np.asarray(X) @ al["R_a"].T) + al["t_a"]
