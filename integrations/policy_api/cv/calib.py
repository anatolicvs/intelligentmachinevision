# SPDX-License-Identifier: Apache-2.0
"""Camera calibration with Zhang's method on synthetic checkerboards with a known camera (ours).

    python -m integrations.policy_api.cv.calib sweep        # results/calib_sweep.json: views x pixel noise
    python -m integrations.policy_api.cv.calib images       # results/calib_images.json: rendered boards, detected corners
    python -m integrations.policy_api.cv.calib degenerate   # results/calib_degenerate.json: parallel, fronto, tilt

Each board view gives a homography H = K [r1 r2 t] from the board plane to the image. r1 and r2 are orthonormal,
so with B = K^-T K^-1 each view gives two linear equations in the six entries of B:

    h1^T B h2 = 0,    h1^T B h1 - h2^T B h2 = 0.

B has five degrees of freedom. Three views in general position fix it; two views fix it when the skew is zero
(OpenCV always assumes this). Views whose boards are parallel to each other give the same two equations again,
so they add no information. `zhang_closed_form` solves the linear system; cv2.calibrateCamera starts from the
same solution and then refines all parameters, distortion included, with Levenberg-Marquardt.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np

from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import common

SIZE = (1280, 720)
TRUTH = cam.Intrinsics(1100.0, 1100.0, 652.5, 352.7, (-0.12, 0.03, 0.0008, -0.0005, 0.0))
PATTERN = (9, 6)          # inner corners (columns, rows)
SQUARE = 0.04             # m


def board_points(pattern=PATTERN, square=SQUARE) -> np.ndarray:
    """Inner corners (N, 3) of the board in its own plane z = 0, centered on the board, row by row."""
    cols, rows = pattern
    xs, ys = np.meshgrid(np.arange(cols) * square, np.arange(rows) * square)
    p = np.stack([xs.ravel(), ys.ravel(), np.zeros(cols * rows)], 1)
    return p - np.array([(cols - 1) * square / 2, (rows - 1) * square / 2, 0.0])


def _axis_angle(axis, angle) -> np.ndarray:
    import cv2

    ax = np.asarray(axis, float)
    n = float(np.linalg.norm(ax))
    if n <= 1e-15 or angle == 0.0:
        return np.eye(3)
    return cv2.Rodrigues(ax / n * angle)[0]


def random_view(rng, intr=TRUTH, max_tilt_deg=45.0, dist=(0.45, 1.1), mode="general", fixed_r=None, margin=15,
                pattern=PATTERN, square=SQUARE):
    """A board pose (R, t) with all corners inside the image.

    mode "general": tilt about a random axis in the board plane, up to max_tilt_deg, plus an in-plane turn.
    mode "fronto": only the in-plane turn, so the board is parallel to the image plane.
    mode "parallel": the rotation fixed_r for every view; only the position changes.
    """
    obj = board_points(pattern, square)
    for _ in range(1000):
        if mode == "parallel":
            r = fixed_r
        else:
            spin = cam.rot_z(rng.uniform(-math.pi / 6, math.pi / 6))
            if mode == "fronto":
                r = spin
            else:
                phi = rng.uniform(0, 2 * math.pi)
                r = _axis_angle([math.cos(phi), math.sin(phi), 0.0], math.radians(rng.uniform(0, max_tilt_deg))) @ spin
        z = rng.uniform(*dist)
        u, v = rng.uniform(0.15, 0.85) * SIZE[0], rng.uniform(0.15, 0.85) * SIZE[1]
        t = z * np.linalg.inv(intr.K) @ np.array([u, v, 1.0])
        pc = obj @ r.T + t
        if np.any(pc[:, 2] <= 0.05):
            continue
        uv = cam.project(intr, pc)
        if uv[:, 0].min() > margin and uv[:, 1].min() > margin and uv[:, 0].max() < SIZE[0] - margin \
                and uv[:, 1].max() < SIZE[1] - margin:
            return r, t
    raise RuntimeError("no board pose fits the image")


def project_view(r, t, intr=TRUTH, noise_px=0.0, rng=None, pattern=PATTERN, square=SQUARE) -> np.ndarray:
    uv = cam.project(intr, board_points(pattern, square) @ r.T + t)
    if noise_px > 0:
        uv = uv + rng.normal(0.0, noise_px, uv.shape)
    return uv


# --------------------------------------------------------------------------------------------- rendering


_GRID: dict = {}


def _undistorted_grid(intr, size, s):
    """Normalized undistorted coordinates of every sub-pixel center, computed once per camera and kept."""
    key = (intr, tuple(size), s)
    if key not in _GRID:
        w, h = size
        us, vs = np.meshgrid((np.arange(w * s) + 0.5) / s - 0.5, (np.arange(h * s) + 0.5) / s - 0.5)
        xn, yn = cam.undistort((us - intr.cx) / intr.fx, (vs - intr.cy) / intr.fy, intr.dist, iters=10)
        _GRID[key] = (xn.astype(np.float32), yn.astype(np.float32))
    return _GRID[key]


def render_board(r, t, intr=TRUTH, size=SIZE, supersample=3, blur_px=0.6, noise_dn=2.0, rng=None,
                 pattern=PATTERN, square=SQUARE) -> np.ndarray:
    """Gray uint8 image of the board seen by the distorted camera.

    Each sub-pixel is undistorted to a ray, the ray meets the board plane by the inverse homography
    [r1 r2 t]^-1, and the board color at that point (black or white square, white border) is averaged.
    """
    import cv2

    w, h = size
    s = supersample
    cols, rows = pattern
    # Only the bounding box of the board (with its border) needs rays; the rest is background.
    gx0, gy0 = (cols - 1) * square / 2, (rows - 1) * square / 2
    rim = np.array([[x - gx0, y - gy0, 0.0] for x in np.linspace(-2 * square, (cols + 1) * square, 24)
                    for y in (-2 * square, (rows + 1) * square)] +
                   [[x - gx0, y - gy0, 0.0] for y in np.linspace(-2 * square, (rows + 1) * square, 24)
                    for x in (-2 * square, (cols + 1) * square)])
    uv = cam.project(intr, rim @ r.T + t)
    x0, y0 = max(int(uv[:, 0].min()) - 2, 0), max(int(uv[:, 1].min()) - 2, 0)
    x1, y1 = min(int(uv[:, 0].max()) + 3, w), min(int(uv[:, 1].max()) + 3, h)
    img = np.full((h, w), 110.0)
    if x1 > x0 and y1 > y0:
        xn, yn = _undistorted_grid(intr, size, s)
        xn, yn = xn[y0 * s:y1 * s, x0 * s:x1 * s], yn[y0 * s:y1 * s, x0 * s:x1 * s]
        hinv = np.linalg.inv(np.column_stack([r[:, 0], r[:, 1], t]))
        q = np.stack([xn, yn, np.ones_like(xn)], -1) @ hinv.T
        bx, by = q[..., 0] / q[..., 2], q[..., 1] / q[..., 2]
        # Board coordinates with the first inner corner at (0, 0): squares from -square to cols * square.
        gx, gy = bx + gx0, by + gy0
        inside = (gx > -square) & (gx < cols * square) & (gy > -square) & (gy < rows * square)
        border = (gx > -1.6 * square) & (gx < (cols + 0.6) * square) & (gy > -1.6 * square) & (gy < (rows + 0.6) * square)
        black = ((np.floor(gx / square) + np.floor(gy / square)) % 2 == 0) & inside
        patch = np.where(black, 25.0, np.where(border, 235.0, 110.0))
        img[y0:y1, x0:x1] = patch.reshape(y1 - y0, s, x1 - x0, s).mean(axis=(1, 3))
    if blur_px > 0:
        img = cv2.GaussianBlur(img, (0, 0), blur_px)
    if noise_dn > 0:
        img = img + (rng or np.random.default_rng(0)).normal(0.0, noise_dn, img.shape)
    return np.clip(np.round(img), 0, 255).astype(np.uint8)


def detect_corners(gray, truth_uv=None, pattern=PATTERN):
    """OpenCV corners with sub-pixel refinement, in the order of board_points (matched to truth_uv if given)."""
    import cv2

    ok, corners = cv2.findChessboardCorners(gray, pattern, cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE)
    if not ok:
        return None
    corners = cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 1e-3)).reshape(-1, 2).astype(float)
    if truth_uv is not None:
        # The board is point-symmetric, so OpenCV may list the corners from either end: keep the closer order.
        if np.linalg.norm(corners[::-1] - truth_uv) < np.linalg.norm(corners - truth_uv):
            corners = corners[::-1]
    return corners


# --------------------------------------------------------------------------------------------- Zhang, by hand


def normalize_points(p) -> tuple[np.ndarray, np.ndarray]:
    """Hartley normalization: move the centroid to 0 and scale the mean distance to sqrt(2)."""
    p = np.asarray(p, float)
    if p.ndim != 2 or p.shape[1] != 2 or p.shape[0] == 0 or not np.all(np.isfinite(p)):
        raise ValueError("normalize_points requires a finite (N, 2) array with N >= 1")
    c = p.mean(0)
    mean_dist = float(np.mean(np.linalg.norm(p - c, axis=1)))
    if not np.isfinite(mean_dist) or mean_dist <= 1e-12:
        raise ValueError("degenerate point set: zero spread")
    s = math.sqrt(2.0) / mean_dist
    t = np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])
    return (p - c) * s, t


def dlt_homography(src, dst) -> np.ndarray:
    """H with dst ~ H src from four or more point pairs: normalized direct linear transform (SVD)."""
    src_a = np.asarray(src, float)
    dst_a = np.asarray(dst, float)
    if src_a.ndim != 2 or dst_a.ndim != 2 or src_a.shape != dst_a.shape or src_a.shape[1] != 2 or len(src_a) < 4:
        raise ValueError("dlt_homography requires matched (N, 2) arrays with N >= 4")
    a, ta = normalize_points(src_a)
    b, tb = normalize_points(dst_a)
    rows = []
    for (x, y), (u, v) in zip(a, b):
        rows.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        rows.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    mat = np.asarray(rows, float)
    if not np.all(np.isfinite(mat)):
        raise ValueError("non-finite DLT system")
    hn = np.linalg.svd(mat)[2][-1].reshape(3, 3)
    hmat = np.linalg.inv(tb) @ hn @ ta
    norm = float(np.linalg.norm(hmat))
    if not np.all(np.isfinite(hmat)) or norm <= 1e-12:
        raise ValueError("degenerate homography")
    if abs(hmat[2, 2]) > 1e-12:
        return hmat / hmat[2, 2]
    return hmat / norm


def _v(hmat, i, j) -> np.ndarray:
    hi, hj = hmat[:, i], hmat[:, j]
    return np.array([hi[0] * hj[0], hi[0] * hj[1] + hi[1] * hj[0], hi[1] * hj[1],
                     hi[2] * hj[0] + hi[0] * hj[2], hi[2] * hj[1] + hi[1] * hj[2], hi[2] * hj[2]])


def zhang_system(homographies, zero_skew=False) -> np.ndarray:
    """The matrix V (2N x 6) of V b = 0, rows v12 and v11 - v22 of each view; one more row B12 = 0 if zero_skew."""
    rows = []
    for hmat in homographies:
        hmat = np.asarray(hmat, float)
        if hmat.shape != (3, 3) or not np.all(np.isfinite(hmat)):
            raise ValueError("each homography must be a finite 3x3 matrix")
        norm = float(np.linalg.norm(hmat))
        if norm <= 1e-12:
            raise ValueError("zero-norm homography")
        hmat = hmat / norm
        rows.append(_v(hmat, 0, 1))
        rows.append(_v(hmat, 0, 0) - _v(hmat, 1, 1))
    v = np.asarray(rows, float).reshape(-1, 6) if rows else np.zeros((0, 6), float)
    if zero_skew:
        scale = float(np.linalg.norm(v, axis=1).mean()) if v.shape[0] > 0 else 1.0
        if not np.isfinite(scale) or scale <= 1e-12:
            scale = 1.0
        v = np.vstack([v, scale * np.array([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])])
    return v


def zhang_closed_form(obj_list, img_list, zero_skew=False) -> dict:
    """Intrinsics from the closed form of Zhang (2000), appendix B, with no lens distortion in the model."""
    obj_list = list(obj_list)
    img_list = list(img_list)
    if len(obj_list) != len(img_list):
        return {"ok": False, "singular_values": [], "reason": "mismatched_views"}
    if len(obj_list) == 0:
        return {"ok": False, "singular_values": [], "reason": "no_views"}
    try:
        hs = []
        for o, i in zip(obj_list, img_list):
            o_arr = np.asarray(o, float)
            if o_arr.ndim != 2 or o_arr.shape[1] < 2:
                raise ValueError("object points must be (N, 2+) array")
            hs.append(dlt_homography(o_arr[:, :2], i))
        v = zhang_system(hs, zero_skew)
    except (ValueError, np.linalg.LinAlgError):
        return {"ok": False, "singular_values": [], "reason": "degenerate_homography"}
    if v.ndim != 2 or v.shape[0] == 0 or v.shape[1] != 6 or not np.all(np.isfinite(v)):
        return {"ok": False, "singular_values": [], "reason": "invalid_system"}
    try:
        _, sv, vt = np.linalg.svd(v)
    except np.linalg.LinAlgError:
        return {"ok": False, "singular_values": [], "reason": "svd_failed"}
    out = {"singular_values": sv.tolist()}
    if v.shape[0] < 5:
        out.update(ok=False, reason="underdetermined")
        return out
    if sv[0] <= 1e-15 or sv[4] / sv[0] < 1e-12:
        out.update(ok=False, reason="rank_deficient")
        return out
    b = vt[-1]
    if b[0] < 0:
        b = -b
    b11, b12, b22, b13, b23, b33 = (float(x) for x in b)
    den = b11 * b22 - b12 * b12
    if abs(b11) <= 1e-15 or abs(den) <= 1e-15:
        out.update(ok=False, reason="not_positive_definite")
        return out
    with np.errstate(all="ignore"):
        v0 = (b12 * b13 - b11 * b23) / den
        lam = b33 - (b13 * b13 + v0 * (b12 * b13 - b11 * b23)) / b11
        a2 = lam / b11
        b2 = lam * b11 / den
    if not (np.isfinite(v0) and np.isfinite(lam) and abs(lam) > 1e-15 and np.isfinite(a2) and np.isfinite(b2)
            and a2 > 0 and b2 > 0):
        out.update(ok=False, reason="not_positive_definite")    # B is not positive definite: no real camera fits
        return out
    alpha = math.sqrt(a2)
    beta = math.sqrt(b2)
    gamma = -b12 * alpha * alpha * beta / lam
    u0 = gamma * v0 / beta - b13 * alpha * alpha / lam
    if not all(math.isfinite(val) for val in (alpha, beta, gamma, u0, v0)):
        out.update(ok=False, reason="non_finite_intrinsics")
        return out
    out.update(fx=alpha, fy=beta, cx=u0, cy=v0, skew=gamma, ok=True)
    return out


# --------------------------------------------------------------------------------------------- OpenCV


def calibrate(obj_list, img_list, flags=None) -> dict:
    """cv2.calibrateCamera with the model of the truth camera: k1, k2, p1, p2 free, k3 fixed at 0."""
    import cv2

    if flags is None:
        flags = cv2.CALIB_FIX_K3
    obj = [o.astype(np.float32) for o in obj_list]
    img = [i.astype(np.float32).reshape(-1, 1, 2) for i in img_list]
    try:
        rms, k, d, rvecs, tvecs = cv2.calibrateCamera(obj, img, SIZE, None, None, flags=flags,
                                                       criteria=(cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS,
                                                                 100, 1e-12))
    except cv2.error as e:
        return {"ok": False, "error": str(e).splitlines()[-1][:200]}
    d = d.ravel()
    return {"ok": True, "rms_px": float(rms), "fx": float(k[0, 0]), "fy": float(k[1, 1]), "cx": float(k[0, 2]),
            "cy": float(k[1, 2]), "k1": float(d[0]), "k2": float(d[1]), "p1": float(d[2]), "p2": float(d[3]),
            "K": k, "dist": d}


def heldout_rms(res, views, noise_px, rng) -> float:
    """Reprojection RMS on views that calibration never saw: solvePnP with the estimated camera, then project."""
    import cv2

    obj = board_points()
    errs = []
    for r, t in views:
        uv = project_view(r, t, noise_px=noise_px, rng=rng)
        try:
            ok, rv, tv = cv2.solvePnP(obj, uv, res["K"], res["dist"], flags=cv2.SOLVEPNP_ITERATIVE)
        except cv2.error:
            continue
        if not ok:
            continue
        pr, _ = cv2.projectPoints(obj, rv, tv, res["K"], res["dist"])
        errs.append(np.sum((pr[:, 0] - uv) ** 2, axis=1))
    if not errs:
        return float("nan")
    return float(np.sqrt(np.mean(np.concatenate(errs))))


def ray_error_px(res, intr=TRUTH, grid=(32, 18)) -> float:
    """RMS difference, in pixels of the true focal length, of the rays of a pixel grid: estimate against truth.

    This is the error that reaches the ground map: a ray error of e px is an angle of e / f rad.
    """
    us, vs = np.meshgrid(np.linspace(20, SIZE[0] - 20, grid[0]), np.linspace(20, SIZE[1] - 20, grid[1]))
    est = cam.Intrinsics(res["fx"], res["fy"], res["cx"], res["cy"], tuple(res["dist"]))
    a = cam.pixel_to_ray(intr, us.ravel(), vs.ravel())
    b = cam.pixel_to_ray(est, us.ravel(), vs.ravel())
    return float(np.sqrt(np.mean(np.sum((a[:, :2] - b[:, :2]) ** 2, 1))) * intr.fx)


def errors(res) -> dict:
    t = TRUTH
    return {"fx": res["fx"] - t.fx, "fy": res["fy"] - t.fy, "cx": res["cx"] - t.cx, "cy": res["cy"] - t.cy,
            "k1": res["k1"] - t.dist[0], "k2": res["k2"] - t.dist[1]}


def _one_run(args) -> dict:
    n_views, noise, seed = args
    import cv2

    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    views = [random_view(rng) for _ in range(n_views)]
    test = [random_view(rng) for _ in range(10)]
    obj = [board_points()] * n_views
    img = [project_view(r, t, noise_px=noise, rng=rng) for r, t in views]
    res = calibrate(obj, img)
    out = {"views": n_views, "noise_px": noise, "seed": seed, "ok": res["ok"]}
    if res["ok"]:
        out.update(rms_px=res["rms_px"], err=errors(res), heldout_rms_px=heldout_rms(res, test, noise, rng),
                   ray_err_px=ray_error_px(res))
    zero_skew = n_views == 2
    if n_views >= 2:
        z = zhang_closed_form(obj, img, zero_skew=zero_skew)
        if z["ok"]:
            out["closed_form_err"] = {"fx": z["fx"] - TRUTH.fx, "fy": z["fy"] - TRUTH.fy,
                                      "cx": z["cx"] - TRUTH.cx, "cy": z["cy"] - TRUTH.cy}
    return out


def summarize(runs, keys=("fx", "fy", "cx", "cy", "k1", "k2")) -> dict:
    ok = [r for r in runs if r.get("ok") and "err" in r]
    out = {"runs": len(runs), "failed": len(runs) - len(ok)}
    if not ok:
        return out
    for k in keys:
        e = np.abs([r["err"][k] for r in ok])
        out[f"{k}_abs_err"] = common.quantiles(e)
    for k in ("rms_px", "heldout_rms_px", "ray_err_px"):
        vals = [r[k] for r in ok if k in r]
        if vals:
            out[k] = common.quantiles(vals)
    cf = [r["closed_form_err"]["fx"] for r in runs if "closed_form_err" in r]
    if cf:
        out["closed_form_fx_abs_err"] = common.quantiles(np.abs(cf))
    return out


def sweep(views=(1, 2, 3, 4, 5, 7, 10, 15, 20, 30), noises=(0.0, 0.1, 0.25, 0.5, 1.0, 2.0), seeds=25,
          workers=16) -> dict:
    t0 = time.time()
    jobs = [(n, s, 1000 * n + seed) for n in views for s in noises for seed in range(seeds)]
    runs = common.pool_map(_one_run, jobs, workers)
    cells = []
    for n in views:
        for s in noises:
            sub = [r for r in runs if r["views"] == n and r["noise_px"] == s]
            cells.append({"views": n, "noise_px": s, **summarize(sub)})
    return {"truth": common.intr_dict(TRUTH), "image": list(SIZE), "pattern": list(PATTERN), "square_m": SQUARE,
            "model": "k1 k2 p1 p2 free, k3 fixed at 0 (cv2.CALIB_FIX_K3)", "seeds": seeds,
            "test_views": 10, "cells": cells, "seconds": round(time.time() - t0, 1), **common.provenance()}


# --------------------------------------------------------------------------------------------- images


def _image_run(args) -> dict:
    n_views, seed = args
    import cv2

    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    views = [random_view(rng) for _ in range(n_views)]
    obj, img, det_err, missed = [], [], [], 0
    for r, t in views:
        truth = project_view(r, t)
        corners = detect_corners(render_board(r, t, rng=rng), truth)
        if corners is None:
            missed += 1
            continue
        det_err.append(np.linalg.norm(corners - truth, axis=1))
        obj.append(board_points())
        img.append(corners)
    out = {"views": n_views, "seed": seed, "missed": missed}
    if len(img) >= 2:
        res = calibrate(obj, img)
        if res["ok"]:
            out.update(ok=True, rms_px=res["rms_px"], err=errors(res), ray_err_px=ray_error_px(res))
    if det_err:
        out["corner_err_px"] = np.concatenate(det_err).tolist()
    return out


def images(views=(3, 5, 10, 20), seeds=10, workers=16) -> dict:
    t0 = time.time()
    runs = common.pool_map(_image_run, [(n, 50_000 + 100 * n + s) for n in views for s in range(seeds)], workers)
    cells = []
    all_err = []
    for n in views:
        sub = [r for r in runs if r["views"] == n]
        errs = np.concatenate([r.get("corner_err_px", []) for r in sub])
        all_err.append(errs)
        oks = [r for r in sub if r.get("ok")]
        cell = {"views": n, "runs": len(sub), "boards_missed": int(sum(r["missed"] for r in sub)),
                "corner_err_px": common.quantiles(errs),
                "corner_err_rms_px": float(np.sqrt(np.mean(errs ** 2)))}
        if oks:
            for k in ("fx", "fy", "cx", "cy", "k1", "k2"):
                cell[f"{k}_abs_err"] = common.quantiles(np.abs([r["err"][k] for r in oks]))
            cell["rms_px"] = common.quantiles([r["rms_px"] for r in oks])
            cell["ray_err_px"] = common.quantiles([r["ray_err_px"] for r in oks])
        cells.append(cell)
    e = np.concatenate(all_err)
    return {"truth": common.intr_dict(TRUTH), "render": {"supersample": 3, "blur_px": 0.6, "noise_dn": 2.0},
            "detector": "cv2.findChessboardCorners + cv2.cornerSubPix (5 x 5 half window)",
            "corner_err_rms_px_all": float(np.sqrt(np.mean(e ** 2))), "cells": cells,
            "seconds": round(time.time() - t0, 1), **common.provenance()}


# --------------------------------------------------------------------------------------------- degenerate sets


def _degenerate_run(args) -> dict:
    mode, tilt, n_views, noise, seed = args
    import cv2

    cv2.setNumThreads(1)
    rng = np.random.default_rng(seed)
    fixed = _axis_angle([1.0, 0.4, 0.0], math.radians(30.0))
    views = [random_view(rng, mode=mode, fixed_r=fixed, max_tilt_deg=tilt) for _ in range(n_views)]
    obj = [board_points()] * n_views
    img = [project_view(r, t, noise_px=noise, rng=rng) for r, t in views]
    pinhole = cam.Intrinsics(TRUTH.fx, TRUTH.fy, TRUTH.cx, TRUTH.cy)
    exact = [project_view(r, t, intr=pinhole) for r, t in views]
    z = zhang_closed_form(obj, exact)               # noise-free: the rank of V shows the information content
    sv = np.asarray(z["singular_values"])
    out = {"mode": mode, "tilt_deg": tilt, "views": n_views, "noise_px": noise, "seed": seed,
           "v_singular_values_noise_free": (sv / sv[0]).tolist()}
    res = calibrate(obj, img)
    out["ok"] = res["ok"]
    if res["ok"]:
        out.update(err=errors(res), rms_px=res["rms_px"], ray_err_px=ray_error_px(res))
    return out


def degenerate(seeds=25, workers=16) -> dict:
    t0 = time.time()
    jobs = []
    for mode in ("general", "parallel", "fronto"):
        jobs += [(mode, 45.0, 10, 0.5, 70_000 + s) for s in range(seeds)]
    for tilt in (0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0):
        jobs += [("general", tilt, 10, 0.5, 80_000 + s) for s in range(seeds)]
    runs = common.pool_map(_degenerate_run, jobs, workers)
    out = {"truth": common.intr_dict(TRUTH), "views": 10, "noise_px": 0.5, "seeds": seeds, "sets": [],
           "tilt_sweep": []}
    for mode in ("general", "parallel", "fronto"):
        sub = [r for r in runs if r["mode"] == mode and r["seed"] < 80_000]
        sv = np.median([r["v_singular_values_noise_free"] for r in sub], axis=0)
        out["sets"].append({"mode": mode, "v_singular_values_rel_median": sv.tolist(),
                            "v_rank_at_1e-9": int(np.sum(sv > 1e-9)), **summarize(sub)})
    for tilt in (0.0, 5.0, 10.0, 20.0, 30.0, 45.0, 60.0):
        sub = [r for r in runs if r["tilt_deg"] == tilt and r["seed"] >= 80_000]
        out["tilt_sweep"].append({"max_tilt_deg": tilt, **summarize(sub)})
    out["seconds"] = round(time.time() - t0, 1)
    out.update(common.provenance())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("sweep", "images", "degenerate"))
    ap.add_argument("--seeds", type=int)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    fn = {"sweep": sweep, "images": images, "degenerate": degenerate}[args.what]
    kw = {"workers": args.workers}
    if args.seeds:
        kw["seeds"] = args.seeds
    res = fn(**kw)
    path = common.write_result(f"calib_{args.what}.json", res)
    print(f"[calib] wrote {path} in {res['seconds']} s")


if __name__ == "__main__":
    main()
