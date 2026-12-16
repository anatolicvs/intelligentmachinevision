# SPDX-License-Identifier: Apache-2.0
"""Point matching between two frames and the two-view geometry it gives (ours).

    python -m integrations.policy_api.cv.matching synthetic --methods orb sift     # results/matching_synthetic*.json
    python -m integrations.policy_api.cv.matching video --methods orb sift         # results/matching_video*.json

A matcher turns two images into point pairs (x1, x2). RANSAC then fits one model to the pairs and calls the
pairs that agree inliers:

    homography     x2 ~ H x1                 one plane, or a camera that only rotates (H = K R K^-1)
    essential      x2n^T E x1n = 0           any static scene, E = [t]x R, xn = K^-1 x (normalized)

cv2.recoverPose splits E into the rotation R and the direction of t (the scale of t is lost in one camera).
On the synthetic site every pixel has a true depth and every frame a true pose, so each match and each pose
has a measured error.
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import common

METHODS = ("orb", "sift", "disk_lightglue", "loftr")


# --------------------------------------------------------------------------------------------- matchers


def _gray(rgb):
    import cv2

    return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb


def opencv_match(rgb1, rgb2, method: str = "sift", ratio: float = 0.8, max_kp: int = 4000, mask1=None,
                 mask2=None) -> dict:
    """ORB or SIFT keypoints, brute-force nearest two neighbours, Lowe's ratio test (ratio >= 1 keeps all)."""
    import cv2

    if method == "orb":
        det, norm = cv2.ORB_create(nfeatures=max_kp), cv2.NORM_HAMMING
    elif method == "sift":
        det, norm = cv2.SIFT_create(nfeatures=max_kp), cv2.NORM_L2
    else:
        raise ValueError(f"unsupported OpenCV matcher: {method}")
    m1 = None if mask1 is None else np.asarray(mask1, np.uint8) * 255
    m2 = None if mask2 is None else np.asarray(mask2, np.uint8) * 255
    t0 = time.perf_counter()
    k1, d1 = det.detectAndCompute(_gray(rgb1), m1)
    k2, d2 = det.detectAndCompute(_gray(rgb2), m2)
    t1 = time.perf_counter()
    good = []
    if d1 is not None and d2 is not None and len(k1) >= 2 and len(k2) >= 2 and ratio > 0.0:
        for pair in cv2.BFMatcher(norm).knnMatch(d1, d2, k=2):
            if len(pair) == 2 and (ratio >= 1.0 or pair[0].distance < ratio * pair[1].distance):
                good.append(pair[0])
            elif len(pair) == 1 and ratio >= 1.0:
                good.append(pair[0])
    t2 = time.perf_counter()
    p1 = np.array([k1[m.queryIdx].pt for m in good], float).reshape(-1, 2)
    p2 = np.array([k2[m.trainIdx].pt for m in good], float).reshape(-1, 2)
    return {"pts1": p1, "pts2": p2, "n_kp1": len(k1), "n_kp2": len(k2), "t_detect_s": t1 - t0,
            "t_match_s": t2 - t1}


def match_pair(rgb1, rgb2, method: str = "sift", ratio: float = 0.8, mask1=None, mask2=None,
               max_kp: int = 4000) -> dict:
    """Point pairs of two RGB images. mask: True where features may lie (for example: not on a moving machine)."""
    if method in ("orb", "sift"):
        return opencv_match(rgb1, rgb2, method, ratio, max_kp, mask1, mask2)
    from integrations.policy_api.cv import learned

    if method == "disk_lightglue":
        return learned.disk_lightglue(rgb1, rgb2, max_kp, mask1, mask2)
    if method == "loftr":
        return learned.loftr(rgb1, rgb2, mask1=mask1, mask2=mask2)
    raise ValueError(method)


# --------------------------------------------------------------------------------------------- geometry


def _has_2d_spread(pts: np.ndarray, tol: float = 1e-7) -> bool:
    """True when points span two dimensions (not coincident and not collinear along a 1-D strip)."""
    if len(pts) < 3:
        return False
    centered = pts - pts.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(centered, compute_uv=False)
    return bool(len(sv) >= 2 and sv[0] > tol and sv[1] > tol * max(1.0, sv[0]))


def _best_essential_pose(emat: np.ndarray, p1: np.ndarray, p2: np.ndarray, K: np.ndarray, em: np.ndarray):
    """Test each 3 x 3 essential-matrix candidate with cv2.recoverPose and keep the best cheirality count."""
    import cv2

    if emat is None or emat.ndim != 2 or emat.shape[1] != 3 or emat.shape[0] < 3 or emat.shape[0] % 3 != 0:
        return None
    best = None
    for idx in range(0, emat.shape[0], 3):
        cand = emat[idx:idx + 3]
        if not np.all(np.isfinite(cand)) or np.linalg.norm(cand) <= 1e-12:
            continue
        try:
            _, r, t, pm = cv2.recoverPose(cand, p1, p2, K, mask=em.copy())
        except cv2.error:
            continue
        t_vec = t.ravel().astype(float)
        t_norm = float(np.linalg.norm(t_vec))
        if not (np.all(np.isfinite(r)) and np.all(np.isfinite(t_vec)) and t_norm > 1e-12):
            continue
        pose_inliers = int((pm.ravel() > 0).sum()) if pm is not None else 0
        if best is None or pose_inliers > best[2]:
            best = (r.astype(float), t_vec / t_norm, pose_inliers)
    return best


def two_view(p1, p2, K, ransac_px: float = 1.0, estimator: str = "ransac", seed: int = 0) -> dict:
    """RANSAC homography and essential matrix of point pairs; the pose (R, unit t) from the essential matrix."""
    import cv2

    if estimator not in ("ransac", "magsac"):
        raise ValueError(f"unsupported estimator: {estimator}")
    if ransac_px <= 0:
        raise ValueError("ransac_px must be positive")
    cv2.setRNGSeed(seed)
    flag = {"ransac": cv2.RANSAC, "magsac": cv2.USAC_MAGSAC}[estimator]
    p1_arr = np.asarray(p1, dtype=np.float64).reshape(-1, 2)
    p2_arr = np.asarray(p2, dtype=np.float64).reshape(-1, 2)
    if len(p1_arr) != len(p2_arr):
        raise ValueError("p1 and p2 must have the same number of points")
    K_arr = np.asarray(K, dtype=np.float64)
    n = len(p1_arr)
    finite = np.all(np.isfinite(p1_arr), axis=1) & np.all(np.isfinite(p2_arr), axis=1)
    idx_valid = np.flatnonzero(finite)
    p1_v, p2_v = np.ascontiguousarray(p1_arr[idx_valid]), np.ascontiguousarray(p2_arr[idx_valid])
    n_valid = len(p1_v)
    out = {"n_matches": n, "n_valid": n_valid, "h_inliers": 0, "e_inliers": 0,
           "h_inlier_ratio": 0.0, "e_inlier_ratio": 0.0, "H": None, "R": None, "t": None,
           "pose_inliers": 0, "t_ransac_h_s": 0.0, "t_ransac_e_s": 0.0}
    if n_valid < 4 or not (_has_2d_spread(p1_v) and _has_2d_spread(p2_v)):
        return out
    t0 = time.perf_counter()
    hmat, hm = None, None
    try:
        hmat, hm = cv2.findHomography(p1_v, p2_v, flag, ransac_px, maxIters=5000, confidence=0.999)
    except cv2.error:
        hmat, hm = None, None
    t1 = time.perf_counter()
    emat, em = None, None
    if n_valid >= 5:
        try:
            emat, em = cv2.findEssentialMat(p1_v, p2_v, K_arr, flag, 0.999, ransac_px, 5000)
        except cv2.error:
            emat, em = None, None
    t2 = time.perf_counter()
    out["t_ransac_h_s"], out["t_ransac_e_s"] = t1 - t0, t2 - t1
    if hmat is not None and hmat.shape == (3, 3) and np.all(np.isfinite(hmat)) and hm is not None:
        hm_valid = hm.ravel() > 0
        h_mask = np.zeros(n, dtype=bool)
        h_mask[idx_valid] = hm_valid
        out["H"] = hmat
        out["h_inliers"] = int(h_mask.sum())
        out["h_mask"] = h_mask
    if emat is not None and em is not None:
        em_u8 = (em.ravel() > 0).astype(np.uint8).reshape(-1, 1)
        pose = _best_essential_pose(emat, p1_v, p2_v, K_arr, em_u8)
        if pose is not None:
            r, t_unit, pose_inliers = pose
            e_mask = np.zeros(n, dtype=bool)
            e_mask[idx_valid] = em.ravel() > 0
            out.update(R=r, t=t_unit, e_inliers=int(e_mask.sum()), e_mask=e_mask, pose_inliers=pose_inliers)
    if n > 0:
        out["h_inlier_ratio"] = out["h_inliers"] / n
        out["e_inlier_ratio"] = out["e_inliers"] / n
    return out


def pose_errors(r_est, t_est, r_gt, t_gt) -> dict:
    """Rotation error (deg) and the angle between the estimated and the true translation directions (deg)."""
    rot_ok = r_est is not None and np.all(np.isfinite(r_est))
    out = {"rot_err_deg": cam.rotation_angle_deg(r_est @ r_gt.T) if rot_ok else None}
    t_gt_norm = float(np.linalg.norm(t_gt)) if t_gt is not None else 0.0
    if t_est is not None and np.all(np.isfinite(t_est)) and t_gt_norm > 1e-9:
        t_est_norm = float(np.linalg.norm(t_est))
        if t_est_norm > 1e-12:
            c = float(np.dot(t_est / t_est_norm, t_gt / t_gt_norm))
            out["t_dir_err_deg"] = math.degrees(math.acos(max(-1.0, min(1.0, c))))
        else:
            out["t_dir_err_deg"] = None
    else:
        out["t_dir_err_deg"] = None
    return out


def true_flow(p1, depth1, t_wc1, t_wc2, intr, moving_mask1=None, moving_shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    """True position in image 2 of each pixel p1 of image 1, from the depth of image 1 and both poses.

    Points on the moving box (moving_mask1) move by moving_shift (world, m) between the frames.
    Occlusion is not checked; a pixel of the sky has no true position (NaN).
    """
    h, w = depth1.shape
    u = np.clip(np.round(p1[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(p1[:, 1]).astype(int), 0, h - 1)
    z = depth1[v, u].astype(float)
    ray = cam.pixel_to_ray(intr, p1[:, 0], p1[:, 1])
    pw = cam.apply(t_wc1, ray * z[:, None])
    if moving_mask1 is not None:
        on = moving_mask1[v, u].astype(bool)
        pw[on] += np.asarray(moving_shift, float)
    uv = cam.world_to_pixel(intr, t_wc2, pw)
    uv[z > 1e5] = np.nan
    return uv


def correct_fraction(p1, p2, truth2, tol_px: float = 3.0) -> float | None:
    if len(p1) == 0:
        return None
    err = np.linalg.norm(p2 - truth2, axis=1)
    return float(np.mean(np.nan_to_num(err, nan=1e9) < tol_px))


def evaluate_pair(rgb1, rgb2, K, method="sift", ratio=0.8, ransac_px=1.0, estimator="ransac", mask1=None,
                  mask2=None, gt=None) -> dict:
    """One frame pair: matching, RANSAC, pose, and (with gt) match precision and pose errors.

    gt: {"R": R21, "t": t21, "truth2": true positions in image 2 of the matched points (function of pts1)}.
    """
    m = match_pair(rgb1, rgb2, method, ratio, mask1, mask2)
    g = two_view(m["pts1"], m["pts2"], K, ransac_px, estimator)
    row = {"method": method, "n_kp": (m["n_kp1"] + m["n_kp2"]) / 2, "n_matches": g["n_matches"],
           "h_inliers": g["h_inliers"], "e_inliers": g["e_inliers"], "h_inlier_ratio": g.get("h_inlier_ratio"),
           "e_inlier_ratio": g.get("e_inlier_ratio"), "t_detect_s": m["t_detect_s"], "t_match_s": m["t_match_s"],
           "t_ransac_s": g.get("t_ransac_h_s", 0.0) + g.get("t_ransac_e_s", 0.0)}
    row["t_total_s"] = row["t_detect_s"] + row["t_match_s"] + row["t_ransac_s"]
    if g["R"] is not None:
        row["rot_deg_est"] = cam.rotation_angle_deg(g["R"])
    if gt is not None and g["n_matches"] > 0:
        truth2 = gt["flow"](m["pts1"])
        row["match_precision"] = correct_fraction(m["pts1"], m["pts2"], truth2)
        if "e_mask" in g and g["e_mask"].any():
            em = g["e_mask"]
            row["e_inlier_precision"] = correct_fraction(m["pts1"][em], m["pts2"][em], truth2[em])
        if "h_mask" in g and gt.get("moving_mask1") is not None:
            hm = g["h_mask"]
            u = np.clip(m["pts1"][hm, 0].astype(int), 0, rgb1.shape[1] - 1)
            v = np.clip(m["pts1"][hm, 1].astype(int), 0, rgb1.shape[0] - 1)
            row["h_inliers_on_moving"] = float(gt["moving_mask1"][v, u].mean()) if hm.any() else None
        row.update(pose_errors(g["R"], g["t"], gt["R"], gt["t"]))
    elif gt is not None:
        row.update(pose_errors(g["R"], g["t"], gt["R"], gt["t"]))
    return row


# --------------------------------------------------------------------------------------------- synthetic


CONDITIONS = {
    "clean": {},
    "haze_0.03": {"haze": 0.03},
    "haze_0.08": {"haze": 0.08},
    "dust_0.4": {"dust": 0.4},
    "dust_0.7": {"dust": 0.7},
    "contrast_0.3": {"contrast": 0.3},
    "contrast_0.1": {"contrast": 0.1},
    "moving_box": {"moving": True},
}
MOVER = {"lo": (9.0, -1.5, 0.0), "hi": (15.0, 2.5, 3.2), "speed": (0.0, 0.25, 0.0)}   # m per frame, toward +y


def synthetic_pairs(starts=range(0, 64, 8), gaps=(1, 3, 10, 30)) -> list[tuple[int, int]]:
    return [(s, s + g) for g in gaps for s in starts]


def _render_frames(condition: str, frames, workers: int) -> dict:
    """Render (and cache as .npz) the frames of one condition of the synthetic sequence."""
    from integrations.policy_api.cv import scene

    out_dir = common.DATA / "synthetic" / condition
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [k for k in sorted(set(frames)) if not (out_dir / f"{k:03d}.npz").exists()]
    common.pool_map(_render_one, [(condition, k) for k in todo], workers)
    return {k: dict(np.load(out_dir / f"{k:03d}.npz")) for k in sorted(set(frames))}


def _render_one(args):
    import cv2

    from integrations.policy_api.cv import scene

    cv2.setNumThreads(1)
    condition, k = args
    spec = CONDITIONS[condition]
    sc = _scene_cache(spec.get("contrast", 1.0))
    poses = scene.trajectory(k + 1)
    kw = {"haze": spec.get("haze", 0.0), "dust": spec.get("dust", 0.0), "dust_seed": k, "rng": np.random.default_rng(k)}
    if spec.get("moving"):
        b = scene.Box(MOVER["lo"], MOVER["hi"], (1.0, 0.8, 0.2))
        kw["moving"] = {"box": b, "offset": (MOVER["speed"][0] * k, MOVER["speed"][1] * k)}
    img, depth, mask = sc.render(poses[k], **kw)
    np.savez_compressed(common.DATA / "synthetic" / condition / f"{k:03d}.npz", img=img, depth=depth, mask=mask)


_SCENES: dict = {}


def _scene_cache(contrast):
    from integrations.policy_api.cv import scene

    if contrast not in _SCENES:
        _SCENES[contrast] = scene.Scene(scene.default_boxes(), seed=0, contrast=contrast)
    return _SCENES[contrast]


def _eval_synthetic_pair(args) -> dict:
    import cv2

    from integrations.policy_api.cv import scene

    cv2.setNumThreads(1)
    condition, a, b, method, ratio, ransac_px, estimator, use_mask = args
    out_dir = common.DATA / "synthetic" / condition
    fa = dict(np.load(out_dir / f"{a:03d}.npz"))
    fb = dict(np.load(out_dir / f"{b:03d}.npz"))
    poses = scene.trajectory(max(a, b) + 1)
    K = scene.INTR.K
    r21, t21 = scene.relative_pose(poses[a], poses[b])
    moving = CONDITIONS[condition].get("moving", False)
    shift = (MOVER["speed"][0] * (b - a), MOVER["speed"][1] * (b - a), 0.0)
    flow = (lambda p: true_flow(
        p, fa["depth"], poses[a], poses[b], scene.INTR, fa["mask"] if moving else None, shift))
    m1 = m2 = None
    if use_mask:
        kern = np.ones((31, 31), np.uint8)
        m1 = cv2.dilate(fa["mask"], kern) == 0
        m2 = cv2.dilate(fb["mask"], kern) == 0
    row = evaluate_pair(fa["img"], fb["img"], K, method, ratio, ransac_px, estimator, m1, m2,
                        {"R": r21, "t": t21, "flow": flow, "moving_mask1": fa["mask"] if moving else None})
    row.update(condition=condition, frame1=a, frame2=b, gap=b - a, true_rot_deg=cam.rotation_angle_deg(r21),
               true_baseline_m=float(np.linalg.norm(t21)), ratio=ratio, ransac_px=ransac_px,
               estimator=estimator, masked=use_mask)
    return row


def synthetic_rows(condition: str, pairs, methods, ratio=0.8, ransac_px=1.0, estimator="ransac", use_mask=False,
                   workers=8) -> list[dict]:
    _render_frames(condition, [k for p in pairs for k in p], workers)
    rows = []
    for method in methods:
        jobs = [(condition, a, b, method, ratio, ransac_px, estimator, use_mask) for a, b in pairs]
        w = 1 if method in ("disk_lightglue", "loftr") else workers
        rows += common.pool_map(_eval_synthetic_pair, jobs, w)
    return rows


def summarize(rows, keys=("n_kp", "n_matches", "match_precision", "h_inlier_ratio", "e_inlier_ratio",
                          "e_inlier_precision", "rot_err_deg", "t_dir_err_deg", "t_total_s", "t_detect_s",
                          "t_match_s", "h_inliers_on_moving")) -> dict:
    out = {"pairs": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        if vals:
            out[k] = common.quantiles(vals)
    fails = [r for r in rows if r.get("rot_err_deg") is None or r["rot_err_deg"] > 5.0 or
             (r.get("t_dir_err_deg") is not None and r["t_dir_err_deg"] > 30.0)]
    out["pose_fail_rate"] = len(fails) / max(len(rows), 1)
    return out


def run_synthetic(methods, part: str, workers: int) -> dict:
    t0 = time.time()
    rows = []
    if part == "stress":
        pairs = synthetic_pairs(starts=(0, 24, 48), gaps=(10,))
        for cond in ("clean", "haze_0.08", "dust_0.7", "contrast_0.1", "moving_box"):
            rows += synthetic_rows(cond, pairs, methods, workers=workers)
        rows += synthetic_rows("moving_box", pairs, methods, use_mask=True, workers=workers)
    if part in ("gaps", "all"):
        rows += synthetic_rows("clean", synthetic_pairs(), methods, workers=workers)
    if part in ("conditions", "all"):
        pairs = synthetic_pairs(gaps=(10,))
        for cond in CONDITIONS:
            if cond == "clean":
                continue
            rows += synthetic_rows(cond, pairs, methods, workers=workers)
        rows += synthetic_rows("moving_box", pairs, methods, use_mask=True, workers=workers)
    if part in ("knobs", "all"):
        pairs = synthetic_pairs(gaps=(10,))
        for px in (0.5, 2.0, 4.0, 8.0):
            rows += synthetic_rows("moving_box", pairs, methods, ransac_px=px, workers=workers)
        rows += synthetic_rows("moving_box", pairs, methods, estimator="magsac", workers=workers)
        for ratio in (0.6, 0.7, 0.9, 1.0):
            rows += synthetic_rows("clean", synthetic_pairs(gaps=(30,)), methods, ratio=ratio, workers=workers)
    groups: dict = {}
    for r in rows:
        key = (r["method"], r["condition"], r["gap"], r["ratio"], r["ransac_px"], r["estimator"], r["masked"])
        groups.setdefault(key, []).append(r)
    cells = [{"method": k[0], "condition": k[1], "gap": k[2], "ratio": k[3], "ransac_px": k[4], "estimator": k[5],
              "masked": k[6], "true_rot_deg": float(np.mean([r["true_rot_deg"] for r in v])),
              "true_baseline_m": float(np.mean([r["true_baseline_m"] for r in v])), **summarize(v)}
             for k, v in groups.items()]
    from integrations.policy_api.cv import scene

    return {"camera": common.intr_dict(scene.INTR), "image": list(scene.SIZE), "conditions": CONDITIONS,
            "mover": MOVER, "trajectory": {"speed_m_s": 1.5, "yaw_rate_deg_s": 6.0, "fps": 30, "height_m": 1.5,
                                           "pitch_deg": 5.0},
            "pose_fail": "rotation error > 5 deg or translation direction error > 30 deg or no pose",
            "cells": cells, "rows": rows, "seconds": round(time.time() - t0, 1), **_device_info(methods),
            **common.provenance()}


def _device_info(methods) -> dict:
    import cv2

    out = {"opencv_threads": cv2.getNumThreads()}
    if any(m in ("disk_lightglue", "loftr") for m in methods):
        import torch

        from integrations.policy_api.cv import learned

        dev = learned.device()
        out["torch_device"] = str(dev)
        out["torch"] = torch.__version__
        if dev.type == "cuda":
            out["gpu"] = torch.cuda.get_device_name(0)
        out["torch_threads"] = torch.get_num_threads()
    return {"device": out}


# --------------------------------------------------------------------------------------------- video


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("synthetic", "video"))
    ap.add_argument("--methods", nargs="+", default=["orb", "sift"], choices=METHODS)
    ap.add_argument("--part", default="all", choices=("gaps", "conditions", "knobs", "stress", "all"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    if args.what == "synthetic":
        res = run_synthetic(args.methods, args.part, args.workers)
        name = f"matching_synthetic{args.tag}.json"
    else:
        from integrations.policy_api.cv import video

        res = video.run(args.methods, args.workers)
        name = f"matching_video{args.tag}.json"
    path = common.write_result(name, res)
    print(f"[matching] wrote {path} in {res['seconds']} s")


if __name__ == "__main__":
    main()
