# SPDX-License-Identifier: Apache-2.0
"""Focal length of an uncalibrated video from the image itself: self-calibration of a rotating camera (ours).

    python -m integrations.policy_api.cv.focal points     # results/focal_points.json: precision against rotation
    python -m integrations.policy_api.cv.focal synthetic  # results/focal_synthetic.json: rendered pan and drive
    python -m integrations.policy_api.cv.focal video      # results/focal_video.json: each shot of the loader video
    python -m integrations.policy_api.cv.focal budget     # results/focal_budget.json: ground error from f, h, pitch

A camera that only rotates maps every scene point by one homography, H = K R K^-1, whatever the depth.
With square pixels and the principal point at the image center, K = diag(f, f, 1) after moving the origin to
the center. For the true f, M = K^-1 H K is a rotation (up to scale): M M^T = I. So f is the minimum of

    c(f) = || M(f) M(f)^T - I ||_F,   M(f) = K(f)^-1 H K(f) / det(.)^(1/3).

For a pan by angle a about the image y axis, H = [[cos a, 0, f sin a], [0, 1, 0], [-sin a / f, 0, cos a]]: f is
the ratio of a shift term and a perspective term. A small rotation makes the perspective term small and noisy,
and a rotation about the optical axis carries no information on f. A translation of the camera adds parallax,
and then H fits only one plane: the estimate is biased (measured in `synthetic`).
"""

from __future__ import annotations

import argparse
import math
import time

import numpy as np

from integrations.policy_api import geometry as geo
from integrations.policy_api.cv import camera as cam
from integrations.policy_api.cv import common


def rotation_cost(hc: np.ndarray, f: float) -> float:
    if not math.isfinite(f) or f <= 0.0:
        return float("inf")
    k = np.diag([f, f, 1.0])
    kinv = np.diag([1.0 / f, 1.0 / f, 1.0])
    m = kinv @ hc @ k
    if not np.all(np.isfinite(m)):
        return float("inf")
    d = float(np.linalg.det(m))
    if not math.isfinite(d) or abs(d) < 1e-300:
        return float("inf")
    m = m / np.cbrt(d)
    return float(np.linalg.norm(m @ m.T - np.eye(3)))


def focal_from_homography(h: np.ndarray, cx: float, cy: float, f_range=(150.0, 20000.0)) -> dict:
    """f (px) that makes K^-1 H K closest to a rotation; also the cost there and the rotation angle (deg)."""
    h_arr = np.asarray(h, dtype=np.float64)
    if h_arr.shape != (3, 3) or not np.all(np.isfinite(h_arr)) or abs(float(np.linalg.det(h_arr))) < 1e-300:
        return {"ok": False, "f": None, "cost": float("inf"), "rot_deg": None, "at_edge": True, "roll_deg": None}
    c = np.array([[1.0, 0.0, cx], [0.0, 1.0, cy], [0.0, 0.0, 1.0]])
    hc = np.linalg.inv(c) @ h_arr @ c
    grid = np.geomspace(*f_range, 400)
    costs = np.array([rotation_cost(hc, float(f)) for f in grid])
    if not np.any(np.isfinite(costs)):
        return {"ok": False, "f": None, "cost": float("inf"), "rot_deg": None, "at_edge": True, "roll_deg": None}
    i = int(np.argmin(costs))
    lo, hi = math.log(grid[max(i - 1, 0)]), math.log(grid[min(i + 1, len(grid) - 1)])
    g = (math.sqrt(5) - 1) / 2
    a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    for _ in range(60):                                  # golden section on log f
        if rotation_cost(hc, math.exp(a)) < rotation_cost(hc, math.exp(b)):
            hi = b
        else:
            lo = a
        a, b = hi - g * (hi - lo), lo + g * (hi - lo)
    f = math.exp((lo + hi) / 2)
    m = np.diag([1 / f, 1 / f, 1.0]) @ hc @ np.diag([f, f, 1.0])
    det_m = float(np.linalg.det(m))
    if not math.isfinite(det_m) or abs(det_m) < 1e-300:
        return {"ok": False, "f": None, "cost": float("inf"), "rot_deg": None, "at_edge": True, "roll_deg": None}
    u, _, vt = np.linalg.svd(m / np.cbrt(det_m))
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1.0
        r = u @ vt
    at_edge = i == 0 or i == len(grid) - 1
    return {"ok": True, "f": f, "cost": rotation_cost(hc, f), "rot_deg": cam.rotation_angle_deg(r),
            "at_edge": at_edge, "roll_deg": math.degrees(math.atan2(r[1, 0], r[0, 0]))}


# --------------------------------------------------------------------------------------------- points


def _points_run(args) -> dict:
    import cv2

    cv2.setNumThreads(1)
    angle, noise, axis_kind, seed, f = args
    rng = np.random.default_rng(seed)
    w, h = 1280, 720
    k = np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1.0]])
    uv1 = np.column_stack([rng.uniform(0, w, 600), rng.uniform(0, h, 600)])
    phi = rng.uniform(0, 2 * math.pi)
    axis = {"pan_tilt": [math.cos(phi), math.sin(phi), 0.0], "roll": [0.0, 0.0, 1.0],
            "random": rng.normal(size=3)}[axis_kind]
    r = cv2.Rodrigues(np.asarray(axis, float) / np.linalg.norm(axis) * math.radians(angle))[0]
    hmat = k @ r @ np.linalg.inv(k)
    q = np.column_stack([uv1, np.ones(len(uv1))]) @ hmat.T
    uv2 = q[:, :2] / q[:, 2:]
    keep = (uv2[:, 0] > 0) & (uv2[:, 0] < w) & (uv2[:, 1] > 0) & (uv2[:, 1] < h)
    if int(keep.sum()) < 4:
        return {"angle_deg": angle, "noise_px": noise, "axis": axis_kind, "seed": seed, "f_true": f,
                "f_est": None, "rel_err": float("nan")}
    uv1, uv2 = uv1[keep], uv2[keep] + rng.normal(0, noise, (int(keep.sum()), 2))
    he, _ = cv2.findHomography(uv1 + rng.normal(0, noise, uv1.shape), uv2, 0)
    if he is None:
        return {"angle_deg": angle, "noise_px": noise, "axis": axis_kind, "seed": seed, "f_true": f,
                "f_est": None, "rel_err": float("nan")}
    est = focal_from_homography(he, w / 2, h / 2)
    if not est.get("ok"):
        return {"angle_deg": angle, "noise_px": noise, "axis": axis_kind, "seed": seed, "f_true": f,
                "f_est": None, "rel_err": float("nan")}
    return {"angle_deg": angle, "noise_px": noise, "axis": axis_kind, "seed": seed, "f_true": f,
            "f_est": est["f"], "rel_err": est["f"] / f - 1.0}


def points(seeds: int = 40, workers: int = 16) -> dict:
    t0 = time.time()
    jobs = [(a, s, ax, seed, 1000.0) for a in (0.5, 1, 2, 4, 8, 16) for s in (0.25, 0.5, 1.0)
            for ax in ("pan_tilt", "roll") for seed in range(seeds)]
    runs = common.pool_map(_points_run, jobs, workers)
    cells = []
    for a in (0.5, 1, 2, 4, 8, 16):
        for s in (0.25, 0.5, 1.0):
            for ax in ("pan_tilt", "roll"):
                v = [r["rel_err"] for r in runs if r["angle_deg"] == a and r["noise_px"] == s and r["axis"] == ax]
                cells.append({"angle_deg": a, "noise_px": s, "axis": ax, "abs_rel_err": common.quantiles(np.abs(v)),
                              "rel_err": common.quantiles(v)})
    return {"f_true": 1000.0, "image": [1280, 720], "points": 600, "seeds": seeds,
            "homography": "cv2.findHomography, least squares on all points", "cells": cells,
            "seconds": round(time.time() - t0, 1), **common.provenance()}


# --------------------------------------------------------------------------------------------- synthetic


def _synthetic_pair(args) -> dict:
    import cv2

    from integrations.policy_api.cv import matching, scene

    cv2.setNumThreads(1)
    kind, a, b = args
    imgs = {}
    for k in (a, b):
        imgs[k] = _render_cached(kind, k)
    m = matching.match_pair(imgs[a], imgs[b], "sift", 0.8)
    out = {"kind": kind, "a": a, "b": b, "gap": b - a, "n_matches": len(m["pts1"])}
    if len(m["pts1"]) < 30:
        return out
    hmat, hm = cv2.findHomography(m["pts1"], m["pts2"], cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
    if hmat is None:
        return out
    est = focal_from_homography(hmat, scene.SIZE[0] / 2, scene.SIZE[1] / 2)
    if not est.get("ok"):
        return out
    poses = _poses(kind, b + 1)
    r21, t21 = scene.relative_pose(poses[a], poses[b])
    out.update(h_inlier_ratio=float((hm.ravel() > 0).mean()), f_est=est["f"], cost=est["cost"],
               rot_deg_est=est["rot_deg"], rel_err=est["f"] / scene.INTR.fx - 1.0,
               true_rot_deg=cam.rotation_angle_deg(r21), true_baseline_m=float(np.linalg.norm(t21)))
    return out


SYNTH_KINDS = {"pan": {"pan_only": True}, "drive": {}, "drive_slow": {"speed": 0.3}}


def _poses(kind, n):
    from integrations.policy_api.cv import scene

    return scene.trajectory(n, yaw_rate_deg=12.0, **SYNTH_KINDS[kind])


def _render_cached(kind, k):
    from integrations.policy_api.cv import matching, scene

    path = common.DATA / "synthetic_focal" / kind / f"{k:03d}.png"
    import cv2

    if path.exists():
        return cv2.imread(str(path))[..., ::-1]
    path.parent.mkdir(parents=True, exist_ok=True)
    img, _, _ = matching._scene_cache(1.0).render(_poses(kind, k + 1)[k], rng=np.random.default_rng(k))
    cv2.imwrite(str(path), img[..., ::-1])
    return img


def synthetic(workers: int = 16) -> dict:
    t0 = time.time()
    jobs = [(kind, a, a + g) for kind in SYNTH_KINDS for g in (5, 10, 20, 40) for a in range(0, 80, 10)]
    frames = sorted({(k, x) for k, a, b in jobs for x in (a, b)})
    common.pool_map(_render_job, frames, workers)
    runs = common.pool_map(_synthetic_pair, jobs, workers)
    cells = []
    for kind in SYNTH_KINDS:
        for g in (5, 10, 20, 40):
            v = [r for r in runs if r["kind"] == kind and r["gap"] == g and "rel_err" in r]
            cells.append({"kind": kind, "gap": g, "pairs": len(v),
                          "rel_err": common.quantiles([r["rel_err"] for r in v]),
                          "abs_rel_err": common.quantiles(np.abs([r["rel_err"] for r in v])),
                          "cost": common.quantiles([r["cost"] for r in v]),
                          "true_rot_deg": float(np.mean([r["true_rot_deg"] for r in v])) if v else None,
                          "true_baseline_m": float(np.mean([r["true_baseline_m"] for r in v])) if v else None})
    return {"f_true": 1000.0, "yaw_rate_deg_s": 12.0, "kinds": SYNTH_KINDS, "cells": cells, "runs": runs,
            "seconds": round(time.time() - t0, 1), **common.provenance()}


def _render_job(kx):
    import cv2

    cv2.setNumThreads(1)
    _render_cached(*kx)


# --------------------------------------------------------------------------------------------- video


def _video_pair(args) -> dict:
    import cv2

    from integrations.policy_api.cv import matching, video

    cv2.setNumThreads(1)
    a, b, shot, masked, region = args
    frames = video.frame_cache()
    fa, fb = np.asarray(frames[a]), np.asarray(frames[b])
    ma, mb = np.ones(fa.shape[:2], bool), np.ones(fb.shape[:2], bool)
    if masked:
        ma &= ~video.yellow_mask(fa)
        mb &= ~video.yellow_mask(fb)
    if region == "upper":                               # the far hills: the least parallax
        ma[fa.shape[0] // 2:] = False
        mb[fb.shape[0] // 2:] = False
    m = matching.match_pair(fa, fb, "sift", 0.8, ma, mb)
    out = {"a": a, "b": b, "gap": b - a, "shot": shot, "masked": masked, "region": region,
           "n_matches": len(m["pts1"])}
    if len(m["pts1"]) < 30:
        return out
    hmat, hm = cv2.findHomography(m["pts1"], m["pts2"], cv2.RANSAC, 2.0, maxIters=5000, confidence=0.999)
    if hmat is None:
        return out
    est = focal_from_homography(hmat, fa.shape[1] / 2, fa.shape[0] / 2)
    if not est.get("ok"):
        return out
    hm_bool = hm.ravel() > 0
    out.update(h_inliers=int(hm_bool.sum()), h_inlier_ratio=float(hm_bool.mean()),
               **{f"f_{k}" if k == "f" else k: v for k, v in est.items() if k != "ok"})
    return out


ACCEPT = {"min_inliers": 60, "min_inlier_ratio": 0.5, "min_rot_deg": 1.0, "max_cost": 0.01}


def accepted(r) -> bool:
    return ("f_f" in r and not r["at_edge"] and r["h_inliers"] >= ACCEPT["min_inliers"]
            and r["h_inlier_ratio"] >= ACCEPT["min_inlier_ratio"] and r["rot_deg"] >= ACCEPT["min_rot_deg"]
            and r["cost"] <= ACCEPT["max_cost"])


def video_estimate(workers: int = 16, step: int = 10, gaps=(15, 30, 60)) -> dict:
    from integrations.policy_api.cv import video

    t0 = time.time()
    frames = video.frame_cache()
    cuts, shots = video.cuts_and_shots(frames)
    jobs = []
    for a in range(0, len(frames), step):
        for g in gaps:
            if a + g < len(frames) and shots[a] == shots[a + g]:
                for masked, region in ((True, "full"), (False, "full"), (True, "upper")):
                    jobs.append((a, a + g, shots[a], masked, region))
    runs = common.pool_map(_video_pair, jobs, workers)
    out = {"video": video.NAME, "cuts": cuts, "accept": ACCEPT, "gaps": list(gaps), "step": step,
           "principal_point": "image center (640, 360)", "variants": {}, "shots": {}}
    for masked, region in ((True, "full"), (False, "full"), (True, "upper")):
        key = f"{'masked' if masked else 'unmasked'}_{region}"
        sub = [r for r in runs if r["masked"] == masked and r["region"] == region]
        ok = [r for r in sub if accepted(r)]
        per = {}
        for s in sorted(set(shots)):
            fs = [r["f_f"] for r in ok if r["shot"] == s]
            per[str(s)] = {"pairs": sum(r["shot"] == s for r in sub), "accepted": len(fs),
                           "f_median": float(np.median(fs)) if fs else None,
                           "f_ci95_median": common.bootstrap_median_ci(fs) if len(fs) >= 5 else None,
                           "f_p10_p90": [float(np.percentile(fs, 10)), float(np.percentile(fs, 90))] if fs else None,
                           "hfov_deg_median": (2 * math.degrees(math.atan(640.0 / np.median(fs)))) if fs else None}
        allf = [r["f_f"] for r in ok]
        out["variants"][key] = {"pairs": len(sub), "accepted": len(ok), "shots": per,
                                "f_all_median": float(np.median(allf)) if allf else None,
                                "rejected_reasons": _reasons(sub)}
    main = out["variants"]["masked_full"]
    out["shots"], out["f_all_median"] = main["shots"], main["f_all_median"]
    out["prototype_f_px"] = 640.0
    out["runs"] = runs
    out["seconds"] = round(time.time() - t0, 1)
    out.update(common.provenance())
    return out


def _reasons(rows) -> dict:
    c = {"no_homography": 0, "few_inliers": 0, "low_inlier_ratio": 0, "small_rotation": 0, "not_a_rotation": 0,
         "f_at_search_edge": 0}
    for r in rows:
        if "f_f" not in r:
            c["no_homography"] += 1
        elif r["h_inliers"] < ACCEPT["min_inliers"]:
            c["few_inliers"] += 1
        elif r["h_inlier_ratio"] < ACCEPT["min_inlier_ratio"]:
            c["low_inlier_ratio"] += 1
        elif r["rot_deg"] < ACCEPT["min_rot_deg"]:
            c["small_rotation"] += 1
        elif r["cost"] > ACCEPT["max_cost"]:
            c["not_a_rotation"] += 1
        elif r["at_edge"]:
            c["f_at_search_edge"] += 1
    return c


# --------------------------------------------------------------------------------------------- error budget


def error_budget(f: float, sigma_f: float, height: float, sigma_h: float, pitch_deg: float, sigma_pitch_deg: float,
                 pixel, sigma_v_px: float = 0.0, width: int = 1280, height_px: int = 720) -> dict:
    """First-order spread of the ground point of one pixel: sigma_Y^2 = sum (dY/dp sigma_p)^2, by ../geometry.py.

    Returns each term, the total, and the term that dominates, for the forward distance Y and the lateral X.
    """
    c = geo.Camera(f=f, cx=width / 2, cy=height_px / 2, height=height, pitch=math.radians(pitch_deg))
    u, v = pixel
    x, y = geo.pixel_to_ground(c, u, v)
    if not np.isfinite(y):
        return {"pixel": list(pixel), "above_horizon": True, "horizon_row": geo.horizon_row(c)}
    j = geo.ground_jacobian(c, u, v)
    eps = 1e-3                                          # pixel row term by a central difference
    yv = (float(geo.pixel_to_ground(c, u, v + eps)[1]) - float(geo.pixel_to_ground(c, u, v - eps)[1])) / (2 * eps)
    xv = (float(geo.pixel_to_ground(c, u, v + eps)[0]) - float(geo.pixel_to_ground(c, u, v - eps)[0])) / (2 * eps)
    terms_y = {"focal": abs(float(j["dY_df"])) * sigma_f, "height": abs(float(j["dY_dh"])) * sigma_h,
               "pitch": abs(float(j["dY_dpitch"])) * math.radians(sigma_pitch_deg), "pixel_row": abs(yv) * sigma_v_px}
    terms_x = {"focal": abs(float(j["dX_df"])) * sigma_f, "height": abs(float(j["dX_dh"])) * sigma_h,
               "pitch": abs(float(j["dX_dpitch"])) * math.radians(sigma_pitch_deg), "pixel_row": abs(xv) * sigma_v_px}
    tot_y = math.sqrt(sum(t * t for t in terms_y.values()))
    tot_x = math.sqrt(sum(t * t for t in terms_x.values()))
    return {"pixel": list(pixel), "X_m": float(x), "Y_m": float(y), "horizon_row": geo.horizon_row(c),
            "sigma_Y_terms_m": terms_y, "sigma_Y_m": tot_y, "sigma_X_terms_m": terms_x, "sigma_X_m": tot_x,
            "dominant_Y": max(terms_y, key=terms_y.get),
            "share_Y": {k: (t * t) / (tot_y * tot_y) for k, t in terms_y.items()} if tot_y > 0 else None}


def monte_carlo(f, sigma_f, height, sigma_h, pitch_deg, sigma_pitch_deg, pixel, n=20000, seed=0,
                sigma_v_px: float = 0.0, width: int = 1280, height_px: int = 720) -> dict:
    """The same spread by sampling: Gaussian f, h, pitch (and pixel row); reports median and 5..95 % range of Y."""
    rng = np.random.default_rng(seed)
    fs = rng.normal(f, sigma_f, n)
    hs = rng.normal(height, sigma_h, n)
    ps = np.radians(rng.normal(pitch_deg, sigma_pitch_deg, n))
    vs = rng.normal(pixel[1], sigma_v_px, n) if sigma_v_px > 0 else np.full(n, float(pixel[1]))
    cy = height_px / 2.0
    valid_f = fs > 1e-6
    safe_f = np.where(valid_f, fs, 1.0)
    yn = (vs - cy) / safe_f
    s, c = np.sin(ps), np.cos(ps)
    d = s + yn * c
    num = c - yn * s
    ok = valid_f & (hs > 0.0) & (d > 1e-9)
    safe_d = np.where(ok, d, 1.0)
    ys = np.where(ok, hs * num / safe_d, np.nan)
    ok = ok & np.isfinite(ys) & (ys > 0.0)
    if not np.any(ok):
        return {"samples": n, "above_horizon_fraction": 1.0, "Y_median_m": None, "Y_p05_p95_m": None}
    return {"samples": n, "above_horizon_fraction": float(1.0 - ok.mean()),
            "Y_median_m": float(np.median(ys[ok])),
            "Y_p05_p95_m": [float(np.percentile(ys[ok], 5)), float(np.percentile(ys[ok], 95))]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("points", "synthetic", "video", "budget"))
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()
    if args.what == "points":
        res = points(workers=args.workers)
    elif args.what == "synthetic":
        res = synthetic(workers=args.workers)
    elif args.what == "video":
        res = video_estimate(workers=args.workers)
    else:
        from integrations.policy_api.cv import budget

        res = budget.run()
    path = common.write_result(f"focal_{args.what}.json", res)
    print(f"[focal] wrote {path} in {res['seconds']} s")


if __name__ == "__main__":
    main()
