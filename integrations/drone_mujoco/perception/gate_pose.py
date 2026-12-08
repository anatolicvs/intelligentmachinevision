"""Part 5: a classical gate detector (colour, contour, 4 corners) and solvePnP, against MuJoCo ground truth.

    MUJOCO_GL=egl python -m integrations.drone_mujoco.perception.gate_pose --out DIR [--workers N]

The detector knows the gate colour. It finds the outer contour of the frame, fits 4 lines to its sides and
intersects them. The 3D model is the outer face of the gate (scenes.GATE_CORNERS_LOCAL), a plane.
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import time
from pathlib import Path

import cv2
import mujoco
import numpy as np

from integrations.drone_mujoco.perception import camera as cam
from integrations.drone_mujoco.perception import scenes, trajectory
from integrations.drone_mujoco.perception import transforms as tf
from integrations.drone_mujoco.scene import course

WIDTH, HEIGHT = 640, 480
DISTANCES = (1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0)
ANGLES = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)
GATE_HUE = {"red_gate": 0.0, "green_gate": 120.0, "blue_gate": 240.0}


# ---------------------------------------------------------------------------------------------------- detector


def colour_mask(rgb: np.ndarray, hue_deg: float, hue_tol: float = 15.0, s_min: float = 0.55, v_min: float = 0.2):
    """Pixels whose hue is within hue_tol of hue_deg and that are saturated and bright enough."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV_FULL).astype(np.float32)  # H in 0..255 for 0..360 deg
    h = hsv[..., 0] * (360.0 / 256.0)
    dh = np.abs((h - hue_deg + 180.0) % 360.0 - 180.0)
    m = (dh < hue_tol) & (hsv[..., 1] > 255 * s_min) & (hsv[..., 2] > 255 * v_min)
    return m.astype(np.uint8) * 255


def order_corners(q: np.ndarray) -> np.ndarray:
    """Top-left, top-right, bottom-right, bottom-left by the angle around the centroid (image v points down)."""
    c = q.mean(0)
    ang = np.degrees(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))
    target = np.array([-135.0, -45.0, 45.0, 135.0])
    best = None
    for shift in range(4):
        idx = np.roll(np.argsort(ang), shift)
        cost = np.sum(np.abs((ang[idx] - target + 180) % 360 - 180))
        if best is None or cost < best[0]:
            best = (cost, idx)
    return q[best[1]]


def _intersect(l1, l2) -> np.ndarray:
    (vx1, vy1, x1, y1), (vx2, vy2, x2, y2) = l1, l2
    A = np.array([[vx1, -vx2], [vy1, -vy2]])
    s = np.linalg.solve(A, np.array([x2 - x1, y2 - y1]))
    return np.array([x1 + s[0] * vx1, y1 + s[0] * vy1])


def detect_gate(rgb: np.ndarray, hue_deg: float, min_area: float = 150.0, refine: bool = True):
    """4 outer corners (TL, TR, BR, BL) of the largest blob of the gate colour, or None."""
    mask = colour_mask(rgb, hue_deg)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cnts:
        return None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < min_area:
        return None
    hull = cv2.convexHull(c)
    peri = cv2.arcLength(hull, True)
    quad = None
    for eps in np.linspace(0.005, 0.1, 40):
        ap = cv2.approxPolyDP(hull, eps * peri, True)
        if len(ap) == 4:
            quad = ap.reshape(4, 2).astype(float)
            break
    if quad is None:
        return None
    quad = order_corners(quad)
    if not refine:
        return quad
    # refine: fit a line to the contour points of each side (away from the corners), intersect neighbours
    pts = c.reshape(-1, 2).astype(float)
    lines = []
    for k in range(4):
        a, b = quad[k], quad[(k + 1) % 4]
        d = b - a
        L = np.linalg.norm(d)
        if L < 4:
            return quad
        n = np.array([-d[1], d[0]]) / L
        s = (pts - a) @ d / L**2
        dist = np.abs((pts - a) @ n)
        sel = pts[(s > 0.15) & (s < 0.85) & (dist < max(2.0, 0.03 * L))]
        if len(sel) < 5:
            return quad
        lines.append(cv2.fitLine(sel.astype(np.float32), cv2.DIST_HUBER, 0, 0.01, 0.01).ravel())
    try:
        out = np.array([_intersect(lines[(k - 1) % 4], lines[k]) for k in range(4)])
    except np.linalg.LinAlgError:  # two fitted edges are parallel (a sliver of a gate seen edge-on)
        return quad
    if not np.isfinite(out).all() or np.linalg.norm(out - quad, axis=1).max() > 10.0:
        return quad
    return out


# --------------------------------------------------------------------------------------------------------- PnP


def pnp(corners: np.ndarray, K: np.ndarray) -> dict | None:
    """Pose of the gate face from 4 coplanar corners with IPPE; also the second IPPE solution."""
    obj = scenes.GATE_CORNERS_LOCAL.astype(np.float64)
    try:
        n, rvecs, tvecs, errs = cv2.solvePnPGeneric(obj, corners.astype(np.float64), K, None,
                                                   flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    if n == 0:
        return None
    sols = [(cv2.Rodrigues(r)[0], t.ravel(), float(e)) for r, t, e in zip(rvecs, tvecs, np.ravel(errs))]
    return {"R": sols[0][0], "t": sols[0][1], "err": sols[0][2], "alt": sols[1] if len(sols) > 1 else None}


def gate_in_camera(R_cw: np.ndarray, t_cw: np.ndarray, T_WG: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """True (R, t) of the gate in the OpenCV camera: X_cam = R X_gate + t."""
    return R_cw @ T_WG[:3, :3], R_cw @ T_WG[:3, 3] + t_cw


def pose_errors(est_R, est_t, R, t) -> dict:
    return {"rot_err_deg": tf.rotation_angle_deg(est_R, R), "t_err_m": float(np.linalg.norm(est_t - t)),
            "t_err_pct": float(100 * np.linalg.norm(est_t - t) / np.linalg.norm(t))}


# ----------------------------------------------------------------------------------------------------- sweep


class GateScene:
    """The course with one gate in view: the red gate at a fixed place, the other two moved under the floor."""

    def __init__(self, variant: str = "course") -> None:
        spec = scenes.course_spec(track="fixed", rotated=False)
        if variant == "textured":
            scenes.add_textured_world(spec)
        scenes.offscreen(spec, WIDTH, HEIGHT)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        layout = [{"name": "red_gate", "pos": (0.0, 0.0, 1.2), "yaw_deg": 0.0},
                  {"name": "green_gate", "pos": (0.0, 30.0, -5.0), "yaw_deg": 0.0},
                  {"name": "blue_gate", "pos": (0.0, -30.0, -5.0), "yaw_deg": 0.0}]
        course.set_gate_layout(self.model, self.data, layout)
        mujoco.mj_forward(self.model, self.data)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.K = cam.camera_intrinsics(self.model, course.FRONT_CAMERA, WIDTH, HEIGHT)

    def view(self, d: float, angle_deg: float, rng: np.random.Generator) -> dict:
        T_WG = scenes.gate_pose(self.model, self.data, "red_gate")
        a = math.radians(angle_deg * (1 if rng.random() < 0.5 else -1))
        eye = T_WG[:3, 3] + d * np.array([math.cos(a), math.sin(a), 0.0]) + np.array([0, 0, rng.uniform(-0.3, 0.3)])
        target = T_WG[:3, 3] + rng.normal(0, 0.1, 3)
        T_WC = tf.look_at(eye, target, roll_deg=rng.uniform(-10, 10))
        scenes.set_drone_pose(self.model, self.data,
                              tf.freejoint_qpos(tf.body_pose_for_camera(self.model, course.FRONT_CAMERA, T_WC)))
        self.renderer.update_scene(self.data, camera=course.FRONT_CAMERA)
        rgb = self.renderer.render().copy()
        R, t = cam.camera_extrinsics(self.model, self.data, course.FRONT_CAMERA)
        T_WG = scenes.gate_pose(self.model, self.data, "red_gate")
        gt_uv, _ = cam.project(self.K, R, t, scenes.gate_corners_world(self.model, self.data, "red_gate"))
        Rg, tg = gate_in_camera(R, t, T_WG)
        return {"rgb": rgb, "gt_uv": gt_uv, "R": Rg, "t": tg}


def p3p_solutions(gt_uv: np.ndarray, K: np.ndarray, Rg, tg) -> dict:
    """P3P on 3 corners: how many poses fit, and does the 4th corner pick the right one?"""
    obj = scenes.GATE_CORNERS_LOCAL.astype(np.float64)
    n, rvecs, tvecs = cv2.solveP3P(obj[:3], gt_uv[:3].astype(np.float64), K, None, flags=cv2.SOLVEPNP_P3P)
    if n == 0:
        return {"p3p_solutions": 0, "p3p_4th_picks_right": False}
    errs4, right = [], []
    for r, t in zip(rvecs, tvecs):
        R = cv2.Rodrigues(r)[0]
        p, _ = cv2.projectPoints(obj[3:], r, t, K, None)
        errs4.append(float(np.linalg.norm(p.ravel() - gt_uv[3])))
        right.append(tf.rotation_angle_deg(R, Rg) < 1.0)
    return {"p3p_solutions": int(n), "p3p_4th_picks_right": bool(right[int(np.argmin(errs4))]),
            "p3p_right_among": bool(any(right))}


def _sweep_job(args) -> list[dict]:
    d, angle, n, seed = args
    sc = GateScene()
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n):
        v = sc.view(d, angle, rng)
        row = {"distance_m": d, "angle_deg": angle}
        q = detect_gate(v["rgb"], GATE_HUE["red_gate"])
        row["detected"] = q is not None
        if q is not None:
            row["corner_err_px"] = float(np.linalg.norm(q - v["gt_uv"], axis=1).mean())
            s = pnp(q, sc.K)
            if s is not None:
                row.update(pose_errors(s["R"], s["t"], v["R"], v["t"]))
                if s["alt"] is not None:
                    row["ippe_err_ratio"] = float(s["alt"][2] / max(s["err"], 1e-12))
                    row["ippe_alt_rot_err_deg"] = tf.rotation_angle_deg(s["alt"][0], v["R"])
        # oracle corners + 0.5 px noise: the error of PnP alone
        qo = v["gt_uv"] + rng.normal(0, 0.5, (4, 2))
        so = pnp(qo, sc.K)
        if so is not None:
            row.update({f"oracle_{k}": val for k, val in pose_errors(so["R"], so["t"], v["R"], v["t"]).items()})
        row.update(p3p_solutions(v["gt_uv"], sc.K, v["R"], v["t"]))
        rows.append(row)
    return rows


def _flight_job(variant: str) -> dict:
    """The detector on the frames of the kinematic flight: the nearest gate whose 4 corners are in view."""
    spec = scenes.course_spec(track="fixed", rotated=True)
    if variant == "textured":
        scenes.add_textured_world(spec)
    scenes.offscreen(spec, WIDTH, HEIGHT)
    m = spec.compile()
    dta = mujoco.MjData(m)
    r = mujoco.Renderer(m, HEIGHT, WIDTH)
    K = cam.camera_intrinsics(m, course.FRONT_CAMERA, WIDTH, HEIGHT)
    poses, _ = trajectory.flight(course.gate_layout("fixed", True))
    rows = []
    for T in poses:
        scenes.set_drone_pose(m, dta, tf.freejoint_qpos(T))
        R, t = cam.camera_extrinsics(m, dta, course.FRONT_CAMERA)
        best = None
        for g in course.GATE_NAMES:
            uv, z = cam.project(K, R, t, scenes.gate_corners_world(m, dta, g))
            if (z > 0.5).all() and ((uv >= 2) & (uv <= [WIDTH - 3, HEIGHT - 3])).all():
                if best is None or z.mean() < best[2]:
                    best = (g, uv, z.mean())
        if best is None:
            continue
        r.update_scene(dta, camera=course.FRONT_CAMERA)
        rgb = r.render()
        q = detect_gate(rgb, GATE_HUE[best[0]])
        row = {"gate": best[0], "depth_m": float(best[2]), "detected": q is not None}
        if q is not None:
            row["corner_err_px"] = float(np.linalg.norm(q - best[1], axis=1).mean())
            s = pnp(q, K)
            if s is not None:
                Rg, tg = gate_in_camera(R, t, scenes.gate_pose(m, dta, best[0]))
                row.update(pose_errors(s["R"], s["t"], Rg, tg))
        rows.append(row)
    return {"variant": variant, "rows": rows}


def wilson(k, n, z=1.96):
    if n == 0:
        return [float("nan")] * 2
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def med_ci(rs: list[dict], key: str) -> list:
    """95 % order-statistic interval of the median (calibration.median_ci95); NaN below 6 values."""
    from integrations.drone_mujoco.perception.calibration import median_ci95

    v = np.array([r[key] for r in rs if key in r], float)
    return median_ci95(v) if len(v) >= 6 else [float("nan")] * 2


def run(out: Path, workers: int, per_cell: int = 20) -> dict:
    t0 = time.time()
    jobs = [(d, a, per_cell, 1000 * i + j) for i, d in enumerate(DISTANCES) for j, a in enumerate(ANGLES)]
    ctx = mp.get_context("spawn")
    with ctx.Pool(workers) as pool:
        flights = [pool.apply_async(_flight_job, (v,)) for v in ("course", "textured")]
        parts = pool.map(_sweep_job, jobs)
        flights = [f.get() for f in flights]
    rows = [r for p in parts for r in p]
    table = []
    for d in DISTANCES:
        for a in ANGLES:
            sel = [r for r in rows if r["distance_m"] == d and r["angle_deg"] == a]
            det = [r for r in sel if r["detected"] and "rot_err_deg" in r]

            def med(key, rs):
                v = [r[key] for r in rs if key in r]
                return float(np.median(v)) if v else float("nan")

            table.append({
                "distance_m": d, "angle_deg": a, "views": len(sel), "detected": len(det),
                "detect_ci95": wilson(len(det), len(sel)),
                "corner_err_px": med("corner_err_px", det), "rot_err_deg": med("rot_err_deg", det),
                "t_err_m": med("t_err_m", det), "t_err_pct": med("t_err_pct", det),
                "oracle_rot_err_deg": med("oracle_rot_err_deg", sel), "oracle_t_err_pct": med("oracle_t_err_pct", sel),
                "ippe_flips": int(sum(r.get("rot_err_deg", 0) > 10 and r.get("ippe_alt_rot_err_deg", 99) < 10
                                      for r in det)),
                "ippe_err_ratio_median": med("ippe_err_ratio", det),
                "p3p_solutions_mean": float(np.mean([r["p3p_solutions"] for r in sel])),
                "p3p_4th_picks_right": int(sum(r["p3p_4th_picks_right"] for r in sel)),
                **{f"{k}_median_ci95": med_ci(det if not k.startswith("oracle") else sel, k)
                   for k in ("corner_err_px", "rot_err_deg", "t_err_pct", "oracle_rot_err_deg")},
            })
    p3p_counts = {}
    for r in rows:
        p3p_counts[r["p3p_solutions"]] = p3p_counts.get(r["p3p_solutions"], 0) + 1
    flight_summary = {}
    for f in flights:
        rs = f["rows"]
        det = [r for r in rs if r["detected"] and "rot_err_deg" in r]
        flight_summary[f["variant"]] = {
            "frames_with_full_gate": len(rs), "detected": len(det), "detect_ci95": wilson(len(det), len(rs)),
            "corner_err_px_median": float(np.median([r["corner_err_px"] for r in det])) if det else None,
            "rot_err_deg_median": float(np.median([r["rot_err_deg"] for r in det])) if det else None,
            "t_err_pct_median": float(np.median([r["t_err_pct"] for r in det])) if det else None,
            **{f"{k}_median_ci95": med_ci(det, k) for k in ("corner_err_px", "rot_err_deg", "t_err_pct")},
            "depth_m_range": [float(min(r["depth_m"] for r in rs)), float(max(r["depth_m"] for r in rs))] if rs else None,
        }
    res = {"image": [WIDTH, HEIGHT], "per_cell": per_cell, "table": table, "p3p_solution_counts": p3p_counts,
           "flight": flight_summary, "rows": rows, "flight_rows": flights, "workers": workers,
           "cpu_count": os.cpu_count(), "wall_s": time.time() - t0}
    out.mkdir(parents=True, exist_ok=True)
    (out / "gate_pose.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(42, os.cpu_count() or 1))
    ap.add_argument("--per-cell", type=int, default=20)
    args = ap.parse_args()
    res = run(args.out, args.workers, args.per_cell)
    for r in res["table"]:
        print(f"d {r['distance_m']:4.1f} a {r['angle_deg']:4.0f} det {r['detected']}/{r['views']} "
              f"c {r['corner_err_px']:.2f}px R {r['rot_err_deg']:.2f} t {r['t_err_pct']:.2f}% | oracle R "
              f"{r['oracle_rot_err_deg']:.2f} t {r['oracle_t_err_pct']:.2f}% flips {r['ippe_flips']} "
              f"p3p {r['p3p_solutions_mean']:.1f} pick {r['p3p_4th_picks_right']}")
    print(res["p3p_solution_counts"], json.dumps(res["flight"], indent=1), "wall", res["wall_s"])


if __name__ == "__main__":
    main()
