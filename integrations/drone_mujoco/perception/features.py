"""Part 4: feature matching and two-view geometry along a flight through the gate course.

    MUJOCO_GL=egl python -m integrations.drone_mujoco.perception.features --out DIR [--workers N]

Each frame pair has a ground truth from MuJoCo: the two camera poses and the depth render of the first
frame. The depth gives the true position of every keypoint in the second frame, so the lesson can count
right and wrong matches, not only RANSAC inliers.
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
SKY_DEPTH = 100.0  # the floor and walls are nearer; a depth above this is sky
GAPS = (1, 3, 6, 12)  # frame gaps of a pair at 30 Hz and 2 m/s: 0.07, 0.2, 0.4, 0.8 m
ROT_STEPS_DEG = (3.0, 8.0, 15.0)  # pure rotation: yaw of the camera about its own centre
SUCCESS_ROT_DEG, SUCCESS_T_DEG = 2.0, 10.0


# ---------------------------------------------------------------------------------------------------- rendering


class Frames:
    """Renders RGB and depth of the front camera for given body poses in one scene variant."""

    def __init__(self, variant: str) -> None:
        spec = scenes.course_spec(track="fixed", rotated=True)
        if variant == "textured":
            scenes.add_textured_world(spec, seed=0)
        elif variant == "textureless":
            scenes.make_textureless(spec)
        elif variant != "course":
            raise ValueError(variant)
        scenes.offscreen(spec, WIDTH, HEIGHT)
        self.model = spec.compile()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, HEIGHT, WIDTH)
        self.K = cam.camera_intrinsics(self.model, course.FRONT_CAMERA, WIDTH, HEIGHT)

    def render(self, T_WB: np.ndarray) -> dict:
        scenes.set_drone_pose(self.model, self.data, tf.freejoint_qpos(T_WB))
        self.renderer.update_scene(self.data, camera=course.FRONT_CAMERA)
        rgb = self.renderer.render().copy()
        self.renderer.enable_depth_rendering()
        self.renderer.update_scene(self.data, camera=course.FRONT_CAMERA)
        depth = self.renderer.render().copy()
        self.renderer.disable_depth_rendering()
        R, t = cam.camera_extrinsics(self.model, self.data, course.FRONT_CAMERA)
        return {"rgb": rgb, "depth": depth, "R": R, "t": t}

    def gate_corners(self, gate: str) -> np.ndarray:
        return scenes.gate_corners_world(self.model, self.data, gate)


def rotate_camera_in_place(model: mujoco.MjModel, T_WB: np.ndarray, yaw_deg: float) -> np.ndarray:
    """Body pose whose front camera has the same centre and is turned by yaw_deg about its own up axis."""
    T_WC = T_WB @ tf.camera_in_body(model, model.camera(course.FRONT_CAMERA).id)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    Ry = np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    return tf.body_pose_for_camera(model, course.FRONT_CAMERA, T_WC @ tf.se3(Ry, np.zeros(3)))


# ------------------------------------------------------------------------------------------- matching and poses


def detector(method: str, n: int = 3000):
    if method == "orb":
        return cv2.ORB_create(nfeatures=n), cv2.NORM_HAMMING, 0.8
    if method == "sift":
        return cv2.SIFT_create(nfeatures=n), cv2.NORM_L2, 0.75
    raise ValueError(method)


def match(img1: np.ndarray, img2: np.ndarray, method: str, ratio_test: bool = True):
    """Keypoints of both images and the matched pixel pairs (N, 2), (N, 2).

    ratio_test: Lowe's test, keep a match only when its distance is below ratio x the second best.
    Without it: mutual nearest neighbours (cross check), the usual alternative.
    """
    det, norm, ratio = detector(method)
    g1 = cv2.cvtColor(img1, cv2.COLOR_RGB2GRAY)
    g2 = cv2.cvtColor(img2, cv2.COLOR_RGB2GRAY)
    k1, d1 = det.detectAndCompute(g1, None)
    k2, d2 = det.detectAndCompute(g2, None)
    if d1 is None or d2 is None or len(k1) < 2 or len(k2) < 2:
        return len(k1 or []), len(k2 or []), np.zeros((0, 2)), np.zeros((0, 2))
    if ratio_test:
        bf = cv2.BFMatcher(norm)
        pairs = bf.knnMatch(d1, d2, k=2)
        good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < ratio * p[1].distance]
    else:
        good = cv2.BFMatcher(norm, crossCheck=True).match(d1, d2)
    p1 = np.array([k1[m.queryIdx].pt for m in good], float).reshape(-1, 2)
    p2 = np.array([k2[m.trainIdx].pt for m in good], float).reshape(-1, 2)
    return len(k1), len(k2), p1, p2


def relative_gt(f1: dict, f2: dict) -> tuple[np.ndarray, np.ndarray]:
    """(R21, t21) with X2 = R21 X1 + t21 (camera 1 coordinates to camera 2), as cv2.recoverPose returns."""
    R21 = f2["R"] @ f1["R"].T
    return R21, f2["t"] - R21 @ f1["t"]


def true_targets(p1: np.ndarray, f1: dict, f2: dict, K: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Where the points p1 of frame 1 truly appear in frame 2 (from the depth of frame 1); valid mask."""
    ij = np.clip(np.round(p1).astype(int), 0, [WIDTH - 1, HEIGHT - 1])
    z = f1["depth"][ij[:, 1], ij[:, 0]].astype(float)
    valid = z < SKY_DEPTH
    X1 = np.stack([(p1[:, 0] - K[0, 2]) / K[0, 0] * z, (p1[:, 1] - K[1, 2]) / K[1, 1] * z, z], -1)
    R21, t21 = relative_gt(f1, f2)
    X2 = X1 @ R21.T + t21
    uv = X2[:, :2] / X2[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2]
    return uv, valid & (X2[:, 2] > 0)


def angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


def eight_point_E(x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
    """Linear estimate of E from normalized points (N >= 8), without the rank-2 constraint (own code)."""
    A = np.stack([x2[:, 0] * x1[:, 0], x2[:, 0] * x1[:, 1], x2[:, 0], x2[:, 1] * x1[:, 0], x2[:, 1] * x1[:, 1],
                  x2[:, 1], x1[:, 0], x1[:, 1], np.ones(len(x1))], -1)
    return np.linalg.svd(A)[2][-1].reshape(3, 3)


def project_to_essential(E: np.ndarray) -> np.ndarray:
    """Nearest matrix with singular values (s, s, 0): the shape that every E = [t]x R has."""
    U, S, Vt = np.linalg.svd(E)
    s = (S[0] + S[1]) / 2
    return U @ np.diag([s, s, 0.0]) @ Vt


def pose_from_E(E, x1, x2) -> tuple[np.ndarray, np.ndarray]:
    I = np.eye(3)
    _, R, t, _ = cv2.recoverPose(E, x1, x2, I)
    return R, t.ravel()


def evaluate_pair(f1: dict, f2: dict, K: np.ndarray, method: str, ratio_test: bool = True) -> dict:
    t0 = time.perf_counter()
    n1, n2, p1, p2 = match(f1["rgb"], f2["rgb"], method, ratio_test)
    t_match = time.perf_counter() - t0
    R21, t21 = relative_gt(f1, f2)
    out = {"kp1": n1, "kp2": n2, "matches": len(p1), "baseline_m": float(np.linalg.norm(t21)),
           "rot_gt_deg": tf.rotation_angle_deg(np.eye(3), R21), "match_s": t_match}
    if len(p1):
        uv_true, valid = true_targets(p1, f1, f2, K)
        err = np.linalg.norm(uv_true - p2, axis=1)
        right = valid & (err < 3.0)
        out.update({"precision": float(right[valid].mean()) if valid.any() else float("nan"),
                    "right_matches": int(right.sum())})
    if len(p1) < 8:
        out.update({"ok": False, "reason": "fewer than 8 matches"})
        return out
    try:
        E, mask = cv2.findEssentialMat(p1, p2, K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
    except cv2.error:  # the 5-point solver can meet a degenerate polynomial (seen on near-duplicate points)
        E, mask = None, None
    if E is None or E.shape != (3, 3):
        out.update({"ok": False, "reason": "no essential matrix"})
        return out
    n_in, R, t, mask2 = cv2.recoverPose(E, p1, p2, K, mask=mask.copy())
    inl = mask.ravel().astype(bool)
    H, hmask = cv2.findHomography(p1, p2, cv2.RANSAC, 1.0)
    out.update({
        "ok": True, "inliers_E": int(inl.sum()), "inliers_H": int(hmask.sum()) if H is not None else 0,
        "inlier_precision": float(right[inl & valid].mean()) if (inl & valid).any() else float("nan"),
        "rot_err_deg": tf.rotation_angle_deg(R, R21),
        "t_err_deg": angle_deg(t.ravel(), t21) if np.linalg.norm(t21) > 1e-9 else float("nan"),
        "E_singular_ratio": (lambda s: float(s[2] / s[0]))(np.linalg.svd(E, compute_uv=False)),
        "E_singular": (lambda s: (s / s[0]).tolist())(np.linalg.svd(E, compute_uv=False)),
    })
    if H is not None:
        Rh = np.linalg.inv(K) @ H @ K
        U, _, Vt = np.linalg.svd(Rh / np.cbrt(np.linalg.det(Rh)))
        Rh = U @ Vt
        out["rot_err_from_H_deg"] = tf.rotation_angle_deg(Rh, R21)
    # rank 2: linear 8-point on the RANSAC inliers, with and without the projection to (s, s, 0)
    if inl.sum() >= 8:
        x1 = cv2.undistortPoints(p1[inl].reshape(-1, 1, 2), K, None).reshape(-1, 2)
        x2 = cv2.undistortPoints(p2[inl].reshape(-1, 1, 2), K, None).reshape(-1, 2)
        E_lin = eight_point_E(x1, x2)
        s = np.linalg.svd(E_lin, compute_uv=False)
        out["E_linear_singular"] = (s / s[0]).tolist()
        for tag, EE in (("linear", E_lin), ("projected", project_to_essential(E_lin))):
            try:
                Rl, tl = pose_from_E(EE, x1, x2)
                out[f"rot_err_{tag}_deg"] = tf.rotation_angle_deg(Rl, R21)
                out[f"t_err_{tag}_deg"] = angle_deg(tl, t21) if np.linalg.norm(t21) > 1e-9 else float("nan")
            except cv2.error:
                pass
    # monocular scale: triangulate with |t| = 1, compare with the true depth
    if np.linalg.norm(t21) > 1e-6 and inl.sum() >= 8:
        P1 = K @ np.hstack([np.eye(3), np.zeros((3, 1))])
        P2 = K @ np.hstack([R, t.reshape(3, 1)])
        Xh = cv2.triangulatePoints(P1, P2, p1[inl].T, p2[inl].T)
        X = (Xh[:3] / Xh[3]).T
        ij = np.clip(np.round(p1[inl]).astype(int), 0, [WIDTH - 1, HEIGHT - 1])
        z_true = f1["depth"][ij[:, 1], ij[:, 0]].astype(float)
        ok = (z_true < SKY_DEPTH) & (X[:, 2] > 1e-6)
        if ok.sum() >= 5:
            scale = float(np.median(z_true[ok] / X[ok, 2]))
            out["scale_est_m"] = scale
            out["scale_rel_err"] = abs(scale - np.linalg.norm(t21)) / np.linalg.norm(t21)

            def reproj(sc):
                Xs = X * sc
                a = Xs @ np.eye(3).T
                b = Xs @ R.T + t.ravel() * sc
                ea = np.linalg.norm(a[:, :2] / a[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2] - p1[inl], axis=1)
                eb = np.linalg.norm(b[:, :2] / b[:, 2:3] * [K[0, 0], K[1, 1]] + K[:2, 2] - p2[inl], axis=1)
                return np.concatenate([ea, eb])

            out["reproj_unit_vs_true_scale_maxdiff_px"] = float(np.abs(reproj(1.0) - reproj(scale)).max())
    if out.get("inliers_E"):
        out["ratio_H_E"] = out["inliers_H"] / out["inliers_E"]
    out["success"] = bool(out.get("rot_err_deg", 99) < SUCCESS_ROT_DEG and out.get("t_err_deg", 99) < SUCCESS_T_DEG)
    return out


# ------------------------------------------------------------------------------------- planar gate face, H vs F


def gate_face_experiment(fr: Frames, poses: np.ndarray, rng: np.random.Generator, noise_px: float = 0.5) -> dict:
    """Homography of the gate face plane against F from points on that plane only (degenerate)."""
    K = fr.K
    rows = []
    idx = np.arange(0, len(poses) - 6, 4)
    for i in idx:
        f1 = fr.render(poses[i])
        f2 = fr.render(poses[i + 6])
        R21, t21 = relative_gt(f1, f2)
        for gate in course.GATE_NAMES:
            T = scenes.gate_pose(fr.model, fr.data, gate)
            outer = scenes.gate_corners_world(fr.model, fr.data, gate)
            uv1, z1 = cam.project(K, f1["R"], f1["t"], outer)
            uv2, z2 = cam.project(K, f2["R"], f2["t"], outer)
            inside = lambda uv: ((uv >= 0) & (uv <= [WIDTH - 1, HEIGHT - 1])).all()
            if (z1 <= 0.5).any() or (z2 <= 0.5).any() or not inside(uv1) or not inside(uv2):
                continue
            # plane of the face in camera 1: n^T X = d
            n_w = T[:3, 0]
            X0 = outer[0]
            n1 = f1["R"] @ n_w
            d1 = float(n1 @ (f1["R"] @ X0 + f1["t"]))
            H_gt = K @ (R21 + np.outer(t21, n1) / d1) @ np.linalg.inv(K)
            # inner corners of the same face: test points for the transfer error
            inner_local = scenes.GATE_CORNERS_LOCAL.copy()
            inner_local[:, 1:] *= np.array([0.55 / 0.65, 0.6 / 0.7])
            inner = inner_local @ T[:3, :3].T + T[:3, 3]
            q1, _ = cam.project(K, f1["R"], f1["t"], inner)
            q2, _ = cam.project(K, f2["R"], f2["t"], inner)
            noisy1 = uv1 + rng.normal(0, noise_px, uv1.shape)
            noisy2 = uv2 + rng.normal(0, noise_px, uv2.shape)
            H4, _ = cv2.findHomography(noisy1, noisy2, 0)
            q2h = cv2.perspectiveTransform(q1.reshape(-1, 1, 2), H4).reshape(-1, 2)
            q2g = cv2.perspectiveTransform(q1.reshape(-1, 1, 2), H_gt).reshape(-1, 2)
            # F from 40 points of the face plane only, against F from 40 points in general position
            def sample_plane(n):
                ab = rng.uniform(-1, 1, (n, 2)) * [0.65, 0.7]
                return np.c_[np.full(n, scenes.GATE_CORNERS_LOCAL[0, 0]), ab] @ T[:3, :3].T + T[:3, 3]

            def sample_space(n):
                return sample_plane(n) + np.outer(rng.uniform(-3.0, 3.0, n), n_w)

            def F_from(Xw):
                a, _ = cam.project(K, f1["R"], f1["t"], Xw)
                b, _ = cam.project(K, f2["R"], f2["t"], Xw)
                a += rng.normal(0, noise_px, a.shape)
                b += rng.normal(0, noise_px, b.shape)
                F, _ = cv2.findFundamentalMat(a, b, cv2.FM_8POINT)
                return F

            def epi_err(F, Xw):
                a, _ = cam.project(K, f1["R"], f1["t"], Xw)
                b, _ = cam.project(K, f2["R"], f2["t"], Xw)
                ok = (cam.project(K, f1["R"], f1["t"], Xw)[1] > 0.3) & (cam.project(K, f2["R"], f2["t"], Xw)[1] > 0.3)
                l = (np.c_[a, np.ones(len(a))] @ F.T)
                return np.abs(np.sum(l * np.c_[b, np.ones(len(b))], 1)) / np.hypot(l[:, 0], l[:, 1]), ok

            test = sample_space(200)
            row = {"frame": int(i), "gate": gate, "baseline_m": float(np.linalg.norm(t21)),
                   "H4_transfer_err_px": float(np.linalg.norm(q2h - q2, axis=1).mean()),
                   "Hgt_transfer_err_px": float(np.linalg.norm(q2g - q2, axis=1).mean())}
            for tag, Xw in (("plane_only", sample_plane(40)), ("general", sample_space(40))):
                F = F_from(Xw)
                if F is None or F.shape != (3, 3):
                    row[f"F_{tag}_epi_err_px"] = float("nan")
                    continue
                e, ok = epi_err(F[:3], test)
                row[f"F_{tag}_epi_err_px"] = float(np.median(e[ok]))
            # decomposition of the 4-point homography: best of the up to 4 solutions
            nsol, Rs, ts, ns = cv2.decomposeHomographyMat(H4, K)
            row["H_solutions"] = int(nsol)
            row["H_best_rot_err_deg"] = min(tf.rotation_angle_deg(Rk, R21) for Rk in Rs)
            row["H_best_normal_err_deg"] = min(angle_deg(nk.ravel(), n1) for nk in ns)
            rows.append(row)
    return {"rows": rows, "noise_px": noise_px}


# ------------------------------------------------------------------------------------------------------ driver


def _condition_job(args) -> list[dict]:
    variant, kind, step, methods, seed = args
    fr = Frames(variant)
    layout = course.gate_layout("fixed", True)
    poses, _ = trajectory.flight(layout)
    out = []
    starts = np.arange(0, len(poses) - max(GAPS) - 1, 7)
    cache = {}

    def get(i, T):
        if i not in cache:
            cache[i] = fr.render(T)
        return cache[i]

    for s in starts:
        f1 = get(("p", int(s)), poses[s])
        if kind == "translate":
            f2 = get(("p", int(s + step)), poses[s + step])
        else:
            f2 = fr.render(rotate_camera_in_place(fr.model, poses[s], step))
        for m in methods:
            for rt in (True, False):
                r = evaluate_pair(f1, f2, fr.K, m, ratio_test=rt)
                r.update({"variant": variant, "kind": kind, "step": step, "method": m, "ratio_test": rt,
                          "start": int(s)})
                out.append(r)
    return out


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return [max(0.0, c - h), min(1.0, c + h)]


def summarize(rows: list[dict]) -> list[dict]:
    keys = sorted({(r["variant"], r["kind"], r["step"], r["method"], r["ratio_test"]) for r in rows})
    table = []
    for key in keys:
        sel = [r for r in rows if (r["variant"], r["kind"], r["step"], r["method"], r["ratio_test"]) == key]
        k = sum(r.get("success", False) for r in sel)

        def med(name):
            a = np.array([r[name] for r in sel if name in r and r[name] == r[name]], float)
            return float(np.median(a)) if len(a) else float("nan")

        table.append({
            "variant": key[0], "kind": key[1], "step": key[2], "method": key[3], "ratio_test": key[4],
            "pairs": len(sel), "success": k, "success_rate": k / len(sel), "success_ci95": wilson(k, len(sel)),
            **{f"median_{n}": med(n) for n in ("kp1", "matches", "precision", "inliers_E", "inliers_H",
                                               "inlier_precision", "rot_err_deg", "t_err_deg", "rot_err_from_H_deg",
                                               "baseline_m", "rot_gt_deg", "scale_rel_err", "match_s",
                                               "rot_err_linear_deg", "rot_err_projected_deg", "t_err_linear_deg",
                                               "t_err_projected_deg", "E_singular_ratio", "ratio_H_E")},
            **{f"median_{n}_ci95": med_ci(sel, n) for n in ("precision", "rot_err_deg", "t_err_deg")},
        })
    return table


def med_ci(sel: list[dict], name: str) -> list:
    """95 % order-statistic interval of the median over the pairs (calibration.median_ci95)."""
    from integrations.drone_mujoco.perception.calibration import median_ci95

    a = np.array([r[name] for r in sel if name in r and r[name] == r[name]], float)
    return median_ci95(a) if len(a) >= 6 else [float("nan")] * 2


def _gate_face_job(seed: int) -> dict:
    fr = Frames("course")
    poses, _ = trajectory.flight(course.gate_layout("fixed", True))
    return gate_face_experiment(fr, poses, np.random.default_rng(seed))


def run(out: Path, workers: int) -> dict:
    t0 = time.time()
    methods = ("orb", "sift")
    jobs = []
    for variant in ("course", "textured", "textureless"):
        for g in GAPS:
            jobs.append((variant, "translate", g, methods, 0))
    for a in ROT_STEPS_DEG:
        jobs.append(("textured", "rotate", a, methods, 0))
    ctx = mp.get_context("spawn")
    with ctx.Pool(min(workers, len(jobs) + 1)) as pool:
        face = pool.apply_async(_gate_face_job, (7,))
        parts = pool.map(_condition_job, jobs)
        face = face.get()
    rows = [r for p in parts for r in p]
    sv = {}
    for tag in ("E_singular", "E_linear_singular"):  # singular values / largest, over the translation pairs
        a = np.array([r[tag] for r in rows if tag in r and r["kind"] == "translate"])
        sv[tag] = {"pairs": len(a), "s2_over_s1_median": float(np.median(a[:, 1])),
                   "s3_over_s1_median": float(np.median(a[:, 2])), "s3_over_s1_max": float(a[:, 2].max()),
                   "s3_over_s1_min": float(a[:, 2].min())}
    for r in rows:
        r.pop("E_linear_singular", None)
        r.pop("E_singular", None)
    lin = [r for r in rows if "rot_err_linear_deg" in r]
    res = {
        "image": [WIDTH, HEIGHT], "gaps": GAPS, "rotation_steps_deg": ROT_STEPS_DEG,
        "success_rule": f"rotation error < {SUCCESS_ROT_DEG} deg and translation direction error < {SUCCESS_T_DEG} deg",
        "table": summarize(rows), "pairs_total": len(rows), "rows": rows,
        "rank2_pairs": len(lin), "singular_values": sv, "gate_face": face, "workers": workers, "cpu_count": os.cpu_count(),
        "opencv": cv2.__version__, "wall_s": time.time() - t0,
    }
    fr = face["rows"]
    res["gate_face_summary"] = {k: float(np.nanmedian([r[k] for r in fr])) for k in fr[0] if k not in ("frame", "gate")}
    res["gate_face_summary_median_ci95"] = {k: med_ci(fr, k) for k in fr[0] if k not in ("frame", "gate")}
    res["gate_face_summary"]["cases"] = len(fr)
    out.mkdir(parents=True, exist_ok=True)
    (out / "features.json").write_text(json.dumps(res, indent=1))
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    args = ap.parse_args()
    res = run(args.out, args.workers)
    for r in res["table"]:
        if not r["ratio_test"] and r["method"] == "orb":
            pass
        print(f"{r['variant']:11s} {r['kind']:9s} {r['step']:5} {r['method']:4s} rt={int(r['ratio_test'])} "
              f"succ {r['success']}/{r['pairs']} kp {r['median_kp1']:.0f} m {r['median_matches']:.0f} "
              f"prec {r['median_precision']:.2f} inl {r['median_inliers_E']:.0f} R {r['median_rot_err_deg']:.2f} "
              f"t {r['median_t_err_deg']:.1f} scale {r['median_scale_rel_err']:.2f}")
    print(json.dumps(res["gate_face_summary"], indent=1), "wall", res["wall_s"])


if __name__ == "__main__":
    main()
