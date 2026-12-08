"""Part 2: calibration of the front camera with a rendered checkerboard and a known lens distortion.

    MUJOCO_GL=egl python -m integrations.drone_mujoco.perception.calibration --out DIR [--workers N]

MuJoCo renders a pure pinhole. A known Brown-Conrady distortion (k1, k2, p1, p2) goes on top with cv2.remap
(camera.distortion_maps). cv2.calibrateCamera then has to find K and the distortion again.
The experiment compares the reprojection RMS (what calibrateCamera reports) with the true error of the model
(camera.ray_error_px), over the number of views and for two degenerate view sets.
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
from integrations.drone_mujoco.perception import scenes
from integrations.drone_mujoco.perception import transforms as tf

WIDTH, HEIGHT = 640, 480
FOVY = 90.0  # the front camera of the course (course.FRONT_CAMERA_FOVY)
PAD = 120
TRUE_DIST = np.array([-0.30, 0.09, 0.0010, -0.0007])  # k1, k2, p1, p2: a wide-angle barrel lens
NOISE_SIGMA = 2.0  # grey levels of Gaussian sensor noise on the distorted image
PATTERN = (scenes.BOARD_COLS, scenes.BOARD_ROWS)
KINDS = {
    # tilt of the board normal against the view axis (deg), distance (m), board anywhere or only central
    "good": {"tilt": (10.0, 55.0), "dist": (0.22, 0.55), "central": False},
    "fronto_parallel": {"tilt": (0.0, 0.0), "dist": (0.22, 0.55), "central": False},
    "central_small": {"tilt": (10.0, 55.0), "dist": (0.45, 0.8), "central": True},
}


def true_K() -> np.ndarray:
    return cam.intrinsics(FOVY, WIDTH, HEIGHT)


def sample_view(rng: np.random.Generator, kind: str, K: np.ndarray, obj: np.ndarray) -> np.ndarray:
    """T_WC of a camera that sees all board corners (with the true distortion) inside the image."""
    cfg = KINDS[kind]
    for _ in range(10000):
        tilt = math.radians(rng.uniform(*cfg["tilt"]))
        az = rng.uniform(0, 2 * math.pi)
        d = rng.uniform(*cfg["dist"])
        eye = d * np.array([math.sin(tilt) * math.cos(az), math.sin(tilt) * math.sin(az), math.cos(tilt)])
        target = np.zeros(3)
        if cfg["tilt"][1] == 0.0:  # fronto-parallel: shift the camera, keep the axis on the board normal
            off = np.append(rng.uniform(-0.45, 0.45, 2), 0.0)
            eye, target = eye + off, target + off
        else:
            target[:2] = rng.uniform(-0.45, 0.45, 2)
        T_WC = tf.look_at(eye, target, up=(0.0, 1.0, 0.0), roll_deg=rng.uniform(-180, 180))
        R, t = tf.world_to_opencv(T_WC)
        uv, z = cam.project(K, R, t, obj, TRUE_DIST)
        if (z <= 0).any():
            continue
        m = 12
        if cfg["central"]:
            lo = np.array([WIDTH * 0.3, HEIGHT * 0.3])
            hi = np.array([WIDTH * 0.7, HEIGHT * 0.7])
        else:
            lo, hi = np.array([m, m]), np.array([WIDTH - 1 - m, HEIGHT - 1 - m])
        if (uv >= lo).all() and (uv <= hi).all():
            return T_WC
    raise RuntimeError("no view found")


class BoardRenderer:
    """Renders the checkerboard through the distorted front-camera lens."""

    def __init__(self) -> None:
        K = true_K()
        self.K = K
        Wp, Hp = WIDTH + 2 * PAD, HEIGHT + 2 * PAD
        self.model = mujoco.MjModel.from_xml_string(scenes.checkerboard_xml(width=Wp, height=Hp))
        self.model.cam_fovy[0] = cam.padded_fovy(K, HEIGHT, PAD)
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, Hp, Wp)
        self.maps = cam.distortion_maps(K, TRUE_DIST, WIDTH, HEIGHT, PAD)

    def render(self, T_WC: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
        self.model.cam_pos[0] = T_WC[:3, 3]
        self.model.cam_quat[0] = cam.mat_to_quat(T_WC[:3, :3])
        mujoco.mj_forward(self.model, self.data)
        self.renderer.update_scene(self.data, camera="calib")
        img = cam.apply_distortion(self.renderer.render(), self.maps)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY).astype(np.float32)
        if rng is not None and NOISE_SIGMA > 0:
            gray += rng.normal(0.0, NOISE_SIGMA, gray.shape)
        return np.clip(gray, 0, 255).astype(np.uint8)


def detect(gray: np.ndarray) -> np.ndarray | None:
    ok, corners = cv2.findChessboardCornersSB(gray, PATTERN, flags=cv2.CALIB_CB_EXHAUSTIVE | cv2.CALIB_CB_ACCURACY)
    return corners.reshape(-1, 2).astype(np.float64) if ok else None


def order_like(found: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """The detector may number the grid from any of its 4 outer corners: take the order that fits the truth.

    A real calibration fixes this with an asymmetric board (for example ChArUco); here the known board does it.
    """
    cols, rows = PATTERN
    g = found.reshape(rows, cols, 2)
    options = [g, g[:, ::-1], g[::-1], g[::-1, ::-1]]
    best = min(options, key=lambda o: np.linalg.norm(o.reshape(-1, 2) - truth))
    return best.reshape(-1, 2)


def _render_pool(args) -> list[dict]:
    kind, n, seed = args
    rng = np.random.default_rng(seed)
    br = BoardRenderer()
    obj = scenes.board_points()
    out = []
    while len(out) < n:
        T_WC = sample_view(rng, kind, br.K, obj)
        gray = br.render(T_WC, rng)
        R, t = tf.world_to_opencv(T_WC)
        truth, _ = cam.project(br.K, R, t, obj, TRUE_DIST)
        found = detect(gray)
        if found is None:
            out.append({"kind": kind, "found": False})
            continue
        found = order_like(found, truth)
        tilt = math.degrees(math.acos(abs(R[2, 2])))
        out.append({"kind": kind, "found": True, "corners": found, "truth": truth, "tilt_deg": tilt,
                    "R": R, "t": t})
    return out


def calibrate(views: list[dict], k3: bool = False, reject: bool = True) -> dict:
    """cv2.calibrateCamera, then one pass that drops views with a per-view RMS above 3 x the median (>= 0.5 px).

    The rejection uses only the image data, as a real calibration must. A wrong corner (the detector can
    lock onto a wrong grid position) otherwise pulls K and the distortion.
    """
    obj = scenes.board_points().astype(np.float32)
    flags = 0 if k3 else cv2.CALIB_FIX_K3
    crit = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 200, 1e-12)

    def run(vs):
        imgs = [v["corners"].astype(np.float32) for v in vs]
        rms, K, dist, rv, tv = cv2.calibrateCamera([obj] * len(vs), imgs, (WIDTH, HEIGHT), None, None,
                                                   flags=flags, criteria=crit)
        per = []
        for im, r, t in zip(imgs, rv, tv):
            p, _ = cv2.projectPoints(obj, r, t, K, dist)
            per.append(float(np.sqrt(np.mean(np.sum((p.reshape(-1, 2) - im) ** 2, 1)))))
        return rms, K, dist, np.array(per)

    rms, K, dist, per = run(views)
    dropped = 0
    if reject and len(views) > 3:
        keep = per <= max(3.0 * np.median(per), 0.5)
        if not keep.all() and keep.sum() >= 3:
            dropped = int((~keep).sum())
            rms, K, dist, per = run([v for v, k in zip(views, keep) if k])
    return {"rms": float(rms), "K": K, "dist": dist.ravel(), "dropped_views": dropped}


def heldout_rms(K, dist, views: list[dict]) -> float:
    """Median over held-out views of the per-view reprojection RMS (pose by solvePnP with the estimate).

    The median, not a pooled RMS: one view with a wrong corner would otherwise set the number for all.
    """
    obj = scenes.board_points()
    per = []
    for v in views:
        ok, rvec, tvec = cv2.solvePnP(obj, v["corners"], K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
        per.append(float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - v["corners"]) ** 2, axis=1)))))
    return float(np.median(per))


def model_errors(res: dict) -> dict:
    Kt = true_K()
    dist_t = np.append(TRUE_DIST, 0.0)
    ray = cam.ray_error_px(Kt, dist_t, res["K"], res["dist"], WIDTH, HEIGHT)
    u, v = np.meshgrid(np.arange(0, WIDTH, 8, dtype=float), np.arange(0, HEIGHT, 8, dtype=float))
    r = np.hypot(u.ravel() - Kt[0, 2], v.ravel() - Kt[1, 2])
    return {
        "rms": res["rms"],
        "ray_err_mean_px": float(ray.mean()),
        "ray_err_max_px": float(ray.max()),
        "ray_err_mean_r_lt_200_px": float(ray[r < 200].mean()),  # where the good views have most corners
        "ray_err_mean_r_ge_300_px": float(ray[r >= 300].mean()),  # image corners: no board corner there
        "f_err_pct": float(100 * (0.5 * (res["K"][0, 0] + res["K"][1, 1]) / Kt[0, 0] - 1)),
        "c_err_px": float(np.hypot(res["K"][0, 2] - Kt[0, 2], res["K"][1, 2] - Kt[1, 2])),
        "k1": float(res["dist"][0]), "k2": float(res["dist"][1]),
        "p1": float(res["dist"][2]), "p2": float(res["dist"][3]),
    }


def _calib_job(args) -> dict:
    views, test_views, k3, tag, n, rep = args
    r = calibrate(views, k3=k3)
    e = model_errors(r)
    e["heldout_rms"] = heldout_rms(r["K"], r["dist"], test_views)
    e["dropped_views"] = r["dropped_views"]
    e.update({"set": tag, "n_views": n, "rep": rep, "k3_free": k3})
    return e


def median_ci95(a: np.ndarray) -> list:
    """Distribution-free 95 % interval of the median: order statistics j and n - j + 1 (binomial, p = 0.5)."""
    from scipy.stats import binom

    a = np.sort(a)
    j = max(int(binom.ppf(0.025, len(a), 0.5)), 1)
    return [float(a[j - 1]), float(a[len(a) - j])]


def radial_bias(views: list[dict]) -> list[dict]:
    """Mean radial component of (detected - true) corner, by distance from the image centre (median-of-view filter).

    Views with a corner error above 2 px (a wrong corner) are left out.
    """
    c = np.array([(WIDTH - 1) / 2, (HEIGHT - 1) / 2])
    d, r = [], []
    for v in views:
        e = v["corners"] - v["truth"]
        if np.linalg.norm(e, axis=1).max() > 2.0:
            continue
        rad = v["truth"] - c
        rn = np.linalg.norm(rad, axis=1)
        d.append((e * rad).sum(1) / np.maximum(rn, 1e-9))
        r.append(rn)
    d, r = np.concatenate(d), np.concatenate(r)
    out = []
    for lo, hi in ((0, 100), (100, 200), (200, 300), (300, 400)):
        s = (r >= lo) & (r < hi)
        if s.sum() > 10:
            m = d[s]
            h = 1.96 * m.std(ddof=1) / math.sqrt(len(m))
            out.append({"radius_px": [lo, hi], "corners": int(s.sum()), "mean_px": float(m.mean()),
                        "ci95": [float(m.mean() - h), float(m.mean() + h)]})
    return out


def summarize(rows: list[dict], key: str) -> dict:
    a = np.array([r[key] for r in rows])
    return {"median": float(np.median(a)), "median_ci95": median_ci95(a), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "mean": float(a.mean())}


def run(out: Path, workers: int, reps: int, seed: int = 0) -> dict:
    t0 = time.time()
    ctx = mp.get_context("spawn")
    plan = [("good", 150), ("fronto_parallel", 40), ("central_small", 40)]
    tasks = []
    for ki, (kind, n) in enumerate(plan):  # split each pool over the workers
        per = max(1, math.ceil(n / max(1, workers // len(plan))))
        k = 0
        while k * per < n:
            tasks.append((kind, min(per, n - k * per), seed * 100000 + ki * 1000 + k))
            k += 1
    with ctx.Pool(workers) as pool:
        pools = pool.map(_render_pool, tasks)
    views = {k: [] for k, _ in plan}
    for p in pools:
        for v in p:
            views[v["kind"]].append(v)
    detection = {}
    for k, vs in views.items():
        ok = [v for v in vs if v["found"]]
        err = np.concatenate([np.linalg.norm(v["corners"] - v["truth"], axis=1) for v in ok])
        detection[k] = {"rendered": len(vs), "found": len(ok), "corner_err_px_mean": float(err.mean()),
                        "corner_err_px_p95": float(np.percentile(err, 95)), "corner_err_px_max": float(err.max()),
                        "radial_bias_px": radial_bias(ok)}
        views[k] = ok
    rng = np.random.default_rng(seed + 1)
    good = views["good"]
    rng.shuffle(good)
    test_views, train_pool = good[:30], good[30:]
    jobs = []
    for n in (2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 80):
        for rep in range(reps):
            sub = [train_pool[i] for i in rng.choice(len(train_pool), n, replace=False)]
            jobs.append((sub, test_views, False, "good", n, rep))
            if n in (5, 10, 30):
                jobs.append((sub, test_views, True, "good", n, rep))
    for kind in ("fronto_parallel", "central_small"):
        for n in (5, 10, 30):
            for rep in range(reps):
                sub = [views[kind][i] for i in rng.choice(len(views[kind]), n, replace=False)]
                jobs.append((sub, test_views, False, kind, n, rep))
    with ctx.Pool(workers) as pool:
        rows = pool.map(_calib_job, jobs)
    table = []
    for tag in ("good", "fronto_parallel", "central_small"):
        for k3 in (False, True):
            for n in sorted({r["n_views"] for r in rows if r["set"] == tag and r["k3_free"] == k3}):
                sel = [r for r in rows if r["set"] == tag and r["k3_free"] == k3 and r["n_views"] == n]
                table.append({"set": tag, "k3_free": k3, "n_views": n, "reps": len(sel),
                              **{key: summarize(sel, key) for key in
                                 ("rms", "heldout_rms", "ray_err_mean_px", "ray_err_max_px", "ray_err_mean_r_lt_200_px",
                                  "ray_err_mean_r_ge_300_px", "f_err_pct", "c_err_px",
                                  "k1", "k2")},
                              "dropped_views_total": int(sum(r["dropped_views"] for r in sel))})
    res = {
        "image": [WIDTH, HEIGHT], "fovy_deg": FOVY, "K_true": true_K().tolist(), "dist_true": TRUE_DIST.tolist(),
        "pattern_inner_corners": list(PATTERN), "square_m": scenes.BOARD_SQUARE, "noise_sigma_grey": NOISE_SIGMA,
        "detector": "cv2.findChessboardCornersSB, EXHAUSTIVE | ACCURACY", "flags_default": "CALIB_FIX_K3",
        "detection": detection, "heldout_views": len(test_views), "train_pool": len(train_pool),
        "table": table, "rows": rows, "workers": workers, "cpu_count": os.cpu_count(),
        "opencv": cv2.__version__, "mujoco": mujoco.__version__,
        "mujoco_native_distortion": native_distortion_check(),
    }
    res["wall_s"] = time.time() - t0
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration.json").write_text(json.dumps(res, indent=1))
    return res


def native_distortion_check(n_views: int = 20, seed: int = 7) -> dict:
    """Render the board with the camera attribute distortion="k1 k2 p1 p2" of MuJoCo 4.1 (no remap).

    Compares the detected corners with the pinhole and with the distorted projection, by image radius.
    """
    K, d = true_K(), TRUE_DIST
    xml = scenes.checkerboard_xml(width=WIDTH, height=HEIGHT).replace(
        'fovy="90"/>', 'fovy="90" distortion="%s"/>' % " ".join(f"{v:g}" for v in d))
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
    obj = scenes.board_points()
    rng = np.random.default_rng(seed)
    rows, found = [], 0
    for _ in range(n_views):
        T = sample_view(rng, "good", K, obj)
        model.cam_pos[0] = T[:3, 3]
        model.cam_quat[0] = cam.mat_to_quat(T[:3, :3])
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera="calib")
        c = detect(cv2.cvtColor(renderer.render(), cv2.COLOR_RGB2GRAY))
        R, t = cam.extrinsics_from_mj(T[:3, 3], T[:3, :3])
        pin, _ = cam.project(K, R, t, obj)
        dis, _ = cam.project(K, R, t, obj, d)
        if c is None:
            continue
        found += 1
        c = order_like(c, pin)
        r = np.linalg.norm((pin - K[:2, 2]) / K[0, 0], axis=1)
        rows.append(np.c_[r, np.linalg.norm(c - pin, axis=1), np.linalg.norm(c - dis, axis=1)])
    renderer.close()
    A = np.concatenate(rows)
    bins = []
    for lo, hi in ((0.0, 0.3), (0.3, 0.6), (0.6, 0.9), (0.9, 2.0)):
        s = (A[:, 0] >= lo) & (A[:, 0] < hi)
        if s.any():
            bins.append({"r_norm": [lo, hi], "corners": int(s.sum()), "to_pinhole_px_mean": float(A[s, 1].mean()),
                         "to_distorted_px_mean": float(A[s, 2].mean())})
    return {"views": n_views, "found": found, "cam_distortion_in_model": model.cam_distortion[0][:4].tolist(),
            "renderer": "mujoco.Renderer (OpenGL, offscreen)", "by_radius": bins}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()
    res = run(args.out, args.workers, args.reps)
    for row in res["table"]:
        print(row["set"], "k3" if row["k3_free"] else "  ", row["n_views"],
              "rms %.3f held %.3f ray %.2f/%.2f f %.2f%%" % (row["rms"]["median"], row["heldout_rms"]["median"],
                                                          row["ray_err_mean_px"]["median"],
                                                          row["ray_err_max_px"]["median"], row["f_err_pct"]["median"]))
    print(json.dumps(res["detection"], indent=1), "wall", res["wall_s"])


if __name__ == "__main__":
    main()
