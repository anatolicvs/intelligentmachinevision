"""Measurements of the OpenReal2Sim lesson. CPU only.

    python -m real2sim2real.openreal2sim.experiments [--workers 32] [--parts pose rest motion retarget]

Output: real2sim2real/results/openreal2sim_tricks.json (one key for each part). figures.py draws the figures.

pose      three objects, photographed by MuJoCo with light and shadow. Each starts in one of four twin poses, one of
          them right, with a small extra error. Compared: the start, ICP on the depth points, render-and-compare with fewer or more terms.
rest      the synthetic tabletop with disturbed object poses. Compared: no repair, lift out of the plane only,
          box rule, hull rule, hull with neighbour rule. Measure: the 5 s settle test of the export stage.
motion    the stapler moves and turns before a fixed camera; mask and depth come from renders, the pose tracker is the
          truth plus a declared drift. Compared: tracked, simple and hybrid trajectory.
retarget  a demonstrated path with new ends: the upstream rule per axis against the rule by path length.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np

from ..core import frames as Fr
from ..core import placement as P
from ..core.bundle import SceneBundle
from ..core.geometry import rotation_angle_deg
from . import motion as M

RESULTS = Path(__file__).resolve().parents[1] / "results" / "openreal2sim_tricks.json"
UP = np.array([0.0, 0.0, 1.0])
W, H, FOVY = 320, 240, 45.0

# Boxes and cylinders of each object: (type, half sizes or (radius, half height), centre, colour). Bottom at z = 0.
OBJECTS = {
    "remote": [("box", (0.08, 0.022, 0.010), (0, 0, 0.010), (50, 52, 60)),
               ("box", (0.012, 0.014, 0.003), (0.055, 0, 0.022), (205, 45, 35)),
               ("box", (0.030, 0.014, 0.002), (-0.030, 0, 0.021), (190, 190, 185))],
    "mug": [("cylinder", (0.038, 0.045), (0, 0, 0.045), (60, 110, 180)),
            ("box", (0.014, 0.005, 0.028), (0.050, 0, 0.048), (60, 110, 180)),
            ("box", (0.002, 0.018, 0.018), (-0.037, 0, 0.045), (235, 215, 90))],
    "stapler": [("box", (0.070, 0.018, 0.006), (0, 0, 0.006), (40, 40, 42)),
                ("box", (0.062, 0.015, 0.014), (-0.006, 0, 0.034), (180, 60, 60)),
                ("box", (0.010, 0.015, 0.008), (-0.058, 0, 0.016), (180, 60, 60))],
}


def object_mesh(name: str):
    import trimesh
    V, F, C, n = [], [], [], 0
    for kind, size, pos, rgb in OBJECTS[name]:
        m = trimesh.creation.box(2 * np.array(size)) if kind == "box" else \
            trimesh.creation.cylinder(size[0], 2 * size[1], sections=32)
        V.append(m.vertices + pos)
        F.append(m.faces + n)
        C.append(np.repeat([rgb], len(m.faces), 0))
        n += len(m.vertices)
    return np.concatenate(V), np.concatenate(F), np.concatenate(C).astype(float)


def photos(name: str, yaw_deg: float, seed: int, n: int = 5) -> list[P.View]:
    """Pictures of the object on a table: MuJoCo light and shadow, noisy depth with a scale error of 2 %."""
    import mujoco
    rng = np.random.default_rng(seed)
    geoms = "".join(
        f'<geom type="{k}" size="{" ".join(map(str, s))}" pos="{" ".join(map(str, p))}" '
        f'rgba="{" ".join(f"{c / 255:.3f}" for c in rgb)} 1"/>' for k, s, p, rgb in OBJECTS[name])
    a = np.radians(yaw_deg) / 2
    m = mujoco.MjModel.from_xml_string(f"""<mujoco><visual><global offwidth="{W}" offheight="{H}"/>
      <headlight ambient=".35 .35 .35" diffuse=".35 .35 .35"/></visual><worldbody>
      <light pos=".6 -.4 1.2" dir="-.45 .3 -.9" diffuse=".7 .68 .6"/>
      <geom name="table" type="box" size=".6 .6 .02" pos="0 0 -.02" rgba=".62 .5 .36 1"/>
      <body name="obj" quat="{np.cos(a)} 0 0 {np.sin(a)}">{geoms}</body></worldbody></mujoco>""")
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fy = 0.5 * H / np.tan(np.radians(FOVY) / 2)
    K = np.array([[fy, 0, (W - 1) / 2], [0, fy, (H - 1) / 2], [0, 0, 1]])
    out, table = [], m.geom("table").id
    with mujoco.Renderer(m, H, W) as r:
        for i in range(n):
            az = np.radians(-90 + 60 * (i / max(n - 1, 1) - 0.5) + rng.normal(0, 3))
            eye = np.array([0.45 * np.cos(az), 0.45 * np.sin(az), 0.36 + rng.normal(0, 0.02)])
            T = Fr.look_at_opencv(eye, np.array([0, 0, 0.02]))
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            m.vis.global_.fovy = FOVY
            look = np.array([0, 0, 0.02]) - eye
            dist = float(np.linalg.norm(look))
            cam.lookat, cam.distance = [0, 0, 0.02], dist
            cam.azimuth = float(np.degrees(np.arctan2(look[1], look[0])))
            cam.elevation = float(np.degrees(np.arcsin(look[2] / dist)))
            r.update_scene(d, cam)
            rgb = r.render().astype(float)
            r.enable_depth_rendering()
            r.update_scene(d, cam)
            depth = r.render().copy()
            r.disable_depth_rendering()
            r.enable_segmentation_rendering()
            r.update_scene(d, cam)
            seg = r.render()[..., 0]
            r.disable_segmentation_rendering()
            depth = depth * 1.02 + rng.normal(0, 0.003, depth.shape)
            out.append(P.View(rgb, depth, (seg >= 0) & (seg != table), K, np.linalg.inv(T)))
    return out


def pose_error(T: np.ndarray, V: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """Angle and centre distance between T(V) and truth, for the same vertex order."""
    from ..core.geometry import umeyama
    s = umeyama(P.move(T, V), truth, with_scale=False)
    return rotation_angle_deg(s.R), float(np.linalg.norm(P.move(T, V).mean(0) - truth.mean(0)))


# label: (photos, finalists, changes of the scorer)
VARIANTS = {"ours": (5, 3, {}), "ours, 1 photo": (1, 3, {}),
            "ours, outline only": (5, 3, {"weights": {"silhouette": 1.0, "colour": 0.0, "depth": 0.0}}),
            "ours, colour per channel": (5, 3, {"per_channel": True}), "ours, choose before refine": (5, 1, {}),
            "upstream rules": (5, 1, {"per_channel": True, "pivot": "vertices"})}


def _pose_trial(job) -> list[dict]:
    os.environ.setdefault("MUJOCO_GL", "egl")
    import trimesh
    name, seed = job
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    V0, F, C = object_mesh(name)
    yaw = float(rng.uniform(0, 360))
    truth = P.move(P.about(P.turn(UP, yaw), np.zeros(3)), V0)
    views = photos(name, yaw, seed)
    twins = P.twin_rotations(truth, UP)
    twin, R = twins[seed % len(twins)]
    c = P.box_centre(truth)  # a wrong twin that fits the mask shares the box, not the vertex mean
    axis = rng.normal(size=3)
    start = P.shift(rng.normal(0, 0.006, 3)) @ P.about(P.turn(axis, rng.uniform(3, 12)) @ R, c)
    S = P.move(start, truth)
    rows = [{"method": "start", "T": np.eye(4), "s": 0.0}]
    t = time.time()
    v = views[len(views) // 2]
    ys, xs = np.nonzero(v.mask)
    X = np.linalg.solve(v.K, np.stack([xs, ys, np.ones(len(xs))])) * v.depth[ys, xs]
    cloud = P.move(np.linalg.inv(v.T_cw), X.T)
    pts, _ = trimesh.sample.sample_surface(trimesh.Trimesh(S, F, process=False), 3000, seed=seed)
    T0 = P.shift(cloud.mean(0) - pts.mean(0))
    T_icp = trimesh.registration.icp(P.move(T0, pts), cloud, max_iterations=50, scale=False, reflection=False)[0]
    rows.append({"method": "ICP on depth points", "T": T_icp @ T0, "s": time.time() - t})
    for label, (n, finalists, change) in VARIANTS.items():
        t = time.time()
        use = views if n == len(views) else [views[len(views) // 2]]
        sc = P.Scorer(S, F, C, use, **change)
        _, T, _ = P.choose_twin(sc, UP, finalists)
        T, _ = P.refine(sc, T)
        rows.append({"method": label, "T": T, "s": time.time() - t})
    out = []
    for r in rows:
        deg, m = pose_error(r["T"], S, truth)
        out.append({"object": name, "seed": seed, "start_twin": twin, "method": r["method"], "turn_error_deg": deg,
                    "shift_error_m": m, "seconds": r["s"], "right_way_round": bool(deg < 45)})
    return out


# -- rest --------------------------------------------------------------------------------------
def disturb(b: SceneBundle, rng, tilt_deg: float, height_m: float, xy_m: float = 0.005) -> None:
    """assets/assets.disturbed: the true assets, each object tilted, shifted and lifted or sunk at random."""
    from ..plugins.assets_rest import _pose, _set_pose
    src, dst = b.stage_dir("assets", "assets.truth"), b.root / "assets" / "assets.disturbed"
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=shutil.ignore_patterns("result.json", "log.txt"))
    inst = json.loads((src / "instances.json").read_text())
    for o in inst["objects"]:
        if o["id"] == "table":
            continue
        T = _pose(o)
        az = rng.uniform(0, 2 * np.pi)
        tilt = P.about(P.turn([np.cos(az), np.sin(az), 0], rng.uniform(0, tilt_deg)), T[:3, 3])
        _set_pose(o, P.shift([*rng.uniform(-xy_m, xy_m, 2), rng.uniform(-height_m, height_m)]) @ tilt @ T)
    (dst / "instances.json").write_text(json.dumps(inst, indent=1) + "\n")


REPAIRS = {"no repair": None, "lift out of the table only": {"max_turn_deg": -1.0},
           "rest, box face, gap rule (upstream)": {"support_face": "box", "free_drop_m": 0.0},
           "rest, hull face, gap rule": {"free_drop_m": 0.0}, "rest, hull face, neighbour rule": {}}


def _rest_trial(job) -> list[dict]:
    from ..plugins import assets_rest, export, oracle
    base, seed = job
    rng, rows = np.random.default_rng([11, seed]), []
    defaults = {"base": "assets.disturbed", "twins": False, "n_views": 5, "support_min_width_m": 0.3,
                "clearance_m": 0.0005, "max_turn_deg": 45.0, "max_gap_fraction": 0.2, "free_drop_m": 0.05, "support_face": "hull"}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp) / "s"
        shutil.copytree(base, root)
        b = SceneBundle(root)
        disturb(b, rng, 15.0, 0.02)
        for label, params in REPAIRS.items():
            name = "assets.disturbed"
            if params is not None:
                name = "assets.rest"
                shutil.rmtree(root / "assets" / name, ignore_errors=True)
                (root / "assets" / name).mkdir()
                assets_rest.rest(root, root / "assets" / name, {**defaults, **params})
            b.select("assets", name)
            for stage, plug, fn in (("physics", "physics.truth", oracle.physics_truth),
                                    ("curate", "curate.truth", oracle.curate_truth)):
                (root / stage / plug).mkdir(parents=True, exist_ok=True)
                fn(root, root / stage / plug, {})
                b.select(stage, plug)
            out = root / "export" / "export.mujoco_urdf"
            shutil.rmtree(out, ignore_errors=True)
            out.mkdir(parents=True)
            export.mujoco_urdf(root, out, {"settle_seconds": 5.0})
            rep = json.loads((out / "sim_report.json").read_text())
            rows.append({"seed": seed, "repair": label, "all_stable": rep["all_stable"],
                         "stable": sum(r["stable"] for r in rep["bodies"]), "objects": len(rep["bodies"]),
                         "max_shift_m": max(r["shift_m"] for r in rep["bodies"]),
                         "max_turn_deg": max(r["turn_deg"] for r in rep["bodies"])})
    return rows


# -- motion ------------------------------------------------------------------------------------
def _motion_trial(job) -> dict:
    turn_total, step, seed = job
    rng = np.random.default_rng([5, seed])
    V, F, C = object_mesh("stapler")
    n = 25
    fy = 0.5 * H / np.tan(np.radians(FOVY) / 2)
    K = np.array([[fy, 0, (W - 1) / 2], [0, fy, (H - 1) / 2], [0, 0, 1]])
    T_wc = Fr.look_at_opencv(np.array([0.05, -0.55, 0.45]), np.array([0.05, 0, 0.05]))
    T_cw = np.linalg.inv(T_wc)
    s = np.linspace(0, 1, n)
    x0 = V.mean(0)
    end = np.array([0.15, rng.uniform(-0.05, 0.05), 0])
    truth = np.stack([P.shift(a * end + [0, 0, 0.1 * np.sin(np.pi * a)]) @ P.about(P.turn(UP, turn_total * a), x0) for a in s])
    centres = []
    for D in truth:
        _, d = P.rasterize(P.move(T_cw @ D, V), F, C, K, W, H)
        mask = d > 0
        c = M.masked_centre(np.where(mask, d + rng.normal(0, 0.003, d.shape), 0), mask, K)
        centres.append(None if c is None else P.move(T_wc, c[None])[0])
    centres = M.fill_gaps(centres)
    ray = truth[:, :3, 3] + x0 - T_wc[:3, 3]
    ray /= np.linalg.norm(ray, axis=1, keepdims=True)
    drift = np.cumsum(rng.normal(0.0, step, n))  # declared error of the tracker: a random walk along the view ray
    drift -= drift[0]
    tracked = np.stack([P.shift(e * r) @ D @ P.about(P.turn(rng.normal(size=3), rng.normal(0, 1.0)), x0)
                        for e, r, D in zip(drift, ray, truth)])
    tracked = tracked @ np.linalg.inv(tracked[0])
    out = {"turn_total_deg": turn_total, "drift_step_m": step, "seed": seed}
    p = (truth @ np.r_[x0, 1])[:, :3]
    for name, D in (("tracked", tracked), ("simple", M.simple_trajectory(centres)),
                    ("hybrid", M.hybrid_trajectory(tracked, centres))):
        q = (D @ np.r_[x0, 1])[:, :3]
        out[f"{name}_shift_m"] = float(np.sqrt(np.mean(np.sum((q - p) ** 2, 1))))
        out[f"{name}_turn_deg"] = float(np.mean([rotation_angle_deg(a[:3, :3] @ b[:3, :3].T) for a, b in zip(D, truth)]))
    return out


def _summary(x) -> dict:
    x = np.asarray(x, float)
    return {"median": float(np.median(x)), "p10": float(np.percentile(x, 10)), "p90": float(np.percentile(x, 90)), "n": len(x)}


def run_pose(pool, n: int) -> dict:
    from ..policy.rollout import wilson
    rows = [r for t in pool.imap_unordered(_pose_trial, [(o, 100 + s) for s in range(n) for o in OBJECTS]) for r in t]
    rows.sort(key=lambda r: (r["object"], r["seed"]))
    table = []
    for m in dict.fromkeys(r["method"] for r in rows):
        sel = [r for r in rows if r["method"] == m]
        k = sum(r["right_way_round"] for r in sel)
        table.append({"method": m, "right_way_round": k, "n": len(sel), "wilson95": list(wilson(k, len(sel))),
                      "turn_error_deg": _summary([r["turn_error_deg"] for r in sel]),
                      "shift_error_mm": _summary([1000 * r["shift_error_m"] for r in sel]),
                      "seconds": _summary([r["seconds"] for r in sel]),
                      "by_object": {o: f"{sum(r['right_way_round'] for r in sel if r['object'] == o)}/"
                                       f"{sum(r['object'] == o for r in sel)}" for o in OBJECTS}})
    return {"table": table, "rows": rows}


def run_rest(pool, n: int, tmp: Path) -> dict:
    from ..core import dispatch
    from ..policy.rollout import wilson
    b = SceneBundle(tmp / "base").create()
    dispatch.run(b, "capture.synthetic", {"n_frames": 2, "width": 64, "height": 48})
    dispatch.run(b, "assets.truth")
    rows = [r for t in pool.imap_unordered(_rest_trial, [(str(b.root), s) for s in range(n)]) for r in t]
    rows.sort(key=lambda r: r["seed"])
    table = []
    for m in REPAIRS:
        sel = [r for r in rows if r["repair"] == m]
        k = sum(r["all_stable"] for r in sel)
        table.append({"repair": m, "scenes_stable": k, "n": len(sel), "wilson95": list(wilson(k, len(sel))),
                      "objects_stable": sum(r["stable"] for r in sel), "objects": sum(r["objects"] for r in sel),
                      "max_shift_mm": _summary([1000 * r["max_shift_m"] for r in sel]),
                      "max_turn_deg": _summary([r["max_turn_deg"] for r in sel])})
    return {"disturbance": {"tilt_deg": "0 to 15", "height_mm": "-20 to 20", "xy_mm": "-5 to 5"}, "table": table, "rows": rows}


def run_motion(pool, n: int) -> dict:
    rows = pool.map(_motion_trial, [(t, e, s) for e in (0.006, 0.02) for t in (0, 45, 120) for s in range(n)])
    table = [{"drift_step_m": e, "turn_total_deg": t,
              **{k: _summary([r[k] for r in rows if (r["turn_total_deg"], r["drift_step_m"]) == (t, e)])
                 for k in rows[0] if k.startswith(("tracked", "simple", "hybrid"))}}
             for e in (0.006, 0.02) for t in (0, 45, 120)]
    return {"tracker_error": "random walk along the view ray, drift_step_m per frame; 1 degree of turn noise", "table": table}


def run_retarget() -> dict:
    from . import upstream as U
    if not U.available():
        return {"skipped": "submodule OpenReal2Sim is not checked out"}
    up, t, rows = U.retargeter(), np.linspace(0, 1, 41), []
    goal = P.shift([0, 0.10, 0])
    for back in (0.1, 0.03, 0.01, 0.004, 0.001):
        D = np.stack([P.shift([0.2 * a, 0.03 * np.sin(np.pi * a) + back * a, 0.15 * np.sin(np.pi * a)]) for a in t])
        a = up.compute_new_traj(np.eye(4), goal, D)[:, 1, 3]
        b = M.retarget(D, np.eye(4), goal, np.zeros(3))[:, 1, 3]
        rows.append({"net_y_of_demo_m": back, "goal_y_m": back + 0.10, "per_axis_max_y_m": float(a.max()),
                     "path_length_max_y_m": float(b.max())})
    return {"demo": "20 cm along x, 15 cm arch, y leaves by 3 cm and returns", "table": rows}


def save(res: dict, path: Path) -> None:
    """One line for each row, numbers with six decimals: the file stays small enough to read in a diff."""
    def r(x):
        if isinstance(x, dict):
            return {k: r(v) for k, v in x.items()}
        return [r(v) for v in x] if isinstance(x, (list, tuple)) else round(x, 6) if isinstance(x, float) else x
    parts = []
    for name, part in res.items():
        rows = [f"  {json.dumps(k)}: " + ("[\n   " + ",\n   ".join(json.dumps(r(q)) for q in v) + "\n  ]"
                                         if isinstance(v, list) else json.dumps(r(v))) for k, v in part.items()]
        parts.append(f" {json.dumps(name)}: {{\n" + ",\n".join(rows) + "\n }")
    path.write_text("{\n" + ",\n".join(parts) + "\n}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=min(48, os.cpu_count() or 1))
    ap.add_argument("--parts", nargs="*", default=["pose", "rest", "motion", "retarget"])
    ap.add_argument("--n-pose", type=int, default=40, help="starts for each object")
    ap.add_argument("--n-rest", type=int, default=100)
    ap.add_argument("--n-motion", type=int, default=40)
    ap.add_argument("--out", type=Path, default=RESULTS)
    a = ap.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[v] = "1"
    os.environ.setdefault("MUJOCO_GL", "egl")
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    with mp.get_context("spawn").Pool(a.workers) as pool, tempfile.TemporaryDirectory() as tmp:
        for part in a.parts:
            t = time.time()
            res[part] = {"pose": lambda: run_pose(pool, a.n_pose), "rest": lambda: run_rest(pool, a.n_rest, Path(tmp)),
                         "motion": lambda: run_motion(pool, a.n_motion), "retarget": run_retarget}[part]()
            res[part]["wall_seconds"] = round(time.time() - t, 1)
            print(f"[{part}] {res[part]['wall_seconds']} s")
            for row in res[part].get("table", []):
                print("  ", json.dumps(row))
    save(res, a.out)
    print(a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
