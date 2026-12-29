"""Mip-NeRF 360 scenario: a robot takes an object off its support and holds it (remove and hold).

    python -m real2sim2real.experiments.mipnerf360_hold prepare --scene counter --root DIR
    python -m real2sim2real.experiments.mipnerf360_hold feasibility --root DIR --out FILE
    python -m real2sim2real.experiments.mipnerf360_hold robot --scene-dir DIR/counter --robot tidybot --target white_candle
    python -m real2sim2real.experiments.mipnerf360_hold expert --scene-dir DIR/counter --robot tidybot --out FILE
    python -m real2sim2real.experiments.mipnerf360_hold summary --scene-dir DIR/counter --out FILE
    python -m real2sim2real.experiments.mipnerf360_hold widthbench --root DIR --out FILE

From the repository root, in the core environment. The stored files: results/mipnerf360_<scene>_<robot>.json (expert),
results/mipnerf360_<scene>_scene.json (summary) and results/mipnerf360_width_bench.json (widthbench).
Data: the 360_v2 scenes of Mip-NeRF 360 (Barron et al., CVPR 2022, arXiv 2111.12077) in
$IMV_DATA/real2sim2real/mipnerf360/360_v2/<scene>/ (images_4, sparse/0). The page states no license, so the results
files hold numbers only.

prepare      capture.images (images_4) -> poses.colmap_model (the shipped COLMAP model) -> metric.mono_depth
             -> recon.gsplat -> recon.splat_depth -> segment.florence_sam2 -> assets.hull_visible (carving on the
             splat depth) -> physics.table -> curate.geometric -> export.mujoco_urdf.
             Writes prepare_report.json in the scene folder.
feasibility  For each object of each prepared scene: metric extents, the narrowest width against the hands,
             the estimated mass against the measured grip, the TidyBot reach band from a free base pose, and
             the scale check (support height against the usual furniture height).
robot        robot.tidybot or robot.g1 with task_type remove_and_hold.
expert       The scripted expert on the recorded seeds 0-49 and on 200 held-out seeds (1000-1199), Wilson
             95 % interval, settle report, audit, data checksum.
summary      The result of the selected plugin of each stage, the asset report and the settle report of a scene.
widthbench   Which cylinder widths each hand can remove and hold, on the synthetic tabletop.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

from ..core import dispatch  # noqa: E402
from ..core.bundle import SceneBundle  # noqa: E402
from ..core.registry import PluginSpec  # noqa: E402
from ..plugins.robot_tidybot import _json  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("IMV_DATA", Path.home() / "imv_data")).expanduser() / "real2sim2real" / "mipnerf360" / "360_v2"

# Florence-2 labels for each scene: the support first, then candidate targets and other objects on it.
# table_height_m: the floor prior of metric.mono_depth when no floor plane is seen.
# usual_height_m: the height range of that furniture from a standard (the scale check), None if unknown.
# known_object: an object of known size (manufacturer page) for a second scale check.
SCENES = {
    "kitchen": {"labels": ["wooden table", "yellow lego bulldozer", "white plastic bottle"],
                "target": "bulldozer", "table_height_m": 0.75, "usual_height_m": None},
    "counter": {"labels": ["kitchen counter", "white candle", "tin can", "red gravy tub", "coconut oil jar",
                           "wooden fruit bowl"],
                "target": "candle", "table_height_m": 0.90, "usual_height_m": [0.85, 1.00],
                "assets": {"exclude": ["oil_jar", "gravy_tub"]},
                "known_object": {"id": "tin_can", "height_m": 0.110, "footprint_m": [0.073, 0.073],
                                 "source": "a 400 g food can (the scene shows a 400 g tin of chopped tomatoes): "
                                           "73 x 110 mm, can size 300 x 405 (canseamers.com can standards table)"}},
    "bonsai": {"labels": ["small table", "lego bonsai tree"], "target": "bonsai", "table_height_m": 0.60,
               "usual_height_m": None,
               "known_object": {"id": "bonsai_tree", "height_m": 0.18, "footprint_m": [0.20, 0.21],
                                "source": "LEGO 10281 Bonsai Tree product page (lego.com): H 18 cm, W 20 cm, D 21 cm"}},
    "room": {"labels": ["side table", "glass carafe", "metal bowl", "drinking glass"], "target": "carafe",
             "table_height_m": 0.55, "usual_height_m": None},
    "garden": {"labels": ["round wooden table", "wooden vase"], "target": "vase", "table_height_m": 0.75,
               "usual_height_m": None},
}
FURNITURE_SOURCE = ("EN 1116 fixed worktop heights 850, 900 or 950 mm, each +0 to +50 mm (CATAS summary of "
                    "UNI EN 1116), so 0.85 to 1.00 m")

TIDYBOT_MAX_WIDTH_M = 0.075  # robots/tidybot.py: the expert grasps up to OPEN_GAP_M - 0.01


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read())
    return h.hexdigest()


def data_checksum(src: Path) -> dict:
    """SHA-256 of the shipped COLMAP model files and of the sorted list of image names with their sizes."""
    sparse = src / "sparse" / "0"
    files = {p.name: _sha256(p) for p in sorted(sparse.glob("*.bin"))}
    imgs = sorted((src / "images_4").iterdir())
    listing = "\n".join(f"{p.name} {p.stat().st_size}" for p in imgs).encode()
    return {"sparse_0": files, "images_4_listing_sha256": hashlib.sha256(listing).hexdigest(), "images_4": len(imgs)}


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short=12", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


# -- prepare -------------------------------------------------------------------------------------
ASSETS = {"depth_from": "recon/recon.splat_depth", "min_inside": 0.5}  # params of assets.hull_visible


def prepare(scene: str, root: Path, max_frames: int = 300, recon_steps: int = 7000, resume: bool = True,
            data: Path = DATA) -> dict:
    """The chain from the photos to an exported scene. The hulls use the splat depth. On the counter, the median
    log difference to the structure-from-motion points is 0.018 for the splat depth and 0.056 for the monocular
    depth of the metric stage (results/mipnerf360_counter_scene.json, recon.splat_depth)."""
    cfg = SCENES[scene]
    src = data / scene
    b = SceneBundle(root / scene)
    if not b.manifest_path.exists():
        b.create(meta={"source": f"Mip-NeRF 360 360_v2/{scene}", "frames": "images_4"})
    labels = cfg["labels"]
    chain = [("capture.images", {"path": str(src / "images_4"), "max_frames": max_frames}),
             ("poses.colmap_model", {"model": str(src / "sparse" / "0"), "images": str(src / "images_4"),
                                     "max_frames": max_frames}),
             ("metric.mono_depth", {"table_height_m": cfg["table_height_m"]})]
    tb = os.environ.get("TENSORBOARD_ROOT")
    recon = {"steps": recon_steps, "depth_weight": 0.05}
    if tb:
        recon["tensorboard_dir"] = str(Path(tb) / "real2sim2real" / f"mip360_{scene}_{os.environ.get('SLURM_JOB_ID', 'local')}")
    chain += [("recon.gsplat", recon), ("recon.splat_depth", {}),
              ("segment.florence_sam2", {"labels": labels}), ("assets.hull_visible", {**ASSETS, **cfg.get("assets", {})}),
              ("physics.table", {}), ("curate.geometric", {"target": cfg["target"]}), ("export.mujoco_urdf", {})]
    res = {}
    for plugin, params in chain:
        stage = plugin.split(".")[0]
        if resume and b.done(stage, plugin):
            res[plugin] = {"result": "done before", "seconds": 0.0}
            continue
        t = time.time()
        sel = plugin != "recon.splat_depth"  # the splat stays the selected recon output
        res[plugin] = {"result": dispatch.run(b, plugin, params, select=sel), "seconds": round(time.time() - t, 1)}
        print(scene, plugin, json.dumps(res[plugin])[:300], flush=True)
    report = {"scene": scene, "source": f"360_v2/{scene}", "labels": labels, "stages": res,
              "data": data_checksum(src), "commit": git_commit(), "slurm_job_id": os.environ.get("SLURM_JOB_ID")}
    (b.root / "prepare_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# -- feasibility ---------------------------------------------------------------------------------
def _grip_limits() -> dict:
    """Measured grip of each robot (results files): the smallest total holding force of the grip benches."""
    res = REPO / "real2sim2real" / "results"
    tb = json.loads((res / "tidybot_grip_bench.json").read_text())
    g1 = json.loads((res / "g1_expert_tabletop_r2s.json").read_text())["grip_bench"]["rows"]
    return {"tidybot_hold_N_min": float(tb["held_total_N_min"]),
            "g1_hold_N_min": float(min(r["held_total_N"] for r in g1 if r.get("held_total_N") is not None)),
            "source": "results/tidybot_grip_bench.json, results/g1_expert_tabletop_r2s.json (grip_bench)"}


def object_rows(b: SceneBundle) -> list[dict]:
    """Extents, narrowest footprint width, height and mass of every object of the export."""
    import trimesh

    from ..robots import tidybot as T
    edir = b.stage_dir("export")
    inst = json.loads((edir / "instances.json").read_text())["objects"]
    props = {o["id"]: o for o in json.loads((b.stage_dir("physics") / "objects_properties.json").read_text())["objects"]}
    roles = {o["id"]: o for o in json.loads((edir / "sim_curation.json").read_text())["objects"]}
    adir = b.stage_dir("assets")
    rows = []
    for o in inst:
        mesh = trimesh.load(adir / o["mesh"], force="mesh")
        _, _, half = T.min_area_rect(np.asarray(mesh.vertices)[:, :2])
        ext = mesh.bounds[1] - mesh.bounds[0]
        rows.append({"id": o["id"], "label": o["label"], "kind": o.get("kind"),
                     "sim_role": roles.get(o["id"], {}).get("sim_role"), "extent_m": np.round(ext, 4).tolist(),
                     "footprint_m": np.round(np.sort(2 * half), 4).tolist(), "narrow_width_m": round(float(2 * half.min()), 4),
                     "height_m": round(float(ext[2]), 4), "support_z_m": o.get("support_z"),
                     "mass_kg": round(float(props.get(o["id"], {}).get("mass_kg", float("nan"))), 4),
                     "material": props.get(o["id"], {}).get("material"), "volume_m3": o.get("volume_m3")})
    return rows


def tidybot_reach(b: SceneBundle, target: str) -> dict:
    """Reach band of the TidyBot from a free base pose at the support of `target` (robot stage in a temp folder)."""
    from ..plugins import robot_tidybot as P
    with tempfile.TemporaryDirectory() as tmp:
        try:
            r = P.robot(b.root, Path(tmp), {"task_type": "remove_and_hold", "target": target})
            return {"ok": True, "reach_m": [round(x, 3) for x in r["reach_m"]], "audit_ok": r["audit_ok"]}
        except Exception as exc:  # noqa: BLE001 (the reason goes into the table)
            return {"ok": False, "reason": str(exc)[:200]}


def floor_check(b: SceneBundle, support_top: float, below_m: float = 0.4, tol_m: float = 0.01,
                max_tilt_deg: float = 10.0, min_points: int = 200, seed: int = 0) -> dict:
    """The floor in the structure-from-motion points of the metric world, independent of the floor prior.

    Points more than below_m under the support top. RANSAC finds up to four planes one after the other (tol_m
    inliers, normal within max_tilt_deg of vertical, at least min_points spread over 1 m); the lowest one is the
    floor. Its height under the support centre gives the support height from floor to top."""
    P = np.load(b.stage_dir("metric") / "points.npz")["xyz"]
    low = P[P[:, 2] < support_top - below_m]
    rng = np.random.default_rng(seed)
    planes, rest = [], low
    for _ in range(4):
        if len(rest) < min_points:
            break
        best = None
        for _ in range(1500):
            s3 = rest[rng.choice(len(rest), 3, replace=False)]
            n = np.cross(s3[1] - s3[0], s3[2] - s3[0])
            if np.linalg.norm(n) < 1e-9:
                continue
            n /= np.linalg.norm(n)
            if np.degrees(np.arccos(min(1.0, abs(n[2])))) > max_tilt_deg:
                continue
            inl = np.abs((rest - s3[0]) @ n) < tol_m
            if best is None or inl.sum() > best[0].sum():
                best = (inl, n, s3[0])
        if best is None or best[0].sum() < min_points:
            break
        inl, n, p0 = best
        pts = rest[inl]
        if np.ptp(pts[:, :2], axis=0).max() >= 1.0:
            n = n if n[2] > 0 else -n
            planes.append({"z_at_origin_m": float(p0 @ n / n[2]), "tilt_deg": float(np.degrees(np.arccos(n[2]))),
                           "points": int(inl.sum()), "normal": n})
        rest = rest[~inl]
    if not planes:
        return {"found": False, "points_below": int(len(low))}
    f = min(planes, key=lambda q: q["z_at_origin_m"])
    return {"found": True, "floor_z_m": round(f["z_at_origin_m"], 4), "tilt_deg": round(f["tilt_deg"], 2),
            "points": f["points"], "planes_found": len(planes), "points_below": int(len(low)),
            "support_height_m": round(support_top - f["z_at_origin_m"], 4)}


def feasibility(root: Path, scenes: list[str], g1_width_m: float | None = None) -> dict:
    grip = _grip_limits()
    out = {"grip": grip, "tidybot_max_width_m": TIDYBOT_MAX_WIDTH_M, "g1_one_hand_max_width_m": g1_width_m,
           "furniture_heights": FURNITURE_SOURCE, "scenes": {}}
    for scene in scenes:
        b = SceneBundle(root / scene)
        if not (b.manifest_path.exists() and b.done("export")):
            out["scenes"][scene] = {"prepared": False}
            continue
        metric = json.loads((b.stage_dir("metric") / "metric_transform.json").read_text())
        rows = object_rows(b)
        support = [r for r in rows if r["kind"] == "support"]
        for r in rows:
            if r["kind"] == "support":
                continue
            w = 9.81 * r["mass_kg"]
            r["weight_N"] = round(w, 3)
            r["tidybot_width_ok"] = r["narrow_width_m"] <= TIDYBOT_MAX_WIDTH_M
            r["tidybot_force_margin"] = round(grip["tidybot_hold_N_min"] / w, 1) if w > 0 else None
            r["g1_force_margin"] = round(grip["g1_hold_N_min"] / w, 1) if w > 0 else None
            if g1_width_m is not None:
                r["g1_one_hand_width_ok"] = r["narrow_width_m"] <= g1_width_m
            if r["sim_role"] == "Movable":
                r["tidybot_reach"] = tidybot_reach(b, r["id"])
        usual = SCENES[scene]["usual_height_m"]
        heights = [s["support_z_m"] for s in support]
        top = [r["extent_m"][2] for r in support]
        floor = floor_check(b, max(top)) if top else {"found": False}
        measured = floor.get("support_height_m") if floor.get("found") else (
            max(top) if metric["floor_source"] != "table_height_prior" and top else None)
        known = SCENES[scene].get("known_object")
        known_check = None
        if known:
            obj = next((r for r in rows if r["id"] == known["id"]), None)
            if obj:
                fp = sorted(obj["footprint_m"])
                known_check = {**known, "measured_height_m": obj["height_m"], "measured_footprint_m": fp,
                               "height_error_rel": round(obj["height_m"] / known["height_m"] - 1, 3),
                               "footprint_error_rel": [round(a / k - 1, 3) for a, k in zip(fp, sorted(known["footprint_m"]))]}
        out["scenes"][scene] = {
            "prepared": True, "frames": metric["frames"], "scale": metric["world_from_source"].get("scale"),
            "scale_ratio_mad_rel": metric["sfm_scale"]["ratio_mad_rel"],
            "scale_per_frame_spread_rel": metric["sfm_scale"]["per_frame_spread_rel"],
            "floor_source": metric["floor_source"], "support_heights_m": [round(h, 3) for h in top],
            "metric_planes_m": [round(s["height_m"], 3) for s in metric["supports"]],
            "usual_height_m": usual, "floor_in_sfm_points": floor, "support_height_measured_m": measured,
            "height_scale_check": (None if not usual or measured is None else
                                   {"measured_m": round(measured, 3),
                                    "scale_error_rel_range": [round(measured / usual[1] - 1, 3),
                                                              round(measured / usual[0] - 1, 3)]}),
            "known_object_check": known_check, "support_z_of_objects": heights, "objects": rows}
    return out


# -- robot and expert ------------------------------------------------------------------------------
def robot_spec(robot: str) -> PluginSpec:
    if robot == "tidybot":
        return PluginSpec(name="robot.tidybot", stage="robot", env="core", entry="real2sim2real.plugins.robot_tidybot:robot",
                          defaults={"lift_m": 0.12, "fovy": 60.0})
    return PluginSpec(name="robot.g1", stage="robot", env="core", entry="real2sim2real.plugins.robot_g1:robot",
                      defaults={"lift_m": 0.08, "fovy": 70.0})


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson score interval of k successes in n trials (95 % for z = 1.96)."""
    if n == 0:
        return [float("nan"), float("nan")]
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [float(c - h), float(c + h)]


def make_robot(scene_dir: Path, robot: str, target: str, extra: dict | None = None) -> dict:
    """robot.<robot> with task_type remove_and_hold. Only the TidyBot stage becomes the selected robot stage:
    demos.tidybot_expert reads the selected one, demos.g1_expert reads robot.g1 by name."""
    b = SceneBundle(scene_dir)
    params = {"task_type": "remove_and_hold", "target": target, **(extra or {})}
    return dispatch.run(b, robot_spec(robot), params, select=robot == "tidybot")


def _plugin(robot: str):
    if robot == "tidybot":
        from ..plugins import robot_tidybot as P
    else:
        from ..plugins import robot_g1 as P
    return P


ROW_KEYS = ("seed", "success", "failure_mode", "held_s", "slip_mm", "height_m", "carry_m", "friction_use_mean",
            "friction_use_peak", "hold_normal_N_mean", "hold_force_over_weight_mean", "carry_slip_mm", "ticks",
            "tilt_deg", "heading_deg", "fell", "close_force_N")


def _block(P, rows: list[dict]) -> dict:
    s = P.summarize(rows)
    s.pop("rows", None)
    k, n = s["successes"], s["episodes"]
    return {**s, "wilson95": wilson(k, n),
            "rows": [{key: (round(r[key], 4) if isinstance(r.get(key), float) else r.get(key)) for key in ROW_KEYS
                      if key in r} for r in rows]}


ABLATION = {"tidybot": ("pad_friction", (0.005, 0.02, 0.05, 0.2)), "g1": ("hand_friction", (0.01, 0.02, 0.05, 0.2))}


def friction_ablation(scene_dir: Path, robot: str, target: str, workers: int, seeds: int = 20) -> dict:
    """The robot stage again with a lower finger friction (a temporary folder) and the expert on `seeds` seeds:
    the object stays on the support when friction times the squeeze cannot carry its weight."""
    P = _plugin(robot)
    key, values = ABLATION[robot]
    out = {"parameter": key, "seeds": [0, seeds]}
    for v in values:
        with tempfile.TemporaryDirectory() as tmp:
            P.robot(scene_dir, Path(tmp), {"task_type": "remove_and_hold", "target": target, key: v})
            rows = P.run_many(Path(tmp), list(range(seeds)), None, workers)
        s = P.summarize(rows)
        out[str(v)] = {"episodes": s["episodes"], "successes": s["successes"], "failure_modes": s["failure_modes"],
                       "held_s_best_max": max(r.get("held_s_best", 0.0) for r in rows)}
    return out


def expert(scene_dir: Path, robot: str, out: Path, workers: int, recorded: int = 50, heldout=(1000, 1200),
           ablation_seeds: int = 20) -> dict:
    t0 = time.time()
    b = SceneBundle(scene_dir)
    rdir = b.stage_dir("robot", f"robot.{robot}")
    task = json.loads((rdir / "task.json").read_text())
    P = _plugin(robot)
    rec = P.run_many(rdir, list(range(recorded)), None, workers)
    held = P.run_many(rdir, list(range(*heldout)), None, workers)
    prep = json.loads((b.root / "prepare_report.json").read_text()) if (b.root / "prepare_report.json").exists() else {}
    edir = b.stage_dir("export")
    res = {"scene": b.root.name, "robot": task["robot"], "task_type": task["task_type"], "task": task["instruction"],
           "target": task["target"], "support": task["support"], "thresholds": task["hold"], "back_m": task["back_m"],
           "table_top_z_m": task["table_top"]["z"], "control_hz": task["control_hz"],
           "physics_timestep": task["physics_timestep"], "audit": task["audit"],
           "contacts": task.get("contacts") or task.get("pads"),
           "settle": json.loads((edir / "sim_report.json").read_text()),
           "recorded_seeds": _block(P, rec), "heldout_seeds": _block(P, held),
           "friction_ablation": friction_ablation(scene_dir, robot, task["target"], workers, ablation_seeds)
           if ablation_seeds else None,
           "data": prep.get("data"), "prepare_job": prep.get("slurm_job_id"), "commit": git_commit(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "seconds": round(time.time() - t0, 1)}
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, default=_json) + "\n")
    return res


def _truth_scene(path: Path) -> SceneBundle:
    """The synthetic tabletop with exact assets (capture.synthetic, assets/physics/curate.truth, export)."""
    b = SceneBundle(path)
    if not (b.manifest_path.exists() and b.done("export")):
        b.create()
        dispatch.run(b, "capture.synthetic", {"n_frames": 4, "width": 160, "height": 120})
        for p in ("assets.truth", "physics.truth", "curate.truth", "export.mujoco_urdf"):
            dispatch.run(b, p)
    return b


def width_bench(root: Path, widths=(0.04, 0.055, 0.07, 0.085, 0.10), seeds: int = 5, workers: int = 8) -> dict:
    """Which cylinder widths each hand can remove and hold: the synthetic tea tin (7 cm, 0.25 kg) scaled in x and y.

    For each width: a copy of the truth scene with the scaled tin meshes, export again, robot stage with
    remove_and_hold for both robots, the expert on `seeds` seeds."""
    import shutil

    import trimesh
    base = _truth_scene(root / "tabletop")
    out = {"object": "tea_tin of fixtures/tabletop.py (cylinder 0.07 m wide, 0.12 m high, 0.25 kg) scaled in x and y",
           "seeds": [0, seeds], "widths": {}}
    for w in widths:
        dst = root / f"width_{int(round(w * 1000)):03d}mm"
        if dst.exists():
            shutil.rmtree(dst)
        shutil.copytree(base.root, dst, ignore=shutil.ignore_patterns("robot", "demos"))
        b = SceneBundle(dst)
        adir = b.stage_dir("assets")
        for rel in ("objects/tea_tin.obj", "collision/tea_tin_00.obj"):
            mesh = trimesh.load(adir / rel, force="mesh")
            mesh.apply_scale([w / 0.07, w / 0.07, 1.0])
            mesh.export(adir / rel)
        dispatch.run(b, "export.mujoco_urdf")
        row = {}
        for robot in ("tidybot", "g1"):
            make_robot(dst, robot, "tea_tin")
            rows = _plugin(robot).run_many(b.stage_dir("robot", f"robot.{robot}"), list(range(seeds)), None, workers)
            row[robot] = {"successes": sum(r["success"] for r in rows), "episodes": len(rows),
                          "failure_modes": sorted({r["failure_mode"] for r in rows})}
        out["widths"][f"{w:.3f}"] = row
        print(w, row, flush=True)
    return out


def scene_summary(scene_dir: Path) -> dict:
    """The result of the selected plugin of each stage (manifest.json), the splat depth check, the asset report
    and the data checksum: the numbers of the scene, without file paths."""
    b = SceneBundle(scene_dir)
    man = b.manifest()
    stages = {}
    for rec in man["records"]:
        if rec["status"] == "done" and (man["selected"].get(rec["stage"]) == rec["plugin"] or rec["plugin"] == "recon.splat_depth"):
            stages[rec["plugin"]] = {"result": rec["result"], "params": {k: v for k, v in rec["params"].items()
                                                                         if k not in ("path", "model", "images", "tensorboard_dir")},
                                     "seconds": round(rec["finished"] - rec["started"], 1), "code": rec.get("code")}
    prep = json.loads((b.root / "prepare_report.json").read_text()) if (b.root / "prepare_report.json").exists() else {}
    return {"scene": b.root.name, "source": prep.get("source"), "labels": prep.get("labels"), "stages": stages,
            "assets": json.loads((b.stage_dir("assets") / "assets_report.json").read_text()),
            "settle": json.loads((b.stage_dir("export") / "sim_report.json").read_text()),
            "data": prep.get("data"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "commit": git_commit()}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--scene", required=True, choices=sorted(SCENES))
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--max-frames", type=int, default=300)
    p.add_argument("--recon-steps", type=int, default=7000, help="steps of recon.gsplat (needed: the hulls use its depth)")
    p.add_argument("--no-resume", action="store_true")
    p.add_argument("--data", type=Path, default=DATA)
    f = sub.add_parser("feasibility")
    f.add_argument("--root", type=Path, required=True)
    f.add_argument("--scenes", nargs="+", default=list(SCENES))
    f.add_argument("--g1-width", type=float)
    f.add_argument("--out", type=Path, required=True)
    r = sub.add_parser("robot")
    r.add_argument("--scene-dir", type=Path, required=True)
    r.add_argument("--robot", choices=["tidybot", "g1"], required=True)
    r.add_argument("--target", required=True)
    r.add_argument("--params", default="{}", help="extra robot-stage parameters as JSON")
    e = sub.add_parser("expert")
    e.add_argument("--scene-dir", type=Path, required=True)
    e.add_argument("--robot", choices=["tidybot", "g1"], required=True)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--recorded", type=int, default=50)
    e.add_argument("--heldout", type=int, nargs=2, default=[1000, 1200])
    e.add_argument("--ablation-seeds", type=int, default=20)
    e.add_argument("--out", type=Path, required=True)
    sm = sub.add_parser("summary")
    sm.add_argument("--scene-dir", type=Path, required=True)
    sm.add_argument("--out", type=Path, required=True)
    wb = sub.add_parser("widthbench")
    wb.add_argument("--root", type=Path, required=True)
    wb.add_argument("--widths", type=float, nargs="+", default=[0.04, 0.055, 0.07, 0.085, 0.10])
    wb.add_argument("--seeds", type=int, default=5)
    wb.add_argument("--workers", type=int, default=8)
    wb.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if a.cmd == "prepare":
        prepare(a.scene, a.root, a.max_frames, a.recon_steps, not a.no_resume, a.data)
    elif a.cmd == "feasibility":
        rep = feasibility(a.root, a.scenes, a.g1_width)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rep, indent=1, default=_json) + "\n")
    elif a.cmd == "robot":
        print(json.dumps(make_robot(a.scene_dir, a.robot, a.target, json.loads(a.params)), default=_json))
    elif a.cmd == "expert":
        res = expert(a.scene_dir, a.robot, a.out, a.workers, a.recorded, tuple(a.heldout), a.ablation_seeds)
        print(json.dumps({k: res[k] for k in ("scene", "target", "seconds")}),
              {k: (res[k]["successes"], res[k]["episodes"], res[k]["wilson95"]) for k in ("recorded_seeds", "heldout_seeds")})
    elif a.cmd == "summary":
        a.out.write_text(json.dumps(scene_summary(a.scene_dir), indent=1, default=_json) + "\n")
    elif a.cmd == "widthbench":
        res = width_bench(a.root, tuple(a.widths), a.seeds, a.workers)
        res.update(commit=git_commit(), slurm_job_id=os.environ.get("SLURM_JOB_ID"))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, indent=1, default=_json) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
