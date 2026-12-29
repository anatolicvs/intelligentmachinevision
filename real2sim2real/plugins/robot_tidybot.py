"""Robot and demos stages with the TidyBot (real2sim2real/robots/tidybot.py).

robot/<plugin>/   scene_robot.xml, meshes/, task.json (goal region, target, distractors, cameras, base pose)
demos/<plugin>/   episodes/episode_NNNNNN.npz, dataset_index.json, demo_stats.json

Episode file (one per episode, 10 Hz, T steps):
    exterior_rgb (T, 224, 224, 3) uint8    fixed world camera "exterior"
    wrist_rgb    (T, 224, 224, 3) uint8    robot camera "tidybot/wrist"
    state        (T, 11) float32           base x, y, yaw, arm joints 1-7 (rad), gripper closure (0-255)
    actions      (T, 11) float32           absolute actuator targets, same order and units as state
    arm_qpos (T, 7), gripper_opening_m (T, 1), base_pose (T, 3), target_pose (T, 7: xyz + wxyz quat)
    timestamp (T,), instruction, success, control_hz, physics_dt, actuators (names)

State and image of step t are read before action t is sent. Arm targets include the gravity
feed-forward of the expert (q + g(q) / kp); the gripper target is the 2F-85 ctrl (0 open, 255 closed).

Control rate 10 Hz: one action for each 50 physics steps of 2 ms. Within the period the servo ramps
every actuator target linearly from the last action to the new one, as a robot driver interpolates
between policy targets. A step change at 10 Hz jolts the arm, and the jolts let a held object creep
along the pads (results/tidybot_expert_synthetic.json: in-hand slip up to 29 mm per carry with step
targets, up to 2 mm with the ramp). The pi0.5 configuration of policy/openpi_r2s.py predicts chunks of
10 actions: 1 s.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ..core import audit as A
from ..core.bundle import SceneBundle
from ..foveate import attach
from ..robots import hold as H
from ..robots import tidybot as T

SECTOR_DEG = 40.0


def _support_under(m, d, supports: list[str], fp: T.Footprint) -> tuple[str, T.TableTop]:
    best = None
    for s in supports:
        top = T.table_top(m, d, m.body(s).id)
        gap = fp.bottom - top.z
        if top.contains(fp.center) and gap > -0.01 and (best is None or gap < best[0]):
            best = (gap, s, top)
    if best is None:
        raise ValueError("no support under the target")
    return best[1], best[2]


def reach_band(ik: T.ArmIK, top: T.TableTop, arm_xy, forward, ready, lift: float) -> tuple[float, float]:
    """Radii (from the arm axis) where a grasp, its pre-grasp and the lifted pose solve at 0 and +-SECTOR_DEG."""
    ok_r = []
    fa = np.arctan2(forward[1], forward[0])
    for r in np.arange(0.25, 0.95, 0.025):
        all_ok = True
        for da in (-SECTOR_DEG, 0.0, SECTOR_DEG):
            a = fa + np.radians(da)
            radial = np.array([np.cos(a), np.sin(a)])
            grip = np.r_[np.asarray(arm_xy) + r * radial, top.z + 0.06]
            found = False
            for deg in T.TILTS_DEG:
                R = T.grasp_frame([-radial[1], radial[0]], radial, np.radians(deg))
                q, ok = np.asarray(ready, float), True
                for pos in (grip - 0.10 * R[:, 2], grip, grip + [0, 0, lift]):
                    q, ok = ik.solve(pos, R, q, rest=ready, iters=200)
                    if not ok:
                        break
                if ok:
                    found = True
                    break
            all_ok &= found
            if not all_ok:
                break
        if all_ok:
            ok_r.append(float(r))
    if not ok_r:
        raise RuntimeError("the arm reaches no grasp on the table from this base pose")
    return min(ok_r), max(ok_r)


def _choose_goal(top: T.TableTop, arm_xy, forward, band, fps: dict) -> np.ndarray:
    """A goal centre inside the reach band and the table, far from every object at its start pose."""
    fa = np.arctan2(forward[1], forward[0])
    best = None
    for r in np.linspace(band[0], band[1], 9):
        for da in np.linspace(-SECTOR_DEG, SECTOR_DEG, 17):
            a = fa + np.radians(da)
            xy = np.asarray(arm_xy) + r * np.array([np.cos(a), np.sin(a)])
            if not top.contains(xy, T.GOAL_RADIUS_M + 0.02):
                continue
            clear = min(np.linalg.norm(xy - f.center) - f.radius for f in fps.values())
            if best is None or clear > best[0]:
                best = (clear, xy)
    return best[1]


def robot(scene: Path, out: Path, params: dict) -> dict:
    """Place the TidyBot at the table of the exported scene; write scene_robot.xml and task.json.

    params["task_type"]: "pick_and_place" (default) or "remove_and_hold" (robots/hold.py). Remove and hold
    has no goal disk; its thresholds come from hold_min_height_m, hold_carry_m, hold_s, hold_max_slip_m and
    the base backs away back_m (default 0.30 m) after the lift."""
    import mujoco
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = Path(out)
    kind = params.get("task_type", H.TASK_PICK_PLACE)
    if kind not in H.TASK_TYPES:
        raise ValueError(f"task_type {kind!r}, expected one of {H.TASK_TYPES}")
    holding = kind == H.TASK_HOLD
    sb = SceneBundle(scene)
    edir = sb.stage_dir("export")
    cur = json.loads((edir / "sim_curation.json").read_text())["objects"]
    labels = {o["id"]: o.get("label", o["id"]) for o in json.loads((edir / "instances.json").read_text())["objects"]}
    movable = [o["id"] for o in cur if o["sim_role"] == "Movable"]
    target = params.get("target") or next(o["id"] for o in cur if o.get("task_role") == "target")
    distractors = [o["id"] for o in cur if o.get("task_role") == "distractor" and o["id"] in movable and o["id"] != target]
    supports = [o["id"] for o in cur if o["sim_role"] == "Support"]
    scene_xml = edir / "simulation_mujoco" / "scene.xml"
    m = mujoco.MjModel.from_xml_path(str(scene_xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    fps = {n: T.footprint(m, d, m.body(n).id) for n in movable}
    support, top = _support_under(m, d, supports, fps[target])
    base_xy, yaw = T.place_base(top, fps[target].center)
    forward = (top.center - base_xy) / np.linalg.norm(top.center - base_xy)
    pads = {"friction": params.get("pad_friction"), "condim": params.get("pad_condim")}
    lift = float(params.get("lift_m", 0.12))
    # Pass 1: robot only, to measure the reach and choose goal, ready posture and camera.
    provisional = None if holding else {"center": top.center.tolist(), "z": top.z, "radius": T.GOAL_RADIUS_M}
    cam0 = {"pos": [0, 0, 2], "quat": [1, 0, 0, 0], "fovy": 60.0}
    kw = dict(base_xy=base_xy, base_yaw=yaw, pad_friction=pads["friction"], pad_condim=pads["condim"],
              object_names=movable)
    xml = T.compose(scene_xml, out, goal=provisional, exterior=cam0, **kw)
    m1 = mujoco.MjModel.from_xml_path(str(xml))
    d1 = mujoco.MjData(m1)
    mujoco.mj_forward(m1, d1)
    ik = T.ArmIK(m1, d1.qpos.copy())
    edge = top.half[int(np.argmin(top.half))]
    look = base_xy + forward * 0.45
    ready = T.ready_posture(ik, top, base_xy, look, seed=int(params.get("seed", 0)))
    others_h = max((fps[n].height for n in movable if n != target), default=0.0)
    band = reach_band(ik, top, base_xy, forward, ready, max(lift, others_h + 0.03))
    r_edge = T.BASE_RADIUS_M + T.BASE_CLEARANCE_M
    band = (max(band[0], r_edge + 0.06), band[1] - 0.02)
    if holding:
        goal_xy, goal = None, None
    else:
        goal_xy = _choose_goal(top, base_xy, forward, band, fps)
        goal = {"type": "disk", "center": goal_xy.tolist(), "z": top.z, "radius": T.GOAL_RADIUS_M}
    ext = T.exterior_camera(m1, d1, top, base_xy, base_xy + forward * np.mean(band), fovy=float(params.get("fovy", 60.0)))
    # Pass 2: the final scene with the goal marker and the exterior camera.
    xml = T.compose(scene_xml, out, goal=goal, exterior=ext, **kw)
    m2 = mujoco.MjModel.from_xml_path(str(xml))
    rep = A.audit_model(m2, movable)
    wrist = m2.camera(T.PREFIX + "wrist").id
    label = labels.get(target, target)
    default_instruction = f"pick up the {label} and hold it" if holding else f"put the {label} in the goal area"
    task = {
        "schema": "imv.task.v1", "robot": "stanford_tidybot (MuJoCo Menagerie)", "scene_xml": xml.name,
        "task_type": kind,
        "instruction": params.get("instruction") or default_instruction,
        "target": target, "distractors": distractors, "others": [n for n in movable if n != target],
        "movable": movable, "support": support, "table_top": top.to_json(), "goal_region": goal,
        "base_pose": {"x": float(base_xy[0]), "y": float(base_xy[1]), "yaw": yaw, "frame": "world, floor z = 0"},
        "arm_xy": base_xy.tolist(), "forward": forward.tolist(),
        "reach": {"radius_m": list(band), "sector_deg": SECTOR_DEG, "from": "arm axis (base centre)"},
        "ready_qpos": ready.tolist(), "lift_m": lift,
        "cameras": {"exterior": {**ext, "name": "exterior", "image": [T.IMAGE_SIZE, T.IMAGE_SIZE],
                                 **({"eye": params["eye"]} if params.get("eye") else {})},  # foveate.py
                    "wrist": {"name": T.PREFIX + "wrist", "fovy": float(m2.cam_fovy[wrist]),
                              "image": [T.IMAGE_SIZE, T.IMAGE_SIZE], "mount": "bracelet_link"}},
        "actuators": [T.PREFIX + a for a in T.ACTUATORS],
        "state": ["base_x", "base_y", "base_yaw", *T.ARM_JOINTS, "gripper_closure_0_255"],
        "control_hz": T.CONTROL_HZ, "physics_timestep": float(m2.opt.timestep),
        "substeps": int(round(1 / (T.CONTROL_HZ * m2.opt.timestep))),
        "pads": {"friction": pads["friction"] or "menagerie (0.7 outer, 0.6 inner box)",
                 "condim": pads["condim"] or "menagerie (3)"},
        "audit": {"ok": rep.ok, "violations": rep.violations},
    }
    if holding:
        task.update(hold=H.HoldSpec.from_params(params).to_json(), back_m=float(params.get("back_m", 0.30)))
    (out / "task.json").write_text(json.dumps(task, indent=1) + "\n")
    return {"scene_xml": xml.name, "audit_ok": rep.ok, "target": target, "distractors": distractors,
            "base_pose": task["base_pose"], "reach_m": list(band), "goal": None if goal_xy is None else goal_xy.tolist(),
            "table_edge_half_m": float(edge), "task_type": kind}


# -- demos -------------------------------------------------------------------------------------
_ENV: T.TidyBotEnv | None = None


def _init_worker(robot_dir: str) -> None:
    global _ENV
    os.environ.setdefault("MUJOCO_GL", "egl")
    task = T.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    _ENV = attach(T.TidyBotEnv(Path(robot_dir) / task.raw["scene_xml"], task))


def _episode(job: tuple[int, int, str | None]) -> dict:
    index, seed, out = job
    r = T.run_episode(_ENV, seed, record=out is not None)
    row = {k: v for k, v in r.items() if k != "arrays"}
    if out is not None:
        name = f"episode_{index:06d}.npz"
        T.save_episode(Path(out) / "episodes" / name, r, _ENV.task, float(_ENV.m.opt.timestep))
        row["file"] = f"episodes/{name}"
    row["index"] = index
    return row


def run_many(robot_dir: Path, seeds: list[int], out: Path | None = None, workers: int = 1) -> list[dict]:
    jobs = [(i, s, str(out) if out else None) for i, s in enumerate(seeds)]
    if workers <= 1:
        _init_worker(str(robot_dir))
        return [_episode(j) for j in jobs]
    import multiprocessing as mp
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(var, "1")  # one process per core; small matrices gain nothing from threads
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(str(robot_dir),)) as pool:
        return pool.map(_episode, jobs, chunksize=1)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    modes: dict[str, int] = {}
    for r in rows:
        modes[r["failure_mode"]] = modes.get(r["failure_mode"], 0) + 1
    held = [r for r in rows if "carry_force_N" in r]
    return {"episodes": n, "successes": sum(r["success"] for r in rows),
            "success_rate": sum(r["success"] for r in rows) / max(n, 1), "failure_modes": modes,
            "tilt_deg_counts": {str(k): sum(r.get("tilt_deg") == k for r in rows) for k in T.TILTS_DEG},
            "carry_force_N_mean": float(np.mean([r["carry_force_N"] for r in held])) if held else None,
            "slip_mm_max": float(np.max([r["slip_mm"] for r in held])) if held else None,
            "slip_mm_mean": float(np.mean([r["slip_mm"] for r in held])) if held else None,
            "ticks_mean": float(np.mean([r["ticks"] for r in rows])) if rows else 0.0,
            "episodes_with_distractor_moved_1cm": sum(r.get("others_moved_max_m", 0.0) > 0.01 for r in rows),
            **hold_summary(rows)}


def hold_summary(rows: list[dict]) -> dict:
    """Remove-and-hold numbers over the successful episodes (robots/hold.py); empty for pick and place.

    Only a held object has a meaningful in-hand slip and hand force, so failed episodes stay out."""
    rows = [r for r in rows if r.get("task_type") == H.TASK_HOLD and r.get("success")]
    if not rows:
        return {}

    def stat(key, fn):
        v = [r[key] for r in rows if r.get(key) is not None]
        return float(fn(v)) if v else None
    return {"hold": {"episodes": len(rows), "held_s_min": stat("held_s", np.min), "held_s_mean": stat("held_s", np.mean),
                     "hold_slip_mm_max": stat("slip_mm", np.max), "hold_slip_mm_mean": stat("slip_mm", np.mean),
                     "slip_restarts": int(sum(r.get("slip_restarts", 0) for r in rows)),
                     "height_m_min": stat("height_m", np.min), "carry_m_min": stat("carry_m", np.min),
                     "hold_normal_N_mean": stat("hold_normal_N_mean", np.mean),
                     "hold_force_over_weight_mean": stat("hold_force_over_weight_mean", np.mean),
                     "friction_use_mean": stat("friction_use_mean", np.mean),
                     "friction_use_peak": stat("friction_use_peak", np.max),
                     "friction_use_contact_max": stat("friction_use_contact_max", np.max),
                     "carry_slip_mm_max": stat("carry_slip_mm", np.max)}}


def demos(scene: Path, out: Path, params: dict) -> dict:
    """Scripted episodes of the task in task.json (pick and place, or remove and hold), recorded at 10 Hz."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = Path(out)
    rdir = SceneBundle(scene).stage_dir("robot")
    task = json.loads((rdir / "task.json").read_text())
    n, seed = int(params.get("n_episodes", 50)), int(params.get("seed", 0))
    record = bool(params.get("record", True))
    workers = int(params.get("workers", min(n, os.cpu_count() or 1)))
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = run_many(rdir, list(range(seed, seed + n)), out if record else None, workers)
    stats = {**summarize(rows), "seconds": time.time() - t0, "guard": "GuardedSim (core/audit.py)",
             "control_hz": T.CONTROL_HZ, "physics_timestep": task["physics_timestep"],
             "instruction": task["instruction"]}
    index = {"schema": "imv.demos.v1", "instruction": task["instruction"],
             "task_type": task.get("task_type", H.TASK_PICK_PLACE), "control_hz": T.CONTROL_HZ,
             "physics_timestep": task["physics_timestep"], "image_size": [T.IMAGE_SIZE, T.IMAGE_SIZE],
             "cameras": ["exterior", T.PREFIX + "wrist"], "actuators": task["actuators"], "state": task["state"],
             "episodes": [{"index": r["index"], "seed": r["seed"], "file": r.get("file"), "steps": r["ticks"],
                           "success": r["success"], "failure_mode": r["failure_mode"]} for r in rows]}
    (out / "dataset_index.json").write_text(json.dumps(index, indent=1) + "\n")
    (out / "demo_stats.json").write_text(json.dumps({**stats, "rows": rows}, indent=1, default=_json) + "\n")
    return stats


def _json(o):
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)
