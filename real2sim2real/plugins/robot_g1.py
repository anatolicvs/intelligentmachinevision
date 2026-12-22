"""Robot and demos stages with the Unitree G1 with hands (real2sim2real/robots/g1.py).

robot/<plugin>/   scene_robot.xml, meshes/, task.json (sides, goal region, target, distractors, cameras)
demos/<plugin>/   episodes/episode_NNNNNN.npz, dataset_index.json, demo_stats.json

The task follows the Proxima-1 demonstration: the G1 starts 1.0 to 1.5 m from the table, walks to it,
grasps the target with the right hand by friction, lifts it, walks around a corner of the table to the
goal disk on the next side, places it, opens the hand and steps back.

Episode file (one per episode, 10 Hz, T steps):
    exterior_rgb (T, 224, 224, 3) uint8    fixed world camera "exterior"
    wrist_rgb    (T, 224, 224, 3) uint8    camera "wrist" on the right palm, looking along the fingers
    state        (T, 31) float32           base vx, vy (m/s, pelvis frame), yaw rate (rad/s), then the 28
                                           joint angles (rad): right arm 7, left arm 7, right hand 7, left hand 7
    actions      (T, 31) float32           walking command vx, vy, yaw rate, then 28 joint targets, same order
    base_pose (T, 3: x, y, yaw), base_velocity (T, 3), target_pose (T, 7: xyz + wxyz quat),
    hand_force_N (T, 1), phase (T,), timestamp (T,), instruction, success, control_hz, physics_dt,
    walk_policy_hz, actuators (the 31 action names), state_names

State and images of step t are read before action t is sent. Arm targets include the gravity
feed-forward of the expert (q + g(q) / kp); hand targets are joint angles of the finger servos.
One action spans WALK_TICKS = 5 steps of the walking policy (50 Hz, 10 physics steps of 2 ms each);
the joint targets ramp linearly from the last action to the new one over those 5 steps.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ..core import audit as A
from ..core.bundle import SceneBundle
from ..robots import g1 as G
from ..robots import hold as H
from ..robots import tidybot as T
from ..robots.g1_loco import layout as L
from .robot_tidybot import _json, _support_under, hold_summary

REACH = {"forward_m": 0.30, "right_m": 0.15, "heading_deg": [-20.0, -35.0, -5.0, 10.0, -50.0]}
START = {"distance_m": [1.0, 1.5], "lateral_m": [-0.3, 0.3], "yaw_deg": 25.0}
READY_RIGHT_BODY = (0.15, -0.25, 0.98)   # grasp site of the raised right hand, pelvis frame xy, world z
READY_LEFT_BODY = (0.05, 0.30, 0.92)     # left palm, tucked beside the body, above the table top
GOAL_INSET_M = 0.14


def _ready_postures(m, d) -> tuple[np.ndarray, np.ndarray]:
    """Arm angles with both hands above the table top: the right hand raised in front, the left one tucked.

    The robot stands at the key pose (pelvis at the origin, heading +x), so pelvis frame = world frame."""
    ik = G.ArmIK(m)
    ik.sync(d.qpos)
    rest_r = np.array([L.DEFAULT_POSE[j] for j in G.ARM_R])
    q_r, ok_r = ik.solve(READY_RIGHT_BODY, G.grasp_frame(np.radians(REACH["heading_deg"][0])), rest_r,
                         rest=rest_r, iters=400)
    ikl = G.ArmIK(m, G.ARM_L, "left_palm", rot_weight=0.0)
    ikl.sync(d.qpos)
    rest_l = np.array([L.DEFAULT_POSE[j] for j in G.ARM_L])
    q_l, ok_l = ikl.solve(READY_LEFT_BODY, np.eye(3), rest_l, rest=rest_l, iters=400)
    if not (ok_r and ok_l):
        raise RuntimeError("no ready posture for the arms")
    return q_r, q_l


def robot(scene: Path, out: Path, params: dict) -> dict:
    """Place the G1 in the exported scene; write scene_robot.xml and task.json.

    params["task_type"]: "pick_and_place" (default: walk, grasp, carry around the corner, place) or
    "remove_and_hold" (robots/hold.py: walk, grasp, lift, step back back_m = 0.35 m, hold). Remove and hold
    has no goal disk and no place side; its thresholds come from hold_min_height_m, hold_carry_m, hold_s and
    hold_max_slip_m."""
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
    # grasp side: the long side nearest the target; place side: the next side on the robot's right
    k = int(np.argmin(top.half))
    loc = top.local(fps[target].center)
    n1 = (1.0 if loc[k] >= 0 else -1.0) * top.axes[k]
    f1 = -n1
    n2 = np.array([f1[1], -f1[0]])
    _, _, _, h2 = G.side_frame(top, n2)
    _, f2, left2, _ = G.side_frame(top, n2)
    goal_xy = top.center + n2 * (h2 - float(params.get("goal_inset_m", GOAL_INSET_M))) + \
        left2 * float(params.get("goal_lateral_m", -0.05))
    goal = None if holding else {"type": "disk", "center": goal_xy.tolist(), "z": top.z, "radius": G.GOAL_RADIUS_M}
    _, _, _, h1 = G.side_frame(top, n1)
    band = (0.08, min(0.18, 2 * h1 - 0.1))
    lateral = (-(top.half[1 - k] - 0.15), top.half[1 - k] - 0.15)
    ext = G.exterior_camera(m, d, top, n1, fovy=float(params.get("fovy", 70.0)))
    solver = {kk: params[kk] for kk in ("cone", "impratio", "iterations", "ls_iterations") if kk in params}
    kw = dict(object_names=movable, hand_friction=float(params.get("hand_friction", G.HAND_FRICTION)),
              hand_condim=int(params.get("hand_condim", G.HAND_CONDIM)), solver=solver)
    xml = G.compose(scene_xml, out, goal=goal, exterior=ext, **kw)
    m2 = mujoco.MjModel.from_xml_path(str(xml))
    d2 = mujoco.MjData(m2)
    mujoco.mj_resetDataKeyframe(m2, d2, m2.key("knees_bent").id)
    mujoco.mj_forward(m2, d2)
    ready_r, ready_l = _ready_postures(m2, d2)
    rep = A.audit_model(m2, movable)
    wrist = m2.camera("wrist").id
    hand_geoms = [g for g in range(m2.ngeom) if m2.geom_contype[g] == G.ROBOT_CONTYPE and
                  m2.body(m2.geom_bodyid[g]).name.startswith("right_hand_")]
    label = labels.get(target, target)
    task = {
        "schema": "imv.task.v1", "robot": "unitree_g1 with Dex3-1 hands (MuJoCo Menagerie), walking policy g1_loco",
        "scene_xml": xml.name, "task_type": kind,
        "instruction": params.get("instruction") or (f"pick up the {label} and hold it" if holding else
                                                     f"pick up the {label}, walk around the table and place it in the goal area"),
        "target": target, "distractors": distractors, "others": [n for n in movable if n != target],
        "movable": movable, "support": support, "table_top": top.to_json(), "goal_region": goal,
        "grasp_side": {"normal": n1.tolist()}, "place_side": None if holding else {"normal": n2.tolist()},
        "target_band_m": list(band), "target_lateral_m": list(lateral),
        "reach": REACH, "start": START, "lift_m": float(params.get("lift_m", 0.08)),
        "ready_qpos": {"right_arm": ready_r.tolist(), "left_arm": ready_l.tolist()},
        "cameras": {"exterior": {**ext, "name": "exterior", "image": [G.IMAGE_SIZE, G.IMAGE_SIZE]},
                    "wrist": {"name": "wrist", "fovy": float(m2.cam_fovy[wrist]), "mount": "right_wrist_yaw_link",
                              "image": [G.IMAGE_SIZE, G.IMAGE_SIZE]}},
        "actuators": list(G.ACTION_NAMES), "state": list(G.STATE_NAMES),
        "control_hz": G.CONTROL_HZ, "walk_policy_hz": 1.0 / L.CTRL_DT, "physics_timestep": float(m2.opt.timestep),
        "substeps": int(round(1 / (G.CONTROL_HZ * m2.opt.timestep))),
        "contacts": {"hand_friction": kw["hand_friction"], "hand_condim": kw["hand_condim"],
                     "body_friction": G.BODY_FRICTION, "hand_geoms": len(hand_geoms),
                     "cone": "elliptic" if m2.opt.cone == mujoco.mjtCone.mjCONE_ELLIPTIC else "pyramidal",
                     "impratio": float(m2.opt.impratio), "iterations": int(m2.opt.iterations),
                     "ls_iterations": int(m2.opt.ls_iterations)},
        "audit": {"ok": rep.ok, "violations": rep.violations},
    }
    if holding:
        task.update(hold=H.HoldSpec.from_params(params).to_json(), back_m=float(params.get("back_m", 0.35)))
    (out / "task.json").write_text(json.dumps(task, indent=1) + "\n")
    return {"scene_xml": xml.name, "audit_ok": rep.ok, "target": target, "distractors": distractors,
            "goal": None if holding else goal_xy.tolist(), "grasp_side": n1.tolist(),
            "place_side": None if holding else n2.tolist(), "task_type": kind}


# -- demos -------------------------------------------------------------------------------------
_ENV: G.G1Env | None = None


def _init_worker(robot_dir: str) -> None:
    global _ENV
    os.environ.setdefault("MUJOCO_GL", "egl")
    task = G.Task.from_json(json.loads((Path(robot_dir) / "task.json").read_text()))
    _ENV = G.G1Env(Path(robot_dir) / task.raw["scene_xml"], task)


def _episode(job: tuple[int, int, str | None]) -> dict:
    index, seed, out = job
    r = G.run_episode(_ENV, seed, record=out is not None)
    row = {k: v for k, v in r.items() if k != "arrays"}
    if out is not None:
        name = f"episode_{index:06d}.npz"
        G.save_episode(Path(out) / "episodes" / name, r, _ENV.task, float(_ENV.m.opt.timestep))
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
        os.environ.setdefault(var, "1")
    with mp.get_context("spawn").Pool(workers, initializer=_init_worker, initargs=(str(robot_dir),)) as pool:
        return pool.map(_episode, jobs, chunksize=1)


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    modes: dict[str, int] = {}
    for r in rows:
        modes[r["failure_mode"]] = modes.get(r["failure_mode"], 0) + 1
    held = [r for r in rows if "carry_force_N" in r]

    def stat(key, fn):
        v = [r[key] for r in rows if key in r]
        return float(fn(v)) if v else None
    return {"episodes": n, "successes": sum(r["success"] for r in rows),
            "success_rate": sum(r["success"] for r in rows) / max(n, 1), "failure_modes": modes,
            "falls": sum(bool(r.get("fell")) for r in rows),
            "heading_deg_counts": {str(h): sum(r.get("heading_deg") == h for r in rows) for h in REACH["heading_deg"]},
            "close_force_N_mean": stat("close_force_N", np.mean),
            "carry_force_N_mean": float(np.mean([r["carry_force_N"] for r in held])) if held else None,
            "carry_force_min_N": float(np.min([r["carry_force_min_N"] for r in held])) if held else None,
            "weight_N": stat("weight_N", np.mean),
            "slip_mm_max": float(np.max([r["slip_mm"] for r in held])) if held else None,
            "slip_mm_mean": float(np.mean([r["slip_mm"] for r in held])) if held else None,
            "stance1_error_m_mean": stat("stance1_error_m", np.mean),
            "stance2_error_m_mean": stat("stance2_error_m", np.mean),
            "goal_distance_m_mean": stat("goal_distance_m", np.mean),
            "ticks_mean": float(np.mean([r["ticks"] for r in rows])) if rows else 0.0,
            "episodes_with_distractor_moved_1cm": sum(r.get("others_moved_max_m", 0.0) > 0.01 for r in rows),
            **hold_summary(rows)}


def demos(scene: Path, out: Path, params: dict) -> dict:
    """Scripted walk, grasp, carry and place episodes in the G1 robot scene, recorded at 10 Hz."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = Path(out)
    sb = SceneBundle(scene)
    rdir = sb.stage_dir("robot", params.get("robot", "robot.g1"))
    task = json.loads((rdir / "task.json").read_text())
    n, seed = int(params.get("n_episodes", 50)), int(params.get("seed", 0))
    record = bool(params.get("record", True))
    workers = int(params.get("workers", min(n, os.cpu_count() or 1)))
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    rows = run_many(rdir, list(range(seed, seed + n)), out if record else None, workers)
    stats = {**summarize(rows), "seconds": time.time() - t0, "guard": "GuardedSim (core/audit.py)",
             "control_hz": G.CONTROL_HZ, "physics_timestep": task["physics_timestep"],
             "instruction": task["instruction"], "robot_dir": rdir.name}
    index = {"schema": "imv.demos.v1", "robot": task["robot"], "instruction": task["instruction"],
             "task_type": task.get("task_type", H.TASK_PICK_PLACE),
             "control_hz": G.CONTROL_HZ, "physics_timestep": task["physics_timestep"],
             "image_size": [G.IMAGE_SIZE, G.IMAGE_SIZE], "cameras": ["exterior", "wrist"],
             "actuators": task["actuators"], "state": task["state"],
             "episodes": [{"index": r["index"], "seed": r["seed"], "file": r.get("file"), "steps": r["ticks"],
                           "success": r["success"], "failure_mode": r["failure_mode"]} for r in rows]}
    (out / "dataset_index.json").write_text(json.dumps(index, indent=1) + "\n")
    (out / "demo_stats.json").write_text(json.dumps({**stats, "rows": rows}, indent=1, default=_json) + "\n")
    return stats
