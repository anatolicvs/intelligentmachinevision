"""Robot and demos stages with OpenArm 2.0 (real2sim2real/robots/openarm.py).

robot/robot.openarm/   scene_openarm.xml, meshes/, task.json, reach_map.json, openarm_report.json, views/*.png
demos/demos.openarm_pick/  demo_stats.json (one row for each episode)

The robot stage places the OpenArm pedestal at the table of the exported scene, on a riser, with the target in
front of one shoulder. It checks the model with the no-shortcut audit, maps which table points each arm reaches,
lets the scene settle with both arms in a ready pose, and renders four cameras.

The demos stage runs a scripted pick: open, move above the target, go down, close, lift, hold. Every physics step
passes GuardedSim, so the object moves by contact forces only. Success, after 1 s of hold: the object touches
nothing but the hand of the working arm (the two fingers and their base), its centre of mass is at least LIFT_OK_M above its start, and it lies
within HOLD_RADIUS_M of the grip site.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import numpy as np

from ..core import audit as A
from ..core.bundle import SceneBundle
from ..robots import openarm as O
from ..robots import tidybot as T

LIFT_OK_M = 0.03
GRASP_MAX_M = 0.05  # grasp height over the object bottom: half the object, at most this


def grasp_z(fp) -> float:
    """World height of the grasp: half the object, at most GRASP_MAX_M over its bottom."""
    return fp.bottom + min(0.5 * fp.height, GRASP_MAX_M)
HOLD_RADIUS_M = 0.06
VIEWS = ("exterior", "openarm/camera_head_left", "openarm/camera_wrist_left", "openarm/camera_wrist_right")


def _scene_parts(scene: Path):
    import mujoco
    sb = SceneBundle(scene)
    edir = sb.stage_dir("export")
    cur = json.loads((edir / "sim_curation.json").read_text())["objects"]
    movable = [o["id"] for o in cur if o["sim_role"] == "Movable"]
    supports = [o["id"] for o in cur if o["sim_role"] == "Support"]
    target = next((o["id"] for o in cur if o.get("task_role") == "target"), movable[0] if movable else None)
    xml = edir / "simulation_mujoco" / "scene.xml"
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    return xml, m, d, movable, supports, target


def _support_top(m, d, supports, fp) -> tuple[str, T.TableTop]:
    best = None
    for s in supports:
        top = T.table_top(m, d, m.body(s).id)
        gap = fp.bottom - top.z
        if top.contains(fp.center) and gap > -0.02 and (best is None or gap < best[0]):
            best = (gap, s, top)
    if best is None:
        raise ValueError("no support under the target")
    return best[1], best[2]


def render_views(m, d, out: Path, size: int = 480) -> list[str]:
    import mujoco
    from PIL import Image
    out.mkdir(parents=True, exist_ok=True)
    names = []
    with mujoco.Renderer(m, size, size) as r:
        for cam in VIEWS:
            if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, cam) < 0:
                continue
            r.update_scene(d, camera=cam)
            fn = cam.replace("openarm/", "").replace("/", "_") + ".png"
            Image.fromarray(r.render()).save(out / fn)
            names.append(fn)
    return names


def robot(scene: Path, out: Path, params: dict) -> dict:
    """Place OpenArm at the table of the exported scene; write scene_openarm.xml, task.json and the reports."""
    import mujoco
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = Path(out)
    xml, m, d, movable, supports, target = _scene_parts(scene)
    if target is None:
        raise ValueError("the curated scene has no movable object")
    fps = {n: T.footprint(m, d, m.body(n).id) for n in movable}
    support, top = _support_top(m, d, supports, fps[target])
    above = float(params.get("shoulder_above_m", O.SHOULDER_ABOVE_M))
    back = float(params.get("back_m", O.BACK_M))
    base_xy, yaw, side = O.place_pedestal(top, fps[target].center, back)
    base_z = O.frame_height(top.z, above)
    forward = np.array([np.cos(yaw), np.sin(yaw)])
    ext = T.exterior_camera(m, d, top, base_xy, top.center, fovy=float(params.get("fovy", 60.0)))
    path = O.compose(xml, out, base_xy=base_xy, base_yaw=yaw, base_z=base_z, exterior=ext, object_names=movable)
    m2 = mujoco.MjModel.from_xml_path(str(path))
    d2 = mujoco.MjData(m2)
    mujoco.mj_forward(m2, d2)
    rep = A.audit_model(m2, movable)
    # Ready pose of each arm, then the grasp plan for the target.
    ready, ctrl = {}, np.zeros(m2.nu)
    for s in O.SIDES:
        ik = O.ArmIK(m2, s)
        ready[s] = O.ready_pose(ik, m2, d2, top, forward)
        d2.qpos[ik.qadr] = ready[s]
    for s in O.SIDES:
        ik = O.ArmIK(m2, s, d2.qpos.copy())
        ctrl[ik.act] = ik.ctrl(ready[s])
        ctrl[m2.actuator(O.name(O.FINGER_ACTUATOR[s])).id] = O.FINGER_OPEN[s]
        d2.qpos[m2.joint(O.name(O.FINGER_JOINT[s])).qposadr] = O.FINGER_OPEN[s]
        d2.qpos[m2.joint(O.name(O.FINGER_JOINT[s].replace("joint1", "joint2"))).qposadr] = O.FINGER_OPEN[s]
    mujoco.mj_forward(m2, d2)
    fp = fps[target]
    ik = O.ArmIK(m2, side, d2.qpos.copy())
    sh = O.shoulder_xy(m2, d2, side)
    plan = O.solve_pick(ik, fp.center, grasp_z(fp), fp.center - sh)
    # Settle: both arms hold the ready pose, the scene objects rest. Measure drift and robot contacts.
    t_settle = float(params.get("settle_s", 2.0))
    start = {n: d2.body(n).xpos.copy() for n in movable}
    sim = A.GuardedSim(m2, d2, movable)
    for _ in range(int(round(t_settle / m2.opt.timestep))):
        sim.step(ctrl)
    drift = {n: float(np.linalg.norm(d2.body(n).xpos - start[n])) for n in movable}
    robot_bodies = {b for b in range(m2.nbody) if m2.body(b).name.startswith(O.PREFIX)}
    touches = sorted({m2.body(m2.geom_bodyid[c.geom1 if m2.geom_bodyid[c.geom1] not in robot_bodies else c.geom2]).name
                      for c in d2.contact[:d2.ncon]
                      if (m2.geom_bodyid[c.geom1] in robot_bodies) != (m2.geom_bodyid[c.geom2] in robot_bodies)})
    track = {s: float(np.max(np.abs(d2.qpos[O.ArmIK(m2, s).qadr] - ready[s]))) for s in O.SIDES}
    views = render_views(m2, d2, out / "views", int(params.get("view_size", 480)))
    t0 = time.time()
    rmap = O.reach_map(m2, top, step=float(params.get("reach_step_m", 0.05)))
    reach_s = time.time() - t0
    (out / "reach_map.json").write_text(json.dumps({
        "step_m": float(params.get("reach_step_m", 0.05)), "xy": rmap.xy.round(4).tolist(),
        "left": rmap.reach["left"].tolist(), "right": rmap.reach["right"].tolist()}) + "\n")
    task = {
        "schema": "imv.task.v1", "robot": "OpenArm 2.0 pedestal (enactic/openarm_mujoco v2)", "scene_xml": path.name,
        "task_type": "pick", "instruction": params.get("instruction") or f"pick up the {target} and hold it",
        "target": target, "arm": side, "movable": movable, "support": support, "table_top": top.to_json(),
        "pedestal": {"x": float(base_xy[0]), "y": float(base_xy[1]), "z": base_z, "yaw": yaw,
                     "shoulder_above_table_m": above, "back_from_edge_m": back},
        "ready_qpos": {s: ready[s].tolist() for s in O.SIDES},
        "grasp_plan": None if plan is None else {"tilt_deg": plan[0], "grasp_z_m": grasp_z(fp),
                                                 "qpos": [q.tolist() for q in plan[1]]},
        "actuators": [O.name(a) for a in O.ACTUATORS], "control_hz": O.CONTROL_HZ,
        "physics_timestep": float(m2.opt.timestep), "cameras": list(VIEWS),
        "audit": {"ok": rep.ok, "violations": rep.violations},
    }
    (out / "task.json").write_text(json.dumps(task, indent=1) + "\n")
    report = {"audit_ok": rep.ok, "target": target, "arm": side, "target_reachable": plan is not None,
              "grasp_tilt_deg": None if plan is None else plan[0],
              "reach_coverage": {"left": rmap.coverage("left"), "right": rmap.coverage("right"), "either": rmap.coverage()},
              "reach_points": int(len(rmap.xy)), "reach_seconds": round(reach_s, 1),
              "settle_s": t_settle, "object_drift_max_m": max(drift.values()) if drift else 0.0,
              "robot_scene_contacts_at_rest": touches, "ready_tracking_error_max_rad": max(track.values()),
              "pedestal_z_m": base_z, "table_z_m": top.z, "views": views}
    (out / "openarm_report.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


# -- demos -------------------------------------------------------------------------------------
def _ramp(sim, ctrl0, ctrl1, seconds: float) -> None:
    """Move every actuator target linearly from ctrl0 to ctrl1 within `seconds`, one target each physics step."""
    n = max(1, int(round(seconds / sim.m.opt.timestep)))
    for k in range(1, n + 1):
        sim.step(ctrl0 + (ctrl1 - ctrl0) * (k / n))


def hand_geoms(m, side: str) -> list[int]:
    """Collision geoms of one arm from the forearm to the finger tips: every part that can touch the object."""
    prefix = O.name(f"openarm_{side}_")
    bodies = {b for b in range(m.nbody) if m.body(b).name.startswith(prefix)
              and any(k in m.body(b).name for k in ("link4", "link5", "link6", "ee_"))}
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] in bodies and (m.geom_contype[g] or m.geom_conaffinity[g])]


def normal_force(m, d, body: int, others: set[int]) -> float:
    """Sum of the normal contact forces between `body` and the bodies in `others` (N)."""
    import mujoco
    f6, total = np.zeros(6), 0.0
    for i, c in enumerate(d.contact[:d.ncon]):
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if (b1 == body and b2 in others) or (b2 == body and b1 in others):
            mujoco.mj_contactForce(m, d, i, f6)
            total += abs(f6[0])
    return float(total)


def touching(m, d, body: int) -> list[str]:
    """Names of the bodies in contact with `body`."""
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if body in (b1, b2):
            out.add(m.body(b2 if b1 == body else b1).name)
    return sorted(out)


def start_episode(robot_dir: Path, seed: int = 0, jitter_m: float = 0.0, finger_friction: float | None = None,
                  prepare=None, layout=None):
    """The start of an episode: both arms in the ready pose with open fingers, the target moved by the seed.

    Returns (task, m, d, iks, ctrl). The scripted pick and a learned policy (real2sim2real/rl) both start here.
    """
    import mujoco
    task = json.loads((Path(robot_dir) / "task.json").read_text())
    m = mujoco.MjModel.from_xml_path(str(Path(robot_dir) / task["scene_xml"]))
    d = mujoco.MjData(m)
    side, target = task["arm"], task["target"]
    if finger_friction is not None:
        m.geom_friction[hand_geoms(m, side), 0] = finger_friction
    rng = np.random.default_rng(seed)
    jid = m.body(target).jntadr[0]
    if prepare is not None:
        prepare(m, np.random.default_rng([seed, 1]))
    if jitter_m > 0:  # a new start layout before the episode, not during it
        d.qpos[m.jnt_qposadr[jid]:m.jnt_qposadr[jid] + 2] += rng.uniform(-jitter_m, jitter_m, 2)
    if layout is not None:
        layout(m, d)
    for s in O.SIDES:
        ik = O.ArmIK(m, s)
        d.qpos[ik.qadr] = task["ready_qpos"][s]
        for j in ("joint1", "joint2"):
            d.qpos[m.joint(O.name(O.FINGER_JOINT[s].replace("joint1", j))).qposadr] = O.FINGER_OPEN[s]
    mujoco.mj_forward(m, d)
    iks = {s: O.ArmIK(m, s, d.qpos.copy()) for s in O.SIDES}
    ctrl = np.zeros(m.nu)
    for s in O.SIDES:
        ctrl[iks[s].act] = iks[s].ctrl(np.array(task["ready_qpos"][s]))
        ctrl[m.actuator(O.name(O.FINGER_ACTUATOR[s])).id] = O.FINGER_OPEN[s]
    return task, m, d, iks, ctrl


def judge(m, d, side: str, target: str, z0: float) -> dict:
    """The success rule at the end of an episode. z0: height of the target's centre of mass at the start."""
    lift = float(d.body(target).xipos[2] - z0)
    dist = float(np.linalg.norm(d.body(target).xipos - d.site(O.name(f"{side}_grip_site")).xpos))
    held_by = touching(m, d, m.body(target).id)
    fingers_only = bool(held_by) and all(b.startswith(O.name(f"openarm_{side}_ee_")) for b in held_by)
    ok = lift >= LIFT_OK_M and dist <= HOLD_RADIUS_M and fingers_only
    mode = "success" if ok else ("not_lifted" if lift < LIFT_OK_M else "slipped")
    return {"success": bool(ok), "failure_mode": mode, "lift_m": lift, "object_to_grip_m": dist, "touching_at_end": held_by}


def run_episode(robot_dir: Path, seed: int = 0, jitter_m: float = 0.0, finger_friction: float | None = None,
                snapshots: list | None = None, camera: str = "openarm/camera_head_left", planner=None,
                prepare=None, layout=None) -> dict:
    """One scripted pick. jitter_m > 0 moves the target start by up to jitter_m in x and y (a new layout for each seed).

    finger_friction replaces the sliding friction of every hand geom (forearm to finger tips; upstream 1.0) before the
    episode: the control experiment. With a slippery hand the lift must fail, or the object moved by something else.
    snapshots: a list that receives (phase, RGB image of `camera`) at the end of each phase, for figures.
    planner(m, d, task, ik, fp) -> (tilt_deg, [q_pre, q_grasp, q_lift]) or None replaces solve_pick, for example the
    parallel preview of demos.openarm_preview. prepare(m, rng) may change masses and frictions before the start,
    layout(m, d) the start poses.
    camera "target" is a free camera 0.8 m from the target start, from the side of the working arm.
    """
    import mujoco
    task, m, d, iks, ctrl = start_episode(robot_dir, seed, jitter_m, finger_friction, prepare, layout)
    side, target = task["arm"], task["target"]
    sim = A.GuardedSim(m, d, task["movable"])
    renderer = mujoco.Renderer(m, 360, 480) if snapshots is not None else None

    view = camera
    if renderer is not None and camera == "target":
        view = mujoco.MjvCamera()
        view.lookat[:] = d.body(target).xpos + [0, 0, 0.05]
        view.distance, view.elevation = 0.8, -20.0
        yaw = float(task["pedestal"]["yaw"])
        view.azimuth = float(np.degrees(yaw)) + (110.0 if side == "left" else -110.0)

    def snap(phase: str) -> None:
        if renderer is not None:
            renderer.update_scene(d, camera=view)
            snapshots.append((phase, renderer.render().copy()))
    _ramp(sim, ctrl, ctrl, 0.5)
    snap("ready")
    fp = T.footprint(m, d, m.body(target).id)
    z0 = float(d.body(target).xipos[2])  # centre of mass: a scanned hull has its body origin off centre
    ik = iks[side]
    if planner is None:
        plan = O.solve_pick(ik, fp.center, grasp_z(fp), fp.center - O.shoulder_xy(m, d, side))
    else:
        plan = planner(m, d, task, ik, fp)
    row = {"seed": seed, "target_xy": fp.center.tolist(), "arm": side, "finger_friction": finger_friction}
    if plan is None:
        return {**row, "success": False, "failure_mode": "unreachable", "lift_m": 0.0}
    tilt, (q_pre, q_grasp, q_lift) = plan
    fing = m.actuator(O.name(O.FINGER_ACTUATOR[side])).id
    c = ctrl.copy()
    for q, secs, phase in ((q_pre, 1.5, "above"), (q_grasp, 1.0, "down")):
        c1 = c.copy()
        c1[ik.act] = ik.ctrl(q)
        _ramp(sim, c, c1, secs)
        c = c1
        snap(phase)
    _ramp(sim, c, c, 0.3)
    c1 = c.copy()
    c1[fing] = O.FINGER_SQUEEZE[side]
    _ramp(sim, c, c1, 0.8)
    snap("close")
    z_hand = float(d.site(O.name(f"{side}_grip_site")).xpos[2])
    c = c1
    c1 = c.copy()
    c1[ik.act] = ik.ctrl(q_lift, payload_kg=float(m.body_subtreemass[m.body(target).id]))  # mass from the scene
    _ramp(sim, c, c1, 1.5)
    _ramp(sim, c1, c1, 1.0)
    snap("lift and hold")
    if renderer is not None:
        renderer.close()
    return {**row, **judge(m, d, side, target, z0),
            "hand_rise_m": float(d.site(O.name(f"{side}_grip_site")).xpos[2] - z_hand),
            "finger_normal_N": normal_force(m, d, m.body(target).id,
                                            {m.body(O.name(f"openarm_{side}_ee_{f}_finger")).id for f in ("inner", "outer")}),
            "weight_N": float(m.body_subtreemass[m.body(target).id] * -m.opt.gravity[2]),
            "tilt_deg": tilt, "sim_seconds": float(d.time)}


def demos(scene: Path, out: Path, params: dict) -> dict:
    """Scripted picks of the target: seed 0 at the scanned layout, then seeds with the target moved by jitter_m."""
    os.environ.setdefault("MUJOCO_GL", "egl")
    rdir = SceneBundle(scene).stage_dir("robot")
    n, jitter = int(params.get("n_episodes", 10)), float(params.get("jitter_m", 0.03))
    fr = params.get("finger_friction")
    t0 = time.time()
    rows = [run_episode(rdir, s, 0.0 if s == 0 else jitter, fr) for s in range(n)]
    succ = sum(r["success"] for r in rows)
    stats = {"episodes": n, "successes": succ, "success_rate": succ / max(n, 1), "jitter_m": jitter,
             "finger_friction": fr if fr is not None else "upstream (1.0)",
             "failure_modes": {k: sum(r["failure_mode"] == k for r in rows) for k in {r["failure_mode"] for r in rows}},
             "lift_m_mean": float(np.mean([r["lift_m"] for r in rows])), "seconds": round(time.time() - t0, 1),
             "guard": "GuardedSim (core/audit.py)"}
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "demo_stats.json").write_text(json.dumps({**stats, "rows": rows}, indent=1) + "\n")
    return stats
