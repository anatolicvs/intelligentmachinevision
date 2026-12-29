"""One demonstration -> many: the trajectory half of RoboSplat on the SO-101 (ours). Playground environment.

  python -m imitation_learning.robosplat.generate plan --workers 32

For each new cube pose (x, y, yaw):
1. Key poses of the source demonstration move with the cube (equivariance, RoboSplat Sec. IV-B1): the grasp pose
   keeps its pose in the cube frame; the cube yaw folds into [-45, 45] degrees around the source yaw (4-fold
   symmetry of the cube). Pre-grasp and lift are the grasp pose moved up. The transport end (the goal) stays in the
   world frame.
2. Our damped least-squares IK (kinematics.py) gives joint targets; min-jerk joint paths and straight Cartesian
   lines join them.
3. The robot alone (cube parked out of reach) runs the targets in MuJoCo physics: this gives the joint positions
   that the images show, as upstream runs its plan in SAPIEN (robot_util.py:307-337). The gripper reading stops at
   the grasp width of the source, because the gripper would close on the cube.
4. After the gripper closes, the cube follows the gripper site rigidly (upstream: translation only,
   generate_demo.py:134-142). There is no contact physics in the generated demonstration.
5. Diagnostic only (RoboSplat does not do it, MimicGen does): the same actions run again with the cube in place.
   The result goes to the summary; it does not filter the demonstrations.
The images come later from the Gaussian splat (render.py).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np

from . import kinematics as K
from . import parallel, pins
from .collect import cube_sample


def source_keys(src: dict) -> dict:
    """Key frames of the source demonstration: grasp (the step before the cube lifts) and the hold at the goal."""
    cube, site, q = src["cube"], src["site"], src["q"]
    z_rest = float(cube[5, 2, 3])
    t_lift = int(next(t for t in range(5, len(cube)) if cube[t, 2, 3] > z_rest + 0.003))
    # Grasp pose: the closest approach of the gripper site to the cube before the lift (the jaws then close).
    t_g = int(np.argmin(np.linalg.norm(site[:t_lift, :3, 3] - cube[:t_lift, :3, 3], axis=1)))
    T_cube = K.planar_pose(cube[t_g, 0, 3], cube[t_g, 1, 3], cube[t_g, 2, 3], K.yaw_of(cube[t_g, :3, :3]))
    return {"t_lift": t_lift, "t_grasp": t_g, "z_rest": z_rest, "z_grasp": float(cube[t_g, 2, 3]),
            "yaw_src": K.yaw_of(T_cube[:3, :3]), "rel_grasp": np.linalg.inv(T_cube) @ site[t_g],
            "q_grasp": q[t_g].astype(float), "grip_width": float(np.median(q[t_lift + 5:t_lift + 40, 5])),
            "q_hold": np.median(q[100:], axis=0).astype(float)}


def setup_plan() -> dict:
    import json as _json

    import mujoco

    from . import world as W
    w = W.World()
    src = dict(np.load(pins.path("data", "source", "ep_0000.npz")))
    meta = _json.loads(pins.path("data", "world.json").read_text())
    jr = w.m.jnt_range[[mujoco.mj_name2id(w.m, mujoco.mjtObj.mjOBJ_JOINT, f"robot/{j}") for j in pins.JOINTS]]
    return {"world": w, "keys": source_keys(src), "scale": np.asarray(meta["action_scale"]),
            "scratch": mujoco.MjData(w.m), "jnt_range": jr}


def plan_targets(st: dict, cube_new, q0: np.ndarray) -> tuple[np.ndarray, dict]:
    """Joint targets (DEMO_STEPS, 6) for a cube at (x, y, yaw) from the start joints q0, and IK facts."""
    w, keys, d = st["world"], st["keys"], st["scratch"]
    m = w.m
    arm_q, arm_d, jr = w.joint_qadr[:5], w.joint_dadr[:5], st["jnt_range"][:5]
    x, y, yaw = cube_new
    yaw_f = K.fold_yaw(yaw, keys["yaw_src"], 4)
    T_grasp = K.planar_pose(x, y, keys["z_grasp"], yaw_f) @ keys["rel_grasp"]
    info = {"yaw_folded": yaw_f, "delta_yaw_deg": float(np.degrees(yaw_f - keys["yaw_src"]))}

    def ik(T, q_init, tag):
        q, ep, er = K.solve_ik(m, d, w.site, arm_q, arm_d, T, q_init, jr)
        info[f"ik_{tag}_pos_mm"] = max(info.get(f"ik_{tag}_pos_mm", 0.0), 1000 * ep)
        info[f"ik_{tag}_rot_deg"] = max(info.get(f"ik_{tag}_rot_deg", 0.0), float(np.degrees(er)))
        return q

    q_grasp = ik(T_grasp, keys["q_grasp"][:5], "grasp")
    T_pre = T_grasp.copy()
    T_pre[2, 3] += pins.PREGRASP_HEIGHT
    q_pre = ik(T_pre, q_grasp, "pre")
    descend, q_prev = [], q_pre
    for s in np.arange(1, pins.DESCEND_STEPS + 1) / pins.DESCEND_STEPS:
        T = T_grasp.copy()
        T[2, 3] += (1 - s) * pins.PREGRASP_HEIGHT
        q_prev = ik(T, q_prev, "line")
        descend.append(q_prev)
    lift, q_prev = [], q_grasp
    for s in np.arange(1, pins.LIFT_STEPS + 1) / pins.LIFT_STEPS:
        T = T_grasp.copy()
        T[2, 3] += s * pins.LIFT_HEIGHT
        q_prev = ik(T, q_prev, "line")
        lift.append(q_prev)
    g_open = pins.HOVER[5]
    g_close = float(m.actuator_ctrlrange[5, 0])  # MuJoCo clips the expert's lower commands to this value
    rows = []
    for s in K.min_jerk(pins.APPROACH_STEPS):
        rows.append([*(q0[:5] + s * (q_pre - q0[:5])), g_open])
    rows += [[*q, g_open] for q in descend]
    rows += [[*q_grasp, g_open]] * pins.SETTLE_STEPS
    ramp = pins.CLOSE_RAMP
    for i in range(1, pins.CLOSE_STEPS + 1):
        rows.append([*q_grasp, g_open + min(1.0, i / ramp) * (g_close - g_open)])
    rows += [[*q, g_close] for q in lift]
    q_hold = keys["q_hold"][:5]
    for s in K.min_jerk(pins.TRANSPORT_STEPS):
        rows.append([*(lift[-1] + s * (q_hold - lift[-1])), g_close])
    while len(rows) < pins.DEMO_STEPS:
        rows.append([*q_hold, g_close])
    info["t_attach"] = pins.APPROACH_STEPS + pins.DESCEND_STEPS + pins.SETTLE_STEPS + pins.CLOSE_STEPS - 1
    info["ik_ok"] = max(info["ik_grasp_pos_mm"], info["ik_pre_pos_mm"], info["ik_line_pos_mm"]) < 1000 * pins.IK_POS_TOL
    return np.asarray(rows[:pins.DEMO_STEPS]), info


def generate_one(st: dict, index: int, replay: bool = True) -> dict:
    """Plan, run robot-only, attach the cube, and (diagnostic) replay with the cube in place."""
    import mujoco
    w, keys = st["world"], st["keys"]
    cube_new = cube_sample(pins.GEN_SEED, index)
    seed = pins.GEN_SEED * 1000 + index
    w.reset(seed, pins.FAR_CUBE)
    q0 = w.q()
    targets, info = plan_targets(st, cube_new, q0)
    actions = ((targets - np.asarray(pins.HOVER)) / st["scale"]).astype(np.float32)
    q, site = [], []
    for a in actions:
        q.append(w.q())
        site.append(w.site_pose())
        w.step(a)
    q, site = np.asarray(q), np.asarray(site)
    q[:, 5] = np.maximum(q[:, 5], keys["grip_width"])  # the jaws stop at the cube
    d = st["scratch"]
    bodies = np.tile(np.eye(4), (len(q), len(w.bodies), 1, 1))
    for t in range(len(q)):
        d.qpos[w.joint_qadr] = q[t]
        mujoco.mj_kinematics(w.m, d)
        bodies[t, :, :3, :3] = d.xmat[w.bodies].reshape(-1, 3, 3)
        bodies[t, :, :3, 3] = d.xpos[w.bodies]
    x, y, yaw = cube_new
    T_cube0 = K.planar_pose(x, y, keys["z_rest"], yaw)
    ta = info["t_attach"]
    cube = np.tile(T_cube0, (len(q), 1, 1))
    for t in range(ta + 1, len(q)):
        cube[t] = site[t] @ np.linalg.inv(site[ta]) @ T_cube0
    info.update({"index": index, "seed": seed, "cube": list(cube_new),
                 "track_grasp_mm": float(1000 * np.linalg.norm(site[ta, :3, 3] - (K.planar_pose(
                     x, y, keys["z_grasp"], info["yaw_folded"]) @ keys["rel_grasp"])[:3, 3])),
                 "final_cube_to_goal": float(np.linalg.norm(cube[-1, :3, 3] - np.asarray(pins.GOAL)))})
    if replay:
        w.reset(seed, cube_new)
        info["replay_start_q_diff"] = float(np.abs(w.q() - q0).max())
        for a in actions:
            w.step(a)
        ok, dist = w.success()
        info["replay_success"], info["replay_dist"] = bool(ok), float(dist)
    return {"q": q.astype(np.float32), "action": actions, "cube": cube.astype(np.float32),
            "site": site.astype(np.float32), "bodies": bodies.astype(np.float32), "meta": info}


def task_plan(index: int) -> dict:
    from .collect import save_episode
    ep = generate_one(parallel.state(), index)
    if ep["meta"]["ik_ok"]:
        save_episode(pins.path("data", "gen_plan", f"ep_{index:04d}.npz"), ep)
    return ep["meta"]


def cmd_plan(args) -> int:
    t0 = time.time()
    metas = parallel.run("imitation_learning.robosplat.generate.task_plan", list(range(args.n)), args.workers,
                         "imitation_learning.robosplat.generate.setup_plan")
    ok = [m for m in metas if m["ik_ok"]]
    kept = [m["index"] for m in ok][:pins.SCALING_N[-1]]
    rep = [m["replay_success"] for m in metas if m["index"] in kept]
    summary = {"attempts": len(metas), "ik_ok": len(ok), "kept": kept, "seconds": round(time.time() - t0, 1),
               "workers": args.workers, "replay_success": int(sum(rep)), "replay_n": len(rep),
               "keys": {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                        for k, v in source_keys(dict(np.load(pins.path("data", "source", "ep_0000.npz")))).items()},
               "episodes": metas}
    pins.path("data", "gen_plan", "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[generate] plans: IK ok {len(ok)}/{len(metas)}, kept {len(kept)}, physics replay success "
          f"{sum(rep)}/{len(rep)} in {summary['seconds']} s")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--n", type=int, default=pins.GEN_ATTEMPTS)
    p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    return {"plan": cmd_plan}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
