#!/usr/bin/env python3
"""Stage 1 of the README image: the SO-ARM100 arm picks up an apple in a MuJoCo physics simulation.

The image at the top of README.md shows the end state of this simulation. Nothing is posed by hand:
the arm moves with its position actuators, the gripper closes, friction holds the apple, the arm lifts it.

Idea and arm: the Rerun example "animated_urdf" shows this arm, the Standard Open Arm 100 of The Robot Studio
(https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd).
Model: MuJoCo Menagerie `trs_so_arm100` (third_party/mujoco_menagerie/trs_so_arm100, Apache-2.0),
derived by the Menagerie authors from the URDF of TheRobotStudio/SO-ARM100.
Ours: the apple (a procedural mesh), the table, the pick motion (inverse kinematics and waypoints).
Credits file: assets/readme/CREDITS.md.

Run (CPU, a few seconds):
  third_party/mujoco_playground/.venv/bin/python tools/hero_arm_apple.py
Output: logs/hero/so100_apple_scene.npz (meshes and poses for the renderer, stage 2: tools/hero_render_blender.py)
        assets/readme/so100_apple_grasp.json (the measured grasp: slip, contact forces, friction)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares

REPO = Path(__file__).resolve().parents[1]
ARM_XML = REPO / "third_party" / "mujoco_menagerie" / "trs_so_arm100" / "so_arm100.xml"
OUT_DIR = REPO / "assets" / "readme"

APPLE_RADIUS = 0.025  # m, nominal. A small apple: 52 mm at its widest ring. Apples of 56 mm and more slip out (--sweep).
APPLE_DENSITY = 800.0  # kg/m^3. Apples float: their density is below that of water.
FRICTION = 0.6  # sliding friction of jaw, apple and table. `--friction` changes it; `--sweep` tries several values.
APPLE_XY = (0.0, -0.36)  # m, in front of the arm. The arm base is at the origin and reaches along -y.
BLOCK_SIZE = (0.07, 0.07, 0.06)  # m. The apple starts on this block: the level gripper has room above the table.
ARM_JOINTS = ("Rotation", "Pitch", "Elbow", "Wrist_Pitch", "Wrist_Roll")
JAW_OPEN = 1.5  # rad
SQUEEZE = 0.02  # rad. The jaw target is this far past the jaw angle: closing torque = kp * SQUEEZE = 1 N m.
LIFT = 0.14  # m
APPROACH_DISTANCE = 0.09  # m between the start of the straight approach and the grasp
CLEARANCE = 0.008  # m between the fixed finger and the apple during the approach
LEVEL_REACH = np.array([0.0, -1.4, 2.6, -1.2, 1.57])  # a start for the solver: arm forward, gripper level
FPS = 30


def apple_mesh(radius: float, n_lat: int = 64, n_lon: int = 96, seed: int = 7):
    """An apple shape: a surface of revolution with a stem dimple, a base dimple with five lobes, and small bumps.

    Returns verts (n, 3), faces (m, 3) and uv (n, 2). The stem is at +z.
    """
    rng = np.random.default_rng(seed)
    phi = np.linspace(0.0, np.pi, n_lat)[:, None]  # 0 = top
    theta = np.linspace(0.0, 2.0 * np.pi, n_lon, endpoint=False)[None, :]
    rho = 1.0 - 0.34 * np.exp(-((phi / 0.40) ** 2)) - 0.20 * np.exp(-(((np.pi - phi) / 0.30) ** 2))
    rho = rho * (1.0 + 0.11 * np.cos(phi))  # shoulders wider than the base
    lobes = 0.035 * np.cos(5.0 * theta + 0.6) * np.exp(-(((np.pi - phi) / 0.9) ** 2))  # the five bumps at the base
    phases = rng.random(3) * 2.0 * np.pi
    low = sum(a * np.cos(k * theta + p) * np.sin(phi) for k, a, p in zip((1, 2, 3), (0.025, 0.018, 0.012), phases))
    rho = rho * (1.0 + lobes + low)  # no apple is a perfect solid of revolution
    ring_r = radius * rho * np.sin(phi)
    z = radius * 1.02 * rho * np.cos(phi)
    verts = np.stack([ring_r * np.cos(theta), ring_r * np.sin(theta), z + 0.0 * theta], -1)
    uv = np.stack([np.repeat(theta / (2 * np.pi), n_lat, 0), np.repeat(phi / np.pi, n_lon, 1)], -1)
    faces = []
    for i in range(n_lat - 1):
        for j in range(n_lon):
            a, b = i * n_lon + j, i * n_lon + (j + 1) % n_lon
            c, d = a + n_lon, b + n_lon
            # At a pole the ring is one point: the triangle with two pole vertices has no area. Leave it out.
            if i > 0:
                faces.append([a, c, b])
            if i < n_lat - 2:
                faces.append([b, c, d])
    return verts.reshape(-1, 3), np.asarray(faces, dtype=np.int32), uv.reshape(-1, 2)


def build(apple_radius: float = APPLE_RADIUS, friction: float = FRICTION):
    """The arm, a table plane and a free apple. Returns model, data and the apple mesh arrays."""
    spec = mujoco.MjSpec.from_file(str(ARM_XML))
    spec.option.timestep = 0.002
    mu = [friction, 0.005, 0.0001]
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], friction=mu)
    for geom in spec.geoms:  # the jaws get the same friction: MuJoCo uses the larger value of a contact pair
        if geom.contype != 0 or geom.conaffinity != 0:
            geom.friction = mu

    verts, faces, uv = apple_mesh(apple_radius)
    spec.add_mesh(name="apple", uservert=verts.reshape(-1).tolist(), userface=faces.reshape(-1).tolist())
    half = [BLOCK_SIZE[0] / 2, BLOCK_SIZE[1] / 2, BLOCK_SIZE[2] / 2]
    spec.worldbody.add_geom(name="block", type=mujoco.mjtGeom.mjGEOM_BOX, size=half, friction=mu,
                            pos=[APPLE_XY[0], APPLE_XY[1], half[2]], group=1)
    z0 = BLOCK_SIZE[2] - verts[:, 2].min() + 0.001
    apple = spec.worldbody.add_body(name="apple", pos=[APPLE_XY[0], APPLE_XY[1], z0])
    apple.add_freejoint(name="apple_free")
    apple.add_geom(name="apple", type=mujoco.mjtGeom.mjGEOM_MESH, meshname="apple", density=APPLE_DENSITY,
                   friction=mu, condim=4, group=2)

    model = spec.compile()
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    adr = model.joint("apple_free").qposadr[0]
    data.qpos[adr:adr + 7] = [APPLE_XY[0], APPLE_XY[1], z0, 1, 0, 0, 0]
    mujoco.mj_forward(model, data)
    return model, data, (verts, faces, uv)


class Gripper:
    """Geometry of the gripper in the frame of the body Fixed_Jaw, measured from the model."""

    def __init__(self, model: mujoco.MjModel):
        d = mujoco.MjData(model)
        mujoco.mj_resetDataKeyframe(model, d, model.key("home").id)
        d.qpos[model.joint("Jaw").qposadr[0]] = 0.0
        mujoco.mj_forward(model, d)
        self.body = model.body("Fixed_Jaw").id
        rot, pos = d.xmat[self.body].reshape(3, 3), d.xpos[self.body]

        def local(name):
            return rot.T @ (d.geom_xpos[model.geom(name).id] - pos)

        fixed = np.array([local(f"fixed_jaw_pad_{k}") for k in (1, 2, 3, 4)])
        moving = np.array([local(f"moving_jaw_pad_{k}") for k in (1, 2, 3, 4)])
        self.approach = fixed[0] - fixed[3]  # from the palm to the finger tip
        self.approach /= np.linalg.norm(self.approach)
        normal = moving[1:3].mean(0) - fixed[1:3].mean(0)  # from the fixed jaw to the closed moving jaw
        normal -= self.approach * (normal @ self.approach)
        self.normal = normal / np.linalg.norm(normal)
        self.pad = fixed[1:3].mean(0)  # middle of the fixed finger

    def grasp_point(self, offset: float) -> np.ndarray:
        """A point `offset` away from the fixed finger, toward the moving jaw (body frame)."""
        return self.pad + self.normal * offset


def solve_ik(model, gripper: Gripper, q_start, target, offset, multi_start: bool = True):
    """Joint angles (5) that put the grasp point on `target` with a level gripper.

    Level means: the fingers are parallel to the table, and the jaws close parallel to the table.
    These are 2 conditions. With the 3 conditions of the position they fix the 5 joints.
    Returns q, the position error [m], the tilt of the gripper [deg] and the finger direction (world frame).
    """
    d = mujoco.MjData(model)
    adr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
    lo = np.array([model.jnt_range[model.joint(j).id][0] for j in ARM_JOINTS])
    hi = np.array([model.jnt_range[model.joint(j).id][1] for j in ARM_JOINTS])
    point = gripper.grasp_point(offset)

    def errors(q):
        d.qpos[adr] = q
        mujoco.mj_kinematics(model, d)
        rot = d.xmat[gripper.body].reshape(3, 3)
        tilt = np.array([(rot @ gripper.approach)[2], (rot @ gripper.normal)[2]])
        return d.xpos[gripper.body] + rot @ point - target, tilt, rot @ gripper.approach

    def residual(q):
        e_pos, tilt, _ = errors(q)
        return np.concatenate([e_pos, 0.05 * tilt])  # 0.05 m: one radian of tilt counts like 5 cm

    starts = [np.asarray(q_start, float)]
    if multi_start:
        starts += [LEVEL_REACH, 0.5 * (lo + hi)]
    best = None
    for start in starts:
        sol = least_squares(residual, np.clip(start, lo + 1e-3, hi - 1e-3), bounds=(lo, hi))
        if best is None or sol.cost < best.cost - 1e-12:
            best = sol
    e_pos, tilt, finger_dir = errors(best.x)
    return best.x, float(np.linalg.norm(e_pos)), float(np.degrees(np.arcsin(np.clip(np.abs(tilt).max(), 0, 1)))), finger_dir


def jaw_contact_force(model, data, apple_geom: int, body: int) -> float:
    """Sum of the normal forces [N] between the apple and the collision geoms of one jaw body."""
    total, wrench = 0.0, np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        other = c.geom2 if c.geom1 == apple_geom else c.geom1 if c.geom2 == apple_geom else -1
        if other >= 0 and model.geom_bodyid[other] == body:
            mujoco.mj_contactForce(model, data, i, wrench)
            total += wrench[0]
    return total


def simulate(apple_radius: float = APPLE_RADIUS, friction: float = FRICTION, record: bool = True) -> dict:
    """Run the pick. Returns the measured result and, if `record`, the poses of all drawn geoms for each frame."""
    model, data, mesh = build(apple_radius, friction)
    grip = Gripper(model)
    arm_adr = [model.joint(j).qposadr[0] for j in ARM_JOINTS]
    arm_dof = [model.joint(j).dofadr[0] for j in ARM_JOINTS]
    arm_act = [model.actuator(j).id for j in ARM_JOINTS]
    kp = model.actuator_gainprm[arm_act, 0]
    jaw_act, jaw_adr = model.actuator("Jaw").id, model.joint("Jaw").qposadr[0]
    jaw_closed = model.jnt_range[model.joint("Jaw").id][0]
    apple_body, apple_geom = model.body("apple").id, model.geom("apple").id
    fixed_body, moving_body = model.body("Fixed_Jaw").id, model.body("Moving_Jaw").id
    ring = float(np.sqrt(mesh[0][:, 0] ** 2 + mesh[0][:, 1] ** 2).max())  # widest ring of the apple

    mesh_type = mujoco.mjtGeom.mjGEOM_MESH
    drawn = [g for g in range(model.ngeom) if model.geom_type[g] == mesh_type and model.geom_group[g] <= 2]
    apple_row = drawn.index(apple_geom)
    frames, log, snapshots, trace = [], {}, {}, []  # trace rows: time, apple xyz, gripper z, jaw angle, 2 forces
    scratch = mujoco.MjData(model)
    state = {"q": data.qpos[arm_adr].copy()}  # the joint angles that the arm must have now

    def step(n_steps: int = 1):
        for _ in range(n_steps):
            mujoco.mj_step(model, data)
            if len(frames) / FPS <= data.time:
                trace.append([data.time, *data.xpos[apple_body], data.xpos[fixed_body][2], data.qpos[jaw_adr],
                              jaw_contact_force(model, data, apple_geom, fixed_body),
                              jaw_contact_force(model, data, apple_geom, moving_body)])
                pose = np.concatenate([data.geom_xpos[drawn], data.geom_xmat[drawn]], axis=1)
                # MuJoCo moves a mesh to its center of mass. The renderer uses our own apple mesh: give the body pose.
                pose[apple_row] = np.concatenate([data.xpos[apple_body], data.xmat[apple_body]])
                frames.append(pose if record else None)

    def seconds(t: float) -> int:
        return int(round(t / model.opt.timestep))

    def target_with_gravity(q_des):
        """The actuators are springs (torque = kp * error). Shift the target by gravity torque / kp: no static sag."""
        scratch.qpos[:] = data.qpos
        scratch.qpos[arm_adr] = q_des
        scratch.qvel[:] = 0.0
        mujoco.mj_forward(model, scratch)
        return q_des + scratch.qfrc_bias[arm_dof] / kp

    def follow(waypoints, duration: float):
        """Move the arm through joint waypoints, with a smooth start and stop."""
        pts = np.vstack([state["q"]] + [np.asarray(w, float) for w in waypoints])
        n = seconds(duration)
        for k in range(n):
            s = (k + 1) / n
            x = (3 * s**2 - 2 * s**3) * (len(pts) - 1)
            i = min(int(x), len(pts) - 2)
            data.ctrl[arm_act] = target_with_gravity(pts[i] + (pts[i + 1] - pts[i]) * (x - i))
            step()
        state["q"] = pts[-1]

    def hold(duration: float):
        for _ in range(seconds(duration)):
            data.ctrl[arm_act] = target_with_gravity(state["q"])
            step()

    def line(q_start, p_from, p_to, offset, n: int = 12):
        """Joint waypoints for a straight line of the grasp point: one inverse-kinematics solution for each point."""
        waypoints, q = [], q_start
        for s in np.linspace(0.0, 1.0, n + 1)[1:]:
            q = solve_ik(model, grip, q, p_from + s * (p_to - p_from), offset, multi_start=False)[0]
            waypoints.append(q)
        return waypoints

    # 0. Let the apple settle on the table. Open the gripper.
    data.ctrl[arm_act] = data.qpos[arm_adr]
    data.ctrl[jaw_act] = JAW_OPEN
    step(seconds(0.6))
    apple_start = data.xpos[apple_body].copy()

    # 1. Go in front of the apple, fingers level with its widest ring. Then go straight to it:
    #    the fixed finger passes the widest ring with CLEARANCE.
    ring_height = float(mesh[0][np.argmax(mesh[0][:, 0] ** 2 + mesh[0][:, 1] ** 2), 2])
    grasp_at = apple_start + [0.0, 0.0, ring_height]
    offset = ring + CLEARANCE
    q_grasp, e_pos, e_ang, finger_dir = solve_ik(model, grip, LEVEL_REACH, grasp_at, offset)
    before = grasp_at - APPROACH_DISTANCE * finger_dir
    q_pre, e_pos_pre, e_ang_pre, _ = solve_ik(model, grip, q_grasp, before, offset)
    log["ik_position_error_mm"] = round(max(e_pos, e_pos_pre) * 1000, 3)
    log["ik_tilt_error_deg"] = round(max(e_ang, e_ang_pre), 3)
    follow([q_pre], 1.8)
    snapshots["pre"] = data.qpos.copy()
    follow(line(q_pre, before, grasp_at, offset), 1.4)
    hold(0.3)
    snapshots["grasp"] = data.qpos.copy()
    log["apple_pushed_before_grasp_mm"] = round(float(np.linalg.norm(data.xpos[apple_body] - apple_start)) * 1000, 2)

    # 2. Close the jaw until both jaws press on the apple. Then hold a fixed squeeze torque.
    n = seconds(1.2)
    for k in range(n):
        data.ctrl[jaw_act] = JAW_OPEN + (jaw_closed - JAW_OPEN) * (k + 1) / n
        data.ctrl[arm_act] = target_with_gravity(state["q"])
        step()
        if (jaw_contact_force(model, data, apple_geom, moving_body) > 0.5
                and jaw_contact_force(model, data, apple_geom, fixed_body) > 0.5):
            break
    # The position actuator is a spring. A target SQUEEZE past the measured angle gives a constant closing torque,
    # like a servo with a torque limit. After 0.6 s the jaw has stopped: keep that target for the lift.
    for _ in range(seconds(0.6)):
        data.ctrl[jaw_act] = data.qpos[jaw_adr] - SQUEEZE
        data.ctrl[arm_act] = target_with_gravity(state["q"])
        step()
    contact_angle = float(data.qpos[jaw_adr])
    data.ctrl[jaw_act] = contact_angle - SQUEEZE
    hold(0.3)
    snapshots["closed"] = data.qpos.copy()
    grasp_center = data.xpos[apple_body].copy()
    log["after_close"] = {
        "force_fixed_jaw_N": round(float(jaw_contact_force(model, data, apple_geom, fixed_body)), 2),
        "force_moving_jaw_N": round(float(jaw_contact_force(model, data, apple_geom, moving_body)), 2),
        "jaw_actuator_torque_Nm": round(float(data.actuator_force[jaw_act]), 3),
        "jaw_speed_rad_s": round(float(data.qvel[model.joint("Jaw").dofadr[0]]), 5),
    }

    # 3. Lift straight up. Then hold for 3 s and measure the slip of the apple in the gripper.
    follow(line(state["q"], grasp_at, grasp_at + [0.0, 0.0, LIFT], offset), 2.4)
    hold(0.5)

    def apple_in_gripper():
        rot = data.xmat[fixed_body].reshape(3, 3)
        return rot.T @ (data.xpos[apple_body] - data.xpos[fixed_body])

    rel0, t0, speed = apple_in_gripper(), data.time, 0.0
    for _ in range(seconds(3.0)):
        data.ctrl[arm_act] = target_with_gravity(state["q"])
        step()
        speed = max(speed, float(np.linalg.norm(data.cvel[apple_body][3:])))
    f_fixed = jaw_contact_force(model, data, apple_geom, fixed_body)
    f_moving = jaw_contact_force(model, data, apple_geom, moving_body)
    lifted = float(data.xpos[apple_body][2] - apple_start[2])
    weight = float(model.body_mass[apple_body]) * 9.81
    log.update({
        "friction": friction, "apple_radius_m": apple_radius, "apple_widest_ring_mm": round(ring * 2000, 1),
        "apple_mass_g": round(float(model.body_mass[apple_body]) * 1000, 1), "weight_N": round(weight, 3),
        "jaw_angle_rad": round(float(data.qpos[jaw_adr]), 4), "jaw_contact_angle_rad": round(contact_angle, 4),
        "apple_moved_while_closing_mm": round(float(np.linalg.norm(grasp_center - apple_start)) * 1000, 2),
        "lift_mm": round(lifted * 1000, 1), "hold_seconds": round(data.time - t0, 2),
        "slip_in_hold_mm": round(float(np.linalg.norm(apple_in_gripper() - rel0)) * 1000, 3),
        "max_apple_speed_in_hold_mm_s": round(speed * 1000, 3),
        "force_fixed_jaw_N": round(float(f_fixed), 2), "force_moving_jaw_N": round(float(f_moving), 2),
        "success": bool(lifted > 0.8 * LIFT and f_fixed > 0.1 and f_moving > 0.1),
        "sim_seconds": round(data.time, 2), "timestep_s": model.opt.timestep,
        "arm_joint_rad": {j: round(float(data.qpos[a]), 4) for j, a in zip(ARM_JOINTS, arm_adr)},
    })
    snapshots["hold"] = data.qpos.copy()
    result = {"log": log, "snapshots": snapshots, "trace": np.asarray(trace)}
    if record:
        result.update(model=model, data=data, mesh=mesh, drawn=drawn, frames=np.asarray(frames))
    return result


def export(result: dict, path: Path) -> None:
    """Write what the renderer needs: one mesh for each drawn geom, its material, and its pose in each frame."""
    model, drawn, mesh = result["model"], result["drawn"], result["mesh"]
    arrays = {"frames": result["frames"].astype(np.float32), "fps": FPS}
    names, materials = [], []
    for k, g in enumerate(drawn):
        mesh_id = model.geom_dataid[g]
        v0, nv = model.mesh_vertadr[mesh_id], model.mesh_vertnum[mesh_id]
        f0, nf = model.mesh_faceadr[mesh_id], model.mesh_facenum[mesh_id]
        arrays[f"v{k}"] = model.mesh_vert[v0:v0 + nv].astype(np.float32)
        arrays[f"f{k}"] = model.mesh_face[f0:f0 + nf].astype(np.int32)
        name = model.mesh(mesh_id).name
        if name == "apple":  # our own mesh, in the frame of the apple body: the stem is at +z
            arrays[f"v{k}"], arrays[f"f{k}"] = mesh[0].astype(np.float32), mesh[1].astype(np.int32)
        names.append(name)
        materials.append("apple" if name == "apple" else "servo" if name.endswith("_Motor") else "printed")
    arrays["names"], arrays["materials"] = np.array(names), np.array(materials)
    arrays["apple_top"] = float(mesh[0][:, 2].max())  # height of the shoulders above the mesh origin
    arrays["apple_stem_base"] = float(mesh[0][0, 2])  # height of the bottom of the stem dimple
    arrays["block_size"] = np.array(BLOCK_SIZE, dtype=np.float32)
    arrays["block_pos"] = np.array([APPLE_XY[0], APPLE_XY[1], BLOCK_SIZE[2] / 2], dtype=np.float32)
    arrays["trace"] = result["trace"].astype(np.float32)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **arrays)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--friction", type=float, default=FRICTION)
    ap.add_argument("--radius", type=float, default=APPLE_RADIUS)
    ap.add_argument("--sweep", action="store_true", help="try several friction values and print the result of each")
    ap.add_argument("--out", type=Path, default=REPO / "logs" / "hero" / "so100_apple_scene.npz",
                    help="scene file for the renderer (not in git)")
    args = ap.parse_args()
    if args.sweep:
        keys = ("friction", "apple_widest_ring_mm", "apple_mass_g", "success", "lift_mm", "slip_in_hold_mm",
                "jaw_angle_rad", "force_fixed_jaw_N", "force_moving_jaw_N")
        rows = [simulate(args.radius, mu, record=False)["log"] for mu in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)]
        rows += [simulate(r, args.friction, record=False)["log"] for r in (0.022, 0.024, 0.026, 0.027, 0.028, 0.030)]
        rows = [{k: row[k] for k in keys} for row in rows]
        for row in rows:
            print(json.dumps(row))
        (OUT_DIR / "so100_apple_sweep.json").write_text(json.dumps(rows, indent=1) + "\n")
        return
    result = simulate(args.radius, args.friction)
    export(result, args.out)
    log = dict(result["log"], frames=int(len(result["frames"])), scene=args.out.name)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "so100_apple_grasp.json").write_text(json.dumps(log, indent=1) + "\n")
    print(json.dumps(log))


if __name__ == "__main__":
    main()
