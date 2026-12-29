"""Audit every RP1 model file in MuJoCo (ours).

For each MJCF and URDF variant of third_party/rp1_description this script reports: sizes, mass,
height, joint ranges, actuators, inertia validity, mesh loading, self-collision at two poses,
a stand test under a PD law, physics steps per second on one CPU core, and one render.
It also compares each URDF file with the MJCF file of the same variant.

Usage (from the repository root):
  pixi run --frozen -e pora python integrations/rp1/audit_models.py
  MUJOCO_GL=egl pixi run --frozen -e pora python integrations/rp1/audit_models.py --render

Outputs: integrations/rp1/results/model_audit.json, integrations/rp1/figures/rp1_<variant>_<format>.png,
         integrations/rp1/figures/rp1_variants.png
"""

from __future__ import annotations

import argparse
import os
import pathlib
import platform
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

import rp1_common as rc

STAND_SECONDS = 20.0
STIFF_SCALE = 8.0
PD_LAW = "tau = clip(kp * (q_default - q) - kd * qd, -tau_max, tau_max), one time for each physics step"
PD_GAINS = {
    "deploy": "kp and kd of the deploy config (roboparty_inference), unchanged",
    "stiff": f"ours: kp of the deploy config times {STIFF_SCALE:g}, kd times sqrt({STIFF_SCALE:g})",
}


# --------------------------------------------------------------------------------------
# Static checks
# --------------------------------------------------------------------------------------

def _name(model, kind, index) -> str:
    return mujoco.mj_id2name(model, kind, int(index)) or f"#{int(index)}"


def summarize(model: mujoco.MjModel) -> dict:
    """Sizes and option values of a compiled model."""
    joints = rc.joint_map(model) if model.nu else None
    hinge = int(np.sum(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE))
    position_act = int(np.sum(model.actuator_biastype == mujoco.mjtBias.mjBIAS_AFFINE))
    return {
        "nq": int(model.nq), "nv": int(model.nv), "nu": int(model.nu),
        "nbody": int(model.nbody) - 1,                      # without the world body
        "njnt_hinge": hinge,
        "free_joint": bool(np.any(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)),
        "n_torque_motor": 0 if joints is None else int(joints.actuator.size),
        "n_position_actuator": position_act,
        "n_equality": int(model.neq),
        "ngeom_robot": int(rc.robot_geoms(model).size),
        "nmesh": int(model.nmesh),
        "nsensor": int(model.nsensor),
        "nkey": int(model.nkey),
        "total_mass_kg": float(model.body_mass.sum()),
        "timestep_s": float(model.opt.timestep),
        "integrator": mujoco.mjtIntegrator(model.opt.integrator).name,
        "solver": mujoco.mjtSolver(model.opt.solver).name,
        "solver_iterations": int(model.opt.iterations),
    }


def joint_table(model: mujoco.MjModel) -> list[dict]:
    """One row for each hinge joint: range, passive terms, and the actuator on it."""
    actuator_of = {int(model.actuator_trnid[a, 0]): a for a in range(model.nu)}
    rows = []
    for j in np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_HINGE):
        dof = model.jnt_dofadr[j]
        row = {
            "joint": _name(model, mujoco.mjtObj.mjOBJ_JOINT, j),
            "lower_rad": float(model.jnt_range[j, 0]), "upper_rad": float(model.jnt_range[j, 1]),
            "limited": bool(model.jnt_limited[j]),
            "armature": float(model.dof_armature[dof]), "damping": float(model.dof_damping[dof]),
            "frictionloss": float(model.dof_frictionloss[dof]),
            "actuator": None,
        }
        a = actuator_of.get(int(j))
        if a is not None:
            position = int(model.actuator_biastype[a]) == int(mujoco.mjtBias.mjBIAS_AFFINE)
            row["actuator"] = {
                "type": "position" if position else "motor",
                "ctrl_min": float(model.actuator_ctrlrange[a, 0]),
                "ctrl_max": float(model.actuator_ctrlrange[a, 1]),
                "kp": float(model.actuator_gainprm[a, 0]) if position else None,
                "kv": float(-model.actuator_biasprm[a, 2]) if position else None,
            }
        rows.append(row)
    return rows


def _inertia_problem(mass: float, tensor: np.ndarray) -> str | None:
    """Physical validity of one rigid body: mass > 0, positive definite, triangle rule."""
    if mass <= 0.0:
        return f"mass {mass:g} <= 0"
    values = np.linalg.eigvalsh(tensor)
    if values[0] <= 0.0:
        return f"not positive definite (smallest principal moment {values[0]:.3e})"
    if values[0] + values[1] < values[2] * (1.0 - 1e-9):
        return f"triangle rule: {values[0]:.3e} + {values[1]:.3e} < {values[2]:.3e}"
    return None


def _tensor(xx, yy, zz, xy, xz, yz) -> np.ndarray:
    return np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]], dtype=np.float64)


def inertia_check_source(path: pathlib.Path) -> dict:
    """Check the inertia values in the XML source, before the MuJoCo compiler can repair them."""
    root = ET.parse(path).getroot()
    bad, count = [], 0
    if root.tag == "robot":                                  # URDF
        for link in root.findall("link"):
            mass, inertia = link.find("inertial/mass"), link.find("inertial/inertia")
            if mass is None or inertia is None:
                bad.append({"body": link.get("name"), "problem": "no inertial element"})
                continue
            count += 1
            tensor = _tensor(*(float(inertia.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")))
            problem = _inertia_problem(float(mass.get("value")), tensor)
            if problem:
                bad.append({"body": link.get("name"), "problem": problem})
    else:                                                    # MJCF
        for body in root.iter("body"):
            inertial = body.find("inertial")
            if inertial is None:
                bad.append({"body": body.get("name"), "problem": "no inertial element"})
                continue
            count += 1
            if inertial.get("fullinertia"):
                tensor = _tensor(*(float(x) for x in inertial.get("fullinertia").split()))
            else:
                tensor = np.diag([float(x) for x in inertial.get("diaginertia").split()])
            problem = _inertia_problem(float(inertial.get("mass")), tensor)
            if problem:
                bad.append({"body": body.get("name"), "problem": problem})
    return {"bodies_checked": count, "invalid": bad}


def inertia_check_compiled(model: mujoco.MjModel) -> dict:
    """Check the inertia values that the simulator uses."""
    bad = []
    for b in range(1, model.nbody):
        problem = _inertia_problem(float(model.body_mass[b]), np.diag(model.body_inertia[b]))
        if problem:
            bad.append({"body": _name(model, mujoco.mjtObj.mjOBJ_BODY, b), "problem": problem})
    return {"bodies_checked": int(model.nbody) - 1, "invalid": bad}


def mesh_check(variant: rc.Variant, kind: str, model: mujoco.MjModel) -> dict:
    """Do all mesh files of the source exist, and did MuJoCo load each one with vertices?"""
    path = variant.mjcf_path if kind == "mjcf" else variant.urdf_path
    root = ET.parse(path).getroot()
    if kind == "mjcf":
        meshdir = root.find("compiler").get("meshdir", "")
        files = [path.parent / meshdir / mesh.get("file") for mesh in root.iter("mesh") if mesh.get("file")]
    else:
        files = [path.parent / mesh.get("filename") for mesh in root.iter("mesh")]
    unique = sorted({f.resolve() for f in files})
    missing = [str(f.relative_to(rc.DESCRIPTION_DIR.resolve())) for f in unique if not f.is_file()]
    empty = [_name(model, mujoco.mjtObj.mjOBJ_MESH, i) for i in range(model.nmesh) if model.mesh_vertnum[i] < 4]
    return {
        "files_referenced": len(unique),
        "files_missing": missing,
        "bytes_on_disk": int(sum(f.stat().st_size for f in unique if f.is_file())),
        "meshes_compiled": int(model.nmesh),
        "meshes_without_vertices": empty,
        "vertices": int(model.mesh_vertnum.sum()),
        "faces": int(model.mesh_facenum.sum()),
    }


def self_collision(model: mujoco.MjModel, joints: rc.JointMap, angles: np.ndarray) -> dict:
    """Contacts between two robot geoms at one pose. The base is high above the floor."""
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, angles, clearance=1.0)
    pairs = []
    for contact in data.contact[:data.ncon]:
        b1, b2 = model.geom_bodyid[contact.geom1], model.geom_bodyid[contact.geom2]
        if b1 == 0 or b2 == 0:
            continue
        pairs.append({
            "geom1": _name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom1),
            "geom2": _name(model, mujoco.mjtObj.mjOBJ_GEOM, contact.geom2),
            "body1": _name(model, mujoco.mjtObj.mjOBJ_BODY, b1),
            "body2": _name(model, mujoco.mjtObj.mjOBJ_BODY, b2),
            "distance_m": float(contact.dist),
        })
    return {"contacts": len(pairs), "penetrating": sum(p["distance_m"] < 0 for p in pairs), "pairs": pairs}


def standing_height(model: mujoco.MjModel, joints: rc.JointMap, angles: np.ndarray) -> dict:
    """Height of the robot from the lowest to the highest geom, with the feet on the floor."""
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, angles, clearance=0.0)
    low, high = rc.geom_z_extent(model, data, rc.robot_geoms(model))
    qadr, _ = rc.free_joint_addresses(model)
    return {"height_m": high - low, "base_height_m": float(data.qpos[qadr + 2])}


# --------------------------------------------------------------------------------------
# Dynamic checks
# --------------------------------------------------------------------------------------

def pd_torque(model, data, joints: rc.JointMap, target, kp, kd) -> np.ndarray:
    torque = kp * (target - data.qpos[joints.qpos]) - kd * data.qvel[joints.dof]
    return np.clip(torque, -joints.torque_limit, joints.torque_limit)


def passive_balance(model: mujoco.MjModel, joints: rc.JointMap, cfg: rc.DeployConfig) -> dict:
    """Can the ankle springs alone keep the robot upright? Compare them with the gravity term.

    A body that stands on flat feet is an inverted pendulum about the ankle pitch axes.
    Gravity pulls it over with m * g * h for each radian of lean. The two ankle pitch joints push
    back with 2 * kp for each radian. If 2 * kp is smaller, a PD law cannot hold the pose.
    """
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, cfg.default_angle, clearance=0.001)
    ankles = [i for i, name in enumerate(joints.names) if name.endswith("ankle_pitch_joint")]
    ankle_z = float(np.mean([data.xanchor[model.actuator_trnid[joints.actuator[i], 0]][2] for i in ankles]))
    root = int(model.jnt_bodyid[np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)[0]])
    com = data.subtree_com[root]
    mass = float(model.body_subtreemass[root])
    height = float(com[2] - ankle_z)
    gravity_term = mass * float(np.linalg.norm(model.opt.gravity)) * height
    spring = float(sum(cfg.kp[i] for i in ankles))
    return {
        "mass_kg": mass,
        "com_height_above_ankle_m": height,
        "gravity_term_nm_per_rad": gravity_term,
        "ankle_pitch_kp_sum_nm_per_rad": spring,
        "ankle_springs_can_hold": bool(spring > gravity_term),
    }


def stand_test(model: mujoco.MjModel, joints: rc.JointMap, cfg: rc.DeployConfig,
               seconds: float = STAND_SECONDS, timestep: float | None = None,
               gain_scale: float = 1.0) -> dict:
    """Hold the default pose with the PD law. Report the time until a fall and the base drift.

    gain_scale multiplies kp. kd gets the square root of it, so the damping ratio stays the same.
    """
    import dataclasses
    cfg = dataclasses.replace(cfg, kp=cfg.kp * gain_scale, kd=cfg.kd * np.sqrt(gain_scale))
    model = model if timestep is None else _with_timestep(model, timestep)
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, cfg.default_angle, clearance=0.001)
    qadr, _ = rc.free_joint_addresses(model)
    start_xy, start_z = data.qpos[qadr:qadr + 2].copy(), float(data.qpos[qadr + 2])
    steps = int(round(seconds / model.opt.timestep))
    fell_at, max_xy, max_tilt, peak_ratio, saturated = None, 0.0, 0.0, 0.0, 0
    for step in range(steps):
        torque = pd_torque(model, data, joints, cfg.default_angle, cfg.kp, cfg.kd)
        data.ctrl[:] = 0.0
        data.ctrl[joints.actuator] = torque
        mujoco.mj_step(model, data)
        gravity = rc.projected_gravity(data.qpos[qadr + 3:qadr + 7])
        tilt = float(np.degrees(np.arccos(np.clip(-gravity[2], -1.0, 1.0))))
        max_tilt = max(max_tilt, tilt)
        max_xy = max(max_xy, float(np.linalg.norm(data.qpos[qadr:qadr + 2] - start_xy)))
        ratio = np.abs(torque) / joints.torque_limit
        peak_ratio = max(peak_ratio, float(ratio.max()))
        saturated += int(np.any(ratio >= 1.0))
        unstable = not np.all(np.isfinite(data.qpos))
        if unstable or gravity[2] > cfg.gravity_z_upper or data.qpos[qadr + 2] < 0.5 * start_z:
            fell_at = (step + 1) * model.opt.timestep
            break
    w, x, y, z = data.qpos[qadr + 3:qadr + 7]
    yaw = float(np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))))
    final_torque = pd_torque(model, data, joints, cfg.default_angle, cfg.kp, cfg.kd)
    return {
        "timestep_s": float(model.opt.timestep),
        "gain_scale": gain_scale,
        "seconds_requested": seconds,
        "stood_s": float(seconds if fell_at is None else fell_at),
        "fell": fell_at is not None,
        "fall_rule": f"gravity_b.z > {cfg.gravity_z_upper} (deploy config) or base below half its start height",
        "base_drift_xy_m": float(np.linalg.norm(data.qpos[qadr:qadr + 2] - start_xy)),
        "base_drift_xy_max_m": max_xy,
        "base_drift_z_m": float(data.qpos[qadr + 2] - start_z),
        "base_yaw_deg": yaw,
        "max_tilt_deg": max_tilt,
        "peak_torque_ratio": peak_ratio,
        "steps_with_a_saturated_motor": saturated,
        "final_joint_error_max_rad": float(np.abs(cfg.default_angle - data.qpos[joints.qpos]).max()),
        "final_torque_abs_max_nm": float(np.abs(final_torque).max()),
    }


def _with_timestep(model: mujoco.MjModel, timestep: float) -> mujoco.MjModel:
    import copy
    clone = copy.copy(model)
    clone.opt.timestep = timestep
    return clone


def speed_test(model: mujoco.MjModel, joints: rc.JointMap, cfg: rc.DeployConfig,
               steps: int = 2000, repeats: int = 3) -> dict:
    """Physics steps per second on one CPU core, while the robot stands under the PD law."""
    core = None
    if hasattr(os, "sched_getaffinity"):
        core = sorted(os.sched_getaffinity(0))[0]
        previous = os.sched_getaffinity(0)
        os.sched_setaffinity(0, {core})
    try:
        best = np.inf
        for _ in range(repeats):
            data = mujoco.MjData(model)
            rc.set_pose(model, data, joints, cfg.default_angle, clearance=0.001)
            for _ in range(200):                              # settle on the floor first
                data.ctrl[joints.actuator] = pd_torque(model, data, joints, cfg.default_angle, cfg.kp, cfg.kd)
                mujoco.mj_step(model, data)
            start = time.perf_counter()
            for _ in range(steps):
                data.ctrl[joints.actuator] = pd_torque(model, data, joints, cfg.default_angle, cfg.kp, cfg.kd)
                mujoco.mj_step(model, data)
            best = min(best, time.perf_counter() - start)
    finally:
        if core is not None:
            os.sched_setaffinity(0, previous)
    rate = steps / best
    return {"steps_per_second": float(rate), "realtime_factor": float(rate * model.opt.timestep),
            "steps_timed": steps, "repeats": repeats, "pinned_core": core,
            "contacts_at_end": int(data.ncon)}


# --------------------------------------------------------------------------------------
# URDF against MJCF
# --------------------------------------------------------------------------------------

def compare_urdf_mjcf(variant: rc.Variant) -> dict:
    """List each difference between the URDF file and the MJCF file of one variant."""
    mjcf = rc.load_mjcf(variant, floor=False)
    raw = rc.load_urdf_raw(variant)
    floating = rc.load_urdf_floating(variant, floor=False)
    urdf_joints = rc.urdf_joint_limits(variant.urdf_path)
    urdf_masses = rc.urdf_link_masses(variant.urdf_path)
    mismatches: list[dict] = []

    def add(item, field, urdf_value, mjcf_value, note=""):
        mismatches.append({"item": item, "field": field, "urdf": urdf_value, "mjcf": mjcf_value, "note": note})

    # joints
    mjcf_rows = {row["joint"]: row for row in joint_table(mjcf)}
    urdf_moving = {name: info for name, info in urdf_joints.items() if info["type"] != "fixed"}
    for name in sorted(set(mjcf_rows) - set(urdf_moving)):
        add(name, "joint present", False, True)
    for name in sorted(set(urdf_moving) - set(mjcf_rows)):
        add(name, "joint present", True, False)
    order_same = [n for n in urdf_moving if n in mjcf_rows] == [n for n in mjcf_rows if n in urdf_moving]
    for name, row in mjcf_rows.items():
        info = urdf_moving.get(name)
        if info is None:
            continue
        for field, urdf_value, mjcf_value in (
            ("lower limit [rad]", info["lower"], row["lower_rad"]),
            ("upper limit [rad]", info["upper"], row["upper_rad"]),
            ("damping", info["damping"], row["damping"]),
            ("friction loss", info["friction"], row["frictionloss"]),
            ("armature", info["armature"], row["armature"]),
        ):
            if urdf_value is None or not np.isclose(urdf_value, mjcf_value, rtol=1e-6, atol=1e-9):
                add(name, field, urdf_value, mjcf_value)
        actuator = row["actuator"]
        if actuator is None:
            if info["mimic"] is None:
                add(name, "actuator", "effort limit %g" % info["effort"], None, "no MJCF actuator on this joint")
        elif actuator["type"] == "motor":
            if not np.isclose(info["effort"], actuator["ctrl_max"]):
                add(name, "effort limit [N m]", info["effort"], actuator["ctrl_max"])
        else:
            add(name, "actuator type", "effort limit %g N m" % info["effort"],
                "position, kp %g, kv %g" % (actuator["kp"], actuator["kv"]))
    velocity_limits = sorted({info["velocity"] for info in urdf_moving.values() if info["velocity"] is not None})
    mimic_joints = sorted(name for name, info in urdf_moving.items() if info["mimic"] is not None)

    # joint axes: compare in the world frame at the zero pose, base at the same place
    axis_error = 0.0
    d_m, d_u = mujoco.MjData(mjcf), mujoco.MjData(floating)
    q_m, _ = rc.free_joint_addresses(mjcf)
    q_u, _ = rc.free_joint_addresses(floating)
    d_u.qpos[q_u:q_u + 7] = d_m.qpos[q_m:q_m + 7]
    mujoco.mj_forward(mjcf, d_m)
    mujoco.mj_forward(floating, d_u)
    for name in mjcf_rows:
        ju = mujoco.mj_name2id(floating, mujoco.mjtObj.mjOBJ_JOINT, name)
        jm = mujoco.mj_name2id(mjcf, mujoco.mjtObj.mjOBJ_JOINT, name)
        if ju >= 0:
            axis_error = max(axis_error, float(np.linalg.norm(d_u.xaxis[ju] - d_m.xaxis[jm])))

    # masses and inertial frames
    mass_rows = []
    for b in range(1, mjcf.nbody):
        name = _name(mjcf, mujoco.mjtObj.mjOBJ_BODY, b)
        if name not in urdf_masses:
            add(name, "body present", False, True)
            continue
        if not np.isclose(urdf_masses[name], mjcf.body_mass[b], rtol=1e-6, atol=1e-9):
            add(name, "mass [kg]", urdf_masses[name], float(mjcf.body_mass[b]))
        mass_rows.append(name)
    for name in sorted(set(urdf_masses) - set(mass_rows)):
        bu = mujoco.mj_name2id(mjcf, mujoco.mjtObj.mjOBJ_BODY, name)
        if bu < 0:
            add(name, "body present", True, False)

    # forward kinematics at 20 random poses inside the joint limits
    rng = np.random.default_rng(0)
    fk_error = com_error = 0.0
    shared = [n for n in mjcf_rows if mujoco.mj_name2id(floating, mujoco.mjtObj.mjOBJ_JOINT, n) >= 0]
    for _ in range(20):
        for name in shared:
            jm = mujoco.mj_name2id(mjcf, mujoco.mjtObj.mjOBJ_JOINT, name)
            ju = mujoco.mj_name2id(floating, mujoco.mjtObj.mjOBJ_JOINT, name)
            angle = rng.uniform(*mjcf.jnt_range[jm])
            d_m.qpos[mjcf.jnt_qposadr[jm]] = angle
            d_u.qpos[floating.jnt_qposadr[ju]] = angle
        mujoco.mj_forward(mjcf, d_m)
        mujoco.mj_forward(floating, d_u)
        for name in mass_rows:
            bm = mujoco.mj_name2id(mjcf, mujoco.mjtObj.mjOBJ_BODY, name)
            bu = mujoco.mj_name2id(floating, mujoco.mjtObj.mjOBJ_BODY, name)
            fk_error = max(fk_error, float(np.linalg.norm(d_m.xpos[bm] - d_u.xpos[bu])))
            com_error = max(com_error, float(np.linalg.norm(d_m.xipos[bm] - d_u.xipos[bu])))

    # collision geometry
    def collision_types(model):
        geoms = rc.robot_geoms(model)
        geoms = geoms[(model.geom_contype[geoms] != 0) | (model.geom_conaffinity[geoms] != 0)]
        kinds = [mujoco.mjtGeom(int(k)).name.replace("mjGEOM_", "").lower() for k in model.geom_type[geoms]]
        return {kind: kinds.count(kind) for kind in sorted(set(kinds))}

    raw_armature = float(np.abs(raw.dof_armature).max())
    return {
        "variant": variant.key,
        "urdf": variant.urdf, "mjcf": variant.mjcf,
        "urdf_moving_joints": len(urdf_moving),
        "urdf_fixed_joints": len(urdf_joints) - len(urdf_moving),
        "urdf_mimic_joints": len(mimic_joints),
        "mjcf_hinge_joints": len(mjcf_rows),
        "mjcf_equality_constraints": int(mjcf.neq),
        "joint_order_same": bool(order_same),
        "total_mass_urdf_xml_kg": float(sum(urdf_masses.values())),
        "total_mass_mjcf_kg": float(mjcf.body_mass.sum()),
        "total_mass_urdf_raw_mujoco_load_kg": float(raw.body_mass.sum()),
        "urdf_velocity_limits_rad_s": velocity_limits,
        "mjcf_velocity_limits": "none (MJCF has no joint velocity limit)",
        "joint_axis_max_difference": axis_error,
        "body_position_max_difference_m": fk_error,
        "body_com_max_difference_m": com_error,
        "collision_geoms_urdf": collision_types(floating),
        "collision_geoms_mjcf": collision_types(mjcf),
        "urdf_raw_mujoco_load": {
            "free_joint": bool(np.any(raw.jnt_type == mujoco.mjtJoint.mjJNT_FREE)),
            "nu": int(raw.nu),
            "armature_max": raw_armature,
            "note": "MuJoCo fuses the base link into the world, adds no actuator, and does not read "
                    "the armature attribute of <dynamics>.",
        },
        "mismatch_count": len(mismatches),
        "mismatches": mismatches,
    }


# --------------------------------------------------------------------------------------
# Rendering
# --------------------------------------------------------------------------------------

def render_variant(model: mujoco.MjModel, joints: rc.JointMap, angles: np.ndarray, path: pathlib.Path,
                   visual_groups: tuple[int, ...], collision_groups: tuple[int, ...],
                   width: int = 480, height: int = 720) -> None:
    """Write one PNG: left the visual geoms, right the collision geoms, at the default pose."""
    from PIL import Image

    model.vis.global_.offwidth = max(int(model.vis.global_.offwidth), width)
    model.vis.global_.offheight = max(int(model.vis.global_.offheight), height)
    data = mujoco.MjData(model)
    rc.set_pose(model, data, joints, angles, clearance=0.0)
    low, high = rc.geom_z_extent(model, data, rc.robot_geoms(model))
    qadr, _ = rc.free_joint_addresses(model)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.lookat[:] = [data.qpos[qadr], data.qpos[qadr + 1], 0.5 * (low + high)]
    camera.distance, camera.azimuth, camera.elevation = 2.3, 145.0, -12.0
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, rc.FLOOR_NAME)
    floor_group = int(model.geom_group[floor])
    model.geom_group[floor] = 5                              # show the floor in both panels
    panels = []
    try:
        with mujoco.Renderer(model, height=height, width=width) as renderer:
            for groups in (visual_groups, collision_groups):
                option = mujoco.MjvOption()
                option.geomgroup[:] = 0
                option.geomgroup[5] = 1
                for group in groups:
                    option.geomgroup[group] = 1
                renderer.update_scene(data, camera=camera, scene_option=option)
                panels.append(renderer.render().copy())
    finally:
        model.geom_group[floor] = floor_group
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.concatenate(panels, axis=1)).save(path)


def contact_sheet(paths: list[tuple[str, pathlib.Path]], out: pathlib.Path) -> None:
    """Join the single renders into one figure with a caption above each."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image

    columns = len(paths) // 2
    figure, axes = plt.subplots(2, columns, figsize=(4.0 * columns, 6.9))
    for axis, (title, path) in zip(axes.ravel(), paths):
        axis.imshow(Image.open(path))
        axis.set_title(title, fontsize=10)
        axis.axis("off")
    figure.suptitle("RP1 model variants at the default pose. Each panel: visual geoms (left), collision geoms (right).",
                    fontsize=12)
    figure.tight_layout()
    figure.savefig(out, dpi=110)
    plt.close(figure)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------

def audit_one(variant: rc.Variant, kind: str, cfg: rc.DeployConfig, render: bool, quick: bool) -> dict:
    """All checks for one variant in one format (kind: 'mjcf' or 'urdf')."""
    path = variant.mjcf_path if kind == "mjcf" else variant.urdf_path
    load = rc.load_mjcf if kind == "mjcf" else rc.load_urdf_floating
    model = load(variant, floor=True)
    joints = rc.joint_map(model)
    if joints.actuator.size != cfg.joint_num:
        raise ValueError(f"{path}: {joints.actuator.size} torque motors, deploy config has {cfg.joint_num}")
    zero = np.zeros(cfg.joint_num)
    seconds = 2.0 if quick else STAND_SECONDS
    out = {
        "variant": variant.key, "format": kind, "file": str(path.relative_to(rc.DESCRIPTION_DIR)),
        "note": variant.note,
        "summary": summarize(model),
        "height": standing_height(model, joints, cfg.default_angle),
        "height_zero_pose": standing_height(model, joints, zero),
        "joints": joint_table(model),
        "inertia_source": inertia_check_source(path),
        "inertia_compiled": inertia_check_compiled(model),
        "meshes": mesh_check(variant, kind, model),
        "self_collision_default_pose": self_collision(model, joints, cfg.default_angle),
        "self_collision_zero_pose": self_collision(model, joints, zero),
        "passive_balance": passive_balance(model, joints, cfg),
        "stand_test": stand_test(model, joints, cfg, seconds),
        "stand_test_dt_0p002": stand_test(model, joints, cfg, seconds, timestep=0.002),
        "stand_test_stiff": stand_test(model, joints, cfg, seconds, gain_scale=STIFF_SCALE),
        "speed": speed_test(model, joints, cfg, steps=400 if quick else 2000, repeats=1 if quick else 3),
    }
    if kind == "urdf":
        raw = rc.load_urdf_raw(variant)
        out["joints"] = "see the MJCF entry of this variant; urdf_vs_mjcf lists each difference"
        out["raw_mujoco_load"] = summarize(raw)
        out["floating_base_note"] = ("free joint, torque motors and armature added in memory by "
                                     "rp1_common.load_urdf_floating")
    if render:
        png = rc.FIGURES_DIR / f"rp1_{variant.key}_{kind}.png"
        if kind == "mjcf":
            render_variant(model, joints, cfg.default_angle, png, visual_groups=(2,), collision_groups=(3,))
        else:
            render_variant(model, joints, cfg.default_angle, png, visual_groups=(1,), collision_groups=(0,))
        out["render"] = rc.repo_relative(png)
        out["render_file"] = str(png)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--render", action="store_true", help="write one PNG for each variant (needs MUJOCO_GL=egl)")
    parser.add_argument("--quick", action="store_true", help="2 s stand test and a short speed test")
    parser.add_argument("--out", type=pathlib.Path, default=rc.RESULTS_DIR / "model_audit.json")
    args = parser.parse_args()

    configs = {robot: rc.load_deploy_config(robot) for robot in {v.deploy_robot for v in rc.VARIANTS.values()}}
    report = {
        "generated_by": "integrations/rp1/audit_models.py",
        "mujoco_version": mujoco.__version__,
        "host": platform.node(),
        "cpu": _cpu_model(),
        "description_commit": _git_head(rc.DESCRIPTION_DIR),
        "inference_commit": _git_head(rc.INFERENCE_DIR),
        "licenses": rc.LICENSES,
        "pd_law": PD_LAW,
        "pd_gains": PD_GAINS,
        "pd_gain_source": {robot: str(cfg.path.relative_to(rc.INFERENCE_DIR)) for robot, cfg in configs.items()},
        "models": [],
        "urdf_vs_mjcf": [],
    }
    for variant in rc.VARIANTS.values():
        for kind in ("mjcf", "urdf"):
            entry = audit_one(variant, kind, configs[variant.deploy_robot], args.render, args.quick)
            report["models"].append(entry)
            s, t, stiff = entry["summary"], entry["stand_test"], entry["stand_test_stiff"]
            print(f"[rp1_audit] {variant.key:10s} {kind:4s} nq {s['nq']:2d} nv {s['nv']:2d} nu {s['nu']:2d} "
                  f"mass {s['total_mass_kg']:.2f} kg  height {entry['height']['height_m']:.3f} m  "
                  f"stand: deploy gains {t['stood_s']:.1f} s, stiff gains {stiff['stood_s']:.1f} s "
                  f"(drift {stiff['base_drift_xy_m'] * 1000:.1f} mm)  "
                  f"{entry['speed']['steps_per_second']:.0f} steps/s", flush=True)
        comparison = compare_urdf_mjcf(variant)
        report["urdf_vs_mjcf"].append(comparison)
        print(f"[rp1_audit] {variant.key:10s} URDF against MJCF: {comparison['mismatch_count']} mismatches, "
              f"body position difference {comparison['body_position_max_difference_m'] * 1000:.3f} mm", flush=True)
    if args.render:
        sheet = [(f"{m['variant']} ({m['format'].upper()}): {m['file']}", pathlib.Path(m.pop("render_file")))
                 for kind in ("mjcf", "urdf") for m in report["models"] if m["format"] == kind]
        contact_sheet(sheet, rc.FIGURES_DIR / "rp1_variants.png")
        report["figure"] = rc.repo_relative(rc.FIGURES_DIR / "rp1_variants.png")
    rc.dump_json(args.out, report)
    print(f"[rp1_audit] wrote {args.out}")


def _cpu_model() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def _git_head(path: pathlib.Path) -> str | None:
    import subprocess
    try:
        return subprocess.run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


if __name__ == "__main__":
    main()
