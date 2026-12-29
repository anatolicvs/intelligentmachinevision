"""Lesson 09 helpers (ours): the SO-101 arm and gripper in MuJoCo, inverse kinematics, the box, the grasp set, plots.

Nothing here is a task. The tests and run.py pass the functions of exercise.py or solution.py into these helpers.

Sources:
  MuJoCo Menagerie robotstudio_so101/so101.xml (Apache-2.0): the arm, its joint limits, the jaw geometry.
  LAB train-a-robot-arm/02: the robot base pose of the vial task, +90 degrees about world z, an XYZW tuple.
  Isaac Lab 3.0.0 (BSD-3-Clause), isaaclab/controllers/differential_ik.py: the damped least-squares step
    dq = J^T (J J^T + lambda^2 I)^-1 e that `dls_step` restates. The oracle test runs the original.
The box, the grasp set, the pre-grasp distance and the hold trial are ours.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any, Callable

import numpy as np

from physical_ai import course
from physical_ai.common import plots

HERE = pathlib.Path(__file__).resolve().parent
MENAGERIE = course.REPO / "third_party" / "mujoco_menagerie" / "robotstudio_so101"
ARM = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
G = 9.81

# The box of this lesson: 3 cm thick (the gripped size), 6 cm long, 5 cm tall [m].
BOX = (0.03, 0.06, 0.05)
FIXED_JAW_FACE = 0.008      # m, inner face of the fixed jaw from the wrist-roll axis (fixed_jaw_box4 of the model)
TCP_DEPTH = 0.085           # m, the tool point on the wrist-roll axis, below the gripper body origin
BACK = 0.05                 # m, the pre-grasp distance along the approach axis (ours, for this small arm)
POS_TOL, ANG_TOL = 0.002, 3.0   # m and degrees: a target counts as reached within these errors

# LAB train-a-robot-arm/02: the base sits at (-0.05, 0, 0) and turns +90 degrees about world z, XYZW tuple.
BASE_POS = (-0.05, 0.0, 0.0)
BASE_XYZW = (0.0, 0.0, 0.7071068, 0.7071068)


# ----------------------------------------------------------------------------------------------- SE(3) basics


def quat_wxyz_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def matrix_to_quat_wxyz(r: np.ndarray) -> np.ndarray:
    """A unit quaternion (w >= 0) of a rotation matrix; MuJoCo's own conversion."""
    import mujoco
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, np.asarray(r, dtype=np.float64).reshape(-1))
    return q if q[0] >= 0 else -q


def pose(position, rotation=None) -> np.ndarray:
    t = np.eye(4)
    t[:3, 3] = position
    if rotation is not None:
        t[:3, :3] = rotation
    return t


def rot_z(angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def base_pose() -> np.ndarray:
    """T_world_base of the vial task. The XYZW tuple of the page becomes WXYZ for the conversion."""
    x, y, z, w = BASE_XYZW
    return pose(BASE_POS, quat_wxyz_to_matrix((w, x, y, z)))


def tcp_frame(approach, closing) -> np.ndarray:
    """A rotation matrix with z = approach (palm to finger tips) and x = closing (fixed jaw to moving jaw)."""
    z = np.asarray(approach, dtype=np.float64)
    z = z / np.linalg.norm(z)
    x = np.asarray(closing, dtype=np.float64)
    x = x - z * (x @ z)
    x = x / np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


# ----------------------------------------------------------------------------------------------- the grasp set


def grasp_set(box=BOX) -> list[dict]:
    """Five grasps of the box in the box frame (centre of the box, z up), in our JSON schema.

    Each grasp: name, the tool frame in the object frame (position, quaternion WXYZ), the approach axis.
    The jaws close along the box x axis (3 cm). The wrist-roll axis passes FIXED_JAW_FACE from the fixed jaw, so it
    lies hx - FIXED_JAW_FACE from the box centre, towards the fixed jaw (-x).
    """
    hx, hy, _ = (s / 2 for s in box)
    c = -(hx - FIXED_JAW_FACE)
    x, y, z = np.eye(3)
    rows = [
        ("top_centre", (c, 0.0, 0.0), -z),
        ("top_plus_y", (c, 0.02, 0.0), -z),
        ("top_minus_y", (c, -0.02, 0.0), -z),
        ("end_plus_y", (c, hy - 0.014, 0.0), -y),       # comes from the +y end, the tips 3 cm inside
        ("end_minus_y", (c, -(hy - 0.014), 0.0), y),
    ]
    out = []
    for name, p, approach in rows:
        r = tcp_frame(approach, x)
        out.append({"name": name, "position": [round(float(v), 6) for v in p],
                    "quat_wxyz": [round(float(v), 9) for v in matrix_to_quat_wxyz(r)],
                    "approach": [float(v) for v in approach]})
    return out


def grasp_matrix(g: dict) -> np.ndarray:
    return pose(g["position"], quat_wxyz_to_matrix(g["quat_wxyz"]))


def grasp_json(grasps: list[dict]) -> str:
    """The grasp set as JSON text (our schema: version, object, frames, grasps)."""
    return json.dumps({"schema": "pai-grasps-1", "object": {"type": "box", "size_m": list(BOX)},
                       "frames": {"object": "box centre, z up", "tool": "z approach, x closing (fixed to moving jaw)"},
                       "grasps": grasps}, indent=1)


def box_poses(n: int, seed: int = 0, r_range=(0.12, 0.34), azimuth_deg: float = 60.0) -> list[np.ndarray]:
    """n upright boxes on the table (z = 0) in front of the robot: T_world_obj with a random yaw.

    Positions are polar around the pan axis in the base frame: radius r_range, azimuth +- azimuth_deg.
    """
    rng = np.random.default_rng(seed)
    t_wb = base_pose()
    pan = pan_axis_xy()
    out = []
    for _ in range(n):
        r = rng.uniform(*r_range)
        phi = np.radians(rng.uniform(-azimuth_deg, azimuth_deg))
        p_base = np.array([pan[0] + r * np.cos(phi), pan[1] + r * np.sin(phi), BOX[2] / 2])
        p_world = (t_wb @ np.r_[p_base, 1.0])[:3]
        p_world[2] = BOX[2] / 2
        out.append(pose(p_world, rot_z(rng.uniform(-np.pi, np.pi))))
    return out


# ----------------------------------------------------------------------------------------------- the arm


_ARM_CACHE: dict[str, Any] = {}


def arm():
    """The Menagerie SO-101 with a tool site "tcp" on the wrist-roll axis (z approach, x closing)."""
    if "model" not in _ARM_CACHE:
        import mujoco
        spec = mujoco.MjSpec.from_file(str(MENAGERIE / "so101.xml"))
        spec.body("gripper").add_site(name="tcp", pos=[0.0, 0.0, -TCP_DEPTH], quat=[0.0, 1.0, 0.0, 0.0])
        model = spec.compile()
        _ARM_CACHE.update(model=model, data=mujoco.MjData(model), site=model.site("tcp").id,
                          adr=[model.joint(j).qposadr[0] for j in ARM],
                          lo=np.array([model.jnt_range[model.joint(j).id][0] for j in ARM]),
                          hi=np.array([model.jnt_range[model.joint(j).id][1] for j in ARM]))
    return _ARM_CACHE


def pan_axis_xy() -> np.ndarray:
    """(x, y) of the vertical pan axis in the base frame, read from the model."""
    import mujoco
    a = arm()
    d = a["data"]
    d.qpos[:] = 0.0
    mujoco.mj_kinematics(a["model"], d)
    return d.xanchor[a["model"].joint("shoulder_pan").id][:2].copy()


def fk(q) -> np.ndarray:
    """T_base_tcp for the five arm joints q (MuJoCo forward kinematics)."""
    import mujoco
    a = arm()
    d = a["data"]
    d.qpos[:] = 0.0
    d.qpos[a["adr"]] = q
    mujoco.mj_kinematics(a["model"], d)
    return pose(d.site_xpos[a["site"]], d.site_xmat[a["site"]].reshape(3, 3))


def jacobian(q) -> np.ndarray:
    """The 6 x 5 geometric Jacobian of the tool site (linear rows, then angular rows) in the base frame."""
    import mujoco
    a = arm()
    m, d = a["model"], a["data"]
    d.qpos[:] = 0.0
    d.qpos[a["adr"]] = q
    mujoco.mj_kinematics(m, d)
    mujoco.mj_comPos(m, d)
    jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
    mujoco.mj_jacSite(m, d, jp, jr, a["site"])
    dof = [m.joint(j).dofadr[0] for j in ARM]
    return np.vstack([jp[:, dof], jr[:, dof]])


def rotation_error(r_des: np.ndarray, r_cur: np.ndarray) -> np.ndarray:
    """Axis-angle vector of r_des r_cur^T (base frame): the rotation that takes the current frame to the target."""
    import mujoco
    q = matrix_to_quat_wxyz(r_des @ r_cur.T)
    v = np.zeros(3)
    mujoco.mju_quat2Vel(v, q, 1.0)
    return v


def dls_step(jac: np.ndarray, error: np.ndarray, damping: float = 0.01) -> np.ndarray:
    """One damped least-squares step: dq = J^T (J J^T + damping^2 I)^-1 e (Isaac Lab's method "dls")."""
    j = np.asarray(jac, dtype=np.float64)
    return j.T @ np.linalg.solve(j @ j.T + damping ** 2 * np.eye(j.shape[0]), np.asarray(error, dtype=np.float64))


def angle_deg(r_a: np.ndarray, r_b: np.ndarray) -> float:
    c = (np.trace(r_a.T @ r_b) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def reach(t_base_tcp: np.ndarray, seeds: list[np.ndarray] | None = None, iters: int = 150, damping: float = 0.05,
          w_rot: float = 0.1) -> dict:
    """Inverse kinematics of the five arm joints for one tool frame: damped least squares from several starts.

    The error stacks the position error [m] and w_rot times the rotation error [rad]; joint limits clip each step.
    Returns {"ok": both errors within POS_TOL and ANG_TOL, "q", "pos_err_m", "ang_err_deg"} of the best start.
    """
    a = arm()
    target_p, target_r = t_base_tcp[:3, 3], t_base_tcp[:3, :3]
    if seeds is None:
        pan = pan_axis_xy()
        az = np.arctan2(target_p[1] - pan[1], target_p[0] - pan[0])
        rng = np.random.default_rng(int(abs(hash(np.round(t_base_tcp, 6).tobytes())) % (2 ** 32)))
        seeds = [np.array([-az, 0.0, 0.0, 0.0, 0.0]), np.array([-az, -0.6, 0.9, 1.2, 0.0]),
                 np.array([-az, 0.4, 0.2, 1.3, 1.5]), np.zeros(5)]
        flip = -az + np.pi if -az < 0 else -az - np.pi              # the wrist point behind the pan axis
        seeds += [np.r_[-az, rng.uniform(a["lo"][1:], a["hi"][1:])] for _ in range(4)]
        seeds += [np.r_[flip, rng.uniform(a["lo"][1:], a["hi"][1:])] for _ in range(3)]
        seeds += [rng.uniform(a["lo"], a["hi"]) for _ in range(3)]
    w = np.diag([1.0, 1.0, 1.0, w_rot, w_rot, w_rot])
    best = None
    for seed in seeds:
        q = np.clip(np.asarray(seed, dtype=np.float64), a["lo"], a["hi"])
        for _ in range(iters):
            t = fk(q)
            e = np.r_[target_p - t[:3, 3], rotation_error(target_r, t[:3, :3])]
            if np.linalg.norm(e[:3]) < 2e-4 and np.linalg.norm(e[3:]) < np.radians(0.2):
                break
            q = np.clip(q + dls_step(w @ jacobian(q), w @ e, damping), a["lo"], a["hi"])
        t = fk(q)
        pe, ae = float(np.linalg.norm(target_p - t[:3, 3])), angle_deg(target_r, t[:3, :3])
        cand = {"ok": pe < POS_TOL and ae < ANG_TOL, "q": q, "pos_err_m": pe, "ang_err_deg": ae}
        if best is None or (pe / POS_TOL + ae / ANG_TOL) < (best["pos_err_m"] / POS_TOL + best["ang_err_deg"] / ANG_TOL):
            best = cand
        if best["ok"]:
            break
    return best


def random_reachable_frames(n: int, seed: int = 0) -> list[tuple[np.ndarray, np.ndarray]]:
    """(q, T_base_tcp) for random joint vectors inside the limits: frames that the arm reaches by construction."""
    a = arm()
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        q = rng.uniform(a["lo"], a["hi"])
        out.append((q, fk(q)))
    return out


# ----------------------------------------------------------------------------------------------- the Isaac Lab oracle
# Runs in the Isaac Lab interpreter (course.ORACLES["isaaclab"]: Isaac Lab 3.0.0 without Kit) and prints one JSON line.

_ISAAC_LAB_DLS = r"""
import json
import torch
from isaaclab.controllers import DifferentialIKController, DifferentialIKControllerCfg
d = json.loads(%r)
f = lambda v: torch.tensor([v], dtype=torch.float64)
out = {}
for mode in ("position", "pose"):
    cfg = DifferentialIKControllerCfg(command_type=mode, use_relative_mode=False, ik_method="dls",
                                      ik_params={"lambda_val": d["damping"]})
    ctrl = DifferentialIKController(cfg, num_envs=1, device="cpu")
    ee_pos, ee_quat = f(d["p"]), f(d["quat_xyzw"])
    if mode == "position":
        ctrl.set_command(f(d["p_des"]), ee_quat=ee_quat)
    else:
        ctrl.set_command(f(d["p_des"] + d["quat_des_xyzw"]))
    out[mode] = ctrl.compute(ee_pos, ee_quat, f(d["jacobian"]), f(d["q"]))[0].tolist()
print(json.dumps(out))
"""


def isaac_lab_dls(q, t_cur: np.ndarray, t_des: np.ndarray, jac: np.ndarray, damping: float) -> dict:
    """The new joint vectors of Isaac Lab's DifferentialIKController (method "dls", position and pose commands)."""
    def xyzw(r):
        w, x, y, z = matrix_to_quat_wxyz(r)
        return [x, y, z, w]
    data = {"q": [float(v) for v in q], "p": t_cur[:3, 3].tolist(), "quat_xyzw": [float(v) for v in xyzw(t_cur[:3, :3])],
            "p_des": t_des[:3, 3].tolist(), "quat_des_xyzw": [float(v) for v in xyzw(t_des[:3, :3])],
            "jacobian": np.asarray(jac).tolist(), "damping": damping}
    out = course.run_json("isaaclab", _ISAAC_LAB_DLS % json.dumps(data), timeout=900)
    return {k: np.asarray(v) for k, v in out.items()}


# ----------------------------------------------------------------------------------------------- the hold trial


def _qmul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def _gripper_spec():
    """The SO-101 with its five arm joints removed (the arm keeps its zero pose), pitched so that the gripper
    points down, on a vertical slide joint "lift". Only the jaw and the lift move."""
    import mujoco
    spec = mujoco.MjSpec.from_file(str(MENAGERIE / "so101.xml"))
    for name in ARM:
        spec.delete(spec.joint(name))
    for act in list(spec.actuators):
        if act.name != "gripper":
            spec.delete(act)
    base = spec.body("base")
    base.quat = [np.cos(np.pi / 4), 0.0, np.sin(np.pi / 4), 0.0]          # +90 degrees about y: approach -z
    base.add_joint(name="lift", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[-1.0, 0.0, 0.0], damping=0.0,
                   frictionloss=0.0, armature=0.0)                           # base -x is world +z
    spec.add_actuator(name="lift", target="lift", trntype=mujoco.mjtTrn.mjTRN_JOINT,
                      gaintype=mujoco.mjtGain.mjGAIN_FIXED, gainprm=[2e4] + [0.0] * 9,
                      biastype=mujoco.mjtBias.mjBIAS_AFFINE, biasprm=[0.0, -2e4, -400.0] + [0.0] * 7)
    return spec


def _placement() -> tuple[np.ndarray, np.ndarray]:
    """The base offset that puts the fixed jaw tips 12 mm above the table, and the box centre next to the jaw."""
    import mujoco
    spec = _gripper_spec()
    m = spec.compile()
    d = mujoco.MjData(m)
    d.qpos[m.joint("gripper").qposadr[0]] = 1.0
    mujoco.mj_kinematics(m, d)
    fixed = np.mean([d.geom_xpos[m.geom(f"fixed_jaw_sph_tip{k}").id] for k in (1, 2, 3)], axis=0)
    moving = np.mean([d.geom_xpos[m.geom(f"moving_jaw_sph_tip{k}").id] for k in (1, 2, 3)], axis=0)
    u = moving - fixed
    u[2] = 0.0
    u /= np.linalg.norm(u)
    shift = np.array([-fixed[0], -fixed[1], 0.012 - fixed[2]])
    box_centre = np.array([0.0, 0.0, BOX[2] / 2]) + u * (BOX[0] / 2 + 0.0015)
    return shift, box_centre


def build_hold(mass: float, mu: float):
    """The gripper above a table with the box between its open jaws. The box geom sets the friction (priority)."""
    import mujoco
    shift, centre = _placement()
    spec = _gripper_spec()
    spec.body("base").pos = list(shift)
    spec.option.timestep = 0.002
    spec.worldbody.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.1, 0.1, 0.01], pos=[0, 0, -0.01])
    body = spec.worldbody.add_body(name="box", pos=list(centre))
    body.add_freejoint(name="box_free")
    body.add_geom(name="box", type=mujoco.mjtGeom.mjGEOM_BOX, size=[BOX[0] / 2, BOX[1] / 2, BOX[2] / 2], mass=mass,
                  priority=2, friction=[mu, 5e-3, 5e-4], condim=4)
    return spec.compile()


def jaw_normal_forces(model, data) -> tuple[float, float]:
    """Sum of the normal forces [N] between the box and the fixed jaw (body gripper) and the moving jaw."""
    import mujoco
    box = model.geom("box").id
    fixed, moving = model.body("gripper").id, model.body("moving_jaw_so101_v1").id
    out = {fixed: 0.0, moving: 0.0}
    wrench = np.zeros(6)
    for i in range(data.ncon):
        c = data.contact[i]
        other = c.geom2 if c.geom1 == box else c.geom1 if c.geom2 == box else -1
        if other >= 0 and model.geom_bodyid[other] in out:
            mujoco.mj_contactForce(model, data, i, wrench)
            out[model.geom_bodyid[other]] += wrench[0]
    return out[fixed], out[moving]


def hold_trial(mass: float, mu: float, squeeze_nm: float = 0.2, gravity: bool = True, lift: float = 0.05,
               hold_s: float = 1.0, frames: int = 0) -> dict:
    """Close the jaw with a torque limit of squeeze_nm [N m] (a servo with a torque limit), lift `lift`, hold.

    Returns the box lift [m], the slip of the box in the gripper frame during the hold [m], the jaw normal forces
    before the lift and at the end [N], and (frames > 0) a few side-view snapshots for the GIF.
    """
    import mujoco
    m = build_hold(mass, mu)
    if not gravity:
        m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    jaw, up = m.actuator("gripper").id, m.actuator("lift").id
    jaw_q = m.joint("gripper").qposadr[0]
    box, fixed = m.body("box").id, m.body("gripper").id
    d.qpos[jaw_q] = 1.0
    d.ctrl[jaw], d.ctrl[up] = 1.0, 0.0
    mujoco.mj_forward(m, d)
    shots: list[dict] = []

    def run(seconds: float, record: bool = False):
        n = int(round(seconds / m.opt.timestep))
        for k in range(n):
            mujoco.mj_step(m, d)
            if record and frames and k % max(1, n // frames) == 0:
                shots.append(snapshot(m, d))

    run(0.3, True)
    steps = int(round(0.8 / m.opt.timestep))           # close at full servo torque until both jaws touch
    for k in range(steps):
        d.ctrl[jaw] = 1.0 + (-0.17 - 1.0) * (k + 1) / steps
        mujoco.mj_step(m, d)
        if frames and k % max(1, steps // frames) == 0:
            shots.append(snapshot(m, d))
        if min(jaw_normal_forces(m, d)) > 0.05:
            break
    m.actuator_forcerange[jaw] = [-squeeze_nm, squeeze_nm]   # then squeeze with the torque limit
    d.ctrl[jaw] = -0.17
    run(0.4, True)
    rot = d.xmat[fixed].reshape(3, 3)
    rel0 = rot.T @ (d.xpos[box] - d.xpos[fixed])
    z0 = float(d.xpos[box][2])
    n_before = jaw_normal_forces(m, d)
    steps = int(round(0.5 / m.opt.timestep))
    for k in range(steps):
        d.ctrl[up] = lift * (k + 1) / steps
        mujoco.mj_step(m, d)
        if frames and k % max(1, steps // frames) == 0:
            shots.append(snapshot(m, d))
    rot = d.xmat[fixed].reshape(3, 3)
    rel1 = rot.T @ (d.xpos[box] - d.xpos[fixed])
    run(hold_s, True)
    rot = d.xmat[fixed].reshape(3, 3)
    rel2 = rot.T @ (d.xpos[box] - d.xpos[fixed])
    return {"mass_kg": mass, "mu": mu, "squeeze_nm": squeeze_nm, "gravity": gravity,
            "lift_m": float(d.xpos[box][2] - z0), "slip_m": float(np.linalg.norm(rel2 - rel1)),
            "slip_lift_m": float(np.linalg.norm(rel1 - rel0)), "normal_before_N": [float(v) for v in n_before],
            "normal_end_N": [float(v) for v in jaw_normal_forces(m, d)], "jaw_rad": float(d.qpos[jaw_q]),
            "snapshots": shots}


def snapshot(m, d) -> dict:
    """Positions of the box corners and the jaw collision geoms in the x-z plane (for a side view)."""
    box = m.body("box").id
    corners = []
    hx, hz = BOX[0] / 2, BOX[2] / 2
    rot = d.xmat[box].reshape(3, 3)
    for sx, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1)):
        corners.append((d.xpos[box] + rot @ np.array([sx * hx, 0.0, sz * hz]))[[0, 2]])
    fixed, moving = m.body("gripper").id, m.body("moving_jaw_so101_v1").id
    jaws = {}
    for name, body in (("fixed", fixed), ("moving", moving)):
        jaws[name] = [d.geom_xpos[g][[0, 2]].tolist() for g in range(m.ngeom)
                      if m.geom_bodyid[g] == body and m.geom_group[g] == 3]
    return {"box": np.array(corners).tolist(), "jaws": jaws, "t": float(d.time)}


# ----------------------------------------------------------------------------------------------- drag (extension)

_DRAG_XML = """<mujoco><option timestep="{dt}" gravity="0 0 0"/>
<worldbody>
  <geom name="wall" type="box" size="0.01 0.2 0.2" pos="0.13 0 0"/>
  <body name="box" pos="0 0 0"><freejoint/><geom name="box" type="box" size="0.02 0.02 0.02" mass="0.1"/></body>
</worldbody></mujoco>"""
WALL_STOP = 0.10        # m: the box centre touches the wall face (0.12) with its half size 0.02


def drag_run(force_fn: Callable | None, target: float, k: float = 20.0, c: float | None = None,
             seconds: float = 1.0, dt: float = 0.001, teleport: bool = False) -> dict:
    """A free 0.1 kg box without gravity and a wall at x = 0.12 m. Either move it by a force each step,
    force_fn(x, v, target, k, c) applied to the body, or teleport it to `target` once by writing its position.

    Returns time t, positions x, the deepest penetration [m] (negative contact distance) and the final speed.
    """
    import mujoco
    m = mujoco.MjModel.from_xml_string(_DRAG_XML.format(dt=dt))
    d = mujoco.MjData(m)
    body = m.body("box").id
    mass = float(m.body_mass[body])
    if c is None:
        c = 2.0 * np.sqrt(k * mass)
    xs, deepest = [], 0.0
    for i in range(int(round(seconds / dt))):
        if teleport and i == 0:
            d.qpos[0] = target
        elif not teleport:
            d.xfrc_applied[body, 0] = force_fn(d.qpos[0], d.qvel[0], target, k, c)
        mujoco.mj_step(m, d)
        xs.append(float(d.qpos[0]))
        for j in range(d.ncon):
            deepest = min(deepest, float(d.contact[j].dist))
    t = dt * np.arange(1, len(xs) + 1)
    return {"t": t, "x": np.array(xs), "mass": mass, "k": k, "c": c, "penetration_m": -deepest,
            "final_speed_m_s": float(abs(d.qvel[0]))}


def plot_drag(runs: dict[str, dict], closed: np.ndarray, path: pathlib.Path) -> pathlib.Path:
    fig, axes = plots.figure(9.6, 3.4, ncols=2)
    axes[0].plot(runs["free"]["t"], 1e3 * runs["free"]["x"], color=plots.COLORS["state"], lw=2, label="MuJoCo, force")
    axes[0].plot(runs["free"]["t"], 1e3 * closed, color="black", ls=":", label="closed form")
    axes[0].set_xlabel("time [s]")
    axes[0].set_ylabel("box position [mm]")
    axes[0].legend(fontsize=8)
    axes[1].plot(runs["wall_drag"]["t"], 1e3 * runs["wall_drag"]["x"], color=plots.COLORS["state"], lw=2,
                 label="drag by force")
    axes[1].plot(runs["wall_teleport"]["t"], 1e3 * runs["wall_teleport"]["x"], color=plots.COLORS["uncertainty"],
                 lw=2, label="teleport into the wall")
    axes[1].axhline(1e3 * WALL_STOP, color="#555555", ls="--", lw=1, label="box touches the wall")
    axes[1].set_xlabel("time [s]")
    axes[1].set_ylabel("box position [mm]")
    axes[1].legend(fontsize=8)
    return plots.save(fig, path)


# ----------------------------------------------------------------------------------------------- plots


def plot_grasps(grasps: list[dict], t_world_obj_list: list[np.ndarray], path: pathlib.Path) -> pathlib.Path:
    """The grasp set drawn in the box frame (left) and on three box poses in the world (right), seen from above."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10.0, 4.2))
    ax1 = fig.add_subplot(1, 2, 1, projection="3d")
    hx, hy, hz = (s / 2 for s in BOX)
    for sx in (-1, 1):
        for sy in (-1, 1):
            ax1.plot([sx * hx] * 2, [sy * hy] * 2, [-hz, hz], color="#888888", lw=0.8)
        for sz in (-1, 1):
            ax1.plot([sx * hx] * 2, [-hy, hy], [sz * hz] * 2, color="#888888", lw=0.8)
    for sy in (-1, 1):
        for sz in (-1, 1):
            ax1.plot([-hx, hx], [sy * hy] * 2, [sz * hz] * 2, color="#888888", lw=0.8)
    colors = [plots.COLORS["state"], plots.COLORS["data"], plots.COLORS["data"], plots.COLORS["weight"],
              plots.COLORS["weight"]]
    label_at = {"top_centre": (0.0, 0.0, 0.085), "top_plus_y": (0.0, 0.05, 0.065), "top_minus_y": (0.0, -0.09, 0.065),
                "end_plus_y": (0.0, 0.075, 0.0), "end_minus_y": (0.0, -0.11, -0.01)}
    for g, c in zip(grasps, colors):
        t = grasp_matrix(g)
        p, z, x = t[:3, 3], t[:3, 2], t[:3, 0]
        ax1.quiver(*(p - 0.05 * z), *(0.05 * z), color=c, lw=2, arrow_length_ratio=0.25)
        ax1.quiver(*p, *(0.015 * x), color=plots.COLORS["uncertainty"], lw=1.5, arrow_length_ratio=0.3)
        ax1.text(*label_at.get(g["name"], tuple(p - 0.055 * z)), g["name"], fontsize=7, color=c)
    ax1.set_xlabel("x [m]")
    ax1.set_ylabel("y [m]")
    ax1.set_zlabel("z [m]")
    ax1.set_title("grasp set in the box frame\n(arrow: approach; orange: closing)", fontsize=9)
    ax1.set_box_aspect((1, 1, 1))
    lim = 0.09
    ax1.set_xlim(-lim, lim)
    ax1.set_ylim(-lim, lim)
    ax1.set_zlim(-lim, lim)
    ax2 = fig.add_subplot(1, 2, 2)
    t_wb = base_pose()
    ax2.plot(*t_wb[:2, 3], "ks", ms=8, label="robot base")
    ax2.annotate("", xy=(t_wb[0, 3] + 0.08 * t_wb[0, 0], t_wb[1, 3] + 0.08 * t_wb[1, 0]), xytext=tuple(t_wb[:2, 3]),
                 arrowprops={"arrowstyle": "->", "color": "black"})
    for t_wo in t_world_obj_list:
        corners = np.array([[sx * hx, sy * hy, 0, 1] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))])
        w = (t_wo @ corners.T).T
        ax2.plot(w[:, 0], w[:, 1], color="#888888")
        for g, c in zip(grasps, colors):
            t = t_wo @ grasp_matrix(g)
            ax2.plot(*t[:2, 3], "o", color=c, ms=4)
            ax2.annotate("", xy=tuple(t[:2, 3] + 0.03 * t[:2, 2]), xytext=tuple(t[:2, 3]),
                         arrowprops={"arrowstyle": "->", "color": c, "lw": 1})
    ax2.set_aspect("equal")
    ax2.set_xlabel("world x [m]")
    ax2.set_ylabel("world y [m]")
    ax2.set_title("the same grasps on three box poses (top view)", fontsize=9)
    ax2.legend(fontsize=8, loc="lower left")
    return plots.save(fig, path)


def plot_share(shares: dict[str, float], poses_xy: np.ndarray, verdict: list[int | None], path: pathlib.Path
               ) -> pathlib.Path:
    fig, axes = plots.figure(10.0, 3.8, ncols=2)
    names = list(shares)
    axes[0].bar(names, [shares[k] for k in names], color=plots.COLORS["state"])
    for i, k in enumerate(names):
        axes[0].text(i, shares[k] + 0.01, f"{shares[k]:.3f}", ha="center", fontsize=9)
    axes[0].set_ylim(0, 1)
    axes[0].set_ylabel("share of box poses that the arm can pick")
    cmap = {None: "#bbbbbb", 0: plots.COLORS["state"], 1: plots.COLORS["data"], 2: plots.COLORS["data"],
            3: plots.COLORS["weight"], 4: plots.COLORS["weight"]}
    for (x, y), v in zip(poses_xy, verdict):
        axes[1].plot(x, y, "o", color=cmap.get(v, "#444444"), ms=4)
    t_wb = base_pose()
    axes[1].plot(*t_wb[:2, 3], "ks", ms=8)
    axes[1].set_aspect("equal")
    axes[1].set_xlabel("world x [m]")
    axes[1].set_ylabel("world y [m]")
    axes[1].set_title("first pickable grasp of the set of 5\nblue top centre, green top shifted, pink end, grey none",
                      fontsize=8)
    return plots.save(fig, path)


def plot_hold(rows: list[dict], limits: dict[str, float], path: pathlib.Path) -> pathlib.Path:
    fig, ax = plots.figure(7.0, 3.6)
    styles = {(True,): (plots.COLORS["uncertainty"], "o-"), (False,): (plots.COLORS["state"], "s--")}
    for key, (c, fmt) in styles.items():
        sel = [r for r in rows if r["gravity"] == key[0]]
        if sel:
            ax.plot([r["mass_kg"] for r in sel], [1e3 * r["slip_m"] + 1e3 * r["slip_lift_m"] for r in sel], fmt,
                    color=c, label="gravity on" if key[0] else "gravity off")
    ax.axvline(limits["closed_form_kg"], color="black", ls=":", label="mu * sum N / g")
    ax.axvline(limits["heaviest_kg"], color=plots.COLORS["data"], ls="-.", label="heaviest held (bisection)")
    ax.set_yscale("log")
    ax.set_xlabel("box mass [kg]")
    ax.set_ylabel("box motion in the gripper frame,\nlift and hold [mm]")
    ax.legend(fontsize=8)
    return plots.save(fig, path)


def hold_gif(snapshots: list[dict], path: pathlib.Path, title: str) -> pathlib.Path:
    frames = []
    for s in snapshots:
        fig, ax = plots.figure(3.6, 3.6)
        box = np.array(s["box"])
        ax.fill(box[:, 0], box[:, 1], color=plots.COLORS["data"], alpha=0.6)
        for name, pts in s["jaws"].items():
            if pts:
                p = np.array(pts)
                ax.plot(p[:, 0], p[:, 1], "o", ms=3,
                        color=plots.COLORS["state"] if name == "fixed" else plots.COLORS["uncertainty"])
        ax.axhline(0.0, color="#555555")
        ax.set_xlim(-0.06, 0.08)
        ax.set_ylim(-0.01, 0.13)
        ax.set_aspect("equal")
        ax.set_title(f"{title}  t = {s['t']:.2f} s", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
        frames.append(plots.frame_of(fig))
    return plots.gif(frames, path, fps=12)
