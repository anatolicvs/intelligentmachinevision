"""The Asimov 1 humanoid as files: the upstream MJCF and URDF, and the actuator sheet of the manual.

The upstream repository `menloresearch/asimov-1` holds the model files under `sim-model/`.
Its hardware license is CERN-OHL-S-2.0 and its software license is GPL-2.0. Both are reciprocal.
So this lesson copies no upstream file. Every function reads the files at run time from the
submodule `third_party/asimov-1`.

The actuator sheet `FAMILIES` and `MANUAL_RANGES` hold numbers of the Asimov 1 manual, page
"System Tour, Mechanical" (read 2026-12-08). They are specifications, not code.
The manual marks that part of the page as "outdated, update in progress". The lesson compares
them with the model files and reports each difference.
"""

import xml.etree.ElementTree as ET
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
UPSTREAM = REPO / "third_party" / "asimov-1"
UPSTREAM_COMMIT = "ed233c1"
MANUAL_MECHANICAL = "https://docs.asimov.inc/asimov/1/overview/system-tour/mechanical"
MANUAL_SYSID = "https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-deep-dive-system-identification"
MANUAL_TRAINING = "https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-simulation-training-environment"

SIDES = ("left", "right")
LEG = ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
ARM = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_yaw")
LEG_JOINTS = tuple(f"{s}_{j}_joint" for s in SIDES for j in LEG)
ARM_JOINTS = tuple(f"{s}_{j}_joint" for s in SIDES for j in ARM)
TORSO_JOINTS = ("waist_yaw_joint", "neck_yaw_joint", "neck_pitch_joint")
FOOT_BODY = {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}
PELVIS = "pelvis_link"
G = 9.81

# Actuator families of the manual, table "Actuation and Mechanical Power" and
# "Full Actuator Specifications". rated and peak in N m, velocity in rad/s, kt in N m/A,
# armature in kg m^2, static and dynamic friction in N m.
FAMILIES = {
    "EC-A6416-P2-25": dict(rated=40.0, peak=120.0, velocity=12.57, kt=2.75, armature=0.095625, fs=0.70, fd=0.050),
    "EC-A5013-H17-100": dict(rated=30.0, peak=90.0, velocity=3.98, kt=7.15, armature=0.11, fs=0.20, fd=0.020),
    "EC-A3814-H14-107": dict(rated=20.0, peak=60.0, velocity=5.45, kt=5.70, armature=0.038, fs=0.70, fd=0.050),
    "EC-A4315-P2-36": dict(rated=25.0, peak=75.0, velocity=12.25, kt=2.53, armature=0.0339552, fs=0.70, fd=0.020),
    "EC-A4310-P2-36": dict(rated=12.0, peak=36.0, velocity=9.32, kt=1.81, armature=0.0282528, fs=0.40, fd=0.015),
}
JOINT_FAMILY = {
    "hip_pitch": "EC-A6416-P2-25", "waist_yaw": "EC-A6416-P2-25",
    "hip_roll": "EC-A5013-H17-100", "shoulder_pitch": "EC-A5013-H17-100",
    "hip_yaw": "EC-A3814-H14-107", "shoulder_yaw": "EC-A3814-H14-107",
    "knee": "EC-A4315-P2-36", "shoulder_roll": "EC-A4315-P2-36",
    "elbow": "EC-A4310-P2-36", "wrist_yaw": "EC-A4310-P2-36", "neck_yaw": "EC-A4310-P2-36",
    "neck_pitch": "EC-A4310-P2-36", "ankle_pitch": "EC-A4310-P2-36", "ankle_roll": "EC-A4310-P2-36",
}
# The parallel ankle: the manual lists two actuators A and B, each an EC-A4310-P2-36 with the
# doubled armature 0.0565056. Its rows give rated 40.0 and peak 145.4 N m (A), 17.0 and 57.6 (B).
ANKLE_ROWS = {"A": dict(rated=40.0, peak=145.4), "B": dict(rated=17.0, peak=57.6), "armature": 0.0565056}

# Joint ranges of the manual (rad), left side. The right side mirrors them (same numbers with
# the signs that the manual gives in its right column).
MANUAL_RANGES = {
    "left_hip_pitch_joint": (-2.09, 1.00), "right_hip_pitch_joint": (-1.00, 2.09),
    "left_hip_roll_joint": (-0.79, 0.79), "right_hip_roll_joint": (-0.79, 0.79),
    "left_hip_yaw_joint": (-0.79, 0.79), "right_hip_yaw_joint": (-0.79, 0.79),
    "left_knee_joint": (0.00, 1.50), "right_knee_joint": (-1.50, 0.00),
    "left_ankle_pitch_joint": (-0.35, 0.35), "right_ankle_pitch_joint": (-0.35, 0.35),
    "left_ankle_roll_joint": (-0.10, 0.10), "right_ankle_roll_joint": (-0.10, 0.10),
    "left_shoulder_pitch_joint": (-3.14, 0.87), "right_shoulder_pitch_joint": (-0.87, 3.14),
    "left_shoulder_roll_joint": (-1.57, 0.00), "right_shoulder_roll_joint": (0.00, 1.57),
    "left_shoulder_yaw_joint": (-1.57, 1.57), "right_shoulder_yaw_joint": (-1.57, 1.57),
    "left_elbow_joint": (0.00, 2.44), "right_elbow_joint": (-2.44, 0.00),
    "left_wrist_yaw_joint": (-3.14, 3.14), "right_wrist_yaw_joint": (-3.14, 3.14),
    "waist_yaw_joint": (-1.57, 1.57), "neck_yaw_joint": (-1.57, 1.57), "neck_pitch_joint": (-0.79, 0.79),
}
# Headline numbers of the upstream README (README.md, table "Specifications").
SPEC = dict(height=1.2, mass=35.0, dof=25)


def mjcf_path(dof=25):
    return UPSTREAM / "sim-model" / f"asimov_1_{dof}dof" / "xml" / f"asimov_1_{dof}dof.xml"


def urdf_path(dof=25):
    return UPSTREAM / "sim-model" / f"asimov_1_{dof}dof" / "urdf" / f"asimov_1_{dof}dof.urdf"


def upstream_available():
    """True when the submodule holds both model files of both variants."""
    return all(p(d).is_file() for p in (mjcf_path, urdf_path) for d in (25, 27))


def load(dof=25):
    """The upstream MJCF as a MuJoCo model, unchanged."""
    return mujoco.MjModel.from_xml_path(str(mjcf_path(dof)))


def joint_short(name):
    """'left_hip_pitch_joint' -> 'hip_pitch'."""
    base = name.removesuffix("_joint")
    for side in SIDES:
        base = base.removeprefix(side + "_")
    return base


def family(name):
    """The actuator family of a joint, or None for a joint without a motor of the table."""
    return JOINT_FAMILY.get(joint_short(name))


def joint_table(m):
    """One dictionary for each hinge joint of a model: range, armature, torque limit, axis."""
    rows = []
    for j in range(m.njnt):
        if m.jnt_type[j] != mujoco.mjtJoint.mjJNT_HINGE:
            continue
        dof = m.jnt_dofadr[j]
        rows.append(dict(
            name=m.joint(j).name,
            lower=float(m.jnt_range[j, 0]), upper=float(m.jnt_range[j, 1]),
            armature=float(m.dof_armature[dof]),
            effort=float(m.jnt_actfrcrange[j, 1]) if m.jnt_actfrclimited[j] else None,
            damping=float(m.dof_damping[dof]), stiffness=float(m.jnt_stiffness[j])))
    return rows


def urdf_joints(path):
    """Joint limits of a URDF: name -> dict(lower, upper, effort, velocity)."""
    out = {}
    for joint in ET.parse(path).getroot().iter("joint"):
        lim = joint.find("limit")
        if joint.get("type") in ("revolute", "continuous") and lim is not None:
            out[joint.get("name")] = {k: float(lim.get(k)) for k in ("lower", "upper", "effort", "velocity") if lim.get(k)}
    return out


def urdf_masses(path):
    """Link masses of a URDF: name -> kg."""
    out = {}
    for link in ET.parse(path).getroot().iter("link"):
        mass = link.find("inertial/mass")
        if mass is not None:
            out[link.get("name")] = float(mass.get("value"))
    return out


def model_height(m, d):
    """Lowest and highest point of all visual meshes, in m, for the pose in `d`."""
    low, high = np.inf, -np.inf
    for g in range(m.ngeom):
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mesh = m.geom_dataid[g]
        a, n = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
        z = (m.mesh_vert[a:a + n] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2]
        low, high = min(low, z.min()), max(high, z.max())
    return float(low), float(high)


def actuated_spec(dof=25, kp=65.0, kd=5.0, joints=None, fixed_base=False, gravity=True, only=None,
                  weld_foot=None, contacts=True):
    """The upstream MJCF plus one position actuator for each joint, as the training code adds them.

    The 25-DoF MJCF has no actuator (its comment: "training adds position actuators
    programmatically"). This function adds them with MjSpec. `kp` and `kd` are a number or a
    dictionary joint -> number. The force range of each actuator is the `actuatorfrcrange` of
    its joint. `fixed_base=True` removes the free joint: the pelvis then hangs in the air.
    `only=NAME` deletes every other hinge joint. Their bodies then move as one rigid part.
    `weld_foot='left'` glues that foot to the world with a stiff weld constraint.
    `contacts=False` switches off all contacts.
    """
    spec = mujoco.MjSpec.from_file(str(mjcf_path(dof)))
    if only is not None:
        for j in list(spec.joints):
            if j.type == mujoco.mjtJoint.mjJNT_HINGE and j.name != only:
                spec.delete(j)
        joints = [only]
    if fixed_base:
        pelvis = spec.body(PELVIS)
        for j in list(pelvis.joints):
            if j.type == mujoco.mjtJoint.mjJNT_FREE:
                spec.delete(j)
        pelvis.pos = [0.0, 0.0, 1.0]
    if not gravity:
        spec.option.gravity = [0.0, 0.0, 0.0]
    if not contacts:
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    if weld_foot is not None:
        eq = spec.add_equality()
        eq.type = mujoco.mjtEq.mjEQ_WELD
        eq.objtype = mujoco.mjtObj.mjOBJ_BODY
        eq.name1 = FOOT_BODY[weld_foot]
        eq.solref = [0.002, 1.0]
    names = joints or [j.name for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for name in names:
        joint = spec.joint(name)
        a = spec.add_actuator()
        a.name = name.removesuffix("_joint")
        a.target = name
        a.trntype = mujoco.mjtTrn.mjTRN_JOINT
        k = kp[name] if isinstance(kp, dict) else kp
        c = kd[name] if isinstance(kd, dict) else kd
        a.set_to_position(kp=float(k), kv=float(c))
        lo, hi = joint.actfrcrange
        if hi > lo:
            a.forcelimited = mujoco.mjtLimited.mjLIMITED_TRUE
            a.forcerange = [lo, hi]
    return spec


def actuated(dof=25, **kw):
    """Compiled model of `actuated_spec`."""
    return actuated_spec(dof, **kw).compile()


def ctrl_index(m):
    """Joint name -> actuator index, for a model of `actuated`."""
    return {m.joint(int(m.actuator_trnid[a, 0])).name: a for a in range(m.nu)}


def qpos_index(m, name):
    return int(m.jnt_qposadr[m.joint(name).id])


def dof_index(m, name):
    return int(m.jnt_dofadr[m.joint(name).id])


def home_ctrl(m):
    """Position targets of the model's own zero pose (qpos0). The elbows have ref = +-0.785 rad in
    the MJCF, so a target of 0 there would swing each forearm into the body."""
    return np.array([m.qpos0[m.jnt_qposadr[m.actuator_trnid[a, 0]]] for a in range(m.nu)])
