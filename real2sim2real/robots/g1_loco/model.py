"""The MuJoCo model of the G1 walking task, built from the menagerie file unitree_g1/g1_with_hands.xml.

The training task (MJX) and the CPU player load the same model from this function, so the
physics in training and in the sim2sim test differ only by the engine back end.

Changes to the menagerie model (BSD-3-Clause, third_party/mujoco_menagerie), all made in code:
- Solver and integrator of the Playground G1 task: Euler, dt 2 ms, 3 solver and 5 line-search
  iterations, no implicit Euler damping.
- Joint damping, friction loss, armature and position gains of the 29 body joints from the Playground
  G1 model (rss2025/.../g1/xmls/g1_mjx_feetonly.xml, Apache-2.0). The wrists get kp 20 and damping 1
  (Playground: kp 2, damping 0.2), so a hand can hold a load. The 14 finger joints keep the menagerie values.
- Contacts only through explicit pairs: one box per foot against the floor (condim 3, friction 0.6)
  and foot against foot. The menagerie foot spheres are replaced by the Playground foot box.
- The Playground sensor set (IMU sites of pelvis and torso, foot sites), contact sensors, palm sites,
  a floor, and the key "knees_bent".
- Optional: a point payload of a given mass at one palm (sim2sim test with a real mass).
"""
from __future__ import annotations

import os
from pathlib import Path

import mujoco
import numpy as np

from . import layout as L

REPO = Path(__file__).resolve().parents[3]


def menagerie_dir() -> Path:
    return Path(os.environ.get("R2S_MENAGERIE", REPO / "third_party" / "mujoco_menagerie"))


# Playground classes: (kp, damping, armature, frictionloss). Force limits stay as in the menagerie file.
_HIP_A, _KNEE_A, _ANKLE_A = 0.01017752004, 0.025101925, 0.00721945
_ARM_A, _WRIST_A = 0.003609725, 0.00425
_GAINS = {
    "hip_pitch": (75.0, 2.0, _HIP_A, 0.1), "hip_roll": (75.0, 2.0, _KNEE_A, 0.1),
    "hip_yaw": (75.0, 2.0, _HIP_A, 0.1), "knee": (75.0, 2.0, _KNEE_A, 0.1),
    "ankle_pitch": (20.0, 1.0, _ANKLE_A, 0.1), "ankle_roll": (2.0, 0.2, _ANKLE_A, 0.1),
    "waist_yaw": (75.0, 2.0, _HIP_A, 0.1), "waist_roll": (75.0, 2.0, _ANKLE_A, 0.1),
    "waist_pitch": (75.0, 2.0, _ANKLE_A, 0.1),
    "shoulder_pitch": (75.0, 2.0, _ARM_A, 0.1), "shoulder_roll": (75.0, 2.0, _ARM_A, 0.1),
    "shoulder_yaw": (75.0, 2.0, _ARM_A, 0.1), "elbow": (75.0, 2.0, _ARM_A, 0.1),
    "wrist_roll": (20.0, 1.0, _ARM_A, 0.1), "wrist_pitch": (20.0, 1.0, _WRIST_A, 0.1),
    "wrist_yaw": (20.0, 1.0, _WRIST_A, 0.1),
}
PALM_POS = (0.09, 0.0, 0.0)            # grasp point in the wrist_yaw_link frame, between palm and fingers
FOOT_BOX = dict(size=[0.09, 0.03, 0.008], pos=[0.04, 0.0, -0.029])

_SITE_SENSORS = [  # (type, name, site), as in the Playground G1 model
    ("FRAMEZAXIS", "upvector_torso", "imu_in_torso"), ("VELOCIMETER", "local_linvel_torso", "imu_in_torso"),
    ("VELOCIMETER", "local_linvel_pelvis", "imu_in_pelvis"), ("ACCELEROMETER", "accelerometer_torso", "imu_in_torso"),
    ("ACCELEROMETER", "accelerometer_pelvis", "imu_in_pelvis"), ("GYRO", "gyro_torso", "imu_in_torso"),
    ("GYRO", "gyro_pelvis", "imu_in_pelvis"), ("FRAMEZAXIS", "upvector_pelvis", "imu_in_pelvis"),
    ("FRAMELINVEL", "global_linvel_torso", "imu_in_torso"), ("FRAMELINVEL", "global_linvel_pelvis", "imu_in_pelvis"),
    ("FRAMEANGVEL", "global_angvel_torso", "imu_in_torso"), ("FRAMEANGVEL", "global_angvel_pelvis", "imu_in_pelvis"),
    ("FRAMELINVEL", "left_foot_global_linvel", "left_foot"), ("FRAMELINVEL", "right_foot_global_linvel", "right_foot"),
    ("FORCE", "left_foot_force", "left_foot"), ("FORCE", "right_foot_force", "right_foot"),
]
_CONTACT_SENSORS = [("left_foot_floor_found", "left_foot", "floor"),
                    ("right_foot_floor_found", "right_foot", "floor"),
                    ("right_foot_left_foot_found", "right_foot", "left_foot")]


def _joint_class(name: str) -> str:
    base = name.removesuffix("_joint")
    for s in L.SIDES:
        base = base.removeprefix(s + "_")
    return base


def build_spec(payload: tuple[str, float] | None = None) -> mujoco.MjSpec:
    """The model as an MjSpec. payload = (side, kg) adds a point mass at that palm."""
    spec = mujoco.MjSpec.from_file(str(menagerie_dir() / "unitree_g1" / "g1_with_hands.xml"))
    opt = spec.option
    opt.timestep = L.SIM_DT
    opt.integrator = mujoco.mjtIntegrator.mjINT_EULER
    opt.iterations, opt.ls_iterations = 3, 5
    opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP
    for k in list(spec.keys):
        spec.delete(k)
    for s in list(spec.sensors):
        spec.delete(s)

    # Contacts only by explicit pairs: switch off every geom, replace the foot spheres by one box.
    for g in list(spec.geoms):
        if g.parent.name.endswith("ankle_roll_link") and g.type == mujoco.mjtGeom.mjGEOM_SPHERE:
            spec.delete(g)
            continue
        g.contype, g.conaffinity = 0, 0
    for side in L.SIDES:
        foot = spec.body(f"{side}_ankle_roll_link")
        foot.add_geom(name=f"{side}_foot", type=mujoco.mjtGeom.mjGEOM_BOX, contype=0, conaffinity=0,
                      group=3, rgba=[0.2, 0.6, 0.2, 0.3], **FOOT_BOX)
        spec.body(f"{side}_wrist_yaw_link").add_site(name=f"{side}_palm", pos=list(PALM_POS), size=[0.01, 0, 0])
    spec.worldbody.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05],
                            contype=0, conaffinity=0, rgba=[0.55, 0.6, 0.65, 1])
    spec.worldbody.add_light(pos=[0, 0, 4], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    fr = [0.6, 0.6, 0.005, 0.0001, 0.0001]
    for side in L.SIDES:
        spec.add_pair(name=f"{side}_foot_floor", geomname1=f"{side}_foot", geomname2="floor", condim=3, friction=fr)
    spec.add_pair(name="left_foot_right_foot", geomname1="left_foot", geomname2="right_foot", condim=1)

    # Joints and position actuators of the 29 body joints.
    for name in L.BODY_JOINTS:
        kp, damping, armature, friction = _GAINS[_joint_class(name)]
        j = spec.joint(name)
        j.damping = [damping, 0.0, 0.0]  # linear damping; no polynomial terms
        j.armature, j.frictionloss = armature, friction
        a = spec.actuator(name)
        a.gainprm[0] = kp
        a.biasprm[0], a.biasprm[1], a.biasprm[2] = 0.0, -kp, 0.0
        a.inheritrange = 0.0
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE
        a.ctrlrange = list(j.range)

    # Sensors.
    for kind, name, site in _SITE_SENSORS:
        spec.add_sensor(name=name, type=getattr(mujoco.mjtSensor, f"mjSENS_{kind}"),
                        objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site)
    for name, g1, g2 in _CONTACT_SENSORS:  # data="found", reduce="mindist", num=1
        spec.add_sensor(name=name, type=mujoco.mjtSensor.mjSENS_CONTACT, objtype=mujoco.mjtObj.mjOBJ_GEOM,
                        objname=g1, reftype=mujoco.mjtObj.mjOBJ_GEOM, refname=g2, intprm=[1, 1, 1])

    if payload is not None and payload[1] > 0:
        side, kg = payload
        r = 0.035
        b = spec.body(f"{side}_wrist_yaw_link").add_body(name=f"{side}_payload", pos=list(PALM_POS))
        b.explicitinertial = True
        b.mass = float(kg)
        b.inertia = [0.4 * kg * r * r] * 3
        b.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[r, 0, 0], contype=0, conaffinity=0,
                   density=0, group=2, rgba=[0.8, 0.5, 0.1, 1])
    return spec


def default_qpos_ctrl(model: mujoco.MjModel) -> tuple[np.ndarray, np.ndarray]:
    """qpos and ctrl of the key "knees_bent" for a compiled model (actuators mapped by their joint)."""
    qpos = model.qpos0.copy()
    qpos[:7] = [0, 0, L.BASE_HEIGHT, 1, 0, 0, 0]
    for name, v in L.DEFAULT_POSE.items():
        qpos[model.joint(name).qposadr[0]] = v
    ctrl = np.zeros(model.nu)
    for i in range(model.nu):
        ctrl[i] = L.DEFAULT_POSE[model.joint(model.actuator_trnid[i, 0]).name]
    return qpos, ctrl


def build_model(payload: tuple[str, float] | None = None) -> mujoco.MjModel:
    spec = build_spec(payload)
    model = spec.compile()
    qpos, ctrl = default_qpos_ctrl(model)
    spec.add_key(name="knees_bent", qpos=qpos.tolist(), ctrl=ctrl.tolist())
    return spec.compile()


class Index:
    """Addresses of the joint groups in qpos, qvel and ctrl of a compiled model."""

    def __init__(self, model: mujoco.MjModel):
        act_of_joint = {model.joint(model.actuator_trnid[i, 0]).name: i for i in range(model.nu)}

        def grp(names):
            return (np.array([model.joint(n).qposadr[0] for n in names]),
                    np.array([model.joint(n).dofadr[0] for n in names]),
                    np.array([act_of_joint[n] for n in names]))

        self.q_pol, self.v_pol, self.a_pol = grp(L.POLICY_JOINTS)
        self.q_arm, self.v_arm, self.a_arm = grp(L.ARM_JOINTS)
        self.q_hand, self.v_hand, self.a_hand = grp(L.HAND_JOINTS)
        self.default_pol = np.array([L.DEFAULT_POSE[n] for n in L.POLICY_JOINTS])
        self.default_arm = np.array([L.DEFAULT_POSE[n] for n in L.ARM_JOINTS])
        self.default_hand = np.array([L.DEFAULT_POSE[n] for n in L.HAND_JOINTS])
        rng = model.jnt_range
        self.arm_range = np.array([rng[model.joint(n).id] for n in L.ARM_JOINTS])
        self.hand_range = np.array([rng[model.joint(n).id] for n in L.HAND_JOINTS])
        self.pol_range = np.array([rng[model.joint(n).id] for n in L.POLICY_JOINTS])
        self.pelvis_imu = model.site("imu_in_pelvis").id
        self.palm_sites = np.array([model.site(f"{s}_palm").id for s in L.SIDES])
        self.hand_bodies = np.array([model.body(f"{s}_wrist_yaw_link").id for s in L.SIDES])
        self.feet_sites = np.array([model.site(f"{s}_foot").id for s in L.SIDES])
        self.torso = model.body("torso_link").id
        self.pelvis = model.body("pelvis").id
