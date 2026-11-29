"""Shared code of the RP1 integration (ours): paths, model variants, deploy config, model loading.

This file holds no code and no number from a RoboParty repository. It reads their files at run time:
  - model files:   third_party/rp1_description (no license file: local evaluation only)
  - deploy config: roboparty_inference/robots/<robot>/configs/<name>.yaml (GPL-3.0)
  - policy files:  roboparty_inference/robots/<robot>/models/*.onnx (GPL-3.0 repository)

Needs: mujoco, numpy, pyyaml.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import re
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
RP1_ROOT = pathlib.Path(os.environ.get("RP1_ROOT", pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "rp1"))
DESCRIPTION_DIR = pathlib.Path(os.environ.get("RP1_DESCRIPTION_DIR", REPO / "third_party" / "rp1_description"))
INFERENCE_DIR = pathlib.Path(os.environ.get("RP1_INFERENCE_DIR", RP1_ROOT / "clones" / "roboparty_inference"))
HERE = pathlib.Path(__file__).resolve().parent
RESULTS_DIR = HERE / "results"
FIGURES_DIR = pathlib.Path(os.environ.get("RP1_FIGURES_DIR", HERE / "figures"))


def repo_relative(path: pathlib.Path) -> str:
    """Path below the repository root if the file is inside it, else the absolute path."""
    try:
        return str(pathlib.Path(path).resolve().relative_to(REPO))
    except ValueError:
        return str(path)

# License of each file set that this integration loads at run time. Source: the LICENSE file of
# each repository and `gh api repos/Roboparty/<name>` on 2026-11-28.
LICENSES = {
    "rp1_description": "none (no LICENSE file, GitHub API license: null). Local evaluation only.",
    "roboparty_inference": "GPL-3.0 (LICENSE file). Config and ONNX files are read at run time, not copied.",
    "robolab": "BSD-3-Clause (LICENSE file). Read for the analysis only.",
}


@dataclasses.dataclass(frozen=True)
class Variant:
    """One model variant of rp1_description."""

    key: str            # our short name
    mjcf: str           # path below DESCRIPTION_DIR
    urdf: str           # path below DESCRIPTION_DIR
    deploy_robot: str   # directory below roboparty_inference/robots/ with gains and the default pose
    note: str

    @property
    def mjcf_path(self) -> pathlib.Path:
        return DESCRIPTION_DIR / self.mjcf

    @property
    def urdf_path(self) -> pathlib.Path:
        return DESCRIPTION_DIR / self.urdf


VARIANTS = {
    v.key: v
    for v in (
        Variant("24dof", "mjcf/robot_24dof.xml", "urdf/rp1_24dof.urdf", "rp1_24dof",
                "one wrist joint for each arm; the model that robolab trains"),
        Variant("28dof", "mjcf/robot.xml", "urdf/rp1.urdf", "rp1",
                "three wrist joints for each arm"),
        Variant("hand_fixed", "mjcf/robot_hand_fixed.xml", "urdf/rp1_hand_fixed.urdf", "rp1",
                "28 body joints, RP Hand meshes with fixed fingers"),
        Variant("hand", "mjcf/robot_hand.xml", "urdf/rp1_hand.urdf", "rp1",
                "28 body joints and two RP Hands with 11 finger joints each"),
    )
}


def dump_json(path: pathlib.Path, payload, width: int = 640) -> None:
    """Write a results file: floats with 6 significant digits, short lists and flat objects on one line."""
    import json

    def tidy(value):
        if isinstance(value, float):
            return float(f"{value:.6g}")
        if isinstance(value, dict):
            return {str(key): tidy(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [tidy(item) for item in value]
        return value

    def flat(value) -> bool:
        """True for a number, a string, or a list of them."""
        if isinstance(value, (list, tuple)):
            return all(not isinstance(item, (list, tuple, dict)) for item in value)
        return not isinstance(value, dict)

    def write(value, indent: int) -> str:
        pad = " " * indent
        if isinstance(value, dict) and value:
            line = json.dumps(value)
            if all(flat(item) for item in value.values()) and len(line) <= width:
                return line
            body = ",\n".join(f"{pad} {json.dumps(key)}: {write(item, indent + 1)}" for key, item in value.items())
            return "{\n" + body + "\n" + pad + "}"
        if isinstance(value, list) and value and not flat(value):
            body = ",\n".join(f"{pad} {write(item, indent + 1)}" for item in value)
            return "[\n" + body + "\n" + pad + "]"
        return json.dumps(value)

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(write(tidy(payload), 0) + "\n")


# --------------------------------------------------------------------------------------
# Deploy configuration (read at run time from roboparty_inference)
# --------------------------------------------------------------------------------------

@dataclasses.dataclass
class DeployConfig:
    """The fields of one roboparty_inference policy config that the simulation needs."""

    path: pathlib.Path
    model_names: list[str]
    obs_layout: list[tuple[str, int]]   # one policy frame: (field name, size)
    frame_stack: int
    stack_order: str                    # "obs_major" or "frame_major"
    joint_num: int
    dt: float                           # period of the control thread on the robot [s]
    decimation: int                     # control periods for each policy step
    act_alpha: float                    # low-pass factor of the joint target, applied each control period
    action_scale: np.ndarray            # [joint_num]
    action_rescale: float               # factor on the clipped policy output
    clip_actions: float
    clip_observations: float
    obs_scales: dict[str, float]        # lin_vel, ang_vel, dof_pos, dof_vel, gravity_b
    clip_cmd: np.ndarray                # [3, 2]: vx, vy, yaw rate (min, max)
    default_angle: np.ndarray           # [joint_num] rad
    kp: np.ndarray                      # [joint_num] N m / rad
    kd: np.ndarray                      # [joint_num] N m s / rad
    usd2urdf: np.ndarray                # [joint_num] policy index -> joint index
    gravity_z_upper: float              # fall rule of the deploy code: abort if gravity_b.z is above this

    @property
    def frame_size(self) -> int:
        return sum(size for _, size in self.obs_layout)

    @property
    def obs_size(self) -> int:
        return self.frame_size * self.frame_stack

    @property
    def policy_dt(self) -> float:
        return self.dt * self.decimation


def deploy_config_path(robot: str, name: str = "default") -> pathlib.Path:
    return INFERENCE_DIR / "robots" / robot / "configs" / f"{name}.yaml"


def policy_path(robot: str, model_name: str) -> pathlib.Path:
    return INFERENCE_DIR / "robots" / robot / "models" / model_name


def _expand(value, n: int) -> np.ndarray:
    array = np.atleast_1d(np.asarray(value, dtype=np.float64))
    if array.size == 1:
        array = np.full(n, float(array[0]))
    if array.size != n:
        raise ValueError(f"expected 1 or {n} values, got {array.size}")
    return array


def load_deploy_config(robot: str, name: str = "default") -> DeployConfig:
    """Parse roboparty_inference/robots/<robot>/configs/<name>.yaml.

    Defaults for absent keys are the defaults of the deploy node
    (roboparty_inference/src/ros_interface.cpp:22-44): no clipping, action_rescale 1, act_alpha 0.9.
    """
    import yaml

    path = deploy_config_path(robot, name)
    with open(path) as handle:
        params = yaml.safe_load(handle)["inference_node"]["ros__parameters"]
    n = int(params["joint_num"])
    layouts = params["obs_layouts"]
    if len(layouts) != 1:
        raise ValueError(f"{path}: {len(layouts)} policies in one config; this loader reads one")
    layout = []
    for entry in layouts[0].split(","):
        field, size = entry.strip().split(":")
        if "@" in size:
            raise ValueError(f"{path}: sparse history taps ('{entry}') are not supported here")
        layout.append((field.strip(), int(size)))
    return DeployConfig(
        path=path,
        model_names=list(params["model_names"]),
        obs_layout=layout,
        frame_stack=int(params["frame_stacks"][0]),
        stack_order=str(params["obs_stack_orders"][0]),
        joint_num=n,
        dt=float(params["dt"]),
        decimation=int(params["decimation"]),
        act_alpha=float(params.get("act_alpha", 0.9)),
        action_scale=_expand(params["action_scale"], n),
        action_rescale=float(params.get("action_rescale", 1.0)),
        clip_actions=float(params.get("clip_actions", np.inf)),
        clip_observations=float(params.get("clip_observations", np.inf)),
        obs_scales={key: float(params.get(f"obs_scales_{key}", 1.0))
                    for key in ("lin_vel", "ang_vel", "dof_pos", "dof_vel", "gravity_b")},
        clip_cmd=np.asarray(params["clip_cmd"], dtype=np.float64).reshape(3, 2),
        default_angle=_expand(params["joint_default_angle"], n),
        kp=_expand(params["kp"], n),
        kd=_expand(params["kd"], n),
        usd2urdf=np.asarray(params["usd2urdf"], dtype=np.int64),
        gravity_z_upper=float(params.get("gravity_z_upper", -0.5)),
    )


# --------------------------------------------------------------------------------------
# Model loading
# --------------------------------------------------------------------------------------

FLOOR_NAME = "rp1_int_floor"


def _add_floor(spec: mujoco.MjSpec) -> None:
    """Our floor: one plane with MuJoCo default contact values, and one light."""
    spec.worldbody.add_geom(name=FLOOR_NAME, type=mujoco.mjtGeom.mjGEOM_PLANE,
                            size=[0.0, 0.0, 0.05], rgba=[0.55, 0.6, 0.65, 1.0])
    spec.worldbody.add_light(pos=[0.0, 0.0, 3.5], dir=[0.0, 0.0, -1.0])


def urdf_joint_limits(urdf_path: pathlib.Path) -> dict[str, dict]:
    """Per joint of a URDF file: type, axis, limits and the <dynamics> attributes, read from the XML."""
    out = {}
    for joint in ET.parse(urdf_path).getroot().findall("joint"):
        limit, dynamics, axis, mimic = (joint.find(tag) for tag in ("limit", "dynamics", "axis", "mimic"))
        out[joint.get("name")] = {
            "type": joint.get("type"),
            "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"),
            "axis": None if axis is None else [float(x) for x in axis.get("xyz").split()],
            "lower": None if limit is None else float(limit.get("lower", "nan")),
            "upper": None if limit is None else float(limit.get("upper", "nan")),
            "effort": None if limit is None else float(limit.get("effort", "nan")),
            "velocity": None if limit is None else float(limit.get("velocity", "nan")),
            "damping": None if dynamics is None else float(dynamics.get("damping", "nan")),
            "friction": None if dynamics is None else float(dynamics.get("friction", "nan")),
            "armature": None if dynamics is None or dynamics.get("armature") is None
            else float(dynamics.get("armature")),
            "mimic": None if mimic is None else mimic.get("joint"),
        }
    return out


def urdf_link_masses(urdf_path: pathlib.Path) -> dict[str, float]:
    """Link name -> mass, read from the URDF XML."""
    out = {}
    for link in ET.parse(urdf_path).getroot().findall("link"):
        mass = link.find("inertial/mass")
        out[link.get("name")] = 0.0 if mass is None else float(mass.get("value"))
    return out


def load_mjcf(variant: Variant, floor: bool = True) -> mujoco.MjModel:
    """Compile an RP1 MJCF file as it is, plus our floor if floor=True."""
    spec = mujoco.MjSpec.from_file(str(variant.mjcf_path))
    if floor:
        _add_floor(spec)
    return spec.compile()


def load_urdf_raw(variant: Variant) -> mujoco.MjModel:
    """Compile a URDF file as MuJoCo does by default: fixed base, no visual geoms, no actuators."""
    return mujoco.MjModel.from_xml_path(str(variant.urdf_path))


def load_urdf_floating(variant: Variant, floor: bool = True) -> mujoco.MjModel:
    """Compile a URDF file with a free base, visual meshes and one torque motor for each driven joint.

    The file on disk does not change. We add a MuJoCo compiler element to the text in memory.
    A URDF file has no actuators. We add a motor to each joint that has a torque motor in the MJCF
    file of the same variant. Its control range is the URDF effort limit.
    MuJoCo does not read the non-standard `armature` attribute of <dynamics>. We set it from the XML,
    because the MJCF files carry the same values.
    """
    reference = load_mjcf(variant, floor=False)
    motor_joints = set(joint_map(reference).names)
    text = variant.urdf_path.read_text()
    compiler = ('<mujoco><compiler discardvisual="false" fusestatic="false" balanceinertia="true" '
                f'strippath="false" meshdir="{variant.urdf_path.parent}"/></mujoco>')
    text, count = re.subn(r"(<robot\b[^>]*>)", lambda match: match.group(1) + compiler, text, count=1)
    if count != 1:
        raise ValueError(f"{variant.urdf_path}: no <robot> element")
    spec = mujoco.MjSpec.from_string(text)
    root = spec.worldbody.first_body()
    root.add_freejoint(name="floating_base")
    limits = urdf_joint_limits(variant.urdf_path)
    for joint in spec.joints:
        info = limits.get(joint.name)
        if info is None or info["type"] != "revolute":
            continue
        if info["armature"] is not None:
            joint.armature = info["armature"]
        if joint.name in motor_joints:
            spec.add_actuator(name=joint.name, target=joint.name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
                              ctrllimited=True, ctrlrange=[-info["effort"], info["effort"]])
    if floor:
        _add_floor(spec)
    return spec.compile()


def body_actuators(model: mujoco.MjModel) -> np.ndarray:
    """Indices of the torque motors (gain 1, no bias). The hand position actuators stay out."""
    plain = (model.actuator_biastype == mujoco.mjtBias.mjBIAS_NONE) & (model.actuator_gainprm[:, 0] == 1.0)
    return np.flatnonzero(plain)


@dataclasses.dataclass
class JointMap:
    """Addresses of the driven body joints, in actuator order (the order of the deploy config)."""

    names: list[str]
    actuator: np.ndarray   # [n] actuator index
    qpos: np.ndarray       # [n] address in qpos
    dof: np.ndarray        # [n] address in qvel
    torque_limit: np.ndarray  # [n] upper control limit of the motor [N m]


def joint_map(model: mujoco.MjModel) -> JointMap:
    actuators = body_actuators(model)
    joints = model.actuator_trnid[actuators, 0]
    return JointMap(
        names=[mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, int(j)) for j in joints],
        actuator=actuators,
        qpos=model.jnt_qposadr[joints].copy(),
        dof=model.jnt_dofadr[joints].copy(),
        torque_limit=model.actuator_ctrlrange[actuators, 1].copy(),
    )


def free_joint_addresses(model: mujoco.MjModel) -> tuple[int, int]:
    """(qpos address, dof address) of the free joint of the robot base."""
    free = np.flatnonzero(model.jnt_type == mujoco.mjtJoint.mjJNT_FREE)
    if free.size != 1:
        raise ValueError(f"expected one free joint, found {free.size}")
    return int(model.jnt_qposadr[free[0]]), int(model.jnt_dofadr[free[0]])


# --------------------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------------------

def robot_geoms(model: mujoco.MjModel) -> np.ndarray:
    """Indices of all geoms that belong to a robot body (not to the world body)."""
    return np.flatnonzero(model.geom_bodyid != 0)


def geom_z_extent(model: mujoco.MjModel, data: mujoco.MjData, geoms: np.ndarray) -> tuple[float, float]:
    """Lowest and highest world z of the given geoms. Exact for meshes, capsules, spheres and boxes."""
    low, high = np.inf, -np.inf
    mesh_t, sphere_t, capsule_t, cylinder_t, box_t = (int(mujoco.mjtGeom.mjGEOM_MESH), int(
        mujoco.mjtGeom.mjGEOM_SPHERE), int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(
        mujoco.mjtGeom.mjGEOM_CYLINDER), int(mujoco.mjtGeom.mjGEOM_BOX))
    for g in geoms:
        pos, mat = data.geom_xpos[g], data.geom_xmat[g].reshape(3, 3)
        kind, size = int(model.geom_type[g]), model.geom_size[g]   # int: a numpy integer is not equal to the enum
        if kind == mesh_t:
            mesh = model.geom_dataid[g]
            start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
            z = model.mesh_vert[start:start + count] @ mat[2] + pos[2]
            z_min, z_max = float(z.min()), float(z.max())
        elif kind == sphere_t:
            z_min, z_max = pos[2] - size[0], pos[2] + size[0]
        elif kind in (capsule_t, cylinder_t):
            reach = abs(mat[2, 2]) * size[1] + size[0]   # capsule: exact. cylinder: upper bound.
            z_min, z_max = pos[2] - reach, pos[2] + reach
        elif kind == box_t:
            reach = float(np.abs(mat[2]) @ size)
            z_min, z_max = pos[2] - reach, pos[2] + reach
        else:
            reach = float(model.geom_rbound[g])
            z_min, z_max = pos[2] - reach, pos[2] + reach
        low, high = min(low, z_min), max(high, z_max)
    return float(low), float(high)


def set_pose(model: mujoco.MjModel, data: mujoco.MjData, joints: JointMap, angles: np.ndarray,
             clearance: float | None = 0.001) -> None:
    """Put the driven joints at `angles`, zero all velocities, and set the base upright.

    clearance=None keeps the base height of the model file. A number puts the lowest collision
    geom of the robot that far above z = 0.
    """
    mujoco.mj_resetData(model, data)
    data.qpos[joints.qpos] = angles
    mujoco.mj_forward(model, data)
    if clearance is not None:
        qadr, _ = free_joint_addresses(model)
        collide = robot_geoms(model)
        collide = collide[(model.geom_contype[collide] != 0) | (model.geom_conaffinity[collide] != 0)]
        low, _ = geom_z_extent(model, data, collide)
        data.qpos[qadr + 2] += clearance - low
        mujoco.mj_forward(model, data)


def projected_gravity(quat_wxyz: np.ndarray) -> np.ndarray:
    """Unit gravity direction (0, 0, -1) of the world, written in the base frame."""
    w, x, y, z = quat_wxyz
    return np.array([-2.0 * (x * z - w * y), -2.0 * (y * z + w * x), -(1.0 - 2.0 * (x * x + y * y))])
