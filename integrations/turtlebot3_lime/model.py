"""Builds the MuJoCo model of the TurtleBot3 Lime from the numbers of the upstream URDF.

The builder follows the URDF tree. Each link with mass becomes a body. Each massless frame
becomes a site. Each collision shape of the URDF becomes a geom: boxes, cylinders and spheres
stay as they are, and a mesh becomes the box around it. No mesh file is copied.

The options repeat what upstream tutorial 03 changes after the import
(`isaac/03_tune_robot.py`, lines 44 to 150): drives, friction of the caster pads, the shape of
the tyre collider and the start pose of the arm.
"""

import math
from dataclasses import dataclass

import mujoco
import numpy as np

from .urdf import load_facts

WHEEL_JOINTS = ("wheel_left_joint", "wheel_right_joint")
ARM_JOINTS = tuple(f"joint{i}" for i in range(1, 7))
GRIPPER_JOINT = "gripper_left_joint"
GRIPPER_MIMIC_JOINT = "gripper_right_joint"
ARM_HOME = (0.0, -1.10, 1.80, 0.0, 0.98, 0.0)  # upstream isaac/common/lime.py:24
ARM_ZERO = (0.0,) * 6

# Camera of upstream isaac/common/sensors.py:17-18 (RealSense D435 color stream).
CAMERA_WIDTH, CAMERA_HEIGHT, CAMERA_HFOV = 640, 480, 1.211
# LDS-01 of upstream isaac/common/sensors.py:20.
LIDAR_HZ, LIDAR_SAMPLES, LIDAR_MIN, LIDAR_MAX = 5.0, 360, 0.12, 3.5

STEP = 1.0 / 600.0  # s, one physics step
FRAME = 10  # physics steps in one control cycle: 60 Hz, the rate of the upstream scripts

BASE_BITS = (1, 1)  # contype, conaffinity of the base, the wheels and the world
ARM_BITS = (2, 0)  # the arm touches the world but not the robot
WORLD_BITS = (1, 3)


@dataclass(frozen=True)
class Tuning:
    """What upstream tutorial 03 sets. The defaults are its tuned values, in SI units."""

    # Upstream sets the wheel damping to 100 N m s/rad with the implicit drive of PhysX
    # (03_tune_robot.py:44). A MuJoCo actuator adds its force before the contact solve. With 100 the
    # robot leaves the floor (experiment E2). The lesson uses 2 and gives each wheel joint the
    # armature `wheel_damping * STEP` or more, so that the clipped torque cannot reverse the wheel.
    wheel_damping: float = 2.0  # N m s/rad, velocity drive of the wheels
    wheel_max_torque: float = 3.0  # N m (03_tune_robot.py:44); 0 means no limit
    wheel_armature: float = 0.0035  # kg m^2, a lesson value: larger than 2.0 N m s/rad * (1/600) s
    arm_stiffness: float = 200.0  # N m/rad (03_tune_robot.py:45)
    arm_damping: float = 10.0  # N m s/rad
    arm_max_torque: float = 4.1  # N m
    gripper_stiffness: float = 1000.0  # N/m (03_tune_robot.py:46)
    gripper_damping: float = 20.0  # N s/m
    gripper_max_force: float = 10.0  # N
    # The URDF gives each finger a mass of 1 g. A soft contact of MuJoCo is as stiff as the mass in
    # it is large, so a 1 g finger sinks into the object. The armature is a lesson value.
    finger_armature: float = 0.2  # kg, added to each finger joint
    wheel_friction: float = 1.0  # 03_tune_robot.py:47
    caster_friction: float = 0.0  # 03_tune_robot.py:48
    caster_wins: bool = True  # the caster value decides the contact (upstream: combine mode "min")
    wheel_collider: str = "sphere"  # "sphere" (tuned) or "cylinder" (as the URDF has it)
    arm_start: tuple = ARM_HOME
    joint_dynamics: bool = False  # apply the <dynamics> values of the URDF to the joints


TUNED = Tuning()
# The robot right after the import, with one change: the wheels get a drive (03_before_after.py:84-88).
AS_IMPORTED = Tuning(arm_stiffness=0.0, arm_damping=0.0, gripper_stiffness=0.0, gripper_damping=0.0,
                     caster_friction=1.0, caster_wins=False, wheel_collider="cylinder", arm_start=ARM_ZERO)


def rpy_matrix(rpy):
    """Rotation matrix of URDF roll, pitch, yaw (fixed axes x, y, z)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def transform(xyz, rpy):
    out = np.eye(4)
    out[:3, :3], out[:3, 3] = rpy_matrix(rpy), xyz
    return out


def quat_of(matrix):
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, np.ascontiguousarray(matrix[:3, :3]).reshape(9))
    return quat


def _vec(values):
    return " ".join(f"{float(v):.9g}" for v in values)


def _pose(matrix):
    return f'pos="{_vec(matrix[:3, 3])}" quat="{_vec(quat_of(matrix))}"'


class _Builder:
    def __init__(self, facts, tuning):
        self.facts, self.tuning = facts, tuning
        self.children = {}
        for name, joint in facts["joints"].items():
            self.children.setdefault(joint["parent"], []).append(name)
        self.equalities, self.actuators, self.excludes = [], [], []

    def is_frame(self, link):
        item = self.facts["links"][link]
        return "mass" not in item and "collision" not in item

    def geoms(self, link):
        """The collision shapes of one link as geom elements."""
        tuning, out = self.tuning, []
        arm = link.startswith(("link", "gripper", "end_effector"))
        bits = ARM_BITS if arm else BASE_BITS
        base = f'contype="{bits[0]}" conaffinity="{bits[1]}" group="1"'
        for k, shape in enumerate(self.facts["links"][link].get("collision", [])):
            pose, extra, color = transform(shape["xyz"], shape["rpy"]), "", "0.15 0.15 0.15 1"
            name = f"{link}_c{k}"
            if "wheel" in link:
                color, extra = "0.72 0.86 0.25 1", f' friction="{tuning.wheel_friction} 0.005 0.0001"'
                if tuning.wheel_collider == "sphere":
                    out.append(f'<geom name="{name}" type="sphere" size="{shape["radius"]}" {_pose(pose)} {base}'
                               f' rgba="{color}"{extra}/>')
                    continue
            if "caster" in link:
                priority = ' priority="1"' if tuning.caster_wins else ""
                extra = f' friction="{tuning.caster_friction} 0.005 0.0001"{priority}'
            if shape["type"] == "box":
                out.append(f'<geom name="{name}" type="box" size="{_vec(np.array(shape["size"]) / 2)}" {_pose(pose)} '
                           f'{base} rgba="{color}"{extra}/>')
            elif shape["type"] == "cylinder":
                out.append(f'<geom name="{name}" type="cylinder" size="{shape["radius"]} {shape["length"] / 2}" '
                           f'{_pose(pose)} {base} rgba="{color}"{extra}/>')
            elif shape["type"] == "sphere":
                out.append(f'<geom name="{name}" type="sphere" size="{shape["radius"]}" {_pose(pose)} {base} '
                           f'rgba="{color}"{extra}/>')
            elif shape["type"] == "mesh":  # the box around the mesh, or the two boxes of a finger
                boxes = shape.get("parts") or {"box": (shape["aabb_min"], shape["aabb_max"])}
                for part, (lo, hi) in boxes.items():
                    lo, hi = np.array(lo), np.array(hi)
                    local = pose @ transform((lo + hi) / 2, (0, 0, 0))
                    grip = ' friction="1 0.02 0.0001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"' \
                        if part == "blade" else ""
                    tint = "0.72 0.86 0.25 1" if link in ("link3", "link5", "link7") or part == "blade" else color
                    out.append(f'<geom name="{name}_{part}" type="box" size="{_vec((hi - lo) / 2)}" {_pose(local)} '
                               f'{base} rgba="{tint}"{grip}/>')
        return out

    def body(self, link, pose, joint_name=None, indent="    "):
        """One link with mass as a body element, with its frames and its children."""
        item, lines = self.facts["links"][link], []
        lines.append(f'{indent}<body name="{link}" {_pose(pose)}>')
        inner = indent + "  "
        if joint_name is None and link == "base_link":
            lines.append(f'{inner}<freejoint name="root"/>')
        elif joint_name is not None:
            lines.append(inner + self.joint(joint_name))
        if "mass" in item:
            inertia = np.array(item["inertia"])
            lines.append(f'{inner}<inertial pos="{_vec(item["com"])}" mass="{item["mass"]:.9g}" '
                         f'fullinertia="{_vec(inertia)}"/>')
        lines += [inner + g for g in self.geoms(link)]
        lines.append(f'{inner}<site name="{link}" size="0.004" rgba="1 0 0 0.3"/>')
        lines += self.attach(link, np.eye(4), inner)
        lines.append(f"{indent}</body>")
        return lines

    def attach(self, link, offset, indent):
        """The children of `link`. `offset` is the pose of `link` in the body that holds it."""
        lines = []
        for joint_name in self.children.get(link, []):
            joint = self.facts["joints"][joint_name]
            child, pose = joint["child"], offset @ transform(joint["xyz"], joint["rpy"])
            if joint["type"] == "fixed" and self.is_frame(child):
                lines.append(f'{indent}<site name="{child}" {_pose(pose)} size="0.004" rgba="0 0 1 0.3"/>')
                if child == "camera_color_optical_frame":
                    lines.append(self.camera(pose, indent))
                lines += self.attach(child, pose, indent)
            else:
                moving = None if joint["type"] == "fixed" else joint_name
                lines += self.body(child, pose, moving, indent)
        return lines

    def camera(self, pose, indent):
        """A camera at the optical frame. MuJoCo looks along -z, a ROS optical frame along +z."""
        flip = pose @ transform((0, 0, 0), (math.pi, 0, 0))
        fovy = math.degrees(2 * math.atan(math.tan(CAMERA_HFOV / 2) * CAMERA_HEIGHT / CAMERA_WIDTH))
        return f'{indent}<camera name="d435" {_pose(flip)} fovy="{fovy:.6f}"/>'

    def joint(self, name):
        joint, tuning = self.facts["joints"][name], self.tuning
        kind = "slide" if joint["type"] == "prismatic" else "hinge"
        text = f'<joint name="{name}" type="{kind}" axis="{_vec(joint["axis"])}"'
        limit = joint.get("limit", {})
        if "lower" in limit:
            text += f' range="{limit["lower"]:.9g} {limit["upper"]:.9g}"'
        if tuning.joint_dynamics and "dynamics" in joint:
            text += f' damping="{joint["dynamics"]["damping"]}" frictionloss="{joint["dynamics"]["friction"]}"'
        if name in WHEEL_JOINTS:
            text += f' armature="{tuning.wheel_armature}"'
            clip = f'forcerange="{-tuning.wheel_max_torque} {tuning.wheel_max_torque}" ' \
                if tuning.wheel_max_torque > 0 else ""
            self.actuators.append(
                f'<velocity name="{name}" joint="{name}" kv="{tuning.wheel_damping}" {clip}'
                f'ctrlrange="{-limit["velocity"]} {limit["velocity"]}"/>')
        elif name in ARM_JOINTS:
            self.actuators.append(
                f'<position name="{name}" joint="{name}" kp="{tuning.arm_stiffness}" kv="{tuning.arm_damping}" '
                f'forcerange="{-tuning.arm_max_torque} {tuning.arm_max_torque}" '
                f'ctrlrange="{limit["lower"]:.9g} {limit["upper"]:.9g}"/>')
        elif name in (GRIPPER_JOINT, GRIPPER_MIMIC_JOINT):
            # The URDF says that the right finger copies the left one (<mimic>). Here each finger has
            # the same drive and gets the same target: a soft equality cannot carry the squeeze force.
            text += f' armature="{tuning.finger_armature}"'
            self.actuators.append(
                f'<position name="{name}" joint="{name}" kp="{tuning.gripper_stiffness}" '
                f'kv="{tuning.gripper_damping}" forcerange="{-tuning.gripper_max_force} {tuning.gripper_max_force}" '
                f'ctrlrange="{limit["lower"]:.9g} {limit["upper"]:.9g}"/>')
        return text + "/>"


def build_xml(tuning=TUNED, world="", facts=None):
    """The MJCF text of the robot on a floor. `world` holds more elements of the worldbody."""
    facts = facts or load_facts()
    builder = _Builder(facts, tuning)
    root = next(name for name in facts["links"] if all(j["child"] != name for j in facts["joints"].values()))
    joint = facts["joints"][builder.children[root][0]]  # base_footprint -> base_link
    base_pose = transform(joint["xyz"], joint["rpy"])
    body = builder.body(joint["child"], base_pose)
    foot = np.linalg.inv(base_pose)
    body.insert(2, f'      <site name="{root}" {_pose(foot)} size="0.004"/>')
    builder.excludes.append('<exclude body1="gripper_left_link" body2="gripper_right_link"/>')
    lines = [
        '<mujoco model="turtlebot3_lime">',
        '  <compiler angle="radian"/>',
        f'  <option timestep="{STEP:.9g}" integrator="implicitfast" cone="elliptic" impratio="10"/>',
        '  <visual><global offwidth="1280" offheight="960"/><quality shadowsize="2048"/>',
        '    <headlight ambient="0.45 0.45 0.45" diffuse="0.6 0.6 0.6" specular="0 0 0"/></visual>',
        '  <asset>',
        '    <texture name="grid" type="2d" builtin="checker" rgb1="0.86 0.86 0.84" rgb2="0.80 0.80 0.78" '
        'width="256" height="256"/>',
        '    <material name="grid" texture="grid" texrepeat="6 5" reflectance="0.05"/>',
        '  </asset>',
        '  <worldbody>',
        '    <light pos="1 0 4" dir="0 0 -1" diffuse="0.5 0.5 0.5"/>',
        f'    <geom name="floor" type="plane" size="6 6 0.05" material="grid" contype="{WORLD_BITS[0]}" '
        f'conaffinity="{WORLD_BITS[1]}" friction="1 0.005 0.0001"/>',
        world,
        *body,
        '  </worldbody>',
        '  <contact>', *("    " + e for e in builder.excludes), '  </contact>',
        '  <equality>', *("    " + e for e in builder.equalities), '  </equality>',
        '  <actuator>', *("    " + a for a in builder.actuators), '  </actuator>',
        '  <sensor>',
        '    <gyro name="gyro" site="imu_link"/>',
        '    <accelerometer name="accelerometer" site="imu_link"/>',
        '  </sensor>',
        '</mujoco>',
    ]
    return "\n".join(line for line in lines if line)


def build_model(tuning=TUNED, world="", facts=None):
    """The compiled model and its data, with the arm at its start pose and the drives holding it."""
    model = mujoco.MjModel.from_xml_string(build_xml(tuning, world, facts))
    data = mujoco.MjData(model)
    reset(model, data, tuning)
    return model, data


def reset(model, data, tuning=TUNED, xy=(0.0, 0.0), yaw=0.0):
    """Puts the robot at (x, y, yaw) with the arm at the start pose of `tuning`."""
    mujoco.mj_resetData(model, data)
    base = model.joint("root").qposadr[0]
    data.qpos[base:base + 2] = xy
    data.qpos[base + 3:base + 7] = [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]
    for name, angle in zip(ARM_JOINTS, tuning.arm_start):
        data.qpos[model.joint(name).qposadr[0]] = angle
        data.ctrl[model.actuator(name).id] = angle
    mujoco.mj_forward(model, data)
