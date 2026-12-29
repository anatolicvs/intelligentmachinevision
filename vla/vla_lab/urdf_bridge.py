"""Read robot models (URDF or MuJoCo) and plan the table, the objects and the cameras around an arm.

The URDF parser and the transforms come from ``third_party/urdf2vla``. If pydantic is installed, the analysis of
joints and cameras also comes from there. Without pydantic, a simpler rule sorts the joints by name and type.

Models: Franka Panda and dual-arm Panda (examples of urdf2vla), TurtleBot3 Lime
(``third_party/turtlebot3-lime-isaac-sim``) and the SO-100 as a MuJoCo model (``robot_control_mdps/so101_gym``).
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from . import REPO_ROOT, UPSTREAM_SRC

if str(UPSTREAM_SRC) not in sys.path:
    sys.path.insert(0, str(UPSTREAM_SRC))

# These two upstream modules do not need pydantic
from urdf2vla.urdf.kinematics import Transform, cross, look_at_ros, normalize as vec_normalize, quat_rotate
from urdf2vla.urdf.parser import Joint, UrdfModel, parse_urdf

FRANKA_URDF = (
    REPO_ROOT
    / "third_party"
    / "urdf2vla"
    / "examples"
    / "franka"
    / "franka_description"
    / "robots"
    / "panda_arm_hand.urdf"
)
DUAL_FRANKA_URDF = (
    REPO_ROOT
    / "third_party"
    / "urdf2vla"
    / "examples"
    / "franka"
    / "franka_description"
    / "robots"
    / "dual_panda.urdf"
)
LIME_URDF = (
    REPO_ROOT
    / "third_party"
    / "turtlebot3-lime-isaac-sim"
    / "assets"
    / "urdf"
    / "turtlebot3_lime.urdf"
)
SO100_MJCF = REPO_ROOT / "robot_control_mdps" / "so101_gym" / "assets" / "so100_pos_ctrl.xml"

FRANKA_READY_POSE: Dict[str, float] = {
    "panda_joint1": 0.0,
    "panda_joint2": -0.7854,
    "panda_joint3": 0.0,
    "panda_joint4": -2.3562,
    "panda_joint5": 0.0,
    "panda_joint6": 1.5708,
    "panda_joint7": 0.7854,
}

_GRIPPER_RE = re.compile(r"finger|knuckle|gripper|jaw|claw|thumb|pinch", re.IGNORECASE)
_CAMERA_RE = re.compile(r"camera|(^|_)cam(_|$|\d)|optical", re.IGNORECASE)
_MOUNT_RE = re.compile(r"mount|support|bracket|holder", re.IGNORECASE)
_NOT_RGB_RE = re.compile(r"depth|infra|(^|_)ir\d*(_|$)|imu|accel|gyro", re.IGNORECASE)


@dataclass
class RobotAnatomyReport:
    """Structure of one robot model: joints by role, end effector, cameras and open questions."""

    name: str
    source_path: str
    format: str  # "urdf" or "mjcf"
    root_link: str
    articulation_root: str
    dummy_root: bool
    n_links: int
    n_joints: int
    arm_joints: List[str]
    gripper_joints: List[str]
    mimic_joints: Dict[str, Tuple[str, float, float]]
    other_joints: List[str]
    ee_link: str
    urdf_cameras: List[Dict[str, str]] = field(default_factory=list)
    questions: List[str] = field(default_factory=list)
    used_upstream_analysis: bool = False


def _joint_motion(j: Joint, q: float) -> Transform:
    if not q or not j.movable:
        return Transform()
    ax = vec_normalize(j.axis)
    if j.type == "prismatic":
        return Transform(tuple(a * q for a in ax))
    h = math.sin(0.5 * q)
    return Transform((0.0, 0.0, 0.0), (ax[0] * h, ax[1] * h, ax[2] * h, math.cos(0.5 * q)))


def urdf_path_joints(model: UrdfModel, start: str, end: str) -> List[Joint]:
    chain: List[Joint] = []
    cur = end
    while cur != start:
        j = model.parent_joint(cur)
        if j is None:
            raise ValueError(f"{end} is not a descendant of {start}")
        chain.append(j)
        cur = j.parent
    return list(reversed(chain))


def urdf_link_pose(model: UrdfModel, link: str, q: Optional[Dict[str, float]] = None) -> Transform:
    children = {j.child for j in model.joints.values()}
    root = next(n for n in model.links if n not in children)
    t = Transform()
    for j in urdf_path_joints(model, root, link):
        t = t @ Transform.from_xyz_rpy(j.xyz, j.rpy)
        if q and j.name in q:
            t = t @ _joint_motion(j, q[j.name])
    return t


def inspect_urdf_robot(urdf_path: Path, name: Optional[str] = None) -> RobotAnatomyReport:
    """Read a URDF and sort its joints into arm, gripper, mimic and other joints.

    With pydantic, ``urdf2vla.urdf.analysis`` and ``urdf2vla.urdf.cameras`` do the analysis. Without it, a simpler
    rule does it, and the result can differ. For the Lime, this rule lists two camera frames and urdf2vla lists one.
    """
    model = parse_urdf(urdf_path)
    rname = name or model.name

    # An empty root link with one fixed child is only a frame. The articulation then starts at the child.
    children = {j.child for j in model.joints.values()}
    root = next(n for n in model.links if n not in children)
    rlink = model.links[root]
    rkids = model.child_joints(root)
    dummy_root = bool(rlink.is_empty and len(rkids) == 1 and rkids[0].type == "fixed")
    art_root = rkids[0].child if dummy_root else root

    mimics: Dict[str, Tuple[str, float, float]] = {}
    for j in model.joints.values():
        if j.mimic is not None:
            mimics[j.name] = (j.mimic.joint, j.mimic.multiplier, j.mimic.offset)

    used_upstream = False
    urdf_cams: List[Dict[str, str]] = []
    questions: List[str] = []

    try:
        from urdf2vla.urdf import analysis as A
        from urdf2vla.urdf.cameras import find_cameras

        grippers = A.find_grippers(model, art_root)
        arms, others = A.find_arms(model, art_root, grippers)
        cams = find_cameras(model, [(a.name, a.joints) for a in arms])
        urdf_cams = [{"link": c.link, "convention": c.convention, "role": c.role} for c in cams]
        arm_joints = [j for a in arms for j in a.joints]
        gripper_joints = [j for g in grippers for j in g.joints]
        ee_link = (
            A.strong_ee(arms[0].ee_candidates)[0].link
            if arms and A.strong_ee(arms[0].ee_candidates)
            else (arms[0].tip_link if arms else art_root)
        )
        # urdf2vla asks the same two questions: the role of the other joints and the open side of a revolute gripper
        for jn in others:
            j = model.joints[jn]
            questions.append(f"joints.{jn}.role: '{jn}' ({j.type}) -> passive or fixed_at_reset?")
        for gi, g in enumerate(grippers):
            if model.joints[g.leader].type == "revolute":
                questions.append(f"grippers.{gi}.open_position: revolute '{g.leader}' opens at lower or upper?")
        used_upstream = True
    except ImportError:
        # No pydantic: sort the joints by name and type
        mimic_set = set(mimics.keys()) | {v[0] for v in mimics.values()}
        gripper_joints = [
            j.name
            for j in model.movable_joints
            if _GRIPPER_RE.search(j.name) or _GRIPPER_RE.search(j.child) or j.name in mimic_set
        ]
        # Continuous joints count as wheels, so this rule is wrong for an arm that has continuous joints
        other_joints = [j.name for j in model.movable_joints if j.type == "continuous" and j.name not in gripper_joints]
        arm_joints = [j.name for j in model.movable_joints if j.name not in gripper_joints and j.name not in other_joints]
        others = other_joints
        ee_link = model.joints[gripper_joints[0]].parent if gripper_joints else (
            model.joints[arm_joints[-1]].child if arm_joints else art_root
        )
        for ln in model.links:
            if _CAMERA_RE.search(ln) and not _MOUNT_RE.search(ln) and not _NOT_RGB_RE.search(ln):
                if "optical" in ln.lower() or "color" in ln.lower():
                    urdf_cams.append(
                        {"link": ln, "convention": "ros" if "optical" in ln.lower() else "world", "role": "head"}
                    )
        for jn in others:
            questions.append(f"joints.{jn}.role: '{jn}' ({model.joints[jn].type}) -> passive or fixed_at_reset?")

    return RobotAnatomyReport(
        name=rname,
        source_path=str(urdf_path),
        format="urdf",
        root_link=root,
        articulation_root=art_root,
        dummy_root=dummy_root,
        n_links=len(model.links),
        n_joints=len(model.joints),
        arm_joints=arm_joints,
        gripper_joints=gripper_joints,
        mimic_joints=mimics,
        other_joints=others,
        ee_link=ee_link,
        urdf_cameras=urdf_cams,
        questions=questions,
        used_upstream_analysis=used_upstream,
    )


def inspect_so100_mjcf(mjcf_path: Path = SO100_MJCF) -> RobotAnatomyReport:
    """Read the joints, the bodies and the range of the jaw from the MuJoCo model of the SO-100.

    The end effector and the wording of the two questions are typed in.
    """
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(mjcf_path))
    jnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i) for i in range(m.njnt)]
    bnames = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(m.nbody)]
    arm_joints = [n for n in jnames if n and "jaw" not in n.lower()]
    gripper_joints = [n for n in jnames if n and "jaw" in n.lower()]
    jaw = gripper_joints[0]
    lower, upper = m.jnt_range[jnames.index(jaw)]
    return RobotAnatomyReport(
        name="so_arm100",
        source_path=str(mjcf_path),
        format="mjcf",
        root_link="world",
        articulation_root="Base",
        dummy_root=True,
        n_links=len(bnames),
        n_joints=len(jnames),
        arm_joints=arm_joints,
        gripper_joints=gripper_joints,
        mimic_joints={},
        other_joints=[],
        ee_link="Fixed_Jaw",
        urdf_cameras=[],
        questions=[
            f"robot.gripper_joints: is '{jaw}' a gripper joint or the last arm joint?",
            f"grippers.0.open_position: revolute '{jaw}' opens at lower ({lower:.3f} rad) or upper ({upper:.3f} rad)?",
        ],
        used_upstream_analysis=False,
    )


class URDFKinematicChain:
    """Forward kinematics from the root link of a URDF to the TCP of one arm."""

    def __init__(
        self,
        urdf_path: Path = FRANKA_URDF,
        arm_joints: Optional[List[str]] = None,
        ee_link: str = "panda_hand",
        tcp_offset: Tuple[float, float, float] = (0.0, 0.0, 0.103),
        approach_axis: Tuple[float, float, float] = (0.0, 0.0, 1.0),
    ):
        self.model = parse_urdf(urdf_path)
        self.ee_link = ee_link
        self.tcp_offset = tuple(float(v) for v in tcp_offset)
        self.approach_axis = tuple(float(v) for v in approach_axis)
        children = {j.child for j in self.model.joints.values()}
        self.root = next(n for n in self.model.links if n not in children)
        self.chain = urdf_path_joints(self.model, self.root, self.ee_link)
        if arm_joints is None:
            self.arm_joints = [j.name for j in self.chain if j.movable]
        else:
            self.arm_joints = list(arm_joints)

        self.lower = np.array(
            [self.model.joints[n].lower if self.model.joints[n].lower is not None else -math.pi for n in self.arm_joints],
            dtype=np.float64,
        )
        self.upper = np.array(
            [self.model.joints[n].upper if self.model.joints[n].upper is not None else math.pi for n in self.arm_joints],
            dtype=np.float64,
        )
        self.effort = np.array(
            [self.model.joints[n].effort if self.model.joints[n].effort is not None else 50.0 for n in self.arm_joints],
            dtype=np.float64,
        )

    def fk(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Return TCP position [m], approach axis, TCP rotation (x, y, z, w) and the frame positions [m] of the chain.

        All values are in the frame of the root link.
        """
        q_map = {name: float(q[i]) for i, name in enumerate(self.arm_joints)}
        t = Transform()
        pts = [np.array(t.pos, dtype=np.float64)]
        for j in self.chain:
            t = t @ Transform.from_xyz_rpy(j.xyz, j.rpy)
            if j.name in q_map:
                t = t @ _joint_motion(j, q_map[j.name])
            pts.append(np.array(t.pos, dtype=np.float64))
        t_tcp = t @ Transform(self.tcp_offset)
        pts.append(np.array(t_tcp.pos, dtype=np.float64))
        app = np.array(quat_rotate(t.rot, self.approach_axis), dtype=np.float64)
        return np.array(t_tcp.pos, dtype=np.float64), app, np.array(t_tcp.rot, dtype=np.float64), np.stack(pts, axis=0)

    def fk_pos_approach(self, q: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pos, app, _, _ = self.fk(q)
        return pos, app


@dataclass
class WorkspacePlan:
    """Table, object area, bin and cameras. Lengths in metres, in the frame of the root link."""

    table_center: Tuple[float, float]
    table_size: Tuple[float, float, float]
    table_top_z: float
    spawn_x: Tuple[float, float]
    spawn_y: Tuple[float, float]
    bin_pos: Tuple[float, float]
    bin_size: Tuple[float, float, float]
    shifted_inward_m: float
    reachable_points: int
    total_checked_points: int
    cameras: List[Dict[str, object]]


def plan_workspace_and_cameras(
    chain: URDFKinematicChain,
    q_default: np.ndarray,
    extra_gripper_length_m: float = 0.0,
) -> WorkspacePlan:
    """Place the table where the hand reaches all test points, and place three cameras.

    This is a small version of ``configure_task`` and ``configure_camera`` in ``urdf2vla/skills/scene.py``. The hand
    points down. The table centre starts at x = 0.64 m. It moves toward the robot in steps of 2 cm, down to 0.34 m.
    A point counts as reached within 5 mm and 5 degrees (urdf2vla: 3 mm and 3 degrees).

    ``extra_gripper_length_m`` makes the gripper longer. The wrist must then be higher, so the arm reaches less far.
    With the short CRX-3iA arm, urdf2vla moved the table by 10 cm (Robotiq 2F-85) and 12 cm (xArm gripper).
    """
    from .control_expert import damped_least_squares_ik

    # Only for this call: the finally block restores the offset
    orig_tcp = chain.tcp_offset
    if extra_gripper_length_m > 0.0:
        chain.tcp_offset = (orig_tcp[0], orig_tcp[1], orig_tcp[2] + extra_gripper_length_m)

    try:
        top_z = 0.0
        bin_size = (0.198, 0.297, 0.146)  # klt_bin in urdf2vla/objects.py
        wx_init = 0.64
        wx = wx_init
        shifted = 0.0
        n_ok = 0
        n_tot = 0

        for _ in range(16):
            spawn_x = (round(wx - 0.06, 3), round(wx + 0.06, 3))
            spawn_y = (0.06, 0.16)
            bin_pos = (round(wx, 3), -0.18)
            grasp_z = top_z + 0.035
            place_z = top_z + bin_size[2] + 0.045
            test_pts = [
                (wx, 0.0, top_z + 0.24),
                (spawn_x[1], spawn_y[0], grasp_z),
                (spawn_x[1], spawn_y[1], grasp_z),
                (spawn_x[0], spawn_y[1], grasp_z),
                (spawn_x[1], spawn_y[1], grasp_z + 0.12),
                (bin_pos[0], bin_pos[1], place_z),
                (bin_pos[0], bin_pos[1], place_z + 0.18),
            ]
            n_tot = len(test_pts)
            n_ok = 0
            q_seed = q_default.copy()
            for pt in test_pts:
                q_sol, _, _, ok = damped_least_squares_ik(
                    chain.fk_pos_approach,
                    q_seed,
                    np.array(pt, dtype=np.float64),
                    lower=chain.lower,
                    upper=chain.upper,
                    max_iters=90,
                    pos_tol=0.005,
                    ang_tol_rad=math.radians(5.0),
                )
                if ok:
                    n_ok += 1
                    q_seed = q_sol
            if n_ok == n_tot or wx <= 0.34:
                break
            wx = round(wx - 0.02, 3)

        shifted = round(wx_init - wx, 3)
        span = 0.65
        # The side cameras use the formula of _droid_side_camera in urdf2vla/skills/scene.py. The wrist camera has a
        # fixed pose here; urdf2vla computes that pose from the meshes.
        left_eye = (0.08 * span, +0.95 * span, top_z + 1.1 * span)
        right_eye = (0.08 * span, -0.95 * span, top_z + 1.1 * span)
        lookat = (wx, 0.0, top_z + 0.05)
        cams = [
            {
                "name": "wrist_cam",
                "mount": "link",
                "parent_link": chain.ee_link,
                "pos": [0.08, 0.0, -0.02],
                "rot_xyzw": list(look_at_ros((0.08, 0.0, -0.02), (0.0, 0.0, 0.18), up=(1.0, 0.0, 0.0))),
                "convention": "ros",
                "hfov_deg": 70.0,
            },
            {
                "name": "left_cam",
                "mount": "world",
                "pos": [round(c, 4) for c in left_eye],
                "rot_xyzw": [round(c, 6) for c in look_at_ros(left_eye, lookat)],
                "convention": "ros",
                "hfov_deg": 70.0,
            },
            {
                "name": "right_cam",
                "mount": "world",
                "pos": [round(c, 4) for c in right_eye],
                "rot_xyzw": [round(c, 6) for c in look_at_ros(right_eye, lookat)],
                "convention": "ros",
                "hfov_deg": 70.0,
            },
        ]
        return WorkspacePlan(
            table_center=(wx, 0.0),
            table_size=(0.65, 1.04, 0.05),
            table_top_z=top_z,
            spawn_x=spawn_x,
            spawn_y=spawn_y,
            bin_pos=bin_pos,
            bin_size=bin_size,
            shifted_inward_m=shifted,
            reachable_points=n_ok,
            total_checked_points=n_tot,
            cameras=cams,
        )
    finally:
        chain.tcp_offset = orig_tcp
