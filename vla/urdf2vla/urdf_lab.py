"""URDF anatomy in NumPy: the facts that urdf2vla reads from a URDF, written out so you can test each one.

A URDF is a tree. Links are the rigid bodies (mass, centre of mass, inertia, meshes). Joints connect a parent link
to a child link. Each joint has a fixed `origin` (where the child frame sits in the parent frame when q = 0), an
`axis`, a type (revolute, continuous, prismatic, fixed) and limits. Forward kinematics multiplies these transforms
along the path from one link to another.

This module gives:
  load(path)                    parse links and joints
  fk(robot, start, end, q)      4x4 pose of `end` in the frame of `start` for joint values q
  jacobian(...)                 geometric Jacobian of a point and of a direction on the end link
  inertia_issues(link)          physical checks that a simulator needs (positive mass, positive definite inertia,
                                triangle inequality of the principal moments)
  dls_ik(...)                   damped least squares: the method of upstream urdf2vla's ReachChecker
  is_wrist_not_finger(...)      a proposed fix for the SO-101 case (wrist_roll taken for a finger joint)

tests/test_urdf_lab.py checks fk against upstream urdf2vla (analysis.relative_transform) on five robots.
"""

from __future__ import annotations

import math
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

MOVABLE = ("revolute", "continuous", "prismatic")


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    origin: np.ndarray  # 4x4, child frame in parent frame at q = 0
    axis: np.ndarray  # unit vector in the child (= joint) frame
    lower: float | None = None
    upper: float | None = None
    effort: float | None = None
    velocity: float | None = None
    mimic: tuple[str, float, float] | None = None  # (leader joint, multiplier, offset)

    @property
    def movable(self) -> bool:
        return self.type in MOVABLE


@dataclass
class Link:
    name: str
    mass: float | None = None
    com: np.ndarray = field(default_factory=lambda: np.eye(4))  # inertial origin in the link frame
    inertia: np.ndarray | None = None  # 3x3 about the centre of mass, in the inertial frame


@dataclass
class Robot:
    name: str
    links: dict[str, Link]
    joints: dict[str, Joint]

    def parent_joint(self, link: str) -> Joint | None:
        return next((j for j in self.joints.values() if j.child == link), None)

    def child_joints(self, link: str) -> list[Joint]:
        return [j for j in self.joints.values() if j.parent == link]

    def root(self) -> str:
        children = {j.child for j in self.joints.values()}
        roots = [n for n in self.links if n not in children]
        if len(roots) != 1:
            raise ValueError(f"a URDF tree has one root link, found {roots}")
        return roots[0]


def _floats(text: str | None, n: int, default: float = 0.0) -> np.ndarray:
    if not text:
        return np.full(n, default, dtype=float)
    v = np.array([float(x) for x in text.split()], dtype=float)
    if v.size != n:
        raise ValueError(f"expected {n} numbers, got {text!r}")
    return v


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF rpy: fixed axes x, then y, then z. R = Rz(y) @ Ry(p) @ Rx(r)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([
        [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
        [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
        [-sp, cp * sr, cp * cr],
    ])


def pose(xyz, rpy) -> np.ndarray:
    t = np.eye(4)
    t[:3, :3] = rpy_matrix(*rpy)
    t[:3, 3] = xyz
    return t


def axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    """Rodrigues: R = I + sin(a) K + (1 - cos(a)) K^2, K = [axis]x."""
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)


def _origin(el: ET.Element | None) -> np.ndarray:
    if el is None:
        return np.eye(4)
    return pose(_floats(el.get("xyz"), 3), _floats(el.get("rpy"), 3))


def load(path: str | Path) -> Robot:
    root = ET.parse(path).getroot()
    links: dict[str, Link] = {}
    for el in root.findall("link"):
        ln = Link(el.get("name"))
        inr = el.find("inertial")
        if inr is not None:
            m = inr.find("mass")
            ln.mass = float(m.get("value")) if m is not None else None
            ln.com = _origin(inr.find("origin"))
            i = inr.find("inertia")
            if i is not None:
                g = {k: float(i.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")}
                ln.inertia = np.array([[g["ixx"], g["ixy"], g["ixz"]], [g["ixy"], g["iyy"], g["iyz"]], [g["ixz"], g["iyz"], g["izz"]]])
        links[ln.name] = ln
    joints: dict[str, Joint] = {}
    for el in root.findall("joint"):
        lim = el.find("limit")
        mim = el.find("mimic")
        ax = _floats(el.find("axis").get("xyz") if el.find("axis") is not None else "1 0 0", 3)
        j = Joint(
            name=el.get("name"), type=el.get("type"), parent=el.find("parent").get("link"), child=el.find("child").get("link"),
            origin=_origin(el.find("origin")), axis=ax / (np.linalg.norm(ax) or 1.0),
            lower=float(lim.get("lower")) if lim is not None and lim.get("lower") is not None else None,
            upper=float(lim.get("upper")) if lim is not None and lim.get("upper") is not None else None,
            effort=float(lim.get("effort")) if lim is not None and lim.get("effort") is not None else None,
            velocity=float(lim.get("velocity")) if lim is not None and lim.get("velocity") is not None else None,
            mimic=(mim.get("joint"), float(mim.get("multiplier", 1.0)), float(mim.get("offset", 0.0))) if mim is not None else None,
        )
        joints[j.name] = j
    return Robot(root.get("name"), links, joints)


def joint_motion(j: Joint, q: float) -> np.ndarray:
    """The motion of the child frame relative to the joint frame."""
    t = np.eye(4)
    if j.type in ("revolute", "continuous"):
        t[:3, :3] = axis_angle(j.axis, q)
    elif j.type == "prismatic":
        t[:3, 3] = j.axis * q
    return t


def path_joints(robot: Robot, start: str, end: str) -> tuple[list[Joint], list[Joint]]:
    """Joints from start up to the common ancestor (walked backwards) and from there down to end."""

    def up(link: str) -> list[Joint]:
        out = []
        pj = robot.parent_joint(link)
        while pj is not None:
            out.append(pj)
            pj = robot.parent_joint(pj.parent)
        return out

    a, b = up(start), up(end)
    an, bn = {j.name for j in a}, {j.name for j in b}
    return [j for j in a if j.name not in bn], list(reversed([j for j in b if j.name not in an]))


def _q_of(robot: Robot, j: Joint, q: dict[str, float]) -> float:
    if j.mimic and j.name not in q:
        leader, mult, off = j.mimic
        return mult * q.get(leader, 0.0) + off
    return q.get(j.name, 0.0)


def fk(robot: Robot, start: str, end: str, q: dict[str, float] | None = None) -> np.ndarray:
    """Pose of `end` in the frame of `start`: T = prod(origin_i @ motion_i(q_i)) along the path."""
    q = q or {}
    back, down = path_joints(robot, start, end)
    t = np.eye(4)
    for j in back:  # start is below the common ancestor: undo these joints
        t = t @ np.linalg.inv(j.origin @ joint_motion(j, _q_of(robot, j, q)))
    for j in down:
        t = t @ j.origin @ joint_motion(j, _q_of(robot, j, q))
    return t


def jacobian(robot: Robot, root: str, end: str, joints: list[str], q: dict[str, float], point: np.ndarray,
             direction: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Geometric Jacobian of a point and of a unit direction, both fixed on `end`, for the listed joints.

    Revolute joint i with world axis z_i through point o_i:  dp/dq_i = z_i x (p - o_i),  dd/dq_i = z_i x d.
    Prismatic joint i:                                        dp/dq_i = z_i,             dd/dq_i = 0.
    """
    t_end = fk(robot, root, end, q)
    p = (t_end @ np.append(point, 1.0))[:3]
    d = t_end[:3, :3] @ direction
    jp, jd = np.zeros((3, len(joints))), np.zeros((3, len(joints)))
    for i, name in enumerate(joints):
        j = robot.joints[name]
        tj = fk(robot, root, j.parent, q) @ j.origin  # joint frame (motion not yet applied: the axis does not move)
        z, o = tj[:3, :3] @ j.axis, tj[:3, 3]
        if j.type == "prismatic":
            jp[:, i] = z
        else:
            jp[:, i], jd[:, i] = np.cross(z, p - o), np.cross(z, d)
    return p, d, np.vstack([jp, jd])


def dls_ik(robot: Robot, root: str, end: str, joints: list[str], q0: dict[str, float], target: np.ndarray,
           point: np.ndarray, direction: np.ndarray, want: np.ndarray = np.array([0.0, 0.0, -1.0]),
           rot_weight: float = 0.2, damping: float = 0.03, iters: int = 150, pos_tol: float = 0.003,
           ang_tol: float = math.radians(3.0)) -> tuple[dict[str, float] | None, dict]:
    """Damped least squares, as upstream ReachChecker (urdf/reach.py) does it.

    Residual r = [target - p ; w (want - d)]. Step dq = J^T (J J^T + lambda^2 I)^-1 r, then clip to the joint limits.
    The damping lambda keeps the step finite near a singular pose. Stop when |p - target| < pos_tol and the angle
    between d and want < ang_tol.
    """
    q = dict(q0)
    lo = np.array([robot.joints[n].lower if robot.joints[n].lower is not None else -math.pi for n in joints])
    hi = np.array([robot.joints[n].upper if robot.joints[n].upper is not None else math.pi for n in joints])
    x = np.clip(np.array([q.get(n, 0.0) for n in joints]), lo, hi)
    info = {"iters": 0, "pos_err": None, "ang_err_deg": None}
    for it in range(iters + 1):
        q.update(dict(zip(joints, x)))
        p, d, jac = jacobian(robot, root, end, joints, q, point, direction)
        pos_err = float(np.linalg.norm(target - p))
        ang = float(math.acos(max(-1.0, min(1.0, float(d @ want)))))
        info = {"iters": it, "pos_err": pos_err, "ang_err_deg": math.degrees(ang)}
        if pos_err < pos_tol and ang < ang_tol:
            return {n: float(v) for n, v in zip(joints, x)}, info
        if it == iters:
            break
        r = np.concatenate([target - p, rot_weight * (want - d)])
        jw = np.vstack([jac[:3], rot_weight * jac[3:]])
        dx = jw.T @ np.linalg.solve(jw @ jw.T + damping**2 * np.eye(6), r)
        x = np.clip(x + dx, lo, hi)
    return None, info


def inertia_issues(link: Link, rel_tol: float = 1e-9) -> list[str]:
    """Checks that a physics engine needs. An empty list means the link is physically valid.

    A rigid body has mass > 0 and an inertia tensor I that is symmetric positive definite. Its principal moments
    (the eigenvalues of I) also satisfy the triangle inequality: I1 + I2 >= I3 for every order, because
    I1 = sum m (y^2 + z^2), and so on. A URDF can break both; PhysX then changes or rejects the body.
    """
    out = []
    if link.mass is None:
        return ["no <inertial>: the importer treats the link as massless (frame only)"]
    if link.mass <= 0:
        out.append(f"mass {link.mass} <= 0")
    if link.inertia is None:
        return out + ["no <inertia>"]
    ev = np.linalg.eigvalsh(link.inertia)
    scale = max(float(np.max(np.abs(ev))), 1e-30)
    if ev[0] <= rel_tol * scale:
        out.append(f"inertia not positive definite (eigenvalues {np.round(ev, 12).tolist()})")
    a, b, c = sorted(ev)
    if a + b < c * (1 - 1e-6):
        out.append(f"principal moments break the triangle inequality: {a:.3g} + {b:.3g} < {c:.3g}")
    return out


# ---------------------------------------------------------------------------------------------- the SO-101 case

GRIPPER_NAME_RE = re.compile(r"finger|knuckle|gripper|jaw|claw|thumb|pinch", re.IGNORECASE)  # upstream analysis.py


def is_wrist_not_finger(robot: Robot, joint: Joint, mimic_related: set[str]) -> bool:
    """True for a joint that urdf2vla's name rule takes for a finger, but that carries the gripper.

    Upstream rule (analysis._is_gripper_joint): a movable joint is a finger joint when its own name OR its child
    link's name matches GRIPPER_NAME_RE. On SO-101 the joint wrist_roll moves the link gripper_link, so wrist_roll
    becomes a finger, the arm loses its fifth joint, and the hand link becomes wrist_link.

    Proposed extra rule: when only the child link's name matches (not the joint name), and a movable joint further
    down has a finger name and is not tied to this one by <mimic>, this joint is a wrist, not a finger.
    """
    if GRIPPER_NAME_RE.search(joint.name) or not GRIPPER_NAME_RE.search(joint.child) or joint.name in mimic_related:
        return False
    stack = [joint.child]
    while stack:
        for k in robot.child_joints(stack.pop()):
            if k.movable and k.name not in mimic_related and GRIPPER_NAME_RE.search(k.name):
                return True
            stack.append(k.child)
    return False
