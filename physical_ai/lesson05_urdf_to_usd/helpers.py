"""Lesson 05 helpers (ours): URDF reading, rotations, the USD writer, Newton tables and plots. Nothing here is a task.

URDF        parse_urdf() reads links, joints, origins, axes, limits, mimic tags, inertials and collision shapes
            with xml.etree. Joints count only as children of <robot>, as the URDF format defines them.
            link_poses() gives the world pose of each link at q = 0. simple_robot_urdf() writes the SimpleRobot
            of the Isaac Sim course as our own URDF, from the dimensions of the page.
Rotations   quaternions as (w, x, y, z) NumPy arrays: quat_from_rpy, quat_mul, quat_conj, quat_rotate, quat_to_matrix,
            quat_from_matrix.
USD         convert() writes a USD articulation from a parsed URDF. The joint and mass parts come from your
            functions usd_joint() and mass_spec(); this file only writes them.
            simple_robot_stage() writes the GUI version of the SimpleRobot (scaled cube, rotated cylinders).
Newton      newton_model(), model_table() and newton_fk(): the facts of a model by link and joint name.
Plots       plot_frames(), plot_joint_table(), plot_audit().

Assets read in place (Apache-2.0): third_party/turtlebot3-lime-isaac-sim (the Lime URDF and its meshes) and the
example assets of Newton (cartpole.urdf, cartpole.usda).
"""

from __future__ import annotations

import math
import pathlib
import warnings
import xml.etree.ElementTree as ET
from typing import Any, Callable

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

from physical_ai import course
from physical_ai.common import plots

LIME_URDF = course.REPO / "third_party" / "turtlebot3-lime-isaac-sim" / "assets" / "urdf" / "turtlebot3_lime.urdf"

# The SimpleRobot of SIM building/01: a cube scaled (2, 1, 0.5) as the chassis, four cylinders rotated 90 degrees
# about X and scaled (0.75, 0.75, 0.25), the front left one at (0.5, 0.75, 0) in the robot frame. The robot Xform
# sits 1 m above the ground. Primitive sizes of Isaac Sim: a cube of edge 1, a cylinder of radius 0.5 and height 1.
CHASSIS_SCALE = (2.0, 1.0, 0.5)
WHEEL_SCALE = (0.75, 0.75, 0.25)
WHEEL_RADIUS = 0.5 * WHEEL_SCALE[0]          # 0.375 m: the radius of the collider (SIM ingesting/02 reads it there)
WHEEL_WIDTH = 1.0 * WHEEL_SCALE[2]           # 0.25 m
WHEELS = {"Front_Left": (0.5, 0.75), "Front_Right": (0.5, -0.75), "Rear_Left": (-0.5, 0.75), "Rear_Right": (-0.5, -0.75)}
ROBOT_HEIGHT = 1.0
DENSITY = 1000.0                             # kg/m^3, the default density of Newton shapes


# ----------------------------------------------------------------------------------------------- rotations
def quat_from_axis_angle(axis, angle: float) -> np.ndarray:
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    return np.concatenate([[math.cos(angle / 2)], math.sin(angle / 2) * a])


def quat_mul(a, b) -> np.ndarray:
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                     w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])


def quat_conj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=float)


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def quat_from_matrix(m) -> np.ndarray:
    m = np.asarray(m, dtype=float)
    t = np.trace(m)
    if t > 0:
        s = 2.0 * math.sqrt(1.0 + t)
        q = [0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s]
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s]
    q = np.array(q)
    return q / np.linalg.norm(q) * (1 if q[0] >= 0 else -1)


def quat_from_rpy(rpy) -> np.ndarray:
    """URDF rpy: fixed axes X, then Y, then Z, so R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    return quat_mul(quat_mul(quat_from_axis_angle((0, 0, 1), y), quat_from_axis_angle((0, 1, 0), p)),
                    quat_from_axis_angle((1, 0, 0), r))


def quat_rotate(q, v) -> np.ndarray:
    return quat_to_matrix(q) @ np.asarray(v, dtype=float)


def pose_mul(a: tuple, b: tuple) -> tuple:
    """(p, q) of frame b expressed in the world, given frame a in the world and b in a."""
    return (np.asarray(a[0], float) + quat_rotate(a[1], b[0]), quat_mul(a[1], b[1]))


def gf_quat(q) -> Gf.Quatf:
    return Gf.Quatf(float(q[0]), float(q[1]), float(q[2]), float(q[3]))


def np_quat(q) -> np.ndarray:
    return np.array([q.GetReal(), *q.GetImaginary()], dtype=float)


# ----------------------------------------------------------------------------------------------- URDF
def _floats(text: str | None, default) -> np.ndarray:
    return np.array([float(v) for v in text.split()]) if text else np.array(default, dtype=float)


def _origin(el) -> tuple[np.ndarray, np.ndarray]:
    o = el.find("origin") if el is not None else None
    if o is None:
        return np.zeros(3), np.zeros(3)
    return _floats(o.get("xyz"), [0, 0, 0]), _floats(o.get("rpy"), [0, 0, 0])


def parse_urdf(source: str | pathlib.Path) -> dict[str, Any]:
    """Read a URDF file or URDF text: {"name", "links": {name: link}, "joints": [joint], "root", "dir"}.

    link   {"name", "inertial": None or {"mass", "xyz", "rpy", "inertia": 3 x 3}, "collisions": [shape]}
    shape  {"xyz", "rpy", "type": "box" | "cylinder" | "sphere" | "mesh", "size" | "radius", "length" |
           "filename", "scale"}
    joint  {"name", "type", "parent", "child", "xyz", "rpy", "axis", "limit": None or {"lower", "upper", "effort",
           "velocity"}, "mimic": None or {"joint", "multiplier", "offset"}}
    Only <joint> elements that are direct children of <robot> are joints.
    """
    text = pathlib.Path(source).read_text() if isinstance(source, pathlib.Path) or (
        isinstance(source, str) and not source.lstrip().startswith("<")) else source
    base = pathlib.Path(source).resolve().parent if not str(source).lstrip().startswith("<") else pathlib.Path(".")
    root = ET.fromstring(text)
    links: dict[str, dict] = {}
    for el in root.findall("link"):
        inertial = None
        ie = el.find("inertial")
        if ie is not None and ie.find("mass") is not None:
            xyz, rpy = _origin(ie)
            i = ie.find("inertia")
            vals = {k: float(i.get(k, 0.0)) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")} if i is not None \
                else dict.fromkeys(("ixx", "ixy", "ixz", "iyy", "iyz", "izz"), 0.0)
            tensor = np.array([[vals["ixx"], vals["ixy"], vals["ixz"]], [vals["ixy"], vals["iyy"], vals["iyz"]],
                               [vals["ixz"], vals["iyz"], vals["izz"]]])
            inertial = {"mass": float(ie.find("mass").get("value")), "xyz": xyz, "rpy": rpy, "inertia": tensor}
        shapes = []
        for c in el.findall("collision"):
            xyz, rpy = _origin(c)
            g = c.find("geometry")
            shape: dict[str, Any] = {"xyz": xyz, "rpy": rpy}
            if g.find("box") is not None:
                shape.update(type="box", size=_floats(g.find("box").get("size"), [1, 1, 1]))
            elif g.find("cylinder") is not None:
                cyl = g.find("cylinder")
                shape.update(type="cylinder", radius=float(cyl.get("radius")), length=float(cyl.get("length")))
            elif g.find("sphere") is not None:
                shape.update(type="sphere", radius=float(g.find("sphere").get("radius")))
            elif g.find("mesh") is not None:
                m = g.find("mesh")
                shape.update(type="mesh", filename=str((base / m.get("filename")).resolve()),
                             scale=_floats(m.get("scale"), [1, 1, 1]))
            else:
                continue
            shapes.append(shape)
        links[el.get("name")] = {"name": el.get("name"), "inertial": inertial, "collisions": shapes}
    joints = []
    for el in root.findall("joint"):
        xyz, rpy = _origin(el)
        axis = el.find("axis")
        limit = el.find("limit")
        mimic = el.find("mimic")
        joints.append({
            "name": el.get("name"), "type": el.get("type"),
            "parent": el.find("parent").get("link"), "child": el.find("child").get("link"),
            "xyz": xyz, "rpy": rpy, "axis": _floats(axis.get("xyz") if axis is not None else None, [1, 0, 0]),
            "limit": None if limit is None else {k: float(limit.get(k, 0.0)) for k in ("lower", "upper", "effort",
                                                                                       "velocity")},
            "mimic": None if mimic is None else {"joint": mimic.get("joint"),
                                                 "multiplier": float(mimic.get("multiplier", 1.0)),
                                                 "offset": float(mimic.get("offset", 0.0))},
        })
    children = {j["child"] for j in joints}
    roots = [name for name in links if name not in children]
    return {"name": root.get("name"), "links": links, "joints": joints, "root": roots[0] if roots else None,
            "roots": roots, "dir": str(base)}


def link_poses(robot: dict[str, Any], base: tuple | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """World pose (position, quaternion w x y z) of each link at q = 0. The root link sits at `base`."""
    poses = {robot["root"]: base or (np.zeros(3), np.array([1.0, 0.0, 0.0, 0.0]))}
    pending = list(robot["joints"])
    while pending:
        rest = []
        for j in pending:
            if j["parent"] in poses:
                poses[j["child"]] = pose_mul(poses[j["parent"]], (j["xyz"], quat_from_rpy(j["rpy"])))
            else:
                rest.append(j)
        if len(rest) == len(pending):
            break
        pending = rest
    return poses


def simple_robot_urdf(*, drive_rear: bool = False) -> str:
    """The SimpleRobot of SIM building/01 as our own URDF: chassis 2 x 1 x 0.5 m, four wheels of radius 0.375 m and
    width 0.25 m at (+-0.5, +-0.75, 0), continuous wheel joints about Y. Masses from a density of 1000 kg/m^3."""
    sx, sy, sz = CHASSIS_SCALE
    m_body = DENSITY * sx * sy * sz
    r, w = WHEEL_RADIUS, WHEEL_WIDTH
    m_wheel = DENSITY * math.pi * r * r * w
    i_axis = 0.5 * m_wheel * r * r
    i_side = m_wheel * (3 * r * r + w * w) / 12.0
    body_i = [m_body * (sy * sy + sz * sz) / 12, m_body * (sx * sx + sz * sz) / 12, m_body * (sx * sx + sy * sy) / 12]
    parts = [f'<robot name="SimpleRobot">',
             '  <link name="Cube">',
             f'    <inertial><mass value="{m_body:.6f}"/><inertia ixx="{body_i[0]:.6f}" ixy="0" ixz="0" '
             f'iyy="{body_i[1]:.6f}" iyz="0" izz="{body_i[2]:.6f}"/></inertial>',
             f'    <collision><geometry><box size="{sx} {sy} {sz}"/></geometry></collision>',
             '  </link>']
    for name, (x, y) in WHEELS.items():
        parts += [f'  <link name="{name}_Wheel">',
                  # the cylinder of URDF lies along its local Z: roll 90 degrees puts it along the axle Y
                  f'    <inertial><mass value="{m_wheel:.6f}"/><inertia ixx="{i_side:.6f}" ixy="0" ixz="0" '
                  f'iyy="{i_axis:.6f}" iyz="0" izz="{i_side:.6f}"/></inertial>',
                  f'    <collision><origin xyz="0 0 0" rpy="{math.pi / 2:.12f} 0 0"/>'
                  f'<geometry><cylinder radius="{r}" length="{w}"/></geometry></collision>',
                  '  </link>',
                  f'  <joint name="{name}_Joint" type="continuous">',
                  '    <parent link="Cube"/>',
                  f'    <child link="{name}_Wheel"/>',
                  f'    <origin xyz="{x} {y} 0" rpy="0 0 0"/>',
                  '    <axis xyz="0 1 0"/>',
                  '  </joint>']
    parts.append("</robot>")
    return "\n".join(parts) + "\n"


def arm_urdf() -> str:
    """A small arm of our own with every joint type of the converter: a fixed mount, two revolute joints with
    limits (axes Z and -Y), a tilted inertial, a prismatic finger and a second finger that mimics it."""
    def link(name, mass, size, rpy="0 0 0"):
        i = [mass * (size[1] ** 2 + size[2] ** 2) / 12, mass * (size[0] ** 2 + size[2] ** 2) / 12,
             mass * (size[0] ** 2 + size[1] ** 2) / 12]
        return (f'  <link name="{name}"><inertial><origin xyz="0 0 {size[2] / 2}" rpy="{rpy}"/><mass value="{mass}"/>'
                f'<inertia ixx="{i[0]:.6g}" ixy="0" ixz="0" iyy="{i[1]:.6g}" iyz="0" izz="{i[2]:.6g}"/></inertial>'
                f'<collision><origin xyz="0 0 {size[2] / 2}"/><geometry><box size="{size[0]} {size[1]} {size[2]}"/>'
                f'</geometry></collision></link>')
    return "\n".join([
        '<robot name="arm">',
        link("mount", 2.0, (0.2, 0.2, 0.05)), link("base", 1.0, (0.1, 0.1, 0.3)),
        link("upper", 0.8, (0.08, 0.08, 0.4), rpy="0.3 0.2 0.1"), link("finger_a", 0.05, (0.02, 0.02, 0.06)),
        link("finger_b", 0.05, (0.02, 0.02, 0.06)),
        '  <joint name="mount_joint" type="fixed"><parent link="mount"/><child link="base"/>'
        '<origin xyz="0 0 0.05" rpy="0 0 0"/></joint>',
        '  <joint name="yaw" type="revolute"><parent link="base"/><child link="upper"/>'
        '<origin xyz="0 0 0.3" rpy="0 0 0.5"/><axis xyz="0 0 1"/><limit lower="-2.0" upper="2.0" effort="5" '
        'velocity="2"/></joint>',
        '  <joint name="pitch" type="revolute"><parent link="upper"/><child link="finger_a"/>'
        '<origin xyz="0 0.02 0.4" rpy="0.1 0 0"/><axis xyz="0 -1 0"/><limit lower="-1.5" upper="1.2" effort="5" '
        'velocity="2"/></joint>',
        '  <joint name="slide" type="prismatic"><parent link="upper"/><child link="finger_b"/>'
        '<origin xyz="0 -0.02 0.4" rpy="0 0 0"/><axis xyz="0 1 0"/><limit lower="-0.01" upper="0.03" effort="1" '
        'velocity="1"/><mimic joint="pitch" multiplier="0.02" offset="0.005"/></joint>',
        '</robot>']) + "\n"


# ----------------------------------------------------------------------------------------------- USD
def _set_pose(xformable: UsdGeom.Xformable, pos, quat, scale=None) -> None:
    xformable.AddTranslateOp().Set(Gf.Vec3d(*[float(v) for v in pos]))
    xformable.AddOrientOp().Set(gf_quat(quat))
    if scale is not None:
        xformable.AddScaleOp().Set(Gf.Vec3f(*[float(v) for v in scale]))


def _mesh_prim(stage, path: str, filename: str, scale) -> None:
    import trimesh
    mesh = trimesh.load(filename, force="mesh")
    prim = UsdGeom.Mesh.Define(stage, path)
    pts = np.asarray(mesh.vertices, dtype=float) * np.asarray(scale, dtype=float)
    prim.CreatePointsAttr([Gf.Vec3f(*map(float, p)) for p in pts])
    prim.CreateFaceVertexCountsAttr([3] * len(mesh.faces))
    prim.CreateFaceVertexIndicesAttr([int(i) for i in np.asarray(mesh.faces).ravel()])
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(prim.GetPrim()).CreateApproximationAttr("convexHull")


def _collider(stage, link_path: str, k: int, shape: dict) -> None:
    path = f"{link_path}/collision_{k}"
    q = quat_from_rpy(shape["rpy"])
    if shape["type"] == "box":
        prim = UsdGeom.Cube.Define(stage, path)
        prim.CreateSizeAttr(1.0)
        _set_pose(prim, shape["xyz"], q, shape["size"])
    elif shape["type"] == "cylinder":
        prim = UsdGeom.Cylinder.Define(stage, path)
        prim.CreateRadiusAttr(shape["radius"])
        prim.CreateHeightAttr(shape["length"])
        prim.CreateAxisAttr("Z")
        _set_pose(prim, shape["xyz"], q)
    elif shape["type"] == "sphere":
        prim = UsdGeom.Sphere.Define(stage, path)
        prim.CreateRadiusAttr(shape["radius"])
        _set_pose(prim, shape["xyz"], q)
    else:
        xf = UsdGeom.Xform.Define(stage, path)
        _set_pose(xf, shape["xyz"], q)
        _mesh_prim(stage, path + "/mesh", shape["filename"], shape["scale"])
        return
    UsdPhysics.CollisionAPI.Apply(prim.GetPrim())


def convert(robot: dict[str, Any], out: str | pathlib.Path | None, usd_joint: Callable, mass_spec: Callable, *,
            floating: bool = True, root_on: str = "robot", base: tuple | None = None) -> Usd.Stage:
    """Write a parsed URDF as a USD articulation. usd_joint and mass_spec are the functions of Ex 2.

    Layout: /<robot> (Xform, default prim) with one Xform for each link at its world pose at q = 0, RigidBodyAPI,
    MassAPI from mass_spec, collision_<k> children; joints under /<robot>/joints. A fixed base adds a FixedJoint
    from the world to the root link. root_on: "robot" puts ArticulationRootAPI on the robot Xform, "link" on the root
    link. out=None keeps the stage in memory; a path ending in .usdc writes binary crate (fast for large meshes).
    """
    stage = Usd.Stage.CreateInMemory() if out is None else Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdPhysics.SetStageKilogramsPerUnit(stage, 1.0)
    top = f"/{robot['name']}"
    robot_prim = UsdGeom.Xform.Define(stage, top)
    stage.SetDefaultPrim(robot_prim.GetPrim())
    poses = link_poses(robot, base)
    paths = {}
    for name, link in robot["links"].items():
        if name not in poses:
            continue
        path = f"{top}/{name}"
        paths[name] = path
        xf = UsdGeom.Xform.Define(stage, path)
        _set_pose(xf, *poses[name])
        prim = xf.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(prim)
        if link["inertial"] is not None:
            spec = mass_spec(link["inertial"])
            api = UsdPhysics.MassAPI.Apply(prim)
            api.CreateMassAttr(float(spec["mass"]))
            api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, spec["com"])))
            api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, spec["diagonal"])))
            api.CreatePrincipalAxesAttr(gf_quat(spec["principal_axes"]))
        for k, shape in enumerate(link["collisions"]):
            _collider(stage, path, k, shape)
    root_path = paths[robot["root"]]
    UsdPhysics.ArticulationRootAPI.Apply(stage.GetPrimAtPath(top if root_on == "robot" else root_path))
    UsdGeom.Scope.Define(stage, f"{top}/joints")
    joint_paths = {j["name"]: f"{top}/joints/{j['name']}" for j in robot["joints"]}
    for j in robot["joints"]:
        spec = usd_joint(j)
        path = joint_paths[j["name"]]
        if spec["type"] == "revolute":
            joint = UsdPhysics.RevoluteJoint.Define(stage, path)
        elif spec["type"] == "prismatic":
            joint = UsdPhysics.PrismaticJoint.Define(stage, path)
        else:
            joint = UsdPhysics.FixedJoint.Define(stage, path)
        joint.CreateBody0Rel().SetTargets([Sdf.Path(paths[j["parent"]])])
        joint.CreateBody1Rel().SetTargets([Sdf.Path(paths[j["child"]])])
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, spec["local_pos0"])))
        joint.CreateLocalRot0Attr(gf_quat(spec["local_rot0"]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float, spec["local_pos1"])))
        joint.CreateLocalRot1Attr(gf_quat(spec["local_rot1"]))
        if spec["type"] in ("revolute", "prismatic"):
            joint.CreateAxisAttr(spec["axis"])
            if spec["lower"] is not None:
                joint.CreateLowerLimitAttr(float(spec["lower"]))
                joint.CreateUpperLimitAttr(float(spec["upper"]))
        if spec.get("mimic"):
            _mimic(stage.GetPrimAtPath(path), spec, joint_paths)
    if not floating:
        fixed = UsdPhysics.FixedJoint.Define(stage, f"{top}/joints/fixed_base")
        fixed.CreateBody1Rel().SetTargets([Sdf.Path(root_path)])
        p, q = poses[robot["root"]]
        fixed.CreateLocalPos0Attr(Gf.Vec3f(*map(float, p)))
        fixed.CreateLocalRot0Attr(gf_quat(q))
        fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
        fixed.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    if out is not None:
        stage.GetRootLayer().Save()
    return stage


def _mimic(prim: Usd.Prim, spec: dict, joint_paths: dict[str, str]) -> None:
    """PhysxMimicJointAPI as Isaac Sim writes it: follower + gearing * leader + offset = 0 (no PhysX schema needed)."""
    m = spec["mimic"]
    instance = ("rot" if spec["type"] == "revolute" else "trans") + spec["axis"]
    name = f"PhysxMimicJointAPI:{instance}"
    prim.AddAppliedSchema(name)
    rel = prim.CreateRelationship(f"physxMimicJoint:{instance}:referenceJoint")
    rel.SetTargets([Sdf.Path(joint_paths[m["joint"]])])
    prim.CreateAttribute(f"physxMimicJoint:{instance}:gearing", Sdf.ValueTypeNames.Float).Set(float(m["gearing"]))
    prim.CreateAttribute(f"physxMimicJoint:{instance}:offset", Sdf.ValueTypeNames.Float).Set(float(m["offset"]))


def simple_robot_stage(local_frames: dict[str, Any] | None = None, *, chassis_scale_aware: bool = True) -> Usd.Stage:
    """The GUI version of the SimpleRobot (SIM building/01): a scaled cube and rotated, scaled cylinders.

    local_frames maps a wheel name to (local_pos0, local_rot0, local_pos1, local_rot1) of its revolute joint (axis Y).
    None writes the frames of the course: localPos0 at the wheel center in the scaled chassis frame, localRot0 = 1,
    localRot1 = -90 degrees about X.
    """
    stage = Usd.Stage.CreateInMemory()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    robot = UsdGeom.Xform.Define(stage, "/World/SimpleRobot")
    robot.AddTranslateOp().Set(Gf.Vec3d(0, 0, ROBOT_HEIGHT))
    UsdPhysics.ArticulationRootAPI.Apply(robot.GetPrim())
    cube = UsdGeom.Cube.Define(stage, "/World/SimpleRobot/Cube")
    cube.CreateSizeAttr(1.0)
    cube.AddScaleOp().Set(Gf.Vec3f(*CHASSIS_SCALE))
    UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
    UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    for name, (x, y) in WHEELS.items():
        wheel = UsdGeom.Cylinder.Define(stage, f"/World/SimpleRobot/{name}_Wheel")
        wheel.CreateRadiusAttr(0.5)
        wheel.CreateHeightAttr(1.0)
        wheel.CreateAxisAttr("Z")
        wheel.AddTranslateOp().Set(Gf.Vec3d(x, y, 0))
        wheel.AddRotateXYZOp().Set(Gf.Vec3f(90, 0, 0))
        wheel.AddScaleOp().Set(Gf.Vec3f(*WHEEL_SCALE))
        UsdPhysics.RigidBodyAPI.Apply(wheel.GetPrim())
        UsdPhysics.CollisionAPI.Apply(wheel.GetPrim())
        joint = UsdPhysics.RevoluteJoint.Define(stage, f"/World/SimpleRobot/{name}_Joint")
        joint.CreateBody0Rel().SetTargets([cube.GetPath()])
        joint.CreateBody1Rel().SetTargets([wheel.GetPath()])
        joint.CreateAxisAttr("Y")
        if local_frames is None:
            div = CHASSIS_SCALE if chassis_scale_aware else (1.0, 1.0, 1.0)
            frames = ((x / div[0], y / div[1], 0.0), (1, 0, 0, 0), (0, 0, 0),
                      quat_from_axis_angle((1, 0, 0), math.radians(-90)))
        else:
            frames = local_frames[name]
        joint.CreateLocalPos0Attr(Gf.Vec3f(*map(float, frames[0])))
        joint.CreateLocalRot0Attr(gf_quat(frames[1]))
        joint.CreateLocalPos1Attr(Gf.Vec3f(*map(float, frames[2])))
        joint.CreateLocalRot1Attr(gf_quat(frames[3]))
    return stage


def world_pose(stage: Usd.Stage, path: str) -> dict[str, np.ndarray]:
    """World position, rotation (w x y z) and scale of a prim, decomposed from pxr's local-to-world matrix."""
    m = UsdGeom.Xformable(stage.GetPrimAtPath(path)).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
    a = np.array(m, dtype=float).T                      # USD stores row vectors; transpose to column form
    lin = a[:3, :3]
    scale = np.linalg.norm(lin, axis=0)
    return {"pos": a[:3, 3].copy(), "rot": quat_from_matrix(lin / scale), "scale": scale}


# ----------------------------------------------------------------------------------------------- Newton
def newton_model(source, *, urdf: bool, floating: bool | None = None, device: str = "cpu"):
    """A finalized Newton model from a URDF (add_urdf) or a USD file or stage (add_usd). Collapses nothing."""
    import newton
    import warp as wp
    wp.config.quiet = True
    builder = newton.ModelBuilder()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if urdf:
            builder.add_urdf(str(source), floating=floating)
        else:
            builder.add_usd(source)
    return builder.finalize(device=device)


def _short(label: str) -> str:
    return label.replace("\\", "/").rstrip("/").split("/")[-1]


def model_table(model) -> dict[str, Any]:
    """The facts of a Newton model by short name (the last part of each label).

    bodies  {name: {"mass", "inertia": 3 x 3 about the center of mass, "com"}}
    joints  {name: {"type", "dof", "lower", "upper", "parent", "child", "mimic": None or (leader, coef0, coef1)}}
    """
    import newton
    names = {int(i): _short(lbl) for i, lbl in enumerate(model.body_label)}
    jtype = model.joint_type.numpy()
    qd_start = model.joint_qd_start.numpy()
    lower, upper = model.joint_limit_lower.numpy(), model.joint_limit_upper.numpy()
    parent, child = model.joint_parent.numpy(), model.joint_child.numpy()
    mimic_joint = model.joint_mimic_joint.numpy() if hasattr(model, "joint_mimic_joint") else None
    mimic_coeffs = model.joint_mimic_coeffs.numpy() if hasattr(model, "joint_mimic_coeffs") else None
    type_names = {int(newton.JointType.PRISMATIC): "prismatic", int(newton.JointType.REVOLUTE): "revolute",
                  int(newton.JointType.FIXED): "fixed", int(newton.JointType.FREE): "free",
                  int(newton.JointType.BALL): "ball", int(newton.JointType.D6): "d6"}
    jlabels = [_short(lbl) for lbl in model.joint_label]
    joints = {}
    for j, name in enumerate(jlabels):
        a, b = int(qd_start[j]), int(qd_start[j + 1])
        mimic = None
        if mimic_joint is not None and int(mimic_joint[j]) >= 0:
            mimic = (jlabels[int(mimic_joint[j])], float(mimic_coeffs[j][0]), float(mimic_coeffs[j][1]))
        joints[name] = {"type": type_names.get(int(jtype[j]), str(int(jtype[j]))), "dof": b - a,
                        "lower": [float(v) for v in lower[a:b]], "upper": [float(v) for v in upper[a:b]],
                        "parent": names.get(int(parent[j]), "world"), "child": names.get(int(child[j]), "world"),
                        "mimic": mimic}
    mass, inertia, com = model.body_mass.numpy(), model.body_inertia.numpy(), model.body_com.numpy()
    bodies = {names[i]: {"mass": float(mass[i]), "inertia": inertia[i].astype(float), "com": com[i].astype(float)}
              for i in range(model.body_count)}
    flags = model.shape_flags.numpy() if model.shape_count else np.zeros(0, dtype=int)
    colliders = int(np.sum((flags & int(newton.ShapeFlags.COLLIDE_SHAPES)) != 0))
    return {"bodies": bodies, "joints": joints, "dof": int(model.joint_dof_count),
            "shapes": int(model.shape_count), "colliders": colliders}


def newton_fk(model, q_by_joint: dict[str, float] | None = None) -> dict[str, np.ndarray]:
    """World position of each body after forward kinematics with the given joint values (by short joint name)."""
    import newton
    q = model.joint_q.numpy().copy()
    starts = model.joint_q_start.numpy()
    for j, label in enumerate(model.joint_label):
        name = _short(label)
        if q_by_joint and name in q_by_joint and starts[j + 1] - starts[j] == 1:
            q[starts[j]] = q_by_joint[name]
    import warp as wp
    state = model.state()
    newton.eval_fk(model, wp.array(q, dtype=float, device=model.device), model.joint_qd, state)
    bq = state.body_q.numpy()
    return {_short(lbl): bq[i].astype(float) for i, lbl in enumerate(model.body_label)}


def random_q(table: dict[str, Any], rng, span: float = math.pi) -> dict[str, float]:
    """One random value for each 1-DoF joint, inside its limits (continuous joints within +-span)."""
    q = {}
    for name, j in table["joints"].items():
        if j["dof"] != 1 or j["type"] not in ("revolute", "prismatic"):
            continue
        lo, hi = max(j["lower"][0], -span), min(j["upper"][0], span)
        q[name] = float(rng.uniform(lo, hi))
    return q


# ----------------------------------------------------------------------------------------------- plots
def _triad(ax, pos, rot, length, colors=("#c0392b", "#27ae60", "#2e6fd8"), lw=2.0, ls="-"):
    m = quat_to_matrix(rot)
    for k in range(3):
        e = m[:, k] * length
        ax.plot([pos[0], pos[0] + e[0]], [pos[1], pos[1] + e[1]], [pos[2], pos[2] + e[2]], color=colors[k], lw=lw,
                ls=ls)


def plot_frames(cases: dict[str, dict[str, Any]], path) -> None:
    """Ex 1: the chassis, the front left wheel and the two world joint frames, before and after the fix."""
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(10.0, 4.4))
    for k, (title, c) in enumerate(cases.items()):
        ax = fig.add_subplot(1, len(cases), k + 1, projection="3d")
        cx, cy, cz = c["chassis"]["pos"]
        sx, sy, sz = np.array(CHASSIS_SCALE) / 2
        for xs, ys in (([cx - sx, cx + sx], [cy - sy, cy - sy]), ([cx - sx, cx + sx], [cy + sy, cy + sy]),
                       ([cx - sx, cx - sx], [cy - sy, cy + sy]), ([cx + sx, cx + sx], [cy - sy, cy + sy])):
            for z in (cz - sz, cz + sz):
                ax.plot(xs, ys, [z, z], color="0.6", lw=0.8)
        t = np.linspace(0, 2 * np.pi, 60)
        for pose, color, ls in ((c["authored"], "0.55", ":"), (c["wheel"], plots.COLORS["state"], "-")):
            m = quat_to_matrix(pose["rot"])
            for side in (-0.5, 0.5):
                ring = np.array([[WHEEL_RADIUS * np.cos(a), WHEEL_RADIUS * np.sin(a), side * WHEEL_WIDTH] for a in t])
                world = (m @ ring.T).T + pose["pos"]
                ax.plot(world[:, 0], world[:, 1], world[:, 2], color=color, lw=1.4, ls=ls)
        _triad(ax, c["frame0"]["pos"], c["frame0"]["rot"], 0.45, lw=2.6)
        _triad(ax, c["frame1"]["pos"], c["frame1"]["rot"], 0.7, lw=1.2, ls="--")
        ax.set_title(f"{title}\nframe gap {c['gap_deg']:.0f} degrees", fontsize=9)
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(0.0, 1.4)
        ax.set_zlim(0.4, 1.6)
        ax.set_box_aspect((1, 1, 0.8))
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_zlabel("z")
        ax.view_init(elev=22, azim=-58)
    fig.suptitle("Joint frame from the chassis (thick) and from the authored wheel (dashed); red x, green y, blue z.\n"
                 "Grey dotted: the authored wheel. Blue: the wheel where Newton puts it at q = 0.", fontsize=9)
    plots.save(fig, path)


def plot_joint_table(rows: list[dict[str, Any]], path, title: str) -> None:
    """Ex 2: a table figure of the joints of one robot, as Newton reads the URDF and our USD."""
    fig, ax = plots.figure(9.0, 0.45 * (len(rows) + 2))
    ax.axis("off")
    cols = list(rows[0].keys())
    cells = [[str(r[c]) for c in cols] for r in rows]
    colors = [[plots.OK if r.get("same", "yes") == "yes" else plots.BAD for _ in cols] for r in rows]
    table = ax.table(cellText=cells, colLabels=cols, cellColours=colors, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    ax.set_title(title, fontsize=10)
    plots.save(fig, path)


def plot_audit(audits: dict[str, list[dict[str, Any]]], path) -> None:
    """Ex 3: one column for each conversion, one row for each check of the audit; green passes, red fails."""
    names = list(audits)
    checks = [row["check"] for row in audits[names[0]]]
    fig, ax = plots.figure(1.9 * len(names) + 2.0, 0.42 * len(checks) + 1.4)
    ax.axis("off")
    cells, colors = [], []
    for c in checks:
        line, cl = [], []
        for n in names:
            row = next(r for r in audits[n] if r["check"] == c)
            line.append("pass" if row["ok"] else f"FAIL ({row['worst']:.3g})")
            cl.append(plots.OK if row["ok"] else plots.BAD)
        cells.append(line)
        colors.append(cl)
    table = ax.table(cellText=cells, rowLabels=checks, colLabels=names, cellColours=colors, loc="center",
                     cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    ax.set_title("Ex 3: the audit of each conversion against Newton's URDF importer", fontsize=10)
    plots.save(fig, path)
