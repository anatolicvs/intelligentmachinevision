"""The URDF of OpenArm 2.0 from its xacro files without ROS, and forward kinematics read from the URDF alone.

openarm_description builds its URDF with xacro, and xacro finds the package through ROS (ament_index).
generate() installs a stand-in for that lookup, so plain `pip install xacro` is enough:

    pixi exec uv run --no-project --with xacro==2.2.0 --with pyyaml python -I real2sim2real/openarm/urdf.py \
        third_party/openarm_description v2/right_arm_with_pinch_gripper right.urdf

The presets v2/left_arm_with_pinch_gripper and v2/right_arm_with_pinch_gripper need no other package.
v2/default_bimanual also needs zed_description (the head camera), which this tool does not supply.

fk() below reads only <joint> elements: origin xyz and rpy, axis, type. The tests compare it with MuJoCo on the
MJCF of openarm_mujoco, a second, independent description of the same arm.
"""
from __future__ import annotations

import sys
import types
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

XACRO_PIN = "xacro==2.2.0"


def generate(description_root: Path, preset: str, out: Path) -> Path:
    """Expand urdf/openarm.urdf.xacro with robot_preset=preset and ros2_control false; write out."""
    root = Path(description_root).resolve()
    pk = types.ModuleType("ament_index_python.packages")

    def share(name: str) -> str:
        if name != "openarm_description":
            raise LookupError(f"package {name!r} is not available without ROS")
        return str(root)
    pk.get_package_share_directory = share
    sys.modules.setdefault("ament_index_python", types.ModuleType("ament_index_python"))
    sys.modules["ament_index_python.packages"] = pk
    import xacro
    doc = xacro.process_file(str(root / "urdf" / "openarm.urdf.xacro"),
                             mappings={"robot_preset": preset, "ros2_control": "false"})
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc.toprettyxml(indent="  "))
    return out


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF rpy: fixed-axis roll about x, then pitch about y, then yaw about z: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]])
    ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]])
    rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]])
    return rz @ ry @ rx


def axis_angle(axis, angle: float) -> np.ndarray:
    """Rodrigues formula for a rotation by angle about a unit axis."""
    k = np.asarray(axis, float) / np.linalg.norm(axis)
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


def read_joints(urdf: Path) -> dict:
    """name -> dict(parent, child, type, xyz, rpy, axis, lower, upper) for every joint of the URDF."""
    out = {}
    for j in ET.parse(urdf).getroot().findall("joint"):
        o, a, lim = j.find("origin"), j.find("axis"), j.find("limit")
        out[j.get("name")] = {
            "parent": j.find("parent").get("link"), "child": j.find("child").get("link"), "type": j.get("type"),
            "xyz": np.array([float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]),
            "rpy": np.array([float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]),
            "axis": np.array([float(v) for v in (a.get("xyz") if a is not None else "1 0 0").split()]),
            "lower": float(lim.get("lower")) if lim is not None and lim.get("lower") else None,
            "upper": float(lim.get("upper")) if lim is not None and lim.get("upper") else None,
        }
    return out


def fk(joints: dict, base: str, tip: str, q: dict[str, float]) -> np.ndarray:
    """4 x 4 pose of link `tip` in the frame of link `base`, for joint angles q (missing joints at 0)."""
    by_child = {j["child"]: (n, j) for n, j in joints.items()}
    chain = []
    link = tip
    while link != base:
        if link not in by_child:
            raise KeyError(f"{tip} is not below {base}")
        n, j = by_child[link]
        chain.append((n, j))
        link = j["parent"]
    T = np.eye(4)
    for n, j in reversed(chain):
        A = np.eye(4)
        A[:3, :3], A[:3, 3] = rpy_matrix(*j["rpy"]), j["xyz"]
        if j["type"] in ("revolute", "continuous"):
            M = np.eye(4)
            M[:3, :3] = axis_angle(j["axis"], q.get(n, 0.0))
            A = A @ M
        T = T @ A
    return T


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print(__doc__)
        return 2
    print(generate(Path(argv[0]), argv[1], Path(argv[2])))
    return 0


if __name__ == "__main__":
    sys.exit(main())
