"""Reads the robot description of the TurtleBot3 Lime and keeps the numbers that the lesson needs.

The source is the URDF of `an-robotics/turtlebot3-lime-isaac-sim` (Apache-2.0), which comes from
`ROBOTIS-JAPAN-GIT/turtlebot3_lime` (Apache-2.0). `extract_facts` reads that file and the mesh
files that it names. The result is a plain dictionary: links with mass and collision shape,
joints with origin, axis and limits. `model/upstream_facts.json` holds this dictionary, so the
lesson runs without the upstream files. A test compares the two when the upstream files are there.

Run from the repository root to write the file again:

    pixi run --frozen -e pora python -m integrations.turtlebot3_lime.urdf
"""

import json
import struct
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
UPSTREAM = REPO / "third_party" / "turtlebot3-lime-isaac-sim"
URDF = UPSTREAM / "assets" / "urdf" / "turtlebot3_lime.urdf"
FACTS = HERE / "model" / "upstream_facts.json"


def upstream_available():
    """True when the submodule holds the URDF and its meshes."""
    return URDF.is_file()


def _floats(text, n=3):
    values = [float(v) for v in (text or "0 0 0").split()]
    assert len(values) == n, text
    return values


def stl_bounds(path, scale, z_range=(float("-inf"), float("inf"))):
    """Axis-aligned box of the vertices of a binary STL file whose z lies in `z_range`.

    Returns (min xyz, max xyz) in meters, after the scale of the URDF.
    """
    data = Path(path).read_bytes()
    count = struct.unpack("<I", data[80:84])[0]
    if len(data) != 84 + 50 * count:
        raise ValueError(f"{path}: not a binary STL file")
    lo, hi = [float("inf")] * 3, [float("-inf")] * 3
    for i in range(count):
        base = 84 + 50 * i + 12  # skip the normal
        v = struct.unpack("<9f", data[base:base + 36])
        for k in range(0, 9, 3):
            point = [v[k + a] * scale[a] for a in range(3)]
            if z_range[0] <= point[2] <= z_range[1]:
                lo = [min(a, b) for a, b in zip(lo, point)]
                hi = [max(a, b) for a, b in zip(hi, point)]
    return [round(v, 6) for v in lo], [round(v, 6) for v in hi]


# The finger mesh has two parts: a wide block at the joint and a thin blade that touches the object.
# One box for the whole mesh would close the gap between the fingers. So the reader stores two boxes.
FINGER_PARTS = {"block": (float("-inf"), 0.009), "blade": (0.025, float("inf"))}


def _shape(element, urdf_dir):
    """One <collision> or <visual> element as a dictionary."""
    origin = element.find("origin")
    xyz = _floats(origin.get("xyz")) if origin is not None else [0.0, 0.0, 0.0]
    rpy = _floats(origin.get("rpy")) if origin is not None else [0.0, 0.0, 0.0]
    geometry = element.find("geometry")[0]
    shape = {"type": geometry.tag, "xyz": xyz, "rpy": rpy}
    if geometry.tag == "box":
        shape["size"] = _floats(geometry.get("size"))
    elif geometry.tag == "cylinder":
        shape["radius"], shape["length"] = float(geometry.get("radius")), float(geometry.get("length"))
    elif geometry.tag == "sphere":
        shape["radius"] = float(geometry.get("radius"))
    elif geometry.tag == "mesh":
        name = geometry.get("filename")
        shape["mesh"] = Path(name).name
        scale = _floats(geometry.get("scale", "1 1 1"))
        if name.endswith(".stl"):
            mesh_path = (urdf_dir / name).resolve()
            shape["aabb_min"], shape["aabb_max"] = stl_bounds(mesh_path, scale)
            if "gripper" in shape["mesh"]:
                shape["parts"] = {key: stl_bounds(mesh_path, scale, z) for key, z in FINGER_PARTS.items()}
    return shape


def extract_facts(urdf_path=URDF):
    """All numbers of the URDF that the lesson uses, as one dictionary."""
    urdf_path = Path(urdf_path)
    root = ET.parse(urdf_path).getroot()
    links, joints = {}, {}
    for link in root.findall("link"):
        item = {}
        inertial = link.find("inertial")
        if inertial is not None:
            origin = inertial.find("origin")
            item["mass"] = float(inertial.find("mass").get("value"))
            item["com"] = _floats(origin.get("xyz")) if origin is not None else [0.0, 0.0, 0.0]
            inertia = inertial.find("inertia")
            item["inertia"] = [float(inertia.get(k)) for k in ("ixx", "iyy", "izz", "ixy", "ixz", "iyz")]
        collisions = [_shape(c, urdf_path.parent) for c in link.findall("collision")]
        if collisions:
            item["collision"] = collisions
        links[link.get("name")] = item
    for joint in root.findall("joint"):
        origin = joint.find("origin")
        item = {
            "type": joint.get("type"),
            "parent": joint.find("parent").get("link"),
            "child": joint.find("child").get("link"),
            "xyz": _floats(origin.get("xyz")) if origin is not None else [0.0, 0.0, 0.0],
            "rpy": _floats(origin.get("rpy")) if origin is not None else [0.0, 0.0, 0.0],
        }
        axis, limit, dynamics, mimic = (joint.find(k) for k in ("axis", "limit", "dynamics", "mimic"))
        if axis is not None:
            item["axis"] = _floats(axis.get("xyz"))
        if limit is not None:
            item["limit"] = {k: float(v) for k, v in limit.attrib.items()}
        if dynamics is not None:
            item["dynamics"] = {k: float(v) for k, v in dynamics.attrib.items()}
        if mimic is not None:
            item["mimic"] = {"joint": mimic.get("joint"), "multiplier": float(mimic.get("multiplier", 1))}
        joints[joint.get("name")] = item
    return {
        "source": "third_party/turtlebot3-lime-isaac-sim/assets/urdf/turtlebot3_lime.urdf",
        "robot": root.get("name"),
        "links": links,
        "joints": joints,
    }


def load_facts():
    """The stored numbers. They equal `extract_facts()`; a test checks that."""
    return json.loads(FACTS.read_text())


def main():
    facts = extract_facts()
    FACTS.parent.mkdir(parents=True, exist_ok=True)
    FACTS.write_text(json.dumps(facts, indent=1) + "\n")
    moving = [n for n, j in facts["joints"].items() if j["type"] != "fixed"]
    mass = sum(link.get("mass", 0.0) for link in facts["links"].values())
    print(f"wrote {FACTS.relative_to(REPO)}: {len(facts['links'])} links, {len(facts['joints'])} joints, "
          f"{len(moving)} moving joints, {mass:.4f} kg")


if __name__ == "__main__":
    main()
