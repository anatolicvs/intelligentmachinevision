"""Oracle plugins for the synthetic tabletop: the exact assets, physics and roles from the truth.

They give the upper-bound row of each comparison ("truth assets") and let the export, settle,
robot and policy stages be tested without any reconstruction error.

Assets layout (also written by the real asset plugins):

    instances.json                 objects[]: id, name, label, mesh, collision[], position, quaternion_wxyz
    objects/<id>.obj               visual mesh in the body frame (origin at the body position)
    collision/<id>_NN.obj          convex parts in the body frame
    background.obj                 room mesh in the world frame (Fixed)
"""
from __future__ import annotations

import json
from pathlib import Path

from ..core.bundle import SceneBundle

DENSITY_HINT = "mass from the truth, density = mass / mesh volume"


def _truth(scene: Path) -> dict:
    p = Path(scene) / "truth" / "truth.json"
    if not p.exists():
        raise FileNotFoundError("oracle plugins need a synthetic capture (truth/truth.json)")
    return json.loads(p.read_text())


def _primitive_mesh(shape: str, size: list[float]):
    import trimesh
    if shape == "cylinder":
        return trimesh.creation.cylinder(radius=size[0], height=2 * size[1], sections=48)
    if shape == "box":
        return trimesh.creation.box(extents=[2 * s for s in size])
    if shape == "sphere":
        return trimesh.creation.icosphere(subdivisions=3, radius=size[0])
    raise ValueError(f"no mesh for shape {shape!r}")


def _table_parts(o: dict):
    """Table top and four legs, in the table body frame (origin on the floor under the centre)."""
    import trimesh
    hx, hy, hz = o["size"]
    top = o["top_height_m"]
    parts = [trimesh.creation.box(extents=[2 * hx, 2 * hy, 2 * hz]).apply_translation([0, 0, top - hz])]
    leg_h = top - 2 * hz
    for sx, sy in [(1, 1), (1, -1), (-1, 1), (-1, -1)]:
        parts.append(trimesh.creation.box(extents=[0.05, 0.05, leg_h]).apply_translation(
            [sx * (hx - 0.05), sy * (hy - 0.05), leg_h / 2]))
    return parts


def assets_truth(scene: Path, out: Path, params: dict) -> dict:
    import trimesh
    truth = _truth(scene)
    out = Path(out)
    (out / "objects").mkdir(parents=True, exist_ok=True)
    (out / "collision").mkdir(exist_ok=True)
    objs = []
    for o in truth["objects"]:
        if o["name"] == "room":
            continue
        oid = o["name"]
        if o["shape"] == "table":
            parts = _table_parts(o)
            visual = trimesh.util.concatenate(parts)
        else:
            parts = [_primitive_mesh(o["shape"], o["size"])]
            visual = parts[0]
        visual.export(out / "objects" / f"{oid}.obj")
        coll = []
        for k, part in enumerate(parts):
            name = f"collision/{oid}_{k:02d}.obj"
            part.export(out / name)
            coll.append(name)
        objs.append({"id": oid, "name": oid, "label": oid.replace("_", " "), "mesh": f"objects/{oid}.obj",
                     "collision": coll, "position": o["position"],
                     "quaternion_wxyz": o.get("quaternion_wxyz", [1, 0, 0, 0]),
                     "volume_m3": float(sum(p.volume for p in parts)), "rgba": o.get("rgba"), "source": "truth"})
    room_parts = _room_parts()
    trimesh.util.concatenate(room_parts).export(out / "background.obj")
    bg_coll = []
    for k, part in enumerate(room_parts):
        name = f"collision/background_{k:02d}.obj"
        part.export(out / name)
        bg_coll.append(name)
    (out / "instances.json").write_text(json.dumps({"schema": "imv.instances.v1", "objects": objs,
                                                    "background": {"mesh": "background.obj", "collision": bg_coll}},
                                                   indent=1) + "\n")
    return {"objects": len(objs)}


def _room_parts():
    """Floor slab and four walls of the synthetic room (fixtures/tabletop.py), in the world frame."""
    import trimesh
    parts = [trimesh.creation.box(extents=[6, 6, 0.1]).apply_translation([0, 0, -0.05])]
    for pos, ext in [([0, 2.5, 1.3], [6, 0.04, 2.6]), ([0, -2.5, 1.3], [6, 0.04, 2.6]),
                     ([2.5, 0, 1.3], [0.04, 6, 2.6]), ([-2.5, 0, 1.3], [0.04, 6, 2.6])]:
        parts.append(trimesh.creation.box(extents=ext).apply_translation(pos))
    return parts


def physics_truth(scene: Path, out: Path, params: dict) -> dict:
    truth = _truth(scene)
    inst = json.loads((SceneBundle(scene).stage_dir("assets") / "instances.json").read_text())
    vol = {o["id"]: o["volume_m3"] for o in inst["objects"]}
    rows = []
    for o in truth["objects"]:
        if o["name"] not in vol:
            continue
        mass = o.get("mass_kg", 20.0)  # the table is Support: its mass does not move it
        rows.append({"id": o["name"], "material": "truth", "mass_kg": mass,
                     "density_kg_m3": mass / vol[o["name"]], "friction": [o.get("friction", 0.8), 0.005, 0.0001],
                     "source": DENSITY_HINT if "mass_kg" in o else "no mass in the truth: 20 kg by hand"})
    (Path(out) / "objects_properties.json").write_text(json.dumps({"schema": "imv.objects_properties.v1",
                                                                   "objects": rows}, indent=1) + "\n")
    return {"objects": len(rows)}


def curate_truth(scene: Path, out: Path, params: dict) -> dict:
    truth = _truth(scene)
    rows = [{"id": o["name"], "sim_role": o["sim_role"], "task_role": o["task_role"], "rationale": "truth"}
            for o in truth["objects"] if o["name"] != "room"]
    (Path(out) / "sim_curation.json").write_text(json.dumps({"schema": "imv.sim_curation.v1", "objects": rows,
                                                             "background": {"sim_role": "Fixed"}}, indent=1) + "\n")
    return {"movable": sum(r["sim_role"] == "Movable" for r in rows), "targets": sum(r["task_role"] == "target" for r in rows)}
