"""Export stage: MuJoCo scene, URDF files with a scene layout, and the settle report.

Output names follow the Proxima-1 export: simulation_mujoco/scene.xml, simulation_urdf/<id>.urdf
with scene_layout.json, sim_report.json. Movable bodies get a free joint, convex collision parts,
mass and friction from the physics stage, and the inertia of their parts at uniform density. Support and Fixed bodies are static.
An object with the optional instances.json field "texture" (a PNG for the UVs of its OBJ) gets a
MuJoCo texture and material, and a URDF visual material.

Contact settings for grasps by friction alone: elliptic friction cones and condim 4 (torsional
friction), as in Recova scenes. impratio 10 works against slip; two Recova scenes use 20.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

from ..core.bundle import SceneBundle

SETTLE_SECONDS = 5.0       # Proxima-1: 5 s headless settle check
MAX_SHIFT_M = 0.005
MAX_TURN_DEG = 3.0
MAX_START_PENETRATION_M = 0.002


def _load(scene: Path) -> tuple[dict, dict, dict, Path]:
    sb = SceneBundle(scene)
    adir = sb.stage_dir("assets")
    inst = json.loads((adir / "instances.json").read_text())
    props = {o["id"]: o for o in json.loads((sb.stage_dir("physics") / "objects_properties.json").read_text())["objects"]}
    roles = {o["id"]: o for o in json.loads((sb.stage_dir("curate") / "sim_curation.json").read_text())["objects"]}
    return inst, props, roles, adir


def _inertia(parts: list[Path], mass: float) -> tuple[np.ndarray, np.ndarray]:
    """Centre of mass and full inertia (about the centre of mass, body axes) for uniform density."""
    import trimesh
    mesh = trimesh.util.concatenate([trimesh.load(p, force="mesh") for p in parts])
    vol = mesh.volume
    if not mesh.is_watertight or vol <= 0:
        mesh = mesh.convex_hull
        vol = mesh.volume
    mesh.density = mass / vol
    return np.asarray(mesh.center_mass), np.asarray(mesh.moment_inertia)


def _fmt(v) -> str:
    return " ".join(f"{x:.6g}" for x in np.ravel(v))


def build_mjcf(inst: dict, props: dict, roles: dict, adir: Path, mesh_prefix: str = "meshes") -> tuple[str, list[str]]:
    """MJCF text and the list of mesh files it needs (paths relative to the assets folder)."""
    assets, bodies, files = [], [], []

    def mesh(name: str, rel: str, extra: str = "") -> str:
        files.append(rel)
        assets.append(f'<mesh name={quoteattr(name)} file={quoteattr(rel)}{extra}/>')
        return name

    statics = []
    bg = inst.get("background")
    if bg:
        mesh("background_visual", bg["mesh"])
        statics.append('<geom name="background_visual" type="mesh" mesh="background_visual" class="visual" rgba=".7 .7 .7 1"/>')
        for k, rel in enumerate(bg.get("collision", [])):
            mesh(f"background_c{k:02d}", rel)
            statics.append(f'<geom name="background_c{k:02d}" type="mesh" mesh="background_c{k:02d}" class="collision"/>')
    for o in inst["objects"]:
        oid = o["id"]
        role = roles.get(oid, {}).get("sim_role", "Excluded")
        if role == "Excluded":
            continue
        p = props.get(oid, {})
        rgba = _fmt(o.get("rgba") or [0.8, 0.8, 0.8, 1])
        mu = _fmt(p.get("friction", [0.8, 0.005, 0.0001]))
        tex = o.get("texture")
        if tex:  # optional texture: OBJ with UVs plus one PNG; an open visual surface needs shell inertia
            mesh(f"{oid}_visual", o["mesh"], ' inertia="shell"')
            files.append(tex)
            assets.append(f'<texture name="{oid}_tex" type="2d" file={quoteattr(tex)}/>')
            assets.append(f'<material name="{oid}_mat" texture="{oid}_tex"/>')
            look = f'material="{oid}_mat"'
        else:
            mesh(f"{oid}_visual", o["mesh"])
            look = f'rgba="{rgba}"'
        geoms = [f'<geom name="{oid}_visual" type="mesh" mesh="{oid}_visual" class="visual" {look}/>']
        for k, rel in enumerate(o["collision"]):
            mesh(f"{oid}_c{k:02d}", rel)
            geoms.append(f'<geom name="{oid}_c{k:02d}" type="mesh" mesh="{oid}_c{k:02d}" class="collision" friction="{mu}"/>')
        pos, quat = _fmt(o["position"]), _fmt(o.get("quaternion_wxyz", [1, 0, 0, 0]))
        if role == "Movable":
            com, I = _inertia([adir / r for r in o["collision"]], p["mass_kg"])
            inertial = (f'<inertial pos="{_fmt(com)}" mass="{p["mass_kg"]:.6g}" '
                        f'fullinertia="{_fmt([I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2]])}"/>')
            bodies.append(f'<body name="{oid}" pos="{pos}" quat="{quat}"><freejoint name="{oid}_free"/>'
                          f'{inertial}{"".join(geoms)}</body>')
        else:  # Support and Fixed: static bodies
            bodies.append(f'<body name="{oid}" pos="{pos}" quat="{quat}">{"".join(geoms)}</body>')
    xml = f"""<mujoco model="real2sim2real_scene">
  <compiler meshdir="{mesh_prefix}" texturedir="{mesh_prefix}" angle="radian" inertiafromgeom="auto"/>
  <option timestep="0.002" cone="elliptic" impratio="10" gravity="0 0 -9.81"/>
  <visual><headlight ambient=".4 .4 .4" diffuse=".6 .6 .6"/></visual>
  <default>
    <default class="visual"><geom contype="0" conaffinity="0" group="2" mass="0"/></default>
    <default class="collision"><geom group="3" condim="4" mass="0" solref="0.004 1" rgba=".2 .6 .9 .3"/></default>
  </default>
  <asset>
    {chr(10).join('    ' + a for a in assets).strip()}
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" diffuse=".7 .7 .7"/>
    <geom name="floor" type="plane" size="0 0 0.05" class="collision" rgba="0 0 0 0"/>
    {''.join(statics)}
    {chr(10).join('    ' + b for b in bodies).strip()}
  </worldbody>
</mujoco>
"""
    return xml, files


def settle(xml_path: Path, seconds: float = SETTLE_SECONDS) -> dict:
    """Start penetration, then shift and turn of each free body after `seconds` under gravity."""
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml_path))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    pen = {}
    for c in d.contact[: d.ncon]:
        for g in (c.geom1, c.geom2):
            b = m.body(m.geom_bodyid[g]).name
            pen[b] = min(pen.get(b, 0.0), float(c.dist))
    free = [j for j in range(m.njnt) if int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)]
    p0 = {j: d.xpos[m.jnt_bodyid[j]].copy() for j in free}
    q0 = {j: d.xquat[m.jnt_bodyid[j]].copy() for j in free}
    mujoco.mj_step(m, d, int(round(seconds / m.opt.timestep)))
    rows = []
    for j in free:
        b = m.jnt_bodyid[j]
        name = m.body(b).name
        shift = float(np.linalg.norm(d.xpos[b] - p0[j]))
        turn = float(np.degrees(2 * np.arccos(min(1.0, abs(float(d.xquat[b] @ q0[j]))))))
        start_pen = -pen.get(name, 0.0)
        moved = np.abs(d.xpos[b] - p0[j])
        rows.append({"body": name, "shift_m": shift, "turn_deg": turn, "start_penetration_m": start_pen,
                     "sideways_m": float(np.hypot(moved[0], moved[1])), "height_change_m": float(moved[2]),
                     "stable": bool(shift < MAX_SHIFT_M and turn < MAX_TURN_DEG and start_pen < MAX_START_PENETRATION_M)})
    return {"seconds": seconds, "timestep": float(m.opt.timestep), "bodies": rows,
            "all_stable": all(r["stable"] for r in rows),
            "thresholds": {"shift_m": MAX_SHIFT_M, "turn_deg": MAX_TURN_DEG, "start_penetration_m": MAX_START_PENETRATION_M}}


def _urdf(oid: str, o: dict, p: dict, role: str, adir: Path) -> str:
    mu = p.get("friction", [0.8])[0]
    col = "".join(f'<collision><geometry><mesh filename="meshes/{Path(r).name}"/></geometry></collision>'
                  for r in o["collision"])
    if role == "Movable":
        com, I = _inertia([adir / r for r in o["collision"]], p["mass_kg"])
        inertial = (f'<inertial><origin xyz="{_fmt(com)}"/><mass value="{p["mass_kg"]:.6g}"/>'
                    f'<inertia ixx="{I[0, 0]:.6g}" iyy="{I[1, 1]:.6g}" izz="{I[2, 2]:.6g}" '
                    f'ixy="{I[0, 1]:.6g}" ixz="{I[0, 2]:.6g}" iyz="{I[1, 2]:.6g}"/></inertial>')
    else:
        inertial = '<inertial><mass value="0"/><inertia ixx="0" iyy="0" izz="0" ixy="0" ixz="0" iyz="0"/></inertial>'
    mat = (f'<material name="{oid}_mat"><texture filename="meshes/{Path(o["texture"]).name}"/></material>'
           if o.get("texture") else "")
    return (f'<?xml version="1.0"?>\n<robot name="{oid}"><link name="{oid}">{inertial}'
            f'<visual><geometry><mesh filename="meshes/{Path(o["mesh"]).name}"/></geometry>{mat}</visual>{col}'
            f'<contact><lateral_friction value="{mu:.4g}"/></contact></link></robot>\n')


def mujoco_urdf(scene: Path, out: Path, params: dict) -> dict:
    inst, props, roles, adir = _load(scene)
    out = Path(out)
    mj = out / "simulation_mujoco"
    xml, files = build_mjcf(inst, props, roles, adir)
    for rel in files:
        dst = mj / "meshes" / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(adir / rel, dst)
    (mj / "scene.xml").write_text(xml)
    report = settle(mj / "scene.xml", params.get("settle_seconds", SETTLE_SECONDS))
    (out / "sim_report.json").write_text(json.dumps(report, indent=1) + "\n")
    # URDF per object and the room layout.
    ud = out / "simulation_urdf"
    (ud / "meshes").mkdir(parents=True, exist_ok=True)
    layout = []
    for o in inst["objects"]:
        role = roles.get(o["id"], {}).get("sim_role", "Excluded")
        if role == "Excluded":
            continue
        for rel in [o["mesh"], *o["collision"], *([o["texture"]] if o.get("texture") else [])]:
            shutil.copy2(adir / rel, ud / "meshes" / Path(rel).name)
        (ud / f"{o['id']}.urdf").write_text(_urdf(o["id"], o, props.get(o["id"], {}), role, adir))
        w, x, y, z = o.get("quaternion_wxyz", [1, 0, 0, 0])
        layout.append({"id": o["id"], "urdf": f"{o['id']}.urdf", "position": o["position"],
                       "orientation_xyzw": [x, y, z, w], "sim_role": role, "static": role != "Movable"})
    (ud / "scene_layout.json").write_text(json.dumps({"objects": layout, "up": "+z", "units": "m"}, indent=1) + "\n")
    for name in ("instances.json",):
        shutil.copy2(adir / name, out / name)
    sb = SceneBundle(scene)
    for stage, fname in (("physics", "objects_properties.json"), ("curate", "sim_curation.json")):
        shutil.copy2(sb.stage_dir(stage) / fname, out / fname)
    return {"bodies": len(report["bodies"]), "all_stable": report["all_stable"],
            "max_shift_m": max((r["shift_m"] for r in report["bodies"]), default=0.0)}
