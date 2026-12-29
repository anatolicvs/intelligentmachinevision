"""Pack the robot scenes for the browser: a physics model, display meshes and the motor commands of the scripts.

One folder per scene:
    physics.mjb.gz   the MuJoCo model without its display geoms (their mass stays), read by MuJoCo WebAssembly
    meshes.bin.gz    vertices, normals, texture coordinates and triangles of the display geoms
    *.jpg            textures of the scanned objects
    layouts.bin.gz   for each layout: the start pose and the motor commands every 50 ms, float64
    scene.json       tables for the three files, geom ids for friction, and the success rule

The script plans with the pose of the object, so its commands are recorded here, once for each layout. Between two
samples the commands are straight lines, exactly as the lesson code sends them. The page runs the physics itself.
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import mujoco
import numpy as np

from ..core import audit as A
from ..plugins import robot_openarm as P
from ..robots import openarm as O
from ..robots import tidybot as T
from . import runner as R

SAMPLE_S = 0.05
FIRST_SEED = 1000


def physics_model(xml: Path):
    """The same bodies, joints, motors and collision geoms; geoms that never collide are dropped."""
    spec = mujoco.MjSpec.from_file(str(xml))
    spec.compiler.discardvisual = True
    return spec.compile()


def record(name: str, seed: int) -> dict:
    """Run the script in one layout and keep the start pose and the command of each sample time."""
    log: dict = {"ctrl": []}
    guarded = A.GuardedSim

    class Tape(guarded):
        def step(self, ctrl):
            if not log["ctrl"]:
                log["qpos"], log["dt"] = self.d.qpos.copy(), float(self.m.opt.timestep)
            log["ctrl"].append(np.array(ctrl, float))
            super().step(ctrl)

    A.GuardedSim = Tape
    try:
        result = R.simulate(name, seed, R.SCENES[name].friction)
    finally:
        A.GuardedSim = guarded
    every = int(round(SAMPLE_S / log["dt"]))
    ctrl = np.array(log["ctrl"])
    knots = np.vstack([ctrl[:1], ctrl[every - 1::every]])
    if (len(ctrl) % every) != 0:
        raise ValueError("the episode does not end on a sample time")
    k = np.arange(1, len(ctrl) + 1) / every
    lo = np.minimum(k.astype(int), len(knots) - 2)
    error = np.abs(knots[lo] + (knots[lo + 1] - knots[lo]) * (k - lo)[:, None] - ctrl).max()
    if error > 1e-6:
        raise ValueError(f"the commands are not straight between samples (error {error:.2g})")
    return {"seed": seed, "qpos": log["qpos"], "knots": knots,
            "script_success": bool(result["success"])}


def replay(m, rule: dict, layout: dict, friction: float) -> bool:
    """The page's episode in native MuJoCo: the reference for the WebAssembly test."""
    m.geom_friction[rule["pads"], 0] = np.array(rule["pad_friction"]) * friction
    d = mujoco.MjData(m)
    d.qpos[:] = layout["qpos"]
    mujoco.mj_forward(m, d)
    start = float(d.xipos[rule["target"]][2])
    every, knots = rule["every"], layout["knots"].astype(float)
    for a, b in zip(knots[:-1], knots[1:], strict=True):
        for i in range(1, every + 1):
            d.ctrl[:] = a + (b - a) * (i / every)
            mujoco.mj_step(m, d)
    return judge(m, d, rule, start)


def _touching(m, d, body: int) -> set[int]:
    out = set()
    for c in d.contact[:d.ncon]:
        b1, b2 = int(m.geom_bodyid[c.geom1]), int(m.geom_bodyid[c.geom2])
        if body in (b1, b2):
            out.add(b2 if b1 == body else b1)
    return out


def judge(m, d, rule: dict, start: float) -> bool:
    """The success rule of the lesson code, from the numbers in scene.json. web/sim.js holds the same rule."""
    body = rule["target"]
    touch = _touching(m, d, body)
    if rule["kind"] == "lift":
        grip = d.site_xpos[rule["grip_site"]]
        return bool(d.xipos[body][2] - start >= rule["lift_m"] and touch and touch <= set(rule["fingers"])
                    and np.linalg.norm(d.xipos[body] - grip) <= rule["hold_radius_m"])

    def centre(o):
        return d.xpos[o["body"]] + d.xmat[o["body"]].reshape(3, 3) @ np.array(o["offset"])

    c, top = centre(rule["object"]), rule["table"]
    up = (d.xmat[body].reshape(3, 3) @ np.array(rule["object"]["up"]))[2]
    resting = (np.linalg.norm(d.cvel[body][3:]) < 0.02 and abs(c[2] - rule["object"]["height"] / 2 - top["z"]) < 0.01
               and abs(up) > np.cos(np.radians(15.0)))

    def on_table(p):
        local = np.array(top["axes"]) @ (p[:2] - np.array(top["center"]))
        return bool(np.all(np.abs(local) <= np.array(top["half"])) and p[2] > top["z"])

    return bool(np.linalg.norm(c[:2] - np.array(rule["goal"]["center"])) <= rule["goal"]["radius"] and resting
                and not touch & set(rule["robot"]) and all(on_table(centre(o)) for o in rule["others"]))


def rule_of(name: str, m) -> dict:
    """Body and geom ids of the physics model and the thresholds of the success rule."""
    scene, folder = R.SCENES[name], R.scene_dir(R.SCENES[name])
    task = json.loads((folder / "task.json").read_text())
    prefix = T.PREFIX if scene.robot == "tidybot" else O.PREFIX
    rule = {"target": int(m.body(task["target"]).id), "dt": float(m.opt.timestep),
            "every": int(round(SAMPLE_S / m.opt.timestep)),
            "robot": [b for b in range(m.nbody) if m.body(b).name.startswith(prefix)]}
    if scene.robot == "openarm":
        side = task["arm"]
        pads = P.hand_geoms(m, side)
        return {**rule, "kind": "lift", "pads": pads, "pad_friction": [1.0] * len(pads), "lift_m": P.LIFT_OK_M,
                "hold_radius_m": P.HOLD_RADIUS_M, "grip_site": int(m.site(O.name(f"{side}_grip_site")).id),
                "fingers": [b for b in range(m.nbody) if m.body(b).name.startswith(O.name(f"openarm_{side}_ee_"))]}
    env, t = R.ENVS[name], T.Task.from_json(task)

    def obj(n):
        a = env.m.jnt_qposadr[env.m.body(n).jntadr[0]]
        return {"body": int(m.body(n).id), "offset": env._center_offset(n).tolist(), "height": float(env.fp0[n].height),
                "up": (T.quat2mat(env._q0[a + 3:a + 7]).T @ np.array([0, 0, 1.0])).tolist()}

    return {**rule, "kind": "place", "pads": [int(m.geom(T.PREFIX + p).id) for p in T.PADS],
            "pad_friction": [f / scene.friction for f in R.PAD_OWN], "object": obj(t.target),
            "others": [obj(n) for n in t.others], "goal": {"center": t.goal_center.tolist(), "radius": t.goal_radius},
            "table": {"z": float(t.top.z), "center": t.top.center.tolist(), "axes": np.array(t.top.axes).tolist(),
                      "half": np.array(t.top.half).tolist()}}


def display(full, m, out: Path) -> dict:
    """Write the display geoms. Each mesh is stored once; positions are 16 bit within the mesh box."""
    packed, meshes, geoms, textures = bytearray(), {}, [], {}

    def put(a) -> list[int]:
        while len(packed) % 4:
            packed.append(0)
        start = len(packed)
        packed.extend(a.tobytes())
        return [start, int(a.size)]

    for g in range(full.ngeom):
        if full.geom_group[g] > 2 or full.geom_rgba[g][3] == 0:
            continue
        kind, mat = int(full.geom_type[g]), int(full.geom_matid[g])
        rgba = full.mat_rgba[mat] if mat >= 0 and np.allclose(full.geom_rgba[g], 0.5) | np.allclose(
            full.geom_rgba[g], [0.5, 0.5, 0.5, 1]) else full.geom_rgba[g]
        item = {"body": int(m.body(full.body(full.geom_bodyid[g]).name).id) if full.geom_bodyid[g] else 0, "type": kind,
                "pos": full.geom_pos[g].round(6).tolist(), "quat": full.geom_quat[g].round(6).tolist(),
                "size": full.geom_size[g].round(6).tolist(), "rgba": np.round(rgba, 3).tolist()}
        tex = int(max(full.mat_texid[mat])) if mat >= 0 else -1
        if kind == mujoco.mjtGeom.mjGEOM_MESH:
            k = int(full.geom_dataid[g])
            if k not in meshes:
                va, fa, fn = full.mesh_vertadr[k], full.mesh_faceadr[k], full.mesh_facenum[k]
                na, ta = full.mesh_normaladr[k], full.mesh_texcoordadr[k]
                f = slice(fa, fa + fn)
                corner = np.stack([full.mesh_face[f], full.mesh_facenormal[f],
                                   full.mesh_facetexcoord[f] if ta >= 0 else np.zeros((fn, 3), int)], -1).reshape(-1, 3)
                uniq, index = np.unique(corner, axis=0, return_inverse=True)
                v, n = full.mesh_vert[va + uniq[:, 0]], full.mesh_normal[na + uniq[:, 1]]
                lo, span = v.min(0), np.maximum(v.max(0) - v.min(0), 1e-9)
                entry = {"lo": lo.tolist(), "span": span.tolist(),
                         "v": put(np.round((v - lo) / span * 65535).astype(np.uint16)),
                         "n": put(np.round(n * 127).astype(np.int8)), "i": put(index.astype(np.uint32))}
                if ta >= 0:
                    entry["t"] = put(full.mesh_texcoord[ta + uniq[:, 2]].astype(np.float32))
                meshes[k] = entry
            item["mesh"] = k
            if tex >= 0 and "t" in meshes[k]:
                if tex not in textures:
                    from PIL import Image
                    w, h, c = full.tex_width[tex], full.tex_height[tex], full.tex_nchannel[tex]
                    a = full.tex_adr[tex]
                    image = Image.fromarray(full.tex_data[a:a + w * h * c].reshape(h, w, c)[..., :3])
                    textures[tex] = f"texture{tex}.jpg"
                    image.resize((1024, 1024)).save(out / textures[tex], quality=88)
                item["texture"], item["rgba"] = textures[tex], [1, 1, 1, 1]
        geoms.append(item)
    (out / "meshes.bin.gz").write_bytes(gzip.compress(bytes(packed), 9, mtime=0))
    return {"meshes": meshes, "geoms": geoms}


def camera(name: str) -> dict:
    """Start view of the page: around the table, from the side that shows the hand."""
    scene, folder = R.SCENES[name], R.scene_dir(R.SCENES[name])
    task = json.loads((folder / "task.json").read_text())
    if scene.robot == "tidybot":
        e = task["cameras"]["exterior"]
        return {"position": e["pos"], "target": e["look_at"]}
    m = mujoco.MjModel.from_xml_path(str(folder / task["scene_xml"]))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    look = d.body(task["target"]).xpos + [0, 0, 0.05]
    yaw = float(task["pedestal"]["yaw"]) + np.radians(110.0 if task["arm"] == "left" else -110.0)
    back = np.array([np.cos(yaw), np.sin(yaw), -0.45])
    return {"position": (look - 1.25 * back).tolist(), "target": look.tolist()}


def pack(name: str, out: Path, layouts: int) -> dict:
    """Write one scene folder; returns the layouts and the rule for the tests."""
    out.mkdir(parents=True, exist_ok=True)
    folder = R.scene_dir(R.SCENES[name])
    xml = folder / json.loads((folder / "task.json").read_text())["scene_xml"]
    m, full = physics_model(xml), mujoco.MjModel.from_xml_path(str(xml))
    runs = [record(name, FIRST_SEED + i) for i in range(layouts)]
    rule = rule_of(name, m)
    mujoco.mj_saveModel(m, str(out / "physics.mjb"), None)
    (out / "physics.mjb.gz").write_bytes(gzip.compress((out / "physics.mjb").read_bytes(), 9, mtime=0))
    (out / "physics.mjb").unlink()
    table, packed = [], bytearray()
    for r in runs:
        table.append({"seed": r["seed"], "qpos": len(packed) // 8, "knots": len(packed) // 8 + m.nq, "samples": len(r["knots"])})
        packed.extend(r["qpos"].tobytes() + r["knots"].tobytes())
    (out / "layouts.bin.gz").write_bytes(gzip.compress(bytes(packed), 9, mtime=0))
    (out / "scene.json").write_text(json.dumps({
        "name": name, "friction": R.SCENES[name].friction, "nq": m.nq, "nu": m.nu, "rule": rule, "layouts": table,
        "camera": camera(name), **display(full, m, out)}))
    return {"model": m, "rule": rule, "runs": runs}
