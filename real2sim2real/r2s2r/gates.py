"""Physical checks of one object before a robot may use it: a drop test and a two-jaw grip test.

The protocol and the thresholds follow InSpatio-R2S2R at 4a076bb (Apache-2.0), src/r2s2r/real2sim/qc/tabletop_fixture.py
and product_harness.md. The code here is our own. Differences: the object keeps the solver options and the time step
of its own scene (upstream: 480 Hz for every object), and the jaws close along the sides of the smallest rectangle
around the footprint, because a scanned object rarely lies along the world axes.

Drop:  the object falls 30 mm at 0, 7 and 15 degrees. It must come to rest within 4 s.
Grip:  two free jaws press with 8 N and with 14 N, then rise by 60 mm. The object must come along by friction.
"""
from __future__ import annotations

import copy
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

DROP_M, DROP_TILTS_DEG, DROP_S = 0.030, (0.0, 7.0, 15.0), 4.0
GRIP_FORCES_N = (8.0, 14.0)
GRIP_HEIGHTS = (0.25, 0.48, 0.75)          # fractions of the object height
REQUIRED_HEIGHT = 0.48                     # the target must pass here, along one side, with both forces
LIFT_M, LIFT_START_S, LIFT_RAMP_S, GRIP_S = 0.060, 0.68, 0.65, 920 / 480
JAW_FRICTION, JAW_MASS_KG, JAW_HALF_M = 0.65, 0.12, (0.004, 0.008, 0.010)
OPENING_M = 0.085                          # stroke of the gripper; a wider side cannot be gripped
LIMITS = {"drift_mm": 1.0, "speed_m_s": 0.01, "support_height_mm": 1.0, "load_ratio": (0.9, 1.1),
          "lift_mm": 50.0, "tilt_deg": 10.0}


# -- the fixture -------------------------------------------------------------------------------
def _vec(v) -> str:
    return " ".join(f"{float(x):.17g}" for x in np.ravel(v))


def fixture(scene_xml: Path, body: str) -> ET.Element:
    """The scene file with one object left, upright as in the scene, at the origin of an empty bench."""
    scene_xml = Path(scene_xml).resolve()
    root = ET.parse(scene_xml).getroot()
    comp, world, asset = root.find("compiler"), root.find("worldbody"), root.find("asset")
    keep = next((b for b in world.findall("body") if b.get("name") == body), None)
    if keep is None or keep.find("freejoint") is None:
        raise ValueError(f"{scene_xml}: no free body {body!r}")
    for child in list(world):
        if child is not keep:
            world.remove(child)
    used = {g.get(k) for g in keep.iter("geom") for k in ("mesh", "material")}
    used |= {m.get("texture") for m in asset.findall("material") if m.get("name") in used}
    for a in list(asset):
        if a.get("name") not in used:
            asset.remove(a)
        elif a.get("file"):
            base = comp.get("meshdir" if a.tag == "mesh" else "texturedir", "")
            a.set("file", str(scene_xml.parent / base / a.get("file")))
    for k in ("meshdir", "texturedir"):
        comp.attrib.pop(k, None)
    keep.set("pos", "0 0 0")
    ET.SubElement(world, "geom", name="bench", type="plane", size="1 1 .02", friction=".5 .001 .0002", condim="4")
    return root


def compile_fixture(root: ET.Element):
    import mujoco
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


def hull_points(m, body: int) -> np.ndarray:
    """Vertices of the collision meshes and boxes of `body`, in the body frame."""
    import mujoco
    pts = []
    for g in np.flatnonzero((m.geom_bodyid == body) & ((m.geom_contype | m.geom_conaffinity) != 0)):
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            v = (np.indices((2, 2, 2)).reshape(3, -1).T * 2 - 1) * m.geom_size[g]
        else:
            raise ValueError(f"geom {g}: only meshes and boxes are supported")
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        pts.append(v @ R.reshape(3, 3).T + m.geom_pos[g])
    if not pts:
        raise ValueError("the object has no collision geometry")
    return np.vstack(pts)


def _loads(m, d, body: int) -> dict[str, float]:
    """Sum of the normal contact forces on `body`, for each other geom by name (N)."""
    import mujoco
    out, w = {}, np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        a, b = int(c.geom1), int(c.geom2)
        if m.geom_bodyid[b] == body:
            a, b = b, a
        if m.geom_bodyid[a] != body or m.geom_bodyid[b] == body or c.efc_address < 0:
            continue
        mujoco.mj_contactForce(m, d, i, w)
        out[m.geom(b).name] = out.get(m.geom(b).name, 0.0) + max(0.0, float(w[0]))
    return out


# -- drop --------------------------------------------------------------------------------------
def drop(root: ET.Element, body: str, tilt_deg: float) -> dict:
    import mujoco
    m = compile_fixture(root)
    d = mujoco.MjData(m)
    b = m.body(body).id
    pts = hull_points(m, b)
    q = np.zeros(4)
    half = np.radians(tilt_deg) / 2
    mujoco.mju_mulQuat(q, np.array([np.cos(half), 0, np.sin(half), 0]), m.qpos0[3:7])
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, q)
    d.qpos[:3] = [0, 0, DROP_M - (pts @ R.reshape(3, 3).T)[:, 2].min()]
    d.qpos[3:7] = q
    n, hz = int(round(DROP_S / m.opt.timestep)), int(round(1 / m.opt.timestep))
    tail = np.empty((hz, 5))  # x, y, lowest point, speed, load on the bench: the last second
    for k in range(n):
        mujoco.mj_step(m, d)
        if k >= n - hz:
            low = d.xpos[b, 2] + (pts @ d.xmat[b].reshape(3, 3)[2]).min()
            tail[k - n + hz] = [*d.xpos[b, :2], low, np.linalg.norm(d.qvel[:3]), _loads(m, d, b).get("bench", 0.0)]
    r = {"tilt_deg": tilt_deg, "drift_mm": float(1000 * np.linalg.norm(tail[:, :2] - tail[0, :2], axis=1).max()),
         "peak_speed_m_s": float(tail[:, 3].max()), "support_height_mm": float(1000 * np.abs(tail[:, 2]).max()),
         "load_ratio": float(tail[:, 4].mean() / (m.body_subtreemass[b] * -m.opt.gravity[2])),
         "warnings": int(d.warning.number.sum())}
    lo, hi = LIMITS["load_ratio"]
    r["failed"] = [k for k, bad in (("drift", r["drift_mm"] > LIMITS["drift_mm"]),
                                    ("speed", r["peak_speed_m_s"] > LIMITS["speed_m_s"]),
                                    ("support_height", r["support_height_mm"] > LIMITS["support_height_mm"]),
                                    ("load", not lo <= r["load_ratio"] <= hi), ("warnings", r["warnings"] > 0)) if bad]
    r["passed"] = not r["failed"]
    return r


# -- grip --------------------------------------------------------------------------------------
def gauge(root: ET.Element, body: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Footprint centre (2,), its two side directions (2, 2), widths (2,), bottom and top of the resting object."""
    import mujoco

    from ..robots.tidybot import min_area_rect
    m = compile_fixture(root)
    R = np.zeros(9)
    mujoco.mju_quat2Mat(R, m.qpos0[3:7])
    p = hull_points(m, m.body(body).id) @ R.reshape(3, 3).T
    c, axes, half = min_area_rect(p[:, :2])
    return c, axes, 2 * half, float(p[:, 2].min()), float(p[:, 2].max())


def grip(root: ET.Element, body: str, axis: int, height: float, force_n: float,
         jaw_friction: float = JAW_FRICTION, object_friction: float | None = None, plan: tuple | None = None) -> dict:
    """Close two force-driven jaws along side `axis`, lift them by 60 mm, look at the last quarter second.

    plan: a gauge() result that sets the jaws in place of the gauge of this object, for a grip that was planned on
    another model of the same object. A jaw that starts inside the object then counts as a failure.
    """
    import mujoco
    own = gauge(root, body)
    c, axes, width, lo, hi = plan or own
    if width[axis] > OPENING_M:
        return {"axis": axis, "height": height, "force_N": force_n, "width_mm": float(1000 * width[axis]),
                "passed": False, "failed": ["wider_than_gripper"]}
    scene = copy.deepcopy(root)
    world = scene.find("worldbody")
    u = np.r_[axes[axis], 0.0]
    yaw = np.arctan2(u[1], u[0])
    for name, s in (("left", -1.0), ("right", 1.0)):
        pos = np.r_[c, height * (hi - lo) + 0.001] + s * (width[axis] / 2 + 0.008) * u
        jaw = ET.SubElement(world, "body", name=name, pos=_vec(pos), quat=_vec([np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]))
        ET.SubElement(jaw, "joint", name=name, type="slide", axis=_vec([-s, 0, 0]), damping="5", limited="true",
                      range=_vec([-0.006, 0.48 * width[axis]]))
        ET.SubElement(jaw, "joint", name=name + "_lift", type="slide", axis="0 0 1", damping="8")
        ET.SubElement(jaw, "inertial", pos="0 0 0", mass=str(JAW_MASS_KG), diaginertia="3e-5 3e-5 3e-5")
        ET.SubElement(jaw, "geom", name=name, type="box", size=_vec(JAW_HALF_M), condim="4",
                      friction=f"{jaw_friction} .001 .0002")
    m = compile_fixture(scene)
    d = mujoco.MjData(m)
    b = m.body(body).id
    solid = (m.geom_bodyid == b) & (m.geom_contype != 0)
    if object_friction is not None:
        m.geom_friction[solid, 0] = object_friction
    d.qpos[2] = 0.001 - own[3]
    if plan is not None:
        mujoco.mj_forward(m, d)
        jaws = {m.geom(n).id for n in ("left", "right")}
        if any(({int(k.geom1), int(k.geom2)} & jaws) and b in m.geom_bodyid[[k.geom1, k.geom2]] for k in d.contact[:d.ncon]):
            return {"axis": axis, "height": height, "force_N": force_n, "width_mm": float(1000 * width[axis]),
                    "passed": False, "failed": ["jaw_hits_object"]}
    close = [m.joint(j).dofadr[0] for j in ("left", "right")]
    lift = [m.joint(j + "_lift") for j in ("left", "right")]
    v, q = [j.dofadr[0] for j in lift], [j.qposadr[0] for j in lift]
    n, dt = int(round(GRIP_S / m.opt.timestep)), m.opt.timestep
    ref_step, hold_from = int(0.656 / dt), n - int(0.25 / dt)
    z0, up0, hold = None, None, []
    for k in range(n):
        t = k * dt
        d.qfrc_applied[close] = force_n * np.clip((t - 0.25) / 0.2, 0, 1)
        z = LIFT_M * np.clip((t - LIFT_START_S) / LIFT_RAMP_S, 0, 1)
        d.qfrc_applied[v] = 8000 * (z - d.qpos[q]) - 12 * d.qvel[v] - JAW_MASS_KG * m.opt.gravity[2]
        mujoco.mj_step(m, d)
        if k == ref_step:
            z0, up0 = float(d.xpos[b, 2]), d.xmat[b].reshape(3, 3).T @ [0, 0, 1.0]
        if k >= hold_from:
            f = _loads(m, d, b)
            tilt = np.degrees(np.arccos(np.clip((d.xmat[b].reshape(3, 3) @ up0)[2], -1, 1)))
            hold.append([d.xpos[b, 2] - z0, tilt, f.get("left", 0.0), f.get("right", 0.0), f.get("bench", 0.0)])
    h = np.array(hold)
    r = {"axis": axis, "height": height, "force_N": force_n, "width_mm": float(1000 * width[axis]),
         "lift_mm": float(1000 * h[:, 0].min()), "tilt_deg": float(h[:, 1].max()),
         "jaw_N_min": float(h[:, 2:4].min()), "warnings": int(d.warning.number.sum()),
         "pair_friction": float(max(m.geom("left").friction[0], m.geom_friction[solid, 0].max())),  # equal priority: the larger one counts
         "weight_N": float(m.body_subtreemass[b] * -m.opt.gravity[2])}
    r["failed"] = [k for k, bad in (("lift", r["lift_mm"] <= LIMITS["lift_mm"]), ("tilt", r["tilt_deg"] >= LIMITS["tilt_deg"]),
                                    ("one_jaw_only", r["jaw_N_min"] <= 1e-6), ("still_on_bench", h[:, 4].max() > 1e-6),
                                    ("warnings", r["warnings"] > 0)) if bad]
    r["passed"] = not r["failed"]
    return r


def qualify_object(scene_xml: Path, body: str, required: bool) -> dict:
    """All trials of one object. Status PASS or REWORK; the grip counts only for an object that the robot must pick."""
    root = fixture(scene_xml, body)
    drops = [drop(root, body, t) for t in DROP_TILTS_DEG]
    grips = [grip(root, body, a, h, f) for a in (0, 1) for h in GRIP_HEIGHTS for f in GRIP_FORCES_N]
    ok_axes = [a for a in (0, 1) if all(g["passed"] for g in grips if g["axis"] == a and g["height"] == REQUIRED_HEIGHT)]
    failed = [f"drop_{d['tilt_deg']:g}deg:{'+'.join(d['failed'])}" for d in drops if not d["passed"]]
    if required and not ok_axes:
        failed.append("grip:no side holds at both forces")
    return {"body": body, "grip_required": required, "status": "REWORK" if failed else "PASS", "failed": failed,
            "grip_axes": ok_axes, "grips_passed": sum(g["passed"] for g in grips), "grips": grips, "drops": drops}
