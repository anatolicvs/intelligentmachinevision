"""Lesson 05, URDF to USD: our solution (ours). The functions match exercise.py one to one.

Ex 1  local_frames, frame_gap      one joint frame, written in the frame of each body
Ex 2  usd_joint, mass_spec         a URDF joint and a URDF inertial as USD Physics values
Ex 3  audit                        two Newton models of one robot, compared by name

NumPy and the rotation helpers of helpers.py only. The tests use pxr, Newton's URDF importer, Newton's USD
importer and SciPy as the oracles.
"""

from __future__ import annotations

import math

import numpy as np

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
UNLIMITED = 1e9          # Newton stores "no limit" as +-1e10 (URDF) or +-inf (USD): treat both as no limit


# ---------------------------------------------------------------- Ex 1: one frame written twice
def local_frames(body0: dict, body1: dict, joint: dict) -> tuple:
    """Ex 1: (local_pos0, local_rot0, local_pos1, local_rot1) of a joint frame given in the world."""
    out = []
    for body in (body0, body1):
        r = helpers.quat_to_matrix(body["rot"])
        pos = (r.T @ (np.asarray(joint["pos"], float) - np.asarray(body["pos"], float))) / np.asarray(body["scale"],
                                                                                                     float)
        rot = helpers.quat_mul(helpers.quat_conj(body["rot"]), joint["rot"])
        out += [pos, rot / np.linalg.norm(rot)]
    return tuple(out)


def frame_gap(body0: dict, body1: dict, frames: tuple) -> tuple[float, float]:
    """Ex 1: (angle in degrees, distance in metres) between the world frames that the two bodies give."""
    world = []
    for body, pos, rot in ((body0, frames[0], frames[1]), (body1, frames[2], frames[3])):
        r = helpers.quat_to_matrix(body["rot"])
        p = np.asarray(body["pos"], float) + r @ (np.asarray(body["scale"], float) * np.asarray(pos, float))
        q = helpers.quat_mul(body["rot"], rot)
        world.append((p, q / np.linalg.norm(q)))
    dot = min(1.0, abs(float(np.dot(world[0][1], world[1][1]))))
    return math.degrees(2.0 * math.acos(dot)), float(np.linalg.norm(world[0][0] - world[1][0]))


# ---------------------------------------------------------------- Ex 2: a URDF joint as USD values
def _align_x_to(axis) -> np.ndarray:
    """The shortest rotation that turns the X axis into `axis` (w, x, y, z)."""
    a = np.asarray(axis, dtype=float)
    a = a / np.linalg.norm(a)
    x = np.array([1.0, 0.0, 0.0])
    c = float(np.dot(x, a))
    if c > 1.0 - 1e-12:
        return IDENTITY.copy()
    if c < -1.0 + 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])            # 180 degrees about Z
    v = np.cross(x, a)
    return helpers.quat_from_axis_angle(v, math.acos(c))


def usd_joint(joint: dict) -> dict:
    """Ex 2: the USD Physics values of one parsed URDF joint (see exercise.py for the keys)."""
    kind = joint["type"]
    if kind not in ("revolute", "continuous", "prismatic", "fixed"):
        raise ValueError(f"joint {joint['name']}: type {kind!r} has no single USD joint")
    origin = helpers.quat_from_rpy(joint["rpy"])
    align = IDENTITY.copy() if kind == "fixed" else _align_x_to(joint["axis"])
    spec = {"type": "fixed" if kind == "fixed" else ("prismatic" if kind == "prismatic" else "revolute"),
            "axis": "X", "local_pos0": np.asarray(joint["xyz"], float), "local_rot0": helpers.quat_mul(origin, align),
            "local_pos1": np.zeros(3), "local_rot1": align, "lower": None, "upper": None, "mimic": None}
    if kind in ("revolute", "prismatic") and joint["limit"] is not None:
        scale = 180.0 / math.pi if kind == "revolute" else 1.0
        spec["lower"] = joint["limit"]["lower"] * scale
        spec["upper"] = joint["limit"]["upper"] * scale
    if joint["mimic"] is not None and kind != "fixed":
        spec["mimic"] = {"joint": joint["mimic"]["joint"], "gearing": -joint["mimic"]["multiplier"],
                         "offset": -joint["mimic"]["offset"]}
    return spec


def mass_spec(inertial: dict) -> dict:
    """Ex 2: mass, center of mass, principal moments and principal axes (w, x, y, z) of a URDF inertial."""
    r = helpers.quat_to_matrix(helpers.quat_from_rpy(inertial["rpy"]))
    tensor = r @ np.asarray(inertial["inertia"], float) @ r.T          # about the center of mass, link axes
    moments, axes = np.linalg.eigh(tensor)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1.0
    return {"mass": float(inertial["mass"]), "com": np.asarray(inertial["xyz"], float), "diagonal": moments,
            "principal_axes": helpers.quat_from_matrix(axes)}


# ---------------------------------------------------------------- Ex 3: the audit
def _limit(v: float) -> float:
    return math.inf if v >= UNLIMITED else (-math.inf if v <= -UNLIMITED else v)


def audit(ref: dict, other: dict, poses_ref: list[dict], poses_other: list[dict], tol: float = 1e-6) -> list[dict]:
    """Ex 3: compare two model tables (helpers.model_table) and body positions at the same joint values."""
    rows = []

    def row(check: str, ok: bool, worst: float) -> None:
        rows.append({"check": check, "ok": bool(ok), "worst": float(worst)})

    rb, ob = ref["bodies"], other["bodies"]
    row("bodies", set(rb) == set(ob), len(set(rb) ^ set(ob)))
    row("degrees of freedom", ref["dof"] == other["dof"], abs(ref["dof"] - other["dof"]))
    row("collision shapes", ref["colliders"] == other["colliders"], abs(ref["colliders"] - other["colliders"]))
    common = sorted(set(ref["joints"]) & set(other["joints"]))
    types = [n for n in common if ref["joints"][n]["type"] != other["joints"][n]["type"]
             or ref["joints"][n]["dof"] != other["joints"][n]["dof"]]
    missing = [n for n in ref["joints"] if n not in other["joints"] and ref["joints"][n]["type"] not in ("free",)]
    row("joint types", not types and not missing, len(types) + len(missing))
    worst = 0.0
    for n in common:
        a, b = ref["joints"][n], other["joints"][n]
        for x, y in zip(a["lower"] + a["upper"], b["lower"] + b["upper"]):
            x, y = _limit(x), _limit(y)
            if math.isinf(x) or math.isinf(y):
                worst = max(worst, 0.0 if x == y else math.inf)
            else:
                worst = max(worst, abs(x - y))
    row("joint limits", worst <= tol, worst)
    shared = sorted(set(rb) & set(ob))
    mass = max([abs(rb[n]["mass"] - ob[n]["mass"]) / max(rb[n]["mass"], 1e-12) for n in shared] or [0.0])
    row("masses", mass <= tol, mass)
    inertia = max([float(np.max(np.abs(rb[n]["inertia"] - ob[n]["inertia"]))) / max(float(np.max(np.abs(
        rb[n]["inertia"]))), 1e-12) for n in shared] or [0.0])
    row("inertias", inertia <= tol, inertia)
    gap, turn = 0.0, 0.0
    for pa, pb in zip(poses_ref, poses_other):
        for n in shared:
            a, b = np.asarray(pa[n], float), np.asarray(pb[n], float)
            gap = max(gap, float(np.linalg.norm(a[:3] - b[:3])))
            qa = np.array([a[6], a[3], a[4], a[5]])                   # Newton stores x, y, z, w
            qb = np.array([b[6], b[3], b[4], b[5]])
            rel = helpers.quat_mul(helpers.quat_conj(qa), qb)
            turn = max(turn, 2.0 * math.atan2(float(np.linalg.norm(rel[1:])), abs(float(rel[0]))))
    row("body positions", gap <= tol, gap)
    row("body rotations", turn <= tol, turn)
    mimic = 0.0
    for n in common:
        a, b = ref["joints"][n]["mimic"], other["joints"][n]["mimic"]
        if (a is None) != (b is None) or (a is not None and a[0] != b[0]):
            mimic = math.inf
        elif a is not None:
            mimic = max(mimic, abs(a[1] - b[1]), abs(a[2] - b[2]))
    row("mimic", mimic <= tol, mimic)
    return rows
