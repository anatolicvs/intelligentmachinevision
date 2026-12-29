"""Grasp candidates of the OpenArm pick and the snapshot for the parallel preview (core/mmp_preview.py).

A candidate is one approach: how far the hand turns around the object (azimuth), how much it tilts, and how high
it grips. Each one must pass the same inverse kinematics as the default plan. The default plan of
robots/openarm.solve_pick, if it exists, is candidate 0, so the preview can also decide to keep it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..core import mmp_preview as V
from . import openarm as O

AZIMUTHS_DEG = (0.0, 10.0, -10.0, 20.0, -20.0, 35.0, -35.0)
TILTS_DEG = (0.0, 15.0, 30.0, 45.0, 60.0, 75.0)
HEIGHTS_M = (0.0, 0.015, 0.03)
BACK_M, LIFT_M = 0.10, 0.10
PHASES = (("above", 1.5), ("down", 1.0), ("settle", 0.3), ("close", 0.8), ("lift", 1.5), ("hold", 1.0))


@dataclass
class Candidate:
    azimuth_deg: float | None    # None: the default plan
    tilt_deg: float
    height_m: float
    qs: tuple                    # q_pre, q_grasp, q_lift

    def key(self) -> list:
        return [self.azimuth_deg, self.tilt_deg, self.height_m]


def candidates(ik, xy, z: float, radial) -> list[Candidate]:
    """All approaches that the arm reaches. Candidate 0 is the default plan, if it exists."""
    out = []
    first = O.solve_pick(ik, xy, z, radial, BACK_M, LIFT_M)
    if first is not None:
        out.append(Candidate(None, first[0], 0.0, tuple(first[1])))
    base = np.arctan2(radial[1], radial[0])
    for az in AZIMUTHS_DEG:
        a = base + np.radians(az)
        for tilt in TILTS_DEG:
            R = O.grasp_frame(np.array([np.cos(a), np.sin(a)]), np.radians(tilt))
            for dz in HEIGHTS_M:
                grasp = np.r_[np.asarray(xy, float)[:2], z + dz]
                qs = _solve(ik, R, grasp)
                if qs is not None:
                    out.append(Candidate(az, tilt, dz, qs))
    return out


def _solve(ik, R, grasp):
    for start in O.SEEDS:
        q, qs = start, []
        for pos in (grasp - BACK_M * R[:, 2], grasp, grasp + [0.0, 0.0, LIFT_M]):
            q, ok = ik.solve(pos, R, q, rest=O.REST)
            if not ok:
                break
            qs.append(q)
        if len(qs) == 3:
            return tuple(qs)
    return None


def _xyzw(q_wxyz) -> np.ndarray:
    return np.roll(np.asarray(q_wxyz, float), -1)


def _part(m, d, body: int, friction: float | None = None) -> V.Part:
    """Collision hulls of one body in its inertial frame."""
    import mujoco
    R, p = d.ximat[body].reshape(3, 3), d.xipos[body]
    hulls, fr = [], 0.0
    for g in np.flatnonzero(m.geom_bodyid == body):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        fr = max(fr, float(m.geom_friction[g, 0]))
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            k = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]].astype(float)
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            v = np.array(np.meshgrid(*[(-s, s) for s in m.geom_size[g]])).reshape(3, -1).T
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            a = np.linspace(0, 2 * np.pi, 32, endpoint=False)
            r, h = m.geom_size[g, 0], m.geom_size[g, 1]
            ring = np.c_[r * np.cos(a), r * np.sin(a)]
            v = np.r_[np.c_[ring, np.full(32, h)], np.c_[ring, np.full(32, -h)]]
        else:
            raise ValueError(f"geom type {int(m.geom_type[g])} of body {m.body(body).name} has no hull here")
        hulls.append((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g] - p) @ R)
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, d.ximat[body])
    return V.Part(m.body(body).name, hulls, p.copy(), _xyzw(q), float(m.body_mass[body]),
                  m.body_inertia[body].copy(), fr if friction is None else friction)


def snapshot(m, d, task: dict) -> V.Snapshot:
    """Copy the objects, the table and the working gripper out of a MuJoCo state. The state is not changed."""
    import mujoco
    side = task["arm"]
    d1 = mujoco.MjData(m)
    d1.qpos[:] = d.qpos
    fingers = [m.body(O.name(f"openarm_{side}_ee_{f}_finger")).id for f in ("inner", "outer")]
    for b in fingers:  # exactly open: the angle zero of the hinge motors
        d1.qpos[m.jnt_qposadr[m.body_jntadr[b]]] = O.FINGER_OPEN[side]
    mujoco.mj_forward(m, d1)
    palm_id = m.body(O.name(O.EE_BODY[side])).id
    palm = _part(m, d1, palm_id)
    Rp = d1.ximat[palm_id].reshape(3, 3)
    parts, hp, hf, ap, af = [], [], [], [], []
    closing = -np.sign(O.FINGER_OPEN[side])
    for b in fingers:
        part = _part(m, d1, b)
        j = m.body_jntadr[b]
        anchor, axis, Rf = d1.xanchor[j], closing * d1.xaxis[j], d1.ximat[b].reshape(3, 3)
        hp.append(Rp.T @ (anchor - palm.pos))
        hf.append(Rf.T @ (anchor - part.pos))
        ap.append(Rp.T @ axis)
        af.append(Rf.T @ axis)
        part.quat = V.quat_mul(V.quat_conj(palm.quat), part.quat)
        part.pos = Rp.T @ (part.pos - palm.pos)
        parts.append(part)
    grip = Rp.T @ (d1.site(O.name(f"{side}_grip_site")).xpos - palm.pos)
    names = [task["target"], *[n for n in task["movable"] if n != task["target"]]]
    objs = [_part(m, d1, m.body(n).id) for n in names]
    return V.Snapshot(objs[0], objs[1:], _part(m, d1, m.body(task["support"]).id), palm, parts, hp, hf, ap, af, grip)


def palm_path(m, d, side: str, q_ready, qs, rate_hz: float = 50.0) -> V.Path:
    """Forward kinematics of the commanded joint path: the palm poses and the closing angle of one candidate."""
    import mujoco
    ik = O.ArmIK(m, side, d.qpos.copy())
    d1 = mujoco.MjData(m)
    d1.qpos[:] = d.qpos
    palm = m.body(O.name(O.EE_BODY[side])).id
    span = abs(O.FINGER_SQUEEZE[side] - O.FINGER_OPEN[side])
    q_pre, q_grasp, q_lift = qs
    legs = {"above": (q_ready, q_pre), "down": (q_pre, q_grasp), "settle": (q_grasp, q_grasp),
            "close": (q_grasp, q_grasp), "lift": (q_grasp, q_lift), "hold": (q_lift, q_lift)}
    t, pos, quat, close, now, angle = [], [], [], [], 0.0, 0.0
    for phase, secs in PHASES:
        n = max(1, int(round(secs * rate_hz)))
        for k in range(1 if t else 0, n + 1):
            s = k / n
            d1.qpos[ik.qadr] = (1 - s) * np.asarray(legs[phase][0]) + s * np.asarray(legs[phase][1])
            mujoco.mj_kinematics(m, d1)
            mujoco.mj_comPos(m, d1)
            q = np.zeros(4)
            mujoco.mju_mat2Quat(q, d1.ximat[palm])
            if phase == "close":
                angle = s * span
            t.append(now + s * secs)
            pos.append(d1.xipos[palm].copy())
            quat.append(_xyzw(q))
            close.append(angle)
        now += secs
    return V.Path(np.array(t), np.array(pos), np.array(quat), np.array(close))
