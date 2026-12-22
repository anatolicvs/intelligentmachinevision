"""Parallel grasp preview in a second physics engine (Metamorphysics, arXiv 2612.29337, section III-C).

The paper takes one snapshot of the cell, runs the policy in many simulated copies under perception noise, and
only then moves the arm. This module does the same for a scripted grasp: it copies the gripper, the table and the
movable objects of a MuJoCo state into Metamorphysics (PyPI "metamorphysics", CPU or CUDA), once for each pair of
grasp candidate and noise draw, and replays the palm motion of the candidate in all copies at the same time.

What the copy holds: the convex parts, masses, inertias and frictions of the objects and of the gripper.
What it leaves out: the arm. The palm follows the commanded path exactly, as a body of PALM_KG whose state is
set before each step. (The hinge rows of the engine ignore the velocity of a body of mass 0: a finger on a
fixed palm would lag behind it.)
Each finger is a dynamic body on a hinge with a torque limit,
without the gear that couples the fingers of the robot. Nothing holds the object except contact friction.

Friction: MuJoCo takes the friction of the geom with the higher priority (the finger), Metamorphysics takes the
product of both bodies. The objects therefore get coefficient 1 and the table and fingers their MuJoCo value.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

DT = 0.004           # s, collision detection step
SUBSTEPS = 8         # soft-contact substeps for each step (paper, section IV-A)
PALM_KG = 1000.0     # against fingers of about 0.1 kg
JOINT_HZ = 480.0     # hinge stiffness: the default 60 Hz lets a finger give way 19 mm under the grip force
GAIN = 0.5           # share of the angle error that a finger servo removes in one step
MAX_HULL_POINTS = 26 # larger hulls keep only the support points of this many directions
TORQUE_NM = 3.5      # for each finger: in the robot one 7 N m actuator drives both through a gear
LIFT_OK_M = 0.03     # the success rule of demos.openarm_pick
HOLD_RADIUS_M = 0.06


@dataclass
class Noise:
    """Standard deviations of the pose estimate, and the half range of the friction and mass factors."""
    xy_m: float = 0.005
    yaw_rad: float = 0.05
    friction: float = 0.3
    mass: float = 0.3


@dataclass
class Part:
    """One rigid body: convex vertex sets in its centre-of-mass frame, start pose, mass properties, friction."""
    name: str
    hulls: list[np.ndarray]
    pos: np.ndarray
    quat: np.ndarray             # x, y, z, w
    mass: float
    inertia: np.ndarray
    friction: float


@dataclass
class Snapshot:
    """The state that all copies start from."""
    target: Part
    others: list[Part]
    table: Part
    palm: Part                   # pose is relative to nothing: the path gives it
    fingers: list[Part]          # poses in the palm frame, fingers open
    hinge_palm: list[np.ndarray]     # hinge point in the palm frame
    hinge_finger: list[np.ndarray]   # hinge point in the finger frame
    axis_palm: list[np.ndarray]      # hinge axis in the palm frame, positive = closing
    axis_finger: list[np.ndarray]
    grip_in_palm: np.ndarray
    extra: dict = field(default_factory=dict)


@dataclass
class Path:
    """Commanded palm motion of one candidate: poses at the times t, and the finger closing angle."""
    t: np.ndarray                # (T,)
    pos: np.ndarray              # (T, 3)
    quat: np.ndarray             # (T, 4) x, y, z, w
    close: np.ndarray            # (T,) rad from open


def quat_mul(a, b):
    ax, ay, az, aw = np.moveaxis(np.asarray(a, float), -1, 0)
    bx, by, bz, bw = np.moveaxis(np.asarray(b, float), -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def quat_rot(q, v):
    q, v = np.asarray(q, float), np.asarray(v, float)
    u, w = q[..., :3], q[..., 3:]
    c = np.cross(u, v)
    return v + 2 * (w * c + np.cross(u, c))


def quat_conj(q):
    return np.asarray(q, float) * np.array([-1.0, -1.0, -1.0, 1.0])


def thin(points: np.ndarray, n: int = MAX_HULL_POINTS) -> np.ndarray:
    """The extreme points of a hull along n even directions (Fibonacci sphere) and the six axes."""
    points = np.asarray(points, float)
    if len(points) <= n:
        return points
    k = np.arange(n) + 0.5
    phi, ct = np.pi * (1 + 5 ** 0.5) * k, 1 - 2 * k / n
    st = np.sqrt(1 - ct ** 2)
    dirs = np.r_[np.c_[st * np.cos(phi), st * np.sin(phi), ct], np.eye(3), -np.eye(3)]
    return points[np.unique(np.argmax(points @ dirs.T, axis=0))]


def resample(path: Path, times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Palm position, orientation and closing angle at `times` (normalised linear interpolation of quaternions)."""
    k = np.clip(np.searchsorted(path.t, times, side="right") - 1, 0, len(path.t) - 2)
    s = np.clip((times - path.t[k]) / (path.t[k + 1] - path.t[k]), 0, 1)[:, None]
    q0, q1 = path.quat[k], path.quat[k + 1]
    q1 = np.where((q0 * q1).sum(1, keepdims=True) < 0, -q1, q1)
    q = q0 + s * (q1 - q0)
    return (path.pos[k] + s * (path.pos[k + 1] - path.pos[k]), q / np.linalg.norm(q, axis=1, keepdims=True),
            path.close[k] + s[:, 0] * (path.close[k + 1] - path.close[k]))


def draw_noise(n: int, noise: Noise, seed: int) -> dict[str, np.ndarray]:
    """n draws, the same for every candidate (common random numbers: candidates differ by the grasp only).
    Draw 0 has no noise."""
    rng = np.random.default_rng(seed)
    out = {"xy": rng.normal(0, noise.xy_m, (n, 2)), "yaw": rng.normal(0, noise.yaw_rad, n),
           "friction": rng.uniform(1 - noise.friction, 1 + noise.friction, n),
           "mass": rng.uniform(1 - noise.mass, 1 + noise.mass, n)}
    out["xy"][0], out["yaw"][0], out["friction"][0], out["mass"][0] = 0, 0, 1, 1
    return out


def preview(snap: Snapshot, paths: list[Path], draws: int = 8, noise: Noise | None = None, seed: int = 0,
            device="cpu", torque_nm: float = TORQUE_NM, record: bool = False) -> dict:
    """Run len(paths) x draws copies and return per candidate the success rate and how far the neighbours moved."""
    import metamorphysics as mmp
    nz = draw_noise(draws, noise or Noise(), seed)
    n_c, n_w = len(paths), len(paths) * draws
    objs = [snap.target, *snap.others]
    per = len(objs) + 1 + len(snap.fingers)             # objects, palm, fingers
    w = mmp.World(device=device, max_bodies=n_w * per + 8, max_pairs_per_body=128,
                  max_mesh_vertices=65536, max_mesh_triangles=131072)
    w.set_solver("pgs")
    w.set_inertia_model("shape")
    w.set_gravity([0, 0, -9.81])
    w.set_pgs(substeps=SUBSTEPS, linear_slop=0.0002, contact_hertz=120, contact_damping_ratio=3,
              friction_anchors=True, joint_hertz=JOINT_HZ)

    def shape(part: Part) -> int:
        ids = [w.register_convex_hull_shape(np.asarray(h, np.float32).ravel().tolist()) for h in map(thin, part.hulls)]
        return ids[0] if len(ids) == 1 else w.register_compound_shape([(i, (0, 0, 0), (0, 0, 0, 1)) for i in ids])

    ids = {p.name: shape(p) for p in (*objs, snap.table, snap.palm, *snap.fingers)}
    times = np.arange(0, max(p.t[-1] for p in paths) + DT / 2, DT)
    track = [resample(p, times) for p in paths]
    world_of, hinges, sign = [], [], []
    for c in range(n_c):
        p0, q0 = track[c][0][0], track[c][1][0]
        for k in range(draws):
            wid = c * draws + k
            yq = np.array([0, 0, np.sin(nz["yaw"][k] / 2), np.cos(nz["yaw"][k] / 2)])
            for i, o in enumerate(objs):
                mass, fr, pos, quat = o.mass, 1.0, o.pos.copy(), o.quat
                if i == 0:
                    mass, fr = mass * nz["mass"][k], nz["friction"][k]
                    pos[:2] += nz["xy"][k]
                    quat = quat_mul(yq, quat)
                w.add_body(float(mass), pos.tolist(), quat.tolist(), ids[o.name], friction=float(fr),
                           local_inertia=(o.inertia * mass / o.mass).tolist())
                world_of.append(wid)
            palm = w.add_body(PALM_KG, p0.tolist(), q0.tolist(), ids[snap.palm.name],
                              friction=float(snap.palm.friction))
            world_of.append(wid)
            for f, part in enumerate(snap.fingers):
                pos = p0 + quat_rot(q0, part.pos)
                b = w.add_body(part.mass, pos.tolist(), quat_mul(q0, part.quat).tolist(), ids[part.name],
                               friction=float(part.friction), local_inertia=part.inertia.tolist())
                world_of.append(wid)
                hinges.append((palm, b, f))
    table = w.add_body(0.0, snap.table.pos.tolist(), snap.table.quat.tolist(), ids[snap.table.name],
                       friction=float(snap.table.friction))
    world_of.append(-1)
    nb = len(world_of)
    # filters: 1 objects, 2 gripper, 4 table. The gripper parts do not collide with each other.
    kind = np.tile([1] * len(objs) + [2] * (per - len(objs)), n_w)
    contype = np.r_[kind, 4].astype(np.int32)
    w.set_body_collision_filters(contype, np.where(contype == 2, 1 | 4, 7).astype(np.int32))
    w.set_body_worlds(np.array(world_of, np.int32))
    uids = [w.create_hinge_constraint(a, b, snap.hinge_palm[f].tolist(), snap.hinge_finger[f].tolist(),
                                      snap.axis_palm[f].tolist(), snap.axis_finger[f].tolist()) for a, b, f in hinges]
    w.set_hinge_motors(uids, [0.0] * len(uids), [0.0] * len(uids), position_gain=GAIN, max_torque=torque_nm)
    w.finalize()
    w.set_solver_groups_from_worlds()
    first = np.arange(n_w) * per
    palms = first + len(objs)
    cand = np.repeat(np.arange(n_c), draws)
    P = np.stack([t[0] for t in track], 1)[:, cand]      # (steps, worlds, 3)
    Q = np.stack([t[1] for t in track], 1)[:, cand]
    A = np.stack([t[2] for t in track], 1)[:, cand]
    log = []
    s0 = w.get_body_states()[:nb].copy()
    for i in range(len(times) - 1):
        dq = quat_mul(Q[i + 1], quat_conj(Q[i]))
        dq = np.where(dq[:, 3:] < 0, -dq, dq)
        st = w.get_body_states()
        st[palms, 0:3], st[palms, 3:7] = P[i], Q[i]
        st[palms, 7:10], st[palms, 10:13] = (P[i + 1] - P[i]) / DT, 2 * dq[:, :3] / DT
        w.set_body_states(st)
        if i == 0 or not np.array_equal(A[i + 1], A[i]):
            w.set_hinge_motors(uids, np.repeat(A[i + 1], len(snap.fingers)).tolist(), [0.0] * len(uids),
                               position_gain=GAIN, max_torque=torque_nm)
        w.step(DT)
        if record and i % 10 == 0:
            log.append(w.get_body_states()[:nb].copy())
    st = w.get_body_states()[:nb]
    if not np.isfinite(st).all():
        raise RuntimeError("the preview diverged")
    tgt = st[first, :3]
    grip = P[-1] + quat_rot(Q[-1], np.broadcast_to(snap.grip_in_palm, P[-1].shape))
    lift = tgt[:, 2] - s0[first, 2]
    dist = np.linalg.norm(tgt - grip, axis=1)
    moved = np.max([np.linalg.norm(st[first + j, :3] - s0[first + j, :3], axis=1) for j in range(1, len(objs))]
                   or [np.zeros(n_w)], axis=0)
    # hinge check: the finger pivot must still sit on the palm
    gap = max(float(np.linalg.norm(P[-1][a // per] + quat_rot(Q[-1][a // per], snap.hinge_palm[f])
                                   - st[b, :3] - quat_rot(st[b, 3:7], snap.hinge_finger[f]))) for a, b, f in hinges)
    ok = (lift >= LIFT_OK_M) & (dist <= HOLD_RADIUS_M)   # neighbours do not enter the rule, only the choice
    shape2 = (n_c, draws)
    out = {"success": ok.reshape(shape2), "lift_m": lift.reshape(shape2), "grip_distance_m": dist.reshape(shape2),
           "neighbour_moved_m": moved.reshape(shape2), "hinge_gap_m": gap, "copies": n_w, "bodies": nb,
           "steps": len(times) - 1, "device": str(device), "table_body": table}
    if record:
        out["log"] = np.array(log)
        out["per"] = per
    return out


def choose(result: dict) -> int:
    """The candidate with the highest success rate over the draws; ties: least neighbour motion, then the first."""
    rate = result["success"].mean(1)
    moved = np.round(result["neighbour_moved_m"].mean(1), 3)
    return int(np.lexsort((np.arange(len(rate)), moved, -rate))[0])
