"""Clear the table: a scanned kitchen becomes a place where a robot works.

A splat is a picture. It shows a table, but a robot arm would pass through it. This file makes the furniture solid,
adds glasses and a shelf, and lets TidyBot carry the glasses from the table to the shelf, one by one.

    python -m real2sim2real.tidy_up map  SPLAT --out DIR                                      # where are the tables?
    python -m real2sim2real.tidy_up run  SPLAT --out DIR --table X,Y --shelf X,Y,DEG          # 20 random layouts
    python -m real2sim2real.tidy_up film SPLAT --out DIR --table X,Y --shelf X,Y,DEG --eye X,Y,Z --at X,Y,Z

SPLAT is a .ply of this pipeline (+z up), or a decoded .spz (.npz, camera frame, use --up=-y). Units are metres.
X and Y are read from DIR/map.png. The robot knows where the glasses are; it does not look for them.
"""
from __future__ import annotations

import argparse
import heapq
import json
import shutil
import time
from pathlib import Path

import numpy as np

from .core import audit as A
from .robots import tidybot as T

CELL = 0.05                                        # edge of a solid cell
GLASS_R, GLASS_H, GLASS_KG = 0.033, 0.12, 0.22     # a plain tumbler
BOARD = 0.80                                       # height of the shelf board that takes the glasses
SLOTS = (-0.27, -0.09, 0.09, 0.27)                 # places on that board
STAND = T.BASE_RADIUS_M + 0.04                     # from the table edge to the middle of the base


# -- 1. from 3D Gaussians to solid things -----------------------------------------------------------
def load(file) -> dict:
    """The arrays of a splat, as stored: solidity before the sigmoid, size before the exponential."""
    if str(file).endswith(".npz"):
        z = np.load(file)
        return {k: z[k] for k in ("means", "quats", "scales", "opacities", "sh0", "shN")}
    from .plugins.splat_depth import load_ply
    return load_ply(file)


def points(z: dict, up: str = "+z") -> tuple[np.ndarray, np.ndarray]:
    """Centres of the opaque Gaussians with the floor at z = 0 and the walls along x and y; and the 4x4 matrix that brings the file there."""
    level = np.array({"+z": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "-y": [[1, 0, 0], [0, 0, 1], [0, -1, 0]]}[up], float)
    X, solid = z["means"], z["opacities"] > 0
    P = X @ level.T
    h, e = np.histogram(P[solid, 2], bins=np.arange(-4, 4, 0.01))
    floor = e[h.argmax()] + 0.005
    # Gaussians on a wall are flat discs: their thin axis is the direction of the wall. Four directions fold into one angle
    q, size = z["quats"][solid], z["scales"][solid]
    thin = size.argmin(1)
    w, x, y, v = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    R = np.stack([1 - 2 * (y * y + v * v), 2 * (x * y - w * v), 2 * (x * v + w * y), 2 * (x * y + w * v), 1 - 2 * (x * x + v * v), 2 * (y * v - w * x),
                  2 * (x * v - w * y), 2 * (y * v + w * x), 1 - 2 * (x * x + y * y)], 1).reshape(-1, 3, 3)
    nrm = np.take_along_axis(R, thin[:, None, None].repeat(3, 1), 2)[:, :, 0] @ level.T
    s3 = np.sort(np.exp(size), 1)
    k = (np.abs(nrm[:, 2]) < .1) & (s3[:, 0] < .2 * s3[:, 1])
    ang, weight = np.arctan2(nrm[k, 1], nrm[k, 0]), s3[k, 1] * s3[k, 2]
    fold = np.degrees(ang) % 90
    h, e = np.histogram(fold, bins=np.arange(0, 90.5, .5), weights=weight)
    h = h + np.roll(h, 1) + np.roll(h, -1)
    a = np.radians(e[h.argmax()] + .25)                      # the direction that most wall area shares
    d = np.angle(np.exp(4j * (ang - a))) / 4
    near = np.abs(d) < np.radians(1.5)
    a += np.average(d[near], weights=weight[near])
    M = np.eye(4)
    M[:3, :3] = T.rot_z(a).T @ level
    M[2, 3] = -floor
    return X[solid] @ M[:3, :3].T + M[:3, 3], M


def flat_tops(P, lo=0.6, hi=1.1, min_area=0.3):
    """Tables: heights with many points, split into connected patches. Returns centre, half size and height of each."""
    from scipy import ndimage
    out = []
    h, e = np.histogram(P[:, 2], bins=np.arange(lo, hi, 0.01))
    for i in np.argsort(-h)[:12]:
        z = e[i] + 0.005
        k = np.abs(P[:, 2] - z) < 0.012
        org = P[:, :2].min(0)
        ij = ((P[k, :2] - org) / 0.03).astype(int)
        g = np.zeros(ij.max(0) + 3, int)
        np.add.at(g, (ij[:, 0], ij[:, 1]), 1)
        lab, n = ndimage.label(ndimage.binary_opening(ndimage.binary_closing(g > 0, iterations=2), iterations=3))
        for j in range(1, n + 1):
            c = np.argwhere(lab == j)
            a, b = c.min(0), c.max(0) + 1
            fill = len(c) / np.prod(b - a)
            size = (b - a) * 0.03
            if np.prod(size) > min_area and fill > 0.8:
                q = P[k][(lab[ij[:, 0], ij[:, 1]] == j)]
                lo2, hi2 = np.percentile(q[:, :2], [0.5, 99.5], axis=0)
                t = {"center": (lo2 + hi2) / 2, "half": (hi2 - lo2) / 2, "z": float(np.median(q[:, 2])), "n": len(q)}
                if not any(np.linalg.norm(t["center"] - o["center"]) < 0.3 for o in out):
                    out.append(t)
    return out


def align_to(P, M, t):
    """Turn the frame about +z until table T lies along the axes: the turn with the smallest box around its top."""
    k = (np.abs(P[:, 2] - t["z"]) < .02) & (np.abs(P[:, :2] - t["center"]) < t["half"] + .1).all(1)
    q = P[k, :2]
    def box(a):
        r = q @ T.rot_z(a)[:2, :2]
        return np.percentile(r, [1, 99], axis=0)
    a = min(np.radians(np.arange(-10, 10, .1)), key=lambda a: np.prod(np.diff(box(a), axis=0)))
    R = np.eye(4); R[:3, :3] = T.rot_z(a).T
    lo, hi = box(a)
    top = {"center": (lo + hi) / 2, "half": (hi - lo) / 2, "z": t["z"]}
    return (P @ R[:3, :3].T).astype(np.float32), R @ M, top


def boxes(P, lo, hi, min_points=4):
    """The solid cells of a region, merged into few boxes: (centre, half size) rows."""
    n = np.ceil((np.array(hi) - lo) / CELL).astype(int)
    k = ((P > lo) & (P < hi)).all(1)
    g = np.zeros(n, int)
    np.add.at(g, tuple(((P[k] - lo) / CELL).astype(int).T), 1)
    g = g >= min_points
    out = []
    while g.any():
        i = np.argwhere(g)[0]
        j = i + 1
        for ax in (2, 0, 1):
            while j[ax] < n[ax]:
                s = [slice(i[a], j[a]) for a in range(3)]
                s[ax] = slice(j[ax], j[ax] + 1)
                if not g[tuple(s)].all():
                    break
                j[ax] += 1
        g[tuple(slice(i[a], j[a]) for a in range(3))] = False
        out.append(np.r_[lo + (i + j) / 2 * CELL, (j - i) / 2 * CELL])
    return np.array(out)


class Floor:
    """Where the round base can stand, and the way between two places. Solid: anything between ankle and shoulder height."""

    def __init__(self, P, lo, hi, extra=()):
        from scipy import ndimage
        self.lo, self.c = np.array(lo, float), 0.04
        n = np.ceil((np.array(hi) - lo) / self.c).astype(int)
        k = (P[:, 2] > 0.06) & (P[:, 2] < 1.3) & ((P[:, :2] > lo) & (P[:, :2] < hi)).all(1)
        count = np.zeros(n, int)
        np.add.at(count, tuple(((P[k, :2] - lo) / self.c).astype(int).T), 1)
        self.solid = count >= 6
        for a, b in extra:
            i, j = np.maximum(self.cell(a), 0), np.maximum(np.array(self.cell(b)) + 1, 0)
            self.solid[i[0]:j[0], i[1]:j[1]] = True
        framed = np.pad(self.solid, 1, constant_values=True)               # outside the map nobody drives
        self.room = ndimage.distance_transform_edt(~framed)[1:-1, 1:-1] * self.c
        self.free = self.room > T.BASE_RADIUS_M + 0.03

    def cell(self, p) -> tuple:
        return tuple(np.floor((np.asarray(p, float)[:2] - self.lo) / self.c).astype(int))

    def place(self, cell) -> np.ndarray:
        return self.lo + (np.asarray(cell) + 0.5) * self.c

    def space(self, p) -> float:
        """Metres from P to the next solid thing; 0 outside the map."""
        i = self.cell(p)
        return float(self.room[i]) if all(0 <= a < n for a, n in zip(i, self.room.shape)) else 0.0

    def stands(self, p) -> bool:
        return self.space(p) > T.BASE_RADIUS_M + 0.03

    def path(self, a, b) -> np.ndarray:
        """A* search. Cells close to furniture cost more, so the way keeps to the middle of the aisle."""
        a, b = self.cell(a), self.cell(b)
        if not (self.free[a] and self.free[b]):
            raise RuntimeError("the base cannot stand at the start or at the goal")
        best, came, todo = {a: 0.0}, {}, [(0.0, a)]
        while todo:
            u = heapq.heappop(todo)[1]
            if u == b:
                break
            for step in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                v = (u[0] + step[0], u[1] + step[1])
                if 0 <= v[0] < self.free.shape[0] and 0 <= v[1] < self.free.shape[1] and self.free[v]:
                    cost = best[u] + np.hypot(*step) * (1 + 0.15 / max(self.room[v] - 0.25, 0.05))
                    if cost < best.get(v, np.inf):
                        best[v], came[v] = cost, u
                        heapq.heappush(todo, (cost + np.hypot(v[0] - b[0], v[1] - b[1]), v))
        else:
            raise RuntimeError("no way through the room")
        way = [b]
        while way[-1] != a:
            way.append(came[way[-1]])
        way = self.place(way[::-1])
        for _ in range(30):                                                # round the corners
            way[1:-1] = 0.5 * way[1:-1] + 0.25 * (way[:-2] + way[2:])
        return way


# -- 2. the place of work ------------------------------------------------------------------------
class Place:
    """One table and one shelf in a scanned room. The frame is turned so that the robot works at the +x end of the table."""

    def __init__(self, splat, table_xy, shelf_xy, shelf_deg, up="+z"):
        P, M = points(load(splat), up)
        tops = flat_tops(P)
        if not tops:
            raise RuntimeError("no table found between 0.6 m and 1.1 m")
        t = min(tops, key=lambda t: np.linalg.norm(t["center"] - table_xy))
        if np.linalg.norm(t["center"] - table_xy) > 0.8:
            raise RuntimeError(f"no table near {table_xy}; found {[t['center'].round(1).tolist() for t in tops]}")
        P, N, t = align_to(P, M, t)
        on = (np.abs(P[:, :2] - t["center"]) < t["half"] - 0.1).all(1) & (np.abs(P[:, 2] - t["z"]) < 0.05)
        t["z"] = float(np.percentile(P[on, 2], 90))
        # the top becomes one exact box; what stands on it stays solid
        rest = P[~((np.abs(P[:, :2] - t["center"]) < t["half"] + 0.02).all(1) & (np.abs(P[:, 2] - t["z"]) < 0.05))]
        to = N @ np.linalg.inv(M)                                          # map frame -> table frame
        best = None
        for quarter in range(4):
            Q = T.rot_z(-quarter * np.pi / 2)
            c, h = Q[:2, :2] @ t["center"], np.abs(Q[:2, :2] @ t["half"])
            shelf = (Q @ to[:3, :3] @ [*shelf_xy, 0] + Q @ [*to[:2, 3], 0])[:2]
            turn = np.arctan2(*(Q @ to[:3, :3] @ T.rot_z(np.radians(shelf_deg)))[[1, 0], 0])
            R = T.rot_z(turn)[:2, :2]
            corners = np.array([shelf + R @ [x, y] for x in (-0.42, 0.42) for y in (-0.14, 0.15)])
            lo = np.minimum(c - h, corners.min(0)) - 1.8
            hi = np.maximum(c + h, corners.max(0)) + 1.8
            floor = Floor(rest @ Q.T, lo, hi, extra=[(c - h, c + h), (corners.min(0), corners.max(0))])
            space = floor.space(c + [h[0] + STAND, 0])
            if best is None or space > best[0]:
                best = (space, Q, c, h, shelf, turn, lo, hi, floor)
        space, Q, c, h, self.shelf, self.turn, lo, hi, self.floor = best
        if space <= T.BASE_RADIUS_M + 0.03:
            raise RuntimeError("the robot cannot stand at any side of this table")
        self.table = {"center": c, "half": h, "z": t["z"]}
        self.points = rest @ Q.T
        self.solids = boxes(self.points, np.r_[lo, 0.08], np.r_[hi, 1.6])
        four = np.eye(4)
        four[:3, :3] = Q
        self.from_file = four @ N
        # wait in the open, between table and shelf
        middle = (c + [h[0] + STAND, 0] + self.shelf + self.inward() * -0.6) / 2
        cells = np.argwhere(self.floor.room > 0.65)
        if not len(cells):
            raise RuntimeError("no open floor of 1.3 m between table and shelf")
        spots = self.floor.place(cells)
        self.home = np.r_[spots[np.linalg.norm(spots - middle, axis=1).argmin()], np.pi]

    def inward(self) -> np.ndarray:
        """The direction in which a glass goes into the shelf."""
        return T.rot_z(self.turn)[:2, 1]

    def at_table(self, glass) -> np.ndarray:
        """Base pose beside the table, as close to the glass as the furniture allows."""
        x = self.table["center"][0] + self.table["half"][0] + STAND
        ys = self.table["center"][1] + np.arange(-0.6, 0.61, 0.02)
        ys = [y for y in ys if self.floor.stands([x, y])]
        return np.array([x, min(ys, key=lambda y: abs(y - glass[1])), np.pi])


def build(place: Place, out, glasses: int = len(SLOTS)) -> Path:
    """Solid room, table, shelf, glasses and TidyBot in one MuJoCo scene."""
    import mujoco
    out = Path(out)
    shutil.copytree(T.ROBOT_DIR / "assets", out / "meshes" / "tidybot", dirs_exist_ok=True)
    s = mujoco.MjSpec()
    s.modelfiledir, s.meshdir = str(out), "meshes"
    # the values of the robot model: attach() keeps the options of this spec, not those of the robot
    s.option.integrator, s.option.cone, s.option.impratio = mujoco.mjtIntegrator.mjINT_IMPLICITFAST, mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    w, box, t = s.worldbody, mujoco.mjtGeom.mjGEOM_BOX, place.table
    for xy, bright in ((t["center"], 0.5), (place.shelf, 0.4)):
        w.add_light(pos=[*xy, 3.0], dir=[0, 0, -1], diffuse=[bright] * 3)
    w.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[20, 20, 0.1], rgba=[0.4, 0.4, 0.4, 1])
    for i, b in enumerate(place.solids):
        w.add_geom(name=f"solid_{i}", type=box, pos=b[:3], size=b[3:], rgba=[0.6, 0.6, 0.7, 1])
    w.add_geom(name="table", type=box, pos=[*t["center"], t["z"] - 0.015], size=[*t["half"], 0.015], rgba=[0.9, 0.9, 0.9, 1])
    wood, shelf = [0.62, 0.45, 0.28, 1], w.add_body(name="shelf", pos=[*place.shelf, 0], quat=T.mat2quat(T.rot_z(place.turn)))
    for k, z in enumerate((0.10, 0.45, BOARD, 1.22)):
        shelf.add_geom(name=f"board_{k}", type=box, pos=[0, 0, z - 0.01], size=[0.40, 0.14, 0.01], rgba=wood)
    for k, x in enumerate((-0.41, 0.41)):
        shelf.add_geom(name=f"side_{k}", type=box, pos=[x, 0, 0.62], size=[0.01, 0.14, 0.62], rgba=wood)
    shelf.add_geom(name="back", type=box, pos=[0, 0.145, 0.62], size=[0.42, 0.005, 0.62], rgba=wood)
    for i in range(glasses):
        b = w.add_body(name=f"glass_{i}", pos=[*(t["center"] + [0.18 * i - 0.3, 0]), t["z"] + GLASS_H / 2])
        b.add_freejoint()
        b.add_geom(name=f"glass_{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[GLASS_R, GLASS_H / 2, 0], mass=GLASS_KG,
                   friction=[0.6, 0.005, 0.0001], condim=4, rgba=[0.75, 0.9, 1.0, 1])
    robot = mujoco.MjSpec.from_file(str(T.ROBOT_DIR / "tidybot.xml"))
    for mesh in robot.meshes:
        mesh.file = "tidybot/" + mesh.file
    robot.modelfiledir, robot.meshdir = str(out), "meshes"
    robot.body("bracelet_link").add_site(name="grip_site", pos=[0, 0, T.GRIP_SITE_Z], quat=[0, 1, 0, 0])
    s.attach(robot, prefix=T.PREFIX, frame=w.add_frame())
    s.compile()
    (out / "scene.xml").write_text(s.to_xml())
    return out / "scene.xml"


# -- 3. the robot at work ----------------------------------------------------------------------------
def smooth(s: float) -> float:
    return s * s * (3 - 2 * s)


class Helper:
    """Drive, reach, grip, carry, put down. Everything goes through the motors: a glass moves only when something pushes it."""

    HZ = 10

    def __init__(self, xml, place: Place, on_tick=None):
        import mujoco
        self.mj, self.m = mujoco, mujoco.MjModel.from_xml_path(str(xml))
        self.d, self.place, self.on_tick = mujoco.MjData(self.m), place, on_tick
        m = self.m
        of = [m.body(b).name for b in m.geom_bodyid]
        self.names = sorted({n for n in of if n.startswith("glass_")})
        self.robot = np.array([n.startswith(T.PREFIX) for n in of])
        self.fixed = np.array([n in ("world", "shelf") for n in of])
        self.fixed[m.geom("floor").id] = False
        self.pads = [m.geom(T.PREFIX + g).id for g in T.PADS]
        self.act = np.array([m.actuator(T.PREFIX + a).id for a in T.ACTUATORS])
        self.q = np.array([m.jnt_qposadr[m.joint(T.PREFIX + j).id] for j in (*T.BASE_JOINTS, *T.ARM_JOINTS)])
        self.sub = round(1 / self.HZ / m.opt.timestep)
        self.ik = T.ArmIK(m)
        self.folded = self._fold_posture()

    @staticmethod
    def level(direction, tilt=90.0) -> np.ndarray:
        """The hand points along DIRECTION, level at 90 degrees, straight down at 0."""
        return T.grasp_frame([-direction[1], direction[0]], direction, np.radians(tilt))

    def _fold_posture(self) -> np.ndarray:
        """The arm while driving: hand 0.45 m ahead and 1.02 m high. Of many such postures, one that also reaches table and shelf."""
        m, d, best, rng = self.m, self.ik.d, None, np.random.default_rng(0)
        R, elbow = self.level([1, 0]), [m.body(T.PREFIX + n).id for n in ("forearm_link", "spherical_wrist_1_link")]
        for _ in range(150):
            q, ok = self.ik.solve([0.45, 0, 1.02], R, rng.uniform(-2.2, 2.2, 7), iters=200)
            if not ok:
                continue
            far, a = self.ik.solve([0.70, 0, 0.80], R, q, rest=q, iters=200)
            _, b = self.ik.solve([0.52, 0, 0.87], R, q, rest=q, iters=200)
            if a and b:
                self.ik.fk(far)
                self.mj.mj_forward(m, d)
                inside = sum(self.robot[c.geom1] and self.robot[c.geom2] and c.dist < -0.002 for c in d.contact)
                score = min(d.xpos[b][2] for b in elbow) - 5 * inside - 0.1 * np.abs(far - q).max()
                if best is None or score > best[0]:
                    best = (score, q)
        if best is None:
            raise RuntimeError("no arm posture for driving")
        return best[1]

    def reset(self, seed: int) -> None:
        """The robot waits. The glasses stand at random places near the end of the table, 0.15 m apart or more."""
        rng, m, d, t = np.random.default_rng(seed), self.m, self.d, self.place.table
        self.mj.mj_resetData(m, d)
        d.qpos[self.q] = [*self.place.home, *self.folded]
        end, side = t["center"][0] + t["half"][0], min(0.30, t["half"][1] - 0.07)
        spots = []
        while len(spots) < len(self.names):
            p = np.array([rng.uniform(end - 0.42, end - 0.07), t["center"][1] + rng.uniform(-side, side)])
            if all(np.linalg.norm(p - o) > 0.15 for o in spots):
                spots.append(p)
        for n, p in zip(self.names, spots):
            a = m.jnt_qposadr[m.body(n).jntadr[0]]
            d.qpos[a:a + 7] = [*p, t["z"] + GLASS_H / 2 + 0.001, 1, 0, 0, 0]
        self.mj.mj_forward(m, d)
        self.base, self.arm, self.grip, self.last = self.place.home.copy(), self.folded.copy(), 0.0, None
        self.sim, self.ticks, self.touched = A.GuardedSim(m, d, self.names, 1), 0, {}

    def tick(self) -> None:
        """A tenth of a second."""
        self.ik.d.qpos[self.q[:3]] = self.base
        goal = np.r_[self.base, self.ik.ctrl(self.arm), self.grip]
        old, ctrl = goal if self.last is None else self.last, np.zeros(self.m.nu)
        for k in range(1, self.sub + 1):
            ctrl[self.act] = old + (goal - old) * k / self.sub
            self.sim.step(ctrl)
        self.last, self.ticks = goal, self.ticks + 1
        for c in self.d.contact:
            for g, h in ((c.geom1, c.geom2), (c.geom2, c.geom1)):
                if self.fixed[g] and self.robot[h] and c.dist < 0:
                    self.touched[self.m.geom(g).name] = self.touched.get(self.m.geom(g).name, 0) + 1
        if self.on_tick:
            self.on_tick(self)

    def reach(self, pos, R, speed) -> None:
        """The hand moves on a straight line."""
        self.ik.d.qpos[self.q[:3]] = self.base
        p0, R0 = self.ik.fk(self.arm)
        q0, q1 = T.mat2quat(R0), T.mat2quat(R)
        n = max(1, int(np.ceil(max(np.linalg.norm(pos - p0) / speed, np.linalg.norm(T.rotvec(R @ R0.T))) * self.HZ)))
        for k in range(1, n + 1):
            s = smooth(k / n)
            self.arm, _ = self.ik.solve(p0 + s * (pos - p0), T.quat2mat(T.slerp(q0, q1, s)), self.arm, rest=self.folded, iters=40)
            self.tick()

    def fold(self) -> None:
        a, n = self.arm.copy(), max(1, int(np.abs(self.folded - self.arm).max() / 0.8 * self.HZ))
        for k in range(1, n + 1):
            self.arm = a + smooth(k / n) * (self.folded - a)
            self.tick()

    def drive(self, goal, speed=0.5, turn=1.2) -> None:
        way = self.place.floor.path(self.base, goal)
        way = np.vstack([self.base[:2], way[1:-1], goal[:2]])
        length = np.r_[0, np.cumsum(np.linalg.norm(np.diff(way, axis=0), axis=1))]
        h0 = self.base[2]
        dh = (goal[2] - h0 + np.pi) % (2 * np.pi) - np.pi
        n = max(2, int(np.ceil(1.5 * max(length[-1] / speed, abs(dh) / turn) * self.HZ)))
        for k in range(1, n + 1):
            s = smooth(k / n)
            self.base = np.array([np.interp(s * length[-1], length, way[:, 0]), np.interp(s * length[-1], length, way[:, 1]), h0 + s * dh])
            self.tick()
        for _ in range(4):
            self.tick()

    def at(self, name) -> np.ndarray:
        return self.d.xpos[self.m.body(name).id].copy()

    def pressed(self, name) -> tuple[float, bool]:
        """Newtons between the finger pads and a glass, and whether both fingers touch it."""
        f, total, sides, gid = np.zeros(6), 0.0, set(), self.m.geom(name).id
        for i, c in enumerate(self.d.contact):
            other = c.geom2 if c.geom1 == gid else c.geom1 if c.geom2 == gid else -1
            if other in self.pads:
                self.mj.mj_contactForce(self.m, self.d, i, f)
                total += f[0]
                sides.add(self.pads.index(other) // 2)
        return total, len(sides) == 2

    def pick(self, name) -> str | None:
        """Take a glass from the side. Returns the reason when it does not work."""
        self.drive(self.place.at_table(self.at(name)))
        p = self.at(name)
        ahead = (p - np.r_[self.base[:2], 0])[:2]
        ahead /= np.linalg.norm(ahead)
        grip, high = p + [0, 0, 0.012], np.array([0, 0, 0.16])
        self.ik.d.qpos[self.q[:3]] = self.base
        for tilt in (90.0, 80.0, 70.0, 60.0):                              # as level as the arm can
            R, q, reachable = self.level(ahead, tilt), self.arm, True
            before = grip - 0.10 * R[:, 2]
            for x in (before, grip, grip + high):
                q, ok = self.ik.solve(x, R, q, rest=self.folded, iters=300)
                reachable &= ok
            if reachable:
                break
        else:
            return "out of reach"
        self.grip = 0.0
        self.reach(before + [0, 0, 0.12], R, 0.3)
        self.reach(before, R, 0.15)
        self.reach(grip, R, 0.08)
        while self.grip < 255:                                             # close until both fingers press
            self.grip = min(255.0, self.grip + 30)
            self.tick()
            force, both = self.pressed(name)
            if both and force > 15:
                break
        for _ in range(3):
            self.tick()
        self.reach(grip + high, R, 0.12)
        if self.at(name)[2] < p[2] + 0.08:
            return "not lifted"
        self.fold()
        return None

    def put(self, name, slot) -> None:
        """Set the glass on its place on the board."""
        site, inward = self.ik.site, self.place.inward()
        goal = self.place.shelf + T.rot_z(self.place.turn)[:2, 0] * slot
        self.drive(np.r_[goal - inward * (0.14 + T.BASE_RADIUS_M + 0.10), np.arctan2(inward[1], inward[0])])
        R, inward = self.level(inward), np.r_[inward, 0]
        in_hand = lambda: self.at(name) - self.d.site_xpos[site]
        end = np.r_[goal, BOARD + GLASS_H / 2 + 0.004 - in_hand()[2]]
        self.reach(end - 0.22 * inward + [0, 0, 0.05], R, 0.25)
        end[:2] = goal - in_hand()[:2]                                     # the glass has to be right, not the hand
        self.reach(end + [0, 0, 0.03], R, 0.12)
        self.reach(end, R, 0.04)
        for share in (0.66, 0.33, 0.0):
            self.grip *= share
            self.tick()
        for _ in range(4):
            self.tick()
        self.reach(end - 0.20 * inward, R, 0.15)
        self.fold()

    def clear_table(self, seed: int) -> dict:
        """All glasses, the nearest one first."""
        self.reset(seed)
        todo, failed = list(self.names), {}
        for slot in SLOTS[:len(self.names)]:
            name = min(todo, key=lambda n: np.linalg.norm(self.at(n)[:2] - self.place.at_table(self.at(n))[:2]))
            todo.remove(name)
            why = self.pick(name)
            if why:
                failed[name], self.grip = why, 0.0
                self.fold()
            else:
                self.put(name, slot)
        self.drive(self.place.home)
        return {"seed": seed, "on_shelf": sum(map(self.stored, self.names)), "glasses": len(self.names),
                "seconds": self.ticks / self.HZ, "furniture_touched": self.touched, "failed": failed}

    def stored(self, name) -> bool:
        """On the board, upright, let go."""
        x, y = T.rot_z(self.place.turn)[:2, :2].T @ (self.at(name)[:2] - self.place.shelf)
        upright = self.d.xmat[self.m.body(name).id].reshape(3, 3)[2, 2] > 0.97
        return bool(abs(x) < 0.40 and abs(y) < 0.14 and abs(self.at(name)[2] - BOARD - GLASS_H / 2) < 0.01 and upright and self.pressed(name)[0] == 0)


# -- 4. the film -----------------------------------------------------------------------------------------
def film(place: Place, splat, xml, file, eye, at, seed=0, every=4, w=960, h=640, focal=520.0) -> dict:
    """Robot, glasses and shelf inside the picture of the real room. EYE and AT are in the frame of PLACE."""
    import av
    import mujoco
    import torch

    from .room import draw
    eye, at, z = np.array(eye, float), np.array(at, float), load(splat)
    gpu = lambda a: torch.tensor(np.asarray(a), dtype=torch.float32, device="cuda")
    gaussians = {"place": gpu(z["means"]), "turn": torch.nn.functional.normalize(gpu(z["quats"]), dim=1), "size": gpu(z["scales"]).exp(),
             "solid": gpu(z["opacities"]).sigmoid(), "colour": gpu(np.concatenate([z["sh0"], z["shN"]], 1))}
    ahead = (at - eye) / np.linalg.norm(at - eye)
    right = np.cross(ahead, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    T_cw = np.eye(4)
    T_cw[:3, :3] = np.stack([right, np.cross(ahead, right), ahead])
    T_cw[:3, 3] = -T_cw[:3, :3] @ eye
    K = np.array([[focal, 0, w / 2 - 0.5], [0, focal, h / 2 - 0.5], [0, 0, 1]])
    room, wall = draw(gaussians, K, T_cw @ place.from_file, w, h)              # the camera stands still: one picture of the room is enough
    del gaussians

    helper = Helper(xml, place)
    m, d = helper.m, helper.d
    m.vis.global_.offwidth, m.vis.global_.offheight, m.vis.global_.fovy = w, h, np.degrees(2 * np.arctan(h / 2 / focal))
    m.vis.quality.shadowsize = 2048
    r, cam, opt = mujoco.Renderer(m, h, w), mujoco.MjvCamera(), mujoco.MjvOption()
    cam.lookat[:], cam.distance = at, np.linalg.norm(at - eye)
    cam.azimuth, cam.elevation = np.degrees(np.arctan2(ahead[1], ahead[0])), np.degrees(np.arcsin(ahead[2]))
    opt.geomgroup[3], opt.geomgroup[4] = 0, 0                              # 3: collision shapes, 4: hidden for the empty room
    glass = np.array([m.body(b).name.startswith("glass_") for b in m.geom_bodyid])
    added = helper.robot | glass | np.array([m.body(b).name == "shelf" for b in m.geom_bodyid])

    def picture():
        r.update_scene(d, camera=cam, scene_option=opt)
        return r.render().astype(float)

    groups = m.geom_group.copy()
    m.geom_group[added] = 4
    empty = picture()
    m.geom_group[:] = groups

    def frame(_):
        if helper.ticks % every:
            return
        colour = picture()
        r.enable_depth_rendering()
        far = r.render().copy()
        r.disable_depth_rendering()
        r.enable_segmentation_rendering()
        seg = r.render()
        r.disable_segmentation_rendering()
        geom = np.where(seg[..., 1] == mujoco.mjtObj.mjOBJ_GEOM, seg[..., 0], -1)
        ours = (geom >= 0) & added[geom]
        seen, clear = ours & (far < wall + 0.03), (geom >= 0) & glass[geom]
        shade = np.clip((colour.sum(2) + 8) / (empty.sum(2) + 8), 0.45, 1)  # the shadow of robot and shelf on the real room
        out = room * np.where(ours, 1, shade)[..., None]
        out[seen & ~clear] = 1.15 * colour[seen & ~clear]
        out[seen & clear] = 0.45 * out[seen & clear] + 0.7 * colour[seen & clear]
        for packet in stream.encode(av.VideoFrame.from_ndarray(out.clip(0, 255).astype(np.uint8), format="rgb24")):
            video.mux(packet)

    with av.open(str(file), "w") as video:
        stream = video.add_stream("libx264", rate=20)
        stream.width, stream.height, stream.pix_fmt = w, h, "yuv420p"
        helper.on_tick = frame
        result = helper.clear_table(seed)
        for packet in stream.encode():
            video.mux(packet)
    return result


# -- 5. commands --------------------------------------------------------------------------------------------
def draw_map(splat, up, file) -> list[dict]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P, _ = points(load(splat), up)
    tops = flat_tops(P)
    k = np.flatnonzero((P[:, 2] > 0.06) & (P[:, 2] < 1.3))
    k = k[::max(1, len(k) // 150000)]
    lo, hi = np.percentile(P[k, :2], [1, 99], axis=0)
    fig, ax = plt.subplots(figsize=(12, 9))
    dots = ax.scatter(P[k, 0], P[k, 1], c=P[k, 2], s=0.3, cmap="viridis")
    for t in tops:
        ax.add_patch(plt.Rectangle(t["center"] - t["half"], *(2 * t["half"]), fill=False, ec="crimson", lw=2))
        ax.annotate(f"table {t['center'][0]:.1f},{t['center'][1]:.1f}\n{t['z']:.2f} m high", t["center"], ha="center", va="center", color="crimson")
    ax.set(aspect="equal", xlim=(lo[0] - 0.5, hi[0] + 0.5), ylim=(lo[1] - 0.5, hi[1] + 0.5), xlabel="x (m)", ylabel="y (m)")
    ax.grid(alpha=0.4)
    fig.colorbar(dots, label="metres above the floor", shrink=0.7)
    fig.savefig(file, dpi=90, bbox_inches="tight")
    return tops


_helper = None


def _start(xml, place):
    global _helper
    _helper = Helper(xml, place)


def _clear(seed):
    return _helper.clear_table(seed)


def main() -> None:
    numbers = lambda text: [float(x) for x in text.split(",")]
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=("map", "run", "film"))
    p.add_argument("splat")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--up", default="+z", choices=("+z", "-y"))
    p.add_argument("--table", type=numbers)
    p.add_argument("--shelf", type=numbers, help="x, y, and the turn in degrees; at 0 the open side faces -y")
    p.add_argument("--layouts", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--eye", type=numbers)
    p.add_argument("--at", type=numbers)
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.command == "map":
        for t in draw_map(a.splat, a.up, a.out / "map.png"):
            print(f"table at {t['center'][0]:.2f},{t['center'][1]:.2f}: {2 * t['half'][0]:.2f} x {2 * t['half'][1]:.2f} m, {t['z']:.2f} m high")
        return
    if not (a.table and a.shelf):
        p.error("--table and --shelf are needed; the command map shows the places")
    place = Place(a.splat, a.table[:2], a.shelf[:2], a.shelf[2], a.up)
    xml = build(place, a.out)
    if a.command == "film":
        if not (a.eye and a.at):
            p.error("--eye and --at are needed for a film")
        to = place.from_file @ np.linalg.inv(points(load(a.splat), a.up)[1])  # map frame -> frame of the place
        eye, at = (to[:3, :3] @ x + to[:3, 3] for x in (a.eye, a.at))
        print(json.dumps(film(place, a.splat, xml, a.out / "film.mp4", eye, at, a.seed)))
        return
    from multiprocessing import get_context
    t0 = time.time()
    with get_context("spawn").Pool(min(a.workers, a.layouts), _start, (xml, place)) as pool:
        runs = pool.map(_clear, range(a.seed, a.seed + a.layouts), chunksize=1)
    total = {"layouts": len(runs), "complete": sum(r["on_shelf"] == r["glasses"] for r in runs), "glasses": sum(r["glasses"] for r in runs),
             "on_shelf": sum(r["on_shelf"] for r in runs), "layouts_with_furniture_touched": sum(bool(r["furniture_touched"]) for r in runs),
             "robot_seconds_mean": round(float(np.mean([r["seconds"] for r in runs])), 1), "solid_boxes": len(place.solids),
             "table": {k: np.round(v, 3).tolist() for k, v in place.table.items()}}
    (a.out / "result.json").write_text(json.dumps({**total, "runs": runs}, indent=1))
    print(json.dumps(total), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
