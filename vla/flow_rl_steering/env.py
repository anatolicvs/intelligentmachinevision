# SPDX-License-Identifier: Apache-2.0
"""A point robot in MuJoCo drives around a box to a goal. A batch of copies steps in C threads (mujoco.rollout).

Body:      a sphere (radius 0.05 m, mass 1 kg) on two slide joints, x and y.
Actuators: two velocity servos, force = KV * (command - joint velocity), command in [-1, 1] m/s.
Obstacle:  a box at the origin with half sizes (0.15, HALF_Y[variant]). Walls close the square |x|, |y| <= 1.
Episode:   start x in [-0.85, -0.65], goal x in [0.65, 0.85], both y in [-0.45, 0.45]; at most 80 control steps.
Success:   the center comes within GOAL_RADIUS of the goal before any contact (sparse).
Failure:   any contact with the box or a wall ends the episode. Contact test: the sphere overlaps the box or
           a wall at a MuJoCo step (`touching`; tests check it against MuJoCo's own collision detection).
Reward:    for each control step, progress = d(t-1) - d(t), + 1 at success, - COLLISION_PENALTY at a contact.
           d is the length of the shortest path to the goal around the box (`geodesic`), so the progress
           term points around the box in both variants.

Variant "nominal": the box of the demonstrations (half height 0.25).
Variant "blocked": a taller box (half height 0.55). The demonstrated paths pass at |y| <= 0.40, so they hit it.
The robot does not observe the box: its observation is (x, y, vx, vy, goal x, goal y).
"""
from __future__ import annotations

import dataclasses
import os

import mujoco
import numpy as np
from mujoco import rollout

TIMESTEP = 0.01          # s, MuJoCo step
SUBSTEPS = 5             # MuJoCo steps for each control step (control at 20 Hz)
KV = 15.0                # N s / m, gain of the velocity servos (time constant 1/15 s for 1 kg)
RADIUS = 0.05            # m, sphere
HALF_X = 0.15            # m, box half size along x
HALF_Y = {"nominal": 0.25, "blocked": 0.55}
WALL = 1.0               # m, inner face of the walls
GOAL_RADIUS = 0.08       # m
MAX_STEPS = 80           # control steps in one episode (4 s)
COLLISION_PENALTY = 0.5
OBS_DIM = 6
ACT_DIM = 2

START_X, GOAL_X, BAND_Y = (-0.85, -0.65), (0.65, 0.85), (-0.45, 0.45)


def mjcf(half_y: float) -> str:
    """The scene as MJCF. Only the sphere collides: the static geoms belong to the world body."""
    wall = 'type="box" rgba=".4 .4 .4 1"'
    return f"""
<mujoco model="point_nav">
  <option timestep="{TIMESTEP}" integrator="implicitfast" gravity="0 0 0"/>
  <worldbody>
    <geom name="floor" type="plane" size="1.2 1.2 0.1" contype="0" conaffinity="0"/>
    <body name="robot" pos="0 0 0.05">
      <joint name="x" type="slide" axis="1 0 0"/>
      <joint name="y" type="slide" axis="0 1 0"/>
      <geom name="robot" type="sphere" size="{RADIUS}" mass="1" rgba=".1 .5 .9 1"/>
    </body>
    <geom name="box" type="box" pos="0 0 0.05" size="{HALF_X} {half_y} 0.05" rgba=".8 .3 .2 1"/>
    <geom name="wall_e" {wall} pos=" 1.05 0 0.05" size="0.05 1.1 0.05"/>
    <geom name="wall_w" {wall} pos="-1.05 0 0.05" size="0.05 1.1 0.05"/>
    <geom name="wall_n" {wall} pos="0  1.05 0.05" size="1.1 0.05 0.05"/>
    <geom name="wall_s" {wall} pos="0 -1.05 0.05" size="1.1 0.05 0.05"/>
  </worldbody>
  <actuator>
    <velocity name="vx" joint="x" kv="{KV}" ctrllimited="true" ctrlrange="-1 1"/>
    <velocity name="vy" joint="y" kv="{KV}" ctrllimited="true" ctrlrange="-1 1"/>
  </actuator>
</mujoco>"""


def box_distance(p: np.ndarray, half_y: float) -> np.ndarray:
    """Distance of the sphere surface to the box in the plane: <= 0 means contact. p (..., 2)."""
    q = np.abs(p) - np.array([HALF_X, half_y])
    outside = np.linalg.norm(np.maximum(q, 0.0), axis=-1)
    inside = np.minimum(np.max(q, axis=-1), 0.0)
    return outside + inside - RADIUS


def touching(p: np.ndarray, half_y: float) -> np.ndarray:
    """Contact of the sphere with the box or a wall for positions p (..., 2)."""
    return (box_distance(p, half_y) < 0) | (np.abs(p).max(axis=-1) + RADIUS > WALL)


def _hits_box(a: np.ndarray, b: np.ndarray, hx: float, hy: float) -> np.ndarray:
    """True where the segment a-b passes through the open box |x| < hx, |y| < hy (Liang-Barsky clipping)."""
    d = b - a
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    for k, h in ((0, hx), (1, hy)):
        with np.errstate(divide="ignore", invalid="ignore"):
            ta, tb = (-h - a[:, k]) / d[:, k], (h - a[:, k]) / d[:, k]
        flat = d[:, k] == 0
        inside = np.abs(a[:, k]) < h
        lo = np.where(flat, np.where(inside, -np.inf, np.inf), np.minimum(ta, tb))
        hi = np.where(flat, np.where(inside, np.inf, -np.inf), np.maximum(ta, tb))
        t0, t1 = np.maximum(t0, lo), np.minimum(t1, hi)
    return t0 < t1 - 1e-12


def geodesic(p: np.ndarray, g: np.ndarray, half_y: float) -> np.ndarray:
    """Shortest path length from p to g (both (B, 2)) that does not enter the box: a visibility graph of
    p, the four box corners and g, solved by Floyd-Warshall for each row."""
    B = len(p)
    corners = np.array([[-HALF_X, -half_y], [HALF_X, -half_y], [HALF_X, half_y], [-HALF_X, half_y]])
    nodes = np.concatenate((p[:, None], np.broadcast_to(corners, (B, 4, 2)), g[:, None]), axis=1)
    n = nodes.shape[1]
    w = np.full((B, n, n), np.inf)
    for i in range(n):
        w[:, i, i] = 0.0
        for j in range(i + 1, n):
            ok = ~_hits_box(nodes[:, i], nodes[:, j], HALF_X, half_y)
            length = np.linalg.norm(nodes[:, i] - nodes[:, j], axis=1)
            w[:, i, j] = w[:, j, i] = np.where(ok, length, np.inf)
    for k in range(n):
        w = np.minimum(w, w[:, :, k:k + 1] + w[:, k:k + 1, :])
    return w[:, 0, n - 1]


@dataclasses.dataclass
class ChunkResult:
    """Outcome of one action chunk for each copy. Arrays have the length of the batch."""
    obs: np.ndarray          # (B, 6) observation after the chunk
    reward: np.ndarray       # (B,) sum of the step rewards inside the chunk
    done: np.ndarray         # (B,) episode over (success, contact or time limit)
    success: np.ndarray      # (B,) success in this chunk
    collision: np.ndarray    # (B,) contact in this chunk
    steps: np.ndarray        # (B,) control steps executed in this chunk (0 for a copy that was already done)
    path: np.ndarray         # (B, H, 2) position after each control step (frozen after the end)


STATE = mujoco.mjtState.mjSTATE_FULLPHYSICS   # (time, x, y, vx, vy) for this model
THREADS = int(os.environ.get("NAV_THREADS", "4"))


class NavBatch:
    """B independent copies of the scene, stored as MuJoCo state vectors. A chunk of H commands for all copies
    is one call of mujoco.rollout: H x SUBSTEPS MuJoCo steps for each copy, spread over THREADS C threads."""

    def __init__(self, batch: int, variant: str = "nominal", threads: int = THREADS):
        self.variant, self.half_y = variant, HALF_Y[variant]
        self.model = mujoco.MjModel.from_xml_string(mjcf(self.half_y))
        self.nstate = mujoco.mj_stateSize(self.model, STATE)
        self.threads = max(1, threads)
        self.pool = rollout.Rollout(nthread=self.threads if self.threads > 1 else 0)
        self.datas = [mujoco.MjData(self.model) for _ in range(self.threads)]
        self.batch = batch
        self.state = np.zeros((batch, self.nstate))
        self.goal = np.zeros((batch, 2))
        self.t = np.zeros(batch, dtype=int)
        self.done = np.ones(batch, dtype=bool)
        self.dist = np.zeros(batch)

    def close(self) -> None:
        self.pool.close()

    def __del__(self):
        try:
            self.pool.close()
        except Exception:
            pass

    def reset(self, seeds, which=None) -> np.ndarray:
        """Starts a new episode in the copies `which` (default: all). One seed for each (the start and the goal)."""
        which = np.arange(self.batch) if which is None else np.asarray(which)
        for i, seed in zip(which, seeds):
            rng = np.random.default_rng(int(seed))
            self.state[i] = 0.0
            self.state[i, 1:3] = (rng.uniform(*START_X), rng.uniform(*BAND_Y))
            self.goal[i] = (rng.uniform(*GOAL_X), rng.uniform(*BAND_Y))
        self.t[which] = 0
        self.done[which] = False
        self.dist[which] = geodesic(self.state[which, 1:3], self.goal[which], self.half_y)
        return self.observe()

    def positions(self) -> np.ndarray:
        return self.state[:, 1:3].copy()

    def observe(self) -> np.ndarray:
        return np.concatenate((self.state[:, 1:5], self.goal), axis=1).astype(np.float32)

    def simulate(self, state: np.ndarray, commands: np.ndarray) -> np.ndarray:
        """MuJoCo states after each MuJoCo step: (n, steps, nstate) for commands (n, steps, 2)."""
        out, _ = self.pool.rollout(self.model, self.datas, state, commands)
        return out

    def step_chunk(self, chunk: np.ndarray) -> ChunkResult:
        """Runs a chunk (B, H, 2) of velocity commands; a copy stops at success, contact or the time limit."""
        chunk = np.clip(np.asarray(chunk, dtype=float), -1.0, 1.0)
        B, H = chunk.shape[:2]
        reward, success, collision = np.zeros(B), np.zeros(B, bool), np.zeros(B, bool)
        steps = np.zeros(B, dtype=int)
        path = np.repeat(self.positions()[:, None], H, axis=1)
        live = np.flatnonzero(~self.done)
        if len(live) == 0:
            return ChunkResult(self.observe(), reward, self.done.copy(), success, collision, steps, path)
        L, S = len(live), SUBSTEPS
        sub = self.simulate(self.state[live], np.repeat(chunk[live], S, axis=1))      # (L, H S, nstate)
        hit_sub = touching(sub[:, :, 1:3], self.half_y).reshape(L, H, S)
        hit = hit_sub.any(axis=2)                                                    # contact in step k
        first = hit_sub.argmax(axis=2)                                               # first contact sub-step
        end = np.where(hit, first, S - 1) + S * np.arange(H)[None, :]                # last sub-step of step k
        st = np.take_along_axis(sub, end[:, :, None], axis=1)                        # (L, H, nstate)
        pos = st[:, :, 1:3]
        goal = self.goal[live][:, None, :]
        reach = (np.linalg.norm(pos - goal, axis=2) < GOAL_RADIUS) & ~hit
        timeout = (self.t[live][:, None] + np.arange(1, H + 1)[None, :]) >= MAX_STEPS
        event = hit | reach | timeout
        n = np.where(event.any(axis=1), event.argmax(axis=1) + 1, H)                 # executed control steps
        last = n - 1
        rows = np.arange(L)
        dist = geodesic(pos[rows, last], self.goal[live], self.half_y)
        reward[live] = self.dist[live] - dist + reach[rows, last] - COLLISION_PENALTY * hit[rows, last]
        success[live], collision[live] = reach[rows, last], hit[rows, last]
        steps[live] = n
        self.dist[live] = dist
        self.state[live] = st[rows, last]
        self.t[live] += n
        self.done[live] = event[rows, last]
        k = np.arange(H)[None, :]
        path[live] = np.where((k <= last[:, None])[:, :, None], pos, pos[rows, last][:, None, :])
        return ChunkResult(self.observe(), reward, self.done.copy(), success, collision, steps, path)
