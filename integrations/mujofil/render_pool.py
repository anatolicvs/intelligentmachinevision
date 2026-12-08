"""A pool of worker processes, each with CPU MuJoCo physics and one mujoco.Renderer (EGL), for the X2 course.

This is the usual way to scale CPU rendering: one process per slice of worlds, as a vector environment
with subprocesses does. The workers write their images into one shared-memory array; step() returns
it as a NumPy array of shape (N, H, W, 3). Each worker sets MUJOCO_GL=egl before it imports MuJoCo.
"""

from __future__ import annotations

import multiprocessing as mp
from multiprocessing import shared_memory

import numpy as np


def _work(rank, lo, hi, n, res, seed, shm_name, conn):
    import os

    os.environ.setdefault("MUJOCO_GL", "egl")
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import mujoco

    from integrations.mujofil.course_scene import HOVER_THRUST_N, build_course, drone_poses

    m = build_course(track="fixed", rotated=True)
    cam = m.camera("front").id
    shm = shared_memory.SharedMemory(name=shm_name)
    out = np.ndarray((n, res, res, 3), np.uint8, buffer=shm.buf)
    poses = drone_poses(n, seed)
    datas = []
    for i in range(lo, hi):
        d = mujoco.MjData(m)
        d.qpos[:7] = poses[i]
        d.ctrl[:] = HOVER_THRUST_N
        mujoco.mj_forward(m, d)
        datas.append(d)
    r = mujoco.Renderer(m, res, res)
    conn.send("ready")
    while True:
        cmd = conn.recv()
        if cmd == "close":
            break
        for j, d in enumerate(datas):
            mujoco.mj_step(m, d)
            r.update_scene(d, camera=cam)
            out[lo + j] = r.render()
        conn.send("done")
    r.close()
    del out
    shm.close()


class RenderPool:
    def __init__(self, processes: int, n: int, res: int, seed: int = 0):
        self.n, self.res = n, res
        self.shm = shared_memory.SharedMemory(create=True, size=n * res * res * 3)
        self.images = np.ndarray((n, res, res, 3), np.uint8, buffer=self.shm.buf)
        ctx = mp.get_context("spawn")
        bounds = np.linspace(0, n, processes + 1).astype(int)
        self.conns, self.procs = [], []
        for rank in range(processes):
            a, b = ctx.Pipe()
            p = ctx.Process(target=_work, args=(rank, bounds[rank], bounds[rank + 1], n, res, seed, self.shm.name, b),
                            daemon=True)
            p.start()
            self.conns.append(a)
            self.procs.append(p)
        for c in self.conns:
            assert c.recv() == "ready"

    def step(self) -> np.ndarray:
        for c in self.conns:
            c.send("step")
        for c in self.conns:
            c.recv()
        return self.images

    def close(self) -> None:
        for c in self.conns:
            c.send("close")
        for p in self.procs:
            p.join(timeout=30)
        del self.images
        self.shm.close()
        self.shm.unlink()
