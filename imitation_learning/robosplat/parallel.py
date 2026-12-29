"""A process pool of MuJoCo workers (ours): each worker builds its world once and spreads EGL over the GPUs.

Each worker sets MUJOCO_EGL_DEVICE_ID to (its index mod the GPU count) before MuJoCo creates a GL context, and
limits BLAS and torch to one thread, so N workers use N cores.
"""

from __future__ import annotations

import multiprocessing as mp
import os
import subprocess

_STATE: dict = {}


def gpu_count() -> int:
    try:
        out = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, timeout=30,
                             check=False).stdout
        return max(1, sum(1 for line in out.splitlines() if line.startswith("GPU ")))
    except (OSError, subprocess.SubprocessError):
        return 1


def _init(counter, n_gpu: int, setup: str, setup_kwargs: dict) -> None:
    with counter.get_lock():
        idx = counter.value
        counter.value += 1
    os.environ["MUJOCO_EGL_DEVICE_ID"] = str(idx % n_gpu)
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[k] = "1"
    import importlib

    import torch
    torch.set_num_threads(1)
    module, fn = setup.rsplit(".", 1)
    _STATE["worker"] = idx
    _STATE.update(getattr(importlib.import_module(module), fn)(**setup_kwargs))


def state() -> dict:
    """The objects that the setup function of this worker returned."""
    return _STATE


def run(task: str, items: list, workers: int, setup: str, setup_kwargs: dict | None = None,
        chunksize: int = 1) -> list:
    """Apply the function `task` ("module.fn") to every item in a spawn pool; results keep the item order."""
    import importlib

    module, fn = task.rsplit(".", 1)
    func = getattr(importlib.import_module(module), fn)
    ctx = mp.get_context("spawn")
    counter = ctx.Value("i", 0)
    workers = max(1, min(workers, len(items)))
    with ctx.Pool(workers, initializer=_init, initargs=(counter, gpu_count(), setup, setup_kwargs or {})) as pool:
        return pool.map(func, items, chunksize=chunksize)
