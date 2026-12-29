# SPDX-License-Identifier: Apache-2.0
"""Shared helpers of the computer-vision part (ours): paths, statistics, process pool, results files."""

from __future__ import annotations

import json
import os
import pathlib
import platform

import numpy as np

from integrations.policy_api import pins

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
DATA = pins.ROOT / "cv"                     # caches and weights, outside the repository


def quantiles(x) -> dict:
    """Median, 10th and 90th percentile and mean of finite values; None when there is none."""
    a = np.asarray(x, float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return {"n": 0, "median": None, "p10": None, "p90": None, "mean": None}
    return {"n": int(a.size), "median": float(np.median(a)), "p10": float(np.percentile(a, 10)),
            "p90": float(np.percentile(a, 90)), "mean": float(a.mean())}


def bootstrap_median_ci(x, n=2000, seed=0, level=0.95) -> list | None:
    """Percentile bootstrap interval of the median."""
    a = np.asarray(x, float).ravel()
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    rng = np.random.default_rng(seed)
    meds = np.median(rng.choice(a, size=(n, a.size), replace=True), axis=1)
    lo = (1 - level) / 2
    return [float(np.quantile(meds, lo)), float(np.quantile(meds, 1 - lo))]


def _worker_init() -> None:
    """Keep each pool worker single-threaded in OpenCV to avoid thread oversubscription."""
    try:
        import cv2

        cv2.setNumThreads(1)
    except Exception:
        pass


def pool_map(fn, jobs, workers: int):
    """map over a process pool, in order; plain map when workers <= 1.

    The pool uses "forkserver" with single-threaded BLAS/OpenMP/OpenCV settings in workers: a forked child
    of a process whose OpenCV or BLAS threads already ran can hang or oversubscribe cores.
    fn must be a module-level function.
    """
    jobs = list(jobs)
    if workers <= 1 or len(jobs) <= 1:
        return [fn(j) for j in jobs]
    import multiprocessing as mp

    thread_vars = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS")
    saved = {k: os.environ.get(k) for k in thread_vars}
    for k in thread_vars:
        os.environ[k] = "1"
    try:
        ctx = mp.get_context("forkserver")
        with ctx.Pool(min(workers, len(jobs)), initializer=_worker_init) as pool:
            return pool.map(fn, jobs, chunksize=1)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def intr_dict(intr) -> dict:
    return {"fx": intr.fx, "fy": intr.fy, "cx": intr.cx, "cy": intr.cy, "dist_k1_k2_p1_p2_k3": list(intr.dist)}


def cpu_name() -> str:
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor()


def provenance() -> dict:
    """Versions and the machine type of a run (no host names)."""
    import cv2

    out = {"opencv": cv2.__version__, "numpy": np.__version__, "python": platform.python_version(),
           "cpu": cpu_name(), "slurm_job": os.environ.get("SLURM_JOB_ID")}
    return {"provenance": out}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if not isinstance(v, np.ndarray) or v.size < 64}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, float) and not np.isfinite(o):
        return None
    return o


def write_result(name: str, res: dict) -> pathlib.Path:
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    path.write_text(json.dumps(_jsonable(res), indent=1))
    return path
