"""Shared helpers of the mlsysbook measurements: run metadata, CUDA timing, results files."""

import json
import os
import pathlib
import platform
import time

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"


def run_meta(kind, device=None):
    """Metadata of one measurement: job, node pseudonym, versions. Never the host name."""
    meta = {
        "kind": kind,
        "job": os.environ.get("SLURM_JOB_ID", "manual"),
        "node": os.environ.get("IMV_NODE_ALIAS", "node-unknown"),
        "python": platform.python_version(),
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "submodule_commit": os.environ.get("CS249R_COMMIT", "not recorded"),
    }
    try:
        import numpy

        meta["numpy"] = numpy.__version__
    except ImportError:
        pass
    if device is not None:
        import torch

        props = torch.cuda.get_device_properties(device)
        meta.update({
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": props.name,
            "gpu_memory_gib": round(props.total_memory / 2**30, 2),
            "sm_count": props.multi_processor_count,
        })
    return meta


def time_cuda(fn, reps=20, warmup=3, min_ms=2.0):
    """Median and minimum time in ms of fn() on the current CUDA device.

    Short kernels repeat inside one timed window until the window is at least min_ms long,
    so the timer resolution and the launch gap of the timing itself do not dominate.
    """
    import torch

    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    fn()
    end.record()
    end.synchronize()
    one = max(start.elapsed_time(end), 1e-3)
    inner = max(1, int(min_ms / one))
    times = []
    for _ in range(reps):
        start.record()
        for _ in range(inner):
            fn()
        end.record()
        end.synchronize()
        times.append(start.elapsed_time(end) / inner)
    times.sort()
    return {"median_ms": times[len(times) // 2], "min_ms": times[0], "inner": inner, "reps": reps}


def write_json(path, payload):
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, sort_keys=False) + "\n")
    print(f"[mlsysbook] wrote {path}")


def tensorboard_writer(lesson, run):
    """A SummaryWriter in $TENSORBOARD_ROOT/<lesson>/<run>, or None when tensorboard is missing."""
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        root = os.path.join(os.environ.get("IMV_DATA", os.path.expanduser("~/imv_data")), "tensorboard")
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError:
        return None
    return SummaryWriter(os.path.join(root, lesson, run))
