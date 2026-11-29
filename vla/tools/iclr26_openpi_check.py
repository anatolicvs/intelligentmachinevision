"""Lesson D: run real openpi checkpoints on the README's DROID example input and time them.

Plain words. openpi is the code of the pi0 family. Two of its public checkpoints solve the same robot setup (DROID)
in two ways: pi05_droid denoises a continuous action chunk with flow matching, pi0_fast_droid writes FAST action
tokens one by one. This tool loads each checkpoint, gives it the example observation of the openpi README, and
measures the time of one `policy.infer` call. The images are random noise, so the actions mean nothing. The tool
checks that the pipeline runs, the shape of the action chunk, and the speed.

Run on a GPU node, with the openpi environment (see slurms/vla_openpi_check.sh):
  /data/dust/group/it/crystalsfirst/aytac/openpi/venv/bin/python vla/tools/iclr26_openpi_check.py
Writes vla/figures/iclr26/lesson_d_openpi.json.

Source of the call sequence: third_party/openpi/README.md, "Running Inference for a Pre-Trained Model", and
third_party/openpi/examples/inference.ipynb (second cell). The example input is
`droid_policy.make_droid_example()` (third_party/openpi/src/openpi/policies/droid_policy.py:10-18).
Ours: the local checkpoint directory instead of a `gs://` URL, the fixed random seed, the timing loop.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path

import numpy as np

VLA = Path(__file__).resolve().parents[1]
CHECKPOINTS = "/data/dust/group/it/crystalsfirst/aytac/openpi/checkpoints"


def gpu_memory_gb() -> float | None:
    """Memory that this process holds on GPU 0, from NVML. None when NVML does not report it."""
    try:
        import os

        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        used = [p.usedGpuMemory for p in pynvml.nvmlDeviceGetComputeRunningProcesses(handle) if p.pid == os.getpid()]
        pynvml.nvmlShutdown()
        return round(used[0] / 1e9, 2) if used and used[0] else None
    except Exception:  # noqa: BLE001
        return None


def run_policy(name: str, root: str, calls: int) -> dict:
    import jax
    from flax import nnx
    from openpi.policies import droid_policy
    from openpi.policies import policy_config
    from openpi.shared import download
    from openpi.training import config as _config

    out: dict = {"config": name, "checkpoint_dir": str(Path(root) / name)}
    if not Path(root, name, "params").exists():
        return {**out, "status": "not run: checkpoint directory is missing"}
    config = _config.get_config(name)
    checkpoint_dir = download.maybe_download(str(Path(root) / name))  # a local path: openpi returns it unchanged
    out["model_class"] = type(config.model).__name__
    out["action_horizon"], out["action_dim"] = int(config.model.action_horizon), int(config.model.action_dim)
    t0 = time.perf_counter()
    policy = policy_config.create_trained_policy(config, checkpoint_dir)
    out["load_seconds"] = round(time.perf_counter() - t0, 1)
    try:
        leaves = jax.tree.leaves(nnx.state(policy._model, nnx.Param))  # noqa: SLF001
        out["parameters_million"] = round(sum(int(np.prod(x.shape)) for x in leaves) / 1e6, 1)
    except Exception as exc:  # noqa: BLE001
        out["parameters_million"] = f"not counted: {type(exc).__name__}"

    np.random.seed(0)
    example = droid_policy.make_droid_example()
    example["prompt"] = "pick up the fork"  # the prompt of the README example
    out["input"] = {k: (list(v.shape) if hasattr(v, "shape") else v) for k, v in example.items()}

    t0 = time.perf_counter()
    result = policy.infer(example)
    out["first_call_seconds"] = round(time.perf_counter() - t0, 2)  # includes the JAX compilation
    wall, model_ms = [], []
    for _ in range(calls):
        t0 = time.perf_counter()
        result = policy.infer(example)
        wall.append(1000.0 * (time.perf_counter() - t0))
        model_ms.append(float(result.get("policy_timing", {}).get("infer_ms", np.nan)))
    actions = np.asarray(result["actions"])
    out.update({
        "status": "ran",
        "calls_timed": calls,
        "wall_ms_median": round(float(np.median(wall)), 1), "wall_ms_min": round(float(np.min(wall)), 1),
        "wall_ms_max": round(float(np.max(wall)), 1),
        "openpi_infer_ms_median": round(float(np.nanmedian(model_ms)), 1) if not np.all(np.isnan(model_ms)) else None,
        "actions_shape": list(actions.shape), "actions_finite": bool(np.isfinite(actions).all()),
        "actions_min": round(float(actions.min()), 3), "actions_max": round(float(actions.max()), 3),
        "first_action": np.round(actions[0], 3).tolist(),
        "gpu_memory_gb_after": gpu_memory_gb(),
    })
    del policy, result
    gc.collect()
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=CHECKPOINTS)
    ap.add_argument("--configs", nargs="+", default=["pi05_droid", "pi0_fast_droid"])
    ap.add_argument("--calls", type=int, default=10)
    ap.add_argument("--out", default=str(VLA / "figures" / "iclr26" / "lesson_d_openpi.json"))
    args = ap.parse_args()
    import jax
    import subprocess

    out: dict = {"jax": jax.__version__, "jax_devices": [str(d) for d in jax.devices()]}
    try:
        out["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                    capture_output=True, text=True, check=True).stdout.strip().splitlines()[0]
    except Exception:  # noqa: BLE001
        out["gpu"] = "unknown"
    try:
        out["openpi_commit"] = subprocess.run(["git", "-C", str(VLA.parent / "third_party" / "openpi"), "rev-parse", "HEAD"],
                                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        out["openpi_commit"] = "unknown"
    out["policies"] = []
    for name in args.configs:
        try:
            out["policies"].append(run_policy(name, args.root, args.calls))
        except Exception as exc:  # noqa: BLE001  (report the first error, go on with the next checkpoint)
            import traceback

            out["policies"].append({"config": name, "status": f"failed: {type(exc).__name__}: {str(exc)[:300]}",
                                    "traceback_tail": traceback.format_exc().splitlines()[-6:]})
        print(json.dumps(out["policies"][-1], indent=1), flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(f"[openpi_check] wrote {args.out}")


if __name__ == "__main__":
    main()
