"""The time of one answer of pi0.5 on this GPU: median, 95th percentile, answers per second, seconds from the start to the first answer.

    python -m real2sim2real.experiments.policy_speed --checkpoint FOLDER --out FILE.json [--answers 100]

It writes FILE.json. tutorial_results.py puts the files of all GPU types into results/policy_speed.json.
The input: two random camera pictures, the mean joint state of the data set and a sentence. Each answer carries the NVTX range "answer".
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

CONFIG = "pi05_r2s_tidybot_lora"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--answers", type=int, default=100)
    a = ap.parse_args()
    from real2sim2real.tools import weights
    a.checkpoint = weights.find(a.checkpoint)      # on this computer, else from the Hub
    start = time.time()
    file = next(a.checkpoint.glob("assets/**/norm_stats.json"))
    os.environ["REPO_ID"] = str(file.parent.relative_to(a.checkpoint / "assets"))       # the data set behind this checkpoint
    if "NSYS_PROFILING_SESSION_ID" in os.environ:   # under Nsight Systems: XLA starts each kernel alone, not in a command buffer
        os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_gpu_enable_command_buffer="
    import jax
    from openpi.policies import policy_config
    from openpi.training import config as _config
    from torch.cuda import nvtx

    from real2sim2real.policy import openpi_r2s
    openpi_r2s.register()
    cfg = _config.get_config(CONFIG)
    policy = policy_config.create_trained_policy(cfg, a.checkpoint)
    stats = json.loads(file.read_text())["norm_stats"]["state"]
    rng = np.random.default_rng(0)
    ask = {"observation/image": rng.integers(0, 255, (224, 224, 3), np.uint8), "observation/wrist_image": rng.integers(0, 255, (224, 224, 3), np.uint8),
           "observation/state": np.asarray(stats["mean"], np.float32), "prompt": "pick up the bottle and place it on the goal"}
    out = policy.infer(ask)                     # the first answer also compiles
    ready = time.time() - start
    for _ in range(5):
        policy.infer(ask)
    ms = []
    for _ in range(a.answers):
        t = time.perf_counter()
        nvtx.range_push("answer")
        policy.infer(ask)
        nvtx.range_pop()
        ms.append(1000 * (time.perf_counter() - t))
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"], capture_output=True, text=True).stdout.strip()
    cpu = next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), platform.processor())
    r = {"gpu": gpu, "cpu": cpu, "jax": jax.__version__, "answers": a.answers, "actions_per_answer": list(out["actions"].shape),
         "p50_ms": round(float(np.percentile(ms, 50)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1),
         "answers_per_second": round(1000 / float(np.mean(ms)), 1), "start_to_first_answer_s": round(ready, 1)}
    a.out.write_text(json.dumps(r, indent=1) + "\n")
    print(r)


if __name__ == "__main__":
    main()
