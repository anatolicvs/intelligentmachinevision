# SPDX-License-Identifier: Apache-2.0
"""How long does one answer take, without a network and without Kubernetes?

    python bench.py MODEL_DIR --engine pytorch --robots 1 32
"""
import argparse
import json
import time

import numpy as np
import torch

from policy import PushT


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("model")
    p.add_argument("--engine", choices=("pytorch", "pytorch16", "tensorrt"), default="pytorch")
    p.add_argument("--passes", type=int, default=100)
    p.add_argument("--robots", type=int, nargs="+", default=[1, 8, 32, 64])
    p.add_argument("--repeats", type=int, default=10)
    a = p.parse_args()
    policy, rows = PushT(a.model, a.passes, a.engine), []
    random = np.random.default_rng(0)
    for robots in a.robots:
        frames = random.integers(0, 255, (robots, 2, 96, 96, 3), np.uint8)
        positions = random.uniform(0, 512, (robots, 2, 2)).astype(np.float32)
        seconds = []
        torch.manual_seed(0)                    # the same start noise for every engine, so the answers can be compared
        first = policy(frames, positions)
        for i in range(a.repeats + 1):
            with torch.cuda.nvtx.range("answer" if i else "warm-up"):
                start = time.perf_counter()
                policy(frames, positions)       # ends with a copy to the CPU, so the GPU has finished
                seconds.append(time.perf_counter() - start)
        median = float(np.median(seconds[1:]))
        rows.append({"robots": robots, "answer_ms": round(1000 * median, 1), "answers_per_s": round(robots / median, 1),
                     "first_targets_px": first[0].round(1).tolist()})
    print(json.dumps({"gpu": torch.cuda.get_device_name(), "engine": a.engine, "passes": a.passes, "torch": torch.__version__, "rows": rows}))


if __name__ == "__main__":
    main()
