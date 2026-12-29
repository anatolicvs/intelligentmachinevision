"""A process pool for the GPUs of one node, with a capacity for each GPU (ours).

run_pool() starts each task as soon as a GPU has a free place: the GPU with the most free places first. It sets
CUDA_VISIBLE_DEVICES of the task to that GPU. It records the GPU, the start and the end of each task.

    python pool07.py train --run RUN --seeds 12 --layout "1 1 1 1" --workers 12 [--smoke]

starts one training run (run07.py -> lerobot-train) for each seed 100000, 100001, ... and writes RUN/train_runs.json.
A layout "1 1 1 1" runs one training on each GPU at a time; "1 2 1 2" runs one on GPU 0 and 2 and two on GPU 1 and 3.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins07  # noqa: E402


def run_pool(tasks: list[tuple[str, list[str], Path]], capacity: dict[str, int], poll_s: float = 2.0,
             cwd: dict[str, Path] | None = None) -> dict[str, dict]:
    """Run (key, command, log) tasks in order. capacity: GPU -> number of tasks at the same time on it.

    Returns key -> {"exit", "gpu", "start", "end", "seconds"} (start and end in seconds since the epoch).
    """
    waiting, running, done = list(tasks), {}, {}
    load = {gpu: 0 for gpu in capacity}
    while waiting or running:
        while waiting:
            free = {gpu: capacity[gpu] - load[gpu] for gpu in capacity}
            gpu = max(capacity, key=lambda g: (free[g], -list(capacity).index(g)))
            if free[gpu] <= 0:
                break
            key, command, log = waiting.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            log.parent.mkdir(parents=True, exist_ok=True)
            handle = open(log, "w")
            where = (cwd or {}).get(key)
            running[key] = (subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT, cwd=where),
                            gpu, time.time(), handle)
            load[gpu] += 1
            print(f"[pool07] start {key} on GPU {gpu}", flush=True)
        time.sleep(poll_s)
        for key in list(running):
            process, gpu, start, handle = running[key]
            if process.poll() is not None:
                handle.close()
                end = time.time()
                done[key] = {"exit": process.returncode, "gpu": int(gpu), "start": start, "end": end,
                             "seconds": end - start}
                load[gpu] -= 1
                del running[key]
                print(f"[pool07] {key} on GPU {gpu}: exit {process.returncode} after {end - start:.0f} s", flush=True)
    return done


def parse_layout(layout: str, ngpu: int | None = None) -> dict[str, int]:
    """'1 2 1 2' -> {'0': 1, '1': 2, '2': 1, '3': 2}. With fewer GPUs, GPU i of the layout is GPU i mod ngpu."""
    counts = [int(x) for x in layout.split()]
    if not counts or min(counts) < 1:
        raise ValueError(f"bad layout {layout!r}")
    capacity: dict[str, int] = {}
    for i, k in enumerate(counts):
        gpu = str(i % ngpu) if ngpu else str(i)
        capacity[gpu] = capacity.get(gpu, 0) + k
    return capacity


def train_tasks(run: Path, seeds: list[int], python: str, smoke: bool, workers: int = 4,
                keep_optimizer_state: bool = False) -> tuple[list, dict]:
    tasks, cwd = [], {}
    for seed in seeds:
        out = run / "seeds" / str(seed)
        args = pins07.train_args(seed, str(out / "train"), str(pins07.ROOT / "data" / "pusht"), smoke, workers)
        name = f"diffusion_lerobot07{'-pilot' if smoke else ''}_seed{seed}"
        command = [python, str(HERE / "run07.py"), "--log", str(out / "train_log.jsonl"), "--tensorboard-name", name]
        if not keep_optimizer_state:
            command.append("--no-optimizer-state")
        command.extend(["--", *args])
        tasks.append((str(seed), command, out / "train.out"))
        cwd[str(seed)] = out
    return tasks, cwd


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=["train"])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--seeds", type=int, required=True)
    parser.add_argument("--layout", default="1 1 1 1")
    parser.add_argument("--ngpu", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=4, help="DataLoader processes of each run (--num_workers)")
    parser.add_argument("--keep-optimizer-state", action="store_true",
                        help="write optimizer_state.safetensors (2.1 GB per run) at checkpoints")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args(argv)
    seeds = pins07.seeds(args.seeds)
    capacity = parse_layout(args.layout, args.ngpu)
    for seed in seeds:
        out = args.run / "seeds" / str(seed)
        if (out / "train").exists():
            raise SystemExit(f"{out / 'train'} exists: lerobot-train refuses an existing output folder")
    tasks, cwd = train_tasks(args.run, seeds, args.python, args.smoke, args.workers, args.keep_optimizer_state)
    done = run_pool(tasks, capacity, cwd=cwd)
    record = {"layout": args.layout, "capacity": capacity, "workers": args.workers,
              "runs": {key: done[key] for key, _, _ in tasks}}
    (args.run / "train_runs.json").write_text(json.dumps(record, indent=1) + "\n")
    return int(any(v["exit"] for v in done.values()))


if __name__ == "__main__":
    raise SystemExit(main())
