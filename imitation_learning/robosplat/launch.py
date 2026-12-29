"""Run a list of shell commands over the GPUs of a node, several at a time on each GPU (ours). Standard library only.

  python -m imitation_learning.robosplat.launch --gpus 4 --slots 9 --logs DIR COMMANDS.txt

Each line of COMMANDS.txt is one command. A free slot takes the next command with CUDA_VISIBLE_DEVICES set to its
GPU. The exit code is the number of failed commands.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import time


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gpus", type=int, required=True)
    ap.add_argument("--slots", type=int, default=1, help="commands at the same time on each GPU")
    ap.add_argument("--logs", required=True)
    ap.add_argument("commands")
    a = ap.parse_args()
    cmds = [c.strip() for c in pathlib.Path(a.commands).read_text().splitlines() if c.strip()]
    logs = pathlib.Path(a.logs)
    logs.mkdir(parents=True, exist_ok=True)
    free = [g for _ in range(a.slots) for g in range(a.gpus)]
    running, failed, t0 = {}, 0, time.time()
    queue = list(enumerate(cmds))
    while queue or running:
        while queue and free:
            i, cmd = queue.pop(0)
            g = free.pop(0)
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            log = open(logs / f"cmd_{i:03d}.log", "w")  # noqa: SIM115 (closed when the command ends)
            running[subprocess.Popen(cmd, shell=True, env=env, stdout=log, stderr=subprocess.STDOUT)] = (i, g, log)
        time.sleep(2)
        for p in [p for p in running if p.poll() is not None]:
            i, g, log = running.pop(p)
            log.close()
            free.append(g)
            if p.returncode:
                failed += 1
                print(f"[launch] command {i} failed ({p.returncode}): {cmds[i]}", flush=True)
    print(f"[launch] {len(cmds)} commands, {failed} failed, {time.time() - t0:.0f} s", flush=True)
    return failed


if __name__ == "__main__":
    raise SystemExit(main())
