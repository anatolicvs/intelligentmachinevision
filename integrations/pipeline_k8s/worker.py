# SPDX-License-Identifier: Apache-2.0
"""The program in the container: one shard of the OpenArm friction benchmark, or the merge of all shards.

    worker.py run   --scene DIR --out DIR [--index I] [--shards N] [--episodes 50]
    worker.py merge --scene DIR --out DIR [--shards N] [--episodes 50] [--reference FILE]

It holds no Kubernetes code and no Slurm code. The shard number comes from an environment variable that the
scheduler sets: JOB_COMPLETION_INDEX in an Indexed Job, SLURM_ARRAY_TASK_ID in a Slurm array.
A shard writes its file under another name and renames it at the end. So a killed shard leaves no half file, and
a second try of the same shard gives the same file.
"""
from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import time
from pathlib import Path

FRICTIONS = (None, 0.2, 0.05, 0.02, 0.01)  # the list of real2sim2real/openarm/benchmark.py
JITTER_M = 0.03
INDEX_VARIABLES = ("JOB_COMPLETION_INDEX", "SLURM_ARRAY_TASK_ID")


def shard_index(value: int | None, env=os.environ) -> int:
    if value is not None:
        return value
    for name in INDEX_VARIABLES:
        if env.get(name, "") != "":
            return int(env[name])
    raise SystemExit(f"no shard number: give --index or set one of {', '.join(INDEX_VARIABLES)}")


def shard_jobs(index: int, shards: int, episodes: int) -> list[tuple[int, float | None]]:
    """The (seed, friction) pairs of one shard. A seed stays in one shard, so each shard costs about the same."""
    if not 0 <= index < shards:
        raise ValueError(f"shard {index} is not in 0 to {shards - 1}")
    return [(seed, fr) for seed in range(index, episodes, shards) for fr in FRICTIONS]


def shard_file(out: Path, index: int) -> Path:
    return out / f"shard_{index:04d}.json"


def write_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{socket.gethostname()}.{os.getpid()}")
    tmp.write_text(json.dumps(value) + "\n")
    os.replace(tmp, path)


def merge_rows(parts: list[dict], shards: int, episodes: int) -> list[dict]:
    """All rows in the order of the benchmark. Raises when a shard or an episode is missing or double."""
    have = sorted(p["index"] for p in parts)
    if have != list(range(shards)):
        raise ValueError(f"missing or double shards: got {have}, want 0 to {shards - 1}")
    rows = {(r["finger_friction"], r["seed"]): r for p in parts for r in p["rows"]}
    order = [(fr, s) for fr in FRICTIONS for s in range(episodes)]
    if sorted(rows, key=str) != sorted(order, key=str) or sum(len(p["rows"]) for p in parts) != len(order):
        raise ValueError(f"the shards hold {len(rows)} different episodes, want {len(order)}")
    return [rows[k] for k in order]


def compare(rows: list[dict], reference: list[dict]) -> dict:
    """Episode by episode: equal in every field, equal outcome, and the largest difference of the lift height."""
    if len(rows) != len(reference):
        raise ValueError(f"{len(rows)} rows against {len(reference)} in the reference")
    same = sum(a == b for a, b in zip(rows, reference))
    keys = ("seed", "finger_friction", "success", "failure_mode")
    outcome = sum(all(a[k] == b[k] for k in keys) for a, b in zip(rows, reference))
    return {"episodes": len(rows), "identical_rows": same, "same_outcome": outcome,
            "lift_difference_max_m": max(abs(a["lift_m"] - b["lift_m"]) for a, b in zip(rows, reference))}


def run(a) -> int:
    from real2sim2real.plugins.robot_openarm import run_episode

    index = shard_index(a.index)
    t0 = time.time()
    rows = [run_episode(a.scene, seed, 0.0 if seed == 0 else JITTER_M, fr)
            for seed, fr in shard_jobs(index, a.shards, a.episodes)]
    write_atomic(shard_file(a.out, index), {"index": index, "host": socket.gethostname(), "start": t0,
                                            "seconds": time.time() - t0, "rows": rows})
    print(f"shard {index}: {len(rows)} episodes, {sum(r['success'] for r in rows)} successes, "
          f"{time.time() - t0:.1f} s", flush=True)
    return 0


def merge(a) -> int:
    parts = [json.loads(p.read_text()) for p in sorted(a.out.glob("shard_*.json"))]
    rows = merge_rows(parts, a.shards, a.episodes)
    table = [{"finger_friction": fr, "episodes": a.episodes,
              "successes": sum(r["success"] for r in rows if r["finger_friction"] == fr)} for fr in FRICTIONS]
    value = {"table": table, "work_seconds": sum(p["seconds"] for p in parts), "rows": rows}
    if a.reference:
        value["against_reference"] = compare(rows, json.loads(a.reference.read_text())["rows"])
    write_atomic(a.out / "merged.json", value)
    print(json.dumps({k: v for k, v in value.items() if k != "rows"}), flush=True)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("command", choices=("run", "merge"))
    ap.add_argument("--scene", type=Path, default=Path("/scene"))
    ap.add_argument("--out", type=Path, default=Path("/results"))
    ap.add_argument("--index", type=int)
    ap.add_argument("--shards", type=int, default=50)
    ap.add_argument("--episodes", type=int, default=50)
    ap.add_argument("--reference", type=Path)
    a = ap.parse_args(argv)
    return (run if a.command == "run" else merge)(a)


if __name__ == "__main__":
    sys.exit(main())
