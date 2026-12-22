# SPDX-License-Identifier: Apache-2.0
"""Run twin_vo's offline runner (kitti_runner, no ROS) on many sequence views in parallel (own code).

Each run is one process pinned to one core with `taskset`: GTSAM's TBB threads would otherwise take every core of
the node, and 64 runs side by side then slow each other down (measured: 41 cores busy, 4 times slower).

    python -m integrations.stereo_vo.run_twin_vo --views $STEREO_VO_WS/seq/drone/*/ --modes ba pnp \
        --out $STEREO_VO_WS/runs/JOB/twin_vo --workers 64

Modes: ba = bundle adjustment on (config default), pnp = `--no-ba` (PnP motion only, src/kitti_runner.cpp:40-41).
Output: OUT/NAME_MODE.txt (frame index + 3 x 4 camera-to-world per line, src/trajectory_writer.cpp:17-24)
and OUT/runs.jsonl, one record per run: exit code, wall time, frames, PnP failures, window restarts.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import pathlib
import re
import subprocess
import time


def runner_path() -> pathlib.Path:
    ws = pathlib.Path(os.environ.get("STEREO_VO_WS", pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")) / "stereo_vo"))
    return ws.expanduser() / "ws" / "install" / "twin_vo" / "lib" / "twin_vo" / "kitti_runner"


_CORE: int | None = None   # the core of this worker process, set once by _init_worker


def _init_worker(cores) -> None:
    global _CORE
    _CORE = cores.get()


def calib_with(view: pathlib.Path, out_dir: pathlib.Path, overrides: dict) -> pathlib.Path:
    """calib.yaml of the view, with some keys replaced (for example max_stereo_factors); written into out_dir."""
    if not overrides:
        return view / "calib.yaml"
    lines = (view / "calib.yaml").read_text().splitlines()
    for key, value in overrides.items():
        hits = [i for i, line in enumerate(lines) if line.startswith(f"{key}:")]
        if not hits:
            raise SystemExit(f"{key} is not a key of {view / 'calib.yaml'}")
        lines[hits[0]] = f"{key}: {value}"
    path = out_dir / "calib" / f"{view.name}.yaml"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    return path


def run_one(args: tuple[str, str, str, dict]) -> dict:
    view, mode, out_dir, overrides = args
    core = _CORE if _CORE is not None else 0
    view_p, out_p = pathlib.Path(view), pathlib.Path(out_dir)
    traj = out_p / f"{view_p.name}_{mode}.txt"
    tmp = out_p / f"{view_p.name}_{mode}.{os.getpid()}.tmp"   # renamed when the run ends: never half a file
    cmd = ["taskset", "-c", str(core), str(runner_path()), "--sequence", str(view_p),
           "--calib", str(calib_with(view_p, out_p, overrides)), "--output", str(tmp)]
    if mode == "pnp":
        cmd.append("--no-ba")
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1")
    start = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    seconds = time.perf_counter() - start
    done = re.search(r"Done: (\d+) frames in ([0-9.]+) s", proc.stdout)
    if tmp.exists():
        tmp.replace(traj)
    return {"sequence": view_p.name, "mode": mode, "method": f"twin_vo_{mode}", "exit": proc.returncode,
            "wall_s": round(seconds, 3), "frames": int(done.group(1)) if done else 0,
            "runner_s": float(done.group(2)) if done else float("nan"),
            "pnp_failed": proc.stderr.count("PnP failed"), "restarts": proc.stderr.count("bundle adjustment restarted"),
            "trajectory": str(traj), "stderr_tail": proc.stderr.strip().splitlines()[-1:] if proc.returncode else []}


def finished(log: pathlib.Path) -> set[tuple[str, str]]:
    """(sequence, mode) of the runs in `log` that exited 0 and wrote one line per frame."""
    out = set()
    if not log.exists():
        return out
    for line in log.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        traj = pathlib.Path(r.get("trajectory", ""))
        if r.get("exit") == 0 and r.get("frames", 0) > 0 and traj.exists() and \
                sum(1 for _ in traj.open()) == r["frames"]:
            out.add((r["sequence"], r["mode"]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--views", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--modes", nargs="+", choices=("ba", "pnp"), default=["ba", "pnp"])
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                    help="replace keys of calib.yaml, for example max_stereo_factors=500")
    args = ap.parse_args()
    overrides = dict(item.split("=", 1) for item in args.set)
    if not runner_path().exists():
        raise SystemExit(f"no kitti_runner at {runner_path()}: run integrations/stereo_vo/build.sh")
    args.out.mkdir(parents=True, exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))
    jobs = [(str(v), m) for v in args.views for m in args.modes if (v / "calib.yaml").exists()]
    # Resume after a preemption: a run is finished when its record is in runs.jsonl and its file has every frame.
    done = finished(args.out / "runs.jsonl")
    jobs = [(v, m) for v, m in jobs if (pathlib.Path(v).name, m) not in done]
    workers = max(1, min(args.workers, len(cores), len(jobs)))
    tasks = [(v, m, str(args.out), overrides) for v, m in jobs]
    start = time.time()
    ctx = mp.get_context("spawn")
    queue = ctx.Manager().Queue()
    for c in cores[:workers]:          # each worker process takes one core of its own
        queue.put(c)
    with ctx.Pool(workers, initializer=_init_worker, initargs=(queue,)) as pool, \
            (args.out / "runs.jsonl").open("a") as fh:
        for rec in pool.imap_unordered(run_one, tasks):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print(json.dumps({"runs": len(tasks), "workers": workers, "seconds": round(time.time() - start, 1)}))


if __name__ == "__main__":
    main()
