"""Run the real ViPE on every drone video, several processes on each GPU of the node.

    $PY -m integrations.vipe.drone.run_vipe --vipe-src SRC --videos VIDEOS --out OUT [--per-gpu auto]

$PY and SRC are the upstream environment and source copy of slurms/vipe_upstream.sh. Each run is one child
process of integrations/vipe/upstream_run.py ("child"), so the settings and the run-time patches are the same
as in Task 10. The submodule stays unchanged. Settings:

  dense   upstream_run.SETTINGS["dense"]: default pipeline, focal length free, MoGe-2 prior, dense depth
  fixedK  upstream_run.SETTINGS["fixedK"]: pose_only, focal length fixed at the GeoCalib value
  gtK     pose_only, focal length fixed at the true value. A run-time patch replaces the GeoCalib field of
          view by the true one (the variable VIPE_DRONE_FOVY_DEG); nothing else changes

Order: all dense runs first, then fixedK, then gtK. A finished run (run.json with exit 0) is not run again.

GPU memory: phase "calibrate" runs one process on each GPU and records the peak memory of each process
(nvidia-smi). Phase "fill" then starts per_gpu = floor(TARGET x GPU memory / peak) processes on each GPU, so that
60 to 80 % of the memory is in use. OUT/_timeline.jsonl holds one line for each run: GPU, slot, phase, start, end.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

from integrations.vipe import upstream_run as U

TARGET_MEMORY = 0.7
SETTINGS = ("dense", "fixedK", "gtK")
GTK_OVERRIDES = ["pipeline=pose_only", "pipeline.output.save_slam_map=true", "pipeline.slam.optimize_intrinsics=false"]


def overrides(setting: str) -> list[str]:
    if setting == "gtK":
        return list(GTK_OVERRIDES)
    return list(U.SETTINGS[setting]["overrides"])


def gpus() -> list[dict]:
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.total,name", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    rows = [r.split(", ") for r in out.strip().splitlines()]
    return [{"index": int(r[0]), "memory_mib": float(r[1]), "name": r[2]} for r in rows]


def gpu_memory_by_pid() -> dict[int, float]:
    out = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    ).stdout
    mem = {}
    for line in out.strip().splitlines():
        try:
            pid, used = line.split(", ")
            mem[int(pid)] = float(used)
        except ValueError:
            continue
    return mem


def finished(folder: Path) -> bool:
    f = folder / "run.json"
    return f.exists() and json.loads(f.read_text()).get("exit_code") == 0


def discover(videos: Path) -> list[dict]:
    out = []
    for meta in sorted(videos.glob("*/meta.json")):
        m = json.loads(meta.read_text())
        out.append({"name": m["name"], "video": str(meta.parent / f"{m['name']}.mp4"), "fovy_deg": m["fovy_deg"]})
    return out


class Runner:
    def __init__(self, a):
        self.a = a
        self.lock = threading.Lock()
        self.peak: dict[int, float] = {}  # pid -> peak MiB
        self.live: dict[int, dict] = {}  # pid -> task
        self.stop = threading.Event()
        self.timeline = a.out / "_timeline.jsonl"
        self.failures = 0
        self.successes = 0

    def monitor(self) -> None:
        while not self.stop.is_set():
            mem = gpu_memory_by_pid()
            with self.lock:
                for pid, used in mem.items():
                    if pid in self.live:
                        self.peak[pid] = max(self.peak.get(pid, 0.0), used)
            time.sleep(2.0)

    def run_one(self, task: dict, gpu: int, slot: int, phase: str, threads: int) -> dict:
        a = self.a
        folder = a.out / task["name"] / task["setting"]
        folder.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "integrations.vipe.drone.run_vipe", "child", str(a.vipe_src), task["setting"],
               f"streams.base_path={task['video']}", f"pipeline.output.path={folder}", *overrides(task["setting"])]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS=str(threads), MKL_NUM_THREADS=str(threads))
        if task["setting"] == "gtK":
            env["VIPE_DRONE_FOVY_DEG"] = str(task["fovy_deg"])
        start = time.time()
        with open(folder / "run.log", "w") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
            with self.lock:
                self.live[proc.pid] = task
            code = proc.wait()
        end = time.time()
        with self.lock:
            self.live.pop(proc.pid, None)
            peak = self.peak.pop(proc.pid, None)
        record = {
            "name": task["name"], "setting": task["setting"], "overrides": overrides(task["setting"]),
            "small_priorda": task["setting"] == "dense", "gt_fovy_patch": task["setting"] == "gtK",
            "slurm_job": os.environ.get("SLURM_JOB_ID", "local"), "exit_code": code,
            "seconds": round(end - start, 1), "gpu": gpu, "slot": slot, "phase": phase,
            "peak_gpu_mib": peak, "start": start, "end": end,
        }
        (folder / "run.json").write_text(json.dumps(record, indent=2))
        with self.lock:
            with open(self.timeline, "a") as f:
                f.write(json.dumps(record) + "\n")
            self.successes += code == 0
            self.failures += code != 0
        return record

    def phase(self, tasks: list[dict], per_gpu: int, gpu_list: list[dict], phase: str, deadline: float) -> list[dict]:
        q: queue.Queue = queue.Queue()
        for t in tasks:
            q.put(t)
        slots = [(g["index"], s) for g in gpu_list for s in range(per_gpu)]
        threads = max(1, len(os.sched_getaffinity(0)) // max(1, len(slots)))
        done: list[dict] = []

        def worker(gpu: int, slot: int) -> None:
            while time.time() < deadline:
                try:
                    t = q.get_nowait()
                except queue.Empty:
                    return
                if self.failures >= 6 and self.successes == 0:
                    return  # fail fast: the environment is broken, free the node
                rec = self.run_one(t, gpu, slot, phase, threads)
                print(f"[{phase}] gpu{gpu}/{slot} {t['name']} {t['setting']}: exit {rec['exit_code']}, "
                      f"{rec['seconds']} s, peak {rec['peak_gpu_mib']} MiB", flush=True)
                with self.lock:
                    done.append(rec)

        ths = [threading.Thread(target=worker, args=s) for s in slots]
        for th in ths:
            th.start()
        for th in ths:
            th.join()
        return done


def patch_true_fov(fovy_deg: float) -> None:
    """Replace the GeoCalib field of view by the true one (setting gtK). The submodule file stays unchanged."""
    from vipe.pipeline import processors

    original = processors.GeoCalibIntrinsicsProcessor.__init__

    def init(self, *args, **kwargs):
        original(self, *args, **kwargs)
        print(f"gtK: GeoCalib vfov {math.degrees(self.fov_y):.3f} deg replaced by {fovy_deg:.3f} deg", flush=True)
        self.fov_y = math.radians(fovy_deg)

    processors.GeoCalibIntrinsicsProcessor.__init__ = init


def child(src: Path, setting: str, hydra_args: list[str]) -> None:
    """One ViPE run in this process: the patches of the setting, then upstream_run.child (run.py of ViPE)."""
    if setting == "gtK":
        patch_true_fov(float(os.environ["VIPE_DRONE_FOVY_DEG"]))
    U.child(src, "dense" if setting == "dense" else "fixedK", hydra_args)


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "child":
        child(Path(argv[1]), argv[2], argv[3:])
        return 0
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--vipe-src", type=Path, required=True)
    ap.add_argument("--videos", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--settings", nargs="*", default=list(SETTINGS))
    ap.add_argument("--per-gpu", default="auto", help="processes on each GPU in phase fill, or auto")
    ap.add_argument("--max-seconds", type=float, default=float("inf"), help="start no new run after this time")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.max_seconds
    videos = discover(a.videos)
    tasks = [dict(v, setting=s) for s in a.settings for v in videos if not finished(a.out / v["name"] / s)]
    gpu_list = gpus()
    print(f"{len(videos)} videos, {len(tasks)} runs to do, GPUs: {[g['name'] for g in gpu_list]}", flush=True)
    r = Runner(a)
    mon = threading.Thread(target=r.monitor, daemon=True)
    mon.start()
    summary = {"gpus": gpu_list, "phases": []}
    n_cal = len(gpu_list) if a.per_gpu == "auto" else 0
    cal = r.phase(tasks[:n_cal], 1, gpu_list, "calibrate", deadline) if n_cal else []
    if a.per_gpu == "auto":
        peaks = [c["peak_gpu_mib"] for c in cal if c["peak_gpu_mib"]]
        peak = max(peaks) if peaks else 12_000.0
        per_gpu = max(1, min(16, math.floor(TARGET_MEMORY * min(g["memory_mib"] for g in gpu_list) / peak)))
    else:
        per_gpu, peak = int(a.per_gpu), None
    summary["phases"].append({"phase": "calibrate", "per_gpu": 1, "runs": len(cal), "peak_gpu_mib": peak})
    print(f"peak GPU memory of one run: {peak} MiB -> {per_gpu} processes on each GPU", flush=True)
    rest = r.phase(tasks[n_cal:], per_gpu, gpu_list, "fill", deadline)
    summary["phases"].append({"phase": "fill", "per_gpu": per_gpu, "runs": len(rest)})
    r.stop.set()
    summary["failures"], summary["successes"] = r.failures, r.successes
    summary["left"] = len(tasks) - len(cal) - len(rest)
    (a.out / f"_runner_{os.environ.get('SLURM_JOB_ID', 'local')}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary), flush=True)
    return 0 if r.failures == 0 and summary["left"] == 0 else 1


if __name__ == "__main__":
    os.environ.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    sys.exit(main())
