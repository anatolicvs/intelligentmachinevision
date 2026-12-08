"""How many EpiFlow training processes should share one GPU? A throughput and memory benchmark.

    python -m reinforcement_learning.epiflow.bench_gpu --procs 6,12,24 --window 60 --out bench.json

Each count of `--procs` runs on its own GPU, all counts at the same time when the node has enough GPUs.
With fewer GPUs, the counts run in rounds (one count on each GPU in each round). Each process trains our
EpiFlow for `--steps` updates on synthetic data with the shapes of the drone data set (1,000,000 rows,
46 observations, 4 actions) and the drone settings of integrations/drone_mujoco/safe_offline/run.py.
All processes of a round measure in the same wall-clock window of `--window` seconds. Before the window
they load data and warm up. The script reports the updates per second of each GPU (sum over its
processes), the peak GPU memory and the mean GPU use from nvidia-smi.

With --mps the script starts a private CUDA MPS daemon (pipe folder in TMPDIR) for the run and stops it
at the end. Without MPS, processes on one GPU take turns (time slices); with MPS, their kernels can run
at the same time.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
import time


def worker(t_start: float, t_end: float, batch: tuple, out: str) -> int:
    import numpy as np
    import torch

    from reinforcement_learning.epiflow import epiflow as ef

    rng = np.random.default_rng(0)
    n = 1_000_000
    arrays = {"obs": rng.normal(size=(n, 46)).astype(np.float32), "act": rng.uniform(-1, 1, (n, 4)).astype(np.float32),
              "rew": rng.normal(size=n).astype(np.float32), "ell": rng.uniform(-0.5, 1, n).astype(np.float32),
              "next_obs": rng.normal(size=(n, 46)).astype(np.float32), "terminal": np.zeros(n, np.float32)}
    data = ef.OfflineData.from_numpy("cuda", **arrays)
    cfg = ef.EpiFlowConfig(critic_hidden=(256, 256, 256), normalize_obs=True, safety_target="discounted_hj",
                           critic_batch=batch[0], actor_batch=batch[1], z_min=-20.0, z_max=15.0)
    agent = ef.EpiFlow(46, 4, cfg, (cfg.z_min, cfg.z_max), np.zeros(46), np.ones(46)).to("cuda")
    gen = torch.Generator(device="cuda")
    gen.manual_seed(0)
    warm = 0
    while time.time() < t_start or warm < 20:
        agent.update(data, gen)
        warm += 1
    torch.cuda.synchronize()
    t0, steps = time.time(), 0
    while time.time() < t_end:
        agent.update(data, gen)
        steps += 1
    torch.cuda.synchronize()
    with open(out, "w") as f:
        json.dump({"steps": steps, "seconds": time.time() - t0, "late_s": max(0.0, t0 - t_start),
                   "warmup_steps": warm, "max_mem_mib": torch.cuda.max_memory_allocated() / 2**20}, f)
    return 0


def _gpu_count() -> int:
    q = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=False).stdout
    return max(1, sum(line.startswith("GPU ") for line in q.splitlines()))


def _round(counts: list, args, base_env: dict, tmp: str, tag: str) -> list:
    """Run counts[k] processes on GPU k, all at the same time. One result row for each GPU."""
    peak = {}
    stop = threading.Event()

    def sample():
        while not stop.is_set():
            q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used,utilization.gpu",
                                "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False).stdout
            for line in q.strip().splitlines():
                i, mem, util = (int(v) for v in line.split(","))
                p = peak.setdefault(i, {"mem_mib": 0, "util": []})
                p["mem_mib"] = max(p["mem_mib"], mem)
                p["util"].append(util)
            time.sleep(5)

    th = threading.Thread(target=sample, daemon=True)
    th.start()
    procs, t0 = [], time.time()
    t_start = t0 + 45 + 3 * max(counts)
    t_end = t_start + args.window
    for gpu, c in enumerate(counts):
        for k in range(c):
            env = {**base_env, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": "1"}
            fn = os.path.join(tmp, f"{tag}_g{gpu}_p{k}.json")
            procs.append(subprocess.Popen([sys.executable, "-m", "reinforcement_learning.epiflow.bench_gpu",
                                           "--t-start", str(t_start), "--t-end", str(t_end), "--batch", args.batch,
                                           "--out", args.out, "--worker", fn], env=env))
    failed = 0
    for p in procs:
        try:
            failed += p.wait(timeout=max(1.0, t_end + 120 - time.time())) != 0
        except subprocess.TimeoutExpired:
            p.kill()
            failed += 1
    stop.set()
    rows = []
    for gpu, c in enumerate(counts):
        parts = []
        for k in range(c):
            fn = os.path.join(tmp, f"{tag}_g{gpu}_p{k}.json")
            if os.path.exists(fn):
                with open(fn) as f:
                    parts.append(json.load(f))
        pk = peak.get(gpu, {"mem_mib": None, "util": []})
        row = {"gpu": gpu, "procs": c, "finished": len(parts), "peak_mem_mib": pk["mem_mib"],
               "mean_util": sum(pk["util"]) / len(pk["util"]) if pk["util"] else None, "failed_in_round": failed}
        if parts:
            ups = [p["steps"] / p["seconds"] for p in parts]
            row.update(updates_per_s_total=sum(ups), updates_per_s_each=sum(ups) / len(ups),
                       critic_samples_per_s_total=sum(ups) * int(args.batch.split(",")[0]),
                       late_s_max=max(p["late_s"] for p in parts),
                       torch_mem_mib_each=max(p["max_mem_mib"] for p in parts))
        rows.append(row)
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--procs", default="6,12,24")
    ap.add_argument("--window", type=float, default=60.0, help="seconds of the common measuring window")
    ap.add_argument("--t-start", type=float, default=0.0)
    ap.add_argument("--t-end", type=float, default=0.0)
    ap.add_argument("--batch", default="1024,2048", help="critic batch, actor batch")
    ap.add_argument("--out", required=True)
    ap.add_argument("--worker", default="")
    ap.add_argument("--mps", action="store_true", help="run the processes under a private CUDA MPS daemon")
    args = ap.parse_args(argv)
    batch = tuple(int(b) for b in args.batch.split(","))
    if args.worker:
        return worker(args.t_start, args.t_end, batch, args.worker)
    counts = [int(c) for c in args.procs.split(",")]
    tmp = os.path.splitext(args.out)[0] + "_parts"
    os.makedirs(tmp, exist_ok=True)
    base_env = dict(os.environ)
    if args.mps:
        mps_dir = tempfile.mkdtemp(prefix="imv_mps_", dir=os.environ.get("TMPDIR", "/tmp"))
        base_env.update(CUDA_MPS_PIPE_DIRECTORY=os.path.join(mps_dir, "pipe"),
                        CUDA_MPS_LOG_DIRECTORY=os.path.join(mps_dir, "log"))
        os.makedirs(base_env["CUDA_MPS_PIPE_DIRECTORY"])
        os.makedirs(base_env["CUDA_MPS_LOG_DIRECTORY"])
        if subprocess.run(["nvidia-cuda-mps-control", "-d"], env=base_env, check=False).returncode != 0:
            print("[bench] the MPS daemon did not start", flush=True)
            return 1
    ngpu = _gpu_count()
    t0 = time.time()
    res = {"batch": batch, "mps": args.mps, "window_s": args.window, "gpus_on_node": ngpu, "rows": []}
    try:
        for r, i in enumerate(range(0, len(counts), ngpu)):
            res["rows"] += _round(counts[i:i + ngpu], args, base_env, tmp, f"r{r}")
    finally:
        if args.mps:
            subprocess.run(["nvidia-cuda-mps-control"], input="quit\n", text=True, env=base_env, check=False)
    res["wall_s"] = time.time() - t0
    with open(args.out, "w") as f:
        json.dump(res, f, indent=1)
    for row in res["rows"]:
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
