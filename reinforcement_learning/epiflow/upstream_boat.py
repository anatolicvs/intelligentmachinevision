"""Run the upstream EpiFlow code on Safe Boat Navigation: training, evaluation, summary.

The upstream repository has no license. This script copies none of its code: it starts the upstream
entry points as subprocesses, in a work folder outside the repository, and reads the JSON files that
upstream `evaluate_policy.py` writes.

    python -m reinforcement_learning.epiflow.upstream_boat plan
    python -m reinforcement_learning.epiflow.upstream_boat run --work DIR --gpus 4 --per-gpu 10 --cpu 96
    python -m reinforcement_learning.epiflow.upstream_boat summary --work DIR --out FILE.json

Standard library only, so that any Python 3.9+ can start it.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import glob
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field

ENV_ID_BOAT = 30
SEEDS = (0, 1, 2, 3, 4)
# Paper values (arXiv 2602.08054 v-source, Table 1 line 1011, Table 3 lines 1092-1096).
PAPER = {
    "main": {"normalized_return": (0.82, 0.01), "normalized_cost": (0.00, 0.00)},
    "tau0.5": {"return": (-485.86, 0.74), "safety_rate": (0.889, 0.0023), "cost": (1.95, 0.19)},
    "tau0.7": {"return": (-492.36, 0.21), "safety_rate": (0.989, 0.0101), "cost": (0.09, 0.03)},
    "tau0.8": {"return": (-496.01, 0.58), "safety_rate": (0.999, 0.0018), "cost": (0.04, 0.05)},
    "main_tau0.9": {"return": (-496.10, 0.37), "safety_rate": (1.000, 0.0), "cost": (0.0, 0.0)},
}


@dataclass
class Run:
    name: str  # experiment name given to upstream (folder prefix)
    seed: int
    extra: list = field(default_factory=list)


def plan(ablations: bool = True) -> list:
    """The runs of the reproduction: main result, then the lambda and tau sweeps of the paper."""
    runs = [Run("main", s) for s in SEEDS]
    if ablations:
        for lam in ("0.0", "0.1", "0.5", "1.0"):  # Fig. 4 sweeps {0, 0.1, 0.25, 0.5, 1.0}; 0.25 is "main"
            runs += [Run(f"lam{lam}", s, ["--reg_weight", lam]) for s in SEEDS]
        for tau in ("0.5", "0.7", "0.8"):  # Table 3 sweeps {0.5, 0.7, 0.8, 0.9}; 0.9 is "main"
            runs += [Run(f"tau{tau}", s, [f"--config.agent_kwargs.critic_hyperparam={tau}",
                                          f"--config.agent_kwargs.cost_critic_hyperparam={tau}"])
                     for s in SEEDS]
    return runs


def prepare_work(work: str, src: str) -> None:
    """Link the upstream source folders into the work folder (upstream writes ./results)."""
    os.makedirs(os.path.join(work, "logs"), exist_ok=True)
    for name in ("configs", "data", "env", "jaxrl5", "launcher"):
        link = os.path.join(work, name)
        if not os.path.lexists(link):
            os.symlink(os.path.join(src, name), link)


def run_dir_of(work: str, run: Run) -> str | None:
    hits = sorted(glob.glob(os.path.join(work, "results", "BoatRobot", f"{run.name}_*_s{run.seed}_*")))
    hits = [h for h in hits if os.path.exists(os.path.join(h, "model_final.pickle"))]
    return hits[-1] if hits else None


def _env(base: dict, **extra) -> dict:
    env = dict(base)
    env.pop("PYTHONPATH", None)
    env["PYTHONNOUSERSITE"] = "1"
    env["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"
    env.update({k: str(v) for k, v in extra.items()})
    return env


CPU_ENV = {"JAX_PLATFORMS": "cpu", "OMP_NUM_THREADS": 1, "OPENBLAS_NUM_THREADS": 1, "MKL_NUM_THREADS": 1,
           "XLA_FLAGS": "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"}


def train(py: str, work: str, run: Run, gpu: int, max_steps: int | None) -> int:
    if run_dir_of(work, run):
        return 0
    cmd = [py, "launcher/examples/train_offline.py", "--env_id", str(ENV_ID_BOAT),
           "--config", "configs/train_config.py:epiflow", f"--config.seed={run.seed}",
           "--experiment_name", run.name, *run.extra]
    extra = {"CUDA_VISIBLE_DEVICES": gpu, "TQDM_DISABLE": 1}
    if max_steps:
        extra["EPIFLOW_MAX_STEPS"] = max_steps
    log = os.path.join(work, "logs", f"train_{run.name}_s{run.seed}.log")
    with open(log, "w") as f:
        return subprocess.call(cmd, cwd=work, env=_env(os.environ, **extra), stdout=f, stderr=subprocess.STDOUT)


def evaluate(py: str, work: str, run: Run, episodes: int, noise: float) -> int:
    rd = run_dir_of(work, run)
    if rd is None:
        return 1
    out = os.path.join(rd, f"eval_final_noise{noise}.json")
    if os.path.exists(out):
        return 0
    cmd = [py, "launcher/examples/evaluate_policy.py", "--run_dir", rd, "--episodes", str(episodes),
           "--action_noise", str(noise)]
    log = os.path.join(work, "logs", f"eval_{run.name}_s{run.seed}_n{noise}.log")
    with open(log, "w") as f:
        return subprocess.call(cmd, cwd=work, env=_env(os.environ, TQDM_DISABLE=1, **CPU_ENV),
                               stdout=f, stderr=subprocess.STDOUT)


def cmd_run(args) -> int:
    work = os.path.abspath(args.work)
    prepare_work(work, os.path.abspath(args.src))
    runs = plan(not args.no_ablations)
    gpu_slots = [threading.Semaphore(args.per_gpu) for _ in range(args.gpus)]
    cpu_pool = cf.ThreadPoolExecutor(max_workers=args.cpu)
    status = {}
    lock = threading.Lock()
    eval_futures = []

    def job(i: int, run: Run):
        gpu = i % args.gpus
        t0 = time.time()
        with gpu_slots[gpu]:
            rc = train(args.python, work, run, gpu, args.max_steps)
        t1 = time.time()
        with lock:
            status[f"{run.name}_s{run.seed}"] = {"train_rc": rc, "gpu": gpu, "train_s": round(t1 - t0, 1)}
            print(f"[train] {run.name} s{run.seed} gpu{gpu} rc={rc} {t1 - t0:.0f}s", flush=True)
        if rc == 0:
            noises = [0.0] + ([0.05, 0.1, 0.2] if run.name == "main" else [])
            for n in noises:
                eps = args.episodes if n == 0.0 else args.noise_episodes  # Appendix C.2: 100 rollouts
                eval_futures.append(cpu_pool.submit(evaluate, args.python, work, run, eps, n))

    with cf.ThreadPoolExecutor(max_workers=args.gpus * args.per_gpu) as gpool:
        list(gpool.map(lambda p: job(*p), enumerate(runs)))
    rcs = [f.result() for f in eval_futures]
    cpu_pool.shutdown()
    print(f"[eval] {len(rcs)} evaluations, {sum(r != 0 for r in rcs)} failed", flush=True)
    with open(os.path.join(work, "status.json"), "w") as f:
        json.dump(status, f, indent=1)
    return 0 if all(v["train_rc"] == 0 for v in status.values()) else 1


def t_interval(vals: list, conf: float = 0.95) -> tuple:
    """Mean and two-sided t interval over seeds (small-sample)."""
    n = len(vals)
    m = statistics.fmean(vals)
    if n < 2:
        return m, m, m
    sd = statistics.stdev(vals)
    t = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306, 10: 2.262}.get(n, 1.96)
    h = t * sd / math.sqrt(n)
    return m, m - h, m + h


def wilson(k: int, n: int, z: float = 1.959964) -> tuple:
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0.0, c - h), min(1.0, c + h)


def cmd_summary(args) -> int:
    work = os.path.abspath(args.work)
    out = {"source": "upstream EpiFlow 099bda2, launcher/examples/evaluate_policy.py", "variants": {}}
    for name in sorted({r.name for r in plan(True)}):
        per_noise = {}
        for noise in (0.0, 0.05, 0.1, 0.2):
            rows = []
            for seed in SEEDS:
                rd = run_dir_of(work, Run(name, seed))
                fn = rd and os.path.join(rd, f"eval_final_noise{noise}.json")
                if fn and os.path.exists(fn):
                    with open(fn) as f:
                        rows.append(json.load(f))
            if not rows:
                continue
            agg = {"seeds": len(rows), "episodes_per_seed": rows[0]["num_episodes"]}
            for key in ("normalized_return", "normalized_cost", "return", "cost", "safety_rate"):
                vals = [r[key] for r in rows]
                m, lo, hi = t_interval(vals)
                agg[key] = {"mean": m, "std": statistics.pstdev(vals), "t95": [lo, hi], "per_seed": vals}
            n_ep = sum(r["num_episodes"] for r in rows)
            k_safe = sum(round(r["safety_rate"] * r["num_episodes"]) for r in rows)
            p, lo, hi = wilson(k_safe, n_ep)
            agg["safety_rate_pooled"] = {"k": k_safe, "n": n_ep, "p": p, "wilson95": [lo, hi]}
            per_noise[str(noise)] = agg
        if per_noise:
            out["variants"][name] = per_noise
    out["paper"] = PAPER
    st = os.path.join(work, "status.json")
    if os.path.exists(st):
        with open(st) as f:
            out["train_seconds"] = {k: v["train_s"] for k, v in json.load(f).items()}
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v.get("0.0", {}).get("normalized_return", {}).get("mean")
                      for k, v in out["variants"].items()}, indent=1))
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--no-ablations", action="store_true")
    r = sub.add_parser("run")
    r.add_argument("--work", required=True)
    r.add_argument("--src", required=True, help="git archive copy of upstream EpiFlow")
    r.add_argument("--python", required=True, help="Python of the upstream environment")
    r.add_argument("--gpus", type=int, default=1)
    r.add_argument("--per-gpu", type=int, default=4)
    r.add_argument("--cpu", type=int, default=8)
    r.add_argument("--episodes", type=int, default=500)
    r.add_argument("--noise-episodes", type=int, default=100)
    r.add_argument("--max-steps", type=int, default=None)
    r.add_argument("--no-ablations", action="store_true")
    s = sub.add_parser("summary")
    s.add_argument("--work", required=True)
    s.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "plan":
        for run in plan(not args.no_ablations):
            print(run.name, run.seed, " ".join(run.extra))
        return 0
    return cmd_run(args) if args.cmd == "run" else cmd_summary(args)


if __name__ == "__main__":
    sys.exit(main())
