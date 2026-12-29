"""Plans and runs the experiments of the lesson on one GPU node (ours, Apache-2.0). Standard library only.

Subcommands:
  plan-bench   a short throughput test: several runs per GPU at once, with and without CUDA MPS
  plan-sweep   every alpha of the assignment for each algorithm and task, with the given seeds
  select       the best alpha of each (algorithm, task) from the selection seeds only
  launch       runs a plan: a fixed number of processes per GPU, the next run starts when a slot is free
  bench-summary  steps per second of the runs of a plan-bench test
The reported success rates come from the other seeds of the selected alpha, so the choice does not see them.

Each run is one call of the course script src/scripts/run.py. It writes exp/<group>/<run name>/eval.csv,
train.csv, flags.json, log.pkl and agent.pt below the working folder.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LESSON = Path(__file__).resolve().parent
TASKS = {
    "cube": "cube-single-play-singletask-task1-v0",
    "antsoccer": "antsoccer-arena-navigate-singletask-task1-v0",
}
# Start values of the assignment PDF (Sections 2.2, 3.2 and 4.4): alpha for each algorithm and task.
ALPHAS = {
    ("sacbc", "cube"): [30, 100, 300, 1000],
    ("sacbc", "antsoccer"): [1, 3, 10, 30],
    ("iql", "cube"): [1, 3, 10],
    ("iql", "antsoccer"): [1, 3, 10],
    ("fql", "cube"): [30, 100, 300, 1000],
    ("fql", "antsoccer"): [1, 3, 10, 30],
}


def run_name(seed: int, algo: str, env_name: str, alpha: float) -> str:
    """The folder name that run.py gives a run (get_run_name, with --alpha and without --expectile)."""
    return f"sd{seed}_{algo}_{env_name}_a{float(alpha)}"


def spec(group: str, algo: str, task: str, alpha: float, seed: int, steps: int, eval_interval: int,
         eval_episodes: int, gpu: int | None = None, env: dict | None = None) -> dict:
    env_name = TASKS[task]
    args = [f"--run_group={group}", f"--base_config={algo}", f"--env_name={env_name}", f"--seed={seed}",
            f"--alpha={float(alpha)}", f"--training_steps={steps}", f"--eval_interval={eval_interval}",
            f"--log_interval={min(10000, eval_interval)}", f"--num_eval_trajectories={eval_episodes}"]
    out = {"name": f"{group}/{run_name(seed, algo, env_name, alpha)}", "group": group, "algo": algo, "task": task,
           "alpha": float(alpha), "seed": seed, "args": args}
    if gpu is not None:
        out["gpu"] = gpu
    if env:
        out["env"] = env
    return out


def write_plan(path: str, specs: list[dict]) -> None:
    with open(path, "w") as f:
        for s in specs:
            f.write(json.dumps(s) + "\n")
    print(f"[plan] {len(specs)} runs -> {path}")


def read_eval(run_dir: Path) -> list[tuple[int, float]]:
    with open(run_dir / "eval.csv") as f:
        return [(int(r["step"]), float(r["eval/success_rate"])) for r in csv.DictReader(f)]


def cmd_plan_bench(a) -> None:
    """Runs per GPU from --layout, e.g. "8:mps 16:mps 24:mps 16:plain". Algorithms and tasks rotate."""
    specs, k = [], 0
    combos = [(al, t) for al in ("sacbc", "iql", "fql") for t in ("cube", "antsoccer")]
    for gpu, item in enumerate(a.layout.split()):
        n, mode = item.split(":")
        env = None if mode == "mps" else {"CUDA_MPS_PIPE_DIRECTORY": None}
        for j in range(int(n)):
            algo, task = combos[k % len(combos)]
            k += 1
            alpha = ALPHAS[(algo, task)][0]
            s = spec(f"bench_gpu{gpu}_{n}{mode}", algo, task, alpha, j, a.steps, a.steps, a.eval_episodes, gpu, env)
            specs.append(s)
    write_plan(a.out, specs)


def cmd_plan_sweep(a) -> None:
    specs = [spec("sweep", algo, task, alpha, seed, a.steps, a.eval_interval, a.eval_episodes)
             for (algo, task), alphas in ALPHAS.items() for alpha in alphas for seed in a.seeds]
    write_plan(a.out, specs)


def selection_score(curve: list[tuple[int, float]], last: int) -> float:
    """Mean success of the last `last` evaluations of one run."""
    return sum(s for _, s in curve[-last:]) / min(last, len(curve))


def cmd_select(a) -> None:
    """Best alpha of each (algo, task): the highest mean over the sweep seeds of the last 3 evaluations.
    A tie goes to the alpha that comes first in ALPHAS."""
    exp = Path(a.exp)
    out = {"rule": f"mean over the selection seeds of the mean success of the last {a.last} evaluations",
           "seeds": a.seeds, "choices": {}}
    for (algo, task), alphas in ALPHAS.items():
        rows = []
        for alpha in alphas:
            scores = []
            for seed in a.seeds:
                d = exp / "sweep" / run_name(seed, algo, TASKS[task], alpha)
                if (d / "eval.csv").exists():
                    scores.append(selection_score(read_eval(d), a.last))
            rows.append({"alpha": float(alpha), "scores": scores,
                         "mean": sum(scores) / len(scores) if scores else float("nan")})
        valid = [r for r in rows if r["scores"]]
        best = max(valid, key=lambda r: r["mean"]) if valid else None
        out["choices"][f"{algo}/{task}"] = {"alpha": best["alpha"] if best else None, "sweep": rows}
        print(f"[select] {algo:5s} {task:9s} alpha {best['alpha'] if best else None}  "
              + "  ".join(f"{r['alpha']:g}:{r['mean']:.3f}" for r in rows))
    Path(a.out).write_text(json.dumps(out, indent=1))




def cmd_launch(a) -> int:
    """Runs a plan in the current folder. Each GPU gets --slots processes at a time. Each process gets
    --threads CPU threads. Events go to launch.jsonl. Exit code 1 if a run failed."""
    plan = [json.loads(line) for line in open(a.plan) if line.strip()]
    logdir = Path("logs")
    logdir.mkdir(exist_ok=True)
    events = open("launch.jsonl", "a")
    script = str(LESSON / "src" / "scripts" / "run.py")
    pending, running, failed = list(plan), [], 0
    used = {g: 0 for g in range(a.gpus)}

    def log(**kw):
        events.write(json.dumps({"time": time.time(), **kw}) + "\n")
        events.flush()

    def free_gpu(item):
        if "gpu" in item:
            return item["gpu"] if used[item["gpu"]] < a.slots else None
        g = min(used, key=used.get)
        return g if used[g] < a.slots else None

    while pending or running:
        started = True
        while started and pending:
            started = False
            for i, item in enumerate(pending):
                g = free_gpu(item)
                if g is None:
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g), OMP_NUM_THREADS=str(a.threads),
                           MKL_NUM_THREADS=str(a.threads), OPENBLAS_NUM_THREADS=str(a.threads))
                for k, v in item.get("env", {}).items():
                    if v is None:
                        env.pop(k, None)
                    else:
                        env[k] = str(v)
                out = open(logdir / (item["name"].replace("/", "__") + ".log"), "a")
                proc = subprocess.Popen([sys.executable, script, "--which_gpu=0", *item["args"]], env=env,
                                        stdout=out, stderr=subprocess.STDOUT)
                used[g] += 1
                running.append((proc, item, g, time.time(), out))
                log(event="start", name=item["name"], gpu=g, pid=proc.pid)
                pending.pop(i)
                started = True
                break
        time.sleep(2)
        for entry in list(running):
            proc, item, g, t0, out = entry
            if proc.poll() is None:
                continue
            out.close()
            running.remove(entry)
            used[g] -= 1
            failed += proc.returncode != 0
            log(event="end", name=item["name"], gpu=g, code=proc.returncode, seconds=round(time.time() - t0, 1))
            print(f"[launch] {item['name']} gpu {g} exit {proc.returncode} after {time.time() - t0:.0f} s", flush=True)
    events.close()
    return 1 if failed else 0


TQDM = re.compile(r"(\d+)/(\d+) \[(?:(\d+):)?(\d+):(\d+)<")


def cmd_bench_summary(a) -> None:
    """Steady training speed of each bench run (steps/s between 30 % and 100 % of its steps, from the tqdm
    lines of its log, so start-up and compilation do not count) and the sum for each GPU and layout."""
    runs = {}
    for line in open(Path(a.run) / "launch.jsonl"):
        e = json.loads(line)
        if e["event"] == "end":
            runs[e["name"]] = e
    per_layout = {}
    for name, e in sorted(runs.items()):
        text = (Path(a.run) / "logs" / (name.replace("/", "__") + ".log")).read_text(errors="replace")
        pts = [(int(m[0]), int(m[1]), 3600 * int(m[2] or 0) + 60 * int(m[3]) + int(m[4])) for m in TQDM.findall(text)]
        if len(pts) < 2 or e["code"] != 0:
            continue
        total = pts[-1][1]
        p1 = next(p for p in pts if p[0] >= 0.3 * total)
        p2 = pts[-1]
        rate = (p2[0] - p1[0]) / max(1, p2[2] - p1[2])
        layout = name.split("/")[0]
        per_layout.setdefault(layout, {"gpu": e["gpu"], "runs": 0, "steps_per_s": 0.0, "by_algo": {}})
        d = per_layout[layout]
        d["runs"] += 1
        d["steps_per_s"] += rate
        parts = name.split("/")[1].split("_")
        key = parts[1] + "_" + parts[2].split("-")[0]  # algorithm_task
        d["by_algo"].setdefault(key, []).append(round(rate, 1))
    for d in per_layout.values():
        d["steps_per_s"] = round(d["steps_per_s"], 1)
        d["per_run_mean"] = round(d["steps_per_s"] / max(1, d["runs"]), 1)
    Path(a.out).write_text(json.dumps(per_layout, indent=1))
    for k, d in per_layout.items():
        print(f"[bench] {k}: {d['runs']} runs, {d['steps_per_s']} steps/s on GPU {d['gpu']}, {d['per_run_mean']} each")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("plan-bench")
    b.add_argument("--layout", default="8:mps 16:mps 24:mps 16:plain")
    b.add_argument("--steps", type=int, default=15000)
    b.add_argument("--eval-episodes", type=int, default=5)
    b.add_argument("--out", required=True)
    s = sub.add_parser("plan-sweep")
    s.add_argument("--seeds", type=int, nargs="+", required=True)
    s.add_argument("--steps", type=int, default=1_000_000)
    s.add_argument("--eval-interval", type=int, default=100_000)
    s.add_argument("--eval-episodes", type=int, default=50)
    s.add_argument("--out", required=True)
    s = sub.add_parser("select")
    s.add_argument("--exp", required=True)
    s.add_argument("--seeds", type=int, nargs="+", required=True)
    s.add_argument("--last", type=int, default=3)
    s.add_argument("--out", required=True)
    s = sub.add_parser("launch")
    s.add_argument("--plan", required=True)
    s.add_argument("--gpus", type=int, required=True)
    s.add_argument("--slots", type=int, required=True)
    s.add_argument("--threads", type=int, default=1)
    s = sub.add_parser("bench-summary")
    s.add_argument("--run", required=True)
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    return {"bench-summary": cmd_bench_summary, "plan-bench": cmd_plan_bench, "plan-sweep": cmd_plan_sweep,
            "select": cmd_select, "launch": cmd_launch}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
