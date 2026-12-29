"""Collects the runs of one experiment folder into result files and figures (ours, Apache-2.0).

Reads RUN/exp/sweep/<run>/eval.csv and train.csv, RUN/selection.json, RUN/run_info_*.json, RUN/stages.jsonl,
RUN/gpu_util.csv and RUN/cpu_load.csv. Writes:
  OUT/summary.json   success of each (algorithm, task) at the selected alpha over the report seeds (seeds that
                     the alpha selection did not see) with a 95 % interval, the full alpha sweep over all seeds,
                     training statistics at the last step, GPU and CPU use, throughput
  OUT/curves.csv     one row for each evaluation of each run
  FIG/success_curves.png, FIG/alpha_sweep.png

The interval resamples whole seeds (a cluster bootstrap, reinforcement_learning/openrlhf/stats.py): the 50
episodes of one seed share one trained policy, so they are not independent.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "openrlhf"))
from experiments import ALPHAS, TASKS  # noqa: E402
from stats import cluster_bootstrap  # noqa: E402

ALGO_NAMES = {"sacbc": "SAC+BC", "iql": "IQL", "fql": "FQL"}
COLORS = {"sacbc": "#246bce", "iql": "#147a68", "fql": "#a23b78"}


def read_csv(path: Path) -> list[dict]:
    with open(path) as f:
        return list(csv.DictReader(f))


def parse_name(name: str) -> dict:
    """sd<seed>_<algo>_<env>_a<alpha> -> fields."""
    seed, rest = name.split("_", 1)
    algo, rest = rest.split("_", 1)
    env, alpha = rest.rsplit("_a", 1)
    task = next(k for k, v in TASKS.items() if v == env)
    return {"seed": int(seed[2:]), "algo": algo, "task": task, "alpha": float(alpha)}


def collect(run: Path, group: str) -> list[dict]:
    runs = []
    for d in sorted((run / "exp" / group).glob("sd*")):
        if not (d / "eval.csv").exists():
            continue
        info = parse_name(d.name)
        ev = [(int(r["step"]), float(r["eval/success_rate"])) for r in read_csv(d / "eval.csv")]
        train = read_csv(d / "train.csv") if (d / "train.csv").exists() else []
        last = {k: float(v) for k, v in train[-1].items() if v not in ("", None)} if train else {}
        runs.append({**info, "group": group, "eval": ev, "last_train": last,
                     "completed": (d / "agent.pt").exists()})
    return runs


def interval(values: list[float], n_episodes: int, seed: int = 0) -> dict:
    """Pooled success of all seeds and a 95 % cluster-bootstrap interval over seeds."""
    groups = [[1.0] * round(v * n_episodes) + [0.0] * (n_episodes - round(v * n_episodes)) for v in values]
    point, lo, hi = cluster_bootstrap(groups, n_boot=10000, seed=seed)
    return {"success": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)], "seeds": len(values),
            "per_seed": [round(v, 4) for v in values]}


def gpu_cpu_use(run: Path) -> dict:
    out = {}
    if (run / "gpu_util.csv").exists():
        util, mem, total = defaultdict(list), defaultdict(list), {}
        for r in read_csv(run / "gpu_util.csv"):
            try:
                g = int(r[" index"])
                u = float(r[" utilization.gpu [%]"].split()[0])
                m = float(r[" memory.used [MiB]"].split()[0])
                total[g] = float(r[" memory.total [MiB]"].split()[0])
            except (KeyError, ValueError, AttributeError):
                continue
            if m > 1024:  # samples while runs hold the GPU (not the tests at the start)
                util[g].append(u)
                mem[g].append(m)
        out["per_gpu"] = {str(g): {"util_mean_percent": round(float(np.mean(util[g])), 1),
                               "mem_mean_gib": round(float(np.mean(mem[g])) / 1024, 1),
                               "mem_max_gib": round(float(np.max(mem[g])) / 1024, 1),
                               "mem_total_gib": round(total[g] / 1024, 1), "samples": len(util[g])} for g in util}
    if (run / "cpu_load.csv").exists():
        busy = [float(r["cpu_busy_percent"]) for r in read_csv(run / "cpu_load.csv")]
        if busy:
            out["cpu_busy_mean_percent"] = round(float(np.mean(busy)), 1)
    return out


def throughput(run: Path) -> dict:
    """Training steps of all runs of a launch stage divided by the wall time of that stage."""
    out = {}
    if not (run / "stages.jsonl").exists():
        return out
    stages = [json.loads(line) for line in open(run / "stages.jsonl")]
    secs = sum(s["seconds"] for s in stages if s["stage"] == "sweep")
    n = len(list((run / "exp" / "sweep").glob("sd*/agent.pt")))
    if secs and n:
        steps = n * json.loads((sorted(run.glob("run_info_*.json"))[-1]).read_text())["steps"]
        out = {"runs": n, "wall_hours": round(secs / 3600, 2), "train_steps_per_s_node": round(steps / secs, 1)}
    return out


def plot(final: list[dict], sweep: list[dict], selection: dict, fig: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig.mkdir(parents=True, exist_ok=True)
    f, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    plotted_final_seeds = set()
    for ax, task in zip(axes, TASKS):
        for algo in ALGO_NAMES:
            rs = [r for r in final if r["algo"] == algo and r["task"] == task]
            comp = [r for r in rs if r["completed"]]
            rs = comp if comp else rs
            if not rs:
                continue
            n_pts = min(len(r["eval"]) for r in rs)
            if n_pts == 0:
                continue
            steps = [s for s, _ in rs[0]["eval"][:n_pts]]
            y = np.array([[v for _, v in r["eval"][:n_pts]] for r in rs])
            plotted_final_seeds.update(r["seed"] for r in rs)
            m = y.mean(0)
            se = y.std(0, ddof=1) / np.sqrt(len(y)) if len(y) > 1 else np.zeros_like(m)
            ax.plot(np.array(steps) / 1e6, m, color=COLORS[algo],
                    label=f"{ALGO_NAMES[algo]} (alpha {rs[0]['alpha']:g})")
            ax.fill_between(np.array(steps) / 1e6, m - 1.96 * se, m + 1.96 * se, color=COLORS[algo], alpha=0.15)
        ax.set_title(TASKS[task], fontsize=9)
        ax.set_xlabel("training steps (millions)")
        ax.grid(alpha=0.3)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=8, loc="lower right" if task == "cube" else "upper left")
    axes[0].set_ylabel("success rate")
    axes[0].set_ylim(-0.02, 1.02)
    f.suptitle(f"Final seeds: mean and 95 % band (normal approximation over {len(plotted_final_seeds)} seeds)",
               fontsize=10)
    f.tight_layout()
    f.savefig(fig / "success_curves.png", dpi=130)
    plt.close(f)

    f, axes = plt.subplots(2, 3, figsize=(12, 6), sharey=True)
    for row, task in enumerate(TASKS):
        for col, algo in enumerate(ALGO_NAMES):
            ax = axes[row, col]
            alphas = ALPHAS[(algo, task)]
            cmap = plt.get_cmap("viridis")
            for k, alpha in enumerate(alphas):
                rs = [r for r in sweep if r["algo"] == algo and r["task"] == task and r["alpha"] == alpha]
                if not rs:
                    continue
                n_pts = min(len(r["eval"]) for r in rs)
                if n_pts == 0:
                    continue
                steps = np.array([s for s, _ in rs[0]["eval"][:n_pts]]) / 1e6
                y = np.array([[v for _, v in r["eval"][:n_pts]] for r in rs])
                chosen = selection.get(f"{algo}/{task}", {}).get("alpha") == float(alpha)
                ax.plot(steps, y.mean(0), color=cmap(k / max(1, len(alphas) - 1)), lw=2.5 if chosen else 1.2,
                        label=f"alpha {alpha:g}" + (" (selected)" if chosen else ""))
            ax.set_title(f"{ALGO_NAMES[algo]}, {task}", fontsize=9)
            ax.grid(alpha=0.3)
            if ax.get_legend_handles_labels()[0]:
                ax.legend(fontsize=7)
            if row == 1:
                ax.set_xlabel("training steps (millions)")
        axes[row, 0].set_ylabel("success rate")
    f.suptitle(f"Alpha sweep: mean over {len(set(r['seed'] for r in sweep))} seeds (thick line: the selected alpha)",
               fontsize=10)
    f.tight_layout()
    f.savefig(fig / "alpha_sweep.png", dpi=130)
    plt.close(f)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fig", required=True)
    p.add_argument("--selection", default=None, help="optional path to selection.json (default RUN/selection.json)")
    a = p.parse_args(argv)
    run, out = Path(a.run), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads(sorted(run.glob("run_info_*.json"))[-1].read_text())
    n_ep = int(info["eval_episodes"])
    sweep = collect(run, "sweep")
    sel_path = Path(a.selection) if a.selection else (run / "selection.json")
    sel = json.loads(sel_path.read_text())
    selection = sel["choices"]
    report_seeds = {int(x) for x in info["report_seeds"].split()}
    final = [r for r in sweep if r["seed"] in report_seeds
             and r["alpha"] == selection.get(f"{r['algo']}/{r['task']}", {}).get("alpha")]

    summary = {"source": "report.py over one run folder; numbers are success rates over evaluation episodes",
               "eval_episodes_per_point": n_ep, "steps": info["steps"], "final": {}, "sweep": {},
               "selection_rule": sel["rule"], "selection_seeds": sel["seeds"], "report_seeds": sorted(report_seeds)}
    for (algo, task), alphas in ALPHAS.items():
        key = f"{algo}/{task}"
        rs = [r for r in final if r["algo"] == algo and r["task"] == task and r["completed"]]
        if rs:
            last = [r["eval"][-1][1] for r in rs]
            best = [max(v for _, v in r["eval"]) for r in rs]
            stats = {k: round(float(np.mean([r["last_train"].get(k, np.nan) for r in rs])), 4)
                     for k in ("critic/q_min", "critic/q_max", "critic/q_mean", "actor/mse", "onestep_actor/mse")
                     if any(k in r["last_train"] for r in rs)}
            summary["final"][key] = {"alpha": rs[0]["alpha"], "final_step": rs[0]["eval"][-1][0],
                                     **interval(last, n_ep),
                                     "best_during_training": interval(best, n_ep),
                                     "train_stats_last_step": stats}
        summary["sweep"][key] = {}
        for alpha in alphas:
            rs = [r for r in sweep if r["algo"] == algo and r["task"] == task and r["alpha"] == alpha and r["completed"]]
            if rs:
                summary["sweep"][key][f"{alpha:g}"] = {
                    **interval([r["eval"][-1][1] for r in rs], n_ep),
                    "selection_score": next((c["mean"] for c in selection[key]["sweep"] if c["alpha"] == alpha), None)}
    summary["resources"] = {"node": info.get("node"), "gpu": info.get("gpu"), "num_gpus": info.get("num_gpus"),
                            "slots_per_gpu": info.get("slots_per_gpu"), "mps": info.get("mps"),
                            **gpu_cpu_use(run), "throughput": throughput(run)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["group", "algo", "task", "alpha", "seed", "step", "success"])
        for r in sweep:
            for step, v in r["eval"]:
                w.writerow([r["group"], r["algo"], r["task"], r["alpha"], r["seed"], step, round(v, 4)])
    plot(final, sweep, selection, Path(a.fig))
    for key, v in summary["final"].items():
        print(f"[report] {key:15s} alpha {v['alpha']:g}: {v['success']:.3f} [{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]")


if __name__ == "__main__":
    main()
