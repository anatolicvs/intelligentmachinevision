"""Collects the runs of one experiment folder into result files and figures (ours, Apache-2.0).

Reads RUN/<method>/seed<k>/log.jsonl, RUN/run_info_*.json, RUN/stages.jsonl, RUN/gpu_util.csv, RUN/cpu_load.csv.
Writes:
  OUT/summary.json   for each method: greedy success on the fixed evaluation set at each evaluation, with a 95 %
                     interval over seeds; the area under the success curve (sample efficiency); the difference
                     PPO - GRPO; training statistics; GPU memory, utilization and throughput
  OUT/curves.csv     one row for each evaluation of each run
  OUT/examples.json  the per-token advantages of one group of the last PPO and GRPO batch (seed 0)
  FIG/success_curves.png, FIG/training_signals.png

Intervals resample whole seeds (a cluster bootstrap, reinforcement_learning/openrlhf/stats.py): the 200
evaluation episodes of one seed share one trained policy, so they are not independent.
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
sys.path.insert(0, str(HERE.parent / "openrlhf"))
from stats import cluster_bootstrap  # noqa: E402

NAMES = {"ppo": "PPO (learned critic, GAE)", "grpo": "GRPO (group baseline, no critic)"}
COLORS = {"ppo": "#246bce", "grpo": "#a23b78"}


def load(run: Path) -> dict:
    runs = defaultdict(dict)
    for log in sorted(run.glob("*/seed*/log.jsonl")):
        method, seed = log.parent.parent.name, int(log.parent.name[4:])
        rows = [json.loads(line) for line in open(log)]
        evals = {r["update"]: r for r in rows if r["kind"] == "eval"}  # a resumed run may repeat an update
        runs[method][seed] = {"eval": [evals[k] for k in sorted(evals)],
                              "train": [r for r in rows if r["kind"] == "train"]}
    return runs


def boot(groups, seed=0):
    point, lo, hi = cluster_bootstrap(groups, n_boot=10000, seed=seed)
    return {"mean": round(point, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def boot_diff(a: list[float], b: list[float], n_boot=10000, seed=0) -> dict:
    """Mean(a) - mean(b), seeds resampled inside each method (independent seeds)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a), np.asarray(b)
    d = [rng.choice(a, len(a)).mean() - rng.choice(b, len(b)).mean() for _ in range(n_boot)]
    return {"mean": round(float(a.mean() - b.mean()), 4),
            "ci95": [round(float(np.quantile(d, 0.025)), 4), round(float(np.quantile(d, 0.975)), 4)]}


def resources(run: Path) -> dict:
    out = {}
    if (run / "gpu_util.csv").exists():
        util, mem, total = defaultdict(list), defaultdict(list), {}
        with open(run / "gpu_util.csv") as f:
            for r in csv.DictReader(f):
                try:
                    g = int(r[" index"])
                    u = float(r[" utilization.gpu [%]"].split()[0])
                    m = float(r[" memory.used [MiB]"].split()[0])
                    total[g] = float(r[" memory.total [MiB]"].split()[0])
                except (KeyError, ValueError, AttributeError):
                    continue
                if m > 1024:  # samples while the runs hold the GPU (not the start-up and the tests)
                    util[g].append(u)
                    mem[g].append(m)
        out["per_gpu"] = {str(g): {"util_mean_percent": round(float(np.mean(util[g])), 1),
                               "mem_mean_gib": round(float(np.mean(mem[g])) / 1024, 1),
                               "mem_max_gib": round(float(np.max(mem[g])) / 1024, 1),
                               "mem_total_gib": round(total[g] / 1024, 1), "samples": len(util[g])}
                      for g in sorted(util)}
    if (run / "cpu_load.csv").exists():
        with open(run / "cpu_load.csv") as f:
            busy = [float(r["cpu_busy_percent"]) for r in csv.DictReader(f)]
        if busy:
            out["cpu_busy_mean_percent"] = round(float(np.mean(busy)), 1)
    if (run / "stages.jsonl").exists():
        st = [json.loads(line) for line in open(run / "stages.jsonl")]
        out["train_stage_hours"] = round(sum(s["seconds"] for s in st if s["stage"] == "train") / 3600, 2)
    return out


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fig", required=True)
    a = p.parse_args(argv)
    run, out, fig = Path(a.run), Path(a.out), Path(a.fig)
    out.mkdir(parents=True, exist_ok=True)
    fig.mkdir(parents=True, exist_ok=True)
    runs = load(run)
    info = json.loads(sorted(run.glob("run_info_*.json"))[-1].read_text())
    cfg = json.loads(next(run.glob("*/seed*/config.json")).read_text())
    summary = {"source": "report.py over one run folder", "model": info["model"], "revision": info["revision"],
               "config": {k: cfg[k] for k in ("size", "slack", "updates", "starts", "group", "epochs", "minibatch",
                                              "lr", "critic_lr", "head_lr", "clip", "kl_coef", "gamma", "lam",
                                              "max_new_tokens", "eval_episodes")},
               "episodes_per_update": cfg["starts"] * cfg["group"], "methods": {}}
    auc, done_runs = {}, {}
    for method, seeds in sorted(runs.items()):
        done = {s: r for s, r in seeds.items() if r["eval"] and r["eval"][-1]["update"] == cfg["updates"]}
        if not done:
            continue
        done_runs[method] = done
        updates = [e["update"] for e in next(iter(done.values()))["eval"]]
        curve = []
        for k, u in enumerate(updates):
            groups = [r["eval"][k]["successes"] for r in done.values()]
            curve.append({"update": u, "episodes": next(iter(done.values()))["eval"][k]["episodes"], **boot(groups)})
        auc[method] = [float(np.mean([e["success"] for e in r["eval"]])) for r in done.values()]
        tr = [t for r in done.values() for t in r["train"]]
        last = [r["train"][-1] for r in done.values()]
        stat = {k: round(float(np.mean([t[k] for t in last if k in t])), 4)
                for k in ("kl", "clipfrac", "explained_var", "zero_adv_groups", "train_success") if k in last[0]}
        summary["methods"][method] = {
            "seeds": sorted(done), "final": curve[-1], "start": curve[0],
            "final_per_seed": {str(s): r["eval"][-1]["success"] for s, r in sorted(done.items())},
            "final_invalid_rate": round(float(np.mean([r["eval"][-1]["invalid"] for r in done.values()])), 4),
            "final_turns": round(float(np.mean([r["eval"][-1]["turns"] for r in done.values()])), 3),
            "auc_mean_success": {"mean": round(float(np.mean(auc[method])), 4),
                                 "per_seed": [round(x, 4) for x in auc[method]]},
            "curve": curve, "last_update_stats": stat,
            "throughput": {"update_seconds_mean": round(float(np.mean([t["update_s"] for t in tr])), 2),
                           "rollout_seconds_mean": round(float(np.mean([t["rollout_s"] for t in tr])), 2),
                           "episodes_per_second_per_run": round(float(np.mean(
                               [summary["episodes_per_update"] / t["update_s"] for t in tr])), 2),
                           "action_tokens_per_update": round(float(np.mean([t["action_tokens"] for t in tr])), 1),
                           "max_torch_mem_gib_per_run": round(float(max(t["max_mem_gib"] for t in tr)), 2)}}
    if "ppo" in auc and "grpo" in auc:
        fin = {m: [r["eval"][-1]["success"] for r in done_runs[m].values()] for m in ("ppo", "grpo")}
        summary["ppo_minus_grpo"] = {"final_success": boot_diff(fin["ppo"], fin["grpo"]),
                                     "auc_mean_success": boot_diff(auc["ppo"], auc["grpo"], seed=1)}
    summary["resources"] = {"node": info.get("node"), "host_note": info.get("host_note", ""), "gpu": info.get("gpu"),
                            "num_gpus": info.get("num_gpus"),
                            "runs_per_gpu": info.get("runs_per_gpu"), **resources(run)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    with open(out / "curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "seed", "update", "episodes", "success", "invalid", "turns"])
        for method, seeds in sorted(runs.items()):
            for s, r in sorted(seeds.items()):
                for e in r["eval"]:
                    w.writerow([method, s, e["update"], e["episodes"], e["success"], e["invalid"], e["turns"]])
    ex = {}
    for method in runs:
        src = run / method / "seed0" / "examples.json"
        if src.exists():
            ex[method] = json.loads(src.read_text())
    (out / "examples.json").write_text(json.dumps(ex, indent=1))
    plot(runs, summary, fig)
    for m, v in summary["methods"].items():
        print(f"[report] {m}: start {v['start']['mean']:.3f}, final {v['final']['mean']:.3f} "
              f"[{v['final']['ci95'][0]:.3f}, {v['final']['ci95'][1]:.3f}], area {v['auc_mean_success']['mean']:.3f}")


def plot(runs, summary, fig: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f, ax = plt.subplots(figsize=(6.4, 3.8))
    for m, v in summary["methods"].items():
        x = [c["episodes"] for c in v["curve"]]
        ax.plot(x, [c["mean"] for c in v["curve"]], color=COLORS[m], lw=2, label=NAMES[m])
        ax.fill_between(x, [c["ci95"][0] for c in v["curve"]], [c["ci95"][1] for c in v["curve"]],
                        color=COLORS[m], alpha=0.15)
        for s in v["seeds"]:
            e = runs[m][s]["eval"]
            ax.plot([r["episodes"] for r in e], [r["success"] for r in e], color=COLORS[m], lw=0.6, alpha=0.35)
    ax.set_xlabel("training episodes")
    ax.set_ylabel("greedy success, 200 fixed starts")
    ax.set_ylim(-0.02, 1.02)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")
    ax.set_title("Mean over seeds, 95 % cluster-bootstrap band; thin lines: single seeds", fontsize=9)
    f.tight_layout()
    f.savefig(fig / "success_curves.png", dpi=130)
    plt.close(f)

    f, axes = plt.subplots(1, 3, figsize=(12, 3.3))
    for m, seeds in runs.items():
        for s, r in seeds.items():
            u = [t["update"] for t in r["train"]]
            axes[0].plot(u, [t["kl"] for t in r["train"]], color=COLORS[m], lw=0.8, alpha=0.6)
            if m == "ppo":
                axes[1].plot(u, [t["explained_var"] for t in r["train"]], color=COLORS[m], lw=0.8, alpha=0.6)
            else:
                axes[2].plot(u, [t["zero_adv_groups"] for t in r["train"]], color=COLORS[m], lw=0.8, alpha=0.6)
    axes[0].set_title("KL to the start model (k3, per action token)", fontsize=9)
    axes[1].set_title("PPO: return variance the critic explains", fontsize=9)
    axes[1].set_ylim(-1, 1)
    axes[2].set_title("GRPO: groups with equal rewards (no signal)", fontsize=9)
    axes[2].set_ylim(-0.02, 1.02)
    for ax in axes:
        ax.set_xlabel("update")
        ax.grid(alpha=0.3)
    f.tight_layout()
    f.savefig(fig / "training_signals.png", dpi=130)
    plt.close(f)


if __name__ == "__main__":
    main()
