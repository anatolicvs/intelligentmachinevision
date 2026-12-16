"""Write the results of one run of slurms/diffusion_pusht_lerobot07.sh (ours): summary.json, figures, one video.

    python report07.py --run RUN --out DIR --mode full|smoke --job JOB

Inputs, all in RUN unless said otherwise:
  stages.tsv, gpu.txt, cpu.txt      written by the Slurm script
  gpu_util.csv, cpu_load.csv         nvidia-smi samples (utilization, memory used and total); CPU load samples
  train_runs.json, eval_shards.json  GPU, start and end of each training run and evaluation shard (pool07.py)
  seeds/SEED/train_log.jsonl         the dicts that lerobot-train logs (run07.py)
  seeds/SEED/train.out               the log of lerobot-train: parameter count
  eval_seedSEED/, eval_published/    merged eval_info.json of eval07.py
  L07/ENV_MANIFEST.json, L07/FETCH_MANIFEST.json, the published eval_info.json in L07/hf_home
  ../results/summary.json, ../results/eval_episodes.json, ../results/train_log.json   the fork part (Slurm 26180778)
Outputs in DIR: summary.json, train_log.json, eval_episodes.json, three PNG figures, one MP4 video.
No output holds an absolute path: a path in the data folder starts with $IMV_DATA.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import shutil
import statistics
import sys
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(1, str(HERE.parent))
import pins07  # noqa: E402
import stats  # noqa: E402  (Wilson interval, mean interval, McNemar test of the fork part)

FORK_RESULTS = HERE.parent / "results"
# The 0.975 quantile of Student's t distribution for 1 to 30 degrees of freedom (standard tables).
# tests/test_lerobot07.py checks each value against a numerical integral of the t density.
T975 = [12.706205, 4.302653, 3.182446, 2.776445, 2.570582, 2.446912, 2.364624, 2.306004, 2.262157, 2.228139,
        2.200985, 2.178813, 2.160369, 2.144787, 2.131450, 2.119905, 2.109816, 2.100922, 2.093024, 2.085963,
        2.079614, 2.073873, 2.068658, 2.063899, 2.059539, 2.055529, 2.051831, 2.048407, 2.045230, 2.042272]


def t975(df: int) -> float:
    """The 0.975 quantile of Student's t: the table up to 30 degrees of freedom, above it the root of
    CDF(t) = 0.975, with the CDF from Simpson's rule on the density and the root by bisection."""
    if df <= len(T975):
        return T975[df - 1]
    c = math.exp(math.lgamma((df + 1) / 2) - math.lgamma(df / 2)) / math.sqrt(df * math.pi)

    def cdf(x: float, n: int = 2000) -> float:
        h = x / n
        f = [c * (1 + (i * h) ** 2 / df) ** (-(df + 1) / 2) for i in range(n + 1)]
        return 0.5 + h / 3 * (f[0] + f[-1] + 4 * sum(f[1:-1:2]) + 2 * sum(f[2:-1:2]))

    low, high = 1.9, T975[-1]
    for _ in range(50):
        mid = (low + high) / 2
        low, high = (mid, high) if cdf(mid) < 0.975 else (low, mid)
    return (low + high) / 2


def seed_interval(values: list[float]) -> dict:
    """Mean over training seeds, sample standard deviation and the 95 % t interval of the mean."""
    n = len(values)
    if n < 2:
        raise ValueError("need at least 2 seeds")
    mean = sum(values) / n
    sd = statistics.stdev(values)
    t = t975(n - 1)
    half = t * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "low": mean - half, "high": mean + half, "n": n, "t975": t}


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def public_path(path: Path) -> str:
    """A path of the data folder in the form $IMV_DATA/diffusion_pusht_rerun/lerobot07/..."""
    try:
        rel = Path(path).resolve().relative_to(pins07.ROOT.resolve()).as_posix()
        return "$IMV_DATA/diffusion_pusht_rerun/lerobot07/" + rel
    except ValueError:
        return Path(path).name


def stage_table(run: Path) -> dict:
    out = {}
    if (run / "stages.tsv").exists():
        for line in (run / "stages.tsv").read_text().splitlines():
            name, code, seconds, *end = line.split("\t")
            out[name] = {"exit": int(code), "seconds": int(seconds)}
            if end:
                out[name]["end_epoch"] = int(end[0])
    return out


def split_log(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Training rows (averages over each log window of lerobot-train) and evaluations during training."""
    keys = ("loss", "grad_norm", "lr", "dataloading_s", "update_s", "step_s", "samples_per_s", "gpu_mem_gb")
    train = [{"step": r["step"], **{k: r[k] for k in keys if k in r}} for r in rows if r["mode"] == "train"]
    # lerobot_train.py lines 1014 to 1016 move pc_success, avg_sum_reward and eval_s out of the "overall" block.
    evals = [{"step": r["step"], "pc_success": r["pc_success"], "avg_max_reward": r["overall/avg_max_reward"],
              "avg_sum_reward": r["avg_sum_reward"], "n": r["overall/n_episodes"], "eval_s": r.get("eval_s")}
             for r in rows if r["mode"] == "eval" and "overall/avg_max_reward" in r]
    return train, evals


def stage_windows(stages: dict) -> dict[str, tuple[float, float]]:
    return {name: (s["end_epoch"] - s["seconds"], s["end_epoch"]) for name, s in stages.items() if "end_epoch" in s}


def cpu_table(run: Path, stages: dict) -> dict:
    """Mean and largest busy share of all cores and mean 1-minute load, for the job and each stage."""
    path = run / "cpu_load.csv"
    if not path.exists():
        return {}
    rows = []
    for line in path.read_text().splitlines():
        parts = line.split(",")
        if len(parts) == 3:
            rows.append((float(parts[0]), float(parts[1]), float(parts[2])))

    def table(selected):
        if not selected:
            return None
        return {"mean_busy_pc": round(sum(r[2] for r in selected) / len(selected), 1),
                "max_busy_pc": max(r[2] for r in selected),
                "mean_load_1min": round(sum(r[1] for r in selected) / len(selected), 1), "samples": len(selected)}

    out = {"job": table(rows)}
    for name, (begin, end) in stage_windows(stages).items():
        if name in ("train", "eval"):
            out[name] = table([r for r in rows if begin <= r[0] < end])
    return out


def throughput(runs: dict, record: dict) -> dict:
    """Training speed for each GPU: runs at the same time, median seconds of one step, steps per second.

    step_s of lerobot-train is the mean wall time of one step (data, preprocessing, update) over a log window. A
    step time here is the median step_s of the windows after the first (the first holds the start-up).
    steps_per_s_gpu_at_once = runs at the same time on the GPU / median step time. wall_steps_per_s counts all steps
    of the GPU (or the node) over the time from the first start to the last end: it includes start-up,
    checkpoints and the evaluations during training."""
    out = {}
    timing = list(record.get("runs", {}).values())
    if timing and runs:
        wall = max(x["end"] for x in timing) - min(x["start"] for x in timing)
        steps = sum(r["train"][-1]["step"] for r in runs.values() if r["train"])
        out["node"] = {"runs": len(runs), "wall_s": wall, "wall_steps_per_s": steps / wall}
    for gpu in sorted({r["gpu"] for r in runs.values()}):
        mine = {seed: r for seed, r in runs.items() if r["gpu"] == gpu}
        step_s = {seed: statistics.median([x["step_s"] for x in r["train"][1:] if "step_s" in x] or [math.nan])
                  for seed, r in mine.items()}
        timing = [record["runs"][str(seed)] for seed in mine if str(seed) in record.get("runs", {})]
        steps = sum(r["train"][-1]["step"] for r in mine.values() if r["train"])
        wall = (max(x["end"] for x in timing) - min(x["start"] for x in timing)) if timing else None
        out[str(gpu)] = {"runs_at_once": record.get("capacity", {}).get(str(gpu)), "runs": len(mine),
                         "median_step_s": {str(k): v for k, v in step_s.items()},
                         "steps_per_s_gpu_at_once": None, "wall_s": wall,
                         "wall_steps_per_s": steps / wall if wall else None}
        at_once = out[str(gpu)]["runs_at_once"] or 1
        values = sorted(v for v in step_s.values() if not math.isnan(v))
        out[str(gpu)]["steps_per_s_gpu_at_once"] = at_once / statistics.median(values) if values else None
    return out


def gpu_table(run: Path, stages: dict) -> dict:
    """Mean utilization, largest memory and its share of the GPU memory for each GPU, for the job and each stage."""
    path = run / "gpu_util.csv"
    if not path.exists():
        return {}
    rows = []
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 5:
            continue
        try:
            when = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((when, int(parts[1]), float(parts[2]), float(parts[3]), float(parts[4])))
        except ValueError:
            continue

    def table(selected):
        out = {}
        for g in sorted({r[1] for r in selected}):
            mine = [r for r in selected if r[1] == g]
            peak = max(r[3] for r in mine)
            out[str(g)] = {"mean_utilization_pc": round(sum(r[2] for r in mine) / len(mine), 1),
                           "max_memory_mib": peak, "max_memory_pc": round(100 * peak / mine[0][4], 1),
                           "mean_memory_pc": round(100 * sum(r[3] for r in mine) / len(mine) / mine[0][4], 1),
                           "samples": len(mine)}
        return out

    result = {"job": table(rows)}
    for name, (begin, end) in stage_windows(stages).items():
        selected = [r for r in rows if begin <= r[0] < end]
        if name in ("train", "eval") and selected:
            result[name] = table(selected)
            result[name]["seconds"] = end - begin
    return result


def eval_block(episodes: list[dict]) -> dict:
    block = stats.success_summary([e["success"] for e in episodes])
    block["seeds"] = [episodes[0]["seed"], episodes[-1]["seed"]]
    block["avg_max_reward"] = stats.mean_interval([e["max_reward"] for e in episodes])
    block["avg_sum_reward"] = stats.mean_interval([e["sum_reward"] for e in episodes])
    return block


def newcombe(k1: int, n1: int, k2: int, n2: int) -> tuple[float, float, float]:
    """Difference p1 - p2 of two independent success rates and its 95 % interval from the two Wilson intervals
    (Newcombe 1998, method 10), as fractions."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = stats.wilson(k1, n1)
    l2, u2 = stats.wilson(k2, n2)
    d = p1 - p2
    return d, d - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), d + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def unpaired(first: dict, second: dict) -> dict:
    d, low, high = newcombe(first["successes"], first["n"], second["successes"], second["n"])
    return {"first_pc": first["pc_success"], "second_pc": second["pc_success"], "difference_pc": 100 * d,
            "newcombe95_low": 100 * low, "newcombe95_high": 100 * high}


def by_seed(episodes: list[dict]) -> dict[int, bool]:
    return {e["seed"]: bool(e["success"]) for e in episodes}


def parameter_count(text: str) -> int | None:
    match = re.search(r"num_learnable_params=(\d+)", text)
    return int(match.group(1)) if match else None


def fork_part() -> dict:
    """The numbers of the fork part from its results folder (Slurm 26180778)."""
    if not (FORK_RESULTS / "summary.json").exists():
        return {}
    summary = json.loads((FORK_RESULTS / "summary.json").read_text())
    episodes = json.loads((FORK_RESULTS / "eval_episodes.json").read_text())
    log = json.loads((FORK_RESULTS / "train_log.json").read_text())
    return {"job": summary["job"], "episodes": episodes, "train": log["train"], "eval": log["eval"],
            "final_eval": {k: summary["final_eval"][k] for k in ("ours", "reference")},
            "published_v1_1": summary["upstream_reference"]["published"],
            "train_seconds": summary["stages"]["train"]["seconds"],
            "learnable_parameters": summary["train"]["learnable_parameters"]}


def figures(out: Path, runs: dict, final: dict, fork: dict, across: dict | None) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, light, orange, grey, green = "#2a6f97", "#7fb3d5", "#d1495b", "#6c757d", "#3c8d5a"
    names = []

    import numpy as np

    fig, axes = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
    logged = [run["train"] for run in runs.values() if run["train"]]
    if logged:
        for ax, key in zip(axes, ("loss", "grad_norm")):
            by_step: dict[int, list[float]] = {}
            for rows in logged:
                for r in rows:
                    if key in r:
                        by_step.setdefault(r["step"], []).append(r[key])
            steps = sorted(by_step)
            low = [float(np.percentile(by_step[s], 10)) for s in steps]
            mid = [float(np.percentile(by_step[s], 50)) for s in steps]
            high = [float(np.percentile(by_step[s], 90)) for s in steps]
            ax.fill_between(steps, low, high, color=light, alpha=0.5, lw=0,
                            label=f"LeRobot 0.7, 10th to 90th percentile of {len(logged)} seeds" if key == "loss" else None)
            ax.plot(steps, mid, color=blue, lw=1.2,
                    label="LeRobot 0.7, median (each point: mean of a 50-step window)" if key == "loss" else None)
    if fork:
        steps = [r["step"] for r in fork["train"]]
        axes[0].plot(steps, [r["loss"] for r in fork["train"]], color=orange, lw=0.9,
                     label="fork, seed 100000 (one batch at each logged step)")
        axes[1].plot(steps, [r["grad_norm"] for r in fork["train"]], color=orange, lw=0.9)
    axes[0].set_yscale("log")
    axes[0].set_ylabel("training loss (noise MSE)")
    axes[1].set_ylabel("gradient norm before clipping")
    axes[1].set_xlabel("training step")
    axes[0].legend(fontsize=8)
    for ax in axes:
        ax.grid(alpha=0.3)
    axes[0].set_title("Training loss: LeRobot 0.7 seeds and the fork run")
    fig.tight_layout()
    fig.savefig(out / "fig_training_07.png", dpi=120)
    plt.close(fig)
    names.append("fig_training_07.png")

    if any(run["eval"] for run in runs.values()):
        fig, ax = plt.subplots(figsize=(8, 4.2))
        curves = {}
        for i, (seed, run) in enumerate(sorted(runs.items())):
            ax.plot([r["step"] for r in run["eval"]], [r["pc_success"] for r in run["eval"]], color=light, lw=0.8,
                    label="LeRobot 0.7, one line for each training seed" if i == 0 else None)
            for r in run["eval"]:
                curves.setdefault(r["step"], []).append(r["pc_success"])
        steps = sorted(curves)
        ax.plot(steps, [sum(curves[s]) / len(curves[s]) for s in steps], color=blue, lw=2,
                label=f"LeRobot 0.7, mean of {len(runs)} seeds")
        if fork:
            ax.plot([r["step"] for r in fork["eval"]], [r["pc_success"] for r in fork["eval"]], "o-", color=orange,
                    lw=1.2, ms=3, label="fork, seed 100000")
        ax.set_xlabel("training step")
        ax.set_ylabel("success rate (%), 50 episodes")
        ax.set_ylim(-2, 102)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="upper left")
        ax.set_title("Evaluation during training: seeds 100000 to 100049 at each point")
        fig.tight_layout()
        fig.savefig(out / "fig_eval_during_training_07.png", dpi=120)
        plt.close(fig)
        names.append("fig_eval_during_training_07.png")

    seeds = sorted((k for k in final if k.startswith("seed")), key=lambda k: final[k]["pc_success"])
    others = []
    if fork:
        others.append(("fork\n100000", fork["final_eval"]["ours"], orange))
    if "published" in final:
        others.append(("published main,\nLeRobot 0.7", final["published"], green))
    if "published_card" in final:
        others.append(("published main,\nits card", final["published_card"], grey))
    if fork:
        others.append(("published v1.1,\nfork eval", fork["final_eval"]["reference"], "#b07aa1"))
    if seeds or others:
        # The seeds sit close together, sorted by their rate; the other policies sit further apart.
        step = max(2.0, len(seeds) / 6)
        seed_x = list(range(len(seeds)))
        other_x = [len(seeds) + step * (i + 1) for i in range(len(others))]
        fig, ax = plt.subplots(figsize=(9, 4.8))

        def bar(x, block, color, size):
            ax.errorbar(x, block["pc_success"], yerr=[[max(0.0, block["pc_success"] - block["wilson95_low"])],
                                                      [max(0.0, block["wilson95_high"] - block["pc_success"])]],
                        fmt="o", color=color, ms=size, capsize=0 if size < 4 else 3, lw=0.8)

        for x, key in zip(seed_x, seeds):
            bar(x, final[key], light, 2.5 if len(seeds) > 12 else 5)
        for x, (_, block, color) in zip(other_x, others):
            bar(x, block, color, 5)
        if across:
            ax.axhspan(across["low"], across["high"], color=blue, alpha=0.12,
                       label=f"0.7 mean of {across['n']} seeds, 95 % t interval")
            ax.hlines(across["mean"], -0.5, len(seeds) - 0.5, color=blue, lw=2)
            ax.legend(fontsize=8, loc="upper left")
        ticks = ([(len(seeds) - 1) / 2] if seeds else []) + other_x
        labels = ([f"LeRobot 0.7,\n{len(seeds)} seeds, sorted"] if seeds else []) + [o[0] for o in others]
        ref_block = final[seeds[0]] if seeds else (final["published"] if "published" in final else others[0][1])
        n_eps = ref_block["n"]
        seed_lo, seed_hi = ref_block["seeds"]
        ax.set_xticks(ticks, labels, fontsize=7)
        ax.set_ylabel(f"success rate (%), {n_eps} episodes, 95 % Wilson interval")
        ax.set_ylim(0, 100)
        ax.grid(axis="y", alpha=0.3)
        ax.set_title(f"Final evaluation on the seeds {seed_lo} to {seed_hi}")
        fig.tight_layout()
        fig.savefig(out / "fig_final_eval_07.png", dpi=120)
        plt.close(fig)
        names.append("fig_final_eval_07.png")
    return names


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--mode", choices=("full", "smoke"), required=True)
    parser.add_argument("--job", default="local")
    args = parser.parse_args()
    run, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)
    smoke = args.mode == "smoke"
    record = json.loads((run / "train_runs.json").read_text()) if (run / "train_runs.json").exists() else {}
    seeds = sorted(int(s) for s in record.get("runs", {}))
    gpus = [record["runs"][str(s)]["gpu"] for s in seeds]
    stages = stage_table(run)
    fetched = json.loads((pins07.ROOT / "FETCH_MANIFEST.json").read_text())

    runs = {}
    for seed, gpu in zip(seeds, gpus):
        folder = run / "seeds" / str(seed)
        rows = read_jsonl(folder / "train_log.jsonl")
        if not rows:
            continue
        train, evals = split_log(rows)
        text = (folder / "train.out").read_text(errors="replace") if (folder / "train.out").exists() else ""
        runs[seed] = {"gpu": gpu, "train": train, "eval": evals, "parameters": parameter_count(text),
                      "seconds": record["runs"][str(seed)]["seconds"]}

    final, episodes = {}, {}
    for name in [f"seed{s}" for s in seeds] + ["published"]:
        path = run / f"eval_{name}" / "eval_info.json"
        if path.exists():
            info = json.loads(path.read_text())
            episodes[name] = info["per_episode"]
            final[name] = eval_block(info["per_episode"])
            final[name]["eval_s"] = info["aggregated"]["eval_s"]
    card = pins07.published_snapshot() / "eval_info.json"
    if card.exists():
        card_info = json.loads(card.read_text())
        episodes["published_card"] = [{k: e[k] for k in ("seed", "success", "max_reward", "sum_reward")}
                                      for e in card_info["per_episode"]]
        final["published_card"] = eval_block(episodes["published_card"])

    fork = {} if smoke else fork_part()
    trained = [final[f"seed{s}"] for s in seeds if f"seed{s}" in final]
    across = None
    if len(trained) > 1:
        across = seed_interval([b["pc_success"] for b in trained])
        final["across_seeds"] = {"seeds": [s for s in seeds if f"seed{s}" in final], "pc_success": across,
                                 "avg_max_reward": seed_interval([b["avg_max_reward"]["mean"] for b in trained]),
                                 "min_pc_success": min(b["pc_success"] for b in trained),
                                 "max_pc_success": max(b["pc_success"] for b in trained)}
        final["across_seeds"]["fork_seed100000_pc_success"] = (fork["final_eval"]["ours"]["pc_success"]
                                                                 if fork else None)
    # gym-pusht 0.1.6 and later draw the start state of a seed with another generator than 0.1.5. A seed of the fork
    # part (0.1.5) and of this part (0.1.8) gives another start, so these comparisons are unpaired.
    comparisons = {}
    if fork and "seed100000" in episodes:
        comparisons["lerobot07_seed100000_vs_fork_seed100000"] = unpaired(
            final["seed100000"], fork["final_eval"]["ours"])
    if "published" in final and "published_card" in final:
        comparisons["published_lerobot07_vs_published_card"] = unpaired(final["published"], final["published_card"])
    if fork and "published" in final:
        comparisons["published_main_lerobot07_vs_published_v1_1_fork"] = unpaired(
            final["published"], fork["final_eval"]["reference"])
    if fork and across:
        comparisons["lerobot07_seeds_vs_fork_seed100000"] = {
            "fork_inside_t_interval": across["low"] <= fork["final_eval"]["ours"]["pc_success"] <= across["high"]}
    # Same gym-pusht, same seeds: paired.
    if "published" in episodes:
        for seed in seeds:
            if f"seed{seed}" in episodes:
                comparisons[f"seed{seed}_vs_published"] = stats.paired(by_seed(episodes[f"seed{seed}"]),
                                                                       by_seed(episodes["published"]))
    final["comparisons"] = comparisons

    def median(values):
        values = [v for v in values if v is not None]
        return statistics.median(values) if values else None

    summary = {
        "job": args.job, "mode": args.mode,
        "gpu": (run / "gpu.txt").read_text().strip() if (run / "gpu.txt").exists() else None,
        "cpu": (run / "cpu.txt").read_text().strip() if (run / "cpu.txt").exists() else None,
        "stages": stages,
        "environment": json.loads((pins07.ROOT / "ENV_MANIFEST.json").read_text()),
        "inputs": {"dataset": {k: fetched["dataset"][k] for k in ("repo", "tag", "revision", "codebase_version",
                                                                   "total_episodes", "total_frames", "sha256",
                                                                   "stats_against_fork")},
                   "published": {k: fetched["published"][k] for k in ("repo", "branch", "revision", "model_sha256")},
                   "legacy_probe": fetched.get("legacy_probe"), "videos": fetched.get("videos")},
        "train_flags_seed100000": pins07.train_args(pins07.FIRST_SEED, "$RUN/seeds/100000/train",
                                                    "$IMV_DATA/diffusion_pusht_rerun/lerobot07/data/pusht", smoke,
                                                    record.get("workers", 4)),
        "seeds": {"seeds": seeds, "gpus": gpus},
        "train": {str(seed): {
            "gpu": r["gpu"], "seconds": r["seconds"], "learnable_parameters": r["parameters"],
            "last_step": r["train"][-1]["step"] if r["train"] else None,
            "last_loss": r["train"][-1]["loss"] if r["train"] else None,
            "mean_loss_last_20_logged": (sum(x["loss"] for x in r["train"][-20:]) / len(r["train"][-20:])
                                         if r["train"] else None),
            "median_step_s": median([x.get("step_s") for x in r["train"][1:]]),
            "median_update_s": median([x.get("update_s") for x in r["train"]]),
            "median_dataloading_s": median([x.get("dataloading_s") for x in r["train"]]),
            "max_gpu_mem_gb": max((x.get("gpu_mem_gb") or 0 for x in r["train"]), default=None),
            "eval_during_training": r["eval"]} for seed, r in sorted(runs.items())},
        "final_eval": final,
        "gpu_utilization": gpu_table(run, stages),
        "cpu_load": cpu_table(run, stages),
        "train_throughput": throughput(runs, record),
        "train_layout": {k: record.get(k) for k in ("layout", "capacity")},
        "eval_shards": json.loads((run / "eval_shards.json").read_text()) if (run / "eval_shards.json").exists()
        else None,
        "run_location": public_path(run),
    }
    if fork:
        summary["fork_part"] = {"job": fork["job"], "final_eval": fork["final_eval"],
                                "published_v1_1_card": fork["published_v1_1"], "train_seconds": fork["train_seconds"],
                                "learnable_parameters": fork["learnable_parameters"]}
    summary["figures"] = figures(out, runs, final, fork, across)
    video_dirs = sorted((run / f"eval_seed{pins07.FIRST_SEED}" / f"shard_{pins07.EVAL_START_SEED}" / "videos").glob("*"))
    first_key = f"seed{pins07.FIRST_SEED}"
    if video_dirs and (video_dirs[0] / "eval_episode_0.mp4").exists() and first_key in episodes:
        video = video_dirs[0] / "eval_episode_0.mp4"
        name = f"eval_seed{pins07.FIRST_SEED}_episode_seed{pins07.EVAL_START_SEED}.mp4"
        shutil.copy(video, out / name)
        summary["video"] = {"file": name, "bytes": video.stat().st_size, "env_seed": pins07.EVAL_START_SEED,
                            "success": episodes[first_key][0]["success"]}

    (out / "train_log.json").write_text(json.dumps(
        {str(seed): {"train": [{k: x[k] for k in ("step", "loss", "grad_norm", "lr") if k in x} for x in r["train"]],
                     "eval": r["eval"]} for seed, r in sorted(runs.items())}, separators=(",", ":")) + "\n")
    (out / "eval_episodes.json").write_text(json.dumps(
        {name: [{k: e[k] for k in ("seed", "success", "max_reward", "sum_reward")} for e in eps]
         for name, eps in episodes.items()}, separators=(",", ":")) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[report07] wrote {out}/summary.json, figures {summary['figures']}")
    for name, block in final.items():
        if "pc_success" in block and "n" in block:
            print(f"[report07] {name:16s} success {block['pc_success']:.1f} % [{block['wilson95_low']:.1f}, "
                  f"{block['wilson95_high']:.1f}] of {block['n']}, avg max reward {block['avg_max_reward']['mean']:.4f}")
    if across:
        print(f"[report07] across {across['n']} seeds: {across['mean']:.1f} % [{across['low']:.1f}, {across['high']:.1f}]")
    for name in ("train", "eval"):
        print(f"[report07] {name}: GPU {summary['gpu_utilization'].get(name)}; CPU {summary['cpu_load'].get(name)}")
    print(f"[report07] training throughput: {json.dumps(summary['train_throughput'])}")


if __name__ == "__main__":
    main()
