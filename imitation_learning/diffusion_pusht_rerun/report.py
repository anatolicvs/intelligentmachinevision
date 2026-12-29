"""Write the results of one run of slurms/diffusion_pusht_rerun.sh (ours): summary.json, figures, one video.

    python report.py --run RUN --out DIR --mode full|smoke --job JOB

Inputs, all in RUN unless said otherwise:
  stages.tsv, gpu.txt, cpu.txt           written by the Slurm script
  gpu_util.csv                           nvidia-smi every 30 s: mean utilization of each GPU
  train_log.jsonl, repeat_log.jsonl      the dicts of Logger.log_dict (run_upstream.tap_logger)
  seeds/SEED/train_log.jsonl             the same for the runs with the extra training seeds
  train.out                              the log of train.py: parameter count, PyTorch warnings
  eval_ours/, eval_seedSEED/, eval_reference/   merged eval_info.json (eval_shards.py) and videos
  **/*.rrd                               the Rerun recordings: only their sizes
  ROOT/ENV_MANIFEST.json, ROOT/FETCH_MANIFEST.json, and the reference snapshot in ROOT/hf_home
Outputs in DIR: summary.json, train_log.json, eval_episodes.json, three PNG figures, eval_ours_seed<N>.mp4.
No output holds an absolute path: a path in the data folder starts with $IMV_DATA.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import pins  # noqa: E402
import stats  # noqa: E402

TRAIN_KEYS = ("loss", "grad_norm", "lr", "update_s", "dataloading_s")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def public_path(path: Path) -> str:
    """A path of the data folder in the form $IMV_DATA/diffusion_pusht_rerun/..., without the private prefix."""
    try:
        return "$IMV_DATA/diffusion_pusht_rerun/" + Path(path).resolve().relative_to(pins.ROOT.resolve()).as_posix()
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
    train = [{"step": r["step"], **{k: r[k] for k in TRAIN_KEYS}} for r in rows if r["mode"] == "train"]
    evals = [r for r in rows if r["mode"] == "eval"]
    return train, evals


def repeat_check(main_rows: list[dict], repeat_rows: list[dict]) -> dict:
    """Compare the logged training numbers of the repeat run with the same steps of the main run."""
    main = {r["step"]: r for r in split_log(main_rows)[0]}
    again = {r["step"]: r for r in split_log(repeat_rows)[0]}
    steps = sorted(set(main) & set(again))
    if not steps:
        return {"compared_steps": 0}
    keys = ("loss", "grad_norm", "lr")
    largest = {k: max(abs(main[s][k] - again[s][k]) for s in steps) for k in keys}
    return {"compared_steps": len(steps), "first_step": steps[0], "last_step": steps[-1],
            "bit_identical": all(main[s][k] == again[s][k] for s in steps for k in keys),
            "largest_abs_difference": largest}


def eval_block(info: dict) -> dict:
    episodes = info["per_episode"]
    block = stats.success_summary([e["success"] for e in episodes])
    block["seeds"] = [episodes[0]["seed"], episodes[-1]["seed"]]
    block["avg_max_reward"] = stats.mean_interval([e["max_reward"] for e in episodes])
    block["avg_sum_reward"] = stats.mean_interval([e["sum_reward"] for e in episodes])
    block["aggregated_by_eval_py"] = {k: info["aggregated"][k] for k in ("pc_success", "avg_max_reward",
                                                                          "avg_sum_reward", "eval_s")}
    return block


def by_seed(info: dict) -> dict[int, bool]:
    return {e["seed"]: bool(e["success"]) for e in info["per_episode"]}


def read_csv_column(path: Path) -> list[tuple[int, float]]:
    with open(path) as handle:
        rows = list(csv.reader(handle))
    return [(int(r[0]), float(r[1])) for r in rows[1:]]


def parameter_count(log_text: str) -> int | None:
    match = re.search(r"num_learnable_params=(\d+)", log_text)
    return int(match.group(1)) if match else None


def warning_lines(log_text: str) -> list[str]:
    """PyTorch warnings about kernels without a deterministic version, one entry for each distinct text."""
    found = sorted({line.strip()[:200] for line in log_text.splitlines()
                    if "deterministic" in line.lower() and "warn" in line.lower()})
    return found


def gpu_utilization(run: Path, stages: dict) -> dict:
    """Mean utilization and largest memory of each GPU from gpu_util.csv (nvidia-smi every 30 s): for the whole
    job and for the time of each stage that has an end time."""
    from datetime import datetime

    path = run / "gpu_util.csv"
    if not path.exists():
        return {}
    rows = []
    for line in path.read_text().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4:
            continue
        try:
            when = datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            rows.append((when, int(parts[1]), float(parts[2]), float(parts[3])))
        except ValueError:
            continue

    def table(selected):
        gpus = sorted({r[1] for r in selected})
        return {str(g): {"mean_utilization_pc": round(sum(r[2] for r in selected if r[1] == g)
                                                       / max(1, sum(1 for r in selected if r[1] == g)), 1),
                         "max_memory_mib": max((r[3] for r in selected if r[1] == g), default=0),
                         "samples": sum(1 for r in selected if r[1] == g)} for g in gpus}

    result = {"interval_s": 30, "job": table(rows)}
    for name in ("train", "eval"):
        if name in stages and "end_epoch" in stages[name]:
            end = stages[name]["end_epoch"]
            begin = end - stages[name]["seconds"]
            result[name] = table([r for r in rows if begin <= r[0] <= end])
    return result


def figures(out: Path, train: list[dict], evals: list[dict], eval_n: int, final: dict, upstream: dict,
            seed_evals: dict | None = None) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    blue, orange, grey = "#2a6f97", "#d1495b", "#6c757d"
    names = []
    steps = [r["step"] for r in train]
    eval_steps = [r["step"] for r in evals]
    fig, axes = plt.subplots(3, 1, figsize=(8, 7.5), sharex=True)
    for ax, key, label in zip(axes, ("loss", "grad_norm", "lr"),
                              ("training loss (noise MSE)", "gradient norm before clipping", "learning rate")):
        ax.plot(steps, [r[key] for r in train], color=blue, lw=1)
        for s in eval_steps:
            ax.axvline(s, color=grey, lw=0.6, ls=":")
        ax.set_ylabel(label)
        ax.grid(alpha=0.3)
    axes[0].set_yscale("log")
    axes[-1].set_xlabel("training step (dotted: evaluation during training)")
    axes[0].set_title("Logged training numbers (the scalars that train.py sends to Rerun)")
    fig.tight_layout()
    fig.savefig(out / "fig_training.png", dpi=120)
    plt.close(fig)
    names.append("fig_training.png")

    if evals:
        fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
        rates = [r["pc_success"] for r in evals]
        lows, highs = [], []
        for r in evals:
            low, high = stats.wilson(round(r["pc_success"] * eval_n / 100), eval_n)
            lows.append(r["pc_success"] - 100 * low)
            highs.append(100 * high - r["pc_success"])
        axes[0].errorbar(eval_steps, rates, yerr=[lows, highs], fmt="o-", color=blue, capsize=3,
                         label=f"our run, seed {pins.SEED}, {eval_n} episodes, 95 % Wilson interval")
        for i, (seed, rows) in enumerate(sorted((seed_evals or {}).items())):
            axes[0].plot([r["step"] for r in rows], [r["pc_success"] for r in rows], "-", color=grey, lw=0.9,
                         alpha=0.8, label="other training seeds (each with its own 50 seeds)" if i == 0 else None)
            axes[1].plot([r["step"] for r in rows], [r["avg_max_reward"] for r in rows], "-", color=grey, lw=0.9,
                         alpha=0.8)
        up = [(s, v) for s, v in upstream.get("pc_success_during_training", []) if s <= max(eval_steps) * 1.6]
        if up:
            axes[0].plot([s for s, _ in up], [v for _, v in up], "s", mfc="none", color=orange,
                         label="upstream reference run (200,000-step schedule), 50 episodes")
        axes[0].set_ylabel("success rate (%)")
        axes[0].set_ylim(-2, 102)
        axes[0].legend(fontsize=8, loc="upper left")
        axes[0].grid(alpha=0.3)
        axes[1].plot(eval_steps, [r["avg_max_reward"] for r in evals], "o-", color=blue)
        axes[1].set_ylabel("mean of the maximum reward")
        axes[1].set_xlabel("training step")
        axes[1].grid(alpha=0.3)
        axes[0].set_title(f"Evaluation during training: seed {pins.SEED}, the same 50 seeds each time")
        fig.tight_layout()
        fig.savefig(out / "fig_eval_during_training.png", dpi=120)
        plt.close(fig)
        names.append("fig_eval_during_training.png")

    if final:
        labels, rates, low, high, rew, rew_lo, rew_hi, colors = [], [], [], [], [], [], [], []
        for name, block, color in final:
            labels.append(f"{name}\n(n = {block['n']})")
            rates.append(block["pc_success"])
            low.append(block["pc_success"] - block["wilson95_low"])
            high.append(block["wilson95_high"] - block["pc_success"])
            amr = block["avg_max_reward"]
            rew.append(amr["mean"])
            rew_lo.append(amr["mean"] - amr["low"])
            rew_hi.append(amr["high"] - amr["mean"])
            colors.append(color)
        fig, axes = plt.subplots(1, 2, figsize=(4 + 1.4 * len(labels), 4.4))
        axes[0].bar(labels, rates, yerr=[low, high], color=colors, capsize=4)
        axes[0].set_ylabel("success rate (%), 95 % Wilson interval")
        axes[0].set_ylim(0, 100)
        axes[1].bar(labels, rew, yerr=[rew_lo, rew_hi], color=colors, capsize=4)
        axes[1].set_ylabel("mean maximum reward, 95 % interval")
        axes[1].set_ylim(0, 1.05)
        for ax in axes:
            ax.grid(axis="y", alpha=0.3)
            ax.tick_params(axis="x", labelsize=8)
        fig.suptitle("Final evaluation on the same seeds")
        fig.tight_layout()
        fig.savefig(out / "fig_final_eval.png", dpi=120)
        plt.close(fig)
        names.append("fig_final_eval.png")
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

    rows = read_jsonl(run / "train_log.jsonl")
    train, evals = split_log(rows)
    eval_n = int(dict(o.split("=", 1) for o in pins.train_overrides(smoke))["eval.n_episodes"])
    log_text = (run / "train.out").read_text(errors="replace") if (run / "train.out").exists() else ""
    ref_snapshot = pins.ROOT / "hf_home" / "hub" / ("models--" + pins.REFERENCE["repo"].replace("/", "--")) \
        / "snapshots" / pins.REFERENCE["revision"]

    summary = {
        "job": args.job, "mode": args.mode,
        "gpu": (run / "gpu.txt").read_text().strip() if (run / "gpu.txt").exists() else None,
        "cpu": (run / "cpu.txt").read_text().strip() if (run / "cpu.txt").exists() else None,
        "stages": stage_table(run),
        "environment": json.loads((pins.ROOT / "ENV_MANIFEST.json").read_text()),
        "inputs": {"fork_commit": pins.FORK_COMMIT, "fork_lerobot_tree_sha256": pins.FORK_LEROBOT_TREE_SHA256,
                   "dataset": {k: pins.DATASET[k] for k in ("repo", "branch", "revision", "table_sha256")},
                   "reference": {k: pins.REFERENCE[k] for k in ("repo", "branch", "revision", "model_sha256")}},
        "train": {"overrides": pins.train_overrides(smoke), "deterministic": True,
                  "learnable_parameters": parameter_count(log_text),
                  "logged_steps": len(train), "last_step": train[-1]["step"] if train else None,
                  "first_loss": train[0]["loss"] if train else None,
                  "last_loss": train[-1]["loss"] if train else None,
                  "mean_loss_last_20_logged": (sum(r["loss"] for r in train[-20:]) / len(train[-20:])
                                               if train else None),
                  "determinism_warnings": warning_lines(log_text)},
        "eval_during_training": [
            {"step": r["step"], "n": eval_n, "pc_success": r["pc_success"],
             "wilson95": [100 * x for x in stats.wilson(round(r["pc_success"] * eval_n / 100), eval_n)],
             "avg_max_reward": r["avg_max_reward"], "avg_sum_reward": r["avg_sum_reward"], "eval_s": r["eval_s"]}
            for r in evals],
        "repeat": repeat_check(rows, read_jsonl(run / "repeat_log.jsonl")),
        "rrd_bytes": {p.relative_to(run).as_posix(): p.stat().st_size for p in sorted(run.rglob("*.rrd"))},
        "rrd_location": public_path(run),
    }
    summary["rrd_total_bytes"] = sum(summary["rrd_bytes"].values())
    summary["gpu_utilization"] = gpu_utilization(run, summary["stages"])
    seed_runs, seed_evals = {}, {}
    for seed in pins.EXTRA_SEEDS:
        seed_rows = read_jsonl(run / "seeds" / str(seed) / "train_log.jsonl")
        if not seed_rows:
            continue
        seed_train, seed_eval = split_log(seed_rows)
        seed_evals[seed] = seed_eval
        seed_runs[str(seed)] = {
            "overrides": pins.train_overrides(smoke, seed), "last_step": seed_train[-1]["step"],
            "last_loss": seed_train[-1]["loss"],
            "mean_loss_last_20_logged": sum(r["loss"] for r in seed_train[-20:]) / len(seed_train[-20:]),
            "eval_during_training": [{"step": r["step"], "n": eval_n, "first_seed": seed,
                                      "pc_success": r["pc_success"], "avg_max_reward": r["avg_max_reward"]}
                                     for r in seed_eval]}
    summary["seed_runs"] = seed_runs

    upstream = {}
    if (ref_snapshot / "eval_info.json").exists():
        published = json.loads((ref_snapshot / "eval_info.json").read_text())
        upstream = {"source": f"{pins.REFERENCE['repo']}@{pins.REFERENCE['revision'][:7]}/eval_info.json",
                    "published": eval_block(published),
                    "pc_success_during_training": read_csv_column(ref_snapshot / "eval_pc_success.csv"),
                    "avg_max_reward_during_training": read_csv_column(ref_snapshot / "eval_avg_max_reward.csv")}
        summary["upstream_reference"] = upstream

    final, final_rows = {}, []
    infos = {}
    for which in ("ours", "reference", *[f"seed{seed}" for seed in pins.EXTRA_SEEDS]):
        path = run / f"eval_{which}" / "eval_info.json"
        if path.exists():
            infos[which] = json.loads(path.read_text())
            final[which] = eval_block(infos[which])
    if "ours" in infos and "reference" in infos:
        final["ours_vs_reference"] = stats.paired(by_seed(infos["ours"]), by_seed(infos["reference"]))
    if "reference" in infos and upstream:
        published = json.loads((ref_snapshot / "eval_info.json").read_text())
        final["reference_vs_published"] = stats.paired(by_seed(infos["reference"]), by_seed(published))
    summary["final_eval"] = final
    if "ours" in final:
        final_rows.append((f"ours, seed {pins.SEED}" if not smoke else "ours (smoke)", final["ours"], "#2a6f97"))
    for seed in pins.EXTRA_SEEDS:
        if f"seed{seed}" in final:
            final_rows.append((f"ours, seed {seed}", final[f"seed{seed}"], "#7fb3d5"))
    trained = [final[k] for k in ("ours", *[f"seed{seed}" for seed in pins.EXTRA_SEEDS]) if k in final]
    if len(trained) > 1:
        final["training_seeds"] = {"seeds": [pins.SEED] + [s for s in pins.EXTRA_SEEDS if f"seed{s}" in final],
                                   "pc_success": stats.mean_interval([b["pc_success"] for b in trained]),
                                   "avg_max_reward": stats.mean_interval([b["avg_max_reward"]["mean"]
                                                                          for b in trained])}
    if "reference" in final:
        final_rows.append(("reference, our run", final["reference"], "#d1495b"))
    if upstream and not smoke:
        final_rows.append(("reference, published", upstream["published"], "#6c757d"))

    summary["figures"] = figures(out, train, evals, eval_n, final_rows, upstream, seed_evals)
    video = run / "eval_ours" / "videos" / "eval_episode_0.mp4"
    if video.exists():
        name = f"eval_ours_seed{pins.EVAL_START_SEED}.mp4"
        shutil.copy(video, out / name)
        summary["video"] = {"file": name, "bytes": video.stat().st_size, "seed": pins.EVAL_START_SEED,
                            "success": infos["ours"]["per_episode"][0]["success"]}

    (out / "train_log.json").write_text(json.dumps({"train": train, "eval": evals}, separators=(",", ":")) + "\n")
    episodes = {which: [{k: e[k] for k in ("seed", "success", "max_reward", "sum_reward")}
                        for e in infos[which]["per_episode"]] for which in infos}
    (out / "eval_episodes.json").write_text(json.dumps(episodes, separators=(",", ":")) + "\n")
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(f"[report] wrote {out}/summary.json, figures {summary['figures']}")
    for which in ("ours", *[f"seed{seed}" for seed in pins.EXTRA_SEEDS], "reference"):
        if which in final:
            b = final[which]
            print(f"[report] {which:9s} success {b['pc_success']:.1f} % [{b['wilson95_low']:.1f}, "
                  f"{b['wilson95_high']:.1f}] of {b['n']}, avg max reward {b['avg_max_reward']['mean']:.4f}")
    print(f"[report] repeat: {summary['repeat']}")
    print(f"[report] GPU utilization: {summary['gpu_utilization'].get('job')}")


if __name__ == "__main__":
    main()
