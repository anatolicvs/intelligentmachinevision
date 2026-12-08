"""Collect one GSM8K reproduction run into result files and a figure (ours; pixi environment pora).

Input: the run folder of slurms/gdpo_gsm8k.sh: run_info.json, stages.jsonl, METHOD/model/trainer_state.json (or,
if the run stopped early, the newest METHOD/model/checkpoint-*/trainer_state.json, or the metric lines of
METHOD/train.log), eval_LABEL.json, gpu_util.csv (nvidia-smi samples, if present).
Output: OUT/gsm8k_reproduction.json and OUT/gsm8k_log_METHOD.json; FIG (default OUT/../figures/gsm8k_rewards.png).

  python reinforcement_learning/gdpo/gsm8k_report.py --run RUN_FOLDER --out reinforcement_learning/gdpo/results
"""

from __future__ import annotations

import argparse
import ast
import glob
import json
import math
import os
import re

KEYS = {
    "correctness": "rewards/correctness_reward_func/mean",
    "int": "rewards/int_reward_func/mean",
    "format": "rewards/format_reward_func/mean",
}
EXTRA = ["reward", "reward_std", "frac_reward_zero_std", "completions/mean_length", "completions/clipped_ratio",
         "completions/mean_terminated_length", "kl", "loss", "learning_rate"]

# Smoothed end values read by eye from third_party/GDPO/imgs/gsm8k_gdpo.png (README line 54), +- 0.01.
# The README gives no table; the x-axis is the internal wandb step, not the optimizer step.
README_FIGURE = {
    "grpo": {"int": 0.945, "format": 0.95, "correctness": 0.68},
    "gdpo": {"int": 0.975, "format": 0.96, "correctness": 0.705},
}


def load_history(method_dir: str) -> tuple[list[dict], str]:
    cands = [os.path.join(method_dir, "model", "trainer_state.json")]
    cands += sorted(glob.glob(os.path.join(method_dir, "model", "checkpoint-*", "trainer_state.json")),
                    key=lambda p: int(re.findall(r"checkpoint-(\d+)", p)[0]), reverse=True)
    for c in cands:
        if os.path.exists(c):
            return json.load(open(c))["log_history"], os.path.relpath(c, method_dir)
    rows = []  # fallback: the dict lines that the trainer prints for each logging step
    log = os.path.join(method_dir, "train.log")
    if os.path.exists(log):
        for line in open(log, errors="replace"):
            line = line.strip()
            if line.startswith("{") and KEYS["format"] in line:
                try:
                    rows.append(ast.literal_eval(line))
                except (ValueError, SyntaxError):
                    pass
        for i, r in enumerate(rows, 1):
            r.setdefault("step", i)
    return rows, "train.log"


def summarize(rows: list[dict], window: int = 20) -> dict:
    steps = [r for r in rows if KEYS["format"] in r]
    out = {"logged_steps": len(steps)}
    if not steps:
        return out
    for name, key in KEYS.items():
        vals = [r[key] for r in steps]
        tail = vals[-window:]
        out[name] = {"first": vals[0], "last": vals[-1], f"mean_last_{len(tail)}": sum(tail) / len(tail),
                     "max": max(vals)}
    # TRL 0.18 counts a completion as ended only at tokenizer.eos_token_id (grpo_trainer.py:1128). Record what it saw.
    for key in ("completions/mean_length", "completions/clipped_ratio", "completions/mean_terminated_length"):
        vals = [r[key] for r in steps if key in r]
        if vals:
            out[key] = {"min": min(vals), "max": max(vals), "mean": sum(vals) / len(vals)}
    return out


def paired(per_question: dict) -> dict:
    """Paired differences of two models on the same test questions (greedy): mean, 95 % normal interval, and the
    discordant counts of McNemar's test with its exact two-sided p-value."""
    out = {}
    for a, b in (("gdpo", "grpo"), ("grpo", "base"), ("gdpo", "base")):
        if a not in per_question or b not in per_question:
            continue
        out[f"{a}_minus_{b}"] = {}
        for k in per_question[a]:
            x, y = per_question[a][k], per_question[b][k]
            d = [u - v for u, v in zip(x, y)]
            n = len(d)
            mean = sum(d) / n
            var = sum((v - mean) ** 2 for v in d) / (n - 1)
            half = 1.96 * math.sqrt(var / n)
            only_a = sum(1 for u, v in zip(x, y) if u > v)
            only_b = sum(1 for u, v in zip(x, y) if u < v)
            m = only_a + only_b
            tail = sum(math.comb(m, i) for i in range(0, min(only_a, only_b) + 1)) / 2**m if m else 1.0
            out[f"{a}_minus_{b}"][k] = {"mean": mean, "ci95_normal": [mean - half, mean + half], "n": n,
                                        f"only_{a}": only_a, f"only_{b}": only_b,
                                        "mcnemar_exact_p": min(1.0, 2 * tail)}
    return out


def gpu_utilization(path: str) -> dict:
    """Mean utilization and memory of each GPU from the samples of
    `nvidia-smi --query-gpu=timestamp,index,utilization.gpu,memory.used --format=csv -l 30`."""
    per_gpu: dict[str, list[tuple[float, float]]] = {}
    times = []
    for line in open(path, errors="replace"):
        cells = [c.strip() for c in line.split(",")]
        if len(cells) != 4 or not cells[1].isdigit():
            continue  # header, or a line cut at the end of the job
        try:
            util = float(cells[2].split()[0])
            mem = float(cells[3].split()[0])
        except (ValueError, IndexError):
            continue
        per_gpu.setdefault(cells[1], []).append((util, mem))
        times.append(cells[0])
    out = {"first_sample": times[0] if times else None, "last_sample": times[-1] if times else None, "gpus": {}}
    for idx, vals in sorted(per_gpu.items(), key=lambda kv: int(kv[0])):
        out["gpus"][idx] = {"samples": len(vals), "mean_utilization_pct": sum(v[0] for v in vals) / len(vals),
                            "mean_memory_mib": sum(v[1] for v in vals) / len(vals)}
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fig", default=None)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    info = json.load(open(os.path.join(args.run, "run_info.json")))
    stages = [json.loads(l) for l in open(os.path.join(args.run, "stages.jsonl"))] \
        if os.path.exists(os.path.join(args.run, "stages.jsonl")) else []
    result = {"run": info, "stages": stages, "methods": {}, "test": {}, "readme_figure_end_values": README_FIGURE}
    if os.path.exists(os.path.join(args.run, "gpu_util.csv")):
        result["gpu_utilization"] = gpu_utilization(os.path.join(args.run, "gpu_util.csv"))
    curves = {}
    for method in ("grpo", "gdpo"):
        mdir = os.path.join(args.run, method)
        if not os.path.isdir(mdir):
            continue
        rows, source = load_history(mdir)
        keep = [{k: r[k] for k in ["step", "epoch", *KEYS.values(), *EXTRA] if k in r} for r in rows if KEYS["format"] in r]
        with open(os.path.join(args.out, f"gsm8k_log_{method}.json"), "w") as f:
            json.dump({"job": info["job"], "method": method, "source": source, "steps": keep}, f, indent=0)
        result["methods"][method] = {"history_source": source, **summarize(rows)}
        final = [r for r in rows if "train_runtime" in r]
        if final:
            result["methods"][method]["train_runtime_s"] = final[-1]["train_runtime"]
        curves[method] = keep
    per_question = {}
    for path in sorted(glob.glob(os.path.join(args.run, "eval_*.json"))):
        ev = json.load(open(path))
        ev.pop("example", None)
        pq = ev.get("greedy", {}).pop("per_question", None)
        if pq is not None:
            per_question[ev["label"]] = pq
        result["test"][ev["label"]] = ev
    result["test_paired_greedy"] = paired(per_question)
    if per_question:
        with open(os.path.join(args.out, "gsm8k_test_per_question.json"), "w") as f:
            json.dump({"job": info["job"], "split": "test", "decoding": "greedy", "models": per_question}, f)
    with open(os.path.join(args.out, "gsm8k_reproduction.json"), "w") as f:
        json.dump(result, f, indent=1)
    if curves:
        draw(curves, args.fig or os.path.join(args.out, "gsm8k_rewards.png"), info)
    print(json.dumps({m: {k: v for k, v in s.items() if k != "history_source"} for m, s in result["methods"].items()},
                     indent=1))


def draw(curves: dict, path: str, info: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    colors = {"grpo": "#257de0", "gdpo": "#f47230"}  # categorical slots 1 and 2 of the house palette
    names = {"grpo": "GRPO", "gdpo": "GDPO"}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), constrained_layout=True)
    for ax, (title, name) in zip(axes, [("integer reward", "int"), ("format reward", "format"),
                                        ("correctness reward", "correctness")]):
        key = KEYS[name]
        ends = {}
        for m, rows in curves.items():
            x = np.array([r["step"] for r in rows if key in r])
            y = np.array([r[key] for r in rows if key in r])
            if len(y) == 0:
                continue
            ax.plot(x, y, color=colors[m], alpha=0.25, lw=1)
            k = min(10, len(y))
            sm = np.convolve(y, np.ones(k) / k, mode="valid")  # trailing mean over k logged steps
            ax.plot(x[k - 1:], sm, color=colors[m], lw=2, label=f"{names[m]} (ours)")
            ends[m] = (x[-1], sm[-1])
            ref = README_FIGURE.get(m, {}).get(name)
            if ref is not None:  # end value of the upstream README figure, read by eye
                ax.plot([x[-1]], [ref], ls="none", marker="o", ms=8, mfc="none", mec=colors[m], mew=1.5)
        order = sorted(ends, key=lambda m: ends[m][1])
        for i, m in enumerate(order):  # the lower end label goes down, the higher one up
            dy = (-7 if i == 0 else 7) if len(order) == 2 else 0
            ax.annotate(f"{names[m]} {ends[m][1]:.3f}", ends[m], xytext=(8, dy), textcoords="offset points",
                        fontsize=8, color="#191919", va="center")
        if ends:
            x_end = max(v[0] for v in ends.values())
            ax.set_xlim(right=x_end * 1.22 + 1)
        ax.set_title(title, fontsize=10, color="#191919")
        ax.set_xlabel("optimizer step", color="#666666")
        ax.grid(True, color="#e5e5e5", lw=1)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[0].plot([], [], ls="none", marker="o", mfc="none", mec="#666666", label="upstream README, end (by eye)")
    axes[0].set_ylabel("mean over 512 completions", color="#666666")
    axes[0].legend(frameon=False, fontsize=9)
    fig.suptitle(f"GSM8K, Qwen2.5-1.5B-Instruct, one epoch: job {info['job']}, {info['num_gpus']} x {info['gpu']} "
                 f"(thin: each step; thick: mean of 10 steps; circles: upstream README figure)", fontsize=10)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=130)


if __name__ == "__main__":
    main()
