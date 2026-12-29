"""Report of the worked example "develop a new algorithm": PPO, the clip range and the KL limit.

It reads the runs of five experiment grids (Slurm arrays 26013642, 26014211, 26014217, 26014221, 26009180; 2026-11-28),
writes the numbers to algorithms/figures/kl_brakes.json and draws algorithms/figures/kl_brakes.png.

Run from reinforcement_learning/:  pixi run --frozen python -m algorithms.kl_brakes_report
The lesson text is in README.md, section "Stage 3". The functions for the KL scale are in rl/ppo_reference.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from experiments.logx import read_progress
from experiments.plot import GRID, SERIES, TEXT, TEXT_2, seed_average, smooth
from rl.ppo_reference import kl_at_clip_boundary

RL_DIR = Path(__file__).resolve().parents[1]
LOGS = RL_DIR / "logs" / "experiments"
LAST = 50  # iterations for the final value: the last 102,400 of 1,001,472 environment steps
FULL_UPDATES = 20  # minibatch updates in one rollout: 10 epochs x 2 minibatches (exercises/ex3_ppo_config.py)
LR_FLOOR = 1e-5  # min_lr of adjust_learning_rate (exercises/ex3_ppo.py:142)

# folder below logs/experiments/, agent, clip, target_kl, brake factor, Slurm array
CONFIGS = [
    ("2026-11-28_ppo_kl_stop_vs_ppo_ageppo_cli0-2", "ppo", 0.2, 0.01, 2.0, 26013642),
    ("2026-11-28_ppo_kl_stop_vs_ppo_ageppo_cli0-3", "ppo", 0.3, 0.01, 2.0, 26013642),
    ("2026-11-28_ppo_kl_stop_vs_ppo_ageppo_kl_stop_cli0-2", "ppo_kl_stop", 0.2, 0.01, 1.5, 26013642),
    ("2026-11-28_ppo_kl_stop_vs_ppo_ageppo_kl_stop_cli0-3", "ppo_kl_stop", 0.3, 0.01, 1.5, 26013642),
    ("2026-11-28_ppo_c03_kl0225", "ppo", 0.3, 0.0225, 2.0, 26014211),
    ("2026-11-28_klstop_c03_kl03", "ppo_kl_stop", 0.3, 0.03, 1.5, 26014217),
    ("2026-11-28_klstop_c02_kl0133", "ppo_kl_stop", 0.2, 0.0133, 1.5, 26014221),
    # From the clip sweep of experiments/README.md, section 13. This run is longer: it is cut at STEPS.
    ("2026-11-28_ppo_so100_clip_2m_cli0-1", "ppo", 0.1, 0.01, 2.0, 26009180),
]
STEPS = 1_001_472  # all runs are compared at this number of environment steps (489 iterations)


def load(folder: str):
    runs = sorted((LOGS / folder).glob("*/progress.txt"))
    if not runs:
        raise FileNotFoundError(f"no runs below {LOGS / folder}: run the grids of README.md, section Stage 3")
    out = []
    for path in runs:
        data = read_progress(path)
        keep = int(np.searchsorted(np.asarray(data["TotalEnvInteracts"], float), STEPS, side="right"))
        out.append({k: v[:keep] for k, v in data.items()})
    return out


def summarize(folder, agent, clip, target_kl, factor, job):
    runs = load(folder)
    col = lambda name: np.array([np.mean(np.asarray(r[name], float)[-LAST:]) for r in runs])
    whole = lambda name: np.array([np.mean(np.asarray(r[name], float)) if name in r else FULL_UPDATES for r in runs])
    ret, test, ee = col("AverageEpRet"), col("AverageTestEpRet"), col("TestEETrackingError") * 1000.0
    threshold, scale = factor * target_kl, kl_at_clip_boundary(clip)
    row = {
        "folder": folder, "slurm_array": job, "agent": agent, "clip_ratio": clip, "target_kl": target_kl,
        "brake_threshold": round(threshold, 5), "kl_scale_of_clip": round(scale, 5),
        "threshold_over_scale": round(threshold / scale, 3), "n_seeds": len(runs),
        "env_steps": int(runs[0]["TotalEnvInteracts"][-1]),
        "return_mean": round(float(ret.mean()), 2), "return_std": round(float(ret.std()), 2),
        "return_per_seed": [round(float(v), 2) for v in ret],
        "test_return_mean": round(float(test.mean()), 2), "test_return_std": round(float(test.std()), 2),
        "ee_error_mm_mean": round(float(ee.mean()), 1), "ee_error_mm_std": round(float(ee.std()), 1),
        "mean_kl": round(float(whole("KL").mean()), 4),
        "updates_per_rollout": round(float(whole("Updates").mean()), 2),
        "share_of_rollouts_at_lr_floor": round(float(np.mean(
            [np.mean(np.asarray(r["LR"], float) <= LR_FLOOR * 1.0001) for r in runs])), 3),
        "action_std_at_end": round(float(np.mean([r["ActStd"][-1] for r in runs])), 3),
    }
    return row, runs


def label(row) -> str:
    name = "PPO (step-size rule)" if row["agent"] == "ppo" else "PPO, KL stop"
    return f"{name}, target_kl {row['target_kl']:g}"


def draw(rows, all_runs, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17.5, 4.6), gridspec_kw={"width_ratios": [1, 1, 0.85]})
    for ax, clip in zip(axes[:2], (0.2, 0.3)):
        picked = [(row, runs) for row, runs in zip(rows, all_runs) if row["clip_ratio"] == clip]
        picked += [(row, runs) for row, runs in zip(rows, all_runs) if row["clip_ratio"] == 0.1 and clip == 0.2]
        for i, (row, runs) in enumerate(picked):
            curves = [(np.asarray(r["TotalEnvInteracts"], float) / 1e6, smooth(r["AverageEpRet"], 15)) for r in runs]
            x, mean, std, n = seed_average(curves)
            ax.fill_between(x, mean - std, mean + std, color=SERIES[i], alpha=0.18, lw=0)
            extra = "" if row["clip_ratio"] == clip else f", clip_ratio {row['clip_ratio']}"
            style = "-" if row["clip_ratio"] == clip else "--"
            ax.plot(x, mean, style, color=SERIES[i], lw=2, label=f"{label(row)}{extra}  (end: {row['return_mean']:.1f})")
        ax.set_title(f"clip_ratio {clip}: KL scale of the clip range = {kl_at_clip_boundary(clip):.3f}",
                     color=TEXT, fontsize=11, loc="left")
        ax.set_xlabel("environment steps [million]", color=TEXT_2)
        ax.set_ylabel("training return (mean of 3 seeds, band: 1 std)", color=TEXT_2)
        ax.set_ylim(0, 44)
        ax.legend(frameon=False, labelcolor=TEXT, fontsize=8.5, loc="upper left")
    ax = axes[2]
    for row in rows:
        marker = "o" if row["agent"] == "ppo" else "s"
        color = {0.1: SERIES[2], 0.2: SERIES[0], 0.3: SERIES[1]}[row["clip_ratio"]]
        ax.errorbar(row["threshold_over_scale"], row["return_mean"], yerr=row["return_std"], fmt=marker, color=color,
                    ms=8, capsize=3, lw=1.2)
    handles = [plt.Line2D([], [], marker="o", ls="", color=TEXT_2, label="PPO (step-size rule)"),
               plt.Line2D([], [], marker="s", ls="", color=TEXT_2, label="PPO, KL stop"),
               plt.Line2D([], [], marker="o", ls="", color=SERIES[2], label="clip_ratio 0.1"),
               plt.Line2D([], [], marker="o", ls="", color=SERIES[0], label="clip_ratio 0.2"),
               plt.Line2D([], [], marker="o", ls="", color=SERIES[1], label="clip_ratio 0.3")]
    ax.legend(handles=handles, frameon=False, labelcolor=TEXT, fontsize=8.5, loc="upper left")
    ax.set_xscale("log")
    ax.set_xticks([0.33, 0.5, 0.75, 1.0, 2.0, 4.0])
    ax.set_xticklabels(["0.33", "0.5", "0.75", "1", "2", "4"])
    ax.minorticks_off()
    ax.axvline(1.0, color=TEXT_2, lw=1, ls=":")
    ax.set_xlim(0.27, 5.0)
    ax.set_ylim(0, 44)
    ax.set_xlabel("KL level where the brake acts / KL scale of the clip range", color=TEXT_2)
    ax.set_ylabel("training return at 1.0 million steps", color=TEXT_2)
    ax.set_title("A brake below the clip scale (left of 1) starves the update", color=TEXT, fontsize=11, loc="left")
    for ax in axes:
        ax.grid(True, color=GRID, lw=1)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(GRID)
        ax.tick_params(colors=TEXT_2)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=RL_DIR / "algorithms" / "figures" / "kl_brakes.png")
    args = ap.parse_args(argv)
    rows, all_runs = zip(*[summarize(*cfg) for cfg in CONFIGS])
    draw(rows, all_runs, args.out)
    args.out.with_suffix(".json").write_text(json.dumps({"last_iterations": LAST, "rows": rows}, indent=1) + "\n")
    for row in rows:
        print(f"{label(row):40s} clip {row['clip_ratio']}  brake/scale {row['threshold_over_scale']:.2f}  "
              f"return {row['return_mean']:5.2f} +- {row['return_std']:.2f}  EE error {row['ee_error_mm_mean']:5.1f} mm  "
              f"updates {row['updates_per_rollout']:5.2f}  LR at floor {100 * row['share_of_rollouts_at_lr_floor']:3.0f} %")
    print(f"[kl_brakes] wrote {args.out} and {args.out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
