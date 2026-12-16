# SPDX-License-Identifier: Apache-2.0
"""The figure of the cuVSLAM lesson: the error along one drone flight, and the room errors for each condition.

    python -m integrations.cuvslam.plots --data $IMV_DATA/cuvslam --results integrations/cuvslam/results \
        --out integrations/cuvslam/figures/cuvslam_results.png

Needs matplotlib (the pora environment has it) and the est_*.npy files that track.py saves in each sequence folder.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

from integrations.vipe.drone import gt_metrics

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
SERIES = {"stereo": "#257de0", "inertial": "#f47230", "slam": "#00b894", "mono": "#f2a600"}  # fixed slots 1 to 4
CONDITIONS = ("rich", "light", "fast2x", "fast3x", "blur", "sparse")


def aligned(est: np.ndarray, gt: np.ndarray, with_scale: bool) -> np.ndarray:
    ok = np.isfinite(est).all(axis=(1, 2))
    s, R, t = gt_metrics.align(est[ok], gt[ok], with_scale)
    return gt_metrics.apply(s, R, t, est[ok])


def median(values):
    x = [v for v in values if v is not None and np.isfinite(v)]
    return float(np.median(x)) if x else float("nan")


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=pathlib.Path, required=True)
    ap.add_argument("--results", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--flight", help="drone sequence; default: the textured PPO flight with the median mono error")
    args = ap.parse_args()

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                         "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1, 1.35]})

    # (a) One PPO racing flight: distance to the true position at each frame. Stereo: rigid fit only. Mono: fit
    # with a scale, else its error has no meaning.
    if args.flight is None:
        drone = json.loads((args.results / "cuvslam_drone.json").read_text())["runs"]
        mono = sorted((r["ate_sim3_m"], r["sequence"]) for r in drone
                      if r["mode"] == "mono" and r["sequence"].startswith("textured-ppo-") and "ate_sim3_m" in r)
        args.flight = mono[len(mono) // 2][1]
    seq = args.data / "drone" / args.flight
    gt = np.load(seq / "gt.npy")
    fps = json.loads((seq / "meta.json").read_text())["fps"]
    for mode, with_scale, label in (("stereo", False, "stereo"), ("mono", True, "mono, scale fitted")):
        est = np.load(seq / f"est_{mode}.npy")
        ok = np.isfinite(est).all(axis=(1, 2))
        err = 100 * np.linalg.norm(aligned(est, gt, with_scale)[:, :3, 3] - gt[ok, :3, 3], axis=1)
        t = np.flatnonzero(ok) / fps
        ax1.plot(t, err, color=SERIES[mode], lw=2)
        ax1.annotate(label, (t[-1], err[-1]), xytext=(6, 0), textcoords="offset points", color=INK, fontsize=9,
                     va="center")
    path_m = gt_metrics.path_length(gt)
    ax1.set_yscale("log")
    ax1.set_xlabel("time (s)")
    ax1.set_ylabel("position error (cm)")
    ax1.grid(color=GRID, lw=0.8)
    ax1.set_xlim(0, len(gt) / fps * 1.45)
    ax1.set_title(f"(a) X2 drone, PPO flight {args.flight}, {path_m:.1f} m in {len(gt) / fps:.1f} s", loc="left",
                  fontsize=10, color=INK)

    # (b) Room: median ATE over the seeds for each condition and mode, log scale; whiskers: min and max.
    runs = json.loads((args.results / "cuvslam_room.json").read_text())["runs"]
    modes = ("stereo", "inertial", "slam")
    width = 0.26
    x = np.arange(len(CONDITIONS))
    for i, mode in enumerate(modes):
        meds, lo, hi = [], [], []
        for cond in CONDITIONS:
            vals = [100 * r["ate_se3_m"] for r in runs if r["mode"] == mode and r["sequence"].startswith(cond + "-")
                    and "ate_se3_m" in r]
            meds.append(median(vals))
            lo.append(min(vals))
            hi.append(max(vals))
        pos = x + (i - 1) * (width + 0.02)
        ax2.bar(pos, meds, width, color=SERIES[mode], label=mode, zorder=2)
        ax2.vlines(pos, lo, hi, color=INK, lw=1, zorder=3)
    ax2.set_yscale("log")
    top = 2e4  # 200 m: a diverged run would squash every other bar; its maximum goes in a label instead
    ax2.set_ylim(0.5, top)
    for line in ax2.collections:
        for seg in line.get_segments():
            if seg[1, 1] > top:
                ax2.annotate(f"max\n{seg[1, 1] / 1e5:.0f} km", (seg[1, 0], top), xytext=(-22, -6),
                             textcoords="offset points", ha="right", va="top", fontsize=8, color=INK)
    ax2.set_xticks(x, CONDITIONS)
    seeds = len({r["sequence"] for r in runs if r["sequence"].startswith(CONDITIONS[0] + "-")})
    ax2.set_ylabel(f"ATE (cm), median of {seeds} seeds; line: min to max")
    ax2.grid(axis="y", color=GRID, lw=0.8, zorder=0)
    ax2.legend(frameon=False, loc="upper left", ncols=3)
    ax2.set_title("(b) MuJoCo room, 15 m to 46 m loops: ATE by condition", loc="left", fontsize=10, color=INK)
    fig.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.out, dpi=150)
    print(args.out)


if __name__ == "__main__":
    main()
