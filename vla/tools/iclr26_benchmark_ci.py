"""Lesson A: how much does a benchmark success rate tell you? Error bars for the trial counts that VLA papers use.

Plain words. The post "State of VLA Research at ICLR 2026" says that 99 % against 98 % on LIBERO is not helpful.
This tool computes why: the interval of a success rate, the chance to detect a gap, and the trials a gap needs.

Run from the repository root:
  pixi run --frozen python vla/tools/iclr26_benchmark_ci.py
Writes vla/figures/iclr26/lesson_a_benchmark_ci.{json,png}. Needs numpy, scipy, matplotlib. CPU, about 10 s.

Trial counts and their sources:
  500  rollouts per LIBERO suite     Discrete Diffusion VLA, arXiv 2508.20072, Sec. 4 ("500 rollouts per suite")
  2000 the 4 LIBERO suites together  4 x 500 (ours)
  1000 CALVIN instruction chains     BEAST, arXiv 2506.06072, CALVIN table header ("1000 chains")
  10   real-robot trials per task    BEAST, arXiv 2506.06072, real-robot appendix ("A total of 10 trials")
  20   real-robot trials per task    GR00T 2 whitepaper p. 27, "up to 20 trials per task" (third_party/_digests/gr00t-2.md:194)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import benchmark_stats as bs  # noqa: E402
from vla_lab import iclr26_plot  # noqa: E402

FIG = VLA / "figures" / "iclr26"


def main() -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    out: dict = {"confidence": 0.95, "power": 0.8}

    # 1. One reported rate, different trial counts.
    out["interval_of_one_result"] = []
    for label, successes, trials in [
        ("real robot, 10 trials", 9, 10), ("real robot, 20 trials", 19, 20), ("one task, 50 trials", 49, 50),
        ("LIBERO suite, 500 trials", 490, 500), ("CALVIN, 1000 chains (first task)", 980, 1000),
        ("4 LIBERO suites, 2000 trials", 1960, 2000),
    ]:
        low, high = bs.wilson_interval(successes, trials)
        out["interval_of_one_result"].append({
            "case": label, "successes": successes, "trials": trials, "rate_percent": round(100 * successes / trials, 1),
            "low_percent": round(100 * low, 1), "high_percent": round(100 * high, 1),
            "width_points": round(100 * (high - low), 1)})

    # 2. Two reported rates: can we tell them apart?
    out["two_results"] = []
    for label, (s1, n1), (s2, n2) in [
        ("99 % vs 98 %, LIBERO suite", (495, 500), (490, 500)),
        ("99 % vs 98 %, 4 suites", (1980, 2000), (1960, 2000)),
        ("98 % vs 95 %, LIBERO suite", (490, 500), (475, 500)),
        ("98 % vs 95 %, 4 suites", (1960, 2000), (1900, 2000)),
        ("90 % vs 70 %, 10 real trials", (9, 10), (7, 10)),
        ("90 % vs 70 %, 20 real trials", (18, 20), (14, 20)),
        ("90 % vs 50 %, 20 real trials", (18, 20), (10, 20)),
    ]:
        low, high = bs.difference_interval(s1, n1, s2, n2)
        out["two_results"].append({
            "case": label, "a": f"{s1}/{n1}", "b": f"{s2}/{n2}",
            "difference_low_points": round(100 * low, 1), "difference_high_points": round(100 * high, 1),
            "distinguishable": bs.distinguishable(s1, n1, s2, n2)})

    # 3. Chance to detect a true gap, and the trials that a gap needs.
    out["detection_power"] = [
        {"true_rates": f"{p1:.3f} vs {p2:.3f}", "trials_per_policy": n, "power": round(bs.detection_power(p1, p2, n), 3)}
        for p1, p2, n in [(0.99, 0.98, 500), (0.99, 0.98, 2000), (0.98, 0.95, 500), (0.98, 0.95, 2000),
                          (0.985, 0.98, 500), (0.985, 0.98, 2000), (0.9, 0.7, 10), (0.9, 0.7, 20), (0.9, 0.5, 20)]]
    out["trials_needed"] = []
    for p1, p2 in [(0.99, 0.98), (0.985, 0.98), (0.98, 0.95), (0.95, 0.90), (0.90, 0.70), (0.80, 0.60)]:
        n = bs.trials_needed(p1, p2)
        out["trials_needed"].append({"true_rates": f"{p1:.3f} vs {p2:.3f}", "trials_per_policy_formula": n,
                                     "exact_power_at_that_n": round(bs.detection_power(p1, p2, n), 3)})

    # 4. Smallest detectable gap against the trial count (the figure).
    counts = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000]
    bases = [0.98, 0.90, 0.70]
    out["smallest_detectable_gap_points"] = {
        f"{b:.2f}": [None if np.isnan(g) else round(100 * g, 2) for g in (bs.smallest_detectable_gap(b, n) for n in counts)]
        for b in bases}
    out["smallest_detectable_gap_trials"] = counts

    # 5. CALVIN average chain length (independent-step model, ours).
    out["calvin"] = []
    for avg in (3.75, 4.0, 4.5):
        p = bs.calvin_step_success(avg)
        se = bs.calvin_standard_error(p, chains=1000)
        out["calvin"].append({"average_length": avg, "per_task_success_percent": round(100 * p, 1),
                              "standard_error_1000_chains": round(se, 3), "interval_95_half_width": round(1.96 * se, 3)})

    (FIG / "lesson_a_benchmark_ci.json").write_text(json.dumps(out, indent=1))

    plt = iclr26_plot.pyplot()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.2), gridspec_kw={"width_ratios": [1.0, 1.25]})
    rows = out["interval_of_one_result"]
    y = np.arange(len(rows))[::-1]
    for yi, row in zip(y, rows):
        ax1.plot([row["low_percent"], row["high_percent"]], [yi, yi], color=iclr26_plot.SERIES[0], linewidth=2.0)
        ax1.plot(row["rate_percent"], yi, "o", color=iclr26_plot.SERIES[0])
        ax1.text(row["low_percent"] - 0.8, yi, f"{row['low_percent']:.1f}", ha="right", va="center", color=iclr26_plot.TEXT_2, fontsize=8.5)
        ax1.text(min(row["high_percent"], 100.0) + 0.8, yi, f"{row['high_percent']:.1f}", ha="left", va="center", color=iclr26_plot.TEXT_2, fontsize=8.5)
    ax1.set_yticks(y, [f"{r['case']}\n{r['successes']}/{r['trials']}" for r in rows])
    ax1.set_xlim(52, 106)
    ax1.set_xticks([60, 70, 80, 90, 100])
    ax1.set_xlabel("success rate, 95 % Wilson interval (%)")
    ax1.set_title("One headline rate, different trial counts", pad=30)
    ax1.grid(axis="y", visible=False)

    markers = ["o", "s", "^"]
    for i, b in enumerate(bases):
        gaps = np.array([np.nan if g is None else g for g in out["smallest_detectable_gap_points"][f"{b:.2f}"]])
        ax2.plot(counts, gaps, marker=markers[i], color=iclr26_plot.SERIES[i], label=f"better policy at {100 * b:.0f} %")
    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xticks(counts, [str(c) for c in counts])
    ax2.set_yticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
    ax2.minorticks_off()
    for n, label in [(20, "real robot\n20 trials"), (500, "LIBERO suite\n500 trials"), (2000, "4 suites\n2000")]:
        ax2.axvline(n, color=iclr26_plot.GRID, linewidth=1.0, zorder=0)
        ax2.text(n, 62, label, ha="center", va="bottom", color=iclr26_plot.TEXT_2, fontsize=8)
    ax2.set_ylim(0.8, 60)
    ax2.set_xlabel("trials per policy")
    ax2.set_ylabel("smallest gap found with 80 % power (points)")
    ax2.set_title("Smaller gaps than this are noise", pad=30)
    ax2.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(FIG / "lesson_a_benchmark_ci.png")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
