"""Lesson E: read the LIBERO episode files, put an error bar on each success rate, compare with the published numbers.

Plain words. slurms/vla_libero_eval.sh writes one JSON line for each episode: success or failure. A success rate is
successes divided by trials. This tool counts, adds the 95 % Wilson interval, and asks one question for each task
suite: is our rate distinguishable from the rate that openpi publishes? The statistics come from lesson A
(vla/vla_lab/benchmark_stats.py); this file has no formula of its own.

Run from the repository root:
  pixi run --frozen python vla/tools/libero_eval_report.py
  pixi run --frozen python vla/tools/libero_eval_report.py --episodes vla/libero_eval/episodes --out vla/figures/libero \
      --repeat vla/libero_eval/episodes_seed8
Reads  <episodes>/episodes_*.jsonl and <episodes>/run_*.json. `--repeat` is a second run of ours with another seed:
the report then also says how much two runs of the same policy differ.
Writes <out>/libero_eval.json, <out>/libero_eval_suites.png, <out>/libero_eval_tasks.png. CPU, a few seconds.

Published numbers: openpi `examples/libero/README.md:69-71` (commit 215abfb), row "π0.5 @ 30k (finetuned)":
Spatial 98.8, Object 98.2, Goal 98.0, Libero 10 92.4, Average 96.85. The README gives rates, no counts.
Assumption (ours): 500 trials for each suite, the default of `examples/libero/main.py:38` (50 trials) times 10 tasks.
Evidence for it: each rate times 500 is a whole number (494, 491, 490, 462), and their sum 1937 / 2000 is 96.85 %.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import benchmark_stats as bs  # noqa: E402

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
LABEL = {"libero_spatial": "Spatial", "libero_object": "Object", "libero_goal": "Goal", "libero_10": "10 (long)"}
PUBLISHED_PERCENT = {"libero_spatial": 98.8, "libero_object": 98.2, "libero_goal": 98.0, "libero_10": 92.4}
PUBLISHED_AVERAGE_PERCENT = 96.85
PUBLISHED_TRIALS = 500
PUBLISHED_SOURCE = "third_party/openpi/examples/libero/README.md:69-71 (commit 215abfb), row 'π0.5 @ 30k (finetuned)'"
TASKS_PER_SUITE = 10
REQUIRED_KEYS = ("suite", "task_id", "task", "trial", "success", "steps", "seconds", "seed")
TASK_FLOOR = 0.90  # the per-task table counts the tasks below this rate
DIGITS = 4  # decimals of the stored percent values: enough to round them again to 1 decimal without an error


def read_episodes(paths) -> list[dict]:
    """Read the episode files. One episode is (suite, task_id, trial); a second line for one episode is an error."""
    episodes, seen = [], {}
    for path in sorted(Path(p) for p in paths):
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if not line.strip():
                continue
            record = json.loads(line)
            missing = [key for key in REQUIRED_KEYS if key not in record]
            if missing:
                raise ValueError(f"{path}:{number}: missing keys {missing}")
            key = (record["suite"], int(record["task_id"]), int(record["trial"]))
            if key in seen:
                raise ValueError(f"{path}:{number}: episode {key} is also in {seen[key]}. Give each episode one time; "
                                 "move the file of a stopped job away.")
            seen[key] = f"{path}:{number}"
            episodes.append(record)
    return episodes


def published_successes(rate_percent: float, trials: int = PUBLISHED_TRIALS) -> int:
    """Success count behind a published rate, if the rate fits `trials` trials. Raises ValueError if it does not fit."""
    exact = rate_percent * trials / 100.0
    if abs(exact - round(exact)) > 0.02:
        raise ValueError(f"{rate_percent} % of {trials} trials is {exact:.2f} successes: not a whole number")
    return int(round(exact))


def rate_row(successes: int, trials: int) -> dict:
    """Successes, trials, rate and 95 % Wilson interval (lesson A), in percent."""
    low, high = bs.wilson_interval(successes, trials)
    return {"successes": int(successes), "trials": int(trials), "rate_percent": round(100.0 * successes / trials, DIGITS),
            "low_percent": round(100.0 * low, DIGITS), "high_percent": round(100.0 * high, DIGITS)}


def compare(successes: int, trials: int, pub_successes: int, pub_trials: int) -> dict:
    """Our rate minus the published rate, in points, with the Newcombe interval and the verdict of lesson A."""
    low, high = bs.difference_interval(successes, trials, pub_successes, pub_trials)
    different = bs.distinguishable(successes, trials, pub_successes, pub_trials)
    return {"published_percent": round(100.0 * pub_successes / pub_trials, DIGITS), "published_successes": int(pub_successes),
            "published_trials": int(pub_trials),
            "difference_points": round(100.0 * (successes / trials - pub_successes / pub_trials), DIGITS),
            "difference_low_points": round(100.0 * low, DIGITS), "difference_high_points": round(100.0 * high, DIGITS),
            "verdict": "distinguishable" if different else "not distinguishable"}


def task_rows(episodes: list[dict]) -> list[dict]:
    """One row for each task: successes, trials, rate, Wilson interval, mean steps of the successes."""
    groups = defaultdict(list)
    for episode in episodes:
        groups[(episode["suite"], int(episode["task_id"]))].append(episode)
    order = {suite: index for index, suite in enumerate(SUITES)}
    rows = []
    for (suite, task_id), group in sorted(groups.items(), key=lambda item: (order.get(item[0][0], 99), item[0])):
        wins = [e for e in group if e["success"]]
        row = {"suite": suite, "task_id": task_id, "task": group[0]["task"]}
        row.update(rate_row(len(wins), len(group)))
        row["mean_steps_of_successes"] = round(statistics.fmean(e["steps"] for e in wins), 1) if wins else None
        row["simulator_errors"] = sum(1 for e in group if e.get("error"))
        rows.append(row)
    return rows


def suite_rows(tasks: list[dict]) -> dict:
    """One row for each suite, in the order of SUITES, with the comparison against the published rate."""
    rows = {}
    for suite in SUITES:
        mine = [t for t in tasks if t["suite"] == suite]
        if not mine:
            continue
        row = rate_row(sum(t["successes"] for t in mine), sum(t["trials"] for t in mine))
        row["tasks"] = len(mine)
        row["trials_per_task"] = sorted({t["trials"] for t in mine})
        # Complete: all 10 tasks, the same trial count for each task. An incomplete suite is no benchmark number.
        row["complete"] = len(mine) == TASKS_PER_SUITE and len(row["trials_per_task"]) == 1
        row["tasks_under_90_percent"] = sum(1 for t in mine if t["successes"] / t["trials"] < TASK_FLOOR)
        row["tasks_with_interval_under_90_percent"] = sum(1 for t in mine if t["high_percent"] < 100.0 * TASK_FLOOR)
        row["simulator_errors"] = sum(t["simulator_errors"] for t in mine)
        row.update(compare(row["successes"], row["trials"], published_successes(PUBLISHED_PERCENT[suite]), PUBLISHED_TRIALS))
        rows[suite] = row
    return rows


def average_row(suites: dict) -> dict | None:
    """All suites together. Only with the four complete suites: openpi's "Average" is the mean of those four rates."""
    if any(suite not in suites or not suites[suite]["complete"] for suite in SUITES):
        return None
    row = rate_row(sum(suites[s]["successes"] for s in SUITES), sum(suites[s]["trials"] for s in SUITES))
    row["mean_of_suite_rates_percent"] = round(statistics.fmean(
        100.0 * suites[s]["successes"] / suites[s]["trials"] for s in SUITES), DIGITS)
    # With the same trial count in each suite, the pooled rate is the mean of the suite rates.
    row["equal_trials"] = len({suites[s]["trials"] for s in SUITES}) == 1
    pub = sum(published_successes(PUBLISHED_PERCENT[s]) for s in SUITES)
    row.update(compare(row["successes"], row["trials"], pub, PUBLISHED_TRIALS * len(SUITES)))
    row["published_average_in_readme_percent"] = PUBLISHED_AVERAGE_PERCENT
    return row


def resolution(trials: int, base_percent: float) -> dict:
    """What a comparison with `trials` trials on each side can see: lesson A, exact power of the decision rule."""
    base = base_percent / 100.0
    return {"trials_each": int(trials), "base_percent": base_percent,
            "smallest_drop_seen_with_80_percent_power_points": round(100.0 * bs.smallest_detectable_gap(base, trials), DIGITS),
            "chance_to_see_a_1_point_drop_percent": round(100.0 * bs.detection_power(base, base - 0.01, trials), DIGITS),
            "false_alarm_percent": round(100.0 * bs.detection_power(base, base, trials), DIGITS)}


def runtime_rows(episodes: list[dict], runs: list[dict]) -> dict:
    """Time and GPU memory for each suite: from the episode lines and from the run summaries of the Slurm script."""
    rows = {}
    for suite in SUITES:
        mine = [e for e in episodes if e["suite"] == suite]
        if not mine:
            continue
        calls = [e["infer_ms_mean"] for e in mine if e.get("infer_ms_mean") is not None]
        row = {"episodes": len(mine), "episode_seconds_sum": round(sum(e["seconds"] for e in mine), 1),
               "episode_seconds_mean": round(statistics.fmean(e["seconds"] for e in mine), 2),
               "steps_mean": round(statistics.fmean(e["steps"] for e in mine), 1),
               "policy_calls": sum(e.get("infer_calls") or 0 for e in mine),
               # Median over the episodes: the first episode of a job holds the JAX compile time.
               "policy_call_ms_median": round(statistics.median(calls), 1) if calls else None}
        mine_runs = [r for r in runs if r.get("suite") == suite]
        row["jobs"] = [{key: r.get(key) for key in ("job", "host", "gpu", "task_ids", "trials_per_task", "seed",
                                                    "server_ready_seconds", "client_seconds", "wall_seconds",
                                                    "gpu_peak_total_mib", "gpu_peak_server_mib", "client_exit_code")}
                       for r in mine_runs]
        rows[suite] = row
    return rows


def repeat_rows(first: list[dict], second: list[dict], second_runs: list[dict] | None = None) -> dict:
    """A second run of the same policy with another seed: its rates, and first run minus repeat with the interval.

    This is the direct test of the error bar: two runs of one policy must be "not distinguishable" in most cases.
    """
    tasks_1, tasks_2 = task_rows(first), task_rows(second)
    suites_1, suites_2 = suite_rows(tasks_1), suite_rows(tasks_2)
    rows = {}
    for suite in SUITES:
        if suite in suites_1 and suite in suites_2:
            one, two = suites_1[suite], suites_2[suite]
            row = {key: two[key] for key in ("successes", "trials", "rate_percent", "low_percent", "high_percent", "complete",
                                             "tasks_under_90_percent", "verdict", "difference_points", "simulator_errors")}
            row["against_published"] = row.pop("verdict")
            row["difference_to_published_points"] = row.pop("difference_points")
            low, high = bs.difference_interval(one["successes"], one["trials"], two["successes"], two["trials"])
            row["first_minus_repeat_points"] = round(one["rate_percent"] - two["rate_percent"], DIGITS)
            row["first_minus_repeat_low_points"] = round(100.0 * low, DIGITS)
            row["first_minus_repeat_high_points"] = round(100.0 * high, DIGITS)
            row["first_against_repeat"] = ("distinguishable" if bs.distinguishable(
                one["successes"], one["trials"], two["successes"], two["trials"]) else "not distinguishable")
            rows[suite] = row
    out = {"seeds": sorted({int(e["seed"]) for e in second}), "suites": rows, "average": None,
           "runtime": runtime_rows(second, second_runs or [])}
    average_1, average_2 = average_row(suites_1), average_row(suites_2)
    if average_1 is not None and average_2 is not None:
        low, high = bs.difference_interval(average_1["successes"], average_1["trials"], average_2["successes"], average_2["trials"])
        out["average"] = {
            **{key: average_2[key] for key in ("successes", "trials", "rate_percent", "low_percent", "high_percent")},
            "against_published": average_2["verdict"], "difference_to_published_points": average_2["difference_points"],
            "first_minus_repeat_points": round(average_1["rate_percent"] - average_2["rate_percent"], DIGITS),
            "first_minus_repeat_low_points": round(100.0 * low, DIGITS), "first_minus_repeat_high_points": round(100.0 * high, DIGITS),
            "first_against_repeat": ("distinguishable" if bs.distinguishable(
                average_1["successes"], average_1["trials"], average_2["successes"], average_2["trials"]) else "not distinguishable")}
    # Task by task: the largest change between the two runs, and how many single episodes changed their result.
    by_task = {(t["suite"], t["task_id"]): t for t in tasks_2}
    gaps = [{"suite": t["suite"], "task_id": t["task_id"], "task": t["task"], "first": f"{t['successes']}/{t['trials']}",
             "repeat": f"{by_task[key]['successes']}/{by_task[key]['trials']}",
             "gap_points": round(t["rate_percent"] - by_task[key]["rate_percent"], 1)}
            for t in tasks_1 if (key := (t["suite"], t["task_id"])) in by_task]
    out["largest_task_gaps"] = sorted(gaps, key=lambda g: -abs(g["gap_points"]))[:5]
    result_1 = {(e["suite"], int(e["task_id"]), int(e["trial"])): bool(e["success"]) for e in first}
    result_2 = {(e["suite"], int(e["task_id"]), int(e["trial"])): bool(e["success"]) for e in second}
    shared = sorted(set(result_1) & set(result_2))
    out["episodes_in_both_runs"] = len(shared)
    out["episodes_with_another_result"] = sum(1 for key in shared if result_1[key] != result_2[key])
    out["episodes_failed_in_both_runs"] = sum(1 for key in shared if not result_1[key] and not result_2[key])
    # How many double failures does chance give? If failures were independent between the two runs:
    #   one failure rate for all trials:   F1 * F2 / N
    #   one failure rate for each task:    sum over the tasks of f1 * f2 / n
    # More double failures than the second number mean that some start states are harder than others.
    failed_1, failed_2 = [key for key in shared if not result_1[key]], [key for key in shared if not result_2[key]]
    out["failures_first_run"], out["failures_repeat"] = len(failed_1), len(failed_2)
    out["failed_in_both_expected_with_one_rate"] = round(len(failed_1) * len(failed_2) / len(shared), 2) if shared else None
    per_task = defaultdict(lambda: [0, 0, 0])
    for key in shared:
        per_task[key[:2]][0] += 1
        per_task[key[:2]][1] += not result_1[key]
        per_task[key[:2]][2] += not result_2[key]
    out["failed_in_both_expected_with_task_rates"] = round(sum(f1 * f2 / n for n, f1, f2 in per_task.values()), 2)
    return out


def build_report(episodes: list[dict], runs: list[dict] | None = None) -> dict:
    """The whole report as one dictionary (this is the content of libero_eval.json)."""
    runs = runs or []
    tasks = task_rows(episodes)
    suites = suite_rows(tasks)
    average = average_row(suites)
    report = {
        "confidence": 0.95,
        "interval": "Wilson score interval; difference: Newcombe (1998) method 10; both from vla/vla_lab/benchmark_stats.py",
        "published": {"source": PUBLISHED_SOURCE, "percent": PUBLISHED_PERCENT, "average_percent": PUBLISHED_AVERAGE_PERCENT,
                      "trials_per_suite_assumed": PUBLISHED_TRIALS,
                      "assumption": "The README gives no trial count. 500 = 50 trials (examples/libero/main.py:38) x 10 tasks. "
                                    "Each published rate x 500 is a whole number and the four counts give 96.85 %."},
        "seeds": sorted({int(e["seed"]) for e in episodes}),
        "suites": suites, "average": average, "tasks": tasks,
        "tasks_total": len(tasks),
        "tasks_under_90_percent": sum(1 for t in tasks if t["successes"] / t["trials"] < TASK_FLOOR),
        "tasks_with_interval_under_90_percent": sum(1 for t in tasks if t["high_percent"] < 100.0 * TASK_FLOOR),
        "tasks_at_100_percent": sum(1 for t in tasks if t["successes"] == t["trials"]),
        "runtime": runtime_rows(episodes, runs),
        "notes": [f"{suite}: incomplete ({row['tasks']} tasks, trials per task {row['trials_per_task']})"
                  for suite, row in suites.items() if not row["complete"]]
                 + [f"{suite}: openpi publishes no rate for it; its tasks are in the task table only"
                    for suite in sorted({t["suite"] for t in tasks} - set(SUITES))],
    }
    report["resolution"] = {}
    if suites and all(row["trials"] == PUBLISHED_TRIALS for row in suites.values()):
        report["resolution"]["one_suite"] = resolution(PUBLISHED_TRIALS, 98.0)
    if average is not None and average["trials"] == PUBLISHED_TRIALS * len(SUITES):
        report["resolution"]["four_suites"] = resolution(average["trials"], PUBLISHED_AVERAGE_PERCENT)
    return report


def write_figures(report: dict, out: Path) -> list[Path]:
    """Two figures: the suites against the published rates, and each task with its interval."""
    from vla_lab import iclr26_plot
    plt = iclr26_plot.pyplot()
    blue, orange = iclr26_plot.SERIES[0], iclr26_plot.SERIES[1]
    written = []

    rows = [(LABEL[s], row) for s, row in report["suites"].items()]
    if report["average"] is not None:
        rows.append(("Average", report["average"]))
    if rows:
        fig, ax = plt.subplots(figsize=(8.6, 0.72 * len(rows) + 1.5))
        for index, (_, row) in enumerate(rows):
            y = len(rows) - 1 - index
            pub_low, pub_high = bs.wilson_interval(row["published_successes"], row["published_trials"])
            ax.plot([row["low_percent"], row["high_percent"]], [y + 0.16] * 2, color=blue, linewidth=2)
            ax.plot([row["rate_percent"]], [y + 0.16], "o", color=blue, clip_on=False, label="this run" if index == 0 else None)
            ax.plot([100 * pub_low, 100 * pub_high], [y - 0.16] * 2, color=orange, linewidth=2)
            ax.plot([row["published_percent"]], [y - 0.16], "o", color=orange, clip_on=False,
                    label="openpi README (counts rebuilt for 500 trials)" if index == 0 else None)
            digits = 2 if index == len(report["suites"]) else 1   # the average row has two decimals: 96.85 %
            ax.text(100.9, y + 0.16, f"{row['rate_percent']:.{digits}f} %  ({row['successes']}/{row['trials']})", va="center", fontsize=8.5)
            ax.text(100.9, y - 0.16, f"{row['published_percent']:.{digits}f} %  {row['verdict']}", va="center", fontsize=8.5,
                    color=iclr26_plot.TEXT_2)
        low_edge = min(min(r["low_percent"] for _, r in rows),
                       min(100 * bs.wilson_interval(r["published_successes"], r["published_trials"])[0] for _, r in rows))
        ax.set_xlim(max(0.0, 2.0 * (low_edge // 2) - 2.0), 100.4)
        ax.set_ylim(-0.6, len(rows) - 0.4)
        ax.set_yticks(range(len(rows)))
        ax.set_yticklabels([label for label, _ in reversed(rows)])
        ax.set_xlabel("success rate in percent, with the 95 % Wilson interval")
        ax.set_title("LIBERO, pi05_libero: this run against the published rates")
        ax.grid(axis="y", visible=False)
        ax.legend(loc="lower left", ncol=2, bbox_to_anchor=(0.0, 1.07), borderaxespad=0.0)
        fig.subplots_adjust(left=0.12, right=0.70, top=0.80, bottom=0.17)
        path = out / "libero_eval_suites.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)

    suites = [s for s in SUITES if s in report["suites"]]
    if suites:
        fig, axes = plt.subplots(1, len(suites), figsize=(3.1 * len(suites) + 0.6, 3.9), sharey=True, squeeze=False)
        low_edge = min(t["low_percent"] for t in report["tasks"])
        for ax, suite in zip(axes[0], suites, strict=True):
            for task in (t for t in report["tasks"] if t["suite"] == suite):
                y = task["task_id"]
                ax.plot([task["low_percent"], task["high_percent"]], [y, y], color=blue, linewidth=2)
                ax.plot([task["rate_percent"]], [y], "o", color=blue)
                if task["successes"] < task["trials"]:
                    ax.text(task["low_percent"] - 1.0, y, f"{task['successes']}/{task['trials']}", va="center", ha="right", fontsize=8)
            ax.axvline(100.0 * TASK_FLOOR, color=iclr26_plot.TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)))
            ax.set_xlim(max(0.0, 10.0 * (low_edge // 10) - 10.0), 101.0)
            ax.set_ylim(TASKS_PER_SUITE - 0.5, -0.5)
            ax.set_yticks(range(TASKS_PER_SUITE))
            ax.set_title(f"{LABEL[suite]}: {report['suites'][suite]['rate_percent']:.1f} %")
            ax.set_xlabel("success rate in percent")
            ax.grid(axis="y", visible=False)
        axes[0][0].set_ylabel("task id")
        fig.suptitle("Each task with its 95 % Wilson interval. Dashed line: 90 %. Label: successes/trials if under 100 %.",
                     x=0.01, ha="left", fontsize=9.5)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        path = out / "libero_eval_tasks.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(path)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--episodes", default=str(VLA / "libero_eval" / "episodes"), help="directory with episodes_*.jsonl and run_*.json")
    ap.add_argument("--out", default=str(VLA / "figures" / "libero"))
    ap.add_argument("--repeat", default="", help="directory of a second run with another seed (optional)")
    args = ap.parse_args()
    source, out = Path(args.episodes), Path(args.out)
    files = sorted(source.glob("episodes_*.jsonl"))
    if not files:
        print(f"no episodes_*.jsonl in {source}", file=sys.stderr)
        return 1
    runs = [json.loads(path.read_text()) for path in sorted(source.glob("run_*.json"))]
    episodes = read_episodes(files)
    report = build_report(episodes, runs)
    report["episode_files"] = [path.name for path in files]
    if args.repeat:
        again = sorted(Path(args.repeat).glob("episodes_*.jsonl"))
        if not again:
            print(f"no episodes_*.jsonl in {args.repeat}", file=sys.stderr)
            return 1
        again_runs = [json.loads(path.read_text()) for path in sorted(Path(args.repeat).glob("run_*.json"))]
        report["repeat"] = repeat_rows(episodes, read_episodes(again), again_runs)
        report["repeat"]["episode_files"] = [path.name for path in again]
    out.mkdir(parents=True, exist_ok=True)
    (out / "libero_eval.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    figures = write_figures(report, out)

    print(f"{'suite':10s} {'ok/trials':>10s} {'rate':>7s} {'95 % Wilson':>15s} {'published':>10s} {'difference':>22s}  verdict")
    rows = [(LABEL[s], row) for s, row in report["suites"].items()]
    if report["average"] is not None:
        rows.append(("Average", report["average"]))
    for label, row in rows:
        print(f"{label:10s} {row['successes']:>5d}/{row['trials']:<4d} {row['rate_percent']:6.1f}% "
              f"[{row['low_percent']:5.1f}, {row['high_percent']:5.1f}] {row['published_percent']:9.2f}% "
              f"{row['difference_points']:+6.2f} [{row['difference_low_points']:+5.2f}, {row['difference_high_points']:+5.2f}]  {row['verdict']}")
    print(f"tasks under 90 %: {report['tasks_under_90_percent']} of {report['tasks_total']}"
          f" (interval fully under 90 %: {report['tasks_with_interval_under_90_percent']})")
    for note in report["notes"]:
        print("NOTE", note)
    if "repeat" in report:
        again = report["repeat"]
        print(f"repeat with seed {again['seeds']}:")
        rows = [(LABEL[s], row) for s, row in again["suites"].items()] + ([("Average", again["average"])] if again["average"] else [])
        for label, row in rows:
            print(f"{label:10s} {row['successes']:>5d}/{row['trials']:<4d} {row['rate_percent']:6.1f}% "
                  f"[{row['low_percent']:5.1f}, {row['high_percent']:5.1f}]  first run minus repeat {row['first_minus_repeat_points']:+6.2f} "
                  f"[{row['first_minus_repeat_low_points']:+5.2f}, {row['first_minus_repeat_high_points']:+5.2f}]  {row['first_against_repeat']}")
        print(f"episodes with another result: {again['episodes_with_another_result']} of {again['episodes_in_both_runs']}")
    print("wrote", out / "libero_eval.json", *figures)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
