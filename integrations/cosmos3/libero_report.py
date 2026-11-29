"""Turn the result files of the Cosmos 3 LIBERO client into trial lines, and compare two policies (ours).

Plain words: the client of cosmos-framework writes one ``summary.json`` for each task. The lesson
``vla/libero_eval`` stores one JSON line for each trial. This tool writes the trials of Cosmos 3 in
that same form. Then two policies can be compared with the statistics of lesson A:
a Wilson interval for each success rate and an interval for the difference of two rates.

    python integrations/cosmos3/libero_report.py convert --suite libero_10 --seed 7 --job JOB --out episodes.jsonl task_*/summary.json
    python integrations/cosmos3/libero_report.py compare --ours ours.jsonl --other vla/libero_eval/episodes/episodes_libero_10_26016086.jsonl
    python integrations/cosmos3/libero_report.py compare --ours ours.jsonl --other seed7.jsonl seed8.jsonl --skip-tasks 8

Several files on one side are pooled: the trials of two seeds count together.

A trial with an error text is not a failure of the policy. A dead server gives such trials.
``convert`` stops with exit code 2 when it finds one, so an error can never lower a success rate.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
# Step limits of the client: third_party/cosmos-framework/cosmos_framework/simulation/libero/closed_loop_eval.py:66-72
TASK_MAX_STEPS = {"libero_spatial": 220, "libero_object": 280, "libero_goal": 300, "libero_10": 520, "libero_90": 400}
WAIT_STEPS = 10   # steps without a policy action at the start of a trial: the default of --warmup_steps (closed_loop_eval.py:821)
CONTRACT_KEYS = ("suite", "task_id", "task", "trial", "success", "steps", "seconds", "seed")


def episodes_from_summary(summary: dict, *, seed: int, job: str = "", host: str = "", wait_steps: int = WAIT_STEPS) -> list[dict]:
    """One trial line for each episode of one ``summary.json`` of the client.

    The client counts its wait steps as steps (closed_loop_eval.py:991-1000). ``vla/libero_eval`` counts
    policy actions only. So ``steps`` here is the count of the client minus the wait steps, and
    ``max_steps`` is the number of policy actions that the client allows: 520 - 10 = 510 for libero_10.
    """
    suite = summary["task_suite"]
    limit = TASK_MAX_STEPS.get(suite)
    episodes = []
    for task in summary.get("task_results", []):
        for result in task.get("episode_results", []):
            episodes.append({
                "suite": suite,
                "task_id": int(task["task_id"]),
                "task": task["task_description"],
                "trial": int(result["episode"]),
                "success": bool(result["success"]),
                "steps": max(0, int(result["steps"]) - wait_steps),
                "seconds": float(result.get("elapsed_s", 0.0)),
                "seed": int(seed),
                "max_steps": None if limit is None else limit - wait_steps,
                "steps_with_wait": int(result["steps"]),
                "error": result.get("error"),
                "job": job,
                "host": host,
            })
    return episodes


def check_episodes(episodes: list[dict]) -> list[str]:
    """Problems that make a run invalid: an error text, or one trial two times."""
    problems = []
    seen = set()
    for episode in episodes:
        key = (episode["suite"], episode["task_id"], episode["trial"])
        if key in seen:
            problems.append(f"trial two times: {key}")
        seen.add(key)
        if episode.get("error"):
            problems.append(f"error in {key}: {episode['error']}")
    return problems


def read_episodes(paths: list[Path]) -> list[dict]:
    """Read trial lines from JSONL files. Empty lines are skipped. A missing key is an error."""
    episodes = []
    for path in paths:
        for number, line in enumerate(Path(path).read_text().splitlines(), start=1):
            if not line.strip():
                continue
            episode = json.loads(line)
            missing = [key for key in CONTRACT_KEYS if key not in episode]
            if missing:
                raise ValueError(f"{path}:{number}: missing keys {missing}")
            episodes.append(episode)
    return episodes


def task_counts(episodes: list[dict]) -> dict[int, dict]:
    """Successes and trials for each task id."""
    counts: dict[int, dict] = {}
    for episode in episodes:
        entry = counts.setdefault(int(episode["task_id"]), {"task": episode["task"], "successes": 0, "trials": 0, "steps": 0})
        entry["trials"] += 1
        entry["successes"] += int(bool(episode["success"]))
        entry["steps"] += int(episode["steps"])
    return dict(sorted(counts.items()))


def _stats():
    """The statistics of lesson A (vla/vla_lab/benchmark_stats.py). Imported late: it needs numpy and scipy."""
    sys.path.insert(0, str(REPO / "vla"))
    from vla_lab import benchmark_stats

    return benchmark_stats


def rate_row(successes: int, trials: int) -> dict:
    """Success rate with its 95 % Wilson interval, in percent."""
    low, high = _stats().wilson_interval(successes, trials)
    return {"successes": successes, "trials": trials, "rate": 100.0 * successes / trials, "low": 100.0 * low, "high": 100.0 * high}


def difference_row(s1: int, n1: int, s2: int, n2: int) -> dict:
    """Difference of two success rates in points, its 95 % interval, and the verdict of lesson A."""
    stats = _stats()
    low, high = stats.difference_interval(s1, n1, s2, n2)
    return {"difference": 100.0 * (s1 / n1 - s2 / n2), "low": 100.0 * low, "high": 100.0 * high,
            "verdict": "distinguishable" if stats.distinguishable(s1, n1, s2, n2) else "not distinguishable"}


def compare(ours: list[dict], other: list[dict], ours_name: str, other_name: str) -> dict:
    """Compare two policies on the trials of one task suite: the suite and each task."""
    suites = {episode["suite"] for episode in ours} | {episode["suite"] for episode in other}
    if len(suites) != 1:
        raise ValueError(f"the two files must hold one task suite, found {sorted(suites)}")
    ours_tasks, other_tasks = task_counts(ours), task_counts(other)
    s1, n1 = sum(t["successes"] for t in ours_tasks.values()), sum(t["trials"] for t in ours_tasks.values())
    s2, n2 = sum(t["successes"] for t in other_tasks.values()), sum(t["trials"] for t in other_tasks.values())
    report = {
        "suite": suites.pop(), "ours": ours_name, "other": other_name,
        "ours_total": rate_row(s1, n1), "other_total": rate_row(s2, n2), "difference": difference_row(s1, n1, s2, n2),
        "ours_mean_steps": sum(t["steps"] for t in ours_tasks.values()) / n1,
        "other_mean_steps": sum(t["steps"] for t in other_tasks.values()) / n2,
        "tasks": [],
    }
    for task_id in sorted(set(ours_tasks) | set(other_tasks)):
        a, b = ours_tasks.get(task_id), other_tasks.get(task_id)
        row = {"task_id": task_id, "task": (a or b)["task"]}
        if a:
            row["ours"] = rate_row(a["successes"], a["trials"])
        if b:
            row["other"] = rate_row(b["successes"], b["trials"])
        if a and b:
            row["difference"] = difference_row(a["successes"], a["trials"], b["successes"], b["trials"])
        report["tasks"].append(row)
    return report


def _cell(row: dict | None) -> str:
    return "" if row is None else f"{row['successes']} / {row['trials']} ({row['rate']:.1f} %)"


def to_markdown(report: dict) -> str:
    """The comparison as a markdown table: one row for each task and one row for the task suite."""
    ours, other = report["ours"], report["other"]
    lines = [f"| Task | {ours} | {other} | {ours} minus {other}, in points | Verdict |", "|---|---:|---:|---:|---|"]
    for row in report["tasks"]:
        difference = row.get("difference")
        gap = "" if difference is None else f"{difference['difference']:+.1f} ({difference['low']:+.1f} to {difference['high']:+.1f})"
        lines.append(f"| {row['task_id']}: {row['task']} | {_cell(row.get('ours'))} | {_cell(row.get('other'))} | {gap} | {'' if difference is None else difference['verdict']} |")
    total = report["difference"]
    lines.append(
        f"| **`{report['suite']}`, all tasks** | {_cell(report['ours_total'])} | {_cell(report['other_total'])} | "
        f"{total['difference']:+.1f} ({total['low']:+.1f} to {total['high']:+.1f}) | {total['verdict']} |"
    )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    convert = commands.add_parser("convert", help="summary.json files of the client -> one JSONL file")
    convert.add_argument("summaries", type=Path, nargs="+")
    convert.add_argument("--suite", required=True)
    convert.add_argument("--seed", type=int, required=True)
    convert.add_argument("--job", default="")
    convert.add_argument("--host", default="")
    convert.add_argument("--wait-steps", type=int, default=WAIT_STEPS, help="wait steps of the client run (--warmup_steps)")
    convert.add_argument("--out", type=Path, required=True)
    diff = commands.add_parser("compare", help="two JSONL files of one task suite -> table and JSON")
    diff.add_argument("--ours", type=Path, nargs="+", required=True)
    diff.add_argument("--other", type=Path, nargs="+", required=True)
    diff.add_argument("--ours-name", default="Cosmos3-Nano LIBERO-10 SFT")
    diff.add_argument("--other-name", default="pi05_libero")
    diff.add_argument("--skip-tasks", type=int, nargs="*", default=[], help="task ids to leave out on both sides")
    diff.add_argument("--json", type=Path, default=None)
    args = parser.parse_args(argv)

    if args.command == "convert":
        episodes = []
        for path in args.summaries:
            summary = json.loads(path.read_text())
            if summary.get("task_suite") != args.suite:
                print(f"[libero_report] {path}: task suite {summary.get('task_suite')!r}, expected {args.suite!r}", file=sys.stderr)
                return 2
            episodes.extend(episodes_from_summary(summary, seed=args.seed, job=args.job, host=args.host, wait_steps=args.wait_steps))
        episodes.sort(key=lambda episode: (episode["task_id"], episode["trial"]))
        problems = check_episodes(episodes)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(json.dumps(episode) + "\n" for episode in episodes))
        successes = sum(episode["success"] for episode in episodes)
        print(f"[libero_report] {args.out}: {len(episodes)} trials, {successes} successes, {len(problems)} problems")
        for problem in problems[:10]:
            print(f"[libero_report] PROBLEM {problem}", file=sys.stderr)
        return 2 if problems or not episodes else 0

    keep = lambda episodes: [episode for episode in episodes if int(episode["task_id"]) not in set(args.skip_tasks)]  # noqa: E731
    report = compare(keep(read_episodes(args.ours)), keep(read_episodes(args.other)), args.ours_name, args.other_name)
    report["skipped_tasks"] = sorted(set(args.skip_tasks))
    print(to_markdown(report))
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
