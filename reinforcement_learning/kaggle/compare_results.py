"""Compares the numbers of a notebook run with the numbers of the repository.

Three kinds of numbers exist in reinforcement_learning/:

1. offline_rl/figures/offline_rl_results.json: one row for each run of the offline RL lesson.
2. progress.txt of each PPO run on the SO-100 arm: one row for each iteration, 6 digits.
   The repository does not track these files. reference/ppo_so100_runs.json holds their first
   rows and one SHA-256 value for each column. Thus a run can show that all its rows are equal.
3. The tables made from the PPO runs: experiments/figures/*_summary.csv and
   algorithms/figures/kl_brakes.json.

A run time is no result. The fields of TIMING_FIELDS are counted apart.

Only the standard library. Maintenance (needs the run folders of the repository):

    python compare_results.py reference LOGS_DIR > reference/ppo_so100_runs.json
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import sys
from pathlib import Path

TIMING_FIELDS = ("seconds", "Time", "slurm_array", "folder")
COLUMNS = ("AverageEpRet", "TestEETrackingError", "KL", "LR", "ActStd")
HEAD = 20
STAMP = re.compile(r"^\d{4}-\d\d-\d\d_(\d\d-\d\d-\d\d-)?")


# ---------------------------------------------------------------- general


def numbers(value, prefix=""):
    """All numbers of a nested value as (path, number). Leaves the timing fields out."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return
    if isinstance(value, (int, float)):
        yield prefix, float(value)
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in TIMING_FIELDS:
                yield from numbers(item, f"{prefix}/{key}")
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            yield from numbers(item, f"{prefix}[{index}]")


def compare_numbers(new, reference) -> dict:
    """Counts the numbers of NEW that are equal to REFERENCE, and measures the numbers that are not.

    The relative difference of two numbers is |a - b| / max(|a|, |b|).
    """
    ref = dict(numbers(reference))
    compared = equal = missing = 0
    largest, where, relative = 0.0, None, []
    for path, value in numbers(new):
        if path not in ref:
            missing += 1
            continue
        compared += 1
        other = ref[path]
        if value == other or (math.isnan(value) and math.isnan(other)):
            equal += 1
            continue
        difference = abs(value - other)
        if math.isnan(difference):
            difference = float("inf")
        scale = max(abs(value), abs(other))
        relative.append(difference / scale if 0.0 < scale < float("inf") else float("inf"))
        if difference > largest:
            largest, where = difference, path
    relative.sort()
    return {"numbers_compared": compared, "numbers_equal": equal,
            "numbers_within_1e-6_relative": equal + sum(1 for r in relative if r <= 1e-6),
            "median_relative_difference_of_the_unequal_numbers": relative[len(relative) // 2] if relative else 0.0,
            "largest_relative_difference": relative[-1] if relative else 0.0,
            "largest_abs_difference": largest, "largest_difference_at": where,
            "numbers_not_in_reference": missing, "numbers_only_in_reference": len(ref) - compared}


def host_info(modules=("torch", "numpy")) -> dict:
    """Python, package versions, CPU model and number of cores. No host name."""
    import importlib
    import os
    import platform

    info = {"python": platform.python_version(), "cores": os.cpu_count()}
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    info["cpu"] = line.split(":", 1)[1].strip()
                    break
    except OSError:
        pass
    for name in modules:
        try:
            info[name] = importlib.import_module(name).__version__
        except Exception:  # a missing package is a fact to report, no reason to stop
            info[name] = None
    return info


# ---------------------------------------------------------------- offline RL


RETURN_FIELDS = ("greedy_return", "optimal_return", "normalized_return", "normalized_return_every_5_iters")


def offline_key(row) -> str:
    return json.dumps([row["kind"], row["alg"], row["setting"], row["seed"]])


def compare_offline(new: dict, reference: dict) -> dict:
    """Run by run: the rows have the key (experiment, algorithm, setting, seed)."""
    ref_rows = {offline_key(r): r for r in reference["rows"]}
    new_rows = {offline_key(r): r for r in new["rows"]}
    shared = [k for k in new_rows if k in ref_rows]
    out = compare_numbers({k: new_rows[k] for k in shared}, {k: ref_rows[k] for k in shared})
    out["rows_equal"] = sum(
        1 for k in shared if compare_numbers(new_rows[k], ref_rows[k])["numbers_equal"]
        == compare_numbers(new_rows[k], ref_rows[k])["numbers_compared"])
    out["rows_with_equal_return"] = sum(
        1 for k in shared if all(new_rows[k].get(m) == ref_rows[k].get(m) for m in RETURN_FIELDS))
    out["rows"] = len(new_rows)
    out["rows_in_reference"] = len(ref_rows)
    out["rows_compared"] = len(shared)
    if new.get("summary") and reference.get("summary"):
        out["summary"] = compare_numbers(new["summary"], reference["summary"])
    return out


# ---------------------------------------------------------------- PPO progress files


def read_progress_text(path) -> dict:
    """progress.txt as {column: [text of each row]}. The text keeps each digit of the file."""
    lines = Path(path).read_text().splitlines()
    header = lines[0].split("\t")
    rows = [line.split("\t") for line in lines[1:] if line.strip()]
    return {name: [row[i] for row in rows] for i, name in enumerate(header)}


def run_name(progress_path) -> str:
    """The folder name of a run without its date and time: ppo_so100_clip_2m_cli0-1_s0."""
    return STAMP.sub("", Path(progress_path).parent.name)


def collect_runs(logs_dir) -> dict:
    """All runs below LOGS_DIR as {run name: {column: [text]}}."""
    runs = {}
    for path in sorted(Path(logs_dir).glob("*/*/progress.txt")):
        runs[run_name(path)] = read_progress_text(path)
    return runs


def column_hash(values) -> str:
    return hashlib.sha256("\n".join(values).encode()).hexdigest()


def make_reference(logs_dir, head: int = HEAD) -> dict:
    """The compact record of the repository runs: the first HEAD rows and a hash of each column."""
    out = {"columns": list(COLUMNS), "head": head, "runs": {}}
    for name, data in collect_runs(logs_dir).items():
        columns = [c for c in COLUMNS if c in data]
        out["runs"][name] = {
            "rows": len(data["Epoch"]),
            "head": {c: data[c][:head] for c in columns},
            "sha256": {c: column_hash(data[c]) for c in columns},
        }
    return out


def compare_run(data: dict, ref: dict) -> dict:
    """One run against its record. Counts the rows from the start that are equal in each digit."""
    columns = list(ref["head"])
    rows = len(data["Epoch"])
    in_head = min(rows, len(ref["head"][columns[0]]))
    equal_from_start = in_head
    for row in range(in_head):
        if any(data[c][row] != ref["head"][c][row] for c in columns):
            equal_from_start = row
            break
    largest = 0.0
    for c in columns:
        for row in range(in_head):
            a, b = float(data[c][row]), float(ref["head"][c][row])
            if not (math.isnan(a) and math.isnan(b)):
                largest = max(largest, abs(a - b))
    all_equal = None
    if rows == ref["rows"]:
        all_equal = all(column_hash(data[c]) == ref["sha256"][c] for c in columns)
    elif rows < ref["rows"] and rows > in_head:
        all_equal = None
    return {"rows": rows, "reference_rows": ref["rows"], "rows_compared_one_by_one": in_head,
            "equal_rows_from_start": equal_from_start, "all_rows_equal": all_equal,
            "largest_abs_difference_in_compared_rows": largest}


def compare_runs(runs: dict, reference: dict) -> dict:
    """All runs that the reference knows. The summary counts the runs that are equal row for row."""
    per_run = {name: compare_run(data, reference["runs"][name])
               for name, data in runs.items() if name in reference["runs"]}
    done = [r for r in per_run.values() if r["all_rows_equal"] is not None]
    return {
        "runs_compared": len(per_run),
        "runs_without_reference": sorted(set(runs) - set(reference["runs"])),
        "runs_with_all_compared_rows_equal": sum(
            1 for r in per_run.values() if r["equal_rows_from_start"] == r["rows_compared_one_by_one"]),
        "runs_of_full_length": len(done),
        "runs_of_full_length_equal_in_all_rows": sum(1 for r in done if r["all_rows_equal"]),
        "largest_abs_difference_in_compared_rows": max(
            [r["largest_abs_difference_in_compared_rows"] for r in per_run.values()], default=0.0),
        "runs": per_run,
    }


def window_stats(runs: dict, experiment: str, column: str, first: int, last: int, scale: float = 1.0):
    """Mean and standard deviation over the seeds of EXPERIMENT, as experiments/plot.py computes them.

    Each seed value is the mean of the rows FIRST to LAST (counted from 1, LAST included).
    Returns None when no run of the experiment has LAST rows.
    """
    values = []
    for name, data in sorted(runs.items()):
        if re.fullmatch(re.escape(experiment) + r"_s\d+", name) and len(data.get(column, ())) >= last:
            rows = [float(v) for v in data[column][first - 1:last]]
            values.append(scale * sum(rows) / len(rows))
    if not values:
        return None
    mean = sum(values) / len(values)
    std = (sum((v - mean) ** 2 for v in values) / len(values)) ** 0.5
    return {"n_seeds": len(values), "mean": mean, "std": std}


# ---------------------------------------------------------------- tables


def read_summary_csv(path) -> dict:
    """A summary file of experiments/plot.py as {value|exp_name: row with numbers}."""
    out = {}
    with open(path, newline="") as handle:
        for row in csv.DictReader(handle):
            out[f"{row['value']}|{row['exp_name']}"] = {
                "n_seeds": int(row["n_seeds"]), "final_mean": float(row["final_mean"]),
                "final_std": float(row["final_std"]), "per_seed": [float(v) for v in row["per_seed"].split()]}
    return out


def kl_rows(report: dict) -> dict:
    """algorithms/figures/kl_brakes.json as {folder: row}."""
    return {STAMP.sub("", row["folder"]): row for row in report["rows"]}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) == 2 and argv[0] == "reference":
        print(json.dumps(make_reference(argv[1]), indent=0))
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    sys.exit(main())
