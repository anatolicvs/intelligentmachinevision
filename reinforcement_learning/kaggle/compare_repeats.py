"""Compares training runs of one configuration and one seed, weight by weight (ours, Apache-2.0).

  python compare_repeats.py --out compare.json --pair NAME FOLDER_A FOLDER_B [--pair ...]
  python compare_repeats.py summarize --job JOB_FOLDER [--job ...] --prefix oac --out repeat_runs.json

A folder holds agent.pt (the final networks) and eval.csv (the success curve), as the trainers of
offline_actor_critic and offline_to_online write them. For each pair the report says:
  weights_equal      True only if each weight of each network is equal in each bit
  equal_tensors      how many tensors are equal
  max_abs_diff       the largest difference of one weight
  networks           for each network, whether its weights are equal
  curve_equal        True only if each evaluation of the two runs has the same success rate
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def curve(folder) -> list:
    with open(Path(folder) / "eval.csv") as f:
        return [(int(float(r["step"])), float(r["eval/success_rate"])) for r in csv.DictReader(f)]


def compare_states(a: dict, b: dict) -> dict:
    import torch

    if list(a) != list(b):
        raise ValueError("the two runs have different networks")
    nets, equal, worst = defaultdict(lambda: True), 0, 0.0
    for name in a:
        same = torch.equal(a[name], b[name])
        equal += same
        nets[name.split(".")[0]] &= same
        worst = max(worst, float((a[name].double() - b[name].double()).abs().max()))
    return {"weights_equal": equal == len(a), "equal_tensors": equal, "tensors": len(a), "max_abs_diff": worst,
            "networks": dict(nets)}


def compare(folder_a, folder_b) -> dict:
    import torch

    a, b = (torch.load(Path(f) / "agent.pt", map_location="cpu", weights_only=True) for f in (folder_a, folder_b))
    ca, cb = curve(folder_a), curve(folder_b)
    return {**compare_states(a, b), "curve_equal": ca == cb, "curve_a": ca, "curve_b": cb}


def mode(name: str) -> str:
    """default or exact: the last part of a pair name. Older jobs ran the second lesson without a mode: default."""
    last = name.rsplit("_", 1)[1]
    return last if last in ("default", "exact") else "default"


def summarize(jobs, prefix: str) -> dict:
    """The pairs of one lesson from the folders of slurms/rl_repeat_runs.sh: compare.json, node.txt and runs.jsonl.
    A later job replaces a pair of an earlier job with the same name."""
    pairs = {}
    for job in map(Path, jobs):
        node = (job / "node.txt").read_text().splitlines()
        seconds = {}
        for line in (job / "runs.jsonl").read_text().splitlines():  # a requeued job writes a run again: the last wins
            r = json.loads(line)
            seconds[r["run"]] = r["seconds"] if r["exit"] == 0 else None
        for name, r in json.loads((job / "compare.json").read_text()).items():
            if not name.startswith(prefix + "_") or "error" in r:
                continue
            key = name[len(prefix) + 1:]
            base = key.removesuffix("__stored")
            stored = key != base
            pairs[key] = {
                "job": node[0].split(",")[0].removeprefix("job "), "gpu": node[1].split(",")[0], "cpu": node[-1],
                "mode": mode(base), "against": "published run" if stored else "second run of this job",
                "weights_equal": r["weights_equal"], "equal_tensors": r["equal_tensors"], "tensors": r["tensors"],
                "max_abs_diff": r["max_abs_diff"], "curve_equal": r["curve_equal"],
                "final_success": [r["curve_a"][-1][1], r["curve_b"][-1][1]],
                "seconds": None if stored else [seconds.get(f"{prefix}_{base}_{k}") for k in (1, 2)]}
    return {"source": "slurms/rl_repeat_runs.sh with reinforcement_learning/kaggle/compare_repeats.py",
            "pairs": dict(sorted(pairs.items()))}


def main(argv=None) -> None:
    import sys

    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["summarize"]:
        p = argparse.ArgumentParser(description="the pairs of one lesson as one file")
        p.add_argument("--job", action="append", required=True, help="output folder of slurms/rl_repeat_runs.sh")
        p.add_argument("--prefix", required=True, choices=["oac", "o2o"])
        p.add_argument("--out", required=True)
        a = p.parse_args(argv[1:])
        Path(a.out).write_text(json.dumps(summarize(a.job, a.prefix), indent=1) + "\n")
        return
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", nargs=3, action="append", metavar=("NAME", "A", "B"), required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args(argv)
    report = {}
    for name, fa, fb in a.pair:
        try:
            r = report[name] = compare(fa, fb)
        except (OSError, ValueError) as err:
            report[name] = {"error": str(err).replace(str(Path(fa).parent), "A").replace(str(Path(fb).parent), "B")}
            print(f"[repeat] {name}: {type(err).__name__}")
            continue
        print(f"[repeat] {name}: weights equal {r['weights_equal']} ({r['equal_tensors']} of {r['tensors']} tensors,"
              f" largest difference {r['max_abs_diff']:.3g}), curve equal {r['curve_equal']}")
    Path(a.out).write_text(json.dumps(report, indent=1) + "\n")


if __name__ == "__main__":
    main()
