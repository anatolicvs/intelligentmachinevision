"""Summarize one run of slurms/physicalai_fit.sh: ACT on lerobot/pusht, one training run for each seed.

    python imitation_learning/act_pusht/summarize.py RUN_ROOT [--log SLURM_OUT] [--out results/summary.json]

RUN_ROOT is ~/physicalai_runs/JOBNAME_JOBID. Each seedN/benchmark/results.json is written by the
physical-ai-studio benchmark (configs/benchmark/pusht.yaml: 50 episodes, 300 steps, seeds 100000 to 100049).
The Slurm output file gives the package versions; gpu.csv gives the GPU memory and utilization.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import re
import statistics
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "diffusion_pusht_rerun"))
from stats import mean_interval, wilson  # noqa: E402  (shared with the diffusion lesson)

VERSION_LINES = (re.compile(r"^\[physicalai\] torch (\S+)\s+gpu (.+)$"),
                 re.compile(r"^\[physicalai\] lerobot (\S+) physicalai (\S+) physicalai-train (\S+)$"))


def seed_result(path: pathlib.Path) -> dict:
    data = json.loads(path.read_text())
    episodes = data["task_results"][0]["per_episode_data"]
    return {"episodes": len(episodes),
            "successes": sum(bool(e["success"]) for e in episodes),
            "episode_seeds": [episodes[0]["seed"], episodes[-1]["seed"]],
            "mean_max_reward": statistics.fmean(e["max_reward"] for e in episodes),
            "max_steps": data["metadata"]["max_steps"]}


def versions(log: pathlib.Path | None) -> dict:
    out: dict = {}
    if log is None:
        return out
    for line in log.read_text(errors="replace").splitlines():
        if m := VERSION_LINES[0].match(line):
            out.update(torch=m.group(1), gpu=m.group(2).strip())
        elif m := VERSION_LINES[1].match(line):
            out.update(lerobot=m.group(1), physicalai=m.group(2), physicalai_train=m.group(3))
    return out


def gpu_usage(path: pathlib.Path) -> dict:
    peak: dict[str, float] = {}
    util: dict[str, list[float]] = {}
    total = 0.0
    with path.open() as f:
        for row in csv.DictReader(f, skipinitialspace=True):
            i = row["index"]
            peak[i] = max(peak.get(i, 0.0), float(row["memory.used [MiB]"].split()[0]))
            util.setdefault(i, []).append(float(row["utilization.gpu [%]"].split()[0]))
            total = float(row["memory.total [MiB]"].split()[0])
    return {"gpus": len(peak), "memory_total_mib": total,
            "peak_memory_mib": {i: peak[i] for i in sorted(peak, key=int)},
            "mean_utilization_percent": {i: round(statistics.fmean(util[i]), 1) for i in sorted(util, key=int)}}


def summarize(run_root: pathlib.Path, log: pathlib.Path | None) -> dict:
    seeds = sorted((int(d.name[4:]), d) for d in run_root.glob("seed*") if d.name[4:].isdigit())
    per_seed = {s: seed_result(d / "benchmark" / "results.json") for s, d in seeds}
    successes = sum(r["successes"] for r in per_seed.values())
    episodes = sum(r["episodes"] for r in per_seed.values())
    rates = [100.0 * r["successes"] / r["episodes"] for r in per_seed.values()]
    low, high = wilson(successes, episodes)
    return {
        "run": run_root.name,
        "job": run_root.name.rsplit("_", 1)[-1],
        "versions": versions(log),
        "recipe": "configs/physicalai/act/pusht/default.yaml (ACT, batch 32, lr 1e-5, 70,000 steps)",
        "benchmark": "configs/benchmark/pusht.yaml (50 episodes per seed, 300 steps, seeds 100000 to 100049)",
        "seeds": len(per_seed),
        "per_seed": {str(s): r for s, r in per_seed.items()},
        "pooled": {"successes": successes, "episodes": episodes, "pc_success": 100.0 * successes / episodes,
                   "wilson95": [100.0 * low, 100.0 * high],
                   "note": "all seeds use the same 50 start states, so the pooled interval treats episodes as independent"},
        "across_seeds_pc_success": mean_interval(rates),
        "mean_max_reward": statistics.fmean(r["mean_max_reward"] for r in per_seed.values()),
        "gpu": gpu_usage(run_root / "gpu.csv") if (run_root / "gpu.csv").exists() else {},
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("run_root", type=pathlib.Path)
    p.add_argument("--log", type=pathlib.Path, help="Slurm output file of the job (for the versions)")
    p.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "summary.json")
    a = p.parse_args(argv)
    result = summarize(a.run_root.expanduser(), a.log)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1) + "\n")
    pooled = result["pooled"]
    print(f"{result['seeds']} seeds: {pooled['successes']}/{pooled['episodes']} = {pooled['pc_success']:.2f} % "
          f"(Wilson 95 % {pooled['wilson95'][0]:.2f} to {pooled['wilson95'][1]:.2f}) -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
