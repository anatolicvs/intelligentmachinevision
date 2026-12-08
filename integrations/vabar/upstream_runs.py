"""Collect the output of slurms/vabar_routine.sh into the results files of the lesson.

    python -m integrations.vabar.upstream_runs collect RUN_FOLDER --job ID --host LABEL ...

The job runs upstream code only. This module reads what upstream wrote:

    RUN/verify/<cell>.txt                       the seed check of each cell
    RUN/routine/<cell>/**/episode_results.jsonl one line for each episode of a scripted routine
    RUN/record/**/0001/steps.npz                one recorded episode, step by step

It writes results/upstream_routine.json (the tables) and results/upstream_episode.json
(the signals of the recorded episode, each second step).
"""

import argparse
import json
import re
from pathlib import Path

from . import upstream
from .scoring import wilson

RESULTS = Path(__file__).resolve().parent / "results"

# Control steps for each simulated second, from the `control_hz` values in third_party/VABAR/tasks/<suite>/staging.py.
# The runner writes the simulated time only for a recorded episode; for the others the time is steps / control_hz.
CONTROL_HZ = {"tool_sorting": 50.0, "tool_hanging": 60.0, "gear_meshing": 60.0, "syringe_packing": 50.0,
              "cable_insertion": 60.0, "cable_routing": 60.0}


def read_verify(folder):
    """The seed check: for each cell, how many instances were compared and how many matched."""
    out = {}
    for path in sorted(Path(folder).glob("*.txt")):
        lines = [line for line in path.read_text().splitlines() if line.startswith(("ok ", "BAD"))]
        compared = [line for line in lines if "max |d|" in line]
        worst = max((float(m.group(1)) for line in compared if (m := re.search(r"max \|d\| ([0-9.e+-]+)", line))), default=None)
        out[path.stem] = {
            "instances": len(lines),
            "compared": len(compared),
            "matched": sum(line.startswith("ok ") for line in compared),
            "nothing_recorded": sum("no recorded transforms" in line for line in lines),
            "bad": sum(line.startswith("BAD") for line in lines),
            "largest_difference": worst,
        }
    return out


def read_routine(folder, cell_key):
    """The episodes of one cell and their score in both units."""
    rows = []
    for run in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        merged = run / "episode_results.jsonl"  # upstream merges the files of its worker processes (shards/) into this one
        for path in [merged] if merged.exists() else sorted(run.rglob("episode_results.jsonl")):
            for line in path.read_text().splitlines():
                if line.strip():
                    rows.append(json.loads(line))
    # A job that the scheduler starts again runs a finished cell one more time. Upstream then appends a second record
    # for each instance to the merged file. The newest record of an instance counts; the others are `earlier_records`.
    newest = {}
    for row in rows:
        newest[(row["task"], int(row["episode_id"]))] = row
    earlier_records = len(rows) - len(newest)
    rows = list(newest.values())
    tools = {}
    if upstream.available():
        for inst, doc in zip(upstream.cells()[cell_key]["instances"], upstream.documents(cell_key)):
            tools[(inst["task"], int(inst["episode"]))] = len(doc.groups)
    hz = CONTROL_HZ.get(cell_key.split("/")[0])
    episodes = []
    for row in rows:
        total = tools.get((row["task"], int(row["episode_id"])), 1)
        metrics = row.get("metrics") or {}
        # One sub-goal for each part of the top "And". Upstream names its truth goal.<index>.
        parts = [bool(metrics[f"goal.{g}"]) for g in range(total) if f"goal.{g}" in metrics]
        done = total if row["success"] else min(sum(parts), total - 1) if len(parts) == total and total > 1 else 0
        steps = int(row["episode_length"])
        episodes.append({
            "task": row["task"], "episode": int(row["episode_id"]), "success": bool(row["success"]),
            "reward": float(row["reward"]), "total": total, "done": done, "steps": steps,
            "sim_s": row.get("sim_s") if row.get("sim_s") is not None else (steps / hz if hz else None),
            "wall_s": row.get("wall_s"),
            "close_kind": row.get("close_kind", ""), "reason": row.get("termination_reason", ""),
            "error": row.get("error", ""),
            "held_s": metrics.get("held_s"),
            "goal": {k: v for k, v in (row.get("metrics") or {}).items() if k.startswith("goal") and not isinstance(v, list)},
        })
    episodes.sort(key=lambda e: (e["task"], e["episode"]))
    solved = sum(e["success"] for e in episodes)
    done, total = sum(e["done"] for e in episodes), sum(e["total"] for e in episodes)
    times = sorted(e["sim_s"] for e in episodes if e["success"] and e["sim_s"] is not None)
    median = None
    if times:
        mid = len(times) // 2
        median = times[mid] if len(times) % 2 else 0.5 * (times[mid - 1] + times[mid])
    return {
        "episodes": episodes, "instances": len(episodes), "solved": solved,
        "instance_rate": solved / len(episodes) if episodes else None,
        "instance_interval": list(wilson(solved, len(episodes))) if episodes else None,
        "objects": total, "objects_done": done, "object_rate": done / total if total else None,
        "object_interval": list(wilson(done, total)) if total else None,
        "median_cycle_s": median,
        "wall_s_sum": sum(e["wall_s"] or 0.0 for e in episodes),
        "earlier_records": earlier_records,
    }


def read_episode(run_folder, stride=2):
    """The signals of the recorded episode: time, tool pose, hand positions, reward."""
    import numpy as np

    found = sorted(Path(run_folder).rglob("steps.npz"))
    if not found:
        return None
    path = found[0]
    steps = np.load(path)
    row = json.loads((path.parents[1] / "episode_results.jsonl").read_text().splitlines()[0])
    tool_key = next(k for k in steps.files if k.startswith("obj_"))
    pick = slice(None, None, stride)

    def rounded(a, digits=5):
        return np.round(np.asarray(a, dtype=float), digits).tolist()

    return {
        "task": row["task"], "episode": row["episode_id"], "seed": row["seed"], "instruction": row.get("instruction"),
        "solution": row.get("solution"), "success": row["success"], "reward": row["reward"],
        "steps": int(row["episode_length"]), "sim_s": row.get("sim_s"), "wall_s": row.get("wall_s"),
        "renderer": row.get("renderer"), "metrics": row.get("metrics"), "stride": stride, "tool": tool_key[4:],
        "t": rounded(steps["sim_time"][pick]),
        "tool_xyz": rounded(steps[tool_key][pick, :3]),
        "left_hand_xyz": rounded(steps["left_ee_pose"][pick, :3]),
        "right_hand_xyz": rounded(steps["right_ee_pose"][pick, :3]),
        "left_gripper_command": rounded(steps["left_gripper_command"][pick], 4),
        "reward_t": rounded(steps["reward"][pick], 4),
        "success_t": steps["success"][pick].astype(int).tolist(),
    }


def collect(args):
    run = Path(args.run)
    cells = {}
    for folder in sorted((run / "routine").glob("*")):
        if not folder.is_dir():
            continue
        key = folder.name.rsplit("_", 1)[0] + "/" + folder.name.rsplit("_", 1)[1]
        exit_file = folder.with_suffix(".exit")
        if args.finished_only and not exit_file.exists():
            continue  # the job still runs this cell
        cells[key] = read_routine(folder, key)
        if exit_file.exists():
            code, seconds = exit_file.read_text().split()
            cells[key].update(exit_code=int(code), job_seconds=int(seconds))
    out = {
        "source": "slurms/vabar_routine.sh: upstream code of third_party/VABAR, unchanged",
        "job": args.job, "host": args.host, "gpu": args.gpu, "gpu_mib": int(args.gpu_mib),
        "driver": args.driver, "upstream_commit": args.commit,
        "verify": read_verify(run / "verify"),
        "routine": cells,
    }
    RESULTS.mkdir(exist_ok=True)
    target = RESULTS / (args.name + ".json")
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {target.relative_to(upstream.REPO)}: verify {len(out['verify'])} cells, routine {len(cells)} cells")
    episode = read_episode(run / "record")
    if episode is not None:
        episode.update(job=args.job, upstream_commit=args.commit)
        (RESULTS / "upstream_episode.json").write_text(json.dumps(episode) + "\n")
        print(f"wrote results/upstream_episode.json: {len(episode['t'])} samples")
    return 0


def repeats(args):
    """Set the records of several runs side by side: does the same frozen instance give the same run?"""
    by_instance, jobs = {}, []
    for run in map(Path, args.runs):
        jobs.append(run.name)
        for path in sorted(run.rglob("episode_results.jsonl")):
            parts = path.relative_to(run).parts
            if "shards" in parts:
                continue  # the merged file of the run folder holds the same rows
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                by_instance.setdefault(f"{row['task']}#{row['episode_id']}", []).append({
                    "job": run.name, "kind": "recorded" if parts[0] == "record" else "routine",
                    "success": bool(row["success"]), "steps": int(row["episode_length"]),
                    "close_kind": row.get("close_kind", ""), "error": row.get("error", ""),
                })
    several = {k: v for k, v in by_instance.items() if len(v) >= 2}
    out = {
        "source": "episode records of slurms/vabar_routine.sh, upstream code unchanged", "jobs": jobs,
        "instances_in_two_or_more_runs": len(several),
        "same_verdict_in_each_run": sum(len({r["success"] for r in v}) == 1 for v in several.values()),
        "same_step_count_in_each_run": sum(len({r["steps"] for r in v}) == 1 for v in several.values()),
        "largest_step_spread": max((max(r["steps"] for r in v) - min(r["steps"] for r in v)
                                    for v in several.values() if all(r["close_kind"] != "error" for r in v)), default=0),
        "errors": sorted({(r["job"], k, r["error"]) for k, v in by_instance.items() for r in v if r["error"]}),
        "instances": dict(sorted(by_instance.items())),
    }
    target = RESULTS / (args.name + ".json")
    target.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {target.relative_to(upstream.REPO)}: {len(by_instance)} instances, {len(several)} in two or more runs, "
          f"{out['same_step_count_in_each_run']} with one step count")
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("repeats")
    r.add_argument("runs", nargs="+", help="run folders of slurms/vabar_routine.sh")
    r.add_argument("--name", default="upstream_repeats")
    c = sub.add_parser("collect")
    c.add_argument("run")
    c.add_argument("--job", default="local")
    c.add_argument("--host", default="unknown")
    c.add_argument("--gpu", default="none")
    c.add_argument("--gpu-mib", default="0")
    c.add_argument("--driver", default="none")
    c.add_argument("--commit", default="unknown")
    c.add_argument("--name", default="upstream_routine", help="file name of the results file, without the ending")
    c.add_argument("--finished-only", action="store_true", help="leave out a cell that the job still runs")
    args = parser.parse_args(argv)
    return repeats(args) if args.command == "repeats" else collect(args)


if __name__ == "__main__":
    raise SystemExit(main())
