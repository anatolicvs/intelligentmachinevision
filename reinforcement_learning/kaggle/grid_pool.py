"""Runs one grid of experiments.run with several processes at the same time.

The launcher of the repository has two backends. "local" runs the experiments in series. "slurm"
starts one array task for each experiment. A notebook has no time for the first and no Slurm for
the second. This module builds the grid with the functions of experiments/run.py. Then it starts
the entry point of one Slurm array task for each experiment:

    python -m experiments.run_entrypoint MANIFEST INDEX

WORKERS processes run at the same time, each with one thread. Thus each run does the same work as
its Slurm array task in the repository.

Run from the laboratory folder (the folder that holds experiments/):

    python PATH/grid_pool.py --workers 4 --stamp 2026-11-28_00-00-00 -- \
        ppo --exp_name ppo_so100_clip_2m --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --total_iterations 1000 --dt

Give --grid "ARGUMENTS" one time for each grid to run the experiments of several grids with one
set of processes. --stamp sets the date and the time of the folder names. The launcher takes the time of the start.
The report script algorithms/kl_brakes_report.py reads the folders of 2026-11-28, thus a notebook
gives this date.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def build(launcher_args, data_dir=None, stamp=None):
    """Returns (manifest path, list of experiments) for the arguments of experiments.run."""
    from experiments import run as launcher
    from experiments.run_utils import write_manifest

    algo, thunk = launcher.resolve_algo(launcher_args[0])
    exp_name, arg_dict, shorthands, run_kwargs = launcher.parse_args(algo, launcher_args[1:])
    launcher.check_kwargs(thunk, arg_dict)
    grid = launcher.build_grid(exp_name, arg_dict, shorthands)
    now = time.strptime(stamp, "%Y-%m-%d_%H-%M-%S") if stamp else time.localtime()
    data_dir = data_dir or run_kwargs.get("data_dir")
    experiments = grid.experiments(data_dir, bool(run_kwargs.get("datestamp", False)), now)
    manifest = write_manifest(exp_name, thunk, experiments, run_kwargs.get("num_cpu", 1), data_dir, now)
    return manifest, experiments


def run_one(manifest, index, experiment, lab):
    """One experiment in a new Python process with one thread. Returns (index, exit code, seconds)."""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(lab), env.get("PYTHONPATH")]))
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env[name] = "1"
    output_dir = Path(experiment["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with open(output_dir / "stdout.txt", "w") as log:
        code = subprocess.run([sys.executable, "-m", "experiments.run_entrypoint", str(manifest), str(index)],
                              cwd=lab, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return index, code, time.time() - start


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--workers", type=int, default=4, help="processes at the same time")
    parser.add_argument("--data-dir", default=None, help="parent folder of the results; default: logs/experiments")
    parser.add_argument("--stamp", default=None, help="date and time of the folder names: YYYY-MM-DD_HH-MM-SS")
    parser.add_argument("--keep-finished", action="store_true",
                        help="do not run an experiment again when its pyt_save/model.pt exists")
    parser.add_argument("--grid", action="append", default=[], metavar="TEXT",
                        help="the arguments of experiments.run for one grid, as one text. Repeat it for more grids: "
                             "all experiments of all grids then share the processes")
    parser.add_argument("launcher", nargs=argparse.REMAINDER, help="-- and then the arguments of experiments.run")
    args = parser.parse_args(argv)
    grids = [shlex.split(text) for text in args.grid]
    if args.launcher:
        grids.append(args.launcher[1:] if args.launcher[0] == "--" else args.launcher)
    if not grids or not all(grids):
        parser.error("give the arguments of experiments.run after --, or with --grid")

    lab = Path.cwd()
    sys.path.insert(0, str(lab))
    jobs, total = [], 0
    for launcher_args in grids:
        manifest, experiments = build(launcher_args, args.data_dir, args.stamp)
        total += len(experiments)
        jobs += [(manifest, index, experiment) for index, experiment in enumerate(experiments)
                 if not (args.keep_finished and (Path(experiment["output_dir"]) / "pyt_save" / "model.pt").is_file())]
    print(f"[grid_pool] {len(grids)} grids, {total} experiments, {len(jobs)} to run, "
          f"{args.workers} at the same time", flush=True)
    start, failed = time.time(), []
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = pool.map(lambda job: run_one(job[0], job[1], job[2], lab), jobs)
        for (_, _, experiment), (_, code, seconds) in zip(jobs, results):
            print(f"[grid_pool] {experiment['exp_name']} seed {experiment['seed']}: exit {code}, {seconds:.0f} s",
                  flush=True)
            if code != 0:
                failed.append(experiment["output_dir"])
    print(json.dumps({"grids": len(grids), "experiments": total, "ran": len(jobs),
                      "failed": len(failed), "seconds": round(time.time() - start, 1)}))
    for folder in failed:
        print(f"[grid_pool] failed: read {folder}/stdout.txt", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
