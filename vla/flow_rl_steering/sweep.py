# SPDX-License-Identifier: Apache-2.0
"""Runs many RL runs side by side on one node, as many as the GPU memory holds.

    python -m vla.flow_rl_steering.sweep --seeds 16 --procs 128 --gpus 4 --mem-limit 125 \
        --group "OUT/narrow|nominal,blocked|res_ppo,noise_ppo,dsrl_sac,res_sac||" \
        --group "OUT/narrow|blocked|dsrl_sac|_b3|--bound 3.0"

A group is ROOT|VARIANTS|METHODS|TAG|EXTRA: the folder with base.pt, comma lists, a suffix of the method folder
and more arguments for run.py. Each run writes ROOT/runs/<variant>/<method><tag>/seed<k>.{json,pt,log}; finished
runs are skipped. One line for each finished run goes to ROOT/runs/sweep.jsonl (exit code, seconds, GPU).

Placement: a run goes to the GPU with the least planned memory, if the planned memory stays below MEM_LIMIT GiB and
fewer than PROCS runs are active. The plan of a run is the largest peak of its learner seen so far
(torch.cuda.max_memory_reserved, which each run writes to <run>.mem), plus the CUDA context; before the first
peak it is --need-ppo or --need-sac. A run that stops with "out of memory" goes back into the queue (at most twice).
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group", action="append", required=True, help="ROOT|VARIANTS|METHODS|TAG|EXTRA")
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--gpus", type=int, default=4)
    ap.add_argument("--mem-limit", type=float, default=0.0, help="GiB of planned memory per GPU; 0: no limit")
    ap.add_argument("--need-ppo", type=float, default=2.0, help="GiB, first plan of a PPO run")
    ap.add_argument("--need-sac", type=float, default=5.0, help="GiB, first plan of a SAC run")
    ap.add_argument("--context", type=float, default=0.6, help="GiB of a CUDA context, added to measured peaks")
    args = ap.parse_args(argv)
    jobs = []
    for seed in range(args.seeds):          # seed first: every group gets its first seeds early
        for g in args.group:
            root, variants, methods, tag, extra = g.split("|")
            root = pathlib.Path(root)
            for variant in variants.split(","):
                for method in methods.split(","):
                    out = root / "runs" / variant / f"{method}{tag}" / f"seed{seed}.json"
                    if not out.exists():
                        jobs.append([root, variant, method, seed, out, extra, 0])
    print(f"[sweep] {len(jobs)} runs, at most {args.procs} at a time on {args.gpus} GPUs, "
          f"memory plan {args.mem_limit or 'unlimited'} GiB per GPU", flush=True)
    need = {"ppo": args.need_ppo, "sac": args.need_sac}
    seen = {"ppo": 0.0, "sac": 0.0}          # largest measured peak + context of each learner
    running, start = [], time.time()
    n_gpu = max(args.gpus, 1)

    def plan_of(learner):
        return seen[learner] if seen[learner] > 0 else need[learner]

    while jobs or running:
        for item in running:                 # live peaks of the active runs
            mem = item[2][4].with_suffix(".mem")
            if mem.exists():
                try:
                    seen[item[3]] = max(seen[item[3]], float(mem.read_text()) + args.context)
                except ValueError:
                    pass
        planned = [0.0] * n_gpu
        for item in running:
            planned[item[5]] += plan_of(item[3])
        while jobs and len(running) < args.procs:
            pick = None
            for j in jobs:
                learner = "ppo" if j[2].endswith("ppo") else "sac"
                gpu = min(range(len(planned)), key=planned.__getitem__)
                if not args.mem_limit or planned[gpu] + plan_of(learner) <= args.mem_limit:
                    pick = (j, learner, gpu)
                    break
            if pick is None:
                break
            job, learner, gpu = pick
            jobs.remove(job)
            root, variant, method, seed, out, extra, tries = job
            out.parent.mkdir(parents=True, exist_ok=True)
            plan = plan_of(learner)
            planned[gpu] += plan
            cmd = [sys.executable, "-m", "vla.flow_rl_steering.run", "--base", str(root / "base.pt"),
                   "--method", method, "--variant", variant, "--seed", str(seed), "--out", str(out), *extra.split()]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)} if args.gpus else dict(os.environ)
            fh = open(out.with_suffix(".log"), "w")
            p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env)
            running.append((p, fh, job, learner, plan, gpu, time.time()))
        time.sleep(2)
        for item in list(running):
            p, fh, job, learner, plan, gpu, t0 = item
            if p.poll() is None:
                continue
            fh.close()
            running.remove(item)
            root, out = job[0], job[4]
            record = {"run": str(out.relative_to(root)), "exit": p.returncode, "gpu": gpu,
                      "seconds": round(time.time() - t0, 1), "planned_gib": round(plan, 2)}
            if p.returncode == 0:
                peak = json.loads(out.read_text()).get("gpu_memory_max_reserved_gib")
                if peak is not None:
                    record["peak_reserved_gib"] = peak
                    seen[learner] = max(seen[learner], peak + args.context)
            elif "out of memory" in out.with_suffix(".log").read_text() and job[6] < 2:
                job[6] += 1
                jobs.insert(0, job)
                record["requeued"] = True
            else:
                print(f"[sweep] FAILED {out} (exit {p.returncode}), see {out.with_suffix('.log')}", flush=True)
            with (root / "runs" / "sweep.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
    print(f"[sweep] done in {time.time() - start:.0f} s", flush=True)


if __name__ == "__main__":
    main()
