"""Summary of the GPU and CPU logs of one Slurm job (written by slurms/offline_to_online.sh).

    python monitor_summary.py RUNS/monitor_JOBID [--skip_s 120] [--runs RUNS/STAGE]

Prints the mean GPU utilization, the mean and peak memory of each GPU, the mean busy share of all CPU cores, and
writes summary.json into the same folder. The first --skip_s seconds (start-up, compilation) are left out of the means.
It also reads train.csv of each run of the job (the --runs folder, else the list RUNS/manifests/<job id>.txt):
updates per second of one process in the offline phase, environment steps per second in the online phase (mean per
agent), and the sum over all processes of the job.
"""
import argparse
import csv
import glob
import json
import os
from datetime import datetime


def read_gpu(path):
    rows = []
    with open(path) as f:
        for r in csv.reader(f):
            if not r or r[0].startswith("timestamp"):
                continue
            try:
                t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
                rows.append((t, int(r[1]), float(r[2]), float(r[3]), float(r[4])))
            except ValueError:
                continue
    return rows


def read_cpu(path):
    rows = []
    with open(path) as f:
        for r in csv.DictReader(f):
            rows.append((datetime.fromisoformat(r["time"]), float(r["cpu_busy_percent"]), float(r["load1"]),
                         int(r["processes"])))
    return rows


def run_rates(run_dir):
    """(offline updates/s, online env steps/s, total updates) of one run from its train.csv."""
    path = os.path.join(run_dir, "train.csv")
    if not os.path.exists(path):
        return None
    off, on, updates = [], [], 0
    with open(path) as f:
        for r in csv.DictReader(f):
            if not r.get("time/elapsed_s"):
                continue
            row = (float(r["step"]), float(r["time/elapsed_s"]))
            if on or (off and row[1] < off[-1][1]):  # the online loop starts its own clock
                on.append(row)
            else:
                off.append(row)
            if r.get("online/updates"):
                updates = max(updates, int(float(r["online/updates"])))
    rate = lambda xs: (xs[-1][0] - xs[0][0]) / (xs[-1][1] - xs[0][1]) if len(xs) > 1 and xs[-1][1] > xs[0][1] else None
    return rate(off), rate(on), (off[-1][0] if off else 0) + updates


def runs_of_job(monitor_dir):
    """(agent, run folder) of each run that the job started: RUNS/manifests/<job id>.txt, written by experiments.py."""
    root = os.path.dirname(os.path.abspath(monitor_dir))
    job = os.path.basename(os.path.normpath(monitor_dir)).split("_", 1)[1]
    path = os.path.join(root, "manifests", f"{job}.txt")
    items = []
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                agent, pattern = line.rstrip("\n").split("\t")
                found = glob.glob(os.path.join(root, pattern))
                if found:
                    items.append((agent, max(found, key=os.path.getmtime)))
    return items


def runs_in_folder(runs_dir):
    """(agent, run folder) of each run in one folder; run names ENV_AGENT_sdSEED_... (pilot and smoke stages)."""
    return [(name.split("_sd")[0].split("_")[1], os.path.join(runs_dir, name)) for name in sorted(os.listdir(runs_dir))]


def throughput(items):
    per_agent, total_updates = {}, 0
    for agent, run_dir in items:
        res = run_rates(run_dir)
        if res is None:
            continue
        per_agent.setdefault(agent, {"runs": 0, "offline": [], "online": []})
        a = per_agent[agent]
        a["runs"] += 1
        if res[0]:
            a["offline"].append(res[0])
        if res[1]:
            a["online"].append(res[1])
        total_updates += res[2]
    mean = lambda xs: round(sum(xs) / len(xs), 1) if xs else None
    return {"per_agent": {k: {"runs": v["runs"], "offline_updates_per_s": mean(v["offline"]),
                              "online_env_steps_per_s": mean(v["online"])} for k, v in per_agent.items()},
            "total_updates": int(total_updates)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("monitor_dir")
    ap.add_argument("--skip_s", type=float, default=120.0)
    ap.add_argument("--runs", default=None, help="stage folder with one folder per run")
    args = ap.parse_args()
    gpu_path, cpu_path = os.path.join(args.monitor_dir, "gpu.csv"), os.path.join(args.monitor_dir, "cpu.csv")
    gpu = read_gpu(gpu_path) if os.path.exists(gpu_path) else []
    cpu = read_cpu(cpu_path) if os.path.exists(cpu_path) else []
    out = {"gpus": {}}
    if gpu:
        t0 = gpu[0][0]
        for idx in sorted({r[1] for r in gpu}):
            rs = [r for r in gpu if r[1] == idx and (r[0] - t0).total_seconds() >= args.skip_s] or \
                 [r for r in gpu if r[1] == idx]
            util = [r[2] for r in rs]
            mem = [r[3] for r in rs]
            total = rs[0][4]
            out["gpus"][idx] = {
                "samples": len(rs),
                "util_mean_percent": round(sum(util) / len(util), 1),
                "mem_mean_mib": round(sum(mem) / len(mem)),
                "mem_peak_mib": round(max(mem)),
                "mem_total_mib": round(total),
                "mem_peak_percent": round(100 * max(mem) / total, 1),
            }
            g = out["gpus"][idx]
            print(f"GPU {idx}: utilization {g['util_mean_percent']} %, memory mean {g['mem_mean_mib']} MiB, "
                  f"peak {g['mem_peak_mib']} of {g['mem_total_mib']} MiB ({g['mem_peak_percent']} %)")
    if cpu:
        t0 = cpu[0][0]
        rs = [r for r in cpu if (r[0] - t0).total_seconds() >= args.skip_s] or cpu
        out["cpu"] = {
            "samples": len(rs),
            "busy_mean_percent": round(sum(r[1] for r in rs) / len(rs), 1),
            "load1_mean": round(sum(r[2] for r in rs) / len(rs), 1),
            "processes_mean": round(sum(r[3] for r in rs) / len(rs), 1),
        }
        c = out["cpu"]
        print(f"CPU: busy {c['busy_mean_percent']} % of all cores, load {c['load1_mean']}, "
              f"training processes {c['processes_mean']}")
    items = runs_in_folder(args.runs) if args.runs and os.path.isdir(args.runs) else runs_of_job(args.monitor_dir)
    if items:
        out["throughput"] = tp = throughput(items)
        for k, v in tp["per_agent"].items():
            print(f"{k}: {v['runs']} runs, offline {v['offline_updates_per_s']} updates/s per process, "
                  f"online {v['online_env_steps_per_s']} env steps/s per process")
        if gpu:
            wall = (gpu[-1][0] - gpu[0][0]).total_seconds()
            tp["wall_s"] = round(wall)
            tp["node_updates_per_s"] = round(tp["total_updates"] / wall)
            print(f"node: {tp['total_updates']} updates in {wall:.0f} s = {tp['node_updates_per_s']} updates/s")
    with open(os.path.join(args.monitor_dir, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
