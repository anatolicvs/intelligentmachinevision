"""Collect the results of one run of slurms/flux3_action.sh into JSON tables.

    python -m vla.flux3_action.report --run $F3/runs/main --out vla/flux3_action/results

Writes droid.json (offline DROID windows), sim.json (closed loop, every round), training.json (LoRA cost and
step time) and resources.json (GPU utilization, GPU memory and CPU use of each stage).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

TOKEN = re.compile(r"([A-Za-z_][\w/]*):([-+0-9.eE]+)([KMB]?)(?![\w.])")
EVAL = re.compile(r"step (\d+): eval_loss=([-+0-9.eE]+)")
SCALE = {"": 1, "K": 1e3, "M": 1e6, "B": 1e9}


def _float_or_none(value: str) -> float | None:
    try:
        x = float(value)
    except ValueError:
        return None
    return x if math.isfinite(x) else None


def _scrub_collect_report(data: dict, run: Path) -> dict:
    """Replace any absolute path inside collect_report.json with a portable placeholder."""
    args = data.get("args")
    if isinstance(args, dict):
        extra = args.get("extra_seeds_file")
        if isinstance(extra, str) and extra.startswith("/"):
            p = Path(extra)
            try:
                rel = p.resolve().relative_to(run.resolve())
                args["extra_seeds_file"] = f"$FLUX3_ACTION_ROOT/runs/{run.name}/{rel.as_posix()}"
            except ValueError:
                args["extra_seeds_file"] = p.name
    return data


def train_log(path: Path) -> dict:
    """Mean of each metric over the logged training lines (after the first one: warm-up)."""
    rows = []
    for line in path.read_text(errors="replace").splitlines():
        if "step:" in line and "updt_s:" in line:
            rows.append({k: float(v) * SCALE[u] for k, v, u in TOKEN.findall(line)})
    if not rows:
        return {}
    body = rows[1:] or rows
    keys = sorted({k for r in body for k in r})
    out = {k: float(np.mean([r[k] for r in body if k in r])) for k in keys}
    out["last_step"] = rows[-1].get("step")
    out["last_loss"] = rows[-1].get("loss")
    out["log_lines"] = len(rows)
    out["eval_loss"] = [[int(a), float(b)] for a, b in EVAL.findall(path.read_text(errors="replace"))]
    return out


def stages(run: Path) -> list[dict]:
    spans: dict = {}
    for p in sorted(run.glob("stages_*.tsv")):
        for line in p.read_text().splitlines():
            t, name, what = line.split("\t")
            spans.setdefault((p.stem, name), {})[what] = int(t)
    return [{"job_id": stem.removeprefix("stages_"), "stage": name, "start": s["start"], "end": s["end"]}
            for (stem, name), s in spans.items() if "start" in s and "end" in s]


def gpu_samples(run: Path) -> list[tuple[float, int, float, float, float]]:
    out = []
    for p in sorted(run.glob("gpu_util_*.csv")):
        for row in csv.reader(p.open()):
            if len(row) < 5:
                continue
            try:
                t = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                out.append((t, int(row[1]), float(row[2].split()[0]), float(row[3].split()[0]),
                            float(row[4].split()[0])))
            except ValueError:
                continue
    return out


def cpu_samples(run: Path) -> list[tuple[float, float]]:
    """(time, busy percent) from vmstat -t lines: the last two fields are date and time."""
    out = []
    for p in sorted(run.glob("cpu_*.log")):
        for line in p.read_text().splitlines():
            f = line.split()
            if len(f) < 17 or not f[0].isdigit():
                continue
            t = datetime.strptime(f"{f[-2]} {f[-1]}", "%Y-%m-%d %H:%M:%S").timestamp()
            out.append((t, 100.0 - float(f[14])))
    return out


# evaluation folders of each stage: their episodes and policy calls give the throughput of the stage
STAGE_EVALS = {"zeroshot": ["zero_shot"], "eval1": ["mine_1", "round1"], "eval2": ["round2"], "serve": ["serve"]}


def eval_counts(run: Path, labels: list[str]) -> tuple[int, int]:
    """(episodes, policy calls) of the JSONL files of the evaluation folders."""
    episodes = calls = 0
    for label in labels:
        for p in (run / "eval" / label).glob("*.jsonl"):
            for line in p.read_text().splitlines():
                if line.strip():
                    episodes += 1
                    calls += json.loads(line)["chunks"]
    return episodes, calls


def foreign_processes(run: Path) -> list[tuple[int, int, int, int, str]]:
    """(time, GPU index, pid, MiB, command) of GPU processes that are not part of this lesson."""
    index = {}
    for p in run.glob("gpu_index_*.csv"):
        for line in p.read_text().splitlines():
            i, uuid = (x.strip() for x in line.split(","))
            index[uuid] = int(i)
    out = []
    for p in run.glob("gpu_procs_*.tsv"):
        for line in p.read_text().splitlines():
            f = line.split("\t")
            if len(f) < 5 or not f[0].isdigit() or "flux3_action" in f[4] or "flux_action" in f[4]:
                continue
            if f[4].strip() == "" or "mps-server" in f[4]:
                continue
            out.append((int(f[0]), index.get(f[1], -1), int(f[2]), int(f[3] or 0), f[4].strip()))
    return out


def resources(run: Path) -> list[dict]:
    g, c, other = gpu_samples(run), cpu_samples(run), foreign_processes(run)
    table = []
    for s in stages(run):
        rows = [x for x in g if s["start"] <= x[0] <= s["end"]]
        per = defaultdict(list)
        for _, i, util, used, total in rows:
            per[i].append((util, used, total))
        cpu = [b for t, b in c if s["start"] <= t <= s["end"]]
        table.append({
            "job_id": s["job_id"], "stage": s["stage"], "minutes": (s["end"] - s["start"]) / 60,
            "gpu": {i: {"util_mean": float(np.mean([u for u, _, _ in v])),
                        "mem_max_gib": max(m for _, m, _ in v) / 1024,
                        "mem_max_frac": max(m / t for _, m, t in v)} for i, v in sorted(per.items())},
            "cpu_busy_mean_pct": float(np.mean(cpu)) if cpu else None,
            # processes of other work on the same GPUs during the stage: its timings are then shared
            "other_gpu_processes": sorted({(gpu, pid, cmd[:80]) for t, gpu, pid, _, cmd in other
                                           if s["start"] <= t <= s["end"]}),
        })
        if s["stage"] in STAGE_EVALS:
            if s["end"] > s["start"]:
                episodes, calls = eval_counts(run, STAGE_EVALS[s["stage"]])
                hours = (s["end"] - s["start"]) / 3600
                table[-1].update(episodes=episodes, episodes_per_hour=episodes / hours,
                                 chunks=calls, chunks_per_s=calls / (hours * 3600))
            else:
                table[-1]["skipped"] = True
    return table


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    run, out = args.run, args.out
    out.mkdir(parents=True, exist_ok=True)

    if (run / "droid_report.json").exists():
        shutil.copy(run / "droid_report.json", out / "droid.json")
    sim = {p.stem: json.loads(p.read_text()) for p in sorted((run / "eval").glob("*.json"))}
    (out / "sim.json").write_text(json.dumps(sim, indent=1, allow_nan=False))

    training = {}
    if (run / "train_cost.tsv").exists():
        for line in (run / "train_cost.tsv").read_text().splitlines():
            name, ngpu, batch, steps, seconds = line.split("\t")
            windows = int(ngpu) * int(batch) * int(steps)
            entry = {"gpus": int(ngpu), "batch_per_gpu": int(batch), "steps": int(steps), "windows": windows,
                     "wall_s": int(seconds), "windows_per_s_wall": windows / max(int(seconds), 1),
                     "gpu_hours": int(ngpu) * int(seconds) / 3600}
            log = run / "logs" / f"train_{name}.log"
            if log.exists():
                entry["log_means"] = train_log(log)
            report = run / "data" / name / "collect_report.json"
            if report.exists():
                entry["data"] = _scrub_collect_report(json.loads(report.read_text()), run)
            training[name] = entry
    if (run / "probe.tsv").exists():  # batch, exit code, peak GiB allocated, update s, GPU MiB
        training["probe"] = [
            {"batch_per_gpu": int(b), "exit_code": int(rc), "peak_allocated_gib": _float_or_none(gb),
             "update_s": _float_or_none(st), "gpu_memory_gib": float(mib) / 1024}
            for b, rc, gb, st, mib in (line.split("\t") for line in (run / "probe.tsv").read_text().splitlines())]
    (out / "training.json").write_text(json.dumps(training, indent=1, allow_nan=False))
    (out / "resources.json").write_text(json.dumps(resources(run), indent=1, allow_nan=False))
    print(f"[report] {out}: droid.json sim.json training.json resources.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())
