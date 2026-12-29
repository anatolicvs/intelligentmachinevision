"""Summary of an Isaac Sim run of the lesson: the JSON result of each step, its checks, and the numbers of the reports.

    $IMV_DATA/urdf2vla/venv/bin/python vla/urdf2vla/isaac/summarize.py --projects DIR --run DIR --out FILE.json

Reads only the small files of each project (logs/run_NN_<skill>.json, build/*_report.yaml, build/eval_report_NN.yaml)
and the step times that run_project.sh prints. Only the steps of this run (found in its logs) count. Each closed-loop
evaluation gets its success count and the 95 % Wilson interval. Images, videos, USD and HDF5 stay in the data folder.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from vla.urdf2vla.pins import scrub  # noqa: E402
from vla.vla_lab.benchmark_stats import wilson_interval  # noqa: E402

STEP_RE = re.compile(r"\[urdf2vla_isaac:(?P<robot>[^:]+):gpu(?P<gpu>\d+)\] (?P<skill>\w+): exit (?P<exit>-?\d+), "
                     r"status (?P<status>\w+), (?P<s>\d+) s")
REPORTS = ("import_report", "launch_report", "teleop_report", "collect_report", "eval_report")


def checks_of(report: dict) -> list[dict]:
    return [{"name": c.get("name"), "ok": c.get("ok"), "detail": c.get("detail")} for c in report.get("checks", [])]


def eval_summary(rep: dict) -> dict:
    eps = rep.get("episodes", [])
    n, k = len(eps), sum(e.get("outcome") == "success" for e in eps)
    lo, hi = wilson_interval(k, n) if n else (None, None)
    fails: dict[str, int] = {}
    for e in eps:
        if e.get("failure"):
            fails[e["failure"]] = fails.get(e["failure"], 0) + 1
    return {"mode": rep.get("mode"), "model": rep.get("model"), "execution_horizon": rep.get("execution_horizon"),
            "successes": k, "episodes": n, "wilson95": [lo, hi], "failures": fails,
            "by_object": {o: [sum(e.get("outcome") == "success" for e in eps if e.get("object") == o),
                              sum(e.get("object") == o for e in eps)] for o in sorted({e.get("object") for e in eps})},
            "checks": checks_of(rep)}


def summarize_project(p: Path, times: dict) -> dict:
    steps = []
    for f in sorted((p / "logs").glob("run_*.json"), key=lambda f: f.stem):
        key = f.stem.removeprefix("run_")
        if times and key not in times:
            continue  # a step of an earlier run
        try:
            r = json.loads(f.read_text() or "{}")
        except json.JSONDecodeError:
            r = {}
        skill = key
        data = r.get("data") or {}
        steps.append({"skill": skill, "status": r.get("status"), "seconds": times.get(skill), "errors": r.get("errors", [])[:3],
                      "warnings": len(r.get("warnings", [])), "checks": data.get("checks") if isinstance(data, dict) else None})
    reports = {}
    for name in REPORTS:
        f = p / "build" / f"{name}.yaml"
        if f.exists():
            rep = yaml.safe_load(f.read_text()) or {}
            keep = {k: v for k, v in rep.items() if isinstance(v, (int, float, str, bool)) or k in ("failures", "by_object")}
            keep["checks"] = checks_of(rep)
            if name == "eval_report":
                continue  # the numbered copies below hold every evaluation
            reports[name] = keep
    evals = []
    for f in sorted((p / "build").glob("eval_report_*.yaml"), key=lambda f: int(f.stem.rsplit("_", 1)[-1])):
        step = f"{int(f.stem.rsplit('_', 1)[-1]):02d}_evaluate_vla"
        if times and step not in times:
            continue
        evals.append({"step": step} | eval_summary(yaml.safe_load(f.read_text()) or {}))
    return {"robot": p.name, "steps": steps, "reports": reports, "evaluations": evals}


def main() -> int:
    a = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    a.add_argument("--projects", required=True)
    a.add_argument("--run", required=True)
    a.add_argument("--out", required=True)
    args = a.parse_args()
    run = Path(args.run)
    times: dict[str, dict] = {}
    gpus: dict[str, int] = {}
    for log in run.glob("*.log"):
        for m in STEP_RE.finditer(log.read_text(errors="replace")):
            times.setdefault(m["robot"], {})[m["skill"]] = int(m["s"])
            gpus[m["robot"]] = int(m["gpu"])
    rows = [summarize_project(Path(args.projects) / r, times.get(r, {})) | {"gpu": gpus.get(r)} for r in sorted(times)]
    smi = run / "nvidia_smi.csv"
    gpu_mem = {}
    if smi.exists():
        for line in smi.read_text().splitlines()[1:]:
            parts = [x.strip() for x in line.split(",")]
            if len(parts) >= 5:
                i, used = parts[1], int(parts[3].split()[0])
                gpu_mem[i] = max(gpu_mem.get(i, 0), used)
    out = {"kind": "urdf2vla_isaac_run", "run": run.name, "plan": (run / "plan.txt").read_text().splitlines()
           if (run / "plan.txt").exists() else [], "peak_gpu_memory_mib": gpu_mem, "robots": rows}
    Path(args.out).write_text(scrub(json.dumps(out, indent=1, ensure_ascii=False, default=str)) + "\n")
    print(f"[summarize] {len(rows)} robots -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
