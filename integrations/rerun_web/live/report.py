"""Summary of one live run (ours): latency percentiles, GPU use and the result tables, from the run folder.

  python -m integrations.rerun_web.live.report --run $IMV_DATA/rerun_web/live_runs/JOB [--wall SECONDS]

Reads backend/sessions.jsonl (one line per session with the raw timings), gpu_util.csv (nvidia-smi samples) and
the JSON files of parity_embed.py, bench_embed.py, run_eval.py and check_live_browser.py. Writes summary.json.
Standard library and NumPy only.
"""

from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys
from collections import defaultdict

import numpy as np


def pct(values) -> dict | None:
    v = np.asarray(list(values), float)
    if v.size == 0:
        return None
    return {"n": int(v.size), "p50": round(float(np.percentile(v, 50)), 2), "p95": round(float(np.percentile(v, 95)), 2),
            "mean": round(float(v.mean()), 2), "max": round(float(v.max()), 2)}


def gpu_use(path: pathlib.Path) -> dict:
    util, mem = defaultdict(list), defaultdict(list)
    if not path.is_file():
        return {}
    for row in csv.reader(path.open()):
        if len(row) >= 4 and row[1].strip().isdigit():
            g = int(row[1])
            util[g].append(float(row[2].strip().split()[0]))
            mem[g].append(float(row[3].strip().split()[0]))
    return {g: {"mean_util_percent": round(sum(u) / len(u), 1), "max_memory_mib": max(mem[g]), "samples": len(u)}
            for g, u in sorted(util.items())}


def sessions(path: pathlib.Path) -> dict:
    rows = [json.loads(line) for line in path.open()] if path.is_file() else []
    done = [r for r in rows if r["status"] == "done"]
    return {"sessions": len(rows), "done": len(done),
            "by_status": {s: sum(r["status"] == s for r in rows) for s in sorted({r["status"] for r in rows})},
            "embed_ms": pct(1000 * r["embed_s"] for r in done if r.get("embed_s") is not None),
            "embed_wait_ms": pct(1000 * r["embed_wait_s"] for r in done if r.get("embed_wait_s") is not None),
            "action_ms": pct(1000 * a for r in done for a in r["action_s"]),
            "policy_compute_ms": pct(1000 * a for r in done for a in r["compute_s"]),
            "sim_step_ms": pct(1000 * a for r in done for a in r["sim_s"]),
            "rerun_flush_ms": pct(1000 * a for r in done for a in r["log_s"]),
            "episode_s": pct(r["episode_s"] for r in done),
            "queue_wait_s": pct(r["queue_wait_s"] for r in done),
            "request_s": pct(r["request_s"] for r in done)}


def load_json(path: pathlib.Path):
    return json.loads(path.read_text()) if path.is_file() else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, required=True)
    parser.add_argument("--wall", type=float, default=None)
    args = parser.parse_args()
    run = args.run
    out = {"wall_s": args.wall, "gpus": (run / "gpus.txt").read_text().strip().splitlines()
           if (run / "gpus.txt").is_file() else [], "gpu_use": gpu_use(run / "gpu_util.csv"),
           "latency": sessions(run / "backend" / "sessions.jsonl")}
    emb = load_json(run / "parity_embed.json")
    if emb:
        out["parity_embed"] = {"summary": emb["summary"],
                               "pair": {k: v for k, v in emb["pair"].items() if k != "max_abs_diff_per_position"}}
    bench = load_json(run / "bench_embed.json")
    if bench:
        out["bench_embed"] = {"invariance_max_abs_diff": bench["invariance"]["max_abs_diff"],
                              "concurrency": [{k: r[k] for k in ("clients", "per_second", "latency_ms", "errors")}
                                              for r in bench["concurrency"]],
                              "batch": bench["batch"]}
    par = load_json(run / "parity_policy.json")
    if par:
        out["parity_policy"] = {"by_text": par["by_text"], "all_same_verdict": par["all_same_verdict"],
                                "repeats": par.get("repeats")}
        lesson = [r for r in par["episodes"] if "lesson_cube_diff_m" in r and r["source"] == "stored"]
        if lesson:
            out["parity_policy"]["stored_vs_lesson"] = {
                "episodes": len(lesson), "same_verdict": sum(r["verdict"] == r["lesson_verdict"] for r in lesson),
                "cube_diff_m": pct(r["lesson_cube_diff_m"] for r in lesson)}
    para = load_json(run / "paraphrases.json")
    if para:
        out["paraphrases"] = {g: para[g] for g in ("paraphrase", "adversarial")}
        out["paraphrases"]["by_wording"] = para["by_wording"]
    load = load_json(run / "load.json")
    if load:
        out["load"] = load["runs"]
        out["load_slots"] = load["slots"]
    browser = {}
    for p in sorted((run / "browser").glob("*.json")):
        b = json.loads(p.read_text())
        browser[p.stem] = {k: b.get(k) for k in ("instruction", "goal", "verdict", "status", "verdict_episode",
                                                  "outcome", "viewer_ready_s", "first_running_s", "episode_wall_s",
                                                  "samples", "active_matches", "change_3d", "change_cameras",
                                                  "browser", "console_errors")}
    out["browser"] = browser
    (run / "summary.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: out[k] for k in ("wall_s", "gpu_use", "latency")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
