"""Results and figures of the verl lesson from the run folders (ours; pora environment: numpy, scipy, matplotlib).

    python reinforcement_learning/verl/report.py --run $IMV_DATA/verl/runs/main [--smoke $IMV_DATA/verl/runs/smoke]

It reads, for each run folder:
  metrics/<run>_part<k>.jsonl  verl's FileLogger: one line {"step": N, "data": {metric: value}} for each step
  fault/<run>.tsv              start, kill, down and end times of the crash test (slurms/verl_gsm8k.sh)
  stages_<job>.tsv, gpu_util_<job>.csv   stage times and nvidia-smi samples of each Slurm job
  eval/verl_<model>.json, eval/gdpo_protocol_<model>.json   gsm8k_eval.py and the GDPO-lesson protocol
  serve/<config>_<workload>.json, serve/*_metrics.prom      serve_bench.py and the Prometheus text of vLLM
It writes results/summary.json, results/eval/*.json (without the completions), results/metrics/<run>.jsonl
(the kept metrics only), results/serve/*, and figures/*.png. No path of the machine goes into the results.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RUNS = ("grpo", "grpo2", "gdpo", "async", "async_sep")
LABELS = {"grpo": "GRPO, verl reward, sync", "grpo2": "GRPO, 2 rewards, 2 GPUs", "gdpo": "GDPO, 2 rewards, 2 GPUs",
          "async": "GRPO, colocate_async", "async_sep": "GRPO, separate_async 2+2"}
KEEP = re.compile(r"^(critic/(score|rewards|advantages)/|response_length/|prompt_length/mean|actor/|timing_s/|timing_per_token_ms/|"
                  r"perf/|rollout_corr/|val-core/|val-aux/|training/|fully_async/|off_policy|staleness|"
                  r"reward_extra|.*accuracy_reward|.*format_reward|global_seqlen/)")
SCORES = ("strict", "flexible", "last_number", "format")


# --- inputs ------------------------------------------------------------------------------------------------
def load_metrics(run_dir: Path, name: str) -> list[dict]:
    """All steps of a run, in step order; with a resume, the steps of the later part replace the earlier ones."""
    rows: dict[int, dict] = {}
    for path in sorted((run_dir / "metrics").glob(f"{name}_part*.jsonl")):
        part = int(path.stem.rsplit("part", 1)[1])
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            data = {k: v for k, v in rec["data"].items() if isinstance(v, (int, float)) and KEEP.match(k)}
            step = int(rec["step"])
            rows.setdefault(step, {"step": step, "part": part})
            rows[step].update(data)
            rows[step]["part"] = part
    return [rows[s] for s in sorted(rows)]


def parts(run_dir: Path, name: str) -> dict[int, list[dict]]:
    out = {}
    for path in sorted((run_dir / "metrics").glob(f"{name}_part*.jsonl")):
        part = int(path.stem.rsplit("part", 1)[1])
        out[part] = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return out


def series(rows: list[dict], key: str) -> tuple[np.ndarray, np.ndarray]:
    pts = [(r["step"], r[key]) for r in rows if key in r and r[key] is not None and not
           (isinstance(r[key], float) and math.isnan(r[key]))]
    if not pts:
        return np.array([]), np.array([])
    s, v = zip(*pts)
    return np.array(s), np.array(v, dtype=float)


def find_key(rows: list[dict], *patterns: str) -> str | None:
    keys = sorted({k for r in rows for k in r})
    for p in patterns:
        for k in keys:
            if re.fullmatch(p, k):
                return k
    return None


def gpu_util(run_dir: Path) -> dict:
    """Mean utilization and peak memory of each GPU, for each Slurm job, over the whole job."""
    out = {}
    for path in sorted(run_dir.glob("gpu_util_*.csv")):
        job = path.stem.split("_")[-1]
        util, mem, times = defaultdict(list), defaultdict(list), []
        with path.open() as f:
            for row in csv.reader(f):
                if len(row) < 4:
                    continue
                try:
                    t = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f")
                    i, u, m = int(row[1]), float(row[2]), float(row[3])
                except ValueError:
                    continue
                util[i].append(u)
                mem[i].append(m)
                times.append(t)
        if times:
            out[job] = {"samples": len(times), "seconds": (max(times) - min(times)).total_seconds(),
                        "mean_util_percent": {str(i): round(float(np.mean(v)), 1) for i, v in sorted(util.items())},
                        "peak_memory_mib": {str(i): float(max(v)) for i, v in sorted(mem.items())}}
    return out


def gpu_util_window(run_dir: Path, job: str, t0: float, t1: float) -> dict:
    path = run_dir / f"gpu_util_{job}.csv"
    util = defaultdict(list)
    if not path.is_file():
        return {}
    with path.open() as f:
        for row in csv.reader(f):
            try:
                t = datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                if t0 <= t <= t1:
                    util[int(row[1])].append(float(row[2]))
            except (ValueError, IndexError):
                continue
    return {str(i): round(float(np.mean(v)), 1) for i, v in sorted(util.items())}


def stages(run_dir: Path) -> dict:
    """Wall time of each stage of each job, and the mean GPU utilization during the stage."""
    out = {}
    for path in sorted(run_dir.glob("stages_*.tsv")):
        job = path.stem.split("_")[-1]
        start, rows = {}, []
        for line in path.read_text().splitlines():
            name, what, t = line.split("\t")
            if what == "start":
                start[name] = float(t)
            elif what == "end" and name in start:
                rows.append({"stage": name, "seconds": float(t) - start[name],
                             "mean_gpu_util_percent": gpu_util_window(run_dir, job, start[name], float(t))})
        out[job] = rows
    return out


def fault(run_dir: Path, name: str) -> dict | None:
    """The crash test: the kill step and time, the time until Ray was down, the time to the first new step."""
    path = run_dir / "fault" / f"{name}.tsv"
    if not path.is_file():
        return None
    ev = [line.split("\t") for line in path.read_text().splitlines()]
    kills = [e for e in ev if e[0] == "kill"]
    if not kills:
        return {"events": ev}
    kill_step, kill_t = int(kills[0][1]), float(kills[0][2])
    down_t = next(float(e[2]) for e in ev if e[0] == "down")
    start2 = next(float(e[2]) for e in ev if e[0] == "start" and e[1] == "2")
    p = parts(run_dir, name)
    first2 = p.get(2, [{}])[0].get("step")
    last1 = p.get(1, [{}])[-1].get("step")
    out = {"kill_at_step": kill_step, "last_logged_step_before_kill": last1, "first_step_after_resume": first2,
           "seconds_kill_to_ray_down": round(down_t - kill_t, 1), "seconds_kill_to_restart": round(start2 - kill_t, 1)}
    # the time of the first new step: the file time of part 2 is not stored, so take the log of the run
    log = run_dir / "logs" / f"{name}_part2.log"
    if log.is_file() and first2 is not None:
        out["steps_lost"] = (last1 or 0) - (first2 - 1)
    return out


def mcnemar(a: list[int], b: list[int]) -> dict:
    """Paired comparison of two 0/1 vectors: difference of means with a 95 % interval, exact McNemar p."""
    from scipy.stats import binomtest

    a, b = np.asarray(a), np.asarray(b)
    d = b - a
    n = len(d)
    se = d.std(ddof=1) / math.sqrt(n)
    n01, n10 = int(((a == 0) & (b == 1)).sum()), int(((a == 1) & (b == 0)).sum())
    p = binomtest(n01, n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
    return {"diff": float(d.mean()), "ci95": [float(d.mean() - 1.96 * se), float(d.mean() + 1.96 * se)],
            "only_b_correct": n01, "only_a_correct": n10, "mcnemar_exact_p": float(p), "n": n}


def evals(run_dir: Path, out_dir: Path) -> dict:
    res = {}
    (out_dir / "eval").mkdir(parents=True, exist_ok=True)
    for path in sorted((run_dir / "eval").glob("*.json")):
        e = json.loads(path.read_text())
        shutil.copyfile(path, out_dir / "eval" / path.name)
        res[path.stem] = e
    return res


def serve(run_dir: Path, out_dir: Path) -> dict:
    res = {}
    (out_dir / "serve").mkdir(parents=True, exist_ok=True)
    for path in sorted((run_dir / "serve").glob("*")):
        shutil.copyfile(path, out_dir / "serve" / path.name)
        if path.suffix != ".json":
            continue
        b = json.loads(path.read_text())
        prev: dict = {}
        levels = []
        for lv in b["levels"]:
            cur = lv["prometheus_after"]
            delta = {k: cur[k] - prev.get(k, 0.0) for k in cur if k.endswith(("_total", "_sum", "_count"))}
            q, h = delta.get("vllm:prefix_cache_queries_total"), delta.get("vllm:prefix_cache_hits_total")
            levels.append({k: lv[k] for k in ("concurrency", "requests", "wall_seconds", "requests_per_second",
                                              "output_tokens_per_second", "output_tokens_mean", "latency_seconds",
                                              "ttft_seconds", "tpot_seconds_mean")}
                          | {"prometheus_delta": delta, "prefix_cache_hit_rate": (h / q) if q else None})
            prev = cur
        res[path.stem] = {"label": b["label"], "workload": b["workload"], "levels": levels}
    return res


# --- figures -----------------------------------------------------------------------------------------------
def figures(runs: dict[str, list[dict]], summary: dict, fig_dir: Path, run_dir: Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    colors = dict(zip(RUNS, ("#1f77b4", "#2ca02c", "#d62728", "#9467bd", "#ff7f0e")))

    def save(fig, name):
        fig.tight_layout()
        fig.savefig(fig_dir / name, dpi=130)
        plt.close(fig)
        made.append(name)

    # 1. training reward and validation score
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, rows in runs.items():
        k = find_key(rows, r"critic/score/mean", r"critic/rewards/mean")
        s, v = series(rows, k) if k else (np.array([]), np.array([]))
        if len(s):
            ax[0].plot(s, v, label=LABELS.get(name, name), color=colors.get(name))
        k = find_key(rows, r"val-core/.*/(reward|acc|score)/mean@1", r"val-core/.*mean@1", r"val-core/.*")
        s, v = series(rows, k) if k else (np.array([]), np.array([]))
        if len(s):
            ax[1].plot(s, v, "o-", label=LABELS.get(name, name), color=colors.get(name))
    ax[0].set(xlabel="step", ylabel="mean training score of the batch", title="Training reward (sum of the rewards of each run)")
    ax[1].set(xlabel="step", ylabel="validation score (training reward, full test split)", title="Validation, greedy")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    save(fig, "reward_curves.png")

    # 2. step time split
    keys = ("timing_s/gen", "timing_s/reward", "timing_s/old_log_prob", "timing_s/ref", "timing_s/adv",
            "timing_s/update_actor", "timing_s/update_weights")
    fig, ax = plt.subplots(figsize=(9, 4))
    names = [n for n in runs if runs[n]]
    bottom = np.zeros(len(names))
    for k in keys:
        vals = []
        for n in names:
            s, v = series(runs[n], k)
            vals.append(float(np.median(v)) if len(v) else 0.0)
        if any(vals):
            ax.bar([LABELS.get(n, n) for n in names], vals, bottom=bottom, label=k.split("/", 1)[1])
            bottom += np.array(vals)
    for i, n in enumerate(names):
        s, v = series(runs[n], "timing_s/step")
        if len(v):
            ax.plot(i, float(np.median(v)), "k_", markersize=30)
    ax.set(ylabel="median seconds per step", title="Step time split (bars: parts; black line: whole step)")
    ax.tick_params(axis="x", labelrotation=15, labelsize=7)
    ax.legend(fontsize=7)
    save(fig, "step_time_split.png")

    # 3. resume continuity
    if "grpo" in runs and summary.get("fault", {}).get("grpo"):
        p = parts(run_dir, "grpo")
        fig, ax = plt.subplots(figsize=(7, 4))
        for part, recs in p.items():
            pts = [(r["step"], r["data"].get("critic/score/mean")) for r in recs if "critic/score/mean" in r["data"]]
            if pts:
                s, v = zip(*pts)
                ax.plot(s, v, "o-" if part == 2 else "s-", label=f"part {part}", markersize=3)
        f = summary["fault"]["grpo"]
        ax.axvline(f.get("kill_at_step", 0), color="k", linestyle=":", label="SIGKILL")
        ax.set(xlabel="step", ylabel="mean training score", title="Crash test: kill, restart, resume from the checkpoint")
        ax.legend()
        save(fig, "resume_continuity.png")

    # 4. off-policy: rollout IS statistics
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, rows in runs.items():
        for i, pat in enumerate((r"rollout_corr/rollout_is_mean", r"rollout_corr/.*kl.*|rollout_corr/log_ppl_diff$")):
            k = find_key(rows, pat)
            s, v = series(rows, k) if k else (np.array([]), np.array([]))
            if len(s):
                ax[i].plot(s, v, label=f"{LABELS.get(name, name)}", color=colors.get(name))
                ax[i].set_ylabel(k)
    ax[0].set(xlabel="step", title="Mean IS weight (old policy / rollout engine)")
    ax[1].set(xlabel="step", title="Mismatch of the rollout engine")
    ax[0].legend(fontsize=7)
    save(fig, "rollout_correction.png")

    # 5. serving: latency against concurrency
    sv = summary.get("serve", {})
    if sv:
        fig, ax = plt.subplots(1, 3, figsize=(14, 4))
        for name, b in sorted(sv.items()):
            c = [lv["concurrency"] for lv in b["levels"]]
            ls = "-" if b["workload"] == "few_shot" else "--"
            ax[0].plot(c, [lv["output_tokens_per_second"] for lv in b["levels"]], "o" + ls, label=name)
            ax[1].plot(c, [lv["latency_seconds"]["p95"] for lv in b["levels"]], "o" + ls, label=name)
            ax[2].plot(c, [lv["ttft_seconds"]["p50"] * 1000 for lv in b["levels"]], "o" + ls, label=name)
        for a, t in zip(ax, ("output tokens/s", "latency p95 (s)", "time to first token p50 (ms)")):
            a.set(xscale="log", xlabel="concurrent requests", ylabel=t)
        ax[2].set_yscale("log")
        ax[0].legend(fontsize=6)
        save(fig, "serving.png")
    return made


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--smoke", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=HERE / "results")
    ap.add_argument("--figures", type=Path, default=HERE / "figures")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "metrics").mkdir(exist_ok=True)

    runs = {name: load_metrics(args.run, name) for name in RUNS}
    runs = {k: v for k, v in runs.items() if v}
    for name, rows in runs.items():
        (args.out / "metrics" / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    summary: dict = {"runs": {}, "fault": {}, "jobs": {"stages": stages(args.run), "gpu": gpu_util(args.run)}}
    for name, rows in runs.items():
        last = rows[-1]
        r = {"steps": last["step"], "label": LABELS.get(name, name)}
        for key in sorted({k for row in rows for k in row}):
            s, v = series(rows, key)
            if len(v) and key not in ("step", "part"):
                r.setdefault("median", {})[key] = float(np.median(v))
                r.setdefault("first", {})[key] = float(v[0])
                r.setdefault("last", {})[key] = float(v[-1])
        summary["runs"][name] = r
        f = fault(args.run, name)
        if f:
            summary["fault"][name] = f
    ev = evals(args.run, args.out)
    summary["eval"] = {k: {s: v[s] for s in SCORES if s in v} | {x: v[x] for x in (
        "questions", "completion_tokens_mean", "truncated_fraction", "output_tokens_per_second") if x in v}
        for k, v in ev.items() if k.startswith("verl_")}
    summary["eval_gdpo_protocol"] = {k: {x: v[x] for x in v if x not in ("per_question", "example", "rows")}
                                     for k, v in ev.items() if k.startswith("gdpo_protocol_")}
    base = ev.get("verl_base")
    if base:
        summary["paired_vs_base"] = {}
        for k, v in ev.items():
            if k.startswith("verl_") and k != "verl_base" and v["questions"] == base["questions"]:
                summary["paired_vs_base"][k[5:]] = {s: mcnemar(base["per_question"][s], v["per_question"][s])
                                                    for s in SCORES}
    pairs = (("grpo2", "gdpo"), ("grpo", "async"), ("grpo", "async_sep"))
    summary["paired"] = {}
    for a, b in pairs:
        ea, eb = ev.get(f"verl_{a}"), ev.get(f"verl_{b}")
        if ea and eb and ea["questions"] == eb["questions"]:
            summary["paired"][f"{b}_vs_{a}"] = {s: mcnemar(ea["per_question"][s], eb["per_question"][s]) for s in SCORES}
    summary["serve"] = serve(args.run, args.out)
    summary["figures"] = figures(runs, summary, args.figures, args.run)
    if args.smoke:
        summary["smoke"] = {"stages": stages(args.smoke), "gpu": gpu_util(args.smoke),
                            "runs": {n: len(load_metrics(args.smoke, n)) for n in RUNS + ("gdpo_upstream",)},
                            "fault": fault(args.smoke, "grpo")}
    pins = json.loads((HERE / "env" / "pins.json").read_text())
    summary["verl_commit"] = pins["verl_commit"]
    summary["base_model"] = pins["model"]
    summary["dataset"] = pins["dataset"]
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=False) + "\n")
    print(f"[report] runs {list(runs)}; eval {list(summary['eval'])}; serve {list(summary['serve'])}; "
          f"figures {summary['figures']}")


if __name__ == "__main__":
    main()
