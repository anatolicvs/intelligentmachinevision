"""Tables, figures and result files of the RLlib lesson from the run folders (ours).

  python -m reinforcement_learning.rllib.report --compare RUN --scaling RUN --so101 RUN[,RUN2] --multinode RUN
Each RUN is a folder that a job of slurms/rllib_*.sh wrote. Output: results/*.json and figures/*.png in this lesson.
Host names, IP addresses and absolute paths do not enter the result files (`scrub`).
"""

from __future__ import annotations

import argparse
import csv
import collections
import json
import math
import pathlib
import re
import statistics

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571}   # Student t, two-sided 95 %, by degrees of freedom

_SCRUB = [(re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b"), "IP"), (re.compile(r"max-[a-z0-9-]+(?:\.[a-z0-9.-]+)?"), "HOST"),
          (re.compile(r"/data/[^\s\"',}]*"), "PATH"), (re.compile(r"/tmp/ray_[0-9]+"), "RAY_TMP"),
          (re.compile(r"GPU-[0-9a-f]{8}-[0-9a-f-]{27}"), "GPU-UUID")]
KEEP_METRICS = ("rllib", "ray_node_cpu", "ray_node_gpus_utilization", "ray_node_gram", "ray_node_mem_used")
KEEP_BUCKETS = ("ray_rllib_algorithm_training_step_time", "ray_rllib_learner_update_inner_update_time")


def keep_lines(text: str) -> str:
    """The lines of a Prometheus scrape that belong to the metrics of the lesson dashboard and tables."""
    out = []
    for line in text.splitlines():
        name = line.split()[2] if line.startswith("# ") and len(line.split()) > 2 else re.split(r"[{\s]", line, 1)[0]
        if not any(k in name for k in KEEP_METRICS):
            continue
        if name.endswith("_bucket") and not name.startswith(KEEP_BUCKETS):
            continue
        out.append(re.sub(r',?(?:otel_scope_\w+|SessionName|Version|GpuUuid)="[^"]*"', "", line).replace("{,", "{"))
    return "\n".join(out) + "\n"


def scrub(text: str) -> str:
    for pattern, repl in _SCRUB:
        text = pattern.sub(repl, text)
    return text


def rows(path: pathlib.Path) -> list[dict]:
    """The rows of a JSON-lines log. After a resume from a checkpoint (a Slurm requeue), the iterations restart at the
    checkpoint: the rows after the checkpoint of the lost segment then go, so each iteration stays once."""
    out = []
    for line in path.read_text().splitlines() if path.is_file() else []:
        if not line.strip():
            continue
        r = json.loads(line)
        while ("iter" in r and out and out[-1].get("phase") == r.get("phase")
               and out[-1].get("iter", -1) >= r["iter"]):
            out.pop()
        out.append(r)
    return out


def ci95(values) -> dict:
    v = [float(x) for x in values if x is not None and not math.isnan(float(x))]
    if not v:
        return {"n": 0}
    m = statistics.fmean(v)
    if len(v) == 1:
        return {"n": 1, "mean": m}
    half = T95.get(len(v) - 1, 1.96) * statistics.stdev(v) / math.sqrt(len(v))
    return {"n": len(v), "mean": m, "ci95": [m - half, m + half], "values": v}


def utilization(run: pathlib.Path) -> dict:
    """Mean GPU use for each GPU (nvidia-smi every 30 s) and mean CPU use (sysmon.py) over the job."""
    gpu = collections.defaultdict(list)
    f = run / "nvidia_smi.csv"
    if f.is_file():
        for r in csv.reader(f.open()):
            if len(r) >= 4 and not r[0].startswith("timestamp"):
                gpu[r[1].strip()].append(float(r[2].split()[0]))
    rows = list(csv.DictReader((run / "cpu_use.csv").open())) if (run / "cpu_use.csv").is_file() else []
    cpu = [float(r["busy_percent"]) for r in rows]
    # A run folder can hold the samples of several jobs on different nodes (training, then a CPU evaluation job).
    # The CPU count of /proc/stat (busy cores / busy fraction) tells the nodes apart.
    by_node = collections.defaultdict(list)
    for r in rows:
        busy, pct = float(r["busy_cores"]), float(r["busy_percent"])
        if pct > 1:
            by_node[int(round(busy / pct * 100 / 8) * 8)].append(busy)
    return {"gpu_util_mean_percent": {k: round(statistics.fmean(v), 1) for k, v in sorted(gpu.items())},
            "gpu_samples": max((len(v) for v in gpu.values()), default=0),
            "cpu_busy_mean_percent": round(statistics.fmean(cpu), 1) if cpu else None, "cpu_samples": len(cpu),
            "cpu_busy_cores_by_node": {str(k): {"samples": len(v), "busy_cores_mean": round(statistics.fmean(v), 1)}
                                       for k, v in sorted(by_node.items())}}


def steady(rs: list[dict], key: str, skip: int = 2) -> float | None:
    v = [r[key] for r in rs[skip:] if isinstance(r.get(key), (int, float)) and np.isfinite(r[key])]
    return float(np.median(v)) if v else None


# --- (a) PPO, APPO, SAC on one MuJoCo task ------------------------------------------------------------------------


COMPARE_RUNS = ("PPO", "APPO", "APPO_reuse", "APPO_example", "SAC")   # folder prefixes; the APPO_* use other buffers
RETURN_THRESHOLDS = (1000, 1500)         # HalfCheetah-v5 training returns for the time-to-return table


def report_compare(run: pathlib.Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {"run": run.name, "utilization": utilization(run), "algos": {}}
    fig, (ax, axw) = plt.subplots(1, 2, figsize=(11, 4))
    colors = {"PPO": "#1f77b4", "APPO": "#d62728", "APPO_reuse": "#9467bd", "APPO_example": "#7f7f7f", "SAC": "#2ca02c"}
    for algo in COMPARE_RUNS:
        seeds = sorted(run.glob(f"{algo}_s*/metrics.jsonl"), key=lambda m: int(m.parent.name.split("_s")[-1]))
        if not seeds:
            continue
        per_seed, curves = [], []
        for m in seeds:
            rs = rows(m)
            summary = json.loads((m.parent / "summary.json").read_text()) if (m.parent / "summary.json").is_file() else {}
            cfg = json.loads((m.parent / "config.json").read_text()) if (m.parent / "config.json").is_file() else {}
            last = rs[-1] if rs else {}
            gym = m.parent / "eval_mean_action.json"
            gym = json.loads(gym.read_text()) if gym.is_file() else {}
            first = {thr: next((r["wall_s"] for r in rs if (r.get("return_mean") or -1e9) >= thr), None)
                     for thr in RETURN_THRESHOLDS}
            per_seed.append({"return_mean_action": gym.get("return_mean"), "minutes_to_return": {
                                 str(k): (round(v / 60, 2) if v is not None else None) for k, v in first.items()},
                             "seed": int(m.parent.name.split("_s")[-1]), "env_steps": last.get("env_steps_sampled"),
                             "wall_s": summary.get("wall_s", last.get("wall_s")), "stopped_early": not summary,
                             "return_train_last": last.get("return_mean"),
                             "return_eval": (summary.get("eval") or {}).get("return_mean"),
                             "sampled_per_s": steady(rs, "sampled_per_s"), "trained_per_s": steady(rs, "trained_per_s"),
                             "env_runners": (cfg.get("args") or {}).get("env_runners"),
                             "gpus_per_learner": (cfg.get("args") or {}).get("gpus_per_learner")})
            x = np.array([r.get("env_steps_sampled", np.nan) for r in rs], float)
            y = np.array([r.get("return_mean", np.nan) for r in rs], float)
            curves.append((x, y))
            w = np.array([r.get("wall_s", np.nan) for r in rs], float)
            ok = ~np.isnan(y)
            axw.plot(w[ok] / 60, y[ok], color=colors[algo], alpha=0.5, lw=0.8,
                     label=f"{algo}" if m == seeds[0] else None)
        grid_max = min(np.nanmax(c[0]) for c in curves)
        grid = np.linspace(0, grid_max, 100)
        ys = np.array([np.interp(grid, c[0][~np.isnan(c[1])], c[1][~np.isnan(c[1])]) for c in curves])
        mean = ys.mean(0)
        ax.plot(grid / 1e6, mean, color=colors[algo], label=f"{algo} ({len(curves)} seeds)")
        if len(curves) > 1:
            half = T95.get(len(curves) - 1, 1.96) * ys.std(0, ddof=1) / math.sqrt(len(curves))
            ax.fill_between(grid / 1e6, mean - half, mean + half, color=colors[algo], alpha=0.2)
        out["algos"][algo] = {"seeds": per_seed, "return_eval": ci95([s["return_eval"] for s in per_seed]),
                              "return_mean_action": ci95([s["return_mean_action"] for s in per_seed]),
                              "minutes_to_return": {str(t): ci95([s["minutes_to_return"][str(t)] for s in per_seed])
                                                    for t in RETURN_THRESHOLDS},
                              "return_train_last": ci95([s["return_train_last"] for s in per_seed]),
                              "wall_s": ci95([s["wall_s"] for s in per_seed]),
                              "env_steps": ci95([s["env_steps"] for s in per_seed]),
                              "return_at_common_steps": {"steps": float(grid_max), **ci95(ys[:, -1])}}
    ax.set_xlabel("env steps (millions)")
    ax.set_ylabel("training return (mean of last 20 episodes)")
    ax.set_title("Mean over seeds, band = 95 % t-interval")
    ax.legend()
    axw.set_xlabel("wall time (minutes)")
    axw.set_title("Each seed against wall time")
    axw.set_xscale("log")
    axw.legend()
    fig.suptitle("HalfCheetah-v5")
    fig.tight_layout()
    fig.savefig(FIGURES / "compare_returns.png", dpi=120)
    plt.close(fig)
    return out


# --- (b) APPO scaling ---------------------------------------------------------------------------------------------


def report_scaling(run: pathlib.Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    points = []
    for d in sorted((run / "scaling").glob("n*_l*")):
        if not d.is_dir():
            continue
        rs = rows(d / "metrics.jsonl")
        cfg = json.loads((d / "config.json").read_text())["args"] if (d / "config.json").is_file() else {}
        keys = ("sampled_per_s", "trained_per_s", "policy_lag_mean", "policy_lag_p95", "policy_lag_rllib",
                "vtrace_rho_clip_frac", "vtrace_c_clip_frac", "vtrace_pg_rho_clip_frac", "vtrace_rho_mean", "mean_IS",
                "learner_update_s")
        p = {"name": d.name, "env_runners": cfg.get("env_runners"), "learners": cfg.get("learners"),
             "aggregators_per_learner": cfg.get("aggregators"), "iterations": len(rs),
             "env_steps": rs[-1].get("env_steps_sampled") if rs else None,
             "return_last": rs[-1].get("return_mean") if rs else None}
        p.update({k: steady(rs, k) for k in keys})
        points.append(p)
    points.sort(key=lambda p: (p["learners"] or 0, p["aggregators_per_learner"] or 0, p["env_runners"] or 0))
    one = [p for p in points if p["learners"] == 1 and not p["aggregators_per_learner"]]
    if one:
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        n = [p["env_runners"] for p in one]
        ax[0].plot(n, [p["sampled_per_s"] / 1e3 for p in one], "o-", label="sampled")
        ax[0].plot(n, [p["trained_per_s"] / 1e3 for p in one], "s-", label="trained (with buffer reuse)")
        ax[0].plot(n, [one[0]["sampled_per_s"] / one[0]["env_runners"] * k / 1e3 for k in n], "k:", label="linear")
        ax[0].set_xlabel("env runners")
        ax[0].set_ylabel("env steps / s (thousands)")
        ax[0].legend()
        ax[1].plot(n, [p["policy_lag_mean"] for p in one], "o-", label="lag mean")
        ax[1].plot(n, [p["policy_lag_p95"] for p in one], "s-", label="lag p95")
        ax[1].set_xlabel("env runners")
        ax[1].set_ylabel("policy lag (gradient updates)")
        ax2 = ax[1].twinx()
        ax2.plot(n, [p["vtrace_rho_clip_frac"] for p in one], "^--", color="gray", label="rho > 1 fraction")
        ax2.set_ylabel("fraction of steps with rho > 1")
        ax[1].legend(loc="upper left")
        fig.suptitle("APPO on HalfCheetah-v5, 1 learner on 1 GPU")
        fig.tight_layout()
        fig.savefig(FIGURES / "appo_scaling.png", dpi=120)
        plt.close(fig)
    return {"run": run.name, "utilization": utilization(run), "points": points}


# --- (d) fault tolerance and (e) metrics --------------------------------------------------------------------------


def report_fault(run: pathlib.Path) -> dict:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    f = run / "fault"
    rs, events = rows(f / "metrics.jsonl"), rows(f / "events.jsonl")
    kills = [e for e in events if "round" in e]
    base = [r["sampled_per_s"] for r in rs if r.get("phase") == "baseline" and r.get("sampled_per_s")][2:]
    base_med = float(np.median(base)) if base else None
    rounds = []
    for e in kills:
        t0 = e["wall_s"]
        after = [r for r in rs if r["wall_s"] > t0 and r.get("phase") == f"after_kill_{e['round']}"]
        n0 = e["env_runners_before"]
        dip = min((r.get("sampled_per_s", np.inf) for r in after), default=None)
        healthy_min = min((r.get("healthy_env_runners", n0) for r in after), default=None)
        back = next((r for r in after if r.get("healthy_env_runners") == n0 and
                     any(q.get("healthy_env_runners", n0) < n0 for q in after if q["wall_s"] <= r["wall_s"])), None)
        recovered = [r.get("sampled_per_s") for r in after if back and r["wall_s"] > back["wall_s"]]
        rounds.append({"round": e["round"], "killed": len(e["killed_pids"]), "env_runners": n0,
                       "healthy_min": healthy_min, "restart_s": round(back["wall_s"] - t0, 1) if back else None,
                       "sampled_per_s_min": dip, "sampled_per_s_after_restart": float(np.median(recovered))
                       if recovered else None, "restarts_counter_end": after[-1].get("env_runner_restarts") if after else None})
    kill_summary = json.loads((f / "kill_summary.json").read_text()) if (f / "kill_summary.json").is_file() else {}
    restore = json.loads((f / "restore_summary.json").read_text()) if (f / "restore_summary.json").is_file() else {}
    if rs:
        fig, ax = plt.subplots(figsize=(8, 3.6))
        ax.plot([r["wall_s"] for r in rs], [r.get("sampled_per_s", np.nan) / 1e3 for r in rs], "o-", ms=3,
                label="sampled env steps / s")
        ax2 = ax.twinx()
        ax2.step([r["wall_s"] for r in rs], [r.get("healthy_env_runners", np.nan) for r in rs], "g-", where="post",
                 label="healthy env runners")
        for e in kills:
            ax.axvline(e["wall_s"], color="r", ls="--")
        ax.set_xlabel("time since start (s); red: SIGKILL of env runners")
        ax.set_ylabel("thousand steps / s")
        ax2.set_ylabel("healthy env runners")
        fig.tight_layout()
        fig.savefig(FIGURES / "fault_recovery.png", dpi=120)
        plt.close(fig)
    out = {"baseline_sampled_per_s": base_med, "rounds": rounds,
           "checkpoint": {k: kill_summary.get(k) for k in ("save_s", "counters", "checkpoint_meta", "scrapes")},
           "restore": {k: restore.get(k) for k in ("restore_s", "weights_equal")},
           "restore_first_row": {k: (restore.get("first_row") or {}).get(k) for k in
                                 ("iter", "env_steps_sampled", "env_steps_trained", "return_mean")}}
    # (e) one scrape of the run, without host names and addresses, and the Prometheus series. The scrape with the
    # most lesson gauges: the driver exports them only while it runs, so a scrape between two phases lacks them.
    scrapes = sorted((f / "scrapes").glob("scrape_*.prom"))
    if scrapes:
        best = max(scrapes, key=lambda p: (p.read_text().count("rllib_lesson_"), p.name))
        text = scrub(keep_lines(best.read_text()))
        (RESULTS / "metrics_scrape.prom").write_text(text)
        from .metrics_query import parse_text
        names = sorted(parse_text(text))
        out["scrape"] = {"files": len(scrapes), "metric_names": len(names),
                         "rllib_names": [n for n in names if "rllib" in n]}
    series = f / "prometheus_series.json"
    if series.is_file():
        doc = json.loads(series.read_text())
        out["prometheus"] = {"metric_names_all": doc.get("metric_names_all"), "selected": len(doc.get("series", {})),
                             "points": sum(len(s["values"]) for v in doc["series"].values() for s in v)}
    return out


# --- (c) SO-101 ---------------------------------------------------------------------------------------------------


def report_so101(run: pathlib.Path, extra: tuple = ()) -> dict:
    """`run` holds the export; each folder of `extra` holds one more training seed with its own evaluation."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {"run": run.name, "utilization": utilization(run), "training": {}, "seeds": [],
           "utilization_by_job_run": {f.name: utilization(f) for f in (run, *extra)}}
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    colors = {"APPO": "#d62728", "PPO": "#1f77b4"}
    for k, folder in enumerate((run, *extra)):
        for algo in ("APPO", "PPO"):
            for m in sorted(folder.glob(f"{algo}_s*/metrics.jsonl")):
                rs = rows(m)
                if not rs:
                    continue
                d = m.parent
                summary = json.loads((d / "summary.json").read_text()) if (d / "summary.json").is_file() else {}
                cfg = json.loads((d / "config.json").read_text())["args"]
                succ = [r.get("so101_success") for r in rs if r.get("so101_success") is not None]
                peak = max(range(len(rs)), key=lambda i: rs[i].get("so101_success") or -1)
                row = {"job_run": folder.name, "algo": algo, "seed": cfg["seed"], "env_runners": cfg["env_runners"],
                       "learners": cfg["learners"], "wall_s": summary.get("wall_s", rs[-1].get("wall_s")),
                       "env_steps": rs[-1].get("env_steps_sampled"),
                       "sampled_per_s": steady(rs, "sampled_per_s"), "trained_per_s": steady(rs, "trained_per_s"),
                       "train_success_last": rs[-1].get("so101_success"), "train_success_max": max(succ, default=None),
                       "train_success_max_at_env_steps": rs[peak].get("env_steps_sampled"),
                       "train_success_max_at_min": round(rs[peak].get("wall_s", 0) / 60, 1),
                       "return_last": rs[-1].get("return_mean"), "policy_lag_mean": steady(rs, "policy_lag_mean"),
                       "entropy_at_max": rs[peak].get("entropy"), "entropy_last": rs[-1].get("entropy"),
                       "kl_coeff_last": rs[-1].get("kl_coeff")}
                f = folder / "eval" / algo / "so101_eval_checkpoint.json"
                if f.is_file():
                    row["eval_summary"] = json.loads(f.read_text())["summary"]
                # The kept checkpoint with the highest training success (pick_checkpoint.py), evaluated the same way.
                f, pk = folder / "eval" / f"{algo}_picked" / "so101_eval_checkpoint.json", \
                    folder / "eval" / f"{algo}_picked" / "pick.json"
                if f.is_file() and pk.is_file():
                    chosen = json.loads(pk.read_text())["chosen"]
                    row["picked"] = {f"iteration {chosen['iter']} (training success "
                                     f"{100 * chosen['so101_success']:.0f} %)": json.loads(f.read_text())["summary"]}
                out["seeds"].append(row)
                if k == 0:
                    out["training"][algo] = {key: row[key] for key in ("env_runners", "learners", "wall_s", "env_steps",
                                             "sampled_per_s", "trained_per_s", "train_success_last", "return_last",
                                             "policy_lag_mean")}
                x = [r.get("env_steps_sampled", np.nan) / 1e6 for r in rs]
                style = "-" if k == 0 else "--"
                ax[0].plot(x, [r.get("return_mean", np.nan) for r in rs], style, color=colors[algo],
                           label=f"{algo} seed {cfg['seed']}")
                ax[1].plot(x, [r.get("so101_success", np.nan) for r in rs], style, color=colors[algo],
                           label=f"{algo} seed {cfg['seed']}")
    out["exports"] = []   # the ONNX export of each job folder (the best evaluated checkpoint of that seed)
    for folder in (run, *extra):
        e = folder / "export"
        if (e / "so101_eval_onnx.json").is_file() and (e / "export.json").is_file():
            ex = json.loads(scrub((e / "export.json").read_text()))
            out["exports"].append({
                "job_run": folder.name, "algo": (e / "ALGO").read_text().strip() if (e / "ALGO").is_file() else None,
                "evaluated_as": (e / "EVAL_DIR").read_text().strip() if (e / "EVAL_DIR").is_file() else None,
                "checkpoint": ex.get("checkpoint"), "max_abs_error": {k: v["max_abs_error"] for k, v in ex["errors"].items()},
                "onnx_summary": json.loads((e / "so101_eval_onnx.json").read_text())["summary"],
                # new episodes after the choice of the policy: evaluation seed 20000, 50 for each goal
                "onnx_fresh_summary": json.loads((e / "so101_eval_onnx_fresh.json").read_text())["summary"]
                if (e / "so101_eval_onnx_fresh.json").is_file() else None})
        fresh_expert = folder / "eval" / "expert" / "so101_eval_expert_fresh.json"
        if fresh_expert.is_file():
            out["expert_fresh_summary"] = json.loads(fresh_expert.read_text())["summary"]
    ax[0].set_xlabel("env steps (millions)")
    ax[0].set_ylabel("training return")
    ax[1].set_xlabel("env steps (millions)")
    ax[1].set_ylabel("training success (last 200 episodes)")
    ax[1].legend(fontsize=8)
    fig.suptitle("SO-101 word-goal pick and place, RLlib APPO and PPO")
    fig.tight_layout()
    fig.savefig(FIGURES / "so101_training.png", dpi=120)
    plt.close(fig)
    evals = {}
    for name, f in (("APPO", run / "eval/APPO/so101_eval_checkpoint.json"),
                    ("PPO", run / "eval/PPO/so101_eval_checkpoint.json"),
                    ("expert_rsl_rl", run / "eval/expert/so101_eval_expert.json"),
                    ("onnx", run / "export/so101_eval_onnx.json")):
        if f.is_file():
            d = json.loads(f.read_text())
            evals[name] = {"summary": d["summary"], "seconds": d["seconds"], "workers": d["workers"],
                           "protocol": d["protocol"]}
            if name == "onnx":
                evals[name]["episodes"] = [{k: e[k] for k in ("goal", "seed", "success")} for e in d["episodes"]]
    out["evaluation"] = evals
    if (run / "export" / "export.json").is_file():
        out["export"] = json.loads(scrub((run / "export" / "export.json").read_text()))
        out["export"]["algo"] = (run / "export" / "ALGO").read_text().strip() if (run / "export" / "ALGO").is_file() else None
        f = run / "export" / "EVAL_DIR"
        out["export"]["evaluated_as"] = f.read_text().strip() if f.is_file() else out["export"]["algo"]
    return out


def report_multinode(run: pathlib.Path) -> dict:
    cfg = json.loads((run / "appo" / "config.json").read_text())
    rs = rows(run / "appo" / "metrics.jsonl")
    return {"run": run.name, "nodes": cfg.get("nodes"), "cpus": cfg["cluster_resources"].get("CPU"),
            "env_runners": cfg["args"]["env_runners"], "env_runners_per_node": list(cfg.get("env_runners_per_node", {}).values()),
            "sampled_per_s": steady(rs, "sampled_per_s"), "trained_per_s": steady(rs, "trained_per_s"),
            "env_steps": rs[-1].get("env_steps_sampled"), "return_last": rs[-1].get("return_mean"),
            "wall_s": rs[-1].get("wall_s"), "policy_lag_mean": steady(rs, "policy_lag_mean"),
            "utilization_head_node": utilization(run)}


# --- APPO buffer settings (section 13) -----------------------------------------------------------------------------


def report_buffer(run: pathlib.Path) -> dict:
    """APPO on InvertedPendulum-v5 with three circular-buffer settings (slurms/rllib_appo_buffer.sh)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    out = {"run": run.name, "settings": {}}
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = {"lesson": "#d62728", "default": "#ff7f0e", "example": "#7f7f7f", "reuse": "#9467bd", "ppo": "#1f77b4"}
    for name in ("lesson", "default", "example", "reuse", "ppo"):
        dirs = sorted(run.glob(f"{name}_s*/metrics.jsonl"))
        if not dirs:
            continue
        seeds, curves = [], []
        for m in dirs:
            rs = rows(m)
            x = np.array([r.get("env_steps_sampled", np.nan) for r in rs], float)
            y = np.array([r.get("return_mean", np.nan) for r in rs], float)
            ok = ~np.isnan(y)
            curves.append((x[ok], y[ok]))
            reach = next((r["env_steps_sampled"] for r in rs if (r.get("return_mean") or 0) >= 500), None)
            seeds.append({"seed": int(m.parent.name.split("_s")[-1]), "env_steps": rs[-1].get("env_steps_sampled"),
                          "return_last": rs[-1].get("return_mean"), "steps_to_500": reach,
                          "kl_coeff_last": rs[-1].get("kl_coeff"), "policy_lag_mean": steady(rs, "policy_lag_mean"),
                          "wall_s": rs[-1].get("wall_s")})
        grid_max = min(c[0].max() for c in curves if len(c[0]))
        grid = np.linspace(0, grid_max, 100)
        ys = np.array([np.interp(grid, c[0], c[1]) for c in curves])
        ax.plot(grid / 1e3, ys.mean(0), color=colors[name], label=f"{name} ({len(curves)} seeds)")
        if len(curves) > 1:
            half = T95.get(len(curves) - 1, 1.96) * ys.std(0, ddof=1) / math.sqrt(len(curves))
            ax.fill_between(grid / 1e3, ys.mean(0) - half, ys.mean(0) + half, color=colors[name], alpha=0.2)
        out["settings"][name] = {"seeds": seeds, "return_at_common_steps": {"steps": float(grid_max), **ci95(ys[:, -1])},
                                 "reached_500": sum(s["steps_to_500"] is not None for s in seeds),
                                 "steps_to_500": ci95([s["steps_to_500"] for s in seeds])}
    ax.set_xlabel("env steps (thousands)")
    ax.set_ylabel("training return (mean of last 20 episodes)")
    ax.set_title("InvertedPendulum-v5: APPO buffer settings and PPO")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "appo_buffer.png", dpi=120)
    plt.close(fig)
    return out


# --- GPU memory against batch size (slurms/rllib_batch_sweep.sh) ----------------------------------------------------


def gpu_samples_5s(run: pathlib.Path) -> list[tuple[float, str, float, float, float]]:
    """(unix time, GPU index, use %, memory used MiB, memory total MiB) from nvidia_smi_5s.csv."""
    import datetime
    out = []
    f = run / "nvidia_smi_5s.csv"
    for r in csv.reader(f.open()) if f.is_file() else []:
        if len(r) < 5 or r[0].startswith("timestamp"):
            continue
        t = datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
        out.append((t, r[1].strip(), float(r[2].split()[0]), float(r[3].split()[0]), float(r[4].split()[0])))
    return out


def window_rates(rs: list[dict], skip: int = 2) -> dict:
    """Steps per second from the cumulative counters between row `skip` and the last row. With a large batch, the
    trained steps of one iteration jump by whole updates, so the median of the per-iteration rates is too coarse."""
    def rate(key: str) -> float | None:
        have = [r for r in rs if isinstance(r.get(key), (int, float))]   # the learner reports after its first update
        if len(have) <= skip + 1:
            return None
        a, b = have[skip], have[-1]
        dt = b["wall_s"] - a["wall_s"]
        return (b[key] - a[key]) / dt if dt > 0 else None
    return {"sampled_per_s": rate("env_steps_sampled"), "trained_per_s": rate("env_steps_trained")}


def report_batch_sweep(run: pathlib.Path) -> dict:
    events = [json.loads(line) for line in (run / "phases.jsonl").read_text().splitlines()]
    windows = {}
    for e in events:
        windows.setdefault(e["phase"], {})[e["event"]] = e["unix"]
    samples = gpu_samples_5s(run)
    out = {"run": run.name, "utilization": utilization(run), "phases": []}
    for name, w in windows.items():
        stopped = "end" not in w           # the job ended inside this phase: the window ends at the last GPU sample
        if stopped:
            w["end"] = max((x[0] for x in samples), default=w["start"])
        inside = [x for x in samples if w["start"] + 60 <= x[0] <= w["end"]]   # skip the first minute (start-up)
        if not inside:
            continue
        per_gpu = collections.defaultdict(list)
        for _, idx, use, mem, total in inside:
            per_gpu[idx].append((use, mem, total))
        gpus = {idx: {"use_mean_percent": round(statistics.fmean(u for u, _, _ in v), 1),
                      "memory_max_mib": max(m for _, m, _ in v), "memory_total_mib": v[0][2],
                      "memory_max_percent": round(100 * max(m for _, m, _ in v) / v[0][2], 1)}
                for idx, v in sorted(per_gpu.items())}
        # The runs of a phase: their config.json was written inside the phase window.
        folders = [d for d in run.iterdir() if d.is_dir() and (d / "config.json").is_file()
                   and w["start"] - 5 <= (d / "config.json").stat().st_mtime <= w["end"]]
        points = []
        for d in sorted(folders):
            rs = rows(d / "metrics.jsonl")
            if not rs:
                continue
            cfg = json.loads((d / "config.json").read_text())
            points.append({"name": d.name, "algo": cfg["args"]["algo"],
                           "train_batch_size_per_learner": json.loads(cfg["args"]["overrides"] or "{}").get(
                               "train_batch_size_per_learner"),
                           "iterations": rs[-1]["iter"], **window_rates(rs),
                           "learner_update_s": steady(rs, "learner_update_s"),
                           "policy_lag_mean": steady(rs, "policy_lag_mean")})
        out["phases"].append({"phase": name, "seconds": round(w["end"] - w["start"]), "stopped": stopped, "gpus": gpus,
                              "points": points})
    return out


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for k in ("compare", "scaling", "so101", "multinode", "buffer", "batch_sweep"):
        p.add_argument(f"--{k.replace('_', '-')}", dest=k, default="")
    args = p.parse_args()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    jobs = {"compare": report_compare, "scaling": report_scaling, "so101": report_so101, "multinode": report_multinode,
            "buffer": report_buffer, "batch_sweep": report_batch_sweep}
    for key, fn in jobs.items():
        run = getattr(args, key)
        if not run:
            continue
        paths = [pathlib.Path(r) for r in run.split(",")]
        doc = fn(paths[0], tuple(paths[1:])) if key == "so101" else fn(paths[0])
        if key == "scaling" and (paths[0] / "fault").is_dir():
            doc["fault"] = report_fault(paths[0])
        name = {"so101": "so101_summary", "buffer": "appo_buffer"}.get(key, key)
        text = scrub(json.dumps(doc, indent=1, default=float))
        (RESULTS / f"{name}.json").write_text(text + "\n")
        print(f"[report] {key}: results/{name}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
