# SPDX-License-Identifier: Apache-2.0
"""Stage 4: results/summary.json, the figures and the README tables, from the files of a run folder.

    python -m vla.flow_rl_steering.report --root OUT --results vla/flow_rl_steering/results --job-logs OUT/jobs/ID \
        --readme vla/flow_rl_steering/README.md

Intervals: Wilson for one policy over its episodes (base, oracles); percentile bootstrap over seeds for RL methods.
"""
from __future__ import annotations

import argparse
import csv
import datetime
import json
import pathlib
import re
import shutil
import statistics

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .env import GOAL_X, HALF_X, HALF_Y, START_X, WALL  # noqa: E402
from .stats import bootstrap_mean  # noqa: E402

METHOD_NAMES = {"base": "base (frozen)", "res_ppo": "residual PPO", "res_sac": "residual SAC",
                "noise_ppo": "noise PPO", "dsrl_sac": "DSRL-SAC (noise)", "dsrl_sac_b3": "DSRL-SAC, b = 3"}
COLORS = {"base": "#555555", "res_ppo": "#1f77b4", "res_sac": "#2ca02c", "noise_ppo": "#ff7f0e",
          "dsrl_sac": "#d62728", "dsrl_sac_b3": "#9467bd"}
ORDER = ["res_ppo", "res_sac", "noise_ppo", "dsrl_sac", "dsrl_sac_b3"]


def load_runs(root: pathlib.Path) -> dict:
    """{variant: {method folder: [run dict, ...]}} for one base."""
    out = {}
    for f in sorted((root / "runs").glob("*/*/seed*.json")):
        d = json.loads(f.read_text())
        out.setdefault(f.parent.parent.name, {}).setdefault(f.parent.name, []).append(d)
    return out


def curve_grid(runs: list, budget: int, step: int) -> tuple[np.ndarray, np.ndarray]:
    """Success of each run on a common grid of environment steps (linear between evaluations)."""
    grid = np.arange(0, budget + 1, step)
    rows = []
    for r in runs:
        x = np.array([c["env_steps"] for c in r["curve"]], float)
        y = np.array([c["success"] for c in r["curve"]], float)
        rows.append(np.interp(grid, x, y))
    return grid, np.array(rows)


def summarize_method(runs: list) -> dict:
    final = [r["final"]["success"] for r in runs]
    return {"seeds": len(runs), "success_per_seed": final, "success_mean": float(np.mean(final)),
            "success_ci95_bootstrap": bootstrap_mean(final),
            "collision_mean": float(np.mean([r["final"]["collision"] for r in runs])),
            "timeout_mean": float(np.mean([r["final"]["timeout"] for r in runs])),
            "final_episodes": runs[0]["final"]["episodes"], "budget": runs[0]["budget"],
            "bound": runs[0]["bound"], "learner": runs[0]["learner"], "kind": runs[0]["kind"],
            "train_seconds_median": float(np.median([r["train_seconds"] for r in runs])),
            "env_steps_per_second_median": float(np.median([r.get("env_steps_per_second", np.nan) for r in runs])),
            "gradient_updates": runs[0].get("gradient_updates")}


def rl_window(root: pathlib.Path) -> tuple[float, float, int]:
    """Start and end (epoch seconds) of the RL stage, and the environment steps of its runs.
    End of a run: the time of its JSON file; start: end minus the run time in sweep.jsonl."""
    t0, t1, steps = None, None, 0
    for style in ("narrow", "wide"):
        log = root / style / "runs" / "sweep.jsonl"
        if not log.exists():
            continue
        for line in log.read_text().splitlines():
            rec = json.loads(line)
            f = root / style / rec["run"]
            if rec["exit"] != 0 or not f.exists():
                continue
            end = f.stat().st_mtime
            t0 = min(t0 or end, end - rec["seconds"])
            t1 = max(t1 or end, end)
            steps += json.loads(f.read_text()).get("env_steps", 0)
    return t0, t1, steps


def resources(job: pathlib.Path, window: tuple | None = None) -> dict:
    """GPU, CPU and load statistics of the job logs; inside `window` (epoch seconds) when given."""
    inside = (lambda t: window[0] <= t <= window[1]) if window else (lambda t: True)
    out = {}
    f = job / "nvidia_smi.csv"
    if f.exists():
        rows = [r for r in csv.reader(f.open()) if r and r[0] != "timestamp"]
        per = {}
        for r in rows:
            t = datetime.datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if inside(t):
                per.setdefault(int(r[1]), []).append((float(r[2].strip(" %")), float(r[3].strip(" MiB"))))
        out["gpu"] = {str(g): {"util_mean_pct": round(statistics.mean(u for u, _ in v), 1),
                               "memory_mean_gib": round(statistics.mean(m for _, m in v) / 1024, 1),
                               "memory_max_gib": round(max(m for _, m in v) / 1024, 1), "samples": len(v)}
                      for g, v in per.items() if v}
        out["gpu_memory_total_gib"] = round(float(rows[0][4].strip(" MiB")) / 1024, 1) if rows else None
    f = job / "cpu_mpstat.log"
    if f.exists() and window:
        day = datetime.datetime.fromtimestamp(window[0]).date()
        idle = []
        for line in f.read_text().splitlines():
            p = line.split()
            if len(p) > 3 and p[1] == "all" and re.match(r"\d\d:\d\d:\d\d$", p[0]):
                t = datetime.datetime.combine(day, datetime.datetime.strptime(p[0], "%H:%M:%S").time()).timestamp()
                if inside(t):
                    idle.append(float(p[-1]))
        if idle:
            out["cpu_busy_mean_pct"] = round(100 - statistics.mean(idle), 1)
            out["cpu_busy_max_pct"] = round(100 - min(idle), 1)
    f = job / "loadavg.log"
    if f.exists():
        load = [float(line.split()[1]) for line in f.read_text().splitlines()
                if line.strip() and inside(float(line.split()[0]))]
        if load:
            out["loadavg_1min_mean"] = round(statistics.mean(load), 1)
            out["loadavg_1min_max"] = max(load)
    return out


def table(rows: list, header: list) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(lines)


def pct(x) -> str:
    return f"{100 * x:.1f} %"


def ci(lo_hi) -> str:
    return f"{100 * lo_hi[0]:.1f} to {100 * lo_hi[1]:.1f}"


def fill_readme(readme: pathlib.Path, tables: dict) -> None:
    text = readme.read_text()
    for name, body in tables.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table:{name} -->)", re.S)
        if pat.search(text):
            text = pat.sub(lambda m: m.group(1) + body + "\n" + m.group(2), text)
    readme.write_text(text)


def draw_scene(ax, half_y):
    ax.add_patch(plt.Rectangle((-HALF_X, -half_y), 2 * HALF_X, 2 * half_y, color="#c0504d", alpha=0.8))
    ax.add_patch(plt.Rectangle((START_X[0], -0.45), START_X[1] - START_X[0], 0.9, fill=False, ls=":", ec="#555"))
    ax.add_patch(plt.Rectangle((GOAL_X[0], -0.45), GOAL_X[1] - GOAL_X[0], 0.9, fill=False, ls="--", ec="#2ca02c"))
    ax.set_xlim(-WALL, WALL)
    ax.set_ylim(-WALL, WALL)
    ax.set_aspect("equal")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=pathlib.Path, required=True)
    ap.add_argument("--results", type=pathlib.Path, required=True)
    ap.add_argument("--job-logs", type=pathlib.Path, default=None)
    ap.add_argument("--readme", type=pathlib.Path, default=None)
    ap.add_argument("--curve-step", type=int, default=50_000)
    args = ap.parse_args(argv)
    res = args.results
    res.mkdir(parents=True, exist_ok=True)
    summary = {"bases": {}, "rl": {}, "oracle": {}, "probe": {}}
    tables = {}

    for style in ("narrow", "wide"):
        root = args.root / style
        if (root / "pretrain.json").exists():
            p = json.loads((root / "pretrain.json").read_text())
            summary["bases"][style] = {"demos": p["demos"], "flow": {k: v for k, v in p["flow"].items()
                                                                     if k != "loss_log"},
                                       "final_loss": p["flow"]["loss_log"][-1], "base_eval": p["base_eval"],
                                       "seconds": p["seconds"], "device": p["device"]}
        if (root / "oracle.json").exists():
            summary["oracle"][style] = json.loads((root / "oracle.json").read_text())["rows"]
        runs = load_runs(root) if (root / "runs").exists() else {}
        summary["rl"][style] = {v: {m: summarize_method(r) for m, r in ms.items()} for v, ms in runs.items()}
        if (root / "probe.json").exists():
            pr = json.loads((root / "probe.json").read_text())
            summary["probe"][style] = {"bounds": pr["bounds"], "thresholds": pr["thresholds"],
                                       "episodes": pr["episodes"],
                                       "variants": {v: {m: {k: x for k, x in row.items()
                                                            if k not in ("errors_first_bound", "paths")}
                                                        for m, row in rows.items()}
                                                    for v, rows in pr["variants"].items()}}
            summary["probe"][style]["_raw"] = pr

    # ---------------------------------------------------------------- tables
    rows = []
    for style, b in summary["bases"].items():
        d = b["demos"]
        for v in ("nominal", "blocked"):
            e = b["base_eval"][v]
            rows.append([style, v, pct(d["success"]) if v == "nominal" else "", f"{pct(e['success'])}",
                         ci(e["wilson95"]), pct(e["collision"]), pct(e["timeout"]), e["episodes"]])
    tables["base"] = table(rows, ["Data", "Variant", "Demo success", "Base success", "95 % Wilson",
                                  "Contact", "Time-out", "Episodes"])
    for style, rows_o in summary["oracle"].items():
        heights = sorted({r["half_y"] for r in rows_o})
        cases = []
        for r in rows_o:
            key = (r["kind"], r["bound"])
            if key not in cases:
                cases.append(key)
        body = []
        for kind, bound in cases:
            label = {"expert": "expert itself", "residual": f"residual, beta = {bound}",
                     "noise": f"noise, b = {bound}"}[kind]
            vals = [next(pct(r["success"]) for r in rows_o if r["half_y"] == h and r["kind"] == kind
                         and r["bound"] == bound) for h in heights]
            body.append([label, *vals])
        tables[f"oracle_{style}"] = table(body, ["Action space", *[f"half height {h}" for h in heights]])
    for style, rl in summary["rl"].items():
        body = []
        for v in ("nominal", "blocked"):
            if style in summary["bases"]:
                e = summary["bases"][style]["base_eval"][v]
                body.append([v, METHOD_NAMES["base"], pct(e["success"]), ci(e["wilson95"]) + " (Wilson)", "1", "", ""])
            for m in ORDER:
                if m in rl.get(v, {}):
                    s = rl[v][m]
                    body.append([v, METHOD_NAMES[m], pct(s["success_mean"]),
                                 ci(s["success_ci95_bootstrap"]) + " (bootstrap)", s["seeds"],
                                 f"{s['train_seconds_median']:.0f}", f"{s['env_steps_per_second_median']:.0f}"])
        tables[f"rl_{style}"] = table(body, ["Variant", "Method", "Success", "95 % interval", "Seeds",
                                             "Wall-clock, s (median)", "Steps/s (median)"])
    for style, pr in summary["probe"].items():
        body = []
        b0 = str(pr["bounds"][0])
        for v in ("nominal", "blocked"):
            for m, row in pr["variants"].get(v, {}).items():
                box = row["box"]
                body.append([v, METHOD_NAMES.get(m, m), pct(row["success"]), box[b0]["chunks"],
                             f"{box[b0]['median']:.3f}", pct(box[b0]["chunks_above_0.05"]),
                             *[pct(box[str(b)]["chunks_above_0.05"]) for b in pr["bounds"][1:]],
                             "" if box[b0]["successful_episodes_with_a_chunk_above_0.05"] is None
                             else pct(box[b0]["successful_episodes_with_a_chunk_above_0.05"])])
        tables[f"probe_{style}"] = table(body, ["Variant", "Policy", "Success", "Chunks", f"Median e (b = {b0})",
                                                f"Chunks e > 0.05 (b = {b0})",
                                                *[f"Chunks e > 0.05 (b = {b})" for b in pr["bounds"][1:]],
                                                f"Successful episodes with a chunk e > 0.05 (b = {b0})"])

    # ---------------------------------------------------------------- resources
    if args.job_logs and args.job_logs.exists():
        t0, t1, steps = rl_window(args.root)
        summary["resources"] = resources(args.job_logs, (t0, t1) if t0 else None)
        summary["resources"]["job"] = args.job_logs.name
        if t0:
            summary["resources"]["rl_stage_seconds"] = round(t1 - t0)
            summary["resources"]["rl_env_steps"] = steps
            summary["resources"]["rl_env_steps_per_second_node"] = round(steps / (t1 - t0))
        for name in ("nvidia_smi.csv", "cpu_mpstat.log", "loadavg.log", "gpu.txt", "tests.txt"):
            if (args.job_logs / name).exists():
                if name == "cpu_mpstat.log":
                    lines = (args.job_logs / name).read_text().splitlines(keepends=True)
                    if lines:
                        lines[0] = re.sub(r"\([^)]+\)", "(compute-node)", lines[0], count=1)
                    (res / name).write_text("".join(lines))
                else:
                    shutil.copy(args.job_logs / name, res / name)
        r = summary["resources"]
        body = []
        if "rl_stage_seconds" in r:
            n_runs = sum(s["seeds"] for rl in summary["rl"].values() for ms in rl.values() for s in ms.values())
            body.append(["RL stage", f"{n_runs} runs, {r['rl_env_steps']:,} control steps in {r['rl_stage_seconds']} s: "
                                     f"{r['rl_env_steps_per_second_node']:,} control steps/s for the node"])
        for g, v in sorted(r.get("gpu", {}).items()):
            body.append([f"GPU {g}", f"utilization {v['util_mean_pct']} % (mean); memory {v['memory_mean_gib']} GiB "
                                     f"mean, {v['memory_max_gib']} GiB peak, of {r['gpu_memory_total_gib']} GiB"])
        if "cpu_busy_mean_pct" in r:
            body.append(["CPU, 128 cores", f"busy {r['cpu_busy_mean_pct']} % (mean), {r['cpu_busy_max_pct']} % (peak); "
                                           f"load average {r.get('loadavg_1min_mean')} (mean)"])
        tables["resources"] = table(body, ["Resource (RL stage)", "Measured"])

    # ---------------------------------------------------------------- figures
    narrow = summary["rl"].get("narrow", {})
    for v in ("nominal", "blocked"):
        if v not in narrow:
            continue
        fig, ax = plt.subplots(figsize=(6.4, 4.0))
        for m in ORDER:
            runs = load_runs(args.root / "narrow").get(v, {}).get(m)
            if not runs:
                continue
            grid, ys = curve_grid(runs, runs[0]["budget"], args.curve_step)
            lo, hi = np.array([bootstrap_mean(ys[:, j]) for j in range(ys.shape[1])]).T
            ax.plot(grid / 1e6, ys.mean(0), color=COLORS[m], label=f"{METHOD_NAMES[m]} ({len(runs)} seeds)")
            ax.fill_between(grid / 1e6, lo, hi, color=COLORS[m], alpha=0.18, lw=0)
        if "narrow" in summary["bases"]:
            ax.axhline(summary["bases"]["narrow"]["base_eval"][v]["success"], color=COLORS["base"], ls="--",
                       label=METHOD_NAMES["base"])
        ax.set_xlabel("environment steps (millions)")
        ax.set_ylabel("success (deterministic policy)")
        ax.set_ylim(-0.02, 1.02)
        ax.set_title(f"Variant '{v}': success during training (mean, 95 % bootstrap band)", fontsize=10)
        ax.legend(fontsize=8, loc="best")
        fig.tight_layout()
        fig.savefig(res / f"curves_{v}.png", dpi=150)
        plt.close(fig)

    for style, rl in summary["rl"].items():
        if not rl or style not in summary["bases"]:
            continue
        fig, ax = plt.subplots(figsize=(8.6, 3.8))
        methods = ["base"] + [m for m in ORDER if any(m in rl.get(v, {}) for v in rl)]
        width = 0.8 / len(methods)
        for j, m in enumerate(methods):
            labeled = False
            for i, v in enumerate(("nominal", "blocked")):
                if m == "base":
                    e = summary["bases"][style]["base_eval"][v]
                    y, (lo, hi) = e["success"], e["wilson95"]
                elif m in rl.get(v, {}):
                    s = rl[v][m]
                    y, (lo, hi) = s["success_mean"], s["success_ci95_bootstrap"]
                else:
                    continue
                x = i + (j - (len(methods) - 1) / 2) * width
                ax.bar(x, y, width, color=COLORS[m], yerr=[[max(y - lo, 0.0)], [max(hi - y, 0.0)]], capsize=2,
                       label=None if labeled else METHOD_NAMES[m])
                ax.text(x, hi + 0.02, f"{100 * y:.0f}", ha="center", fontsize=7)
                labeled = True
        ax.set_xticks([0, 1], ["nominal (box of the data)", "blocked (taller box)"])
        ax.set_ylabel("final success")
        ax.set_ylim(0, 1.12)
        ax.set_title(f"Final success in %, {style} data (base: Wilson; RL: bootstrap over seeds)", fontsize=10)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        fig.savefig(res / f"final_success_{style}.png", dpi=150)
        plt.close(fig)

    if summary["oracle"]:
        fig, axes = plt.subplots(1, len(summary["oracle"]), figsize=(5.2 * len(summary["oracle"]), 3.8),
                                 sharey=True, squeeze=False)
        for ax, (style, rows_o) in zip(axes[0], summary["oracle"].items()):
            cases = []
            for r in rows_o:
                if (r["kind"], r["bound"]) not in cases:
                    cases.append((r["kind"], r["bound"]))
            for kind, bound in cases:
                pts = sorted((r["half_y"], r["success"]) for r in rows_o if r["kind"] == kind and r["bound"] == bound)
                ls = {"expert": ":", "residual": "-", "noise": "--"}[kind]
                label = {"expert": "expert", "residual": f"residual beta={bound}", "noise": f"noise b={bound}"}[kind]
                ax.plot(*zip(*pts), ls=ls, marker="o", label=label)
            ax.axvline(HALF_Y["nominal"], color="#999", lw=0.8)
            ax.axvline(HALF_Y["blocked"], color="#999", lw=0.8)
            ax.set_title(f"{style} data: best chunk toward the box-aware expert", fontsize=10)
            ax.set_xlabel("box half height (m)")
        axes[0][0].set_ylabel("oracle success")
        axes[0][-1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, 0.5))
        fig.tight_layout()
        fig.savefig(res / "oracle.png", dpi=150)
        plt.close(fig)

    for style in summary["probe"]:
        pr = summary["probe"][style].get("_raw")
        blocked = pr["variants"].get("blocked", {}) if pr else {}
        if not blocked:
            continue
        fig, ax = plt.subplots(figsize=(6.0, 3.8))
        for m, row in blocked.items():
            e = np.sort(np.array(row["errors_first_bound"]))
            ax.plot(np.maximum(e, 1e-4), np.arange(1, len(e) + 1) / len(e), color=COLORS.get(m, "#000"),
                    label=METHOD_NAMES.get(m, m))
        ax.axvline(0.05, color="#999", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel(f"e: rms distance to box image b = {pr['bounds'][0]} (m/s)\n(e < 1e-4 drawn at 1e-4)")
        ax.set_ylabel("share of executed chunks")
        ax.set_title(f"{style} data, blocked scene: can some noise in the box play the chunk?", fontsize=10)
        ax.legend(fontsize=7, loc="upper left", bbox_to_anchor=(1.01, 1.0))
        fig.tight_layout()
        fig.savefig(res / f"support_probe_{style}.png", dpi=150)
        plt.close(fig)

        show = [m for m in ("base", "dsrl_sac", "dsrl_sac_b3", "noise_ppo", "res_ppo", "res_sac") if m in blocked]
        cols = 3
        rows = (len(show) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.3 * cols, 3.3 * rows), squeeze=False)
        for ax in axes.flat[len(show):]:
            ax.axis("off")
        for ax, m in zip(axes.flat, show):
            draw_scene(ax, HALF_Y["blocked"])
            for path in blocked[m]["paths"]:
                p = np.array(path)
                ax.plot(p[:, 0], p[:, 1], color=COLORS[m], lw=0.7, alpha=0.7)
            ax.set_title(f"{METHOD_NAMES[m]}: {pct(blocked[m]['paths_success'])}", fontsize=9)
        n_paths = len(blocked[show[0]]["paths"])
        fig.suptitle(f"{style} data, blocked scene: {n_paths} evaluation episodes of seed 0 and their success "
                     f"(dotted: starts, dashed: goals)", fontsize=10)
        fig.tight_layout()
        fig.savefig(res / f"paths_blocked_{style}.png", dpi=150)
        plt.close(fig)

    for style in summary["probe"]:
        summary["probe"][style].pop("_raw", None)
    (res / "summary.json").write_text(json.dumps(summary, indent=1))
    if args.readme and args.readme.exists():
        fill_readme(args.readme, tables)
    print(json.dumps({k: list(v) if isinstance(v, dict) else v for k, v in summary.items()}, indent=1))


if __name__ == "__main__":
    main()
