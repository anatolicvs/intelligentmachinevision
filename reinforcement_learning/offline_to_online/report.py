"""Tables and figures of the lesson from the finished runs.

    PY=$IMV_DATA/offline_to_online/venv/bin/python
    $PY report.py --runs $IMV_DATA/offline_to_online/runs/main --out results

Reads eval.csv of every finished run (a folder with done.json) and the summary.json of each Slurm job
(monitor_*/summary.json). Writes into --out:

    results.json   every configuration: final success of each seed, mean, 95 % interval, unlearning dip
    tables.md      the tables of the README
    *.png          the figures of the README

Success rates: each evaluation plays 25 episodes, the last one (after the online phase) 100 episodes.
The interval over seeds is mean +- t(0.975, n-1) * standard deviation / sqrt(n) (Student t).
"""
import argparse
import csv
import glob
import json
import math
import os
import re

import numpy as np

OFFLINE_STEPS = 500_000
DIP_WINDOW = 20_000  # the unlearning dip: lowest evaluation in the first 20k online steps
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262}
COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":", "-", "--", "-", "-."]
MAX_LINES = 5
ENV_TITLES = {"cube-single": "cube-single (task 1)", "cube-double": "cube-double (task 1)",
              "antsoccer": "antsoccer-arena-navigate (task 1)"}


# ----------------------------------------------------------------------------------------------------------------------
# Reading
# ----------------------------------------------------------------------------------------------------------------------

def eval_curve(run_dir):
    with open(os.path.join(run_dir, "eval.csv")) as f:
        rows = [r for r in csv.DictReader(f)]
    return {int(float(r["step"])): float(r["eval/success_rate"]) for r in rows}


def seed_of(run_dir):
    return int(os.path.basename(run_dir).split("_sd")[1].split("_")[0])


def config_runs(root, group, prefix):
    """{seed: curve} of the finished runs of one configuration."""
    out = {}
    for d in sorted(glob.glob(os.path.join(root, group, f"{prefix}_sd*"))):
        if os.path.exists(os.path.join(d, "done.json")):
            out[seed_of(d)] = eval_curve(d)
    return out


def configs_in(root, group, env):
    """Configuration names of one group and environment, from the folder names."""
    names = set()
    for d in glob.glob(os.path.join(root, group, f"{env}_*_sd*")):
        names.add(os.path.basename(d).split("_sd")[0][len(env) + 1:])
    return sorted(names, key=natural_key)


def natural_key(name):
    """'a30' before 'a100': numbers compare as numbers."""
    return [float(t) if t.replace(".", "", 1).isdigit() else t for t in re.split(r"([0-9.]+)", name)]


# ----------------------------------------------------------------------------------------------------------------------
# Statistics
# ----------------------------------------------------------------------------------------------------------------------

def interval(values):
    """(mean, half width of the 95 % Student t interval) over seeds; half width None for one seed."""
    v = np.asarray(values, dtype=float)
    if len(v) < 2:
        return float(v.mean()), None
    return float(v.mean()), float(T975[len(v) - 1] * v.std(ddof=1) / math.sqrt(len(v)))


def summarize(runs):
    """Final success, success at the end of the offline phase and the unlearning dip of each seed."""
    finals, offline, dips = {}, {}, {}
    for seed, curve in runs.items():
        last = max(curve)
        finals[seed] = curve[last]
        if OFFLINE_STEPS in curve and last > OFFLINE_STEPS:
            offline[seed] = curve[OFFLINE_STEPS]
            window = [v for s, v in curve.items() if OFFLINE_STEPS < s <= OFFLINE_STEPS + DIP_WINDOW]
            if window:
                dips[seed] = curve[OFFLINE_STEPS] - min(window)
    mean, half = interval(list(finals.values()))
    return {
        "seeds": sorted(finals),
        "final": {str(k): v for k, v in sorted(finals.items())},
        "final_mean": mean,
        "final_ci95": half,
        "offline_end_mean": float(np.mean(list(offline.values()))) if offline else None,
        "dip_mean": float(np.mean(list(dips.values()))) if dips else None,
    }


def mean_curve(runs):
    steps = sorted(set.intersection(*[set(c) for c in runs.values()]))
    vals = np.array([[runs[s][t] for t in steps] for s in runs])
    return np.array(steps), vals.mean(0), vals.min(0), vals.max(0)


# ----------------------------------------------------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------------------------------------------------

def plot_panels(path, panels, title):
    """panels: list of (panel title, [(label, runs), ...]). One line per configuration: mean over seeds,
    band from the lowest to the highest seed."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [p for p in panels if p[1]]
    if not panels:
        return False
    fig, axes = plt.subplots(1, len(panels), figsize=(4.2 * len(panels), 3.2), squeeze=False)
    for ax, (ptitle, lines) in zip(axes[0], panels):
        for i, (label, runs) in enumerate(lines):
            steps, mean, lo, hi = mean_curve(runs)
            x = steps / 1000
            ax.plot(x, 100 * mean, STYLES[i], color=COLORS[i], lw=2,
                    label=f"{label} ({len(runs)} {'seed' if len(runs) == 1 else 'seeds'})")
            if len(runs) > 1:
                ax.fill_between(x, 100 * lo, 100 * hi, color=COLORS[i], alpha=0.12, lw=0)
        ax.axvline(OFFLINE_STEPS / 1000, color="#666666", lw=1, ls="--")
        ax.text(OFFLINE_STEPS / 1000, 109, "online starts ", fontsize=7, color="#444444", ha="right", va="top")
        ax.set_title(ptitle, fontsize=9)
        ax.set_xlabel("training step (thousands)", fontsize=8)
        ax.set_ylim(-2, 112)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
        ax.legend(fontsize=6.5, frameon=False, loc="best")
    axes[0][0].set_ylabel("success rate (%)", fontsize=8)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return True


def train_curve(run_dir, key):
    """(steps, values) of one train.csv column; rows without the key are skipped."""
    xs, ys = [], []
    with open(os.path.join(run_dir, "train.csv")) as f:
        for r in csv.DictReader(f):
            if r.get(key):
                xs.append(int(float(r["step"])))
                ys.append(float(r[key]))
    return np.array(xs), np.array(ys)


def plot_switch(path, runs, keys, window=(400_000, 600_000)):
    """Part I, question 1: critic loss, Q values and actor terms before and after the switch.
    runs: [(label, run_dir)]; keys: [(train.csv column, panel title)]."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(keys), figsize=(3.6 * len(keys), 3.0), squeeze=False)
    for ax, (key, title) in zip(axes[0], keys):
        for i, (label, d) in enumerate(runs):
            x, y = train_curve(d, key)
            m = (x >= window[0]) & (x <= window[1])
            if m.any():
                ax.plot(x[m] / 1000, y[m], STYLES[i], color=COLORS[i], lw=1.8, label=label)
        ax.axvline(OFFLINE_STEPS / 1000, color="#666666", lw=1, ls="--")
        ax.set_title(title, fontsize=9)
        ax.set_xlabel("training step (thousands)", fontsize=8)
        ax.grid(alpha=0.25, lw=0.5)
        ax.tick_params(labelsize=7)
    axes[0][0].legend(fontsize=6.5, frameon=False)
    fig.suptitle("Part I: the switch at step 500k (dashed line), cube-single", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ----------------------------------------------------------------------------------------------------------------------
# Tables
# ----------------------------------------------------------------------------------------------------------------------

def pct(x):
    """A share as a percent without decimals. A small negative value prints as 0, not as -0."""
    if x is None:
        return ""
    text = f"{100 * x:.0f}"
    return "0" if text == "-0" else text


def table(rows, header):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def config_row(env, name, s):
    # The t interval needs 3 or more seeds; with 2 seeds the table shows the mean and both values.
    ci = f"{100 * s['final_mean']:.0f} +- {100 * s['final_ci95']:.0f}" if len(s["final"]) >= 3 \
        else f"{100 * s['final_mean']:.0f}"
    seeds = ", ".join(pct(v) for v in s["final"].values())
    return [env, name, pct(s["offline_end_mean"]), pct(s["dip_mean"]), ci, seeds]


HEADER = ["environment", "configuration", "success at 500k (%)", "dip (points)", "final success (%)",
          "final of each seed (%)"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    root = args.runs
    results, md = {}, []

    def group_table(group, envs, title, order=None):
        rows, panels = [], []
        for env in envs:
            lines = []
            for name in (order or configs_in)(root, group, env):
                runs = config_runs(root, group, f"{env}_{name}")
                if not runs:
                    continue
                s = summarize(runs)
                results.setdefault(group, {}).setdefault(env, {})[name] = s
                rows.append(config_row(env, name, s))
                lines.append((name, runs, s["final_mean"]))
            ptitle = ENV_TITLES[env]
            if len(lines) > MAX_LINES:  # a figure shows at most 5 lines; the table keeps every configuration
                ptitle += f" ({MAX_LINES} best of {len(lines)})"
                keep = {n for n, _, _ in sorted(lines, key=lambda x: -x[2])[:MAX_LINES]}
                lines = [x for x in lines if x[0] in keep]  # same order as the table: colors follow the name
            panels.append((ptitle, [(n, r) for n, r, _ in lines]))
        if rows:
            md.append(f"### {title}\n\n" + table(rows, HEADER))
        return panels

    p = group_table("s1_sacbc", ["cube-single"], "Part I: SAC+BC, BC weight alpha")
    p += group_table("s1_fql", ["cube-single"], "Part I: FQL, BC weight alpha")
    plot_panels(os.path.join(args.out, "part1_cube_single.png"),
                [("SAC+BC: " + p[0][0], p[0][1]), ("FQL: " + p[1][0], p[1][1])],
                "Part I: offline 500k steps, then online 100k steps")

    # Question 1 of Part I: losses and Q values at the switch, best alpha of SAC+BC and FQL, both seeds.
    switch_runs = []
    for group in ("s1_sacbc", "s1_fql"):
        scores = results.get(group, {}).get("cube-single", {})
        if scores:
            best = max(scores, key=lambda n: scores[n]["final_mean"])
            for d in sorted(glob.glob(os.path.join(root, group, f"cube-single_{best}_sd*"))):
                if os.path.exists(os.path.join(d, "done.json")):
                    switch_runs.append((f"{group[3:]} {best} seed {seed_of(d)}", d))
    if switch_runs:
        plot_switch(os.path.join(args.out, "part1_switch.png"), switch_runs,
                    [("critic/q_loss", "critic loss"), ("critic/q_mean", "mean Q on the batch"),
                     ("online/recent_success", "success of the last 20 training episodes")])

    envs2 = ["cube-double", "antsoccer"]
    p = group_table("s2_sacbc", envs2, "Part II: SAC+BC, BC weight alpha")
    plot_panels(os.path.join(args.out, "part2_sacbc.png"), p, "SAC+BC on the two harder tasks")
    p = group_table("s2_fql", envs2, "Part II: FQL, BC weight alpha")
    plot_panels(os.path.join(args.out, "part2_fql.png"), p, "FQL on the two harder tasks")
    p = group_table("s2_offline", ["cube-single"] + envs2, "Part II (4.1): FQL with K offline transitions in the online buffer")
    plot_panels(os.path.join(args.out, "part2_offline_data.png"), p, "Offline data kept in the online buffer")
    p = group_table("s2_wsrl", ["cube-single"] + envs2, "Part II (4.2): WSRL, no update in the first W online steps")
    plot_panels(os.path.join(args.out, "part2_wsrl.png"), p, "WSRL warm-up")
    for group, title in [("s2_ifql", "Part II (4.3): IFQL, expectile"), ("s2_dsrl", "Part II (4.4): DSRL, noise scale"),
                         ("s2_qsm", "Part II (4.5): QSM, inverse temperature and alpha")]:
        p = group_table(group, ["cube-single"] + envs2, title)
        plot_panels(os.path.join(args.out, f"part2_{group[3:]}.png"), p, title.split(": ")[1])

    p = group_table("s3_compare", envs2, "Part III: seven methods, fresh seeds")
    plot_panels(os.path.join(args.out, "part3_compare.png"), p, "Part III: best configuration of each method, fresh seeds")
    p = group_table("s3_ablation", envs2, "Part III: ablation of the own method, fresh seeds")
    p = group_table("s3_yours", ["cube-single"] + envs2, "Part III: own method, selection seeds")
    plot_panels(os.path.join(args.out, "part3_yours.png"), p, "Part III: own method (chunked FQL), selection seeds")

    # Throughput and GPU use of every Slurm job.
    jobs = []
    for path in sorted(glob.glob(os.path.join(root, "monitor_*", "summary.json"))):
        with open(path) as f:
            s = json.load(f)
        job = os.path.basename(os.path.dirname(path)).split("_")[1]
        g = list(s.get("gpus", {}).values())
        tp = s.get("throughput", {})
        jobs.append([job, f"{np.mean([x['util_mean_percent'] for x in g]):.0f}" if g else "",
                     f"{max(x['mem_peak_percent'] for x in g):.0f}" if g else "",
                     f"{s['cpu']['busy_mean_percent']:.0f}" if "cpu" in s else "",
                     tp.get("node_updates_per_s", ""), tp.get("wall_s", "")])
        results.setdefault("jobs", {})[job] = s
    if jobs:
        md.append("### Compute: GPU and CPU monitor per job\n\n" + table(
            jobs, ["job", "GPU utilization (%)", "GPU memory peak (%)", "CPU busy (%)", "updates/s (node)", "wall (s)"]))

    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=1)
    with open(os.path.join(args.out, "tables.md"), "w") as f:
        f.write("\n\n".join(md) + "\n")
    print("\n\n".join(md))


if __name__ == "__main__":
    main()
