"""Tables of the drone RL lesson from the evaluation files of one run (slurms/drone_rl.sh, phase 3).

Statistics (fixed before the first evaluation):
  one policy   rates over its 256 held-out episodes with 95 % Wilson intervals; means with percentile bootstrap
  one arm      3 seeds: the mean of the per-seed values with a 95 % t interval (2 degrees of freedom), and the
               pooled rate of 768 episodes with a Wilson interval (this one ignores the seed-to-seed spread)
  arm vs arm   paired bootstrap over the 256 episodes (the same tracks and conditions for every policy):
               resample episode indices, average over the seeds, 10 000 resamples, seed 0

    python -m integrations.drone_mujoco.rl.report --eval RUN/eval --out integrations/drone_mujoco/rl/results/summary.json
"""

from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os

import numpy as np

from integrations.drone_mujoco.rl.evaluate import bootstrap_ci, wilson

T_975_DF2 = 4.302653  # Student t quantile, 97.5 %, 2 degrees of freedom
ARMS = {
    "PID baseline": ["pid"],
    "A only, at S_A": ["A_s{s}_ckpt_0050M"],
    "A only, at S_A + S_B": ["A_s{s}_final"],
    "A then B": ["AB_s{s}_final"],
    "B from scratch": ["scratch_s{s}_final"],
    # Added after the first table: the same number of steps in the stage B condition as "A then B" (50M).
    "B from scratch, at S_A": ["scratch_s{s}_ckpt_0050M"],
}


def load(folder: str, protocol: str) -> dict:
    out = {}
    for path in sorted(glob.glob(os.path.join(folder, f"{protocol}_*.json"))):
        name = os.path.basename(path)[len(protocol) + 1 : -5]
        with open(path) as f:
            out[name] = json.load(f)
    return out


def per_episode(ev: dict) -> dict:
    eps = sorted(ev["episodes"], key=lambda e: e["episode"])
    return {
        "success": np.array([e["success"] for e in eps], dtype=float),
        "crash": np.array([e["crash"] != "" for e in eps], dtype=float),
        "gates": np.array([e["gates"] for e in eps], dtype=float),
        "lap": np.array([e["time_s"] if e["success"] else np.nan for e in eps]),
    }


def arm_table(evals: dict, seeds=(0, 1, 2)) -> dict:
    table = {}
    for arm, patterns in ARMS.items():
        names = [p.format(s=s) for p in patterns for s in (seeds if "{s}" in p else (None,))]
        names = [n for n in names if n in evals]
        if not names:
            continue
        per = [per_episode(evals[n]) for n in names]
        row = {"policies": names, "seeds": len(names)}
        for key in ("success", "crash"):
            vals = np.array([p[key].mean() for p in per])
            k, n = int(sum(p[key].sum() for p in per)), int(sum(len(p[key]) for p in per))
            row[key] = {
                "per_seed": vals.round(4).tolist(),
                "mean": float(vals.mean()),
                "t95": _t_interval(vals),
                "pooled_wilson95": wilson(k, n),
                "k": k,
                "n": n,
            }
        gates = np.array([p["gates"].mean() for p in per])
        row["gates"] = {"per_seed": gates.round(3).tolist(), "mean": float(gates.mean()), "t95": _t_interval(gates),
                        "pooled_bootstrap95": bootstrap_ci(np.concatenate([p["gates"] for p in per]))}
        laps = np.concatenate([p["lap"][~np.isnan(p["lap"])] for p in per])
        row["lap_time_s"] = {"mean": float(laps.mean()) if len(laps) else None,
                             "pooled_bootstrap95": bootstrap_ci(laps) if len(laps) else None, "n": len(laps)}
        kinds: dict = {}
        for n in names:
            for k, v in evals[n]["summary"]["outcomes"].items():
                kinds[k] = kinds.get(k, 0) + v
        row["outcomes"] = kinds
        table[arm] = row
    return table


def _t_interval(vals: np.ndarray) -> tuple:
    if len(vals) < 2:
        return (float("nan"), float("nan"))
    half = T_975_DF2 * vals.std(ddof=1) / math.sqrt(len(vals)) if len(vals) == 3 else float("nan")
    return (float(vals.mean() - half), float(vals.mean() + half))


def paired_difference(evals: dict, arm_a: str, arm_b: str, key: str = "success", n_boot: int = 10_000) -> dict:
    """Difference arm_b - arm_a of the seed-averaged per-episode metric, paired bootstrap over episodes."""

    def matrix(arm):
        names = [p.format(s=s) for p in ARMS[arm] for s in ((0, 1, 2) if "{s}" in p else (None,))]
        rows = [per_episode(evals[n])[key] for n in names if n in evals]
        return np.mean(rows, axis=0) if rows else None

    a, b = matrix(arm_a), matrix(arm_b)
    if a is None or b is None:
        return {"a": arm_a, "b": arm_b, "metric": key, "difference": None, "bootstrap95": None}
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(a), (n_boot, len(a)))
    d = (b[idx] - a[idx]).mean(1)
    return {"a": arm_a, "b": arm_b, "metric": key, "difference": float((b - a).mean()),
            "bootstrap95": (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))}


def by_condition(evals: dict, arm: str, field: str, edges: list) -> list:
    """Success of an arm in bins of one condition field (for example the mean wind speed)."""
    names = [p.format(s=s) for p in ARMS[arm] for s in ((0, 1, 2) if "{s}" in p else (None,))]
    rows = []
    for lo, hi in itertools.pairwise(edges):
        k = n = 0
        for name in names:
            if name not in evals:
                continue
            for e in evals[name]["episodes"]:
                if lo <= e[field] < hi:
                    k += e["success"]
                    n += 1
        rows.append({"bin": [lo, hi], "k": int(k), "n": n, "rate": k / n if n else None, "wilson95": wilson(int(k), n)})
    return rows


def plot_curves(run_dir: str, out_png: str, steps_a: int = 50_000_000) -> None:
    """Training success of each run in its own training condition, against total policy steps (matplotlib)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [  # name, run prefix, step offset, colour (validated categorical slots 1-3), line style
        ("A only (nominal condition)", "A", 0, "#257de0", "-"),
        ("A then B (random condition)", "AB", steps_a, "#f47230", "--"),
        ("B from scratch (random condition)", "scratch", 0, "#00b894", ":"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 4.4), dpi=150)
    for name, prefix, offset, colour, style in arms:
        for s in (0, 1, 2):
            path = os.path.join(run_dir, f"{prefix}_s{s}", "train_log.jsonl")
            if not os.path.exists(path):
                continue
            with open(path) as f:
                log = [json.loads(line) for line in f]
            x = np.array([r["steps"] + offset for r in log])[19:] / 1e6
            y = np.convolve([r["success"] for r in log], np.ones(20) / 20, mode="valid")  # trailing mean
            ax.plot(x, y, style, color=colour, lw=2, label=name if s == 0 else None)
        ax.annotate(name.split(" (")[0], (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=8, va="center")
    ax.axvline(steps_a / 1e6, color="#999999", lw=1)
    ax.text(steps_a / 1e6, 0.45, " start of\n stage B", fontsize=8, color="#555555", va="center")
    ax.set_xlabel("policy steps (millions, both stages)")
    ax.set_ylabel("training success (20-update mean)")
    ax.set_ylim(0, 1.02)
    ax.grid(axis="y", color="#e5e5e5", lw=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=3, fontsize=8, frameon=False)
    ax.set_title("Training success, 3 seeds per arm, each in its own training condition", fontsize=9, loc="left")
    fig.tight_layout()
    fig.savefig(out_png)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eval", required=True, help="folder with heldout_*.json and nominal_*.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plot", metavar="PNG", help="also plot the training curves of the run folder (needs matplotlib)")
    ap.add_argument("--copy-evals", metavar="DIR", help="also write the evaluation files to DIR, policy paths as names")
    args = ap.parse_args(argv)
    if args.copy_evals:
        os.makedirs(args.copy_evals, exist_ok=True)
        for path in sorted(glob.glob(os.path.join(args.eval, "*.json"))):
            with open(path) as f:
                ev = json.load(f)
            p = ev["policy"]
            ev["policy"] = p if os.sep not in p else f"{os.path.basename(os.path.dirname(p))}/{os.path.basename(p)}"
            with open(os.path.join(args.copy_evals, os.path.basename(path)), "w") as f:
                json.dump(ev, f, separators=(",", ":"))
    if args.plot:
        plot_curves(os.path.dirname(os.path.abspath(args.eval)), args.plot)
    held, nom = load(args.eval, "heldout"), load(args.eval, "nominal")
    out = {
        "statistics": __doc__.split("Statistics", 1)[1].split("\n\n")[0].strip(),
        "heldout": arm_table(held),
        "nominal": {n: {k: e["summary"][k] for k in ("success_rate", "gates_mean", "lap_time_mean_s", "outcomes")}
                    for n, e in nom.items()},
        "paired_success_difference": [
            paired_difference(held, "A only, at S_A + S_B", "A then B"),
            paired_difference(held, "B from scratch", "A then B"),
            paired_difference(held, "B from scratch, at S_A", "A then B"),
            paired_difference(held, "PID baseline", "A then B"),
            paired_difference(held, "PID baseline", "B from scratch"),
        ],
        "note": "The arm 'B from scratch, at S_A' was evaluated after the main table, with the same fixed protocol.",
        "success_by_mean_wind_ms": {arm: by_condition(held, arm, "mean_wind_ms", [0, 1, 2, 3.01])
                                    for arm in ("PID baseline", "A then B", "B from scratch")},
        "success_by_latency_s": {arm: by_condition(held, arm, "latency_s", [0, 0.02, 0.0401])
                                 for arm in ("PID baseline", "A then B", "B from scratch")},
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    for arm, row in out["heldout"].items():
        s = row["success"]
        print(f"{arm:24s} success {s['mean']:.3f} per seed {s['per_seed']} t95 ({s['t95'][0]:.3f}, {s['t95'][1]:.3f}) "
              f"pooled {s['k']}/{s['n']} crash {row['crash']['mean']:.3f} gates {row['gates']['mean']:.2f} "
              f"lap {row['lap_time_s']['mean']}")
    for d in out["paired_success_difference"]:
        if d["difference"] is None:
            continue
        print(f"{d['b']} - {d['a']}: {d['difference']:+.3f} ({d['bootstrap95'][0]:+.3f}, {d['bootstrap95'][1]:+.3f})")


if __name__ == "__main__":
    main()
