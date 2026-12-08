"""Recompute the numbers of the upstream results table from the committed evaluation files, and test how firm they are.

Upstream commits one folder for each training run: third_party/xsoma/results/<method>/<run>/ with
  eval.jsonl       one record for each checkpoint: the scores of 2048 evaluation episodes
  log.jsonl        XSoma: the training log with two clocks (`wall_s` since launch, `train_s` since the end of compilation)
  train_log.csv    Holosoma: the seconds since its training loop started, for each logged iteration
  config.json      the options of the run
Its script tools/make_figures.py turns these files into the README table. This module does the same work again with
its own code, so that tests/test_xsoma.py can compare the two. Then it asks three questions that the README does not answer:
how much does the checkpoint interval limit the result, how much does the result change with the pass rule,
and how wide is the interval of the speedup when the runs are drawn again.

    python -m integrations.xsoma.audit                      # tables on stdout, results/upstream_audit.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = HERE.parents[1] / "third_party" / "xsoma"

# The pass rule (upstream tools/make_figures.py, lines 38 and 41; README lines 54-55).
TARGET = {"rew_tracking_lin_vel": 0.95, "rew_tracking_ang_vel": 0.8}
HELD = 3  # checkpoints in a row that must meet the target
BUDGET = 15.0  # minutes: the table gives the error and the falls at this time
# Environment steps for each unit of the field "steps" (make_figures.py, lines 39-40): Holosoma counts iterations.
STEPS_PER = {"xsoma": 1, "xsoma_2gpu": 1, "xsoma_3gpu": 1, "xsoma_4gpu": 1, "fast_sac": 4096, "ppo": 24 * 4096,
             "fast_sac_full": 4096, "ppo_full": 24 * 4096}
METHODS = ("xsoma_4gpu", "xsoma_3gpu", "xsoma_2gpu", "xsoma", "fast_sac", "ppo")
BASELINE = "fast_sac"


def results_root():
    """The upstream results folder, or None when the submodule is not checked out."""
    root = UPSTREAM / "results"
    return root if (root / "xsoma").is_dir() else None


def read_jsonl(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------ clocks
def checkpoint_seconds(run_dir, rows):
    """Training seconds of each checkpoint, without start-up and one-time compilation (upstream README, lines 86-88).

    XSoma: a newer evaluation record holds the training time of its checkpoint, `train_s`. Then that value is used.
           Else each log record holds both clocks. Their difference is the start-up, the same for the full run.
           Training time = seconds since launch of the checkpoint - start-up.
    Holosoma: it compiles inside its training loop. The first logged interval is thus longer than the steady pace.
           Training time = logged seconds at the iteration of the checkpoint - the excess of the first interval.
    """
    run_dir = Path(run_dir)
    if all("train_s" in r for r in rows):
        return [r["train_s"] for r in rows]
    if (run_dir / "log.jsonl").exists():
        log = read_jsonl(run_dir / "log.jsonl")
        startup = float(np.median([r["wall_s"] - r["train_s"] for r in log]))
        return [r["wall_s"] - startup for r in rows]
    if (run_dir / "train_log.csv").exists():
        iteration, total = np.loadtxt(run_dir / "train_log.csv", delimiter=",", skiprows=1, unpack=True)
        pace = float(np.median(np.diff(total[:21]) / np.diff(iteration[:21])))  # steady seconds for each iteration
        excess = total[0] - pace * (iteration[0] + 1)  # the first interval covers the iterations 0..iteration[0]
        return [float(np.interp(r["steps"], iteration, total)) - excess for r in rows]
    raise FileNotFoundError(f"{run_dir}: no log.jsonl and no train_log.csv")


def load_runs(root, method):
    """The runs of one method: a list of {"name", "dir", "rows"}; each row gets "min", the training minutes."""
    runs = []
    for path in sorted(Path(root, method).glob("*/eval.jsonl")):
        rows = read_jsonl(path)
        for row, seconds in zip(rows, checkpoint_seconds(path.parent, rows)):
            row["min"] = seconds / 60.0
        runs.append({"name": path.parent.name, "dir": path.parent, "rows": sorted(rows, key=lambda r: r["min"])})
    return runs


# ------------------------------------------------------------------ the pass rule
def meets(row, target=TARGET):
    return all(row[key] >= value for key, value in target.items())


def first_held(flags, held=HELD):
    """Index of the first element from which `held` elements in a row are true, or None."""
    run = 0
    for i, flag in enumerate(flags):
        run = run + 1 if flag else 0
        if run == held:
            return i - held + 1
    return None


def time_to_target(rows, held=HELD, target=TARGET):
    """The checkpoint that passes the rule: {"index", "min", "prev_min", "steps"}, or None.

    "prev_min" is the time of the checkpoint before it (0 for the first). No policy was saved between the two,
    so the files only show that the true pass time is above "prev_min" and at most "min".
    """
    i = first_held([meets(r, target) for r in rows], held)
    if i is None:
        return None
    return {"index": i, "min": rows[i]["min"], "prev_min": rows[i - 1]["min"] if i > 0 else 0.0, "steps": rows[i]["steps"]}


def value_at(rows, key, minute):
    """The value of the last checkpoint at or before `minute`. None when the run ended more than a minute earlier."""
    before = [r for r in rows if r["min"] <= minute]
    if not before or rows[-1]["min"] < minute - 1.0:
        return None
    return before[-1][key]


def speed(run_dir):
    """Iterations and environment steps for each training second, from the last record of an XSoma log."""
    last = read_jsonl(Path(run_dir) / "log.jsonl")[-1]
    return {"it_per_s": last["it"] / last["train_s"], "steps_per_s": last["env_steps"] / last["train_s"]}


# ------------------------------------------------------------------ the table
def summarize(runs, steps_per=1, held=HELD, target=TARGET):
    """The numbers of one table row, with each value of each run."""
    hits = [time_to_target(r["rows"], held, target) for r in runs]
    times = [h["min"] for h in hits if h]
    out = {
        "runs": len(runs),
        "passed": len(times),
        "times_min": times,
        "prev_min": [h["prev_min"] for h in hits if h],
        "pass_index": [h["index"] for h in hits if h],
        "steps_to_target": [h["steps"] * steps_per for h in hits if h],
        "checkpoint_interval_min": float(np.mean([np.mean(np.diff([x["min"] for x in r["rows"]])) for r in runs])),
        "end_min": float(np.mean([r["rows"][-1]["min"] for r in runs])),
    }
    if times:
        out |= {"mean_min": float(np.mean(times)), "min_min": float(np.min(times)), "max_min": float(np.max(times))}
    for key in ("err_v", "success", "rew_tracking_lin_vel"):
        values = [value_at(r["rows"], key, BUDGET) for r in runs]
        if all(v is not None for v in values):
            out[f"{key}_at_{BUDGET:.0f}min"] = float(np.mean(values))
    return out


def table(root, methods=METHODS, held=HELD, target=TARGET):
    """{method: summary} for the methods that have runs; "speedup" is the baseline mean time over the method mean time."""
    out = {}
    for m in methods:
        runs = load_runs(root, m)
        if runs:
            out[m] = summarize(runs, STEPS_PER.get(m, 1), held, target)
    ref = out.get(BASELINE, {}).get("mean_min")
    for s in out.values():
        if ref and s["passed"] == s["runs"]:
            s["speedup"] = ref / s["mean_min"]
    return out


def layouts(root):
    """XSoma on 1 to 4 GPUs: the speed of the training loop from the logs (upstream README, lines 106-111)."""
    out = {}
    for m in ("xsoma", "xsoma_2gpu", "xsoma_3gpu", "xsoma_4gpu"):
        runs = load_runs(root, m)
        if runs:
            speeds = [speed(r["dir"]) for r in runs]
            out[m] = {k: float(np.mean([s[k] for s in speeds])) for k in ("it_per_s", "steps_per_s")}
    return out


# ------------------------------------------------------------------ how firm is the speedup?
def interval_bounds(tab, method, baseline=BASELINE):
    """The speedup range that the checkpoint interval leaves open.

    Each pass time t is only known as prev < t <= saved time. The smallest possible speedup takes the earliest
    baseline times and the latest method times; the largest takes the opposite.
    """
    a, b = tab[method], tab[baseline]
    return {"low": float(np.mean(b["prev_min"]) / np.mean(a["times_min"])),
            "high": float(np.mean(b["times_min"]) / max(np.mean(a["prev_min"]), 1e-9))}


def bootstrap_speedup(method_times, baseline_times, draws=20000, seed=0, level=0.95):
    """Percentile interval of mean(baseline) / mean(method) when the runs of each method are drawn again with replacement.

    It measures the run-to-run spread only. It does not see the checkpoint interval and it does not see other hardware.
    """
    rng = np.random.default_rng(seed)
    a, b = np.asarray(method_times, float), np.asarray(baseline_times, float)
    ratio = b[rng.integers(0, len(b), (draws, len(b)))].mean(1) / a[rng.integers(0, len(a), (draws, len(a)))].mean(1)
    lo, hi = np.quantile(ratio, [(1 - level) / 2, 1 - (1 - level) / 2])
    return {"low": float(lo), "high": float(hi), "draws": draws, "level": level}


def sensitivity(root, methods=("xsoma_4gpu", "xsoma"), held_values=(1, 2, 3, 5), scales=(0.9, 1.0, 1.1)):
    """The speedup under other pass rules: other counts of checkpoints in a row, and both thresholds times a factor."""
    rows = []
    for scale in scales:
        target = {k: v * scale for k, v in TARGET.items()}
        for held in held_values:
            tab = table(root, methods + (BASELINE,), held, target)
            row = {"held": held, "threshold_scale": scale,
                   "baseline_min": tab[BASELINE].get("mean_min"), "baseline_passed": tab[BASELINE]["passed"]}
            for m in methods:
                row[m] = {"mean_min": tab[m].get("mean_min"), "passed": tab[m]["passed"], "speedup": tab[m].get("speedup")}
            rows.append(row)
    return rows


def claims(root):
    """Each sentence of the upstream README that holds a number, with our value from the files beside it."""
    tab, lay = table(root), layouts(root)
    long_sac = summarize(load_runs(root, "fast_sac_full"), STEPS_PER["fast_sac_full"])
    long_ppo = summarize(load_runs(root, "ppo_full"), STEPS_PER["ppo_full"])
    sac_end = float(np.mean([r["rows"][-1]["err_v"] for r in load_runs(root, "fast_sac_full")]))
    x4, x1, sac = tab["xsoma_4gpu"], tab["xsoma"], tab["fast_sac"]
    out = [
        ("4 GPUs: time to target 0.77 min, every run", "README line 45", 0.77, x4["mean_min"], 2),
        ("4 GPUs: speedup 12.3 over FastSAC", "README line 45", 12.3, x4["speedup"], 1),
        ("1 GPU: time to target 2.50 min", "README line 48", 2.50, x1["mean_min"], 2),
        ("1 GPU: speedup 3.8 over FastSAC", "README line 48", 3.8, x1["speedup"], 1),
        ("FastSAC: time to target 9.44 min", "README line 49", 9.44, sac["mean_min"], 2),
        ("4 GPUs: 3.4 times as many iterations per second as 1 GPU", "README line 57",
         3.4, lay["xsoma_4gpu"]["it_per_s"] / lay["xsoma"]["it_per_s"], 1),
        ("1 GPU: velocity error after 15 min, m/s", "README line 48", 0.33, x1["err_v_at_15min"], 2),
        ("FastSAC: velocity error after 15 min, m/s", "README line 49", 0.49, sac["err_v_at_15min"], 2),
        ("1 GPU error is a third lower than FastSAC: 1 - ratio", "README line 59",
         1 / 3, 1 - x1["err_v_at_15min"] / sac["err_v_at_15min"], 1),
        ("FastSAC after its 50 min schedule: velocity error, m/s", "README line 60", 0.47, sac_end, 2),
        ("XSoma 1 GPU: million env steps to target", "README lines 48 and 62", 5, np.mean(x1["steps_to_target"]) / 1e6, 0),
        ("FastSAC: million env steps to target", "README lines 49 and 62", 40, np.mean(sac["steps_to_target"]) / 1e6, 0),
        ("PPO: runs that pass within 60 min", "README line 50", 0, long_ppo["passed"], 0),
        ("PPO: falls after 15 min, percent", "README line 50", 25.5, 100 * (1 - tab["ppo"]["success_at_15min"]), 1),
        ("FastSAC long runs that pass", "results/fast_sac_full", long_sac["runs"], long_sac["passed"], 0),
        ("FastSAC: falls after 15 min, percent", "README lines 49 and 253", 0.4, 100 * (1 - sac["success_at_15min"]), 1),
        ("XSoma 1 GPU: falls after 15 min, percent, in the table", "README line 48", 0.4, 100 * (1 - x1["success_at_15min"]), 1),
        ("XSoma: falls after 15 min, percent, in the caveat sentence", "README line 253", 0.5, 100 * (1 - x1["success_at_15min"]), 1),
    ]
    return [{"claim": c, "source": s, "stated": float(v), "stated_text": "1/3" if v == 1 / 3 else f"{v:.{d}f}",
             "recomputed": float(r), "decimals": d, "agrees": bool(round(float(r), d) == round(float(v), d))}
            for c, s, v, r, d in out]


def checkpoint_options(root):
    """{method: the values of the option ckpt_minutes in the config files of its runs}.

    The upstream README (line 89) names `--ckpt_minutes 0.25` for XSoma. The files of the 1-GPU runs hold another value.
    """
    out = {}
    for m in ("xsoma", "xsoma_2gpu", "xsoma_3gpu", "xsoma_4gpu"):
        values = {json.loads(p.read_text()).get("ckpt_minutes") for p in sorted((Path(root) / m).glob("seed*/config.json"))}
        out[m] = sorted(values)
    return out


def audit(root):
    tab = table(root)
    firm = {}
    for m in ("xsoma_4gpu", "xsoma_3gpu", "xsoma_2gpu", "xsoma"):
        firm[m] = {"speedup": tab[m]["speedup"], "checkpoint_interval": interval_bounds(tab, m),
                   "bootstrap": bootstrap_speedup(tab[m]["times_min"], tab[BASELINE]["times_min"])}
    return {"source": "third_party/xsoma/results, commit of the submodule", "target": TARGET, "held": HELD,
            "table": tab, "layouts": layouts(root), "claims": claims(root), "firmness": firm, "sensitivity": sensitivity(root),
            "checkpoint_options": checkpoint_options(root)}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--results", default=None, help="results folder (default: third_party/xsoma/results)")
    p.add_argument("--out", default=str(HERE / "results" / "upstream_audit.json"))
    a = p.parse_args(argv)
    root = Path(a.results) if a.results else results_root()
    if root is None:
        raise SystemExit("third_party/xsoma is empty. Run: git submodule update --init third_party/xsoma")
    res = audit(root)
    Path(a.out).write_text(json.dumps(res, indent=1) + "\n")
    print("method        runs  time to target (min)        speedup  M steps  err_v@15  falls@15")
    for m, s in res["table"].items():
        if s["passed"]:
            t = f"{s['mean_min']:.2f} ({s['min_min']:.2f}-{s['max_min']:.2f})"
            print(f"{m:12s}  {s['runs']:4d}  {t:26s}  {s.get('speedup', float('nan')):7.1f}  {np.mean(s['steps_to_target']) / 1e6:7.1f}"
                  f"  {s['err_v_at_15min']:8.2f}  {100 * (1 - s['success_at_15min']):7.1f} %")
        else:
            print(f"{m:12s}  {s['runs']:4d}  not within {s['end_min']:.0f} min" + " " * 30
                  + f"  {s['err_v_at_15min']:8.2f}  {100 * (1 - s['success_at_15min']):7.1f} %")
    print("\nclaims that agree:", sum(c["agrees"] for c in res["claims"]), "of", len(res["claims"]))
    for c in res["claims"]:
        print(f"  {'ok ' if c['agrees'] else 'NO '} {c['claim']}: stated {c['stated']:g}, files give {c['recomputed']:.3f}")
    print("\nspeedup over FastSAC: value, range left open by the checkpoint interval, bootstrap interval over runs")
    for m, f in res["firmness"].items():
        print(f"  {m:12s} {f['speedup']:5.1f}   {f['checkpoint_interval']['low']:5.1f} to {f['checkpoint_interval']['high']:5.1f}"
              f"   {f['bootstrap']['low']:5.1f} to {f['bootstrap']['high']:5.1f}")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
