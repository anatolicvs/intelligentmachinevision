"""Summarize per-start probes of Boat policies: upstream (upstream_probe.py) or ours (run_boat.py probe).

    python -m reinforcement_learning.epiflow.probe_report --probe upstream_probe.json --viability viability_500.json \
        --out probe_summary.json
    python -m reinforcement_learning.epiflow.probe_report --probe ours_probe.json --ours RUN/ours \
        --viability viability_500.json --out F.json
    python -m reinforcement_learning.epiflow.probe_report --extract extract.json --out F.json

For each setting (5 seeds pooled): safety rate with the actor noise eta ~ N(0, I) and with eta = 0 (Wilson
95 %), the share of failed starts that have a proven safe plan (boat.viability_of_starts), the share of
failed starts where the learned V_s says "safe" (V_s >= 0), and the sign agreement of the learned V_s with
the grid safety value V_0 (400 steps) on the 101 x 81 map grid of run_boat.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re

import numpy as np

from reinforcement_learning.epiflow import boat


def _v0_on_map(viability_json: str) -> np.ndarray:
    g = np.load(os.path.splitext(viability_json)[0] + "_grid.npz")
    xs, ys = np.linspace(-3, 2, 101), np.linspace(-2, 2, 81)
    pts = np.stack(np.meshgrid(xs, ys), -1).reshape(-1, 2)
    return boat.grid_value(g["xs"], g["ys"], g["v0"], pts)


def _rows(probe_path: str, ours_work: str | None):
    """Rows of upstream_probe.py output, or of `run_boat.py probe` output plus the eval.json files of ours."""
    with open(probe_path) as f:
        d = json.load(f)
    for run, r in d.items():
        name = run.split("_20")[0] if "random_eta" in r else re.sub(r"_s\d+$", "", run)
        if "random_eta" in r:
            random = r["random_eta"]
        else:
            with open(os.path.join(ours_work, run, "eval.json")) as f:
                random = json.load(f)["0.0"]
        if "v_s_grid" in r["critic"]:
            v_grid = np.array(r["critic"]["v_s_grid"])
        else:
            v_grid = np.load(os.path.join(ours_work, run, "maps.npz"))["v_s"].reshape(-1)
        yield name, {"random": random, "eta0": r["eta0"], "v_s_starts": np.array(r["critic"]["v_s_starts"]),
                     "v_s_grid": v_grid, "decisions": {k[len("decisions_eta0_"):]: v for k, v in r.items()
                                                       if k.startswith("decisions_eta0_")}}


def _figure(fail_sets, bad, viability_json, path, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    x0 = boat.initial_states(500, 0)
    count = np.zeros(len(x0), dtype=int)
    for u in fail_sets:
        count[list(u)] += 1
    g = np.load(os.path.splitext(viability_json)[0] + "_grid.npz")
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=110)
    ax.contourf(g["xs"], g["ys"], g["v0"], levels=[-10, 0], colors=["#f2d7d5"])
    ax.contour(g["xs"], g["ys"], g["v0"], levels=[0], colors=["#c0392b"], linewidths=1)
    for cx, cy, r in boat.OBSTACLES:
        ax.add_patch(plt.Circle((cx, cy), r, color="#7f8c8d"))
    ok = count == 0
    ax.scatter(x0[ok, 0], x0[ok, 1], s=8, c="#bdc3c7", label="no seed fails")
    sc = ax.scatter(x0[~ok, 0], x0[~ok, 1], s=18, c=count[~ok], cmap="viridis_r", vmin=1, vmax=len(fail_sets),
                    label="some seed fails")
    b = sorted(bad)
    ax.scatter(x0[b, 0], x0[b, 1], s=80, facecolors="none", edgecolors="#c0392b", label="no safe plan found")
    ax.plot(*boat.GOAL, marker="*", ms=14, color="#f39c12", ls="none", label="goal")
    fig.colorbar(sc, ax=ax, label=f"seeds (of {len(fail_sets)}) that enter a rock")
    ax.set_xlim(boat.LOW[0], boat.HIGH[0])
    ax.set_ylim(boat.LOW[1], boat.HIGH[1])
    ax.set_aspect("equal")
    ax.set_xlabel("x (current flows to +x)")
    ax.set_ylabel("y")
    ax.set_title(title, fontsize=10)
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path)


def extract_summary(path: str) -> dict:
    """Pool the policies of run_boat.py extract or upstream_probe.py --extract by setting.

    Safety: pooled over seeds, Wilson 95 %. Normalized return: mean and t 95 % over seeds.
    """
    with open(path) as f:
        res = json.load(f)
    acc = {}
    for run, pols in res.items():
        name = run.split("_20")[0] if re.search(r"_20\d\d-", run) else re.sub(r"_s\d+$", "", run)
        for pol, r in pols.items():
            a = acc.setdefault(name, {}).setdefault(pol, {"k": 0, "n": 0, "nr": []})
            a["k"] += round(r["safety_rate"] * r["num_episodes"])
            a["n"] += r["num_episodes"]
            a["nr"].append(r["normalized_return"])
    out = {}
    for name, pols in sorted(acc.items()):
        for pol, a in pols.items():
            p, lo, hi = boat.wilson(a["k"], a["n"])
            m, tlo, thi = boat.t_interval(a["nr"])
            out.setdefault(name, {})[pol] = {
                "seeds": len(a["nr"]), "safety": {"k": a["k"], "n": a["n"], "p": p, "wilson95": [lo, hi]},
                "normalized_return": {"mean": m, "t95": [tlo, thi], "per_seed": a["nr"]}}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--probe", help="upstream_probe.py or run_boat.py probe output")
    ap.add_argument("--extract", help="run_boat.py extract or upstream_probe.py --extract output (alone)")
    ap.add_argument("--ours", help="work folder of our runs (eval.json, maps.npz) for run_boat.py probe output")
    ap.add_argument("--viability")
    ap.add_argument("--out", required=True)
    ap.add_argument("--figure", help="PNG: the 500 starts, colored by the number of seeds that fail from them")
    ap.add_argument("--figure-setting", default="main")
    ap.add_argument("--figure-title", default="")
    args = ap.parse_args(argv)
    if args.extract:
        out = extract_summary(args.extract)
        with open(args.out, "w") as f:
            json.dump(out, f, indent=1)
        for name, pols in out.items():
            print(name, {k: (round(v["safety"]["p"], 3), round(v["normalized_return"]["mean"], 3)) for k, v in pols.items()})
        return 0
    if not (args.probe and args.viability):
        ap.error("--probe and --viability are required without --extract")
    with open(args.viability) as f:
        bad = set(json.load(f)["no_safe_plan_found_idx"])
    v0 = _v0_on_map(args.viability)
    rows = _rows(args.probe, args.ours)
    acc = {}
    for name, r in rows:
        a = acc.setdefault(name, {"seeds": 0, "k": {"random": 0, "eta0": 0}, "n": 0, "failed": 0,
                                  "failed_viable": 0, "failed_vs_safe": 0, "sign_agree": [], "fail_sets": [],
                                  "decisions": {}})
        for bd, dc in r["decisions"].items():
            tot = a["decisions"].setdefault(bd, {})
            for k, v in dc.items():
                if isinstance(v, int):
                    tot[k] = tot.get(k, 0) + v
        a["seeds"] += 1
        a["n"] += r["random"]["num_episodes"]
        for mode in ("random", "eta0"):
            a["k"][mode] += round(r[mode]["safety_rate"] * r[mode]["num_episodes"])
        u = r["random"]["unsafe_starts"]
        a["failed"] += len(u)
        a["failed_viable"] += sum(i not in bad for i in u)
        a["failed_vs_safe"] += int((r["v_s_starts"][u] >= 0).sum())
        a["sign_agree"].append(float(np.mean((r["v_s_grid"] >= 0) == (v0 >= 0))))
        a["fail_sets"].append(set(u))
    out = {}
    for name, a in sorted(acc.items()):
        o = {"seeds": a["seeds"], "episodes": a["n"]}
        for mode in ("random", "eta0"):
            p, lo, hi = boat.wilson(a["k"][mode], a["n"])
            o[f"safety_{mode}"] = {"k": a["k"][mode], "p": p, "wilson95": [lo, hi]}
        o["failed_episodes"] = a["failed"]
        o["failed_with_proven_safe_plan"] = a["failed_viable"]
        o["failed_where_v_s_says_safe"] = a["failed_vs_safe"]
        o["decision_check_eta0"] = a["decisions"]
        o["v_s_sign_agrees_with_grid_v0"] = a["sign_agree"]
        inter = set.intersection(*a["fail_sets"]) if a["fail_sets"] else set()
        o["starts_failed_by_every_seed"] = len(inter)
        o["starts_failed_by_any_seed"] = len(set.union(*a["fail_sets"])) if a["fail_sets"] else 0
        out[name] = o
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    if args.figure:
        _figure(acc[args.figure_setting]["fail_sets"], bad, args.viability, args.figure, args.figure_title)
    for name, o in out.items():
        print(name, f"safe {o['safety_random']['p']:.3f} eta0 {o['safety_eta0']['p']:.3f}",
              f"failed {o['failed_episodes']} viable {o['failed_with_proven_safe_plan']}",
              f"vs_safe {o['failed_where_v_s_says_safe']}",
              f"sign {np.mean(o['v_s_sign_agrees_with_grid_v0']):.3f}",
              f"every {o['starts_failed_by_every_seed']} any {o['starts_failed_by_any_seed']}",
              o["decision_check_eta0"].get("learned"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
