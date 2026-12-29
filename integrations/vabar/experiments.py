"""All experiments of the lesson. Writes results/vabar_results.json and the figures.

Run from the repository root (about 3 minutes on 6 processes):

    pixi run --frozen -e pora python -m integrations.vabar.experiments
    pixi run --frozen -e pora python -m integrations.vabar.experiments --only E1 E7

Each experiment has fixed seeds. E2 and the object counts of E7 read the files of
third_party/VABAR; without the submodule they are skipped and the old values stay.
E8 reads the results of slurms/vabar_routine.sh.
"""

import os

for _name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_name, "1")  # each process uses one thread: a login node is shared

import argparse
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from . import paper_data as paper
from . import upstream
from .feedback import failure_sources, improve, run_cell, summary
from .goal import first_hold, speed
from .sampler import LEVELS, TOOL_HALF, TRAY_HALF, corners, nearest_gap, sample_instance
from .scoring import counts_for, fisher_exact, spearman, wilson
from .taskdoc import hold_seconds
from .world import STAGES, Cell, Policy, diagnose_event, diagnose_record

HERE = Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
BLUE, ORANGE, GREEN, PINK, PURPLE, GRAY = "#3078db", "#bd601c", "#168874", "#c05192", "#7d6cc4", "#777777"
STAGE_COLORS = {"perception": BLUE, "grasp": ORANGE, "motion": GREEN, "jam": PINK, "several": GRAY}
WORKERS = 6


def _plt():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3, "figure.dpi": 110})
    return plt


def pool_map(fn, items):
    with ProcessPoolExecutor(max_workers=min(WORKERS, max(1, len(items)))) as pool:
        return list(pool.map(fn, items))


def draw_instance(ax, instance, title=""):
    half = np.array(TRAY_HALF)
    ax.add_patch(__import__("matplotlib").patches.Rectangle(-half, *(2 * half), fill=False, ec="k", lw=1.0))
    for tool in instance.tools:
        shape = corners(tool.xy, TOOL_HALF, tool.yaw)
        ax.fill(shape[:, 0], shape[:, 1], color=BLUE if tool.target else GRAY, alpha=0.85 if tool.target else 0.45, lw=0)
    ax.set_xlim(-0.2, 0.2)
    ax.set_ylim(-0.25, 0.25)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(title, fontsize=8)


# ------------------------------------------------------------------ E1: the sampler
def e1_sampler(plt):
    out = {}
    for level in (1, 2):
        first = [sample_instance(level, 0, e) for e in range(30)]
        again = [sample_instance(level, 0, e) for e in reversed(range(30))][::-1]
        other = [sample_instance(level, 1000, e) for e in range(30)]
        gaps = [g for inst in first for g in nearest_gap(inst) if np.isfinite(g)]
        spec = LEVELS[level]
        out[spec.name] = {
            "instances": 30,
            "targets_min": min(len(i.targets) for i in first), "targets_max": max(len(i.targets) for i in first),
            "targets_sum": sum(len(i.targets) for i in first),
            "distractors_sum": sum(len(i.tools) - len(i.targets) for i in first),
            "draws_per_tool": sum(i.draws for i in first) / sum(len(i.tools) for i in first),
            "nearest_gap_median_mm": 1e3 * float(np.median(gaps)),
            "nearest_gap_min_mm": 1e3 * float(np.min(gaps)),
            "same_seed_same_instances": sum(a.key() == b.key() for a, b in zip(first, again)),
            "other_seed_same_instances": sum(a.key() == b.key() for a, b in zip(first, other)),
            "first_key": first[0].key(),
            "bounds": {"clearance_mm": 1e3 * spec.clearance, "yaw_deg": float(np.degrees(spec.yaw)), "region": spec.region,
                       "count": list(spec.count), "distractors": list(spec.distractors)},
        }
    fig, axes = plt.subplots(2, 4, figsize=(8.2, 5.4))
    for row, level in enumerate((1, 2)):
        for col in range(4):
            inst = sample_instance(level, 0, col)
            draw_instance(axes[row, col], inst, f"{inst.level}, episode {col}: {len(inst.targets)} tools")
    fig.suptitle("The same sampler with two sets of bounds. Blue: tools to move. Gray: tools to leave.", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIGURES / "01_levels.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ E2: the frozen instances of upstream
def e2_upstream(plt):
    if not upstream.available():
        return None
    cells = {}
    surplus = 0
    heads = Counter()
    for key in upstream.cells():
        docs = upstream.documents(key)
        surplus += sum(d.surplus_parens > 0 for d in docs)
        for d in docs:
            for leaf in d.subgoals:
                if isinstance(leaf, list) and leaf:
                    heads[leaf[1][0] if leaf[0] in (">=", "<=", ">", "<") and isinstance(leaf[1], list) else str(leaf[0])] += 1
        cells[key] = {
            "instances": len(docs),
            "objects_min": min(len(d.objects) for d in docs), "objects_max": max(len(d.objects) for d in docs),
            "objects_sum": sum(len(d.objects) for d in docs),
            "groups_sum": sum(len(d.groups) for d in docs),
            "leaves_sum": sum(len(d.subgoals) for d in docs),
            "hold_s": max(hold_seconds(d.goal) for d in docs), "with_routine": sum(bool(d.routine) for d in docs),
            "max_steps": docs[0].max_steps, "reward": docs[0].reward.split(" ")[0].strip("()"),
            "with_drawn_poses": sum(bool(d.layout) for d in docs),
        }
    all_docs = [p for p in upstream.ROOT.rglob("*.task") if ".venv" not in p.parts]
    from .taskdoc import TaskDoc

    parsed = [TaskDoc.from_file(p) for p in all_docs]
    hanging = {}
    scatter = {}
    for label, level in (("L1", "easy"), ("L2", "medium")):
        rows = upstream.tool_hanging_rows(level)
        per_object, yaw, active = {}, {}, []
        for row in rows:
            xforms = row["overrides"].get("object_xforms", {})
            on_bench = {n: x for n, x in xforms.items() if abs(x[0]) < 1.0 and abs(x[1]) < 1.0}
            active.append(sum(n.startswith("distractor_") for n in on_bench))
            for name, x in on_bench.items():
                if name.startswith("distractor_"):
                    continue
                per_object.setdefault((row["name"], name), []).append(x[:2])
                # rotation about z from the quaternion (x, y, z, w), for each object against its own draws
                yaw.setdefault((row["name"], name), []).append(2.0 * np.degrees(np.arctan2(x[5], x[6])))
        ranges = [np.ptp(np.array(v), axis=0) for v in per_object.values() if len(v) > 1]
        centered = np.concatenate([np.array(v) - (np.max(v, axis=0) + np.min(v, axis=0)) / 2 for v in per_object.values()])
        scatter[label] = centered
        hanging[label] = {
            "instances": len(rows), "seeds_distinct": len({r["seed"] for r in rows}),
            "objects_with_drawn_pose": len(per_object),
            "largest_range_x_m": float(max(r[0] for r in ranges)), "largest_range_y_m": float(max(r[1] for r in ranges)),
            "largest_yaw_span_deg": float(max(np.ptp(np.unwrap(np.radians(v))) for v in yaw.values()) * 180 / np.pi),
            "distractors_min": int(min(active)), "distractors_max": int(max(active)),
            "moved_fixtures": sum(bool(r["overrides"].get("static_xforms")) for r in rows),
        }
    fig, ax = plt.subplots(figsize=(4.6, 4.4))
    for label, color, bound in (("L2", ORANGE, 0.05), ("L1", BLUE, 0.02)):
        pts = scatter[label]
        ax.scatter(1e3 * pts[:, 0], 1e3 * pts[:, 1], s=7, color=color, alpha=0.6, label=f"{label}: {len(pts)} drawn poses")
        ax.add_patch(__import__("matplotlib").patches.Rectangle((-1e3 * bound, -1e3 * bound), 2e3 * bound, 2e3 * bound,
                                                             fill=False, ec=color, lw=1.2, ls="--"))
    ax.set_aspect("equal")
    ax.set_xlabel("offset in x (mm)")
    ax.set_ylabel("offset in y (mm)")
    ax.set_title("Upstream draws of tool hanging, 100 frozen instances\nfor each level. Dashed: the bounds in the sampler code.", fontsize=8)
    ax.legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(FIGURES / "02_upstream_draws.png")
    plt.close(fig)
    return {
        "upstream_commit": upstream_commit(), "cells": cells, "documents": len(all_docs),
        "documents_read": len(parsed), "documents_with_surplus_paren": sum(d.surplus_parens > 0 for d in parsed),
        "cell_documents_with_surplus_paren": surplus, "leaf_heads": dict(heads.most_common()),
        "tool_hanging": hanging,
    }


def upstream_commit():
    import subprocess

    try:
        return subprocess.run(["git", "-C", str(upstream.ROOT), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# ------------------------------------------------------------------ E3: the unit of a trial, and the spread of one cell
def _one_run(args):
    level, run_seed, policy = args
    s = summary(run_cell(policy, level, 0, 30, run_seed=run_seed))
    return (s["objects_done"], s["objects"], s["instances_solved"], s["cycle_s"])


def e3_units(plt, runs=60):
    out = {}
    hist = {}
    for level in (1, 2):
        rows = pool_map(_one_run, [(level, r, Policy()) for r in range(runs)])
        done = np.array([r[0] for r in rows])
        solved = np.array([r[2] for r in rows])
        objects = rows[0][1]
        first = rows[0]
        hist[level] = (done / objects, solved / 30)
        out[LEVELS[level].name] = {
            "runs": runs, "instances": 30, "objects": objects,
            "first_run": {"objects_done": int(first[0]), "object_rate": first[0] / objects,
                          "object_interval": list(wilson(first[0], objects)), "solved": int(first[2]),
                          "instance_rate": first[2] / 30, "instance_interval": list(wilson(first[2], 30)),
                          "cycle_s": first[3]},
            "object_rate_mean": float(done.mean() / objects), "object_rate_min": float(done.min() / objects),
            "object_rate_max": float(done.max() / objects), "object_rate_std": float(done.std() / objects),
            "solved_mean": float(solved.mean()), "solved_min": int(solved.min()), "solved_max": int(solved.max()),
            "solved_std": float(solved.std()),
            "binomial_std_of_solved": float(np.sqrt(30 * solved.mean() / 30 * (1 - solved.mean() / 30))),
        }
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)
    for ax, level in zip(axes, (1, 2)):
        obj, inst = hist[level]
        bins = np.linspace(0, 1, 31)
        ax.hist(inst, bins=bins, color=ORANGE, alpha=0.8, label="whole instances solved")
        ax.hist(obj, bins=bins, color=BLUE, alpha=0.8, label="tools in the box")
        ax.set_title(f"{LEVELS[level].name}: {runs} runs of the same 30 instances", fontsize=8)
        ax.set_xlabel("success rate of one run")
    axes[0].set_ylabel("runs")
    axes[0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIGURES / "03_units.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ E4: where a failure starts
def _attribution(args):
    level, seed = args
    cell = Cell()
    episodes = run_cell(Policy(), level, seed, 300, cell, run_seed=seed, with_truth=True)
    pairs = Counter()
    for episode in episodes:
        for step, cause in zip(episode["steps"], episode["causes"]):
            if cause and cause != "not_attempted":
                pairs[(cause, diagnose_event(step, cell), diagnose_record(step, cell))] += 1
    return level, dict(pairs), summary(episodes)["object_rate"]


def e4_attribution(plt, seeds=(11, 12, 13)):
    rows = pool_map(_attribution, [(level, seed) for level in (1, 2) for seed in seeds])
    out = {}
    for level in (1, 2):
        mine = [r for r in rows if r[0] == level]
        pairs = Counter()
        for _, p, _ in mine:
            pairs.update(p)
        total = sum(pairs.values())
        truth, event, record = Counter(), Counter(), Counter()
        for (t, e, r), n in pairs.items():
            truth[t] += n
            event[e] += n
            record[r] += n
        per_seed = []
        for _, p, _ in mine:
            n = sum(p.values())
            per_seed.append((sum(v for (t, e, r), v in p.items() if e == t) / n, sum(v for (t, e, r), v in p.items() if r == t) / n))
        out[LEVELS[level].name] = {
            "seeds": list(seeds), "instances_per_seed": 300, "failed_attempts": total,
            "true_source": {k: truth.get(k, 0) for k in STAGES + ("several",)},
            "by_error_message": {k: event.get(k, 0) for k in STAGES},
            "by_record": {k: record.get(k, 0) for k in STAGES},
            "error_message_right": sum(n for (t, e, r), n in pairs.items() if e == t) / total,
            "record_right": sum(n for (t, e, r), n in pairs.items() if r == t) / total,
            "error_message_right_per_seed": [a for a, _ in per_seed], "record_right_per_seed": [b for _, b in per_seed],
            "perception_found_by_error_message": sum(n for (t, e, r), n in pairs.items() if t == "perception" and e == t) / max(1, truth["perception"]),
            "perception_found_by_record": sum(n for (t, e, r), n in pairs.items() if t == "perception" and r == t) / max(1, truth["perception"]),
            "object_rate": float(np.mean([r[2] for r in mine])),
        }
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), sharey=True)
    for ax, name in zip(axes, ("L1", "L2")):
        data = out[name]
        labels = ("true source\n(replay)", "error message", "record with\nprivileged state")
        sources = (data["true_source"], data["by_error_message"], data["by_record"])
        bottom = np.zeros(3)
        for stage in STAGES + ("several",):
            values = np.array([s.get(stage, 0) for s in sources], dtype=float) / data["failed_attempts"] * 100
            ax.bar(labels, values, bottom=bottom, color=STAGE_COLORS[stage], label=stage)
            bottom += values
        ax.set_title(f"{name}: {data['failed_attempts']} failed attempts", fontsize=8)
        ax.tick_params(axis="x", labelsize=7)
    axes[0].set_ylabel("share of the failures (%)")
    axes[1].legend(fontsize=7, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    fig.savefig(FIGURES / "04_attribution.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ E5: the feedback loop
# A second workcell for E5: the camera mixes near tools often and the gripper is narrow.
# Then most failures start in the look, but the program reports them as failed grasps.
HIDDEN_SOURCE = {"confusion": 0.80, "occlusion_range": 0.045, "jaw_half": (0.010, 0.020)}


def _loop(args):
    editor, seed, editor_seed, overrides = args
    cell = Cell(**overrides)
    return editor, seed, editor_seed, improve(editor, 2, rounds=2, dev_seed=1000 + seed, test_seed=2000 + seed,
                                              cell=cell, editor_seed=editor_seed)


def _editors(rows):
    out = {}
    for editor in ("record", "event", "blind"):
        mine = [r[3] for r in rows if r[0] == editor]
        per_round = []
        for r in range(3):
            obj = [m[r]["object_rate"] for m in mine]
            inst = [m[r]["instance_rate"] for m in mine]
            cyc = [m[r]["cycle_s"] for m in mine if m[r]["cycle_s"] is not None]
            per_round.append({"object_rate_mean": float(np.mean(obj)), "object_rate_min": float(np.min(obj)),
                              "object_rate_max": float(np.max(obj)), "instance_rate_mean": float(np.mean(inst)),
                              "cycle_s_mean": float(np.mean(cyc)) if cyc else None, "runs": len(mine)})
        edits = Counter(tuple(m[r]["edit"].split(":")[0] for r in range(2)) for m in mine)
        final = Counter(m[2]["policy"] for m in mine)
        gain = [m[2]["object_rate"] - m[0]["object_rate"] for m in mine]
        out[editor] = {
            "rounds": per_round, "edit_sequences": {" then ".join(k): v for k, v in edits.most_common()},
            "final_programs": dict(final.most_common()), "gain_mean": float(np.mean(gain)),
            "gain_min": float(np.min(gain)), "gain_max": float(np.max(gain)),
        }
    return out


def e5_feedback(plt, seeds=tuple(range(6))):
    def jobs(overrides):
        return [(editor, s, 0, overrides) for editor in ("record", "event") for s in seeds] + \
               [("blind", s, k, overrides) for s in seeds for k in range(3)]

    rows = pool_map(_loop, jobs({}))
    hidden = pool_map(_loop, jobs(HIDDEN_SOURCE))
    out = {"level": "L2", "rounds": 2, "instances": 30, "seeds": list(seeds), "blind_editor_seeds": 3,
           "editors": _editors(rows),
           "hidden_source": {"constants": {k: list(v) if isinstance(v, tuple) else v for k, v in HIDDEN_SOURCE.items()},
                             "editors": _editors(hidden)}}
    out["example_record_seed0"] = next(r[3] for r in rows if r[0] == "record" and r[1] == 0)
    fig, axes = plt.subplots(1, 2, figsize=(9.6, 2.9), sharey=True)
    panels = (("base workcell", out["editors"]), ("workcell with a hidden source", out["hidden_source"]["editors"]))
    labels = (("blind", "blind: reads nothing"), ("event", "event: reads the error message"), ("record", "record: reads the full record"))
    for ax, (title, editors) in zip(axes, panels):
        for y, (editor, label) in enumerate(labels):
            r = editors[editor]["rounds"]
            a, b = 100 * r[0]["object_rate_mean"], 100 * r[2]["object_rate_mean"]
            ax.plot([100 * r[2]["object_rate_min"], 100 * r[2]["object_rate_max"]], [y, y], color=BLUE, lw=5, alpha=0.25)
            ax.plot([a, b], [y, y], color=GRAY, lw=1.5)
            ax.scatter([a], [y], s=28, facecolors="none", edgecolors="k", zorder=3)
            ax.scatter([100 * r[1]["object_rate_mean"]], [y], s=22, color=GRAY, zorder=3)
            ax.scatter([b], [y], s=70, color=BLUE, zorder=3)
            ax.text(100 * r[2]["object_rate_max"] + 1.5, y, f"{b:.0f}", va="center", fontsize=8)
            ax.text(31, y + 0.28, label, fontsize=7.5)
        ax.set_yticks([])
        ax.set_ylim(-0.6, 2.7)
        ax.set_xlim(30, 90)
        ax.set_title(title, fontsize=9)
    fig.supxlabel("tools in the box on instances that no edit has seen (%)\n"
                  "ring: before feedback, gray: after one edit, blue: after two edits, band: least to largest run", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "05_feedback.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ E6: the jam and the two units
def _jam_run(args):
    unjam, run_seed = args
    policy = Policy(looks=3, check_clearance=True, regrasp=1, slow_place=True, unjam=unjam)
    episodes = run_cell(policy, 2, 0, 30, run_seed=run_seed)
    s = summary(episodes)
    blocked = sum(e["aborted"] for e in episodes)
    return unjam, s["instances_solved"], s["objects_done"], s["objects"], blocked


def e6_jam(plt, runs=20):
    rows = pool_map(_jam_run, [(unjam, r) for unjam in (False, True) for r in range(runs)])
    out = {"level": "L2", "instances": 30, "runs": runs}
    for unjam in (False, True):
        mine = [r for r in rows if r[0] == unjam]
        objects = mine[0][3]
        out["with_unjam" if unjam else "without_unjam"] = {
            "objects": objects, "solved_mean": float(np.mean([r[1] for r in mine])),
            "solved_min": int(min(r[1] for r in mine)), "solved_max": int(max(r[1] for r in mine)),
            "posted_mean": float(np.mean([r[2] for r in mine])), "posted_rate_mean": float(np.mean([r[2] for r in mine]) / objects),
            "instance_rate_mean": float(np.mean([r[1] for r in mine]) / 30),
            "stopped_by_a_jam_mean": float(np.mean([r[4] for r in mine])),
        }
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 2.9), sharey=True)
    ours = [out["without_unjam"], out["with_unjam"]]
    x = np.arange(2)
    axes[0].bar(x - 0.18, [100 * o["instance_rate_mean"] for o in ours], 0.36, color=ORANGE, label="whole trays solved")
    axes[0].bar(x + 0.18, [100 * o["posted_rate_mean"] for o in ours], 0.36, color=BLUE, label="tools in the box")
    axes[0].set_xticks(x, ["no push", "with one push"])
    axes[0].set_title(f"Our model: mean of {runs} runs, 30 trays", fontsize=8)
    axes[0].set_ylabel("success (%)")
    axes[0].legend(fontsize=7, loc="upper left")
    names = list(paper.SWEEPS)
    x = np.arange(len(names))
    axes[1].bar(x - 0.18, [100 * paper.SWEEPS[n]["solved"] / paper.SWEEP_TRIALS for n in names], 0.36, color=ORANGE)
    axes[1].bar(x + 0.18, [paper.SWEEPS[n]["posted_percent"] for n in names], 0.36, color=BLUE)
    axes[1].set_xticks(x, names)
    axes[1].set_title("Project page, case study: 30 trays, 176 syringes", fontsize=8)
    for ax in axes:
        ax.set_ylim(0, 100)
    fig.tight_layout()
    fig.savefig(FIGURES / "06_jam.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ E7: the claims of the paper and of the page
def e7_claims(plt, e2):
    newton = ("human_newton", "claude_code", "gap")
    t = paper.TABLE_RESULTS
    n = paper.INSTANCES

    def count(system, cell):
        found = counts_for(t[system][cell][0], n)
        return found[0] if found else None

    pairs = {}
    for name, a, b in (("gap_over_claude_code", "gap", "claude_code"), ("human_over_gap", "human_newton", "gap")):
        higher = [c for c in paper.CELLS if t[a][c][0] > t[b][c][0]]
        equal = [c for c in paper.CELLS if t[a][c][0] == t[b][c][0]]
        tests = {}
        for c in paper.CELLS:
            ka, kb = count(a, c), count(b, c)
            if ka is not None and kb is not None:
                tests[c] = fisher_exact(ka, n, kb, n)
        pairs[name] = {"higher": len(higher), "equal": equal, "cells": len(paper.CELLS),
                       "cells_with_whole_counts": len(tests), "p_below_0.05": sorted(c for c, p in tests.items() if p < 0.05),
                       "p_values": tests}
    drop = {s: {"lower_at_L2": 0, "equal": 0, "higher_at_L2": 0} for s in newton}
    for s in newton:
        for c in paper.CELLS[::2]:
            a, b = t[s][c][0], t[s][c.replace("L1", "L2")][0]
            drop[s]["lower_at_L2" if b < a else "equal" if b == a else "higher_at_L2"] += 1
    rows = {c: v for c, v in paper.TABLE_FAILURES.items() if v}
    motion_largest = [c for c, v in rows.items() if v[2] > max(v[0], v[1])]
    motion_tied = [c for c, v in rows.items() if v[2] == max(v[0], v[1]) and v[2] == max(v)]
    sums = {c: round(sum(v), 1) for c, v in rows.items()}

    units = None
    if e2:
        units = {}
        for s in newton:
            for c in paper.CELLS:
                rate = t[s][c][0]
                groups = e2["cells"][c]["groups_sum"]
                by_instance = counts_for(rate, n)
                by_object = counts_for(rate, groups)
                units[f"{s} {c}"] = {
                    "rate": rate, "objects": groups, "instances_k": by_instance, "objects_k": by_object,
                    "whole_percent_instances_k": counts_for(rate, n, 0), "whole_percent_objects_k": counts_for(rate, groups, 0),
                }
        def fit(v):
            if v["instances_k"] and v["objects_k"]:
                return "both"
            return "instances" if v["instances_k"] else "objects" if v["objects_k"] else "neither"

        units = {"rows": units, "fits": dict(Counter(fit(v) for v in units.values())),
                 "only_objects": sorted(k for k, v in units.items() if fit(v) == "objects"),
                 "neither": sorted(k for k, v in units.items() if fit(v) == "neither")}

    overall = paper.FIGURE3["overall"]
    names = list(overall)
    start, end = [overall[m][0] for m in names], [overall[m][1] for m in names]
    close = [m for m in names if 43 <= overall[m][0] <= 45]
    per_task = {}
    for task, table in paper.FIGURE3.items():
        gains = [b - a for a, b in table.values()]
        per_task[task] = {"no_gain": sum(g == 0 for g in gains), "largest_gain": max(gains), "models": len(gains),
                          "above_human_after": sum(b > paper.FIGURE3_HUMAN[task] for _, b in table.values())}
    outside = [c for c in paper.CELLS
               if not paper.RELEASE_RANGE[c][0] <= round(t["human_newton"][c][0]) <= paper.RELEASE_RANGE[c][1]]
    sweeps = {k: {"solved_percent": 100 * v["solved"] / paper.SWEEP_TRIALS, "posted_percent": v["posted_percent"],
                  "posted_percent_from_counts": None if v["posted"] is None else 100 * v["posted"] / paper.SWEEP_SYRINGES}
              for k, v in paper.SWEEPS.items()}
    out = {
        "pairs": pairs, "level_drop": drop,
        "failure_table": {"rows": len(rows), "motion_largest": motion_largest, "motion_tied_for_largest": motion_tied, "row_sums": sums},
        "units": units,
        "figure3": {
            "models": len(names), "start_min": min(start), "start_max": max(start), "end_min": min(end), "end_max": max(end),
            "close_start": {m: list(overall[m]) for m in close},
            "close_start_spread_before": max(overall[m][0] for m in close) - min(overall[m][0] for m in close),
            "close_start_spread_after": max(overall[m][1] for m in close) - min(overall[m][1] for m in close),
            "spearman_start_end": spearman(start, end),
            "spearman_start_gain": spearman(start, [b - a for a, b in zip(start, end)]),
            "mean_gain": float(np.mean([b - a for a, b in zip(start, end)])),
            "per_task": per_task,
        },
        "release_vs_paper": {"paper_outside_release_range": outside, "cells": len(paper.CELLS)},
        "sweeps": sweeps,
        "wilson_half_width_at_30": {str(k): 100 * (wilson(k, 30)[1] - wilson(k, 30)[0]) / 2 for k in (3, 8, 14, 15, 26, 30)},
    }
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(paper.CELLS))[::-1]
    for system, color, label, dy in (("human_newton", GREEN, "graph by a person", 0.22), ("gap", BLUE, "graph by the model", 0.0),
                                     ("claude_code", GRAY, "coding agent, no skills", -0.22)):
        for yi, c in zip(y, paper.CELLS):
            k = count(system, c)
            rate = t[system][c][0]
            lo, hi = wilson(k if k is not None else round(rate * n / 100), n)
            ax.plot([100 * lo, 100 * hi], [yi + dy, yi + dy], color=color, lw=2.2, alpha=0.75)
            ax.scatter([rate], [yi + dy], color=color, s=14, zorder=3, label=label if c == paper.CELLS[0] else None)
    ax.set_yticks(y, [c.replace("_", " ") for c in paper.CELLS], fontsize=7)
    ax.set_xlabel("success rate (%) of the paper table, with our 95 % interval for 30 trials")
    ax.legend(fontsize=7, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "07_paper_intervals.png")
    plt.close(fig)
    return out


# ------------------------------------------------------------------ E8: the upstream code on our cluster
def e8_upstream_run(plt):
    path = RESULTS / "upstream_episode.json"
    if not path.exists():
        return None
    e = json.loads(path.read_text())
    t = np.array(e["t"])
    tool = np.array(e["tool_xyz"])
    hands = np.minimum(np.linalg.norm(np.array(e["left_hand_xyz"]) - tool, axis=1),
                       np.linalg.norm(np.array(e["right_hand_xyz"]) - tool, axis=1))
    v = speed(t, tool)
    from .taskdoc import TaskDoc

    limits = {"speed": 0.15, "hands": 0.21, "hold": 1.0, "from_document": False}
    if upstream.available():
        doc = TaskDoc.from_file(upstream.ROOT / "tasks" / "tool_hanging" / "wrenches_level1.task")
        leaves = {leaf[1][0]: float(leaf[2]) for leaf in doc.subgoals if leaf[0] in (">=", "<=", ">", "<")}
        from .taskdoc import hold_seconds

        limits = {"speed": leaves["speed"], "hands": leaves["hands-clear"], "hold": hold_seconds(doc.goal), "from_document": True}
    ok = (v <= limits["speed"]) & (hands > limits["hands"]) & (np.array(e["reward_t"]) >= 0.999)
    ours = first_hold(t, (v <= limits["speed"]) & (hands > limits["hands"]) & (np.arange(len(t)) > np.argmax(np.array(e["left_gripper_command"]) > 0.5)), limits["hold"])
    success = np.array(e["success_t"])
    theirs = float(t[success.argmax()]) if success.any() else None
    out = {
        "task": e["task"], "episode": e["episode"], "job": e.get("job"), "steps": e["steps"], "sim_s": e["sim_s"], "wall_s": e["wall_s"],
        "limits": limits, "upstream_success_time_s": theirs, "our_hold_time_s": ours, "upstream_held_s": e["metrics"].get("held_s"),
        "reward_levels": sorted(set(np.round(e["reward_t"], 2).tolist())),
        "all_four_true_from_s": float(t[np.argmax(ok)]) if ok.any() else None,
        "final_values": {k: e["metrics"].get(k) for k in ("goal.0.1.force", "goal.0.2.speed", "goal.0.3.distance")},
        "sample_period_s": float(np.median(np.diff(t))),
    }
    fig, axes = plt.subplots(4, 1, figsize=(7.2, 6.2), sharex=True)
    axes[0].plot(t, tool[:, 2], color=BLUE)
    axes[0].set_ylabel("tool height (m)")
    axes[1].plot(t, v, color=ORANGE)
    axes[1].axhline(limits["speed"], color="k", ls="--", lw=0.8)
    axes[1].set_ylabel("tool speed (m/s)")
    axes[1].set_ylim(0, 0.4)
    axes[2].plot(t, hands, color=GREEN)
    axes[2].axhline(limits["hands"], color="k", ls="--", lw=0.8)
    axes[2].set_ylabel("nearest hand (m)")
    axes[3].step(t, e["reward_t"], color=PURPLE, where="post")
    axes[3].set_ylabel("reward (fraction)")
    axes[3].set_xlabel("simulated time (s)")
    if ours is not None:
        for ax in axes:
            ax.axvspan(ours - limits["hold"], ours, color=PINK, alpha=0.18)
    axes[0].set_title(f"One upstream episode on our cluster: {e['task']}, episode {e['episode']}. Shaded: the hold of "
                      f"{limits['hold']:.0f} s before success.", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "08_upstream_episode.png")
    plt.close(fig)
    return out


EXPERIMENTS = ("E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--only", nargs="*", default=EXPERIMENTS, help="experiments to run, for example E1 E7")
    args = parser.parse_args(argv)
    plt = _plt()
    RESULTS.mkdir(exist_ok=True)
    FIGURES.mkdir(exist_ok=True)
    target = RESULTS / "vabar_results.json"
    results = json.loads(target.read_text()) if target.exists() else {}
    functions = {"E1": e1_sampler, "E2": e2_upstream, "E3": e3_units, "E4": e4_attribution, "E5": e5_feedback,
                 "E6": e6_jam, "E8": e8_upstream_run}
    seconds = results.get("seconds", {})
    for name in EXPERIMENTS:
        if name not in args.only:
            continue
        t0 = time.time()
        value = e7_claims(plt, results.get("E2")) if name == "E7" else functions[name](plt)
        if value is None:
            print(f"{name}: skipped (its input is missing)")
            continue
        results[name] = value
        seconds[name] = round(time.time() - t0, 1)
        print(f"{name}: done in {seconds[name]} s")
    results["seconds"] = seconds
    results["cell_constants"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in vars(Cell()).items()}
    target.write_text(json.dumps(results, indent=1) + "\n")
    print(f"wrote {target.relative_to(upstream.REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
