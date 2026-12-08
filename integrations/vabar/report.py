"""Tables of the lesson README, built from the results files.

Run from the repository root:

    pixi run --frozen -e pora python -m integrations.vabar.report            # print each table
    pixi run --frozen -e pora python -m integrations.vabar.report --write    # put them into README.md

The README holds each table between the lines <!-- begin:NAME --> and <!-- end:NAME -->.
A test compares the two, so a number in a table of the README is a number of a results file.
"""

import argparse
import json
import re
from pathlib import Path

from . import paper_data

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
README = HERE / "README.md"
RUN_FILES = ("upstream_routine", "upstream_routine_repeat", "upstream_routine_one_worker", "upstream_routine_other_cells",
             "upstream_routine_more")


def load(name):
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def pct(x, digits=1):
    return "-" if x is None else f"{100 * x:.{digits}f} %"


def span(pair):
    return "-" if not pair else f"{100 * pair[0]:.1f} to {100 * pair[1]:.1f} %"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(lines + ["| " + " | ".join(str(c) for c in row) + " |" for row in rows])


def sampler(r):
    rows = []
    for level, v in r["E1"].items():
        b = v["bounds"]
        rows.append([level, f"{v['targets_min']} to {v['targets_max']}" if v["targets_min"] != v["targets_max"] else v["targets_min"],
                     f"{b['distractors'][0]} to {b['distractors'][1]}" if b["distractors"][1] else 0,
                     f"{b['clearance_mm']:.0f} mm", f"{b['yaw_deg']:.0f} deg", f"{v['draws_per_tool']:.2f}",
                     f"{v['nearest_gap_median_mm']:.1f} mm", f"{v['nearest_gap_min_mm']:.1f} mm"])
    return table(["Level", "Tools to move", "Tools to leave", "Clearance", "Largest turn", "Draws for each tool",
                  "Median gap to the nearest tool", "Least gap"], rows)


def cells(r):
    rows = [[f"`{key}`", v["objects_sum"], v["groups_sum"], v["leaves_sum"], f"{v['hold_s']:.1f} s" if v["hold_s"] else "none",
             f"`{v['reward']}`" if v["reward"] else "none", f"{v['with_routine']} of {v['instances']}"]
            for key, v in r["E2"]["cells"].items()]
    return table(["Cell", "Objects", "Sub-goals", "Leaves", "Hold", "Reward", "Documents with a routine"], rows)


def frozen(r):
    rows = [[level, v["instances"], f"{v['largest_range_x_m'] * 1000:.1f} mm", f"{v['largest_range_y_m'] * 1000:.1f} mm",
             f"{v['largest_yaw_span_deg']:.1f} deg", f"{v['distractors_min']} to {v['distractors_max']}" if v["distractors_max"] else 0,
             v["moved_fixtures"]] for level, v in r["E2"]["tool_hanging"].items()]
    return table(["Level", "Frozen draws", "Largest range in x", "Largest range in y", "Largest range of the turn",
                  "Tools to leave", "Draws with moved hooks"], rows)


def units(r):
    rows = []
    for level, v in r["E3"].items():
        f = v["first_run"]
        rows.append([level, "object", v["objects"], f"{f['objects_done']} ({pct(f['object_rate'])})", span(f["object_interval"]),
                     f"{pct(v['object_rate_mean'])} ({pct(v['object_rate_min'])} to {pct(v['object_rate_max'])})"])
        rows.append([level, "instance", v["instances"], f"{f['solved']} ({pct(f['instance_rate'])})", span(f["instance_interval"]),
                     f"{v['solved_mean']:.1f} solved ({v['solved_min']} to {v['solved_max']})"])
    return table(["Level", "Unit of a trial", "Trials", "Successes in the first run", "95 % interval",
                  f"{r['E3']['L2']['runs']} runs: mean (least to largest)"], rows)


def attribution(r):
    rows = []
    for level, v in r["E4"].items():
        t = v["true_source"]
        rows.append([level, v["failed_attempts"], " / ".join(str(t[k]) for k in ("perception", "grasp", "motion", "jam", "several")),
                     pct(v["error_message_right"]), pct(v["record_right"]),
                     f"{pct(v['perception_found_by_error_message'], 0)} / {pct(v['perception_found_by_record'])}"])
    return table(["Level", "Failed attempts", "True source: perception / grasp / motion / jam / several",
                  "Error message right", "Record right", "Perception failures found: message / record"], rows)


def loop(r):
    rows = []
    for name, editors in (("base", r["E5"]["editors"]), ("hidden source", r["E5"]["hidden_source"]["editors"])):
        for editor, v in editors.items():
            a, b, c = v["rounds"]
            edits = "; ".join(f"{k} ({n})" for k, n in list(v["edit_sequences"].items())[:2])
            rows.append([name, editor, c["runs"], pct(a["object_rate_mean"]), pct(b["object_rate_mean"]),
                         f"{pct(c['object_rate_mean'])} ({pct(c['object_rate_min'])} to {pct(c['object_rate_max'])})",
                         f"{pct(a['instance_rate_mean'])} to {pct(c['instance_rate_mean'])}",
                         f"{a['cycle_s_mean']:.1f} s to {c['cycle_s_mean']:.1f} s", edits])
    return table(["Workcell", "Editor", "Runs", "Tools in the box at the start", "After 1 edit", "After 2 edits (least to largest)",
                  "Instances solved", "Cycle time", "Most frequent edits (runs)"], rows)


def jam(r):
    e6, rows = r["E6"], []
    for label, key in (("ours, no push", "without_unjam"), ("ours, one push", "with_unjam")):
        v = e6[key]
        rows.append([label, f"{v['solved_mean']:.2f} ({v['solved_min']} to {v['solved_max']})", pct(v["posted_rate_mean"]),
                     f"{v['stopped_by_a_jam_mean']:.1f}"])
    for key, v in paper_data.SWEEPS.items():
        posted = f"{v['posted']} of {paper_data.SWEEP_SYRINGES} ({v['posted_percent']} %)" if v["posted"] else f"{v['posted_percent']} %"
        rows.append([f"page, sweep `{key}`: {v['change']}", v["solved"], posted, "not given"])
    return table(["Program", f"Trays solved of {e6['instances']}", "Items in the box", "Trays stopped by a jam"], rows)


def claims(r):
    e7 = r["E7"]
    gap, human, drop, fail, u, f3 = (e7["pairs"]["gap_over_claude_code"], e7["pairs"]["human_over_gap"], e7["level_drop"],
                                     e7["failure_table"], e7["units"], e7["figure3"])
    fits, near = u["fits"], f3["close_start"]
    rows = [
        ["GaP is above Claude Code in 11 of 12 cells", "paper VIII, Table II",
         f"higher in {gap['higher']} of {gap['cells']}, equal in `{gap['equal'][0]}`", "holds"],
        ["the same comparison, one cell at a time", "our test, Table II",
         f"Fisher p < 0.05 in {len(gap['p_below_0.05'])} of the {gap['cells_with_whole_counts']} cells with whole counts",
         f"{gap['cells_with_whole_counts'] - len(gap['p_below_0.05'])} cells do not separate the two systems"],
        ["the graph of a person is above GaP", "paper Table II",
         f"higher in {human['higher']} of {human['cells']}; p < 0.05 in {len(human['p_below_0.05'])} of the "
         f"{human['cells_with_whole_counts']} cells with whole counts", "holds as an order"],
        ["success falls when the level rises", "paper VII-D, Table II",
         f"lower at L2: person {drop['human_newton']['lower_at_L2']} of 6 tasks, GaP {drop['gap']['lower_at_L2']}, "
         f"Claude Code {drop['claude_code']['lower_at_L2']} (equal in {drop['claude_code']['equal']})", "holds; no rate rises"],
        ["most errors are due to motion planning", "paper VIII (b), Table III",
         f"motion is the largest source in {len(fail['motion_largest'])} of {fail['rows']} rows, tied in "
         f"{len(fail['motion_tied_for_largest'])}", "holds for the count of rows"],
        ["one object is one trial for sorting and hanging", "paper VII-B",
         f"of {sum(fits.values())} printed rates: {fits['both']} fit both units, {fits['instances']} only instances, "
         f"{fits['objects']} only objects, {fits['neither']} no whole count", "the unit is not the same in each column"],
        ["models that start equal end 30 points apart", "page, chart of the feedback rounds",
         f"{len(near)} models start within {f3['close_start_spread_before']} points and end {f3['close_start_spread_after']} points apart",
         f"the chart gives {f3['close_start_spread_after']}, not 30"],
        ["the start does not tell the gain", "page, the same chart",
         f"rank correlation of start and end {f3['spearman_start_end']:.2f}, of start and gain {f3['spearman_start_gain']:.2f}; "
         f"mean gain {f3['mean_gain']:.1f} points", "holds for the gain"],
        ["rates come from 30 instances", "paper VII-B",
         f"the 95 % interval at 14 of 30 is about +/- {e7['wilson_half_width_at_30']['14']:.1f} points", "close rates do not separate"],
        ["the release repeats the paper", "upstream `docs/benchmark.md`",
         f"the rate of the paper is outside the range of the release in {len(e7['release_vs_paper']['paper_outside_release_range'])} "
         f"of {e7['release_vs_paper']['cells']} cells", "upstream states this itself"],
    ]
    return table(["Statement", "Where", "What the published numbers give", "Verdict"], rows)


def verify(r):
    run = load("upstream_routine")
    if run is None:
        return "No results of `slurms/vabar_routine.sh` in `results/`."
    v = list(run["verify"].values())
    largest = max((x["largest_difference"] or 0.0) for x in v)
    return table(["Cells", "Instances", "Instances with recorded poses", "Equal after a new draw", "Different", "Largest difference",
                  "Job"],
                 [[len(v), sum(x["instances"] for x in v), sum(x["compared"] for x in v), sum(x["matched"] for x in v),
                   sum(x["bad"] for x in v), f"{largest:.1e} m", run["job"]]])


def routine(r):
    rows = []
    for name in RUN_FILES:
        run = load(name)
        for cell, v in (run or {}).get("routine", {}).items():
            errors = sum(e["close_kind"] == "error" for e in v["episodes"])
            cycle = f"{v['median_cycle_s']:.1f} s" if v["median_cycle_s"] is not None else "-"
            rows.append([run["job"], run["gpu"].replace("NVIDIA ", ""), f"`{cell}`", len(v["episodes"]),
                         f"{v['solved']} ({pct(v['instance_rate'])})" if v["instances"] else "-", span(v["instance_interval"]),
                         f"{v['objects_done']} of {v['objects']} ({pct(v['object_rate'])})" if v["objects"] else "-",
                         cycle, errors, v.get("exit_code", "-"), f"{v.get('job_seconds', '-')} s"])
    return table(["Job", "GPU", "Cell", "Episode records", "Instances solved", "95 % interval", "Objects in place", "Median cycle time",
                  "Episodes with an error", "Exit code of upstream", "Time of the phase"], rows)


def episode(r):
    e = r.get("E8")
    if not e:
        return "No recorded episode in `results/`."
    rows = [["task and episode", f"`{e['task']}`, episode {e['episode']}, job {e['job']}"],
            ["control steps", f"{e['steps']:,}"], ["simulated time", f"{e['sim_s']:.3f} s"], ["time on the clock", f"{e['wall_s']:.1f} s"],
            ["values of the reward", ", ".join(f"{x:g}" for x in e["reward_levels"])],
            ["all four leaves true from", f"{e['all_four_true_from_s']:.3f} s"],
            ["hold complete, our evaluation", f"{e['our_hold_time_s']:.3f} s"],
            ["first success step of upstream", f"{e['upstream_success_time_s']:.3f} s"],
            ["`held_s` of upstream", f"{e['upstream_held_s']:.4f} s"]]
    return table(["Quantity", "Value"], rows)


def repeats(r):
    rep = load("upstream_repeats")
    if rep is None:
        return "No file `results/upstream_repeats.json`."
    key = "tool_hanging/wrenches_level1#1"
    rows = [[f"`{key}`", x["job"], x["kind"], "success" if x["success"] else x["close_kind"], f"{x['steps']:,}"]
            for x in rep["instances"].get(key, [])]
    rows.append([f"all instances that ran in two or more runs: {rep['instances_in_two_or_more_runs']}", "-", "-",
                 f"same verdict: {rep['same_verdict_in_each_run']}",
                 f"same step count: {rep['same_step_count_in_each_run']}; largest spread {rep['largest_step_spread']}"])
    return table(["Frozen instance", "Job", "Kind of run", "Verdict", "Control steps"], rows)


TABLES = {"sampler": sampler, "cells": cells, "frozen": frozen, "units": units, "attribution": attribution, "loop": loop,
          "jam": jam, "claims": claims, "verify": verify, "routine": routine, "episode": episode, "repeats": repeats}
BLOCK = re.compile(r"<!-- begin:(\w+) -->\n(.*?)<!-- end:\1 -->", re.S)


def tables():
    results = load("vabar_results")
    return {name: make(results) for name, make in TABLES.items()}


def blocks(text):
    """The tables that a README text holds, by name."""
    return {m.group(1): m.group(2).rstrip("\n") for m in BLOCK.finditer(text)}


def write(path=README):
    made = tables()
    text = BLOCK.sub(lambda m: f"<!-- begin:{m.group(1)} -->\n{made[m.group(1)]}\n<!-- end:{m.group(1)} -->", path.read_text())
    path.write_text(text)
    return sorted(blocks(text))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--write", action="store_true", help="put the tables into README.md")
    args = parser.parse_args(argv)
    if args.write:
        print("tables in README.md:", ", ".join(write()))
        return 0
    for name, text in tables().items():
        print(f"<!-- begin:{name} -->\n{text}\n<!-- end:{name} -->\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
