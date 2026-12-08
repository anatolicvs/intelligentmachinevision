"""The measured tables of README.md, made from the results files. No number is typed by hand.

    python -m integrations.xsoma.report              # prints each table
    python -m integrations.xsoma.report --write      # replaces the tables in README.md

README.md holds each table between the two comment lines "<!-- report:NAME -->" and "<!-- /report:NAME -->".
tests/test_xsoma.py checks that the text between them is what this script prints.
This is the rule of the upstream repository: its README table is the output of tools/make_figures.py.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
NAMES = {"xsoma_4gpu": "XSoma, 4 GPUs", "xsoma_3gpu": "XSoma, 3 GPUs", "xsoma_2gpu": "XSoma, 2 GPUs", "xsoma": "XSoma, 1 GPU",
         "fast_sac": "Holosoma FastSAC", "ppo": "Holosoma PPO"}


def load(name):
    path = RES / name
    return json.loads(path.read_text()) if path.exists() else None


def rows_to_table(header, rows):
    return "\n".join(["| " + " | ".join(header) + " |", "|" + "---|" * len(header)] + ["| " + " | ".join(r) + " |" for r in rows])


def span(values, digits=2, scale=1.0):
    lo, hi = f"{min(values) * scale:.{digits}f}", f"{max(values) * scale:.{digits}f}"
    return lo if lo == hi else f"{lo} to {hi}"


def claims():
    res = load("upstream_audit.json")
    if not res:
        return None
    rows = [[c["claim"], c["source"], c["stated_text"], f"{c['recomputed']:.3f}", "yes" if c["agrees"] else "NO"] for c in res["claims"]]
    return rows_to_table(["Statement of the upstream README", "Where", "Stated", "From the files", "Agrees"], rows)


def firmness():
    res = load("upstream_audit.json")
    if not res:
        return None
    rows = []
    for m, f in res["firmness"].items():
        t = res["table"][m]
        rows.append([NAMES[m], str(t["runs"]), f"{t['mean_min']:.2f}", f"{60 * t['checkpoint_interval_min']:.0f}",
                     ", ".join(str(i + 1) for i in sorted(set(t["pass_index"]))), f"{f['speedup']:.1f}",
                     f"{f['checkpoint_interval']['low']:.1f} to {f['checkpoint_interval']['high']:.1f}",
                     f"{f['bootstrap']['low']:.1f} to {f['bootstrap']['high']:.1f}"])
    return rows_to_table(["Method", "Runs", "Time to target (min)", "Seconds between checkpoints", "Passing checkpoint number",
                          "Speedup over FastSAC", "Range that the checkpoint interval leaves open", "95 % interval over new draws of the runs"], rows)


def sensitivity():
    res = load("upstream_audit.json")
    if not res:
        return None
    rows = []
    for r in res["sensitivity"]:
        def cell(m):
            v = r[m]
            return f"{v['mean_min']:.2f}" if v["mean_min"] else "no pass", f"{v['speedup']:.1f}" if v.get("speedup") else "none"

        (t4, s4), (t1, s1) = cell("xsoma_4gpu"), cell("xsoma")
        base = f"{r['baseline_min']:.2f}" if r["baseline_min"] else "no pass"
        if r["baseline_min"] and r["baseline_passed"] < 8:
            base += f" ({r['baseline_passed']} of 8 runs)"
        rows.append([f"{r['threshold_scale']:.1f}", str(r["held"]), base, t4, s4, t1, s1])
    return rows_to_table(["Both thresholds times", "Checkpoints in a row", "FastSAC (min)", "4 GPUs (min)", "Speedup, 4 GPUs",
                          "1 GPU (min)", "Speedup, 1 GPU"], rows)


def repro():
    res = load("repro_gpu.json")
    if not res or not res["methods"]:
        return None
    gpu = res["jobs"][0]["gpu"].replace("NVIDIA ", "")
    rows = []
    for m in ("xsoma_4gpu", "xsoma_3gpu", "xsoma_2gpu", "xsoma"):
        s = res["methods"].get(m)
        if not s:
            continue
        minutes = s["config"]["minutes"]
        t = f"{s['mean_min']:.2f} ({span(s['times_min'])})" if s["passed"] else "no pass"
        if 0 < s["passed"] < s["runs"]:
            t += f", {s['passed']} of {s['runs']} runs"
        steps = f"{np.mean(s['steps_to_target']) / 1e6:.1f} M" if s["passed"] else "none"
        rows.append([f"Ours: {NAMES[m]}", gpu, str(s["runs"]), f"{minutes:g}", t, f"{s['it_per_s']:.1f}", steps,
                     f"{s['end_values']['err_v']:.2f}", f"{100 * (1 - s['end_values']['success']):.1f} %"])
        u = s.get("upstream")
        if u:
            rows.append([f"Upstream: {NAMES[m]}", "H100", str(u["runs"]), "15", f"{u['mean_min']:.2f} ({span(u['times_min'])})",
                         f"{u['it_per_s']:.1f}", f"{np.mean(u['steps_to_target']) / 1e6:.1f} M", f"{u['err_v_at_15min']:.2f}",
                         f"{100 * (1 - u['success_at_15min']):.1f} %"])
    return rows_to_table(["Source", "GPU", "Runs", "Training (min)", "Time to target (min): mean (range)", "Iterations/s",
                          "Env steps to target", "Velocity error at the end (m/s)", "Falls at the end"], rows)


def tool_value(res, tool, pattern):
    """The first match of the pattern in the saved output lines of an upstream tool, or "no line"."""
    for line in res["tools"].get(tool, {}).get("lines", []):
        m = re.search(pattern, line)
        if m:
            return m.group(1)
    return "no line"


def repro_speed():
    """Speed tests and checks of phase C, beside the numbers that the upstream README states for an H100."""
    res = load("repro_gpu.json")
    if not res or not res.get("tools"):
        return None
    gpu = res["jobs"][0]["gpu"].replace("NVIDIA ", "")
    rows = [  # the upstream column: README lines 154, 155-156 and 157 of the commit
        ["Simulator: robot steps for each second, 4096 robots", "`tools/bench_sim.py`, README 154", "250,000",
         tool_value(res, "bench_sim", r"envs: (\d+k) env steps/s").replace("k", ",000")],
        ["Imagination against the simulator", "`tools/bench_imagination.py`, README 155-156", "about 65 times",
         tool_value(res, "bench_imagination", r"imagination .*?:\s*([\d.]+)x the simulator") + " times"],
        ["Policy update with backward pass against the simulator", "`tools/bench_imagination.py`, README 157", "about 15 times",
         tool_value(res, "bench_imagination", r"backward pass .*?:\s*([\d.]+)x the simulator") + " times"],
        ["Imagined reward against simulator reward: largest error", "`tools/check_heads.py`", "no number stated",
         tool_value(res, "check_heads", r"reward:\s+max abs error (\S+)")],
        ["Imagined observation against simulator observation: largest error", "`tools/check_heads.py`", "no number stated",
         tool_value(res, "check_heads", r"observation:\s+max abs error (\S+)")],
        ["Steps on which the two fall rules agree", "`tools/check_heads.py`", "no number stated",
         tool_value(res, "check_heads", r"geometric vs contact agree on (\S+) of env steps")],
    ]
    return rows_to_table(["Quantity", "Upstream tool and statement", "Upstream, H100", f"Ours, {gpu}"], rows)


def toy_learning():
    res = load("toy_learning.json")
    if not res:
        return None
    from .experiments import LABELS

    rows = []
    for name, v in res["variants"].items():
        s = v["summary"]
        steps = f"{s['mean_steps'] / 1e3:.0f} ({span(s['steps_to_target'], 0, 1e-3)})" if s["passed"] else "none"
        rows.append([LABELS[name], f"{s['passed']} of {s['runs']}", steps, f"{np.mean(s['end_tracking']):.2f} ({span(s['end_tracking'])})",
                     f"{100 * (1 - np.mean(s['end_success'])):.1f} %"])
    rows.append(["Hand controller of `toy_task.py`, no learning", "reference", "none", f"{res['hand_controller']['tracking']:.2f}",
                 f"{100 * (1 - res['hand_controller']['success']):.1f} %"])
    return rows_to_table(["Variant", "Runs that pass", "Env steps to target, thousands: mean (range)",
                          "Tracking score at the end: mean (range)", "Falls at the end"], rows)


def toy_learners():
    """The price of old gradients in the small task, beside the upstream runs with 2 and 3 updates for each iteration."""
    res, up = load("toy_learning.json"), load("upstream_audit.json")
    if not res or not up:
        return None

    def ours(name):
        s = res["variants"][name]["summary"]
        return f"{s['mean_steps'] / 1e3:.0f} ({span(s['steps_to_target'], 0, 1e-3)})" if s["passed"] else "none"

    def theirs(method, gpus):
        steps = np.mean(up["table"][method]["steps_to_target"]) / 1e6
        return [f"{steps:.1f}, on {gpus}", f"{up['layouts'][method]['it_per_s']:.1f}"]

    rows = [["2, each from the newest policy", ours("default")] + theirs("xsoma", "1 GPU"),
            ["3, each from the newest policy", ours("updates_3_fresh"), "not run", "not run"],
            ["3 from one old policy", ours("updates_3_stale")] + theirs("xsoma_4gpu", "4 GPUs")]
    return rows_to_table(["Updates for each iteration", "Small task: thousand steps to target (ours)",
                          "Upstream: million steps to target", "Upstream: iterations for each second"], rows)


def toy_gradient():
    res = load("toy_gradient.json")
    if not res:
        return None
    label = {"pathwise_model": "Through the learned world model", "pathwise_physics": "Through the true physics",
             "score_function": "Score function, no derivative"}
    rows = []
    for stage, s in res["stages"].items():
        for name, text in label.items():
            rows.append([stage, text] + [f"{c:.2f}" for c in s["estimates"][name]["pairwise_cosine"]])
    return rows_to_table(["Policy after iteration", "Gradient estimate"] + [f"{n} rollouts" for n in res["sizes"]], rows)


def toy_gradient_agreement():
    res = load("toy_gradient.json")
    if not res:
        return None
    rows = [[stage, f"{s['rollouts_in_mean']}", f"{s['cosine_model_to_physics']:.3f}", f"{s['norm_ratio_model_to_physics']:.2f}",
             f"{s['cosine_score_to_physics']:.3f}"] for stage, s in res["stages"].items()]
    return rows_to_table(["Policy after iteration", "Rollouts in each mean", "Cosine: learned model to true physics",
                          "Length ratio: learned model to true physics", "Cosine: score function to true physics"], rows)


def toy_world_model():
    res = load("toy_world_model.json")
    if not res:
        return None
    rows = []
    for w in res["windows"]:
        runs = [r for r in res["runs"] if r["window"] == w]
        cells = [f"{np.mean([r['rmse_theta'][i] for r in runs]):.4f} ({span([r['rmse_theta'][i] for r in runs], 4)})"
                 for i in range(len(res["horizons"]))]
        rows.append([f"{w}", str(len(runs))] + cells)
    return rows_to_table(["Steps of a training window", "Seeds"] + [f"Angle error after {h} step{'s' if h > 1 else ''} (rad)" for h in res["horizons"]], rows)


TABLES = {"claims": claims, "firmness": firmness, "sensitivity": sensitivity, "repro": repro, "repro_speed": repro_speed,
          "toy_learning": toy_learning, "toy_learners": toy_learners, "toy_gradient": toy_gradient,
          "toy_gradient_agreement": toy_gradient_agreement, "toy_world_model": toy_world_model}
MARK = "<!-- report:{0} -->\n{1}\n<!-- /report:{0} -->"


def render():
    return {name: fn() for name, fn in TABLES.items()}


def in_readme(text):
    """{name: the text between the two comment lines of that name}."""
    return {m.group(1): m.group(2).rstrip("\n") for m in re.finditer(r"<!-- report:(\w+) -->\n(.*?)<!-- /report:\1 -->", text, re.S)}


def write(readme=HERE / "README.md"):
    text = readme.read_text()
    for name, table in render().items():
        if table is None:
            continue
        pattern = re.compile(rf"<!-- report:{name} -->\n.*?<!-- /report:{name} -->", re.S)
        if not pattern.search(text):
            print(f"README.md has no place for the table {name}")
            continue
        text = pattern.sub(lambda _: MARK.format(name, table), text)
    readme.write_text(text)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--write", action="store_true")
    a = p.parse_args(argv)
    if a.write:
        write()
    else:
        for name, table in render().items():
            print(f"\n[{name}]\n{table if table else 'no results file yet'}")


if __name__ == "__main__":
    main()
