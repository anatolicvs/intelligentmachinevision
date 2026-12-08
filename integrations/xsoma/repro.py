"""Our runs of the unchanged upstream training (slurms/xsoma_repro.sh), summarized with the upstream pass rule.

    python -m integrations.xsoma.repro collect RUN_FOLDER      # writes results/repro_gpu.json
    python -m integrations.xsoma.repro figure                  # writes figures/repro_curves.png from that file

The run folder has the layout of the upstream results folder: <method>/seed<n>/{config.json, log.jsonl, eval.jsonl}.
So audit.py reads our runs and the upstream runs with the same functions, and the upstream script
tools/make_figures.py --results RUN_FOLDER works on our runs too.
The results file holds no path of the machine: checkpoint paths become file names.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

from . import audit

HERE = Path(__file__).resolve().parent
OUT = HERE / "results" / "repro_gpu.json"
KEEP = ("rew_tracking_lin_vel", "rew_tracking_ang_vel", "err_v", "err_w", "success")
TOOLS = ("bench_sim", "bench_imagination", "check_heads", "check_sim")


def scrub(text):
    """Removes absolute paths from a log line: only the file name stays."""
    return re.sub(r"(?<![\w.])/(?:[\w.+-]+/)+([\w.+-]*)", r"\1", text)


def method_names(run_dir):
    return sorted(p.name for p in Path(run_dir).iterdir() if p.is_dir() and re.fullmatch(r"xsoma(_\dgpu)?", p.name))


def collect(run_dir, out=OUT):
    run_dir = Path(run_dir)
    jobs = [json.loads(p.read_text()) for p in sorted(run_dir.glob("job*.json"))]
    upstream_root = audit.results_root()
    upstream = audit.table(upstream_root) if upstream_root else {}
    upstream_speed = audit.layouts(upstream_root) if upstream_root else {}
    res = {"jobs": jobs, "target": audit.TARGET, "held": audit.HELD, "methods": {}, "tools": {}}
    for m in method_names(run_dir):
        runs = audit.load_runs(run_dir, m)
        if not runs:
            continue
        s = audit.summarize(runs, audit.STEPS_PER.get(m, 1))
        speeds = [audit.speed(r["dir"]) for r in runs]
        s["it_per_s"] = float(np.mean([x["it_per_s"] for x in speeds]))
        s["steps_per_s"] = float(np.mean([x["steps_per_s"] for x in speeds]))
        s["end_values"] = {k: float(np.mean([r["rows"][-1][k] for r in runs])) for k in KEEP}
        cfg = json.loads((runs[0]["dir"] / "config.json").read_text())
        s["config"] = {k: cfg.get(k) for k in ("layout", "learners", "minutes", "ckpt_minutes", "num_envs", "horizon",
                                               "pi_updates", "pi_batch", "wm_batches", "preset", "terrain_scale", "eval_n")}
        s["seeds"] = [r["name"] for r in runs]
        s["checkpoints"] = [len(r["rows"]) for r in runs]
        s["curves"] = {r["name"]: [[round(x["min"], 4)] + [round(x[k], 5) for k in KEEP] for x in r["rows"]] for r in runs}
        s["curve_columns"] = ["min", *KEEP]
        if m in upstream:
            u = upstream[m]
            s["upstream"] = {k: u.get(k) for k in ("runs", "passed", "mean_min", "min_min", "max_min", "times_min",
                                                   "steps_to_target", "err_v_at_15min", "success_at_15min")}
            s["upstream"] |= upstream_speed.get(m, {})
        if upstream.get(audit.BASELINE, {}).get("mean_min") and s["passed"] == s["runs"]:
            # Their baseline ran on their GPUs. The ratio mixes two machines: read it as a rough size, not as a result.
            s["ratio_to_upstream_fastsac_time"] = upstream[audit.BASELINE]["mean_min"] / s["mean_min"]
        res["methods"][m] = s
    for tool in TOOLS:
        log = run_dir / "logs" / f"{tool}.log"
        if log.exists():
            lines = [scrub(x) for x in log.read_text(errors="replace").splitlines() if x.strip()]
            res["tools"][tool] = {"lines": lines[-40:]}
    Path(out).write_text(json.dumps(res, indent=1) + "\n")
    return res


def show(res):
    for j in res["jobs"]:
        print(f"job {j['job']}: {j['gpus']} x {j['gpu']} on {j['host']}, {j['seconds']} s, exit codes {j['exit_codes']}")
    for m, s in res["methods"].items():
        u = s.get("upstream", {})
        t = f"{s['mean_min']:.2f} ({s['min_min']:.2f}-{s['max_min']:.2f})" if s["passed"] else "no pass"
        print(f"{m:11s} runs {s['runs']} passed {s['passed']}  time to target {t} min  [upstream {u.get('mean_min', float('nan')):.2f}]"
              f"  {s['it_per_s']:.1f} it/s [upstream {u.get('it_per_s', float('nan')):.1f}]"
              f"  steps {np.mean(s['steps_to_target']) / 1e6 if s['passed'] else float('nan'):.1f} M")


def figure(src=OUT, out=HERE / "figures" / "repro_curves.png"):
    """Velocity tracking against training minutes: our runs as lines, the upstream mean pass times as marks."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    res = json.loads(Path(src).read_text())
    colors = {"xsoma": "#3078db", "xsoma_2gpu": "#168874", "xsoma_3gpu": "#7d6cc4", "xsoma_4gpu": "#bd601c"}
    gpu = res["jobs"][0]["gpu"].replace("NVIDIA ", "") if res["jobs"] else "GPU"
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), constrained_layout=True)
    for m, s in res["methods"].items():
        n = 1 if m == "xsoma" else int(m.split("_")[1][0])
        for i, rows in enumerate(s["curves"].values()):
            rows = np.asarray(rows)
            for ax, col in zip(axes, (1, 3)):
                ax.plot(rows[:, 0], rows[:, col], color=colors[m], lw=1.4, alpha=0.85,
                        label=f"ours, {n} x {gpu}, {s['runs']} runs" if i == 0 else None)
        if s.get("upstream", {}).get("mean_min"):
            axes[0].axvline(s["upstream"]["mean_min"], color=colors[m], ls=":", lw=1.2)
        if s["passed"]:
            axes[0].plot(s["times_min"], [audit.TARGET["rew_tracking_lin_vel"]] * s["passed"], "o", color=colors[m], ms=5, mec="white")
    axes[0].axhline(audit.TARGET["rew_tracking_lin_vel"], color="#555555", ls="--", lw=1)
    axes[0].set(xlabel="training minutes (start-up and compilation excluded)", ylabel="velocity tracking score (max 2.0)",
                title="Dots: our pass times. Dotted lines: upstream mean pass times on H100")
    axes[1].set(xlabel="training minutes", ylabel="velocity error (m/s)", title="Velocity error of 2048 evaluation episodes")
    for ax in axes:
        ax.grid(alpha=0.25)
        ax.set_xlim(left=0)
        ax.title.set_fontsize(9.5)
    axes[0].legend(fontsize=8, loc="lower right")
    Path(out).parent.mkdir(exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("run_dir")
    c.add_argument("--out", default=str(OUT))
    f = sub.add_parser("figure")
    f.add_argument("--src", default=str(OUT))
    a = p.parse_args(argv)
    if a.cmd == "collect":
        show(collect(a.run_dir, a.out))
        print("wrote", Path(a.out).name)
    else:
        print("wrote", figure(a.src).name)


if __name__ == "__main__":
    main()
