"""summary.json and figures of the GR00T N1 lesson, from the raw results files.

    python -m vla.gr00t_n1.report --results vla/gr00t_n1/results --run $G/runs/main

summarize(results) reads only the results folder, so a test can recompute summary.json and compare.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

from vla.gr00t_n1 import common, pins

GROUPS = list(pins.ACTION_GROUPS) + ["all"]


def load(results: Path, name: str):
    p = results / name
    return json.loads(p.read_text()) if p.exists() else None


def r4(x: float) -> float:
    return float(f"{x:.4g}")


def table(rows, key=lambda r: (r["steps"], r["mode"])):
    """dict key -> array (episodes, noise samples) of MSE for each group."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        by[key(r)][r["episode"]][r["sample"]] = r["mse"]
    out = {}
    for k, eps in by.items():
        ids = sorted(eps)
        samples = sorted(eps[ids[0]])
        out[k] = {g: np.array([[eps[e][s][g] for s in samples] for e in ids]) for g in GROUPS}
    return out


def ci_dict(values: np.ndarray) -> dict:
    m, lo, hi = common.cluster_bootstrap_ci(values)
    return {"mean": r4(m), "ci95": [r4(lo), r4(hi)]}


def noise_floor(values: np.ndarray) -> dict:
    """Spread of the difference between two noise samples with the same input: |MSE(s) - MSE(s')|."""
    d = [abs(values[e, i] - values[e, j]) for e in range(values.shape[0])
         for i in range(values.shape[1]) for j in range(i + 1, values.shape[1])]
    return {"median_abs_diff": r4(float(np.median(d))), "p90_abs_diff": r4(float(np.quantile(d, 0.9))),
            "n_pairs": len(d)} if d else {}


def language(res: dict) -> dict:
    t = table(res["rows"], key=lambda r: r["mode"])
    out = {"episodes": len(res["episodes"]), "noise_samples": res["samples"], "steps": res["denoising_steps"][0],
           "mse": {m: {g: ci_dict(t[m][g]) for g in GROUPS} for m in t}}
    out["effect_vs_correct"] = {}
    for m in t:
        if m == "correct":
            continue
        diff = t[m]["all"] - t["correct"]["all"]          # paired: same episode, same noise
        per_ep = diff.mean(axis=1)
        out["effect_vs_correct"][m] = {**ci_dict(diff), "relative": r4(float(diff.mean() / t["correct"]["all"].mean())),
                                       "episodes_up": int((per_ep > 0).sum())}
    out["noise_floor_correct"] = noise_floor(t["correct"]["all"])
    return out


def summarize(results: Path) -> dict:
    s: dict = {}
    ins = load(results, "inspect.json")
    if ins:
        s["model"] = {"param_count": ins["param_count"], "settings": ins["settings"],
                      "call": {k: ins["call"].get(k) for k in ("embodiment_id", "state_dims_used", "image_context_tokens",
                                                          "sequence_length", "backbone_features",
                                                          "action_pred_normalized", "action_dims_used",
                                                          "action_pred_range_used_dims", "action_groups", "batch_of_8",
                                                          "prompt_without_image_tokens")},
                      "gpu": ins["env"].get("gpu"),
                      "slots_at_init": [r["slot"] for r in ins["embodiment_slots"]
                                        if r["state_l1_b_absmax"] == 0 and r["action_w1_b_absmax"] == 0]}
    fe = load(results, "flow_euler_check.json")
    if fe:
        s["flow_euler"] = {"runs": len(fe["rows"]), "max_abs_diff": fe["max_abs_diff_all"], "dtype": fe["dtype"],
                           "steps": sorted({r["steps"] for r in fe["rows"]})}
    lat = load(results, "latency.json")
    if lat:
        s["latency"] = {"gpu": lat["env"].get("gpu"), "repeats": lat["repeats"],
                        "batch_1": {k: {kk: r4(v[kk]) for kk in ("median_ms", "p10_ms", "p90_ms")}
                                    for k, v in lat["batch_1"].items()},
                        "batched": [{"batch": b["batch"], "median_ms": r4(b["median_ms"]),
                                     "chunks_per_s": r4(b["chunks_per_s"]), "peak_memory_gib": r4(b["peak_memory_gib"]),
                                     "gpu_memory_gib": r4(b["gpu_memory_gib"])} for b in lat["batched"]]}
    ks = load(results, "openloop_demo_ksweep.json")
    if ks:
        t = table(ks["rows"], key=lambda r: r["steps"])
        ref = t[16]["all"]
        s["demo_ksweep"] = {"episodes": len(ks["episodes"]), "noise_samples": ks["samples"],
                            "mse": {str(k): {g: ci_dict(t[k][g]) for g in GROUPS} for k in sorted(t)},
                            "diff_vs_k16": {str(k): ci_dict(t[k]["all"] - ref) for k in sorted(t)},
                            "noise_floor_k4": noise_floor(t[4]["all"]),
                            # Spread over the noise samples of one observation: K = 1 gives almost one answer.
                            "sample_std_of_mse": {str(k): r4(float(t[k]["all"].std(axis=1).mean())) for k in sorted(t)}}
    for name, key in (("openloop_demo_language.json", "demo_language"),
                      ("openloop_cansort_heldout_base.json", "cansort_language_base")):
        res = load(results, name)
        if res:
            s[key] = language(res)
            s[key]["instructions"] = sorted(set(res["instructions"].values()))
    d150 = load(results, "openloop_demo_150.json")
    up = load(results, "upstream_eval_policy.json")
    if d150 and up:
        t = table(d150["rows"], key=lambda r: r["mode"])["correct"]
        right = (7 * t["right_arm"] + 6 * t["right_hand"]) / 13      # the upstream mix of the two groups
        s["upstream_anchor"] = {"upstream_average_mse_of_runs": [r4(r["average_mse"]) for r in up["runs"]],
                                "upstream_per_trajectory": [[r4(x) for x in r["mse_per_trajectory"]]
                                                            for r in up["runs"]],
                                "ours_same_protocol": ci_dict(right), "noise_samples": d150["samples"],
                                "ours_per_episode": [r4(x) for x in right.mean(axis=1)]}
    # Post-training.
    seeds = sorted(int(p.stem.split("seed")[1]) for p in results.glob("openloop_cansort_heldout_ft_seed*.json"))
    base = load(results, "openloop_cansort_heldout_base.json")
    if seeds and base:
        tb = table(base["rows"], key=lambda r: r["mode"])["correct"]
        post = {"seeds": seeds, "base": {g: ci_dict(tb[g]) for g in GROUPS}, "per_seed": {}, "language_ft": {}}
        ft_all = []
        for sd in seeds:
            res = load(results, f"openloop_cansort_heldout_ft_seed{sd}.json")
            tf = table(res["rows"], key=lambda r: r["mode"])
            post["per_seed"][str(sd)] = {g: ci_dict(tf["correct"][g]) for g in GROUPS}
            post["language_ft"][str(sd)] = language(res)
            ft_all.append({g: tf["correct"][g].mean(axis=1) for g in GROUPS})      # per episode
        post["ft_mean_over_seeds"] = {g: {"mean": r4(float(np.mean([f[g].mean() for f in ft_all]))),
                                          "seed_std": r4(float(np.std([f[g].mean() for f in ft_all], ddof=1)))
                                          if len(ft_all) > 1 else None} for g in GROUPS}
        ratio = [f["all"].mean() / tb["all"].mean() for f in ft_all]
        post["ratio_ft_over_base_all"] = {"per_seed": [r4(x) for x in ratio], "mean": r4(float(np.mean(ratio)))}
        post["episodes_better_all_seeds"] = int(sum(all(f["all"][e] < tb["all"][e].mean() for f in ft_all)
                                                    for e in range(tb["all"].shape[0])))
        post["episodes"] = int(tb["all"].shape[0])
        ts = load(results, "openloop_cansort_heldout_base_trainstats.json")
        if ts:
            tt = table(ts["rows"], key=lambda r: r["mode"])["correct"]
            post["base_with_train_statistics"] = {g: ci_dict(tt[g]) for g in GROUPS}
            post["ratio_trainstats_over_base_all"] = r4(float(tt["all"].mean() / tb["all"].mean()))
        hold = load(results, "baseline_hold_cansort_heldout.json")
        if hold:      # the policy that keeps the current joint state (baseline.py); one value for each episode
            rows = sorted(hold["rows"], key=lambda r: r["episode"])
            assert [r["episode"] for r in rows] == sorted(base["episodes"]), "baseline and models: other episodes"
            hb = {g: np.array([[r["mse"][g]] for r in rows]) for g in GROUPS}
            post["hold_state"] = {g: ci_dict(hb[g]) for g in GROUPS}
            post["ratio_base_over_hold_all"] = r4(float(tb["all"].mean() / hb["all"].mean()))
            post["ratio_ft_over_hold_all"] = r4(float(np.mean([f["all"].mean() for f in ft_all]) / hb["all"].mean()))
            post["episodes_ft_below_hold_all_seeds"] = int(sum(all(f["all"][e] < hb["all"][e, 0] for f in ft_all)
                                                               for e in range(len(rows))))
        hold_tr = load(results, "baseline_hold_cansort_train.json")
        if hold_tr:
            post["train_episodes_hold"] = ci_dict(np.array([[r["mse"]["all"]] for r in hold_tr["rows"]]))
        tr_b = load(results, "openloop_cansort_train_base.json")
        if tr_b:
            post["train_episodes_base"] = ci_dict(table(tr_b["rows"], key=lambda r: r["mode"])["correct"]["all"])
            post["train_episodes_ft"] = {}
            for sd in seeds:
                tr = load(results, f"openloop_cansort_train_ft_seed{sd}.json")
                if tr:
                    post["train_episodes_ft"][str(sd)] = ci_dict(table(tr["rows"], key=lambda r: r["mode"])["correct"]["all"])
        training = {}
        for sd in seeds:
            st = load(results, f"trainer_state_seed{sd}.json")
            fr = load(results, f"finetune_seed{sd}.json")
            if not st:
                continue
            losses = [h["loss"] for h in st["log_history"] if "loss" in h]
            end = [h for h in st["log_history"] if "train_runtime" in h][-1]
            training[str(sd)] = {"steps": st["global_step"], "first_loss": r4(losses[0]),
                                 "last_loss_mean_of_10": r4(float(np.mean(losses[-10:]))),
                                 "train_runtime_s": r4(end["train_runtime"]),
                                 "samples_per_s": r4(end["train_samples_per_second"]),
                                 "batch_size": int(fr["upstream_args"][fr["upstream_args"].index("--batch-size") + 1])}
        post["training"] = training
        s["posttrain"] = post
    work = {}
    for f in sorted(results.glob("openloop_*.json")):
        w = json.loads(f.read_text()).get("work")
        if w:
            work[f.stem.removeprefix("openloop_")] = {**w, "chunks_per_s": r4(w["chunks"] / w["wall_s_max"])
                                                      if "wall_s_max" in w else None}
    if work:
        s["openloop_work"] = work
    usage = load(results, "node_usage.json")
    if usage:
        s["node_usage"] = usage
    tests = load(results, "tests.json")
    if tests:
        s["tests"] = tests
    return s


def node_usage(run: Path, results: Path) -> None:
    """For each stage: GPU use and peak memory of each GPU (nvidia-smi CSV) and the busy share of the CPU cores
    (/proc/stat samples), between the stage marks of the job script."""
    import datetime as dt

    marks, gpu, cpu = {}, [], []
    for f in sorted(run.glob("stages_*.tsv")):
        job = f.stem.split("_", 1)[1]
        for line in f.read_text().splitlines():
            stage, what, ts = line.split("\t")
            marks.setdefault((job, stage), {})[what] = int(ts)
    for f in sorted(run.glob("gpu_util_*.csv")):
        job = f.stem.split("_", 2)[2]
        for row in csv.reader(f.open()):
            try:
                ts = dt.datetime.strptime(row[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                gpu.append((job, ts, int(row[1]), float(row[3].split()[0]), float(row[4].split()[0]),
                            float(row[5].split()[0])))
            except (ValueError, IndexError):
                continue
    for f in sorted(run.glob("cpu_load_*.txt")):
        job = f.stem.split("_", 2)[2]
        prev = None
        for line in f.read_text().splitlines():
            parts = line.split()
            if len(parts) < 9 or parts[4] != "cpu":
                continue
            ts, load1 = int(parts[0]), float(parts[1])
            ticks = [int(x) for x in parts[5:]]
            idle = ticks[3] + ticks[4]                  # idle + iowait
            if prev is not None and sum(ticks) > sum(prev[0]):
                busy = 1 - (idle - prev[1]) / (sum(ticks) - sum(prev[0]))
                cpu.append((job, ts, load1, 100 * busy))
            prev = (ticks, idle)
    out = {}
    for (job, stage), m in sorted(marks.items(), key=lambda x: x[1].get("start", 0)):
        if "start" not in m or "end" not in m:
            continue
        sel = [x for x in gpu if x[0] == job and m["start"] <= x[1] <= m["end"]]
        per_gpu = {}
        for g in sorted({x[2] for x in sel}):
            xs = [x for x in sel if x[2] == g]
            per_gpu[str(g)] = {"util_mean_pct": round(float(np.mean([x[3] for x in xs])), 1),
                               "mem_peak_gib": round(max(x[4] for x in xs) / 1024, 1),
                               "mem_peak_pct": round(100 * max(x[4] / x[5] for x in xs), 1)}
        cs = [x for x in cpu if x[0] == job and m["start"] <= x[1] <= m["end"]]
        out[f"{stage}@{job}"] = {"minutes": round((m["end"] - m["start"]) / 60, 1), "gpu_samples": len(sel),
                                 "gpus": per_gpu,
                                 "cpu_busy_mean_pct": round(float(np.mean([x[3] for x in cs])), 1) if cs else None,
                                 "load1_mean": round(float(np.mean([x[2] for x in cs])), 1) if cs else None}
    common.write_json(results / "node_usage.json", out)


def figures(results: Path, s: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = results / "figures"
    fig_dir.mkdir(exist_ok=True)
    colors = {"left_arm": "#4c72b0", "right_arm": "#dd8452", "left_hand": "#55a868", "right_hand": "#c44e52",
              "all": "#333333"}

    if "demo_ksweep" in s and "latency" in s:
        ks = sorted(int(k) for k in s["demo_ksweep"]["mse"])
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        m = [s["demo_ksweep"]["mse"][str(k)]["all"]["mean"] for k in ks]
        lo = [s["demo_ksweep"]["mse"][str(k)]["all"]["ci95"][0] for k in ks]
        hi = [s["demo_ksweep"]["mse"][str(k)]["all"]["ci95"][1] for k in ks]
        ax[0].fill_between(ks, lo, hi, color="#999999", alpha=0.3, label="95 % interval over episodes")
        ax[0].plot(ks, m, "o-", color="#333333", label=f"mean of {s['demo_ksweep']['episodes']} episodes x "
                   f"{s['demo_ksweep']['noise_samples']} noise samples")
        ax[0].set(xscale="log", xticks=ks, xticklabels=ks, xlabel="denoising steps K",
                  ylabel="unnormalized action MSE", title="Demo data: error against K")
        ax[0].legend(fontsize=8)
        b1 = s["latency"]["batch_1"]
        med = [b1[f"policy_{k}"]["median_ms"] for k in ks]
        err = [[b1[f"policy_{k}"]["median_ms"] - b1[f"policy_{k}"]["p10_ms"] for k in ks],
               [b1[f"policy_{k}"]["p90_ms"] - b1[f"policy_{k}"]["median_ms"] for k in ks]]
        head = [b1[f"head_{k}"]["median_ms"] for k in ks]
        ax[1].errorbar(ks, med, yerr=err, fmt="o-", color="#333333", capsize=3, label="whole get_action, p10 to p90")
        ax[1].plot(ks, head, "s--", color="#dd8452", label="action head only")
        ax[1].axhline(b1["backbone"]["median_ms"], color="#4c72b0", ls=":", label="backbone only")
        ax[1].set(xscale="log", xticks=ks, xticklabels=ks, xlabel="denoising steps K", ylabel="latency (ms)",
                  title=f"Latency, batch 1, {s['latency']['gpu']}")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "ksweep.png", dpi=130)
        plt.close(fig)

    panels = [(k, t) for k, t in (("demo_language", "Demo data, GR00T-N1-2B"),
                                  ("cansort_language_base", "CanSort held-out, GR00T-N1-2B")) if k in s]
    if "posttrain" in s:
        for sd in s["posttrain"]["seeds"]:
            panels.append((("posttrain", sd), f"CanSort held-out, post-trained seed {sd}"))
    if panels:
        fig, ax = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.6), squeeze=False)
        for a, (key, title) in zip(ax[0], panels):
            lang = s["posttrain"]["language_ft"][str(key[1])] if isinstance(key, tuple) else s[key]
            modes = ["correct"] + list(lang["effect_vs_correct"])
            means = [lang["mse"][m]["all"]["mean"] for m in modes]
            errs = [[lang["mse"][m]["all"]["mean"] - lang["mse"][m]["all"]["ci95"][0] for m in modes],
                    [lang["mse"][m]["all"]["ci95"][1] - lang["mse"][m]["all"]["mean"] for m in modes]]
            a.bar(modes, means, yerr=errs, capsize=4, color=["#55a868", "#999999", "#c44e52"][:len(modes)])
            a.set(title=title, ylabel="unnormalized action MSE")
            a.title.set_fontsize(9)
        fig.suptitle("Instruction: recorded, empty, or wrong (95 % interval over episodes)", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "language.png", dpi=130)
        plt.close(fig)

    if "posttrain" in s:
        p = s["posttrain"]
        fig, ax = plt.subplots(1, 2, figsize=(10, 4.6))
        x = np.arange(len(GROUPS))
        bars = [("base", "GR00T-N1-2B", "#999999")]
        if "base_with_train_statistics" in p:
            bars.append(("base_with_train_statistics", "same weights, statistics of the train split", "#dd8452"))
        w = 0.8 / (len(bars) + 1)
        for j, (key, label, c) in enumerate(bars):
            ax[0].bar(x + (j - len(bars) / 2) * w, [p[key][g]["mean"] for g in GROUPS], w, color=c, label=label)
        xf = x + (len(bars) - len(bars) / 2) * w
        ax[0].bar(xf, [p["ft_mean_over_seeds"][g]["mean"] for g in GROUPS], w, color="#4c72b0",
                  label=f"post-trained, mean of {len(p['seeds'])} seeds")
        for sd in p["seeds"]:
            ax[0].plot(xf, [p["per_seed"][str(sd)][g]["mean"] for g in GROUPS], "k.", ms=4)
        if "hold_state" in p:
            ax[0].hlines([p["hold_state"][g]["mean"] for g in GROUPS], x - 0.45, x + 0.45, colors="#c44e52",
                         linestyles="--", lw=1.2, label="hold the current joint state")
        ax[0].set(xticks=x, xticklabels=GROUPS, yscale="log", ylabel="unnormalized action MSE (log)",
                  title=f"CanSort, {p['episodes']} held-out episodes")
        ax[0].legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
        for sd in p["seeds"]:
            st = load(results, f"trainer_state_seed{sd}.json")
            if st:
                h = [(e["step"], e["loss"]) for e in st["log_history"] if "loss" in e]
                ax[1].plot([a for a, _ in h], [b for _, b in h], lw=0.8, label=f"seed {sd}")
        ax[1].set(yscale="log", xlabel="gradient step", ylabel="flow-matching loss (log)", title="Post-training loss")
        ax[1].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "posttrain.png", dpi=130)
        plt.close(fig)

    traces = []
    for name, label in (("openloop_cansort_heldout_base.json", "GR00T-N1-2B"),
                        ("openloop_cansort_heldout_base_trainstats.json", "same weights, train statistics"),
                        ("openloop_cansort_heldout_ft_seed0.json", "post-trained, seed 0")):
        res = load(results, name)
        if res and res.get("trace_right_arm"):
            traces.append((label, res["trace_right_arm"]["4"], res["episodes"][0]))
    if traces:
        fig, ax = plt.subplots(1, 3, figsize=(11, 3.2), sharex=True)
        gt = np.array(traces[0][1]["gt"])
        for j, a in enumerate(ax):
            a.plot(gt[:, j], color="#333333", lw=1.5, label="recorded action")
            for (label, tr, _), c in zip(traces, ["#999999", "#dd8452", "#4c72b0"]):
                a.plot(np.array(tr["pred"])[:, j], color=c, lw=1, label=label)
            for t0 in range(0, len(gt), pins.ACTION_HORIZON):
                a.axvline(t0, color="#eeeeee", lw=0.5, zorder=0)
            a.set(title=f"right_arm joint {j}", xlabel="step (20 Hz)")
        ax[0].set_ylabel("joint target (rad)")
        ax[0].legend(fontsize=7)
        fig.suptitle(f"CanSort held-out episode {traces[0][2]}: one chunk of 16 actions every 16 steps", fontsize=10)
        fig.tight_layout()
        fig.savefig(fig_dir / "trace_right_arm.png", dpi=130)
        plt.close(fig)


def pipeline_figure(results: Path) -> None:
    """The lesson as one tile figure (shared/flow_figure.py style)."""
    import shutil
    import subprocess

    from shared.flow_figure import Figure, Stage, render

    fig = Figure(
        slug="gr00t-n1-lesson",
        title="The GR00T N1 lesson",
        desc=("Recorded GR-1 episodes go into GR00T-N1-2B. The predicted action chunks are scored against the "
              "recorded actions. Post-training on 100 CanSort episodes gives four new models, scored on 50 "
              "held-out episodes."),
        stages=(
            Stage("data", ("Recorded episodes",), "input", "database", "demo data, CanSort"),
            Stage("model", ("GR00T-N1-2B",), "step", "network", "Eagle-2 + DiT, K steps", gpu=True),
            Stage("score", ("Open-loop score",), "step", "chart", "MSE per action group"),
            Stage("post", ("Post-training",), "step", "network", "4 seeds, 4 GPUs", gpu=True),
            Stage("held", ("Held-out score",), "data", "cube_check", "50 CanSort episodes"),
        ),
        group=("model", "score", "Pre-trained model"),
    )
    out = results / "figures" / "pipeline"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".svg").write_text(render(fig), encoding="utf-8")
    tool = shutil.which("rsvg-convert")
    if tool:
        subprocess.run([tool, "-z", "2", "-o", str(out.with_suffix(".png")), str(out.with_suffix(".svg"))], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--run", default=None, help="run folder with the nvidia-smi CSV, the CPU log and the stage marks")
    a = ap.parse_args()
    results = Path(a.results)
    if a.run:
        node_usage(Path(a.run), results)
        log = Path(a.run) / "logs" / "pytest.log"
        if log.exists():
            last = log.read_text().strip().splitlines()[-1]
            common.write_json(results / "tests.json", {"pytest_summary": last.strip("= ")})
    s = summarize(results)
    common.write_json(results / "summary.json", s)
    figures(results, s)
    pipeline_figure(results)
    print(f"[report] {results / 'summary.json'}: {sorted(s)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
