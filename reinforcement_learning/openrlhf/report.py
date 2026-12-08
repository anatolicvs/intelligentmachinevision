"""Collect the numbers of one pipeline run into result files and figures (ours).

    $OPENRLHF_ROOT/venv/bin/python reinforcement_learning/openrlhf/report.py --run $OPENRLHF_ROOT/runs/main \
        --out reinforcement_learning/openrlhf/results

Reads: stages.jsonl, gpu_monitor_*.csv, the TensorBoard files of every training run, logs/*.log, eval/*.jsonl.
Writes: OUT/summary.json (every number of the README), OUT/tables.md, OUT/*.png.
Paths in the output are relative to the run folder; no host names.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import re
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from stats import length_matched, mean_ci, pairwise_accuracy, win_rate  # noqa: E402

POLICIES = ["base", "dpo", "reinforce", "ppo", "reinforce_async", "reinforce_b256"]
# rl_reinforce_b256 and rl_ppo_b256_partial: the first settings (256 rollouts per step), kept as the "before" of the
# batch-size change (README, section 10). rl_ppo_b256_partial stopped at step 22 of 64 and has no model.
RL_RUNS = {"rl_reinforce": "reinforce", "rl_ppo": "ppo", "rl_async": "reinforce_async",
           "rl_reinforce_b256": "reinforce_b256", "rl_ppo_b256_partial": "ppo_b256_partial"}
# Throughput sweep (STAGES=sweep): REINFORCE++ on the hybrid engine, 4 steps at each rollout batch size, no policy kept.
RL_RUNS.update({f"sweep_b{b}": f"sweep_b{b}" for b in (1024, 2048, 4096)})
JUDGES = ["skywork", "deberta", "rm"]
MIN_WORK_S = 60  # a stage window shorter than this only skipped existing work


def scalars(tb_dir: Path) -> dict[str, list[tuple[int, float, float]]]:
    """All scalars of a TensorBoard folder: {tag: [(step, value, wall_time), ...]}."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out: dict[str, list] = defaultdict(list)
    for f in sorted(glob.glob(str(tb_dir / "**" / "events.out.tfevents.*"), recursive=True)):
        acc = EventAccumulator(f, size_guidance={"scalars": 0})
        acc.Reload()
        for tag in acc.Tags()["scalars"]:
            out[tag] += [(e.step, e.value, e.wall_time) for e in acc.Scalars(tag)]
    return {k: dedupe_steps(v) for k, v in out.items()}


def dedupe_steps(series: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """One value per step, the latest by wall time: a run that resumes from a checkpoint logs some steps again."""
    latest = {}
    for step, value, wall in sorted(series, key=lambda e: e[2]):
        latest[step] = (step, value, wall)
    return sorted(latest.values())


def last(series, default=None):
    return series[-1][1] if series else default


def stage_windows(run: Path) -> dict[str, dict]:
    """Last window of each stage that did work: {stage: {start, end, exit, job}}.

    A stage that finds its output skips its work in a few seconds; such a window does not replace an earlier one."""
    out = {}
    f = run / "stages.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            s = json.loads(line)
            if s["stage"] in out and s["end"] - s["start"] < MIN_WORK_S:
                continue
            out[s["stage"]] = s
    return out


def gpu_use(run: Path, windows: dict) -> dict:
    """Mean utilization, mean and peak memory of each GPU in each stage window, from the nvidia-smi samples."""
    rows = []
    for f in glob.glob(str(run / "gpu_monitor_*.csv")):
        for r in csv.reader(open(f)):
            if len(r) != 4:
                continue
            try:
                t = datetime.strptime(r[0].strip(), "%Y/%m/%d %H:%M:%S.%f").timestamp()
                rows.append((t, int(r[1]), float(r[2]), float(r[3])))
            except ValueError:
                continue
    out = {}
    for stage, w in windows.items():
        sel = [r for r in rows if w["start"] <= r[0] <= w["end"]]
        if not sel:
            continue
        per = defaultdict(list)
        for _, i, u, m in sel:
            per[i].append((u, m))
        out[stage] = {f"gpu{i}": {"util_mean_pct": round(float(np.mean([u for u, _ in v])), 1),
                                  "mem_mean_mib": int(np.mean([m for _, m in v])),
                                  "mem_max_mib": int(max(m for _, m in v)), "samples": len(v)}
                      for i, v in sorted(per.items())}
    return out


def rl_step_windows(run: Path) -> dict[str, dict]:
    """{run name: {start, end}} from the wall times of the first and the last logged RL step."""
    out = {}
    for name in RL_RUNS:
        wall = sorted(w for _, _, w in scalars(run / name / "tb").get("train/timing/step_total", []))
        if len(wall) >= 2:
            out[name] = {"start": wall[0], "end": wall[-1]}
    return out


def rl_summary(run: Path, name: str) -> dict:
    tb = scalars(run / name / "tb")
    if not tb:
        return {}
    g = lambda k: tb.get(f"train/{k}", [])  # noqa: E731
    steps = len(g("timing/step_total"))
    n = np.array([v for _, v, _ in g("rollout/num_samples")])
    total = np.array([v for _, v, _ in g("timing/step_total")])
    gen = np.array([v for _, v, _ in g("timing/generation")])
    length = np.array([v for _, v, _ in g("rollout/response_length_mean")])
    m = min(len(n), len(total), len(gen), len(length))
    parts = {k: float(np.mean([v for _, v, _ in g(f"timing/{k}")])) for k in
             ("generation", "make_experience", "ppo_train", "broadcast", "step_total") if g(f"timing/{k}")}
    reward = g("rollout/reward_mean")
    wall = [w for _, _, w in g("timing/step_total")]
    out = {
        "steps": steps,
        "samples": int(n[:m].sum()) if m else 0,
        "samples_per_step": float(n.mean()) if len(n) else None,
        "samples_per_s_from_timing": float(n[:m].sum() / total[:m].sum()) if m else None,
        "samples_per_s_wall": float(n[1:m].sum() / (wall[m - 1] - wall[0])) if m > 2 else None,
        "generated_tokens_per_s": float((n[:m] * length[:m]).sum() / gen[:m].sum()) if m else None,
        "timing_mean_s": parts,
        "timing_share": {k: v / parts["step_total"] for k, v in parts.items() if k != "step_total"}
        if parts.get("step_total") else {},
        "reward_first5": float(np.mean([v for _, v, _ in reward[:5]])) if reward else None,
        "reward_last5": float(np.mean([v for _, v, _ in reward[-5:]])) if reward else None,
        "kl_last5": float(np.mean([v for _, v, _ in g("kl")[-5:]])) if g("kl") else None,
        "response_length_first5": float(np.mean(length[:5])) if len(length) else None,
        "response_length_last5": float(np.mean(length[-5:])) if len(length) else None,
        "truncated_rate_last5": float(np.mean([v for _, v, _ in g("rollout/truncated_rate")[-5:]]))
        if g("rollout/truncated_rate") else None,
    }
    for k in ("vllm_kl", "is_filter_ratio", "ppo_clip_ratio", "critic_loss", "values"):
        if g(k):
            out[f"{k}_mean"] = float(np.mean([v for _, v, _ in g(k)]))
    out["curves"] = {k: [[s, v] for s, v, _ in g(k)] for k in
                     ("rollout/reward_mean", "kl", "rollout/response_length_mean", "timing/step_total")}
    return out


def pref_summary(run: Path, name: str) -> dict:
    tb = scalars(run / name / "tb")
    out = {"tags": sorted(tb)}
    for tag, series in tb.items():
        if tag.startswith("eval/"):
            out[tag] = last(series)
    for tag in ("train/loss_mean", "train/acc_mean", "train/preference_loss", "train/acc", "train/chosen_reward",
                "train/reject_reward"):
        if tb.get(tag):
            vals = [v for _, v, _ in tb[tag]]
            out[tag + "_first10"] = float(np.mean(vals[:10]))
            out[tag + "_last10"] = float(np.mean(vals[-10:]))
    walls = [w for s in tb.values() for _, _, w in s]
    if walls:
        out["train_wall_s"] = float(max(walls) - min(walls))
    log = run / "logs" / f"{'rm' if name == 'rm' else 'dpo'}.log"
    if log.exists():
        m = re.findall(r"'acc_mean': ([0-9.]+)", log.read_text(errors="replace"))
        if m:
            out["openrlhf_eval_acc_mean_log"] = float(m[-1])
    return out


def eval_summary(run: Path) -> dict:
    e = run / "eval"
    data = {}
    for p in POLICIES:
        f = e / f"score_{p}.jsonl"
        if f.exists():
            data[p] = {(r["prompt_id"], r["sample"]): r for r in map(json.loads, f.read_text().splitlines())}
    out = {"policies": {}}
    for p, rows in data.items():
        by_prompt = lambda k: _group(rows, k)  # noqa: E731
        stats_file = e / f"gen_{p}.stats.json"
        s = {k: mean_ci(by_prompt(k)) for k in ("skywork", "deberta", "rm", "len", "kl")}
        s["truncated_rate"] = float(np.mean([r["truncated"] for r in rows.values()]))
        s["generation"] = json.loads(stats_file.read_text()) if stats_file.exists() else None
        if p != "base" and "base" in data:
            base = data["base"]
            for j in JUDGES:
                s[f"win_vs_base_{j}"] = win_rate({k: r[j] for k, r in rows.items()},
                                                 {k: r[j] for k, r in base.items()})
            pol_s, base_s = length_matched({k: r["skywork"] for k, r in rows.items()},
                                           {k: r["skywork"] for k, r in base.items()},
                                           {k: r["len"] for k, r in rows.items()},
                                           {k: r["len"] for k, r in base.items()})
            s["win_vs_base_skywork_length_matched"] = win_rate(pol_s, base_s)
        out["policies"][p] = s
    pf = e / "pairs_test_scores.jsonl"
    if pf.exists():
        rows = [json.loads(line) for line in pf.read_text().splitlines()]
        out["heldout_pairwise_accuracy"] = {
            j: pairwise_accuracy([r[j]["chosen"] for r in rows], [r[j]["rejected"] for r in rows]) for j in JUDGES}
    return out


def _group(rows: dict, key: str) -> dict:
    g = defaultdict(list)
    for (pid, _), r in rows.items():
        g[pid].append(float(r[key]))
    return g


def figures(summary: dict, out: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = {k: v for k, v in summary.get("rl", {}).items() if v and not k.startswith("sweep_")}
    if runs:
        fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
        for name, s in runs.items():
            for ax, key, title in zip(axes, ("rollout/reward_mean", "kl", "rollout/response_length_mean"),
                                      ("reward of our RM (normalized)", "KL to the reference (k1, per token)",
                                       "answer length (tokens)")):
                c = np.array(s["curves"].get(key, []))
                if len(c):  # x: answers generated so far, so runs with other batch sizes line up
                    ax.plot(c[:, 0] * (s.get("samples_per_step") or 1), c[:, 1], label=RL_RUNS.get(name, name))
                ax.set_title(title, fontsize=10)
                ax.set_xlabel("rollout answers")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "rl_curves.png", dpi=130)
        plt.close(fig)
    pols = summary.get("eval", {}).get("policies", {})
    names = [p for p in POLICIES if p in pols and p != "base"]
    if names:
        fig, ax = plt.subplots(figsize=(7.5, 3.6))
        width = 0.27
        for j, judge in enumerate(("skywork", "deberta", "rm")):
            vals = [pols[p][f"win_vs_base_{judge}"] for p in names]
            x = np.arange(len(names)) + (j - 1) * width
            y = [v["win_rate"] for v in vals]
            err = [[y[i] - vals[i]["ci95"][0] for i in range(len(y))], [vals[i]["ci95"][1] - y[i] for i in range(len(y))]]
            ax.bar(x, y, width, yerr=err, capsize=3,
                   label={"skywork": "judge 1: Skywork-V2 1.7B", "deberta": "judge 2: OA DeBERTa",
                          "rm": "our RM (trained on)"}[judge])
        ax.axhline(0.5, color="gray", lw=0.8, ls="--")
        ax.set_xticks(np.arange(len(names)), names)
        ax.set_ylabel("win rate against the base")
        ax.set_ylim(0, 1)
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(out / "win_rates.png", dpi=130)
        plt.close(fig)


def tables(summary: dict) -> str:
    lines = ["| Policy | Judge 1 win rate | Judge 2 win rate | Our RM win rate | Judge 1 win rate, length-matched | "
             "Length (tokens) | KL to base (nats) |", "|---|---|---|---|---|---|---|"]
    pols = summary.get("eval", {}).get("policies", {})
    fmt = lambda w: f"{w['win_rate']:.3f} [{w['ci95'][0]:.3f}, {w['ci95'][1]:.3f}]"  # noqa: E731
    for p in POLICIES:
        if p not in pols:
            continue
        s = pols[p]
        if p == "base":
            lines.append(f"| base | - | - | - | - | {s['len']['mean']:.0f} | 0 |")
            continue
        lines.append(f"| {p} | {fmt(s['win_vs_base_skywork'])} | {fmt(s['win_vs_base_deberta'])} | "
                     f"{fmt(s['win_vs_base_rm'])} | {fmt(s['win_vs_base_skywork_length_matched'])} | "
                     f"{s['len']['mean']:.0f} | {s['kl']['mean']:.1f} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--smoke", default="0")
    args = ap.parse_args()
    run, out = Path(args.run), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    windows = stage_windows(run)
    summary = {
        "run": run.name,
        "smoke": args.smoke == "1",
        "jobs": sorted({w["job"] for w in windows.values()}),
        "stages": {k: {"seconds": w["end"] - w["start"], "exit": w["exit"], "job": w["job"]} for k, w in windows.items()},
        "gpu_use": gpu_use(run, windows),
        "reward_model": pref_summary(run, "rm"),
        "dpo": pref_summary(run, "dpo"),
        "rl": {name: rl_summary(run, name) for name in RL_RUNS},
        "eval": eval_summary(run),
    }
    # GPU use while the RL steps run: from the end of step 1 to the end of the last step (no start-up, no save).
    summary["gpu_use_rl_steps"] = gpu_use(run, rl_step_windows(run))
    # The policy for the Hub: the highest win rate against the base model under judge 1 (Skywork), a reward model
    # that no training stage used. The rule is fixed before the run (README, section "Evaluation protocol").
    rated = {p: s["win_vs_base_skywork"]["win_rate"] for p, s in summary["eval"]["policies"].items()
             if "win_vs_base_skywork" in s}
    summary["best_policy"] = max(rated, key=rated.get) if rated else None
    prompts = run.parent.parent / "data" / "prompts_eval.jsonl"
    if prompts.exists():  # the first held-out prompts, for the Kaggle notebook
        summary["eval_prompt_ids_head"] = [json.loads(line)["prompt_id"]
                                           for line in prompts.read_text().splitlines()[:16]]
    for info in sorted(run.glob("run_info_*.json")):
        summary.setdefault("run_info", []).append(json.loads(info.read_text()))
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (out / "tables.md").write_text(tables(summary))
    figures(summary, out)
    print(tables(summary))
    print(f"[report] wrote {out}/summary.json, tables.md, figures")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
