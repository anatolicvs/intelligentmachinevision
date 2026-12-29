#!/usr/bin/env python3
"""Collect the runs of slurms/post_training.sh into results/summary.json and the figures of the README (ours).

    $PT_ROOT/venv/bin/python reinforcement_learning/post_training/report.py --group main

Each number of the README comes from results/summary.json. A mean over seeds carries a 95 % t interval.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib

import numpy as np

import pins

HERE = pathlib.Path(__file__).resolve().parent
T95_DF = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
          11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145}                              # two-sided 95 % t quantile, by degrees of freedom
T95 = {n: T95_DF[n - 1] for n in range(2, 9)}                                       # the same, by the number of values
COLORS = {"grpo": "#246bce", "gspo": "#6f5cbd", "cispo": "#147a68", "dppo": "#b45b1b", "dro": "#a23b78", "is": "#777777"}
NAMES = {"grpo": "GRPO (token clip)", "gspo": "GSPO (sequence clip)", "cispo": "CISPO", "dppo": "DPPO", "dro": "DRO",
         "is": "importance sampling"}


def interval(values) -> dict:
    """Mean, 95 % t interval and the single values."""
    x = np.asarray([v for v in values if v is not None], dtype=float)
    if len(x) == 0:
        return {}
    half = T95[len(x)] * x.std(ddof=1) / math.sqrt(len(x)) if len(x) > 1 else float("nan")
    return {"mean": round(float(x.mean()), 4), "half_width": round(float(half), 4) if len(x) > 1 else None,
            "n": len(x), "values": [round(float(v), 4) for v in x]}


def difference(a, b, paired: bool = False) -> dict:
    """Mean of a minus mean of b, with a 95 % t interval.

    paired: the values of one index come from the same run (seed), so the interval is the one of the differences.
    Otherwise Welch's interval for two groups. Its degrees of freedom are rounded down, so the interval is a bit wide.
    """
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if paired:
        d = a - b
        df, se = len(d) - 1, float(d.std(ddof=1)) / math.sqrt(len(d))
    else:
        va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
        se = math.sqrt(va + vb)
        df = (va + vb) ** 2 / (va**2 / (len(a) - 1) + vb**2 / (len(b) - 1)) if va + vb > 0 else len(a) + len(b) - 2
    mean, half = float(a.mean() - b.mean()), T95_DF[max(1, min(int(df), max(T95_DF)))] * se
    return {"difference": round(mean, 4), "half_width": round(half, 4), "low": round(mean - half, 4), "high": round(mean + half, 4),
            "df": round(float(df), 2), "paired": paired, "significant": bool(abs(mean) > half)}


def metrics(folder: pathlib.Path) -> list[dict]:
    path = folder / "metrics.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def series(rows: list[dict], key: str) -> dict[int, float]:
    return {r["step"]: r[key] for r in rows if key in r}


def curve(folders: list[pathlib.Path], key: str) -> list[list[float]]:
    """[step, mean, smallest, largest] over the seeds, at the steps that every seed has."""
    table = [series(metrics(f), key) for f in folders]
    table = [t for t in table if t]
    if not table:
        return []
    steps = sorted(set.intersection(*(set(t) for t in table)))
    return [[s, *(round(float(f([t[s] for t in table])), 5) for f in (np.mean, np.min, np.max))] for s in steps]


def runs(root: pathlib.Path, stage: str) -> dict[str, tuple[pathlib.Path, dict]]:
    folder = root / stage
    found = {}
    for path in sorted(folder.glob("*/summary.json")) if folder.exists() else []:
        found[path.parent.name] = (path.parent, json.loads(path.read_text()))
    return found


def losses_part(root) -> dict:
    out = {}
    groups: dict[tuple[str, int], list] = {}
    for folder, summary in runs(root, "losses").values():
        groups.setdefault((summary["loss"], summary["sync_every"]), []).append((folder, summary))
    base = [s["eval"]["base"]["gsm8k_test"]["accuracy"] for g in groups.values() for _, s in g if "base" in s["eval"]]
    out["base_accuracy"] = interval(base)
    for (loss, every), members in sorted(groups.items()):
        folders = [f / "train" for f, _ in members]
        late = [[r for r in metrics(f) if "fb/loss/ratio/mean" in r] for f in folders]
        mean = lambda key: interval([np.mean([r[key] for r in rows]) for rows in late])  # noqa: E731
        out[f"{loss}_n{every}"] = {
            "loss": loss, "sync_every": every,
            "test_accuracy": interval([s["eval"]["trained"]["gsm8k_test"]["accuracy"] for _, s in members]),
            "test_tokens": interval([s["eval"]["trained"]["gsm8k_test"]["mean_response_tokens"] for _, s in members]),
            "val_accuracy": curve(folders, "val/accuracy"), "val_length": curve(folders, "val/mean_response_length"),
            "ratio_mean": mean("fb/loss/ratio/mean"), "kl_k3": mean("fb/loss/kl_policy/k3/mean"),
            "clip_high": mean("fb/loss/clip/high_fraction"), "clip_low": mean("fb/loss/clip/low_fraction"),
            "kl_by_step": curve(folders, "fb/loss/kl_policy/k3/mean"), "skip_ratio": mean("zero_variance_skip_ratio"),
            "seconds_per_step": interval([np.median([r["timing/step_total_s"] for r in rows]) for rows in late])}
    return out


def handoff_part(root) -> dict:
    found = runs(root, "handoff")
    if not found:
        return {}
    out = {"test_accuracy": {}, "test_tokens": {}}
    for label in ("base", "sft", "grpo_from_base", "grpo_from_sft"):
        for key, name in (("accuracy", "test_accuracy"), ("mean_response_tokens", "test_tokens")):
            out[name][label] = interval([s["eval"][label]["gsm8k_test"][key] for _, s in found.values()])
    for arm in ("grpo_from_base", "grpo_from_sft"):
        folders = [f / arm for f, _ in found.values()]
        out[arm] = {"val_accuracy": curve(folders, "val/accuracy"), "skip_ratio": curve(folders, "zero_variance_skip_ratio"),
                    "skip_first_10": interval([np.mean([v for k, v in sorted(series(metrics(f), "zero_variance_skip_ratio").items())[:10]])
                                               for f in folders])}
    out["sft_loss"] = curve([f / "sft" for f, _ in found.values()], "loss")
    return out


def dpo_part(root) -> dict:
    folders = [f / "train" for f, _ in runs(root, "dpo").values()]
    if not folders:
        return {}
    keys = ("val/preference_accuracy", "val/mean_margin", "val/mean_chosen_delta", "val/mean_rejected_delta", "loss")
    out = {k.removeprefix("val/"): curve(folders, k) for k in keys}
    out["final"] = {k.removeprefix("val/"): interval([list(series(metrics(f), k).values())[-1] for f in folders]) for k in keys[:4]}
    return out


def sft_part(root) -> dict:
    """SFT on No Robots. The recipe has no held-out set, so only the training loss: the first and the last 10 steps."""
    folders = [f / "train" for f, _ in runs(root, "sft").values()]
    if not folders:
        return {}
    losses = [list(series(metrics(f), "loss").values()) for f in folders]
    return {"loss": curve(folders, "loss"), "steps": min(len(x) for x in losses),
            "loss_first_10": interval([np.mean(x[:10]) for x in losses]), "loss_last_10": interval([np.mean(x[-10:]) for x in losses])}


def resources_part(found: dict) -> dict:
    """Peak GPU memory of the trainer (PyTorch, without the vLLM share) and the wall time of each run of one stage."""
    summaries = [s for _, s in found.values()]
    if not summaries:
        return {}
    spread = lambda x: {"mean": round(float(np.mean(x)), 2), "min": round(float(np.min(x)), 2), "max": round(float(np.max(x)), 2)}  # noqa: E731
    return {"runs": len(summaries), "trainer_peak_gib": spread([s["trainer_peak_gib"] for s in summaries]),
            "minutes": spread([s["seconds"] / 60 for s in summaries]), "models": sorted({s["model"] for s in summaries})}


def comparisons(d: dict) -> dict:
    """The planned differences, each with a 95 % t interval (see `difference`). No correction for multiple tests."""
    out = {}
    for part in ("losses", "losses_high_rate"):
        arms = d.get(part, {})
        if "grpo_n1" not in arms:
            continue
        acc = lambda name: arms[name]["test_accuracy"]["values"]  # noqa: E731
        c = {"grpo_fresh_minus_base": difference(acc("grpo_n1"), arms["base_accuracy"]["values"], paired=True)}
        if "is_n1" in arms:
            c["is_fresh_minus_grpo_fresh"] = difference(acc("is_n1"), acc("grpo_n1"))
        for name, v in arms.items():
            if name == "base_accuracy" or v["sync_every"] == 1:
                continue
            c[f"{v['loss']}_stale_minus_grpo_fresh"] = difference(acc(name), acc("grpo_n1"))
            if v["loss"] != "grpo" and "grpo_n10" in arms:
                c[f"{v['loss']}_stale_minus_grpo_stale"] = difference(acc(name), acc("grpo_n10"))
        out[part] = c
    if t := d.get("temperature"):
        out["temperature"] = {f"t1.0_minus_t0.7_p{p}": difference(t[f"t1.0_p{p}"]["test_accuracy"]["values"],
                                                                   t[f"t0.7_p{p}"]["test_accuracy"]["values"])
                              for p in ("0.0", "1.0") if f"t1.0_p{p}" in t and f"t0.7_p{p}" in t}
    if h := d.get("handoff"):
        acc = lambda name: h["test_accuracy"][name]["values"]  # noqa: E731
        out["handoff"] = {"sft_minus_base": difference(acc("sft"), acc("base"), paired=True),
                          "grpo_from_base_minus_base": difference(acc("grpo_from_base"), acc("base"), paired=True),
                          "grpo_from_sft_minus_base": difference(acc("grpo_from_sft"), acc("base"), paired=True),
                          "grpo_from_sft_minus_grpo_from_base": difference(acc("grpo_from_sft"), acc("grpo_from_base"), paired=True),
                          "skip_first_10_sft_minus_base": difference(h["grpo_from_sft"]["skip_first_10"]["values"],
                                                                     h["grpo_from_base"]["skip_first_10"]["values"], paired=True)}
    if m := d.get("mopd"):
        acc = m["accuracy"]
        out["mopd"] = {}
        for domain in acc["base"]:
            values = lambda model: acc[model][domain]["values"]  # noqa: E731
            out["mopd"][f"student_minus_base_{domain}"] = difference(values("student"), values("base"), paired=True)
            if f"expert_{domain}" in acc:
                out["mopd"][f"student_minus_expert_{domain}"] = difference(values("student"), values(f"expert_{domain}"), paired=True)
                out["mopd"][f"expert_minus_base_{domain}"] = difference(values(f"expert_{domain}"), values("base"), paired=True)
    if (tools := d.get("tools")) and {"sync", "async"} <= set(tools):
        out["tools"] = {f"async_minus_sync_{key}": difference(tools["async"][key]["values"], tools["sync"][key]["values"])
                        for key in ("step_seconds", "collect_seconds", "final_val_reward", "kl_k3")}
    return out


def parity_part(found: dict) -> dict:
    """Trainer against generator on fresh samples: the runs that publish the weights after every step.

    Before the first update of a step, both programs hold the same weights, so the ratio of a token must be 1. Each run
    gives the mean ratio over all its steps, the largest |mean ratio - 1| of one step and the mean KL (k3) per token.
    """
    out = {}
    for label, runs_of_group in found.items():
        rows = [[r for r in metrics(f / "train") if "fb/loss/ratio/mean" in r]
                for f, s in runs_of_group.values() if s.get("sync_every", 1) == 1]
        if not rows:
            continue
        out[label] = {"runs": len(rows), "steps": sum(len(x) for x in rows),
                      "ratio_mean": [round(float(np.mean([r["fb/loss/ratio/mean"] for r in x])), 6) for x in rows],
                      "largest_step_deviation": round(max(abs(r["fb/loss/ratio/mean"] - 1) for x in rows for r in x), 6),
                      "kl_k3_mean": [round(float(np.mean([r["fb/loss/kl_policy/k3/mean"] for r in x])), 6) for x in rows]}
    return out


def tools_part(root) -> dict:
    out = {}
    for mode in ("sync", "async"):
        folders = [f / "train" for n, (f, _) in runs(root, "tools").items() if n.startswith(mode + "_")]
        if not folders:
            continue
        rows = [[r for r in metrics(f) if "timing/step_total_s" in r] for f in folders]
        mean = lambda key: interval([np.mean([r[key] for r in part if key in r]) for part in rows  # noqa: E731
                                     if any(key in r for r in part)])
        out[mode] = {"val_reward": curve(folders, "val/reward_mean"), "val_turns": curve(folders, "val/num_turns_mean"),
                     "final_val_reward": interval([list(series(metrics(f), "val/reward_mean").values())[-1] for f in folders]),
                     "step_seconds": mean("timing/step_total_s"), "collect_seconds": mean("timing/step_collect_s"),
                     "ratio_mean": mean("fb/loss/ratio/mean"), "kl_k3": mean("fb/loss/kl_policy/k3/mean"),
                     "staleness": mean("async/staleness_mean"), "dropped_stale": mean("async/dropped_stale_groups"),
                     "train_wait_s": mean("async/train_wait_s"),
                     "active_fraction": mean("fb/loss/aggregate/active_fraction")}
    return out


def mopd_part(root) -> dict:
    found = runs(root, "mopd")
    if not found:
        return {}
    some = next(iter(found.values()))[1]["eval"]
    table = lambda key: {model: {domain: interval([s["eval"][model][domain][key] for _, s in found.values()])  # noqa: E731
                                 for domain in some[model]} for model in some}
    # accuracy: the strict metric of a domain (game24: an exact 24). mean_reward: the training reward, with partial credit.
    out = {"accuracy": table("accuracy"), "mean_reward": table("mean_reward"), "response_tokens": table("mean_response_tokens")}
    folders = [f / "student" for f, _ in found.values()]
    domains = list(some["base"])
    out["reverse_kl"] = {d: curve(folders, f"{d}/reverse_kl") for d in domains}
    out["token_share"] = {d: interval([np.mean(list(series(metrics(f), f"{d}/token_frac").values())) for f in folders]) for d in domains}
    out["clipped"] = interval([np.mean(list(series(metrics(f), "advantage/clipped_frac").values())) for f in folders])
    return out


def temperature_part(root) -> dict:
    """The same GRPO run with two sampling temperatures, with and without the penalty on long answers."""
    arms: dict[str, list] = {}
    for name, (folder, summary) in runs(root, "temperature").items():
        arms.setdefault(name.rsplit("_s", 1)[0], []).append((folder / "train", summary))
    out = {}
    for arm, members in sorted(arms.items()):
        folders = [f for f, _ in members]
        t, penalty = (float(x[1:]) for x in arm.split("_"))
        out[arm] = {"temperature": t, "penalty": penalty,
                    "test_accuracy": interval([s["eval"]["trained"]["gsm8k_test"]["accuracy"] for _, s in members]),
                    "val_accuracy": curve(folders, "val/accuracy"), "val_length": curve(folders, "val/mean_response_length"),
                    "logprob": curve(folders, "mean_logprob")}
    return out


def no_signal_share(right: int, n: int, size: int) -> float:
    """Share of the groups of `size` answers, drawn without replacement from n answers with `right` right ones, in which
    every answer scores the same. Such a group has no signal: each advantage is 0."""
    return (math.comb(right, size) + math.comb(n - right, size)) / math.comb(n, size)


def probe_part(root) -> dict:
    found = runs(root, "probe")
    if not found:
        return {}
    summary = next(iter(found.values()))[1]
    n, out = summary["samples"], {}
    for temperature, right in summary["right"].items():
        k, p = np.asarray(right), float(np.mean(right)) / n
        row = {"accuracy": round(p, 4), "skip": {}, "skip_if_every_question_had_the_mean": {}}
        for size in (2, 4, 8, 16):      # unbiased: the share of size-subsets of the 64 answers that score the same
            same = [no_signal_share(int(a), n, size) for a in k]
            row["skip"][size] = round(float(np.mean(same)), 4)
            row["skip_if_every_question_had_the_mean"][size] = round(p**size + (1 - p) ** size, 4)
        row["questions_always_right"], row["questions_always_wrong"] = int((k == n).sum()), int((k == 0).sum())
        row["histogram"] = np.histogram(k / n, bins=16, range=(0, 1))[0].tolist()
        out[temperature] = row
    return {"model": summary["model"], "samples": n, "questions": len(k), "temperature": out}


def figures(d: dict, folder: pathlib.Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.size": 10, "legend.frameon": False})
    folder.mkdir(exist_ok=True)

    def band(ax, rows, color, label, style="-"):
        a = np.array(rows)
        if len(a):
            ax.plot(a[:, 0], a[:, 1], style, color=color, label=label)
            ax.fill_between(a[:, 0], a[:, 2], a[:, 3], color=color, alpha=0.12, lw=0)

    for part, file in (("losses", "losses.png"), ("losses_high_rate", "losses_high_rate.png")):
        if len(d.get(part, {})) < 2:
            continue
        items = {k: v for k, v in d[part].items() if k != "base_accuracy"}
        fig, axes = plt.subplots(1, 3, figsize=(14, 4))
        for name, v in items.items():
            stale = v["sync_every"] > 1
            label = f"{NAMES[v['loss']]}, {'stale' if stale else 'fresh'}"
            band(axes[0], v["val_accuracy"], COLORS[v["loss"]], label, "-" if stale else "--")
            band(axes[1], v["kl_by_step"], COLORS[v["loss"]], label, "-" if stale else "--")
        axes[0].set(xlabel="training step", ylabel="validation accuracy", title="GSM8K, greedy answers")
        axes[1].set(xlabel="training step", ylabel="KL(trainer, generator) per token", yscale="log", title="Drift since the last weight sync")
        order = sorted(items.values(), key=lambda v: (v["sync_every"], v["loss"]))
        for i, v in enumerate(order):
            acc = v["test_accuracy"]
            axes[2].errorbar(100 * acc["mean"], i, xerr=100 * (acc["half_width"] or 0), fmt="o", color=COLORS[v["loss"]], capsize=3)
            axes[2].plot(100 * np.array(acc["values"]), np.full(acc["n"], i + 0.22), "|", color=COLORS[v["loss"]], alpha=0.7)
        if d[part]["base_accuracy"]:
            axes[2].axvline(100 * d[part]["base_accuracy"]["mean"], color="#444444", ls=":")
        axes[2].set_yticks(range(len(order)), [f"{NAMES[v['loss']]}, {'stale' if v['sync_every'] > 1 else 'fresh'}" for v in order], fontsize=8)
        axes[2].set(xlabel="GSM8K test accuracy (%); dotted: before training", title="1,318 test questions")
        axes[0].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(folder / file, dpi=160); plt.close(fig)
    if d.get("temperature"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
        for v in d["temperature"].values():
            color = "#b45b1b" if v["temperature"] < 1 else "#147a68"
            label = f"temperature {v['temperature']:g}, {'with' if v['penalty'] else 'no'} length penalty"
            band(a, v["val_accuracy"], color, label, "-" if v["penalty"] else "--")
            band(b, v["logprob"], color, label, "-" if v["penalty"] else "--")
        a.set(xlabel="training step", ylabel="validation accuracy", title="GSM8K, greedy answers", ylim=(0.4, 0.9)); a.legend(fontsize=8)
        b.set(xlabel="training step", ylabel="mean log-probability of a sampled token", title="At 0.7 the text becomes random")
        fig.tight_layout(); fig.savefig(folder / "temperature.png", dpi=160); plt.close(fig)
    if d.get("probe"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
        row = d["probe"]["temperature"]["0.7"]
        a.bar((np.arange(16) + 0.5) / 16, row["histogram"], 0.058, color="#246bce")
        a.set(xlabel="share of right answers to one question", ylabel="questions", title="The questions are easy or hard, few lie between")
        sizes = [2, 4, 8, 16]
        for t, c in (("0.5", "#b45b1b"), ("0.7", "#246bce"), ("1.0", "#147a68")):
            r = d["probe"]["temperature"][t]
            get = lambda m: [100 * (m.get(s) if s in m else m[str(s)]) for s in sizes]  # noqa: E731
            b.plot(sizes, get(r["skip"]), "o-", color=c, label=f"measured, temperature {t}")
        b.plot(sizes, get(d["probe"]["temperature"]["0.7"]["skip_if_every_question_had_the_mean"]), "k:", label=r"$p^G + (1-p)^G$ with the mean $p$")
        b.set(xscale="log", xlabel="group size G", ylabel="groups without a signal (%)", title="Skipped groups", ylim=(0, 100))
        b.set_xticks(sizes, sizes); b.minorticks_off(); b.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(folder / "probe.png", dpi=160); plt.close(fig)
    if d.get("handoff"):
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
        for arm, c, label in (("grpo_from_base", "#b45b1b", "GRPO alone"), ("grpo_from_sft", "#147a68", "SFT, then GRPO")):
            band(axes[0], d["handoff"][arm]["val_accuracy"], c, label)
            band(axes[1], d["handoff"][arm]["skip_ratio"], c, label)
        axes[0].set(xlabel="GRPO step", ylabel="validation accuracy", title="GSM8K, greedy answers"); axes[0].legend()
        axes[1].set(xlabel="GRPO step", ylabel="share of skipped groups", title="Groups without a signal", ylim=(0, 1))
        labels = {"base": "base model", "sft": "after SFT", "grpo_from_base": "GRPO alone", "grpo_from_sft": "SFT, then GRPO"}
        for i, (key, label) in enumerate(labels.items()):
            acc = d["handoff"]["test_accuracy"][key]
            axes[2].bar(i, 100 * acc["mean"], 0.6, yerr=100 * (acc["half_width"] or 0), color=["#999999", "#75a7ff", "#b45b1b", "#147a68"][i], capsize=4)
        axes[2].set_xticks(range(4), labels.values(), fontsize=9); axes[2].set(ylabel="GSM8K test accuracy (%)", title="Final accuracy")
        fig.tight_layout(); fig.savefig(folder / "handoff.png", dpi=160); plt.close(fig)
    if d.get("dpo"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
        # at step 0 the policy is the reference: every margin is 0, a tie, and a tie counts as wrong. Leave it out.
        band(a, [row for row in d["dpo"]["preference_accuracy"] if row[0] > 0], "#246bce", "preference accuracy")
        a.axhline(0.5, color="#444444", ls=":"); a.set(xlabel="training step", ylabel="held-out pairs ranked right", title="HelpSteer3", ylim=(0, 1))
        band(b, d["dpo"]["mean_chosen_delta"], "#147a68", "chosen response"); band(b, d["dpo"]["mean_rejected_delta"], "#b45b1b", "rejected response")
        band(b, d["dpo"]["mean_margin"], "#222222", "margin"); b.axhline(0, color="#bbbbbb", lw=1)
        b.set(xlabel="training step", ylabel="change of the log-probability", title="Only the margin enters the loss"); b.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(folder / "dpo.png", dpi=160); plt.close(fig)
    if d.get("mopd"):
        acc = d["mopd"]["accuracy"]; domains = list(acc["base"]); names = list(acc)
        fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4), gridspec_kw={"width_ratios": [1.6, 1]})
        palette = ["#999999", "#246bce", "#b45b1b", "#6f5cbd", "#147a68"]
        for j, model in enumerate(names):
            x = np.arange(len(domains)) + (j - 2) * 0.16
            a.bar(x, [100 * acc[model][m]["mean"] for m in domains], 0.15, color=palette[j % 5], label=model.replace("_", " "),
                  yerr=[100 * (acc[model][m]["half_width"] or 0) for m in domains], capsize=2)
        a.set_xticks(range(len(domains)), domains); a.set(ylabel="test accuracy (%)", title="One student, three teachers"); a.legend(fontsize=8)
        for m, c in zip(domains, ("#246bce", "#b45b1b", "#6f5cbd")):
            band(b, d["mopd"]["reverse_kl"][m], c, m)
        b.set(xlabel="distillation step", ylabel="reverse KL per token", title="Student against the teacher of the domain"); b.legend(fontsize=8)
        fig.tight_layout(); fig.savefig(folder / "mopd.png", dpi=160); plt.close(fig)
    if d.get("tools"):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10, 3.8))
        for mode, c, label in (("sync", "#246bce", "lockstep"), ("async", "#b45b1b", "async, cap 1 step")):
            if mode in d["tools"]:
                band(a, d["tools"][mode]["val_reward"], c, label)
                b.bar(label, d["tools"][mode]["step_seconds"]["mean"], 0.5, yerr=d["tools"][mode]["step_seconds"]["half_width"] or 0, color=c, capsize=4)
        a.set(xlabel="training step", ylabel="validation reward", title="Tool-use game"); a.legend()
        b.set(ylabel="seconds for one step", title="Waiting for episodes")
        fig.tight_layout(); fig.savefig(folder / "tools.png", dpi=160); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--group", default="main")
    ap.add_argument("--high-rate-group", default="lr5e-5", help="the runs of the stage losses with the higher learning rate")
    ap.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "summary.json")
    ap.add_argument("--figures", type=pathlib.Path, default=HERE / "figures")
    args = ap.parse_args()
    root = pins.ROOT / "runs"
    find = lambda stage: root / f"{args.group}_{stage}"  # noqa: E731
    stages = {}
    for stage, part in (("temperature", temperature_part), ("probe", probe_part), ("losses", losses_part), ("handoff", handoff_part), ("dpo", dpo_part),
                        ("sft", sft_part), ("tools", tools_part), ("mopd", mopd_part)):
        # each stage lives in its own folder $PT_ROOT/runs/GROUP_STAGE: give the parts a common root
        link = _Root(find(stage), stage)
        stages[stage] = part(link)
    high_rate = _Root(root / f"{args.high_rate_group}_losses", "losses")
    stages["losses_high_rate"] = losses_part(high_rate)
    names = [stage for stage in stages if stage != "losses_high_rate"]
    found = {stage: runs(_Root(find(stage), stage), stage) for stage in names}
    found["losses_high_rate"] = runs(high_rate, "losses")
    gpu = {s["gpu"] for runs_of_stage in found.values() for _, s in runs_of_stage.values()}
    count = {stage: len(f) for stage, f in found.items()}
    stages["comparisons"] = comparisons(stages)
    stages["parity"] = parity_part({"losses": found["losses"], "losses_high_rate": found["losses_high_rate"],
                                    "tools_sync": {n: v for n, v in found["tools"].items() if n.startswith("sync_")}})
    stages["resources"] = {stage: resources_part(f) for stage, f in found.items()}
    stages["meta"] = {"cookbook": pins.COOKBOOK_COMMIT, "gpu": sorted(gpu), "runs": count, "group": args.group,
                      "high_rate_group": args.high_rate_group, "models": {k: v[0] for k, v in pins.MODELS.items()}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(stages, indent=1) + "\n")
    figures(json.loads(args.out.read_text()), args.figures)
    print(f"[report] {args.out}: runs {count}")


class _Root:
    """`root / stage` for the group folder GROUP_STAGE."""

    def __init__(self, folder: pathlib.Path, stage: str) -> None:
        self.folder, self.stage = folder, stage

    def __truediv__(self, stage: str) -> pathlib.Path:
        assert stage == self.stage
        return self.folder


if __name__ == "__main__":
    main()
