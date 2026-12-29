"""The report of the RL post-training lesson (ours): summary.json, figures and videos from one run folder.

    python -m vla.rl_post_training.report --run $RL/runs/main --out vla/rl_post_training/results

Every number of the README comes from summary.json. Inputs: the run folders of run.py (bench_*, grpo_s*,
gdpo_s*), the deploy results in eval/, and the reference results of the Nemotron-VLA pipeline (so101_state,
so101_state_centered, the PPO expert).
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import re
import sys

import numpy as np

from vla.nemotron_vla import data, pins as nv

from . import pins

COLORS = {"grpo": "#3078db", "gdpo": "#bd601c", "start": "#7a7a7a", "centered": "#168874", "expert": "#7d6cc4"}


def load(p: pathlib.Path):
    return json.loads(p.read_text()) if p.is_file() else None


def rows(p: pathlib.Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.is_file() else []


def deploy_block(d: dict) -> dict:
    """Per instruction set: success by goal and overall, with Wilson intervals, the lift count and the side count."""
    out = {}
    for set_name, block in d["instruction_sets"].items():
        eps = block["episodes"]
        res = {}
        for goal in list(nv.SO101_GOALS) + ["all"]:
            es = [e for e in eps if goal == "all" or e["goal"] == goal]
            k = sum(e["success"] for e in es)
            res[goal] = {"success": k, "episodes": len(es), "rate": k / max(1, len(es)),
                         "wilson95": [round(v, 4) for v in data.wilson(k, len(es))],
                         "lifted": sum(e["cube"][2] > pins.LIFT_HEIGHT for e in es),
                         "nearest_is_goal": sum(e["nearest"] == e["goal"] for e in es),
                         "ends_left": sum(e["nearest"] == "left" and e["cube"][2] > pins.LIFT_HEIGHT for e in es),
                         "ends_right": sum(e["nearest"] == "right" and e["cube"][2] > pins.LIFT_HEIGHT for e in es)}
        out[set_name] = res
    return out


def expert_block(d: dict) -> dict:
    s = d["summary"]
    return {"train": {g: {"success": s[g]["success"], "episodes": s[g]["episodes"], "rate": s[g]["rate"],
                          "wilson95": [round(v, 4) for v in s[g]["wilson95"]]} for g in list(nv.SO101_GOALS) + ["all"]}}


def text_tokens(ckpt: pathlib.Path) -> dict | None:
    """Cosine between the projected text tokens (text_proj, after its LayerNorm) of left and right instructions."""
    if not ckpt.is_file():
        return None
    import torch

    from .chain import ChainPolicy
    p = ChainPolicy.load(ckpt, pins.SIGMA_MIN)
    with torch.no_grad():
        tok = p.model.text_proj(p.text_emb)
    idx = {t: i for i, t in enumerate(p.texts)}

    def cos(a, b):
        x, y = tok[idx[a]], tok[idx[b]]
        return float(torch.nn.functional.cosine_similarity(x, y, dim=0))

    def dist(a, b):
        return float((tok[idx[a]] - tok[idx[b]]).norm())
    tr, pa = nv.SO101_INSTRUCTIONS, nv.SO101_PARAPHRASES
    return {"train_left_right_cos": cos(tr["left"], tr["right"]), "train_left_right_dist": dist(tr["left"], tr["right"]),
            "paraphrase_left_right_cos": cos(pa["left"], pa["right"]),
            "paraphrase_left_right_dist": dist(pa["left"], pa["right"]),
            "left_train_paraphrase_cos": cos(tr["left"], pa["left"]),
            "right_train_paraphrase_cos": cos(tr["right"], pa["right"])}


BATCHING_RUNS = ("bench_sync_a", "bench_async", "bench_async_wait30", "bench_sync_32", "bench_async_32",
                 "bench_async_32_wait30")


def batching_runs(names) -> list[str]:
    """The bench runs of the batching table: the runs above, then the same runs of other GPU types (prefix h200_),
    then the repeat runs (sync, FP32 and TF32)."""
    other = sorted(n for n in names if n.startswith("h200_bench_"))
    return [n for n in BATCHING_RUNS if n in names] + other + [n for n in ("repeat_fp32_a", "repeat_tf32_a") if n in names]


def run_block(run: pathlib.Path) -> dict | None:
    s = load(run / "run.json")
    if s is None:
        return None
    log = rows(run / "log.jsonl")
    last = log[-5:]
    out = {k: s[k] for k in ("iterations", "wall_seconds", "env_steps", "env_steps_per_second", "run_digest",
                             "policy_weights_digest", "trainable_parameters", "gpu", "inference", "staleness", "fault")}
    out["config"] = {k: s["config"][k] for k in ("algo", "mode", "seed", "env_actors", "max_batch", "max_wait_ms",
                                                   "sigma_min", "rl", "episode_steps")}
    out["config"]["radio_precision"] = s["config"].get("radio_precision", "fp32")
    out["gpu_samples"] = s.get("gpu_samples")
    out["resumed_at_iteration"] = s.get("resumed_at_iteration", 0)
    if "env_steps_this_process" not in s:
        # run.json of a run.py without the resume fields: a resumed run divided all its env steps by the wall time
        # of the last process only. The run log names the resume point; take the steps of that process.
        text = (run.parent / f"{run.name}.log").read_text() if (run.parent / f"{run.name}.log").is_file() else ""
        hits = re.findall(r"\[run\] resumed at iteration (\d+)", text)
        if hits:
            done = int(hits[-1])
            rl = s["config"]["rl"]
            before = done * rl["group_size"] * rl["groups_per_batch"] * s["config"]["episode_steps"]
            out["resumed_at_iteration"] = done
            out["env_steps_per_second"] = (s["env_steps"] - before) / max(1e-9, s["wall_seconds"])
    if log:
        out["first"] = {"success_rate": log[0]["success_rate"], "reward_means": log[0]["reward_means"]}
        out["last5"] = {"success_rate": float(np.mean([r["success_rate"] for r in last])),
                        "reward_means": {k: float(np.mean([r["reward_means"][k] for r in last]))
                                         for k in pins.REWARD_NAMES},
                        "success_by_goal": {g: float(np.mean([r["success_by_goal"].get(g, np.nan) for r in last]))
                                            for g in pins.TRAIN_GOALS}}
        out["curve"] = [{"iteration": r["iteration"], "time": r["time"], "success_rate": r["success_rate"],
                         "success_by_goal": r["success_by_goal"],
                         "reward_means": r["reward_means"], "approx_kl": r["learner"]["approx_kl"],
                         "clip_frac": r["learner"]["clip_frac"], "epochs": r["learner"]["epochs"],
                         "is_weight_mean": r["learner"]["is_weight_mean"],
                         "is_truncated_frac": r["learner"]["is_truncated_frac"],
                         "env_steps_per_second": r["env_steps_per_second"], "staleness": r["learner"]["staleness"],
                         "groups_with_zero_spread": r["groups_with_zero_spread"],
                         "update_seconds": r["learner"]["seconds"]} for r in log]
        tot = {}
        for r in log:
            for k, v in r["collapse"].items():
                tot[k] = tot.get(k, 0) + v
        out["collapse"] = tot
        vec = {}
        for r in log:
            for k, v in r["reward_vectors"].items():
                vec[k] = vec.get(k, 0) + v
        out["reward_vectors"] = dict(sorted(vec.items()))
        ex = {}
        for r in log:
            for k, v in r.get("collapse_examples", {}).items():
                ex[k] = ex.get(k, 0) + v
        out["grpo_collapsed_pairs_by_rewards"] = ex
    return out


def weight_change(start: pathlib.Path, ckpt: pathlib.Path) -> dict | None:
    """Relative L2 change of the trainable head weights from the start checkpoint: all, and text_proj only."""
    if not ckpt.is_file():
        return None
    from vla.nemotron_vla import hub
    a = hub.load(start)["state_dict"]
    b = hub.load(ckpt)["state_dict"]

    def rel(keys):
        num = sum(float(((b[k].double() - a[k].double()) ** 2).sum()) for k in keys)
        den = sum(float((a[k].double() ** 2).sum()) for k in keys)
        return (num / den) ** 0.5 if den else None
    keys = [k for k in a if a[k].is_floating_point()]
    return {"all": rel(keys), "text_proj": rel([k for k in keys if k.startswith("text_proj")])}


def gpu_window(csv: pathlib.Path, t0: float, t1: float) -> dict:
    """Mean utilization (%) and memory (MiB) of each GPU between two unix times, from the nvidia-smi samples."""
    import datetime

    per = {}
    for line in csv.read_text().splitlines() if csv.is_file() else []:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 4 or not parts[1].isdigit():
            continue
        t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
        if t0 <= t <= t1:
            per.setdefault(parts[1], []).append((float(parts[2]), float(parts[3])))
    return {g: {"samples": len(v), "util_percent": float(np.mean([u for u, _ in v])),
                "memory_used_mib": float(np.mean([m for _, m in v]))} for g, v in sorted(per.items())}


def train_stage_gpu(run: pathlib.Path) -> dict | None:
    """GPU memory and utilization of the train stage of the main job (4 runs, one on each GPU, in parallel)."""
    starts = [r["unix"] for r in stage_times(run) if r["stage"].startswith("train:")]
    ends = [(run / n / "run.json").stat().st_mtime for n in ("grpo_s0", "gdpo_s0", "grpo_s1", "gdpo_s1")
            if (run / n / "run.json").is_file()]
    csvs = sorted(run.glob("gpu_util_*.csv"))
    if not starts or not ends or not csvs:
        return None
    t0, t1 = starts[0] + 120, max(ends) - 60          # skip the start of Ray and the end
    for csv in csvs:
        w = gpu_window(csv, t0, t1)
        if w:
            return {"job": csv.stem.removeprefix("gpu_util_"), "window_seconds": round(t1 - t0), "per_gpu": w}
    return None


def gpu_utilization(run: pathlib.Path) -> dict:
    """Mean GPU utilization (%) and memory (MiB) per GPU from the nvidia-smi samples of each job (every 30 s)."""
    import datetime

    out = {}
    for f in sorted(run.glob("gpu_util_*.csv")):
        parts_of_job, last = [], None
        for line in f.read_text().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 4 or not parts[1].isdigit():
                continue
            t = datetime.datetime.strptime(parts[0], "%Y/%m/%d %H:%M:%S.%f").timestamp()
            if last is None or t - last > 120:  # samples every 30 s; a gap of more than 2 min: Slurm requeued the job
                parts_of_job.append({"t0": t, "t1": t, "per": {}})
            part, last = parts_of_job[-1], t
            part["t1"] = t
            part["per"].setdefault(parts[1], []).append((float(parts[2]), float(parts[3])))
        job = f.stem.removeprefix("gpu_util_")
        for i, part in enumerate(parts_of_job):
            key = job if len(parts_of_job) == 1 else f"{job} part {i + 1}"
            out[key] = {g: {"samples": len(v), "mean_util_percent": round(float(np.mean([u for u, _ in v])), 1),
                            "mean_memory_mib": round(float(np.mean([m for _, m in v])), 0)}
                        for g, v in sorted(part["per"].items())}
            out[key]["_minutes"] = round((part["t1"] - part["t0"]) / 60, 1)
    return out


def stage_times(run: pathlib.Path) -> list[dict]:
    rows = []
    for line in (run / "stages.txt").read_text().splitlines() if (run / "stages.txt").is_file() else []:
        t, _, text = line.partition(" ")
        rows.append({"unix": int(t), "stage": text})
    return rows


def summarize(run: pathlib.Path) -> dict:
    s = {"run": run.name, "job": os.environ.get("SLURM_JOB_ID"), "start_checkpoint": pins.START_CHECKPOINT,
         "sigma_min": pins.SIGMA_MIN, "rl_settings": pins.RL, "actor_settings": pins.ACTORS,
         "reward_names": list(pins.REWARD_NAMES), "lift_height": pins.LIFT_HEIGHT}
    ev = {}
    for d in sorted((run / "eval").glob("*/deploy.json")) if (run / "eval").is_dir() else []:
        ev[d.parent.name] = deploy_block(load(d))
    s["evaluation"] = ev
    s["evaluation_episodes"] = {}
    for d in sorted((run / "eval").glob("*/deploy.json")) if (run / "eval").is_dir() else []:
        js = load(d)
        s["evaluation_episodes"][d.parent.name] = {
            k: [[e["seed"], e["goal"], int(e["success"]), e["nearest"]] for e in b["episodes"]]
            for k, b in js["instruction_sets"].items()}
    s["gpu_utilization"] = gpu_utilization(run)
    s["train_stage_gpu"] = train_stage_gpu(run)
    s["radio_precision"] = load(run / "precision.json")
    s["stages"] = stage_times(run)
    ref = {}
    for name in pins.REFERENCE_CHECKPOINTS:
        d = load(pins.NVLA_RUN / "eval" / name / "deploy.json")
        if d:
            ref[name] = deploy_block(d)
    e = load(pins.NVLA_RUN / "expert" / "expert_eval.json")
    if e:
        ref["expert"] = expert_block(e)
    s["references"] = ref
    s["runs"] = {}
    for r in sorted(run.iterdir()):
        if r.is_dir() and (r / "run.json").is_file():
            s["runs"][r.name] = run_block(r)
    tr = {k: v for k, v in s["runs"].items() if k.startswith(("grpo_", "gdpo_"))}
    main = {k: v for k, v in tr.items() if re.fullmatch(r"(grpo|gdpo)_s\d+", k)}    # the train stage only
    if main:
        tot = {}
        for v in main.values():
            for k, c in v.get("collapse", {}).items():
                tot[k] = tot.get(k, 0) + c
        s["collapse_all_training_batches"] = tot
        ex = {}
        for v in main.values():
            for k, c in v.get("grpo_collapsed_pairs_by_rewards", {}).items():
                ex[k] = ex.get(k, 0) + c
        s["grpo_collapsed_pairs_by_rewards"] = ex
        st = {}
        for v in main.values():
            for k, c in v["staleness"].items():
                st[k] = st.get(k, 0) + c
        s["staleness_training"] = st
    b = s["runs"]
    if b.get("bench_sync_a") and b.get("bench_async"):
        sa, sb, aa = b["bench_sync_a"], b.get("bench_sync_b"), b["bench_async"]
        s["throughput"] = {"sync_env_steps_per_second": sa["env_steps_per_second"],
                           "async_env_steps_per_second": aa["env_steps_per_second"],
                           "async_over_sync": aa["env_steps_per_second"] / sa["env_steps_per_second"],
                           "sync_last5_success": sa.get("last5", {}).get("success_rate"),
                           "async_last5_success": aa.get("last5", {}).get("success_rate"),
                           "sync_batch_size": sa["inference"]["batch_size"],
                           "async_batch_size": aa["inference"]["batch_size"],
                           "async_batch_size_histogram": aa["inference"]["batch_size_histogram"],
                           "sync_latency_ms": sa["inference"]["latency_ms"],
                           "async_latency_ms": aa["inference"]["latency_ms"],
                           "async_batch_ms": aa["inference"]["batch_ms"], "sync_batch_ms": sa["inference"]["batch_ms"]}
        if sb:
            s["repeat"] = {"sync_a": sa["run_digest"], "sync_b": sb["run_digest"],
                           "identical": sa["run_digest"] == sb["run_digest"]
                           and sa["policy_weights_digest"] == sb["policy_weights_digest"]}
    if b.get("bench_fault"):
        s["fault"] = b["bench_fault"]["fault"]
    s["repeat_trace"] = {p: load(run / f"repeat_{p}.json") for p in ("fp32", "tf32") if (run / f"repeat_{p}.json").is_file()}
    s["scale"] = {}
    for name in [n for n in ("scale_sync_32", "scale_sync_64", "scale_sync_96", "scale_async_64") if n in b] + \
            sorted(n for n in b if "_b64" in n):
        v = b[name]
        if v and v.get("gpu_samples"):
            s["scale"][name] = {"mode": v["config"]["mode"], "env_actors": v["config"]["env_actors"],
                                "rollouts_per_update": v["config"]["rl"]["group_size"] * v["config"]["rl"]["groups_per_batch"],
                                "gpu": v["gpu"], "env_steps_per_second": v["env_steps_per_second"],
                                "batch_size": v["inference"]["batch_size"], **v["gpu_samples"]}
    s["batching"] = {}
    for name in batching_runs(b):
        if b.get(name):
            v, i = b[name], b[name]["inference"]
            ep = rows(run / name / "episodes.jsonl")
            s["batching"][name] = {"mode": v["config"]["mode"], "env_actors": v["config"]["env_actors"],
                                   "radio_precision": v["config"].get("radio_precision", "fp32"),
                                   "env_ms_per_step": float(np.mean([e["env_seconds"] / e["steps"] * 1e3 for e in ep])),
                                   "max_wait_ms": v["config"]["max_wait_ms"], "gpu": v["gpu"],
                                   "env_steps_per_second": v["env_steps_per_second"], "batch_size": i["batch_size"],
                                   "latency_ms": i["latency_ms"], "batch_ms": i["batch_ms"]}
    s["text_tokens"] = {"so101_state": text_tokens(pins.checkpoint("so101_state")),
                        "so101_state_centered": text_tokens(pins.checkpoint("so101_state_centered"))}
    s["weight_change"] = {name: weight_change(pins.checkpoint(pins.START_CHECKPOINT), run / name / "policy.pt")
                          for name in tr}
    for name in tr:
        for f in sorted((run / name).glob("policy_it*.pt")):
            s["text_tokens"][f"{name}_{f.stem.removeprefix('policy_')}"] = text_tokens(f)
        s["text_tokens"][name] = text_tokens(run / name / "policy.pt")
    return s


def figures(s: dict, out: pathlib.Path, run: pathlib.Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    # 1. success before and after, with Wilson intervals, for each instruction set and goal
    entries = []
    if "expert" in s["references"]:
        entries.append(("PPO expert (state with goal)", s["references"]["expert"], COLORS["expert"]))
    for name, label, col in (("so101_state_centered", "SFT, centered text (reference)", COLORS["centered"]),):
        if name in s["references"]:
            entries.append((label, s["references"][name], col))
    if "start_so101_state" in s["evaluation"]:
        entries.append(("SFT so101_state (RL start)", s["evaluation"]["start_so101_state"], COLORS["start"]))
    for name in sorted(s["evaluation"]):
        if name.startswith(("grpo", "gdpo")) and "_it" not in name:
            entries.append((name.replace("_s", " seed "), s["evaluation"][name], COLORS[name[:4]]))
    if entries:
        fig, axes = plt.subplots(1, 2, figsize=(11, 0.5 + 0.42 * len(entries) * 3), sharex=True)
        for ax, set_name in zip(axes, ("train", "paraphrase")):
            y = 0
            ticks, labels = [], []
            for label, block, col in entries:
                if set_name not in block:
                    continue
                for goal, alpha in (("all", 1.0), ("left", 0.55), ("right", 0.55)):
                    r = block[set_name][goal]
                    lo, hi = r["wilson95"]
                    ax.barh(y, r["rate"], color=col, alpha=alpha, height=0.8)
                    ax.plot([lo, hi], [y, y], color="black", lw=1.2)
                    ax.text(1.02, y, f"{r['success']}/{r['episodes']}", va="center", fontsize=8)
                    ticks.append(y)
                    labels.append(f"{label}: {goal}" if goal == "all" else f"   {goal}")
                    y -= 1
                y -= 0.6
            ax.set_yticks(ticks, labels, fontsize=8)
            ax.set_xlim(0, 1.15)
            ax.set_xlabel("success rate (95 % Wilson interval)")
            ax.set_title(f"{set_name} instructions" + (" (held out from RL)" if set_name == "paraphrase" else ""))
            ax.axvline(0.5, color="#bbbbbb", lw=0.8, ls=":")
        fig.suptitle("SO-101 deploy protocol: 20 episodes per goal, start states not used in training")
        fig.tight_layout()
        fig.savefig(fig_dir / "success.png", dpi=140)
        plt.close(fig)
        made.append("figures/success.png")

    # 1b. the deploy protocol during training: start, exported policies, final policy
    curves = {}
    for name, block in s["evaluation"].items():
        if not name.startswith(("grpo", "gdpo")):
            continue
        run_name, _, it = name.partition("_it")
        final = s["runs"].get(run_name, {}).get("iterations")
        curves.setdefault(run_name, {})[int(it) if it else final] = block
    if curves and "start_so101_state" in s["evaluation"]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
        for ax, set_name in zip(axes, ("train", "paraphrase")):
            for name, pts in sorted(curves.items()):
                pts = {0: s["evaluation"]["start_so101_state"], **pts}
                its = sorted(k for k in pts if k is not None)
                r = [pts[i][set_name]["all"] for i in its]
                lo = [x["rate"] - x["wilson95"][0] for x in r]
                hi = [x["wilson95"][1] - x["rate"] for x in r]
                ax.errorbar(its, [x["rate"] for x in r], yerr=[lo, hi], color=COLORS[name[:4]], capsize=3,
                            ls="-" if name.endswith("s0") else "--", marker="o", ms=4, label=name)
            ax.set_title(f"{set_name} instructions" + (" (held out from RL)" if set_name == "paraphrase" else ""))
            ax.set_xlabel("update")
            ax.set_ylim(0, 1.02)
            ax.axhline(0.5, color="#bbbbbb", lw=0.8, ls=":")
        axes[0].set_ylabel("deploy success (40 episodes, 95 % Wilson)")
        axes[0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(fig_dir / "deploy_curve.png", dpi=140)
        plt.close(fig)
        made.append("figures/deploy_curve.png")

    # 2. reward components over the updates
    tr = {k: v for k, v in s["runs"].items() if k.startswith(("grpo_", "gdpo_")) and v.get("curve")}
    if tr:
        k = 10                                         # moving mean over k updates

        def smooth(x):
            x = np.asarray(x, float)
            return np.convolve(x, np.ones(k) / k, mode="valid") if len(x) >= k else x
        fig, axes = plt.subplots(1, 5, figsize=(19, 3.6), sharex=True)
        for name, v in sorted(tr.items()):
            it = [c["iteration"] for c in v["curve"]]
            it = it[k - 1:] if len(it) >= k else it
            col = COLORS[name[:4]]
            ls = "-." if "lr10" in name else ":" if "_b64" in name else "-" if name.endswith("s0") else "--"
            for ax, comp in zip(axes[:3], pins.REWARD_NAMES):
                ax.plot(it, smooth([c["reward_means"][comp] for c in v["curve"]]), color=col, ls=ls, lw=1.2, label=name)
            left = smooth([c["success_by_goal"]["left"] for c in v["curve"]])
            right = smooth([c["success_by_goal"]["right"] for c in v["curve"]])
            axes[3].plot(it, left - right, color=col, ls=ls, lw=1.2, label=name)
            axes[4].plot(it, smooth([c["approx_kl"] for c in v["curve"]]), color=col, ls=ls, lw=1.2, label=name)
        for ax, title in zip(axes, ["r_lift", "r_side", "r_place (= success)", "success left - success right",
                                    "approx. KL of an update"]):
            ax.set_title(title + f" (mean of {k})")
            ax.set_xlabel("update")
        for ax in axes[:3]:
            ax.set_ylim(-0.02, 1.02)
        axes[3].axhline(0, color="#999999", lw=0.8)
        axes[3].set_ylim(-1.02, 1.02)
        axes[0].legend(fontsize=8)
        fig.suptitle("Training batches (b64: 64 rollouts per update, else 32; exploration noise sigma_min = 0.1; "
                     "training instructions)")
        fig.tight_layout()
        fig.savefig(fig_dir / "rewards.png", dpi=140)
        plt.close(fig)
        made.append("figures/rewards.png")

    # 3. staleness histogram (async training runs) and 4. throughput, batch sizes, latency
    st = s.get("staleness_training")
    thr = s.get("throughput")
    if st or thr:
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.4))
        if st:
            ks = sorted(int(k) for k in st)
            tot = sum(st.values())
            axes[0].bar(ks, [st[str(k)] / tot for k in ks], color=COLORS["grpo"])
            axes[0].set_xticks(ks)
            axes[0].set_xlabel("staleness = learner version - behavior version")
            axes[0].set_ylabel("share of samples")
            axes[0].set_title(f"Async training runs: {tot:,} samples")
        if thr:
            axes[1].bar(["sync\n(lockstep)", "async\n(dynamic batching)"],
                        [thr["sync_env_steps_per_second"], thr["async_env_steps_per_second"]],
                        color=[COLORS["start"], COLORS["grpo"]])
            axes[1].set_ylabel("env steps per second")
            axes[1].set_title(f"Throughput, same actors: x{thr['async_over_sync']:.2f}")
            h = thr["async_batch_size_histogram"]
            ks = sorted(int(k) for k in h)
            axes[2].bar(ks, [h[str(k)] if str(k) in h else h[k] for k in ks], color=COLORS["grpo"], width=0.9)
            axes[2].set_xlabel("requests in one GPU call (async)")
            axes[2].set_ylabel("GPU calls")
            lat = thr["async_latency_ms"]
            axes[2].set_title(f"Dynamic batches; latency p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms")
        fig.tight_layout()
        fig.savefig(fig_dir / "actors.png", dpi=140)
        plt.close(fig)
        made.append("figures/actors.png")
    return made


def videos(s: dict, run: pathlib.Path, out: pathlib.Path) -> list[str]:
    import imageio.v2 as imageio

    vid = out / "videos"
    vid.mkdir(parents=True, exist_ok=True)
    made = []
    pick = []
    if (run / "eval" / "start_so101_state" / "deploy_frames.npz").is_file():
        pick.append("start_so101_state")
    rl = [n for n in s["evaluation"] if n.startswith(("grpo", "gdpo")) and "_it" not in n]
    if rl:
        best = max(rl, key=lambda n: (s["evaluation"][n]["train"]["all"]["success"], n))
        pick.append(best)
    for name in pick:
        f = run / "eval" / name / "deploy_frames.npz"
        if not f.is_file():
            continue
        with np.load(f) as z:
            if "train_left" not in z.files or "train_right" not in z.files:
                continue
            left, right = z["train_left"], z["train_right"]
        n = min(len(left), len(right))
        grid = np.concatenate([left[:n], np.full((n, left.shape[1], 8, 3), 255, np.uint8), right[:n]], axis=2)
        imageio.mimwrite(vid / f"{name}_train_left_right.mp4", list(grid), fps=50, macro_block_size=8)
        made.append(f"videos/{name}_train_left_right.mp4")
    return made


def _w(r: dict) -> str:
    lo, hi = r["wilson95"]
    return f"{r['success']}/{r['episodes']} ({lo:.2f} to {hi:.2f})"


def run_label(name: str, run: dict) -> str:
    rl = run.get("config", {}).get("rl", {})
    per = rl.get("group_size", 8) * rl.get("groups_per_batch", 8 if "_b64" in name else 4)
    lr = rl.get("lr", pins.RL["lr"])
    extra = f", learning rate {lr:g}" if lr != pins.RL["lr"] else ""
    return f"{name[:4].upper()} seed {name[-1]}, {run.get('iterations', '?')} updates of {per} rollouts{extra}"


def readme_tables(s: dict) -> dict[str, str]:
    """The result tables of README.md, written from summary.json (between <!-- table:NAME --> markers)."""
    t = {}
    rows = ["| Policy | Train: left | Train: right | Train: all (95 % Wilson) | Paraphrase: left | Paraphrase: right "
            "| Paraphrase: all (95 % Wilson) |", "|---|---|---|---|---|---|---|"]
    ref = s["references"]
    if "expert" in ref:
        e = ref["expert"]["train"]
        rows.append(f"| PPO expert, state with goal (reference) | {e['left']['success']}/{e['left']['episodes']} | "
                    f"{e['right']['success']}/{e['right']['episodes']} | {_w(e['all'])} | - | - | - |")
    named = [("so101_state", "SFT `so101_state`, pipeline run (reference)", ref),
             ("so101_state_centered", "SFT `so101_state_centered`, centered text (reference, no RL)", ref),
             ("start_so101_state", "SFT `so101_state`, this job (RL start)", s["evaluation"])]
    named += [(n, run_label(n, s["runs"].get(n, {})), s["evaluation"])
              for n in sorted(s["evaluation"]) if n.startswith(("grpo", "gdpo")) and "_it" not in n]
    for key, label, src in named:
        if key not in src:
            continue
        b = src[key]
        cells = []
        for set_name in ("train", "paraphrase"):
            r = b[set_name]
            cells += [f"{r['left']['success']}/{r['left']['episodes']}", f"{r['right']['success']}/{r['right']['episodes']}",
                      _w(r["all"])]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    t["success"] = "\n".join(rows)

    rows = ["| Policy | Set | Lifted | Nearest goal = named goal | Lifted cube ends left | Lifted cube ends right |",
            "|---|---|---|---|---|---|"]
    for key, label, src in named:
        if key not in src:
            continue
        for set_name in ("train", "paraphrase"):
            r = src[key][set_name]["all"]
            rows.append(f"| {label} | {set_name} | {r['lifted']}/{r['episodes']} | {r['nearest_is_goal']}/{r['episodes']} | "
                        f"{r['ends_left']} | {r['ends_right']} |")
    t["sides"] = "\n".join(rows)

    curve = {}
    for name, b in s["evaluation"].items():
        if name.startswith(("grpo", "gdpo")):
            run, _, it = name.partition("_it")
            curve.setdefault(run, {})[int(it) if it else s["runs"].get(run, {}).get("iterations")] = b
    if curve:
        its = sorted({i for c in curve.values() for i in c if i is not None})
        rows = ["| Run | Set | " + " | ".join(f"update {i}" for i in [0] + its) + " |",
                "|---|---|" + "---|" * (len(its) + 1)]
        start = s["evaluation"].get("start_so101_state")
        for run in sorted(curve):
            for set_name in ("train", "paraphrase"):
                vals = [f"{start[set_name]['all']['success']}/{start[set_name]['all']['episodes']}" if start else "-"]
                vals += [f"{curve[run][i][set_name]['all']['success']}/{curve[run][i][set_name]['all']['episodes']}"
                         if i in curve[run] else "-" for i in its]
                rows.append(f"| {run} | {set_name} | " + " | ".join(vals) + " |")
        t["curve"] = "\n".join(rows)

    rows = ["| Run | Updates | Env steps | Wall time | Env steps/s | Batches: first 5 updates (lift, side, place) "
            "| Batches: last 5 updates (lift, side, place) | Last 5: success left, right |", "|---|---|---|---|---|---|---|---|"]
    for name, v in sorted(s["runs"].items()):
        if not name.startswith(("grpo_", "gdpo_")) or "curve" not in v:
            continue
        c = v["curve"]
        f5 = {k: np.mean([x["reward_means"][k] for x in c[:5]]) for k in pins.REWARD_NAMES}
        l5 = v["last5"]["reward_means"]
        sg = v["last5"]["success_by_goal"]
        rows.append(f"| {name} | {v['iterations']} | {v['env_steps']:,} | {v['wall_seconds'] / 3600:.2f} h | "
                    f"{v['env_steps_per_second']:.0f} | {f5['lift']:.2f}, {f5['side']:.2f}, {f5['place']:.2f} | "
                    f"{l5['lift']:.2f}, {l5['side']:.2f}, {l5['place']:.2f} | {sg['left']:.2f}, {sg['right']:.2f} |")
    t["training"] = "\n".join(rows)

    thr = s.get("throughput")
    if thr:
        rows = ["| Mode | Env steps/s | Requests per GPU call: p50, mean | Latency of a request: p50, p95 | "
                "GPU call: p50 | Success in the batches (last updates) |", "|---|---|---|---|---|---|"]
        for mode in ("sync", "async"):
            b, l, g = thr[f"{mode}_batch_size"], thr[f"{mode}_latency_ms"], thr[f"{mode}_batch_ms"]
            succ = thr.get(f"{mode}_last5_success")
            rows.append(f"| {mode} | {thr[f'{mode}_env_steps_per_second']:.0f} | {b['p50']:.0f}, {b['mean']:.1f} | "
                        f"{l['p50']:.1f} ms, {l['p95']:.1f} ms | {g['p50']:.1f} ms | "
                        f"{'-' if succ is None else f'{succ:.2f}'} |")
        t["throughput"] = "\n".join(rows)

    f = s.get("fault")
    if f:
        rows = ["| Item | Value |", "|---|---|",
                f"| Signal | SIGKILL to env actor {f['worker']} at update {f['iteration']} |",
                f"| Driver sees the failure | {f.get('detected_after_s', '-')} s after the kill (`{f.get('error')}`) |",
                f"| Ray has restarted the actor | {f.get('restarted_after_s', '-')} s after the kill |",
                f"| First episode of the new actor ends | {f.get('first_episode_after_s', '-')} s after the kill |",
                f"| Updates of the learner while the actor was away | {f.get('updates_during_restart')} |",
                f"| Median time of one update in this run | {f.get('median_update_seconds', 0):.1f} s |"]
        t["fault"] = "\n".join(rows)

    st = s.get("staleness_training")
    if st:
        tot = sum(st.values())
        rows = ["| Staleness (versions) | Samples | Share |", "|---|---|---|"]
        rows += [f"| {k} | {st[k]:,} | {st[k] / tot:.3f} |" for k in sorted(st, key=int)]
        t["staleness"] = "\n".join(rows)

    c = s.get("collapse_all_training_batches")
    if c:
        rows = ["| Item (training batches of the 4 runs of the train stage) | Count |", "|---|---|",
                f"| Groups | {c['groups']:,} |",
                f"| Pairs of rollouts in one group with different reward vectors | {c['pairs_with_different_rewards']:,} |",
                f"| Of these, pairs with the same GRPO advantage | {c['pairs_same_advantage_grpo']:,} |",
                f"| Of these, pairs with the same GDPO advantage (before the batch step) | {c['pairs_same_advantage_gdpo']:,} |"]
        t["collapse"] = "\n".join(rows)

    pr = s.get("radio_precision")
    if pr:
        rows = ["| RADIO matmul precision | ms per image (batch 64) | Feature error: mean, max (relative) | "
                "Action change: mean, max | Action spread over 8 noise draws |", "|---|---|---|---|---|"]
        rows.append(f"| FP32, one image for each call (deploy protocol) | {pr['reference']['ms_per_image']:.2f} | 0 | 0 | "
                    f"{pr['action_spread_over_8_noise_draws']['mean']:.3f} |")
        for name, v in pr["variants"].items():
            rows.append(f"| {name.upper()}, batch 64 | {v['ms_per_image_batch64']:.2f} | {v['feature_rel_error_mean']:.1e}, "
                        f"{v['feature_rel_error_max']:.1e} | {v['action_abs_diff_mean']:.1e}, {v['action_abs_diff_max']:.1e} | - |")
        t["precision"] = "\n".join(rows)

    tt = s.get("text_tokens")
    if tt:
        rows = ["| Checkpoint | Train texts: distance left to right | Train texts: cosine | Paraphrases: distance | "
                "Paraphrases: cosine | Weight change from the start: all, text_proj |", "|---|---|---|---|---|---|"]
        for name, v in tt.items():
            if v is None or "_it" in name:
                continue
            wc = (s.get("weight_change") or {}).get(name)
            change = "-" if not wc else f"{100 * wc['all']:.2f} %, {100 * wc['text_proj']:.2f} %"
            rows.append(f"| `{name}` | {v['train_left_right_dist']:.3f} | {v['train_left_right_cos']:.5f} | "
                        f"{v['paraphrase_left_right_dist']:.3f} | {v['paraphrase_left_right_cos']:.5f} | {change} |")
        t["tokens"] = "\n".join(rows)

    sc, ts = s.get("scale"), s.get("train_stage_gpu")
    if sc or ts:
        rows = ["| Run | GPU | Mode | Env actors on the GPU | Rollouts per update | Requests per GPU call: mean | "
                "GPU memory used: mean, max | Env steps/s on the GPU |", "|---|---|---|---|---|---|---|---|"]
        if ts:
            g = ts["per_gpu"]
            mem = np.mean([v["memory_used_mib"] for v in g.values()])
            util = np.mean([v["util_percent"] for v in g.values()])
            sps = np.mean([s["runs"][n]["env_steps_per_second"] for n in ("grpo_s0", "gdpo_s0", "grpo_s1", "gdpo_s1")
                           if n in s["runs"]])
            gpu = next((s["runs"][n]["gpu"] for n in ("grpo_s0",) if n in s["runs"]), "-") or "-"
            rows.append(f"| train stage (mean of {len(g)} GPUs, job {ts['job']}) | {gpu.replace('NVIDIA ', '')} | "
                        f"async | 20 | 32 | - | {mem / 1024:.1f} GiB of {g0['memory_total_mib'] / 1024:.0f} GiB | {sps:.0f} |"
                        if (g0 := next((s['runs'][n].get('gpu_samples') for n in ('scale_sync_32',) if n in s['runs']), None))
                        else f"async | 20 | 32 | - | {mem / 1024:.1f} GiB | {sps:.0f} |")
        for name, v in (sc or {}).items():
            rows.append(f"| `{name}` | {v['gpu'].replace('NVIDIA ', '')} | {v['mode']} | {v['env_actors']} | "
                        f"{v['rollouts_per_update']} | {v['batch_size']['mean']:.1f} | "
                        f"{v['memory_used_mib_mean'] / 1024:.1f}, {v['memory_used_mib_max'] / 1024:.1f} of "
                        f"{v['memory_total_mib'] / 1024:.0f} GiB | {v['env_steps_per_second']:.0f} |")
        t["scale"] = "\n".join(rows)

    bt = s.get("batching")
    if bt:
        rows = ["| Run | GPU | RADIO | Mode | Env actors | Batch wait | Env step (CPU physics + rendering) | Env steps/s | "
                "Requests per GPU call: p50, mean | Latency of a request: p50, p95 | GPU call: p50 |",
                "|---|---|---|---|---|---|---|---|---|---|---|"]
        for name, v in bt.items():
            wait = "-" if v["mode"] == "sync" else f"{v['max_wait_ms']:.0f} ms"
            gpu = v["gpu"].replace("NVIDIA ", "")
            rows.append(f"| `{name}` | {gpu} | {v['radio_precision'].upper()} | {v['mode']} | {v['env_actors']} | {wait} | "
                        f"{v['env_ms_per_step']:.1f} ms | {v['env_steps_per_second']:.0f} | "
                        f"{v['batch_size']['p50']:.0f}, {v['batch_size']['mean']:.1f} | {v['latency_ms']['p50']:.1f} ms, "
                        f"{v['latency_ms']['p95']:.1f} ms | {v['batch_ms']['p50']:.1f} ms |")
        t["batching"] = "\n".join(rows)

    rp = s.get("repeat_trace")
    if rp:
        rows = ["| RADIO in the rollouts | Episodes equal | Update 0 | Update 1 | Update 2 | Run digests equal | "
                "First difference: what differs, how many episodes |", "|---|---|---|---|---|---|---|"]
        for p, v in rp.items():
            its = [f"{v['by_iteration'][k]['equal']}/{v['by_iteration'][k]['episodes']}" for k in sorted(v["by_iteration"], key=int)]
            kinds = ", ".join(f"{k}: {n}" for k, n in sorted(v["first_difference_kinds"].items())) or "-"
            rows.append(f"| {p.upper()} | {v['equal_episodes']}/{v['episodes']} | " + " | ".join(its[:3]) + f" | "
                        f"{'yes' if v['run_digest_equal'] else 'no'} | {kinds} |")
        t["repeat"] = "\n".join(rows)

    gu = s.get("gpu_utilization")
    if gu:
        gpus = sorted({g for per in gu.values() for g in per if not g.startswith("_")}, key=int)
        rows = ["| Job | Sampled time | " + " | ".join(f"GPU {g}: util, memory" for g in gpus) + " |",
                "|---|---|" + "---|" * len(gpus)]
        for job, per in gu.items():
            m = per.get("_minutes")
            rows.append(f"| {job} | {'-' if m is None else f'{m:.0f} min'} | " + " | ".join(
                f"{per[g]['mean_util_percent']:.0f} %, {per[g]['mean_memory_mib'] / 1024:.1f} GiB" if g in per else "-"
                for g in gpus) + " |")
        t["gpu"] = "\n".join(rows)
    return t


def write_readme(path: pathlib.Path, tables: dict[str, str]) -> list[str]:
    text = path.read_text()
    done = []
    for name, table in tables.items():
        pat = re.compile(rf"(<!-- table:{name} -->\n).*?(<!-- /table:{name} -->)", re.S)
        if pat.search(text):
            text = pat.sub(lambda m: m.group(1) + table + "\n" + m.group(2), text)
            done.append(name)
    path.write_text(text)
    return done


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--run", type=pathlib.Path, required=True)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--readme", type=pathlib.Path, default=None, help="write the result tables into this README")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = summarize(args.run)
    s["figures"] = figures(s, args.out, args.run)
    s["videos"] = videos(s, args.run, args.out)
    for name in s["runs"]:          # curves stay in the run folder; the summary keeps the endpoints
        s["runs"][name].pop("curve", None) if not name.startswith(("grpo_", "gdpo_")) else None
    (args.out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    for f in ("prometheus.txt",):
        src = args.run / "grpo_s0" / f
        if src.is_file():
            (args.out / f"grpo_s0_{f}").write_text(src.read_text())
    if (args.run / "bench_fault" / "prometheus.txt").is_file():
        (args.out / "bench_fault_prometheus.txt").write_text((args.run / "bench_fault" / "prometheus.txt").read_text())
    if args.readme and args.readme.is_file():
        print(f"[report] README tables: {write_readme(args.readme, readme_tables(s))}")
    print(f"[report] {len(s['evaluation'])} evaluations, {len(s['runs'])} runs, figures {s['figures']}, "
          f"videos {s['videos']} -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
