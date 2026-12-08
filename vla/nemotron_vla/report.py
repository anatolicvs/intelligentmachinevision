"""Collect the outputs of one pipeline run into small files for the repository (ours).

  python -m vla.nemotron_vla.report --run $NVLA/runs/main --out vla/nemotron_vla/results [--expert MODEL.pt]

Writes summary.json (every number that the README quotes), figures/*.png and videos/*.mp4.
The numbers come only from the JSON files of the run; this script computes nothing new except rates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np

from . import pins

# Categorical slots 1-3 of the reference palette (dataviz skill, references/palette.md), checked with its
# validate_palette.js on a white surface: all checks pass; contrast below 3:1 for slots 2-3, so every bar
# carries a value label and the README repeats the numbers in tables.
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
GRID_DARK = "#bdbdbd"   # neutral gray: the "elsewhere" bucket, not a series color


def load(path: pathlib.Path):
    return json.loads(path.read_text()) if path.is_file() else None


def sha256(path: str) -> str | None:
    if not path or not pathlib.Path(path).is_file():
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 24):
            h.update(block)
    return h.hexdigest()


def strip_runs(block: dict) -> dict:
    """Per-task numbers without the per-episode lists."""
    return {k: {kk: vv for kk, vv in v.items() if kk != "runs"} if isinstance(v, dict) else v for k, v in block.items()}


def summarize(run: pathlib.Path, expert: str) -> dict:
    s = {"pins": {"upstream_commit": pins.UPSTREAM_COMMIT, "playground_commit": pins.PLAYGROUND_COMMIT,
                  "radio_code": pins.RADIO_CODE, "radio_weights": pins.RADIO_WEIGHTS,
                  "nemotron": {k: pins.NEMOTRON[k] for k in ("repo", "revision", "sha256")}, "train": pins.TRAIN},
         "environment": load(pins.ROOT / "ENV_MANIFEST.json")}
    s["expert"] = {"checkpoint_sha256": sha256(expert)}
    ev = load(run / "expert" / "expert_eval.json")
    if ev:
        s["expert"]["so101_eval"] = ev["summary"]
    for name in ("metaworld", "so101"):
        d = load(run / "data" / name / "demos.json")
        if d:
            eps = d["episodes"]
            s[f"demos_{name}"] = {"episodes": len(eps), "steps": sum(e["steps"] for e in eps),
                                  "expert_success": sum(bool(e["success"]) for e in eps),
                                  "digest": d["digest"], "physics_digest": d["physics_digest"]}
    for name in ("metaworld", "so101"):
        f = run / "features" / f"{name}.npz"
        if f.is_file():
            with np.load(f, allow_pickle=False) as z:
                meta = json.loads(str(z["meta"]))
            s[f"features_{name}"] = {k: meta[k] for k in ("texts", "train_texts", "cameras", "radio_dim",
                                                          "nemotron_dim", "steps", "seconds", "gpu", "digest",
                                                          "text_cosine")}
    enc = load(run / "encoder_checks.json")
    if enc:
        s["encoder_checks"] = enc
    for name in ("metaworld", "so101"):
        rep = load(run / f"repeat_{name}.json")
        if rep:
            s[f"repeat_{name}"] = rep
    s["train"] = {}
    for f in sorted((run / "ckpt").glob("*_train.json")):
        t = load(f)
        s["train"][t["name"]] = {k: t[k] for k in ("weights_digest", "repeat", "repeat_identical", "seconds",
                                                   "final_loss", "samples", "state_dim", "action_dim", "cameras",
                                                   "state_slices", "normalize", "trainable_parameters", "gpu", "torch")}
        s["train"][t["name"]]["losses"] = [round(x, 5) for x in t["losses"]]
    mw = load(run / "eval" / "metaworld" / "metaworld_eval.json")
    if mw:
        s["eval_metaworld"] = {p: strip_runs(b) for p, b in mw["protocols"].items()}
    s["eval_so101"] = {}
    for v in ("so101_vision", "so101_state", "so101_state_centered"):
        d = load(run / "eval" / v / "deploy.json")
        if d:
            s["eval_so101"][v] = {k: b["summary"] for k, b in d["instruction_sets"].items()}
            s.setdefault("so101_outcomes", {})[v] = {k: outcomes(b["episodes"]) for k, b in d["instruction_sets"].items()}
    return s


def outcomes(episodes: list[dict]) -> dict:
    """Where the cube ends: within the success radius of the named goal, of the other goal, or elsewhere.

    Also counts the episodes where the cube ends higher than 5 cm (lifted), and the median distance from the
    named goal of the lifted ones.
    """
    r = pins.SO101_SUCCESS_RADIUS
    named = sum(e["dist"][e["goal"]] < r for e in episodes)
    other = sum(min(dv for g, dv in e["dist"].items() if g != e["goal"]) < r for e in episodes)
    lifted = [e for e in episodes if e["cube"][2] > 0.05]
    return {"episodes": len(episodes), "named_goal": named, "other_goal": other,
            "elsewhere": len(episodes) - named - other, "lifted": len(lifted),
            "lifted_median_dist_named_goal": round(float(np.median([e["dist"][e["goal"]] for e in lifted])), 4)
            if lifted else None}


def bar_rows(ax, labels, rates, cis, color):
    y = np.arange(len(labels))
    lo = [r - c[0] for r, c in zip(rates, cis)]
    hi = [c[1] - r for r, c in zip(rates, cis)]
    ax.barh(y, rates, height=0.8, color=color, edgecolor="white", linewidth=2)
    ax.errorbar(rates, y, xerr=[lo, hi], fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
    for yy, r, c in zip(y, rates, cis):
        ax.text(c[1] + 0.02, yy, f"{r:.2f}", va="center", ha="left", fontsize=8, color=INK)


def style(ax, title, xlabel):
    head, _, sub = title.partition("\n")
    ax.figure.text(0.01, 0.98, head, ha="left", va="top", fontsize=10, color=INK)
    if sub:
        ax.figure.text(0.01, 0.91, sub, ha="left", va="top", fontsize=8, color=INK2)
    ax.set_xlabel(xlabel, fontsize=9, color=INK2)
    ax.set_xlim(0, 1.18)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(labelsize=8, colors=INK2)


def figures(s: dict, run: pathlib.Path, out: pathlib.Path) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    made = []
    if "eval_metaworld" in s:
        held = s["eval_metaworld"]["heldout"]
        tasks = [t for t in pins.METAWORLD_TASKS if t in held]
        fig, ax = plt.subplots(figsize=(6.4, 3.4), dpi=150)
        bar_rows(ax, tasks, [held[t]["rate"] for t in tasks], [held[t]["wilson95"] for t in tasks], BLUE)
        ax.set_yticks(range(len(tasks)), tasks)
        ax.invert_yaxis()
        n = held[tasks[0]]["episodes"]
        style(ax, f"MetaWorld, held-out start states: success of the VLA\n{n} episodes per task; bars: 95 % Wilson interval",
              "success rate")
        fig.tight_layout(rect=(0, 0, 1, 0.88))
        fig.savefig(fig_dir / "metaworld_success.png")
        plt.close(fig)
        made.append("figures/metaworld_success.png")
    if s.get("eval_so101"):
        rows, rates, cis, colors = [], [], [], []
        groups = [("PPO expert (sees the goal)", {"train": s.get("expert", {}).get("so101_eval")})]
        groups += [(f"VLA {v.removeprefix('so101_').replace('_', ' ')}", sets) for v, sets in s["eval_so101"].items()]
        fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
        y = 0
        ticks, tick_labels = [], []
        for name, sets in groups:
            for set_name, color in (("train", BLUE), ("paraphrase", ORANGE)):
                block = (sets or {}).get(set_name)
                if not block:
                    continue
                a = block["all"]
                # The tick label names each bar (policy and instruction set), so color is not the only key.
                ax.barh(y, a["rate"], height=0.8, color=color, edgecolor="white", linewidth=2)
                ax.errorbar([a["rate"]], [y], xerr=[[a["rate"] - a["wilson95"][0]], [a["wilson95"][1] - a["rate"]]],
                            fmt="none", ecolor=INK2, elinewidth=1, capsize=3)
                ax.text(a["wilson95"][1] + 0.02, y, f"{a['rate']:.2f} ({a['success']}/{a['episodes']})", va="center",
                        fontsize=8, color=INK)
                ticks.append(y)
                tick_labels.append(f"{name}, {set_name}")
                y += 1
            y += 0.5
        ax.set_yticks(ticks, tick_labels)
        ax.invert_yaxis()
        style(ax, "SO-101 in CPU MuJoCo: cube within 5 cm of the named goal at the last step\n"
                  "bars: 95 % Wilson interval; the VLA gets the goal only from the instruction", "success rate")
        fig.tight_layout(rect=(0, 0, 1, 0.86))
        fig.savefig(fig_dir / "so101_success.png")
        plt.close(fig)
        made.append("figures/so101_success.png")
    if s.get("so101_outcomes"):
        rows = [(f"{v.removeprefix('so101_').replace('_', ' ')}, {k}", o)
                for v, sets in s["so101_outcomes"].items() for k, o in sets.items()]
        fig, ax = plt.subplots(figsize=(6.4, 0.9 + 0.42 * len(rows)), dpi=150)
        parts = (("named_goal", "at the named goal", BLUE), ("other_goal", "at the other goal", ORANGE),
                 ("elsewhere", "elsewhere (not lifted, or far from both goals)", GRID_DARK))
        for y, (label, o) in enumerate(rows):
            left = 0
            for key, _, color in parts:
                w = o[key] / o["episodes"]
                if w > 0:
                    # 2 px white edge: the gap between stacked segments
                    ax.barh(y, w, left=left, height=0.7, color=color, edgecolor="white", linewidth=2)
                    if w >= 0.08:
                        ax.text(left + w / 2, y, str(o[key]), ha="center", va="center", fontsize=8,
                                color="white" if color != GRID_DARK else INK)
                left += w
        ax.set_yticks(range(len(rows)), [r[0] for r in rows])
        ax.invert_yaxis()
        style(ax, "SO-101: where the cube ends after 6 s (VLA, 40 episodes for each row)\n"
                  "within 5 cm of a goal; the instruction names the goal", "share of episodes")
        ax.set_xlim(0, 1)
        handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in parts]
        fig.legend(handles, [n for _, n, _ in parts], loc="lower center", bbox_to_anchor=(0.5, 0.0),
                   ncol=3, frameon=False, fontsize=7.5)
        fig.tight_layout(rect=(0, 0.07, 1, 0.84))
        fig.savefig(fig_dir / "so101_outcomes.png")
        plt.close(fig)
        made.append("figures/so101_outcomes.png")
    if s.get("train"):
        fig, ax = plt.subplots(figsize=(6.4, 2.8), dpi=150)
        for (name, t), color in zip(s["train"].items(), (BLUE, ORANGE, AQUA, YELLOW)):
            ax.plot(np.arange(1, len(t["losses"]) + 1), t["losses"], color=color, linewidth=2)
            ax.text(len(t["losses"]) + 1, t["losses"][-1], f" {name}", va="center", fontsize=8, color=INK)
        ax.set_yscale("log")
        fig.text(0.01, 0.98, "Training loss: mean squared error of the predicted noise (DDPM)", ha="left", va="top",
                 fontsize=10, color=INK)
        ax.set_xlabel("epoch", fontsize=9, color=INK2)
        ax.grid(color=GRID, linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=8, colors=INK2)
        ax.set_xlim(0, max(len(t["losses"]) for t in s["train"].values()) * 1.25)
        fig.tight_layout(rect=(0, 0, 1, 0.92))
        fig.savefig(fig_dir / "train_loss.png")
        plt.close(fig)
        made.append("figures/train_loss.png")
    return made


def videos(run: pathlib.Path, out: pathlib.Path) -> list[str]:
    import imageio.v2 as imageio

    vid_dir = out / "videos"
    vid_dir.mkdir(parents=True, exist_ok=True)
    made = []
    f = run / "eval" / "metaworld" / "metaworld_frames.npz"
    if f.is_file():
        with np.load(f) as z:
            clips = {k: z[k] for k in z.files}
        if clips:
            n = max(len(c) for c in clips.values())
            pad = [np.concatenate([c, np.repeat(c[-1:], n - len(c), 0)]) for c in clips.values()]
            while len(pad) % 4:
                pad.append(np.zeros_like(pad[0]))
            rows = [np.concatenate(pad[i:i + 4], axis=2) for i in range(0, len(pad), 4)]
            grid = np.concatenate(rows, axis=1)
            imageio.mimwrite(vid_dir / "metaworld_heldout.mp4", list(grid), fps=30, macro_block_size=8)
            made.append("videos/metaworld_heldout.mp4")
    for v in ("so101_vision", "so101_state", "so101_state_centered"):
        f = run / "eval" / v / "deploy_frames.npz"
        if not f.is_file():
            continue
        with np.load(f) as z:
            for k in z.files:
                name = f"{v}_{k}.mp4"
                imageio.mimwrite(vid_dir / name, list(z[k]), fps=50, macro_block_size=8)
                made.append(f"videos/{name}")
    return made


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--run", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--expert", default="")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    s = summarize(args.run, args.expert)
    s["files"] = figures(s, args.run, args.out) + videos(args.run, args.out)
    (args.out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
    print(f"[report] {len(s['files'])} files and summary.json -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
