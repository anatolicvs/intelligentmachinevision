"""Draw the figures of the lesson from the result files. No model runs here.

    pixi run --frozen -e pora python -m integrations.openpi.figures
"""

from __future__ import annotations

import json
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
BLUE, ORANGE, GREEN, RED, GRAY, PURPLE = "#3078db", "#bd601c", "#3a8a5c", "#c0392b", "#8a8f98", "#7d6cc4"


def load(name):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def tokens_and_mask(plt, data):
    s = data["structure"]
    parts = s["parts"]
    fig, (bar, grid) = plt.subplots(1, 2, figsize=(12.5, 4.2), gridspec_kw={"width_ratios": [1.5, 1.0]})
    for part in parts:
        color = BLUE if part["expert"] == "VLM" else ORANGE
        width = part["end"] - part["start"]
        bar.barh(0, part["valid"], left=part["start"], color=color, edgecolor="white", height=0.5)
        if part["valid"] < width:
            bar.barh(0, width - part["valid"], left=part["start"] + part["valid"], color="#e3e5e8", edgecolor="white",
                     hatch="//", height=0.5)
        middle = (part["start"] + part["end"]) / 2
        offset, align = (0.42, "bottom") if part["name"] != "noisy actions" else (-0.42, "top")
        bar.text(middle, offset, f"{part['name']}\n{part['valid']} of {width}", ha="center", va=align, fontsize=8)
    bar.set_ylim(-1.1, 1.1)
    bar.set_yticks([])
    bar.set_xlim(0, parts[-1]["end"])
    bar.set_xlabel("position in the token sequence")
    bar.set_title(f"One call of {data['meta']['config']}: {s['prefix_tokens']} prefix tokens ({s['prefix_tokens_real']} real), "
                  f"{s['suffix_tokens']} suffix tokens", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=ORANGE),
               plt.Rectangle((0, 0), 1, 1, facecolor="#e3e5e8", hatch="//")]
    bar.legend(handles, ["VLM expert (width 2048)", "action expert (width 1024)", "padding, masked out"], fontsize=8,
               loc="lower left", ncol=3, frameon=False)

    table = s["block_table"]
    names = [p["name"].replace("_0_rgb", "").replace("_", " ") for p in parts]
    image = np.ma.masked_invalid(np.array([[np.nan if v is None else v for v in row] for row in table]))
    colors = plt.get_cmap("Greens").copy()
    colors.set_bad("#e3e5e8")  # a block without a real token
    grid.imshow(image, cmap=colors, vmin=0, vmax=1.6)
    for i, row in enumerate(table):
        for j, value in enumerate(row):
            grid.text(j, i, "-" if value is None else ("reads" if value == 1.0 else "blind"), ha="center", va="center",
                      fontsize=8, color=GRAY if value is None else "black")
    grid.set_xticks(range(len(names)), names, rotation=25, ha="right", fontsize=8)
    grid.set_yticks(range(len(names)), names, fontsize=8)
    grid.set_xlabel("the token that is read")
    grid.set_ylabel("the token that reads")
    grid.set_title("Attention mask by block", fontsize=10)
    fig.tight_layout()
    return fig


def one_call(plt, data):
    call = data["one_call"]
    steps = call["steps"]
    index = [s["step"] for s in steps]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(13.5, 3.9))
    a.plot(index, [s["distance_to_final_rms"] for s in steps], "o-", color=BLUE, label="distance of $x_t$ to the final chunk")
    a.plot(index, [s["one_jump_error_rms"] for s in steps], "s-", color=ORANGE,
           label="error of one jump $x_t - t\\,v$ to the final chunk")
    a.set_xlabel("denoising step")
    a.set_ylabel("RMS, model units")
    a.set_title("The chunk comes out of the noise", fontsize=10)
    a.legend(fontsize=8)
    b.plot(index, [s["velocity_rms"] for s in steps], "o-", color=PURPLE)
    b.set_ylim(0, 1.1)
    b.set_xlabel("denoising step")
    b.set_ylabel("RMS of the velocity, model units")
    b.set_title(f"Almost one straight line: straightness {call['straightness']:.4f}", fontsize=10)
    robot, demo = np.array(call["chunk_robot_units"]), np.array(call["demonstration_chunk"])
    for dim, (label, color) in enumerate(zip(("dx", "dy", "dz"), (BLUE, GREEN, RED))):
        c.plot(robot[:, dim], "o-", color=color, label=f"{label} model")
        c.plot(demo[:, dim], "x--", color=color, alpha=0.6, label=f"{label} human")
    c.set_xlabel("step in the action chunk")
    c.set_ylabel("action, robot units")
    c.set_title("Final chunk and the human demonstration", fontsize=10)
    c.legend(fontsize=7, ncol=3)
    for axis in (a, b, c):
        axis.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def experiments(plt, data):
    e, timing = data["experiments"], data["timing"]
    counts = sorted(int(k) for k in e["steps"])
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(14, 4.0))
    a.plot(counts, [e["steps"][str(k)]["to_50_steps_rms"]["mean"] for k in counts], "o-", color=BLUE,
           label="difference to the 50-step chunk")
    a.axhline(e["noise_seed"]["pairwise_rms"]["mean"], color=GRAY, ls="--", label="difference between two noise seeds")
    a.set_xscale("log")
    a.set_xticks(counts, [str(k) for k in counts])
    a.set_xlabel("denoising steps")
    a.set_ylabel("RMS, model units")
    twin = a.twinx()
    twin.plot(counts, [timing["upstream_sampler_ms"][str(k)] for k in counts], "s-", color=ORANGE)
    twin.set_ylabel("time of the sampler, ms", color=ORANGE)
    a.set_title("More steps: smaller change, more time", fontsize=10)
    a.legend(fontsize=8, loc="upper center")
    names = [n for n in e["variants"] if n != "reference"]
    values = [e["variants"][n]["to_reference_rms"]["mean"] for n in names]
    b.barh(range(len(names)), values, color=[GREEN if v == 0 else BLUE for v in values])
    b.axvline(e["noise_seed"]["pairwise_rms"]["mean"], color=GRAY, ls="--")
    b.text(e["noise_seed"]["pairwise_rms"]["mean"], len(names) - 0.45, " two noise seeds", color=GRAY, fontsize=8)
    b.set_yticks(range(len(names)), names, fontsize=8)
    b.invert_yaxis()
    b.set_xlabel("RMS difference to the reference chunk, model units")
    b.set_title(f"One input changed, same noise ({e['frames']} frames)", fontsize=10)
    if "loss" in data:
        times = sorted(float(t) for t in data["loss"]["by_time"])
        c.plot(times, [data["loss"]["by_time"][str(t)]["real_dims"]["mean"] for t in times], "o-", color=PURPLE)
        c.set_yscale("log")
        c.set_xlabel("time t (1 is noise, 0 is the action)")
        c.set_ylabel("flow-matching loss, 7 real dimensions")
        c.set_title("Loss of the trained model at fixed times", fontsize=10)
    for axis in (a, b, c):
        axis.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def tiny(plt, data):
    figure = data["figure"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.6))
    for i, axis in enumerate([*axes[0, :3], *axes[1, :3]]):
        hand, goal, other = (np.array(figure[k][i]) for k in ("hand", "goal", "other"))
        named = RED if figure["color"][i] == 0 else GREEN
        for seed_paths in figure["paths"]["1"]:
            points = np.vstack([hand, np.array(seed_paths[i])])
            axis.plot(points[:, 0], points[:, 1], "-", color=GRAY, lw=0.9, alpha=0.8)
        for seed_paths in figure["paths"]["10"]:
            points = np.vstack([hand, np.array(seed_paths[i])])
            axis.plot(points[:, 0], points[:, 1], "-", color=BLUE, lw=1.2, alpha=0.9)
        axis.plot(*goal, "s", color=named, ms=11)
        axis.plot(*other, "s", color=GREEN if named == RED else RED, ms=11, alpha=0.35)
        axis.plot(*hand, "o", color="black", ms=6)
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
        axis.set_aspect("equal")
        axis.set_xticks([])
        axis.set_yticks([])
        axis.set_title(f'"{figure["prompt"][i]}"', fontsize=9)
    axes[0, 0].plot([], [], color=BLUE, label="10 steps, 6 noise seeds")
    axes[0, 0].plot([], [], color=GRAY, label="1 step, 6 noise seeds")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    counts = sorted(int(k) for k in data["steps"])
    a = axes[0, 3]
    a.plot(counts, [data["steps"][str(k)]["success"] for k in counts], "o-", color=BLUE, label="reaches the named block")
    a.plot(counts, [data["steps"][str(k)]["bend_abs_mean"] for k in counts], "s-", color=ORANGE,
           label="bend of the path (1 = demonstration)")
    a.set_xscale("log")
    a.set_xticks(counts, [str(k) for k in counts])
    a.set_xlabel("denoising steps")
    a.set_ylim(0, 1.15)
    a.legend(fontsize=7, loc="lower right")
    a.set_title("Small model: steps", fontsize=9)
    a.grid(alpha=0.3)
    b = axes[1, 3]
    names = list(data["variants"])
    b.barh(range(len(names)), [data["variants"][n]["success"] for n in names], color=BLUE, height=0.4, label="named block")
    b.barh(np.arange(len(names)) + 0.4, [data["variants"][n]["reaches_other_block"] for n in names], color=GRAY,
           height=0.4, label="other block")
    b.set_yticks(np.arange(len(names)) + 0.2, names, fontsize=8)
    b.invert_yaxis()
    b.set_xlabel("share of 1,000 scenes")
    b.legend(fontsize=7)
    b.set_title("Small model: one input changed", fontsize=9)
    b.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def finetune(plt, data):
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 3.9))
    colors = {"config_schedule": BLUE, "short_warmup": ORANGE}
    for name, arm in data["arms"].items():
        label = f"warm-up {arm['warmup_steps']} steps"
        curve = arm["fixed_loss_curve"]
        a.plot([p["step"] for p in curve], [p["train_frames"] for p in curve], "o-", color=colors.get(name, GRAY),
               label=f"{label}, training frames")
        a.plot([p["step"] for p in curve], [p["heldout_frames"] for p in curve], "s--", color=colors.get(name, GRAY),
               label=f"{label}, frames not in the training")
        losses = np.array(arm["train_loss"])
        window = 10
        smooth = np.convolve(losses, np.ones(window) / window, mode="valid")
        b.plot(np.arange(len(losses)), losses, color=colors.get(name, GRAY), alpha=0.25, lw=0.8)
        b.plot(np.arange(window - 1, len(losses)), smooth, color=colors.get(name, GRAY), label=f"{label}, mean of {window}")
    a.set_xlabel("LoRA step")
    a.set_ylabel("loss with fixed noise and fixed times")
    a.set_title("The loss falls, also on frames that the run never saw", fontsize=10)
    a.legend(fontsize=7)
    b.set_xlabel("LoRA step")
    b.set_ylabel("loss of the training batch")
    b.set_title("The loss of one batch moves with its noise and its times", fontsize=10)
    b.legend(fontsize=7)
    for axis in (a, b):
        axis.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def main() -> int:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9})
    FIGURES.mkdir(exist_ok=True)
    real, small, probe = load("real_model.json"), load("tiny_pi.json"), load("finetune_probe.json")
    jobs = []
    if real:
        jobs += [("01_tokens_and_mask.png", tokens_and_mask, real), ("02_one_call.png", one_call, real),
                 ("03_experiments.png", experiments, real)]
    if small:
        jobs.append(("04_small_model.png", tiny, small))
    if probe:
        jobs.append(("05_finetune.png", finetune, probe))
    for name, draw, data in jobs:
        fig = draw(plt, data)
        fig.savefig(FIGURES / name, dpi=110)
        plt.close(fig)
        print(f"[figures] wrote figures/{name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
