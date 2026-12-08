"""Draw the figures of the lesson from the result files. No new numbers: each plot reads results/*.json.

One exception: toy_task.png draws one toy scene and its demonstration from toy_task.py (no model).

    python -m vla.lingbot_vla.figures
"""

from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np               # noqa: E402

from vla.lingbot_vla import mechanisms as mech  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
RESULTS, FIGURES = HERE / "results", HERE / "figures"
STATE, UNCERTAINTY, DATA, WEIGHT, MODEL, GRAY = "#3078db", "#bd601c", "#168874", "#c05192", "#7d6cc4", "#444444"


def load(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


def save(fig, name: str) -> None:
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[figures] {name}")


def real_experiments() -> None:
    r = load("real_model.json")
    e = r["experiments"]
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8), gridspec_kw={"wspace": 0.75})
    steps = [k for k in e["steps"] if k != "noise_seeds"]
    n = [int(k) for k in steps]
    per_seed = np.array([e["steps"][k]["mae_per_seed"] for k in steps])
    ax = axes[0]
    ax.plot(n, per_seed.mean(1), "o-", color=WEIGHT, label=f"mean of {per_seed.shape[1]} noise seeds")
    ax.fill_between(n, per_seed.min(1), per_seed.max(1), color=WEIGHT, alpha=0.2, label="min to max")
    ax.set_xscale("log")
    ax.set_xticks(n, [str(v) for v in n])
    ax.set_xlabel("denoising steps N")
    ax.set_ylabel("mean absolute error to the recorded chunk")
    ax.set_title("Steps (16 frames)")
    ax.legend(fontsize=8)
    for ax, group, base, title in ((axes[1], "cameras", "all cameras", "Cameras (img_masks)"),
                                   (axes[2], "prompt", "own prompt", "Prompt")):
        labels = [base] + [k.replace("_", " ") for k in e[group]] + ["hold the state"]
        values = [e["model_10_steps"]["mae"]] + [v["mae"] for v in e[group].values()] + [e["baseline_hold_state"]["mae"]]
        colors = [DATA] + [UNCERTAINTY] * len(e[group]) + [GRAY]
        ax.barh(labels, values, color=colors)
        ax.set_xscale("log")
        ax.set_xlim(min(values) / 2, max(values) * 6)
        ax.invert_yaxis()
        ax.set_xlabel("mean absolute error (log)")
        ax.set_title(title)
        for y, v in enumerate(values):
            ax.text(v, y, f" {v:.4f}", va="center", fontsize=8)
    fig.suptitle(f"LingBot-VLA-4B post-trained on RoboTwin 2.0: one change at a time "
                 f"(job {r['job']}, {r['gpu']})", fontsize=10)
    save(fig, "real_experiments.png")


def real_call() -> None:
    r = load("real_model.json")
    o = r["one_call"]
    t = o["timing"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.6))
    names = ["image encoder", "prefix pass", "one suffix step", "joint pass, no cache", "sample_actions, 5 steps",
             "sample_actions, 10 steps", "server infer (with transforms)"]
    keys = ["image_encoder_s", "prefix_pass_s", "one_suffix_step_s", "joint_pass_without_cache_s",
            "sample_actions_5_steps_s", "sample_actions_10_steps_s", "server_infer_s"]
    values = [t[k] * 1000 for k in keys]
    axes[0].barh(names, values, color=[DATA, DATA, WEIGHT, GRAY, WEIGHT, WEIGHT, GRAY])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("milliseconds (median of repeats, bfloat16)")
    for y, v in enumerate(values):
        axes[0].text(v, y, f" {v:.1f}", va="center", fontsize=8)
    axes[0].set_title(f"One call on {r['gpu']}")
    steps = o["steps"]
    k = np.arange(len(steps))
    axes[1].plot(k, [s["distance_to_final_real_dims"] for s in steps], "o-", color=STATE,
                 label="distance of x_t to the final chunk")
    axes[1].plot(k, [s["one_jump_error_real_dims"] for s in steps], "s-", color=UNCERTAINTY,
                 label="error of one jump x_t - t v to the final chunk")
    axes[1].set_xticks(k, [f"{s['time']:.3f}" for s in steps], rotation=45, fontsize=8)
    axes[1].set_xlabel("time t of the step (bfloat16 schedule)")
    axes[1].set_ylabel("mean absolute value, model units")
    axes[1].legend(fontsize=8)
    axes[1].set_title("The 10 Euler steps of one call")
    save(fig, "real_call.png")


def sequence_mask() -> None:
    """The attention mask of one call, without and with depth queries, for one text length of the real call."""
    r = load("real_model.json")["one_call"]["tokens"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2))
    for ax, q in zip(axes, (0, mech.DEPTH_QUERIES)):
        lay = mech.sequence_layout(depth_queries=q)
        prefix = lay["prefix"]
        pad = np.ones((1, prefix + lay["suffix"]), bool)
        pad[0, prefix - lay["text"] + r["text_real"]:prefix] = False
        allowed = mech.make_att_2d_masks(pad, mech.block_flags(prefix, mech.CHUNK)[None])
        if q:
            allowed = mech.depth_query_mask(allowed, 64, q, prefix, np.ones((1, 3), bool))
        ax.imshow(allowed[0], cmap="Greys", interpolation="nearest")
        edges = [64, 128, 192] + ([192 + q, 192 + 2 * q, 192 + 3 * q] if q else []) + [prefix, prefix + 1]
        for x in edges:
            ax.axhline(x - 0.5, color=UNCERTAINTY, lw=0.4)
            ax.axvline(x - 0.5, color=UNCERTAINTY, lw=0.4)
        ax.set_title(f"{'with' if q else 'without'} depth queries: {allowed.shape[1]} tokens\n"
                     f"{r['text_real']} real text tokens of 72; black = can read", fontsize=9)
        ax.set_xlabel("key token j")
        ax.set_ylabel("query token i")
    save(fig, "sequence_mask.png")


def beta_sampler() -> None:
    b = load("beta_sampler.json")
    h = b["histogram"]
    edges = np.array(h["edges"])
    mid = (edges[1:] + edges[:-1]) / 2
    fig, ax = plt.subplots(figsize=(6, 3.4))
    ax.bar(mid, h["upstream"], width=0.048, color=WEIGHT, alpha=0.6, label=f"upstream sample_beta (mean "
           f"{b['upstream']['mean']:.3f})")
    ax.step(edges, [h["exact"][0]] + h["exact"], where="pre", color=GRAY, lw=2,
            label=f"Beta(1.5, 1) (mean {b['exact']['mean']:.3f})")
    ax.set_xlabel("sampled value (time = 0.999 value + 0.001)")
    ax.set_ylabel("density")
    ax.set_title(f"Training time sampler, {b['n']:,} draws: KS distance {b['upstream']['ks_to_beta']:.3f}", fontsize=10)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, "beta_sampler.png")


def tiny_results() -> None:
    r = load("tiny_training.json")
    runs = r["runs"]
    names = list(r["variants"])

    def mean(name, path):
        vals = []
        for run in runs:
            if run["config"]["name"] != name:
                continue
            node = run["eval"]
            for key in path:
                node = node[key]
            vals.append(node)
        return float(np.mean(vals)), float(np.min(vals)), float(np.max(vals))

    def each(name, path):
        out = []
        for run in runs:
            if run["config"]["name"] == name:
                node = run["eval"]
                for key in path:
                    node = node[key]
                out.append(node)
        return out

    seeds = len(each("base", ("closed_loop", "execute_4", "success_rate")))
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    ax = axes[0]
    rates = [mean(n, ("closed_loop", "execute_4", "success_rate")) for n in names]
    ax.bar(names, [m for m, _, _ in rates], color=[STATE] + [MODEL] * (len(names) - 1), alpha=0.55)
    for i, n in enumerate(names):
        v = each(n, ("closed_loop", "execute_4", "success_rate"))
        ax.scatter(np.full(len(v), i) + np.linspace(-0.2, 0.2, len(v)), v, color=GRAY, s=14, zorder=3)
    ax.set_ylim(0, 1)
    ax.set_ylabel("closed-loop success (k = 4)")
    ax.set_title(f"Variants: one change each (bar: mean, dots: {seeds} seeds)", fontsize=9)
    ax.tick_params(axis="x", rotation=30)
    ax = axes[1]
    ks = [1, 2, 4, 8, 12]
    ax.plot(ks, [mean("base", ("closed_loop", f"execute_{k}", "success_rate"))[0] for k in ks], "o-", color=STATE,
            label="no push")
    pk = [2, 4, 12]
    ax.plot(pk, [mean("base", ("closed_loop", f"push_at_8_execute_{k}", "success_rate"))[0] for k in pk], "s--",
            color=UNCERTAINTY, label="bell pushed at step 8")
    ax.plot(pk, [mean("base", ("closed_loop", f"switch_at_6_execute_{k}", "success_rate"))[0] for k in pk], "^:",
            color=DATA, label="prompt changes at step 6")
    ax.set_xlabel("actions run per call k (chunk H = 12)")
    ax.set_ylabel(f"success (base, mean of {seeds} seeds)")
    ax.set_ylim(0, 1)
    ax.legend(fontsize=8)
    ax.set_title("Chunk length in closed loop", fontsize=9)
    ax = axes[2]
    steps = [1, 2, 3, 5, 10, 20]
    for n, color in (("base", STATE), ("l2", UNCERTAINTY), ("no_ada", MODEL), ("exact_beta", WEIGHT),
                     ("depth", DATA)):
        ax.plot(steps, [mean(n, ("open_loop", f"steps_{s}"))[0] for s in steps], "o-", color=color, label=n)
    ax.set_xscale("log")
    ax.set_xticks(steps, [str(s) for s in steps])
    ax.set_xlabel("denoising steps N")
    ax.set_ylabel("open-loop error (robot units)")
    ax.legend(fontsize=8)
    ax.set_title(f"Open-loop error against steps (mean of {seeds} seeds)", fontsize=9)
    fig.tight_layout()
    save(fig, "tiny_results.png")


def toy_scene() -> None:
    """One toy scene: the three camera views at the start, and the demonstration seen from the top."""
    from vla.lingbot_vla import toy_task as T

    scenes = T.make_scenes(1, np.random.default_rng(1003))
    demo = T.episodes(scenes)
    words = " ".join(T.sentence(int(scenes.arm[0]), int(scenes.color[0]), int(scenes.template[0])))
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.4))
    titles = ("top camera", "left wrist camera", "right wrist camera")
    for i, frame in enumerate((0, 12)):
        view = T.render(scenes.bells, scenes.heights, demo["hands"][:, frame])["images"][0]
        if i == 0:
            for v in range(3):
                rgb = (view[v].transpose(1, 2, 0) + 1) / 2          # red bell, blue bell, hands
                img = np.stack([rgb[..., 0], rgb[..., 2] * 0.6, rgb[..., 1]], axis=-1)
                axes[v].imshow(np.clip(img, 0, 1), origin="lower", extent=(0, 1, 0, 1) if v == 0 else None)
                axes[v].set_title(f"{titles[v]} (12 x 12)", fontsize=9)
                axes[v].set_xticks([]), axes[v].set_yticks([])
    ax = axes[3]
    a = int(scenes.arm[0])
    for c, color in ((0, "#d33"), (1, "#36c")):
        x, y = scenes.bells[0, c]
        r = T.BELL_RADIUS * (1 + T.HEIGHT_GAIN * scenes.heights[0, c])
        ax.add_patch(plt.Circle((x, y), r, color=color, alpha=0.35))
        ax.text(x, y, f"h = {scenes.heights[0, c]:.2f}", ha="center", va="center", fontsize=8)
    path = demo["hands"][0, :, a]
    ax.plot(path[:, 0], path[:, 1], "o-", color=STATE, ms=3, label="named hand, 24 steps")
    other = demo["hands"][0, :, 1 - a]
    ax.plot(other[:1, 0], other[:1, 1], "s", color=GRAY, label="other hand (holds)")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1), ax.set_aspect("equal")
    ax.set_title("top view of the demonstration", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    fig.suptitle(f'Toy task: "{words}"', fontsize=10)
    save(fig, "toy_task.png")


def main() -> None:
    for fn, needs in ((real_experiments, "real_model.json"), (real_call, "real_model.json"),
                      (sequence_mask, "real_model.json"), (beta_sampler, "beta_sampler.json"),
                      (tiny_results, "tiny_training.json"), (toy_scene, None)):
        if needs is None or (RESULTS / needs).exists():
            fn()
        else:
            print(f"[figures] skip {fn.__name__}: results/{needs} is missing")


if __name__ == "__main__":
    main()
