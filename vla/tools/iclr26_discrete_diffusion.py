"""Lesson C: forward passes against chunk quality, for autoregressive and masked discrete diffusion decoding.

Plain words. Two small transformers learn the same toy task: reach a goal and pass an obstacle on one side.
One writes the 32 action tokens one by one (32 forward passes). The other starts from 32 [MASK] tokens and fills
them in T rounds (T forward passes). This tool counts the passes and checks each decoded chunk against the task.

Run from the repository root (GPU node, or CPU with patience):
  pixi run --frozen python vla/tools/iclr26_discrete_diffusion.py
  pixi run --frozen python vla/tools/iclr26_discrete_diffusion.py --steps 300 --seeds 1 --tag smoke   # quick check
Writes vla/figures/iclr26/lesson_c_discrete_diffusion.{json,png} (with --tag X: lesson_c_discrete_diffusion_X.*).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import discrete_diffusion as dd  # noqa: E402
from vla_lab import iclr26_plot  # noqa: E402

FIG = VLA / "figures" / "iclr26"
ROUNDS = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)


def run_seed(task: dd.TwoWayReach, seed: int, steps: int, lr: float, n_eval: int, device: torch.device) -> dict:
    goal, _, _ = task.sample(n_eval, np.random.default_rng(10_000 + seed))
    out: dict = {"seed": seed}
    models = {}
    for name, causal in (("autoregressive", True), ("masked_diffusion", False)):
        torch.manual_seed(seed)
        model = dd.ChunkTransformer(task.bins, task.length, task.dim, causal).to(device)
        t0 = time.perf_counter()
        history = dd.train(model, task, steps=steps, lr=lr, seed=seed, device=device)
        out[f"{name}_train"] = {"first_loss": round(history[0], 4), "last_loss": round(float(np.mean(history[-3:])), 4),
                                "seconds": round(time.perf_counter() - t0, 1),
                                "parameters": int(sum(p.numel() for p in model.parameters()))}
        models[name] = model
    ar, md = models["autoregressive"], models["masked_diffusion"]
    out["ar_sampled"] = dd.measure(ar, task, goal, dd.decode_autoregressive)
    out["ar_greedy"] = dd.measure(ar, task, goal, dd.decode_autoregressive, greedy=True)
    out["one_shot_greedy"] = dd.measure(md, task, goal, dd.decode_masked, rounds=1, greedy=True)
    out["confidence_order"] = [dd.measure(md, task, goal, dd.decode_masked, rounds=t, order="confidence") for t in ROUNDS if t <= task.length]
    out["random_order"] = [dd.measure(md, task, goal, dd.decode_masked, rounds=t, order="random") for t in ROUNDS if t <= task.length]
    return out


def spread(values: list[float]) -> dict:
    return {"mean": float(np.mean(values)), "min": float(np.min(values)), "max": float(np.max(values))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--steps", type=int, default=12000, help="training steps per model")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--bins", type=int, default=64)
    ap.add_argument("--eval", type=int, default=1024, help="contexts per seed")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    device = dd.pick_device(args.device)
    task = dd.TwoWayReach(bins=args.bins)
    gpu = torch.cuda.get_device_name(0) if device.type == "cuda" else "none"
    print(f"[lesson C] device {device} ({gpu}), torch {torch.__version__}, L = {task.length} tokens, {task.bins} bins", flush=True)
    seeds = []
    for seed in range(args.seeds):
        seeds.append(run_seed(task, seed, args.steps, args.lr, args.eval, device))
        s = seeds[-1]
        print(f"[lesson C] seed {seed}: AR loss {s['autoregressive_train']['last_loss']}, masked loss {s['masked_diffusion_train']['last_loss']}, "
              f"AR valid {s['ar_sampled']['valid_rate']:.3f}, masked T=1 {s['confidence_order'][0]['valid_rate']:.3f}, "
              f"T=8 {next(r for r in s['confidence_order'] if r['forward_passes'] == 8)['valid_rate']:.3f}, "
              f"T=L {s['confidence_order'][-1]['valid_rate']:.3f}", flush=True)

    def row(key: str, index: int | None = None) -> dict:
        pick = [s[key] if index is None else s[key][index] for s in seeds]
        return {"forward_passes": pick[0]["forward_passes"],
                "valid_rate": spread([p["valid_rate"] for p in pick]),
                "rms_error_bins": spread([p["rms_error_bins"] for p in pick]),
                "share_left": spread([p["share_left"] for p in pick]),
                "ms_per_batch": spread([1000.0 * p["batch_seconds"] for p in pick])}

    n_rounds = len(seeds[0]["confidence_order"])
    summary = {
        "task": {"name": "TwoWayReach (ours)", "horizon": task.horizon, "dim": task.dim, "bins": task.bins, "tokens_per_chunk": task.length},
        "model": {"d_model": 128, "layers": 4, "heads": 4, "parameters": seeds[0]["autoregressive_train"]["parameters"]},
        "training": {"steps": args.steps, "batch": 256, "lr": args.lr, "seeds": args.seeds},
        "evaluation": {"contexts_per_seed": args.eval, "valid": "every token within 1 bin of the nearest chunk the task can produce",
                       "latency": "one batch of all contexts, no key-value cache for AR"},
        "device": str(device), "gpu": gpu, "torch": torch.__version__,
        "train_loss": {name: spread([s[f"{name}_train"]["last_loss"] for s in seeds]) for name in ("autoregressive", "masked_diffusion")},
        "train_seconds": {name: spread([s[f"{name}_train"]["seconds"] for s in seeds]) for name in ("autoregressive", "masked_diffusion")},
        "ar_sampled": row("ar_sampled"), "ar_greedy": row("ar_greedy"), "one_shot_greedy": row("one_shot_greedy"),
        "confidence_order": [row("confidence_order", i) for i in range(n_rounds)],
        "random_order": [row("random_order", i) for i in range(n_rounds)],
    }
    name = "lesson_c_discrete_diffusion" + (f"_{args.tag}" if args.tag else "")
    (FIG / f"{name}.json").write_text(json.dumps({"summary": summary, "per_seed": seeds}, indent=1))

    plt = iclr26_plot.pyplot()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.3))
    for ax, key, label in ((ax1, "valid_rate", "valid chunks (share)"), (ax2, "rms_error_bins", "distance to the nearest valid chunk (bins, RMS)")):
        for i, (series, text, marker) in enumerate((("confidence_order", "masked diffusion, surest tokens first", "o"),
                                                    ("random_order", "masked diffusion, random order", "s"))):
            x = [r["forward_passes"] for r in summary[series]]
            mean = np.array([r[key]["mean"] for r in summary[series]])
            ax.fill_between(x, [r[key]["min"] for r in summary[series]], [r[key]["max"] for r in summary[series]],
                            color=iclr26_plot.SERIES[i], alpha=0.12, linewidth=0)
            ax.plot(x, mean, marker=marker, color=iclr26_plot.SERIES[i], label=text)
        ar = summary["ar_sampled"]
        ax.errorbar([ar["forward_passes"]], [ar[key]["mean"]], yerr=[[ar[key]["mean"] - ar[key]["min"]], [ar[key]["max"] - ar[key]["mean"]]],
                    marker="D", markersize=10, linestyle="none", color=iclr26_plot.SERIES[2], ecolor=iclr26_plot.SERIES[2],
                    label="autoregressive, sampled (32 passes)")
        ax.set_xscale("log", base=2)
        ax.set_xticks([1, 2, 4, 8, 16, 32], ["1", "2", "4", "8", "16", "32"])
        ax.minorticks_off()
        ax.set_xlabel("forward passes per chunk of 32 tokens")
        ax.set_ylabel(label)
    ax1.set_ylim(-0.03, 1.05)
    ax2.set_yscale("log")
    ax1.set_title("More passes, more chunks that fit the task")
    ax2.set_title("Tokens fixed in the same pass can disagree")
    ax1.legend(loc="lower right")
    fig.suptitle(f"Toy task, {args.seeds} training seeds (band: min to max), {args.eval} contexts each, {summary['gpu']}",
                 fontsize=9.5, color=iclr26_plot.TEXT_2, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(FIG / f"{name}.png")

    print(json.dumps({k: summary[k] for k in ("train_loss", "train_seconds", "ar_sampled", "ar_greedy", "one_shot_greedy")}, indent=1))
    for series in ("confidence_order", "random_order"):
        for r in summary[series]:
            print(f"{series:17s} passes {r['forward_passes']:2d}  valid {r['valid_rate']['mean']:.3f} [{r['valid_rate']['min']:.3f}, {r['valid_rate']['max']:.3f}]"
                  f"  rms {r['rms_error_bins']['mean']:.2f} bins  {r['ms_per_batch']['mean']:.1f} ms/batch")


if __name__ == "__main__":
    main()
