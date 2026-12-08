"""Open-loop test of trained CompVLA checkpoints on demonstrations (ours). Needs a GPU and the CompVLA venv.

    $COMPVLA_HOME/venv/bin/python integrations/compvla/open_loop_eval.py --run full --task Erase

For each saved checkpoint of a run, the policy gets stored frames and predicts a chunk of 25 actions.
The tool compares each chunk with the actions of the demonstration, in physical units.
The robot does not move, so each number is a prediction error and not a success rate.

Two sets of frames:
  heldout  the episodes of the release that the training never reads (7 to 15 for each task)
  train    the first episodes of the training set, as many as the held-out set has

Two baselines without a model, on the held-out frames:
  no_contact   the recorded motion with full stiffness and no displacement: a perfect position-only policy
  mean_action  the mean action of the training set: a policy that ignores its input

Output: integrations/compvla/results/open_loop_<run>_<task>.json and figures/open_loop_<run>_<task>.png.
Errors are means over episodes with a 95 % bootstrap interval over episodes (vla/vla_lab/open_loop_eval.py).
Options: --help. The job script slurms/compvla_train.sh calls this tool after the training of a task.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO / "vla"))
sys.path.insert(0, str(REPO / "third_party" / "CompVLA"))

import open_loop_metrics as om  # noqa: E402
from vla_lab.open_loop_eval import bootstrap_ci, episode_means  # noqa: E402

CHUNK = 25
FPS = 10


def default_home() -> Path:
    data = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
    return Path(os.environ.get("COMPVLA_HOME", data / "compvla"))


def load_frames(root: Path, task: str, episodes: int | None, stride: int):
    """A data set with chunks of 25 future actions, and the frames to test: each ``stride``-th frame of the first episodes.

    episodes: how many episodes to take, None for all. Returns (data set, frame indices, episode count, frame count).
    The episode filter of LeRobot v0.4.3 fails on these data sets (a column-order error in load_nested_dataset),
    so this function loads the whole data set and takes the frame ranges from the episode table.
    """
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(task, root=root / task, video_backend="pyav",
                             delta_timestamps={"action": [i / FPS for i in range(CHUNK)]})
    count = dataset.num_episodes if episodes is None else min(episodes, dataset.num_episodes)
    indices, frames = [], 0
    for episode in range(count):
        row = dataset.meta.episodes[episode]
        first, last = int(row["dataset_from_index"]), int(row["dataset_to_index"])
        indices.extend(range(first, last, stride))
        frames += last - first
    return dataset, indices, count, frames


def collect(dataset, indices, batch_size: int, workers: int, policy=None, preprocessor=None, postprocessor=None, seed: int = 0):
    """Recorded chunks of the frames and, with a policy, its predicted chunks and its training loss on them."""
    import torch

    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(dataset, indices), batch_size=batch_size, num_workers=workers)
    recorded, pad, episode, predicted, losses = [], [], [], [], []
    torch.manual_seed(seed)
    for batch in loader:
        recorded.append(batch["action"].numpy())
        pad.append(batch["action_is_pad"].numpy())
        episode.append(batch["episode_index"].numpy())
        if policy is None:
            continue
        inputs = preprocessor(batch)
        with torch.no_grad():
            _, parts = policy.forward(inputs)
            chunk = postprocessor(policy.predict_action_chunk(inputs))
        losses.append([parts["loss_vel"], parts.get("loss_cp", float("nan"))])
        predicted.append(chunk.float().cpu().numpy())
    out = {"recorded": np.concatenate(recorded), "pad": np.concatenate(pad), "episode": np.concatenate(episode)}
    if policy is not None:
        out["predicted"] = np.concatenate(predicted)
        out["loss_action_expert"], out["loss_compliance_expert"] = np.mean(losses, axis=0).tolist()
    return out


def summarize(predicted: np.ndarray, data: dict) -> dict:
    """Each error as a mean over episodes with a bootstrap interval, and the contact counts."""
    errors = om.chunk_errors(predicted, data["recorded"], data["pad"])
    summary = {}
    for name, values in errors.items():
        _, per_episode = episode_means(values, data["episode"])
        summary[name] = {**bootstrap_ci(per_episode), "unit": om.ERROR_UNITS[name]}
    summary["contact"] = om.contact_counts(predicted, data["recorded"], data["pad"])
    return summary


def load_policy(checkpoint: Path, device: str):
    from lerobot.policies.factory import make_pre_post_processors
    from models.compvla import CompVLAPolicy

    policy = CompVLAPolicy.from_pretrained(checkpoint)
    policy.to(device).eval()
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy.config, pretrained_path=str(checkpoint),
        preprocessor_overrides={"device_processor": {"device": device}})
    return policy, preprocessor, postprocessor


def plot(out: dict, path: Path) -> None:
    from vla_lab import iclr26_plot

    plt = iclr26_plot.pyplot()
    steps = sorted(int(s) for s in out["checkpoints"])
    no_contact, mean_action = "recorded motion, no contact output", "mean action of the training set"
    panels = (("force", "force error (N)", 1.0, "no_contact", no_contact),
              ("displacement", "displacement error (mm)", 1000.0, "no_contact", no_contact),
              ("linear_velocity", "linear velocity error (mm/s)", 1000.0, "mean_action", mean_action))
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.3))
    for ax, (name, label, scale, reference, reference_label) in zip(axes, panels):
        for split, color, marker in (("heldout", iclr26_plot.SERIES[0], "o"), ("train", iclr26_plot.SERIES[1], "s")):
            rows = [out["checkpoints"][f"{s:06d}"][split][name] for s in steps]
            mean = np.array([r["mean"] for r in rows]) * scale
            ax.plot(steps, mean, color=color, marker=marker, label=f"{split} episodes")
            if split == "heldout":
                ax.fill_between(steps, [r["low"] * scale for r in rows], [r["high"] * scale for r in rows], color=color, alpha=0.15, linewidth=0)
        baseline = out["baselines"][reference][name]["mean"] * scale
        ax.axhline(baseline, color=iclr26_plot.TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(f"baseline: {reference_label}", (steps[-1], baseline), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", color=iclr26_plot.TEXT_2, fontsize=8.5)
        ax.set_xlabel("training step")
        ax.set_ylabel(label)
        ax.set_ylim(bottom=0.0)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle(f"CompVLA, task {out['task']}, run {out['run']}: open-loop error of each checkpoint (band: 95 % interval over held-out episodes)",
                 x=0.01, ha="left", fontsize=11.0, fontweight="bold")
    fig.tight_layout(rect=(0, 0.08, 1, 0.94))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", default="full", help="name of the training run (slurms/compvla_train.sh: RUN)")
    parser.add_argument("--task", required=True, choices=["Erase", "Pivot", "PnP", "Dispense"])
    parser.add_argument("--home", type=Path, default=default_home())
    parser.add_argument("--steps", default="all", help='"all", "last" or step numbers with commas')
    parser.add_argument("--stride", type=int, default=5, help="test each stride-th frame (default 5: 2 frames per second)")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    import torch

    run_dir = args.home / "train_results" / args.run / args.task
    checkpoints = sorted(p for p in (run_dir / "checkpoints").glob("[0-9]*") if (p / "pretrained_model" / "model.safetensors").is_file())
    if args.steps == "last":
        checkpoints = checkpoints[-1:]
    elif args.steps != "all":
        wanted = {int(s) for s in args.steps.split(",")}
        checkpoints = [p for p in checkpoints if int(p.name) in wanted]
    if not checkpoints:
        print(f"[compvla_open_loop] no checkpoint in {run_dir}/checkpoints")
        return 1

    heldout, heldout_idx, heldout_episodes, heldout_frames = load_frames(
        args.home / "datasets" / "lerobot_heldout", args.task, None, args.stride)
    train, train_idx, train_episodes, train_frames = load_frames(
        args.home / "datasets" / "lerobot", args.task, heldout_episodes, args.stride)
    train_mean = np.asarray(train.meta.stats["action"]["mean"], dtype=float)
    out: dict = {
        "run": args.run, "task": args.task, "instruction": heldout[0]["task"],
        "chunk_steps": CHUNK, "fps": FPS, "frame_stride": args.stride, "sample_seed": 0, "denoising_steps": None,
        "heldout": {"episodes": heldout_episodes, "frames": heldout_frames, "tested_frames": len(heldout_idx)},
        "train": {"episodes": train_episodes, "frames": train_frames, "tested_frames": len(train_idx),
                  "note": "the first episodes of the training set, as many as the held-out set has"},
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "checkpoints": {}, "baselines": {},
    }
    plain = collect(heldout, heldout_idx, args.batch, args.workers)
    out["baselines"]["no_contact"] = summarize(om.no_contact_baseline(plain["recorded"]), plain)
    out["baselines"]["mean_action"] = summarize(om.mean_action_baseline(plain["recorded"], train_mean), plain)
    label_force = np.linalg.norm(om.commanded_force(plain["recorded"]), axis=-1)
    out["heldout"]["label_force_mean_newton"] = float(om.masked_mean(label_force, plain["pad"]).mean())

    for checkpoint in checkpoints:
        start = time.time()
        policy, preprocessor, postprocessor = load_policy(checkpoint / "pretrained_model", args.device)
        out["denoising_steps"] = policy.config.num_inference_steps
        row = {}
        for split, dataset, indices in (("heldout", heldout, heldout_idx), ("train", train, train_idx)):
            data = collect(dataset, indices, args.batch, args.workers, policy, preprocessor, postprocessor)
            row[split] = summarize(data["predicted"], data)
            row[split]["loss_action_expert"] = data["loss_action_expert"]
            row[split]["loss_compliance_expert"] = data["loss_compliance_expert"]
        row["seconds"] = round(time.time() - start, 1)
        out["checkpoints"][checkpoint.name] = row
        print(f"[compvla_open_loop] {args.task} step {checkpoint.name}: held-out force error "
              f"{row['heldout']['force']['mean']:.2f} N (no-contact baseline {out['baselines']['no_contact']['force']['mean']:.2f} N), "
              f"linear velocity error {1000 * row['heldout']['linear_velocity']['mean']:.1f} mm/s, {row['seconds']} s", flush=True)
        del policy
        torch.cuda.empty_cache()

    target = args.out or HERE / "results" / f"open_loop_{args.run}_{args.task}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=1) + "\n")
    plot(out, HERE / "figures" / f"open_loop_{args.run}_{args.task}.png")
    print(f"[compvla_open_loop] wrote {target.relative_to(REPO) if target.is_relative_to(REPO) else target}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
