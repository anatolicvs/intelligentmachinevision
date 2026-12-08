"""Read the TensorBoard file of one training run and report if the reward rises (ours).

Usage:
  RUN=$IMV_DATA/rp1/runs/logs/rsl_rl/rp1_24dof_flat/2026-11-28_23-59-00
  $IMV_DATA/rp1/train_ws/roboparty_train/.venv/bin/python \
      integrations/rp1/train_report.py --run "$RUN" --job 26016936

Outputs: integrations/rp1/results/train_proof.json, integrations/rp1/figures/rp1_train_reward.png
Needs: tensorboard, numpy, matplotlib. No simulator.
The exit status is 0 if the mean reward of the last tenth of the run is above the first tenth.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import pathlib

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
TAGS = {
    "mean_reward": "Train/mean_reward",
    "mean_episode_length": "Train/mean_episode_length",
    "track_lin_vel_xy_exp": "Episode_Reward/track_lin_vel_xy_exp",
    "track_ang_vel_z_exp": "Episode_Reward/track_ang_vel_z_exp",
    "termination_penalty": "Episode_Reward/termination_penalty",
    "action_std": "Policy/mean_std",
    "steps_per_second": "Perf/total_fps",
}


def read_scalars(run: pathlib.Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Tag -> (iteration, value) from all event files of the run directory."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    files = sorted(glob.glob(str(run / "events.out.tfevents.*")))
    if not files:
        raise FileNotFoundError(f"no TensorBoard event file in {run}")
    for path in files:
        events = EventAccumulator(path, size_guidance={"scalars": 0})
        events.Reload()
        available = set(events.Tags()["scalars"])
        for key, tag in TAGS.items():
            if tag in available:
                rows = events.Scalars(tag)
                out[key] = (np.array([r.step for r in rows]), np.array([r.value for r in rows], dtype=np.float64))
    return out


def tenth_means(values: np.ndarray) -> tuple[float, float]:
    """Mean of the first tenth and of the last tenth of a series (at least one sample each)."""
    n = max(1, len(values) // 10)
    return float(np.mean(values[:n])), float(np.mean(values[-n:]))


UPSTREAM_ITERATIONS = 9001   # robolab/robolab/tasks/direct/base/agents/rp1_agent_cfg.py:19


def build_report(run: pathlib.Path, scalars: dict, meta: dict) -> dict:
    report = {"generated_by": "integrations/rp1/train_report.py", "run_directory": str(run), **meta, "series": {}}
    for key, (steps, values) in scalars.items():
        first, last = tenth_means(values)
        report["series"][key] = {
            "tag": TAGS[key], "samples": int(len(values)),
            "first_iteration": int(steps[0]), "last_iteration": int(steps[-1]),
            "first_tenth_mean": first, "last_tenth_mean": last,
            "min": float(values.min()), "max": float(values.max()),
        }
    reward = report["series"].get("mean_reward")
    report["reward_rises"] = bool(reward and reward["last_tenth_mean"] > reward["first_tenth_mean"])
    report["checkpoints"] = sorted(p.name for p in run.glob("model_*.pt"))
    report["exported"] = sorted(p.name for p in (run / "exported").glob("*")) if (run / "exported").is_dir() else []
    report["status"] = "training path verified" if report["reward_rises"] else "reward did not rise"
    iterations = reward["last_iteration"] + 1 if reward else 0
    report["full_length"] = iterations >= UPSTREAM_ITERATIONS
    report["note"] = ("The upstream run length. The sim-to-sim test of the exported file says how well the policy "
                      "walks, not this report." if report["full_length"] else
                      "A short run. It proves that the training path works on this cluster. "
                      "It is not a trained policy.")
    return report


def plot(scalars: dict, out: pathlib.Path, title: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    panels = [("mean_reward", "mean reward of one episode"), ("mean_episode_length", "mean episode length [steps]"),
              ("track_lin_vel_xy_exp", "reward term: linear velocity tracking"),
              ("termination_penalty", "reward term: termination penalty")]
    panels = [(key, label) for key, label in panels if key in scalars]
    figure, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.4))
    for axis, (key, label) in zip(np.atleast_1d(axes), panels):
        steps, values = scalars[key]
        axis.plot(steps, values, color="#1f5fbf", linewidth=1.3)
        axis.set_xlabel("PPO iteration")
        axis.set_title(label, fontsize=10)
        axis.grid(alpha=0.3)
    figure.suptitle(title, fontsize=11)
    figure.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(out, dpi=120)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", type=pathlib.Path, required=True, help="run directory with events.out.tfevents.*")
    parser.add_argument("--job", default=os.environ.get("SLURM_JOB_ID", ""), help="Slurm job id, for the report")
    parser.add_argument("--task", default="RP1-Flat")
    parser.add_argument("--num-envs", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu", default="")
    parser.add_argument("--train-seconds", type=float, default=0.0)
    parser.add_argument("--out", type=pathlib.Path, default=HERE / "results" / "train_proof.json")
    parser.add_argument("--figure", type=pathlib.Path, default=HERE / "figures" / "rp1_train_reward.png")
    args = parser.parse_args()

    scalars = read_scalars(args.run)
    meta = {"slurm_job": args.job, "task": args.task, "num_envs": args.num_envs, "seed": args.seed,
            "gpu": args.gpu, "train_seconds": args.train_seconds}
    report = build_report(args.run, scalars, meta)
    title = f"{args.task}, upstream robolab task, Slurm job {args.job or 'local'}, {args.num_envs} worlds"
    plot(scalars, args.figure, title)
    report["figure"] = str(args.figure)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    reward = report["series"].get("mean_reward", {})
    print(f"[rp1_train_report] iterations {reward.get('first_iteration')}..{reward.get('last_iteration')}  "
          f"mean reward first tenth {reward.get('first_tenth_mean', float('nan')):.3f}  "
          f"last tenth {reward.get('last_tenth_mean', float('nan')):.3f}  status: {report['status']}")
    print(f"[rp1_train_report] wrote {args.out} and {args.figure}")
    raise SystemExit(0 if report["reward_rises"] else 1)


if __name__ == "__main__":
    main()
