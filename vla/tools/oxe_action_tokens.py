"""Open X-Embodiment data -> RT-style action tokens: load a LeRobot port of an OXE dataset, tokenize, measure.

Plain words. RT-1-X and RT-2-X train on Open X-Embodiment (OXE): robot episodes from many labs in one format.
Hugging Face hosts LeRobot copies of many OXE datasets. This tool reads the actions of one of them, cuts each
dimension into 256 bins like RT-1 / RT-2, and reports what the bins cost in precision.

Default dataset: lerobot/utokyo_xarm_pick_and_place (Apache-2.0, 102 episodes, 7490 frames, 10 Hz, 0.12 GB).
Mirror: /data/dust/group/it/crystalsfirst/aytac/oxe/utokyo_xarm_pick_and_place
Run:  third_party/mujoco_playground/.venv/bin/python vla/tools/oxe_action_tokens.py
Needs pyarrow and numpy (both in that venv). Writes vla/figures/oxe/oxe_action_tokens.{json,png}.

An angle check: `--wrap-dim 3` maps dimension 3 from -pi..pi to 0..2 pi before it makes the bins, and writes
vla/figures/oxe/oxe_action_tokens_wrap3.{json,png}. Dimension 3 of the default dataset is an angle near pi. Its raw
values sit at the two ends of the range and use 38 of the 256 bins. After the wrap they use all 256.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import rt_action_tokens as rt  # noqa: E402

DEFAULT = "/data/dust/group/it/crystalsfirst/aytac/oxe/utokyo_xarm_pick_and_place"


def load_actions(root: str):
    table = pq.read_table(sorted(glob.glob(f"{root}/data/chunk-*/*.parquet")), columns=["action", "episode_index"])
    actions = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
    episodes = np.asarray(table.column("episode_index").to_numpy())
    return actions, episodes


def token_runs(tokens: np.ndarray) -> list[list[int]]:
    """The used tokens as runs of neighbours: [[first, last], ...]. Two runs at 0 and at 255 show a wrapped angle."""
    used = np.unique(tokens).tolist()
    runs = [[used[0], used[0]]]
    for t in used[1:]:
        if t == runs[-1][1] + 1:
            runs[-1][1] = t
        else:
            runs.append([t, t])
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DEFAULT)
    ap.add_argument("--percentile", type=float, default=1.0, help="bounds = [q, 100 - q] percentiles per dimension")
    ap.add_argument("--wrap-dim", type=int, default=None, help="map this dimension from -pi..pi to 0..2 pi first (an angle near pi)")
    args = ap.parse_args()
    info = json.loads(Path(args.root, "meta/info.json").read_text())
    actions, episodes = load_actions(args.root)
    if args.wrap_dim is not None:
        actions[:, args.wrap_dim] = np.mod(actions[:, args.wrap_dim], 2.0 * np.pi)
    low, high = rt.bounds_from_data(actions, args.percentile)
    tokens = rt.tokenize(actions, low, high)
    recon = rt.detokenize(tokens, low, high)
    inside = (actions >= low) & (actions <= high)
    err = np.abs(recon - actions)
    out = {
        "dataset": Path(args.root).name, "codebase_version": info["codebase_version"], "fps": info["fps"],
        "episodes": int(len(np.unique(episodes))), "frames": int(len(actions)), "action_dim": int(actions.shape[1]),
        "bounds_percentile": args.percentile,
        "low": low.round(5).tolist(), "high": high.round(5).tolist(),
        "bin_width": rt.max_round_trip_error(low, high).round(6).tolist(),
        "clipped_fraction_per_dim": (1 - inside.mean(axis=0)).round(4).tolist(),
        "mean_abs_error_inside_per_dim": [round(float(err[:, d][inside[:, d]].mean()), 6) for d in range(actions.shape[1])],
        "mean_abs_error_relative_to_std": (err.mean(axis=0) / (actions.std(axis=0) + 1e-12)).round(4).tolist(),
        "distinct_tokens_used_per_dim": [int(len(np.unique(tokens[:, d]))) for d in range(actions.shape[1])],
        "token_runs_used_per_dim": [token_runs(tokens[:, d]) for d in range(actions.shape[1])],
        "wrapped_dim": args.wrap_dim,
        "example_rt2_strings": [rt.to_text(0, tokens[i]) for i in (0, len(tokens) // 2, len(tokens) - 1)],
    }
    fig_dir = VLA / "figures" / "oxe"
    fig_dir.mkdir(parents=True, exist_ok=True)
    name = "oxe_action_tokens" + ("" if args.wrap_dim is None else f"_wrap{args.wrap_dim}")
    (fig_dir / f"{name}.json").write_text(json.dumps(out, indent=1))
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_imv")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, actions.shape[1], figsize=(2.3 * actions.shape[1], 2.8), dpi=120, sharey=True)
    for d, ax in enumerate(axes):
        ax.hist(tokens[:, d], bins=64, range=(0, 255), color="#2563eb")
        ax.set_title(f"dim {d}\n{out['distinct_tokens_used_per_dim'][d]} bins used", fontsize=8)
        ax.set_xlabel("token", fontsize=8)
    axes[0].set_ylabel("frames")
    fig.suptitle(f"{out['dataset']}: RT-style 256-bin action tokens ({out['frames']} frames)", fontsize=9)
    fig.tight_layout()
    fig.savefig(fig_dir / f"{name}.png")
    print(json.dumps({k: v for k, v in out.items() if k not in ("low", "high")}, indent=1))


if __name__ == "__main__":
    main()
