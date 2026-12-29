"""Does the normalization blow up a value that never changes? Run it on a dataset before the training.

    $IMV_DATA/openpi/venv/bin/python -m real2sim2real.r2s2r.norm_check --out FILE NAME=REPO_ID[:TRAIN_LOG...] ...

pi0.5 scales each state and action value with its own 1 % and 99 % quantile: z = 2 (x - q01) / (q99 - q01) - 1. A joint that
stands still has a range of a few micrometres, so a tiny shift becomes a huge z. The squared error of the training then
belongs to that shift. `extra_loss` is the part of the mean training loss that the outliers cause if the network does not
predict them: mean of z^2 over the action chunk and the padded action width. Compare it with the logged loss.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HORIZON, WIDTH = 10, 32  # action steps per chunk, action width of pi0.5 after padding
LIMIT = 5.0              # |z| above this counts as an outlier; ordinary values of our data stay below 3
NAMES = ("base x", "base y", "base heading", *(f"arm joint {i}" for i in range(1, 8)), "gripper")  # TidyBot


def scale(x: np.ndarray, q01: np.ndarray, q99: np.ndarray) -> np.ndarray:
    return (x - q01) / (q99 - q01 + 1e-6) * 2 - 1


def chunks(actions: np.ndarray, state: np.ndarray, delta_dims: int) -> np.ndarray:
    """(frames, HORIZON, dims): the actions from each frame on. The first delta_dims are changes from the state."""
    t = np.arange(len(actions))[:, None] + np.arange(HORIZON)
    out = actions[np.minimum(t, len(actions) - 1)].astype(float)
    out[..., :delta_dims] -= state[:, None, :delta_dims]
    return out


def check(episodes: list[tuple[np.ndarray, np.ndarray]], q01: np.ndarray, q99: np.ndarray, delta_dims: int) -> dict:
    """episodes: (actions, state) per episode. q01, q99: action quantiles that the training uses."""
    peak, raw, frames, hit_frames, hit_episodes, extra = np.zeros(len(q01)), np.zeros(len(q01)), 0, 0, 0, 0.0
    for actions, state in episodes:
        c = chunks(actions, state, delta_dims)
        z = np.abs(scale(c, q01, q99))
        out = z > LIMIT
        peak, raw = np.maximum(peak, z.max((0, 1))), np.maximum(raw, np.abs(c).max((0, 1)))
        frames += len(z)
        hit_frames += int(out.any((1, 2)).sum())
        hit_episodes += bool(out.any())
        extra += float((z ** 2 * out).sum()) / (HORIZON * WIDTH)
    return {"episodes": len(episodes), "frames": frames, "range": (q99 - q01).tolist(), "largest_z": peak.tolist(),
            "largest_action": raw.tolist(), "outlier_dims": np.flatnonzero(peak > LIMIT).tolist(), "outlier_frames": hit_frames,
            "outlier_episodes": hit_episodes, "extra_loss": extra / frames}


def losses(log: Path, first_step: int = 5000) -> dict:
    """Logged loss (means of 100 steps) in the second half of a training."""
    text = log.read_text(errors="ignore").replace("\r", "\n")
    v = np.array([float(x) for s, x in re.findall(r"Step (\d+): .*?loss=([0-9.]+)", text) if int(s) >= first_step])
    return {"windows": len(v), "windows_above_0.01": int((v > 0.01).sum()), "mean": float(v.mean()),
            "lowest": float(v.min()), "highest": float(v.max())}


def load(root: Path, repo_id: str) -> list[tuple[np.ndarray, np.ndarray]]:
    import pyarrow.parquet as pq

    def one(f):
        t = pq.read_table(f, columns=["actions", "state"])
        return np.array(t["actions"].to_pylist()), np.array(t["state"].to_pylist())
    with ThreadPoolExecutor(16) as pool:
        return list(pool.map(one, sorted((root / "hf_home/lerobot" / repo_id / "data").rglob("*.parquet"))))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", nargs="+", metavar="NAME=REPO_ID[:TRAIN_LOG...]")
    ap.add_argument("--config", default="pi05_r2s_tidybot_lora")
    ap.add_argument("--delta-dims", type=int, default=10)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    root = Path(os.environ.get("OPENPI_ROOT", Path(os.environ["IMV_DATA"]) / "openpi"))
    out = {"names": NAMES, "limit": LIMIT, "data": {}}
    for item in a.data:
        name, spec = item.split("=", 1)
        repo_id, *logs = spec.split(":")
        stats = json.loads((root / "r2s/assets" / a.config / repo_id / "norm_stats.json").read_text())["norm_stats"]
        episodes = load(root, repo_id)
        dims = episodes[0][0].shape[1]
        q01, q99 = (np.array(stats["actions"][k])[:dims] for k in ("q01", "q99"))
        out["data"][name] = {**check(episodes, q01, q99, a.delta_dims), "logged_loss": [losses(Path(f)) for f in logs]}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
