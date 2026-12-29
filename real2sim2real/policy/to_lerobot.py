"""Recorded episodes (one npz per episode) to a LeRobot dataset that openpi trains on.

Runs in the openpi environment (lerobot 0.1.0). Only successful episodes go in. Features follow
the openpi LIBERO converter (examples/libero/convert_libero_data_to_lerobot.py): image and
wrist_image (uint8), state and actions (float32), and the instruction as the task.

    python -m real2sim2real.policy.to_lerobot --episodes DIR [DIR ...] --repo-id r2s/tidybot_tabletop
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np


def main(argv=None) -> int:
    from lerobot.common.datasets.lerobot_dataset import HF_LEROBOT_HOME, LeRobotDataset
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=Path, nargs="+", required=True, help="folders with episode_*.npz")
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--robot-type", default="tidybot")
    ap.add_argument("--writer-processes", type=int, default=5)
    ap.add_argument("--writer-threads", type=int, default=10)
    a = ap.parse_args(argv)
    files = sorted(f for d in a.episodes for f in Path(d).rglob("episode_*.npz"))
    first = np.load(files[0])
    h, w = first["exterior_rgb"].shape[1:3]
    dim_s, dim_a = first["state"].shape[1], first["actions"].shape[1]
    out = HF_LEROBOT_HOME / a.repo_id
    if out.exists():
        shutil.rmtree(out)
    ds = LeRobotDataset.create(repo_id=a.repo_id, robot_type=a.robot_type, fps=a.fps, features={
        "image": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channel"]},
        "wrist_image": {"dtype": "image", "shape": (h, w, 3), "names": ["height", "width", "channel"]},
        "state": {"dtype": "float32", "shape": (dim_s,), "names": ["state"]},
        "actions": {"dtype": "float32", "shape": (dim_a,), "names": ["actions"]},
    }, image_writer_threads=a.writer_threads, image_writer_processes=a.writer_processes)
    kept = skipped = frames = 0
    for f in files:
        with np.load(f) as z:  # an npz file decompresses an array again at each access: read each one once
            ep = {k: z[k] for k in z.files}
        if not bool(ep["success"]):
            skipped += 1
            continue
        task = str(ep["instruction"])
        for t in range(len(ep["state"])):
            ds.add_frame({"image": ep["exterior_rgb"][t], "wrist_image": ep["wrist_rgb"][t],
                          "state": ep["state"][t].astype(np.float32), "actions": ep["actions"][t].astype(np.float32),
                          "task": task})
        ds.save_episode()
        kept += 1
        frames += len(ep["state"])
    info = {"repo_id": a.repo_id, "episodes": kept, "skipped_failures": skipped, "frames": frames,
            "sources": [str(d) for d in a.episodes]}
    (out / "r2s_conversion.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info))
    return 0


if __name__ == "__main__":
    sys.exit(main())
