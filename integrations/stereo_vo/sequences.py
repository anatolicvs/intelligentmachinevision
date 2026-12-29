# SPDX-License-Identifier: Apache-2.0
"""Sequence folders of the cuVSLAM lesson, seen through the KITTI layout that twin_vo reads (own code).

A cuVSLAM sequence folder (integrations/cuvslam/README.md, "Sequence folder") holds left/, right/ (8-bit gray PNG,
names 000000.png ...), frames.csv, gt.npy (world_from_left-camera, OpenCV axes) and meta.json (fx, fy, cx, cy,
baseline_m). twin_vo's kitti_runner reads SEQ/image_0/ (left) and SEQ/image_1/ (right) in name order
(third_party/Stereo_VO/twin_vo/src/kitti_runner.cpp:77-88, 116-119) and a YAML camera config
(src/stereo_config.cpp:8-61). kitti_reader also reads a KITTI poses file: 12 numbers per line.

    python -m integrations.stereo_vo.sequences --src $IMV_DATA/cuvslam/drone --out $STEREO_VO_WS/seq/drone

For each sequence this writes OUT/NAME/: image_0 and image_1 as links to the PNG folders (no copy), calib.yaml,
poses.txt (KITTI format, the truth relative to the first frame) and source.txt (the path of the source folder).
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np

YAML = """%YAML:1.0
# Written by integrations/stereo_vo/sequences.py from {meta}.
# Keys and defaults: third_party/Stereo_VO/twin_vo/include/twin_vo/stereo_config.hpp:11-28.
projection_parameters:
   fx: {fx:.9f}
   fy: {fy:.9f}
   cx: {cx:.9f}
   cy: {cy:.9f}
stereo_baseline: {baseline:.9f}
stereo_max_depth: 80.0
features_min: 300
features_max: 700
smoother_lag_frames: 10
pnp_min_inliers: 30
max_stereo_factors: 150
landmark_gate_px: 5.0
covariance_scale: 1.0
bundle_adjustment: 1
pnp_only_ransac_px: 0.5
"""


def calib_yaml(meta: dict, source: str) -> str:
    return YAML.format(meta=source, fx=meta["fx"], fy=meta["fy"], cx=meta["cx"], cy=meta["cy"],
                       baseline=meta["baseline_m"])


def kitti_poses(gt: np.ndarray) -> str:
    """KITTI poses file: the 3 x 4 matrix of inv(gt[0]) gt[i], row by row, one frame per line."""
    rel = np.linalg.inv(gt[0]) @ gt
    return "".join(" ".join(f"{x:.9e}" for x in T[:3, :].ravel()) + "\n" for T in rel)


def make_view(src: pathlib.Path, out: pathlib.Path) -> pathlib.Path:
    meta = json.loads((src / "meta.json").read_text())
    view = out / src.name
    view.mkdir(parents=True, exist_ok=True)
    for name, target in (("image_0", "left"), ("image_1", "right")):
        link = view / name
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to((src / target).resolve(), target_is_directory=True)
    (view / "calib.yaml").write_text(calib_yaml(meta, src.name + "/meta.json"))
    (view / "poses.txt").write_text(kitti_poses(np.load(src / "gt.npy")))
    (view / "source.txt").write_text(str(src.resolve()) + "\n")
    return view


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", type=pathlib.Path, required=True, help="folder of cuVSLAM sequence folders")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    args = ap.parse_args()
    folders = sorted(d for d in args.src.iterdir() if (d / "meta.json").exists() and (d / "right").is_dir())
    for d in folders:
        make_view(d, args.out)
    print(json.dumps({"sequences": len(folders), "out": str(args.out)}))


if __name__ == "__main__":
    main()
