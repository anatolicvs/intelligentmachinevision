"""Reader of the OmniWorld-Game geometric-prediction benchmark (ours, written from the file layout).

One sequence folder `<uid>_split-<k>/` holds (unpacked by fetch.py):
  image/NNNNNN.png      RGB frames, 960 x 540 in this release
  depth/NNNNNN.npy      float32 depth in the units of the sequence; -1 marks an invalid pixel (sky, too near)
  intrinsics.npy        (N, 3, 3) pinhole K in pixels, OpenCV rule (pixel centre at integer + 0.5 is not used)
  camera_poses.npy      (N, 4, 4) camera-to-world matrices, OpenCV axes (x right, y down, z forward)
  video.mp4             the whole sequence as one video: the input of the MP4 path of the testbed

The depth unit is relative. metadata/omniworld_game_metadata.csv gives a metric factor ("Metric Scale")
for 4 of the 49 benchmark scenes only. The convention of the poses is a measured fact, not a guess:
test_real_data.py checks it by warping the depth of one frame into another (camera-to-world fits).
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .fetch import root


@dataclass
class Sequence:
    path: Path
    uid: str
    split: int

    @property
    def name(self) -> str:
        return self.path.name

    def frame_ids(self) -> list[int]:
        return sorted(int(p.stem) for p in (self.path / "depth").glob("*.npy"))

    def intrinsics(self) -> np.ndarray:
        return np.load(self.path / "intrinsics.npy").astype(np.float64)

    def poses_c2w(self) -> np.ndarray:
        return np.load(self.path / "camera_poses.npy").astype(np.float64)

    def depth(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """(depth, valid): depth in sequence units, valid = finite and > 0."""
        d = np.load(self.path / "depth" / f"{i:06d}.npy").astype(np.float64)
        valid = np.isfinite(d) & (d > 0)
        return np.where(valid, d, 0.0), valid

    def image(self, i: int) -> np.ndarray:
        from PIL import Image
        return np.asarray(Image.open(self.path / "image" / f"{i:06d}.png").convert("RGB"))

    def video(self) -> Path:
        return self.path / "video.mp4"


def sequences(bench: Path | None = None) -> list[Sequence]:
    """All unpacked sequences, sorted by name."""
    bench = bench or root() / "bench_f200"
    out = []
    for p in sorted(bench.glob("*_split-*")):
        if p.is_dir():
            uid, split = p.name.split("_split-")
            out.append(Sequence(p, uid, int(split)))
    return out


def metric_scales(csv_path: Path | None = None) -> dict[str, float]:
    """UID -> metric factor of metadata/omniworld_game_metadata.csv (metres per sequence unit)."""
    csv_path = csv_path or root() / "raw/metadata/omniworld_game_metadata.csv"
    with open(csv_path, encoding="utf-8", newline="") as f:
        return {r["UID"]: float(r["Metric Scale"]) for r in csv.DictReader(f) if r.get("Metric Scale")}


def backproject(depth: np.ndarray, K: np.ndarray) -> np.ndarray:
    """(H, W) depth -> (H, W, 3) camera points; pixel (u, v) centre at (u + 0.5, v + 0.5) as in the upstream reader."""
    H, W = depth.shape
    u, v = np.meshgrid(np.arange(W) + 0.5, np.arange(H) + 0.5)
    x = (u - K[0, 2]) / K[0, 0] * depth
    y = (v - K[1, 2]) / K[1, 1] * depth
    return np.stack([x, y, depth], -1)


def warp_depth_error(seq: Sequence, i: int, j: int, convention: str = "c2w", stride: int = 4) -> float:
    """Median relative error between depth j and the depth of frame i moved into camera j.

    convention "c2w": poses map camera to world; "w2c": world to camera. The right one gives a small error."""
    K, T = seq.intrinsics(), seq.poses_c2w()
    if convention == "w2c":
        T = np.linalg.inv(T)
    di, vi = seq.depth(i)
    dj, vj = seq.depth(j)
    P = backproject(di, K[i])[::stride, ::stride][vi[::stride, ::stride]]
    Pw = P @ T[i][:3, :3].T + T[i][:3, 3]
    Tj = np.linalg.inv(T[j])
    Pj = Pw @ Tj[:3, :3].T + Tj[:3, 3]
    z = Pj[:, 2]
    ok = z > 1e-9
    u = K[j][0, 0] * Pj[ok, 0] / z[ok] + K[j][0, 2] - 0.5
    v = K[j][1, 1] * Pj[ok, 1] / z[ok] + K[j][1, 2] - 0.5
    ui, vi2 = np.round(u).astype(int), np.round(v).astype(int)
    H, W = dj.shape
    inside = (ui >= 0) & (ui < W) & (vi2 >= 0) & (vi2 < H)
    ui, vi2, zz = ui[inside], vi2[inside], z[ok][inside]
    has = vj[vi2, ui]
    if has.sum() < 100:
        return float("inf")
    rel = np.abs(dj[vi2[has], ui[has]] - zz[has]) / dj[vi2[has], ui[has]]
    return float(np.median(rel))
