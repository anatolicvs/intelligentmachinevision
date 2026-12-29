"""Collect the outputs of the upstream ViPE runs into results/upstream_vipe.json. Needs the upstream environment.

    $PY -m integrations.vipe.upstream_summary RUN [RUN ...]

Each RUN is an output folder of slurms/vipe_upstream.sh; its name is the Slurm job id. A later folder replaces
settings of the same name. The file reads the upstream output files with the upstream readers
(vipe.utils.io) and computes the measures of the paper: path length, field of view, the shuttle error of
Section 4.1.2, the depth of the SLAM map and of the dense depth maps. The camera positions of each run go into
the results file, so that the figures need no upstream environment.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from integrations.vipe import camera, metrics

HERE = Path(__file__).resolve().parent
NAME = "DynamicRobot"
WIDTH, HEIGHT, FRAMES, FPS = 1920, 1088, 121, 24.0  # ffprobe of assets/examples/DynamicRobot.mp4


def _load_pose(folder: Path, name: str) -> np.ndarray | None:
    path = folder / "pose" / f"{name}.npz"
    if not path.exists():
        return None
    return np.load(path)["data"]  # (N, 4, 4) OpenCV camera-to-world


def _load_intrinsics(folder: Path, name: str) -> np.ndarray | None:
    path = folder / "intrinsics" / f"{name}.npz"
    if not path.exists():
        return None
    return np.load(path)["data"]  # (N, 4): fx, fy, cx, cy


def _rotation_from_first(c2w: np.ndarray) -> float:
    return max(camera.rotation_angle_deg(c2w[0, :3, :3], T[:3, :3]) for T in c2w)


def _direction(c2w: np.ndarray) -> list[float]:
    """Unit vector from the first to the last camera position, in the frame of camera 0 (x right, y down, z forward)."""
    d = c2w[0, :3, :3].T @ (c2w[-1, :3, 3] - c2w[0, :3, 3])
    return [round(float(v), 4) for v in d / max(np.linalg.norm(d), 1e-12)]


def _slam_map_depth(folder: Path, name: str, c2w: np.ndarray) -> dict | None:
    """Depth of the points of the SLAM map, each in the camera of its keyframe."""
    import torch

    path = folder / "vipe" / f"{name}_slam_map.pt"
    if not path.exists():
        return None
    data = torch.load(path, map_location="cpu", weights_only=False)
    xyz = data["dense_disp_xyz"].numpy()
    pack = data["dense_disp_packinfo"].numpy()  # (K, V, 2) start and count for each keyframe and view
    frames = list(data["dense_disp_frame_inds"])
    depths = []
    for k, frame in enumerate(frames):
        start, count = pack[k, 0]
        pts = xyz[start : start + count]
        w2c = np.linalg.inv(c2w[int(frame)])
        depths.append(pts @ w2c[:3, :3].T + w2c[:3, 3])
    z = np.concatenate(depths)[:, 2] if depths else np.zeros(0)
    return {
        "keyframes": len(frames),
        "keyframe_indices": [int(f) for f in frames],
        "points": int(len(xyz)),
        "depth_m_p10": float(np.percentile(z, 10)),
        "depth_m_median": float(np.median(z)),
        "depth_m_p90": float(np.percentile(z, 90)),
    }


def _dense_depth(folder: Path, name: str) -> dict | None:
    from vipe.utils import io

    path = folder / "depth" / f"{name}.zip"
    if not path.exists():
        return None
    medians, lows, highs, valid = [], [], [], []
    shape = None
    for _, depth in io.read_depth_artifacts(path):
        d = depth.float().numpy()
        shape = list(d.shape)
        ok = np.isfinite(d) & (d > 0)
        valid.append(float(ok.mean()))
        medians.append(float(np.median(d[ok])))
        lows.append(float(np.percentile(d[ok], 10)))
        highs.append(float(np.percentile(d[ok], 90)))
    out = {
        "frames": len(medians),
        "shape": shape,
        "valid_fraction_mean": float(np.mean(valid)),
        "median_depth_m_first_mid_last": [medians[0], medians[len(medians) // 2], medians[-1]],
        "median_depth_m_mean": float(np.mean(medians)),
        "median_depth_m_frame_to_frame_change_mean": float(np.mean(np.abs(np.diff(medians)))),
        "p10_depth_m_mean": float(np.mean(lows)),
        "p90_depth_m_mean": float(np.mean(highs)),
    }
    return out


def _masks(folder: Path, name: str) -> dict | None:
    """Share of the image that the instance masks cover (label > 0), and the phrases found. Sky counts as a label."""
    from vipe.utils import io

    mask_path = folder / "mask" / f"{name}.zip"
    if not mask_path.exists():
        return None
    phrases = {}
    phrase_path = folder / "mask" / f"{name}.txt"
    if phrase_path.exists():
        phrases = io.read_instance_phrases(phrase_path)
    sky = [k for k, v in phrases.items() if v == "sky"]
    any_label, objects = [], []
    for _, m in io.read_instance_artifacts(mask_path):
        m = m.numpy()
        any_label.append(float((m > 0).mean()))
        objects.append(float(((m > 0) & ~np.isin(m, sky)).mean()))
    return {
        "frames": len(any_label),
        "labeled_fraction_mean": float(np.mean(any_label)),
        "object_fraction_mean": float(np.mean(objects)),
        "object_fraction_max": float(np.max(objects)),
        "object_fraction_first_10_frames": float(np.mean(objects[:10])),
        "object_fraction_last_10_frames": float(np.mean(objects[-10:])),
        "phrases": sorted(set(phrases.values())),
    }


def summarize_run(folder: Path, name: str) -> dict:
    record = json.loads((folder / "run.json").read_text()) if (folder / "run.json").exists() else {}
    c2w = _load_pose(folder, name)
    K = _load_intrinsics(folder, name)
    out = {
        "slurm_job": record.get("slurm_job", folder.parent.name),
        "exit_code": record.get("exit_code"),
        "seconds": record.get("seconds"),
        "overrides": record.get("overrides"),
    }
    if record.get("small_priorda"):
        out["note"] = "Prior Depth Anything with its small models; metric model of the alignment: MoGe-2"
    if c2w is None or K is None:
        out["outputs"] = "missing"
        return out
    centers = c2w[:, :3, 3]
    f = float(K[0, 0])
    out.update(
        {
            "frames": int(len(c2w)),
            "fx": f,
            "fy": float(K[0, 1]),
            "cx": float(K[0, 2]),
            "cy": float(K[0, 3]),
            "vfov_deg": float(np.degrees(camera.focal_to_fov(f, HEIGHT))),
            "path_length": metrics.path_length(centers),
            "net_displacement": float(np.linalg.norm(centers[-1] - centers[0])),
            "max_rotation_from_first_deg": _rotation_from_first(c2w),
            "first_pose_offset_from_identity": float(np.abs(c2w[0] - np.eye(4)).max()),
            "net_direction_in_camera0": _direction(c2w),
            "centers": np.round(centers, 4).tolist(),
        }
    )
    info = folder / "vipe" / f"{name}_info.pkl"
    if info.exists():
        with info.open("rb") as fh:
            ba = pickle.load(fh).get("ba_residual")
        if ba is not None:
            out["ba_residual"] = float(ba)
    slam = _slam_map_depth(folder, name, c2w)
    if slam:
        out["slam_map"] = slam
    dense = _dense_depth(folder, name)
    if dense:
        out["dense_depth"] = dense
    masks = _masks(folder, name)
    if masks:
        out["masks"] = masks
    return out


def compare(runs: dict) -> dict:
    """Differences between settings, all on the same 121 frames."""

    def cen(key):
        return np.asarray(runs[key]["centers"]) if "centers" in runs.get(key, {}) else None

    out = {}
    base = cen("base")
    for key in ("nomask", "robotmask", "noprior", "fixedK", "dense", "dense_robotmask"):
        other = cen(key)
        if base is None or other is None:
            continue
        ate, scale = metrics.ate(other, base, with_scale=True)
        out[f"{key}_vs_base"] = {
            "path_length_ratio": metrics.path_length(other) / metrics.path_length(base),
            "sim3_ate_over_base_path": ate / metrics.path_length(base),
            "sim3_scale_to_base": scale,
            "vfov_difference_deg": runs[key]["vfov_deg"] - runs["base"]["vfov_deg"],
        }
    for key in ("base", "nomask", "robotmask"):
        fwd, rev = cen(key), cen(f"{key}_rev")
        if fwd is None or rev is None:
            continue
        out[f"shuttle_{key}"] = {
            "s_ate": metrics.shuttle_ate(fwd, rev[::-1]),
            "s_focal_deg": abs(runs[key]["vfov_deg"] - runs[f"{key}_rev"]["vfov_deg"]),
            "path_length_forward": metrics.path_length(fwd),
            "path_length_reversed": metrics.path_length(rev),
        }
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "upstream_vipe.json")
    a = parser.parse_args(argv)
    runs, jobs = {}, {}
    for run in a.runs:
        jobs[run.name] = (run / "gpu.txt").read_text().strip() if (run / "gpu.txt").exists() else ""
        for folder in sorted(p for p in run.iterdir() if p.is_dir() and (p / "run.json").exists()):
            name = NAME + ("_rev" if folder.name.endswith("_rev") else "")
            runs[folder.name] = summarize_run(folder, name)
    result = {
        "source": "slurms/vipe_upstream.sh",
        "slurm_jobs_gpu": jobs,
        "note_ba_residual": "always 0.0 at this commit: a default value (vipe/slam/interface.py:196) that no code sets",
        "upstream_commit": "d48641590f1431963d7b5363b7acf7dcbea6ab4d",
        "video": {"file": "assets/examples/DynamicRobot.mp4", "width": WIDTH, "height": HEIGHT, "frames": FRAMES, "fps": FPS},
        "runs": runs,
        "comparisons": compare(runs),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
