# SPDX-License-Identifier: Apache-2.0
"""Run cuVSLAM on sequence folders and score each run against the ground truth.

A sequence folder holds left/ and right/ grayscale PNG frames, frames.csv (frame, t_ns), gt.npy (N, 4, 4) with
world_from_left-camera in the OpenCV convention, meta.json (size, fx, fy, cx, cy, baseline_m) and, optionally,
imu.csv (t_ns, gyro, accel in the frame of the left camera). render.py and drone_stereo.py write this layout.

Modes:
  mono      the left camera alone (OdometryMode.Mono): the scale of the path is not observable
  stereo    both cameras (OdometryMode.Multicamera)
  inertial  both cameras and the IMU (OdometryMode.Inertial)
  slam      stereo odometry plus the SLAM back end: loop closure and pose graph; poses from get_all_slam_poses()
  imu       no camera: integrate the IMU from the true start pose and velocity (the baseline that vision corrects)

Usage, from the repository root, with the Python of the container (py.sh):
  integrations/cuvslam/py.sh -m integrations.cuvslam.track --seq DIR [DIR ...] --modes stereo mono --out results.jsonl
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import socket
import subprocess
import time

import numpy as np

from integrations.cuvslam import metrics
from integrations.vipe.drone import gt_metrics

MODES = ("mono", "stereo", "inertial", "slam", "imu")


def load_sequence(folder: pathlib.Path) -> dict:
    meta = json.loads((folder / "meta.json").read_text())
    frames = np.loadtxt(folder / "frames.csv", delimiter=",", skiprows=1, dtype=np.int64, ndmin=2)
    seq = {"folder": folder, "meta": meta, "frame": frames[:, 0], "t_ns": frames[:, 1], "gt": np.load(folder / "gt.npy")}
    if (folder / "imu.csv").exists():
        imu = np.loadtxt(folder / "imu.csv", delimiter=",", skiprows=1, ndmin=2)
        seq["imu_t_ns"], seq["gyro"], seq["accel"] = imu[:, 0].astype(np.int64), imu[:, 1:4], imu[:, 4:7]
    return seq


def make_rig(meta: dict, mode: str):
    import cuvslam

    def camera(x_offset: float):
        return cuvslam.Camera(size=(meta["width"], meta["height"]), principal=(meta["cx"], meta["cy"]),
                              focal=(meta["fx"], meta["fy"]),
                              rig_from_camera=cuvslam.Pose(rotation=[0, 0, 0, 1], translation=[x_offset, 0, 0]))

    cameras = [camera(0.0)] if mode == "mono" else [camera(0.0), camera(meta["baseline_m"])]
    imus = []
    if mode == "inertial":
        noise = meta["imu_noise"]
        imus = [cuvslam.ImuCalibration(rig_from_imu=cuvslam.Pose(rotation=[0, 0, 0, 1], translation=[0, 0, 0]),
                                       frequency=float(meta["imu_hz"]), **noise)]
    return cuvslam.Rig(cameras, imus)


def make_tracker(meta: dict, mode: str):
    import cuvslam

    odometry_mode = {"mono": cuvslam.Tracker.OdometryMode.Mono, "inertial": cuvslam.Tracker.OdometryMode.Inertial}.get(
        mode, cuvslam.Tracker.OdometryMode.Multicamera)
    cfg = cuvslam.Tracker.OdometryConfig(async_sba=False, rectified_stereo_camera=mode != "mono",
                                         odometry_mode=odometry_mode)
    slam_cfg = cuvslam.Tracker.SlamConfig(sync_mode=True) if mode == "slam" else None
    return cuvslam.Tracker(make_rig(meta, mode), cfg, slam_cfg)


def _pose_matrix(pose) -> np.ndarray:
    return metrics.pose_from_tq(np.asarray(pose.translation), np.asarray(pose.rotation))


def read_gray(path: pathlib.Path) -> np.ndarray:
    from PIL import Image
    return np.ascontiguousarray(np.asarray(Image.open(path).convert("L")))


def run_cuvslam(seq: dict, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """Estimated world_from_left-camera of each frame (NaN where cuVSLAM gives no pose) and the time of each call."""
    import cuvslam

    tracker = make_tracker(seq["meta"], mode)
    n = len(seq["t_ns"])
    est = np.full((n, 4, 4), np.nan)
    ms = np.zeros(n)
    k_imu = 0
    # Mono on a drone sequence reads the decoded H.264 frames: the same input as ViPE, so the comparison is fair.
    left_dir = "left_video" if mode == "mono" and (seq["folder"] / "left_video").is_dir() else "left"
    for i, (frame, t_ns) in enumerate(zip(seq["frame"], seq["t_ns"])):
        if mode == "inertial":
            while k_imu < len(seq["imu_t_ns"]) and seq["imu_t_ns"][k_imu] <= t_ns:
                m = cuvslam.ImuMeasurement()
                m.timestamp_ns = int(seq["imu_t_ns"][k_imu])
                m.angular_velocities = seq["gyro"][k_imu]
                m.linear_accelerations = seq["accel"][k_imu]
                tracker.register_imu_measurement(0, m)
                k_imu += 1
        images = [read_gray(seq["folder"] / left_dir / f"{frame:06d}.png")]
        if mode != "mono":
            images.append(read_gray(seq["folder"] / "right" / f"{frame:06d}.png"))
        start = time.perf_counter()
        estimate, _ = tracker.track(int(t_ns), images)
        ms[i] = 1e3 * (time.perf_counter() - start)
        if estimate.world_from_rig is not None:
            est[i] = _pose_matrix(estimate.world_from_rig.pose)
    if mode == "slam":
        by_time = {int(p.timestamp_ns): _pose_matrix(p.pose) for p in tracker.get_all_slam_poses()}
        est = np.stack([by_time.get(int(t), np.full((4, 4), np.nan)) for t in seq["t_ns"]])
    return est, ms


def run_imu(seq: dict) -> tuple[np.ndarray, np.ndarray]:
    """IMU dead reckoning from the true start pose and velocity, sampled at the frame times."""
    gt, t_f = seq["gt"], seq["t_ns"] * 1e-9
    t_i = seq["imu_t_ns"] * 1e-9
    dt = t_f[1] - t_f[0]
    vel0 = (gt[1, :3, 3] - gt[0, :3, 3]) / dt
    start = time.perf_counter()
    poses = metrics.imu_dead_reckoning(t_i, seq["gyro"], seq["accel"], gt[0], vel0)
    ms = np.full(len(t_f), 1e3 * (time.perf_counter() - start) / len(t_f))
    idx = np.clip(np.searchsorted(t_i, t_f - 1e-6), 0, len(t_i) - 1)
    return poses[idx], ms


def longest_valid_run(valid: np.ndarray) -> tuple[int, int]:
    """Start and end (exclusive) of the longest run of consecutive valid frames."""
    best, start = (0, 0), None
    for i, v in enumerate(np.append(valid, False)):
        if v and start is None:
            start = i
        elif not v and start is not None:
            if i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return best


def score(est: np.ndarray, gt: np.ndarray, mono: bool = False) -> dict:
    """Errors on the longest run of tracked frames: after a loss, cuVSLAM odometry starts a new world frame.

    drift_pct is the ATE in % of the path length: SE(3) ATE, or Sim(3) ATE for mono (its scale is free)."""
    valid = np.isfinite(est).all(axis=(1, 2))
    a, b = longest_valid_run(valid)
    out = {"tracked_frac": float(valid.mean()), "runs": int(np.sum(np.diff(np.r_[0, valid.astype(int)]) == 1)),
           "scored_frac": (b - a) / len(gt)}
    if b - a >= 10:
        out.update(gt_metrics.trajectory_errors(est[a:b], gt[a:b]))
        ate = out["ate_sim3_m"] if mono else out["ate_se3_m"]
        out["drift_pct"] = 100.0 * ate / max(out["gt_path_m"], 1e-9)
    return out


def gpu_name() -> str:
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader", "-i", "0"],
                              capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def run_one(folder: pathlib.Path, mode: str, save: bool = True) -> dict:
    seq = load_sequence(folder)
    est, ms = run_imu(seq) if mode == "imu" else run_cuvslam(seq, mode)
    if save:
        np.save(folder / f"est_{mode}.npy", est)
    record = {"sequence": folder.name, "mode": mode, "frames": len(est), "ms_mean": float(ms.mean()),
              "ms_p95": float(np.percentile(ms, 95)), "condition": seq["meta"].get("condition"),
              "host": socket.gethostname().split(".")[0], "gpu": gpu_name()}
    record.update(score(est, seq["gt"], mono=mode == "mono"))
    return record


def _worker(args):
    folder, mode, gpu = args
    if gpu is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu)
    try:
        return run_one(pathlib.Path(folder), mode)
    except Exception as exc:  # one failed run must not stop the study; the record says why
        return {"sequence": pathlib.Path(folder).name, "mode": mode, "error": f"{type(exc).__name__}: {exc}"}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seq", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--modes", nargs="+", choices=MODES, default=["stereo"])
    ap.add_argument("--out", type=pathlib.Path, required=True, help="JSON lines, one record per run")
    ap.add_argument("--workers-per-gpu", type=int, default=4)
    args = ap.parse_args()
    import multiprocessing as mp

    n_gpu = len([g for g in os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",") if g.strip()])
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")
    jobs = []
    for k, (folder, mode) in enumerate((f, m) for f in args.seq for m in args.modes):
        if (folder / "meta.json").exists() and (mode not in ("inertial", "imu") or (folder / "imu.csv").exists()):
            jobs.append((str(folder), mode, gpus[k % n_gpu].strip()))
    workers = max(1, min(len(jobs), n_gpu * args.workers_per_gpu))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with mp.get_context("spawn").Pool(workers) as pool, args.out.open("w") as fh:
        for rec in pool.imap_unordered(_worker, jobs):
            fh.write(json.dumps(rec) + "\n")
            fh.flush()
    print(json.dumps({"runs": len(jobs), "workers": workers, "seconds": round(time.time() - start, 1)}))


if __name__ == "__main__":
    main()
