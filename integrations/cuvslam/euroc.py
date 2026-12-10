# SPDX-License-Identifier: Apache-2.0
"""Check the install on a public data set: cuVSLAM stereo and stereo-inertial on EuRoC MAV sequences.

EuRoC (Burri et al., "The EuRoC micro aerial vehicle datasets", IJRR 35(10), 2016) has a stereo camera (2 x 752 x 480,
20 Hz), an IMU (200 Hz) and the true pose from a laser tracker or a Vicon system. The ETH Research Collection
(doi:10.3929/ethz-b-000690084) serves one archive for each room. `fetch` copies only the named sequence out of it
with HTTP range requests (the room archive is 6 GB to 12 GB; one sequence is about 1 GB).

    python -m integrations.cuvslam.euroc fetch --out $IMV_DATA/datasets/euroc MH_01_easy V1_01_easy   # any Python
    integrations/cuvslam/py.sh -m integrations.cuvslam.euroc track --data $IMV_DATA/datasets/euroc \
        --out runs_euroc.jsonl MH_01_easy V1_01_easy                                                    # GPU

The calibration comes from each sequence (mav0/cam0/sensor.yaml): pinhole with radial-tangential distortion (Brown
model, k3 = 0). The cameras are not rectified. Errors use the body (IMU) frame of the ground truth, as the EuRoC
benchmark does: world_from_body = world_from_cam0 @ cam0_from_body.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import struct
import time
import urllib.request
import zipfile
import zlib

import numpy as np

API = "https://www.research-collection.ethz.ch/server/api/core/bitstreams"
ARCHIVES = {  # bitstream ids of doi:10.3929/ethz-b-000690084
    "MH": ("7b2419c1-62b5-4714-b7f8-485e5fe3e5fe", "machine_hall"),
    "V1": ("02ecda9a-298f-498b-970c-b7c44334d880", "vicon_room1"),
    "V2": ("ea12bc01-3677-4b4c-853d-87c7870b8c44", "vicon_room2"),
}
UA = {"User-Agent": "intelligentmachinevision-lesson"}


class RangeFile:
    """A read-only, seekable file over HTTP range requests: enough for zipfile to read the central directory."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-0"})
        with urllib.request.urlopen(req) as r:
            self.size = int(r.headers["Content-Range"].split("/")[1])

    def seek(self, off: int, whence: int = 0) -> int:
        self.pos = {0: off, 1: self.pos + off, 2: self.size + off}[whence]
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        end = self.size if n < 0 else min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        req = urllib.request.Request(self.url, headers={**UA, "Range": f"bytes={self.pos}-{end - 1}"})
        with urllib.request.urlopen(req) as r:
            data = r.read()
        self.pos += len(data)
        return data

    def seekable(self) -> bool:
        return True


def fetch(seq: str, out: pathlib.Path) -> pathlib.Path:
    """Copy SEQ.zip out of its room archive with one streamed range request, then unpack it to OUT/SEQ/mav0."""
    target = out / seq
    if (target / "mav0" / "state_groundtruth_estimate0" / "data.csv").exists():
        return target
    bid, room = ARCHIVES[seq[:2]]
    url = f"{API}/{bid}/content"
    rf = RangeFile(url)
    info = zipfile.ZipFile(rf).getinfo(f"{room}/{seq}/{seq}.zip")
    rf.seek(info.header_offset)
    head = rf.read(30)
    name_len, extra_len = struct.unpack("<HH", head[26:30])
    start = info.header_offset + 30 + name_len + extra_len
    out.mkdir(parents=True, exist_ok=True)
    inner = out / f"{seq}.zip"
    req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={start}-{start + info.compress_size - 1}"})
    inflate = zlib.decompressobj(-15) if info.compress_type == zipfile.ZIP_DEFLATED else None
    t0 = time.time()
    with urllib.request.urlopen(req) as r, inner.open("wb") as fh:
        while chunk := r.read(1 << 22):
            fh.write(inflate.decompress(chunk) if inflate else chunk)
        if inflate:
            fh.write(inflate.flush())
    if zlib.crc32(inner.read_bytes()) & 0xFFFFFFFF != info.CRC:
        raise RuntimeError(f"CRC mismatch for {seq}")
    with zipfile.ZipFile(inner) as z:
        z.extractall(target)
    inner.unlink()
    print(json.dumps({"sequence": seq, "bytes": info.file_size, "seconds": round(time.time() - t0, 1)}))
    return target


def _yaml(path: pathlib.Path) -> dict:
    """The few keys of an EuRoC sensor.yaml: flat 'key: value' lines and the 4 x 4 T_BS matrix."""
    text = path.read_text()
    out = {}
    for line in text.splitlines():
        if ":" in line and not line.startswith(" ") and not line.startswith("#"):
            k, v = line.split(":", 1)
            out[k.strip()] = v.split("#")[0].strip()
    data = text.split("T_BS:")[1].split("data:")[1].split("]")[0].strip(" [\n")
    out["T_BS"] = np.array([float(x) for x in data.replace("\n", " ").split(",")]).reshape(4, 4)
    for key in ("intrinsics", "distortion_coefficients", "resolution"):
        if key in out:
            out[key] = [float(x) for x in out[key].strip("[]").split(",")]
    return out


def load(seq_dir: pathlib.Path) -> dict:
    mav = seq_dir / "mav0"
    cams = [_yaml(mav / f"cam{i}" / "sensor.yaml") for i in (0, 1)]
    imu = _yaml(mav / "imu0" / "sensor.yaml")
    frames = np.loadtxt(mav / "cam0" / "data.csv", delimiter=",", dtype=str, skiprows=1)
    imu_rows = np.loadtxt(mav / "imu0" / "data.csv", delimiter=",", skiprows=1)
    gt = np.loadtxt(mav / "state_groundtruth_estimate0" / "data.csv", delimiter=",", skiprows=1)
    return {"mav": mav, "cams": cams, "imu": imu, "t_ns": frames[:, 0].astype(np.int64), "files": frames[:, 1],
            "imu_t_ns": imu_rows[:, 0].astype(np.int64), "gyro": imu_rows[:, 1:4], "accel": imu_rows[:, 4:7],
            "gt_t_ns": gt[:, 0].astype(np.int64), "gt_p": gt[:, 1:4], "gt_q_wxyz": gt[:, 4:8]}


def _pose(cuvslam, T: np.ndarray):
    from integrations.cuvslam import metrics
    return cuvslam.Pose(rotation=metrics.matrix_to_quat_xyzw(T[:3, :3]).tolist(), translation=T[:3, 3].tolist())


def track(seq_dir: pathlib.Path, mode: str) -> dict:
    import cuvslam
    from PIL import Image

    from integrations.cuvslam import metrics
    from integrations.cuvslam.track import score

    s = load(seq_dir)
    body_from_cam0 = s["cams"][0]["T_BS"]
    cam0_from_body = np.linalg.inv(body_from_cam0)
    cameras = []
    for c in s["cams"]:
        k1, k2, p1, p2 = c["distortion_coefficients"]
        cameras.append(cuvslam.Camera(size=[int(v) for v in c["resolution"]], principal=c["intrinsics"][2:4],
                                      focal=c["intrinsics"][0:2],
                                      rig_from_camera=_pose(cuvslam, cam0_from_body @ c["T_BS"]),
                                      distortion=cuvslam.Distortion(cuvslam.Distortion.Model.Brown,
                                                                    [k1, k2, 0.0, p1, p2])))
    imus = []
    if mode == "inertial":
        imus = [cuvslam.ImuCalibration(rig_from_imu=_pose(cuvslam, cam0_from_body @ s["imu"]["T_BS"]),
                                       gyroscope_noise_density=float(s["imu"]["gyroscope_noise_density"]),
                                       gyroscope_random_walk=float(s["imu"]["gyroscope_random_walk"]),
                                       accelerometer_noise_density=float(s["imu"]["accelerometer_noise_density"]),
                                       accelerometer_random_walk=float(s["imu"]["accelerometer_random_walk"]),
                                       frequency=float(s["imu"]["rate_hz"]))]
    odometry_mode = cuvslam.Tracker.OdometryMode.Inertial if mode == "inertial" else \
        cuvslam.Tracker.OdometryMode.Multicamera
    cfg = cuvslam.Tracker.OdometryConfig(async_sba=False, rectified_stereo_camera=False, odometry_mode=odometry_mode)
    slam_cfg = cuvslam.Tracker.SlamConfig(sync_mode=True) if mode == "slam" else None
    tracker = cuvslam.Tracker(cuvslam.Rig(cameras, imus), cfg, slam_cfg)
    n = len(s["t_ns"])
    est = np.full((n, 4, 4), np.nan)
    ms = np.zeros(n)
    k = 0
    for i, (t_ns, name) in enumerate(zip(s["t_ns"], s["files"])):
        if mode == "inertial":
            while k < len(s["imu_t_ns"]) and s["imu_t_ns"][k] <= t_ns:
                m = cuvslam.ImuMeasurement()
                m.timestamp_ns, m.angular_velocities, m.linear_accelerations = int(s["imu_t_ns"][k]), s["gyro"][k], s["accel"][k]
                tracker.register_imu_measurement(0, m)
                k += 1
        imgs = [np.ascontiguousarray(np.asarray(Image.open(s["mav"] / f"cam{c}" / "data" / name.strip()))) for c in (0, 1)]
        t0 = time.perf_counter()
        estimate, _ = tracker.track(int(t_ns), imgs)
        ms[i] = 1e3 * (time.perf_counter() - t0)
        if estimate.world_from_rig is not None:
            p = estimate.world_from_rig.pose
            est[i] = metrics.pose_from_tq(np.asarray(p.translation), np.asarray(p.rotation))
    if mode == "slam":
        by_t = {int(p.timestamp_ns): metrics.pose_from_tq(np.asarray(p.pose.translation), np.asarray(p.pose.rotation))
                for p in tracker.get_all_slam_poses()}
        est = np.stack([by_t.get(int(t), np.full((4, 4), np.nan)) for t in s["t_ns"]])
    # Body frame: world_from_body = world_from_cam0 @ cam0_from_body. Ground truth at the nearest time (200 Hz).
    est_body = np.einsum("nij,jk->nik", est, cam0_from_body)
    j = np.clip(np.searchsorted(s["gt_t_ns"], s["t_ns"]), 1, len(s["gt_t_ns"]) - 1)
    j -= (s["t_ns"] - s["gt_t_ns"][j - 1]) < (s["gt_t_ns"][j] - s["t_ns"])
    near = np.abs(s["gt_t_ns"][j] - s["t_ns"]) < 3e6  # within 3 ms; frames before the first truth sample drop out
    gt = np.tile(np.eye(4), (n, 1, 1))
    q = s["gt_q_wxyz"][j]
    for i in range(n):
        gt[i][:3, :3] = metrics.quat_xyzw_to_matrix(np.r_[q[i, 1:], q[i, 0]])
        gt[i][:3, 3] = s["gt_p"][j[i]]
    rec = {"sequence": seq_dir.name, "mode": mode, "frames": int(near.sum()), "ms_mean": float(ms.mean()),
           "ms_p95": float(np.percentile(ms, 95))}
    rec.update(score(est_body[near], gt[near]))
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch")
    f.add_argument("--out", type=pathlib.Path, required=True)
    f.add_argument("seqs", nargs="+")
    t = sub.add_parser("track")
    t.add_argument("--data", type=pathlib.Path, required=True)
    t.add_argument("--out", type=pathlib.Path, required=True)
    t.add_argument("--modes", nargs="+", default=["stereo", "inertial", "slam"])
    t.add_argument("seqs", nargs="+")
    args = ap.parse_args()
    if args.cmd == "fetch":
        for seq in args.seqs:
            fetch(seq, args.out)
        return
    with args.out.open("a") as fh:
        for seq in args.seqs:
            for mode in args.modes:
                rec = track(args.data / seq, mode)
                print(json.dumps({k: rec[k] for k in ("sequence", "mode", "tracked_frac", "ms_mean") if k in rec}
                                 | {"ate_se3_m": rec.get("ate_se3_m")}))
                fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
