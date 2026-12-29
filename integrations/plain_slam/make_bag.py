"""Make the simulated run with ground truth: ray-cast the LiDAR, make the IMU, write a ROS 2 bag (MCAP).

Run from the repository root, inside the pixi environment `ros`:

  pixi run --frozen -e ros python -m integrations.plain_slam.make_bag \
      --out $IMV_DATA/plain_slam_ws/data/bags/base_seed0 --seed 0

Two steps:
  1. Clean scans (slow, one time): `clean_scans()` ray-casts each column of each scan from the true
     pose of that instant, with mj_multiRay. The result goes to a cache file. It has no noise.
  2. Bag (fast, for each seed and noise level): `write_bag()` adds range noise and IMU errors and
     writes three topics.

Topics of the bag:
  /sim/lidar/points  sensor_msgs/msg/PointCloud2    fields x, y, z, intensity (float32), timestamp (float64, s)
  /sim/imu           sensor_msgs/msg/Imu            angular rate (rad/s), specific force (m/s^2)
  /sim/truth/pose    geometry_msgs/msg/PoseStamped  true pose of the IMU frame in the world, at the IMU rate
The log time of a cloud is the end of its scan plus 1 ms. A real driver sends the cloud after the turn.
The header stamp of a cloud is the start of its scan.
"""

from __future__ import annotations

import argparse
import array
import dataclasses
import hashlib
import json
import os
import pathlib
import time

import numpy as np

from . import rig, scene

IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()  # large data, outside the repository
WS = pathlib.Path(os.environ.get("PLAIN_SLAM_WS", IMV_DATA / "plain_slam_ws"))
TOPIC_CLOUD = "/sim/lidar/points"
TOPIC_IMU = "/sim/imu"
TOPIC_TRUTH = "/sim/truth/pose"
IMU_RATE = 200.0            # Hz
BASE_RANGE_SIGMA = 0.01     # m, range noise of the base run (ours)
CLOUD_LATENCY = 1e-3        # s between the end of a scan and its message
EPOCH = 1_700_000_000.0     # s, added to each stamp: real bags carry Unix time, not time from zero


@dataclasses.dataclass(frozen=True)
class RigConfig:
    path: rig.PathConfig = rig.PathConfig()
    lidar: rig.LidarConfig = rig.LidarConfig()
    imu_noise: rig.ImuNoise = rig.ImuNoise()
    imu_rate: float = IMU_RATE
    gravity: float = rig.G_NODE
    epoch: float = EPOCH

    def key(self) -> str:
        """Hash of all that changes the clean scans: path, LiDAR, IMU rate (scan phase) and scene."""
        text = repr((self.path, self.lidar, self.imu_rate)) + scene.scene_xml()
        return hashlib.sha1(text.encode()).hexdigest()[:12]


def quick_config() -> RigConfig:
    """A 16 s run with a small LiDAR for smoke tests: rest, then a part of the first side of the loop."""
    path = dataclasses.replace(rig.PathConfig(), laps=0.14, t_ramp=2.0)
    lidar = dataclasses.replace(rig.LidarConfig(), rings=16, columns=256)
    return RigConfig(path=path, lidar=lidar)


def clean_scans(cfg: RigConfig, cache_dir: pathlib.Path | None, workers: int = 1, log=print) -> dict:
    """Noise-free ranges of all scans, from the cache if the same configuration is there."""
    starts = rig.scan_starts(cfg.path.duration, cfg.lidar, cfg.imu_rate)
    cache = None if cache_dir is None else pathlib.Path(cache_dir) / f"clean_{cfg.key()}.npz"
    if cache is not None and cache.is_file():
        data = np.load(cache)
        if np.array_equal(data["starts"], starts):
            log(f"[plain_slam_bag] clean scans from the cache {cache}")
            return {"starts": starts, "ranges": data["ranges"], "cosines": data["cosines"].astype(np.float32) / 255.0}
    t0 = time.time()
    ranges, cosines = scene.cast_scans_parallel(cfg.path, cfg.lidar, starts, workers)
    rays = ranges.size
    log(f"[plain_slam_bag] ray casting: {len(starts)} scans, {rays} rays, {time.time() - t0:.1f} s, "
        f"{workers} workers, no return for {int((ranges < 0).sum())} rays")
    if cache is not None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache.with_suffix(".tmp.npz")
        np.savez(tmp, starts=starts, ranges=ranges, cosines=np.round(cosines * 255.0).astype(np.uint8))
        tmp.replace(cache)
        log(f"[plain_slam_bag] wrote the cache {cache} ({cache.stat().st_size / 1e6:.0f} MB)")
        cosines = np.round(cosines * 255.0).astype(np.uint8).astype(np.float32) / 255.0
    return {"starts": starts, "ranges": ranges, "cosines": cosines}


def imu_series(cfg: RigConfig, imu_scale: float, rng: np.random.Generator) -> dict:
    """IMU samples of the whole run: times, readings with errors, the bias of each sample, the truth."""
    dt = 1.0 / cfg.imu_rate
    n = int(round(cfg.path.duration * cfg.imu_rate)) + 1
    t = dt * np.arange(n)
    gyro, accel = rig.ideal_imu(cfg.path, t, cfg.gravity)
    gyro_m, accel_m, bg, ba = rig.add_imu_errors(gyro, accel, dt, cfg.imu_noise, imu_scale, rng)
    pos, rot = rig.pose_at(cfg.path, t)
    return {"t": t, "gyro": gyro_m, "accel": accel_m, "gyro_bias": bg, "accel_bias": ba,
            "pos": pos, "quat": rig.quat_from_rot(rot)}


def _stamp(msg_stamp, t: float) -> None:
    msg_stamp.sec, msg_stamp.nanosec = rig.ns_to_sec_nsec(rig.stamp_to_ns(t))


def write_bag(out: pathlib.Path, cfg: RigConfig, clean: dict, seed: int, imu_scale: float = 1.0,
              range_sigma: float = BASE_RANGE_SIGMA, log=print) -> dict:
    """Write one bag. The same seed, scale and sigma give the same bytes in each message."""
    import rosbag2_py
    from geometry_msgs.msg import PoseStamped
    from rclpy.serialization import serialize_message
    from sensor_msgs.msg import Imu, PointCloud2, PointField

    out = pathlib.Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists. rosbag2 does not write into an existing directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    # Two independent random streams: the IMU errors do not change when the range noise changes.
    rng_imu = np.random.default_rng([seed, 1])
    rng_lidar = np.random.default_rng([seed, 2])
    imu = imu_series(cfg, imu_scale, rng_imu)

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(out), storage_id="mcap"),
                rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
    for i, (name, kind) in enumerate([(TOPIC_CLOUD, "sensor_msgs/msg/PointCloud2"), (TOPIC_IMU, "sensor_msgs/msg/Imu"),
                                      (TOPIC_TRUTH, "geometry_msgs/msg/PoseStamped")]):
        writer.create_topic(rosbag2_py.TopicMetadata(id=i, name=name, type=kind, serialization_format="cdr"))

    fields = []
    for name, offset, datatype in [("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32),
                                   ("z", 8, PointField.FLOAT32), ("intensity", 12, PointField.FLOAT32),
                                   ("timestamp", 16, PointField.FLOAT64)]:
        fields.append(PointField(name=name, offset=offset, datatype=datatype, count=1))

    starts = clean["starts"]
    period = cfg.lidar.period
    cloud_log = starts + period + CLOUD_LATENCY
    n_points = []
    scan_i = 0
    t0 = time.time()
    for k, t in enumerate(imu["t"]):
        # A cloud whose log time is before this IMU sample goes first: the bag stays in time order.
        while scan_i < len(starts) and cloud_log[scan_i] <= t:
            pts = rig.points_from_ranges(cfg.lidar, clean["ranges"][scan_i], clean["cosines"][scan_i],
                                         cfg.epoch + float(starts[scan_i]), range_sigma, rng_lidar)
            msg = PointCloud2()
            _stamp(msg.header.stamp, cfg.epoch + float(starts[scan_i]))
            msg.header.frame_id = "lidar"
            msg.height, msg.width = 1, int(pts.shape[0])
            msg.fields = fields
            msg.is_bigendian, msg.is_dense = False, True
            msg.point_step = rig.POINT_DTYPE.itemsize
            msg.row_step = msg.point_step * msg.width
            msg.data = array.array("B", pts.tobytes())
            writer.write(TOPIC_CLOUD, serialize_message(msg), rig.stamp_to_ns(cfg.epoch + float(cloud_log[scan_i])))
            n_points.append(int(pts.shape[0]))
            scan_i += 1
        ns = rig.stamp_to_ns(cfg.epoch + float(t))
        m = Imu()
        _stamp(m.header.stamp, cfg.epoch + float(t))
        m.header.frame_id = "imu"
        m.orientation_covariance[0] = -1.0          # no orientation in this message (REP 145)
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in imu["gyro"][k])
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in imu["accel"][k])
        writer.write(TOPIC_IMU, serialize_message(m), ns)
        p = PoseStamped()
        _stamp(p.header.stamp, cfg.epoch + float(t))
        p.header.frame_id = "world"
        p.pose.position.x, p.pose.position.y, p.pose.position.z = (float(v) for v in imu["pos"][k])
        q = imu["quat"][k]
        p.pose.orientation.x, p.pose.orientation.y, p.pose.orientation.z, p.pose.orientation.w = (float(v) for v in q)
        writer.write(TOPIC_TRUTH, serialize_message(p), ns)
    del writer  # closes the file and writes metadata.yaml

    meta = {
        "seed": seed, "imu_scale": imu_scale, "range_sigma": range_sigma,
        "scans": int(scan_i), "scans_cast": int(len(starts)), "imu_samples": int(len(imu["t"])),
        "points_per_scan_mean": float(np.mean(n_points)) if n_points else 0.0,
        "points_per_scan_min": int(np.min(n_points)) if n_points else 0,
        "duration_s": cfg.path.duration, "path_length_m": rig.path_length(cfg.path),
        "imu_rate_hz": cfg.imu_rate, "lidar_rate_hz": cfg.lidar.rate, "gravity": cfg.gravity,
        "epoch": cfg.epoch,
        "gyro_bias_first": imu["gyro_bias"][0].tolist(), "accel_bias_first": imu["accel_bias"][0].tolist(),
        "gyro_bias_last": imu["gyro_bias"][-1].tolist(), "accel_bias_last": imu["accel_bias"][-1].tolist(),
        "t_bl": list(cfg.lidar.t_bl), "rpy_bl": list(cfg.lidar.rpy_bl),
        "rings": cfg.lidar.rings, "columns": cfg.lidar.columns,
        "topics": {"cloud": TOPIC_CLOUD, "imu": TOPIC_IMU, "truth": TOPIC_TRUTH},
        "clean_key": cfg.key(), "write_s": time.time() - t0,
        "bag_bytes": int(sum(f.stat().st_size for f in out.glob("*.mcap"))),
    }
    (out / "rig_meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[plain_slam_bag] wrote {out}: {meta['scans']} scans, {meta['imu_samples']} IMU samples, "
        f"{meta['bag_bytes'] / 1e6:.0f} MB, {meta['write_s']:.1f} s")
    return meta


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=pathlib.Path, required=True, help="bag directory (must not exist)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--imu-scale", type=float, default=1.0, help="factor on all IMU errors; 0 = ideal IMU")
    parser.add_argument("--range-sigma", type=float, default=BASE_RANGE_SIGMA, help="LiDAR range noise in m")
    parser.add_argument("--rings", type=int, default=None, help="LiDAR rings; 1 gives a 2D scanner")
    parser.add_argument("--gravity", type=float, default=None, help="gravity of the simulated IMU; the node assumes 9.79")
    parser.add_argument("--cache", type=pathlib.Path, default=WS / "data" / "clean")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--quick", action="store_true", help="16 s run with a small LiDAR")
    args = parser.parse_args()
    cfg = quick_config() if args.quick else RigConfig()
    if args.rings is not None:
        cfg = dataclasses.replace(cfg, lidar=dataclasses.replace(cfg.lidar, rings=args.rings))
    if args.gravity is not None:
        cfg = dataclasses.replace(cfg, gravity=args.gravity)
    clean = clean_scans(cfg, args.cache, args.workers)
    write_bag(args.out, cfg, clean, args.seed, args.imu_scale, args.range_sigma)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
