"""Prepare one sequence of the Newer College Dataset (2020, Ouster OS1-64) for `replay.py`.

The data set is the one that the README of plain_slam_ros2 names (third_party/plain_slam_ros2/README.md:30).
License of the data: CC BY-NC-SA 4.0. Source: https://huggingface.co/datasets/ori-drs/newer_college_dataset

Steps (run on a node with internet; 7.7 GB download, 3.8 GB after the conversion):

  D=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/data/newer_college/06_dynamic_spinning
  U=https://huggingface.co/datasets/ori-drs/newer_college_dataset/resolve/main/2020-ouster-os1-64-realsense
  mkdir -p $D && cd $D
  curl -L -O $U/06_dynamic_spinning/rosbag/rooster_2020-07-10-09-23-18_0.bag
  curl -L -O $U/06_dynamic_spinning/ground_truth/registered_poses.csv
  curl -L -O $U/04_calibration/kalibr_output/ouster_imu_lidar_transforms.yaml
  # ROS 1 bag -> ROS 2 bag (MCAP), LiDAR and IMU topics only. rosbags is a pure Python package.
  source /etc/profile.d/modules.sh && module load maxwell pixi
  E=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/rosbags_env
  pixi exec uv venv --python 3.12 $E && pixi exec uv pip install --python $E/bin/python rosbags
  $E/bin/rosbags-convert --src rooster_2020-07-10-09-23-18_0.bag --dst $D/ros2_lidar_imu --dst-storage mcap \
      --include-topic /os1_cloud_node/points /os1_cloud_node/imu
  # then, from the repository root:
  pixi run --frozen -e ros python integrations/plain_slam/real_bag.py $D/ros2_lidar_imu $D/registered_poses.csv $D/ros2_compact
  # Two arguments write the meta file for the full clouds (lidar_type ouster). The third argument
  # also writes a compact copy (see `compact`) and its meta file.

This script writes `rig_meta.json` into the ROS 2 bag directory: the values that `replay.py` reads from
the meta file of a simulated bag. The mount values are those of the data set
(ouster_imu_lidar_transforms.yaml, key os1_imu_to_os1_lidar). The upstream parameter file has the
same values as a comment (config/lio_3d_params.yaml:10-11).
"""

from __future__ import annotations

import json
import math
import pathlib
import sys


def compact(src: pathlib.Path, dst: pathlib.Path, keep_each: int = 2) -> dict:
    """Write a smaller copy of the converted bag: valid points only, each `keep_each`-th column.

    Why: a cloud of the Ouster OS1-64 has 65,536 points of 48 bytes (3.1 MB). On the cluster many of
    these messages got no answer from the node (best-effort subscription, kernel receive buffer
    208 kB). The copy has the generic layout of the node (24 bytes for each point) and about 0.4 MB
    for each cloud. The first and the last point of each scan stay: they give the IMU window.
    Run inside the pixi environment `ros`.
    """
    import array

    import numpy as np
    import rosbag2_py
    from rclpy.serialization import deserialize_message, serialize_message
    from sensor_msgs.msg import PointCloud2, PointField

    point = np.dtype({"names": ["x", "y", "z", "intensity", "timestamp"], "formats": ["<f4", "<f4", "<f4", "<f4", "<f8"],
                      "offsets": [0, 4, 8, 12, 16], "itemsize": 24})
    fields = [PointField(name=n, offset=o, datatype=t, count=1) for n, o, t in
              (("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32), ("z", 8, PointField.FLOAT32),
               ("intensity", 12, PointField.FLOAT32), ("timestamp", 16, PointField.FLOAT64))]
    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(src), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(dst), storage_id="mcap"), rosbag2_py.ConverterOptions("cdr", "cdr"))
    cloud_topic, imu_topic = "/os1_cloud_node/points", "/os1_cloud_node/imu"
    writer.create_topic(rosbag2_py.TopicMetadata(id=0, name=cloud_topic, type="sensor_msgs/msg/PointCloud2", serialization_format="cdr"))
    writer.create_topic(rosbag2_py.TopicMetadata(id=1, name=imu_topic, type="sensor_msgs/msg/Imu", serialization_format="cdr"))
    stats = {"clouds": 0, "points_in": 0, "points_out": 0}
    while reader.has_next():
        topic, data, t_log = reader.read_next()
        if topic == imu_topic:
            writer.write(imu_topic, data, t_log)
            continue
        if topic != cloud_topic:
            continue
        msg = deserialize_message(data, PointCloud2)
        offsets = {f.name: f.offset for f in msg.fields}
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)

        def column(name, kind):
            width = np.dtype(kind).itemsize
            return raw[:, offsets[name]:offsets[name] + width].copy().view(kind).ravel()

        x, y, z = column("x", "<f4"), column("y", "<f4"), column("z", "<f4")
        t_ns = column("t", "<u4")
        index = np.arange(len(x))
        keep = ((x != 0) | (y != 0) | (z != 0)) & ((index // msg.height) % keep_each == 0)
        keep[[0, -1]] = True
        out = np.zeros(int(keep.sum()), dtype=point)
        out["x"], out["y"], out["z"] = x[keep], y[keep], z[keep]
        out["intensity"] = column("intensity", "<f4")[keep]
        stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        out["timestamp"] = stamp + t_ns[keep] * 1e-9
        new = PointCloud2()
        new.header = msg.header
        new.height, new.width = 1, int(len(out))
        new.fields, new.is_bigendian, new.is_dense = fields, False, True
        new.point_step, new.row_step = 24, 24 * int(len(out))
        new.data = array.array("B", out.tobytes())
        writer.write(cloud_topic, serialize_message(new), t_log)
        stats["clouds"] += 1
        stats["points_in"] += len(x)
        stats["points_out"] += len(out)
    del writer
    return stats


def main() -> int:
    if len(sys.argv) not in (3, 4):
        print(__doc__)
        return 2
    bag, truth = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
    lidar_type = "ouster"                         # the node reads the field t (uint32, nanoseconds after the header stamp)
    if len(sys.argv) == 4:
        stats = compact(bag, pathlib.Path(sys.argv[3]))
        print(f"[plain_slam_real] compact copy {sys.argv[3]}: {stats}")
        bag, lidar_type = pathlib.Path(sys.argv[3]), "generic"   # x, y, z, intensity, timestamp in seconds
    meta = {
        "source": "Newer College Dataset 2020, 06_dynamic_spinning, rooster_2020-07-10-09-23-18_0.bag",
        "lidar_type": lidar_type,
        "topics": {"cloud": "/os1_cloud_node/points", "imu": "/os1_cloud_node/imu", "truth": None},
        "lidar_rate_hz": 10.0, "imu_rate_hz": 100.0,
        "t_bl": [-0.006253, 0.011775, 0.028535],  # os1_imu_to_os1_lidar, translation
        "rpy_bl": [0.0, 0.0, math.pi],            # quaternion (0, 0, 1, 0) = half a turn about z
        "truth_csv": str(truth),
        "duration_s": 120.2,
        "rings": 64, "columns": 1024,
    }
    (bag / "rig_meta.json").write_text(json.dumps(meta, indent=1))
    print(f"[plain_slam_real] wrote {bag / 'rig_meta.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
