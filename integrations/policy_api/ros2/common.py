# SPDX-License-Identifier: Apache-2.0
"""Shared parts of the ROS 2 pipeline (ours): topic names, QoS from parameters, stamps, logs, frame sources.

The pipeline has four nodes, each its own process:

    camera -> /camera/image_raw, /camera/camera_info      sensor_msgs/Image, CameraInfo; stamp = capture time
    perception -> /perception/pile_pixel                  geometry_msgs/PointStamped (u, v, score); same stamp
    geometry -> /geometry/pile_ground                     geometry_msgs/PointStamped (X, Y, 0) in m; same stamp
    decision -> /decision/cmd                             geometry_msgs/TwistStamped; stamp of the frame it used

Every message keeps the capture stamp of its camera frame, so the stamp is the key of a frame in every log.
Each node writes one JSON line for each message to $ROS2_PIPE_LOG_DIR/<node>.jsonl: the stamp and the wall
times of receive and publish. experiments.py reads these logs and computes the latencies.
"""

from __future__ import annotations

import json
import os
import pathlib
import time

TOPIC_IMAGE = "/camera/image_raw"
TOPIC_INFO = "/camera/camera_info"
TOPIC_PIXEL = "/perception/pile_pixel"
TOPIC_GROUND = "/geometry/pile_ground"
TOPIC_CMD = "/decision/cmd"


def qos(reliability: str = "best_effort", depth: int = 1, history: str = "keep_last"):
    """A QoS profile from three plain parameters. ("best_effort", 1) is the sensor-data choice for control."""
    from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy

    rel = {"best_effort": ReliabilityPolicy.BEST_EFFORT, "reliable": ReliabilityPolicy.RELIABLE}[reliability]
    hist = {"keep_last": HistoryPolicy.KEEP_LAST, "keep_all": HistoryPolicy.KEEP_ALL}[history]
    return QoSProfile(reliability=rel, history=hist, depth=max(1, int(depth)))


def declare(node, defaults: dict) -> dict:
    """Declare each parameter with its default and return the values (the --ros-args -p values win)."""
    out = {}
    for k, v in defaults.items():
        node.declare_parameter(k, v)
        out[k] = node.get_parameter(k).value
    return out


def to_stamp(t: float):
    from builtin_interfaces.msg import Time

    ns = int(round(t * 1_000_000_000))
    sec, nanosec = divmod(ns, 1_000_000_000)
    return Time(sec=sec, nanosec=nanosec)


def from_stamp(stamp) -> float:
    return stamp.sec + stamp.nanosec * 1e-9


def stamp_key(stamp) -> int:
    """Nanoseconds of a stamp: the key of one camera frame in every log."""
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def read_jsonl(path: pathlib.Path) -> list[dict]:
    """Load one JSON object per non-empty line from a node log file."""
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


class JsonlLog:
    """One JSON line for each event, buffered in memory and written at close (no file I/O in callbacks)."""

    def __init__(self, name: str):
        d = os.environ.get("ROS2_PIPE_LOG_DIR")
        self.path = pathlib.Path(d) / f"{name}.jsonl" if d else None
        self.rows: list[dict] = []

    def add(self, **row) -> None:
        if self.path is not None:
            self.rows.append(row)

    def close(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.path, "w") as f:
            for r in self.rows:
                f.write(json.dumps(r) + "\n")


def video_frames(path: str, seconds: float, width: int, height: int):
    """Decode the first `seconds` of a video with OpenCV into memory as RGB uint8 arrays of width x height.

    The camera node preloads its frames, so decode time never disturbs the camera pace."""
    import cv2

    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    out = []
    while len(out) < int(seconds * fps):
        ok, bgr = cap.read()
        if not ok:
            break
        if (bgr.shape[1], bgr.shape[0]) != (width, height):
            bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA)
        out.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    cap.release()
    return out, float(fps)


def synthetic_frames(n: int, width: int, height: int):
    """Frames without a video: a bright block that moves, enough for the tests and the transport cost."""
    import numpy as np

    out = []
    for i in range(n):
        f = np.zeros((height, width, 3), np.uint8)
        x = (i * 7) % max(1, width - 40)
        f[height // 2:height // 2 + 40, x:x + 40] = 255
        out.append(f)
    return out


def busy_wait(seconds: float) -> None:
    """Spin on the CPU and hold the Python GIL, as pure-Python work does."""
    end = time.perf_counter() + seconds
    while time.perf_counter() < end:
        pass


def video_path() -> str:
    from integrations.policy_api import pins

    return str(pins.VIDEO_DIR / "loader.mp4")


def spin(node, executor_kind: str) -> None:
    """Spin one node with a single- or multi-threaded executor; write its log at the end."""
    import rclpy
    from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor, SingleThreadedExecutor

    ex = MultiThreadedExecutor(num_threads=4) if executor_kind == "multi" else SingleThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.log.close()
        try:
            node.destroy_node()
            if rclpy.ok():
                rclpy.shutdown()
        except KeyboardInterrupt:
            pass
