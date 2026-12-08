"""Play one bag into the plain_slam_ros2 nodes, headless, and measure the result against the truth.

Run from the repository root, inside the pixi environment `ros`:

  pixi run --frozen -e ros python -m integrations.plain_slam.replay \
      --bag $IMV_DATA/plain_slam_ws/data/bags/base_seed0 \
      --out $IMV_DATA/plain_slam_ws/runs/manual/base_seed0 --domain 87

Modes:
  locked    (default) This process reads the bag and sends each message itself. It sends the IMU samples
            of one scan, waits until the node has used them, sends the scan and waits for the pose.
            No message is lost and the result does not depend on the load of the machine.
  realtime  `ros2 bag play` sends the bag at its recorded rate. The node can lose scans, as on a robot.

The nodes are the unchanged executables of the colcon workspace. Each run gets its own directory with
the two parameter files that the nodes read (lio_3d_params.yaml, slam_3d_params.yaml), the node logs,
run.json (numbers) and run.npz (arrays).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import pathlib
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import yaml

from . import metrics, rig

REPO = pathlib.Path(__file__).resolve().parents[2]
UPSTREAM_CONFIG = REPO / "third_party" / "plain_slam_ros2" / "config"
IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()  # large data, outside the repository
WS = pathlib.Path(os.environ.get("PLAIN_SLAM_WS", IMV_DATA / "plain_slam_ws"))
NODE_DIR = WS / "install" / "plain_slam_ros2" / "lib" / "plain_slam_ros2"
DIVERGED_ATE = 1.0          # m. A run with a larger ATE counts as diverged (ours).
RESEND_AFTER = 5.0          # s without a pose: the cloud was lost on the way, send it again
RESEND_TRIES = 3            # then the scan counts as a pose timeout
ACK_TIMEOUT = 5.0           # s to wait until the node has used the IMU samples
SLAM_TIMEOUT = 20.0         # s to wait for the map-to-odom transform of one scan
RPE_DELTA = 1.0             # s, time step of the relative pose error


class DomainBusy(RuntimeError):
    """Other ROS nodes answer on the chosen domain."""


def set_dotted(tree: dict, dotted: str, value) -> None:
    """tree["a"]["b"] = value for dotted = "a.b". The key must exist: a typing error must not pass."""
    node = tree
    keys = dotted.split(".")
    for key in keys[:-1]:
        node = node[key]
    if keys[-1] not in node:
        raise KeyError(f"{dotted} is no parameter of the upstream file")
    node[keys[-1]] = value


def make_params(run_dir: pathlib.Path, meta: dict, lio_set: dict, slam_set: dict) -> dict:
    """Write the two parameter files of the nodes: upstream defaults, then the rig values, then `*_set`."""
    lio = yaml.safe_load((UPSTREAM_CONFIG / "lio_3d_params.yaml").read_text())
    slam = yaml.safe_load((UPSTREAM_CONFIG / "slam_3d_params.yaml").read_text())
    rot = (rig.rot_z(meta["rpy_bl"][2]) @ rig.rot_y(meta["rpy_bl"][1]) @ rig.rot_x(meta["rpy_bl"][0])).reshape(-1)
    rig_set = {
        # The upstream values are those of a Livox Mid-360: its IMU reports in units of g.
        "extrinsics.imu_to_lidar.translation": [float(v) for v in meta["t_bl"]],
        "extrinsics.imu_to_lidar.rotation_matrix": [float(v) for v in rot],
        "imu_params.acc_scale": 1.0,
    }
    for key, value in {**rig_set, **lio_set}.items():
        set_dotted(lio, key, value)
    for key, value in slam_set.items():
        set_dotted(slam, key, value)
    (run_dir / "lio_3d_params.yaml").write_text(yaml.safe_dump(lio, sort_keys=False))
    (run_dir / "slam_3d_params.yaml").write_text(yaml.safe_dump(slam, sort_keys=False))
    return {"lio": lio, "slam": slam, "rig_set": rig_set}


def parse_value(text: str):
    return yaml.safe_load(text)


def read_pcd_xyz(path: pathlib.Path) -> np.ndarray:
    """Points (n, 3) of a binary PCD file as the node writes it (src/io.cpp:153-232): float32 fields."""
    raw = pathlib.Path(path).read_bytes()
    marker = b"DATA binary\n"
    head_end = raw.index(marker) + len(marker)
    header = raw[:head_end].decode()
    fields = [line.split()[1:] for line in header.splitlines() if line.startswith("FIELDS")][0]
    count = int([line.split()[1] for line in header.splitlines() if line.startswith("POINTS")][0])
    data = np.frombuffer(raw, dtype="<f4", count=count * len(fields), offset=head_end).reshape(count, len(fields))
    return data[:, :3].copy()


def cpu_seconds(pid: int) -> float:
    import psutil

    t = psutil.Process(pid).cpu_times()
    return float(t.user + t.system)


def peak_rss_mb(pid: int) -> float:
    try:
        for line in pathlib.Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return float(line.split()[1]) / 1024.0
    except OSError:
        pass
    return float("nan")


def pose_arrays(pose_msg) -> tuple:
    p, q = pose_msg.position, pose_msg.orientation
    return np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])


def stamp_ns(stamp) -> int:
    return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


def run(bag: pathlib.Path, out: pathlib.Path, domain: int, lio_set: dict | None = None, slam: bool = False,
        slam_set: dict | None = None, localizer_map: pathlib.Path | None = None, mode: str = "locked",
        max_scans: int | None = None, keep_clouds: bool = False, scratch: str | None = None, log=print) -> dict:
    """Run the node(s) on one bag. Returns the content of run.json."""
    lio_set, slam_set = dict(lio_set or {}), dict(slam_set or {})
    bag, out = pathlib.Path(bag), pathlib.Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((bag / "rig_meta.json").read_text())
    params = make_params(out, meta, lio_set, slam_set)
    period = 1.0 / meta["lidar_rate_hz"]

    env = dict(os.environ)
    env.update({"ROS_DOMAIN_ID": str(domain), "ROS_AUTOMATIC_DISCOVERY_RANGE": "LOCALHOST",
                "ROS_LOG_DIR": str(out / "roslog"), "RCUTILS_COLORIZED_OUTPUT": "0"})
    os.environ.update({k: env[k] for k in ("ROS_DOMAIN_ID", "ROS_AUTOMATIC_DISCOVERY_RANGE", "ROS_LOG_DIR")})

    import rclpy
    import rosbag2_py
    from geometry_msgs.msg import PoseArray, PoseStamped
    from nav_msgs.msg import Odometry
    from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu, PointCloud2
    from tf2_msgs.msg import TFMessage
    from visualization_msgs.msg import Marker

    topics = meta["topics"]
    lio_cmd = [str(NODE_DIR / "lio_3d_node"), "--ros-args",
               # "sim" is neither livox nor ouster: the node then parses x, y, z, intensity, timestamp.
               "-p", f"lidar_type:={meta.get('lidar_type', 'sim')}",
               "-p", f"pointcloud_topic:={topics['cloud']}", "-p", f"imu_topic:={topics['imu']}",
               "-p", f"param_files_dir:={out}",
               "-p", f"use_as_localizer:={'true' if localizer_map else 'false'}"]
    if localizer_map:
        lio_cmd += ["-p", f"map_cloud_dir:={localizer_map}"]
    # Another job can use this ROS domain on this machine. Look first, then start the nodes.
    rclpy.init(domain_id=domain)
    node = rclpy.create_node("plain_slam_replay")
    end = time.perf_counter() + 1.5
    while time.perf_counter() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    others = sorted(n for n in node.get_node_names() if n != "plain_slam_replay")
    if others:
        node.destroy_node()
        rclpy.shutdown()
        raise DomainBusy(f"ROS_DOMAIN_ID {domain} is in use on {os.uname().nodename}: nodes {others[:5]}")

    procs = {}
    lio_log = open(out / "lio_3d_node.log", "w")
    procs["lio"] = subprocess.Popen(lio_cmd, stdout=lio_log, stderr=subprocess.STDOUT, env=env)
    # The SLAM node writes two files for each keyframe and reads them again at each new keyframe
    # (slam_3d_interface.cpp:350-394). A network file system makes that slow: use a local directory.
    slam_dir = pathlib.Path(scratch or os.environ.get("PLAIN_SLAM_SCRATCH") or "/tmp") / f"plain_slam_{os.getpid()}_{out.name}"
    if slam:
        slam_dir.mkdir(parents=True, exist_ok=True)
        slam_log = open(out / "slam_3d_node.log", "w")
        # The node joins the directory and the file name without a separator (slam_3d_interface.cpp:346).
        slam_cmd = [str(NODE_DIR / "slam_3d_node"), "--ros-args", "-p", f"map_cloud_dir:={slam_dir}/",
                    "-p", f"param_files_dir:={out}"]
        procs["slam"] = subprocess.Popen(slam_cmd, stdout=slam_log, stderr=subprocess.STDOUT, env=env)

    reliable = QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE)
    latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.TRANSIENT_LOCAL)
    pub_cloud = node.create_publisher(PointCloud2, topics["cloud"], QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
    pub_imu = node.create_publisher(Imu, topics["imu"], QoSProfile(depth=2000, reliability=ReliabilityPolicy.RELIABLE))

    state = {"odom_count": 0, "poses": {}, "pose_wall": {}, "deskewed": {}, "tf_map": {}, "tf_wall": {},
             "lio_map_sizes": [], "lio_map_last": None, "slam_map_sizes": [], "slam_map_last": None,
             "graph": None, "graph_stamps": [], "loop_edges": 0, "odom_edges": 0, "loop_history": []}

    def on_pose(msg):
        ns = stamp_ns(msg.header.stamp)
        state["pose_wall"][ns] = time.perf_counter()
        state["poses"][ns] = pose_arrays(msg.pose)

    def on_odom(_msg):
        state["odom_count"] += 1

    def on_deskewed(msg):
        state["deskewed"][stamp_ns(msg.header.stamp)] = int(msg.width)

    def on_tf(msg):
        for tr in msg.transforms:
            if tr.header.frame_id == "map":
                ns = stamp_ns(tr.header.stamp)
                t, q = tr.transform.translation, tr.transform.rotation
                state["tf_map"][ns] = (np.array([t.x, t.y, t.z]), np.array([q.x, q.y, q.z, q.w]))
                state["tf_wall"][ns] = time.perf_counter()

    def cloud_xyz(msg):
        raw = np.frombuffer(bytes(msg.data), dtype=np.uint8).reshape(-1, msg.point_step)
        return raw[:, :12].copy().view("<f4").reshape(-1, 3)

    def on_lio_map(msg):
        state["lio_map_sizes"].append(int(msg.width))
        state["lio_map_last"] = cloud_xyz(msg)

    def on_slam_map(msg):
        state["slam_map_sizes"].append(int(msg.width))
        state["slam_map_last"] = cloud_xyz(msg)

    def on_graph(msg):
        n_before = 0 if state["graph"] is None else len(state["graph"])
        poses = [pose_arrays(p) for p in msg.poses]
        state["graph"] = poses
        ns = stamp_ns(msg.header.stamp)
        state["graph_stamps"] += [ns] * (len(poses) - n_before)

    def on_loop_edges(msg):
        state["loop_edges"] = len(msg.points) // 2
        state["loop_history"].append((stamp_ns(msg.header.stamp), len(msg.points) // 2))

    def on_odom_edges(msg):
        state["odom_edges"] = len(msg.points) // 2

    node.create_subscription(PoseStamped, "/pslam/imu_pose", on_pose, reliable)
    node.create_subscription(Odometry, "/pslam/imu_odom", on_odom, reliable)
    node.create_subscription(PointCloud2, "/pslam/deskewed_scan_cloud", on_deskewed, QoSProfile(depth=20, reliability=ReliabilityPolicy.RELIABLE))
    node.create_subscription(PointCloud2, "/pslam/lio_map_cloud", on_lio_map, latched)
    if slam:
        node.create_subscription(TFMessage, "/tf", on_tf, reliable)
        node.create_subscription(PointCloud2, "/pslam/filtered_map_cloud", on_slam_map, latched)
        node.create_subscription(PoseArray, "/pslam/pose_graph_poses", on_graph, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        node.create_subscription(Marker, "/pslam/pose_graph_loop_edges", on_loop_edges, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
        node.create_subscription(Marker, "/pslam/pose_graph_odom_edges", on_odom_edges, QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))

    def spin_until(cond, timeout: float) -> bool:
        end = time.perf_counter() + timeout
        while not cond():
            if time.perf_counter() > end:
                return False
            rclpy.spin_once(node, timeout_sec=0.02)
        return True

    def alive() -> bool:
        return all(p.poll() is None for p in procs.values())

    def discovered() -> bool:
        ok = pub_cloud.get_subscription_count() >= 1 and pub_imu.get_subscription_count() >= 1
        ok = ok and node.count_publishers("/pslam/imu_pose") >= 1 and node.count_publishers("/pslam/imu_odom") >= 1
        if slam:
            ok = ok and node.count_subscribers("/pslam/imu_pose") >= 2 and node.count_publishers("/pslam/pose_graph_poses") >= 1
        return ok

    result = {"bag": str(bag), "out": str(out), "mode": mode, "domain": domain, "slam": slam,
              "localizer_map": str(localizer_map) if localizer_map else None,
              "lio_set": lio_set, "slam_set": slam_set, "rig_set": params["rig_set"], "bag_meta": meta,
              "rmw": os.environ.get("RMW_IMPLEMENTATION", "default (rmw_fastrtps_cpp)"), "host": os.uname().nodename}
    failure = None
    events = {"imu_ack_timeouts": 0, "pose_timeouts": 0, "slam_timeouts": 0, "scan_republished": 0}
    scans = []          # one row for each cloud that was sent
    truth_t, truth_p, truth_q = [], [], []
    cpu0, cpu1 = {}, {}
    wall_replay = float("nan")
    try:
        if not spin_until(lambda: discovered() or not alive(), 60.0) or not alive():
            raise RuntimeError("the nodes did not start or did not connect within 60 s")
        spin_until(lambda: False, 1.0)      # let the endpoints match on both sides
        cpu0 = {k: cpu_seconds(p.pid) for k, p in procs.items()}
        reader = rosbag2_py.SequentialReader()
        reader.open(rosbag2_py.StorageOptions(uri=str(bag), storage_id="mcap"),
                    rosbag2_py.ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"))
        t_wall0 = time.perf_counter()
        if mode == "locked":
            imu_sent = 0
            while reader.has_next():
                topic, data, _t_log = reader.read_next()
                if topic == topics["imu"]:
                    pub_imu.publish(data)
                    imu_sent += 1
                elif topic == topics["truth"]:
                    msg = deserialize_message(data, PoseStamped)
                    p, q = pose_arrays(msg.pose)
                    truth_t.append(stamp_ns(msg.header.stamp) * 1e-9), truth_p.append(p), truth_q.append(q)
                elif topic == topics["cloud"]:
                    if max_scans is not None and len(scans) >= max_scans:
                        break
                    msg = deserialize_message(data, PointCloud2)
                    ns = stamp_ns(msg.header.stamp)
                    if not spin_until(lambda: state["odom_count"] >= imu_sent, ACK_TIMEOUT):
                        events["imu_ack_timeouts"] += 1
                        imu_sent = state["odom_count"]
                    # The node reads the cloud with a best-effort subscription. A cloud of some megabytes can
                    # get lost between two processes. No answer after RESEND_AFTER seconds: send the scan again.
                    for attempt in range(RESEND_TRIES + 1):
                        t_pub = time.perf_counter()
                        pub_cloud.publish(data)
                        if spin_until(lambda: ns in state["poses"] or not alive(), RESEND_AFTER):
                            break
                        if attempt < RESEND_TRIES:
                            events["scan_republished"] += 1
                            events.setdefault("scan_republished_scans", []).append(len(scans))
                    else:
                        events["pose_timeouts"] += 1
                        events.setdefault("pose_timeout_scans", []).append(len(scans))
                    if not alive():
                        raise RuntimeError(f"a node stopped at scan {len(scans)}")
                    spin_until(lambda: ns in state["deskewed"], 2.0)
                    used = state["deskewed"].get(ns, 0) > 0
                    t_slam = float("nan")
                    if slam and used:
                        if spin_until(lambda: ns in state["tf_map"] or not alive(), SLAM_TIMEOUT):
                            t_slam = state["tf_wall"].get(ns, float("nan")) - state["pose_wall"].get(ns, float("nan"))
                        else:
                            events["slam_timeouts"] += 1
                            events.setdefault("slam_timeout_scans", []).append(len(scans))
                    scans.append({"ns": ns, "points": int(msg.width),
                                  "latency": state["pose_wall"].get(ns, float("nan")) - t_pub, "slam_latency": t_slam})
        else:
            # ros2 bag play sends the two sensor topics; this process reads the truth and the stamps itself.
            while reader.has_next():
                topic, data, _t_log = reader.read_next()
                if topic == topics["truth"]:
                    msg = deserialize_message(data, PoseStamped)
                    p, q = pose_arrays(msg.pose)
                    truth_t.append(stamp_ns(msg.header.stamp) * 1e-9), truth_p.append(p), truth_q.append(q)
                elif topic == topics["cloud"]:
                    msg = deserialize_message(data, PointCloud2)
                    scans.append({"ns": stamp_ns(msg.header.stamp), "points": int(msg.width),
                                  "latency": float("nan"), "slam_latency": float("nan")})
            play_log = open(out / "ros2_bag_play.log", "w")
            player = subprocess.Popen(["ros2", "bag", "play", str(bag), "--topics", topics["cloud"], topics["imu"],
                                       "--disable-keyboard-controls", "--delay", "3.0"], stdout=play_log, stderr=subprocess.STDOUT, env=env)
            spin_until(lambda: player.poll() is not None or not alive(), meta["duration_s"] * 1.5 + 60.0)
            if player.poll() is None:
                player.send_signal(signal.SIGINT)
            result["player_returncode"] = player.wait(timeout=30)
            spin_until(lambda: False, 3.0)
        wall_replay = time.perf_counter() - t_wall0
        spin_until(lambda: False, 0.5)
        cpu1 = {k: cpu_seconds(p.pid) for k, p in procs.items() if p.poll() is None}
    except Exception as exc:  # the numbers of a failed run still go to run.json
        failure = f"{type(exc).__name__}: {exc}"
        log(f"[plain_slam_replay] FAILED {out.name}: {failure}")
    rss = {k: peak_rss_mb(p.pid) for k, p in procs.items() if p.poll() is None}
    # SIGINT: rclcpp leaves spin(), the SLAM node writes its map in the destructor (slam_3d_node.cpp:124-127).
    codes = {}
    for key in ("slam", "lio"):
        if key in procs:
            if procs[key].poll() is None:
                procs[key].send_signal(signal.SIGINT)
            try:
                codes[key] = procs[key].wait(timeout=180)
            except subprocess.TimeoutExpired:
                procs[key].kill()
                codes[key] = "killed after 180 s"
    node.destroy_node()
    rclpy.shutdown()

    if meta.get("truth_csv"):
        # A real recording: the truth is a file with the columns sec, nsec, x, y, z, qx, qy, qz, qw.
        rows = np.loadtxt(meta["truth_csv"], delimiter=",", comments="#")
        truth_t, truth_p, truth_q = rows[:, 0] + rows[:, 1] * 1e-9, rows[:, 2:5], rows[:, 5:9]
    result.update({"failure": failure, "events": events, "return_codes": codes, "wall_replay_s": wall_replay,
                   "scans_sent": len(scans), "peak_rss_mb": rss})
    result.update(evaluate(out, scans, state, (truth_t, truth_p, truth_q), period, cpu0, cpu1, meta, slam, keep_clouds,
                           slam_dir))
    if slam:
        # Keep the map files only on request: the map of the base run has 64 MB.
        if keep_clouds:
            (out / "slam_data").mkdir(exist_ok=True)
            for pcd in slam_dir.glob("map_cloud*.pcd"):
                shutil.copy2(pcd, out / "slam_data" / pcd.name)
        shutil.rmtree(slam_dir, ignore_errors=True)
    result["log_counts"] = count_log_lines(out)
    (out / "run.json").write_text(json.dumps(result, indent=1, default=float))
    return result


def count_log_lines(out: pathlib.Path) -> dict:
    """Count the warnings that the nodes print."""
    patterns = {"not_converged": "Optimization has not converged", "no_imu": "No relevant IMU measurements",
                "no_loop": "No loop closures were detected", "loop_found": "edges were detected",
                "gicp_no_corr": "No correspondences in GICP"}
    counts = {}
    for name in ("lio_3d_node.log", "slam_3d_node.log"):
        path = out / name
        if path.is_file():
            text = path.read_text(errors="replace")
            for key, pat in patterns.items():
                counts[key] = counts.get(key, 0) + text.count(pat)
    return counts


def trajectory_errors(est_p, est_q, t_eval, truth, period: float) -> dict:
    """ATE, RPE over 1 s and drift numbers of one estimated trajectory. Arrays go to the key "_arrays"."""
    ref_p, ref_r = metrics.interpolate_poses(truth[0], truth[1], truth[2], t_eval)
    est_r = rig.rot_from_quat(est_q)
    a = metrics.ate(est_p, ref_p)
    r = metrics.rpe(est_p, est_r, ref_p, ref_r, metrics.pairs_by_time(t_eval, RPE_DELTA, 0.25 * period))
    start_err = metrics.start_aligned_error(est_p, est_r, ref_p, ref_r)
    rot_err = metrics.rotation_error_deg(est_r, ref_r, a["rot"])
    length = metrics.path_length(ref_p)
    finite = bool(np.all(np.isfinite(est_p)))
    out = {"ate_rmse": a["rmse"], "ate_mean": a["mean"], "ate_max": a["max"],
           "rot_err_mean_deg": float(rot_err.mean()), "rot_err_max_deg": float(rot_err.max()),
           "rpe_trans_rmse": r["trans_rmse"], "rpe_rot_mean_deg": r["rot_mean_deg"], "rpe_pairs": r["pairs"],
           "end_error_start_aligned": float(start_err[-1]), "max_error_start_aligned": float(start_err.max()),
           "path_length": length, "end_error_percent": 100.0 * float(start_err[-1]) / max(length, 1e-9),
           "poses": int(len(est_p)), "diverged": (not finite) or (not a["rmse"] < DIVERGED_ATE),
           "align_rot": a["rot"].tolist(), "align_trans": a["trans"].tolist()}
    out["_arrays"] = {"ref_p": ref_p, "aligned": a["aligned"], "err": a["errors"], "start_err": start_err}
    return out


def evaluate(out, scans, state, truth, period, cpu0, cpu1, meta, slam, keep_clouds, slam_dir) -> dict:
    res = {}
    arrays = {}
    truth = (np.asarray(truth[0]), np.asarray(truth[1]), np.asarray(truth[2]))
    if len(truth[0]) < 2 or not scans:
        return {"evaluated": False}
    ns_all = np.array([s["ns"] for s in scans], dtype=np.int64)
    have = np.array([n in state["poses"] for n in ns_all])
    used = np.array([state["deskewed"].get(int(n), 0) > 0 for n in ns_all]) & have
    # A real recording can have scans before or after its truth. They get no error value.
    in_truth = (ns_all * 1e-9 + period >= truth[0][0]) & (ns_all * 1e-9 + period <= truth[0][-1])
    res["scans_outside_truth"] = int((used & ~in_truth).sum())
    res["scans_with_pose"] = int(have.sum())
    res["scans_used_by_lio"] = int(used.sum())
    res["scans_lost"] = int((~have).sum())
    res["scans_lost_first_indices"] = [int(i) for i in np.flatnonzero(~have)[:40]]
    lat = np.array([s["latency"] for s in scans])[used]
    lat = lat[np.isfinite(lat)]
    if lat.size:
        res["latency_ms"] = {"mean": float(lat.mean() * 1e3), "median": float(np.median(lat) * 1e3),
                             "p95": float(np.percentile(lat, 95) * 1e3), "max": float(lat.max() * 1e3)}
    n_used = max(int(used.sum()), 1)
    sensor_time = len(scans) * period
    res["cpu_s"] = {k: cpu1[k] - cpu0[k] for k in cpu1 if k in cpu0}
    res["cpu_ms_per_scan"] = {k: 1e3 * v / n_used for k, v in res["cpu_s"].items()}
    res["cpu_load_percent"] = {k: 100.0 * v / sensor_time for k, v in res["cpu_s"].items()}
    res["lio_map_points"] = {"updates": len(state["lio_map_sizes"]),
                             "mean": float(np.mean(state["lio_map_sizes"])) if state["lio_map_sizes"] else 0.0,
                             "max": int(np.max(state["lio_map_sizes"])) if state["lio_map_sizes"] else 0,
                             "last": int(state["lio_map_sizes"][-1]) if state["lio_map_sizes"] else 0}
    if not (used & in_truth).any():
        res["evaluated"] = False
        return res
    idx = np.flatnonzero(used & in_truth)
    ns = ns_all[idx]
    stamps = ns * 1e-9
    est_p = np.array([state["poses"][int(n)][0] for n in ns])
    est_q = np.array([state["poses"][int(n)][1] for n in ns])
    # The node stamps a pose with the header stamp of the scan. The state belongs to the end of the scan
    # (IMU samples of the whole scan are integrated first: lio_3d_interface.cpp:158-190). We measure both.
    by_offset = {}
    for name, offset in (("scan_start", 0.0), ("scan_middle", 0.5 * period), ("scan_end", period)):
        by_offset[name] = metrics.ate(est_p, metrics.interpolate_poses(*truth, stamps + offset)[0])["rmse"]
    res["ate_rmse_by_time_offset"] = by_offset
    t_eval = stamps + period
    lio = trajectory_errors(est_p, est_q, t_eval, truth, period)
    arr = lio.pop("_arrays")
    res["lio"] = lio
    arrays.update({"t": t_eval, "lio_p": est_p, "lio_q": est_q, "truth_p": arr["ref_p"], "lio_aligned": arr["aligned"],
                   "lio_err": arr["err"], "lio_start_err": arr["start_err"],
                   "latency": np.array([s["latency"] for s in scans])[idx],
                   "truth_all_t": truth[0][::20], "truth_all_p": truth[1][::20]})
    if state["lio_map_last"] is not None and keep_clouds:
        arrays["lio_map"] = state["lio_map_last"]
    if slam:
        got = np.array([int(n) in state["tf_map"] for n in ns])
        res["slam_scans"] = int(got.sum())
        slam_lat = np.array([s["slam_latency"] for s in scans])[idx]
        slam_lat = slam_lat[np.isfinite(slam_lat)]
        if slam_lat.size:
            res["slam_latency_ms"] = {"mean": float(slam_lat.mean() * 1e3), "median": float(np.median(slam_lat) * 1e3),
                                      "p95": float(np.percentile(slam_lat, 95) * 1e3), "max": float(slam_lat.max() * 1e3)}
        if got.sum() > 10:
            sel = np.flatnonzero(got)
            mp, mq = [], []
            for i in sel:
                tp, tq = state["tf_map"][int(ns[i])]
                r_mo = rig.rot_from_quat(tq)
                mp.append(r_mo @ est_p[i] + tp)
                mq.append(rig.quat_from_rot(r_mo @ rig.rot_from_quat(est_q[i])))
            mp, mq = np.array(mp), np.array(mq)
            online = trajectory_errors(mp, mq, t_eval[sel], truth, period)
            arr = online.pop("_arrays")
            res["slam_online"] = online
            # The same scans for the LIO, so that the two numbers compare the same poses.
            lio_same = trajectory_errors(est_p[sel], est_q[sel], t_eval[sel], truth, period)
            lio_same.pop("_arrays")
            res["lio_on_slam_scans"] = lio_same
            arrays.update({"slam_t": t_eval[sel], "slam_p": mp, "slam_q": mq, "slam_aligned": arr["aligned"],
                           "slam_err": arr["err"], "slam_start_err": arr["start_err"], "slam_truth_p": arr["ref_p"]})
        graph = state["graph"] or []
        res["graph"] = {"keyframes": len(graph), "loop_edges": int(state["loop_edges"]), "odom_edges": int(state["odom_edges"]),
                        "updates_of_filtered_map": len(state["slam_map_sizes"]),
                        "filtered_map_points_last": int(state["slam_map_sizes"][-1]) if state["slam_map_sizes"] else 0}
        if len(graph) >= 3 and len(state["graph_stamps"]) == len(graph):
            gp = np.array([g[0] for g in graph])
            gq = np.array([g[1] for g in graph])
            gt = np.array(state["graph_stamps"]) * 1e-9 + period
            ref_p, _ = metrics.interpolate_poses(*truth, gt)
            a = metrics.ate(gp, ref_p)
            res["graph"].update({"ate_rmse": a["rmse"], "ate_max": a["max"]})
            arrays.update({"graph_p": gp, "graph_q": gq, "graph_t": gt, "graph_truth_p": ref_p, "graph_aligned": a["aligned"]})
        if state["loop_history"]:
            hist = np.array(state["loop_history"], dtype=np.float64)
            arrays["loop_history_t"] = hist[:, 0] * 1e-9 + period
            arrays["loop_history_n"] = hist[:, 1]
        if state["slam_map_last"] is not None and keep_clouds:
            arrays["slam_filtered_map"] = state["slam_map_last"]
        pcds = sorted(pathlib.Path(slam_dir).glob("map_cloud*.pcd"))
        if pcds:
            pts = np.concatenate([read_pcd_xyz(p) for p in pcds])
            res["slam_map_pcd"] = {"files": len(pcds), "points": int(len(pts)),
                                   "bytes": int(sum(p.stat().st_size for p in pcds))}
            if keep_clouds:
                keep = pts[:: max(1, len(pts) // 400000)]
                arrays["slam_map"] = keep.astype(np.float32)
    res["evaluated"] = True
    np.savez_compressed(out / "run.npz", **arrays)
    return res


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--bag", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--domain", type=int, required=True, help="ROS_DOMAIN_ID of this run (1 to 101)")
    parser.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                        help="one value of lio_3d_params.yaml, for example estimator.use_loose_coupling=true")
    parser.add_argument("--slam", action="store_true", help="start slam_3d_node too")
    parser.add_argument("--slam-set", action="append", default=[], metavar="KEY=VALUE",
                        help="one value of slam_3d_params.yaml")
    parser.add_argument("--localizer-map", type=pathlib.Path, default=None,
                        help="directory with .pcd files: the LIO node runs as a localizer in this map")
    parser.add_argument("--mode", choices=["locked", "realtime"], default="locked")
    parser.add_argument("--max-scans", type=int, default=None)
    parser.add_argument("--keep-clouds", action="store_true", help="store the map of the SLAM node in run.npz")
    parser.add_argument("--scratch", default=None, help="local directory for the keyframe files. Default $PLAIN_SLAM_SCRATCH or /tmp")
    args = parser.parse_args()
    lio_set = {k: parse_value(v) for k, v in (item.split("=", 1) for item in args.set)}
    slam_set = {k: parse_value(v) for k, v in (item.split("=", 1) for item in args.slam_set)}
    try:
        res = run(args.bag, args.out, args.domain, lio_set, args.slam, slam_set, args.localizer_map, args.mode,
                  args.max_scans, args.keep_clouds, args.scratch)
    except DomainBusy as exc:
        print(f"[plain_slam_replay] {exc}", file=sys.stderr)
        return 3
    brief = {k: res.get(k) for k in ("failure", "events", "scans_sent", "scans_used_by_lio", "scans_lost",
                                     "latency_ms", "cpu_ms_per_scan", "ate_rmse_by_time_offset", "log_counts")}
    brief["lio"] = res.get("lio")
    for key in ("slam_online", "graph", "slam_map_pcd"):
        if key in res:
            brief[key] = res[key]
    print(json.dumps(brief, indent=1, default=float))
    return 0 if res.get("failure") is None and res.get("evaluated") else 1


if __name__ == "__main__":
    sys.exit(main())
