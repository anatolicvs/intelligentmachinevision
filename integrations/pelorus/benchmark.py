"""Run Pelorus and our GenZ-LIO-style filter on the simulated bags of integrations/plain_slam, against the truth.

    $PELORUS_HOME/venv/bin/python -m integrations.pelorus.benchmark run --method pelorus --bag BAG_DIR --out OUT.npz
    $PELORUS_HOME/venv/bin/python -m integrations.pelorus.benchmark all          # 5 seeds, both methods, then results.json
    $PELORUS_HOME/venv/bin/python -m integrations.pelorus.benchmark report       # results.json from the saved runs

Each method gets the same messages of the same bag. The pose is the pose of the IMU frame at the end of a scan.
The metrics are those of integrations/plain_slam/metrics.py, so the plain_slam numbers of that lesson compare directly.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import time

import numpy as np

from integrations.plain_slam import metrics, rig

HERE = pathlib.Path(__file__).resolve().parent
IMV_DATA = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()  # large data, outside the repository
HOME = pathlib.Path(os.environ.get("PELORUS_HOME", IMV_DATA / "pelorus"))
CONFIG = HERE / "configs" / "sim_loop.rl"
RESULTS = HERE / "results.json"
PLAIN_SLAM = HERE.parent / "plain_slam" / "figures" / "plain_slam_results.json"
CLOUD, IMU, TRUTH = "/sim/lidar/points", "/sim/imu", "/sim/truth/pose"
T_BL = np.array([0.10, 0.0, 0.15])  # m, LiDAR origin in the IMU frame, integrations/plain_slam/rig.py
SEEDS = (0, 1, 2, 3, 4)


def stamp(header) -> float:
    return header.stamp.sec + 1e-9 * header.stamp.nanosec


def messages(bag: pathlib.Path, topics=(CLOUD, IMU, TRUTH)):
    """(topic, message) of the bag in log-time order."""
    from mcap_ros2.reader import read_ros2_messages

    path = next(bag.glob("*.mcap"))
    with open(path, "rb") as f:
        for m in read_ros2_messages(f, topics=list(topics)):
            yield m.channel.topic, m.ros_msg


def cloud_arrays(msg):
    """Points (N, 3) in the LiDAR frame and their absolute times (N,) in s, without the empty returns."""
    dtype = np.dtype({"names": ["x", "y", "z", "t"], "formats": ["<f4", "<f4", "<f4", "<f8"],
                      "offsets": [0, 4, 8, next(f.offset for f in msg.fields if f.name == "timestamp")],
                      "itemsize": msg.point_step})
    raw = np.frombuffer(bytes(msg.data), dtype=dtype)
    xyz = np.stack([raw["x"], raw["y"], raw["z"]], axis=1).astype(np.float64)
    keep = np.isfinite(xyz).all(axis=1) & (np.linalg.norm(xyz, axis=1) > 0.1)
    return xyz[keep], raw["t"][keep].astype(np.float64)


def imu_row(m):
    a, w = m.linear_acceleration, m.angular_velocity
    return [stamp(m.header), a.x, a.y, a.z, w.x, w.y, w.z]


def run_pelorus(bag, threads: int):
    """Pelorus through its Python wheel, on the CPU, one message at a time in bag order."""
    import tempfile

    import pelorus

    text = CONFIG.read_text() + f"\nparallelism {{\n  backend = CPU\n  num_threads = {threads}\n  pipelining = Sequential\n}}\n"
    with tempfile.NamedTemporaryFile("w", suffix=".rl") as f:
        f.write(text)
        f.flush()
        lio = pelorus.Handle(f.name, device_specific_pointcloud2=True)
    truth, rows, ends = [], [], []

    def drain():
        while (o := lio.try_recv()) is not None:
            rows.append((o["timestamp_sec"] + 1e-9 * o["timestamp_nanosec"], *o["position"], *o["orientation"],
                         o.get("processing_time_ns", 0) * 1e-6))

    for topic, m in messages(bag):
        if topic == TRUTH:
            p, q = m.pose.position, m.pose.orientation
            truth.append((stamp(m.header), p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        elif topic == IMU:
            lio.add_imu_ros(m)
        else:
            lio.add_pointcloud2_ros(m)
            ends.append(stamp(m.header))
        drain()
    for _ in range(50):
        time.sleep(0.02)
        drain()
    a = np.array(rows)
    quat = a[:, [5, 6, 7, 4]]  # w, x, y, z -> x, y, z, w
    return {"t": a[:, 0], "p": a[:, 1:4], "q": quat, "ms": a[:, 8], "truth": np.array(truth), "scans": len(ends),
            "version": pelorus.Handle.version()}


def run_filter(bag, threads: int):
    """Our NumPy filter after GenZ-LIO (fundamentals/lidar_inertial_odometry), points moved to the IMU frame."""
    from fundamentals.lidar_inertial_odometry import odometry

    odo = odometry.Odometry()
    odo.x.g = np.array([0.0, 0.0, -rig.G_NODE])
    truth, t, p, r, ms, imu, scans = [], [], [], [], [], [], 0
    epoch = None
    for topic, m in messages(bag):
        if topic == TRUTH:
            a, q = m.pose.position, m.pose.orientation
            truth.append((stamp(m.header), a.x, a.y, a.z, q.x, q.y, q.z, q.w))
        elif topic == IMU:
            imu.append(imu_row(m))
        else:
            scans += 1
            xyz, times = cloud_arrays(m)
            t0, t1 = stamp(m.header), float(times.max())
            epoch = t0 if epoch is None else epoch
            block = np.array([row for row in imu if row[0] <= t1])
            imu = [row for row in imu if row[0] > t1]
            if not len(block):
                continue
            block[:, 0] -= epoch  # seconds near zero keep the precision of the time steps
            c = time.perf_counter()
            out = odo.register_scan(xyz + T_BL, times - t0, t0 - epoch, t1 - epoch, block)
            if out["valid"]:
                t.append(t1)
                p.append(out["p"])
                r.append(out["R"])
                ms.append((time.perf_counter() - c) * 1e3)
    return {"t": np.array(t), "p": np.array(p), "R": np.array(r), "ms": np.array(ms), "truth": np.array(truth),
            "scans": scans, "version": "fundamentals/lidar_inertial_odometry"}


def score(run) -> dict:
    """ATE and RPE of one run against the truth, both interpolated at the times of the estimate."""
    tr = run["truth"]
    inside = (run["t"] >= tr[0, 0]) & (run["t"] <= tr[-1, 0])
    t, p = run["t"][inside], run["p"][inside]
    rot = run["R"][inside] if "R" in run else rig.rot_from_quat(run["q"][inside])
    ref_p, ref_r = metrics.interpolate_poses(tr[:, 0], tr[:, 1:4], tr[:, 4:8], t)
    a = metrics.ate(p, ref_p)
    e = metrics.rpe(p, rot, ref_p, ref_r, metrics.pairs_by_time(t, 1.0, 0.02))
    start = metrics.start_aligned_error(p, rot, ref_p, ref_r)
    length = metrics.path_length(ref_p)
    return {"poses": int(len(t)), "scans": int(run["scans"]), "ate_rmse": a["rmse"], "ate_max": a["max"],
            "rpe_1s_trans_rmse": e["trans_rmse"], "rpe_1s_rot_mean_deg": e["rot_mean_deg"],
            "end_error_start_aligned": float(start[-1]), "path_length": length,
            "ms_mean": float(np.mean(run["ms"])), "ms_p95": float(np.percentile(run["ms"], 95))}


def web_run(proof: pathlib.Path, bag: pathlib.Path) -> dict:
    """The poses that the browser page reported (web_proof.py), with the truth of the bag."""
    m = json.loads(proof.read_text())
    a = np.array(m["path"])  # end time of the scan, position, orientation w x y z
    truth = [(stamp(x.header), x.pose.position.x, x.pose.position.y, x.pose.position.z, x.pose.orientation.x,
              x.pose.orientation.y, x.pose.orientation.z, x.pose.orientation.w)
             for topic, x in messages(bag, [TRUTH])]
    return {"t": a[:, 0], "p": a[:, 1:4], "q": a[:, [5, 6, 7, 4]], "truth": np.array(truth), "scans": m["done"]["clouds"],
            "ms": np.array([1e3 * m["done"]["seconds"] / m["done"]["clouds"]]), "version": m["started"]["backend"]}


def cmd_web(args) -> None:
    """Score the browser run against the truth, and the native run over the same scans."""
    run = web_run(pathlib.Path(args.proof), HOME / "bags" / "base_seed0")
    native = dict(np.load(HOME / "runs" / "pelorus_seed0.npz"))
    keep = native["t"] <= run["t"][-1] + 1e-3
    for k in ("t", "p", "q", "ms"):
        native[k] = native[k][keep]
    result = json.loads(pathlib.Path(args.out).read_text())
    result["browser_40s"] = {"browser": score(run), "native": score(native), "backend": run["version"]}
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["browser_40s"], indent=1))


def cmd_time(args) -> None:
    """Time per scan of Pelorus with nothing else of this script running: seed 0, three repeats."""
    rows = []
    for _ in range(3):
        r = run_pelorus(HOME / "bags" / "base_seed0", args.threads)
        rows.append({"ms_mean": float(r["ms"].mean()), "ms_p95": float(np.percentile(r["ms"], 95))})
    result = json.loads(pathlib.Path(args.out).read_text())
    result["serial_timing"] = {"threads": args.threads, "pelorus": rows, "load_1min": os.getloadavg()[0]}
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result["serial_timing"]))


def cmd_run(args) -> None:
    run = (run_pelorus if args.method == "pelorus" else run_filter)(pathlib.Path(args.bag), args.threads)
    out = pathlib.Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **run)
    print(args.method, args.bag, json.dumps(score(run)))


def cmd_all(args) -> None:
    """All runs at once, each a process with a few threads."""
    env = {**os.environ, "OMP_NUM_THREADS": str(args.threads), "OPENBLAS_NUM_THREADS": str(args.threads)}
    jobs = []
    for seed in SEEDS:
        for method in ("pelorus", "filter"):
            cmd = [sys.executable, "-m", "integrations.pelorus.benchmark", "run", "--method", method, "--threads",
                   str(args.threads), "--bag", str(HOME / "bags" / f"base_seed{seed}"), "--out",
                   str(HOME / "runs" / f"{method}_seed{seed}.npz")]
            jobs.append(subprocess.Popen(cmd, env=env, cwd=HERE.parent.parent))
    if any(j.wait() for j in jobs):
        sys.exit("a run failed")
    cmd_report(args)


def cmd_report(args) -> None:
    result = {"bags": "integrations/plain_slam/make_bag.py, base case, seeds 0 to 4", "threads": args.threads,
              "cpu": next((l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")), ""),
              "rpe_step_s": 1.0, "methods": {}}
    for method in ("pelorus", "filter"):
        runs = [dict(np.load(HOME / "runs" / f"{method}_seed{s}.npz")) for s in SEEDS]
        rows = [score(r) for r in runs]
        result["methods"][method] = {"version": str(runs[0]["version"]), "seeds": rows,
                                     "summary": {k: metrics.summary([r[k] for r in rows]) for k in rows[0]}}
    old = json.loads(pathlib.Path(args.out).read_text()) if pathlib.Path(args.out).exists() else {}
    result.update({k: old[k] for k in ("browser_40s", "serial_timing") if k in old})
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1) + "\n")
    for m, r in result["methods"].items():
        s = r["summary"]
        print(f"{m}: ATE {s['ate_rmse']['mean']:.4f} +- {s['ate_rmse']['ci95']:.4f} m, {s['ms_mean']['mean']:.1f} ms")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--method", choices=("pelorus", "filter"), required=True)
    r.add_argument("--bag", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--threads", type=int, default=3)
    for name in ("all", "report", "web", "time"):
        s = sub.add_parser(name)
        s.add_argument("--threads", type=int, default=3)
        s.add_argument("--out", default=str(RESULTS))
        if name == "web":
            s.add_argument("proof")
    args = ap.parse_args()
    {"run": cmd_run, "all": cmd_all, "report": cmd_report, "web": cmd_web, "time": cmd_time}[args.cmd](args)


if __name__ == "__main__":
    main()
