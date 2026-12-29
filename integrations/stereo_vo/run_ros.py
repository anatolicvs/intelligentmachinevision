# SPDX-License-Identifier: Apache-2.0
"""Run twin_vo as ROS 2 nodes, headless: kitti_reader publishes a sequence view, stereo_vo_node tracks it (own code).

One run = two processes, started with `ros2 run` inside the environment of env.sh:
  kitti_reader     publishes SEQ/image_0 and SEQ/image_1 as JPEG CompressedImage topics at `fps`, with the frame
                   index in header.frame_id (third_party/Stereo_VO/twin_vo/src/kitti_reader_node.cpp:35-58, 186-200)
  stereo_vo_node   pairs the images by time stamp, runs the VO on a worker thread, publishes nav_msgs/Odometry on
                   /stereo_vo/odometry and TF, and writes the trajectory file (src/stereo_vo_node.cpp:54-111)
Parallel runs use different ROS_DOMAIN_ID values, so their topics never meet. Discovery stays on the machine
(ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST, set by env.sh).

    source integrations/stereo_vo/env.sh
    python -m integrations.stereo_vo.run_ros --views $STEREO_VO_WS/seq/drone/*/ --fps 10 \
        --out $STEREO_VO_WS/runs/JOB/ros/drone --workers 32

Output: OUT/NAME.txt (frame index + 3 x 4 pose, as kitti_runner) and OUT/runs.jsonl: frames written and frames
dropped by the queue of the node.
"""
from __future__ import annotations

import argparse
import fcntl
import json
import multiprocessing as mp
import os
import pathlib
import re
import signal
import subprocess
import time


def run_one(args: tuple[str, str, float, int, str, int]) -> dict:
    view, out_dir, fps, domain, node_cores, core_b = args
    view_p, out_p = pathlib.Path(view), pathlib.Path(out_dir)
    traj = out_p / f"{view_p.name}.txt"
    tmp = out_p / f"{view_p.name}.{os.getpid()}.tmp"   # renamed at the end: never half a file under the final name
    log_dir = out_p / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), OMP_NUM_THREADS="1", OPENCV_FOR_THREADS_NUM="1",
               ROS_LOG_DIR=str(log_dir / view_p.name))
    node_cmd = ["taskset", "-c", node_cores, "ros2", "run", "twin_vo", "stereo_vo_node", "--ros-args",
                "-p", f"calibration_path:={view_p / 'calib.yaml'}", "-p", f"trajectory_output:={tmp}",
                "-p", "display:=false", "-p", "compressed:=true", "-p", "ground_truth_topic:=''",
                "-p", "queue_size:=5"]
    reader_cmd = ["taskset", "-c", str(core_b), "ros2", "run", "twin_vo", "kitti_reader", "--ros-args",
                  "-p", f"sequence_dir:={view_p}", "-p", f"poses_file:={view_p / 'poses.txt'}",
                  "-p", f"fps:={fps}", "-p", "publish_pose:=false", "-p", "start_delay:=3.0"]
    node_log = (log_dir / f"{view_p.name}_node.log").open("w")
    reader_log = (log_dir / f"{view_p.name}_reader.log").open("w")
    start = time.time()
    node = subprocess.Popen(node_cmd, stdout=node_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    time.sleep(1.0)
    reader = subprocess.Popen(reader_cmd, stdout=reader_log, stderr=subprocess.STDOUT, env=env, start_new_session=True)
    n_frames = len(list((view_p / "image_0").glob("*.png")))
    deadline = start + 30.0 + 3.0 * n_frames / fps
    status = "timeout"
    while time.time() < deadline:
        time.sleep(0.5)
        if "End of sequence" in (log_dir / f"{view_p.name}_reader.log").read_text():
            status = "ok"
            break
        if reader.poll() is not None or node.poll() is not None:
            status = "process exited"
            break
    # Let the node finish its queue: wait until the trajectory file stops growing.
    last, still = -1, 0
    while status == "ok" and still < 4 and time.time() < deadline:
        size = tmp.stat().st_size if tmp.exists() else 0
        still = still + 1 if size == last else 0
        last = size
        time.sleep(0.5)
    for p in (reader, node):
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGINT)
    for p in (reader, node):
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    node_log.close()
    reader_log.close()
    text = (log_dir / f"{view_p.name}_node.log").read_text()
    dropped = [int(x) for x in re.findall(r"(\d+) frames dropped so far", text)]
    written = sum(1 for _ in tmp.open()) if tmp.exists() else 0
    rec = {"sequence": view_p.name, "method": "twin_vo_ros", "fps": fps, "status": status, "frames": n_frames,
           "written": written, "dropped": max(dropped) if dropped else 0, "wall_s": round(time.time() - start, 2),
           "exit": 0 if status == "ok" and written > 0 else 1, "trajectory": str(traj)}
    # ROS runs are not deterministic (dropped frames). When two jobs ran the same view, the first one to finish
    # keeps it: the file and its record go in together, under a lock, and a later run is thrown away.
    with open(out_p / "runs.lock", "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if rec["exit"] == 0 and not consistent(traj, out_p / "runs.jsonl", view_p.name):
            tmp.replace(traj)
            with (out_p / "runs.jsonl").open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
        elif rec["exit"] != 0:
            with (out_p / "runs.jsonl").open("a") as fh:
                fh.write(json.dumps(rec) + "\n")
    tmp.unlink(missing_ok=True)
    return rec


def consistent(traj: pathlib.Path, log: pathlib.Path, name: str) -> bool:
    """True when the last finished record of `name` in `log` matches the lines of its trajectory file."""
    if not traj.exists() or not log.exists():
        return False
    last = None
    for line in log.read_text().splitlines():
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if r.get("sequence") == name and r.get("exit") == 0:
            last = r
    return last is not None and sum(1 for _ in traj.open()) == last["written"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--views", nargs="+", type=pathlib.Path, required=True)
    ap.add_argument("--fps", default="10", help="playback rate of kitti_reader (upstream default 10), or 'native': "
                    "the camera rate in meta.json of the source folder (fps or camera_hz)")
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--domain-base", type=int, default=120, help="ROS_DOMAIN_ID of worker 0; worker w uses base + w")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cores = sorted(os.sched_getaffinity(0))
    # Three cores per run: two for the node (its VO thread and the callbacks that decode the JPEG images),
    # one for kitti_reader. With one core the callbacks steal time from the VO thread and the queue drops frames.
    workers = max(1, min(args.workers, len(cores) // 3, len(args.views)))
    # Resume after a preemption: a view is done when its trajectory file matches its last finished record.
    views = [v for v in args.views if (v / "calib.yaml").exists()
             and not consistent(args.out / f"{v.name}.txt", args.out / "runs.jsonl", v.name)]
    workers = max(1, min(workers, len(views)))
    tasks = [(str(v), str(args.out), playback_fps(v, args.fps), args.domain_base + k % workers,
              f"{cores[3 * (k % workers)]},{cores[3 * (k % workers) + 1]}", cores[3 * (k % workers) + 2])
             for k, v in enumerate(views)]
    start = time.time()
    # Each worker runs its tasks in order, so a domain id is never used by two runs at the same time.
    by_worker = [[t for k, t in enumerate(tasks) if k % workers == w] for w in range(workers)]
    with mp.get_context("spawn").Pool(workers) as pool:
        for _ in pool.imap_unordered(_run_list, by_worker):   # each run writes its own record (run_one)
            pass
    print(json.dumps({"runs": len(tasks), "workers": workers, "seconds": round(time.time() - start, 1)}))


def playback_fps(view: pathlib.Path, fps: str) -> float:
    if fps != "native":
        return float(fps)
    src = pathlib.Path((view / "source.txt").read_text().strip())
    meta = json.loads((src / "meta.json").read_text())
    return float(meta.get("fps") or meta.get("camera_hz"))


def _run_list(tasks):
    return [run_one(t) for t in tasks]


if __name__ == "__main__":
    main()
