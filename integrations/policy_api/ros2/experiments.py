# SPDX-License-Identifier: Apache-2.0
"""Measured multi-process ROS 2 pipeline experiments.

    bash integrations/policy_api/ros2/run.sh experiments qos
    bash integrations/policy_api/ros2/run.sh experiments executor
    bash integrations/policy_api/ros2/run.sh experiments transport
    bash integrations/policy_api/ros2/run.sh experiments pipeline
    bash integrations/policy_api/ros2/run.sh experiments all
    bash integrations/policy_api/ros2/run.sh experiments gpu_trt   # GPU node with built TRT engines

Each case spawns all four ROS 2 nodes as separate OS processes with LOCALHOST discovery and a dedicated
ROS_DOMAIN_ID, waits for perception readiness, replays camera frames at wall-clock pace, collects each
node's JSONL log on clean SIGTERM shutdown, and writes summary statistics to ros2/results/<name>.json.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import platform
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from integrations.policy_api import freshness
from integrations.policy_api.ros2 import common

HERE = pathlib.Path(__file__).resolve().parent
RESULTS = HERE / "results"


def _percentiles(vals: list[float]) -> dict | None:
    if not vals:
        return None
    x = np.asarray(vals, float)
    return {
        "n": int(x.size),
        "p50_ms": float(np.percentile(x, 50)),
        "p95_ms": float(np.percentile(x, 95)),
        "p99_ms": float(np.percentile(x, 99)),
        "mean_ms": float(x.mean()),
        "min_ms": float(x.min()),
        "max_ms": float(x.max()),
    }


def _host_facts() -> dict:
    info = {
        "node": os.environ.get("IMV_NODE_ALIAS", "not recorded"),
        "python": platform.python_version(),
        "cpu": "unknown",
        "cpus_for_this_process": len(os.sched_getaffinity(0)),
        "slurm_job": os.environ.get("SLURM_JOB_ID"),
    }
    try:
        for line in pathlib.Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                info["cpu"] = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return info


def _ros_cmd(module: str, params: dict) -> list[str]:
    cmd = [sys.executable, "-m", f"integrations.policy_api.ros2.{module}", "--ros-args"]
    for k, v in params.items():
        if isinstance(v, bool):
            val = "true" if v else "false"
        elif isinstance(v, (list, tuple)):
            val = json.dumps(list(v))
        else:
            val = str(v)
        cmd.extend(["-p", f"{k}:={val}"])
    return cmd


def _terminate_clean(procs: list[subprocess.Popen], timeout_s: float = 5.0) -> None:
    for p in procs:
        if p.poll() is None:
            p.send_signal(signal.SIGTERM)
    deadline = time.monotonic() + timeout_s
    for p in procs:
        rem = max(0.1, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait(timeout=2.0)


def summarize_logs(log_dir: pathlib.Path, duration_s: float) -> dict:
    """Compute stage latencies, drop rates, throughput, and freshness.decision_age from node JSONL logs."""
    cam_rows = common.read_jsonl(log_dir / "camera.jsonl")
    perc_rows = common.read_jsonl(log_dir / "perception.jsonl")
    geo_rows = common.read_jsonl(log_dir / "geometry.jsonl")
    dec_rows = common.read_jsonl(log_dir / "decision.jsonl")

    cam_by_key = {r["key"]: r for r in cam_rows}
    perc_by_key = {r["key"]: r for r in perc_rows}

    cam_late = [r["late"] * 1e3 for r in cam_rows]
    cam_pub_ms = [r["publish_s"] * 1e3 for r in cam_rows]
    cam_to_perc = [(r["t_recv"] - cam_by_key[r["key"]]["t_pub"]) * 1e3
                   for r in perc_rows if r["key"] in cam_by_key]
    perc_detect = [r["detect_s"] * 1e3 for r in perc_rows]
    perc_conv = [r["convert_s"] * 1e3 for r in perc_rows]
    perc_to_geo = [(r["t_recv"] - perc_by_key[r["key"]]["t_pub"]) * 1e3
                   for r in geo_rows if r["key"] in perc_by_key]
    geo_ok = [r for r in geo_rows if r.get("t_pub") is not None]
    e2e_ground = [(r["t_pub"] - cam_by_key[r["key"]]["stamp"]) * 1e3
                  for r in geo_ok if r["key"] in cam_by_key]

    # Cross-check decision_age over the active camera replay window (exclude post-camera drain ticks).
    last_cam_t = cam_rows[-1]["t_pub"] if cam_rows else float("inf")
    answers = [(r["t_pub"], cam_by_key[r["key"]]["stamp"]) for r in geo_ok if r["key"] in cam_by_key]
    dec_active = [r for r in dec_rows if r["tick_t"] <= last_cam_t]
    dec_with_target = [r for r in dec_active if r.get("age_s") is not None]
    dec_age_logged = [r["age_s"] * 1e3 for r in dec_with_target]
    tick_times = [r["tick_t"] for r in dec_active]
    offline_ages = [a * 1e3 for a in freshness.decision_age(answers, tick_times) if a is not None]

    perc_span = (perc_rows[-1]["t_pub"] - perc_rows[0]["t_recv"]) if len(perc_rows) >= 2 else duration_s
    perc_hz = (len(perc_rows) / perc_span) if perc_span > 0 else 0.0
    n_cam = len(cam_rows)
    n_perc = len(perc_rows)
    n_found = sum(1 for r in perc_rows if r.get("found"))
    stale_stops = sum(1 for r in dec_with_target if not r.get("fresh"))
    n_dec_t = len(dec_with_target)

    xs = [r["X"] for r in geo_ok if r.get("X") is not None]
    ys = [r["Y"] for r in geo_ok if r.get("Y") is not None]
    return {
        "counts": {
            "camera_published": n_cam,
            "perception_processed": n_perc,
            "perception_found": n_found,
            "geometry_published": len(geo_ok),
            "decision_ticks": len(dec_rows),
            "decision_ticks_with_target": n_dec_t,
            "stale_stops": stale_stops,
        },
        "drop_rate": float(1.0 - n_perc / n_cam) if n_cam > 0 else None,
        "stale_stop_rate": float(stale_stops / n_dec_t) if n_dec_t > 0 else None,
        "perception_hz": round(float(perc_hz), 2),
        "frame_bytes": int(cam_rows[0]["bytes"]) if cam_rows else 0,
        "camera_lateness": _percentiles(cam_late),
        "camera_publish": _percentiles(cam_pub_ms),
        "cam_to_perc_transport": _percentiles(cam_to_perc),
        "perc_convert": _percentiles(perc_conv),
        "perc_detect": _percentiles(perc_detect),
        "perc_to_geo_transport": _percentiles(perc_to_geo),
        "e2e_capture_to_ground": _percentiles(e2e_ground),
        "decision_age_live": _percentiles(dec_age_logged),
        "decision_age_freshness_fn": _percentiles(offline_ages),
        "ground_xy_mean_m": [round(float(np.mean(xs)), 3), round(float(np.mean(ys)), 3)] if xs else None,
    }


def run_case(name: str, camera_p: dict, perception_p: dict, geometry_p: dict, decision_p: dict,
             duration_s: float, domain_id: int, ready_timeout_s: float = 30.0) -> dict:
    """Spawn all four nodes as separate processes, replay for duration_s, and summarize their JSONL logs."""
    with tempfile.TemporaryDirectory(prefix=f"ros2_{name}_") as td:
        log_dir = pathlib.Path(td)
        env = os.environ.copy()
        env["ROS2_PIPE_LOG_DIR"] = str(log_dir)
        env["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
        env["ROS_DOMAIN_ID"] = str(domain_id)
        env["PYTHONUNBUFFERED"] = "1"

        dec_p = subprocess.Popen(_ros_cmd("decision_node", decision_p), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        geo_p = subprocess.Popen(_ros_cmd("geometry_node", geometry_p), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        perc_p = subprocess.Popen(_ros_cmd("perception_node", perception_p), env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        # Wait until perception_node logs its startup banner (important when loading Florence/TRT on GPU).
        deadline = time.monotonic() + ready_timeout_s
        ready = False
        perc_lines: list[str] = []
        assert perc_p.stdout is not None
        import select

        while time.monotonic() < deadline:
            if perc_p.poll() is not None:
                rem = perc_p.stdout.read()
                if rem:
                    perc_lines.append(rem)
                break
            r, _, _ = select.select([perc_p.stdout], [], [], 0.2)
            if r:
                line = perc_p.stdout.readline()
                if line:
                    perc_lines.append(line.strip())
                    if "backend " in line:
                        ready = True
                        break
        if not ready:
            _terminate_clean([perc_p, geo_p, dec_p])
            raise RuntimeError(f"[{name}] perception_node failed to become ready: {perc_lines[-5:]}")
        # Brief DDS discovery settle time before camera starts publishing.
        time.sleep(1.0)

        cam_cfg = dict(camera_p)
        cam_cfg["duration"] = duration_s
        cam_p = subprocess.Popen(_ros_cmd("camera_node", cam_cfg), env=env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            cam_p.wait(timeout=duration_s + 25.0)
        except subprocess.TimeoutExpired:
            cam_p.kill()
            cam_p.wait(timeout=2.0)

        # Drain in-flight messages before shutting down subscribers cleanly so logs flush.
        time.sleep(0.8)
        _terminate_clean([perc_p, geo_p, dec_p])

        summary = summarize_logs(log_dir, duration_s)
        summary["params"] = {
            "camera": cam_cfg,
            "perception": perception_p,
            "geometry": geometry_p,
            "decision": decision_p,
        }
        return summary


def _base_domain(offset: int) -> int:
    return ((os.getuid() * 7 + os.getpid() + offset) % 90) + 10


def exp_qos(duration_s: float = 6.0) -> dict:
    """QoS freshness vs FIFO queueing under 3x perception overload (30 fps camera, 100 ms perception)."""
    rep = {"host": _host_facts(), "experiment": "qos_freshness", "duration_s": duration_s, "cases": {}}
    configs = [
        ("best_effort_depth1", "best_effort", 1),
        ("reliable_depth50", "reliable", 50),
    ]
    for i, (label, rel, depth) in enumerate(configs):
        cam = {"source": "video", "seconds": 10.0, "width": 1280, "height": 720, "fps": 30.0,
               "qos_reliability": rel, "qos_depth": depth}
        perc = {"backend": "stub", "service_ms": 100.0, "stub_work": "sleep",
                "qos_reliability": rel, "qos_depth": depth, "executor": "single"}
        geo = {"cam_height": 2.0, "pitch_deg": 30.0, "qos_reliability": rel, "qos_depth": depth}
        dec = {"control_hz": 20.0, "max_age_s": 0.5, "qos_reliability": rel, "qos_depth": depth}
        rep["cases"][label] = run_case(label, cam, perc, geo, dec, duration_s, _base_domain(i))
        c = rep["cases"][label]
        print(f"[qos] {label}: drop={c['drop_rate']:.2%}, cam->perc p50={c['cam_to_perc_transport']['p50_ms']:.1f} ms, "
              f"e2e p50={c['e2e_capture_to_ground']['p50_ms']:.1f} ms, "
              f"dec_age p95={c['decision_age_live']['p95_ms']:.1f} ms, stale={c['stale_stop_rate']:.2%}", flush=True)
    return rep


def exp_executor(duration_s: float = 5.0) -> dict:
    """SingleThreaded vs MultiThreadedExecutor(4) with GIL-free sleep vs GIL-held spin (80 ms service)."""
    rep = {"host": _host_facts(), "experiment": "executor_gil", "duration_s": duration_s, "cases": {}}
    grid = [
        ("single_sleep", "single", "mutually_exclusive", "sleep"),
        ("multi_sleep", "multi", "reentrant", "sleep"),
        ("single_spin", "single", "mutually_exclusive", "spin"),
        ("multi_spin", "multi", "reentrant", "spin"),
    ]
    for i, (label, ex, cg, work) in enumerate(grid):
        cam = {"source": "synthetic", "seconds": 5.0, "width": 640, "height": 360, "fps": 30.0,
               "qos_reliability": "best_effort", "qos_depth": 8}
        perc = {"backend": "stub", "service_ms": 80.0, "stub_work": work,
                "qos_reliability": "best_effort", "qos_depth": 8, "executor": ex, "callback_group": cg}
        geo = {"cam_height": 2.0, "pitch_deg": 30.0, "qos_reliability": "best_effort", "qos_depth": 8}
        dec = {"control_hz": 20.0, "max_age_s": 0.5, "qos_reliability": "best_effort", "qos_depth": 8}
        rep["cases"][label] = run_case(label, cam, perc, geo, dec, duration_s, _base_domain(10 + i))
        c = rep["cases"][label]
        print(f"[executor] {label}: perc_hz={c['perception_hz']:.2f} Hz, processed={c['counts']['perception_processed']}, "
              f"detect p50={c['perc_detect']['p50_ms']:.1f} ms", flush=True)
    return rep


def exp_transport(duration_s: float = 4.0) -> dict:
    """Inter-process DDS transport latency and throughput vs raw RGB8 image resolution at 30 Hz."""
    rep = {"host": _host_facts(), "experiment": "transport_resolution", "duration_s": duration_s, "cases": {}}
    sizes = [(320, 180), (640, 360), (1280, 720), (1920, 1080)]
    for i, (w, h) in enumerate(sizes):
        label = f"{w}x{h}"
        cam = {"source": "synthetic", "seconds": 4.0, "width": w, "height": h, "fps": 30.0,
               "qos_reliability": "best_effort", "qos_depth": 1}
        perc = {"backend": "stub", "service_ms": 0.0, "stub_work": "sleep",
                "qos_reliability": "best_effort", "qos_depth": 1, "executor": "single"}
        geo = {"cam_height": 2.0, "pitch_deg": 30.0, "qos_reliability": "best_effort", "qos_depth": 1}
        dec = {"control_hz": 20.0, "max_age_s": 0.5, "qos_reliability": "best_effort", "qos_depth": 1}
        rep["cases"][label] = run_case(label, cam, perc, geo, dec, duration_s, _base_domain(20 + i))
        c = rep["cases"][label]
        mb = c["frame_bytes"] / 1e6
        print(f"[transport] {label} ({mb:.2f} MB): pub p50={c['camera_publish']['p50_ms']:.2f} ms, "
              f"cam->perc p50={c['cam_to_perc_transport']['p50_ms']:.2f} ms, drop={c['drop_rate']:.2%}", flush=True)
    return rep


def exp_pipeline_cpu(duration_s: float = 6.0) -> dict:
    """Full 4-node pipeline replay on the real loader video (1280x720, 30 Hz, stub 25 ms)."""
    rep = {"host": _host_facts(), "experiment": "pipeline_cpu", "duration_s": duration_s, "cases": {}}
    cam = {"source": "video", "seconds": 10.0, "width": 1280, "height": 720, "fps": 30.0,
           "qos_reliability": "best_effort", "qos_depth": 1}
    perc = {"backend": "stub", "service_ms": 25.0, "stub_work": "sleep",
            "qos_reliability": "best_effort", "qos_depth": 1, "executor": "single"}
    geo = {"cam_height": 2.0, "pitch_deg": 30.0, "qos_reliability": "best_effort", "qos_depth": 1}
    dec = {"control_hz": 20.0, "max_age_s": 0.5, "qos_reliability": "best_effort", "qos_depth": 1}
    rep["cases"]["video_stub_25ms"] = run_case("pipeline_cpu", cam, perc, geo, dec, duration_s, _base_domain(30))
    return rep


def exp_gpu_trt(duration_s: float = 10.0) -> dict:
    """Full 4-node pipeline on GPU with real Florence-2 perception (torch_fp16 vs trt_fp16 vision encoder)."""
    rep = {"host": _host_facts(), "experiment": "pipeline_gpu_trt", "duration_s": duration_s, "cases": {}}
    for i, vision in enumerate(("torch_fp16", "trt_fp16")):
        cam = {"source": "video", "seconds": 15.0, "width": 1280, "height": 720, "fps": 30.0,
               "qos_reliability": "best_effort", "qos_depth": 1}
        perc = {"backend": "florence", "vision": vision, "beams": 1,
                "machine": "wheel_loader", "target_object": "pile",
                "qos_reliability": "best_effort", "qos_depth": 1, "executor": "single"}
        geo = {"cam_height": 2.0, "pitch_deg": 30.0, "qos_reliability": "best_effort", "qos_depth": 1}
        dec = {"control_hz": 20.0, "max_age_s": 0.5, "qos_reliability": "best_effort", "qos_depth": 1}
        rep["cases"][vision] = run_case(f"gpu_{vision}", cam, perc, geo, dec, duration_s,
                                        _base_domain(40 + i), ready_timeout_s=90.0)
        c = rep["cases"][vision]
        print(f"[gpu_trt] {vision}: processed={c['counts']['perception_processed']}, "
              f"found={c['counts']['perception_found']}, detect p50={c['perc_detect']['p50_ms']:.1f} ms, "
              f"e2e p50={c['e2e_capture_to_ground']['p50_ms']:.1f} ms, ground_xy={c['ground_xy_mean_m']}", flush=True)
    return rep


def _write(name: str, data: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    p = RESULTS / f"{name}.json"
    p.write_text(json.dumps(data, indent=1) + "\n")
    print(f"[experiments] wrote {p}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=["qos", "executor", "transport", "pipeline", "gpu_trt", "all"])
    ap.add_argument("--duration", type=float, default=None, help="override replay duration in seconds")
    args = ap.parse_args()
    if args.what in ("qos", "all"):
        _write("qos", exp_qos(args.duration or 6.0))
    if args.what in ("executor", "all"):
        _write("executor", exp_executor(args.duration or 5.0))
    if args.what in ("transport", "all"):
        _write("transport", exp_transport(args.duration or 4.0))
    if args.what in ("pipeline", "all"):
        _write("pipeline_cpu", exp_pipeline_cpu(args.duration or 6.0))
    if args.what == "gpu_trt":
        _write("pipeline_gpu_trt", exp_gpu_trt(args.duration or 10.0))


if __name__ == "__main__":
    main()
