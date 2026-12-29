# SPDX-License-Identifier: Apache-2.0
"""Real ROS 2 unit, schema-parity, config, launch and live pub/sub tests (run with pixi -e ros)."""

from __future__ import annotations

import importlib.util
import math
import os
import pathlib
import time

import numpy as np
import pytest
import yaml

rclpy = pytest.importorskip("rclpy")
from geometry_msgs.msg import PointStamped, TwistStamped
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import HistoryPolicy, ReliabilityPolicy
from sensor_msgs.msg import CameraInfo, Image

from integrations.policy_api import freshness, geometry, pins, schema
from integrations.policy_api.ros2 import (
    camera_node,
    common,
    decision_node,
    experiments,
    geometry_node,
    perception_node,
)

ROS2_DIR = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def rclpy_session():
    os.environ["ROS_AUTOMATIC_DISCOVERY_RANGE"] = "LOCALHOST"
    os.environ["ROS_DOMAIN_ID"] = str(((os.getuid() * 19 + os.getpid()) % 80) + 10)
    rclpy.init()
    yield
    if rclpy.ok():
        rclpy.shutdown()


def test_stamp_round_trip_and_boundary_rollover():
    for t in (0.0, 123.456789, 1700000000.125, 100.9999999999):
        st = common.to_stamp(t)
        assert 0 <= st.nanosec < 1_000_000_000
        assert common.from_stamp(st) == pytest.approx(t, abs=1e-6)
        assert common.stamp_key(st) == st.sec * 1_000_000_000 + st.nanosec
    # Boundary regression: 100.9999999999 must round to sec=101, nanosec=0 (not sec=100, nanosec=0).
    edge = common.to_stamp(100.9999999999)
    assert edge.sec == 101 and edge.nanosec == 0


def test_qos_profiles_and_jsonl_log(tmp_path: pathlib.Path, monkeypatch):
    q_be = common.qos("best_effort", 1, "keep_last")
    assert q_be.reliability == ReliabilityPolicy.BEST_EFFORT
    assert q_be.history == HistoryPolicy.KEEP_LAST
    assert q_be.depth == 1

    q_rel = common.qos("reliable", 50, "keep_last")
    assert q_rel.reliability == ReliabilityPolicy.RELIABLE
    assert q_rel.depth == 50

    monkeypatch.setenv("ROS2_PIPE_LOG_DIR", str(tmp_path))
    log = common.JsonlLog("unit")
    log.add(key=1, value=2.5)
    log.add(key=2, value=3.5)
    log.close()
    rows = common.read_jsonl(tmp_path / "unit.jsonl")
    assert rows == [{"key": 1, "value": 2.5}, {"key": 2, "value": 3.5}]


def test_perception_bottom_center_matches_schema_plan():
    # Box in 0..1000 relative schema units -> pixels on 1280 x 720 -> bottom center matches schema.plan.
    ans = {
        "phase": "return",
        "pile": [200, 400, 600, 800],
        "dump": None,
        "bucket": None,
        "machine": None,
    }
    plan = schema.plan(ans, "wheel_loader")
    assert plan["object"] == "pile"
    expected_u = plan["point"][0] * 1280.0 / pins.COORD_MAX
    expected_v = plan["point"][1] * 720.0 / pins.COORD_MAX

    px_box = schema.to_pixels(ans["pile"], 1280, 720)
    u, v = perception_node.box_bottom_center(px_box)
    assert (u, v) == pytest.approx((expected_u, expected_v))

    # Reversed corner order must yield the exact same ground-contact pixel.
    reversed_box = [px_box[2], px_box[3], px_box[0], px_box[1]]
    assert perception_node.box_bottom_center(reversed_box) == pytest.approx((expected_u, expected_v))


def test_decision_compute_twist_signs_and_safety():
    # Target straight ahead beyond stop_dist: positive forward speed, zero yaw rate.
    vx, wz = decision_node.compute_twist(0.0, 5.0, stop_dist_m=1.5)
    assert vx > 0.0 and wz == pytest.approx(0.0)

    # Target to the right (X > 0, Y > 0): clockwise turn -> negative angular.z in ROS FLU base_link.
    vx_r, wz_r = decision_node.compute_twist(2.0, 5.0, stop_dist_m=1.5)
    assert vx_r > 0.0 and wz_r < 0.0

    # Target to the left (X < 0, Y > 0): counter-clockwise turn -> positive angular.z.
    vx_l, wz_l = decision_node.compute_twist(-2.0, 5.0, stop_dist_m=1.5)
    assert vx_l > 0.0 and wz_l > 0.0 and wz_l == pytest.approx(-wz_r)

    # Inside stop distance: forward velocity is zero, yaw still aligns.
    vx_s, _ = decision_node.compute_twist(0.5, 1.0, stop_dist_m=1.5)
    assert vx_s == 0.0

    # Behind camera or NaN: full safe stop.
    assert decision_node.compute_twist(1.0, -2.0) == (0.0, 0.0)
    assert decision_node.compute_twist(float("nan"), 3.0) == (0.0, 0.0)


@pytest.mark.parametrize("cfg_name", ["pipeline.yaml", "reliable_queue.yaml"])
def test_yaml_configs_match_node_defaults(cfg_name: str):
    data = yaml.safe_load((ROS2_DIR / "config" / cfg_name).read_text())
    expected_nodes = {
        "camera": camera_node.DEFAULTS,
        "perception": perception_node.DEFAULTS,
        "geometry": geometry_node.DEFAULTS,
        "decision": decision_node.DEFAULTS,
    }
    assert set(data.keys()) == set(expected_nodes.keys())
    for name, defaults in expected_nodes.items():
        params = data[name]["ros__parameters"]
        assert set(params.keys()) == set(defaults.keys())


def test_launch_description_declares_all_four_nodes():
    launch_path = ROS2_DIR / "launch" / "pipeline.launch.py"
    spec = importlib.util.spec_from_file_location("policy_api_ros2_launch", launch_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    ld = mod.generate_launch_description()
    entities = ld.entities
    arg_names = {e.name for e in entities if hasattr(e, "name") and hasattr(e, "default_value")}
    assert {"params_file", "source", "duration", "backend", "service_ms", "vision", "log_dir"} <= arg_names

    procs = [e for e in entities if hasattr(e, "cmd")]
    assert len(procs) == 4
    def _cmd_text(cmd):
        parts = []
        for tok in cmd:
            if isinstance(tok, list):
                parts.append("".join(getattr(s, "text", str(s)) for s in tok))
            else:
                parts.append(getattr(tok, "text", str(tok)))
        return " ".join(parts)
    joined = [_cmd_text(p.cmd) for p in procs]
    for mod_name in ("camera_node", "perception_node", "geometry_node", "decision_node"):
        assert any(mod_name in s for s in joined), f"missing {mod_name} in {joined}"


def test_geometry_and_decision_node_callbacks_match_top_level(rclpy_session):
    geo = geometry_node.Geometry()
    dec = decision_node.Decision()
    received_ground: list[PointStamped] = []
    received_cmd: list[TwistStamped] = []

    geo.pub = type("P", (), {"publish": lambda self, m: received_ground.append(m)})()
    dec.pub = type("P", (), {"publish": lambda self, m: received_cmd.append(m)})()

    cam_ref = geometry.Camera.assumed(1280, 720, cam_height=2.0, pitch_deg=30.0)
    info = CameraInfo(
        width=1280, height=720,
        k=[cam_ref.f, 0.0, cam_ref.cx, 0.0, cam_ref.f, cam_ref.cy, 0.0, 0.0, 1.0],
    )
    geo.on_info(info)
    assert geo.cam == cam_ref

    # Valid pixel below horizon -> exact match with top-level geometry.pixel_to_ground
    now = time.time()
    px = PointStamped()
    px.header.stamp = common.to_stamp(now)
    px.point.x, px.point.y, px.point.z = 800.0, 560.0, 1.0
    geo.on_pixel(px)
    assert len(received_ground) == 1
    gmsg = received_ground[0]
    xr, yr = geometry.pixel_to_ground(cam_ref, 800.0, 560.0)
    assert gmsg.header.frame_id == "ground"
    assert common.stamp_key(gmsg.header.stamp) == common.stamp_key(px.header.stamp)
    assert gmsg.point.x == pytest.approx(float(xr), rel=1e-12)
    assert gmsg.point.y == pytest.approx(float(yr), rel=1e-12)

    # No-box message (z < 0) and above-horizon pixel must not publish.
    no_box = PointStamped()
    no_box.header.stamp = common.to_stamp(now + 0.1)
    no_box.point.z = -1.0
    geo.on_pixel(no_box)
    assert len(received_ground) == 1

    above = PointStamped()
    above.header.stamp = common.to_stamp(now + 0.2)
    above.point.x, above.point.y, above.point.z = 640.0, geometry.horizon_row(cam_ref) - 50.0, 1.0
    geo.on_pixel(above)
    assert len(received_ground) == 1
    assert geo.above_horizon == 1

    # Fresh ground target -> Decision publishes non-zero forward Twist with capture stamp.
    dec.on_ground(gmsg)
    dec.on_tick()
    assert len(received_cmd) == 1
    assert received_cmd[-1].twist.linear.x > 0.0
    assert received_cmd[-1].twist.angular.z < 0.0  # pixel u=800 > cx=640 -> target right -> wz < 0
    assert common.stamp_key(received_cmd[-1].header.stamp) == common.stamp_key(px.header.stamp)

    # Stale ground target (2 s old > max_age_s=0.5) -> safe stop matching freshness.admit == False.
    stale_t = time.time() - 2.0
    assert freshness.admit(stale_t, time.time(), 0.5) is False
    stale_msg = PointStamped()
    stale_msg.header.stamp = common.to_stamp(stale_t)
    stale_msg.point.x, stale_msg.point.y = float(xr), float(yr)
    dec.latest = None  # allow setting older stamp directly for staleness check
    dec.on_ground(stale_msg)
    dec.on_tick()
    assert received_cmd[-1].twist.linear.x == 0.0
    assert received_cmd[-1].twist.angular.z == 0.0
    assert dec.stale_stops == 1

    geo.destroy_node()
    dec.destroy_node()


def test_live_ros2_dds_round_trip_four_nodes(rclpy_session):
    """End-to-end live DDS message round-trip across real ROS 2 nodes in one executor."""
    perc = perception_node.Perception()
    geo = geometry_node.Geometry()
    dec = decision_node.Decision()

    # Create a lightweight publisher/subscriber test harness node on the same ROS graph.
    probe = rclpy.create_node("test_probe")
    q = common.qos("best_effort", 1)
    pub_img = probe.create_publisher(Image, common.TOPIC_IMAGE, q)
    pub_info = probe.create_publisher(CameraInfo, common.TOPIC_INFO, q)
    cmds: list[TwistStamped] = []
    probe.create_subscription(TwistStamped, common.TOPIC_CMD, cmds.append, q)

    ex = SingleThreadedExecutor()
    for n in (perc, geo, dec, probe):
        ex.add_node(n)

    w, h = 320, 180
    cam = geometry.Camera.assumed(w, h)
    info = CameraInfo(width=w, height=h, k=[cam.f, 0.0, cam.cx, 0.0, cam.f, cam.cy, 0.0, 0.0, 1.0])
    rgb = common.synthetic_frames(1, w, h)[0]

    # Set stub service_ms to 0 and stub_pixel below horizon for fast deterministic round-trip.
    perc.p["service_ms"] = 0.0
    perc.p["stub_pixel"] = [200.0, 140.0]

    deadline = time.monotonic() + 5.0
    published_keys = set()
    while time.monotonic() < deadline:
        st = common.to_stamp(time.time())
        published_keys.add(common.stamp_key(st))
        info.header.stamp = st
        pub_info.publish(info)
        img = Image(height=h, width=w, encoding="rgb8", is_bigendian=0, step=w * 3, data=rgb.tobytes())
        img.header.stamp = st
        pub_img.publish(img)
        for _ in range(5):
            ex.spin_once(timeout_sec=0.02)
        if any(c.twist.linear.x > 0.0 for c in cmds):
            break

    nonzero = [c for c in cmds if c.twist.linear.x > 0.0]
    assert len(nonzero) >= 1, "expected live TwistStamped command from 4-node DDS chain"
    assert common.stamp_key(nonzero[-1].header.stamp) in published_keys
    assert nonzero[-1].twist.angular.z < 0.0  # stub u=200 > cx=160 -> right of center -> wz < 0

    for n in (perc, geo, dec, probe):
        ex.remove_node(n)
        n.destroy_node()


def test_summarize_logs_matches_freshness_decision_age(tmp_path: pathlib.Path):
    # Synthetic deterministic logs verifying experiments.summarize_logs math.
    k0, k1 = 1_000_000_000, 1_100_000_000
    (tmp_path / "camera.jsonl").write_text(
        '{"key": 1000000000, "i": 0, "stamp": 1.0, "late": 0.001, "t_build": 0.001, "t_pub": 1.002, "publish_s": 0.001, "bytes": 1000}\n'
        '{"key": 1700000000, "i": 1, "stamp": 1.7, "late": 0.002, "t_build": 0.001, "t_pub": 1.703, "publish_s": 0.001, "bytes": 1000}\n'
    )
    (tmp_path / "perception.jsonl").write_text(
        '{"key": 1000000000, "t_recv": 1.005, "convert_s": 0.0001, "detect_s": 0.02, "t_pub": 1.026, "found": true}\n'
    )
    (tmp_path / "geometry.jsonl").write_text(
        '{"key": 1000000000, "t_recv": 1.027, "t_pub": 1.028, "X": 0.5, "Y": 4.0}\n'
    )
    (tmp_path / "decision.jsonl").write_text(
        '{"tick": 1, "tick_t": 1.050, "key": 1000000000, "capture_t": 1.0, "recv_t": 1.029, "age_s": 0.050, "fresh": true, "vx": 1.0, "wz": -0.1, "X": 0.5, "Y": 4.0, "why": "ok"}\n'
        '{"tick": 2, "tick_t": 1.600, "key": 1000000000, "capture_t": 1.0, "recv_t": 1.029, "age_s": 0.600, "fresh": false, "vx": 0.0, "wz": 0.0, "X": 0.5, "Y": 4.0, "why": "stale"}\n'
    )
    s = experiments.summarize_logs(tmp_path, duration_s=1.0)
    assert s["counts"]["camera_published"] == 2
    assert s["counts"]["perception_processed"] == 1
    assert s["drop_rate"] == pytest.approx(0.5)
    assert s["stale_stop_rate"] == pytest.approx(0.5)
    assert s["e2e_capture_to_ground"]["p50_ms"] == pytest.approx(28.0)
    assert s["decision_age_live"]["min_ms"] == pytest.approx(50.0)
    assert s["decision_age_live"]["max_ms"] == pytest.approx(600.0)
    assert s["decision_age_freshness_fn"]["min_ms"] == pytest.approx(50.0)
    assert s["decision_age_freshness_fn"]["max_ms"] == pytest.approx(600.0)
