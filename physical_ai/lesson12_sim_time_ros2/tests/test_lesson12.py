"""Tests of lesson 12 (ours). They run against solution.py, or against exercise.py with PAI_TARGET=exercise.

Oracles: the closed-form arc about the centre of rotation, diffdrive() of mobile_robotics sheet 02 in the pixi
environment pora, rclpy itself (name resolution, sim time), tf2_ros (lookups), rosbag2 (the MCAP round trip), the UDP
ports that the DDS middleware binds, and the facts of the cited pages.
"""

import json
import math
import random

import numpy as np
import pytest

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
DT = helpers.DT_NS
EVERY = helpers.CONTROL_EVERY


def arc_closed_form(pose, v, w, dt):
    """The pose after a turn about the centre of rotation, at radius v / w (w != 0)."""
    x, y, th = pose
    r = v / w
    cx, cy = x - r * math.sin(th), y + r * math.cos(th)
    return cx + r * math.sin(th + w * dt), cy - r * math.cos(th + w * dt), th + w * dt


# ---------------------------------------------------------------- Ex 1: the simulator owns the clock
def test_ex1_sim_stamp_counts_in_integers(mod):
    for k in (0, 1, 199, 200, 201, 123_456_789, 10**12):
        assert mod.sim_stamp(k, DT) == divmod(k * DT, 10**9)
    sec, nanosec = mod.sim_stamp(201, DT)
    assert isinstance(sec, int) and isinstance(nanosec, int) and (sec, nanosec) == (1, 5_000_000)
    total = 0.0
    for _ in range(1_000_000):            # why integers: a float sum of 0.005 s drifts away from k * dt
        total += 0.005
    assert total != 5000.0 and mod.sim_stamp(1_000_000, DT) == (5000, 0)


def test_ex1_clamp_and_wheel_speeds(mod):
    assert mod.clamp_twist(5.0, -9.0, 2.0, 3.0) == (2.0, -3.0)
    assert mod.clamp_twist(-0.5, 0.25, 2.0, 3.0) == (-0.5, 0.25)
    for v, w in [(0.4, 0.0), (0.0, 1.2), (-0.3, 0.7), (1.1, -2.9)]:
        left, right = mod.wheel_speeds(v, w, helpers.TRACK, helpers.RADIUS)
        assert helpers.RADIUS * (left + right) / 2 == pytest.approx(v, abs=1e-12)
        assert helpers.RADIUS * (right - left) / helpers.TRACK == pytest.approx(w, abs=1e-12)
    left, right = mod.wheel_speeds(1.0, 0.0, helpers.TRACK, helpers.RADIUS)
    assert left == right == pytest.approx(1.0 / 0.14)


def test_ex1_step_pose_is_the_closed_form_arc(mod, rng):
    for _ in range(300):
        pose = tuple(rng.uniform(-3, 3, 2)) + (float(rng.uniform(-math.pi, math.pi)),)
        v, w, dt = float(rng.uniform(-2, 2)), float(rng.choice([-1, 1]) * rng.uniform(0.05, 3)), float(
            rng.uniform(0.001, 0.5))
        got, want = mod.step_pose(pose, v, w, dt), arc_closed_form(pose, v, w, dt)
        assert np.allclose(got, want, atol=1e-10, rtol=0)
    x, y, th = mod.step_pose((1.0, 2.0, 0.3), 0.5, 0.0, 0.2)           # w = 0: the straight line
    assert (x, y, th) == pytest.approx((1.0 + 0.1 * math.cos(0.3), 2.0 + 0.1 * math.sin(0.3), 0.3), abs=1e-15)
    assert mod.step_pose((0.0, 0.0, 0.0), 0.0, 2.0, 0.5) == pytest.approx((0.0, 0.0, 1.0), abs=1e-15)


@pytest.mark.oracle("pixi:pora")
def test_ex1_step_pose_equals_diffdrive_of_sheet_02(mod, rng):
    """diffdrive(x, y, theta, v_l, v_r, t, l) of mobile_robotics/sheet02_locomotion runs in the environment pora."""
    cases = []
    for _ in range(50):
        pose = [float(a) for a in rng.uniform(-2, 2, 3)]
        v, w, dt = float(rng.uniform(-1.5, 1.5)), float(rng.uniform(-3, 3)), float(rng.uniform(0.001, 1.0))
        cases.append((pose, v, w, dt))
    ours = [mod.step_pose(tuple(pose), v, w, dt) for pose, v, w, dt in cases]
    code = ("import json, sys; sys.path.insert(0, '.'); from mobile_robotics import course; "
            "m = course.load('mobile_robotics/sheet02_locomotion', 'solution'); "
            f"cases = json.loads({json.dumps(json.dumps(cases))}); L = {helpers.TRACK}; "
            "print(json.dumps([m.diffdrive(*p, v - w * L / 2, v + w * L / 2, dt, L) for p, v, w, dt in cases]))")
    # The ROS activation sets PYTHONPATH to its own site-packages; the Python 3.11 of pora must not see them.
    want = course.run_json("pixi:pora", code, timeout=600, unset=("PYTHONPATH",))
    for got, ref in zip(ours, want):
        assert np.allclose(got, ref, atol=1e-6, rtol=0)


def test_ex1_the_simulator_owns_the_clock(mod):
    """A reliable keep-all subscriber gets one /clock message for each step; the controller clock follows it."""
    steps = 400
    r = helpers.run(mod, steps=steps, lockstep=True, count_clock=True)
    assert r["clock"] == [k * DT for k in range(steps + 1)]            # exactly T / dt + 1, strictly increasing
    assert [int(t) for t in r["odom"][:, 0]] == [k * DT for k in range(steps + 1)]
    assert r["controller_clock_ns"] == steps * DT                       # use_sim_time: the node clock is sim time


# ---------------------------------------------------------------- Ex 2: lockstep
def test_ex2_due_and_may_step(mod):
    period = EVERY * DT
    assert mod.due(0, period) and mod.due(5 * period, period)
    assert not mod.due(period + DT, period) and not mod.due(3 * DT, period)
    assert mod.may_step(1, EVERY, None) and mod.may_step(7, EVERY, 4)  # between control steps: go on
    assert not mod.may_step(0, EVERY, None) and not mod.may_step(8, EVERY, 4)
    assert mod.may_step(8, EVERY, 8)


def test_ex2_lockstep_does_not_depend_on_the_start_order(mod):
    """The controller starts first, or 0.4 s after the simulator: the same path to the last bit."""
    steps = 800
    first = helpers.run(mod, steps=steps, lockstep=True)
    late = helpers.run(mod, steps=steps, lockstep=True, controller_delay_s=0.4)
    assert np.array_equal(first["odom"], late["odom"])
    for r in (first, late):
        assert r["used"] == [k * DT for k in range(0, steps, EVERY)]   # exactly T / (4 dt) commands
    assert np.hypot(*(first["odom"][-1, 1:3])) > 0.5                    # the robot moved


# ---------------------------------------------------------------- Ex 3: record and replay
def records_of(r):
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    out = []
    for t, v, w in r["applied"]:
        msg = TwistStamped()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(t), 10**9)
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        out.append(("/cmd_vel_applied", msg, int(t)))
    for t, x, y, th in r["odom"]:
        msg = Odometry()
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(t), 10**9)
        msg.pose.pose.position.x, msg.pose.pose.position.y = float(x), float(y)
        msg.pose.pose.orientation.z, msg.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        out.append(("/odom", msg, int(t)))
    return out


def applied_from(messages):
    return [(t, m.twist.linear.x, m.twist.angular.z) for topic, m, t in messages if topic == "/cmd_vel_applied"]


def test_ex3_bag_round_trip(mod, tmp_path):
    r = helpers.run(mod, steps=80, lockstep=True)
    records = records_of(r)
    assert mod.write_bag(tmp_path / "bag", records) == len(records)
    assert list((tmp_path / "bag").glob("*.mcap"))
    import yaml                                     # rosbag2 itself writes metadata.yaml: the second record
    info = yaml.safe_load((tmp_path / "bag" / "metadata.yaml").read_text())["rosbag2_bagfile_information"]
    assert info["storage_identifier"] == "mcap" and info["message_count"] == len(records)
    counts = {t["topic_metadata"]["name"]: t["message_count"] for t in info["topics_with_message_count"]}
    assert counts == {"/cmd_vel_applied": len(r["applied"]), "/odom": len(r["odom"])}
    back = mod.read_bag(tmp_path / "bag")
    assert [t for _, _, t in back] == sorted(t for _, _, t in records)
    assert sorted({topic for topic, _, _ in back}) == ["/cmd_vel_applied", "/odom"]
    assert applied_from(back) == [(int(t), v, w) for t, v, w in r["applied"]]


@pytest.mark.parametrize("lockstep", [True, False], ids=["lockstep", "free_run"])
def test_ex3_replay_simulates_the_same_path_again(mod, tmp_path, lockstep):
    """Replay from the commands that the simulator applied, with their step times: the same odometry, bit for bit.

    This holds in free run too: the bag records when the simulator applied each command, not when it was sent.
    """
    steps = 800 if lockstep else 300
    r = helpers.run(mod, steps=steps, lockstep=lockstep)
    mod.write_bag(tmp_path / "bag", records_of(r))
    applied = applied_from(mod.read_bag(tmp_path / "bag"))
    step = helpers.make_step(mod)
    first = mod.replay(applied, steps, DT, (0.0, 0.0, 0.0), step)
    second = mod.replay(applied, steps, DT, (0.0, 0.0, 0.0), step)
    assert np.array_equal(first, r["odom"]) and np.array_equal(first, second)


# ---------------------------------------------------------------- source pitfall: the RViz fixed frame
def test_pitfall_a_fixed_frame_is_a_frame_id_not_a_topic(mod):
    """SIM building 04 sets the RViz Fixed Frame to the topic name "scan_lidar". TF knows only frame ids."""
    found = helpers.tf_lookups(mod)
    assert found[helpers.FRAME_ID]["found"] and found[helpers.FRAME_ID]["xyz"] == pytest.approx(
        list(helpers.LIDAR_MOUNT), abs=1e-12)
    assert not found[helpers.TOPIC]["found"] and found[helpers.TOPIC]["error"] == "LookupException"


# ---------------------------------------------------------------- Extension A: namespaces
def test_extA_topic_name_resolves_like_rclpy(mod):
    from rclpy.node import Node
    from std_msgs.msg import Empty
    cases = [("carter1", "odom"), ("/carter1", "cmd_vel"), ("/carter1/", "/clock"), ("", "odom"),
             ("/fleet/carter2", "scan"), ("/", "tf")]
    with helpers.Session() as s:
        for i, (ns, name) in enumerate(cases):
            node = s.add(Node(f"probe{i}", namespace="/" + ns.strip("/") if ns.strip("/") else "/",
                              context=s.context))
            assert mod.topic_name(ns, name) == node.create_publisher(Empty, name, 1).topic_name
    assert mod.frame_name("carter1", "base_link") == "carter1/base_link"
    assert mod.frame_name("/carter2/", "/odom") == "carter2/odom" and mod.frame_name("", "odom") == "odom"


def test_extA_two_robots_keep_their_topics_and_frames_apart(mod):
    r = helpers.two_robots(mod, steps=400)
    want = {mod.topic_name(ns, t) for ns in ("carter1", "carter2") for t in ("odom", "cmd_vel")}
    assert want | {"/clock", "/tf", "/tf_static"} <= set(r["topics"])
    assert r["world_to_base"]["carter2"] == pytest.approx(list(r["spawn"]["carter2"]), abs=1e-9)
    still = r["odom"]["carter2"][:, 1:3]
    assert np.abs(still).max() < 1e-9                                  # robot 2 got no command
    assert np.hypot(*r["odom"]["carter1"][-1, 1:3]) > 0.1               # robot 1 drove


# ---------------------------------------------------------------- Extension B: named poses
def test_extB_named_poses_survive_repeats_jogs_drift(mod, rng):
    offsets = {"LEFT": -15.0, "HOME": 0.0, "RIGHT": 15.0}
    py = random.Random(int(rng.integers(1 << 30)))
    drifted = 0
    for _ in range(1000):
        intended = [(i, py.choice(list(offsets))) for i in range(py.randint(1, 8))]
        stream = []
        for req in intended:                                           # the network repeats some requests
            stream += [req] * py.choice([1, 1, 2, 3])
        assert mod.apply_named(stream, 100.0, offsets) == 100.0 + offsets[intended[-1][1]]
        assert mod.apply_named(stream + stream, 100.0, offsets) == mod.apply_named(stream, 100.0, offsets)
        drifted += mod.apply_jogs(stream, 100.0, offsets) != mod.apply_jogs(intended, 100.0, offsets)
        late = stream + [py.choice(intended)]          # a late copy of an older request: only its id stops it
        assert mod.apply_named(late, 100.0, offsets) == 100.0 + offsets[intended[-1][1]]
    assert drifted > 0


# ---------------------------------------------------------------- facts: domain ids and ports
def test_facts_safe_domain_ids_match_the_page():
    """ROS lab 03 names the domain ids 0-101 and 215-232. The RTPS port rule gives them for Linux."""
    assert helpers.safe_domains() == [(0, 101), (215, 232)]


def test_facts_a_participant_binds_the_unicast_ports_of_the_rule(rng):
    domain = int(rng.integers(1, 102))
    bound = set(helpers.participant_ports(domain))
    pairs = [helpers.rtps_ports(domain, p) for p in range(10)]
    assert any({p["discovery_unicast"], p["user_unicast"]} <= bound for p in pairs), (domain, sorted(bound))
