"""Lesson 12: run all tasks and write the figures and figures/results.json (ours).

Usage (from the repository root; the lesson runs in the pixi environment "ros"):
  pixi run --frozen -e ros python physical_ai/lesson12_sim_time_ros2/run.py                     # our solution
  pixi run --frozen -e ros python physical_ai/lesson12_sim_time_ros2/run.py --target exercise   # your exercise.py
  pixi run --frozen -e ros python physical_ai/lesson12_sim_time_ros2/run.py --quick             # shorter runs

Parts:
  1. Ex 1: /clock with two QoS profiles under a busy simulator; a lockstep run with a keep-all clock subscriber.
  2. Ex 2: lockstep with the controller first and 0.5 s late; free runs (wall clock) with the controller first
     and late. The spread of the free runs against the lockstep path.
  3. Ex 3: record a free run to an MCAP bag, replay it from the applied commands and from the sent stamps.
  4. The source pitfall of the RViz fixed frame; Extension A (two robots); Extension B (named poses); the
     transport facts (domain ids, ports, image stream rate).
"""

from __future__ import annotations

import math
import pathlib
import random
import sys
import tempfile
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from physical_ai import course  # noqa: E402


def deviation(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    n = min(len(a), len(b))
    return np.hypot(a[:n, 1] - b[:n, 1], a[:n, 2] - b[:n, 2])


def bag_records(r: dict, use_sent: bool = False):
    from geometry_msgs.msg import TwistStamped
    from nav_msgs.msg import Odometry
    out = []
    for t, v, w in (r["sent_cmds"] if use_sent else r["applied"]):
        m = TwistStamped()
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(int(t), 10**9)
        m.twist.linear.x, m.twist.angular.z = float(v), float(w)
        out.append(("/cmd_vel_applied", m, int(t)))
    for t, x, y, th in r["odom"]:
        m = Odometry()
        m.header.stamp.sec, m.header.stamp.nanosec = divmod(int(t), 10**9)
        m.pose.pose.position.x, m.pose.pose.position.y = float(x), float(y)
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        out.append(("/odom", m, int(t)))
    return out


def main() -> int:
    args = course.run_parser(__doc__).parse_args()
    target = course.target_name(args.target)
    mod = course.load(HERE, target)
    h = course.sibling(HERE, "helpers")
    out = course.figures_dir(HERE, quick=args.quick, target=target)
    steps = 800 if args.quick else 2000                # 4 s or 10 s of simulation time
    free_steps = 400 if args.quick else 1000           # free runs pace to the wall clock: 2 s or 5 s
    n_free = 3 if args.quick else 8
    res: dict = {}
    t_start = time.time()

    # ---------------------------------------------------------------- Ex 1: the clock
    qos = h.qos_loss(200)
    lock_first = h.run(mod, steps=steps, lockstep=True, count_clock=True)
    res["clock"] = {
        "qos_busy_simulator": qos,
        "steps": steps, "dt_ns": h.DT_NS,
        "received_keep_all": len(lock_first["clock"]),
        "stamps_equal_k_dt": lock_first["clock"] == [k * h.DT_NS for k in range(steps + 1)],
        "controller_clock_ns": lock_first["controller_clock_ns"],
        "sim_seconds": steps * h.DT_NS * 1e-9, "wall_seconds": round(lock_first["wall_s"], 3),
    }
    from physical_ai.common import plots
    fig, ax = plots.figure(6.0, 3.2)
    names = ["published", "default QoS\n(keep last 10)", "reliable,\nkeep all"]
    vals = [qos["published"], qos["default_depth_10"], qos["reliable_keep_all"]]
    ax.bar(names, vals, color=[plots.COLORS["model"], plots.COLORS["uncertainty"], plots.COLORS["state"]])
    for i, v in enumerate(vals):
        ax.text(i, v + 3, str(v), ha="center", fontsize=9)
    ax.set_ylabel("/clock messages")
    ax.set_ylim(0, max(vals) * 1.18)
    ax.set_title("One executor pass per simulator step: received /clock messages", fontsize=10)
    plots.save(fig, out / "lesson12_clock.png")

    # ---------------------------------------------------------------- Ex 2: lockstep against free run
    lock_late = h.run(mod, steps=steps, lockstep=True, controller_delay_s=0.5)
    lock_ref = h.run(mod, steps=free_steps, lockstep=True)
    free = [h.run(mod, steps=free_steps, lockstep=False) for _ in range(n_free)]
    free_late = h.run(mod, steps=free_steps, lockstep=False, controller_delay_s=0.5)
    finals = np.array([r["odom"][-1, 1:3] for r in free])
    pair = max(float(np.hypot(*(finals[i] - finals[j]))) for i in range(n_free) for j in range(i + 1, n_free))
    dev = [deviation(r["odom"], lock_ref["odom"]) for r in free]
    res["lockstep"] = {
        "steps": steps, "commands_used": len(lock_first["used"]), "commands_expected": steps // h.CONTROL_EVERY,
        "same_path_both_start_orders": bool(np.array_equal(lock_first["odom"], lock_late["odom"])),
        "final_xy_m": [round(float(v), 6) for v in lock_first["odom"][-1, 1:3]],
        "wall_seconds_controller_late": round(lock_late["wall_s"], 3),
    }
    res["free_run"] = {
        "runs": n_free, "steps": free_steps, "sim_seconds": free_steps * h.DT_NS * 1e-9,
        "commands_sent": [len(r["sent"]) for r in free],
        "final_spread_m": round(pair, 6),
        "max_deviation_from_lockstep_m": [round(float(d.max()), 6) for d in dev],
        "controller_late_max_deviation_m": round(float(deviation(free_late["odom"], lock_ref["odom"]).max()), 4),
        "first_command_step_controller_late": int(next((t for t, v, w in free_late["applied"] if (v, w) != (0, 0)),
                                                       0) // h.DT_NS),
    }
    t_s = np.arange(free_steps + 1) * h.DT_NS * 1e-9
    first_free = [int(next((t for t, v, w in r["applied"] if (v, w) != (0, 0)), 0) // h.DT_NS) for r in free]
    res["free_run"]["first_command_step"] = first_free
    res["free_run"]["max_distance_to_free_run_1_m"] = [round(float(deviation(r["odom"], free[0]["odom"]).max()), 6)
                                                       for r in free[1:]]
    from physical_ai.common import plots as pl
    fig, ax = pl.figure(6.4, 3.6)
    cases = [("lockstep, controller first", lock_ref["odom"], "-", 3.0),
             ("lockstep, controller 0.5 s late", h.run(mod, steps=free_steps, lockstep=True,
                                                       controller_delay_s=0.5)["odom"], "--", 1.6),
             ("free run, controller first", free[0]["odom"], ":", 1.6),
             ("free run, controller 0.5 s late", free_late["odom"], "-.", 1.6)]
    for label, odom, style, lw in cases:
        ax.plot(odom[:, 0] * 1e-9, odom[:, 1], style, lw=lw, label=label)
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("x (m)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title(f"Start order: x over {free_steps * h.DT_NS * 1e-9:g} s of simulation time", fontsize=10)
    pl.save(fig, out / "lesson12_start_order.png")
    fig, axes = pl.figure(9.6, 3.6, ncols=2)
    for i, d in enumerate(dev):
        axes[0].plot(t_s[:len(d)], d * 1000.0, lw=1.2, color=f"C{i}", label=f"free run {i + 1}")
    for i, r in enumerate(free[1:], start=2):
        d = deviation(r["odom"], free[0]["odom"])
        axes[1].plot(t_s[:len(d)], d * 1000.0, lw=1.2, color=f"C{i - 1}", label=f"free run {i}")
    axes[0].set_title("distance to the lockstep path", fontsize=10)
    axes[1].set_title("distance to free run 1", fontsize=10)
    for ax in axes:
        ax.set_xlabel("simulation time (s)")
        ax.set_ylabel("mm")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    pl.save(fig, out / "lesson12_spread.png")

    # ---------------------------------------------------------------- Ex 3: record and replay
    step = h.make_step(mod)
    with tempfile.TemporaryDirectory() as tmp:
        rec = free[0]
        count = mod.write_bag(pathlib.Path(tmp) / "applied", bag_records(rec))
        back = mod.read_bag(pathlib.Path(tmp) / "applied")
        applied = [(t, m.twist.linear.x, m.twist.angular.z) for topic, m, t in back if topic == "/cmd_vel_applied"]
        replayed = mod.replay(applied, free_steps, h.DT_NS, (0.0, 0.0, 0.0), step)
        replayed2 = mod.replay(applied, free_steps, h.DT_NS, (0.0, 0.0, 0.0), step)
        sent = sorted(rec["sent_cmds"])
        by_sent = mod.replay(sent, free_steps, h.DT_NS, (0.0, 0.0, 0.0), step)
        size = sum(f.stat().st_size for f in (pathlib.Path(tmp) / "applied").glob("*.mcap"))
        lock_count = mod.write_bag(pathlib.Path(tmp) / "lockstep", bag_records(lock_first))
        lock_back = mod.read_bag(pathlib.Path(tmp) / "lockstep")
        lock_applied = [(t, m.twist.linear.x, m.twist.angular.z) for topic, m, t in lock_back
                        if topic == "/cmd_vel_applied"]
        lock_replay = mod.replay(lock_applied, steps, h.DT_NS, (0.0, 0.0, 0.0), step)
    err_sent = deviation(by_sent, rec["odom"])
    res["replay"] = {
        "free_run_messages": count, "free_run_mcap_bytes": size,
        "free_run_replay_equal": bool(np.array_equal(replayed, rec["odom"])),
        "two_replays_equal": bool(np.array_equal(replayed, replayed2)),
        "lockstep_messages": lock_count, "lockstep_replay_equal": bool(np.array_equal(lock_replay,
                                                                                      lock_first["odom"])),
        "replay_by_sent_stamp_max_error_m": round(float(err_sent.max()), 6),
        "applied_changes": len(rec["applied"]), "commands_sent": len(sent),
    }
    fig, ax = plots.figure(6.4, 3.6)
    ax.plot(t_s, deviation(replayed, rec["odom"]) * 1000, lw=2.4, color=plots.COLORS["state"],
            label="replay from the applied commands (step times)")
    ax.plot(t_s, err_sent * 1000, lw=1.4, color=plots.COLORS["uncertainty"],
            label="replay from the sent commands (odom stamps)")
    ax.set_xlabel("simulation time (s)")
    ax.set_ylabel("distance to the recorded path (mm)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title("Replay of one free run from its MCAP bag", fontsize=10)
    plots.save(fig, out / "lesson12_replay.png")

    # ---------------------------------------------------------------- pitfall, extensions, facts
    res["tf_pitfall"] = h.tf_lookups(mod)
    two = h.two_robots(mod, steps=400 if args.quick else 800)
    res["two_robots"] = {
        "topics": [t.lstrip("/") for t in two["topics"]],     # without the leading slash (results hold no paths)
        "world_to_base": {k: [round(float(v), 9) for v in p] for k, p in two["world_to_base"].items()},
        "robot2_max_motion_m": float(np.abs(two["odom"]["carter2"][:, 1:3]).max()),
        "robot1_final_xy_m": [round(float(v), 6) for v in two["odom"]["carter1"][-1, 1:3]],
    }
    world = {}
    for ns, odom in two["odom"].items():
        sx, sy, sth = two["spawn"][ns]
        c, s = math.cos(sth), math.sin(sth)
        xy = np.c_[sx + c * odom[:, 1] - s * odom[:, 2], sy + s * odom[:, 1] + c * odom[:, 2]]
        world[f"/{ns} (spawn {sx:g}, {sy:g})"] = np.c_[odom[:, 0], xy]
    h.plot_paths(world, out / "lesson12_two_robots.png", "Two robots, one commanded: paths in the world frame",
                 goal=None)
    offsets = {"LEFT": -15.0, "HOME": 0.0, "RIGHT": 15.0}
    py = random.Random(course.seed("lesson12 named poses"))
    drift, wrong_named = 0, 0
    trials = 1000
    for _ in range(trials):
        intended = [(i, py.choice(list(offsets))) for i in range(py.randint(1, 8))]
        stream = [req for req in intended for _ in range(py.choice([1, 1, 2, 3]))]
        wrong_named += mod.apply_named(stream, 0.0, offsets) != offsets[intended[-1][1]]
        drift += mod.apply_jogs(stream, 0.0, offsets) != mod.apply_jogs(intended, 0.0, offsets)
    res["named_poses"] = {"trials": trials, "named_wrong": wrong_named, "jogs_drifted": drift}
    res["facts"] = {
        "safe_domains": h.safe_domains(), "max_participants_domain_101": h.max_participants(101),
        "max_participants_domain_232": h.max_participants(232), "ports_domain_0": h.rtps_ports(0, 0),
        "image_640x480x3_30fps_bytes_per_s": h.link_rate(640, 480, 3, 30),
        "gigabit_ethernet_bytes_per_s": 125_000_000.0,
        "image_share_of_gigabit": round(h.link_rate(640, 480, 3, 30) / 125_000_000.0, 3),
        "limits": {"v_max": h.V_MAX, "w_max": h.W_MAX, "track_m": h.TRACK, "radius_m": h.RADIUS},
    }
    res["run_seconds"] = round(time.time() - t_start, 1)

    sources = {
        "clock.qos_busy_simulator": "helpers.qos_loss: 200 /clock messages, one executor pass per step, two subscribers",
        "clock.received_keep_all": "helpers.run(lockstep, count_clock=True); test test_ex1_the_simulator_owns_the_clock",
        "lockstep.same_path_both_start_orders": "helpers.run twice; test test_ex2_lockstep_does_not_depend_on_the_start_order",
        "lockstep.commands_used": "SimNode.used; test test_ex2_lockstep_does_not_depend_on_the_start_order",
        "free_run.final_spread_m": "largest distance between the final positions of the free runs (wall-clock controller)",
        "free_run.max_deviation_from_lockstep_m": "largest distance of each free run to the lockstep path of the same length",
        "replay.free_run_replay_equal": "write_bag, read_bag, replay; test test_ex3_replay_simulates_the_same_path_again",
        "replay.replay_by_sent_stamp_max_error_m": "replay() fed with the controller stamps instead of the applied step times",
        "tf_pitfall": "helpers.tf_lookups; test test_pitfall_a_fixed_frame_is_a_frame_id_not_a_topic; SIM building 04",
        "two_robots.world_to_base": "helpers.two_robots: tf2 lookups world -> PREFIX/base_link; test test_extA_two_robots_keep_their_topics_and_frames_apart",
        "named_poses": "apply_named and apply_jogs on random repeated streams; test test_extB_named_poses_survive_repeats_jogs_drift",
        "facts.safe_domains": "helpers.safe_domains (RTPS port rule, Linux ephemeral range); ROS lab 03; test test_facts_safe_domain_ids_match_the_page",
        "facts.image_640x480x3_30fps_bytes_per_s": "closed form width x height x channels x fps",
    }
    versions = course.versions("rclpy", "numpy", "matplotlib")
    path = course.write_results(HERE, res, sources, target=target, quick=args.quick, versions=versions)
    print(f"wrote {path.relative_to(course.REPO)} and the figures in {out.relative_to(course.REPO)} "
          f"({res['run_seconds']} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
