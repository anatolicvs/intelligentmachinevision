#!/usr/bin/env python3
"""Send motions through the ros2srrc interface and measure the result (ours).

    python integrations/ros2srrc/check_motion.py --label mock
    python integrations/ros2srrc/check_motion.py --label gz --sim-time --report /path/report.json

The script is a client only. Start the robot first: launch/headless.launch.py (run_check.sh does both).
It uses the two ros2srrc actions and one ros2srrc topic:
    /Move      ros2srrc_data/action/Move      (S:ros2srrc_execution/src/move.cpp:176-181)
    /Robmove   ros2srrc_data/action/Robmove   (S:ros2srrc_execution/src/robmove.cpp:121-127)
    /Robpose   ros2srrc_data/msg/Robpose      (S:ros2srrc_execution/src/robpose.cpp:96-97), 20 Hz
It measures against /joint_states, the output of the ros2_control joint_state_broadcaster.
S = third_party/ros2srrc.

Steps. HOME, WORK and LINE come from the upstream demo program of the robot (srrc_lib.demo_reference):
HOME = its first MoveJ, WORK = its last MoveJ before the first MoveL, LINE = its first MoveL.
    1 MoveJ     joint goal WORK + offsets       joint error at the goal
    2 MoveR     joint1 by +25 degrees           joint error at the goal
    3 MoveL     half of LINE, LIN planner       error of the Cartesian displacement (from /Robpose)
    4 MoveJ     joint1 outside its limit        must fail, the robot must not move
    5 Robmove   PTP to the pose after step 2    position error (from /Robpose)
    6 MoveJ     back to HOME                    joint error at the goal
The speed of step 3 is the speed of LINE. `/Move` scales the velocity only and keeps the acceleration
scaling at 1.0 (S:ros2srrc_execution/src/move.cpp:557-558): a fast LIN move near a singular pose stops
in the planner with "Joint acceleration limit ... violated".
Each step reports: the result string, the stage where it stopped (done, limits, planning, execution),
wall time, ROS time (simulation time with --sim-time) and the errors.
The last line is `[srrc_check] PASS` or `[srrc_check] FAIL`. Exit status: 0 = PASS, 1 = FAIL, 2 = setup error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import socket
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srrc_lib  # noqa: E402

TAG = "[srrc_check]"
JOINT_OFFSETS_DEG = [20.0, -10.0, 10.0, 10.0, -15.0, 20.0, 10.0]   # added to WORK for step 1
MOVER_DEG = 25.0
MOVEL_FRACTION = 0.5                                                # part of LINE that step 3 moves


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Motion check of the ros2srrc interface. Prints PASS or FAIL.")
    parser.add_argument("--package", default="ros2srrc_irb120", help="robot package (default: %(default)s)")
    parser.add_argument("--config", default="irb120_1", help="configuration ID (default: %(default)s)")
    parser.add_argument("--label", default="mock", help="name of the run in the report, for example mock or gz")
    parser.add_argument("--sim-time", action="store_true", help="read the ROS clock from /clock (Gz)")
    parser.add_argument("--speed", type=float, default=0.5,
                        help="speed field of the joint and PTP goals, (0, 1] (default: %(default)s)")
    parser.add_argument("--joint-tolerance", type=float, default=0.01,
                        help="largest allowed joint error in rad (default: %(default)s)")
    parser.add_argument("--position-tolerance", type=float, default=0.005,
                        help="largest allowed Cartesian error in m (default: %(default)s)")
    parser.add_argument("--settle", type=float, default=1.0, help="seconds to wait after a result (default: %(default)s)")
    parser.add_argument("--server-timeout", type=float, default=120.0,
                        help="seconds to wait for the action servers and topics (default: %(default)s)")
    parser.add_argument("--step-timeout", type=float, default=120.0, help="seconds for one step (default: %(default)s)")
    parser.add_argument("--report", type=Path, default=None, help="write the JSON report to this file")
    return parser.parse_args(argv)


def demo_reference(execution_share: Path, robot: str, joints: int) -> dict:
    """HOME, WORK and LINE of a robot from programs/ROBOT_demo.yaml (S:ros2srrc_execution/programs/)."""
    import yaml
    program = yaml.safe_load((execution_share / "programs" / f"{robot}_demo.yaml").read_text())
    return srrc_lib.demo_reference(program, joints)


class Client:
    """ROS 2 client of the check. All waits run in the main thread; one executor thread spins the node."""

    def __init__(self, args, joint_names):
        import rclpy
        from rclpy.action import ActionClient
        from rclpy.executors import MultiThreadedExecutor
        from rclpy.node import Node
        from rclpy.parameter import Parameter
        from ros2srrc_data.action import Move, Robmove
        from ros2srrc_data.msg import Robpose
        from sensor_msgs.msg import JointState

        self.args = args
        self.joint_names = joint_names
        self.Move, self.Robmove = Move, Robmove
        self.node = Node("srrc_motion_check", parameter_overrides=[
            Parameter("use_sim_time", Parameter.Type.BOOL, bool(args.sim_time))])
        self.lock = threading.Lock()
        self.joint_state = None
        self.pose = None
        self.node.create_subscription(JointState, "/joint_states", self._on_joint_state, 10)
        self.node.create_subscription(Robpose, "/Robpose", self._on_pose, 10)
        self.move_client = ActionClient(self.node, Move, "/Move")
        self.robmove_client = ActionClient(self.node, Robmove, "/Robmove")
        self.executor = MultiThreadedExecutor(num_threads=2)
        self.executor.add_node(self.node)
        self.thread = threading.Thread(target=self.executor.spin, daemon=True)
        self.thread.start()

    def _on_joint_state(self, msg):
        if all(name in msg.name for name in self.joint_names):
            with self.lock:
                self.joint_state = (list(msg.name), list(msg.position), list(msg.velocity))

    def _on_pose(self, msg):
        with self.lock:
            self.pose = (msg.x, msg.y, msg.z, msg.qx, msg.qy, msg.qz, msg.qw)

    def ros_now(self) -> float:
        return self.node.get_clock().now().nanoseconds * 1e-9

    def wait_ready(self) -> None:
        deadline = time.monotonic() + self.args.server_timeout
        for name, client in (("/Move", self.move_client), ("/Robmove", self.robmove_client)):
            if not client.wait_for_server(timeout_sec=max(0.1, deadline - time.monotonic())):
                raise TimeoutError(f"no action server {name} after {self.args.server_timeout:.0f} s")
        while time.monotonic() < deadline:
            with self.lock:
                ready = self.joint_state is not None and self.pose is not None
            if ready and (not self.args.sim_time or self.ros_now() > 0.0):
                return
            time.sleep(0.1)
        raise TimeoutError("no /joint_states, /Robpose or /clock message")

    def joints(self):
        with self.lock:
            return self.joint_state

    def settled_state(self):
        """Wait for the settle time, then for a fresh /Robpose and /joint_states pair."""
        time.sleep(self.args.settle)
        with self.lock:
            self.pose = None
            self.joint_state = None
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self.lock:
                if self.pose is not None and self.joint_state is not None:
                    return self.joint_state, self.pose
            time.sleep(0.02)
        raise TimeoutError("no fresh /joint_states and /Robpose after the step")

    def _send(self, client, goal):
        """Send one goal and wait for the result. Returns (result message, wall seconds, ROS seconds)."""
        wall_start, ros_start = time.monotonic(), self.ros_now()
        send_future = client.send_goal_async(goal)
        self._wait(send_future)
        handle = send_future.result()
        if not handle.accepted:
            raise RuntimeError("the action server rejected the goal")
        result_future = handle.get_result_async()
        self._wait(result_future)
        return result_future.result().result, time.monotonic() - wall_start, self.ros_now() - ros_start

    def _wait(self, future) -> None:
        deadline = time.monotonic() + self.args.step_timeout
        while not future.done():
            if time.monotonic() > deadline:
                raise TimeoutError(f"no answer after {self.args.step_timeout:.0f} s")
            time.sleep(0.005)

    def move(self, action: str, speed=None, **fields):
        goal = self.Move.Goal()
        goal.action = action
        goal.speed = float(self.args.speed if speed is None else speed)
        for key, value in fields.items():
            target = getattr(goal, key)
            for name, number in value.items():
                setattr(target, name, number)
        result, wall, ros = self._send(self.move_client, goal)
        return result.result, wall, ros

    def robmove(self, kind: str, pose):
        goal = self.Robmove.Goal()
        goal.type, goal.speed = kind, float(self.args.speed)
        goal.x, goal.y, goal.z, goal.qx, goal.qy, goal.qz, goal.qw = (float(v) for v in pose)
        result, wall, ros = self._send(self.robmove_client, goal)
        return result.success, result.message, wall, ros

    def close(self) -> None:
        self.executor.shutdown(timeout_sec=2.0)
        self.node.destroy_node()


def movej_fields(goal_deg: list[float]) -> dict:
    return {"movej": {f"joint{i + 1}": float(v) for i, v in enumerate(goal_deg)}}


def run_steps(client: Client, args, joint_names, reference, min_deg, max_deg) -> list[srrc_lib.StepReport]:
    steps: list[srrc_lib.StepReport] = []
    n = len(joint_names)
    home_deg, work_deg = reference["home_deg"], reference["work_deg"]
    line = [MOVEL_FRACTION * value for value in reference["movel_xyz"]]

    def positions():
        names, pos, _vel = client.joints()
        return srrc_lib.positions_deg(joint_names, names, pos)

    def finish(step, before_deg, goal_deg=None):
        (names, pos, _vel), pose = client.settled_state()
        after_deg = srrc_lib.positions_deg(joint_names, names, pos)
        step.moved_rad = max(abs(a - b) for a, b in zip(after_deg, before_deg)) * srrc_lib.DEG
        if goal_deg is not None and step.success:
            step.joint_error_rad = srrc_lib.joint_errors_rad(goal_deg, joint_names, names, pos)
            step.max_abs_joint_error_rad = max(abs(e) for e in step.joint_error_rad)
        return after_deg, pose

    def close_step(step):
        step.passed = srrc_lib.judge_step(step, args.joint_tolerance, args.position_tolerance)
        steps.append(step)
        print(f"{TAG} step {len(steps)} {step.name}: {'ok' if step.passed else 'NOT OK'} | result '{step.result}' "
              f"| stage {step.stage} | wall {step.wall_time_s:.3f} s, ROS {step.ros_time_s:.3f} s "
              f"| max joint error {step.max_abs_joint_error_rad:.3e} rad "
              f"| position error {step.position_error_m:.3e} m | moved {step.moved_rad:.4f} rad", flush=True)

    def move_step(name, request, action, fields, expect_success=True, speed=None):
        step = srrc_lib.StepReport(name=name, request=request, expect_success=expect_success)
        step.result, step.wall_time_s, step.ros_time_s = client.move(action, speed=speed, **fields)
        outcome = srrc_lib.parse_move_result(step.result)
        step.success, step.stage = outcome.success, outcome.stage
        return step

    # Step 1: MoveJ to WORK + offsets, each value kept inside the limits of joint_specifications.yaml.
    goal1 = [min(max(w + o, lo + 1.0), hi - 1.0)
             for w, o, lo, hi in zip(work_deg, JOINT_OFFSETS_DEG[:n], min_deg, max_deg)]
    before = positions()
    step = move_step("MoveJ", f"joints {goal1} deg", "MoveJ", movej_fields(goal1))
    after1, _ = finish(step, before, goal1)
    close_step(step)

    # Step 2: MoveR turns joint1 by a relative angle (S:ros2srrc_execution/src/mover.cpp:92-98).
    delta = MOVER_DEG if goal1[0] + MOVER_DEG <= max_deg[0] else -MOVER_DEG
    goal2 = [goal1[0] + delta, *goal1[1:]]
    before = positions()
    step = move_step("MoveR", f"joint1 {delta:+.1f} deg", "MoveR", {"mover": {"joint": "joint1", "value": delta}})
    _after2, pose2 = finish(step, before, goal2)
    close_step(step)

    # Step 3: MoveL is a relative, straight Cartesian move with the Pilz LIN planner (move.cpp:333-347).
    before = positions()
    step = move_step("MoveL", f"xyz {line} m (LIN), speed {reference['movel_speed']}", "MoveL",
                     {"movel": dict(zip("xyz", line))}, speed=reference["movel_speed"])
    _after3, pose3 = finish(step, before)
    if step.success:
        measured = [b - a for a, b in zip(pose2[:3], pose3[:3])]
        step.position_error_m = math.dist(measured, line)
        step.note = f"measured displacement {[round(v, 5) for v in measured]} m"
    close_step(step)

    # Step 4: a goal outside the limit must stop before planning (movej.cpp:81-90, move.cpp:327-331).
    bad = list(goal1)
    bad[0] = max_deg[0] + 30.0
    assert not srrc_lib.within_limits(bad, min_deg, max_deg)
    before = positions()
    step = move_step("MoveJ outside limit", f"joint1 {bad[0]} deg, limit {max_deg[0]} deg", "MoveJ",
                     movej_fields(bad), expect_success=False)
    finish(step, before)
    close_step(step)

    # Step 5: /Robmove PTP to an absolute pose that the robot reached before (robmove.cpp:181-195).
    before = positions()
    step = srrc_lib.StepReport(name="Robmove PTP", request=f"pose after step 2 {[round(v, 4) for v in pose2]}",
                               expect_success=True)
    step.success, step.result, step.wall_time_s, step.ros_time_s = client.robmove("PTP", pose2)
    step.stage = "done" if step.success else ("planning" if "PLANNING" in step.result else "execution")
    _after5, pose5 = finish(step, before)
    if step.success:
        step.position_error_m = math.dist(pose5[:3], pose2[:3])
    close_step(step)

    # Step 6: MoveJ back to HOME.
    before = positions()
    step = move_step("MoveJ home", f"joints {home_deg} deg", "MoveJ", movej_fields(home_deg))
    finish(step, before, home_deg)
    close_step(step)
    return steps


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        import rclpy
        from ament_index_python.packages import get_package_share_directory
    except ImportError as error:
        print(f"{TAG} no ROS 2 environment: {error}. Run: source integrations/ros2srrc/env.sh", file=sys.stderr)
        return 2

    config = srrc_lib.load_configuration(get_package_share_directory(args.package), args.config)
    robot = config["rob"]
    robots_share = Path(get_package_share_directory("ros2srrc_robots"))
    joint_names = srrc_lib.controller_joint_names(robots_share / robot / "config" / "controller.yaml")
    min_deg, max_deg = srrc_lib.joint_limits_deg(robots_share / robot / "config" / "joint_specifications.yaml")
    reference = demo_reference(Path(get_package_share_directory("ros2srrc_execution")), robot, len(joint_names))
    home_deg = reference["home_deg"]
    print(f"{TAG} run '{args.label}': {config['ID']} ({config['Name']}), joints {joint_names}, "
          f"RMW {os.environ.get('RMW_IMPLEMENTATION', 'default')}, speed {args.speed}, "
          f"tolerances {args.joint_tolerance} rad and {args.position_tolerance} m", flush=True)

    rclpy.init()
    client = Client(args, joint_names)
    steps: list[srrc_lib.StepReport] = []
    error = ""
    try:
        client.wait_ready()
        steps = run_steps(client, args, joint_names, reference, min_deg, max_deg)
    except Exception as exception:  # a timeout or a rejected goal is a FAIL with a reason, not a crash
        error = f"{type(exception).__name__}: {exception}"
        print(f"{TAG} stopped: {error}", flush=True)
    finally:
        client.close()
        rclpy.shutdown()

    result = srrc_lib.verdict(steps) if not error and len(steps) == 6 else "FAIL"
    report = {
        "label": args.label, "package": args.package, "config": args.config, "robot": robot,
        "joint_names": joint_names, "home_deg": home_deg, "work_deg": reference["work_deg"],
        "movel_xyz": reference["movel_xyz"], "movel_speed": reference["movel_speed"], "sim_time": args.sim_time,
        "rmw": os.environ.get("RMW_IMPLEMENTATION", "default"), "speed": args.speed,
        "joint_tolerance_rad": args.joint_tolerance, "position_tolerance_m": args.position_tolerance,
        "host": socket.gethostname(), "slurm_job": os.environ.get("SLURM_JOB_ID", ""),
        "date": time.strftime("%Y-%m-%d %H:%M:%S"), "error": error, "verdict": result,
        "steps": [dataclasses.asdict(step) for step in steps],
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(srrc_lib.json_safe(report), indent=2) + "\n")
        print(f"{TAG} report {args.report}")
    passed = sum(step.passed for step in steps)
    joint_errors = [s.max_abs_joint_error_rad for s in steps if not math.isnan(s.max_abs_joint_error_rad)]
    print(f"{TAG} SUMMARY {args.label}: {passed} of {len(steps)} steps ok, largest joint error "
          f"{max(joint_errors, default=float('nan')):.3e} rad, planner failures "
          f"{sum(s.stage == 'planning' for s in steps)}")
    print(f"{TAG} {result}")
    return 0 if result == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
