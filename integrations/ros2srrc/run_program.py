#!/usr/bin/env python3
"""Run one upstream ros2srrc sequence program and check the result (ours).

    python integrations/ros2srrc/run_program.py --program irb120_demo --label mock

The script starts the installed upstream tool without a change, with the Python of the environment:
    python INSTALL/lib/ros2srrc_execution/ExecuteProgram.py package:=PACKAGE program:=PROGRAM
Upstream documents `ros2 run ros2srrc_execution ExecuteProgram.py ...` (S:instructions/ProgramExecution.md:20,
S = third_party/ros2srrc). That command fails here: the file starts with `#!/usr/bin/python3`
(S:ros2srrc_execution/python/ExecuteProgram.py:1), which is Python 3.9 on our cluster. rclpy of the conda
environment needs its own Python 3.12. `--ros2-run` uses the upstream command to show the error.
Start the robot first.
ExecuteProgram.py ends with exit status 0 also after a failed step. Thus this script reads its text:
PASS needs "Execution SUCCESSFUL!" for each step of the YAML file and the final line of the tool.
If the last motion of the program is a MoveJ, the script also compares /joint_states with that goal.
The last line is `[srrc_program] PASS` or `[srrc_program] FAIL`. Exit status: 0 = PASS, 1 = FAIL, 2 = setup error.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import srrc_lib  # noqa: E402

TAG = "[srrc_program]"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Run an upstream ros2srrc program. Prints PASS or FAIL.")
    parser.add_argument("--program-package", default="ros2srrc_execution",
                        help="package with the programs/ directory (default: %(default)s)")
    parser.add_argument("--program", default="irb120_demo", help="program name without .yaml (default: %(default)s)")
    parser.add_argument("--robot", default="irb120", help="robot name in ros2srrc_robots (default: %(default)s)")
    parser.add_argument("--label", default="mock", help="name of the run in the report")
    parser.add_argument("--joint-tolerance", type=float, default=0.01, help="rad (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=600.0, help="seconds for the program (default: %(default)s)")
    parser.add_argument("--log", type=Path, default=None, help="write the console output of the tool to this file")
    parser.add_argument("--ros2-run", action="store_true",
                        help="start the tool with `ros2 run` (the upstream command) and not with this Python")
    parser.add_argument("--report", type=Path, default=None, help="write the JSON report to this file")
    return parser.parse_args(argv)


def read_joint_state(joint_names, timeout=10.0):
    """One /joint_states message that holds all controller joints: (names, positions)."""
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = Node("srrc_program_check")
    box = {}

    def on_state(msg):
        if all(name in msg.name for name in joint_names):
            box["state"] = (list(msg.name), list(msg.position))

    node.create_subscription(JointState, "/joint_states", on_state, 10)
    deadline = time.monotonic() + timeout
    while "state" not in box and time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.1)
    node.destroy_node()
    rclpy.shutdown()
    return box.get("state")


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        import yaml
        from ament_index_python.packages import get_package_prefix, get_package_share_directory
    except ImportError as error:
        print(f"{TAG} no ROS 2 environment: {error}. Run: source integrations/ros2srrc/env.sh", file=sys.stderr)
        return 2

    program_file = Path(get_package_share_directory(args.program_package)) / "programs" / f"{args.program}.yaml"
    program = yaml.safe_load(program_file.read_text())
    expected_steps = srrc_lib.program_step_count(program)
    robots_share = Path(get_package_share_directory("ros2srrc_robots"))
    joint_names = srrc_lib.controller_joint_names(robots_share / args.robot / "config" / "controller.yaml")
    tool = Path(get_package_prefix("ros2srrc_execution")) / "lib" / "ros2srrc_execution" / "ExecuteProgram.py"
    starter = ["ros2", "run", "ros2srrc_execution", "ExecuteProgram.py"] if args.ros2_run else [sys.executable, str(tool)]
    command = [*starter, f"package:={args.program_package}", f"program:={args.program}"]
    print(f"{TAG} run '{args.label}': {' '.join(command)} ({expected_steps} steps)", flush=True)

    start = time.monotonic()
    timed_out = False
    try:
        done = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              timeout=args.timeout)
        output, exit_status = done.stdout, done.returncode
    except subprocess.TimeoutExpired as expired:
        raw = expired.stdout or ""
        output, exit_status, timed_out = (raw.decode() if isinstance(raw, bytes) else raw), -1, True
    wall = time.monotonic() - start
    if args.log is not None:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        args.log.write_text(output)

    parsed = srrc_lib.parse_program_output(output)
    goal = srrc_lib.last_movej_goal_deg(program, len(joint_names))
    max_error = float("nan")
    time.sleep(1.0)
    state = read_joint_state(joint_names) if goal is not None else None
    if state is not None:
        max_error = max(abs(e) for e in srrc_lib.joint_errors_rad(goal, joint_names, state[0], state[1]))

    ok = (parsed["finished"] and not parsed["failed"] and parsed["steps_ok"] == expected_steps and not timed_out
          and (goal is None or max_error <= args.joint_tolerance))
    result = "PASS" if ok else "FAIL"
    not_success = [m for m in parsed["messages"] if "SUCCESS" not in m]
    print(f"{TAG} SUMMARY {args.label}: {parsed['steps_ok']} of {expected_steps} steps successful, "
          f"finished {parsed['finished']}, wall {wall:.1f} s, exit status of the tool {exit_status}, "
          f"joint error to the last MoveJ goal {max_error:.3e} rad")
    for message in not_success:
        print(f"{TAG} message without SUCCESS: {message}")
    if args.report is not None:
        report = {
            "label": args.label, "program": str(program_file), "expected_steps": expected_steps, **parsed,
            "wall_time_s": wall, "tool_exit_status": exit_status, "timed_out": timed_out,
            "last_movej_goal_deg": goal, "max_abs_joint_error_rad": max_error,
            "joint_tolerance_rad": args.joint_tolerance, "host": socket.gethostname(),
            "slurm_job": os.environ.get("SLURM_JOB_ID", ""), "date": time.strftime("%Y-%m-%d %H:%M:%S"),
            "verdict": result,
        }
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(srrc_lib.json_safe(report), indent=2) + "\n")
        print(f"{TAG} report {args.report}")
    print(f"{TAG} {result}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
