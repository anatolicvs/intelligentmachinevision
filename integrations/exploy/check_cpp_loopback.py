"""Compare the exploy C++ loopback run with ONNX Runtime in Python (ours).

The C++ example ``third_party/exploy/examples/controller/main.cpp`` prints the memory tensors
of each cycle (``examples/controller/memory_visualizer.hpp:49-64``). Its state interface returns the
commanded joint targets as the measured joint state of the next cycle
(``examples/controller/loopback_state_interface.hpp:8-11``).
This script repeats the same loop in Python and compares the printed numbers.
It needs numpy and onnxruntime only.

    python integrations/exploy/check_cpp_loopback.py --onnx FILE --log cpp_loopback.log
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from onnx_policy import ExployOnnxPolicy  # noqa: E402

LINE = re.compile(r"^\[viz\] (memory\.[\w.]+\.in) = \[(.*?)(?:, \.\.\. \((\d+) total\))?\]\s*$")
PRINT_TOLERANCE = 1.0e-4  # the C++ example prints 4 decimals


def parse_cpp_log(path: pathlib.Path) -> dict[str, list[np.ndarray]]:
    """Return the printed memory values of each cycle, keyed by tensor name."""
    values: dict[str, list[np.ndarray]] = {}
    for line in path.read_text().splitlines():
        match = LINE.match(line)
        if match:
            numbers = np.array([float(x) for x in match.group(2).split(",")], dtype=np.float64)
            values.setdefault(match.group(1), []).append(numbers)
    return values


def python_loopback(onnx_path: pathlib.Path, cycles: int, vx: float) -> dict[str, list[np.ndarray]]:
    """Run the loopback loop with ONNX Runtime. Return the memory inputs of each cycle."""
    policy = ExployOnnxPolicy(onnx_path)
    inputs = {
        name: np.zeros(policy.input_shape(name), dtype=policy.input_dtype(name))
        for name in policy.state_input_names
    }
    for name in inputs:
        if name.startswith("cmd.se2_velocity."):
            inputs[name][0, 0] = vx
        if name.endswith(".w_Q_b"):
            inputs[name][0, 0] = 1.0  # identity quaternion, order (w, x, y, z)
    pos_targets = [n for n in policy.output_names if n.endswith(".pos") and "joint_targets" in n]
    vel_targets = [n for n in policy.output_names if n.endswith(".vel") and "joint_targets" in n]
    seen: dict[str, list[np.ndarray]] = {name: [] for name, _ in policy.memory_pairs}
    for cycle in range(cycles):
        # The C++ controller adds 1 to the step count before each inference
        # (control/src/components.cpp:733-738). Thus the first cycle has the step count 1.
        out = policy.run(inputs, step_count=cycle + 1)
        # The C++ observers run after the memory copy (control/src/controller.cpp:104-106).
        for name, value in policy.memory.items():
            seen[name].append(value.reshape(-1).astype(np.float64).copy())
        for name in inputs:
            if name.endswith(".joints.pos") and pos_targets:
                inputs[name] = out[pos_targets[0]]
            if name.endswith(".joints.vel") and vel_targets:
                inputs[name] = out[vel_targets[0]]
    return seen


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--log", required=True)
    parser.add_argument("--vx", type=float, default=0.5)
    parser.add_argument("--report", default=None)
    args = parser.parse_args()

    cpp = parse_cpp_log(pathlib.Path(args.log))
    if not cpp:
        print(f"[exploy_cpp_check] no memory lines in {args.log}")
        return 2
    cycles = min(len(v) for v in cpp.values())
    python = python_loopback(pathlib.Path(args.onnx), cycles, args.vx)

    worst = 0.0
    compared = 0
    distinct = 0
    for name, cpp_values in cpp.items():
        if name not in python:
            print(f"[exploy_cpp_check] tensor {name} is not a memory input of the ONNX file")
            return 1
        distinct = max(distinct, len({tuple(v) for v in cpp_values}))
        for cycle in range(cycles):
            printed = cpp_values[cycle]
            reference = python[name][cycle][: printed.size]
            worst = max(worst, float(np.max(np.abs(printed - reference))))
            compared += printed.size
    report = {
        "onnx_file": str(args.onnx),
        "cpp_log": str(args.log),
        "cycles": cycles,
        "memory_tensors": sorted(cpp),
        "values_compared": compared,
        "distinct_memory_values_in_cpp_log": distinct,
        "max_abs_diff_cpp_vs_python": worst,
        "tolerance": PRINT_TOLERANCE,
        "passed": bool(worst <= PRINT_TOLERANCE and distinct > 1),
    }
    print(f"[exploy_cpp_check] {json.dumps(report)}")
    if args.report:
        pathlib.Path(args.report).write_text(json.dumps(report, indent=2) + "\n")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
