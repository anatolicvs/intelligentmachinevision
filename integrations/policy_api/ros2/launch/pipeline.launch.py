# SPDX-License-Identifier: Apache-2.0
"""Launch all four processes of the policy API ROS 2 pipeline.

Run from the repository root with the pixi `ros` environment:

    bash integrations/policy_api/ros2/run.sh launch
    pixi run --frozen -e ros ros2 launch integrations/policy_api/ros2/launch/pipeline.launch.py \
        source:=synthetic duration:=5.0 backend:=stub service_ms:=50.0
"""

from __future__ import annotations

import pathlib
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration

HERE = pathlib.Path(__file__).resolve().parent
DEFAULT_PARAMS = str(HERE.parent / "config" / "pipeline.yaml")


def _node_proc(module: str, params_file: LaunchConfiguration, extra_params: list[tuple[str, LaunchConfiguration]]):
    cmd = [sys.executable, "-m", f"integrations.policy_api.ros2.{module}", "--ros-args",
           "--params-file", params_file]
    for k, v in extra_params:
        cmd.extend(["-p", [f"{k}:=", v]])
    return ExecuteProcess(cmd=cmd, output="screen")


def generate_launch_description() -> LaunchDescription:
    params_file = LaunchConfiguration("params_file")
    source = LaunchConfiguration("source")
    duration = LaunchConfiguration("duration")
    backend = LaunchConfiguration("backend")
    service_ms = LaunchConfiguration("service_ms")
    vision = LaunchConfiguration("vision")
    log_dir = LaunchConfiguration("log_dir")

    return LaunchDescription([
        DeclareLaunchArgument("params_file", default_value=DEFAULT_PARAMS,
                              description="YAML parameter file for all four nodes"),
        DeclareLaunchArgument("source", default_value="video",
                              description="Camera frame source: video or synthetic"),
        DeclareLaunchArgument("duration", default_value="0.0",
                              description="Camera replay duration in seconds (0.0 runs until stopped)"),
        DeclareLaunchArgument("backend", default_value="stub",
                              description="Perception backend: stub or florence"),
        DeclareLaunchArgument("service_ms", default_value="50.0",
                              description="Stub perception service time in milliseconds"),
        DeclareLaunchArgument("vision", default_value="trt_fp16",
                              description="Florence vision encoder: torch_fp16 or trt_<precision>"),
        DeclareLaunchArgument("log_dir", default_value="",
                              description="Optional directory for per-node JSONL timing logs"),
        SetEnvironmentVariable(name="ROS2_PIPE_LOG_DIR", value=log_dir),
        _node_proc("decision_node", params_file, []),
        _node_proc("geometry_node", params_file, []),
        _node_proc("perception_node", params_file, [
            ("backend", backend),
            ("service_ms", service_ms),
            ("vision", vision),
        ]),
        _node_proc("camera_node", params_file, [
            ("source", source),
            ("duration", duration),
        ]),
    ])
