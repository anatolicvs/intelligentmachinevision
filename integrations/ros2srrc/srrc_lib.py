"""Pure-Python helpers of the ros2srrc integration (ours). No ROS import: the tests run in any Python.

Two users:
  launch/headless.launch.py   builds the robot description and the MoveIt 2 parameters
  check_motion.py             turns joint states and action results into numbers and a verdict

Upstream files are cited as `S:path:line`, with S = third_party/ros2srrc (branch jazzy, 387b262).
"""

from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import yaml

GZ_HARDWARE_PLUGIN = "gz_ros2_control/GazeboSimSystem"  # S:ros2srrc_robots/irb120/urdf/irb120_ros2control.xacro:75
MOCK_HARDWARE_PLUGIN = "mock_components/GenericSystem"  # ros2_control, package hardware_interface
PILZ_PIPELINE = "pilz_industrial_motion_planner"        # S:ros2srrc_launch/moveit2/moveit2.launch.py:341
DEG = math.pi / 180.0                                   # S:ros2srrc_execution/src/movej.cpp:52-53


# ----------------------------------------------------------------------------------------------
# Launch helpers
# ----------------------------------------------------------------------------------------------

def load_configuration(package_share: str | Path, config_id: str) -> dict:
    """Return one entry of `config/configurations.yaml` of a robot package.

    Same lookup as upstream `GetCONFIG` (S:ros2srrc_launch/moveit2/moveit2.launch.py:75-97).
    The entry has the keys ID, Name, urdf, rob, ee. A missing ID raises KeyError with the valid IDs.
    """
    path = Path(package_share) / "config" / "configurations.yaml"
    entries = yaml.safe_load(path.read_text())["Configurations"]
    for entry in entries:
        if entry["ID"] == config_id:
            return dict(entry)
    raise KeyError(f"config '{config_id}' is not in {path}. Valid IDs: {[e['ID'] for e in entries]}")


def srdf_file_name(robot: str, end_effector: str) -> str:
    """SRDF file in ros2srrc_moveit/config (S:ros2srrc_launch/moveit2/moveit2.launch.py:311-314)."""
    return f"{robot}.srdf" if end_effector == "none" else f"{robot}_{end_effector}.srdf"


def to_mock_hardware(urdf_xml: str) -> str:
    """Rewrite a ros2srrc robot description for ros2_control mock hardware.

    Upstream has two hardware modes, selected by the xacro argument `bringup`: the Gz plugin or the
    real driver (S:ros2srrc_robots/irb120/urdf/irb120_ros2control.xacro:72-87). It has no mock mode.
    This function makes one from the Gz description:
      1. each <ros2_control><hardware><plugin> with the Gz plugin gets the mock plugin,
      2. each <gazebo> element goes away (the gz_ros2_control system plugin and the Gz link settings).
    Joints, limits, initial values, links and meshes stay the same.
    A description without the Gz plugin raises ValueError: the input is then not a simulation URDF.
    """
    root = ET.fromstring(urdf_xml)
    replaced = 0
    for plugin in root.iterfind("./ros2_control/hardware/plugin"):
        if (plugin.text or "").strip() == GZ_HARDWARE_PLUGIN:
            plugin.text = MOCK_HARDWARE_PLUGIN
            replaced += 1
    if replaced == 0:
        raise ValueError(f"no <plugin>{GZ_HARDWARE_PLUGIN}</plugin> in the robot description")
    for gazebo in root.findall("./gazebo"):
        root.remove(gazebo)
    return ET.tostring(root, encoding="unicode")


def hardware_plugins(urdf_xml: str) -> list[str]:
    """The hardware plugin names of all <ros2_control> blocks, in document order."""
    root = ET.fromstring(urdf_xml)
    return [(p.text or "").strip() for p in root.iterfind("./ros2_control/hardware/plugin")]


def controller_joint_names(controller_yaml: str | Path, controller: str = "joint_trajectory_controller") -> list[str]:
    """Joint names of the trajectory controller (S:ros2srrc_robots/irb120/config/controller.yaml:12-20).

    The `/Move` action numbers the same joints joint1, joint2, ... in this order.
    """
    data = yaml.safe_load(Path(controller_yaml).read_text())
    return list(data[controller]["ros__parameters"]["joints"])


def joint_limits_deg(joint_specifications_yaml: str | Path) -> tuple[list[float], list[float]]:
    """(min, max) in degrees: the limits that `move` checks (S:ros2srrc_execution/src/move.cpp:516-522)."""
    limits = yaml.safe_load(Path(joint_specifications_yaml).read_text())["Limits"]
    return [float(v) for v in limits["Min"]], [float(v) for v in limits["Max"]]


def moveit_parameters(kinematics: dict | None, joint_limits: dict | None, cartesian_limits: dict | None,
                      controllers: dict | None) -> list[dict]:
    """MoveIt 2 parameters of `move_group`, copied from upstream moveit2.launch.py:323-390.

    The caller adds robot_description, robot_description_semantic and use_sim_time.
    One planning pipeline: Pilz (PTP, LIN, CIRC). No OMPL: there is no sampling planner in this setup.
    """
    return [
        {"robot_description_kinematics": kinematics or {}},
        {"robot_description_planning": {**(joint_limits or {}), **(cartesian_limits or {})}},
        {"planning_pipelines": [PILZ_PIPELINE], "planning_pipeline": PILZ_PIPELINE},
        {PILZ_PIPELINE: {
            "planning_plugins": ["pilz_industrial_motion_planner/CommandPlanner"],
            "default_planner_config": "PTP",
            "start_state_max_bounds_error": 0.1,
            "request_adapters": [
                "default_planning_request_adapters/ResolveConstraintFrames",
                "default_planning_request_adapters/ValidateWorkspaceBounds",
                "default_planning_request_adapters/CheckStartStateBounds",
                "default_planning_request_adapters/CheckStartStateCollision",
            ],
            "response_adapters": [
                "default_planning_response_adapters/ValidateSolution",
                "default_planning_response_adapters/DisplayMotionPath",
            ],
        }},
        {
            "moveit_manage_controllers": True,
            "trajectory_execution.allowed_execution_duration_scaling": 1.2,
            "trajectory_execution.allowed_goal_duration_margin": 0.5,
            "trajectory_execution.allowed_start_tolerance": 0.01,
        },
        {
            "moveit_simple_controller_manager": controllers or {},
            "moveit_controller_manager": "moveit_simple_controller_manager/MoveItSimpleControllerManager",
        },
        {
            "publish_planning_scene": True,
            "publish_geometry_updates": True,
            "publish_state_updates": True,
            "publish_transforms_updates": True,
        },
        {"capabilities": "pilz_industrial_motion_planner/MoveGroupSequenceAction "
                         "pilz_industrial_motion_planner/MoveGroupSequenceService"},
    ]


# ----------------------------------------------------------------------------------------------
# Check helpers
# ----------------------------------------------------------------------------------------------

@dataclass
class MoveOutcome:
    """Parsed `result` string of the `/Move` action (S:ros2srrc_execution/src/move.cpp:466-486)."""

    action: str            # MoveJ, MoveL, MoveR, MoveROT, MoveRP or MoveG
    success: bool          # the string ends with ":SUCCESS"
    planned: bool          # False only for "Planning failed"
    reason: str            # empty for a success

    @property
    def stage(self) -> str:
        """Where the request stopped: done, limits, planning, execution or canceled."""
        if self.success:
            return "done"
        if "Planning failed" in self.reason:
            return "planning"
        if "Execution error" in self.reason:
            return "execution"
        if self.reason == "CANCELED":
            return "canceled"
        return "limits"


def parse_move_result(result: str) -> MoveOutcome:
    """Split a `/Move` result string.

    Formats in move.cpp: "MoveJ:SUCCESS" (line 468), "MoveJ:CANCELED" (461),
    "MoveJ:FAILED. Reason -> Execution error." (472), "... Planning failed." (478),
    "MoveJ:FAILED. Reason -> " + a limit message (484).
    """
    action, _, rest = result.partition(":")
    if rest == "SUCCESS":
        return MoveOutcome(action, True, True, "")
    if rest == "CANCELED":
        return MoveOutcome(action, False, True, "CANCELED")
    reason = rest.split("Reason -> ", 1)[1] if "Reason -> " in rest else rest
    return MoveOutcome(action, False, "Planning failed" not in reason, reason)


def joint_errors_rad(goal_deg: list[float], joint_names: list[str], state_names: list[str],
                     state_positions: list[float]) -> list[float]:
    """Signed error (measured - goal) in radians for each controller joint.

    `goal_deg` is the `/Move` MoveJ input in degrees (movej.cpp:96 multiplies by pi/180).
    `state_names` and `state_positions` come from one `/joint_states` message; its order is free.
    """
    if len(goal_deg) != len(joint_names):
        raise ValueError(f"{len(goal_deg)} goal values for {len(joint_names)} joints")
    index = {name: i for i, name in enumerate(state_names)}
    missing = [name for name in joint_names if name not in index]
    if missing:
        raise KeyError(f"joints not in /joint_states: {missing}")
    return [state_positions[index[name]] - goal * DEG for name, goal in zip(joint_names, goal_deg)]


def positions_deg(joint_names: list[str], state_names: list[str], state_positions: list[float]) -> list[float]:
    """Joint positions in degrees, in controller joint order."""
    index = {name: i for i, name in enumerate(state_names)}
    return [state_positions[index[name]] / DEG for name in joint_names]


def within_limits(goal_deg: list[float], min_deg: list[float], max_deg: list[float]) -> bool:
    """The limit test of MoveJ (S:ros2srrc_execution/src/movej.cpp:81-90)."""
    return all(lo <= g <= hi for g, lo, hi in zip(goal_deg, min_deg, max_deg))


@dataclass
class StepReport:
    """One request of the check and its measured result."""

    name: str
    request: str
    expect_success: bool
    result: str = ""
    success: bool = False
    stage: str = ""
    wall_time_s: float = float("nan")       # send_goal to result, wall clock
    ros_time_s: float = float("nan")        # send_goal to result, ROS clock (simulation time in Gz)
    max_abs_joint_error_rad: float = float("nan")
    joint_error_rad: list[float] = field(default_factory=list)
    position_error_m: float = float("nan")  # Cartesian steps only
    moved_rad: float = float("nan")         # largest joint change of the step
    passed: bool = False
    note: str = ""


def judge_step(step: StepReport, joint_tolerance_rad: float, position_tolerance_m: float) -> bool:
    """PASS rule of one step.

    A step that must succeed passes if the action result is SUCCESS and each measured error is
    inside its tolerance. A step that must fail (the limit test) passes if the result is a failure
    and the robot did not move by more than the joint tolerance.
    """
    if not step.expect_success:
        return (not step.success) and not (step.moved_rad > joint_tolerance_rad)
    if not step.success:
        return False
    if not math.isnan(step.max_abs_joint_error_rad) and step.max_abs_joint_error_rad > joint_tolerance_rad:
        return False
    if not math.isnan(step.position_error_m) and step.position_error_m > position_tolerance_m:
        return False
    return True


def verdict(steps: list[StepReport]) -> str:
    """PASS if the list is not empty and each step passed."""
    return "PASS" if steps and all(step.passed for step in steps) else "FAIL"


# ----------------------------------------------------------------------------------------------
# Sequence program helpers (upstream ExecuteProgram.py)
# ----------------------------------------------------------------------------------------------

def program_step_count(program: dict) -> int:
    """Number of steps of a ros2srrc program file (S:ros2srrc_execution/programs/irb120_demo.yaml)."""
    return len(program["Sequence"])


def demo_reference(program: dict, joints: int) -> dict:
    """Reference poses of a robot, read from its upstream demo program.

    All 15 demo programs have the same structure (S:ros2srrc_execution/programs/*_demo.yaml):
    step 1 is a MoveJ to the home pose, and a MoveJ comes before the first MoveL.
      home_deg     joint goal of step 1
      work_deg     joint goal of the last MoveJ before the first MoveL: a pose where upstream runs LIN moves
      movel_xyz    input of the first MoveL step, in metres
      movel_speed  speed field of that step
    A program without this structure raises ValueError.
    """
    sequence = program["Sequence"]
    joint_steps = ("MoveJ", "MoveJ7")
    if not sequence or sequence[0]["Type"] not in joint_steps:
        raise ValueError("step 1 of the program is not a MoveJ")
    first_line = next((i for i, step in enumerate(sequence) if step["Type"] == "MoveL"), None)
    if first_line is None:
        raise ValueError("the program has no MoveL step")

    def goal(step):
        return [float(step["Input"][f"joint{i + 1}"]) for i in range(joints)]

    work = [step for step in sequence[:first_line] if step["Type"] in joint_steps][-1]
    line = sequence[first_line]
    return {
        "home_deg": goal(sequence[0]),
        "work_deg": goal(work),
        "movel_xyz": [float(line["Input"][axis]) for axis in ("x", "y", "z")],
        "movel_speed": float(line["Speed"]),
    }


def last_movej_goal_deg(program: dict, joints: int) -> list[float] | None:
    """Joint goal in degrees of the last MoveJ or MoveJ7 step, or None if a later step moves the robot."""
    sequence = program["Sequence"]
    for step in reversed(sequence):
        if step["Type"] in ("MoveJ", "MoveJ7"):
            return [float(step["Input"][f"joint{i + 1}"]) for i in range(joints)]
        if step["Type"] in ("MoveR", "MoveL", "MoveROT", "MoveRP", "RobMove"):
            return None
    return None


def parse_program_output(text: str) -> dict:
    """Read the console output of ExecuteProgram.py.

    The script prints "Execution SUCCESSFUL!" for each good step (ExecuteProgram.py:378),
    "ERROR: Execution FAILED!" and the message for a bad step (371-372), and
    "Sequence successfully executed." at the end (400). It calls exit() in both cases, thus its
    exit status is 0 also after a failed step: only the text shows the result.
    """
    lines = text.splitlines()
    messages = [line.split("Message -> ", 1)[1].strip() for line in lines if "Message -> " in line]
    return {
        "steps_ok": sum("Execution SUCCESSFUL!" in line for line in lines),
        "failed": any("ERROR: Execution FAILED!" in line for line in lines),
        "finished": any("Sequence successfully executed." in line for line in lines),
        "messages": messages,
    }


def json_safe(value):
    """Replace NaN and infinity by None: JSON has no such numbers."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    return value
