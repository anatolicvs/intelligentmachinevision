"""Tests of the pure-Python parts of the ros2srrc integration (ours). No ROS, no simulator.

    python -m pytest -q integrations/ros2srrc/tests

The tests read the real upstream files of third_party/ros2srrc (branch jazzy). A test that needs
the submodule skips itself if the submodule is empty.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

HERE = Path(__file__).resolve().parent
INTEGRATION = HERE.parent
REPO = INTEGRATION.parent.parent
SRRC = REPO / "third_party" / "ros2srrc"
sys.path.insert(0, str(INTEGRATION))

import check_motion  # noqa: E402
import srrc_lib  # noqa: E402

needs_submodule = pytest.mark.skipif(not (SRRC / "ros2srrc_execution" / "package.xml").is_file(),
                                     reason="third_party/ros2srrc is not checked out")

URDF = """<robot name="demo">
  <link name="world"/>
  <gazebo><plugin filename="gz_ros2_control-system" name="gz_ros2_control::GazeboSimROS2ControlPlugin"/></gazebo>
  <ros2_control name="GazeboSimSystem" type="system">
    <hardware><plugin>gz_ros2_control/GazeboSimSystem</plugin></hardware>
    <joint name="joint_1">
      <command_interface name="position"/>
      <state_interface name="position"><param name="initial_value">0.5</param></state_interface>
    </joint>
  </ros2_control>
  <gazebo reference="link_1"><selfCollide>false</selfCollide></gazebo>
</robot>"""


# ----- launch helpers ---------------------------------------------------------------------------

def test_to_mock_hardware_replaces_the_plugin_and_drops_gazebo_tags():
    out = srrc_lib.to_mock_hardware(URDF)
    assert srrc_lib.hardware_plugins(out) == ["mock_components/GenericSystem"]
    assert "<gazebo" not in out
    assert "gz_ros2_control" not in out


def test_to_mock_hardware_keeps_joints_and_initial_values():
    out = srrc_lib.to_mock_hardware(URDF)
    assert 'joint name="joint_1"' in out
    assert '<param name="initial_value">0.5</param>' in out
    assert '<link name="world"' in out


def test_to_mock_hardware_rejects_a_description_without_the_gz_plugin():
    real = URDF.replace("gz_ros2_control/GazeboSimSystem", "abb_hardware_interface/ABBSystemHardware")
    with pytest.raises(ValueError, match="GazeboSimSystem"):
        srrc_lib.to_mock_hardware(real)


def test_to_mock_hardware_is_a_fixed_point():
    once = srrc_lib.to_mock_hardware(URDF)
    with pytest.raises(ValueError):          # a second call finds no Gz plugin: no silent double rewrite
        srrc_lib.to_mock_hardware(once)


def test_srdf_file_name():
    assert srrc_lib.srdf_file_name("irb120", "none") == "irb120.srdf"
    assert srrc_lib.srdf_file_name("irb120", "egp64") == "irb120_egp64.srdf"


def test_moveit_parameters_use_the_pilz_pipeline_only():
    params = srrc_lib.moveit_parameters({"arm": {}}, {"joint_limits": {"j": {}}},
                                        {"cartesian_limits": {"max_trans_vel": 1.0}}, {"controller_names": ["c"]})
    merged = {}
    for block in params:
        merged.update(block)
    assert merged["planning_pipelines"] == ["pilz_industrial_motion_planner"]
    assert merged["pilz_industrial_motion_planner"]["planning_plugins"] == [
        "pilz_industrial_motion_planner/CommandPlanner"]
    assert set(merged["robot_description_planning"]) == {"joint_limits", "cartesian_limits"}
    assert merged["moveit_simple_controller_manager"] == {"controller_names": ["c"]}
    assert "MoveGroupSequenceAction" in merged["capabilities"]


def test_moveit_parameters_accept_missing_files():
    params = srrc_lib.moveit_parameters(None, None, None, None)
    assert {"robot_description_kinematics": {}} in params
    assert {"robot_description_planning": {}} in params


@needs_submodule
def test_load_configuration_reads_the_upstream_file():
    config = srrc_lib.load_configuration(SRRC / "packages" / "ros2srrc_irb120", "irb120_1")
    assert config == {"ID": "irb120_1", "Name": "ABB IRB-120 on top of Robot Stand.",
                      "urdf": "irb120.urdf.xacro", "rob": "irb120", "ee": "none"}


@needs_submodule
def test_load_configuration_names_the_valid_ids():
    with pytest.raises(KeyError, match="irb120_2"):
        srrc_lib.load_configuration(SRRC / "packages" / "ros2srrc_irb120", "no_such_id")


@needs_submodule
def test_each_robot_package_has_a_no_gripper_configuration_and_its_files():
    """All 15 robots: configuration, cell URDF, SRDF, controller file, joint limits and a demo program."""
    packages = sorted((SRRC / "packages").glob("ros2srrc_*"))
    assert len(packages) == 15
    for package in packages:
        entries = yaml.safe_load((package / "config" / "configurations.yaml").read_text())["Configurations"]
        bare = [e for e in entries if e["ee"] == "none"]
        assert bare, package.name
        robot = bare[0]["rob"]
        assert (package / "urdf" / bare[0]["urdf"]).is_file()
        assert (SRRC / "ros2srrc_moveit" / "config" / srrc_lib.srdf_file_name(robot, "none")).is_file()
        config_dir = SRRC / "ros2srrc_robots" / robot / "config"
        joints = srrc_lib.controller_joint_names(config_dir / "controller.yaml")
        low, high = srrc_lib.joint_limits_deg(config_dir / "joint_specifications.yaml")
        assert len(joints) == len(low) == len(high) in (6, 7), robot
        assert all(lo < hi for lo, hi in zip(low, high)), robot
        reference = check_motion.demo_reference(SRRC / "ros2srrc_execution", robot, len(joints))
        assert srrc_lib.within_limits(reference["home_deg"], low, high), robot
        assert srrc_lib.within_limits(reference["work_deg"], low, high), robot
        assert any(reference["movel_xyz"]) and 0.0 < reference["movel_speed"] <= 1.0, robot


@needs_submodule
def test_irb120_controller_joints_and_limits():
    config_dir = SRRC / "ros2srrc_robots" / "irb120" / "config"
    assert srrc_lib.controller_joint_names(config_dir / "controller.yaml") == [f"joint_{i}" for i in range(1, 7)]
    low, high = srrc_lib.joint_limits_deg(config_dir / "joint_specifications.yaml")
    assert high == [165.0, 110.0, 70.0, 160.0, 120.0, 400.0]
    assert low == [-165.0, -110.0, -110.0, -160.0, -120.0, -400.0]


@needs_submodule
def test_upstream_simulation_description_uses_the_gz_plugin_in_each_robot():
    """The rewrite rule depends on this upstream text. A change there must fail here, not at run time."""
    files = sorted((SRRC / "ros2srrc_robots").glob("*/urdf/*_ros2control.xacro"))
    assert len(files) == 15
    for path in files:
        assert f"<plugin>{srrc_lib.GZ_HARDWARE_PLUGIN}</plugin>" in path.read_text(), path


# ----- check helpers ----------------------------------------------------------------------------

@pytest.mark.parametrize("text, success, stage", [
    ("MoveJ:SUCCESS", True, "done"),
    ("MoveL:FAILED. Reason -> Planning failed.", False, "planning"),
    ("MoveJ:FAILED. Reason -> Execution error.", False, "execution"),
    ("MoveJ:FAILED. Reason -> For the requested input, the following joints are outside their limit -> [joint1]",
     False, "limits"),
    ("MoveR:CANCELED", False, "canceled"),
])
def test_parse_move_result(text, success, stage):
    outcome = srrc_lib.parse_move_result(text)
    assert outcome.success is success
    assert outcome.stage == stage
    assert outcome.action == text.split(":")[0]
    assert outcome.planned is (stage != "planning")


def test_joint_errors_use_names_not_the_message_order():
    names = ["joint_3", "joint_1", "joint_2"]
    positions = [math.radians(30.0), math.radians(10.0) + 1e-3, math.radians(-20.0)]
    errors = srrc_lib.joint_errors_rad([10.0, -20.0, 30.0], ["joint_1", "joint_2", "joint_3"], names, positions)
    assert errors == pytest.approx([1e-3, 0.0, 0.0], abs=1e-12)


def test_joint_errors_report_a_missing_joint():
    with pytest.raises(KeyError, match="joint_2"):
        srrc_lib.joint_errors_rad([0.0, 0.0], ["joint_1", "joint_2"], ["joint_1"], [0.0])
    with pytest.raises(ValueError):
        srrc_lib.joint_errors_rad([0.0], ["joint_1", "joint_2"], ["joint_1", "joint_2"], [0.0, 0.0])


def test_positions_deg_is_the_inverse_of_the_degree_goal():
    names = ["b", "a"]
    assert srrc_lib.positions_deg(["a", "b"], names, [math.pi, math.pi / 2]) == pytest.approx([90.0, 180.0])


def test_within_limits():
    assert srrc_lib.within_limits([0.0, 10.0], [-5.0, 0.0], [5.0, 10.0])
    assert not srrc_lib.within_limits([6.0, 10.0], [-5.0, 0.0], [5.0, 10.0])


def _step(**changes):
    step = srrc_lib.StepReport(name="MoveJ", request="", expect_success=True, success=True, stage="done",
                               max_abs_joint_error_rad=1e-4, moved_rad=0.3)
    for key, value in changes.items():
        setattr(step, key, value)
    return step


def test_judge_step_needs_success_and_small_errors():
    assert srrc_lib.judge_step(_step(), 0.01, 0.005)
    assert not srrc_lib.judge_step(_step(success=False), 0.01, 0.005)
    assert not srrc_lib.judge_step(_step(max_abs_joint_error_rad=0.02), 0.01, 0.005)
    assert not srrc_lib.judge_step(_step(max_abs_joint_error_rad=float("nan"), position_error_m=0.01), 0.01, 0.005)
    assert srrc_lib.judge_step(_step(max_abs_joint_error_rad=float("nan"), position_error_m=0.001), 0.01, 0.005)


def test_judge_step_for_a_request_that_must_fail():
    refused = _step(expect_success=False, success=False, stage="limits", moved_rad=0.0)
    assert srrc_lib.judge_step(refused, 0.01, 0.005)
    assert not srrc_lib.judge_step(_step(expect_success=False, success=True), 0.01, 0.005)        # it ran
    assert not srrc_lib.judge_step(_step(expect_success=False, success=False, moved_rad=0.2), 0.01, 0.005)


def test_verdict():
    good, bad = _step(passed=True), _step(passed=False)
    assert srrc_lib.verdict([good, good]) == "PASS"
    assert srrc_lib.verdict([good, bad]) == "FAIL"
    assert srrc_lib.verdict([]) == "FAIL"            # no measurement is not a pass


# ----- program helpers --------------------------------------------------------------------------

PROGRAM_OK = """Step N1: home
Execution SUCCESSFUL!
Message -> MoveJ:SUCCESS
Step N2: line
Execution SUCCESSFUL!
Message -> MoveL:SUCCESS

Sequence successfully executed. Closing Program... Bye!
"""
PROGRAM_BAD = """Step N1: home
ERROR: Execution FAILED!
Message -> MoveJ:FAILED. Reason -> Execution error.
Closing... BYE!
"""


def test_parse_program_output():
    ok = srrc_lib.parse_program_output(PROGRAM_OK)
    assert ok == {"steps_ok": 2, "failed": False, "finished": True, "messages": ["MoveJ:SUCCESS", "MoveL:SUCCESS"]}
    bad = srrc_lib.parse_program_output(PROGRAM_BAD)
    assert bad["steps_ok"] == 0 and bad["failed"] and not bad["finished"]
    assert bad["messages"] == ["MoveJ:FAILED. Reason -> Execution error."]
    assert srrc_lib.parse_program_output("Traceback (most recent call last):")["finished"] is False


def test_last_movej_goal():
    program = {"Sequence": [
        {"Type": "MoveJ", "Input": {f"joint{i}": float(i) for i in range(1, 7)}},
        {"Type": "ParallelGripper", "Action": "OPEN"},
    ]}
    assert srrc_lib.last_movej_goal_deg(program, 6) == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    program["Sequence"].append({"Type": "MoveL", "Input": {"x": 0.0, "y": 0.0, "z": 0.1}})
    assert srrc_lib.last_movej_goal_deg(program, 6) is None


@needs_submodule
def test_upstream_irb120_demo_program():
    program = yaml.safe_load((SRRC / "ros2srrc_execution" / "programs" / "irb120_demo.yaml").read_text())
    assert srrc_lib.program_step_count(program) == 17
    assert srrc_lib.last_movej_goal_deg(program, 6) == [0.0, 0.0, 0.0, 0.0, 90.0, 0.0]
    assert srrc_lib.demo_reference(program, 6) == {
        "home_deg": [0.0, 0.0, 0.0, 0.0, 90.0, 0.0], "work_deg": [0.0, 0.0, 0.0, 0.0, 90.0, 0.0],
        "movel_xyz": [0.0, 0.1, 0.0], "movel_speed": 0.1}


@needs_submodule
def test_ur3_work_pose_is_not_the_home_pose():
    """The UR home pose is a stretched arm. The demo turns the arm first, and the LIN moves start there."""
    program = yaml.safe_load((SRRC / "ros2srrc_execution" / "programs" / "ur3_demo.yaml").read_text())
    reference = srrc_lib.demo_reference(program, 6)
    assert reference["home_deg"] == [0.0, -90.0, 0.0, -90.0, 0.0, 0.0]
    assert reference["work_deg"] == [90.0, -90.0, 90.0, -90.0, -90.0, 0.0]
    assert reference["movel_xyz"] == [0.0, 0.0, -0.1] and reference["movel_speed"] == 0.1


def test_demo_reference_rejects_other_program_shapes():
    with pytest.raises(ValueError, match="not a MoveJ"):
        srrc_lib.demo_reference({"Sequence": [{"Type": "MoveL", "Input": {"x": 0.0, "y": 0.0, "z": 0.1}}]}, 6)
    only_joint = {"Sequence": [{"Type": "MoveJ", "Input": {f"joint{i}": 0.0 for i in range(1, 7)}}]}
    with pytest.raises(ValueError, match="no MoveL"):
        srrc_lib.demo_reference(only_joint, 6)


def test_json_safe_replaces_nan():
    data = {"a": float("nan"), "b": [1.0, float("inf")], "c": "text", "d": {"e": 2}}
    safe = srrc_lib.json_safe(data)
    assert safe == {"a": None, "b": [1.0, None], "c": "text", "d": {"e": 2}}
    json.loads(json.dumps(safe, allow_nan=False))


# ----- scripts ----------------------------------------------------------------------------------

def test_check_motion_arguments():
    args = check_motion.parse_args(["--label", "gz", "--sim-time", "--speed", "0.25"])
    assert (args.label, args.sim_time, args.speed) == ("gz", True, 0.25)
    assert check_motion.parse_args([]).joint_tolerance == 0.01
    assert check_motion.movej_fields([1.0, 2.0]) == {"movej": {"joint1": 1.0, "joint2": 2.0}}


@pytest.mark.parametrize("script", ["env.sh", "install_env.sh", "build_ws.sh", "check_moveit_header.sh",
                                    "run_check.sh"])
def test_shell_scripts_have_valid_syntax(script):
    subprocess.run(["bash", "-n", str(INTEGRATION / script)], check=True)


def test_sources_file_has_four_pinned_repositories():
    rows = [line.split("\t") for line in (INTEGRATION / "sources.tsv").read_text().splitlines()
            if line and not line.startswith("#")]
    assert [row[0] for row in rows] == ["abb_ros2_msgs", "IFRA_ObjectPose", "ros2_RobotiqGripper", "IFRA_LinkAttacher"]
    for name, url, branch, commit, license_name in rows:
        assert url.startswith("https://github.com/") and url.endswith(".git"), name
        assert len(commit) == 40 and set(commit) <= set("0123456789abcdef"), name
        assert branch and license_name


def test_manifest_has_conda_packages_only():
    manifest = (INTEGRATION / "pixi.toml").read_text()
    assert "pypi-dependencies" not in manifest
    assert 'channels = ["robostack-jazzy", "conda-forge"]' in manifest
    lock = (INTEGRATION / "pixi.lock").read_text()
    assert "- pypi:" not in lock
