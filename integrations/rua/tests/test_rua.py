"""Tests of the RUA integration.

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q integrations/rua

Three groups:
  offline   Our code against an independent computation, the upstream schema, the
            upstream Python models, or the recorded answers of the real server
            (results/compile_oracle.json). They skip when the submodule is missing.
  recorded  Facts of results/session.json, the log of one real run.
  live      The real server with our plant. They run when RUA_SERVER and RUA_CLI name
            the built upstream programs, and skip in all other cases.
"""

import hashlib
import importlib.util
import json
import math
import random
import re
import shutil
import socket
import tempfile
import threading
from pathlib import Path

import numpy as np
import pytest

from integrations.rua import agent, demo, jobs, plant, session

HERE = Path(__file__).resolve().parents[1]
UPSTREAM = plant.REPO / "third_party" / "rua"
SCHEMA = UPSTREAM / "schemas" / "sim-plant.schema.json"
MODELS = UPSTREAM / "hebbian_rua" / "simulator" / "contract.py"
ORACLE = HERE / "results" / "compile_oracle.json"
SESSION = HERE / "results" / "session.json"

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None and plant.MENAGERIE_SCENE.is_file()
needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs MuJoCo and the submodule third_party/mujoco_menagerie")
needs_upstream = pytest.mark.skipif(not SCHEMA.is_file(), reason="needs the submodule third_party/rua")
needs_server = pytest.mark.skipif(
    not (HAS_MUJOCO and session.available()),
    reason="needs RUA_SERVER and RUA_CLI (a source build of third_party/rua) and its robot assets")

TARGETS = {"arm": {"joint_count": 5, "supports_joints": True, "supports_pose": True, "has_gripper": True}}
STATE = plant.state_message([0.1, 0.2, 0.3, 0.4, 0.5], [0, 0, 0, 0, 0], [1, 2, 3, 4, 5], 0.25)


def step_line(positions, powered=True, seconds=0.02, gripper=0.0):
    return plant.encode({"positions": positions, "gripper_angle": gripper, "seconds": seconds, "powered": powered})


# ---------------------------------------------------------------- the wire


def test_a_message_is_one_json_line():
    line = plant.encode(plant.hello_message(["a", "b"], STATE))
    assert line.endswith(b"\n") and line.count(b"\n") == 1
    assert json.loads(line)["protocol_version"] == 1


def test_a_state_holds_only_floats():
    state = plant.state_message(np.arange(3), [0, 0, 0], [1, 2, 3], np.float32(0.5))
    numbers = state["positions"] + state["velocities"] + state["efforts"] + [state["gripper_angle"]]
    assert all(type(value) is float for value in numbers)


def test_a_value_that_is_no_number_never_goes_on_the_wire():
    with pytest.raises(ValueError):
        plant.encode(plant.state_message([math.nan], [0.0], [0.0]))


@pytest.mark.parametrize("line", [
    b'{"positions":[0.1],"seconds":0.02,"powered":true,"torque":1}',
    b'{"positions":[0.1],"powered":true}',
    b'{"positions":[0.1],"seconds":0.02,"powered":1}',
])
def test_a_bad_step_is_refused(line):
    with pytest.raises(ValueError):
        plant.decode_step(line)


def test_a_step_without_gripper_reads_as_none():
    assert plant.decode_step(b'{"positions":[0.2],"seconds":0.01,"powered":true}')["gripper_angle"] is None


@needs_upstream
def test_our_messages_fit_the_upstream_schema():
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads(SCHEMA.read_text())
    message = {"hello": plant.hello_message(list(plant.ARM_JOINTS) + ["gripper"], STATE), "state": STATE,
               "step": json.loads(step_line([0.0] * 5))}
    jsonschema.validate(message, schema)
    broken = dict(message, state={**STATE, "torque": [1.0]})
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(broken, schema)


def upstream_models():
    pytest.importorskip("pydantic")
    spec = importlib.util.spec_from_file_location("rua_sim_contract", MODELS)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for name in ("SimState", "SimHello", "SimStep"):
        getattr(module, name).model_rebuild(_types_namespace=vars(module))
    return module


@needs_upstream
def test_the_upstream_models_read_our_lines_and_we_read_theirs():
    models = upstream_models()
    hello = models.SimHello.model_validate_json(plant.encode(plant.hello_message(["j"], STATE)))
    assert hello.protocol_version == plant.PROTOCOL_VERSION and hello.state.positions == STATE["positions"]
    assert models.SimState.model_validate_json(plant.encode(STATE)).gripper_angle == 0.25
    theirs = models.SimStep(positions=[0.2, -0.1], gripper_angle=None, seconds=0.02, powered=False)
    ours = plant.decode_step(theirs.model_dump_json().encode())
    assert ours == {"positions": [0.2, -0.1], "gripper_angle": None, "seconds": 0.02, "powered": False}


@needs_upstream
def test_the_protocol_version_is_the_one_of_the_server():
    text = (UPSTREAM / "server-core/src/sim_plant.rs").read_text()
    assert int(re.search(r"PROTOCOL_VERSION: u32 = (\d+);", text).group(1)) == plant.PROTOCOL_VERSION


def short_directory():
    """A Unix socket path is short. pytest's own temporary folder can be too long."""
    return Path(tempfile.mkdtemp(prefix="rua-", dir="/tmp"))


class FakeArm:
    """A plant without physics: each joint goes to its target at once."""

    joint_names = ["a", "b"]

    def __init__(self):
        self.positions, self.seconds, self.log = [0.0, 0.0], 0.0, []

    def state(self):
        return plant.state_message(self.positions, [0.0, 0.0], [0.0, 0.0])

    def apply(self, step):
        if step["powered"]:
            self.positions = list(step["positions"])

    def advance(self, seconds):
        self.seconds += seconds

    def record(self, step):
        self.log.append(step)


def test_the_plant_loop_answers_each_step_until_the_server_leaves():
    directory = short_directory()
    seen = {}

    def fake_server():
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as listener:
            listener.bind(str(directory / "arm.plant.sock"))
            listener.listen()
            peer, _ = listener.accept()
            with peer, peer.makefile("rwb") as lines:
                seen["hello"] = json.loads(lines.readline())
                seen["states"] = []
                for target in ([0.1, 0.0], [0.2, -0.1], [0.3, -0.2]):
                    lines.write(plant.encode({"positions": target, "seconds": 0.02, "powered": True}))
                    lines.flush()
                    seen["states"].append(json.loads(lines.readline()))

    thread = threading.Thread(target=fake_server)
    thread.start()
    try:
        link = plant.PlantLink.connect(directory, "arm", timeout=10.0)
        arm = FakeArm()
        steps = plant.serve(link, arm)
        link.close()
        thread.join(10)
    finally:
        shutil.rmtree(directory, ignore_errors=True)
    assert steps == 3 and seen["hello"]["joint_names"] == ["a", "b"]
    assert [state["positions"] for state in seen["states"]] == [[0.1, 0.0], [0.2, -0.1], [0.3, -0.2]]
    assert arm.seconds == pytest.approx(0.06)


def test_connect_gives_up_when_no_server_listens():
    directory = short_directory()
    try:
        with pytest.raises(TimeoutError):
            plant.PlantLink.connect(directory, "arm", timeout=0.2)
    finally:
        shutil.rmtree(directory, ignore_errors=True)


def test_the_arm_files_of_the_server_are_read(tmp_path):
    (tmp_path / ".simulator-arms.json").write_text('["left", "right"]')
    (tmp_path / "right.json").write_text('{"driven_joints": ["x"]}')
    assert plant.read_arm_config(tmp_path, "right") == ("right", {"driven_joints": ["x"]})
    with pytest.raises(KeyError):
        plant.read_arm_config(tmp_path, "middle")


# ---------------------------------------------------------------- the physics


@pytest.mark.parametrize("seconds, timestep, expected", [(0.02, 0.005, 4), (0.02, 0.002, 10), (0.001, 0.005, 1), (0.0125, 0.005, 2)])
def test_substeps(seconds, timestep, expected):
    assert plant.substeps(seconds, timestep) == expected


@needs_mujoco
def test_the_model_has_the_joints_that_the_server_drives():
    arm = plant.MenagerieArm()
    assert arm.joint_names == ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
    assert arm.model.opt.timestep == pytest.approx(0.005)


@needs_mujoco
def test_one_server_step_is_twenty_milliseconds_of_physics():
    arm = plant.MenagerieArm()
    start = arm.data.time
    assert arm.advance(0.02) == 4
    assert arm.data.time - start == pytest.approx(0.02)


@needs_mujoco
def test_a_powered_arm_follows_its_targets():
    arm = plant.MenagerieArm(start_pose=plant.READY_POSE)
    goal = [0.3, -0.6, 0.7, 0.2, -0.4]
    for _ in range(100):  # 2 s
        arm.apply(json.loads(step_line(goal, gripper=0.8)))
        arm.advance(0.02)
    state = arm.state()
    assert np.abs(np.array(state["positions"]) - goal).max() < 0.02
    assert abs(state["gripper_angle"] - 0.8) < 0.02
    assert np.abs(state["velocities"]).max() < 0.02


@needs_mujoco
def test_an_arm_without_power_falls():
    arm = plant.MenagerieArm(start_pose=plant.READY_POSE, load_slopes=(245.0, 298.0, 328.0, 274.0, 265.0))
    before = arm.tool_position()[2]
    for _ in range(100):
        arm.apply(json.loads(step_line([0.0] * 5, powered=False)))
        arm.advance(0.02)
    assert before - arm.tool_position()[2] > 0.05
    assert arm.state()["efforts"] == [0.0] * 5
    assert np.abs(arm.data.actuator_force).max() == 0.0


@needs_mujoco
def test_the_rest_pose_needs_no_power():
    arm = plant.MenagerieArm()  # starts in the rest pose, without power
    for _ in range(250):  # 5 s
        arm.apply(json.loads(step_line([0.0] * 5, powered=False)))
        arm.advance(0.02)
    drift = np.abs(np.array(arm.state()["positions"]) - plant.REST_POSE).max()
    assert drift < 0.15 and arm.tool_position()[2] < 0.02 and arm.data.ncon >= 1
    low, high = arm.model.jnt_range[[arm.model.joint(j).id for j in plant.ARM_JOINTS]].T
    assert np.all(np.array(plant.REST_POSE) >= low - 1e-4) and np.all(np.array(plant.REST_POSE) <= high + 1e-4)


@needs_mujoco
def test_power_comes_back_with_the_same_gains():
    arm = plant.MenagerieArm()
    assert not arm.powered and np.all(arm.model.actuator_gainprm[arm.every_actuator] == 0.0)
    arm.set_power(True)
    gains = arm.model.actuator_gainprm.copy()
    arm.set_power(False)
    arm.set_power(True)
    assert np.array_equal(arm.model.actuator_gainprm, gains) and gains[arm.act[0], 0] > 0.0


@needs_mujoco
def test_the_load_follows_the_servo_rule_of_the_profile():
    slopes = (245.0, 298.0, 328.0, 274.0, 265.0)
    arm = plant.MenagerieArm(start_pose=plant.READY_POSE, load_slopes=slopes)
    target = [0.05, -1.0, 1.0, 0.5, 1.0]  # the last joint leads by 1 rad: far over 100 percent
    arm.apply(json.loads(step_line(target)))
    arm.advance(0.02)
    state = arm.state()
    lead = np.abs(np.array(target) - np.array(state["positions"]))
    assert state["efforts"] == pytest.approx(np.minimum(100.0, np.array(slopes) * lead))
    assert state["efforts"][4] == 100.0


@needs_mujoco
def test_without_slopes_the_load_is_the_actuator_torque():
    arm = plant.MenagerieArm(start_pose=plant.READY_POSE)
    arm.apply(json.loads(step_line(list(plant.READY_POSE))))
    for _ in range(50):
        arm.advance(0.02)
    torque = np.abs(arm.data.actuator_force[arm.act])
    assert arm.efforts() == pytest.approx(np.minimum(100.0, 100.0 * torque / plant.RATED_TORQUE))
    assert max(arm.efforts()) > 1.0  # the arm holds its own weight


@needs_mujoco
def test_a_wrong_number_of_targets_is_an_error():
    with pytest.raises(ValueError):
        plant.MenagerieArm().apply(json.loads(step_line([0.0] * 4)))


# ---------------------------------------------------------------- the compiler


def recorded_cases():
    if not ORACLE.is_file():
        return []
    return json.loads(ORACLE.read_text())["cases"]


@pytest.mark.parametrize("case", recorded_cases(), ids=lambda case: case["name"])
def test_our_compiler_decides_as_the_recorded_server(case):
    oracle = json.loads(ORACLE.read_text())
    job = case["job"]
    if job == {"steps": "1025 equal gripper steps"}:
        job = jobs.job(*[{"arm": {"gripper_opening": 0.5}}] * 1025)
    ours = demo.our_view(job, oracle["targets"])
    assert ours["kind"] == case["server"]["kind"]
    if case["server"].get("steps") or case["server"]["kind"] != "compiled":
        assert demo.same_decision(case["server"], ours)


def test_the_recorded_set_holds_all_three_answers():
    summary = json.loads(ORACLE.read_text())["summary"]
    assert summary["equal"] == summary["cases"] >= 30
    assert min(summary["compiled"], summary["rejected"], summary["malformed"]) >= 1
    assert summary["operation_names_compared"] >= 10


@pytest.mark.parametrize("value, text", [
    (0.0, "0.0"), (-0.0, "-0.0"), (1.0, "1.0"), (5, "5.0"), (0.2, "0.2"), (-1.5, "-1.5"),
    (0.1 + 0.2, "0.30000000000000004"), (123456789.0, "123456789.0"), (1e15, "1000000000000000.0"),
    (1e16, "1e16"), (1e21, "1e21"), (1e-5, "0.00001"), (1.5e-5, "0.000015"), (1e-6, "1e-6"),
    (1.5e-7, "1.5e-7"), (1.5e300, "1.5e300"), (1.7976931348623157e308, "1.7976931348623157e308"),
    (5e-324, "5e-324"), (12345678901234567.0, "1.2345678901234568e16"),
])
def test_float_text_has_the_layout_of_the_server(value, text):
    assert jobs.rust_float(value) == text


def test_float_text_reads_back_to_the_same_number():
    generator = random.Random(7)
    for _ in range(2000):
        value = generator.uniform(-1, 1) * 10 ** generator.randint(-30, 30)
        assert float(jobs.rust_float(value)) == value


def test_arrival_times_become_section_durations():
    waypoints = [{"at": {"kind": "joints", "joints": [0.0] * 5}, "at_seconds": t} for t in (1.0, 3.0)]
    compiled = jobs.compile_command(jobs.joints_move([0.1] * 5, at_seconds=7.5, waypoints=waypoints))
    sections = [w["minimum_duration_seconds"] for w in compiled["waypoints"]] + [compiled["minimum_duration_seconds"]]
    assert sections == pytest.approx(np.diff([0.0, 1.0, 3.0, 7.5]))
    assert sum(sections) == pytest.approx(7.5)


def test_the_name_of_a_command_is_a_hash_of_step_arm_and_command():
    command = jobs.joints_move([0.1, -0.5, 0.5, 0.2, 0.0])
    text = '[0,"arm",{"goal":{"kind":"joints","joints":[0.1,-0.5,0.5,0.2,0.0],"max_joint_speed":null},' \
           '"waypoints":[],"gripper_opening":null,"max_joint_speed":null}]'
    assert jobs.source_operation_id(0, "arm", command) == hashlib.sha256(text.encode()).hexdigest()
    names = {jobs.source_operation_id(0, "arm", command), jobs.source_operation_id(1, "arm", command),
             jobs.source_operation_id(0, "left", command),
             jobs.source_operation_id(0, "arm", jobs.joints_move([0.1, -0.5, 0.5, 0.2, 0.1]))}
    assert len(names) == 4


def test_the_step_limit():
    step = {"arm": {"gripper_opening": 0.5}}
    assert jobs.compile_job(jobs.job(*[step] * 1024), TARGETS)["kind"] == "compiled"
    rejected = jobs.compile_job(jobs.job(*[step] * 1025), TARGETS)
    assert rejected["diagnostics"] == [{"step": None, "arm": None, "detail": "A job may contain at most 1024 steps"}]


def test_an_arm_without_gripper_refuses_gripper_commands():
    targets = {"arm": dict(TARGETS["arm"], has_gripper=False)}
    for command in ({"gripper_opening": 0.5}, jobs.joints_move([0.0] * 5, gripper_opening=0.5)):
        answer = jobs.compile_job(jobs.job({"arm": command}), targets)
        assert answer["diagnostics"][0]["detail"] == "This arm has no gripper"


def test_a_diagnostic_reads_like_the_server_text():
    answer = jobs.compile_job(jobs.job({"arm": {"gripper_opening": 0.5}}, {"arm": {"gripper_opening": 2}}), TARGETS)
    assert jobs.describe(answer["diagnostics"][0]) == "Step 2, arm arm: A gripper opening must be finite and between 0 and 1"


def test_a_shape_that_fits_no_command_is_malformed():
    for command in ({}, {"kind": "dance"}, {"goal": {"kind": "joints", "joints": []}, "force": 1}, 7):
        with pytest.raises(jobs.Malformed):
            jobs.classify(command)


# ---------------------------------------------------------------- the rules of the agent


def test_rule_1_raises_and_rule_2_pulls():
    assert agent.repair_target([220, 0, -30], "The arm would go 2.0 mm past the table surface guard's limit") == (
        [220, 0, -10.0], "raise the target")
    target, rule = agent.repair_target([500, 100, 150], "Not reachable exactly: the pose is beyond the arm's reach")
    assert target == pytest.approx([450, 90, 150]) and rule == "pull the target toward the base"
    assert agent.repair_target([1, 2, 3], "something new") == (None, None)


def test_rule_4_ends_a_step_at_each_listed_waypoint():
    step = {"arms": {"arm": {
        "waypoints": [{"at": {"joints_degrees": [1]}, "at_seconds": 1}, {"at": {"joints_degrees": [2]}, "at_seconds": 3},
                      {"at": {"joints_degrees": [3]}, "at_seconds": 4}],
        "goal": {"joints_degrees": [4]}, "at_seconds": 9}}}
    steps = agent.split_at_stops(step, "arm", [1])
    first, second = (s["arms"]["arm"] for s in steps)
    assert first == {"goal": {"joints_degrees": [2]}, "waypoints": [{"at": {"joints_degrees": [1]}, "at_seconds": 1}], "at_seconds": 3}
    assert second == {"goal": {"joints_degrees": [4]}, "waypoints": [{"at": {"joints_degrees": [3]}, "at_seconds": 1}], "at_seconds": 6}
    untimed = {"arms": {"arm": {"waypoints": [{"at": {"joints_degrees": [1]}}], "goal": {"joints_degrees": [2]}}}}
    assert [s["arms"]["arm"] for s in agent.split_at_stops(untimed, "arm", [0])] == [
        {"goal": {"joints_degrees": [1]}}, {"goal": {"joints_degrees": [2]}}]


def test_answers_of_the_client_are_read():
    done = {"phase": {"state": "completed"}, "steps": [[{"arm": "arm", "record": {"achieved": {"position_mm": [1, 2, 3]}}}]]}
    stopped = {"error": {"kind": "incomplete", "record": {"phase": {"state": "stopped", "failure": {"stage": "admission"}}, "steps": []}}}
    held = {"error": {"kind": "lease_held_elsewhere"}}
    assert (agent.job_outcome(done), agent.job_failure(done), agent.achieved_position(done)) == ("completed", None, [1, 2, 3])
    assert (agent.job_outcome(stopped), agent.job_failure(stopped)) == ("stopped", {"stage": "admission"})
    assert (agent.job_outcome(held), agent.job_failure(held), agent.command_records(held)) == ("lease_held_elsewhere", None, [])


# ---------------------------------------------------------------- the recorded run


@pytest.fixture(scope="module")
def recorded():
    if not SESSION.is_file():
        pytest.skip("no recorded run: results/session.json")
    return json.loads(SESSION.read_text())


def test_recorded_meta_names_no_machine(recorded):
    assert re.fullmatch(r"node-[0-9a-z]+", recorded["meta"]["host"])
    assert re.fullmatch(r"[0-9a-f]{40}", recorded["meta"]["upstream_commit"])


def test_recorded_kinematics_two_models_one_arm(recorded):
    kinematics = recorded["kinematics"]
    assert len(kinematics["rows"]) == 6 and all(row["exit_code"] == 0 for row in kinematics["rows"])
    assert kinematics["largest_deviation_from_mean_mm"] < 0.05
    assert np.linalg.norm(kinematics["mean_offset_mm"]) == pytest.approx(19.9, abs=0.1)


def test_recorded_timing_holds_the_cap_and_the_arrival_time(recorded):
    timing = recorded["timing"]
    assert all(timing[name]["outcome"] == "completed" for name in timing)
    assert timing["speed cap 30 deg/s"]["peak_reference_speed_rad_s"] <= math.radians(30) + 1e-9
    assert timing["arrival at 4 s"]["reference_seconds"] >= 4.0 - 1e-9
    assert timing["no cap, no time"]["reference_seconds"] < 1.0
    assert all(timing[name]["final_error_rad"] < 0.05 for name in timing)  # settled_error_radians of the profile


def test_recorded_two_stages(recorded):
    first, second = recorded["two_stage"]["attempts"]
    assert recorded["two_stage"]["compile_kind"] == "compiled"
    assert first["failure"]["stage"] == "preparation" and first["failure"]["stop_required_waypoint_indices"] == [0]
    assert (second["steps"], second["outcome"]) == (2, "completed")


def test_recorded_start_pose_changes_the_preview(recorded):
    accepted = [start["accepted"] for start in recorded["start_pose"]["starts"]]
    assert len(set(accepted)) > 1
    assert all(start["refused_for"].get("table guard") == 6 for start in recorded["start_pose"]["starts"])


def test_recorded_agent_reaches_every_target(recorded):
    for run in recorded["table"]["runs"]:
        last = run["decisions"][-1]
        assert last["decision"] == "run the job" and last["outcome"] == "completed"
        assert np.abs(np.array(last["achieved_mm"]) - last["asked_mm"]).max() < 1.0
        assert run["lowest_plant_tool_point_mm"] > 0.0
    rules = {d["decision"] for run in recorded["table"]["runs"] for d in run["decisions"]}
    assert {"raise the target", "pull the target toward the base", "tuck the arm, then ask again"} <= rules


def test_recorded_guard_fence_lease_and_power(recorded):
    blind = recorded["blind"]
    assert blind["goal_status"] == "limited" and blind["exit_code"] == 1 and blind["lowest_plant_tool_point_mm"] > 0.0
    wrong, right = recorded["fence"]["wrong revision"], recorded["fence"]["right revision"]
    assert (wrong["failure"]["stage"], wrong["failure"]["reason"], wrong["target_travel_rad"]) == ("admission", "stale_revision", 0.0)
    assert right["job"] == "completed" and right["target_travel_rad"] > 0.1
    lease = recorded["lease"]
    assert (lease["second_client_move"]["exit_code"], lease["second_client_move"]["error_kind"]) == (4, "lease_held_elsewhere")
    assert lease["stop_from_second_client"]["exit_code"] == 0 and lease["first_client_job"]["command_outcome"] == "stopped"
    power = recorded["power"]
    assert power["mode_after"] == "disabled" and power["unpowered_steps"] > 50
    assert power["tool_height_before_mm"] - power["tool_height_after_mm"] > 100.0


# ---------------------------------------------------------------- the live server


@pytest.fixture(scope="module")
def rua():
    if not (HAS_MUJOCO and session.available()):
        pytest.skip("needs RUA_SERVER and RUA_CLI (a source build of third_party/rua) and its robot assets")
    with session.Session(work_directory=short_directory()) as live:
        assert live.cli("enable", "arm")[0] == 0
        yield live
    shutil.rmtree(live.work, ignore_errors=True)


@needs_server
def test_live_server_reads_the_joints_of_our_plant(rua):
    state = rua.state()
    assert state["mode"] == "holding"
    assert state["measured_joints"] == pytest.approx(rua.arm.data.qpos[rua.arm.qpos], abs=0.02)
    assert rua.arm_config["driven_joints"] == rua.arm.joint_names


@needs_server
def test_live_compiler_equals_our_rebuild(rua):
    answer = demo.scene_compile(rua)
    assert answer["summary"]["equal"] == answer["summary"]["cases"] == len(demo.compile_cases())


@needs_server
def test_live_joint_move_arrives_in_the_plant(rua):
    goal = [17.0, -23.0, 34.0, 6.0, 0.0]
    code, answer = rua.cli("move-joints", "arm", "--joints-degrees", ",".join(map(str, goal)))
    assert code == 0 and answer["completion"]["outcome"] == "completed"
    assert np.degrees(rua.arm.data.qpos[rua.arm.qpos]) == pytest.approx(goal, abs=0.5)


@needs_server
def test_live_tool_point_of_the_server_sits_on_the_tool_axis_of_our_model(rua):
    state = rua.state()
    model = plant.MenagerieArm(start_pose=tuple(state["measured_joints"]))
    rotation = model.data.site_xmat[model.site].reshape(3, 3)
    offset = rotation.T @ (np.array(state["tool"]["position"]) - model.tool_position())
    assert offset * 1e3 == pytest.approx([0.0, 0.0, -19.9], abs=0.05)


@needs_server
def test_live_wrong_revision_moves_nothing(rua):
    revision = rua.state()["revision"]
    mark = rua.mark()
    job = {"steps": [{"arms": {"arm": {"goal": {"joints_degrees": [0, -40, 40, 10, 0]}}}}]}
    code, answer = rua.run_job(job, "wrong revision", "--expected-revision", f"arm={revision + 1}")
    targets = np.array([row["target"] for row in rua.log_since(mark)])
    assert code == 1 and agent.job_failure(answer)["reason"] == "stale_revision"
    assert targets.size == 0 or np.abs(targets - targets[0]).max() == 0.0
