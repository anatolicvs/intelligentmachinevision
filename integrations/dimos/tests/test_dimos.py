"""Tests of the DimOS integration.

Run from the repository root:
    pixi run --frozen -e pora python -m pytest -q integrations/dimos

Three groups:
  offline   Our code against an independent computation, or against the recorded answers
            of the real DimOS (results/upstream_oracle.json).
  recorded  Facts of results/model.json and results/dimos.json, the logs of real runs.
  live      The real DimOS with our robot. These tests run when DimOS is installed in
            the Python that runs pytest (README, section 5). They skip in all other cases.
"""

import importlib.util
import json
import math
import random
import re
from pathlib import Path

import numpy as np
import pytest

from integrations.dimos import agent as agent_module
from integrations.dimos import demo, mechanism, skills, world
from integrations.dimos.mechanism import CAP_MOVEMENT, CapabilityLock, Endpoint, Report, skill, tool_record

HERE = Path(__file__).resolve().parents[1]
MODEL = HERE / "results" / "model.json"
DIMOS = HERE / "results" / "dimos.json"
ORACLE = HERE / "results" / "upstream_oracle.json"
FIXTURE = HERE / "fixtures" / "move_box.json"

HAS_MUJOCO = importlib.util.find_spec("mujoco") is not None and world.SCENE.is_file()
HAS_DIMOS = importlib.util.find_spec("dimos") is not None and importlib.util.find_spec("langgraph") is not None
needs_mujoco = pytest.mark.skipif(not HAS_MUJOCO, reason="needs MuJoCo and the submodule third_party/mujoco_menagerie")
needs_dimos = pytest.mark.skipif(not (HAS_DIMOS and HAS_MUJOCO), reason="needs DimOS (README, section 5) and MuJoCo")


def request(method, params=None, request_id=1):
    out = {"jsonrpc": "2.0", "id": request_id, "method": method}
    if params is not None:
        out["params"] = params
    return out


def tool_call(send, name, **arguments):
    return send(request("tools/call", {"name": name, "arguments": arguments}))["result"]


def text_of(result):
    return result["content"][0]["text"]


class Bench:
    """Skills with no robot: they let the tests of the mechanism run without MuJoCo."""

    def __init__(self):
        self.host = None
        self.running = False

    @skill
    def read(self) -> str:
        """Read a value."""
        return "value 7"

    @skill(uses=[CAP_MOVEMENT])
    def move(self, distance_m: float, slow: bool = False) -> Report:
        """Move by a distance."""
        return Report(f"Moved {distance_m} m.", {"slow": slow})

    @skill(uses=[CAP_MOVEMENT, "payload"])
    def load(self, count: int, label: str = "box") -> str:
        """Load some items."""
        return f"Loaded {count} {label}."

    @skill(uses=["payload"])
    def weigh(self) -> str:
        """Weigh the payload."""
        return "2 kg"

    @skill(uses=[CAP_MOVEMENT], lifecycle="background")
    def start_patrol(self) -> str:
        """Start a patrol."""
        self.host.start_tool("start_patrol")
        self.running = True
        return "Patrol started."

    @skill
    def stop_patrol(self) -> str:
        """Stop the patrol."""
        self.running = False
        self.host.stop_tool("start_patrol")
        return "Patrol stopped."

    @skill(uses=[CAP_MOVEMENT])
    def crash(self) -> str:
        """Fail on purpose."""
        raise ValueError("motor fault")


# ---------------------------------------------------------------- offline: the mechanism


def test_the_mark_stores_the_capabilities_and_the_lifecycle():
    bench = Bench()
    assert bench.read.__skill__ and bench.read.__skill_uses__ == [] and bench.read.__skill_lifecycle__ == "instant"
    assert bench.load.__skill_uses__ == [CAP_MOVEMENT, "payload"]
    assert bench.start_patrol.__skill_lifecycle__ == "background"
    with pytest.raises(ValueError):
        skill(lifecycle="forever")


def test_tool_record_reads_the_signature():
    record = tool_record(Bench().move)
    assert record.name == "move" and record.description == "Move by a distance."
    assert record.input_schema == {
        "properties": {"distance_m": {"title": "Distance M", "type": "number"},
                       "slow": {"default": False, "title": "Slow", "type": "boolean"}},
        "required": ["distance_m"], "type": "object",
    }
    assert record.listing()["_meta"] == {"dimos/uses": ["movement"], "dimos/lifecycle": "instant"}
    assert "_meta" not in tool_record(Bench().read).listing()


def test_a_skill_needs_a_text_and_typed_arguments():
    class NoText:
        @skill
        def act(self) -> str:
            return "done"

    class NoType:
        @skill
        def act(self, amount) -> str:
            """Act."""
            return "done"

    with pytest.raises(ValueError):
        tool_record(NoText().act)
    with pytest.raises(TypeError):
        tool_record(NoType().act)


def test_lock_takes_all_capabilities_or_none():
    lock = CapabilityLock()
    assert lock.acquire(["payload"], "weigh", "t1") is None
    assert lock.acquire([CAP_MOVEMENT, "payload"], "load", "t2") == ("payload", "weigh")
    assert lock.snapshot() == {"payload": "weigh"}  # the refused call took nothing, not even "movement"


def test_same_tool_takes_the_hold_over_and_an_old_token_frees_nothing():
    lock = CapabilityLock()
    assert lock.acquire([CAP_MOVEMENT], "start_patrol", "old") is None
    assert lock.acquire([CAP_MOVEMENT], "start_patrol", "new") is None
    assert lock.release("old") == [] and lock.snapshot() == {CAP_MOVEMENT: "start_patrol"}
    assert lock.release("new") == [CAP_MOVEMENT] and lock.snapshot() == {}


def test_endpoint_answers_the_three_methods():
    endpoint = Endpoint(Bench())
    assert endpoint.handle(request("initialize"))["result"]["protocolVersion"] == mechanism.PROTOCOL_VERSION
    names = [tool["name"] for tool in endpoint.handle(request("tools/list"))["result"]["tools"]]
    assert names == sorted(names) and "start_patrol" in names
    result = tool_call(endpoint.handle, "move", distance_m=0.5)
    assert json.loads(text_of(result)) == result["structuredContent"]
    assert result["structuredContent"]["message"] == "Moved 0.5 m." and result["structuredContent"]["metadata"] == {"slow": False}
    assert text_of(tool_call(endpoint.handle, "read")) == "value 7"
    assert endpoint.handle(request("resources/list"))["error"]["code"] == -32601
    assert endpoint.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None


def test_endpoint_reports_faults_as_tool_errors_and_frees_the_lock():
    endpoint = Endpoint(Bench())
    missing = tool_call(endpoint.handle, "fly")
    assert missing["isError"] and text_of(missing) == "Tool not found: fly"
    fault = tool_call(endpoint.handle, "crash")
    assert fault["isError"] and text_of(fault) == "Error running tool 'crash': ValueError: motor fault"
    assert endpoint.lock.snapshot() == {}
    assert "isError" not in tool_call(endpoint.handle, "move", distance_m=1.0)


def test_background_tool_holds_until_its_stop_tool():
    bench = Bench()
    endpoint = Endpoint(bench)
    tool_call(endpoint.handle, "start_patrol")
    assert endpoint.lock.snapshot() == {CAP_MOVEMENT: "start_patrol"}
    refusal = tool_call(endpoint.handle, "move", distance_m=1.0)
    assert "isError" not in refusal  # a refusal is an answer for the agent, not a fault
    assert text_of(refusal) == ("Cannot start 'move': capability 'movement' is held by 'start_patrol'. "
                                "Call the appropriate stop tool first, then retry.")
    assert text_of(tool_call(endpoint.handle, "read")) == "value 7"  # a tool with no capability still runs
    assert text_of(tool_call(endpoint.handle, "weigh")) == "2 kg"  # and so does a tool with another capability
    tool_call(endpoint.handle, "start_patrol")  # the same tool again: a takeover
    tool_call(endpoint.handle, "stop_patrol")
    assert endpoint.lock.snapshot() == {}
    assert text_of(tool_call(endpoint.handle, "move", distance_m=1.0)).startswith('{"message": "Moved 1.0 m."')


def test_refusal_text_names_the_way_out():
    assert mechanism.refusal_text("a", "movement", "b", "instant").endswith("wait a moment and then retry.")
    match = agent_module.REFUSAL.match(mechanism.refusal_text("pick", "movement", "start_sweep", "background"))
    assert match.groups() == ("pick", "movement", "start_sweep")
    tools = [{"name": "stop_sweep"}, {"name": "pick"}]
    assert agent_module.stop_tool_of("start_sweep", tools) == "stop_sweep"
    assert agent_module.stop_tool_of("start_patrol", tools) is None


# ---------------------------------------------------------------- offline: against the recorded DimOS


def test_our_tool_records_equal_those_of_dimos():
    oracle = json.loads(ORACLE.read_text())
    ours = Endpoint(skills.TableSkills.__new__(skills.TableSkills)).handle(request("tools/list"))["result"]["tools"]
    assert sorted(ours, key=lambda tool: tool["name"]) == oracle["tools"]
    assert [tool["name"] for tool in oracle["tools"]] == list(demo.SHARED_TOOLS)
    # DimOS adds the tools of its own modules to those of the robot.
    assert set(oracle["all_tool_names"]) - set(demo.SHARED_TOOLS) == {"agent_send", "joint_report", "list_modules", "server_status"}


def test_our_protocol_answers_equal_those_of_dimos():
    oracle = json.loads(ORACLE.read_text())
    endpoint = Endpoint(Bench())
    assert endpoint.handle(request("initialize", request_id=7)) == oracle["initialize"]
    assert endpoint.handle(request("tools/call", {"name": "fly", "arguments": {}}, 9)) == oracle["unknown_tool"]
    assert endpoint.handle(request("resources/list", request_id=10)) == oracle["unknown_method"]


@needs_mujoco
def test_our_lock_refuses_the_same_calls_as_dimos():
    oracle = json.loads(ORACLE.read_text())
    endpoint = Endpoint(skills.TableSkills(skills.TableRobot(demo.START)))
    for row in oracle["lock_sequence"]:
        answer = text_of(tool_call(endpoint.handle, row["tool"], **row["arguments"]))
        assert answer.startswith("Cannot start") == row["refused"], row
        if row["refused"]:
            assert answer == row["text"]
    assert [row["refused"] for row in oracle["lock_sequence"]] == [False, True, True, False, False, False, False]


def test_fixture_calls_only_listed_tools_with_valid_arguments():
    records = {tool["name"]: tool for tool in json.loads(ORACLE.read_text())["tools"]}
    responses = json.loads(FIXTURE.read_text())["responses"]
    assert responses[-1]["tool_calls"] == [] and not re.search(r"\d", responses[-1]["content"])
    for response in responses[:-1]:
        (one,) = response["tool_calls"]
        schema = records[one["name"]]["inputSchema"]
        assert set(one["args"]) == set(schema.get("required", [])) and set(one["args"]) <= set(schema["properties"])


# ---------------------------------------------------------------- offline: the world


def test_quaternion_helpers_agree_with_a_rotation_matrix():
    rng = random.Random(0)
    for _ in range(20):
        a, b = rng.uniform(-3, 3), rng.uniform(-3, 3)
        q = world.quat_mul(world.quat_z(a), world.quat_z(b))
        assert np.allclose(q, world.quat_z(a + b)) or np.allclose(q, -world.quat_z(a + b))
        x, y = world.rotate_z((1.0, 0.0), a)
        assert math.isclose(x, math.cos(a), abs_tol=1e-12) and math.isclose(y, math.sin(a), abs_tol=1e-12)


@needs_mujoco
def test_box_poses_lie_on_one_circle_around_the_pan_axis():
    table = world.TableWorld()
    assert 0.15 < table.grasp_radius < 0.25
    for azimuth in (-90.0, -35.0, 0.0, 60.0):
        pose = table.box_pose_at(azimuth)
        assert math.isclose(np.hypot(*(pose[:2] - table.pan_anchor)), table.grasp_radius, abs_tol=1e-9)
        table.reset(azimuth)
        assert abs(table.box_azimuth_deg() - azimuth) < 0.1 and table.observe()["box_on_grasp_circle"]
    # The pan axis of the model points down: a turn of the world by +a is the joint angle -a.
    assert table.grasp_pose(30.0, 0.0)[world.PAN] == pytest.approx(table.grasp[world.PAN] - math.radians(30.0))


@needs_mujoco
@pytest.mark.parametrize("azimuth", [-90.0, 0.0, 40.0])
def test_pick_lifts_the_box_and_place_puts_it_down(azimuth):
    table = world.TableWorld(azimuth)
    assert not table.holding() and table.box_position()[2] < 0.03
    lifted = table.pick()
    assert lifted["ok"] and lifted["box_height_m"] > 0.10 and table.holding()
    assert table.pick() == {"ok": False, "reason": "the jaw holds the box already"}
    put = table.place(-azimuth / 2.0)
    assert put["ok"] and abs(put["azimuth_error_deg"]) < 5.0 and put["box_height_m"] < 0.03 and not table.holding()


@needs_mujoco
def test_world_refuses_what_the_script_cannot_do():
    table = world.TableWorld(-100.5)
    assert table.pick()["reason"] == "the box is not on the grasp circle"
    assert table.place(0.0) == {"ok": False, "reason": "the jaw holds no box"}
    table.reset(0.0)
    table.pick()
    assert "azimuth must be between" in table.place(150.0)["reason"] and table.holding()


@needs_mujoco
def test_the_physics_repeats_exactly():
    runs = []
    for _ in range(2):
        table = world.TableWorld(25.0)
        table.pick()
        runs.append((table.place(-50.0), table.box_position().tolist(), table.time))
    assert runs[0] == runs[1]


@needs_mujoco
def test_a_sweep_during_a_pick_makes_the_grasp_fail():
    table = world.TableWorld(40.0)
    table.start_sweep()
    assert not table.pick()["ok"] and not table.holding()


# ---------------------------------------------------------------- offline: the scripted agent


@needs_mujoco
def test_agent_reaches_the_goal_and_corrects_the_first_place():
    summary, scripted, endpoint, _ = demo.model_scene(demo.START, demo.GOAL)
    assert summary["success"] and summary["reason"] == "goal reached" and summary["refusals"] == 0
    places = [row for row in scripted.transcript if row["tool"] == "place"]
    first_error = abs(places[0]["values"]["box_azimuth_deg"] - demo.GOAL)
    assert len(places) == 2 and first_error > scripted.tolerance >= abs(summary["final_error_deg"])
    assert places[1]["arguments"]["azimuth_deg"] != demo.GOAL  # the second command aims off on purpose
    assert [row["tool"] for row in scripted.transcript][-1] == "home" and endpoint.lock.snapshot() == {}


@needs_mujoco
def test_agent_reads_a_refusal_and_stops_the_holder():
    summary, scripted, endpoint, _ = demo.model_scene(demo.START, demo.GOAL, sweep=True)
    tools = [row["tool"] for row in scripted.transcript]
    assert summary["success"] and summary["refusals"] == 1
    assert tools[:5] == ["look", "pick", "stop_sweep", "look", "pick"] and scripted.transcript[1]["refused"]
    assert [row["outcome"] for row in endpoint.log].count("refused") == 1


@needs_mujoco
def test_without_the_lock_the_same_agent_fails():
    summary, scripted, _, robot = demo.model_scene(demo.START, demo.GOAL, sweep=True, enforce=False)
    assert not summary["success"] and summary["refusals"] == 0
    assert summary["reason"] == "the box is not on the grasp circle" and robot.world.sweeping
    assert abs(summary["final_azimuth_deg"] - demo.START) > 1.0  # the jaw pushed the box away


@needs_mujoco
def test_agent_stops_at_its_limits():
    endpoint = Endpoint(skills.TableSkills(skills.TableRobot(demo.START)))
    short = agent_module.ScriptedAgent(agent_module.Client(endpoint.handle), max_steps=3)
    assert short.run(demo.GOAL)["reason"] == "step limit" and len(short.transcript) == 3
    endpoint = Endpoint(skills.TableSkills(skills.TableRobot(demo.START)))
    strict = agent_module.ScriptedAgent(agent_module.Client(endpoint.handle), tolerance_deg=0.01, max_places=1)
    out = strict.run(demo.GOAL)
    assert out["reason"] == "place limit" and not out["success"] and out["places"] == 1


# ---------------------------------------------------------------- recorded


@needs_mujoco
def test_model_results_file_matches_a_new_run():
    recorded = json.loads(MODEL.read_text())
    assert recorded["grid"]["runs"] == len(demo.GRID_STARTS) * len(demo.GRID_GOALS) == recorded["grid"]["successes"]
    assert recorded["grid"]["max_abs_error_deg"] <= recorded["scene"]["tolerance_deg"]
    assert -5.0 < recorded["open_loop_place"]["min_error_deg"] <= recorded["open_loop_place"]["max_error_deg"] < -2.0
    for name, sweep, enforce in (("free", False, True), ("busy", True, True), ("busy_no_lock", True, False)):
        summary, scripted, _, _ = demo.model_scene(demo.START, demo.GOAL, sweep, enforce)
        scene = recorded["scenes"][name]
        assert (scene["success"], scene["steps"], scene["refusals"], scene["reason"]) == (
            summary["success"], summary["steps"], summary["refusals"], summary["reason"])
        assert [row["tool"] for row in scene["transcript"]] == [row["tool"] for row in scripted.transcript]
        if importlib.metadata.version("mujoco") == recorded["environment"]["mujoco"]:
            assert scene["final_error_deg"] == summary["final_error_deg"]
    heights = [row["box_height_m"] for row in recorded["trace"]]
    assert max(heights) > 0.10 and heights[-1] < 0.03


def test_dimos_results_file_holds_a_real_run():
    recorded = json.loads(DIMOS.read_text())
    assert recorded["environment"]["dimos"] == json.loads(ORACLE.read_text())["dimos"]
    free, busy = recorded["scenes"]["free"], recorded["scenes"]["busy"]
    assert free["success"] and busy["success"] and (free["refusals"], busy["refusals"]) == (0, 1)
    assert busy["steps"] == free["steps"] + 3  # the refused pick, the stop and one more look
    assert free["joint_states_received"] > 100  # the stream of the robot reached the second module
    for scene in (free, busy):
        for name, row in scene["stages"]["tools"].items():
            assert 0.0 < row["overhead_ms"] < 50.0, name
    assert recorded["look_latency"]["round_trip_median_ms"] < 50.0
    replay = recorded["replayed_model_agent"]
    fixture = [r["tool_calls"][0]["name"] for r in json.loads(FIXTURE.read_text())["responses"][:-1]]
    assert replay["tool_calls"] == fixture and replay["refusals"] == 1 and not replay["sweeping"] and not replay["holding"]
    assert abs(replay["final_error_deg"]) > abs(busy["final_error_deg"])  # a replay cannot correct what it measures
    assert recorded["release_after_stop"]["trials"] == 20


def test_readme_numbers_come_from_the_results_files():
    readme = (HERE / "README.md").read_text()
    model, real = json.loads(MODEL.read_text()), json.loads(DIMOS.read_text())
    quoted = [
        f"{model['grid']['successes']} of {model['grid']['runs']}",
        f"{model['open_loop_place']['mean_error_deg']}",
        f"{model['scenes']['busy_no_lock']['final_azimuth_deg']}",
        f"{real['look_latency']['round_trip_median_ms']} ms",
        f"{real['replayed_model_agent']['final_error_deg']}",
        f"{real['release_after_stop']['refused']} of {real['release_after_stop']['trials']}",
        f"{real['scenes']['free']['build_s']} s",
    ]
    missing = [text for text in quoted if text not in readme]
    assert not missing, missing


# ---------------------------------------------------------------- live: the real DimOS


@needs_dimos
def test_live_our_lock_follows_the_registry_of_dimos():
    from dimos.agents.capabilities import CapabilityRegistry

    rng = random.Random(1)
    ours, theirs, tokens = CapabilityLock(), CapabilityRegistry(), []
    for step in range(400):
        if tokens and rng.random() < 0.4:
            token = rng.choice(tokens)
            assert sorted(ours.release(token)) == sorted(theirs.release_by_token(token))
        else:
            capabilities = rng.sample(["movement", "payload", "voice"], rng.randint(1, 3))
            tool, token = rng.choice(["pick", "sweep", "speak"]), f"t{step}"
            tokens.append(token)
            assert ours.acquire(capabilities, tool, token) == theirs.acquire(capabilities, tool, token)
        assert ours.snapshot() == theirs.snapshot()


@needs_dimos
def test_live_our_tool_record_follows_the_schema_of_dimos():
    from langchain_core.tools import tool as langchain_tool

    bench = Bench()
    for name in ("read", "move", "load", "weigh", "start_patrol"):
        schema = langchain_tool(getattr(bench, name)).args_schema.model_json_schema()
        description = schema.pop("description", None)
        schema.pop("title", None)
        record = tool_record(getattr(bench, name))
        assert record.input_schema == schema and record.description == description, name


@needs_dimos
def test_live_dimos_serves_our_robot_and_refuses_as_our_model_does():
    from integrations.dimos import dimos_app

    with dimos_app.Session(box_azimuth_deg=demo.START) as session:
        listed = session.send(request("tools/list"))["result"]["tools"]
        ours = Endpoint(skills.TableSkills.__new__(skills.TableSkills)).handle(request("tools/list"))["result"]["tools"]
        shared = sorted((tool for tool in listed if tool["name"] in demo.SHARED_TOOLS), key=lambda tool: tool["name"])
        assert shared == sorted(ours, key=lambda tool: tool["name"])
        assert session.send(request("initialize")) == Endpoint(Bench()).handle(request("initialize"))
        tool_call(session.send, "start_sweep")
        refusal = text_of(tool_call(session.send, "pick"))
        assert refusal == mechanism.refusal_text("pick", "movement", "start_sweep", "background")
        assert json.loads(text_of(tool_call(session.send, "look")))["metadata"]["sweeping"]
        tool_call(session.send, "stop_sweep")
        scripted = agent_module.ScriptedAgent(agent_module.Client(session.send))
        summary = scripted.run(demo.GOAL)
        assert summary["success"] and abs(summary["final_error_deg"]) <= scripted.tolerance
        joints = tool_call(session.send, "joint_report")["structuredContent"]["metadata"]
        assert joints["messages"] > 100 and joints["pan_min_rad"] < -0.3  # the stream crossed two processes


@needs_dimos
def test_live_dimos_agent_replays_the_fixture_through_the_real_loop():
    from integrations.dimos import dimos_app

    with dimos_app.Session(box_azimuth_deg=demo.START, fixture=FIXTURE) as session:
        tool_call(session.send, "start_sweep")
        history = session.ask(demo.QUESTION)
        called = [call["name"] for message in history for call in getattr(message, "tool_calls", None) or []]
        assert called == ["look", "pick", "stop_sweep", "pick", "place", "look", "home"]
        answers = [message.content for message in history if type(message).__name__ == "ToolMessage"]
        assert answers[1].startswith("Cannot start 'pick'") and "Picked the box" in answers[3]
        seen = tool_call(session.send, "look")["structuredContent"]["metadata"]
        assert not seen["holding"] and not seen["sweeping"] and abs(seen["box_azimuth_deg"] - demo.GOAL) < 5.0
