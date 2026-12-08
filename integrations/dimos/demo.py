"""Runs the lesson end to end and writes the results files.

Run from the repository root:

    python -m integrations.dimos.demo            # our model of the mechanism -> results/model.json
    python -m integrations.dimos.demo --dimos    # the real DimOS            -> results/dimos.json
                                                 #                              results/upstream_oracle.json

The first form needs MuJoCo and NumPy. The second form needs DimOS (README, section 5).
Each number in the README comes from one of these files.
"""

import argparse
import importlib.metadata
import json
import platform
import statistics
import sys
import time
from pathlib import Path

from integrations.dimos import agent as agent_module
from integrations.dimos import mechanism, skills, world

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
START, GOAL = 40.0, -30.0  # degrees; the scene of the README
GRID_STARTS = (-90.0, -60.0, -30.0, 0.0, 30.0, 60.0, 90.0)
GRID_GOALS = (-80.0, -40.0, 0.0, 40.0, 80.0)
SHARED_TOOLS = ("home", "look", "pick", "place", "start_sweep", "stop_sweep")
QUESTION = "A sweep is running. Move the box to azimuth -30 degrees."


def version(package):
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def call(send, name, **arguments):
    request = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": arguments}}
    return send(request)["result"]


def brief(transcript):
    """The transcript without the value tables: one short row for each step."""
    keys = ("step", "rule", "tool", "arguments", "answer", "refused", "skill_ms", "round_trip_ms")
    return [{key: row[key] for key in keys} for row in transcript]


def percentile(values, q):
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, round(q * (len(ordered) - 1)))]


# ---------------------------------------------------------------- our model of the mechanism


def model_scene(start, goal, sweep=False, enforce=True):
    """One run of the scripted agent against `mechanism.Endpoint`. Returns the summary and the parts."""
    robot = skills.TableRobot(start)
    endpoint = mechanism.Endpoint(skills.TableSkills(robot), enforce=enforce)
    if sweep:
        call(endpoint.handle, "start_sweep")
    scripted = agent_module.ScriptedAgent(agent_module.Client(endpoint.handle))
    summary = scripted.run(goal)
    summary["simulated_s"] = round(robot.world.time, 2)
    return summary, scripted, endpoint, robot


def run_model():
    out = {
        "environment": {"python": platform.python_version(), "mujoco": version("mujoco"), "numpy": version("numpy")},
        "scene": {"start_azimuth_deg": START, "goal_azimuth_deg": GOAL, "tolerance_deg": 2.0},
        "scenes": {},
    }
    probe = world.TableWorld()
    out["world"] = {
        "grasp_radius_m": round(probe.grasp_radius, 4), "box_mass_kg": float(probe.model.body_mass[probe.model.body("box").id]),
        "timestep_s": float(probe.model.opt.timestep), "gripper_open_rad": round(probe.gripper_open, 3),
        "azimuth_limit_deg": world.AZIMUTH_LIMIT_DEG,
    }
    for name, sweep, enforce in (("free", False, True), ("busy", True, True), ("busy_no_lock", True, False)):
        summary, scripted, endpoint, robot = model_scene(START, GOAL, sweep, enforce)
        out["scenes"][name] = {
            "sweep_at_start": sweep, "lock": enforce, **summary,
            "transcript": brief(scripted.transcript),
            "lock_outcomes": [row["outcome"] for row in endpoint.log],
        }
        if name == "free":
            out["trace"] = [{"time_s": t, "box_height_m": round(h, 4), "phase": phase} for t, h, phase in robot.world.trace]

    runs = []
    for start in GRID_STARTS:
        for goal in GRID_GOALS:
            summary, _, _, _ = model_scene(start, goal)
            runs.append({"start_deg": start, "goal_deg": goal, **{k: summary[k] for k in ("success", "steps", "places", "final_error_deg")}})
    errors = [abs(run["final_error_deg"]) for run in runs]
    out["grid"] = {
        "runs": len(runs), "successes": sum(run["success"] for run in runs),
        "mean_steps": round(statistics.mean(run["steps"] for run in runs), 2),
        "mean_places": round(statistics.mean(run["places"] for run in runs), 2),
        "mean_abs_error_deg": round(statistics.mean(errors), 2), "max_abs_error_deg": round(max(errors), 2),
        "rows": runs,
    }

    # The first place of each run, before a correction: how far a single open-loop place lands.
    first = []
    for start in GRID_STARTS:
        robot = skills.TableRobot(start)
        robot.pick()
        first.append(robot.place(0.0)[1]["azimuth_error_deg"])
    out["open_loop_place"] = {"runs": len(first), "mean_error_deg": round(statistics.mean(first), 2),
                              "min_error_deg": min(first), "max_error_deg": max(first)}

    endpoint = mechanism.Endpoint(skills.TableSkills(skills.TableRobot(START)))
    client = agent_module.Client(endpoint.handle)
    for _ in range(200):
        client.call("look")
    out["in_process_look_round_trip_ms"] = round(statistics.median(t[2] for t in client.timings), 4)
    return out


# ---------------------------------------------------------------- the real DimOS


def dimos_scene(app, sweep):
    """One run of the scripted agent against the MCP server of DimOS, over HTTP."""
    with app.Session(box_azimuth_deg=START) as session:
        if sweep:
            call(session.send, "start_sweep")
            time.sleep(1.0)  # let the sweep thread move the arm and publish joint states
        client = agent_module.Client(session.send)
        scripted = agent_module.ScriptedAgent(client)
        start = time.perf_counter()
        summary = scripted.run(GOAL)
        summary["wall_s"] = round(time.perf_counter() - start, 3)
        summary["build_s"] = round(session.build_s, 2)
        joints = call(session.send, "joint_report")["structuredContent"]["metadata"]
        stages = {"initialize_ms": round(client.timings[0][2], 2), "tools_list_ms": round(client.timings[1][2], 2)}
        per_tool = {}
        for method, name, round_trip, skill_ms in client.timings:
            if method == "tools/call":
                per_tool.setdefault(name, []).append((round_trip, skill_ms))
        stages["tools"] = {
            name: {"calls": len(rows), "round_trip_ms": round(statistics.median(r for r, _ in rows), 2),
                   "skill_ms": round(statistics.median(s for _, s in rows), 2),
                   "overhead_ms": round(statistics.median(r - s for r, s in rows), 2)}
            for name, rows in sorted(per_tool.items())
        }
        return {"sweep_at_start": sweep, **summary, "joint_states_received": joints["messages"],
                "stages": stages, "transcript": brief(scripted.transcript)}


def run_dimos():
    from integrations.dimos import dimos_app as app

    out = {
        "environment": {
            "python": platform.python_version(), "dimos": version("dimos"), "mujoco": version("mujoco"),
            "numpy": version("numpy"), "langchain": version("langchain"), "langgraph": version("langgraph"),
            "eclipse-zenoh": version("eclipse-zenoh"), "fastapi": version("fastapi"), "transport": "zenoh",
        },
        "scene": {"start_azimuth_deg": START, "goal_azimuth_deg": GOAL, "tolerance_deg": 2.0},
        "scenes": {"free": dimos_scene(app, False), "busy": dimos_scene(app, True)},
    }
    oracle = {"dimos": version("dimos")}

    with app.Session(box_azimuth_deg=START) as session:
        # The cost of the path itself: `look` does no physics, so its round trip is transport and RPC.
        client = agent_module.Client(session.send)
        for _ in range(100):
            client.call("look")
        trips = [t[2] for t in client.timings]
        skill_times = [t[3] for t in client.timings]
        out["look_latency"] = {
            "calls": len(trips), "round_trip_median_ms": round(statistics.median(trips), 2),
            "round_trip_p95_ms": round(percentile(trips, 0.95), 2), "skill_median_ms": round(statistics.median(skill_times), 2),
        }
        lists = [client._request("tools/list")[1] for _ in range(30)]
        out["tools_list_median_ms"] = round(statistics.median(lists), 2)

        # The facts that the offline tests compare our model with.
        oracle["initialize"] = session.send({"jsonrpc": "2.0", "id": 7, "method": "initialize"})
        listed = session.send({"jsonrpc": "2.0", "id": 8, "method": "tools/list"})["result"]["tools"]
        oracle["all_tool_names"] = sorted(tool["name"] for tool in listed)
        oracle["tools"] = sorted((tool for tool in listed if tool["name"] in SHARED_TOOLS), key=lambda tool: tool["name"])
        oracle["unknown_tool"] = session.send({"jsonrpc": "2.0", "id": 9, "method": "tools/call", "params": {"name": "fly", "arguments": {}}})
        oracle["unknown_method"] = session.send({"jsonrpc": "2.0", "id": 10, "method": "resources/list"})
        sequence = []
        for name, arguments in (("start_sweep", {}), ("pick", {}), ("home", {}), ("start_sweep", {}), ("stop_sweep", {}),
                                ("place", {"azimuth_deg": 10.0}), ("stop_sweep", {})):
            text = call(session.send, name, **arguments)["content"][0]["text"]
            sequence.append({"tool": name, "arguments": arguments, "refused": text.startswith("Cannot start"),
                             "text": text if text.startswith("Cannot start") else None})
            time.sleep(0.3)  # the release of a background tool travels on a stream
        oracle["lock_sequence"] = sequence

        # The hold of a background tool ends when a frame arrives on a stream, not when
        # stop_sweep returns. How often does DimOS still refuse a movement right after the stop?
        refused = 0
        for _ in range(20):
            call(session.send, "start_sweep")
            call(session.send, "stop_sweep")
            refused += call(session.send, "home")["content"][0]["text"].startswith("Cannot start")
            time.sleep(0.2)
        out["release_after_stop"] = {"trials": 20, "refused": refused}

    with app.Session(box_azimuth_deg=START, fixture=app.FIXTURE) as session:
        call(session.send, "start_sweep")
        time.sleep(0.5)
        start = time.perf_counter()
        history = session.ask(QUESTION)
        turn_s = time.perf_counter() - start
        seen = call(session.send, "look")["structuredContent"]["metadata"]
        rows = []
        for message in history:
            kind = type(message).__name__
            calls = [c["name"] for c in getattr(message, "tool_calls", None) or []]
            text = message.content if isinstance(message.content, str) else json.dumps(message.content)
            rows.append({"type": kind, "tool_calls": calls, "content": text[:160]})
        out["replayed_model_agent"] = {
            "question": QUESTION, "fixture": "fixtures/move_box.json", "turn_s": round(turn_s, 3),
            "messages": len(history), "tool_calls": [name for row in rows for name in row["tool_calls"]],
            "refusals": sum(1 for row in rows if row["type"] == "ToolMessage" and "Cannot start" in row["content"]),
            "final_azimuth_deg": seen["box_azimuth_deg"], "final_error_deg": round(seen["box_azimuth_deg"] - GOAL, 2),
            "holding": seen["holding"], "sweeping": seen["sweeping"], "history": rows,
        }
    return out, oracle


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dimos", action="store_true", help="run the real DimOS (needs its environment)")
    arguments = parser.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if arguments.dimos:
        out, oracle = run_dimos()
        (RESULTS / "dimos.json").write_text(json.dumps(out, indent=1) + "\n")
        (RESULTS / "upstream_oracle.json").write_text(json.dumps(oracle, indent=1) + "\n")
        for name, scene in out["scenes"].items():
            print(f"dimos {name:5s} success={scene['success']} steps={scene['steps']} refusals={scene['refusals']} "
                  f"error={scene['final_error_deg']} deg build={scene['build_s']} s wall={scene['wall_s']} s")
        print("look round trip", out["look_latency"], "| replayed model:", out["replayed_model_agent"]["tool_calls"])
    else:
        out = run_model()
        (RESULTS / "model.json").write_text(json.dumps(out, indent=1) + "\n")
        for name, scene in out["scenes"].items():
            print(f"model {name:13s} success={scene['success']} steps={scene['steps']} refusals={scene['refusals']} "
                  f"error={scene['final_error_deg']} deg reason={scene['reason']}")
        print("grid", {k: v for k, v in out["grid"].items() if k != "rows"}, "| open loop", out["open_loop_place"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
