"""Runs the real RUA server against our MuJoCo SO-101 and records what it does.

Run from the repository root, after the source build (see README.md, Prerequisites):

    export RUA_SERVER=$IMV_DATA/rua/target/debug/hebbian-rua-server
    export RUA_CLI=$IMV_DATA/rua/target/debug/hebbian-rua
    pixi run --frozen -e pora python -m integrations.rua.demo --host node-test

It writes results/compile_oracle.json, results/session.json and figures/01_session.png.
Every number in README.md comes from these two files.

The scenes, in order:
  compile     A set of jobs goes to the compiler of the server and to our rebuild (jobs.py).
  kinematics  The tool point of the server model against the tool point of our model.
  timing      One move with an arrival time; the plant log gives the true duration.
  two_stage   A job that compiles, fails in preparation, and passes after one repair.
  start_pose  The same low targets, previewed from three start poses.
  table       The scripted agent asks for points below the table and repairs them.
  blind       The same low point without a preview.
  fence       A job with a wrong arm revision.
  lease       A second client moves while a first client holds the control lease.
  power       Power off: the plant gets no torque and the arm falls.
"""

import argparse
import json
import platform
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

from . import agent, jobs, plant
from .session import UPSTREAM, Session

HERE = Path(__file__).resolve().parent
ARM = "arm"
Q = [0.1, -0.5, 0.5, 0.2, 0.0]  # rad, a harmless joint goal
WAY = {"kind": "joints", "joints": [0.05, -0.6, 0.6, 0.1, 0.0]}


def compile_cases():
    """Jobs in the wire form of the server (radians, seconds), with a name for each."""
    move, job = jobs.joints_move, jobs.job
    gripper = lambda opening, **more: {"gripper_opening": opening, **more}
    timed = lambda way_s, goal_s: move(Q, at_seconds=goal_s, waypoints=[
        {"at": WAY, **({} if way_s is None else {"at_seconds": way_s})}])
    return [
        ("joint move", job({ARM: move(Q)})),
        ("joint move, speed in the goal", job({ARM: {"goal": {"kind": "joints", "joints": Q, "max_joint_speed": 0.7}}})),
        ("joint move, speed of the move wins", job({ARM: {"goal": {"kind": "joints", "joints": Q, "max_joint_speed": 0.7}, "max_joint_speed": 0.3}})),
        ("joint move with gripper", job({ARM: move(Q, gripper_opening=0.3)})),
        ("joint move with caps", job({ARM: {**move(Q), "max_joint_acceleration": 2.0, "max_joint_jerk": 30.0}})),
        ("four joints for a five-joint arm", job({ARM: move(Q[:4])})),
        ("six joints for a five-joint arm", job({ARM: move(Q + [0.0])})),
        ("unknown arm", job({"left": move(Q)})),
        ("unknown arm before a known arm", job({"aa": move(Q), ARM: move(Q)})),
        ("unknown arm after a known arm", job({ARM: move(Q), "zz": move(Q)})),
        ("no steps", {"steps": []}),
        ("a step without arms", {"steps": [{"arms": {}}]}),
        ("gripper half open", job({ARM: gripper(0.5)})),
        ("gripper closed", job({ARM: gripper(0)})),
        ("gripper opening above 1", job({ARM: gripper(1.5)})),
        ("gripper opening below 0", job({ARM: gripper(-0.1)})),
        ("gripper with zero speed", job({ARM: gripper(0.5, max_joint_speed=0)})),
        ("move with zero speed", job({ARM: move(Q, max_joint_speed=0.0)})),
        ("goal with negative speed", job({ARM: {"goal": {"kind": "joints", "joints": Q, "max_joint_speed": -1.0}}})),
        ("zero acceleration cap", job({ARM: {**move(Q), "max_joint_acceleration": 0.0}})),
        ("negative jerk cap", job({ARM: {**move(Q), "max_joint_jerk": -2.0}})),
        ("move with gripper opening above 1", job({ARM: move(Q, gripper_opening=1.2)})),
        ("timed move with one waypoint", job({ARM: timed(1.0, 3.0)})),
        ("timed goal without waypoint", job({ARM: move(Q, at_seconds=2.5)})),
        ("goal time zero", job({ARM: move(Q, at_seconds=0.0)})),
        ("time on the goal only", job({ARM: timed(None, 3.0)})),
        ("time on the waypoint only", job({ARM: timed(1.0, None)})),
        ("times do not increase", job({ARM: timed(3.0, 3.0)})),
        ("negative time", job({ARM: timed(-0.5, 3.0)})),
        ("waypoint with four joints", job({ARM: move(Q, waypoints=[{"at": {"kind": "joints", "joints": Q[:4]}}])})),
        ("return home", job({ARM: {"kind": "rehome"}})),
        ("joint stream alone", job({ARM: {"kind": "joint_stream", "joints": Q}})),
        ("joint stream in a two-step job", job({ARM: {"kind": "joint_stream", "joints": Q}}, {ARM: move(Q)})),
        ("fault in the second step", job({ARM: move(Q)}, {ARM: gripper(2.0)})),
        ("three good steps", job({ARM: move(Q)}, {ARM: gripper(0.2)}, {ARM: move(WAY["joints"])})),
        ("unusual numbers", job({ARM: move([1e-5, 1e-7, 0.1 + 0.2, -1.2345678, 2], max_joint_speed=0.123456789)})),
        ("pose goal", job({ARM: {"goal": {"kind": "pose", "position": [0.2, 0.0, 0.1],
                                           "orientation": {"kind": "quaternion", "quaternion": [0.0, 1.0, 0.0, 0.0]}}}})),
        ("1025 steps", job(*[{ARM: gripper(0.5)}] * 1025)),
        ("unknown key in a command", job({ARM: {"goal": {"kind": "joints", "joints": Q}, "force": 3}})),
    ]


def server_view(status, answer):
    """The part of a compile answer that a rebuild can equal: no times, no random names."""
    if status != 200:
        return {"kind": "malformed", "status": status}
    if answer["kind"] == "rejected":
        return {"kind": "rejected", "diagnostics": answer["diagnostics"]}
    plan = answer["artifact"]["compiled"]
    return {"kind": "compiled", "steps": plan["steps"], "arms": plan["arms"]}


def our_view(job, targets):
    try:
        ours = jobs.compile_job(job, targets)
    except jobs.Malformed:
        return {"kind": "malformed"}
    return ours


def same_decision(server, ours):
    """Equal kind; equal diagnostics; equal compiled steps. A name that we do not build is skipped."""
    if server["kind"] != ours["kind"]:
        return False
    if server["kind"] == "malformed":
        return True
    if server["kind"] == "rejected":
        return server["diagnostics"] == ours["diagnostics"]
    if server["arms"] != ours["arms"] or len(server["steps"]) != len(ours["steps"]):
        return False
    for theirs, mine in zip(server["steps"], ours["steps"]):
        if set(theirs) != set(mine):
            return False
        for arm in theirs:
            if theirs[arm]["action"] != mine[arm]["action"]:
                return False
            name = mine[arm]["source_operation_id"]
            if name is not None and name != theirs[arm]["source_operation_id"]:
                return False
    return True


def scene_compile(rua):
    _, first = rua.post("/jobs/compile", jobs.job({ARM: jobs.joints_move(Q)}))
    artifact = first["artifact"]
    targets = artifact["targets"]
    cases, names_compared = [], 0
    for name, job in compile_cases():
        status, answer = rua.post("/jobs/compile", job)
        server, ours = server_view(status, answer), our_view(job, targets)
        if ours["kind"] == "compiled":
            names_compared += sum(op["source_operation_id"] is not None for step in ours["steps"] for op in step.values())
        small = name != "1025 steps"
        cases.append({"name": name, "job": job if small else {"steps": "1025 equal gripper steps"},
                      "server": server if small or server["kind"] != "compiled" else {"kind": "compiled"},
                      "equal": same_decision(server, ours)})
    kinds = [c["server"]["kind"] for c in cases]
    return {
        "schema_version": artifact["schema_version"], "compiler_version": artifact["compiler_version"],
        "targets": targets, "cases": cases,
        "summary": {"cases": len(cases), "equal": sum(c["equal"] for c in cases),
                    "compiled": kinds.count("compiled"), "rejected": kinds.count("rejected"),
                    "malformed": kinds.count("malformed"), "operation_names_compared": names_compared},
    }


def scene_kinematics(rua):
    """The same joints, two models: the URDF of the server and the MJCF of MuJoCo Menagerie."""
    rows = []
    for degrees in ([0, -57, 57, 29, 0], [20, -40, 40, 10, 0], [-30, -20, 60, -20, 40],
                    [45, 10, 20, 30, -60], [-60, -80, 80, 60, 90], [10, 30, -30, 40, 10]):
        code, _ = rua.cli("move-joints", ARM, "--joints-degrees", ",".join(map(str, degrees)))
        time.sleep(0.3)
        state = rua.state()
        server_tool = np.array(state["tool"]["position"])
        model = plant.MenagerieArm(start_pose=tuple(state["measured_joints"]))
        site = model.tool_position()
        rotation = model.data.site_xmat[model.site].reshape(3, 3)
        offset = rotation.T @ (server_tool - site)  # the difference, seen from the tool
        rows.append({"joints_degrees": degrees, "exit_code": code,
                     "server_tool_mm": (server_tool * 1e3).round(2).tolist(),
                     "mujoco_tool_mm": (site * 1e3).round(2).tolist(),
                     "distance_mm": float(np.linalg.norm(server_tool - site) * 1e3),
                     "offset_in_tool_frame_mm": (offset * 1e3).round(3).tolist()})
    offsets = np.array([row["offset_in_tool_frame_mm"] for row in rows])
    return {"rows": rows, "mean_offset_mm": offsets.mean(0).round(3).tolist(),
            "largest_deviation_from_mean_mm": float(np.abs(offsets - offsets.mean(0)).max())}


def motion_numbers(log, period):
    """Duration and peak joint speed of one command, from the plant log."""
    targets = np.array([row["target"] for row in log])
    positions = np.array([row["position"] for row in log])
    moving = np.flatnonzero(np.abs(np.diff(targets, axis=0)).max(1) > 1e-9)
    if moving.size == 0:
        return {"reference_seconds": 0.0, "peak_reference_speed_rad_s": 0.0, "peak_joint_speed_rad_s": 0.0}
    return {
        "reference_seconds": float((moving[-1] - moving[0] + 1) * period),
        "peak_reference_speed_rad_s": float(np.abs(np.diff(targets, axis=0)).max() / period),
        "peak_joint_speed_rad_s": float(np.abs(np.diff(positions, axis=0)).max() / period),
        "final_error_rad": float(np.abs(targets[-1] - positions[-1]).max()),
    }


def scene_timing(rua, period):
    rua.cli("move-joints", ARM, "--joints-degrees", "0,-57,57,29,0")
    out = {}
    for label, command in (
        ("speed cap 30 deg/s", {"goal": {"joints_degrees": [20, -40, 40, 10, 0]}, "max_joint_speed_degrees_per_second": 30}),
        ("arrival at 4 s", {"goal": {"joints_degrees": [0, -57, 57, 29, 0]}, "at_seconds": 4}),
        ("no cap, no time", {"goal": {"joints_degrees": [20, -40, 40, 10, 0]}}),
    ):
        mark = rua.mark()
        code, answer = rua.run_job({"steps": [{"arms": {ARM: command}}]}, label)
        log = rua.log_since(mark)
        record = agent.command_records(answer)[0]
        out[label] = {"exit_code": code, "outcome": record["completion"]["outcome"],
                      "detail": record["completion"].get("detail"),
                      "limits": record.get("effective_motion_limits"), **motion_numbers(log, period)}
        if label == "arrival at 4 s":
            out["_log"] = log
    return out


def scene_two_stage(rua):
    """Stage 1 accepts the job. Stage 2 looks at the live joints and asks for a stop."""
    rua.cli("move-joints", ARM, "--joints-degrees", "20,-40,40,10,0")
    native = jobs.job({ARM: jobs.joints_move(np.radians([10, -30, 30, 0, 0]).tolist(), waypoints=[
        {"at": {"kind": "joints", "joints": np.radians([5, -30, 30, 0, 0]).tolist()}}])})
    _, compiled = rua.post("/jobs/compile", native)
    model_job = {"steps": [{"arms": {ARM: {
        "waypoints": [{"at": {"joints_degrees": [5, -30, 30, 0, 0]}}],
        "goal": {"joints_degrees": [10, -30, 30, 0, 0]}}}}]}
    attempts = agent.run_with_repair(rua, ARM, model_job, "Pass the waypoint, then settle")
    return {"compile_kind": compiled["kind"], "attempts": attempts,
            "note": "The shoulder pan goes 20, 5, 10 degrees: it must turn back at the waypoint."}


def scene_start_pose(rua):
    """One grid of low targets, previewed from three start poses. Nothing moves in a preview."""
    out = []
    for start in ([10, -30, 30, 0, 0], [0, -57, 57, 29, 0], list(agent.TUCKED_DEGREES)):
        rua.cli("move-joints", ARM, "--joints-degrees", ",".join(map(str, start)))
        accepted, reasons = 0, {}
        for y in (-60, 0, 60):
            for z in (-30, -10, 10, 30, 50):
                _, preview = rua.cli("preview-pose", ARM, "--position-mm", f"220,{y},{z}")
                outcome = preview["outcome"]
                if outcome.get("within_tolerance"):
                    accepted += 1
                else:
                    kind = "table guard" if "table surface guard" in outcome["reason"] else (
                        "self-collision" if "Self-collision" in outcome["reason"] else "other")
                    reasons[kind] = reasons.get(kind, 0) + 1
        out.append({"start_joints_degrees": start, "previews": 15, "accepted": accepted, "refused_for": reasons})
    return {"targets": "x 220 mm; y -60, 0, 60 mm; z -30, -10, 10, 30, 50 mm", "starts": out}


def scene_table(rua):
    """Three points 30 mm below the table surface, and one point far outside the reach."""
    rua.cli("move-joints", ARM, "--joints-degrees", "10,-30,30,0,0")
    runs = []
    for position in ([220, -60, -30], [220, 0, -30], [220, 60, -30], [520, 0, 150]):
        mark = rua.mark()
        decisions = agent.reach(rua, ARM, position)
        log = rua.log_since(mark)
        lowest = float(min(row["tool"][2] for row in log) * 1e3) if log else None
        runs.append({"asked_mm": position, "previews": len(decisions), "decisions": decisions,
                     "lowest_plant_tool_point_mm": lowest})
    return {"runs": runs}


def scene_blind(rua):
    """The same low point without a preview: the job itself reports what the arm met."""
    rua.cli("move-joints", ARM, "--joints-degrees", "0,-57,57,29,0")
    _, preview = rua.cli("preview-pose", ARM, "--position-mm", "220,0,30")
    mark = rua.mark()
    code, answer = rua.run_job({"steps": [{"arms": {ARM: {
        "goal": {"position_mm": [220, 0, -30], "orientation": preview["outcome"]["pose"]["orientation"]},
        "max_joint_speed_degrees_per_second": 60}}}]}, "Go below the table without a preview")
    log = rua.log_since(mark)
    records = agent.command_records(answer)
    record = records[0] if records else {}
    return {"exit_code": code, "job": agent.job_outcome(answer), "failure": agent.job_failure(answer),
            "command_outcome": record.get("completion", {}).get("outcome"),
            "goal_status": record.get("goal_status"),
            "path_limited": record.get("path_limited"),
            "achieved_mm": record.get("achieved", {}).get("position_mm"),
            "lowest_plant_tool_point_mm": float(min(row["tool"][2] for row in log) * 1e3) if log else None,
            "_log": log}


def scene_fence(rua):
    rua.cli("move-joints", ARM, "--joints-degrees", "0,-57,57,29,0")
    revision = rua.state()["revision"]
    job = {"steps": [{"arms": {ARM: {"goal": {"joints_degrees": [20, -40, 40, 10, 0]}}}}]}
    out = {"revision_in_state": revision}
    for label, sent in (("wrong revision", revision + 1), ("right revision", revision)):
        mark = rua.mark()
        code, answer = rua.run_job(job, label, "--expected-revision", f"{ARM}={sent}")
        log = rua.log_since(mark)
        targets = np.array([row["target"] for row in log]) if log else np.zeros((1, 5))
        out[label] = {"sent": sent, "exit_code": code, "job": agent.job_outcome(answer),
                      "failure": agent.job_failure(answer),
                      "target_travel_rad": float(np.abs(targets - targets[0]).max())}
    return out


def scene_lease(rua):
    rua.cli("move-joints", ARM, "--joints-degrees", "0,-57,57,29,0")
    first = {}

    def slow_sweep():
        first["result"] = rua.run_job({"steps": [{"arms": {ARM: {
            "goal": {"joints_degrees": [60, -57, 57, 29, 0]}, "max_joint_speed_degrees_per_second": 6}}}]},
            "Slow sweep")

    thread = threading.Thread(target=slow_sweep)
    thread.start()
    time.sleep(2.0)
    lease = rua.get("/state")["lease"]
    code_move, answer_move = rua.cli("move-joints", ARM, "--joints-degrees", "0,-40,40,10,0")
    code_stop, answer_stop = rua.cli("stop", ARM)
    thread.join()
    code_first, answer_first = first["result"]
    return {
        "lease_while_first_runs": {key: lease[key] for key in ("holder", "label", "on_interruption")},
        "second_client_move": {"exit_code": code_move, "error_kind": answer_move["error"]["kind"]},
        "stop_from_second_client": {"exit_code": code_stop, "outcome": answer_stop["completion"]["outcome"]},
        "first_client_job": {"exit_code": code_first, "job": agent.job_outcome(answer_first),
                             "failure": agent.job_failure(answer_first),
                             "command_outcome": agent.command_records(answer_first)[0]["completion"]["outcome"]},
    }


def scene_power(rua):
    rua.cli("move-joints", ARM, "--joints-degrees", "20,-40,40,10,0")
    mark = rua.mark()
    before = float(rua.arm.tool_position()[2] * 1e3)
    code, _ = rua.cli("disable", ARM)
    time.sleep(2.5)
    log = rua.log_since(mark)
    return {"exit_code": code, "mode_after": rua.state()["mode"], "tool_height_before_mm": before,
            "tool_height_after_mm": float(rua.arm.tool_position()[2] * 1e3),
            "unpowered_steps": sum(not row["powered"] for row in log), "_log": log}


def figure(session, path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3})
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.6))

    log = session["timing"]["_log"]
    t = np.array([row["t"] for row in log]) - log[0]["t"]
    targets, positions = np.array([r["target"] for r in log]), np.array([r["position"] for r in log])
    for joint, name in enumerate(plant.ARM_JOINTS[:4]):
        line, = axes[0].plot(t, np.degrees(positions[:, joint]), lw=1.4, label=name)
        axes[0].plot(t, np.degrees(targets[:, joint]), lw=0.9, ls="--", color=line.get_color())
    axes[0].axvline(4.0, color="k", lw=0.8, ls=":")
    axes[0].set_title("Move with arrival time 4 s\nsolid: joint of the plant, dashed: target of the server")
    axes[0].set_xlabel("simulated time (s)")
    axes[0].set_ylabel("joint angle (deg)")
    axes[0].set_ylim(top=axes[0].get_ylim()[1] + 28)
    axes[0].legend(fontsize=7, ncol=2, loc="upper center")

    log = session["blind"]["_log"]
    t = np.array([row["t"] for row in log]) - log[0]["t"]
    axes[1].plot(t, [row["tool"][2] * 1e3 for row in log], lw=1.4, color="tab:red")
    axes[1].axhline(0.0, color="k", lw=0.8)
    axes[1].set_title("Goal 30 mm below the table, no preview\nheight of the tool point of the plant")
    axes[1].set_xlabel("simulated time (s)")
    axes[1].set_ylabel("height above the table (mm)")

    log = session["power"]["_log"]
    t = np.array([row["t"] for row in log]) - log[0]["t"]
    powered = np.array([row["powered"] for row in log])
    axes[2].plot(t, [row["tool"][2] * 1e3 for row in log], lw=1.4, color="tab:blue")
    if (~powered).any():
        axes[2].axvspan(t[~powered][0], t[-1], color="gray", alpha=0.2, label="no power")
    axes[2].set_title("Power off\nheight of the tool point of the plant")
    axes[2].set_xlabel("simulated time (s)")
    axes[2].set_ylabel("height above the table (mm)")
    axes[2].legend(fontsize=7)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def without_logs(value):
    if isinstance(value, dict):
        return {key: without_logs(item) for key, item in value.items() if key != "_log"}
    if isinstance(value, list):
        return [without_logs(item) for item in value]
    return value


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", required=True, help="label for the machine, for example a pseudonym")
    parser.add_argument("--work-directory", help="a short path for the plant socket; default: a new temporary folder")
    parser.add_argument("--out", default=str(HERE), help="folder that gets results/ and figures/")
    args = parser.parse_args(argv)
    out = Path(args.out)

    commit = subprocess.run(["git", "-C", str(UPSTREAM), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    started = time.time()
    with Session(work_directory=args.work_directory) as rua:
        version = subprocess.run([str(rua.client_binary), "--version"], capture_output=True, text=True).stdout.strip()
        period = 1.0 / rua.arm_config["frequency_hertz"]
        compiled = scene_compile(rua)
        at_rest = rua.state()
        code, _ = rua.cli("enable", ARM)
        session = {"mode_before_enable": at_rest["mode"],
                   "rest_joints_rad": [round(v, 4) for v in at_rest["measured_joints"]],
                   "enable_exit_code": code, "mode_after_enable": rua.state()["mode"]}
        for name, scene in (("kinematics", scene_kinematics), ("timing", lambda r: scene_timing(r, period)),
                            ("two_stage", scene_two_stage), ("start_pose", scene_start_pose),
                            ("table", scene_table), ("blind", scene_blind),
                            ("fence", scene_fence), ("lease", scene_lease), ("power", scene_power)):
            session[name] = scene(rua)
            print(f"scene {name}: done")
        plant_steps = len(rua.arm.log)
        simulated = rua.arm.seconds
    wall = time.time() - started

    meta = {"host": args.host, "upstream_commit": commit, "upstream_client": version,
            "python": platform.python_version(), "control_period_s": period,
            "physics_timestep_s": 0.005, "model": "third_party/mujoco_menagerie/robotstudio_so101/scene.xml"}
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "results/compile_oracle.json").write_text(json.dumps({"meta": meta, **compiled}, indent=1))
    figure(session, out / "figures/01_session.png")
    session["run"] = {"plant_steps": plant_steps, "simulated_seconds": round(simulated, 2), "wall_seconds": round(wall, 1)}
    (out / "results/session.json").write_text(json.dumps({"meta": meta, **without_logs(session)}, indent=1))

    summary = compiled["summary"]
    print(f"compile: {summary['equal']} of {summary['cases']} decisions equal the server")
    print(f"kinematics: largest deviation {session['kinematics']['largest_deviation_from_mean_mm']:.3f} mm")
    print(f"plant: {plant_steps} steps, {simulated:.1f} s simulated, {wall:.1f} s wall")
    return 0 if summary["equal"] == summary["cases"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
