"""The first stage of a RUA job, built again in Python: the structural compiler.

An agent sends a job: an ordered list of steps, each step a map from arm name to command.
The RUA server handles a job in two stages.

  Stage 1, compile: checks the structure of the job against the arm description.
                    It reads no robot state and moves nothing.
  Stage 2, run:     prepares each step against the live joint state, then admits it.

This module rebuilds stage 1 only. The tests compare each decision with the answer of the
real server (`POST /jobs/compile`). Stage 2 needs the planner, the guards and the motor
loop of the server: this module does not rebuild them.

Source: third_party/rua/server-core/src/compiler.rs (line numbers stand at each rule).
Units: radians, rad/s, seconds, meters. Gripper opening: 0 is closed, 1 is open.

Not rebuilt: the check of a pose orientation (compiler.rs:253) and the reuse cache
(compiler.rs:106-141).
"""

import hashlib
import json
import math
from decimal import Decimal

MAX_STEPS = 1024  # compiler.rs:33


class Malformed(ValueError):
    """The input is no job at all. The server answers with an HTTP error, not a diagnostic."""


class Rejected(Exception):
    """A structural fault at a known place of the job."""

    def __init__(self, detail, step=None, arm=None):
        super().__init__(detail)
        self.diagnostic = {"step": step, "arm": arm, "detail": detail}


def joints_move(joints, at_seconds=None, waypoints=(), gripper_opening=None, max_joint_speed=None):
    """A move command with a joint goal, in the wire form of the server."""
    command = {"goal": {"kind": "joints", "joints": list(joints)}}
    if waypoints:
        command["waypoints"] = [dict(w) for w in waypoints]
    if at_seconds is not None:
        command["at_seconds"] = at_seconds
    if gripper_opening is not None:
        command["gripper_opening"] = gripper_opening
    if max_joint_speed is not None:
        command["max_joint_speed"] = max_joint_speed
    return command


def job(*steps):
    """A job from steps. Each step is a map from arm name to command."""
    return {"steps": [{"arms": dict(step)} for step in steps]}


# ---------------------------------------------------------------- the command kinds


def classify(command):
    """The kind of one arm command: rehome, joint_stream, move or gripper.

    The server tries the four shapes in this order and takes the first that fits
    (third_party/rua/contracts/src/job.rs:46-94). A shape with an unknown key fits nothing.
    """
    if not isinstance(command, dict):
        raise Malformed("an arm command must be an object")
    keys = set(command)
    if keys == {"kind"} and command["kind"] == "rehome":
        return "rehome"
    if command.get("kind") == "joint_stream" and "joints" in keys:
        if keys <= {"kind", "joints", "gripper_opening", "max_joint_speed"}:
            return "joint_stream"
    move_keys = {"goal", "waypoints", "at_seconds", "gripper_opening", "max_joint_speed",
                 "max_joint_acceleration", "max_joint_jerk"}
    if "goal" in keys and keys <= move_keys:
        return "move"
    if "gripper_opening" in keys and keys <= {"gripper_opening", "max_joint_speed"}:
        if _is_number(command["gripper_opening"]):
            return "gripper"
    raise Malformed(f"no command shape fits the keys {sorted(keys)}")


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _positive(value):
    return math.isfinite(value) and value > 0.0


def _speed(value):
    if value is not None and not _positive(value):
        raise ValueError("A joint speed must be positive and finite")  # compiler.rs:313
    return None if value is None else float(value)


def _opening(value):
    if not (math.isfinite(value) and 0.0 <= value <= 1.0):
        raise ValueError("A gripper opening must be finite and between 0 and 1")  # compiler.rs:317
    return float(value)


def _goal(goal):
    """Splits a goal of the source into the compiled goal and its own speed."""
    kind = goal.get("kind") if isinstance(goal, dict) else None
    if kind == "joints":
        return {"kind": "joints", "joints": [float(v) for v in goal["joints"]]}, goal.get("max_joint_speed")
    if kind == "pose":
        compiled = {"kind": "pose", "position": [float(v) for v in goal["position"]],
                    "orientation": goal["orientation"]}
        return compiled, goal.get("max_joint_speed")
    raise Malformed(f"unknown goal kind: {kind!r}")


def _timing(waypoints, goal_seconds):
    """Turns arrival times into one lower bound for each section. compiler.rs:388-421."""
    previous = None
    sections = []
    for arrival in [w.get("at_seconds") for w in waypoints] + [goal_seconds]:
        if (arrival is None) != (goal_seconds is None):
            raise ValueError("Set at_seconds on every waypoint and the goal, or omit all times")
        if arrival is None:
            sections.append(None)
            continue
        if not math.isfinite(arrival) or arrival < 0.0:
            raise ValueError("at_seconds must be finite and non-negative")
        if previous is not None and arrival <= previous:
            raise ValueError("at_seconds must strictly increase from waypoint to goal")
        sections.append(float(arrival) - (previous or 0.0))
        previous = float(arrival)
    return sections


def compile_command(command):
    """One source command as a compiled command. compiler.rs:308-386."""
    kind = classify(command)
    if kind == "rehome":
        return {"kind": "rehome"}
    if kind == "joint_stream":
        return {"kind": "joint_stream", "joints": [float(v) for v in command["joints"]],
                "gripper_opening": command.get("gripper_opening"),
                "max_joint_speed": command.get("max_joint_speed")}
    if kind == "gripper":
        speed = _speed(command.get("max_joint_speed"))
        return {"kind": "gripper", "opening": _opening(command["gripper_opening"]), "max_joint_speed": speed}
    waypoints = command.get("waypoints") or []
    sections = _timing(waypoints, command.get("at_seconds"))
    goal, goal_speed = _goal(command["goal"])
    own_speed = command.get("max_joint_speed")
    speed = _speed(own_speed if own_speed is not None else goal_speed)
    for key, name in (("max_joint_acceleration", "acceleration"), ("max_joint_jerk", "jerk")):
        if command.get(key) is not None and not _positive(command[key]):
            raise ValueError(f"A joint {name} must be positive and finite")  # compiler.rs:359-364
    compiled_waypoints = []
    for waypoint, seconds in zip(waypoints, sections):
        at, _ = _goal(waypoint["at"])
        entry = {"at": at}
        if seconds is not None:
            entry["minimum_duration_seconds"] = seconds
        if waypoint.get("gripper_opening") is not None:
            entry["gripper_opening"] = waypoint["gripper_opening"]
        compiled_waypoints.append(entry)
    compiled = {"kind": "move", "goal": goal, "waypoints": compiled_waypoints}
    if sections[-1] is not None:
        compiled["minimum_duration_seconds"] = sections[-1]
    opening = command.get("gripper_opening")
    compiled["gripper_opening"] = None if opening is None else _opening(opening)
    compiled["max_joint_speed"] = speed
    for key in ("max_joint_acceleration", "max_joint_jerk"):
        if command.get(key) is not None:
            compiled[key] = float(command[key])
    return compiled


def check_support(compiled, target):
    """Is the compiled command possible for this arm? compiler.rs:211-306."""
    kind = compiled["kind"]
    joints_ok = lambda joints: len(joints) == target["joint_count"] and all(math.isfinite(v) for v in joints)
    if kind == "move":
        for goal in [w["at"] for w in compiled["waypoints"]] + [compiled["goal"]]:
            if goal["kind"] == "joints":
                if not target["supports_joints"]:
                    raise ValueError("This arm does not support joint movements")
                if not joints_ok(goal["joints"]):
                    raise ValueError("Joint targets must be finite and match the configured joint count")
            else:
                if not target["supports_pose"]:
                    raise ValueError("This arm does not support pose movements")
                if not all(math.isfinite(v) for v in goal["position"]):
                    raise ValueError("Pose positions must be finite")
        with_gripper = compiled["gripper_opening"] is not None or any(
            w.get("gripper_opening") is not None for w in compiled["waypoints"])
        if with_gripper and not target["has_gripper"]:
            raise ValueError("This arm has no gripper")
    elif kind == "gripper" and not target["has_gripper"]:
        raise ValueError("This arm has no gripper")
    elif kind == "rehome" and not target["supports_joints"]:
        raise ValueError("Returning home requires a planned joint move")
    elif kind == "joint_stream":
        if not target["supports_joints"]:
            raise ValueError("This arm does not support joint streaming")
        if not joints_ok(compiled["joints"]):
            raise ValueError("Joint targets must be finite and match the configured joint count")
        if compiled["gripper_opening"] is not None and not target["has_gripper"]:
            raise ValueError("This arm has no gripper")


def check_step_shape(index, arms, step_count):
    """Rules for one step as a whole. compiler.rs:167-209."""
    if not arms:
        raise Rejected("An job step must contain at least one arm", step=index)
    kinds = {arm: classify(command) for arm, command in arms.items()}
    if len(arms) != 1 or step_count != 1:
        for arm in sorted(arms):
            if kinds[arm] == "joint_stream":
                raise Rejected("Joint streaming requires a one-step, single-arm job", index, arm)
    if len(arms) > 1:
        for arm in sorted(arms):
            if kinds[arm] == "move" and arms[arm].get("at_seconds") is not None:
                raise Rejected("Timing requires a step with one planned arm", index, arm)


# ---------------------------------------------------------------- the identity of a command


def rust_float(value):
    """A float as the JSON writer of the server prints it (shortest digits, Ryu layout)."""
    value = float(value)
    if value == 0.0:
        return "-0.0" if math.copysign(1.0, value) < 0 else "0.0"
    sign, digits, exponent = Decimal(repr(abs(value))).as_tuple()
    digits = list(digits)
    while len(digits) > 1 and digits[-1] == 0:
        digits.pop()
        exponent += 1
    text = "".join(map(str, digits))
    point = len(text) + exponent  # the value is 0.<text> times 10 to the power `point`
    if exponent >= 0 and point <= 16:
        body = text + "0" * exponent + ".0"
    elif 0 < point <= 16:
        body = text[:point] + "." + text[point:]
    elif -5 < point <= 0:
        body = "0." + "0" * (-point) + text
    elif len(text) == 1:
        body = f"{text}e{point - 1}"
    else:
        body = f"{text[0]}.{text[1:]}e{point - 1}"
    return ("-" if value < 0 else "") + body


def _number(value):
    return "null" if value is None else rust_float(value)


def _floats(values):
    return "[" + ",".join(rust_float(v) for v in values) + "]"


def _source_goal(goal, with_speed):
    if goal["kind"] != "joints":
        raise NotImplementedError("the identity of a pose goal is not rebuilt")
    text = '{"kind":"joints","joints":' + _floats(goal["joints"])
    if with_speed:
        text += ',"max_joint_speed":' + _number(goal.get("max_joint_speed"))
    return text + "}"


def source_text(command):
    """One source command as the server writes it back: fixed key order, defaults filled in."""
    kind = classify(command)
    if kind == "rehome":
        return '{"kind":"rehome"}'
    if kind == "gripper":
        return ('{"gripper_opening":' + rust_float(command["gripper_opening"])
                + ',"max_joint_speed":' + _number(command.get("max_joint_speed")) + "}")
    if kind == "joint_stream":
        return ('{"kind":"joint_stream","joints":' + _floats(command["joints"])
                + ',"gripper_opening":' + _number(command.get("gripper_opening"))
                + ',"max_joint_speed":' + _number(command.get("max_joint_speed")) + "}")
    parts = ['"goal":' + _source_goal(command["goal"], True)]
    waypoints = []
    for waypoint in command.get("waypoints") or []:
        entry = '{"at":' + _source_goal(waypoint["at"], False)
        if waypoint.get("at_seconds") is not None:
            entry += ',"at_seconds":' + rust_float(waypoint["at_seconds"])
        if waypoint.get("gripper_opening") is not None:
            entry += ',"gripper_opening":' + rust_float(waypoint["gripper_opening"])
        waypoints.append(entry + "}")
    parts.append('"waypoints":[' + ",".join(waypoints) + "]")
    if command.get("at_seconds") is not None:
        parts.append('"at_seconds":' + rust_float(command["at_seconds"]))
    parts.append('"gripper_opening":' + _number(command.get("gripper_opening")))
    parts.append('"max_joint_speed":' + _number(command.get("max_joint_speed")))
    for key in ("max_joint_acceleration", "max_joint_jerk"):
        if command.get(key) is not None:
            parts.append(f'"{key}":' + rust_float(command[key]))
    return "{" + ",".join(parts) + "}"


def source_operation_id(step_index, arm, command):
    """The name of one command: SHA-256 over (step index, arm, command). compiler.rs:128-130.

    The name stays the same while the step, the arm and the command stay the same. The
    server uses it to see which commands of a revised job are old and which are new.
    """
    text = f"[{step_index},{json.dumps(arm, ensure_ascii=False)},{source_text(command)}]"
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------- the compiler


def compile_job(request, targets):
    """Stage 1. Returns {"kind": "compiled", ...} or {"kind": "rejected", "diagnostics": [...]}.

    request  the job: {"steps": [{"arms": {arm: command}}, ...]}
    targets  for each arm name: joint_count, supports_joints, supports_pose, has_gripper
    """
    try:
        steps = request["steps"]
        if len(steps) > MAX_STEPS:
            raise Rejected(f"A job may contain at most {MAX_STEPS} steps")
        if not steps:
            raise Rejected("An job must contain at least one step")
        compiled_steps = []
        for index, step in enumerate(steps):
            arms = step["arms"]
            check_step_shape(index, arms, len(steps))
            compiled_step = {}
            for arm in sorted(arms):  # the server keeps the arms of a step in name order
                if arm not in targets:
                    raise Rejected("Unknown arm", index, arm)
                try:
                    compiled = compile_command(arms[arm])
                    check_support(compiled, targets[arm])
                except ValueError as fault:
                    if isinstance(fault, Malformed):
                        raise
                    raise Rejected(str(fault), index, arm) from None
                try:
                    name = source_operation_id(index, arm, arms[arm])
                except NotImplementedError:
                    name = None
                compiled_step[arm] = {"source_operation_id": name, "action": compiled}
            compiled_steps.append(compiled_step)
    except Rejected as fault:
        return {"kind": "rejected", "diagnostics": [fault.diagnostic]}
    arms = sorted({arm for step in compiled_steps for arm in step})
    return {"kind": "compiled", "steps": compiled_steps, "arms": arms}


def describe(diagnostic):
    """A diagnostic as one line, in the words of the server (contracts/src/job.rs:295-305)."""
    if diagnostic["step"] is None:
        return diagnostic["detail"]
    place = f"Step {diagnostic['step'] + 1}"
    if diagnostic["arm"] is not None:
        place += f", arm {diagnostic['arm']}"
    return f"{place}: {diagnostic['detail']}"
