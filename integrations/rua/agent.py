"""A scripted robot-use agent: fixed rules stand in for the language model.

A robot-use agent works in a loop: observe, propose a job, read the typed outcome, decide
the next job. In the upstream agent example (examples/python/agent_quickstart.py) a language
model reads the outcome and decides. No language model runs here. Four fixed rules read the same outcomes:

  Rule 1  The preview names the table guard         -> raise the target.
  Rule 2  The preview says "beyond the arm's reach" -> pull the target toward the base.
  Rule 3  The preview names a self-collision         -> tuck the arm, then ask again.
  Rule 4  The run stops in preparation and lists waypoints that need a stop
          -> end a step at each listed waypoint.

Rules 1 to 3 match words of the server text, as a model reads them. Rule 4 uses the
typed field `stop_required_waypoint_indices`. The rules are ours. The outcomes, the
previews and the texts come from the upstream server.

Rules 1 and 2 change the target, rule 3 changes the pose that the arm starts from, and
rule 4 changes the structure of the job.

All values here are in model units: millimeters and degrees (third_party/rua/docs/model-output.md).
"""

RAISE_MM = 20.0
PULL_FACTOR = 0.9
TUCKED_DEGREES = (0, -90, 80, 60, 0)  # a folded pose with free space below the tool


def repair_target(position_mm, reason):
    """Rules 1 and 2. Returns (new target, rule name) or (None, None) when no rule fits."""
    x, y, z = position_mm
    if "table surface guard" in reason:
        return [x, y, z + RAISE_MM], "raise the target"
    if "beyond the arm's reach" in reason:
        return [x * PULL_FACTOR, y * PULL_FACTOR, z], "pull the target toward the base"
    return None, None


def reach(rua, arm, position_mm, speed_deg_s=60.0, max_previews=8):
    """Brings the tool to a position, or to a position near it that the preview accepts.

    Each cycle asks the server for a preview. Nothing moves in a preview. A preview
    outside the tolerance goes to the rules, which move the target in fixed steps. The
    first preview inside the tolerance becomes a one-step job. Returns the list of decisions.
    """
    decisions = []
    tucked = False
    target = [float(v) for v in position_mm]
    for _ in range(max_previews):
        _, preview = rua.cli("preview-pose", arm, "--position-mm", ",".join(f"{v:.1f}" for v in target))
        outcome = preview["outcome"]
        entry = {"asked_mm": list(target), "within_tolerance": outcome.get("within_tolerance", False),
                 "reason": outcome.get("reason")}
        if entry["within_tolerance"]:
            pose = outcome["pose"]
            job = {"steps": [{"arms": {arm: {
                "goal": {"position_mm": target, "orientation": pose["orientation"]},
                "max_joint_speed_degrees_per_second": speed_deg_s}}}]}
            code, answer = rua.run_job(job, "Reach the previewed pose")
            entry.update(decision="run the job", exit_code=code, outcome=job_outcome(answer),
                         achieved_mm=achieved_position(answer))
            decisions.append(entry)
            return decisions
        reason = entry["reason"] or ""
        if "Self-collision" in reason and not tucked:
            code, _ = rua.cli("move-joints", arm, "--joints-degrees", ",".join(map(str, TUCKED_DEGREES)))
            tucked = True
            entry.update(decision="tuck the arm, then ask again", tuck_exit_code=code)
            decisions.append(entry)
            continue
        repaired, rule = repair_target(target, reason)
        entry["decision"] = rule or "give up"
        decisions.append(entry)
        if repaired is None:
            break
        target = repaired
    return decisions


def split_at_stops(step, arm, indices):
    """Rule 4. One continuous move becomes several steps that end at the listed waypoints."""
    command = step["arms"][arm]
    waypoints = command.get("waypoints", [])
    timed = command.get("at_seconds") is not None
    steps, pending, started = [], [], 0.0
    points = [(w["at"], w.get("at_seconds")) for w in waypoints] + [(command["goal"], command.get("at_seconds"))]
    for index, (goal, arrival) in enumerate(points):
        last = index == len(points) - 1
        if last or index in indices:
            move = {"goal": goal}
            if pending:
                move["waypoints"] = pending
            if timed:
                move["at_seconds"] = arrival - started
                started = arrival
            for key in ("max_joint_speed_degrees_per_second",):
                if key in command:
                    move[key] = command[key]
            steps.append({"arms": {arm: move}})
            pending = []
        else:
            waypoint = {"at": goal}
            if timed:
                waypoint["at_seconds"] = arrival - started
            pending.append(waypoint)
    return steps


def run_with_repair(rua, arm, job, purpose):
    """Runs a job. When preparation asks for stops at waypoints, splits the step and runs again."""
    attempts = []
    for _ in range(3):
        code, answer = rua.run_job(job, purpose)
        failure = job_failure(answer)
        attempts.append({"steps": len(job["steps"]), "exit_code": code, "outcome": job_outcome(answer),
                         "failure": failure})
        indices = (failure or {}).get("stop_required_waypoint_indices")
        if code == 0 or not indices or failure.get("stage") != "preparation":
            break
        at = failure["step"]
        job = {"steps": job["steps"][:at] + split_at_stops(job["steps"][at], arm, indices) + job["steps"][at + 1:]}
        attempts[-1]["decision"] = f"end a step at waypoints {indices}"
    return attempts


# ---------------------------------------------------------------- reading an answer


def job_record(answer):
    """The job record inside an answer of the client: at the top, or inside the error."""
    if not isinstance(answer, dict):
        return None
    if "error" in answer:
        return answer["error"].get("record")
    return answer


def job_outcome(answer):
    """completed, stopped, or the error kind for an answer without a job record."""
    record = job_record(answer)
    if isinstance(record, dict) and "phase" in record:
        return record["phase"]["state"]
    if isinstance(answer, dict) and "error" in answer:
        return answer["error"].get("kind")
    return None


def job_failure(answer):
    """The typed failure of a stopped job: stage, step and detail; preparation and admission also give a reason."""
    record = job_record(answer)
    if isinstance(record, dict) and "phase" in record:
        return record["phase"].get("failure")
    return None


def command_records(answer):
    """The command records of the finished steps of a job, in order."""
    record = job_record(answer)
    if not isinstance(record, dict):
        return []
    return [entry["record"] for step in record.get("steps", []) for entry in step]


def achieved_position(answer):
    records = command_records(answer)
    if not records:
        return None
    return records[-1].get("achieved", {}).get("position_mm")
