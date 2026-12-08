"""Lesson 12, sim time over ROS 2: our reference solution.

Tasks in our words (sources: README.md of this folder):
  Ex 1   The simulator owns the clock: stamp each step from an integer step count, clamp the command like the
         Differential Controller node, turn it into wheel speeds, and move the robot on the exact arc.
  Ex 2   Lockstep: the controller acts on simulator steps, and the simulator waits for that answer.
  Ex 3   Record and replay: write and read an MCAP bag, then simulate again from the recorded commands.
  Extension A  Namespaces: topic names resolve under a namespace, frame ids need a prefix.
  Extension B  Named poses with request ids against relative jogs.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
The ROS imports sit inside the functions that need them, so `check.py show` can print this file in any environment.
"""

from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- Ex 1: the simulator owns the clock
def sim_stamp(step: int, dt_ns: int) -> tuple[int, int]:
    """Ex 1: the stamp (sec, nanosec) of simulator step `step`, from integers only."""
    return divmod(int(step) * int(dt_ns), 1_000_000_000)


def clamp_twist(v: float, w: float, v_max: float, w_max: float) -> tuple[float, float]:
    """Ex 1: limit the linear speed to [-v_max, v_max] and the turn rate to [-w_max, w_max]."""
    return max(-v_max, min(v_max, float(v))), max(-w_max, min(w_max, float(w)))


def wheel_speeds(v: float, w: float, track: float, radius: float) -> tuple[float, float]:
    """Ex 1: the wheel speeds (left, right) in rad/s of a differential drive with wheel distance `track`."""
    half = 0.5 * track * w
    return (v - half) / radius, (v + half) / radius


def step_pose(pose, v: float, w: float, dt: float) -> tuple[float, float, float]:
    """Ex 1: the pose after dt seconds at constant v and w, on the exact arc.

    The robot turns by w dt. It moves along the chord of the arc: length v dt sin(w dt / 2) / (w dt / 2),
    direction theta + w dt / 2. The same line covers the straight line (w = 0).
    """
    x, y, th = pose
    half = 0.5 * w * dt
    factor = math.sin(half) / half if abs(half) > 1e-9 else 1.0 - half * half / 6.0
    chord = v * dt * factor
    return x + chord * math.cos(th + half), y + chord * math.sin(th + half), th + 2.0 * half


# ---------------------------------------------------------------- Ex 2: lockstep
def due(t_ns: int, period_ns: int) -> bool:
    """Ex 2: True if the controller acts at simulator time t_ns: t_ns is a whole multiple of the period."""
    return int(t_ns) % int(period_ns) == 0


def may_step(step: int, every: int, command_step: int | None) -> bool:
    """Ex 2: may the simulator advance from step `step`? Only after the command of a control step arrived.

    A control step is a multiple of `every`. command_step is the newest control step with a command (or None).
    """
    return step % every != 0 or command_step == step


# ---------------------------------------------------------------- Ex 3: record and replay
def write_bag(path, records) -> int:
    """Ex 3: write records (topic, ROS message, t_ns) to an MCAP bag at `path`, in time order. Returns the count."""
    import rosbag2_py
    from rclpy.serialization import serialize_message

    writer = rosbag2_py.SequentialWriter()
    writer.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    topics: dict[str, str] = {}
    count = 0
    for topic, msg, t_ns in sorted(records, key=lambda r: r[2]):
        if topic not in topics:
            package = type(msg).__module__.split(".")[0]
            topics[topic] = f"{package}/msg/{type(msg).__name__}"
            writer.create_topic(rosbag2_py.TopicMetadata(id=len(topics), name=topic, type=topics[topic],
                                                         serialization_format="cdr"))
        writer.write(topic, serialize_message(msg), int(t_ns))
        count += 1
    del writer                                    # closes the file
    return count


def read_bag(path) -> list[tuple[str, object, int]]:
    """Ex 3: all messages of an MCAP bag as (topic, ROS message, t_ns), in the order of the bag."""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from rosidl_runtime_py.utilities import get_message

    reader = rosbag2_py.SequentialReader()
    reader.open(rosbag2_py.StorageOptions(uri=str(path), storage_id="mcap"),
                rosbag2_py.ConverterOptions("cdr", "cdr"))
    types = {t.name: get_message(t.type) for t in reader.get_all_topics_and_types()}
    out = []
    while reader.has_next():
        topic, data, t_ns = reader.read_next()
        out.append((topic, deserialize_message(data, types[topic]), int(t_ns)))
    return out


def replay(applied, n_steps: int, dt_ns: int, pose0, step) -> np.ndarray:
    """Ex 3: simulate again. applied lists (t_ns, v, w): the command that the simulator applied from step time t_ns
    on. step(pose, v, w) is the simulator update of one step. Returns rows (t_ns, x, y, theta) of steps 0..n_steps.
    """
    rows = []
    pose, cmd, j = tuple(pose0), (0.0, 0.0), 0
    for k in range(n_steps + 1):
        t = k * dt_ns
        while j < len(applied) and applied[j][0] <= t:
            cmd = (applied[j][1], applied[j][2])
            j += 1
        rows.append((t, *pose))
        if k < n_steps:
            pose = step(pose, *cmd)
    return np.array(rows, dtype=float)


# ---------------------------------------------------------------- Extension A: namespaces
def topic_name(namespace: str, name: str) -> str:
    """Extension A: the full name of a topic. An absolute name stays; a relative one goes under the namespace."""
    if name.startswith("/"):
        return name
    ns = "/" + namespace.strip("/") if namespace.strip("/") else ""
    return f"{ns}/{name}"


def frame_name(prefix: str, frame: str) -> str:
    """Extension A: a TF frame id with the robot prefix, "carter1/base_link". Frame ids have no leading slash."""
    prefix, frame = prefix.strip("/"), frame.strip("/")
    return f"{prefix}/{frame}" if prefix else frame


# ---------------------------------------------------------------- Extension B: named poses
def apply_named(requests, home: float, offsets: dict[str, float]) -> float:
    """Extension B: requests (request_id, pose name) in arrival order. A new id sets the target home + offset of
    the name. A known id (a duplicate) changes nothing. Returns the final target.
    """
    seen: set = set()
    target = home
    for request_id, name in requests:
        if request_id in seen:
            continue
        seen.add(request_id)
        target = home + offsets[name]
    return target


def apply_jogs(requests, home: float, offsets: dict[str, float]) -> float:
    """Extension B, the baseline: each arriving request adds the offset of its name to the current target."""
    target = home
    for _request_id, name in requests:
        target = target + offsets[name]
    return target
