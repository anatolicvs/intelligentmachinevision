"""Lesson 12, sim time over ROS 2: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 12
Read README.md of this folder first. The functions match solution.py one to one.
The tests run in the pixi environment "ros". helpers.py holds the ROS 2 nodes; they call your functions.
Import rosbag2_py and rclpy inside the functions of Ex 3, as solution.py does.
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401


# ---------------------------------------------------------------- Ex 1: the simulator owns the clock
def sim_stamp(step: int, dt_ns: int) -> tuple[int, int]:
    """Ex 1: the stamp (sec, nanosec) of simulator step `step` with a step of dt_ns nanoseconds.

    Use integers only. Example: sim_stamp(201, 5_000_000) == (1, 5_000_000).
    """
    raise NotImplementedError("lesson 12, Ex 1: sim_stamp")


def clamp_twist(v: float, w: float, v_max: float, w_max: float) -> tuple[float, float]:
    """Ex 1: limit the linear speed v to [-v_max, v_max] and the turn rate w to [-w_max, w_max]."""
    raise NotImplementedError("lesson 12, Ex 1: clamp_twist")


def wheel_speeds(v: float, w: float, track: float, radius: float) -> tuple[float, float]:
    """Ex 1: the wheel speeds (left, right) in rad/s of a differential drive.

    track is the distance between the wheels, radius the wheel radius. The left wheel runs at v - w track / 2,
    the right wheel at v + w track / 2 (in m/s at the ground).
    """
    raise NotImplementedError("lesson 12, Ex 1: wheel_speeds")


def step_pose(pose, v: float, w: float, dt: float) -> tuple[float, float, float]:
    """Ex 1: the pose (x, y, theta) after dt seconds at constant v (m/s) and w (rad/s), on the exact arc.

    Do not take an Euler step. Keep theta unwrapped. w = 0 must give the straight line, without a division by 0.
    """
    raise NotImplementedError("lesson 12, Ex 1: step_pose")


# ---------------------------------------------------------------- Ex 2: lockstep
def due(t_ns: int, period_ns: int) -> bool:
    """Ex 2: True if the controller acts at simulator time t_ns, that is, t_ns is a whole multiple of period_ns."""
    raise NotImplementedError("lesson 12, Ex 2: due")


def may_step(step: int, every: int, command_step: int | None) -> bool:
    """Ex 2: may the simulator advance from step `step` to step + 1?

    Every `every`-th step is a control step. At a control step the simulator must wait until the command of exactly
    that step arrived. command_step is the newest control step whose command arrived (None if none arrived).
    Between control steps the simulator advances at once.
    """
    raise NotImplementedError("lesson 12, Ex 2: may_step")


# ---------------------------------------------------------------- Ex 3: record and replay
def write_bag(path, records) -> int:
    """Ex 3: write records (topic, ROS message, t_ns) to a new MCAP bag folder `path`. Returns the number written.

    Write the records in time order. Create each topic once with its type name, for example
    "geometry_msgs/msg/TwistStamped", and the serialization format "cdr". Serialize with
    rclpy.serialization.serialize_message. Tools: rosbag2_py.SequentialWriter, StorageOptions(storage_id="mcap").
    """
    raise NotImplementedError("lesson 12, Ex 3: write_bag")


def read_bag(path) -> list[tuple[str, object, int]]:
    """Ex 3: every message of an MCAP bag as (topic, ROS message, t_ns), in the order of the bag.

    Tools: rosbag2_py.SequentialReader, rclpy.serialization.deserialize_message and
    rosidl_runtime_py.utilities.get_message (a type name -> the message class).
    """
    raise NotImplementedError("lesson 12, Ex 3: read_bag")


def replay(applied, n_steps: int, dt_ns: int, pose0, step) -> np.ndarray:
    """Ex 3: simulate again from recorded commands.

    applied   list of (t_ns, v, w): the command that the simulator applied from step time t_ns on
    step      step(pose, v, w) -> pose, the update of one simulator step (helpers.make_step)
    Returns an array of rows (t_ns, x, y, theta) for the steps 0 to n_steps; row k holds the pose before step k.
    Before the first command the robot gets (0, 0).
    """
    raise NotImplementedError("lesson 12, Ex 3: replay")


# ---------------------------------------------------------------- Extension A: namespaces
def topic_name(namespace: str, name: str) -> str:
    """Extension A: the full name of a topic of a node in `namespace`, as ROS 2 resolves it.

    An absolute name ("/clock") stays as it is. A relative name ("odom") goes under the namespace: "/carter1/odom".
    The namespace may come with or without slashes; an empty namespace means the root "/".
    """
    raise NotImplementedError("lesson 12, Extension A: topic_name")


def frame_name(prefix: str, frame: str) -> str:
    """Extension A: the TF frame id of `frame` for the robot `prefix`: "carter1/base_link".

    TF frame ids have no leading slash. An empty prefix leaves the frame as it is.
    """
    raise NotImplementedError("lesson 12, Extension A: frame_name")


# ---------------------------------------------------------------- Extension B: named poses
def apply_named(requests, home: float, offsets: dict[str, float]) -> float:
    """Extension B: requests are (request_id, pose name) in arrival order; the network may repeat a request.

    A request with a new id sets the target to home + offsets[name]. A request whose id arrived before changes
    nothing. Returns the final target.
    """
    raise NotImplementedError("lesson 12, Extension B: apply_named")


def apply_jogs(requests, home: float, offsets: dict[str, float]) -> float:
    """Extension B, the baseline: each arriving request adds offsets[name] to the current target. Returns it."""
    raise NotImplementedError("lesson 12, Extension B: apply_jogs")
