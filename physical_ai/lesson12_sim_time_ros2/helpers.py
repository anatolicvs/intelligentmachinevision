"""Lesson 12 helpers (ours): the ROS 2 nodes of the simulator and the controller, the runs, the transport facts and
the figures. No task lives here. The nodes call the task functions of exercise.py or solution.py.

Environment: pixi environment "ros" (ROS 2 Jazzy from RoboStack: rclpy, tf2_ros, rosbag2 with MCAP). NumPy only.
Each run uses its own rclpy context, a random domain id of the safe range (1 to 101) and LOCALHOST discovery, so two
runs on one machine see each other only when they draw the same domain id.
"""

from __future__ import annotations

import math
import os
import random
import re
import tempfile
import time

import numpy as np
import rclpy
import tf2_ros
from builtin_interfaces.msg import Time
from geometry_msgs.msg import TransformStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.clock import Clock, ClockType
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock as ClockMsg

# ----------------------------------------------------------------------------------------------- facts
DT_NS = 5_000_000              # 200 physics steps per second: GFR digital twin 06, "Time Steps Per Second" 200
CONTROL_EVERY = 4              # ours: the controller acts on every 4th step, 50 Hz
V_MAX, W_MAX = 2.0, 3.0        # SIM SIL 03, Differential Controller node: Max Linear Speed, Max Angular Speed
TRACK, RADIUS = 0.413, 0.14    # SIM SIL 03: Wheel Distance and Wheel Radius in metres
GOAL = (2.0, 1.0)              # ours: the controller drives to this point in the odom frame
FRAME_ID, TOPIC = "sim_lidar", "scan_lidar"   # SIM building 04: the frame id and the topic name of the lidar
LIDAR_MOUNT = (0.1, 0.0, 0.3)  # ours: base_link -> sim_lidar
PB, DG, PG, D0, D1, D2, D3 = 7400, 250, 2, 0, 10, 1, 11   # RTPS port mapping defaults (DDS-RTPS specification)


# ----------------------------------------------------------------------------------------------- ROS set-up
def ros_setup() -> None:
    """Keep ROS traffic on this machine, and the ROS log files in a temporary folder. Call before rclpy.init."""
    os.environ.setdefault("ROS_AUTOMATIC_DISCOVERY_RANGE", "LOCALHOST")
    os.environ.setdefault("ROS_LOG_DIR", os.path.join(tempfile.gettempdir(), "pai_lesson12_ros_log"))


def pick_domain() -> int:
    """A domain id from 1 to 101 (inside the safe range of safe_domains), different for each run."""
    return 1 + random.Random(os.getpid() * 1_000_003 + time.monotonic_ns()).randrange(101)


def qos_all() -> QoSProfile:
    """Reliable, keep all: no message of a step gets lost."""
    return QoSProfile(history=HistoryPolicy.KEEP_ALL, reliability=ReliabilityPolicy.RELIABLE)


def to_ns(stamp: Time) -> int:
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Session:
    """One rclpy context with its own domain id and one single-threaded executor."""

    def __init__(self, domain: int | None = None):
        ros_setup()
        self.domain = pick_domain() if domain is None else domain
        self.context = rclpy.context.Context()
        rclpy.init(context=self.context, domain_id=self.domain)
        self.executor = SingleThreadedExecutor(context=self.context)
        self.nodes: list[Node] = []

    def add(self, node: Node) -> Node:
        self.executor.add_node(node)
        self.nodes.append(node)
        return node

    def spin_for(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            self.executor.spin_once(timeout_sec=0.005)

    def spin_until(self, condition, timeout_s: float = 10.0) -> bool:
        end = time.monotonic() + timeout_s
        while not condition():
            if time.monotonic() > end:
                return False
            self.executor.spin_once(timeout_sec=0.005)
        return True

    def close(self) -> None:
        for node in self.nodes:
            self.executor.remove_node(node)
            node.destroy_node()
        self.executor.shutdown()
        rclpy.shutdown(context=self.context)

    def __enter__(self) -> "Session":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


def make_step(mod, dt_ns: int = DT_NS):
    """The update of one simulator step: clamp the command, turn it into wheel speeds and back, move on the arc.

    The Differential Controller node of SIM SIL 03 clamps and computes wheel speeds. The wheels give the body twist.
    """
    dt = dt_ns * 1e-9

    def step(pose, v, w):
        v, w = mod.clamp_twist(v, w, V_MAX, W_MAX)
        left, right = mod.wheel_speeds(v, w, TRACK, RADIUS)
        v_body = RADIUS * (left + right) / 2.0
        w_body = RADIUS * (right - left) / TRACK
        return mod.step_pose(pose, v_body, w_body, dt)

    return step


def goto_command(pose, goal=GOAL) -> tuple[float, float]:
    """Ours: a go-to-point law. Speed grows with the distance, the turn rate with the heading error."""
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    dist = math.hypot(dx, dy)
    if dist < 0.02:
        return 0.0, 0.0
    err = math.atan2(dy, dx) - pose[2]
    err = math.atan2(math.sin(err), math.cos(err))
    return min(0.8 * dist, 0.6) * max(0.0, math.cos(err)), 2.5 * err


# ----------------------------------------------------------------------------------------------- nodes
class SimNode(Node):
    """The simulator: one diff-drive robot. It owns the clock.

    Each step k publishes /clock, odom and the transform odom -> base_link, all stamped with the step time.
    lockstep=True: at each control step the simulator waits for the command stamped with that step (mod.may_step).
    lockstep=False (free run): the simulator paces itself to the wall clock and applies the newest command.
    """

    def __init__(self, mod, session: Session, *, name: str = "sim", ns: str = "", prefix: str = "",
                 spawn=(0.0, 0.0, 0.0), lockstep: bool = True, every: int = CONTROL_EVERY, publish_clock: bool = True):
        super().__init__(name, namespace=ns or "", context=session.context)
        self.mod, self.session, self.lockstep, self.every = mod, session, lockstep, every
        self.prefix = prefix
        self.step_fn = make_step(mod)
        self.k = 0
        self.pose = (0.0, 0.0, 0.0)
        self.spawn = tuple(float(s) for s in spawn)
        self.commands: dict[int, tuple[float, float]] = {}   # stamp in ns -> (v, w), lockstep
        self.newest: tuple[float, float] = (0.0, 0.0)         # free run: the newest command by arrival
        self.applied: list[tuple[int, float, float]] = []      # (step time, v, w) when the applied command changes
        self.used: list[int] = []                              # lockstep: the stamps of the commands it applied
        self.odom_log: list[tuple[int, float, float, float]] = []
        self.clock_pub = self.create_publisher(ClockMsg, "/clock", qos_all()) if publish_clock else None
        self.odom_pub = self.create_publisher(Odometry, "odom", qos_all())
        self.create_subscription(TwistStamped, "cmd_vel", self.on_cmd, qos_all())
        self.tf = tf2_ros.TransformBroadcaster(self)
        self.static_tf = tf2_ros.StaticTransformBroadcaster(self)
        self.static_tf.sendTransform(self._static_transforms())

    def frame(self, name: str) -> str:
        return self.mod.frame_name(self.prefix, name) if self.prefix else name

    def _static_transforms(self) -> list[TransformStamped]:
        mount = TransformStamped()
        mount.header.frame_id, mount.child_frame_id = self.frame("base_link"), self.frame(FRAME_ID)
        mount.transform.translation.x, mount.transform.translation.y, mount.transform.translation.z = LIDAR_MOUNT
        mount.transform.rotation.w = 1.0
        out = [mount]
        if self.prefix:                                   # the spawn pose: world -> PREFIX/odom
            spawn = TransformStamped()
            spawn.header.frame_id, spawn.child_frame_id = "world", self.frame("odom")
            spawn.transform.translation.x, spawn.transform.translation.y = self.spawn[0], self.spawn[1]
            spawn.transform.rotation.z, spawn.transform.rotation.w = math.sin(self.spawn[2] / 2), \
                math.cos(self.spawn[2] / 2)
            out.append(spawn)
        return out

    def on_cmd(self, msg: TwistStamped) -> None:
        cmd = (msg.twist.linear.x, msg.twist.angular.z)
        self.commands[to_ns(msg.header.stamp)] = cmd
        self.newest = cmd

    def stamp(self) -> Time:
        sec, nanosec = self.mod.sim_stamp(self.k, DT_NS)
        return Time(sec=sec, nanosec=nanosec)

    def publish_state(self) -> None:
        stamp = self.stamp()
        if self.clock_pub is not None:
            self.clock_pub.publish(ClockMsg(clock=stamp))
        x, y, th = self.pose
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, self.frame("odom"), \
            self.frame("base_link")
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        self.odom_pub.publish(odom)
        tf = TransformStamped()
        tf.header.stamp, tf.header.frame_id, tf.child_frame_id = stamp, self.frame("odom"), self.frame("base_link")
        tf.transform.translation.x, tf.transform.translation.y = x, y
        tf.transform.rotation.z, tf.transform.rotation.w = math.sin(th / 2), math.cos(th / 2)
        self.tf.sendTransform(tf)
        self.odom_log.append((self.k * DT_NS, x, y, th))

    def command_step(self) -> int | None:
        """The newest control step whose command arrived (lockstep bookkeeping)."""
        t = (self.k - self.k % self.every) * DT_NS
        return self.k - self.k % self.every if t in self.commands else None

    def step(self, timeout_s: float = 20.0) -> None:
        """Publish the state of step k, wait for the command if needed, then advance to step k + 1."""
        self.publish_state()
        if self.lockstep:
            last = time.monotonic()
            end = last + timeout_s
            while not self.mod.may_step(self.k, self.every, self.command_step()):
                if time.monotonic() > end:
                    raise TimeoutError(f"no command for step {self.k}")
                self.session.executor.spin_once(timeout_sec=0.002)
                if time.monotonic() - last > 0.05:     # a controller that started late has not seen this odom
                    self.odom_pub.publish(self._odom_again())
                    last = time.monotonic()
            t_cmd = (self.k - self.k % self.every) * DT_NS
            cmd = self.commands[t_cmd]
            if self.k % self.every == 0:
                self.used.append(t_cmd)
        else:
            self.session.executor.spin_once(timeout_sec=0)
            cmd = self.newest
        if not self.applied or self.applied[-1][1:] != cmd:
            self.applied.append((self.k * DT_NS, cmd[0], cmd[1]))
        self.pose = self.step_fn(self.pose, cmd[0], cmd[1])
        self.k += 1

    def _odom_again(self) -> Odometry:
        x, y, th = self.pose
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = self.stamp(), self.frame("odom"), \
            self.frame("base_link")
        odom.pose.pose.position.x, odom.pose.pose.position.y = x, y
        odom.pose.pose.orientation.z, odom.pose.pose.orientation.w = math.sin(th / 2), math.cos(th / 2)
        return odom


class ControllerNode(Node):
    """The controller. use_sim_time=True: its clock follows /clock.

    lockstep=True: it answers each odom message whose stamp is a control step (mod.due), with a command that
    carries the same stamp. lockstep=False: a wall-clock timer at 50 Hz sends a command from the newest odom.
    """

    def __init__(self, mod, session: Session, *, name: str = "controller", ns: str = "", lockstep: bool = True,
                 every: int = CONTROL_EVERY, goal=GOAL):
        super().__init__(name, namespace=ns or "", context=session.context,
                         parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.mod, self.lockstep, self.every, self.goal = mod, lockstep, every, goal
        self.latest: tuple[int, tuple[float, float, float]] | None = None
        self.sent: list[int] = []
        self.sent_cmds: list[tuple[int, float, float]] = []   # (stamp of the odom it answers, v, w)
        self.pub = self.create_publisher(TwistStamped, "cmd_vel", qos_all())
        self.create_subscription(Odometry, "odom", self.on_odom, qos_all())
        if not lockstep:
            self.create_timer(every * DT_NS * 1e-9, self.on_timer, clock=Clock(clock_type=ClockType.STEADY_TIME))

    def on_odom(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        pose = (msg.pose.pose.position.x, msg.pose.pose.position.y, 2.0 * math.atan2(q.z, q.w))
        stamp = to_ns(msg.header.stamp)
        self.latest = (stamp, pose)
        if self.lockstep and self.mod.due(stamp, self.every * DT_NS):
            self.send(stamp, pose)

    def on_timer(self) -> None:
        if self.latest is not None:
            self.send(*self.latest)

    def send(self, stamp: int, pose) -> None:
        v, w = goto_command(pose, self.goal)
        msg = TwistStamped()
        msg.header.stamp = Time(sec=stamp // 1_000_000_000, nanosec=stamp % 1_000_000_000)
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.pub.publish(msg)
        self.sent.append(stamp)
        self.sent_cmds.append((stamp, float(v), float(w)))


class ClockCounter(Node):
    """Counts /clock messages with a given QoS profile."""

    def __init__(self, session: Session, qos: QoSProfile, name: str):
        super().__init__(name, context=session.context)
        self.stamps: list[int] = []
        self.create_subscription(ClockMsg, "/clock", lambda m: self.stamps.append(to_ns(m.clock)), qos)


# ----------------------------------------------------------------------------------------------- runs
def run(mod, *, steps: int, lockstep: bool = True, controller_delay_s: float = 0.0, realtime: bool | None = None,
        count_clock: bool = False, domain: int | None = None) -> dict:
    """One run of simulator and controller in one process (one executor, DDS between the nodes).

    controller_delay_s  the controller node starts this many wall seconds after the simulator.
    realtime            pace the simulator to the wall clock (default: True in free run, False in lockstep).
    Returns the odom log (k * dt, x, y, theta), the applied commands, the stamps of the sent commands, the clock
    stamps that a reliable keep-all subscriber received, and the wall time.
    """
    realtime = (not lockstep) if realtime is None else realtime
    with Session(domain) as s:
        counter = s.add(ClockCounter(s, qos_all(), "clock_counter")) if count_clock else None
        sim = s.add(SimNode(mod, s, lockstep=lockstep))
        controller = None
        start = time.monotonic()
        if controller_delay_s <= 0:
            controller = s.add(ControllerNode(mod, s, lockstep=lockstep))
            s.spin_until(lambda: sim.odom_pub.get_subscription_count() > 0, 5.0)
        while sim.k < steps:
            if controller is None:
                if time.monotonic() - start >= controller_delay_s:
                    controller = s.add(ControllerNode(mod, s, lockstep=lockstep))
                elif lockstep:                                # lockstep: the simulator waits for its controller
                    s.spin_for(0.01)
                    continue
            if realtime:
                wait = start + sim.k * DT_NS * 1e-9 - time.monotonic()
                if wait > 0:
                    s.spin_for(wait)
            sim.step()
        sim.publish_state()                                    # the state at the end time
        wall = time.monotonic() - start
        if counter is not None:
            s.spin_until(lambda: len(counter.stamps) >= steps + 1, 10.0)
        controller_clock = controller.get_clock().now().nanoseconds if controller else None
        return {"odom": np.array(sim.odom_log), "applied": list(sim.applied), "used": list(sim.used),
                "sent": sorted(set(controller.sent)) if controller else [],
                "sent_cmds": list(controller.sent_cmds) if controller else [],
                "clock": list(counter.stamps) if counter else None, "wall_s": wall,
                "controller_clock_ns": controller_clock, "domain": s.domain}


def qos_loss(n: int = 200) -> dict:
    """Publish n /clock messages with one executor pass per step to two subscribers: default QoS and keep all."""
    from rclpy.qos import QoSProfile as Q
    with Session() as s:
        default = s.add(ClockCounter(s, Q(depth=10), "default_depth_10"))
        keep_all = s.add(ClockCounter(s, qos_all(), "reliable_keep_all"))
        pub_node = s.add(Node("busy_sim", context=s.context))
        pub = pub_node.create_publisher(ClockMsg, "/clock", qos_all())
        s.spin_until(lambda: pub.get_subscription_count() >= 2, 5.0)
        for k in range(1, n + 1):
            sec, nanosec = divmod(k * DT_NS, 1_000_000_000)
            pub.publish(ClockMsg(clock=Time(sec=sec, nanosec=nanosec)))
            s.executor.spin_once(timeout_sec=0)
        s.spin_for(1.0)
        return {"published": n, "default_depth_10": len(default.stamps), "reliable_keep_all": len(keep_all.stamps)}


def tf_lookups(mod) -> dict:
    """Run the simulator for 10 steps, then look up a frame id and a topic name in a tf2 buffer."""
    with Session() as s:
        sim = s.add(SimNode(mod, s, lockstep=False))
        node = s.add(Node("tf_listener", context=s.context))
        buffer = tf2_ros.Buffer()
        tf2_ros.TransformListener(buffer, node, spin_thread=False)
        s.spin_for(0.2)
        for _ in range(10):
            sim.step()
        s.spin_until(lambda: buffer.can_transform("odom", FRAME_ID, rclpy.time.Time()), 5.0)
        out = {}
        for name in (FRAME_ID, TOPIC):
            try:
                t = buffer.lookup_transform("odom", name, rclpy.time.Time()).transform.translation
                out[name] = {"found": True, "xyz": [t.x, t.y, t.z]}
            except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as exc:
                out[name] = {"found": False, "error": type(exc).__name__}
        return out


def two_robots(mod, steps: int = 400) -> dict:
    """Extension: two simulators in the namespaces /carter1 and /carter2 with frame prefixes and spawn poses.

    Only robot 1 gets commands. Returns the topic names of the graph, the TF lookups world -> PREFIX/base_link and
    the odom logs. The two simulators step in lockstep with one controller, so /clock comes from robot 1 only.
    """
    spawn = {"carter1": (0.0, 0.0, 0.0), "carter2": (0.0, 2.0, math.pi / 2)}
    with Session() as s:
        sims = {ns: s.add(SimNode(mod, s, name="sim", ns="/" + ns, prefix=ns, spawn=spawn[ns],
                                  lockstep=(ns == "carter1"), publish_clock=(ns == "carter1")))
                for ns in spawn}
        s.add(ControllerNode(mod, s, ns="/carter1", lockstep=True))
        node = s.add(Node("tf_listener", context=s.context))
        buffer = tf2_ros.Buffer()
        tf2_ros.TransformListener(buffer, node, spin_thread=False)
        s.spin_until(lambda: sims["carter1"].odom_pub.get_subscription_count() > 0, 5.0)
        for _ in range(steps):
            for sim in sims.values():
                sim.step()
        for sim in sims.values():
            sim.publish_state()
        s.spin_until(lambda: all(buffer.can_transform("world", f"{ns}/base_link", rclpy.time.Time())
                                 for ns in spawn), 5.0)
        s.spin_for(0.3)
        lookups = {}
        for ns in spawn:
            t = buffer.lookup_transform("world", f"{ns}/base_link", rclpy.time.Time()).transform
            lookups[ns] = [t.translation.x, t.translation.y, 2.0 * math.atan2(t.rotation.z, t.rotation.w)]
        topics = sorted(name for name, _ in node.get_topic_names_and_types())
        return {"spawn": spawn, "topics": topics, "world_to_base": lookups,
                "odom": {ns: np.array(sim.odom_log) for ns, sim in sims.items()}}


# ----------------------------------------------------------------------------------------------- transport facts
def rtps_ports(domain: int, participant: int = 0) -> dict[str, int]:
    """The UDP ports of the DDS-RTPS port mapping: PB + DG * domain + offset (+ PG * participant for unicast)."""
    base = PB + DG * domain
    return {"discovery_multicast": base + D0, "user_multicast": base + D2,
            "discovery_unicast": base + D1 + PG * participant, "user_unicast": base + D3 + PG * participant}


def safe_domains(ephemeral=(32768, 60999), max_port: int = 65535, max_domain: int = 232) -> list[tuple[int, int]]:
    """Domain ids whose ports of participant 0 lie outside the ephemeral range and below max_port, as ranges."""
    ok = []
    for d in range(max_domain + 1):
        ports = rtps_ports(d, 0).values()
        inside = any(ephemeral[0] <= p <= ephemeral[1] for p in ports)
        if not inside and max(ports) <= max_port:
            ok.append(d)
    ranges, start = [], None
    for i, d in enumerate(ok):
        if start is None:
            start = d
        if i + 1 == len(ok) or ok[i + 1] != d + 1:
            ranges.append((start, d))
            start = None
    return ranges


def max_participants(domain: int, ephemeral=(32768, 60999), max_port: int = 65535) -> int:
    """How many participants of one domain keep their unicast ports outside the ephemeral range."""
    n = 0
    while True:
        p = rtps_ports(domain, n)
        top = max(p.values())
        below = top < ephemeral[0]
        above = min(p.values()) > ephemeral[1] and top <= max_port
        if not (below or above):
            return n
        n += 1


def link_rate(width: int, height: int, channels: int, fps: float) -> float:
    """Bytes per second of an uncompressed 8-bit image stream."""
    return float(width * height * channels * fps)


def bound_udp_ports(pid: int | None = None) -> list[int]:
    """The UDP ports that a process has bound (Linux /proc)."""
    pid = os.getpid() if pid is None else pid
    inodes = set()
    for fd in os.listdir(f"/proc/{pid}/fd"):
        try:
            m = re.match(r"socket:\[(\d+)\]", os.readlink(f"/proc/{pid}/fd/{fd}"))
        except OSError:
            continue
        if m:
            inodes.add(m.group(1))
    ports = set()
    for table in ("/proc/net/udp", "/proc/net/udp6"):
        try:
            lines = open(table).read().splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) > 9 and parts[9] in inodes:
                ports.add(int(parts[1].rsplit(":", 1)[1], 16))
    return sorted(ports)


def participant_ports(domain: int) -> list[int]:
    """Start one participant (one rclpy context with one node) in a domain and return the ports it binds."""
    ros_setup()
    ctx = rclpy.context.Context()
    rclpy.init(context=ctx, domain_id=domain)
    node = Node("port_probe", context=ctx)
    try:
        time.sleep(0.3)
        return bound_udp_ports()
    finally:
        node.destroy_node()
        rclpy.shutdown(context=ctx)


# ----------------------------------------------------------------------------------------------- figures
def plot_paths(runs: dict[str, np.ndarray], path, title: str, goal=GOAL) -> None:
    from physical_ai.common import plots
    fig, ax = plots.figure(6.4, 4.8)
    styles = ["-", "--", ":", "-."]
    for i, (label, odom) in enumerate(runs.items()):
        ax.plot(odom[:, 1], odom[:, 2], styles[i % len(styles)], lw=2.4 if i == 0 else 1.4, label=label,
                marker="o", ms=6, markevery=[0, len(odom) - 1])     # start and end, so a robot that stays shows
    if goal is not None:
        ax.plot(*goal, "*", ms=14, color=plots.COLORS["data"], label="goal")
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_aspect("equal")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="best")
    ax.set_title(title, fontsize=10)
    plots.save(fig, path)
