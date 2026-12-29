# SPDX-License-Identifier: Apache-2.0
"""Shared parts of the three ROS 2 nodes: settings from the environment, logs, the health server and the spin loop.

    camera -> /camera/image_raw       sensor_msgs/Image           stamp = capture time
    perception -> /perception/target  geometry_msgs/PointStamped  the same stamp; frame_id = the pod that made it
    decision -> /decision/cmd         geometry_msgs/TwistStamped  the same stamp; zero speed when the target is old

The capture stamp is the key of a frame in each log. All pods of the lab share one clock.
"""
import http.server
import json
import os
import signal
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

TOPIC_IMAGE, TOPIC_TARGET, TOPIC_CMD = "/camera/image_raw", "/perception/target", "/decision/cmd"
POD = os.environ.get("POD_NAME", os.uname().nodename)
VERSION = os.environ.get("VERSION", "v1")


def setting(name, default):
    """One number or text from the environment (the ConfigMap `robot-settings`)."""
    return type(default)(os.environ.get(name, default))


def qos(reliability="best_effort", depth=1):
    return QoSProfile(history=HistoryPolicy.KEEP_LAST, depth=depth, durability=DurabilityPolicy.VOLATILE,
                      reliability={"best_effort": ReliabilityPolicy.BEST_EFFORT,
                                   "reliable": ReliabilityPolicy.RELIABLE}[reliability])


def image_qos():
    """The profile of the image topic for the writer and the reader. Both sides must agree on it."""
    return qos(setting("IMAGE_QOS", "best_effort"), setting("IMAGE_DEPTH", 1))


def to_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


class Log:
    """One JSON line for each event. Line-buffered: the lines survive a SIGKILL of the process."""

    def __init__(self, role):
        folder = os.environ.get("ROBOT_LOG_DIR")
        self.file = None
        if folder:
            os.makedirs(folder, exist_ok=True)
            self.file = open(os.path.join(folder, f"{role}-{POD}-{time.time_ns()}.jsonl"), "w", buffering=1)

    def add(self, **row):
        if self.file:
            self.file.write(json.dumps({"t": time.time(), **row}) + "\n")


class Health:
    """The answers for the kubelet, from a thread of its own.

    /livez   the executor runs: a ROS timer beat less than LIVE_MAX_AGE_S ago. It says nothing about the input.
    /readyz  the node does its work: the role decides (`ready()` returns a bool and a reason).
    /inputz  the input is fresh. A liveness probe on this path is a mistake; the tutorial measures why.
    """

    def __init__(self, node, ready, input_age):
        self.beat = time.monotonic()
        self.max_age = setting("LIVE_MAX_AGE_S", 1.0)
        node.create_timer(0.1, self._beat)
        health = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path == "/livez":
                    age = time.monotonic() - health.beat
                    ok, why = age < health.max_age, f"last executor beat {age:.2f} s ago"
                elif self.path == "/readyz":
                    ok, why = ready()
                elif self.path == "/inputz":
                    age = input_age()
                    ok, why = age < 1.0, f"last input {age:.2f} s ago"
                else:
                    ok, why = False, "unknown path"
                body = (("ok: " if ok else "not ok: ") + why + "\n").encode()
                self.send_response(200 if ok else 503)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        server = http.server.ThreadingHTTPServer(("0.0.0.0", setting("HEALTH_PORT", 8080)), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()

    def _beat(self):
        self.beat = time.monotonic()


def run(make_node):
    """Create the node and spin it. SIGTERM ends the process with status 0.

    SIGUSR1 is the fault injection of the tutorial: the next callback never returns (a hang of the executor).
    """
    rclpy.init()
    node = make_node()
    hang = threading.Event()
    signal.signal(signal.SIGUSR1, lambda *_: hang.set())

    def maybe_hang():
        while hang.is_set():
            time.sleep(0.1)

    node.create_timer(0.02, maybe_hang)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    print(f"{node.get_name()} {VERSION} runs in pod {POD}", flush=True)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
