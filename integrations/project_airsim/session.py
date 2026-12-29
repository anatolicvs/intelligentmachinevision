# SPDX-License-Identifier: Apache-2.0
"""Start a Project AirSim server without a display and talk to it from Python.

Two servers share the same Python API:

    runtime   projectairsim-runtime: physics, controllers, GPS, IMU, barometer; no camera, no GPU
    blocks    the released Unreal environment "Blocks", drawn off-screen on one GPU: cameras and depth

    with Simulator("runtime") as sim:
        world, drone = sim.load(control="manual")
        drone.set_control_signals({...}); world.step(3_000_000)

Scenes come from the upstream example files. `scene_files` changes only the fields that a run needs
and writes the result to a temporary folder. The server accepts every network connection and has no
password, so run it on a machine or a node that you trust.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import pathlib
import signal
import socket
import subprocess
import tempfile
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
UPSTREAM = REPO / "third_party" / "ProjectAirSim"
EXAMPLES = UPSTREAM / "client" / "python" / "example_user_scripts" / "sim_config"
HOME = pathlib.Path(os.environ.get("AIRSIM_HOME", pathlib.Path(os.environ.get("IMV_DATA", REPO / "data")) / "project_airsim"))
RUNTIME = HOME / "build" / "samples" / "projectairsim_runtime" / "projectairsim-runtime"
BLOCKS = HOME / "blocks" / "Blocks.sh"
STEP_NS = 3_000_000                      # the step of the upstream example scenes: 3 ms
ROTORS = ("Prop_FL_actuator", "Prop_FR_actuator", "Prop_RL_actuator", "Prop_RR_actuator")


def read_jsonc(path) -> dict:
    """Upstream configuration files are JSON with // comments."""
    import commentjson

    return commentjson.loads(pathlib.Path(path).read_text())


def drone_config(control: str = "simple-flight", cameras: bool = False) -> dict:
    """The upstream example quadrotor. `manual` replaces the flight controller by direct rotor signals.

    Without `cameras` the two cameras are left out: the runtime has no renderer.
    """
    robot = read_jsonc(EXAMPLES / "robot_quadrotor_fastphysics.jsonc")
    if control == "manual":
        robot["controller"] = {
            "id": "Manual_Controller", "type": "manual-controller-api",
            "manual-controller-api-settings": {"actuator-order": [{"id": n, "initial-value": 0.0} for n in ROTORS]},
        }
    sensors = robot["sensors"]
    if not cameras:
        sensors = [s for s in sensors if s["type"] != "camera"]
    for s in sensors:
        s["enabled"] = True                  # the example file switches GPS, barometer and magnetometer off
    robot["sensors"] = sensors
    return robot


def scene_files(folder, robot: dict, xyz=(0.0, 0.0, -4.0), clock: str = "steppable", paused: bool = True,
                drones: int = 1, period_ns: int = STEP_NS) -> str:
    """Write robot.jsonc and scene.jsonc, return the scene file name.

    `period_ns` is the real time that the steppable clock gives one step. More drones stand 5 m apart.
    """
    folder = pathlib.Path(folder)
    scene = read_jsonc(EXAMPLES / "scene_basic_drone.jsonc")
    x, y, z = xyz
    scene["actors"] = [{"type": "robot", "name": f"Drone{i + 1}", "robot-config": "robot.jsonc",
                        "origin": {"xyz": f"{x} {y + 5 * i} {z}", "rpy-deg": "0 0 0"}} for i in range(drones)]
    scene["clock"] = {"type": clock, "step-ns": STEP_NS}
    if clock == "steppable":
        scene["clock"].update({"real-time-update-rate": period_ns, "pause-on-start": paused})
    (folder / "robot.jsonc").write_text(json.dumps(robot, indent=1))
    (folder / "scene.jsonc").write_text(json.dumps(scene, indent=1))
    return "scene.jsonc"


def look_down(images: tuple = (0, 1, 2), size: tuple = (400, 225)) -> dict:
    """The example drone with the downward camera only. Image types: 0 color, 1 planar depth, 2 range."""
    robot = drone_config(cameras=True)
    robot["sensors"] = [s for s in robot["sensors"] if s["id"] != "Chase"]
    for sensor in robot["sensors"]:
        for capture in sensor.get("capture-settings", []):
            capture.update({"capture-enabled": capture["image-type"] in images, "width": size[0], "height": size[1]})
    return robot


def step(world, drone, steps: int = 1) -> dict:
    """Advance a paused scene and return the state of exactly the new time.

    The clock reports "paused" at the start of its last tick, before the physics of that tick has
    finished. The answer of `world.step` can therefore still hold the old state. The kinematics carry
    a time stamp, so we read them until the stamp matches the clock.
    """
    now = world.continue_for_n_steps(steps)
    while True:
        state = drone.get_ground_truth_kinematics()
        if state["time_stamp"] >= now:
            return state


def free_ports(n: int = 2) -> list[int]:
    with contextlib.ExitStack() as stack:
        sockets = [stack.enter_context(contextlib.closing(socket.socket())) for _ in range(n)]
        for s in sockets:
            s.bind(("127.0.0.1", 0))
        return [s.getsockname()[1] for s in sockets]


class Simulator:
    """One server process plus one client connection. Leaving the `with` block stops both."""

    def __init__(self, kind: str = "runtime", gpu: int = 0, log=None, extra: tuple = ()):
        self.kind, self.gpu, self.extra = kind, gpu, extra
        self.folder = tempfile.TemporaryDirectory(prefix="airsim_")
        self.log_path = pathlib.Path(log) if log else pathlib.Path(self.folder.name) / "server.log"
        self.process = self.client = None

    def __enter__(self):
        topics, services = free_ports()
        env = dict(os.environ)
        if self.kind == "runtime":
            command = [str(RUNTIME), "--topics-port", str(topics), "--services-port", str(services), *self.extra]
        else:
            home = HOME / "cache" / "home"            # Unreal writes its settings under $HOME
            home.mkdir(parents=True, exist_ok=True)
            env.update(HOME=str(home), XDG_CACHE_HOME=str(home / ".cache"))
            command = [str(BLOCKS), "-RenderOffScreen", "-nosound", "-unattended", f"-graphicsadapter={self.gpu}",
                       f"-topicsport={topics}", f"-servicesport={services}", *self.extra]
        if not pathlib.Path(command[0]).is_file():
            raise FileNotFoundError(f"{command[0]} is missing: run build_upstream.sh or get_blocks.sh first")
        with open(self.log_path, "w") as log:
            self.process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                            cwd=self.folder.name, start_new_session=True)
        try:
            self._wait_for(services, 20 if self.kind == "runtime" else 90)
            logging.getLogger("projectairsim").setLevel(logging.WARNING)
            from projectairsim import ProjectAirSimClient

            self.client = ProjectAirSimClient(port_topics=topics, port_services=services)
            self.client.connect()
        except BaseException:
            self.__exit__()
            raise
        return self

    def _wait_for(self, port: int, seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            if self.process.poll() is not None:
                raise RuntimeError(f"the server stopped early:\n{self.log_path.read_text()[-2000:]}")
            with contextlib.closing(socket.socket()) as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    return
            time.sleep(0.1)
        raise TimeoutError(f"no server on port {port} after {seconds} s:\n{self.log_path.read_text()[-2000:]}")

    def load(self, robot: dict | None = None, **scene):
        """Load the example quadrotor, or `robot`, into a fresh scene. Returns (world, drone)."""
        from projectairsim import Drone, World

        name = scene_files(self.folder.name, robot or drone_config(), **scene)
        world = World(self.client, name, delay_after_load_sec=0, sim_config_path=self.folder.name)
        return world, Drone(self.client, world, "Drone1")

    def __exit__(self, *_):
        if self.client is not None:
            with contextlib.suppress(Exception):
                self.client.disconnect()
        if self.process is not None and self.process.poll() is None:
            os.killpg(self.process.pid, signal.SIGINT)
            try:
                self.process.wait(10)
            except subprocess.TimeoutExpired:
                os.killpg(self.process.pid, signal.SIGKILL)
                self.process.wait()
        self.folder.cleanup()
