"""Our MuJoCo SO-101 as the plant of the RUA server.

The RUA server (third_party/rua) does not simulate. In simulator mode it opens one Unix
socket for each arm and waits for a plant: a program that owns the physics. Each control
cycle the server sends one step (position targets, a duration, the power state). The
plant advances its physics by that duration and answers with the measured state.

This module is such a plant. It uses the SO-101 model of MuJoCo Menagerie
(third_party/mujoco_menagerie/robotstudio_so101), not the model that upstream downloads.
The wire code is our own: the standard library, one JSON object for each line.

Sources of the contract:
  third_party/rua/docs/simulators.md                the rules of the socket
  third_party/rua/contracts/src/sim_plant.rs:9-46   the three messages
  third_party/rua/server-core/src/sim_plant.rs:28   what the server checks at the hello
  third_party/rua/examples/mujoco_sim/sim_plant.py  the upstream plant loop
"""

import json
import socket
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
MENAGERIE_SCENE = REPO / "third_party/mujoco_menagerie/robotstudio_so101/scene.xml"

PROTOCOL_VERSION = 1  # third_party/rua/server-core/src/sim_plant.rs:14
ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
GRIPPER_JOINT = "gripper"
TOOL_SITE = "gripperframe"  # the tool point of the Menagerie model
# The pose where the arm lies folded on the table and needs no torque. It is the rest
# reference of the server profile (third_party/rua/profiles/so101-common.toml), with the
# shoulder lift moved from -1.8435 to the joint limit of the Menagerie model.
REST_POSE = (-0.0037, -1.7453, 1.5765, 1.3296, -1.5536)  # rad
READY_POSE = (0.0, -1.0, 1.0, 0.5, 0.0)  # rad; in the air, the start pose of the upstream example
RATED_TORQUE = 2.94  # N m; the force range of the STS3215 actuator class in so101.xml


class PlantGone(ConnectionError):
    """The server closed the socket."""


# ---------------------------------------------------------------- the wire


def encode(message):
    """One message as one line of UTF-8 JSON."""
    return json.dumps(message, separators=(",", ":"), allow_nan=False).encode() + b"\n"


def hello_message(joint_names, state):
    """The first line of the plant: the protocol version, the joints and the start state."""
    return {"protocol_version": PROTOCOL_VERSION, "joint_names": list(joint_names), "state": state}


def state_message(positions, velocities, efforts, gripper_angle=None):
    """The answer of the plant to one step. The arm vectors do not hold the gripper."""
    return {
        "positions": [float(v) for v in positions],
        "velocities": [float(v) for v in velocities],
        "efforts": [float(v) for v in efforts],
        "gripper_angle": None if gripper_angle is None else float(gripper_angle),
    }


def decode_step(line):
    """Reads one step of the server. Raises ValueError when a field is missing or unknown."""
    step = json.loads(line)
    known = {"positions", "gripper_angle", "seconds", "powered"}
    if not isinstance(step, dict) or set(step) - known:
        raise ValueError(f"unknown step fields: {sorted(set(step) - known)}")
    for key in ("positions", "seconds", "powered"):
        if key not in step:
            raise ValueError(f"step without {key}")
    if not isinstance(step["powered"], bool):
        raise ValueError("powered must be true or false")
    step.setdefault("gripper_angle", None)
    return step


class PlantLink:
    """The socket of one arm, seen from the plant."""

    def __init__(self, sock):
        self.sock = sock
        self.reader = sock.makefile("rb")

    @classmethod
    def connect(cls, work_directory, arm, timeout=60.0, step_timeout=5.0):
        """Waits for `<work_directory>/<arm>.plant.sock` and connects to it."""
        path = Path(work_directory) / f"{arm}.plant.sock"
        deadline = time.monotonic() + timeout
        while True:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            try:
                sock.connect(str(path))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                sock.close()
                if time.monotonic() > deadline:
                    raise TimeoutError(f"no server socket at {path}") from None
                time.sleep(0.05)
        sock.settimeout(step_timeout)
        return cls(sock)

    def send(self, message):
        try:
            self.sock.sendall(encode(message))
        except (BrokenPipeError, ConnectionResetError) as error:
            raise PlantGone(str(error)) from error

    def read_step(self):
        try:
            line = self.reader.readline()
        except (ConnectionResetError, socket.timeout) as error:
            raise PlantGone(str(error)) from error
        if not line:
            raise PlantGone("the server closed the socket")
        return decode_step(line)

    def close(self):
        self.reader.close()
        self.sock.close()


# ---------------------------------------------------------------- the server files


def read_arm_config(work_directory, arm=None):
    """The arm that the server resolved from its profile.

    The server writes `.simulator-arms.json` (the arm names) and `<arm>.json` into its work
    directory before it listens (third_party/rua/docs/simulators.md, "Connect a simulator").
    Returns (arm name, configuration dictionary).
    """
    work_directory = Path(work_directory)
    names = json.loads((work_directory / ".simulator-arms.json").read_text())
    name = arm or names[0]
    if name not in names:
        raise KeyError(f"the server has no simulator arm {name!r}; it has {names}")
    return name, json.loads((work_directory / f"{name}.json").read_text())


# ---------------------------------------------------------------- the physics


def substeps(seconds, timestep):
    """How many physics steps one server step takes. Same rule as upstream sim_plant.py:183."""
    return max(1, round(seconds / timestep))


@dataclass
class MenagerieArm:
    """The Menagerie SO-101 with position actuators, driven by the steps of the server."""

    scene: Path = MENAGERIE_SCENE
    start_pose: tuple = REST_POSE
    start_gripper: float = 0.0
    load_slopes: tuple = None  # percent of rated load for each radian of target lead
    log: list = field(default_factory=list)

    def __post_init__(self):
        import mujoco

        self.mj = mujoco
        self.model = mujoco.MjModel.from_xml_path(str(self.scene))
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.qpos = [int(m.joint(j).qposadr[0]) for j in ARM_JOINTS]
        self.qvel = [int(m.joint(j).dofadr[0]) for j in ARM_JOINTS]
        self.act = [int(m.actuator(j).id) for j in ARM_JOINTS]
        self.gripper_qpos = int(m.joint(GRIPPER_JOINT).qposadr[0])
        self.gripper_act = int(m.actuator(GRIPPER_JOINT).id)
        self.site = int(m.site(TOOL_SITE).id)
        every = [*self.act, self.gripper_act]
        self.gains = (m.actuator_gainprm[every].copy(), m.actuator_biasprm[every].copy())
        self.every_actuator = every
        self.targets = None
        self.powered = True  # the model loads with its gains; the next line takes them away
        self.set_power(False)
        self.seconds = 0.0
        self.data.qpos[self.qpos] = self.start_pose
        self.data.qpos[self.gripper_qpos] = self.start_gripper
        self.data.ctrl[self.act] = self.start_pose
        self.data.ctrl[self.gripper_act] = self.start_gripper
        mujoco.mj_forward(m, self.data)

    @property
    def joint_names(self):
        return [*ARM_JOINTS, GRIPPER_JOINT]

    def set_power(self, powered):
        """Without power the actuators give no torque: gravity and friction move the arm."""
        if powered == self.powered:
            return
        gain, bias = self.gains
        scale = 1.0 if powered else 0.0
        self.model.actuator_gainprm[self.every_actuator] = gain * scale
        self.model.actuator_biasprm[self.every_actuator] = bias * scale
        self.powered = powered

    def apply(self, step):
        """Takes one step of the server: the power state and the position targets."""
        if len(step["positions"]) != len(self.act):
            raise ValueError(f"{len(step['positions'])} targets for {len(self.act)} actuators")
        self.set_power(step["powered"])
        if step["powered"]:
            self.targets = [float(v) for v in step["positions"]]
            self.data.ctrl[self.act] = self.targets
            if step["gripper_angle"] is not None:
                self.data.ctrl[self.gripper_act] = step["gripper_angle"]
        else:
            self.targets = None

    def advance(self, seconds):
        """Moves the physics forward by the duration of one server step."""
        count = substeps(seconds, self.model.opt.timestep)
        for _ in range(count):
            self.mj.mj_step(self.model, self.data)
        self.seconds += count * self.model.opt.timestep
        return count

    def efforts(self):
        """The load of each arm joint in percent of the rated load.

        With slopes: the SO-101 servo rule of the server profile. The load grows with the
        lead of the target over the joint and stops at 100 (upstream sim_plant.py:70-87).
        Without slopes: the actuator torque of MuJoCo against the rated torque.
        """
        positions = self.data.qpos[self.qpos]
        if self.load_slopes is None:
            return [min(100.0, 100.0 * abs(float(self.data.actuator_force[a])) / RATED_TORQUE) for a in self.act]
        if self.targets is None:
            return [0.0] * len(self.act)
        return [min(100.0, s * abs(t - float(p))) for s, t, p in zip(self.load_slopes, self.targets, positions)]

    def state(self):
        return state_message(
            self.data.qpos[self.qpos], self.data.qvel[self.qvel], self.efforts(), self.data.qpos[self.gripper_qpos]
        )

    def tool_position(self):
        """World position of the tool point, in meters."""
        return self.data.site_xpos[self.site].copy()

    def record(self, step):
        self.log.append(
            {
                "t": round(self.seconds, 6),
                "powered": bool(step["powered"]),
                "target": [float(v) for v in step["positions"]],
                "position": [float(v) for v in self.data.qpos[self.qpos]],
                "gripper": float(self.data.qpos[self.gripper_qpos]),
                "tool": [float(v) for v in self.tool_position()],
            }
        )


def tool_position_at(joints, scene=MENAGERIE_SCENE):
    """World position of the tool point of the Menagerie model at the given arm joints."""
    arm = MenagerieArm(scene=scene, start_pose=tuple(joints))
    return arm.tool_position()


# ---------------------------------------------------------------- the loop


def serve(link, arm, keep_log=True):
    """Answers the server until it closes the socket. Returns the number of steps."""
    link.send(hello_message(arm.joint_names, arm.state()))
    steps = 0
    try:
        while True:
            step = link.read_step()
            arm.apply(step)
            arm.advance(step["seconds"])
            if keep_log:
                arm.record(step)
            link.send(arm.state())
            steps += 1
    except PlantGone:
        return steps


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Serve the Menagerie SO-101 as the plant of a RUA server.")
    parser.add_argument("work_directory", help="the --work-directory of `hebbian-rua-server serve`")
    parser.add_argument("--arm", help="the arm name; default: the first arm of the server")
    parser.add_argument("--log", help="write the joint log of the run to this JSON file")
    args = parser.parse_args(argv)

    name, config = read_arm_config(args.work_directory, args.arm)
    arm = MenagerieArm(load_slopes=config.get("reported_load_percent_per_radian_of_lead"))
    if arm.joint_names != config["driven_joints"]:
        raise SystemExit(f"the server drives {config['driven_joints']}, the model has {arm.joint_names}")
    timeout = (config.get("sim_plant") or {}).get("reply_timeout_seconds", 5.0)
    link = PlantLink.connect(args.work_directory, name, step_timeout=max(timeout, 5.0) * 12)
    try:
        steps = serve(link, arm)
    finally:
        link.close()
    print(f"plant of arm {name}: {steps} steps, {arm.seconds:.2f} s of simulated time")
    if args.log:
        Path(args.log).write_text(json.dumps(arm.log))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
