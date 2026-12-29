"""The table robot as two DimOS modules, and the blueprint that wires them.

This file needs DimOS (see the README, section 5). It holds what a robot team writes to
put its own robot behind DimOS:

    So101Skills   a Module. Its six `@skill` methods become MCP tools. It publishes the
                  joint state on a typed stream.
    JointLogger   a second Module. It declares an input stream with the same name and
                  type. DimOS connects the two streams; no line of ours names a topic.
    table_blueprint   the list of modules that makes one application.
    Session       builds the application, gives the address of its MCP server, stops it.

Upstream patterns that this file follows (third_party/dimos, commit c9c5595):
    dimos/agents/demos/demo_capabilities.py   skills, capabilities, background skills
    dimos/agents/conftest.py                  an agent that replays recorded model answers
"""

import json
import os
import socket
import time
import urllib.request
from pathlib import Path
import threading
from typing import Any

from dimos.agents.agent import Agent
from dimos.agents.annotation import skill
from dimos.agents.capabilities import CAP_MOVEMENT
from dimos.agents.mcp.mcp_server import McpServer
from dimos.agents.skill_result import SkillResult
from dimos.core.coordination.blueprints import autoconnect
from dimos.core.coordination.module_coordinator import ModuleCoordinator
from dimos.core.core import rpc
from dimos.core.global_config import global_config
from dimos.core.module import Module, ModuleConfig
from dimos.core.stream import In, Out
from dimos.core.transport_factory import make_transport
from dimos.msgs.sensor_msgs.JointState import JointState
from reactivex.disposable import Disposable

from integrations.dimos.skills import TableRobot
from integrations.dimos.world import JOINTS, PAN

HERE = Path(__file__).resolve().parent
FIXTURE = HERE / "fixtures" / "move_box.json"
SYSTEM_PROMPT = """You control one SO-101 arm on a table with one box.
Call `look` first. Move the box with `pick` and then `place`. Call `look` again to check the result.
A movement tool can answer "Cannot start ...". Then another tool holds the arm.
The answer says what to do: stop that tool, or wait a moment. Then call the movement tool again.
Report the measured azimuth of the box at the end. Do not ask for a next task.
"""


class TableConfig(ModuleConfig):
    box_azimuth_deg: float = 0.0  # where the box lies at the start, on the grasp circle


class So101Skills(Module):
    """The simulated SO-101 with one box. The physics runs inside this module."""

    config: TableConfig
    joint_state: Out[JointState]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._robot: TableRobot | None = None

    @rpc
    def start(self) -> None:
        super().start()
        self._robot = TableRobot(self.config.box_azimuth_deg, threaded=True, on_step=self._publish)

    @rpc
    def stop(self) -> None:
        if self._robot is not None:
            self._robot.close()
        super().stop()

    def _publish(self, world: Any) -> None:
        self.joint_state.publish(JointState(
            ts=time.time(), frame_id="so101", name=list(JOINTS),
            position=world.joint_positions(), velocity=world.joint_velocities(), effort=[],
        ))

    @skill
    def look(self) -> SkillResult:
        """Report where the box is, whether the jaw holds it and whether a sweep runs.

        Azimuth 0 is a fixed direction from the base. Positive angles turn counterclockwise, seen from above.
        `box_on_grasp_circle` must be true before `pick` can work.
        This tool moves nothing, so it also works during a sweep.
        """
        message, values = self._robot.look()
        return SkillResult(message=message, metadata=values)

    @skill(uses=[CAP_MOVEMENT])
    def pick(self) -> SkillResult:
        """Grasp the box where it lies on the table and lift it.

        It does not start when the jaw holds the box already, when the box lies off the grasp circle, or when the
        azimuth of the box is outside -100 to 100 degrees. The answer says whether the jaw holds the box after the lift.
        """
        message, values = self._robot.pick()
        return SkillResult(message=message, metadata=values)

    @skill(uses=[CAP_MOVEMENT])
    def place(self, azimuth_deg: float) -> SkillResult:
        """Carry the held box to the azimuth in degrees (-100 to 100), put it down and open the jaw.

        It does not start when the jaw holds no box or when the azimuth is out of range. The answer gives the measured
        azimuth of the box and its error from the target.
        """
        message, values = self._robot.place(azimuth_deg)
        return SkillResult(message=message, metadata=values)

    @skill(uses=[CAP_MOVEMENT])
    def home(self) -> SkillResult:
        """Move the arm to its home pose. A held box stays in the jaw."""
        message, values = self._robot.home()
        return SkillResult(message=message, metadata=values)

    @skill(uses=[CAP_MOVEMENT], lifecycle="background")
    def start_sweep(self) -> SkillResult:
        """Start a slow sweep of the pan joint that runs until stop_sweep.

        The sweep holds the arm. Until stop_sweep, a call of pick, place or home is refused.
        """
        self.start_tool("start_sweep")
        message, values = self._robot.start_sweep()
        return SkillResult(message=message, metadata=values)

    @skill
    def stop_sweep(self) -> SkillResult:
        """Stop the sweep of the pan joint, so that pick, place and home can run again."""
        message, values = self._robot.stop_sweep()
        self.stop_tool("start_sweep")
        return SkillResult(message=message, metadata=values)


class JointLogger(Module):
    """Counts the joint states that arrive on its input stream."""

    joint_state: In[JointState]

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._count = 0
        self._pan_min = 0.0
        self._pan_max = 0.0

    @rpc
    def start(self) -> None:
        super().start()
        self.register_disposable(Disposable(self.joint_state.subscribe(self._on_joint_state)))

    @rpc
    def stop(self) -> None:
        super().stop()

    def _on_joint_state(self, message: JointState) -> None:
        pan = float(message.position[PAN])
        self._pan_min = pan if self._count == 0 else min(self._pan_min, pan)
        self._pan_max = pan if self._count == 0 else max(self._pan_max, pan)
        self._count += 1

    @skill
    def joint_report(self) -> SkillResult:
        """Report how many joint states arrived on the stream and the range of the pan angle."""
        values = {"messages": self._count, "pan_min_rad": round(self._pan_min, 3), "pan_max_rad": round(self._pan_max, 3)}
        return SkillResult(message=f"{self._count} joint states arrived.", metadata=values)


def table_blueprint(box_azimuth_deg=0.0, mcp_port=9990, fixture=None, model=None):
    """The application: the robot, the logger, the MCP server and, on request, an agent.

    fixture   a JSON file of recorded model answers. The DimOS agent replays them; no key, no network.
    model     the name of a real model, for example "ollama:qwen3:8b". The agent then calls
              that provider. An OpenAI model reads OPENAI_API_KEY from the environment.
    """
    parts = [
        So101Skills.blueprint(box_azimuth_deg=box_azimuth_deg),
        JointLogger.blueprint(),
        McpServer.blueprint(port=mcp_port),
    ]
    if fixture is not None or model is not None:
        options = {"system_prompt": SYSTEM_PROMPT}
        if fixture is not None:
            options["model_fixture"] = str(fixture)
        if model is not None:
            options["model"] = model
        parts.append(Agent.blueprint(**options))
    return autoconnect(*parts)


def free_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def post(url, request, timeout=120.0):
    """Sends one JSON-RPC request to an MCP server over HTTP and returns the response."""
    data = json.dumps(request).encode()
    call = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(call, timeout=timeout) as answer:
        body = answer.read()
    return json.loads(body) if body else None


def refuse_system_changes(transport):
    """Stops before DimOS changes the system.

    DimOS checks the host when it builds a blueprint. When a check fails and no terminal
    is present, it runs the fix with `sudo` and does not ask
    (dimos/protocol/service/system_configurator/base.py:90-125, dimos/utils/prompt.py:27-38).
    This lesson never changes a host. It runs the same checks first and stops with the reason.
    Under pytest upstream skips its checks, so this guard does the same.
    """
    if os.environ.get("PYTEST_VERSION"):
        return
    from dimos.protocol.service.system_configurator.lcm_config import lcm_configurators
    from dimos.protocol.service.system_configurator.zenoh_config import zenoh_configurators

    checks = lcm_configurators() if transport == "lcm" else zenoh_configurators()
    failing = [check for check in checks if not check.check()]
    if failing:
        reasons = "\n".join(filter(None, (check.explanation() for check in failing)))
        raise RuntimeError(f"DimOS wants to change this host for the transport {transport!r}:\n{reasons}\n"
                           "Use the other transport, or make these changes yourself.")


class Session:
    """Runs the table application for the time of one `with` block.

    transport  the pub/sub back end of DimOS: "zenoh" (the default of upstream) or "lcm".
    """

    def __init__(self, box_azimuth_deg=0.0, fixture=None, model=None, transport="zenoh"):
        self.port = free_port()
        self.url = f"http://127.0.0.1:{self.port}/mcp"
        self.blueprint = table_blueprint(box_azimuth_deg, self.port, fixture, model)
        self.transport = transport
        self.coordinator = None
        self.history = []  # each message of the agent: the model answers and the tool answers
        self.build_s = None
        self._news = threading.Condition()
        self._sidecars, self._unsubscribe = [], []
        self._with_agent = fixture is not None or model is not None

    def __enter__(self):
        # A private Zenoh domain keeps this run apart from other DimOS runs on the same host.
        global_config.update(viewer="none", transport=self.transport, zenoh_domain=f"imv-{os.getpid()}-{self.port}")
        refuse_system_changes(self.transport)
        if self._with_agent:  # listen on the output stream of the agent before the agent starts
            sidecar = make_transport("agent")
            self._sidecars.append(sidecar)
            self._unsubscribe.append(sidecar.subscribe(self._on_agent_message))
        start = time.perf_counter()
        self.coordinator = ModuleCoordinator.build(self.blueprint)
        self._wait_for_server()
        self.build_s = time.perf_counter() - start
        return self

    def _on_agent_message(self, message):
        with self._news:
            self.history.append(message)
            self._news.notify_all()

    def ask(self, text, timeout=120.0):
        """Sends one human message to the agent. Returns its messages up to the final answer."""
        first = len(self.history)
        call = {"name": "agent_send", "arguments": {"message": text}}
        self.send({"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": call})

        def final_answer_arrived():
            return any(type(m).__name__ == "AIMessage" and not getattr(m, "tool_calls", None)
                       for m in self.history[first:])

        with self._news:
            if not self._news.wait_for(final_answer_arrived, timeout):
                raise TimeoutError(f"the agent gave no final answer in {timeout} s")
            return list(self.history[first:])

    def _wait_for_server(self, timeout=60.0):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                answer = post(self.url, {"jsonrpc": "2.0", "id": 0, "method": "tools/list"}, timeout=5.0)
                if answer and len(answer["result"]["tools"]) >= 7:
                    return
            except (OSError, KeyError):
                pass
            time.sleep(0.2)
        raise TimeoutError(f"the MCP server at {self.url} did not list the tools in {timeout} s")

    def send(self, request):
        return post(self.url, request)

    def __exit__(self, *error):
        if self.coordinator is not None:
            self.coordinator.stop()
        for sidecar in self._sidecars:
            sidecar.stop()
        for unsubscribe in self._unsubscribe:
            unsubscribe()
        return False


if __name__ == "__main__":
    # Run the application until Ctrl-C, for the `dimos mcp` commands of upstream or an MCP client.
    blueprint = table_blueprint(
        box_azimuth_deg=float(os.environ.get("BOX_AZIMUTH_DEG", "0")),
        mcp_port=int(os.environ.get("MCP_PORT", "9990")),
        model=os.environ.get("DIMOS_AGENT_MODEL"),
    )
    global_config.update(viewer="none")
    refuse_system_changes(global_config.transport)
    ModuleCoordinator.build(blueprint).loop()
