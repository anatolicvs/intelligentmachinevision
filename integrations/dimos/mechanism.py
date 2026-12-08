"""A small model of the path that DimOS puts between an agent and a robot.

DimOS is large. The path of one tool call through it is short: four parts. This file
rebuilds these four parts in plain Python, with the standard library only, so that you
can read them in one sitting and run them with no DimOS on the machine.

    part                      upstream file (third_party/dimos, commit c9c5595)
    1. the mark `skill`        dimos/agents/annotation.py:126-153
    2. the tool record         dimos/core/module.py:529-558
    3. the capability lock     dimos/agents/capabilities.py:52-139
    4. the three RPC methods   dimos/agents/mcp/mcp_server.py:92-272

No line of upstream code is in this file. The tests compare each part with the real
DimOS: live when DimOS is on the machine, and against recorded answers when it is not.

What this model leaves out: processes and transports. In DimOS each module lives in a
worker process, and the call crosses a network bus. Here each call is a function call.
"""

import inspect
import json
import threading
import time
import uuid
from dataclasses import dataclass, field

CAP_MOVEMENT = "movement"  # the one capability that upstream declares (capabilities.py:37)
LIFECYCLES = ("instant", "background")
PROTOCOL_VERSION = "2025-11-25"  # the MCP version that upstream answers with (mcp_server.py:96)
JSON_TYPES = {str: "string", float: "number", int: "integer", bool: "boolean"}

_context = threading.local()


# ---------------------------------------------------------------- part 1: the mark


def skill(func=None, *, uses=None, lifecycle="instant"):
    """Marks a method as a tool that an agent may call.

    uses       the capabilities that the skill occupies while it runs, for example
               ["movement"]. Two different skills cannot hold one capability at one time.
    lifecycle  "instant": the work is done when the method returns.
               "background": the method starts work and returns early. The capability
               stays taken until the skill calls `stop_tool`.
    """
    if lifecycle not in LIFECYCLES:
        raise ValueError(f"lifecycle must be one of {LIFECYCLES}, got {lifecycle!r}")

    def mark(f):
        f.__skill__ = True
        f.__skill_uses__ = list(uses or []) if func is None else []
        f.__skill_lifecycle__ = lifecycle if func is None else "instant"
        return f

    return mark(func) if func is not None else mark


@dataclass
class Report:
    """What one skill call did, written for the agent: one sentence and plain values."""

    message: str = ""
    metadata: dict = field(default_factory=dict)
    duration_ms: float = 0.0

    def to_json(self):
        payload = {"message": self.message, "duration_ms": round(self.duration_ms, 1)}
        if self.metadata:
            payload["metadata"] = self.metadata
        return payload


# ---------------------------------------------------------------- part 2: the tool record


@dataclass(frozen=True)
class Tool:
    """One skill as the agent sees it: a name, a text and the shape of its arguments."""

    name: str
    description: str
    input_schema: dict
    uses: tuple = ()
    lifecycle: str = "instant"

    def listing(self):
        """The entry of this tool in the answer to `tools/list`."""
        entry = {"name": self.name, "inputSchema": self.input_schema}
        if self.description:
            entry["description"] = self.description
        if self.uses or self.lifecycle != "instant":
            entry["_meta"] = {"dimos/uses": list(self.uses), "dimos/lifecycle": self.lifecycle}
        return entry


def tool_record(method):
    """Builds the tool record of one bound skill method from its signature and its text.

    The agent never sees the code of a skill. It sees this record. So a skill without a
    docstring or without type hints is a tool that the agent cannot use well.
    """
    if not inspect.getdoc(method):
        raise ValueError(f"the skill {method.__name__} has no docstring")
    properties, required = {}, []
    for name, parameter in inspect.signature(method).parameters.items():
        if parameter.annotation not in JSON_TYPES:
            raise TypeError(f"{method.__name__}({name}): use str, float, int or bool")
        entry = {}
        if parameter.default is not inspect.Parameter.empty:
            entry["default"] = parameter.default
        else:
            required.append(name)
        entry["title"] = name.replace("_", " ").title()
        entry["type"] = JSON_TYPES[parameter.annotation]
        properties[name] = entry
    schema = {"properties": properties}
    if required:
        schema["required"] = required
    schema["type"] = "object"
    return Tool(method.__name__, inspect.getdoc(method), schema,
                tuple(method.__skill_uses__), method.__skill_lifecycle__)


def skills_of(container):
    """The bound skill methods of one object, by name."""
    names = [n for n in dir(type(container)) if getattr(inspect.getattr_static(type(container), n), "__skill__", False)]
    return {name: getattr(container, name) for name in names}


# ---------------------------------------------------------------- part 3: the capability lock


class CapabilityLock:
    """Who holds which capability. Each capability has at most one holder.

    Three rules, the same as upstream:
      1. `acquire` takes all capabilities of a call or none of them.
      2. A second call of the same tool takes the hold over. A different tool gets a refusal.
      3. `release` needs the token of the call that holds. An old token frees nothing.
    Upstream also waits up to 30 s for a holder that ends by itself. This model does not
    wait: its calls run one after the other.
    """

    def __init__(self):
        self._holders = {}  # capability -> (tool name, token)
        self._lock = threading.Lock()

    def acquire(self, capabilities, tool_name, token):
        """Returns None when the call may run, or (capability, holder) of the first conflict."""
        with self._lock:
            for capability in capabilities:
                holder = self._holders.get(capability)
                if holder is not None and holder[0] != tool_name:
                    return capability, holder[0]
            for capability in capabilities:
                self._holders[capability] = (tool_name, token)
            return None

    def release(self, token):
        """Frees each capability that this token holds. Returns their names."""
        with self._lock:
            freed = [c for c, holder in self._holders.items() if holder[1] == token]
            for capability in freed:
                del self._holders[capability]
            return freed

    def snapshot(self):
        with self._lock:
            return {capability: holder[0] for capability, holder in self._holders.items()}


# ---------------------------------------------------------------- part 4: the three RPC methods


def refusal_text(name, capability, holder, holder_lifecycle):
    """The answer to a call that the lock refuses. The words are those of upstream."""
    if holder_lifecycle == "background":
        advice = "Call the appropriate stop tool first, then retry."
    else:
        advice = "It is taking longer than expected; wait a moment and then retry."
    return f"Cannot start '{name}': capability '{capability}' is held by '{holder}'. {advice}"


class Endpoint:
    """Answers JSON-RPC 2.0 requests for the skills of some objects, as the MCP server of DimOS does.

    enforce  False switches the capability lock off. Use it only to see what the lock prevents.
    """

    def __init__(self, *containers, enforce=True):
        self.methods, self.tools = {}, {}
        for container in containers:
            for name, method in skills_of(container).items():
                self.methods[name] = method
                self.tools[name] = tool_record(method)
            container.host = self
        self.lock = CapabilityLock()
        self.enforce = enforce
        self.background = {}  # tool name -> token of the call that started it
        self.log = []  # one row for each tools/call: name, outcome, capability state

    # A background skill tells the endpoint when its work starts and when it ends.

    def start_tool(self, name):
        self.background[name] = getattr(_context, "token", None)

    def stop_tool(self, name):
        token = self.background.pop(name, None)
        if token is not None:
            self.lock.release(token)

    def handle(self, request):
        """One request in, one response out. A request without `id` gets no response."""
        if "id" not in request:
            return None
        request_id, method = request.get("id"), request.get("method", "")
        params = request.get("params") or {}
        if method == "initialize":
            return _result(request_id, {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}, "logging": {}},
                "serverInfo": {"name": "dimensional", "version": "1.0.0"},
            })
        if method == "tools/list":
            return _result(request_id, {"tools": [tool.listing() for tool in self.tools.values()]})
        if method == "tools/call":
            return self._call(request_id, params)
        return {"jsonrpc": "2.0", "id": request_id, "error": {"code": -32601, "message": f"Unknown: {method}"}}

    def _call(self, request_id, params):
        name, arguments = params.get("name", ""), params.get("arguments") or {}
        method, tool = self.methods.get(name), self.tools.get(name)
        if method is None:
            self.log.append({"tool": name, "outcome": "not found"})
            return _text(request_id, f"Tool not found: {name}", error=True)
        token = uuid.uuid4().hex
        if tool.uses and self.enforce:
            conflict = self.lock.acquire(list(tool.uses), name, token)
            if conflict is not None:
                capability, holder = conflict
                self.log.append({"tool": name, "outcome": "refused", "held": self.lock.snapshot()})
                return _text(request_id, refusal_text(name, capability, holder, self.tools[holder].lifecycle))
        _context.token = token
        start = time.monotonic()
        held = bool(tool.uses) and self.enforce
        try:
            try:
                answer = method(**arguments)
            except Exception as error:  # the agent gets the fault as text and decides what to do
                self.log.append({"tool": name, "outcome": "error"})
                return _text(request_id, f"Error running tool '{name}': {type(error).__name__}: {error}", error=True)
            if tool.lifecycle == "background":
                held = False  # the hold lives until stop_tool
        finally:
            _context.token = None
            if held:
                self.lock.release(token)
        self.log.append({"tool": name, "outcome": "done", "held": self.lock.snapshot()})
        if isinstance(answer, Report):
            answer.duration_ms = (time.monotonic() - start) * 1000.0
            structured = answer.to_json()
            content = [{"type": "text", "text": json.dumps(structured)}]
            return _result(request_id, {"content": content, "structuredContent": structured})
        return _text(request_id, str(answer))


def _result(request_id, result):
    return {"jsonrpc": "2.0", "id": request_id, "result": result}


def _text(request_id, text, error=False):
    result = {"content": [{"type": "text", "text": text}]}
    if error:
        result["isError"] = True
    return _result(request_id, result)
