"""A scripted agent in place of an LLM, and the MCP client that it uses.

An LLM agent on DimOS does three things in a loop: it reads the tool list, it calls one
tool, and it reads the answer. `ScriptedAgent` does the same with fixed rules. So each
test runs with no key and no network, and each run repeats exactly.

The agent talks JSON-RPC 2.0 through one function `send(request) -> response`. Two
functions exist: `mechanism.Endpoint.handle` (our model, in this process) and
`dimos_app.Session.send` (the MCP server of the real DimOS, over HTTP). The agent
cannot tell them apart. This is the point of a protocol.

Standard library only.
"""

import re
import time
from dataclasses import dataclass, field

REFUSAL = re.compile(r"^Cannot start '(\w+)': capability '(\w+)' is held by '(\w+)'\.")


@dataclass
class Answer:
    """The answer to one tool call, as the agent reads it."""

    text: str
    message: str = ""
    values: dict = field(default_factory=dict)
    skill_ms: float = 0.0  # the time that the skill itself reports
    round_trip_ms: float = 0.0  # the time from request to response, measured by the client
    is_error: bool = False
    refused: tuple = ()  # (tool, capability, holder) when the capability lock refused the call


class Client:
    """A minimal MCP client: `initialize`, `tools/list` and `tools/call`."""

    def __init__(self, send):
        self.send = send
        self._id = 0
        self.timings = []  # (method, tool name, round trip in ms, skill time in ms)

    def _request(self, method, params=None):
        self._id += 1
        request = {"jsonrpc": "2.0", "id": self._id, "method": method}
        if params is not None:
            request["params"] = params
        start = time.perf_counter()
        response = self.send(request)
        elapsed = (time.perf_counter() - start) * 1000.0
        if "error" in response:
            raise RuntimeError(f"{method}: {response['error']}")
        return response["result"], elapsed

    def initialize(self):
        result, elapsed = self._request("initialize")
        self.timings.append(("initialize", "", elapsed, 0.0))
        return result

    def tools(self):
        result, elapsed = self._request("tools/list")
        self.timings.append(("tools/list", "", elapsed, 0.0))
        return result["tools"]

    def call(self, name, **arguments):
        result, elapsed = self._request("tools/call", {"name": name, "arguments": arguments})
        text = result["content"][0]["text"]
        structured = result.get("structuredContent") or {}
        refused = REFUSAL.match(text)
        answer = Answer(
            text=text,
            message=structured.get("message", text),
            values=structured.get("metadata", {}),
            skill_ms=float(structured.get("duration_ms", 0.0)),
            round_trip_ms=elapsed,
            is_error=bool(result.get("isError", False)),
            refused=refused.groups() if refused else (),
        )
        self.timings.append(("tools/call", name, elapsed, answer.skill_ms))
        return answer


def stop_tool_of(holder, tools):
    """The tool that ends a background tool: `stop_x` for `start_x`, when the server lists it."""
    wanted = "stop_" + holder.removeprefix("start_")
    return wanted if any(tool["name"] == wanted for tool in tools) else None


class ScriptedAgent:
    """Moves the box to a goal azimuth with five rules. Each step is one tool call.

    rule       condition                                   tool
    observe    no fresh observation                        look
    clear      the lock refused the last call              the stop tool of the holder
    put down   the jaw holds the box                       place(command)
    fetch      the box is farther from the goal than tol   pick
    rest       the box is at the goal                      home, then stop

    After a `place` that misses, the agent corrects its command by the measured error.
    """

    def __init__(self, client, tolerance_deg=2.0, max_steps=24, max_places=3):
        self.client = client
        self.tolerance = tolerance_deg
        self.max_steps = max_steps
        self.max_places = max_places
        self.transcript = []

    def _act(self, rule, name, **arguments):
        answer = self.client.call(name, **arguments)
        self.transcript.append({
            "step": len(self.transcript) + 1, "rule": rule, "tool": name, "arguments": arguments,
            "answer": answer.text if not answer.values else answer.message, "values": answer.values,
            "refused": bool(answer.refused), "skill_ms": round(answer.skill_ms, 1),
            "round_trip_ms": round(answer.round_trip_ms, 2),
        })
        return answer

    def run(self, goal_azimuth_deg):
        """Returns a summary: success, the number of steps, the final error and the reason."""
        self.client.initialize()
        tools = self.client.tools()
        command, seen, places, reason = float(goal_azimuth_deg), None, 0, "step limit"
        while len(self.transcript) < self.max_steps:
            if seen is None:
                seen = self._act("observe", "look").values
                continue
            error = seen["box_azimuth_deg"] - goal_azimuth_deg
            if seen["holding"]:
                rule, name, arguments = "put down", "place", {"azimuth_deg": round(command, 2)}
            elif abs(error) > self.tolerance:
                if places >= self.max_places:
                    reason = "place limit"
                    break
                if places:
                    command -= error  # aim off by the error that the last place showed
                rule, name, arguments = "fetch", "pick", {}
            else:
                self._act("rest", "home")
                reason = "goal reached"
                break
            answer = self._act(rule, name, **arguments)
            if answer.refused:
                stop = stop_tool_of(answer.refused[2], tools)
                if stop is None:
                    reason = f"{answer.refused[2]} holds {answer.refused[1]} and has no stop tool"
                    break
                self._act("clear", stop)
            elif answer.is_error or "reason" in answer.values:
                reason = answer.values.get("reason", answer.text)
                break
            elif name == "place":
                places += 1
            seen = None  # each action makes the observation stale
        final = self.client.call("look").values
        final_error = final["box_azimuth_deg"] - goal_azimuth_deg
        success = bool(reason == "goal reached" and abs(final_error) <= self.tolerance and not final["holding"])
        return {
            "success": success, "reason": reason, "steps": len(self.transcript), "places": places,
            "refusals": sum(1 for step in self.transcript if step["refused"]),
            "goal_azimuth_deg": float(goal_azimuth_deg), "final_azimuth_deg": final["box_azimuth_deg"],
            "final_error_deg": round(final_error, 2),
        }
