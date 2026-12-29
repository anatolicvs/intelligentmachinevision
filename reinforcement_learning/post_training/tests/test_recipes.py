"""The environment of the tool recipe, with the mistakes that a small model makes."""

import asyncio
import json

import pytest

from post_training_cookbook.envs.tool_use_game import TOOL_USE_GAME_TASKS
from recipes import tool_env


def call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [
        {"id": "1", "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


@pytest.mark.parametrize("name, arguments", [("lookup", {}), ("lookup", {"name": "x"}), ("calculator", {}),
                                             ("calculator", {"expression": 3}), ("calculator", {"expression": "1/0"}),
                                             ("lookup", ["x"])])
def test_a_wrong_tool_call_gets_an_error_text(name, arguments):
    async def episode():
        env = tool_env()
        await env.reset(TOOL_USE_GAME_TASKS[0])
        result = await env.step(call(name, arguments))
        return result, env.messages[-1]

    result, answer = asyncio.run(episode())
    assert not result.terminated and result.reward == 0.0
    assert answer["role"] == "tool" and answer["content"].startswith(f"{name}_error")


def test_a_right_tool_call_is_unchanged():
    async def episode():
        env = tool_env()
        task = TOOL_USE_GAME_TASKS[0]
        await env.reset(task)
        key, value = next(iter(task.metadata["facts"].items()))
        await env.step(call("lookup", {"key": key}))
        first = env.messages[-1]["content"]
        await env.step(call("calculator", {"expression": "2*(3+4)"}))
        return value, first, env.messages[-1]["content"], [t["name"] if "name" in t else t["function"]["name"] for t in env.tool_specs]

    value, looked_up, product, names = asyncio.run(episode())
    assert looked_up == value and product == "14"
    assert names == ["list_fact_keys", "lookup", "calculator"]
