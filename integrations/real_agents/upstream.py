# SPDX-License-Identifier: Apache-2.0
"""Loads single upstream files (MIT license) without installing the package. Used as an oracle."""
from __future__ import annotations

import ast
import contextlib
import functools
import importlib.util
import io
import subprocess
import sys
import types

from .tasks import UPSTREAM

GSPO_COMMIT = "23e70acbbb183f7eeedac3bfbefbfffba1c481e4"      # branch `gspo` on 2026-12-23
RL = "training/mcp_gspo/rl_runtime"


@functools.cache
def main_file(path: str) -> types.ModuleType:
    """A file of the checked-out commit, for example 'agents/common.py'."""
    name = "real_upstream_" + path.replace("/", "_").removesuffix(".py")
    spec = importlib.util.spec_from_file_location(name, UPSTREAM / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def rl_text(path: str) -> str:
    """A file of the RL branch, read from git. A shallow clone gets the commit first."""
    cmd = ["git", "-C", str(UPSTREAM), "show", f"{GSPO_COMMIT}:{path}"]
    got = subprocess.run(cmd, capture_output=True, text=True)
    if got.returncode:
        subprocess.run(["git", "-C", str(UPSTREAM), "fetch", "-q", "--depth", "1", "origin", GSPO_COMMIT], check=True)
        got = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return got.stdout


@functools.cache
def rl_file(name: str) -> types.ModuleType:
    """A module of the RL runtime that has no local imports: 'mcp_diff_reward' or 'ngrpo'."""
    module = types.ModuleType(f"real_upstream_{name}")
    sys.modules[module.__name__] = module
    exec(compile(rl_text(f"{RL}/{name}.py"), f"{RL}/{name}.py", "exec"), module.__dict__)
    return module


def quiet(fn, *args, **kwargs):
    """Upstream prints each reward event."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*args, **kwargs)


@functools.cache
def env_methods() -> types.SimpleNamespace:
    """The two methods of environment.py that rename objects. The file itself needs an MCP stack to import."""
    wanted = ("_build_uid_to_category_mapping", "_convert_world_graph_to_category")
    tree = ast.parse(rl_text(f"{RL}/environment.py"))
    body = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name in wanted]
    space = {"Dict": dict, "Any": object}
    exec(compile(ast.Module(body, []), f"{RL}/environment.py", "exec"), space)
    return types.SimpleNamespace(**{n: space[n] for n in wanted})


def to_categories(graph: dict, episode: dict, category: str) -> dict:
    """The graph as the upstream reward sees it. `episode`: the YAML episode. `category`: of the target."""
    env = env_methods()
    info = {"target_object": {"id": episode["target_object_id"], "category": category},
            "distractor_metadata": episode.get("obj_distractor_meta") or {}}
    holder = types.SimpleNamespace(uid_to_category=env._build_uid_to_category_mapping(None, info))
    return env._convert_world_graph_to_category(holder, graph)
