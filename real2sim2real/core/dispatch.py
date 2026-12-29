"""Run one plugin on one scene, in its own environment, and record the run in the manifest.

Plugins never write the manifest: the dispatcher records each run. A plugin in the calling environment runs in the
same process; any other plugin runs as `python -m real2sim2real.core.worker` with the interpreter
of its environment. Both paths write `result.json` into the run folder; the second one also
writes `log.txt` there.
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from .bundle import SceneBundle, StageRecord
from .registry import REPO_DIR, PluginSpec, Registry


def _git_head(path: Path) -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(path), "rev-parse", "--short=12", "HEAD"],
                             capture_output=True, text=True, timeout=10)
        return out.stdout.strip() or None
    except (OSError, subprocess.TimeoutExpired):
        return None


def call_entry(entry: str, scene: Path, out: Path, params: dict) -> dict:
    module, _, fn = entry.partition(":")
    result = getattr(importlib.import_module(module), fn)(scene=scene, out=out, params=params)
    if not isinstance(result, dict):
        raise TypeError(f"{entry} returned {type(result).__name__}, expected dict")
    return result


def run(scene: SceneBundle, plugin: str | PluginSpec, params: dict | None = None,
        registry: Registry | None = None, select: bool = True, timeout: float | None = None) -> dict:
    """Run `plugin` on `scene`. Returns the plugin result. Raises RuntimeError when the plugin fails."""
    registry = registry or Registry.load()
    spec = plugin if isinstance(plugin, PluginSpec) else registry.get(plugin)
    params = {**spec.defaults, **(params or {})}
    out = scene.stage_dir(spec.stage, spec.name)
    meta = scene.run_dir(spec.stage, spec.name)
    out.mkdir(parents=True, exist_ok=True)
    meta.mkdir(parents=True, exist_ok=True)
    code = {"repository": _git_head(REPO_DIR)}
    if spec.upstream:
        code["upstream"] = {spec.upstream: _git_head(REPO_DIR / "third_party" / spec.upstream)}
    scene.add_record(StageRecord(stage=spec.stage, plugin=spec.name, status="running", params=params,
                                 started=time.time(), env=spec.env, code=code))
    interpreter = registry.envs[spec.env].interpreter()
    log = meta / "log.txt"
    try:
        if interpreter is None:
            result = call_entry(spec.entry, scene.root, out, params)
            (meta / "result.json").write_text(json.dumps(result, indent=2) + "\n")
        else:
            if not Path(interpreter).exists():
                raise FileNotFoundError(f"environment {spec.env!r}: no interpreter at {interpreter}; "
                                        f"install it with {registry.envs[spec.env].install or 'its install script'}")
            cmd = [interpreter, "-m", "real2sim2real.core.worker", "--entry", spec.entry, "--scene",
                   str(scene.root), "--out", str(out), "--meta", str(meta), "--params", json.dumps(params)]
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_DIR), os.environ.get("PYTHONPATH", "")])}
            with open(log, "w") as f:
                proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, cwd=REPO_DIR, env=env, timeout=timeout)
            if proc.returncode != 0:
                raise RuntimeError(f"worker exit code {proc.returncode}; see {log}")
            result = json.loads((meta / "result.json").read_text())
    except Exception as exc:  # record the failure, then re-raise
        scene.update_last(spec.stage, spec.name, status="failed", finished=time.time(),
                          error="".join(traceback.format_exception_only(type(exc), exc)).strip())
        raise RuntimeError(f"{spec.name} failed on {scene.root}: {exc}") from exc
    scene.update_last(spec.stage, spec.name, status="done", finished=time.time(), result=result)
    if select:
        scene.select(spec.stage, spec.name)
    return result

