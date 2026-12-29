"""Lesson 00, setup: our reference solution (ours).

Same functions as exercise.py. Standard library only: probe() runs in every lesson environment.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os
import pathlib
import platform
import re
import site
import sys

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: the record of an environment
def probe(dists: list[str]) -> dict:
    """Ex 1: the record of this interpreter (see exercise.py for the keys)."""
    prefix = pathlib.Path(sys.prefix).resolve()
    record = {"python": platform.python_version(), "prefix": str(prefix),
              "nousersite": os.environ.get("PYTHONNOUSERSITE"), "user_site": bool(site.ENABLE_USER_SITE),
              "packages": {}}
    for dist in dists:
        try:
            version = importlib.metadata.version(dist)
        except importlib.metadata.PackageNotFoundError:
            version = None
        spec = importlib.util.find_spec(helpers.MODULES.get(dist, dist))
        file = None
        if spec is not None:
            file = spec.origin if spec.origin not in (None, "namespace") else \
                next(iter(spec.submodule_search_locations or []), None)
        inside = None if file is None else pathlib.Path(file).resolve().is_relative_to(prefix)
        record["packages"][dist] = {"version": version, "file": file, "inside": inside}
    return record


def drift(record: dict, locked: dict[str, str]) -> list[str]:
    """Ex 1: the distributions whose import does not match pixi.lock, sorted."""
    out = []
    for dist, info in record["packages"].items():
        want = locked.get(helpers.LOCK_NAMES.get(dist, dist))
        if info["version"] is None and want is None:
            continue                                   # not part of this environment
        if info["version"] != want or info["inside"] is False:
            out.append(dist)
    return sorted(out)


# ---------------------------------------------------------------- Ex 2: the record of a run
def check_command(example: str, device: str) -> list[str]:
    """Ex 2: the arguments after `python` that run a Newton example as its own test, headless, on one device."""
    return ["-m", "newton.examples", example, "--viewer", "null", "--test", "--device", device]


_MODULE = re.compile(r"^Module (\S+) \S+ load on device '([^']+)' took ([\d.]+) ms\s+\((cached|compiled)\)", re.M)


def read_run(log: str) -> dict:
    """Ex 2: the record of one run, read from its log (see exercise.py for the keys)."""
    version = re.search(r"^Warp (\S+) initialized", log, re.M)
    devices, in_devices = [], False
    for line in log.splitlines():
        if line.strip() == "Devices:":
            in_devices = True
            continue
        if in_devices:
            m = re.match(r'^\s+"([^"]+)"\s*:', line)
            if m is None:
                in_devices = False
            else:
                devices.append(m.group(1))
    loads = _MODULE.findall(log)
    used = sorted({device for _, device, _, _ in loads})
    compiled = [float(ms) for _, _, ms, how in loads if how == "compiled"]
    return {"warp": version.group(1) if version else None, "devices": devices, "modules": len(loads),
            "compiled": len(compiled), "cached": len(loads) - len(compiled),
            "compile_ms": round(sum(compiled), 2),
            "load_device": used[0] if len(used) == 1 else ("mixed" if used else None)}


# ---------------------------------------------------------------- Ex 3: which wheels this host accepts
def _parts(tag: str) -> tuple[str, str, str]:
    py, abi, plat = tag.split("-")
    return py, abi, plat


def installable(wheel: str, supported: list[str]) -> bool:
    """Ex 3: True if one tag of the wheel file name is in `supported`."""
    host = set(supported)
    return any(tag in host for tag in helpers.parse_wheel(wheel)[3])


def blocking_parts(wheel: str, supported: list[str]) -> list[str]:
    """Ex 3: the parts that stop the wheel here, a sublist of ["python", "platform"]."""
    if installable(wheel, supported):
        return []
    host = [_parts(t) for t in supported]
    pairs = {(py, abi) for py, abi, _ in host}
    platforms = {plat for _, _, plat in host}
    tags = [_parts(t) for t in helpers.parse_wheel(wheel)[3]]
    out = []
    if not any((py, abi) in pairs for py, abi, _ in tags):
        out.append("python")
    if not any(plat in platforms for _, _, plat in tags):
        out.append("platform")
    return out
