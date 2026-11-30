"""Lesson 00, setup: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 00
Read README.md of this folder first. The functions match solution.py one to one.
Use the standard library only: probe() also runs in the environments newton, ros and pai.
Do not use the package `packaging` in Ex 3: the tests use it as the independent oracle (lesson.toml, [forbid]).
"""

from __future__ import annotations

import importlib.metadata  # noqa: F401
import importlib.util  # noqa: F401
import os  # noqa: F401
import pathlib  # noqa: F401
import platform  # noqa: F401
import re  # noqa: F401
import site  # noqa: F401
import sys  # noqa: F401

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: the record of an environment
def probe(dists: list[str]) -> dict:
    """Ex 1: the record of this interpreter. Return a dict with these keys:

    "python"      platform.python_version()
    "prefix"      the environment folder: sys.prefix, resolved, as a string
    "nousersite"  the value of the variable PYTHONNOUSERSITE (None if it is not set)
    "user_site"   site.ENABLE_USER_SITE as a bool: does Python search the user site folder?
    "packages"    {dist: {"version": ..., "file": ..., "inside": ...}} for each distribution name in `dists`
        version   importlib.metadata.version(dist), None if it is not installed
        file      where `import MODULE` would load the module from, without importing it:
                  importlib.util.find_spec(MODULE).origin; helpers.MODULES maps a distribution to its module
                  ("usd-core" -> "pxr"). None if the module is not found.
        inside    True if `file` lies inside the prefix, False if not, None without a file
    """
    raise NotImplementedError("lesson 00, Ex 1: probe")


def drift(record: dict, locked: dict[str, str]) -> list[str]:
    """Ex 1: the distributions of record["packages"] whose import does not match the lock, sorted by name.

    locked maps a package name of pixi.lock to its version (helpers.lock_versions). helpers.LOCK_NAMES maps a
    distribution to its name in the lock ("rclpy" -> "ros2-rclpy").
    A distribution drifts if its version differs from the locked version, or if it loads from outside the
    environment ("inside" is False). A distribution that is neither installed nor locked does not drift.
    """
    raise NotImplementedError("lesson 00, Ex 1: drift")


# ---------------------------------------------------------------- Ex 2: the record of a run
def check_command(example: str, device: str) -> list[str]:
    """Ex 2: the arguments after `python` that run a Newton example as its own test.

    Run the module newton.examples with the example name. Three switches: no window (the viewer "null"),
    test mode on, and the Warp device pinned to `device`. Keep the default number of frames.
    Example: check_command("basic_pendulum", "cpu")[:3] == ["-m", "newton.examples", "basic_pendulum"].
    """
    raise NotImplementedError("lesson 00, Ex 2: check_command")


def read_run(log: str) -> dict:
    """Ex 2: the record of one run, read from its log. Return a dict with these keys:

    "warp"         the Warp version of the line "Warp 1.19.0 initialized:" (None if there is no such line)
    "devices"      the device names of the "Devices:" block, in order: "cpu", "cuda:0", ...
    "modules"      the number of lines "Module NAME HASH load on device 'DEV' took T ms  (HOW)"
    "compiled"     how many of them end in (compiled); "cached": how many end in (cached)
    "compile_ms"   the sum of T over the compiled modules, rounded to 0.01 ms
    "load_device"  DEV if all module lines name the same device, "mixed" if not, None without module lines
    """
    raise NotImplementedError("lesson 00, Ex 2: read_run")


# ---------------------------------------------------------------- Ex 3: which wheels this host accepts
def installable(wheel: str, supported: list[str]) -> bool:
    """Ex 3: True if one tag of the wheel file name is in `supported` (strings "python-abi-platform").

    helpers.parse_wheel(wheel)[3] gives the tags of the file name; supported comes from helpers.host_tags().
    """
    raise NotImplementedError("lesson 00, Ex 3: installable")


def blocking_parts(wheel: str, supported: list[str]) -> list[str]:
    """Ex 3: the parts that stop the wheel on this host: a sublist of ["python", "platform"], in this order.

    [] for an installable wheel. For a refused wheel:
    "python"    no supported tag has the python tag together with the ABI tag of the wheel
    "platform"  no supported tag has the platform tag of the wheel
    A wheel with several tags (py2.py3-none-any) passes a part if one of its tags passes it.
    """
    raise NotImplementedError("lesson 00, Ex 3: blocking_parts")
