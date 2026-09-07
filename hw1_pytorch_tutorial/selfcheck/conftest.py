"""Pytest wiring for the hw1 self-check harness.

Reading the results
-------------------
    PASSED   your implementation is correct
    FAILED   you implemented it, but it is wrong -- read the assertion message
    SKIPPED  still a TODO, you have not written it yet

So a fresh notebook is "all skipped", and you are done when nothing is skipped
and nothing is failed.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import nbload  # noqa: E402

MANIFEST = json.loads((HERE / "todo_manifest.json").read_text())
_LOADED: dict[str, nbload.Notebook] = {}


def _nb(name: str) -> nbload.Notebook:
    if name not in _LOADED:
        _LOADED[name] = nbload.load(name)
    return _LOADED[name]


@pytest.fixture(scope="session")
def ex1():
    return _nb("ex1")


@pytest.fixture(scope="session")
def ex2():
    return _nb("ex2")


@pytest.fixture(scope="session")
def ex3():
    return _nb("ex3")


@pytest.fixture(scope="session")
def ex4():
    return _nb("ex4")


@pytest.fixture(autouse=True)
def _deterministic():
    """Every test starts from the same RNG state, so failures are reproducible."""
    import torch

    torch.manual_seed(0)


@pytest.hookimpl(hookwrapper=True, tryfirst=True)
def pytest_runtest_makereport(item, call):
    """A half-written function that still raises NotImplementedError is a TODO, not a failure."""
    outcome = yield
    report = outcome.get_result()
    if call.when == "call" and call.excinfo is not None:
        if call.excinfo.errisinstance(NotImplementedError):
            report.outcome = "skipped"
            report.longrepr = (str(item.fspath), item.location[1] or 0, "TODO: raises NotImplementedError")
            report.wasxfail = ""


def pytest_terminal_summary(terminalreporter):
    """Print a per-exercise progress bar, so you can see how far through you are."""
    tr = terminalreporter
    tr.write_sep("=", "hw1 progress", bold=True)
    grand_done = grand_total = 0
    for ex, todos in MANIFEST.items():
        nb = _LOADED.get(ex)
        if nb is None:
            continue
        done = sum(1 for s in todos if s in nb.ns and not nb.is_stub(s))
        total = len(todos)
        grand_done += done
        grand_total += total
        width = 28
        filled = round(width * done / total) if total else 0
        bar = "#" * filled + "." * (width - filled)
        colour = {"green": True} if done == total else ({"yellow": True} if done else {})
        tr.write(f"  {ex}  [{bar}] {done:>2}/{total:<2} implemented", **colour)
        remaining = [s for s in todos if s in nb.ns and nb.is_stub(s)]
        missing = [s for s in todos if s not in nb.ns]
        if missing:
            tr.write(f"   !! renamed/deleted: {', '.join(missing)}", red=True)
        tr.write("\n")
        if remaining:
            tr.write(f"        next up: {', '.join(remaining[:4])}"
                     + (f" (+{len(remaining) - 4} more)" if len(remaining) > 4 else "") + "\n")
    if grand_total:
        tr.write(f"  total  {grand_done}/{grand_total} TODOs implemented\n",
                 bold=True, green=grand_done == grand_total)
