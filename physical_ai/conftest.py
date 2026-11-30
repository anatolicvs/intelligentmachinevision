"""Test setup of physical_ai/ (ours). Standard library only at import time.

Fixtures
  mod      the module under test of the lesson that holds the test file: solution.py, or exercise.py with
           PAI_TARGET=exercise
  lesson   the lesson folder (pathlib.Path)
  rng      a NumPy generator, seeded from the test name (course.seed): the same numbers on every run
Markers (the resources that a test needs)
  private              the private copy third_party/_web/physical_ai/; arguments: pages "folder/page" (optional)
  data("lessonNN/f")   files below $IMV_DATA/physical_ai/; no argument: the data folder of the lesson
  gpu                  a CUDA device with compute capability 8.0 or higher (keyword min_cc=(major, minor))
  oracle("name")       an extra interpreter: a pixi environment ("pixi:newton"), "isaaclab", "venv:REL" or
                       PAI_ORACLE_<NAME>; see course.interpreter()
  slow                 more than 60 s; `check.py run --quick` deselects it
A missing resource skips the test. In strict mode (PAI_STRICT=1) it fails the test, and so does any other skip.
A test that stops at NotImplementedError (in the test or in a fixture) is reported as skipped with the reason
"OPEN: ...". check.py counts it as an open task, not as a failure.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.dont_write_bytecode = True

from physical_ai import course  # noqa: E402

MARKER_HELP = {
    "private": "needs the private copy third_party/_web/physical_ai/; arguments: pages 'folder/page'",
    "data": "data(*paths): needs files below $IMV_DATA/physical_ai/ (no argument: the lesson data folder)",
    "gpu": "gpu(min_cc=(8, 0)): needs a CUDA device; check.py deselects it in CPU runs",
    "oracle": "oracle(name): needs an extra interpreter, see course.interpreter()",
    "slow": "takes more than 60 s; check.py run --quick deselects it",
}


def pytest_configure(config):
    for name, text in MARKER_HELP.items():
        config.addinivalue_line("markers", f"{name}: {text}")


def missing_resources(item) -> list[str]:
    """The resources that the markers of a test name and that this machine does not have."""
    missing = []
    for mark in item.iter_markers("private"):
        if not course.have_private():
            missing.append(f"private copy {course.MIRROR.relative_to(course.REPO)}")
        for page in mark.args:
            folder, _, name = str(page).partition("/")
            if course.have_private() and not course.page_path(folder, name).is_file():
                missing.append(f"private page {page}")
    for mark in item.iter_markers("data"):
        paths = [course.data_root() / str(p) for p in mark.args] or [course.data_dir(item.path)]
        for p in paths:
            if not p.exists() or (p.is_dir() and not any(p.iterdir())):
                missing.append(f"data {p} (run check.py fetch)")
    for mark in item.iter_markers("oracle"):
        for name in mark.args:
            if course.interpreter(str(name)) is None:
                missing.append(f"interpreter {name}")
    for mark in item.iter_markers("gpu"):
        min_cc = tuple(mark.kwargs.get("min_cc", course.MIN_CC))
        if not course.have_gpu(min_cc):
            missing.append(f"CUDA device with compute capability >= {min_cc[0]}.{min_cc[1]}")
    return missing


def pytest_runtest_setup(item):
    missing = missing_resources(item)
    if missing:
        text = "; ".join(dict.fromkeys(missing))
        if course.strict():
            pytest.fail(f"STRICT: missing {text}", pytrace=False)
        pytest.skip(f"missing {text}")


def _skip_reason(report) -> str:
    longrepr = report.longrepr
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2])
    return str(longrepr)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if (call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError)
            and report.when in ("setup", "call")):
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, f"OPEN: {call.excinfo.value}")
        return
    if course.strict() and report.skipped and not _skip_reason(report).startswith("OPEN"):
        report.outcome = "failed"
        report.longrepr = f"STRICT: a skip fails in strict mode: {_skip_reason(report)}"


@pytest.fixture
def mod(request):
    """The module under test of the lesson folder that holds the test file."""
    return course.load(request.path)


@pytest.fixture
def lesson(request) -> pathlib.Path:
    """The lesson folder that holds the test file."""
    return course.lesson_dir(request.path)


@pytest.fixture
def rng(request):
    """numpy.random.Generator seeded from the test name: the same numbers on every run and machine."""
    import numpy as np
    return np.random.default_rng(course.seed(request.node.name))
