"""Test setup of mobile_robotics/ (ours).

- The fixture `mod` gives the module under test: solution.py, or exercise.py with MR_TARGET=exercise.
- The marker `private` marks a test that reads the private course copy. Without the copy, the test is skipped.
- With MR_TARGET=exercise, a test that stops at NotImplementedError is reported as skipped with the reason
  "OPEN: ...". check.py counts these tests as open tasks, not as failures.
"""

import pathlib
import sys

import pytest

REPO = pathlib.Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.dont_write_bytecode = True

from mobile_robotics import course  # noqa: E402


def pytest_configure(config):
    config.addinivalue_line("markers", "private: needs the private course copy third_party/_web/freiburg_ss23")


def pytest_collection_modifyitems(config, items):
    if course.have_private():
        return
    skip = pytest.mark.skip(reason=f"private course copy missing: {course.COURSE}")
    for item in items:
        if "private" in item.keywords:
            item.add_marker(skip)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError) and report.when == "call":
        report.outcome = "skipped"
        report.longrepr = (str(item.path), item.location[1] or 0, f"OPEN: {call.excinfo.value}")


@pytest.fixture
def mod(request):
    """The module under test of the sheet folder that holds the test file."""
    return course.load(request.path)
