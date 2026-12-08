"""Tests of interactive_math/site_links.py.

Run from the repository root:

    python -m pytest -q -p no:cacheprovider interactive_math/tests

The tests need only the standard library and pytest.
"""

import json
import pathlib
import sys

import pytest

APP = pathlib.Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

import site_links  # noqa: E402

PAGES = [entry["path"] for entry in json.loads((APP / "curriculum.json").read_text())["notebooks"]]
KALMAN = "interactive_math/robotics/06_kalman_1d.py"


def test_a_lesson_link_becomes_its_plain_label():
    source = "| EKF lesson | [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md) |"
    text, counts = site_links.for_page(source, KALMAN, PAGES)
    assert text == "| EKF lesson | `mobile_robotics/sheet07_ekf/` |"
    assert counts == {"pages": 0, "plain": 1}


def test_a_link_with_an_anchor_becomes_its_plain_label():
    source = "See [Ex 2 (a)](../../mobile_robotics/sheet11_planning/README.md#ex-2-a-the-properties-of-the-heuristic)."
    assert site_links.for_page(source, KALMAN, PAGES)[0] == "See Ex 2 (a)."


def test_a_link_to_a_notebook_of_the_same_area_becomes_a_page_link():
    source = "the LQR notebook ([`15_lqr.py`](15_lqr.py))"
    text, counts = site_links.for_page(source, "interactive_math/robotics/16_mpc.py", PAGES)
    assert text == "the LQR notebook ([`15_lqr.py`](15_lqr.html))"
    assert counts == {"pages": 1, "plain": 0}


def test_a_link_to_a_notebook_of_another_area_becomes_a_page_link():
    source = "[`interactive_math/foundations/05_gaussians.py`](../foundations/05_gaussians.py)"
    text, _ = site_links.for_page(source, KALMAN, PAGES)
    assert text == "[`interactive_math/foundations/05_gaussians.py`](../foundations/05_gaussians.html)"


def test_a_notebook_without_a_page_becomes_its_plain_label():
    text, counts = site_links.for_page("[`15_lqr.py`](15_lqr.py)", "interactive_math/robotics/16_mpc.py", [KALMAN])
    assert text == "`15_lqr.py`"
    assert counts == {"pages": 0, "plain": 1}


@pytest.mark.parametrize("source", [
    "[PoRA book](https://porabook.com)",
    "[the first section](#overview)",
    "rows[i](x) = density that an action is the max",
    "values[k](1.5)",
    "x[0] and y[1] (see ../notes)",
])
def test_other_text_stays(source):
    assert site_links.for_page(source, KALMAN, PAGES) == (source, {"pages": 0, "plain": 0})


def test_two_links_in_one_line():
    source = "| [`05_q_learning_double_q.py`](05_q_learning_double_q.py) | [RL README](../../reinforcement_learning/README.md) |"
    text, counts = site_links.for_page(source, "interactive_math/rl/10_offline_rl.py", PAGES)
    assert text == "| [`05_q_learning_double_q.py`](05_q_learning_double_q.html) | RL README |"
    assert counts == {"pages": 1, "plain": 1}


def test_repository_links_finds_what_a_page_cannot_serve():
    assert site_links.repository_links("[a](../../x/README.md) [b](15_lqr.py) [c](docs/x.md)") == [
        "../../x/README.md", "15_lqr.py", "docs/x.md"]
    assert site_links.repository_links("[a](15_lqr.html) [b](../rl/07_gae.html) [c](https://x.org/a.md) [d](#top) f[i](x)") == []


@pytest.mark.parametrize("path", PAGES)
def test_each_notebook_of_the_list_gets_a_page_without_repository_links(path):
    source = (ROOT / path).read_text(encoding="utf-8")
    text, counts = site_links.for_page(source, path, PAGES)
    assert site_links.repository_links(text) == []
    # The rewrite changes link targets only: the Python code of the notebook stays valid.
    compile(text, path, "exec")
    assert text.count("\n") == source.count("\n")
    assert counts["pages"] + counts["plain"] == len(site_links.repository_links(source))


def test_the_page_links_of_the_list_point_to_pages_that_exist():
    pages = {p.removeprefix("interactive_math/").removesuffix(".py") + ".html" for p in PAGES}
    found = 0
    for path in PAGES:
        text, _ = site_links.for_page((ROOT / path).read_text(encoding="utf-8"), path, PAGES)
        area = path.split("/")[1]
        for target in site_links.page_links(text):
            found += 1
            assert site_links.resolve(f"{area}/x.html", target) in pages, (path, target)
    assert found >= 14
