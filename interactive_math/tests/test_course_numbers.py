"""A number that a chapter quotes from a lesson of the repository must equal the results file of that lesson.

A chapter runs in a browser and reads no file. So it keeps such numbers in `course_numbers()`:
name -> (results file, key, value as the text shows it). This test finds each chapter with that function.

Run from the repository root:

    python -m pytest -q -p no:cacheprovider interactive_math/tests
"""

import importlib.util
import json
import pathlib
import sys

import pytest

APP = pathlib.Path(__file__).resolve().parents[1]
ROOT = APP.parent
sys.path.insert(0, str(APP))

import chapters  # noqa: E402

QUOTING = [c.path for c in chapters.all_chapters() if "def course_numbers(" in (ROOT / c.path).read_text(encoding="utf-8")]


def quoted(path: str) -> dict:
    spec = importlib.util.spec_from_file_location("chapter_with_course_numbers", ROOT / path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.course_numbers()


def lookup(results, key: str):
    """The value at a dotted key. A number in the key is a place in a list."""
    for part in key.split("."):
        results = results[int(part)] if isinstance(results, list) else results[part]
    return results


def test_a_chapter_quotes_a_lesson():
    assert QUOTING


@pytest.mark.parametrize("path", QUOTING)
def test_quoted_numbers_equal_the_results_files(path):
    for name, (file, key, value) in quoted(path).items():
        measured = lookup(json.loads((ROOT / file).read_text(encoding="utf-8")), key)
        digits = len(str(value).partition(".")[2])  # the text shows this many decimals
        assert abs(measured - value) <= 0.5 * 10**-digits + 1e-12, f"{name}: the chapter says {value}, {file} says {measured}"
