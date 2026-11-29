"""Tests of integrations/cosmos3/junit_summary.py (ours). CPU only.

Run from the repository root:
    python3 -m pytest -q -p no:cacheprovider integrations/cosmos3/tests/test_junit_summary.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import junit_summary as js  # noqa: E402

XML = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" errors="1" failures="1" skipped="1" tests="5" time="12.5">
    <testcase classname="pkg.a_test" name="test_ok" time="0.1"/>
    <testcase classname="pkg.a_test" name="test_ok_2" time="0.1"/>
    <testcase classname="pkg.a_test" name="test_bad" time="0.2">
      <failure message="assert 1 == 2&#10;second line">traceback</failure>
    </testcase>
    <testcase classname="pkg.b_test" name="test_broken" time="0.0">
      <error message="ModuleNotFoundError: No module named 'automl_core'">traceback</error>
    </testcase>
    <testcase classname="pkg.b_test" name="test_later" time="0.0">
      <skipped message="needs a GPU"/>
    </testcase>
  </testsuite>
</testsuites>
"""


def test_read_junit_counts_the_four_results(tmp_path: Path):
    path = tmp_path / "shard.xml"
    path.write_text(XML)
    row = js.read_junit(path)
    assert (row["tests"], row["passed"], row["failed"], row["error"], row["skipped"]) == (5, 2, 1, 1, 1)
    assert row["seconds"] == 12.5
    assert row["not_passed"] == [
        {"test": "pkg.a_test::test_bad", "result": "failed", "message": "assert 1 == 2"},
        {"test": "pkg.b_test::test_broken", "result": "error", "message": "ModuleNotFoundError: No module named 'automl_core'"},
    ]


def test_summarize_and_table(tmp_path: Path):
    path = tmp_path / "shard.xml"
    path.write_text(XML)
    rows = [js.read_junit(path), js.read_junit(path)]
    total = js.summarize(rows)
    assert total == {"tests": 10, "passed": 4, "failed": 2, "error": 2, "skipped": 2, "seconds": 25.0}
    text = js.table(rows, total)
    assert text.splitlines()[2] == "| `shard` | 5 | 2 | 1 | 1 | 1 | 12.5 |"
    assert text.splitlines()[-1] == "| **Total** | 10 | 4 | 2 | 2 | 2 | 25.0 |"


def test_main_exit_code_and_json(tmp_path: Path, capsys):
    good = tmp_path / "good.xml"
    good.write_text('<testsuite tests="1" time="1.0"><testcase classname="c" name="t"/></testsuite>')
    out = tmp_path / "summary.json"
    assert js.main(["--json", str(out), str(good)]) == 0
    assert json.loads(out.read_text())["total"]["passed"] == 1

    bad = tmp_path / "bad.xml"
    bad.write_text(XML)
    assert js.main([str(good), str(bad)]) == 1
    assert "failed: pkg.a_test::test_bad" in capsys.readouterr().out


def test_a_missing_file_is_an_error_not_a_zero(tmp_path: Path, capsys):
    """A shard that was stopped by the timeout writes no XML file. This must not look like '0 failures'."""
    good = tmp_path / "good.xml"
    good.write_text('<testsuite tests="1" time="1.0"><testcase classname="c" name="t"/></testsuite>')
    assert js.main([str(good), str(tmp_path / "absent.xml")]) == 1
    assert "MISSING" in capsys.readouterr().err
