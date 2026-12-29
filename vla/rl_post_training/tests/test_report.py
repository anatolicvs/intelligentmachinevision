"""The result tables of README.md: the writer fills empty and filled blocks, and the tables match summary.json."""

from __future__ import annotations

import json
import pathlib

import pytest

from vla.rl_post_training import report

HERE = pathlib.Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("old", ["", "| old |\n"])
def test_write_readme_fills_empty_and_filled_blocks(tmp_path, old):
    p = tmp_path / "README.md"
    p.write_text(f"a\n<!-- table:x -->\n{old}<!-- /table:x -->\nb\n")
    assert report.write_readme(p, {"x": "| new |", "absent": "| - |"}) == ["x"]
    assert p.read_text() == "a\n<!-- table:x -->\n| new |\n<!-- /table:x -->\nb\n"


def test_readme_tables_match_the_tracked_summary():
    s = json.loads((HERE / "results" / "summary.json").read_text())
    text = (HERE / "README.md").read_text()
    for name, table in report.readme_tables(s).items():
        if f"<!-- table:{name} -->" in text:
            assert f"<!-- table:{name} -->\n{table}\n<!-- /table:{name} -->" in text, name
