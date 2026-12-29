"""The tables and the code blocks of the README against the result files and the code."""

import contextlib
import io
import re
from pathlib import Path

import pytest

from perception.rememsplat import blend, report

HERE = Path(report.__file__).resolve().parent
TEXT = (HERE / "README.md").read_text() if (HERE / "README.md").exists() else ""


@pytest.mark.parametrize("name", ["paper", "parts", "paired", "scenes", "scenes_gaussians", "laps", "unit", "first_unit", "speed", "flatland"])
def test_every_table_comes_from_the_results(name):
    for line in report.tables(HERE / "results")[name]:
        assert line in TEXT, line


def test_nearest_copy_table():
    row = re.search(r"\| Mean depth error of the visible copy.*\|", TEXT).group(0)
    assert [float(x) for x in row.split("|")[2:-1]] == [round(blend.nearest_layer_error(k), 2) + 0.0 for k in (1, 2, 3, 10)]


def test_small_python_blocks_print_what_the_text_says():
    blocks = [b for b in re.findall(r"```python\n(.*?)```", TEXT, re.S) if "upstream" not in b]
    assert len(blocks) == 2
    for code in blocks:
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(code, {})
        said = [re.match(r"[^\]]*\]", c).group(0) for c in re.findall(r"print\(.*\)\s+# (.*)", code)]
        assert out.getvalue().split("\n")[:-1] == said


def test_no_em_dash_and_every_figure_exists():
    assert "—" not in TEXT
    for path in re.findall(r"\]\((figures/[^)]+)\)", TEXT):
        assert (HERE / path).is_file(), path
