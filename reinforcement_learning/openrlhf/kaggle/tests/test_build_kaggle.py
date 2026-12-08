"""Tests of the Kaggle notebook of reinforcement_learning/openrlhf (ours). No GPU, no network.

    python -m pytest -q reinforcement_learning/openrlhf/kaggle/tests
"""

import ast
import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import build_kaggle as builder  # noqa: E402


def notebook():
    return json.loads(builder.NOTEBOOK.read_text())


def test_notebook_is_the_current_build():
    """A change of a carried file, a pin or an expected number must lead to a new build."""
    assert builder.NOTEBOOK.read_text() == builder.text_of(builder.build()), \
        "run `python reinforcement_learning/openrlhf/kaggle/build_kaggle.py`"


def test_notebook_carries_the_code_of_the_repository():
    assert builder.stale_files() == []
    assert sorted(builder.carried_files()) == sorted(builder.FILES)


def test_carried_files_are_ours():
    for name in builder.FILES:
        text = (builder.LESSON / name).read_text()
        assert "(ours" in text.split("\n", 1)[0], f"{name}: first line must mark the file as ours"
        tracked = subprocess.run(["git", "-C", str(REPO), "ls-files", "--error-unmatch",
                                  f"reinforcement_learning/openrlhf/{name}"], capture_output=True)
        assert tracked.returncode in (0, 1)  # new lesson files are not in git yet


def test_code_cells_parse():
    for cell in notebook()["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "code":
            body = source.split("\n", 1)[1] if source.startswith("%%writefile") else source
            ast.parse(body)


def test_notebook_is_safe_to_publish():
    cells = notebook()["cells"]
    assert all(not cell.get("outputs") for cell in cells if cell["cell_type"] == "code")
    assert "| License of the code | Apache-2.0 |" in "".join(cells[0]["source"])
    text = builder.NOTEBOOK.read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text)
    assert "/data/" not in text and "__" + "EXPECTED__" not in text


def test_pins_match_the_lesson():
    fetch = (builder.LESSON / "fetch.py").read_text()
    for sha in (builder.BASE_SHA, builder.JUDGE_SHA, builder.DATA_SHA):
        assert sha in fetch
    assert builder.UPSTREAM_COMMIT in (builder.LESSON / "upstream.py").read_text()


def test_kernel_metadata():
    meta = builder.kernel_metadata()
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "true"
    assert meta["id"].endswith("/" + builder.SLUG) and meta["code_file"] == builder.NOTEBOOK.name
