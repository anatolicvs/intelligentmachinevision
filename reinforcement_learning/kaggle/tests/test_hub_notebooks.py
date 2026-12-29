"""Tests of the three notebooks of build_hub_notebooks.py (released policies of three lessons on the Hub).

Run from the repository root:  python -m pytest -q reinforcement_learning/kaggle/tests/test_hub_notebooks.py

What the tests prove:
- each notebook is the output of the builder, without a stored output, and a second build gives the same text;
- the title of each kernel gives exactly its id when Kaggle turns the title into a slug;
- the text holds no em dash, no bold lead-in label and no internal path;
- each hidden cell is a code cell with the Kaggle flag.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

KAGGLE = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rl_kaggle_build_hub_notebooks", KAGGLE / "build_hub_notebooks.py")
builder = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = builder
spec.loader.exec_module(builder)
NAMES = sorted(builder.NOTEBOOKS)


def kaggle_slug(title: str) -> str:
    """Kaggle makes the id of a new kernel from its title: lower case, words joined by hyphens."""
    return re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")


@pytest.mark.parametrize("name", NAMES)
def test_the_file_is_the_build_and_has_no_output(name):
    text = builder.build(name)
    assert text == builder.build(name)
    assert (KAGGLE / f"{name}.ipynb").read_text(encoding="utf-8") == text
    for cell in json.loads(text)["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None


@pytest.mark.parametrize("name", NAMES)
def test_title_gives_the_kernel_id(name):
    meta = builder.kernel_metadata(name, "someone")
    assert meta["id"] == f"someone/{kaggle_slug(meta['title'])}"
    assert meta["code_file"] == f"{kaggle_slug(meta['title'])}.ipynb"
    assert meta["is_private"] == "false" and 5 <= len(meta["title"]) <= 50


@pytest.mark.parametrize("name", NAMES)
def test_text_rules(name):
    text = builder.build(name)
    assert chr(0x2014) not in text  # no em dash
    for cell in json.loads(text)["cells"]:
        source = "".join(cell["source"])
        if cell["cell_type"] == "markdown":
            assert not re.search(r"^\*\*[^*]+[.:]\*\*", source, re.M), source[:80]
    for word in ("/data/", "/home/", "slurm", "hf_staging", "kaggle_staging"):
        assert word not in text.lower(), word


@pytest.mark.parametrize("name", NAMES)
def test_hidden_cells_are_code_cells(name):
    for cell in json.loads(builder.build(name))["cells"]:
        if cell["metadata"].get("_kg_hide-input"):
            assert cell["cell_type"] == "code"
