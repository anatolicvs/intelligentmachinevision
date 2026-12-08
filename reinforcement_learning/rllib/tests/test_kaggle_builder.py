"""Tests of the Kaggle builder (kaggle/build_kaggle.py): the cells compile, carry the repository files unchanged,
hold no outputs, and the stored notebook equals a new build."""

from __future__ import annotations

import ast
import importlib.util
import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
BUILDER = HERE.parent / "kaggle" / "build_kaggle.py"


def load():
    spec = importlib.util.spec_from_file_location("rllib_build_kaggle", BUILDER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_code_cells_compile_and_hold_no_outputs():
    b = load()
    nb = b.build()
    code = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert code and all(c["outputs"] == [] and c["execution_count"] is None for c in code)
    for cell in code:
        source = "".join(cell["source"])
        if source.startswith("%%writefile"):
            continue
        ast.parse(source)


def test_carried_files_equal_the_repository(tmp_path):
    b = load()
    path = tmp_path / "nb.ipynb"
    path.write_text(b.text_of(b.build()))
    carried = b.carried_files(path)
    for rel in b.PACKAGES + b.FILES:
        assert carried[rel] == (b.REPO / rel).read_text(), rel


def test_stored_notebook_is_current():
    b = load()
    assert b.NOTEBOOK.read_text() == b.text_of(b.build()), "run kaggle/build_kaggle.py"


def test_no_internal_paths_in_notebook():
    """The leak rules of tools/public_export.py (the private rules too, where the site file has them)."""
    import sys
    b = load()
    sys.path.insert(0, str(b.REPO / "tools"))
    import public_export
    rules = public_export.load_rules(require_private=False)
    assert public_export.scan(b.NOTEBOOK.name, b.NOTEBOOK.read_bytes(), rules) == []


def test_kernel_metadata_is_cpu_with_internet():
    meta = load().kernel_metadata()
    assert meta["enable_internet"] == "true" and meta["enable_gpu"] == "false"
    assert json.dumps(meta)
