"""Tests of the Kaggle notebook of vla/sagevla_a2/kaggle/ (ours).

Run from the repository root:  pixi run --frozen -e pora python -m pytest -q vla/sagevla_a2/kaggle/tests

No GPU, no network. The tests check that the notebook is the current build, that each carried file has the text of
the repository, that the pins agree with the lesson, and that the notebook carries no upstream code or private path.
"""

import ast
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import build_kaggle as builder  # noqa: E402

NOTEBOOK = HERE / "notebooks" / f"{builder.SLUG}.ipynb"


def cells():
    return json.loads(NOTEBOOK.read_text())["cells"]


def text_of_notebook() -> str:
    return "\n".join("".join(c["source"]) for c in cells())


def test_notebook_folder_is_the_current_build():
    for name, text in builder.outputs().items():
        assert (HERE / "notebooks" / name).read_text() == text, "run `python vla/sagevla_a2/kaggle/build_kaggle.py`"


def test_notebook_carries_the_files_of_the_repository_unchanged():
    assert builder.stale_files() == []
    carried = builder.carried_files(NOTEBOOK)
    assert list(carried) == [p for p in builder.CARRIED if (REPO / p).read_text()]


def test_carried_python_files_parse_and_cells_have_no_outputs():
    for path, text in builder.carried_files(NOTEBOOK).items():
        if path.endswith(".py"):
            ast.parse(text, filename=path)
    for cell in cells():
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
            if not "".join(cell["source"]).startswith("%%writefile"):
                ast.parse("".join(cell["source"]))


def test_pins_agree_with_the_lesson():
    from vla.sagevla_a2 import pins

    p = builder.pins_literal()
    assert p["upstream"]["commit"] == pins.UPSTREAM_COMMIT
    for key in ("qwen", "fast", "ibq"):
        assert p["hf"][key] == {"repo": pins.HF[key]["repo"], "revision": pins.HF[key]["revision"]}
    assert "base" not in p["hf"]          # the notebook loads the fine-tuned checkpoint, not the base


def test_serve_requirements_are_the_lock_without_deepspeed():
    req = builder.serve_requirements()
    lock = [line for line in builder.LOCK.read_text().splitlines() if line and not line.startswith("#")]
    assert "deepspeed==" not in req and "tilelang==" not in req
    assert "torch==2.10.0+cu128" in req and "torchcodec==0.10.0" in req and "transformers==5.2.0" in req
    assert sum(1 for line in req.splitlines() if "==" in line) == len(lock) - len(builder.NOT_ON_KAGGLE)


def test_notebook_holds_no_upstream_code_and_no_private_path():
    text = text_of_notebook()
    for marker in ("class SageVLAA2(", "def compute_layer_complete", "Copyright (c) 2026 Shanghai AI Laboratory"):
        assert marker not in text
    assert not re.search(r"/data/|/home/\w|max-\w+\d|desy", text, re.I)


def test_kernel_metadata_asks_for_a_t4_and_internet():
    meta = builder.kernel_metadata()
    assert meta["enable_gpu"] == "true" and meta["enable_internet"] == "true"
    assert meta["machine_shape"] == "NvidiaTeslaT4" and meta["code_file"] == NOTEBOOK.name


def test_reference_keys_match_the_evaluation_plan():
    if not builder.REFERENCE.exists():
        return
    from vla.sagevla_a2 import evaluate

    ref = json.loads(builder.REFERENCE.read_text())["episodes"]
    for job in evaluate.jobs(["none"], 2, ("train",)):
        r = ref[f"{job['set']}/{job['episode']}"]
        assert r["seed"] == job["seed"] and r["goal"] == job["goal"]
