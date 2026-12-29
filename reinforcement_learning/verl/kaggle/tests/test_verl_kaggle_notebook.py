"""Tests of the Kaggle notebook of reinforcement_learning/verl (ours). No GPU, no network.

    python -m pytest -q reinforcement_learning/verl/kaggle/tests
"""

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))

import build_kaggle as builder  # noqa: E402

from reinforcement_learning.verl import kaggle_eval  # noqa: E402


def notebook():
    return json.loads(builder.NOTEBOOK.read_text())


def test_notebook_is_the_current_build():
    """A change of a carried file, a pin or an expected number must lead to a new build."""
    assert builder.NOTEBOOK.read_text() == builder.text_of(builder.build()), \
        "run `python reinforcement_learning/verl/kaggle/build_kaggle.py`"


def test_notebook_carries_the_code_of_the_repository():
    assert builder.stale_files() == []
    assert sorted(builder.carried_files()) == sorted(builder.FILES)


def test_carried_files_are_ours():
    for path in builder.FILES:
        assert path.startswith("reinforcement_learning/verl/"), path
        assert "third_party" not in path


def test_notebook_is_safe_to_publish():
    cells = notebook()["cells"]
    assert all(not cell.get("outputs") for cell in cells if cell["cell_type"] == "code")
    assert "| License of the code | Apache-2.0 |" in "".join(cells[0]["source"])
    text = builder.NOTEBOOK.read_text()
    assert not re.search(r"hf_[A-Za-z0-9]{20,}|KGAT_[A-Za-z0-9]{20,}", text)
    assert not re.search(r"/data/|/home/|/gpfs/|module load", text)
    assert "intelligentmachinevision" not in text


def test_code_cells_parse():
    import ast

    for cell in notebook()["cells"]:
        if cell["cell_type"] == "code":
            src = "".join(cell["source"])
            ast.parse(src.split("\n", 1)[1] if src.startswith("%%writefile") else src)


def test_pins_agree_across_the_lesson():
    install = (REPO / "reinforcement_learning/verl/install_env.sh").read_text()
    assert re.search(r"^VERL_COMMIT=(\w+)", install, flags=re.M).group(1) == \
        builder.const("VERL_COMMIT", "reinforcement_learning/verl/toy_core_algos.py")
    assert re.search(r"^MODEL_SHA=(\w+)", install, flags=re.M).group(1) == kaggle_eval.BASE_SHA
    assert re.search(r"^DATA_SHA=(\w+)", install, flags=re.M).group(1) == kaggle_eval.DATA_SHA
    assert kaggle_eval.BASE_SHA in builder.NOTEBOOK.read_text()


def test_ground_truth_like_the_upstream_script():
    assert kaggle_eval.ground_truth("He has 3 + 4 = 7.\n#### 1,234") == "1234"
    assert kaggle_eval.ground_truth("#### -5") == "-5"


def upstream_preprocess_instruction() -> str | None:
    clone = REPO / "third_party" / "verl"
    out = subprocess.run(["git", "-C", str(clone), "show", f"{builder.const('VERL_COMMIT', 'reinforcement_learning/verl/toy_core_algos.py')}:{kaggle_eval.PREPROCESS}"],
                         capture_output=True, text=True)
    if out.returncode:
        return None
    match = re.search(r"instruction_following = (.+)$", out.stdout, flags=re.M)
    return eval(match.group(1)) if match else None  # a string literal of the upstream file


def test_instruction_is_the_upstream_text():
    text = upstream_preprocess_instruction()
    if text is None:
        pytest.skip("needs third_party/verl at the pinned commit")
    assert text == kaggle_eval.INSTRUCTION


def test_prompts_equal_the_upstream_parquet():
    """The notebook prompt equals the parquet of examples/data_preprocess/gsm8k.py (verl environment only)."""
    root = Path(os.environ.get("VERL_ROOT", Path(os.environ.get("IMV_DATA", "/nonexistent")) / "verl"))
    parquet = root / "data" / "gsm8k" / "test.parquet"
    raw = list((root / "hf_home" / "hub" / "datasets--openai--gsm8k" / "snapshots").glob(f"{kaggle_eval.DATA_SHA}/{kaggle_eval.DATA_FILE}"))
    pq = pytest.importorskip("pyarrow.parquet")
    if not parquet.is_file() or not raw:
        pytest.skip("needs $VERL_ROOT/data/gsm8k and the cached raw dataset")
    ours = kaggle_eval.load_questions(0, str(raw[0]))
    theirs = pq.read_table(parquet).to_pylist()
    assert len(ours) == len(theirs) == 1319
    for a, b in zip(ours, theirs):
        assert a["messages"] == list(b["prompt"])
        assert a["answer"] == b["reward_model"]["ground_truth"]


def test_scorer_from_the_upstream_text():
    clone = REPO / "third_party" / "verl"
    src = subprocess.run(["git", "-C", str(clone), "show", f"{builder.const('VERL_COMMIT', 'reinforcement_learning/verl/toy_core_algos.py')}:{kaggle_eval.SCORER}"],
                         capture_output=True, text=True)
    if src.returncode:
        pytest.skip("needs third_party/verl at the pinned commit")
    ns: dict = {}
    exec(compile(src.stdout, "gsm8k.py", "exec"), ns)
    from types import SimpleNamespace

    scorer = SimpleNamespace(compute_score=ns["compute_score"], extract_solution=ns["extract_solution"])
    s = kaggle_eval.score_texts(["so #### 1,234", "it is 12", "#### 5", "#### 7\nSo it is 7."], ["1234", "12", "6", "7"],
                                scorer)
    assert s == {"strict": [1, 0, 0, 1], "flexible": [0, 1, 0, 0], "last_number": [1, 1, 0, 1], "format": [1, 0, 1, 0]}
