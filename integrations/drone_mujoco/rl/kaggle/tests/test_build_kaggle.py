"""The Kaggle notebook of the drone RL lesson: carried files, pins, no stored outputs.

    python -m pytest -q integrations/drone_mujoco/rl/kaggle/tests
"""

import importlib.util
import json
import pathlib

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_kaggle_drone", HERE / "build_kaggle.py")
B = importlib.util.module_from_spec(spec)
spec.loader.exec_module(B)

pytestmark = pytest.mark.skipif(not B.POLICY_PIN.exists(), reason="reference/policy.json is missing (run --pin-policy)")


def test_notebook_is_up_to_date():
    for name, text in B.outputs().items():
        assert (B.NOTEBOOKS / name).read_text() == text, f"{name} is old: run build_kaggle.py"


def test_carried_files_equal_repository_files():
    carried = B.carried_files(B.NOTEBOOKS / f"{B.SLUG}.ipynb")
    for path in B.CARRIED:
        if path in B.empty_files():
            assert path not in carried
        else:
            assert carried[path] == (B.REPO / path).read_text(), path


def test_no_outputs_and_no_internal_paths():
    nb = json.loads((B.NOTEBOOKS / f"{B.SLUG}.ipynb").read_text())
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == [] and cell["execution_count"] is None
    text = (B.NOTEBOOKS / f"{B.SLUG}.ipynb").read_text()
    assert "/data/" not in text and "IMV_DATA" not in text


def test_pins():
    p = B.pins()
    assert set(p["policy"]["sha256"]) == set(B.POLICY_FILES)
    assert p["packages"]["mujoco"] and not any(c.startswith("torch==") for c in p["constraints"])
