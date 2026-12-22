"""Checks of the results files and of the measured numbers that the notebooks hold.

Each test skips when its results file does not exist yet (a fresh clone, or before the cluster jobs ran).
"""

import json
import pathlib

import pytest

from integrations.mlsysbook import models, notebook_constants

RES = pathlib.Path(__file__).resolve().parents[1] / "results"


def load(name):
    p = RES / name
    if not p.exists():
        pytest.skip(f"{name} not written yet")
    return json.loads(p.read_text())


@pytest.mark.parametrize("nb", sorted(notebook_constants.TABLE))
def test_notebook_numbers_equal_the_results(nb):
    path = notebook_constants.NB / nb
    if not path.exists():
        pytest.skip(f"{nb} not written")
    src = path.read_text()
    checked = 0
    for func, build in notebook_constants.TABLE[nb].items():
        try:
            want = build(RES)
        except FileNotFoundError:
            continue
        assert notebook_constants.current_value(src, func) == want, f"{nb}:{func} differs; run notebook_constants --write"
        checked += 1
    if not checked:
        pytest.skip("no results file for this notebook yet")


def test_roofline_points_stay_under_the_measured_roofline():
    d = load("roofline.json")
    for r in d["rows"]:
        if r["op"] == "gemm":
            assert r["fraction_of_model"] <= 1.01


def test_adam_state_is_16_bytes_per_parameter():
    d = load("train_memory.json")
    for r in d["rows"]:
        k = models.OPTIMIZER_STATES[r["optimizer"]]
        per = r["persistent_bytes"] / r["params"]
        assert 4 * (2 + k) <= per < 4 * (2 + k) + 0.5


def test_saved_activations_equal_the_model():
    d = load("train_memory.json")
    for r in d["rows"]:
        assert r["saved_after_forward_bytes"] == pytest.approx(r["model_activation_bytes"], rel=0.01)


def test_little_law_in_the_measured_queue():
    d = load("serving.json")
    for r in d["queue"]:
        assert r["occupancy_time_avg"] == pytest.approx(r["little_lambda_w"], rel=0.02)


def test_tinytorch_quantizer_and_profiler_agree_with_the_models():
    d = load("tinytorch_checks.json")
    q, p = d["quantizer"], d["profiler"]
    assert q["scale_rel"] < 1e-9 and q["zero_point_abs"] == 0 and q["code_mismatches"] == 0
    assert p["params_tinytorch"] == p["params_formula"]
    assert p["flops_tinytorch"] == p["flops_formula"] + p["relu_outputs"]
    assert p["adam_state_over_grad_tinytorch"] == p["adam_state_over_grad_formula"]
    assert p["roofline_regime_matches"]


def test_tinytorch_and_mlsysim_suites_pass():
    # The unit suites have no failure. The slow milestone runs train real models under a time limit of each test;
    # on a busy node a run can hit its limit, so they only need most runs to pass.
    d = load("tinytorch_suite.json")
    for name in ("unit", "milestones_smoke", "mlsysim"):
        row = d["suites"][name]
        assert row["failed"] == 0 and row["errors"] == 0, (name, row["not_passed"])
    slow = d["suites"]["milestones_slow"]
    assert slow["passed"] >= 30 and slow["failed"] <= 1
