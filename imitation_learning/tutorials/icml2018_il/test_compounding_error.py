"""Tests of the BC vs DAgger lab. Each test checks one statement of the ICML 2018 IL tutorial (S = slide).

Run from imitation_learning/:  pixi run --frozen python -m pytest -q tutorials/icml2018_il
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compounding_error_lab as lab  # noqa: E402


def test_bc_data_holds_only_expert_states():
    """S19: BC trains on P*. The expert never leaves the lane centre."""
    bc = lab.train_bc(0.01, 20, 5, np.random.default_rng(0))
    assert set(bc.table) == {0}


def test_dagger_data_covers_learner_states():
    """S32: DAgger adds the states that the learner reaches, labeled by the expert."""
    dg = lab.train_dagger(0.1, 20, 3, 20, np.random.default_rng(0))
    assert len(dg.table) > 1
    assert all(dg.table[x] == lab.expert(x) for x in dg.table)


def test_bc_grows_quadratically_and_dagger_linearly():
    """S28: BC error O(T^2 eps). DAgger stays linear in T (Ross et al. 2011; the slides show only S33)."""
    res = lab.run(eps=0.01, horizons=(10, 20, 40), seeds=(0, 1), episodes=1500)
    assert res["summary"]["bc_cost"]["loglog_slope"] > 1.7
    assert 0.8 < res["summary"]["dagger_cost"]["loglog_slope"] < 1.2
    for T in ("10", "20", "40"):
        assert res["summary"]["dagger_cost"]["mean_by_T"][T] < res["summary"]["bc_cost"]["mean_by_T"][T]
