"""Our Boat module against the released data file and, when present, the upstream environment.

The data file and the upstream code have no license; they live in the local clone third_party/EpiFlow
(or EPIFLOW_SRC). The tests that need them skip when they are absent.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

from reinforcement_learning.epiflow import boat

REPO = Path(__file__).resolve().parents[3]
SRC = Path(os.environ.get("EPIFLOW_SRC", REPO / "third_party" / "EpiFlow"))
DATA = SRC / "data" / "boat-1M_mix.hdf5"
need_data = pytest.mark.skipif(not DATA.is_file(), reason="Boat data file not present (no license, local only)")


def test_initial_states_are_safe_and_fixed():
    a, b = boat.initial_states(500, 0), boat.initial_states(500, 0)
    assert np.array_equal(a, b)
    assert np.all(boat.ell(a) >= 0)
    assert np.all((a >= boat.LOW) & (a <= boat.HIGH))


def test_viability_grid_on_two_known_starts():
    """Right in front of rock 1 on its center line the current (1.875 m/s) beats the boat (1 m/s): no
    escape in 0.1 s. Far downstream of both rocks every plan is safe."""
    x0 = np.array([[-0.5 - 0.4 - 0.02, 0.5], [1.5, 1.5]])
    v = boat.viability_of_starts(x0, nx=201, ny=161, n_headings=36, horizon=60)
    assert v["v0"][0] < 0 and not v["proven_viable"][0]
    assert v["v0"][1] > 0 and v["proven_viable"][1]


def test_decision_check_flags_an_actor_that_ignores_an_exact_safety_critic():
    """A policy that heads straight downstream into rock 1, with the exact grid value as its Q_s."""
    xs, ys, v0 = boat.safety_value_grid(nx=201, ny=161, n_headings=36, horizon=60)
    grid = (xs, ys, v0)
    ro = boat.rollout(lambda x: np.tile([1.0, 0.0], (len(x), 1)), np.array([[-1.5, 0.5]]), horizon=120)
    assert ro["cost"][0] > 0

    def q_s(x, a):
        return boat.grid_value(xs, ys, v0, boat.step(x, a))

    out = boat.decision_check(ro["traj"], [0], lambda tr: boat.grid_value(xs, ys, v0, tr),
                              lambda x: np.tile([1.0, 0.0], (len(x), 1)), q_s,
                              lambda x, z, a: q_s(x, a), lambda x: None, grid)
    assert out["n"] == 1 and out["true_safe_action_exists"] == 1
    assert out["actor_ignores_q_s"] == 1 and out["best_q_hat_heading_is_q_s_unsafe"] == 0


def test_extraction_policies_on_hand_made_critics():
    x = np.zeros((3, 2), np.float32)
    left = lambda xx: np.tile([-1.0, 0.0], (len(xx), 1)).astype(np.float32)
    right = lambda xx: np.tile([1.0, 0.0], (len(xx), 1)).astype(np.float32)
    q_s = lambda xx, a: a[:, 0]
    q_hat = lambda xx, z, a: a[:, 1] * z[:, 0]
    z_star = lambda xx: np.ones((len(xx), 1), np.float32)
    p = boat.extraction_policies(left, q_s, q_hat, z_star)
    np.testing.assert_allclose(p["filter_q_s"](x), right(x), atol=1e-6)  # left is unsafe: replaced
    np.testing.assert_allclose(p["argmax_q_s"](x), right(x), atol=1e-6)
    np.testing.assert_allclose(p["argmax_q_hat"](x), np.tile([0.0, 1.0], (3, 1)), atol=1e-6)
    p = boat.extraction_policies(right, q_s, q_hat, z_star)
    np.testing.assert_allclose(p["filter_q_s"](x), right(x))  # safe: kept


def test_speed_is_one_for_any_action_direction():
    x = np.zeros((3, 2))
    a = np.array([[0.0, 0.3], [0.0, -2.0], [0.0, 1e-3]])
    dx = (boat.step(x, a) - x) / boat.DT
    assert np.allclose(np.abs(dx[:, 1]), 1.0, atol=1e-4)
    assert np.allclose(dx[:, 0], 2.0)  # drift 2 - 0.5 y^2 at y = 0


def test_summary_normalization_end_points():
    lo, hi = boat.R_RANGE
    s = boat.summarize(np.array([lo, hi]), np.array([0.0, 10.0]))
    assert s["normalized_return"] == pytest.approx(0.5)
    assert s["normalized_cost"] == pytest.approx(0.5)
    assert s["safety_rate"] == 0.5


def test_wilson_interval_known_values():
    p, lo, hi = boat.wilson(0, 500)
    assert p == 0.0 and lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.00762, abs=1e-4)
    p, lo, hi = boat.wilson(50, 100)
    assert (lo, hi) == pytest.approx((0.4038, 0.5962), abs=1e-3)


@need_data
def test_data_file_follows_this_module_not_the_paper_text():
    d = boat.load_dataset(str(DATA))
    obs, nxt = d["obs"].astype(np.float64), d["next_obs"].astype(np.float64)
    # reward of the state before the step, without the factor C = 0.1 of App. B.1
    assert np.abs(d["rew"] - boat.reward(obs)).max() < 1e-5
    # h of the file is l of the NEXT state, with radius 0.5 for obstacle 2 (paper: 0.4)
    assert np.abs(d["h_next"] - boat.ell(nxt)).max() < 1e-5
    # dynamics with the unit-norm action
    raw = d["act"]  # clipped to [-1, 1] by the loader; the file holds norms up to 2.2
    i = np.flatnonzero(np.all(np.abs(raw) < 0.999, axis=1))[:20000]
    assert np.abs(boat.step(obs[i], raw[i]) - nxt[i]).max() < 1e-5
    # 2500 episodes of 400 steps; episode returns span the normalization range of the paper
    ret = np.bincount(d["episode"], weights=d["rew"].astype(np.float64))
    assert len(ret) == 2500
    assert ret.min() == pytest.approx(boat.R_RANGE[0], abs=0.01)
    assert ret.max() == pytest.approx(boat.R_RANGE[1], abs=0.01)


@pytest.mark.skipif(not (SRC / "env" / "boat_robot.py").is_file(), reason="upstream clone not present")
def test_same_trajectories_as_the_upstream_environment():
    pytest.importorskip("gymnasium")
    pytest.importorskip("matplotlib")
    sys.path.insert(0, str(SRC))
    try:
        from env.boat_robot import BoatRobot  # run locally, never copied
    finally:
        sys.path.pop(0)
    env = BoatRobot(id=0, seed=0)
    rng = np.random.default_rng(3)
    for x0 in boat.initial_states(20, 7):
        env.reset(state=np.array(x0))
        x = np.asarray(x0, dtype=np.float64)[None]
        for _ in range(50):
            a = rng.uniform(-1, 1, 2).astype(np.float32)
            obs2, r, _done, info = env.step(a)
            assert r == pytest.approx(boat.reward(x)[0], abs=1e-5)
            assert info["cost"] == int(boat.ell(x)[0] < 0)
            x = boat.step(x, a[None])
            assert np.abs(np.asarray(obs2, dtype=np.float64) - x[0]).max() < 1e-5
