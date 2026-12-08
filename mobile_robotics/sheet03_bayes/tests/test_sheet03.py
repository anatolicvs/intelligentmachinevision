"""Tests of sheet 03 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import math

import numpy as np
import pytest

from mobile_robotics import course

H = course.sibling(__file__, "helpers")
BLUE_A = [(H.RELIABILITY, "blue")]
BLUE_THEN_GREEN = [(H.RELIABILITY, "blue"), (H.RELIABILITY_2, "green")]
N_MC = 400_000


# --- Bayes rule ------------------------------------------------------------------------------------------

def test_bayes_rule_reproduces_the_door_examples_of_lecture_05(mod):
    post = mod.bayes_rule([H.DOOR_PRIOR_OPEN, 1 - H.DOOR_PRIOR_OPEN], [H.DOOR_P_Z_OPEN, H.DOOR_P_Z_CLOSED])
    np.testing.assert_allclose(post, [2 / 3, 1 / 3])                     # 05-prob-intro p20: 0.67
    post2 = mod.bayes_rule(post, [H.DOOR_P_Z2_OPEN, H.DOOR_P_Z2_CLOSED])
    np.testing.assert_allclose(post2, [0.625, 0.375])                    # 05-prob-intro p23: 5/8
    assert mod.bayes_rule([0.2, 0.3, 0.5], [1.0, 1.0, 1.0]) == pytest.approx([0.2, 0.3, 0.5])  # no information


# --- Ex 1 -------------------------------------------------------------------------------------------------

def test_ex1a_natural_frequencies(mod):
    counts = mod.natural_frequencies(H.PRIOR_BLUE_A, H.RELIABILITY, 1000)
    assert counts["blue_says_blue"] == pytest.approx(75)
    assert counts["blue_says_green"] == pytest.approx(25)
    assert counts["green_says_blue"] == pytest.approx(225)
    assert counts["green_says_green"] == pytest.approx(675)


def test_ex1_taxi_posteriors(mod):
    assert mod.taxi_posterior(H.PRIOR_BLUE_A, BLUE_A) == pytest.approx(0.25)          # (a), solution 03 p2: 0.25
    assert mod.taxi_posterior(H.PRIOR_BLUE_B, BLUE_A) == pytest.approx(9 / 16)        # (b), 0.5625
    assert mod.taxi_posterior(H.PRIOR_BLUE_B, BLUE_THEN_GREEN) == pytest.approx(9 / 16)  # (c): no change
    says_green = mod.taxi_posterior(H.PRIOR_BLUE_A, [(H.RELIABILITY, "green")])
    assert says_green == pytest.approx(0.1 * 0.25 / (0.1 * 0.25 + 0.9 * 0.75))      # a "green" statement


def test_ex1_the_base_rate_decides(mod):
    """The posterior equals the reliability only when the prior is 0.5. A coin-flip witness changes nothing."""
    assert mod.taxi_posterior(0.5, BLUE_A) == pytest.approx(H.RELIABILITY)
    rng = np.random.default_rng(7)
    for p, r in rng.uniform(0.05, 0.95, (20, 2)):
        one = mod.taxi_posterior(p, [(r, "blue")])
        assert mod.taxi_posterior(p, [(r, "blue"), (0.5, "green")]) == pytest.approx(one)
        assert mod.taxi_posterior(p, [(r, "blue"), (0.5, "blue")]) == pytest.approx(one)
        assert mod.taxi_posterior(p, [(0.8, "green"), (r, "blue")]) == pytest.approx(
            mod.taxi_posterior(p, [(r, "blue"), (0.8, "green")]))           # the order of the witnesses does not matter


def test_ex1_monte_carlo_counts_match(mod):
    # A count of n cases misses p by about sqrt(p (1 - p) / n). 5 standard errors: for a random seed each check
    # fails with probability 5.7e-7, all three together below 2e-6.
    for prior, statements in ((H.PRIOR_BLUE_A, BLUE_A), (H.PRIOR_BLUE_B, BLUE_A), (H.PRIOR_BLUE_B, BLUE_THEN_GREEN)):
        exact = mod.taxi_posterior(prior, statements)
        estimate, n_match = mod.monte_carlo_taxi(prior, statements, N_MC, seed=11)
        assert 0.1 * N_MC < n_match < N_MC
        assert abs(estimate - exact) < 5 * H.standard_error(exact, n_match)


def test_ex1_monte_carlo_is_seeded(mod):
    assert mod.monte_carlo_taxi(0.3, BLUE_A, 10_000, seed=3) == mod.monte_carlo_taxi(0.3, BLUE_A, 10_000, seed=3)
    assert mod.monte_carlo_taxi(0.3, BLUE_A, 10_000, seed=3) != mod.monte_carlo_taxi(0.3, BLUE_A, 10_000, seed=4)


# --- Ex 2 -------------------------------------------------------------------------------------------------

def test_ex2a_vacuum_posterior(mod):
    assert float(mod.vacuum_posterior_dirty(0.5)) == pytest.approx(1 / 18)   # solution 03 p6: 0.0556
    assert float(mod.vacuum_posterior_dirty(0.0)) == pytest.approx(0.125)    # solution 03 p6: 0.125
    q = np.linspace(0.0, 1.0, 11)
    np.testing.assert_allclose(mod.vacuum_posterior_dirty(q), (0.09 - 0.09 * q) / (0.72 + 0.18 * q))


def test_ex2b_lower_bound_comes_from_a_clean_floor(mod):
    q = np.linspace(0.0, 1.0, 101)
    post = mod.vacuum_posterior_dirty(q)
    assert (np.diff(post) < 0).all()                                     # falls with q: the bounds sit at the ends
    assert post[-1] == pytest.approx(0.0, abs=1e-15)                     # q = 1: lower bound 0
    assert post[0] == pytest.approx(0.125)                               # q = 0: upper bound 0.125


def test_ex2_monte_carlo_counts_match(mod):
    # Same 5-standard-error rule as in Ex 1.
    for q in (0.5, 0.0):
        exact = float(mod.vacuum_posterior_dirty(q))
        estimate, n_match = mod.monte_carlo_vacuum(q, N_MC, seed=12)
        assert abs(estimate - exact) < 5 * H.standard_error(exact, n_match)
    estimate, _ = mod.monte_carlo_vacuum(1.0, N_MC, seed=12)
    assert estimate == 0.0                                               # no dirty floor at all


# --- Lecture extension (05-prob-intro p24) -------------------------------------------------------------------

def test_deck05_repeated_measurement_flips_the_belief(mod):
    p2 = mod.repeated_measurements(H.PITFALL_PRIOR_X1, H.PITFALL_P_Z_X1, H.PITFALL_P_Z_X2, 40)
    assert p2.shape == (41,)
    assert p2[0] == pytest.approx(0.01)
    flip = int(np.argmax(p2 > 0.5))
    assert flip == 19                                                    # log(99) / log(9/7) = 18.28
    assert math.log(99) / math.log(9 / 7) == pytest.approx(18.28, abs=0.01)
    assert (np.diff(p2) > 0).all()
