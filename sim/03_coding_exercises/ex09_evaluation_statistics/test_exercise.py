"""
Tests for ex09_evaluation_statistics.

Runnable two ways:
    python test_exercise.py                  # discovers and runs all test_*
    pytest test_exercise.py

By default this imports the reference implementation from `solution.py`.
Set SIM_IMPL=exercise to instead test the candidate-facing stub in
`exercise.py` (expected to fail with NotImplementedError until filled in).
"""

from __future__ import annotations

import importlib
import os
import sys
import traceback

import numpy as np

_IMPL_NAME = "exercise" if os.environ.get("SIM_IMPL") == "exercise" else "solution"
_impl = importlib.import_module(_IMPL_NAME)

wilson_interval = _impl.wilson_interval
required_trials = _impl.required_trials
compare_policies_bootstrap = _impl.compare_policies_bootstrap
two_proportion_z_test = _impl.two_proportion_z_test
sim_real_correlation = _impl.sim_real_correlation
sequential_stopping_rule = _impl.sequential_stopping_rule
EvalHarness = _impl.EvalHarness


# --------------------------------------------------------------------------
# 1. wilson_interval
# --------------------------------------------------------------------------
def test_wilson_interval_matches_known_8_of_10():
    """8/10 successes at 95% is a textbook Wilson value: ~0.49-0.94."""
    result = wilson_interval(8, 10, z=1.96)
    assert abs(result.p_hat - 0.8) < 1e-9
    assert abs(result.lower - 0.4902) < 1e-3, result.lower
    assert abs(result.upper - 0.9433) < 1e-3, result.upper
    assert result.lower <= result.p_hat <= result.upper


def test_wilson_interval_stays_within_unit_interval_at_extremes():
    """At k=n (all successes) or k=0, Wilson must stay inside [0, 1] with
    non-zero width -- unlike the Wald interval, which breaks here."""
    hi = wilson_interval(10, 10, z=1.96)
    lo = wilson_interval(0, 10, z=1.96)
    assert 0.0 <= hi.lower < hi.upper <= 1.0
    assert 0.0 <= lo.lower < lo.upper <= 1.0
    assert hi.upper <= 1.0 + 1e-12
    assert lo.lower >= -1e-12


def test_wilson_interval_narrows_with_more_trials():
    """Same observed rate, more trials -> tighter interval."""
    narrow = wilson_interval(40, 50, z=1.96)  # 80%
    wide = wilson_interval(16, 20, z=1.96)  # also 80%
    assert narrow.half_width < wide.half_width


def test_wilson_interval_rejects_bad_inputs():
    try:
        wilson_interval(11, 10)
        assert False, "expected ValueError for successes > n"
    except ValueError:
        pass
    try:
        wilson_interval(1, 0)
        assert False, "expected ValueError for n <= 0"
    except ValueError:
        pass


# --------------------------------------------------------------------------
# 2. required_trials
# --------------------------------------------------------------------------
def test_required_trials_grows_as_half_width_shrinks():
    n_wide = required_trials(0.8, 0.15, z=1.96)
    n_medium = required_trials(0.8, 0.08, z=1.96)
    n_tight = required_trials(0.8, 0.03, z=1.96)
    assert n_wide < n_medium < n_tight, (n_wide, n_medium, n_tight)


def test_required_trials_actually_achieves_target_half_width():
    """The n returned must genuinely give a Wilson half-width <= target
    when plugged back through wilson_interval with the same p_hat."""
    p_hat, half_width, z = 0.8, 0.08, 1.96
    n = required_trials(p_hat, half_width, z=z)
    k = round(p_hat * n)
    result = wilson_interval(k, n, z=z)
    assert result.half_width <= half_width + 0.01, (n, result.half_width)
    # And n - 1 trials should not (over)achieve it by a wide margin --
    # loosely check we didn't grossly overshoot the minimal n.
    if n > 1:
        k_prev = round(p_hat * (n - 1))
        prev = wilson_interval(k_prev, n - 1, z=z)
        assert prev.half_width >= half_width - 0.02


def test_required_trials_matches_ballpark_from_research_notes():
    """research_notes/07_evaluation_deployment_mlops.md reports Wilson
    half-width at p=0.8 for n in {10,30,50,100,200} as roughly
    0.23/0.14/0.11/0.08/0.055. required_trials should invert that
    relationship to roughly the same n's (allow generous slack since the
    note's numbers are rounded)."""
    n_for_011 = required_trials(0.8, 0.11, z=1.96)
    n_for_008 = required_trials(0.8, 0.08, z=1.96)
    assert 35 <= n_for_011 <= 65, n_for_011
    assert 80 <= n_for_008 <= 120, n_for_008


# --------------------------------------------------------------------------
# 3. compare_policies_bootstrap
# --------------------------------------------------------------------------
def test_bootstrap_detects_large_difference():
    """0.9 vs 0.5 at n=50 each is a huge gap -- the bootstrap CI on the
    difference should exclude 0, and p_b_not_worse should be tiny."""
    rng = np.random.default_rng(1234)
    a = (rng.random(50) < 0.9).astype(int)
    b = (rng.random(50) < 0.5).astype(int)
    result = compare_policies_bootstrap(a, b, n_boot=4000, seed=0)
    assert result.diff > 0.2, result.diff
    assert result.ci_lower > 0.0, result
    assert result.p_b_not_worse < 0.05, result.p_b_not_worse


def test_bootstrap_does_not_falsely_detect_null_difference():
    """Two draws from the *same* underlying rate should, across several
    seeds, mostly fail to exclude 0 from the CI -- majority of seeds must
    show p_b_not_worse well above a tiny threshold (i.e. not confidently
    concluding a difference exists when there isn't one)."""
    n_null_detected = 0
    n_seeds = 8
    for seed in range(n_seeds):
        rng = np.random.default_rng(1000 + seed)
        a = (rng.random(50) < 0.6).astype(int)
        b = (rng.random(50) < 0.6).astype(int)
        result = compare_policies_bootstrap(a, b, n_boot=2000, seed=seed)
        ci_excludes_zero = result.ci_lower > 0.0 or result.ci_upper < 0.0
        if ci_excludes_zero:
            n_null_detected += 1
    # With a true null difference, a 95%-style CI should exclude 0 only
    # rarely; allow some slack for randomness but the majority must not.
    assert n_null_detected <= n_seeds // 2, n_null_detected


def test_bootstrap_is_deterministic_given_seed():
    a = [1] * 8 + [0] * 2
    b = [1] * 4 + [0] * 6
    r1 = compare_policies_bootstrap(a, b, n_boot=500, seed=42)
    r2 = compare_policies_bootstrap(a, b, n_boot=500, seed=42)
    assert r1 == r2


# --------------------------------------------------------------------------
# 4. two_proportion_z_test
# --------------------------------------------------------------------------
def test_two_proportion_z_test_large_gap_is_significant():
    result = two_proportion_z_test(45, 50, 25, 50)
    assert abs(result.p_a - 0.9) < 1e-9
    assert abs(result.p_b - 0.5) < 1e-9
    assert result.z_stat > 3.0
    assert result.p_value < 0.001


def test_two_proportion_z_test_identical_rates_not_significant():
    result = two_proportion_z_test(25, 50, 25, 50)
    assert abs(result.z_stat) < 1e-9
    assert result.p_value > 0.99


def test_two_proportion_z_test_is_symmetric_in_p_value():
    ab = two_proportion_z_test(30, 40, 10, 40)
    ba = two_proportion_z_test(10, 40, 30, 40)
    assert abs(ab.p_value - ba.p_value) < 1e-9
    assert abs(ab.z_stat + ba.z_stat) < 1e-9


# --------------------------------------------------------------------------
# 5. sim_real_correlation
# --------------------------------------------------------------------------
def test_mmrv_zero_for_rank_consistent_pairs():
    sim = np.array([0.95, 0.80, 0.55, 0.30])
    real = np.array([0.90, 0.70, 0.50, 0.20])
    result = sim_real_correlation(sim, real)
    assert result.mmrv == 0.0
    assert result.rank_preserved is True
    assert result.pearson_r > 0.9


def test_mmrv_positive_for_swapped_pair():
    """Swap the ranking of the two most different policies -> mmrv > 0
    and rank_preserved is False."""
    sim = np.array([0.30, 0.95, 0.55, 0.80])  # swapped best/worst vs real
    real = np.array([0.90, 0.20, 0.50, 0.70])
    result = sim_real_correlation(sim, real)
    assert result.mmrv > 0.0
    assert result.rank_preserved is False


def test_sim_real_correlation_requires_at_least_two_policies():
    try:
        sim_real_correlation([0.5], [0.5])
        assert False, "expected ValueError for a single policy"
    except ValueError:
        pass


# --------------------------------------------------------------------------
# 6. sequential_stopping_rule
# --------------------------------------------------------------------------
def test_sequential_rule_stops_early_for_clearly_good_policy():
    """A policy succeeding on essentially every trial should let the rule
    stop well before exhausting a long outcome list, comfortably above a
    low threshold."""
    outcomes = [1] * 40
    result = sequential_stopping_rule(outcomes, threshold=0.5, z=1.96, min_trials=5)
    assert result.stopped is True
    assert result.decision == "above"
    assert result.n_used < len(outcomes)
    assert result.ci_lower > 0.5


def test_sequential_rule_stops_below_for_clearly_bad_policy():
    outcomes = [0] * 40
    result = sequential_stopping_rule(outcomes, threshold=0.5, z=1.96, min_trials=5)
    assert result.stopped is True
    assert result.decision == "below"
    assert result.n_used < len(outcomes)
    assert result.ci_upper < 0.5


def test_sequential_rule_undecided_for_borderline_policy():
    """A policy right at the threshold, with limited trials, should not
    confidently resolve -- the rule should run out of outcomes undecided
    (or at least not incorrectly claim 'above' or 'below' with high
    early confidence for a rate this close to the threshold)."""
    rng = np.random.default_rng(7)
    outcomes = (rng.random(20) < 0.5).astype(int).tolist()
    result = sequential_stopping_rule(outcomes, threshold=0.5, z=1.96, min_trials=5)
    if result.stopped:
        # If it did stop, the CI at the stopping point must genuinely
        # exclude 0.5 (internal consistency, not a free pass).
        assert result.ci_lower > 0.5 or result.ci_upper < 0.5
    else:
        assert result.decision == "undecided"
        assert result.n_used == len(outcomes)


# --------------------------------------------------------------------------
# 7. EvalHarness
# --------------------------------------------------------------------------
def test_harness_report_contains_per_condition_rates():
    conditions = ["easy", "cluttered", "novel_object"]
    # A policy_fn whose success probability depends on the condition, so
    # the per-condition rates in the report should visibly differ.
    cond_p = {"easy": 0.95, "cluttered": 0.5, "novel_object": 0.1}

    def policy_fn(rng, condition, episode_index):
        return bool(rng.random() < cond_p[condition])

    harness = EvalHarness(conditions, n_episodes_per_condition=40, seed=0)
    results = harness.run(policy_fn)

    assert set(results.keys()) == set(conditions)
    for condition in conditions:
        res = results[condition]
        assert res.n == 40
        assert 0 <= res.successes <= 40
        assert res.condition == condition

    # Easy should clearly beat novel_object given the probabilities above.
    assert results["easy"].p_hat > results["novel_object"].p_hat

    report = harness.report()
    assert isinstance(report, str)
    for condition in conditions:
        assert condition in report
    assert "overall" in report.lower()
    # Should look like a markdown table.
    assert "|" in report


def test_harness_is_deterministic_given_seed():
    conditions = ["a", "b"]

    def policy_fn(rng, condition, episode_index):
        return bool(rng.random() < 0.5)

    h1 = EvalHarness(conditions, n_episodes_per_condition=20, seed=99)
    r1 = h1.run(policy_fn)
    h2 = EvalHarness(conditions, n_episodes_per_condition=20, seed=99)
    r2 = h2.run(policy_fn)
    for condition in conditions:
        assert r1[condition].successes == r2[condition].successes


def test_harness_report_before_run_raises():
    harness = EvalHarness(["only"], n_episodes_per_condition=5, seed=0)
    try:
        harness.report()
        assert False, "expected RuntimeError before run()"
    except RuntimeError:
        pass


# --------------------------------------------------------------------------
# __main__ runner: discover and run every test_* function.
# --------------------------------------------------------------------------
def _run_all():
    module = sys.modules[__name__]
    test_names = sorted(
        name for name in dir(module) if name.startswith("test_") and callable(getattr(module, name))
    )

    print(f"Running {len(test_names)} tests against implementation: '{_IMPL_NAME}'\n")

    n_passed = 0
    n_failed = 0
    for name in test_names:
        test_fn = getattr(module, name)
        try:
            test_fn()
        except Exception as exc:  # noqa: BLE001
            n_failed += 1
            print(f"FAIL: {name}")
            print(f"      {type(exc).__name__}: {exc}")
            if os.environ.get("SIM_VERBOSE"):
                traceback.print_exc()
        else:
            n_passed += 1
            print(f"PASS: {name}")

    print(f"\n{n_passed} passed, {n_failed} failed out of {len(test_names)} tests.")
    return n_failed == 0


if __name__ == "__main__":
    ok = _run_all()
    sys.exit(0 if ok else 1)
