"""The statistics of report.py against independent computations: the t density, seeded coverage, enumeration."""

import itertools
import math

import numpy as np
import pytest

import report


def t_cdf(q: float, df: int) -> float:
    """P(T <= q) for Student's t, by Simpson's rule on the density from 0 to q."""
    c = math.gamma((df + 1) / 2) / (math.sqrt(df * math.pi) * math.gamma(df / 2))
    x = np.linspace(0.0, q, 200_001)
    f = c * (1.0 + x**2 / df) ** (-(df + 1) / 2)
    h = x[1] - x[0]
    return 0.5 + h / 3 * (f[0] + f[-1] + 4 * f[1:-1:2].sum() + 2 * f[2:-1:2].sum())


@pytest.mark.parametrize("df", sorted(report.T95_DF))
def test_t_table_is_the_two_sided_95_quantile(df):
    # The table has 3 decimals. The density is below 0.4, so a rounding of 0.0005 moves the probability by under 2e-4.
    assert abs(t_cdf(report.T95_DF[df], df) - 0.975) < 2e-4


def test_interval_of_a_hand_made_case():
    # 1, 2, 3, 4: mean 2.5, sample standard deviation sqrt(5/3), 3 degrees of freedom.
    out = report.interval([1.0, 2.0, 3.0, 4.0])
    assert out["mean"] == 2.5 and out["n"] == 4
    assert abs(out["half_width"] - 3.182 * math.sqrt(5 / 3) / 2) < 1e-4


def test_welch_interval_covers_the_true_difference():
    # 20,000 seeded pairs of samples, 4 values each, standard deviations 1 and 3. Rounding the degrees of freedom down
    # makes the interval wider, so the coverage is at least 95 %. Standard error of the coverage: 0.0015.
    rng, hits, draws = np.random.default_rng(0), 0, 20_000
    for _ in range(draws):
        a, b = rng.normal(1.0, 1.0, 4), rng.normal(0.0, 3.0, 4)
        out = report.difference(a, b)
        hits += out["low"] - 1e-4 <= 1.0 <= out["high"] + 1e-4
    assert 0.947 <= hits / draws <= 0.99


def test_paired_interval_is_exact_for_normal_differences():
    # Strongly correlated pairs: the paired interval is the one-sample t interval of the differences, exact for normal
    # data. 20,000 seeded draws: 4 standard errors are 0.006.
    rng, hits, draws = np.random.default_rng(1), 0, 20_000
    for _ in range(draws):
        common = rng.normal(0.0, 5.0, 4)
        a, b = common + 0.3 + rng.normal(0.0, 0.2, 4), common
        out = report.difference(a, b, paired=True)
        hits += out["low"] - 1e-4 <= 0.3 <= out["high"] + 1e-4
    assert abs(hits / draws - 0.95) < 0.006


def test_no_signal_share_by_enumeration():
    # Every group of `size` answers out of n, counted one by one.
    for n, size in ((8, 2), (8, 3), (10, 4)):
        for right in range(n + 1):
            answers = [1] * right + [0] * (n - right)
            groups = list(itertools.combinations(range(n), size))
            same = sum(len({answers[i] for i in g}) == 1 for g in groups)
            assert abs(report.no_signal_share(right, n, size) - same / len(groups)) < 1e-12


def test_notebook_08_shows_the_numbers_of_the_summary():
    # interactive_math/post_training/08_sampling_temperature.py copies the stage temperature, rounded to 3 decimals.
    import ast
    import json
    import pathlib

    repo = pathlib.Path(report.__file__).resolve().parents[2]
    summary = repo / "reinforcement_learning/post_training/results/summary.json"
    notebook = repo / "interactive_math/post_training/08_sampling_temperature.py"
    if not (summary.exists() and notebook.exists()):
        pytest.skip("results/summary.json or notebook 08 is missing")
    tree = ast.parse(notebook.read_text())
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "measured_runs")
    function.decorator_list = []
    space: dict = {}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(notebook), "exec"), space)
    shown, stored = space["measured_runs"](), json.loads(summary.read_text())["temperature"]
    assert set(shown) == set(stored)
    for arm, run in shown.items():
        truth = stored[arm]
        assert (run["temperature"], run["penalty"]) == (truth["temperature"], truth["penalty"])
        assert np.allclose(run["test_accuracy"], truth["test_accuracy"]["values"], atol=5e-4 + 1e-9, rtol=0)
        for key in ("logprob", "val_accuracy"):
            table = {row[0]: row[1:] for row in truth[key]}
            for step, *values in run[key]:
                assert np.allclose(values, table[step], atol=5e-4 + 1e-9, rtol=0), (arm, key, step)
        assert [row[0] for row in run["val_accuracy"]] == [row[0] for row in truth["val_accuracy"]]
