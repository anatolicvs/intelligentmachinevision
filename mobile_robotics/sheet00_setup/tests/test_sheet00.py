"""Tests of sheet 00 (ours). They run against solution.py, or against exercise.py with MR_TARGET=exercise."""

import math

import numpy as np
import pytest

N = 100_000


def test_ex1_f_at_known_points(mod):
    assert mod.f(0.0) == pytest.approx(1.0)
    assert mod.f(np.pi) == pytest.approx(-math.exp(math.pi))
    assert mod.f(np.pi / 2) == pytest.approx(0.0, abs=1e-12)


def test_ex1_f_works_on_arrays(mod):
    x = np.linspace(-1.0, 1.0, 7)
    np.testing.assert_allclose(mod.f(x), np.cos(x) * np.exp(x))


def test_ex2_plot_covers_the_interval_and_writes_a_png(mod, tmp_path):
    path = tmp_path / "f.png"
    x, y = mod.plot_f(path)
    assert x[0] == pytest.approx(-2 * np.pi) and x[-1] == pytest.approx(2 * np.pi)
    np.testing.assert_allclose(y, np.cos(x) * np.exp(x))
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_ex3_same_seed_same_numbers_other_seed_other_numbers(mod):
    a, b = mod.draw_samples(1000, seed=7), mod.draw_samples(1000, seed=7)
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[1], b[1])
    c = mod.draw_samples(1000, seed=8)
    assert not np.array_equal(a[0], c[0])


def test_ex3_samples_match_their_distributions(mod):
    normal, uniform = mod.draw_samples(N, seed=123)
    assert normal.shape == uniform.shape == (N,)
    assert uniform.min() >= 0.0 and uniform.max() < 10.0
    # A sample mean misses the true mean by about one standard error (std / sqrt(n)).
    # 5 standard errors: a correct sampler fails this with a probability below 1e-6.
    assert abs(normal.mean() - 5.0) < 5 * 2.0 / math.sqrt(N)
    uniform_std = 10.0 / math.sqrt(12.0)
    assert abs(uniform.mean() - 5.0) < 5 * uniform_std / math.sqrt(N)
    # The sample std of a normal sample misses sigma by about sigma / sqrt(2 n).
    assert abs(normal.std() - 2.0) < 5 * 2.0 / math.sqrt(2 * N)


def test_ex3_stats_are_mean_and_population_std(mod):
    x = np.array([1.0, 2.0, 3.0, 4.0])
    mean, std = mod.sample_stats(x)
    assert isinstance(mean, float) and isinstance(std, float)
    assert mean == pytest.approx(2.5)
    assert std == pytest.approx(math.sqrt(1.25))      # divide by n, not n - 1


def test_ex3_histograms_write_a_png(mod, tmp_path):
    normal, uniform = mod.draw_samples(2000, seed=1)
    path = tmp_path / "hist.png"
    mod.plot_histograms(normal, uniform, path)
    assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


@pytest.mark.private
def test_official_solution_script_exists():
    """The official solution of sheet 00 is one script in the private copy. We only check that it is there."""
    from mobile_robotics import course
    assert (course.official_solution_dir(0) / "myfirstscript.py").is_file()
