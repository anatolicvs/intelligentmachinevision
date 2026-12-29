"""Sheet 00, Python setup: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 00
Read README.md of this folder first. The functions match solution.py one to one.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
import numpy as np  # noqa: E402,F401

NORMAL_MEAN, NORMAL_STD = 5.0, 2.0
UNIFORM_LOW, UNIFORM_HIGH = 0.0, 10.0


def f(x):
    """Ex 1: return cos(x) * exp(x). It must work for a number and for a NumPy array (use np.cos, np.exp)."""
    raise NotImplementedError("sheet 00, Ex 1: f(x) = cos(x) exp(x)")


def plot_f(path: str | pathlib.Path, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Ex 2: make n points x on [-2 pi, 2 pi] (both ends included), plot f(x), save a PNG file at `path`.

    Return (x, y). Close the figure after you save it.
    """
    raise NotImplementedError("sheet 00, Ex 2: plot f on [-2 pi, 2 pi] and save a PNG file")


def draw_samples(n: int = 100_000, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3a, 3b, 3e: return (normal, uniform).

    normal: n samples, mean NORMAL_MEAN, std NORMAL_STD. uniform: n samples on [UNIFORM_LOW, UNIFORM_HIGH).
    Take both from one generator: np.random.default_rng(seed). The same seed must give the same numbers.
    """
    raise NotImplementedError("sheet 00, Ex 3a/3b/3e: draw the samples from a seeded generator")


def sample_stats(samples: np.ndarray) -> tuple[float, float]:
    """Ex 3c: return (mean, standard deviation) of the samples as two Python floats. Divide by n (np.std default)."""
    raise NotImplementedError("sheet 00, Ex 3c: mean and standard deviation")


def plot_histograms(normal: np.ndarray, uniform: np.ndarray, path: str | pathlib.Path, bins: int = 100) -> None:
    """Ex 3d: two histograms (density=True), each with its true density as a line. Save one PNG file at `path`."""
    raise NotImplementedError("sheet 00, Ex 3d: histograms with the true densities")
