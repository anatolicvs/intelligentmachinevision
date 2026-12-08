"""Sheet 00, Python setup: our reference solution.

Tasks in our words (sheet00.pdf p1-2, private copy):
  Ex 1   f(x) = cos(x) * exp(x) as a Python function.
  Ex 2   Plot f on [-2 pi, 2 pi]. Save the plot as a PNG file.
  Ex 3   Draw 100,000 normal samples (mean 5, std 2) and 100,000 uniform samples on [0, 10].
         Compare their mean and standard deviation with the true values. Plot histograms. Fix the seed.

Try exercise.py first. Compare with this file after your tests pass or when you are stuck.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

NORMAL_MEAN, NORMAL_STD = 5.0, 2.0
UNIFORM_LOW, UNIFORM_HIGH = 0.0, 10.0


def f(x):
    """Ex 1: f(x) = cos(x) * exp(x) for a number or a NumPy array."""
    return np.cos(x) * np.exp(x)


def plot_f(path: str | pathlib.Path, n: int = 400) -> tuple[np.ndarray, np.ndarray]:
    """Ex 2: plot f on [-2 pi, 2 pi], save a PNG file at `path`, and return the points (x, y)."""
    x = np.linspace(-2.0 * np.pi, 2.0 * np.pi, n)
    y = f(x)
    fig, ax = plt.subplots(figsize=(6, 3.5))
    ax.plot(x, y)
    ax.axhline(0.0, color="0.6", lw=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("cos(x) exp(x)")
    ax.set_title("Sheet 00, Ex 2")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return x, y


def draw_samples(n: int = 100_000, seed: int = 123) -> tuple[np.ndarray, np.ndarray]:
    """Ex 3a, 3b, 3e: n normal samples (mean 5, std 2) and n uniform samples on [0, 10), from one seeded generator.

    The official solution seeds the global NumPy state (np.random.seed). We use a Generator object:
    it gives the same numbers for the same seed, and no other code can change its state.
    """
    rng = np.random.default_rng(seed)
    normal = rng.normal(NORMAL_MEAN, NORMAL_STD, n)
    uniform = rng.uniform(UNIFORM_LOW, UNIFORM_HIGH, n)
    return normal, uniform


def sample_stats(samples: np.ndarray) -> tuple[float, float]:
    """Ex 3c: mean and standard deviation of the samples. The std divides by n (NumPy default, ddof=0)."""
    return float(np.mean(samples)), float(np.std(samples))


def plot_histograms(normal: np.ndarray, uniform: np.ndarray, path: str | pathlib.Path, bins: int = 100) -> None:
    """Ex 3d: one histogram for each sample, scaled as a density, with the true density on top. Save a PNG file."""
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    ax = axes[0]
    _, edges, _ = ax.hist(normal, bins=bins, density=True, color="tab:blue", alpha=0.6, label="samples")
    x = np.linspace(edges[0], edges[-1], 400)
    pdf = np.exp(-0.5 * ((x - NORMAL_MEAN) / NORMAL_STD) ** 2) / (NORMAL_STD * np.sqrt(2.0 * np.pi))
    ax.plot(x, pdf, color="tab:red", lw=2, label="true density")
    ax.set_title(f"normal, mean {NORMAL_MEAN:g}, std {NORMAL_STD:g}")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.hist(uniform, bins=bins, density=True, color="tab:green", alpha=0.6, label="samples")
    ax.plot([UNIFORM_LOW, UNIFORM_HIGH], [1.0 / (UNIFORM_HIGH - UNIFORM_LOW)] * 2, color="tab:red", lw=2, label="true density")
    ax.set_title(f"uniform on [{UNIFORM_LOW:g}, {UNIFORM_HIGH:g}]")
    ax.legend(fontsize=8)
    for ax in axes:
        ax.set_xlabel("value")
        ax.set_ylabel("density")
    fig.suptitle("Sheet 00, Ex 3")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
