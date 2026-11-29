"""Stage 1: samples of a normal distribution, made from uniform samples only (sheet 04, Ex 1).

Plain words. A computer gives uniform random numbers. A filter needs normal random numbers.
Three recipes turn uniforms into normals:

    sum of 12 uniforms   L06 p22: 1/2 * sum_{i=1..12} rand(-b, b) has mean 0 and standard deviation b.
    Box-Muller           sheet 04 Ex 1: cos(2 pi u1) * sqrt(-2 log u2) is exactly N(0, 1).
    rejection            L06 p42-43: draw (x, y) in a box, keep x if y <= f(x).

The course also gives a triangular sampler (L06 p20) and the two zero-centered densities (L06 p15).
In both slides `b` is the standard deviation. L07 p9 uses `b` for a variance: see the README pitfalls.

Every function takes a NumPy Generator `rng` and calls only `rng.random` or `rng.uniform`.
The `*_scalar` functions draw one number per call, like the course solution; they exist for the timing table.
"""

from __future__ import annotations

import math
from typing import Callable

import numpy as np

SQRT_2PI = math.sqrt(2.0 * math.pi)


# --- densities (L06 p15) -------------------------------------------------------------------------

def prob_normal(a, b):
    """Zero-centered normal density at the query point `a`, standard deviation `b` (L06 p15)."""
    a = np.asarray(a, dtype=float)
    return np.exp(-0.5 * (a / b) ** 2) / (SQRT_2PI * b)


def prob_triangular(a, b):
    """Zero-centered triangular density with standard deviation `b` (L06 p15). Support |a| <= sqrt(6) b."""
    a = np.asarray(a, dtype=float)
    return np.maximum(0.0, 1.0 / (math.sqrt(6.0) * b) - np.abs(a) / (6.0 * b * b))


# --- samplers, vectorized ------------------------------------------------------------------------

def sample_normal_twelve(rng: np.random.Generator, mu=0.0, sigma=1.0, size=None) -> np.ndarray:
    """L06 p22: mu + 1/2 * sum of 12 draws of rand(-sigma, sigma). Irwin-Hall of order 12, support +-6 sigma."""
    shape = () if size is None else ((size,) if np.isscalar(size) else tuple(size))
    u = rng.uniform(-1.0, 1.0, size=(12,) + shape)
    return mu + sigma * 0.5 * u.sum(axis=0)


def sample_normal_boxmuller(rng: np.random.Generator, mu=0.0, sigma=1.0, size=None) -> np.ndarray:
    """Sheet 04 Ex 1: x = cos(2 pi u1) sqrt(-2 log u2). We use 1 - rng.random() so that u2 is in (0, 1]."""
    u1 = rng.random(size)
    u2 = 1.0 - rng.random(size)
    return mu + sigma * np.cos(2.0 * np.pi * u1) * np.sqrt(-2.0 * np.log(u2))


def sample_distribution(rng: np.random.Generator, f: Callable[[np.ndarray], np.ndarray], b: float,
                        f_max: float, size: int) -> tuple[np.ndarray, int]:
    """L06 p43 rejection sampling on [-b, b], vectorized. Returns (samples, number of proposals).

    Draw x ~ rand(-b, b) and y ~ rand(0, f_max). Keep x when y <= f(x). Repeat until `size` samples exist.
    `f_max` must be at least max f on [-b, b]; otherwise the samples are wrong where f > f_max.
    """
    out = np.empty(0)
    tries = 0
    while out.size < size:
        n = max(64, int(1.2 * (size - out.size) * 4))
        x = rng.uniform(-b, b, n)
        y = rng.uniform(0.0, f_max, n)
        keep = np.nonzero(y <= f(x))[0]
        need = size - out.size
        if keep.size >= need:  # count the proposals up to the last sample that we need
            out = np.concatenate([out, x[keep[:need]]])
            tries += int(keep[need - 1]) + 1
        else:
            out = np.concatenate([out, x[keep]])
            tries += n
    return out, tries


def sample_normal_rejection(rng: np.random.Generator, mu=0.0, sigma=1.0, size=None, width: float = 5.0):
    """Rejection sampling of N(mu, sigma^2) on [mu - width sigma, mu + width sigma] (course solution: width 5)."""
    n = 1 if size is None else int(np.prod(size))
    x, _ = sample_distribution(rng, lambda a: prob_normal(a, sigma), width * sigma, prob_normal(0.0, sigma), n)
    x = mu + x
    return x[0] if size is None else x.reshape(size)


def irwin_hall_cdf(s, n: int = 12) -> np.ndarray:
    """Exact CDF of the sum of n uniforms on [0, 1]: (1/n!) sum_k (-1)^k C(n, k) (s - k)^n, k <= floor(s).

    `sample_normal_twelve` with sigma = 1 returns (sum of 12 uniforms) - 6. Use s = x + 6.
    We use the symmetry F(s) = 1 - F(n - s) above n/2 to avoid cancellation.
    """
    s = np.asarray(s, dtype=float)
    flip = s > 0.5 * n
    t = np.clip(np.where(flip, n - s, s), 0.0, n)
    out = np.zeros_like(t)
    for k in range(n + 1):
        out += np.where(t >= k, (-1.0) ** k * math.comb(n, k) * np.maximum(t - k, 0.0) ** n, 0.0)
    out /= math.factorial(n)
    return np.where(flip, 1.0 - out, out)


def rejection_acceptance_rate(width: float = 5.0) -> float:
    """Exact acceptance of `sample_normal_rejection`: area under f on [-w, w] over the box area 2 w f(0)."""
    return math.erf(width / math.sqrt(2.0)) / (2.0 * width / SQRT_2PI)


def sample_triangular(rng: np.random.Generator, mu=0.0, b=1.0, size=None) -> np.ndarray:
    """L06 p20: sqrt(6)/2 * (rand(-b, b) + rand(-b, b)). Standard deviation b, support +-sqrt(6) b."""
    return mu + 0.5 * math.sqrt(6.0) * (rng.uniform(-b, b, size) + rng.uniform(-b, b, size))


# --- one sample per call, as in the course solution (for the timing table only) -------------------

def sample_normal_twelve_scalar(rng: np.random.Generator, mu: float, sigma: float) -> float:
    return mu + 0.5 * float(rng.uniform(-sigma, sigma, 12).sum())


def sample_normal_boxmuller_scalar(rng: np.random.Generator, mu: float, sigma: float) -> float:
    u1, u2 = rng.random(2)
    return mu + sigma * math.cos(2.0 * math.pi * u1) * math.sqrt(-2.0 * math.log(1.0 - u2))


def sample_normal_rejection_scalar(rng: np.random.Generator, mu: float, sigma: float) -> float:
    f_max = 1.0 / (SQRT_2PI * sigma)
    while True:
        x = rng.uniform(-5.0 * sigma, 5.0 * sigma)
        y = rng.uniform(0.0, f_max)
        if y <= math.exp(-0.5 * (x / sigma) ** 2) / (SQRT_2PI * sigma):
            return mu + x


SAMPLERS = {
    "twelve_uniforms": sample_normal_twelve,
    "box_muller": sample_normal_boxmuller,
    "rejection": sample_normal_rejection,
}
