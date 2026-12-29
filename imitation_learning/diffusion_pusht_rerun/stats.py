"""Small statistics of the lesson (ours): the Wilson interval of a success rate, the normal interval of a mean,
and the exact McNemar test of two policies on the same seeds. Standard library only.

Wilson interval: E. B. Wilson, "Probable inference, the law of succession, and statistical inference",
Journal of the American Statistical Association 22 (1927) 209-212. Formula with z = 1.96 for 95 %:

    centre = (p + z^2 / (2 n)) / (1 + z^2 / n)
    half   = z / (1 + z^2 / n) * sqrt(p (1 - p) / n + z^2 / (4 n^2))
"""

from __future__ import annotations

import math

Z95 = 1.959963984540054  # the 0.975 quantile of the standard normal distribution


def wilson(successes: int, n: int, z: float = Z95) -> tuple[float, float]:
    """Wilson score interval (low, high) of a success rate, as fractions in [0, 1]."""
    if n <= 0:
        raise ValueError("n must be positive")
    if not 0 <= successes <= n:
        raise ValueError("successes must lie in [0, n]")
    p = successes / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z / denominator * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, centre - half), min(1.0, centre + half)


def mean_interval(values: list[float], z: float = Z95) -> dict:
    """Mean, sample standard deviation and the normal 95 % interval of the mean (mean +- z s / sqrt(n))."""
    n = len(values)
    if n < 2:
        raise ValueError("need at least 2 values")
    mean = sum(values) / n
    sd = math.sqrt(sum((v - mean) ** 2 for v in values) / (n - 1))
    half = z * sd / math.sqrt(n)
    return {"mean": mean, "sd": sd, "low": mean - half, "high": mean + half, "n": n}


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Two-sided exact McNemar p-value: a binomial test of the discordant pairs with p = 1/2.

    only_a: seeds where only policy A succeeds; only_b: seeds where only policy B succeeds.
    """
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def success_summary(successes: list[bool]) -> dict:
    """Count, rate in percent and the 95 % Wilson interval in percent."""
    n, k = len(successes), sum(bool(s) for s in successes)
    low, high = wilson(k, n)
    return {"n": n, "successes": k, "pc_success": 100 * k / n, "wilson95_low": 100 * low, "wilson95_high": 100 * high}


def paired(a: dict[int, bool], b: dict[int, bool]) -> dict:
    """The 2 x 2 table of two policies on the same seeds, and the exact McNemar p-value."""
    seeds = sorted(set(a) & set(b))
    both = sum(a[s] and b[s] for s in seeds)
    only_a = sum(a[s] and not b[s] for s in seeds)
    only_b = sum(b[s] and not a[s] for s in seeds)
    neither = len(seeds) - both - only_a - only_b
    return {"seeds": len(seeds), "both": both, "only_first": only_a, "only_second": only_b, "neither": neither,
            "agreement": (both + neither) / len(seeds) if seeds else None,
            "mcnemar_exact_p": mcnemar_exact(only_a, only_b)}
