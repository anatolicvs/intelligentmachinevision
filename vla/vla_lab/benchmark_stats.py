"""How to read a VLA benchmark number: success rates are counts, counts have error bars.

Plain words. A paper reports "98 % on LIBERO". That number is k successes out of n trials. With n = 500 trials the
true success rate can be anywhere between about 96 % and 99 %. So "99 % against 98 %" is no evidence.
This module turns that sentence into numbers.

Source of the lesson: M. Reuss, "State of VLA Research at ICLR 2026" (blog post, October 2025), section
"Practitioner's Guide to Understanding Benchmark Results in VLA Research". The post states the pitfalls and the
rules of thumb. The statistics below are ours; the post gives no formula.

Formulas:
  Wilson score interval: E. B. Wilson (1927), J. Am. Stat. Assoc. 22(158):209-212, doi:10.1080/01621459.1927.10502953.
    Checked in the tests against scipy.stats.binomtest(...).proportion_ci(method="wilson").
  Interval of a difference of two rates: R. G. Newcombe (1998), Statistics in Medicine 17(8):873-890, method 10
    ("hybrid score"): square-and-add the two Wilson intervals. Checked in the tests by its coverage.
  Trials needed: the normal-approximation sample size for two proportions, see `trials_needed`.
    Checked in the tests against the exact power.
  CALVIN average length: the sum over k = 1..5 of the rate of chains with at least k solved tasks (CALVIN, arXiv
    2112.03227). The independent-step model `calvin_average_length` is ours.
"""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from scipy.special import gammaln


def _z(confidence: float) -> float:
    """Two-sided normal quantile: 1.96 for 95 %."""
    return NormalDist().inv_cdf(0.5 + confidence / 2.0)


def wilson_interval(successes: int, trials: int, confidence: float = 0.95) -> tuple[float, float]:
    """Wilson score interval of a success rate. It stays inside [0, 1] and works at 0 and at n successes."""
    if trials <= 0 or not 0 <= successes <= trials:
        raise ValueError("need trials > 0 and 0 <= successes <= trials")
    z, n, p = _z(confidence), float(trials), successes / trials
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    # At 0 or n successes one bound is exactly 0 or 1; clip the rounding noise there.
    low = 0.0 if successes == 0 else max(0.0, center - half)
    high = 1.0 if successes == trials else min(1.0, center + half)
    return float(low), float(high)


def difference_interval(s1: int, n1: int, s2: int, n2: int, confidence: float = 0.95) -> tuple[float, float]:
    """Newcombe (1998) method 10: interval of p1 - p2 for two independent success counts."""
    p1, p2 = s1 / n1, s2 / n2
    l1, u1 = wilson_interval(s1, n1, confidence)
    l2, u2 = wilson_interval(s2, n2, confidence)
    d = p1 - p2
    return float(d - np.hypot(p1 - l1, u2 - p2)), float(d + np.hypot(u1 - p1, p2 - l2))


def distinguishable(s1: int, n1: int, s2: int, n2: int, confidence: float = 0.95) -> bool:
    """Decision rule of this lesson: two results differ only if the interval of their difference excludes 0."""
    low, high = difference_interval(s1, n1, s2, n2, confidence)
    return low > 0.0 or high < 0.0


def _binom_pmf(n: int, p: float) -> np.ndarray:
    """Binomial probabilities for k = 0..n, through log-gamma (stable for n in the thousands)."""
    k = np.arange(n + 1)
    if p <= 0.0:
        return (k == 0).astype(float)
    if p >= 1.0:
        return (k == n).astype(float)
    log_pmf = gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1) + k * np.log(p) + (n - k) * np.log1p(-p)
    return np.exp(log_pmf)


def detection_power(p1: float, p2: float, trials: int, confidence: float = 0.95, tail: float = 1e-10) -> float:
    """Exact probability that `distinguishable` says "different" when the true rates are p1 and p2.

    Both policies get `trials` trials. The sum runs over every pair of success counts whose probability is not
    negligible (`tail`). With p1 == p2 this is the false-alarm rate of the rule.
    """
    pmf1, pmf2 = _binom_pmf(trials, p1), _binom_pmf(trials, p2)
    k1, k2 = np.nonzero(pmf1 > tail)[0], np.nonzero(pmf2 > tail)[0]
    z, n = _z(confidence), float(trials)

    def wilson(k):
        p = k / n
        denom = 1.0 + z * z / n
        center = (p + z * z / (2.0 * n)) / denom
        half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
        return p, center - half, center + half

    pa, la, ua = (v[:, None] for v in wilson(k1))
    pb, lb, ub = (v[None, :] for v in wilson(k2))
    d = pa - pb
    low = d - np.hypot(pa - la, ub - pb)
    high = d + np.hypot(ua - pa, pb - lb)
    different = (low > 0.0) | (high < 0.0)
    return float((pmf1[k1][:, None] * pmf2[k2][None, :] * different).sum())


def trials_needed(p1: float, p2: float, power: float = 0.8, confidence: float = 0.95) -> int:
    """Trials per policy to tell p1 from p2 with the given power (two-sided normal approximation).

    n = (z_a * sqrt(2 * pbar * (1 - pbar)) + z_b * sqrt(p1 * (1 - p1) + p2 * (1 - p2)))^2 / (p1 - p2)^2,
    with pbar the mean of p1 and p2. This is the textbook sample size for two proportions with equal groups.
    Use `detection_power` to check the result exactly.
    """
    if p1 == p2:
        raise ValueError("the two rates are equal: no number of trials separates them")
    z_a, z_b = _z(confidence), NormalDist().inv_cdf(power)
    pbar = 0.5 * (p1 + p2)
    root = z_a * np.sqrt(2.0 * pbar * (1.0 - pbar)) + z_b * np.sqrt(p1 * (1.0 - p1) + p2 * (1.0 - p2))
    return int(np.ceil(root * root / (p1 - p2) ** 2))


def smallest_detectable_gap(base: float, trials: int, power: float = 0.8, confidence: float = 0.95) -> float:
    """Smallest drop below `base` that `trials` trials per policy detect with the given power (bisection, exact power)."""
    low, high = 0.0, base
    if detection_power(base, 0.0, trials, confidence) < power:
        return float("nan")
    for _ in range(40):
        mid = 0.5 * (low + high)
        if detection_power(base, base - mid, trials, confidence) >= power:
            high = mid
        else:
            low = mid
    return float(high)


# ---------------------------------------------------------------------------------------------------------------------
# CALVIN: a chain of 5 instructions. The score is the average number of tasks solved in a row (0 to 5).
# ---------------------------------------------------------------------------------------------------------------------


def calvin_average_length(step_success: float, chain: int = 5) -> float:
    """Average chain length if every task succeeds with the same probability, independently (ours).

    P(at least k tasks) = p^k, so the average length is p + p^2 + ... + p^chain.
    """
    return float(sum(step_success ** k for k in range(1, chain + 1)))


def calvin_step_success(average_length: float, chain: int = 5) -> float:
    """Inverse of `calvin_average_length` by bisection: the per-task success rate behind an average length."""
    if not 0.0 <= average_length <= chain:
        raise ValueError("average length must be in [0, chain]")
    low, high = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (low + high)
        if calvin_average_length(mid, chain) < average_length:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def calvin_standard_error(step_success: float, chains: int = 1000, chain: int = 5) -> float:
    """Standard error of the average length over `chains` chains, same independent-step model (ours).

    E[L] = sum_k p^k and E[L^2] = sum_k (2k - 1) p^k for a length L in 0..chain.
    """
    mean = calvin_average_length(step_success, chain)
    second = sum((2 * k - 1) * step_success ** k for k in range(1, chain + 1))
    return float(np.sqrt(max(second - mean * mean, 0.0) / chains))


# ---------------------------------------------------------------------------------------------------------------------
# The post's rules of thumb as data. Every row is a statement of the post, not a measurement of ours.
# ---------------------------------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RuleOfThumb:
    benchmark: str      # key used by `post_verdict`
    unit: str           # "percent" (success rate) or "avg_len" (CALVIN average chain length, 0 to 5)
    expected: float     # at or above this value the post calls the result expected / standard
    strong: float | None  # at or above this value the post calls it SOTA regime / very good; None: no such statement
    note: str


POST_SECTION = "Practitioner's Guide to Understanding Benchmark Results in VLA Research"

POST_RULES = {
    r.benchmark: r
    for r in (
        RuleOfThumb("libero_spatial", "percent", 95.0, None, "more than 95 % is expected"),
        RuleOfThumb("libero_goal", "percent", 95.0, None, "more than 95 % is expected"),
        RuleOfThumb("libero_object", "percent", 95.0, None, "more than 95 % is expected"),
        RuleOfThumb("libero_long", "percent", 90.0, None, "90 to 95 % is required; lower only for static camera or few-shot"),
        RuleOfThumb("libero_90", "percent", 90.0, None, "90 to 95 % is required; lower only for static camera or few-shot"),
        RuleOfThumb("calvin_abc", "avg_len", 4.0, 4.5, "above 4 is standard, above 4.5 is the SOTA regime"),
        RuleOfThumb("calvin_d", "avg_len", 3.75, 4.0, "3.75 is standard, above 4 is very good"),
        RuleOfThumb("calvin_abcd", "avg_len", 4.5, None, "results above 4.5 are relevant"),
        RuleOfThumb("simpler_google_robot", "percent", 70.0, None, "current SOTA models reach about 70 to 80 %"),
    )
}


def post_verdict(benchmark: str, score: float) -> str:
    """Apply the post's rule of thumb. Returns "below", "expected" or "strong"."""
    rule = POST_RULES[benchmark]
    if rule.strong is not None and score >= rule.strong:
        return "strong"
    return "expected" if score >= rule.expected else "below"
