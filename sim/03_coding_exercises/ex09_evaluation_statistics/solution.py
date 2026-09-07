"""
ex09_evaluation_statistics -- reference solution.

Evaluation statistics for robot policies: confidence intervals on success
rates, sample-size planning, A/B comparison by bootstrap and by a
two-proportion z-test, sim-vs-real evaluation correlation in the spirit of
SimplerEnv / AutoEval (Pearson r + MMRV), a sequential stopping rule, and a
small stratified evaluation harness that produces a markdown report.

Dependencies: python stdlib, numpy, torch only (torch is not actually
needed for this exercise's math, but the repo-wide constraint allows it).
Everything here is deterministic given a seed.

Formula sources (see sim/research_notes/07_evaluation_deployment_mlops.md):
  - Wilson score interval (recommended default over the Wald interval,
    which misbehaves for small n or p near 0/1).
  - Two-proportion z-test with pooled variance under the null of equal
    proportions.
  - MMRV (mean maximum rank violation) as used in the SIMPLER / AutoEval
    line of work to score sim<->real evaluation agreement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score confidence interval for a binomial proportion."""

    p_hat: float
    lower: float
    upper: float
    z: float

    @property
    def half_width(self) -> float:
        return 0.5 * (self.upper - self.lower)


@dataclass(frozen=True)
class BootstrapCompareResult:
    """Result of a percentile-bootstrap comparison of two policies' success
    rates."""

    diff: float  # p_hat_a - p_hat_b (point estimate on the observed data)
    ci_lower: float
    ci_upper: float
    p_b_not_worse: float  # P(diff <= 0) under the bootstrap: A not beaten by B
    n_boot: int


@dataclass(frozen=True)
class TwoProportionZTest:
    """Two-sided two-proportion z-test under a pooled-variance null."""

    p_a: float
    p_b: float
    z_stat: float
    p_value: float


@dataclass(frozen=True)
class SimRealCorrelation:
    """Sim-vs-real evaluation agreement metrics, SIMPLER/AutoEval style."""

    pearson_r: float
    mmrv: float
    rank_preserved: bool
    n_policies: int


@dataclass(frozen=True)
class SequentialResult:
    """Outcome of the sequential stopping rule."""

    stopped: bool
    decision: str  # "above", "below", or "undecided"
    n_used: int
    p_hat: float
    ci_lower: float
    ci_upper: float


@dataclass(frozen=True)
class ConditionResult:
    """Aggregated outcome for a single stratification condition."""

    condition: str
    n: int
    successes: int
    p_hat: float
    ci_lower: float
    ci_upper: float


# ---------------------------------------------------------------------------
# 1. Wilson score interval
# ---------------------------------------------------------------------------


def wilson_interval(successes: int, n: int, z: float = 1.96) -> WilsonInterval:
    """Wilson score confidence interval for a binomial success rate.

    Args:
        successes: number of successes k, 0 <= k <= n.
        n: number of trials, n > 0.
        z: normal-quantile multiplier (1.96 for a 95% two-sided interval,
            2.576 for 99%, 1.645 for a one-sided 95%).

    Returns:
        WilsonInterval(p_hat, lower, upper, z) with 0 <= lower <= p_hat
        <= upper <= 1.

    Why not the Wald interval (p_hat +- z*sqrt(p_hat(1-p_hat)/n))? It can
    exceed [0, 1] and collapses to zero width at p_hat in {0, 1}, both of
    which happen constantly at the trial counts (10-50) used in real robot
    evaluations. The Wilson interval inverts the normal approximation to
    the binomial test instead of using it directly, so it stays inside
    [0, 1] and has non-zero width even at k = 0 or k = n.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if not (0 <= successes <= n):
        raise ValueError("successes must be in [0, n]")

    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2 * n)) / denom
    half_width = z * math.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) / denom
    lower = max(0.0, center - half_width)
    upper = min(1.0, center + half_width)
    return WilsonInterval(p_hat=p_hat, lower=lower, upper=upper, z=z)


def _wilson_half_width(p_hat: float, n: float, z: float) -> float:
    """Wilson half-width as a continuous function of n (n need not be an
    integer here -- used internally by required_trials for root-finding)."""
    z2 = z * z
    denom = 1.0 + z2 / n
    return z * math.sqrt(p_hat * (1 - p_hat) / n + z2 / (4 * n * n)) / denom


# ---------------------------------------------------------------------------
# 2. Required trials for a target CI half-width
# ---------------------------------------------------------------------------


def required_trials(p_hat: float, half_width: float, z: float = 1.96) -> int:
    """Smallest number of trials n such that the Wilson interval around a
    (planning-time) success-rate guess p_hat has half-width <= the target.

    Args:
        p_hat: an a-priori guess of the success rate (e.g. from a pilot run
            or the previous policy's rate). Worst case is p_hat = 0.5.
        half_width: desired half-width of the 95%-style CI, e.g. 0.05 for
            a "+-5 points" evaluation budget.
        z: same z as used for the interval that will be reported later.

    Returns:
        The smallest integer n >= 1 with _wilson_half_width(p_hat, n, z)
        <= half_width, found by exponential search + binary search (the
        Wilson half-width is monotonically decreasing in n, so this is
        well-posed).

    Note: this treats "successes" as the continuous quantity p_hat * n
    rather than rounding to an integer trial count -- for planning
    purposes (deciding a budget before data exists) this is the standard
    approach and matches the usual closed-form n ~= z^2 p(1-p) / hw^2
    (Wald sample-size formula) to within a trial or two, while staying
    consistent with the Wilson interval used everywhere else in this file.
    """
    if not (0.0 < half_width):
        raise ValueError("half_width must be positive")
    if not (0.0 <= p_hat <= 1.0):
        raise ValueError("p_hat must be in [0, 1]")

    # Degenerate case: p_hat in {0, 1} still needs a finite n; clamp
    # slightly away from the boundary so the half-width is well-defined
    # and shrinks smoothly (matches how Wilson behaves for real k, n).
    p = min(max(p_hat, 1e-9), 1.0 - 1e-9)

    # Exponential search for an upper bound on n.
    n_hi = 2
    while _wilson_half_width(p, n_hi, z) > half_width:
        n_hi *= 2
        if n_hi > 10**9:
            raise RuntimeError("required_trials: half_width too small to reach")

    n_lo = 1
    if _wilson_half_width(p, n_lo, z) <= half_width:
        return 1

    # Binary search on integers in (n_lo, n_hi] for the smallest n that
    # satisfies the half-width target (half-width is strictly decreasing
    # in n, so this is a standard monotone predicate search).
    while n_hi - n_lo > 1:
        mid = (n_lo + n_hi) // 2
        if _wilson_half_width(p, mid, z) <= half_width:
            n_hi = mid
        else:
            n_lo = mid
    return n_hi


# ---------------------------------------------------------------------------
# 3. Bootstrap comparison of two policies
# ---------------------------------------------------------------------------


def compare_policies_bootstrap(
    a_successes: Sequence[int],
    b_successes: Sequence[int],
    n_boot: int = 10000,
    seed: int = 0,
) -> BootstrapCompareResult:
    """Percentile-bootstrap comparison of two policies' per-episode binary
    outcomes.

    Args:
        a_successes: 0/1 (or bool) outcomes for policy A, one per episode,
            shape (n_a,). Need not equal n_b (independent, unpaired design).
        b_successes: 0/1 (or bool) outcomes for policy B, shape (n_b,).
        n_boot: number of bootstrap resamples.
        seed: RNG seed, for a fully deterministic result.

    Returns:
        BootstrapCompareResult with:
          - diff: p_hat_A - p_hat_B on the *observed* data (point estimate).
          - ci_lower/ci_upper: 95% percentile bootstrap CI on that
            difference (resample A and B independently with replacement,
            n_boot times, recompute the diff each time, take the 2.5th and
            97.5th percentiles).
          - p_b_not_worse: fraction of bootstrap resamples with
            diff <= 0, i.e. an estimate of P(B's true rate >= A's true
            rate) under the bootstrap distribution. This is a
            p-value-like exceedance statistic for the one-sided null
            "A is not better than B": small values are evidence A > B.
          - n_boot: as given.
    """
    a = np.asarray(a_successes, dtype=np.float64)
    b = np.asarray(b_successes, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        raise ValueError("both a_successes and b_successes must be non-empty")

    rng = np.random.default_rng(seed)
    n_a, n_b = a.size, b.size

    observed_diff = float(a.mean() - b.mean())

    # Vectorized bootstrap: draw n_boot x n_a indices for A and n_boot x n_b
    # for B in one shot, rather than looping n_boot times in Python.
    idx_a = rng.integers(0, n_a, size=(n_boot, n_a))
    idx_b = rng.integers(0, n_b, size=(n_boot, n_b))
    boot_diffs = a[idx_a].mean(axis=1) - b[idx_b].mean(axis=1)

    ci_lower = float(np.percentile(boot_diffs, 2.5))
    ci_upper = float(np.percentile(boot_diffs, 97.5))
    p_b_not_worse = float(np.mean(boot_diffs <= 0.0))

    return BootstrapCompareResult(
        diff=observed_diff,
        ci_lower=ci_lower,
        ci_upper=ci_upper,
        p_b_not_worse=p_b_not_worse,
        n_boot=n_boot,
    )


# ---------------------------------------------------------------------------
# 4. Two-proportion z-test
# ---------------------------------------------------------------------------


def _standard_normal_cdf(x: float) -> float:
    """Phi(x) via math.erf -- avoids a scipy dependency."""
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def two_proportion_z_test(
    successes_a: int, n_a: int, successes_b: int, n_b: int
) -> TwoProportionZTest:
    """Two-sided two-proportion z-test (pooled variance under H0: p_A = p_B).

    Args:
        successes_a, n_a: successes and trials for policy A.
        successes_b, n_b: successes and trials for policy B.

    Returns:
        TwoProportionZTest with p_a, p_b, the z statistic, and a two-sided
        p-value = 2 * (1 - Phi(|z|)).

    Formula:
        p_pool = (k_a + k_b) / (n_a + n_b)
        se = sqrt(p_pool (1 - p_pool) (1/n_a + 1/n_b))
        z = (p_a - p_b) / se
    """
    if n_a <= 0 or n_b <= 0:
        raise ValueError("n_a and n_b must be positive")
    p_a = successes_a / n_a
    p_b = successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)

    se = math.sqrt(p_pool * (1 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    if se == 0.0:
        # Both groups are all-success or all-failure with p_pool in {0,1}:
        # no variance under H0, so treat identical rates as z=0 and
        # differing rates as an infinitely significant (but finite-coded)
        # difference.
        z_stat = 0.0 if p_a == p_b else math.copysign(float("inf"), p_a - p_b)
    else:
        z_stat = (p_a - p_b) / se

    if math.isinf(z_stat):
        p_value = 0.0
    else:
        p_value = 2.0 * (1.0 - _standard_normal_cdf(abs(z_stat)))

    return TwoProportionZTest(p_a=p_a, p_b=p_b, z_stat=z_stat, p_value=p_value)


# ---------------------------------------------------------------------------
# 5. Sim-vs-real evaluation correlation (SIMPLER / AutoEval style)
# ---------------------------------------------------------------------------


def sim_real_correlation(sim_scores: Sequence[float], real_scores: Sequence[float]) -> SimRealCorrelation:
    """Sim-vs-real evaluation agreement: Pearson r + MMRV (mean maximum
    rank violation), as used to validate simulated evaluation suites
    (SIMPLER) and automated real-world evaluators (AutoEval) against
    ground-truth human/real evaluation.

    Args:
        sim_scores: per-policy scores (e.g. success rate) measured in
            simulation, shape (N,), one entry per policy, aligned by index
            with real_scores.
        real_scores: per-policy scores measured on the real robot / by a
            human evaluator, shape (N,), same order as sim_scores.

    Returns:
        SimRealCorrelation with:
          - pearson_r: linear correlation of the absolute score values.
            High r means sim scores track real scores linearly, but says
            nothing about whether the *ranking* used to pick a policy is
            preserved.
          - mmrv: mean maximum rank violation (0 = perfect ranking
            agreement, weighted by real-world margin; see formula below).
          - rank_preserved: True iff mmrv == 0, i.e. sim never disagrees
            with real about which of any two policies is better.
          - n_policies: N.

    MMRV formula (SIMPLER, generalized to N policies):
        For policies i, j with real scores S_r and sim scores S_s:
          RankViolation(i, j) = |S_r_i - S_r_j| * 1[sign(S_s_i - S_s_j) !=
                                                       sign(S_r_i - S_r_j)]
        MMRV = mean_i max_j RankViolation(i, j)

    It penalizes a rank flip in proportion to how large the real-world
    margin between the two policies is: flipping the order of two
    policies that are real-world near-ties costs little; flipping the
    order of a policy that is 40 points better in the real world costs a
    lot. This is exactly what you want out of a sim proxy that is used to
    *select* which policies to promote to real-robot evaluation.
    """
    s = np.asarray(sim_scores, dtype=np.float64)
    r = np.asarray(real_scores, dtype=np.float64)
    if s.shape != r.shape:
        raise ValueError("sim_scores and real_scores must have the same shape")
    n = s.size
    if n < 2:
        raise ValueError("need at least 2 policies to compute correlation/MMRV")

    # Pearson r (manual, no scipy).
    s_c = s - s.mean()
    r_c = r - r.mean()
    denom = math.sqrt(float(np.sum(s_c**2)) * float(np.sum(r_c**2)))
    pearson_r = float(np.sum(s_c * r_c) / denom) if denom > 0 else 0.0

    # MMRV: pairwise rank-violation matrix, then mean of per-row max.
    real_diff = r[:, None] - r[None, :]  # S_r_i - S_r_j
    sim_diff = s[:, None] - s[None, :]  # S_s_i - S_s_j
    disagrees = np.sign(sim_diff) != np.sign(real_diff)
    violation = np.abs(real_diff) * disagrees
    np.fill_diagonal(violation, 0.0)
    mmrv = float(violation.max(axis=1).mean())

    return SimRealCorrelation(
        pearson_r=pearson_r,
        mmrv=mmrv,
        rank_preserved=bool(mmrv == 0.0),
        n_policies=n,
    )


# ---------------------------------------------------------------------------
# 6. Sequential evaluation stopping rule
# ---------------------------------------------------------------------------


def sequential_stopping_rule(
    outcomes: Sequence[int],
    threshold: float,
    z: float = 1.96,
    min_trials: int = 5,
) -> SequentialResult:
    """Sequential stopping rule: after each new trial, recompute the
    running Wilson CI on the outcomes seen so far and stop as soon as that
    CI excludes `threshold` entirely (i.e. we can already say, at the
    chosen confidence level, whether the true success rate is above or
    below the threshold without needing the remaining trials).

    Args:
        outcomes: an ordered sequence of 0/1 trial outcomes -- the order
            matters, since this simulates "peeking" after each trial as it
            arrives (as in a real evaluation session).
        threshold: the success-rate value we are trying to clear (e.g. a
            deployment gate of 0.7, or the previous policy's rate).
        z: Wilson interval multiplier (1.96 for 95%).
        min_trials: do not evaluate the stopping condition before this
            many trials (a CI on 1-2 trials is not informative and stops
            trivially far too often).

    Returns:
        SequentialResult with stopped=True and decision "above"/"below" if
        the rule fired before exhausting `outcomes`; stopped=False and
        decision "undecided" (using all of `outcomes`) otherwise.

    This is legal "peeking": the stopping boundary (CI excludes threshold)
    is fixed in advance, unlike ad hoc early-stopping when a fixed-sample
    test happens to look significant, which inflates Type-I error. Formal
    sequential tests (e.g. TRI's STEP, a paired Wald-SPRT) give tighter
    guarantees at a fixed trial budget; this Wilson-CI rule is a simple,
    auditable approximation of the same idea.
    """
    n_total = len(outcomes)
    successes = 0
    for i, outcome in enumerate(outcomes, start=1):
        successes += int(bool(outcome))
        if i < min_trials:
            continue
        interval = wilson_interval(successes, i, z=z)
        if interval.lower > threshold:
            return SequentialResult(
                stopped=True,
                decision="above",
                n_used=i,
                p_hat=interval.p_hat,
                ci_lower=interval.lower,
                ci_upper=interval.upper,
            )
        if interval.upper < threshold:
            return SequentialResult(
                stopped=True,
                decision="below",
                n_used=i,
                p_hat=interval.p_hat,
                ci_lower=interval.lower,
                ci_upper=interval.upper,
            )

    # Ran out of outcomes without a decision.
    final = wilson_interval(successes, max(n_total, 1), z=z)
    return SequentialResult(
        stopped=False,
        decision="undecided",
        n_used=n_total,
        p_hat=final.p_hat,
        ci_lower=final.lower,
        ci_upper=final.upper,
    )


# ---------------------------------------------------------------------------
# 7. EvalHarness: stratified evaluation over conditions with a markdown report
# ---------------------------------------------------------------------------


class EvalHarness:
    """Runs a policy callable for n episodes per stratification condition,
    with seeded (reproducible) initial conditions, and aggregates
    per-condition success rates plus a pooled overall rate.

    Stratification matters because a single pooled success rate hides
    which conditions are actually failing: a policy at 80% overall could
    be 100% on an easy condition and 40% on a hard one, and only the
    per-condition breakdown tells you where to spend the next round of
    data collection or fine-tuning.
    """

    def __init__(
        self,
        conditions: Sequence[str],
        n_episodes_per_condition: int,
        seed: int = 0,
        z: float = 1.96,
    ) -> None:
        if n_episodes_per_condition <= 0:
            raise ValueError("n_episodes_per_condition must be positive")
        if len(conditions) == 0:
            raise ValueError("need at least one condition")
        self.conditions: List[str] = list(conditions)
        self.n_episodes_per_condition = n_episodes_per_condition
        self.seed = seed
        self.z = z
        self.results: Dict[str, ConditionResult] = {}

    def run(self, policy_fn: Callable[[np.random.Generator, str, int], bool]) -> Dict[str, ConditionResult]:
        """Run the harness.

        Args:
            policy_fn: callable(rng, condition, episode_index) -> bool
                (or 0/1), returning whether that episode succeeded. `rng`
                is a per-episode numpy Generator seeded deterministically
                from (self.seed, condition_index, episode_index), so the
                exact same initial-condition draws are used every time the
                harness is run with the same seed -- this is what
                "seeded, stratified" means here: every condition gets its
                own reproducible stream of episode seeds, independent of
                which conditions or how many episodes are used elsewhere.

        Returns:
            self.results: dict condition -> ConditionResult.
        """
        # Spawning from a single SeedSequence (rather than hashing the
        # condition name) keeps this deterministic across processes and
        # Python versions -- str hashing is randomized per-process unless
        # PYTHONHASHSEED is fixed, so it must never be used for seeding.
        root = np.random.SeedSequence(self.seed)
        condition_seeds = root.spawn(len(self.conditions))

        self.results = {}
        for condition, cond_seed in zip(self.conditions, condition_seeds):
            episode_seeds = cond_seed.spawn(self.n_episodes_per_condition)
            successes = 0
            for ep_idx, ep_seed in enumerate(episode_seeds):
                rng = np.random.default_rng(ep_seed)
                ok = policy_fn(rng, condition, ep_idx)
                successes += int(bool(ok))
            n = self.n_episodes_per_condition
            interval = wilson_interval(successes, n, z=self.z)
            self.results[condition] = ConditionResult(
                condition=condition,
                n=n,
                successes=successes,
                p_hat=interval.p_hat,
                ci_lower=interval.lower,
                ci_upper=interval.upper,
            )
        return self.results

    def report(self) -> str:
        """Render a markdown report of the (already-run) evaluation:
        a per-condition table plus a pooled overall row.

        Raises:
            RuntimeError if called before run().
        """
        if not self.results:
            raise RuntimeError("EvalHarness.report() called before run()")

        lines = [
            "| Condition | N | Successes | Success rate | Wilson 95% CI |",
            "|---|---|---|---|---|",
        ]
        total_n = 0
        total_s = 0
        for condition in self.conditions:
            res = self.results[condition]
            total_n += res.n
            total_s += res.successes
            lines.append(
                f"| {res.condition} | {res.n} | {res.successes} | "
                f"{res.p_hat:.1%} | [{res.ci_lower:.1%}, {res.ci_upper:.1%}] |"
            )

        pooled = wilson_interval(total_s, total_n, z=self.z)
        lines.append(
            f"| **overall** | {total_n} | {total_s} | {pooled.p_hat:.1%} | "
            f"[{pooled.lower:.1%}, {pooled.upper:.1%}] |"
        )
        header = f"# Evaluation report ({len(self.conditions)} conditions, seed={self.seed})\n"
        return header + "\n" + "\n".join(lines) + "\n"
