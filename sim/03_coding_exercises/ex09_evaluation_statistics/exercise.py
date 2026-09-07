"""
ex09_evaluation_statistics -- candidate-facing exercise.

=====================================================================
INTERVIEW FRAMING
=====================================================================
What the interviewer says (verbatim-ish):

    "You just got 50 real-robot trials of a new pick-and-place policy:
    40 successes. The previous policy in production got 35/50. Is the
    new one actually better, or is that within noise? And more broadly --
    how would you build the statistics layer of an evaluation harness
    that our research and robotics teams actually trust, across
    simulation and real hardware, across many task conditions, without
    burning weeks of robot time on every A/B?"

Time budget: 30-40 minutes total. This file has more pieces than a
single interview slot usually needs -- a realistic loop is: implement
`wilson_interval` and `required_trials` live (10-15 min), implement
`compare_policies_bootstrap` or `two_proportion_z_test` live (10 min),
then talk through `sim_real_correlation`, `sequential_stopping_rule` and
`EvalHarness` at a whiteboard / pseudocode level rather than typing all of
it (10-15 min). Treat the untouched TODOs as fair game for "walk me
through how you'd implement this" even if you don't finish typing them.

What a strong solution shows:
  - Reaches for the Wilson interval (not Wald) without being prompted,
    and can explain *why* Wald breaks (exceeds [0,1], zero-width at
    p=0/1) at the trial counts (10-50) that are normal for robot eval.
  - Knows that "80% vs 90%" or "a 10-point gap" needs on the order of
    100-200 trials per arm to resolve at 95% confidence -- not 10, not 20.
  - Distinguishes a *simulation proxy* being useful (it preserves which
    policy is better -- MMRV / rank agreement) from it being *accurate*
    in absolute terms (Pearson r on raw scores) -- and says why the
    former matters more when sim is used to pick which policies get
    real-robot time.
  - Ties statistics to systems design: stratify by condition because a
    pooled rate hides where a policy is failing; use a sequential rule to
    cut real-robot trials without inflating Type-I error; watch for
    confounds (operator, time-of-day, hardware drift, reset variance) in
    any A/B, sim or real.

=====================================================================
PROBLEM STATEMENT
=====================================================================
Implement the statistics functions and the small evaluation harness below.
Every TODO has the exact signature and return contract used by
solution.py and exercised by test_exercise.py -- match them.

Dependencies allowed: python stdlib, numpy, torch. No scipy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Data containers (given -- not TODOs, just the shared vocabulary)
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

    Hint 1: p_hat = successes / n. The interval is NOT p_hat +- z *
    sqrt(p_hat(1-p_hat)/n) (that's the Wald interval -- it breaks at small
    n or p near 0/1; try it on 10/10 and see it collapse to zero width).

    Hint 2: the Wilson interval instead inverts the equation
    |p_hat - p| = z * sqrt(p(1-p)/n) for p, i.e. it finds the p values
    whose Wald z-score against p_hat equals z. That inversion has a closed
    form -- look up "Wilson score interval closed form" if you don't
    remember it live; reciting it from memory is not the point, knowing
    when to reach for it is.

    Hint 3: closed form -- with z2 = z*z, denom = 1 + z2/n:
        center = (p_hat + z2/(2n)) / denom
        half_width = z * sqrt(p_hat(1-p_hat)/n + z2/(4n^2)) / denom
        lower, upper = center -+ half_width, then clip to [0, 1].
    """
    raise NotImplementedError("TODO")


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
        The smallest integer n >= 1 whose Wilson half-width (computed with
        the *continuous* quantity p_hat, not a rounded integer success
        count) is <= half_width.

    Hint 1: the Wilson half-width shrinks monotonically as n grows (more
    data -> tighter interval), for fixed p_hat and z. That monotonicity is
    exactly what makes "search for the smallest n" well-posed.

    Hint 2: you don't need a closed-form inverse. Since half-width(n) is
    monotone, you can just try n = 1, 2, 4, 8, ... until it's small
    enough (exponential search for an upper bound), then binary-search
    the interval between the last two tries for the exact smallest n.

    Hint 3: reuse the same half-width formula you wrote for
    wilson_interval, but treat "successes" as the continuous value
    p_hat * n rather than an integer -- this is standard for sample-size
    *planning* (before any data exists) and keeps the answer consistent
    with the CI formula actually used to report results later. If you'd
    rather derive the classical closed form n ~= z^2 p(1-p) / half_width^2
    (Wald sample-size formula) that's an acceptable approximation too --
    say out loud that it's an approximation of the Wilson-consistent
    answer.
    """
    raise NotImplementedError("TODO")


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
            rate) under the bootstrap distribution. Small values are
            evidence A > B.
          - n_boot: as given.

    Hint 1: this is a *percentile bootstrap*: for each of n_boot rounds,
    resample n_a outcomes from a_successes with replacement, resample n_b
    outcomes from b_successes with replacement (independently), compute
    mean(A_resample) - mean(B_resample), and collect that scalar. After
    n_boot rounds you have an empirical distribution of the difference.

    Hint 2: seed a single np.random.default_rng(seed) and use it for every
    draw so the whole result is reproducible. Do not reseed inside the
    loop.

    Hint 3: this is fully vectorizable -- draw an (n_boot, n_a) array of
    random indices into a_successes (np.random.Generator.integers) and an
    (n_boot, n_b) array of indices into b_successes in two calls, index and
    average along axis=1, subtract. No Python-level loop over n_boot is
    needed and it matters at n_boot=10000+.
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# 4. Two-proportion z-test
# ---------------------------------------------------------------------------


def _standard_normal_cdf(x: float) -> float:
    """Phi(x) via math.erf -- avoids a scipy dependency. Given, not a TODO."""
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

    Hint 1: pool the two proportions to estimate the standard error under
    the shared null p_A = p_B: p_pool = (k_a + k_b) / (n_a + n_b).

    Hint 2: se = sqrt(p_pool * (1 - p_pool) * (1/n_a + 1/n_b));
    z = (p_a - p_b) / se.

    Hint 3: use the given `_standard_normal_cdf` helper (math.erf-based,
    no scipy) to turn |z| into a two-sided p-value: 2*(1 - Phi(|z|)).
    Guard the degenerate case se == 0 (both groups identical and at 0% or
    100%) so you don't divide by zero.
    """
    raise NotImplementedError("TODO")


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
          - mmrv: mean maximum rank violation (0 = perfect ranking
            agreement, weighted by real-world margin).
          - rank_preserved: True iff mmrv == 0.
          - n_policies: N.

    Hint 1: Pearson r is cov(sim, real) / (std(sim) * std(real)) -- center
    both arrays, take the dot product of the centered arrays, divide by
    the product of their norms. Guard the zero-variance case.

    Hint 2: MMRV compares every pair of policies (i, j). For each pair,
    compute whether sim and real *disagree* about which one is better
    (sign(sim_i - sim_j) != sign(real_i - real_j)), and if so, the
    violation is weighted by how large the real-world gap |real_i -
    real_j| is (a flip between real-world near-ties barely matters; a
    flip between a big real-world gap matters a lot).

    Hint 3: build this as an N x N pairwise matrix (broadcasting
    real_scores against itself, and sim_scores against itself, gives you
    real_diff[i,j] and sim_diff[i,j] in two lines), zero the diagonal,
    then MMRV = mean over i of (max over j of the violation matrix's row
    i). rank_preserved is just (mmrv == 0.0).
    """
    raise NotImplementedError("TODO")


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
    CI excludes `threshold` entirely.

    Args:
        outcomes: an ordered sequence of 0/1 trial outcomes -- order
            matters, this simulates trials arriving one at a time.
        threshold: the success-rate value we are trying to clear (e.g. a
            deployment gate of 0.7, or the previous policy's rate).
        z: Wilson interval multiplier (1.96 for 95%).
        min_trials: do not evaluate the stopping condition before this
            many trials have been observed.

    Returns:
        SequentialResult with stopped=True and decision "above"/"below" if
        the rule fired before exhausting `outcomes`; stopped=False and
        decision "undecided" (using all of `outcomes`) otherwise.

    Hint 1: walk through `outcomes` one at a time, maintaining a running
    successes count and trial index i. Once i >= min_trials, call your own
    wilson_interval(successes, i, z) after every trial.

    Hint 2: "the CI excludes threshold" means either interval.lower >
    threshold (clearly above the bar -> stop, decision "above") or
    interval.upper < threshold (clearly below the bar -> stop, decision
    "below"). Otherwise keep going.

    Hint 3: if you reach the end of `outcomes` without either condition
    firing, return stopped=False, decision="undecided", n_used=len(outcomes),
    with p_hat/ci_lower/ci_upper computed on the full outcome list (guard
    the empty-list edge case).
    """
    raise NotImplementedError("TODO")


# ---------------------------------------------------------------------------
# 7. EvalHarness: stratified evaluation over conditions with a markdown report
# ---------------------------------------------------------------------------


class EvalHarness:
    """Runs a policy callable for n episodes per stratification condition,
    with seeded (reproducible) initial conditions, and aggregates
    per-condition success rates plus a pooled overall rate.

    Stratification matters because a single pooled success rate hides
    which conditions are actually failing.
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
                must be a per-episode numpy Generator seeded
                deterministically from (self.seed, condition, episode
                index), so re-running the harness with the same seed
                reproduces the exact same initial conditions.

        Returns:
            self.results: dict condition -> ConditionResult.

        Hint 1: do NOT seed with hash(condition_string) -- Python's string
        hashing is randomized per-process by default (PYTHONHASHSEED), so
        that would not be reproducible across runs/machines. Instead use
        np.random.SeedSequence(self.seed).spawn(len(self.conditions)) to
        get one independent, deterministic child seed per condition
        (based on its *position*, not its name), then .spawn(n_episodes)
        on each of those for one deterministic child seed per episode.

        Hint 2: for each condition, loop episodes 0..n-1, build
        rng = np.random.default_rng(episode_seed), call
        policy_fn(rng, condition, episode_index), accumulate successes.

        Hint 3: after counting successes for a condition, call your own
        wilson_interval(successes, n, z=self.z) to fill in p_hat/ci_lower/
        ci_upper on the ConditionResult, and store it in self.results
        keyed by condition name.
        """
        raise NotImplementedError("TODO")

    def report(self) -> str:
        """Render a markdown report of the (already-run) evaluation: a
        per-condition table plus a pooled overall row.

        Raises:
            RuntimeError if called before run().

        Hint 1: raise RuntimeError if self.results is empty.

        Hint 2: build a markdown table with columns Condition | N |
        Successes | Success rate | Wilson 95% CI, one row per condition in
        self.conditions order (not dict iteration order, which is
        insertion order here anyway but be explicit).

        Hint 3: add a final "overall" row using *pooled* counts (sum of
        successes, sum of n across conditions) fed through your own
        wilson_interval -- this is not the same as averaging the
        per-condition rates when conditions have equal n, but it is the
        statistically correct way to pool Bernoulli counts, and it's what
        you want when conditions have different n.
        """
        raise NotImplementedError("TODO")
