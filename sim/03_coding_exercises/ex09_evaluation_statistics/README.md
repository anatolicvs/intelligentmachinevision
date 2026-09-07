# ex09 -- Evaluation Statistics for Robot Policies

## Interview framing

**Time budget: 30-40 minutes.**

The interviewer says something like:

> "You just got 50 real-robot trials of a new pick-and-place policy: 40
> successes. The previous policy in production got 35/50. Is the new one
> actually better, or is that within noise? And more broadly -- how would
> you build the statistics layer of an evaluation harness that our
> research and robotics teams actually trust, across simulation and real
> hardware, across many task conditions, without burning weeks of robot
> time on every A/B?"

This exercise has more pieces (7 functions/classes) than a single
15-25-minute slot can comfortably cover in full. A realistic interview
loop:

- **~10-15 min:** implement `wilson_interval` and `required_trials` live.
  This is the load-bearing piece -- if a candidate reaches for the Wilson
  interval unprompted and can say why the naive Wald interval breaks at
  robot-eval trial counts (10-50), that alone is a strong signal.
- **~10 min:** implement `compare_policies_bootstrap` or
  `two_proportion_z_test` live (pick one; they're two ways to answer the
  same "is A really better than B" question).
- **~10-15 min:** talk through `sim_real_correlation`,
  `sequential_stopping_rule`, and `EvalHarness` at a whiteboard /
  pseudocode level. Treat the untouched TODOs as fair game for "walk me
  through how you'd implement this" even without typing all of it.

What a strong solution shows:

- Reaches for the **Wilson interval**, not Wald, without being prompted,
  and can explain why Wald breaks (can exceed `[0,1]`, collapses to
  zero-width at `p_hat` in `{0,1}`) at typical robot-eval trial counts.
- Knows that **a 10-point gap needs on the order of 100-200 trials per
  arm** to resolve at 95% confidence -- not 10, not 20.
- Distinguishes a simulation proxy being **useful** (it preserves which
  policy is better -- rank agreement / MMRV) from it being **accurate**
  in absolute terms (Pearson r on raw scores) -- and explains why the
  former matters more when sim is used to *select* which policies get
  real-robot time.
- Ties statistics to **systems design**: stratify by condition because a
  pooled rate hides where a policy fails; use a sequential rule to cut
  real-robot trials without inflating Type-I error; watch for confounds
  (operator, time-of-day, hardware drift, reset variance) in any A/B, sim
  or real.

## Problem statement

Implement, in `exercise.py`, numpy-only statistics for evaluating robot
policies:

1. `wilson_interval(successes, n, z)` -- Wilson score CI for a success rate.
2. `required_trials(p_hat, half_width, z)` -- trials needed for a target
   CI half-width.
3. `compare_policies_bootstrap(a_successes, b_successes, n_boot, seed)` --
   percentile-bootstrap CI + exceedance statistic on the difference
   between two policies.
4. `two_proportion_z_test(successes_a, n_a, successes_b, n_b)` -- pooled
   two-proportion z-test.
5. `sim_real_correlation(sim_scores, real_scores)` -- Pearson r + MMRV
   (mean maximum rank violation), SIMPLER/AutoEval style.
6. `sequential_stopping_rule(outcomes, threshold, z, min_trials)` -- stop
   as soon as the running Wilson CI excludes a threshold.
7. `EvalHarness` -- runs a policy callable for N episodes per
   stratification condition with seeded initial conditions, aggregates
   per-condition success + a pooled overall rate, and renders a markdown
   report.

Dependencies allowed: python stdlib, numpy, torch. No scipy, no mujoco.

## Background: teaching the concepts

### Success rate is a Bernoulli estimate with wide error bars

An episode outcome is `Bernoulli(p)`. With `k` successes in `n` trials,
`p_hat = k / n` is a point estimate -- but at the trial counts that are
actually affordable on real hardware (10-50 per policy per condition),
the *uncertainty* around `p_hat` is huge. Two policies at "75%" and "85%"
success on 20 trials each are very likely statistically indistinguishable.

### Wald vs. Wilson interval

The naive confidence interval is the **Wald interval**:

```
p_hat +- z * sqrt(p_hat (1 - p_hat) / n)
```

It's simple, but it's built on a normal approximation to the binomial
that is bad exactly where robot evaluation lives: small `n`, `p_hat` near
0 or 1. Concretely: 8/10 successes gives `0.8 +- 1.96*sqrt(0.16/10)` =
`0.8 +- 0.248` = **[0.55, 1.05]** -- an interval that exceeds 1. And
10/10 gives a **zero-width** interval at exactly 1.0, which is absurd
after only 10 trials.

The **Wilson score interval** fixes this by inverting the equation
`|p_hat - p| = z * sqrt(p(1-p)/n)` for `p` instead of using the normal
approximation centered at `p_hat` directly. Closed form, with
`z2 = z*z`, `denom = 1 + z2/n`:

```
center      = (p_hat + z2/(2n)) / denom
half_width  = z * sqrt(p_hat(1-p_hat)/n + z2/(4n^2)) / denom
lower, upper = center - half_width, center + half_width   (clipped to [0,1])
```

It stays inside `[0, 1]` and has non-zero width even at `k=0` or `k=n`
(the "rule of three": with 0 failures in `n` trials, the 95% upper bound
on the *failure* probability is roughly `3/n`). Known check value: 8/10
at 95% gives **[0.49, 0.94]**.

```
Wald   at 8/10:  [0.55, 1.05]   <-- exceeds 1, wrong
Wilson at 8/10:  [0.49, 0.94]   <-- correct, stays in [0,1]
```

### How many trials do you need?

Wilson half-width shrinks monotonically as `n` grows (for fixed `p_hat`,
`z`). At `p_hat = 0.8`, 95% CI, the half-width goes roughly:

```
n:          10     30     50     100    200
half-width: 0.23   0.14   0.11   0.08   0.055
```

`required_trials(p_hat, half_width, z)` inverts this relationship: given
a target half-width, find the smallest `n`. It's a monotone predicate, so
exponential-search-then-binary-search is the clean way to implement it
without deriving (or misremembering) a closed-form inverse.

### Comparing two policies: bootstrap and z-test

Two independent ways to ask "is A better than B?":

- **Percentile bootstrap**: resample each policy's per-episode outcomes
  with replacement many times, recompute `mean(A) - mean(B)` each time,
  and read off a CI and an exceedance fraction (`P(diff <= 0)`) directly
  from the empirical distribution. No normal-approximation assumption;
  works with any per-episode statistic, not just binary success.
- **Two-proportion z-test**: pool the two success counts under the null
  `p_A = p_B` to get a standard error, then a z-statistic and a two-sided
  p-value. Faster to compute, standard textbook tool, but it is a
  binomial-specific parametric test.

Both should broadly agree on a large, obvious gap (e.g. 90% vs. 50% at
n=50 each) and both should mostly *not* claim significance on a null
difference (two draws from the same true rate).

### Sim-vs-real evaluation correlation (SIMPLER / AutoEval)

Simulated evaluation is only useful as a *proxy* if it agrees with real
evaluation about **which policy is better** -- not just that the raw
numbers are linearly related.

- **Pearson r** measures linear agreement of the absolute scores.
- **MMRV (mean maximum rank violation)**, from the SIMPLER line of work,
  measures ranking agreement, weighted by how large the real-world
  margin is. For policies `i, j` with real scores `S_r` and sim scores
  `S_s`:

  ```
  RankViolation(i, j) = |S_r_i - S_r_j| * 1[ sign(S_s_i - S_s_j) != sign(S_r_i - S_r_j) ]
  MMRV = mean_i  max_j  RankViolation(i, j)
  ```

  `MMRV = 0` means sim never disagrees with real about which of any two
  policies is better. A flip between two policies that are real-world
  near-ties costs almost nothing (small `|S_r_i - S_r_j|`); a flip
  between a policy that's 40 points better and one that's much worse
  costs a lot. That's exactly the failure mode you care about when sim
  is used to *decide which policies earn real-robot time* -- a sim suite
  can have decent Pearson r while still getting the top-2 policies
  backwards, and MMRV is what would catch that.

### Sequential stopping

Running a fixed sample size and then peeking at whether the result "looks
significant" and stopping early is p-hacking (it inflates Type-I error).
A **sequential rule** with a stopping boundary fixed in advance is legal
peeking: after every trial, check whether the running Wilson CI already
excludes the threshold you care about, and stop as soon as it does. This
is a simplified version of what TRI's STEP (arXiv 2503.10966) and the
Wald-SPRT family formalize with tighter guarantees; the Wilson-CI version
here is a simple, auditable approximation of the same idea, and it is
enough to demonstrate the concept: it saves real-robot trials on clearly
good or clearly bad policies while still running the full budget on
close calls.

### Stratified evaluation

A single pooled success rate hides *where* a policy is failing. A policy
at 80% overall could be 100% on an easy pick and 40% on a cluttered
scene with a novel object -- and only a per-condition breakdown tells you
where to spend the next round of data collection, DAgger correction, or
fine-tuning. `EvalHarness` runs each condition with its own deterministic
seed stream (via `np.random.SeedSequence(...).spawn(...)`, never
`hash(condition_string)`, which is process-randomized) so results are
reproducible, and reports both the per-condition and pooled rates.

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex09_evaluation_statistics
python test_exercise.py            # tests the reference solution.py
SIM_IMPL=exercise python test_exercise.py   # tests YOUR exercise.py attempt
```

Also runnable under pytest: `pytest test_exercise.py`.

## Hints

<details>
<summary>Hint 1 -- where to start</summary>

Start with `wilson_interval`. Everything else in this file (`required_trials`,
`sequential_stopping_rule`, `EvalHarness.run`) calls it, so getting it
right first makes the rest straightforward. Remember: it is *not* the
Wald interval `p_hat +- z*sqrt(p_hat(1-p_hat)/n)` -- that one exceeds
`[0, 1]` and collapses to zero width at `p_hat` in `{0, 1}`.

</details>

<details>
<summary>Hint 2 -- the shapes of the harder pieces</summary>

- `required_trials`: the Wilson half-width is monotonically decreasing in
  `n`. Exponential-search for an upper bound (try `n = 2, 4, 8, ...`),
  then binary-search between the last two tries for the exact smallest
  `n`. No need to derive a closed-form inverse.
- `compare_policies_bootstrap`: fully vectorizable. Draw an
  `(n_boot, n_a)` array of random indices into `a_successes` and an
  `(n_boot, n_b)` array into `b_successes` in two `rng.integers(...)`
  calls, index, average along `axis=1`, subtract -- no Python loop over
  `n_boot`.
- `sim_real_correlation`: build the `N x N` pairwise violation matrix with
  broadcasting (`real_scores[:, None] - real_scores[None, :]` and the sim
  equivalent), zero the diagonal, then `MMRV = mean(max(violation, axis=1))`.
- `EvalHarness.run`: seed with `np.random.SeedSequence(self.seed).spawn(...)`
  per condition, then `.spawn(...)` again per episode -- never
  `hash(condition_name)`, which is not reproducible across processes.

</details>

<details>
<summary>Hint 3 -- near-complete formulas</summary>

Wilson interval, `z2 = z*z`, `denom = 1 + z2/n`:
`center = (p_hat + z2/(2n)) / denom`;
`half_width = z*sqrt(p_hat(1-p_hat)/n + z2/(4n^2)) / denom`.

Two-proportion z-test: `p_pool = (k_a+k_b)/(n_a+n_b)`;
`se = sqrt(p_pool*(1-p_pool)*(1/n_a + 1/n_b))`; `z = (p_a-p_b)/se`;
two-sided p-value `= 2*(1 - Phi(|z|))` via `math.erf`.

MMRV: `RankViolation(i,j) = |S_r_i - S_r_j| * 1[sign(S_s_i-S_s_j) != sign(S_r_i-S_r_j)]`,
`MMRV = mean_i max_j RankViolation(i,j)`.

Sequential rule: after each trial `i >= min_trials`, compute
`wilson_interval(successes, i, z)`; stop with `"above"` if
`interval.lower > threshold`, `"below"` if `interval.upper < threshold`.

</details>

## Model solution walkthrough

See `solution.py` for the fully worked, typed, commented reference.
Highlights and common mistakes:

- **Wilson interval**: the most common mistake is silently falling back
  to the Wald formula, or forgetting to clip to `[0, 1]` (the closed form
  can nominally spill a hair outside due to floating point at the
  boundaries).
- **`required_trials`**: treats "successes" as the *continuous* quantity
  `p_hat * n` rather than an integer count, which is the standard
  approach for sample-size *planning* before any data exists, and keeps
  the answer numerically consistent with the CI formula that will
  actually be used to report results later. A common mistake is deriving
  the classical Wald sample-size formula `n ~= z^2 p(1-p) / hw^2` and
  presenting it as exact -- it's a fine *approximation*, but say so.
- **`compare_policies_bootstrap`**: the most common bug is reseeding the
  RNG inside the resampling loop (breaks reproducibility and correlates
  draws) or accidentally sharing one index array between A and B (they
  must be resampled independently, and can have different lengths).
- **`two_proportion_z_test`**: must guard `se == 0` (both groups identical
  and at 0% or 100%) to avoid a division by zero.
- **`sim_real_correlation`**: a common mistake is computing MMRV without
  weighting by the real-world margin (i.e. just counting disagreements),
  which loses exactly the property that makes MMRV useful -- that a flip
  between near-tied policies should barely count.
- **`sequential_stopping_rule`**: must not evaluate the stopping condition
  before `min_trials` (a CI on 1-2 trials is trivially wide and stops
  for the wrong reasons if the check ran that early... actually the
  opposite failure is more common: checking too early causes *spurious*
  early stops before the CI is trustworthy).
- **`EvalHarness`**: seeding with `hash(condition_name)` is a classic bug
  -- Python's string hashing is randomized per process by default
  (`PYTHONHASHSEED`), so results would not reproduce across runs or
  machines. Use `np.random.SeedSequence(seed).spawn(...)` keyed by
  *position*, not by hashing a string.

## Interview follow-up questions

**Q1: How many trials does it take to distinguish 80% from 90% success?**

Using the two-proportion sample-size formula at `alpha=0.05` two-sided,
power 0.8: roughly **~199 trials per arm** (~400 total). For comparison,
60% vs. 80% needs only ~81/arm and 60% vs. 90% only ~31/arm -- the
required trial count blows up as the two rates get closer together and
as the shared rate approaches 50% (maximum variance). This is why "we ran
20 trials and the new policy looked 10 points better" is not evidence of
anything for a small gap near the middle of the range, even though the
same 20 trials would be plenty to catch a 30-point gap.

**Q2: Why per-condition stratification instead of one pooled number?**

A pooled success rate is a weighted average over whatever mix of
conditions happened to be run, and it hides *where* the policy fails. Two
policies with the same 80% overall rate can have completely different
failure profiles -- one fails on lighting changes, the other on novel
objects -- and only the per-condition breakdown tells you which one is
closer to safe for a specific deployment scene, and which failure mode to
prioritize fixing (more data collection on that condition, a targeted
DAgger correction round, or a scene-specific augmentation in the sim
pipeline). Stratification also protects you from silently shifting the
condition mix between two evaluation runs and mistaking that shift for a
policy improvement.

**Q3: Why does sim eval correlation matter more than absolute sim
success?**

Because in production, sim evaluation is used to *decide which policies
get real-robot time* -- it's a cheap pre-filter on top of an expensive,
slow real-world evaluation loop. If sim success rates are systematically
offset from real (e.g. always 15 points higher because contacts are
easier in simulation), that's fine and correctable as long as the
*ranking* of policies is preserved -- you still promote the right
policies to real-robot testing, you just recalibrate the absolute number.
If the ranking flips (a policy that's actually worse on the real robot
looks better in sim), the pre-filter is actively harmful: you spend real
robot time on the wrong policies and starve the ones that would have
actually shipped. That's exactly what MMRV, not Pearson r alone, is
built to catch.

**Q4: A/B protocol pitfalls -- operator effects, time-of-day, resets?**

- **Operator effects**: a human resetting the scene or judging success
  can unconsciously reset "harder" for the policy they expect to win, or
  judge success more leniently for a favored policy. Fix: blind A/B
  (opaque policy IDs, randomized order within a session), and an
  automated or double-checked success criterion rather than a single
  operator's judgment call.
- **Time-of-day / drift**: lighting changes with time of day, and
  hardware (grippers, cameras, force-torque sensors) drifts over a
  session (gripper wear, camera exposure auto-adjustment, thermal drift
  in force sensors). Running policy A entirely in the morning and policy
  B entirely in the afternoon confounds the comparison with the
  time-of-day effect. Fix: interleave trials of A and B within the same
  session, ideally on the same initial conditions (a **paired** design),
  so both policies see the same drift.
- **Reset variance**: manual scene resets are never bit-identical; small
  object-pose differences between "identical" trials add noise that a
  small trial count can't average out, and can systematically favor
  whichever policy happens to be run when resets are more careful (e.g.
  earlier in a long session before the operator gets tired). Fix: an
  explicit initial-condition protocol (photo overlay templates, or a
  scripted/robotic reset), and log the IC id with every trial so it can
  be paired or audited later.
- **General principle**: pair whenever possible (same IC, both policies,
  same session) -- it removes the between-condition variance component
  entirely and turns the comparison into a much more sensitive paired
  test (McNemar-style on discordant pairs, or a paired sequential test),
  at the same trial budget.

## What a strong senior candidate says

- "I wouldn't just report a success percentage in a design doc or a
  Slack update -- I'd report the Wilson interval, because a single number
  without an interval invites someone to make a promotion decision off of
  noise. If the gap between two policies is small relative to the
  interval, I'd say so explicitly rather than let a point estimate imply
  false confidence."
- "The evaluation statistics layer isn't just for the final gate -- it's
  what tells me where to invest data collection effort upstream. If
  `EvalHarness` shows a policy failing specifically on the
  'novel_object' condition, that's a direct signal to collect more
  demonstrations (or synthetic data) for that condition, not a generic
  'collect more data' instruction. That's the systems-level loop: eval
  results feed back into what gets collected and generated, not just
  into a pass/fail gate."
- "I'd push hard for a sim evaluation suite that's validated against real
  with MMRV and Pearson r before anyone trusts it as a pre-filter, and
  I'd re-validate it periodically -- a sim suite that was well-correlated
  against last quarter's policies can silently decorrelate as the policy
  family shifts (e.g. moving from single-task BC to a VLA with much
  richer visual generalization that sim's rendering doesn't capture)."
- "For deployment gating I'd use a sequential rule, not a fixed batch of
  50 trials evaluated once -- it lets us stop early and free up robot
  time on the policies that are obviously good or obviously bad, and
  spend the saved trials on the close calls, which is exactly where more
  data actually changes the decision."
- "Any A/B I run gets a written protocol before the first trial: paired
  initial conditions, randomized/blind order, and a fixed stopping rule
  -- decided in advance, not improvised once the numbers start looking
  good, because that's how you avoid fooling yourself and the team you're
  reporting to."

## Course files this mirrors

- `hw3_imitation_learning/hw3/eval_utils.py`, `hw3_imitation_learning/scripts/eval.py`,
  `hw3_imitation_learning/scripts/dagger_eval.py`, and
  `hw3_imitation_learning/student_eval/run_eval.py` -- the course's own
  policy-evaluation loops that this exercise generalizes into a
  statistics layer sitting on top of raw success/failure counts.
- `hw2_robot_control_mdps/scripts/evaluate_trajectory.py`,
  `hw2_robot_control_mdps/scripts/evaluate_rand_targets.py` -- earlier,
  simpler evaluation scripts in the same course, over randomized target
  conditions (the conceptual ancestor of `EvalHarness`'s stratified
  conditions).
- `sim/research_notes/07_evaluation_deployment_mlops.md` -- the research
  note this exercise's formulas, numbers, and citations (Wilson interval,
  sample-size table, MMRV, STEP/sequential testing, AutoEval Pearson
  0.942 / MMRV 0.015) are drawn from.
