# Exercise 6: The DAgger Loop

**Time budget: 15-25 minutes.**

## Interview framing

> "Here's a tiny 2-D navigation environment: an agent has to get from near `(0, 0)`
> to near `(1, 1)` around a circular obstacle. I've given you the environment, an
> oracle expert that can label any state, a policy class, and a working
> behaviour-cloning trainer. If you train the policy by plain BC on demonstrations
> from the *training* obstacle distribution and then evaluate it on an
> *adversarial* obstacle distribution (shifted much further off to one side --
> think of it as an out-of-distribution test set), it does clearly worse than
> in-distribution. That's covariate shift.
>
> Your job: implement `dagger(...)`, the loop that fixes this by rolling the
> policy out in the deployment distribution, relabelling every state it visits
> with the expert's action, aggregating that into the training set, and
> retraining. Then implement a metric for covariate shift itself, a beta schedule
> for the expert/policy rollout mixture, and a human-gated variant (HG-DAgger)
> that only queries/relabels when the policy disagrees with the expert by more
> than a threshold -- the practical version you'd actually run when the 'expert'
> is a person at a keyboard, not a Python function."

**What a strong solution shows:** the candidate understands DAgger's dataset is
built from *states the policy visits*, not states the expert would visit; that
every visited state gets relabelled with the *expert's* action regardless of which
action was actually executed to get there; that retraining must warm-start on the
*full aggregated* dataset (not just the newest batch, or you forget the original
demonstrations); and that HG-DAgger's asymmetry -- only logging disagreement, never
agreement -- is what makes it practical when the "expert" is an actual human who
can't label a million states.

## Problem statement

A point agent starts near `(0, 0)` and must reach a goal near `(1, 1)`. A circular
obstacle of radius `0.15` sits somewhere between them; the agent collides if its
distance to the obstacle center drops below that radius, and succeeds if it gets
within `0.10` of the goal. State = `[agent_x, agent_y, obstacle_x, obstacle_y]`
(shape `(4,)`); action = a 2-D per-axis displacement clipped to `[-0.08, 0.08]`.

Two obstacle distributions:

- `mode="train"`: obstacle centered at `(0.5, 0.35)` (off the diagonal, so there is
  one unambiguous side to go around), Gaussian noise `std=0.03`.
- `mode="adversarial"`: obstacle centered on the `(0,0)-(1,1)` diagonal at
  `(0.5, 0.5)`, then shifted `+-0.28` along `x` (`20%` stay centered, `40%` shift
  `+0.28`, `40%` shift `-0.28`), noise `std=0.03`. This mirrors hw3's
  `obstacle_mode="adversarial"` train/eval obstacle-position split.

A behaviour-cloned policy trained only on `train` has never seen the obstacle this
far off to one side, so once its own small errors carry it slightly off the
training manifold, it has no idea what a good correction looks like -- errors
compound and it fails more often on `adversarial` than on `train`.

## Background: why BC fails under distribution shift, and how DAgger fixes it

**Behaviour cloning** treats imitation as supervised learning: collect
`(state, expert_action)` pairs from expert rollouts, fit `pi_theta` to minimize
`E_{s ~ d_expert}[ (pi_theta(s) - pi_expert(s))^2 ]`. The loss is an expectation
over the *expert's* state distribution `d_expert`. But at test time the agent is
driven by `pi_theta`, which visits its *own* distribution `d_{pi_theta}` -- and
`d_{pi_theta} != d_expert` the moment `pi_theta` makes even a small mistake, because
the next state depends on the action just taken. Standard supervised-learning
generalization bounds do not apply off-distribution.

```
BC training:                         BC deployment:
  expert rolls out  -->  d_expert       policy rolls out --> d_pi
  policy fit HERE                       but evaluated HERE
  (never visits its own mistakes)       (drifts wherever its own errors take it)
```

Ross, Gordon & Bagnell (2011) show this compounds **quadratically** in the horizon
`T`: if the per-step BC error is `eps`, the expected number of "mistakes" over an
episode can grow as `O(eps * T^2)`, versus `O(eps * T)` for an algorithm that trains
on its own state distribution. Intuitively: a wrong action puts you in a state the
expert never demonstrated recovering from, so the *next* action is even worse, and
so on.

**DAgger (Dataset Aggregation)** breaks the causal loop between "what data trains
the policy" and "what distribution the policy visits" by making the two the same
thing, iteratively:

```
D <- D0                                  (initial demonstrations)
pi_1 <- BC(D)
for i = 1 .. N:
    pi_hat_i <- beta_i * pi_expert + (1 - beta_i) * pi_i     (mixture rollout policy)
    roll out pi_hat_i in the environment, collecting visited states s_1..s_T
    query the EXPERT for the correct action at every visited state: a_t = pi_expert(s_t)
    D <- D UNION {(s_t, a_t)}_{t=1..T}
    pi_{i+1} <- BC(D)                     (retrain on the FULL aggregated set)
return best pi_i on validation
```

The key move: **the label always comes from the expert, but the states come from
(a mixture of) the policy being trained.** Over iterations, `beta_i -> 0`, so by the
final iterations the rollout distribution *is* `d_{pi}` -- exactly the distribution
the policy will face at deployment -- and the dataset now has expert answers for
states in that distribution. This is a no-regret **online learning** reduction: DAgger
casts imitation learning as running a no-regret algorithm (e.g. Follow-The-Leader:
retrain on all data so far) against a sequence of loss functions `l_i(pi) =
E_{s ~ d_{pi_i}}[loss(pi, pi_expert, s)]`, one per iteration. No-regret guarantees
average future performance approaches the best fixed policy in hindsight, which
Ross et al. show translates into an expected `O(eps * T)` total mistake bound --
linear, not quadratic, in the horizon.

**Covariate shift**, concretely, is the mismatch between the distribution a model
was trained on and the distribution it is evaluated on. Here we measure it with a
simple, standard proxy: the **mean nearest-neighbour distance** from a set of
"query" states (states the policy actually visits) to their closest neighbour in
the training set. Large mean NN distance -> the policy is operating far from
anything it was trained on -> expect degraded performance there. Before DAgger, a
BC policy's adversarial rollout states sit far from its (train-only) dataset; after
a few DAgger iterations that have added adversarial-distribution states with
expert labels, the same rollout states are much closer to (now literally *in*) the
training set -- the metric should drop.

**HG-DAgger (Human-Gated DAgger, Kelly et al. 2019)** is the version you actually
run when the "expert" is a person, not a Python function that can label a million
states for free. Two changes from vanilla DAgger:

1. The **policy drives every step** (no `beta`-mixture execution) -- a human
   supervisor can't act as a random coin-flip co-pilot.
2. A state/action pair is logged **only when the human intervenes** -- i.e. only
   when the policy's action deviates from what the human (here: the oracle,
   standing in for a person) judges acceptable. Steps where the policy is already
   doing fine generate no additional label -- the human doesn't drive the whole
   episode, just the recovery.

This trades data efficiency (far fewer new labels per iteration -- HG-DAgger only
grows the dataset by *interventions*, not by every visited state) for a much lower
labeling burden, at the cost of a biased data distribution (biased toward
"recovery from wherever the human happened to notice a problem" rather than a
faithful sample of the deployment distribution).

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex06_dagger_loop
python test_exercise.py              # tests solution.py (should all pass, ~20-25s)
SIM_IMPL=exercise python test_exercise.py   # tests your attempt in exercise.py
```

Also runnable under `pytest test_exercise.py`.

## Hints

<details>
<summary>Hint 1</summary>

Start with `covariate_shift` and `linear_beta_schedule` -- they're small, pure
functions with no environment interaction. For `covariate_shift`, you need, for
every row of `query_states`, the distance to its single *nearest* row in
`reference_states` (not the average distance to all reference rows), then the mean
of those nearest-neighbour distances. Broadcasting
`query[:, None, :] - reference[None, :, :]` gives every pairwise difference in one
`(N, M, D)` array without a Python loop.

</details>

<details>
<summary>Hint 2</summary>

For `dagger`, at every environment step you need to compute **two** actions from
the current state: the expert's action (always used as the training label) and the
current policy's action (a candidate for what actually gets *executed*). Which
action is executed is a coin flip with probability `beta_schedule[it]` in favor of
the expert. Which action is stored as the label is *always* the expert's -- that
distinction is the entire exercise.

</details>

<details>
<summary>Hint 3</summary>

Aggregate onto the **full running dataset** every iteration (concatenate new
states/actions onto everything collected so far, including the original BC data)
before retraining, and pass the *existing* `policy` object into `train_bc(...,
policy=policy, ...)` so training warm-starts rather than reinitializing from
scratch each iteration -- retraining from scratch every DAgger iteration is one of
the most common bugs (it throws away everything the policy already knows and can
make later iterations *worse*, not better). For `hg_dagger`, reuse the same loop
structure but replace the beta coin-flip with a deviation-threshold check, and only
append to the dataset (and only count as an "intervention") on steps where the
threshold is exceeded -- skip the retrain entirely for an iteration with zero
interventions rather than concatenating an empty array.

</details>

## Model solution walkthrough

`solution.py` provides, as working scaffolding: `ObstacleNavEnv` (the environment),
`expert_action` (an analytic potential-field-style oracle that blends "go straight
at the goal" with "steer tangent to the obstacle," weighted by how deep the agent
is inside an avoidance margin -- consistent left/right side is chosen once per
episode from the obstacle's position relative to the start-goal line, not
recomputed every step, so the expert doesn't flip-flop as the agent moves),
`BCPolicy` (a small tanh-MLP), `train_bc` (full-batch MSE regression, optionally
warm-started), and rollout/evaluation helpers.

The exercise implements:

- **`covariate_shift`**: pairwise distances via broadcasting, `min` over the
  reference axis, `mean` over the query axis. Guards the degenerate empty-array
  case.
- **`linear_beta_schedule`**: `1 - i/(n_iters-1)` for `i in range(n_iters)`, with
  `n_iters <= 1` handled as a special case (`[1.0]`) rather than dividing by zero.
- **`dagger`**: the loop above, verbatim -- for each of `n_iters` iterations, roll
  out `n_episodes_per_iter` mixture episodes in the (adversarial) `env`, append
  every `(state, expert_action)` pair to the running dataset, retrain
  warm-started. Bookkeeping (`DaggerHistory`) records dataset size, `beta` used,
  and the covariate shift of that iteration's *newly visited* states relative to
  the original BC dataset -- useful for watching the policy's rollout distribution
  march toward (and eventually overlap) the demonstration distribution.
- **`hg_dagger`**: same skeleton, but the policy executes every action; the expert
  is only consulted to *decide* whether to intervene (`||a_policy - a_expert|| >
  threshold`) and, when it does, both overrides the executed action and logs the
  pair. `HGDaggerHistory.n_interventions` typically falls across iterations as the
  policy improves and needs fewer takeovers.

**Common mistakes** (all covered by the tests):
- Relabelling with the *executed* action instead of the *expert's* action (this
  silently turns DAgger back into behaviour cloning on whatever mixture policy
  happened to run -- no correction ever gets applied).
- Retraining from scratch (`policy=None`) every iteration instead of
  warm-starting, which can regress performance iteration-over-iteration.
- Only training on the newest batch instead of the full aggregated dataset
  (catastrophic forgetting of the original demonstrations).
- In HG-DAgger, logging *every* visited state (that's just DAgger with extra
  steps) rather than only intervention states -- the whole point is that gated
  relabeling grows the dataset far more slowly.

## Interview follow-up questions

**Q1: Why does DAgger work -- what's the theoretical argument?**
DAgger reduces imitation learning to no-regret online learning. Treat each
iteration's retrained policy as one "round": the loss function for that round is
the expected imitation loss under *that policy's own* state distribution, and
`FTL`/any no-regret algorithm run against a sequence of such losses guarantees the
average loss over rounds approaches the loss of the best policy in hindsight (one
that would have to do well against *every* rollout distribution seen). Because
retraining on the full aggregated dataset each iteration behaves like Follow-The-
Leader, and because the sequence of state distributions it's evaluated against is
exactly the ones its own past policies generated, the no-regret guarantee directly
gives an `O(eps * T)` bound on expected total mistakes (vs. `O(eps * T^2)` for
plain BC) -- linear rather than quadratic in horizon `T`.

**Q2: What does DAgger cost in practice that plain BC doesn't?**
An expert (human or scripted) in the loop *during training*, not just during
initial data collection -- for `n_iters` rounds, someone/something has to label
every state the current policy visits. On a real robot this means either an
expensive human demonstrator sitting through failure-prone policy rollouts, or an
oracle/simulator that can cheaply relabel any state (which is why hw3's
`compute_actions.py` delta-action scheme and simulation-based oracles are so
valuable -- they make the oracle-labeling step nearly free). It also means
retraining `n_iters` times, and -- critically on a physical robot -- running the
partially-trained, still-unreliable policy in the real environment during data
collection, which is itself a safety/wear-and-tear cost.

**Q3: How does HG-DAgger relate to vanilla DAgger, and when would you use each?**
HG-DAgger is the practical answer to Q2's labeling-cost problem when the expert is
a human: instead of labeling every visited state (impossible for a person to do at
scale) and instead of executing a random expert/policy mixture (uncomfortable and
unsafe for a supervisor to babysit), the policy drives continuously and the human
only intervenes -- and only those intervention segments become new training data.
This is exactly the mechanism in `dagger_eval.py` in the course repo: the operator
watches the policy attempt the task in the adversarial obstacle distribution, takes
over via keyboard when it's about to fail, and only the human-controlled steps are
written to the zarr store; `compute_actions.py` then merges those with the original
teleop demonstrations automatically (by globbing every `*.zarr` under the dataset
directory) before retraining. Trade-off: HG-DAgger needs far fewer labels per
round, but the resulting dataset is biased toward *recovery-from-almost-failure*
behavior sampled from wherever the human happened to notice a problem, rather than
a representative sample of the full deployment state distribution -- it corrects
the specific failure modes a supervisor catches, not necessarily every failure mode
that exists.

**Q4: When is DAgger not applicable, or a poor fit?**
- **No queryable expert at arbitrary states.** If the "expert" is only a fixed set
  of pre-recorded demonstrations with no way to ask "what should I do from *this*
  state," you can't relabel policy rollouts -- you're stuck doing BC (or need to
  build/approximate an oracle, e.g. a scripted policy, a simulator, or a
  privileged-information teacher, as hw3 does for the obstacle-avoidance task).
- **Expert queries are expensive or unsafe.** A human expert who has to be present
  for every DAgger iteration doesn't scale past a handful of rounds; running an
  unreliable policy on real hardware to collect rollout states can damage the
  robot or its environment -- this is a strong argument for running DAgger
  iterations in simulation (sim-to-real) before ever touching a physical robot, or
  gating to HG-DAgger so a human stays in full control.
- **The task is genuinely multimodal and the "expert" itself is ambiguous** (e.g.
  multiple equally-good ways to grasp an object) -- relabeling with a single
  scalar expert action per state can conflict with what a diverse set of human
  demonstrators would have done, and unimodal-MSE BC/DAgger both average over that
  ambiguity rather than modeling it (this is why modern VLA/diffusion policies
  often move to distributional action heads instead of MSE regression).
- **The expert's optimal action distribution itself depends on things not in the
  observed state** (partial observability, unmodeled dynamics) -- DAgger corrects
  covariate shift in the *state* distribution, not model misspecification from
  missing information.

## What a strong senior candidate says

A strong candidate connects this toy exercise to the full data-to-model pipeline,
not just the algorithm in isolation:

- **Data collection <-> evaluation coupling.** The reason BC alone isn't enough is
  that *the states worth having labels for are determined by the deployed
  policy's own behavior*, which you only discover by evaluating it -- so
  collection and evaluation can't be separate, sequential pipeline stages; the
  evaluation loop (or an on-robot rollout) has to feed back into what gets
  collected next. That's the systems-level argument for owning "collection,
  ...,evaluation" as one coherent pipeline (as in the JD's System Architecture
  responsibility) rather than optimizing each stage in isolation.
- **Where to spend the labeling budget.** DAgger says "relabel wherever the
  policy actually goes," which is exactly a data-valuation argument: states that
  are never visited under the deployed policy (however good they might look
  as a demonstration) are worth zero incremental value; states that are visited
  and mislabeled are worth the most. A senior engineer would push to combine this
  with an explicit data-valuation metric (e.g. covariate-shift/coreset-style
  triage) so DAgger rounds prioritize the *highest-value* failure states rather
  than uniformly relabeling every visited state, especially once "expert" queries
  cost real teleop time.
- **Sim vs. real DAgger rounds.** Running early, high-`beta` DAgger iterations
  in simulation (where the oracle is nearly free and mistakes are cheap) before
  ever letting the policy drive real hardware is the sim-to-real analogue of this
  exercise's `train`/`adversarial` split -- and it directly derisks the "run an
  unreliable policy on the real robot to collect labels" cost from Q2.
- **HG-DAgger as the production answer.** In a real deployment, human-hours are
  the scarce resource, not compute -- so the production version of this loop is
  almost always HG-DAgger-shaped: automatic deployment with continuous rollout,
  cheap automatic *detection* of likely-failure states (a learned uncertainty/OOD
  score, or exactly the covariate-shift metric implemented above, computed online
  against the training distribution) to decide *when* to page a human or fall back
  to a safe scripted policy, and only those flagged segments get logged for the
  next retrain -- closing the collection -> curation -> retraining -> deployment
  loop the role is built around.

## Course files this mirrors

- `hw3_imitation_learning/scripts/dagger_eval.py` -- the real HG-DAgger
  implementation this exercise's `hg_dagger` mirrors: policy drives, human
  intervenes via keyboard, only takeover steps are logged, `reset` replays the
  same scenario.
- `hw3_imitation_learning/scripts/compute_actions.py` -- merges `teleop/` and
  `dagger/` zarr stores automatically (globs every `*.zarr` under the dataset
  directory) before computing delta actions and retraining; the toy `dagger`/
  `hg_dagger` loops here do the numpy-array equivalent of that aggregate-then-
  retrain step.
- `hw3_imitation_learning/hw3/sim_env.py` (`SO100SimEnv.obstacle_mode`) -- the
  real train-vs-adversarial obstacle-position distribution this exercise's
  `ObstacleNavEnv` mode split is a toy version of (train: obstacle x ~ N(0, 1cm);
  adversarial: 20% centre / 40% +8cm / 40% -8cm).
- `hw3_imitation_learning/hw3/dataset.py`, `hw3_imitation_learning/hw3/model.py` --
  the real `Normalizer`/`SO100ChunkDataset`/`ObstaclePolicy` this exercise's
  `train_bc`/`BCPolicy` are a minimal, unchunked, un-normalized stand-in for.
- Research note: `sim/research_notes/repo_hw3_imitation_learning.md` (section 2.8,
  "DAgger loop") -- the digest this exercise's design and follow-up answers draw
  from; unverified claims from that note (e.g. how the compiled autograder scores
  `check_wrong_cube_in_bin`) are not relied on here.
