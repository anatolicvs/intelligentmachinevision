# Ex08 - Data Valuation and Curation

## Interview framing

**What the interviewer says (paraphrased):** "You've got a 50-episode robot
demonstration dataset, described by per-episode feature embeddings -- think a
pooled vision-language embedding, or a trajectory-VAE latent like DemInf
uses. It has some near-duplicate teleop sessions in it, and somewhere in
there are a few rare episodes that cover something nothing else in the
dataset covers. I want to see you build the toolkit a real curation stage
runs: how diverse is this dataset, how well does it cover a target
distribution, which episodes are redundant, which are irreplaceable, and
given a fixed budget, which do you keep? This is the same question
CUPID/TracIn/k-center answer for real VLA training data, at a scale we can
unit-test in seconds."

**Time budget:** 15-25 minutes, roughly:

| Section | Time |
|---|---|
| `mean_pairwise_distance` / `vendi_score` / `diversity_score` | 3-4 min |
| `coverage` | 1-2 min |
| `find_near_duplicates` / `redundancy_fraction` | 3-4 min |
| `k_center_greedy` | 2-3 min |
| `ridge_fit` / `ridge_predict` / `loo_value_ridge` | 3-4 min |
| `LinearProbe` / `train_linear_probe_with_checkpoints` / `_per_example_grad` / `tracin_influence` | 4-6 min |
| `active_learning_acquisition` / `select_next_batch` | 2-3 min |
| `curate` | 2-3 min |

**What a strong solution shows:**
- Comfort with the *formulas* (Vendi score's eigenvalue entropy, the Koh &
  Liang influence identity, the k-center 2-approximation) without needing
  them re-derived -- these should come out fast, the same way `Normalizer`
  or `build_valid_indices` should in the imitation-learning exercises.
- Choosing cosine similarity (not raw Euclidean distance) for near-duplicate
  detection and explaining why: scale-invariance matches how SemDeDup
  operates on embeddings whose norm carries no semantic meaning.
- Recognizing that `loo_value_ridge`'s leave-one-out loop is *exactly* what
  influence functions approximate in closed form for a linear model --
  "if this were a diffusion policy I couldn't refit 50 times, so I'd switch
  to TracIn/EK-FAC" is the sentence you want to hear before being prompted.
- Composing cheap and expensive signals in the right order inside `curate`:
  de-duplicate for free before spending compute on k-center diversity search
  over the survivors, never the other way around.
- A systems-level closing remark connecting this toy toolkit to the real
  Agile Robots pipeline: valuation methods answer "what would the model do
  without this episode", but the answer is only as good as the probe/eval
  set it's measured against -- garbage probe set in, garbage curation out.

---

## Problem statement

You are given a `DemoDataset`: `N` demonstration-episode embeddings, a
hidden regression target per episode (a stand-in for "whatever a downstream
model needs to fit" -- an action, a value estimate, a success probability),
and a smaller held-out `probe` set standing in for target-task rollouts.
Implement, in order:

1. **`diversity_score`** -- `mean_pairwise_distance` and `vendi_score`
   (effective number of distinct samples via the eigenvalues of a
   similarity kernel).
2. **`coverage`** -- what fraction of a target distribution does the
   dataset represent within a given radius.
3. **`find_near_duplicates`** / **`redundancy_fraction`** -- group episodes
   whose cosine similarity exceeds a threshold; report what fraction of the
   dataset is "extra copies".
4. **`k_center_greedy`** -- a 2-approximate coreset that maximizes
   minimum pairwise coverage.
5. **`ridge_fit`** / **`ridge_predict`** / **`loo_value_ridge`** -- a
   closed-form ridge-regression proxy model and its leave-one-out value per
   training episode.
6. **`LinearProbe`** / **`train_linear_probe_with_checkpoints`** /
   **`tracin_influence`** -- a small torch linear model, trained with
   checkpointed SGD, scored with TracIn-style gradient-similarity influence
   against the probe set.
7. **`active_learning_acquisition`** / **`select_next_batch`** -- combine
   uncertainty and embedding-space diversity into a next-episode-to-collect
   ranking.
8. **`curate`** -- turn all of the above into `budget` keep/discard
   decisions, each with a human-readable justification.

The synthetic dataset generator (`generate_synthetic_dataset`) is
**provided**, not a TODO -- see "Model solution walkthrough" for why it is
built the way it is, and what property of it your functions are being
tested against.

---

## Background (teaching section)

### Diversity: mean pairwise distance and the Vendi score

Mean pairwise distance is the simplest diversity summary: average
`||x_i - x_j||` over all unordered pairs. It is intuitive and cheap but
dominated by scale and outliers -- a single far-away point inflates it even
if everything else is a tight cluster.

The **Vendi score** (Friedman & Dieng, TMLR 2023) fixes this by treating
diversity as an *effective sample count*. Build a similarity kernel `K`
with `K_ii = 1` (here: cosine similarity of L2-normalized embeddings, which
is a Gram matrix of unit vectors and therefore automatically positive
semi-definite). Its eigenvalues `lambda_i` of `K/n` are non-negative and sum
to 1 -- exactly a probability distribution over "effective modes" of the
dataset. The Vendi score is the exponentiated Shannon entropy of that
distribution:

```
VS = exp( -sum_i lambda_i * log(lambda_i) )
```

- All `n` embeddings identical -> `K/n` has one eigenvalue `= 1`, rest `0`
  -> entropy `= 0` -> `VS = 1` ("one effective sample").
- All `n` embeddings mutually orthogonal -> `K = I`, `K/n` has `n` equal
  eigenvalues `1/n` -> entropy `= log(n)` -> `VS = n` ("every sample is a
  distinct mode"). Vendi score is reference-free (no target distribution
  needed) and, unlike mean pairwise distance, saturates gracefully as
  redundant points are added -- adding a 51st near-duplicate barely moves it.

### Coverage

Coverage answers a different question than diversity: not "how spread out
is my dataset" but "how much of a *target* distribution does my dataset
represent". For every point in the target set, find the distance to its
nearest dataset point; coverage is the fraction within `radius`:

```
coverage(D, T, r) = (1/|T|) * sum_{t in T} [ min_{d in D} ||t - d|| <= r ]
```

This is the "recall" half of the precision/recall-for-distributions
framework (Kynkaanniemi et al., NeurIPS 2019): compare a candidate dataset
(e.g. sim data) against a reference (real deployment data) -- low recall
means missing modes (the real robot sees things the sim never generated),
low precision (the symmetric quantity, swap `D` and `T`) means unrealistic
samples (the sim generates things that never happen for real).

### Redundancy / near-duplicate detection

SemDeDup-style dedup (Abbas et al., 2023) embeds every item, then flags
pairs with cosine similarity above a threshold as duplicates. Cosine, not
Euclidean distance, is the right invariant here because embedding *norm*
usually carries no semantic content -- two episodes that are identical up
to an overall scale factor should still be flagged. Because "near-duplicate"
is a *transitive* relationship (A~B, B~C should put A, B, C in one group
even if A and C alone are just under threshold), the right data structure is
**union-find** over a similarity graph, not a pairwise nested loop that
tries to merge Python sets by hand.

```
         cosine >= threshold                  cosine >= threshold
    A ─────────────────────── B ─────────────────────── C

    find(A) == find(B) == find(C)  after unioning every qualifying edge
    -> one duplicate group {A, B, C}, even though sim(A, C) alone might
       be just under threshold.
```

### k-center greedy coreset selection

Given a budget `k`, which `k` points best represent the whole set? The
**k-center** objective minimizes the worst-case distance from any point to
its nearest selected representative:

```
minimize_{S, |S|=k}  max_{x in D}  min_{s in S} ||x - s||
```

This is NP-hard, but the greedy algorithm (Sener & Savarese, ICLR 2018) is
a **2-approximation**: start from one point, repeatedly add whichever point
is currently *worst covered* (largest distance to its nearest selected
neighbor), and stop at `k`.

```
iteration 0:  o   o   o   o   o        (nothing selected)
iteration 1:  o   o  [o]  o   o        (random start)
iteration 2: [o]  o  [o]  o   o        (farthest-from-selected)
iteration 3: [o]  o  [o]  o  [o]       (farthest-from-selected again)
```

The key efficiency trick: maintain a running `min_dist` array (distance of
every point to its nearest *currently selected* center) and update it
incrementally with `np.minimum` after each pick, rather than recomputing
every pairwise distance from scratch each round -- this is what keeps the
algorithm at `O(N * k)` instead of `O(N^2 * k)`.

### Ridge regression as a valuation proxy, and leave-one-out value

A **proxy model** stands in for the real (expensive-to-train) policy so
valuation can be computed cheaply. Ridge regression is the simplest useful
proxy because it has a **closed-form solution**:

```
w* = argmin_w ||X w - y||^2 + lambda ||w||^2  =>  w* = (X^T X + lambda I)^-1 X^T y
```

**Leave-one-out (LOO) value** of training point `i`: how much does removing
it change the model's loss on a held-out probe set?

```
value(i) = MSE_probe(fit(D \ {i})) - MSE_probe(fit(D))
```

Positive means removing `i` *hurts* (it was valuable); near-zero or
negative means it was redundant (or actively harmful, e.g. mislabeled).
Because ridge regression is closed-form, computing this exactly for every
training point is just `N` cheap linear solves -- no gradient descent
needed. **This does not scale**: for a diffusion policy or a VLA you cannot
afford `N` retrainings, which is exactly the gap influence functions and
TracIn are built to close (see next section, and note that Koh & Liang's
original influence-function identity, `I_up,loss(z, z_test) = -grad L(z_test)^T
H^-1 grad L(z)`, *is* the first-order Taylor approximation of this same
quantity around a general, non-closed-form model).

### TracIn: influence without a Hessian

Influence functions need `H^-1` (the inverse Hessian of the training loss),
which is expensive and ill-conditioned for deep non-convex networks.
**TracIn** (Pruthi et al., NeurIPS 2020) sidesteps this by tracing the
optimizer instead of inverting a Hessian: sum, over saved training
checkpoints, the learning-rate-weighted dot product of the training point's
gradient and the test point's gradient at that checkpoint:

```
TracIn(z, z') = sum_{c=1}^{C}  eta_c * grad_L(theta_c, z) . grad_L(theta_c, z')
```

Intuition: at checkpoint `c`, the SGD step driven by `z`'s gradient moved
the parameters by `-eta_c * grad_L(theta_c, z)`. Dotting that step against
`z'`'s gradient measures "how much did this update push `z'`'s loss down
(or up)". Summing over every checkpoint approximates "total credit `z` gets
for `z'`'s final loss" without ever forming or inverting a Hessian -- the
Hessian is implicitly replaced by the identity matrix. This exercise uses a
single linear model (so the "Hessian ~= identity" approximation is at its
most defensible -- a linear model's loss surface is well-behaved) and
averages the influence over an entire probe set rather than one test point,
matching how CUPID aggregates per-rollout influence into one
per-demonstration score.

### Active-learning acquisition: uncertainty + diversity

Pure uncertainty sampling (always pick the point the model is least sure
about) tends to pick a *cluster* of similar, similarly-uncertain points.
Pure diversity sampling (always pick the point farthest from what's already
selected) ignores whether the model actually needs that information. BADGE
(Ash et al., ICLR 2020) and BatchBALD (Kirsch et al., NeurIPS 2019) combine
both: score every candidate by uncertainty *and* by distance to what's
already selected, normalize both to `[0, 1]` so neither dominates by raw
scale, and greedily pick a batch, **recomputing the diversity term after
each pick** so the batch doesn't collapse onto one uncertain neighborhood.

```
score(x) = w * normalize(min_dist_to_selected(x)) + (1-w) * normalize(uncertainty(x))
```

`w = 0` is pure uncertainty sampling; `w = 1` is pure coreset-style
diversity sampling (equivalent to k-center greedy if uncertainty is
ignored entirely).

---

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex08_data_valuation_curation
python test_exercise.py            # tests the reference solution.py
SIM_IMPL=exercise python test_exercise.py   # tests your attempt in exercise.py
```

Also runs under pytest: `pytest test_exercise.py -q`.

---

## Hints

<details>
<summary>Hint 1 (diversity, coverage, near-duplicates)</summary>

All three of these are variations on "compute a pairwise (N, M) matrix via
broadcasting, then reduce it": `embeddings[:, None, :] - embeddings[None,
:, :]` gives every pairwise difference at once; `np.linalg.norm(...,
axis=-1)` collapses the feature axis into a distance matrix.
`find_near_duplicates` is the odd one out -- it needs *transitive* grouping
(union-find), not just a threshold on the raw similarity matrix, because
near-duplicate-ness chains (A~B~C should be one group even if sim(A,C)
alone is borderline).
</details>

<details>
<summary>Hint 2 (k-center greedy and ridge regression)</summary>

k-center greedy's whole loop is: `next_idx = argmax(min_dist)`, then
`min_dist = np.minimum(min_dist, distance_to(next_idx))`. Don't recompute
all pairwise distances every iteration. Ridge regression is two lines once
you augment `X` with a column of ones for the bias:
```python
X_aug = np.hstack([X, np.ones((n, 1))])
w = np.linalg.solve(X_aug.T @ X_aug + ridge_lambda * np.eye(d + 1), X_aug.T @ y)
```
`loo_value_ridge` just calls this `N + 1` times (once on the full set,
once per leave-one-out mask) and diffs the resulting probe losses.
</details>

<details>
<summary>Hint 3 (TracIn and curate)</summary>

`_per_example_grad` is `torch.autograd.grad(loss, list(model.parameters()))`
on a *single* example's squared error, then `torch.cat([g.reshape(-1) for g
in grads])` to flatten it into one comparable vector. `tracin_influence`
loops checkpoints outer, training points inner, accumulating `lr * dot(grad_train,
mean_grad_probe)`. `curate` is two stages: mark every non-first member of
each `find_near_duplicates` group as discarded (free), then if the budget
still binds, run `k_center_greedy` on the survivors and discard whoever it
doesn't pick -- **in that order**, never diversity-search before
de-duplicating.
</details>

---

## Model solution walkthrough

**Why the synthetic dataset is built the way it is.** The embedding has a
"shared" subspace (every episode has signal there) and a "private" subspace
where dimension `i` is large *only* for rare episode `i` (and for probe
points specifically built to query that direction) -- every other episode
has only tiny noise there. Combined with a target weight that is **fixed**
(not random per seed) on the private dimensions, this makes each rare
episode's private direction *information-theoretically necessary*: no other
training point carries any signal about it, so removing a rare episode
provably increases probe loss on the probe points aimed at its direction.
This is what turns "diversity beats volume" and "rare data is valuable"
from a general intuition into a deterministic, unit-testable property --
the same design principle robomimic and DemInf use when they report a
specific, reproducible number rather than "usually helps".

**`vendi_score`**: the whole function is `eigvalsh(cosine_gram_matrix) / n`
followed by `exp(-sum(lambda * log(lambda)))`, with two numerical guards --
clip tiny negative eigenvalues from floating-point noise to 0, and drop (or
epsilon-skip) exact zeros before the log so `0 * log(0)` is treated as its
limiting value of 0, not `nan`.

**`find_near_duplicates`**: union-find, not a nested-loop set-merge. Compute
the full cosine-similarity matrix once, union every pair above threshold,
then bucket by root. The four planted clusters (5 near-identical episodes
each, cosine similarity ~0.9999995 from a `1e-3`-scale jitter) separate
cleanly at `cosine_threshold=0.999` from everything else, including
accidental background-background collisions (which happen more often than
intuition suggests in a low-dimensional embedding space -- see "Common
mistakes" below).

**`loo_value_ridge`** and **`tracin_influence`**: both correctly rank all
four planted rare episodes inside the top 10% of the dataset by value, and
both rank the median near-duplicate cluster member well below the median
rare episode -- two independent methods (one exact/closed-form, one a
gradient-based approximation) agreeing is exactly the kind of
cross-validation a real curation pipeline should do before trusting either
signal alone.

**`curate`**: de-dup first (free), diversity-search over the survivors only
if the budget still binds. On this dataset, a budget equal to "one exemplar
per duplicate cluster plus everything else" removes only the 16 redundant
duplicate-cluster members, and that removal reduces the ridge-regression
probe loss *less* than removing a random same-size subset does, in every
run -- because a random subset has a real (if small) chance of hitting a
rare episode's only private-dimension carrier, while de-dup by construction
never touches them.

**Common mistakes:**
- Using raw Euclidean distance instead of cosine similarity for duplicate
  detection -- fails to be scale-invariant, and doesn't match what
  SemDeDup/production dedup pipelines actually key on.
- Treating near-duplicate detection as pairwise-only instead of transitive
  (missing chained duplicates, or double-counting a point across "groups").
- Picking a near-duplicate detection threshold too loose (e.g. 0.99 instead
  of 0.999 on this dataset): in a low-dimensional embedding space, two
  *unrelated* random background points occasionally land within cosine
  0.99 of each other purely by chance (the solid-angle fraction of a
  cosine-0.99 cap in 3D is about 0.5%, and with ~26 background points that
  is enough pairs for an occasional false positive) -- a tighter threshold
  or a higher-dimensional embedding both reduce this, and it is exactly the
  kind of threshold-tuning tension a real SemDeDup deployment has to
  validate empirically (see Interview Q10 in ex08's companion research
  notes: dup-rate and threshold need a policy-training A/B, not just an eye
  test on cosine histograms).
- Forgetting `lr *` in the TracIn accumulation, or averaging the probe
  gradient with the wrong denominator -- either changes the *scale* of the
  values but not really the *ranking*, which is why the tests check
  ranking (top-10%) rather than exact magnitudes.
- Diversity-searching (k-center) before de-duplicating in `curate` -- wastes
  compute exploring near-identical copies of the same region, and can even
  bias the coreset toward whichever duplicate cluster happens to be
  slightly farther from everything else.

---

## Interview follow-up questions

**Q1: When do influence functions / TracIn mislead you, and why?**

Three independent failure modes, and a strong answer separates them. (1)
**Non-convexity**: the Hessian `H` (or its TracIn stand-in, the identity)
is only a first-order local approximation; Basu et al. (2021) show
influence-function accuracy is fragile and depends on depth and weight
decay for real deep nets. (2) **They answer the wrong question**: Bae et
al. (2022) show what you actually compute is the proximal Bregman response
function (how the model would respond to *fine-tuning* with a proximity
penalty), not true leave-one-out retraining -- good enough for ranking, not
for predicting exact retraining outcomes. (3) **Redundancy cancellation**:
single-point influences are not additive over a group. If two demos are
near-duplicates, each one individually looks valuable (removing either
alone barely hurts, because the other backs it up) -- but summing their
individual influences over-estimates the value of removing *both together*,
because removing both leaves nothing to back either up. This is exactly why
`curate` here de-duplicates with a *group*-aware method (union-find over
near-duplicates) rather than trying to rank duplicates individually by LOO
value and hoping the ranking sorts them correctly on its own.

**Q2: What does data valuation cost at 10,000-hour scale, and how would you
budget it?**

Ballpark from the compiled research notes: SemDeDup-style embedding dedup
on video/vision data scales to tens of millions of hours in about two weeks
on modern GPU clusters (NVIDIA NeMo Curator reports ~20M hours in 2 weeks
on Blackwell -- unverified beyond the citing report, but directionally
right: embedding + k-means clustering is cheap and embarrassingly
parallel). Coreset/diversity metrics (k-center, Vendi) are the next
cheapest tier -- `O(N*k)` or `O(N^2)` on embeddings you already computed
for dedup. LOO-style exact retraining is the expensive tier and does *not*
scale past toy datasets -- for 10k hours of demonstrations and a real
policy, you cannot afford thousands of retrainings, so you move to a
gradient-based approximation (TracIn/TRAK/EK-FAC), which CUPID's authors
report costs "about one extra training run" -- i.e. roughly 2x the cost of
training once. The systems answer: run dedup and coverage/diversity metrics
on *everything* (cheap, parallel, no training needed), then spend the
one-training-run-equivalent influence budget only on the subset that
survives cheap filtering, and reserve actual rollout-based evaluation
(the most expensive tier of all) for validating the final curated set, not
scoring every candidate individually.

**Q3: How do you validate a curation policy end-to-end (train-then-eval),
not just by looking at offline metrics?**

Offline valuation/diversity/coverage scores are all *proxies*. The
robomimic study's most important finding for this question: the
best-validation-loss checkpoint was 50-100% worse than the best
rollout-evaluated checkpoint -- offline loss and closed-loop success are
only weakly correlated. So the validation protocol has to be: (1) apply the
curation policy to produce a candidate subset at a fixed budget; (2) train
a real policy on it; (3) evaluate with real rollouts (sim first, then real
hardware) on a held-out task/scene distribution that was *not* used to
build the curation policy; (4) A/B against random selection at the *same*
budget -- DeepCore-style benchmarks show sophisticated selectors sometimes
lose to random at moderate pruning ratios, so this comparison is not
optional; (5) close the loop by feeding the rollout failures back as a
collection-plan signal (CUPID/Demo-SCORE/RECAP all do this). The offline
metrics in this exercise (diversity, coverage, LOO, TracIn) are there to
cheaply *narrow the search* before you spend the expensive rollout budget,
not to replace it.

**Q4: You have the value/diversity/coverage metrics from this toolkit.
How do you turn them into a collection plan for next month's teleop
sessions?**

Read the metrics as a diagnosis, not just a filter. Low Vendi score /
high redundancy_fraction in an existing dataset says "stop collecting more
of the same scene/object -- diminishing returns" (matches the Data Scaling
Laws finding: ~50 demos per environment-object pair saturates). Low
coverage against a target/eval distribution says "we're missing an entire
region of the task space -- go collect *there* specifically", which is
exactly what active-learning acquisition scores are for: rank candidate
next scenes/objects by (uncertainty of the current policy or value function
there) combined with (diversity from what's already collected), and send
teleop operators after the top-ranked candidates rather than repeating
whatever scene is easiest to set up. High LOO/TracIn value concentrated in
a few rare episodes says "go find more like these" -- if a specific
scene/object/failure-recovery pattern is disproportionately valuable, that
is a signal to deliberately over-sample its *neighborhood* in the next
collection round, not just to keep the single episode you happen to have.
The output artifact should be concrete: N target environment/object pairs,
a per-pair demo count derived from the saturation point observed in this
round's data, and a short list of "known gaps" from the coverage metric,
handed to the teleop team as next month's collection brief.

---

## What a strong senior candidate says

Every function in this toolkit is a small, checkable version of a decision
this role owns end-to-end across the pipeline:

- **Data collection.** The active-learning acquisition score in this
  exercise is a toy version of "which environment/object should the next
  teleop session cover" -- the JD's own phrase for designing scalable
  collection systems. Getting this wrong (pure uncertainty sampling,
  producing a batch of near-identical hard cases) silently caps the
  diversity ceiling no amount of downstream curation can recover -- you
  cannot curate your way to coverage you never collected.
- **Data valuation & curation.** This exercise's central systems point:
  de-dup, diversity, coverage, LOO, and TracIn are not competing methods,
  they are a **cost-ordered pipeline** -- cheap embedding-based signals
  (dedup, Vendi, coverage) filter first and run on everything; expensive
  gradient/rollout-based signals (TracIn/TRAK/CUPID) run only on what
  survives, because they cost roughly a training run each. Getting the
  *order* right is as much a design decision as getting any one metric
  right, and it's exactly the kind of engineering-investment-prioritization
  judgment the JD calls out under "System Architecture".
- **Data generation / simulation.** The `coverage` metric here is the
  direct real-to-sim-to-real question: given a candidate synthetic/sim
  dataset and a real-deployment probe set, what fraction of the real
  distribution does the sim data actually represent? Low coverage is a
  concrete, measurable trigger to expand the sim generation distribution
  (more procedural variation, more domain randomization) rather than a
  vague "sim doesn't feel realistic enough" intuition.
- **Model evaluation & deployment.** Q3 above is the load-bearing point:
  none of these offline metrics substitute for a rollout-validated
  train-then-eval loop. A production curation pipeline should be judged the
  way Physical Intelligence's RECAP or robomimic's checkpoint-selection
  finding judges it -- by closed-loop success on held-out rollouts, with
  offline scores treated as a cheap pre-filter that earns its keep only if
  it correlates with what rollouts actually show.

---

## Course files and research notes this mirrors

- `sim/research_notes/05_data_valuation_curation.md` -- the primary source
  for every formula, algorithm, and cited number in this exercise
  (influence functions, TracIn, Vendi score, k-center greedy, Data Scaling
  Laws, SemDeDup, robomimic, CUPID, DemInf, active learning). All facts
  about published methods/papers here are drawn from that note; anything
  about Agile Robots' own internal practices is explicitly out of scope --
  the note states none are claimed anywhere.
- `hw3_imitation_learning` (digested in
  `sim/research_notes/repo_hw3_imitation_learning.md`) -- the demonstration
  episodes this exercise's synthetic dataset stands in for; the `Normalizer`
  / closed-form-fit pattern in `ridge_fit` mirrors the `Normalizer.from_data`
  mean/std closed-form fit used throughout that homework's dataset pipeline.
- `sim/materials` lecture `L21_Simulation_and_sim2real` (digested in
  `sim/research_notes/lecture_L21_sim2real.md`) -- the real-to-sim-to-real
  and domain-randomization context behind the `coverage` metric's "sim vs.
  real deployment distribution" framing.
