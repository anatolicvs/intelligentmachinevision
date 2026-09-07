# Exercise 05 — Action-Chunking Behaviour Cloning

**Time budget: 15–25 minutes.** This exercise is a stripped-down version of
the imitation-learning pipeline from the course's `hw3_imitation_learning`
(SO-100 arm in MuJoCo), rebuilt on a toy 2-D point-mass so it trains to
>90% closed-loop success in a couple of seconds on CPU. It mirrors:

| This exercise | hw3 file |
|---|---|
| `Normalizer` | `hw3/dataset.py` |
| `build_valid_indices` | `hw3/dataset.py` |
| `ChunkDataset` | `hw3/dataset.py::SO100ChunkDataset` |
| `ObstaclePolicy` | `hw3/model.py::ObstaclePolicy` (student TODO in the real course) |
| `train_one_epoch` / `evaluate` | `scripts/train.py` (student TODO in the real course) |
| `compute_delta_actions` | `scripts/compute_actions.py::compute_actions_for_episodes` |
| `temporal_ensemble` | not in the course repo — an ACT extension asked as a follow-up here |

**What the interviewer says:** *"We're going to implement a stripped-down
version of the imitation-learning pipeline you'd build for the arm: turn raw
expert rollouts into a chunked BC dataset, train an MLP that predicts a short
sequence of future actions instead of one action at a time, and then execute
it closed-loop. This mirrors what you did in the course's hw3, just on a toy
2-D point-mass so we can iterate in seconds instead of minutes. I want to see
how you reason about normalization, chunk boundaries, and the
compounding-error / multimodality trade-off action chunking is solving."*

**What a strong solution shows:** correct off-by-one handling at episode
boundaries (a chunk must never read past the end of its episode), a clean
separation between the state used to *derive* a delta action and the
(possibly larger, goal-conditioned) state used as the *policy input*,
comfort with an MSE-regression policy as a unimodal-Gaussian assumption, and
the ability to derive the temporal-ensemble weighting formula from a stated
property ("collapses onto the newest chunk as the decay rate → ∞") rather
than needing it dictated line by line.

---

## Problem statement

A point-mass lives in a 2-D workspace `[-1, 1]²`. Each episode has a random
start position and a random goal position. A **scripted expert** steps
directly toward the goal (capped step size, decelerating near the goal so it
doesn't overshoot) and its rollout states are recorded. You will:

1. Turn recorded raw states into `(state, action)` pairs via
   **delta actions**: `a_t = s_{t+1} - s_t` (`compute_delta_actions`).
2. Build a normalizer and a **chunked** dataset: instead of `(state_t,
   action_t)`, each sample is `(state_t, action_{t:t+H})` — a whole horizon
   of `H` future actions (`Normalizer`, `build_valid_indices`,
   `ChunkDataset`).
3. Train an MLP (`ObstaclePolicy`) with MSE regression on chunks
   (`train_one_epoch`, `evaluate`).
4. Execute the trained policy **closed-loop**: predict a chunk, run it
   open-loop for `H` steps, re-plan (`rollout_policy`,
   `evaluate_success_rate`), and reach >90% success.
5. Implement **ACT-style temporal ensembling** (`temporal_ensemble`) for
   smoothing overlapping chunk predictions — asked as a design extension,
   not required for the base closed-loop success test.

State: `[x, y, goal_x, goal_y]` (4-dim, goal-conditioned). Action: `[dx, dy]`
(2-dim, a position delta). Success = final distance to goal `< 0.05`.

---

## Background — why action chunking?

### The problem with per-step BC

Naive behaviour cloning trains `π(a_t | s_t)` and executes one action at a
time, re-observing the state after every step. Two failure modes show up in
practice:

**1. Compounding error.** BC minimizes a *one-step* prediction error, but
execution is a closed-loop rollout. Any small per-step error nudges the
agent slightly off the training-data distribution; the policy has never seen
that state, so its error there is larger; that pushes it further off
distribution; and so on. This is the classic Ross & Bagnell (2010) DAgger
motivation — error compounds as roughly `O(T²ε)` over a horizon `T` for
per-step error `ε`, instead of `O(Tε)` for an "always in-distribution"
oracle.

**2. Multimodality.** A human demonstrator facing a symmetric obstacle might
go left in one demo and right in another. A single-Gaussian MSE policy
conditioned only on `s_t` will learn to predict the **average** of "go left"
and "go right" — which is straight into the obstacle. Per-step regression
cannot represent "either of these two things, but not their average."

### How chunking helps

Action chunking (used in [ACT / Zhao et al. 2023](https://arxiv.org/abs/2304.13705),
and diffusion-policy-style methods) predicts a **sequence** of `H` future
actions from a single observation, and executes several of them open-loop
before re-planning:

```
 s_t  ──►  policy  ──►  [a_t, a_{t+1}, ..., a_{t+H-1}]
                              │
                execute all H open-loop, THEN re-observe
```

* **Compounding error**: the policy re-plans every `H` steps instead of
  every step, so there are `T/H` opportunities for drift instead of `T` —
  and because the chunk itself was learned jointly (not by chaining
  independent per-step decisions), it captures short-horizon *temporal
  correlation* in the demonstrations that a per-step policy would not.
* **Multimodality**: conditioning the *whole chunk* on one observation makes
  "go left the whole way" and "go right the whole way" more separable in the
  output space than two temporally-independent single-step predictions
  would be — although a plain MSE-chunking policy (what you build here)
  still assumes a single Gaussian *per chunk*, it only genuinely resolves
  multimodality when paired with a multimodal chunk-level output head (a
  discretized/VAE latent in ACT, or a diffusion head in Diffusion Policy).
  A vanilla MSE `ObstaclePolicy`, as built in this exercise, still averages
  across genuinely different length-H trajectories — chunking alone reduces
  *how often* you re-plan into an averaged decision, it does not by itself
  give you a multimodal output distribution.

### The chunk-boundary off-by-one

For an episode occupying flat indices `[start, end)`, a chunk of length `H`
starting at `t` reads `actions[t : t+H]`, which requires `t + H <= end`, i.e.
`t <= end - H`. So the valid starts are `start, start+1, ..., end - H`
inclusive. If `end - start < H` (a short episode), there is no valid start
at all and the episode contributes zero samples:

```
episode [start, end), H = 4, end - start = 7
valid starts:  start, start+1, start+2   (last_start = end - 4)
              chunk at start+2 reads indices [start+2 .. start+5] ⊂ [start, end)  ✓
```

### Normalization

Per-dimension `(x - mean) / std` on both states and actions. Without it, a
dimension with a wide numeric range (e.g. a joint angle in radians vs. a
gripper command in `[0, 1]`) dominates the MSE loss purely because of its
scale, not its task-relevance — the optimizer spends its gradient budget
matching the big-range dimension and under-fits the small-range one. The std
floor (`max(std, eps)`) exists so a near-constant dimension (e.g. a fixed
z-height that barely varies in the demos) doesn't get divided by ~0 and blow
up to huge normalized values / gradients.

### ACT-style temporal ensembling

Even with chunking, if you *only* re-plan every `H` steps you get sharp
seams at chunk boundaries when the two consecutive chunks disagree slightly.
ACT's trick is to re-plan at **every** timestep (not just every `H`), but at
each execution step you now have `H` overlapping candidate predictions for
"what should I do right now" — one from each of the last `H` inference
calls, each seeing a slightly different, more recent observation. Instead of
just using the newest one, blend them:

```
weight_i = exp(-k · i)         i = 0 is the newest prediction
weights  = weight / sum(weight)         (always sums to 1)
action   = Σ_i weights_i · chunk_i
```

* `k = 0` → uniform average over all `H` candidates (maximally smooth, but
  slow to react to new information).
* `k → ∞` → all weight collapses onto `i = 0` (the newest prediction) —
  equivalent to not ensembling at all, maximally reactive.
* A moderate `k` interpolates: mostly trusts the newest prediction, but
  damps noise/inconsistency between consecutive chunk predictions.

This trades a bit of latency in adapting to new information for a much
smoother, lower-jitter trajectory — important on real hardware where jerky
per-step-replanned actions can excite the arm's compliant joints or the
force/torque sensors used for precision assembly.

> **Indexing convention — read this before an interview.** This exercise
> deliberately indexes `i = 0` as the *newest* prediction, so `k → ∞`
> collapses weight onto the newest chunk — the intuitive reading of "trust
> recent information more" and the version worth deriving from first
> principles under interview pressure. **This is the opposite of ACT's
> actual released reference implementation**, which indexes `i = 0` as the
> *oldest* buffered prediction (weight `w_i = exp(-m·i)`, `w_0` = weight on
> the oldest prediction; smaller `m` means faster incorporation of new
> observations) — see
> `sim/research_notes/07_evaluation_deployment_mlops.md` (Latency hiding and
> inference architecture), `02_interview_questions_harvested.md` line
> ~176-177, and `04_data_collection_teleop_egocentric.md` line ~207, all
> independently confirming the oldest-first convention in the shipped code.
> If an interviewer asks "which index does ACT's code treat as newest?",
> the correct answer is **the highest index, not `i = 0`** — don't let
> having just built this exercise talk you into the opposite answer.

---

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex05_action_chunking_bc
python test_exercise.py               # tests solution.py — should be all green
SIM_IMPL=exercise python test_exercise.py   # tests YOUR attempt in exercise.py
```

Also runs under pytest: `pytest test_exercise.py` (set `SIM_IMPL=exercise` the
same way). Full suite runs in well under a minute on CPU (~4s for the
solution, dominated by the end-to-end training + closed-loop-eval test).

If running via the course's pixi environment:
```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026 && \
  (source /etc/profile.d/modules.sh 2>/dev/null; module load maxwell pixi 2>/dev/null; \
   pixi run python sim/03_coding_exercises/ex05_action_chunking_bc/test_exercise.py)
```

---

## Hints

<details>
<summary>Hint 1 — where to start</summary>

Start with `Normalizer` and `build_valid_indices` — they're pure NumPy, no
torch, and every other piece depends on them. For `build_valid_indices`,
write out `episode_ends = [5, 8, 30]`, `chunk_size = 4` by hand on paper
first: episode boundaries are `starts = [0, episode_ends[:-1]]` paired with
`episode_ends`, and each episode's last valid chunk start is
`end - chunk_size`.

</details>

<details>
<summary>Hint 2 — chunking and the policy</summary>

`ChunkDataset.__getitem__` is almost entirely: look up the flat index
`t = indices[idx]`, slice `state = states[t]` and
`action_chunk = actions[t:t+chunk_size]`, normalize both the same way, cast
to float32 tensors. For `ObstaclePolicy`, the whole model is
`Linear → ReLU → Linear → ReLU → Linear(hidden, H*A)` then
`.view(-1, H, A)` — don't overthink the architecture, the interesting part
of this exercise is the data pipeline and the execution loop, not network
design.

</details>

<details>
<summary>Hint 3 — closed loop and temporal ensembling</summary>

`rollout_policy` keeps a `queue` of pending actions. When the queue is
empty, run inference once, denormalize the whole predicted chunk, and push
every row onto the queue; then just pop-and-apply one action per control
tick. For `temporal_ensemble`, write the three-line formula directly:
`raw = exp(-k * arange(N))`, `weights = raw / raw.sum()`,
`blended = (weights[:, None] * chunks).sum(axis=0)` — the "sums to 1" and
"collapses to newest as k→∞" properties fall out of this for free, you don't
need to special-case them.

</details>

---

## Model solution walkthrough

`solution.py` follows the exact structure above. A few points worth calling
out because they're easy to get subtly wrong:

* **`compute_delta_actions` operates on position only, not the full
  goal-conditioned state.** If you difference `[x, y, goal_x, goal_y]`
  directly, `goal_x`/`goal_y` deltas are ~0 (the goal is constant within an
  episode) and your action dimensionality silently becomes 4 instead of 2,
  with two dead dimensions the network has to learn to ignore. The solution
  differences the 2-D position array only, then re-attaches the (trimmed)
  goal via `_trim_last_per_episode` to rebuild the 4-D policy input. This is
  exactly the `select_action_space` step in the real `compute_actions.py` —
  the array you *derive an action from* and the array you *feed to the
  policy as state* are not always the same array.
* **`build_valid_indices` uses `dtype=np.int64`** — mixing `int64` indices
  from this function with, say, `int32` state arrays elsewhere is a common
  silent bug source (NumPy fancy-indexing tolerates it, but downstream torch
  dtype checks may not).
* **The `Normalizer` std floor matters even in a "clean" synthetic task**:
  once the network converges, the closed-loop `rollout_policy` re-plans
  every `chunk_size` steps rather than every step; a tiny `chunk_size` (this
  solution uses `4`) sits at the sweet spot between "compounding-error-prone
  per-step regression" (`chunk_size=1`, which would still generally work
  here because the task is easy, but wouldn't scale) and "chunk so long it
  can't correct mid-flight" (`chunk_size=40`, one shot for the whole
  episode — brittle if the expert's exact deceleration profile isn't
  matched).
* **Common mistakes**: forgetting `@torch.no_grad()` inside a manual
  `evaluate` implementation (grads leak, memory grows, and worse, an
  accidental `optimizer.step()` on eval data corrupts the model); using
  `model(state)` inconsistently vs. `model.forward(state)` vs.
  `model.sample_actions(state)` when they're supposed to be the same
  computation (a subtle bug if `sample_actions` diverges from `forward` for
  a stochastic policy, which isn't the case here but is worth naming); and
  building the temporal-ensemble weights in the wrong order (oldest-first
  vs. newest-first) — the sign convention only matters if you get the
  *ordering* of `chunks_so_far` backwards relative to your weight formula,
  which the test for "collapses onto the newest chunk as k→∞" will catch
  immediately.

---

## Interview follow-up questions

**Q1: Why does action chunking help with compounding error specifically —
walk me through the mechanism.**
A: Per-step BC re-observes and re-decides every control tick, so a policy
with per-step error `ε` accumulates roughly `O(T·ε)` extra deviation over a
horizon of `T` steps in the best case, and the deviation itself pushes the
agent further out of the training distribution, which *increases* the local
error — the standard DAgger argument gives `O(T²ε)` in the worst case.
Chunking amortizes the number of *independent decision points* from `T` to
`T/H`: within a chunk, the H actions were predicted jointly from one
observation and reflect the demonstrator's actual short-horizon plan, not H
independently-decided single steps that can each drift a little. It doesn't
eliminate compounding error (you still re-plan and can still drift between
chunks) — it reduces how often the drift-and-observe loop happens, and lets
the network learn temporally coherent motion instead of instantaneous
reactions.

**Q2: How would you choose the action space — end-effector xyz deltas vs.
joint-space deltas — for a real arm?**
A: EE-space (`ee_xyz` / `ee_full` in the course's terms) is usually easier
to learn from a small demo set because it's low-dimensional, roughly
task-invariant across robot embodiments, and geometrically meaningful (the
network doesn't have to internally learn forward kinematics to relate joint
angles to where the gripper actually is). Its downside is that it needs an
IK solver in the execution loop and can behave badly near singularities or
when the desired EE motion is kinematically infeasible from the current
joint config. Joint-space is what the low-level controller actually
consumes (no IK needed at inference, so lower latency and no IK failure
mode), generalizes better to non-EE-relevant contact tasks (e.g. whole-arm
compliance), but is higher-dimensional and embodiment-specific — a
joint-space policy trained on one arm doesn't transfer to a robot with a
different kinematic chain, whereas an EE-space policy has a much better
shot. In practice: EE-space for data efficiency and multi-embodiment
learning (VLA / foundation-model settings — this is exactly why most robot
foundation models use EE actions), joint-space when you need
low-latency reactive control or precise contact-rich behavior that EE-space
plus IK can't represent cleanly (e.g. the force-controlled precision
assembly Agile Robots does).

**Q3: Why does normalization matter here, concretely — what breaks if you
skip it?**
A: Two things break. First, optimization: if one state/action dimension has
a much larger numeric range than another, the MSE loss and its gradient are
dominated by that dimension — the optimizer effectively ignores the
small-range dimensions until the large-range one is well-fit, which slows
convergence and can leave the small-range dimensions systematically
under-fit within a fixed training budget. Second, robustness: a near-constant
dimension divided by a tiny raw std (no floor) produces enormous normalized
values and gradients, which can destabilize training outright (loss spikes
or NaNs) — this is exactly why `Normalizer._safe_std` floors std at `1e-6`.
On top of that, the normalizer must be checkpointed with the model: at
deployment time you denormalize the network's output back into physical
units using the *training-set* statistics, not whatever distribution the
deployment data happens to have — this is why `train.py` in the real course
repo stores `normalizer.{state,action}_{mean,std}` inside the checkpoint
dict.

**Q4: What is "idle-data bias" and why does it matter for a BC dataset?**
A: Real teleop demonstrations contain long stretches where the operator is
barely moving — repositioning between motions, hesitating, or holding a
grasp — and these near-zero-action states are massively over-represented
relative to the decisive, task-critical motions (reaching for the object,
committing to a grasp, threading a tight clearance). A BC policy trained on
raw frequency will disproportionately learn "don't move much" as the modal
behavior, and under-fit exactly the moments where getting the action right
matters most. It also skews the `Normalizer`'s action mean/std toward
near-zero, compressing the dynamic range the network has to resolve for the
rare, large, task-critical actions. Mitigations: filter or downweight
low-motion frames before computing normalization statistics and before
building the training set, or explicitly balance the dataset by motion
magnitude / task-phase rather than by raw timestep count — the same
family of problem as class imbalance in supervised learning, except the
"class" here is temporally correlated and the demonstrator, not a labeler,
controls the imbalance.

---

## What a strong senior candidate says

This exercise is a toy version of exactly the "data-to-model pipeline" the
Agile Robots role is scoped around, so a strong answer connects it upward:

* **Data collection → curation coupling.** "The chunk-size choice isn't just
  a training hyperparameter — it constrains what data collection even needs
  to capture. If I commit to `H=16` chunks re-planned every 1.6 seconds, I
  need demonstrations that are internally consistent over that horizon; if
  my teleop operators are noisy or inconsistent at that timescale (which
  they will be — see the idle-data / hesitation issue above), I'll bake that
  inconsistency into every training chunk. I'd want a data-quality metric
  that flags high-variance sub-trajectories *before* they hit chunking, not
  after, because by the time it shows up as high validation MSE it's much
  harder to localize."
* **Val loss vs. closed-loop success rate are different signals, and I'd
  instrument both from day one.** In this exercise the gap is small because
  the task is easy, but on the real arm the course's own repo makes the
  point explicitly: `check_success` is about the cube resting in the bin,
  not about MSE. I'd treat val loss as a cheap early-stopping / regression
  signal during iteration, but gate every deployment decision on closed-loop
  success in sim first, then on a held-out real-hardware eval set — and I'd
  make sure the sim eval distribution includes the kind of distribution
  shift I actually expect at test time (the course's own adversarial
  obstacle shift is a good small-scale example of this discipline).
* **Temporal ensembling is a deployment-latency trade-off, not just an
  algorithm detail.** "On hardware, re-planning every step at `k→∞` (no
  ensembling) means every jitter in the vision/state estimate directly
  hits the actuators; a moderate `k` filters that at the cost of reacting
  slightly slower to genuinely new information. That's a real-time systems
  decision I'd tune against the actual control loop rate and the sensor
  noise floor on the deployed hardware, not just against offline metrics —
  which is exactly the kind of "how a decision at one pipeline stage
  affects outcomes at another" reasoning this role is scoped for."
* **Action-space choice is a foundation-model decision, not a per-task
  one.** "If I'm building the data pipeline that's supposed to feed a VLA
  or robot foundation model across multiple robots and tasks (per the JD),
  I'd default hard toward EE-space actions specifically because they're
  closer to embodiment-invariant — that's a data-generation-time decision
  that determines whether cross-robot / cross-task data pooling is even
  possible later, long before any model architecture choice comes into
  play."

---

## Source material

* `hw3/dataset.py` (Normalizer, build_valid_indices, SO100ChunkDataset) —
  `/data/dust/user/oezkanay/src/ethz-course-2026/hw3_imitation_learning/hw3/dataset.py`
* `hw3/model.py` (BasePolicy, ObstaclePolicy TODO) —
  `/data/dust/user/oezkanay/src/ethz-course-2026/hw3_imitation_learning/hw3/model.py`
* `scripts/train.py` (train_one_epoch/evaluate TODOs) —
  `/data/dust/user/oezkanay/src/ethz-course-2026/hw3_imitation_learning/scripts/train.py`
* `scripts/compute_actions.py` (delta-action computation) —
  `/data/dust/user/oezkanay/src/ethz-course-2026/hw3_imitation_learning/scripts/compute_actions.py`
* `hw3/eval_utils.py`, `scripts/eval.py` (closed-loop chunk execution, no
  temporal ensembling in the course repo — noted explicitly as a gap this
  exercise's `temporal_ensemble` addresses) —
  `/data/dust/user/oezkanay/src/ethz-course-2026/hw3_imitation_learning/hw3/eval_utils.py`
* Research note digest (verified against the running code) —
  `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/repo_hw3_imitation_learning.md`
* ACT paper (temporal ensembling formula, [Zhao et al. 2023, "Learning
  Fine-Grained Bimanual Manipulation with Low-Cost Hardware"](https://arxiv.org/abs/2304.13705))
  — external reference for the `temporal_ensemble` follow-up, not part of the
  course repo; the exponential-decay weighting scheme reproduced here
  matches the paper's description (label: **verified against arXiv
  abstract/description of the method**, not against the paper's released
  code, which was not consulted). Note the exercise's `i = 0 = newest`
  indexing is therefore *not* verified against, and in fact contradicts,
  ACT's actual released reference implementation (`i = 0 = oldest`) — see
  the callout in the "ACT-style temporal ensembling" section above and
  `sim/research_notes/07_evaluation_deployment_mlops.md`,
  `02_interview_questions_harvested.md`, and
  `04_data_collection_teleop_egocentric.md`.
