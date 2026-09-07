# Exercise 03 -- PPO: GAE, KL, Clipped Losses, Adaptive LR

## Interview framing

**Time budget:** 15-25 minutes for the code, 5-10 minutes for the follow-up
questions below. Total: roughly a 30-minute block inside a longer technical
interview.

**What the interviewer says (paraphrased):**

> "You've told me you've implemented PPO before. Let's do the core math
> live. I'll give you the function signatures -- don't worry about the
> training loop, environment, or networks, just the pieces that make PPO
> *PPO* rather than plain policy gradient: the advantage estimator, the
> clipped surrogate loss, the clipped value loss, and the KL-driven
> learning-rate rule some implementations use instead of a hard trust-region
> constraint. I'll interrupt with a couple of edge cases as you go."

**What a strong solution shows:**
- Correct GAE backward recursion, including the `not_terminal` masking of
  *both* the bootstrap value and the recursive lambda-carry (a very common
  bug is to mask only one of the two).
- Can state without prompting that `lambda=0` collapses GAE to the one-step
  TD residual (high bias, low variance) and `lambda=1` to Monte-Carlo return
  minus baseline (low bias, high variance).
- Implements the surrogate loss as `min(ratio*A, clip(ratio)*A)`, not the
  clip term alone, and can explain why the `min` (not just the clip) is what
  keeps a corrective gradient in the "policy already moved the wrong way"
  case.
- Consistent sign conventions throughout: PPO's paper objective is
  *maximized*, every function here returns a *loss* meant for gradient
  *descent*.
- Systems framing: how this connects to a real data-to-model pipeline (data
  collection quality, sim-to-real transfer, deployment stability), not just
  "I can write the equation."

---

## Problem statement

Implement six functions in `exercise.py`, matching the reference API in
`solution.py`:

1. `compute_gae(rewards, values, dones, last_value, gamma, lam)` -> `(advantages, returns)`
2. `gaussian_kl(old_mu, old_std, mu, std)` -> scalar KL divergence
3. `clipped_surrogate_loss(logp, old_logp, advantages, clip_ratio)` -> scalar loss
4. `clipped_value_loss(values, old_values, returns, clip_ratio)` -> scalar loss
5. `entropy_loss(entropy)` -> scalar loss
6. `adaptive_learning_rate(kl, current_lr, target_kl, min_lr, max_lr)` -> new lr

All tensor ops must be implemented with `torch` only (stdlib + numpy + torch
are the only allowed dependencies). No `mujoco`, `zarr`, `gymnasium`,
`scipy`, or `pytest` imports anywhere in `exercise.py` / `solution.py`.

---

## Background: why PPO needs each of these pieces

### The problem PPO is solving

Vanilla policy gradient (REINFORCE / actor-critic) takes a step in the
direction `grad log pi(a|s) * A(s,a)`. Nothing stops that step from being
*too large* -- a single bad update can collapse the policy (e.g. drive the
Gaussian std to near zero, or push the mean into a region with terrible
reward), and because the next batch of data is collected *with the new,
possibly-ruined policy*, there is no way to recover with more data the way
there is in supervised learning. On-policy RL fundamentally cannot "just
train longer" through a catastrophic step.

TRPO's answer: solve a *constrained* optimization problem every iteration,
maximizing a surrogate objective subject to
`KL(pi_old, pi_new) <= epsilon`. Correct, but the constrained problem needs
a second-order (natural-gradient / conjugate-gradient) solver -- complex and
slow.

PPO's answer: replace the hard constraint with a *soft* penalty built
directly into the objective, so first-order SGD "just works". Two
complementary tools show up in this exercise:
- **Clipping** the probability ratio in the surrogate objective (structural,
  built into the loss).
- **Monitoring** the realized KL divergence after each update and adjusting
  the learning rate for the *next* update (a runtime safety net some PPO
  implementations, including hw4's `PPOAgent`, add on top of clipping).

### GAE: turning rewards into an advantage signal

The advantage `A(s,a) = Q(s,a) - V(s)` measures how much better action `a`
was than the policy's average action in state `s`. Two ways to estimate it
from a rollout:

```
one-step TD (lambda=0):   A_t = r_t + gamma*V(s_{t+1}) - V(s_t)      (delta_t)
Monte-Carlo (lambda=1):   A_t = (sum_{t'>=t} gamma^{t'-t} r_{t'}) - V(s_t)
```

TD has low variance (only one reward is sampled) but is biased by however
wrong `V` currently is. Monte-Carlo is unbiased but has high variance
(every future reward is sampled, all the way to the end of the buffer).
**GAE-lambda interpolates between the two** by taking an exponentially
weighted average of all n-step TD estimates:

```
delta_t = r_t + gamma * V(s_{t+1}) * (1 - done_t) - V(s_t)
A_t     = delta_t + gamma * lambda * (1 - done_t) * A_{t+1}
```

computed backward through time, with `A_T = 0` past the end of the buffer
(replaced here by bootstrapping with `last_value`, the critic's estimate at
the state one step past the final stored transition). `lambda` trades bias
for variance continuously between the two extremes above.

```
lambda:     0 -------------------------------------- 1
            TD residual                    Monte-Carlo return - V
            (biased, low var)              (unbiased, high var)
hw4 / this exercise default: lambda = 0.95  (mostly MC, some TD smoothing)
```

Two details that are easy to get wrong (and are directly tested below):
- `not_terminal = 1 - done_t` must mask **both** occurrences of a
  bootstrap: the `V(s_{t+1})` term inside `delta_t`, and the recursive
  `A_{t+1}` carry-over. Masking only the first still lets advantage
  "leak" across an episode boundary through the second.
- `returns = advantages + values` is not a separate computation, it falls
  directly out of how GAE is derived (a telescoped sum of TD residuals
  added back to `V(s_t)`); the critic is trained to regress `returns`.

### Gaussian KL: measuring how far the policy moved

For a diagonal Gaussian policy (independent per action dimension), the
closed-form KL divergence between old and new distributions, per dimension,
is:

```
KL(N(mu_old, std_old^2) || N(mu, std^2))
    = log(std / std_old) + (std_old^2 + (mu_old - mu)^2) / (2*std^2) - 0.5
```

Sum over action dimensions (independence -> KL of the joint is the sum of
per-dimension KLs), mean over the batch. This is the quantity TRPO
constrains exactly and PPO instead *monitors* to decide whether the current
learning rate is too aggressive.

### Clipped surrogate loss: the heart of PPO

```
ratio_t   = pi_new(a_t|s_t) / pi_old(a_t|s_t) = exp(logp_t - old_logp_t)
L^CLIP_t  = min( ratio_t * A_t,  clip(ratio_t, 1-eps, 1+eps) * A_t )
loss      = -mean_t( L^CLIP_t )                     (paper maximizes L^CLIP)
```

```
   A > 0                                A < 0
   objective                            objective
      |         ______                     |   ______
      |        /                           |  /      \
      |       /                            | /        \______
      |______/                             |/
      +-----------------> ratio            +-----------------> ratio
      0   1-e  1  1+e                      0   1-e  1  1+e
   flat above 1+e (no more                 flat below 1-e (no more
   incentive to increase r further)        incentive to decrease r further)
```

Why `min`, not just `clip`? Consider `A_t > 0` (a genuinely good action) but
the *new* policy has, for whatever reason, made it much *less* likely, so
`ratio_t < 1-eps`. That is a bad update that should be corrected. If the
loss used the clipped term alone, `clip(ratio_t) * A_t = (1-eps)*A_t` would
be a *constant* in that regime -- zero gradient, no correction. Because
`ratio_t * A_t < (1-eps)*A_t` here (both positive, `ratio_t` is smaller), the
`min` picks the *unclipped* branch and gradient flows to push `ratio_t` back
up. Clipping alone would silently let bad updates go uncorrected; `min`
makes the whole thing a **pessimistic lower bound** on the true
importance-sampled objective, which is what removes the incentive to game
the clip.

### Clipped value loss: the same idea for the critic

```
value_loss_unclipped = (V(s) - return)^2
V_clipped              = V_old(s) + clip(V(s) - V_old(s), -eps, eps)
value_loss_clipped     = (V_clipped - return)^2
loss                   = mean( max(value_loss_unclipped, value_loss_clipped) )
```

The critic is also being updated multiple epochs per rollout (hw4:
`n_epochs=10`) on the same fixed batch of `(obs, return)` pairs, so it can
also overfit/over-move within one PPO iteration. Clipping the *change* from
`V_old` (not the raw output) bounds how far a single PPO update can move the
value function, mirroring the actor's ratio clip. `max` (not `min`, the
opposite of the actor case) is used because we want a pessimistic
*upper* bound on the loss: clipping should never let the reported loss
under-report a genuinely large error just because a big single-step move
happened to land close to the target.

### Entropy bonus

PPO's full maximized objective is `L^CLIP - c1*L^V + c2*H[pi]` (Schulman et
al. 2017): a positive coefficient on the policy entropy `H[pi]` keeps
exploration alive and prevents the Gaussian action std from collapsing to
zero too early. As a loss to *minimize*, the entropy term flips sign:
`entropy_loss = -mean(entropy)`; the caller applies `entropy_coeff` when
assembling the total loss.

### Adaptive learning rate

hw4's `PPOAgent.adjust_learning_rate` (mirrored here as
`adaptive_learning_rate`) is a lightweight substitute for TRPO's exact
trust-region solve:

```
if kl > 2 * target_kl:          lr <- lr / 1.5      # moved too far, back off
elif 0 < kl < target_kl / 1.5:  lr <- lr * 1.5       # moved too little, speed up
else:                            lr unchanged
lr <- clip(lr, min_lr, max_lr)
```

Note the strict `kl > 0` guard on the growth branch: a degenerate KL of
exactly zero (e.g. the very first iteration, or an update with a batch that
produced no change) should not be read as "safe to speed up."

---

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex03_ppo_losses_and_gae
python test_exercise.py            # tests the reference solution.py
SIM_IMPL=exercise python test_exercise.py   # tests YOUR attempt in exercise.py
```

Also runs under pytest: `python -m pytest -q test_exercise.py`. All 22
tests run in well under a second on CPU.

---

## Hints

<details>
<summary>Hint 1</summary>

Start with `compute_gae`. Walk **backward** through time with a Python
`for` loop and a single running scalar `advantage`, since `A_t` depends on
`A_{t+1}` -- this recursion does not vectorize cleanly. For the surrogate
and value losses, remember you only ever have *log*-probabilities from the
policy, so the ratio has to go through `exp(logp - old_logp)`, never raw
probabilities directly.

</details>

<details>
<summary>Hint 2</summary>

For `compute_gae`: there are two distinct "boundary" quantities. `last_value`
bootstraps past the *very last* stored step only; `values[t+1]` bootstraps
every other step. Separately, `not_terminal = 1 - done_t` must mask **both**
the bootstrap term inside `delta_t` **and** the recursive
`gamma * lambda * A_{t+1}` term -- a `done` flag should sever the whole
advantage chain at that point, not just the value bootstrap.

For the clipped losses: compute the unclipped and clipped versions as two
full tensors first, then combine with `torch.min` (surrogate loss) or
`torch.max` (value loss) elementwise, *before* the final `.mean()`. Don't
clip first and throw away the unclipped branch -- that's the bug the "ratio
outside clip range" tests are built to catch.

</details>

<details>
<summary>Hint 3</summary>

`compute_gae`: `returns = advantages + values`, computed once at the end,
not accumulated inside the loop.

`clipped_surrogate_loss`: `loss = -(torch.min(ratio*adv, clipped_ratio*adv)).mean()`.

`clipped_value_loss`: build `value_clipped` as
`old_values + torch.clamp(values - old_values, -clip_ratio, clip_ratio)`
(clip the *change*, not `values` itself), then
`torch.max(unclipped_sq_err, clipped_sq_err).mean()`.

`adaptive_learning_rate`: a three-branch `if/elif/else` on the plain Python
float `kl` (no autograd involved), then clamp into `[min_lr, max_lr]`
regardless of which branch fired.

</details>

---

## Model solution walkthrough

See `solution.py` for the fully commented reference. Key points to narrate
out loud in an interview:

- **`compute_gae`**: single backward Python loop, `advantage` starts at 0,
  updated as `delta + gamma*lam*advantage*not_terminal`. `next_val` is
  `last_value` only at `step == num_steps - 1`, otherwise `values[step+1]`.
  `returns = advantages + values` at the end -- this is not incidental, it's
  the definition (GAE is the telescoped-TD-residual estimate of
  `Q(s,a) - V(s)`, and `Q(s,a) = A(s,a) + V(s)`).
- **`gaussian_kl`**: `.sum(dim=-1)` before `.mean()` -- sum over action
  dims first (independence), mean over batch second. Reversing the order
  gives a different (wrong) number whenever `act_dim != 1`.
- **`clipped_surrogate_loss`**: `-torch.min(...).mean()`. The single most
  common mistake here is clamping `ratio` and then never comparing back to
  the unclipped value -- that silently turns PPO back into "TRPO with a
  hard wall" and loses the corrective-gradient property discussed above.
- **`clipped_value_loss`**: clip the *change* `values - old_values`, not
  `values` directly. Clipping the raw value would clip to a fixed absolute
  range instead of a fixed *step size* from the previous prediction, which
  is a completely different (and wrong) constraint.
- **`entropy_loss`**: one line, `-entropy.mean()`.
- **`adaptive_learning_rate`**: strict `> 0` on the lower branch; clamp
  always applied, even in the unchanged branch, since `current_lr` isn't
  guaranteed to already be in bounds (e.g. warm start from a checkpoint).

**Common mistakes** (all directly caught by the test suite):
- Masking `not_terminal` only in the TD residual and forgetting it on the
  recursive advantage carry-over (`test_gae_done_severs_advantage_chain`).
- Confusing `torch.min` and `torch.max` between the actor loss (pessimistic
  lower bound -> `min`) and the critic loss (pessimistic upper bound ->
  `max`) -- they go in *opposite* directions and it's a natural place to
  slip.
- Clipping `values` directly instead of clipping `values - old_values`
  (`test_value_loss_equals_unclipped_when_change_small` catches the small
  case, `test_value_loss_equals_max_of_clipped_and_unclipped` catches the
  general case).
- Off-by-sign errors from mixing up "loss to minimize" with "objective to
  maximize" -- every gradient-sign test above exists specifically to catch
  this class of bug.

---

## Interview follow-up questions

**Q1: Why clip the ratio instead of enforcing a hard KL constraint (TRPO)?**

TRPO's constrained optimization needs a Fisher-information / natural-gradient
solver (conjugate gradient plus a line search) -- correct but slow and
fiddly to implement well, especially at scale with large networks where
computing or approximating the Fisher matrix gets expensive. PPO's clip
gives a *similar* trust-region effect (bound how far a single update can
move the policy) using only first-order SGD, so it's dramatically simpler to
implement, tune, and parallelize across many simulated environments --
which matters a lot when the simulator is the bottleneck resource rather
than gradient compute. The trade-off: clipping's trust region is only
*approximately* enforced (it's a per-sample bound on the ratio, not a
provable bound on the aggregate KL of the whole update), which is exactly
why implementations like hw4's `PPOAgent` add the KL-driven
`adaptive_learning_rate` as a belt-and-suspenders check -- if the *realized*
KL after an update still blows past `target_kl`, back off the learning rate
for the next one.

**Q2: Why does PPO discard data after each update (fully on-policy), when
off-policy methods like SAC reuse a replay buffer indefinitely?**

The surrogate objective's validity rests on the importance-sampling
approximation `E_{s~p_theta}[...] ≈ E_{s~p_theta'}[...]`, which only holds
when `pi_theta` and `pi_theta'` (and therefore their induced state
distributions) are close. PPO already stretches this by doing `n_epochs`
(e.g. 10) of minibatch updates on the *same* rollout before throwing it
away -- the clip + KL-adaptive-LR machinery in this exercise exists
specifically to keep that stretch bounded. Reusing data across
*rollouts* (i.e. treating it like a replay buffer) would mean training on
transitions from an arbitrarily stale policy, breaking the on-policy
assumption the whole method is built on and reintroducing exactly the
instability TRPO/PPO were designed to avoid. This is also the direct
consequence of the "sample efficiency vs. wall-clock" trade-off from the
advanced-RL lecture: PPO sits toward the *less* sample-efficient end of the
spectrum precisely because of this discard-after-use property, but that's
often fine when a GPU-parallel simulator can generate `n_steps` of fresh
rollout in milliseconds.

**Q3: What happens at the extremes of lambda in GAE, and when would you
pick each?**

`lambda=0` gives the one-step TD residual: low variance (bootstraps
immediately off the critic, only one reward is stochastic) but biased by
however wrong the critic currently is -- useful early in training or in very
noisy / long-horizon tasks where a Monte-Carlo return would be dominated by
noise. `lambda=1` gives the full Monte-Carlo return minus a baseline:
unbiased (as long as the baseline itself doesn't bias the *gradient*, which
subtracting any state-only baseline never does) but high variance,
especially over long rollouts or in tasks with high per-step reward noise
(e.g. contact-rich manipulation, where a single slip can swing the return).
In practice `lambda` in the `0.9-0.97` range (hw4 defaults to `0.95`) is a
sweet spot: mostly Monte-Carlo, with just enough TD smoothing to tame the
variance from the tail of long episodes.

---

## What a strong senior candidate says

A candidate who's actually run this pipeline end-to-end, not just implemented
the equations, connects the math back to the rest of the stack unprompted:

- **Data collection -> advantage estimation.** GAE quality is only as good
  as the critic `V(s)`, and the critic is only as good as the *coverage* of
  the states it was trained on. A robot policy trained mostly in a few
  "easy" regions of state space will have an overconfident, poorly
  calibrated critic in the states that matter for hard cases -- so advantage
  estimates (and hence the policy gradient signal) get noisiest exactly
  where you need them least noisy. This is a direct link from the "data
  valuation & curation" responsibility in this job (coverage, diversity,
  task relevance) to a very concrete downstream failure mode in the RL
  update itself.
- **Clip ratio / target KL as a deployment-safety knob, not just a training
  hyperparameter.** When you're eventually going to deploy a PPO-trained
  policy on real hardware (sim-to-real, or fine-tuning a VLA/foundation
  policy with RL), a policy that changes too abruptly between checkpoints is
  a real operational risk -- you can't always A/B every intermediate
  checkpoint on the robot. Tight clip ratios and target KL act as a form of
  monotonic-improvement insurance that make checkpoint-to-checkpoint
  evaluation on hardware meaningful (you're comparing similar policies, not
  a random walk).
- **Reward/critic instability is a systems problem, not just a hyperparameter
  problem.** If value loss is oscillating, the fix isn't always "lower the
  value loss coefficient" -- it can be upstream: reward scale, observation
  normalization drift as the simulator/domain-randomization distribution
  shifts, or (in a real-to-sim-to-real pipeline) a mismatch between the
  training-time reward computed in sim and what's evaluated on hardware.
  Debugging PPO in production means being willing to walk back up the whole
  data-to-model pipeline, not just retune `clip_ratio`.
- **On-policy discard-after-use vs. the cost of real-robot rollouts.** PPO's
  requirement to throw away data after `n_epochs` is cheap when rollouts
  come from a GPU-parallel simulator, but real robot teleop/autonomous
  rollout time is expensive and slow to collect. This is precisely why
  production pipelines lean on sim-to-real transfer (train the policy
  on-policy in simulation at scale, where discarding data costs nothing) and
  reserve real hardware time for evaluation and targeted fine-tuning, rather
  than trying to run PPO on-policy directly against the physical robot.

---

## Course files this exercise mirrors

- `/data/dust/user/oezkanay/src/ethz-course-2026/hw4_reinforcement_learning/exercises/ex3_ppo.py`
  -- `PPOAgent.compute_kl_mean`, `.compute_surrogate_loss`,
  `.compute_value_loss`, `.compute_entropy_loss`, `.adjust_learning_rate`,
  and the `.update()` loop that assembles them.
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw4_reinforcement_learning/rl/buffers.py`
  -- `RolloutBuffer.compute_returns`, the exact GAE-lambda backward
  recursion this exercise's `compute_gae` mirrors (note: advantage
  normalization is applied there as a separate step *after* the raw GAE
  computation, and is intentionally out of scope for `compute_gae` here).
- `/data/dust/user/oezkanay/src/ethz-course-2026/hw4_reinforcement_learning/exercises/ex3_ppo_config.py`
  -- default hyperparameters (`gamma=0.99`, `gae_lambda=0.95`,
  `clip_ratio=0.2`, `target_kl=0.01`) used as realistic defaults in the
  tests and background section above.
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/materials` (lecture
  L11, "Advanced RL Algorithms") and its digest at
  `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L11_advanced_rl.md`
  -- the TRPO -> PPO derivation (performance-difference identity,
  importance sampling, the clipped surrogate) this exercise's background
  section is built on.
