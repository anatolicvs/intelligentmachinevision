# ex04 — SAC core losses

**Interview framing.** This is a whiteboard-to-editor exercise for the
*Senior Robotic Learning Engineer* role at Agile Robots. The interviewer
sets it up like this:

> "SAC is our go-to off-policy algorithm whenever samples are expensive —
> real-robot fine-tuning, a residual policy on top of an impedance
> controller, RL post-training of a VLA. I've given you the network shapes
> and the update loop; you fill in the math. Think out loud, and tell me
> *why* each piece is shaped the way it is, not just what to type."

**Time budget:** 15–25 minutes.

**What a strong solution shows:**
- Correct tanh-squashed reparameterized sampling with the log-density
  (change-of-variables) correction, and can explain *why* it is needed.
- Care about which network the Bellman target reads from (target critics,
  not online critics) and why that matters for training stability.
- The double-Q "pessimism" trick (`min` of two critics), used consistently
  in both the target and the actor loss.
- Correct sign and detach discipline in the actor loss and the automatic
  temperature (alpha) loss — a very common place candidates get the sign
  backwards.
- Clean, in-place Polyak averaging for the target networks.

---

## Problem statement

Implement six building blocks of Soft Actor-Critic (SAC) in `exercise.py`:

1. `sample_with_logprob(mu, log_std)` — reparameterized tanh-squashed
   Gaussian sampling, with the log-density correction for the squashing.
2. `SACCore.compute_target_q(next_obs, rew, done)` — the SAC Bellman
   target, reading Q-values from the **target** critics.
3. `SACCore.compute_critic_loss(obs, act, rew, next_obs, done)` — mean of
   the two Q-networks' MSE losses against that target.
4. `SACCore.compute_actor_loss(obs)` — the maximum-entropy actor objective.
5. `SACCore.compute_alpha_loss(logp_new)` — the automatic-temperature
   (dual variable) objective.
6. `polyak_update(target, online, tau)` — the exponential-moving-average
   soft update used for the target critics.

Everything else (network definitions, the `SACCore.__init__` wiring, and
the composed `update()` step) is given so you can focus on the math.

---

## Background

### Why entropy regularization at all?

Standard actor-critic maximizes expected return `E[sum gamma^t r_t]`. SAC
maximizes expected return **plus** an entropy bonus:

```
J(pi) = E_{tau~pi} [ sum_t  gamma^t ( r_t + alpha * H(pi(.|s_t)) ) ]
```

`H(pi(.|s)) = E_{a~pi}[-log pi(a|s)]` is the policy's entropy at state `s`.
Two practical consequences:

- **Exploration for free.** The policy is pushed to stay stochastic instead
  of collapsing to a deterministic point estimate early, which matters a
  lot off-policy where you keep replaying old, possibly-suboptimal data.
- **Robustness / multi-modality.** A max-entropy policy tends to cover
  multiple good solutions instead of committing to one brittle mode — useful
  when the same task admits several valid strategies (e.g. multiple grasp
  approach angles).

### The squashed Gaussian and the tanh correction

The policy network outputs a **pre-squash** Gaussian `N(mu(s), std(s))`.
Actions must live in `[-1, 1]` (matching normalized actuator limits), so we
squash:

```
u ~ N(mu, std)         (raw, unbounded sample)
a = tanh(u)             (squashed action, in [-1, 1])
```

`a` is a *deterministic, differentiable* function of `u`, so its density
follows the **change-of-variables** formula for a monotone transform:

```
p_a(a) = p_u(u) * |du/da| = p_u(u) / |da/du|

log p_a(a) = log p_u(u) - log |da/du|
           = log N(u; mu, std) - log(1 - tanh(u)^2)
```

because `d(tanh(u))/du = 1 - tanh(u)^2`. Summed over independent action
dimensions:

```
log pi(a|s) = sum_i [ log N(u_i; mu_i, std_i) - log(1 - tanh(u_i)^2 + eps) ]
```

The `+ eps` (`1e-6`) guards against `log(0)` when `tanh(u)` saturates near
`+-1`. **Sampling is reparameterized** (`u = mu + std * eps_noise`,
`eps_noise ~ N(0, I)`) so gradients flow from the actor loss back through
`u` into `mu` and `log_std` — this is what makes the actor loss
differentiable without a policy-gradient / REINFORCE-style estimator.

```
        Gaussian space                 Squashed action space
    ┌───────────────────┐            ┌───────────────────────┐
    │  u ~ N(mu, std)    │  tanh(u)  │   a in (-1, 1)         │
    │  unbounded         │  ───────► │   density picks up a   │
    │  N density         │           │   |Jacobian| penalty   │
    └───────────────────┘            └───────────────────────┘
```

### Double-Q critics and the Bellman target

Two independent critics `Q1, Q2` are trained toward the same target, and
the target always uses `min(Q1, Q2)` — this counters the systematic
overestimation bias that plagues single-critic Q-learning (the max/argmax
operator is biased toward overestimated values). SAC's target additionally
subtracts the entropy term:

```
y = r + gamma * (1 - done) *
    [ min( Q1_target(s', a'), Q2_target(s', a') ) - alpha * log pi(a'|s') ]
```

with `a', log pi(a'|s')` sampled from the **current online actor**, but the
Q-values read from the **target critics** — a slow-moving copy of the
online critics (Polyak-averaged), which prevents the bootstrapped target
from chasing a rapidly-shifting Q estimate and destabilizing training.
Critic loss:

```
L_critic = 0.5 * [ MSE(Q1(s,a), y) + MSE(Q2(s,a), y) ]
```

### Actor loss

The actor is pushed to maximize `alpha * H - Q`, i.e. minimize:

```
J_pi = E_{a~pi(.|s)} [ alpha * log pi(a|s) - min(Q1(s,a), Q2(s,a)) ]
```

Actions here are **freshly sampled** from the actor (not the replay
buffer's stored action) and gradients flow through `min(Q1,Q2)` into the
actor via reparameterization — this is the "path-wise" gradient trick that
makes SAC's actor update behave like a differentiable policy improvement
step rather than a REINFORCE estimator.

### Automatic temperature (alpha)

Fixing `alpha` by hand is brittle — the right entropy level is
reward-scale- and task-dependent, and it should shrink as the policy gets
more confident. SAC instead treats `alpha` as a dual variable for the
constraint "average entropy equals a target `H_target`" (typically
`H_target = -dim(A)`, one nat of entropy in each action dimension):

```
J_alpha = E [ -log_alpha * ( log pi(a|s) + H_target ) ]
```

Gradient descent on `log_alpha` (not on `alpha` directly, which would let
it go negative) pushes entropy toward the target:

- entropy **below** target → `log pi + H_target > 0` → the loss decreases
  as `log_alpha` increases → **alpha increases**, encouraging more
  exploration.
- entropy **above** target → `log pi + H_target < 0` → the loss decreases
  as `log_alpha` decreases → **alpha decreases**, letting the policy
  sharpen.

`(log pi(a|s) + H_target)` is **detached** so this loss only touches
`log_alpha`, never the actor's parameters.

### Polyak averaging

```
theta_target <- tau * theta_online + (1 - tau) * theta_target
```

Applied after every critic update, `tau` small (course default `0.005`).
`tau=1` makes the target an exact hard copy; `tau=0` is a no-op — useful
sanity-check extremes and exactly what the tests below probe.

---

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex04_sac_losses
python test_exercise.py              # tests solution.py — should be all PASS

SIM_IMPL=exercise python test_exercise.py   # tests YOUR attempt in exercise.py
```

Also runnable under pytest: `pytest test_exercise.py -q`.

---

## Hints

<details>
<summary>Hint 1 — start with the shapes</summary>

`sample_with_logprob(mu, log_std)` takes `mu, log_std` of shape
`(..., act_dim)` and must return `action` of the same shape and `log_prob`
of shape `(...,)` — i.e. summed over the action dimension. Everything else
in `SACCore` operates on batches of shape `(B, obs_dim)` / `(B, act_dim)` /
`(B,)`. Get the reduction dimensions right first; the formulas are
straightforward once the shapes are right.

</details>

<details>
<summary>Hint 2 — the target must not leak gradients or read the wrong network</summary>

`compute_target_q` and `compute_critic_loss`'s use of it must sit inside
`torch.no_grad()` — you are computing a fixed regression target, not
something to backprop through. And it must call `self.critic_target(...)`,
never `self.critic(...)`. Everywhere else in `compute_actor_loss` you *do*
want gradients, and you *do* want the online `self.critic`.

</details>

<details>
<summary>Hint 3 — the sign in each loss follows from "minimize" phrasing</summary>

All three trainable losses (critic, actor, alpha) are written as things to
**minimize** via `.backward()` + `optimizer.step()` (standard gradient
descent). For the actor: minimizing `alpha*logp - Q` is the same as
maximizing `Q - alpha*logp`, i.e. maximizing Q while paying an entropy
penalty for being too deterministic. For alpha: work out on paper what
sign `(logp + H_target)` takes when entropy is below vs. above target, then
check that minimizing `-log_alpha * that_term` moves `log_alpha` in the
direction you want (see the Background section above for the full
derivation).

</details>

---

## Model solution walkthrough

See `solution.py`. Key points, in order of where candidates most commonly
go wrong:

1. **`rsample()`, not `sample()`.** `sample()` detaches from the
   computation graph; SAC's actor gradient depends on differentiating
   *through* the sampled action, which only `rsample()`'s reparameterization
   trick provides.
2. **Sum over the action dimension *after* subtracting the tanh
   correction**, not before — the correction term is per-dimension too
   (`log(1 - tanh(u_i)^2)` for each `i`), so it has to be applied before the
   `sum(dim=-1)`.
3. **`compute_target_q` samples the next action from the actor, but reads Q
   from `self.critic_target`.** A common bug is calling `self.critic`
   instead — this makes the target chase the same rapidly-moving network
   it is regressing against, which destabilizes training (this is exactly
   why target networks exist at all, going back to DQN).
4. **`compute_critic_loss` wraps only the target computation in
   `torch.no_grad()`**, not the Q-prediction — `q1_pred, q2_pred =
   self.critic(obs, act)` must keep gradients so the critic optimizer step
   has something to update.
5. **`compute_alpha_loss` uses `self.log_alpha`, not `self.alpha`.**
   Optimizing `log_alpha` directly with unconstrained gradient descent
   guarantees `alpha = exp(log_alpha) > 0` for free; optimizing `alpha`
   directly would need an explicit positivity constraint.
6. **Detach `(logp_new + target_entropy)` in the alpha loss.** Without the
   detach, gradients from the alpha loss would also flow into the actor
   through `logp_new`, entangling the two updates in a way the algorithm
   does not intend (the actor is only supposed to be updated by
   `compute_actor_loss`).
7. **`polyak_update` mutates `.data` in place under `torch.no_grad()`.**
   Rebinding the parameter reference (rather than copying into `.data`)
   would break the target module's parameter registration.

Common mistakes the tests are specifically designed to catch:
- Forgetting the tanh correction entirely, or getting its sign backwards
  (test: numerical Jacobian check).
- Using the online critic in the Bellman target instead of the target
  critic (test: mutate online weights, check the target is unaffected).
- Flipping the alpha-loss sign so entropy above target *increases* alpha
  instead of decreasing it (test: explicit gradient-sign check both ways).
- `tau=1`/`tau=0` edge cases in Polyak averaging (off-by-one on which
  network gets weight `tau` vs `1-tau`).

---

## Interview follow-up questions

**Q1. Why do we need the tanh correction term in the log-probability at
all — what breaks if we skip it?**
Without the correction, `log_prob` would report the density of the
*unsquashed* Gaussian sample `u`, not of the actual action `a = tanh(u)`
the environment sees. Since the entropy term `alpha * log pi(a|s)` appears
in both the critic target and the actor loss, using the wrong density
silently mis-weights the entropy bonus — worse, it does not vanish as
`std -> 0` the way it should, so the "deterministic policy = zero entropy
penalty" intuition breaks and the actor loss no longer has the interpretation
of a max-entropy objective. It is a subtle bug: everything still runs, gradients
still flow, but the policy converges to something that no longer solves the
stated maximum-entropy problem.

**Q2. Why tanh specifically, and not e.g. clipping the raw Gaussian
sample to `[-1, 1]`?**
Clipping is non-differentiable at the boundary and creates a point mass at
`+-1` (the density does not integrate correctly, and gradients vanish
exactly where clipping is active). `tanh` is a smooth, monotone bijection
`R -> (-1, 1)`, so the change-of-variables formula applies cleanly and
gradients remain well-defined everywhere, including near saturation
(that's exactly why the `+eps` guard exists — to keep the *log* of a
near-zero-but-never-zero Jacobian numerically stable, not to patch a
genuine discontinuity).

**Q3. What happens when policy entropy is above vs. below the target
entropy — walk through both directions concretely?**
Target entropy is a *desired* level, `H_target = -dim(A)` by default (hw4's
choice). If current entropy is below target (`-logp_new < H_target`, i.e.
the policy became too deterministic), `(logp_new + H_target) > 0`⁠, and
gradient descent on `J_alpha` increases `log_alpha`, so `alpha` grows,
which weights the entropy bonus in the actor loss more heavily and pushes
the policy back toward more randomness. If entropy is above target (policy
too random / not yet exploiting), the sign flips: `alpha` shrinks, letting
the policy sharpen around the higher-Q actions. It is a negative-feedback
control loop keeping entropy near `H_target` regardless of reward scale —
which is exactly why SAC's automatic temperature made it far less
hyperparameter-sensitive than the original fixed-alpha version.

**Q4. Update-to-data (UTD) ratio: how does it differ between PPO and SAC,
and why does that matter operationally?**
PPO is on-policy: each rollout batch is used for a handful of epochs (hw4:
10 epochs, minibatch 1024 out of a 2048-step rollout) and then discarded —
UTD is low and bounded by how many epochs you dare take before the policy
drifts too far from the data that generated it (that's what `target_kl`
early-stopping guards against). SAC is off-policy with a replay buffer, so
UTD is a free knob: hw4's config takes `gradient_steps=200` SAC updates
(batch 1024) per `train_freq=500` environment steps — a UTD ratio of 0.4
gradient steps per env step, tunable independently of data collection.
Pushing UTD higher improves sample efficiency (more learning signal
squeezed per real transition, valuable when samples are expensive, e.g.
real-robot teleop) but risks critic overfitting to a stale, narrow slice
of the replay buffer if pushed too far without countermeasures (e.g.
periodic network resets, as later SAC variants — RR, REDQ — do explicitly).
On a GPU-parallel simulator where rollouts are nearly free, that trade
often reverses and PPO's simplicity wins on wall-clock, which is exactly
the "sample efficiency is not wall-clock efficiency" framing from the
course's advanced-RL lecture (L11).

---

## What a strong senior candidate says

Beyond getting the math right, a senior candidate for this role connects
SAC's mechanics to the rest of the data-to-model pipeline:

- **Data collection.** SAC's replay buffer *is* its dataset — unlike
  PPO's discard-after-use rollouts, every transition SAC ever collects
  stays a candidate for future gradient steps. That means the buffer's
  provenance (which policy version, teleop vs. scripted vs. autonomous
  rollout produced each transition, and under what domain-randomization
  settings) is first-class metadata a production pipeline must track — it
  directly determines what the critic ends up regressing toward, and it is
  exactly the kind of "how a decision at one stage affects outcomes at
  another" reasoning the role calls out.
- **Data valuation.** The replay buffer is a natural place to apply data
  valuation: TD-error magnitude, advantage magnitude, or state-space
  coverage are cheap, already-computed-as-a-byproduct signals for which
  transitions are worth prioritized replay versus safe to prune — this
  generalizes directly to deciding which teleop demonstrations or
  autonomous rollouts are worth keeping in a much larger IL/VLA training
  set.
- **Sim-to-real.** Off-policy actor-critics like SAC are the right tool
  precisely when real-robot samples are expensive (residual policies on
  top of a classical impedance controller for contact-rich assembly is a
  concrete instance) — while PPO in a GPU-parallel simulator with domain
  randomization is the right tool when samples are cheap. Knowing which
  regime you're in — and being able to say why — is the systems-level
  judgment call the role is asking for, not just implementing either
  algorithm correctly in isolation.
- **Evaluation and deployment.** `act_inference` (deterministic mean
  action) vs. `act` (stochastic, entropy-regularized action for
  exploration) is not a footnote — release gates should always evaluate
  the deterministic policy, exactly the distinction hw4 encodes as
  `predict_action` vs. `sample_action`. And because SAC's actor and both
  critics are small MLPs (course default `[256, 128, 128]`), the deployed
  artifact is cheap enough to run at control rate on an embedded target —
  worth saying explicitly, since "reliable, automatic deployment on
  robotic platforms" is a stated ownership area for this role.

---

## Course files this mirrors

- `hw4_reinforcement_learning/exercises/ex4_sac.py` — `SACAgent` class:
  `compute_critic_loss`, `compute_actor_loss`, `compute_alpha_loss`,
  `soft_update_targets`, `update`.
- `hw4_reinforcement_learning/rl/networks.py` — `QNet`, `DoubleQNet`,
  `SquashedGaussianActor` (tanh-squashed sampling with the log-prob
  correction lives in `SquashedGaussianActor.act`).
- `hw4_reinforcement_learning/exercises/ex4_sac_config.py` — reference
  hyperparameters (`gamma=0.99`, `tau=0.005`, `init_alpha=0.2`,
  `target_entropy=None` → `-act_dim`, all three learning rates `3e-4`,
  MLP `[256, 128, 128]`).
- `hw4_reinforcement_learning/rl/buffers.py` — `ReplayBuffer` /
  `ReplayBatch`, the off-policy data source SAC trains from.
