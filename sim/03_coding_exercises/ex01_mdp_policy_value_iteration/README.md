# Exercise 1: Tabular MDP — Policy Iteration & Value Iteration

## Interview framing

**Time budget: 15-25 minutes**, live-coding, screen-shared.

What the interviewer says, roughly verbatim:

> "Here's a small MDP: a 4x12 Cliff Walking grid. The agent starts at the
> bottom-left, the goal is at the bottom-right, and the row between them is a
> cliff — stepping into it costs -100 and ends the episode. Every other step
> costs -1. The environment is stochastic: with probability `slip_chance`
> the agent's action gets replaced by a uniformly random *other* action.
> You're given the full transition model `env.P[s][a] = [(prob, next_state,
> reward, done), ...]`. Implement policy iteration and value iteration to
> find the optimal value function and policy, then extract a greedy policy.
> After that, tell me what you'd expect to happen to the optimal path as the
> environment gets more stochastic."

This is a warm-up / calibration question for a Senior Robotic Learning
Engineer interview at Agile Robots. It is not meant to be hard algorithmically
— every senior RL/robotics candidate should have coded policy or value
iteration at some point. What differentiates a strong candidate is: (1)
correctness under time pressure, (2) getting the stochastic-transition and
terminal-state edge cases right without being reminded, and (3) reasoning
fluently about *why* stochasticity makes optimal policies more conservative
— because that same reasoning is exactly what a strong candidate would apply
to domain randomization, sim-to-real transfer, and policy evaluation under
model uncertainty in a real robot-learning pipeline.

## Problem statement

You are given `CliffWalkingEnv`, a finite MDP:

- **States**: a `nrow x ncol` grid, `state = row * ncol + col`. Default
  `nrow=4, ncol=12` (the classic Sutton & Barto Cliff Walking layout).
- **Actions**: `0=up, 1=down, 2=left, 3=right`.
- **Start**: bottom-left corner. **Goal**: bottom-right corner.
- **Cliff**: every bottom-row cell strictly between start and goal.
  Entering a cliff cell ends the episode with reward `-100`.
- **Step cost**: `-1` for every non-terminal transition.
- **Stochasticity**: with probability `1 - slip_chance` the agent's
  intended action is executed; with probability `slip_chance` it "slips"
  and one of the other three actions is executed instead, uniformly at
  random. (This mirrors real actuator/terrain slip, or teleoperation
  latency injecting the wrong command.)
- **Transition model**: `env.P[s][a]` is a list of
  `(prob, next_state, reward, done)` tuples — the full distribution over
  outcomes of taking action `a` in state `s`. The probabilities in this
  list always sum to 1.

You implement, in `PolicyIteration` and `ValueIteration` (mirroring the
course's `ex1_mdp.py` API):

1. `PolicyIteration.policy_evaluation()` — evaluate the current stochastic
   policy `self.pi` to convergence.
2. `PolicyIteration.policy_improvement()` — greedily improve `self.pi`
   w.r.t. the current `self.v`.
3. `PolicyIteration.policy_iteration()` — alternate the two above until the
   policy stops changing.
4. `ValueIteration.value_iteration()` — directly compute the optimal value
   function via the Bellman optimality backup.
5. `ValueIteration.get_policy()` — extract a greedy policy from a converged
   value function.

## Background: the concepts this exercise teaches

### Markov Decision Process (MDP)

An MDP is the tuple `(S, A, P, R, gamma)`: states, actions, a transition
distribution `P(s' | s, a)`, a reward function `R(s, a, s')`, and a discount
factor `gamma in [0, 1)`. The **Bellman equations** relate the value of a
state to the values of its successors — this is what makes dynamic
programming (DP) possible: we can compute value functions by repeatedly
applying a *local* update at every state, without ever enumerating full
trajectories.

### Bellman expectation equation (policy evaluation)

For a fixed policy `pi(a | s)`:

```
v_pi(s) = sum_a pi(a|s) * sum_{s', r} P(s', r | s, a) * [r + gamma * v_pi(s')]
```

In code, the inner sum over `(s', r)` is exactly the list
`env.P[s][a] = [(prob, next_state, reward, done), ...]`:

```
Q_pi(s, a) = sum_{(prob, next_state, reward, done) in env.P[s][a]}
                 prob * (reward + gamma * v[next_state])   # 0 if done
v_pi(s) = sum_a pi[s][a] * Q_pi(s, a)
```

**Critical edge case**: if `done` is `True` (the outcome is terminal — it
entered the cliff or the goal), you must NOT bootstrap through
`v[next_state]`; use `0` instead. A terminal state has no future return.
This is the single most common bug in this exercise: forgetting the
`done` check silently poisons the value function with garbage bootstrap
values, and because cliff states are `-100` this bug looks *plausible* at a
glance (values will still be very negative) even though it's wrong.

Policy evaluation is applied repeatedly, sweeping every state, until the
maximum change `max_s |v_new(s) - v_old(s)|` drops below a threshold
`theta`. This is a **contraction mapping** in the max-norm with modulus
`gamma < 1` (see follow-up questions below), which is why the iteration is
guaranteed to converge to a unique fixed point regardless of initialization.

### Bellman optimality equation (value iteration)

```
v*(s) = max_a sum_{s', r} P(s', r | s, a) * [r + gamma * v*(s')]
```

Identical structure to policy evaluation, except we take the **max over
actions** instead of a policy-weighted sum — there is no explicit policy
being evaluated; we are solving for the optimal value function directly.

### Policy improvement / greedy extraction

Given any value function `v` (optimal or not), the greedy policy w.r.t. `v` is:

```
pi'(s) = argmax_a Q(s, a),  Q(s, a) = sum_{s', r} P(s', r | s, a) [r + gamma * v(s')]
```

**Policy Improvement Theorem**: if `pi'` is greedy w.r.t. `v_pi`, then
`v_pi' >= v_pi` everywhere, with equality iff `pi` is already optimal. This
is why alternating evaluation and improvement (policy iteration) monotonically
improves the policy and must terminate at the optimum (finite number of
deterministic policies, monotonic non-decreasing sequence of value functions
bounded above by `v*`).

### Policy Iteration vs Value Iteration, side by side

```
Policy Iteration                          Value Iteration
-----------------                          ---------------
loop:                                      loop:
  evaluate pi to convergence  (inner loop)   v(s) <- max_a Q(s, a)   (ONE backup)
  improve pi greedily w.r.t. v                                       (implicit
  if pi unchanged: stop                                               "improvement"
                                                                       folded in)
                                            until v converges
extract pi via get_policy()  -- greedy w.r.t. final v
```

Value iteration can be seen as policy iteration with the inner evaluation
loop truncated to a *single* Bellman backup per outer sweep — you get the
`max` (implicit greedy improvement) baked directly into the value update
instead of doing full evaluation first.

### ASCII picture of the grid (`nrow=4, ncol=12`, default)

```
row0  .  .  .  .  .  .  .  .  .  .  .  .
row1  .  .  .  .  .  .  .  .  .  .  .  .
row2  .  .  .  .  .  .  .  .  .  .  .  .
row3  S  X  X  X  X  X  X  X  X  X  X  G
      ^--------------- cliff ---------^
S = start (state 36), G = goal (state 47), X = cliff (states 37-46)
```

With low `slip_chance` the optimal deterministic-MDP path hugs row 3's
boundary (go up once, walk along row 2, drop down at the end) to minimize
step count. With high `slip_chance` the optimal path retreats toward row 0
because a slip that would push you into the cliff from row 2 is much more
dangerous than a slip from row 0 (which just costs an extra -1 step or two).

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex01_mdp_policy_value_iteration
python test_exercise.py                 # tests the reference solution.py
SIM_IMPL=exercise python test_exercise.py   # tests YOUR attempt in exercise.py
```

Both also work under `pytest test_exercise.py` (set `SIM_IMPL=exercise` in
the environment first if you want pytest to test your attempt instead of the
reference solution). All tests run in well under a second and require only
`numpy` and `torch` (no mujoco/zarr/gymnasium/scipy).

<details>
<summary><b>Hint 1</b> (click to expand)</summary>

All three "compute Q-values for every action at state `s`" blocks
(`policy_evaluation`, `policy_improvement`, `value_iteration`'s inner loop,
`get_policy`) share the exact same inner computation:

```
Q(s, a) = sum over (prob, next_state, reward, done) in env.P[s][a] of
              prob * (reward + gamma * v[next_state])
```

with the one rule: if `done` is `True` for an outcome, replace
`v[next_state]` with `0` in that term (no bootstrapping past a terminal
state). Get this one snippet right and you can reuse it (mentally, or as a
helper function) in all four places.
</details>

<details>
<summary><b>Hint 2</b> (click to expand)</summary>

- `policy_evaluation`: `new_v[s] = sum_a pi[s][a] * Q(s, a)` (policy-weighted
  average), converge when `max_s |new_v[s] - v[s]| < theta`.
- `value_iteration`: `new_v[s] = max_a Q(s, a)` (no policy — take the best
  action), same convergence check.
- `policy_improvement` / `get_policy`: compute `Q(s, a)` for all actions,
  hand the resulting list to the provided tie-breaking code (it already
  turns the max-Q action set into a normalized probability row).
- `policy_iteration`: just call `self.policy_evaluation()` then
  `new_pi = self.policy_improvement()` inside the `while True` loop, then
  let the provided `np.allclose(old_pi, new_pi)` check decide when to break.
</details>

<details>
<summary><b>Hint 3</b> (click to expand)</summary>

Full pseudocode for the one inner loop you need everywhere:

```python
qsa_list = []
for a in range(env.n_actions):
    qsa = 0.0
    for prob, next_state, reward, done in env.P[s][a]:
        bootstrap = 0.0 if done else v[next_state]
        qsa += prob * (reward + gamma * bootstrap)
    qsa_list.append(qsa)
```

Then: `new_v[s] = sum(pi[s][a] * qsa_list[a] for a in ...)` for policy
evaluation, or `new_v[s] = max(qsa_list)` for value iteration, or feed
`qsa_list` straight into the provided greedy tie-breaking snippet for
`policy_improvement` / `get_policy`.
</details>

## Model solution walkthrough

See `solution.py`. Structure:

- A private helper `_q_value(env, v, s, a, gamma)` factors out the shared
  `Q(s, a)` computation described above (in an interview, writing this
  out inline four times under time pressure is completely fine — mentioning
  that you'd factor it out in production code is a good signal).
- `policy_evaluation` sweeps all states, computes
  `new_v[s] = sum_a pi[s][a] * Q(s, a)`, tracks `max_diff`, and loops until
  `max_diff < theta`.
- `policy_improvement` computes `Q(s, a)` for all actions, takes `max_q`,
  and spreads uniform probability over all `argmax` ties (already provided
  in the stub — this is intentional so candidates focus on the DP math, not
  policy bookkeeping).
- `policy_iteration` alternates the two, deep-copying `self.pi` each outer
  iteration to compare against the newly improved policy, and stops when
  they're numerically identical.
- `value_iteration` is `policy_evaluation` with `max` instead of a
  `pi`-weighted sum, and no explicit policy during the loop; it calls
  `get_policy()` once converged.
- `get_policy` is identical in structure to `policy_improvement`, just
  operating on whatever `self.v` currently holds.

**Common mistakes** (all covered by `test_exercise.py`):

1. **Forgetting the `done` bootstrap guard.** Bootstrapping through a
   terminal state's `v[next_state]` (which is never updated once you enter a
   cliff/goal state, so it silently stays close to its initial value) produces
   a value function that looks plausible but is subtly wrong. Caught by
   `test_policy_evaluation_matches_bellman_expectation` and
   `test_policy_iteration_and_value_iteration_agree`.
2. **Iterating over the wrong loop variable for outcomes.** `env.P[s][a]` is
   a list of 4-tuples, not a dict keyed by `next_state` — some candidates
   try to `for next_state, prob in ...` and get the tuple order wrong.
3. **Using `sum(qsa_list)` instead of `max(qsa_list)` in value iteration**
   (copy-pasting from policy evaluation and forgetting to change the
   aggregation). Immediately caught by `test_policy_iteration_and_value_iteration_agree`
   since VI would then converge to something resembling a uniform-random
   policy's value, not the optimum.
4. **Stopping policy iteration on `max_diff < theta` instead of "policy
   unchanged".** Superficially similar but semantically different — a
   converged value function does not imply the extracted policy has
   stabilized in general (though for this problem it usually happens to
   coincide because of the way the loop is structured); the spec explicitly
   wants the `np.allclose(old_pi, new_pi)` policy-stability check.
5. **Not handling ties in `policy_improvement`.** Already handled by the
   provided code (`np.isclose(qsa_list, max_q)`), but candidates sometimes
   overwrite it thinking they need to implement tie-breaking themselves —
   watch for them reading the provided code before writing new code.

## Interview follow-up questions

**Q1. Why do policy iteration and value iteration both converge, and does either converge faster?**

Both are instances of applying the Bellman backup operator repeatedly, and
that operator is a **gamma-contraction** in the sup-norm (see Q2), so both
converge to the unique fixed point `v*` by the Banach fixed-point theorem.
In practice: policy iteration typically converges in far fewer *outer*
iterations (each outer iteration does a full policy evaluation to
convergence, which is expensive — an inner loop of its own), while value
iteration does many cheap outer sweeps (one backup each). For small/medium
state spaces where per-sweep cost dominates, value iteration is usually
faster in wall-clock time; for state spaces where the *policy* has few
possible values (many states, few useful state-action distinctions), policy
iteration's small number of expensive-but-informative outer steps can win.
**Modified policy iteration** (truncate the evaluation inner loop to a fixed
small number of sweeps, e.g. k=5-20, instead of running it to convergence)
is the standard middle ground used in practice.

**Q2. What is a contraction mapping, and why does it matter here?**

An operator `T` is a `gamma`-contraction under a norm `||.||` if
`||T(v1) - T(v2)|| <= gamma * ||v1 - v2||` for all `v1, v2`, with
`0 <= gamma < 1`. The Bellman optimality/expectation backup is exactly such
an operator under the sup-norm (`max_s |v1(s) - v2(s)|`): each backup
mixes in a `gamma`-discounted next-state value, so any initial error in `v`
shrinks by at least a factor `gamma` every sweep. The Banach fixed-point
theorem then guarantees: (1) a unique fixed point `v*` exists, (2) repeated
application from *any* starting `v0` converges to it, and (3) the
convergence rate is geometric (`O(gamma^n)` error after `n` sweeps) — which
is why we can stop as soon as `max_diff < theta` and be confident we're
close to `v*`, not just at some arbitrary local plateau.

**Q3. Why does higher `slip_chance` make the optimal policy more conservative (stay away from the cliff)?**

Because the -100 cliff penalty dominates the -1 step cost by two orders of
magnitude, and expected value is linear in the outcome probabilities.
Walking directly along the cliff-adjacent row minimizes path length under
*deterministic* dynamics, but under a nonzero `slip_chance` every step taken
next to the cliff carries some probability of the "slip" action being
"walk into the cliff" — and even a small probability, multiplied by -100,
outweighs several extra -1 steps taken via a safer, farther route. This is
exactly a risk/expected-value trade-off: the optimal policy under the
*known* stochastic MDP is already risk-neutral-but-cliff-averse in
expectation, without needing any explicit risk-sensitivity term, purely
because of how asymmetric the reward structure is. It's the tabular MDP
analogue of a robot policy that keeps a wider safety margin from a
gripper-crushing collision zone as its actuator repeatability worsens: the
loss magnitude near failure, not just its probability, is what drives the
margin.

**Q4. How does this generalize past tabular problems (continuous states, unknown transition model)?**

The Bellman *equations* are unchanged; what breaks down is: (1) exact
tabular sweeps over all states become intractable (curse of dimensionality)
— replaced by function approximation (DQN's neural `Q(s, a; theta)`,
fitted value iteration), and (2) `env.P` is usually unknown in real robotics
— replaced by either learning a model (model-based RL, as in the course's
MBRL lecture) or by sampling-based approaches that only ever need
`(s, a, r, s')` transitions, never the full distribution (Q-learning, SAC,
PPO — all covered in hw4). The core algorithmic skeleton — Bellman backup,
greedy improvement, contraction-based convergence — is exactly the same
intuition a candidate should carry into DQN/SAC debugging: "is my target
computed correctly, does it bootstrap through terminal states correctly, is
my discount applied consistently" are the same three failure modes as in
this exercise, just wrapped in a neural network and a replay buffer.

## What a strong senior candidate says

A strong candidate does not stop at "the tests pass." They connect the toy
problem to the actual job:

- **Data collection -> policy conservativeness.** "The `slip_chance`
  experiment here is a miniature version of domain randomization in
  sim-to-real: if I train (or DP-solve) under a wider distribution of
  physical parameters — friction, actuator delay, sensor noise — the
  resulting policy becomes more conservative, exactly like the greedy path
  retreating from the cliff. That's a *design knob*, not just noise: too
  narrow a randomization range and the policy overfits to the sim's exact
  dynamics and fails to transfer; too wide and you get an overly cautious
  policy that leaves performance on the table. Choosing that range is a
  system-architecture decision that trades off collection/sim cost against
  real-world reliability — which is squarely the kind of cross-stage
  reasoning this role is about."
- **Evaluation -> reward shaping asymmetry.** "The cliff's -100 vs -1
  reward asymmetry is a stand-in for how safety-critical failure modes
  should dominate an evaluation metric in a real deployment pipeline — e.g.
  a single dropped part or a gripper collision should weigh far more in an
  automatic deployment gate than a few extra seconds of task time, and I'd
  want that asymmetry to be explicit and tunable in the eval harness, not
  implicit in how someone happened to log rewards."
- **Model-based reasoning -> deployment.** "This is exact dynamic
  programming because we're handed the full transition model. In practice I
  never have `env.P` for a real robot; I'd either fit a model (and then
  reuse this exact DP machinery on the fitted model — this is literally
  what MBRL does) or move to sample-based methods like PPO/SAC (hw4) that
  only need `(s,a,r,s')` tuples. Deciding which regime I'm in — do I trust a
  learned dynamics model enough to plan against it, or do I need to be
  model-free — is one of the first architecture calls I'd make for any new
  data-to-model pipeline stage."
- **Contraction/convergence -> production debugging.** "When a DQN or SAC
  training run diverges, the first thing I check is exactly what this
  exercise drills: is the target correctly zeroing out the bootstrap on
  `done`, is gamma applied consistently, is the update actually a
  contraction (not, say, exploding because of an unclipped double-counted
  bootstrap). It's the same three checks whether it's 48-state tabular DP or
  a VLA policy's value head."

## Course files this exercise mirrors

- `hw4_reinforcement_learning/exercises/ex1_mdp.py` — the `PolicyIteration`
  / `ValueIteration` class and method structure (attribute names, method
  signatures, docstrings, and the provided tie-breaking code) is taken
  directly from this file.
- `hw4_reinforcement_learning/envs/grid_world.py` — `CliffWalkingEnv` is a
  self-contained numpy copy of this environment, including the
  `slip_chance` stochastic-transition mechanism.
- `sim/materials` lecture `L13-Optimal_Control` (digested in
  `sim/research_notes/lecture_L13_optimal_control.md`) covers the
  model-based-optimal-control side of this same Bellman-recursion idea
  (LQR/iLQR as continuous-state analogues of this tabular DP); useful
  context if a follow-up strays toward "how would you do this with
  continuous states."
