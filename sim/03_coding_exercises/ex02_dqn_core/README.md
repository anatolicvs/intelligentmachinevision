# Exercise 2: DQN Core Building Blocks

**Time budget:** 15-25 minutes.

## Interview framing

> "DQN is the simplest off-policy deep RL algorithm and it shows up
> constantly as a building block or a baseline -- discrete-action policies,
> autonomous data-collection rollouts that need to explore efficiently,
> offline RL warm-starts. I want to see that you can implement its five
> moving parts from memory and that you actually understand *why* each one
> is there, not just that you can copy the update rule. Implement the five
> TODOs in `exercise.py`. We'll talk through your design choices as you go,
> then I'll ask you to reason about failure modes."

A strong solution shows:

- Correct, idiomatic PyTorch: no autograd leaking into the TD target,
  correct tensor shapes and dtypes (`.gather(1, actions)` with an
  `(batch, 1)` int64 index tensor, `done` zeroing the bootstrap term).
- Fluency narrating *why* each piece exists while coding it: the replay
  buffer decorrelates and reuses data, the target network turns a moving
  bootstrap target into a sequence of stable regressions, Double DQN
  decouples action selection from action evaluation to fight
  overestimation.
- Instinctive systems questions: "what breaks if I remove the target net?"
  "what does this cost on a real robot where samples are expensive?" That
  is the level this role operates at.

## Problem statement

Implement, in `exercise.py`:

1. `ReplayBuffer.add` / `ReplayBuffer.sample` -- a fixed-capacity FIFO
   experience buffer.
2. `QNet.forward` -- a one-hidden-layer MLP mapping states to per-action
   Q-values.
3. `take_action` -- epsilon-greedy action selection.
4. `compute_td_target` -- the vanilla DQN regression target.
5. `compute_double_dqn_target` -- the Double DQN regression target.

All five signatures already exist in the stub with full docstrings; only the
bodies (marked `raise NotImplementedError("TODO")`) need filling in. This
mirrors `hw4_reinforcement_learning/exercises/ex2_dqn.py` from the ETH
robot-learning course (there implemented for CartPole); here it runs against
a tiny, deterministic 1-D toy MDP so the test suite executes in well under a
second and every target value can be checked by hand.

## Background

### The RL problem DQN solves

Discrete-action, model-free control via the Bellman optimality equation:

```
Q*(s, a) = E[ r + gamma * max_a' Q*(s', a') ]
```

DQN approximates `Q*` with a neural network `Q_phi` and turns this into a
sequence of regression problems: pick an action, observe a transition,
regress `Q_phi(s, a)` toward `r + gamma * max_a' Q_phi(s', a')`, repeat. The
greedy policy is implicit: `pi(s) = argmax_a Q_phi(s, a)`. There is no
explicit actor network -- the "policy" is just an argmax over the learned
value function, which is why DQN only works for discrete action spaces (see
Follow-ups).

### Why two stabilizers are needed

Naively regressing `Q_phi(s,a) <- r + gamma * max_a' Q_phi(s', a')` with the
*same* network on *both* sides of the arrow, using consecutive
(correlated) online transitions, is unstable in practice -- the target
moves every time the weights move, and consecutive samples violate the i.i.d.
assumption most optimizers implicitly rely on. Two fixes:

- **Replay buffer.** Store transitions in a large FIFO buffer, sample
  random mini-batches from it. This (a) breaks temporal correlation between
  consecutive transitions in a batch, and (b) lets each transition be
  reused across many gradient steps, which is what makes off-policy
  algorithms sample-efficient relative to on-policy ones like PPO.
- **Target network.** Keep a second, slow-moving copy `phi^-` of the
  Q-network's weights (synced from `phi` every `C` steps, or via Polyak
  averaging), and compute the bootstrap target with `phi^-` instead of
  `phi`. This turns the moving-target problem into a sequence of *stable*
  supervised regressions: for `C` steps, the target is fixed, only `phi`
  moves toward it.

```
        collect (s,a,r,s',done)
              |
              v
        replay buffer D  <---------------------+
              |                                  |
        sample minibatch                          |
              |                                    |
    y = r + gamma*(1-done)*max_a' Q_{phi^-}(s',a')  |
              |                                    |
    phi <- phi - lr * grad (Q_phi(s,a) - y)^2       |
              |                                    |
    every C steps: phi^- <- phi  ------------------+
```

### Double DQN: fixing the overestimation bias

`max_a' Q_phi(s', a')` is a biased estimator of the true optimal value
whenever `Q_phi` has any estimation noise (which it always does, from
function approximation and stochastic optimization): by Jensen's
inequality, `E[max_a X_a] >= max_a E[X_a]`. Vanilla DQN uses the *same*
network to both *select* the best next action and *evaluate* it, so noise
that happens to make one action look best also inflates that action's
value estimate -- the max operator systematically picks out the noise, not
just the signal.

Double DQN (van Hasselt, Guez & Silver, 2016) decouples selection from
evaluation:

```
vanilla:    y = r + gamma * (1-done) * max_a'      Q_target(s', a')
double:     a*  = argmax_a  Q_online(s', a)
            y = r + gamma * (1-done) * Q_target(s', a*)
```

The online net picks the action; the target net scores it. Because the two
networks have different (uncorrelated) noise, the action that *looks* best
under the online net is not systematically the one the target net
overvalues, so the bias shrinks. This is a two-line change to the target
computation and nothing else about DQN changes.

## How to run

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/sim/03_coding_exercises/ex02_dqn_core
python test_exercise.py                    # tests the reference solution
SIM_IMPL=exercise python test_exercise.py   # tests your own attempt in exercise.py
```

Also runs under pytest (`pytest test_exercise.py`, optionally with
`SIM_IMPL=exercise`).

## Hints

<details>
<summary>Hint 1 (nudge)</summary>

`ReplayBuffer.add` is a one-line append to a `collections.deque(maxlen=...)`
-- the fixed-capacity FIFO behavior comes for free. `QNet.forward` is
`Linear -> ReLU -> Linear`; no activation after the second linear layer,
since Q-values are unbounded reals.

</details>

<details>
<summary>Hint 2 (more structure)</summary>

`ReplayBuffer.sample`: `random.sample(self.buffer, batch_size)` gives a
list of `(s, a, r, s', done)` tuples; `zip(*transitions)` transposes it
into five parallel tuples. Wrap the state tuples with
`np.array(..., dtype=np.float32)`.

`take_action`: draw `np.random.random()`; if it's below `epsilon`, return
`np.random.randint(action_dim)`. Otherwise build a `(1, state_dim)` tensor
on `device`, run it through `q_net` under `torch.no_grad()`, and take
`.argmax(dim=1)`.

</details>

<details>
<summary>Hint 3 (near-complete approach)</summary>

Both target functions follow the same shape: convert `rewards`/`dones` to
float tensors of shape `(B, 1)` and `next_states` to `(B, state_dim)`, then
under `torch.no_grad()`:

- `compute_td_target`: `next_q = target_q_net(next_states)`, then
  `next_q.max(dim=1, keepdim=True)` gives `(B, 1)`; combine as
  `rewards + gamma * (1 - dones) * max_next_q`.
- `compute_double_dqn_target`: `best_a = q_net(next_states).argmax(dim=1,
  keepdim=True)`, then `target_q_net(next_states).gather(1, best_a)`;
  combine the same way.

</details>

## Model solution walkthrough

See `solution.py` for the full reference implementation. Key points:

- `ReplayBuffer` stores raw numpy states, not tensors -- conversion to
  torch happens at sample/update time. This keeps the buffer
  framework-agnostic and cheap to store (no autograd bookkeeping per
  transition).
- `QNet.forward` uses `torch.relu`, not `F.relu` or a stored `nn.ReLU()`
  module, purely stylistically -- either is fine; a common mistake is
  applying ReLU after the *output* layer too, which would clip all
  negative Q-values and break value estimation for tasks with negative
  rewards (this toy MDP is exactly such a task: every non-terminal step
  is `-1`).
- `take_action` explicitly wraps the exploitation branch in
  `torch.no_grad()` -- forgetting this doesn't break correctness for a
  single call, but it silently retains the whole forward graph if the
  caller later does something with the output, wasting memory over an
  episode.
- Both target functions detach from autograd (`torch.no_grad()`), matching
  the fact that the regression target must be treated as a constant, not
  something the optimizer can push around directly. A common mistake is
  computing the target with a network that still has `requires_grad=True`
  parameters without the `no_grad()` guard -- `q_net` still trains
  correctly, because only `q_net`'s parameters are registered with the
  optimizer (`torch.optim.Adam(self.q_net.parameters(), ...)`), but
  `target_q_net`'s parameters silently accumulate a nonzero `.grad` after
  `loss.backward()` too (autograd has no way to know they're meant to be
  constant -- gradients flow to every leaf tensor with
  `requires_grad=True` that participated in the graph, not just the ones
  an optimizer happens to step). Those unused gradients are wasted
  compute and memory -- building and backpropagating through a graph
  branch nobody will ever use -- and forgetting the guard is a red flag in
  an interview because it suggests the candidate doesn't understand *why*
  the target is meant to be constant, not merely that training still
  "works" without it.
- `compute_double_dqn_target` reuses `next_states` for both networks in one
  pass; a common bug is running only one forward pass and trying to reuse
  its `argmax` against a *different* network's raw values, which silently
  produces the vanilla target instead of the double one.

## Interview follow-up questions

**Q1: Why does DQN need a replay buffer at all -- why not just train on the
current transition like TD-learning classically does?**

Two independent reasons. First, correlation: consecutive transitions from
one trajectory are highly correlated (nearby states, similar actions),
which biases each gradient step and can cause the network to overfit
locally and forget earlier regions of state space (catastrophic
forgetting). Sampling i.i.d.-ish mini-batches from a large buffer
approximates the i.i.d. assumption SGD wants. Second, sample efficiency:
each real transition (especially on a real robot, where a transition can
cost seconds of hardware time) can be reused for many gradient steps
instead of being thrown away after one online update, which is the core
efficiency advantage of off-policy methods over on-policy ones like PPO.

**Q2: Why a target network, and what breaks if you remove it?**

The regression target `r + gamma * max_a' Q_phi(s', a')` depends on the
same parameters `phi` being updated every step. Without a frozen copy, the
target itself shifts on every gradient step, so the "supervised" problem
being solved is nonstationary -- in practice this causes oscillation or
divergence, especially early when the Q-network is far from correct
(you're using bad estimates to correct other bad estimates, in a loop with
no external anchor). Freezing the target for `C` steps (or Polyak
averaging with `tau` around 0.005) turns it into a sequence of `C`-step
stable regressions.

**Q3: What does Double DQN change, and when does it matter most?**

It decouples action selection (`argmax` under the online net) from action
evaluation (Q-value lookup under the target net), removing the systematic
upward bias from taking a max over noisy estimates. It matters most in
long-horizon tasks, because the overestimation compounds through
bootstrapping: an inflated `Q(s', a')` at one step becomes part of the
target for the step before it, and the bias accumulates across the
horizon. It's essentially a free two-line fix with no extra network and no
extra hyperparameters, so there's rarely a reason not to use it over
vanilla DQN.

**Q4: When is DQN the wrong tool?**

Anytime actions are continuous, or high-dimensional discrete (e.g.
per-joint torques discretized would blow up combinatorially). DQN's policy
is `argmax_a Q(s,a)` computed by evaluating (or discretizing) every action,
which is intractable outside small discrete action sets. For continuous
control -- most real robot arms and manipulators -- the standard move is an
actor-critic method (DDPG/TD3/SAC), which learns an explicit policy network
and only ever needs `grad_a Q(s,a)` at the actor's own action, not a max
over all actions. DQN is also a poor fit when the action space is discrete
but the task is naturally goal-conditioned with sparse rewards (better
served by HER-style hindsight relabeling) or when the environment is
non-Markovian without recurrence/history stacking, since DQN assumes the
state is sufficient for both the value and the transition dynamics.

**Q5: Your training loop diverges. Walk through what you'd check.**

Systems-level triage, roughly in order of likelihood: (1) target network
never actually syncing (off-by-one in the modulo, or `count` never
incremented) -- the network is regressing against itself; (2) `done`
handling wrong sign or missing entirely, so the bootstrap term never zeroes
out at episode boundaries and value estimates blow up through fictitious
continuation past terminal states; (3) reward or state scale mismatched
with learning rate (unnormalized large rewards with a big Adam LR is a
classic instability); (4) gradient flowing through the target
(`.detach()`/`no_grad()` missing), which turns the problem into an
unconstrained one where the target itself is being minimized toward
`-inf`; (5) buffer too small relative to episode length, correlating
batches again. I'd check these with cheap diagnostics before touching
architecture: log the TD error magnitude and the max |Q| over training --
runaway |Q| growth without matching TD-error decrease almost always points
to (1) or (4).

## What a strong senior candidate says

This exercise is small on purpose, but the interviewer is really listening
for the systems connections to the pipeline this role owns:

- **Data.** Off-policy RL's replay buffer *is* a dataset with the same
  curation questions as any other training corpus: staleness (how far has
  the buffer drifted from the current policy -- cheaply monitored via the
  importance ratio `pi_new/pi_old` or effective sample size), provenance
  (which policy version and exploration noise produced each transition,
  which matters if you ever do off-policy correction), and value (TD error
  and advantage magnitude are exactly the signals prioritized replay
  already exploits, and they generalize directly into a data-valuation
  metric: which transitions are worth keeping, relabeling, or
  oversampling). A senior candidate proposes logging behavior-policy
  version and noise parameters per trajectory as first-class metadata
  precisely because it's needed downstream, not just for debugging.
- **Evaluation.** Off-policy algorithms let you evaluate the greedy policy
  at any checkpoint without collecting fresh on-policy data first (unlike
  PPO), which is valuable when evaluation itself is expensive (real
  hardware time) -- but it also means your evaluation numbers can silently
  be stale relative to what's currently deployed if you're not careful
  about which checkpoint's target network was used to log them.
- **Deployment / sample cost.** The rule of thumb from the RL literature
  the course covers: if samples are cheap (a GPU-parallel simulator, PPO
  territory) throughput dominates and replay buffers are a liability, not
  an asset; if samples are expensive (real robot arm-hours) off-policy
  methods with a replay buffer -- ideally seeded with teleop demonstrations
  -- are the right call, because every real transition should be reused
  many times, not discarded after one gradient step. Knowing which regime
  you're in, and being able to say why, is exactly the "how a decision at
  one pipeline stage affects another" reasoning this role is hired for.

## Course files this mirrors

- `hw4_reinforcement_learning/exercises/ex2_dqn.py` -- the ReplayBuffer,
  QNet, and DQN class (`take_action`, TD target inside `update`) this
  exercise is directly derived from (CartPole, not the toy 1-D MDP used
  here).
- `hw4_reinforcement_learning/exercises/ex2_dqn_config.py` -- reference
  hyperparameters (`gamma=0.99`, `buffer_size=10000`, `minimal_size=500`,
  `batch_size=64`, tunable `lr`, `epsilon`, `target_update`,
  `hidden_dim`).
- `sim/research_notes/lecture_L11_advanced_rl.md`, sections 3.2-3.3 --
  lecture-grounded derivation of the DQN loop and the Double DQN target
  (van Hasselt, Guez & Silver, 2016), including the overestimation-bias
  argument used above.
- `02_question_bank/02_reinforcement_learning.md` Q3/Q4 -- the conceptual
  companion to this exercise, covering the same replay-buffer / target-
  network / Double DQN material as Q&A rather than code. Do Q3/Q4 first to
  build the mental model, then this exercise to prove you can implement it
  under time pressure; they're deliberately meant to be read together, not
  as two independent drills on the same material.
