# Reinforcement Learning for Robotics — Question Bank

## How interviewers probe this area

RL questions rarely stay abstract for long. Interviewers open with a textbook check — write the Bellman equation, explain PPO's clip, derive the SAC temperature update — then pivot immediately to "put a number on it" and "what breaks downstream." The strongest signal they want is systems-level reasoning: why PPO dominates massively-parallel sim-to-real work despite being the least sample-efficient algorithm on the taxonomy (sample efficiency vs wall-clock efficiency), why SAC's automatic temperature matters more on a real robot than in sim, and why a reward-function choice made at collection time becomes an evaluation-time artifact stages later. Expect follow-ups that probe whether the candidate has actually implemented these algorithms (buffer management, target-network staleness, the tanh log-prob correction, GAE's backward recursion) rather than only read about them, and expect at least one question that forces a classical-control-vs-RL decision under a hardware-time budget, because that trade-off is the spine of this job.

---

## Q1. Walk me through policy iteration and value iteration on a tabular MDP. When would you prefer one over the other?

### What is being probed
The MDP formalism (Bellman expectation vs optimality), the convergence argument, and whether the candidate reasons about compute trade-offs rather than reciting pseudocode.

### Strong answer
An MDP is `(S,A,P,r,gamma)`. Policy iteration alternates: policy evaluation solves `V^pi(s) = sum_a pi(a|s) sum_{s',r} p(s',r|s,a)[r + gamma V^pi(s')]` to a fixed point, then policy improvement sets `pi'(s) = argmax_a Q^pi(s,a)`. Value iteration instead applies the Bellman *optimality* backup directly, `V_{k+1}(s) = max_a sum_{s',r} p(s',r|s,a)[r+gamma V_k(s')]`, and extracts the greedy policy only at the end. Both converge because the Bellman operator is a `gamma`-contraction in sup-norm (Banach fixed point); policy iteration's policy sequence is monotone non-decreasing and terminates in finitely many steps since there are finitely many deterministic policies.

Trade-off: each policy-iteration outer step is expensive (full evaluation) but few outer steps are usually needed; value iteration is cheap per sweep but needs more sweeps, and is what you use once `|S|` is large or you only need the optimal policy once. `hw4_reinforcement_learning/exercises/ex1_mdp.py` implements both on `envs/grid_world.py`'s stochastic `CliffWalkingEnv` (`n_states=48`, `n_actions=4`, `env.P[s][a]=[(prob,next_state,reward,done),...]`), default `gamma=0.9`, `theta=1e-3`. I'd use value iteration for large state spaces or a one-shot optimal policy; policy iteration when I need well-calibrated intermediate value estimates, e.g. as a warm-started terminal cost for an MPC horizon.

### Follow-ups
- **Why does policy iteration terminate finitely but value iteration doesn't in general?** Finitely many deterministic policies exist; each improvement step strictly increases `V^pi` somewhere or the policy is already optimal. Value iteration only guarantees convergence in the limit.
- **What if `gamma=1`?** The contraction breaks; value iteration may not converge without an absorbing/episodic structure.
- **Continuous state space?** Function approximation — the jump to DQN (Q3) and policy gradients (Q5).

### Red flags
Conflating policy evaluation with value iteration; not knowing both need `gamma<1` for the contraction guarantee.

### Teach yourself
`V^pi(s)=sum_a pi(a|s) sum_{s',r} p(s',r|s,a)[r+gamma V^pi(s')]` (evaluation). `V*(s)=max_a sum_{s',r} p(s',r|s,a)[r+gamma V*(s')]` (optimality). Both operators are `gamma`-contractions, guaranteeing a unique fixed point and geometric convergence at rate `gamma`.

### Difficulty
Junior

---

## Q2. Why does RL discount future reward, and how does `gamma` interact with reward *scale*, not just reward shape?

### What is being probed
`gamma` as more than a default value — the finite-return/contraction role, the effective-horizon heuristic, and the systems trap where a reward redesign silently invalidates hyperparameters tuned for the old scale.

### Strong answer
Discounting keeps `sum_t gamma^t r_t` finite for long-horizon tasks, encodes "sooner is better," and gives the Bellman operator its contraction property (`gamma<1`). Effective horizon `~1/(1-gamma)`: at `gamma=0.99` roughly 100 steps matter. hw4 uses `gamma=0.99` for PPO/SAC/DQN against ~30-100-step episodes on the SO-100 tracking env, so nearly the whole episode's future reward matters at every step — appropriate when you want early, not just eventual, convergence to the target.

The scale interaction is the part candidates miss: value magnitude scales roughly as `reward_magnitude/(1-gamma)`. hw2 ex3's spec reward (`exp(-2*err)+sparse(0.005)`, bounded near `[0,2]`) versus hw4's actual `so100_mdp_utils.py` reward (four stacked threshold bonuses plus `exp(-10*err)` minus a velocity penalty, achievable total near 2.4) changes the achievable per-step reward, which at `gamma=0.99` inflates value targets by roughly the same factor. In PPO this shifts the balance between `value_loss_coeff` (hw4 uses a deliberately small `0.01`) and the policy surrogate; in DQN/SAC it inflates TD targets outside the network's well-initialized range. Any reward redesign should come with a re-check of loss coefficients and value-network scale, not just a redesign of the reward shape.

### Follow-ups
- **Genuinely infinite-horizon task needing urgency?** Average-reward formulation, or a small per-step living-cost penalty rather than discounting.
- **Does `gamma` change the optimal policy?** Yes — different `gamma` can induce genuinely different optimal policies, so it's a task-design choice, not just a stabilizer.
- **Relation to GAE's `lambda`?** Separate knob — `gamma` discounts the objective, `lambda` trades bias/variance in the advantage estimator (Q6).

### Red flags
"`gamma` is just for stability" with no finite-return/contraction argument; treating reward redesign as independent of tuned value-scale hyperparameters.

### Teach yourself
`G_t=sum_k gamma^k r_{t+k+1}`. Effective horizon `~1/(1-gamma)`. `|V|~r_max/(1-gamma)`. Contraction: `||T(V1)-T(V2)||_inf <= gamma||V1-V2||_inf`.

### Difficulty
Junior

---

> **Pairs with:** `03_coding_exercises/ex02_dqn_core` implements exactly what
> Q3/Q4 below ask about (replay buffer, target network, Double DQN target).
> Use this Q&A to set up the mental model first, then do the coding
> exercise to prove you can implement it under time pressure -- not as two
> independent drills on the same material.

## Q3. Why does DQN need a replay buffer and a target network? What breaks if you remove each one?

### What is being probed
Mechanistic understanding of the deadly triad (function approximation + bootstrapping + off-policy data), not just naming the two stabilizers.

### Strong answer
Naive fitted Q on the online stream has two failure modes: consecutive transitions are correlated, biasing minibatch gradients; and the regression target `r+gamma*max_{a'}Q_phi(s',a')` depends on the same parameters being updated, so it's a moving target — combined with bootstrapping and off-policy data this is the deadly triad, with no general convergence guarantee.

`ex2_dqn.py`'s `ReplayBuffer` (a `collections.deque`) decorrelates updates and enables reuse; remove it and you get correlated, single-use gradients. The target network — copied from `q_net` every `target_update` steps (default 10) — freezes the bootstrap target for a block of updates, turning each block into an ordinary regression problem; remove it and the target moves every step, typically showing up as a loss that oscillates around a constant or Q-values diverging. Both are cheap fixes for a fundamentally hard theoretical problem; in production I'd add gradient clipping, a Huber loss (hw4 uses plain MSE, more outlier-sensitive), and track the TD-error histogram, not just the mean loss.

### Follow-ups
- **`target_update` trade-off?** Small = less staleness but more instability; large = stable but slower to reflect improvement; Polyak averaging (SAC's `tau`) smooths this continuously.
- **Why sample uniformly?** Approximates i.i.d.-ness with equal reuse; prioritized replay (`prop to |TD error|^alpha`, importance-weight corrected) focuses compute on informative transitions.
- **`minimal_size` too low?** Sampling from a near-empty buffer reintroduces correlation.

### Red flags
"Target network prevents overfitting" (wrong mechanism); missing that the replay buffer's main job is decorrelation, not just reuse.

### Teach yourself
Target: `y_i = r_i + gamma*max_{a'}Q_{phi^-}(s'_i,a')*(1-done_i)`. Loss: `mean_i(Q_phi(s_i,a_i)-y_i)^2` (semi-gradient — no grad through `phi^-`). Every `C` steps: `phi^- <- phi`. Deadly triad = {function approximation, bootstrapping, off-policy data}.

### Difficulty
Junior/senior

---

## Q4. `ex2_dqn.py`'s target is `r + gamma*max_a' Q_target(s',a')` — vanilla DQN, not Double DQN. What failure mode does that cause, and how do you fix it?

### What is being probed
Precise understanding of overestimation bias (not just "DQN overestimates"), the one-line Double DQN fix, and judgment about when it matters.

### Strong answer
Using the same network to select `argmax_a' Q(s',a')` and evaluate it means noisy overestimates get selected preferentially (`E[max_i Q_i] >= max_i E[Q_i]` for noisy `Q_i`). Because DQN bootstraps, this overestimated target becomes the next training target, compounding over horizon length; symptoms are unstable training or a policy overconfident about barely-sampled actions. Double DQN (van Hasselt et al. 2016) decouples selection from evaluation: `y_i = r_i + gamma*Q_{phi^-}(s'_i, argmax_{a'}Q_phi(s'_i,a'))`. Since `phi` and `phi^-` make somewhat independent errors, this largely removes the systematic bias. The fix in `ex2_dqn.py` is one line inside `update()`'s no-grad block: compute `next_actions = q_net(next_states).argmax(dim=1,keepdim=True)`, then gather from `target_q_net` at those indices instead of taking `target_q_net(...).max(1)[0]`.

Whether it matters here depends on action-space size: CartPole's 2 actions give the `max` little room to exploit noise, so the bug may be nearly invisible in this exercise's own evaluation. It matters far more on any larger discrete action space (discretized joint torques, a hybrid discrete/continuous controller) — exactly the case I'd flag before it costs a week of "why won't this converge" debugging on a harder task.

### Follow-ups
- **How to verify the bias empirically?** Compare predicted `Q(s,a)` to Monte-Carlo returns from eval rollouts; a persistent positive gap is the signature.
- **Does Double DQN fully solve it?** No — reduces, doesn't eliminate, since `phi^-` is a delayed copy of `phi`.
- **Combine with other extensions?** Prioritized replay and dueling networks are the next cheapest additions for a discrete-action production system.

### Red flags
Can't write the one-line fix; claims the fix always matters regardless of action-space size.

### Teach yourself
Vanilla: `y=r+gamma*max_{a'}Q_target(s',a')`. Double DQN: `y=r+gamma*Q_target(s',argmax_{a'}Q_online(s',a'))`.

### Difficulty
Senior

---

## Q5. Derive the policy gradient theorem, and explain how you'd reduce its variance for a robot-arm reaching task.

### What is being probed
Can the candidate re-derive `grad J` from the log-derivative trick, and do they know why reward-to-go and a learned baseline are *exact*, not approximate, variance reductions.

### Strong answer
`J(theta)=E_{tau~p_theta}[R(tau)]`, `p_theta(tau)=p(s_1)prod_t pi_theta(a_t|s_t)p(s_{t+1}|s_t,a_t)`. Using `grad p = p*grad log p`: `grad J = E_tau[R(tau)*grad log p_theta(tau)]`. Only `sum_t log pi_theta(a_t|s_t)` in `log p_theta(tau)` depends on `theta` — dynamics and the initial-state distribution drop out — giving `grad J = E[R(tau)*sum_t grad log pi_theta(a_t|s_t)]`, model-free since no dynamics model is needed.

REINFORCE's raw estimator is high-variance because `R(tau)` weights every log-prob term, including actions taken before rewards they can't have caused. Two exact, unbiased fixes: reward-to-go `Q_hat(s_t,a_t)=sum_{t'>=t}r_{t'}` (causality — dropping past-reward terms is exact, not approximate); and a baseline `b(s_t)` (usually a learned `V_phi`), since `E_{a~pi}[grad log pi(a|s)]=0` for any state-only `b(s)`, so subtracting it changes only variance. For the SO-100 arm, the dense reward already helps variance a lot versus a sparse-only signal. On top I'd use GAE (Q6) as the practical advantage estimator, normalize advantages per batch, and rely on enough parallel rollouts per update (hw4 PPO: `n_steps=2048`) that the Monte-Carlo estimate is low-variance before any further tricks.

### Follow-ups
- **Why is baseline subtraction unbiased?** `E_{a~pi}[b(s)*grad log pi(a|s)] = b(s)*grad_theta(1) = 0`.
- **Why `V_phi` over a constant baseline?** Adapts to states with inherently higher-variance returns.
- **Link to actor-critic?** Actor-critic swaps the Monte-Carlo `Q_hat` for a lower-variance, biased TD estimate — exactly what GAE's `lambda` parameterizes continuously.

### Red flags
Cannot derive the log-derivative trick; calls baseline subtraction "approximate."

### Teach yourself
`grad_theta J = E_tau[R(tau)*sum_t grad_theta log pi_theta(a_t|s_t)]`. Reward-to-go + baseline form: `grad J ~ (1/N)sum_i sum_t grad log pi_theta(a_t^i|s_t^i)*(Q_hat(s_t^i,a_t^i)-b(s_t^i))`.

### Difficulty
Junior/senior

---

## Q6. Explain GAE's bias-variance trade-off. How would you tune `lambda` differently for contact-rich insertion vs free-space reach?

### What is being probed
GAE as an interpolation family, and the senior differentiator: reasoning about how task dynamics should change the tuning.

### Strong answer
`delta_t = r_t+gamma*V(s_{t+1})-V(s_t)`. One-step advantage (`lambda=0`) has low variance but is biased by `V`'s current error; Monte-Carlo advantage (`lambda=1`) is unbiased but accumulates variance from every future reward. GAE interpolates: `A_t^GAE = sum_l (gamma*lambda)^l * delta_{t+l}`.

hw4's `ex3_ppo_config.py` uses `gae_lambda=0.95`, the PPO-paper default. For **free-space reach** (smooth dynamics, dense reward, `V` should fit well) I'd push `lambda` higher (0.97-0.99) — leaning on Monte-Carlo-like returns costs little bias and buys lower variance from early, noisy value bootstraps. For **contact-rich insertion** (discontinuous dynamics at contact onset, reward that can jump under domain randomization) I'd push `lambda` lower (0.85-0.9), accepting more bias to damp the variance a single stochastic contact event injects into the summed return. The empirical proxy either way: value-function explained variance on held-out rollouts — low explained variance argues for lower `lambda` until the critic catches up, regardless of task type.

### Follow-ups
- **`lambda` vs `gamma`?** `gamma` discounts the objective; `lambda` is purely an estimator-design choice, tunable independently.
- **Badly mis-scaled value function (e.g. after a reward redesign)?** Low `lambda` amplifies the resulting bias.
- **Efficient computation?** Backward recursion `A_t = delta_t + gamma*lambda*(1-done_t)*A_{t+1}`, `O(T)`.

### Red flags
Doesn't know `lambda=0`/`lambda=1` are the named special cases; treats `lambda` as a fixed universal constant.

### Teach yourself
`A_t^GAE = sum_{l=0}^inf (gamma*lambda)^l*delta_{t+l}`, backward form `A_t=delta_t+(gamma*lambda)(1-done_t)A_{t+1}`, `A_T=0`.

### Difficulty
Senior

---

## Q7. Write PPO's clipped surrogate objective and explain why it needs both `min` and `clip`.

### What is being probed
Deep understanding: most candidates can recite "clip the ratio" but can't explain why clip-only is a broken objective.

### Strong answer
`r_t(theta')=pi_theta'(a_t|s_t)/pi_theta(a_t|s_t)`. `L_t^CLIP = min(r_t*A_t, clip(r_t,1-eps,1+eps)*A_t)`, `eps=0.2`. This comes from the performance-difference identity `J(theta')-J(theta)=E_{tau~p_theta'}[sum_t gamma^t A^{pi_theta}]`, approximated by importance-sampling the action distribution (exact) and swapping the state distribution from `p_theta'` to `p_theta` (valid only when the policies are close — the trust region TRPO enforces with a hard KL constraint).

Clip-only is broken: if `A_t>0` but `r_t<<1-eps` (a good action made much less likely), the clipped branch is a flat constant with zero gradient — no signal to correct exactly the harmful direction. The `min` fixes this: in that regime the unclipped `r_t*A_t` is smaller, so `min` selects it, giving a nonzero gradient pulling `r_t` back toward 1. Symmetrically for `A_t<0`. Clip alone only "wins" (zeros the gradient) in the direction that would over-reward an already-improving ratio past the trust region; the `min` guarantees bad-direction ratios are never silently ignored, making `L^CLIP<=r_t*A_t` a pessimistic lower bound. `ex3_ppo.py`'s `compute_surrogate_loss` implements exactly this with `clip_ratio=0.2`.

### Follow-ups
- **Monitoring signal?** Clip fraction should be a few percent to ~20-30%, not 0% or ~100%.
- **What does PPO tolerate that vanilla PG can't?** Multiple epochs of minibatch SGD on the same batch, since the clip keeps `r_t` near 1.
- **PPO-Penalty vs PPO-Clip?** Adaptive-KL penalty vs hard clip; clip performs at least as well with fewer moving parts, though hw4 actually blends both ideas (Q8).

### Red flags
Only mentions the clip, can't explain the `min`'s role via the sign-of-advantage case analysis.

### Teach yourself
`L_t^CLIP = min(r_t*A_t, clip(r_t,1-eps,1+eps)*A_t)`. Property: `L^CLIP <= r_t*A_t`.

### Difficulty
Senior

---

## Q8. `ex3_ppo.py` combines a hard clip, a KL-based adaptive learning rate, and value-loss clipping. Why all three?

### What is being probed
Familiarity with practical, beyond-the-paper PPO stabilizers.

### Strong answer
Three mechanisms, three failure modes. The **clipped surrogate** (Q7) bounds per-sample ratio drift. **KL-adaptive LR**: `compute_kl_mean` computes closed-form Gaussian KL per action dim, `KL=log(std/old_std)+(old_std^2+(old_mu-mu)^2)/(2*std^2)-0.5`, and `adjust_learning_rate` shrinks LR (`/1.5`) if `kl>2*target_kl`, grows it (`*1.5`) if `kl<target_kl/1.5`. This is a batch-level trust-region signal on top of the per-sample clip: it throttles the whole epoch's update if the aggregate policy drifts too fast, which the per-sample clip alone doesn't constrain. hw4's `target_kl=0.01` is tight, appropriate for a lower-dimensional, physically-constrained continuous-control task where large jumps risk infeasible joint targets. **Value-loss clipping**: `max((V-ret)^2, (V_clipped-ret)^2)` with `V_clipped = old_V + clamp(V-old_V, -clip_ratio, clip_ratio)`, mirroring the policy clip's pessimistic-bound logic to stop the critic taking one destabilizing step on an outlier minibatch.

Together they protect three different things: individual sample contributions (clip), the aggregate step across epoch reuse (adaptive LR), and the critic's own stability (value clip) — the vanilla paper's clip-only recipe is tuned for large, noisy locomotion batches, not necessarily a small single-arm reaching setup.

### Follow-ups
- **Entropy bonus's separate role?** Prevents `log_std` collapsing prematurely; hw4's `entropy_coeff=0.005` is small but nonzero.
- **Clip-only with fixed LR and no early stopping?** Multi-epoch reuse can still push the aggregate policy far even with per-sample clipping active each epoch.
- **Standard PPO or a variant?** A hybrid of PPO-Clip and PPO-Penalty's adaptive-`beta` idea, plus OpenAI-baselines-style value clipping — worth naming explicitly.

### Red flags
Only discusses the ratio clip, unaware of value clipping or KL-adaptive LR.

### Teach yourself
Gaussian KL (per-dim, summed): `KL=log(sigma_q/sigma_p)+(sigma_p^2+(mu_p-mu_q)^2)/(2sigma_q^2)-0.5`. Value clip as above.

### Difficulty
Senior

---

## Q9. Explain SAC's max-entropy objective end to end, why temperature is learned, and what target entropy you'd set for a 6-DoF arm.

### What is being probed
Derivation-level fluency plus concrete judgment on a target-entropy choice.

### Strong answer
`J(pi)=sum_t E[r(s_t,a_t)+alpha*H(pi(.|s_t))]`, soft value `V(s)=E_{a~pi}[Q(s,a)-alpha*log pi(a|s)]`, critic target `y=r+gamma*(1-done)*[min_i Q_{phi_i'}(s',a')-alpha*log pi(a'|s')]` with `a'` freshly sampled from the current actor (not from the buffer — the target needs the on-policy value of `s'` under the *current* policy). Actor minimizes `E[alpha*log pi_theta(a|s)-min_i Q_{phi_i}(s,a)]` via reparameterization. Entropy keeps exploration alive without external noise and biases the policy toward staying stochastic where actions are near-equally good.

Fixed `alpha` is hard to get right since the correct weight depends on reward scale and changes over training. Automatic tuning treats `alpha` as a dual variable: `J(alpha)=E[-log_alpha*(log pi_theta(a|s)+H_target)]` — below-target entropy pushes `log_alpha` up, above-target pushes it down. Default `H_target=-dim(A)`; for the SO-100 arm's `action_dim=6` that's `-6` (hw4's `ex4_sac_config.py` falls back to exactly this). I'd start there and watch `alpha`'s trajectory: it should decrease over training as the policy sharpens; if it plateaus high, the target may be too ambitious for a task this constrained (single reachable region, joint limits), and I'd try a less negative target (`-4` to `-5`).

### Follow-ups
- **Why resample `a'` from the current actor?** The target needs `Q^pi(s',a')` under the current policy, not whatever the old behavior policy did when the transition was collected.
- **Why twin critics + `min`?** Same overestimation-bias motivation as Double DQN.
- **At deployment?** Use the deterministic mean action (`predict_action`), not the stochastic training-time sample.

### Red flags
Can't state the soft Bellman backup; doesn't know automatic temperature tuning exists or the `-dim(A)` heuristic.

### Teach yourself
Critic target: `y=r+gamma*(1-done)*[min_i Q_i'(s',a')-alpha*log pi(a'|s')]`. Actor loss: `E[alpha*log pi_theta(a|s)-min_i Q_{phi_i}(s,a)]`. Temperature loss: `E[-log_alpha*(log pi_theta(a|s)+H_target)]`, `H_target=-dim(A)`.

### Difficulty
Senior

---

## Q10. SAC squashes samples through tanh. Why, and what breaks if you forget the log-probability correction?

### What is being probed
A subtle, common bug: the change-of-variables correction for a bounded action space.

### Strong answer
Actions are bounded (`[-1,1]`), but a Gaussian has unbounded support. `SquashedGaussianActor` samples `u~N(mu,sigma)` then `a=tanh(u)`. Change of variables gives `log pi(a|s) = log N(u;mu,sigma) - sum_j log(1-tanh(u_j)^2)`, since `d(tanh u)/du=1-tanh(u)^2`. `ex4_sac.py` implements this exactly (with a `1e-6` guard against `log(0)`).

Skip it and two things break silently. First, the entropy term `alpha*log pi(a|s)` — used in both the critic target and the actor loss — now measures the unsquashed distribution's entropy, not the true bounded-action policy's; near saturation (`|a|` close to 1) the true squashed density diverges while the raw Gaussian density stays finite, so the missing correction under-penalizes exactly the saturating actions, biasing the policy toward joint-range extremes and corrupting the automatic-temperature loop (Q9), which is now chasing the wrong entropy estimate. Second, the critic's Bellman target is directly corrupted by the same error — a training-dynamics bug, not just a monitoring inaccuracy.

### Follow-ups
- **Why not clip instead of squash?** Clipping creates a discontinuous density with a probability atom at the boundary; reparameterized gradients handle this poorly, and tanh gives a smooth, everywhere-differentiable bijection.
- **Deterministic eval action?** `act_inference` squashes the mean directly: `tanh(mu)`.
- **Does PPO's `GaussianActor` need this too?** No — hw4's PPO actor samples raw and only clips post-hoc for execution, using the unclipped log-prob in the surrogate, a different (and slightly inconsistent) design than SAC's squashing.

### Red flags
Can't state the change-of-variables formula; misses that the missing correction corrupts both actor loss and critic target.

### Teach yourself
`u~N(mu(s),sigma(s))`, `a=tanh(u)`. `log pi(a|s) = log N(u;mu,sigma) - sum_j log(1-a_j^2)`.

### Difficulty
Senior

---

## Q11. On-policy vs off-policy — give the real trade-off, then compute the UTD ratio implied by the hw4 SAC config.

### What is being probed
The mechanistic reason behind the trade-off, plus the ability to read a config and compute a systems-relevant derived quantity.

### Strong answer
On-policy (PPO) needs data from (approximately) the current policy, because once `theta'` drifts too far the trust-region approximation (Q7) breaks; batches are reused for a bounded number of epochs then discarded. This costs sample efficiency but buys simplicity and massive parallelism, which is why PPO dominates GPU-parallel sim-to-real work despite sitting at the least sample-efficient end of the spectrum (model-based > off-policy Q > actor-critic > on-policy PG > evolutionary, per CMU L11) — sample efficiency and wall-clock efficiency are different axes.

Off-policy (SAC/DQN) trains on any buffered transition because the Bellman regression target is valid regardless of behavior policy, as long as the next-action term is re-evaluated under the current policy. This buys sample efficiency at the cost of deadly-triad risk and staleness management — the right regime when samples are expensive (real robot hours).

UTD ratio = gradient updates per environment step. hw4's `ex4_sac_config.py`: `train_freq=500`, `gradient_steps=200`, so `UTD=200/500=0.4`. That's conservative relative to RLPD-style setups (UTD up to ~20) that deliberately over-fit a small buffer of expensive real-robot transitions using LayerNorm critics and ensembles to stay stable (Q14) — reasonable here since MuJoCo env-steps are cheap and pushing UTD higher would mostly cost wall-clock time for little gain. On a real robot I'd raise UTD substantially and add those stabilizers.

### Follow-ups
- **Failure mode of high UTD without RLPD-style fixes?** Critic overfits the small current buffer ("primacy bias"), corrupting the actor.
- **PPO analogue of UTD?** `n_epochs*(n_steps/mini_batch_size)`, bounded by clip tolerance rather than staleness.
- **Default for the SO-100 task?** PPO, given cheap GPU sim and dense reward; SAC if moving to expensive real-hardware fine-tuning.

### Red flags
Cannot state why off-policy reuse is valid (re-evaluated next action); can't compute UTD from the config.

### Teach yourself
UTD `= gradient_steps / env_steps_between_updates`. Off-policy validity: the Bellman target for `s'` uses the action the *current* policy would take, not the one the buffer's behavior policy took.

### Difficulty
Senior

---

## Q12. `hw4`'s actual reward (`so100_mdp_utils.py`) differs from `hw2` ex3's spec docstring. Compare them against reward-design principles.

### What is being probed
Careful reading of the actual code vs the docstring, and applied knowledge of potential-based shaping and reward hacking.

### Strong answer
hw2's spec: `dense=exp(-2*err)`, `sparse=1.0 if err<0.005 else 0`, summed — clean dense-plus-sparse-bonus, gradient everywhere plus a crisp bonus for the tight tolerance. hw4's actual `compute_reward` is materially different: `exp(-10*err)` (much sharper, nearly saturated by `err~0.3-0.4`, versus the spec's usable gradient out to `err~1-2`), four stacked threshold bonuses (`+0.2/+0.2/+0.5/+0.5` at decreasing thresholds, total near-perfect reward `~2.4`), minus a velocity penalty `-0.01*max(qvel)^2` that the hw2 spec explicitly excludes.

The staged bonuses act as an implicit curriculum (sub-goals at 10cm/5cm/2cm/5mm), easing credit assignment from scratch, but are *not* strictly potential-based in Ng et al.'s (1999) sense (`F(s,s')=gamma*Phi(s')-Phi(s)`, the only shaping form provably preserving the optimal policy) — a threshold function of current error isn't a state-potential difference, though the risk here is low since all terms are monotonically aligned with lower error. The velocity penalty is a genuine reward-hacking risk: if weighted too high relative to tracking terms, the policy could learn to barely move rather than track accurately; at `-0.01` against dense rewards of order 1-2 it's currently minor, but I'd log the two components separately, not just the summed scalar, to catch that trade-off drifting.

### Follow-ups
- **Why staged bonuses over a single sparse threshold from scratch?** Sparse-only can leave near-zero signal if the policy never reaches the tight tolerance by chance; staged thresholds guarantee some signal progressively.
- **Failure mode of the sharper `exp(-10*err)`?** Vanishing gradient for large early-training errors, relying on the staged bonuses or exploration to bootstrap.
- **Validating no reward hacking?** Track tracking-error and joint-velocity distributions separately across checkpoints; low peak velocity paired with plateauing accuracy is the signature.

### Red flags
Assumes the two files implement the same reward; doesn't know potential-based shaping's optimal-policy-invariance guarantee.

### Teach yourself
Potential-based shaping: `F(s,s')=gamma*Phi(s')-Phi(s)` preserves the optimal policy for any `Phi`; any other shaping form can change it.

### Difficulty
Senior

---

## Q13. You have a GPU-parallel MuJoCo simulator and need to train a manipulation policy for the SO-100 arm from scratch. Algorithm, reward, randomization, and validation before touching hardware.

### What is being probed
System-design fluency: pulling algorithm choice, reward design, domain randomization, and evaluation into one coherent pipeline decision.

### Strong answer
Algorithm: PPO by default — not for sample efficiency (it's the worst on the L11 spectrum) but because thousands of parallel envs make its fresh-batch requirement cheap, and its lack of a replay buffer and stability under domain-randomization non-stationarity outweigh SAC's per-sample efficiency, mirroring "Agile But Safe" and RMA's PPO-in-sim-then-deploy pattern. I'd reconsider SAC only with a handful of parallel environments or an expensive simulator.

Reward: dense-plus-staged-bonus as in hw4's actual `compute_reward` (Q12), with components logged separately to catch reward hacking, and the dense term's sharpness tuned to give usable gradient at the error magnitudes seen from a random initialization.

Domain randomization: `max_theta E_{xi~p(xi)} E_tau[R]` over friction, mass/inertia, motor gains and delay, target/initial-pose ranges (already present via `reset_target_position`/`reset_robot`'s uniform noise), and sensor noise — sim breaks first at contact, compliance, actuation delay, and sensor noise, so randomizing exactly those forces robustness rather than exploiting idealized physics.

Validation before hardware: report success rate with a Wilson confidence interval on held-out target/pose distributions, not a point estimate; system-identify the real robot and check whether trained randomization ranges actually cover the identified real parameters; run paired sim/real trials on matched configurations and check ranking agreement (a SIMPLER-style sanity check) before trusting sim as the evaluator; keep a classical PID/impedance fallback (hw2's IK/PID stack) so a hardware regression doesn't take the cell offline. The systems point: a randomization range that misses the real robot's actual friction is invisible in every sim metric and only surfaces as a hardware failure stages later.

### Follow-ups
- **Significant contact dynamics sim doesn't model well?** Deviate from end-to-end RL toward residual RL on an impedance controller or MPC with an identified contact model (Q15).
- **When to stop investing in sim fidelity vs switch to real-world RL fine-tuning?** When paired-trial ranking agreement stops improving relative to the cost of collecting modest real teleop/rollout data (Q14).
- **What breaks first scaling to a fleet of simulated envs?** Reset/randomization correctness bugs, invisible until aggregate statistics look off.

### Red flags
Picks an algorithm without the sample-efficiency-vs-wall-clock argument; no domain randomization plan; no sim-to-real validation step.

### Teach yourself
Domain randomization: `max_theta E_{xi~p(xi)} E_{tau~pi_theta,xi}[R(tau)]`. "More sample-efficient" (model-based>off-policy>actor-critic>on-policy>evolutionary) is a different axis from "faster wall-clock" — GPU-parallel sim collapses the sample-efficiency penalty of on-policy methods.

### Difficulty
Staff

---

## Q14. RL fine-tuning of an IL policy tends to collapse in the first ~1,000 steps. Why, and how do RLPD and HIL-SERL avoid it?

### What is being probed
Understanding the specific critic-cold-start failure mode, and the concrete architectural fixes — not just "RL fine-tuning is hard."

### Strong answer
A behavior-cloned policy starts in a good region of action space; initializing off-policy RL (SAC) with a randomly-initialized critic means early actor updates, driven by an uninformative critic, can push the good policy toward actions the (wrongly) optimistic critic favors, degrading performance before the critic has learned anything real — a bootstrapping death spiral visible as a success-rate crash in the first few hundred to few thousand steps.

RLPD's four ingredients counter this directly: **50/50 offline/online sampling** anchors every minibatch to known-good demonstration data so the critic never trains on a batch dominated by poor early exploration; **LayerNorm critics** stabilize values against the offline-to-online distribution shift; **large critic ensembles** reduce overestimation risk (same mechanism as Double DQN/twin-Q); and **high UTD with no offline pretraining phase** — training critic and actor jointly online from step one rather than pretraining offline first, which risks extrapolation error on unseen actions.

HIL-SERL specializes RLPD for real-robot manipulation: ImageNet-pretrained ResNet-10 features (critic isn't learning vision from scratch on a tiny dataset), a learned binary success classifier as reward (replacing hand-engineered dense rewards for contact-rich tasks), and human SpaceMouse interventions stored in *both* buffers — so corrections shape the value function directly rather than being imitated verbatim. Reported (third-party-summarized) results: ~100% success in 1-2.5 hours across 13 real tasks vs 49.7% for HG-DAgger, with faster cycle times (5.4s vs 9.6s) — unverified in precise per-task detail here.

### Follow-ups
- **Without adopting full RLPD?** Warm up the critic on offline data before any actor update (with a small BC/KL regularizer to limit extrapolation risk), start with a small actor LR relative to the critic, cap early exploration noise.
- **Why interventions in both buffers vs pure DAgger relabeling?** DAgger only supervises "what the expert would do here"; putting it in the RL buffers additionally propagates credit backward through the Bellman backup to states before the correction was needed.
- **Link to VLA-scale post-training (RECAP, RIPT-VLA)?** Same demos/rollouts/interventions pattern, generalized to offline advantage-conditioned training or PPO-clipped updates on VLA action log-probs.

### Red flags
Calls this "just SAC with a warm start"; can't name any of RLPD's four ingredients; conflates HIL-SERL with plain DAgger.

### Teach yourself
RLPD (`arXiv:2302.02948`): SAC + 50/50 offline/online sampling + LayerNorm critics + large ensembles + high UTD, no offline pretraining. HIL-SERL (`arXiv:2410.21845`): RLPD + pretrained vision features + learned classifier reward + human interventions in both buffers.

### Difficulty
Staff

---

## Q15. When is model-based RL or classical control/MPC actually worth it over model-free RL for manipulation? Decide for the SO-100 arm specifically.

### What is being probed
Applying the "which of {model, value, policy} is easiest to learn here" framing concretely, not a memorized ranking.

### Strong answer
MBRL and optimal control solve the same problem (`min sum_t c_t(x_t,u_t)` s.t. `x_{t+1}=f_t(x_t,u_t)` and constraints); the only difference is whether `f` is known or learned. The right question is which of {the dynamics model, the value function, the policy} is easiest to get right for *this* sub-task. For SO-100 free-space reaching, rigid-body dynamics are essentially known, so classical IK+PID/LQR (hw2's `scripts/inverse_kinematics.py`, `pid_control.py`) is more reliable than training RL from scratch — analytic stability guarantees, no exploration cost, no training time; RL here is arguably unnecessary unless a downstream reason (unifying with a learned VLA-style policy) demands it.

Where this breaks down is contact-rich precision assembly — Agile Robots' stated domain. Contact introduces discontinuous dynamics (stick-slip friction, compliance, complementarity) that are hard to model or differentiate through, and small model errors compound badly. My default here is residual RL: a classical impedance controller `pi_H(s)` provides the nominal action, a learned `pi_theta(s)` adds a bounded residual `u=pi_theta(s)+pi_H(s)` trained off-policy (SAC-style, since real contact-phase samples are expensive), with only the residual stored in the buffer. This confines exploration to a small neighborhood of an already-reasonable controller instead of asking end-to-end RL to discover contact-safe behavior from scratch.

Concretely for SO-100: classical IK+PID for free-space transport, RL (residual, or PPO-in-sim with heavy contact-parameter randomization) reserved for the contact-approach-and-insert phase. Where I'd add model-based RL/MPC rather than pure model-free: sampling-based MPC (MPPI/CEM) over a learned residual dynamics model for the contact phase, if simulator fidelity is decent and real time is scarce — accepting the model-exploitation risk that requires ensemble-disagreement penalties or short horizons to manage.

### Follow-ups
- **Downstream ripple of choosing residual RL?** Log the residual and base-controller nominal action separately; evaluate both in-distribution-for-the-base-controller and edge cases where the base controller alone fails.
- **Failure mode of trusting a learned dynamics model too much in MPC?** Model exploitation — the optimizer finds action sequences the model rates as low-cost specifically because it's wrong there; mitigate with ensemble-disagreement penalties or a learned terminal value plus short horizons.
- **Is PPO-in-parallel-sim itself "model-based"?** Not in the taxonomy sense (no planning through the simulator), but philosophically the simulator is a model — this is the "learn a simulator, do MFRL" (real-to-sim-to-real) pattern from L12.

### Red flags
Generic "model-based is more sample-efficient" without the free-space-vs-contact-rich distinction; doesn't know residual RL; can't name model exploitation as an MPC-over-learned-model failure mode.

### Teach yourself
Unified problem: `min_{x,u} sum_t c_t(x_t,u_t)` s.t. `x_{t+1}=f_t(x_t,u_t)`, `x_t in X_t`, `u_t in U_t`; MBRL = unknown, learned `f`. Residual RL: `u'=pi_theta(s)+pi_H(s)`, buffer stores the residual `u_t`, not `u'_t`.

### Difficulty
Staff

---

## 60-second cheat sheet

1. **Bellman contraction**: policy/value iteration converge because the Bellman operator is a `gamma`-contraction (`gamma<1`); policy iteration = evaluate-to-convergence + greedy improve; value iteration = one optimality backup per sweep.
2. **Effective horizon** `~1/(1-gamma)`; value magnitude scales `~reward/(1-gamma)` — a reward-scale change silently invalidates tuned loss coefficients and target LR bounds.
3. **DQN stabilizers**: replay buffer (decorrelation, reuse), target network (freezes the bootstrap target). Double DQN decouples select/evaluate to cut overestimation bias — hw4's `ex2_dqn.py` is vanilla DQN, not Double DQN.
4. **Policy gradient**: `grad J=E[R(tau)*sum_t grad log pi_theta(a_t|s_t)]` via the log-derivative trick; dynamics drop out. Reward-to-go and a learned baseline are *exact*, unbiased variance reductions.
5. **GAE**: `A_t=sum_l(gamma*lambda)^l*delta_{t+l}`; `lambda=0` -> low-variance/biased TD; `lambda=1` -> unbiased/high-variance Monte Carlo. hw4 PPO uses `lambda=0.95`.
6. **PPO-Clip**: `L^CLIP=E[min(r_t*A_t, clip(r_t,1-eps,1+eps)*A_t)]`, `eps=0.2`; the `min`, not clip alone, still penalizes ratios moving the wrong way. hw4 also adds KL-adaptive LR (`target_kl=0.01`), value-loss clipping, and an entropy bonus.
7. **SAC**: max-entropy objective; soft target resamples `a'` from the *current* actor; twin critics + `min` fight overestimation; temperature auto-tuned toward `H_target=-dim(A)`. Tanh squashing needs the `-sum log(1-tanh(u)^2)` correction or both actor loss and critic target are silently wrong.
8. **On- vs off-policy**: on-policy needs fresh data but parallelizes cheaply — sample efficiency is not wall-clock efficiency, which is why PPO dominates GPU-parallel sim2real. UTD ratio = `gradient_steps/env_steps`; hw4 SAC implies UTD=0.4; RLPD/HIL-SERL push UTD far higher with LayerNorm + ensembles.
9. **Reward design**: dense gives gradient everywhere but can bias the effective objective; sparse is exact but starves early learning; only potential-based shaping `F=gamma*Phi(s')-Phi(s)` provably preserves the optimal policy. hw4's actual reward differs materially from hw2 ex3's spec — read the code, not the docstring.
10. **RL fine-tuning of IL/VLA**: naive SAC on a pretrained policy collapses because a cold critic corrupts a good actor; RLPD fixes it with 50/50 sampling + LayerNorm + ensembles + high UTD, no offline pretraining; HIL-SERL adds vision features, a classifier reward, and interventions in both buffers. Model-based/MPC wins where dynamics are known (free-space motion); residual RL on a classical controller wins where dynamics are hard (contact-rich assembly).

## Sources

- `hw2_robot_control_mdps/env/so100_tracking_env.py`, `hw2_robot_control_mdps/exercises/ex3.py` (ETH course repo)
- `hw4_reinforcement_learning/envs/so100_rl_env.py`, `hw4_reinforcement_learning/envs/so100_mdp_utils.py`, `hw4_reinforcement_learning/envs/grid_world.py` (ETH course repo)
- `hw4_reinforcement_learning/exercises/ex1_mdp.py`, `ex2_dqn.py`, `ex2_dqn_config.py`, `ex3_ppo.py`, `ex3_ppo_config.py`, `ex4_sac.py`, `ex4_sac_config.py` (ETH course repo)
- `hw4_reinforcement_learning/rl/networks.py`, `hw4_reinforcement_learning/rl/buffers.py` (ETH course repo)
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L11_advanced_rl.md`
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L12_mbrl_intro.md`
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L13_optimal_control.md`
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/02_interview_questions_harvested.md`
- `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/03_vla_and_robot_foundation_models.md`
- https://arxiv.org/abs/2302.02948 (RLPD, Ball, Smith, Kostrikov, Levine 2023)
- https://arxiv.org/abs/2410.21845 (HIL-SERL, Luo et al. 2024)
- https://arxiv.org/abs/2505.17016 (RIPT-VLA)
- https://www.index.dev/interview-questions/reinforcement-learning-engineer
- Peters & Schaal 2008 (NPG/LQR example), Kakade 2001 (NPG), Schulman et al. 2015 (TRPO), Schulman et al. 2017 (PPO), Schulman et al. 2016 (GAE), van Hasselt, Guez, Silver 2016 (Double DQN), Haarnoja et al. 2018 (SAC), Silver et al. 2014 / Lillicrap et al. 2016 (DDPG), Fujimoto et al. 2018 (TD3), Ng, Harada, Russell 1999 (potential-based shaping), Williams et al. 2017 (MPPI) — as cited in the CMU lecture digests above.

Unverified: HIL-SERL's exact per-task success/cycle-time figures are third-party-summarized from note 03, not independently re-derived; RMA/"Agile But Safe" peak-speed figures are flagged unverified in the L11 digest and not asserted as fact above.
