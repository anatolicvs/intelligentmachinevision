# Lecture digest: CMU 16-831 Lecture 11, "Advanced RL Algorithms" (Spring 2024, instructor Guanya Shi)

Source: `/data/dust/user/oezkanay/src/ethz-course-2026/sim/materials/Lecture_11-Advanced_RL.pdf` (26 slides).
Slide credits stated on the deck: some slides from 16-831 22F/23F, Berkeley CS 285 (Levine), CMU 10-703.

Reading notes on provenance:
- Everything in Sections 1, 2 and 4 that is attributed to a slide number was read directly from the deck.
- Equations in Section 3 were re-typed from the slides and cross-checked against my own knowledge; where the deck only *names* an algorithm (DQN extensions, DDPG, SAC are listed as "algorithms we have introduced" in earlier lectures and are not derived in this deck) the equations are **reconstructed from my own knowledge** and are marked `[reconstructed]`.
- Where I add material that is not on the slides (paper details, practical implementation notes) it is marked `[not on slides]`.
- Cross-references to the ETH course homework use the actual files in `hw4_reinforcement_learning/exercises/` (`ex2_dqn_config.py`, `ex3_ppo_config.py`, `ex4_sac_config.py`, `ex4_sac.py`).
- No teammate research notes on Agile Robots existed when this digest was written, so Section 6 uses only the job posting and general robotics knowledge; anything company-specific beyond the posting is labelled "unverified".

---

## 1. Outline of the deck

| Slides | Block | Content |
|---|---|---|
| 1-3 | Front matter | Title with the OpenAI "taxonomy of RL algorithms" figure; recording reminder; course structure (this deck is Topic group 4: model-free RL) |
| 4-5 | Outline | Part A: taxonomy of model-free RL (MFRL) with recaps of Q-learning, policy gradient, actor-critic, and the trade-offs between them. Part B: NPG, TRPO, PPO, plus a pointer to DQN + extensions, DDPG, SAC covered earlier |
| 6 | Taxonomy | Value-based vs policy-gradient vs actor-critic; the generic three-box RL loop (generate samples, fit a model / estimate return, improve the policy) |
| 7 | Recap Q-learning | Bellman optimality equation; DQN algorithm (epsilon-greedy, replay buffer, target network) |
| 8 | Recap policy gradient | Trajectory distribution, objective, policy gradient theorem, REINFORCE loop |
| 9 | Recap actor-critic | Policy gradient with a learned value baseline; TD advantage estimate; online actor-critic loop |
| 10-11 | Trade-offs | Why so many algorithms; sample-efficiency spectrum (model-based -> off-policy Q -> actor-critic -> on-policy PG -> evolutionary); "sample-efficient is not the same as wall-clock-efficient" |
| 12 | Outline | Transition to Part B |
| 13-15 | NPG | Policy gradient as a constrained step; why the Euclidean constraint on parameters is wrong (Peters & Schaal LQR example); Fisher information metric; natural gradient update |
| 16-18 | Policy gradient as policy iteration | Performance-difference identity J(theta') - J(theta) = E_{tau ~ p_theta'}[sum_t gamma^t A^{pi_theta}(s_t,a_t)] with proof; chicken-and-egg problem; importance sampling; approximation valid when the two policies are close |
| 19 | TRPO | Surrogate objective with importance ratio and KL trust-region constraint (Schulman et al.) |
| 20-22 | PPO | TRPO's constrained non-convex problem is hard; PPO clipped surrogate L^CLIP with epsilon = 0.2; why min AND clip; pessimistic lower bound |
| 23 | PPO in robot learning | "Agile But Safe" (He, Zhang, Xiao, He, Liu, Shi; CMU + ETH Zurich) and "RMA: Rapid Motor Adaptation for Legged Robots" (Kumar, Fu, Pathak, Malik) |
| 24 | PPO in RLHF for LLMs | Hugging Face RLHF figure: preference reward model, PPO update with a KL penalty to the base model |
| 25 | Summary | Covered: DQN + extensions (DDQN), DDPG, SAC, NPG, TRPO, PPO. Others named: A3C/A2C (parallel training), D4PG (distributional DDPG), MADDPG (multi-agent DDPG). "The best way to learn them is to implement them yourself!" |
| 26 | Thank you | - |

---

## 2. Key ideas slide-by-slide (condensed)

**Slide 1 (title, OpenAI taxonomy figure).** RL algorithms split into model-free and model-based. Model-free splits into *policy optimization* (Policy Gradient, A2C/A3C, PPO, TRPO) and *Q-learning* (DQN, C51, QR-DQN, HER), with DDPG, TD3 and SAC drawn in between because they combine both. Model-based splits into *learn the model* (World Models, I2A, MBMF, MBVE) and *given the model* (AlphaZero). (Figure credit on the slide: "Taxonomy of RL algorithms, OpenAI", i.e. the Spinning Up figure.)

**Slide 6 (taxonomy of MFRL).**
- Value-based (examples: FQI, DQN): estimate the value or Q-function *of the optimal policy*; there is no explicit policy, the policy is implicit through argmax.
- Policy-gradient (examples: REINFORCE, NPG): directly optimize the policy parameters.
- Actor-critic (examples: SAC, DDPG): estimate the value or Q-function *of the current policy* and use it to improve the policy.
- All of them instantiate the same loop: generate samples (run the policy) -> fit a model / estimate the return -> improve the policy.

**Slide 7 (recap Q-learning / DQN).** Based on the Bellman optimality equation. DQN: (i) an epsilon-greedy policy picks `a`, observe `(s, a, s', r)`; (ii) push into the replay buffer; (iii) sample a minibatch and compute the target `y_i = r(s_i,a_i) + gamma * max_a' Q_{phi^-}(s'_i, a')` using the *target network* `phi^-`; (iv) semi-gradient step on `phi`; (v) periodically copy `phi^- <- phi`. In the loop picture, "fit a model" is the regression `Q_phi(s,a) <- r + gamma max_a' Q_phi(s',a')` and "improve the policy" is `a = argmax_a Q_phi(s,a)`.

**Slide 8 (recap policy gradient).** Trajectory distribution `p_theta(tau) = p(s_1) prod_t pi_theta(a_t|s_t) p(s_{t+1}|s_t,a_t)`, objective `J(theta) = E_{tau ~ p_theta}[sum_t r(s_t,a_t)]`, and the policy gradient theorem `grad J = E_{tau ~ p_theta}[R(tau) sum_t grad log pi_theta(a_t|s_t)]`. REINFORCE: sample trajectories, form the Monte-Carlo gradient estimate, take a gradient ascent step. The loop picture uses the reward-to-go `Q_hat(x_t,u_t) = sum_{t' >= t} r(x_t',u_t')` as the return estimate.

**Slide 9 (recap actor-critic).** Policy gradient with a baseline: `grad J ∝ E_{s ~ p_theta, a ~ pi_theta}[(Q^pi(s,a) - V^pi(s)) grad log pi_theta(a|s)]`. Learn `V^pi_phi(s)`; estimate the advantage by the one-step TD form `A(s,a) ≈ r + gamma V_phi(s') - V_phi(s)`. Online actor-critic loop: take an action, update `V_hat_phi` toward `r + gamma V_hat_phi(s')`, compute `A_hat`, take a policy gradient step with `grad log pi(a|s) A_hat`.

**Slide 10 (trade-offs).** Why so many RL algorithms even inside model-free RL? Because there is no "perfect" algorithm; the choice depends on the application. Axes: (a) sampling efficiency; (b) stability and ease of use; (c) assumptions: stochastic vs deterministic dynamics, continuous vs discrete actions, finite vs infinite horizon; (d) what is easy or hard in a given setting: learning a value function, a policy, or a model. (This last question, "which of value / policy / model is easiest to learn here?", is a useful interview framing.)

**Slide 11 (sample-efficiency spectrum, from CS 285).** From most to least sample-efficient: model-based shallow RL, model-based deep RL, off-policy Q-function learning, actor-critic style methods, on-policy policy gradient algorithms, evolutionary / gradient-free algorithms. Off-policy methods sit on the efficient side, on-policy on the inefficient side. Two caveats stated explicitly: (1) "This is only a general trend"; (2) **"more efficient" does not necessarily mean shorter wall-clock time**, because generating samples might be extremely fast (e.g. in simulation). This is the single most practically important claim in the deck for a robotics engineer: with a GPU-parallel simulator, an on-policy method like PPO is often the fastest way to a working policy despite being the least sample-efficient.

**Slide 13 (NPG, motivation).** Kakade 2001, "A Natural Policy Gradient". Plain gradient ascent `theta' = theta + alpha grad J(theta)` can be rewritten as a constrained first-order step: `max_{theta'} (theta' - theta)^T grad J(theta)` subject to `||theta - theta'||^2 <= epsilon`. Here `epsilon` plays the role of the learning rate.

**Slide 14 (why the 2-norm is the wrong metric).** Some coordinates of `theta` change the *policy* much more than others, so a Euclidean ball in parameter space is a badly shaped trust region. Example (Peters & Schaal 2008): reward `r = -s^2 - a^2`, Gaussian policy `log pi_theta(a|s) = -(1/(2 sigma^2))(k s - a)^2 + const`, parameters `theta = (k, sigma)`. In the "vanilla policy gradient" vector field, arrows point almost entirely along the exploration parameter `sigma` and barely along the gain `k`, so the gradient shrinks exploration before finding the right controller gain (the optimum is at `k = -1`).

**Slide 15 (NPG, the fix).** Replace the parameter-space constraint with a distance between *policies*: `D(pi_theta, pi_theta') <= epsilon`. NPG uses the Fisher information matrix `F = E_{pi_theta}[grad log pi_theta(a|s) grad log pi_theta(a|s)^T]` as the local metric: constraint `(theta' - theta)^T F (theta' - theta) <= epsilon`. Resulting update law: `theta' = theta + alpha F^{-1} grad J(theta)`. In the Peters & Schaal figure the natural gradient field points straight at the optimum.

**Slide 16 (policy gradient as policy iteration, the identity).** Start from the discounted objective and the advantage-form gradient. The *policy-iteration perspective*: `J(theta') - J(theta) = E_{tau ~ p_theta'}[sum_t gamma^t A^{pi_theta}(s_t, a_t)]`. The slide gives the full telescoping proof (Section 3.6 reproduces it).

**Slide 17 (why the identity is both useful and useless).** Useful: we could improve the policy by directly maximizing `J(theta') - J(theta)` over `theta'`. Useless as written: chicken-and-egg, the expectation is over trajectories of the *new* policy `p_theta'`, which we cannot sample without already knowing `theta'`. **Key idea of TRPO/PPO: control the distance between `theta'` and `theta` so that samples from `p_theta` can be used to estimate `J(theta') - J(theta)`.**

**Slide 18 (importance sampling).** Rewrite the expectation per time step: `sum_t E_{s_t ~ p_theta'(s_t)}[E_{a_t ~ pi_theta'(.|s_t)}[gamma^t A^{pi_theta}(s_t,a_t)]]`, then importance-sample the *action* distribution: `E_{a_t ~ pi_theta}[ (pi_theta'(a_t|s_t) / pi_theta(a_t|s_t)) gamma^t A^{pi_theta}(s_t,a_t) ]`. The remaining problem is the *state* distribution `s_t ~ p_theta'(s_t)` (circled in red). Can we replace it by `s_t ~ p_theta(s_t)`? "Yes! If `D(pi_theta, pi_theta')` is small."

**Slide 19 (TRPO).** With that approximation the update becomes: `theta' <- argmax_{theta'} sum_t E_{s_t ~ p_theta}[E_{a_t ~ pi_theta}[ratio * gamma^t A^{pi_theta}(s_t,a_t)]]` such that `D_KL(pi_theta'(.|s_t) || pi_theta(.|s_t)) <= epsilon`. Paper: Schulman, Levine, Moritz, Jordan, Abbeel, "Trust Region Policy Optimization" (UC Berkeley). Note: the slide writes the KL as `KL(new || old)`; the TRPO paper uses the mean `KL(old || new)`. To second order both equal `1/2 (delta theta)^T F (delta theta)`, so the natural-gradient direction is the same. `[not on slides]`

**Slide 20 (from TRPO to PPO).** TRPO's update is a constrained non-convex optimization problem: complicated and hard/slow to solve. PPO instead designs a *surrogate objective* that can be optimized with ordinary first-order methods. Paper: Schulman, Wolski, Dhariwal, Radford, Klimov (OpenAI), "Proximal Policy Optimization Algorithms".

**Slide 21 (PPO clipped objective).** Define the probability ratio `r_t(theta') = pi_theta'(a_t|s_t) / pi_theta(a_t|s_t)`. Replace the circled term `r_t gamma^t A` by `L_t^CLIP(theta') = min( r_t(theta') gamma^t A^{pi_theta}(s_t,a_t), clip(r_t(theta'), 1 - epsilon, 1 + epsilon) gamma^t A^{pi_theta}(s_t,a_t) )`. "epsilon = 0.2 works well." The two plots show `L^CLIP` as a function of `r` for `A > 0` (flat above `1 + epsilon`) and `A < 0` (flat below `1 - epsilon`); the red dot at `r = 1` is the starting point of each update.

**Slide 22 (why min and clip).** (i) `L_t^CLIP(theta') <= r_t(theta') gamma^t A`, i.e. the clipped objective is a *pessimistic lower bound* on the unclipped importance-sampled objective. (ii) If we only used the clip part, a "very bad" ratio would NOT be punished: e.g. `r_t << 1` when `A > 0` (the new policy has made a good action much less likely) is clipped to the constant `1 - epsilon` and contributes zero gradient. The `min` keeps the unclipped, lower value in exactly those cases, so the gradient pushes the ratio back. (The slide switches from `epsilon` to `delta` for the clip parameter; same quantity.)

**Slide 23 (PPO in robot learning).** Two legged-locomotion papers trained with PPO in simulation and deployed on real quadrupeds: "Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion" (He, Zhang, Xiao, He, Liu, Shi; CMU + ETH Zurich; project page agile-but-safe.github.io) and "RMA: Rapid Motor Adaptation for Legged Robots" (Kumar, Fu, Pathak, Malik; UC Berkeley, CMU, Facebook). Pictures: a quadruped sprinting through a cluttered lab; a quadruped on leaves, grass, sand and rocks.

**Slide 24 (PPO in RLHF for LLMs).** Hugging Face RLHF diagram. Left: prompts dataset -> initial language model -> sampled outputs are ranked by humans -> train a reward (preference) model `r_theta` on (sample, reward) pairs. Right: prompts -> frozen base LM and tuned LM (RL policy); reward = `r_theta(y|x)` minus a KL "prediction shift penalty" `lambda_KL D_KL(pi_PPO(y|x) || pi_base(y|x))`; update `theta <- theta + grad J(theta)` with PPO. The point: the same trust-region idea (do not move far from the reference policy) reappears as an explicit KL penalty to the base model.

**Slide 25 (summary).** Advanced *model-free and online* RL algorithms "people are using for robot learning": DQN and extensions (DDQN), DDPG, SAC, NPG, TRPO, PPO. Other algorithms: A3C/A2C for parallel training, D4PG (distributional DDPG), MADDPG (multi-agent DDPG). "The best way to learn them is to implement them yourself!"

---

## 3. Key equations and algorithms

Notation: `s` state, `a` action, `r` reward, `gamma` discount, `pi_theta` policy, `Q_phi` critic, `phi^-` target network parameters, `D` replay buffer, `tau` a trajectory (not to be confused with the Polyak coefficient, also conventionally `tau`, in 3.9-3.10).

### 3.1 Bellman optimality and Q-learning (slide 7)

Bellman optimality equation:

```
Q*(s,a) = sum_{s',r} p(s',r | s,a) [ r + gamma * max_{a'} Q*(s',a') ]
```

Tabular Q-learning (off-policy TD control) `[not on slides, standard]`:

```
Q(s,a) <- Q(s,a) + eta * [ r + gamma * max_{a'} Q(s',a') - Q(s,a) ]
```

### 3.2 DQN (slide 7)

```
Collect: a = epsilon-greedy(Q_phi(s, .)); observe (s, a, s', r); D <- D ∪ {(s,a,s',r)}
Sample minibatch {(s_i, a_i, s'_i, r_i)} ~ D
Target:  y_i = r_i + gamma * max_{a'} Q_{phi^-}(s'_i, a')        (0 bootstrap if terminal)
Loss:    L(phi) = sum_i ( Q_phi(s_i,a_i) - y_i )^2
Update:  phi <- phi - eta * sum_i ( Q_phi(s_i,a_i) - y_i ) grad_phi Q_phi(s_i,a_i)   (y_i treated as constant: semi-gradient)
Every C steps: phi^- <- phi
```

The two stabilizers relative to naive neural fitted Q are the replay buffer (breaks temporal correlation, allows sample reuse) and the target network (a slowly moving regression target; without it the bootstrap target changes with every gradient step and training oscillates or diverges).

ETH hw4 `ex2_dqn_config.py` values: `gamma = 0.99`, `buffer_size = 10000`, `minimal_size = 500` (warm-up before training), `batch_size = 64`, `num_episodes = 500`; tunable: `lr = 1e-3`, `epsilon = 0.03`, `target_update = 10`, `hidden_dim = 128` (CartPole).

### 3.3 DQN extensions `[reconstructed; only "DDQN" is named on slide 25]`

Double DQN (van Hasselt, Guez, Silver 2016) decouples action *selection* (online net) from action *evaluation* (target net) to reduce the max-operator overestimation bias:

```
y_i = r_i + gamma * Q_{phi^-}( s'_i, argmax_{a'} Q_phi(s'_i, a') )
```

Other extensions named in the slide-1 taxonomy: C51 and QR-DQN (distributional RL: learn the return distribution `Z(s,a)` via a categorical / quantile parameterization instead of only its mean), HER (hindsight experience replay: relabel failed goal-conditioned transitions with the goal actually achieved so sparse-reward tasks still produce learning signal). Standard further extensions `[not on slides]`: dueling networks (`Q = V + A - mean A`), prioritized replay (sample proportional to `|TD error|^alpha`, correct with importance weights), n-step targets, noisy nets; Rainbow combines them.

### 3.4 Policy gradient theorem and REINFORCE (slide 8)

```
p_theta(tau) = p(s_1) prod_{t=1}^{T} pi_theta(a_t|s_t) p(s_{t+1}|s_t,a_t)
J(theta)     = E_{tau ~ p_theta}[ sum_t r(s_t,a_t) ]
grad_theta J = E_{tau ~ p_theta}[ R(tau) * sum_t grad_theta log pi_theta(a_t|s_t) ]
```

Derivation sketch `[not on slides]`: `grad E_{p_theta}[R] = int grad p_theta(tau) R(tau) dtau = E_{p_theta}[grad log p_theta(tau) R(tau)]` (log-derivative trick), and `grad log p_theta(tau) = sum_t grad log pi_theta(a_t|s_t)` because `p(s_1)` and the dynamics `p(s_{t+1}|s_t,a_t)` do not depend on `theta`. This is why policy gradient is model-free: the unknown dynamics drop out of the gradient.

REINFORCE:

```
repeat:
  1. sample {tau^i} by running pi_theta
  2. grad J ≈ sum_i ( sum_t grad log pi_theta(a_t^i|s_t^i) ) ( sum_t r(s_t^i,a_t^i) )
  3. theta <- theta + alpha * grad J
```

Variance reduction `[the slide's loop uses reward-to-go]`: replace `R(tau)` by the reward-to-go `Q_hat(s_t,a_t) = sum_{t' >= t} r(s_t',a_t')` (causality: actions cannot affect past rewards), and subtract a state-dependent baseline `b(s_t)`, which leaves the gradient unbiased because `E_{a ~ pi}[grad log pi(a|s)] = 0`.

### 3.5 Actor-critic (slide 9)

```
grad_theta J ∝ E_{s ~ p_theta, a ~ pi_theta}[ ( Q^pi(s,a) - V^pi(s) ) grad_theta log pi_theta(a|s) ]
             = E[ A^pi(s,a) grad_theta log pi_theta(a|s) ]
A_hat(s,a) = r + gamma * V_phi(s') - V_phi(s)          (one-step TD advantage)
```

Online actor-critic (slide 9):

```
1. take a ~ pi_theta(.|s), get (s, a, s', r)
2. update V_phi toward target r + gamma V_phi(s')
3. A_hat = r + gamma V_phi(s') - V_phi(s)
4. grad J ≈ grad log pi_theta(a|s) * A_hat
5. theta <- theta + alpha grad J
```

Generalized advantage estimation `[not on slides; used in hw4 PPO with gae_lambda = 0.95]`:

```
delta_t   = r_t + gamma V(s_{t+1}) - V(s_t)
A_t^GAE   = sum_{l >= 0} (gamma lambda)^l delta_{t+l}
lambda = 0 -> one-step TD advantage (low variance, biased by V errors); lambda = 1 -> Monte-Carlo return minus V (unbiased, high variance)
```

### 3.6 Performance-difference identity (slide 16, with proof)

```
J(theta') - J(theta) = E_{tau ~ p_theta'}[ sum_{t >= 0} gamma^t A^{pi_theta}(s_t, a_t) ]
```

Proof (as on the slide):

```
J(theta') - J(theta)
 = J(theta') - E_{s_0 ~ p(s_0)}[ V^{pi_theta}(s_0) ]               (J(theta) is the expected value at the start state)
 = J(theta') - E_{tau ~ p_theta'}[ V^{pi_theta}(s_0) ]              (s_0 has the same distribution under any policy)
 = J(theta') - E_{tau ~ p_theta'}[ sum_{t>=0} gamma^t V^{pi_theta}(s_t) - sum_{t>=1} gamma^t V^{pi_theta}(s_t) ]   (telescoping)
 = J(theta') + E_{tau ~ p_theta'}[ sum_{t>=0} gamma^t ( gamma V^{pi_theta}(s_{t+1}) - V^{pi_theta}(s_t) ) ]
 = E_{tau ~ p_theta'}[ sum_t gamma^t r(s_t,a_t) ] + E_{tau ~ p_theta'}[ sum_t gamma^t ( gamma V^{pi_theta}(s_{t+1}) - V^{pi_theta}(s_t) ) ]
 = E_{tau ~ p_theta'}[ sum_t gamma^t ( r(s_t,a_t) + gamma V^{pi_theta}(s_{t+1}) - V^{pi_theta}(s_t) ) ]
 = E_{tau ~ p_theta'}[ sum_t gamma^t A^{pi_theta}(s_t,a_t) ]
```

(The last step uses `Q^pi(s,a) = E_{s'}[ r + gamma V^pi(s') ]` under the true dynamics, which are the same for both policies.) `[not on slides]` In normalized form with the discounted state-visitation distribution `d^{pi}`: `J(theta') - J(theta) = (1/(1-gamma)) E_{s ~ d^{pi_theta'}, a ~ pi_theta'}[A^{pi_theta}(s,a)]`. This is Kakade & Langford's (2002) performance difference lemma.

### 3.7 Importance sampling and the trust-region approximation (slides 18-19)

```
E_{tau ~ p_theta'}[ sum_t gamma^t A^{pi_theta}(s_t,a_t) ]
 = sum_t E_{s_t ~ p_theta'(s_t)}[ E_{a_t ~ pi_theta'(.|s_t)}[ gamma^t A^{pi_theta}(s_t,a_t) ] ]
 = sum_t E_{s_t ~ p_theta'(s_t)}[ E_{a_t ~ pi_theta(.|s_t)}[ (pi_theta'(a_t|s_t) / pi_theta(a_t|s_t)) gamma^t A^{pi_theta}(s_t,a_t) ] ]
 ≈ sum_t E_{s_t ~ p_theta(s_t)} [ E_{a_t ~ pi_theta(.|s_t)}[ (pi_theta'(a_t|s_t) / pi_theta(a_t|s_t)) gamma^t A^{pi_theta}(s_t,a_t) ] ]   if D(pi_theta, pi_theta') small
```

The first equality is exact; the second is exact importance sampling over actions; only the third (state distribution swap) is an approximation, and its error is what the trust region bounds.

`[not on slides]` TRPO paper, Theorem 1: with `L_theta(theta')` the surrogate above (dropping `gamma^t`, using `d^{pi_theta}`), `J(theta') >= L_theta(theta') - C * D_KL^max(pi_theta, pi_theta')`, where `C = 4 epsilon gamma / (1 - gamma)^2` and `epsilon = max_{s,a} |A^{pi_theta}(s,a)|`. Maximizing the right-hand side (a minorization-maximization scheme) gives monotonic improvement in theory; TRPO replaces the max-KL by a mean-KL constraint for practicality.

### 3.8 NPG, TRPO, PPO

**Natural policy gradient (slides 13-15):**

```
max_{theta'} (theta' - theta)^T grad J(theta)   s.t.  (theta' - theta)^T F (theta' - theta) <= epsilon
F = E_{s ~ d^{pi_theta}, a ~ pi_theta}[ grad log pi_theta(a|s) grad log pi_theta(a|s)^T ]      (Fisher information)
update: theta' = theta + alpha F^{-1} grad J(theta)
```

`[not on slides]` Solving the constrained problem exactly gives the step size: `theta' - theta = sqrt( epsilon / (g^T F^{-1} g) ) F^{-1} g` with `g = grad J`. The Fisher matrix is the second-order expansion of the KL: `D_KL(pi_theta || pi_theta+d) ≈ 1/2 d^T F d`. The natural gradient is invariant to smooth reparameterizations of the policy (the Euclidean gradient is not), which is exactly the failure in the Peters & Schaal `(k, sigma)` example.

**TRPO (slide 19):**

```
theta' <- argmax_{theta'} sum_t E_{s_t ~ p_theta}[ E_{a_t ~ pi_theta}[ (pi_theta'(a_t|s_t)/pi_theta(a_t|s_t)) gamma^t A^{pi_theta}(s_t,a_t) ] ]
          s.t. D_KL( pi_theta'(.|s_t) || pi_theta(.|s_t) ) <= epsilon
```

`[not on slides]` How TRPO actually solves it: linearize the objective (`g^T d`) and quadratize the constraint (`1/2 d^T F d <= delta`), which is exactly the NPG problem; compute `F^{-1} g` with conjugate gradient using Fisher-vector products from automatic differentiation (never form `F`, which is `|theta| x |theta|`); scale the step to `sqrt(2 delta / (d^T F d))`; then run a backtracking line search on the *nonlinear* surrogate and the *exact* KL to guarantee both improvement and constraint satisfaction. This is why it is "complicated and hard/slow" (slide 20): second-order machinery, one policy step per batch, awkward with parameter sharing between actor and critic and with recurrent / very large networks.

**PPO-Clip (slides 21-22):**

```
r_t(theta') = pi_theta'(a_t|s_t) / pi_theta(a_t|s_t)               (r_t = 1 at the start of each update)
L_t^CLIP(theta') = min( r_t(theta') gamma^t A_t ,  clip(r_t(theta'), 1 - epsilon, 1 + epsilon) gamma^t A_t ),   A_t = A^{pi_theta}(s_t,a_t)
epsilon = 0.2 "works well"
Property: L_t^CLIP <= r_t gamma^t A_t   (pessimistic lower bound)
```

Case analysis: for `A_t > 0` the objective stops rewarding increases of the ratio beyond `1 + epsilon` (flat, zero gradient) but still penalizes decreases (unclipped branch active when `r_t < 1 - epsilon`); for `A_t < 0` it stops rewarding decreases beyond `1 - epsilon` but still penalizes increases. Clipping alone would give zero gradient in the harmful regions; the `min` restores it.

`[not on slides]` Practical PPO (Schulman et al. 2017, and what hw4 `ex3_ppo.py` implements):
- The `gamma^t` factor is dropped in practice (the state distribution is treated as the undiscounted visitation frequency); advantages `A_t` come from GAE and are usually normalized per batch (`(A - mean)/std`).
- Full loss: `L = E_t[ L_t^CLIP - c_1 (V_theta(s_t) - V_t^target)^2 + c_2 H[pi_theta](s_t) ]` (value loss and entropy bonus). PPO paper MuJoCo settings: horizon 2048, Adam 3e-4, 10 epochs, minibatch 64, `gamma 0.99`, `lambda 0.95`, `epsilon 0.2`.
- ETH hw4 `ex3_ppo_config.py`: `n_steps 2048`, `mini_batch_size 1024`, `n_epochs 10`, `gamma 0.99`, `gae_lambda 0.95`, `clip_ratio 0.2`, `surrogate_loss_coeff 1.0`, `value_loss_coeff 0.01`, `entropy_coeff 0.005`, `learning_rate 3e-4`, `target_kl 0.01` (early-stop the epochs when the approximate KL exceeds it), `max_grad_norm 0.5`, MLP `[256, 128, 128]`, `total_iterations 500` (so ~1M env steps on the SO-100 MuJoCo arm).
- PPO-Penalty variant: `L^KLPEN = E_t[ r_t A_t - beta D_KL(pi_theta_old(.|s_t) || pi_theta'(.|s_t)) ]`, with `beta` adapted after each update (halve if KL < d_target / 1.5, double if KL > 1.5 d_target). The clipped variant performed better in the paper and is what everyone uses.
- Why PPO tolerates multiple epochs of minibatch SGD on the same batch: the clip keeps `r_t` near 1, so the state-distribution approximation of slide 18 stays valid across the epochs; plain policy gradient can only take one step per batch.

### 3.9 DDPG `[reconstructed; named on slides 6 and 25 only]`

Deterministic policy gradient (Silver et al. 2014), deep version by Lillicrap et al. 2016. Actor `mu_theta(s)` (deterministic), critic `Q_phi(s,a)`, target copies `mu_theta'`, `Q_phi'`, replay buffer `D`.

```
Exploration: a = mu_theta(s) + noise        (OU noise in the paper; Gaussian works)
Critic target: y = r + gamma * Q_phi'( s', mu_theta'(s') )
Critic loss:   L(phi) = E_D[ ( Q_phi(s,a) - y )^2 ]
Actor gradient (deterministic policy gradient theorem):
   grad_theta J = E_{s ~ D}[ grad_a Q_phi(s,a) |_{a = mu_theta(s)} * grad_theta mu_theta(s) ]
Polyak targets: theta' <- tau theta + (1 - tau) theta',  phi' <- tau phi + (1 - tau) phi'   (paper: tau = 0.001)
```

Off-policy: the critic is trained on any transitions in `D` and the actor is trained on states from `D`; no importance ratios are needed because the actor's gradient goes through `Q` rather than through log-probabilities of sampled actions. Known failure modes: critic overestimation feeding an actor that exploits Q errors, sensitivity to hyperparameters and seeds, no entropy so exploration relies on external noise. TD3 (Fujimoto et al. 2018) fixes: twin critics with `min(Q_1, Q_2)` in the target, delayed actor updates (every 2 critic updates), target-policy smoothing (clipped Gaussian noise on `mu_theta'(s')`).

### 3.10 SAC `[reconstructed; consistent with hw4 ex4_sac.py docstrings]`

Maximum-entropy objective (Haarnoja et al. 2018; the second version with automatic temperature is the one used in practice):

```
J(pi) = sum_t E_{(s_t,a_t) ~ rho_pi}[ r(s_t,a_t) + alpha * H( pi(.|s_t) ) ],   H(pi(.|s)) = - E_{a ~ pi}[ log pi(a|s) ]
```

Networks: stochastic actor `pi_theta(a|s)` = tanh-squashed Gaussian, twin critics `Q_phi1, Q_phi2`, target critics `Q_phi1', Q_phi2'`, learnable temperature `alpha = exp(log_alpha)`.

```
Critic target (a' ~ pi_theta(.|s'), fresh sample):
   y = r + gamma (1 - done) [ min_i Q_phi_i'(s', a') - alpha log pi_theta(a'|s') ]
Critic loss:   L(phi_i) = E_D[ ( Q_phi_i(s,a) - y )^2 ],  i = 1,2   (hw4 averages the two MSEs)
Actor loss (reparameterized a = tanh(mu_theta(s) + sigma_theta(s) * xi), xi ~ N(0,I)):
   J_pi(theta) = E_{s ~ D, a ~ pi_theta}[ alpha log pi_theta(a|s) - min_i Q_phi_i(s,a) ]
Temperature loss (hw4 form, on log_alpha):
   J(alpha) = E_{a ~ pi_theta}[ - log_alpha * ( log pi_theta(a|s) + H_target ) ],   H_target = -dim(A) by default
Polyak targets: phi_i' <- tau phi_i + (1 - tau) phi_i'
Tanh log-prob correction: log pi(a|s) = log N(u; mu, sigma) - sum_j log(1 - tanh(u_j)^2)
```

Interpretation of the temperature update: if the policy's entropy is below `H_target`, `alpha` grows and the actor is pushed to be more random; if above, `alpha` shrinks. At evaluation time use the mean action (hw4 distinguishes `sample_action` for training and `predict_action` for evaluation).

ETH hw4 `ex4_sac_config.py`: `replay_size 1_000_000`, `batch_size 1024`, `gamma 0.99`, `tau 0.005`, `actor_lr = critic_lr = alpha_lr = 3e-4`, `init_alpha 0.2`, `target_entropy None` (falls back to `-act_dim`), `learning_start_steps 1000`, `train_freq 500` env steps between update phases with `gradient_steps 200` updates each, MLP `[256, 128, 128]`.

### 3.11 One-line comparison

| Algorithm | Policy | On/off-policy | Action space | Core trick |
|---|---|---|---|---|
| DQN / DDQN | implicit argmax | off | discrete | replay + target net; DDQN decouples select/evaluate |
| REINFORCE | stochastic | on | any | log-derivative trick, Monte-Carlo return |
| A2C / online AC | stochastic | on | any | learned V baseline, TD advantage; A3C/A2C parallel workers |
| NPG | stochastic | on | any | Fisher-preconditioned step, KL-shaped trust region |
| TRPO | stochastic | on | any | surrogate + hard KL constraint, CG + line search |
| PPO | stochastic | on | any | clipped surrogate, multi-epoch minibatch SGD |
| DDPG / TD3 | deterministic | off | continuous | deterministic policy gradient through Q; TD3 adds twin Q, delayed actor, target smoothing |
| SAC | stochastic (tanh-Gaussian) | off | continuous | max-entropy, twin Q, reparameterization, auto temperature |

---

## 4. Claims and numbers worth remembering

1. Three MFRL families (slide 6): value-based estimates `Q*` (no explicit policy); policy gradient optimizes `pi_theta` directly; actor-critic estimates `Q^pi` / `V^pi` of the *current* policy to improve it. DDPG/TD3/SAC sit between policy optimization and Q-learning in the OpenAI taxonomy.
2. Sample-efficiency ordering (slide 11): model-based shallow RL > model-based deep RL > off-policy Q-learning > actor-critic > on-policy policy gradient > evolutionary / gradient-free. "Only a general trend."
3. **"More efficient does not necessarily mean shorter wall-clock time"** (slide 11): if sampling is cheap (simulation), a sample-hungry but stable and parallelizable method (PPO) can win. This is the practical reason PPO dominates sim-to-real robot learning (slide 23 examples).
4. Trade-off axes to name in an interview (slide 10): sample efficiency; stability and ease of use; stochastic vs deterministic; continuous vs discrete; finite vs infinite horizon; which of value / policy / model is easiest to learn in your domain.
5. NPG (Kakade 2001): constraint `(dtheta)^T F dtheta <= epsilon` with `F = E[grad log pi grad log pi^T]`; update `theta + alpha F^{-1} grad J`. Euclidean trust regions in parameter space are the wrong geometry (Peters & Schaal 2008 LQR example with `theta = (k, sigma)`, optimum at `k = -1`).
6. Performance-difference identity (slide 16): `J(theta') - J(theta) = E_{tau ~ p_theta'}[sum_t gamma^t A^{pi_theta}(s_t,a_t)]`; the expectation over the *new* policy's trajectories is the chicken-and-egg problem; importance sampling fixes the action distribution exactly, and a small policy distance justifies swapping the state distribution.
7. TRPO = surrogate `E_{s ~ p_theta, a ~ pi_theta}[ratio * A]` s.t. mean KL <= epsilon (Schulman, Levine, Moritz, Jordan, Abbeel, ICML 2015 `[year not on slides]`). "Constrained non-convex optimization: complicated and hard/slow to solve."
8. PPO clip parameter: **epsilon = 0.2 "works well"** (slide 21; the PPO paper compared 0.1 / 0.2 / 0.3 `[not on slides]`). `L^CLIP` is a pessimistic lower bound of the unclipped surrogate; clip-only (without min) fails to punish "very bad" ratios such as `r_t << 1` when `A > 0`.
9. PPO in robot learning (slide 23): "Agile But Safe" (He, Zhang, Xiao, He, Liu, Shi; CMU + ETH Zurich) and "RMA" (Kumar, Fu, Pathak, Malik; Berkeley, CMU, Facebook) both use PPO in simulation and deploy on real quadrupeds. `[not on slides, from the papers, unverified numbers]` RMA (RSS 2021) trains a base policy with privileged "extrinsics" in simulation, then an adaptation module that regresses the extrinsics from recent state-action history, all on a Unitree A1; ABS (RSS 2024) pairs an agile policy with a recovery policy switched by a learned reach-avoid value network on a Unitree Go1, reported peak speed around 3 m/s (unverified).
10. PPO in RLHF (slide 24): reward = preference model score minus `lambda_KL D_KL(pi_PPO || pi_base)`; the KL term is the trust region against the *base* model rather than against the previous iterate. Same recipe is the natural template for RL post-training of a behavior-cloned robot policy.
11. Algorithms covered in the course by this point (slide 25): DQN + DDQN, DDPG, SAC, NPG, TRPO, PPO; also named: A3C/A2C (parallel training), D4PG (distributional DDPG), MADDPG (multi-agent DDPG). Instructor's advice: implement them yourself.
12. Course-implementation numbers to quote (hw4, ETH): PPO `clip 0.2, gamma 0.99, GAE lambda 0.95, 10 epochs, 2048-step rollouts, minibatch 1024, lr 3e-4, target_kl 0.01, entropy 0.005, value coeff 0.01, grad-norm 0.5`; SAC `tau 0.005, replay 1e6, batch 1024, init_alpha 0.2, target entropy -dim(A), 3 lrs at 3e-4`; DQN `buffer 1e4, batch 64, target_update 10, epsilon 0.03`.
13. Paper years `[not on slides]`: DQN Mnih et al. 2015 (Nature; arXiv 2013); DDQN van Hasselt et al. 2016; DDPG Lillicrap et al. 2016 (ICLR); TD3 Fujimoto et al. 2018; SAC Haarnoja et al. 2018; A3C Mnih et al. 2016; NPG Kakade 2001 (NeurIPS); TRPO 2015; PPO 2017; GAE Schulman et al. 2016.

---

## 5. Interview questions derivable from this lecture (with strong answers)

**Q1. Give me the taxonomy of model-free RL and tell me when you would pick each family.**
Three families: value-based (DQN: learn `Q*`, act by argmax, discrete actions only, off-policy, very sample-efficient with replay), policy gradient (REINFORCE / NPG / TRPO / PPO: optimize `pi_theta` directly, works for continuous actions and stochastic policies, on-policy, needs fresh samples every update but stable and easy to parallelize), actor-critic (SAC / DDPG / TD3: learn `Q^pi` of the current policy and push the actor through it; off-policy with replay, continuous actions). Rule of thumb from the lecture's trade-off slide: if samples are cheap (GPU simulator) use PPO; if samples are expensive (real robot, hours of arm time) use an off-policy actor-critic like SAC, ideally seeded from demonstrations; if actions are discrete and you need replay, DQN-family. Then check assumptions: deterministic vs stochastic dynamics, finite vs infinite horizon, and whether a value function, a policy, or a model is the easiest object to learn in this domain.

**Q2. Why does DQN need a target network and a replay buffer? What does Double DQN change?**
The regression target `r + gamma max_a' Q_phi(s',a')` depends on the same parameters being updated, so without a frozen copy the target moves with every step and the bootstrapped regression can oscillate or diverge; a target network updated every C steps (or by Polyak averaging) turns it into a sequence of stable supervised problems. The replay buffer breaks temporal correlation within a minibatch and lets each transition be reused many times, which is what makes Q-learning sample-efficient. Double DQN addresses the overestimation bias of `max_a' Q(s',a')` under noisy estimates: it selects `a* = argmax Q_phi(s',.)` with the online net and evaluates `Q_{phi^-}(s',a*)` with the target net. Overestimation compounds through bootstrapping, so this matters most in long-horizon tasks.

**Q3. Derive the policy gradient theorem and explain why the dynamics disappear.**
`J = E_{p_theta}[R(tau)]`; `grad J = int grad p_theta(tau) R dtau = E[grad log p_theta(tau) R]` by the log-derivative trick. `log p_theta(tau) = log p(s_1) + sum_t log pi_theta(a_t|s_t) + sum_t log p(s_{t+1}|s_t,a_t)`; only the middle term depends on `theta`, so `grad J = E[R(tau) sum_t grad log pi_theta(a_t|s_t)]`. The dynamics terms differentiate to zero, which is why the estimator needs no model. The cost is variance: `R(tau)` is a full-trajectory Monte-Carlo return, so one uses reward-to-go (causality), a baseline `b(s_t)` (unbiased because `E_{a~pi}[grad log pi] = 0`), and eventually a critic.

**Q4. What is the bias-variance trade-off in actor-critic advantage estimation?**
The one-step TD advantage `r + gamma V_phi(s') - V_phi(s)` has low variance but inherits the bias of the value network; the Monte-Carlo advantage `sum_{t'>=t} gamma^{t'-t} r_t' - V_phi(s_t)` is unbiased but high-variance. GAE interpolates with `lambda`: `A^GAE = sum_l (gamma lambda)^l delta_{t+l}`; `lambda = 0.95` (hw4, PPO paper) is the standard compromise. Practical consequence: if your value loss is poorly fit (e.g. reward scale changed), lower `lambda` amplifies the bias; if episodes are long and returns noisy, higher `lambda` blows up variance.

**Q5. PPO is the least sample-efficient family on the lecture's spectrum, yet it dominates real-robot sim-to-real work. Reconcile that.**
The lecture makes the point explicitly: sample efficiency is not wall-clock efficiency. With a GPU-parallel simulator (thousands of environments) PPO's fresh-batch requirement is cheap, and its advantages (stability, few hyperparameters, no replay buffer, trivially parallel rollouts, robust to non-stationary curricula and domain randomization) dominate. SAC's replay buffer and per-step gradient updates give better sample efficiency but poorer throughput and more brittle tuning. The slide-23 examples (RMA, Agile But Safe) are exactly this regime. Where samples are expensive (real hardware) the ranking flips and off-policy or model-based methods win.

**Q6. Why is a Euclidean constraint on parameters the wrong trust region? Give the LQR example.**
Because different parameters change the policy distribution by different amounts. Peters & Schaal's example: reward `-s^2 - a^2`, Gaussian policy with mean `k s` and std `sigma`, `theta = (k, sigma)`. The vanilla gradient field points almost entirely along `sigma` (shrinking exploration), barely moving the gain `k` toward the optimum `k = -1`, so learning stalls as exploration collapses. NPG replaces `||dtheta||^2` with `dtheta^T F dtheta`, the second-order expansion of `KL(pi_theta || pi_theta+dtheta)`, so the step is measured in policy space; the natural gradient field in the same plot points straight at the optimum. The natural gradient is also invariant to reparameterization of the policy.

**Q7. State the performance-difference identity and explain the chicken-and-egg problem it creates.**
`J(theta') - J(theta) = E_{tau ~ p_theta'}[sum_t gamma^t A^{pi_theta}(s_t,a_t)]`: the improvement of a new policy equals the discounted advantage of the *old* policy evaluated along the *new* policy's trajectories (proof by telescoping `V^{pi_theta}` along the trajectory). It would let us improve the policy by maximizing the right-hand side, but the expectation is over `p_theta'`, which we cannot sample before knowing `theta'`. TRPO/PPO resolve this by keeping `theta'` close to `theta` so that samples from `p_theta` are a valid approximation.

**Q8. Derive the TRPO objective from that identity. Which step is exact and which is an approximation?**
Split the trajectory expectation into per-timestep state and action expectations; importance-sample the action: `E_{a ~ pi_theta}[(pi_theta'/pi_theta) gamma^t A^{pi_theta}]` (exact). Replace `s_t ~ p_theta'` by `s_t ~ p_theta` (approximation, valid when `D(pi_theta, pi_theta')` is small). Maximize the resulting surrogate subject to a mean-KL constraint `E_s[KL(pi_theta(.|s) || pi_theta'(.|s))] <= delta`. The TRPO paper's Theorem 1 bounds the error of the state-distribution swap by `C * KL^max` with `C = 4 epsilon gamma / (1 - gamma)^2`, which is what justifies monotonic improvement in the idealized version.

**Q9. How does TRPO actually solve its update, and why did people move to PPO?**
Linearize the surrogate and quadratize the KL, which is the NPG problem; solve `F d = g` with conjugate gradient using Fisher-vector products (never forming `F`); rescale to the trust radius; backtracking line search on the true surrogate and true KL. Downsides: second-order machinery, one policy step per batch of data, awkward with actor-critic parameter sharing, recurrent nets and very large models, and more code paths that can go wrong. PPO's clipped surrogate gets most of the trust-region benefit with plain minibatch Adam and multiple epochs per batch, which is why it became the default.

**Q10. Write down the PPO clipped objective and explain both the min and the clip.**
`L^CLIP = E_t[min(r_t A_t, clip(r_t, 1-eps, 1+eps) A_t)]`, `r_t = pi_theta'(a_t|s_t)/pi_theta(a_t|s_t)`, `eps = 0.2`. The clip removes the incentive to push the ratio outside `[1-eps, 1+eps]` in the direction that *improves* the surrogate (flat objective, zero gradient). The `min` makes the objective a pessimistic lower bound on the unclipped one: in the regions where the update *hurts* (e.g. `r_t << 1` with `A_t > 0`, or `r_t >> 1` with `A_t < 0`) the unclipped branch is smaller and remains active, so the gradient still pulls the ratio back. With clip only, those harmful moves would be free.

**Q11. Which PPO hyperparameters would you start with on a MuJoCo arm reaching task, and what does each control?**
Rollout 2048 steps per iteration, 10 epochs, minibatch 1024 (hw4) or 64 (PPO paper), Adam 3e-4, `gamma 0.99`, GAE `lambda 0.95`, clip 0.2, entropy coefficient about 0.005 (keeps the Gaussian from collapsing early), value coefficient 0.01-1.0 depending on whether actor and critic share parameters and on reward scale, gradient-norm clip 0.5, and a `target_kl` of about 0.01 to early-stop epochs when the approximate KL between old and new policy blows up. Also normalize observations and advantages, and monitor: approximate KL, clip fraction (should be a few percent, not 0 and not 50%), explained variance of the value function, and entropy.

**Q12. How are NPG, TRPO and PPO related?**
All three optimize the same first-order surrogate `E[(pi_theta'/pi_theta) A^{pi_theta}]` under a constraint on policy change. NPG: quadratic (Fisher) constraint, closed-form preconditioned step. TRPO: same local problem plus a line search on the exact surrogate and exact KL to enforce the trust region nonlinearly. PPO: replaces the hard constraint by a clipped objective (or an adaptive KL penalty), so a first-order optimizer can take many small steps. PPO's KL penalty variant with adaptive `beta` makes the lineage explicit, and RLHF's `lambda_KL D_KL(pi || pi_base)` term is the same idea anchored to a reference model.

**Q13. Explain DDPG. Why is it off-policy, and what does TD3 fix?**
Deterministic actor `mu_theta(s)`, critic `Q_phi`. Critic: TD regression to `r + gamma Q_phi'(s', mu_theta'(s'))` with Polyak target copies. Actor: deterministic policy gradient `E_s[grad_a Q_phi(s,a)|_{a=mu(s)} grad_theta mu_theta(s)]`, i.e. move the action where the critic says value increases. It is off-policy because neither loss needs samples from the current actor; any transitions in the replay buffer work, and exploration noise is added externally. Failure modes: the actor exploits critic overestimation, high seed sensitivity. TD3: twin critics with `min` target, delayed actor updates, and target-policy smoothing noise, which together make DDPG usable.

**Q14. Explain SAC end-to-end, including why the temperature is learned and what target entropy you would set.**
Objective adds `alpha H(pi(.|s))` to the reward. Twin critics regress to `r + gamma (min_i Q_i'(s',a') - alpha log pi(a'|s'))` with `a'` sampled from the current actor. The actor minimizes `E[alpha log pi(a|s) - min_i Q_i(s,a)]` using the reparameterization trick through a tanh-squashed Gaussian (with the `sum log(1 - tanh(u)^2)` log-density correction). The temperature is learned by gradient descent on `E[-log_alpha (log pi + H_target)]`, i.e. a dual variable that drives policy entropy toward `H_target = -dim(A)` (hw4 default); this removes the most sensitive hyperparameter of max-entropy RL and makes SAC robust across reward scales. Polyak `tau = 0.005`, replay 1e6, lr 3e-4. At deployment use the mean action.

**Q15. You have 2 hours of real robot time for a contact-rich peg insertion. Which algorithm and why?**
Not PPO from scratch: on-policy, sample-hungry, and every rollout risks hardware. Options in order: (1) behavior cloning from teleop demos, then off-policy RL (SAC-style) fine-tuning with the demos in the replay buffer and a conservative, shaped reward; (2) residual RL: a classical impedance controller provides the nominal action and SAC learns a bounded corrective term, which keeps exploration safe and drastically reduces the effective problem size; (3) train PPO in simulation with domain randomization over friction, clearance and compliance, then transfer, and use the real-robot time only for evaluation and small adaptation (RMA-style). The deciding factor from the lecture's spectrum: expensive samples push you to off-policy or model-based methods; cheap samples push you to PPO in sim.

**Q16. RLHF uses PPO with a KL penalty to the base model. How would you port that to RL post-training of a behavior-cloned robot policy?**
Same structure: a pretrained policy (BC or VLA) is the reference; a reward comes from a success detector, a learned preference or reward model over rollouts, or task metrics; optimize with PPO-Clip plus `lambda_KL D_KL(pi_theta || pi_ref)` so the fine-tuned policy does not drift away from the demonstration manifold and unlearn the pretrained skills. Design choices: keep the KL anchored to the frozen reference (not the previous iterate) to prevent slow drift; start with the reference's action distribution so `r_t = 1`; use action chunks as the atomic action if the base policy predicts chunks; log KL, clip fraction and success separately per task so a multi-task fine-tune does not silently sacrifice some tasks. Recent robotics work does exactly this kind of RL post-training of VLAs; I would not cite specific numbers from memory.

**Q17. What does massively parallel simulation change about algorithm choice and about the data pipeline?**
Algorithmically it moves you to the on-policy end of the spectrum: PPO with thousands of environments, short rollouts, and domain randomization; a replay buffer becomes a liability rather than an asset. For the pipeline, data becomes disposable: you do not store rollouts, you store environment configurations, randomization ranges, seeds and checkpoints, and you invest in simulator throughput and evaluation harnesses. The teacher-student pattern (RMA: privileged teacher in sim, student regresses from history) turns the RL policy into a *data generator* for a supervised distillation step, which is the bridge between RL and the imitation-learning / VLA pipelines.

**Q18. Your PPO run's approximate KL spikes and returns collapse mid-training. What do you check?**
In order: (1) advantage normalization and reward scale (a reward scale change makes the value loss dominate the shared network); (2) learning rate and number of epochs per batch (too many epochs on one batch drive `r_t` outside the clip band; enable `target_kl` early stopping); (3) entropy collapse (log-std going very negative), add an entropy bonus or a minimum std; (4) observation normalization statistics drifting; (5) value-function explained variance dropping (critic diverged, lower value coefficient or separate networks); (6) environment non-stationarity such as a curriculum jump or a domain-randomization range that just widened; (7) gradient-norm clipping present and set to about 0.5.

**Q19. Systems-level: how does on-policy vs off-policy affect data collection, storage and evaluation infrastructure?**
On-policy (PPO): data has a lifetime of one iteration; the bottleneck is rollout throughput and environment reset logic; storage is checkpoints plus evaluation episodes; evaluation is straightforward because you always evaluate the current policy. Off-policy (SAC/DDPG/DQN): the replay buffer *is* the dataset, so storage, sampling strategy (uniform vs prioritized), staleness, and provenance (which policy version and which noise produced each transition) matter; you can seed the buffer with teleop demonstrations and scripted-policy rollouts, which links directly to data valuation (which transitions carry signal: TD error, advantage magnitude, coverage of the state space). The importance ratio `pi_new/pi_old` and the effective sample size `(sum w)^2 / sum w^2` are cheap diagnostics for how far a dataset has drifted from the policy being trained, which is also a good staleness metric for a curation pipeline.

**Q20. Why does practical PPO drop the `gamma^t` factor in the surrogate and normalize advantages?**
The exact identity weights time step `t` by `gamma^t` because it is stated in terms of the discounted visitation distribution; implementations instead sample states from the undiscounted rollout distribution and use `gamma` only inside the return / GAE. This is a known, deliberate mismatch that introduces a small bias but improves sample usage (late-episode states are not down-weighted to near zero). Advantage normalization per batch removes reward-scale dependence from the effective step size, which makes the clip band and the learning rate transfer across tasks.

**Q21. Explain "which one is easier: learning the value, the policy, or the model?" with a robotics example.**
For a 6-DoF arm doing a reach in free space, the model (rigid-body dynamics) is essentially known, so model-based control (IK, MPC) is easiest and RL is unnecessary. For contact-rich insertion with a force-torque sensor, the model is hard (friction, compliance, discontinuities) but a policy mapping wrench and pose to a small corrective motion can be simple, so policy learning wins. For discrete high-level decisions with sparse outcomes, a value function can be the easiest object. The lecture's trade-off slide asks exactly this question; a senior engineer answers it per task rather than picking one algorithm for everything.

---

## 6. How this connects to the Agile Robots job

The posting asks for hands-on imitation learning, VLA / robot foundation models and RL, plus the systems-level view of how a decision at one pipeline stage (what data is collected) affects another (model performance, evaluation results). This lecture is the RL half of that toolbox. Concrete connections (job-posting facts only; no company internals asserted):

1. **RL post-training of imitation-learned policies.** The posting's pipeline runs "from collection through post-training to on-robot deployment". The RLHF slide (slide 24) is the template: a BC / VLA policy as the frozen reference, a reward or preference model, PPO-Clip with a KL penalty to the reference. Every design choice from the lecture reappears: clip band `eps`, KL anchoring, advantage estimation with a learned value head, and monitoring `r_t`. A candidate should be able to explain why the trust region is what protects the pretrained behavior, and what fails if it is too loose (skill forgetting) or too tight (no improvement).

2. **Sim-to-real data generation.** The posting wants synthetic and simulation-based data generation with real-to-sim-to-real transfer (Isaac Sim / MuJoCo listed as beneficial). The slide-23 papers show the working recipe: PPO in massively parallel simulation with domain randomization, then transfer. The lecture's "sample-efficient is not wall-clock-efficient" claim is the justification for PPO over SAC in that regime. RL policies trained this way become *data generators*: their rollouts (with privileged simulator state as labels) feed supervised distillation and the IL / VLA training set, so the RL stage's exploration and randomization choices directly determine dataset coverage downstream.

3. **MPC / classical control vs learned policies for precision assembly.** Agile Robots' stated mission is precision assembly with force-moment sensing and image processing. The lecture's "which is easier to learn: value, policy or model?" question is the right frame: for free-space motion the model is known and model-based control is the correct tool; for contact-rich insertion, a learned residual on top of an impedance controller, trained off-policy (SAC-style) or fine-tuned from demonstrations, is the pragmatic choice; full end-to-end RL on hardware is rarely justified. Deck L13 (optimal control) and L12 (MBRL) cover the model-based side; this deck gives the model-free side and the trade-off vocabulary to argue the choice per task.

4. **Data valuation and curation.** Off-policy RL's replay buffer is a dataset, and the lecture's algorithms come with built-in signals for data value: TD error and advantage magnitude (what prioritized replay exploits), importance ratios and effective sample size (drift of a dataset from the current policy), and per-task success in evaluation. Those are the same quantities a curation system needs to decide what to collect, keep or discard. A candidate can propose logging behavior-policy version and noise parameters per trajectory as first-class metadata, precisely because off-policy correction depends on them.

5. **Evaluation and deployment.** The posting owns "reliable, automatic deployment" and evaluation in simulation and on hardware. Lecture-derived practices: evaluate with the deterministic mean action (SAC `predict_action` vs `sample_action` in hw4), keep PPO / SAC policies as small MLPs (hw4 uses `[256,128,128]`) that run comfortably at control rate on an embedded target, and track training diagnostics (KL, clip fraction, entropy, explained variance) as release gates rather than only final return. The RMA pattern (adaptation module from recent history) is a concrete way to make a deployed policy robust to unmodeled variation without online RL on the robot.

6. **Cross-team translation.** The three-box loop (generate samples, fit a model / estimate return, improve the policy) maps onto three teams in the posting: data collection and simulation infrastructure (generate samples), research scientists (fit / improve), and deployment / evaluation (closing the loop with real-hardware results). Being able to say which box a proposed change lives in, and what it costs in samples versus wall-clock, is the systems-level thinking the posting asks for.

Unverified / not asserted: any Agile Robots internal choice of RL algorithm, simulator, or training infrastructure; specific numeric results of the RMA and ABS papers (marked unverified in Section 4).
