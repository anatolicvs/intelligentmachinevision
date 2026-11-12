# Reinforcement Learning for Robotics

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/02_reinforcement_learning.md](detailed/02_reinforcement_learning.md).*

**How interviewers probe this area.** Expect a textbook check first (Bellman, PPO's clip, SAC's temperature), then "put a number on it" and "what breaks downstream". Interviewers want signs you've actually implemented these (buffers, target networks, the tanh correction, GAE) and can choose between classical control and RL under a hardware-time budget.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q3. Why does DQN need a replay buffer and a target network? What breaks without each? What's the deadly triad?](#q3) | Junior |
| 🔥🔥🔥 | [Q5. Derive the policy gradient. How do you reduce its variance?](#q5) | Senior |
| 🔥🔥🔥 | [Q7. Write PPO's clipped objective. Why does it need both min and clip?](#q7) | Senior |
| 🔥🔥🔥 | [Q9. Explain SAC end to end. Why learn the temperature, and what target entropy for a 6-DoF arm?](#q9) | Senior |
| 🔥🔥🔥 | [Q11. On-policy vs off-policy: what's the real trade-off? SAC or PPO for a real robot?](#q11) | Senior |
| 🔥🔥🔥 | [Q13. Train a manipulation policy from scratch in a GPU-parallel simulator. Algorithm, reward, randomization, validation?](#q13) | Staff |
| 🔥🔥🔥 | [Q16. The reward is sparse and the robot never stumbles into success. What do you try before reward shaping?](#q16) | Senior |
| 🔥🔥 | [Q1. Walk me through policy iteration and value iteration. When would you use each?](#q1) | Junior |
| 🔥🔥 | [Q2. Why discount future reward, and how does γ interact with reward scale?](#q2) | Junior |
| 🔥🔥 | [Q4. Vanilla DQN overestimates Q-values. Why, and what's the one-line fix?](#q4) | Senior |
| 🔥🔥 | [Q6. Explain GAE's bias-variance trade-off. How would you set λ for insertion vs free-space reaching?](#q6) | Senior |
| 🔥🔥 | [Q12. How do you design a reward? What is potential-based shaping and reward hacking?](#q12) | Senior |
| 🔥🔥 | [Q14. RL fine-tuning of an imitation policy collapses in the first ~1,000 steps. Why, and how do RLPD / HIL-SERL avoid it?](#q14) | Staff |
| 🔥🔥 | [Q15. When is model-based RL or classical control/MPC better than model-free RL for manipulation?](#q15) | Staff |
| 🔥 | [Q8. hw4's PPO has a clip, a KL-adaptive learning rate, and value-loss clipping. Why all three?](#q8) | Senior |
| 🔥 | [Q10. SAC squashes actions through tanh. What breaks if you forget the log-probability correction?](#q10) | Senior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q3"></a>

### Q3. Why does DQN need a replay buffer and a target network? What breaks without each? What's the deadly triad?

**🔥🔥🔥 Asked constantly** · Junior · Reported: RL engineer lists

> [!TIP]
> **30-second answer.** The replay buffer breaks the correlation between consecutive transitions and lets you reuse data. The target network freezes the training target for a while so you're not chasing a target that moves every step. The deadly triad (function approximation + bootstrapping + off-policy data) is why value learning can diverge; these two tricks are cheap defenses against it.

> [!NOTE]
> **Picture it.** Studying from shuffled flashcards instead of reading one chapter over and over, and grading against last week's answer key instead of one that changes as you write.

**Key points**

- No buffer: correlated, single-use gradients.
- No target net: loss oscillates or Q-values blow up.
- Production extras: Huber loss, gradient clipping, watch the TD-error histogram.
- Soft (Polyak) updates, as in SAC's τ, smooth target staleness.

**Formula**

```text
y = r + γ·(1−done)·max_a' Q_target(s', a')
```

> [!CAUTION]
> **Don't say:** "The target network prevents overfitting." Wrong mechanism.

**Follow-ups**

- *Why sample uniformly?* → Approximately i.i.d. with equal reuse. Prioritized replay samples by |TD error| with importance weights.

---

<a id="q5"></a>

### Q5. Derive the policy gradient. How do you reduce its variance?

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** Write the return as an expectation over trajectories and use ∇p = p·∇log p. The dynamics terms don't depend on θ and drop out, leaving: increase log-probability of actions in proportion to their return. Variance fixes: use only future rewards (reward-to-go) and subtract a baseline like V(s). Both are exact: they don't add bias.

> [!NOTE]
> **Picture it.** Replay a match and give credit only for moves after the goal was set up, compared to how the team usually plays.

**Key points**

- Model-free: no dynamics model needed.
- Baseline is unbiased because E[∇log π(a|s)] = 0 for any state-only b(s).
- In practice: GAE, per-batch advantage normalization, many parallel rollouts.

**Formula**

```text
∇J = E[ Σ_t ∇log π_θ(a_t|s_t) · (Q̂_t − b(s_t)) ]
```

> [!CAUTION]
> **Don't say:** Can't do the log-derivative trick, or calls the baseline "approximate".

---

<a id="q7"></a>

### Q7. Write PPO's clipped objective. Why does it need both min and clip?

**🔥🔥🔥 Asked constantly** · Senior · Reported: RL engineer lists

> [!TIP]
> **30-second answer.** The ratio r = π_new/π_old measures how far the policy moved. Clipping it to [1−ε, 1+ε] removes the incentive to move further. The min makes the objective a pessimistic bound: if an update made a good action much less likely, the unclipped term is smaller, min picks it, and the gradient pulls back. Clip alone would give zero gradient exactly there.

> [!NOTE]
> **Picture it.** A speed limiter that stops you from accelerating too far, but still lets you brake if you went the wrong way.

**Key points**

- Default ε = 0.2.
- Lets you run several SGD epochs on the same batch.
- Monitor clip fraction: a few % to ~30%, never 0% or ~100%.
- Importance sampling is where the ratio comes from: E_p[f] = E_q[f·p/q].

**Formula**

```text
L = E[ min( r_t·A_t , clip(r_t, 1−ε, 1+ε)·A_t ) ]
```

> [!CAUTION]
> **Don't say:** Only mentioning the clip, not the min.

![PPO's clipped objective, plotted](diagrams/ppo.svg)

*The objective as a function of the probability ratio r. For a good action (A > 0) it stops rewarding increases past 1+ε; for a bad action (A < 0) it stops rewarding decreases below 1−ε. Dashed: the unclipped objective. The flat parts are what keep updates small.*

---

<a id="q9"></a>

### Q9. Explain SAC end to end. Why learn the temperature, and what target entropy for a 6-DoF arm?

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** SAC maximizes reward plus entropy, so the policy stays as random as it can while doing well. It learns two Q-critics (takes the min to avoid overestimation), an actor through the reparameterization trick, and a temperature α that's tuned automatically to hit a target entropy. The default target is −dim(A), so −6 for 6 actions.

> [!NOTE]
> **Picture it.** A curious student who tries different approaches while they're equally good, and gets more decisive as the right answer becomes clear.

**Key points**

- Critic target samples a' from the current actor, not from the buffer.
- α should fall over training; stuck high → try a less negative target (−4 to −5).
- At deployment use the deterministic mean action.

**Formula**

```text
y = r + γ(1−d)[ min_i Q_i'(s',a') − α·log π(a'|s') ]
```

> [!CAUTION]
> **Don't say:** Can't write the soft Bellman target or doesn't know about auto-tuning.

---

<a id="q11"></a>

### Q11. On-policy vs off-policy: what's the real trade-off? SAC or PPO for a real robot?

**🔥🔥🔥 Asked constantly** · Senior · Reported: RL engineer lists

> [!TIP]
> **30-second answer.** On-policy (PPO) needs fresh data from the current policy and throws it away after a few epochs: sample-hungry but simple and extremely parallel. Off-policy (SAC, DQN) reuses a replay buffer: far more sample-efficient, but less stable. With thousands of GPU sim environments, PPO wins on wall-clock. On a real robot where every sample costs time, SAC-style methods win.

> [!NOTE]
> **Picture it.** PPO cooks fresh every meal (needs a big kitchen); SAC reheats leftovers efficiently.

**Key points**

- Sample efficiency ≠ wall-clock efficiency.
- Off-policy is valid because the target re-evaluates the next action under the current policy.
- UTD ratio in hw4 SAC: 200 / 500 = 0.4. RLPD-style real-robot setups go much higher.

> [!CAUTION]
> **Don't say:** Can't explain why reusing old data is valid.

![On-policy vs off-policy data flow](diagrams/onoff.svg)

*PPO collects a fresh batch, trains on it for a few epochs, and throws it away. SAC and DQN keep every transition in a replay buffer and keep re-sampling it, which is why they need far fewer robot steps.*

---

<a id="q13"></a>

### Q13. Train a manipulation policy from scratch in a GPU-parallel simulator. Algorithm, reward, randomization, validation?

**🔥🔥🔥 Asked constantly** · Staff

> [!TIP]
> **30-second answer.** PPO, because thousands of parallel environments make fresh data cheap and it's stable under randomization. Dense reward plus staged bonuses, with components logged separately. Randomize friction, mass, motor gains, latency, poses, and sensor noise. Before hardware: success with a confidence interval on held-out conditions, check that the randomization ranges cover system-identified real values, and paired sim/real ranking checks. Keep a classical controller as a fallback.

> [!NOTE]
> **Picture it.** Flight-simulator training with random weather, then a checkride before real passengers.

**Key points**

- Sim breaks first at contact, compliance, actuator delay, sensor noise: randomize those.
- A friction range that misses reality is invisible in every sim metric.
- Hard contact? Consider residual RL on an impedance controller.

**Formula**

```text
max_θ E_{ξ~p(ξ)} E_τ[R(τ)]
```

> [!CAUTION]
> **Don't say:** No sample-efficiency vs wall-clock argument, no randomization plan, no sim-to-real validation.

---

<a id="q16"></a>

### Q16. The reward is sparse and the robot never stumbles into success. What do you try before reward shaping?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Skild AI · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Give it a way to see success: start from demonstrations (BC init or RLPD's half-demo batches), use hindsight relabeling (count the goal you did reach), use a curriculum that starts close to the goal via resets, add exploration bonuses, or break the task into subgoals. Only then add shaping, and use potential-based shaping so the optimum doesn't change.

> [!NOTE]
> **Picture it.** Teaching someone to sink a basketball shot: start them under the hoop, then step back.

**Key points**

- Demos + RL (RLPD / HIL-SERL) is the practical default for robots.
- HER: relabel failed episodes with the goal actually reached.
- Reverse curriculum: reset near success, move the start state back over time.

> [!CAUTION]
> **Don't say:** Jumping straight to a hand-tuned dense reward.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q1"></a>

### Q1. Walk me through policy iteration and value iteration. When would you use each?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Policy iteration alternates two steps: fully evaluate the current policy, then act greedily with respect to that value. Value iteration skips full evaluation and applies the Bellman optimality update once per sweep. Both converge because the Bellman update is a contraction when γ < 1. Policy iteration needs few, expensive rounds; value iteration needs many cheap sweeps.

> [!NOTE]
> **Picture it.** Policy iteration: grade the whole essay, then rewrite. Value iteration: fix a bit every pass until it stops changing.

**Key points**

- Policy iteration ends in finitely many steps (finitely many deterministic policies).
- Value iteration only converges in the limit, geometrically at rate γ.
- With γ = 1 the contraction guarantee breaks unless episodes terminate.
- hw4 `ex1_mdp.py`: CliffWalking, 48 states, 4 actions, γ = 0.9.

**Formula**

```text
V_{k+1}(s) = max_a Σ p(s',r|s,a) [ r + γ·V_k(s') ]
```

> [!CAUTION]
> **Don't say:** Mixing up policy evaluation and value iteration, or not knowing both need γ < 1.

---

<a id="q2"></a>

### Q2. Why discount future reward, and how does γ interact with reward scale?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Discounting keeps long-horizon returns finite, prefers sooner rewards, and makes the Bellman update a contraction. γ sets an effective horizon of about 1/(1−γ): at 0.99, roughly the next 100 steps matter. Values scale like reward/(1−γ), so if you redesign the reward, re-check value-loss weights and critic scale too.

> [!NOTE]
> **Picture it.** Money now is worth more than money later. γ is your interest rate.

**Key points**

- γ changes which policy is optimal. It's a task-design choice, not only a stabilizer.
- hw4 uses γ = 0.99 on ~30-100-step episodes.
- γ discounts the objective; GAE's λ is a separate knob for the estimator.

**Formula**

```text
horizon ≈ 1/(1−γ)     |V| ≈ r_max/(1−γ)
```

> [!CAUTION]
> **Don't say:** "γ is just for stability."

---

<a id="q4"></a>

### Q4. Vanilla DQN overestimates Q-values. Why, and what's the one-line fix?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Taking the max over noisy estimates picks the lucky overestimates, and bootstrapping feeds them back as targets. Double DQN picks the best next action with the online network but scores it with the target network, which removes most of the bias.

> [!NOTE]
> **Picture it.** If five people guess a jar's weight and you always trust the highest guess, you'll overestimate every time.

**Key points**

- E[max Q_i] ≥ max E[Q_i] for noisy Q_i.
- Barely matters with 2 actions (CartPole); matters a lot with big discrete action spaces.
- Check it: compare predicted Q to Monte-Carlo returns; a persistent positive gap is the signature.

**Formula**

```text
y = r + γ·Q_target(s', argmax_a' Q_online(s', a'))
```

> [!CAUTION]
> **Don't say:** Can't write the fix, or claims it always matters.

---

<a id="q6"></a>

### Q6. Explain GAE's bias-variance trade-off. How would you set λ for insertion vs free-space reaching?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** λ = 0 uses one-step TD errors: low variance, biased by the critic. λ = 1 uses full Monte-Carlo returns: unbiased, high variance. GAE blends them. Smooth free-space reaching can use a higher λ (0.97-0.99). Contact-rich insertion, where one contact event makes returns jumpy, often wants a lower λ (0.85-0.9).

> [!NOTE]
> **Picture it.** Trusting your coach's quick estimate (fast, maybe off) vs waiting for the final score (true, but noisy).

**Key points**

- Default λ = 0.95 (hw4, PPO paper).
- Guide: low critic explained-variance → lower λ until the critic catches up.
- Compute backward in O(T).

**Formula**

```text
δ_t = r_t + γV(s_{t+1}) − V(s_t)     A_t = δ_t + γλ(1−done)·A_{t+1}
```

> [!CAUTION]
> **Don't say:** Treating λ as a universal constant.

---

<a id="q12"></a>

### Q12. How do you design a reward? What is potential-based shaping and reward hacking?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Dense rewards give a signal everywhere but can change what the agent optimizes. Sparse rewards are honest but can starve learning. Shaping of the form F = γΦ(s') − Φ(s) provably keeps the same optimal policy; anything else might not. Reward hacking is the agent exploiting a loophole, like staying still to avoid a velocity penalty. Log reward components separately to catch it.

> [!NOTE]
> **Picture it.** Pay a kid per toy picked up and they'll dump the box to pick them up again.

**Key points**

- Staged bonuses (10 cm / 5 cm / 2 cm / 5 mm) act as a curriculum.
- A sharp exp(−10·err) has vanishing gradient at large errors.
- hw4's real reward differs from hw2's docstring: read the code, not the docstring.

**Formula**

```text
F(s, s') = γ·Φ(s') − Φ(s)
```

> [!CAUTION]
> **Don't say:** Not knowing that only potential-based shaping keeps the optimal policy.

---

<a id="q14"></a>

### Q14. RL fine-tuning of an imitation policy collapses in the first ~1,000 steps. Why, and how do RLPD / HIL-SERL avoid it?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** A fresh critic knows nothing, but the actor follows it anyway, so a good cloned policy gets pushed toward actions the critic wrongly likes. RLPD keeps half of every batch from demos, uses LayerNorm critics and ensembles, and trains online from step one. HIL-SERL adds pretrained vision features, a success classifier as reward, and human corrections stored in both buffers.

> [!NOTE]
> **Picture it.** A skilled apprentice who starts obeying a brand-new manager's random guesses.

**Key points**

- Lighter fix: warm up the critic on offline data first, small actor LR, BC/KL regularizer.
- Interventions in the RL buffer also propagate credit to earlier states, unlike DAgger labels.

> [!CAUTION]
> **Don't say:** "It's just SAC with a warm start."

---

<a id="q15"></a>

### Q15. When is model-based RL or classical control/MPC better than model-free RL for manipulation?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Ask what's easiest to get right: the dynamics model, the value function, or the policy. Free-space motion has known rigid-body dynamics, so IK + PID/LQR is more reliable than learning. Contact-rich assembly is hard to model, so use residual RL: a classical impedance controller does the nominal work and a learned policy adds a small bounded correction.

> [!NOTE]
> **Picture it.** Use a map for highways you know (model-based), and learn by driving for the muddy back roads (learning), with cruise control underneath.

**Key points**

- Residual: u = π_θ(s) + π_H(s); store only the residual in the buffer.
- MPC over a learned model risks model exploitation: use ensembles and short horizons.
- A GPU simulator is itself a model: "learn a simulator, then model-free RL".

> [!CAUTION]
> **Don't say:** Generic "model-based is more sample-efficient" without the free-space vs contact distinction.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q8"></a>

### Q8. hw4's PPO has a clip, a KL-adaptive learning rate, and value-loss clipping. Why all three?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Each protects something different. The clip limits each sample's ratio. The KL-adaptive learning rate watches the whole batch and slows down if the policy as a whole moved too far across epochs. Value clipping stops the critic from taking one huge step on an outlier batch.

> [!NOTE]
> **Picture it.** Speed limiter per wheel, cruise control for the car, and a separate limiter on the steering.

**Key points**

- LR ÷1.5 if KL > 2×target; ×1.5 if KL < target/1.5; target_kl = 0.01.
- Entropy bonus (0.005) keeps log_std from collapsing early.
- It's a hybrid of PPO-Clip and PPO-Penalty; say so.

> [!CAUTION]
> **Don't say:** Only knowing the ratio clip.

---

<a id="q10"></a>

### Q10. SAC squashes actions through tanh. What breaks if you forget the log-probability correction?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** tanh changes the density, so log π needs a change-of-variables term. Without it the entropy is measured on the wrong distribution. Near the action limits the true density blows up but the uncorrected one doesn't, so the policy isn't penalized for slamming to joint extremes. The temperature loop and critic targets are then silently wrong.

> [!NOTE]
> **Picture it.** Converting Celsius to Fahrenheit but forgetting that one degree now means something different.

**Key points**

- Add a 1e-6 guard inside the log.
- Why not clip? Clipping piles probability onto the boundary and breaks smooth gradients.

**Formula**

```text
log π(a|s) = log N(u; μ, σ) − Σ_j log(1 − tanh(u_j)²)
```

> [!CAUTION]
> **Don't say:** Missing that both the actor loss and the critic target are affected.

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

- `robot_control_mdps/env/so100_tracking_env.py`, `robot_control_mdps/exercises/ex3.py` (ETH course repo)
- `reinforcement_learning/envs/so100_rl_env.py`, `reinforcement_learning/envs/so100_mdp_utils.py`, `reinforcement_learning/envs/grid_world.py` (ETH course repo)
- `reinforcement_learning/exercises/ex1_mdp.py`, `ex2_dqn.py`, `ex2_dqn_config.py`, `ex3_ppo.py`, `ex3_ppo_config.py`, `ex4_sac.py`, `ex4_sac_config.py` (ETH course repo)
- `reinforcement_learning/rl/networks.py`, `reinforcement_learning/rl/buffers.py` (ETH course repo)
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
