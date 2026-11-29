# PPO: the paper, Stable-Baselines3 and the course code

## Overview

A policy gradient step can change the policy too much and ruin it.
PPO lets the optimizer take many minibatch steps on one batch of data.
It removes the reward for moving the action probabilities far from the old policy.
The tool is a clip on the probability ratio.

Analogy: a coach who corrects a swimmer, but never more than 20 % per session.
A larger correction may look better on paper; the coach ignores that extra gain.

| Item | Value |
|---|---|
| Paper | Schulman, Wolski, Dhariwal, Radford, Klimov. "Proximal Policy Optimization Algorithms". arXiv 1707.06347v2. [`research/ppo_1707.06347.pdf`](../../research/ppo_1707.06347.pdf), 12 pages |
| Library docs | <https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html> (mirror `third_party/_web/sb3_ppo.md`, 2026-11-12) |
| Library code | Stable-Baselines3 2.9.0 in the pixi default environment: `stable_baselines3/ppo/ppo.py` |
| Course code | [`reinforcement_learning/exercises/ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py), GAE in [`rl/buffers.py:128-146`](../../reinforcement_learning/rl/buffers.py) |
| Paper as code | [`reinforcement_learning/rl/ppo_reference.py`](../../reinforcement_learning/rl/ppo_reference.py) (ours) |
| Tests | [`reinforcement_learning/tests/test_ppo_paper.py`](../../reinforcement_learning/tests/test_ppo_paper.py): 14 passed |

## Terms

| Term | Meaning |
|---|---|
| Ratio $`r_t(\theta)`$ | $`\pi_\theta(a_t\mid s_t)/\pi_{\theta_{old}}(a_t\mid s_t)`$. Equals 1 before the update (Sec. 3). |
| Advantage $`\hat A_t`$ | How much better action $`a_t`$ was than the average action in $`s_t`$. |
| Surrogate | The objective that the optimizer maximizes in place of the true return. |
| GAE | Generalized advantage estimation: an exponentially weighted sum of TD errors (Eqs. 11-12). |
| Epoch | One pass over the rollout batch in minibatches. PPO runs $`K`$ epochs per batch. |

## Core Architecture

```mermaid
flowchart LR
  R["Roll out pi_old<br/>N actors x T steps"] --> A["Advantages A_t<br/>GAE, Eqs. 11-12"]
  A --> L["Surrogate L^CLIP<br/>Eq. 7, plus value loss<br/>and entropy, Eq. 9"]
  L --> O["K epochs of minibatch<br/>Adam on the same data"]
  O --> U["theta_old <- theta"]
  U --> R
```

Algorithm 1 (p. 5): in each iteration, N actors collect T steps.
The optimizer runs K epochs with minibatch size M ≤ NT. Then $`\theta_{old}\leftarrow\theta`$.

### The equations

| Eq. | Name | Formula | Meaning |
|---|---|---|---|
| (2) | Policy gradient loss | $`L^{PG}=\hat{\mathbb E}_t[\log\pi_\theta(a_t\mid s_t)\hat A_t]`$ | Raise the log-probability of good actions. Many steps on one batch break it (p. 2). |
| (6) | CPI surrogate | $`L^{CPI}=\hat{\mathbb E}_t[r_t(\theta)\hat A_t]`$ | The same first-order gradient, written with the ratio. |
| (7) | Clipped surrogate | $`L^{CLIP}=\hat{\mathbb E}_t[\min(r_t\hat A_t,\ \mathrm{clip}(r_t,1-\epsilon,1+\epsilon)\hat A_t)]`$ | Ignore a ratio change that would improve the objective beyond the clip. Keep it when it makes things worse. |
| (8) | KL penalty | $`L^{KLPEN}=\hat{\mathbb E}_t[r_t\hat A_t-\beta\,\mathrm{KL}[\pi_{old},\pi_\theta]]`$ | The alternative: pay for KL. Sec. 4 halves or doubles $`\beta`$ to hit a target KL. |
| (9) | Full objective | $`\hat{\mathbb E}_t[L^{CLIP}_t-c_1L^{VF}_t+c_2S[\pi_\theta](s_t)]`$ | Clip surrogate, minus value error, plus entropy bonus. |
| (10) | n-step advantage | $`\hat A_t=-V(s_t)+r_t+\dots+\gamma^{T-t}V(s_T)`$ | GAE with $`\lambda=1`$. |
| (11)-(12) | GAE | $`\hat A_t=\sum_{k\ge t}(\gamma\lambda)^{k-t}\delta_k`$, $`\delta_t=r_t+\gamma V(s_{t+1})-V(s_t)`$ | Blend short and long horizons with $`\lambda`$. |

Typo in the paper: Eq. (10) prints the exponent of $`r_{T-1}`$ as $`T-t+1`$. The sum ends at $`r_{T-1}`$, so it is $`T-t-1`$.
`ppo_reference.nstep_advantage` uses the corrected form; a test checks GAE with $`\lambda=1`$ against it.

Figure 1 in one table (the sign of the gradient of one term, tested in `test_figure1_where_the_gradient_vanishes`):

| Advantage | Ratio | Gradient |
|---|---|---|
| $`A\gt0`$ | $`r\gt1+\epsilon`$ | 0: no reward for pushing further |
| $`A\gt0`$ | $`r\lt1-\epsilon`$ | flows: the min picks $`rA`$ |
| $`A\lt0`$ | $`r\lt1-\epsilon`$ | 0 |
| $`A\lt0`$ | $`r\gt1+\epsilon`$ | flows: the change makes the objective worse |

## Results of the paper

| Setting (7 MuJoCo tasks x 3 seeds, 1M steps, Table 1, p. 6) | Avg. normalized score |
|---|---:|
| No clipping or penalty | -0.39 |
| Clipping, $`\epsilon`$ = 0.1 / 0.2 / 0.3 | 0.76 / **0.82** / 0.70 |
| Adaptive KL, $`d_{targ}`$ = 0.003 / 0.01 / 0.03 | 0.68 / 0.74 / 0.71 |
| Fixed KL, $`\beta`$ = 0.3 / 1 / 3 / 10 | 0.62 / 0.71 / 0.72 / 0.69 |

Hyperparameters (Table 3, MuJoCo): T 2048, Adam 3e-4, 10 epochs, minibatch 64, $`\gamma`$ 0.99, $`\lambda`$ 0.95.
Policy: MLP 2 x 64 tanh, Gaussian with state-independent std; no shared parameters, no entropy bonus (p. 6).
Roboschool (Table 4): Adam step size adapted to the KL target, 15 epochs, minibatch 4096, 32 or 128 actors.

## Paper vs Stable-Baselines3 vs course code

| Item | Paper | SB3 2.9.0 | Course `ex3_ppo.py` + config |
|---|---|---|---|
| Surrogate | Eq. 7 | `ppo.py:222-227`, identical | `compute_surrogate_loss`, lines 172-174, identical (test) |
| $`\epsilon`$ | 0.2 (Table 1) | `clip_range=0.2` | `clip_ratio: 0.2` |
| Advantage normalization | not in the paper | per minibatch (`ppo.py:219`) | over the whole rollout (`buffers.py:146`) |
| GAE | Eqs. 11-12 | `common/buffers.py` | `buffers.py:128-146`, equal to Eqs. 11-12 (test) |
| Value loss | $`c_1(V-V^{targ})^2`$ | MSE, optional clip (`clip_range_vf=None`) | always clipped with `clip_ratio` (lines 191-196) |
| $`c_1`$ | not needed with separate nets (p. 6) | `vf_coef=0.5` | `value_loss_coeff: 0.01`, applied in `compute_value_loss` (line 198) |
| Entropy $`c_2`$ | 0 (MuJoCo), 0.01 (Atari) | `ent_coef=0.0` | `entropy_coeff: 0.005` |
| KL use | penalty $`\beta`$ (Sec. 4) or Adam step from KL (Table 4) | early stop if approx. KL > 1.5 x `target_kl` (`ppo.py:263-268`) | learning rate / 1.5 if KL > 2 x target, x 1.5 if KL < target / 1.5 (`adjust_learning_rate`) |
| Grad clipping | not stated | `max_grad_norm=0.5` | `max_grad_norm: 0.5`, joint actor and critic norm |
| Rollout, epochs, minibatch | 2048, 10, 64 | 2048, 10, 64 | 2048, 10, 1024 |
| Network | 2 x 64 tanh | `[64, 64]` tanh by default | `[256, 128, 128]` |

SB3 states this itself (docs note):

<!-- ste-lint: off -->
> "PPO contains several modifications from the original algorithm not documented by OpenAI: advantages are normalized and value function can be also clipped."
<!-- ste-lint: on -->

The test
`test_sb3_without_extras_is_minus_eq9` shows that SB3's loss equals $`-L^{CLIP+VF+S}`$ when these extras are off.

### Where the course code puts the coefficients

`PPOAgent.update` adds `surrogate_loss + value_loss + entropy_loss` without visible weights.
The weights sit inside the loss functions: `compute_surrogate_loss` returns $`c_s L`$ (`ex3_ppo.py:176`),
`compute_value_loss` returns $`c_v L^{VF}`$ (`:198`), `compute_entropy_loss` returns $`-c_2 S`$ (`:206`).
So the config value `value_loss_coeff: 0.01` is the $`c_1`$ of Eq. (9). The test
`test_course_applies_the_configured_loss_coefficients` checks the scaling.
The actor and the critic share one gradient-norm clip (`max_grad_norm: 0.5`).

Correction of 2026-11-28: an earlier version of this digest said that the code ignores `value_loss_coeff`.
That was wrong. The first check read only `update()` and missed the scaling inside the loss functions.

## Clip sweep on the SO-100 task (ours)

The paper's Table 1 says clip 0.2 is best and 0.3 is worse. We ran the same three values on the course task.
Setup: Exercise 3 agent, SO-100 reach task, 3 seeds per value, Slurm arrays 26009180 and 26012920 (2026-11-28).
Launcher and lesson: [`reinforcement_learning/experiments/`](../../reinforcement_learning/experiments/README.md).

![PPO clip sweep](../../reinforcement_learning/experiments/figures/ppo_so100_clip_2m.png)

| Clip | Return at 2.05M steps | Tracking error at 2.05M | Return at 1.0M, fixed learning rate 1e-3 |
|---|---:|---:|---:|
| 0.1 | 49.5 ± 1.4 | 10.8 ± 1.2 mm | 42.7 ± 1.1 |
| 0.2 | 45.2 ± 0.6 | 8.3 ± 0.8 mm | 44.8 ± 1.7 |
| 0.3 | 12.8 ± 0.4 | 59.2 ± 14.0 mm | 43.3 ± 4.4 |

Mean ± standard deviation over 3 seeds, last 10 iterations. Source: `experiments/figures/*_summary.csv`.

| Observation | Reason |
|---|---|
| Clip 0.3 is worst with the default settings, as in the paper. | The larger steps raise the KL. The course rule then cuts the learning rate (`adjust_learning_rate`). |
| The cause is the learning-rate rule, not the clip alone. | With clip 0.3 the rate sits at its floor 1e-5 in 67 % of the iterations. With 0.1 or 0.2: in 1 %. |
| With a fixed learning rate, clip 0.3 recovers and 0.2 ranks first. | All three are then within the seed spread. Clip 0.3 turns unstable near 0.8M steps. |

Do not compare these numbers one to one with Table 1 of the paper.
Differences: one task, raw returns, KL-adaptive learning rate, clipped value loss, minibatch 1024, a larger ReLU network, entropy bonus 0.005.

Teach-back question: "Why can a hyperparameter look bad only because of another hyperparameter?"

## Verification

| Check | Command (from `reinforcement_learning/`) | Result on 2026-11-28 |
|---|---|---|
| Paper conformance | `pixi run --frozen python -m pytest -q tests/test_ppo_paper.py` | 14 passed |
| Clip-ratio sweep on SO-100 | `pixi run --frozen python -m experiments.run ppo --clip_ratio 0.1 0.2 0.3 --seed 0 10 20 --backend slurm` | Slurm 26009180, 3 seeds, 2.05M steps: return 49.5 / 45.2 / 12.8 for clip 0.1 / 0.2 / 0.3. Details below. |
| Not done | Full MuJoCo benchmark of Table 1 | needs 21 runs x 1M steps per setting |
