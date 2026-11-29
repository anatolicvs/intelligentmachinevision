# Advanced model-free RL algorithms: CMU 16-831 lecture 11 digest

> **In one sentence.** This note answers how the main model-free reinforcement learning (RL) algorithms work and how they relate.
> It covers DQN, policy gradient, actor-critic, NPG, TRPO, PPO, DDPG and SAC, and when to pick each one.

| Item | Value |
|---|---|
| Topic | CMU 16-831 Lecture 11, "Advanced RL Algorithms" (Spring 2024, instructor Guanya Shi) |
| Source | [Lecture_11-Advanced_RL.pdf](../materials/Lecture_11-Advanced_RL.pdf) (26 slides). Slide credits stated on the deck: some slides from 16-831 22F/23F, Berkeley CS 285 (Levine), CMU 10-703. Homework files: [ex2_dqn_config.py](../../reinforcement_learning/exercises/ex2_dqn_config.py), [ex3_ppo_config.py](../../reinforcement_learning/exercises/ex3_ppo_config.py), [ex4_sac_config.py](../../reinforcement_learning/exercises/ex4_sac_config.py), [ex4_sac.py](../../reinforcement_learning/exercises/ex4_sac.py) |
| Compiled | The original note gives no date |
| Read this when | You prepare for interview questions on model-free RL. Or you must pick an RL algorithm for a robot task |
| Search words | reinforcement learning, model-free RL, DQN, policy gradient, REINFORCE, actor-critic, NPG, TRPO, PPO, trust region, DDPG, SAC, GAE, RLHF |

## At a glance

1. Model-free RL has three families: value-based, policy gradient and actor-critic. They differ in what they learn. See [S6](#s6-taxonomy-of-mfrl).
2. Sample efficiency falls from model-based methods to on-policy policy gradient. A "more efficient" method is not necessarily faster on the wall clock. See [S11](#s11-sample-efficiency-spectrum).
3. The natural policy gradient measures the step with the Fisher matrix. So it measures the step in policy space, not in parameter space. See [S14](#s14-why-the-2-norm-is-the-wrong-metric) and [S15](#s15-npg-the-fix).
4. The performance-difference identity gives the gain of a new policy. But it needs trajectories of the new policy. See [section 3.6](#36-performance-difference-identity).
5. TRPO reweights the actions exactly and accepts an error for the states. The trust region bounds that error. See [section 3.7](#37-importance-sampling-and-the-trust-region-approximation).
6. PPO clips the probability ratio, and the min makes the objective a pessimistic lower bound. The slide says "epsilon = 0.2 works well." See [S21](#s21-ppo-clipped-objective) and [S22](#s22-why-min-and-clip).
7. DDPG and SAC are off-policy actor-critic methods for continuous actions. SAC adds an entropy bonus with a learned temperature. See [section 3.9](#39-ddpg) and [section 3.10](#310-sac).
8. RLHF reuses the trust-region idea as a KL penalty to the base model. See [S24](#s24-ppo-in-rlhf-for-llms).
9. [Section 5](#5-interview-questions-derivable-from-this-lecture) has 21 interview questions with answers.
   [Section 6](#6-how-this-connects-to-the-agile-robots-job) ties the lecture to the Agile Robots job.

## Big picture

```mermaid
flowchart TD
    MF["Model-free RL"] --> VB["Value-based: DQN, DDQN"]
    MF --> PG["Policy gradient: REINFORCE"]
    MF --> AC["Actor-critic: online AC, DDPG, TD3, SAC"]
    PG --> NPG["NPG: Fisher-metric step"]
    PG --> PDI["Performance-difference identity"]
    PDI --> IS["Importance sampling, small policy distance"]
    IS --> TRPO["TRPO: surrogate with KL constraint"]
    NPG --> TRPO
    TRPO --> PPO["PPO: clipped surrogate"]
    PPO --> ROB["Robot learning in simulation: ABS, RMA"]
    PPO --> RLHF["RLHF: PPO with KL penalty to the base model"]
```

## Contents

<!-- toc:start -->

- [At a glance](#at-a-glance)
- [Big picture](#big-picture)
- [How to read this note](#how-to-read-this-note)
- [Words and symbols](#words-and-symbols)
  - [Words](#words)
  - [Symbols](#symbols)
  - [Abbreviations](#abbreviations)
- [1. Outline of the deck](#1-outline-of-the-deck)
- [2. Key ideas slide by slide](#2-key-ideas-slide-by-slide)
- [3. Key equations and algorithms](#3-key-equations-and-algorithms)
  - [3.1 Bellman optimality and Q-learning](#31-bellman-optimality-and-q-learning)
  - [3.2 DQN](#32-dqn)
  - [3.3 DQN extensions](#33-dqn-extensions)
  - [3.4 Policy gradient theorem and REINFORCE](#34-policy-gradient-theorem-and-reinforce)
  - [3.5 Actor-critic](#35-actor-critic)
  - [3.6 Performance-difference identity](#36-performance-difference-identity)
  - [3.7 Importance sampling and the trust-region approximation](#37-importance-sampling-and-the-trust-region-approximation)
  - [3.8 NPG, TRPO, PPO](#38-npg-trpo-ppo)
  - [3.9 DDPG](#39-ddpg)
  - [3.10 SAC](#310-sac)
  - [3.11 One-line comparison](#311-one-line-comparison)
- [4. Claims and numbers worth remembering](#4-claims-and-numbers-worth-remembering)
- [5. Interview questions derivable from this lecture](#5-interview-questions-derivable-from-this-lecture)
- [6. How this connects to the Agile Robots job](#6-how-this-connects-to-the-agile-robots-job)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| [reconstructed] | The deck only names the algorithm. The equations come from the author's own knowledge, not from the slides. |
| [not on slides] | The author added the material: paper details, practical implementation notes. Variants give the reason: [not on slides, standard], [year not on slides], [not on slides, from the papers, unverified numbers]. |
| unverified | The author did not verify the statement. Section 6 labels anything company-specific beyond the job posting "unverified". |
| S1 to S25 | Slide numbers. Section 2 has one block for each slide that the original describes. |
| Q1 to Q21 | The interview questions of section 5. |
| Link 1 to Link 6 | The connections of section 6 to the job. |
| hw4 | The ETH course homework, with files in `reinforcement_learning/exercises/`. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short restatement of an answer. It adds no fact. |
| **Source.** | The slide numbers, the paper or the file of a block, and its marker. |

The original describes its provenance:

- Everything in sections 1, 2 and 4 that the note attributes to a slide number comes directly from the deck.
- The author re-typed the equations of section 3 from the slides. The author cross-checked them against own knowledge.
- Where the deck only *names* an algorithm, the equations are **reconstructed from the author's own knowledge**. They carry the marker [reconstructed].
  - The deck lists DQN extensions, DDPG and SAC as "algorithms we have introduced" in earlier lectures. This deck does not derive them.
- Material that is not on the slides carries the marker [not on slides]: paper details, practical implementation notes.
- Cross-references to the ETH course homework use the actual files in `reinforcement_learning/exercises/`: `ex2_dqn_config.py`, `ex3_ppo_config.py`, `ex4_sac_config.py`, `ex4_sac.py`.
- No teammate research notes on Agile Robots existed when the author wrote this digest.
  - So section 6 uses only the job posting and general robotics knowledge.
  - Anything company-specific beyond the posting has the label "unverified".

| Goal | Read |
|---|---|
| Review fast before an interview | [At a glance](#at-a-glance), [section 4](#4-claims-and-numbers-worth-remembering), [section 5](#5-interview-questions-derivable-from-this-lecture) |
| Follow the lecture slide by slide | [Section 1](#1-outline-of-the-deck), [section 2](#2-key-ideas-slide-by-slide) |
| Find a formula or a derivation | [Section 3](#3-key-equations-and-algorithms), the [Symbols](#symbols) table |
| Connect the lecture to the job | [Section 6](#6-how-this-connects-to-the-agile-robots-job) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Model-free RL | RL without a model of the dynamics. The unknown dynamics drop out of the policy gradient. | [Section 3.4](#34-policy-gradient-theorem-and-reinforce) |
| Value-based method | It learns the value or Q-function of the optimal policy. The policy is the argmax. | [S6](#s6-taxonomy-of-mfrl) |
| Policy-gradient method | It optimizes the policy parameters directly. | [S6](#s6-taxonomy-of-mfrl) |
| Actor-critic method | A critic estimates the value of the current policy. The actor uses it to improve the policy. | [S6](#s6-taxonomy-of-mfrl) |
| On-policy | The method needs fresh samples from the current policy for each update. | [Q1](#q1-taxonomy-of-model-free-rl-and-when-to-pick-each-family) |
| Off-policy | The method can learn from any stored transitions, for example from a replay buffer. | [Section 3.9](#39-ddpg) |
| Replay buffer | A store of past transitions. Training samples minibatches from it. | [Section 3.2](#32-dqn) |
| Target network | A copy of the Q-network that changes slowly. It gives the regression target. | [Section 3.2](#32-dqn) |
| Advantage | How much better an action is than the value of its state: $`Q^\pi - V^\pi`$. | [Section 3.5](#35-actor-critic) |
| Reward-to-go | The sum of the rewards from step $`t`$ onward. | [Section 3.4](#34-policy-gradient-theorem-and-reinforce) |
| Baseline | A state-dependent term that the gradient subtracts. The gradient stays unbiased. | [Section 3.4](#34-policy-gradient-theorem-and-reinforce) |
| Generalized advantage estimation | A weighted sum of TD errors. One parameter trades bias against variance. | [Generalized advantage estimation](#generalized-advantage-estimation) |
| Sample efficiency | How few samples a method needs to learn. | [S11](#s11-sample-efficiency-spectrum) |
| Wall-clock time | The real time that training takes. | [S11](#s11-sample-efficiency-spectrum) |
| Trust region | A limit on how far one update moves the policy. | [S17](#s17-why-the-identity-is-both-useful-and-useless) |
| Fisher information matrix | The local metric of NPG. It is the second-order expansion of the KL divergence. | [S15](#s15-npg-the-fix) |
| Natural gradient | The gradient multiplied by the inverse Fisher matrix. | [S15](#s15-npg-the-fix) |
| Performance-difference identity | The gain of a new policy as the discounted advantage of the old policy along new trajectories. | [Section 3.6](#36-performance-difference-identity) |
| Importance sampling | Reweight samples of one distribution to get an expectation under another. | [Section 3.7](#37-importance-sampling-and-the-trust-region-approximation) |
| Surrogate objective | The objective that TRPO and PPO maximize with samples of the old policy. | [Section 3.7](#37-importance-sampling-and-the-trust-region-approximation) |
| Probability ratio | The probability of an action under the new policy, divided by its probability under the old policy. | [S21](#s21-ppo-clipped-objective) |
| Clip band | The interval from 1 - epsilon to 1 + epsilon. PPO stops rewarding ratios outside it. | [S21](#s21-ppo-clipped-objective) |
| Polyak averaging | The target parameters move a small step toward the online parameters. | [Section 3.9](#39-ddpg) |
| Maximum-entropy objective | The reward plus a bonus for the entropy of the policy. | [Section 3.10](#310-sac) |
| Temperature | The weight of the entropy bonus in SAC. SAC learns it. | [Section 3.10](#310-sac) |
| Reparameterization trick | Write the action as a function of the state and of Gaussian noise. | [Section 3.10](#310-sac) |
| Telescoping | A sum in which consecutive terms cancel. | [Section 3.6](#36-performance-difference-identity) |
| Residual RL | A learned corrective term on top of a classical controller. | [Q15](#q15-algorithm-choice-for-2-hours-of-real-robot-time) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`s`$, $`a`$ | State, action. | [Section 1](#1-outline-of-the-deck) |
| $`r`$ | Reward. | [S7](#s7-recap-of-q-learning-and-dqn) |
| $`r_t(\theta')`$ | The probability ratio of PPO. It is not a reward. | [S21](#s21-ppo-clipped-objective) |
| $`\gamma`$ | Discount factor. | [Section 1](#1-outline-of-the-deck) |
| $`\theta`$, $`\theta'`$ | Parameters of the old and of the new policy. In DDPG, $`\theta'`$ are the parameters of the target actor. | [Section 1](#1-outline-of-the-deck) |
| $`\pi_\theta`$ | Policy with parameters $`\theta`$. | [Section 1](#1-outline-of-the-deck) |
| $`J(\theta)`$ | Objective: the expected return of the policy. | [Section 1](#1-outline-of-the-deck) |
| $`\tau`$ | A trajectory. | [Section 1](#1-outline-of-the-deck) |
| $`\tau`$ (DDPG, SAC) | The Polyak coefficient. | [Section 3.9](#39-ddpg) |
| $`p_\theta(\tau)`$ | Trajectory distribution under $`\pi_\theta`$. | [Section 1](#1-outline-of-the-deck) |
| $`R(\tau)`$ | Return of a trajectory. | [S8](#s8-recap-of-policy-gradient) |
| $`Q^\pi`$, $`V^\pi`$, $`A^\pi`$ | Q-function, value function and advantage of the policy $`\pi`$. | [S9](#s9-recap-of-actor-critic) |
| $`Q^*`$ | Optimal Q-function. | [Section 3.1](#31-bellman-optimality-and-q-learning) |
| $`Q_\phi`$, $`V_\phi`$ | Learned critic with parameters $`\phi`$. | [S7](#s7-recap-of-q-learning-and-dqn) |
| $`\phi^-`$ | Target network parameters of DQN. | [S7](#s7-recap-of-q-learning-and-dqn) |
| $`\phi'`$ | Target critic parameters of DDPG and SAC. | [Section 3.9](#39-ddpg) |
| $`\mathcal{D}`$ | Replay buffer. | [Section 3.2](#32-dqn) |
| $`\epsilon`$ | Size of the trust region, or the PPO clip parameter. In the bound of the TRPO paper: the largest absolute advantage. | [Section 1](#1-outline-of-the-deck) |
| $`\delta`$ | KL bound in the TRPO solver and in Q8. Slide 22 uses it for the clip parameter. | [S22](#s22-why-min-and-clip) |
| $`\delta_t`$ | TD error in GAE. | [Generalized advantage estimation](#generalized-advantage-estimation) |
| $`\alpha`$ | Learning rate. In SAC: the temperature. In prioritized replay: the exponent. | [S13](#s13-npg-motivation) |
| $`\eta`$ | Learning rate of Q-learning and DQN. | [Section 3.1](#31-bellman-optimality-and-q-learning) |
| $`\lambda`$ | GAE parameter. | [Generalized advantage estimation](#generalized-advantage-estimation) |
| $`\lambda_{\mathrm{KL}}`$ | Weight of the KL penalty in RLHF. | [S24](#s24-ppo-in-rlhf-for-llms) |
| $`\beta`$ | Adaptive KL weight of PPO-Penalty. | [Practical PPO](#practical-ppo) |
| $`F`$ | Fisher information matrix. | [S15](#s15-npg-the-fix) |
| $`g`$ | The gradient $`\nabla J`$. | [NPG constrained problem and update](#npg-constrained-problem-and-update) |
| $`D(\pi_\theta, \pi_{\theta'})`$ | A distance between two policies. | [S15](#s15-npg-the-fix) |
| $`D_{\mathrm{KL}}`$ | Kullback-Leibler divergence. | [S19](#s19-trpo) |
| $`L^{\text{CLIP}}`$ | Clipped surrogate objective of PPO. | [Section 1](#1-outline-of-the-deck) |
| $`\mu_\theta`$ | Deterministic actor of DDPG. | [Section 3.9](#39-ddpg) |
| $`H`$, $`H_{\text{target}}`$ | Entropy, and the target entropy of SAC. | [Practical PPO](#practical-ppo) |
| $`d^{\pi}`$ | Discounted state-visitation distribution. | [Section 3.6](#36-performance-difference-identity) |
| $`C`$ | Target-update interval of DQN. In the bound of the TRPO paper: a constant. | [Section 3.2](#32-dqn) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| A2C | Advantage actor-critic |
| A3C | Asynchronous advantage actor-critic |
| ABS | Agile But Safe |
| AC | Actor-critic |
| BC | Behavior cloning |
| CG | Conjugate gradient |
| CMU | Carnegie Mellon University |
| D4PG | Distributed distributional DDPG |
| DDPG | Deep Deterministic Policy Gradient |
| DDQN | Double DQN |
| DoF | Degrees of freedom |
| DQN | Deep Q-Network |
| env | Environment |
| FQI | Fitted Q-iteration |
| GAE | Generalized advantage estimation |
| GPU | Graphics processing unit |
| HER | Hindsight experience replay |
| ICLR | International Conference on Learning Representations |
| ICML | International Conference on Machine Learning |
| IK | Inverse kinematics |
| IL | Imitation learning |
| KL | Kullback-Leibler |
| LLM | Large language model |
| LM | Language model |
| LQR | Linear-quadratic regulator |
| lr | Learning rate |
| MADDPG | Multi-agent DDPG |
| MBRL | Model-based RL |
| MFRL | Model-free RL |
| MLP | Multilayer perceptron |
| MPC | Model predictive control |
| MSE | Mean squared error |
| NeurIPS | Conference on Neural Information Processing Systems |
| NPG | Natural policy gradient |
| OU | Ornstein-Uhlenbeck |
| PG | Policy gradient |
| PPO | Proximal Policy Optimization |
| QR-DQN | Quantile regression DQN |
| RL | Reinforcement learning |
| RLHF | Reinforcement learning from human feedback |
| RMA | Rapid Motor Adaptation |
| RSS | Robotics: Science and Systems |
| SAC | Soft Actor-Critic |
| SGD | Stochastic gradient descent |
| std | Standard deviation |
| TD | Temporal difference |
| TD3 | Twin Delayed DDPG |
| TRPO | Trust Region Policy Optimization |
| VLA | Vision-language-action |

## 1. Outline of the deck

> **Plain words.** The deck has two parts. Part A compares the families of model-free reinforcement learning (RL). Part B explains three methods that keep each policy update small.

| Slides | Block | Content |
|---|---|---|
| 1 to 3 | Front matter | Title with the OpenAI "taxonomy of RL algorithms" figure. Recording reminder. Course structure: this deck is Topic group 4, model-free RL. |
| 4 to 5 | Outline, Part A | Taxonomy of model-free RL (MFRL). Recaps of Q-learning, policy gradient, actor-critic. The trade-offs between them. |
| 4 to 5 | Outline, Part B | Natural policy gradient (NPG), Trust Region Policy Optimization (TRPO), Proximal Policy Optimization (PPO). A pointer to Deep Q-Network (DQN) + extensions, Deep Deterministic Policy Gradient (DDPG) and Soft Actor-Critic (SAC), covered earlier. |
| 6 | Taxonomy | Value-based, policy-gradient and actor-critic methods. The generic three-box RL loop: generate samples, fit a model / estimate return, improve the policy. |
| 7 | Recap of Q-learning | Bellman optimality equation. DQN algorithm: epsilon-greedy, replay buffer, target network. |
| 8 | Recap of policy gradient | Trajectory distribution, objective, policy gradient theorem, REINFORCE loop. |
| 9 | Recap of actor-critic | Policy gradient with a learned value baseline. Temporal-difference (TD) advantage estimate. Online actor-critic loop. |
| 10 to 11 | Trade-offs | Why there are so many algorithms. The sample-efficiency spectrum, from model-based over off-policy Q, actor-critic and on-policy policy gradient (PG) to evolutionary. "sample-efficient is not the same as wall-clock-efficient". |
| 12 | Outline | Transition to Part B. |
| 13 to 15 | NPG | Policy gradient as a constrained step. Why the Euclidean constraint on parameters is wrong (Peters & Schaal example of a linear-quadratic regulator, LQR). The Fisher information metric. The natural gradient update. |
| 16 to 18 | Policy gradient as policy iteration | The performance-difference identity $`J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t A^{\pi_\theta}(s_t, a_t) \right]`$, with proof. The chicken-and-egg problem. Importance sampling. The approximation is valid when the two policies are close. |
| 19 | TRPO | Surrogate objective with importance ratio and Kullback-Leibler (KL) trust-region constraint (Schulman et al.). |
| 20 to 22 | PPO | TRPO's constrained non-convex problem is hard. The PPO clipped surrogate $`L^{\text{CLIP}}`$ with $`\epsilon = 0.2`$. Why both min and clip. The pessimistic lower bound. |
| 23 | PPO in robot learning | "Agile But Safe" (He, Zhang, Xiao, He, Liu, Shi; CMU + ETH Zurich). "RMA: Rapid Motor Adaptation for Legged Robots" (Kumar, Fu, Pathak, Malik). |
| 24 | PPO in RLHF for LLMs | Hugging Face figure of reinforcement learning from human feedback (RLHF) for large language models (LLMs). Preference reward model, PPO update with a KL penalty to the base model. |
| 25 | Summary | Covered: DQN + extensions (Double DQN, DDQN), DDPG, SAC, NPG, TRPO, PPO. Others named: A3C/A2C (parallel training), D4PG (distributional DDPG), MADDPG (multi-agent DDPG). "The best way to learn them is to implement them yourself!" |
| 26 | Thank you | None. |

## 2. Key ideas slide by slide

> **Plain words.** One block for each slide. Each block keeps the key idea of the slide in condensed form.

#### S1. Title and the OpenAI taxonomy figure

**Source.** Slide 1. The figure credit on the slide: "Taxonomy of RL algorithms, OpenAI", i.e. the Spinning Up figure.

> **Plain words.** Every RL method sits on one map. The first split is model-free or model-based.

RL algorithms split into model-free and model-based. The figure shows these branches:

| Branch | Sub-branch | Algorithms |
|---|---|---|
| Model-free | *Policy optimization* | Policy Gradient, A2C/A3C, PPO, TRPO |
| Model-free | *Q-learning* | DQN, C51, QR-DQN, HER |
| Model-free | Drawn in between | DDPG, TD3, SAC. They combine both. |
| Model-based | *Learn the model* | World Models, I2A, MBMF, MBVE |
| Model-based | *Given the model* | AlphaZero |

#### S6. Taxonomy of MFRL

> **Plain words.** The three families differ in what they learn.
> Value-based methods learn the value of the best policy.
> Policy-gradient methods change the policy directly.
> Actor-critic methods score the current policy and use the score to improve it.

| Family | Examples | What it estimates or optimizes |
|---|---|---|
| Value-based | FQI, DQN | The value or Q-function of the *optimal policy*. There is no explicit policy. The policy is implicit through argmax. |
| Policy-gradient | REINFORCE, NPG | The policy parameters, directly. |
| Actor-critic | SAC, DDPG | The value or Q-function of the *current policy*. The method uses it to improve the policy. |

All of them instantiate the same loop:

```mermaid
flowchart LR
    A["Generate samples (run the policy)"] --> B["Fit a model / estimate the return"]
    B --> C["Improve the policy"]
    C --> A
```

#### S7. Recap of Q-learning and DQN

> **Plain words.** Learn a score for each action. Then take the action with the best score.

DQN builds on the Bellman optimality equation. The steps of DQN:

1. An epsilon-greedy policy picks the action $`a`$. Observe $`(s, a, s', r)`$.
2. Push the transition into the replay buffer.
3. Sample a minibatch. Compute the target with the *target network* $`\phi^-`$: $`y_i = r(s_i, a_i) + \gamma \max_{a'} Q_{\phi^-}(s'_i, a')`$.
4. Take a semi-gradient step on $`\phi`$.
5. Periodically copy $`\phi^- \leftarrow \phi`$.

The slide maps DQN to the loop picture:

| Box of the loop | In DQN |
|---|---|
| "fit a model" | The regression $`Q_\phi(s, a) \leftarrow r + \gamma \max_{a'} Q_\phi(s', a')`$ |
| "improve the policy" | $`a = \arg\max_a Q_\phi(s, a)`$ |

#### S8. Recap of policy gradient

> **Plain words.** Run the policy. Push up the chance of the actions that led to a high return.

The slide gives three formulas: the trajectory distribution, the objective and the policy gradient theorem.

```math
\begin{aligned}
p_\theta(\tau) &= p(s_1) \prod_t \pi_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)
\\ J(\theta) &= \mathbb{E}_{\tau \sim p_\theta}\left[ \sum_t r(s_t, a_t) \right]
\\ \nabla_\theta J &= \mathbb{E}_{\tau \sim p_\theta}\left[ R(\tau) \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right]
\end{aligned}
```

REINFORCE has three steps:

1. Sample trajectories.
2. Form the Monte-Carlo gradient estimate.
3. Take a gradient ascent step.

The loop picture uses the reward-to-go as the return estimate:

```math
\hat{Q}(x_t, u_t) = \sum_{t' \ge t} r(x_{t'}, u_{t'})
```

#### S9. Recap of actor-critic

> **Plain words.** Score each action against the value of its state. A critic learns that value.

**Rule.** Policy gradient with a baseline:

```math
\nabla_\theta J \propto \mathbb{E}_{s \sim p_\theta,\, a \sim \pi_\theta}\left[ \left( Q^\pi(s, a) - V^\pi(s) \right) \nabla_\theta \log \pi_\theta(a \mid s) \right]
```

- Learn $`V^\pi_\phi(s)`$.
- Estimate the advantage by the one-step TD form: $`A(s, a) \approx r + \gamma V_\phi(s') - V_\phi(s)`$.

The online actor-critic loop:

1. Take an action.
2. Update $`\hat{V}_\phi`$ toward $`r + \gamma \hat{V}_\phi(s')`$.
3. Compute $`\hat{A}`$.
4. Take a policy gradient step with $`\nabla \log \pi(a \mid s)\, \hat{A}`$.

#### S10. Trade-offs between algorithms

> **Plain words.** No algorithm is best everywhere. The application decides.

The slide asks: why are there so many RL algorithms, even inside model-free RL?
The answer: there is no "perfect" algorithm. The choice depends on the application.
The slide names four axes:

| Axis | Detail |
|---|---|
| (a) Sampling efficiency | |
| (b) Stability and ease of use | |
| (c) Assumptions | Stochastic vs deterministic dynamics. Continuous vs discrete actions. Finite vs infinite horizon. |
| (d) What is easy or hard in a given setting | Learning a value function, a policy, or a model. |

This last question, "which of value / policy / model is easiest to learn here?", is a useful interview framing.

#### S11. Sample-efficiency spectrum

**Source.** From CS 285.

> **Plain words.** Some methods need few samples. Others need many. A method with few samples is not always the faster one on the clock.

From most to least sample-efficient:

1. Model-based shallow RL.
2. Model-based deep RL.
3. Off-policy Q-function learning.
4. Actor-critic style methods.
5. On-policy policy gradient algorithms.
6. Evolutionary / gradient-free algorithms.

Off-policy methods sit on the efficient side. On-policy methods sit on the inefficient side.

The slide states two caveats explicitly:

1. "This is only a general trend".
2. **"more efficient" does not necessarily mean shorter wall-clock time**, because generating samples might be extremely fast (e.g. in simulation).

**Why it matters.** This is the single most practically important claim in the deck for a robotics engineer.
With a GPU-parallel simulator, an on-policy method like PPO is often the fastest way to a working policy.
This holds although PPO is the least sample-efficient.

#### S13. NPG motivation

**Source.** Kakade 2001, "A Natural Policy Gradient".

> **Plain words.** A gradient step is a step of limited size in the best direction. We can write it that way.

Plain gradient ascent is $`\theta' = \theta + \alpha \nabla J(\theta)`$.
Rewrite it as a constrained first-order step:

```math
\max_{\theta'}\ (\theta' - \theta)^\top \nabla J(\theta) \quad \text{s.t.} \quad \lVert \theta - \theta' \rVert^2 \le \epsilon
```

Here $`\epsilon`$ plays the role of the learning rate.

#### S14. Why the 2-norm is the wrong metric

> **Plain words.** Some parameters change the policy much more than others. A round ball in parameter space is a badly shaped safe region.

Some coordinates of $`\theta`$ change the *policy* much more than others.
So a Euclidean ball in parameter space is a badly shaped trust region.

**Example.** The example of Peters & Schaal 2008:

| Item | Value |
|---|---|
| Reward | $`r = -s^2 - a^2`$ |
| Policy | Gaussian: $`\log \pi_\theta(a \mid s) = -\tfrac{1}{2 \sigma^2} (k s - a)^2 + \text{const}`$ |
| Parameters | $`\theta = (k, \sigma)`$ |
| Optimum | $`k = -1`$ |

- In the "vanilla policy gradient" vector field, the arrows point almost entirely along the exploration parameter $`\sigma`$.
- The arrows barely point along the gain $`k`$.
- So the gradient shrinks exploration before it finds the right controller gain.

#### S15. NPG, the fix

> **Plain words.** Measure the step by how much the policy changes. Do not measure it by how much the parameters change.

**Idea.** Replace the parameter-space constraint with a distance between *policies*:

```math
\max_{\theta'}\ (\theta' - \theta)^\top \nabla J(\theta) \quad \text{s.t.} \quad D(\pi_\theta, \pi_{\theta'}) \le \epsilon
```

**Rule.** NPG uses the Fisher information matrix $`F`$ as the local metric.
The constraint becomes $`(\theta' - \theta)^\top F (\theta' - \theta) \le \epsilon`$.

```math
F = \mathbb{E}_{\pi_\theta}\left[ \nabla \log \pi_\theta(a \mid s)\, \nabla \log \pi_\theta(a \mid s)^\top \right]
```

The resulting update law:

```math
\theta' = \theta + \alpha F^{-1} \nabla J(\theta)
```

In the Peters & Schaal figure, the natural gradient field points straight at the optimum.

#### S16. Policy gradient as policy iteration: the identity

> **Plain words.** Run the new policy. Add up the advantages of the old policy along that run. The sum is the gain of the new policy.

Start from the discounted objective and the advantage-form gradient.
The *policy-iteration perspective* gives this identity:

```math
J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t A^{\pi_\theta}(s_t, a_t) \right]
```

The slide gives the full telescoping proof. [Section 3.6](#36-performance-difference-identity) reproduces it.

#### S17. Why the identity is both useful and useless

> **Plain words.** The identity looks great. But it needs runs of the new policy, and we do not have that policy yet.

- **Useful.** We could improve the policy by directly maximizing $`J(\theta') - J(\theta)`$ over $`\theta'`$.
- **Useless as written.** It is a chicken-and-egg problem. The expectation is over trajectories of the *new* policy $`p_{\theta'}`$. We cannot sample it without already knowing $`\theta'`$.

**Idea.** The key idea of TRPO/PPO: control the distance between $`\theta'`$ and $`\theta`$.
Then samples from $`p_\theta`$ can estimate $`J(\theta') - J(\theta)`$.

#### S18. Importance sampling

> **Plain words.** Reweight the actions of the old policy. For the states, accept a small error.

**Step 1.** Rewrite the expectation per time step.

```math
\sum_t \mathbb{E}_{s_t \sim p_{\theta'}(s_t)}\left[ \mathbb{E}_{a_t \sim \pi_{\theta'}(\cdot \mid s_t)}\left[ \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
```

**Step 2.** Importance-sample the *action* distribution.

```math
\mathbb{E}_{a_t \sim \pi_\theta}\left[ \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\, \gamma^t A^{\pi_\theta}(s_t, a_t) \right]
```

**Problem.** The state distribution $`s_t \sim p_{\theta'}(s_t)`$ remains. The slide circles it in red.

The slide asks: can we replace it by $`s_t \sim p_\theta(s_t)`$?
The slide answers: "Yes! If $`D(\pi_\theta, \pi_{\theta'})`$ is small."

#### S19. TRPO

> **Plain words.** Maximize the surrogate. Keep the new policy close to the old policy.

**Rule.** With that approximation, the update becomes:

```math
\begin{aligned}
\theta' \leftarrow\ &\arg\max_{\theta'} \sum_t \mathbb{E}_{s_t \sim p_\theta}\left[ \mathbb{E}_{a_t \sim \pi_\theta}\left[ \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\, \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
\\ &\text{s.t.} \quad D_{\mathrm{KL}}\left( \pi_{\theta'}(\cdot \mid s_t) \,\Vert\, \pi_\theta(\cdot \mid s_t) \right) \le \epsilon
\end{aligned}
```

**Source.** Paper: Schulman, Levine, Moritz, Jordan, Abbeel, "Trust Region Policy Optimization" (UC Berkeley).

**KL direction.** [not on slides]

- The slide writes the KL as $`\mathrm{KL}(\text{new} \,\Vert\, \text{old})`$.
- The TRPO paper uses the mean $`\mathrm{KL}(\text{old} \,\Vert\, \text{new})`$.
- To second order, both equal $`\tfrac{1}{2} (\delta\theta)^\top F (\delta\theta)`$.
- So the natural-gradient direction is the same.

#### S20. From TRPO to PPO

> **Plain words.** TRPO is hard to solve. PPO replaces the hard problem by a simpler objective.

- The TRPO update is a constrained non-convex optimization problem. It is complicated and hard/slow to solve.
- PPO instead designs a *surrogate objective*. Ordinary first-order methods can optimize it.

**Source.** Paper: Schulman, Wolski, Dhariwal, Radford, Klimov (OpenAI), "Proximal Policy Optimization Algorithms".

#### S21. PPO clipped objective

> **Plain words.** Cut the reward for ratios outside a narrow band. Then a big policy change gains nothing extra.

**Rule.** Define the probability ratio $`r_t(\theta')`$.
Replace the circled term $`r_t \gamma^t A`$ by $`L_t^{\text{CLIP}}(\theta')`$:

```math
\begin{aligned}
r_t(\theta') &= \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}
\\ L_t^{\text{CLIP}}(\theta') &= \min\left( r_t(\theta')\, \gamma^t A^{\pi_\theta}(s_t, a_t),\ \operatorname{clip}\left( r_t(\theta'),\, 1 - \epsilon,\, 1 + \epsilon \right) \gamma^t A^{\pi_\theta}(s_t, a_t) \right)
\end{aligned}
```

The slide says: "epsilon = 0.2 works well."

Two plots show $`L^{\text{CLIP}}`$ as a function of $`r`$:

| Case | Shape of the plot |
|---|---|
| $`A \gt 0`$ | Flat above $`1 + \epsilon`$. |
| $`A \lt 0`$ | Flat below $`1 - \epsilon`$. |

The red dot at $`r = 1`$ is the starting point of each update.

#### S22. Why min and clip

> **Plain words.** The clip alone would let a harmful move go free. The min keeps the penalty for it.

1. **Lower bound.** $`L_t^{\text{CLIP}}(\theta') \le r_t(\theta')\, \gamma^t A^{\pi_\theta}(s_t, a_t)`$. The clipped objective is a *pessimistic lower bound* on the unclipped importance-sampled objective.
2. **Clip alone fails.** With only the clip part, a "very bad" ratio would NOT be punished.
   - Example: $`r_t \ll 1`$ when $`A \gt 0`$. The new policy made a good action much less likely.
   - The clip sets this ratio to the constant $`1 - \epsilon`$. The term contributes zero gradient.
   - The $`\min`$ keeps the unclipped, lower value in exactly those cases. So the gradient pushes the ratio back.

The slide switches from $`\epsilon`$ to $`\delta`$ for the clip parameter. It is the same quantity.

#### S23. PPO in robot learning

> **Plain words.** Two papers train walking robots with PPO in simulation. The robots then walk in the real world.

The slide shows two legged-locomotion papers. Both train with PPO in simulation. Both deploy on real quadrupeds.

| Paper | Authors | Institutions | Note |
|---|---|---|---|
| "Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion" | He, Zhang, Xiao, He, Liu, Shi | CMU + ETH Zurich | Project page: agile-but-safe.github.io |
| "RMA: Rapid Motor Adaptation for Legged Robots" | Kumar, Fu, Pathak, Malik | UC Berkeley, CMU, Facebook | |

The pictures on the slide:

- A quadruped sprinting through a cluttered lab.
- A quadruped on leaves, grass, sand and rocks.

#### S24. PPO in RLHF for LLMs

> **Plain words.** A language model gets its reward from a learned preference model. A KL penalty keeps it close to the base model.

**Source.** The Hugging Face RLHF diagram.

The left of the diagram shows the reward model:

1. Start with a prompts dataset and an initial language model.
2. Humans rank the sampled outputs.
3. Train a reward (preference) model $`r_\theta`$ on (sample, reward) pairs.

The right of the diagram shows the RL step:

1. The inputs are prompts. The models are a frozen base LM and a tuned LM (the RL policy).
2. The reward is $`r_\theta(y \mid x)`$ minus a KL "prediction shift penalty". The formula is below the list.
3. Update with PPO: $`\theta \leftarrow \theta + \nabla_\theta J(\theta)`$.

```math
\text{reward} = r_\theta(y \mid x) - \lambda_{\mathrm{KL}}\, D_{\mathrm{KL}}\left( \pi_{\text{PPO}}(y \mid x) \,\Vert\, \pi_{\text{base}}(y \mid x) \right)
```

**Why it matters.** The same trust-region idea reappears as an explicit KL penalty to the base model.
The idea: do not move far from the reference policy.

#### S25. Summary

The deck covers these advanced *model-free and online* RL algorithms "people are using for robot learning":

- DQN and extensions (DDQN)
- DDPG
- SAC
- NPG
- TRPO
- PPO

The slide names these other algorithms:

- A3C/A2C for parallel training.
- D4PG (distributional DDPG).
- MADDPG (multi-agent DDPG).

The slide ends with: "The best way to learn them is to implement them yourself!"

## 3. Key equations and algorithms

> **Plain words.** The formulas of the lecture, one method after the other. Each method has its rule and its steps.

**Notation.** The [Symbols](#symbols) table defines the symbols of this section.
The letter $`\tau`$ is a trajectory.
Do not confuse it with the Polyak coefficient, also conventionally $`\tau`$, in [section 3.9](#39-ddpg) to [section 3.10](#310-sac).

### 3.1 Bellman optimality and Q-learning

**Source.** Slide 7.

> **Plain words.** The best value of an action is the reward plus the discounted best value of the next state.

**Rule.** The Bellman optimality equation:

```math
Q^*(s, a) = \sum_{s', r} p(s', r \mid s, a) \left[ r + \gamma \max_{a'} Q^*(s', a') \right]
```

**Tabular Q-learning.** [not on slides, standard] This is off-policy TD control.

```math
Q(s, a) \leftarrow Q(s, a) + \eta \left[ r + \gamma \max_{a'} Q(s', a') - Q(s, a) \right]
```

### 3.2 DQN

**Source.** Slide 7.

> **Plain words.** A neural network scores each action. A second copy of the network, which changes rarely, sets the target.

**Steps.**

| Step | Rule | Note |
|---|---|---|
| Collect | $`a = \epsilon\text{-greedy}(Q_\phi(s, \cdot))`$. Observe $`(s, a, s', r)`$. Then $`\mathcal{D} \leftarrow \mathcal{D} \cup \{(s, a, s', r)\}`$. | |
| Sample | A minibatch $`\{(s_i, a_i, s'_i, r_i)\} \sim \mathcal{D}`$ | |
| Target | $`y_i = r_i + \gamma \max_{a'} Q_{\phi^-}(s'_i, a')`$ | The bootstrap term is 0 if the state is terminal. |
| Loss | $`L(\phi) = \sum_i \left( Q_\phi(s_i, a_i) - y_i \right)^2`$ | |
| Update | $`\phi \leftarrow \phi - \eta \sum_i \left( Q_\phi(s_i, a_i) - y_i \right) \nabla_\phi Q_\phi(s_i, a_i)`$ | Semi-gradient: treat $`y_i`$ as a constant. |
| Every $`C`$ steps | $`\phi^- \leftarrow \phi`$ | |

**Why it matters.** The two stabilizers relative to naive neural fitted Q:

- **Replay buffer.** It breaks temporal correlation. It allows sample reuse.
- **Target network.** It gives a slowly moving regression target. Without it, the bootstrap target changes with every gradient step. Then training oscillates or diverges.

**Numbers.** Values in the ETH hw4 file [`ex2_dqn_config.py`](../../reinforcement_learning/exercises/ex2_dqn_config.py) (CartPole):

| Key | Value | Note |
|---|---|---|
| `gamma` | `0.99` | |
| `buffer_size` | `10000` | |
| `minimal_size` | `500` | Warm-up before training |
| `batch_size` | `64` | |
| `num_episodes` | `500` | |
| `lr` | `1e-3` | Tunable |
| `epsilon` | `0.03` | Tunable |
| `target_update` | `10` | Tunable |
| `hidden_dim` | `128` | Tunable |

### 3.3 DQN extensions

**Source.** [reconstructed; only "DDQN" is named on slide 25]

> **Plain words.** Double DQN changes one thing. One network picks the action. Another network scores it.

**Double DQN.** Van Hasselt, Guez, Silver 2016.
It decouples action *selection* (online net) from action *evaluation* (target net).
This reduces the overestimation bias of the max operator.

```math
y_i = r_i + \gamma\, Q_{\phi^-}\left( s'_i, \arg\max_{a'} Q_\phi(s'_i, a') \right)
```

**Other extensions named in the slide-1 taxonomy.**

- **C51 and QR-DQN.** Distributional RL. They learn the return distribution $`Z(s, a)`$ via a categorical / quantile parameterization, instead of only its mean.
- **HER.** Hindsight experience replay. It relabels failed goal-conditioned transitions with the goal that the agent actually achieved. So sparse-reward tasks still produce a learning signal.

**Standard further extensions.** [not on slides]

- Dueling networks: $`Q = V + A - \operatorname{mean} A`$.
- Prioritized replay: sample in proportion to $`\lvert \text{TD error} \rvert^\alpha`$. Correct with importance weights.
- n-step targets.
- Noisy nets.
- Rainbow combines them.

### 3.4 Policy gradient theorem and REINFORCE

**Source.** Slide 8.

> **Plain words.** Run the policy. Then make the actions of the high-return runs more likely.

**Rule.** The trajectory distribution, the objective and the policy gradient theorem:

```math
\begin{aligned}
p_\theta(\tau) &= p(s_1) \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)
\\ J(\theta) &= \mathbb{E}_{\tau \sim p_\theta}\left[ \sum_t r(s_t, a_t) \right]
\\ \nabla_\theta J &= \mathbb{E}_{\tau \sim p_\theta}\left[ R(\tau) \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right]
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`\tau`$ | One trajectory: the states and actions of one run. |
| $`R(\tau)`$ | The return of the trajectory. |

**Derivation sketch.** [not on slides]

**Step 1.** Apply the log-derivative trick.

```math
\nabla \mathbb{E}_{p_\theta}[R] = \int \nabla p_\theta(\tau)\, R(\tau)\, d\tau = \mathbb{E}_{p_\theta}\left[ \nabla \log p_\theta(\tau)\, R(\tau) \right]
```

**Step 2.** Take the gradient of the log of the trajectory distribution.
The start term $`p(s_1)`$ and the dynamics $`p(s_{t+1} \mid s_t, a_t)`$ do not depend on $`\theta`$.

```math
\nabla \log p_\theta(\tau) = \sum_t \nabla \log \pi_\theta(a_t \mid s_t)
```

**Why it matters.** The unknown dynamics drop out of the gradient.
This is why policy gradient is model-free.

**Steps of REINFORCE.** Repeat these steps:

1. Sample trajectories $`\tau^i`$ with the policy $`\pi_\theta`$.
2. Estimate the gradient from the samples. The formula is below the list.
3. Take one gradient ascent step: $`\theta \leftarrow \theta + \alpha \nabla J`$.

```math
\nabla J \approx \sum_i \left( \sum_t \nabla \log \pi_\theta(a_t^i \mid s_t^i) \right) \left( \sum_t r(s_t^i, a_t^i) \right)
```

**Variance reduction.** [the slide's loop uses reward-to-go]

- Replace $`R(\tau)`$ by the reward-to-go $`\hat{Q}(s_t, a_t) = \sum_{t' \ge t} r(s_{t'}, a_{t'})`$. The reason is causality: an action cannot affect a past reward.
- Subtract a baseline $`b(s_t)`$ that depends on the state only. The gradient stays unbiased, because $`\mathbb{E}_{a \sim \pi}[\nabla \log \pi(a \mid s)] = 0`$.

### 3.5 Actor-critic

**Source.** Slide 9.

> **Plain words.** Score each action against the value of its state. A critic learns that value.

**Rule.** The policy gradient with a baseline, and the one-step TD advantage:

```math
\begin{aligned}
\nabla_\theta J &\propto \mathbb{E}_{s \sim p_\theta,\, a \sim \pi_\theta}\left[ \left( Q^\pi(s, a) - V^\pi(s) \right) \nabla_\theta \log \pi_\theta(a \mid s) \right]
\\ &= \mathbb{E}\left[ A^\pi(s, a)\, \nabla_\theta \log \pi_\theta(a \mid s) \right]
\\ \hat{A}(s, a) &= r + \gamma V_\phi(s') - V_\phi(s)
\end{aligned}
```

**Steps.** Online actor-critic (slide 9):

1. Take $`a \sim \pi_\theta(\cdot \mid s)`$. Get $`(s, a, s', r)`$.
2. Update $`V_\phi`$ toward the target $`r + \gamma V_\phi(s')`$.
3. Compute $`\hat{A} = r + \gamma V_\phi(s') - V_\phi(s)`$.
4. Estimate the gradient: $`\nabla J \approx \nabla \log \pi_\theta(a \mid s)\, \hat{A}`$.
5. Update the policy: $`\theta \leftarrow \theta + \alpha \nabla J`$.

#### Generalized advantage estimation

**Source.** [not on slides; used in hw4 PPO with `gae_lambda = 0.95`]

> **Plain words.** Mix short and long look-ahead estimates of the advantage. One number sets the mix.

**Rule.** Generalized advantage estimation (GAE):

```math
\begin{aligned}
\delta_t &= r_t + \gamma V(s_{t+1}) - V(s_t)
\\ A_t^{\text{GAE}} &= \sum_{l \ge 0} (\gamma \lambda)^l\, \delta_{t+l}
\end{aligned}
```

| Value of $`\lambda`$ | Result | Bias and variance |
|---|---|---|
| $`\lambda = 0`$ | One-step TD advantage | Low variance, biased by errors of $`V`$ |
| $`\lambda = 1`$ | Monte-Carlo return minus $`V`$ | Unbiased, high variance |

### 3.6 Performance-difference identity

**Source.** Slide 16, with the proof.

> **Plain words.** Run the new policy. Score each step with the advantage of the old policy. The discounted sum of these scores is the gain of the new policy.

**Rule.** The performance-difference identity:

```math
J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_{t \ge 0} \gamma^t A^{\pi_\theta}(s_t, a_t) \right]
```

| Symbol | Meaning |
|---|---|
| $`\theta`$ | The parameters of the old policy. |
| $`\theta'`$ | The parameters of the new policy. |
| $`A^{\pi_\theta}`$ | The advantage under the old policy $`\pi_\theta`$. |

**Proof.** The steps are as on the slide.

**Step 1.** Write $`J(\theta)`$ as the expected value at the start state.

```math
J(\theta') - J(\theta) = J(\theta') - \mathbb{E}_{s_0 \sim p(s_0)}\left[ V^{\pi_\theta}(s_0) \right]
```

**Step 2.** Change the distribution of the expectation.
The start state $`s_0`$ has the same distribution under any policy.

```math
J(\theta') - J(\theta) = J(\theta') - \mathbb{E}_{\tau \sim p_{\theta'}}\left[ V^{\pi_\theta}(s_0) \right]
```

**Step 3.** Write the value at the start state as the difference of two sums (telescoping).

```math
J(\theta') - J(\theta) = J(\theta') - \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_{t \ge 0} \gamma^t V^{\pi_\theta}(s_t) - \sum_{t \ge 1} \gamma^t V^{\pi_\theta}(s_t) \right]
```

**Step 4.** Merge the two sums into one sum.

```math
J(\theta') - J(\theta) = J(\theta') + \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_{t \ge 0} \gamma^t \left( \gamma V^{\pi_\theta}(s_{t+1}) - V^{\pi_\theta}(s_t) \right) \right]
```

**Step 5.** Write $`J(\theta')`$ as an expectation of the discounted rewards.

```math
J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t r(s_t, a_t) \right] + \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t \left( \gamma V^{\pi_\theta}(s_{t+1}) - V^{\pi_\theta}(s_t) \right) \right]
```

**Step 6.** Join the two expectations.

```math
J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t \left( r(s_t, a_t) + \gamma V^{\pi_\theta}(s_{t+1}) - V^{\pi_\theta}(s_t) \right) \right]
```

**Step 7.** Replace the term in the round brackets by the advantage.

```math
J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t A^{\pi_\theta}(s_t, a_t) \right]
```

The last step uses $`Q^\pi(s, a) = \mathbb{E}_{s'}\left[ r + \gamma V^\pi(s') \right]`$ under the true dynamics.
The true dynamics are the same for both policies.

**Normalized form.** [not on slides]
The normalized form uses the discounted state-visitation distribution $`d^{\pi}`$:

```math
J(\theta') - J(\theta) = \frac{1}{1 - \gamma}\, \mathbb{E}_{s \sim d^{\pi_{\theta'}},\, a \sim \pi_{\theta'}}\left[ A^{\pi_\theta}(s, a) \right]
```

This is Kakade & Langford's (2002) performance difference lemma.

### 3.7 Importance sampling and the trust-region approximation

**Source.** Slides 18 to 19.

> **Plain words.** We have samples of the old policy only. A weight corrects the actions. For the states we accept a small error, and the error stays small only while the two policies are close.

**Start.** The right side of the identity of [section 3.6](#36-performance-difference-identity):

```math
\mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t A^{\pi_\theta}(s_t, a_t) \right]
```

**Step 1.** Write the expectation as a sum over the time steps, with the states outside and the actions inside.
This equality is exact.

```math
= \sum_t \mathbb{E}_{s_t \sim p_{\theta'}(s_t)}\left[ \mathbb{E}_{a_t \sim \pi_{\theta'}(\cdot \mid s_t)}\left[ \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
```

**Step 2.** Apply importance sampling over the actions.
This equality is exact importance sampling.

```math
= \sum_t \mathbb{E}_{s_t \sim p_{\theta'}(s_t)}\left[ \mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\left[ \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\, \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
```

**Step 3.** Swap the state distribution from $`p_{\theta'}(s_t)`$ to $`p_\theta(s_t)`$.
This step is an approximation. It holds if $`D(\pi_\theta, \pi_{\theta'})`$ is small.

```math
\approx \sum_t \mathbb{E}_{s_t \sim p_\theta(s_t)}\left[ \mathbb{E}_{a_t \sim \pi_\theta(\cdot \mid s_t)}\left[ \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\, \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
```

**Why it matters.** Only the third step, the swap of the state distribution, is an approximation.
The trust region bounds the error of this approximation.

**Bound of the TRPO paper.** [not on slides] TRPO paper, Theorem 1.

- $`L_\theta(\theta')`$ is the surrogate above, with two changes: it drops $`\gamma^t`$, and it uses $`d^{\pi_\theta}`$.
- The theorem gives a lower bound for $`J(\theta')`$. The formula is below the list.
- The constant is $`C = 4 \epsilon \gamma / (1 - \gamma)^2`$, with $`\epsilon = \max_{s, a} \lvert A^{\pi_\theta}(s, a) \rvert`$.
- To maximize the right-hand side is a minorization-maximization scheme. It gives monotonic improvement in theory.
- For practicality, TRPO replaces the max-KL by a mean-KL constraint.

```math
J(\theta') \ge L_\theta(\theta') - C\, D_{\mathrm{KL}}^{\max}(\pi_\theta, \pi_{\theta'})
```

### 3.8 NPG, TRPO, PPO

> **Plain words.** Each of the three methods limits how far one update moves the policy. They differ in how they set the limit.

#### NPG constrained problem and update

**Source.** Slides 13 to 15.

**Rule.** Natural policy gradient (NPG) solves a constrained problem.
The matrix $`F`$ is the Fisher information.

```math
\begin{aligned}
&\max_{\theta'}\ (\theta' - \theta)^\top \nabla J(\theta) \quad \text{s.t.} \quad (\theta' - \theta)^\top F\, (\theta' - \theta) \le \epsilon
\\ &F = \mathbb{E}_{s \sim d^{\pi_\theta},\, a \sim \pi_\theta}\left[ \nabla \log \pi_\theta(a \mid s)\, \nabla \log \pi_\theta(a \mid s)^\top \right]
\\ &\text{update:} \quad \theta' = \theta + \alpha F^{-1} \nabla J(\theta)
\end{aligned}
```

**Exact solution and geometry.** [not on slides]

- The exact solution of the constrained problem gives the step size. With $`g = \nabla J`$: $`\theta' - \theta = \sqrt{\epsilon / (g^\top F^{-1} g)}\; F^{-1} g`$.
- The Fisher matrix is the second-order expansion of the KL: $`D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\theta + d}) \approx \tfrac{1}{2} d^\top F d`$.
- The natural gradient is invariant to smooth reparameterizations of the policy. The Euclidean gradient is not.
- This is exactly the failure in the Peters & Schaal $`(k, \sigma)`$ example.

#### TRPO constrained problem and solver

**Source.** Slide 19.

**Rule.** Trust Region Policy Optimization (TRPO) maximizes the surrogate under a KL constraint.

```math
\begin{aligned}
\theta' \leftarrow\ &\arg\max_{\theta'} \sum_t \mathbb{E}_{s_t \sim p_\theta}\left[ \mathbb{E}_{a_t \sim \pi_\theta}\left[ \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}\, \gamma^t A^{\pi_\theta}(s_t, a_t) \right] \right]
\\ &\text{s.t.} \quad D_{\mathrm{KL}}\left( \pi_{\theta'}(\cdot \mid s_t) \,\Vert\, \pi_\theta(\cdot \mid s_t) \right) \le \epsilon
\end{aligned}
```

**Steps.** [not on slides] How TRPO solves the problem in practice:

1. Linearize the objective: $`g^\top d`$.
2. Quadratize the constraint: $`\tfrac{1}{2} d^\top F d \le \delta`$. Steps 1 and 2 give exactly the NPG problem.
3. Compute $`F^{-1} g`$ with conjugate gradient.
   - Use Fisher-vector products from automatic differentiation.
   - Never form $`F`$. Its size is $`\lvert \theta \rvert \times \lvert \theta \rvert`$.
4. Scale the step to $`\sqrt{2 \delta / (d^\top F d)}`$.
5. Run a backtracking line search on the *nonlinear* surrogate and the *exact* KL.
   - The line search guarantees both improvement and constraint satisfaction.

**Limit.** This is why TRPO is "complicated and hard/slow" (slide 20):

- It needs second-order machinery.
- It takes one policy step per batch.
- It is awkward with parameter sharing between actor and critic.
- It is awkward with recurrent / very large networks.

#### PPO-Clip objective

**Source.** Slides 21 to 22.

**Rule.** Proximal Policy Optimization (PPO) with clipping uses the ratio $`r_t`$ and the objective $`L_t^{\text{CLIP}}`$.
Here $`A_t = A^{\pi_\theta}(s_t, a_t)`$.

```math
\begin{aligned}
r_t(\theta') &= \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}
\\ L_t^{\text{CLIP}}(\theta') &= \min\left( r_t(\theta')\, \gamma^t A_t,\ \operatorname{clip}\left( r_t(\theta'),\, 1 - \epsilon,\, 1 + \epsilon \right) \gamma^t A_t \right)
\end{aligned}
```

- At the start of each update, $`r_t = 1`$.
- The value $`\epsilon = 0.2`$ "works well".
- Property: $`L_t^{\text{CLIP}} \le r_t \gamma^t A_t`$. The objective is a pessimistic lower bound.

**Case analysis.**

| Sign of the advantage | The objective stops rewarding | The objective still penalizes |
|---|---|---|
| $`A_t \gt 0`$ | Increases of the ratio beyond $`1 + \epsilon`$. The objective is flat there, with zero gradient. | Decreases. The unclipped branch is active when $`r_t \lt 1 - \epsilon`$. |
| $`A_t \lt 0`$ | Decreases beyond $`1 - \epsilon`$. | Increases. |

Clipping alone would give zero gradient in the harmful regions.
The $`\min`$ restores the gradient.

#### Practical PPO

**Source.** [not on slides] Schulman et al. 2017, and what the hw4 file [`ex3_ppo.py`](../../reinforcement_learning/exercises/ex3_ppo.py) implements.

**Discount factor.** In practice, PPO drops the $`\gamma^t`$ factor.
PPO treats the state distribution as the undiscounted visitation frequency.

**Advantages.** The advantages $`A_t`$ come from GAE.
Usually, PPO normalizes them per batch: $`(A - \text{mean}) / \text{std}`$.

**Full loss.** The full loss adds a value loss and an entropy bonus.

```math
L = \mathbb{E}_t\left[ L_t^{\text{CLIP}} - c_1 \left( V_\theta(s_t) - V_t^{\text{target}} \right)^2 + c_2\, H[\pi_\theta](s_t) \right]
```

**Numbers of the PPO paper.** The MuJoCo settings:

| Setting | Value |
|---|---|
| Horizon | 2048 |
| Adam | 3e-4 |
| Epochs | 10 |
| Minibatch | 64 |
| $`\gamma`$ | 0.99 |
| $`\lambda`$ | 0.95 |
| $`\epsilon`$ | 0.2 |

**Numbers of the homework.** Values in the ETH hw4 file [`ex3_ppo_config.py`](../../reinforcement_learning/exercises/ex3_ppo_config.py):

| Key | Value | Note |
|---|---|---|
| `n_steps` | `2048` | |
| `mini_batch_size` | `1024` | |
| `n_epochs` | `10` | |
| `gamma` | `0.99` | |
| `gae_lambda` | `0.95` | |
| `clip_ratio` | `0.2` | |
| `surrogate_loss_coeff` | `1.0` | |
| `value_loss_coeff` | `0.01` | |
| `entropy_coeff` | `0.005` | |
| `learning_rate` | `3e-4` | |
| `target_kl` | `0.01` | Early-stop the epochs when the approximate KL exceeds it. |
| `max_grad_norm` | `0.5` | |
| MLP | `[256, 128, 128]` | |
| `total_iterations` | `500` | So about 1M environment (env) steps on the SO-100 MuJoCo arm. |

**PPO-Penalty variant.** This variant puts a KL penalty in the objective:

```math
L^{\text{KLPEN}} = \mathbb{E}_t\left[ r_t A_t - \beta\, D_{\mathrm{KL}}\left( \pi_{\theta_{\text{old}}}(\cdot \mid s_t) \,\Vert\, \pi_{\theta'}(\cdot \mid s_t) \right) \right]
```

- The variant adapts $`\beta`$ after each update.
- Halve $`\beta`$ if $`\text{KL} \lt d_{\text{target}} / 1.5`$.
- Double $`\beta`$ if $`\text{KL} \gt 1.5\, d_{\text{target}}`$.
- The clipped variant performed better in the paper. It is what everyone uses.

**Why PPO tolerates multiple epochs of minibatch SGD on the same batch.**

- The clip keeps $`r_t`$ near 1.
- Thus the state-distribution approximation of slide 18 stays valid across the epochs.
- Plain policy gradient can only take one step per batch.

### 3.9 DDPG

**Source.** [reconstructed; named on slides 6 and 25 only]

> **Plain words.** The actor gives one fixed action for each state. The critic shows the actor how to change that action to get a better score.

**Origin.** Deterministic policy gradient (Silver et al. 2014), deep version by Lillicrap et al. 2016.

**Parts.**

| Part | Symbol |
|---|---|
| Actor (deterministic) | $`\mu_\theta(s)`$ |
| Critic | $`Q_\phi(s, a)`$ |
| Target copies | $`\mu_{\theta'}`$, $`Q_{\phi'}`$ |
| Replay buffer | $`\mathcal{D}`$ |

**Rule.**

| Step | Rule | Note |
|---|---|---|
| Exploration | $`a = \mu_\theta(s) + \text{noise}`$ | OU noise in the paper. Gaussian works. |
| Critic target | $`y = r + \gamma\, Q_{\phi'}(s', \mu_{\theta'}(s'))`$ | |
| Critic loss | $`L(\phi) = \mathbb{E}_{\mathcal{D}}\left[ \left( Q_\phi(s, a) - y \right)^2 \right]`$ | |
| Actor gradient | $`\nabla_\theta J = \mathbb{E}_{s \sim \mathcal{D}}\left[ \left. \nabla_a Q_\phi(s, a) \right\rvert_{a = \mu_\theta(s)} \nabla_\theta \mu_\theta(s) \right]`$ | The deterministic policy gradient theorem. |
| Polyak targets | $`\theta' \leftarrow \tau \theta + (1 - \tau) \theta'`$ and $`\phi' \leftarrow \tau \phi + (1 - \tau) \phi'`$ | Paper: $`\tau = 0.001`$. |

**Off-policy.**

- The critic trains on any transitions in $`\mathcal{D}`$.
- The actor trains on states from $`\mathcal{D}`$.
- DDPG needs no importance ratios. The gradient of the actor goes through $`Q`$, not through log-probabilities of sampled actions.

**Limit.** Known failure modes:

- Critic overestimation feeds an actor that exploits $`Q`$ errors.
- DDPG is sensitive to hyperparameters and seeds.
- DDPG has no entropy, so exploration relies on external noise.

**TD3 fixes.** TD3 (Fujimoto et al. 2018) fixes these failure modes:

- Twin critics, with $`\min(Q_1, Q_2)`$ in the target.
- Delayed actor updates: one actor update for every 2 critic updates.
- Target-policy smoothing: clipped Gaussian noise on $`\mu_{\theta'}(s')`$.

### 3.10 SAC

**Source.** [reconstructed; consistent with hw4 [`ex4_sac.py`](../../reinforcement_learning/exercises/ex4_sac.py) docstrings]

> **Plain words.** The policy gets reward for the task and also for staying random. A temperature sets the balance between the two.

**Idea.** SAC uses the maximum-entropy objective (Haarnoja et al. 2018).
The second version, with automatic temperature, is the one used in practice.

**Rule.** The maximum-entropy objective and the entropy:

```math
\begin{aligned}
J(\pi) &= \sum_t \mathbb{E}_{(s_t, a_t) \sim \rho_\pi}\left[ r(s_t, a_t) + \alpha\, H\left( \pi(\cdot \mid s_t) \right) \right]
\\ H\left( \pi(\cdot \mid s) \right) &= - \mathbb{E}_{a \sim \pi}\left[ \log \pi(a \mid s) \right]
\end{aligned}
```

**Networks.**

| Network | Symbol | Note |
|---|---|---|
| Stochastic actor | $`\pi_\theta(a \mid s)`$ | A tanh-squashed Gaussian. |
| Twin critics | $`Q_{\phi_1}`$, $`Q_{\phi_2}`$ | |
| Target critics | $`Q_{\phi_1'}`$, $`Q_{\phi_2'}`$ | |
| Learnable temperature | $`\alpha = \exp(\text{log\_alpha})`$ | |

**Critic target.** The next action is a fresh sample: $`a' \sim \pi_\theta(\cdot \mid s')`$.

```math
y = r + \gamma\, (1 - \text{done}) \left[ \min_i Q_{\phi_i'}(s', a') - \alpha \log \pi_\theta(a' \mid s') \right]
```

**Critic loss.** The index is $`i = 1, 2`$.
The hw4 code averages the two MSEs.

```math
L(\phi_i) = \mathbb{E}_{\mathcal{D}}\left[ \left( Q_{\phi_i}(s, a) - y \right)^2 \right]
```

**Actor loss.** The loss reparameterizes the action: $`a = \tanh(\mu_\theta(s) + \sigma_\theta(s)\, \xi)`$, with $`\xi \sim \mathcal{N}(0, I)`$.

```math
J_\pi(\theta) = \mathbb{E}_{s \sim \mathcal{D},\, a \sim \pi_\theta}\left[ \alpha \log \pi_\theta(a \mid s) - \min_i Q_{\phi_i}(s, a) \right]
```

**Temperature loss.** This is the hw4 form, on `log_alpha`.
By default, $`H_{\text{target}} = -\dim(A)`$.

```math
J(\alpha) = \mathbb{E}_{a \sim \pi_\theta}\left[ - \text{log\_alpha} \cdot \left( \log \pi_\theta(a \mid s) + H_{\text{target}} \right) \right]
```

**Polyak targets.**

```math
\phi_i' \leftarrow \tau \phi_i + (1 - \tau)\, \phi_i'
```

**Tanh log-prob correction.**

```math
\log \pi(a \mid s) = \log \mathcal{N}(u;\, \mu, \sigma) - \sum_j \log\left( 1 - \tanh(u_j)^2 \right)
```

**Interpretation of the temperature update.**

- If the entropy of the policy is below $`H_{\text{target}}`$, $`\alpha`$ grows. The update pushes the actor to be more random.
- If the entropy is above $`H_{\text{target}}`$, $`\alpha`$ shrinks.

**Evaluation.** At evaluation time, use the mean action.
The hw4 code distinguishes `sample_action` for training and `predict_action` for evaluation.

**Numbers.** Values in the ETH hw4 file [`ex4_sac_config.py`](../../reinforcement_learning/exercises/ex4_sac_config.py):

| Key | Value | Note |
|---|---|---|
| `replay_size` | `1_000_000` | |
| `batch_size` | `1024` | |
| `gamma` | `0.99` | |
| `tau` | `0.005` | |
| `actor_lr`, `critic_lr`, `alpha_lr` | `3e-4` | The three values are equal. |
| `init_alpha` | `0.2` | |
| `target_entropy` | `None` | Falls back to `-act_dim`. |
| `learning_start_steps` | `1000` | |
| `train_freq` | `500` | Environment (env) steps between update phases. |
| `gradient_steps` | `200` | Updates in each update phase. |
| MLP | `[256, 128, 128]` | |

### 3.11 One-line comparison

> **Plain words.** One row for each algorithm. The columns show the policy, the data, the actions and the main trick.

| Algorithm | Policy | On/off-policy | Action space | Core trick |
|---|---|---|---|---|
| DQN / DDQN | implicit argmax | off | discrete | Replay + target net. DDQN decouples select/evaluate. |
| REINFORCE | stochastic | on | any | Log-derivative trick, Monte-Carlo return. |
| A2C / online AC | stochastic | on | any | Learned $`V`$ baseline, TD advantage. A3C/A2C: parallel workers. |
| NPG | stochastic | on | any | Fisher-preconditioned step, KL-shaped trust region. |
| TRPO | stochastic | on | any | Surrogate + hard KL constraint, CG + line search. |
| PPO | stochastic | on | any | Clipped surrogate, multi-epoch minibatch SGD. |
| DDPG / TD3 | deterministic | off | continuous | Deterministic policy gradient through $`Q`$. TD3 adds twin $`Q`$, delayed actor, target smoothing. |
| SAC | stochastic (tanh-Gaussian) | off | continuous | Max-entropy, twin $`Q`$, reparameterization, auto temperature. |

## 4. Claims and numbers worth remembering

> **Plain words.** Remember the three families, the order of sample efficiency, the wall-clock warning and the PPO settings.

1. **Three MFRL families.** Slide 6.
   - Value-based: estimates $`Q^*`$. There is no explicit policy.
   - Policy gradient: optimizes $`\pi_\theta`$ directly.
   - Actor-critic: estimates $`Q^\pi`$ / $`V^\pi`$ of the *current* policy, to improve it.
   - DDPG/TD3/SAC sit between policy optimization and Q-learning in the OpenAI taxonomy.
2. **Sample-efficiency ordering.** Slide 11.
   - From most to least efficient: model-based shallow RL, model-based deep RL, off-policy Q-learning, actor-critic, on-policy policy gradient, evolutionary / gradient-free.
   - "Only a general trend."
3. **"More efficient does not necessarily mean shorter wall-clock time"** (slide 11).
   - If sampling is cheap (simulation), a sample-hungry but stable and parallelizable method (PPO) can win.
   - This is the practical reason PPO dominates sim-to-real robot learning (slide 23 examples).
4. **Trade-off axes to name in an interview.** Slide 10.
   - Sample efficiency.
   - Stability and ease of use.
   - Stochastic vs deterministic.
   - Continuous vs discrete.
   - Finite vs infinite horizon.
   - Which of value / policy / model is easiest to learn in your domain.
5. **NPG.** Kakade 2001.
   - The constraint is $`(d\theta)^\top F\, d\theta \le \epsilon`$ with $`F = \mathbb{E}\left[ \nabla \log \pi\, \nabla \log \pi^\top \right]`$.
   - The update is $`\theta + \alpha F^{-1} \nabla J`$.
   - Euclidean trust regions in parameter space are the wrong geometry.
   - Example: Peters & Schaal 2008, LQR, $`\theta = (k, \sigma)`$, optimum at $`k = -1`$.
6. **Performance-difference identity.** Slide 16: $`J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t A^{\pi_\theta}(s_t, a_t) \right]`$.
   - The expectation over the trajectories of the *new* policy is the chicken-and-egg problem.
   - Importance sampling fixes the action distribution exactly.
   - A small policy distance justifies the swap of the state distribution.
7. **TRPO.** The surrogate $`\mathbb{E}_{s \sim p_\theta,\, a \sim \pi_\theta}[\text{ratio} \cdot A]`$ with the constraint mean KL $`\le \epsilon`$.
   - Authors: Schulman, Levine, Moritz, Jordan, Abbeel, ICML 2015 [year not on slides].
   - "Constrained non-convex optimization: complicated and hard/slow to solve."
8. **PPO clip parameter.** $`\epsilon = 0.2`$ "works well" (slide 21). The PPO paper compared 0.1 / 0.2 / 0.3 [not on slides].
   - $`L^{\text{CLIP}}`$ is a pessimistic lower bound of the unclipped surrogate.
   - Clip-only (without min) fails to punish "very bad" ratios, such as $`r_t \ll 1`$ when $`A \gt 0`$.
9. **PPO in robot learning.** Slide 23.
   - Paper 1: "Agile But Safe" (He, Zhang, Xiao, He, Liu, Shi; CMU + ETH Zurich).
   - Paper 2: "RMA" (Kumar, Fu, Pathak, Malik; Berkeley, CMU, Facebook).
   - Both use PPO in simulation. Both deploy on real quadrupeds.
   - [not on slides, from the papers, unverified numbers] RMA (RSS 2021):
     - It trains a base policy with privileged "extrinsics" in simulation.
     - Then it trains an adaptation module that regresses the extrinsics from recent state-action history.
     - All of it is on a Unitree A1.
   - [not on slides, from the papers, unverified numbers] ABS (Agile But Safe), RSS 2024:
     - It pairs an agile policy with a recovery policy.
     - A learned reach-avoid value network switches between them.
     - The robot is a Unitree Go1.
     - The reported peak speed is around 3 m/s (unverified).
10. **PPO in RLHF.** Slide 24.
    - The reward is the preference-model score minus $`\lambda_{\mathrm{KL}} D_{\mathrm{KL}}(\pi_{\text{PPO}} \,\Vert\, \pi_{\text{base}})`$.
    - The KL term is the trust region against the *base* model, not against the previous iterate.
    - The same recipe is the natural template for RL post-training of a behavior-cloned robot policy.
11. **Algorithms covered by this point in the course.** Slide 25.
    - DQN + DDQN, DDPG, SAC, NPG, TRPO, PPO.
    - Also named: A3C/A2C (parallel training), D4PG (distributional DDPG), MADDPG (multi-agent DDPG).
    - The instructor's advice: implement them yourself.
12. **Course-implementation numbers to quote.** The ETH hw4 values:
    - PPO:
      - Clip 0.2, $`\gamma = 0.99`$, GAE $`\lambda = 0.95`$.
      - 10 epochs, 2048-step rollouts, minibatch 1024.
      - lr 3e-4, `target_kl` 0.01.
      - Entropy 0.005, value coeff 0.01, grad-norm 0.5.
    - SAC: $`\tau = 0.005`$, replay 1e6, batch 1024, `init_alpha` 0.2, target entropy $`-\dim(A)`$, three lrs at 3e-4.
    - DQN: buffer 1e4, batch 64, `target_update` 10, `epsilon` 0.03.
13. **Paper years.** [not on slides]
    - DQN: Mnih et al. 2015 (Nature; arXiv 2013).
    - DDQN: van Hasselt et al. 2016.
    - DDPG: Lillicrap et al. 2016 (ICLR).
    - TD3: Fujimoto et al. 2018.
    - SAC: Haarnoja et al. 2018.
    - A3C: Mnih et al. 2016.
    - NPG: Kakade 2001 (NeurIPS).
    - TRPO: 2015.
    - PPO: 2017.
    - GAE: Schulman et al. 2016.

## 5. Interview questions derivable from this lecture

> **Plain words.** An interviewer can build these questions from the lecture. Learn the short answer first, then the details.

Each question comes with a strong answer.

#### Q1. Taxonomy of model-free RL and when to pick each family

**Question.** Give me the taxonomy of model-free RL and tell me when you would pick each family.

**Short answer.** There are three families. Pick by the cost of a sample and by the kind of action.

**Answer.** The three families:

| Family | Algorithms | How it works | Actions | Data | Note |
|---|---|---|---|---|---|
| Value-based | DQN | Learn $`Q^*`$. Act by argmax. | Discrete actions only | Off-policy | Very sample-efficient with replay |
| Policy gradient | REINFORCE / NPG / TRPO / PPO | Optimize $`\pi_\theta`$ directly. | Works for continuous actions and stochastic policies | On-policy | Needs fresh samples every update, but stable and easy to parallelize |
| Actor-critic | SAC / DDPG / TD3 | Learn $`Q^\pi`$ of the current policy. Push the actor through it. | Continuous actions | Off-policy with replay | |

**Use it when.** The rule of thumb from the lecture's trade-off slide:

- If samples are cheap (GPU simulator), use PPO.
- If samples are expensive (real robot, hours of arm time), use an off-policy actor-critic like SAC. Ideally, seed it from demonstrations.
- If actions are discrete and you need replay, use the DQN family.

Then check the assumptions:

- Deterministic vs stochastic dynamics.
- Finite vs infinite horizon.
- Whether a value function, a policy, or a model is the easiest object to learn in this domain.

#### Q2. Target network, replay buffer and Double DQN

**Question.** Why does DQN need a target network and a replay buffer? What does Double DQN change?

**Short answer.** The target network holds the regression target still. The replay buffer mixes the data and uses it again. Double DQN works against overestimation.

**Answer.**

- **Target network.** The regression target $`r + \gamma \max_{a'} Q_\phi(s', a')`$ depends on the same parameters that the update changes.
  - Without a frozen copy, the target moves with every step. The bootstrapped regression can oscillate or diverge.
  - A target network updated every $`C`$ steps (or by Polyak averaging) turns it into a sequence of stable supervised problems.
- **Replay buffer.** It breaks temporal correlation within a minibatch. It lets each transition be reused many times.
  - This reuse is what makes Q-learning sample-efficient.
- **Double DQN.** It addresses the overestimation bias of $`\max_{a'} Q(s', a')`$ under noisy estimates.
  - It selects $`a^* = \arg\max Q_\phi(s', \cdot)`$ with the online net.
  - It evaluates $`Q_{\phi^-}(s', a^*)`$ with the target net.
  - Overestimation compounds through bootstrapping. So this matters most in long-horizon tasks.

#### Q3. Derivation of the policy gradient theorem

**Question.** Derive the policy gradient theorem and explain why the dynamics disappear.

**Short answer.** Only the policy term of the trajectory probability depends on the parameters. So the gradient needs no model of the dynamics.

**Answer.**

**Step 1.** Write the objective: $`J = \mathbb{E}_{p_\theta}[R(\tau)]`$.

**Step 2.** Apply the log-derivative trick.

```math
\nabla J = \int \nabla p_\theta(\tau)\, R\, d\tau = \mathbb{E}\left[ \nabla \log p_\theta(\tau)\, R \right]
```

**Step 3.** Write the log of the trajectory probability as three terms.

```math
\log p_\theta(\tau) = \log p(s_1) + \sum_t \log \pi_\theta(a_t \mid s_t) + \sum_t \log p(s_{t+1} \mid s_t, a_t)
```

**Step 4.** Keep the middle term. Only the middle term depends on $`\theta`$.

```math
\nabla J = \mathbb{E}\left[ R(\tau) \sum_t \nabla \log \pi_\theta(a_t \mid s_t) \right]
```

**Why it matters.** The dynamics terms differentiate to zero.
This is why the estimator needs no model.

**Limit.** The cost is variance: $`R(\tau)`$ is a full-trajectory Monte-Carlo return.
So one uses these three things:

- Reward-to-go (causality).
- A baseline $`b(s_t)`$. It is unbiased because $`\mathbb{E}_{a \sim \pi}[\nabla \log \pi] = 0`$.
- Eventually a critic.

#### Q4. Bias and variance of the advantage estimate

**Question.** What is the bias-variance trade-off in actor-critic advantage estimation?

**Short answer.** A one-step estimate leans on the value network: low variance, but biased.
A full-return estimate leans on the sampled rewards: unbiased, but noisy.

**Answer.**

| Estimator | Formula | Bias | Variance |
|---|---|---|---|
| One-step TD advantage | $`r + \gamma V_\phi(s') - V_\phi(s)`$ | Inherits the bias of the value network | Low |
| Monte-Carlo advantage | $`\sum_{t' \ge t} \gamma^{t'-t} r_{t'} - V_\phi(s_t)`$ | Unbiased | High |

- GAE interpolates with $`\lambda`$: $`A^{\text{GAE}} = \sum_l (\gamma \lambda)^l \delta_{t+l}`$.
- The standard compromise is $`\lambda = 0.95`$ (hw4, PPO paper).

The practical consequence:

- If your value loss is poorly fit (e.g. reward scale changed), lower $`\lambda`$ amplifies the bias.
- If episodes are long and returns noisy, higher $`\lambda`$ blows up variance.

#### Q5. Why PPO dominates sim-to-real work with low sample efficiency

**Question.** PPO is the least sample-efficient family on the lecture's spectrum, yet it dominates real-robot sim-to-real work. Reconcile that.

**Short answer.** A parallel simulator makes samples cheap. Then stability and throughput count more than the number of samples.

**Answer.**

- The lecture makes the point explicitly: sample efficiency is not wall-clock efficiency.
- With a GPU-parallel simulator (thousands of environments), PPO's fresh-batch requirement is cheap.
- Then the advantages of PPO dominate:
  - stability
  - few hyperparameters
  - no replay buffer
  - trivially parallel rollouts
  - robust to non-stationary curricula and domain randomization
- SAC's replay buffer and per-step gradient updates give better sample efficiency. They also give poorer throughput and more brittle tuning.
- The slide-23 examples (RMA, Agile But Safe) are exactly this regime.
- Where samples are expensive (real hardware), the ranking flips. Off-policy or model-based methods win.

#### Q6. Why a Euclidean trust region is wrong: the LQR example

**Question.** Why is a Euclidean constraint on parameters the wrong trust region? Give the LQR example.

**Short answer.** Equal steps in parameter space do not change the policy by equal amounts. Measure the step in policy space instead.

**Answer.** Different parameters change the policy distribution by different amounts.

**Example.** The example of Peters & Schaal:

| Item | Value |
|---|---|
| Reward | $`-s^2 - a^2`$ |
| Policy | Gaussian policy with mean $`k s`$ and std $`\sigma`$ |
| Parameters | $`\theta = (k, \sigma)`$ |
| Optimum | $`k = -1`$ |

- The vanilla gradient field points almost entirely along $`\sigma`$. This direction shrinks exploration.
- The field barely moves the gain $`k`$ toward the optimum $`k = -1`$.
- So learning stalls as exploration collapses.

**Idea.** The fix of NPG:

- NPG replaces $`\lVert d\theta \rVert^2`$ with $`d\theta^\top F\, d\theta`$.
- This term is the second-order expansion of $`\mathrm{KL}(\pi_\theta \,\Vert\, \pi_{\theta + d\theta})`$. So NPG measures the step in policy space.
- The natural gradient field in the same plot points straight at the optimum.
- The natural gradient is also invariant to reparameterization of the policy.

#### Q7. Performance-difference identity and the chicken-and-egg problem

**Question.** State the performance-difference identity and explain the chicken-and-egg problem it creates.

**Short answer.** The gain of the new policy needs trajectories of the new policy. We do not have the new policy yet.

**Rule.** The performance-difference identity:

```math
J(\theta') - J(\theta) = \mathbb{E}_{\tau \sim p_{\theta'}}\left[ \sum_t \gamma^t A^{\pi_\theta}(s_t, a_t) \right]
```

**Answer.**

- **Meaning.** The improvement of a new policy equals the discounted advantage of the *old* policy. The identity evaluates this advantage along the trajectories of the *new* policy.
- **Proof.** Telescope $`V^{\pi_\theta}`$ along the trajectory.
- **Use.** The identity would let us improve the policy by maximizing the right-hand side.
- **Problem.** The expectation is over $`p_{\theta'}`$. We cannot sample from it before we know $`\theta'`$.
- **Fix.** TRPO/PPO keep $`\theta'`$ close to $`\theta`$. Then samples from $`p_\theta`$ are a valid approximation.

#### Q8. From the identity to the TRPO objective

**Question.** Derive the TRPO objective from that identity. Which step is exact and which is an approximation?

**Short answer.** The importance weight on the action is exact. The swap of the state distribution is the approximation.

**Answer.**

1. Split the trajectory expectation into per-timestep state and action expectations.
2. Importance-sample the action: $`\mathbb{E}_{a \sim \pi_\theta}\left[ \frac{\pi_{\theta'}}{\pi_\theta} \gamma^t A^{\pi_\theta} \right]`$. This step is **exact**.
3. Replace $`s_t \sim p_{\theta'}`$ by $`s_t \sim p_\theta`$. This step is an **approximation**, valid when $`D(\pi_\theta, \pi_{\theta'})`$ is small.
4. Maximize the resulting surrogate subject to a mean-KL constraint. The constraint is below the list.

```math
\mathbb{E}_s\left[ \mathrm{KL}\left( \pi_\theta(\cdot \mid s) \,\Vert\, \pi_{\theta'}(\cdot \mid s) \right) \right] \le \delta
```

**Why it matters.** The TRPO paper's Theorem 1 bounds the error of the state-distribution swap.

- The bound is $`C \cdot \mathrm{KL}^{\max}`$ with $`C = 4 \epsilon \gamma / (1 - \gamma)^2`$.
- This bound is what justifies monotonic improvement in the idealized version.

#### Q9. How TRPO solves its update and why PPO replaced it

**Question.** How does TRPO actually solve its update, and why did people move to PPO?

**Short answer.** TRPO needs second-order machinery. PPO gets most of the benefit with a plain first-order optimizer.

**Answer.** How TRPO solves its update:

1. Linearize the surrogate.
2. Quadratize the KL. The result is the NPG problem.
3. Solve $`F d = g`$ with conjugate gradient using Fisher-vector products. This never forms $`F`$.
4. Rescale to the trust radius.
5. Run a backtracking line search on the true surrogate and true KL.

**Limit.** The downsides of TRPO:

- Second-order machinery.
- One policy step per batch of data.
- Awkward with actor-critic parameter sharing, recurrent nets and very large models.
- More code paths that can go wrong.

**Why it matters.** PPO's clipped surrogate gets most of the trust-region benefit with plain minibatch Adam and multiple epochs per batch.
This is why PPO became the default.

#### Q10. PPO clipped objective: the min and the clip

**Question.** Write down the PPO clipped objective and explain both the min and the clip.

**Short answer.** The clip removes the reward for big moves. The min keeps the penalty for harmful moves.

**Rule.** The clipped objective, with the ratio $`r_t`$:

```math
L^{\text{CLIP}} = \mathbb{E}_t\left[ \min\left( r_t A_t,\ \operatorname{clip}(r_t,\, 1 - \epsilon,\, 1 + \epsilon)\, A_t \right) \right], \qquad r_t = \frac{\pi_{\theta'}(a_t \mid s_t)}{\pi_\theta(a_t \mid s_t)}
```

The value is $`\epsilon = 0.2`$.

**Answer.**

- **The clip.** It removes the incentive to push the ratio outside $`[1 - \epsilon, 1 + \epsilon]`$ in the direction that *improves* the surrogate. The objective is flat there, with zero gradient.
- **The min.** It makes the objective a pessimistic lower bound on the unclipped one.
  - In the regions where the update *hurts*, the unclipped branch is smaller. It remains active.
  - Examples: $`r_t \ll 1`$ with $`A_t \gt 0`$, or $`r_t \gg 1`$ with $`A_t \lt 0`$.
  - So the gradient still pulls the ratio back.
- With clip only, those harmful moves would be free.

#### Q11. PPO hyperparameters for a MuJoCo arm reaching task

**Question.** Which PPO hyperparameters would you start with on a MuJoCo arm reaching task, and what does each control?

**Short answer.** Start with the hw4 and PPO paper values. Normalize, and watch four diagnostics.

**Answer.** The starting values:

| Setting | Start value | What it controls |
|---|---|---|
| Rollout | 2048 steps per iteration | |
| Epochs | 10 | |
| Minibatch | 1024 (hw4) or 64 (PPO paper) | |
| Adam learning rate | 3e-4 | |
| $`\gamma`$ | 0.99 | |
| GAE $`\lambda`$ | 0.95 | |
| Clip | 0.2 | |
| Entropy coefficient | about 0.005 | Keeps the Gaussian from collapsing early. |
| Value coefficient | 0.01 to 1.0 | It depends on whether actor and critic share parameters, and on the reward scale. |
| Gradient-norm clip | 0.5 | |
| `target_kl` | about 0.01 | Early-stops the epochs when the approximate KL between the old and the new policy blows up. |

Also normalize observations and advantages.
Monitor these four diagnostics:

- Approximate KL.
- Clip fraction. It should be a few percent, not 0 and not 50%.
- Explained variance of the value function.
- Entropy.

#### Q12. How NPG, TRPO and PPO are related

**Question.** How are NPG, TRPO and PPO related?

**Short answer.** All three limit the policy change on the same surrogate. They differ in how they enforce the limit.

**Answer.** All three optimize the same first-order surrogate under a constraint on policy change:

```math
\mathbb{E}\left[ \frac{\pi_{\theta'}}{\pi_\theta}\, A^{\pi_\theta} \right]
```

| Method | How it limits the policy change |
|---|---|
| NPG | A quadratic (Fisher) constraint. A closed-form preconditioned step. |
| TRPO | The same local problem. Plus a line search on the exact surrogate and the exact KL. The line search enforces the trust region nonlinearly. |
| PPO | A clipped objective (or an adaptive KL penalty) replaces the hard constraint. So a first-order optimizer can take many small steps. |

- PPO's KL penalty variant with adaptive $`\beta`$ makes the lineage explicit.
- The RLHF term $`\lambda_{\mathrm{KL}} D_{\mathrm{KL}}(\pi \,\Vert\, \pi_{\text{base}})`$ is the same idea. The anchor is a reference model.

#### Q13. DDPG, off-policy learning and TD3

**Question.** Explain DDPG. Why is it off-policy, and what does TD3 fix?

**Short answer.** The actor follows the gradient of the critic. No loss needs samples from the current actor. TD3 adds three fixes.

**Answer.**

- **Parts.** A deterministic actor $`\mu_\theta(s)`$ and a critic $`Q_\phi`$.
- **Critic.** TD regression to $`r + \gamma\, Q_{\phi'}(s', \mu_{\theta'}(s'))`$, with Polyak target copies.

**Actor.** The deterministic policy gradient. In words: move the action where the critic says the value increases.

```math
\mathbb{E}_s\left[ \left. \nabla_a Q_\phi(s, a) \right\rvert_{a = \mu(s)} \nabla_\theta \mu_\theta(s) \right]
```

- **Why off-policy.** Neither loss needs samples from the current actor. Any transitions in the replay buffer work. You add the exploration noise externally.
- **Failure modes.** The actor exploits critic overestimation. DDPG is highly seed-sensitive.
- **TD3.** Twin critics with a $`\min`$ target. Delayed actor updates. Target-policy smoothing noise. Together, these make DDPG usable.

#### Q14. SAC end to end: the learned temperature and the target entropy

**Question.** Explain SAC end-to-end, including why the temperature is learned and what target entropy you would set.

**Short answer.** SAC adds an entropy bonus to the reward. A learned temperature sets the weight of the bonus. The hw4 default target entropy is $`-\dim(A)`$.

**Answer.** The parts of SAC:

| Part | Rule |
|---|---|
| Objective | It adds $`\alpha H(\pi(\cdot \mid s))`$ to the reward. |
| Critics | Twin critics regress to $`r + \gamma \left( \min_i Q_i'(s', a') - \alpha \log \pi(a' \mid s') \right)`$. Sample the next action $`a'`$ from the current actor. |
| Actor | It minimizes $`\mathbb{E}\left[ \alpha \log \pi(a \mid s) - \min_i Q_i(s, a) \right]`$. It uses the reparameterization trick through a tanh-squashed Gaussian. The log-density correction is $`\sum \log(1 - \tanh(u)^2)`$. |
| Temperature | Gradient descent on $`\mathbb{E}\left[ -\text{log\_alpha}\, (\log \pi + H_{\text{target}}) \right]`$. |

- The temperature is a dual variable. It drives the policy entropy toward $`H_{\text{target}} = -\dim(A)`$ (hw4 default).
- This removes the most sensitive hyperparameter of max-entropy RL. It makes SAC robust across reward scales.
- The numbers: Polyak $`\tau = 0.005`$, replay 1e6, lr 3e-4.
- At deployment, use the mean action.

#### Q15. Algorithm choice for 2 hours of real robot time

**Question.** You have 2 hours of real robot time for a contact-rich peg insertion. Which algorithm and why?

**Short answer.** Not PPO from scratch. Start from demonstrations, then fine-tune off-policy. Or add a bounded residual. Or train in simulation.

**Answer.** Not PPO from scratch. It is on-policy and sample-hungry, and every rollout risks hardware.
The options, in order:

1. Behavior cloning from teleop demos. Then off-policy RL (SAC-style) fine-tuning, with the demos in the replay buffer and a conservative, shaped reward.
2. Residual RL. A classical impedance controller provides the nominal action. SAC learns a bounded corrective term. This keeps exploration safe. It drastically reduces the effective problem size.
3. Train PPO in simulation with domain randomization over friction, clearance and compliance. Then transfer. Use the real-robot time only for evaluation and small adaptation (RMA-style).

**Why it matters.** The deciding factor from the lecture's spectrum:

- Expensive samples push you to off-policy or model-based methods.
- Cheap samples push you to PPO in simulation.

#### Q16. Porting RLHF to RL post-training of a behavior-cloned robot policy

**Question.** RLHF uses PPO with a KL penalty to the base model. How would you port that to RL post-training of a behavior-cloned robot policy?

**Short answer.** Keep the same structure. The pretrained policy is the frozen reference. The KL penalty protects the pretrained skills.

**Answer.** The structure:

- A pretrained policy (BC or VLA) is the reference.
- The reward comes from a success detector, a learned preference or reward model over rollouts, or task metrics.
- Optimize with PPO-Clip plus $`\lambda_{\mathrm{KL}} D_{\mathrm{KL}}(\pi_\theta \,\Vert\, \pi_{\text{ref}})`$.
- Then the fine-tuned policy does not drift away from the demonstration manifold. It does not unlearn the pretrained skills.

**Design choices.**

- Keep the KL anchored to the frozen reference, not to the previous iterate. This prevents slow drift.
- Start with the action distribution of the reference, so that $`r_t = 1`$.
- Use action chunks as the atomic action if the base policy predicts chunks.
- Log KL, clip fraction and success separately for each task. Then a multi-task fine-tune does not silently sacrifice some tasks.

**Limit.** Recent robotics work does exactly this kind of RL post-training of VLAs. I would not cite specific numbers from memory.

#### Q17. Massively parallel simulation: algorithm choice and data pipeline

**Question.** What does massively parallel simulation change about algorithm choice and about the data pipeline?

**Short answer.** It moves you to the on-policy end of the spectrum. Data becomes disposable.

**Answer.**

- **Algorithm choice.** It moves you to the on-policy end of the spectrum.
  - Use PPO with thousands of environments, short rollouts, and domain randomization.
  - A replay buffer becomes a liability rather than an asset.
- **Data pipeline.** Data becomes disposable.
  - You do not store rollouts.
  - You store environment configurations, randomization ranges, seeds and checkpoints.
  - You invest in simulator throughput and evaluation harnesses.
- **Teacher-student pattern.** RMA: a privileged teacher in simulation, a student that regresses from history.
  - The pattern turns the RL policy into a *data generator* for a supervised distillation step.
  - This is the bridge between RL and the imitation-learning / VLA pipelines.

#### Q18. Debugging a PPO run when the approximate KL spikes

**Question.** Your PPO run's approximate KL spikes and returns collapse mid-training. What do you check?

**Short answer.** Check the advantages and the reward scale first. Then the epochs, the entropy, the observation statistics, the critic and the environment.

**Answer.** Check these items, in order:

1. Advantage normalization and reward scale. A reward scale change makes the value loss dominate the shared network.
2. Learning rate and number of epochs per batch. Too many epochs on one batch drive $`r_t`$ outside the clip band. Enable `target_kl` early stopping.
3. Entropy collapse (log-std going very negative). Add an entropy bonus or a minimum std.
4. Drift of the observation normalization statistics.
5. Value-function explained variance dropping. Cause: the critic diverged. Lower the value coefficient or use separate networks.
6. Environment non-stationarity, such as a curriculum jump or a domain-randomization range that just widened.
7. Gradient-norm clipping is present and set to about 0.5.

#### Q19. On-policy and off-policy: data, storage and evaluation infrastructure

**Question.** Systems-level: how does on-policy vs off-policy affect data collection, storage and evaluation infrastructure?

**Short answer.** On-policy data lives for one iteration. In off-policy learning, the replay buffer is the dataset.

**Answer.**

- **On-policy (PPO).**
  - The data has a lifetime of one iteration.
  - The bottleneck is rollout throughput and environment reset logic.
  - Storage holds checkpoints plus evaluation episodes.
  - Evaluation is straightforward, because you always evaluate the current policy.
- **Off-policy (SAC/DDPG/DQN).** The replay buffer *is* the dataset. So these things matter:
  - Storage.
  - Sampling strategy (uniform vs prioritized).
  - Staleness.
  - Provenance: which policy version and which noise produced each transition.
- **Seeding.** You can seed the buffer with teleop demonstrations and scripted-policy rollouts. This links directly to data valuation.
  - Data valuation asks which transitions carry signal: TD error, advantage magnitude, coverage of the state space.
- **Diagnostics.** These are cheap diagnostics for how far a dataset has drifted from the policy that you train:
  - The importance ratio $`\pi_{\text{new}} / \pi_{\text{old}}`$.
  - The effective sample size $`\left( \sum w \right)^2 / \sum w^2`$.
  - They are also a good staleness metric for a curation pipeline.

#### Q20. Dropping the discount factor and normalizing advantages in PPO

**Question.** Why does practical PPO drop the $`\gamma^t`$ factor in the surrogate and normalize advantages?

**Short answer.** The exact identity needs $`\gamma^t`$. Implementations use the undiscounted rollout states instead. Normalization removes the reward scale from the step size.

**Answer.**

- The exact identity weights time step $`t`$ by $`\gamma^t`$. The reason: the identity uses the discounted visitation distribution.
- Implementations sample states from the undiscounted rollout distribution. They use $`\gamma`$ only inside the return / GAE.
- This is a known, deliberate mismatch.
  - It introduces a small bias.
  - It improves sample usage: late-episode states are not down-weighted to near zero.
- Advantage normalization per batch removes the reward-scale dependence from the effective step size.
- So the clip band and the learning rate transfer across tasks.

#### Q21. Which is easier to learn: value, policy or model

**Question.** Explain "which one is easier: learning the value, the policy, or the model?" with a robotics example.

**Short answer.** There is no general answer. Decide it for each task.

**Answer.** Three tasks, three answers:

| Task | Easiest object | Why |
|---|---|---|
| A reach of a 6-DoF arm in free space | The model | The model (rigid-body dynamics) is essentially known. Model-based control (IK, MPC) is easiest. RL is unnecessary. |
| Contact-rich insertion with a force-torque sensor | The policy | The model is hard: friction, compliance, discontinuities. But a policy that maps wrench and pose to a small corrective motion can be simple. So policy learning wins. |
| Discrete high-level decisions with sparse outcomes | The value function | A value function can be the easiest object. |

The lecture's trade-off slide asks exactly this question.
A senior engineer answers it for each task. A senior engineer does not pick one algorithm for everything.

## 6. How this connects to the Agile Robots job

> **Plain words.** This lecture is the RL half of the toolbox that the job asks for. Each link below ties one lecture idea to one task of the job.

The posting asks for these things:

- Hands-on imitation learning.
- VLA / robot foundation models.
- RL.
- The systems-level view of how a decision at one pipeline stage affects another. Example: what data is collected affects model performance and evaluation results.

This lecture is the RL half of that toolbox.
The connections below use job-posting facts only. They assert no company internals.

#### Link 1. RL post-training of imitation-learned policies

- The pipeline of the posting runs "from collection through post-training to on-robot deployment".
- The RLHF slide (slide 24) is the template:
  - a BC / VLA policy as the frozen reference,
  - a reward or preference model,
  - PPO-Clip with a KL penalty to the reference.
- Every design choice from the lecture reappears:
  - the clip band $`\epsilon`$,
  - KL anchoring,
  - advantage estimation with a learned value head,
  - monitoring $`r_t`$.
- A candidate should be able to explain why the trust region protects the pretrained behavior.
- A candidate should also explain what fails if it is too loose (skill forgetting) or too tight (no improvement).

#### Link 2. Sim-to-real data generation

- The posting wants synthetic and simulation-based data generation with real-to-sim-to-real transfer. The posting lists Isaac Sim / MuJoCo as beneficial.
- The slide-23 papers show the working recipe: PPO in massively parallel simulation with domain randomization, then transfer.
- The lecture's "sample-efficient is not wall-clock-efficient" claim is the justification for PPO over SAC in that regime.
- RL policies trained this way become *data generators*.
  - Their rollouts feed supervised distillation and the IL / VLA training set. The rollouts carry privileged simulator state as labels.
  - So the exploration and randomization choices of the RL stage directly determine the dataset coverage downstream.

#### Link 3. MPC and classical control vs learned policies for precision assembly

- The stated mission of Agile Robots is precision assembly with force-moment sensing and image processing.
- The lecture's "which is easier to learn: value, policy or model?" question is the right frame.
- Free-space motion: the model is known. Model-based control is the correct tool.
- Contact-rich insertion: a learned residual on top of an impedance controller is the pragmatic choice. Train it off-policy (SAC-style), or fine-tune it from demonstrations.
- Full end-to-end RL on hardware is rarely justified.
- Deck L13 (optimal control) and L12 (MBRL) cover the model-based side. See the [lecture L13 digest](lecture_L13_optimal_control.md) and the [lecture L12 digest](lecture_L12_mbrl_intro.md).
- This deck gives the model-free side. It also gives the trade-off vocabulary to argue the choice for each task.

#### Link 4. Data valuation and curation

- The replay buffer of off-policy RL is a dataset.
- The algorithms of the lecture come with built-in signals for data value:
  - TD error and advantage magnitude. Prioritized replay exploits them.
  - Importance ratios and effective sample size. They measure the drift of a dataset from the current policy.
  - Per-task success in evaluation.
- A curation system needs the same quantities to decide what to collect, keep or discard.
- A candidate can propose to log the behavior-policy version and the noise parameters of each trajectory as first-class metadata. Off-policy correction depends on them.

#### Link 5. Evaluation and deployment

- The posting owns "reliable, automatic deployment" and evaluation in simulation and on hardware.
- Practices that follow from the lecture:
  - Evaluate with the deterministic mean action (SAC `predict_action` vs `sample_action` in hw4).
  - Keep PPO / SAC policies as small MLPs (hw4 uses `[256,128,128]`). They run comfortably at control rate on an embedded target.
  - Track training diagnostics (KL, clip fraction, entropy, explained variance) as release gates, not only the final return.
- The RMA pattern is an adaptation module that works from recent history.
  - It is a concrete way to make a deployed policy robust to unmodeled variation.
  - It needs no online RL on the robot.

#### Link 6. Cross-team translation

The three-box loop (generate samples, fit a model / estimate return, improve the policy) maps onto three teams in the posting:

| Box of the loop | Team in the posting |
|---|---|
| Generate samples | Data collection and simulation infrastructure |
| Fit / improve | Research scientists |
| Closing the loop with real-hardware results | Deployment / evaluation |

Being able to say which box a proposed change lives in is the systems-level thinking that the posting asks for.
The same skill covers what the change costs in samples versus wall-clock.

#### Unverified and not asserted

- Any Agile Robots internal choice of RL algorithm, simulator, or training infrastructure.
- Specific numeric results of the RMA and ABS papers. [section 4](#4-claims-and-numbers-worth-remembering) marks them unverified.
