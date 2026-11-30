# Lesson: Offline Reinforcement Learning (NeurIPS 2020 tutorial, runnable)

## Overview

Offline RL learns a policy from a fixed dataset. It never tries a new action in the world.
The danger: the Q-function guesses values for actions that the data never shows. The `max` in the Bellman
backup picks the most optimistic guess. The policy then follows a fantasy.
Conservative Q-learning (CQL) pushes those guesses down.

Analogy: a student learns chess only from recorded games of one strong player.
A move that the player never made has no record. A naive student assumes "unknown move = brilliant move".
A conservative student assumes "unknown move = probably bad".

| Item | Value | Source |
|---|---|---|
| Slides | [`offline_rl_tutorial_slides.pdf`](offline_rl_tutorial_slides.pdf), 80 slides, Kumar and Levine (UC Berkeley), NeurIPS 2020 | S1 |
| Notebook | [`offline_rl_tutorial.ipynb`](offline_rl_tutorial.ipynb), the original Colab exercise, 35 cells | C0 |
| Companion survey | Levine, Kumar, Tucker, Fu (2020), arXiv 2005.01643 | S4 |
| Our port | `gridworld.py` (C3), `algorithms.py` (C5-C10, C15, C16, C20), `plotting.py` (C4), `experiments.py`, `tests/` | ours |
| Slurm | [`slurms/offline_rl_lab.sh`](../../slurms/offline_rl_lab.sh): tests, then 175 runs on one CPU node | ours |

`S12` = slide 12. `C18` = notebook cell 18.

### Words

| Word | Meaning |
|---|---|
| Behavior policy $`\pi_\beta`$ | The policy that collected the dataset (S16). |
| Data weights | The distribution over (state, action) that the data comes from. The notebook calls it the weighting. |
| OOD action | An action outside the data, "out of distribution" (S42). |
| Overestimation | Learned Q above the true $`Q^*`$ (S22, S49). |
| FQI | Fitted Q-iteration: Bellman backup, then regression of a network onto the targets (S14). |
| CQL | Conservative Q-learning: FQI plus a term that pushes Q down at actions that the data does not support (S54-56). |
| Normalized return | Return of the greedy policy divided by the optimal return. Computed exactly (ours). |

## Core Architecture

```mermaid
flowchart LR
  D["Fixed dataset D<br/>(s, a, r, s') from pi_beta"] --> B["Bellman target<br/>y = r + gamma max_a' Q(s', a')"]
  B --> R["Regress Q onto y<br/>on (s, a) in D"]
  R --> M{"max_a' picks an<br/>action not in D?"}
  M -- "yes: no data corrects it" --> O["Overestimation grows<br/>each iteration (S24, S40)"]
  M -- "CQL: push down logsumexp Q,<br/>push up Q on data (S56)" --> C["Conservative Q:<br/>below Q* (S55)"]
  O --> P1["Policy follows the fantasy"]
  C --> P2["Policy stays near the data"]
```

The three ideas of the tutorial, one line each:

1. Offline RL can beat the data: it finds the good parts and stitches them together (S17).
2. Every fitted-Q method suffers from action distributional shift (S40).
3. Four families fix it: policy constraints, conservative models, value regularization (CQL), uncertainty (S41-61, summary S60).

### The CQL objective

Lower the "soft maximum" of Q in each data state. Raise Q at the actions in the data.
Keep the usual TD error small.

```math
\min_Q\ \textcolor{#c05192}{\alpha}\,\mathbb{E}_{s\sim\mathcal D}\Big[\textcolor{#3078db}{\log\sum_a e^{Q(s,a)}}-\mathbb{E}_{a\sim\textcolor{#168874}{\hat\pi_\beta}}[Q(s,a)]\Big]+\tfrac12\,\mathbb{E}_{s,a,s'\sim\mathcal D}\big[(\textcolor{#bd601c}{Q-\hat{\mathcal B}\hat Q})^2\big]\qquad\text{(S56)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{CQL weight}\text{: how hard the penalty pushes Q down}}
\\ \textcolor{#3078db}{\log\sum_a e^{Q(s,a)}} &\quad \textcolor{#3078db}{\textbf{soft maximum}\text{: Q of the most optimistic action}}
\\ \textcolor{#168874}{\hat\pi_\beta} &\quad \textcolor{#168874}{\textbf{behavior policy}\text{: the actions that the data shows}}
\\ \textcolor{#bd601c}{Q-\hat{\mathcal B}\hat Q} &\quad \textcolor{#bd601c}{\textbf{TD error}\text{: gap to the sampled Bellman target}}
\end{aligned}
```

Drag the numbers in [`interactive_math/rl/10_offline_rl.py`](../../interactive_math/rl/10_offline_rl.py).

| Variant | Term | Guarantee (S55) | Code |
|---|---|---|---|
| CQL-v1 | Only push down $`\log\sum_a e^{Q}`$ | Every $`Q(s,a)`$ is a lower bound. "Can be too conservative!" | `algorithms.py` `project_qvalues_cql(variant="v1")`, the notebook default (C10) |
| CQL-v2 | Push down $`\log\sum_a e^{Q}`$, push up $`Q`$ on data | Only $`V(s)`$ is a lower bound. "Much tighter". | `variant="v2"` (ours: the notebook leaves it as a commented term) |

## Prerequisites

| Need | Value |
|---|---|
| Environment | pixi default environment (torch, numpy, matplotlib). CPU only. |
| pixi | Install pixi (<https://pixi.sh>), or load it in your site file (template `tools/site.example.sh`). |
| Before this lesson | `exercises/ex1_mdp.py` (value iteration) and `exercises/ex2_dqn.py` (Q-learning with a network) |

## Quickstart

1. Run the 8 tests.

   ```bash
   # Run from the repository root.
   cd reinforcement_learning && pixi run --frozen python -m pytest -q offline_rl/tests
   ```

2. Run all experiments on the cluster: 175 runs, 5 seeds.

   ```bash
   # Run from the repository root.
   tools/submit.sh slurms/offline_rl_lab.sh
   ```

3. Or run them on a login node with 8 processes, about 3 minutes.

   ```bash
   # Run from the repository root.
   cd reinforcement_learning && pixi run --frozen python -m offline_rl.experiments --workers 8
   ```

4. Open the notebook copy if you want the original Colab flow: [`offline_rl_tutorial.ipynb`](offline_rl_tutorial.ipynb).

## Experiments and results

Setup of the notebook (C12, C14): a 4 x 8 maze and smooth 8-D observations. MLP [20, 20], Adam 1e-3, gamma 0.95.
Slurm job 26009077 ran all 175 runs in 25 s on one CPU node (2026-11-28). Mean ± standard deviation over 5 seeds.

![Q errors and visitations](figures/01_gridworld_q_errors_and_visitation.png)

![Three experiments, 5 seeds](figures/02_offline_rl_experiments_5_seeds.png)

### Experiment 1: naive FQI (C18)

Teach-back question: "Why can FQI be accurate on the data and still wrong for the policy?"

| Data weights | mean(Q - Q*) all (s, a) | Q - Q* under data | Q - Q* under learned policy | Normalized return |
|---|---:|---:|---:|---:|
| optimal-policy visitation | +6.37 ± 2.09 | -0.28 ± 0.66 | +1.05 ± 1.61 | 0.40 ± 0.55 |
| random | +37.4 ± 75.3 | +33.7 ± 67.2 | +110 ± 232 | 0.40 ± 0.55 |
| random + optimal | +3.38 ± 1.46 | +5.30 ± 3.06 | +7.83 ± 4.96 | 0.60 ± 0.55 |
| mixed (4 random policies) | +791 ± 1773 | +323 ± 739 | +1848 ± 4146 | 0.00 ± 0.00 |
| uniform (ours, the hint of C18) | +1.69 ± 2.44 | +1.69 ± 2.44 | +4.74 ± 7.80 | 0.80 ± 0.45 |

Answers to the questions of C18, from these numbers:

| Question (C18) | Answer |
|---|---|
| A weighting without overestimation? | Uniform data gives the smallest error and the best return. Full coverage leaves no OOD action (S24, S45). |
| Most overestimation? | `mixed` diverges in some seeds. Optimal-policy data is accurate on the data (-0.28) but +6.4 on all actions: narrow data (S42, S53). |
| Effect on the learned policy? | The error under the learned policy is larger than under the data: the policy goes where Q is wrong (S25). |

Gap check: note that C19 overwrites the chosen weights with the optimal-policy visitation. In the notebook, the composition setting has no effect on Experiment 1. Our port uses each composition.

### Experiment 2: CQL (C22)

Teach-back question: "Why does a larger alpha first help and then hurt?"

| Variant, alpha | Q - Q* under data | Q - Q* under learned policy | Normalized return |
|---|---:|---:|---:|
| v1, 0.1 | -1.82 ± 0.02 | -1.51 ± 0.32 | 0.60 ± 0.55 |
| v1, 0.3 | -2.91 ± 0.03 | -2.84 ± 0.04 | 1.00 ± 0.00 |
| v1, 1.0 | -8.19 ± 0.02 | -8.13 ± 0.03 | 1.00 ± 0.00 |
| v1, 3.0 | -25.6 ± 0.05 | -25.5 ± 0.08 | 1.00 ± 0.00 |
| v1, 10.0 | -89.3 ± 0.62 | -84.0 ± 14.7 | 0.20 ± 0.45 |
| v2, 0.1 | +2.81 ± 0.08 | +2.84 ± 0.07 | 1.00 ± 0.00 |
| v2, 1.0 | +1.79 ± 0.76 | +1.78 ± 0.78 | 1.00 ± 0.00 |
| v2, 10.0 | -10.7 ± 3.64 | -10.7 ± 3.63 | 1.00 ± 0.00 |

Same data as Experiment 1 row 1, where FQI reached 0.40. CQL-v1 with alpha 0.3 to 3 finds the optimal policy in 5 of 5 seeds.
At alpha 10, v1 is too conservative (S55: "can be too conservative").
At the same alpha, v2 stays closer to Q* (S55: "much tighter").
The slides show no alpha sweep; this table is ours.

### Experiment 3: finite data (C26)

Teach-back question: "Why does FQI break with 20 samples while CQL only stalls?"

| Data, size | FQI mean(Q - Q*) | FQI return | CQL (alpha 0.1) mean(Q - Q*) | CQL return |
|---|---:|---:|---:|---:|
| optimal, 20 | +23,110 | 0.00 | -2.00 | 0.00 |
| optimal, 100 | +48,529 | 0.00 | +3.62 | 0.60 |
| optimal, 2000 | +30.4 | 0.20 | +6.46 | 0.60 |
| random + optimal, 100 | +780 | 0.00 | -2.67 | 0.00 |
| random + optimal, 2000 | +6.53 | 0.40 | +0.71 | 0.80 |

With samples, each backup sees one next state, and the regression sees only the data actions.
FQI values explode (S26: sampling and function-approximation errors "become much more severe in offline RL").
CQL keeps Q in range at every size. Return still needs enough data.

![Return over training](figures/03_return_over_training.png)

C26 asks what long training does. The figure shows the mean return every 5 iterations.
The slides warn: "excessive training on the same offline dataset can produce poor solutions" (S63).
They recommend fitted Q-evaluation (FQE) for policy selection (S64). This lesson does not implement FQE yet.

## API/Interface

| Function | File | Notebook cell |
|---|---|---|
| `tutorial_env(seed)` | `gridworld.py` | C3, C14 |
| `q_iteration(env, num_itrs)` | `algorithms.py` | C8 |
| `fitted_q_iteration(env, net, weights=..., sampled=..., training_dataset=...)` | `algorithms.py` | C9 |
| `conservative_q_iteration(..., cql_alpha, variant)` | `algorithms.py` | C10 |
| `dataset_weights(env, q_star, composition, rng)`, `sample_dataset(...)` | `algorithms.py` | C15, C16 |
| `overestimation_metrics(env, q, q_star, weights)` | `algorithms.py` | C20, plus exact return (ours) |
| `policy_return(env, policy)` | `algorithms.py` | ours, $`V^\pi=(I-\gamma P^\pi)^{-1}r`$ (S36) |

## Connections in this repository

| Topic | Where | Link |
|---|---|---|
| Behavioral cloning error $`O(T^2)`$ | S21 | [`imitation_learning/tutorials/icml2018_il/`](../../imitation_learning/tutorials/icml2018_il/README.md) measures it |
| Q-learning with a network | `exercises/ex2_dqn.py` | DQN is online; this lesson removes the online data |
| Offline data of real robots | Open X-Embodiment, LeRobot datasets | [`third_party/_digests/rt-x.md`](../../third_party/_digests/rt-x.md) |
| CMU 16-831 L11 Advanced RL | private notes `sim/research_notes/lecture_L11_advanced_rl.md` | covers the same algorithm families |

## Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests | `pixi run --frozen python -m pytest -q offline_rl/tests` | 8 passed in 24 s (login node), 13 s (Slurm) |
| Experiments | `tools/submit.sh slurms/offline_rl_lab.sh` | Slurm 26009077: 175 runs in 25 s on one CPU node |
| Figures | `pixi run --frozen python -m offline_rl.experiments --figures-only` | 3 PNG files in `figures/` |
| Not done | FQE policy selection (S64), continuous-action CQL, D4RL datasets | open |
