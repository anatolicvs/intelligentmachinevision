# Lesson: Imitation Learning (ICML 2018 tutorial, with an experiment)

## Overview

### What is imitation learning?

You show the robot how to do the task, and the robot learns to do the same.
You do not write a program for the motion. You do not write a reward. You give examples.

The tutorial states it in one line: "Given: demonstrations or demonstrator. Goal: train a policy to mimic
demonstrations" (S2). A policy is the function that maps what the robot senses to what it does next.

| Ingredient (S3) | In this repository |
|---|---|
| Demonstrations or a demonstrator | You teleoperate the SO-101 arm: `scripts/record_teleop_demos.py` |
| Environment or simulator | The MuJoCo scene in `so101_gym/` |
| Policy class | The network in `hw3/model.py` |
| Loss function | Distance between the policy action and your action |
| Learning algorithm | Behavioral cloning (`scripts/train.py`), DAgger (`scripts/dagger_eval.py`) |

```mermaid
flowchart LR
  E["Expert shows the task<br/>(teleoperation, video)"] --> D["Demonstrations:<br/>pairs of state and action"]
  D --> L["Learning:<br/>fit a policy to the pairs"]
  L --> P["Policy:<br/>state -> action"]
  P --> R["Robot does the task alone"]
```

### Why it matters for robotics

| Reason | Meaning | Source |
|---|---|---|
| Rewards are hard to write | "Fold the towel" is easy to show and hard to score. A wrong reward teaches a wrong trick: the boat of S41 circles for points and never finishes the race. | S41 |
| Trial and error is expensive on hardware | Reinforcement learning needs many attempts. A real robot is slow, and a bad attempt can break it. Imitation starts from good behavior. | S148 (sample complexity, cost of experimentation), S107-S108 |
| People are a ready source of skill | A person can drive, fly or stack with a joystick, a VR set or the robot's own arm. Each demonstration is training data. | S5 (ALVINN driving), S6 (helicopter), S10, S110-S115 |
| It scales with data | Today's robot foundation models learn mostly by imitation. RT-2 learns from robot demonstrations of 13 robots. Open X-Embodiment holds 1M+ demonstrated episodes. GR00T 2 uses 23,500 h of teleoperation and 402,730 h of human video. | [`rt-x.md`](../../../third_party/_digests/rt-x.md), [`gr00t-2.md`](../../../third_party/_digests/gr00t-2.md) |

Imitation learning has one central weakness: the robot's own small mistakes take it to places the expert
never showed. This lesson measures that weakness and the standard fix.

When is imitation the wrong tool? The tutorial names the trade-offs against reinforcement learning (S148):
sample complexity, cost of experimentation, simulator availability, generalization.
With a fast simulator and a clear reward, reinforcement learning can exceed the demonstrator; see
[`reinforcement_learning/`](../../../reinforcement_learning/README.md).

### What this lesson teaches

Imitation learning trains a policy from an expert's demonstrations instead of a reward.
Behavioral cloning (BC) copies the expert like a supervised classifier. It fails because its own mistakes
lead it into states the expert never showed. DAgger fixes this: it asks the expert what to do in the states
that the learner itself visits.

Analogy: a learner driver who only watched an instructor drive on the lane centre.
After one drift to the edge, the learner has never seen an edge and does not know the way back.
DAgger is the instructor in the passenger seat who says "steer left now" exactly when the learner drifts.

| Item | Value | Source |
|---|---|---|
| Slides | [`icml2018_imitation_learning_tutorial.pdf`](icml2018_imitation_learning_tutorial.pdf), 149 slides, Yisong Yue and Hoang M. Le, ICML 2018 | S1 |
| Original links | <https://www.slideshare.net/slideshow/imitation-learning-tutorial/105192070>; site <https://sites.google.com/view/icml2018-imitation-learning/>; video <https://www.youtube.com/watch?v=WjFdD7PDGw0> | site |
| PDF origin | Google Drive file of the official tutorial site (SlideShare blocks scripted downloads) | 2026-11-28 |
| Experiment | [`compounding_error_lab.py`](compounding_error_lab.py): BC vs DAgger, cost vs horizon | ours |
| Course exercise | [`../../scripts/dagger_eval.py`](../../scripts/dagger_eval.py): DAgger with a human expert on the SO-101 arm | course |

`S28` = slide 28. Many slide images credit other authors; the slides state no reuse license. This folder keeps
the PDF for study and does not copy slide images into other documents.

### Words

| Word | Meaning |
|---|---|
| Expert $`\pi^*`$ | The demonstrator: a human, a planner or a trained policy (S11). |
| $`P^*`$ | The state distribution of the expert's demonstrations (S17). |
| $`P(s\mid\theta)`$ | The state distribution that the learner $`\pi_\theta`$ itself visits (S28). |
| $`\varepsilon`$ | The learner's training loss on expert states (S28). |
| Interactive expert | An expert who labels states that the learner reached (S24, S32). |

## Core Architecture

The landscape of the tutorial (S24, verbatim table):

| | Direct policy learning | Reward learning | Access to environment | Interactive demonstrator | Pre-collected demonstrations |
|---|---|---|---|---|---|
| Behavioral cloning | Yes | No | No | No | Yes |
| Direct policy learning (interactive IL) | Yes | No | Yes | Yes | Optional |
| Inverse reinforcement learning | No | Yes | Yes | No | Yes |

```mermaid
flowchart TD
  Q1{"Can the expert label<br/>states the learner reaches?"} -- "no" --> Q2{"Do small mistakes<br/>stay small? (S21)"}
  Q2 -- "yes: reactive task,<br/>demos cover the states" --> BC["Behavioral cloning<br/>(S17-S21)"]
  Q2 -- "no: errors compound" --> IRL["Inverse RL: learn the reward,<br/>then RL (S41-S73)"]
  Q1 -- "yes" --> DA["DAgger: aggregate expert<br/>labels on learner states (S32)"]
  IRL --> Q3{"Known dynamics,<br/>small MDP?"}
  Q3 -- "yes" --> MG["Model-given IRL:<br/>max-margin, MaxEnt (S45-S60)"]
  Q3 -- "no" --> MF["Model-free IRL:<br/>guided cost learning, GAIL (S61-S72)"]
```

The flowchart is ours. The slides give the rules but no chart: S21 (use BC when), S23, S47, S60, S61, S73.

### The two results that matter

The first result links two losses. One is the training error on expert states. The other is the loss on the learner's own states.

Behavioral cloning (S28, paraphrasing Ross and Bagnell 2010, Thm. 2.1):

```math
L(a^*,a^*)=0,\quad \textcolor{#bd601c}{\varepsilon}=\mathbb E_{(s,a^*)\sim \textcolor{#168874}{P^*}}\,L(a^*,\textcolor{#3078db}{\pi_\theta}(s))\ \Rightarrow\ \mathbb E_{s\sim \textcolor{#3078db}{P(s\mid\theta)}}\,L(a^*(s),\pi_\theta(s))=O(\textcolor{#7d6cc4}{T}\textcolor{#bd601c}{\varepsilon})
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{training error}\text{: mean loss on expert states}}
\\ \textcolor{#168874}{P^*} &\quad \textcolor{#168874}{\textbf{expert state distribution}\text{: states in the demonstrations}}
\\ \textcolor{#3078db}{\pi_\theta} &\quad \textcolor{#3078db}{\textbf{learner policy}\text{: maps a state to an action}}
\\ \textcolor{#3078db}{P(s\mid\theta)} &\quad \textcolor{#3078db}{\textbf{learner state distribution}\text{: states the learner itself visits}}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: number of steps in one episode}}
\end{aligned}
```

"Error on T-step trajectory is $`O(T^2\varepsilon)`$" (S28). One mistake at step $`t`$ can cost every
remaining step. The chance of a first mistake grows with $`t`$. Summed over $`T`$ steps, that gives $`T^2`$.

The cost $`J`$ of a policy sums the task cost of each step over the $`T`$ steps of one episode. The bound says how much worse BC does than the expert.

```math
\textcolor{#3078db}{J(\pi_\theta)}\le \textcolor{#3078db}{J(\pi^*)}+O(\textcolor{#7d6cc4}{T^2}\textcolor{#bd601c}{\varepsilon})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J(\pi_\theta)} &\quad \textcolor{#3078db}{\textbf{learner cost}\text{: summed step cost of BC over T steps}}
\\ \textcolor{#3078db}{J(\pi^*)} &\quad \textcolor{#3078db}{\textbf{expert cost}\text{: the same sum for the expert}}
\\ \textcolor{#7d6cc4}{T^2} &\quad \textcolor{#7d6cc4}{\textbf{horizon squared}\text{: T slip chances, each costs up to T}}
\\ \textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{training error}\text{: mean loss on expert states}}
\end{aligned}
```

Drag the numbers in [`interactive_math/learning/01_compounding_error.py`](../../../interactive_math/learning/01_compounding_error.py).

DAgger (S32, the sequential learning reduction, verbatim):

<!-- ste-lint: off -->
```text
Initial predictor: π0
For m=1
  • Collect trajectories τ via rolling out πm-1
  • Estimate state distribution Pm using s∈τ
  • Collect interactive feedback {π*(s)|s∈τ}
  • Data Aggregation (e.g., DAgger)
      ○ Train πm on P1 ∪ … ∪ Pm
  • Policy Aggregation (e.g., SEARN & SMILe)
      ○ Train π'm on Pm
      ○ πm = βπ'm + (1-β)πm-1
```
<!-- ste-lint: on -->

The slides show the no-regret rate $`R_M=O(1/\sqrt M)`$ for DAgger (S33) but no $`O(\varepsilon T)`$ trajectory bound.
That bound is Theorem 3.2 of Ross, Gordon and Bagnell (AISTATS 2011). Our experiment measures it.

DAgger trains on expert labels for the learner's own states. Then each mistake costs a bounded number of steps, so the cost grows linearly in $`T`$.

```math
\textcolor{#3078db}{J(\pi_{\text{DAgger}})}\le \textcolor{#3078db}{J(\pi^*)}+O(\textcolor{#bd601c}{\varepsilon}\textcolor{#7d6cc4}{T})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J(\pi_{\text{DAgger}})} &\quad \textcolor{#3078db}{\textbf{DAgger cost}\text{: summed step cost of DAgger over T steps}}
\\ \textcolor{#3078db}{J(\pi^*)} &\quad \textcolor{#3078db}{\textbf{expert cost}\text{: the same sum for the expert}}
\\ \textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{training error}\text{: mean loss on the aggregated states}}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: number of steps in one episode}}
\end{aligned}
```

Drag the numbers in [`interactive_math/learning/01_compounding_error.py`](../../../interactive_math/learning/01_compounding_error.py).

## Prerequisites

| Need | Value |
|---|---|
| Environment | pixi default environment (numpy, matplotlib). CPU only, no GPU. |
| pixi | Install pixi (<https://pixi.sh>), or load it in your site file (template `tools/site.example.sh`). |
| Before this lesson | Exercise 1 of [`../../README.md`](../../README.md) (BC on the SO-101 arm) |

## Quickstart

1. Run the experiment. It prints the costs and saves `figures/compounding_error.png`.

   ```bash
   # Run from the repository root.
   cd imitation_learning && pixi run --frozen python tutorials/icml2018_il/compounding_error_lab.py
   ```

2. Run the tests.

   ```bash
   # Run from the repository root.
   cd imitation_learning && pixi run --frozen python -m pytest -q tutorials/icml2018_il
   ```

3. Do the real version: Exercise 2 of the course, `scripts/dagger_eval.py`, where you are the interactive expert.

## The experiment

Setup (ours): a lane with offsets -50 to 50. The expert steers back to 0. The learner is a lookup table.
It picks a wrong action with probability $`\varepsilon=0.01`$ in states it trained on (its training error, S28).
In a state without data it repeats its most common label, "keep straight".
BC trains on 20 expert demonstrations. DAgger starts from them and adds 10 rounds of 20 learner rollouts (S32).
Cost: 1 for each step off the lane centre. 5 seeds x 2000 episodes per horizon.

![Compounding error](figures/compounding_error.png)

| Horizon T | BC cost | DAgger cost | $`\varepsilon T^2/2`$ | $`\varepsilon T`$ |
|---:|---:|---:|---:|---:|
| 10 | 0.52 | 0.10 | 0.5 | 0.1 |
| 20 | 1.99 | 0.20 | 2.0 | 0.2 |
| 40 | 7.14 | 0.43 | 8.0 | 0.4 |
| 80 | 25.2 | 0.89 | 32 | 0.8 |
| 160 | 80.9 | 1.83 | 128 | 1.6 |
| log-log slope | 1.82 | 1.04 | 2 | 1 |

What the numbers teach:

| Observation | Reason |
|---|---|
| BC grows like $`T^2`$ for small $`\varepsilon T`$. | Each step adds a chance of a first mistake, and each mistake costs the rest of the episode. |
| BC bends below $`T^2`$ at large T. | A first mistake becomes almost certain. The cost cannot exceed T. |
| DAgger grows like $`T`$. | The learner saw the off-centre states and steers back after each mistake. Each mistake costs one step. |

Teach-back question: "Why does more expert data not fix BC here?" Gap check: the expert never leaves the
centre, so more demonstrations add no off-centre state. Only data from the learner's own states helps (S19, S32).

Version note: an earlier draft let the learner guess randomly in unseen states. That random walk often returned
to the centre, and the BC slope was only 1.52. The "most common label" rule is the worst case of S28.

## API/Interface

| Function | Meaning |
|---|---|
| `run(eps, horizons, seeds, episodes)` | Returns costs per horizon, means and log-log slopes. |
| `train_bc(eps, T, n_demos, rng)` | BC on expert demonstrations only. |
| `train_dagger(eps, T, iterations, rollouts_per_iter, rng)` | DAgger with data aggregation (S32). |

## Beyond this experiment

| Topic in the slides | Slides | Where in this repository |
|---|---|---|
| BC on a real arm | S17-S21 | `scripts/train.py`, `hw3/model.py` (ACT-style policy) |
| DAgger with a human expert | S26-S35 | `scripts/dagger_eval.py` |
| Offline RL can beat BC on mixed data | — | [`reinforcement_learning/offline_rl/`](../../../reinforcement_learning/offline_rl/README.md) |
| Generative models of actions (flow matching) | — | [`vla/`](../../../vla/README.md), GR00T 2 digest |
| Inverse RL, GAIL | S41-S73 | not implemented here |

## Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Experiment | `pixi run --frozen python tutorials/icml2018_il/compounding_error_lab.py` | slopes 1.82 (BC), 1.04 (DAgger), 63 s on a login node |
| Tests | `pixi run --frozen python -m pytest -q tutorials/icml2018_il` | 3 passed in 4 s |
