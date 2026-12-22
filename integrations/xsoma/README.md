# Lesson: XSoma, a policy that learns in imagination, and how a repository proves its claims (`integrations/xsoma/`)

Source: `nico-bohlinger/xsoma`, commit `411e629` (2026-11-17), MIT license, in the submodule [`third_party/xsoma`](https://github.com/nico-bohlinger/xsoma/tree/411e62971c1f42367fb97b0c083830da476594ef).
Paper: N. Bohlinger and J. Peters, "XMimic and XSoma: Learning Humanoid Motion Tracking and Locomotion in Under a Minute", [arXiv 2611.20452](https://arxiv.org/abs/2611.20452), 16 Nov 2026.
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of that commit.
"Paper II-C" means section II-C of the paper.

## 1. Overview

### 1.1 One-page summary

A humanoid robot must walk at a commanded speed on rough ground and must not fall.
The usual training tries actions in a simulator and scores the result. This needs millions of simulator steps.
XSoma adds a learned copy of the simulator, the world model. The policy trains inside this copy.
The copy is a neural network. It can answer one question that a simulator cannot answer.
The question: how does the score change when this action changes a little?
That answer is a gradient. The policy follows it through 48 imagined steps, which is 0.96 seconds (upstream `xsoma/train.py` 70).
The task code gives the score of each imagined step. No second network estimates it (paper II-C).

Analogy (ours): a chess player thinks some moves ahead before each move.
The board in the head of the player is the world model. The real board is the simulator.
Most of the thinking uses the board in the head, because it is fast and it can answer "what if".
The real board only corrects the picture in the head.

Upstream states one result: the Unitree G1 robot reaches the tracking target of Holosoma in 0.77 minutes on 4 GPUs.
Holosoma's own learner FastSAC needs 9.44 minutes on 1 GPU (upstream README 45-49).
Holosoma is the open training code of Amazon FAR for this robot and task.
Upstream is also a good example of how to prove such a result. That is the second subject of this lesson.

The lesson has five stages. Each stage has code, a test and one measurement.

| Stage | Idea | Our file | Upstream |
|---|---|---|---|
| 1. Gradient through imagination | Follow the slope of the imagined score back through each step. | [`imagination.py`](imagination.py) `imagine`, `pathwise_gradient` | `xsoma/train.py` 281-320 |
| 2. World model | A network predicts the change of the state. A fixed formula integrates it. | [`imagination.py`](imagination.py) `wm_step`, `wm_loss` | `xsoma/nets.py` 106-170, `xsoma/train.py` 206-238 |
| 3. Falls | The value of a fall is exact. Its slope comes from a smooth curve. | [`imagination.py`](imagination.py) `fall_flag` | `xsoma/train.py` 272-279 |
| 4. The loop and more learners | Collect one step, fit the model, update the policy. Then add learners. | [`imagination.py`](imagination.py) `train` | `xsoma/train.py` 4-12, `xsoma/multi_gpu.py` 1-25 |
| 5. The real runs | The unchanged upstream training on our GPUs. | [`repro.py`](repro.py), [`slurms/xsoma_repro.sh`](../../slurms/xsoma_repro.sh) | `train.py`, `xsoma/evaluate.py` |

Measured on 2026-12-08. Sections 6 to 11 hold the tables and their sources.

| Question | Answer |
|---|---|
| Do the upstream tables follow from the committed files? | Yes. 17 of 18 stated numbers agree with our recomputation. One sentence states 0.5 % falls; the files give 0.43 %. |
| How firm is the speedup of 12.3? | The files leave 12.0 to 18.3 open, because a checkpoint exists only each 15 seconds. |
| Does the speedup depend on the height of the target? | Yes. With both limits 10 % lower it is 6.0. So the source of the target matters. |
| Does the gradient through a learned model point the right way? | In our small task, yes: the cosine to the gradient through the true physics is 1.000. |
| Why not estimate the gradient from samples? | 16 rollouts through the model agree better (0.92) than 4096 rollouts of the sample estimate (0.63). |
| Does the upstream training repeat on other GPUs? | Yes. 6 of 6 runs on A100 GPUs pass the target after the same count of environment steps. The clock time is longer. |
| Does the horizon matter? | Yes. With 48 steps, 5 of 5 seeds pass. With 16 or 8 steps, 0 of 5 pass. |
| What does the fall gradient do? | Without a dense angle penalty it decides all: 5 of 5 seeds pass with it, 0 of 5 without it. |
| Which parts gave no gain in the small task? | The 8-step fit of the world model, and the straight-through flag over the plain sigmoid. |

![Small task: learning curves of the default variant and the steps to target of each variant](figures/toy_learning.png)

### 1.2 Quick reference

| Component | What it does | Code |
|---|---|---|
| Small task | A cart balances a pole and follows a speed command. A large pole angle is a fall. | [`toy_task.py`](toy_task.py) |
| Small simulator | 256 carts in NumPy. It gives numbers and no gradients. | [`toy_task.py`](toy_task.py) `ToySim` |
| Evaluator | 512 carts, one 10 s episode, no exploration noise. One function for each checkpoint. | [`toy_task.py`](toy_task.py) `evaluate` |
| World model | MLP with 2 hidden layers of 64. It predicts increments. | [`imagination.py`](imagination.py) `wm_step` |
| Imagination | 48 steps: policy, world model, exact reward, fall flag | [`imagination.py`](imagination.py) `imagine` |
| Training loop | Collect, fit the world model, update the policy | [`imagination.py`](imagination.py) `train` |
| Experiments | 11 variants with 5 seeds, the gradient comparison, the world-model comparison | [`experiments.py`](experiments.py) |
| Audit | Recomputes the upstream table and tests how firm it is | [`audit.py`](audit.py) |
| Real runs | Summarizes our GPU runs of the upstream code | [`repro.py`](repro.py) |
| Tables | Prints each measured table of this file from the results files | [`report.py`](report.py) |

### 1.3 Source rule

| Thing | Origin |
|---|---|
| The method, the robot task, the GPU training code, the published results | Upstream. We run it unchanged and we read its files. This directory holds no copy of its files. |
| The small cart task, the experiments, the audit, the figures and all numbers that have "ours" in their row | Ours |
| The equations | The paper (equations 1 and 2) and the upstream docstrings. Each formula card names its source. |
| Each analogy | Ours |

Five of our functions follow the structure of upstream functions, because they compute the same thing for a smaller task.
Upstream has the MIT license (Copyright 2026 Nico Bohlinger), which permits this use.

| Our function | Upstream function |
|---|---|
| `imagination.fall_flag` | `xsoma/train.py` 272-279, `termination` |
| `imagination.discounted_return`, `survival` | `xsoma/train.py` 315-318 |
| `imagination.norm_update` | `xsoma/nets.py` `rn_update` |
| `imagination.clip_by_global_norm` | `xsoma/optim.py` `clip_by_global_norm` |
| `toy_task.evaluate` | `xsoma/evaluate.py` 33-61 |

Two tests compare `norm_update`, `clip_by_global_norm` and the drift weight with the upstream code.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| Policy | The network that maps an observation to an action |
| World model | The network that predicts the next state from a state and an action |
| Imagination | A rollout of the policy inside the world model, without the simulator |
| Rollout | One sequence of steps from one start state |
| Horizon | The number of imagined steps of one rollout |
| Critic | A network that estimates the score after the horizon. XSoma has none. |
| Open loop | The model predicts many steps from its own predictions and does not look at the data |
| Checkpoint | A policy file with its training time |
| Target, pass rule | The scores that a checkpoint must reach, and for how many checkpoints in a row |
| Seed | The start number of the random generator. A new seed gives a new run of the same experiment. |
| Baseline | The older method that the new method must beat |
| Stale gradient | A gradient from an older copy of the policy |
| Layout AL | Upstream name: the actor on GPU 0, one learner on each other GPU |

### 2.2 Symbols

| Symbol | Meaning | Small task | Upstream |
|---|---|---|---|
| $`H`$ | Horizon | 48 steps | 48 steps (`train.py` 70) |
| $`\gamma`$ | Discount | 0.99 | 0.99 (`train.py` 77) |
| $`c_t`$ | Survival weight: 1 until the first fall, then 0 | `survival` | `train.py` 315-316 |
| $`d`$ | Fall flag of an imagined state | `fall_flag` | `train.py` 272-279 |
| $`m`$ | Clearance: the distance to a fall | 0.6 rad minus the pole angle | Smallest height of pelvis, hips and shoulders over the terrain |
| $`\tau`$ | Width of the smooth fall curve | 0.05 rad | 0.02 m (`train.py` 82) |
| $`\xi`$ | Context: the randomized values of one robot | Pole length, pole mass, motor gain | Masses, friction, gains |
| $`w`$ | Weight of the new speed in a position step | 0.625 | 0.625 (`nets.py` 106) |

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_int-xsoma-loop.png" alt="The simulator (ToySim or MuJoCo Warp) runs 1 step of each robot into the replay buffer of 200 steps. Windows of 8 steps train the world model wm_step; the buffer also gives start states to the imagination of 48 steps. The world model, the policy and the task code (reward, fall rule) run the imagination, which returns G; the gradient of G flows back through all steps into the policy. The policy sends actions, half with noise, to the simulator, and the task code also runs in the simulator." width="750">
</p>

*Read the middle row from left to right; the imagination returns G, the gradient goes to the policy, and the policy acts in the simulator. The task code on top feeds the simulator and the imagination.*

The task code has two users: the simulator and the imagination.
So no network learns the reward or the fall rule. The world model learns only the motion.
Upstream does the same (`xsoma/task.py` 2, `tools/check_heads.py`).

The small task copies the shape of the robot task, not its size.

| Property | Small task (ours) | Upstream |
|---|---|---|
| Robot | Cart with a pole, 3 state values, 1 action | Unitree G1, 29 joints |
| Command | Cart speed in -1 to 1 m/s; 20 % of the commands are 0 | 3 velocities in -1 to 1; 20 % are 0 (`task.py` 83-84) |
| Fall | Pole angle above 0.6 rad | Pelvis, hip or shoulder touches the ground |
| Policy rate | 50 Hz: 4 physics steps of 5 ms | The same (`task.py` 50-51) |
| Reward weights | Tracking 2.0, alive 1.0, angle penalty -10, action rate -0.1 | Tracking 2.0, alive 1.0 or 10, orientation -10 and 7 more terms (`task.py` 168-185) |
| Robots in training | 256 | 4096 (`train.py` 45) |
| Networks | 2 hidden layers of 64 | 512-512-512 and 512-256-128 (`train.py` 61, `nets.py` 182) |
| Optimizer | Adam, learning rates 1e-3 | Muon and Adam, 4e-4 and 3e-4 (`train.py` 65-66, 73) |
| World-model-only iterations | 100 | 200 (`train.py` 59) |
| Update gates, penalty curriculum, action delay | None | Yes (`train.py` 67, 75; `task.py` 228-254, 267) |

The next options have the upstream defaults. A test compares each one with `xsoma/train.py`.

| Option | Value |
|---|---|
| Buffer, warm-up | 200 steps, 32 steps |
| World-model fit | 3 batches of windows of 8 steps |
| Horizon, policy updates | 48 steps, 2 updates for each iteration |
| Gradient clip, policy average, discount | 1.0, 0.995, 0.99 |
| Exploration | Noise 0.3 on half of the robots |
| New command in imagination | Half of the start states |

## 4. Prerequisites

| Item | Value |
|---|---|
| Environment for the lesson | The pixi environment `pora` of this repository: JAX 0.10.2 on the CPU, NumPy, Matplotlib, optax and pytest |
| Submodule | `third_party/xsoma`: the result files for the audit, and the oracle of 7 tests |
| Environment for the real runs | A uv environment outside the repository, from the pinned `third_party/xsoma/requirements.txt` |
| GPU for the real runs | NVIDIA with CUDA 12. The Warp wheel needs driver 580 or newer (upstream README 201). 2 or more GPUs for the layout AL. |
| Site file | `tools/env.sh` reads it. It sets `IMV_DATA` and the Slurm partitions. |
| Knowledge | A policy, a reward, a gradient step |

Without the submodule, 7 tests skip and the audit does not run. Get it with this command:

```bash
git submodule update --init third_party/xsoma
```

## 5. Quickstart

Run each command in the root folder of the repository.

1. Run the tests (31 tests, about 1 minute).

   ```bash
   pixi run --frozen -e pora python -m pytest -q integrations/xsoma/tests
   ```

2. Recompute the upstream numbers from the upstream files (2 seconds).

   ```bash
   pixi run --frozen -e pora python -m integrations.xsoma.audit
   ```

3. Train one policy of the small task on one CPU core (about 2 minutes).

   ```bash
   pixi run --frozen -e pora python -m integrations.xsoma.imagination --iterations 600 --ckpt_iters 50
   ```

4. Run all experiments of the lesson on a CPU node (55 trainings, about 9 minutes on 40 cores).

   ```bash
   tools/submit.sh slurms/xsoma_lesson.sh
   ```

5. Install the upstream environment one time. The block is in the header of [`slurms/xsoma_repro.sh`](../../slurms/xsoma_repro.sh).

6. Run the upstream training on the GPUs of one node.

   ```bash
   tools/submit.sh slurms/xsoma_repro.sh
   ```

7. Write the tables of this file again from the results files.

   ```bash
   pixi run --frozen -e pora python -m integrations.xsoma.report --write
   ```

## 6. Stage 1: the gradient through imagination

A policy gets better when it moves its weights in the direction that raises the score.
The hard part is to find that direction.
XSoma computes it. The score of an imagined rollout is a chain of known functions. The chain rule gives its slope.

**Analogy (ours).** You roll a ball down a marble run and want it to land in a cup.
Without a model, you move the start at random and watch where the ball lands.
With a model of the run, you compute how the landing point moves when the start moves. One roll is enough.

The score of a policy is the mean discounted reward of imagined rollouts. This is equation 1 of the paper without its critic term.
The rollouts start at recorded states of the simulator.

```math
J(\theta) = \mathbb{E}_{s_0 \sim \mathcal{B}}\left[\sum_{t=0}^{\textcolor{#7d6cc4}{H}-1} \textcolor{#7d6cc4}{\gamma}^{t}\,\textcolor{#c05192}{c_t}\,\textcolor{#168874}{r(\hat{s}_t, a_t)}\right],\qquad \hat{s}_{t+1} = \textcolor{#7d6cc4}{f}(\hat{s}_t, a_t, \xi),\qquad a_t = \textcolor{#3078db}{\pi_\theta}(o(\hat{s}_t))
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{H} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: 48 imagined steps, 0.96 s}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{discount}\text{: 0.99, later steps count less}}
\\ \textcolor{#c05192}{c_t} &\quad \textcolor{#c05192}{\textbf{survival weight}\text{: 1 until a fall, then 0}}
\\ \textcolor{#168874}{r(\hat{s}_t, a_t)} &\quad \textcolor{#168874}{\textbf{reward}\text{: the exact function of the task}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{world model}\text{: the learned step of the robot}}
\\ \textcolor{#3078db}{\pi_\theta} &\quad \textcolor{#3078db}{\textbf{policy}\text{: the network that training changes}}
\end{aligned}
```

The code reads the reward on the state after the step, as the simulator does (upstream `xsoma/train.py` 283-284, our `imagine`).
Each function in the chain has a derivative. So `jax.grad` gives the slope of $`J`$ for each policy weight.

A method without a world model cannot do this. It adds noise to the actions and compares the scores.
The name of that estimate is the score function, or REINFORCE (Williams, 1992). Our `score_function_gradient` implements it.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.xsoma.experiments gradient
```

**Observe.** Experiment `gradient`, [`results/toy_gradient.json`](results/toy_gradient.json), Slurm job 26171488.
The script makes each estimate 12 times, from new start states and new noise.
The number is the mean cosine between two of the 12 estimates. 1 means that all estimates point the same way.

<!-- report:toy_gradient -->
| Policy after iteration | Gradient estimate | 16 rollouts | 64 rollouts | 256 rollouts | 1024 rollouts | 4096 rollouts |
|---|---|---|---|---|---|---|
| 150 | Through the learned world model | 0.16 | 0.38 | 0.82 | 0.96 | 0.99 |
| 150 | Through the true physics | 0.18 | 0.38 | 0.82 | 0.96 | 0.99 |
| 150 | Score function, no derivative | -0.01 | -0.00 | 0.05 | 0.01 | 0.07 |
| 400 | Through the learned world model | 0.92 | 0.97 | 0.99 | 1.00 | 1.00 |
| 400 | Through the true physics | 0.93 | 0.97 | 0.99 | 1.00 | 1.00 |
| 400 | Score function, no derivative | -0.04 | 0.04 | 0.15 | 0.20 | 0.63 |
<!-- /report:toy_gradient -->

The gradient through the learned model needs 256 rollouts for a cosine of 0.82 early in training.
The sample estimate has no stable direction there, even with 4096 rollouts.
Later, 16 rollouts through the model (0.92) agree better than 4096 rollouts of the sample estimate (0.63).

Is the learned model good enough for this? The next table compares the means over all 49152 rollouts.

<!-- report:toy_gradient_agreement -->
| Policy after iteration | Rollouts in each mean | Cosine: learned model to true physics | Length ratio: learned model to true physics | Cosine: score function to true physics |
|---|---|---|---|---|
| 150 | 49152 | 1.000 | 1.01 | 0.897 |
| 400 | 49152 | 1.000 | 0.99 | 0.977 |
<!-- /report:toy_gradient_agreement -->

The learned model and the true physics give the same direction and the same length.
The sample estimate points near that direction. So the two families estimate the same quantity.

![Agreement of two gradient estimates against the number of rollouts](figures/toy_gradient.png)

The purple line is below the blue line: the two are almost equal.

**Teach back.**

1. Why can a simulator not give this gradient, and a world model can?
   Answer: the world model is a network, so each step has a derivative. This simulator returns numbers only.
2. Why does the sample estimate need many rollouts?
   Answer: it sees only the final score of noisy rollouts. The effect of one action hides in that noise.

**Gap check.**

- The test is on a task with 3 state values. It does not show that the gradient stays useful for 29 joints with contacts.
  Upstream shows that with its training results, not with a gradient test.
- The physics of the cart is smooth. A foot that hits the ground is not. The paper names no test of the gradient at contacts.

## 7. Stage 2: the world model

The world model must predict 48 steps in a row from its own outputs. A small error in each step can grow.
Upstream uses two ideas against that. The model has the structure of the physics. The fit uses windows of 8 steps.

**Analogy (ours).** A navigator without GPS computes the new position from speed and time.
He does not learn the position. He learns only the correction for wind and current.
The fixed rule does most of the work, so the learned part can be small.

The simulator makes $`n = 4`$ small steps for each policy step, and each small step uses the new speed.
For a constant acceleration, the position then moves with a fixed mix of the old and the new speed.
Our `drift_weight` derives the weight. Upstream has the same constant (`xsoma/nets.py` 106).

```math
\theta_{t+1} = \theta_t + \Delta t\,\big((1-\textcolor{#c05192}{w})\,\omega_t + \textcolor{#c05192}{w}\,\omega_{t+1}\big) + \textcolor{#7d6cc4}{g_\phi}(\cdot)_{\theta},\qquad \omega_{t+1} = \omega_t + \textcolor{#7d6cc4}{g_\phi}(\cdot)_{\omega},\qquad \textcolor{#c05192}{w} = \frac{\textcolor{#7d6cc4}{n}+1}{2\,\textcolor{#7d6cc4}{n}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w} &\quad \textcolor{#c05192}{\textbf{drift weight}\text{: share of the new speed, 0.625}}
\\ \textcolor{#7d6cc4}{g_\phi} &\quad \textcolor{#7d6cc4}{\textbf{network}\text{: predicts the change, starts at zero}}
\\ \textcolor{#7d6cc4}{n} &\quad \textcolor{#7d6cc4}{\textbf{substeps}\text{: 4 physics steps for each policy step}}
\end{aligned}
```

The last layer of the network starts at zero. So the new model already predicts "the speed stays, and the angle drifts with it".

The fit compares a rollout of $`K`$ steps with the recorded steps. The model starts at the first state of the window.

```math
L(\phi) = \frac{1}{B}\sum_{b=1}^{B}\sum_{k=1}^{\textcolor{#7d6cc4}{K}} \textcolor{#c05192}{m_{b,k}}\;\frac{1}{3}\sum_{j=1}^{3}\left(\frac{\hat{s}_{b,k,j} - \textcolor{#168874}{s_{b,k,j}}}{\textcolor{#bd601c}{\sigma_j}}\right)^{2}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{window}\text{: 8 steps predicted in open loop}}
\\ \textcolor{#c05192}{m_{b,k}} &\quad \textcolor{#c05192}{\textbf{mask}\text{: 0 after a reset or a push}}
\\ \textcolor{#168874}{s_{b,k,j}} &\quad \textcolor{#168874}{\textbf{recorded state}\text{: what the simulator gave}}
\\ \textcolor{#bd601c}{\sigma_j} &\quad \textcolor{#bd601c}{\textbf{usual change}\text{: spread of one-step changes}}
\end{aligned}
```

The division by $`\sigma_j`$ puts each state value on the same scale (upstream `xsoma/train.py` 219-227; ours: `wm_loss`).

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.xsoma.experiments world_model
```

**Observe.** Experiment `world_model`, [`results/toy_world_model.json`](results/toy_world_model.json), Slurm job 26171488.
Each model trains for 3000 gradient steps on 300 recorded steps of 256 carts. The test rolls it out on new data.

<!-- report:toy_world_model -->
| Steps of a training window | Seeds | Angle error after 1 step (rad) | Angle error after 8 steps (rad) | Angle error after 24 steps (rad) | Angle error after 48 steps (rad) |
|---|---|---|---|---|---|
| 1 | 5 | 0.0000 (0.0000) | 0.0007 (0.0007 to 0.0008) | 0.0047 (0.0034 to 0.0058) | 0.0361 (0.0273 to 0.0468) |
| 8 | 5 | 0.0000 (0.0000) | 0.0006 (0.0005 to 0.0007) | 0.0041 (0.0034 to 0.0050) | 0.0339 (0.0297 to 0.0431) |
<!-- /report:toy_world_model -->

The two fits are equal within the spread of the seeds. The 8-step window gives no gain in the small task.
The full training loop says the same (section 8). The 1-step fit needs 109 thousand steps to target. The 8-step fit needs 111 thousand.
Our reading: the cart has no contacts and only 3 state values, so a 1-step fit is already good.
Upstream states no measurement of this choice.

![Open-loop error of the pole angle for the two window lengths](figures/toy_world_model.png)

**Teach back.**

1. Why does the network predict a change and not the next state?
   Answer: the change is small and near zero. A zero output is then already a fair prediction.
2. What does the mask do?
   Answer: after a reset or a push, the next recorded state does not follow from the last one. The mask removes those steps.

**Gap check.**

- Upstream inputs have no heading and no position (`xsoma/nets.py` 97-104). The cart model has no position input.
- Upstream uses the Muon optimizer for the hidden weights (`xsoma/optim.py` 17-40). Ours uses Adam only.

## 8. Stage 3: falls

A fall ends an episode. The robot gets no later reward. This is the largest effect of an action on the score.
But a fall is an event: yes or no. An event has no slope, so the gradient of stage 1 cannot see it.

**Analogy (ours).** A cliff edge has no slope before the edge. A walker with closed eyes feels nothing until the fall.
A warning strip before the edge has a slope. The fall is still a fall, but the feet now feel it come.

Upstream keeps the exact event in the value of the score. It takes only the slope from a smooth curve (paper II-C, `xsoma/train.py` 272-279).
The name of this trick is the straight-through estimator.

```math
c_{t+1} = c_t\,(1 - d_{t+1}),\qquad d = \textcolor{#168874}{\mathbb{1}[m \lt 0]} + \Big(\textcolor{#c05192}{\sigma(-m/\tau)} - \mathrm{sg}\big[\sigma(-m/\tau)\big]\Big)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\mathbb{1}[m \lt 0]} &\quad \textcolor{#168874}{\textbf{exact fall}\text{: 1 when the clearance is negative}}
\\ \textcolor{#c05192}{\sigma(-m/\tau)} &\quad \textcolor{#c05192}{\textbf{smooth fall}\text{: sigmoid, gives the slope}}
\end{aligned}
```

Here $`\mathrm{sg}`$ stops the gradient. So the bracket has the value 0 and the slope of the sigmoid.
The brackets matter in 32-bit numbers. Without them, `(1 + s) - s` gives 0.99999994 for some `s`, and a test of the exact value fails.
The upstream line has no brackets. The effect on its return is below 1e-7.

XMimic, the second method of the paper, uses the sigmoid for the value too. Our option `fall_gradient` has the three forms: `straight_through`, `soft` and `none`.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.xsoma.imagination --iterations 600 --upright_weight 0 --fall_gradient none
```

The same command with `--fall_gradient straight_through` learns to balance. This one does not.

**Observe.** Experiment `learning`, [`results/toy_learning.json`](results/toy_learning.json), Slurm job 26171488.
Each variant has 5 seeds and 800 iterations. One evaluator scores each checkpoint: 512 carts, one 10 s episode.
A run passes with a tracking score of 1.75 or more and at most 1 % falls. Both must hold for 3 checkpoints in a row.

<!-- report:toy_learning -->
| Variant | Runs that pass | Env steps to target, thousands: mean (range) | Tracking score at the end: mean (range) | Falls at the end |
|---|---|---|---|---|
| default: 48 steps, fall gradient straight-through | 5 of 5 | 111 (111) | 1.85 (1.84 to 1.85) | 0.0 % |
| horizon 16 steps | 0 of 5 | none | 0.13 (0.13) | 100.0 % |
| horizon 8 steps | 0 of 5 | none | 0.13 (0.12 to 0.13) | 100.0 % |
| fall gradient: none | 5 of 5 | 63 (59 to 66) | 1.85 (1.84 to 1.85) | 0.0 % |
| fall flag: sigmoid value | 5 of 5 | 71 (59 to 117) | 1.84 (1.84 to 1.85) | 0.0 % |
| no angle penalty, straight-through | 5 of 5 | 62 (59 to 66) | 1.85 (1.84 to 1.85) | 0.0 % |
| no angle penalty, no fall gradient | 0 of 5 | none | 0.12 (0.12) | 100.0 % |
| no angle penalty, sigmoid value | 5 of 5 | 61 (59 to 66) | 1.84 (1.84 to 1.85) | 0.0 % |
| world model fit on 1 step | 5 of 5 | 109 (104 to 111) | 1.85 (1.85) | 0.0 % |
| 3 updates, each from the new policy | 5 of 5 | 86 (85 to 91) | 1.85 (1.85 to 1.86) | 0.0 % |
| 3 updates from one old policy | 5 of 5 | 129 (117 to 136) | 1.84 (1.84) | 0.0 % |
| Hand controller of `toy_task.py`, no learning | reference | none | 1.80 | 0.0 % |
<!-- /report:toy_learning -->

- Without a dense angle penalty, the fall gradient decides all. With it, 5 of 5 seeds pass. Without it, 0 of 5.
- With the dense penalty, the policy learns without a fall gradient too. The penalty already has a slope toward "upright".
- The straight-through flag and the plain sigmoid are equal here (62 and 61 thousand steps without the penalty).
- The default has both the penalty and the straight-through flag. It is the slowest of the variants that pass with 2 updates.
- A fall counts little in the gradient. After the first fall, each later weight $`c_t`$ is 0, so the slope sees only one step of lost reward.

**Teach back.**

1. Why does upstream not use the sigmoid for the value too?
   Answer: with the exact value, the return equals the return of the task (paper II-C). A sigmoid value counts a robot near the ground as partly alive.
2. Why does the row "no angle penalty, no fall gradient" fail?
   Answer: no term of the score has a slope toward "do not fall". The tracking term alone lets the pole drop.

**Gap check.**

- The paper gives no run that compares the three forms. Our small task finds no gain of the exact value. The robot task can differ.
- All 5 default seeds pass at the same checkpoint. A checkpoint exists only each 25 iterations, so the range "111 to 111" is the grid, not the true spread.

## 9. Stage 4: the loop and more learners

One iteration has three parts (upstream `xsoma/train.py` 4-12; ours: `train`).

1. Collect: each robot takes one step. Each second robot adds noise to its action.
2. Fit the world model: 3 gradient steps on recorded windows.
3. Update the policy: 2 gradient steps, each from 48 imagined steps of new start states.

The policy learns twice for each simulated step. That is why XSoma needs few simulator steps.

**Analogy (ours).** A pilot flies one real hour and then repeats it many times in a flight simulator.
The simulator hours are cheap. The real hour only keeps the simulator honest.

On one GPU the three parts run one after another. On more GPUs they can run at the same time (paper, equation 2).

```math
T_1 = \textcolor{#168874}{T_c} + \textcolor{#7d6cc4}{T_w} + \textcolor{#3078db}{T_p},\qquad T_{\text{split}} \approx \max(\textcolor{#168874}{T_c},\; \textcolor{#7d6cc4}{T_w},\; \textcolor{#3078db}{T_p})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{T_c} &\quad \textcolor{#168874}{\textbf{collection time}\text{: one simulator step of all robots}}
\\ \textcolor{#7d6cc4}{T_w} &\quad \textcolor{#7d6cc4}{\textbf{model time}\text{: the world-model updates}}
\\ \textcolor{#3078db}{T_p} &\quad \textcolor{#3078db}{\textbf{policy time}\text{: the policy updates}}
\end{aligned}
```

In XSoma the two policy updates take about 70 % of an iteration (paper II-B).
A smaller batch does not help. An update with a third of the rollouts still takes 29 ms of 40 ms (`xsoma/multi_gpu.py` 15-16).
So each learner GPU computes one full gradient. All learners start from the same policy at the same time.
Then each learner applies all gradients one after another (`xsoma/multi_gpu.py` 9-12).
The price: the second and third gradient come from a policy that is 1 and 2 steps old.

Our option `stale_learners` copies this rule on one CPU, to measure the price in simulator steps.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.xsoma.imagination --iterations 600 --pi_updates 3 --stale_learners 3
```

**Observe.** The last three rows of the table in section 8, and the upstream files.

<!-- report:toy_learners -->
| Updates for each iteration | Small task: thousand steps to target (ours) | Upstream: million steps to target | Upstream: iterations for each second |
|---|---|---|---|
| 2, each from the newest policy | 111 (111) | 4.8, on 1 GPU | 6.8 |
| 3, each from the newest policy | 86 (85 to 91) | not run | not run |
| 3 from one old policy | 129 (117 to 136) | 4.6, on 4 GPUs | 23.3 |
<!-- /report:toy_learners -->

Sources: our rows from `results/toy_learning.json`; the upstream columns from `results/upstream_audit.json` (`table`, `layouts`).

- In the small task, stale gradients cost steps: 129 thousand against 86 thousand for the same number of fresh updates.
- In the upstream files they cost no steps: 4.6 million on 4 GPUs against 4.8 million on 1 GPU.
- The gain of 4 GPUs is time. One iteration is 3.4 times faster, and the steps to target stay the same.
- A possible reason: our small task has a learning rate of 1e-3 and upstream has 3e-4. A larger step makes an old gradient more wrong.

**Teach back.**

1. Why does upstream not split one batch over 3 GPUs?
   Answer: the update time is a chain of operations. It falls only from 40 ms to 29 ms with a third of the batch.
2. Why do the copies of the policy stay equal on all learners?
   Answer: each learner applies the same gradients in the same order. An upstream test compares them bit by bit.

**Gap check.**

- Our "3 stale updates" run on one CPU. They give no speed, only the price. The speed is in stage 5.
- Upstream reports that fewer updates for each step were slower and less stable (README 172). Its files hold no such runs.

## 10. Stage 5: the real runs

We ran the unchanged upstream training on one node with 4 GPUs: [`slurms/xsoma_repro.sh`](../../slurms/xsoma_repro.sh).
The script has three phases.

1. The layout AL on all 4 GPUs.
2. Four 1-GPU runs at the same time, one for each GPU.
3. The upstream checks and speed tests.

The upstream evaluator scores each checkpoint. [`repro.py`](repro.py) applies the upstream pass rule with the functions of [`audit.py`](audit.py).

**Do.**

```bash
tools/submit.sh slurms/xsoma_repro.sh
```

**Observe.** [`results/repro_gpu.json`](results/repro_gpu.json).

<!-- report:repro -->
| Source | GPU | Runs | Training (min) | Time to target (min): mean (range) | Iterations/s | Env steps to target | Velocity error at the end (m/s) | Falls at the end |
|---|---|---|---|---|---|---|---|---|
| Ours: XSoma, 4 GPUs | A100-PCIE-40GB | 2 | 4 | 1.08 (1.07 to 1.08) | 15.9 | 4.4 M | 0.36 | 1.1 % |
| Upstream: XSoma, 4 GPUs | H100 | 8 | 15 | 0.77 (0.77) | 23.3 | 4.6 M | 0.31 | 0.4 % |
| Ours: XSoma, 1 GPU | A100-PCIE-40GB | 4 | 15 | 3.61 (3.59 to 3.62) | 4.8 | 4.8 M | 0.35 | 0.6 % |
| Upstream: XSoma, 1 GPU | H100 | 5 | 15 | 2.50 (2.30 to 2.64) | 6.8 | 4.8 M | 0.33 | 0.4 % |
<!-- /report:repro -->

Measured on 2026-12-08. All jobs ran on host `node-037b`: 4 GPUs of the type A100-PCIE-40GB, driver 595.91.07.
Job 26171356 trained the six runs and ran the checks. Job 26171455 evaluated each checkpoint in new processes.

How we measured:

- Options: the upstream defaults, with `--layout AL --minutes 4` for 4 GPUs and `--minutes 15` for 1 GPU.
- The four 1-GPU runs shared the node, one run for each GPU. The upstream 1-GPU runs shared a node too (README 94-95).
- Clock: training time without start-up and compilation, as upstream counts it (README 86-88).
- Evaluation: the upstream evaluator with 2048 robots, one 20 s episode and the mean action (README 81-83).
- The GPUs have 40 GB. So the script gives JAX 60 % of the memory and not its default.

What the table shows:

- Each run passes the upstream target. 4 GPUs: 2 of 2 runs. 1 GPU: 4 of 4 runs.
- Our clock times are longer. 4 GPUs: 1.08 min against 0.77 min. 1 GPU: 3.61 min against 2.50 min.
  The A100 makes fewer iterations for each second: 15.9 against 23.3, and 4.8 against 6.8.
- The environment steps to target agree: 4.4 million against 4.6 million, and 4.8 million against 4.8 million.
  Steps do not depend on the speed of a GPU. So the learning repeats, and the clock follows the hardware.
- After 15 minutes on 1 GPU, our velocity error is 0.35 m/s. 0.6 % of the robots fall. Upstream: 0.33 m/s and 0.4 %.
- Our 4-GPU runs stop after 4 minutes. Their last row is not an end result. Do not compare it with a 15-minute number.
- Our grid on 1 GPU is 21 seconds, not 15. A checkpoint comes only at a log line, each 50 iterations (`xsoma/train.py` 485).
  The checkpoint before the pass is at 3.24 min. So the first pass on 1 GPU lies between 3.24 and 3.61 min.
  On 4 GPUs it lies between 0.81 and 1.08 min.

Phase C ran the upstream speed tests and checks on one GPU.

<!-- report:repro_speed -->
| Quantity | Upstream tool and statement | Upstream, H100 | Ours, A100-PCIE-40GB |
|---|---|---|---|
| Simulator: robot steps for each second, 4096 robots | `tools/bench_sim.py`, README 154 | 250,000 | 170,000 |
| Imagination against the simulator | `tools/bench_imagination.py`, README 155-156 | about 65 times | 57.3 times |
| Policy update with backward pass against the simulator | `tools/bench_imagination.py`, README 157 | about 15 times | 12.9 times |
| Imagined reward against simulator reward: largest error | `tools/check_heads.py` | no number stated | 0.00e+00 |
| Imagined observation against simulator observation: largest error | `tools/check_heads.py` | no number stated | 9.54e-07 |
| Steps on which the two fall rules agree | `tools/check_heads.py` | no number stated | 0.9920 |
<!-- /report:repro_speed -->

- The A100 is slower than the H100 in each speed test. The order stays: imagination is much cheaper than the simulator.
- The imagined reward equals the simulator reward on real steps. The "exact reward" of stage 1 rests on this check.

On 40 GB GPUs, the upstream evaluation inside the training process stops after 9 checkpoints: "Warp CUDA error 2: out of memory".
Each training was complete at that time, and each checkpoint was on disk. So the six training commands have exit code 1 in the results file.
Evaluate in a new process: job 26171455 evaluated all 201 checkpoints of the six runs with no error.

![Our GPU runs: tracking score and velocity error against training minutes](figures/repro_curves.png)

**Teach back.**

1. Why is our time not a test of the upstream time?
   Answer: the GPU is another model. Only the same hardware can confirm a time.
2. What do our runs confirm then?
   Answer: a fresh clone with pinned packages trains a policy that passes the same target.

**Gap check.**

- The baselines FastSAC and PPO need a Holosoma installation. So each speedup in this lesson comes from the upstream files.
- A ratio of our time to the upstream FastSAC time mixes two machines. The results file holds it with that warning, and no table shows it.

## 11. How this repository proves its claims, and how we copy that

A claim is only as good as the path from the claim back to a file that anyone can check.
Upstream makes that path short for each number. This section lists its devices, then tests them, then lists what we take.

### 11.1 The devices

| Claim | Kind of evidence | Where upstream | Can we repeat it? |
|---|---|---|---|
| Time to target of each method | One folder for each run, and one script that prints the table | `results/<method>/seed*/`, `tools/make_figures.py` | Yes, on a CPU. A test compares each row. |
| Not one lucky run | 4 to 8 seeds for each method; mean, range and count in the table | README 45-50 | Yes, from the files |
| A fair baseline | The baseline runs unchanged from a pinned commit, with a runner script | `tools/run_holosoma.sh`, README 77-80 | Needs Holosoma |
| The same exam for all | One evaluator after training: 2048 robots, one episode, no noise | `xsoma/evaluate.py` 33-61 | Yes. Our runs use it. |
| A target that the authors did not choose | The limits come from the nightly test of the baseline | README 54-55 | Yes: 2 numbers in `make_figures.py` 38 |
| A pass is not a lucky checkpoint | The target must hold for 3 checkpoints in a row | `make_figures.py` 41 | Yes |
| The task equals the reference task | Recorded states of the reference, compared term by term | `tests/test_task_holosoma.py`, `tests/data/` | Yes, on a CPU: "all checks passed" |
| The task follows a written specification | 772 lines that cite the reference source; the code cites the paragraphs | `docs/holosoma_task.md` | Read only |
| The imagined reward equals the simulator reward | A GPU check | `tools/check_heads.py` | Yes, on a GPU: section 13 |
| The learners stay equal | 4 emulated devices on a CPU, compared bit by bit | `tests/test_multi_gpu.py` | Yes, on a CPU: "all multi-GPU checks pass" |
| The clock is fair | Two clocks in each log record; the README states the rule | README 86-88 | Yes, from the files |
| What comes after the figure ends | Longer runs of the baselines | `results/fast_sac_full`, `results/ppo_full` | Yes, from the files |
| What did not work | A list of failed ideas | README 166-180 | No files for them |
| What differs from the reference | A list of caveats | README 241-256 | Read only |
| The same software later | Pinned versions with the CUDA libraries; checksums of the meshes | `requirements.txt`, `tools/mesh_sha256.txt` | Yes: the environment builds |

### 11.2 Test of the first device: do the numbers follow from the files?

[`audit.py`](audit.py) reads the upstream files with its own code. It does not call the upstream script.
A test then compares the two results (`test_audit_matches_the_upstream_figure_script`).

<!-- report:claims -->
| Statement of the upstream README | Where | Stated | From the files | Agrees |
|---|---|---|---|---|
| 4 GPUs: time to target 0.77 min, every run | README line 45 | 0.77 | 0.767 | yes |
| 4 GPUs: speedup 12.3 over FastSAC | README line 45 | 12.3 | 12.301 | yes |
| 1 GPU: time to target 2.50 min | README line 48 | 2.50 | 2.503 | yes |
| 1 GPU: speedup 3.8 over FastSAC | README line 48 | 3.8 | 3.772 | yes |
| FastSAC: time to target 9.44 min | README line 49 | 9.44 | 9.441 | yes |
| 4 GPUs: 3.4 times as many iterations per second as 1 GPU | README line 57 | 3.4 | 3.427 | yes |
| 1 GPU: velocity error after 15 min, m/s | README line 48 | 0.33 | 0.331 | yes |
| FastSAC: velocity error after 15 min, m/s | README line 49 | 0.49 | 0.487 | yes |
| 1 GPU error is a third lower than FastSAC: 1 - ratio | README line 59 | 1/3 | 0.321 | yes |
| FastSAC after its 50 min schedule: velocity error, m/s | README line 60 | 0.47 | 0.470 | yes |
| XSoma 1 GPU: million env steps to target | README lines 48 and 62 | 5 | 4.801 | yes |
| FastSAC: million env steps to target | README lines 49 and 62 | 40 | 39.680 | yes |
| PPO: runs that pass within 60 min | README line 50 | 0 | 0.000 | yes |
| PPO: falls after 15 min, percent | README line 50 | 25.5 | 25.549 | yes |
| FastSAC long runs that pass | results/fast_sac_full | 4 | 4.000 | yes |
| FastSAC: falls after 15 min, percent | README lines 49 and 253 | 0.4 | 0.354 | yes |
| XSoma 1 GPU: falls after 15 min, percent, in the table | README line 48 | 0.4 | 0.430 | yes |
| XSoma: falls after 15 min, percent, in the caveat sentence | README line 253 | 0.5 | 0.430 | NO |
<!-- /report:claims -->

Each row of the upstream table is a line that its script prints from the files. A test checks this for the 6 rows.
The one number that differs is in a sentence, not in the table. A person typed it, and it is older than the files.
This is the argument for device 1: a script cannot forget to update a number.

### 11.3 What the files leave open

The files prove the table. They cannot prove more than they hold. Two limits follow from the way upstream saved the runs.

The first limit is the grid of the checkpoints. Upstream saves a policy about each 15 seconds (README 89-91).
So a pass time of 0.77 minutes means: the third checkpoint passed, and the second did not.

<!-- report:firmness -->
| Method | Runs | Time to target (min) | Seconds between checkpoints | Passing checkpoint number | Speedup over FastSAC | Range that the checkpoint interval leaves open | 95 % interval over new draws of the runs |
|---|---|---|---|---|---|---|---|
| XSoma, 4 GPUs | 8 | 0.77 | 15 | 3 | 12.3 | 12.0 to 18.3 | 11.8 to 12.9 |
| XSoma, 3 GPUs | 4 | 1.02 | 16 | 3, 4 | 9.2 | 9.0 to 12.7 | 8.3 to 10.6 |
| XSoma, 2 GPUs | 4 | 1.38 | 16 | 5 | 6.8 | 6.6 to 8.5 | 6.5 to 7.2 |
| XSoma, 1 GPU | 5 | 2.50 | 14 | 9, 10, 11 | 3.8 | 3.7 to 4.2 | 3.5 to 4.0 |
<!-- /report:firmness -->

One detail of this grid differs between the text and the files. README 89 names `--ckpt_minutes 0.25` for XSoma.
The option files of the five 1-GPU runs hold 0.217 ([`results/upstream_audit.json`](results/upstream_audit.json), key `checkpoint_options`).
Upstream writes a checkpoint only at a log line, each 50 iterations (`xsoma/train.py` 485). So the two values give the same grid on its GPUs.

The second limit is the height of the target. The next table moves both limits and changes the count of checkpoints in a row.

<!-- report:sensitivity -->
| Both thresholds times | Checkpoints in a row | FastSAC (min) | 4 GPUs (min) | Speedup, 4 GPUs | 1 GPU (min) | Speedup, 1 GPU |
|---|---|---|---|---|---|---|
| 0.9 | 1 | 4.19 | 0.77 | 5.5 | 2.35 | 1.8 |
| 0.9 | 2 | 4.31 | 0.77 | 5.6 | 2.35 | 1.8 |
| 0.9 | 3 | 4.61 | 0.77 | 6.0 | 2.35 | 2.0 |
| 0.9 | 5 | 4.61 | 0.77 | 6.0 | 2.35 | 2.0 |
| 1.0 | 1 | 8.86 | 0.77 | 11.5 | 2.50 | 3.5 |
| 1.0 | 2 | 9.20 | 0.77 | 12.0 | 2.50 | 3.7 |
| 1.0 | 3 | 9.44 | 0.77 | 12.3 | 2.50 | 3.8 |
| 1.0 | 5 | 9.59 | 0.77 | 12.5 | 2.50 | 3.8 |
| 1.1 | 1 | no pass | 0.89 | none | 2.75 | none |
| 1.1 | 2 | no pass | 0.89 | none | 2.75 | none |
| 1.1 | 3 | no pass | 0.89 | none | 2.75 | none |
| 1.1 | 5 | no pass | 0.89 | none | 2.75 | none |
<!-- /report:sensitivity -->

- The count of checkpoints changes the speedup little: 11.5 to 12.5.
- The height of the target changes it much: 6.0 with limits 10 % lower. With limits 10 % higher, FastSAC does not pass in its 15-minute runs.
- So the number 12.3 belongs to this target. Upstream did not choose the target, and that is why the number is fair.
- Upstream states the grid in its README. It does not give the two tables above.

### 11.4 Checklist

Use this list before you state a result.

1. One folder for each run in the repository: options, log, evaluation records.
2. One script makes each table and each figure from these folders. No person types a number.
3. A test compares the document with the output of the script.
4. Seeds for each method. The table gives the mean, the range and the count.
5. The baseline runs unchanged from a pinned commit. Its runner script is in the repository.
6. One evaluator for all methods, after training, with fixed episodes and no exploration noise.
7. The target comes from a third party. State how the result changes when the target moves.
8. The pass rule must hold for more than one checkpoint. State the grid of the checkpoints.
9. A section "how we measured": hardware, shared or not, what the clock excludes.
10. A test against recorded data of the reference, when the work copies a reference.
11. A list of what did not work, and a list of what is different or not tested.
12. Pinned versions, checksums of outside files, and the license of each part.

### 11.5 What this directory copies

| Device | Here |
|---|---|
| Run files in the repository | `results/toy_learning.json` holds each checkpoint of each of the 55 runs |
| One script for the tables | [`report.py`](report.py) writes each measured table of this file |
| A test of the document | `test_readme_tables_are_the_output_of_the_report_script` |
| Seeds | 5 seeds for each of the 11 variants; each table cell gives the range |
| One evaluator | `toy_task.evaluate` for each checkpoint of each variant |
| A target from outside | The pass limit is below the score of a hand-written controller. A test checks that this controller passes. |
| A pass rule over 3 checkpoints | `experiments.HELD` |
| The document states the grid | 25 iterations between checkpoints; section 8 names the effect |
| What did not work | Sections 7 and 8, and section 14 |
| Reference as oracle | 7 tests use upstream constants, functions and files |

## 12. API/Interface

### Command lines

| Command | Purpose | Main options |
|---|---|---|
| `python -m integrations.xsoma.imagination` | Train one policy of the small task and score its checkpoints | `--seed`, and each field of `Config`, for example `--horizon 16` |
| `python -m integrations.xsoma.experiments WHAT` | `all`, `learning`, `gradient`, `world_model` or `figures` | `--workers N`, `--out DIR`, `--figures DIR`, `--quick` |
| `python -m integrations.xsoma.audit` | Recompute the upstream numbers | `--results DIR`, `--out FILE` |
| `python -m integrations.xsoma.repro collect RUN` | Summarize the GPU runs of one run folder | `--out FILE` |
| `python -m integrations.xsoma.repro figure` | Draw `figures/repro_curves.png` | `--src FILE` |
| `python -m integrations.xsoma.report` | Print the measured tables | `--write` puts them into this file |

### Functions

| Function | Input | Output |
|---|---|---|
| `toy_task.ToySim(n, seed)` | Number of carts, seed | Simulator with `step(action)` and `observe()` |
| `toy_task.evaluate(act, n, seed)` | A function from observations to actions | `tracking`, `success`, `err_v`, `len` |
| `imagination.train(cfg, seed)` | `Config`, seed | Checkpoints, the learner, the buffer |
| `imagination.imagine(pi, dynamics, start, noise, cfg)` | Policy, a step function, start states | Return of each rollout and its parts |
| `imagination.pathwise_gradient(...)` | The same, with action noise | Gradient through the dynamics |
| `imagination.score_function_gradient(...)` | The same | Gradient estimate without a derivative of the dynamics |
| `audit.table(root)` | A results folder with the upstream layout | The numbers of each table row, for each run |
| `audit.interval_bounds`, `bootstrap_speedup`, `sensitivity` | The table or the run times | The ranges of section 11.3 |

### Files

| File | Content | Written by |
|---|---|---|
| `results/upstream_audit.json` | Upstream table, stated numbers, ranges, other pass rules | `audit.py` |
| `results/toy_learning.json` | 55 runs: each checkpoint, and the summary of each variant | `experiments.py`, Slurm job 26171488 |
| `results/toy_gradient.json` | Agreement of the three gradient estimates | The same job |
| `results/toy_world_model.json` | Open-loop error of the two window lengths | The same job |
| `results/repro_gpu.json` | Our GPU runs of the upstream code, beside the upstream numbers | `repro.py` |
| `figures/toy_*.png`, `figures/repro_curves.png` | Figures of the results files | `experiments.py figures`, `repro.py figure` |

## 13. Verification

Measured on 2026-12-08.

| Check | Command | Result |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q integrations/xsoma/tests` | `31 passed`. Without the submodule: `24 passed, 7 skipped`. |
| Audit of the upstream numbers | `pixi run --frozen -e pora python -m integrations.xsoma.audit` | 17 of 18 statements agree: [`results/upstream_audit.json`](results/upstream_audit.json) |
| Experiments of the small task | `tools/submit.sh slurms/xsoma_lesson.sh` | Job 26171488 completed in 8 min 29 s. It ran 55 trainings and 2 comparisons with 56 workers on 40 CPU cores (host `node-48fa`). |
| Upstream training on GPUs | `tools/submit.sh slurms/xsoma_repro.sh` | Job 26171356 completed in 42 min 18 s on 4 GPUs of the type A100-PCIE-40GB (host `node-037b`). The 6 trainings ran to the end. Their evaluation in the same process ran out of GPU memory (section 10). The 4 tools of phase C have exit code 0. |
| Evaluation of each checkpoint | `tools/submit.sh --export=ALL,EVAL_ONLY=<run folder> slurms/xsoma_repro.sh` | Job 26171455 completed in 17 min 22 s: 6 runs, 201 checkpoints, exit code 0 for each run. Job 26171582 then found each run complete. |
| Upstream checks on a GPU | Phase C of the same script | `check_heads.py`: reward error 0, observation error 9.5e-07. `check_sim.py`: exit code 0. The lines are in [`results/repro_gpu.json`](results/repro_gpu.json), key `tools`. |
| Upstream CPU tests | `python tests/test_task_holosoma.py`, `python tests/test_scene.py`, `python tests/test_multi_gpu.py` in `third_party/xsoma` with the uv environment | All three pass, in a run by hand outside a Slurm job. |
| Text rules | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py integrations/xsoma/README.md` | exit 0 |
| Formula cards | `python3 tools/formula_check.py check integrations/xsoma/README.md` | 0 errors |
| Public export | `pixi run --frozen -e pora python tools/public_export.py check integrations/xsoma slurms/xsoma_repro.sh slurms/xsoma_lesson.sh` | 0 findings |

What the tests compare with:

| Our code | Independent computation | Tests |
|---|---|---|
| `toy_task.accelerations`, `physics` | Lagrange equations by automatic differentiation; the energy without force | 2 |
| `toy_task.scale_context`, `hand_controller`, `reward` | The inverse function; the pass limit; the NumPy reward against the JAX reward | 3 |
| `drift_weight` | The exact motion with a constant acceleration; the upstream constant `nets.DRIFT_W` | 2 |
| `wm_targets`, `wm_integrate` | Each is the inverse of the other | 1 |
| `norm_update`, `clip_by_global_norm`, `adam_step` | NumPy; upstream `nets.rn_update` and `optim.clip_by_global_norm`; optax | 3 |
| `Buffer` | A hand case with an episode end in the window | 1 |
| `discounted_return`, `fall_flag` | A plain loop; the exact value and the derivative of the sigmoid | 2 |
| `pathwise_gradient` | Central differences with 64-bit numbers | 1 |
| `score_function_gradient` | The pathwise gradient; a zero gradient through the states | 2 |
| `train` | The step count of the buffer and of the optimizer | 1 |
| `Config`, the reward weights | The defaults in upstream `xsoma/train.py` and `xsoma/task.py` | 1 |
| `audit.first_held`, `time_to_target`, the clock rules, the bounds | Hand cases | 4 |
| `audit.table`, `audit.claims` | Upstream `tools/make_figures.py`; the upstream README; the committed file | 4 |
| Results files and this file | No machine path; the pass rule computed again; the tables of `report.py` | 4 |

## 14. Scope and limits

| Item | State | Reason |
|---|---|---|
| The baselines FastSAC and PPO | Upstream files | They need a Holosoma installation. The lesson compares with the upstream files of these runs. |
| A speedup on our GPUs | Requirement | It needs a baseline on the same GPUs. |
| `slurms/xsoma_repro.sh` | Two forms | Job 26171356 trained with the first form of the script. Job 26171455 evaluated with the last form, whose training sets `--eval_n 0`. |
| The layouts with 2 and 3 GPUs | Upstream files | Our job ran 4 GPUs and 1 GPU. Section 11.3 lists the upstream runs with 2 and 3 GPUs. |
| The real robot | Paper scope | The paper "only trained and evaluated the policies in simulation" (paper IV). |
| Evaluation inside the training process | Out of memory on 40 GB GPUs | The process stopped after 9 checkpoints with "Warp CUDA error 2: out of memory". New processes then did the evaluation. |
| `tools/stress_sim.py`, `tools/rollout.py`, `tools/render_gif.py` | Outside the lesson | No claim of this lesson needs them. The robot meshes are not in the repository. |
| A model-free learner on the small task | Left out on purpose | A baseline that we write and tune is not a fair one (checklist, item 5). The gradient test of stage 1 compares the estimates directly. |
| The 8-step world-model fit | No gain in the small task | Section 7. The small task can be too simple for it. |
| The exact fall value against the sigmoid | No gain in the small task | Section 8 |
| The default variant | Slowest of the variants that pass with 2 updates | Section 8 |

These points are outside the tests.

- The gradient through contacts. The cart has none.
- The Muon optimizer, the two update gates, the penalty curriculum and the action delay of upstream. The small task has none of them.
- The speed of the small task. All its results are in environment steps, because the CPU time depends on the machine.
- More than one seed of the `gradient` experiment. It uses seed 0 and two moments of one training.
