# Lesson: Flow Matching, from Noise to Robot Actions (`fundamentals/flow_matching/`)

Source: S. Yun, "Flow matching: from noise to robot actions", study notes, September 2026.
Address: <https://www.devsangho.com/posts/research/flow-matching>. We read it on 2026-12-08.
Section numbers in this lesson are the section numbers of that post.
Digest of the post: `third_party/_digests/flow-matching-devsangho.md` (private notes, not in git).

## 1. Overview

### 1.1 One-page summary

A robot policy such as pi0 does not compute its action in one pass.
It starts with random numbers. Then it moves them a small distance, ten times.
A network gives the direction and the speed of each move: a velocity.
Flow matching is the method that trains this network (section 0).

The training is simple. Take one noise point and one data point.
Draw the straight line between them. Tell the network the velocity of that line.
Many lines pass the same place with different velocities.
So the network learns their average. This average is the main idea of the lesson.

**Analogy (ours).** A crowd leaves the center of a square for eight exits.
Each person walks a straight line to one exit.
You stand at one place and watch the people who pass you.
You write down their average direction and speed on the ground.
Do this at each place and each minute. The marks on the ground are the velocity field.
A new person who follows only the marks reaches an exit.
This person does not walk a straight line: the marks change along the way.

![Noise points follow the average field into eight clusters](figures/00_flow.gif)

The lesson has seven stages. Each stage has code, tests and one measured result.

| Stage | Idea | File | Post |
|---|---|---|---|
| 1. Line | One straight line from a noise point to a data point. Its velocity is constant. | [`paths.py`](paths.py) | Sections 0, 4 |
| 2. Average field | Many lines pass one place. Their average velocity is the field. | [`fields.py`](fields.py) | Section 4 |
| 3. Training | A network learns the field by regression. The loss does not go to zero. | [`train.py`](train.py) | Section 4 |
| 4. Sampling | Euler steps along the field. One step gives the data mean. | [`fields.py`](fields.py) | Sections 3, 5 (part 2) |
| 5. Targets | Velocity, end point and noise are three views of one prediction. | [`paths.py`](paths.py) | Section 5 (part 1) |
| 6. Guidance | Change the velocity at sampling time: for a condition, for a constraint. | [`guidance.py`](guidance.py) | Section 5 (part 3) |
| 7. Robot | An action chunk of 50 waypoints. Diffusion against flow matching. The cache. | [`action_chunk.py`](action_chunk.py), [`kv_cache.py`](kv_cache.py) | Sections 1, 2, 6 |

Measured on 2026-12-08 on one CPU node. Each number is in [`figures/flow_matching_results.json`](figures/flow_matching_results.json).

| Question | Answer |
|---|---|
| Pairs of training lines that cross in the drawing, of 28,680 pairs | 7,222 |
| Pairs of field trajectories at the same place and time, until `t = 0.99` | 0 (training lines: 59) |
| Training loss of the exact field | 4.729, not 0 |
| The same loss for the trained network | 4.841. Its error against the exact field is 0.114. |
| One Euler step: largest distance of a sample to the data mean | 1.8e-14 |
| Samples within 3 standard deviations of a cluster: 2, 4, 10 steps | 22.7 %, 88.9 %, 98.2 % |
| Samples that equal a training point, exact field: 10, 200, 1,000 steps | 0.05 %, 85.4 %, 98.4 % |
| The same for the network, 50 steps | 0 % |
| Constraint guidance with strength 2: samples in the forbidden disc | 13.0 %, as without guidance |
| Detour of one waypoint: diffusion with 50 calls, flow matching with 10 calls | 13.95 and 1.00 |
| Cache of the observation: largest difference to the full computation | 1.8e-15 with the block mask, 2.39 with a full mask |

### 1.2 Quick reference

| Component | What it does | Code | Post |
|---|---|---|---|
| Toy data | 8 clusters on a circle, radius 2.6, standard deviation 0.18 | [`paths.py:18`](paths.py) `ring` | Figure 2 |
| Path | The point between noise and data at time `t`, for two schedules | [`paths.py:45`](paths.py) `interpolate` | Sections 4, 6 |
| Line velocity | The velocity of one line: `x1 - x0` | [`paths.py:51`](paths.py) `conditional_velocity` | Section 4 |
| Target conversions | Velocity to end point, to noise, to score, and back | [`paths.py:64`](paths.py) to [`:89`](paths.py) | Section 5 (part 1) |
| Time density of pi0 | Density, distribution function, sampler | [`paths.py:99`](paths.py), [`:106`](paths.py), [`:112`](paths.py) | Section 4, figure 3 |
| Time convention | Turns our time and velocity into the form of openpi | [`paths.py:117`](paths.py), [`:122`](paths.py) | Section 3 |
| Average velocity | The exact field for a mixture of Gaussians | [`fields.py:52`](fields.py) `mixture_velocity` | Ours, from section 4 |
| Exact field | The exact field for a finite data set | [`fields.py:62`](fields.py) `empirical_velocity` | Section 4 |
| Density | `log p_t(x)` for the mixture | [`fields.py:70`](fields.py) `mixture_log_density` | Section 0 |
| Euler sampler | Steps along a field from `t0` to `t1` | [`fields.py:83`](fields.py) `euler` | Section 3 |
| Measures | Distance to a set, energy distance, detour, determinant of the flow map | [`fields.py:100`](fields.py) to [`:123`](fields.py) | Ours |
| Network | Two hidden layers in NumPy, gradient by hand, Adam | [`train.py:38`](train.py), [`:47`](train.py), [`:76`](train.py) | Ours |
| Training batch | Points on straight lines and their targets | [`train.py:61`](train.py) `cfm_batch` | Section 4 |
| Condition guidance | Mixes two velocities with the weight `w` | [`guidance.py:12`](guidance.py) `classifier_free` | Section 5 (part 3) |
| Constraint guidance | Pushes the predicted end point out of a forbidden disc | [`guidance.py:43`](guidance.py) `constraint_guided` | Section 5 (part 3) |
| Diffusion sampler | 50 steps with a cosine schedule and an ideal predictor | [`action_chunk.py:35`](action_chunk.py) `ddpm_sample` | Figure 5 |
| Flow sampler | 10 Euler steps with an ideal predictor | [`action_chunk.py:51`](action_chunk.py) `flow_sample` | Figure 5 |
| Block mask and cache | A small transformer with a cache for the first tokens | [`kv_cache.py:12`](kv_cache.py), [`:48`](kv_cache.py), [`:61`](kv_cache.py) | Section 2 |
| Experiments | E1 to E9 with fixed seeds, result file, figures | [`experiments.py`](experiments.py) | Ours |
| Demo | Prints the numbers of one stage | [`demo.py`](demo.py) | Ours |

### 1.3 Source rule

The post states no license. The footer of its site says that Sangho Yun holds the copyright.
This folder holds no text, no figure and no code of the post.
We wrote each function from the equations of the post.
The toy data uses the same sizes as figure 2 of the post, so that you can compare.
Each fact names its section. "Ours" marks what the post does not say.
Section 17 lists what is from the post and what is ours.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| Noise point | A point with random Gaussian coordinates. Each sample starts as a noise point. |
| Data point | A point of the data: here one of 8 clusters, for a robot one action chunk. |
| Training point | One of the 240 data points that the training uses. |
| Line | The straight path of one pair: one noise point and one data point. |
| Line velocity | The velocity along one line. The post calls it the conditional velocity. |
| Average velocity | The mean of the line velocities at one place and time. The post calls it the marginal velocity. |
| Field | One velocity for each place and each time. |
| Exact field | The field with the smallest training loss for the 240 training points. A formula gives it. |
| Population field | The exact field for the eight Gaussian clusters themselves: endless data. |
| Network | The small neural network that learns the field. |
| Trajectory | The path of one sample that follows a field. |
| Euler step | Move for a short time with the velocity at the current place. |
| Detour | Length of a trajectory divided by the straight distance of its two ends. 1 is straight. |
| Equals a training point | The distance of a sample to a training point is below 1e-6. |
| Within 3 standard deviations | The distance of a sample to the nearest cluster center is below 0.54. |
| Energy distance | A distance between two sets of samples. Two sets of new data give 0.0013 to 0.0034. |
| Action chunk | The next 50 actions of the robot as one object. Each action is a waypoint. |
| Cache | Stored keys and values of the observation tokens. The action steps reuse them. |

### 2.2 Symbols

| Symbol | Meaning | Post |
|---|---|---|
| `x0`, `x1` | A noise point; a data point | Section 4 |
| `t`, `tau` | Time from 0 (noise) to 1 (data). The post writes `tau` for a robot. | Section 0 |
| `x_t` | The point of a line at time `t` | Section 4 |
| `u_t(x)` | The average velocity at the place `x` and the time `t` | Section 4 |
| `v`, `v_theta` | A predicted velocity; the network | Section 3 |
| `w_i` | The share of training point `i` among the lines that pass a place | Section 4 |
| `x1_hat`, `x0_hat` | The predicted end point; the predicted noise point | Section 5 (part 1) |
| `s(x, t)` | The score: the slope of the log density | Section 5 (part 1) |
| `N`, `dt` | Number of Euler steps; the step size `1 / N` | Section 3 |
| `A`, `H` | An action chunk; its length (50 for pi0) | Section 1 |
| `w`, `lam` | Weight of the condition guidance; strength of the constraint guidance | Section 5 (part 3) |
| `alpha_t`, `sigma_t` | Share of the data point and of the noise point in `x_t` | Section 6 |

### 2.3 Two time conventions

The paper and the code of pi0 count the time in opposite directions (section 3).
This repository has both forms. One wrong sign breaks a sampler.

| Item | This lesson, the post, the pi0 paper | The openpi code |
|---|---|---|
| Noise | `t = 0` | `t = 1` |
| Data (the action) | `t = 1` | `t = 0` |
| Point of the line | `x_t = (1 - t) x0 + t x1` | `x_t = t * noise + (1 - t) * actions` |
| Target velocity | `x1 - x0` | `noise - actions` |
| Sampling | From 0 up, `dt = +1/N` | From 1 down, `dt = -1/N` |
| In this repository | This folder; [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py) `FlowMatchingVLA` | [`interactive_math/learning/03_diffusion_flow.py`](../../interactive_math/learning/03_diffusion_flow.py); `third_party/openpi` |

Source of the right column: `third_party/openpi/src/openpi/models/pi0.py`, lines 197 to 200 and 228, commit `215abfb`.
The test `test_openpi_convention_gives_the_same_training_pair_and_the_same_samples` runs both forms.
Both forms give the same samples.

## 3. Core Architecture

```mermaid
flowchart LR
  P["paths.py<br/>line, line velocity,<br/>targets, time density"] --> F["fields.py<br/>average velocity,<br/>Euler sampler, measures"]
  P --> T["train.py<br/>network, regression loss"]
  F --> T
  F --> G["guidance.py<br/>condition, constraint"]
  P --> G
  A["action_chunk.py<br/>diffusion against<br/>flow matching"]
  K["kv_cache.py<br/>block mask, cache"]
  F --> E["experiments.py<br/>E1 to E9"]
  T --> E
  G --> E
  A --> E
  K --> E
  E --> R["figures/<br/>result file, 6 figures"]
  E --> D["demo.py<br/>numbers of one stage"]
  subgraph Repo["Related parts of this repository"]
    NB["interactive_math/learning/<br/>03_diffusion_flow.py<br/>1-D, numbers to drag"]
    VLA["vla/vla_lab/models.py<br/>FlowMatchingVLA<br/>the real action head"]
    OP["third_party/openpi<br/>the code of pi0"]
  end
  F -.same formulas.-> NB
  T -.same loss.-> VLA
  P -.time convention.-> OP
```

What the repository had before this lesson, and what this lesson adds:

| Repository part | What it holds | Link to this lesson |
|---|---|---|
| [`interactive_math/learning/03_diffusion_flow.py`](../../interactive_math/learning/03_diffusion_flow.py) | A 1-D notebook: you drag the numbers of the velocity, of one Euler step and of an obstacle. | The same formulas in one dimension, with the openpi time direction. Use it for the feel of each number. |
| [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py) `FlowMatchingVLA` | A real action head in PyTorch with the same loss and an Euler sampler | Stage 3 is this loss without a robot. Stage 7 is its sampler. |
| [`vla/tutorials/05_train_vla_flow_matching_vs_act.py`](../../vla/tutorials/05_train_vla_flow_matching_vs_act.py) | Trains that action head against ACT | The next step after this lesson |
| `third_party/openpi` | The code of pi0 | Section 2.3 and stage 7 name its lines. |
| [`integrations/openpi/`](../../integrations/openpi/README.md) | The real model opened up: the tokens, the mask, the 10 steps and the cache of one `pi05_libero` call | Read it after stage 7. |
| This folder | A 2-D picture of the average field, an exact field without a network, and a test for each statement | New |

No drag notebook comes with this lesson.
The notebook above has the same formulas with numbers to drag.
A second notebook would repeat it.

## 4. Prerequisites

| Need | Value |
|---|---|
| Environment | pixi environment `pora` of the repository |
| Packages of the lesson code | NumPy, SciPy, Matplotlib, Pillow. No GPU. No PyTorch. |
| Network | None |
| Lessons before this one | [`interactive_math/foundations/05_gaussians.py`](../../interactive_math/foundations/05_gaussians.py): mean, standard deviation, Gaussian |
| Math that you need | A weighted mean, a derivative, a vector in the plane |

## 5. Quickstart

Run each command from the repository root.

1. Run the demo. It prints the numbers of the seven stages (about 2 minutes).

   ```bash
   pixi run --frozen -e pora python -m fundamentals.flow_matching.demo
   ```

2. Run the 42 tests.

   ```bash
   pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider fundamentals/flow_matching
   ```

3. Run the experiments. They write the result file and six figures into `figures/`.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.flow_matching.experiments
   ```

Demo output of stage 1 and stage 7 on 2026-12-08:

```text
Stage 1  one line from the noise point [0.03 1.36] to the data point [ 2.62 -0.02]
         t = 0.00  point [0.034 1.36 ]  velocity [ 2.588 -1.384]
         t = 0.25  point [0.681 1.014]  velocity [ 2.588 -1.384]
         t = 0.50  point [1.328 0.668]  velocity [ 2.588 -1.384]
         t = 0.75  point [1.976 0.322]  velocity [ 2.588 -1.384]
         t = 1.00  point [ 2.623 -0.024]  velocity [ 2.588 -1.384]
         pi0 training times: 64.7 % below 0.5, 3.1 % above 0.9, largest 0.9989
Stage 7  chunk of 50 waypoints: diffusion 50 calls, detour 13.9; flow matching 10 calls, detour 1.000
         largest error of the result: diffusion 2.2e-16, flow matching 5.6e-17, flow matching with one step 4.4e-16
         cache of the observation: largest difference 1.8e-15 with the block mask, 2.39 with a full mask
         attention pairs for 10 steps: 1000 without the cache, 436 with the cache
```

## 6. Stage 1: one straight line

Take one noise point and one data point. Walk from the first to the second in one unit of time.
The walk is straight and its speed does not change.
The velocity is the difference of the two points.

**Analogy (ours).** You walk from your door to a shop in exactly one hour.
At each minute your direction and your speed are the same.
One arrow describes the whole walk: shop minus door.

**Equations.** The point at time `t` mixes the two ends. The slope of this mix is the velocity (section 4).

```math
\textcolor{#3078db}{x_t} = (1-\textcolor{#c05192}{t})\,\textcolor{#bd601c}{x_0} + \textcolor{#c05192}{t}\,\textcolor{#168874}{x_1}, \qquad \frac{d\,\textcolor{#3078db}{x_t}}{dt} = \textcolor{#168874}{x_1} - \textcolor{#bd601c}{x_0}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x_t} &\quad \textcolor{#3078db}{\textbf{point}\text{: where the walk is at time } t}
\\ \textcolor{#c05192}{t} &\quad \textcolor{#c05192}{\textbf{time}\text{: 0 is noise, 1 is data}}
\\ \textcolor{#bd601c}{x_0} &\quad \textcolor{#bd601c}{\textbf{noise point}\text{: the start of the line}}
\\ \textcolor{#168874}{x_1} &\quad \textcolor{#168874}{\textbf{data point}\text{: the end of the line}}
\end{aligned}
```

Drag the numbers in [`interactive_math/learning/03_diffusion_flow.py`](../../interactive_math/learning/03_diffusion_flow.py). That notebook counts the time in the other direction (section 2.3).

The training of pi0 does not draw each time equally often. It prefers the noisy times (section 4, figure 3).

```math
p(\textcolor{#c05192}{\tau}) = \textcolor{#7d6cc4}{\frac{3}{2s}}\,\sqrt{1 - \frac{\textcolor{#c05192}{\tau}}{\textcolor{#7d6cc4}{s}}}, \qquad 0 \le \tau \le s = 0.999
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\tau} &\quad \textcolor{#c05192}{\textbf{time}\text{: 0 is noise, 1 is the action}}
\\ \textcolor{#7d6cc4}{\tfrac{3}{2s}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: keeps the area at 1}}
\\ \textcolor{#7d6cc4}{s} &\quad \textcolor{#7d6cc4}{\textbf{largest time}\text{: the training draws no later time}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 1
```

**Observe.** The velocity is the same at each of the five times (section 5 shows the output).
Experiment E7 drew 200,000 training times with the density of pi0:

| Measure | pi0 density | Uniform density |
|---|---:|---:|
| Area under the density | 1.000 | 1 |
| Density at `tau = 0` | 1.502 | 1 |
| Share of the times below 0.5 | 64.7 % | 50 % |
| Share of the times above 0.9 | 3.1 % | 10 % |
| Largest time of 200,000 | 0.9989 | - |

With 10 Euler steps, the sampler asks the network at the times 0, 0.1, ..., 0.9.
So it never uses the times above 0.9. They are 3.1 % of the training.

**Teach back.**

| Question | Answer |
|---|---|
| The line goes from (0, 0) to (2, 4). What is its velocity at `t = 0.9`? | (2, 4). The velocity of one line does not depend on the time. |
| You know `x_t`, `t` and the data point. How do you get the velocity? | `(x1 - x_t) / (1 - t)`. Test `test_the_velocity_of_the_straight_line_is_constant_and_points_at_the_data`. |
| Why does pi0 draw noisy times more often? | The post says: the first rough direction is harder to learn than the last small change (section 4). |
| Does openpi use the same density? | Yes. Its sampler is ours with the time turned around. Test `test_pi0_time_sampler_is_the_openpi_sampler_with_the_time_turned_around`. |

**Gap check.**

| Gap | Fact |
|---|---|
| One line is not a sampler | At sampling time you do not know the data point. So you cannot use the line velocity. Stage 2 solves this. |
| Straight is one choice | Other schedules give curved lines. Stage 7 uses one of them. |
| Division by `1 - t` | The formula `(x1 - x_t) / (1 - t)` has no value at `t = 1`. The sampler never asks for it (section 3). |

## 7. Stage 2: the average velocity field

Many lines pass the same place at the same time. They come from different pairs.
Their velocities are different. One place can have one velocity only.
The field takes the average of the line velocities at each place and time (section 4).

**Analogy (ours).** Go back to the square. At your place, people walk to different exits.
The mark on the ground is the average of their velocities.
Near the center, the exits pull in all directions and the mark is short.
Close to one exit, almost all people go there and the mark points at it.

**Equations.** The average is a conditional mean: the mean over the pairs that pass the place `x`.
For a finite data set the post gives the exact value (section 4).
Each training point gets a share. The field points at the weighted mean of the training points.

```math
\textcolor{#3078db}{u_t(x)} = \mathbb{E}\big[x_1 - x_0 \mid x_t = x\big] = \frac{\sum_i \textcolor{#c05192}{w_i}\,\textcolor{#168874}{x^{(i)}} - x}{\textcolor{#bd601c}{1-t}}, \qquad \textcolor{#c05192}{w_i} \propto \exp\!\Big(-\frac{\lVert x - t\,\textcolor{#168874}{x^{(i)}}\rVert^2}{2\,(\textcolor{#bd601c}{1-t})^2}\Big)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{u_t(x)} &\quad \textcolor{#3078db}{\textbf{average velocity}\text{: the mark on the ground}}
\\ \textcolor{#c05192}{w_i} &\quad \textcolor{#c05192}{\textbf{share}\text{: how likely the line ends at point } i}
\\ \textcolor{#168874}{x^{(i)}} &\quad \textcolor{#168874}{\textbf{training point}\text{: one of the 240 data points}}
\\ \textcolor{#bd601c}{1-t} &\quad \textcolor{#bd601c}{\textbf{noise level}\text{: how much noise is left}}
\end{aligned}
```

The average field is the right field. It moves the whole cloud of points as the lines do.
The post proves this with the continuity equation (section 0, and theorem 1 in section 4).
The equation says: probability does not appear or vanish. It only moves with the velocity.

```math
\frac{\partial\,\textcolor{#c05192}{p_t(x)}}{\partial t} + \nabla \cdot \big(\textcolor{#c05192}{p_t(x)}\,\textcolor{#3078db}{u_t(x)}\big) = 0
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{p_t(x)} &\quad \textcolor{#c05192}{\textbf{density}\text{: how many points are near } x}
\\ \textcolor{#3078db}{u_t(x)} &\quad \textcolor{#3078db}{\textbf{average velocity}\text{: where these points move}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 2
```

**Observe.** Experiment E1 uses 240 start points. That gives 28,680 pairs of trajectories.

| Measure | Training lines | Trajectories of the exact field |
|---|---:|---:|
| Pairs whose drawn curves cross | 7,222 | 302 |
| Pairs at the same place and time, until `t = 0.99` | 59 | 0 |
| Detour, mean | 1.000 | 1.253 |
| Detour, largest | 1.000 | 3.54 |

At the point (0.6, 0.3) and the time 0.3, the average velocity is (0.69, 0.38).
The line velocities at this point spread around it with a standard deviation of 3.30.
So no single line has the average velocity. The average is a new object.

![E1: training lines, the average field, and its trajectories](figures/01_lines_and_field.png)

Left: the straight lines of the training cross. Middle: the average field at `t = 0.5`.
Right: the trajectories that follow the field bend.

Two facts about "the trajectories never cross" (section 4):

| Fact | Measured |
|---|---|
| Two drawn curves can cross. The two samples pass that place at different times. | 302 pairs |
| Two samples are never at the same place at the same time, before the end. | 0 pairs until `t = 0.99` |
| The map from the start point to the point at `t = 0.8` has no fold. | Its determinant is between 0.087 and 58.5: positive for each start. |
| At `t = 1` the samples do meet. | With 1,000 steps, 1,967 of 2,000 samples end on 238 training points. One point gets 24 samples. |

**Teach back.**

| Question | Answer |
|---|---|
| Why can the network not learn the velocity of each line? | It sees only the place and the time. Two lines at one place give two answers. |
| What does a squared-error loss return for two answers? | Their mean. This is why the field is the average velocity. |
| How do we know that the formula is this average? | Test `test_the_field_is_the_average_of_the_line_velocities` checks it with 200,000 random pairs. |
| How do we know that the average field moves the density correctly? | Test `test_the_field_moves_the_density_as_the_continuity_equation_says`, for two schedules. |
| One Gaussian cluster as data. What is the field? | A linear function of `x`. Test `test_one_gaussian_has_a_closed_form_velocity` compares with the closed form. |

**Gap check.**

| Gap | Fact |
|---|---|
| "Never cross" | It means: not the same place at the same time. Curves in a drawing can cross. |
| The end of the walk | The exact field grows like `1 / (1 - t)`. At `t = 1` many trajectories end on one training point. |
| Straight lines, bent trajectories | The lines of the training are straight. The trajectories of the field are not: mean detour 1.253. |
| Finite data | The formula uses the 240 training points. The population field uses the eight Gaussians. Stage 3 compares them. |

## 8. Stage 3: training by regression

The exact field needs all training points at each call. A robot cannot use that.
A network learns the field from examples. One example is one point on one line.
The target is the velocity of that line. No step solves a differential equation (section 4).

**Analogy (ours).** A student stands on the square with closed eyes.
A teacher puts the student at a random place and says: "the person here walked this way".
At the same place the teacher later names another direction.
The student can only learn the mean of the directions. The mean is the right mark for the ground.
The student is never fully right about one person. So the error does not go to zero.

**Equations.** The loss compares the network with the velocity of one line (section 4).

```math
\mathcal{L}(\theta) = \mathbb{E}_{\textcolor{#c05192}{t},\,x_0,\,x_1}\,\big\lVert \textcolor{#3078db}{v_\theta(x_t, t)} - \textcolor{#168874}{(x_1 - x_0)} \big\rVert^2
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{t} &\quad \textcolor{#c05192}{\textbf{time}\text{: random for each example}}
\\ \textcolor{#3078db}{v_\theta(x_t, t)} &\quad \textcolor{#3078db}{\textbf{network}\text{: the predicted velocity at the point}}
\\ \textcolor{#168874}{(x_1 - x_0)} &\quad \textcolor{#168874}{\textbf{target}\text{: the velocity of this one line}}
\end{aligned}
```

The loss has a floor above zero. Theorem 2 of the post says why (section 4).
The loss is the error against the average velocity plus one constant.
The constant is the spread of the line velocities around their average.
No network can remove it.

```math
\textcolor{#168874}{\mathcal{L}(\theta)} = \textcolor{#3078db}{\mathbb{E}\,\lVert v_\theta(x_t,t) - u_t(x_t) \rVert^2} + \textcolor{#bd601c}{C}, \qquad \textcolor{#bd601c}{C} = \mathbb{E}\,\lVert (x_1 - x_0) - u_t(x_t) \rVert^2
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\mathcal{L}(\theta)} &\quad \textcolor{#168874}{\textbf{training loss}\text{: what the training can compute}}
\\ \textcolor{#3078db}{\mathbb{E}\,\lVert v_\theta - u_t \rVert^2} &\quad \textcolor{#3078db}{\textbf{model error}\text{: distance to the average velocity}}
\\ \textcolor{#bd601c}{C} &\quad \textcolor{#bd601c}{\textbf{floor}\text{: spread of the line velocities}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 3
```

**Observe.** Experiment E3 trains a network with 18,306 weights for 6,000 steps of 512 examples.
The mean loss of the first 100 steps is 6.473. The mean loss of the last 100 steps is 4.830.
Then 40,000 new examples measure three fields:

| Field | Training loss | Model error | Difference |
|---|---:|---:|---:|
| Zero velocity at each place | 8.936 | 4.219 | 4.718 |
| Trained network | 4.841 | 0.114 | 4.728 |
| Exact field | 4.729 | 0.000 | 4.729 |

The difference is the constant `C`. It is the same for the three fields (standard error 0.03).
So a training loss of 4.84 is close to the best possible value of 4.73.

The samples of each field (2,000 start points):

| Sampler | Within 3 standard deviations of a cluster | Median distance to a training point | Samples that equal a training point | Energy distance |
|---|---:|---:|---:|---:|
| Network, 10 steps | 89.5 % | 0.058 | 0 % | 0.0054 |
| Network, 50 steps | 94.4 % | 0.057 | 0 % | 0.0034 |
| Exact field, 200 steps | 97.9 % | 0.000 | 87.3 % | 0.0042 |
| Population field, 50 steps | 98.3 % | 0.057 | 0 % | 0.0038 |
| New data points | 98.9 % | 0.058 | 0 % | 0.0013 |

The exact field copies the training points. The network does not: its samples are new points.
Their distance to the training points is the distance of new data (0.057 against 0.058).
The post says this in section 4: a real network makes new samples because it cannot follow the optimum exactly.

![E3: loss curve, samples of the network and of the exact field, distance to the training points](figures/03_training.png)

**Teach back.**

| Question | Answer |
|---|---|
| The loss stays at 4.8. Is the training broken? | No. The floor is 4.73. Only the part above the floor is model error. |
| How large is the floor for one data point as data set? | Zero. All lines at one place end at the same point, so they agree. Stage 7 uses this case. |
| Why is a perfect optimum bad here? | It returns the 240 training points and no new point. |
| Where is the gradient of the network checked? | Test `test_the_gradient_of_the_network_agrees_with_finite_differences`. |

**Gap check.**

| Gap | Fact |
|---|---|
| The network is small and the data is 2-D | The result shows the mechanism. It says nothing about the quality of a robot policy. |
| Samples of the network outside the clusters | 94.4 % are within 3 standard deviations with 50 steps. New data has 98.9 %. |
| Energy distance | Two sets of new data give 0.0013 and 0.0034. Values in this range show no difference. |
| Time sampling | E3 draws the time uniformly. `train_cfm(..., time_sampling="pi0")` uses the density of stage 1. We did not compare them. |
| No condition | This network gets no observation. A robot policy also gets the images, the text and the state. |

## 9. Stage 4: sampling with Euler steps

A sample starts as a noise point. It asks the field for the velocity and moves a short time.
It repeats this `N` times. pi0 uses 10 steps of size 0.1 (section 3).

**Analogy (ours).** You cross the square with closed eyes.
You open them `N` times, read the mark on the ground, and walk straight to the next stop.
With many stops you follow the bent route. With one stop you walk one straight line.

**Equations.** One step adds the velocity times the step size (section 3).

```math
\textcolor{#3078db}{x_{k+1}} = \textcolor{#3078db}{x_k} + \textcolor{#c05192}{\Delta t}\;\textcolor{#7d6cc4}{v(x_k, t_k)}, \qquad t_k = k\,\textcolor{#c05192}{\Delta t}, \qquad \textcolor{#c05192}{\Delta t} = \frac{1}{N}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x_k} &\quad \textcolor{#3078db}{\textbf{sample}\text{: its place after } k \text{ steps}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{step size}\text{: 0.1 for 10 steps}}
\\ \textcolor{#7d6cc4}{v(x_k, t_k)} &\quad \textcolor{#7d6cc4}{\textbf{field}\text{: the velocity at the current place}}
\end{aligned}
```

The first step and the last step have closed forms.
At `t = 0` the noise point tells nothing about the data point. So the average points at the data mean (section 5, part 2).
The last step lands on a weighted mean of training points (ours).

```math
x_0 + 1 \cdot u_0(x_0) = \textcolor{#168874}{\mathbb{E}[x_1]}, \qquad x_N = \sum_i \textcolor{#c05192}{w_i\big(x_{N-1},\,1-\Delta t\big)}\;\textcolor{#168874}{x^{(i)}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\mathbb{E}[x_1]} &\quad \textcolor{#168874}{\textbf{data mean}\text{: where one single step lands}}
\\ \textcolor{#c05192}{w_i\big(x_{N-1},\,1-\Delta t\big)} &\quad \textcolor{#c05192}{\textbf{share}\text{: weight of point } i \text{ at the last step}}
\\ \textcolor{#168874}{x^{(i)}} &\quad \textcolor{#168874}{\textbf{training point}\text{: the last step mixes them}}
\end{aligned}
```

Drag the step count in [`interactive_math/learning/03_diffusion_flow.py`](../../interactive_math/learning/03_diffusion_flow.py).

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 4
```

**Observe.** Experiment E2 moves 2,000 noise points along the exact field.

| Euler steps | Mean distance to the nearest cluster center | Within 3 standard deviations of a cluster | Samples that equal a training point | Energy distance |
|---:|---:|---:|---:|---:|
| 1 | 2.576 | 0 % | 0 % | 1.898 |
| 2 | 0.846 | 22.7 % | 0 % | 0.151 |
| 4 | 0.245 | 88.9 % | 0 % | 0.0100 |
| 10 | 0.2045 | 98.2 % | 0.05 % | 0.0047 |
| 50 | 0.221 | 98.8 % | 15.9 % | 0.0039 |
| 200 | 0.225 | 98.8 % | 85.4 % | 0.0040 |
| 1,000 | 0.226 | 98.8 % | 98.4 % | 0.0041 |
| The 240 training points | 0.229 | - | - | - |

With one step, each sample lands on the data mean. The largest distance to the mean is 1.8e-14.
The data mean is the center of the ring. No data point is near it: the nearest is 2.11 away.
The mean distance of exact Gaussian clusters to their center is 0.2256 (theory, ours).
With 10 steps the value is 0.2045: the clusters of the samples are a little too narrow.
The error of the Euler method falls with the order 1.03 (population field, 25 to 400 steps).

![E2: samples for 1, 2, 4, 10 and 200 steps, and the distance to the centers](figures/02_step_count.png)

**Teach back.**

| Question | Answer |
|---|---|
| Why does one step give the mean of the data? | At `t = 0` each data point is equally likely for each noise point. The average points at the mean. |
| The data has two answers: left around an obstacle, right around it. What does one step give? | The middle: straight into the obstacle. The post names this risk in section 5 (part 2). |
| Why do 10 steps not copy the training points? | The last step returns a weighted mean of several training points. Test `test_the_last_euler_step_lands_on_a_weighted_mean_of_training_points`. |
| When is one step exact? | When each trajectory is straight. Stage 7 has this case: one answer for the observation. |

**Gap check.**

| Gap | Fact |
|---|---|
| "The optimum copies the training data" | True for many steps: 98.4 % with 1,000 steps. With 10 steps: 0.05 %. |
| Few steps | The step count is a second source of error. A perfect field does not remove it. |
| Mean distance to the center | Zero is not the goal. The data itself has 0.229. A lower value means too narrow clusters. |
| Higher-order solvers | Not in this lesson. The post and pi0 use the Euler method. |
| Straighter trajectories | Reflow, pairing by optimal transport and distillation reduce the step count (section 5, part 2). Not in this lesson. |

## 10. Stage 5: three targets and the score

A network can predict the velocity, the end point or the noise point.
Each one gives the two others at a known point and time (section 5, part 1).
The sampler needs the velocity. A conversion to the velocity divides by a small number at some times.

**Analogy (ours).** You see a hiker at 9 of 10 km. You want the speed.
A helper who tells you the speed has a small error, and it stays small.
A helper who tells you the goal has the same small error.
You divide the rest of the way by the rest of the time. The rest of the time is short.
So the error of the speed is large.

**Equations.** Continue for the rest of the time to get the end point. Go back for the past time to get the noise point.

```math
\textcolor{#168874}{\hat{x}_1} = x_t + \textcolor{#c05192}{(1-t)}\,\textcolor{#3078db}{v}, \qquad \textcolor{#bd601c}{\hat{x}_0} = x_t - \textcolor{#c05192}{t}\,\textcolor{#3078db}{v}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\hat{x}_1} &\quad \textcolor{#168874}{\textbf{end point}\text{: the predicted data point}}
\\ \textcolor{#c05192}{(1-t)} &\quad \textcolor{#c05192}{\textbf{rest of the time}\text{: until the data}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{velocity}\text{: what the sampler needs}}
\\ \textcolor{#bd601c}{\hat{x}_0} &\quad \textcolor{#bd601c}{\textbf{noise point}\text{: the predicted start}}
\\ \textcolor{#c05192}{t} &\quad \textcolor{#c05192}{\textbf{past time}\text{: since the noise}}
\end{aligned}
```

The score is the slope of the log density. Diffusion models learn it.
The velocity is a linear function of the score (section 5, part 1).

```math
\textcolor{#3078db}{u_t(x)} = \frac{x + \textcolor{#c05192}{(1-t)}\,\textcolor{#7d6cc4}{s(x,t)}}{\textcolor{#c05192}{t}}, \qquad \textcolor{#7d6cc4}{s(x,t)} = \nabla_x \log p_t(x)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{u_t(x)} &\quad \textcolor{#3078db}{\textbf{average velocity}\text{: what flow matching learns}}
\\ \textcolor{#c05192}{(1-t)} &\quad \textcolor{#c05192}{\textbf{rest of the time}\text{: the noise level}}
\\ \textcolor{#7d6cc4}{s(x,t)} &\quad \textcolor{#7d6cc4}{\textbf{score}\text{: direction to more probable points}}
\\ \textcolor{#c05192}{t} &\quad \textcolor{#c05192}{\textbf{past time}\text{: no value at } t = 0}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 5
```

**Observe.** Experiment E4 gives each prediction the same random error (standard deviation 0.05).
Then it samples with 10 steps and the population field.

| The network predicts | Factor on the error at the 10 step times | Mean shift of the sample |
|---|---|---:|
| Velocity | 1 at each time | 0.031 |
| End point | `1 / (1 - t)`: from 1 to 10 | 0.092 |
| Noise point | `1 / t`: no value at `t = 0`, then from 10 to 1.1 | 0.651 |

The noise form cannot give a velocity at `t = 0`: it divides by zero.
E4 uses the time 0.02 for that first step. This value is our choice. Its factor is 50.

**Teach back.**

| Question | Answer |
|---|---|
| At `t = 0.9` the end-point prediction is wrong by 1 mm. How wrong is the velocity? | By 10 mm per unit of time. Test `test_a_conversion_to_the_velocity_multiplies_the_error`. |
| The three losses differ by which factors? | `1 / (1 - t)^2` for the end point and `1 / t^2` for the noise point. Test `test_the_three_losses_differ_only_by_a_weight_that_depends_on_time`. |
| What is the predicted end point of the exact field? | The mean of the data points that are still possible. Test `test_the_predicted_end_point_is_the_average_of_the_possible_data_points`. |
| Is the score formula checked? | Yes, against a finite difference of the log density. Test `test_the_score_is_a_linear_function_of_the_velocity`. |

**Gap check.**

| Gap | Fact |
|---|---|
| Same error for each form | E4 assumes it. A real network has a different error for each target and each time. |
| The first step of the noise form | The time 0.02 is our choice. Another value changes the 0.651. |
| The post gives no number here | The statement of the post is the direction of the effect. The numbers are ours. |

## 11. Stage 6: guidance

Guidance changes the velocity at sampling time. The training is over (section 5, part 3).
Form 1 follows a condition more strongly. Form 2 pushes the sample away from a forbidden region.

**Analogy (ours).** A second set of marks on the square leads to the three exits on the east side.
Form 1: you read both marks and step along their difference more than once.
Form 2: a fence blocks one exit. At each stop you guess where you will end.
If the guess is the blocked exit, you turn a little.
Early on the square, your guess is the center of all exits. So you do not turn.

**Equations.** Form 1 mixes the velocity with the condition and the velocity without it.

```math
\textcolor{#3078db}{\tilde{v}} = v(x, \varnothing) + \textcolor{#c05192}{w}\,\big(v(x, \textcolor{#168874}{c}) - v(x, \varnothing)\big)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tilde{v}} &\quad \textcolor{#3078db}{\textbf{guided velocity}\text{: what the sampler uses}}
\\ \textcolor{#c05192}{w} &\quad \textcolor{#c05192}{\textbf{weight}\text{: 1 is no extra push}}
\\ \textcolor{#168874}{c} &\quad \textcolor{#168874}{\textbf{condition}\text{: for a robot, the instruction}}
\end{aligned}
```

Form 2 computes a cost of the predicted end point and steps against its slope.

```math
\textcolor{#3078db}{\tilde{v}(x_t, t)} = v(x_t, t) - \textcolor{#c05192}{\lambda}\,\nabla_{x_t}\,\textcolor{#7d6cc4}{J}\big(\textcolor{#168874}{\hat{x}_1(x_t)}\big)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tilde{v}(x_t, t)} &\quad \textcolor{#3078db}{\textbf{guided velocity}\text{: what the sampler uses}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{strength}\text{: size of the push}}
\\ \textcolor{#7d6cc4}{J} &\quad \textcolor{#7d6cc4}{\textbf{cost}\text{: positive inside the forbidden region}}
\\ \textcolor{#168874}{\hat{x}_1(x_t)} &\quad \textcolor{#168874}{\textbf{end point}\text{: predicted from the current place}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 6
```

**Observe.** Experiment E5, form 1. The condition is: the three clusters on the east side.
The sampler uses 50 steps and 2,000 start points.

| `w` | Samples in the three clusters | Shares of the three clusters | Mean distance to the origin |
|---:|---:|---|---:|
| 0 | 39.1 % | 33 %, 33 %, 34 % | 2.593 |
| 1 | 98.8 % | 32 %, 35 %, 32 % | 2.605 |
| 2 | 99.0 % | 22 %, 56 %, 22 % | 2.705 |
| 4 | 96.5 % | 10 %, 80 %, 10 % | 2.842 |

A larger weight moves the samples to the middle cluster and away from the origin.
The clusters are at the distance 2.6. So the samples go past them: less variety, as the post says.

Form 2. The forbidden region is a disc of radius 0.6 around the east cluster.

| Strength | Steps | Samples in the disc | Within 3 standard deviations of a cluster | Largest coordinate |
|---:|---:|---:|---:|---:|
| 0 | 50 | 13.0 % | 98.8 % | 3.10 |
| 2 | 50 | 13.0 % | 98.4 % | 3.10 |
| 10 | 10 | 0.65 % | 92.1 % | 2.98 |
| 10 | 50 | 0 % | 85.8 % | 3.10 |
| 50 | 50 | 0 % | 97.1 % | 3.10 |
| 200 | 10 | 0 % | 88.4 % | 9.60 |
| 200 | 50 | 0 % | 97.8 % | 3.21 |

A weak push changes nothing. A push of 10 with 10 steps leaves 0.65 % in the disc.
A push of 200 with 10 steps throws one sample to the coordinate 9.6.
The reason for the weak start: at `t = 0` the predicted end point is the data mean for each sample.
Of the samples that end in the disc, 0 % predict this at `t = 0.1`. Half of them predict it at `t = 0.46`.

![E5: condition guidance for three weights, constraint guidance for two strengths](figures/04_guidance.png)

**Teach back.**

| Question | Answer |
|---|---|
| Is form 1 the guidance of diffusion models? | Yes. The mix of velocities equals the mix of scores. The difference in E5 is 5.3e-15. |
| Why does form 2 give no guarantee? | The predicted end point is a mean of possible ends. Early, it is far from the true end (section 5, part 3). |
| What do you do for a safety limit? | Check the result after sampling, or correct it. The post says the same. |
| The cost has no slope at `t = 0`. Where is the proof? | Test `test_constraint_guidance_helps_late_and_cannot_help_at_the_start`. |

**Gap check.**

| Gap | Fact |
|---|---|
| Two exact fields in place of one network | E5 has the exact field with and without the condition. A real model learns both with dropped conditions. |
| The slope | Our code uses finite differences. A real system uses automatic differentiation. |
| Samples at the rim | With strength 10 and 50 steps, only 85.8 % are close to a cluster. The rest sits at the rim of the disc. |
| Real-time chunking | The post names it as a use of form 2. It is not in this lesson. |

## 12. Stage 7: the robot

Three facts turn the toy into a robot policy.
The data point is an action chunk: 50 waypoints as one matrix (section 1).
A large model reads the observation once. A small model runs at each Euler step (section 2).
The sampler takes 10 Euler steps (section 3).

**Analogy (ours).** A cook reads the order once and writes it on a card.
Then the cook corrects the dish ten times and looks at the card each time.
The cook does not read the order again. The card never depends on the dish.

**Equations.** The sampler of stage 4, for a chunk and with the observation as input (section 3).

```math
\textcolor{#3078db}{A^{\tau+\Delta\tau}} = \textcolor{#3078db}{A^{\tau}} + \textcolor{#c05192}{\Delta\tau}\;v_\theta\big(\textcolor{#3078db}{A^{\tau}},\,\textcolor{#168874}{o},\,\tau\big), \qquad \textcolor{#3078db}{A^{\tau}} \in \mathbb{R}^{\textcolor{#7d6cc4}{H} \times d_a}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{A^{\tau}} &\quad \textcolor{#3078db}{\textbf{action chunk}\text{: noise at 0, actions at 1}}
\\ \textcolor{#c05192}{\Delta\tau} &\quad \textcolor{#c05192}{\textbf{step size}\text{: 0.1 for pi0}}
\\ \textcolor{#168874}{o} &\quad \textcolor{#168874}{\textbf{observation}\text{: images, text and robot state}}
\\ \textcolor{#7d6cc4}{H} &\quad \textcolor{#7d6cc4}{\textbf{chunk length}\text{: 50 for pi0}}
\end{aligned}
```

The cache saves most of the attention work (section 2). Count the pairs of one query token and one key token.

```math
\underbrace{\textcolor{#7d6cc4}{N}\,(\textcolor{#168874}{L_P} + \textcolor{#3078db}{L_A})^2}_{\text{all tokens at each step}} \quad \text{against} \quad \underbrace{\textcolor{#168874}{L_P}^2 + \textcolor{#7d6cc4}{N}\,\textcolor{#3078db}{L_A}\,(\textcolor{#168874}{L_P} + \textcolor{#3078db}{L_A})}_{\text{with the cache}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{step count}\text{: the Euler steps}}
\\ \textcolor{#168874}{L_P} &\quad \textcolor{#168874}{\textbf{observation tokens}\text{: computed once}}
\\ \textcolor{#3078db}{L_A} &\quad \textcolor{#3078db}{\textbf{action tokens}\text{: computed at each step}}
\end{aligned}
```

Diffusion and flow matching are two choices in one family (section 6).
The point mixes the data point and the noise point with two weights.

```math
x_t = \textcolor{#c05192}{\alpha_t}\,\textcolor{#168874}{x_1} + \textcolor{#bd601c}{\sigma_t}\,\textcolor{#bd601c}{x_0}, \qquad u_t(x_t \mid x_0, x_1) = \textcolor{#c05192}{\dot{\alpha}_t}\,\textcolor{#168874}{x_1} + \textcolor{#bd601c}{\dot{\sigma}_t}\,\textcolor{#bd601c}{x_0}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha_t} &\quad \textcolor{#c05192}{\textbf{data share}\text{: } t \text{ for the straight line}}
\\ \textcolor{#168874}{x_1} &\quad \textcolor{#168874}{\textbf{data point}\text{: the end of the path}}
\\ \textcolor{#bd601c}{\sigma_t} &\quad \textcolor{#bd601c}{\textbf{noise share}\text{: } 1 - t \text{ for the straight line}}
\\ \textcolor{#bd601c}{x_0} &\quad \textcolor{#bd601c}{\textbf{noise point}\text{: the start of the path}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 7
```

**Observe.** Experiment E6 makes one chunk of 50 waypoints in a plane with two samplers.
Both get an ideal predictor: it knows the true chunk. The start noise is the same (20 seeds).

| Measure | Diffusion, 50 calls | Flow matching, 10 calls | Flow matching, 1 call |
|---|---:|---:|---:|
| Largest error of the result | 2.2e-16 | 5.6e-17 | 4.4e-16 |
| Detour of a waypoint, mean | 13.95 (standard deviation 1.4) | 1.000 | 1.000 |

Both samplers reach the true chunk. The diffusion sampler adds new noise at each step.
So each waypoint travels 14 times the straight distance.
Flow matching with one call is exact here: one true chunk means straight trajectories.

![E6: one action chunk, made by diffusion and by flow matching](figures/05_action_chunk.png)

Experiment E8 runs a small transformer with 5 observation tokens, 1 state token and 4 action tokens.

| Measure | Block mask | Full mask |
|---|---:|---:|
| Largest difference between the cached and the full computation, 10 steps | 1.8e-15 | 2.39 |
| Query-key pairs for 10 steps, all tokens again | 1,000 | - |
| Query-key pairs for 10 steps, with the cache | 436 | - |

With the block mask, an observation token cannot read an action token.
So its keys and values do not change when the actions change. The cache is exact.
With a full mask, the cache gives a wrong result.

Experiment E9 compares the straight path with a variance-preserving path.
That path has `alpha_t = sin(pi t / 2)` and `sigma_t = cos(pi t / 2)`. Both use the population field and Euler steps.

| Measure | Straight path | Variance-preserving path |
|---|---:|---:|
| Detour of a trajectory, mean | 1.323 | 1.242 |
| Detour, median | 1.204 | 1.076 |
| Energy distance with 1 step | 1.900 | 0.534 |
| Energy distance with 2 steps | 0.162 | 0.026 |
| Energy distance with 4 steps | 0.0125 | 0.0094 |
| Energy distance with 10 steps | 0.0044 | 0.0026 |
| Energy distance with 50 steps | 0.0023 | 0.0021 |

On this data the straight path is not the straighter one.
The reason: the ring has its mean at the origin. The straight path first moves each sample to the origin.
The other path has a velocity of zero at `t = 0`.
This is one data set. It is no general result.

**Teach back.**

| Question | Answer |
|---|---|
| Why is the cache exact and not an approximation? | The observation tokens never read the action tokens. Test `test_the_cache_of_the_observation_is_exact_with_the_block_mask_only`. |
| The robot has one right chunk for an observation. How many steps does flow matching need? | One, with a perfect network. All lines at one place agree, so each trajectory is straight. |
| What makes the diffusion path long? | New noise at each step. The path is not deterministic (section 6). |
| Where does openpi set 10 steps and 50 waypoints? | `pi0.py` line 222 (`num_steps`) and `pi0_config.py` line 26 (`action_horizon`). |

**Gap check.**

| Gap | Fact |
|---|---|
| Ideal predictor | E6 has no network. It shows the two sampling rules, not the quality of two policies. |
| Real token counts | E8 uses 10 tokens. The counts of pi0 are much larger. This lesson did not measure pi0. [`integrations/openpi/`](../../integrations/openpi/README.md) did: 968 prefix tokens and 10 suffix tokens in one call of `pi05_libero`. |
| The state token | The post says the cache can hold it. Our test confirms this for the block mask. openpi computes it again at each step (`pi0.py` lines 153 and 237). |
| "Straight is straighter" | The post calls it an empirical rule (section 5, part 1). E9 shows a data set where it does not hold. |
| Diffusion with fewer steps | E6 uses the sampler of the post: 50 steps with noise. A deterministic diffusion sampler needs fewer. |

## 13. Statements of the post that we checked

Each row names the statement, the check and the result. "Test" means a test in `tests/test_flow_matching.py`.

| Statement of the post | Section | Check | Result |
|---|---|---|---|
| The model learns the average of the line velocities. | 4 | Test with 200,000 random pairs | Confirmed |
| The average field moves the density correctly (theorem 1). | 4 | Test of the continuity equation, two schedules | Confirmed: the error is below 1e-5 of the largest term |
| The two losses differ by a constant (theorem 2). | 4 | E3, three fields; test with four fields | Confirmed: 4.718, 4.728, 4.729 with a standard error of 0.03 |
| The formula of the exact field for a finite data set | 4 | Test against the general mixture formula and a closed form | Confirmed |
| The optimum "always lands exactly on one of the training points". | 4 | E2 | True for many steps: 98.4 % with 1,000 steps. With 10 steps: 0.05 %. |
| The trajectories "never cross". | 4 | E1 | True for the same place and time until `t = 0.99`. Drawn curves cross (302 pairs). At `t = 1` samples meet. |
| The sampler never asks the model at `tau = 1`. | 3 | The last step time is `1 - 1/N` | Confirmed: 0.9 for 10 steps |
| openpi uses the opposite time direction. | 3 | `pi0.py` lines 197 to 200 and 228; a test runs both forms | Confirmed |
| The density of the training time and its normal form | 4 | E7; test against the sampler of openpi | Confirmed: area 1.000 |
| The three targets convert into each other. The losses differ by a weight. | 5 (1) | Two tests | Confirmed |
| A conversion to the velocity makes errors larger. | 5 (1) | Test; E4 | Confirmed: factor 10 at `t = 0.9` and at `t = 0.1` |
| The velocity is a linear function of the score. | 5 (1) | Test with a finite difference | Confirmed |
| The average field is "generally less curved" than diffusion paths. | 5 (1) | E9 and E6 | Not on this data against the deterministic path (1.323 against 1.242). Yes against the sampler with noise (1.00 against 13.95). |
| With one step, each sample lands on the data mean. | 5 (2) | E2; test | Confirmed: 1.8e-14 |
| The Euler error is of order 1. | 5 (2) | E2; test with a closed-form flow | Confirmed: 1.03 |
| The mix of velocities equals the mix of scores. | 5 (3) | E5; test | Confirmed: 5.3e-15 |
| Constraint guidance gives no guarantee. | 5 (3) | E5; test | Confirmed: strength 2 leaves 13.0 % in the disc |
| The predicted end point is the mean of the possible data points. | 5 (3) | Test | Confirmed |
| The cache is exact with the block mask. | 2 | E8; test | Confirmed: 1.8e-15 |
| The state can be in the cache. | 2 | Test with the state in the cache and not in it | Confirmed for the mask. openpi does not cache it. |
| Diffusion takes a jagged path, flow matching a straight one. | 6 | E6 | Confirmed for one true chunk |

One more note on figure 4 of the post. Its measure is the mean distance to the nearest cluster center.
The value of perfect samples is 0.2256, not 0 (ours).
The figure code of the post limits `1 - t` to 0.015 and above. We ran this code form with 200 steps.
Its samples do not equal training points: the median distance is 0.0125.

Not checked: the model sizes of pi0 (about 3 billion and 300 million weights, section 2).
Not checked: each statement about real robots, reflow, optimal-transport pairing and real-time chunking.

## 14. Exercises

Change one number and compare with the tables.

1. Train with the time density of pi0. Compare the model error with the 0.114 of stage 3.

   ```bash
   pixi run --frozen -e pora python -c "
   import numpy as np
   from fundamentals.flow_matching import experiments as ex, train
   data = ex.make_data()
   net = train.train_cfm(data, time_sampling='pi0')
   print(ex.cfm_loss(lambda x, t: train.forward(net.params, x, t), data, 40000, seed=31))
   "
   ```

2. Train the network of stage 3 for 600 steps in place of 6,000.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.flow_matching.demo --stage 3 --train-steps 600
   ```

3. Use 8 training points in place of 240: `paths.ring(8, rng)`. Sample with 50 steps along the exact field. Count the samples that equal a training point.
4. Move the forbidden disc of stage 6 to the origin. Explain why no strength changes the result.
5. Write the Euler loop in the openpi form: start at `t = 1` and use `dt = -1/N`. Compare with `fields.euler`.
6. Open [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py). Find the line that makes the point of the line and the line with the target velocity.

## 15. API/Interface

| Function | Input | Output |
|---|---|---|
| `paths.ring(n, rng)` | Number of points, a random generator | Data points `(n, 2)` in 8 clusters |
| `paths.interpolate(x0, x1, t, schedule)` | Noise points, data points, time | The points of the lines at time `t` |
| `paths.conditional_velocity(x0, x1, t, schedule)` | The same | The line velocities |
| `paths.endpoint_from_velocity(x, t, v)` | Points, time, velocities | The predicted end points |
| `paths.score_from_velocity(x, t, v)` | The same | The scores |
| `paths.sample_pi0_time(n, rng)` | Number of times | Training times with the density of pi0 |
| `fields.mixture_velocity(x, t, means, sd)` | Points, time (one or one for each point), cluster centers, standard deviation | The average velocities |
| `fields.empirical_velocity(x, t, data)` | Points, time, training points | The velocities of the exact field |
| `fields.euler(field, start, steps)` | A function `field(x, t)`, start points, step count | The end points; with `return_path=True` also the path |
| `fields.energy_distance(a, b)` | Two sets of points | One number, near 0 for the same distribution |
| `fields.straightness(path)` | A path `(steps + 1, samples, 2)` | The detour of each sample |
| `train.train_cfm(data, steps, batch, hidden, seed, time_sampling)` | Training points and settings | `TrainResult` with `params` and `losses` |
| `train.network_field(params)` | Weights | A function `field(x, t)` for `fields.euler` |
| `guidance.classifier_free(v_uncond, v_cond, w)` | Two velocities, the weight | The guided velocity |
| `guidance.constraint_guided(field, cost, strength)` | A field, a cost of the end point, the strength | A new function `field(x, t)` |
| `action_chunk.ddpm_sample(clean, start, rng, steps)` | True chunk, start noise | The path of the chunk `(steps + 1, 50, 2)` |
| `action_chunk.flow_sample(clean, start, steps)` | The same | The path of the chunk |
| `kv_cache.block_mask(blocks)` | The block number of each token | A table: may token `q` read token `k`? |
| `kv_cache.cache_prefix(layers, tokens, mask)` | The first tokens | Their keys and values of each layer |
| `kv_cache.forward_suffix(layers, tokens, cache, mask_rows)` | The last tokens and the cache | The hidden states of the last tokens |
| `experiments.cfm_loss(field, data, n, seed)` | A field, training points | Training loss, model error, standard error |

Command line:

| Command | Option | Effect |
|---|---|---|
| `python -m fundamentals.flow_matching.demo` | `--stage 1` to `--stage 7` | Prints one stage |
| | `--train-steps 600` | Training steps of stage 3 (default 6,000) |
| `python -m fundamentals.flow_matching.experiments` | none | Writes the result file, five figures and one animation |
| | `--quick` | Short training. Prints the results. Writes no file. |

## 16. Verification

| Check | Command | Result on 2026-12-08 |
|---|---|---|
| Tests of this lesson | `pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider fundamentals/flow_matching` | 42 passed in 12 s |
| Experiments | `pixi run --frozen -e pora python -m fundamentals.flow_matching.experiments` | Result file and 6 figures in 113 s. An earlier run took 60 s. |
| Same numbers in a second run | A second run of all experiments, compared with the result file | The 343 values are the same. The two run times are not in the comparison. |
| Demo | `pixi run --frozen -e pora python -m fundamentals.flow_matching.demo` | The seven stages print in 115 s with 2 threads |
| Result file against the code | Test `test_the_result_file_agrees_with_the_code` | Passed: E6, E7 and E8 give the saved numbers |
| Writing rules | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py fundamentals/flow_matching/README.md` | No long sentence |
| Formula cards | `python3 tools/formula_check.py check fundamentals/flow_matching/README.md` | 0 errors |
| Export check | `pixi run --frozen -e pora python tools/public_export.py check fundamentals/flow_matching` | 0 findings |

Each test compares our code with an independent computation:

| Kind of check | Example |
|---|---|
| Closed form for one Gaussian | `test_one_gaussian_has_a_closed_form_velocity`, `test_euler_follows_the_closed_form_flow_of_one_gaussian_with_order_one` |
| Monte Carlo average over random pairs | `test_the_field_is_the_average_of_the_line_velocities`, `test_the_two_losses_differ_by_one_constant_for_each_field` |
| Finite difference | `test_the_field_moves_the_density_as_the_continuity_equation_says`, `test_the_gradient_of_the_network_agrees_with_finite_differences` |
| A second form that the test writes out | `test_finite_data_set_formula_of_the_post`, `test_the_diffusion_step_is_gaussian_conditioning` |
| A wrong input must fail | The field of the other schedule fails the Monte Carlo test. A full mask breaks the cache. |

### What did not run, and what the tests do not cover

| Item | State |
|---|---|
| A robot, a simulator, images, text | Not in this lesson. The data is 2-D. |
| pi0 itself | No run of openpi in this lesson. We read its code for the time convention, the step count and the cache. The run is in [`integrations/openpi/`](../../integrations/openpi/README.md). |
| A learned condition | The condition guidance uses two exact fields. No network learns a condition here. |
| Reflow, optimal-transport pairing, distillation, real-time chunking | Not implemented. |
| Higher-order solvers | Not implemented. |
| A drag notebook | Not written. [`interactive_math/learning/03_diffusion_flow.py`](../../interactive_math/learning/03_diffusion_flow.py) has the 1-D form. |
| Training with the time density of pi0 | The code has the option. No experiment uses it. |
| Run times | Measured while other jobs ran on the node. Read them as orders of magnitude. |

## 17. What is from the post, and what is ours

| Part | Origin |
|---|---|
| The order of the ideas: three inference steps, then the reason for the velocity | Post |
| The equations of the path, the loss, the exact field, the targets, the score, the guidance, the time density | Post, with the section in each file |
| The sizes of the toy data: 8 clusters, radius 2.6, standard deviation 0.18, 240 points | Post, figure 2 |
| The curve of the action chunk and the cosine schedule | Post, figure 5. The diffusion step is equation (7) of Ho et al., 2020. |
| All Python code in this folder | Ours, written from the equations |
| The average velocity for a mixture of Gaussians and for a general schedule | Ours, with three tests |
| The closed form of the last Euler step | Ours, with a test |
| The measures: detour, energy distance, crossing counts, determinant of the flow map | Ours |
| The network, its gradient and the measurement of the loss floor | Ours |
| The forbidden disc and the numbers of the guidance experiments | Ours |
| The comparison with a variance-preserving path (E9) | Ours |
| The small transformer for the cache test | Ours |
| The analogies | Ours |
| All measured numbers | Ours: `figures/flow_matching_results.json`, made on 2026-12-08 |

References that the post names and that this lesson uses:

| Work | Use in this lesson |
|---|---|
| Lipman et al., "Flow Matching for Generative Modeling", arXiv 2210.02747 | The two theorems of stage 2 and stage 3 |
| Liu et al., "Flow Straight and Fast", arXiv 2209.03003 | The straight path |
| Ho et al., "Denoising Diffusion Probabilistic Models", arXiv 2006.11239 | The diffusion step of stage 7 |
| Ho and Salimans, "Classifier-Free Diffusion Guidance", arXiv 2207.12598 | Form 1 of stage 6 |
| Black et al., "pi0: A Vision-Language-Action Flow Model for General Robot Control", arXiv 2410.24164 | Chunk length, step count, time density, block mask |

We read these works through the post. The numbers of pi0 also come from the openpi code.
