# Lesson: Physics Priors, Where the Physics Enters a Learner (`fundamentals/physics_priors/`)

Paper: Piccinini et al., "Embedding Physics Priors in Robot Learning: A Survey", [arXiv 2609.22319](https://arxiv.org/abs/2609.22319) v1.
Catalog: [TUM-AVS/survey-physics-embedded-robot-learning](https://github.com/TUM-AVS/survey-physics-embedded-robot-learning/tree/1c59576) (Apache-2.0), commit `1c59576`, the submodule `third_party/survey-physics-embedded-robot-learning`.
Map of this repository against the survey: [`MAP.md`](MAP.md). Reading list: [`READING_LIST.md`](READING_LIST.md).

## 1. Overview

### 1.1 One-page summary

A robot learner has little data, and physics is knowledge that costs no data.
The survey asks one question about each method: where does the physics enter the learner?
It finds three doors. Physics can enter through the inputs, through the architecture, or through the training loss.
The survey names them physics-guided, physics-encoded and physics-informed (paper Sec. 2, Fig. 1).

**Analogy.** A new cook must learn a soup from 60 tastings. You own an old recipe that is almost right.
You can put the recipe on the table, and the cook reads it in each trial (input).
You can cook the recipe yourself, and the cook only corrects the seasoning (architecture).
Or you can scold the cook during the training for each step away from the recipe (loss).
After the training, the third cook works with no recipe. The first two still need it.

![One prior, four learners: the learned acceleration, one swing, and the error outside the data](figures/01_three_doors.png)

The image shows the first example of this lesson. Left: the real pendulum is the black line, and the data lie in the gray band.
Each colored line is one learner. All learners agree in the band, and they differ outside it.
Right: the error outside the band, for 5 seeds.

This lesson does three things.

1. It reads the catalog of the survey with a small tool and counts it (stage 0).
2. It builds one small example for each door, on the same pendulum, and measures them (stage 1).
3. It builds the most frequent family of the catalog, a Lagrangian network, and measures it (stage 2).

Then [`MAP.md`](MAP.md) places each class of the survey in this repository.
For each class it names the lesson that does it, its measured number, and the gap.

<p align="center">
  <img src="assets/flow_fun-physics-priors-doors.png" alt="The physics prior is the nominal pendulum: 20 % too soft and without friction. It enters the guided learner network(x, prior(x)) as one more input, the encoded learner prior(x) + network(x) as a fixed part of the output, and the informed learner network(x) as one more loss term. The black box network(x) gets no prior. All four learn from 60 noisy samples of small swings, and all four are tested outside the data, on large swings." width="890">
</p>

*Read from the top: the prior enters three learners in three ways (the blue line under each learner), the samples feed all four, and all four meet the same test outside the data.*

The main results, each from [`results/physics_priors_results.json`](results/physics_priors_results.json):

| Question | Result |
|---|---|
| Does a prior help outside the data? | Yes. The black box has an error of 3.91 rad/s²; the encoded learner has 0.637. |
| Which door helps most with a wrong prior? | The architecture. The encoded learner corrects the prior; the informed learner copies it (1.83 against 1.87 for the prior alone). |
| Which door helps most with an exact prior? | The loss: 0.0399 rad/s². The encoded learner has 0.328. |
| Do more samples repair the black box outside the data? | No. Its error is 4.03 with 8 samples and 3.96 with 200. |
| What does a Lagrangian network buy? | A 3.1 times smaller error for fast motions, and a free swing that keeps its energy. |

### 1.2 Quick reference

| You want | Read or run |
|---|---|
| The counts of the catalog | `python -m fundamentals.physics_priors.catalog counts`; [`catalog.py`](catalog.py), function `counts` |
| A list of papers for one class | `python -m fundamentals.physics_priors.catalog filter --family lagrangian --format md` |
| The three doors in code | [`routes.py`](routes.py), functions `predict` and `make_loss` |
| The Lagrangian network | [`lagrangian.py`](lagrangian.py), functions `learned_mass`, `lagrange_terms`, `forward_dynamics` |
| Each experiment | [`experiments.py`](experiments.py); the header lists E1 to E7 |
| Where this repository does a class of the survey | [`MAP.md`](MAP.md) |
| What to read for a class | [`READING_LIST.md`](READING_LIST.md) |

### 1.3 Source rule

The three classes, their definitions and the catalog are from the survey.
The pendulum, the cart, the code and each number of the stages 1 and 2 are ours.
The survey gives no code and no benchmark number, so no number here repeats a number of the paper.
Section 12 lists each part and its origin.

## 2. Terms

### 2.1 Words

| Word | Meaning in this lesson |
|---|---|
| Physics prior | Knowledge about the physics of the robot that you have before the data: an equation, a symmetry, a limit. |
| Nominal model | The prior of stage 1: a pendulum model with a wrong stiffness and no friction. |
| Learner | A network with its inputs, its output rule and its loss. |
| Guided | The prior changes the inputs, the data or the representation. |
| Encoded | The prior is a part of the architecture. It works during training and at inference. |
| Informed | The prior is a term of the loss. It works during training only. |
| Inside, outside | Inside: states in the range of the training data. Outside: states of the test range that the data do not cover. |
| Free point | A state without a measured label. The loss of the informed learner compares network and prior there. |
| Route | The word of the survey for one of the three doors. |
| Primary route | One route for each method, so that counts sum to the total. The order: first encoded, then informed, then guided. |

### 2.2 Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $`\theta`$, $`\omega`$ | Angle and angular rate of the pendulum; 0 rad points down | rad, rad/s |
| $`x`$ | State of the pendulum, $`(\theta, \omega)`$ | |
| $`k`$, $`c`$ | Stiffness (gravity over length) and friction of the real pendulum: 9.81 and 0.3 | 1/s², 1/s |
| $`k_0`$ | Stiffness of the prior: 7.848, which is 20 % too low | 1/s² |
| $`a_0`$ | Acceleration that the prior gives | rad/s² |
| $`N_w`$ | Network with the weights $`w`$: two hidden layers of 32 units | |
| $`\lambda`$ | Weight of the physics term in the loss | |
| $`q`$, $`\dot q`$, $`\ddot q`$ | Pose, velocity and acceleration of the cart with the pole: cart position and pole angle | m and rad |
| $`M(q)`$, $`V(q)`$ | Mass matrix and potential energy | kg, kg m, kg m²; J |
| $`\tau`$ | Generalized force: the motor force on the cart, and 0 on the pole | N, N m |

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_fun-physics-priors-architecture.png" alt="catalog.py loads, counts and selects the catalog of the survey (a submodule: exports/papers.csv and bib/) and writes results/catalog_stats.json and results/catalog_extract.json, the rows of the selected references. nets.py (perceptron, Adam loop) feeds routes.py (pendulum, four learners) and lagrangian.py (cart with a pole, two learners); both feed experiments.py (E1 to E7, one process for each training), which writes results/physics_priors_results.json, results/curves.json and figures/. report.py takes the two catalog files, the results, repo_map.py (one row for each class) and the results files of 5 other lessons, and writes MAP.md, READING_LIST.md and the tables of this README." width="920">
</p>

*Read from left to right: the catalog files (top) and the experiment results (middle) meet in report.py, which writes MAP.md, the reading list and the README tables.*

| File | Role |
|---|---|
| [`catalog.py`](catalog.py) | Reads the catalog. Counts it. Filters it by route, family, group, application, robot, year and title. |
| [`nets.py`](nets.py) | A perceptron and one Adam training loop in JAX, with 64-bit numbers. |
| [`routes.py`](routes.py) | Stage 1: the pendulum, the prior and the four learners. |
| [`lagrangian.py`](lagrangian.py) | Stage 2: the cart with a pole, the Lagrangian network and a plain network. |
| [`experiments.py`](experiments.py) | Runs E1 to E7 and draws the figures. |
| [`repo_map.py`](repo_map.py) | The map as data: class, code line, results key, gap, references. |
| [`report.py`](report.py) | Writes `MAP.md`, `READING_LIST.md` and the tables of this file. Checks that they are current. |
| [`tests/test_physics_priors.py`](tests/test_physics_priors.py) | The tests. |

## 4. Prerequisites

- The pixi environment `pora` of this repository. It has NumPy, SciPy, JAX, Optax, Matplotlib and pytest.
- For the catalog commands: the submodule of the catalog. The two examples do not need it.
- No GPU. Each training runs on one CPU core.
- Lessons that help: [`fundamentals/mujoco_basics/`](../mujoco_basics/README.md) for the pendulum, and [`integrations/real2worlds2real/`](../../integrations/real2worlds2real/README.md) for a model with wrong numbers.

## 5. Quickstart

```bash
# Run from the repository root. The first command gets the catalog. Each other command prints its result.
git submodule update --init third_party/survey-physics-embedded-robot-learning
pixi run --frozen -e pora python -m fundamentals.physics_priors.catalog counts
pixi run --frozen -e pora python -m fundamentals.physics_priors.catalog filter --route informed --robot aerial
pixi run --frozen -e pora python -m pytest -q fundamentals/physics_priors
```

The reduced mode of the experiments needs about 30 seconds on 8 cores. It writes into the folder that you give.

```bash
# Run from the repository root. The command writes two results files and four figures to /tmp/physics_priors_quick.
pixi run --frozen -e pora python -m fundamentals.physics_priors.experiments --quick --out /tmp/physics_priors_quick
```

The full run needs about 2 minutes on 16 cores. It replaces the results files and the figures of this folder.

```bash
# Run from the repository root. The script starts the full run as a Slurm job.
tools/submit.sh slurms/physics_priors.sh
```

## 6. Stage 0: the Catalog in Numbers

The catalog is a set of BibTeX files with labels. Each entry has a kind, a family, and for a method its routes, applications and robots.
`catalog.py` reads the exported table and two labels that only the BibTeX files hold.

**Do.** Count the catalog. Then list the physics-informed methods for aerial robots.

```bash
# Run from the repository root. The first command prints the counts as JSON; the second prints 14 entries.
pixi run --frozen -e pora python -m fundamentals.physics_priors.catalog counts
pixi run --frozen -e pora python -m fundamentals.physics_priors.catalog filter --route informed --robot aerial
```

**Observe.** The counts, from [`results/catalog_stats.json`](results/catalog_stats.json):

<!-- BEGIN catalog -->
| Count | Value |
|---|---|
| References | 375: 282 methods, 43 background, 37 software, 13 surveys |
| Methods by route, each counted once | encoded 202 (71.6 %), informed 44 (15.6 %), guided 36 (12.8 %) |
| The same for the 238 methods of the manuscript | encoded 171 (71.8 %), informed 31 (13.0 %), guided 36 (15.1 %) |
| Methods with two routes | 15 (5.3 %); with three routes: 0 |
| Methods on arms or road vehicles | 168 (59.6 %) |
| Methods on legged robots | 18 (6.4 %) |
| Methods from 2023 to 2025 | 128 of 282 |
| Entries with a code link | 19, all of the kind software; methods with a code link: 0 |
<!-- END catalog -->

![The methods of the catalog by year and by family](figures/00_catalog.png)

The figure is ours, drawn from the counts. Left: the methods of each year, with the color of the primary route.
Right: the 18 method families. The largest is the hybrid family, where a physics model and a learned part stay separate.

Three facts need care.

- The paper gives 71 % encoded, 16 % guided and 13 % informed (Sec. 9). The catalog of today gives another order.
  The reason is the update of 2026-10-06: it added 44 methods, and 13 of them are physics-informed.
  The 238 methods of the manuscript give 71.8 %, 15.1 % and 13.0 %.
- A family folder does not fix the route. Three methods have a route that differs from their folder.
  So filter by `--route`, not by `--family`, when you want a route.
- No method entry has a code link. The 19 code links all belong to software entries.

**Teach back.** The timeline counts each method under one primary route. The robot table counts it under each of its routes. Why?

<details>
<summary>Model answer</summary>

A timeline must sum to the number of methods, so each method needs one bar.
The robot table asks another question: how many methods use this door for this robot?
A method with two routes answers "yes" two times there.
The tool gives both counts: `primary_route` and `any_route`.

</details>

**Gap check.** Run the filter for `--group symmetry-aware` and read the years.
Each of the 15 methods is from 2024 or later. Explain why this group is young.
Hint: read the titles and count the diffusion policies.

## 7. Stage 1: One Prior, Three Doors

### 7.1 The pendulum and the prior

The real system is a pendulum with friction. The robot recorded 60 noisy accelerations, all from small swings.
The prior is a nominal model: a pendulum that is 20 % too soft and has no friction.
Such a prior is normal. A data sheet gives a mass and a length, and it does not give the friction.

```math
\textcolor{#3078db}{\ddot\theta} = -\textcolor{#7d6cc4}{k}\,\sin\theta - \textcolor{#bd601c}{c}\,\dot\theta, \qquad \textcolor{#7d6cc4}{a_0}(\theta) = -\textcolor{#7d6cc4}{k_0}\,\sin\theta
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\ddot\theta} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: what each learner must predict}}
\\ \textcolor{#7d6cc4}{k} &\quad \textcolor{#7d6cc4}{\textbf{stiffness}\text{: gravity over length, 9.81}}
\\ \textcolor{#bd601c}{c} &\quad \textcolor{#bd601c}{\textbf{friction}\text{: 0.3, the prior does not have it}}
\\ \textcolor{#7d6cc4}{a_0} &\quad \textcolor{#7d6cc4}{\textbf{prior}\text{: the nominal model}}
\\ \textcolor{#7d6cc4}{k_0} &\quad \textcolor{#7d6cc4}{\textbf{prior stiffness}\text{: 7.848, 20 percent too low}}
\end{aligned}
```

Code: `true_acceleration`, `make_prior` and `prior_acceleration` in [`routes.py`](routes.py).
The data cover angles up to 1 rad and rates up to 2 rad/s. The test covers 2.8 rad and 6 rad/s.

### 7.2 The four learners

Each learner uses the same network, the same 60 samples, the same optimizer and the same 3,000 steps.
The only difference is the place of the prior. So a difference in the result comes from the door.

```math
\begin{aligned}
\text{guided:}\quad & f(x) = \textcolor{#3078db}{N_w}\big(x,\ \textcolor{#7d6cc4}{a_0}(x)\big)
\\ \text{encoded:}\quad & f(x) = \textcolor{#7d6cc4}{a_0}(x) + \textcolor{#3078db}{N_w}(x)
\\ \text{informed:}\quad & f(x) = \textcolor{#3078db}{N_w}(x), \qquad \text{loss} = \frac{1}{n}\sum_{i=1}^{n} \big(f(\textcolor{#168874}{x_i}) - \textcolor{#168874}{a_i}\big)^2 + \textcolor{#c05192}{\lambda}\,\frac{1}{m}\sum_{j=1}^{m} \big(f(z_j) - \textcolor{#7d6cc4}{a_0}(z_j)\big)^2
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{N_w} &\quad \textcolor{#3078db}{\textbf{network}\text{: the part that the data train}}
\\ \textcolor{#7d6cc4}{a_0} &\quad \textcolor{#7d6cc4}{\textbf{prior}\text{: the nominal model, fixed}}
\\ \textcolor{#168874}{x_i} &\quad \textcolor{#168874}{\textbf{sample state}\text{: one of 60 measured states}}
\\ \textcolor{#168874}{a_i} &\quad \textcolor{#168874}{\textbf{sample target}\text{: the measured acceleration there}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{physics weight}\text{: how hard the loss pulls}}
\end{aligned}
```

The points $`z_j`$ are 512 free points from the whole test range. They need no measurement.
The black box is the fourth learner: $`f(x) = N_w(x)`$ with the data term only.
Code: `predict` and `make_loss` in [`routes.py`](routes.py). Source of the three forms: paper Sec. 5.1, Sec. 3.5.2 and Sec. 4.1.

### 7.3 Run and measure

**Do.** Train the four learners on one seed and print their errors. The command needs about 10 seconds.

```bash
# Run from the repository root. The command prints one line for each learner.
pixi run --frozen -e pora python -c "
from fundamentals.physics_priors import routes as R
for kind in R.KINDS:
    params, prior, _ = R.train(kind, seed=0)
    print(kind, R.evaluate(kind, params, prior), R.prior_swap_change(kind, params, prior))
"
```

**Observe.** E1, 5 seeds. The errors are root mean square errors of the acceleration in rad/s².
The swing column is the angle error of a 5 second rollout from 2.5 rad, in rad.
Each cell gives the mean, then the smallest and the largest seed.

<!-- BEGIN e1 -->
| Learner | Where the prior is | Error inside the data range | Error outside | Swing from 2.5 rad | Change when the prior changes |
|---|---|---|---|---|---|
| Prior alone, no learning | all of it | 1.06 | 1.87 | 1.87 | does not apply |
| Black box | nowhere | 0.0317 (0.0182 to 0.0406) | 3.91 (3.52 to 4.36) | 0.626 (0.536 to 0.707) | 0 |
| Guided: prior as an input | input | 0.0318 (0.0234 to 0.0485) | 2.73 (1.61 to 3.59) | 0.466 (0.289 to 0.671) | 2.3 |
| Encoded: prior plus network | architecture | 0.0252 (0.0172 to 0.0384) | 0.637 (0.367 to 0.798) | 0.165 (0.0514 to 0.355) | 3.92 |
| Informed: prior in the loss | loss | 0.299 (0.254 to 0.357) | 1.83 (1.82 to 1.84) | 1.88 (1.86 to 1.91) | 0 |
<!-- END e1 -->

Read the table by column.

- Inside the data range, three learners have an error below the noise of one sample, 0.05. The informed learner does not: the loss pulls it to a wrong prior.
- Outside, the black box is worse than the prior alone. A network has no reason to bend its curve back.
- The encoded learner is the best outside. The prior gives the shape, and the network adds a correction that still helps there.
- The informed learner equals the prior outside. With no data there, the loss has only the physics term.
- The guided learner is between. The network can use the feature, but nothing forces it to.

### 7.4 The lifecycle: who needs the prior after the training?

The survey draws a lifecycle (paper Fig. 3): a loss term works during training only.
The last column of the table tests that. After the training, the code halves the stiffness of the prior.
Then it compares the predictions. The black box and the informed learner do not change: 0.
The guided and the encoded learner change, so they call the prior at inference.
This has a practical side. An informed learner runs on a robot with no physics code. An encoded learner must ship its model.
Code: `prior_swap_change` in [`routes.py`](routes.py).

### 7.5 The quality of the prior, the samples and the weight

**Observe.** E2: the error outside the data range for four priors, mean of 5 seeds.

<!-- BEGIN e2 -->
| Prior | Prior alone | Guided | Encoded | Informed |
|---|---|---|---|---|
| Exact | 0 | 2.31 | 0.328 | 0.0399 |
| No friction | 1.1 | 2.28 | 0.319 | 1.09 |
| 20 % too soft, no friction | 1.87 | 2.73 | 0.637 | 1.83 |
| 50 % too soft, no friction | 3.94 | 3.29 | 1.88 | 3.85 |
| No prior: the black box | does not apply | 3.91 | | |
<!-- END e2 -->

The informed learner is as good as its prior, in each row. With the exact prior it wins; with a wrong prior it copies the error.
The encoded learner is the most robust. For each wrong prior, its error is below the half of the prior error.
The survey states this as an open problem (Challenge 3, paper Sec. 7): a wrong prior gives a bias that more data cannot remove.

**Observe.** E3: the number of samples. Each cell: error inside / error outside.

<!-- BEGIN e3 -->
| Samples | Black box | Guided | Encoded | Informed |
|---|---|---|---|---|
| 8 | 0.135 / 4.03 | 0.193 / 2.54 | 0.0827 / 0.94 | 0.522 / 1.84 |
| 20 | 0.0556 / 4 | 0.0571 / 2.9 | 0.0565 / 0.749 | 0.347 / 1.83 |
| 60 | 0.0317 / 3.91 | 0.0318 / 2.73 | 0.0252 / 0.637 | 0.299 / 1.83 |
| 200 | 0.0184 / 3.96 | 0.0185 / 2.74 | 0.0101 / 0.733 | 0.278 / 1.82 |
<!-- END e3 -->

More samples make each learner better inside the data range. They change little outside.
With 8 samples the encoded learner is the best inside too: a prior counts most when data are few.

**Observe.** E4: the weight of the physics term, for the informed learner with the wrong prior.

<!-- BEGIN e4 -->
| Weight of the physics term | Error inside the data range | Error outside |
|---|---|---|
| 0.01 | 0.0915 (0.0522 to 0.18) | 1.62 (1.57 to 1.72) |
| 0.1 | 0.122 (0.0858 to 0.192) | 1.79 (1.77 to 1.81) |
| 1 | 0.299 (0.254 to 0.357) | 1.83 (1.82 to 1.84) |
| 10 | 0.755 (0.731 to 0.776) | 1.85 (1.84 to 1.85) |
<!-- END e4 -->

A large weight makes the learner a copy of the prior. A small weight frees it inside the data range.
The survey has no rule for this weight (Challenge 1, paper Sec. 7). This table is one measured case.

![E2, E3 and E4](figures/02_sweeps.png)

**Teach back.** Your prior has the right stiffness, but it has no friction. Which door do you select, and what do you ship to the robot?

<details>
<summary>Model answer</summary>

Select the architecture door. In the row "No friction" the encoded learner has 0.319 rad/s², and the informed learner has 1.09.
The network of the encoded learner only has to learn the friction, a small and simple correction.
You ship the nominal model and the network, because the learner calls both at inference.

</details>

**Gap check.** In `routes.py`, the guided learner also gets the raw state. Remove the two raw inputs and keep only the prior feature.
Predict the error outside the data range before you run it. Then explain the result with the missing friction.

## 8. Stage 2: Structure by Construction

### 8.1 The equation that the network must obey

A Lagrangian network does not learn the acceleration. It learns the energy, and one fixed equation turns energy into motion.
So the model knows how velocity and force enter before it sees one sample.
The catalog has 30 methods of this family, and 20 of them are for robot arms.

```math
\textcolor{#3078db}{M_w}(q)\,\textcolor{#168874}{\ddot q} + \textcolor{#7d6cc4}{b}(q,\dot q) = \textcolor{#168874}{\tau}, \qquad \textcolor{#7d6cc4}{b} = \frac{\partial^2 L}{\partial \dot q\,\partial q}\,\dot q - \frac{\partial L}{\partial q}, \qquad L = \tfrac{1}{2}\,\dot q^{\top}\,\textcolor{#3078db}{M_w}(q)\,\dot q - \textcolor{#3078db}{V_w}(q)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{M_w} &\quad \textcolor{#3078db}{\textbf{mass matrix}\text{: a network of the pose}}
\\ \textcolor{#168874}{\ddot q} &\quad \textcolor{#168874}{\textbf{sample target}\text{: the measured acceleration}}
\\ \textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{bias force}\text{: Coriolis, centrifugal and gravity terms}}
\\ \textcolor{#168874}{\tau} &\quad \textcolor{#168874}{\textbf{sample force}\text{: the measured motor force}}
\\ \textcolor{#3078db}{V_w} &\quad \textcolor{#3078db}{\textbf{potential energy}\text{: a second network of the pose}}
\end{aligned}
```

The code computes the two derivatives of $`L`$ with automatic differentiation: `lagrange_terms` in [`lagrangian.py`](lagrangian.py).
A test compares it with the textbook solution of the cart with a pole. The largest difference is below $`10^{-9}`$.
Source of the method: Lutter et al., "Deep Lagrangian Networks", arXiv 1907.04490, equations 4 to 6.
The survey reviews the method in Sec. 3.1.

### 8.2 A mass matrix that cannot be wrong in sign

A real mass matrix is symmetric and positive definite. The network gets this property from its form, not from the data.

```math
\textcolor{#3078db}{M_w}(q) = \textcolor{#3078db}{L_w}(q)\,\textcolor{#3078db}{L_w}(q)^{\top} + \textcolor{#7d6cc4}{\varepsilon}\,I
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{M_w} &\quad \textcolor{#3078db}{\textbf{mass matrix}\text{: symmetric, positive definite for any weights}}
\\ \textcolor{#3078db}{L_w} &\quad \textcolor{#3078db}{\textbf{lower triangle}\text{: three network outputs, positive diagonal}}
\\ \textcolor{#7d6cc4}{\varepsilon} &\quad \textcolor{#7d6cc4}{\textbf{floor}\text{: smallest eigenvalue, 0.001}}
\end{aligned}
```

Code: `learned_mass` in [`lagrangian.py`](lagrangian.py). Source: equation 6 of the same paper.
A test gives the network wild weights and checks 500 poses: each matrix stays positive definite.
A second test rolls out an untrained network. The network keeps its own energy to 6 digits, with no training.

**Analogy.** A child builds a toy car from a kit. The kit has no part that makes a car with three wheels.
The child can build a bad car, but each car from the kit rolls. The kit is the architecture.

### 8.3 Run and measure

The system is a cart with a pole and no friction. The data are 300 samples of slow motions with small motor forces.
The test asks for fast motions: rates up to 8 rad/s and forces up to 10 N.
The plain network maps pose, velocity and force to the acceleration. Both learners train for 8,000 steps.

**Do.** Train both learners on one seed. The command needs about 1 minute.

```bash
# Run from the repository root. The command prints one line for each learner.
pixi run --frozen -e pora python -c "
from fundamentals.physics_priors import lagrangian as L
for kind in ('black_box', 'lagrangian'):
    params, _ = L.train(kind, seed=0, steps=8000)
    print(kind, L.evaluate(kind, params))
"
```

**Observe.** E5, 5 seeds. The error is the root mean square error of the two accelerations.

<!-- BEGIN e5 -->
| Learner | Weights | Error inside the data range | Error outside | Energy range of a free swing (J), smallest to largest seed | Smallest eigenvalue of the mass matrix |
|---|---|---|---|---|---|
| Real system | does not apply | 0 | 0 | 2.5e-06 | 0.0569 |
| Plain network | 2,738 | 0.158 (0.127 to 0.201) | 4.17 (3.95 to 4.71) | 7.41 to 17,700 | no mass matrix |
| Lagrangian network | 5,188 | 0.0931 (0.0656 to 0.103) | 1.33 (0.833 to 1.58) | 0.0922 to 0.274 | 0.0576 (0.0572 to 0.0585) |
<!-- END e5 -->

The Lagrangian network has more weights and still the smaller error outside the data range.
The reason is its form: velocity enters as a square and force enters as a line, for any weights.
The plain network must guess both from slow motions.
The energy column is the hard test. A free swing starts with 1.179 J, and the real system keeps that value.
The plain network gains or loses many times that value. The Lagrangian network stays within 0.274 J in each seed.

![Energy of a free swing, the learned terms, and the errors](figures/03_lagrangian.png)

The Lagrangian network also gives quantities that you can read. The middle panel shows two of them.

<!-- BEGIN e5_terms -->
| Learned quantity | Error against the real system |
|---|---|
| The three entries of the mass matrix, on 181 pole angles | 0.00538 (0.00243 to 0.00708) kg, kg m or kg m² |
| The potential energy, on the same angles | 0.0489 (0.0177 to 0.0765) J |
<!-- END e5_terms -->

### 8.4 Fewer samples, and a loss that misleads

**Observe.** E6: the number of samples, mean of 3 seeds (5 seeds for 300 samples).

<!-- BEGIN e6 -->
| Samples | Plain network: inside / outside | Lagrangian network: inside / outside |
|---|---|---|
| 30 | 5.32 / 10.6 | 3.06 / 10.5 |
| 100 | 1.61 / 8.93 | 0.595 / 4.25 |
| 300 | 0.158 / 4.17 | 0.0931 / 1.33 |
| 1,000 | 0.0639 / 3.38 | 0.0594 / 1.06 |
<!-- END e6 -->

With 30 samples both learners fail outside the data range. The structure does not replace data; it uses data better.

**Observe.** E7: the same Lagrangian network with the force loss in place of the acceleration loss, 3 seeds.

<!-- BEGIN e7 -->
| Loss of the Lagrangian network | Error inside the data range | Smallest eigenvalue of the mass matrix | Error of the potential (J) |
|---|---|---|---|
| Acceleration error (the default) | 0.0931 (0.0656 to 0.103) | 0.0576 (0.0572 to 0.0585) | 0.0489 (0.0177 to 0.0765) |
| Force error | 0.502 (0.236 to 0.704) | 0.0434 (0.035 to 0.0554) | 0.399 (0.252 to 0.556) |
<!-- END e7 -->

The force loss is the first loss of the DeLaN paper. Here it misleads, and the reason is the pole joint.
That joint has no motor, so its force is 0 in each sample.
Our reading: a mass matrix that is too small explains a zero force with a small error.
The table agrees: the smallest eigenvalue is lower with the force loss.
The acceleration loss does not have this exit. So check the loss when a joint has no motor.

**Teach back.** The Lagrangian network keeps its own energy for any weights. Why can its rollout still change the real energy?

<details>
<summary>Model answer</summary>

The network conserves the energy that it learned, $`\tfrac{1}{2}\dot q^{\top} M_w \dot q + V_w`$.
That is the real energy only if $`M_w`$ and $`V_w`$ are right.
After the training they are close, so the real energy moves a little: 0.0922 to 0.274 J in E5.
The structure removes one kind of error, the drift. It does not remove the error of the learned terms.

</details>

**Gap check.** Add friction to the cart: change `closed_form_acceleration` so that a force $`-0.5\,\dot x`$ acts on the cart.
Train again and read the error inside the data range. The network of this lesson has no place for friction.
Then read Sec. 3.9 of the paper, Table 7, row DeLaN: it names this limit.

## 9. The Map of This Repository

The survey has 22 method classes and one software list. [`MAP.md`](MAP.md) gives one block for each.
A block holds the idea in simple words, the definition of the survey and the code line here.
It also holds the measured number, the gap and the references.
This table is the short form. "Here" means that a lesson does the idea. "Near" means that a lesson has a part of it.

<!-- BEGIN map -->
| Class of the survey | Methods | State here | Lesson |
|---|---|---|---|
| Lagrangian learning models | 30 | New in this lesson | [`fundamentals/physics_priors/`](README.md) |
| Hamiltonian learning models | 14 | Near | [`fundamentals/mujoco_basics/`](../../fundamentals/mujoco_basics/README.md) |
| Model-structured learning architectures | 26 | Near | [`integrations/real2worlds2real/`](../../integrations/real2worlds2real/README.md) |
| Neural ODEs and variational integrator networks | 8 | Near | [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md) |
| Hybrid: learning complex subsystems | 18 | Here | [`physical_ai/lesson14_actuation_gap/`](../../physical_ai/lesson14_actuation_gap/README.md) |
| Hybrid: residual learning | 29 | New in this lesson | [`fundamentals/physics_priors/`](README.md) |
| Hybrid: learned sensor pre-processing | 7 | Near | [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) |
| Physics-encoded topology learning | 22 | Gap | none |
| Physics-encoded neural operators | 10 | Near | [`fundamentals/iterative_mpc/`](../../fundamentals/iterative_mpc/README.md) |
| Architectures for robot motion planning | 12 | Near | [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md) |
| Bio-inspired architectures | 5 | Gap | none |
| Symmetry-aware architectures | 15 | Near | [`perception/`](../../perception/README.md) |
| Physics-informed neural networks | 32 | New in this lesson | [`fundamentals/physics_priors/`](README.md) |
| Physics-informed neural operators | 8 | Gap | none |
| Other loss and reward functions | 10 | Near | [`integrations/xsoma/`](../../integrations/xsoma/README.md) |
| Physical models as structured inputs | 4 | New in this lesson | [`fundamentals/physics_priors/`](README.md) |
| Physics-guided features and training data | 5 | Here | [`integrations/real2worlds2real/`](../../integrations/real2worlds2real/README.md) |
| Geometric learning | 5 | Near | [`integrations/cosmos3/`](../../integrations/cosmos3/README.md) |
| Frequency-domain learning | 3 | Near | [`fundamentals/ergodic_control/`](../../fundamentals/ergodic_control/README.md) |
| Physically consistent world representations | 8 | Near | [`integrations/xsoma/`](../../integrations/xsoma/README.md) |
| Physics-guided diffusion-based generation | 6 | Here | [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md) |
| Physics-guided neural operators | 5 | Gap | none |
| Software tools | 37 | Near | [`fundamentals/gpu_physics/`](../../fundamentals/gpu_physics/warp_basics.py) |
<!-- END map -->

The four gaps are topology learning, bio-inspired architectures and the two operator classes of the loss and the input door.
The largest gap is topology learning, a class with 22 methods. A sparse fit that finds the equation of the pendulum is one example.

## 10. API/Interface

| Function | File | Input and output |
|---|---|---|
| `load()` | `catalog.py` | Returns the list of `Entry` of the catalog. |
| `counts(entries)` | `catalog.py` | Returns a dict with each count of stage 0. |
| `select(entries, route=, family=, group=, application=, robot=, year_from=, text=)` | `catalog.py` | Returns the entries that pass each test. |
| `to_markdown(entries)` | `catalog.py` | Returns a markdown table. |
| `train(kind, seed, n, prior, weight, steps)` | `routes.py` | Trains one of the four learners. Returns `(params, prior, last loss)`. |
| `evaluate(kind, params, prior)` | `routes.py` | Returns the errors inside, outside and of the swing. |
| `prior_swap_change(kind, params, prior)` | `routes.py` | Returns the change of the prediction when the prior changes. |
| `lagrange_terms(lagrangian, q, qd)` | `lagrangian.py` | Returns the mass matrix and the bias force of any Lagrangian function. |
| `forward_dynamics`, `inverse_dynamics` | `lagrangian.py` | Force to acceleration, and acceleration to force. |
| `train(kind, seed, n, steps)` | `lagrangian.py` | Trains `black_box`, `lagrangian` or `lagrangian_inverse`. |
| `recovered_terms(params)` | `lagrangian.py` | Returns the learned mass matrix and potential on a grid of angles. |
| `documents()` | `report.py` | Returns the text that each generated file must hold. |

Command lines: `catalog` (`counts`, `filter`, `reading-list`), `experiments` (`--quick`, `--only`, `--workers`, `--out`), `report` (`--write`, `--check`, `--extract`).

## 11. Verification

Measured on 2026-12-08 in the pixi environment `pora`: Python 3.11.18, NumPy 2.4.6, JAX 0.10.2, Optax 0.2.9.

| Check | Command | Result |
|---|---|---|
| Experiments E1 to E7 | `tools/submit.sh --export=ALL,TESTS=0 slurms/physics_priors.sh` | Slurm job 26172076, CPU node, 16 cores: 211 trainings in 111 s; status 0 |
| Generated documents | `tools/submit.sh --export=ALL,EXPERIMENTS=0 slurms/physics_priors.sh` | Slurm job 26172245, CPU node: `each generated document is current` |
| Tests | the same job; alone: `pixi run --frozen -e pora python -m pytest -q fundamentals/physics_priors` | `30 passed` in 33 s in the job, and in 41 s on a login node |
| Reader against the upstream validator | test `test_counts_equal_the_upstream_validator` | 375 references, 282 methods, 36, 202 and 44 by primary route |
| Reader against the upstream tables | test `test_counts_equal_the_tables_of_the_upstream_readme` | 11 years and 6 rows agree |
| Euler-Lagrange code against the closed form | test `test_the_automatic_euler_lagrange_code_equals_the_closed_form` | largest difference below 1e-9 on 200 states |
| Rollout against SciPy | test `test_the_rollout_equals_scipy` | largest difference below 1e-6 |

### Scope and limits

| Item | Note |
|---|---|
| One system for each stage | The pendulum, then the cart with a pole. Each difference then has one cause. |
| Code of the catalog papers | No method entry of the catalog has a code link. |
| Learners with two routes | Each learner here uses one route. The survey names the mix as Direction 1 (paper Sec. 8). |
| Hardware | One CPU core for each training. A training needs seconds. |
| Bit-equal numbers on another machine | The trainings use floating-point code that the compiler fits to the CPU. The tests use tolerances. |

## 12. What Is From the Survey, From the Catalog, and Ours

| Part | Origin |
|---|---|
| The three routes, the lifecycle and the decision flow | Paper Sec. 2, Fig. 1, 3 and 4 |
| The names and the definitions of the classes in `MAP.md` | Paper Sec. 3 to 6 and the README of the catalog; the sentences are our paraphrase |
| The rows of `READING_LIST.md` and `results/catalog_extract.json` | Copies of catalog rows (Apache-2.0); the selection is ours |
| The counts of stage 0 | Ours, computed by `catalog.py` from the catalog files |
| The explanation of the difference between the paper and the catalog shares | Ours, from the label `survey_added` |
| The Lagrangian network | Method of Lutter et al. (arXiv 1907.04490); the code is ours |
| The pendulum, the cart, the experiments E1 to E7, each number of the stages 1 and 2 | Ours |
| The states "Here", "Near" and "Gap" of the map | Our reading of this repository |
