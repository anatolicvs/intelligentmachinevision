# Lesson: Map-Based Monte Carlo Localization (`fundamentals/mcl/`)

Source: University of Freiburg, "Introduction to Mobile Robotics", summer term 2023 (SS23).
The local copy is private and not tracked: `third_party/_web/freiburg_ss23/`. The digest is [`freiburg_ss23.md`](../../third_party/_digests/freiburg_ss23.md).
"L06 p13" means page 13 of the PDF file `files/slides/06-motion-models.pdf`. Printed slide numbers can differ.
"Sheet 04 Ex 2c" means exercise 2c of `files/exercises/sheet04.pdf`. "Solution 04" is `files/exercises/solutions/04/sheet04sol.pdf`.
"Ours" marks a statement, a number or a check that the course does not make.
"Measured" numbers come from Slurm job 26014148 (one CPU node, 32 CPU workers) or from the tests, on 2026-11-28.

---

## 1. Overview

### 1.1 One-page summary

| Question | Answer |
|---|---|
| What is it? | Monte Carlo localization (MCL) on a 2D occupancy grid map, as tested NumPy code with ground truth. |
| What do you learn? | Samplers, the odometry motion model, beam and likelihood-field sensor models, four resampling schemes, MCL. |
| What do you need first? | Python, NumPy, Bayes rule. The PoRA particle filter ([`ch13-particle-filter.md`](../../pora_solutions/_notes/ch13-particle-filter.md)) helps. |
| How long does it take? | One hour to run and read. One afternoon for the exercises of section 11. |
| How do you know it is right? | 53 tests check the statements. 3,400 filter runs over 30 seeds give the tables of section 9. |
| What does it add to the repo? | Section 1.2. The repo had a landmark particle filter only. Nothing here repeats it. |

**The one idea of MCL.** Keep many guesses of the pose. Move each guess with the odometry and some noise.
Ask the map how well each guess explains the laser scan. Copy good guesses, drop bad ones. Repeat.

```mermaid
flowchart LR
    P["particles<br/>(pose guesses)"] -->|"1. move: sample the odometry model<br/>L06 p24"| Q["moved particles"]
    Q -->|"2. weight: p(z given x, m)<br/>beam L07 p11 or likelihood field L07 p25"| W["weighted particles"]
    W -->|"n_eff below N/2? (L15 p35)"| D{"resample?"}
    D -->|"yes: systematic L09 p25"| R["N copies, equal weights"]
    D -->|no| K["keep weights"]
    R --> I["3. inject random particles<br/>(L09 p66, optional)"]
    K --> I
    I --> P
    W -->|"weighted mean near the heaviest bin"| E["pose estimate"]
```

### 1.2 What this lesson adds to the repository

| Topic | Already in the repo | New here |
|---|---|---|
| Particle filter | PoRA ch13 notebook: landmarks, unicycle with additive noise, multinomial resampling ([notes](../../pora_solutions/_notes/ch13-particle-filter.md)) | Map-based MCL with a laser scan, global localization, kidnapping. |
| Motion model | Unicycle plus Gaussian noise (PoRA ch13). Wheel-speed kinematics without noise (`isaac-sim/lime_lab/kinematics.py:47`). | Odometry model (rot1, trans, rot2), sample and density form, the missing Jacobian. |
| Samplers | `np.random.normal` only | Sum of 12 uniforms, Box-Muller, rejection, triangular, with exact checks. |
| Sensor model | Range-bearing landmarks (PoRA ch12, ch13) | Beam model with ray casting, likelihood field, EM fit of the beam mixture. |
| Distance field | [`fundamentals/tsdf_mapping/esdf.py:31`](../tsdf_mapping/esdf.py) for 3D planning | The same transform as a sensor model. A test shows equal values. |
| Resampling | Multinomial (PoRA ch13) | Stratified, systematic, residual; exact count variances; n_eff gating. |
| Lime robot | 2D ground-truth grid in [`isaac-sim/lime_lab/mapping.py:142`](../../isaac-sim/lime_lab/mapping.py), Nav2 AMCL values | MCL in that room with the Lime scanner and an unmapped cone. |

### 1.3 Quick reference

Run each command from the repository root.
The column "Test" names a function in [`tests/test_mcl.py`](tests/test_mcl.py). Run one with `-k NAME`.

| Stage | Idea | Course source | Test | Our code |
|---|---|---|---|---|
| 1. Samplers | Make normal numbers from uniform numbers. | Sheet 04 Ex 1, L06 p20, p22, p42-43 | `test_the_sum_of_12_uniforms_follows_the_exact_irwin_hall_cdf` | [`sampling.py`](sampling.py) |
| 2. Motion model | Odometry says "turn, drive, turn". Add noise to each part. | Sheet 04 Ex 2, L06 p11-17, p24 | `test_samples_match_the_pose_density_and_not_the_slide_density` | [`motion.py:72`](motion.py) |
| 3. World | A grid map, a laser scanner, a path with ground truth. | L07 p5, p23 | `test_ray_casting_equals_fine_ray_marching` | [`world.py:240`](world.py) |
| 4. Sensor models | How well does a pose explain the scan? | Sheet 05, L07 p5-15, p23-30 | `test_the_distance_field_equals_the_repo_esdf_on_a_one_layer_grid` | [`sensor_models.py`](sensor_models.py) |
| 5. Resampling | Copy good particles, drop bad ones, with little extra noise. | Sheet 06 Ex 2c, L09 p23-25, L15 p31-36 | `test_the_count_variance_order_is_systematic_stratified_multinomial_for_each_particle` | [`resampling.py`](resampling.py) |
| 6. MCL | Steps 2, 4 and 5 in a loop, plus random particles. | Sheet 06 Ex 2, L09 p26-66 | `test_mcl_with_an_almost_exact_sensor_and_tiny_noise_tracks_the_truth` | [`mcl.py:102`](mcl.py) |

| Task | Command |
|---|---|
| Run the 53 tests (CPU, 15 s) | `pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests` |
| One MCL run with knobs | `pixi run --frozen -e pora python -m fundamentals.mcl.demo --help` |
| All experiments on Slurm | `sbatch slurms/mcl.sh` |
| Read the numbers | `fundamentals/mcl/figures/mcl_results.json` |

---

## 2. Terms

| Term | Meaning |
|---|---|
| pose | Position and heading of the robot: $`x = (x, y, \theta)`$. |
| particle | One guess of the pose. The filter keeps $`N`$ of them. |
| weight | A number per particle: how well the particle explains the scans so far. The weights sum to 1. |
| belief | The set of weighted particles. It stands for the posterior $`p(x_t \mid z_{1:t}, u_{1:t}, m)`$ (L09 p4). |
| proposal | The distribution that moves the particles: the motion model (L09 p26). |
| target | The distribution we want: the posterior. Weight = target / proposal (L09 p8, p22). |
| odometry reading | $`u = (\delta_{rot1}, \delta_{trans}, \delta_{rot2})`$: turn, drive, turn (L06 p11). |
| map | The occupancy grid $`m`$. Cells of 0.1 m (office) or 0.05 m (Lime room). |
| scan | $`z = (z_1, \dots, z_K)`$: $`K`$ laser ranges at fixed beam angles. |
| expected range | $`z_{exp}`$: the range that a beam would measure in the map, from ray casting. |
| max-range reading | $`z = z_{max}`$: the beam found no echo. |
| distance field | For each cell, the distance to the nearest occupied cell. Also called likelihood field (L07 p26). |
| beam model | Sensor model that follows each beam to $`z_{exp}`$ (L07 p9-11). |
| likelihood-field model | Sensor model that looks only at the beam end point (L07 p24-25). Short name: LF. |
| resampling | Draw $`N`$ new particles from the old ones, with chance equal to the weight (L09 p23). |
| gating | Resample only when $`n_{eff} \lt N/2`$ (L15 p35). "Always" resamples every step (L09 p21). |
| injection | Replace some particles by random poses (L09 p66). |
| position tracking | The filter knows the start pose within 0.2 m. |
| global localization | The start pose is unknown. Particles start all over the free map. |
| kidnapped robot | Someone carries the robot to another place without telling the filter (L09 p65). |
| success | Ours: the last 10 steps all have position error < 0.2 m and heading error < 10°. |
| steps to converge | Ours: the first step from which the error stays below these limits until the end. |
| lost | Ours: one of the last 10 steps has a position error > 1 m. |
| Monte Carlo spread | Ours: the standard deviation of the estimate over 20 filter seeds on the same world and scans. |

| Symbol | Meaning |
|---|---|
| $`N`$ | Number of particles. |
| $`K`$ | Number of beams that the filter uses. The scanner has 180 (office) or 360 (Lime). |
| $`\alpha_1 \dots \alpha_4`$ | Odometry noise. Filter: (0.1, 0.1, 0.05, 0.05) from sheet 06 Ex 2a. Truth: 0.05 each. |
| $`\sigma_{hit}`$ | Standard deviation of the hit part of a sensor model. Default 0.2 m. |
| $`\lambda_{short}`$ | Rate of the exponential "short" part of the beam model. Default 0.5 per meter. |
| $`z_{hit}, z_{short}, z_{max}, z_{rand}`$ | Mixture weights of the sensor models. |
| $`n_{eff}`$ | Number of effective particles, $`1 / \sum_i w_i^2`$ (L15 p34). |
| $`N_i`$ | Number of copies of particle $`i`$ after one resampling. |

| Abbreviation | Full form |
|---|---|
| MCL | Monte Carlo localization |
| LF | Likelihood field |
| AMCL | Adaptive MCL, the ROS localization node. Nav2 uses it. |
| EM | Expectation maximization |
| KS | Kolmogorov-Smirnov test |
| CI | Confidence interval (Wilson, 95 %) |
| RMSE | Root mean square error |

---

## 3. Core Architecture

### 3.1 Files and data flow

```mermaid
flowchart TD
    S["sampling.py<br/>uniform to normal"] --> M["motion.py<br/>odometry model"]
    W["world.py<br/>grid, ray casting, scanner, paths"] --> SM["sensor_models.py<br/>beam, likelihood field, EM"]
    W --> SC["mcl.make_scenario<br/>truth + odometry + scans"]
    M --> SC
    M --> F["mcl.MCL.step<br/>move, weight, resample, inject"]
    SM --> F
    R["resampling.py<br/>4 schemes, n_eff, exact variances"] --> F
    SC --> RF["mcl.run_filter<br/>errors, success, n_eff, timings"]
    F --> RF
    RF --> X["experiments.py<br/>3,400 runs, JSON, figures"]
    RF --> D["demo.py<br/>one run with knobs"]
    E["fundamentals/tsdf_mapping/esdf.py"] -.->|"same distance transform (test)"| W
    L["isaac-sim/lime_lab/mapping.py:142"] -.->|"Lime room grid"| W
```

### 3.2 Beam model versus likelihood field

Both models ask "does the scan fit the map at this pose?". They ask in two different ways.

```mermaid
flowchart LR
    subgraph Beam["beam model (L07 p9-11)"]
      B1["particle pose + beam angle"] --> B2["ray casting in the map<br/>about 40 cells per beam"]
      B2 --> B3["expected range z_exp"]
      B3 --> B4["mixture at z:<br/>hit + short + max + rand"]
    end
    subgraph LF["likelihood field (L07 p24-25)"]
      L1["particle pose + beam angle + z"] --> L2["end point of the beam"]
      L2 --> L3["one table lookup:<br/>distance d to the nearest obstacle"]
      L3 --> L4["z_hit N(d; 0, sigma) + z_rand / z_max"]
    end
    T["distance field, once per map<br/>scipy distance_transform_edt"] --> L3
```

| Property | Beam model | Likelihood field |
|---|---|---|
| Cost per particle and beam | Ray casting: grows with the range | One table lookup |
| Smoothness in the pose | Not smooth at edges and small objects (L07 p24) | Smooth (L07 p30) |
| Physics | Models the beam path, so it can model a person in front of a wall | Ignores the path. It "sees through" walls (L07 p30) |
| Max-range readings | A point mass at $`z_{max}`$ | A constant: no information |
| Measured (section 9.8) | 0.67 µs per particle and beam | 0.035 µs per particle and beam |

### 3.3 Default numbers

| Constant | Value | File | Source |
|---|---|---|---|
| Office map | 16 m x 10 m, 0.1 m cells, 7 rooms, 1 corridor | [`world.py:134`](world.py) | Ours |
| Scanner (office) | 180 beams over 360°, $`z_{max}`$ 8 m, noise 0.05 m, 2 % random readings | [`world.py:298`](world.py) | Ours |
| Scanner (Lime) | 360 beams, 3.5 m, noise 0.03 m, 1 % random | [`mcl.py:175`](mcl.py) | `isaac-sim/lime_lab/constants.py:83-87`; the 1 % is ours |
| Beams used by the filter | 30 (office, `MCLConfig` default), 60 (Lime, set in [`experiments.py`](experiments.py)) | [`mcl.py:41`](mcl.py) | Nav2 `max_beams: 60` (Lime config, line 27) |
| Step of the robot | 0.2 m (office), 0.1 m (Lime) | [`mcl.py:175`](mcl.py) | Ours |
| Filter odometry noise | (0.1, 0.1, 0.05, 0.05) | [`motion.py`](motion.py) `ALPHA_SHEET06` | Sheet 06 Ex 2a |
| LF model | $`z_{hit}`$ 0.5, $`z_{rand}`$ 0.5, $`\sigma_{hit}`$ 0.2 m | [`sensor_models.py:97`](sensor_models.py) | Lime Nav2 AMCL, `nav2_params.yaml:38-45` |
| Beam model | 0.8, 0.1, 0.05, 0.05; $`\sigma_{hit}`$ 0.2 m; $`\lambda`$ 0.5 / m | [`sensor_models.py:34`](sensor_models.py) | Ours |
| Resampling | systematic, when $`n_{eff} \lt N/2`$ | [`mcl.py:41`](mcl.py) | L09 p25, L15 p35 |
| Augmented MCL | $`\alpha_{slow}`$ 0.05, $`\alpha_{fast}`$ 0.5 | [`mcl.py:41`](mcl.py) | Ours; idea from L09 p66 |

The Nav2 file is `third_party/turtlebot3-lime-isaac-sim/ros2_ws/src/lime_isaac_bringup/config/nav2_params.yaml`.

---

## 4. Prerequisites

| Need | Value |
|---|---|
| Environment | pixi environment `pora`: Python 3.11, NumPy 2.4, SciPy 1.17, Matplotlib 3.11, pytest 9. |
| pixi | Install pixi (<https://pixi.sh>), or load it in your site file (template `tools/site.example.sh`). |
| Run flag | `pixi run --frozen`. Without `--frozen`, pixi tries a network fetch and fails. |
| GPU | None. |
| Course PDFs | Optional, for the page citations: `third_party/_web/freiburg_ss23/files/`. Private, not tracked. |
| Lesson before this one | The PoRA particle filter, [`ch13-particle-filter.md`](../../pora_solutions/_notes/ch13-particle-filter.md). |

---

## 5. Quickstart

1. Go to the repository root.

   ```bash
   cd "$(git rev-parse --show-toplevel)"
   ```

2. Load pixi.

   ```bash
   source tools/env.sh
   ```

3. Run the 53 tests. Each test checks one statement of this lesson.

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests
   ```

4. Run one global localization. It prints the error every 10 steps.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.mcl.demo
   ```

5. Submit all experiments. The job runs the tests first.

   ```bash
   tools/submit.sh slurms/mcl.sh
   ```

6. Read the log. Replace the job number by the number that `sbatch` printed.

   ```bash
   less "${IMV_LOGS:-logs}/mcl_26014148.out"
   ```

Demo output for the defaults (seed 2, 5000 particles, LF, global start), copied from a login node:

```text
world office, 150 steps, 5000 particles, lf, global start
 step  pos_err[m]  ang_err[deg]  n_eff/N  resampled  injected
    1       0.262           0.8    0.000       True         0
   11       0.125           0.2    0.412       True         0
   21       0.015           1.1    0.713      False         0
   31       0.018           1.0    0.758      False         0
   ...
  131       0.045           1.1    0.373       True         0
  141       0.033           0.5    0.627      False         0
success True  steps to converge 5  final error 0.092 m  resampled 53% of steps  20.7 ms per step
```

---

## 6. Stages 1 and 2: samplers and the motion model

Each stage below uses one loop: explanation, analogy, do, observe, teach back, gap check.

### Stage 1: Samplers (sheet 04 Ex 1)

A computer gives uniform numbers in [0, 1). A filter needs normal numbers.
Three recipes make them. Sum 12 uniforms (L06 p22). Use the Box-Muller formula (sheet 04 Ex 1). Throw darts and keep the hits under the curve (L06 p42-43).

**Analogy.** Twelve dice: their sum is almost bell-shaped. But it never goes beyond 12 or below 1.

**Equations.**

```math
\text{sample}(\textcolor{#bd601c}{b}) = \textcolor{#7d6cc4}{\tfrac{1}{2}}\sum_{i=1}^{12} \textcolor{#168874}{\text{rand}}(-\textcolor{#bd601c}{b}, \textcolor{#bd601c}{b}) \quad\text{(L06 p22)},\qquad x = \cos(2\pi \textcolor{#168874}{u_1})\sqrt{-2\ln \textcolor{#168874}{u_2}} \quad\text{(sheet 04 Ex 1)}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{b} &\quad \textcolor{#bd601c}{\textbf{standard deviation}\text{: spread of the normal numbers}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{2}} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: halves the spread }2b\text{ of the sum}}
\\ \textcolor{#168874}{\text{rand}} &\quad \textcolor{#168874}{\textbf{uniform draw}\text{: one random number in the interval }(-b, b)}
\\ \textcolor{#168874}{u_1} &\quad \textcolor{#168874}{\textbf{uniform number}\text{: sets the angle of a 2D normal point}}
\\ \textcolor{#168874}{u_2} &\quad \textcolor{#168874}{\textbf{uniform number}\text{: sets the radius of that point}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/06_sampling_monte_carlo.py`](../../interactive_math/foundations/06_sampling_monte_carlo.py).

Each $`\text{rand}(-b, b)`$ has variance $`b^2/3`$. Twelve of them, times $`1/4`$, give variance $`b^2`$. So $`b`$ is the standard deviation.
The rejection box $`[-5\sigma, 5\sigma] \times [0, f(0)]`$ of solution 04 accepts $`\text{erf}(5/\sqrt2)\sqrt{2\pi}/10 = 0.2507`$ of the darts.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests -k "twelve or box_muller or rejection or irwin"
```

**Observe.** Measured on one CPU node, one core:

| Sampler | Mean | Std | Excess kurtosis | KS p, $`10^4`$ samples | KS p, $`10^6`$ samples | $`P(\lvert x \rvert \gt4\sigma)`$ | µs per call | ns per sample, vectorized |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sum of 12 uniforms | -0.0004 | 1.0000 | -0.104 | 0.85 | 2.4e-7 | 1.7e-5 | 2.38 | 46.4 |
| Box-Muller | 0.0008 | 0.9994 | 0.005 | 0.53 | 0.35 | 7.6e-5 | 1.40 | 26.3 |
| rejection, box $`\pm 5\sigma`$ | -0.0001 | 0.9986 | -0.006 | 0.10 | 0.85 | 6.8e-5 | 9.01 | 58.9 |
| `Generator.normal` (NumPy) | - | - | - | - | - | - | 0.39 | 10.2 |
| Exact values | 0 | 1 | 0 (normal), -0.1 (12 uniforms) | - | - | 6.3e-5 (normal), 1.7e-5 (12 uniforms) | - | - |

The rejection sampler accepted 0.2522 of the proposals. The theory gives 0.2507.

![Samplers](figures/01_samplers.png)

**Teach back.** At $`10^4`$ samples, the KS test cannot tell the 12-uniform sampler from a normal. At $`10^6`$ samples it can. Why?
Answer: the largest CDF gap is 0.00234 (test `test_irwin_hall_and_normal_cdf_differ_by_at_most_0_0024`). The KS test detects a gap $`D`$ when $`1.63/\sqrt{n} \lt D`$, at $`n \gt5 \cdot 10^5`$.

**Gap check.** The 12-uniform sampler has no values beyond $`6\sigma`$. It has 3.7 times too little mass beyond $`4\sigma`$.
For a particle filter this is harmless. For a tail-risk estimate it is wrong.

### Stage 2: The odometry motion model (sheet 04 Ex 2, sheet 06 Ex 2a)

Odometry reports a move as three parts: turn $`\delta_{rot1}`$, drive $`\delta_{trans}`$, turn $`\delta_{rot2}`$ (L06 p11).
The real move differs. Each part gets a normal error. Its standard deviation grows with the size of the move (L06 p13).

**Analogy.** A person walks blindfolded. A small turn error at the start moves the end point sideways. That makes the banana shape (L06 p17).

**Equations.**

```math
\hat\delta_{rot1} = \textcolor{#168874}{\delta_{rot1}} + \textcolor{#bd601c}{\varepsilon}_{\textcolor{#bd601c}{\alpha_1}|\delta_{rot1}| + \textcolor{#bd601c}{\alpha_2}|\delta_{trans}|},\quad \hat\delta_{trans} = \delta_{trans} + \varepsilon_{\textcolor{#bd601c}{\alpha_3}|\delta_{trans}| + \textcolor{#bd601c}{\alpha_4}(|\delta_{rot1}| + |\delta_{rot2}|)},\quad \hat\delta_{rot2} = \delta_{rot2} + \varepsilon_{\alpha_1|\delta_{rot2}| + \alpha_2|\delta_{trans}|}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\delta_{rot1}} &\quad \textcolor{#168874}{\textbf{odometry reading}\text{: the first turn that the wheels report}}
\\ \textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{normal error}\text{: zero mean, the subscript is its standard deviation}}
\\ \textcolor{#bd601c}{\alpha_1} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: turn noise per radian turned}}
\\ \textcolor{#bd601c}{\alpha_2} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: turn noise per meter driven}}
\\ \textcolor{#bd601c}{\alpha_3} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: drive noise per meter driven}}
\\ \textcolor{#bd601c}{\alpha_4} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: drive noise per radian turned}}
\end{aligned}
```

Then each particle turns, drives straight and turns again with its noisy numbers. This gives its new pose.

```math
x' = x + \textcolor{#168874}{\hat\delta_{trans}}\cos(\textcolor{#3078db}{\theta} + \textcolor{#168874}{\hat\delta_{rot1}}),\quad y' = y + \hat\delta_{trans}\sin(\theta + \hat\delta_{rot1}),\quad \theta' = \theta + \hat\delta_{rot1} + \textcolor{#168874}{\hat\delta_{rot2}} \quad\text{(L06 p24)}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\hat\delta_{trans}} &\quad \textcolor{#168874}{\textbf{noisy drive}\text{: length of the straight move}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{heading}\text{: where the particle points before the move}}
\\ \textcolor{#168874}{\hat\delta_{rot1}} &\quad \textcolor{#168874}{\textbf{noisy first turn}\text{: sets the direction of the drive}}
\\ \textcolor{#168874}{\hat\delta_{rot2}} &\quad \textcolor{#168874}{\textbf{noisy second turn}\text{: the turn after the drive}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/03_odometry_motion_model.py`](../../interactive_math/robotics/03_odometry_motion_model.py).

The subscript of $`\varepsilon`$ is a standard deviation (L06 p15), not a variance as in some books.
The density form (L06 p16) returns $`p_1 p_2 p_3`$, one normal density per part.

Ours: $`p_1 p_2 p_3`$ is a density over the three motion parameters. Over the pose $`(x', y', \theta')`$ it needs a Jacobian:

```math
\textcolor{#7d6cc4}{p(x' \mid x, u)} = \frac{\textcolor{#7d6cc4}{p_1\, p_2\, p_3}}{\textcolor{#168874}{\hat\delta_{trans}}}, \qquad dx'\,dy'\,d\theta' = \hat\delta_{trans}\; d\hat\delta_{trans}\, d\hat\delta_{rot1}\, d\hat\delta_{rot2}.
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{p(x' \mid x, u)} &\quad \textcolor{#7d6cc4}{\textbf{pose density}\text{: integrates to 1 over the new pose}}
\\ \textcolor{#7d6cc4}{p_1\, p_2\, p_3} &\quad \textcolor{#7d6cc4}{\textbf{slide density}\text{: integrates to 1 over the motion parameters}}
\\ \textcolor{#168874}{\hat\delta_{trans}} &\quad \textcolor{#168874}{\textbf{noisy drive}\text{: Jacobian determinant from motion to pose}}
\end{aligned}
```

The reason: $`(x', y')`$ are polar coordinates around $`(x, y)`$ with radius $`\hat\delta_{trans}`$.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests -k "motion or pose_density or odometry or sheet04"
```

**Observe.**

![Motion model](figures/02_motion_model.png)

| Check | Measured | Expected |
|---|---:|---:|
| Sheet 04 Ex 2c, standard deviation of $`x'`$ and $`y'`$, the sheet's $`\alpha`$ | 0.248 m, 0.052 m | A banana along $`x`$ (figure, left) |
| The same with the $`\alpha`$ of solution 04 | 0.127 m, 0.028 m | About half: $`\alpha_1, \alpha_2`$ halve |
| Integral of $`p_1 p_2 p_3 / \hat\delta_{trans}`$ over the pose, $`u = (0.3, 2.0, 0.2)`$ | 1.000 | 1 |
| Integral of $`p_1 p_2 p_3`$ over the pose, same $`u`$ | 2.000 | $`\delta_{trans} = 2`$ |
| Total variation distance of 400,000 samples to ours, to the slide density; $`u = (0.3, 1.0, 0.2)`$, $`\alpha_3 = 0.3`$ | 0.006, 0.130 | 0 for the right density |
| Mean distance from the start: samples, slide density read as a pose density | 1.000 m, 1.105 m | 1.000 m |

**Teach back.** Sheet 04 Ex 2b: you call the model twice with the same input. Do you get the same pose?
Answer: no. Each call draws new noise (test `test_two_calls_with_the_same_input_give_different_poses`). The most likely pose is the noise-free one.

**Gap check.** A particle filter samples the motion model. It never evaluates the density. So the missing Jacobian does not hurt MCL.
It hurts when you evaluate $`p(x' \mid x, u)`$ as a pose density. Examples: the map-consistent model (L06 p44-45), or a likelihood of a known path.

---

## 7. Stages 3 and 4: the world and the sensor models

### Stage 3: World, ray casting, ground truth

The map is a grid. The robot drives along a random route through doors and the corridor.
The scanner measures in the TRUE world. The true world may hold people that the map does not show.

**Analogy.** A flashlight in a dark house. Each beam stops at the first wall. Its length is the range.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests -k "ray or distance_field or road_map or true_path or lime"
```

**Observe.** The ray caster crosses one cell border per loop for all rays at once (Amanatides-Woo traversal, [`world.py:240`](world.py)).
It agrees with ray marching in 1 mm steps to within 1 mm for 99 % of 400 random rays.
The distance field equals the brute-force nearest-obstacle distance for all 16,000 cells. It also equals [`esdf.esdf`](../tsdf_mapping/esdf.py) on a one-layer voxel grid.
The office route keeps 0.5 m from all walls. The true path needed 0 noise redraws in all runs.

**Teach back.** Why does the map need a "region" mask, not only "free" cells?
Answer: the Lime grid has free cells outside the room walls. Global localization must not put particles there.

**Gap check.** The truth follows the motion model of the filter, with smaller noise (0.05 against 0.1). Real wheels slip in other ways. Section 13 lists this.

### Stage 4: Sensor models (sheet 05; L07)

A sensor model gives a number to each particle: how likely is this scan from this pose?
The beam model follows each beam in the map. The likelihood field looks only at the end point of each beam.

**Analogy.** Beam model: you check that a dart flew the full path without hitting anything. Likelihood field: you only check how close the dart landed to the board.

**Equations.** Beams are independent given the pose (L07 p5-6): $`p(z \mid x, m) = \prod_{k=1}^{K} p(z_k \mid x, m)`$.

```math
\textcolor{#168874}{p(z \mid x, m)} = \prod_{k=1}^{\textcolor{#7d6cc4}{K}} \textcolor{#168874}{p(z_k \mid x, m)}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p(z \mid x, m)} &\quad \textcolor{#168874}{\textbf{scan likelihood}\text{: how well the pose explains the whole scan}}
\\ \textcolor{#7d6cc4}{K} &\quad \textcolor{#7d6cc4}{\textbf{number of beams}\text{: the filter uses only some of the beams}}
\\ \textcolor{#168874}{p(z_k \mid x, m)} &\quad \textcolor{#168874}{\textbf{beam likelihood}\text{: from the beam model or the likelihood field}}
\end{aligned}
```

The beam model writes each factor as a mix of four causes of a reading. Only the first $`z_{max}`$ is a weight.
Each other $`z_{max}`$ is the maximum range.

```math
p_{beam}(z_k) = \textcolor{#c05192}{z_{hit}}\,\eta\,\mathcal N(z_k; \textcolor{#3078db}{z_{exp}}, \textcolor{#bd601c}{\sigma_{hit}}^2) + \textcolor{#c05192}{z_{short}}\,\eta\,\lambda e^{-\lambda z_k}[z_k < z_{exp}] + \textcolor{#c05192}{z_{max}}[z_k = z_{max}] + \textcolor{#c05192}{z_{rand}}\tfrac{1}{z_{max}}[z_k < z_{max}] \quad\text{(L07 p9-11)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{z_{hit}} &\quad \textcolor{#c05192}{\textbf{hit weight}\text{: share of beams that hit the mapped obstacle}}
\\ \textcolor{#3078db}{z_{exp}} &\quad \textcolor{#3078db}{\textbf{expected range}\text{: range that ray casting finds in the map}}
\\ \textcolor{#bd601c}{\sigma_{hit}} &\quad \textcolor{#bd601c}{\textbf{hit spread}\text{: how wide the hit bell is}}
\\ \textcolor{#c05192}{z_{short}} &\quad \textcolor{#c05192}{\textbf{short weight}\text{: share of beams cut short by unmapped objects}}
\\ \textcolor{#c05192}{z_{max}} &\quad \textcolor{#c05192}{\textbf{max weight}\text{: share of beams with no echo}}
\\ \textcolor{#c05192}{z_{rand}} &\quad \textcolor{#c05192}{\textbf{random weight}\text{: share of random readings}}
\end{aligned}
```

The likelihood field scores only the end point of each beam. One table lookup gives its distance $`d_k`$ to the nearest obstacle.
Here $`z_{max}`$ is the maximum range.

```math
p_{LF}(z_k) = \textcolor{#c05192}{z_{hit}}\,\mathcal N(\textcolor{#bd601c}{d_k}; 0, \textcolor{#bd601c}{\sigma_{hit}}^2) + \textcolor{#c05192}{z_{rand}}/z_{max}, \qquad d_k = \text{distance field at the end point of beam } k \quad\text{(L07 p25)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{z_{hit}} &\quad \textcolor{#c05192}{\textbf{hit weight}\text{: share of end points near an obstacle}}
\\ \textcolor{#bd601c}{d_k} &\quad \textcolor{#bd601c}{\textbf{miss distance}\text{: from the end point to the nearest obstacle}}
\\ \textcolor{#bd601c}{\sigma_{hit}} &\quad \textcolor{#bd601c}{\textbf{hit spread}\text{: how far an end point may miss}}
\\ \textcolor{#c05192}{z_{rand}} &\quad \textcolor{#c05192}{\textbf{random weight}\text{: sets a floor, so no beam scores 0}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/04_beam_sensor_model.py`](../../interactive_math/robotics/04_beam_sensor_model.py).

Each $`\eta`$ makes its part integrate to 1 on $`[0, z_{max}]`$. Test `test_the_beam_model_is_a_probability_distribution` checks the sum.
L07 p9 writes $`b`$ for the variance of $`P_{hit}`$. L06 p15 writes $`b`$ for a standard deviation. Our code uses $`\sigma`$ for standard deviations only.

The course asks "how can we determine the model parameters?" (L07 p11-13). We fit them by EM on simulated scans.
Ours: the M-step maximizes the exact truncated likelihoods. The book's closed form ignores $`\eta`$, so its EM need not be monotone.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests -k "beam or likelihood or em_ or sheet05"
```

**Observe.**

![Sensor models](figures/03_sensor_models.png)

| Check (figure, right panels) | Beam | LF |
|---|---:|---:|
| Area of poses within 3 nats of the best pose (heading fixed) | 0.0125 m² | 0.0675 m² |
| Drop of the log likelihood for a 0.2 m shift | 19.7 nats | 6.8 nats |

EM fit of the beam mixture: 72,000 readings from 400 random poses. The true world has 25 unmapped people. EM stops after 12 iterations.

| Parameter | Fitted | Truth of the simulation |
|---|---:|---:|
| $`z_{hit}`$ | 0.858 | - |
| $`z_{short}`$ | 0.118 | People shorten beams. |
| $`z_{max}`$ | 0.000 | 0.7 % of the readings are max range. |
| $`z_{rand}`$ | 0.024 | 0.02 random readings |
| $`\sigma_{hit}`$ | 0.049 m | 0.05 m |
| $`\lambda_{short}`$ | 0.51 per m | - |

Why $`z_{max} = 0`$: a max-range reading occurs only where the map also predicts no echo. The hit part already explains it.

**Teach back.** Sheet 05 Ex 1b asks: is $`p(z \mid m)`$, plotted over all positions $`m`$, a probability density?
Answer: no. It is a density in $`z`$ for each fixed $`m`$. Over $`m`$ its integral is not 1 (it is a likelihood).
The same holds for $`p(z \mid x, m)`$ over the particles. That is why MCL normalizes the weights.

**Gap check.** Both models multiply $`K`$ beams as if they were independent. They are not: neighbor beams hit the same wall.
The product is too sharp ("overconfident", L07 p23). Section 9.2 tests wider and narrower $`\sigma_{hit}`$ and other beam counts.

---

## 8. Stages 5 and 6: resampling and MCL

### Stage 5: Resampling and n_eff (sheet 06 Ex 2c; L09 p23-25; L15 p31-36)

Resampling draws $`N`$ new particles from the old ones. Particle $`i`$ gets $`N_i`$ copies, on average $`N w_i`$.
All four schemes get the average right. They differ in the noise of $`N_i`$.

**Analogy.** A roulette wheel with one slot per particle. Multinomial: spin it $`N`$ times. Systematic: one spin of a wheel with $`N`$ equally spaced pointers (L09 p24).

**Equations.** Systematic resampling (L09 p25): $`u_1 \sim U(0, 1/N]`$, $`u_{j+1} = u_j + 1/N`$. Pick $`i`$ with $`c_{i-1} \lt u_j \le c_i`$.

```math
\textcolor{#168874}{u_1} \sim U(0, 1/\textcolor{#7d6cc4}{N}], \qquad u_{j+1} = u_j + 1/N, \qquad c_{i-1} \lt u_j \le \textcolor{#c05192}{c_i}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{u_1} &\quad \textcolor{#168874}{\textbf{first pointer}\text{: the only random number of a resampling}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{number of particles}\text{: the pointers lie }1/N\text{ apart}}
\\ \textcolor{#c05192}{c_i} &\quad \textcolor{#c05192}{\textbf{cumulative weight}\text{: end of the slot of particle }i}
\end{aligned}
```

Number of effective particles (L15 p34): $`n_{eff} = 1/\sum_i w_i^2`$. Resample when $`n_{eff} \lt N/2`$ (L15 p35).
This number is $`N`$ for equal weights and 1 when one particle has all the weight.

```math
n_{eff} = 1/\sum_i \textcolor{#c05192}{w_i}^2, \qquad n_{eff} \lt \textcolor{#7d6cc4}{N/2}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_i} &\quad \textcolor{#c05192}{\textbf{particle weight}\text{: normalized, so all weights sum to 1}}
\\ \textcolor{#7d6cc4}{N/2} &\quad \textcolor{#7d6cc4}{\textbf{threshold}\text{: resample when }n_{eff}\text{ is below it}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../interactive_math/robotics/08_particle_filter.py).

Ours: the exact variance of $`N_i`$ for each scheme ([`resampling.py:110`](resampling.py)), with $`f_i = N w_i - \lfloor N w_i \rfloor`$:

| Scheme | $`\text{Var}(N_i)`$ | Why |
|---|---|---|
| multinomial | $`N w_i (1 - w_i)`$ | Binomial count. |
| stratified | $`\sum_j p_{ij}(1 - p_{ij})`$, $`p_{ij}`$ = $`N \cdot`$ overlap of interval $`i`$ with stratum $`j`$ | One independent pointer per stratum. Only the two cut strata add variance. |
| systematic | $`f_i (1 - f_i)`$ | $`N_i`$ is $`\lfloor N w_i \rfloor`$ or one more. This is the smallest variance of any integer with mean $`N w_i`$. |
| residual | $`R\,\bar w_i(1 - \bar w_i)`$, $`R = N - \sum_k \lfloor N w_k \rfloor`$, $`\bar w_i = f_i / R`$ | Multinomial on the remainders only. |

From these follows, for each particle: systematic ≤ stratified ≤ multinomial, and systematic ≤ residual ≤ multinomial.
Stratified ≤ multinomial follows from the Cauchy-Schwarz inequality. Residual ≤ multinomial follows from the concavity of $`a(N - a)`$.
Stratified versus residual has no fixed order. The test checks all four orders on 300 random weight vectors.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests -k "scheme or variance or systematic or n_eff or equal_weights"
```

**Observe.** With 1,000 equal weights, multinomial resampling keeps only 63 % of the particles: $`1 - (1 - 1/N)^N \to 1 - 1/e`$.
The other three schemes keep all 1,000. Section 9.6 has the filter numbers.

**Teach back.** Why can resampling at every step hurt?
Answer: each resampling throws particles away (L15 p32-33). If nothing needs fixing, it only adds noise and loses diversity.

**Gap check.** Systematic resampling has the smallest variance for each count. That does not make every estimate better.
The counts of neighbor particles depend on each other. Douc, Cappé and Moulines (2005) give cases where systematic is worse than multinomial.

### Stage 6: MCL: tracking, global localization, kidnapping (sheet 06 Ex 2; L09 p26-66)

Put stages 2, 4 and 5 in a loop. For a known start, put the particles near it. For an unknown start, spread them over the free map.
Add random particles if someone can carry the robot away.

**Analogy.** A search party. At first the searchers spread over the whole town. Each clue sends more searchers to the places that fit.

**Equations.** Importance weight (L09 p22), with gating it multiplies over steps: $`w_t^{(i)} \propto w_{t-1}^{(i)}\, p(z_t \mid x_t^{(i)}, m)`$.

```math
\textcolor{#c05192}{w_t^{(i)}} \propto \textcolor{#c05192}{w_{t-1}^{(i)}}\, \textcolor{#168874}{p(z_t \mid x_t^{(i)}, m)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_t^{(i)}} &\quad \textcolor{#c05192}{\textbf{new weight}\text{: after scan }t\text{, normalized to sum 1}}
\\ \textcolor{#c05192}{w_{t-1}^{(i)}} &\quad \textcolor{#c05192}{\textbf{old weight}\text{: }1/N\text{ after a resampling, else carried over}}
\\ \textcolor{#168874}{p(z_t \mid x_t^{(i)}, m)} &\quad \textcolor{#168874}{\textbf{scan likelihood}\text{: how well particle }i\text{ explains scan }t}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../interactive_math/robotics/08_particle_filter.py).

Augmented MCL (Thrun, Burgard, Fox 2005, Table 8.3; idea on L09 p66): $`w_{slow} \mathrel{+}= \alpha_{slow}(\bar w - w_{slow})`$, $`w_{fast} \mathrel{+}= \alpha_{fast}(\bar w - w_{fast})`$.
Each particle becomes a random pose with chance $`\max(0, 1 - w_{fast}/w_{slow})`$.

```math
\textcolor{#3078db}{w_{slow}} \mathrel{+}= \textcolor{#c05192}{\alpha_{slow}}(\textcolor{#168874}{\bar w} - \textcolor{#3078db}{w_{slow}}), \qquad \textcolor{#3078db}{w_{fast}} \mathrel{+}= \textcolor{#c05192}{\alpha_{fast}}(\bar w - \textcolor{#3078db}{w_{fast}}), \qquad \textcolor{#c05192}{\max(0, 1 - \textcolor{#3078db}{w_{fast}}/\textcolor{#3078db}{w_{slow}})}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{w_{slow}} &\quad \textcolor{#3078db}{\textbf{slow average}\text{: long-term fit of the cloud}}
\\ \textcolor{#c05192}{\alpha_{slow}} &\quad \textcolor{#c05192}{\textbf{slow step size}\text{: averages the fit over many steps}}
\\ \textcolor{#168874}{\bar w} &\quad \textcolor{#168874}{\textbf{mean likelihood}\text{: fit of the cloud to the scan}}
\\ \textcolor{#3078db}{w_{fast}} &\quad \textcolor{#3078db}{\textbf{fast average}\text{: short-term fit of the cloud}}
\\ \textcolor{#c05192}{\alpha_{fast}} &\quad \textcolor{#c05192}{\textbf{fast step size}\text{: averages the fit over few steps}}
\\ \textcolor{#c05192}{\max(0, 1 - \textcolor{#3078db}{w_{fast}}/\textcolor{#3078db}{w_{slow}})} &\quad \textcolor{#c05192}{\textbf{injection chance}\text{: rises when the fit drops suddenly}}
\end{aligned}
```

Ours, and why:

| Choice | Why |
|---|---|
| $`\bar w`$ = predictive likelihood $`\sum_i w_i\, p(z \mid x_i)`$, then the $`K`$-th root | 30 beams give likelihoods near $`10^{-40}`$. The root gives a number per beam. |
| $`w_{slow}`$, $`w_{fast}`$ start at the first $`\bar w`$ | With the book's start at 0, $`w_{fast}/w_{slow}`$ starts at $`\alpha_{fast}/\alpha_{slow} = 10`$. It stays above 1 for about 90 steps: no injection then. |
| Injected particles get weight $`1/N`$ | In expectation the belief becomes $`(1 - p)\,bel + p\,`$ uniform. |
| A particle in a wall or outside the region gets weight 0 | The map-consistent approximation $`p(x' \mid m)\,p(x' \mid u, x)`$ of L06 p44-45. The slide warns it is not exact. |
| If no particle fits the map, start again globally | The filter has lost the robot. The counter `resets` records it. |
| Estimate = weighted mean near the heaviest 1 m bin | The plain mean of two modes lies between them, maybe in a wall (test `test_the_estimate_picks_the_heavier_of_two_modes`). |

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.mcl.demo --seed 1
```

```bash
pixi run --frozen -e pora python -m fundamentals.mcl.demo --seed 1 --sigma-hit 0.5 --beams 10
```

```bash
pixi run --frozen -e pora python -m fundamentals.mcl.demo --init tracking --kidnap-at 60 --injection augmented --particles 2000
```

**Observe.** Seed 0 (top row) converges. Seed 1 (bottom row) locks onto wrong places.
After the first scan, $`n_{eff}/N`$ is 0.00023 (seed 0) and 0.00026 (seed 1): about 1.2 effective particles of 5,000.

![Global localization](figures/04_global_localization.png)

**Teach back.** Why does seed 1 fail although 5,000 particles cover the map?
Answer: after one scan, about one particle holds all weight ($`n_{eff} \approx 1.3`$). Here that particle stands in the wrong room.
The next scans cannot move the cloud back: no particle remains near the truth. Only injection or a reset can fix it (section 9.2).

**Gap check.** A wider $`\sigma_{hit}`$ seems an easy fix. Section 9.2 shows otherwise. The rates for 0.1 m, 0.2 m and 0.5 m lie within the noise of 30 seeds.
A narrow model needs a particle within centimeters of the truth. A wide model also accepts look-alike places such as rooms B1 and B3.
AMCL changes $`N`$ during the run (KLD sampling). This lesson keeps $`N`$ fixed.

---

## 9. Measured results

Each row: 30 seeds unless stated. A seed fixes the route, the noise, the people and the scans. The filter has its own seed.
"Mean ± std" is over seeds. Success rates carry the 95 % Wilson interval. Times come from the pool runs, so other processes share the node.

### 9.1 Position tracking

Start: particles around the true start pose, standard deviation 0.2 m and 0.1 rad. 150 steps of 0.2 m.

| Model | $`N`$ | RMSE position (m) | RMSE heading (°) | Lost | ms per step |
|---|---:|---:|---:|---:|---:|
| LF | 100 | 0.034 ± 0.005 | 0.83 ± 0.12 | 0/30 | 0.5 |
| LF | 300 | 0.033 ± 0.005 | 0.81 ± 0.14 | 0/30 | 0.8 |
| LF | 1,000 | 0.032 ± 0.005 | 0.79 ± 0.12 | 0/30 | 1.9 |
| beam | 100 | 0.023 ± 0.004 | 0.48 ± 0.07 | 0/30 | 4.0 |
| beam | 300 | 0.018 ± 0.002 | 0.44 ± 0.05 | 0/30 | 8.0 |
| beam | 1,000 | 0.017 ± 0.001 | 0.42 ± 0.05 | 0/30 | 21.8 |

| Observation | Why |
|---|---|
| The beam model is twice as accurate: 0.017 m against 0.032 m. | Its likelihood peak is 5.4 times narrower (stage 4: 0.0125 m² against 0.0675 m²). |
| 100 particles already track. The filter loses no run. | Tracking needs particles near one pose only. |
| More particles help the beam model, but hardly the LF model. | The wide LF model limits the error, not the particle count. |
| LF is 11 times faster per step at 1,000 particles. | One table lookup per beam instead of a ray cast (section 9.8). |

### 9.2 Global localization

Start: particles uniform over the free cells, uniform heading. 200 steps.

| Model | $`N`$ | Success (95 % CI) | Steps to converge, median | Resets per run | ms per step |
|---|---:|---:|---:|---:|---:|
| LF | 1,000 | 50 % (33-67) | 36 | 1.53 | 1.9 |
| LF | 2,000 | 57 % (39-73) | 11 | 1.27 | 3.5 |
| LF | 5,000 | 87 % (70-95) | 9 | 0.80 | 8.6 |
| LF | 10,000 | 80 % (63-90) | 4 | 0.50 | 17.3 |
| beam | 1,000 | 67 % (49-81) | 36 | 1.60 | 21.5 |
| beam | 2,000 | 77 % (59-88) | 64 | 1.47 | 41.9 |
| beam | 5,000 | 83 % (66-93) | 7 | 0.67 | 112.5 |
| beam | 10,000 | 97 % (83-99) | 5 | 0.30 | 269.4 |

![Global localization versus particles](figures/05_global_localization.png)

Ablation with LF and 5,000 particles. The default row above has 87 % (CI 70-95): $`\sigma_{hit}`$ 0.2 m, 30 beams, map consistency, no injection.

| Change | Success (95 % CI) | Steps to converge, median |
|---|---:|---:|
| Augmented MCL | 100 % (89-100) | 10 |
| No map consistency | 57 % (39-73) | 0 |
| $`\sigma_{hit}`$ = 0.1 m | 70 % (52-83) | 8 |
| $`\sigma_{hit}`$ = 0.5 m | 73 % (56-86) | 9 |
| 10 beams | 77 % (59-88) | 7 |
| 60 beams | 83 % (66-93) | 7 |

| Observation | Why |
|---|---|
| Neither model is reliable below 5,000 particles. | After the first scan about one particle holds all weight. In the wrong room, the run fails (figure 04). |
| The beam model needs fewer particles. Per millisecond the LF model is cheaper. | LF with 10,000 particles: 80 % in 17 ms per step. Beam with 1,000: 67 % in 22 ms. The CIs overlap. |
| LF falls from 87 % to 80 % between 5,000 and 10,000 particles. | Noise. The two CIs overlap widely. 30 seeds cannot separate them. |
| Map consistency matters: 87 % against 57 %. The CIs do not overlap. | Without it, particles in walls keep their weight. The LF model "sees through" walls (L07 p30). |
| Augmented MCL succeeds in 30 of 30 runs. | Random particles rescue a run that locked onto a wrong place. |
| $`\sigma_{hit}`$ 0.1 m or 0.5 m, 10 or 60 beams: no change beyond the noise. | Our first probe on 12 seeds showed 92 % for 0.5 m and 10 beams. 30 seeds do not confirm it. |
| The median "0 steps" without map consistency is no merit. | It counts successful runs only: runs whose first particles happened to be near the truth. |

The first probe also used a looser limit of 0.3 m. Lesson: decide the seed count and the limits before you look.

### 9.3 Kidnapped robot

Start near the truth. After step 80 the robot jumps to a place more than 3 m away. The odometry reports no motion for that step.
200 steps, 2,000 particles. "Recovered" uses the success rule on the last 10 steps.

| Model | Injection | Recovered (95 % CI) | Steps to recover, median | RMSE before the kidnap (m) | Injected particles per run | Largest injection chance |
|---|---|---:|---:|---:|---:|---:|
| LF | none | 30 % (17-48) | 30 | 0.032 | 0 | 0 |
| LF | fixed 1 % | 30 % (17-48) | 40 | 0.031 | 4,006 | 0.01 |
| LF | fixed 5 % | 73 % (56-86) | 34 | 0.032 | 20,010 | 0.05 |
| LF | augmented | 93 % (79-98) | 13 | 0.032 | 12,483 ± 5,426 | 0.40 |
| beam | none | 47 % (30-64) | 46 | 0.016 | 0 | 0 |
| beam | augmented | 90 % (74-97) | 10 | 0.016 | 24,047 ± 11,927 | 0.70 |

![Kidnapped robot](figures/06_kidnap.png)

| Observation | Why |
|---|---|
| Without injection, 30 % (LF) and 47 % (beam) still recover. | Only through our reset rule. The lost cloud drives into walls, and the filter starts again. About 1.4 resets per run. |
| A fixed rate of 1 % does not help. 5 % helps (73 %). | 1 % gives 20 random particles per step over 130 m². Few land near the new pose. |
| Augmented MCL recovers in 93 % with fewer particles than the fixed 5 %. | It injects when the likelihood drops, up to 40 % of the particles at once. |
| Injection does not hurt tracking before the kidnap: 0.031-0.032 m in all LF rows. | Random particles carry little weight in the estimate. |

### 9.4 Unmapped people

People are 0.4 m x 0.4 m boxes in the true world only. Their centers stay 0.9 m or more from the path.
Tracking: 1,000 particles, 150 steps. The filter loses no run in any row.

| People | Beams shortened by > 0.2 m | RMSE LF (m) | RMSE beam (m) | RMSE beam without $`p_{short}`$ (m) |
|---:|---:|---:|---:|---:|
| 0 | 0 % | 0.032 ± 0.005 | 0.017 ± 0.001 | 0.017 ± 0.002 |
| 10 | 1.4 % | 0.034 ± 0.006 | 0.017 ± 0.002 | 0.017 ± 0.002 |
| 20 | 3.2 % | 0.035 ± 0.005 | 0.017 ± 0.002 | 0.017 ± 0.002 |
| 40 | 4.6 % | 0.038 ± 0.007 | 0.017 ± 0.002 | 0.018 ± 0.002 |

Global localization with 20 people and 5,000 particles: beam 87 % (70-95), LF 73 % (56-86). Without people: beam 83 %, LF 87 %.

![Unmapped people](figures/07_clutter.png)

| Observation | Why |
|---|---|
| The LF error grows by 18 % at 40 people. The beam error does not change. | A person in front of a wall gives an end point far from any mapped wall. LF has only $`z_{rand}`$ for it. |
| The $`p_{short}`$ part of the beam model changes nothing measurable here. | At 5 % shortened beams, $`z_{rand}`$ already absorbs the short readings. |
| In global localization, LF loses more with people than beam does. | A hint only: the CIs overlap. |

### 9.5 Lime room

The room is 6 m x 5 m with 0.05 m cells. The Lime scanner has 360 beams, 3.5 m range and 3 cm noise.
The filter uses 60 beams and 2,000 particles. It starts globally and drives 150 steps of 0.1 m along the Tutorial 14 tour.

| Model | Cone in the true world | Beams shortened by the cone | Success (95 % CI) | Steps to converge, median |
|---|---|---:|---:|---:|
| LF | no | - | 97 % (83-99) | 9 |
| LF | yes | 2.9 % | 90 % (74-97) | 6 |
| beam | no | - | 97 % (83-99) | 3 |
| beam | yes | 2.9 % | 97 % (83-99) | 3 |

![Lime room](figures/10_lime_room.png)

| Observation | Why |
|---|---|
| 2,000 particles suffice here. The office needs 5,000 to 10,000. | The Lime room has 30 m² of free floor. The office has about 130 m². |
| The cone changes nothing beyond the noise. | It shortens 2.9 % of the beams. |
| This is the AMCL setting of the Lime robot: LF, 0.2 m, 0.5 / 0.5, 60 beams. | `nav2_params.yaml:26-27`, `:38-45`. Nav2 also adapts $`N`$ between 500 and 2,000. |

### 9.6 Resampling ablation

Tracking: 200 particles (few, so that resampling matters), 150 steps, LF model, 30 worlds.
Monte Carlo spread: 10 worlds x 20 filter seeds. Global success: 5,000 particles, 30 worlds; each CI spans about ±13 points.

| Scheme | Gate | Steps with resampling | Count variance / $`N`$ | Distinct parents / $`N`$ | Monte Carlo spread (mm) | RMSE (m) | Global success |
|---|---|---:|---:|---:|---:|---:|---:|
| multinomial | always | 100 % | 0.991 | 0.519 | 9.2 ± 0.8 | 0.034 | 87 % |
| stratified | always | 100 % | 0.259 | 0.633 | 7.3 ± 0.7 | 0.033 | 83 % |
| systematic | always | 100 % | 0.148 | 0.669 | 7.1 ± 0.5 | 0.033 | 73 % |
| residual | always | 100 % | 0.401 | 0.612 | 7.9 ± 0.9 | 0.033 | 83 % |
| multinomial | $`n_{eff} \lt N/2`$ | 53 % | 0.985 | 0.406 | 8.8 ± 0.9 | 0.033 | 87 % |
| stratified | $`n_{eff} \lt N/2`$ | 52 % | 0.194 | 0.471 | 7.9 ± 0.8 | 0.033 | 77 % |
| systematic | $`n_{eff} \lt N/2`$ | 53 % | 0.118 | 0.490 | 7.8 ± 0.7 | 0.033 | 87 % |
| residual | $`n_{eff} \lt N/2`$ | 53 % | 0.299 | 0.456 | 8.1 ± 0.7 | 0.033 | 83 % |

![Resampling ablation](figures/08_resampling.png)

| Observation | Why |
|---|---|
| The count variance follows the order of stage 5: 0.99, 0.40, 0.26, 0.15. | The exact formulas, at each real resampling, averaged. |
| Systematic keeps the most distinct parents: 67 % against 52 %. | Low count variance: fewer good particles get 0 copies by chance. |
| Systematic lowers the Monte Carlo spread by 23 % against multinomial: 7.1 mm against 9.2 mm. | Less resampling noise enters the estimate. |
| The error to the truth does not change: 0.033-0.034 m. | The spread (7-9 mm) is small next to the error (33 mm). The model error dominates. |
| Gating halves the number of resamplings. It does not lower the spread here. | Gated resamplings meet more uneven weights: fewer distinct parents (0.49 against 0.67). |
| Global success: no scheme differs beyond the noise of 30 seeds. | All rates lie in 73-87 %. |

### 9.7 Cost of the study

| Item | Value |
|---|---|
| Filter runs | 3,400 (30 seeds per row; 10 x 20 for the Monte Carlo spread) |
| Wall time | 280 s on 32 workers of one CPU node (job 26014148) |
| CPU time of the runs | 8,296 s |
| Noise redraws of the true path near walls | 0 |

### 9.8 Runtime

Measured alone on the same node before the pool started. One core, median of 5 calls (2 for the largest).
The office map, one scan of 180 beams.

| Particles | Beams | LF (ms) | beam (ms) | beam / LF |
|---:|---:|---:|---:|---:|
| 100 | 30 | 0.16 | 3.86 | 24 |
| 300 | 30 | 0.34 | 7.36 | 22 |
| 1,000 | 30 | 1.04 | 19.97 | 19 |
| 3,000 | 30 | 3.06 | 59.17 | 19 |
| 10,000 | 30 | 9.98 | 229.01 | 23 |
| 1,000 | 10 | 0.39 | 8.50 | 22 |
| 1,000 | 60 | 1.95 | 36.67 | 19 |
| 1,000 | 180 | 5.44 | 99.21 | 18 |

| Particles | multinomial (ms) | stratified (ms) | systematic (ms) | residual (ms) | L09 p25 loop in Python (ms) |
|---:|---:|---:|---:|---:|---:|
| 1,000 | 0.081 | 0.036 | 0.032 | 0.054 | 0.259 |
| 10,000 | 0.968 | 0.299 | 0.279 | 0.445 | 2.464 |
| 100,000 | 14.01 | 3.26 | 3.06 | 5.83 | not run |

![Runtime](figures/09_runtime.png)

| Observation | Why |
|---|---|
| The beam model costs about 20 times more per particle and beam. | Ray casting crosses about 40 cells per beam. LF reads one cell. |
| Both models grow linearly in particles times beams. | Each particle and beam is one independent evaluation. |
| Multinomial is the slowest scheme: 14 ms at 100,000 particles. | It searches for unsorted random numbers, so the binary searches jump through memory. The others search sorted pointers. |
| The Python loop of L09 p25 is 9 times slower than NumPy at 10,000 particles. | Python overhead per pointer. The result is the same (test). |

---

## 10. Ours versus the course

| Item | Course | This lesson | Why |
|---|---|---|---|
| Order of the odometry numbers | $`u = \langle \delta_{rot1}, \delta_{rot2}, \delta_{trans} \rangle`$ (L06 p24, sheet 04 Ex 2) | $`(\delta_{rot1}, \delta_{trans}, \delta_{rot2})`$ | The order of the motion and of the data files (`ODOMETRY r1 t r2`). |
| Input of the samplers | Sheet 04 Ex 1 asks for the variance; solution 04 passes the standard deviation | Standard deviation `sigma` | One name, one meaning. |
| Histogram | Solution 04: `plt.hist(..., normed=True)` | `density=True` | Matplotlib 3.1 removed `normed`. |
| Sheet 04 Ex 2c noise | Sheet: $`\alpha`$ = (0.1, 0.1, 0.01, 0.01). Solution 04 code: (0.05, 0.05, 0.01, 0.01) | Both, in figure 02 | The solution plot does not match the sheet. |
| Symbol $`b`$ | L06 p15: standard deviation. L07 p9: variance | $`\sigma`$ = standard deviation everywhere | Avoid an error by a factor of $`\sigma`$. |
| Density form | $`p_1 p_2 p_3`$ (L06 p16) | Also `pose_density` = $`p_1 p_2 p_3 / \hat\delta_{trans}`$ | A pose density integrates to 1 over the pose (test). |
| Noise names | SS23: Q = motion noise, R = measurement noise (L10 p22). Sheet 09 calls the measurement noise $`Q_t`$ | `alpha`, `sigma_hit` | Names by role, not by letter. |
| Systematic resampling | Loop with `while u > c` (L09 p25, solution 06) | Vectorized `searchsorted` | Same indices for the same random number (test). |
| Resampling choice | Systematic, low variance (L09 p24) | Four schemes, exact variances, ablation | L09 p24 states "low variance" without numbers. |
| Kidnapping | Two ideas in words (L09 p66) | Fixed rate and augmented MCL, measured | The slide gives no algorithm and no numbers. |
| Beam parameters | "Learn from data" (L07 p12-15) | EM with exact truncation | Monotone EM (test). |
| Sensor values | Not given | Nav2 AMCL values of the Lime robot | A deployed configuration of this repo. |
| Data | Landmark data without ground truth (sheet 06) | Simulated scans with ground truth | Errors need the truth. |

---

## 11. Exercises (teach back, mapped to sheets 04-06)

Do each exercise first. Then compare with the answer, the test or the measured number.

| # | Sheet | Exercise | How to check |
|---|---|---|---|
| 1 | 04 Ex 1 | Time the three samplers one call at a time and vectorized. How much faster per sample is the vectorized code, and why? | Section 6, sampler table: about 50 times. Python call overhead dominates one call. |
| 2 | 04 Ex 1 | Find the smallest $`n`$ at which a KS test rejects the 12-uniform sampler at 1 %. | Predict $`n \approx (1.63/0.00234)^2 \approx 485{,}000`$. At $`10^6`$ samples we measured p = 2.4e-7. |
| 3 | 04 Ex 2c | Plot 5,000 samples with the sheet's $`\alpha`$ and with the solution's $`\alpha`$. Which one did solution 04 plot? | Figure 02, left. |
| 4 | 04 Ex 2 | Show that $`p_1 p_2 p_3`$ integrates to $`\delta_{trans}`$ over the pose. | `test_the_pose_density_integrates_to_one_and_the_slide_density_to_trans`. |
| 5 | 04 Ex 3 | Derive the circle center from two poses. Check your formula on 200 random arcs. | `test_sheet04_ex3_the_circle_center_from_two_poses_equals_the_one_from_the_velocities`. |
| 6 | 05 Ex 1a, c | Is the friend at home or at the university? With the prior 0.7 / 0.3? | 0.0114 against 0.0979; posterior home 0.214 (`test_sheet05_ex1_the_friend_is_more_likely_at_the_university`). |
| 7 | 05 Ex 2 | Write $`p(z \mid x, l)`$ for range and bearing. Then write the LF model as "range-only to the nearest wall". | Compare with `LikelihoodFieldModel.prob_from_distance`. |
| 8 | 06 Ex 2a | Write `sample_motion_model` for an array of particles, without a Python loop. | [`motion.py:72`](motion.py). |
| 9 | 06 Ex 2c | Implement stochastic universal sampling. Show that each count is $`\lfloor N w_i \rfloor`$ or one more. | `test_systematic_gives_floor_or_ceil_copies`. |
| 10 | 06 Ex 2 | Replace systematic by multinomial resampling in tracking with 200 particles. Predict the change of the Monte Carlo spread. | Section 9.6. |
| 11 | L09 p66 | Kidnap the robot at step 60. Which injection rate recovers, and what does it cost before the kidnap? | Section 9.3; `demo.py --kidnap-at 60`. |
| 12 | L07 p23 | Halve $`\sigma_{hit}`$, then double it. Predict the global success rate. Is 30 seeds enough to see a change? | Section 9.2, ablation table and its CI column. |

Sheet 06 Ex 1 (discrete Bayes filter) is already in the repo: `pora_solutions/ch11/discrete_bayes.ipynb`. Use it as a self-check only.

---

## 12. API/Interface

| Function | Input | Output |
|---|---|---|
| `sampling.sample_normal_twelve(rng, mu, sigma, size)` | Generator, mean, standard deviation, shape | Samples (Irwin-Hall of order 12) |
| `sampling.sample_normal_boxmuller(rng, mu, sigma, size)` | same | Exact normal samples |
| `sampling.sample_distribution(rng, f, b, f_max, size)` | Density, half-width, bound of `f` | `(samples, proposals)` |
| `motion.sample_motion_model_odometry(rng, poses, u, alpha, noise)` | Poses `(N, 3)`, `u = (rot1, trans, rot2)` | New poses `(N, 3)` |
| `motion.motion_model_odometry(x_next, u, x_prev, alpha)` | Pose pair | $`p_1 p_2 p_3`$ (L06 p16) |
| `motion.pose_density(x_next, u, x_prev, alpha)` | Pose pair | Density over the pose |
| `world.office_world()`, `world.lime_room_world(include_cone)` | none, bool | `Grid` |
| `world.cast_rays(grid, x, y, angle, max_range)` | Arrays that broadcast | Ranges |
| `world.Scanner(...).measure(rng, grid, pose)` | True world, true pose | One scan |
| `sensor_models.BeamModel(...).log_likelihood(grid, particles, z, angles)` | Map, particles, scan | Log likelihood per particle |
| `sensor_models.LikelihoodFieldModel(...).log_likelihood(...)` | same | same |
| `sensor_models.fit_beam_model(z, z_exp, init)` | Readings, expected ranges | Fitted `BeamModel`, log likelihood per iteration |
| `resampling.RESAMPLERS[name](rng, w)` | Weights | Indices of the chosen particles |
| `resampling.count_variance(w, scheme)` | Weights, scheme | Exact $`\text{Var}(N_i)`$ |
| `mcl.make_scenario(seed, world, n_steps, n_people, kidnap_at, cone)` | Settings | `Scenario`: map, true world, truth, odometry, scans |
| `mcl.run_filter(cfg, scenario, filter_seed, init)` | `MCLConfig`, scenario, `"global"` or `"tracking"` | Errors, success, $`n_{eff}`$, timings per step |

---

## 13. Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests on a login node | `pixi run --frozen -e pora python -m pytest -q fundamentals/mcl/tests` | 53 passed in about 15 s. |
| Smoke test on Slurm | `tools/submit.sh --export=ALL,QUICK=1 slurms/mcl.sh` | Job 26013756: 53 passed, 264 runs in 17 s. A quick run writes to `figures/quick/`. This README does not use those files. |
| Full run on Slurm | `tools/submit.sh slurms/mcl.sh` | Job 26014148: 53 passed, 3,400 runs, 280 s on 32 workers (8,296 CPU s). Job 26013939 gave the same numbers, except the times. |
| Style of this file | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py fundamentals/mcl/README.md` | 0 `long`. |

What did not run, or what the numbers do not show:

| Item | Status |
|---|---|
| Velocity motion model (L06 p27-39) | The tests check only the circle geometry of sheet 04 Ex 3. No velocity sampler, no $`\hat\gamma`$ term. |
| Real laser data | Not used. The Freiburg landmark data (sheet 06) has no ground truth. Our filter did not run on it. |
| Real robot, Isaac Sim | Not run. The Lime room here is the 2D ground-truth grid of `lime_lab`, not Isaac Sim LiDAR. |
| Moving people | Not simulated. People stand still during one run. |
| KLD sampling, adaptive $`N`$ (AMCL) | Not implemented. Not in the course. |
| Sonar, angle-dependent beam models (L07 p17-22) | Not implemented. |
| Map-consistent motion model as a density (L06 p44-45) | Only the weight-0 approximation in MCL. |
| Motion mismatch | The truth uses the same odometry model as the filter. Real slip differs; the tracking RMSE is optimistic. |
| Timing | Pool runs share a node. The table of section 9.8 runs alone, before the pool. |
