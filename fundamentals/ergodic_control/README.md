# Lesson: Ergodic Control (`fundamentals/ergodic_control/`)

Paper: Sun et al., "Ergodic Control and Controlled Diffusion for Robot Learning: Review and Tutorial", arXiv 2609.13295.
Local copy: [`research/ergodic_control_2609.13295.pdf`](../../research/ergodic_control_2609.13295.pdf).
Page numbers in this lesson are the printed page numbers. PDF page = printed page + 5.
Digest of the paper and of the sandbox: [`third_party/_digests/ergodic-control.md`](../../third_party/_digests/ergodic-control.md).

## 1. Overview

### 1.1 One-page summary

A normal controller drives the robot to one goal.
An ergodic controller gets a map that says how important each place is.
It drives so that the time in each place fits the importance of that place.
The paper says: the time averages along the trajectory equal the spatial averages under the target (page 28).

Analogy (ours): you water a garden with one hose.
Each bed needs water in proportion to its size.
You do not stand at the largest bed all day. You do not walk the same lane pattern over the lawn.
You move so that each bed gets its share.

The lesson has five stages. Each stage is one file with tests.

| Stage | Idea | File | Paper | Sandbox notebook, cells |
|---|---|---|---|---|
| 1. Metric | One number: how far the time shares of a path are from the target shares. | [`metric.py`](metric.py) | (4.1) to (4.7), pages 44-45 | `ergodic_metric.ipynb`, 2 to 15 |
| 2. SMC | One formula gives the next move. No plan. | [`smc.py`](smc.py) | (4.73) to (4.77), pages 67-68 | `smc_ergodic_control.ipynb`, 3 and 6 |
| 3. iLQR | Plan the whole path. Improve it many times. | [`trajopt.py`](trajopt.py) | (4.49) to (4.56), pages 60-62 | `ilqr_ergodic_control.ipynb`, 2, 4, 5, 13 |
| 4. HEDAC | Heat flows around obstacles. The robot walks uphill. | [`hedac.py`](hedac.py) | (4.82) to (4.95), pages 70-73 | `hedac_ergodic_control.ipynb`, 3, 6, 7 |
| 5. Search | The TurtleBot3 Lime searches its room for one object. | [`search.py`](search.py) | Section 6.1, pages 104-105 | none |

Measured on 2026-11-28, Slurm job 26015262, one CPU node (section 11 has all tables):

| Question | Answer |
|---|---|
| Metric after 180 s in an empty 6 m x 5 m room, single integrator, 10 seeds | SMC 0.0057, HEDAC 0.0056, iLQR 0.0007 |
| The same for the baselines | Lawnmower 0.31, random walk 0.45, greedy 0.51 |
| Reference: 900 independent samples of the target (theory) | 0.0011 |
| Lime room with obstacles: steps that an obstacle stopped, single integrator | HEDAC 0.8 %, SMC 29.7 % |
| Search with a perfect sensor: mean time to detect, 20 seeds | HEDAC 51 s, HEDAC with exp source 35 s, lawnmower 88 s |
| Search with a weak sensor (rate 0.5 per second) | HEDAC 73 s, HEDAC with exp source 68 s, lawnmower 151 s |

### 1.2 Quick reference

| Component | What it does | Code | Paper |
|---|---|---|---|
| Fourier basis | Cosine functions on a rectangle, their gradient and weights | [`metric.py:21`](metric.py) `FourierBasis` | (4.1), (4.2), (4.7) |
| Target coefficients | `c_k` from a grid, a density function or samples | [`metric.py:68`](metric.py), [`:74`](metric.py), [`:79`](metric.py) | (4.3), section 4.2 |
| Trajectory coefficients | `phi_k`: the time average of the basis along the path | [`metric.py:91`](metric.py) | (4.6) |
| Metric | `D = sum lam_k (phi_k - c_k)^2` | [`metric.py:102`](metric.py) `metric` | (4.7) |
| Metric gradient | The gradient of `D` for each path point | [`metric.py:118`](metric.py) `metric_gradient` | (4.55), (4.56) |
| Running average | Recursive update of `phi_k(t)` | [`metric.py:157`](metric.py) `CoverageStatistics` | (4.77) |
| SMC controller | Closed-form law for three robot models | [`smc.py:25`](smc.py) `SmcController` | (4.73), (4.74), (4.76) |
| Ergodic cost | Metric, effort, soft wall, soft limits, and their gradients | [`trajopt.py:38`](trajopt.py) `ErgodicCost` | (4.56); penalties ours |
| LQR step | Solves the LQR problem with `closed_loop.lqr.lqr_affine` | [`trajopt.py:127`](trajopt.py) `descent_direction` | (4.54) |
| iLQR loop | Descent direction, line search, repeat | [`trajopt.py:148`](trajopt.py) `ergodic_ilqr` | Pages 61-62 |
| Plan tracker | Feedback on the plan with `closed_loop.lqr.riccati_step` | [`trajopt.py:218`](trajopt.py) `PlanTracker` | Ours (PoRA section 3.2.2) |
| Wall-aware Laplacian | 5-point stencil, no flux through walls and obstacles | [`hedac.py:32`](hedac.py) `neumann_laplacian` | (4.91), (4.93) |
| HEDAC field | Coverage, source term, sparse LU solve, gradient | [`hedac.py:52`](hedac.py) `Hedac` | (4.83) to (4.95) |
| Robot models | Single integrator, double integrator, Lime differential drive | [`systems.py:30`](systems.py), [`:56`](systems.py), [`:90`](systems.py) | Page 68; Lime: ours |
| Simulation loop | Runs a controller, applies limits, stops at walls | [`systems.py:186`](systems.py) `simulate` | Ours |
| Lime room map | Occupancy grid of `lime_lab`, inflated with `esdf.cost_map` | [`maps.py:138`](maps.py) `lime_room` | Ours |
| Baselines | Lawnmower, random walk, greedy peak, path finder | [`baselines.py:90`](baselines.py), [`:167`](baselines.py), [`:186`](baselines.py), [`:23`](baselines.py) | Named on pages 32, 141 |
| Search model | Sensor disc with line of sight, belief update, detection curve | [`search.py:39`](search.py) `SearchTracker`, [`:130`](search.py) `run_search` | Idea: pages 104-105 |
| Experiments | E0 to E5 over 10 to 20 seeds, JSON and figures | [`experiments.py`](experiments.py) | Ours |
| Notebook runner | Runs the six sandbox notebooks without a change | [`verify_upstream.py`](verify_upstream.py) | Sandbox |

### 1.3 Source rule

The sandbox is under GPL-3.0 (`third_party/ergodic-control-sandbox/LICENSE`).
This lesson holds no notebook code and no adapted notebook code.
We wrote each function from the equations of the paper.
Each file names the paper equation and the notebook cell that shows the same idea.
Section 16 lists what is from the paper and what is ours.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| Target density `q` | A map with one number for each place. High number: spend much time here. It integrates to 1. |
| Time share | The part of the total time that the robot spent in a region. |
| Ergodic | The time share of each region equals the share of `q` in that region (page 28). |
| Ergodic metric | A number that is zero only for a perfect fit (Definition 3.5, page 29). |
| Normalized metric | The metric times the room area (ours). It equals the metric of the same problem on a unit square. |
| Coefficient | The mean of one cosine function under a distribution. |
| Horizon `T` | The length of the path in seconds. Here 180 s with steps of 0.2 s. |
| Free cell | A grid cell that the robot center may use. In the Lime room: more than 0.21 m from each obstacle. |
| Blocked step | A step that would leave the free cells. The simulation stops it; the robot slides on the wall. |
| Belief | The probability of the lost object for each cell. |
| Sensor footprint | The disc around the robot that the sensor sees. Here the radius is 0.40 m (our assumption). |

### 2.2 Symbols

The symbols are those of the paper. The notebooks swap `c_k` and `phi_k`.

| Symbol | Meaning | Paper |
|---|---|---|
| `s(t)`, `x` | Robot state at time `t`; a point of the task space | Page 26 |
| `f_k`, `h_k` | Basis function with index vector `k`; its normalizer | (4.1), (4.2) |
| `c_k`, `phi_k` | Coefficient of the target; coefficient of the trajectory | (4.3), (4.6) |
| `lam_k` | Weight `(1 + |k|^2)^(-(d+1)/2)` | (4.7) |
| `D` | The ergodic metric | (4.7) |
| `B(t)` | Direction vector of SMC | (4.74) |
| `a(t)`, `b(t)` | Gradient of the cost for state and control | (4.52), (4.53), (4.56) |
| `z(t)`, `v(t)` | Small change of the state path and of the controls | (4.49) |
| `psi`, `mu`, `k` | HEDAC potential, source term, diffusion coefficient | (4.87) |
| `sigma` | Width of the kernel that smooths the robot position | (4.82) |

## 3. Core Architecture

```mermaid
flowchart LR
  subgraph Repo["Reused parts of this repository"]
    LL["isaac-sim/lime_lab<br/>kinematics, constants, mapping"]
    CL["fundamentals/closed_loop<br/>lqr_affine, riccati_step,<br/>tracking_control, euler_step"]
    TS["fundamentals/tsdf_mapping<br/>esdf.cost_map"]
  end
  M["maps.py<br/>room, target density q"] --> F["metric.py<br/>coefficients c_k"]
  F --> S2["smc.py<br/>Stage 2"]
  F --> S3["trajopt.py<br/>Stage 3"]
  M --> S4["hedac.py<br/>Stage 4"]
  S2 --> SIM["systems.simulate<br/>limits, walls"]
  S3 --> SIM
  S4 --> SIM
  BL["baselines.py"] --> SIM
  SIM --> MEAS["metric.py<br/>phi_k, D"]
  SIM --> SE["search.py<br/>Stage 5"]
  MEAS --> EX["experiments.py<br/>JSON, figures"]
  SE --> EX
  LL --> M
  LL --> SIM
  TS --> M
  CL --> S3
  CL --> SIM
```

What we reuse, and what does not fit:

| Repository part | Use in this lesson | Reason |
|---|---|---|
| [`closed_loop/lqr.py`](../closed_loop/lqr.py) `lqr_affine` | Solves the LQR problem (4.54) of each iLQR iteration | It takes linear cost terms `q`, `r`: exactly `a(t)`, `b(t)`. |
| [`closed_loop/lqr.py`](../closed_loop/lqr.py) `riccati_step`, `tracking_control` | The plan tracker | The law `u = u_plan - K (x - x_plan)` of PoRA section 3.2.2. |
| [`closed_loop/systems.py`](../closed_loop/systems.py) `euler_step`, `linearize` | The step of each model; `linearize` checks our Jacobians in the tests | Same discrete model as the closed-loop lesson. |
| [`closed_loop/ilqr.py`](../closed_loop/ilqr.py) `ilqr` | Not used | Its cost is a fixed quadratic distance to one goal. The ergodic metric joins all time steps (page 62). |
| [`closed_loop/systems.py`](../closed_loop/systems.py) `unicycle` | Not used | Its input is the acceleration. The Lime base takes speed and turn rate. |
| [`closed_loop/mpc.py`](../closed_loop/mpc.py), [`flat_tracking.py`](../closed_loop/flat_tracking.py) | Not used | The lesson has no receding-horizon variant. The tracker uses LQR feedback. |
| [`isaac-sim/lime_lab/kinematics.py`](../../isaac-sim/lime_lab/kinematics.py) | `diff_drive_inverse`, `diff_drive_forward` | Each command gets the wheel-speed limit of the Lime. |
| [`isaac-sim/lime_lab/constants.py`](../../isaac-sim/lime_lab/constants.py) | Speed limits 0.35 m/s and 1.5 rad/s, robot radius 0.21 m | One source for the robot numbers. |
| [`isaac-sim/lime_lab/mapping.py`](../../isaac-sim/lime_lab/mapping.py) | `build_ground_truth_grid`: the occupancy grid of the room | The obstacle map of stages 4 and 5. |
| [`tsdf_mapping/esdf.py`](../tsdf_mapping/esdf.py) `cost_map` | Marks the cells inside the robot radius (cost 254) | Same inflation rule as the mapping lesson. |
| [`perception/nvblox_lab.py`](../../perception/nvblox_lab.py) | Not used | It builds 3D maps from depth frames. This lesson uses the exact 2D grid. |
| [`hardware/rebot_b601_dm/`](../../hardware/rebot_b601_dm/), [`gpu_physics/so101.py`](../gpu_physics/so101.py) | Not used | We did not do the arm application (surface inspection). See section 15. |

## 4. Prerequisites

| Need | Value |
|---|---|
| Environment A (all parts) | uv environment `$IMV_DATA/ergodic/venv`, Python 3.12, outside the repository |
| Environment B (lesson only) | pixi environment `pora` of the repository. It has NumPy, SciPy and Matplotlib. |
| Packages of the lesson code | NumPy, SciPy, Matplotlib. No GPU. |
| Packages of the sandbox notebooks | JAX (CPU), jaxlie, lqrax, plotly, pillow, requests, tqdm, nbclient, ipykernel, ffmpeg |
| Network | Only the notebook `hedac_ergodic_control.ipynb`: cell 5 downloads one image from `raw.githubusercontent.com`. |
| Lesson before this one | [`fundamentals/closed_loop/`](../closed_loop/README.md): LQR, iLQR, tracking |

Install environment A once, on a login node:

```bash
# Run from the repository root.
source tools/env.sh
V=$IMV_DATA/ergodic/venv
pixi exec uv venv --python 3.12 $V
pixi exec uv pip install --python $V/bin/python numpy scipy 'matplotlib<3.11' tqdm plotly pillow requests jax jaxlie lqrax nbclient nbformat ipykernel pytest mujoco imageio-ffmpeg
ln -sf "$($V/bin/python -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')" $V/bin/ffmpeg
```

## 5. Quickstart

Run each command from the repository root. Run `source tools/env.sh` first: it sets `IMV_DATA`.

1. Run the demo. It prints the numbers of the five stages and saves `figures/00_demo.png` (9 s on a compute node).

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m fundamentals.ergodic_control.demo
   ```

2. Run the 45 tests (about 21 s on a compute node).

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control
   ```

3. Submit the Slurm job. It runs the tests, the demo, the experiments and the six sandbox notebooks.

   ```bash
   tools/submit.sh slurms/ergodic_control.sh
   ```

4. Read the log of the job.

   ```bash
   ls -t "${IMV_LOGS:-logs}"/ergodic_control_*.out | head -1 | xargs tail -n 120
   ```

The same demo and tests run in the repository environment:

```bash
pixi run --frozen -e pora python -m fundamentals.ergodic_control.demo
```

Demo output in job 26015262 (seed 0, 180 s):

```text
Stage 1  metric of a robot that stands still: 1.321
         metric of 900 independent samples of the target (theory): 0.00148
Stage 2  SMC   single_integrator  metric 0.00732  path  62.9 m  0.037 ms per step
Stage 2  SMC   double_integrator  metric 0.00928  path  46.4 m  0.039 ms per step
Stage 2  SMC   lime_diff_drive    metric 0.02042  path  53.1 m  0.039 ms per step
Stage 3  iLQR  single_integrator  metric 1.022 -> 0.00092 in 88 iterations, 4.7 s, path 16.8 m
Stage 4  HEDAC Lime room with obstacles  metric 0.02032  blocked steps 42/900
Stage 4  SMC   Lime room with obstacles  metric 0.01765  blocked steps 99/900
Stage 5  search hedac_exp  mean time to detect   29.1 s  P(found after 360 s) 1.000
Stage 5  search lawnmower  mean time to detect   92.4 s  P(found after 360 s) 1.000
```

![Demo: four paths](figures/00_demo.png)

## 6. Stage 1: the ergodic metric

The metric is one number for a path and a target map.
Zero means: the time share of each region equals its share of the target.
A large value means: the robot spent its time in the wrong places.

**Analogy (ours).** Take two photos of the room and blur them.
Photo 1 shows the target map. Photo 2 shows where the robot was.
The metric compares the blurred photos. A strong blur keeps only large shapes.
The weight `lam_k` is the blur: coarse cosine shapes count much, fine shapes count little.

**Equations.** The room is a rectangle with sides `L_1`, `L_2` (page 44).
Each cosine function `f_k` is one shape on the room.
The target and the path each get one mean for each shape.

```math
f_k(x) = \textcolor{#7d6cc4}{\frac{1}{h_k}} \prod_i \cos\Big(\frac{k_i \pi}{\textcolor{#7d6cc4}{L_i}} x_i\Big) \quad (4.1) \qquad \textcolor{#168874}{c_k} = \int f_k\, \textcolor{#168874}{q}\, dx \quad (4.3) \qquad \textcolor{#3078db}{\phi_k} = \frac{1}{T}\int_0^T f_k\big(\textcolor{#3078db}{s(t)}\big)\, dt \quad (4.6)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{h_k}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: gives each cosine a norm of 1}}
\\ \textcolor{#7d6cc4}{L_i} &\quad \textcolor{#7d6cc4}{\textbf{side length}\text{: size of the room along axis } i}
\\ \textcolor{#168874}{c_k} &\quad \textcolor{#168874}{\textbf{target coefficient}\text{: mean of } f_k \text{ under the target}}
\\ \textcolor{#168874}{q} &\quad \textcolor{#168874}{\textbf{target density}\text{: where the robot should spend time}}
\\ \textcolor{#3078db}{\phi_k} &\quad \textcolor{#3078db}{\textbf{trajectory coefficient}\text{: time average of } f_k \text{ along the path}}
\\ \textcolor{#3078db}{s(t)} &\quad \textcolor{#3078db}{\textbf{robot state}\text{: the position at time } t}
\end{aligned}
```

The metric sums the weighted squared gaps between the two lists of means.

```math
D = \sum_k \textcolor{#c05192}{\lambda_k} (\textcolor{#3078db}{\phi_k} - \textcolor{#168874}{c_k})^2, \qquad \lambda_k = (1 + \lVert k \rVert^2)^{\textcolor{#7d6cc4}{-\frac{d+1}{2}}} \quad (4.7)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda_k} &\quad \textcolor{#c05192}{\textbf{weight}\text{: coarse shapes count more than fine shapes}}
\\ \textcolor{#3078db}{\phi_k} &\quad \textcolor{#3078db}{\textbf{trajectory coefficient}\text{: where the robot was}}
\\ \textcolor{#168874}{c_k} &\quad \textcolor{#168874}{\textbf{target coefficient}\text{: where the robot should be}}
\\ \textcolor{#7d6cc4}{-\tfrac{d+1}{2}} &\quad \textcolor{#7d6cc4}{\textbf{decay exponent}\text{: } d \text{ is the space dimension}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/18_ergodic_coverage.py`](../../interactive_math/robotics/18_ergodic_coverage.py).

The code uses 10 indices for each dimension: 100 coefficients.

**Do.**

```bash
"$IMV_DATA/ergodic/venv/bin/python" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control -k "basis or coefficient or metric or order or room_size"
```

**Observe.** Experiment E0 draws independent samples of the target and computes the metric (10 seeds).

| Samples N | Metric, mean +- std | Theory `sum(lam Var f) / N` |
|---:|---:|---:|
| 50 | 0.0377 +- 0.0346 | 0.0267 |
| 200 | 0.00875 +- 0.00576 | 0.00667 |
| 800 | 0.00180 +- 0.00084 | 0.00167 |
| 3,200 | 0.00033 +- 0.00015 | 0.00042 |
| 12,800 | 0.000082 +- 0.000056 | 0.000104 |
| 51,200 | 0.000032 +- 0.000027 | 0.000026 |

The slope of log(metric) against log(N) is -1.05.
So the metric falls as `1/N`, and the distance `sqrt(D)` falls as `1/sqrt(N)`.
A robot that stands still has a metric of 1.32 (demo, seed 0).

The number of coefficients sets the detail (equation (4.4), Figure 4.2 on page 46):

| Coefficients | 25 | 100 | 400 | 1,600 |
|---|---:|---:|---:|---:|
| Relative error of the rebuilt target density | 0.473 | 0.077 | 0.0065 | 0.0020 |

![E0: metric of independent samples, and reconstruction error](figures/01_metric.png)

**Teach back.**

| Question | Answer |
|---|---|
| The robot visits the same points in the opposite order. Does the metric change? | No. The metric sees where the robot was, not when (page 32). Test `test_the_time_order_of_the_points_does_not_matter`. |
| Why does the formula for `phi_k` have no integral over the room? | The path is a sum of Dirac deltas. The delta turns the space integral into a value at the robot (page 45). |
| Why do coarse shapes get a large weight? | The weights come from a Sobolev norm. It is robust against high-frequency noise (page 43). |
| You scale room, target and path by 2. Does the normalized metric change? | No. Test `test_normalized_metric_does_not_depend_on_the_room_size`. |

**Gap check.**

| Gap | Fact |
|---|---|
| A metric of zero | It needs infinite time (pages 89-90). For a finite path, compare with the `1/N` reference. |
| Fine detail | With 100 coefficients the metric cannot see detail below about 0.6 m in this room. |
| "Ergodic" is not "independent" | Close path points stay correlated. Independence needs mixing (Remark 3.3, page 29). |
| Rectangle only | The cosine basis needs a rectangle (page 93). Obstacles need stage 4. |
| The `1/N` formula | It is our derivation, with a test. The paper does not print it. |

## 7. Stage 2: SMC, the closed-form controller

The controller compares two lists: the target coefficients and the path coefficients up to now.
The difference says which shapes the robot has visited too little.
The controller moves in the direction that reduces the difference fastest. It does this at each step.

**Analogy (ours).** The room is a sand surface. The target digs holes where visits are missing.
The robot is a ball that rolls downhill. Each second of the ball fills the hole under it a little.
So the ball does not stay: when a hole is full, another hole is deeper.

**Equations.** Pages 67-68.
The vector `B` points where a move raises the metric fastest.

```math
B(t) = \sum_k \textcolor{#c05192}{\lambda_k} \big(\textcolor{#3078db}{\phi_k(t)} - \textcolor{#168874}{c_k}\big) \textcolor{#7d6cc4}{\nabla f_k\big(s(t)\big)} \quad (4.74)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda_k} &\quad \textcolor{#c05192}{\textbf{weight}\text{: coarse shapes count more than fine shapes}}
\\ \textcolor{#3078db}{\phi_k(t)} &\quad \textcolor{#3078db}{\textbf{trajectory coefficient}\text{: time average up to now}}
\\ \textcolor{#168874}{c_k} &\quad \textcolor{#168874}{\textbf{target coefficient}\text{: where the robot should be}}
\\ \textcolor{#7d6cc4}{\nabla f_k\big(s(t)\big)} &\quad \textcolor{#7d6cc4}{\textbf{basis slope}\text{: how } f_k \text{ changes at the robot}}
\end{aligned}
```

Each law gives a command of full size against `B`.
The double integrator also brakes with its velocity.

```math
\dot x = u:\quad \textcolor{#3078db}{u} = -\textcolor{#7d6cc4}{u_{max}} \frac{B}{\lVert B \rVert} \quad (4.73) \qquad\qquad \ddot x = u:\quad u = -u_{max} \frac{\textcolor{#c05192}{c}\,\textcolor{#3078db}{v} + B}{\lVert c\,v + B \rVert} \quad (4.76)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{u} &\quad \textcolor{#3078db}{\textbf{control input}\text{: speed (4.73) or acceleration (4.76)}}
\\ \textcolor{#7d6cc4}{u_{max}} &\quad \textcolor{#7d6cc4}{\textbf{limit}\text{: the largest speed or acceleration}}
\\ \textcolor{#c05192}{c} &\quad \textcolor{#c05192}{\textbf{damping weight}\text{: brakes the robot when it moves fast}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{velocity}\text{: the current speed of the robot}}
\end{aligned}
```

The paper gives no law for a differential-drive robot (page 77: "additional techniques required").
Our law: turn the heading toward `-B` and drive forward with the speed `v_max * max(0, cos(heading error))`.
The command then goes through the wheel-speed limit of `lime_lab`.

**Do.**

```bash
"$IMV_DATA/ergodic/venv/bin/python" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control -k smc
```

**Observe.** Experiment E1: empty 6 m x 5 m room, 180 s, 10 seeds. Each seed has a new target and a new start.

| Robot model | Metric | Target mass within 0.25 m of the path | Path | Compute for each step |
|---|---:|---:|---:|---:|
| Single integrator, 0.35 m/s | 0.0057 +- 0.0037 | 0.95 +- 0.02 | 63.0 m | 0.037 ms |
| Double integrator, 0.5 m/s^2 | 0.0078 +- 0.0070 | 0.90 +- 0.03 | 42.2 m | 0.039 ms |
| Lime differential drive | 0.0076 +- 0.0063 | 0.93 +- 0.04 | 52.9 m | 0.042 ms |

The weight `c` of the velocity term in (4.76) is a brake (experiment E5, double integrator, 10 seeds):

| `c` | 0.02 | 0.05 | 0.1 | 0.2 | 0.5 | 1.0 |
|---|---:|---:|---:|---:|---:|---:|
| Metric | 0.0098 | 0.0082 | 0.0078 | 0.0103 | 0.0195 | 0.0355 |
| Path (m) | 55.7 | 48.1 | 42.2 | 36.9 | 28.1 | 22.2 |

**Teach back.**

| Question | Answer |
|---|---|
| Why is SMC so fast? | Each step updates 100 running averages and evaluates one sum. The cost does not grow with time (page 68). |
| Why does the robot not leave the room? | The cosine basis has zero slope across the walls, so `B` has no part through a wall (page 72). |
| What does SMC do at a pillar? | It pushes against it. In the Lime room an obstacle stops 29.7 % of the steps (section 9). |
| Is the SMC path the best path for 180 s? | No. SMC plans no horizon (page 77). Stage 3 reaches a metric 8 times lower. |

**Gap check.**

| Gap | Fact |
|---|---|
| Scale of `B` | For the double integrator we multiply `B` by the room area, so `c` has one useful range. This is ours. |
| Differential drive | The steering law is ours. It has no optimality proof. |
| Equation (4.74) | The paper prints `phi_k(s(t))`. The text and (4.72) mean `phi_k(t)`. The code uses `phi_k(t)`. |

## 8. Stage 3: trajectory optimization with iLQR

SMC decides one step at a time. iLQR takes a complete path of 180 s.
It asks for each point: "does the metric fall if this point moves a little?"
Then it changes all controls together so that the robot can still drive the path. It repeats this.

**Analogy (ours).** SMC is a walker who picks each step on the way.
The iLQR method is an editor: it has the whole route on paper and revises it many times.

**Equations.** Pages 60-62.
The vector `a(t)` tells how the metric changes when the path point at `t` moves.

```math
a(t) = \textcolor{#7d6cc4}{\frac{2}{T}} \sum_k \textcolor{#c05192}{\lambda_k} (\textcolor{#3078db}{\phi_k} - \textcolor{#168874}{c_k}) \textcolor{#7d6cc4}{\nabla f_k\big(s(t)\big)} \quad (4.56)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{2}{T}} &\quad \textcolor{#7d6cc4}{\textbf{factor}\text{: from the square and the time average}}
\\ \textcolor{#c05192}{\lambda_k} &\quad \textcolor{#c05192}{\textbf{weight}\text{: coarse shapes count more than fine shapes}}
\\ \textcolor{#3078db}{\phi_k} &\quad \textcolor{#3078db}{\textbf{trajectory coefficient}\text{: time average over the whole path}}
\\ \textcolor{#168874}{c_k} &\quad \textcolor{#168874}{\textbf{target coefficient}\text{: where the robot should be}}
\\ \textcolor{#7d6cc4}{\nabla f_k\big(s(t)\big)} &\quad \textcolor{#7d6cc4}{\textbf{basis slope}\text{: how } f_k \text{ changes at the robot}}
\end{aligned}
```

Each iteration solves this LQR problem for a small change `v` of the controls.
The terms `a` and `b` are the cost gradients.

```math
\min_v \int_0^T a^\top z + b^\top v + \textcolor{#c05192}{\lVert z \rVert_Q^2} + \textcolor{#c05192}{\lVert v \rVert_R^2}\, dt \quad \text{subject to} \quad \dot z = \textcolor{#7d6cc4}{A z + B v},\ z(0) = 0 \quad (4.54)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lVert z \rVert_Q^2} &\quad \textcolor{#c05192}{\textbf{state penalty}\text{: weight } Q \text{ keeps the path change small}}
\\ \textcolor{#c05192}{\lVert v \rVert_R^2} &\quad \textcolor{#c05192}{\textbf{control penalty}\text{: weight } R \text{ keeps the control change small}}
\\ \textcolor{#7d6cc4}{A z + B v} &\quad \textcolor{#7d6cc4}{\textbf{linearized model}\text{: how control changes move the path}}
\end{aligned}
```

One iteration of our code:

```mermaid
flowchart LR
  U["controls u"] --> R["roll out the path<br/>trajopt.rollout"]
  R --> G["gradients a, b<br/>ErgodicCost (4.56)"]
  G --> L["LQR problem (4.54)<br/>closed_loop.lqr.lqr_affine"]
  L --> V["change v of the controls"]
  V --> LS["backtracking line search<br/>u + alpha v (page 61)"]
  LS --> U
```

Our cost adds three terms to the metric.
They are control effort, a soft wall, and a soft limit for speed and acceleration.
The weight of the limit term grows in three stages: 1, 10, 100.

**Do.**

```bash
"$IMV_DATA/ergodic/venv/bin/python" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control -k "lqr or ilqr or tracker"
```

**Observe.** Experiment E1, 10 seeds. "Simple start": the first guess is one slow straight line. "SMC start": the SMC path.

| Robot model | Start | Metric | Metric with 400 coefficients | Mass within 0.25 m | Path | Iterations | Plan time |
|---|---|---:|---:|---:|---:|---:|---:|
| Single integrator | simple | 0.0007 +- 0.0004 | 0.0024 | 0.79 | 15.6 m | 74 +- 12 | 3.8 s |
| Single integrator | SMC | 0.0023 +- 0.0014 | 0.0027 | 0.93 | 49.4 m | 48 +- 23 | 3.9 s |
| Double integrator | simple | 0.0007 +- 0.0005 | 0.0023 | 0.81 | 17.6 m | 74 +- 12 | 3.7 s |
| Double integrator | SMC | 0.0010 +- 0.0007 | 0.0020 | 0.89 | 29.2 m | 84 +- 8 | 4.7 s |
| Lime differential drive | simple | 0.0100 +- 0.0112 | 0.0138 | 0.63 | 15.1 m | 99 +- 17 | 6.8 s |
| Lime differential drive | SMC | 0.0029 +- 0.0028 | 0.0035 | 0.90 | 42.9 m | 83 +- 17 | 6.4 s |

What the numbers teach:

| Observation | Why |
|---|---|
| iLQR reaches 0.0007. SMC reaches 0.0057. | iLQR optimizes the whole horizon. SMC is greedy in time (pages 76-77). |
| The iLQR path is 4 times shorter than the SMC path. | The cost has an effort term, and 100 coefficients need no fine sweep. |
| The iLQR path covers less target mass (0.79 against 0.95). | The metric with 100 coefficients does not see fine detail. With 400 coefficients it is 0.0024. |
| The Lime with a simple start is poor (0.0100) and spreads much. | Local minima: the paper warns about them (pages 76, 83). The SMC start gives 0.0029. |
| The metric of an iLQR path is high until the end (figure below). | The plan fits the average of the full 180 s only. SMC is good at each time. |

The weights `Q` and `R` of (4.54) are "user-specified" (page 61). Experiment E4, single integrator, 10 seeds:

| `Q_z` | `R_v` | Metric | Iterations (limit 240) |
|---|---|---:|---:|
| 1e-3 | 1e-3 | 0.0007 +- 0.0004 | 74 +- 12 |
| 1e-4 | 1e-4 | 0.0010 +- 0.0008 | 53 +- 10 |
| 1e-4 | 1e-2 | 0.0011 +- 0.0004 | 41 +- 10 |
| 1e-2 | 1e-2 | 0.0084 +- 0.0063 | 226 +- 30 |
| 1e-2 | 1e-4 | 0.1129 +- 0.0972 | 144 +- 56 |

![E1: metric against time](figures/03_metric_vs_time.png)

![E1, seed 0: the paths of each method](figures/02_paths.png)

**Teach back.**

| Question | Answer |
|---|---|
| Why can `closed_loop.ilqr.ilqr` not solve this problem? | Its cost is a sum of terms for single time steps. The metric squares a time average: it joins all steps (page 62). |
| Which part of the closed-loop lesson solves (4.54)? | `lqr_affine`. Test `test_descent_direction_solves_the_lqr_problem_4_54` compares it with a dense solve. |
| Why does the plan need a tracker? | A replayed plan drifts after a small error. With feedback the end error is below 0.1 m. Test `test_plan_tracker_keeps_the_robot_on_the_plan`. |
| Why is the first guess important? | The problem is not convex. Different guesses end in different local minima (page 83). |

**Gap check.**

| Gap | Fact |
|---|---|
| Limits | The limits are soft penalties. The worst of the 60 plans is 4.6 % above a limit (Lime). The tracker then changes the metric by at most 1.8 %. |
| Obstacles | Our cost has no obstacle term. The paper adds safety with control barrier functions (pages 82-83). |
| Flow matching | The paper reads this iteration as flow matching (pages 64-67). We did not implement that view. |
| Time | A plan takes about 4 s to 7 s in NumPy. The SO(3) notebook of the sandbox uses the JAX solver `lqrax`. |

## 9. Stage 4: HEDAC, coverage around obstacles

Mark the cells that still need visits with heat. Much heat where the target is high and visits are few.
The heat spreads through free space. It cannot pass a wall.
The robot walks uphill in the heat. The heat came around the obstacle, so the uphill way leads around it too.

**Analogy (ours).** Somebody cooks in the kitchen. The smell goes through open doors, not through walls.
A dog follows the stronger smell. It reaches the kitchen through the doors.

**Equations.** Pages 70-73.
The source `mu` heats the places that still need visits.
The heat spreads into the potential `psi`.

```math
\textcolor{#bd601c}{e} = (\textcolor{#168874}{K_\sigma * q}) - \textcolor{#3078db}{c_\sigma} \quad (4.83) \qquad \mu = \textcolor{#bd601c}{\max(e, 0)^2} \quad (4.88) \qquad \textcolor{#7d6cc4}{k} \Delta \psi - \psi + \mu = 0 \quad (4.87) \qquad \textcolor{#7d6cc4}{n \cdot \nabla \psi = 0} \text{ on walls} \quad (4.90)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e} &\quad \textcolor{#bd601c}{\textbf{coverage error}\text{: target share minus robot share}}
\\ \textcolor{#168874}{K_\sigma * q} &\quad \textcolor{#168874}{\textbf{smoothed target}\text{: target density blurred by the kernel}}
\\ \textcolor{#3078db}{c_\sigma} &\quad \textcolor{#3078db}{\textbf{smoothed coverage}\text{: blurred time share of the robot}}
\\ \textcolor{#bd601c}{\max(e, 0)^2} &\quad \textcolor{#bd601c}{\textbf{heat source}\text{: only missing visits make heat}}
\\ \textcolor{#7d6cc4}{k} &\quad \textcolor{#7d6cc4}{\textbf{diffusion coefficient}\text{: how far the heat spreads}}
\\ \textcolor{#7d6cc4}{n \cdot \nabla \psi = 0} &\quad \textcolor{#7d6cc4}{\textbf{wall condition}\text{: no heat flows through a wall}}
\end{aligned}
```

The code builds the 5-point Laplacian (4.91) on the free cells of the map.
A neighbor cell that is a wall or an obstacle adds no flux (4.93).
The matrix `I - k L` gets one sparse LU factorization. Each step is one solve (4.94), (4.95).

The obstacle map is the occupancy grid of the Lime room (`lime_lab.mapping.build_ground_truth_grid`, cells of 0.05 m).
`tsdf_mapping.esdf.cost_map` closes the cells within the robot radius of 0.21 m.

Sign: equation (4.86) prints `s' = -grad psi`.
With (4.87) as printed, `psi` is largest where visits are missing.
So the robot must move along `+grad psi`. The notebook code does this too (cell 7).
Test `test_hedac_moves_up_the_potential`: `+grad psi` gives a metric below 0.1; `-grad psi` gives more than 20 times that.

**Do.**

```bash
"$IMV_DATA/ergodic/venv/bin/python" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control -k "hedac or laplacian or heat or potential"
```

**Observe.** Experiment E2: Lime room with pillar, crate and divider, 180 s, 10 seeds.

| Method | Robot model | Metric | Steps that an obstacle stopped | Mass within 0.25 m |
|---|---|---:|---:|---:|
| HEDAC, `k` = 0.3 m^2 | Single integrator | 0.0049 +- 0.0027 | 0.8 % | 0.94 |
| HEDAC, `k` = 0.3 m^2 | Lime | 0.0093 +- 0.0060 | 2.2 % | 0.93 |
| SMC (knows no obstacle) | Single integrator | 0.358 +- 0.675 | 29.7 % | 0.82 |
| SMC (knows no obstacle) | Lime | 0.067 +- 0.098 | 20.3 % | 0.86 |
| Lawnmower | Lime | 0.274 +- 0.099 | 4.2 % | 0.90 |
| Random walk | Lime | 0.424 +- 0.345 | 0.7 % | 0.64 |
| Greedy peak | Lime | 0.549 +- 0.218 | 0.0 % | 0.20 |

The diffusion coefficient `k` sets how far the heat reaches (page 72). Metric, mean of 10 seeds:

| `k` (m^2) | 0.01 | 0.03 | 0.1 | 0.3 | 1 | 3 |
|---|---:|---:|---:|---:|---:|---:|
| Single integrator | 0.0159 | 0.0097 | 0.0070 | 0.0049 | 0.0049 | 0.0053 |
| Lime | 0.0194 | 0.0166 | 0.0075 | 0.0093 | 0.0064 | 0.0082 |

One step of HEDAC costs 1.0 ms on a grid of 9,516 free cells. One step of SMC costs 0.04 ms.

![E2: paths in the Lime room, and the sweep of k](figures/05_obstacles.png)

**Teach back.**

| Question | Answer |
|---|---|
| What does a small `k` do? | The heat stays near its source. The robot sees only near targets. The metric is 3 times higher at `k` = 0.01. |
| Why is the source `max(e, 0)^2` and not `e`? | A negative source would push the robot away from visited places. The paper calls this a weak point of SMC (page 72). |
| Why is the matrix factorized only once? | The matrix holds the grid and the walls. Only the right side changes with time (page 73). |
| Why does HEDAC still have blocked steps? | The robot moves 7 cm in one step, and the code interpolates the gradient. The guard of `simulate` stops the step. |

**Gap check.**

| Gap | Fact |
|---|---|
| Curved walls | We use finite differences on a grid. The paper recommends finite elements for curved walls (pages 74-75). |
| Robot dynamics | HEDAC fits first-order models (page 77). For the Lime we add the heading law of stage 2. |
| Metric against time | HEDAC does not minimize the Fourier metric. Its metric curve moves up and down more than that of SMC. |
| Map | The grid is the exact room. We did not test a map from sensor data (for example an nvblox ESDF slice). |

## 10. Stage 5: the Lime searches its room

Somebody lost an object in the room. A belief map says where it probably is.
The robot sees a disc of 0.40 m around it. Walls block the view.
Which driving strategy finds the object soonest?

**Analogy (ours).** You lost your keys. You think: 60 % kitchen, 30 % hall, 10 % somewhere else.
The lawnmower searches each room wall to wall, the kitchen maybe last.
The greedy searcher runs to the most probable spot first.
The ergodic searcher spends its time in proportion to the belief, and it still visits each place.

**Model.** All parts are ours. The paper describes this use of ergodic control (pages 104-105).

| Part | Value | Source |
|---|---|---|
| Room | Lime room, 6 m x 5 m, pillar, crate, divider | `lime_lab.mapping.build_ground_truth_grid` |
| Robot | Kinematic Lime: 0.35 m/s, 1.5 rad/s, wheel-speed limit, radius 0.21 m | `lime_lab.constants`, `lime_lab.kinematics` |
| Start | Position (0, 0), heading 0 | Our choice |
| Belief | Three Gaussian hot spots (sigma 0.25 m to 0.55 m) plus a flat share of 15 % | [`search.py:89`](search.py) `random_belief` |
| Object | One draw from the belief for each seed | [`experiments.py:247`](experiments.py) `search_task` |
| Sensor | Disc of 0.40 m with line of sight. Perfect, or detection rate 0.5 per second in view. | [`search.py:34`](search.py) `Sensor` (assumed numbers) |
| Belief update | After `tau` seconds in view with no detection: belief times `exp(-rate * tau)` | [`search.py:82`](search.py) `posterior` |
| Target of HEDAC | For each free cell: the belief mass inside the sensor disc | [`maps.py:212`](maps.py) `detection_density` |
| Mean time to detect | Integral of `1 - P(found by t)` up to 400 s. Exact for the belief; no object sample. | [`search.py:130`](search.py) `run_search` |

Search strategies:

| Name | Rule |
|---|---|
| `hedac` | HEDAC with the source (4.88). The target does not change. |
| `hedac_exp` | HEDAC with the source (4.89), `mu = q exp(-g c)`, where `g` = rate times disc area (ours). |
| `lawnmower` | Lanes with a distance of at most 0.72 m (1.8 sensor radii), around obstacles, then back. |
| `greedy` | Drive to the best cell of the current belief. Pick a new cell each 2 s. |
| `random_walk` | Random heading changes. |

**Do.**

```bash
"$IMV_DATA/ergodic/venv/bin/python" -m pytest -q -p no:cacheprovider fundamentals/ergodic_control -k "search or sensor or belief or navigator"
```

**Observe.** Experiment E3: 20 seeds, 400 s. "Saved" is the paired difference to the lawnmower on the same seed.

Perfect sensor (the first look detects):

| Strategy | Mean time to detect | Saved against lawnmower | Wins | P(found after 400 s) | Time of the drawn object |
|---|---:|---:|---:|---:|---:|
| `hedac_exp` | 35.1 +- 7.4 s | 53.3 +- 21.2 s | 20/20 | 1.000 | 37 +- 43 s, found 20/20 |
| `hedac` | 51.3 +- 4.4 s | 37.1 +- 18.4 s | 20/20 | 0.957 | 51 +- 93 s, found 19/20 |
| `greedy` | 51.5 +- 11.4 s | 36.9 +- 22.9 s | 19/20 | 0.990 | 64 +- 114 s, found 19/20 |
| `lawnmower` | 88.4 +- 17.8 s | 0 | - | 1.000 | 71 +- 47 s, found 20/20 |
| `random_walk` | 145.4 +- 65.5 s | -57.0 +- 58.8 s | 2/20 | 0.895 | 163 +- 137 s, found 16/20 |

Weak sensor (detection rate 0.5 per second in view):

| Strategy | Mean time to detect | Saved against lawnmower | Wins | P(found after 400 s) |
|---|---:|---:|---:|---:|
| `hedac_exp` | 68.1 +- 11.0 s | 82.6 +- 14.2 s | 20/20 | 0.976 |
| `hedac` | 72.6 +- 6.5 s | 78.0 +- 11.7 s | 20/20 | 0.928 |
| `greedy` | 74.6 +- 11.2 s | 76.1 +- 15.1 s | 20/20 | 0.953 |
| `lawnmower` | 150.7 +- 9.8 s | 0 | - | 0.929 |
| `random_walk` | 188.0 +- 59.6 s | -37.4 +- 56.0 s | 7/20 | 0.814 |

A failed search counts as 400 s in the "time of the drawn object".

![E3: search in the Lime room](figures/06_search.png)

**Teach back.**

| Question | Answer |
|---|---|
| Why does the lawnmower lose on average? | It ignores the belief. It reaches the hot spots late: half of the belief mass after 90 s, HEDAC after 22 s. |
| What is the lawnmower good at? | It sees the whole room after one sweep, with a known end time. With a perfect sensor it finds each object. |
| Why does `hedac` leave 4.3 % of the belief unseen after 400 s? | It keeps the time shares in proportion to the target. It goes back to hot spots. Full coverage comes only in the limit (page 32). |
| Why does the exp source help? | Its source falls to zero where the sensor has looked long. This is the form of the belief after "no detection". |
| Is greedy a bad strategy here? | No. The belief update removes a peak that the sensor has seen, so greedy moves on. The paper warns about greedy search that stays at local features (page 32). |

**Gap check.**

| Gap | Fact |
|---|---|
| Sensor | We assumed the radius and the rate. Nobody measured them on the Lime camera or LiDAR. |
| Simulator | Kinematic model. No Isaac Sim run, no wheel slip, no localization error. |
| Map and belief | The robot knows the exact map. The belief is correct: the object is a draw from it. |
| Exp source | The link between (4.89) and the belief update is ours. The paper does not state it. |
| Moving object | Not modeled. The paper treats moving targets (page 105). |

## 11. Measured results

Run: Slurm job 26015262, 2026-11-28, one CPU node, 32 processes, 46.8 s for 710 runs.
Seeds: 0 to 9 (E1, E2, E4, E5) and 0 to 19 (E3).
Each seed sets the target mixture, the start position and the start heading.

The job writes two result files:

| File | Size | Content |
|---|---:|---|
| [`figures/ergodic_results.json`](figures/ergodic_results.json) | 116 kB | Statistics of each group of runs. It holds no single run. |
| [`figures/ergodic_results.paths.npz`](figures/ergodic_results.paths.npz) | 80 kB | The 25 seed-0 paths of figures 02, 05 and 06 |

| Key of the JSON file | Content |
|---|---|
| `meta`, `config` | Node, job, package versions, and each parameter of the run |
| `E0` | The two tables of section 6 |
| `summary.E1` to `summary.E5` | Mean, standard deviation and count for each group of runs; one value for each seed (`metric_by_seed`, `expected_time_by_seed`) |
| `summary.E1`, `summary.E2`, `summary.E3` | Also the mean curves against time (figures 03 and 06) |
| `summary.times` | The times of the curves: steps of 5 s |
| `summary.E3_paired` | The paired difference to the lawnmower |
| `paths` | Name, seed and final numbers of each saved path |

The `.npz` file holds one `int16` array for each name in `paths`. Shape: (points, 2). Unit: 1 mm.
The option `--figures-only` draws figures 01 to 07 again from the two files.
Test `test_result_files_hold_statistics_and_the_drawn_paths` checks the format of the two files.

E1, empty room, 180 s, steps of 0.2 s, 10 seeds. Metric: normalized, 100 coefficients.

| Robot model | Method | Metric | Mass within 0.25 m | Path (m) | Compute |
|---|---|---:|---:|---:|---:|
| Single integrator | SMC | 0.0057 +- 0.0037 | 0.95 +- 0.02 | 63.0 | 0.037 ms/step |
| Single integrator | iLQR, simple start | 0.0007 +- 0.0004 | 0.79 +- 0.02 | 15.6 | 3.8 s/plan |
| Single integrator | iLQR, SMC start | 0.0023 +- 0.0014 | 0.93 +- 0.02 | 49.4 | 3.9 s/plan |
| Single integrator | HEDAC | 0.0056 +- 0.0049 | 0.95 +- 0.01 | 63.0 | 1.18 ms/step |
| Single integrator | Lawnmower | 0.308 +- 0.124 | 0.82 +- 0.01 | 63.0 | 0.040 ms/step |
| Single integrator | Random walk | 0.451 +- 0.340 | 0.60 +- 0.23 | 63.0 | 0.014 ms/step |
| Single integrator | Greedy peak | 0.512 +- 0.159 | 0.15 +- 0.04 | 2.2 | 0.006 ms/step |
| Double integrator | SMC | 0.0078 +- 0.0070 | 0.90 +- 0.03 | 42.2 | 0.039 ms/step |
| Double integrator | iLQR, simple start | 0.0007 +- 0.0005 | 0.81 +- 0.02 | 17.6 | 3.7 s/plan |
| Double integrator | iLQR, SMC start | 0.0010 +- 0.0007 | 0.89 +- 0.02 | 29.2 | 4.7 s/plan |
| Double integrator | Lawnmower | 0.330 +- 0.136 | 0.73 +- 0.02 | 60.6 | 0.041 ms/step |
| Double integrator | Random walk | 0.390 +- 0.145 | 0.59 +- 0.12 | 58.1 | 0.016 ms/step |
| Double integrator | Greedy peak | 0.520 +- 0.152 | 0.18 +- 0.05 | 2.6 | 0.007 ms/step |
| Lime | SMC | 0.0076 +- 0.0063 | 0.93 +- 0.04 | 52.9 | 0.042 ms/step |
| Lime | iLQR, simple start | 0.0100 +- 0.0112 | 0.63 +- 0.11 | 15.1 | 6.8 s/plan |
| Lime | iLQR, SMC start | 0.0029 +- 0.0028 | 0.90 +- 0.03 | 42.9 | 6.4 s/plan |
| Lime | HEDAC | 0.0074 +- 0.0107 | 0.95 +- 0.01 | 54.9 | 1.20 ms/step |
| Lime | Lawnmower | 0.330 +- 0.135 | 0.72 +- 0.02 | 59.6 | 0.042 ms/step |
| Lime | Random walk | 0.459 +- 0.259 | 0.54 +- 0.18 | 54.2 | 0.016 ms/step |
| Lime | Greedy peak | 0.509 +- 0.154 | 0.16 +- 0.05 | 2.2 | 0.006 ms/step |

Reference: 900 independent samples of the target give a metric of 0.0011 (theory, mean of the 10 targets).
HEDAC has no law for the double integrator (page 77).
The lawnmower sweep uses as many lanes as the path budget of 180 s allows.

Paired comparison: one seed gives the same target and the same start to each method.
Source: the list `metric_by_seed` of each E1 group in the JSON file.

| Robot model | Comparison | Seeds with the lower metric |
|---|---|---:|
| Single integrator | iLQR, simple start, against SMC | 10 of 10 |
| Single integrator | HEDAC against SMC | 6 of 10 |
| Double integrator | iLQR, simple start, against SMC | 10 of 10 |
| Lime | iLQR, SMC start, against SMC | 10 of 10 |
| Lime | iLQR, simple start, against SMC | 6 of 10 |
| Lime | HEDAC against SMC | 7 of 10 |
| All three models | Each ergodic method against each baseline | 10 of 10 |

The largest metric of an ergodic run is 0.039. The smallest metric of a baseline run is 0.092.

![E1: summary bars](figures/04_summary.png)

Control effort, the mean of `|u|^2` (the unit depends on the model):

| Robot model | SMC | iLQR, simple start | iLQR, SMC start | HEDAC | Lawnmower |
|---|---:|---:|---:|---:|---:|
| Single integrator, (m/s)^2 | 0.1225 | 0.011 | 0.082 | 0.1225 | 0.1225 |
| Double integrator, (m/s^2)^2 | 0.250 | 0.002 | 0.004 | - | 0.018 |
| Lime, `v^2 + omega^2` | 0.736 | 0.025 | 0.309 | 0.776 | 0.330 |

The tables of E0, E2, E3, E4 and E5 are in sections 6 to 10.

![E4 and E5: ablations](figures/07_ablations.png)

## 12. Which method do I use?

| Situation | Method | Evidence |
|---|---|---|
| Rectangle, no obstacle, little compute, online | SMC | 0.04 ms for each step; metric 0.006 to 0.008 after 180 s (E1) |
| A fixed time budget, a known model, offline planning | iLQR, then a tracker | Metric 0.0007 with a quarter of the path length (E1) |
| A robot with hard-to-plan dynamics | iLQR with an SMC start | Lime: 0.0029 against 0.0100 with a simple start (E1) |
| Obstacles or a room that is not a rectangle | HEDAC | 0.8 % blocked steps against 29.7 % for SMC (E2) |
| Search with a belief map | HEDAC with the belief as target | 37 s to 83 s sooner than the lawnmower (E3) |
| Full coverage by a known deadline | Lawnmower | P(found) = 1.000 after one sweep; `hedac` reaches 0.957 in 400 s (E3) |
| The order of actions decides success | Not ergodic control | Paper section 5.6, pages 101-103 |

## 13. Exercises

Change one number, run the demo, and compare with the tables.

1. Use 25 coefficients in place of 100.

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m fundamentals.ergodic_control.demo --num-k 5
   ```

2. Make the brake of the double integrator strong.

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m fundamentals.ergodic_control.demo --damping 1.0
   ```

3. Make the heat of HEDAC local.

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m fundamentals.ergodic_control.demo --diffusion 0.01
   ```

4. Give the search a weak sensor.

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m fundamentals.ergodic_control.demo --sensor-rate 0.5
   ```

5. Use a different target and start.

   ```bash
   "$IMV_DATA/ergodic/venv/bin/python" -m fundamentals.ergodic_control.demo --seed 3
   ```

Predict the result before each run. Then explain the difference to another person in two sentences.

## 14. API/Interface

| Function | Input | Output |
|---|---|---|
| `metric.FourierBasis(lower, upper, num_k)` | Corners of the rectangle, indices for each dimension | Basis with `eval`, `grad`, `lam`, `hk` |
| `basis.coefficients_from_values(points, values, cell_volume)` | Density values on a grid | `c_k` |
| `basis.trajectory_metric(points, c, normalized)` | Path points `(N, 2)`, target coefficients | The metric |
| `basis.metric_over_time(points, c, normalized)` | The same | The metric of each path prefix |
| `maps.empty_room()`, `maps.lime_room()` | - | `Workspace`: grid, free cells, occupied cells, distance |
| `maps.density_on_grid(workspace, pdf)` | A density function | Normalized density on the free cells |
| `systems.make_system(name)` | `single_integrator`, `double_integrator`, `lime_diff_drive` | Robot model with `f`, `clip`, `step`, `jacobians` |
| `systems.simulate(system, controller, x0, steps, dt, workspace)` | A controller with `control(k, x)` | `Rollout`: states, controls, blocked steps, compute time |
| `smc.SmcController(basis, c, system, dt, damping)` | - | Controller |
| `trajopt.ErgodicCost(basis, c, system, dt)` | - | Cost with `value_and_gradients(xs, us)` |
| `trajopt.ergodic_ilqr(cost, x0, u_init)` | First guess of the controls `(N, m)` | `IlqrResult`: states, controls, costs, metrics |
| `trajopt.PlanTracker(system, states, controls, dt)` | A plan | Controller |
| `hedac.Hedac(workspace, target, diffusion, agent_sigma, source)` | Target density on the grid | Field with `deposit`, `solve`, `direction` |
| `hedac.HedacController(hedac, system, dt)` | - | Controller |
| `search.run_search(method, workspace, belief, sensor, start, seconds, dt, rng)` | Strategy name | Detection curve, mean time to detect, path |

Command lines:

| Command | Options |
|---|---|
| `python -m fundamentals.ergodic_control.demo` | `--seed`, `--seconds`, `--num-k`, `--damping`, `--diffusion`, `--sensor-rate` |
| `python -m fundamentals.ergodic_control.experiments` | `--workers N`, `--quick`, `--out FILE`, `--figures-only` |
| `python -m fundamentals.ergodic_control.verify_upstream` | `--src DIR`, `--out DIR`, `--timeout S`, `--only NAME`, `--strict` |

Slurm job [`slurms/ergodic_control.sh`](../../slurms/ergodic_control.sh):

| Variable | Meaning | Default |
|---|---|---|
| `QUICK` | 1 runs a smoke test: 2 seeds, short runs, no figures | 0 |
| `WORKERS` | Parallel processes of the experiments | `SLURM_CPUS_PER_TASK` (32) |
| `NOTEBOOKS` | 0 skips the sandbox notebooks | 1 |
| `VENV` | The uv environment | `$IMV_DATA/ergodic/venv` |
| `RUNS` | Directory for the executed notebooks | `$IMV_DATA/ergodic/runs` |

## 15. Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests, environment A | `sbatch slurms/ergodic_control.sh` | Job 26015262: 45 passed in 21 s |
| Tests, environment `pora` | `pixi run --frozen -e pora python -m pytest -q fundamentals/ergodic_control` | 45 passed in 52 s (login node) |
| All lessons, environment `pora` | `pixi run --frozen -e pora fund-test` | 220 passed, 6 skipped in 106 s (login node). No skip is in this lesson. |
| Smoke job | `tools/submit.sh --export=ALL,QUICK=1 slurms/ergodic_control.sh` | Job 26015263: COMPLETED in 2 min 56 s |
| Full job | `tools/submit.sh slurms/ergodic_control.sh` | Job 26015262: COMPLETED in 3 min 32 s |
| Experiments | Inside the full job | 710 runs in 46.8 s with 32 processes |
| Figures from the result files | `python -m fundamentals.ergodic_control.experiments --figures-only` | Login node: 7 of 7 figures have the same pixels as in job 26015262 |
| Sandbox notebooks | Inside both jobs | 6 of 6 pass |

The six notebooks of the sandbox, run without a change (job 26015262):

| Notebook | Result | Runtime | Cells run | Needs |
|---|---|---:|---:|---|
| `ergodic_metric.ipynb` | pass | 2.2 s | 11/11 | NumPy, SciPy, Matplotlib |
| `smc_ergodic_control.ipynb` | pass | 52.7 s | 7/7 | ffmpeg (cell 9 makes a video) |
| `ilqr_ergodic_control.ipynb` | pass | 10.5 s | 12/12 | tqdm |
| `hedac_ergodic_control.ipynb` | pass | 37.9 s | 8/8 | Network (cell 5), plotly, pillow, ffmpeg |
| `kernel_ergodic_control.ipynb` | pass | 10.8 s | 9/9 | JAX |
| `kernel_ergodic_control_SO3.ipynb` | pass | 15.4 s | 8/8 | JAX, jaxlie, lqrax, plotly |

First run of the notebooks, on the login node with matplotlib 3.11.2 and no ffmpeg: 4 of 6 pass.

| Notebook | First error | Fix in the environment |
|---|---|---|
| `smc_ergodic_control.ipynb` | Cell 9: `RuntimeError: Requested MovieWriter (ffmpeg) not available` | Package `imageio-ffmpeg`, link its binary as `venv/bin/ffmpeg` |
| `hedac_ergodic_control.ipynb` | Cell 9: `ValueError: Invalid value of type 'builtins.tuple' received for the 'color' property of scatter.line` | `matplotlib<3.11` (3.10.9 gives the color as a hex string) |
| `hedac_ergodic_control.ipynb` | Cell 10: the same ffmpeg error | The ffmpeg link |

The two compute nodes of these jobs reached `raw.githubusercontent.com`.
The executed notebooks are in `$IMV_DATA/ergodic/runs/upstream_26015262/`.
The clone in `third_party/` has no new file.

### What did not run, and what the tests do not cover

| Item | State |
|---|---|
| Kernel metric (4.11), MMD (4.21), KL with Stein gradient (4.35), Sinkhorn (4.47) | Not in our code. The two kernel notebooks of the sandbox run. |
| Lie-group version on SO(3) | Not in our code. The sandbox notebook runs (15.4 s). |
| Nonlinear programming (4.48), finite-element HEDAC (4.96) to (4.101) | Not implemented. |
| Safety filter, robust control, time-optimal and multi-agent forms (chapter 5) | Not implemented. |
| Robot simulators | No Isaac Sim and no MuJoCo run. The Lime is a kinematic model with the limits of `lime_lab`. |
| Arm application (end-effector covers a surface) | Not done. The lesson does not use `hardware/rebot_b601_dm/` and `gpu_physics/so101.py`. |
| Number-for-number comparison with the notebook outputs | Not done. Our tests check the equations, not the notebook numbers. |
| Maps from sensor data | Not done. The room map is the exact grid of `lime_lab`. |
| Compute times | Measured while 32 processes ran on one node. Read them as orders of magnitude. |

## 16. What is from the paper, from the sandbox, and ours

| Part | Origin |
|---|---|
| Definitions, the Fourier metric, the SMC laws, the iLQR problem, the HEDAC equations | Paper, with the equation numbers in each file |
| Which notebook cell shows an idea | Sandbox. We name the cell; we copy no code. |
| All Python code in this folder | Ours, written from the paper equations |
| Normalized metric (metric times area) | Ours |
| Reference `sum(lam Var f) / N` for independent samples | Ours (derivation in `metric.py`, test in `tests/`) |
| Heading law for the differential-drive robot | Ours |
| Discrete-time iLQR form, soft wall, soft limits in three stages, plan tracker | Ours; the LQR solver is from `fundamentals/closed_loop/` |
| Reading of the sign in (4.86) and of the argument in (4.74) | Ours, with a test for the sign |
| Lime room as obstacle map, robot-radius inflation | Ours; data from `isaac-sim/lime_lab/`, rule from `fundamentals/tsdf_mapping/` |
| Search model: sensor disc, detection rate, belief update, detection target, exp-source link | Ours; the use case is from paper section 6.1 |
| Baselines and the measure "target mass within 0.25 m" | Ours |
| All measured numbers | Ours: Slurm job 26015262 |

License: the sandbox is GPL-3.0. This folder holds no part of it.
The paper PDF is for research, teaching and private study (note on its title page).
