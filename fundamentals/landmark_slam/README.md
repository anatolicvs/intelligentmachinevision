# Lesson: Landmark SLAM, FastSLAM 1.0 against EKF-SLAM (`fundamentals/landmark_slam/`)

Source: University of Freiburg, "Introduction to Mobile Robotics", summer term 2023 (SS23).
We use lecture 13 (EKF-SLAM), lecture 14 (landmark FastSLAM), exercise sheet 09 and its framework.
The course files are private and gitignored: `third_party/_web/freiburg_ss23/` (see section 12).
"L14 p20" means page 20 of the PDF `files/slides/14-slam-landmark_fastslam.pdf`. Printed slide numbers can differ.
"Alg. p4" means page 4 of `files/exercises/download/fastSLAM_algorithm.pdf`.
"Ours" marks a statement, a number or a check that the course does not make.
"Measured" numbers come from Slurm job 26014067 on one CPU node (32 workers, 4.2 min), unless a row names another source.
Job 26013791 gave the same 50,346 values, except the times (section 11).

---

## 1. Overview

### 1.1 One-page summary

| Question | Answer |
|---|---|
| What is it? | Sheet 09 (FastSLAM 1.0) in Python 3, an EKF-SLAM baseline, a simulator with ground truth, and 6,900 measured runs. |
| What do you learn? | Why a particle filter can do SLAM, what it costs, and where it fails. |
| What does the repository already have? | EKF-SLAM with a NEES study (`pora_solutions/ch14`). It had no particle SLAM. |
| What is new here? | FastSLAM 1.0, the SUS resampler, n_eff, path degeneracy, cost per step, unknown correspondences. |
| What do you need first? | The Bayes filter, the particle filter, the EKF. See section 4. |
| How long does it take? | One hour to run and read. One afternoon for the exercises of section 8. |
| How do you know it is right? | 37 tests, and the course data gives the course numbers. Section 11. |

**The one idea.** SLAM must estimate a path and a map together. That is a large, coupled problem.
If you knew the path, each landmark would be a small, separate problem (L14 p17).
FastSLAM guesses the path with particles. Each particle then maps each landmark with its own 2x2 EKF (L14 p20).

```mermaid
flowchart LR
    P["SLAM posterior<br/>p(x_1:t, l_1..l_M ∣ z, u)"] -->|"Rao-Blackwellization<br/>L14 p12-p19"| A["path posterior<br/>p(x_1:t ∣ z, u)<br/>N particles"]
    P --> B["landmark 1<br/>p(l_1 ∣ x_1:t, z)<br/>2x2 EKF"]
    P --> C["landmark 2<br/>2x2 EKF"]
    P --> D["landmark M<br/>2x2 EKF"]
    A -.->|"each particle carries<br/>its own M EKFs"| B
```

```math
\textcolor{#3078db}{p(x_{1:t}, l_{1:M} \mid z_{1:t}, u_{1:t})} = \textcolor{#3078db}{p(x_{1:t} \mid z_{1:t}, u_{1:t})} \textcolor{#7d6cc4}{\prod_{i=1}^{M}} \textcolor{#3078db}{p(l_i \mid x_{1:t}, z_{1:t})}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{p(x_{1:t}, l_{1:M} \mid z_{1:t}, u_{1:t})} &\quad \textcolor{#3078db}{\textbf{SLAM posterior}\text{: path and map, given readings and odometry}}
\\ \textcolor{#3078db}{p(x_{1:t} \mid z_{1:t}, u_{1:t})} &\quad \textcolor{#3078db}{\textbf{path posterior}\text{: each particle holds one sample of it}}
\\ \textcolor{#7d6cc4}{\prod_{i=1}^{M}} &\quad \textcolor{#7d6cc4}{\textbf{product over landmarks}\text{: independent factors, once the path is known}}
\\ \textcolor{#3078db}{p(l_i \mid x_{1:t}, z_{1:t})} &\quad \textcolor{#3078db}{\textbf{landmark posterior}\text{: one 2x2 EKF in each particle}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/10_slam_landmarks.py`](../../interactive_math/robotics/10_slam_landmarks.py).

Source of the equation: L14 p12-p13 and p18. The course credits the factorization to Murphy (1999).

**The answer of this lesson, measured.** 

| Question | Measured answer |
|---|---|
| Which filter has the smaller error on the course-like world? | EKF-SLAM: ATE 0.439 m. FastSLAM gives 0.500 m with N = 100 and 0.419 m with N = 1000. |
| Does each filter know the size of its own error? | EKF-SLAM almost: pose NEES 4.30, where 3 is exact. FastSLAM no: median 500 (N = 100), 26 (N = 1000). |
| Where does FastSLAM win? | Large maps: 3.2 ms against 93.4 ms per step at 964 landmarks. |
| Where else? | Unknown correspondences with large motion noise: 2.4 % wrong associations against 6.0 %. |
| Is the sheet 09 noise right for the course data? | No. Its mean NIS is 0.036, where 2 is exact. The data fits 0.10 m and 0.05 rad. |

### 1.2 Quick reference

Run each command from the repository root.
The column "Test" names a function in [`tests/test_landmark_slam.py`](tests/test_landmark_slam.py).

| Stage | Idea | Course source | Test | Our code |
|---|---|---|---|---|
| 0. Course data | The course data has true landmarks but no true poses. Its noise is not the sheet noise. | sheet 09 eq. (2), `fastslam.py:102` | `test_sheet09_noise_is_too_large_for_the_course_data` | [`ekf_slam.py:190`](ekf_slam.py) `innovation_report` |
| 1. Sample the motion | Each particle draws its own noisy motion. | Sheet 09 (a), L06 p24 | `test_particle_cloud_after_prediction_matches_the_ekf_covariance` | [`models.py:54`](models.py) `sample_motion` |
| 2. Map and weight | Each particle updates its landmark EKFs. The surprise of the reading gives the weight. | Sheet 09 (b), Alg. p2-p4 | `test_without_motion_noise_ekf_slam_and_fastslam_give_the_same_map` | [`fastslam.py:227`](fastslam.py) `_update_one` |
| 3. Resample | Copy good particles, drop bad ones, with one random number. | Sheet 09 (c), L09 p25 | `test_low_variance_resampling_gives_each_particle_floor_or_ceil_of_n_w` | [`fastslam.py:35`](fastslam.py) `low_variance_resample` |
| 4. Ground truth | A simulator makes worlds like the course data, with true poses. | none (ours) | `test_simulator_writes_the_course_format_and_reads_it_back` | [`simulator.py:123`](simulator.py) `simulate` |
| 5. Error and consistency | Compare both filters on the same 200 runs. | L13 p22-p27, repository NEES protocol | `test_nees_band_is_the_band_of_the_repository_protocol` | [`experiments.py:68`](experiments.py) `run_filter` |
| 6. Path degeneracy | Resampling makes all particles share one old path. | L15 p33-p35 | `test_resampling_makes_the_paths_of_the_particles_merge` | [`fastslam.py:201`](fastslam.py) `ancestor_profile` |
| 7. Cost per step | EKF-SLAM grows with the square of the map. FastSLAM grows linearly. | L13 p47, L14 p26, p29 | none (timing) | [`experiments.py:270`](experiments.py) `scaling_study` |
| 8. Unknown correspondences | Each particle decides by itself which landmark it sees. | L14 p30-p32 | `test_unknown_association_finds_every_landmark_of_a_sparse_world` | [`fastslam.py:265`](fastslam.py) `FastSLAM1ML` |

| Task | Command |
|---|---|
| Run sheet 09 on the course data (5 s) | `pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo` |
| Run the 37 tests (CPU, 7 s) | `pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam` |
| Run all experiments on a CPU node | `sbatch slurms/landmark_slam.sh` |
| Draw the figures again from the JSON | `pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --plot-only` |

---

## 2. Terms

| Term | Meaning |
|---|---|
| pose | Position and heading of the robot: $`(x, y, \theta)`$. |
| path | All poses from the start to now: $`x_{1:t}`$. |
| landmark | A point in the world with a known id. The course world has 9 (`world.dat`). |
| map | The estimates of all landmarks. |
| odometry | The motion of one step: $`(\delta_{rot1}, \delta_{trans}, \delta_{rot2})`$ (L06 p11). |
| reading | One sensor value: landmark id, range, bearing. One `SENSOR` line of `sensor_data.dat`. |
| step | One odometry line and the readings after it. |
| particle | One guess of the path, with its own map: one 2x2 EKF for each landmark (L14 p20). |
| weight | How well a particle explains the readings (L09 p13-p22). |
| resampling | Draw a new particle set. Each particle has a chance equal to its weight. |
| SUS | Stochastic universal sampling. L09 p25 also calls it systematic resampling. Ours: "low variance" in code names. |
| ancestor | The particle of an earlier step that a particle descends from. |
| path degeneracy | All particles share the same ancestor at an early step. The old path has only one guess. |
| run | One simulated world and path, made from one seed. |
| known correspondences | Each reading carries the true landmark id (sheet 09). |
| data association | The choice of a landmark for a reading, when the id is unknown (L13 p25, L14 p30). |
| motion noise | The noise of the odometry, set by $`\alpha_1..\alpha_4`$ (sheet 09 eq. (1)). |
| measurement noise $`R`$ | Covariance of one reading. Code: `meas_cov`. |
| reading covariance $`Q`$ | $`Q = H \Sigma H^\top + R`$: uncertainty of the predicted reading (Alg. p3 line 13, p4 line 14). |

| Symbol | Meaning |
|---|---|
| $`N`$ | Number of particles. |
| $`M`$ | Number of landmarks in the world. "Map size" is the number in the map now. |
| $`\mu_j^{[k]}, \Sigma_j^{[k]}`$ | Mean and 2x2 covariance of landmark $`j`$ in particle $`k`$. |
| $`w^{[k]}`$ | Weight of particle $`k`$. |
| $`h`$, $`H`$ | Expected reading of a landmark, and its Jacobian with respect to the landmark (Alg. p4 lines 12-13). |
| $`n_{eff}`$ | Effective number of particles: $`1 / \sum_k (w^{[k]})^2`$ for normalized weights (L15 p34). |
| NEES | Normalized estimation error squared: $`e^\top P^{-1} e`$. Mean = degrees of freedom for an exact filter. |
| NIS | Normalized innovation squared: $`\nu^\top S^{-1} \nu`$. Mean 2 for a consistent range-bearing filter. |
| ATE | Trajectory error: RMS of the position error over all steps. |

NEES and NIS test whether a filter knows the size of its own error. Each one compares an error with the covariance that the filter claims for it.

```math
\text{NEES} = \textcolor{#bd601c}{e}^\top \textcolor{#bd601c}{P^{-1}} e, \qquad \text{NIS} = \textcolor{#bd601c}{\nu}^\top \textcolor{#bd601c}{S^{-1}} \nu
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e} &\quad \textcolor{#bd601c}{\textbf{estimation error}\text{: the estimate minus the true value}}
\\ \textcolor{#bd601c}{P^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse covariance}\text{: divides by the spread that the filter claims}}
\\ \textcolor{#bd601c}{\nu} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: the reading minus the expected reading}}
\\ \textcolor{#bd601c}{S^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse innovation covariance}\text{: divides by the spread that the filter predicts}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../interactive_math/foundations/05_gaussians.py).

**Noise names.** The course uses both letters for both jobs. This lesson names noise by its role.

| Source | Motion noise | Measurement noise |
|---|---|---|
| L10 p11 (Kalman filter) and sheet 07 | $`Q_t`$ | $`R_t`$ |
| L13 p17 (Kalman filter in the SLAM deck) | $`R_t`$ | $`Q_t`$ |
| Sheet 09, Alg. p2-p4 | $`\alpha_1..\alpha_4`$ | $`Q_t`$ |
| L13 p22 (EKF-SLAM prediction) | $`U`$ (in control space) | not named |
| This lesson | `alpha` | `meas_cov` ($`R`$) |

| Abbreviation | Full form |
|---|---|
| SLAM | Simultaneous localization and mapping |
| EKF | Extended Kalman filter |
| RBPF | Rao-Blackwellized particle filter |
| ML | Maximum likelihood |
| NN | Nearest neighbour |

---

## 3. Core Architecture

### 3.1 One step of FastSLAM 1.0

Move every particle, let every particle update its own map, then keep the good particles.

```mermaid
flowchart TD
    S["particle set at t-1<br/>N x (pose, M landmark EKFs, weight)"] --> P["1. sample a pose for each particle<br/>x_t ~ p(x_t ∣ x_t-1, u_t)<br/>Alg. p2 line 4, L06 p24"]
    P --> R{"for each reading<br/>(id j, range, bearing)"}
    R -->|"landmark j new"| I["2a. initialize mean and covariance<br/>mu = h^-1(z, x), Sigma = H^-1 R H^-T<br/>weight factor p0 (Alg. p2 lines 7-10)"]
    R -->|"landmark j seen before"| U["2b. EKF update of landmark j<br/>Q = H Sigma H^T + R<br/>w = w * N(z - h; 0, Q) (Alg. p4 lines 12-18)"]
    I --> E["estimate: weighted mean and covariance<br/>(ours, for NEES)"]
    U --> E
    E --> D{"resampling policy"}
    D -->|"always (course)"| X["3. SUS: N pointers, one random number<br/>copy the maps of the drawn particles<br/>L09 p25, sheet 09 (c)"]
    D -->|"n_eff below N/2 (L15 p35)"| X
    D -->|"else"| K["keep the weights"]
    X --> S2["particle set at t"]
    K --> S2
```

### 3.2 What each filter stores

| Item | EKF-SLAM ([`ekf_slam.py`](ekf_slam.py)) | FastSLAM 1.0 ([`fastslam.py`](fastslam.py)) |
|---|---|---|
| Pose | One Gaussian: mean (3), covariance (3x3) | N samples (N x 3) |
| Map | One joint Gaussian with the pose: $`(3 + 2n)^2`$ numbers | N x n means (2) and covariances (2x2) |
| Robot-landmark correlation | Explicit, in the cross-covariance blocks (L13 p22) | Implicit, in the spread of the particles |
| Update of one reading | $`O(n^2)`$: the whole covariance changes (L13 p47) | $`O(N)`$: one 2x2 EKF per particle (L14 p26) |
| Resampling | none | Copies N maps: $`O(N n)`$ (L14 p26). A tree gives $`O(N \log n)`$ (L14 p27-p29). Not built here. |

$`n`$ is the map size. Both filters give a landmark a slot at its first reading (L13 p27). Ours: FastSLAM does the same.

### 3.3 Files

```mermaid
flowchart LR
    CD["course_data.py<br/>read_data.py port"] --> DEMO["demo.py<br/>sheet 09 on the course data"]
    SIM["simulator.py<br/>worlds with ground truth"] --> EXP["experiments.py<br/>7 experiments, process pool"]
    MOD["models.py<br/>motion, sensor, Jacobians"] --> FS["fastslam.py<br/>FastSLAM1, FastSLAM1ML, SUS"]
    MOD --> EKF["ekf_slam.py<br/>EKFSLAM, EKFSLAMNN, noise fit"]
    FS --> EXP
    EKF --> EXP
    MET["metrics.py<br/>ATE, RMSE, NEES"] --> EXP
    REPO["_repo.py<br/>wrap_angle, ATE, compute_nees<br/>from pora_solutions and isaac-sim"] --> MET
    EXP --> PL["plots.py<br/>figures/0*.png"]
    EXP --> J["figures/landmark_slam_results.json"]
```

| Reused from the repository (import, no copy) | Source |
|---|---|
| `wrap_angle`, `absolute_trajectory_rmse` | [`pora_solutions/ch14/slam_utils.py:9`](../../pora_solutions/ch14/slam_utils.py), `:134` |
| `compute_nees` (pose NEES, 3 DoF) | [`isaac-sim/lime_lab/sensor_fusion.py:328`](../../isaac-sim/lime_lab/sensor_fusion.py) |
| NEES band and share above the 95 % point | Protocol of [`nees_1000_runs.py:36`](../../pora_solutions/_notes/_review/ch14-ekf-slam/nees_1000_runs.py), `:40` |

Why a new EKF-SLAM: the two EKF-SLAMs of the repository do not fit the sheet 09 data.
`pora_solutions/ch14/exercises/ekf_slam.ipynb` uses a velocity model and a fixed set of 4 landmarks.
`LimeEKFSLAM` (`sensor_fusion.py:239`) uses a velocity model.
It also gives a new landmark the covariance 0.5 I with no cross-covariance (`:293-295`). L13 p27 needs $`G_R`$ and $`G_z`$ there.

---

## 4. Prerequisites

| Need | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). No GPU. |
| pixi | Install pixi (<https://pixi.sh>), or load it in your site file (template `tools/site.example.sh`). |
| Pixi flag | `--frozen`. Without it, `pixi run` fails on a network fetch. |
| Course data (optional) | `third_party/_web/freiburg_ss23/extracted/fastSLAM_framework/data/`. Without it, 2 tests skip and the demo uses the simulator. |
| Knowledge | Particle filter: [`pora_solutions/_notes/ch13-particle-filter.md`](../../pora_solutions/_notes/ch13-particle-filter.md). EKF-SLAM: [`pora_solutions/_notes/ch14-ekf-slam.md`](../../pora_solutions/_notes/ch14-ekf-slam.md). |

---

## 5. Quickstart

Run each command from the repository root.

1. Load pixi.

   ```bash
   source tools/env.sh
   ```

2. Run the tests. Each test checks one statement of this lesson.

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam
   ```

3. Run sheet 09 on the course data. The demo prints the numbers and writes `figures/00_course_run.png`.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo
   ```

4. Submit the experiments to a CPU node. The job writes the JSON and the figures of section 7.

   ```bash
   tools/submit.sh slurms/landmark_slam.sh
   ```

5. Read the log of the job. Replace the number with the job ID that `sbatch` printed.

   ```bash
   less "${IMV_LOGS:-logs}/landmark_slam_26014067.out"
   ```

Each stage below uses one loop: explanation, analogy, do, observe, teach back, gap check.

---

## 6. Stages

### Stage 0: What the course data says about its own noise

The course run has 331 steps and 1212 readings. `world.dat` gives the 9 true landmarks.
No file gives the true poses. So you cannot compute a trajectory error.
You can still test the noise values: a consistent EKF has a mean NIS of 2.

**Analogy.** A weather forecast without the real weather. You can still check if the surprises match the promised error bars.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k "course_data or sheet09_noise"
```

**Observe.** EKF-SLAM on the course data, 1203 updates (readings of landmarks seen before):

| Noise setting | Range std [m] | Bearing std [rad] | Mean NIS (2 = consistent) | Log likelihood | Landmark RMSE [m] |
|---|---:|---:|---:|---:|---:|
| sheet 09: alpha, Q_t = diag(1.0, 0.1) | 1.000 | 0.316 | 0.036 | -920.8 | 0.140 |
| framework stub: Q_t = diag(0.1, 0.1) | 0.316 | 0.316 | 0.128 | 404.2 | 0.195 |
| sheet alpha, fitted R | 0.102 | 0.048 | 2.023 | 2808.4 | 0.468 |

Motion noise fit: the innovation log likelihood with $`R`$ fitted for each $`\alpha`$ (figure 07):

| $`\alpha`$ / sheet $`\alpha`$ | Fitted range std [m] | Fitted bearing std [rad] | Mean NIS | Log likelihood | Landmark RMSE [m] |
|---:|---:|---:|---:|---:|---:|
| 0.02 | 0.103 | 0.051 | 2.008 | 2850.0 | 0.051 |
| 0.05 (best) | 0.102 | 0.051 | 2.008 | 2857.0 | 0.070 |
| 0.1 | 0.102 | 0.050 | 2.009 | 2856.5 | 0.116 |
| 0.2 | 0.102 | 0.050 | 2.011 | 2851.9 | 0.176 |
| 0.5 | 0.102 | 0.049 | 2.014 | 2836.5 | 0.287 |
| 1 | 0.102 | 0.048 | 2.023 | 2808.4 | 0.468 |
| 2 | 0.101 | 0.045 | 2.056 | 2742.1 | 0.725 |

![Course data: log likelihood and landmark error against the motion noise](figures/07_course_noise_fit.png)

The likelihood is highest at 0.05 times the sheet $`\alpha`$. The sheet $`\alpha`$ scores 48.6 log units lower.
The fitted $`R`$ hardly depends on $`\alpha`$: 0.10 m and 0.045 to 0.051 rad.

FastSLAM 1.0, N = 100, 50 seeds of the particle filter, landmark RMSE against `world.dat`:

| Setting | Landmark RMSE [m] | End x [m] | End y [m] | End heading [rad] | Start particles left |
|---|---:|---:|---:|---:|---:|
| sheet 09: $`\alpha`$ and $`Q_t = \mathrm{diag}(1.0, 0.1)`$ | 0.295 ± 0.230 | 5.123 ± 0.199 | 4.842 ± 0.208 | 1.560 ± 0.048 | 5.9 ± 1.4 |
| 0.1 x sheet $`\alpha`$, fitted $`R`$ | 0.113 ± 0.059 | 5.117 ± 0.034 | 4.888 ± 0.035 | 1.564 ± 0.009 | 2.7 ± 1.0 |

![Sheet 09 on the course data: paths and 95 % landmark ellipses](figures/00_course_run.png)

With the sheet noise, the EKF ellipses are large. The ellipses of the best FastSLAM particle are small, and some miss the true landmark.
The fitted noise cuts the spread of FastSLAM over the seeds 4 times (0.230 m to 0.059 m).

**Teach back.** The sheet value $`Q_t = \mathrm{diag}(1.0, 0.1)`$ gives the smallest landmark error with the sheet $`\alpha`$. Is it the right value?
Answer: no. Its NIS of 0.036 says that the filter expects about 56 times more surprise than it sees.
A small error on one run does not prove a correct model. The sheet $`\alpha`$ is also too large: the likelihood rejects it.

**Gap check.** The framework stub `fastslam.py:102` sets $`\mathrm{diag}(0.1, 0.1)`$. Sheet 09 eq. (2) and the solution set $`\mathrm{diag}(1.0, 0.1)`$.
Ours: neither matches the data. Covariance matching gives standard deviations of about 0.10 m and 0.05 rad.
The simulator uses these values (Stage 4). The fit is an EKF fit. It assumes that the EKF itself is consistent at the fitted values.

### Stage 1: Sample the motion (sheet 09 task a)

Each particle moves by the odometry plus its own random noise.
The noise is larger for larger motions (L06 p24):

```math
\hat\delta_{rot1} = \textcolor{#168874}{\delta_{rot1}} + \textcolor{#bd601c}{\varepsilon}(\textcolor{#bd601c}{\alpha_1} |\delta_{rot1}| + \textcolor{#bd601c}{\alpha_2} \delta_{trans}),\quad
\hat\delta_{trans} = \delta_{trans} + \varepsilon(\textcolor{#bd601c}{\alpha_3} \delta_{trans} + \textcolor{#bd601c}{\alpha_4} (|\delta_{rot1}| + |\delta_{rot2}|)),\quad
\hat\delta_{rot2} = \delta_{rot2} + \varepsilon(\alpha_1 |\delta_{rot2}| + \alpha_2 \delta_{trans})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\delta_{rot1}} &\quad \textcolor{#168874}{\textbf{odometry turn}\text{: the first turn that the robot reports}}
\\ \textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{normal sample}\text{: zero mean, standard deviation in the brackets}}
\\ \textcolor{#bd601c}{\alpha_1} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: turn noise per radian turned}}
\\ \textcolor{#bd601c}{\alpha_2} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: turn noise per meter driven}}
\\ \textcolor{#bd601c}{\alpha_3} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: drive noise per meter driven}}
\\ \textcolor{#bd601c}{\alpha_4} &\quad \textcolor{#bd601c}{\textbf{noise parameter}\text{: drive noise per radian turned}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/03_odometry_motion_model.py`](../../interactive_math/robotics/03_odometry_motion_model.py).

$`\varepsilon(b)`$ is a zero-mean normal sample with standard deviation $`b`$ (L06 p22: the sum of 12 uniforms on $`(-b, b)`$, halved).
Thrun's book uses the same letters for variances. The sheet 09 solution uses standard deviations (sheet09sol p2), as this lesson does.

**Analogy.** A hundred people walk the same instructions, "turn a bit, walk 10 cm". Each person slips a little differently.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k "motion_jacobians or odometry_std or particle_cloud"
```

**Observe.** 20,000 particles, 40 steps, no readings: the cloud covariance equals the EKF covariance within 8 % (test).
Ours, the same check with 50 steps on seed 3:

| Variance after 50 steps | x [m²] | y [m²] | heading [rad²] |
|---|---:|---:|---:|
| 20,000 particles | 0.194 | 0.0174 | 0.0176 |
| EKF prediction | 0.198 | 0.0165 | 0.0178 |

**Teach back.** Sheet 09 asks: how is this step different from the particle filter for localization?
Answer: it is the same sampler (sheet09sol p2). The only difference is that each particle also carries a map. The motion does not change the map.

**Gap check.** The course code never wraps the heading. Ours wraps it to $`[-\pi, \pi)`$, so the weighted mean of headings is a circular mean.

### Stage 2: Update the landmark EKFs and the weight (sheet 09 task b)

Each particle now knows its own pose. So it can update each landmark alone, with a 2x2 EKF.
A new landmark starts at the point where the reading says (Alg. p2 lines 7-9):

```math
\textcolor{#3078db}{\mu_j} = \textcolor{#7d6cc4}{h^{-1}}(z_t, x_t), \qquad \textcolor{#bd601c}{\Sigma_j} = \textcolor{#7d6cc4}{H^{-1}} \textcolor{#bd601c}{R} \, H^{-\top}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mu_j} &\quad \textcolor{#3078db}{\textbf{landmark mean}\text{: first estimate of landmark }j}
\\ \textcolor{#7d6cc4}{h^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{inverse model}\text{: landmark point from the reading and the pose}}
\\ \textcolor{#bd601c}{\Sigma_j} &\quad \textcolor{#bd601c}{\textbf{landmark covariance}\text{: the reading noise, in map coordinates}}
\\ \textcolor{#7d6cc4}{H^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{inverse Jacobian}\text{: turns a reading error into a landmark error}}
\\ \textcolor{#bd601c}{R} &\quad \textcolor{#bd601c}{\textbf{measurement noise}\text{: covariance of one reading}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/07_ekf_linearization.py`](../../interactive_math/robotics/07_ekf_linearization.py).

A known landmark gets the usual EKF update (Alg. p4 lines 12-17).
The weight is the probability of the reading under the particle's map (line 18):

```math
\textcolor{#bd601c}{Q} = \textcolor{#bd601c}{H \Sigma_j H^\top} + \textcolor{#bd601c}{R}, \qquad \textcolor{#c05192}{w^{[k]}} \leftarrow w^{[k]} \cdot \textcolor{#7d6cc4}{|2\pi Q|^{-1/2}} \exp\!\left(-\tfrac12 (\textcolor{#bd601c}{z - \hat z})^\top Q^{-1} (z - \hat z)\right)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{Q} &\quad \textcolor{#bd601c}{\textbf{reading covariance}\text{: uncertainty of the predicted reading}}
\\ \textcolor{#bd601c}{H \Sigma_j H^\top} &\quad \textcolor{#bd601c}{\textbf{landmark uncertainty}\text{: the landmark covariance, seen in reading space}}
\\ \textcolor{#bd601c}{R} &\quad \textcolor{#bd601c}{\textbf{measurement noise}\text{: covariance of one reading}}
\\ \textcolor{#c05192}{w^{[k]}} &\quad \textcolor{#c05192}{\textbf{particle weight}\text{: how well particle }k\text{ explains the readings}}
\\ \textcolor{#7d6cc4}{|2\pi Q|^{-1/2}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: keeps the total probability at 1}}
\\ \textcolor{#bd601c}{z - \hat z} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: the reading minus the expected reading}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../interactive_math/robotics/08_particle_filter.py).

A new landmark multiplies the weight by a constant $`p_0`$ (line 10). Ours: the code keeps $`\log w`$, so a product of many small numbers does not underflow.

**Analogy.** Each particle is a detective with its own notebook. A clue that fits the notebook raises the detective's credibility.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k "measurement_jacobians or inverse_model or zero_noise or same_map or tiny_case"
```

**Observe.** With zero noise and one particle, FastSLAM gives back the true path and the true landmarks to 1e-9 m (test).
Without motion noise, EKF-SLAM and FastSLAM give the same landmark means and covariances to 1e-9 (test).
Reason: with a certain pose, EKF-SLAM has no robot-landmark correlation, so it also runs separate 2x2 EKFs.

**Teach back.** Sheet 09 asks: how is this step different from the particle filter for localization?
Answer: the localization filter only computes a weight from a known map. FastSLAM also updates the map of each particle.
Its weight uses $`Q = H\Sigma H^\top + R`$, not $`R`$ alone, because the landmark position itself is uncertain.

**Gap check.** Ours: a weight with $`R`$ alone instead of $`Q`$ is hard to detect.
Over 100 runs (login node, not Slurm), the mean ATE rises only from 0.465 m to 0.498 m. That variant is worse on 50 % of the runs only.
The median pose NEES rises from 163 to 230. A visual check of the path does not find this mistake.

### Stage 3: Resample (sheet 09 task c)

Draw N new particles. One random number $`u_1 \in (0, 1/N]`$ places N pointers $`u_{j+1} = u_j + 1/N`$ on the cumulative weights (L09 p25).
A particle with weight $`w`$ gets $`\lfloor N w \rfloor`$ or $`\lceil N w \rceil`$ copies, never more, never fewer.

```math
\textcolor{#168874}{u_1} \in (0, 1/N], \qquad u_{j+1} = u_j + \textcolor{#7d6cc4}{1/N}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{u_1} &\quad \textcolor{#168874}{\textbf{first pointer}\text{: the only random number of one resampling}}
\\ \textcolor{#7d6cc4}{1/N} &\quad \textcolor{#7d6cc4}{\textbf{pointer spacing}\text{: }N\text{ equal steps cover the total weight 1}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../interactive_math/robotics/08_particle_filter.py).

L15 p33-p35 adds a rule: resample only when $`n_{eff}`$ falls below $`N/2`$.
$`n_{eff}`$ is $`N`$ for equal weights and 1 when one particle has all the weight.

```math
\textcolor{#7d6cc4}{n_{eff}} = 1 / \sum_k (\textcolor{#c05192}{w^{[k]}})^2, \qquad n_{eff} \lt \textcolor{#7d6cc4}{N/2}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{n_{eff}} &\quad \textcolor{#7d6cc4}{\textbf{effective number of particles}\text{: from 1 to N}}
\\ \textcolor{#c05192}{w^{[k]}} &\quad \textcolor{#c05192}{\textbf{particle weight}\text{: normalized, so all weights sum to 1}}
\\ \textcolor{#7d6cc4}{N/2} &\quad \textcolor{#7d6cc4}{\textbf{threshold}\text{: resample only when }n_{eff}\text{ falls below it}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../interactive_math/robotics/08_particle_filter.py).

**Analogy.** A comb with N evenly spaced teeth, dropped once on a ruler of weights. Multinomial resampling instead throws N darts one by one.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k "resampling or effective_sample"
```

**Observe.** SUS keeps the copy counts at floor or ceiling of $`Nw`$ (test). Over 4000 draws its count variance is below 30 % of the multinomial variance (test).

**Teach back.** Sheet 09 asks: how is this step different from the particle filter for localization?
Answer: the draw is the same (sheet09sol p6). But each copy carries a whole map, so a copy costs $`O(M)`$, not $`O(1)`$ (L14 p26).

**Gap check.** The course resamples at every step (`fastslam.py:206`). With equal weights, SUS keeps every particle once (test). Multinomial resampling would still lose particles.

### Stage 4: A simulator with ground truth (ours)

The course data has no true poses. So we make worlds of the same kind, with the truth saved.

| Property | Course data (measured from the files) | Simulator default ([`simulator.py`](simulator.py)) |
|---|---|---|
| World | 9 landmarks in $`[0, 10]^2`$ | M random landmarks in $`[0, 10]^2`$, spaced at least $`5/\sqrt{M}`$ m |
| Path | 331 steps of 0.1 m, about 33 m, start (0, 0, 0) | Waypoint path of the same shape, 32 m, start (0, 0, 0) |
| Readings | 360 degrees, true range below about 5 m, 2 to 7 per step | 360 degrees, true range below 5 m, 3.4 (seed 0: 1098 readings in 323 steps) per step on average |
| Motion noise | unknown (fit: about 0.1 times the sheet $`\alpha`$) | sheet 09 $`\alpha = (0.1, 0.1, 0.05, 0.05)`$ |
| Measurement noise | unknown (fit: 0.10 m, 0.05 rad) | 0.10 m, 0.05 rad |

The generative model is the model of both filters. A waypoint controller picks the command $`u_t`$ from the true pose.
The true motion is $`u_t`$ plus noise. The robot reports $`u_t`$ as odometry.
Bailey et al. (IROS 2006) used the same protocol for their EKF-SLAM consistency study.

**Analogy.** A driving school with a dashcam. The student drives as usual, and the dashcam keeps the true path for the exam.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k "simulator or simulated"
```

**Observe.** `SimRun.write` writes `world.dat` and `sensor_data.dat` in the course format, and `ground_truth.dat` (ours). The course reader reads them back (test).

**Teach back.** The controller reads the true pose. Does the filter then get extra information that it ignores?
Answer: yes, in theory. We measured it with commands from a noise-free run, replayed with noise.
The EKF pose NEES is then 4.33, against 4.30 (200 runs each, time mean).

**Gap check.** Random landmarks can leave a part of the path without readings. The minimum spacing keeps the 9 landmarks spread out.

### Stage 5: Error and consistency, EKF-SLAM against FastSLAM

Run both filters on the same runs. Measure the error against the truth.
Then ask a second question: does the filter know how large its error is? NEES answers that.

**Analogy.** Two archers. One hits closer to the center. The other one tells you the right size of its spread. You want both.

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --only main,particles,noise --workers 32
```

**Observe.** 200 runs, course-like world, 9 landmarks, simulator defaults. Mean ± standard deviation over the runs:

| Filter | ATE, online [m] | ATE, best final path [m] | Landmark RMSE [m] | Time per step [ms] |
|---|---:|---:|---:|---:|
| EKF-SLAM | 0.439 ± 0.263 | n/a | 0.418 ± 0.295 | 0.18 ± 0.01 |
| FastSLAM 1.0, N = 100 | 0.500 ± 0.349 | 0.493 ± 0.358 | 0.470 ± 0.355 | 0.47 ± 0.02 |
| EKF-SLAM, open-loop commands | 0.419 ± 0.315 | n/a | 0.411 ± 0.349 | 0.18 ± 0.01 |

| Filter | Pose NEES, time mean: mean (median) | Share above 95 % point, last step | Landmark NEES (2 DoF) mean (median) | Joint NEES mean (median) | Joint DoF |
|---|---:|---:|---:|---:|---:|
| EKF-SLAM | 4.30 (3.21) | 18 % | 4.20 (2.56) | 31.6 (24.9) | 21.0 |
| FastSLAM 1.0, N = 100 | 1.39e+03 (500.32) | 100 % | 1.33e+04 (3.54e+03) | 1.2e+05 (3.28e+04) | 21.0 |
| EKF-SLAM, open-loop commands | 4.33 (3.04) | 22 % | 4.80 (2.33) | 40.2 (23.5) | 21.0 |
| Exact filter | 3 (band of the mean: 2.67 to 3.35) | 5 % | 2 | = DoF | |

![Mean pose NEES over time](figures/01_nees_over_time.png)

Particle count ($`N`$), same runs, resampling at every step (SUS):

| N | ATE, online [m] | ATE, best final path [m] | Landmark RMSE [m] | Median pose NEES | Share above 95 % point, last step | Start particles left | Time per step [ms] |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.947 ± 0.979 | 1.947 ± 0.979 | 1.810 ± 0.918 | n/a | n/a | 1.0 | 0.27 |
| 2 | 0.837 ± 0.475 | 0.837 ± 0.475 | 0.799 ± 0.477 | n/a | n/a | 1.0 | 0.28 |
| 5 | 0.557 ± 0.367 | 0.557 ± 0.367 | 0.532 ± 0.371 | 1.15e+06 | 100 % | 1.0 | 0.28 |
| 10 | 0.605 ± 0.401 | 0.605 ± 0.402 | 0.580 ± 0.407 | 4.99e+04 | 100 % | 1.0 | 0.30 |
| 20 | 0.530 ± 0.378 | 0.529 ± 0.380 | 0.505 ± 0.381 | 5.25e+03 | 100 % | 1.0 | 0.32 |
| 50 | 0.495 ± 0.333 | 0.495 ± 0.343 | 0.473 ± 0.336 | 1.07e+03 | 99 % | 1.0 | 0.38 |
| 100 | 0.500 ± 0.349 | 0.493 ± 0.358 | 0.470 ± 0.355 | 500.32 | 100 % | 1.0 | 0.47 |
| 200 | 0.495 ± 0.322 | 0.504 ± 0.358 | 0.486 ± 0.362 | 312.18 | 98 % | 1.0 | 0.66 |
| 500 | 0.471 ± 0.274 | 0.509 ± 0.316 | 0.482 ± 0.313 | 104.10 | 96 % | 1.1 | 1.20 |
| 1000 | 0.419 ± 0.276 | 0.469 ± 0.355 | 0.454 ± 0.344 | 25.69 | 93 % | 1.5 | 2.11 |
| EKF-SLAM | 0.439 ± 0.263 | n/a | 0.418 ± 0.295 | 3.21 | 18 % | n/a | 0.18 |

![FastSLAM against the number of particles](figures/02_particle_sweep.png)

Motion noise, scaled from the sheet 09 $`\alpha`$, 100 runs each:

| $`\alpha`$ / sheet $`\alpha`$ | EKF ATE [m] | FastSLAM ATE [m] | EKF pose NEES mean (median) | FastSLAM pose NEES median | EKF joint NEES mean / DoF | EKF share above 95 % |
|---:|---:|---:|---:|---:|---:|---:|
| 0.1 | 0.074 ± 0.045 | 0.088 ± 0.052 | 2.91 (2.48) | 8.55 | 22.2 / 21.0 | 6 % |
| 0.3 | 0.174 ± 0.107 | 0.224 ± 0.145 | 3.35 (2.83) | 66.42 | 22.5 / 21.0 | 5 % |
| 1 | 0.444 ± 0.243 | 0.465 ± 0.289 | 4.23 (3.40) | 502.49 | 29.3 / 21.0 | 17 % |
| 3 | 1.163 ± 0.771 | 1.053 ± 0.856 | 26.64 (9.08) | 7.43e+03 | 455.6 / 21.0 | 69 % |

![NEES and ATE against the motion noise](figures/03_noise_sweep.png)

What the numbers teach:

| Observation | Why |
|---|---|
| FastSLAM with N = 100 has a larger mean error than EKF-SLAM: 0.500 m against 0.439 m. | FastSLAM 1.0 draws poses from the motion model. The draw ignores the reading of this step. |
| FastSLAM needs about 1000 particles for the EKF error. A step then costs 12 times more (2.11 ms against 0.18 ms). | Few particles fall where the readings agree. FastSLAM 2.0 changes the proposal (not built here). |
| EKF-SLAM is a little too confident: 4.30 is above the band 2.67 to 3.35. 18 % of the runs end above the 95 % point. | The EKF linearizes at an uncertain heading. With 0.1 times the sheet $`\alpha`$, the mean is 2.91, inside the band. |
| The simulator controller is not the cause. | Open-loop commands give 4.33. |
| FastSLAM is 9 to 170 times too confident: median NEES 26 (N = 1000) to 500 (N = 100). | The particles share one old path (Stage 6). Their spread shows only the recent uncertainty. |
| The best final particle path is not better than the online estimate: 0.493 m against 0.500 m. | All final particles share one old path. The genealogy has nothing to average. |
| At 3 times the sheet $`\alpha`$, FastSLAM has the smaller error: 1.053 m against 1.163 m. The EKF NEES rises to 26.6. | Large heading noise breaks the EKF linearization first. |

**Teach back.** FastSLAM with 1000 particles has a small error. Why is its NEES still far above 3?
Answer: the particles share one old path (Stage 6). The spread of the particles shows only the recent part of the uncertainty.

**Gap check.** The pose covariance of FastSLAM is the weighted spread of the particles. With N = 1 it is zero, so NEES has no value (NaN in the tables).
A few runs dominate the mean NEES of FastSLAM. The tables therefore also give the median.

### Stage 6: Path degeneracy

Each resampling step keeps some particles and drops others.
Look back in time from the final particles: they all descend from fewer and fewer ancestors.
Soon one ancestor remains. The old part of the path then has only one guess, and the map of that part too.

**Analogy.** Family names in an isolated village. After enough generations, everyone has the same family name.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k merge
```

**Observe.** Two laps around the world, 20 landmarks, 100 runs for each row:

| N | Resampling | Resamplings | One shared path up to step (of 600) | Ancestors at 90 % of the run | ATE, online [m] | ATE, best final path [m] | Landmark RMSE [m] | Median pose NEES |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 10 | SUS, every step | 600 | 581 ± 84 | 1.0 | 0.190 ± 0.125 | 0.190 ± 0.125 | 0.192 ± 0.132 | 4.06e+04 |
| 10 | multinomial, every step | 600 | 596 ± 4 | 1.0 | 0.185 ± 0.123 | 0.185 ± 0.123 | 0.186 ± 0.130 | 6.48e+04 |
| 10 | SUS if $`n_{eff} \lt N/2`$ | 315 | 582 ± 84 | 1.0 | 0.188 ± 0.120 | 0.188 ± 0.120 | 0.189 ± 0.129 | 5.54e+04 |
| 100 | SUS, every step | 600 | 554 ± 27 | 1.3 | 0.157 ± 0.115 | 0.156 ± 0.117 | 0.159 ± 0.123 | 257.30 |
| 100 | multinomial, every step | 600 | 566 ± 19 | 1.1 | 0.151 ± 0.090 | 0.151 ± 0.090 | 0.153 ± 0.095 | 287.95 |
| 100 | SUS if $`n_{eff} \lt N/2`$ | 364 | 552 ± 27 | 1.3 | 0.155 ± 0.100 | 0.155 ± 0.101 | 0.158 ± 0.105 | 293.21 |
| 1000 | SUS, every step | 600 | 336 ± 122 | 7.2 | 0.140 ± 0.076 | 0.139 ± 0.091 | 0.139 ± 0.097 | 56.89 |
| 1000 | multinomial, every step | 600 | 397 ± 97 | 4.8 | 0.173 ± 0.102 | 0.178 ± 0.111 | 0.181 ± 0.113 | 114.27 |
| 1000 | SUS if $`n_{eff} \lt N/2`$ | 375 | 355 ± 111 | 7.1 | 0.152 ± 0.088 | 0.153 ± 0.101 | 0.156 ± 0.105 | 81.51 |
| EKF-SLAM | none | 0 | n/a | n/a | 0.128 ± 0.088 | n/a | 0.130 ± 0.094 | 2.90 |

![Path degeneracy](figures/04_degeneracy.png)

What the numbers teach:

| Observation | Why |
|---|---|
| With 10 or 100 particles, only the last 3 to 8 % of the run keep more than one ancestor. | Each resampling drops some lines of descent. The losses add up over 600 steps. |
| 1000 particles keep 44 % of the path diverse: one shared path up to step 336 of 600. | More particles only delay the merge. |
| At N = 1000, SUS merges later than multinomial resampling (step 336 against 397). Its error is lower: 0.140 m against 0.173 m. | SUS adds less random loss per step (Stage 3). |
| The $`n_{eff}`$ rule halves the resampling steps at N = 10 (315 of 600). The merge point stays (582 against 581). | The rule skips steps with nearly equal weights. On those steps SUS loses almost nothing anyway. |
| On the loop, all FastSLAM variants come close to EKF-SLAM: 0.14 to 0.19 m against 0.128 m. | The second lap closes the loop for both filters. |

**Teach back.** Why does more particles not solve the problem?
Answer: the number of ancestors falls fast with each resampling, for any N. More particles only delay the merge.

**Gap check.** The course resamples at every step. L15 p35 (grid RBPF) adds the $`n_{eff}`$ rule. Sheet 09 does not use it.

### Stage 7: Cost per step against the map size

EKF-SLAM changes its whole covariance at each reading: $`(3 + 2n)^2`$ numbers (L13 p47).
FastSLAM updates one 2x2 EKF in each particle. Its resampling copies N maps (L14 p26).

**Analogy.** EKF-SLAM is one big spreadsheet where every cell depends on every other cell. FastSLAM is N small notebooks.

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.landmark_slam.experiments --only scaling --workers 1
```

**Observe.** Lawnmower path over 1000 landmarks, 1443 and 1466 steps (2 seeds), 6.2 readings per step, sensor range 0.45 m. One process, 2 runs per filter, median time per step in 20 bins of the map size.

| Filter | ms at n ≈ 100 | ms at n ≈ 300 | ms at n ≈ 1000 | Log-log slope, upper 80 % of n | Resamplings, seed 0 |
|---|---:|---:|---:|---:|---:|
| EKF-SLAM | 1.16 (n = 121) | 6.52 (n = 321) | 93.42 (n = 964) | 2.46 | none |
| FastSLAM N = 10 | 0.46 (n = 121) | 0.56 (n = 321) | 0.69 (n = 964) | 0.23 | 1443 |
| FastSLAM N = 100 | 1.01 (n = 121) | 1.59 (n = 321) | 3.19 (n = 964) | 0.64 | 1443 |
| FastSLAM N = 100, $`n_{eff}`$ rule | 0.98 (n = 121) | 1.55 (n = 321) | 3.09 (n = 964) | 0.63 | 939 |

![Time per step against the map size](figures/06_scaling.png)

What the numbers teach:

| Observation | Why |
|---|---|
| EKF-SLAM gets 80 times slower from 121 to 964 landmarks (1.16 ms to 93.4 ms). The slope is 2.46. | Each reading changes $`(3 + 2n)^2`$ numbers (L13 p47). Our guess for a slope above 2: the 32 MB covariance does not fit the CPU cache. |
| FastSLAM with N = 100 gets 3 times slower over the same range (1.01 ms to 3.19 ms). The slope is 0.64. | A reading costs $`O(N)`$. The resampling copy and the estimate cost $`O(N n)`$ per step. |
| The $`n_{eff}`$ rule cuts the resamplings from 1443 to 939 (seed 0). The time stays at 3.09 ms. | The copy is not the main cost. Our estimate of all n landmarks runs at every step. |
| Below about 100 landmarks, EKF-SLAM is faster: 0.25 ms against 0.58 ms at 26 landmarks. | The EKF matrices are small. FastSLAM pays a fixed cost for N particles. |

**Teach back.** Where is the $`O(NM)`$ term of L14 p26 in our code?
Answer: in `resample`, the line `self.mu[:, :n] = self.mu[idx, :n]` copies N maps of n landmarks.

**Gap check.** L14 p27-p29 shows a balanced tree that shares unchanged landmarks between particles: $`O(N \log M)`$. We did not build it.
Ours: the times include the estimate of each step. It gives the mean and covariance of each landmark.

### Stage 8: Unknown correspondences (extension)

Now the readings have no ids. Each filter must decide which landmark a reading belongs to.
EKF-SLAM makes one decision for all hypotheses (nearest neighbour). Each FastSLAM particle decides for itself (L14 p31-p32).

Our rule, the same for both filters: take the best landmark. Its Mahalanobis distance $`d^2`$ decides.
$`d^2 \le 10.6`$: update it. $`d^2 \gt18.4`$: make a new landmark. Between the two: ignore the reading.
The values are the 99.5 % and 99.99 % points of $`\chi^2(2)`$.

**Analogy.** A crowd at a station. A single guard must decide who is who. With many guards, each guard can follow a different guess.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam -k "unknown_association or never_read"
```

**Observe.** 100 runs per row. FastSLAM: N = 100, the particle with the largest weight at the end.

| Landmarks M | $`\alpha`$ / sheet | Filter | Wrong associations | Duplicates | Missed | Map RMSE [m] | ATE [m] | ATE, known ids [m] |
|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 9 | 1 | EKF-SLAM, NN | 0.00 % ± 0.00 | 0.13 ± 0.37 | 0.00 ± 0.00 | 0.416 ± 0.263 | 0.446 ± 0.243 | 0.444 ± 0.243 |
| 9 | 1 | FastSLAM N = 100, ML | 0.00 % ± 0.00 | 0.93 ± 1.45 | 0.00 ± 0.00 | 0.462 ± 0.315 | 0.493 ± 0.303 | 0.465 ± 0.289 |
| 9 | 3 | EKF-SLAM, NN | 0.35 % ± 1.69 | 0.56 ± 1.85 | 0.01 ± 0.10 | 1.076 ± 0.776 | 1.168 ± 0.746 | 1.163 ± 0.771 |
| 9 | 3 | FastSLAM N = 100, ML | 0.02 % ± 0.16 | 1.98 ± 2.20 | 0.00 ± 0.00 | 1.156 ± 0.969 | 1.271 ± 1.012 | 1.053 ± 0.856 |
| 25 | 1 | EKF-SLAM, NN | 0.37 % ± 1.16 | 0.42 ± 0.70 | 0.09 ± 0.32 | 0.318 ± 0.242 | 0.338 ± 0.241 | 0.335 ± 0.254 |
| 25 | 1 | FastSLAM N = 100, ML | 0.40 % ± 1.19 | 1.15 ± 1.81 | 0.10 ± 0.33 | 0.417 ± 0.290 | 0.443 ± 0.303 | 0.365 ± 0.261 |
| 25 | 3 | EKF-SLAM, NN | 1.22 % ± 2.74 | 2.51 ± 4.81 | 0.11 ± 0.35 | 1.019 ± 0.820 | 1.148 ± 0.941 | 1.004 ± 0.726 |
| 25 | 3 | FastSLAM N = 100, ML | 0.60 % ± 1.45 | 1.77 ± 1.54 | 0.14 ± 0.38 | 0.951 ± 0.689 | 1.013 ± 0.712 | 1.135 ± 0.772 |
| 50 | 1 | EKF-SLAM, NN | 2.30 % ± 1.85 | 1.80 ± 1.36 | 0.75 ± 0.80 | 0.319 ± 0.217 | 0.348 ± 0.228 | 0.325 ± 0.233 |
| 50 | 1 | FastSLAM N = 100, ML | 2.27 % ± 1.82 | 2.29 ± 1.61 | 0.77 ± 0.80 | 0.382 ± 0.277 | 0.407 ± 0.293 | 0.376 ± 0.278 |
| 50 | 3 | EKF-SLAM, NN | 6.03 % ± 5.69 | 14.04 ± 18.04 | 0.83 ± 0.99 | 0.910 ± 0.720 | 1.357 ± 1.150 | 0.931 ± 0.653 |
| 50 | 3 | FastSLAM N = 100, ML | 2.41 % ± 2.10 | 3.29 ± 1.97 | 0.69 ± 0.87 | 0.948 ± 0.693 | 1.054 ± 0.784 | 1.110 ± 0.774 |

![Unknown correspondences](figures/05_unknown_da.png)

What the numbers teach:

| Observation | Why |
|---|---|
| With 9 landmarks and the sheet $`\alpha`$, neither filter makes a wrong association. | The landmarks are far apart, compared with the reading noise. |
| With 50 landmarks and 3 times the sheet $`\alpha`$, EKF-SLAM makes 6.0 % wrong associations, FastSLAM 2.4 %. | EKF-SLAM keeps one pose hypothesis. FastSLAM decides for each pose hypothesis apart (L14 p31). |
| There, the EKF error rises from 0.931 m (known ids) to 1.357 m. FastSLAM stays at 1.054 m (1.110 m with known ids). | A wrong EKF update moves the whole state. A particle with a wrong decision loses weight. |
| The EKF map then has 14 duplicate landmarks per run. FastSLAM's best particle has 3.3. | After a wrong update, readings of the true landmark fall outside the gate. They make new landmarks. |
| At 9 landmarks, FastSLAM's best particle has more duplicates than the EKF map (0.93 against 0.13). | Not explained by a measurement here. Our guess: particles with a poor pose make a new landmark, and some survive. |
| The price: FastSLAM costs 20.8 ms per step at 50 landmarks, EKF-SLAM 3.7 ms. | Each particle compares the reading with each of its landmarks: $`O(N n)`$ per reading. |

**Teach back.** Why can a wrong association hurt EKF-SLAM more than FastSLAM?
Answer: EKF-SLAM keeps one hypothesis. A wrong update moves the whole state. A FastSLAM particle with a wrong association gets a small weight and disappears.

**Gap check.** The filters see the true ids only to count wrong associations. A test shuffles the id labels and gets the same map.

---

## 7. Results in one table

| Question | EKF-SLAM | FastSLAM 1.0 | Stage |
|---|---|---|---|
| Landmark RMSE on the course data, sheet 09 noise | 0.140 m | 0.295 ± 0.230 m (N = 100, 50 seeds) | 0 |
| Same, noise fitted to the data (0.1 times the sheet $`\alpha`$) | 0.116 m | 0.113 ± 0.059 m | 0 |
| ATE, 200 simulated runs | 0.439 ± 0.263 m | 0.500 ± 0.349 m (N = 100), 0.419 ± 0.276 m (N = 1000) | 5 |
| Pose NEES, time mean (3 = exact) | 4.30 (median 3.21) | median 500 (N = 100), 26 (N = 1000) | 5 |
| One shared path, 600-step loop | none | up to step 554 (N = 100), 336 (N = 1000) | 6 |
| Time per step at 964 landmarks | 93.4 ms | 3.19 ms (N = 100) | 7 |
| Wrong associations, 50 landmarks, 3 times the sheet $`\alpha`$ | 6.03 % | 2.41 % (N = 100) | 8 |

---

## 8. Teach-back exercises

| # | Exercise | Sheet 09 task | Where to change | What to observe |
|---|---|---|---|---|
| 1 | Write `sample_motion` again from L06 p24. | (a) | [`models.py:54`](models.py) | `test_particle_cloud_after_prediction_matches_the_ekf_covariance` passes. |
| 2 | Explain why sampling is the same as in the localization filter. | (a), question | none | Stage 1, teach back. |
| 3 | Write `_update_one` again from Alg. p2-p4. | (b) | [`fastslam.py:227`](fastslam.py) | The tests `zero_noise`, `same_map` and `tiny_case` pass. |
| 4 | Use $`R`$ instead of $`Q`$ in the weight. Measure 100 runs. | (b) | `fastslam.py`, line `self.logw +=` | Stage 2 gap check: ATE barely changes, NEES rises. |
| 5 | Run the demo with the framework value $`\mathrm{diag}(0.1, 0.1)`$. | (b), noise | `models.MEAS_COV_FRAMEWORK` | NIS of Stage 0, row 2. |
| 6 | Write `low_variance_resample` again from L09 p25. | (c) | [`fastslam.py:35`](fastslam.py) | The three resampling tests pass. |
| 7 | Replace SUS with multinomial resampling. Count the ancestors. | (c), question | `resampler=multinomial_resample` | Stage 6 table. |
| 8 | Resample only when $`n_{eff} \lt N/2`$. | beyond (c) | `resample="neff"` | Stage 6 table. |
| 9 | Set N = 1 and zero noise. | all | `FastSLAM1(1, ...)` | The path equals the truth (test). |
| 10 | Make the motion noise 3 times larger. Which filter fails first? | all | `--only noise` | Stage 5, noise table. |
| 11 | Stretch goal: the landmark tree of L14 p27-p29. | beyond | new code | Stage 7: the FastSLAM slope should fall. |
| 12 | Stretch goal: FastSLAM 2.0 (the proposal uses the reading). | beyond | new code | Stage 6: fewer merges for the same N. |

---

## 9. What is ours and what is the course's

| Item | Course | Ours |
|---|---|---|
| Odometry sampler, range-bearing model, landmark Jacobian | L06 p24, L07 p34, `fastslam.py:69-95` | Vectorized over particles; Jacobian with respect to the pose |
| FastSLAM 1.0 algorithm, known correspondences | Alg. p2-p4, sheet 09 | Log weights; slots in order of first reading; genealogy; estimate for NEES |
| SUS resampling | L09 p25, sheet09sol p5-p6 | `searchsorted` form; $`u_1`$ in $`(0, 1/N]`$ as on the slide |
| $`n_{eff}`$ resampling | L15 p34-p35 | Policy `"neff"` for FastSLAM |
| EKF-SLAM | L13 p22, p26, p27 | Odometry model, growing state, sparse update |
| Data reader | `read_data.py:1-73` | Python 3 port, NumPy arrays, writers, `ground_truth.dat` |
| Simulator, ground truth, metrics, experiments, figures, tests | none | All |
| Noise fit on the course data | none | Covariance matching, likelihood grid |
| Unknown correspondences | L14 p30-p32 (words only) | Both filters, the gate rule, the scores |

---

## 10. API/Interface

| Function or class | Input | Output |
|---|---|---|
| `FastSLAM1(n_particles, n_landmarks, alpha, meas_cov, resample, rng)` | `resample`: `"always"`, `"neff"` or `"never"` | Filter object |
| `FastSLAM1.step(u, ids, z, full=False)` | Odometry (3), ids (k), readings (k x 2) | `Estimate`: pose, pose covariance, landmarks, landmark covariances |
| `FastSLAM1.ancestor_profile()` | none | Distinct ancestors of the current particles at each step |
| `FastSLAM1.particle_path(k)` | Index of a current particle | Its path, (T + 1) x 3 |
| `FastSLAM1ML(n_particles, capacity, gate_match, gate_new)` | Readings without ids | `best_map()`: landmarks and creator ids of the best particle |
| `EKFSLAM(n_landmarks, alpha, meas_cov)` | as `FastSLAM1` | `Estimate`; `nis`: list of NIS values |
| `EKFSLAMNN(capacity, gate_match, gate_new)` | Readings without ids | `map()` |
| `low_variance_resample(weights, rng)` | Weights (N) | Parent indices (N) |
| `effective_sample_size(weights)` | Weights (N) | $`n_{eff}`$ |
| `simulator.simulate(SimConfig, seed)` | Configuration, seed | `SimRun`: landmarks, true poses, steps |
| `course_data.load_course()` | none | Landmarks (9 x 2), steps with ids 0..8 |
| `ekf_slam.innovation_report(steps, M, alpha, meas_cov)` | Steps, noise | Mean NIS, log likelihood, innovation moments |
| `ekf_slam.fit_meas_cov(steps, M, alpha)` | Steps, motion noise | Fitted $`R`$ (2 x 2, diagonal) |
| `metrics.nees_band(dof, runs)` | Degrees of freedom, number of runs | 95 % band of the mean NEES |

`slurms/landmark_slam.sh` variables:

| Variable | Default | Effect |
|---|---|---|
| `QUICK` | `0` | `1` runs 4 seeds per variant and writes the JSON to `$TMPDIR`. |
| `ONLY` | all 7 experiments | Comma list. A partial run merges into the existing JSON. |
| `WORKERS` | `SLURM_CPUS_PER_TASK` (32) | Number of processes. |

---

## 11. Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Tests in the Slurm job | `tools/submit.sh slurms/landmark_slam.sh` | Slurm 26014067, AMD EPYC 9554: 37 passed in 2.3 s. Slurm 26013791: 37 passed in 5.0 s. |
| Tests on the interactive node | `pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam` | 37 passed in 6.7 s. |
| Demo, course data | `pixi run --frozen -e pora python -m fundamentals.landmark_slam.demo` | Same numbers on both nodes: landmark RMSE 0.140 m (EKF) and 0.194 m (FastSLAM), NIS 0.036. |
| Experiments | the same job | 6,900 runs in 146 s on 32 processes. Course study 9 s, scaling study 97 s. Job 4 min 24 s. |
| Same results twice | compare the JSON of jobs 26013791 and 26014067 | 50,346 values equal. Only the times differ: EKF at 964 landmarks 93.6 ms and 93.4 ms. |
| Smoke test | `python -m fundamentals.landmark_slam.experiments --quick --workers 8` | 2 min 11 s on the interactive node, before the first job. |
| Figures | `python -m fundamentals.landmark_slam.experiments --plot-only` | 10 PNG files (0.7 MB) and the JSON (1.1 MB) in `figures/`. |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py fundamentals/landmark_slam/README.md` | 0 `long` findings. |
| Logs | `logs/landmark_slam_26014067.out`, or the same name in `$IMV_LOGS` | Tests, demo output, progress, summary. The `.err` file has only pixi warnings about `pixi.toml`. |

### What did not run, and what the tests do not cover

| Item | Status |
|---|---|
| The log-time landmark tree (L14 p27-p29) | Not built. FastSLAM copies whole maps when it resamples. |
| FastSLAM 2.0 | Not built. Exercise 12. |
| Grid-based RBPF SLAM (L15) | Not in this lesson. Only the $`n_{eff}`$ rule of L15 p34-p35 is here. |
| True poses of the course data | Do not exist. Stage 0 uses NIS and the likelihood instead. |
| The original course framework | Not run. It is Python 2 (`fastslam.py:181`, `:184`, `:194`) and untrusted. This lesson is a new program. |
| Live plots of the framework (`misc_tools.py:42-119`) | Replaced by one figure in `demo.py`. |
| Motion noise of the course data | Only an EKF likelihood fit. The fit assumes a consistent EKF. |
| Timing | One CPU core per process. The times of Stages 5, 6 and 8 come from 32 parallel processes. Only Stage 7 runs alone. |
| Exercise 4 numbers (weight with $`R`$) | Measured on the interactive node with a scratch script, not in the Slurm job. |
| Git state of the reused code (2026-11-28) | `isaac-sim/lime_lab/sensor_fusion.py` is not in git yet. Commit it with this lesson, or `_repo.py` fails on a fresh clone. |
| NEES protocol script | `nees_1000_runs.py` is in the gitignored folder `pora_solutions/_notes/_review/`. The test keeps its band values (10.71, 11.29). |

---

## 12. Source and license

| Item | Value |
|---|---|
| Course page | <http://ais.informatik.uni-freiburg.de/teaching/ss23/robotics/index_en.php> (fetched 2026-11-28) |
| Lecturers | Tim Welschehold, Daniel Büscher, Lukas Luft (sheet 09 header). L14 slides by Kshitij Sirohi, partly from Mike Montemerlo. |
| License | The page gives no license. The files stay private in `third_party/_web/freiburg_ss23/` (gitignored). |
| Copied into this folder | No slide text, no slide figure, no data file. Only page numbers, line numbers and equations in our notation. |
| Manifest with SHA-256 | `third_party/_web/freiburg_ss23/MANIFEST.md` |
| Ours | All code, tests, figures, the Slurm script and this README. |
