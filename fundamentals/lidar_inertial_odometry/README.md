# Lesson: LiDAR-Inertial Odometry with a Controlled Voxel Size and Two Residual Kinds (`fundamentals/lidar_inertial_odometry/`)

Method: GenZ-LIO. Lee, Lim, Kim, Rho, Lee, Park, Hong, Choi, Jo and Han, IEEE Transactions on Field Robotics, vol. 3, pp. 1110-1139, 2026, [arXiv 2603.16273](https://arxiv.org/abs/2603.16273).
Source: `cocel-postech/genz-lio`, commit `51527d0` (2026-11-30), GPL-2.0-only, in the submodule [`third_party/genz-lio`](https://github.com/cocel-postech/genz-lio/tree/51527d09e7826ba6280e027506f04b67e9e61b0a).
Digest of the source and of the paper: `genz-lio.md`, a private note.
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of that commit.
"The paper" means arXiv 2603.16273, version 3.

## 1. Overview

### 1.1 One-page summary

A LiDAR-inertial odometry (LIO) estimates the motion of a sensor from laser scans and an IMU.
It thins each scan with a voxel grid. Then it fits the thinned scan to a map.
Two choices decide how well this works.
The first choice is the size of the voxels. One size does not fit a small room and a large hall.
The second choice is the kind of residual. A point-to-plane residual needs flat surfaces.

GenZ-LIO sets the voxel size with a feedback controller.
It adds a point-to-point residual for each scan point that lies on no plane.
It gives each residual a variance, so that a weak match gets a small weight.
This lesson builds these parts in NumPy on simulated sensors and measures them.
It also runs the original program on the same simulated data.

Analogy (ours): a thermostat and a dark corridor.
A thermostat does not know the house. It measures the temperature and turns the valve until the value is right.
The controller measures the number of points and turns the voxel size until the number is right.
In a dark corridor, a hand on the wall tells you the distance to the wall.
It does not tell you how far you walked. A coat hook that you touch does.
The wall is a point-to-plane residual. The coat hook is a point-to-point residual.

| Stage | Question | File | Evidence |
|---|---|---|---|
| 1. IMU propagation and deskew | Where is the sensor between two scans? | [`eskf.py`](eskf.py), [`odometry.py`](odometry.py) | tests |
| 2. Leaf-size controller | How many points does the update get? | [`voxelize.py`](voxelize.py) | experiments `voxel`, `controller`, `plant` |
| 3. Voxel map and search | Which plane or map point belongs to a scan point? | [`voxel_map.py`](voxel_map.py) | experiment `search` |
| 4. Two residual kinds | What does one match tell the filter, and how much? | [`residuals.py`](residuals.py) | experiments `corridor`, `lambda` |
| 5. Iterated update | How do the IMU and the matches give one pose? | [`eskf.py`](eskf.py) | tests |
| 6. The corridor | What if the scene does not fix the pose? | [`experiments.py`](experiments.py), [`oracle.py`](oracle.py) | experiment `corridor`, the original program |

Measured on 2026-12-08, Slurm job 26172378, Intel Xeon E5-2640 v4 (2.4 GHz). Section 12 sets these numbers beside the paper.
Section 15 names the two measurements that ran after the job.

| Question | Answer |
|---|---|
| Does the point residual help in a corridor with small clutter? | Yes. World `piles`: ATE 2.45 m with planes only, 0.49 m with both kinds (20 m walk, 5 seeds). |
| Does the variance rule of the paper matter? | Yes. One fixed variance for all residuals gives 1.40 m. Without the discretization term: 2.75 m. |
| Does the point residual help in a bare corridor? | No. World `flat`: 6.7 m with planes only, 15.8 m with both kinds. |
| What does the original program do in the bare corridor? | It also fails: 15.9 m with planes only, 13.4 m with both kinds. |
| Does the controller bound the load from a room into a hall? | Yes. 95th percentile of the point count: 3829 adaptive, 7148 with a fixed leaf of 0.25 m. |
| Does the bounded load cost accuracy? | Not against 0.25 m: ATE 0.58 m against 0.59 m. A leaf of 0.10 m gives 0.33 m for twice the update time. |
| Does the gain schedule of the paper track best in our world? | No. IAE 4808 for the schedule, 2345 for fixed largest gains. Stage 2 shows the reason. |
| Does our controller agree with the original controller? | Yes. On the same clouds the leaf sizes differ by 1.20e-03 m at most (413 scans). |
| What does the voxel-pruned search save? | It evaluates 49 points for one query, not 372. The nearest point is the same in 99.8 % of the queries. |

![One corridor walk: one scan from above, the error along the corridor and the condition number](figures/00_demo.png)

### 1.2 Quick reference

| Task | Command (from the repository root) |
|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry` |
| Demo | `pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.demo` |
| Smoke test of all experiments | `pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --quick` |
| All experiments | `pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --workers 4` |
| Figures | `pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.plots` |
| All steps as one batch job | `tools/submit.sh slurms/genz_lio_lesson.sh` |
| The original program on our data | `python -m fundamentals.lidar_inertial_odometry.oracle` in an environment with `genz-lio` (section 13) |

| File | Content |
|---|---|
| [`so3.py`](so3.py) | Rotations: exponential, logarithm, right Jacobian |
| [`scene.py`](scene.py) | Simulated worlds, a spinning LiDAR with motion distortion, an IMU with noise and bias |
| [`voxelize.py`](voxelize.py) | Voxel grid, scale indicator, setpoint, PD controller with scheduled gains |
| [`voxel_map.py`](voxel_map.py) | Hashed voxel map with a plane fit for each voxel, candidate voxels, pruned search |
| [`residuals.py`](residuals.py) | The two residuals, their Jacobians and variances, condition numbers |
| [`eskf.py`](eskf.py) | Error state on a manifold, IMU propagation, iterated update |
| [`odometry.py`](odometry.py) | One cycle: propagate, deskew, voxelize, match, update, insert |
| [`experiments.py`](experiments.py) | The measurements, into [`data/results.json`](data/results.json) |
| [`oracle.py`](oracle.py) | The original program on the same sequences, into [`data/upstream_results.json`](data/upstream_results.json) |
| [`demo.py`](demo.py), [`plots.py`](plots.py) | The figures in `figures/` |
| [`tests/`](tests) | 23 tests of our code and 4 tests against the original program |

### 1.3 Source rule

Upstream has the license GPL-2.0-only. This repository has the license Apache-2.0.
So this lesson holds no upstream file and no translated upstream function.
We wrote the code from the equations of the paper.
An upstream path with a line number is a pointer for the reader. It is not the origin of our code.
The original program runs from its own wheel in an environment outside this repository.
[`oracle.py`](oracle.py) and [`tests/test_upstream_oracle.py`](tests/test_upstream_oracle.py) import it. Without the wheel, these 4 tests skip.
Section 16 lists what is from the paper and what is our own choice.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| Scan | All points of one turn of the LiDAR. One turn takes 0.1 s here. |
| Deskew | Move each point to the sensor frame at the end of the scan. |
| Leaf size | Side of one cube of the voxel grid that thins the scan. |
| Probe | The scan thinned with the leaf size of the last scan. The controller measures it. |
| Scale indicator | Median range of the probe, as a mean over the last 5 scans. |
| Setpoint | The number of points that the controller wants. |
| Root voxel | One cube of the map. Its side is fixed. |
| Plane residual | Distance from a scan point to the plane of a map voxel. |
| Point residual | Distance from a scan point to the nearest stored map point. |
| Hybrid metric | Both residual kinds in one update. |
| Degenerate | The scene does not fix the pose in one or more directions. |
| ATE | Absolute trajectory error: root mean square of the position error over all scans. |
| IAE | Integral of the absolute tracking error of the controller. |

### 2.2 Symbols

| Symbol | Meaning | Unit |
|---|---|---|
| $`d_t`$ | leaf size of scan $`t`$ | m |
| $`\bar m_t`$ | scale indicator | m |
| $`N_{\mathrm{desired}}`$, $`N_{\mathrm{temp}}`$ | setpoint, points in the probe | 1 |
| $`e_t`$ | tracking error | 1 |
| $`K_p`$, $`K_d`$ | gains of the controller | m, m s |
| $`d_{\mathrm{root}}`$ | side of a root voxel | m |
| $`\mathbf{R}`$, $`\mathbf{t}`$, $`\mathbf{v}`$ | rotation, position and velocity of the sensor | 1, m, m/s |
| $`\mathbf{b}_g`$, $`\mathbf{b}_a`$, $`\mathbf{g}`$ | gyro bias, accelerometer bias, gravity | rad/s, m/s^2, m/s^2 |
| $`\mathbf{n}`$, $`\mathbf{q}`$ | normal and center of a plane | 1, m |
| $`\mathbf{p}`$, $`\mathbf{p}'`$ | scan point in the sensor frame, target point in the world | m |
| $`R_{\mathrm{pl}}`$, $`R_{\mathrm{po}}`$ | variance of a plane residual, of a point residual | m^2 |
| $`\lambda_{\mathrm{po}}`$ | scale of the point variance | 1 |
| $`\mathbf{H}`$, $`\mathbf{K}`$, $`\mathbf{P}`$ | Jacobian, Kalman gain, covariance of the state | |

## 3. Core Architecture

One cycle handles one scan. [`odometry.py`](odometry.py) `register_scan` runs it. Upstream: [`GenZLIO.cpp:197-291`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/GenZLIO.cpp#L197-L291).

```mermaid
flowchart TD
    A["IMU samples of one scan"] --> B["Stage 1: propagate the state and the covariance to the scan end"]
    B --> C["Stage 1: deskew, all points in the frame of the scan end"]
    C --> D["Stage 2: probe with the leaf size of the last scan"]
    D --> E["Stage 2: scale indicator, setpoint, PD step, new leaf size d"]
    E --> F["Stage 2: map cloud at d/2, update cloud at d"]
    F --> G["Stage 3: search a plane for each point, else the nearest stored point"]
    G --> H["Stage 4: residuals, Jacobians and variances of both kinds"]
    H --> I["Stage 5: iterated Kalman update, up to 4 passes"]
    I -->|"not converged"| G
    I --> J["Insert the map cloud into the voxel map"]
    J --> A
```

The state has 18 error numbers: position, rotation, velocity, gyro bias, accelerometer bias and gravity.
The simulated sensors of [`scene.py`](scene.py):

| Sensor | Model | Source of the numbers |
|---|---|---|
| LiDAR | 32 beams from -45 to +45 degrees, 360 columns, 10 turns in a second, range noise 0.02 m | Our choice: a wide-angle spinning LiDAR |
| LiDAR range | 15 m in the corridor worlds, 100 m in the room-and-hall world | Our choice. 15 m keeps the end walls of the corridor out of range. |
| Motion distortion | Each column has its own time in the scan. The sensor moves while it measures. | Paper, Section III |
| IMU | 200 samples in a second, white noise and a bias that walks | Noise numbers of the EuRoC ADIS16448 calibration in [OpenVINS](https://github.com/rpng/open_vins/blob/master/config/euroc_mav/kalibr_imu_chain.yaml) |
| Start | The sensor stands still for 1 s. Then it moves on a smooth path with sway. | Our choice. Upstream also needs a start at rest. |

## 4. Prerequisites

| Item | Value |
|---|---|
| Environment | The pixi environment `pora` of this repository (NumPy, SciPy, Matplotlib, pytest) |
| Computer | CPU only. One scan takes 96 ms in our NumPy filter (world `piles`, one core). |
| Submodule | `third_party/genz-lio`. Only section 13 needs it. The lesson code does not read it. |
| The original program | Optional. The wheel `genz-lio` in an environment of your own (section 13). |
| Knowledge | A Kalman filter and rotations as matrices. [`fundamentals/landmark_slam`](../landmark_slam) shows a simpler estimator. |

## 5. Quickstart

Run each command in the root folder of the repository.

1. Run the tests (23 tests, 10 s in the batch job; 4 more tests skip without the original program).

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry
   ```

2. Run the demo. It walks 12 m in the corridor world `foliage` with both filters.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.demo
   ```

3. Look at `figures/00_demo.png`. The plane-only filter falls behind. The hybrid filter stays near the truth.

4. Run all experiments and make the figures. With 32 workers the experiments took about 6 minutes (section 15).
   We did not time them with 4 workers.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --workers 4
   pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.plots
   ```

## 6. Stage 1: IMU propagation and deskew

A LiDAR gives a scan 10 times in a second. The IMU gives 200 samples in a second.
Between two scans, the filter adds up the IMU samples. This gives a first guess of the new pose.
The guess gets worse with time, so the covariance of the state grows.
The sensor also moves while it measures one scan. So the raw scan is bent.
The IMU poses inside the scan put each point back to its place.

**Analogy (ours).** A ship without a view of the coast sails by compass and log. This is the propagation.
A photo from a moving train is smeared. If you know the speed, you can shift each pixel back. This is the deskew.

**Equations.** One IMU step moves the rotation by the measured rate without the bias.
In symbols: $`\mathbf{R}^{+} = \mathbf{R}\,\mathrm{Exp}((\boldsymbol{\omega} - \mathbf{b}_g)\,\Delta t)`$.
The velocity gets the measured acceleration in the world frame, and gravity (FAST-LIO, arXiv 2010.08196, Section III-C).

```math
\textcolor{#3078db}{\mathbf{v}^{+}} = \textcolor{#3078db}{\mathbf{v}} + \left(\textcolor{#3078db}{\mathbf{R}}\,(\textcolor{#168874}{\mathbf{a}} - \textcolor{#3078db}{\mathbf{b}_a}) + \textcolor{#3078db}{\mathbf{g}}\right)\Delta t
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{v}^{+}} &\quad \textcolor{#3078db}{\textbf{new velocity}\text{: after one IMU step}}
\\ \textcolor{#3078db}{\mathbf{v}} &\quad \textcolor{#3078db}{\textbf{old velocity}\text{: before the step}}
\\ \textcolor{#3078db}{\mathbf{R}} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: turns the sample into the world frame}}
\\ \textcolor{#168874}{\mathbf{a}} &\quad \textcolor{#168874}{\textbf{accelerometer sample}\text{: specific force in the sensor frame}}
\\ \textcolor{#3078db}{\mathbf{b}_a} &\quad \textcolor{#3078db}{\textbf{accelerometer bias}\text{: a slow error of the sensor}}
\\ \textcolor{#3078db}{\mathbf{g}} &\quad \textcolor{#3078db}{\textbf{gravity}\text{: a state, found at the start}}
\end{aligned}
```

The covariance follows the slopes of this step.

```math
\textcolor{#bd601c}{\mathbf{P}^{+}} = \textcolor{#7d6cc4}{\mathbf{F}}\,\textcolor{#bd601c}{\mathbf{P}}\,\textcolor{#7d6cc4}{\mathbf{F}}^\top + \textcolor{#bd601c}{\mathbf{Q}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\mathbf{P}^{+}} &\quad \textcolor{#bd601c}{\textbf{new covariance}\text{: after one IMU step}}
\\ \textcolor{#7d6cc4}{\mathbf{F}} &\quad \textcolor{#7d6cc4}{\textbf{transition matrix}\text{: slopes of the step in the error state}}
\\ \textcolor{#bd601c}{\mathbf{P}} &\quad \textcolor{#bd601c}{\textbf{old covariance}\text{: before the step}}
\\ \textcolor{#bd601c}{\mathbf{Q}} &\quad \textcolor{#bd601c}{\textbf{process noise}\text{: from the noise numbers of the IMU}}
\end{aligned}
```

The deskew moves a point from its own time $`\tau`$ to the scan end $`e`$.
In symbols: $`\mathbf{p}_e = \mathbf{R}_e^\top(\mathbf{R}_\tau\,\mathbf{p}_\tau + \mathbf{t}_\tau - \mathbf{t}_e)`$.
Upstream pointers: start at rest [`ImuProcessor.cpp:78-122`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ImuProcessor.cpp#L78-L122), forward propagation [`ImuProcessor.cpp:124-184`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ImuProcessor.cpp#L124-L184), deskew [`ImuProcessor.cpp:186-212`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ImuProcessor.cpp#L186-L212).

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry -k "exp_and_log or right_jacobian or boxplus or propagation or ideal_imu or deskew"
```

**Observe.** The six tests pass. Each test holds one fact:

| Fact | Test | Limit in the test |
|---|---|---|
| The matrix $`\mathbf{F}`$ equals the finite differences of the step | `test_propagation_jacobian_against_finite_differences` | 1e-7 |
| An IMU without noise follows the true path for 5 s | `test_ideal_imu_follows_the_true_path` | 2 mm in position, 2e-4 in the rotation matrix |
| The motion bends the raw scan | `test_deskew_puts_the_points_back_on_the_walls` | Largest wall distance above 0.05 m |
| The deskew puts the points back on the walls | the same test | Largest wall distance below 0.005 m |

**Teach back.**

| Question | Answer |
|---|---|
| Why does the covariance grow in the propagation? | Each IMU sample has noise. The term $`\mathbf{Q}`$ adds it in each step. |
| Why must the sensor stand still at the start? | The mean accelerometer sample at rest gives the direction of gravity. The mean gyro sample gives the gyro bias. |
| Which frame holds the deskewed scan? | The sensor frame at the end of the scan. The update estimates the pose of that moment. |
| What does the deskew use that can be wrong? | The IMU poses inside the scan. A wrong bias bends the scan a little. |

**Gap check.**

| Gap | Fact |
|---|---|
| Extrinsics | The paper has a rotation and an offset between LiDAR and IMU. Here both sensors share one frame. |
| Integration | We use one sample for one step. Upstream uses the mean of two samples ([`ImuProcessor.cpp:152-153`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ImuProcessor.cpp#L152-L153)). |
| Gravity | Upstream scales the accelerometer so that gravity has the length 9.81 ([`ImuProcessor.cpp:155`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ImuProcessor.cpp#L155)). We do not. |
| Time stamps | Our simulated points have exact times. Real drivers give them in several formats ([`Preprocessor.cpp:59-146`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/Preprocessor.cpp#L59-L146)). |

## 7. Stage 2: the leaf-size controller

The update needs enough points, but not too many. Too few points give a weak estimate.
Too many points cost time and add little.
A fixed leaf size gives a point count that changes with the scene.
The controller measures the count and changes the leaf size for each scan.
It wants more points in a large scene, because the points there lie far apart and constrain less.

**Analogy (ours).** A shower valve. You feel the water and turn the valve a little.
A valve that reacts strongly near the hot end needs small turns there.
The gain schedule does this. It makes small turns in a small scene.
It makes large turns for a large error in an open scene.

**Equations.** The setpoint rises with the scale of the scene (paper, Section IV-C).

```math
\textcolor{#3078db}{N_{\mathrm{desired}}} = \textcolor{#7d6cc4}{N_{\min}} + (\textcolor{#7d6cc4}{N_{\max}} - \textcolor{#7d6cc4}{N_{\min}})\left(1 - \left(1 - \frac{\min(\textcolor{#168874}{\bar m_t}, \textcolor{#7d6cc4}{\tau_m})}{\textcolor{#7d6cc4}{\tau_m}}\right)^{\textcolor{#7d6cc4}{p}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{N_{\mathrm{desired}}} &\quad \textcolor{#3078db}{\textbf{setpoint}\text{: points that the controller wants}}
\\ \textcolor{#7d6cc4}{N_{\min}} &\quad \textcolor{#7d6cc4}{\textbf{lowest setpoint}\text{: 1,000 points}}
\\ \textcolor{#7d6cc4}{N_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{highest setpoint}\text{: 4,000 points}}
\\ \textcolor{#168874}{\bar m_t} &\quad \textcolor{#168874}{\textbf{scale indicator}\text{: smoothed median range of the probe}}
\\ \textcolor{#7d6cc4}{\tau_m} &\quad \textcolor{#7d6cc4}{\textbf{scale threshold}\text{: 30 m}}
\\ \textcolor{#7d6cc4}{p} &\quad \textcolor{#7d6cc4}{\textbf{exponent}\text{: 2, for a flat top of the curve}}
\end{aligned}
```

The median comes from the probe, not from the raw scan (paper, Section IV-A; [`ScaleAwareVoxelizer.cpp:30-53`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ScaleAwareVoxelizer.cpp#L30-L53)).
A PD step moves the leaf size (paper, Section IV-D and IV-E; [`ScaleAwareVoxelizer.cpp:67-89`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ScaleAwareVoxelizer.cpp#L67-L89)).

```math
\textcolor{#3078db}{d_t} = \mathrm{clip}\!\left(\textcolor{#3078db}{d_{t-1}} - \textcolor{#c05192}{K_p}\,\textcolor{#bd601c}{e_t} - \textcolor{#c05192}{K_d}\,\textcolor{#bd601c}{\Delta e_t},\ d_{\min},\ d_{\max}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{d_t} &\quad \textcolor{#3078db}{\textbf{new leaf size}\text{: for this scan}}
\\ \textcolor{#3078db}{d_{t-1}} &\quad \textcolor{#3078db}{\textbf{old leaf size}\text{: from the last scan}}
\\ \textcolor{#c05192}{K_p} &\quad \textcolor{#c05192}{\textbf{P gain}\text{: leaf change for one point of error}}
\\ \textcolor{#bd601c}{e_t} &\quad \textcolor{#bd601c}{\textbf{tracking error}\text{: wanted points minus measured points}}
\\ \textcolor{#c05192}{K_d} &\quad \textcolor{#c05192}{\textbf{D gain}\text{: acts on the change of the error}}
\\ \textcolor{#bd601c}{\Delta e_t} &\quad \textcolor{#bd601c}{\textbf{error rate}\text{: error change divided by the scan period}}
\end{aligned}
```

The error is $`e_t = N_{\mathrm{desired}} - N_{\mathrm{temp}}`$. The limits are $`d_{\min}`$ = 0.02 m and $`d_{\max}`$ = 1.0 m.
The controller has no integral term. The setpoint moves with the scene, so an integral would collect old error (paper, Section IV-B).
The gains depend on the scale and on the error (paper, Section IV-E).

```math
\textcolor{#c05192}{K_p} = \textcolor{#7d6cc4}{K_{p,\min}} + (\textcolor{#7d6cc4}{K_{p,\max}} - \textcolor{#7d6cc4}{K_{p,\min}})\sqrt{\textcolor{#168874}{\phi}\,\textcolor{#bd601c}{\psi_p}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K_p} &\quad \textcolor{#c05192}{\textbf{P gain}\text{: the D gain has the same form}}
\\ \textcolor{#7d6cc4}{K_{p,\min}} &\quad \textcolor{#7d6cc4}{\textbf{smallest gain}\text{: 5e-6}}
\\ \textcolor{#7d6cc4}{K_{p,\max}} &\quad \textcolor{#7d6cc4}{\textbf{largest gain}\text{: 5e-5}}
\\ \textcolor{#168874}{\phi} &\quad \textcolor{#168874}{\textbf{scale term}\text{: 0 for small scenes, 1 at 30 m}}
\\ \textcolor{#bd601c}{\psi_p} &\quad \textcolor{#bd601c}{\textbf{error term}\text{: 0 without error, 1 for a large error}}
\end{aligned}
```

The scale term is $`\phi = \min(\bar m_t, \tau_m) / \tau_m`$.
The error term is $`\psi_p = \min(\lvert e_t \rvert, \lambda_p N_{\mathrm{desired}}) / (\lambda_p N_{\mathrm{desired}})`$ with $`\lambda_p`$ = 0.1.
The D gain uses the error rate, the range 5e-8 to 5e-7 and $`\lambda_d`$ = 0.2.
The map gets a finer cloud than the update (paper, Section IV-F).
The leaf size is $`d_t / 2`$ for the map and $`d_t`$ for the update.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry -k "downsample or setpoint or controller_moves or tracking"
pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --only voxel,controller,plant
```

**Observe.** Experiment `voxel`: a 40 m walk from a 4 m room through a narrow passage into an 80 m hall.
The filter runs with the hybrid metric. Mean of 3 seeds:

| Leaf rule | ATE (m) | Points, mean | Points, 95th percentile | Update time, mean (ms) | Update time, 95th percentile (ms) |
|---|---:|---:|---:|---:|---:|
| Adaptive (paper rule) | 0.58 | 2807 | 3829 | 70 | 97 |
| Fixed 0.10 m | 0.33 | 7690 | 9716 | 142 | 199 |
| Fixed 0.25 m | 0.59 | 4678 | 7148 | 100 | 158 |
| Fixed 0.50 m | 1.55 | 2968 | 4950 | 77 | 120 |

The adaptive rule has the smallest load and the smallest spread of the load.
Its accuracy equals the fixed leaf of 0.25 m. The fixed leaf of 0.10 m is more accurate and costs twice the time.
A fixed leaf of 0.50 m has a similar mean load, but its error is more than twice as large.
So the gain of the adaptive rule here is a bounded load, not a better accuracy.

![Leaf size, point count and update time on the walk from the room into the hall](figures/03_voxelization.png)

Experiment `controller`: five gain rules on the same 615 scans of a walk into the hall and back. No filter runs.

| Gain rule | IAE (points times seconds) | Overshoot |
|---|---:|---:|
| Scale and error (paper) | 4808 | 0.31 |
| Error only | 3602 | 0.22 |
| Scale only | 5564 | 0.35 |
| Fixed, smallest gains | 20412 | 0.68 |
| Fixed, largest gains | 2345 | 0.22 |

The schedule of the paper is not the best rule here. Fixed largest gains track better.
Experiment `plant` shows why. It counts the points of one scan for 41 leaf sizes from 0.20 to 0.30 m.

| Scan | Raw points | Count at 0.20 m | Count at 0.25 m | Count at 0.30 m | Steps with a rising count (of 40) | Largest rise |
|---|---:|---:|---:|---:|---:|---:|
| Room | 11520 | 2746 | 1718 | 1108 | 17 | 194 |
| Hall | 11520 | 7830 | 7147 | 6567 | 3 | 22 |

![Point count against the leaf size for one scan in the room and one in the hall](figures/06_plant.png)

In the hall the count falls smoothly with the leaf size. In the room it does not.
The four walls of the room stand 1, 2, 2 and 3 m from the sensor. Each distance is a multiple of 0.25 m.
At a leaf size of 0.25 m, each wall lies on a face of the voxel grid.
The range noise then puts the points of one wall into two layers of voxels, and the count is high.
From 0.250 to 0.255 m the count falls by 435 points. That is a slope of 87,000 points for one meter.
The gain times this slope is the loop gain. Above 1, each step goes past the setpoint.
The schedule gives the gain 1.78e-05 in the room, so the loop gain is 1.6.
The count of the schedule then swings between 1,263 and 1,676 points while the sensor stands still.
The smallest gain has a loop gain of 0.4. It does not swing, but it is slow in the hall.
The largest gain has a loop gain of 4.4. It jumps away from the steep part and settles where the curve is flat.
The steep part comes from our box-shaped room. It is not a statement about real scans.
The paper reports the same effect for fixed gains in a small scene (Section VI-D).

![The five gain rules: point count and leaf size over time](figures/04_controller.png)

The original controller gives the same leaf sizes as ours on the same clouds:

| Quantity | Largest difference over 413 scans |
|---|---:|
| Leaf size | 1.20 mm (mean 0.084 mm) |
| Setpoint | 5.0 points |
| Scale indicator | 0.048 m |
| Points in the update cloud | 28 points |
| Range of the upstream leaf size in this run | 0.19 to 0.72 m |

**Teach back.**

| Question | Answer |
|---|---|
| Why does a large scene get more points? | Its points lie far apart. The same count covers the scene more thinly. |
| Why is the exponent 2 and not 1? | The curve then meets the highest setpoint with slope 0. The setpoint does not jump at 30 m. |
| Why no integral term? | The setpoint moves with the scene. An integral would add up error from each change. |
| The count is too low. Which way does the leaf size go? | Down. The error is positive and the step subtracts it. |
| Why two clouds? | The map needs detail for the next scans. The update needs speed now. |

**Gap check.**

| Gap | Fact |
|---|---|
| Our room | The count against the leaf size is not smooth there. A real room has furniture and no exact voxel alignment. |
| Other strategies | The paper compares with LOCUS 2.0, AdaLIO and LIVOX-CAM. We compare only with fixed leaf sizes. |
| Gain numbers | The six gain limits are from the paper. We did not tune them for our LiDAR. |
| Time | Our times are NumPy times. They show the trend with the point count, not the speed of the C++ code. |

## 8. Stage 3: the voxel map and the search

The map is a hash table of cubes with a fixed side, the root voxels.
Each voxel keeps its first points. If these points are flat, the voxel also keeps a plane.
For a scan point, the filter first looks for a plane. Without a plane it looks for the nearest stored point.
The nearest point can be in a neighbor voxel. A search in all 26 neighbors costs time.

**Analogy (ours).** You lost a key on a tiled floor and you know the tile where it fell.
The key can roll a short way. In the middle of the tile, you search this tile only.
Near an edge, you also search the next tile. Near a corner, you search three more tiles.
You do not search a tile that is farther away than a key that you see already.

**Equations.** Each axis of the voxel has three parts. The part of the query selects the neighbors (paper, Section V-B).

| Part of the voxel | Neighbor voxels | Candidate voxels |
|---|---:|---:|
| Center | 0 | 1 |
| At one face | 1 | 2 |
| At one edge | 3 | 4 |
| At one corner | 7 | 8 |

The search keeps the distance $`d_{\mathrm{closest}}`$ to the best point so far. It starts at the threshold $`\tau_{\mathrm{closest}}`$.
The distance $`d_{\mathrm{nbr}}`$ goes from the query to the face, edge or corner that it shares with a neighbor.
The search skips a neighbor when $`d_{\mathrm{nbr}} \ge d_{\mathrm{closest}}`$ (paper, Algorithm 2).
Upstream pointers: candidates [`VoxelPrunedSearch.cpp:342-390`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/VoxelPrunedSearch.cpp#L342-L390), distance to a neighbor [`VoxelPrunedSearch.cpp:392-424`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/VoxelPrunedSearch.cpp#L392-L424), the skip test [`VoxelPrunedSearch.cpp:544`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/VoxelPrunedSearch.cpp#L544).
The plane of a voxel is the eigenvector of the smallest eigenvalue of its point covariance.
The plane also gets a 6x6 covariance from the covariances of its points (VoxelMap, arXiv 2109.07082; [`VoxelMap.hpp:155-295`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/VoxelMap.hpp#L155-L295)).

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry -k "plane_fit or no_planes or candidate or pruned or copies"
pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --only search
```

**Observe.** Experiment `search`: 1825 queries against a corridor map of 1857 voxels and 34577 points.
"Same point" compares with the search in all 27 voxels.

| Search rule | Voxels accessed | Points evaluated | Time for all queries (ms) | Same point (%) |
|---|---:|---:|---:|---:|
| 27 voxels | 13.36 | 372 | 23.8 | 100.0 |
| 7 voxels | 5.36 | 154 | 9.0 | 98.8 |
| Candidates of the paper | 3.40 | 98 | 7.1 | 99.8 |
| Candidates of the paper and the skip test | 1.73 | 49 | 4.6 | 99.8 |

The candidates of the paper find the same point as 27 voxels in nearly all cases.
The 7 voxels that share a face miss more points, because they never look across an edge or a corner.
The skip test halves the work again and changes no result.

![Voxels accessed, points evaluated and time for the four search rules](figures/05_search.png)

**Teach back.**

| Question | Answer |
|---|---|
| Why is a query in the center of its voxel cheap? | Each neighbor is farther away than one third of the voxel. Only the own voxel is a candidate. |
| When does the search skip a neighbor? | When the shared face, edge or corner is not nearer than the best point so far. |
| Can the skip test change the result? | No, not on the same candidates. `test_pruned_search_is_exact_on_its_candidates_and_cheaper` checks it. |
| Why does a plane need a covariance? | A plane from few noisy points is uncertain. Its residual must get a smaller weight. |

**Gap check.**

| Gap | Fact |
|---|---|
| Octree | Upstream splits a voxel into smaller cubes, up to 4 layers ([`Config.hpp:35`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/Config.hpp#L35)). We keep two fixed levels: 0.5 m and 0.25 m. |
| Threshold | The paper gives no number for $`\tau_{\mathrm{closest}}`$. We use 0.5 m. Upstream derives a gate from the last pose change ([`VoxelPrunedSearch.cpp:471-476`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/VoxelPrunedSearch.cpp#L471-L476)). |
| Our plane rules | We reject a plane that the sensor saw edge-on, and a plane whose second eigenvalue is small. These rules are ours. |
| Map size | Our map never forgets. Upstream can drop far voxels. |

## 9. Stage 4: two residual kinds and their variances

A residual says how far a scan point is from where the map expects it.
The plane residual is the distance to a plane. It is exact across the plane and blind along it.
The point residual is the distance to one stored point. It sees all directions, but its target is rough.
The target is one old sample of a surface, not the surface.
So the filter must trust a point residual less, and least where the map is sparse.

**Analogy (ours).** Two witnesses. One measured the distance to a wall with a ruler.
The other one remembers a mark on the floor from far away.
You use both. You give the second one less weight, and still less if the witness saw few marks.

**Equations.** The plane residual (paper, Section V-C; [`HybridMetricUpdate.cpp:81-125`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/HybridMetricUpdate.cpp#L81-L125)):

```math
\textcolor{#bd601c}{z_{\mathrm{pl}}} = \textcolor{#168874}{\mathbf{n}}^\top\!\left(\textcolor{#3078db}{\mathbf{R}}\,\textcolor{#168874}{\mathbf{p}} + \textcolor{#3078db}{\mathbf{t}} - \textcolor{#168874}{\mathbf{q}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{z_{\mathrm{pl}}} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: signed distance of the point to the plane}}
\\ \textcolor{#168874}{\mathbf{n}} &\quad \textcolor{#168874}{\textbf{normal}\text{: of the plane in the map voxel}}
\\ \textcolor{#3078db}{\mathbf{R}} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: of the sensor in the world}}
\\ \textcolor{#168874}{\mathbf{p}} &\quad \textcolor{#168874}{\textbf{scan point}\text{: in the sensor frame}}
\\ \textcolor{#3078db}{\mathbf{t}} &\quad \textcolor{#3078db}{\textbf{position}\text{: of the sensor in the world}}
\\ \textcolor{#168874}{\mathbf{q}} &\quad \textcolor{#168874}{\textbf{center}\text{: a point on the plane}}
\end{aligned}
```

The Jacobian row is $`\mathbf{H}_{\mathrm{pl}} = [\,\mathbf{n}^\top,\ -\mathbf{n}^\top \mathbf{R}[\mathbf{p}]_\times,\ \mathbf{0}_{1\times 12}\,]`$.
Its variance has two sources: the plane is uncertain, and the point is uncertain.

```math
\textcolor{#bd601c}{R_{\mathrm{pl}}} = \textcolor{#7d6cc4}{\mathbf{J}}\,\textcolor{#bd601c}{\boldsymbol{\Sigma}_{\mathbf{n},\mathbf{q}}}\,\textcolor{#7d6cc4}{\mathbf{J}}^\top + \mathbf{n}^\top \mathbf{R}\,\textcolor{#bd601c}{\boldsymbol{\Sigma}_{\mathbf{p}}}\,\mathbf{R}^\top \mathbf{n}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{R_{\mathrm{pl}}} &\quad \textcolor{#bd601c}{\textbf{variance of the residual}\text{: its inverse is the weight}}
\\ \textcolor{#7d6cc4}{\mathbf{J}} &\quad \textcolor{#7d6cc4}{\textbf{sensitivity}\text{: change of the residual with the plane}}
\\ \textcolor{#bd601c}{\boldsymbol{\Sigma}_{\mathbf{n},\mathbf{q}}} &\quad \textcolor{#bd601c}{\textbf{plane covariance}\text{: 6x6, from the points of the voxel}}
\\ \textcolor{#bd601c}{\boldsymbol{\Sigma}_{\mathbf{p}}} &\quad \textcolor{#bd601c}{\textbf{point covariance}\text{: range and angle noise of the sensor}}
\end{aligned}
```

The sensitivity is $`\mathbf{J} = [\,(\mathbf{R}\mathbf{p} + \mathbf{t} - \mathbf{q})^\top,\ -\mathbf{n}^\top\,]`$.
The point residual is one number, not three (paper, Section V-D; [`HybridMetricUpdate.cpp:127-193`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/HybridMetricUpdate.cpp#L127-L193)):

```math
\textcolor{#bd601c}{z_{\mathrm{po}}} = \left\lVert \textcolor{#3078db}{\mathbf{R}}\,\textcolor{#168874}{\mathbf{p}} + \textcolor{#3078db}{\mathbf{t}} - \textcolor{#168874}{\mathbf{p}'} \right\rVert
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{z_{\mathrm{po}}} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: distance from the point to its target}}
\\ \textcolor{#3078db}{\mathbf{R}} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: of the sensor in the world}}
\\ \textcolor{#168874}{\mathbf{p}} &\quad \textcolor{#168874}{\textbf{scan point}\text{: in the sensor frame}}
\\ \textcolor{#3078db}{\mathbf{t}} &\quad \textcolor{#3078db}{\textbf{position}\text{: of the sensor in the world}}
\\ \textcolor{#168874}{\mathbf{p}'} &\quad \textcolor{#168874}{\textbf{target}\text{: the nearest stored map point}}
\end{aligned}
```

The Jacobian row is $`\mathbf{H}_{\mathrm{po}} = \mathbf{u}^\top [\,\mathbf{I}_3,\ -\mathbf{R}[\mathbf{p}]_\times,\ \mathbf{0}_{3\times 12}\,]`$.
$`\mathbf{u}`$ is the unit vector from the target to the point.
Its variance is the weighting rule of the paper. It adapts to each match:

```math
\textcolor{#bd601c}{R_{\mathrm{po}}} = \textcolor{#c05192}{\lambda_{\mathrm{po}}}\left(\textcolor{#bd601c}{R^{\mathrm{norm}}} + \frac{\textcolor{#168874}{N^{\mathrm{acc}}_{\mathrm{vox}}}\ \textcolor{#7d6cc4}{d_{\mathrm{root}}}^2}{\textcolor{#168874}{N^{\mathrm{eval}}_{\mathrm{pt}}}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{R_{\mathrm{po}}} &\quad \textcolor{#bd601c}{\textbf{variance of the residual}\text{: its inverse is the weight}}
\\ \textcolor{#c05192}{\lambda_{\mathrm{po}}} &\quad \textcolor{#c05192}{\textbf{scale}\text{: 0.05, trust in points against planes}}
\\ \textcolor{#bd601c}{R^{\mathrm{norm}}} &\quad \textcolor{#bd601c}{\textbf{noise term}\text{: point and target covariance along the residual}}
\\ \textcolor{#168874}{N^{\mathrm{acc}}_{\mathrm{vox}}} &\quad \textcolor{#168874}{\textbf{voxels accessed}\text{: by the search of this point}}
\\ \textcolor{#7d6cc4}{d_{\mathrm{root}}} &\quad \textcolor{#7d6cc4}{\textbf{root voxel size}\text{: 0.5 m in the paper}}
\\ \textcolor{#168874}{N^{\mathrm{eval}}_{\mathrm{pt}}} &\quad \textcolor{#168874}{\textbf{points evaluated}\text{: stored points that the search compared}}
\end{aligned}
```

The fraction is the discretization term $`R_{\mathrm{disc}}`$. It is large when the map is sparse at the query.
The noise term is $`R^{\mathrm{norm}} = \mathbf{u}^\top(\mathbf{R}\boldsymbol{\Sigma}_{\mathbf{p}}\mathbf{R}^\top + \boldsymbol{\Sigma}_{\mathbf{p}'})\,\mathbf{u}`$.
Upstream computes the discretization term at [`HybridMetricUpdate.cpp:176-180`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/HybridMetricUpdate.cpp#L176-L180).
The paper before, GenZ-ICP (arXiv 2411.06766), uses one weight for all residuals of a kind.
That weight is the share of the plane matches: $`\alpha = N_{\mathrm{pl}} / (N_{\mathrm{pl}} + N_{\mathrm{po}})`$.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry -k "residual_jacobian or point_variance or condition_number"
pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --only corridor,lambda
```

**Observe.** The Jacobians agree with finite differences: limit 1e-7 for the plane row, 1e-6 for the point row.
Experiment `corridor`: a 20 m walk at 1.5 m/s in a corridor of 2.4 m by 2.6 m. The LiDAR range is 15 m.
Five worlds differ in what stands in the corridor:

| World | Content |
|---|---|
| `flat` | Bare walls. The end walls are out of range. |
| `piles` | 10 piles of 40 small cubes (edge 0.04 to 0.10 m), one pile each 5 m |
| `foliage` | 14 clusters of 150 very small cubes (edge 0.02 to 0.04 m), one cluster each 3 m |
| `blocks` | 14 groups of 12 large cubes (edge 0.2 to 0.4 m), one group each 3 m |
| `closed` | Bare walls. The end walls are 5 m behind the start and 10 m beyond the end. |

Five filters differ in the residuals and in their weights.
"Fixed variance" gives each residual the standard deviation 0.05 m. This is the fixed-weight baseline.
ATE in meters, mean and standard deviation of 5 seeds:

| World | Planes only | Hybrid, rule of the paper | Hybrid, no discretization term | Hybrid, fixed variance | Hybrid, GenZ-ICP weight |
|---|---:|---:|---:|---:|---:|
| `flat` | 6.75 ± 3.31 | 15.79 ± 1.81 | 17.58 ± 5.57 | 14.48 ± 1.58 | 9.56 ± 2.00 |
| `piles` | 2.45 ± 1.89 | 0.49 ± 0.23 | 2.75 ± 1.43 | 1.40 ± 0.49 | 3.58 ± 1.66 |
| `foliage` | 2.10 ± 2.19 | 0.56 ± 0.45 | 1.90 ± 0.61 | 1.37 ± 0.33 | 3.12 ± 0.85 |
| `blocks` | 1.62 ± 2.24 | 0.16 ± 0.05 | 3.73 ± 5.04 | 0.22 ± 0.07 | 0.16 ± 0.06 |
| `closed` | 0.16 ± 0.11 | 0.19 ± 0.08 | 5.23 ± 1.07 | 1.80 ± 0.18 | 0.08 ± 0.01 |

The rule of the paper is the best rule in `piles` and `foliage`.
There it cuts the error of the plane-only filter to about a quarter.
In `blocks` it equals the GenZ-ICP weight. Both are ten times better than planes only.
In `closed` the planes are enough. The rule of the paper changes little there, and the GenZ-ICP weight is best.
Without the discretization term the hybrid filter is worse than with it in each world.
One fixed variance is worse than the rule of the paper in each world that has structure.
In `flat` each filter fails. Stage 6 looks at this world.
The spread over the seeds is large for the plane-only filter. Read differences below one standard deviation as noise.

![ATE of the five filters in the five corridor worlds, and the original program](figures/01_corridor.png)

The condition number of the translation block of $`\mathbf{H}^\top\mathbf{H}`$ shows the reason (median over the scans, mean of 5 seeds):

| World | Condition number, planes only | Condition number, hybrid | Plane matches, hybrid | Point matches, hybrid |
|---|---:|---:|---:|---:|
| `flat` | 2079 | 37.7 | 1550 | 57 |
| `piles` | 1042 | 20.5 | 1502 | 110 |
| `foliage` | 450 | 15.4 | 1464 | 140 |
| `blocks` | 61 | 10.2 | 1419 | 159 |
| `closed` | 26 | 17.0 | 1554 | 67 |

Experiment `lambda`: the scale $`\lambda_{\mathrm{po}}`$ of the point variance, ATE in meters:

| Scale of the point variance | `piles` | `foliage` |
|---|---:|---:|
| 0.01 | 0.32 ± 0.14 | 0.27 ± 0.27 |
| 0.05 (paper) | 0.49 ± 0.23 | 0.56 ± 0.45 |
| 0.1 | 0.21 ± 0.08 | 0.39 ± 0.14 |
| 0.2 | 0.16 ± 0.06 | 0.29 ± 0.13 |
| 0.5 | 0.35 ± 0.28 | 0.51 ± 0.32 |
| 1 | 0.36 ± 0.28 | 0.42 ± 0.24 |

We see no best value. The differences are inside the spread of the seeds.
The paper finds its best value at 0.05 on real sequences (section 12).

![ATE against the scale of the point variance](figures/02_lambda.png)

**Teach back.**

| Question | Answer |
|---|---|
| A point lies on a wall. Which motion does its plane residual not see? | A motion along the wall. The normal has no part in that direction. |
| Why is the point residual one number? | The filter uses the length of the vector. Its direction goes into the Jacobian. |
| When is the discretization term large? | When the search accessed many voxels and found few points. The map is sparse there. |
| What does a smaller scale of the point variance do? | It gives the point residuals more weight against the plane residuals. |
| Why is one fixed variance worse? | It trusts a rough point match as much as a good plane match. |

**Gap check.**

| Gap | Fact |
|---|---|
| Synthetic clutter | Our clutter is a set of cubes. Real vegetation moves and has no faces. |
| Weight limits | Upstream keeps each weight between 1e-5 and 1e5 ([`HybridMetricUpdate.cpp:16-17`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/HybridMetricUpdate.cpp#L16-L17)). We set no limit. |
| Small residual | The paper drops a point residual below 1e-6 m. Upstream uses 1e-9 ([`HybridMetricUpdate.cpp:21`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/HybridMetricUpdate.cpp#L21)). We use 1e-6. |
| Root voxel | The paper uses 0.5 m. The upstream default is 1.0 m ([`Config.hpp:34`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/Config.hpp#L34)). We use 0.5 m. |

## 10. Stage 5: the iterated update

The IMU gave a guess of the pose and a covariance. The matches give residuals with variances.
The update finds the pose that agrees best with both.
The residuals are not linear in the pose. So the filter solves, matches again and solves again.
GenZ-LIO uses the iterated Kalman filter of FAST-LIO without change (paper, Section V-E).

**Analogy (ours).** You hang a picture. A friend says "a little to the left". You move it and ask again.
Each answer is right only for a small move. So you ask after each move.

**Equations.** The gain weighs the residuals against the prediction (FAST-LIO, arXiv 2010.08196, Section III-C):

```math
\textcolor{#c05192}{\mathbf{K}} = \left(\textcolor{#7d6cc4}{\mathbf{H}}^\top \textcolor{#bd601c}{\mathbf{R}_z}^{-1} \textcolor{#7d6cc4}{\mathbf{H}} + \textcolor{#bd601c}{\mathbf{P}}^{-1}\right)^{-1} \textcolor{#7d6cc4}{\mathbf{H}}^\top \textcolor{#bd601c}{\mathbf{R}_z}^{-1}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\mathbf{K}} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how far a residual moves the state}}
\\ \textcolor{#7d6cc4}{\mathbf{H}} &\quad \textcolor{#7d6cc4}{\textbf{Jacobian}\text{: one row for each residual}}
\\ \textcolor{#bd601c}{\mathbf{R}_z} &\quad \textcolor{#bd601c}{\textbf{residual variances}\text{: diagonal, from the two variance cards}}
\\ \textcolor{#bd601c}{\mathbf{P}} &\quad \textcolor{#bd601c}{\textbf{state covariance}\text{: from the IMU propagation}}
\end{aligned}
```

One pass moves the estimate with this gain. The prior pulls it back toward the prediction.

```math
\textcolor{#3078db}{\mathbf{x}^{\ell+1}} = \textcolor{#3078db}{\mathbf{x}^{\ell}} \boxplus \left(-\textcolor{#c05192}{\mathbf{K}}\,\textcolor{#bd601c}{\mathbf{z}} - (\mathbf{I} - \textcolor{#c05192}{\mathbf{K}}\mathbf{H})\,\textcolor{#7d6cc4}{\mathbf{J}_\ell}^{-1} (\textcolor{#3078db}{\mathbf{x}^{\ell}} \boxminus \textcolor{#3078db}{\hat{\mathbf{x}}})\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{x}^{\ell+1}} &\quad \textcolor{#3078db}{\textbf{new estimate}\text{: after this pass}}
\\ \textcolor{#3078db}{\mathbf{x}^{\ell}} &\quad \textcolor{#3078db}{\textbf{estimate}\text{: before this pass}}
\\ \textcolor{#c05192}{\mathbf{K}} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: from the card above}}
\\ \textcolor{#bd601c}{\mathbf{z}} &\quad \textcolor{#bd601c}{\textbf{residuals}\text{: at the estimate before this pass}}
\\ \textcolor{#7d6cc4}{\mathbf{J}_\ell} &\quad \textcolor{#7d6cc4}{\textbf{tangent map}\text{: accounts for the rotation of the passes}}
\\ \textcolor{#3078db}{\hat{\mathbf{x}}} &\quad \textcolor{#3078db}{\textbf{prediction}\text{: the state after the IMU propagation}}
\end{aligned}
```

After the last pass the covariance is $`(\mathbf{I} - \mathbf{K}\mathbf{H})\,\mathbf{P}`$.
The filter stops when the step is small, or after 4 passes ([`Config.hpp:29`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/Config.hpp#L29)).

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry -k "iterated_update or odometry_in_a_room"
```

**Observe.** The four tests pass. Each test holds one fact:

| Fact | Test | Limit in the test |
|---|---|---|
| For a linear measurement, one pass equals the Kalman update | `test_iterated_update_equals_kalman_update_for_a_linear_measurement` | 1e-6 in the state, 1e-7 in the covariance |
| With plane residuals, the passes lower the cost to below a thousandth | `test_iterated_update_lowers_the_cost_with_plane_residuals` | Position inside 2 mm of the truth |
| The whole filter follows a path in a room, planes only | `test_odometry_in_a_room[plane]` | ATE below 0.05 m |
| The whole filter follows a path in a room, hybrid | `test_odometry_in_a_room[hybrid]` | ATE below 0.05 m |

**Teach back.**

| Question | Answer |
|---|---|
| Why more than one pass? | The matches and the slopes depend on the pose. A better pose gives better matches. |
| What pulls the estimate back to the prediction? | The prior term with the covariance from the IMU propagation. |
| What does the tangent map do? | The rotation changed in the passes. The map moves the prior error into the new tangent space. |
| What happens in a direction that no residual sees? | The gain is near zero there. The estimate keeps the IMU prediction. |

**Gap check.**

| Gap | Fact |
|---|---|
| Solver | Upstream uses the IKFoM toolkit and solves an 18 by 18 system. We do the same in NumPy. |
| Rollback | Upstream restores the prediction after a failed update (`FilterUpdate.hpp`). We have no such guard. |
| Outliers | No robust kernel. A plane match must pass a 3 sigma test. A point match must be nearer than 0.5 m. |

## 11. Stage 6: the corridor

A long bare corridor is the hard case. Each wall, the floor and the ceiling are planes along the corridor.
No plane fixes the position along the corridor. The scene is degenerate in that direction.
The paper states this limit: no method recovers information that the scene does not have (paper, Section VIII).

**Analogy (ours).** A train in a tunnel with smooth walls. Through the window you cannot tell if the train moves.
One lamp on the tunnel wall is enough to tell.

**Do.**

```bash
pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.demo --world flat
pixi run --frozen -e pora python -m fundamentals.lidar_inertial_odometry.experiments --only corridor
```

**Observe.** The original program runs on the same sequences with its default configuration (section 13).
Each cell has the ATE in meters, mean of 5 seeds.
The number in brackets is the error along the corridor at the end of the walk, in meters:

| World | Ours, planes only | Ours, hybrid | Original, planes only | Original, hybrid |
|---|---:|---:|---:|---:|
| `flat` | 6.75 (-14.7) | 15.79 (-35.6) | 15.89 (-29.0) | 13.38 (-23.3) |
| `piles` | 2.45 (-4.6) | 0.49 (-0.6) | 8.29 (-14.7) | 6.04 (-8.7) |
| `foliage` | 2.10 (-4.3) | 0.56 (-0.6) | 8.12 (-16.1) | 5.20 (-7.4) |
| `blocks` | 1.62 (-2.9) | 0.16 (-0.1) | 8.06 (-12.5) | 0.72 (-0.8) |
| `closed` | 0.16 (+0.1) | 0.19 (-0.3) | 6.03 (-17.8) | 1.98 (-3.5) |

Three facts follow.

1. In `flat`, each filter loses the position along the corridor. A negative end error means that the estimate fell behind.
   An end error below -20 m means that the estimate moved backward.
2. In `flat`, the point residuals make our filter worse. A point on a bare wall matches a stored point of the same wall.
   This match says "no motion along the wall". The plane-only filter at least keeps the IMU prediction in that direction.
3. A low condition number is not proof of a good estimate. In `flat` the hybrid update has the lower condition number and the larger error.

The original program gets better with the point residuals in each world, as the paper says.
With its defaults, its error in `piles` and `foliage` stays above 5 m. Our filter reaches about 0.5 m.
We did not find the cause. Section 14 lists the differences that we did not test.
In the room-and-hall world the original program is accurate (stage 2 and section 12).

**Teach back.**

| Question | Answer |
|---|---|
| Why does the plane-only filter drift in `piles`? | The piles give few planes. The walls give many planes that do not see the motion along the corridor. |
| Why do point residuals fail in `flat`? | The nearest stored point of a bare wall is always near. The match looks good for each position along the wall. |
| What would fix `flat`? | Information that is not in the geometry: intensity, a camera or a wheel encoder (paper, Section VIII). |
| Is a low condition number enough? | No. It shows that each direction has constraints. It does not show that they are right. |

**Gap check.**

| Gap | Fact |
|---|---|
| Degeneracy detection | Neither the paper nor this lesson detects a degenerate direction. Other methods do (for example X-ICP). |
| The original in our worlds | Its error in `piles` and `foliage` is large. We did not tune it for our simulated LiDAR. |
| Real data | No experiment of this lesson uses a recorded sequence. |

## 12. The claims of the paper beside our measurements

The paper measures on recorded sequences. We measure on simulated worlds. So the numbers do not compare one to one.
The table compares the direction of each effect.

| Claim of the paper | Evidence in the paper | Our measurement | Result |
|---|---|---|---|
| 1. The system is robust from confined to open scenes. | Table `tab:benchmark`: 42 sequences of 10 datasets, divergence rate 0.00 %, average rank 1.67 | None. No recorded sequence ran here. | Open |
| 2. The adaptive voxelization lowers the load without a loss of accuracy. | Table `tab:adap_vox_comparison`: 16.64 ms mean and 26.24 ms at the 95th percentile, ATE 0.16 m. The three other strategies: 19.60 to 24.14 ms, 34.59 to 50.35 ms, 0.29 to 0.34 m | Our filter, update time at the 95th percentile: 97 ms adaptive, 158 ms with 0.25 m. ATE 0.58 against 0.59 m. Original program: 35.0 against 53.0 ms, ATE 0.71 against 0.71 m. | Same direction for the load. Equal accuracy, not better. The three other strategies did not run here. |
| 3. The gain schedule tracks the setpoint best. | Table `tab:gain_scheduling_ablation`: IAE 6.04e3 and overshoot 0.09 with the schedule. Fixed gains: 53.74e3 and 1.63. No scale term: 13.32e3 and 0.16. No error terms: 7.95e3 and 0.15 | Schedule: 4.81e3 and 0.31. Fixed largest gains: 2.34e3 and 0.22. Fixed smallest gains: 20.41e3 and 0.68. No scale term: 3.60e3 and 0.22. No error terms: 5.56e3 and 0.35. | Not reproduced. The schedule beats the smallest gains only. Stage 2 gives the reason for our room. |
| 4. The hybrid metric helps where planes are few. | Figure `fig:plot_condition_number`: lowest condition numbers. ATE 0.69 m on Waterways-Short. ATE 0.67 m to 0.17 m on Handheld-B-02 | `piles`: condition number 1042 to 20.5, ATE 2.45 to 0.49 m. Original program in `piles`: 8.29 to 6.04 m. `flat`, our filter: 6.7 to 15.8 m. | Reproduced with clutter. Not in a bare corridor. The paper names this limit in Section VIII. |
| 5. The voxel-pruned search lowers the search time at equal accuracy. | Figure `fig:plot_voxel_pruned_search` (GEODE, Offroad-04): lowest search time, ATE unchanged | Points evaluated for one query: 372 to 49. Time: 23.8 to 4.6 ms. Same nearest point in 99.8 % of the queries. | Reproduced for the search. We did not measure the ATE for each search rule. |
| 6. The discretization term is needed (Section VII-E). | Table `tab:r_disc_ablation`: without the term the ATE is 0.76, 1.09 and 3.35 m. With it: 0.24, 0.69 and 0.16 m | Without the term the hybrid filter is worse in 5 of 5 worlds. `closed`: 5.23 against 0.19 m. | Reproduced |
| 7. The scale 0.05 of the point variance is the best value (Section VII-E). | Table `tab:lambda_po_ablation`, Waterways-Short: 0.69 m at 0.05, 1.73 m at 0.01, 4.10 m at 1 | `piles`: 0.32 m at 0.01, 0.49 m at 0.05, 0.16 m at 0.2, 0.36 m at 1. | Not reproduced. The differences are inside the spread of 5 seeds. |

The original program on the room-and-hall walk, 3 seeds, its own timing in C++ with 4 threads:

| Leaf rule | ATE (m) | Points, mean | Points, 95th percentile | Time for one scan, mean (ms) | Time for one scan, 95th percentile (ms) |
|---|---:|---:|---:|---:|---:|
| Adaptive (paper rule) | 0.71 | 2787 | 3824 | 25.8 | 35.0 |
| Fixed 0.25 m | 0.71 | 4632 | 7131 | 31.9 | 53.0 |

## 13. How to run the original

The original program has the license GPL-2.0-only. It stays outside the files of this lesson.
We ran these steps on 2026-12-08 without root rights.

1. Get the submodule.

   ```bash
   git submodule update --init third_party/genz-lio
   ```

2. Install the wheel into an environment of your own. The wheel supports Python 3.8 to 3.12.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   mkdir -p $IMV_DATA/genz_lio
   pixi exec uv venv --python 3.12 $IMV_DATA/genz_lio/venv
   pixi exec uv pip install --python $IMV_DATA/genz_lio/venv/bin/python genz-lio pytest scipy matplotlib "rosbags>=0.9.16,<0.10" "Pillow>=9,<12"
   ```

3. Run the upstream Python tests against the wheel. Result here: 159 passed, 1 skipped.

   ```bash
   cd third_party/genz-lio
   OMP_NUM_THREADS=2 $IMV_DATA/genz_lio/venv/bin/python -m pytest python/tests -q -p no:cacheprovider
   cd ../..
   ```

4. Run the original program on the sequences of this lesson, then the 4 oracle tests.

   ```bash
   $IMV_DATA/genz_lio/venv/bin/python -m fundamentals.lidar_inertial_odometry.oracle --seeds 5 --threads 4
   $IMV_DATA/genz_lio/venv/bin/python -m pytest -q -p no:cacheprovider fundamentals/lidar_inertial_odometry/tests/test_upstream_oracle.py
   ```

5. Optional: build the C++ core and run its tests. Result here: 17 of 17 tests pass (GCC 11.5, Eigen 3.4).

   ```bash
   cmake -S third_party/genz-lio/cpp/genz_lio -B $IMV_DATA/genz_lio/build_core -DCMAKE_BUILD_TYPE=Release -DGENZ_LIO_WITH_YAML=OFF
   cmake --build $IMV_DATA/genz_lio/build_core -j4
   OMP_NUM_THREADS=2 ctest --test-dir $IMV_DATA/genz_lio/build_core --output-on-failure -j2
   ```

6. Optional: run a recorded bag, as the upstream README shows it. Here only `list-configs` ran, because we have no bag.

   ```bash
   $IMV_DATA/genz_lio/venv/bin/genz_lio_pipeline list-configs
   $IMV_DATA/genz_lio/venv/bin/genz_lio_pipeline export-config default/velodyne.yaml configs/default/velodyne.yaml
   $IMV_DATA/genz_lio/venv/bin/genz_lio_pipeline run BAG --config configs/default/velodyne.yaml --output results/run
   ```

Facts about the Python interface that [`oracle.py`](oracle.py) relies on:

| Fact | Upstream source |
|---|---|
| `register_scan(points, t_begin, t_end, imu, timestamps=...)` takes the IMU rows as time, acceleration, rotation rate | [`genz_lio_pybind.cpp:514-535`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/python/genz_lio/pybind/genz_lio_pybind.cpp#L514-L535) |
| The first call only starts the IMU. It needs 20 or more IMU rows from a sensor at rest. | [`ImuProcessor.hpp:19`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/ImuProcessor.hpp#L19) |
| The first valid result seeds the map. Its leaf size is 0. | measured, `tests/test_upstream_oracle.py` |
| `Config().max_threads = 0` takes all cores. Set a number on a shared computer. | [`Config.hpp:114`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/Config.hpp#L114) |
| The default root voxel is 1.0 m, not the 0.5 m of the paper | [`Config.hpp:34`](https://github.com/cocel-postech/genz-lio/blob/51527d09e7826ba6280e027506f04b67e9e61b0a/cpp/genz_lio/core/Config.hpp#L34) |

`-DGENZ_LIO_WITH_YAML=OFF` leaves out the YAML loader of the core. Our computer has no yaml-cpp headers.

## 14. What did not run

| Item | State | Reason |
|---|---|---|
| The benchmark of the paper (42 sequences) | Not run | We downloaded no dataset. The paper numbers are not reproduced here. |
| The NarrowWide dataset of the authors | Not downloaded | We did not check its size and license. |
| `genz_lio_pipeline run` on a bag | Not run | No bag here. Only `--help`, `run --help` and `list-configs` ran. |
| ROS 1 and ROS 2 nodes, the Docker build | Not built | The lesson needs the core only. |
| The YAML loader of the C++ core | Not built | No yaml-cpp headers. The other 17 C++ tests pass. |
| The comparison methods of the paper | Not run | FAST-LIO2, Faster-LIO, AdaLIO, Point-LIO, LIO-EKF, DLIO and iG-LIO are not in this lesson. |
| The gain-schedule claim | Not reproduced | Fixed largest gains track better in our world (stage 2). |
| A best value of the scale of the point variance | Not found | The differences are inside the spread of 5 seeds (stage 4). |
| The original program in `piles` and `foliage` | Runs, large error | Default configuration. We did not test the root voxel of 0.5 m or other sensor settings. |
| A tuned original program | Not done | We changed only the thread count, the two switches and the largest range. |

## 15. Verification

Run on 2026-12-08. The batch job is Slurm job 26172378 on Intel Xeon E5-2640 v4 (2.4 GHz), 32 workers.

| Check | Command | Result |
|---|---|---|
| Tests of the lesson | `pixi run --frozen -e pora python -m pytest -q fundamentals/lidar_inertial_odometry` | 23 passed, 1 skipped (the oracle file skips without the wheel) |
| Experiments, oracle, demo, figures | `tools/submit.sh --export=ALL,GENZ_LIO_PYTHON=... slurms/genz_lio_lesson.sh` | Job 26172378: completed in 13 min 42 s, exit code 0 |
| Oracle tests | `python -m pytest -q fundamentals/lidar_inertial_odometry/tests/test_upstream_oracle.py` with the wheel | 4 passed |
| Upstream Python tests | step 3 of section 13 | 159 passed, 1 skipped |
| Upstream C++ tests | step 5 of section 13 | 17 of 17 passed |
| Public form | `pixi run --frozen -e pora python tools/public_export.py check fundamentals/lidar_inertial_odometry slurms/genz_lio_lesson.sh` | 0 findings |

Wall time of the experiments in the job, with 32 workers:

| Experiment | Wall time (s) |
|---|---:|
| `corridor` | 117.6 |
| `lambda` | 70.5 |
| `voxel` | 112.7 |
| `controller` | 29.4 |
| `plant` | 32.7 |
| `search` | 6.2 |

Two measurements ran after the job on a login computer, on the same day.
Experiment `plant` is one of them. It ran with one worker.
The other one is the controller check of stage 2: `oracle --only check --threads 2`.
The job ran this check on one scan too many, the scan that seeds the upstream map. We corrected the code and ran it again.
The corridor and room-and-hall runs of the original program used 4 threads.

## 16. What is from the paper and what is ours

| Part | Origin |
|---|---|
| Scale indicator, setpoint curve, PD step, gain schedule, two clouds | Paper, Section IV. Numbers from Section VI-A. |
| Candidate voxels and the skip test | Paper, Section V-B and Algorithm 2 |
| Plane residual and its variance | Paper, Section V-C, after VoxelMap (arXiv 2109.07082) |
| Point residual, its variance and the discretization term | Paper, Section V-D |
| Iterated update on a manifold | FAST-LIO (arXiv 2010.08196), Section III-C |
| Rotation formulas | Sola et al., "A micro Lie theory", arXiv 1812.01537 |
| Weight of GenZ-ICP as a baseline | arXiv 2411.06766 |
| Two voxel levels of 0.5 m and 0.25 m in place of an octree | Ours |
| Rejection of a plane that the sensor saw edge-on | Ours. A sensor at rest draws scan lines that bend around a corner. They look flat. |
| Smallest distance between stored points (a tenth of the voxel) | Ours. It stops copies of one point from a sensor at rest. |
| Threshold of 0.5 m for the point match, 32 and 16 stored points | Ours. The paper gives no number. |
| Worlds, sensors, experiments, figures | Ours |

## 17. Sources

| Source | Use |
|---|---|
| Lee et al., "GenZ-LIO", IEEE T-FR 3:1110-1139, 2026, doi 10.1109/TFR.2026.3742678, [arXiv 2603.16273](https://arxiv.org/abs/2603.16273) | The method and all claims of section 12 |
| [`cocel-postech/genz-lio`](https://github.com/cocel-postech/genz-lio/tree/51527d09e7826ba6280e027506f04b67e9e61b0a), GPL-2.0-only | The original program and the line pointers |
| Lee, Lim, Han, "GenZ-ICP", IEEE RA-L 10(1):152-159, 2025, [arXiv 2411.06766](https://arxiv.org/abs/2411.06766) | The weight baseline of stage 4 |
| Xu, Zhang, "FAST-LIO", IEEE RA-L 6(2), 2021, [arXiv 2010.08196](https://arxiv.org/abs/2010.08196) | Propagation and iterated update |
| Yuan et al., "VoxelMap", IEEE RA-L 7(3), 2022, [arXiv 2109.07082](https://arxiv.org/abs/2109.07082) | Plane fit, plane covariance, point covariance |
| Sola, Deray, Atchuthan, "A micro Lie theory for state estimation in robotics", [arXiv 1812.01537](https://arxiv.org/abs/1812.01537) | Rotation formulas |
| [OpenVINS, EuRoC IMU calibration file](https://github.com/rpng/open_vins/blob/master/config/euroc_mav/kalibr_imu_chain.yaml) | IMU noise numbers of the simulator |
