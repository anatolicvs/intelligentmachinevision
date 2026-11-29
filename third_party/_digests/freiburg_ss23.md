# Freiburg "Introduction to Mobile Robotics" SS23

## Overview

Plain words: this course teaches a mobile robot to answer three questions with probability.
"Where am I?" (localization). "What does the world look like?" (mapping). "How do I get there?" (planning).
One idea carries the whole course: keep a belief about the state.
The motion model moves the belief. The sensor model corrects it.

Analogy: a hiker in fog. Each step makes the position less sure. Each landmark seen makes it more sure again.

| Item | Value |
|---|---|
| Course page | <http://ais.informatik.uni-freiburg.de/teaching/ss23/robotics/index_en.php> (fetched 2026-11-28) |
| Local copy | `third_party/_web/freiburg_ss23/`: 56 files, 86 MB, `MANIFEST.md` with sha256. Not in git. |
| License | The page states no license. Footer: "Copyright © 2026 Universität Freiburg". Private study only. |
| Reference book | Thrun, Burgard, Fox, "Probabilistic Robotics" (`00-intro` p7) |
| Older version in this repo | SS16: `third_party/_web/freiburg_ss16/`, `third_party/_web/freiburg_robotics_ss16.md` |
| Content | 18 visible lectures (00 to 18, no 17), 11 exercise sheets (00 to 10), all Python 3 |
| Hidden rows on the page | Lectures 19 (path planning) and 20 (MDP), sheet 11 with its framework and solution |
| Missing files (HTTP 404) | `20-mrexplore.pdf`, `21-igexplore.pdf`, `22-summary.pdf`, `exercises/sheet11.pdf` |

`pN` = page N of the PDF. Printed slide numbers can differ.

### SS23 against SS16

| Change | Detail |
|---|---|
| Same content | Paradigms, locomotion, sensors, discrete filter, sensor models, EKF-SLAM, FastSLAM |
| Restructured | Motion models, particle filter, Kalman filter, EKF, grid RBPF, graph SLAM |
| Shorter | Linear algebra (43 to 8 pages), occupancy mapping (63 to 48), path planning (119 to 86) |
| Dropped | 3D mapping (elevation, MLS, OctoMap), exploration, summary, Octave |
| New | The MDP and value-iteration deck (hidden on the page) |
| Sheets | 80 to 95 % word-identical to the SS16 Python sheets |

## Core Architecture

```mermaid
flowchart LR
  U["Odometry u_t"] --> P["Predict:<br/>motion model p(x_t | u_t, x_t-1)<br/>(L06)"]
  B0["Belief bel(x_t-1)"] --> P
  P --> C["Correct:<br/>sensor model p(z_t | x_t, m)<br/>(L07)"]
  Z["Scan or landmark z_t"] --> C
  C --> B1["Belief bel(x_t)"]
  B1 --> B0
  B1 --> M["Mapping with known poses (L12)"]
  B1 --> S["SLAM: EKF (L13), FastSLAM (L14),<br/>grid RBPF (L15), graph (L16)"]
  M --> PL["Planning: A*, DWA (L19), MDP (L20)"]
```

The Bayes filter (`05-probabilistic` p34-35):

$$bel(x_t)=\eta\,p(z_t\mid x_t)\int p(x_t\mid u_t,x_{t-1})\,bel(x_{t-1})\,dx_{t-1}$$

Each filter of the course is this equation with a different belief shape:

| Belief shape | Filter | Lecture |
|---|---|---|
| Histogram over cells | Discrete Bayes filter | 08 |
| One Gaussian | Kalman filter, EKF | 10, 11 |
| A set of samples | Particle filter, MCL | 09 |
| Samples for the path, Gaussians for the landmarks | FastSLAM | 14 |
| Samples for the path, one grid map per sample | Grid RBPF SLAM | 15 |

Naming trap: SS23 calls the motion noise Q and the measurement noise R (`10-kalman` p22).
Thrun's book uses the opposite letters. Sheet 09 then calls the measurement noise `Q_t`.

## Lectures

| # | Topic | Key content (page) |
|---|---|---|
| 01 | Transformations | Homogeneous transform, chaining $T_{AC}=T_{AB}T_{BC}$ (p4-7) |
| 03 | Wheeled locomotion | Differential drive: $R=\tfrac{l}{2}\tfrac{v_l+v_r}{v_r-v_l}$, $\omega=\tfrac{v_r-v_l}{l}$; rotate about the ICC (p3-6) |
| 05 | Probabilistic robotics | Bayes rule, recursive update, Bayes filter (p14-35) |
| 06 | Motion models | Odometry model $(\delta_{rot1},\delta_{trans},\delta_{rot2})$ with noise that grows with the motion (p11) |
| 07 | Sensor models | Beam model: mixture of hit, unexpected object, random, max range (p9-11). Endpoint (likelihood-field) model (p24-30) |
| 09 | Particle filter, MCL | Weight $\propto p(z_t\mid x_t)$ (p13-22). Systematic resampling: $u_{j+1}=u_j+n^{-1}$ (p25). Kidnapped robot (p65-66) |
| 10, 11 | Kalman filter, EKF | $K_t=\bar\Sigma_tC_t^\top(C_t\bar\Sigma_tC_t^\top+R_t)^{-1}$ (`10` p22). Jacobians $G_t$, $H_t$ (`11` p18) |
| 12 | Occupancy mapping | Log odds: $l_{t,i}=l_{t-1,i}+\mathrm{inv\_sensor\_model}-l_0$ (p31) |
| 13 | EKF-SLAM | State = robot pose and all landmarks; correlations; loop closure (p18-36) |
| 14 | FastSLAM | $p(x_{1:t},l_{1:M}\mid z,u)=p(x_{1:t}\mid z,u)\prod_i p(l_i\mid x_{1:t},z)$ (p12-19). One 2x2 EKF per landmark per particle (p20) |
| 15 | Grid RBPF SLAM | Scan-matching proposal (p12-28). $n_{eff}=1/\sum_i (w^{(i)})^2$; resample if $n_{eff}<N/2$ (p31-36) |
| 16 | Graph SLAM | Error $e_i^\top\Omega_ie_i$, Gauss-Newton (p26-28) |
| 18 | ICP | $W=U\Sigma V^\top$, $R=UV^\top$, $t=\mu_x-R\mu_p$ (p8-10). The slide has no guard for $\det R=-1$. Variants (p15-35) |
| 19 | Path planning (hidden) | DWA velocity windows (p7-8), A* with admissible heuristic (p37-38), map convolution (p43-46) |
| 20 | MDP (hidden) | Bellman $U(s)=R(s)+\gamma\max_a\sum_{s'}P(s'\mid s,a)U(s')$ (p25-26) |

## Exercise sheets

| Sheet | Tasks | Data |
|---|---|---|
| 01 | Landmark between frames; laser scan to world frame | `laserscan.dat` |
| 02 | Differential drive: `diffdrive(x, y, theta, v_l, v_r, t, l)` | none |
| 03 | Bayes rule: taxi witness, vacuum robot | none |
| 04 | Normal samplers (12 uniforms, rejection, Box-Muller); odometry `sample_motion_model` | none |
| 05 | Range likelihood for two towers; range-bearing model on paper | none |
| 06 | 1D discrete Bayes filter; particle filter with range-only weights and systematic resampling | `pf_framework` |
| 07 | EKF: derive $G_t$ and a range-only $H_t$; prediction and correction | `kf_framework` (Python 2) |
| 08 | Counting model; 1D occupancy grid with 10 readings; order-independence proof | none |
| 09 | FastSLAM: sampling, per-particle EKF update and weight, resampling | `fastSLAM_framework` (Python 2) |
| 10 | ICP: stages, closest-point matching, SVD proof | `icp_framework`, bunny scans |
| 11 (hidden) | Dijkstra, A* heuristic, inflated heuristic 1, 2, 5, 10 | `planning_framework` (Python 2), `map.txt` |

Facts about the data: 9 landmarks in $[0,10]^2$, 331 odometry steps, 1212 range-bearing readings.
The files hold no ground truth. Experiments that measure an error need a simulator with the same format.

## What this repository already covers

| Topic | Status | Where |
|---|---|---|
| SE(2) transforms | Covered | `pora_solutions/ch14/slam_utils.py:24` |
| Discrete Bayes filter | Covered | `pora_solutions/ch11/discrete_bayes.ipynb` |
| KF, EKF, UKF | Covered | `pora_solutions/ch12/`, `ch13/`; `isaac-sim/lime_lab/sensor_fusion.py:52` |
| EKF-SLAM with NEES study | Covered, deep | `pora_solutions/ch14/`; `pora_solutions/_notes/ch14-ekf-slam.md:188` |
| Occupancy grid with known poses | Covered | `isaac-sim/lime_lab/mapping.py:30` |
| Value and policy iteration | Covered | `reinforcement_learning/exercises/ex1_mdp.py:110`, `:169` |
| RRT, PRM* | Covered | `pora_solutions/ch04/` |
| Particle filter | Partial: multinomial resampling, no map | `pora_solutions/ch13/exercises/particle_filter_localization.ipynb` |
| Graph SLAM | Partial: dense, one loop closure | `pora_solutions/ch14/pose_graph_slam.ipynb` |
| ICP | Partial: 3D point-to-point | `pora_solutions/ch08/exercises/icp.ipynb` |
| A* | Partial: unit cost | `pora_solutions/ch04/exercises/a_star.py:7` |
| Odometry and velocity motion models, samplers | Not covered | |
| Beam and likelihood-field sensor models, map-based MCL | Not covered | |
| FastSLAM, grid RBPF SLAM | Not covered | |
| 2D ICP variants, DWA | Not covered | |

## Experiments that extend the repository

Rule: no experiment repeats a covered topic. Each one follows the pattern of `fundamentals/tsdf_mapping/`:
package, README, demo, tests, tables over many seeds.

| # | Experiment | Uses | Location | Status on 2026-11-28 |
|---|---|---|---|---|
| 1 | FastSLAM 1.0 against EKF-SLAM: ATE, landmark RMSE, NEES, time per step, particle count | Sheet 09, L13-14 | `fundamentals/landmark_slam/` | In work |
| 2 | Map-based MCL: beam vs likelihood field, global localization, kidnapping, resampling ablation | Sheets 04-06, L06, L07, L09 | `fundamentals/mcl/` | In work |
| 3 | 2D ICP variants: convergence basin, point-to-line, trimmed rejection | Sheet 10, L18 | `fundamentals/scan_matching/` | Open |
| 4 | Grid RBPF SLAM: motion proposal vs scan-matching proposal | L15 | `fundamentals/grid_slam/` | Open, after 2 and 3 |
| 5 | Sparse pose-graph SLAM with robust kernels on Intel, MIT, M3500 | L16 | `fundamentals/pose_graph/` | Open |
| 6 | Grid planning and DWA: weighted A* bound, ESDF cost, DWA failure cases | Sheet 11, L19 | `fundamentals/grid_planning/` | Open |
| 7 | Motion-model calibration and samplers | Sheet 04, L06 | `fundamentals/motion_models/` | Open (partly inside 2) |

Teach-back questions for the whole course:

| Question | Where the answer is |
|---|---|
| Why does a particle filter need resampling, and why not at every step? | L09 p25, L15 p31-36; experiment 2 |
| Why can FastSLAM use one small EKF per landmark? | L14 p12-20; experiment 1 |
| Why is the beam model fragile near thin obstacles? | L07 p24-30; experiment 2 |
| Why does plain ICP fail from a bad start? | L18 p13-35; experiment 3 |

## Verification

| Check | Result on 2026-11-28 |
|---|---|
| Download | 56 files HTTP 200, 4 files HTTP 404, manifest with sha256 |
| SS16 comparison | Additional-material PDFs byte-identical; sheets 80 to 95 % identical |
| Code run | None of the course code ran. Three frameworks are Python 2. |
| Full fact sheet | 5,100 words with page numbers; kept outside git with the course copy |
