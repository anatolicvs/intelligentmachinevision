# Simultaneous Localization and Mapping (SLAM)

Source: <https://porabook.com/book/slam/>. Book part: Part III, Robot Localization and Mapping, Chapter 14.
Notebook folder: `third_party/pora-exercises/ch14`.

## Core Idea

Without a map, a robot must estimate its trajectory and the map at the same time.
A SLAM system has two layers. The front-end turns raw sensor data into constraints.
The back-end solves the estimation problem for these constraints.
One factorized posterior is the base of all back-ends in the chapter.
Filters marginalize old states (EKF-SLAM, FastSLAM). Smoothers keep the full trajectory (pose graph, factor graph).
Mental model: SLAM is a sparse nonlinear least-squares problem, and loop closures remove the accumulated drift.

## Chapter Map

```mermaid
flowchart TD
    FE[14.2 Front-end: features, data association, outlier rejection, loop closure, ICP] --> C[Constraints with uncertainty]
    MOD[14.3 Modalities: vision, lidar, radar] --> FE
    C --> BAYES[14.4 Bayesian formulation: online SLAM and full SLAM]
    BAYES --> FACT[14.4.3 Factorized posterior]
    FACT --> FILT[Filtering]
    FACT --> SMOOTH[Smoothing]
    FILT --> EKF[14.5 EKF-SLAM: joint Gaussian, quadratic cost in N]
    FILT --> FAST[14.6 FastSLAM: particles for the path, one EKF for each feature]
    SMOOTH --> PG[14.7 Pose-graph SLAM: poses and relative constraints]
    PG --> FG[14.8 Factor-graph SLAM: any variable, any factor arity]
    FG --> SCHUR[Schur complement, iSAM]
    FG --> ADV[14.9 Learning-based, neural implicit, semantic, dynamic, Spatial AI]
```

| Section | What it establishes |
|---|---|
| 14.1 SLAM Paradigms | Filter-based against smoothing-based back-ends, and how to choose. |
| 14.2 Front-End | Five stages that turn pixels and point clouds into constraints. |
| 14.3 SLAM Across Sensing Modalities | How vision, lidar and radar change the front-end. The back-end abstraction stays. |
| 14.4 Mathematical Foundations | Joint state $\boldsymbol{y}_t = (\boldsymbol{x}_t, \boldsymbol{m})$, online and full SLAM, the factorized posterior. |
| 14.5 EKF-SLAM | The EKF on the augmented state, with known and unknown correspondences. |
| 14.6 Particle Filter-Based SLAM | Features are conditionally independent given the path. FastSLAM uses this fact. |
| 14.7 Graph SLAM | Pose-graph optimization with Gauss-Newton or Levenberg-Marquardt on $SE(2)$ or $SE(3)$. |
| 14.8 Factor Graph SLAM | The general MAP problem, sparsity, Schur complement, incremental solvers. |
| 14.9 Advanced and Emerging Methods | Deep learning in SLAM, neural implicit maps, semantic and dynamic SLAM, Spatial AI. |

Front-end stages (Section 14.2):

| Stage | Task | Typical tool |
|---|---|---|
| Feature extraction | Select the structures that serve as handles. | Corners and descriptors (vision), planes and edges (lidar), range-Doppler images (radar). |
| Data association | Match a current feature to an earlier feature or map element. | Descriptor similarity, geometric prediction, Mahalanobis gating, semantic labels. |
| Outlier rejection | Remove wrong matches before the back-end. | Epipolar checks, RANSAC, residual tests, map consistency. |
| Loop closure detection | Recognize a visited place and add a long-range constraint. | Place descriptor, candidate retrieval, geometric verification. |
| Scan alignment | Estimate the relative pose of two point clouds. | ICP with an initial guess from odometry or features. |

## Key Results

Symbols: $\boldsymbol{x}_t$ robot state, $\boldsymbol{m}$ map, $\boldsymbol{y}_t := (\boldsymbol{x}_t, \boldsymbol{m})$ joint state, $N$ number of landmarks.

**Online SLAM and full SLAM.** Online SLAM serves real-time control. Full SLAM serves globally consistent maps.

$$\text{bel}(\boldsymbol{y}_t) = p(\boldsymbol{y}_t \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}), \qquad \text{bel}(\boldsymbol{y}_{1:t}) = p(\boldsymbol{y}_{1:t} \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t})$$

**Motion and measurement models.** The map is static.

$$\boldsymbol{x}_{t+1} = f(\boldsymbol{x}_t, \boldsymbol{u}_t) + \boldsymbol{\epsilon}_t, \qquad \boldsymbol{z}_t = h(\boldsymbol{x}_t, \boldsymbol{m}) + \boldsymbol{\delta}_t$$

**Camera projection (Example 14.4.5).** A 3D landmark $(X, Y, Z)$ maps to pixels. The division by $Z$ makes it nonlinear.

$$\begin{bmatrix} u \\ v \end{bmatrix} = \frac{1}{Z}\begin{bmatrix} f_x & 0 & c_x \\ 0 & f_y & c_y \end{bmatrix}\begin{bmatrix} X \\ Y \\ Z \end{bmatrix} + \boldsymbol{\delta}_t$$

**Essential matrix (visual front-end).** $E = [t]_{\times}R$ with $p^{\top}Ep' = 0$ for matched normalized image points.
It gives rotation and translation direction up to scale. PnP gives the camera pose from 2D-3D matches.

**Factorized full SLAM posterior.** Each back-end approximates this product.

$$p(\boldsymbol{x}_{1:t}, \boldsymbol{m} \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}) \propto \eta\,p(\boldsymbol{x}_1)\,p(\boldsymbol{m})\prod_{i=1}^{t} p(\boldsymbol{z}_i \mid \boldsymbol{x}_i, \boldsymbol{m})\prod_{i=1}^{t-1} p(\boldsymbol{x}_{i+1} \mid \boldsymbol{x}_i, \boldsymbol{u}_i)$$

The terms are prior factors, measurement factors and motion factors.

**EKF-SLAM model.** Augmented state $\boldsymbol{y}_t := [\boldsymbol{x}_t;\ \boldsymbol{m}]$. Features are static and have no process noise.

$$g(\boldsymbol{y}_{t-1}, \boldsymbol{u}_t) = \begin{bmatrix} f(\boldsymbol{x}_{t-1}, \boldsymbol{u}_t) \\ m_{1,t-1} \\ \vdots \\ m_{N,t-1} \end{bmatrix}, \qquad Q_t = \begin{bmatrix} \tilde{Q}_t & 0 \\ 0 & 0 \end{bmatrix}$$

$G_t$ is the Jacobian of $g$ at $\boldsymbol{\mu}_{t-1}$. $H_t^j$ is the Jacobian of $h(\boldsymbol{y}, j)$ at $\bar{\boldsymbol{\mu}}_t$.
The covariance has size $(3+2N) \times (3+2N)$. Memory and computation are $\mathcal{O}(N^2)$.

**EKF-SLAM with known correspondences (Algorithm 1).** Use it for small maps and online operation.

1. Predict: $\bar{\boldsymbol{\mu}}_t = g(\boldsymbol{\mu}_{t-1}, \boldsymbol{u}_t)$ and $\bar{\Sigma}_t = G_t\Sigma_{t-1}G_t^{T} + Q_t$.
2. For each measurement $\boldsymbol{z}_t^i$, set $j = c_t^i$.
3. If feature $j$ is new, initialize its mean from $\boldsymbol{z}_t^i$.
4. Compute $S_t^i = H_t^j\bar{\Sigma}_t[H_t^j]^{T} + R_t$ and $K_t^i = \bar{\Sigma}_t[H_t^j]^{T}[S_t^i]^{-1}$.
5. Update: $\bar{\boldsymbol{\mu}}_t = \bar{\boldsymbol{\mu}}_t + K_t^i(\boldsymbol{z}_t^i - h(\bar{\boldsymbol{\mu}}_t, j))$ and $\bar{\Sigma}_t = (I - K_t^iH_t^j)\bar{\Sigma}_t$.
6. After the loop, set $\boldsymbol{\mu}_t = \bar{\boldsymbol{\mu}}_t$ and $\Sigma_t = \bar{\Sigma}_t$.

Initialization: robot at the origin with zero covariance, features with infinite covariance.
Landmark initialization from range $r$ and bearing $\varphi$:

$$m_x = x_t + r\cos(\theta_t + \varphi), \qquad m_y = y_t + r\sin(\theta_t + \varphi)$$

A bearing-only sensor, such as a monocular camera, needs several views and robot motion.

**Mahalanobis distance and $\chi^2$ gate.** Use them to decide between an existing feature and a new feature.

$$d_t^{ij} = (\boldsymbol{z}_t^i - \hat{\boldsymbol{z}}_t^j)^{\top}[S_t^j]^{-1}(\boldsymbol{z}_t^i - \hat{\boldsymbol{z}}_t^j), \qquad \Pr[\chi_d^2 \leq \alpha] = p$$

For a correct model, $d_t^{ij}$ follows a $\chi^2$ distribution with $d$ degrees of freedom ($d$ is the measurement dimension).

**EKF-SLAM with unknown correspondences (Algorithm 2).**

1. Predict as in Algorithm 1.
2. For each measurement, hypothesize a new feature $N_t + 1$ from $\boldsymbol{z}_t^i$.
3. Compute $d_t^{ik}$ for each existing feature $k$. Set $d_t^{i(N_t+1)} = \alpha$.
4. Select $j = \arg\min_k d_t^{ik}$. Set $N_t = \max\{N_t, j\}$.
5. Update mean and covariance with feature $j$.

**Range-bearing Jacobian for EKF-SLAM (Example 14.5.1).** The nonzero blocks are the pose columns and the columns of feature $j$.
With $\delta_x = \bar{\mu}_{j,x} - \bar{\mu}_{t,x}$ and $\delta_y = \bar{\mu}_{j,y} - \bar{\mu}_{t,y}$ (shorthand of this digest) and $q_{t,j} = \delta_x^2 + \delta_y^2$:

$$H_t^j = \begin{bmatrix} -\dfrac{\delta_x}{\sqrt{q_{t,j}}} & -\dfrac{\delta_y}{\sqrt{q_{t,j}}} & 0 & \ldots & \dfrac{\delta_x}{\sqrt{q_{t,j}}} & \dfrac{\delta_y}{\sqrt{q_{t,j}}} & \ldots \\ \dfrac{\delta_y}{q_{t,j}} & -\dfrac{\delta_x}{q_{t,j}} & -1 & \ldots & -\dfrac{\delta_y}{q_{t,j}} & \dfrac{\delta_x}{q_{t,j}} & \ldots \end{bmatrix}$$

**FastSLAM factorization.** Given the path and the correspondences, the features are conditionally independent.

$$p(\boldsymbol{y}_{1:t} \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}, \boldsymbol{c}_{1:t}) = p(\boldsymbol{x}_{1:t} \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}, \boldsymbol{c}_{1:t})\prod_{i=1}^{N} p(m_i \mid \boldsymbol{x}_{1:t}, \boldsymbol{z}_{1:t}, \boldsymbol{c}_{1:t})$$

The first term is the path posterior. The product holds the feature posteriors.

**FastSLAM (Algorithm 3).** Each particle holds a pose and one EKF $(\boldsymbol{\mu}_{i,t}^{[k]}, \Sigma_{i,t}^{[k]})$ for each feature: $NK$ small EKFs.

1. Sample a pose: $\boldsymbol{x}_t^{[k]} \sim p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t)$.
2. For the observed feature $j = c_t$, predict $\hat{\boldsymbol{z}}^{[k]} = h(\boldsymbol{\mu}_{j,t-1}^{[k]}, \boldsymbol{x}_t^{[k]})$. Initialize a new feature instead.
3. Compute $S = H^j\Sigma_{j,t-1}^{[k]}[H^j]^{T} + R_t$ and $K = \Sigma_{j,t-1}^{[k]}[H^j]^{T}S^{-1}$.
4. Update: $\boldsymbol{\mu}_{j,t}^{[k]} = \boldsymbol{\mu}_{j,t-1}^{[k]} + K(\boldsymbol{z}_t - \hat{\boldsymbol{z}}^{[k]})$ and $\Sigma_{j,t}^{[k]} = (I - KH^j)\Sigma_{j,t-1}^{[k]}$.
5. Compute the weight:
   $$w^{[k]} = (\det(2\pi S))^{-1/2}\exp\left(-\tfrac{1}{2}(\boldsymbol{z}_t - \hat{\boldsymbol{z}}^{[k]})^{\top}S^{-1}(\boldsymbol{z}_t - \hat{\boldsymbol{z}}^{[k]})\right)$$
6. Keep all other features unchanged.
7. Resample $K$ particles with probability $\propto w_t^{[k]}$.

Note: the chapter text writes $Q_t$ in $S$ at one place. Algorithm 3 writes $R_t$. This digest follows Algorithm 3.

**Pose-graph SLAM objective.** Nodes are poses. Edges $(i,j) \in \mathcal{E}$ are relative pose measurements.

$$\boldsymbol{z}_{ij} = h_{ij}(\boldsymbol{x}_i, \boldsymbol{x}_j) + \boldsymbol{\delta}_{ij}, \qquad \boldsymbol{r}_{ij}(\boldsymbol{x}_i, \boldsymbol{x}_j) := \boldsymbol{z}_{ij} \ominus h_{ij}(\boldsymbol{x}_i, \boldsymbol{x}_j)$$

$$\boldsymbol{x}_{1:t}^{\star} = \arg\min_{\boldsymbol{x}_{1:t}} \sum_{(i,j) \in \mathcal{E}} \left\lVert \boldsymbol{r}_{ij}(\boldsymbol{x}_i, \boldsymbol{x}_j) \right\rVert_{\Omega_{ij}}^{2}, \qquad \Omega_{ij} = R_{ij}^{-1}, \qquad \lVert \boldsymbol{r} \rVert_{\Omega}^{2} = \boldsymbol{r}^{\top}\Omega\,\boldsymbol{r}$$

$$\boldsymbol{x}_a \ominus \boldsymbol{x}_b = \log(\boldsymbol{x}_a^{-1}\boldsymbol{x}_b), \qquad \boldsymbol{x}_i \oplus \Delta\boldsymbol{x}_i = \boldsymbol{x}_i \cdot \operatorname{Exp}(\Delta\boldsymbol{x}_i)$$

$\Omega_{ij}$ is the information matrix. $\ominus$ is the relative pose difference. $\oplus$ is the retraction onto the manifold.

**Normal equations.** $J_{ij}$ stacks the Jacobians $A_i = \partial\boldsymbol{r}_{ij}/\partial\boldsymbol{x}_i$ and $A_j = \partial\boldsymbol{r}_{ij}/\partial\boldsymbol{x}_j$.

$$H\,\Delta\boldsymbol{x} = \boldsymbol{b}, \qquad H = \sum_{(i,j) \in \mathcal{E}} J_{ij}^{\top}\Omega_{ij}J_{ij}, \qquad \boldsymbol{b} = \sum_{(i,j) \in \mathcal{E}} J_{ij}^{\top}\Omega_{ij}\boldsymbol{r}_{ij}$$

Each edge touches two poses, so $H$ is sparse.

**Pose-graph optimization (Algorithm 4).** Use it when relative pose constraints are the main information.

1. Start from initial poses, for example from odometry.
2. For each edge, compute $\boldsymbol{r}_{ij}$, $A_i$, $A_j$ and a robust weight $w_{ij}$ ($w_{ij} = 1$ without a kernel).
3. Set $\tilde{\Omega}_{ij} \leftarrow w_{ij}\Omega_{ij}$. Add the edge blocks to $H$ and $\boldsymbol{b}$.
4. Anchor the first pose: $H_{11}$ += $\Omega_{\text{prior}}$ and $\boldsymbol{b}_1$ += $\Omega_{\text{prior}}(\boldsymbol{x}_1^{\text{prior}} \ominus \boldsymbol{x}_1)$.
5. Solve $(H + \lambda\boldsymbol{I})\Delta\boldsymbol{x} = \boldsymbol{b}$ with sparse Cholesky or QR.
6. Retract: $\boldsymbol{x}_i \leftarrow \boldsymbol{x}_i \oplus \Delta\boldsymbol{x}_i$.
7. Stop when $\lVert\Delta\boldsymbol{x}\rVert_{\infty} < \epsilon$ or the relative cost decrease is below $\tau$.

Gauss-Newton is $\lambda = 0$. Levenberg-Marquardt uses $\lambda > 0$ far from the solution.
Robust kernel: replace $\lVert\boldsymbol{r}\rVert_{\Omega}^{2}$ with $\rho(\lVert\boldsymbol{r}\rVert_{\Omega}^{2})$, for example Huber or Tukey.
Gauge freedom: relative constraints fix no global frame. A prior $\boldsymbol{x}_1 \sim \mathcal{N}(\boldsymbol{x}_1^{\text{prior}}, \Sigma_{\text{prior}})$ fixes it.

**Factor-graph SLAM.** Variables $Y := \{X, L, \Theta\}$: poses, landmarks, sensor parameters and biases.

$$p(Y \mid Z) \propto \prod_k \phi_k(Y_k), \qquad \phi_k(Y_k) \propto \exp\left(-\tfrac{1}{2}\lVert \boldsymbol{r}_k(Y_k) \rVert_{R_k^{-1}}^{2}\right), \qquad \boldsymbol{r}_k(Y_k) := \boldsymbol{z}_k \ominus h_k(Y_k)$$

$$Y^{\star} = \arg\min_Y \sum_k \lVert \boldsymbol{r}_k(Y_k) \rVert_{\Omega_k}^{2}, \qquad \Omega_k := R_k^{-1}$$

Algorithm 5 equals Algorithm 4 with general factors. It has an optional Schur step before the solve.

**Schur complement.** Use it to eliminate many landmarks $L$ and solve for the pose-like variables $X$ only.

$$\begin{bmatrix} H_{XX} & H_{XL} \\ H_{LX} & H_{LL} \end{bmatrix}\begin{bmatrix} \Delta X \\ \Delta L \end{bmatrix} = \begin{bmatrix} \boldsymbol{b}_X \\ \boldsymbol{b}_L \end{bmatrix}$$

$$\left(H_{XX} - H_{XL}H_{LL}^{-1}H_{LX}\right)\Delta X = \boldsymbol{b}_X - H_{XL}H_{LL}^{-1}\boldsymbol{b}_L, \qquad \Delta L = H_{LL}^{-1}(\boldsymbol{b}_L - H_{LX}\Delta X)$$

$H_{LL}$ is block-diagonal or sparse, so its inverse is cheap. Incremental solvers (iSAM, iSAM2) update only the affected parts.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| All methods in the chapter | The map is static. The Markov property holds for motion and measurement. | Moving objects and scene changes violate the model. Dynamic SLAM must model them. |
| EKF-SLAM | A joint Gaussian belief and a good linearization around one mean. | Cost grows as $\mathcal{O}(N^2)$. Repeated linearization gives inconsistent, optimistic uncertainty. |
| EKF-SLAM, unknown correspondences | The $\chi^2$ gate separates existing and new features. | Spurious measurements create false landmarks that stay. One wrong match corrupts map and pose. |
| FastSLAM | Features are independent given the path. Enough particles cover the paths. | Particle depletion on long trajectories. Results depend on the proposal distribution and the resampling. |
| Pose-graph SLAM | Each constraint is a relative pose with Gaussian noise. A good initial guess exists. | One false loop closure distorts the map. Without a prior, the problem is underdetermined. |
| Gauss-Newton | The initial estimate is close to the optimum. | It can fail far from the solution. Levenberg-Marquardt adds damping. |
| Factor-graph SLAM | Each factor involves few variables, so $H$ is sparse. | A dense problem loses the speed advantage. Recomputing $H$ from scratch each time is wasteful. |
| ICP | A good initial relative pose and sufficient overlap. | It converges to a local minimum. Outliers and partial overlap degrade it. |
| Visual SLAM | Texture, stable light, no motion blur. | Monocular scale is ambiguous. Textureless scenes and blur break feature tracking. |
| Lidar and radar SLAM | Lidar: clear weather. Radar: tolerable multipath. | Lidar degrades in adverse weather. Radar gives many false positives and needs strong outlier rejection. |
| Loop closure | The place descriptor finds true revisits. | A false closure does great damage. Modules therefore prefer to miss closures. |

## Use in Our Project

SLAM is not part of the SO-101 control loop. The base is fixed, and forward kinematics gives the wrist-camera pose.
A SLAM system would estimate a quantity that the joint encoders already give.
What transfers: scene capture for simulation assets, calibration as a least-squares problem, and the optimization tools.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Online SLAM, EKF-SLAM, FastSLAM | Not used directly. No unknown map and no moving base exist in `SO101PickCube` or `SO101PickCubeVision`. | Do the notebooks for filter practice. Keep the methods for a mobile manipulator. |
| Visual SLAM front-end and back-end | Real-to-sim scene capture. `mast3r-slam` in [examples-monorepo](../examples-monorepo.md) gives poses, dense points and a mesh from one video. | Record a video of the real table. Run `mast3r-slam`. Compare the geometry with the MJCF scene. |
| Structure from motion, bundle adjustment | `pysfm` (COLMAP through pycolmap) in [examples-monorepo](../examples-monorepo.md) estimates camera intrinsics from a video. | Calibrate the wrist and overhead cameras. Set the simulated camera from the result. |
| Dense map, signed distance field | `tsdf-rs` in [examples-monorepo](../examples-monorepo.md); Isaac ROS Nvblox in [web_sources](../web_sources.md). | Fuse depth into a mesh with `tsdf-rs` for a sim asset. Nvblox needs a depth camera and a robot computer. |
| Camera projection model | Vision randomization of the camera in `pick_cube/so101/task.py`. | Use the calibrated $f_x, f_y, c_x, c_y$ as the center of the randomization range. |
| Factor graph with $\Theta$ (extrinsics, biases) | Hand-eye and overhead-camera calibration. Joint offsets from `robots/so101/real/get_calibration.py`. | Judgment: pose the calibration as a small factor graph. Variables: camera pose and joint offsets. |
| Nonlinear least squares, Levenberg-Marquardt | `tasks/sysid/so101` fits 24 joint parameters by minimizing rollout tracking error. | Read the sysid residual as $\boldsymbol{r}_k$. Judgment: add a robust kernel if a log has outliers. |
| Robust kernel, outlier rejection | Teleoperated episodes for ACT and SmolVLA contain failed or noisy segments. | Judgment: reject bad episodes before training. It is the data version of outlier rejection. |
| Gauge freedom, prior factor | The robot base frame is the fixed frame of the MJCF and of the real arm. | Express every camera and object pose in the base frame. |
| $\chi^2$ gate | Cube detections from the overhead camera. | Use the gate threshold for a 2D or 3D measurement. See [sensor-fusion](sensor-fusion.md). |
| Neural implicit maps, Gaussian splatting | `VLSplat` and Isaac Sim NuRec in [NAVIGATION](../../NAVIGATION.md) close the visual gap with captured scenes. | Use them later for camera appearance. They are not needed for the first deployment. |
| ICP | `pora-exercises/ch08/exercises/icp.ipynb`. Not used directly in the pipeline. | Use ICP to align a captured scene mesh with the simulated table. |

Cluster note from [examples-monorepo](../examples-monorepo.md): its CUDA environments need glibc 2.35, and the nodes have 2.34.
Second explanation: Freiburg lectures 12 to 18 (grid maps, SLAM, FastSLAM, graph SLAM, ICP) in [web_sources](../web_sources.md).

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `third_party/pora-exercises/ch14/range_bearing_ekf_slam.ipynb` (complete example) | EKF-SLAM with a range-bearing sensor and known correspondences. | 1 |
| `third_party/pora-exercises/ch14/exercises/ekf_slam.ipynb` (Problem 1) | Combined dynamics $g$, Jacobians $G_t$ and $H_t$ for $\boldsymbol{y}$, and `ekf_slam_update` with four landmarks. | 2 |
| `third_party/pora-exercises/ch14/pose_graph_slam.ipynb` (complete example) | Pose-graph SLAM against dead reckoning, with and without loop closure. | 3 |
| `third_party/pora-exercises/ch14/slam_utils.py` | Helper functions for the two example notebooks. | Read with 1 and 3 |

Do `ch13/exercises/ekf_localization.ipynb` first. The EKF-SLAM exercise extends it with the landmark state.
Loop closure appears only in `pose_graph_slam.ipynb`. The EKF-SLAM notebooks have no loop-closure step.

Self-check questions:

1. What is the difference between online SLAM and full SLAM? Answer: online SLAM estimates the current state and the map; full SLAM estimates the full trajectory and the map.
2. Why does EKF-SLAM not scale? Answer: the dense joint covariance costs $\mathcal{O}(N^2)$ memory and computation.
3. Which fact does FastSLAM use? Answer: given the path and the correspondences, the features are conditionally independent.
4. Why does a pose graph need a prior on one pose? Answer: relative constraints leave a gauge freedom; the trajectory can rotate or translate freely.
5. What does the Schur complement do? Answer: it eliminates the landmarks and leaves a smaller system in the pose variables.

## Further Reading

- Thrun et al. (2005), "Probabilistic Robotics": classical SLAM, FastSLAM and Rao-Blackwellized particle filters.
- Leonard and Durrant-Whyte (1991): a foundational reference for the classical formulation.
- "SLAM Handbook. From Localization and Mapping to Spatial Intelligence": optimization and factor graphs.
- Dellaert and Kaess (2006), Kaess et al. (2008): smoothing and mapping, iSAM.
- Kümmerle et al. (2011): g2o, graph optimization.
- Hartley and Zisserman (2002): robust estimation and bundle adjustment.
- Open-source frameworks named by the chapter: GTSAM, g2o, ORB-SLAM.
