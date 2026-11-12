# Sensor Fusion and Object Tracking

Source: <https://porabook.com/book/sensor-fusion/>. Book part: Part III, Robot Localization and Mapping, Chapter 15.
Notebook folder: `third_party/pora-exercises/ch15`.

## Core Idea

One sensor has limits in range, field of view and resolution. It also drifts and fails.
Sensor fusion treats each sensor output as a probabilistic observation of one latent state.
Bayes' rule multiplies the likelihoods. The posterior is sharper than each single source.
The Kalman family does this in closed form: a stacked update, or a sum in information form.
Working systems also need registration, correct timestamps, bias states, outlier gates and honest covariances.
Mental model: uncertainty is as important a piece of information as the state itself.

## Chapter Map

```mermaid
flowchart TD
    TAX[15.1 Taxonomy: data, fusion level and relationship, architecture] --> BAY[15.2 Bayesian fusion: product of likelihoods]
    BAY --> KF[15.2.1 Kalman fusion: stacked form, information form, NIS, bias augmentation]
    BAY --> CI[15.2.2 Covariance Intersection for unknown correlations]
    KF --> ENG[15.3 Engineering: registration, timestamps, multi-rate, late packets, faults, numerics]
    CI --> ARCH[15.4 Architectures: centralized, decentralized, distributed]
    KF --> ARCH
    ENG --> TRK[15.5 Object tracking: gating, data association, track management, RFS, metrics]
    KF --> TRK
    TRK --> LEARN[15.6 Learning-era fusion: early, mid, late, BEV, adaptor, V2X, calibration]
    ARCH --> LEARN
```

| Section | What it establishes |
|---|---|
| Introduction | Three reasons for fusion: complementarity, redundancy, cooperation. |
| 15.1 Taxonomy | Data imperfections; early, mid and late fusion; competitive, complementary and cooperative fusion; three architectures. |
| 15.2 Bayesian Approach | Fusion is a product of likelihoods under conditional independence. |
| 15.2.1 Linear-Gaussian Fusion | Stacked Kalman update, information form, NIS test, bias-aware state augmentation, EKF and UKF for nonlinear sensors. |
| 15.2.2 Unknown Correlations | Covariance Intersection stays consistent without cross-covariances. |
| 15.3 Engineering Realities | Calibration, stamp against arrival time, multi-rate updates, fixed-lag smoothing, fault detection, Joseph form. |
| 15.4 Fusion Architectures | Where fusion happens and what the nodes exchange. Consensus information filtering. |
| 15.5 Object Tracking | Motion models, gating, GNN, JPDA, MHT, track management, RFS filters, MOTA, IDF1, HOTA. |
| 15.6 Learning-Era Fusion | Feature fusion in bird's-eye view (BEV), the feature-to-filter adaptor, calibrated uncertainty, conformal prediction. |

| Fusion level | What the system fuses | Trade-off |
|---|---|---|
| Early (raw space) | Raw or lightly processed measurements in one geometric frame. | Best geometric precision. High bandwidth, strict time alignment, sensitive to calibration errors. |
| Mid (feature space) | Learned features, often in a BEV grid. | Most accuracy for each byte. Needs time-consistent ego motion. |
| Late (decision space) | Detections, tracks, occupancy with uncertainties. | Low bandwidth. Little chance to correct upstream errors. |

## Key Results

Symbols: $\boldsymbol{x}_t$ latent state, $\boldsymbol{z}_t^{(i)}$ measurement of sensor $i$, $m$ sensors.

**Bayesian fusion.** Use it when the measurements are conditionally independent given the state.

$$p(\boldsymbol{x}_t \mid \mathcal{Z}_t) \propto p(\boldsymbol{x}_t)\prod_{i=1}^{m} p(\boldsymbol{z}_t^{(i)} \mid \boldsymbol{x}_t)$$

**Two scalar sensors (Example 15.2.1).** The estimate is a precision-weighted average, and $\sigma^2 < \min\{\sigma_1^2, \sigma_2^2\}$.

$$\mu = \frac{z_1\sigma_2^2 + z_2\sigma_1^2}{\sigma_1^2 + \sigma_2^2}, \qquad \sigma^2 = \frac{\sigma_1^2\sigma_2^2}{\sigma_1^2 + \sigma_2^2}$$

With a Gaussian prior $x \sim \mathcal{N}(\mu_0, \sigma_0^2)$:

$$\sigma_{\text{post}}^{-2} = \sigma_0^{-2} + \sigma_1^{-2} + \sigma_2^{-2}, \qquad \mu_{\text{post}} = \sigma_{\text{post}}^{2}\left(\frac{\mu_0}{\sigma_0^2} + \frac{z_1}{\sigma_1^2} + \frac{z_2}{\sigma_2^2}\right)$$

**Stacked multi-sensor Kalman update.** Use it for centralized fusion on one platform.

$$\boldsymbol{z}_t = \begin{bmatrix} \boldsymbol{z}_t^{(1)} \\ \vdots \\ \boldsymbol{z}_t^{(m)} \end{bmatrix}, \qquad C_t = \begin{bmatrix} C_t^{(1)} \\ \vdots \\ C_t^{(m)} \end{bmatrix}, \qquad R_t = \operatorname{blkdiag}(R_t^{(1)}, \ldots, R_t^{(m)})$$

$$\tilde{\boldsymbol{z}}_t = \boldsymbol{z}_t - C_t\bar{\boldsymbol{\mu}}_t, \qquad S_t = C_t\bar{\Sigma}_tC_t^{\top} + R_t, \qquad K_t = \bar{\Sigma}_tC_t^{\top}S_t^{-1}$$

$$\boldsymbol{\mu}_t = \bar{\boldsymbol{\mu}}_t + K_t\tilde{\boldsymbol{z}}_t, \qquad \Sigma_t = (I - K_tC_t)\bar{\Sigma}_t$$

A sensor with a smaller covariance in $R_t$ gets more weight in the gain.

**Information form.** $Y_t = \Sigma_t^{-1}$, $\mathbf{y}_t = Y_t\boldsymbol{\mu}_t$. Fusion is a sum. Use it for decentralized and distributed fusion.

$$\Delta Y^{(i)} = C_t^{(i)\top}R_t^{(i)-1}C_t^{(i)}, \qquad \Delta\mathbf{y}^{(i)} = C_t^{(i)\top}R_t^{(i)-1}\boldsymbol{z}_t^{(i)}$$

$$Y^{+} = Y^{-} + \sum_i \Delta Y^{(i)}, \qquad \mathbf{y}^{+} = \mathbf{y}^{-} + \sum_i \Delta\mathbf{y}^{(i)}$$

**Normalized Innovation Squared (NIS).** It follows a $\chi^2$ distribution under a correct model. Use it to gate outliers and to detect faults.

$$\text{NIS} = \tilde{\boldsymbol{z}}_t^{\top}S_t^{-1}\tilde{\boldsymbol{z}}_t$$

Example gate: for $d = 2$, the 0.99 threshold is $\chi_{2,0.99}^{2} \approx 9.21$.

**Bias-aware fusion (state augmentation).** Use it when a sensor has a bias that looks like a state error.

$$\boldsymbol{x}' = \begin{bmatrix} \boldsymbol{x} \\ \boldsymbol{b} \end{bmatrix}, \qquad \boldsymbol{b}_t = \boldsymbol{b}_{t-1} + \boldsymbol{w}_t, \qquad \boldsymbol{w}_t \sim \mathcal{N}(\boldsymbol{0}, Q_b)$$

The measurement $\boldsymbol{z}_t = C\boldsymbol{x}_t + \boldsymbol{b}_t + \boldsymbol{\delta}_t$ is linear in $\boldsymbol{x}'$ with the measurement matrix $[C\ \ I]$.

**Multi-sensor example (Example 15.2.2).** State $[p, v, a]^{\top}$. Lidar and GNSS measure $p$. The IMU measures $a$.

$$A = \begin{bmatrix} 1 & T & \tfrac{T^2}{2} \\ 0 & 1 & T \\ 0 & 0 & 1 \end{bmatrix}, \qquad C = \begin{bmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \qquad R_t = \operatorname{diag}(\sigma_{\text{lidar}}^2, \sigma_{\text{gnss}}^2, \sigma_{\text{imu}}^2)$$

**Covariance Intersection (CI).** Use it to fuse two estimates with unknown cross-covariance.

$$\Sigma_{\text{CI}}^{-1} = \omega\Sigma_1^{-1} + (1-\omega)\Sigma_2^{-1}, \qquad \boldsymbol{\mu}_{\text{CI}} = \Sigma_{\text{CI}}\left(\omega\Sigma_1^{-1}\boldsymbol{\mu}_1 + (1-\omega)\Sigma_2^{-1}\boldsymbol{\mu}_2\right)$$

Choose $\omega \in [0, 1]$ to minimize $\operatorname{tr}(\Sigma_{\text{CI}})$ or $\log\det\Sigma_{\text{CI}}$. CI is consistent for any true correlation.

**Miscalibration, linearized.** $\boldsymbol{\eta}$ is a small pose perturbation of the body-to-sensor transform $T_B^S$. $J_T$ is its sensitivity.

$$\boldsymbol{z} \approx h(\bar{T}_B^S\boldsymbol{x}) + J_T\boldsymbol{\eta} + \boldsymbol{\delta}$$

Option 1: inflate the measurement covariance by $J_T\Sigma_TJ_T^{\top}$. Option 2: add the extrinsic to the state with a slow random walk.

**Timing rules.**

1. Apply each measurement at its measurement timestamp, not at its arrival time.
2. Subtract known fixed latencies, so that the stamp is the exposure time.
3. Keep a priority queue keyed by measurement time.
4. Predict to the earliest stamp.
5. Apply all measurements with that stamp.

**Out-of-sequence measurement with fixed-lag RTS smoothing.** Use it when a packet arrives $\ell$ steps late, $0 \leq \ell \leq L$.

1. Keep a buffer of estimates $\{\boldsymbol{\mu}_{j|j}, \Sigma_{j|j}\}_{j=k-L}^{k}$ and the dynamics $(A, Q)$.
2. Run an RTS backward pass from $k$ to $k-\ell$.
3. Insert the update at $k-\ell$ with $\boldsymbol{\mu}_{k-\ell|k}$ as the prior.
4. Propagate forward to $k$ again and apply the later measurements again.
5. Commit the corrected states.

**Fault response.** Inflate $R$ of a sensor from its recent NIS. For a bias or scale error, augment the state.

**Joseph stabilized form.** It keeps the covariance positive semidefinite in finite precision.

$$\Sigma_t = (I - K_tC_t)\bar{\Sigma}_t(I - K_tC_t)^{\top} + K_tRK_t^{\top}$$

**Track-to-track fusion with a common prior.** Each node sends its increment. The fusion node adds them.

$$\Delta Y \equiv Y^{+} - Y^{-}, \qquad \Delta\mathbf{y} \equiv \mathbf{y}^{+} - \mathbf{y}^{-}, \qquad (Y, \mathbf{y}) \leftarrow (Y^{-}, \mathbf{y}^{-}) + \sum_i (\Delta Y^{(i)}, \Delta\mathbf{y}^{(i)})$$

**Consensus information filtering (Algorithm 1, node $i$).** $n$ nodes, $r$ rounds, mixing weights $w_{ij}$ with $\sum_j w_{ij} = 1$.

1. Initialize: $\widetilde{\Delta Y}_i \leftarrow \Delta Y_i$ and $\widetilde{\Delta\mathbf{y}}_i \leftarrow \Delta\mathbf{y}_i$.
2. For each round, average over the neighbors: $\widetilde{\Delta Y}_i \leftarrow \sum_j w_{ij}\widetilde{\Delta Y}_j$ and $\widetilde{\Delta\mathbf{y}}_i \leftarrow \sum_j w_{ij}\widetilde{\Delta\mathbf{y}}_j$.
3. Recover the posterior: $Y_i^{+} \leftarrow Y^{-} + n\,\widetilde{\Delta Y}_i$ and $\mathbf{y}_i^{+} \leftarrow \mathbf{y}^{-} + n\,\widetilde{\Delta\mathbf{y}}_i$.

**Constant-velocity tracking model.** State $[x, y, \dot{x}, \dot{y}]^{\top}$ with white-acceleration noise of intensity $q$. Start with this model.

$$F(\Delta t) = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \qquad Q(q, \Delta t) = q\begin{bmatrix} \tfrac{\Delta t^3}{3} & 0 & \tfrac{\Delta t^2}{2} & 0 \\ 0 & \tfrac{\Delta t^3}{3} & 0 & \tfrac{\Delta t^2}{2} \\ \tfrac{\Delta t^2}{2} & 0 & \Delta t & 0 \\ 0 & \tfrac{\Delta t^2}{2} & 0 & \Delta t \end{bmatrix}$$

**Gate.** A detection $\boldsymbol{z}$ is compatible with a track if $m^2$ is below a $\chi_d^2$ threshold.

$$m^2(\boldsymbol{z}) = (\boldsymbol{z} - \bar{\boldsymbol{z}})^{\top}S^{-1}(\boldsymbol{z} - \bar{\boldsymbol{z}})$$

**Global Nearest Neighbor (Algorithm 2).** Use it in clear scenes.

1. For each track, compute $\hat{\boldsymbol{z}}_i$ and $S_i$. Gate the detections by $m^2 \leq \tau$.
2. Build the cost $C_{ij} = m_{ij}^2$ for gated pairs, and a large cost otherwise.
3. Solve the assignment with the Hungarian algorithm.
4. Update matched tracks with a KF or EKF.
5. For an unmatched track, increase its uncertainty and decrease its survival score.
6. For an unmatched detection, run the initiation logic (M hits in the last N frames).

**JPDA moment matching.** Use it when several associations are plausible. $\beta_{ij}$ are association probabilities; $j = 0$ is a missed detection.

$$\boldsymbol{\mu}^{+} = \sum_{j=0}^{M}\beta_{ij}\boldsymbol{\mu}_j^{+}, \qquad \Sigma^{+} = \sum_{j=0}^{M}\beta_{ij}\left[\Sigma_j^{+} + (\boldsymbol{\mu}_j^{+} - \boldsymbol{\mu}^{+})(\boldsymbol{\mu}_j^{+} - \boldsymbol{\mu}^{+})^{\top}\right]$$

**Motion plus appearance cost.** $\phi_j$ is a detection embedding. $\psi_i$ is the appearance model of a track.

$$C_{ij} = \lambda_m\,d_{\text{Mahalanobis}}^{2}(\boldsymbol{z}_j, \hat{\boldsymbol{z}}_i) + \lambda_a\left(1 - \operatorname{cosSim}(\phi_j, \psi_i)\right)$$

**Tracking metric.** FN missed detections, FP false positives, IDSW identity switches, GT ground-truth objects.

$$\text{MOTA} = 1 - \frac{\text{FN} + \text{FP} + \text{IDSW}}{\text{GT}}$$

IDF1 and HOTA weight identity preservation more than MOTA.

**Feature-to-filter adaptor (Algorithm 3).** Use it to feed a learned detection $(\hat{\boldsymbol{p}}, \Sigma_{\text{net}}, s)$ into a filter.

1. Discard the detection if $s < s_{\min}$.
2. Set $\boldsymbol{z} \leftarrow \hat{\boldsymbol{p}}$ and $R \leftarrow \operatorname{calib}(\Sigma_{\text{net}})$.
3. Compute the innovation and the NIS.
4. If NIS $\leq \chi_{d,\alpha}^{2}$, update the track with a KF or EKF.
5. If not, reject the detection or decrease its weight.
6. Log the NIS for calibration monitoring.

Fit $\operatorname{calib}$ offline so that the NIS matches the $\chi^2$ quantiles on held-out data.

**Camera pixel to BEV cell.** Pixel $(u, v)$ with estimated depth $\hat{d}$, intrinsics $K$, camera-to-ego transform $T_{\text{cam}}^{\text{ego}}$.

$$\boldsymbol{x}_{\text{ego}} = T_{\text{cam}}^{\text{ego}}\,\hat{d}\,K^{-1}\begin{bmatrix} u \\ v \\ 1 \end{bmatrix}$$

**Uncertainty tools.** Temperature scaling for classification, an affine variance map for regression, deep ensembles, evidential models.
Conformal prediction gives sets with coverage $1 - \alpha$: accept a prediction only if its score is $\leq q_{1-\alpha}$.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Bayesian fusion (product of likelihoods) | Measurements are conditionally independent given the state. | Shared timing, mounting or processing correlates the streams. The posterior becomes overconfident. |
| Stacked Kalman update | Linear models, Gaussian noise, block-diagonal $R_t$, measurements at one time. | An unmodeled bias pulls the estimate. A wrong stamp shifts the update in time. |
| Bias augmentation | The bias is a slow random walk and is observable from the other sensors. | Problem 2 asks this question: an IMU alone cannot give a good position estimate. |
| Naive fusion of two estimates | The two estimates are independent. | Shared process noise or shared measurements cause double counting. NIS and NEES fail the $\chi^2$ check. |
| Covariance Intersection | No knowledge of the cross-covariance. | It is conservative. It gives up some optimality. |
| Spatial registration | Intrinsics and extrinsics are correct and stay correct. | Temperature, wear and firmware change them. A filter that becomes overconfident is a symptom. |
| Early fusion | Tight calibration and time alignment. | A milliradian of yaw error becomes a meter of error at long range. |
| Time handling | The stamp is the true measurement time. | A packet stamped 1.000 s and applied at 1.030 s biases the estimate and the covariance. |
| Fixed-lag smoothing | The lag $L$ exceeds the delay jitter. | A packet outside the window must be discarded or applied with inflated covariance. |
| GNN | One association hypothesis is enough. | Crossing targets swap identities. |
| JPDA, MHT | Clutter and association probabilities are modeled. Pruning keeps the hypotheses few. | Worst-case cost is combinatorial. |
| Learned detector in a filter | Its confidence and covariance are calibrated. | Neural confidences are often miscalibrated. Gates then admit outliers. |
| Back-propagation through a filter | Gains and covariances stay positive definite. | The uncertainty can collapse. The filter becomes a brittle function approximator. |
| Distributed consensus | A connected graph, a common prior, independent increments. | Repeated mixing injects the same evidence several times. Use innovations or CI-consensus. |

## Use in Our Project

This is the chapter of Part III with the most direct use for a fixed-base arm.
The chapter itself names the case: mobile manipulators combine joint encoders with depth sensing.
What does not transfer: GNSS, radar, V2X, BEV grids, distributed consensus and multi-target traffic tracking.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Mid-level (feature) fusion | `SO101PickCubeVision` fuses a 16 x 16 wrist image with joint and end-effector observations in the policy network. ACT and SmolVLA fuse camera features with the robot state. | Read these policies as learned mid-level fusion. No filter sits between sensor and action. |
| Modality dropout, graceful degradation | Vision randomization and pixel noise in `pick_cube/so101/task.py`. Two cameras in the LeRobot datasets for ACT and SmolVLA. | Judgment: drop one camera at random during IL training. Then test with one camera covered. |
| Bias-aware modeling | `task.py` adds a bias for each scenario on `joint_pos` (uniform, 0.01) and `ee_pos` (uniform, 0.0025). | Measure the real joint offsets with `robots/so101/real/get_calibration.py`. Keep the simulated bias range above them. |
| Stamp against arrival time | `robots/so101/real/device.py` records a command timestamp. `tasks/sysid/so101` estimates the serial command transport delay. `task.py` randomizes `control_delay` with `delay=(0.000, 0.004)`. | Compare the measured delay with the randomized range. Widen the range if the real delay is larger. |
| Multi-rate and asynchronous sensors | Cameras run near 30 FPS in the `physical-ai-studio` docs. The control loop has its own rate in `deploy/env.py` (`control_freq_hz`). | Log stamp-minus-arrival statistics for camera frames in teleoperated episodes. Pair each frame with the joint state of its stamp. |
| Precision-weighted fusion of two sensors | Cube position from the wrist camera and from the overhead camera on the real arm. | Fuse the two estimates with the scalar formula for each axis. Weight each camera by its measured variance. |
| Spatial registration, extrinsic uncertainty | Wrist-camera pose from forward kinematics. Overhead-camera pose from a calibration. | Inflate $R$ of a camera detection by $J_T\Sigma_TJ_T^{\top}$. Or randomize the camera pose in simulation, as `task.py` does. |
| Feature-to-filter adaptor, NIS | A learned cube detector that feeds the state policy `SO101PickCube` on the real arm (`ee_to_object`). | Calibrate the detector covariance on held-out frames. Gate detections with the NIS before the policy reads them. |
| Kalman fusion with a kinematic model | Joint velocity in `device.py` is a finite difference of position. | Judgment: fuse position readings with a constant-velocity model if the velocity signal is too noisy. |
| Learned dynamics residuals, learned measurement models | Not used directly. System identification in `tasks/sysid/so101` fits physical parameters, not a residual network. | Judgment: consider a residual actuator model only if sysid leaves a clear gap. |
| GNN and track management | Several cubes: `imitation_learning/so101_gym/assets/so100_multicube_ee.xml`. Occlusion by the gripper. | Coast the cube estimate through short occlusions. Use GNN with a gate for several cubes. |
| MOTA, IDF1, HOTA | Not used directly. Our metric is the task success rate. | Use them only if you evaluate a multi-object detector by itself. |
| Covariance Intersection, consensus, V2X, BEV | Not used directly. One robot, one computer, centralized fusion. | Keep CI in mind if two separate estimators report the same cube. |
| Calibration of learned confidence | Policy evaluation in sim-to-sim and on the real arm. | Judgment: check detector reliability diagrams before you blame the policy for a failed grasp. |

Depth later: an Intel RealSense opens Isaac ROS Nvblox and FoundationPose, see [web_sources](../web_sources.md).
Training and deploy files: [mujoco_playground](../mujoco_playground.md). Data collection and policies: [physical-ai-studio](../physical-ai-studio.md).

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| Problem 1, Variance Reduction (by hand, no notebook) | Derive the precision-weighted mean and prove $\sigma^2 < \min\{\sigma_1^2, \sigma_2^2\}$. | 1 |
| `third_party/pora-exercises/ch15/exercises/kalman_sensor_fusion.ipynb` (Problem 2) | Kalman fusion for a 1D car with three sensor sets: IMU, IMU and lidar, all three. Then a GNSS bias state. | 2 |
| `third_party/pora-exercises/ch15/exercises/utils.py` | Helper code that the notebook imports. | Read with 2 |

Do `ch12/exercises/kalman_filter.ipynb` first. Problem 2 reuses the same update function.

Self-check questions:

1. Which three patterns motivate fusion? Answer: complementarity, redundancy and cooperation.
2. Why is the fused variance of two sensors smaller than each single variance? Answer: precisions add, so $\sigma^2 = \sigma_1^2\sigma_2^2 / (\sigma_1^2 + \sigma_2^2)$.
3. How does a filter learn a constant sensor bias? Answer: augment the state with the bias and give it a random-walk model.
4. At which time must the filter apply a measurement? Answer: at the measurement timestamp, not at the arrival time.
5. When must you use Covariance Intersection? Answer: when the cross-covariance of two estimates is unknown and independence is doubtful.

## Further Reading

- Bar-Shalom et al. (2001): from Bayesian filtering to multisensor fusion.
- Simon (2006): KF, EKF, UKF and numerical issues such as the Joseph form.
- Thrun et al. (2005), "Probabilistic Robotics": Bayes filters and likelihood thinking.
- Gustafsson (2013): a compact, practical overview of statistical sensor fusion.
- Blackman and Popoli (1999): gating, assignment and multi-target tracking.
- Forster et al. (2016): on-manifold IMU preintegration.
- Guo et al. (2017): temperature scaling for neural confidence calibration.
- Angelopoulos et al. (2023): a tutorial on conformal prediction.
