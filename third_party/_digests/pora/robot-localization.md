# Robot Localization

Source: <https://porabook.com/book/robot-localization/>. Book part: Part III, Robot Localization and Mapping, Chapter 13.
Notebook folder: `third_party/pora-exercises/ch13`.

## Core Idea

Localization estimates the robot pose with respect to a known map.
The chapter adds the map $`\boldsymbol{m}`$ to both models of the Bayes filter.
The result is Markov localization: a clean reference that is not tractable in general.
Two belief choices make it practical. EKF localization keeps one Gaussian for pose tracking.
Monte Carlo localization (MCL) keeps particles for global localization and the kidnapped robot problem.
Mental model: same filter, plus a map, plus data association (which measurement belongs to which landmark).

## Chapter Map

```mermaid
flowchart TD
    T[13.1 Taxonomy: initial pose, environment, action selection, number of robots] --> F
    BF[Chapters 11 and 12: Bayes filter, EKF, particle filter] --> F[13.2 Belief conditioned on the map]
    MAP[Map representation: feature-based or cell-based] --> F
    F --> TM[13.3 Map-aware transition model]
    F --> MM[13.3.1 Map-aware measurement model]
    TM --> ML[13.4 Markov localization]
    MM --> ML
    ML --> EKF[13.5 EKF localization]
    ML --> MCL[13.6 Monte Carlo localization]
    EKF --> KC[13.5.1 Known correspondences]
    EKF --> UC[13.5.2 Unknown correspondences: maximum likelihood, Mahalanobis distance, validation gate]
```

| Section | What it establishes |
|---|---|
| 13.1 Taxonomy | Four axes of localization problems and their algorithmic consequences (Table 13.1). |
| 13.2 Localization via Bayesian Filtering | The belief is $`p(\boldsymbol{x}_t \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}, \boldsymbol{m})`$. Maps are feature-based or cell-based. |
| 13.3 Map-Aware State Transition Model | The motion model times a map prior $`p(\boldsymbol{x}_t \mid \boldsymbol{m})`$ suppresses impossible poses. |
| 13.3.1 Map-Aware Measurement Model | Measurement components factor under conditional independence. |
| 13.4 Markov Localization | The Bayes filter with map-aware models. It is a reference, not an implementation. |
| 13.5 EKF Localization | A Gaussian belief on a feature-based map of point landmarks. |
| 13.5.1 Known Correspondences | Sequential EKF updates, one for each landmark measurement. |
| 13.5.2 Unknown Correspondences | Maximum-likelihood data association with a validation gate. |
| 13.6 Monte Carlo Localization | The particle filter with map-aware models. |

Taxonomy (Table 13.1):

| Axis | Cases | Consequence |
|---|---|---|
| Initial pose | Pose tracking, global localization, kidnapped robot | Tracking fits a unimodal Gaussian filter. The other two need a multimodal belief. |
| Environment | Static, slowly varying, strongly dynamic | A static map is simple. Dynamic elements need robust measurement models. |
| Action selection | Passive, active | Active localization couples the filter with a planner that seeks information. |
| Number of robots | Single robot, multi-robot | Shared maps and inter-robot observations couple the estimation problems. |

## Key Results

Symbols: $`\boldsymbol{x}_t`$ is the pose, for a planar robot $`(x_t, y_t, \theta_t)`$. $`\boldsymbol{m} = \{m_1, \ldots, m_N\}`$ is the map.
$`c_t^i`$ is the index of the landmark that produced measurement $`i`$. $`c_t^i = N+1`$ means "no known landmark".

**Belief with a map.** It is the target of every method in the chapter.

```math
\text{bel}(\boldsymbol{x}_t) := p(\boldsymbol{x}_t \mid \boldsymbol{z}_{1:t}, \boldsymbol{u}_{1:t}, \boldsymbol{m})
```

**Map-aware transition model.** Use it to reuse a motion model and add the map as a cheap correction.

```math
p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t, \boldsymbol{m}) \approx \eta\,\frac{p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t)\,p(\boldsymbol{x}_t \mid \boldsymbol{m})}{p(\boldsymbol{x}_t)}
```

$`p(\boldsymbol{x}_t \mid \boldsymbol{m})`$ is the probability of a pose given only the map. It is zero inside a wall.
The derivation uses one approximation: $`p(\boldsymbol{m} \mid \boldsymbol{x}_t, \boldsymbol{x}_{t-1}, \boldsymbol{u}_t) \approx p(\boldsymbol{m} \mid \boldsymbol{x}_t)`$.
In practice: predict with the kinematic model, then reweight or prune with $`p(\boldsymbol{x}_t \mid \boldsymbol{m})`$.

**Map-aware measurement model.** Use it to process beams or landmark observations one at a time.

```math
p(\boldsymbol{z}_t \mid \boldsymbol{x}_t, \boldsymbol{m}) = \prod_{i=1}^{p} p(\boldsymbol{z}_t^i \mid \boldsymbol{x}_t, \boldsymbol{m})
```

**Markov localization (Algorithm 1).** Use it as the reference recursion.

1. Predict, for each $`\boldsymbol{x}_t`$:

```math
\overline{\text{bel}}(\boldsymbol{x}_t) = \int p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}, \boldsymbol{u}_t, \boldsymbol{m})\,\text{bel}(\boldsymbol{x}_{t-1})\,d\boldsymbol{x}_{t-1}
```

2. Correct, for each $`\boldsymbol{x}_t`$:

```math
\text{bel}(\boldsymbol{x}_t) = \eta\,p(\boldsymbol{z}_t \mid \boldsymbol{x}_t, \boldsymbol{m})\,\overline{\text{bel}}(\boldsymbol{x}_t)
```

**EKF localization models.** Point landmarks $`m_j = (m_{j,x}, m_{j,y})`$ in the global frame.

```math
\boldsymbol{x}_t = f(\boldsymbol{x}_{t-1}, \boldsymbol{u}_t) + \boldsymbol{\epsilon}_t, \qquad \boldsymbol{z}_t^i = h(\boldsymbol{x}_t, j, \boldsymbol{m}) + \boldsymbol{\delta}_t
```

```math
F_t = \nabla_{\boldsymbol{x}} f(\boldsymbol{\mu}_{t-1}, \boldsymbol{u}_t), \qquad H_t^{c_t^i} = \nabla_{\boldsymbol{x}} h(\bar{\boldsymbol{\mu}}_t, c_t^i, \boldsymbol{m})
```

with $`\boldsymbol{\epsilon}_t \sim\mathcal{N}(\boldsymbol{0}, Q_t)`$ and $`\boldsymbol{\delta}_t \sim\mathcal{N}(\boldsymbol{0}, R_t)`$.

**EKF localization with known correspondences (Algorithm 2).** Use it for pose tracking with moderate uncertainty.

1. Predict: $`\bar{\boldsymbol{\mu}}_t = f(\boldsymbol{\mu}_{t-1}, \boldsymbol{u}_t)`$ and $`\bar{\Sigma}_t = F_t\Sigma_{t-1}F_t^{\top} + Q_t`$.
2. For each measurement $`\boldsymbol{z}_t^i`$, set $`j = c_t^i`$.
3. Compute $`S_t^i = H_t^j\bar{\Sigma}_t[H_t^j]^{\top} + R_t`$.
4. Compute $`K_t^i = \bar{\Sigma}_t[H_t^j]^{\top}[S_t^i]^{-1}`$.
5. Update the mean: $`\bar{\boldsymbol{\mu}}_t = \bar{\boldsymbol{\mu}}_t + K_t^i(\boldsymbol{z}_t^i - h(\bar{\boldsymbol{\mu}}_t, j, \boldsymbol{m}))`$.
6. Update the covariance: $`\bar{\Sigma}_t = (I - K_t^iH_t^j)\bar{\Sigma}_t`$.
7. After the loop, set $`\boldsymbol{\mu}_t = \bar{\boldsymbol{\mu}}_t`$ and $`\Sigma_t = \bar{\Sigma}_t`$.

Sequential updates equal one stacked update. Gaussian likelihood terms multiply in any order.

**Maximum-likelihood data association.** Use it when the correspondences are unknown.
The chapter scores each measurement-landmark pair independently under the predicted belief.

```math
\hat{\boldsymbol{z}}_t^j = h(\bar{\boldsymbol{\mu}}_t, j, \boldsymbol{m}), \qquad S_t^j = H_t^j\bar{\Sigma}_t(H_t^j)^{\top} + R_t
```

```math
\hat{c}_t^i = \arg\min_{c_t^i} d_t^{i, c_t^i}, \qquad d_t^{ij} = (\boldsymbol{z}_t^i - \hat{\boldsymbol{z}}_t^j)^{\top}(S_t^j)^{-1}(\boldsymbol{z}_t^i - \hat{\boldsymbol{z}}_t^j)
```

$`d_t^{ij}`$ is the Mahalanobis distance between the measurement and its prediction under landmark $`j`$.
Validation gate: if the minimum distance exceeds a threshold, assign index $`N+1`$ and skip the update.

**EKF localization with unknown correspondences (Algorithm 3).**

1. Predict as in Algorithm 2.
2. For each measurement $`\boldsymbol{z}_t^i`$ and each landmark $`k`$, compute $`\hat{\boldsymbol{z}}_t^k`$ and $`S_t^k`$.
3. Select $`j = \arg\min_k (\boldsymbol{z}_t^i - \hat{\boldsymbol{z}}_t^k)^{\top}[S_t^k]^{-1}(\boldsymbol{z}_t^i - \hat{\boldsymbol{z}}_t^k)`$.
4. Update with landmark $`j`$: $`K_t^i = \bar{\Sigma}_t[H_t^j]^{\top}[S_t^j]^{-1}`$, then mean and covariance as in Algorithm 2.

**Range and bearing model (Example 13.5.1).** Differential-drive robot with state $`[x, y, \theta]^{\top}`$.

```math
h(\boldsymbol{x}_t, j, \boldsymbol{m}) = \begin{bmatrix} \sqrt{(m_{j,x} - x)^2 + (m_{j,y} - y)^2} \\ \operatorname{atan2}(m_{j,y} - y,\ m_{j,x} - x) - \theta \end{bmatrix}
```

With $`q = (m_{j,x} - \bar{\mu}_{t,x})^2 + (m_{j,y} - \bar{\mu}_{t,y})^2`$ (shorthand of this digest), the Jacobian is:

```math
H_t^j = \begin{bmatrix} -\dfrac{m_{j,x} - \bar{\mu}_{t,x}}{\sqrt{q}} & -\dfrac{m_{j,y} - \bar{\mu}_{t,y}}{\sqrt{q}} & 0 \\ \dfrac{m_{j,y} - \bar{\mu}_{t,y}}{q} & -\dfrac{m_{j,x} - \bar{\mu}_{t,x}}{q} & -1 \end{bmatrix}, \qquad R_t = \begin{bmatrix} \sigma_r^2 & 0 \\ 0 & \sigma_\phi^2 \end{bmatrix}
```

**Monte Carlo localization (Algorithm 4).** Use it for global localization and for the kidnapped robot problem.

1. For each particle, sample $`\bar{\boldsymbol{x}}_t^{[k]} \sim p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t, \boldsymbol{m})`$.
2. For each particle, compute $`w_t^{[k]} = p(\boldsymbol{z}_t \mid \bar{\boldsymbol{x}}_t^{[k]}, \boldsymbol{m})`$.
3. Draw $`K`$ indices $`i`$ with probability $`\propto w_t^{[i]}`$.
4. Add each drawn $`\bar{\boldsymbol{x}}_t^{[i]}`$ to $`\mathcal{P}_t`$.

For global localization, start with particles over the full map.

**Exercise models (Problems 1 and 2).** Unicycle dynamics and a relative-position measurement of four known landmarks.

```math
x_{t+1} = x_t + V_t\cos(\theta_t)\Delta t + \epsilon_t^x, \qquad y_{t+1} = y_t + V_t\sin(\theta_t)\Delta t + \epsilon_t^y, \qquad \theta_{t+1} = \theta_t + \omega_t\Delta t + \epsilon_t^\theta
```

```math
\boldsymbol{z}_t^i = \begin{bmatrix} \cos\theta_t & \sin\theta_t \\ -\sin\theta_t & \cos\theta_t \end{bmatrix}\left(\begin{bmatrix} m_{i,x} \\ m_{i,y} \end{bmatrix} - \begin{bmatrix} x_t \\ y_t \end{bmatrix}\right) + \boldsymbol{\delta}_t, \qquad Q = 0.1\,\Delta t^2 I, \quad R = 0.25\,I
```

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| All methods in the chapter | The map is known and largely static. One robot. | Doors, furniture and people change the scene. The measurement model must absorb them as noise. |
| Map-aware transition model | The map depends on the past only through the current pose. | It is an approximation. The chapter uses it to keep the existing motion model. |
| Map-aware measurement model | Measurement components are conditionally independent given pose and map. | Nearby range beams that hit the same object are correlated. The filter becomes overconfident. |
| Cell-based map | The cell size fits the task. | Small cells cost memory and time. Large cells blur detail and misrepresent narrow passages. |
| Markov localization | The filter can hold an arbitrary belief and integrate over all poses. | It is not tractable for continuous or high-dimensional states. |
| EKF localization | One Gaussian describes the belief. The initial pose is known with small uncertainty. | It cannot represent several separated pose hypotheses. Global localization and kidnapping break it. |
| Maximum-likelihood data association | Each measurement can be matched independently. The best match is correct. | Measurements are coupled after marginalizing over the pose. A wrong match corrupts the estimate. |
| Validation gate | The threshold separates true matches from spurious measurements. | Without a gate, an unmatched measurement still updates the filter. |
| MCL | Enough particles cover the map at the start. | Too few particles lose the true pose. Chapter 12 names degeneracy and sample impoverishment. |

## Use in Our Project

The SO-101 arm has a fixed base. Joint encoders and forward kinematics give the end-effector pose.
So the arm has no localization problem, and MCL has no place in the pipeline.
What transfers: the estimated quantity changes from "robot pose in a map" to "object pose in the base frame".

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Robot localization (EKF localization, MCL) | Not used directly. `SO101PickCube` and `SO101PickCubeVision` read the pose from joint sensors. | Keep this chapter for a mobile base. Do the two `ch13` exercises for filter practice. |
| Pose tracking against global localization | Cube state on the real arm: a known start position against an unknown start position. | Judgment: use one Gaussian after the first detection. Use a detector for the first fix, not a filter. |
| Kidnapped robot problem | A person moves the cube during a real episode or a DAgger run (`imitation_learning/scripts/dagger_eval.py`). | Reset the cube estimate when detections fail the validation gate several times. |
| Map-aware transition model | The tabletop is the map. A cube cannot be below the table or outside the workspace. | Clip or reject cube estimates that violate the table plane. |
| Feature-based map with known landmarks | Overhead-camera extrinsic calibration with markers at known positions. `robots/so101/real/get_cameras.py` registers the wrist camera only. | Judgment: treat the overhead camera pose as the unknown and the markers as the map. |
| Measurement independence | Pixels of one image are not independent measurements of the cube. | Do not multiply likelihoods of correlated detections. Use one detection for each camera and frame. |
| Data association, Mahalanobis distance | Several cubes: `imitation_learning/so101_gym/assets/so100_multicube_ee.xml`. | Match each detection to a cube track with $`d_t^{ij}`$. Do not use the pixel distance alone. |
| Validation gate | False detections of the cube from the overhead camera. | Reject detections with a distance above a $`\chi^2`$ threshold. See [slam](slam.md) for the threshold. |
| Unicycle model of the exercises | Not used directly. `robot_control_mdps` covers arm control. | Use it only as the test system of the exercises. |
| Active localization | Not used directly. | Judgment: the wrist camera can move to a better view. A learned policy can discover this without a filter. |

Second explanation: Freiburg lectures 06, 07 and 09 (motion models, sensor models, MCL) in [web_sources](../web_sources.md).
Fixed-base context and the deploy path: [mujoco_playground](../mujoco_playground.md).

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `third_party/pora-exercises/ch13/exercises/ekf_localization.ipynb` (Problem 1) | Dynamics, measurement model, both Jacobians and the vectorized EKF localization update. | 1 |
| `third_party/pora-exercises/ch13/exercises/particle_filter_localization.ipynb` (Problem 2) | The particle filter update of Algorithm 4 on the same robot and landmarks. | 2 |

Do `ch12/exercises/kalman_filter.ipynb` first. The EKF exercise reuses its structure.

Self-check questions:

1. Which localization problems need a multimodal belief? Answer: global localization and the kidnapped robot problem.
2. How does the map enter the transition model? Answer: as a factor $`p(\boldsymbol{x}_t \mid \boldsymbol{m})`$ that suppresses physically implausible poses.
3. Why can the EKF process landmark measurements one by one? Answer: they are conditionally independent, and Gaussian likelihood terms multiply in any order.
4. What does the Mahalanobis distance compare? Answer: the measurement and its prediction, weighted by the innovation covariance $`S_t^j`$.
5. What does the index $`N+1`$ mean? Answer: the measurement matches no known landmark, and the EKF update excludes it.

## Further Reading

- Thrun et al. (2005), "Probabilistic Robotics": the canonical reference for probabilistic localization.
- Dellaert et al. (1999): the original Monte Carlo localization paper.
- Leonard and Durrant-Whyte (1991): EKF localization with geometric landmarks.
- Cadena et al. (2017): recent advances and the link between localization and SLAM.
- "SLAM Handbook. From Localization and Mapping to Spatial Intelligence": localization and mapping in one framework.
