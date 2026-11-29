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

Symbols: $`\boldsymbol{x}_t`$ latent state, $`\boldsymbol{z}_t^{(i)}`$ measurement of sensor $`i`$, $`m`$ sensors.

**Bayesian fusion.** Use it when the measurements are conditionally independent given the state.
The posterior is proportional to the prior times one likelihood for each sensor.

```math
\textcolor{#3078db}{p(\boldsymbol{x}_t \mid \mathcal{Z}_t)} \propto \textcolor{#c05192}{p(\boldsymbol{x}_t)}\prod_{i=1}^{m} \textcolor{#168874}{p(\boldsymbol{z}_t^{(i)} \mid \boldsymbol{x}_t)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{p(\boldsymbol{x}_t \mid \mathcal{Z}_t)} &\quad \textcolor{#3078db}{\textbf{posterior}\text{: state probability after the }m\text{ measurements }\mathcal{Z}_t}
\\ \textcolor{#c05192}{p(\boldsymbol{x}_t)} &\quad \textcolor{#c05192}{\textbf{prior}\text{: probability of }\boldsymbol{x}_t\text{ before the measurements}}
\\ \textcolor{#168874}{p(\boldsymbol{z}_t^{(i)} \mid \boldsymbol{x}_t)} &\quad \textcolor{#168874}{\textbf{likelihood of sensor }i\text{: how well }\boldsymbol{z}_t^{(i)}\text{ fits }\boldsymbol{x}_t}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/04_bayes_rule.py`](../../../interactive_math/foundations/04_bayes_rule.py).

**Two scalar sensors (Example 15.2.1).** The estimate is a precision-weighted average, and $`\sigma^2 \lt\min\{\sigma_1^2, \sigma_2^2\}`$.
Each sensor $`i`$ measures the same scalar $`x`$. Its measurement $`z_i`$ has noise variance $`\sigma_i^2`$.

```math
\textcolor{#3078db}{\mu} = \frac{\textcolor{#168874}{z_1\sigma_2^2 + z_2\sigma_1^2}}{\textcolor{#7d6cc4}{\sigma_1^2 + \sigma_2^2}}, \qquad \textcolor{#bd601c}{\sigma^2} = \frac{\sigma_1^2\sigma_2^2}{\sigma_1^2 + \sigma_2^2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{fused estimate}\text{: lies nearer the less noisy measurement}}
\\ \textcolor{#168874}{z_1\sigma_2^2 + z_2\sigma_1^2} &\quad \textcolor{#168874}{\textbf{weighted measurements}\text{: each one times the other sensor's variance}}
\\ \textcolor{#7d6cc4}{\sigma_1^2 + \sigma_2^2} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: makes the two weights sum to one}}
\\ \textcolor{#bd601c}{\sigma^2} &\quad \textcolor{#bd601c}{\textbf{fused variance}\text{: smaller than each sensor variance}}
\end{aligned}
```

A Gaussian prior acts as one more sensor that measures $`\mu_0`$. Precisions (inverse variances) add.
With a Gaussian prior $`x \sim\mathcal{N}(\mu_0, \sigma_0^2)`$:

```math
\textcolor{#bd601c}{\sigma_{\text{post}}^{-2}} = \sigma_0^{-2} + \sigma_1^{-2} + \sigma_2^{-2}, \qquad \textcolor{#3078db}{\mu_{\text{post}}} = \sigma_{\text{post}}^{2}\left(\textcolor{#3078db}{\frac{\mu_0}{\sigma_0^2}} + \textcolor{#168874}{\frac{z_1}{\sigma_1^2} + \frac{z_2}{\sigma_2^2}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\sigma_{\text{post}}^{-2}} &\quad \textcolor{#bd601c}{\textbf{posterior precision}\text{: the sum of all three precisions}}
\\ \textcolor{#3078db}{\mu_{\text{post}}} &\quad \textcolor{#3078db}{\textbf{posterior mean}\text{: precision-weighted average of prior and measurements}}
\\ \textcolor{#3078db}{\tfrac{\mu_0}{\sigma_0^2}} &\quad \textcolor{#3078db}{\textbf{prior term}\text{: the prior mean times its precision}}
\\ \textcolor{#168874}{\tfrac{z_1}{\sigma_1^2} + \tfrac{z_2}{\sigma_2^2}} &\quad \textcolor{#168874}{\textbf{measurement terms}\text{: each measurement times its precision}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../../interactive_math/robotics/06_kalman_1d.py).

**Stacked multi-sensor Kalman update.** Use it for centralized fusion on one platform.
Stack the measurements, the measurement matrices and the noise covariances of all $`m`$ sensors. One Kalman update then fuses them.

```math
\textcolor{#168874}{\boldsymbol{z}_t} = \begin{bmatrix} \boldsymbol{z}_t^{(1)} \\ \vdots \\ \boldsymbol{z}_t^{(m)} \end{bmatrix}, \qquad \textcolor{#7d6cc4}{C_t} = \begin{bmatrix} C_t^{(1)} \\ \vdots \\ C_t^{(m)} \end{bmatrix}, \qquad \textcolor{#bd601c}{R_t} = \operatorname{blkdiag}(R_t^{(1)}, \ldots, R_t^{(m)})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{stacked measurement}\text{: the measurements of all }m\text{ sensors}}
\\ \textcolor{#7d6cc4}{C_t} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: maps the state to all measurements}}
\\ \textcolor{#bd601c}{R_t} &\quad \textcolor{#bd601c}{\textbf{noise covariance}\text{: one block for each sensor, no cross terms}}
\end{aligned}
```

The innovation is the part of the measurement that the prediction does not explain. The gain sets how far the update follows it.

```math
\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} = \textcolor{#168874}{\boldsymbol{z}_t} - C_t\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t}, \qquad \textcolor{#bd601c}{S_t} = C_t\bar{\Sigma}_tC_t^{\top} + R_t, \qquad \textcolor{#c05192}{K_t} = \bar{\Sigma}_tC_t^{\top}\textcolor{#bd601c}{S_t^{-1}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: the measurement minus the predicted measurement}}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{stacked measurement}\text{: the measurements of all }m\text{ sensors}}
\\ \textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &\quad \textcolor{#3078db}{\textbf{predicted mean}\text{: the state estimate before the update}}
\\ \textcolor{#bd601c}{S_t} &\quad \textcolor{#bd601c}{\textbf{innovation covariance}\text{: spread of the predicted measurement plus }R_t}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how far the innovation moves the mean}}
\end{aligned}
```

The update moves the mean by the weighted innovation and shrinks the covariance.

```math
\boldsymbol{\mu}_t = \textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} + \textcolor{#c05192}{K_t}\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t}, \qquad \Sigma_t = (I - \textcolor{#c05192}{K_t}C_t)\textcolor{#bd601c}{\bar{\Sigma}_t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &\quad \textcolor{#3078db}{\textbf{predicted mean}\text{: the state estimate before the update}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how far the innovation moves the mean}}
\\ \textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: the measurement minus the predicted measurement}}
\\ \textcolor{#bd601c}{\bar{\Sigma}_t} &\quad \textcolor{#bd601c}{\textbf{predicted covariance}\text{: the factor }I - K_tC_t\text{ shrinks it}}
\end{aligned}
```

A sensor with a smaller covariance in $`R_t`$ gets more weight in the gain.

**Information form.** $`Y_t = \Sigma_t^{-1}`$, $`\mathbf{y}_t = Y_t\boldsymbol{\mu}_t`$. Fusion is a sum. Use it for decentralized and distributed fusion.

```math
\textcolor{#bd601c}{Y_t} = \Sigma_t^{-1}, \qquad \textcolor{#3078db}{\mathbf{y}_t} = Y_t\boldsymbol{\mu}_t
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{Y_t} &\quad \textcolor{#bd601c}{\textbf{information matrix}\text{: inverse covariance, large when the estimate is certain}}
\\ \textcolor{#3078db}{\mathbf{y}_t} &\quad \textcolor{#3078db}{\textbf{information vector}\text{: the mean, scaled by the information}}
\end{aligned}
```

Each independent sensor adds one increment. It depends only on the measurement matrix, the noise and the measurement of that sensor.

```math
\Delta Y^{(i)} = \textcolor{#7d6cc4}{C_t^{(i)\top}}\textcolor{#bd601c}{R_t^{(i)-1}}\textcolor{#7d6cc4}{C_t^{(i)}}, \qquad \Delta\mathbf{y}^{(i)} = \textcolor{#7d6cc4}{C_t^{(i)\top}}\textcolor{#bd601c}{R_t^{(i)-1}}\textcolor{#168874}{\boldsymbol{z}_t^{(i)}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{C_t^{(i)}} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix of sensor }i\text{: maps the state to its measurement}}
\\ \textcolor{#bd601c}{R_t^{(i)-1}} &\quad \textcolor{#bd601c}{\textbf{sensor precision}\text{: inverse noise covariance of sensor }i}
\\ \textcolor{#168874}{\boldsymbol{z}_t^{(i)}} &\quad \textcolor{#168874}{\textbf{measurement}\text{: what sensor }i\text{ reports}}
\end{aligned}
```

Fusion adds the increments to the prior information. The order of the sensors does not matter.

```math
Y^{+} = \textcolor{#bd601c}{Y^{-}} + \sum_i \textcolor{#bd601c}{\Delta Y^{(i)}}, \qquad \mathbf{y}^{+} = \textcolor{#3078db}{\mathbf{y}^{-}} + \sum_i \textcolor{#168874}{\Delta\mathbf{y}^{(i)}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{Y^{-}} &\quad \textcolor{#bd601c}{\textbf{prior information matrix}\text{: before the measurements}}
\\ \textcolor{#bd601c}{\Delta Y^{(i)}} &\quad \textcolor{#bd601c}{\textbf{information increment}\text{: what sensor }i\text{ adds}}
\\ \textcolor{#3078db}{\mathbf{y}^{-}} &\quad \textcolor{#3078db}{\textbf{prior information vector}\text{: before the measurements}}
\\ \textcolor{#168874}{\Delta\mathbf{y}^{(i)}} &\quad \textcolor{#168874}{\textbf{vector increment}\text{: the weighted measurement of sensor }i}
\end{aligned}
```

**Normalized Innovation Squared (NIS).** It follows a $`\chi^2`$ distribution under a correct model. Use it to gate outliers and to detect faults.
The NIS measures the squared size of the innovation, relative to its covariance $`S_t`$.

```math
\text{NIS} = \textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t^{\top}}\textcolor{#bd601c}{S_t^{-1}}\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: the measurement minus the predicted measurement}}
\\ \textcolor{#bd601c}{S_t^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse innovation covariance}\text{: divides by the expected spread}}
\end{aligned}
```

Example gate: for $`d = 2`$, the 0.99 threshold is $`\chi_{2,0.99}^{2} \approx 9.21`$.

**Bias-aware fusion (state augmentation).** Use it when a sensor has a bias that looks like a state error.
Add the bias to the state. A slow random walk lets the filter learn the bias online.

```math
\textcolor{#3078db}{\boldsymbol{x}'} = \begin{bmatrix} \boldsymbol{x} \\ \textcolor{#3078db}{\boldsymbol{b}} \end{bmatrix}, \qquad \textcolor{#3078db}{\boldsymbol{b}_t} = \textcolor{#3078db}{\boldsymbol{b}_{t-1}} + \textcolor{#bd601c}{\boldsymbol{w}_t}, \qquad \textcolor{#bd601c}{\boldsymbol{w}_t} \sim \mathcal{N}(\boldsymbol{0}, \textcolor{#bd601c}{Q_b})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}'} &\quad \textcolor{#3078db}{\textbf{augmented state}\text{: the state with the bias appended}}
\\ \textcolor{#3078db}{\boldsymbol{b}} &\quad \textcolor{#3078db}{\textbf{sensor bias}\text{: the filter estimates it like the state}}
\\ \textcolor{#bd601c}{\boldsymbol{w}_t} &\quad \textcolor{#bd601c}{\textbf{random-walk step}\text{: a small random change of the bias}}
\\ \textcolor{#bd601c}{Q_b} &\quad \textcolor{#bd601c}{\textbf{drift covariance}\text{: sets how fast the bias can drift}}
\end{aligned}
```

The measurement $`\boldsymbol{z}_t = C\boldsymbol{x}_t + \boldsymbol{b}_t + \boldsymbol{\delta}_t`$ is linear in $`\boldsymbol{x}'`$ with the measurement matrix $`[C\ \ I]`$.

```math
\textcolor{#168874}{\boldsymbol{z}_t} = \textcolor{#7d6cc4}{C}\boldsymbol{x}_t + \textcolor{#3078db}{\boldsymbol{b}_t} + \textcolor{#bd601c}{\boldsymbol{\delta}_t}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: what the biased sensor reports}}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: maps the state to the measurement}}
\\ \textcolor{#3078db}{\boldsymbol{b}_t} &\quad \textcolor{#3078db}{\textbf{sensor bias}\text{: an offset on every measurement}}
\\ \textcolor{#bd601c}{\boldsymbol{\delta}_t} &\quad \textcolor{#bd601c}{\textbf{sensor noise}\text{: random error of each measurement}}
\end{aligned}
```

**Multi-sensor example (Example 15.2.2).** State $`[p, v, a]^{\top}`$. Lidar and GNSS measure $`p`$. The IMU measures $`a`$.
The model assumes constant acceleration over the sampling time $`T`$. Each row of $`C`$ belongs to one sensor.

```math
\textcolor{#7d6cc4}{A} = \begin{bmatrix} 1 & T & \tfrac{T^2}{2} \\ 0 & 1 & T \\ 0 & 0 & 1 \end{bmatrix}, \qquad \textcolor{#7d6cc4}{C} = \begin{bmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 0 & 0 & 1 \end{bmatrix}, \qquad \textcolor{#bd601c}{R_t} = \operatorname{diag}(\sigma_{\text{lidar}}^2, \sigma_{\text{gnss}}^2, \sigma_{\text{imu}}^2)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{transition matrix}\text{: constant-acceleration motion over one step }T}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: rows for lidar, GNSS and IMU}}
\\ \textcolor{#bd601c}{R_t} &\quad \textcolor{#bd601c}{\textbf{noise covariance}\text{: one variance for each sensor}}
\end{aligned}
```

**Covariance Intersection (CI).** Use it to fuse two estimates with unknown cross-covariance.
The estimates are $`(\boldsymbol{\mu}_1, \Sigma_1)`$ and $`(\boldsymbol{\mu}_2, \Sigma_2)`$. CI averages their inverse covariances with weights, so shared information does not count twice.

```math
\textcolor{#bd601c}{\Sigma_{\text{CI}}^{-1}} = \textcolor{#c05192}{\omega}\Sigma_1^{-1} + \textcolor{#c05192}{(1-\omega)}\Sigma_2^{-1}, \qquad \textcolor{#3078db}{\boldsymbol{\mu}_{\text{CI}}} = \Sigma_{\text{CI}}\left(\textcolor{#c05192}{\omega}\Sigma_1^{-1}\boldsymbol{\mu}_1 + \textcolor{#c05192}{(1-\omega)}\Sigma_2^{-1}\boldsymbol{\mu}_2\right)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\Sigma_{\text{CI}}^{-1}} &\quad \textcolor{#bd601c}{\textbf{fused information}\text{: inverse of the fused covariance}}
\\ \textcolor{#c05192}{\omega} &\quad \textcolor{#c05192}{\textbf{weight of estimate 1}\text{: chosen to shrink the fused covariance}}
\\ \textcolor{#c05192}{(1-\omega)} &\quad \textcolor{#c05192}{\textbf{weight of estimate 2}\text{: the two weights sum to one}}
\\ \textcolor{#3078db}{\boldsymbol{\mu}_{\text{CI}}} &\quad \textcolor{#3078db}{\textbf{fused mean}\text{: information-weighted mix of both means}}
\end{aligned}
```

Choose $`\omega \in [0, 1]`$ to minimize $`\operatorname{tr}(\Sigma_{\text{CI}})`$ or $`\log\det\Sigma_{\text{CI}}`$. CI is consistent for any true correlation.

**Miscalibration, linearized.** $`\boldsymbol{\eta}`$ is a small pose perturbation of the body-to-sensor transform $`T_B^S`$. $`J_T`$ is its sensitivity.
A small calibration error adds one linear term to the measurement.

```math
\textcolor{#168874}{\boldsymbol{z}} \approx h(\textcolor{#7d6cc4}{\bar{T}_B^S}\boldsymbol{x}) + \textcolor{#7d6cc4}{J_T}\textcolor{#bd601c}{\boldsymbol{\eta}} + \textcolor{#bd601c}{\boldsymbol{\delta}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\boldsymbol{z}} &\quad \textcolor{#168874}{\textbf{measurement}\text{: what the sensor reports}}
\\ \textcolor{#7d6cc4}{\bar{T}_B^S} &\quad \textcolor{#7d6cc4}{\textbf{nominal transform}\text{: the assumed body-to-sensor transform}}
\\ \textcolor{#7d6cc4}{J_T} &\quad \textcolor{#7d6cc4}{\textbf{sensitivity}\text{: how the measurement moves with }\boldsymbol{\eta}}
\\ \textcolor{#bd601c}{\boldsymbol{\eta}} &\quad \textcolor{#bd601c}{\textbf{pose error}\text{: small error of the body-to-sensor transform}}
\\ \textcolor{#bd601c}{\boldsymbol{\delta}} &\quad \textcolor{#bd601c}{\textbf{sensor noise}\text{: random error of each measurement}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/03_derivatives_jacobians.py`](../../../interactive_math/foundations/03_derivatives_jacobians.py).

Option 1: inflate the measurement covariance by $`J_T\Sigma_TJ_T^{\top}`$. Option 2: add the extrinsic to the state with a slow random walk.

**Timing rules.**

1. Apply each measurement at its measurement timestamp, not at its arrival time.
2. Subtract known fixed latencies, so that the stamp is the exposure time.
3. Keep a priority queue keyed by measurement time.
4. Predict to the earliest stamp.
5. Apply all measurements with that stamp.

**Out-of-sequence measurement with fixed-lag RTS smoothing.** Use it when a packet arrives $`\ell`$ steps late, $`0 \leq \ell \leq L`$.

1. Keep a buffer of estimates $`\{\boldsymbol{\mu}_{j\vert j}, \Sigma_{j\vert j}\}_{j=k-L}^{k}`$ and the dynamics $`(A, Q)`$.
2. Run an RTS backward pass from $`k`$ to $`k-\ell`$.
3. Insert the update at $`k-\ell`$ with $`\boldsymbol{\mu}_{k-\ell\vert k}`$ as the prior.
4. Propagate forward to $`k`$ again and apply the later measurements again.
5. Commit the corrected states.

**Fault response.** Inflate $`R`$ of a sensor from its recent NIS. For a bias or scale error, augment the state.

**Joseph stabilized form.** It keeps the covariance positive semidefinite in finite precision.
For the optimal gain, it equals the short form $`\Sigma_t = (I - K_tC_t)\bar{\Sigma}_t`$. Both of its terms are positive semidefinite, so their sum is too.

```math
\Sigma_t = (I - \textcolor{#c05192}{K_t}\textcolor{#7d6cc4}{C_t})\textcolor{#bd601c}{\bar{\Sigma}_t}(I - \textcolor{#c05192}{K_t}\textcolor{#7d6cc4}{C_t})^{\top} + \textcolor{#c05192}{K_t}\textcolor{#bd601c}{R}\textcolor{#c05192}{K_t^{\top}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: also carries sensor noise into the covariance}}
\\ \textcolor{#7d6cc4}{C_t} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: maps the state to the measurement}}
\\ \textcolor{#bd601c}{\bar{\Sigma}_t} &\quad \textcolor{#bd601c}{\textbf{predicted covariance}\text{: uncertainty before the update}}
\\ \textcolor{#bd601c}{R} &\quad \textcolor{#bd601c}{\textbf{noise covariance}\text{: the measurement noise of the sensor}}
\end{aligned}
```

**Track-to-track fusion with a common prior.** Each node sends its increment. The fusion node adds them.
If the measurements of the nodes are independent, the result equals central fusion.

```math
\textcolor{#bd601c}{\Delta Y} \equiv Y^{+} - \textcolor{#bd601c}{Y^{-}}, \qquad \textcolor{#168874}{\Delta\mathbf{y}} \equiv \mathbf{y}^{+} - \textcolor{#3078db}{\mathbf{y}^{-}}, \qquad (Y, \mathbf{y}) \leftarrow (\textcolor{#bd601c}{Y^{-}}, \textcolor{#3078db}{\mathbf{y}^{-}}) + \sum_i (\textcolor{#bd601c}{\Delta Y^{(i)}}, \textcolor{#168874}{\Delta\mathbf{y}^{(i)}})
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\Delta Y} &\quad \textcolor{#bd601c}{\textbf{information increment}\text{: local posterior minus the common prior}}
\\ \textcolor{#bd601c}{Y^{-}} &\quad \textcolor{#bd601c}{\textbf{common prior matrix}\text{: the same on every node}}
\\ \textcolor{#168874}{\Delta\mathbf{y}} &\quad \textcolor{#168874}{\textbf{vector increment}\text{: what the local measurements add}}
\\ \textcolor{#3078db}{\mathbf{y}^{-}} &\quad \textcolor{#3078db}{\textbf{common prior vector}\text{: the same on every node}}
\end{aligned}
```

**Consensus information filtering (Algorithm 1).** Node $`i`$ runs these steps. $`n`$ nodes, $`r`$ rounds, mixing weights $`w_{ij}`$ with $`\sum_j w_{ij} = 1`$.

1. Initialize: $`\widetilde{\Delta Y}_i \leftarrow \Delta Y_i`$ and $`\widetilde{\Delta\mathbf{y}}_i \leftarrow \Delta\mathbf{y}_i`$.
2. For each round, average over the neighbors: $`\widetilde{\Delta Y}_i \leftarrow \sum_j w_{ij}\widetilde{\Delta Y}_j`$ and $`\widetilde{\Delta\mathbf{y}}_i \leftarrow \sum_j w_{ij}\widetilde{\Delta\mathbf{y}}_j`$.
3. Recover the posterior: $`Y_i^{+} \leftarrow Y^{-} + n\,\widetilde{\Delta Y}_i`$ and $`\mathbf{y}_i^{+} \leftarrow \mathbf{y}^{-} + n\,\widetilde{\Delta\mathbf{y}}_i`$.

**Constant-velocity tracking model.** State $`[x, y, \dot{x}, \dot{y}]^{\top}`$ with white-acceleration noise of intensity $`q`$. Start with this model.
The model predicts each track over the time step $`\Delta t`$. Random acceleration makes its uncertainty grow.

```math
\textcolor{#7d6cc4}{F(\Delta t)} = \begin{bmatrix} 1 & 0 & \Delta t & 0 \\ 0 & 1 & 0 & \Delta t \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \end{bmatrix}, \qquad \textcolor{#bd601c}{Q(q, \Delta t)} = \textcolor{#bd601c}{q}\begin{bmatrix} \textcolor{#bd601c}{\tfrac{\Delta t^3}{3}} & 0 & \tfrac{\Delta t^2}{2} & 0 \\ 0 & \textcolor{#bd601c}{\tfrac{\Delta t^3}{3}} & 0 & \tfrac{\Delta t^2}{2} \\ \tfrac{\Delta t^2}{2} & 0 & \Delta t & 0 \\ 0 & \tfrac{\Delta t^2}{2} & 0 & \Delta t \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{F(\Delta t)} &\quad \textcolor{#7d6cc4}{\textbf{transition matrix}\text{: adds velocity times }\Delta t\text{ to the position}}
\\ \textcolor{#bd601c}{Q(q, \Delta t)} &\quad \textcolor{#bd601c}{\textbf{process noise covariance}\text{: uncertainty that one step adds}}
\\ \textcolor{#bd601c}{q} &\quad \textcolor{#bd601c}{\textbf{noise intensity}\text{: strength of the random acceleration}}
\\ \textcolor{#bd601c}{\tfrac{\Delta t^3}{3}} &\quad \textcolor{#bd601c}{\textbf{position term}\text{: grows with the cube of }\Delta t}
\end{aligned}
```

**Gate.** A detection $`\boldsymbol{z}`$ is compatible with a track if $`m^2`$ is below a $`\chi_d^2`$ threshold.
$`m^2`$ is the squared Mahalanobis distance between the detection and the predicted measurement.

```math
m^2(\boldsymbol{z}) = (\textcolor{#168874}{\boldsymbol{z}} - \textcolor{#3078db}{\bar{\boldsymbol{z}}})^{\top}\textcolor{#bd601c}{S^{-1}}(\textcolor{#168874}{\boldsymbol{z}} - \textcolor{#3078db}{\bar{\boldsymbol{z}}})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\boldsymbol{z}} &\quad \textcolor{#168874}{\textbf{detection}\text{: a candidate measurement for the track}}
\\ \textcolor{#3078db}{\bar{\boldsymbol{z}}} &\quad \textcolor{#3078db}{\textbf{predicted measurement}\text{: where the track expects the detection}}
\\ \textcolor{#bd601c}{S^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse innovation covariance}\text{: scales the gap by the expected spread}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../../interactive_math/foundations/05_gaussians.py).

**Global Nearest Neighbor (Algorithm 2).** Use it in clear scenes.

1. For each track, compute $`\hat{\boldsymbol{z}}_i`$ and $`S_i`$. Gate the detections by $`m^2 \leq \tau`$.
2. Build the cost $`C_{ij} = m_{ij}^2`$ for gated pairs, and a large cost otherwise.
3. Solve the assignment with the Hungarian algorithm.
4. Update matched tracks with a KF or EKF.
5. For an unmatched track, increase its uncertainty and decrease its survival score.
6. For an unmatched detection, run the initiation logic (M hits in the last N frames).

**JPDA moment matching.** Use it when several associations are plausible. $`\beta_{ij}`$ are association probabilities; $`j = 0`$ is a missed detection.
It replaces the mixture of candidate posteriors with one Gaussian. That Gaussian has the same mean and covariance.

```math
\boldsymbol{\mu}^{+} = \sum_{j=0}^{M}\textcolor{#c05192}{\beta_{ij}}\textcolor{#3078db}{\boldsymbol{\mu}_j^{+}}, \qquad \Sigma^{+} = \sum_{j=0}^{M}\textcolor{#c05192}{\beta_{ij}}\left[\textcolor{#bd601c}{\Sigma_j^{+}} + \textcolor{#bd601c}{(\boldsymbol{\mu}_j^{+} - \boldsymbol{\mu}^{+})(\boldsymbol{\mu}_j^{+} - \boldsymbol{\mu}^{+})^{\top}}\right]
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\beta_{ij}} &\quad \textcolor{#c05192}{\textbf{association probability}\text{: chance that detection }j\text{ belongs to track }i}
\\ \textcolor{#3078db}{\boldsymbol{\mu}_j^{+}} &\quad \textcolor{#3078db}{\textbf{candidate mean}\text{: the posterior mean if association }j\text{ is right}}
\\ \textcolor{#bd601c}{\Sigma_j^{+}} &\quad \textcolor{#bd601c}{\textbf{candidate covariance}\text{: the posterior covariance if association }j\text{ is right}}
\\ \textcolor{#bd601c}{(\boldsymbol{\mu}_j^{+} - \boldsymbol{\mu}^{+})(\boldsymbol{\mu}_j^{+} - \boldsymbol{\mu}^{+})^{\top}} &\quad \textcolor{#bd601c}{\textbf{spread of the means}\text{: disagreeing candidates widen the covariance}}
\end{aligned}
```

**Motion plus appearance cost.** $`\phi_j`$ is a detection embedding. $`\psi_i`$ is the appearance model of a track.
The cost scores how badly detection $`j`$ fits track $`i`$. Appearance reduces identity switches during occlusions.

```math
C_{ij} = \textcolor{#c05192}{\lambda_m}\,\textcolor{#bd601c}{d_{\text{Mahalanobis}}^{2}(\boldsymbol{z}_j, \hat{\boldsymbol{z}}_i)} + \textcolor{#c05192}{\lambda_a}\left(\textcolor{#bd601c}{1 - \operatorname{cosSim}(\phi_j, \psi_i)}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda_m} &\quad \textcolor{#c05192}{\textbf{motion weight}\text{: how much the motion gap counts}}
\\ \textcolor{#bd601c}{d_{\text{Mahalanobis}}^{2}(\boldsymbol{z}_j, \hat{\boldsymbol{z}}_i)} &\quad \textcolor{#bd601c}{\textbf{motion gap}\text{: the gate distance }m^2\text{ to the prediction}}
\\ \textcolor{#c05192}{\lambda_a} &\quad \textcolor{#c05192}{\textbf{appearance weight}\text{: how much the appearance gap counts}}
\\ \textcolor{#bd601c}{1 - \operatorname{cosSim}(\phi_j, \psi_i)} &\quad \textcolor{#bd601c}{\textbf{appearance gap}\text{: zero when the embeddings point the same way}}
\end{aligned}
```

**Tracking metric.** FN missed detections, FP false positives, IDSW identity switches, GT ground-truth objects.
MOTA counts all errors relative to the number of ground-truth objects. A perfect tracker scores 1.

```math
\text{MOTA} = 1 - \frac{\textcolor{#bd601c}{\text{FN}} + \textcolor{#bd601c}{\text{FP}} + \textcolor{#bd601c}{\text{IDSW}}}{\textcolor{#7d6cc4}{\text{GT}}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\text{FN}} &\quad \textcolor{#bd601c}{\textbf{missed detections}\text{: objects that no track matches}}
\\ \textcolor{#bd601c}{\text{FP}} &\quad \textcolor{#bd601c}{\textbf{false positives}\text{: tracks that match no real object}}
\\ \textcolor{#bd601c}{\text{IDSW}} &\quad \textcolor{#bd601c}{\textbf{identity switches}\text{: the track label of an object changes}}
\\ \textcolor{#7d6cc4}{\text{GT}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: the number of ground-truth objects}}
\end{aligned}
```

IDF1 and HOTA weight identity preservation more than MOTA.

**Feature-to-filter adaptor (Algorithm 3).** Use it to feed a learned detection $`(\hat{\boldsymbol{p}}, \Sigma_{\text{net}}, s)`$ into a filter.

1. Discard the detection if $`s \lt s_{\min}`$.
2. Set $`\boldsymbol{z} \leftarrow \hat{\boldsymbol{p}}`$ and $`R \leftarrow \operatorname{calib}(\Sigma_{\text{net}})`$.
3. Compute the innovation and the NIS.
4. If NIS $`\leq \chi_{d,\alpha}^{2}`$, update the track with a KF or EKF.
5. If not, reject the detection or decrease its weight.
6. Log the NIS for calibration monitoring.

Fit $`\operatorname{calib}`$ offline so that the NIS matches the $`\chi^2`$ quantiles on held-out data.

**Camera pixel to BEV cell.** Pixel $`(u, v)`$ with estimated depth $`\hat{d}`$, intrinsics $`K`$, camera-to-ego transform $`T_{\text{cam}}^{\text{ego}}`$.
Back-projection lifts the pixel to a 3D point in the ego frame. The BEV grid then assigns the point to one cell.

```math
\textcolor{#3078db}{\boldsymbol{x}_{\text{ego}}} = \textcolor{#7d6cc4}{T_{\text{cam}}^{\text{ego}}}\,\textcolor{#3078db}{\hat{d}}\,\textcolor{#7d6cc4}{K^{-1}}\begin{bmatrix} u \\ v \\ 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_{\text{ego}}} &\quad \textcolor{#3078db}{\textbf{3D point}\text{: where the pixel lies in the ego frame}}
\\ \textcolor{#7d6cc4}{T_{\text{cam}}^{\text{ego}}} &\quad \textcolor{#7d6cc4}{\textbf{camera-to-ego transform}\text{: moves the point into the ego frame}}
\\ \textcolor{#3078db}{\hat{d}} &\quad \textcolor{#3078db}{\textbf{estimated depth}\text{: scales the ray to the point}}
\\ \textcolor{#7d6cc4}{K^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{inverse intrinsics}\text{: turns the pixel into a viewing ray}}
\end{aligned}
```

**Uncertainty tools.** Temperature scaling for classification, an affine variance map for regression, deep ensembles, evidential models.
Conformal prediction gives sets with coverage $`1 - \alpha`$: accept a prediction only if its score is $`\leq q_{1-\alpha}`$.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Bayesian fusion (product of likelihoods) | Measurements are conditionally independent given the state. | Shared timing, mounting or processing correlates the streams. The posterior becomes overconfident. |
| Stacked Kalman update | Linear models, Gaussian noise, block-diagonal $`R_t`$, measurements at one time. | An unmodeled bias pulls the estimate. A wrong stamp shifts the update in time. |
| Bias augmentation | The bias is a slow random walk and is observable from the other sensors. | Problem 2 asks this question: an IMU alone cannot give a good position estimate. |
| Naive fusion of two estimates | The two estimates are independent. | Shared process noise or shared measurements cause double counting. NIS and NEES fail the $`\chi^2`$ check. |
| Covariance Intersection | No knowledge of the cross-covariance. | It is conservative. It gives up some optimality. |
| Spatial registration | Intrinsics and extrinsics are correct and stay correct. | Temperature, wear and firmware change them. A filter that becomes overconfident is a symptom. |
| Early fusion | Tight calibration and time alignment. | A milliradian of yaw error becomes a meter of error at long range. |
| Time handling | The stamp is the true measurement time. | A packet stamped 1.000 s and applied at 1.030 s biases the estimate and the covariance. |
| Fixed-lag smoothing | The lag $`L`$ exceeds the delay jitter. | A packet outside the window must be discarded or applied with inflated covariance. |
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
| Spatial registration, extrinsic uncertainty | Wrist-camera pose from forward kinematics. Overhead-camera pose from a calibration. | Inflate $`R`$ of a camera detection by $`J_T\Sigma_TJ_T^{\top}`$. Or randomize the camera pose in simulation, as `task.py` does. |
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
| Problem 1, Variance Reduction (by hand, no notebook) | Derive the precision-weighted mean and prove $`\sigma^2 \lt\min\{\sigma_1^2, \sigma_2^2\}`$. | 1 |
| `third_party/pora-exercises/ch15/exercises/kalman_sensor_fusion.ipynb` (Problem 2) | Kalman fusion for a 1D car with three sensor sets: IMU, IMU and lidar, all three. Then a GNSS bias state. | 2 |
| `third_party/pora-exercises/ch15/exercises/utils.py` | Helper code that the notebook imports. | Read with 2 |

Do `ch12/exercises/kalman_filter.ipynb` first. Problem 2 reuses the same update function.

Self-check questions:

1. Which three patterns motivate fusion? Answer: complementarity, redundancy and cooperation.
2. Why is the fused variance of two sensors smaller than each single variance? Answer: precisions add, so $`\sigma^2 = \sigma_1^2\sigma_2^2 / (\sigma_1^2 + \sigma_2^2)`$.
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
