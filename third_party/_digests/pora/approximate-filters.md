# Approximate Filters for State Estimation

Source: <https://porabook.com/book/approximate-filters/>. Book part: Part III, Robot Localization and Mapping, Chapter 12.
Notebook folder: `third_party/pora-exercises/ch12`.

## Core Idea

The exact Bayes filter is intractable for continuous or large state spaces.
Each practical filter approximates the belief. Two families exist.
A parametric filter keeps one Gaussian: a mean and a covariance (Kalman filter, EKF, UKF).
A non-parametric filter keeps grid masses or samples (histogram filter, particle filter).
Parametric filters are cheap and unimodal. Non-parametric filters are flexible and cost more.
Mental model: choose the belief representation first. The predict-correct cycle stays the same.

## Chapter Map

```mermaid
flowchart TD
    BF[Chapter 11: Bayes filter] --> G[12.1 Gaussian: affine, sum, product]
    G --> KF[12.2 Kalman filter: linear models, Gaussian noise]
    KF --> EKF[12.3.1 EKF: linearize f and h]
    KF --> UKF[12.3.2 UKF: sigma points, unscented transform]
    BF --> NP[12.4 Non-parametric filters]
    NP --> HF[12.4.1 Histogram filter: bins]
    NP --> PF[12.4.2 Particle filter: samples and resampling]
    EKF --> DG[12.5 Decision guide]
    UKF --> DG
    HF --> DG
    PF --> DG
```

| Section | What it establishes |
|---|---|
| 12.1 The Gaussian Distribution | Three closure properties: affine transformation, sum, product. They make recursive filtering tractable. |
| 12.2 Kalman Filter | The exact Bayes filter for linear models with Gaussian noise. It is optimal in the mean-squared-error sense. |
| 12.2.2 Derivation | The algorithm follows from the Gaussian properties and the matrix inversion lemma. |
| 12.3.1 Extended Kalman Filter | First-order Taylor expansion of $`f`$ and $`h`$ around the mean. |
| 12.3.2 Unscented Kalman Filter | $`2n+1`$ sigma points go through the true nonlinear functions. No Jacobians. |
| 12.4.1 Histogram Filter | The discrete Bayes filter on a grid over a continuous state space. |
| 12.4.2 Particle Filter | Samples represent the belief. Resampling prevents particle degeneracy. |
| 12.5 Summary | Table 12.1 and a four-rule decision guide. |

## Key Results

Symbols: $`\boldsymbol{\mu}_t, \Sigma_t`$ are the belief mean and covariance. A bar marks the predicted value.
$`Q_t`$ is the process noise covariance. $`R_t`$ is the measurement noise covariance.

**Multivariate Gaussian.** Use it as the belief of each parametric filter. It gives the probability density at each state.
Points of equal density lie on ellipsoids around the mean.

```math
p(\boldsymbol{x}) = \textcolor{#7d6cc4}{\frac{1}{\sqrt{\det(2\pi\Sigma)}}} \exp\left(-\frac{1}{2}(\boldsymbol{x}-\textcolor{#3078db}{\boldsymbol{\mu}})^{\top}\textcolor{#bd601c}{\Sigma^{-1}}(\boldsymbol{x}-\textcolor{#3078db}{\boldsymbol{\mu}})\right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{1}{\sqrt{\det(2\pi\Sigma)}}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: keeps the total probability at 1}}
\\ \textcolor{#3078db}{\boldsymbol{\mu}} &\quad \textcolor{#3078db}{\textbf{mean}\text{: where the density is highest}}
\\ \textcolor{#bd601c}{\Sigma^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse covariance}\text{: sets the size and axes of the ellipsoids}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../../interactive_math/foundations/05_gaussians.py).

**Affine transformation.** An affine map turns a Gaussian into a Gaussian. The prediction step of the Kalman filter uses this.
If $`\boldsymbol{X} \sim\mathcal{N}(\boldsymbol{\mu}, \Sigma)`$ and $`\boldsymbol{Y} = A\boldsymbol{X} + b`$, then:

```math
\boldsymbol{Y} \sim \mathcal{N}(\textcolor{#3078db}{A\boldsymbol{\mu} + b},\ \textcolor{#bd601c}{A\Sigma A^{\top}})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{A\boldsymbol{\mu} + b} &\quad \textcolor{#3078db}{\textbf{new mean}\text{: the map applied to the old mean}}
\\ \textcolor{#bd601c}{A\Sigma A^{\top}} &\quad \textcolor{#bd601c}{\textbf{new covariance}\text{: }A\text{ stretches, shears or turns the spread}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../../interactive_math/foundations/05_gaussians.py).

**Sum of independent Gaussians.** It models additive noise. The means add, and the covariances add.

```math
\boldsymbol{X}_1 + \boldsymbol{X}_2 \sim \mathcal{N}(\textcolor{#3078db}{\boldsymbol{\mu}_1 + \boldsymbol{\mu}_2},\ \textcolor{#bd601c}{\Sigma_1 + \Sigma_2})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{\mu}_1 + \boldsymbol{\mu}_2} &\quad \textcolor{#3078db}{\textbf{sum of the means}\text{: zero-mean noise does not shift it}}
\\ \textcolor{#bd601c}{\Sigma_1 + \Sigma_2} &\quad \textcolor{#bd601c}{\textbf{sum of the covariances}\text{: independent noise can only add spread}}
\end{aligned}
```

**Product of two Gaussian densities.** It is the measurement update: prior times likelihood.
The inverse covariances add, so the result has a smaller covariance than each factor.

```math
\textcolor{#bd601c}{\Sigma} = \left(\textcolor{#bd601c}{\Sigma_1^{-1} + \Sigma_2^{-1}}\right)^{-1}, \qquad \textcolor{#3078db}{\boldsymbol{\mu}} = \Sigma\left(\textcolor{#3078db}{\Sigma_1^{-1}\boldsymbol{\mu}_1 + \Sigma_2^{-1}\boldsymbol{\mu}_2}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\Sigma} &\quad \textcolor{#bd601c}{\textbf{product covariance}\text{: smaller than each input covariance}}
\\ \textcolor{#bd601c}{\Sigma_1^{-1} + \Sigma_2^{-1}} &\quad \textcolor{#bd601c}{\textbf{sum of precisions}\text{: each factor adds its own precision}}
\\ \textcolor{#3078db}{\boldsymbol{\mu}} &\quad \textcolor{#3078db}{\textbf{product mean}\text{: precision-weighted average of the two means}}
\\ \textcolor{#3078db}{\Sigma_1^{-1}\boldsymbol{\mu}_1 + \Sigma_2^{-1}\boldsymbol{\mu}_2} &\quad \textcolor{#3078db}{\textbf{weighted means}\text{: each mean times its inverse covariance}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../../interactive_math/robotics/06_kalman_1d.py).

**Linear-Gaussian model.** Motion and sensing are linear, with additive Gaussian noise. The Kalman filter is exact for this model.
$`\boldsymbol{\epsilon}_t \sim\mathcal{N}(\boldsymbol{0}, Q_t)`$, $`\boldsymbol{\delta}_t \sim\mathcal{N}(\boldsymbol{0}, R_t)`$, initial belief $`\mathcal{N}(\boldsymbol{\mu}_0, \Sigma_0)`$.

```math
\boldsymbol{x}_t = \textcolor{#7d6cc4}{A_t}\boldsymbol{x}_{t-1} + B_t\boldsymbol{u}_t + \textcolor{#bd601c}{\boldsymbol{\epsilon}_t}, \qquad \textcolor{#168874}{\boldsymbol{z}_t} = \textcolor{#7d6cc4}{C_t}\boldsymbol{x}_t + \textcolor{#bd601c}{\boldsymbol{\delta}_t}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A_t} &\quad \textcolor{#7d6cc4}{\textbf{transition matrix}\text{: moves the previous state one step ahead}}
\\ \textcolor{#bd601c}{\boldsymbol{\epsilon}_t} &\quad \textcolor{#bd601c}{\textbf{process noise}\text{: random motion error with covariance }Q_t}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: what the sensor reports at step }t}
\\ \textcolor{#7d6cc4}{C_t} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: maps the state to the measurement}}
\\ \textcolor{#bd601c}{\boldsymbol{\delta}_t} &\quad \textcolor{#bd601c}{\textbf{measurement noise}\text{: sensor error with covariance }R_t}
\end{aligned}
```

Constant-velocity example with state $`[p_t, v_t]^{\top}`$ and a position sensor.
A filter on this model estimates the velocity from position readings alone:

```math
\textcolor{#7d6cc4}{A_t} = \begin{bmatrix} 1 & \Delta t \\ 0 & 1 \end{bmatrix}, \qquad \textcolor{#7d6cc4}{B_t} = \begin{bmatrix} \tfrac{1}{2}\Delta t^2 \\ \Delta t \end{bmatrix}, \qquad \textcolor{#7d6cc4}{C_t} = \begin{bmatrix} 1 & 0 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A_t} &\quad \textcolor{#7d6cc4}{\textbf{transition matrix}\text{: position grows by velocity times }\Delta t}
\\ \textcolor{#7d6cc4}{B_t} &\quad \textcolor{#7d6cc4}{\textbf{control matrix}\text{: the control acts as an acceleration}}
\\ \textcolor{#7d6cc4}{C_t} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: the sensor reads the position only}}
\end{aligned}
```

**Kalman filter (Algorithm 1).** Use it when the models are linear and the noise is Gaussian.

1. Predict the mean: $`\bar{\boldsymbol{\mu}}_t \leftarrow A_t\boldsymbol{\mu}_{t-1} + B_t\boldsymbol{u}_t`$.
2. Predict the covariance: $`\bar{\Sigma}_t \leftarrow A_t\Sigma_{t-1}A_t^{\top} + Q_t`$.
3. Compute the innovation: $`\tilde{\boldsymbol{z}}_t \leftarrow \boldsymbol{z}_t - C_t\bar{\boldsymbol{\mu}}_t`$.
4. Compute the innovation covariance: $`S_t \leftarrow C_t\bar{\Sigma}_tC_t^{\top} + R_t`$.
5. Compute the Kalman gain: $`K_t \leftarrow \bar{\Sigma}_tC_t^{\top}S_t^{-1}`$.
6. Correct the mean: $`\boldsymbol{\mu}_t \leftarrow \bar{\boldsymbol{\mu}}_t + K_t\tilde{\boldsymbol{z}}_t`$.
7. Correct the covariance (Joseph form): $`\Sigma_t \leftarrow (I - K_tC_t)\bar{\Sigma}_t(I - K_tC_t)^{\top} + K_tR_tK_t^{\top}`$.

Large sensor noise gives a small gain: the filter trusts the prediction.
Large model uncertainty with a precise sensor gives a large gain: the filter trusts the measurement.
Steps 4 and 5 compute the gain from the two covariances.

```math
S_t \leftarrow C_t\textcolor{#bd601c}{\bar{\Sigma}_t}C_t^{\top} + \textcolor{#bd601c}{R_t}, \qquad \textcolor{#c05192}{K_t} \leftarrow \textcolor{#bd601c}{\bar{\Sigma}_t}C_t^{\top}\textcolor{#bd601c}{S_t^{-1}}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\bar{\Sigma}_t} &\quad \textcolor{#bd601c}{\textbf{predicted covariance}\text{: model uncertainty after the prediction}}
\\ \textcolor{#bd601c}{R_t} &\quad \textcolor{#bd601c}{\textbf{measurement noise covariance}\text{: large for a noisy sensor}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how far the innovation moves the mean}}
\\ \textcolor{#bd601c}{S_t^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse innovation covariance}\text{: a large }R_t\text{ makes it small}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../../interactive_math/robotics/06_kalman_1d.py).

**Derivation, equivalent forms.** The correction minimizes a quadratic cost $`J_t`$.
It trades the misfit to the measurement against the distance to the prediction.

```math
J_t = (\textcolor{#168874}{\boldsymbol{z}_t} - C_t\boldsymbol{x}_t)^{\top}\textcolor{#bd601c}{R_t^{-1}}(\textcolor{#168874}{\boldsymbol{z}_t} - C_t\boldsymbol{x}_t) + (\boldsymbol{x}_t - \textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t})^{\top}\textcolor{#bd601c}{\bar{\Sigma}_t^{-1}}(\boldsymbol{x}_t - \textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: the first term penalizes misfit to it}}
\\ \textcolor{#bd601c}{R_t^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse measurement noise}\text{: a precise sensor gives this term more weight}}
\\ \textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &\quad \textcolor{#3078db}{\textbf{predicted mean}\text{: the second term penalizes distance from it}}
\\ \textcolor{#bd601c}{\bar{\Sigma}_t^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse predicted covariance}\text{: a confident prediction gives this term more weight}}
\end{aligned}
```

The corrected covariance has two equivalent forms. The matrix inversion lemma links them.

```math
\textcolor{#bd601c}{\Sigma_t} = \left(\textcolor{#bd601c}{C_t^{\top}R_t^{-1}C_t} + \textcolor{#bd601c}{\bar{\Sigma}_t^{-1}}\right)^{-1} = \bar{\Sigma}_t - \textcolor{#c05192}{K_t}C_t\bar{\Sigma}_t
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\Sigma_t} &\quad \textcolor{#bd601c}{\textbf{corrected covariance}\text{: uncertainty after the measurement update}}
\\ \textcolor{#bd601c}{C_t^{\top}R_t^{-1}C_t} &\quad \textcolor{#bd601c}{\textbf{measurement information}\text{: the precision that the sensor adds}}
\\ \textcolor{#bd601c}{\bar{\Sigma}_t^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse predicted covariance}\text{: precision of the prediction}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: sets how much covariance the update removes}}
\end{aligned}
```

**Nonlinear model.** The EKF and the UKF use it. Nonlinear functions $`f`$ and $`h`$ replace the matrices of the linear model.

```math
\boldsymbol{x}_t = \textcolor{#7d6cc4}{f(\boldsymbol{x}_{t-1}, \boldsymbol{u}_t)} + \textcolor{#bd601c}{\boldsymbol{\epsilon}_t}, \qquad \textcolor{#168874}{\boldsymbol{z}_t} = \textcolor{#7d6cc4}{h(\boldsymbol{x}_t)} + \textcolor{#bd601c}{\boldsymbol{\delta}_t}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{f(\boldsymbol{x}_{t-1}, \boldsymbol{u}_t)} &\quad \textcolor{#7d6cc4}{\textbf{motion model}\text{: noise-free next state from state and control}}
\\ \textcolor{#bd601c}{\boldsymbol{\epsilon}_t} &\quad \textcolor{#bd601c}{\textbf{process noise}\text{: random motion error with covariance }Q_t}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: what the sensor reports at step }t}
\\ \textcolor{#7d6cc4}{h(\boldsymbol{x}_t)} &\quad \textcolor{#7d6cc4}{\textbf{measurement model}\text{: the noise-free measurement of the state}}
\\ \textcolor{#bd601c}{\boldsymbol{\delta}_t} &\quad \textcolor{#bd601c}{\textbf{measurement noise}\text{: sensor error with covariance }R_t}
\end{aligned}
```

**Extended Kalman filter (Algorithm 2).** Use it for mildly nonlinear models with easy Jacobians and a tight compute budget.

1. Linearize the dynamics at $`(\boldsymbol{\mu}_{t-1}, \boldsymbol{u}_t)`$: $`F_t \leftarrow \partial f/\partial\boldsymbol{x}`$, $`L_t \leftarrow \partial f/\partial\boldsymbol{\epsilon}`$.
2. Predict the mean: $`\bar{\boldsymbol{\mu}}_t \leftarrow f(\boldsymbol{\mu}_{t-1}, \boldsymbol{u}_t)`$.
3. Predict the covariance: $`\bar{\Sigma}_t \leftarrow F_t\Sigma_{t-1}F_t^{\top} + L_tQ_tL_t^{\top}`$.
4. Linearize the measurement at $`\bar{\boldsymbol{\mu}}_t`$: $`H_t \leftarrow \partial h/\partial\boldsymbol{x}`$.
5. Compute the innovation: $`\tilde{\boldsymbol{z}}_t \leftarrow \boldsymbol{z}_t - h(\bar{\boldsymbol{\mu}}_t)`$.
6. Compute $`S_t \leftarrow H_t\bar{\Sigma}_tH_t^{\top} + R_t`$ and $`K_t \leftarrow \bar{\Sigma}_tH_t^{\top}S_t^{-1}`$.
7. Correct the mean: $`\boldsymbol{\mu}_t \leftarrow \bar{\boldsymbol{\mu}}_t + K_t\tilde{\boldsymbol{z}}_t`$.
8. Correct the covariance: $`\Sigma_t \leftarrow (I - K_tH_t)\bar{\Sigma}_t(I - K_tH_t)^{\top} + K_tR_tK_t^{\top}`$.

With additive noise, $`L_t = I`$ and step 3 becomes $`F_t\Sigma_{t-1}F_t^{\top} + Q_t`$.

**Unscented transform.** For an $`n`$-dimensional Gaussian and a function $`g`$, build $`2n+1`$ sigma points.
The UKF pushes them through the nonlinear models and needs no Jacobians.
The vectors $`\boldsymbol{c}_i`$ are the columns of a matrix square root of $`(n+\lambda)\Sigma`$, for example a Cholesky factor.

```math
\mathcal{X}^{(0)} = \textcolor{#3078db}{\boldsymbol{\mu}}, \qquad \mathcal{X}^{(i)} = \textcolor{#3078db}{\boldsymbol{\mu}} + \textcolor{#bd601c}{\boldsymbol{c}_i}, \qquad \mathcal{X}^{(i+n)} = \textcolor{#3078db}{\boldsymbol{\mu}} - \textcolor{#bd601c}{\boldsymbol{c}_i}, \qquad i = 1, \ldots, n
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{\mu}} &\quad \textcolor{#3078db}{\textbf{mean}\text{: center of the symmetric point set}}
\\ \textcolor{#bd601c}{\boldsymbol{c}_i} &\quad \textcolor{#bd601c}{\textbf{spread step}\text{: column }i\text{ of a square root of }(n+\lambda)\Sigma}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/07_ekf_linearization.py`](../../../interactive_math/robotics/07_ekf_linearization.py).

The scalar $`\lambda`$ sets how far the sigma points spread from the mean.

```math
\textcolor{#c05192}{\lambda} = \textcolor{#c05192}{\alpha}^2(\textcolor{#7d6cc4}{n} + \textcolor{#c05192}{\kappa}) - \textcolor{#7d6cc4}{n}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{spread parameter}\text{: }n+\lambda\text{ scales the covariance before the root}}
\\ \textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{spread factor}\text{: small values keep the points near the mean}}
\\ \textcolor{#7d6cc4}{n} &\quad \textcolor{#7d6cc4}{\textbf{state dimension}\text{: number of state components}}
\\ \textcolor{#c05192}{\kappa} &\quad \textcolor{#c05192}{\textbf{second scaling parameter}\text{: adds to }n\text{ before the scaling by }\alpha^2}
\end{aligned}
```

Each sigma point gets one weight for the mean and one for the covariance.

```math
\textcolor{#c05192}{W_m^{(0)}} = \frac{\lambda}{n+\lambda}, \qquad W_c^{(0)} = \frac{\lambda}{n+\lambda} + \textcolor{#c05192}{(1 - \alpha^2 + \beta)}, \qquad W_m^{(i)} = W_c^{(i)} = \textcolor{#c05192}{\frac{1}{2(n+\lambda)}} \ \ (i > 0)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{W_m^{(0)}} &\quad \textcolor{#c05192}{\textbf{center mean weight}\text{: weight of the center point in the mean}}
\\ \textcolor{#c05192}{(1 - \alpha^2 + \beta)} &\quad \textcolor{#c05192}{\textbf{covariance correction}\text{: extra center weight for the covariance only}}
\\ \textcolor{#c05192}{\tfrac{1}{2(n+\lambda)}} &\quad \textcolor{#c05192}{\textbf{outer weight}\text{: equal for all }2n\text{ outer points}}
\end{aligned}
```

Each point goes through the nonlinear function $`g`$ itself. Weighted sums give the mean and the covariance of the result.

```math
\mathcal{Y}^{(i)} = \textcolor{#7d6cc4}{g}(\mathcal{X}^{(i)}), \qquad \textcolor{#3078db}{\bar{\boldsymbol{y}}} = \sum_i W_m^{(i)}\mathcal{Y}^{(i)}, \qquad \textcolor{#bd601c}{P_{yy}} = \sum_i W_c^{(i)}(\mathcal{Y}^{(i)} - \bar{\boldsymbol{y}})(\mathcal{Y}^{(i)} - \bar{\boldsymbol{y}})^{\top}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{nonlinear function}\text{: applied to each point, no Jacobian needed}}
\\ \textcolor{#3078db}{\bar{\boldsymbol{y}}} &\quad \textcolor{#3078db}{\textbf{transformed mean}\text{: weighted average of the moved points}}
\\ \textcolor{#bd601c}{P_{yy}} &\quad \textcolor{#bd601c}{\textbf{transformed covariance}\text{: weighted spread of the moved points}}
\end{aligned}
```

$`\alpha \in (0, 1]`$ sets the spread. $`\beta`$ holds prior knowledge of the distribution. $`\kappa`$ is a second scaling parameter.
For a Gaussian prior, the transform matches mean and covariance to at least second order. The EKF is first-order.

**Unscented Kalman filter (Algorithm 3, additive noise).** Use it for strong nonlinearity or unreliable Jacobians.

1. Build the sigma points and weights from $`(\boldsymbol{\mu}_{t-1}, \Sigma_{t-1})`$.
2. Propagate each point: $`\mathcal{Y}^{(i)} \leftarrow f(\mathcal{X}^{(i)}, \boldsymbol{u}_t)`$.
3. Compute $`\bar{\boldsymbol{\mu}}_t \leftarrow \sum_i W_m^{(i)}\mathcal{Y}^{(i)}`$ and $`P_{ff} \leftarrow \sum_i W_c^{(i)}(\mathcal{Y}^{(i)} - \bar{\boldsymbol{\mu}}_t)(\mathcal{Y}^{(i)} - \bar{\boldsymbol{\mu}}_t)^{\top}`$.
4. Add the process noise: $`\bar{\Sigma}_t \leftarrow P_{ff} + Q_t`$.
5. Predict each measurement: $`\mathcal{Z}^{(i)} \leftarrow h(\mathcal{Y}^{(i)})`$, then $`\bar{\mathbf{z}} \leftarrow \sum_i W_m^{(i)}\mathcal{Z}^{(i)}`$.
6. Compute $`P_{hh} \leftarrow \sum_i W_c^{(i)}(\mathcal{Z}^{(i)} - \bar{\mathbf{z}})(\mathcal{Z}^{(i)} - \bar{\mathbf{z}})^{\top}`$.
7. Compute $`P_{fh} \leftarrow \sum_i W_c^{(i)}(\mathcal{Y}^{(i)} - \bar{\boldsymbol{\mu}}_t)(\mathcal{Z}^{(i)} - \bar{\mathbf{z}})^{\top}`$.
8. Compute $`S_t \leftarrow P_{hh} + R_t`$ and $`K_t \leftarrow P_{fh}S_t^{-1}`$.
9. Correct: $`\boldsymbol{\mu}_t \leftarrow \bar{\boldsymbol{\mu}}_t + K_t(\boldsymbol{z}_t - \bar{\mathbf{z}})`$ and $`\Sigma_t \leftarrow \bar{\Sigma}_t - K_tS_tK_t^{\top}`$.

For non-additive noise, augment the state with the noise variables.

**Range-bearing measurement (Example 12.3.1).** A robot measures the range and the bearing to a known landmark.
The square root and the atan2 function make the model strongly nonlinear.
Pose $`[p_x, p_y, \theta]^{\top}`$, landmark $`\ell = [\ell_x, \ell_y]^{\top}`$.

```math
\textcolor{#7d6cc4}{h(\boldsymbol{x}_t)} = \begin{bmatrix} \textcolor{#168874}{\sqrt{(\ell_x - p_x)^2 + (\ell_y - p_y)^2}} \\ \textcolor{#168874}{\operatorname{atan2}(\ell_y - p_y,\ \ell_x - p_x) - \theta} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{h(\boldsymbol{x}_t)} &\quad \textcolor{#7d6cc4}{\textbf{measurement model}\text{: maps the pose to range and bearing}}
\\ \textcolor{#168874}{\sqrt{(\ell_x - p_x)^2 + (\ell_y - p_y)^2}} &\quad \textcolor{#168874}{\textbf{range}\text{: distance from the robot to the landmark}}
\\ \textcolor{#168874}{\operatorname{atan2}(\ell_y - p_y,\ \ell_x - p_x) - \theta} &\quad \textcolor{#168874}{\textbf{bearing}\text{: landmark direction relative to the robot heading}}
\end{aligned}
```

Wrap the bearing residual into $`(-\pi, \pi]`$. Use an angle mean for the sigma points.

**Histogram filter (Algorithm 4).** Use it for a low-dimensional state with a grid. The state space is $`\mathcal{X} = b_1 \cup \ldots \cup b_K`$.
Two binwise terms replace the continuous motion and measurement models.

```math
\textcolor{#7d6cc4}{T_{ki}^{(t)}} := p(\boldsymbol{x}_t \in b_k \mid \boldsymbol{x}_{t-1} \in b_i, \boldsymbol{u}_t), \qquad \textcolor{#168874}{L_k^{(t)}} := p(\boldsymbol{z}_t \mid \boldsymbol{x}_t \in b_k)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{T_{ki}^{(t)}} &\quad \textcolor{#7d6cc4}{\textbf{bin transition}\text{: probability to move from bin }i\text{ to }k}
\\ \textcolor{#168874}{L_k^{(t)}} &\quad \textcolor{#168874}{\textbf{bin likelihood}\text{: how well bin }k\text{ explains }\boldsymbol{z}_t}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/05_histogram_filter.py`](../../../interactive_math/robotics/05_histogram_filter.py).

The exact terms need integrals over the bins, and these are usually intractable.
With the bin mean $`\hat{\boldsymbol{x}}_k := \frac{1}{\lvert b_k \rvert}\int_{b_k}\boldsymbol{x}\,d\boldsymbol{x}`$, the chapter approximates both terms:

```math
p(b_{k,t} \mid b_{i,t-1}, \boldsymbol{u}_t) \approx \textcolor{#7d6cc4}{\eta}\,\textcolor{#7d6cc4}{\lvert b_k \rvert}\,\textcolor{#7d6cc4}{p(\hat{\boldsymbol{x}}_{k,t} \mid \hat{\boldsymbol{x}}_{i,t-1}, \boldsymbol{u}_t)}, \qquad p(\boldsymbol{z}_t \mid b_{k,t}) \approx \textcolor{#168874}{p(\boldsymbol{z}_t \mid \hat{\boldsymbol{x}}_{k,t})}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\eta} &\quad \textcolor{#7d6cc4}{\textbf{normalization constant}\text{: rescales the approximation to a valid probability}}
\\ \textcolor{#7d6cc4}{\lvert b_k \rvert} &\quad \textcolor{#7d6cc4}{\textbf{bin size}\text{: area or volume of bin }k}
\\ \textcolor{#7d6cc4}{p(\hat{\boldsymbol{x}}_{k,t} \mid \hat{\boldsymbol{x}}_{i,t-1}, \boldsymbol{u}_t)} &\quad \textcolor{#7d6cc4}{\textbf{motion model at the bin means}\text{: continuous motion density between the two bin means}}
\\ \textcolor{#168874}{p(\boldsymbol{z}_t \mid \hat{\boldsymbol{x}}_{k,t})} &\quad \textcolor{#168874}{\textbf{likelihood at the bin mean}\text{: replaces the average over bin }k}
\end{aligned}
```

1. For each $`k`$, predict: $`\bar{p}_{k,t} \leftarrow \sum_i p(b_{k,t} \mid b_{i,t-1}, \boldsymbol{u}_t)\,p_{i,t-1}`$.
2. For each $`k`$, correct: $`p_{k,t} \leftarrow p(\boldsymbol{z}_t \mid b_{k,t})\,\bar{p}_{k,t}`$.
3. Normalize: $`\eta \leftarrow (\sum_k p_{k,t})^{-1}`$, then $`p_{k,t} \leftarrow \eta\,p_{k,t}`$. Use log-weights for small probabilities.

A shift-invariant transition model makes step 1 a discrete convolution.

**Particle filter (Algorithm 5).** Use it for multimodal beliefs or severe non-Gaussian noise. The belief is $`\mathcal{P}_t := \{\boldsymbol{x}_t^{[1]}, \ldots, \boldsymbol{x}_t^{[K]}\}`$.

1. For each particle, sample $`\bar{\boldsymbol{x}}_t^{[k]} \sim p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t)`$.
2. For each particle, compute the weight $`w_t^{[k]} \leftarrow p(\boldsymbol{z}_t \mid \bar{\boldsymbol{x}}_t^{[k]})`$.
3. Draw $`K`$ indices $`i`$ with replacement, with probability $`\propto w_t^{[i]}`$.
4. Add each drawn $`\bar{\boldsymbol{x}}_t^{[i]}`$ to $`\mathcal{P}_t`$.

Steps 1 and 2 move each particle and weight it. Resampling then copies the particles with large weights.

```math
\textcolor{#3078db}{\bar{\boldsymbol{x}}_t^{[k]}} \sim \textcolor{#7d6cc4}{p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t)}, \qquad \textcolor{#c05192}{w_t^{[k]}} \leftarrow \textcolor{#168874}{p(\boldsymbol{z}_t \mid \bar{\boldsymbol{x}}_t^{[k]})}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{x}}_t^{[k]}} &\quad \textcolor{#3078db}{\textbf{predicted particle}\text{: one guess of the state after the motion}}
\\ \textcolor{#7d6cc4}{p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t)} &\quad \textcolor{#7d6cc4}{\textbf{motion model}\text{: moves the particle with control and noise}}
\\ \textcolor{#c05192}{w_t^{[k]}} &\quad \textcolor{#c05192}{\textbf{particle weight}\text{: large when the particle explains the measurement}}
\\ \textcolor{#168874}{p(\boldsymbol{z}_t \mid \bar{\boldsymbol{x}}_t^{[k]})} &\quad \textcolor{#168874}{\textbf{likelihood}\text{: how well the measurement fits the particle}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../../interactive_math/robotics/08_particle_filter.py).

**Decision guide (Section 12.5).**

| Situation | Filter |
|---|---|
| Mildly nonlinear models, belief near unimodal | EKF |
| Jacobians hard to compute, or significant nonlinearity | UKF (or square-root UKF) |
| Global or multimodal uncertainty, severe non-Gaussian noise | Particle filter |
| Low-dimensional state, map or grid available | Histogram filter |

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Kalman filter | Linear transition and measurement models, Gaussian noise, Gaussian initial belief. | Real robots and sensors are nonlinear. The belief is unimodal, so it cannot hold two hypotheses. |
| EKF | $`f`$ and $`h`$ are almost linear over the uncertainty region. The linearization point is near the true state. | Strong nonlinearity or large uncertainty gives a poor linearization. The filter becomes inconsistent or diverges. |
| EKF in practice | Good initialization and careful tuning of $`Q_t`$ and $`R_t`$. | Wrong noise covariances give a wrong gain. |
| UKF | A Gaussian prior. $`2n+1`$ evaluations of $`f`$ and $`h`$ for each step are affordable. | It is still unimodal. It costs more than the EKF for each step. |
| Angle states (EKF, UKF) | The code wraps angle residuals and uses an angle mean. | A raw residual jumps at the angle discontinuity. |
| Histogram filter | A low-dimensional state and a sufficient grid resolution. | The number of bins explodes. A planar pose at 1 m and 1 degree gives hundreds of thousands of bins. |
| Histogram filter boundaries | The boundary condition matches the physical system. | A wrong choice (reflecting, absorbing, wrap-around) moves probability mass to wrong bins. |
| Particle filter | Enough particles cover the high-probability regions. | Without resampling, a few particles hold all weight (particle degeneracy). |
| Particle filter with resampling | Resampling keeps the effective sample size almost constant. | Table 12.1 names sample impoverishment as the remaining pitfall. |

## Use in Our Project

The chapter examples are mobile robots with range sensors. For a fixed-base arm, three uses transfer.
They are: velocity from position-only encoders, object-pose estimation from noisy detections, and noise parameters for simulation.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Kalman filter, constant-velocity model | `third_party/mujoco_playground/mujoco_playground/robots/so101/real/device.py` computes joint velocity as a finite difference of position. | Log the real `joint_vel` signal. Judgment: if it is noisier than in simulation, add a 2-state filter for each joint. |
| Kalman filter with $`A = I`$, $`C = I`$ | Cube position from overhead-camera detections on the real arm. This is the model of `ch12/exercises/kalman_filter.ipynb`. | Reuse the exercise code for a static cube. It gives `ee_to_object` for a real deployment of `SO101PickCube`. |
| $`Q_t`$ and $`R_t`$ | Observation noise and bias terms in `pick_cube/so101/task.py`. `tasks/sysid/so101` fits joint dynamics. | Estimate $`R`$ from a static real arm. Compare it with the simulated noise ranges. |
| Kalman gain intuition | Tuning of any smoothing on real signals. | Set the gain from the two covariances. Do not choose a smoothing constant by hand. |
| EKF | Pixel measurements of the cube are a nonlinear function of its 3D position. | Use an EKF with the pinhole Jacobian if you filter in pixel space. Chapter 14 gives the projection model. |
| UKF | Not used directly. The arm models have cheap Jacobians. | Use it for orientation estimates if Jacobians become error-prone. |
| Joseph form | Any filter that you write for the deploy loop in `pick_cube/so101/deploy/run.py`. | Use the Joseph form. It keeps the covariance positive semidefinite. |
| Particle filter | Not used directly in RL or IL training. | Judgment: use it only if the cube pose belief is multimodal, for example with two similar cubes. |
| Histogram filter | Not used directly. | Use it for a 1D or 2D learning example only. |
| Unimodal belief limit | Judgment: ACT and SmolVLA model a distribution over action chunks. They avoid a one-mode average of actions. | Judgment: read multimodal demonstrations as the action-space version of this limit. Do not fit one Gaussian. |

Second explanation: Freiburg lectures 09 to 11 (particle filter, Kalman filter, EKF) in [web_sources](../web_sources.md).
Robot-side driver and system identification: [mujoco_playground](../mujoco_playground.md).

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `third_party/pora-exercises/ch12/exercises/kalman_filter.ipynb` (Problem 1, `YOUR CODE` blocks) | Define $`A`$ and $`C`$ for four static landmarks. Write the predict and update steps. | 1 |
| `third_party/pora-exercises/ch12/ekf_ukf_range_bearing.ipynb` (complete example) | EKF against UKF for a range-bearing sensor. Change the nonlinearity and the uncertainty. | 2 |

Self-check questions:

1. Which three Gaussian properties make the Kalman filter exact? Answer: closure under affine transformation, under sum, and under product of densities.
2. What happens to $`K_t`$ when the sensor noise is large? Answer: $`K_t`$ becomes small, and the filter relies on the prediction.
3. Where does the EKF linearize $`f`$ and $`h`$? Answer: $`f`$ at the previous mean $`\boldsymbol{\mu}_{t-1}`$, and $`h`$ at the predicted mean $`\bar{\boldsymbol{\mu}}_t`$.
4. How many sigma points does the UKF use, and how accurate is it? Answer: $`2n+1`$ points; second-order accurate in mean and covariance for a Gaussian prior.
5. Why does a particle filter resample? Answer: to remove low-weight particles and stop particle degeneracy.

## Further Reading

- Thrun et al. (2005), "Probabilistic Robotics": state estimation and filtering, with the full Kalman derivation.
- Maybeck (1982): Kalman filtering theory in detail.
- Julier and Uhlmann (1997): the original unscented Kalman filter paper.
- Dellaert et al. (1999): non-parametric filters for robot localization.
- "SLAM Handbook. From Localization and Mapping to Spatial Intelligence": filtering, smoothing and mapping in one framework.
