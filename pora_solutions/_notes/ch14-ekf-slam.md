# ch14-ekf-slam

Notebook: `pora_solutions/ch14/exercises/ekf_slam.ipynb` (Exercise 1 of chapter 14, parts 1.1 to 1.5).
Chapter files: `third_party/_digests/pora/slam.md` and `third_party/_web/pora/slam.md`.
Do `ch13/exercises/ekf_localization.ipynb` first. This exercise adds the landmarks to the state.

## The idea

A robot drives between four landmarks. It knows neither its own pose nor the landmark positions exactly.
The filter puts all unknown numbers into one list: 3 for the pose and 8 for the landmarks.
Each time step has two parts. First the filter moves the pose estimate with the motion model.
Then it compares the measured landmark offsets with the expected offsets and corrects all 11 numbers.
The covariance stores how the errors of the pose and of the landmarks belong together.
For that reason, one measurement of one landmark also corrects the pose and the other landmarks.

| Term | Meaning in this note |
|---|---|
| SLAM state | The vector `y` with 11 numbers: `[x, y, theta, m1x, m1y, ..., m4x, m4y]`. The book writes $`\boldsymbol{y}_t`$. |
| pose | The first 3 numbers of the SLAM state: position and heading of the robot. |
| map | The last 8 numbers of the SLAM state: the positions of the four landmarks. |
| measurement | The vector `z` with 8 numbers: the offset to each landmark in the robot frame. |
| world frame | The fixed frame of the plots. The SLAM state uses it. |
| robot frame | The frame that moves with the robot. Its x axis points ahead. |
| mean, covariance | The estimate of the SLAM state (`mean`, 11 numbers) and its uncertainty (`cov`, 11 x 11). |
| stacked update | One correction with all 8 measurement numbers at the same time. The solution uses it. |
| sequential update | Four corrections, one for each landmark, with a new linearization each time. |

```mermaid
flowchart LR
    A[mean, cov at t-1] --> B[Predict: state_dynamics, F]
    B --> C[mean_bar, cov_bar]
    C --> D[Expected measurement: robot_measurement, H]
    Z[Measurement z] --> E[Innovation = z - expected]
    D --> E
    E --> F[Gain K, correct mean and cov]
    F --> G[mean, cov at t]
```

## Blocks

The notebook has 6 blocks in 3 code cells.

### Block 0: `robot_dynamics` (Exercise 1.1)

| Item | Content |
|---|---|
| What the exercise asks | Return the next pose `[x, y, theta]` for the command `[v, omega]`, without noise. |
| Approach | Unpack the pose and the command. Write the three equations of the notebook as one array. |
| Key formula | The unicycle model. See below. |
| Chapter section | Section 14.4.1, Example 14.4.2 "Nonlinear motion model (unicycle)". It is $`f`$ in Section 14.5. |
| Common mistake | The code adds noise in this function. The simulation cell adds the noise itself. |

The unicycle model moves the pose one time step forward. The filter uses it to predict the pose.

```math
x_{t+1} = x_t + \textcolor{#3078db}{V_t}\cos(\textcolor{#3078db}{\theta_t})\,\textcolor{#7d6cc4}{\Delta t}, \qquad y_{t+1} = y_t + \textcolor{#3078db}{V_t}\sin(\textcolor{#3078db}{\theta_t})\,\textcolor{#7d6cc4}{\Delta t}, \qquad \theta_{t+1} = \theta_t + \textcolor{#3078db}{\omega_t}\,\textcolor{#7d6cc4}{\Delta t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{V_t} &\quad \textcolor{#3078db}{\textbf{speed}\text{: forward speed command}}
\\ \textcolor{#3078db}{\theta_t} &\quad \textcolor{#3078db}{\textbf{heading}\text{: sets the direction of the step}}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{time step}\text{: length of one step}}
\\ \textcolor{#3078db}{\omega_t} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: commanded change of heading per second}}
\end{aligned}
```

### Block 1: `robot_measurement` (Exercise 1.1)

| Item | Content |
|---|---|
| What the exercise asks | Return the 8 expected measurement numbers for a SLAM state. |
| Approach | Subtract the robot position from each landmark. Rotate each difference by $`-\theta`$ into the robot frame. |
| Key formula | The measurement model of the notebook. See below. |
| Chapter section | Section 14.5: $`\boldsymbol{z}_t^i = h(\boldsymbol{y}_t, j) + \boldsymbol{\delta}_t`$. The landmark comes from the SLAM state, not from a known map. |
| Common mistake | The code rotates by $`+\theta`$. A landmark 3 m ahead then gives `(-3, 0)` at heading 90 degrees, not `(3, 0)`. |

The measurement model gives the expected offset to landmark $`i`$. The filter compares it with the sensor values.

```math
\textcolor{#168874}{\boldsymbol{z}_t^i} = \textcolor{#7d6cc4}{\begin{bmatrix} \cos\theta_t & \sin\theta_t \\ -\sin\theta_t & \cos\theta_t \end{bmatrix}} \left( \textcolor{#3078db}{\begin{bmatrix} m_{i,x} \\ m_{i,y} \end{bmatrix}} - \textcolor{#3078db}{\begin{bmatrix} x_t \\ y_t \end{bmatrix}} \right)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\boldsymbol{z}_t^i} &\quad \textcolor{#168874}{\textbf{expected measurement}\text{: offset of landmark i, robot frame}}
\\ \textcolor{#7d6cc4}{[\cos\theta_t\ \ \sin\theta_t;\ \ -\sin\theta_t\ \ \cos\theta_t]} &\quad \textcolor{#7d6cc4}{\textbf{rotation by }-\theta_t\text{: turns world axes into robot axes}}
\\ \textcolor{#3078db}{[m_{i,x}\ \ m_{i,y}]^{\top}} &\quad \textcolor{#3078db}{\textbf{landmark position}\text{: part of the SLAM state}}
\\ \textcolor{#3078db}{[x_t\ \ y_t]^{\top}} &\quad \textcolor{#3078db}{\textbf{robot position}\text{: first two numbers of the state}}
\end{aligned}
```

The book example of Section 14.5 (Example 14.5.1) measures range and bearing.
This exercise measures the offset vector. The filter structure is the same.

### Block 2: `state_dynamics` (Exercise 1.1)

| Item | Content |
|---|---|
| What the exercise asks | Return the next SLAM state. |
| Approach | Call `robot_dynamics` for the pose. Copy the 8 landmark numbers. Join the two parts. |
| Key formula | The SLAM motion model $`g`$. See below. |
| Chapter section | Section 14.5: "each map feature is static, so its process model is the identity". |
| Common mistake | The code gives all 11 numbers to `robot_dynamics`. The line `px, py, th = x` then fails. |

The SLAM motion model moves the pose and copies the landmarks. The prediction step uses it.

```math
\textcolor{#7d6cc4}{g}(\boldsymbol{y}_{t-1}, \textcolor{#3078db}{\boldsymbol{u}_t}) = [\textcolor{#7d6cc4}{f}(\boldsymbol{x}_{t-1}, \boldsymbol{u}_t);\ \textcolor{#3078db}{m_1;\ \ldots;\ m_N}]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{SLAM motion model}\text{: next value of all 11 numbers}}
\\ \textcolor{#3078db}{\boldsymbol{u}_t} &\quad \textcolor{#3078db}{\textbf{command}\text{: speed and turn rate}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{unicycle model}\text{: moves the pose, see Block 0}}
\\ \textcolor{#3078db}{m_1;\ \ldots;\ m_N} &\quad \textcolor{#3078db}{\textbf{landmark positions}\text{: copied, because landmarks are static}}
\end{aligned}
```

### Block 3: `dynamics_jacobian` (Exercise 1.2)

| Item | Content |
|---|---|
| What the exercise asks | Return `F`, shape `(11, 11)`: the derivative of `state_dynamics` with respect to the SLAM state. |
| Approach | Start with the identity matrix. Set the two entries in the heading column. |
| Key formula | $`G_t = \nabla_{\boldsymbol{y}}\, g(\boldsymbol{y}, \boldsymbol{u}_t)`$ at $`\boldsymbol{y} = \boldsymbol{\mu}_{t-1}`$. See the matrix below. |
| Chapter section | Section 14.5. The book calls this matrix $`G_t`$. The notebook calls it `F`. |
| Common mistake | A wrong sign of one entry. The run still looks plausible: state RMS error 0.276 against 0.204 at t = 15 s. A finite-difference check finds it. |

The Jacobian `F` linearizes the motion model at the old mean. The prediction uses it to move the covariance.

```math
\textcolor{#7d6cc4}{F} = \begin{bmatrix} 1 & 0 & \textcolor{#7d6cc4}{-V\sin(\theta)\,\Delta t} & 0 \\ 0 & 1 & \phantom{-}\textcolor{#7d6cc4}{V\cos(\theta)\,\Delta t} & 0 \\ 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & \textcolor{#7d6cc4}{I_8} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{F} &\quad \textcolor{#7d6cc4}{\textbf{motion Jacobian}\text{: how the next state depends on the state}}
\\ \textcolor{#7d6cc4}{-V\sin(\theta)\,\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{heading effect on x}\text{: change of x per heading change}}
\\ \textcolor{#7d6cc4}{V\cos(\theta)\,\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{heading effect on y}\text{: change of y per heading change}}
\\ \textcolor{#7d6cc4}{I_8} &\quad \textcolor{#7d6cc4}{\textbf{landmark block}\text{: static landmarks keep their values}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/03_derivatives_jacobians.py`](../../interactive_math/foundations/03_derivatives_jacobians.py).

The docstring says "with respect to the SLAM state and robot input commands".
The function returns one matrix of shape `(11, 11)`. Thus only the state derivative is necessary.
The process noise `Q` of the notebook is a fixed matrix. It does not use a command derivative.

### Block 4: `measurement_jacobian` (Exercise 1.3)

| Item | Content |
|---|---|
| What the exercise asks | Return `H`: the derivative of `robot_measurement` with respect to the SLAM state. |
| Approach | Compute the rotation matrix and the expected measurements. Fill three groups of columns for each landmark. |
| Key formula | $`H_t^j = \nabla_{\boldsymbol{y}}\, h(\boldsymbol{y}, j)`$ at $`\boldsymbol{y} = \bar{\boldsymbol{\mu}}_t`$. See the two rows below. |
| Chapter section | Section 14.5. Example 14.5.1 shows the same pattern: pose columns and the columns of feature $`j`$. |
| Common mistake | See the table below. |

The Jacobian `H` tells how each expected offset changes when one state number changes.

With $`c = \cos\theta`$, $`s = \sin\theta`$ and the expected measurement $`(\hat{z}_x, \hat{z}_y)`$ of landmark $`j`$, the two rows of landmark $`j`$ are:

```math
\textcolor{#7d6cc4}{H^j} = \Big[\ \underbrace{\textcolor{#7d6cc4}{\begin{matrix} -c & -s \\ s & -c \end{matrix}}}_{x,\ y}\ \ \underbrace{\textcolor{#7d6cc4}{\begin{matrix} \hat{z}_y \\ -\hat{z}_x \end{matrix}}}_{\theta}\ \ \cdots 0 \cdots\ \ \underbrace{\textcolor{#7d6cc4}{\begin{matrix} c & s \\ -s & c \end{matrix}}}_{m_{j,x},\ m_{j,y}}\ \ \cdots 0 \cdots\ \Big]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{H^j} &\quad \textcolor{#7d6cc4}{\textbf{measurement Jacobian}\text{: the two rows of landmark j}}
\\ \textcolor{#7d6cc4}{[-c\ \ -s;\ \ s\ \ -c]} &\quad \textcolor{#7d6cc4}{\textbf{position columns}\text{: minus the rotation matrix}}
\\ \textcolor{#7d6cc4}{[\hat{z}_y\ \ -\hat{z}_x]^{\top}} &\quad \textcolor{#7d6cc4}{\textbf{heading column}\text{: a turn rotates the offset}}
\\ \textcolor{#7d6cc4}{[c\ \ s;\ \ -s\ \ c]} &\quad \textcolor{#7d6cc4}{\textbf{landmark columns}\text{: plus the rotation matrix}}
\end{aligned}
```

The three groups:

- A robot step moves each offset the opposite way: minus the rotation matrix.
- A robot turn rotates each offset the opposite way: the column $`(\hat{z}_y, -\hat{z}_x)`$.
- A landmark step moves its own offset the same way: plus the rotation matrix.

The docstring says "shape (8,3)". That text comes from the localization exercise of chapter 13.
`ekf_slam_update` multiplies `H` with the 11 x 11 covariance. Thus `H` must have the shape `(8, 11)`.

| Mistake | Effect | Seen in |
|---|---|---|
| `H` has the shape `(8, 3)` as the docstring says. | `ValueError` in the matrix product `H @ cov_bar`. | `check_ekf_slam.py`, mutation |
| `H` has no landmark columns (the Jacobian of chapter 13). | The landmark estimates never move. The robot-frame error is 0.286, not 0.148. | `check_ekf_slam.py`, mutation |
| Wrong sign of the landmark block. | Error 1.93 against finite differences. | `check_ekf_slam.py`, mutation |
| Wrong sign of the heading column. | Error 18.45 against finite differences. | `check_ekf_slam.py`, mutation |

### Block 5: `ekf_slam_update` (Exercise 1.4)

| Item | Content |
|---|---|
| What the exercise asks | Return the new mean and covariance from the old ones, the command `u` and the measurement `z`. |
| Approach | Predict with `state_dynamics` and `F`. Correct with the stacked update: `H`, innovation, `S`, gain `K`. |
| Key formula | Algorithm 1 "EKF Online SLAM with Known Correspondences". See below. |
| Chapter section | Section 14.5.1. |
| Common mistake | See the table below. |

The prediction moves the mean with the motion model. It moves the covariance with the Jacobian and adds process noise.

```math
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} = \textcolor{#7d6cc4}{g}(\boldsymbol{\mu}_{t-1}, \boldsymbol{u}_t), \qquad \textcolor{#bd601c}{\bar{\Sigma}_t} = \textcolor{#7d6cc4}{G_t} \Sigma_{t-1} \textcolor{#7d6cc4}{G_t}^{\top} + \textcolor{#bd601c}{Q_t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &\quad \textcolor{#3078db}{\textbf{predicted mean}\text{: state estimate after the motion step}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{SLAM motion model}\text{: moves the pose, keeps the landmarks}}
\\ \textcolor{#bd601c}{\bar{\Sigma}_t} &\quad \textcolor{#bd601c}{\textbf{predicted covariance}\text{: uncertainty after the motion step}}
\\ \textcolor{#7d6cc4}{G_t} &\quad \textcolor{#7d6cc4}{\textbf{motion Jacobian}\text{: the matrix F of the notebook}}
\\ \textcolor{#bd601c}{Q_t} &\quad \textcolor{#bd601c}{\textbf{process noise}\text{: uncertainty that the motion adds}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/07_ekf_linearization.py`](../../interactive_math/robotics/07_ekf_linearization.py).

The innovation covariance `S` tells how far the measurement can be from the expected one. The gain `K` weighs the measurement against the prediction.

```math
\textcolor{#bd601c}{S_t} = \textcolor{#7d6cc4}{H_t} \bar{\Sigma}_t \textcolor{#7d6cc4}{H_t}^{\top} + \textcolor{#bd601c}{R_t}, \qquad \textcolor{#c05192}{K_t} = \bar{\Sigma}_t \textcolor{#7d6cc4}{H_t}^{\top} \textcolor{#bd601c}{S_t}^{-1}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{S_t} &\quad \textcolor{#bd601c}{\textbf{innovation covariance}\text{: spread of measured minus expected offsets}}
\\ \textcolor{#7d6cc4}{H_t} &\quad \textcolor{#7d6cc4}{\textbf{measurement Jacobian}\text{: rows of all four landmarks}}
\\ \textcolor{#bd601c}{R_t} &\quad \textcolor{#bd601c}{\textbf{measurement noise}\text{: covariance of the sensor noise}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how much the measurement corrects each number}}
\end{aligned}
```

The correction moves the mean by the gain times the innovation. It also makes the covariance smaller.

```math
\textcolor{#3078db}{\boldsymbol{\mu}_t} = \bar{\boldsymbol{\mu}}_t + \textcolor{#c05192}{K_t}\,(\textcolor{#bd601c}{\boldsymbol{z}_t - h(\bar{\boldsymbol{\mu}}_t)}), \qquad \textcolor{#bd601c}{\Sigma_t} = (I - \textcolor{#c05192}{K_t} H_t)\,\bar{\Sigma}_t
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{\mu}_t} &\quad \textcolor{#3078db}{\textbf{corrected mean}\text{: new estimate of all 11 numbers}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how much the measurement corrects each number}}
\\ \textcolor{#bd601c}{\boldsymbol{z}_t - h(\bar{\boldsymbol{\mu}}_t)} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: measured minus expected offsets}}
\\ \textcolor{#bd601c}{\Sigma_t} &\quad \textcolor{#bd601c}{\textbf{corrected covariance}\text{: uncertainty after the correction}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../interactive_math/robotics/06_kalman_1d.py).

Three decisions of the solution:

- The code computes `K` with `np.linalg.solve`. It does not invert `S`. The result is the same.
- All landmarks are in the state from the start. Thus the "feature never seen before" branch of Algorithm 1 is not necessary.
- The measurement is an offset, not an angle. Thus the innovation needs no angle wrap.

**Stacked update and Algorithm 1.** Algorithm 1 has a loop over the measurements.
The notebook gives one `R` of shape `(8, 8)`, one `z` of shape `(8,)` and one `H` for all landmarks.
The solution therefore uses the stacked update, as the solution of chapter 13 does.
`R` is diagonal. The stacked update is then identical to the loop when each landmark uses $`\bar{\boldsymbol{\mu}}_t`$ from the prediction.
Section 14.5 defines $`H_t^j`$ at exactly that point. The check script confirms the identity: difference 1.6e-13.

| Mistake | Effect |
|---|---|
| The code computes `H` at the old mean. | Section 14.5 defines $`H_t^j`$ at the predicted mean $`\bar{\boldsymbol{\mu}}_t`$. |
| The prediction omits `F` (`cov_bar = prior_cov + Q`). | The robot-frame error stays almost equal (0.142, 100 runs). The plots do not show the mistake. |
| The code calls `robot_dynamics` with the 11 numbers. | The unpacking `px, py, th = x` fails. Use `state_dynamics`. |
| The code uses `np.eye(3)` from chapter 13. | Shape error. The state has 11 numbers. |

### Two facts about the simulation cell (Exercise 1.5)

**The estimate keeps a constant offset. This is correct.**
The measurement gives only offsets in the robot frame.
A common shift or rotation of robot and map changes no measurement.
Section 14.7 calls this property "gauge freedom". Only the prior fixes the world frame.
The prior here is weak: the start estimate has an error, and the start covariance is the identity matrix.
Thus the filter learns the shape of the map well, but the world frame keeps the error of the start.

| Quantity, notebook seed | t = 0 | t = 15 s |
|---|---|---|
| Landmark error in the world frame (RMS of 8 numbers) | 0.341 | 0.204 |
| Landmark error in the robot frame (RMS of 8 numbers) | 2.829 | 0.130 (mean of the last 5 s) |
| Map shape error after the best rotation and shift (RMS distance) | 0.304 | 0.069 |
| Frame offset that stays | | Rotation 0.82 degrees, shift (0.195, 0.094) |

The same property limits the ellipses.
The measurements add no information about a common shift of the five points.
Each point has the prior variance 1. Thus the variance of their mean position stays at 1/5 or more.
The check script confirms this value: the minimum over time is 0.2000 for x and for y.
The red 95 % ellipses therefore keep semi-axes of about 1.1 to 1.5.

**The prior of the notebook is wider than the true start error.**
`init_mu_std = 0.1` enters the code as a variance. The true start error has the standard deviation 0.316.
The start covariance `np.eye(11)` says 1.0. For the heading, that is 57 degrees.
The start heading error of the notebook seed is -0.477 rad. The first correction is therefore large.

| Mean NEES at t = 15 s (11 for an exact filter) | Stacked update (solution) | Sequential update | Jacobians at the true state |
|---|---|---|---|
| Notebook prior `P0 = I`, 200 runs | 19.64 | 9.40 | 8.94 |
| True prior `P0 = 0.1 I`, 200 runs | 11.73 | 11.64 | 11.64 |
| Notebook prior `P0 = I`, 1000 runs | 16.38 (median 8.58) | not run | not run |
| True prior `P0 = 0.1 I`, 1000 runs | 11.10 (95 % band 10.71 to 11.29) | not run | not run |

NEES is the squared error divided by the covariance. A value above 11 means that the covariance is too small.
How to read the table:

- With the true prior, the stacked update is consistent: 11.10 is inside the band.
- With the notebook prior, the mean NEES of the stacked update is above 11. The median is below 11.
- The runs with a large start heading error cause the high mean. See the next table.
- The formulas are not the cause: the same formulas with Jacobians at the true state give 8.94.
- The first correction is the cause. One sequential update at step 1, then stacked updates, gives 9.15.
- The sequential update linearizes again after each landmark. This helps when the heading estimate is poor.
- The robot-frame accuracy is the same for all variants: 0.148.

| Start heading error, stacked update, 400 runs | Mean NEES at t = 15 s | Median |
|---|---|---|
| Smallest quarter, up to 0.10 rad | 9.00 | 8.06 |
| Second quarter, up to 0.23 rad | 9.47 | 8.52 |
| Third quarter, up to 0.38 rad | 9.22 | 8.78 |
| Largest quarter, up to 0.87 rad | 50.14 | 11.39 |

Section 14.1.1 names this effect: repeated linearization around one mean can give inconsistent uncertainty estimates.
The notebook seed has a start heading error of -0.477 rad. It is in the largest quarter.
Its result is still good: NEES is 13.25 at t = 15 s, below the 95 % point 19.68 of one run.
The true position stays inside the 95 % ellipse in 99 % to 100 % of its steps.
With the sequential update, the same seed gives NEES 16.32 and a larger final error (RMS 0.296 against 0.204).

## Verification

Section 6 of `third_party/TEACHING.md` lists this notebook in Block G as "E 6" (6 blocks).
The table of Block G has no "Done when" column.
This note uses the criterion of step D2, the Kalman filter with landmarks:
"The landmark estimates converge. The error ellipses shrink."

Check scripts in `pora_solutions/_notes/_review/ch14-ekf-slam/`:

| File | Content |
|---|---|
| `check_ekf_slam.py`, output in `check_ekf_slam.txt` | 37 checks. All 37 pass. The script takes the functions from the notebook file. |
| `nees_1000_runs.py`, output in `nees_1000_runs.txt` | The NEES test with 1000 runs for each prior. |
| `check_claims.py`, output in `check_claims.txt` | Experiments for the statements of this note: heading quarters, first step, plots of wrong code. |
| `fill_blocks.py` | It writes the 6 blocks into the notebook. |

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook run (`run-one`) | `"ok": true` | `"ok": true`, 6 of 6 blocks filled | Yes |
| Diff against the upstream notebook | Changes only between the markers | 64 lines added, 6 removed, all between the markers | Yes |
| `robot_dynamics`, heading 90 degrees, `v = 2`, `omega = 0.5` | `[1, 2.2, pi/2 + 0.05]` | `[1, 2.2, 1.620796]` | Yes |
| `robot_measurement`, hand values (ahead, left, same place, right) | `[3, 0, 0, 1, 0, 0, 0, -2]` | Identical | Yes |
| `robot_measurement` inverted gives the landmarks (200 random states) | < 1e-12 | 4.4e-15 | Yes |
| `robot_measurement` unchanged by a common rotation and shift | < 1e-12 | 2.1e-14 | Yes |
| `state_dynamics`: landmarks copied, pose from `robot_dynamics` | Identical | Identical | Yes |
| The functions do not change their input | Identical | Identical | Yes |
| Shapes of `F` and `H` | `(11, 11)` and `(8, 11)` | `(11, 11)` and `(8, 11)` | Yes |
| `dynamics_jacobian` against central differences (200 random states) | < 1e-7 | 1.0e-9 | Yes |
| `measurement_jacobian` against central differences (200 random states) | < 1e-7 | 1.1e-8 | Yes |
| `measurement_jacobian` against `scipy.optimize.approx_fprime` | < 1e-4 | 1.2e-6 | Yes |
| Rows of landmark `j`: columns of the other landmarks | 0 | 0.0 | Yes |
| Common shift `n`: `H n = 0` and `F n = n` | < 1e-12 | 0.0 | Yes |
| One step against the information form with numeric Jacobians (100 cases) | < 1e-6 | Mean 1.8e-9, covariance 9.7e-10 | Yes |
| One step against the Joseph covariance form (100 cases) | < 1e-10 | 1.1e-13 | Yes |
| Stacked update against the loop of Algorithm 1 with one linearization point | < 1e-9 | 1.6e-13 | Yes |
| `R` = 1e12: the step equals the prediction | < 1e-6 | 1.1e-10 | Yes |
| Simulation with the notebook seed: all values finite | Finite, `(11, 151)` | Finite, `(11, 151)` | Yes |
| Landmark estimates converge: robot-frame RMS error, last 5 s | < 0.25 (sensor noise 0.5) | 0.130 (2.829 at the start) | Yes |
| Map shape error after the best rotation and shift, t = 15 s | < 0.1 and below the raw distance | 0.069 (raw 0.289) | Yes |
| Error ellipses shrink: area factor of the four landmarks | < 1 | 0.258, 0.235, 0.233, 0.299 | Yes |
| Uncertainty in the robot frame, `trace(H P H^T)` | Falls by a factor above 10 | 259.99 to 0.221 | Yes |
| Covariance symmetric and positive definite, 151 steps | Asymmetry < 1e-10, minimum eigenvalue > 0 | 1.8e-15 and 5.6e-4 | Yes |
| Cross-covariance of robot and landmarks | 0 at the start, > 0.05 at the end | 0.00 to 0.342 | Yes |
| Conservation law: information on a common shift, `n^T P^-1 n` | Never grows, never above 5 | Maximum 5.000000, 4.990 at the end | Yes |
| Variance of the mean position of the five points | 0.2 or more | Minimum 0.2000 | Yes |
| EKF-SLAM against dead reckoning, robot-frame RMS error, last 5 s | Smaller | 0.130 against 3.031 | Yes |
| Innovation test: mean NIS after 5 s, 300 runs | 8 with a tolerance of 0.4 | 8.005 | Yes |
| Robot-frame error falls in the mean of 300 runs | End below half of the start | 0.573 to 0.148 | Yes |
| NEES above 11 comes from the linearization point | Stacked > 11, Jacobians at the true state 11 or less | 19.64 and 8.94 | Yes |
| Robot-frame accuracy, stacked against sequential update | Difference < 0.01 | 0.148 against 0.148 | Yes |
| NEES with the true prior, 1000 runs | 10.71 to 11.29 | 11.10 | Yes |
| NEES with the notebook prior, 1000 runs | 11.29 or less | 16.38 (median 8.58) | No |
| Mutation: wrong sign of the landmark block | The check must fail | Error 1.93 | Yes |
| Mutation: wrong sign of the heading column | The check must fail | Error 18.45 | Yes |
| Mutation: no landmark columns in `H` | The landmark estimates never move | Largest change 0.0 | Yes |
| Mutation: wrong sign in `F` | The check must fail | Error 0.006 | Yes |
| Mutation: `H` of shape `(8, 3)` | Shape error | `ValueError` | Yes |

Four results did not agree with the first expectation. The check scripts keep the first three as information lines.

| First expectation | Result | Conclusion |
|---|---|---|
| The stacked update and the sequential update differ by less than 0.05 at t = 15 s. | State difference 0.553, robot-frame difference 0.009. | The two variants put the world frame at different places. The map shape agrees. |
| Mean NEES is 11 or less with the notebook prior. | 16.38 with 1000 runs. | See "Two facts about the simulation cell". The stacked update is too confident in some runs. |
| NEES with the true prior is inside the band with 200 runs. | 11.73, band 10.36 to 11.66. | 200 runs are too few. 1000 runs give 11.10, inside 10.71 to 11.29. |
| Without landmark columns in `H`, the robot-frame error is 2 times larger or more. | 1.93 times larger (0.286 against 0.148). | The threshold had no basis. The check now tests the exact effect: the landmark estimates never move. |

The one row with "No" is a property of the stacked update with the wide prior of the notebook.
It is not an error of a block. The sequential update of Algorithm 1 is the alternative: `ekf_sequential` in `check_ekf_slam.py`.

## What to look at in the output

Executed copy: `pora_solutions/_executed/ch14/exercises/ekf_slam.ipynb`.
The default `run-one` sets the `Agg` backend and stores no pictures.
This command stores the pictures in the executed copy:

```bash
# Run from the repository root.
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch14/exercises/ekf_slam.ipynb --timeout 3000
```

Copies of the three plots: `cell11_0.png`, `cell12_0.png` and `cell14_0.png` in `pora_solutions/_notes/_review/ch14-ekf-slam/`.

| Plot | What shows success |
|---|---|
| Cell 11, robot x, y and heading | The orange dots follow the blue line. The heading starts at -0.48 and is correct after one step. After t = 3 s, the x estimate is 0.14 to 0.63 below the true value (mean 0.34): the frame offset. |
| Cell 12, landmark x and y | Each dotted line moves in the first 5 s and then stays flat. The flat lines are up to 0.3 away from the true lines: the same frame offset. |
| Cell 14, trajectory and ellipses | The orange path has the shape of the blue path. The green crosses collect near the four landmarks. The ellipses shrink in the first step and then keep their size. |

Signs of an error (`check_claims.py`):

| Sign of an error | Cause | Number for the notebook seed |
|---|---|---|
| The landmark dots stay at their start values for all 15 s. | `H` has no landmark columns. | Largest change 0.0 |
| The estimate leaves the true line more and more. | Wrong sign of the landmark block in `H`. | State RMS error 864 at t = 15 s (correct: 0.204) |
| The estimate stays far from the true line. | Wrong sign of the heading column in `H`. | State RMS error 9.2 at t = 15 s |
| The robot ellipse grows. The landmark ellipses keep their start size. | The code does not correct the covariance. | Robot area factor 13.2, landmark area factor 1.0 |

Numbers of the notebook seed at t = 15 s:

| Quantity | Value |
|---|---|
| Robot error `[x, y, theta]` | `[-0.353, -0.017, 0.040]` |
| Landmark errors in x | `-0.146, -0.319, -0.295, -0.306` |
| Landmark errors in y | `-0.127, -0.028, -0.048, 0.103` |
| Standard deviation of the heading | 1.0 at the start, 0.089 after one step, 0.065 at the end |
| Semi-axes of the 95 % ellipse of the robot | 1.12 and 1.52 |

## Run time

| Step | Time |
|---|---|
| Full notebook with `run-one` | 3 to 7 s (4 runs: 6.7 s, 3.3 s, 4.3 s and 3.3 s) |
| `check_ekf_slam.py` | 2 min 33 s (about 1700 simulated runs) |
| `nees_1000_runs.py` | About 4 to 5 min (2000 simulated runs; an estimate, the run had no timer) |
| `check_claims.py` | 45 s |

No training. The 40 minute limit does not apply.

## Link to the SO-101 pipeline

No direct link exists. The SO-101 has a fixed base, and the joint encoders give the camera pose.
Sources: `third_party/TEACHING.md`, Block G, and "Use in Our Project" in `third_party/_digests/pora/slam.md`.
