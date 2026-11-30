# ch15-kalman-sensor-fusion

Solved notebook: `pora_solutions/ch15/exercises/kalman_sensor_fusion.ipynb` (Problem 2 of chapter 15, six blocks).
Sources: the notebook text, the raw chapter `third_party/_web/pora/sensor-fusion.md`, the digest `third_party/_digests/pora/sensor-fusion.md`.

## The idea

A car moves on a line. Three sensors each see one part of its state, and each reading has noise.
A Kalman filter keeps a best guess (the mean) and a size of doubt (the covariance).
In each time step it first predicts with the motion model. Then it corrects the prediction with all sensors at once.
Each sensor is one row of $`C`$ and one variance in $`R`$. The filter gives more weight to a sensor with a small variance.
An IMU alone cannot find the position, because the position never appears in its reading.
A constant bias on one sensor shifts the estimate. The fix is to make the bias a state that the filter estimates.

## Blocks

```mermaid
flowchart LR
    M["Block 0: motion model<br/>A, B"] --> KF["Block 1: Kalman step<br/>predict, then update"]
    KF --> S1["Block 2: IMU<br/>C 1x3, R 1x1"]
    S1 --> S2["Block 3: IMU + lidar<br/>C 2x3, R 2x2"]
    S2 --> S3["Block 4: IMU + lidar + GNSS<br/>C 3x3, R 3x3, GNSS has a bias"]
    S3 --> AUG["Block 5: bias state<br/>x' = [p, v, a, b]"]
```

Four facts about the notebook code. Read them before you compare your numbers.

| Fact | Where | Effect |
|---|---|---|
| The sensor order is IMU, lidar, GNSS. | Cell 14: `bias = np.array([0, 0, gnss_bias])` | Example 15.2.2 uses lidar, GNSS, IMU. Use the notebook order in all blocks. |
| Cell 16 adds the bias two times. | `x0_aug` holds 10 m. The argument `bias` adds 10 m more to the GNSS row. | The GNSS reading is $`p + 20`$ m. The bias estimate goes to 20 m. The plotted "true" line shows 10 m. |
| Cell 16 passes `Q_aug` and `R`. | The call `simulate(x0_aug, u, A_aug, B_aug, C_aug, Q_aug, R, ...)` | The text does not name `Q_aug`, but you must define it. `R_aug` stays unused. |
| A measurement is one step old. | Cell 3: `z = C @ x[:, i]`, then the filter estimates `x[:, i + 1]`. | The position estimate lags by $`vT \approx 0.06`$ m. The effect on the RMSE is 0.014 m. |

### Block 0: matrices `A` and `B`

| Item | Content |
|---|---|
| What the exercise asks | Define the discrete-time model $`\boldsymbol{x}_{t+1} = A\boldsymbol{x}_t + Bj`$ for the state $`[p, v, a]`$ and the jerk $`j`$. Use `T`. |
| Approach | Read the three update equations of cell 1. Each equation is one row. The factors of $`p_t, v_t, a_t`$ go into `A`. The factor of $`j`$ goes into `B`. |
| Key formula | The formula below the table gives $`A`$ and $`B`$. $`A`$ is the matrix of Example 15.2.2 (Section 15.2.1). $`B`$ comes from cell 1; the example has no control input. |
| Common mistake 1 | You write `B` as a flat array of shape `(3,)`. The line `B @ u[:, i]` then fails. `B` must have shape `(3, 1)`. |
| Common mistake 2 | You leave out a term of `B`. The printed RMSE cannot show this: `B = 0` gives 0.910 m against 0.911 m. The simulation uses the same wrong `B`. |

The model moves the car state one time step $`T`$ forward. The filter uses it in each predict step.

```math
\boldsymbol{x}_{t+1} = A\textcolor{#3078db}{\boldsymbol{x}_t} + B\textcolor{#3078db}{j}, \qquad \textcolor{#7d6cc4}{A} = \begin{bmatrix} 1 & T & T^2/2 \\ 0 & 1 & T \\ 0 & 0 & 1 \end{bmatrix}, \qquad \textcolor{#7d6cc4}{B} = \begin{bmatrix} T^3/6 \\ T^2/2 \\ T \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_t} &\quad \textcolor{#3078db}{\textbf{state}\text{: position }p\text{, velocity }v\text{, acceleration }a}
\\ \textcolor{#3078db}{j} &\quad \textcolor{#3078db}{\textbf{jerk}\text{: control input, how fast }a\text{ changes}}
\\ \textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{system matrix}\text{: maps }\boldsymbol{x}_t\text{ forward when the jerk is zero}}
\\ \textcolor{#7d6cc4}{B} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: what the jerk adds in one step}}
\end{aligned}
```

### Block 1: `kalman_filter_update`

| Item | Content |
|---|---|
| What the exercise asks | One filter step. Inputs: the mean and covariance at $`t-1`$, the control `u`, the measurement `z`. Outputs: the mean and covariance at $`t`$. |
| Approach | Predict first, then update. Compute the innovation, its covariance $`S`$ and the gain $`K`$. Use `np.linalg.solve` for $`S^{-1}`$. |
| Key formula, predict | $`\bar{\boldsymbol{\mu}}_t = A\boldsymbol{\mu}_{t-1} + B\boldsymbol{u}_t`$, $`\bar{\Sigma}_t = A\Sigma_{t-1}A^{\top} + Q`$ (Section 15.2.1, "Prediction update"). |
| Key formula, update | $`\tilde{\boldsymbol{z}}_t = \boldsymbol{z}_t - C\bar{\boldsymbol{\mu}}_t`$, $`S_t = C\bar{\Sigma}_tC^{\top} + R`$, $`K_t = \bar{\Sigma}_tC^{\top}S_t^{-1}`$, $`\boldsymbol{\mu}_t = \bar{\boldsymbol{\mu}}_t + K_t\tilde{\boldsymbol{z}}_t`$, $`\Sigma_t = (I - K_tC)\bar{\Sigma}_t`$ (Section 15.2.1, "Measurement update (stacked multi-sensor form)"). |
| Common mistake 1 | You use the old `cov` in the update, not the predicted covariance. The gain is then too small, and the filter trusts itself too much. |
| Common mistake 2 | You write `cov_pred @ C.T / S`. This divides element by element. It is wrong for two or more sensors. |
| Common mistake 3 | You update first and predict second. `simulate` passes the belief at $`t-1`$ and expects the belief at $`t`$. |

The predict step pushes the old belief through the motion model. The process noise $`Q`$ makes the new belief less certain.

```math
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} = A\boldsymbol{\mu}_{t-1} + B\textcolor{#3078db}{\boldsymbol{u}_t}, \qquad \textcolor{#bd601c}{\bar{\Sigma}_t} = A\Sigma_{t-1}A^{\top} + \textcolor{#bd601c}{Q}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &\quad \textcolor{#3078db}{\textbf{predicted mean}\text{: best guess before the sensors report}}
\\ \textcolor{#3078db}{\boldsymbol{u}_t} &\quad \textcolor{#3078db}{\textbf{control input}\text{: the jerk }j\text{ in this notebook}}
\\ \textcolor{#bd601c}{\bar{\Sigma}_t} &\quad \textcolor{#bd601c}{\textbf{predicted covariance}\text{: doubt before the sensors report}}
\\ \textcolor{#bd601c}{Q} &\quad \textcolor{#bd601c}{\textbf{process noise covariance}\text{: doubt that each step adds}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../interactive_math/foundations/05_gaussians.py).

The update step corrects the prediction with the readings of all sensors at once.
Each sensor adds one row to $`\boldsymbol{z}_t`$ and $`C`$, and one variance to $`R`$.

```math
\begin{aligned}
\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} &= \textcolor{#168874}{\boldsymbol{z}_t} - C\bar{\boldsymbol{\mu}}_t, \qquad S_t = C\bar{\Sigma}_tC^{\top} + \textcolor{#bd601c}{R}, \qquad \textcolor{#c05192}{K_t} = \bar{\Sigma}_tC^{\top}S_t^{-1}
\\ \textcolor{#3078db}{\boldsymbol{\mu}_t} &= \bar{\boldsymbol{\mu}}_t + K_t\tilde{\boldsymbol{z}}_t, \qquad \textcolor{#bd601c}{\Sigma_t} = (I - K_tC)\bar{\Sigma}_t
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: readings minus the readings the filter expects}}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: the stacked readings of all sensors}}
\\ \textcolor{#bd601c}{R} &\quad \textcolor{#bd601c}{\textbf{measurement noise covariance}\text{: one variance for each sensor}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: how far the mean moves toward the readings}}
\\ \textcolor{#3078db}{\boldsymbol{\mu}_t} &\quad \textcolor{#3078db}{\textbf{corrected mean}\text{: best guess after the sensors report}}
\\ \textcolor{#bd601c}{\Sigma_t} &\quad \textcolor{#bd601c}{\textbf{corrected covariance}\text{: doubt after the sensors report}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../interactive_math/robotics/06_kalman_1d.py).

The line `K = np.linalg.solve(S, C @ cov_pred).T` computes $`(S^{-1}C\bar{\Sigma})^{\top} = \bar{\Sigma}C^{\top}S^{-1}`$. This holds because $`S`$ and $`\bar{\Sigma}`$ are symmetric.
Section 15.3.7 gives the Joseph form of the covariance update. It gives the same matrix here (relative difference $`2.7 \cdot 10^{-14}`$).
Use the Joseph form in a filter that runs for hours or uses 32-bit numbers.

### Block 2: IMU only

| Item | Content |
|---|---|
| What the exercise asks | Define `C` and `R` for a car that has only the IMU. Use `std_imu`. |
| Approach | The IMU measures $`a`$, the third state. `C` is one row. `R` is a 1 x 1 matrix with the variance. |
| Key formula | $`C`$ in the formula below the table, $`R = [\sigma_{\text{imu}}^2] = [0.0625]`$. This is the IMU row of Example 15.2.2 (Section 15.2.1). |
| Common mistake 1 | You put the standard deviation into `R`. `R` is a covariance, so it holds $`\sigma^2`$. |
| Common mistake 2 | You write `C = np.array([0, 0, 1])`. `C` must have shape `(1, 3)`, because `simulate` reads `C.shape[0]`. |

This sensor model tells the filter which state the IMU reads and how noisy the reading is.

```math
\textcolor{#7d6cc4}{C} = \begin{bmatrix} 0 & 0 & 1 \end{bmatrix}, \qquad R = [\textcolor{#bd601c}{\sigma_{\text{imu}}^2}] = [0.0625]
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: picks }a\text{ out of }[p, v, a]}
\\ \textcolor{#bd601c}{\sigma_{\text{imu}}^2} &\quad \textcolor{#bd601c}{\textbf{IMU variance}\text{: the square of the standard deviation }0.25}
\end{aligned}
```

Answer to "Is this what you would expect?": yes. The RMSE falls by only 3.64 %.
The filter starts at $`p = 0`$, $`v = 0`$, but the car starts at $`p = 10`$ m, $`v = 5`$ m/s.
The IMU repairs only the acceleration. The position error is therefore $`10 + 5t`$, which is 48.75 m at the last step.
The root mean square of $`10 + 5t`$ over 7.75 s is 31.43 m. The notebook prints 31.800 m.
`observable(A, C)` prints `False`: the observability matrix has rank 1 of 3.

### Block 3: IMU + lidar

| Item | Content |
|---|---|
| What the exercise asks | Define `C` and `R` for the IMU and the lidar. Use `std_imu` and `std_lidar`. |
| Approach | Stack one row for each sensor: IMU first, lidar second. `R` is diagonal, in the same order. |
| Key formula | $`C`$ in the formula below the table, $`R = \operatorname{diag}(\sigma_{\text{imu}}^2, \sigma_{\text{lidar}}^2) = \operatorname{diag}(0.0625, 25)`$ (Section 15.2.1, stacked form: $`R = \operatorname{blkdiag}(R^{(1)}, \ldots, R^{(m)})`$). |
| Common mistake | The rows of `C` and the entries of `R` have different orders. The filter then gives the lidar the IMU variance. |

Row $`i`$ of $`C`$ and diagonal entry $`i`$ of $`R`$ belong to the same sensor.

```math
\textcolor{#7d6cc4}{C} = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}, \qquad R = \operatorname{diag}(\textcolor{#bd601c}{\sigma_{\text{imu}}^2}, \textcolor{#bd601c}{\sigma_{\text{lidar}}^2}) = \operatorname{diag}(0.0625, 25)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: row 1 reads }a\text{, row 2 reads }p}
\\ \textcolor{#bd601c}{\sigma_{\text{imu}}^2} &\quad \textcolor{#bd601c}{\textbf{IMU variance}\text{: belongs to row 1 of }C}
\\ \textcolor{#bd601c}{\sigma_{\text{lidar}}^2} &\quad \textcolor{#bd601c}{\textbf{lidar variance}\text{: belongs to row 2 of }C}
\end{aligned}
```

The lidar measures $`p`$. The change of $`p`$ over time shows $`v`$. The state is now observable (rank 3 of 3).

### Block 4: IMU + lidar + GNSS, GNSS with a bias

| Item | Content |
|---|---|
| What the exercise asks | Define `C` and `R` for all three sensors. The cell then adds a 10 m bias to the GNSS reading. The filter does not know the bias. |
| Approach | Add a third row for the GNSS. It is equal to the lidar row. The order must be IMU, lidar, GNSS. |
| Key formula | $`C`$ in the formula below the table, $`R = \operatorname{diag}(\sigma_{\text{imu}}^2, \sigma_{\text{lidar}}^2, \sigma_{\text{gnss}}^2)`$ (Example 15.2.2, Section 15.2.1, with the rows in the notebook order). |
| Common mistake | You copy the row order of Example 15.2.2 (lidar, GNSS, IMU). The 10 m bias then lands on the IMU row. The acceleration estimate is wrong by 10 m/s². |

The GNSS row repeats the lidar row, because both sensors read $`p`$.

```math
\textcolor{#7d6cc4}{C} = \begin{bmatrix} 0 & 0 & 1 \\ 1 & 0 & 0 \\ 1 & 0 & 0 \end{bmatrix}, \qquad R = \operatorname{diag}(\sigma_{\text{imu}}^2, \textcolor{#bd601c}{\sigma_{\text{lidar}}^2}, \textcolor{#bd601c}{\sigma_{\text{gnss}}^2})
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: rows in the order IMU, lidar, GNSS}}
\\ \textcolor{#bd601c}{\sigma_{\text{lidar}}^2} &\quad \textcolor{#bd601c}{\textbf{lidar variance}\text{: }25\text{ m}^2\text{, belongs to row 2}}
\\ \textcolor{#bd601c}{\sigma_{\text{gnss}}^2} &\quad \textcolor{#bd601c}{\textbf{GNSS variance}\text{: }25\text{ m}^2\text{, the same as the lidar}}
\end{aligned}
```

Answer to "How do you think this will effect the position estimate?": the estimate moves by half the bias.
Lidar and GNSS have the same variance, so the filter gives them the same gain.
Example 15.2.1 gives the fused value of two sensors: $`\mu = (z_1\sigma_2^2 + z_2\sigma_1^2)/(\sigma_1^2 + \sigma_2^2)`$.
Each reading gets the variance of the other sensor as its weight. So the less noisy sensor counts more.

```math
\textcolor{#3078db}{\mu} = (\textcolor{#168874}{z_1\sigma_2^2} + \textcolor{#168874}{z_2\sigma_1^2})/\textcolor{#7d6cc4}{(\sigma_1^2 + \sigma_2^2)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mu} &\quad \textcolor{#3078db}{\textbf{fused estimate}\text{: weighted mean of the two readings}}
\\ \textcolor{#168874}{z_1\sigma_2^2} &\quad \textcolor{#168874}{\textbf{weighted reading 1}\text{: weighted with the variance of sensor 2}}
\\ \textcolor{#168874}{z_2\sigma_1^2} &\quad \textcolor{#168874}{\textbf{weighted reading 2}\text{: weighted with the variance of sensor 1}}
\\ \textcolor{#7d6cc4}{(\sigma_1^2 + \sigma_2^2)} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: makes the two weights add up to 1}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../interactive_math/robotics/06_kalman_1d.py).

With $`z_1 = p`$, $`z_2 = p + 10`$ and equal variances, $`\mu = p + 5`$ m. The measured shift is 5.000 m from $`t = 2`$ s.
The RMSE rises from 0.935 m to 4.834 m. A sensor more makes the result worse, because its model is wrong.

### Block 5: bias state (augmented state)

| Item | Content |
|---|---|
| What the exercise asks | Define `A_aug`, `B_aug`, `C_aug` and `R_aug` so that the filter estimates the GNSS bias. The cell also needs `Q_aug`. |
| Approach | Add the bias $`b`$ as state 4. It stays constant: 1 on the diagonal of `A_aug`, 0 in `B_aug`, 0 in `Q_aug`. Add one column to `C`: 1 in the GNSS row. |
| Key formula | $`\boldsymbol{x}'`$ in the first formula below the table, $`b_t = b_{t-1} + w_t`$, measurement matrix $`[C\ \ I]`$ (Section 15.2.1, "Augmenting the state (bias-aware fusion)"). Here $`I`$ is the column $`[0, 0, 1]^{\top}`$, because only the GNSS has a bias. |
| Result | $`A' = \operatorname{blkdiag}(A, 1)`$, $`Q' = \operatorname{blkdiag}(Q, 0)`$, $`R' = R`$. The second formula below the table gives all five matrices. |
| Common mistake 1 | You put a 1 in the lidar row of the new column too. The rank falls to 3 of 4: the filter can then not separate $`p`$ from $`b`$. |
| Common mistake 2 | You do not define `Q_aug`. The cell stops with a `NameError`. |

The bias becomes a fourth state, so the filter estimates it like $`p`$, $`v`$ and $`a`$.

```math
\textcolor{#3078db}{\boldsymbol{x}'} = \begin{bmatrix} \boldsymbol{x} \\ \textcolor{#3078db}{b} \end{bmatrix}, \qquad b_t = b_{t-1} + \textcolor{#bd601c}{w_t}, \qquad \textcolor{#7d6cc4}{[C\ \ I]}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}'} &\quad \textcolor{#3078db}{\textbf{augmented state}\text{: }p, v, a\text{ and the bias }b}
\\ \textcolor{#3078db}{b} &\quad \textcolor{#3078db}{\textbf{GNSS bias}\text{: a state that the filter estimates}}
\\ \textcolor{#bd601c}{w_t} &\quad \textcolor{#bd601c}{\textbf{bias noise}\text{: random walk step, covariance }Q_b}
\\ \textcolor{#7d6cc4}{[C\ \ I]} &\quad \textcolor{#7d6cc4}{\textbf{measurement matrix}\text{: column }I\text{ adds }b\text{ to the GNSS row}}
\end{aligned}
```

A constant bias keeps its value and gets no process noise. Only the GNSS row of $`C'`$ reads it.

```math
\textcolor{#7d6cc4}{A'} = \operatorname{blkdiag}(A, 1), \qquad B' = \begin{bmatrix} B \\ 0 \end{bmatrix}, \qquad \textcolor{#bd601c}{Q'} = \operatorname{blkdiag}(Q, 0), \qquad \textcolor{#7d6cc4}{C'} = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 1 & 0 & 0 & 0 \\ 1 & 0 & 0 & 1 \end{bmatrix}, \qquad R' = R
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A'} &\quad \textcolor{#7d6cc4}{\textbf{augmented system matrix}\text{: the 1 keeps the bias constant}}
\\ \textcolor{#bd601c}{Q'} &\quad \textcolor{#bd601c}{\textbf{augmented process noise covariance}\text{: }Q_b = 0\text{, so the bias does not drift}}
\\ \textcolor{#7d6cc4}{C'} &\quad \textcolor{#7d6cc4}{\textbf{augmented measurement matrix}\text{: only row 3, the GNSS, reads }b}
\end{aligned}
```

Choice of $`Q_b`$. The chapter gives the bias a random walk with covariance $`Q_b`$. The notebook bias is constant, so the solution uses $`Q_b = 0`$.
`simulate` uses `Q_aug` also for the true system. A value $`Q_b \gt0`$ would therefore make the true bias drift.

| $`Q_b`$ | Position RMSE, all steps | Position RMSE, from $`t = 2`$ s |
|---|---|---|
| 0 (solution) | 0.928 m | 0.557 m |
| $`10^{-4}`$ | 0.930 m | 0.561 m |
| $`10^{-2}`$ | 0.973 m | 0.644 m |

On a real sensor the bias drifts slowly. Use a small $`Q_b \gt0`$ there, so that the filter continues to follow the bias.

Why the bias is observable. The lidar reads $`p`$. The GNSS reads $`p + b`$. The difference of the two readings is $`b`$ plus noise.
Without the lidar the rank is 3 of 4. The filter can then not separate a bias from a position shift.

## Verification

Check script: `pora_solutions/_notes/_review/ch15-kalman-sensor-fusion/check_fusion.py`. It runs the code cells of the solved notebook.
It compares them with references that do not use the solution code. Run it from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch15-kalman-sensor-fusion/check_fusion.py
```

Result: `51 of 51 checks passed`. The table shows the main checks. Each Monte Carlo check uses 1000 runs.
All sensor sets get the same true trajectories and the same sensor noise. "s.e." is the standard error of the paired difference.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook runs with `run-one` | `"ok": true`, 6 of 6 blocks filled | `"ok": true`, `"filled": 6` | Yes |
| Text outside the blocks equals upstream `third_party/pora-exercises` | identical | identical | Yes |
| Block 0: `A` and `B` against `scipy.linalg.expm` (exact discretization) | max difference < 1e-15 | 0 and 2.65e-23 | Yes |
| Block 0: one step from $`[10, 5, 0.1]`$ with $`j = 1`$, by hand from cell 1 | `[10.05000517, 5.00105, 0.11]` | `[10.05000517, 5.00105, 0.11]` | Yes |
| Block 1: mean against the information form (Section 15.2.1), 200 random systems | relative error < 1e-9 | 1.07e-13 | Yes |
| Block 1: covariance against the information form, 200 random systems | relative error < 1e-9 | 1.37e-13 | Yes |
| Block 1: covariance against the Joseph form (Section 15.3.7) | relative error < 1e-9 | 2.69e-14 | Yes |
| Block 1: two scalar sensors with a prior (Example 15.2.1) | mean 6.675159, variance 0.229299 | mean 6.675159, variance 0.229299 | Yes |
| Block 1: fused variance below each sensor variance (Example 15.2.1) | < min(4.0, 0.25) | 0.229299 | Yes |
| Block 1: `C = 0` returns the pure prediction | equal | equal | Yes |
| Block 1: half the standard deviation gives 4 times the gain (Section 15.2.1) | 4.0 | 4.000000 | Yes |
| Block 1: mean NEES at steps 50, 200, 400, 775; IMU + lidar, 2000 runs | inside [2.823, 3.184] ($`\chi^2`$, 99.9 %) | 3.010, 3.092, 3.044, 3.026 | Yes |
| Block 1: mean NEES at steps 50, 200, 400, 775; bias state, 2000 runs | inside [3.795, 4.211] ($`\chi^2`$, 99.9 %) | 3.944, 4.041, 4.004, 3.999 | Yes |
| Block 1: final covariance is symmetric and positive definite | asymmetry < 1e-12, smallest eigenvalue > 0 | 6.66e-16, 8.06e-05 | Yes |
| Block 2: `C`, `R` and observability rank | `[[0, 0, 1]]`, `[[0.0625]]`, rank 1 of 3 | same | Yes |
| Block 2: IMU alone without noise, position error at the last step | $`10 + 5t = 48.75`$ m within 0.1 m | 48.750 m | Yes |
| Block 2: notebook RMSE against the root mean square of $`10 + 5t`$ | 31.43 m within 2 % | 31.800 m | Yes |
| Block 3: `C`, `R` and observability rank | rows $`a`$, $`p`$; diag(0.0625, 25); rank 3 of 3 | same | Yes |
| Block 4: `C`, `R`; the biased entry of `z` is a position row | rows $`a`$, $`p`$, $`p`$; diag(0.0625, 25, 25); row 3 = `[1, 0, 0]` | same | Yes |
| Block 4: equal variances give equal gain columns for lidar and GNSS | max difference < 1e-12 | 1.11e-16 | Yes |
| Block 4: a 10 m bias with no bias state shifts the position by half the bias | 5.0 m within 0.1 m from $`t = 2`$ s | 5.000 m to 5.004 m | Yes |
| Block 4: Monte Carlo mean position error against the noise-free response | 4.941 m within 0.05 m | 4.938 m | Yes |
| Block 5: the five matrices against `block_diag`, `vstack` and the written `C'` | equal | equal | Yes |
| Block 5: observability rank, bias state | 4 of 4 | 4 of 4 | Yes |
| Block 5: observability rank without the lidar | 3 of 4 | 3 of 4 | Yes |
| Block 5: bias estimate at the last step in cell 16 (GNSS offset 20 m) | 19.875 m (noise-free response) | mean 19.873 m, spread 0.259 m | Yes |
| Block 5: bias estimate when the bias enters one time (`bias=None`) | 9.939 m (noise-free response) | mean 9.937 m, spread 0.259 m | Yes |
| Block 5: bias estimate of the plotted run in cell 16 | 20 m within 1.01 m (4 filter standard deviations) | 20.142 m | Yes |
| The five printed RMSE values | 33.000, 31.800, 0.935, 4.834, 0.917 | same | Yes |
| A copy of `simulate` in the check script reproduces the notebook | 0.935264 | 0.935264 | Yes |
| Done when (TEACHING.md, D4): IMU + lidar better than lidar alone, all steps | gain > 0, more than 3 s.e. | 0.911 m against 0.922 m, 8.1 s.e. | Yes |
| Done when (D4): IMU + lidar better than IMU alone, all steps | gain > 0, more than 3 s.e. | 0.911 m against 31.384 m, 169.6 s.e. | Yes |
| Done when (D4): bias-state fusion better than lidar alone, from $`t = 2`$ s | gain > 0, more than 3 s.e. | 0.557 m against 0.715 m, 36.9 s.e. | Yes |
| Done when (D4): bias-state fusion better than IMU alone, from $`t = 2`$ s | gain > 0, more than 3 s.e. | 0.557 m against 35.267 m, 161.6 s.e. | Yes |
| Done when (D4): bias-state fusion better than GNSS alone (10 m bias), from $`t = 2`$ s | gain > 0, more than 3 s.e. | 0.557 m against 9.995 m, 1097 s.e. | Yes |
| Bias-state fusion better than IMU + lidar, from $`t = 2`$ s | gain > 0, more than 3 s.e. | 0.557 m against 0.694 m, 32.4 s.e. | Yes |
| RMSE order: three sensors, no bias < IMU + lidar < three sensors, bias, no bias state | true | 0.731 < 0.911 < 4.903 | Yes |
| Filter variance of $`p`$: IMU + lidar < lidar alone at each of 775 steps | true | ratio 0.9328 at the last step | Yes |
| Filter variance of $`p`$: bias-state fusion < IMU + lidar at each of 775 steps | true | largest ratio 0.9279 | Yes |
| Lidar + GNSS with equal variance equal one sensor with half the variance (Example 15.2.1) | covariances equal, < 1e-9 | 9.99e-16 | Yes |

How to read three of the checks:

1. NEES is $`(\boldsymbol{x} - \boldsymbol{\mu})^{\top}\Sigma^{-1}(\boldsymbol{x} - \boldsymbol{\mu})`$. Its mean is the state dimension if the covariance is honest.
   The check draws the true start state from the prior and uses fresh measurements. A wrong gain or covariance fails this check.

NEES measures the squared error of the filter in units of its own covariance.

```math
\text{NEES} = \textcolor{#bd601c}{(\boldsymbol{x} - \boldsymbol{\mu})}^{\top}\textcolor{#bd601c}{\Sigma^{-1}}(\boldsymbol{x} - \boldsymbol{\mu})
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{(\boldsymbol{x} - \boldsymbol{\mu})} &\quad \textcolor{#bd601c}{\textbf{estimation error}\text{: true state minus the filter mean}}
\\ \textcolor{#bd601c}{\Sigma^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse filter covariance}\text{: divides the error by the claimed doubt}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/05_gaussians.py`](../../interactive_math/foundations/05_gaussians.py).

2. The bias estimate is 19.875 m, not 20 m. The prior $`\mathcal{N}(0, 10)`$ pulls the estimate toward 0.
   Rule of thumb: pull $`\approx`$ offset $`\cdot\ \Sigma_{bb}(\text{end})/\Sigma_{bb}(0) = 20 \cdot 0.0064 = 0.128`$ m.
3. The filter is linear. The mean of its error is therefore the response of the filter to data with no noise.

One result is not as clear as the notebook print suggests. Cell 16 prints `-1.99%` against IMU + lidar, from 10 runs.
With 1000 runs the bias-state fusion is 1.9 % worse over all steps: 0.928 m against 0.911 m ($`-2.8`$ s.e.).
The cause is the first 0.5 s. The total GNSS offset of 20 m is 6.3 standard deviations of the bias prior ($`\sqrt{10} = 3.16`$ m).

| Time window | IMU + lidar | Bias state, cell 16 (offset 20 m) | Bias state, bias one time (offset 10 m) |
|---|---|---|---|
| 0 to 0.5 s | 2.132 m | 2.896 m | 2.063 m |
| 0.5 to 1 s | 1.131 m | 0.786 m | 0.793 m |
| 1 to 2 s | 0.865 m | 0.674 m | 0.660 m |
| 2 to 7.75 s | 0.715 m | 0.573 m | 0.570 m |
| All steps (mean of the RMSE of each run) | 0.911 m | 0.928 m | 0.774 m |

After the filter has learned the bias, the fusion is 20 % better than IMU + lidar.
With the bias added one time, the fusion is 15 % better over all steps.

## What to look at in the output

Executed copy: `pora_solutions/_executed/ch15/exercises/kalman_sensor_fusion.ipynb`.
Plots as PNG: `pora_solutions/_notes/_review/ch15-kalman-sensor-fusion/executed_cell8_0.png` and the files for cells 10, 12, 14 and 16.

| Cell | Printed | Plot: what you must see | Why it shows success |
|---|---|---|---|
| 8, no sensor | observable `False`, RMSE 33.000 | The position estimate stays near 0. The true position goes to 65 m. The acceleration estimate is parallel to the truth, 0.1 below. | The filter only predicts. It keeps all three start errors. |
| 10, IMU | observable `False`, RMSE 31.800, change $`-3.64`$ % | The acceleration estimate joins the truth in about 1 s. Position and velocity stay wrong. | The IMU repairs only $`a`$. Acceleration alone cannot give the position. |
| 12, IMU + lidar | observable `True`, RMSE 0.935, change $`-97.17`$ % | The position estimate jumps to the truth in the first steps. The velocity estimate needs about 1.5 s. | Fusion of two sensors makes the whole state observable. |
| 14, + GNSS with bias | RMSE 4.834, change $`+416.90`$ % against IMU + lidar | The position estimate is parallel to the truth, about 5 m above it. | Half of the 10 m bias goes into the estimate: 4.872 m in this run. |
| 16, bias state | observable `True`, RMSE 0.917, changes $`-1.99`$ % and $`-81.04`$ % | The position estimate is on the truth again. Second plot: the bias estimate rises to 20 m in about 0.5 s. | The filter separates the bias from the position. See the note below for the 20 m. |

Three facts to read from the output:

1. The bias plot of cell 16 shows "true" at 10 m and "est" at 20 m. The estimate is correct.
   The GNSS reading holds 10 m from the state `x0_aug` and 10 m from the argument `bias`.
   The estimate of the plotted run is 20.142 m at the last step. With `bias=None` the estimate goes to 10 m.
2. Do not read the `-1.99%` as a proof. It comes from 10 runs, and its sign changes with more runs.
   The stable result is the RMSE from $`t = 2`$ s: 0.557 m with the bias state, 0.694 m for IMU + lidar.
3. The velocity plot is noisy in all cells. The process noise `Q` acts only on the velocity (0.01 for each step).
   No sensor measures the velocity. The filter must derive it from the change of the position.

The printed RMSE is a weak test. Three wrong solutions give a number that looks good:

| Wrong solution | Printed RMSE | Why the number does not show the error |
|---|---|---|
| `R = np.diag([std_imu, std_lidar])` in Block 3 | 0.571 m (correct: 0.911 m) | `simulate` draws the sensor noise from the same wrong `R`. The lidar noise becomes smaller. |
| `B = 0` in Block 0 | 0.910 m | `simulate` moves the true car with the same wrong `B`. |
| Row order lidar, GNSS, IMU in Block 4 | 3.109 m (correct: 4.903 m) | The bias lands on the IMU. The number looks better, but the acceleration is wrong by 10 m/s². |

The values in this table are means over 1000 runs. Use the check script, not only the print, to test your blocks.

## Run time

| Run | Time |
|---|---|
| `tools/pora_check.py --work pora_solutions run-one ch15/exercises/kalman_sensor_fusion.ipynb`, first run | 39.5 s |
| Same command, later runs | 14.7 s to 18.0 s |
| `check_fusion.py` | about 30 s |

The notebook has no training. It uses the CPU only.

The tool sets `MPLBACKEND=Agg` by default. The executed copy then has no plot.
This command keeps the plots in the executed copy:

```bash
# Run from the repository root.
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch15/exercises/kalman_sensor_fusion.ipynb --timeout 3000
```

## Link to the SO-101 pipeline

TEACHING.md, step D4, names bias and delay as the two main gaps between simulation and the real arm.
The file `third_party/mujoco_playground/mujoco_playground/tasks/manipulation/pick_cube/so101/task.py` simulates both.
It adds a constant bias to `joint_pos` (uniform, $`\pm 0.01`$) and to `ee_pos` (uniform, $`\pm 0.0025`$) for each scenario.
It also sets `control_delay` with `delay=(0.000, 0.004)`. Blocks 4 and 5 show why an unknown bias needs a model.
