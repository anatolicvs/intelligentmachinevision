# ch12-kalman-filter

Solved notebook: `pora_solutions/ch12/exercises/kalman_filter.ipynb` (Problem 1 of chapter 12, two blocks).
Sources: the notebook text, the raw chapter `third_party/_web/pora/approximate-filters.md`, the digest `third_party/_digests/pora/approximate-filters.md`.

## The idea

Four landmarks stand still. A noisy sensor reads the 8 landmark coordinates 75 times.
The Kalman filter keeps a best guess (the mean) and a size of doubt (the covariance).
For each reading it first predicts. The landmarks do not move, so the prediction is the old guess.
Then it corrects: it moves the guess a fraction $`K`$ of the way toward the reading.
The fraction $`K`$ is the Kalman gain. It is large when the guess is uncertain and small when the sensor is noisy.
Each reading makes the doubt smaller, so the gain falls and the guess settles on the true position.

| Term | Meaning in this note |
|---|---|
| state | The 8 landmark coordinates $`[x^{m_1}, y^{m_1}, \ldots, x^{m_4}, y^{m_4}]`$. The filter estimates this vector. |
| belief | The mean `mean` (shape `(8,)`) and the covariance `cov` (shape `(8, 8)`) of the state. |
| prediction | The belief after the motion model and before the measurement: `pred_mean`, `pred_cov`. |
| innovation | The measurement minus the predicted measurement: `z - C @ pred_mean`. |
| gain | The Kalman gain `K`. It maps the innovation to a correction of the mean. |
| filter step | One call of `kalman_filter_update`: one prediction and one correction. |

```mermaid
flowchart LR
    P["belief at t-1<br/>prior_mean, prior_cov"] -->|"A, Q"| Q1["prediction<br/>pred_mean, pred_cov"]
    Z["measurement z"] --> I["innovation<br/>z - C pred_mean"]
    Q1 --> I
    Q1 -->|"C, R"| K["S, then gain K"]
    I --> U["belief at t<br/>mean, cov"]
    K --> U
    U -->|next filter step| P
```

Two facts about the notebook code. Read them before you compare your numbers.

| Fact | Where | Effect |
|---|---|---|
| The robot path is not an input of the filter. | Cell 3 computes `xr`. Only the plot of cell 11 uses it. | The motion model of the filter is the motion of the landmarks, not of the robot. |
| The start covariance is `0.5 * I`, but the start error has the variance 0.25. | Cell 7: `cov_kf[0] = init_mean_std * np.eye(8)` | The filter starts with too much doubt. The effect at the last step is 0.3 % of the variance. |

## Blocks

### Block 0: matrices `A` and `C` (Exercise 1.1)

| Item | Content |
|---|---|
| What the exercise asks | Define the state transition matrix `A` and the observation matrix `C`. Name the state that the filter estimates. |
| Approach | Write the two model equations for this problem. The landmarks do not move: $`\boldsymbol{x}_t = \boldsymbol{x}_{t-1}`$. The sensor reads the state: $`\boldsymbol{z}_t = \boldsymbol{x}_t + \boldsymbol{\delta}_t`$. Compare with the general form. |
| Key formula | $`\boldsymbol{x}_t = A_t\boldsymbol{x}_{t-1} + B_t\boldsymbol{u}_t + \boldsymbol{\epsilon}_t`$ (Equation 12.3) and $`\boldsymbol{z}_t = C_t\boldsymbol{x}_t + \boldsymbol{\delta}_t`$ (Equation 12.4), both in Section 12.2. |
| Result | $`A = I_8`$, $`C = I_8`$. There is no control input, so $`B\boldsymbol{u} = 0`$. The state is the vector of the 8 landmark coordinates. |
| Chapter section | Section 12.2 for the model. Problem 1 of the chapter exercises says "stationary" and $`\boldsymbol{z}_t = \boldsymbol{x}_t`$. |

The motion model (Equation 12.3) gives the next state from the old state.
The measurement model (Equation 12.4) maps the state to the measurement.
The filter predicts with the first model and corrects with the second.

```math
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_t} &= \textcolor{#7d6cc4}{A_t}\textcolor{#3078db}{\boldsymbol{x}_{t-1}} + B_t\boldsymbol{u}_t + \textcolor{#bd601c}{\boldsymbol{\epsilon}_t}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &= \textcolor{#7d6cc4}{C_t}\textcolor{#3078db}{\boldsymbol{x}_t} + \textcolor{#bd601c}{\boldsymbol{\delta}_t}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_t} &\quad \textcolor{#3078db}{\textbf{state}\text{: what the filter estimates, here 8 coordinates}}
\\ \textcolor{#7d6cc4}{A_t} &\quad \textcolor{#7d6cc4}{\textbf{state transition matrix}\text{: moves the state one step, here }I_8}
\\ \textcolor{#bd601c}{\boldsymbol{\epsilon}_t} &\quad \textcolor{#bd601c}{\textbf{process noise}\text{: motion error with covariance }Q_t\text{, here }0}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: the 8 values that the sensor reads}}
\\ \textcolor{#7d6cc4}{C_t} &\quad \textcolor{#7d6cc4}{\textbf{observation matrix}\text{: maps the state to the measurement, here }I_8}
\\ \textcolor{#bd601c}{\boldsymbol{\delta}_t} &\quad \textcolor{#bd601c}{\textbf{measurement noise}\text{: sensor error with covariance }R_t\text{, here }0.25\,I}
\end{aligned}
```

Common mistakes:

| Mistake | Effect |
|---|---|
| You put the robot pose into the state. | The state then has 11 entries. `Q`, `R` and the simulation of cell 7 expect 8. |
| You put the robot motion model into `A`. | The landmarks would move in the filter. The notebook text warns about this in cell 2. |
| You write `C` as a 2 x 8 matrix for one landmark. | The sensor reads all 4 landmarks in each step. `z` has 8 entries. |

### Block 1: `kalman_filter_update` (Exercise 1.2)

| Item | Content |
|---|---|
| What the exercise asks | One filter step. Inputs: the mean and the covariance at $`t-1`$, the measurement `z`. Outputs: the mean and the covariance at $`t`$. |
| Approach | Follow Algorithm 1 line by line: prediction, innovation, gain, correction of the mean, correction of the covariance. The function reads `A`, `C`, `Q`, `R` as global names. |
| Chapter section | Section 12.2.1, Algorithm 1 "Kalman Filter (linear-Gaussian)". |

Key formulas, in the order of the code:

| Step | Formula (Algorithm 1) | Code |
|---|---|---|
| Predict the mean | $`\bar{\boldsymbol{\mu}}_t = A\boldsymbol{\mu}_{t-1}`$ (the term $`B\boldsymbol{u}_t`$ is zero) | `pred_mean = A @ prior_mean` |
| Predict the covariance | $`\bar{\Sigma}_t = A\Sigma_{t-1}A^{\top} + Q`$ | `pred_cov = A @ prior_cov @ A.T + Q` |
| Innovation | $`\tilde{\boldsymbol{z}}_t = \boldsymbol{z}_t - C\bar{\boldsymbol{\mu}}_t`$ | `innovation = z - C @ pred_mean` |
| Innovation covariance | $`S_t = C\bar{\Sigma}_tC^{\top} + R`$ | `S = C @ pred_cov @ C.T + R` |
| Gain | $`K_t = \bar{\Sigma}_tC^{\top}S_t^{-1}`$ | `K = pred_cov @ C.T @ np.linalg.inv(S)` |
| Correct the mean | $`\boldsymbol{\mu}_t = \bar{\boldsymbol{\mu}}_t + K_t\tilde{\boldsymbol{z}}_t`$ | `mean = pred_mean + K @ innovation` |
| Correct the covariance (Joseph form) | $`\Sigma_t = (I - K_tC)\bar{\Sigma}_t(I - K_tC)^{\top} + K_tRK_t^{\top}`$ | `cov = (I - K @ C) @ pred_cov @ (I - K @ C).T + K @ R @ K.T` |

One filter step predicts the belief with the motion model and then corrects it with the reading.
The gain weighs the predicted doubt against the sensor noise.

```math
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &= A\boldsymbol{\mu}_{t-1}, \quad \bar{\Sigma}_t = A\Sigma_{t-1}A^{\top} + \textcolor{#bd601c}{Q}
\\ \textcolor{#c05192}{K_t} &= \bar{\Sigma}_tC^{\top}S_t^{-1}, \quad S_t = C\bar{\Sigma}_tC^{\top} + \textcolor{#bd601c}{R}
\\ \boldsymbol{\mu}_t &= \bar{\boldsymbol{\mu}}_t + K_t\textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t}, \quad \tilde{\boldsymbol{z}}_t = \textcolor{#168874}{\boldsymbol{z}_t} - C\bar{\boldsymbol{\mu}}_t
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{\mu}}_t} &\quad \textcolor{#3078db}{\textbf{predicted mean}\text{: the guess before the reading}}
\\ \textcolor{#bd601c}{Q} &\quad \textcolor{#bd601c}{\textbf{process noise covariance}\text{: adds motion doubt, here }0}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{Kalman gain}\text{: fraction of the innovation that is applied}}
\\ \textcolor{#bd601c}{R} &\quad \textcolor{#bd601c}{\textbf{measurement noise covariance}\text{: sensor doubt, here }0.25\,I}
\\ \textcolor{#bd601c}{\tilde{\boldsymbol{z}}_t} &\quad \textcolor{#bd601c}{\textbf{innovation}\text{: reading minus predicted reading}}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: the 8 values that the sensor reads}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../interactive_math/robotics/06_kalman_1d.py).

Why the Joseph form. Algorithm 1 uses it "for numerical stability".
Section 12.2.2 derives the shorter form $`\Sigma_t = \bar{\Sigma}_t - K_tC\bar{\Sigma}_t`$. Both forms give the same matrix for the correct gain.
The Joseph form is a sum of two products of the type $`M P M^{\top}`$. Rounding errors cannot make such a sum asymmetric or negative.

What the formulas become in this notebook. With $`A = C = I`$ and $`Q = 0`$, each coordinate is a scalar problem.
The numbers below follow from the formulas above with $`\Sigma_0 = 0.5`$ and $`R = 0.25`$. The check script confirms them.

| Quantity | Closed form | Step 1 | Step 10 | Step 75 |
|---|---|---|---|---|
| Variance $`\Sigma_t`$ | $`1/(2 + 4t)`$ | 0.1667 | 0.0238 | 0.00331 |
| Gain $`K_t`$ | $`2/(2t + 1)`$ | 0.6667 | 0.0952 | 0.01325 |
| Mean $`\mu_t`$ | $`(2\mu_0 + 4\sum_{i \le t} z_i)/(2 + 4t)`$ | | | |

The mean is a weighted average of the start guess and all readings. This is the "product of Gaussians" property of Section 12.1.
The variance falls like $`1/t`$, so the standard deviation falls like $`1/\sqrt{t}`$: 4 times more readings halve the error.

Common mistakes:

| Mistake | Effect | Does the notebook plot show it? |
|---|---|---|
| The innovation has the wrong sign: `C @ pred_mean - z`. | The mean moves away from the measurement. The final RMSE is 25. | Yes. The estimates leave the plot. |
| `S` has no `R`: `S = C @ pred_cov @ C.T`. | The gain is 1. The filter copies each reading and does not average. Final RMSE 0.45. | Yes. The estimates stay noisy. |
| The gain uses `np.linalg.inv(R)` in place of `np.linalg.inv(S)`. | The first gain is 2. The numbers overflow to `nan`. | Yes. |
| The function returns `pred_cov` as `cov`. | The doubt stays at 0.5. The gain stays at 2/3. Final RMSE 0.39. | Yes. The ellipses do not shrink. |
| The prediction has no `Q`. | No effect here, because `Q = 0`. The error appears only with another model. | No. |
| The prediction uses `A.T @ prior_cov @ A`. | No effect here, because `A = I`. | No. |
| `K = pred_cov @ C.T / S`. | This divides element by element. The zero entries of `S` give 0/0, so the mean is `nan`. | Yes. The plot is empty. |

The rows with "No." are the reason for Part B of the check script. It tests the function with matrices that are not the identity.

## Verification

Check script: `pora_solutions/_notes/_review/ch12-kalman-filter/check_kalman_filter.py`. It runs the code cells of the solved notebook itself.
It compares them with references that do not use the solution code. Run it from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch12-kalman-filter/check_kalman_filter.py
```

Result: `42 of 42 checks pass`. The table shows the main checks.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook runs with `run-one` | `"ok": true`, 2 of 2 blocks filled | `"ok": true`, `"filled": 2` | Yes |
| Text outside the blocks equals upstream `third_party/pora-exercises` | identical, 13 cells | identical, 13 cells | Yes |
| Block 0: `A` and `C` | 8 x 8 identity | 8 x 8 identity | Yes |
| Block 1: result shapes | `(8,)` and `(8, 8)` | `(8,)` and `(8, 8)` | Yes |
| Block 1: covariance against the closed form $`I/(2 + 4t)`$, all 75 steps | max error < 1e-12 | 2.78e-17 | Yes |
| Block 1: final variance | $`1/302 = 0.003311`$ | 0.003311 | Yes |
| Block 1: mean against the closed form, all 75 steps, replayed random numbers | max error < 1e-10 | 7.11e-15 | Yes |
| Block 1: implied gain against $`2/(2t + 1)`$, all steps | max error < 1e-9 | 2.99e-13 | Yes |
| Block 1: final mean against batch weighted least squares (`np.linalg.lstsq`) | max error < 1e-10 | 1.07e-14 | Yes |
| Block 1: covariance symmetric and positive definite at all steps | asymmetry 0, smallest eigenvalue > 0 | 0.0 and 0.003311 | Yes |
| Block 1: the function does not change its inputs | true | true | Yes |
| Block 1: sensor with huge noise ($`R = 10^{12} I`$), the mean stays at the prediction | change < 1e-9 | 5.5e-13 | Yes |
| Block 1: sensor with almost no noise ($`R = 10^{-12} I`$), the mean jumps to the measurement | distance < 1e-9 | 2.2e-12 | Yes |
| Block 1: `cv2.KalmanFilter`, constant-velocity model of Example 12.2.1 | max error < 1e-9 | 3.33e-16 | Yes |
| Block 1: `cv2.KalmanFilter`, random model with 5 states, 3 measurements, full `Q` and `R` | max error < 1e-9 | 1.51e-14 | Yes |
| Block 1: information form of Section 12.2.2, both models | max error < 1e-9 | 2.22e-16 and 4.41e-13 | Yes |
| Block 1: the mean is the minimum of the cost $`J_t`$ (Section 12.2.2), `scipy` BFGS, both models | max error < 1e-5 | 7.66e-09 and 8.85e-08 | Yes |
| Block 1: 3000 filter steps with `Q > 0`, covariance against the Riccati fixed point (`scipy.linalg.solve_discrete_are`) | max error < 1e-12 | 2.78e-16 | Yes |
| Block 1: 3000 filter steps with `Q > 0`, the covariance does not go to zero | smallest variance > 1e-4 | 0.01098 | Yes |
| Block 1: 2000 seeds, variance of the final error | 0.003300 within 5 % | 0.003268 | Yes |
| Block 1: 2000 seeds, mean of the final error (no bias) | absolute value < 0.002 | +0.00042 | Yes |
| Block 1: 2000 seeds, mean NEES | 7.974 within 0.3 | 7.896 | Yes |
| Block 1: 2000 seeds, true landmark inside the 95 % ellipse | 0.95 within 0.01 | 0.9510 | Yes |
| The factor 2.4477 of cell 11, squared, against `scipy.stats.chi2.ppf(0.95, 2)` | 5.9915 | 5.9912 | Yes |
| Six typical mistakes: each one fails one or more checks | 6 of 6 found | 6 of 6 found | Yes |
| Done when (TEACHING.md, D2): the estimates converge, RMSE over the 8 coordinates | end < start / 5 | start 0.4497, end 0.0700 | Yes |
| Done when (D2): each landmark is nearer at the end than at the start | 4 of 4 | 4 of 4 | Yes |
| Done when (D2): the ellipses shrink, radius at the plotted steps 0, 10, ..., 70 | strictly decreasing | 1.731, 0.378, 0.270, 0.222, 0.192, 0.172, 0.157, 0.146 | Yes |
| Done when (D2): ellipse radius at step 0 and step 70 | $`2.4477\sqrt{0.5} = 1.7308`$ and $`2.4477/\sqrt{282} = 0.1458`$ | 1.7308 and 0.1458 | Yes |
| True landmarks inside the final 95 % ellipse, notebook seed | 3 or 4 of 4 | 3 of 4 | Yes |

How to read five of the checks:

1. The closed form is exact for this notebook. It is also weak: it cannot see a missing `Q` or a wrong transpose of `A`.
   The comparison with `cv2.KalmanFilter` uses general matrices. It finds these two mistakes.
2. The information form computes $`\Sigma_t = (C^{\top}R^{-1}C + \bar{\Sigma}_t^{-1})^{-1}`$ with no gain and no $`S`$.
   It is a second path through Section 12.2.2 to the same belief.
3. NEES is $`(\boldsymbol{x} - \boldsymbol{\mu})^{\top}\Sigma^{-1}(\boldsymbol{x} - \boldsymbol{\mu})`$. Its mean is 8 for an honest covariance.
   The expected value here is 7.974, because the start covariance of cell 7 is too large.
4. Landmark 4 is outside its final ellipse in the notebook run (squared distance 7.28, limit 5.99).
   This is the random draw of the seed 123456, not an error of the filter. Section "What to look at" explains it.
5. The Riccati check uses two axes of Example 12.2.1 with `Q > 0`. The covariance then stops at a fixed value.
   `scipy` computes this value from the four matrices alone, with no filter loop.
   The check tests the prediction and the correction together over many filter steps.

## What to look at in the output

Executed copy with both plots: `pora_solutions/_executed/ch12/exercises/kalman_filter.ipynb`.
Plots as PNG: `pora_solutions/_notes/_review/ch12-kalman-filter/executed_cell9_0.png` and `executed_cell11_0.png`.
The notebook prints no number. The plots are the result.

| Cell | Plot: what you must see | Why it shows success |
|---|---|---|
| 9, left | Four red lines at $`x`$ = 0, 2, 8, 10. The blue dots start up to 0.76 away. From $`t = 2`$ s they stay within 0.38 of the lines. | The mean converges to the true coordinates. The largest error at the end is 0.154. |
| 9, right | Four red lines at $`y`$ = 0, 8, 2, 10 (landmarks 1 to 4). The blue dots settle in the same way. | Same result for the $`y`$ coordinates. |
| 9, both | The dots move less and less from step to step. | The gain falls from 0.667 to 0.013. A new reading changes the mean less and less. |
| 11 | One large circle (radius 1.73) around each start guess. Then 7 small circles, each smaller, near the blue landmark dot. | The covariance shrinks: radius 0.378 at step 10, 0.146 at step 70. |
| 11 | All ellipses are circles in data units. The two axes have different scales, so the circles look a little wide. | The covariance is $`\sigma^2 I`$. The filter has no reason to couple $`x`$ and $`y`$. |
| 11 | The blue robot path starts at (1, 1), inside the first large circle of landmark 1. It crosses the plot to (7.8, 10.4). No circle follows it. | The robot path is decoration. The filter does not use it. |

Numbers behind the plots (from the check script):

| Step | 0 | 1 | 5 | 10 | 25 | 50 | 75 |
|---|---|---|---|---|---|---|---|
| RMSE of the mean over the 8 coordinates | 0.450 | 0.385 | 0.239 | 0.180 | 0.140 | 0.088 | 0.070 |
| Standard deviation that the filter reports | 0.707 | 0.408 | 0.213 | 0.154 | 0.099 | 0.070 | 0.058 |

Start and end of the mean in the notebook run:

| Coordinate | $`x^{m_1}`$ | $`y^{m_1}`$ | $`x^{m_2}`$ | $`y^{m_2}`$ | $`x^{m_3}`$ | $`y^{m_3}`$ | $`x^{m_4}`$ | $`y^{m_4}`$ |
|---|---|---|---|---|---|---|---|---|
| True value | 0 | 0 | 2 | 8 | 8 | 2 | 10 | 10 |
| Mean at step 0 | 0.235 | -0.141 | 1.245 | 7.432 | 8.606 | 1.913 | 10.060 | 9.478 |
| Mean at step 75 | -0.075 | 0.019 | 1.993 | 7.926 | 7.944 | 1.978 | 9.846 | 9.978 |

One detail that can confuse you. In cell 9, the top row of dots in the left plot ($`x^{m_4} = 10`$) stays below the red line.
The gap is 0.31 at $`t = 2`$ s, 0.22 at $`t = 8`$ s and 0.15 at the end.
In cell 11, the small circles of landmark 4 (top right) lie left of the blue dot. The dot is outside them.
The filter is correct. The cause is the random noise of this seed:

| Fact | Value |
|---|---|
| Mean of the noise on $`x^{m_4}`$ over the first 30 readings | $`-0.282`$ |
| Standard deviation of such a mean for a correct sensor | $`0.5/\sqrt{30} = 0.091`$ |
| Plotted steps where landmark 4 is outside its 95 % ellipse | 6 of 8 |
| Share of 4000 random seeds with a landmark outside at 6 or more of the 8 plotted steps | 2.4 % |
| Share of seeds with a landmark outside at 1 or more plotted steps | 53.2 % |
| Share of all landmarks inside the final ellipse, 2000 seeds | 95.1 % |

With `Q = 0` the mean is a running average. An early error leaves slowly, so the errors at two steps are not independent.
A 95 % ellipse must miss the truth in 5 % of the cases. A filter that never misses reports too much doubt.

Teach-back questions. Answer them without the notebook, then compare.

| Question | Answer |
|---|---|
| Why does the gain fall over time? | $`K = \bar{\Sigma}/(\bar{\Sigma} + R)`$. $`\bar{\Sigma}`$ falls with each reading and $`R`$ stays, so $`K`$ falls. |
| What happens if the landmarks drift slowly but `Q` stays 0? | The gain goes to 0 and the filter stops listening. The estimate lags behind the truth. Set `Q > 0`. |
| What changes with `Q > 0`? | $`\bar{\Sigma} = \Sigma + Q`$ is never below $`Q`$. The gain is then never below $`Q/(Q + R)`$, so the filter continues to listen. |
| Which three properties of Gaussians make the filter exact? | Closure under affine transformation, sum, and product of densities (Section 12.1). |

## Run time

| Run | Time |
|---|---|
| `tools/pora_check.py --work pora_solutions run-one ch12/exercises/kalman_filter.ipynb --timeout 3000` | `"seconds"` field 3.9 s to 9.4 s, 9 s to 12 s wall time |
| `check_kalman_filter.py` | 37 s to 54 s |

The notebook has no training. It uses the CPU only.

The tool sets `MPLBACKEND=Agg` by default. The executed copy then has no plot.
This command keeps the plots in the executed copy. The executed copy in the repository comes from this command:

```bash
# Run from the repository root.
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch12/exercises/kalman_filter.ipynb --timeout 3000
```

## Link to the SO-101 pipeline

TEACHING.md, step D2, names the use: "A filter for the joint speed".
The real-arm driver `third_party/mujoco_playground/mujoco_playground/robots/so101/real/device.py` (line 178) computes `joint_vel` as a difference of two positions.
A 2-state Kalman filter per joint (Example 12.2.1: $`A = [[1, \Delta t], [0, 1]]`$, $`C = [1\ \ 0]`$) can replace this difference.
The function of Block 1 runs that model without a change: the check script tests it with these matrices.
