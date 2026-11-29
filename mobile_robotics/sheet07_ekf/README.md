# Sheet 07: Extended Kalman filter

## Overview

The extended Kalman filter (EKF) keeps the belief about the robot pose as one Gaussian.
A motion step moves the mean and spreads the covariance. A range reading to a known landmark pulls the mean and shrinks the covariance.
The robot motion and the range are not linear functions. So the EKF replaces each of them by its tangent at the current mean.
These tangents are the Jacobians $G_t$ and $H_t$. You derive both, write the two filter steps, and test each Jacobian against finite differences.

| Item | Value |
|---|---|
| Sheet | `sheet07.pdf`, pages 1 and 2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture decks | `10-kalman` p7-8 (linear maps of Gaussians), p11 (system), p12 (1D update), p22 (algorithm). `11-ekf` p9 (Taylor), p18 (algorithm), p21-23 (EKF localization). `06-motion-models` p11 (odometry model). |
| Official solution | `files/exercises/solutions/07/sheet07sol.pdf`, 7 pages (private) |
| Course framework | `extracted/kf_framework/`: `kalman_filter.py` (Python 2, not run here) and the data `world.dat`, `sensor_data.dat` |
| Your file | [`exercise.py`](exercise.py): 5 functions to fill in |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): data, filter loop, simulator, metrics, plots |
| Related code in this repository | EKF localization with a velocity model: [`pora_solutions/ch13/exercises/ekf_localization.ipynb`](../../pora_solutions/ch13/exercises/ekf_localization.ipynb) cells c5, c7. A 7-state EKF with bias states: [`isaac-sim/lime_lab/sensor_fusion.py`](../../isaac-sim/lime_lab/sensor_fusion.py) line 52 `BiasAwareLimeEKF`. EKF-SLAM: [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md). |
| Time | About 2 hours |
| After this sheet | You can derive a Jacobian, check it with finite differences, run an EKF, and test its consistency with NEES. |

```mermaid
flowchart LR
    B0["belief N(mu, Sigma)<br/>at t-1"] --> P["prediction<br/>mu_bar = g(u, mu)<br/>Sigma_bar = G Sigma G^T + Q"]
    U["odometry u_t<br/>(rot1, trans, rot2)"] --> P
    P --> C["correction<br/>K = Sigma_bar H^T (H Sigma_bar H^T + R)^-1<br/>mu = mu_bar + K (z - h(mu_bar))"]
    Z["ranges z_t to known landmarks"] --> C
    C --> B1["belief N(mu, Sigma)<br/>at t"]
    B1 --> B0
```

### Noise names: Q and R

This course and Thrun's book "Probabilistic Robotics" use the two letters for opposite jobs.
FACT_SHEET.md section 4 of the private copy records the swap. The decks themselves are not consistent either:

| Source | Motion noise | Measurement noise |
|---|---|---|
| `10-kalman` p11 and p22, `11-ekf` p18, p21 and p23, sheet 07 p2 | $Q_t$ | $R_t$ |
| `13-slam` p17 (the Kalman filter again, inside the SLAM deck) | $R_t$ | $Q_t$ |
| Thrun, Burgard, Fox, "Probabilistic Robotics" | $R_t$ | $Q_t$ |
| Sheet 09 eq. (2) and `fastSLAM_algorithm.pdf` p2-4 | $\alpha_1..\alpha_4$ | $Q_t$ |
| This lesson's code | `motion_cov` | `range_var` (so $R_t$ = `range_var` $\cdot I$) |

This README follows sheet 07: $Q_t$ is the motion noise and $R_t$ is the measurement noise.

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Private course copy | Optional. One test and part 2 of `run.py` read the course data. Without the copy they skip. |
| Background | The Kalman filter of deck 10. The odometry model of deck 06 p11 (sheet 04 of this course). |
| Reused code | `fundamentals/landmark_slam/`: the course data reader, the odometry model $g$, the simulator, NEES. See the header of [`helpers.py`](helpers.py). |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 07
pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 13 open tests.
The second command runs your filter on the course data and on 10 simulated runs. It writes figures with the suffix `_exercise`.
Without `--quick`, `run.py` uses 100 simulated runs (about 30 s).

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1: the Gaussians of the EKF, and KF against EKF

The Bayes filter works with three densities: the motion model, the sensor model and the belief.
The EKF makes all three Gaussian (sheet07.pdf p1, Ex 1 (a)):

$$
p(x_t \mid u_t, x_{t-1}) = \mathcal{N}\big(x_t;\ g(u_t, x_{t-1}),\ Q_t\big), \qquad
p(z_t \mid x_t) = \mathcal{N}\big(z_t;\ h(x_t),\ R_t\big), \qquad
bel(x_t) = \mathcal{N}(x_t;\ \mu_t,\ \Sigma_t)
$$

The first two are exact Gaussians in $x_t$ only for linear $g$ and $h$. The EKF uses $g$ and $h$ at the mean and their Jacobians around it (deck 11 p9).
So the EKF belief is an approximation (solution 07 p1).

| Symbol | Meaning | Why the filter needs it |
|---|---|---|
| $\mu_t$ | Mean of the belief: the best guess of $(x, y, \theta)$. | It is the estimate. |
| $\Sigma_t$ | Covariance of the belief, 3x3. | It says how sure the filter is. It sets the gain. |
| $g(u_t, x_{t-1})$ | Motion model: the new pose from the old pose and the odometry. | It predicts the mean. |
| $G_t$ | Jacobian $\partial g / \partial x_{t-1}$ at $\mu_{t-1}$. | It moves the covariance through the motion. |
| $h(x_t)$ | Sensor model: the expected reading at pose $x_t$. | It predicts the reading. |
| $H_t$ | Jacobian $\partial h / \partial x_t$ at $\bar\mu_t$. | It maps the pose covariance into the space of the readings. |
| $Q_t$ | Covariance of the motion noise (this course). | Wheels slip. A prediction without noise would be over-confident. |
| $R_t$ | Covariance of the measurement noise (this course). | A sensor is never exact. |
| $K_t$ | Kalman gain. | It weighs the reading against the prediction. |

| Step | KF (deck 10 p22) | EKF (deck 11 p18) |
|---|---|---|
| Predicted mean | $\bar\mu_t = A_t\mu_{t-1} + B_t u_t$ | $\bar\mu_t = g(u_t, \mu_{t-1})$ |
| Predicted covariance | $\bar\Sigma_t = A_t\Sigma_{t-1}A_t^\top + Q_t$ | $\bar\Sigma_t = G_t\Sigma_{t-1}G_t^\top + Q_t$ |
| Gain | $K_t = \bar\Sigma_t C_t^\top(C_t\bar\Sigma_t C_t^\top + R_t)^{-1}$ | $K_t = \bar\Sigma_t H_t^\top(H_t\bar\Sigma_t H_t^\top + R_t)^{-1}$ |
| Corrected mean | $\mu_t = \bar\mu_t + K_t(z_t - C_t\bar\mu_t)$ | $\mu_t = \bar\mu_t + K_t(z_t - h(\bar\mu_t))$ |
| Corrected covariance | $\Sigma_t = (I - K_t C_t)\bar\Sigma_t$ | $\Sigma_t = (I - K_t H_t)\bar\Sigma_t$ |
| Optimal? | Yes, for linear models with Gaussian noise (deck 10 p27) | No. It is exact only for linear models (deck 11 p27). |

The two filters differ in two lines: the predicted mean and the predicted reading use $g$ and $h$ themselves. Everywhere else the Jacobians take the place of $A_t$ and $C_t$.

**Analogy.** A map of a hilly road. The KF knows the road is straight. The EKF puts a ruler on the road at your position. For one step, the ruler is the road.

**Do.** Fill in `kalman_correct(mu_bar, sigma_bar, nu, H, R)`: the gain, mean and covariance lines. Both filters use it.
The trap: one reading gives a 1D row for `H`. Make it 2D first.

**Observe.** `test_ex1_correction_in_1d_is_a_weighted_mean` checks deck 10 p12: in 1D the new mean is the variance-weighted mean of prediction and reading.
`test_ex1_correction_equals_the_information_form_for_a_linear_model` checks a second algebra: $\Sigma^{-1} = \bar\Sigma^{-1} + C^\top R^{-1} C$.

**Teach back.** A friend says that the EKF is a new filter. Which two lines of the KF change, and which matrices take the place of $A_t$ and $C_t$?

**Gap check.** Reread deck 11 p18: the slide puts both algorithms side by side. For the weighted mean, reread deck 10 p12.

### Ex 2: the prediction step and its Jacobian $G_t$

The odometry model moves the pose by a turn, a straight drive and a second turn (deck 06 p11):

$$
g(x_{t-1}, u_t) =
\begin{pmatrix} x + \delta_{trans}\cos(\theta + \delta_{rot1}) \\ y + \delta_{trans}\sin(\theta + \delta_{rot1}) \\ \theta + \delta_{rot1} + \delta_{rot2} \end{pmatrix}
$$

Differentiate each row by $x$, $y$ and $\theta$ and evaluate at the old mean $\mu_{t-1}$ (sheet07.pdf p2, Ex 2 (a)):

$$
G_t = \frac{\partial g}{\partial x_{t-1}}\bigg|_{\mu_{t-1}} =
\begin{pmatrix} 1 & 0 & -\delta_{trans}\sin(\mu_\theta + \delta_{rot1}) \\ 0 & 1 & \delta_{trans}\cos(\mu_\theta + \delta_{rot1}) \\ 0 & 0 & 1 \end{pmatrix}
$$

The first two columns form an identity block: $x$ and $y$ enter $g$ linearly. Only the heading couples into the position.
The prediction is then $\bar\mu_t = g(\mu_{t-1}, u_t)$ and $\bar\Sigma_t = G_t\Sigma_{t-1}G_t^\top + Q_t$ with $Q_t = \mathrm{diag}(0.2, 0.2, 0.02)$ (sheet07.pdf p2, Ex 2 (b)).

**Analogy.** Walk 1 m with closed eyes after a turn. An error of a few degrees in the turn becomes a sideways error at the end. A longer walk turns the same error into a larger sideways error. The third column of $G_t$ holds exactly this factor $\delta_{trans}$.

**Do.** Fill in `motion_jacobian(mu, u)` and `prediction_step(mu, sigma, u, motion_cov)`. `helpers.motion` is $g$.
The trap: evaluate $G_t$ at the old mean. After the move, the heading is $\theta + \delta_{rot1} + \delta_{rot2}$, and $G_t$ would use the wrong angle.

**Observe.** `run.py` compares $G_t$ with central differences at 1000 random poses and odometry values. The largest difference is $7.5 \times 10^{-10}$ (source: [`figures/results.json`](figures/results.json), `jacobian_check`).
`test_ex2_motion_jacobian_matches_the_landmark_slam_lesson` finds the same $G$ in `fundamentals/landmark_slam/models.py` line 62.
`test_ex2_prediction_matches_a_monte_carlo_cloud` moves 40,000 samples through $g$ and compares their covariance with $\bar\Sigma_t$.

**Teach back.** Why is the upper-left 2x2 block of $G_t$ the identity matrix? What would change for a robot that can drive sideways?

**Gap check.** Reread deck 11 p9 (first-order Taylor expansion) and p21 (the same Jacobian for the velocity model).

### Ex 3: the correction step with a range-only sensor and its Jacobian $H_t$

The sensor of this sheet measures only the distance to a known landmark $l = (l_x, l_y)$:

$$
h(x_t, l) = \sqrt{(l_x - x)^2 + (l_y - y)^2}, \qquad
H_t = \frac{\partial h}{\partial x_t}\bigg|_{\bar\mu_t} = \begin{pmatrix} \dfrac{\bar\mu_x - l_x}{h(\bar\mu_t, l)} & \dfrac{\bar\mu_y - l_y}{h(\bar\mu_t, l)} & 0 \end{pmatrix}
$$

$k$ readings stack into a $k \times 3$ matrix $H_t$ and $R_t = 0.5\,I_k$ (sheet07.pdf p2, Ex 3).
The position part of each row is the unit vector from the landmark to the robot. The heading column is zero: a range does not depend on the heading.
Still the filter learns the heading. After a move, $G_t$ correlates the heading with the position. The gain uses this correlation (solution 07 p5).

**Analogy.** Radio towers. One distance puts you on a circle around a tower. Two distances leave two points. The towers never tell you where you look, but your past steps do.

**Do.** Fill in `range_jacobian(mu, landmarks)` and `correction_step(mu_bar, sigma_bar, ids, ranges, landmarks, range_var)`. Use your `kalman_correct`.
Three traps. The sign is robot minus landmark. A step with no reading must return the prediction. Wrap the heading of the result.

**Observe.** $H_t$ against central differences at 1000 random points: largest difference $2.1 \times 10^{-9}$.
`test_ex3_correction_learns_the_heading_through_the_correlation` shows it: one range reading cuts the heading variance by more than half.
On the course data the filter ends at $(5.034, 4.904)$ m with heading 1.575 rad. The odometry alone ends at $(5.074, 5.033)$ m.

**Teach back.** The sensor never measures $\theta$. Why does the heading variance still shrink after a range reading?

**Gap check.** Reread deck 11 p23, line 8: the range row of the range-bearing $H_t$ is your $H_t$. Then reread the last paragraph of solution 07 p5.

**Course pitfall.** Solution 07 p5 writes the range model with the old pose $x_{t-1}, y_{t-1}$. A range at time $t$ depends on the pose at time $t$.
The $H_t$ on the same page uses $\bar\mu_t$ correctly. Use $\bar\mu_t$ in your code.

### Ex 2 and 3 together: the whole filter on the course data and on simulated runs

The course data has no true poses. So it cannot tell you the error of the filter.
It can tell you whether the noise values fit the data. A consistent filter has a mean normalized innovation squared (NIS) of 1 per range reading.
A simulator with true poses answers the second question: does the filter know the size of its own error?
The normalized estimation error squared $\mathrm{NEES} = e^\top\Sigma^{-1}e$ of the pose has mean 3 for a consistent filter.

**Analogy.** A weather service. The course data shows whether its error bars match the surprises. The simulator also has the real weather, so you can grade the forecast itself.

**Do.** Run `pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py --target exercise`.
The simulated runs come from `fundamentals/landmark_slam/simulator.py`. Each run has 9 random landmarks and a course-like path of about 32 m.
Its odometry noise is $\alpha = (0.1, 0.1, 0.05, 0.05)$, and its range noise is 0.1 m.
The "matched" filter uses the noise of the simulator: $R_t = 0.01\,I$, and $Q_t = V_t M_t V_t^\top$.
$V_t$ maps the odometry noise $M_t$ into the state space, as deck 11 p21 does for the velocity model. The odometry version is ours.

**Observe.** Course data, 331 steps, 1212 range readings, start belief $\mathcal{N}(0, I)$ as in `kalman_filter.py` lines 127-130:

| Noise of the filter | Mean NIS per reading (1 = consistent) | Log likelihood of the readings | End pose $(x, y, \theta)$ | End standard deviations |
|---|---:|---:|---|---|
| Sheet: $Q_t = \mathrm{diag}(0.2, 0.2, 0.02)$, $R_t = 0.5\,I$ | 0.017 | -978.1 | (5.034, 4.904, 1.575) | (0.327, 0.299, 0.809) |
| $0.001\,Q_t$ of the sheet, $R_t = 0.01\,I$ | 1.006 | 991.3 | (5.019, 4.915, 1.582) | (0.029, 0.025, 0.027) |
| Odometry noise $0.1 \times$ the sheet 09 $\alpha$, $R_t = 0.01\,I$ (best of the grid) | 1.052 | 1027.3 | (5.030, 4.943, 1.585) | (0.017, 0.009, 0.008) |

The full grid (4 scales of $Q_t$, 5 values of $R_t$, 4 scales of $\alpha$) is in `results.json`, key `course`.
With the sheet noise the filter expects about 58 times more surprise than the readings give ($1 / 0.017$).
The data fits a range noise of about 0.1 m. The deep lesson found the same value on the sheet 09 data (`fundamentals/landmark_slam/` Stage 0).

![The EKF on the course data, sheet noise and fitted noise](figures/sheet07_course_run.png)

Left: with the sheet noise the 95 % ellipses are about 1 m wide. The mean zig-zags around the odometry path.
Right: with the fitted noise the ellipses are too small to see, and the path is smooth.

Simulated runs, 100 seeds, mean ± standard deviation over the runs (source: `results.json`, key `study`):

| Filter | ATE [m] | Final position error [m] | Heading RMSE [rad] | Pose NEES, time mean (3 = exact) | Steps above the 95 % point (5 % = exact) |
|---|---:|---:|---:|---:|---:|
| EKF, sheet noise | 0.078 ± 0.017 | 0.049 ± 0.025 | 0.073 ± 0.015 | 0.035 | 0.0 % |
| EKF, matched noise | 0.047 ± 0.013 | 0.029 ± 0.017 | 0.054 ± 0.007 | 3.04 | 5.1 % |
| Odometry only | 1.391 ± 0.607 | 1.414 ± 0.731 | 0.206 ± 0.096 | n/a | n/a |

The band of the mean NEES of 100 exact runs at one step is 2.54 to 3.50. At step 320 the matched filter has 2.99, inside the band. The sheet noise gives 0.040.

![Mean pose NEES and mean position error over 100 simulated runs](figures/sheet07_nees.png)

| Observation | Why |
|---|---|
| The sheet noise still gives a small error: 0.078 m against 0.047 m. | The readings correct the pose at every step. A large $Q_t$ only makes the filter trust them more. |
| The sheet noise makes the filter about 86 times too unsure: NEES 0.035 where 3 is exact. | Its $Q_t$ adds 0.2 m² per step of 0.1 m. The simulated odometry adds far less. |
| With matched noise the EKF is consistent: NEES 3.04 and 5.1 % of the steps above the 95 % point. | The noise model is right, and the curvature of $g$ and $h$ is small at these noise levels. |
| The odometry alone drifts to 1.39 m ATE. | Nothing corrects the heading error. Deck 11 p26 shows the same picture. |

**Teach back.** The filter with the sheet noise has a small error. Why is it still a bad filter? What would go wrong if you used its covariance to reject outliers?

**Gap check.** Reread deck 11 p22: it shows the prediction with small and large $Q$. For NEES, see the protocol in `fundamentals/landmark_slam/metrics.py`.

**Course pitfall.** The sheet noise (sheet07.pdf p2) is not the noise of the course data. The mean NIS per reading is 0.017, not 1.
The sheet sets the values for the exercise. Do not reuse them as a noise model.

## Our numbers against the official solution

The official solution gives formulas and code, but no numbers of a run. We compare what it gives.

| Item | Official solution | Ours | Agreement |
|---|---|---|---|
| Ex 1 (a): three Gaussians | $\mathcal{N}(g, Q_t)$, $\mathcal{N}(h, R_t)$, $\mathcal{N}(\mu_t, \Sigma_t)$ (solution 07 p1) | Same | Same |
| Ex 1 (b): KF against EKF | Table of 5 lines (solution 07 p2-3) | Same table; `kalman_correct` shared by both | Same |
| Ex 2 (a): $G_t$ | Heading column $(-\delta_t\sin(\mu_\theta + \delta_{r1}),\ \delta_t\cos(\mu_\theta + \delta_{r1}),\ 1)$ (solution 07 p3) | Same; finite differences agree to $7.5 \times 10^{-10}$ | Same |
| Ex 2 (b): $Q_t$ | $\mathrm{diag}(0.2, 0.2, 0.02)$ (solution 07 p4) | `MOTION_COV_SHEET07`, same | Same |
| Ex 2 (b): heading | The code adds the angles and does not wrap them (solution 07 p4) | Wrapped to $[-\pi, \pi)$ | Ours differs; the range-only correction does not use the heading, so the path is the same. |
| Ex 3 (a): $H_t$ | Row $((\bar\mu_x - l_x)/h,\ (\bar\mu_y - l_y)/h,\ 0)$ (solution 07 p5) | Same; finite differences agree to $2.1 \times 10^{-9}$ | Same |
| Ex 3 (b): $R_t$ | $0.5\,I$ (solution 07 p5-6) | `RANGE_VAR_SHEET07 = 0.5`, same | Same |
| Heading variance | A large, noisy heading estimate (solution 07 p5) | End standard deviation 0.809 rad with the sheet noise, 0.008 rad with fitted noise | Same with the sheet noise |

**Course pitfall.** Sheet07.pdf p1 (Ex 2) places the odometry model on "slide 10" of the motion-model deck. In `06-motion-models`, p10 shows typical motion errors. The odometry model is on p11.

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `kalman_correct(mu_bar, sigma_bar, nu, H, R)` | Ex 1 (b) | `(mu, sigma)` after the correction with innovation `nu` |
| `motion_jacobian(mu, u)` | Ex 2 (a) | $G_t$, 3x3 |
| `prediction_step(mu, sigma, u, motion_cov=MOTION_COV_SHEET07)` | Ex 2 (b) | `(mu_bar, sigma_bar)` |
| `range_jacobian(mu, landmarks)` | Ex 3 (a) | $H_t$, k x 3 |
| `correction_step(mu_bar, sigma_bar, ids, ranges, landmarks, range_var=RANGE_VAR_SHEET07)` | Ex 3 (b) | `(mu, sigma)` |

| Name in `helpers.py` | Purpose |
|---|---|
| `load_course_data()` | Landmarks (9 x 2) and the 331 steps of the course data, ids 0-based |
| `run_filter(prediction_step, correction_step, steps, landmarks, mu0, sigma0, motion_cov, range_var)` | The filter loop; also NIS and log likelihood of the readings |
| `simulate(seed)` | A course-like run with true poses |
| `matched_motion_cov(mu, u, alpha)` | $V M V^\top$: odometry noise in the state space |
| `numerical_jacobian(f, x)` | Central differences |
| `errors(true_poses, means, covs)` | ATE, final error, heading RMSE, pose NEES per step |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 07` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 07 motion_jacobian` | Prints our solution of `motion_jacobian`. |
| `pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py` | Writes the figures and `results.json` of our solution (100 runs, about 30 s). |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 07` | `DONE`: 13 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 07` | `OPEN`: 13 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet07_ekf/run.py` | 2 PNG files and `results.json`. The study took 32 s on an interactive node and 25 s in the Slurm job. |
| Slurm | `tools/submit.sh --export=ALL,SHEETS="07 08 09" slurms/mobile_robotics.sh` | Job 26025295 on a CPU node: `DONE` 13 passed, `run.py` status 0. The JSON values equal the interactive run to a relative $6 \times 10^{-14}$. |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet07_ekf/README.md` | 0 `long` findings |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

| Not tested | Reason |
|---|---|
| The course framework `kalman_filter.py` | Python 2 (`print` statements at lines 120 and 123) and untrusted. This lesson is a new program. |
| True poses of the course data | They do not exist. Part 2 of `run.py` uses the NIS and the likelihood instead. |
