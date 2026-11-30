# ch13-particle-filter

Notebook: `pora_solutions/ch13/exercises/particle_filter_localization.ipynb` (Problem 2 of Section 13.8).
Chapter files: `third_party/_digests/pora/robot-localization.md` and `third_party/_web/pora/robot-localization.md`.
The particle filter itself is in Section 12.4.2 of `third_party/_web/pora/approximate-filters.md`.

## The idea

The robot does not know its pose, so the filter keeps 1000 guesses of the pose. Each guess is a particle.
When the robot moves, the filter moves each particle with the same command and adds a small random error.
When a measurement arrives, the filter asks each particle: "What would you measure from your pose?"
A particle whose answer is near the real measurement gets a large weight.
Then the filter draws 1000 new particles from the old particles, with a chance equal to the weight.
Good guesses get many copies, bad guesses disappear, and the cloud of particles follows the robot.

| Term | Meaning in this note |
|---|---|
| particle | One guess of the pose `[x, y, theta]`. One column of the array `particles`, shape `(3, 1000)`. |
| predicted set | The particles after the move and before the measurement. The book writes $`\bar{\mathcal{P}}_t`$. |
| weight | The number $`w^{[k]}`$ that says how well particle `k` explains the measurement. |
| resampling | The draw of 1000 particles from the predicted set, with replacement, by weight. |
| belief | What the filter knows about the pose. Here: the mean and the covariance of the particles. |

```mermaid
flowchart LR
    A[particles at time t-1] -->|robot_dynamics + W_particles| B[predicted set]
    B -->|robot_measurement, gaussian_pdf with z| C[weights]
    C -->|np.random.choice, with replacement| D[particles at time t]
    D --> A
```

## Blocks

### Block 0: `robot_dynamics` (Exercise 2.1)

| Item | Content |
|---|---|
| What the exercise asks | Return the next pose for the pose `x = [x, y, theta]` and the command `u = [v, omega]`, without noise. |
| Approach | Unpack the pose and the command. Add the driven distance `v * dt` along the heading. Add `omega * dt` to the heading. |
| Key formula | The discrete-time unicycle model below. |
| Chapter section | Section 13.8, Problem 1 (Problem 2 uses the same setup). The notebook repeats it in Exercise 2.1. |

The model moves the position one time step along the heading and turns the heading. The filter predicts each particle with it.

```math
x_{t+1} = x_t + \textcolor{#3078db}{V_t}\cos(\textcolor{#3078db}{\theta_t})\,\textcolor{#7d6cc4}{\Delta t}, \qquad y_{t+1} = y_t + \textcolor{#3078db}{V_t}\sin(\textcolor{#3078db}{\theta_t})\,\textcolor{#7d6cc4}{\Delta t}, \qquad \theta_{t+1} = \textcolor{#3078db}{\theta_t} + \textcolor{#3078db}{\omega_t}\,\textcolor{#7d6cc4}{\Delta t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{V_t} &\quad \textcolor{#3078db}{\textbf{speed}\text{: commanded forward velocity }v}
\\ \textcolor{#3078db}{\theta_t} &\quad \textcolor{#3078db}{\textbf{heading}\text{: direction of the step at time }t}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{time step}\text{: duration of one step, here }0.1\text{ s}}
\\ \textcolor{#3078db}{\omega_t} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: commanded angular velocity}}
\end{aligned}
```

The noise $`\boldsymbol{\epsilon}_t \sim\mathcal{N}(\boldsymbol{0}, Q)`$ of the book is not in this function.
Cell 8 adds `w_noise` to the true robot. The filter adds `W_particles` to the particles.

Common mistakes:

| Mistake | Effect |
|---|---|
| The function adds noise. | The simulation and the filter add the noise a second time. |
| The position uses the new heading $`\theta_{t+1}`$. | This is a different integration scheme. The formula of the book uses $`\theta_t`$. |
| The factor `dt` is missing. | The robot moves 10 times too far in each step. |

### Block 1: `robot_measurement` (Exercise 2.1)

| Item | Content |
|---|---|
| What the exercise asks | Return the positions of the 4 landmarks relative to the robot, as one vector of size 8, without noise. |
| Approach | Reshape `m` to `(4, 2)`. Subtract the robot position. Rotate each row by $`-\theta`$ into the robot frame. Flatten to `(8,)`. |
| Key formula | The measurement model $`h(\boldsymbol{x}_t, i, \boldsymbol{m})`$ below. |
| Chapter section | Section 13.8, Problem 1. The notebook repeats it in Exercise 2.1. |

The model predicts where landmark $`i`$ appears in the robot frame. The weight step compares it with the real reading.

```math
\textcolor{#7d6cc4}{\boldsymbol{z}_t^{i}} = \textcolor{#7d6cc4}{\begin{bmatrix} \cos\theta_t & \sin\theta_t \\ -\sin\theta_t & \cos\theta_t \end{bmatrix}} \left( \textcolor{#7d6cc4}{\begin{bmatrix} m_{i,x} \\ m_{i,y} \end{bmatrix}} - \textcolor{#3078db}{\begin{bmatrix} x_t \\ y_t \end{bmatrix}} \right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\boldsymbol{z}_t^{i}} &\quad \textcolor{#7d6cc4}{\textbf{expected measurement}\text{: landmark }i\text{ in the robot frame, no noise}}
\\ \textcolor{#7d6cc4}{\text{the }2\times 2\text{ matrix}} &\quad \textcolor{#7d6cc4}{\textbf{rotation by }-\theta_t\text{: turns world axes into robot axes}}
\\ \textcolor{#7d6cc4}{(m_{i,x}, m_{i,y})} &\quad \textcolor{#7d6cc4}{\textbf{landmark}\text{: known map position of landmark }i}
\\ \textcolor{#3078db}{(x_t, y_t)} &\quad \textcolor{#3078db}{\textbf{robot position}\text{: the position part of the pose}}
\end{aligned}
```

The matrix turns a world-frame vector into the robot frame.
Example: the robot is at `(1, 1)` and looks along the world y axis (heading 90 degrees).
The landmark `(2, 8)` is then 7 m ahead and 1 m to the right: $`\boldsymbol{z} = (7, -1)`$.
The code writes `diff @ rot.T`, which applies `rot` to each row of `diff`.

Common mistakes:

| Mistake | Effect | Seen in |
|---|---|---|
| The rotation has the sign of $`+\theta`$ (the transpose of the matrix). | The distance to each landmark stays correct, so a distance check does not find it. The hand value is wrong by 18 m. | Mutant in check G |
| The difference is robot minus landmark. | All measurements have the opposite sign. | Hand value A4 |
| The result has the shape `(4, 2)`. | `gaussian_pdf` fails, because `R_inv` has the shape `(8, 8)`. | Shape check A4 |
| The rotation matrix has the name `R`. | The name hides the global `R`, the measurement noise covariance. The code is hard to read. | Review |

### Block 2: `particle_filter_update` (Exercise 2.2)

| Item | Content |
|---|---|
| What the exercise asks | Update the particle set with one command `u` and one measurement `z`. |
| Approach | Loop over the particles. Predict each particle, then compute its weight. Normalize the weights. Resample with `np.random.choice`. |
| Key formula | The three steps of Algorithm 4 below. |
| Chapter section | Section 13.6, Algorithm 4 (Monte Carlo Localization). It equals Algorithm 5 of Section 12.4.2 plus the map $`\boldsymbol{m}`$. |

Step 1, predict. Draw a sample from the state transition model for each particle:

```math
\textcolor{#3078db}{\bar{\boldsymbol{x}}_t^{[k]}} \sim \textcolor{#7d6cc4}{p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t, \boldsymbol{m})} \quad\Rightarrow\quad \textcolor{#3078db}{\bar{\boldsymbol{x}}_t^{[k]}} = \textcolor{#7d6cc4}{f(\boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t)} + \textcolor{#bd601c}{\boldsymbol{\epsilon}^{[k]}}, \qquad \textcolor{#bd601c}{\boldsymbol{\epsilon}^{[k]}} \sim \mathcal{N}(\boldsymbol{0}, \textcolor{#bd601c}{Q})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{x}}_t^{[k]}} &\quad \textcolor{#3078db}{\textbf{predicted particle}\text{: guess }k\text{ after the move}}
\\ \textcolor{#7d6cc4}{p(\boldsymbol{x}_t \mid \boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t, \boldsymbol{m})} &\quad \textcolor{#7d6cc4}{\textbf{motion model}\text{: distribution of the next pose}}
\\ \textcolor{#7d6cc4}{f(\boldsymbol{x}_{t-1}^{[k]}, \boldsymbol{u}_t)} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: the noise-free unicycle step of Block 0}}
\\ \textcolor{#bd601c}{\boldsymbol{\epsilon}^{[k]}} &\quad \textcolor{#bd601c}{\textbf{process noise}\text{: one random motion error per particle}}
\\ \textcolor{#bd601c}{Q} &\quad \textcolor{#bd601c}{\textbf{process noise covariance}\text{: spread of the motion error, }0.001\,I}
\end{aligned}
```

Step 2, weight. Evaluate the measurement model at the real measurement:

```math
\textcolor{#c05192}{w_t^{[k]}} = \textcolor{#168874}{p(\boldsymbol{z}_t \mid \bar{\boldsymbol{x}}_t^{[k]}, \boldsymbol{m})} \propto \exp\left(-\tfrac{1}{2}\,(\textcolor{#168874}{\boldsymbol{z}_t} - \textcolor{#7d6cc4}{h(\bar{\boldsymbol{x}}_t^{[k]}, \boldsymbol{m})})^{\top} \textcolor{#bd601c}{R^{-1}} (\textcolor{#168874}{\boldsymbol{z}_t} - \textcolor{#7d6cc4}{h(\bar{\boldsymbol{x}}_t^{[k]}, \boldsymbol{m})})\right)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_t^{[k]}} &\quad \textcolor{#c05192}{\textbf{particle weight}\text{: how well guess }k\text{ explains }\boldsymbol{z}_t}
\\ \textcolor{#168874}{p(\boldsymbol{z}_t \mid \bar{\boldsymbol{x}}_t^{[k]}, \boldsymbol{m})} &\quad \textcolor{#168874}{\textbf{likelihood}\text{: probability of the reading at this guess}}
\\ \textcolor{#168874}{\boldsymbol{z}_t} &\quad \textcolor{#168874}{\textbf{measurement}\text{: the real reading, 8 values}}
\\ \textcolor{#7d6cc4}{h(\bar{\boldsymbol{x}}_t^{[k]}, \boldsymbol{m})} &\quad \textcolor{#7d6cc4}{\textbf{measurement model}\text{: the reading that guess }k\text{ expects}}
\\ \textcolor{#bd601c}{R^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse measurement noise covariance}\text{: down-weights noisy residuals, }R = 0.25\,I}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/08_particle_filter.py`](../../interactive_math/robotics/08_particle_filter.py).

Step 3, resample. Draw $`K`$ indices $`i`$ with replacement, each with probability $`w_t^{[i]} / \sum_j w_t^{[j]}`$.
The new set holds the predicted particles with these indices.

```math
\Pr(i) = \frac{\textcolor{#c05192}{w_t^{[i]}}}{\textcolor{#7d6cc4}{\sum_j w_t^{[j]}}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_t^{[i]}} &\quad \textcolor{#c05192}{\textbf{particle weight}\text{: from step 2, not yet normalized}}
\\ \textcolor{#7d6cc4}{\textstyle\sum_j w_t^{[j]}} &\quad \textcolor{#7d6cc4}{\textbf{normalizer}\text{: makes the probabilities sum to 1}}
\end{aligned}
```

Four facts that the notebook text leaves open:

- The column `W_particles[:, k]` already is the sample $`\boldsymbol{\epsilon}^{[k]}`$. The given code draws it with the Cholesky factor of `Q`.
- `gaussian_pdf` has no normalization factor. This is correct, because step 3 divides by the sum of the weights.
- The map of this exercise has only point landmarks and no walls. Thus the plain model $`f`$ is the map-aware model (my reading of Section 13.3).
- `mean_pf[:, i]` is the belief after the measurement of the state `x[:, i]`. Cell 8 stores it before the next update.

Section 12.4.2 explains why step 3 is necessary: without resampling, the weight collects on few particles (particle degeneracy).
The same section explains the selection: particles that explain the data "survive and reproduce".

Common mistakes. Each number comes from `check_particle_filter.py`, section G, seed 0.
The correct filter has a position RMSE of 0.127 m for that seed.

| Mistake | Effect |
|---|---|
| The code does not add `W_particles`. | Copies of one particle never separate. After some steps 1 different particle remains. The position RMSE is 0.837 m. |
| The weight uses the pose before the move. | The belief is one step late. The position RMSE is 0.187 m and the NEES is 8.4 (correct: 3). |
| The resampling ignores the weights. | The filter is dead reckoning. The position RMSE is 1.600 m. |
| The code keeps only the best particle. | The position RMSE is 0.131 m, so the first plot looks correct. The covariance is 0 and the ellipses disappear. |
| The code does not normalize the weights. | `np.random.choice` stops with `ValueError: probabilities do not sum to 1`. |
| `replace=False` in `np.random.choice`. | A draw of 1000 from 1000 without replacement is a permutation. No particle disappears. |
| The block draws a second noise sample. | The filter adds the process noise twice. The cloud is too wide. |

Two limits of this solution, which follows the hints of the notebook:

- If all weights underflow to 0, the normalization divides by 0. In check D5 the sum of the weights is 3.14, far from 0.
  A robust filter computes log weights and subtracts the maximum before `exp`. The reference filter in the check script does this.
- The loop calls three Python functions for each of the 1000 particles. A vectorized version is faster, but the hint asks for these functions.

## Verification

Section 6 of `third_party/TEACHING.md` lists this notebook in Block G. That table has no "Done when" column.
Thus the criterion is the task of Problem 2, part 3: the filter must localize the simulated robot.
The checks below replace it with numbers. Script: `pora_solutions/_notes/_review/ch13-particle-filter/check_particle_filter.py`.

The references share no code with the solution:

| Reference | Used in |
|---|---|
| Hand values, a complex-number formula $`(m_i - p)\,e^{-i\theta}`$, `scipy.spatial.transform.Rotation`, the exact arc of the unicycle | A |
| The exact Kalman posterior for a case where the model is linear (all particles have one heading, $`Q \approx 0`$) | B |
| An importance sampler with 4 000 000 weighted samples and log weights | C |
| An EKF (Algorithm 2 of Section 13.5.1) on the same measurements | E, F |
| A vectorized reference particle filter with 400 000 particles. Its mean is the near-exact posterior mean. | E |
| 100 runs of the reference particle filter with 1000 particles | E |

| Check | Expected | Got | Pass |
|---|---|---|---|
| The notebook runs (`run-one`) | `"ok": true`, 3 of 3 blocks filled | `"ok": true`, 3 of 3, 6.4 to 18.1 s in 4 runs | yes |
| A1 dynamics, two hand values | max error < 1e-12 | 0.0 | yes |
| A2 dynamics, 200 random states against the complex-number Euler step | < 1e-12 | 4.4e-16 | yes |
| A3 dynamics against the exact arc, $`v = 1`$, $`\omega = 1`$ | position error near $`v\omega\Delta t^2/2 = 0.0050`$ (Euler), heading exact | 0.0050, heading error 0.0 | yes |
| A4 measurement at pose (1, 1, 90 deg) | `[-1 1 7 -1 1 -7 9 -9]`, shape `(8,)` | max error 4.4e-16, shape `(8,)` | yes |
| A5 measurement, 200 random poses, complex-number formula and scipy `Rotation` | < 1e-12 | 3.6e-15 for both | yes |
| B1 posterior mean (x, y), 100 000 particles, against the Kalman update | `[2.4758 2.9194]`, error < 4 standard errors | `[2.4758 2.9189]`, 0.20 standard errors | yes |
| B2 posterior covariance (x, y) against the Kalman update | diagonal `[0.05 0.05]`, error < 5 % | diagonal `[0.0507 0.0503]`, error 1.4 % | yes |
| C1 posterior mean (x, y, theta), nonlinear case, against the importance sampler | `[3.2098 4.2960 1.1413]`, error < 4 standard errors | `[3.2086 4.2936 1.1409]`, 1.19 standard errors | yes |
| C2 posterior standard deviation, nonlinear case | `[0.1929 0.1963 0.0398]`, ratio 0.9 to 1.1 | ratio `[1.003 0.999 1.004]` | yes |
| D2 each output particle is an exact copy of a predicted particle | distance 0 | 0.0 | yes |
| D3 the function does not change its input array | True | True | yes |
| D4 the survivors carry the weight (broad prior) | weight share > 0.99 | 0.9931, 31 different survivors of 1000 | yes |
| E1 notebook run: position RMSE against the truth, steps >= 5 | EKF: 0.1381 m, within 20 % | 0.1438 m | yes |
| E2 notebook run: heading RMSE against the truth, steps >= 5 | EKF: 0.0266 rad, within 20 % | 0.0259 rad | yes |
| E3 notebook run: mean standard deviation of the belief | EKF: `[0.0929 0.0899 0.0284]`, within 10 % | `[0.0867 0.0850 0.0281]` | yes |
| E4 notebook run: distance of the PF mean to the near-exact posterior mean | range of 100 reference runs: 0.0230 to 0.1109 m | 0.0724 m | yes |
| E5 Monte Carlo noise of the solution (8 seeds) against the reference filter (100 seeds) | 0.0500 m and 0.0039 rad, ratio 0.7 to 1.3 | 0.0390 m and 0.0032 rad, ratio 0.78 and 0.81 | yes |
| E6 heading error after the first measurement | near-exact posterior: 0.1169 rad. Range of 100 reference runs: 0.0749 to 0.1443 rad | 0.1267 rad | yes |
| F1 position RMSE, mean of 12 other seeds | EKF: 0.1343 m, within 10 % | 0.1401 m | yes |
| F2 heading RMSE, mean of 12 other seeds | EKF: 0.0283 rad, within 10 % | 0.0285 rad | yes |
| F3 mean NEES, 12 other seeds | 3 for a consistent filter, accepted 2 to 4.5 (EKF 3.16) | 3.76 | yes |
| F4 share of steps with the truth in the 95 % region | about 0.95, accepted >= 0.88 (EKF 0.938) | 0.909 | yes |
| F5 different particles after resampling | 100 to 900 of 1000 | 482 | yes |
| G five wrong solutions (4 filters, 1 measurement model) | each one fails one or more of A, B, C, F | 5 of 5 fail | yes |

The script prints 33 lines. All 33 pass. The table above merges some of them.

Three honest remarks:

- The first version of E4 and E6 had limits that I guessed (0.03 m and 0.1 rad). The solution failed both.
  The reference particle filter then showed that the guesses were wrong, not the solution.
  A correct filter with 1000 particles has 0.05 m of Monte Carlo noise in this experiment.
  The exact posterior mean itself is 0.117 rad from the truth after the first measurement.
- The mutant "no process noise" passes B and C. Those checks do one update only. Only the complete runs in F find it.
- The NEES of the particle filter is 3.76, above the value 3 of a consistent filter. The EKF has 3.16.
  The reason: the particle covariance does not contain the Monte Carlo noise of the particle mean.

NEES is the normalized estimation error squared, $`(\hat{\boldsymbol{x}} - \boldsymbol{x})^{\top} \Sigma^{-1} (\hat{\boldsymbol{x}} - \boldsymbol{x})`$.
Its mean is the number of states (here 3) when the covariance $`\Sigma`$ of the filter describes the real error.

```math
\mathrm{NEES} = (\textcolor{#3078db}{\hat{\boldsymbol{x}}} - \textcolor{#168874}{\boldsymbol{x}})^{\top} \textcolor{#bd601c}{\Sigma^{-1}} (\textcolor{#3078db}{\hat{\boldsymbol{x}}} - \textcolor{#168874}{\boldsymbol{x}})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\hat{\boldsymbol{x}}} &\quad \textcolor{#3078db}{\textbf{estimate}\text{: the mean of the particles}}
\\ \textcolor{#168874}{\boldsymbol{x}} &\quad \textcolor{#168874}{\textbf{true state}\text{: the simulated pose}}
\\ \textcolor{#bd601c}{\Sigma^{-1}} &\quad \textcolor{#bd601c}{\textbf{inverse filter covariance}\text{: scales each error by its claimed spread}}
\end{aligned}
```

## What to look at in the output

The headless run uses the Agg backend, so the executed copy has no image.
`pora_solutions/_notes/_review/ch13-particle-filter/render_plots.py` runs the same cells with the same seed and saves `plot_0.png` and `plot_1.png`.

| Output | What shows success |
|---|---|
| Plot 1, "X Position", "Y Position" | The orange dots (particle mean) follow the blue line (truth). The path ends near x = 5.3 m and y = 10.9 m. |
| Plot 1, "Orientation" | The first dot is at -0.48 rad, the truth is 0. The second dot is 0.127 rad from the truth. Then the dots follow the two waves up to 2.3 rad. |
| Plot 2, first ellipse | A circle with a radius near 2.5 m around (1.1, 0.9). It shows the start belief `init_cov = I` ($`2.4477 \cdot 1.0`$). |
| Plot 2, other ellipses | Small ellipses with a radius near 0.21 m ($`2.4477 \cdot 0.087`$). The blue line passes through most of them. |
| RMSE from step 5 on | x 0.119 m, y 0.081 m, heading 0.026 rad. The largest errors are 0.287 m, 0.303 m and 0.074 rad. |
| Standard deviation of the particles from step 5 on | x 0.087 m, y 0.085 m, heading 0.028 rad. A steady-state scalar Kalman filter gives 0.086 m for a position axis. |

The value 0.086 m comes from $`P^2 + qP - qr = 0`$ with $`q = 0.001`$ and $`r = 0.25 / 4`$ (4 landmarks).
The heading stays between -0.02 and 2.31 rad. Thus the plain mean of the heading needs no angle wrapping here.

The first update shows a weak point of the filter. The start cloud is wide (standard deviation 1 in each state).
The effective sample size $`1 / \sum_k (w^{[k]})^2`$ of that step is 2.8 to 10.5 of 1000 (100 reference runs).
In the later steps it is 513 on average.
The filter recovers because the process noise separates the copies again in the next steps.

## Run time

| Command | Time |
|---|---|
| `tools/pora_check.py --work pora_solutions run-one ch13/exercises/particle_filter_localization.ipynb` | 6.4 to 18.1 s (4 runs, shared node) |
| `render_plots.py` | 16 s |
| `check_particle_filter.py` | 194 to 214 s |

The notebook has no training. The Python loop over 1000 particles for 150 steps takes most of the time.

## Link to the SO-101 pipeline

There is no direct link. The SO-101 arm has a fixed base and reads its pose from the joint encoders (digest, "Use in Our Project").
One idea transfers: the weight step is a measurement model with noise, as the observation noise in the simulator.
