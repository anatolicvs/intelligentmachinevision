# OBC: "Optimization-Based Control" by R. M. Murray, Digested and Cross-Checked

Source: R. M. Murray, "Optimization-Based Control" (OBC), version 2.3h, 12 Mar 2023, 7 chapters, 165 PDF pages.
OBC is the supplement to Åström and Murray, "Feedback Systems", second edition (FBS2e).
Book page: <https://fbswiki.org/wiki/index.php/Supplement:_Optimization-Based_Control>.
Local copy: `third_party/_web/obc/` (10 PDF files, 13 notebooks, 3 Python files; not in git).
"p.3-12" means page 12 of chapter 3 in `obc-complete_12Mar2023.pdf`. "(3.9)" means OBC equation 3.9.
"Ours" marks a statement, a number or a check that the book does not make.
"Measured" numbers come from Slurm job 26013654 on 2026-11-28 (CPU node, python-control 0.10.2, NumPy 2.5.5).

Licence: the author allows download for individual use. The author does not allow reproduction.
This digest paraphrases and cites. It holds no book text, no book figure and no notebook code.
We restate the equations in our notation. All code in the repository files below is ours.

---

## 1. Overview

### 1.1 One-page summary

| Question | Answer |
|---|---|
| What is it? | A 165-page supplement to FBS2e: control by optimization, from trajectory planning to state estimation. |
| What do you learn? | Why a robot controller has a planning part and a correcting part. How to compute each part. |
| What do you need first? | The lesson [`fundamentals/closed_loop/`](../../fundamentals/closed_loop/README.md) (PoRA chapter 3). Matrices and derivatives. |
| How long does it take? | Two hours to read this digest and run the checks. One day for the teach-back questions. |
| How do you know it is right? | 28 tests. The numbers of Exercise 4.4 and Example 3.4 come out again. `lqr.py` and `kalman.py` agree with python-control. |
| Where is the robot? | Check d uses the tracking law of the TurtleBot3 Lime. Section 12 maps each idea to repository code. |

**The one idea of the book.** Split the controller into two parts.
The trajectory generator plans a motion that the robot can do.
The feedback law removes the error between the plan and the real motion.
If the trajectory generator plans again from each new measurement, the design is receding horizon control.
If a sensor does not measure the state, a Kalman filter estimates it.

```mermaid
flowchart TD
    DM["Layer 4: decision making<br/>which task, which goal"] --> TG["Layer 3: trajectory generation<br/>chapters 2, 3, 4"]
    TG --> FR["Layer 2: feedback regulation<br/>chapters 2, 3"]
    FR --> PH["Layer 1: physical system<br/>motors, body, sensors"]
    PH --> EST["Estimation<br/>chapters 5, 6, 7"]
    EST --> FR
    EST --> TG
```

Source: the four layers of OBC section 1.3, Figure 1.6, p.1-7 to 1-10. The drawing is ours.

### 1.2 Quick reference

Run each command from `repository root`.
The column "Test" names a function in [`test_obc_crosscheck.py`](../../fundamentals/closed_loop/tests/test_obc_crosscheck.py).

| Ch. | Idea | OBC pages | Our code | Test |
|---|---|---|---|---|
| 1 | A controller is a stack of layers. Each layer has its own model and its own time scale. | p.1-1 to 1-18 | none; notebooks run in section 13 | none |
| 2 | Plan a motion that the robot can do. Correct errors with a gain that fits the speed. | p.2-1 to 2-23 | [`obc_crosscheck.py:608`](../../fundamentals/closed_loop/obc_crosscheck.py) `gain_scheduling` | `test_pole_invariant_schedule_keeps_the_poles_and_the_settle_time` |
| 3 | Write a cost. The best input has the lowest cost. A linear model gives a gain matrix. | p.3-1 to 3-26 | [`obc_crosscheck.py:244`](../../fundamentals/closed_loop/obc_crosscheck.py) `lqr_against_python_control` | `test_lqr_continuous_gives_the_closed_form_of_example_3_4` |
| 4 | Plan a short horizon, apply the start, plan again. The terminal cost decides stability. | p.4-1 to 4-31 | [`obc_crosscheck.py:85`](../../fundamentals/closed_loop/obc_crosscheck.py) `exercise_4_4`, `exercise_4_5` | `test_exercise_4_4_smallest_stable_horizon_is_6` |
| 5 | Noise through a linear system gives a state with a covariance that you can compute. | p.5-1 to 5-23 | [`kalman.py:22`](../../fundamentals/closed_loop/kalman.py) `predict` (covariance step) | `test_lqg_cost_prediction_matches_the_lyapunov_cost_and_the_sampled_cost` |
| 6 | Blend the model and the sensor. Trust each one by its noise level. | p.6-1 to 6-12 | [`obc_crosscheck.py:462`](../../fundamentals/closed_loop/obc_crosscheck.py) `lqg_separation` | `test_separation_the_two_designs_made_alone_are_the_best_pair` |
| 7 | The filter in two steps: predict, then correct. Many sensors add up. | p.7-1 to 7-16 | [`kalman.py`](../../fundamentals/closed_loop/kalman.py) | `test_kalman_gain_matches_dlqe` |

| Task | Command |
|---|---|
| Install the environment (once, login node) | See the install block in [`slurms/obc_check.sh`](../../slurms/obc_check.sh). |
| Run all of it on Slurm | `sbatch slurms/obc_check.sh` |
| Run the 28 tests | `/data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests/test_obc_crosscheck.py` |
| Write the numbers and the figures | `/data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m fundamentals.closed_loop.obc_crosscheck` |
| Read the numbers | `less fundamentals/closed_loop/figures/obc_crosscheck.json` |

---

## 2. Terms and notation

| Term | Meaning in this digest |
|---|---|
| trajectory generator | The part that computes the desired state $`x_d(t)`$ and the feedforward input $`u_d(t)`$ (p.2-1). |
| feedback law | The part that computes the correction $`u_{fb}`$ from the error $`x - x_d`$ (p.2-1). |
| feasible trajectory | A pair $`(x_d, u_d)`$ that obeys the model: $`\dot x_d = f(x_d, u_d)`$ (p.2-2). |
| gain schedule | A feedback gain that depends on the operating point, for example on the speed (p.2-4). |
| flat output | An output $`z`$ from which the state and the input follow without integration (Definition 2.1, p.2-8). |
| cost | The number that the optimization makes small: $`\int L\,dt + V`$ (p.3-4). |
| terminal cost | The term $`V`$ of the cost. It prices the state at the end of the horizon. |
| horizon | The time span $`T`$ (or the step count $`N`$) of one optimization. |
| receding horizon control (RHC) | Solve, apply the start of the plan, solve again. The lesson says MPC. OBC uses both names (p.4-3). |
| control Lyapunov function (CLF) | A positive function that some input can always decrease (Definition 4.1, p.4-6). |
| disturbance | Random input $`V`$ on the process. Covariance $`R_V`$. |
| sensor noise | Random error $`W`$ on the measurement. Covariance $`R_W`$. |
| prediction | The estimate before the new measurement: $`\hat X[k \mid k-1]`$, $`P[k \mid k-1]`$ (p.7-5). |
| correction | The estimate after the new measurement: $`\hat X[k \mid k]`$, $`P[k \mid k]`$ (p.7-5). |
| innovation | Measurement minus predicted measurement, $`y - C\hat X[k \mid k-1]`$. |

**Notation clashes.** The same letter has different jobs in the book, in python-control and in this repository.

| Quantity | OBC | python-control | `fundamentals/closed_loop` | `isaac-sim/lime_lab` |
|---|---|---|---|---|
| State weight, input weight of LQR | $`Q_x`$, $`Q_u`$ (chapter 4 also $`Q`$, $`R`$) | `Q`, `R` | `Q`, `R` in `lqr.py` | `Q`, `R` in `control.py:114-115` |
| Disturbance covariance, sensor noise covariance | $`R_V`$, $`R_W`$ | `QN`, `RN` (book: `Qv`, `Qw`) | `Rv`, `Rw` in `kalman.py` (new) | `Q`, `R` in `sensor_fusion.py` |
| Estimator gain | $`L`$, sign $`-L(C\hat x - y)`$ | `L` | `L_pred`, `L_corr` in `kalman.py` | `K` in `sensor_fusion.py:150` |
| Feedback gain | $`K`$, law $`u = -Kx`$ | `K` | `K`, law $`u = -Kx`$ | `K` |
| Horizon, update time | $`T`$, $`\Delta T`$ or $`\delta`$ (continuous time) | `timepts` | `N` steps, one step applied | none |
| Feedforward input | $`u_d`$ (FBS2e: $`u_{ff}`$, p.2-2) | `ud` | $`\bar u`$, `u_nominal` | `ref_v`, `ref_w` |

Two traps follow from this table.
The letter R is an input weight in `lqr.py` and a sensor covariance in `sensor_fusion.py`.
The letter K is an LQR gain in this lesson and a Kalman gain in the PoRA digests.

---

## 3. Core Architecture

### 3.1 Two-degree-of-freedom design (chapter 2)

```mermaid
flowchart LR
    REF["reference r"] --> TG["Trajectory generator<br/>plans x_d(t) and u_d(t)"]
    TG -->|"feedforward u_d"| SUM(("sum"))
    TG -->|"desired state x_d"| FB["Feedback law<br/>u_fb = -K (x - x_d)"]
    FB -->|"u_fb"| SUM
    SUM -->|"u = u_d + u_fb"| P["Process<br/>x' = f(x, u)"]
    D["disturbance, noise,<br/>model error"] --> P
    P -->|"state x, measured or estimated"| FB
    P -.->|"current state: plan again (chapter 4)"| TG
```

Source: OBC Figure 2.1, p.2-2. The drawing is ours.
The dashed arrow turns the design into receding horizon control.

### 3.2 Receding horizon loop (chapter 4)

```mermaid
flowchart TD
    M["1. Measure or estimate the state x(t_i)"] --> O["2. Solve problem (4.1) over the horizon T:<br/>minimize stage cost L plus terminal cost V<br/>subject to the model and the limits"]
    O --> A["3. Apply the plan for the update time dT (shorter than T)"]
    A --> S["4. Move the window: t_i+1 = t_i + dT"]
    S --> M
    V["Terminal cost V: a control Lyapunov function<br/>(Theorem 4.1, p.4-5)"] -.-> O
```

Source: OBC equation (4.1) and Figure 4.2, p.4-2 to 4-3. The drawing is ours.

### 3.3 Kalman filter, predictor-corrector form (chapter 7)

```mermaid
flowchart LR
    I["Step 0: start<br/>estimate x, covariance P"] --> PR["Step 1: predict<br/>x = A x + B u<br/>P = A P A' + F Rv F'"]
    PR --> Q{"New measurement y[k]?"}
    Q -->|yes| CO["Step 2: correct<br/>Lc = P C' (Rw + C P C')^-1<br/>x = x - Lc (C x - y)<br/>P = P - Lc C P"]
    Q -->|"no: keep the prediction"| NX["Step 3: k = k + 1"]
    CO --> NX
    NX --> PR
```

Source: OBC section 7.3, p.7-4 to 7-5. The drawing is ours. `Lc` is the gain $`\tilde L`$ of the correct step. Code: [`kalman.py:22`](../../fundamentals/closed_loop/kalman.py) `predict`, [`kalman.py:36`](../../fundamentals/closed_loop/kalman.py) `correct`.

### 3.4 Edge cases and limits

| Case | What happens | Source |
|---|---|---|
| Speed $`v_r = 0`$ in a speed schedule | The gains go to infinity. The system is not reachable at that point. | p.2-6; measured in section 5 |
| Fast change of the scheduling variable | Stability is not sure, even if each frozen gain is stable. | p.2-7, Exercise 2.4 |
| Short horizon, weak terminal cost | The short plan leads away from the long-term solution. The loop can be unstable. | p.4-3, Exercise 4.4; measured in section 7 |
| Input limits in RHC | The CLF condition holds near the origin only. The region with a guarantee shrinks. | p.4-12 to 4-13; measured in section 7 |
| Terminal equality constraint | Sound in theory. Costly to compute. | p.4-4 |
| LQR on a nonlinear system | The LQR-based CLF is valid near the equilibrium only. | p.4-6 |
| Missing measurement | The filter predicts only. The covariance grows until data comes. | p.7-5 |
| Colored noise | White-noise theory fails. Add a shaping filter to the model. | p.6-4 |
| Parameter estimation with an EKF | The augmented system must be observable. | Example 6.2, p.6-5 to 6-6 |
| Compute time of the optimization | Result $`i`$ applies one update later. OBC uses computation periods of 0.05 s to 0.25 s. | Figures 4.9 and 4.10, p.4-25 to 4-27 |

---

## 4. Chapter 1: layers and the python-control library

A control system is a stack of four layers.
Each layer solves a smaller problem with its own model and at its own speed.

**Analogy.** A delivery company. The dispatcher chooses the address (decision making).
The navigator plans the route (trajectory generation). The driver keeps the car in the lane (feedback regulation).
The engine and the tires do the work (physical layer).

| Topic | Fact | OBC |
|---|---|---|
| Standard model | Process, task description, observer, controller, disturbances, noise, uncertainty. | Section 1.2, Figure 1.4, p.1-5 to 1-7 |
| Four layers | Physical, feedback regulation ("inner loop"), trajectory generation ("outer loop"), decision making. | Section 1.3, Figure 1.6, p.1-7 to 1-10 |
| Physical layer model | $`\dot x = f(x, u, d)`$, $`y = h(x, n)`$ | p.1-8 |
| Regulation layer | Design with the Gang of Four: $`S`$, $`PS`$, $`T`$, $`CS`$. | p.1-8 |
| Trajectory layer | $`\dot x = f(x, u)`$, limits $`g(x, u) \le 0`$, cost $`J = \int_0^T L(x, u)\,dt + V(x(T))`$ | p.1-9 |
| python-control classes | `InputOutputSystem` and its children; `StateSpace`, `TransferFunction`, `FrequencyResponseData`. | p.1-10 to 1-11 |
| Timebase | `dt=0`: continuous. `dt>0`: sampled. `dt=True`: discrete, step not given. | p.1-11 |
| Example | Vectored-thrust aircraft (PVTOL): $`m = 4`$, $`J = 0.0475`$, $`r = 0.25`$, $`g = 9.8`$, $`c = 0.05`$. | p.1-13 to 1-15 |
| Example result | Inner loop with a lead controller: phase margin 62.71 degrees at 19.69 rad/s. | Figure 1.7a, p.1-13 to 1-15 |

**Do.** Run the two chapter notebooks. The Slurm job does it: `sbatch slurms/obc_check.sh`.

**Observe.** Open `third_party/_web/obc/executed/notebooks/intro-xferfcn.ipynb` and `intro-iosys.ipynb`. The job saved the plots there.
Both notebooks pass (section 13).

**Teach-back question.** The SO-101 servo has a PD loop inside. A trained policy sends joint targets.
Which layer is the servo loop? Which layer is the policy?
Check your answer with section 9 of the [lesson README](../../fundamentals/closed_loop/README.md).

**Gap check.** The repository has no frequency-domain tools: no Bode plot, no Nyquist plot, no Gang of Four.
This digest does not test the phase margin of Figure 1.7a. The notebook `intro-xferfcn.ipynb` computes it.

---

## 5. Chapter 2: trajectory generation and tracking

First find a motion that the robot can do exactly. That is the feedforward part.
Then correct the small errors with a linear gain. That is the feedback part.
The best gain changes with the operating point. A gain schedule stores one gain for each point.

**Analogy.** A driver turns the wheel hard in a parking lot and gently on a motorway.
The same lane error needs a smaller wheel angle at high speed.

| Concept | Statement (paraphrased) | OBC |
|---|---|---|
| System | $`\dot x = f(x, u)`$, $`y = h(x, u)`$ | (2.1), p.2-2 |
| Error system | $`e = x - x_d`$, $`v = u - u_d`$. Linearize: $`\dot e \approx A(t) e + B(t) v`$. | p.2-3 |
| Gain-scheduled law | $`u = u_d - K(x_d)(x - x_d)`$; general form $`u = u_d - K(x, \mu)(x - x_d)`$ | p.2-4 |
| Gain interpolation | $`K(x) = \sum_{j=1}^{N} \rho_j(x) K_j`$: design at $`N`$ points, blend between them. | p.2-6 |
| Stability caveat | A schedule is not sure to be stable. It works when the gain changes slowly. | p.2-7, Exercise 2.4 |
| Point-to-point problem | $`\dot x_d = f(x_d, u_d)`$, $`x_d(0) = x_0`$, $`x_d(T) = x_f`$: a two-point boundary value problem. | (2.3), p.2-7 |
| Differential flatness | $`z = \alpha(x, u, \dot u, \dots)`$ exists with $`x = \beta(z, \dot z, \dots)`$ and $`u = \gamma(z, \dot z, \dots)`$. | Definition 2.1, (2.4), p.2-8 |
| Basis functions | $`z(t) = \sum_i a_i \psi_i(t)`$. The end conditions give a linear system $`M a = \bar z`$. | (2.5), (2.6), p.2-8 to 2-9 |
| Key property | Feasible trajectories come from algebra. No integration of the model is necessary. | p.2-10 |
| PVTOL model | $`m\ddot x = F_1\cos\theta - F_2\sin\theta - c\dot x`$, $`m\ddot y = F_1\sin\theta + F_2\cos\theta - mg - c\dot y`$, $`J\ddot\theta = rF_1`$ | (2.9), p.2-13 |
| PVTOL flat output ($`c = 0`$) | $`z_1 = x - (J/mr)\sin\theta`$, $`z_2 = y + (J/mr)\cos\theta`$ | (2.10), p.2-13 |
| Flatness or feedback linearization | Flatness keeps costs and limits in the original coordinates. It needs a gain schedule. | p.2-15 |

**Example 2.1 (p.2-4 to 2-6): steering with a speed schedule.** The model is the kinematic car (2.2).
The trajectory is a straight line at speed $`v_r`$. The error model is:

```math
\dot e_x = \textcolor{#3078db}{w_1}, \qquad \dot e_y = \textcolor{#bd601c}{e_\theta}, \qquad \dot e_\theta = \textcolor{#7d6cc4}{\frac{v_r}{l}}\, \textcolor{#3078db}{w_2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{w_1} &\quad \textcolor{#3078db}{\textbf{speed input}\text{: speed minus the reference speed}}
\\ \textcolor{#bd601c}{e_\theta} &\quad \textcolor{#bd601c}{\textbf{heading error}\text{: drives the cross error}}
\\ \textcolor{#7d6cc4}{\tfrac{v_r}{l}} &\quad \textcolor{#7d6cc4}{\textbf{speed over wheelbase}\text{: turn rate per unit steering angle}}
\\ \textcolor{#3078db}{w_2} &\quad \textcolor{#3078db}{\textbf{steering input}\text{: the steering angle (zero on the plan)}}
\end{aligned}
```

OBC prints $`\dot e_y = e_\theta`$. Its matrix $`A_d`$ on p.2-5 gives $`\dot e_y = v_r e_\theta`$, and the law below needs that factor (ours).

OBC places the lateral poles at the roots of $`s^2 + a_1 s + a_2`$ for each speed. The law is:

```math
w_1 = -\textcolor{#c05192}{\lambda_1} e_x, \qquad w_2 = -\textcolor{#7d6cc4}{\frac{l}{v_r}}\left(\frac{\textcolor{#c05192}{a_2}}{v_r}\, e_y + \textcolor{#c05192}{a_1} e_\theta\right)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda_1} &\quad \textcolor{#c05192}{\textbf{longitudinal gain}\text{: puts the }e_x\text{ pole at }-\lambda_1}
\\ \textcolor{#7d6cc4}{\tfrac{l}{v_r}} &\quad \textcolor{#7d6cc4}{\textbf{speed schedule}\text{: cancels the factor }\tfrac{v_r}{l}\text{ of the model}}
\\ \textcolor{#c05192}{a_2} &\quad \textcolor{#c05192}{\textbf{stiffness coefficient}\text{: pulls the cross error back to zero}}
\\ \textcolor{#c05192}{a_1} &\quad \textcolor{#c05192}{\textbf{damping coefficient}\text{: damps the swing of the cross error}}
\end{aligned}
```

The steering gains scale with $`1/v_r^2`$ and $`1/v_r`$. The response time is then the same at each speed (Figure 2.2b).

**Do.** Run check d. It uses the repository class `LimeUnicycleLQR` and does not change it.

```bash
cd repository root && /data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m fundamentals.closed_loop.obc_crosscheck
```

The class designs one LQR gain at `v_nom = 0.20` m/s ([`isaac-sim/lime_lab/control.py:85`](../../isaac-sim/lime_lab/control.py)).
Its model has the speed inside: `A[1, 2] = v_nom * dt` (`control.py:101`).
The unicycle has $`\dot e_y = v e_\theta`$ and $`\dot e_\theta = \omega`$. One factor of speed is missing against the car.
Thus our pole-invariant schedule scales only the cross gain: $`\omega = -(a_2/v) e_y - a_1 e_\theta`$ (ours).

```math
\textcolor{#3078db}{\omega} = -\textcolor{#c05192}{(a_2/v)} e_y - \textcolor{#c05192}{a_1} e_\theta
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\omega} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: the steering input of the unicycle}}
\\ \textcolor{#c05192}{(a_2/v)} &\quad \textcolor{#c05192}{\textbf{cross gain}\text{: grows as the speed falls}}
\\ \textcolor{#c05192}{a_1} &\quad \textcolor{#c05192}{\textbf{damping coefficient}\text{: heading gain, the same at each speed}}
\end{aligned}
```

**Observe.** Start 0.10 m beside a straight line. Settle means: the cross error stays below 5 mm. Measured:

| Speed [m/s] | Law | Cross gain | Slow pole [1/s] | Settle time [s] | Settle distance [m] | LQR cost against the optimum |
|---:|---|---:|---:|---:|---:|---:|
| 0.05 | Fixed LQR (`v_nom = 0.20`) | 6.82 | -0.083 | 36.4 | 1.82 | 1.0020 |
| 0.05 | LQR solved again at this speed | 6.83 | -0.088 | 34.1 | 1.71 | 1.0000 |
| 0.05 | Pole-invariant schedule | 27.28 | -0.355 | 8.6 | 0.43 | 2.1048 |
| 0.10 | Fixed LQR | 6.82 | -0.169 | 18.0 | 1.80 | 1.0009 |
| 0.10 | LQR solved again | 6.83 | -0.177 | 17.2 | 1.72 | 1.0000 |
| 0.10 | Pole-invariant schedule | 13.64 | -0.355 | 8.7 | 0.87 | 1.2405 |
| 0.20 | All three laws (the design point) | 6.82 | -0.355 | 8.7 | 1.74 | 1.0000 |
| 0.30 | Fixed LQR | 6.82 | -0.564 | 5.6 | 1.69 | 1.0008 |
| 0.30 | LQR solved again | 6.81 | -0.535 | 5.9 | 1.77 | 1.0000 |
| 0.30 | Pole-invariant schedule | 4.55 | -0.355 | 8.7 | 2.62 | 1.0744 |

![Gain schedule](../../fundamentals/closed_loop/figures/obc_03_gain_schedule.png)

What the numbers teach (ours):

| Observation | Why |
|---|---|
| A second LQR solve for each speed gains almost nothing: 0.2 % of cost or less. | The cross gain is $`\sqrt{q_y / r_\omega}`$ in continuous time. It does not depend on the speed. |
| The fixed gain settles after 1.7 m to 1.8 m at each speed. | The cross error falls with distance, not with time: $`\dot e_y = v e_\theta`$. |
| Thus the fixed gain is 4.2 times slower at 0.05 m/s than at 0.20 m/s. | The slow pole is proportional to the speed: -0.083 against -0.355 per second. |
| The pole-invariant schedule settles in 8.6 s to 8.7 s at each speed. | It holds the poles. This is the result of Figure 2.2b. |
| The price at 0.05 m/s: 2.1 times the LQR cost. The turn-rate limit of 1.5 rad/s (`constants.py:32`) is active. | The cross gain is 4 times larger. OBC says it: low speed needs high gain (p.2-6). |
| The fixed gain would oscillate above 0.65 m/s. | The damping ratio falls below 1. The Lime limit is 0.35 m/s (`constants.py:31`), so this case does not occur. |
| `LimeUnicycleLQR(v_nom=0.0)` and `LimeUnicycleLQR(v_nom=0.03)` raise `RuntimeError`. | At zero speed the cross error is not reachable (p.2-6). At 0.03 m/s the recursion needs more than 10,000 steps (`lqr.py:50`). |

What does the fixed-speed design lose? Measured: 0.2 % of its own cost or less, and the constant response time.
If the task needs the same response time at each speed, use the pole-invariant schedule and check the input limit.

With a speed that changes between 0.05 and 0.30 m/s and four sideways kicks of 50 mm (measured):

| Law | RMS cross error [mm] | Largest turn rate [rad/s] |
|---|---:|---:|
| Fixed LQR | 19.6 | 0.34 |
| LQR, interpolated between 4 design speeds | 19.3 | 0.34 |
| Pole-invariant, interpolated between 4 design speeds | 14.6 | 1.33 |
| Pole-invariant, exact $`1/v`$ | 15.0 | 1.29 |

Interpolation has an error. At 0.075 m/s the exact cross gain is 18.19. The interpolated cross gain is 20.46.

**Teach-back question.** Why does the cross gain of the pole-invariant schedule grow when the speed falls?
What happens to the gain and to the robot at $`v = 0`$?

**Gap check.**

| Topic | State in the repository |
|---|---|
| Gain schedule | Not in the lesson. Check d is the first code for it. `so101.design_lqr` linearizes once (`so101.py:77`). |
| Flatness for tracking | [`flat_tracking.py:57`](../../fundamentals/closed_loop/flat_tracking.py) uses feedback linearization through the flat output. OBC uses flatness for feedforward (p.2-15). |
| Flat trajectories with cost and limits | Not covered. `flat_tracking.py:16` solves the square system (2.6) only (Example 2.3 goes further). |
| Stability of a fast schedule | Not tested (Exercise 2.4). |

---

## 6. Chapter 3: optimal control

Give each motion a cost. The optimal control is the input with the lowest cost.
For a linear model and a quadratic cost, the optimal control is a constant gain times the state.

**Analogy.** A taxi meter that charges for the distance to the goal and for fuel.
LQR is the driving style with the lowest bill. The matrix $`P`$ is the bill from each start state.

| Concept | Statement (paraphrased) | OBC |
|---|---|---|
| Optimal control problem | $`\min_u \int_0^T L(x, u)\,dt + V(x(T))`$ subject to $`\dot x = f(x, u)`$, $`u \in \Omega`$, $`\psi(x(T)) = 0`$ | p.3-4 to 3-5 |
| Hamiltonian | $`H = L + \lambda^T f`$. The vector $`\lambda(t)`$ is the costate. | p.3-6 |
| Theorem 3.1 (maximum principle) | At the optimum: $`\dot x = (\partial H/\partial\lambda)^T`$, $`-\dot\lambda = (\partial H/\partial x)^T`$, and $`u`$ minimizes $`H`$. | p.3-6 |
| Meaning of Theorem 3.1 | A necessary condition. It gives a boundary value problem with $`2n`$ end conditions. | p.3-6 |
| Bang-bang control | Minimum time with $`\lvert u\rvert \le 1`$: $`u = -\mathrm{sgn}(\lambda^T B)`$. | Example 3.3, p.3-9 to 3-10 |
| Riccati differential equation | $`-\dot P = PA + A^T P - P B Q_u^{-1} B^T P + Q_x`$, $`P(T) = P_1`$. Solve backward in time. | (3.7), p.3-12 |
| Algebraic Riccati equation | $`PA + A^T P - P B Q_u^{-1} B^T P + Q_x = 0`$, $`K = Q_u^{-1} B^T P`$ | (3.9), p.3-13 |
| Theorem 3.2 (LQR) | $`(A, B)`$ reachable, $`Q_x \ge 0`$, $`Q_u \gt0`$, $`Q_x = H^T H`$ with $`(A, H)`$ observable. | p.3-14 |
| Result of Theorem 3.2 | $`u = -Q_u^{-1} B^T P x`$ is optimal. The lowest cost is $`J^* = x^T(0) P x(0)`$. | p.3-14 |
| Weights, rule of Bryson and Ho | Weight = inverse square of the largest allowed value. Then tune. | Section 3.6, p.3-15 |
| Output weights | $`Q_x = H^T H`$, $`Q_u = \rho I`$: $`\rho`$ trades output error against input effort. | p.3-15 |
| Cost-to-go and HJB | $`\partial J^*/\partial t = -H(x, u^*, \partial J^{*T}/\partial x)`$. The costate is the slope of the cost-to-go. | (3.11), p.3-17 to 3-18 |
| Integral action | Add the state $`\dot z = h(x) - h(x_d)`$. Law: $`u = u_d - K(\xi - \xi_d)`$ with $`\xi = (x, z)`$. | (3.12), (3.13), p.3-18 to 3-19 |

**Example 3.4 (p.3-14 to 3-15): double integrator.** The double integrator models a mass that a force moves.
Its Riccati equation (3.9) has a closed form. With $`Q_x = \mathrm{diag}(q^2, 0)`$ and $`Q_u = 1`$:

```math
\textcolor{#3078db}{P} = \begin{bmatrix} \sqrt{2q^3} & q \\ q & \sqrt{2q} \end{bmatrix}, \qquad \textcolor{#c05192}{K} = \begin{bmatrix} q & \sqrt{2q} \end{bmatrix}, \qquad \textcolor{#7d6cc4}{\omega_0} = \sqrt{q}, \qquad \textcolor{#7d6cc4}{\zeta} = \frac{1}{\sqrt 2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P} &\quad \textcolor{#3078db}{\textbf{Riccati matrix}\text{: the lowest cost is }x^T(0) P x(0)}
\\ \textcolor{#c05192}{K} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: the law is }u = -Kx}
\\ \textcolor{#7d6cc4}{\omega_0} &\quad \textcolor{#7d6cc4}{\textbf{natural frequency}\text{: sets the speed of the response}}
\\ \textcolor{#7d6cc4}{\zeta} &\quad \textcolor{#7d6cc4}{\textbf{damping ratio}\text{: sets the overshoot of the response}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/15_lqr.py`](../../interactive_math/robotics/15_lqr.py).

**Do.** Run the tests of check b.

```bash
cd repository root && /data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests/test_obc_crosscheck.py -k "lqr or pvtol"
```

**Observe.** Measured: `lqr.py` against the closed form and against python-control 0.10.2.
"Gap" is the largest entry of the difference, relative to the largest entry.

| Case | Our function | Result | Gap of $`K`$ | Gap of $`P`$ |
|---|---|---|---:|---:|
| Example 3.4, $`q = 0.5`$ | `lqr.lqr_continuous` | $`K = [0.5, 1.0]`$, $`\omega_0 = 0.707`$, $`\zeta = 0.7071`$ | 0 (`control.lqr`), 8e-16 (closed form) | 0, 8e-16 |
| Example 3.4, $`q = 1`$ | `lqr.lqr_continuous` | $`K = [1.0, 1.4142]`$, $`\omega_0 = 1.0`$, $`\zeta = 0.7071`$ | 0, 6e-16 | 0, 9e-16 |
| Example 3.4, $`q = 4`$ | `lqr.lqr_continuous` | $`K = [4.0, 2.8284]`$, $`\omega_0 = 2.0`$, $`\zeta = 0.7071`$ | 0, 4e-16 | 0, 6e-16 |
| Lesson Problem 4, $`Q = I`$, $`R = 10`$ | `lqr.lqr_discrete_infinite` | $`K = [0.2054, 0.7835]`$, 41 steps | 2e-15 (`control.dlqr`) | 1e-14 |
| Exercise 4.5 plant | `lqr.lqr_discrete_infinite` | $`K = [0.4805, 1.2496]`$, 23 steps | 7e-15 | 4e-14 |
| Exercise 4.4 plant | `lqr.lqr_discrete_infinite` | $`K = [0.4880, 3.0961]`$, 319 steps | 5e-15 | 3e-14 |
| PVTOL at hover, continuous | `lqr.lqr_continuous` | Largest real part of the poles: -0.629 | 0 | 0 |
| PVTOL at hover, Euler step 0.05 s | `lqr.lqr_discrete_infinite` | Spectral radius 0.969, 413 steps | 2e-11 | 5e-12 |

The gap of 0 in continuous time has a plain reason. Without Slycot, python-control calls the same SciPy solver as `lqr.py`.
The discrete rows are an independent check. Our code iterates the Riccati step. python-control solves the DARE.
PVTOL model: our function `pvtol` (equation 2.9) with the weights of Example 3.5 (p.3-16).
`systems.linearize` against `control.linearize`: gap of $`A`$ 5e-7, gap of $`B`$ 0.

**Teach-back question.** In Example 3.4 the damping ratio is 0.707 for each $`q`$. What does $`q`$ change?
Explain $`J^* = x^T(0) P x(0)`$ to a friend with the taxi meter.

**Gap check.**

| Topic | State in the repository |
|---|---|
| Maximum principle, bang-bang, singular extremals | No code. The PoRA open-loop digest has text only. |
| Riccati differential equation (3.7) | Discrete analog only: `lqr.py:35` `lqr_discrete_finite`. |
| Conditions of Theorem 3.2 | `lqr.py` does not check reachability or observability. |
| Rule of Bryson and Ho | Not used. `so101.py:77` uses hand-set diagonal weights. |
| LQR with integral action | Not covered. The integral term exists in `pid.py:11` only. |

---

## 7. Chapter 4: receding horizon control

Plan for a short horizon. Apply the first piece of the plan. Plan again.
A short plan is blind after its horizon. The terminal cost tells the plan what the future costs.
With the right terminal cost the loop is stable for each horizon.

**Analogy.** You drive in fog and your lights reach 30 m.
If you assume a free road after 30 m, you drive too fast.
The terminal cost is an honest estimate of the road that you cannot see.

| Concept | Statement (paraphrased) | OBC |
|---|---|---|
| RHC problem | At each $`t_i`$: minimize $`\int_{t_i}^{t_i+T} L\,d\tau + V(x(t_i + T))`$ from the current state, with limits. | (4.1), p.4-2 |
| Update rule | Apply the input for $`\Delta T \lt T`$. Then solve again. | Figure 4.2, p.4-3 |
| Risk | A short horizon can pick short-term behavior that leads away from the long-term solution. | p.4-3 |
| Best terminal cost | $`V = J^*`$, the cost-to-go of the infinite horizon. Then the short and the long problem agree. | p.4-4 |
| Theorem 4.1 | If $`\min_{u \in \mathcal U} \left(\frac{\partial V}{\partial x} f(x, u) + L(x, u)\right) \le 0`$ near the origin, RHC is exponentially stable. | (4.3), p.4-5 |
| Scope of Theorem 4.1 | It holds for each horizon $`T \gt0`$ and each update time $`\Delta T \in (0, T]`$. | p.4-5 |
| Control Lyapunov function | Positive definite $`V`$ with $`\inf_u \frac{\partial V}{\partial x} f(x, u) \lt0`$ for $`x \ne 0`$. | Definition 4.1, p.4-6 |
| CLF from LQR | $`V = x^T P x`$ with $`P`$ from the Riccati equation of the linearization. Valid near the equilibrium. | (4.5), (4.6), p.4-6 |
| Discrete condition | $`\min_u V(f(x, u)) - V(x) + L(x, u) \le 0`$ for all $`x`$. | Exercise 4.5(b), p.4-30 |
| Shooting | Guess the input, integrate the model, adjust. Simple. | p.4-7 |
| Collocation | Optimize states and inputs at grid points. Better conditioned. | (4.7), p.4-8 to 4-9 |
| Inverse optimality | Each stabilizing gain $`u = -Kx`$ (with conditions) is optimal for some cost. So RHC can copy a linear design. | (4.19), p.4-16 to 4-20 |
| Ducted fan experiment | Without the terminal cost, or without input limits, the experiment was unstable. | p.4-24 to 4-25 |
| Real-time numbers | Typical vehicle: horizon 10 s to 60 s, update 10 ms to 100 ms. | p.4-7 |

Exercise 4.5(b) states the condition of Theorem 4.1 in discrete time.
At each state, some input must lower the terminal cost by at least the stage cost.
The column "CLF margin" of Exercise 4.5 checks it.

```math
\min_u \textcolor{#3078db}{V}(\textcolor{#7d6cc4}{f(x, u)}) - \textcolor{#3078db}{V}(x) + L(x, u) \le 0
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{V} &\quad \textcolor{#3078db}{\textbf{terminal cost}\text{: estimated cost after the horizon}}
\\ \textcolor{#7d6cc4}{f(x, u)} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: the state one step later}}
\end{aligned}
```

**Exercise 4.4 (p.4-29).** On this plant, a short horizon can make RHC unstable. The plant and its output are:

```math
x[k+1] = \begin{bmatrix} 1 & 0.1 \\ 0 & \textcolor{#7d6cc4}{2} \end{bmatrix} x[k] + \begin{bmatrix} 0 \\ 0.5 \end{bmatrix} \textcolor{#3078db}{u[k]}, \qquad \textcolor{#168874}{y} = \begin{bmatrix} 1 & 0 \end{bmatrix} x
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{2} &\quad \textcolor{#7d6cc4}{\textbf{unstable pole}\text{: without input the second state doubles each step}}
\\ \textcolor{#3078db}{u[k]} &\quad \textcolor{#3078db}{\textbf{input}\text{: RHC computes it at each step}}
\\ \textcolor{#168874}{y} &\quad \textcolor{#168874}{\textbf{output}\text{: the first state only}}
\end{aligned}
```

Cost $`\sum_{i=0}^{N-1} (y^2 + u^2) + y^2[k+N]`$. The plant has an unstable pole at 2.

```math
\sum_{i=0}^{\textcolor{#7d6cc4}{N}-1} (y^2 + u^2) + \textcolor{#3078db}{y^2[k+N]}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: number of steps in one plan}}
\\ \textcolor{#3078db}{y^2[k+N]} &\quad \textcolor{#3078db}{\textbf{terminal cost}\text{: prices only the output at the end}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/16_mpc.py`](../../interactive_math/robotics/16_mpc.py).

**Do.** Run check a. Without limits, the RHC law is $`u = -Kx`$.
$`K`$ is the first gain of the finite-horizon recursion `lqr.lqr_discrete_finite` (`lqr.py:35`).

```bash
cd repository root && /data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests/test_obc_crosscheck.py -k "exercise or cvxpy"
```

**Observe.** Measured: the largest absolute eigenvalue of the loop. Above 1 the loop is unstable.

| Horizon $`N`$ | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 12 | 40 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Terminal cost $`y^2`$ (the exercise) | 2.000 | 1.990 | 1.931 | 1.691 | 1.116 | 0.867 | 0.954 | 0.974 | 0.982 | 0.954 |
| Terminal cost $`x^T P x`$, $`P`$ from the DARE | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 | 0.951 |

| Statement of the exercise | Our result |
|---|---|
| Part (c): $`N = 3`$ gives $`K = [0.1948, 0.1168]`$. | $`K = [0.1948, 0.1168]`$. |
| Part (d): the loop with $`N = 3`$ is unstable. | Spectral radius 1.931. |
| Part (d): smallest stable horizon. | $`N = 6`$ (radius 0.867). Each horizon from 6 to 40 is stable. |
| Part (e): with the `dlqr` cost-to-go, $`N = 1`$ to 5 are stable. | Stable for $`N = 1`$ to 40. The gain is the LQR gain $`[0.4880, 3.0961]`$ each time. |
| Ours: the lesson controller `mpc.run_mpc` with $`N = 3`$, wide limits. | First input -0.19477 from cvxpy and from the recursion. |
| Ours: 10 steps from $`x = (1, 0)`$. | State norm 1.00 to 76.5 with cost $`y^2`$. State norm 1.00 to 0.75 with the DARE cost. |

![Horizon and stability](../../fundamentals/closed_loop/figures/obc_01_horizon_stability.png)

**Exercise 4.5 (p.4-30).** The plant is the double integrator of Example 4.1 with a sample time of 1 s:

```math
x[k+1] = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix} \textcolor{#3078db}{x} + \begin{bmatrix} 0 \\ 1 \end{bmatrix} \textcolor{#3078db}{\mathrm{clip}(u)}, \qquad \lvert u\rvert \le \textcolor{#7d6cc4}{1}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x} &\quad \textcolor{#3078db}{\textbf{state}\text{: position and velocity}}
\\ \textcolor{#3078db}{\mathrm{clip}(u)} &\quad \textcolor{#3078db}{\textbf{clipped input}\text{: the input cut to the limit}}
\\ \textcolor{#7d6cc4}{1} &\quad \textcolor{#7d6cc4}{\textbf{input limit}\text{: the largest input size}}
\end{aligned}
```

Weights $`Q_x = \mathrm{diag}(1, 0)`$, $`Q_u = 1`$, $`P_1 = \mathrm{diag}(0.1, 0.1)`$, start $`x_0 = (2, 1)`$.
We run `mpc.run_mpc` for 30 steps. The sweep over the horizon is ours.

| Terminal cost | CLF margin | Cost, $`N = 1`$ | Cost, $`N = 2`$ | Cost, $`N = 3`$ | Cost, $`N = 5`$ |
|---|---:|---:|---:|---:|---:|
| $`P_1 = 0.1 I`$ (the book) | +1.011 | 2799.24 | 88.19 | 29.82 | 29.25 |
| $`P`$ from the DARE | 0.000 | 29.25 | 29.25 | 29.25 | 29.25 |
| $`0.1 P`$ | +1.022 | 46.24 | 32.44 | 29.33 | 29.25 |
| $`10 P`$ | -7.206 | 29.39 | 29.61 | 29.28 | 29.25 |

"CLF margin" is the largest eigenvalue of `riccati_step(V) - V` (ours).
A margin of zero or less means: the condition of Exercise 4.5(b) holds at each state, without the input limit.
The cost of a horizon of 30 steps is 29.25. That is the reference.

What the numbers teach (ours):

| Observation | Why |
|---|---|
| With the DARE cost the result does not depend on the horizon. | $`x^T P x`$ is the true cost of the future. The short problem equals the long problem (p.4-4). |
| With $`P_1`$ and $`N = 1`$ the cost is 96 times higher. The position does not come back. | The loop has an eigenvalue of 1.000. A horizon of one step does not see the position error. |
| $`10P`$ is stable but a little worse than $`P`$. | The condition holds (margin -7.2). The plan pays too much for the end state. |
| $`0.1P`$ and $`P_1`$ fail the condition, yet $`N = 5`$ gives 29.25. | The condition is sufficient, not necessary. A long horizon repairs a weak terminal cost. |
| With the limit $`\lvert u\rvert \le 1`$ the condition fails at 2 of 30 visited states, also for the DARE cost. | The limit is active at these states. The guarantee is local (p.4-12 to 4-13). |

**Teach-back question.** Horizon 6 is stable and horizon 3 is not. Why does the DARE terminal cost make horizon 1 stable?
Use the fog analogy.

**Gap check.**

| Topic | State in the repository |
|---|---|
| Nonlinear RHC with limits | Not covered. `mpc.py` is linear. `ilqr.py` has no limits. |
| Shooting and collocation | Present, not named. `mpc.py:24-29` optimizes states and inputs together. `ilqr.py:47` rolls the model out. |
| Compute delay of the solver | Not modeled (Figure 4.9). |
| B-spline RHC with flatness, inverse optimality | Not covered (section 4.4; equation 4.19). |

---

## 8. Chapter 5: stochastic systems

Noise is a signal that you know only by its statistics.
A linear system turns white noise into a state with a covariance. You can compute that covariance before any experiment.

**Analogy.** A swing in gusty wind. You cannot predict one gust.
You can predict how wide the swing moves on average.

| Concept | Statement (paraphrased) | OBC |
|---|---|---|
| Discrete random process | $`X[k+1] = A X[k] + B u[k] + F V[k]`$, $`Y[k] = C X[k] + W[k]`$ | (5.11), p.5-9 |
| White noise | Zero mean, $`R(t_1, t_2) = Q\,\delta(t_2 - t_1)`$. $`Q`$ is the intensity. The variance is infinite. | p.5-14 |
| Linear system with noise | $`\dot X = A X + F V`$, $`Y = C X`$ | (5.13), p.5-14 |
| Proposition 5.2 | The covariance obeys $`\dot P = A P + P A^T + F R_V F^T`$. | p.5-16 |
| Proposition 5.3 | Steady state: $`A P + P A^T + F R_V F^T = 0`$, $`R_Y(\tau) = C R_X(\tau) C^T`$. Function `ct.lyap`. | (5.15), p.5-16 |
| Example 5.3 | $`\dot X = -aX + V`$, $`Y = cX`$: steady correlation $`r(\tau) = \frac{c^2 Q}{2a} e^{-a\tau}`$. | p.5-17 |
| Ornstein-Uhlenbeck process | Correlation $`\frac{Q}{2\omega_0} e^{-\omega_0 \lvert\tau\rvert}`$, spectral density $`Q / (\omega^2 + \omega_0^2)`$. | Definition 5.7, p.5-13; p.5-17 to 5-18 |
| Spectral density of the output | $`S_Y(\omega) = H(-j\omega)\, Q\, H(j\omega)`$ | Section 5.5, p.5-17 to 5-20 |
| python-control | `ct.white_noise(timepts, Q)`, `ct.correlation(timepts, X)`. | Section 5.6, p.5-19 to 5-21 |

**Do and observe.** The discrete form of Proposition 5.2 is equation (7.3): $`P[k+1] = A P[k] A^T + F R_V F^T`$.
`kalman.predict` (`kalman.py:22`) is this step. We iterate it for the LQR loop of check c (ours).

```math
P[k+1] = \textcolor{#7d6cc4}{A} \textcolor{#bd601c}{P[k]} \textcolor{#7d6cc4}{A^T} + \textcolor{#bd601c}{F R_V F^T}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{system matrix}\text{: carries the spread to the next step}}
\\ \textcolor{#bd601c}{P[k]} &\quad \textcolor{#bd601c}{\textbf{state covariance}\text{: spread of the state at step }k}
\\ \textcolor{#bd601c}{F R_V F^T} &\quad \textcolor{#bd601c}{\textbf{disturbance term}\text{: spread that the disturbance adds each step}}
\end{aligned}
```

| Check | Measured |
|---|---|
| The steady covariance is a fixed point: $`P = A P A^T + F R_V F^T`$. | Residual 0. |
| Cost of the LQR loop from the covariance, $`\mathrm{tr}((Q + K^T R K) P)`$. | 0.028572 |
| The same cost from the Riccati matrix, $`\mathrm{tr}(S F R_V F^T)`$. | 0.028572 |
| The same cost from 3.2 million sampled steps. | 0.028536 |

The notebook `stochastic-linsys.ipynb` compares the sampled correlation of Example 5.3 with the formula.
Its plots come out. Two of its print cells fail with NumPy 2.5 (section 13).

**Teach-back question.** White noise has an infinite variance in continuous time.
Why does the state of $`\dot X = -aX + V`$ have a finite variance?

**Gap check.** The repository has no white-noise helper for continuous time, no correlation estimate and no spectral density.
This digest does not test Example 5.3 or the spectral density with our own code.

---

## 9. Chapter 6: Kalman filtering and LQG

The filter keeps an estimate and a covariance.
The model moves the estimate forward. Each measurement pulls the estimate toward the sensor.
The pull is strong when the sensor is good and the model is poor.

**Analogy.** A ship at night. The navigator computes the position from speed and heading.
A star fix corrects the position. A good fix moves the pin far. A poor fix moves it a little.

| Concept | Statement (paraphrased) | OBC |
|---|---|---|
| Model | $`\dot X = A X + B u + F V`$, $`Y = C X + W`$. $`V`$ and $`W`$ are white, Gaussian, not correlated. | p.6-1 to 6-2 |
| Theorem 6.1 (Kalman-Bucy) | $`\dot{\hat x} = A \hat x + B u - L(C \hat x - y)`$, $`L = P C^T R_W^{-1}`$ | p.6-2 |
| Covariance of Theorem 6.1 | $`\dot P = A P + P A^T - P C^T R_W^{-1} C P + F R_V F^T`$ | p.6-2 |
| Reading of the equation | $`A P + P A^T + F R_V F^T`$ is the prediction part. $`-P C^T R_W^{-1} C P`$ is the correction part. | p.6-2 to 6-3 |
| Steady state | Constant $`L`$ from the algebraic equation. Function `ct.lqe`. The innovation is white. | p.6-3 to 6-4 |
| Extended Kalman filter | Predict with the nonlinear model. Compute the gain from the linearization at the estimate. | p.6-4 to 6-5 |
| Parameter estimation | Add the parameter as a state with $`\dot\xi = 0`$. Run an EKF on the larger state. | Example 6.2, p.6-5 to 6-6 |
| LQG problem | Minimize $`\mathbb E \int (Y - y_d)^T Q_y (Y - y_d) + (U - u_d)^T Q_u (U - u_d)\,dt`$. | p.6-6 |
| Theorem 6.2 (separation) | Optimal: $`u = u_d - K(\hat x - x_d)`$. Design $`L`$ without the controller. Design $`K`$ without the noise. | p.6-7 |

**Do.** Run check c. The plant is ours: a cart with a random force and a noisy position sensor.
Step 0.1 s, $`R_V = 1`$, $`R_W = 0.01`$, LQR weights $`Q = \mathrm{diag}(1, 0)`$, $`R = 0.1`$.
Theorem 6.2 is in continuous time. Our check is the discrete form (ours).

```bash
cd repository root && /data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests/test_obc_crosscheck.py -k "lqg or separation"
```

The prediction for the cost of one step uses the two designs alone (ours):

```math
J = \underbrace{\mathrm{tr}(\textcolor{#3078db}{S}\, F \textcolor{#bd601c}{R_V} F^T)}_{\text{LQR with the true state}} + \underbrace{\mathrm{tr}\big((R + B^T \textcolor{#3078db}{S} B)\, \textcolor{#c05192}{K}\, \textcolor{#bd601c}{P[k \mid k]}\, \textcolor{#c05192}{K^T}\big)}_{\text{price of the estimation error}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{S} &\quad \textcolor{#3078db}{\textbf{Riccati matrix}\text{: cost-to-go of the LQR}}
\\ \textcolor{#bd601c}{R_V} &\quad \textcolor{#bd601c}{\textbf{disturbance covariance}\text{: spread of the random force}}
\\ \textcolor{#c05192}{K} &\quad \textcolor{#c05192}{\textbf{LQR gain}\text{: turns the estimate into the input}}
\\ \textcolor{#bd601c}{P[k \mid k]} &\quad \textcolor{#bd601c}{\textbf{corrected covariance}\text{: spread of the estimation error}}
\end{aligned}
```

$`S`$ is the Riccati matrix of the LQR. $`P[k \mid k]`$ is the corrected covariance of the filter.

**Observe.** Measured cost for one step, $`\mathbb E(x^T Q x + u^T R u)`$, 3.2 million sampled steps:

| Controller reads | Predicted | Sampled |
|---|---:|---:|
| The true state (plain LQR) | 0.02857 | 0.02854 |
| The Kalman estimate $`\hat X[k \mid k]`$ (LQG) | 0.07441 | 0.07428 |
| No filter: position $`= y`$, velocity $`= (y - y_{before}) / 0.1`$ | none | 1.48183 |

| Check of the separation | Measured |
|---|---|
| The formula above against a Lyapunov equation of the full loop. | 0.0744073526 both. |
| Scale $`K`$ by 0.4 to 1.8, keep $`L`$. | The cost is lowest at scale 1.0. |
| Scale $`L`$ by 0.4 to 1.8, keep $`K`$. | The cost is lowest at scale 1.0. |
| Search all four gain entries at once, from a wrong start (cost 0.08417). | The search returns the LQR gain and the Kalman gain. Gap 3e-8. |

![Kalman and LQG](../../fundamentals/closed_loop/figures/obc_02_kalman_lqg.png)

What the numbers teach (ours): the filter is worth a factor of 20 here (1.482 against 0.074).
The estimation error still costs 0.046 for each step. No controller gain removes that part.

**Teach-back question.** The LQR gain ignores the noise. The Kalman gain ignores the controller.
Why is the pair still the best pair? Which term of the cost formula does each gain control?

**Gap check.**

| Topic | State in the repository |
|---|---|
| Kalman-Bucy filter in continuous time, `ct.lqe` | Not covered. Our filter is discrete (`kalman.py`). |
| EKF | Discrete EKF in `isaac-sim/lime_lab/sensor_fusion.py:52`. OBC shows the continuous EKF. |
| Parameter states | `sensor_fusion.py:127` gives two bias states a random-walk noise. Same idea as Example 6.2. |
| LQG on a robot | Check c only. Tutorial 06 of `isaac-sim` drives with the EKF pose and a waypoint law. |

---

## 10. Chapter 7: sensor fusion in discrete time

In discrete time the filter has two steps.
The predict step moves time forward and raises the covariance. The correct step uses a measurement and lowers it.
Two sensors of the same quantity get weights by the inverse of their variance.

**Analogy.** Two friends read the room temperature. One thermometer has a variance 9 times smaller.
Give that reading 9 times the weight: 90 % and 10 %.

| Concept | Statement (paraphrased) | OBC |
|---|---|---|
| Covariance of the state | $`P[k+1] = A P[k] A^T + F R_V[k] F^T`$ | (7.3), p.7-2 |
| Estimator form | $`\hat X[k+1] = A \hat X[k] + B u[k] - L[k](C \hat X[k] - Y[k])`$ | (7.8), p.7-3 |
| Theorem 7.2 | $`L[k] = A P[k] C^T (R_W + C P[k] C^T)^{-1}`$ gives the lowest mean square error. | p.7-3 |
| Covariance of Theorem 7.2 | $`P[k+1] = A P A^T + F R_V F^T - A P C^T R_\epsilon^{-1} C P A^T`$, $`R_\epsilon = R_W + C P C^T`$ | (7.9), p.7-3 |
| Steady gain | Constant $`L`$ if $`P[k]`$ converges. Function `dlqe`. | p.7-4 |
| Predict | $`\hat X[k \mid k-1] = A \hat X[k-1 \mid k-1] + B u[k-1]`$, $`P[k \mid k-1] = A P[k-1 \mid k-1] A^T + F R_V F^T`$ | Section 7.3, p.7-5 |
| Correct | $`\tilde L = P[k \mid k-1] C^T (R_W + C P[k \mid k-1] C^T)^{-1}`$, $`P[k \mid k] = P[k \mid k-1] - \tilde L C P[k \mid k-1]`$ | Section 7.3, p.7-5 |
| Lemma 7.3 | $`\tilde L[k] = P[k \mid k] C^T R_W^{-1}`$ | p.7-5 |
| Sensor weighting | Independent sensors: $`R_W^{-1} = \mathrm{diag}(1/\sigma_i^2)`$. | Section 7.4, p.7-6 to 7-7 |
| Information filter | $`I = P^{-1}`$, $`\hat Z = P^{-1} \hat X`$. The correction is a sum over the sensors. | p.7-7 |
| Moving horizon estimation (MHE) | Minimize a sum of start error, measurement error and disturbance size over a window. | (7.12) to (7.14), p.7-12 to 7-13 |

The gain of the correct step sets how far the sensor pulls the estimate.
It is large when the prediction is less sure than the sensor.

```math
\textcolor{#c05192}{\tilde L} = \textcolor{#bd601c}{P[k \mid k-1]} C^T (\textcolor{#bd601c}{R_W} + C \textcolor{#bd601c}{P[k \mid k-1]} C^T)^{-1}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\tilde L} &\quad \textcolor{#c05192}{\textbf{gain of the correct step}\text{: turns the innovation into a state correction}}
\\ \textcolor{#bd601c}{P[k \mid k-1]} &\quad \textcolor{#bd601c}{\textbf{predicted covariance}\text{: how unsure the prediction is}}
\\ \textcolor{#bd601c}{R_W} &\quad \textcolor{#bd601c}{\textbf{sensor noise covariance}\text{: how unsure the sensor is}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/06_kalman_1d.py`](../../interactive_math/robotics/06_kalman_1d.py).

**Do.** Run the Kalman tests. The file `kalman.py` is new. `fundamentals` had no linear Kalman filter before.

```bash
cd repository root && /data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests/test_obc_crosscheck.py -k "kalman or lemma or information or sensors or missing or filter"
```

**Observe.** Measured on the plant of check c:

| Check | Our value | Reference | Gap |
|---|---|---|---:|
| Gain of Theorem 7.2, `steady_state()["L_pred"]` | $`[0.44, 0.80]`$ | `control.dlqe`: $`[0.44, 0.80]`$ | 3e-12 |
| Covariance $`P[k \mid k-1]`$ | $`[[0.005625, 0.0125], [0.0125, 0.05]]`$ | `control.dlqe` | 1e-12 |
| Gain of the correct step, `L_corr` | $`[0.36, 0.80]`$ | Lemma 7.3: $`P[k \mid k] C^T R_W^{-1}`$ | 2e-16 |
| Link of the two gains | $`L = A \tilde L`$ | measured | 0 |
| The link as p.7-5 prints it, $`\tilde L = A L`$ | does not hold | measured | 0.16 |
| Information form against the stacked correction, two sensors | same estimate, same covariance | `kalman.correct` | 2e-16 |
| Error covariance from 400,000 sampled errors | $`[[0.003606, 0.007982], [0.007982, 0.039954]]`$ | Filter: $`[[0.0036, 0.008], [0.008, 0.04]]`$ | below 0.3 % |
| Variance of the innovation, sampled | 0.015623 | $`R_W + C P C^T = 0.015625`$ | 0.01 % |
| Correlation of the innovation at lag 1 | 0.0004 | 0 (white) | none |
| Predict only, 5 steps: position variance | 0.0056, 0.0087, 0.0129, 0.0185, 0.0257 | grows | none |

`control.dlqe` returns the gain $`L`$ of Theorem 7.2. It does not return the gain $`\tilde L`$ of the correct step.
Use $`L`$ in the one-step form (7.8). Use $`\tilde L`$ in the predictor-corrector form.

**Teach-back question.** `control.dlqe` returns $`[0.44, 0.80]`$. The correct step uses $`[0.36, 0.80]`$.
Which gain goes into which code? Show the link with the matrix $`A`$ of the cart.

**Gap check.**

| Topic | State in the repository |
|---|---|
| Moving horizon estimation | No code and no PoRA digest. This is the largest gap. python-control 0.10.2 has `control.optimal.OptimalEstimationProblem`. |
| UKF and EnKF (p.7-8 to 7-12) | Not reused on purpose. The book says that ChatGPT wrote these sections. Exercise 7.4 says the UKF equations are wrong. |
| Joseph form and NIS gate | `sensor_fusion.py:140` uses both. OBC has the plain form $`P - \tilde L C P`$ and no gate. |
| Asynchronous sensors (Exercise 7.1) | `kalman.run_filter` accepts a missing measurement. No test with two rates. |

---

## 11. Measured cross-check summary

All numbers: `fundamentals/closed_loop/figures/obc_crosscheck.json`, written by Slurm job 26013654.

| Check | Statement | Book value | Our value | Agreement |
|---|---|---|---|---|
| a | Exercise 4.4(c): RHC gain for $`N = 3`$ | $`[0.1948, 0.1168]`$ | $`[0.1948, 0.1168]`$ | 4 digits |
| a | Exercise 4.4(d): the loop is unstable for $`N = 3`$ | unstable | radius 1.931 | yes |
| a | Exercise 4.4(d): smallest stable horizon | asked, not printed | $`N = 6`$ | ours |
| a | Exercise 4.4(e): DARE terminal cost, $`N = 1`$ to 5 | stable | radius 0.951 for $`N = 1`$ to 40 | yes |
| a | `mpc.run_mpc` against the Riccati recursion | none | first input equal, difference below 2e-15 | ours |
| b | Example 3.4: $`K = [q, \sqrt{2q}]`$, $`\zeta = 0.707`$ | closed form | gap 8e-16 | yes |
| b | `lqr.py` against `control.lqr` and `control.dlqr`, 8 cases | none | largest gap of $`K`$: 2e-11 | ours |
| c | `kalman.py` against `control.dlqe` | none | gap of $`L`$: 3e-12 | ours |
| c | Lemma 7.3 | identity | gap 2e-16 | yes |
| c | LQG cost: prediction against samples | none | 0.07441 against 0.07428 (0.2 %) | ours |
| c | Separation: joint search over both gains | Theorem 6.2 | returns both designs, gap 3e-8 | yes |
| d | Example 2.1: scheduled gains hold the response time | Figure 2.2b | 8.6 s to 8.7 s at four speeds | yes |
| d | Fixed gain of `LimeUnicycleLQR` at other speeds | none | cost +0.2 % or less; settle time 5.6 s to 36.4 s | ours |

---

## 12. OBC concept, repository location, status

Status values: "matches" (same equation and sign), "differs" (same idea, other form), "not covered" (no code).
"New" marks code that this digest added.

| OBC concept (reference) | Repository file:line | Status |
|---|---|---|
| Two-degree-of-freedom law $`u = u_d - K(x - x_d)`$ (p.2-4) | `fundamentals/closed_loop/lqr.py:96`, `ilqr.py:28`, `so101.py:113`, `isaac-sim/lime_lab/control.py:119` | matches |
| Linearization about $`(x_d, u_d)`$ (p.2-3) | `fundamentals/closed_loop/systems.py:91` (central differences) | matches; gap 5e-7 to `control.linearize` |
| Gain schedule on speed (Example 2.1, p.2-5) | `isaac-sim/lime_lab/control.py:85` fixes `v_nom = 0.20` | differs: one gain for all speeds |
| Gain schedule, pole-invariant (Example 2.1) | `fundamentals/closed_loop/obc_crosscheck.py:531` `pole_invariant_gain` | new, check d |
| Gain interpolation $`\sum_j \rho_j K_j`$ (p.2-6) | `fundamentals/closed_loop/obc_crosscheck.py:600` `interpolated_gain` | new, check d |
| Flat point-to-point trajectory (2.5), (2.6) | `fundamentals/closed_loop/flat_tracking.py:16` | matches: cubic basis, square system |
| Flat trajectory with cost and limits (Example 2.3) | none | not covered |
| Flatness for tracking (p.2-15) | `fundamentals/closed_loop/flat_tracking.py:57` | differs: feedback linearization, no gain schedule |
| Singular point $`v = 0`$ (p.2-6) | `fundamentals/closed_loop/flat_tracking.py:13` (`V_MIN`) | matches the remark |
| Algebraic Riccati equation (3.9), Theorem 3.2 | `fundamentals/closed_loop/lqr.py:11` | matches, check b |
| Riccati differential equation (3.7) | `fundamentals/closed_loop/lqr.py:35` | differs: discrete time only |
| Discrete LQR, `dlqr` (Exercises 4.4, 4.5) | `fundamentals/closed_loop/lqr.py:23`, `lqr.py:50` | matches, check b |
| Weight choice, rule of Bryson and Ho (section 3.6) | `fundamentals/closed_loop/so101.py:77` | differs: diagonal weights by hand |
| Integral action (3.12), (3.13) | `fundamentals/closed_loop/pid.py:11` | differs: in PID only, not in LQR |
| Maximum principle, bang-bang (sections 3.2, 3.3) | none | not covered |
| Cost-to-go and HJB (3.11) | `fundamentals/closed_loop/ilqr.py:70` (local quadratic form) | differs |
| RHC loop (4.1) | `fundamentals/closed_loop/mpc.py:41` | matches in structure: discrete, linear, convex |
| Terminal cost as CLF (4.3), (4.5) | `fundamentals/closed_loop/demo.py:83` | matches, check a |
| Discrete CLF condition (Exercise 4.5 b) | `fundamentals/closed_loop/obc_crosscheck.py:142` `clf_margin` | new, check a |
| Terminal constraint (p.4-4) | `fundamentals/closed_loop/mpc.py:32` | matches |
| Collocation (4.7) | `fundamentals/closed_loop/mpc.py:24` | differs: discrete analog, not named |
| Nonlinear RHC with limits, compute delay | none | not covered |
| Inverse optimality (4.19), B-spline RHC (4.15) | none | not covered |
| Covariance of a linear system (5.15), (7.3) | `fundamentals/closed_loop/kalman.py:22`, `obc_crosscheck.py:408` | new, discrete time only |
| Spectral density (section 5.5) | none | not covered |
| Kalman-Bucy filter, `lqe` (Theorem 6.1) | none | not covered |
| Extended Kalman filter (p.6-4) | `isaac-sim/lime_lab/sensor_fusion.py:52`, `sensor_fusion.py:96` | differs: discrete time |
| Parameter states (Example 6.2) | `isaac-sim/lime_lab/sensor_fusion.py:127` (bias states) | differs: random walk, not $`\dot\xi = 0`$ |
| LQG separation (Theorem 6.2) | `fundamentals/closed_loop/obc_crosscheck.py:462` `lqg_separation` | new, check c, discrete time |
| Discrete Kalman filter (Theorem 7.2) | `fundamentals/closed_loop/kalman.py:70`, `kalman.py:80` | new, check c |
| Predictor-corrector form (section 7.3) | `fundamentals/closed_loop/kalman.py:22`, `kalman.py:36` | new, matches |
| Predictor-corrector form (section 7.3) | `isaac-sim/lime_lab/sensor_fusion.py:96`, `sensor_fusion.py:140` | differs: Joseph form, NIS gate |
| Stacked sensors (section 7.4) | `isaac-sim/lime_lab/sensor_fusion.py:162` | matches |
| Information filter (p.7-7) | `fundamentals/closed_loop/kalman.py:52` | new, matches |
| UKF, EnKF (p.7-8 to 7-12) | none | not covered, on purpose |
| Moving horizon estimation (7.14) | none | not covered |
| Bode, Nyquist, Gang of Four (chapter 1) | none | not covered |

---

## 13. Notebook verification

The book page gives 13 notebooks. They hold no saved outputs.
Slurm job 26013654 ran each notebook with `nbclient` in the uv environment (python-control 0.10.2).
The notebooks name python-control 0.9.3 or higher as their version.
Report: `third_party/_web/obc/run_report.json`. Notebooks with plots: `third_party/_web/obc/executed/`. Both are not in git.

| Notebook | Chapter | Result | Time [s] | Code cells run | Figures | First error |
|---|---:|---|---:|---:|---:|---|
| `intro-iosys.ipynb` | 1 | pass | 2.2 | 12 of 12 | 2 | none |
| `intro-xferfcn.ipynb` | 1 | pass | 4.5 | 14 of 15 | 10 | none |
| `servomech-python_template.ipynb` | 1 | fail | 3.3 | 8 of 9 | 0 | `NameError: name 'controller' is not defined` (1 cell) |
| `trajgen-flatness.ipynb` | 2 | pass | 3.2 | 8 of 9 | 5 | none |
| `trajgen-gainsched.ipynb` | 2 | pass | 1.9 | 7 of 8 | 2 | none |
| `optimal-kincar.ipynb` | 3 | pass | 14.6 | 8 of 9 | 4 | none |
| `optimal-linquad.ipynb` | 3 | pass | 1.9 | 7 of 8 | 1 | none |
| `optimal-lqr-tracking.ipynb` | 3 | pass | 1.8 | 9 of 10 | 3 | none |
| `optimal-pvtol-lqr.ipynb` | 3 | pass | 3.3 | 10 of 11 | 5 | none |
| `rhc-doubleint.ipynb` | 4 | pass | 11.3 | 14 of 15 | 5 | none |
| `stochastic-linsys.ipynb` | 5 | fail | 3.1 | 10 of 11 | 7 | `TypeError: only 0-dimensional arrays can be converted to Python scalars` (2 cells) |
| `fusion-kincar.ipynb` | 7 | pass | 2.7 | 11 of 12 | 7 | none |
| `fusion-mhe-pvtol.ipynb` | 7 | fail | 3.2 | 26 of 27 | 7 | `ModuleNotFoundError: No module named 'ctrlutil'` (10 cells) |

Result: 10 of 13 notebooks pass. Total run time: 57 s.

A code cell that did not run is an empty cell. `nbclient` skips an empty cell.
A pass means: each code cell ran without an error. We did not compare the plots with the book figures.

Why three notebooks fail:

| Notebook | Cause | Kind |
|---|---|---|
| `servomech-python_template.ipynb` | It is the template of Exercise 1.3. The student must define `controller`. | Expected. |
| `stochastic-linsys.ipynb` | Two print cells format a one-element array with `%g`. NumPy 2.5 does not convert such an array to a number. | Version drift. The other cells run and draw 7 figures. |
| `fusion-mhe-pvtol.ipynb` | It imports the module `ctrlutil`. The book page does not link that file. A download attempt on 2026-11-28 returned HTTP 404. | Missing file. 16 cells run without error and draw 7 figures. |

python-control 0.10.2 has the estimation functions in `control.optimal`.
Their names are `OptimalEstimationProblem`, `gaussian_likelihood_cost`, `disturbance_range_constraint` and `solve_optimal_estimate`.
We did not port the notebook to these functions.

---

## 14. Print errors and caveats

"Used" says whether a check of this digest depends on the corrected form.

| Where | As printed | Our reading | Used | Evidence |
|---|---|---|---|---|
| (7.4), p.7-2 | $`A P A^T + F R_V F^T = 0`$ | The steady state of (7.3) is $`P = A P A^T + F R_V F^T`$. | Yes, check c | Residual 0 against 0.0255 |
| p.7-5 and Exercise 7.3 | $`\tilde L[k] = A L[k]`$ | The two gain formulas give $`L[k] = A \tilde L[k]`$. | Yes, check c | Gap 0 against 0.16 |
| Proposition 7.1, p.7-2 | $`R_X(d) = P A^d`$ | (7.2) has $`P (A^T)^d`$. | No | Read only |
| p.6-5 | EKF gain $`L = P C^T R_V^{-1}`$ | Theorem 6.1 has $`R_W^{-1}`$. | No | Read only |
| p.6-1 | The density of $`w`$ uses $`R_V`$, that of $`v`$ uses $`R_W`$. | The book swaps the two labels. | No | Read only |
| p.5-16 | Text before Proposition 5.3: $`R_Y = C^T R_X C`$ | Proposition 5.3 has $`C R_X C^T`$. | No | Read only |
| p.4-19 | $`-Q_u^{-1} B^T P_T = K`$ and $`u = Kx`$ | Other chapters use $`u = -Kx`$. We use $`u = -Kx`$. | No | Read only |
| p.4-14 | The code of Example 4.2 uses `inputs` without a definition. | The notebook builds it by interpolation. | No | Read only |
| p.3-11 | $`u \in \mathbb R^n`$ | $`u \in \mathbb R^m`$ | No | Read only |
| (2.5), p.2-8 | End condition written with $`\gamma`$ | Definition 2.1 gives the state map as $`\beta`$. | No | Read only |
| p.3-15 and p.3-16 | Rule: inverse square. Example 3.5: weights 100, 10, $`36/\pi`$. | The printed weights are the plain inverses of 1 cm, 10 cm and 5 degrees. | Yes, check b uses the printed weights | Read only |
| Notebook `optimal-pvtol-lqr.ipynb` | Weights 10, 100, $`36/\pi`$ | The notebook swaps the first two weights against p.3-16. | No | Read from the notebook |
| p.7-8 to 7-12 | UKF and EnKF sections | The book says ChatGPT wrote them. Exercise 7.4 says the UKF equations are wrong. | Not reused | Footnotes of the book |
| `servomech.py` | Output $`l\theta - \epsilon\dot\theta`$ | Exercise 1.3 prints $`l\theta + \epsilon\dot\theta`$. | No | Read from the file |

---

## 15. What is from the book and what is ours

| Item | Origin |
|---|---|
| Theorems, definitions, equations with an OBC number | The book. Each row above names the page. |
| Plants and weights of Exercises 4.4 and 4.5, Example 3.4, Example 3.5 | The book. |
| PVTOL equation (2.9) and its parameter values | The book (p.2-13, p.1-13). The Python function `pvtol` is ours. |
| The analogies, the teach-back questions, the Mermaid drawings | Ours. |
| All Python code: `kalman.py`, `obc_crosscheck.py`, `test_obc_crosscheck.py` | Ours. No line comes from a notebook. |
| Horizon sweep of Exercise 4.5 and the CLF margin | Ours. |
| Cart plant of check c, its noise values and weights | Ours. |
| Discrete form of the separation check and the cost formula of section 9 | Ours. Theorem 6.2 is in continuous time. |
| Pole-invariant schedule for the unicycle | Ours, after Example 2.1. The car of OBC has one more factor of speed. |
| Settle band of 5 mm, kick size, speed profile | Ours. |
| Not in the code | Chapter 1 frequency tools, maximum principle, nonlinear RHC, continuous Kalman-Bucy filter, UKF, EnKF, MHE. |

---

## 16. Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| All of it on Slurm | `sbatch slurms/obc_check.sh` | Job 26013654 (partition `maxcpu`, node `max-wn156`): completed in 1 min 25 s. 49 tests passed. 10 of 13 notebooks pass. An earlier run of the same script on partition `allcpu` (job 26013709) gave the same results. |
| Tests, uv environment | `/data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m pytest -q fundamentals/closed_loop/tests` | 49 passed (21 lesson tests, 28 cross-check tests). |
| Tests, pixi environment `pora` | `pixi run --frozen -e pora fund-test` | 173 passed, 6 skipped in 51 s. `test_obc_crosscheck.py` gives 25 passed and 3 skipped of these. |
| Numbers and figures | `/data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m fundamentals.closed_loop.obc_crosscheck` | `obc_crosscheck.json` and 3 PNG files in `fundamentals/closed_loop/figures/`. |
| Notebooks | `/data/dust/group/it/crystalsfirst/aytac/obc/venv/bin/python -m fundamentals.closed_loop.obc_crosscheck --notebooks third_party/_web/obc` | 10 passed, 3 failed (section 13). |
| Writing rules | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/obc.md` | 0 `long` findings. |

Not tested here: Theorems 3.1, 4.1 and 6.1 in their continuous-time form.
Also not tested: the ducted fan results and the spectral density.
python-control is in no pixi environment. In `pora`, the 3 tests that need it skip.
