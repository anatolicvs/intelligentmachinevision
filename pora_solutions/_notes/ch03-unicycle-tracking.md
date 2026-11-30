# ch03-unicycle-tracking

Solved notebook: `pora_solutions/ch03/exercises/unicycle_trajectory_tracking.ipynb` (Problem 5 of chapter 3, four blocks).
Sources: the notebook text, the helper `unicycle_utils.py`, the raw chapter `third_party/_web/pora/closed-loop-control.md`, the digest `third_party/_digests/pora/closed-loop-control.md`.

> **Status: all four blocks have a verified solution, but the notebook stops in its last code cell.**
> The cause is a defect in the upstream files, not in a block. See "Upstream defect" below.

## The idea

A unicycle cannot move sideways, so its equations of motion are nonlinear.
The position $`(x, y)`$ is a flat output: the position and its time derivatives fix each state and each control.
Step 1 draws a smooth path, one cubic polynomial for $`x_d(t)`$ and one for $`y_d(t)`$.
Step 2 reads the controls $`a`$ and $`\omega`$ from that path. This is the open-loop control.
Noise pushes the open-loop robot away from the path, and nothing brings it back.
The closed-loop controller adds a PD correction on the position error, so the error decays.

```mermaid
flowchart LR
    S["start state and end state<br/>(x, y, v, th)"] --> B0["Block 0: 8 cubic coefficients<br/>two 4x4 linear systems"]
    B0 --> B1["Block 1: reference table<br/>x, y, v, th, dx, dy, ddx, ddy"]
    B1 --> B2["Block 2: open-loop controls<br/>[a, om] = J^-1 [ddx, ddy]"]
    B2 --> OL["simulate with noise<br/>robot leaves the path"]
    B1 --> B3["Block 3: PD law gives w<br/>[a, om] = J^-1 w"]
    X["measured state"] --> B3
    B3 --> CL["simulate with noise<br/>robot stays on the path"]
```

Terms in this note:

| Term | Meaning |
|---|---|
| reference | The planned trajectory $`x_d(t), y_d(t)`$ and its derivatives. The notebook calls it "nominal". |
| virtual input | $`\boldsymbol{w} = (\ddot{x}, \ddot{y})`$, the acceleration of the flat output (Section 3.1.2, Eq. 3.5). |
| control | The real input $`(a, \omega)`$: acceleration along the heading, and turn rate. |
| $`J`$ | The matrix that maps the control to the virtual input (Example 3.1.2, Eq. 3.6). |

### Upstream defect

| Item | Content |
|---|---|
| Symptom | Cell 12 stops with `TypeError: TrajectoryTracker.compute_control() takes 3 positional arguments but 6 were given`. |
| Cause | `unicycle_utils.py`, line 84, calls `controller.compute_control(x[0], x[1], x[2], x[3], t)`. Notebook cell 10 defines `compute_control(self, s: State, t: float)`. |
| Where | The same two files are in `third_party/pora-exercises/` and in `pora_work/`. Python stops before it enters the block. |
| Why this solution does not repair it | The rule for this tree is: change only the text between the block markers. The call and the signature are outside the blocks. |
| Repair in your own copy | In `pora_work/ch03/exercises/unicycle_utils.py`, line 84, write `controller.compute_control(State(x[0], x[1], x[2], x[3]), t)`. |
| Proof that the repair is sufficient | `_review/ch03-unicycle-tracking/run_patched_copy.py` applies this repair to a temporary copy and runs all cells. |

Second difference: notebook cell 9 names "Example 3.2.2". The chapter has this controller in Example 3.1.2 (Section 3.1.2).

## Blocks

### Block 0: trajectory coefficients

Function: `compute_traj_coeffs`.

| Item | Content |
|---|---|
| What the exercise asks | Find the 8 coefficients of $`x_d(t)`$ and $`y_d(t)`$ on the basis $`1, t, t^2, t^3`$. The path must start in `s_0` and end in `s_f` at time `t_f`. |
| Approach 1 | Convert speed and heading to velocities: `State.xd` is $`v\cos\theta`$, `State.yd` is $`v\sin\theta`$. |
| Approach 2 | Write the 4 conditions of one cubic as a 4x4 matrix `M`. Position and velocity at $`t = 0`$ and at $`t = t_f`$. |
| Approach 3 | Call `np.linalg.solve(M, b)` one time for x and one time for y. Join the results: `[x1..x4, y1..y4]`. |
| Key formula | The linear system below. Source: Problem 5, part 1 (Section 3.6), with $`\psi_1 = 1, \psi_2 = t, \psi_3 = t^2, \psi_4 = t^3`$. |
| Common mistake 1 | You put $`v`$ and $`\theta`$ on the right-hand side. The polynomial is in x and y, so it needs $`\dot{x}`$ and $`\dot{y}`$. |
| Common mistake 2 | You use a different coefficient order in Block 0 and in Block 1. The docstring gives only the shape `(8,)`. |
| Common mistake 3 | You call `np.linalg.inv`. The notebook hint asks for `np.linalg.solve`, which is more accurate. |

The linear system gives the four coefficients of $`x_d(t)`$. Its solution makes the x path start at `s_0` and end at `s_f`.

```math
\textcolor{#7d6cc4}{\begin{bmatrix} 1 & 0 & 0 & 0 \\ 0 & 1 & 0 & 0 \\ 1 & t_f & t_f^2 & t_f^3 \\ 0 & 1 & 2 t_f & 3 t_f^2 \end{bmatrix}}
\textcolor{#3078db}{\begin{bmatrix} x_1 \\ x_2 \\ x_3 \\ x_4 \end{bmatrix}} =
\textcolor{#168874}{\begin{bmatrix} x_0 \\ v_0 \cos\theta_0 \\ x_f \\ v_f \cos\theta_f \end{bmatrix}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\text{matrix } M} &\quad \textcolor{#7d6cc4}{\textbf{condition matrix}\text{: basis and its derivative at }0\text{ and }t_f}
\\ \textcolor{#3078db}{(x_1, x_2, x_3, x_4)} &\quad \textcolor{#3078db}{\textbf{coefficients}\text{: the unknowns of the cubic }x_d(t)}
\\ \textcolor{#168874}{(x_0,\ v_0\cos\theta_0,\ x_f,\ v_f\cos\theta_f)} &\quad \textcolor{#168874}{\textbf{boundary values}\text{: }x\text{ position and }x\text{ velocity at both ends}}
\end{aligned}
```

The system for y has the same matrix. Its right-hand side uses $`y_0`$, $`v_0\sin\theta_0`$, $`y_f`$, $`v_f\sin\theta_f`$.
Measured result for the notebook values: `[0, 0, 0.024, -0.00064, 0, -0.5, 0.084, -0.00224]`.

### Block 1: reference table

Function: `compute_traj`.

| Item | Content |
|---|---|
| What the exercise asks | Fill `traj` of shape `(N, 8)`. Each row is `[x, y, v, th, dx, dy, ddx, ddy]` at one time point. |
| Approach 1 | Build three `(N, 4)` matrices: the basis, its first derivative, its second derivative. |
| Approach 2 | Multiply each matrix with the x coefficients and with the y coefficients. This gives position, velocity and acceleration. |
| Approach 3 | Compute speed and heading from the velocity. |
| Key formula | $`v_d = \sqrt{\dot{x}_d^2 + \dot{y}_d^2}`$ and $`\theta_d = \operatorname{atan2}(\dot{y}_d, \dot{x}_d)`$. |
| Source of the formula | Section 3.1.2, Eq. 3.4, says that the flat output and its derivatives give the state. The two formulas follow from $`\dot{x} = v\cos\theta`$, $`\dot{y} = v\sin\theta`$ (Example 3.1.2). The derivation is ours. |
| Common mistake 1 | You write `np.arctan(dy / dx)`. It loses the quadrant, and here $`\dot{x}_d(0) = 0`$ gives a division by zero. |
| Common mistake 2 | You put the columns in a different order. `get_desired_state` reads columns 0, 1, 4, 5, 6, 7. |
| Limit | `np.arctan2` jumps at $`\pm\pi`$. This reference stays between $`-\pi/2`$ and 1.07 rad, so no jump occurs. For other end states, `np.unwrap` gives a smooth plot. |

The reference speed and heading follow from the velocity of the flat output. Block 2 reads both values from `traj` to compute the controls.

```math
v_d = \textcolor{#3078db}{\sqrt{\dot{x}_d^2 + \dot{y}_d^2}}, \qquad \theta_d = \textcolor{#3078db}{\operatorname{atan2}(\dot{y}_d, \dot{x}_d)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\sqrt{\dot{x}_d^2 + \dot{y}_d^2}} &\quad \textcolor{#3078db}{\textbf{speed}\text{: length of the reference velocity vector}}
\\ \textcolor{#3078db}{\operatorname{atan2}(\dot{y}_d, \dot{x}_d)} &\quad \textcolor{#3078db}{\textbf{heading}\text{: direction of that vector, in all four quadrants}}
\end{aligned}
```

### Block 2: open-loop controls

Function: `compute_controls`.

| Item | Content |
|---|---|
| What the exercise asks | Convert each row of `traj` to the control `[a, om]`. |
| Approach | The reference acceleration is the virtual input. Multiply it with $`J^{-1}`$ in closed form, for all rows in one step. |
| Key formula | The two equations below. Source: Example 3.1.2, Eq. 3.6, and the map $`J^{-1}`$ at the end of that example. |
| Common mistake 1 | You omit the division by $`v`$ in $`\omega`$. The determinant of $`J`$ is $`v`$. |
| Common mistake 2 | You compute `a` and `om` as finite differences of `v` and `th`. This is less accurate, and it fails at an angle jump. |

The matrix $`J`$ links the control to the acceleration of the flat output. Its inverse turns the reference acceleration into the open-loop controls.

```math
\textcolor{#3078db}{\begin{bmatrix} \ddot{x} \\ \ddot{y} \end{bmatrix}} =
\textcolor{#7d6cc4}{\underbrace{\begin{bmatrix} \cos\theta & -v\sin\theta \\ \sin\theta & v\cos\theta \end{bmatrix}}_{J(\theta, v)}}
\textcolor{#3078db}{\begin{bmatrix} a \\ \omega \end{bmatrix}}
\quad\Longrightarrow\quad
a = \ddot{x}\cos\theta + \ddot{y}\sin\theta, \qquad
\omega = \frac{-\ddot{x}\sin\theta + \ddot{y}\cos\theta}{\textcolor{#3078db}{v}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{(\ddot{x}, \ddot{y})} &\quad \textcolor{#3078db}{\textbf{virtual input}\text{: acceleration of the flat output}}
\\ \textcolor{#7d6cc4}{J(\theta, v)} &\quad \textcolor{#7d6cc4}{\textbf{input map}\text{: maps the control to the virtual input}}
\\ \textcolor{#3078db}{(a, \omega)} &\quad \textcolor{#3078db}{\textbf{control}\text{: acceleration along the heading, turn rate}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speed}\text{: equals }\det J\text{, must not be }0}
\end{aligned}
```

In words: $`a`$ is the acceleration along the heading. $`\omega`$ is the acceleration across the heading, divided by the speed.

Answer to the chapter question "Why do we have to choose $`v(t_f) \gt 0`$?" (Problem 5, part 1.4):
At $`v = 0`$ the matrix $`J`$ has no inverse, and the heading $`\operatorname{atan2}(0, 0)`$ has no meaning.
The turn rate $`\omega`$ then grows without limit. The digest lists this failure for $`v = 0`$.
On this reference the smallest speed is 0.137 m/s, near $`t = 3.2`$ s and $`t = 21.8`$ s. The turn rate has its peaks of about 0.95 rad/s there.

### Block 3: closed-loop tracking law

Function: `TrajectoryTracker.compute_control`.

| Item | Content |
|---|---|
| What the exercise asks | Compute `a` and `om` from the state `s` and the time `t`. The code after the block limits `om` to `om_max`. |
| Approach 1 | Replace a speed below `V_THRES` by `V_THRES`. Then $`J`$ stays invertible. |
| Approach 2 | Compute the virtual input with the PD law. `s.xd` and `s.yd` give the actual velocity. |
| Approach 3 | Build $`J`$ from the actual heading and speed. Solve $`J\,[a, \omega]^{\top} = \boldsymbol{w}`$ with `np.linalg.solve`. |
| Key formula | Eq. 3.7 (below) and Eq. 3.6. Source: Example 3.1.2 in Section 3.1.2. |
| Common mistake 1 | You omit the feedforward terms $`\ddot{x}_d`$ and $`\ddot{y}_d`$. The robot then follows the reference with a lag. |
| Common mistake 2 | You build $`J`$ from the reference heading and speed. Only the actual state cancels the nonlinear terms. |
| Common mistake 3 | You write the error as $`x - x_d`$ and keep the plus signs. The feedback then pushes the robot away. |
| Common mistake 4 | You name the result `ω`. The next line of the cell reads `om`. |

The PD law computes the virtual input from the reference and the actual state. It pushes the robot back to the path after each disturbance. The law for $`w_2`$ has the same parts as the law for $`w_1`$.

```math
w_1 = \textcolor{#3078db}{\ddot{x}_d} + \textcolor{#c05192}{k_{px}}\textcolor{#bd601c}{(x_d - x)} + \textcolor{#c05192}{k_{dx}}\textcolor{#bd601c}{(\dot{x}_d - \dot{x})}, \qquad
w_2 = \ddot{y}_d + k_{py}(y_d - y) + k_{dy}(\dot{y}_d - \dot{y})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\ddot{x}_d} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: acceleration of the reference, avoids a lag}}
\\ \textcolor{#c05192}{k_{px}} &\quad \textcolor{#c05192}{\textbf{position gain}\text{: pulls }x\text{ toward }x_d}
\\ \textcolor{#bd601c}{(x_d - x)} &\quad \textcolor{#bd601c}{\textbf{position error}\text{: reference minus actual position}}
\\ \textcolor{#c05192}{k_{dx}} &\quad \textcolor{#c05192}{\textbf{velocity gain}\text{: damps the approach}}
\\ \textcolor{#bd601c}{(\dot{x}_d - \dot{x})} &\quad \textcolor{#bd601c}{\textbf{velocity error}\text{: reference minus actual velocity}}
\end{aligned}
```

Under this law, the tracking error obeys a linear differential equation of second order (Example 3.1.2). For positive gains, the error decays exponentially to zero.

```math
\ddot{e}_x + \textcolor{#c05192}{k_{dx}}\textcolor{#bd601c}{\dot{e}_x} + \textcolor{#c05192}{k_{px}} \textcolor{#bd601c}{e_x} = 0, \qquad \ddot{e}_y + k_{dy}\dot{e}_y + k_{py} e_y = 0
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_{dx}} &\quad \textcolor{#c05192}{\textbf{velocity gain}\text{: a damper, brakes the error rate}}
\\ \textcolor{#bd601c}{\dot{e}_x} &\quad \textcolor{#bd601c}{\textbf{velocity error}\text{: }\dot{x}_d - \dot{x}}
\\ \textcolor{#c05192}{k_{px}} &\quad \textcolor{#c05192}{\textbf{position gain}\text{: a spring, pulls the error back to }0}
\\ \textcolor{#bd601c}{e_x} &\quad \textcolor{#bd601c}{\textbf{position error}\text{: }x_d - x\text{, decays to }0}
\end{aligned}
```

With the gains $`k_p = k_d = 2`$ of the unicycle notebook, the roots of the error equation are $`-1 \pm i`$.
An initial position error $`e_0`$ with zero velocity error then decays as $`e_0\, e^{-t}(\cos t + \sin t)`$. The Verification table tests this curve.
Block 2 and Block 3 use the same map $`J^{-1}`$. Block 2 writes it in closed form, and Block 3 calls the solver.
Drag the gains of a PD loop on a mass in [`interactive_math/robotics/14_pid_control.py`](../../interactive_math/robotics/14_pid_control.py).
For a mass of 1 and a constant reference, it has the same error equation.

## Verification

"Done when" criterion: `third_party/TEACHING.md`, section 6, lists this notebook in Block G. That table has no "Done when" column.
The checks below use the statements of the chapter. Problem 5, part 1.5: the open-loop robot does not reach the target under noise.
Example 3.1.2: the tracking error of the closed loop converges exponentially to zero.

Commands, from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch03/exercises/unicycle_trajectory_tracking.ipynb --timeout 3000
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch03-unicycle-tracking/check_blocks.py
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch03-unicycle-tracking/run_patched_copy.py
```

`check_blocks.py` executes the two notebook cells that hold the blocks, so it tests the real block text.
An adapter class converts the helper call to the notebook signature.

| Check | Expected | Got | Pass |
|---|---|---|---|
| `run-one`, all cells | `"ok": true` | `"ok": false`, `TypeError` in cell 12 (upstream defect) | **no** |
| Cells 2 to 10 in `run-one` (Blocks 0 to 2 run, the cell with Block 3 runs) | no error | no error | yes |
| All cells in the temporary copy with the one-line helper repair | no error, 3 plots | no error, 3 plots | yes |
| Notebook text outside the blocks against upstream | identical | identical | yes |
| Shapes of `coeffs`, `t`, `traj`, `ctrl` | (8,), (501,), (501, 8), (501, 2) | the same | yes |
| Boundary states (x, y, v, th) at $`t = 0`$ and $`t = t_f`$ | error < 1e-9 | 2.2e-16 and 0 | yes |
| x, y, dx, dy, ddx, ddy against `scipy.interpolate.CubicHermiteSpline` | max error < 1e-9 | 1.4e-14 | yes |
| Coefficients against the hand solution of the 4x4 system | max error < 1e-12 | 2.2e-16 | yes |
| $`v\cos\theta = \dot{x}`$ and $`v\sin\theta = \dot{y}`$ in each row | max error < 1e-12 | 2.2e-16 | yes |
| Smallest speed on the reference | > 0 | 0.1374 m/s | yes |
| `a` against $`dv/dt`$ by finite differences | max error < 1e-3 | 4.8e-5 | yes |
| `om` against $`d\theta/dt`$ by finite differences | max error < 1e-3 | 7.3e-4 | yes |
| `compute_controls` against `np.linalg.solve(J, w)` | max error < 1e-12 | 2.2e-16 | yes |
| Open loop, no noise, `scipy.integrate.solve_ivp`: end state against `s_f` | max error < 1e-6 | 1.7e-9 | yes |
| Open loop, no noise, notebook simulator: end error ratio for 4 times more steps | near 4 (first order) | 3.99 and 3.88 | yes |
| Closed loop, no noise: largest position error | < 0.01 m | 0.0015 m | yes |
| Error decay against $`e_0\, e^{-t}(\cos t + \sin t)`$, x and y | deviation < 5e-3 m | 3.7e-4 and 8.3e-4 m | yes |
| Separate gains: x follows $`(1+t)e^{-t}`$, y follows $`(1+2t)e^{-2t}`$ | deviation < 5e-3 m | 2.7e-4 and 6.2e-4 m | yes |
| Noise, 30 seeds: closed loop better than open loop (RMS path error) | 30 of 30 seeds | 30 of 30 | yes |
| Noise, 30 seeds: mean RMS path error, open loop divided by closed loop | > 10 | 14.8 (1.294 m and 0.087 m) | yes |
| Noise, 30 seeds: closed-loop RMS path error against our Lyapunov model | 0.0879 m, within 20 % | 0.0879 m | yes |
| State with $`v = 0`$: finite control and turn rate inside the limit | finite, at most 1 rad/s | `[-0.385, -1.0]` | yes |
| Zero error: `compute_control` equals `compute_controls` | max error < 1e-12 | 1.5e-16 | yes |
| Coefficients against `fundamentals/closed_loop/flat_tracking.py` | max error < 1e-12 | 0 | yes |
| Open-loop controls against the same lesson code, 501 points | max error < 1e-9 | 3.1e-15 | yes |
| Closed-loop law against the same lesson code, 200 random states | max error < 1e-9 | 3.9e-13 | yes |

Notes on the checks:

| Topic | Fact |
|---|---|
| Two limits changed after the first run | The first script version had two limits that were guesses. Both runs exceeded them. The block code did not change. |
| Guess 1 | "Open loop, no noise, simulator: end error < 0.05 m at N = 501". The run gave 0.0733 m. |
| Why guess 1 was wrong | The simulator holds each control for one step. This gives an error that is proportional to the step. The values are 0.0733, 0.0184, 0.0047 m for N = 501, 2001, 8001. |
| Replacement for guess 1 | The convergence ratio, and the `solve_ivp` run with a fine control table. That run ends 1.7e-9 from `s_f`. |
| Guess 2 | "Closed loop with noise: worst end error of 30 seeds < 0.15 m". The run gave 0.234 m (mean 0.079 m). |
| Why guess 2 was wrong | The noise has a standard deviation of 0.447, which is near the reference speed of 0.5 m/s. Our model predicts an RMS error of 0.088 m. |
| Replacement for guess 2 | The comparison with the model. A worst value of 0.234 m in 30 runs is about 2.7 standard deviations. |
| Lyapunov model | It is ours, not from the chapter. It treats the held noise as white noise. It ignores the limit on the turn rate. |
| Agreement of 0.0879 m to four digits | The model is approximate. Read the check as "within 20 %", not as an exact law. |
| Lesson code | An earlier session of this repository wrote it. It is a second implementation, not a library reference. |
| Not tested | Other start and end states, other noise levels (Problem 5, part 2.2), and negative speeds near zero. |

## What to look at in the output

The notebook sets no random seed, so each run gives different noise.
The executed copy from `run-one` has no image, because the tool sets `MPLBACKEND=Agg` (`tools/pora_check.py`, line 335).
The three images below come from `run_patched_copy.py`, which sets seed 0 in its temporary copy.

| Cell | Look at | A correct result |
|---|---|---|
| 6 | Left plot, path | The path starts down from (0, 0) and dips to about y = -0.8. It rises to about y = 5.8 and ends down in (5, 5). |
| 6 | `th` | The heading starts at -1.57 rad, stays near 1.07 rad in the middle and returns to -1.57 rad. |
| 6 | `v` | The speed is 0.5 m/s at both ends. It has two minima of 0.137 m/s and a maximum of about 0.63 m/s. |
| 6 | `om` | One positive peak near t = 3.2 s and one negative peak near t = 21.8 s, both about 0.95 rad/s. |
| 8 | Left plot, "ol" | The open-loop path leaves the reference and does not end in (5, 5). Over 30 seeds the mean end error is 1.9 m. |
| 8 | `v` | The two curves are equal. The speed noise acts on the position, not on the state `v`. |
| 12 | Left plot, "closed-loop" | The path stays on the reference and ends near (5, 5). Over 30 seeds the mean end error is 0.08 m. |
| 12 | `om` | The curve is noisy and has flat parts at 1 and -1 rad/s. This is the limit `om_max`. About 6 % of the steps are at the limit. |

Cell 6, reference:

![Reference path with heading, speed and turn rate](_review/ch03-unicycle-tracking/patched_plot_1.png)

Cell 8, open loop with noise:

![Open-loop path that leaves the reference](_review/ch03-unicycle-tracking/patched_plot_2.png)

Cell 12, closed loop with noise (temporary copy with the helper repair):

![Closed-loop path that stays on the reference](_review/ch03-unicycle-tracking/patched_plot_3.png)

## Run time

| Run | Time |
|---|---|
| `run-one` on the solution notebook (stops in cell 12) | 4 s to 13 s |
| `run_patched_copy.py` (all cells) | 18 s |
| `check_blocks.py` (30 seeds and the fine grids) | 11 s to 39 s |

The notebook has no training. The times are from a shared cluster node on 2026-11-16.

## Link to the SO-101 pipeline

The flat unicycle model has no direct role on the arm. `third_party/TEACHING.md`, Block G: a fixed-base arm with a learned policy does not use these notebooks directly.
The structure is the same: a planned sequence plus PD feedback on the error.
On the SO-101, ACT gives the sequence and the servo PD loop tracks it (digest, section "Use in Our Project").
