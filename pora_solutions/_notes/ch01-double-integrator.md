# ch01-double-integrator

Notebook: `pora_solutions/ch01/exercises/double_integrator_dynamics.ipynb` (2 blocks). Book: Chapter 1, Problem 3 in section 1.6.
Sources: the notebook text, `third_party/_web/pora/modeling-robot-dynamics.md` and `third_party/_digests/pora/modeling-robot-dynamics.md`.

## The idea

A double integrator is a point mass that you push. The push sets the acceleration.
The velocity is the sum of all accelerations so far. The position is the sum of all velocities so far.
One Euler step does this sum for one small time step: `x_next = A x + B u`.
A batch is a matrix that holds one state per column. Each column is one rollout.
One matrix product `A @ x_batch` then moves all rollouts at the same time, with no loop over the rollouts.
The only loop that stays is the loop over time, because step $`k+1`$ needs the result of step $`k`$.

| Term | Meaning in this note |
|---|---|
| state | The vector $`\boldsymbol{x} = [x, y, v_x, v_y]^{\top}`$, $`n = 4`$ (Problem 3, Equation 1.35). |
| control | The vector $`\boldsymbol{u} = [a_x, a_y]^{\top}`$, $`m = 2`$ (Problem 3, Equation 1.35). |
| step | One Euler update of length `dt` = 0.01 s (`dynamics.py`). |
| rollout | One state trajectory: the initial state and the state after each step. |
| batch | The array `x_batch` of shape `(n, num_rollouts)`. Column `i` is the state of rollout `i`. |
| noise | The Gaussian disturbance `w_batch` that the given code adds after each step. |

```mermaid
flowchart LR
    X0["x0, shape (4,)"] --> T["tile: rollouts[0], shape (4, N)"]
    T --> S["step: A @ x_batch + B @ u + noise"]
    U["u_sequence[:, k], shape (2,)"] --> S
    S --> R["rollouts[k + 1], shape (4, N)"]
    R -->|"next k (the only loop)"| S
    R --> P["plot: N curves for each state"]
```

## Blocks

### Block 0: `step` (one Euler step for the full batch)

| Item | Content |
|---|---|
| The exercise asks | Compute `x_batch_next` from `x_batch` and `u` in one batched equation. Use the given `A` and `B`. |
| Approach | Multiply `A` with the batch. Compute `B @ u` once. Make it a column. Add it to each rollout. |
| Key formula | $`\boldsymbol{x}_{k+1} = A\boldsymbol{x}_k + B\boldsymbol{u}_k`$ with $`A = I + \Delta t\,A_c`$ and $`B = \Delta t\,B_c`$. |
| Source | Euler method: section 1.4.1, Equation 1.31. Model: Problem 3, Equation 1.35. Linear form $`\dot{\boldsymbol{x}} = A\boldsymbol{x} + B\boldsymbol{u}`$: section 1.1.1. Double integrator: section 1.1.2, Example 1.1.3. |
| Common mistake | `A @ x_batch + B @ u`. The term `B @ u` has the shape `(4,)`. NumPy aligns it with the last axis, which is the rollout axis. |

Where the formula comes from, in three lines:

1. Equation 1.35 in matrix form is $`\dot{\boldsymbol{x}} = A_c\boldsymbol{x} + B_c\boldsymbol{u}`$. $`A_c`$ copies the velocity into the position rate. $`B_c`$ copies the control into the velocity rate.
2. The Euler method (Equation 1.31) says $`\boldsymbol{x}(t + \Delta t) \approx \boldsymbol{x}(t) + \Delta t\,\dot{\boldsymbol{x}}(t)`$.
3. Insert line 1 into line 2: $`\boldsymbol{x}_{k+1} = (I + \Delta t\,A_c)\boldsymbol{x}_k + \Delta t\,B_c\boldsymbol{u}_k`$. These are the `A` and `B` of the notebook.

The block computes this discrete model for each rollout. It moves the point mass one time step ahead.

```math
\textcolor{#3078db}{\boldsymbol{x}_{k+1}} = \textcolor{#7d6cc4}{(I + \Delta t\,A_c)}\textcolor{#3078db}{\boldsymbol{x}_k} + \textcolor{#7d6cc4}{\Delta t\,B_c}\textcolor{#3078db}{\boldsymbol{u}_k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_{k+1}} &\quad \textcolor{#3078db}{\textbf{next state}\text{: position and velocity after one step}}
\\ \textcolor{#7d6cc4}{(I + \Delta t\,A_c)} &\quad \textcolor{#7d6cc4}{\textbf{A}\text{: adds velocity times step to the position}}
\\ \textcolor{#3078db}{\boldsymbol{x}_k} &\quad \textcolor{#3078db}{\textbf{state}\text{: position and velocity at step }k}
\\ \textcolor{#7d6cc4}{\Delta t\,B_c} &\quad \textcolor{#7d6cc4}{\textbf{B}\text{: adds control times step to the velocity}}
\\ \textcolor{#3078db}{\boldsymbol{u}_k} &\quad \textcolor{#3078db}{\textbf{control}\text{: the acceleration push at step }k}
\end{aligned}
```

The solution, two lines:

```python
Bu = B @ u.reshape(self.m, -1)   # shape (n, 1): a column, NumPy copies it onto every rollout
x_batch_next = A @ x_batch + Bu  # shape (n, num_rollouts)
```

Why a column: broadcasting compares shapes from the right. `(4, 10) + (4, 1)` works, and NumPy repeats the column 10 times.

What the common mistake does (`_review/ch01-double-integrator/check_common_mistakes.py`):

| `num_rollouts` | Result of `A @ x_batch + B @ u` |
|---|---|
| 10 | `ValueError: operands could not be broadcast together with shapes (4,10) (4,)`. |
| 4 | No error and a wrong result. NumPy adds the vector along the rollout axis. Rollout 0 gets no control at all. |

The case with 4 rollouts is the dangerous one, because the code runs and the numbers are wrong.

More facts about this block:

- The given code adds the noise after the block. Do not add noise in the block.
- The array `var` holds standard deviations, not variances. `np.random.normal` reads `scale` as a standard deviation.
- `A @ x_batch` makes a new array. The block does not change `x_batch`, so the stored trajectory stays correct.
- No code reads `xdd_max` and `ydd_max`. The exercise does not ask for a clip of the control.

### Block 1: `rollout` (one loop over time)

| Item | Content |
|---|---|
| The exercise asks | Fill `rollouts` with one `for` loop over `num_steps`. Call `step` in the loop. |
| Approach | For each step `k`, read the batch `rollouts[k]`. Give it to `step` with the control of step `k`. Store the result in `rollouts[k + 1]`. |
| Key formula | `rollouts[k + 1] = step(rollouts[k], u_sequence[:, k])` for `k = 0 ... num_steps - 1`. |
| Source | Simulation loop: section 1.4, Algorithm 1.1 (`x[i + 1] = method(h, x[i], t[i], Δt)`). One loop only: Problem 3, part 2. |
| Common mistake | `u_sequence[k]` in place of `u_sequence[:, k]`. The first index of `u_sequence` is the control component, not the time. |

The solution:

```python
for k in range(num_steps):
    rollouts[k + 1, :, :] = self.step(rollouts[k, :, :], u_sequence[:, k])
```

More facts about this block:

- `rollouts` has `num_steps + 1` rows. Row 0 is the initial state. The loop writes the rows 1 to `num_steps`.
- `u_sequence[k]` is a row of 100 values, not a control. The expression gives an `IndexError` for `k >= 2`, because `u_sequence` has 2 rows.
- In the notebook (10 rollouts) this mistake stops earlier, at `k = 0`. The message is `ValueError: operands could not be broadcast together with shapes (4,10) (4,50)`.
- The cause: `u.reshape(self.m, -1)` turns the 100 values into the shape `(2, 50)`. With 50 rollouts, steps 0 and 1 run with wrong controls and no error.
- All rollouts get the same control. They differ only because each rollout draws its own noise.
- Problem 2 needed two loops (rollouts and time). Here the batch replaces the loop over the rollouts.

## Verification

"Done when" (TEACHING.md, section 6, step A4): the batched dynamics class runs for many states at once.
The notebook runs with `"ok": true`. It moves 10 states at once. The check script also moves 200000 states in one call.

The check script executes the code cells of the solution notebook. It does not use a copy of the class.

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch01-double-integrator/check_double_integrator.py
```

Result: 25 of 25 checks pass. "Noise off" means `dynamics.noisy = False`.

| Check | Expected | Got | Pass |
|---|---|---|---|
| `rollouts` shape of the notebook | (101, 4, 10) | (101, 4, 10) | yes |
| `rollouts[0]` is `x0` in each rollout | all zeros | max abs 0.0 | yes |
| No NaN or inf in the notebook rollouts | finite | finite | yes |
| Number of loops in `step` (syntax tree) | 0 | 0 | yes |
| Number of loops in `rollout` (syntax tree) | 1 | 1 | yes |
| `step`, 3 different states, against the scalar Euler equations of Eq. 1.35 | max error < 1e-15 | 0.0 | yes |
| `step` output shape for 3 rollouts | (4, 3) | (4, 3) | yes |
| `step` does not change its input | unchanged | unchanged | yes |
| `step` against `scipy.signal.cont2discrete(method='euler')` | max error < 1e-15 | 0.0 | yes |
| Euler step minus exact step (matrix exponential) | $`-\frac{\Delta t^2}{2}\boldsymbol{a}`$ in the position, 0 in the velocity | deviation 9.8e-17 | yes |
| Noise off: all 10 rollouts are identical | spread 0 | 0.0 | yes |
| Noise off: rollout against the cumulative-sum closed form | max error < 1e-14 | 1.1e-16 | yes |
| Noise off: rollout against `scipy.signal.dlsim` | max error < 1e-14 | 1.2e-17 | yes |
| Noise off: Euler minus the analytic solution, max over time | first order, at most $`\Delta t`$ = 0.01 | x 0.0032, y 0.0055, vx 0.0051, vy 0.0100 | yes |
| Noise off: Euler error against its leading term $`\frac{\Delta t}{2}(f(0) - f(t))`$ | residual of order $`\Delta t^2`$, < 3e-4 | 1.1e-4 | yes |
| Error at t = 1 s for 100, 200, 400, 800 steps | ratio 2 for each halving (first order) | 2.0, 2.0, 2.0 | yes |
| Noise off: superposition of two rollouts (section 1.1.1) | max error < 1e-12 | 3.6e-15 | yes |
| Noise off: batched `step` against 6 single steps | max error 0 | 0.0 | yes |
| Noise on: standard deviation of one step from zero, 200000 rollouts | 0.01, 0.01, 0.001, 0.001 | 0.00999, 0.00999, 0.00100, 0.00100 | yes |
| Noise on: standard deviation after 100 steps, 50000 rollouts | 0.10016, 0.10016, 0.01, 0.01 | 0.10033, 0.09941, 0.01005, 0.01001 | yes |
| Noise on: correlation between two halves of the rollouts | abs < 0.02 | -0.0013 | yes |
| Notebook (seed 0): mean of 10 rollouts minus noise-free rollout | < 0.1267, 0.1267, 0.0126, 0.0126 | 0.0531, 0.0328, 0.0068, 0.0074 | yes |
| Notebook (seed 0): the 10 rollouts differ | spread > 0 | 0.5535 m in x at the end | yes |
| Notebook (seed 0): a second run gives the same numbers | max difference 0 | 0.0 | yes |
| 2000 rollouts: one batched call against 2000 single calls | batched is faster | 92 ms against 8663 ms, factor 94 | yes |

How to read the three strongest checks:

- **Closed form.** With no noise, Euler gives $`v_k = \Delta t\sum_{j\lt k} a_j`$ and $`p_k = \Delta t\sum_{j\lt k} v_j`$. Two `np.cumsum` calls give the same numbers to 1e-16.
- **Analytic solution.** For $`a_x = \sin(\omega t)`$ and $`a_y = \cos(\omega t)`$ the exact velocities are $`(1 - \cos\omega t)/\omega`$ and $`\sin(\omega t)/\omega`$. The Euler error is of the size $`\Delta t`$ and it halves when $`\Delta t`$ halves. Section 1.4.1 predicts this first-order behavior.
- **Noise growth.** After $`K`$ steps with zero control the velocity variance is $`K\sigma_v^2`$. The position variance is $`K\sigma_p^2 + \Delta t^2\sigma_v^2\,(K-1)K(2K-1)/6`$. The measured values agree within 1 %.

The first threshold of the analytic check was a guess (5e-3) and the check failed.
The implementation was correct. The Euler error of $`v_y`$ is $`\frac{\Delta t}{2}(1 - \cos\omega t)`$, with the maximum $`\Delta t`$ = 0.01.
The check now uses this derived term, not a guess.

## What to look at in the output

The executed copy in `pora_solutions/_executed/` holds no image. The headless run uses a backend that does not show figures.
The check script draws the same figures from the notebook cells. It writes them to `pora_solutions/_notes/_review/ch01-double-integrator/`.

| File | Content |
|---|---|
| `notebook_control.png` | The figure "Control" of the notebook. |
| `notebook_state.png` | The figure "State" of the notebook: 10 cyan curves for each state. |
| `overlay_noise_free.png` | The 10 noisy rollouts and the noise-free rollout in black. |

The horizontal axis is the step number. 100 steps of 0.01 s are 1 s.

| Plot | What shows success | Number (noise off) |
|---|---|---|
| Control `xdd` | One period of a sine, amplitude 1. | none |
| Control `ydd` | One period of a cosine, amplitude 1. | none |
| State `xd` | A smooth hump. It starts at 0, peaks at step 50 and returns to 0. The 10 curves form a thin band. | peak 0.3151 m/s, end 0.0000 m/s |
| State `yd` | One period of a sine. Peak near step 25, minimum near step 75. | peak 0.1626 m/s, minimum -0.1526 m/s, end 0.0100 m/s |
| State `x` | The curves rise and fan out. | end 0.1559 m, spread of the 10 curves at the end: -0.12 to 0.43 m |
| State `y` | The curves stay near 0 and fan out. | peak 0.0522 m at step 51, end 0.0049 m |

Three signs that the result is correct:

1. `xd` is the integral of the sine: it has the shape $`1 - \cos`$. `yd` is the integral of the cosine: it has the shape of a sine.
2. The velocity curves are a thin band. The velocity noise is 0.001 m/s for each step, 0.01 m/s after 100 steps.
3. The position curves look like random walks. This is correct and not a bug.

Why the positions look noisy: the position noise is 0.01 m for each step. After 100 steps it is 0.10 m.
The noise-free `y` signal has a peak of only 0.05 m. The noise is larger than the signal.
Open `overlay_noise_free.png` to see the smooth signal under the noise.

Signs of an error:

| You see | Cause |
|---|---|
| All 10 curves are identical with `noisy = True`. | `rollout` copies one column into all rollouts, or `self.noisy` is `False`. |
| `xd` is a straight line or stays at 0. | `rollout` gives the wrong control to `step`, for example `u_sequence[:, 0]` in each step. |
| `x` and `y` stay at exactly 0 with noise off. | The block does not apply `A`. The velocity does not reach the position. |
| The curves have 100 points, not 101. | The loop does not write `rollouts[k + 1]`. |

## Run time

| Item | Time |
|---|---|
| Notebook, `run-one` | 1.8 s and 3.1 s of execution in two runs. About 4 s wall time with the kernel start. |
| `check_double_integrator.py` | About 23 s. The loop of 2000 single rollouts for the speed check takes most of the time. |
| `check_common_mistakes.py` | Less than 1 s. |

The notebook has no training. CPU only.

## Link to the SO-101 pipeline

TEACHING.md, step A4, names the link: "Many arms at once is the idea of GPU simulation."
The digest marks it as a judgment: MuJoCo Warp steps many environments in one batch for PPO in `rsl_rl`.
The batch axis of `x_batch` is the same idea in NumPy: one array operation moves all copies of the robot.

## Review

An independent reviewer did this section. The verdict is "correct": the review found no error in the two blocks.

The reviewer script uses no `A`, no `B`, no `step` and no `np.cumsum` for its reference values.

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch01-double-integrator/review_independent.py
```

Result: 34 of 34 checks pass.

### What the review checked

| Item | Method | Result |
|---|---|---|
| Expected result, before the solution was read | Equation 1.35 (Problem 3) with the Euler method (section 1.4.1, Equation 1.31): the position uses the old velocity. | The blocks agree. |
| Block 0, `step` | Scalar Euler equations for 7, 4 and 1 rollouts. The case with 4 rollouts is the square batch. | Max error 2.8e-17. |
| Block 1, `rollout` | Replay of the seed-0 noise with `RandomState(0).standard_normal`, then a scalar recurrence for each rollout. | Max error 1.7e-16 against the notebook rollouts. |
| Power of the replay check | Three wrong variants of the reference: semi-implicit position update, swapped axes, control shifted by one step. | The check sees each one (difference 3.2e-3, 0.375, 0.02). |
| Noise-free rollout | Closed form of the finite sine and cosine sums (Dirichlet kernel) for the velocities. | Max error 1.1e-16. |
| Numbers in "What to look at in the output" | Computed again from the notebook class. | All 13 values agree to the printed digits. |
| Numbers in the Verification table | Mean deviation (4 values), Euler error (4 values), noise growth after 100 steps with seed 7 and 40000 rollouts. | All agree. Noise growth: 0.10067, 0.09945, 0.00997, 0.01005 against 0.10016 and 0.01. |
| Rules | Cell-by-cell comparison with `third_party/pora-exercises/ch01/exercises/double_integrator_dynamics.ipynb`. | Only the two block bodies differ. `dynamics.py` is identical. |
| Notebook run | `run-one` | `"ok": true`, 3.8 s. One `stderr` line: the Agg backend cannot show the figure. |
| Solver scripts | `check_double_integrator.py` and `check_common_mistakes.py` | 25 of 25 checks pass. The printed numbers agree with the notes. |

### What the review found

| Finding | Type | Action |
|---|---|---|
| The two blocks are correct. Signs, indices, the column shape of `B @ u` and the time index `u_sequence[:, k]` are correct. | none | No change in the notebook. |
| The note on the mistake `u_sequence[k]` named only the `IndexError` at `k >= 2`. With the solved `step` and 10 rollouts, the first error is a `ValueError` at `k = 0`. | Incomplete claim in the notes | Corrected in "More facts about this block" of Block 1. |
| The speed check took 115.7 ms against 21292 ms (factor 184) in the review run. The notes give 92 ms against 8663 ms (factor 94). | Machine load, not an error | No change. The check only requires "batched is faster". |

### What the review changed

- Notebook: no change.
- Notes: the item about `u_sequence[k]` in Block 1, and this section.
- New file: `pora_solutions/_notes/_review/ch01-double-integrator/review_independent.py`.
