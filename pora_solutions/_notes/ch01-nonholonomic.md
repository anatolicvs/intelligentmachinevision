# ch01-nonholonomic

Notebook: `pora_solutions/ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb` (Problem 2 of Chapter 1, two blocks).
Chapter sources: `third_party/_web/pora/modeling-robot-dynamics.md` and `third_party/_digests/pora/modeling-robot-dynamics.md`.

## The idea

A wheeled robot can roll forward and it can turn. It cannot slide sideways.
The unicycle model writes this as three equations.
The position moves along the heading, and the heading turns at the rate $`\omega`$.
A computer cannot follow these equations continuously, so it advances in small time steps.
In one step it assumes that the velocity stays constant. This is the Euler method.
A rollout is a chain of such steps, and each step adds a small random disturbance.
Thus ten rollouts with the same controls give ten different paths.

## Blocks

Terms in this file:

| Term | Meaning |
|---|---|
| state | The vector $`[x, y, \theta]`$: position of the axle center and heading angle. |
| control | The vector $`[v, \omega]`$: forward speed and turn rate. |
| step | One Euler update over the time `self.dt` = 0.01 s, plus noise. |
| rollout | One trajectory: `num_steps` steps in a chain from the initial state. |
| noise | The Gaussian disturbance `w` that the given code adds after each step. |

### Block 0: `RobotDynamics.step`

| Item | Content |
|---|---|
| What the exercise asks | Fill `x_next` with the discrete-time dynamics. Use `self.dt`. Problem 2 asks for "discrete-time Euler integration with the kinematic equations described in Equation 1.34". |
| Approach | Unpack the state and the control. Build the velocity vector $`f(\boldsymbol{x}, \boldsymbol{u})`$. Add `self.dt` times this vector to the state. The given code then adds the noise. |
| Key formula | Model: $`\dot{x} = v\cos\theta`$, $`\dot{y} = v\sin\theta`$, $`\dot{\theta} = \omega`$. Source: Equation 1.34 in Section 1.6, Problem 2. It is the same model as Equation 1.26 in Section 1.3.1. |
| Key formula | Euler rule: $`\boldsymbol{x}(t + \Delta t) \approx \boldsymbol{x}(t) + \Delta t \cdot h(\boldsymbol{x}(t), t)`$. Source: Equation 1.31 in Section 1.4.1. |
| Why the model has this form | The wheels do not slip sideways: $`\dot{x}\sin\theta - \dot{y}\cos\theta = 0`$. Source: Example 1.2.3 and Section 1.2.3. |

The lateral unit vector $`[\sin\theta, -\cos\theta]`$ points 90 degrees to the right of the heading.
The no-slip constraint sets the velocity along this vector to zero, so the robot moves only along its heading.
It limits only the velocity, not the reachable positions and headings, so it is nonholonomic.

```math
\textcolor{#3078db}{\dot{x}}\textcolor{#7d6cc4}{\sin\theta} - \textcolor{#3078db}{\dot{y}}\textcolor{#7d6cc4}{\cos\theta} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{x}} &\quad \textcolor{#3078db}{\textbf{velocity along }x\text{: of the axle center}}
\\ \textcolor{#7d6cc4}{\sin\theta} &\quad \textcolor{#7d6cc4}{\textbf{lateral direction}\text{: its }x\text{ part}}
\\ \textcolor{#3078db}{\dot{y}} &\quad \textcolor{#3078db}{\textbf{velocity along }y\text{: of the axle center}}
\\ \textcolor{#7d6cc4}{\cos\theta} &\quad \textcolor{#7d6cc4}{\textbf{lateral direction}\text{: its }y\text{ part is }-\cos\theta}
\end{aligned}
```

In each step, the robot drives straight along the heading at the start of the step, then turns.
A rollout repeats this update to simulate one trajectory.
The update for one step, written out:

```math
x_{k+1} = x_k + \textcolor{#c05192}{\Delta t} \, \textcolor{#3078db}{v_k} \textcolor{#7d6cc4}{\cos\theta_k}, \qquad y_{k+1} = y_k + \textcolor{#c05192}{\Delta t} \, \textcolor{#3078db}{v_k} \textcolor{#7d6cc4}{\sin\theta_k}, \qquad \theta_{k+1} = \theta_k + \textcolor{#c05192}{\Delta t} \, \textcolor{#3078db}{\omega_k}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{time step}\text{: one step lasts 0.01 s}}
\\ \textcolor{#3078db}{v_k} &\quad \textcolor{#3078db}{\textbf{forward speed}\text{: control of step }k\text{, along the heading}}
\\ \textcolor{#7d6cc4}{\cos\theta_k} &\quad \textcolor{#7d6cc4}{\textbf{heading direction}\text{: its }x\text{ part, before the turn}}
\\ \textcolor{#7d6cc4}{\sin\theta_k} &\quad \textcolor{#7d6cc4}{\textbf{heading direction}\text{: its }y\text{ part, before the turn}}
\\ \textcolor{#3078db}{\omega_k} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: control of step }k\text{, turns the heading}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/01_differential_drive.py`](../../interactive_math/robotics/01_differential_drive.py).
In section 3 of that notebook, you drag the time step of the same Euler update.

Common mistakes:

| Mistake | Effect |
|---|---|
| `x_next = x` and then `x_next += ...` | `x_next` is the same array as `x`. The step overwrites the caller's state. In `rollout` it overwrites the column of the earlier time. |
| Update $`\theta`$ first, then use the new $`\theta`$ for $`x`$ and $`y`$ | This is not the Euler method. All three lines must use the state at the start of the step. |
| Forget `self.dt` | The robot moves 1 m in each step, not 0.01 m. |
| Swap `cos` and `sin` | The robot drives along the $`y`$ axis when the heading is 0. |

Three facts about the given code around the block:

- The name `var` holds a standard deviation. `np.random.normal` uses it as `scale`.
- The noise does not depend on `self.dt`. Each step adds 0.01 m to $`x`$ and $`y`$ and 0.001 rad to $`\theta`$ (standard deviations).
- Problem 2 gives the limits $`\vert v\vert\le 0.75`$ m/s and $`\vert\omega\vert\le 1.0`$ rad/s. The notebook does not ask for a clip, and its script uses $`v = 1`$. The block does not clip.

### Block 1: `RobotDynamics.rollout`

| Item | Content |
|---|---|
| What the exercise asks | Fill `rollouts` with two for-loops over `num_rollouts` and `num_steps`. Call `step`. |
| Approach | The outer loop selects one rollout. The inner loop moves forward in time. Each pass calls `step` with the state of column `k` and the control of column `k`. It stores the result in column `k + 1`. |
| Key formula | $`\boldsymbol{x}_{i,k+1} = \texttt{step}(\boldsymbol{x}_{i,k}, \boldsymbol{u}_k)`$ for rollout $`i`$ and step $`k`$. Source: the generic simulation loop of Algorithm 1.1 in Section 1.4, and the text of Problem 2 in Section 1.6. |
| Why the rollouts differ | `step` draws new noise in each call. Problem 2: "the same control sequence will result in different trajectories". |

Each rollout is a chain: one step feeds the next.
So the noise of all steps adds up, and the paths fan out with time.

```math
\textcolor{#3078db}{\boldsymbol{x}_{i,k+1}} = \textcolor{#7d6cc4}{\texttt{step}}(\textcolor{#3078db}{\boldsymbol{x}_{i,k}}, \textcolor{#3078db}{\boldsymbol{u}_k})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_{i,k+1}} &\quad \textcolor{#3078db}{\textbf{next state}\text{: column }k+1\text{ of rollout }i}
\\ \textcolor{#7d6cc4}{\texttt{step}} &\quad \textcolor{#7d6cc4}{\textbf{step function}\text{: one Euler update plus new noise}}
\\ \textcolor{#3078db}{\boldsymbol{x}_{i,k}} &\quad \textcolor{#3078db}{\textbf{state}\text{: column }k\text{ of the same rollout}}
\\ \textcolor{#3078db}{\boldsymbol{u}_k} &\quad \textcolor{#3078db}{\textbf{control}\text{: column }k\text{, the same in each rollout}}
\end{aligned}
```

Common mistakes:

| Mistake | Effect |
|---|---|
| Wrong column count | `rollouts` has `num_steps + 1` columns. Column 0 holds `x0`. `u_sequence` has `num_steps` columns. |
| `u_sequence[k]` | This selects a row. The control at step `k` is the column `u_sequence[:, k]`. |
| Compute one rollout and copy it | All rollouts are then equal. Each rollout must call `step` itself to get its own noise. |
| Always start from column 0 | The states do not chain. Each column is then one noisy step from `x0`. |

## Verification

"Done when" criterion of `third_party/TEACHING.md`, section 6, step A3: "The wheeled robot follows its inputs in the plot."

The independent checks are in `pora_solutions/_notes/_review/ch01-nonholonomic/check_unicycle.py`.
The script reads the class from the solution notebook. It sets `noisy = False` on its own object where a check needs exact values.

| Check | Expected | Got | Pass |
|---|---|---|---|
| `run-one` on the notebook | `"ok": true`, 2 of 2 blocks filled | `"ok": true`, `"blocks": 2, "filled": 2` | yes |
| Only block text differs from the upstream notebook | 2 changed regions, both between the markers | 2 changed regions, both between the markers | yes |
| Done-when: $`\theta`$ follows $`\omega`$ in the plot | $`\theta`$ rises while $`\omega \gt0`$, falls while $`\omega \lt0`$ | Peak at step 50, back to 0 at step 100 | yes |
| Done-when: $`x`$ follows $`v`$ in the plot | $`x`$ rises at about 1 m/s for 1 s | $`x`$ ends near 1.0 in all ten rollouts | yes |
| One noise-free step against a hand calculation | $`[1.00668736, -1.99793136, 0.296]`$ | $`[1.00668736, -1.99793136, 0.296]`$ | yes |
| `step` leaves its input unchanged | $`[1, -2, 0.3]`$ | $`[1, -2, 0.3]`$ | yes |
| `step` accepts the integer `x0` of the notebook | `float64` result | `float64` | yes |
| Shape of `rollouts` | `(10, 3, 101)` | `(10, 3, 101)` | yes |
| Column 0 of each rollout | equal to `x0` | maximum difference 0.0 | yes |
| Noisy rollouts against a second implementation with scalars, seed 0 | difference < 1e-12 | 0.0 | yes |
| Two noisy rollouts differ | difference > 0 | 0.270 | yes |
| Noise-free rollouts are identical | 0.0 | 0.0 | yes |
| Noise-free $`\theta`$ against `dt * cumsum(ω)` | difference < 1e-12 | 1.11e-16 | yes |
| Noise-free $`\theta`$ peak, analytic estimate $`1/\pi`$ | 0.318 ± 0.01 | 0.3151 | yes |
| No side-slip: $`\Delta x \sin\theta - \Delta y \cos\theta`$ | < 1e-15 | 2.08e-17 | yes |
| Path speed $`\sqrt{\Delta x^2 + \Delta y^2}/\Delta t`$ | 1 ± 1e-12 | 1.000000000000 | yes |
| Noise-free end state against `scipy.integrate.solve_ivp` | difference < 5e-3 | 4.06e-06, both $`[0.9817, 0.1543, 0]`$ | yes |
| Exact circle, $`v = 0.75`$, $`\omega = 1`$, 2 s, `dt` = 0.01 | error < 1e-2 | 6.31e-03 | yes |
| Error ratio when `dt` halves (Euler is first order) | 2.0 ± 0.05 | 2.0, 2.0, 2.0 | yes |
| Spread of $`\theta`$ at the end, 4000 rollouts | $`0.001\sqrt{100} = 0.0100`$ ± 0.0005 | 0.0100 | yes |
| Spread of $`x`$ at the end, 4000 rollouts | about $`0.01\sqrt{100} = 0.100`$ ± 0.005 | 0.0998 | yes |
| Mean end position, 4000 rollouts | noise-free value $`[0.982, 0.154]`$ ± 0.01 | $`[0.981, 0.155]`$ | yes |
| Mutation test, `check_mutants.py` | 5 of 5 wrong variants detected | 5 of 5 | yes |

Notes on three rows:

- The `scipy` difference is much smaller than a typical Euler error. The $`\omega`$ signal is symmetric, so the errors of the two halves cancel. The circle rows show the true first-order error.
- The second implementation draws all noise in one call. It has the same order as the two loops: rollout, step, state entry.
- The mutation test copies the notebook to a temporary folder. It applies one mistake from the tables above to the copy. Then it runs the checks on the copy.

## What to look at in the output

The notebook prints no numbers. It draws two figures in the last code cell.

| Figure | What shows success |
|---|---|
| "Control" | $`v`$ is the constant 1. $`\omega`$ is one full sine period between -1 and 1. This figure does not depend on the blocks. |
| "RobotState", panel $`\theta`$ | A smooth bump: 0 at the start, about 0.32 rad at step 50, about 0 at step 100. The ten lines form a thin band. |
| "RobotState", panel $`x`$ | Ten lines rise almost linearly from 0 to about 1.0. They fan out to about ± 0.1 at the end. |
| "RobotState", panel $`y`$ | Ten lines stay near 0 and drift up to about 0.15 on average. They fan out to about ± 0.1. |

How to read the figure:

- The horizontal axis is the step index. 100 steps of 0.01 s are 1 s.
- $`\theta`$ is the integral of $`\omega`$. So $`\theta`$ grows in the first half and returns in the second half.
- The heading is positive during the full second, so $`y`$ grows slowly.
- The $`\theta`$ band is thin because its noise is ten times smaller than the noise on $`x`$ and $`y`$.
- Identical lines mean that the rollouts share one noise sample. Check block 1.
- A fan that does not widen with time means that the states do not chain. Check block 1.

The standard `run-one` command sets the plot backend `Agg`. The executed copy then contains no images.
This command stores the two figures in the executed copy:

```bash
cd repository root
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py \
  --work pora_solutions run-one ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb --timeout 3000
```

Copies of the two figures: `pora_solutions/_notes/_review/ch01-nonholonomic/executed_cell12_fig0.png` (Control) and `executed_cell12_fig1.png` (RobotState).

## Run time

| Run | Time |
|---|---|
| `run-one`, first run | 7.9 s for the cells, 16 s wall time with the kernel start |
| `run-one`, second run | 2.7 s for the cells |
| `check_unicycle.py` | a few seconds |

No training. The 40-minute limit does not apply.

## Link to the SO-101 pipeline

There is no direct link. The SO-101 arm has no wheels, and `third_party/TEACHING.md` lists this step as "Background".
The digest names one parallel and marks it as a judgment.
The disturbances in the rollouts play the role of domain randomization in `SO101PickCubeVision`.

## Review

An independent reviewer examined this unit on 2026-11-17. The verdict is "correct". The reviewer found no error in the two blocks.

### What the reviewer checked

| Item | Method | Result |
|---|---|---|
| Expected result, fixed before the reviewer read the blocks | Equation 1.34 (Problem 2, Section 1.6) with the Euler rule of Equation 1.31 (Section 1.4.1). The loop pattern of Algorithm 1.1 (Section 1.4). | The blocks implement these formulas. |
| Rules | A cell-by-cell comparison with `third_party/pora-exercises/ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb`. | Only the two block bodies in cell 10 differ. Metadata, outputs and all other cells are equal. `dynamics.py` is equal to the upstream file. |
| Method | The reviewer read the block text. | `step` is an explicit Euler step. `rollout` uses two for-loops and calls `step`. No library integrator. |
| Run | `run-one` on the notebook. | `"ok": true`, 2 of 2 blocks filled, 2.8 s. |
| Plot | A run with the inline plot backend, then a look at both figures. | The figures agree with the section "What to look at in the output". All lines stay inside the axis limits of the given plot code, except one $`x`$ line that ends at 1.11. |
| Numbers | The script `pora_solutions/_notes/_review/ch01-nonholonomic/review_recompute.py`. | 24 of 24 checks pass. |
| Earlier scripts | `review_independent.py` (an earlier reviewer run), `check_unicycle.py` and `check_mutants.py` (solver). | 14 of 14, 22 of 22 and 5 of 5. |
| Claims in these notes | A comparison of each formula source, quote and number with the chapter text, the digest and the script output. | All claims are correct. |

### Numbers of the reviewer script

The script reads only the class cell of the notebook. Each reference uses a method that differs from the blocks.

| Check | Reference method | Expected | Got |
|---|---|---|---|
| 2000 random noise-free steps | The rotation matrix $`R(\theta)`$ turns the body velocity $`[v, 0]`$ into the world frame. | difference < 1e-15 | 0.0 |
| Heading $`\pi/2`$, $`v = 0.5`$ | Hand calculation | $`[0, 0.005, \pi/2]`$ | $`[0, 0.005, 1.570796]`$ |
| Heading $`\pi`$, $`v = 0.5`$, $`\omega = 0.3`$ | Hand calculation | $`[-0.005, 0, \pi + 0.003]`$ | $`[-0.005, 0, 3.144593]`$ |
| Reverse speed, clockwise turn | Hand calculation | $`[0.99447363, 1.99766349, 0.39]`$ | $`[0.99447363, 1.99766349, 0.39]`$ |
| Noise draws in a rollout, 4 rollouts of 37 steps | A recorder on `np.random.normal` | 148 draws | 148 |
| Each stored step of this rollout | State $`k`$, control column $`k`$ and the recorded noise give state $`k + 1`$. | difference < 1e-15 | 5.55e-17 |
| Notebook rollouts, seed 0 | A scalar replay with `math.cos` and `math.sin` | difference < 1e-13 | 0.0 |
| Noise-free heading, all 101 columns | Closed form of the sine sum | difference < 1e-14 | 1.11e-16 |
| Noise-free heading peak | Closed form of the sine sum | 0.315100 at step 50 | 0.315100 at step 50 |
| Noise-free end state | `solve_ivp` (DOP853), one solve per step with a constant control | $`[0.981688, 0.154329, 0]`$, difference < 1e-3 | $`[0.981684, 0.154329, 0]`$, difference 4.06e-06 |
| Circle error at `dt` = 0.01 | Leading error term: chord $`\cdot\, \omega \cdot \Delta t / 2`$ | 6.311e-03 ± 1 % | 6.311e-03 |
| Circle error ratio when `dt` halves | Euler is a first-order method (Section 1.4.1). | 2.0 ± 0.05 | 2.0, 2.0 |
| Standard deviation of the noise, 40000 single steps | The `scale` of the given code | $`[0.01, 0.01, 0.001]`$ ± 2 % | $`[0.00996, 0.01006, 0.00100]`$ |

Values of the notebook run with seed 0, for a comparison with your own run:

| Quantity | Value |
|---|---|
| End state of rollout 0 | $`[1.0833, 0.2534, -0.0124]`$ |
| End $`x`$ of the ten rollouts | 0.852 to 1.110 |
| End $`y`$ of the ten rollouts | -0.025 to 0.387 |
| $`\theta`$ at step 50 of the ten rollouts | 0.300 to 0.321 |

### What the reviewer found

| Topic | Finding |
|---|---|
| Signs and frame | Correct. A positive $`\omega`$ turns the robot counterclockwise. A heading of $`\pi/2`$ moves the robot along $`+y`$. |
| Use of the old state | Correct. All three lines use the state at the start of the step. |
| Aliasing | Correct. `step` returns a new array. It does not change its input or the earlier column of `rollouts`. |
| Indices | Correct. Column 0 holds `x0`. Step `k` reads the control column `k` and writes the state column `k + 1`. |
| Noise | Correct. Each rollout and each step draws its own noise, one draw per call of `step`. |
| Control limits | Problem 2 gives $`\lvert v \rvert \le 0.75`$ m/s. The given script uses $`v = 1`$. The notebook does not ask for a clip, so the block has no clip. This is the correct decision. |

### What the reviewer changed

| File | Change |
|---|---|
| The notebook | No change. |
| `pora_solutions/_notes/ch01-nonholonomic.md` | This section. The reviewer changed no other text. |
| `pora_solutions/_notes/_review/ch01-nonholonomic/review_recompute.py` | New file. Command: `.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch01-nonholonomic/review_recompute.py` from the repository root. |
