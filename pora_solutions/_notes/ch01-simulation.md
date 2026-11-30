# ch01-simulation

Notebook: `pora_solutions/ch01/exercises/simulation.ipynb` (4 blocks). Book: Chapter 1, Problem 1 in section 1.6.
Sources: the notebook text, `third_party/_web/pora/modeling-robot-dynamics.md` and `third_party/_digests/pora/modeling-robot-dynamics.md`.

## The idea

A simulator needs two parts.
The first part is a derivative function. It gets the state now and returns how fast each state variable changes.
The second part is an integrator. It starts at the initial state and follows the derivative in small time steps.
In this exercise you write the derivative function of a damped pendulum and of a bicycle.
SciPy `odeint` is the integrator. It does the same job as Euler, Midpoint and RK4 of section 1.4, with an automatic step size.
The derivative function holds all the physics. The integrator knows nothing about pendulums or wheels.

| Term | Meaning in this note |
|---|---|
| state | The vector $`\boldsymbol{x}`$: $`[\theta, \dot{\theta}]`$ for the pendulum, $`[x, y, \theta]`$ for the bicycle. |
| derivative function | The function $`h(\boldsymbol{x}, t)`$ that returns $`\dot{\boldsymbol{x}}`$ (section 1.4). |
| integrator | The method that turns $`h`$ and $`\boldsymbol{x}_0`$ into a trajectory. |
| trajectory | The array with one state row for each time stamp. |

```mermaid
flowchart LR
    X0[initial state x0] --> I[integrator: odeint]
    T[time stamps t] --> I
    H["derivative function h(x, t)"] --> I
    I --> TR[trajectory: one row per time stamp]
    TR --> P[plot]
```

## Blocks

### Block 0: `dampled_pendulum` (derivative function of the pendulum)

| Item | Content |
|---|---|
| The exercise asks | Return $`\dot{\boldsymbol{x}}`$ for the state $`\boldsymbol{x} = [\theta, \dot{\theta}]`$, in the variable `dx`. |
| Approach | Unpack the state. Compute the angular acceleration. Return the two derivatives as one array. |
| Key formula | $`\dot{x}_0 = x_1`$, $`\dot{x}_1 = -\frac{g}{l}\sin x_0 - \gamma x_1`$. |
| Source | The notebook text of Exercise 1.1 gives the damped equation. Section 1.2.5, Example 1.2.9, Equation 1.24 gives $`\ddot{\theta} = -\frac{g}{L}\sin\theta`$. Section 1.1.2 gives the change to first-order form. |
| Common mistake | The order of the output. `dx[0]` is the angular rate, `dx[1]` is the angular acceleration. A second mistake is `sin` of degrees: the state is in radians. |

`odeint` integrates first-order equations only.
With $`x_0 = \theta`$ and $`x_1 = \dot{\theta}`$, the second-order damped equation becomes two first-order equations.

```math
\dot{x}_0 = \textcolor{#3078db}{x_1}, \qquad \dot{x}_1 = -\frac{\textcolor{#7d6cc4}{g}}{\textcolor{#7d6cc4}{l}}\sin \textcolor{#3078db}{x_0} - \textcolor{#7d6cc4}{\gamma} x_1
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x_1} &\quad \textcolor{#3078db}{\textbf{angular rate}\text{: }\dot{\theta}\text{, how fast the angle changes}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravitational acceleration}\text{: pulls the mass back to the bottom}}
\\ \textcolor{#7d6cc4}{l} &\quad \textcolor{#7d6cc4}{\textbf{pendulum length}\text{: a longer rod swings more slowly}}
\\ \textcolor{#3078db}{x_0} &\quad \textcolor{#3078db}{\textbf{angle}\text{: }\theta\text{ in radians, zero at the bottom}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{damping coefficient}\text{: makes the swing decay over time}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/17_pendulum_dynamics.py`](../../interactive_math/robotics/17_pendulum_dynamics.py).

Section 1.1.2 puts the highest derivative first in the state. The notebook puts the angle first. The solution follows the notebook.

### Block 1: `odeint` call for the pendulum

| Item | Content |
|---|---|
| The exercise asks | Compute `x_odeint` with SciPy `odeint`. |
| Approach | `x_odeint = odeint(dampled_pendulum, x0, t, args=(g, l, γ))` with `g = 9.81`. |
| Key formula | The initial value problem $`\dot{\boldsymbol{x}} = h(\boldsymbol{x}(t), t)`$, $`\boldsymbol{x}(t_0) = \boldsymbol{x}_0`$. |
| Source | Section 1.4 defines the problem. Problem 1 in section 1.6 tells you to call `odeint`. |
| Common mistake | No `args`. Then the function uses its default $`\gamma = 1`$, but the cell sets $`\gamma = 0.5`$ and prints it in the title. The plot then shows the wrong system. |

The differential equation sets the slope of the trajectory at each state and time.
The initial condition selects one trajectory: the one that starts at $`\boldsymbol{x}_0`$.
The bold $`\boldsymbol{x}_0`$ is the initial state vector, not the angle $`x_0`$ of Block 0.

```math
\textcolor{#3078db}{\dot{\boldsymbol{x}}} = \textcolor{#7d6cc4}{h}(\boldsymbol{x}(t), t), \qquad \boldsymbol{x}(t_0) = \textcolor{#3078db}{\boldsymbol{x}_0}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{\boldsymbol{x}}} &\quad \textcolor{#3078db}{\textbf{state derivative}\text{: how fast each state variable changes}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{derivative function}\text{: holds all the physics of the system}}
\\ \textcolor{#3078db}{\boldsymbol{x}_0} &\quad \textcolor{#3078db}{\textbf{initial state}\text{: the state at the first time stamp}}
\end{aligned}
```

`odeint` calls the function as `func(x, t, *args)`. The function of the notebook has this argument order.
`args` fills the parameters by position, so `g` must come before `l` and `γ`.
The result has the shape `(100, 2)`. The line `θ_odeint, dθ_odeint = x_odeint.T` after the block splits the columns.

### Block 2: `open_loop_bicycle` (derivative function of the bicycle)

| Item | Content |
|---|---|
| The exercise asks | Return $`\dot{\boldsymbol{x}}`$ for the state $`\boldsymbol{x} = [x, y, \theta]`$, in the variable `dx_dt`. The code above the block sets $`v = 1`$ and $`\phi = \sin(t)`$. |
| Approach | Read the heading `x[2]`. Write the three lines of the model. |
| Key formula | $`\dot{x} = v\cos\theta`$, $`\dot{y} = v\sin\theta`$, $`\dot{\theta} = \frac{v}{L}\tan\phi`$. |
| Source | Section 1.3.3, Equation 1.29. |
| Common mistake | $`\tan\theta`$ in place of $`\tan\phi`$ in the third line. A second mistake is to ignore `t`: the steering angle is a function of time. |

In Equation 1.29, the rear axle center $`(x, y)`$ moves along the heading at the speed $`v`$.
The steering angle turns the heading, but only while the bicycle moves.

```math
\dot{x} = \textcolor{#3078db}{v}\cos\textcolor{#3078db}{\theta}, \qquad \dot{y} = v\sin\theta, \qquad \dot{\theta} = \frac{v}{\textcolor{#7d6cc4}{L}}\tan\textcolor{#3078db}{\phi}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{forward speed}\text{: moves the bicycle along the heading}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{heading}\text{: splits the speed into }x\text{ and }y\text{ parts}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{wheelbase}\text{: a longer bicycle turns more slowly}}
\\ \textcolor{#3078db}{\phi} &\quad \textcolor{#3078db}{\textbf{steering angle}\text{: positive turns left, negative turns right}}
\end{aligned}
```

The position $`(x, y)`$ does not appear on the right side. Only the heading $`\theta`$ and the time $`t`$ set the derivative.
The steering angle stays in $`[-1, 1]`$ rad, so $`\tan\phi`$ has no singularity.

### Block 3: `odeint` call for the bicycle

| Item | Content |
|---|---|
| The exercise asks | Compute `x_bike` with SciPy `odeint`. |
| Approach | `x_bike = odeint(open_loop_bicycle, x0, t)`. The default wheelbase $`L = 1`$ applies. |
| Key formula | The same initial value problem. Here $`h(\boldsymbol{x}, t) = f(\boldsymbol{x}, \boldsymbol{u}(t))`$ with the input as a known function of time. |
| Source | Section 1.4, the text below the initial value problem. |
| Common mistake | To pass a time step in place of the array `t`. `odeint` needs the full array of time stamps. |

The bicycle model $`f`$ needs the input $`\boldsymbol{u} = [v, \phi]^\top`$.
The open-loop law fixes it in advance, so the derivative function needs only the state and the time.

```math
\textcolor{#7d6cc4}{h}(\boldsymbol{x}, t) = \textcolor{#7d6cc4}{f}(\boldsymbol{x}, \textcolor{#3078db}{\boldsymbol{u}(t)})
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{derivative function}\text{: the function that the integrator calls}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{dynamics function}\text{: the bicycle model of Equation 1.29}}
\\ \textcolor{#3078db}{\boldsymbol{u}(t)} &\quad \textcolor{#3078db}{\textbf{open-loop input}\text{: set in advance, }v = 1\text{ and }\phi = \sin t}
\end{aligned}
```

The cell makes `t` with `np.linspace(0, T, num=int(T/Δt))`. This gives 1000 time stamps with a spacing of 10/999 s, not 0.01 s.
This has no effect on the accuracy. `odeint` selects its own internal steps and only reports at the time stamps.

## Verification

Check script: `pora_solutions/_notes/_review/ch01-simulation/check_simulation.py`.
The script executes the code cells of the solved notebook. Then it tests the functions and the two trajectories of the notebook.
Result on 2026-11-16: 29 of 29 checks passed.

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch01-simulation/check_simulation.py
```

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook run (`run-one`) | `"ok": true`, 4 of 4 blocks filled | `"ok": true`, `"blocks": 4, "filled": 4` | yes |
| Text outside the markers is identical to upstream | 4 cells changed, only inside the markers | 4 cells changed, only inside the markers | yes |
| Pendulum derivative at $`[\pi/2, 0]`$, defaults | $`[0, -9.81]`$ | $`[0, -9.81]`$ | yes |
| Pendulum derivative at $`[0, 2]`$, $`\gamma = 0.5`$ | $`[2, -1]`$ | $`[2, -1]`$ | yes |
| Pendulum derivative at $`[\pi/6, 0]`$, $`l = 2`$, $`\gamma = 0`$ | $`[0, -2.4525]`$ | $`[0, -2.4525]`$ | yes |
| `x_odeint` shape and first row | `(100, 2)`, $`[0.523599, 0]`$ | `(100, 2)`, $`[0.523599, 0]`$ | yes |
| Pendulum trajectory against `solve_ivp` DOP853 (tolerance 1e-12) | max error < 1e-6 | 2.72e-07 | yes |
| Pendulum trajectory against my RK4 of section 1.4.3, 50 sub-steps | max error < 1e-6 | 2.72e-07 | yes |
| Trajectory uses $`\gamma = 0.5`$: distance to a run with $`\gamma = 1`$ | > 0.05 rad | 0.403 rad | yes |
| Energy $`E = \frac{1}{2}l^2\dot{\theta}^2 + gl(1 - \cos\theta)`$ never increases | largest step change ≤ 1e-7 | -4.42e-05 | yes |
| Energy balance $`E(0) - E(T) = \gamma l^2 \int \dot{\theta}^2 dt`$ | 1.305756 | 1.305756 | yes |
| Final angle | below 3 degrees | 2.274 degrees | yes |
| Start at 1 degree against the closed-form damped oscillator | relative error < 1e-3 | 4.80e-05 | yes |
| Bicycle derivative at $`\theta = 0`$, $`t = 0`$ | $`[1, 0, 0]`$ | $`[1, 0, 0]`$ | yes |
| Bicycle derivative at $`\theta = \pi/2`$, $`t = \pi/2`$ | $`[0, 1, \tan 1 = 1.557408]`$ | $`[0, 1, 1.557408]`$ | yes |
| Bicycle derivative at $`\theta = \pi/3`$, $`t = \pi/2`$, $`L = 2`$ | $`[0.5, 0.866025, 0.778704]`$ | $`[0.5, 0.866025, 0.778704]`$ | yes |
| `x_bike` shape and first row | `(1000, 3)`, $`[0, 0, 0]`$ | `(1000, 3)`, $`[0, 0, 0]`$ | yes |
| $`\theta(t) = \int_0^t \tan(\sin\tau)\,d\tau`$ by `quad`, at $`t = 2.503`$ | 2.453474 | 2.453474 | yes |
| The same at $`t = 5.005`$ | 0.890124 | 0.890124 | yes |
| The same at $`t = 10`$ | 2.494464 | 2.494464 | yes |
| $`\theta(2\pi) = 0`$ (the integrand is odd about $`t = \pi`$) | below 1e-4 | 1.06e-05 | yes |
| Time of the largest heading in the first period | $`t = \pi = 3.142`$ | $`t = 3.143`$ | yes |
| Final position by nested `quad` of $`\cos\theta`$ and $`\sin\theta`$ | $`[0.78577, 5.55518]`$ | $`[0.78577, 5.55518]`$ | yes |
| Bicycle trajectory against `solve_ivp` DOP853 | max error < 1e-6 | 6.67e-07 | yes |
| Bicycle trajectory against my RK4, 10 sub-steps | max error < 1e-6 | 6.67e-07 | yes |
| Path length $`= vT`$ (constant speed 1 for 10 s) | 10, error < 1e-3 | 9.999962 | yes |
| No-slip constraint $`\dot{x}\sin\theta - \dot{y}\cos\theta = 0`$ (section 1.2.2) | residual < 1e-3 | 2.08e-05 | yes |
| Chapter methods at the notebook step 0.101 s: RK4 error below Euler error | RK4 < Euler | Euler 5.50, RK4 6.09e-04 | yes |

The errors near 1e-7 against DOP853 come from the default tolerance of `odeint` (about 1.5e-8 per step). They are not model errors.

"Done when" of `third_party/TEACHING.md`, step A2: "Your integrators simulate the damped pendulum and the bicycle."
Both trajectories exist, and each agrees with two independent integrators. The criterion holds.

The last row teaches one more fact. The Euler method of section 1.4.1 is unstable on this pendulum at a step of 0.101 s.
Its amplitude grows from 30 degrees to about 120 degrees in 10 s, while the true amplitude decays.
For the small-angle model, Euler is stable only for $`\Delta t \lt\gamma l / g = 0.051`$ s. RK4 has no problem at this step.

Each Euler step multiplies the amplitude of the small-angle model by one fixed factor.
The factor is less than 1 only for a step below this bound.
With $`\gamma = 0.5`$, $`l = 1`$ and $`g = 9.81`$, the bound is 0.051 s.

```math
\textcolor{#c05192}{\Delta t} < \textcolor{#7d6cc4}{\gamma} \textcolor{#7d6cc4}{l} / \textcolor{#7d6cc4}{g} = 0.051
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{time step}\text{: the fixed Euler step, in seconds}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{damping coefficient}\text{: zero damping leaves no stable step}}
\\ \textcolor{#7d6cc4}{l} &\quad \textcolor{#7d6cc4}{\textbf{pendulum length}\text{: a longer rod allows a larger step}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravitational acceleration}\text{: stronger gravity needs a smaller step}}
\end{aligned}
```

## What to look at in the output

The headless run uses the Agg backend. The executed copy in `pora_solutions/_executed/` thus holds no image, only a warning for `plt.show()`.
Open the notebook in JupyterLab to see the plots. As an alternative, save them as PNG files:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch01-simulation/render_plots.py pora_solutions/_notes/_review/ch01-simulation/plots
```

| Plot | What shows success |
|---|---|
| Pendulum, $`\theta(t)`$ in degrees | The title is "$`l = 1`$, $`\gamma = 0.5`$". The curve starts at 30 degrees with a horizontal tangent. |
| Pendulum, oscillation | A decaying oscillation with a period near 2.0 s (small-angle value 2.012 s). About five periods fit into 10 s. |
| Pendulum, peaks | First minimum near -23 degrees at $`t \approx 1.0`$ s. Next maximum near 18 degrees at $`t \approx 2.0`$ s. End value near 2.3 degrees. |
| Pendulum, wrong result | With $`\gamma = 1`$ (no `args`), the first minimum is near -18 degrees. The angle stays below 1 degree after 6.4 s. |
| Bicycle, path $`y`$ against $`x`$ | An S-shaped path that moves up in $`y`$. It starts at the origin along the $`+x`$ axis. |
| Bicycle, turning points | The path turns back at $`x \approx 1.33`$, then at $`x \approx -0.48`$, then at $`x \approx 2.18`$. It ends at $`(0.786, 5.555)`$. |
| Bicycle, heading | At $`t = 2\pi`$ the heading is 0 again: the tangent is horizontal at $`(0.854, 3.509)`$. The largest heading is 152.7 degrees at $`t = \pi`$. |

The heading never goes below 0. The steering goes left for $`\pi`$ seconds and then right for $`\pi`$ seconds, with equal size.

## Run time

| Step | Time |
|---|---|
| `run-one` for the notebook | 8.2 s in the first run, 3.4 s in the second run (most of it is the kernel start) |
| `check_simulation.py` | about 3 s |

No training. The 40-minute limit is not relevant.

## Link to the SO-101 pipeline

`third_party/TEACHING.md` (steps A1 and A2) gives the link: MuJoCo does this same loop for the SO-101 arm.
It computes the derivative function from the XML model. It integrates with a fixed physics step inside each control step.

## Review

Review date: 2026-11-17. The reviewer is a second agent that did not write the solution.
Review script: `pora_solutions/_notes/_review/ch01-simulation/review_independent.py`. Result: 29 of 29 checks passed.

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch01-simulation/review_independent.py
```

### What the review checked

| Item | Method | Result |
|---|---|---|
| Block 0, pendulum derivative | Comparison with a reference function for 200 random states and parameters. Sign tests for gravity and damping. | Max difference 0. Output order is $`[\dot{\theta}, \ddot{\theta}]`$. |
| Block 1, `odeint` call | Argument order `(g, l, γ)` against the function signature. Distance to a run with the default $`\gamma = 1`$. | The call uses $`l = 1`$ and $`\gamma = 0.5`$ of the cell. Distance to the $`\gamma = 1`$ run: 0.403 rad. |
| Block 2, bicycle derivative | Comparison with Equation 1.29 for 200 random states, times and wheelbases. | Max difference 4.4e-16. The steering term uses $`\tan\phi`$ and divides by $`L`$. |
| Block 3, `odeint` call | Shape, time stamps, first row. | `(1000, 3)`, spacing 10/999 s, start at the origin. |
| Pendulum trajectory | RK4 of section 1.4.3 with 200 sub-steps (step-halving difference 5.7e-12). Taylor-series solver `mpmath.odefun` at 30 digits. | Max error 2.72e-07 (RK4) and 5.05e-08 (Taylor series, 4 time stamps). |
| Bicycle trajectory | RK4 with 40 sub-steps. `mpmath.odefun`. Gauss-Legendre quadrature of $`\tan(\sin\tau)`$ for the heading and of $`\cos\theta`$, $`\sin\theta`$ for the position. | Max error 6.67e-07. Final position $`(0.78577, 5.55518)`$. Path length 9.999962. |
| Energy balance of the pendulum | $`E(0) - E(T)`$ against $`\gamma l^2 \int \dot{\theta}^2 dt`$ on the reference trajectory. | Both sides are 1.305756. |
| Rules | Cell-by-cell comparison with `third_party/pora-exercises/ch01/exercises/simulation.ipynb`. | Only the 4 block bodies differ. Marker lines, metadata and the other cells are identical. |
| Notebook run | `run-one` | `"ok": true`, 4 of 4 blocks filled, 4.7 s. |
| Numbers of the Verification table | New computation of each number with the review script. | All numbers agree. |
| Section numbers in this note | Headings of `third_party/_web/pora/modeling-robot-dynamics.md`. | 1.1.2, 1.2.2, 1.2.5 (Equation 1.24), 1.3.3 (Equation 1.29), 1.4, 1.4.1, 1.4.3 and 1.6 are correct. |

### What the review found

The review found no error in the four blocks. The method is the method that Problem 1 asks for: your derivative functions plus `odeint`.
The review found two inexact statements in this note. No statement about the solution code was wrong.

| Statement in the note | Finding | Change |
|---|---|---|
| Position at $`t = 2\pi`$ is $`(0.857, 3.509)`$. | $`(0.857, 3.509)`$ is the row at the nearest time stamp, $`t = 6.286`$ s. The position at $`t = 2\pi`$ is $`(0.854, 3.509)`$. | Corrected to $`(0.854, 3.509)`$. |
| The Euler method "diverges" at a step of 0.101 s. | The Euler amplitude grows from 30 degrees to about 120 degrees in 10 s. It does not go to infinity in this time. | Changed to "is unstable", with the two amplitudes. |

### What the review changed

| File | Change |
|---|---|
| `pora_solutions/ch01/exercises/simulation.ipynb` | No change. |
| `pora_solutions/_notes/ch01-simulation.md` | The two corrections above and this section. |
| `pora_solutions/_notes/_review/ch01-simulation/review_independent.py` | New file: the review script. |
