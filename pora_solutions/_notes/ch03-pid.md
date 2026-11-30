# ch03-pid

Solved notebook: `pora_solutions/ch03/exercises/pid_control.ipynb` (Problem 1 of chapter 3, three blocks).
Sources: the notebook text, the raw chapter `third_party/_web/pora/closed-loop-control.md`, the digest `third_party/_digests/pora/closed-loop-control.md`.

## The idea

An inverted pendulum falls over, because gravity pushes it away from the upright position.
A PD controller measures the angle $`\theta`$ and the angular rate $`\dot{\theta}`$, and it pushes back against both.
The P term acts like a spring, and the D term acts like a brake.
The spring must be stronger than gravity, and the brake must remove energy.
A linear model near upright gives the test: all eigenvalues of $`A`$ must have a negative real part.
The notebook writes the controller, computes $`A`$ with JAX and simulates the nonlinear pendulum from 80 degrees.

## Blocks

```mermaid
flowchart LR
    X["state x = [θ, dθ/dt]"] --> C["Block 0: PD controller<br/>u = kp·θ + kd·dθ/dt"]
    C --> D["Block 1: pendulum dynamics<br/>dx/dt = f(x, u)"]
    X --> D
    D --> J["Block 2: jax.jacobian at x = 0<br/>matrix A"]
    J --> E["np.linalg.eig(A)<br/>real parts < 0 ?"]
    D --> S["odeint from 80 degrees<br/>plot θ(t)"]
```

Sign convention. The chapter and the notebook use opposite signs for the gains.

| Source | Control law | Stabilizing gains |
|---|---|---|
| Chapter, Example 3.3.1 (Section 3.3.2) | $`\delta u = -k_p\theta - k_d\dot{\theta}`$ | positive |
| Notebook, cell 3 | $`u = k_p\theta + k_d\dot{\theta}`$ | negative (`kp = -10`, `kd = -0.5`) |

This note uses the notebook convention in all sections.

### Block 0: `inverted_pendulum_controller`

| Item | Content |
|---|---|
| What the exercise asks | Return the control torque `u` from the state `[θ, dθ]` and the gains `kp`, `kd`. |
| Approach | One line: `u = kp * θ + kd * dθ`. The target is $`\theta = 0`$, so the feedback acts on the state itself. |
| Key formula | $`u = k_p\theta + k_d\dot{\theta}`$ (notebook cell 3). It is the PID law of Section 3.1.1, Eq. 3.3, with $`k_i = 0`$ and with the opposite sign of the error. |
| Sign of the error | Eq. 3.3 defines $`e = r - y`$. With $`r = 0`$ and $`y = \theta`$ this gives $`e = -\theta`$ and $`u = -k_p\theta - k_d\dot{\theta}`$ (Example 3.3.1). The notebook uses $`+\theta`$, so its stabilizing gains are negative. |
| Common mistake | You copy the minus signs of the chapter and keep the negative gains of the notebook. The feedback then pushes the pendulum over. |

Block 0 computes the control torque from the angle and the angular rate. With suitable gains, this torque holds the pendulum upright.

```math
u = \textcolor{#c05192}{k_p}\textcolor{#3078db}{\theta} + \textcolor{#c05192}{k_d}\textcolor{#3078db}{\dot{\theta}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{P gain}\text{: spring, pulls back only if negative}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{angle}\text{: lean from upright, the target is 0}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{D gain}\text{: brake, opposes the rate only if negative}}
\\ \textcolor{#3078db}{\dot{\theta}} &\quad \textcolor{#3078db}{\textbf{angular rate}\text{: how fast the lean changes}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/14_pid_control.py`](../../interactive_math/robotics/14_pid_control.py).
That notebook uses the error of Eq. 3.3, so its stabilizing gains are positive.

### Block 1: `closed_loop_inverted_pendulum`

| Item | Content |
|---|---|
| What the exercise asks | Return $`\dot{\boldsymbol{x}} = [\dot{\theta}, \ddot{\theta}]`$ of the nonlinear pendulum with the PD torque applied. |
| Approach | Compute $`\ddot{\theta}`$ from gravity and torque. Pack both derivatives with `jnp.array`. |
| Key formula | $`\ddot{\theta} = \frac{g}{l}\sin\theta + \frac{1}{ml^{2}}u`$ (notebook cell 3; Example 3.3.1 in Section 3.3.2). |
| Common mistake 1 | You use `np.sin` or `np.array`. JAX then cannot trace the function, and `jax.jacobian` fails in Block 2. |
| Common mistake 2 | You write `(1/m*l**2)*u`. Python reads this as $`(l^{2}/m)\,u`$. Write `u / (m * l**2)`. |
| Common mistake 3 | You use the linear term $`\frac{g}{l}\theta`$ in place of $`\frac{g}{l}\sin\theta`$. Exercise 1.3 must simulate the nonlinear system. |

Judgment on mistake 2: Algorithm 3.3.1 in the chapter prints `(1/m*l**2)*u`. With $`m = l = 1`$ the result is the same, so the listing still gives the correct $`B`$.

Block 1 computes the angular acceleration from gravity and the control torque. Cell 10 integrates this equation, and Block 2 differentiates it.

```math
\ddot{\theta} = \textcolor{#7d6cc4}{\frac{g}{l}}\textcolor{#3078db}{\sin\theta} + \textcolor{#7d6cc4}{\frac{1}{ml^{2}}}\textcolor{#3078db}{u}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{g}{l}} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: strength of the push away from upright}}
\\ \textcolor{#3078db}{\sin\theta} &\quad \textcolor{#3078db}{\textbf{lever of gravity}\text{: zero upright, largest when horizontal}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{ml^{2}}} &\quad \textcolor{#7d6cc4}{\textbf{inverse inertia}\text{: turns torque into angular acceleration}}
\\ \textcolor{#3078db}{u} &\quad \textcolor{#3078db}{\textbf{control torque}\text{: the output of Block 0}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/17_pendulum_dynamics.py`](../../interactive_math/robotics/17_pendulum_dynamics.py).
That notebook measures the angle from the hanging position.

### Block 2: Jacobian of the closed loop

| Item | Content |
|---|---|
| What the exercise asks | Define `f_jac`, the Jacobian of `closed_loop_inverted_pendulum` with respect to the state. |
| Approach | Fix the gains in a wrapper `f_cl(x, t)`. Then call `jax.jacobian(f_cl, argnums=0)`. |
| Key formula | $`A = \frac{\partial f}{\partial \boldsymbol{x}}(\bar{\boldsymbol{x}})`$ (Section 3.3.2). Notebook cell 3 gives the result below the table. |
| Common mistake | You write `jax.jacobian(closed_loop_inverted_pendulum)` with no wrapper. The given line `f_jac(x_eq, 0)` passes only `x` and `t`, so Python reports missing `kp` and `kd`. |

The Jacobian at upright is the system matrix of the linear closed loop. Its eigenvalues tell if a small lean decays.

```math
A = \begin{bmatrix} 0 & \textcolor{#7d6cc4}{1} \\ \textcolor{#7d6cc4}{\frac{g}{l}} + \textcolor{#c05192}{\frac{k_p}{ml^{2}}} & \textcolor{#c05192}{\frac{k_d}{ml^{2}}} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{1} &\quad \textcolor{#7d6cc4}{\textbf{kinematics}\text{: the angle changes at the angular rate}}
\\ \textcolor{#7d6cc4}{\tfrac{g}{l}} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: tips the pendulum away from upright}}
\\ \textcolor{#c05192}{\tfrac{k_p}{ml^{2}}} &\quad \textcolor{#c05192}{\textbf{P term}\text{: spring that must outweigh gravity}}
\\ \textcolor{#c05192}{\tfrac{k_d}{ml^{2}}} &\quad \textcolor{#c05192}{\textbf{D term}\text{: brake that must remove energy}}
\end{aligned}
```

Why the eigenvalues decide. The characteristic polynomial of $`A`$ is $`\lambda^{2} - \frac{k_d}{ml^{2}}\lambda - \left(\frac{g}{l} + \frac{k_p}{ml^{2}}\right) = 0`$.
Both roots have a negative real part only if both coefficients are positive. This gives the stability rule:

```math
\textcolor{#c05192}{k_p} < -\textcolor{#7d6cc4}{mgl} \qquad \text{and} \qquad \textcolor{#c05192}{k_d} < 0
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{P gain}\text{: spring torque per radian of lean}}
\\ \textcolor{#7d6cc4}{mgl} &\quad \textcolor{#7d6cc4}{\textbf{gravity stiffness}\text{: gravity torque per radian near upright}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{D gain}\text{: brake torque per unit of angular rate}}
\end{aligned}
```

With $`m = l = 1`$ the limit is $`k_p \lt-9.81`$. The gain `kp = -10` passes with a small margin of 0.19.
Example 3.1.1 (Section 3.1.1) states the same rule for the double integrator: $`k_p \gt0`$ and $`k_d \gt0`$ in its sign convention.
For the pendulum, "suitable gains" in Example 3.3.1 means that the P term must also cancel gravity.

## Verification

Check script: `pora_solutions/_notes/_review/ch03-pid/check_pid.py`. It runs the code cells of the solved notebook.
It compares them with references that do not use the solution code. Run it from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch03-pid/check_pid.py
```

Result: `19 of 19 checks passed`.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook runs with `run-one` | `"ok": true`, 3 of 3 blocks filled | `"ok": true`, `"filled": 3` | Yes |
| Text outside the blocks equals upstream `third_party/pora-exercises` | identical | identical | Yes |
| Block 0: `u` at $`\theta = 0.3`$, $`\dot{\theta} = -2`$, `kp = -10`, `kd = -0.5` | $`-2.0`$ (by hand) | $`-2.000000`$ | Yes |
| Block 1: dynamics against a NumPy reference, 200 random states, gains, $`g`$, $`m`$, $`l`$ | relative error < 1e-5 (float32) | 3.67e-07 | Yes |
| Block 1: upright is an equilibrium, $`f(0, 0) = 0`$ | `[0, 0]` | `[0. 0.]` | Yes |
| Block 2: $`A`$ against the matrix of notebook cell 3 | `[[0, 1], [-0.19, -0.5]]` | `[[0, 1], [-0.18999958, -0.5]]` | Yes |
| Block 2: $`A`$ against central finite differences in float64 | max difference < 1e-5 | 4.20e-07 | Yes |
| Eigenvalues against the quadratic formula | $`-0.25 \pm 0.35707j`$ | $`-0.25 \pm 0.35707083j`$ | Yes |
| Eigenvalues against `scipy.linalg.eigvals` of the analytic $`A`$ | max difference < 1e-5 | 5.88e-07 | Yes |
| Done when (TEACHING.md, A7): closed-loop eigenvalues are stable | all real parts < 0 | max real part $`-0.25`$ | Yes |
| Open loop (`kp = kd = 0`) is unstable (Example 3.3.1) | eigenvalue $`+\sqrt{g/l} = 3.1321`$ | 3.1321 | Yes |
| Stability rule $`k_p \lt-mgl`$, $`k_d \lt0`$ on a 7 x 4 grid of gains | rule equals the eigenvalue test | equal for all 28 pairs | Yes |
| Simulation against `solve_ivp` DOP853 in float64 | max difference < 0.01 deg | 2.77e-05 deg | Yes |
| Done when (TEACHING.md, A7): the pendulum settles from 80 degrees | $`\lvert\theta\rvert`$ < 0.5 deg for $`t \ge 25`$ s | max 0.205 deg, final 0.077 deg | Yes |
| Energy balance $`V(T) - V(0) = k_d \int_0^T \dot{\theta}^{2}\,dt`$ | $`-1.64125`$ | $`-1.64125`$ | Yes |
| $`V(t)`$ never rises | max step increase < 1e-6 | $`-9.08 \cdot 10^{-14}`$ | Yes |
| Start at 1 degree: nonlinear run against `expm(A t) x0` | max difference < 0.002 deg | 9.83e-04 deg | Yes |
| Start at 0.1 degree: the difference falls faster than the start angle | < 1/100 of the 1 degree value | 2.08e-06 deg | Yes |
| Decay rate of the tail, 15 s to 28 s | $`\mathrm{Re}(\lambda) = -0.25`$ 1/s | $`-0.2499`$ 1/s | Yes |

The energy check uses $`V = \tfrac{1}{2}\dot{\theta}^{2} + \tfrac{g}{l}(\cos\theta - 1) - \tfrac{1}{2}k_p\theta^{2}`$ for $`m = l = 1`$.
The function $`V`$ adds up the stored energy of the closed loop.

```math
V = \textcolor{#3078db}{\tfrac{1}{2}\dot{\theta}^{2}} + \textcolor{#7d6cc4}{\tfrac{g}{l}(\cos\theta - 1)} \textcolor{#c05192}{- \tfrac{1}{2}k_p\theta^{2}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tfrac{1}{2}\dot{\theta}^{2}} &\quad \textcolor{#3078db}{\textbf{kinetic energy}\text{: energy of the swing}}
\\ \textcolor{#7d6cc4}{\tfrac{g}{l}(\cos\theta - 1)} &\quad \textcolor{#7d6cc4}{\textbf{gravity energy}\text{: zero upright, drops as the rod tips}}
\\ \textcolor{#c05192}{-\tfrac{1}{2}k_p\theta^{2}} &\quad \textcolor{#c05192}{\textbf{spring energy}\text{: stored by the P term}}
\end{aligned}
```

The closed-loop equation gives $`\dot{V} = k_d\dot{\theta}^{2}`$. A negative $`k_d`$ can therefore only remove energy.
For `kp = -10`, $`V`$ is positive for all $`\theta \ne 0`$, and $`V`$ grows without limit with $`\lvert\theta\rvert`$.
The only equilibrium is $`\theta = 0`$, because $`9.81\sin\theta = 10\,\theta`$ has no other solution.
These three facts prove that the pendulum returns from every start angle, not only from 80 degrees.
The proof uses the LaSalle invariance principle. This result is not in the chapter.

The small-angle check has a physical limit. The net stiffness $`g/l + k_p`$ is only $`-0.19`$.
The term $`\sin\theta - \theta`$ therefore changes the net stiffness by 0.26 % at 1 degree.
The oscillation frequency $`\sqrt{0.19 - 0.25^{2}}`$ changes by 0.20 % at most. The bound of 0.002 deg allows for that.

## What to look at in the output

Executed copy: `pora_solutions/_executed/ch03/exercises/pid_control.ipynb`. Plot as PNG: `pora_solutions/_notes/_review/ch03-pid/executed_cell10.png`.

| Output | What you must see | Why it shows success |
|---|---|---|
| Cell 8, matrix `A` | `[[0, 1], [-0.18999958, -0.5]]` | Row 2 is $`[g/l + k_p,\ k_d] = [9.81 - 10,\ -0.5]`$. The value $`-0.18999958`$ is $`-0.19`$ in float32. |
| Cell 8, eigenvalues | `-0.25+0.357j` and `-0.25-0.357j` | Both real parts are negative: stable. The imaginary part means that the angle oscillates. |
| Cell 10, plot | The curve starts at 80 deg. It swings to $`-51.7`$ deg at 2.46 s and to $`+25.3`$ deg at 6.24 s. The nearest sample of the notebook is at 6.25 s. Then the curve goes to 0. | The pendulum settles. The angle stays inside 1.6 deg (2 % of 80 deg) after 16.44 s. On the 1000-point time grid of the notebook the value is 16.46 s. The angle is $`-0.077`$ deg at 30 s. |

Three facts to read from the plot:

1. The response is slow. The time constant is $`1/0.25 = 4`$ s, because `kd = -0.5` is a weak brake.
2. The linear model predicts a period of $`2\pi/0.357 = 17.6`$ s. The first swings are faster than that.
   At a large angle, $`\sin\theta \lt\theta`$, so gravity is weaker than the linear model assumes.
3. The gains pass the stability rule with a small margin. Try `kp = -20`, `kd = -6` in your own copy.
   The eigenvalues are then $`-3 \pm 1.09j`$, and the angle settles in 1.44 s with almost no overshoot.

## Run time

| Run | Time |
|---|---|
| `tools/pora_check.py --work pora_solutions run-one ch03/exercises/pid_control.ipynb`, first run | 14.0 s |
| Same command, second run | 5.5 s |
| `check_pid.py` | about 5 s |

The notebook has no training. It uses the CPU only.

The tool sets `MPLBACKEND=Agg` by default. The executed copy then has no plot.
This command keeps the plot in the executed copy:

```bash
# Run from the repository root.
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch03/exercises/pid_control.ipynb --timeout 3000
```

## Link to the SO-101 pipeline

Each SO-101 joint has a PD loop of the same form as Block 0.
The file `third_party/mujoco_menagerie/robotstudio_so101/so101.xml` sets it: `<position kp="998.22" kv="2.731" forcerange="-2.94 2.94"/>`.
The trained policy sends only a target angle to this loop (TEACHING.md, Block A, step A7: "The servo PD loop").

The servo gains are positive, and the gains of the notebook are negative. Both loops push against the error.
MuJoCo computes the torque as `kp * (target - angle) - kv * rate`. This is the sign convention of Eq. 3.3 (Section 3.1.1).
The notebook computes `kp * θ + kd * dθ` with the target at 0, so the same push needs negative gains.
The script `review_second_pass.py` measures the MuJoCo torque for one state and confirms this formula.

## Review

An independent reviewer checked this unit on 2026-11-17. The code of the three blocks is correct. The reviewer changed comment lines and note text only.

Review script: `pora_solutions/_notes/_review/ch03-pid/review_independent.py`. It shares no code with `check_pid.py`. Run it from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch03-pid/review_independent.py
```

Result: 22 of 22 checks passed.

### What the reviewer checked

| Check | Method | Result |
|---|---|---|
| Rules | JSON comparison with `third_party/pora-exercises/ch03/exercises/pid_control.ipynb`: notebook metadata, cell metadata, each line outside the blocks. | Only the three block bodies differ. |
| Run | `tools/pora_check.py --work pora_solutions run-one ch03/exercises/pid_control.ipynb` after the repair. | `"ok": true`, 3 of 3 blocks filled. |
| Block 0 | P term alone, D term alone, sign of the torque for a positive lean and a positive rate. | $`-2.0`$ and $`-0.75`$: the torque opposes the motion. |
| Block 1 | SymPy solves $`ml^{2}\ddot{\theta} = mgl\sin\theta + u`$ (Example 3.3.1) for $`\ddot{\theta}`$. 300 random cases with $`m \ne 1`$ and $`l \ne 1`$. | Worst relative error 2.3e-06 (float32). |
| Block 1 | Order of the output and the inertia term for $`m = 2`$, $`l = 0.5`$. | `[2, 12]`, as expected. |
| Block 2 | SymPy Jacobian at the equilibrium and at $`\boldsymbol{x} = [0.7, -0.3]`$. | `A[1,0]` is $`-0.19`$ and $`-2.4969`$. Both agree. |
| Eigenvalues | Roots of the SymPy characteristic polynomial $`\lambda^{2} + 0.5\lambda + 0.19`$. | $`-0.25 \pm 0.35707j`$. |
| Stability rule | Coefficients of the polynomial in symbols (Routh-Hurwitz test for degree 2). | $`k_d \lt0`$ and $`k_p \lt-mgl`$. |
| Cell 10 | Hand-written RK4 in float64 with a step of 1 ms against the `odeint` run of the notebook. | Max difference 2.75e-05 deg. |
| Numbers of the plot | Same RK4 run. | $`-51.70`$ deg at 2.46 s, $`+25.32`$ deg at 6.24 s, 0.077 deg at 30 s. |
| Test of the test | Positive gains `kp = 10`, `kd = 0.5` from 1 degree. | The pendulum falls. A wrong feedback sign cannot pass. |
| Hint `kp = -20`, `kd = -6` | `np.roots` and the RK4 run. | $`-3 \pm 1.091j`$, 1.44 s, minimum $`-0.03`$ deg. |

### What the reviewer found and changed

| Finding | File | Change |
|---|---|---|
| The comment of Block 0 cited Eq. 3.3 and stated "the error is the state itself". Eq. 3.3 defines $`e = r - y`$, which is $`-\theta`$ here. A learner who puts $`e = -\theta`$ and `kp = -10` into Eq. 3.3 gets positive feedback. | `pid_control.ipynb`, Block 0, comment lines only | The comment now states the sign of the error in Eq. 3.3 and in the notebook. The code line did not change. |
| The same sign statement was in the table of Block 0. | this file | Rows "Approach" and "Key formula" corrected. Row "Sign of the error" added. |
| The note gave 0.26 % as the change of the frequency at 1 degree. This number is the change of the net stiffness. The frequency changes by 0.20 % at most. | this file, `check_pid.py` (comment) | Text corrected. No check changed. |
| The settling time was 16.5 s. The value is 16.44 s (16.46 s on the time grid of the notebook). | this file | Number corrected. |
| The energy argument used only $`V \gt0`$ and $`\dot{V} \le 0`$. This shows that the angle stays bounded. Convergence also needs the fact that $`\theta = 0`$ is the only equilibrium. | this file | Two sentences added. |

Judgment on one design point: `odeint` in cell 10 calls the JAX function, so the right-hand side has float32 precision. The cell is not a block, and the difference from a float64 run is 2.75e-05 deg. No change is necessary.

## Review, second pass

A second independent reviewer checked this unit on 2026-11-17. The code of the three blocks is correct. The reviewer changed note text only.

Review script: `pora_solutions/_notes/_review/ch03-pid/review_second_pass.py`. It shares no code with `check_pid.py` and `review_independent.py`. Run it from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch03-pid/review_second_pass.py
```

Result: `25 of 25 checks passed`.

### What the second reviewer checked

The reviewer derived the expected result before the reviewer read the blocks. The sources are notebook cell 3 and Example 3.3.1 (Section 3.3.2).
Expected: the matrix $`A`$ below, eigenvalues $`-0.25 \pm 0.3571j`$, and a decaying oscillation from 80 degrees.

```math
A = \begin{bmatrix} 0 & 1 \\ -0.19 & -0.5 \end{bmatrix}
```

| Check | Method (not used in the earlier scripts) | Result |
|---|---|---|
| Rules | JSON comparison with the upstream notebook: top-level keys, each cell key, each source line. | Only the three block bodies differ. The block of cell 6 lost the upstream comment `# Note: Use JAX numpy functions (jnp)`. This line is inside the block, so the rules permit it. |
| Run | `tools/pora_check.py --work pora_solutions run-one ch03/exercises/pid_control.ipynb` | `"ok": true`, 3 of 3 blocks filled, 9.8 s. |
| Block 0 | Unit probes: `u(1, 0)`, `u(0, 1)`, `u(0, 0)` with `kp = 3`, `kd = 7`. | `3`, `7`, `0`. Each gain multiplies the correct state. |
| Block 1 | Power balance. The energy is $`E = \tfrac{1}{2}ml^{2}\dot{\theta}^{2} + mgl\cos\theta`$. The torque gives $`\dot{E} = u\,\dot{\theta}`$. 400 random cases with different $`g`$, $`m`$, $`l`$. | Worst relative residual 2.5e-07 (float32). The sign of gravity and the inertia $`ml^{2}`$ are correct. |
| Block 2 | Complex-step derivative of a float64 reference, at the equilibrium and at $`\boldsymbol{x} = [1.1, 0.4]`$. | Max difference 4.2e-07 and 3.5e-07. The shape is 2 x 2. |
| Eigenvalues | Trace and determinant of $`A`$. | $`-0.25 \pm 0.357071j`$. Difference from the notebook 5.9e-07. |
| Cell 10 | Implicit Radau integrator in float64 with dense output. | Max difference from the `odeint` run 2.77e-05 deg. |
| Numbers of the plot | Root finding on $`\dot{\theta} = 0`$ in the dense output. | $`-51.702`$ deg at 2.4636 s, $`+25.318`$ deg at 6.2442 s, $`-5.938`$ deg at 12.41 s, $`-0.0768`$ deg at 30 s. |
| Settling time | Root finding on $`\lvert\theta\rvert = 1.6`$ deg. | 16.4364 s. On the time grid of the notebook: 16.4565 s. |
| Done when (TEACHING.md, A7) | Eigenvalues and the tail of the Radau run. | Max real part $`-0.25`$. Max $`\lvert\theta\rvert`$ is 0.2075 deg for $`t \ge 25`$ s. |
| Energy argument | $`V(T) - V(0)`$ against $`k_d\int\dot{\theta}^{2}dt`$. Minimum of $`V/\theta^{2}`$ on $`[-50, 50]`$ rad. Sign of $`9.81\sin\theta - 10\,\theta`$. | $`-1.641246`$ on both sides. $`V \ge 0.095\,\theta^{2}`$. No second equilibrium. |
| Stability rule | Runs from 1 degree with `kp = -9.9`, `kp = -9.7` and with `kd = +0.5`. | `kp = -9.9` returns to 0. `kp = -9.7` stops at 14.9 deg. `kd = +0.5` grows. The rule $`k_p \lt-mgl`$, $`k_d \lt0`$ holds. |
| Text of the notes | Time constant, linear period, 0.26 % and 0.20 %, hint `kp = -20`, `kd = -6`. | 4 s, 17.6 s, 0.262 % and 0.195 %, $`-3 \pm 1.0909j`$, 1.438 s, minimum $`-0.03`$ deg. All agree. |
| SO-101 link | Line 38 of `so101.xml`; all 6 actuators use the class `sts3215`. A MuJoCo model with one `<position>` actuator. | The line exists. MuJoCo gives $`-194.182`$ N m, equal to `kp * (target - angle) - kv * rate`. |

### What the second reviewer found and changed

| Finding | File | Change |
|---|---|---|
| Section "What to look at" gave the second swing at "6.25 s". The first review gave "6.24 s". The peak is at 6.2442 s. The value 6.25 s is the nearest sample of the notebook grid (6.2462 s). | this file | The row now gives 6.24 s and names the grid value. |
| The angle at 30 s is negative: $`-0.0768`$ deg. The plot row gave it with no sign. | this file | Sign added in the plot row. The row "Done when" gives $`\lvert\theta\rvert`$ and stays. |
| The SO-101 section stated "the same form as Block 0" next to positive gains. A learner can conclude that positive gains fit Block 0. Positive gains make the pendulum of the notebook fall. | this file | Four sentences on the sign convention added, with a measured MuJoCo torque as proof. |

The reviewer found no error in the code of the blocks, in the formulas or in the Verification table.
The value "max 0.205 deg" in the Verification table is correct for the time grid of the notebook. The first sample after 25 s is at 25.015 s.
