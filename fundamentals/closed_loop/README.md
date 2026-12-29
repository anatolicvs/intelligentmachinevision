# Closed-Loop Control: From the Book Chapter to Working Code

Source: PoRA chapter 3, <https://porabook.com/book/closed-loop-control/>.
Second source: R. M. Murray, "Optimization-Based Control" (OBC).

---

## 1. What this lesson gives you

| Question | Answer |
|---|---|
| What is it? | The five control methods of chapter 3 as small Python files that run. |
| What do you learn? | How a robot corrects its own errors while it moves. |
| What do you need to know first? | Vectors, matrices, and the idea of a derivative. |
| How long does it take? | One hour to run and read. One day to do the exercises. |
| How do you know the code is right? | 49 tests. 21 tests check one statement of the chapter each. 28 tests check the code against a second book (section 13). |
| Where is the robot? | Section 9 runs three of the methods on the SO-101 arm model. |

**The one idea of the chapter.** A robot that only replays a plan fails when the world differs from the plan.
A robot that measures its state and corrects its input does not. That correction is feedback.

<p align="center">
  <img src="assets/flow_fun-closed-loop-feedback.png" alt="The reference says where the robot should be. The error is the reference minus the measurement. The controller turns the error into the input u, and the robot moves. The sensor measures the state x and sends the measurement back to the error. A disturbance (a push, friction or a wrong model) acts on the robot." width="770">
</p>

*Read from left to right. The arrow above the row is the feedback from the sensor; the disturbance pushes on the robot from below.*

Open loop has no arrow from the sensor back to the controller. Closed loop has it.

**The second idea: two steps.** First compute a plan. Then track the plan with feedback.

```math
u = \underbrace{\textcolor{#3078db}{\bar{u}}}_{\text{plan (feedforward)}} + \underbrace{\textcolor{#3078db}{\pi(x, \bar{x})}}_{\text{correction (feedback)}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{u}} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: the planned input, without a measurement}}
\\ \textcolor{#3078db}{\pi(x, \bar{x})} &\quad \textcolor{#3078db}{\textbf{feedback law}\text{: reacts to the gap between state and plan}}
\end{aligned}
```

All five methods are a form of this equation. Source: Definition 3.1 and the text after it, lines 9 to 28.

---

## 2. Quick reference

Run every command from the repository root.

| Method | Idea | Use it when | Code | Chapter |
|---|---|---|---|---|
| PID | Push against the error, its sum and its speed. | One signal, no model, small computer. | [`pid.py`](pid.py) | 3.1.1, line 44 |
| Flat tracking | Turn a hard tracking problem into easy PD problems. | The system is differentially flat. | [`flat_tracking.py`](flat_tracking.py) | 3.1.2, line 88 |
| LQR | The best linear feedback for a linear model. | You have a linear model and no limits. | [`lqr.py`](lqr.py) | 3.2, line 181 |
| iLQR | LQR again and again around a better plan. | The model is nonlinear. No hard limits. | [`ilqr.py`](ilqr.py) | 3.3.3, line 569 |
| MPC | Plan a short horizon, do one step, plan again. | The state or the input has limits. | [`mpc.py`](mpc.py) | 3.4, line 620 |
| Models | Double integrator, pendulum, cart-pole, unicycle. | All methods use them. | [`systems.py`](systems.py) | Examples and Problems |
| SO-101 | PD, PID and LQR with joint torques. | You want to see it on our arm. | [`so101.py`](so101.py) | Our application |
| Kalman filter | Predict with the model. Correct with the sensor. | A sensor does not measure the full state. | [`kalman.py`](kalman.py) | OBC section 7.3 |
| OBC cross-check | The lesson code against a second book and against python-control. | You want proof from a second source. | [`obc_crosscheck.py`](obc_crosscheck.py) | `obc.md` |

| Task | Command |
|---|---|
| Install the environment | `pixi install --frozen -e pora` |
| Run all tests | `pixi run --frozen -e pora fund-test` |
| Draw all figures | `pixi run --frozen -e pora python -m fundamentals.closed_loop.demo` |
| Run the SO-101 comparison | `pixi run --frozen -e pora python -m fundamentals.closed_loop.so101` |
| Run the OBC cross-check on Slurm | `sbatch slurms/obc_check.sh` |

---

## 3. Words and symbols

| Word or symbol | Meaning |
|---|---|
| state $`x`$ | The numbers that describe the robot now. Example: angle and speed. |
| input $`u`$ | What the controller sends to the motor. Example: a torque. |
| reference $`r`$ | The value that you want. |
| error $`e`$ | Reference minus measurement, $`e = r - y`$. |
| gain | A number that multiplies the error. A larger gain reacts harder. |
| nominal trajectory $`(\bar{x}, \bar{u})`$ | The plan: states and inputs over time. |
| feedforward | The planned input $`\bar{u}`$. It uses no measurement. |
| feedback | The correction that uses the measurement. |
| stable | The error goes to zero and stays there. |
| eigenvalue | A number that tells how fast an error grows or dies. Negative real part: it dies. |
| $`A`$, $`B`$ | The linear model: $`\dot{x} = Ax + Bu`$, or $`x_{t+1} = Ax_t + Bu_t`$ in discrete time. |
| $`Q`$, $`R`$ | Cost weights. $`Q`$ punishes state error. $`R`$ punishes input effort. |
| $`K`$ | The feedback gain matrix. LQR law: $`u = -Kx`$. |
| $`P`$ | The cost-to-go matrix. $`x^\top P x`$ is the cost from state $`x`$ to the end. |
| horizon $`N`$ | The number of future steps in one optimization. |

| Abbreviation | Full form |
|---|---|
| PID | Proportional, Integral, Derivative |
| LQR | Linear Quadratic Regulator |
| iLQR | Iterative Linear Quadratic Regulator |
| MPC | Model Predictive Control |
| DARE | Discrete-time Algebraic Riccati Equation |
| PoRA | Principles of Robot Autonomy (the book) |

---

## 4. Lesson 1: PID control

**Problem.** Hold one value at its reference. You have no model.

**Rule.** Source: section 3.1.1, line 44. The law computes the input from the error alone.

```math
u(t) = \textcolor{#c05192}{k_p}\, \textcolor{#bd601c}{e(t)} + \textcolor{#c05192}{k_i} \textcolor{#bd601c}{\int_0^t e(\tau)\, d\tau} + \textcolor{#c05192}{k_d}\, \textcolor{#bd601c}{\frac{d}{dt} e(t)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{proportional gain}\text{: how hard it pushes on the error now}}
\\ \textcolor{#bd601c}{e(t)} &\quad \textcolor{#bd601c}{\textbf{error}\text{: reference minus measurement}}
\\ \textcolor{#c05192}{k_i} &\quad \textcolor{#c05192}{\textbf{integral gain}\text{: how hard it pushes on old errors}}
\\ \textcolor{#bd601c}{\int_0^t e(\tau)\, d\tau} &\quad \textcolor{#bd601c}{\textbf{integral}\text{: the sum of the past errors}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{derivative gain}\text{: how hard it brakes}}
\\ \textcolor{#bd601c}{\tfrac{d}{dt} e(t)} &\quad \textcolor{#bd601c}{\textbf{derivative}\text{: the speed of the error}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/14_pid_control.py`](../../interactive_math/robotics/14_pid_control.py).

| Term | Looks at | Effect | Too large |
|---|---|---|---|
| P, $`k_p e`$ | The error now. | Pushes toward the reference. | Oscillation. It amplifies sensor noise. |
| I, $`k_i \int e`$ | The sum of past errors. | Removes an error that stays. | Slow swings. |
| D, $`k_d \dot{e}`$ | The speed of the error. | Brakes. Damps oscillation. | A slow response. |

**Code.** The complete controller is ten lines: [`pid.py`](pid.py), class `PID`.

```python
error = reference - measurement
self.integral += error * self.dt
derivative = (error - self.last_error) / self.dt
return self.kp * error + self.ki * self.integral + self.kd * derivative
```

**What you see.** A mass that you push with force $`u`$ is a double integrator, $`\ddot{x} = u`$ (Example 3.1.1, line 62).
With PD control the two eigenvalues are $`\lambda = -\frac{k_d}{2} \pm \frac{1}{2}\sqrt{k_d^2 - 4k_p}`$.
Both are stable when $`k_p \gt0`$ and $`k_d \gt0`$.

```math
\lambda = \textcolor{#c05192}{-\frac{k_d}{2}} \pm \frac{1}{2}\textcolor{#c05192}{\sqrt{k_d^2 - 4k_p}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{-\tfrac{k_d}{2}} &\quad \textcolor{#c05192}{\textbf{center}\text{: the mean of the two eigenvalues}}
\\ \textcolor{#c05192}{\sqrt{k_d^2 - 4k_p}} &\quad \textcolor{#c05192}{\textbf{spread}\text{: imaginary if }4k_p > k_d^2\text{, the mass swings}}
\end{aligned}
```

![PD gains](figures/01_pd_gains.png)

| Gains | Result in the figure |
|---|---|
| $`k_p = 4`$, $`k_d = 0.4`$ | The mass swings around zero for many seconds. |
| $`k_p = 4`$, $`k_d = 4`$ | The mass goes to zero fast, without overshoot. Here $`k_d^2 = 4 k_p`$. |
| $`k_p = 4`$, $`k_d = 16`$ | The mass creeps to zero. |

**Proof in the tests.**

| Test | Statement that it checks |
|---|---|
| `test_pd_eigenvalue_formula_of_example_3_1_1` | The formula above equals the numeric eigenvalues. |
| `test_pd_stabilizes_the_inverted_pendulum_of_problem_1` | PD makes the unstable upright pendulum stable (Problem 1, line 786). |
| `test_integral_term_removes_the_steady_state_error` | With a constant force of 2 and $`k_p = 4`$, PD stops 0.5 away. PID reaches the reference. |

**Limit.** PID for tracking a moving reference is a heuristic. It needs new gains for each task (section 3.1.2, line 90).

---

## 5. Lesson 2: Tracking with differential flatness

**Problem.** A wheeled robot must follow a path. Its equations are nonlinear.

**Idea.** Some systems have a "flat output". For the unicycle it is the position $`(x, y)`$.
The second derivative of the flat output is a virtual input $`w`$. For $`w`$ the problem is linear.

**Rule.** Source: Example 3.1.2, line 150.

```math
\begin{bmatrix} \ddot{x} \\ \ddot{y} \end{bmatrix} = \underbrace{\begin{bmatrix} \cos\theta & -v\sin\theta \\ \sin\theta & v\cos\theta \end{bmatrix}}_{\textcolor{#7d6cc4}{J(\theta, v)}} \begin{bmatrix} \textcolor{#3078db}{a} \\ \textcolor{#3078db}{\omega} \end{bmatrix} =: \begin{bmatrix} \textcolor{#3078db}{w_1} \\ \textcolor{#3078db}{w_2} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{J(\theta, v)} &\quad \textcolor{#7d6cc4}{\textbf{input map}\text{: maps the real inputs to the accelerations}}
\\ \textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: real input, changes the speed }v}
\\ \textcolor{#3078db}{\omega} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: real input, changes the heading }\theta}
\\ \textcolor{#3078db}{w_1} &\quad \textcolor{#3078db}{\textbf{virtual input}\text{: commanded acceleration of }x}
\\ \textcolor{#3078db}{w_2} &\quad \textcolor{#3078db}{\textbf{virtual input}\text{: commanded acceleration of }y}
\end{aligned}
```

A PD law sets each virtual input. It drives the position error to zero.
The law for $`w_2`$ has the same parts as the law for $`w_1`$.

```math
w_1 = \textcolor{#3078db}{\ddot{x}_d} + \textcolor{#c05192}{k_p} (\textcolor{#bd601c}{x_d - x}) + \textcolor{#c05192}{k_d} (\textcolor{#bd601c}{\dot{x}_d - \dot{x}}), \qquad w_2 = \ddot{y}_d + k_p (y_d - y) + k_d (\dot{y}_d - \dot{y})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\ddot{x}_d} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: the acceleration of the reference}}
\\ \textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{proportional gain}\text{: pulls }x\text{ toward }x_d}
\\ \textcolor{#bd601c}{x_d - x} &\quad \textcolor{#bd601c}{\textbf{position error}\text{: reference minus actual }x}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{derivative gain}\text{: damps the approach}}
\\ \textcolor{#bd601c}{\dot{x}_d - \dot{x}} &\quad \textcolor{#bd601c}{\textbf{velocity error}\text{: reference minus actual velocity in }x}
\end{aligned}
```

| Step | Action | Function in [`flat_tracking.py`](flat_tracking.py) |
|---|---|---|
| 1 | Fit a cubic $`x_d(t)`$, $`y_d(t)`$ through the start and the end state. | `cubic_coefficients` |
| 2 | Read the reference position, speed and acceleration at time $`t`$. | `reference` |
| 3 | Compute $`w`$ with the PD law. $`\ddot{x}_d`$ is the feedforward term. | `tracking_control` |
| 4 | Solve $`J [a, \omega]^\top = w`$ for the real inputs. | `controls_from_virtual` |

**What you see.** The setup is Problem 5 (line 872): 25 s, noise on the speed and on the turn rate.

![Unicycle tracking](figures/05_unicycle_tracking.png)

| Controller | Distance to the goal at the end, 5 noise seeds |
|---|---|
| Open loop | 0.99 m to 4.17 m |
| Closed loop, $`k_p = k_d = 2`$ | 0.04 m to 0.21 m |

**Limit.** $`J`$ has no inverse at $`v = 0`$. The robot must not stop on the path.
The code replaces a speed below 0.01 m/s with 0.01 m/s. This guard is ours, not from the chapter.

---

## 6. Lesson 3: LQR

**Problem.** You have a linear model. You want the best feedback gain, not a hand-tuned one.

**Idea.** Write a cost: state error costs $`x^\top Q x`$, effort costs $`u^\top R u`$. LQR gives the gain $`K`$ with the lowest total cost.

**Rule, discrete time.** Source: section "Discrete-time LQR", line 285. Start at the end, $`P_N = Q_f`$. Go backward:

```math
\textcolor{#c05192}{K_t} = (\textcolor{#c05192}{R} + B^\top \textcolor{#3078db}{P_{t+1}} B)^{-1} B^\top P_{t+1} A, \qquad \textcolor{#3078db}{P_t} = \textcolor{#c05192}{Q} + A^\top P_{t+1} A - A^\top P_{t+1} B K_t, \qquad \textcolor{#3078db}{u_t} = -K_t x_t
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: turns the state into the input}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: punishes input effort}}
\\ \textcolor{#3078db}{P_{t+1}} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: already known, because the pass runs backward}}
\\ \textcolor{#3078db}{P_t} &\quad \textcolor{#3078db}{\textbf{cost-to-go}\text{: lowest cost from step }t\text{ is }x_t^\top P_t x_t}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: punishes state error}}
\\ \textcolor{#3078db}{u_t} &\quad \textcolor{#3078db}{\textbf{control input}\text{: linear in the state}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/15_lqr.py`](../../interactive_math/robotics/15_lqr.py).

Repeat the step until $`P`$ stops changing. The result is one constant gain $`K`$ for all time.

**Code.** One step of the recursion is two lines: [`lqr.py`](lqr.py), function `riccati_step`.

```python
K = np.linalg.solve(R + B.T @ P_next @ B, B.T @ P_next @ A)
P = Q + A.T @ P_next @ A - A.T @ P_next @ B @ K
```

| Function | Problem that it solves | Chapter |
|---|---|---|
| `lqr_continuous` | Infinite horizon, continuous time. | Algorithm 3.2.1, line 219 |
| `lqr_discrete_finite` | Finite horizon. One gain for each step. | line 285 |
| `lqr_discrete_infinite` | Infinite horizon. Repeats `riccati_step` until convergence. | Problem 2, line 790 |
| `lqr_affine` | Time-varying, with offset and linear cost terms. The inner solver of iLQR. | line 341 |
| `tracking_control` | $`u = \bar{u} - K (x - \bar{x})`$: follow a plan. | 3.2.2, line 367 |

**How to choose the cost weights.** Use diagonal matrices for $`Q`$ and $`R`$. A larger entry in $`Q`$ makes that state error smaller.
A larger $`R`$ makes the controller use less effort. Source: "Designing the cost matrices", line 255.

**What you see.** The cart-pole of Problem 2: pole mass 2 kg, cart mass 10 kg, pole length 1 m, step 0.1 s.
The nonlinear model becomes linear near the upright state: $`A = I + \Delta t \frac{\partial f}{\partial s}`$, $`B = \Delta t \frac{\partial f}{\partial u}`$.

```math
A = \textcolor{#7d6cc4}{I} + \textcolor{#7d6cc4}{\Delta t} \textcolor{#7d6cc4}{\frac{\partial f}{\partial s}}, \qquad B = \Delta t \textcolor{#7d6cc4}{\frac{\partial f}{\partial u}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{I} &\quad \textcolor{#7d6cc4}{\textbf{identity}\text{: carries the state into the next step}}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{time step}\text{: one Euler step of 0.1 s}}
\\ \textcolor{#7d6cc4}{\tfrac{\partial f}{\partial s}} &\quad \textcolor{#7d6cc4}{\textbf{state Jacobian}\text{: slope of the model in the state}}
\\ \textcolor{#7d6cc4}{\tfrac{\partial f}{\partial u}} &\quad \textcolor{#7d6cc4}{\textbf{input Jacobian}\text{: slope of the model in the force}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/03_derivatives_jacobians.py`](../../interactive_math/foundations/03_derivatives_jacobians.py).

![LQR cart-pole](figures/02_lqr_cartpole.png)

| Result | Value |
|---|---|
| Recursion steps until the change of $`P`$ is below $`10^{-4}`$ | 414 |
| Gain $`K_\infty`$ for $`u = -K_\infty (s - \bar{s})`$ | $`[-0.73,\; 231.85,\; -4.22,\; 68.25]`$ |
| Start: pole 45 degrees from upright | The pole is upright after about 7 s. The cart is back at zero after about 28 s. |
| Track a cart reference $`\bar{x}(t) = 10 \sin(2\pi t / 10)`$ | Poor. The pole swings up to 0.30 rad away from upright. |

The chapter prints this gain with the opposite sign, because Problem 2 writes $`u = K\tilde{s}`$. The control is the same.
The tracking is poor for a reason: the reference is not a motion that the cart-pole can do.
An accelerating cart must tilt the pole. LQR tracking needs a plan that obeys the dynamics (Problem 2, part d).

**Limits.** LQR has no input limits. The model must be linear, or you must stay near the linearization point.

---

## 7. Lesson 4: iLQR

**Problem.** Swing the pole up from hanging down. One linear model cannot describe that motion.

**Idea.** Guess a plan. Make a linear model around the plan. Solve LQR for a better plan. Repeat.

<p align="center">
  <img src="assets/flow_fun-closed-loop-ilqr.png" alt="1 start with zero inputs and roll the model forward. 2 linearize the dynamics along the plan. 3 expand the cost along the plan. 4 the backward pass solves an affine LQR and gives K_t and k_t. 5 the forward pass rolls out with the new law. 6 the rollout becomes the new plan. 7 if the inputs changed, go back to step 2; if not, the result is the plan and the feedback gains." width="620">
</p>

*Read the top row from left to right, then the lower row from right to left. While the inputs change, the arrow goes back up to step 2.*

**Rule.** Source: section 3.3.3, line 575. The forward pass uses:

```math
u_t = \textcolor{#3078db}{\bar{u}_t} - \textcolor{#3078db}{k_t} - \textcolor{#c05192}{K_t} (\textcolor{#bd601c}{x_t - \bar{x}_t})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{u}_t} &\quad \textcolor{#3078db}{\textbf{nominal input}\text{: the input of the current plan}}
\\ \textcolor{#3078db}{k_t} &\quad \textcolor{#3078db}{\textbf{feedforward step}\text{: moves the plan input toward a lower cost}}
\\ \textcolor{#c05192}{K_t} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: pushes the state back toward the plan}}
\\ \textcolor{#bd601c}{x_t - \bar{x}_t} &\quad \textcolor{#bd601c}{\textbf{state deviation}\text{: the rollout state minus the plan state}}
\end{aligned}
```

The chapter gives four practical rules (line 599). The code [`ilqr.py`](ilqr.py) uses three of them:

| Rule of the chapter | In the code |
|---|---|
| Give a good initial trajectory. | Zero inputs. This is enough for the cart-pole. |
| Regularize: add $`\mu I`$. | `mu=1e-6` on $`H_{uu}`$. |
| Set a termination rule. | Stop when the largest input change is below `eps=1e-3`. |
| Do a line search in the forward pass. | Step length 1, 0.5, 0.25 and so on, until the cost falls. |

**What you see.** Problem 3 (line 833) with the cost matrices of the notebook.

![iLQR swing-up](figures/03_ilqr_swingup.png)

| Result | Value |
|---|---|
| Iterations | 177 |
| Cost at the start and at the end | 5379 and 1224 |
| Replay the plan, open loop | Fails. The pole ends 4.9 rad from upright. |
| Plan with feedback, closed loop | Succeeds. Each of the four state errors is 0.001 or smaller. |

Why does the replay fail? The plan uses the Euler model with a step of 0.1 s. The simulation uses exact physics.
The small difference grows. The feedback term $`-K_t (x_t - \bar{x}_t)`$ removes it.
This is the two-step idea of section 1, in one algorithm.

**Limits.** The result is a local optimum. iLQR has no hard limits on state or input.

**Next lesson.** [`fundamentals/ergodic_control/`](../ergodic_control/README.md) uses `lqr.lqr_affine` for a cost that joins all time steps: the ergodic metric. The function `ilqr.ilqr` does not fit that cost.

---

## 8. Lesson 5: MPC

**Problem.** The motor has a maximum force. The state must stay inside a region. LQR cannot promise that.

**Idea.** Source: section 3.4.1, line 636.

1. Measure the state.
2. Solve an optimization problem for the next $`N`$ steps, with all limits as constraints.
3. Apply only the first input.
4. Discard the other inputs.
5. Go to step 1.

Step 3 is the feedback: each new solve starts from a new measurement.

**Rule.** Source: section 3.4.2, line 655, with the constraints of Problem 4, line 858. Each solve finds the inputs with the lowest cost that obey all limits.

```math
\min_{u_0, \ldots, u_{N-1}} \; x_N^\top \textcolor{#c05192}{Q_f} x_N + \sum_{k=0}^{\textcolor{#7d6cc4}{N}-1} \left( x_k^\top \textcolor{#c05192}{Q} x_k + u_k^\top \textcolor{#c05192}{R} u_k \right) \quad \text{subject to} \quad x_{k+1} = A x_k + B u_k, \;\; x_l \le x_k \le x_u, \;\; \lVert u_k \rVert_\infty \le \textcolor{#7d6cc4}{r_u}, \;\; \lVert x_N \rVert_\infty \le \textcolor{#7d6cc4}{r_N}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{Q_f} &\quad \textcolor{#c05192}{\textbf{terminal weight}\text{: stands for the cost after the horizon}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: the number of future steps in one solve}}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: punishes state error}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: punishes input effort}}
\\ \textcolor{#7d6cc4}{r_u} &\quad \textcolor{#7d6cc4}{\textbf{input limit}\text{: each input entry stays in }[-r_u, r_u]}
\\ \textcolor{#7d6cc4}{r_N} &\quad \textcolor{#7d6cc4}{\textbf{terminal limit}\text{: }r_N = 0\text{ forces }x_N = 0}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/16_mpc.py`](../../interactive_math/robotics/16_mpc.py).

**Code.** [`mpc.py`](mpc.py): `solve_mpc` solves one problem with `cvxpy`. `run_mpc` is the loop.

**What you see.** Problem 4 uses the double integrator of Lesson 1, with Euler steps of length 1:

```math
\textcolor{#7d6cc4}{A} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad \textcolor{#7d6cc4}{B} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{system matrix}\text{: adds the speed to the position}}
\\ \textcolor{#7d6cc4}{B} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: the input changes only the speed}}
\end{aligned}
```

The other values are $`Q = I`$, $`R = 10`$, horizon $`N = 3`$ and start $`(-5.5, 3)`$.

![MPC terminal cost](figures/04_mpc_terminal_cost.png)

| Setup | Feasible | Closed-loop cost | Plan against real path |
|---|---|---|---|
| $`Q_f = Q`$, no terminal constraint | Yes | 80.07 | They differ by up to 0.98. |
| $`Q_f`$ from the DARE, no terminal constraint | Yes | 79.29 | They agree. |
| Terminal constraint $`x_N = 0`$, $`N = 3`$ | No | none | The horizon is too short to reach the origin. |
| Terminal constraint $`x_N = 0`$, $`N = 6`$ | Yes | 79.33 | |
| Terminal constraint $`x_N = 0`$, $`N = 10`$ | Yes | 79.29 | |

**Why the DARE terminal cost is better.** A horizon of 3 steps is blind after step 3.
$`Q_f = Q`$ tells the solver that the future after step 3 costs almost nothing. That is false.
The DARE matrix $`P`$ gives the true cost of the infinite future, $`x^\top P x`$. Thus the short plan equals the long plan.
Here the limits are not active near the end. That is the condition for this equality.

OBC Exercise 4.4 shows the hard case. An unstable plant, horizon 3 and a weak terminal cost give an unstable loop.
The DARE terminal cost makes the same loop stable for each horizon (section 13).

**Limits.** The solver must finish inside one control period. A bad terminal design can leave the next problem without a solution.

---

## 9. The methods on the SO-101 arm

The real SO-101 servo takes a position target. The PD loop is inside the servo.
[`so101.py`](so101.py) switches the position actuators of the MuJoCo model off and applies joint torques.
Thus the loop is in your code and you can see each term.

| Item | Value | Source |
|---|---|---|
| Model | `third_party/mujoco_menagerie/robotstudio_so101/scene.xml` | The MJCF file. |
| State | 6 joint angles and 6 joint speeds | The model. |
| Input | 6 joint torques, limit 2.94 N m | `so101.xml:38`, `forcerange`. |
| Control rate | 50 Hz | The rate of the `SO101PickCube` task. |
| Target pose | The hover pose of the pick task | `mujoco_playground/robots/so101/real/constant.py:101-103`. |
| Test | Start 0.1 rad away. A push of 1.5 N m on the shoulder for 0.2 s at 2 s. | `so101.run`. |

| Controller | Law |
|---|---|
| PD | $`u = k_p e + k_d \dot{e}`$ for each joint, $`k_p = 20`$, $`k_d = 1`$. |
| PID | PD plus $`k_i \int e`$, $`k_i = 40`$. |
| LQR | $`u = \bar{u} - K (x - \bar{x})`$. $`\bar{u}`$ is the torque that holds the arm against gravity. $`K`$ comes from the linearized model. |

![SO-101 PD, PID, LQR](figures/06_so101_pd_pid_lqr.png)

Largest joint error in rad, at 6 s:

| Controller | Model is exact | Payload of 0.1 kg that the controller does not know |
|---|---|---|
| PD | 0.0205 | 0.0287 |
| PID | 0.0008 | 0.0008 |
| LQR with gravity feedforward | 0.0003 | 0.0087 |

**What this teaches.**

| Observation | Reason |
|---|---|
| PD leaves an error. | Gravity pulls with a constant torque. P needs an error to push back. |
| PID removes the error in both columns. | The integral grows until it balances any constant torque. It needs no model. |
| LQR is the most exact with the right model. | The feedforward term cancels gravity before an error appears. |
| LQR is 29 times worse with the unknown payload. | The feedforward term comes from the model. A wrong model gives a wrong feedforward. |

This is the sim-to-real problem in one table.
A controller that trusts its model is excellent in simulation and worse on the real arm.
The cures are the same as in [`third_party/SIM2REAL.md`](../../third_party/SIM2REAL.md): measure the model (system identification), or make the controller tolerate the error.

**Where each idea is in the SO-101 learning pipeline.**

| Idea of the chapter | Place in the pipeline |
|---|---|
| PD loop | The position actuator of the MJCF, with identified gains. `mujoco_playground/robots/so101/sim/scene.py:58-70`. |
| Delta input | The vision policy sends joint increments. `pick_cube/so101/task.py:319-329`. Compare section 3.4.3, line 730. |
| Receding horizon | ACT predicts a chunk of actions and plans again. |
| Feedback law | The trained policy is a closed-loop control law $`u = \pi(x)`$. |

---

## 10. Which method do I use?

<p align="center">
  <img src="assets/flow_fun-closed-loop-choose.png" alt="Without a model, use PID. With a model and hard limits on the state or the input, use MPC. Without limits and with a model that is linear near the task, use LQR. If the model is not linear and the system is differentially flat, use flat tracking with PD; if it is not flat, use iLQR." width="770">
</p>

*Answer the questions from left to right; each arrow down gives the method for that answer.*

| Method | Needs a model | Handles limits | Compute for each step | Fails when |
|---|---|---|---|---|
| PID | No | No | A few multiplications | The reference moves fast. The gains fit another task. |
| Flat tracking | Yes | No | One 2 by 2 solve | $`J`$ is singular, at $`v = 0`$ for the unicycle. |
| LQR | Linear | No | One matrix product | The state is far from the linearization point. |
| iLQR | Nonlinear | No | Offline iterations, then one product | The first guess is bad. The result is only local. |
| MPC | Linear here | Yes | One optimization | The solver is too slow. The horizon is too short. |

No single goal, for example coverage or search: see [`fundamentals/ergodic_control/`](../ergodic_control/README.md).

---

## 11. Do the exercises yourself

This code solves the same problems as five notebooks of `pora-exercises`. Do the notebook first. Then compare with this code.

| Notebook in `third_party/pora-exercises/ch03/exercises/` | Compare with |
|---|---|
| `pid_control.ipynb` | `pid.py`, `systems.pendulum` |
| `cartpole_lqr_control.ipynb` | `lqr.lqr_discrete_infinite`, test `test_lqr_balances_the_cartpole_of_problem_2c` |
| `cartpole_iterative_lqr.ipynb` | `ilqr.py` |
| `linear_mpc.ipynb` | `mpc.py` |
| `unicycle_trajectory_tracking.ipynb` | `flat_tracking.py` |

The notebook workflow is in [`third_party/TEACHING.md`](../../third_party/TEACHING.md).

---

## 12. What is from the chapter and what is ours

| Item | Origin |
|---|---|
| All control laws and recursions | The chapter. Each file names the section. |
| Models and parameter values | The chapter and the notebooks of `pora-exercises/ch03`. |
| Cost matrices of the swing-up and the MPC setup | The notebooks `cartpole_iterative_lqr.ipynb` and `linear_mpc.ipynb`. |
| Sampling rule of the PID class | Ours. The chapter gives the continuous law only. |
| Linearization by central differences | Ours. The chapter uses `jax.jacobian` (Algorithm 3.3.1, line 533). |
| Step lengths of the line search | Ours. The chapter names the line search without numbers. |
| Speed guard at $`v = 0`$ | Ours. The chapter names the problem only. |
| SO-101 application and its gains | Ours. Model values come from the MJCF and from `mujoco_playground`. |
| `kalman.py`, `obc_crosscheck.py` and their tests | Ours. The equations come from OBC, not from PoRA chapter 3. |
| Not in the code | Dynamic programming and HJB (3.3.1), DDP, delta-input MPC (3.4.3). |

One known print error of the chapter: the JAX listing writes `(1/m*l**2)*u`. The equation has $`1/(ml^2)`$. The code here follows the equation.

---

## 13. Cross-check against a second book

Source: R. M. Murray, "Optimization-Based Control" (OBC).
The code of this section is ours: [`obc_crosscheck.py`](obc_crosscheck.py), [`kalman.py`](kalman.py), [`tests/test_obc_crosscheck.py`](tests/test_obc_crosscheck.py).
Measured on 2026-11-28 by Slurm job 26013654 (python-control 0.10.2). All numbers: [`figures/obc_crosscheck.json`](figures/obc_crosscheck.json).

| Check | Lesson code | Result |
|---|---|---|
| a. Horizon and stability (OBC Exercise 4.4) | `lqr.lqr_discrete_finite`, `mpc.run_mpc` | Horizon 3: $`K = [0.1948, 0.1168]`$, unstable (radius 1.931). Smallest stable horizon: 6. DARE terminal cost: stable for each horizon (radius 0.951). |
| a. Terminal cost (OBC Exercise 4.5) | `mpc.run_mpc` | DARE terminal cost: cost 29.25 for horizons 1, 2, 3 and 5. Terminal cost $`0.1 I`$: 2799, 88.2, 29.8, 29.25. |
| b. LQR against python-control | `lqr.lqr_continuous`, `lqr.lqr_discrete_infinite` | 8 cases. Largest relative gap of $`K`$: 2e-11. OBC Example 3.4: $`K = [q, \sqrt{2q}]`$ to 1e-15. |
| c. Kalman filter | `kalman.steady_state` | Gain $`[0.44, 0.80]`$, equal to `control.dlqe` to 3e-12. |
| c. LQG | `lqr.lqr_discrete_infinite`, `kalman.correct` | Cost for one step: 0.0744 predicted, 0.0743 sampled. With the true state: 0.0286. Without a filter: 1.48. |
| d. Gain schedule (OBC Example 2.1) | `LimeUnicycleLQR` in `isaac-sim/lime_lab/control.py` | The fixed gain settles in 36.4 s at 0.05 m/s and in 8.7 s at 0.20 m/s. A pole-invariant schedule settles in 8.6 s to 8.7 s at each speed. |

![Horizon and stability](figures/obc_01_horizon_stability.png)
![Kalman and LQG](figures/obc_02_kalman_lqg.png)
![Gain schedule](figures/obc_03_gain_schedule.png)

---

## 14. Verification

| Check | Command | Result (on 2026-11-13 if the row gives no date) |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q fundamentals/closed_loop` | 46 passed, 3 skipped in 26 s (2026-11-28). The 3 skipped tests need python-control. On 2026-11-13: 21 passed. |
| Tests with python-control | `sbatch slurms/obc_check.sh` | Slurm 26013654 (2026-11-28): 49 passed. 10 of 13 OBC notebooks pass. |
| Figures | `pixi run --frozen -e pora python -m fundamentals.closed_loop.demo` | 6 PNG files in `figures/`. |
| SO-101 table | `pixi run --frozen -e pora python -m fundamentals.closed_loop.so101` | The table of section 9. |
