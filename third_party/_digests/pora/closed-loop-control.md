# Closed-Loop Control & Trajectory Tracking

Source: <https://porabook.com/book/closed-loop-control/>. Part I, Robot Motion Planning and Control, Chapter 3. Notebook folder: `third_party/pora-exercises/ch03/`.

## Core Idea

An open-loop control sequence depends only on time, so disturbances, model errors and noise break it. A closed-loop control law $`\boldsymbol{u}(t) = \pi(\boldsymbol{x}(t), t)`$ reads the current state and corrects the input.
An optimal closed-loop control law is expensive to compute, so the chapter uses the two-step design.
Step 1 computes a nominal trajectory $`(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}})`$ open-loop, and step 2 tracks it with feedback.
The mental model: control input = feedforward term + feedback term on the deviation from the nominal trajectory. PID, LQR tracking, iLQR and MPC are all instances of this model.

## Chapter Map

```mermaid
flowchart TD
    A[Closed-loop control law and two-step design] --> B[3.1 PID control]
    B --> C[3.1.2 Tracking for differentially flat systems]
    A --> D[3.2.1 LQR: Riccati equation]
    D --> E[LQR extensions: finite horizon, discrete, time-varying, affine]
    E --> F[3.2.2 LQR tracking on deviation variables]
    G[3.3.1 Dynamic programming and HJB] -.derives.-> D
    F --> H[3.3.2 Linearization, then LQR tracking]
    E --> I[3.3.3 iLQR and DDP]
    H --> I
    D --> J[3.4 MPC: receding horizon, constraints]
    J --> K[3.4.3 Delta-input MPC for tracking]
    J --> L[3.4.4 Receding horizon as a general principle]
    F --> L
```

| Section | What it establishes |
|---|---|
| 3.1 Classical Feedback Control | Four design goals: stability, tracking, disturbance rejection, robustness. |
| 3.1.1 Structure of PID Control | The PID law and the role of each term. PD control of a double integrator. |
| 3.1.2 PID for Tracking | Plain PID tracking is heuristic and fragile. Differential flatness gives a systematic linear tracking problem. |
| 3.2.1 The Linear Quadratic Regulator | The optimal linear feedback $`-K\boldsymbol{x}`$ from a Riccati equation. Five variants. |
| 3.2.2 Linear Tracking Problems | Deviation variables have the same linear dynamics. LQR on them gives the tracking law. |
| 3.3.1 DP and HJB | Global optimal policies exist in principle. The curse of dimensionality limits them. |
| 3.3.2 Linear Methods for Nonlinear Tracking | Jacobians along the nominal trajectory give a time-varying linear system for LQR. |
| 3.3.3 iLQR and DDP | One algorithm that gives the nominal trajectory and the tracking gains together. |
| 3.4 Model Predictive Control | Repeated finite-horizon optimization with explicit constraints. The controller applies only the first input. |
| 3.4.3 Delta Input Formulation | MPC that optimizes input increments, for tracking and nonzero operating points. |
| 3.4.4 Receding Horizon Principle | All practical optimal control re-optimizes with new state information. |

## Key Results

### Closed-loop control law and two-step design

A closed-loop law computes the input from the current state, so the robot can correct disturbances.
The two-step design adds a tracking law to a planned input.

```math
\boldsymbol{u}(t) = \textcolor{#3078db}{\pi}(\boldsymbol{x}(t), t), \qquad \pi : \textcolor{#7d6cc4}{\mathbb{R}^{n}} \times \mathbb{R} \rightarrow \textcolor{#7d6cc4}{\mathbb{R}^{m}}, \qquad \text{two-step design:}\quad \boldsymbol{u}(t) = \textcolor{#3078db}{\bar{\boldsymbol{u}}(t)} + \textcolor{#3078db}{\pi(\boldsymbol{x}(t), \bar{\boldsymbol{x}}(t), t)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi} &\quad \textcolor{#3078db}{\textbf{control law}\text{: maps state and time to an input}}
\\ \textcolor{#7d6cc4}{\mathbb{R}^{n}} &\quad \textcolor{#7d6cc4}{\textbf{state space}\text{: the state has }n\text{ numbers}}
\\ \textcolor{#7d6cc4}{\mathbb{R}^{m}} &\quad \textcolor{#7d6cc4}{\textbf{input space}\text{: the input has }m\text{ numbers}}
\\ \textcolor{#3078db}{\bar{\boldsymbol{u}}(t)} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: nominal input from step 1}}
\\ \textcolor{#3078db}{\pi(\boldsymbol{x}(t), \bar{\boldsymbol{x}}(t), t)} &\quad \textcolor{#3078db}{\textbf{feedback}\text{: corrects the deviation from the plan}}
\end{aligned}
```

Symbols: $`\boldsymbol{x}`$ state, $`\boldsymbol{u}`$ control input, $`\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}}`$ nominal trajectory, $`\pi`$ trajectory-tracking control law.
Use: the frame for all methods below. Exact model, exact state and no disturbance make open loop and closed loop equal.

### PID control

The PID law computes the control input from the tracking error.
The three gains weight the current error, its integral and its rate.

```math
u(t) = \textcolor{#c05192}{k_{p}} e(t) + \textcolor{#c05192}{k_{i}} \int_{0}^{t} e(\tau)\, d\tau + \textcolor{#c05192}{k_{d}} \frac{d}{dt} e(t), \qquad \textcolor{#bd601c}{e(t)} = \textcolor{#168874}{r(t)} - \textcolor{#168874}{y(t)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_{p}} &\quad \textcolor{#c05192}{\textbf{proportional gain}\text{: reacts to the current error}}
\\ \textcolor{#c05192}{k_{i}} &\quad \textcolor{#c05192}{\textbf{integral gain}\text{: removes the steady-state error}}
\\ \textcolor{#c05192}{k_{d}} &\quad \textcolor{#c05192}{\textbf{derivative gain}\text{: damps oscillations}}
\\ \textcolor{#bd601c}{e(t)} &\quad \textcolor{#bd601c}{\textbf{tracking error}\text{: gap between reference and output}}
\\ \textcolor{#168874}{r(t)} &\quad \textcolor{#168874}{\textbf{reference}\text{: the desired output}}
\\ \textcolor{#168874}{y(t)} &\quad \textcolor{#168874}{\textbf{measured output}\text{: what the sensor reads}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/14_pid_control.py`](../../../interactive_math/robotics/14_pid_control.py).

Symbols: $`r`$ reference, $`y`$ measured output, $`k_p, k_i, k_d`$ gains. P reacts to the current error. I removes the steady-state error. D damps oscillations.
Use: regulation with small implementation effort and small compute, for example on embedded systems.

PD control of the double integrator ($`u = -k_p e - k_d \dot{e}`$, $`e = x_1`$) gives the eigenvalues $`\lambda = -\frac{k_{d}}{2} \pm \frac{1}{2} \sqrt{k_{d}^{2} - 4 k_{p}}`$.
Stability needs $`k_p \gt0`$ and $`k_d \gt0`$. A large $`k_p`$ amplifies measurement noise and can cause oscillations.

```math
\lambda = \textcolor{#c05192}{-\frac{k_{d}}{2}} \pm \frac{1}{2} \textcolor{#c05192}{\sqrt{k_{d}^{2} - 4 k_{p}}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{-\tfrac{k_{d}}{2}} &\quad \textcolor{#c05192}{\textbf{center}\text{: mean of the two eigenvalues}}
\\ \textcolor{#c05192}{\sqrt{k_{d}^{2} - 4 k_{p}}} &\quad \textcolor{#c05192}{\textbf{spread}\text{: imaginary if }4 k_{p} > k_{d}^{2}\text{: the state oscillates}}
\end{aligned}
```

### Tracking for differentially flat systems

A flat system with flat output $`\boldsymbol{z}`$ becomes a set of integrator chains with virtual input $`\boldsymbol{w}`$:

```math
z_{i}^{\textcolor{#7d6cc4}{(r_{i}+1)}} = \textcolor{#3078db}{w_{i}}, \qquad \textcolor{#bd601c}{e_{i}} := z_{i} - \textcolor{#168874}{z_{d,i}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{(r_{i}+1)} &\quad \textcolor{#7d6cc4}{\textbf{chain length}\text{: integrators from }w_{i}\text{ to }z_{i}}
\\ \textcolor{#3078db}{w_{i}} &\quad \textcolor{#3078db}{\textbf{virtual input}\text{: drives the chain of output }i}
\\ \textcolor{#bd601c}{e_{i}} &\quad \textcolor{#bd601c}{\textbf{tracking error}\text{: flat output minus its reference}}
\\ \textcolor{#168874}{z_{d,i}} &\quad \textcolor{#168874}{\textbf{reference}\text{: desired flat output }i}
\end{aligned}
```

The tracking law feeds back the error and its derivatives.
The error then follows a linear equation with the gains as coefficients.

```math
w_{i} = \textcolor{#3078db}{w_{d,i}} - \sum_{j=0}^{r_{i}} \textcolor{#c05192}{k_{i,j}}\, \textcolor{#bd601c}{e_{i}^{(j)}} \quad\Longrightarrow\quad e_{i}^{(r_{i}+1)} + \sum_{j=0}^{r_{i}} k_{i,j}\, e_{i}^{(j)} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{w_{d,i}} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: virtual input that the reference needs}}
\\ \textcolor{#c05192}{k_{i,j}} &\quad \textcolor{#c05192}{\textbf{gains}\text{: one for each error derivative}}
\\ \textcolor{#bd601c}{e_{i}^{(j)}} &\quad \textcolor{#bd601c}{\textbf{error derivatives}\text{: orders 0 to }r_{i}}
\end{aligned}
```

Symbols: $`z_{d,i}`$ reference flat output, $`w_{d,i} = z_{d,i}^{(r_i+1)}`$, gains $`k_{i,j} \gt0`$. Use: nonlinear tracking reduces to decoupled linear tracking problems, one for each flat output.

Extended unicycle (state $`[x, y, v, \theta]`$, input $`[a, \omega]`$, flat output $`(x, y)`$):

```math
\begin{bmatrix} \ddot{x} \\ \ddot{y} \end{bmatrix} = \underbrace{\begin{bmatrix} \cos\theta & -v\sin\theta \\ \sin\theta & v\cos\theta \end{bmatrix}}_{\textcolor{#7d6cc4}{J(\theta, v)}} \begin{bmatrix} a \\ \omega \end{bmatrix} =: \begin{bmatrix} \textcolor{#3078db}{w_{1}} \\ \textcolor{#3078db}{w_{2}} \end{bmatrix}, \qquad \begin{bmatrix} a \\ \omega \end{bmatrix} = \textcolor{#7d6cc4}{J^{-1}(\theta, v)} \begin{bmatrix} w_{1} \\ w_{2} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{J(\theta, v)} &\quad \textcolor{#7d6cc4}{\textbf{input map}\text{: real inputs to flat accelerations}}
\\ \textcolor{#3078db}{w_{1}} &\quad \textcolor{#3078db}{\textbf{virtual input}\text{: commanded acceleration of }x}
\\ \textcolor{#3078db}{w_{2}} &\quad \textcolor{#3078db}{\textbf{virtual input}\text{: commanded acceleration of }y}
\\ \textcolor{#7d6cc4}{J^{-1}(\theta, v)} &\quad \textcolor{#7d6cc4}{\textbf{inverse map}\text{: exists only for }v \ne 0}
\end{aligned}
```

A PD law on each flat output sets the virtual inputs.
The law for $`w_{2}`$ has the same parts as the law for $`w_{1}`$.

```math
w_{1} = \textcolor{#3078db}{\ddot{x}_{d}} + \textcolor{#c05192}{k_{px}}\textcolor{#bd601c}{(x_{d} - x)} + \textcolor{#c05192}{k_{dx}}\textcolor{#bd601c}{(\dot{x}_{d} - \dot{x})}, \qquad w_{2} = \ddot{y}_{d} + k_{py}(y_{d} - y) + k_{dy}(\dot{y}_{d} - \dot{y})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\ddot{x}_{d}} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: acceleration of the reference}}
\\ \textcolor{#c05192}{k_{px}} &\quad \textcolor{#c05192}{\textbf{position gain}\text{: pulls }x\text{ toward }x_{d}}
\\ \textcolor{#bd601c}{(x_{d} - x)} &\quad \textcolor{#bd601c}{\textbf{position error}\text{: reference minus actual position}}
\\ \textcolor{#c05192}{k_{dx}} &\quad \textcolor{#c05192}{\textbf{velocity gain}\text{: damps the approach}}
\\ \textcolor{#bd601c}{(\dot{x}_{d} - \dot{x})} &\quad \textcolor{#bd601c}{\textbf{velocity error}\text{: reference minus actual velocity}}
\end{aligned}
```

The tracking error converges exponentially to zero. $`J`$ must be invertible.

### LQR, infinite horizon, continuous time

LQR computes the input that drives a linear system to the origin at the lowest cost.
The cost trades state error against input effort.

```math
\min_{\boldsymbol{u}} \int_{0}^{\infty} \boldsymbol{x}(t)^{\top} \textcolor{#c05192}{Q} \boldsymbol{x}(t) + \boldsymbol{u}(t)^{\top} \textcolor{#c05192}{R} \boldsymbol{u}(t)\, dt \quad \text{subject to} \quad \dot{\boldsymbol{x}}(t) = \textcolor{#7d6cc4}{A} \boldsymbol{x}(t) + \textcolor{#7d6cc4}{B} \boldsymbol{u}(t)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: penalizes distance from the origin}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: penalizes control effort}}
\\ \textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{system matrix}\text{: how the state changes without input}}
\\ \textcolor{#7d6cc4}{B} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: how the input moves the state}}
\end{aligned}
```

The optimal input is a linear feedback of the state.
The gain comes from the solution of the algebraic Riccati equation.

```math
\boldsymbol{u}(t) = -\textcolor{#c05192}{K} \boldsymbol{x}(t), \qquad K = \textcolor{#c05192}{R^{-1}} B^{\top} \textcolor{#3078db}{P}, \qquad A^{\top} P + P A - P B R^{-1} B^{\top} P + Q = 0
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: maps the state to the input}}
\\ \textcolor{#c05192}{R^{-1}} &\quad \textcolor{#c05192}{\textbf{inverse input weight}\text{: cheap input gives a large gain}}
\\ \textcolor{#3078db}{P} &\quad \textcolor{#3078db}{\textbf{cost-to-go matrix}\text{: optimal cost from }\boldsymbol{x}\text{ is }\boldsymbol{x}^{\top} P \boldsymbol{x}}
\end{aligned}
```

Symbols: $`Q = Q^{\top} \succeq 0`$ state cost, $`R = R^{\top} \succ 0`$ input cost, $`P \succeq 0`$ solution of the algebraic Riccati equation.
Conditions: $`(A, B)`$ stabilizable and $`(Q, A)`$ detectable. Result: $`\dot{\boldsymbol{x}} = (A - BK)\boldsymbol{x}`$ is asymptotically stable.
Use: regulate a linear system to the origin. Diagonal $`Q`$ and $`R`$ weight each state and each input.
Finite horizon $`[0, t_f]`$ with terminal cost $`\boldsymbol{x}(t_f)^{\top} Q_f \boldsymbol{x}(t_f)`$:

```math
\textcolor{#c05192}{K^{*}(t)} = R^{-1} B^{\top} \textcolor{#3078db}{P(t)}, \qquad \dot{P}(t) = -A^{\top} P(t) - P(t) A + P(t) B R^{-1} B^{\top} P(t) - Q, \qquad P(\textcolor{#7d6cc4}{t_{f}}) = \textcolor{#c05192}{Q_{f}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K^{*}(t)} &\quad \textcolor{#c05192}{\textbf{optimal gain}\text{: changes with time}}
\\ \textcolor{#3078db}{P(t)} &\quad \textcolor{#3078db}{\textbf{cost-to-go matrix}\text{: solved backward from }t_{f}}
\\ \textcolor{#7d6cc4}{t_{f}} &\quad \textcolor{#7d6cc4}{\textbf{final time}\text{: end of the horizon}}
\\ \textcolor{#c05192}{Q_{f}} &\quad \textcolor{#c05192}{\textbf{terminal weight}\text{: start value of the backward run}}
\end{aligned}
```

The gain is time-varying. For a long horizon, $`P(t)`$ converges to $`P`$. Use the constant gain then.

### LQR, discrete time

Finite horizon, for $`\boldsymbol{x}_{t+1} = A\boldsymbol{x}_t + B\boldsymbol{u}_t`$, backward from $`P_N = Q_f`$:

```math
\textcolor{#3078db}{P_{t}} = \textcolor{#c05192}{Q} + A^{\top} \textcolor{#3078db}{P_{t+1}} A - A^{\top} P_{t+1} B (\textcolor{#c05192}{R} + B^{\top} P_{t+1} B)^{-1} B^{\top} P_{t+1} A
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P_{t}} &\quad \textcolor{#3078db}{\textbf{cost-to-go matrix}\text{: optimal cost from step }t\text{ is }\boldsymbol{x}_{t}^{\top} P_{t} \boldsymbol{x}_{t}}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: cost of the state at step }t}
\\ \textcolor{#3078db}{P_{t+1}} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: the same matrix one step later}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: cost of the input at step }t}
\end{aligned}
```

Each step gets its own gain from the next cost-to-go matrix.

```math
\textcolor{#c05192}{K_{t}} = (R + B^{\top} \textcolor{#3078db}{P_{t+1}} B)^{-1} B^{\top} P_{t+1} A, \qquad \textcolor{#3078db}{\boldsymbol{u}_{t}} = -K_{t} \boldsymbol{x}_{t}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K_{t}} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: one matrix for each step}}
\\ \textcolor{#3078db}{P_{t+1}} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: the same matrix one step later}}
\\ \textcolor{#3078db}{\boldsymbol{u}_{t}} &\quad \textcolor{#3078db}{\textbf{control input}\text{: linear in the state}}
\end{aligned}
```

Infinite horizon (discrete-time algebraic Riccati equation, DARE):

```math
\textcolor{#3078db}{P} = \textcolor{#c05192}{Q} + A^{\top} P A - A^{\top} P B (\textcolor{#c05192}{R} + B^{\top} P B)^{-1} B^{\top} P A, \qquad \textcolor{#c05192}{K} = (R + B^{\top} P B)^{-1} B^{\top} P A
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P} &\quad \textcolor{#3078db}{\textbf{cost-to-go matrix}\text{: a fixed point of the recursion}}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: penalizes large states}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: penalizes large inputs}}
\\ \textcolor{#c05192}{K} &\quad \textcolor{#c05192}{\textbf{constant gain}\text{: the same at every step}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/15_lqr.py`](../../../interactive_math/robotics/15_lqr.py).

Use: any sampled controller. The recursion is dynamic programming on a quadratic cost-to-go.

### LQR, time-varying with cross term

Cost: $`\tfrac{1}{2}\boldsymbol{x}_N^{\top} Q_f \boldsymbol{x}_N + \sum_{t=0}^{N-1} \left( \tfrac{1}{2}\boldsymbol{x}_t^{\top} Q_t \boldsymbol{x}_t + \tfrac{1}{2}\boldsymbol{u}_t^{\top} R_t \boldsymbol{u}_t + \boldsymbol{x}_t^{\top} S_t \boldsymbol{u}_t \right)`$, dynamics $`\boldsymbol{x}_{t+1} = A_t \boldsymbol{x}_t + B_t \boldsymbol{u}_t`$.

The gain changes at each step and contains the cross weight.

```math
\textcolor{#c05192}{K_{t}} = (\textcolor{#c05192}{R_{t}} + B_{t}^{\top} \textcolor{#3078db}{P_{t+1}} B_{t})^{-1} (B_{t}^{\top} P_{t+1} A_{t} + \textcolor{#c05192}{S_{t}^{\top}})
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K_{t}} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: one matrix for each step}}
\\ \textcolor{#c05192}{R_{t}} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: can change at each step}}
\\ \textcolor{#3078db}{P_{t+1}} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: from the recursion below}}
\\ \textcolor{#c05192}{S_{t}^{\top}} &\quad \textcolor{#c05192}{\textbf{cross weight}\text{: input cost that depends on the state}}
\end{aligned}
```

The backward recursion for the cost-to-go matrix gets the same cross term.

```math
\textcolor{#3078db}{P_{t}} = \textcolor{#c05192}{Q_{t}} + A_{t}^{\top} \textcolor{#3078db}{P_{t+1}} A_{t} - (A_{t}^{\top} P_{t+1} B_{t} + \textcolor{#c05192}{S_{t}}) (R_{t} + B_{t}^{\top} P_{t+1} B_{t})^{-1} (B_{t}^{\top} P_{t+1} A_{t} + S_{t}^{\top})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P_{t}} &\quad \textcolor{#3078db}{\textbf{cost-to-go matrix}\text{: at step }t}
\\ \textcolor{#c05192}{Q_{t}} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: can change at each step}}
\\ \textcolor{#3078db}{P_{t+1}} &\quad \textcolor{#3078db}{\textbf{next cost-to-go}\text{: the same matrix one step later}}
\\ \textcolor{#c05192}{S_{t}} &\quad \textcolor{#c05192}{\textbf{cross weight}\text{: couples state and input in the cost}}
\end{aligned}
```

Use: nonstationary dynamics, or an input cost that depends on the state.

### LQR, affine dynamics with linear cost terms

Dynamics $`\boldsymbol{x}_{t+1} = A_t \boldsymbol{x}_t + B_t \boldsymbol{u}_t + \boldsymbol{c}_t`$. Cost $`J = h(\boldsymbol{x}_N) + \sum_{t=0}^{N-1} g(\boldsymbol{x}_t, \boldsymbol{u}_t)`$ with:

```math
h(\boldsymbol{x}_{N}) = \tfrac{1}{2} \boldsymbol{x}_{N}^{\top} \textcolor{#c05192}{Q_{f}} \boldsymbol{x}_{N} + \textcolor{#c05192}{\boldsymbol{q}_{f}}^{\top} \boldsymbol{x}_{N} + \alpha_{f}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{Q_{f}} &\quad \textcolor{#c05192}{\textbf{terminal weight}\text{: quadratic cost of the final state}}
\\ \textcolor{#c05192}{\boldsymbol{q}_{f}} &\quad \textcolor{#c05192}{\textbf{linear weight}\text{: slope of the cost at the origin}}
\end{aligned}
```

The stage cost of each step has quadratic, cross, linear and constant terms.

```math
g(\boldsymbol{x}_{t}, \boldsymbol{u}_{t}) = \tfrac{1}{2} \boldsymbol{x}_{t}^{\top} \textcolor{#c05192}{Q_{t}} \boldsymbol{x}_{t} + \tfrac{1}{2} \boldsymbol{u}_{t}^{\top} \textcolor{#c05192}{R_{t}} \boldsymbol{u}_{t} + \boldsymbol{x}_{t}^{\top} \textcolor{#c05192}{S_{t}} \boldsymbol{u}_{t} + \textcolor{#c05192}{\boldsymbol{q}_{t}}^{\top} \boldsymbol{x}_{t} + \textcolor{#c05192}{\boldsymbol{r}_{t}}^{\top} \boldsymbol{u}_{t} + \alpha_{t}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{Q_{t}} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: quadratic cost of the state}}
\\ \textcolor{#c05192}{R_{t}} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: quadratic cost of the input}}
\\ \textcolor{#c05192}{S_{t}} &\quad \textcolor{#c05192}{\textbf{cross weight}\text{: couples state and input in the cost}}
\\ \textcolor{#c05192}{\boldsymbol{q}_{t}} &\quad \textcolor{#c05192}{\textbf{linear state weight}\text{: slope in }\boldsymbol{x}_{t}\text{ at the origin}}
\\ \textcolor{#c05192}{\boldsymbol{r}_{t}} &\quad \textcolor{#c05192}{\textbf{linear input weight}\text{: slope in }\boldsymbol{u}_{t}\text{ at the origin}}
\end{aligned}
```

The cost of step t plus the next cost-to-go is a quadratic in state and input.
Intermediate quantities:

```math
\begin{aligned}
\eta_{t} &:= \alpha_{t} + \beta_{t+1} + p_{t+1}^{\top} \textcolor{#7d6cc4}{\boldsymbol{c}_{t}} + \tfrac{1}{2} \boldsymbol{c}_{t}^{\top} P_{t+1} \boldsymbol{c}_{t},
\\ \textcolor{#3078db}{h_{x,t}} &:= \boldsymbol{q}_{t} + A_{t}^{\top} (p_{t+1} + P_{t+1} \boldsymbol{c}_{t}), \qquad \textcolor{#3078db}{h_{u,t}} := \boldsymbol{r}_{t} + B_{t}^{\top} (p_{t+1} + P_{t+1} \boldsymbol{c}_{t}),
\\ \textcolor{#3078db}{H_{xx,t}} &:= Q_{t} + A_{t}^{\top} P_{t+1} A_{t}, \quad \textcolor{#3078db}{H_{xu,t}} := S_{t} + A_{t}^{\top} P_{t+1} B_{t}, \quad \textcolor{#3078db}{H_{uu,t}} := R_{t} + B_{t}^{\top} P_{t+1} B_{t}.
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\boldsymbol{c}_{t}} &\quad \textcolor{#7d6cc4}{\textbf{offset}\text{: shifts the next state by a fixed amount}}
\\ \textcolor{#3078db}{h_{x,t}} &\quad \textcolor{#3078db}{\textbf{state slope}\text{: linear term in the state}}
\\ \textcolor{#3078db}{h_{u,t}} &\quad \textcolor{#3078db}{\textbf{input slope}\text{: linear term in the input}}
\\ \textcolor{#3078db}{H_{xx,t}} &\quad \textcolor{#3078db}{\textbf{state curvature}\text{: quadratic term in the state}}
\\ \textcolor{#3078db}{H_{xu,t}} &\quad \textcolor{#3078db}{\textbf{cross curvature}\text{: couples state and input}}
\\ \textcolor{#3078db}{H_{uu,t}} &\quad \textcolor{#3078db}{\textbf{input curvature}\text{: quadratic term in the input}}
\end{aligned}
```

Control law and backward recursion, from $`P_N = Q_f`$, $`p_N = \boldsymbol{q}_f`$, $`\beta_N = \alpha_f`$:

```math
\boldsymbol{u}_{t} = -\textcolor{#c05192}{K_{t}} \boldsymbol{x}_{t} - \textcolor{#3078db}{k_{t}}, \qquad K_{t}^{*} := \textcolor{#3078db}{H_{uu,t}^{-1}} H_{xu,t}^{\top}, \qquad k_{t} := H_{uu,t}^{-1} h_{u,t}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{K_{t}} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: the part that reacts to }\boldsymbol{x}_{t}}
\\ \textcolor{#3078db}{k_{t}} &\quad \textcolor{#3078db}{\textbf{feedforward term}\text{: the part that ignores }\boldsymbol{x}_{t}}
\\ \textcolor{#3078db}{H_{uu,t}^{-1}} &\quad \textcolor{#3078db}{\textbf{inverse input curvature}\text{: high curvature gives a small input}}
\end{aligned}
```

The optimal input then gives the cost-to-go of step t.

```math
\textcolor{#3078db}{P_{t}} := H_{xx,t} - H_{xu,t} K_{t}^{*}, \qquad \textcolor{#3078db}{p_{t}} := h_{x,t} - H_{xu,t} k_{t}, \qquad \textcolor{#3078db}{\beta_{t}} := \eta_{t} - \tfrac{1}{2} h_{u,t}^{\top} k_{t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P_{t}} &\quad \textcolor{#3078db}{\textbf{cost-to-go matrix}\text{: quadratic part at step }t}
\\ \textcolor{#3078db}{p_{t}} &\quad \textcolor{#3078db}{\textbf{cost-to-go slope}\text{: linear part at step }t}
\\ \textcolor{#3078db}{\beta_{t}} &\quad \textcolor{#3078db}{\textbf{cost-to-go constant}\text{: constant part at step }t}
\end{aligned}
```

Use: the inner solver of iLQR. Linearization and quadratic cost expansion produce exactly this problem.

### LQR tracking

Deviation variables $`\delta\boldsymbol{x}(t) = \boldsymbol{x}(t) - \bar{\boldsymbol{x}}(t)`$ and $`\delta\boldsymbol{u}(t) = \boldsymbol{u}(t) - \bar{\boldsymbol{u}}(t)`$ obey $`\delta\dot{\boldsymbol{x}} = A\,\delta\boldsymbol{x} + B\,\delta\boldsymbol{u}`$.

```math
\textcolor{#bd601c}{\delta\boldsymbol{x}(t)} = \boldsymbol{x}(t) - \bar{\boldsymbol{x}}(t), \qquad \textcolor{#3078db}{\delta\boldsymbol{u}(t)} = \boldsymbol{u}(t) - \bar{\boldsymbol{u}}(t), \qquad \delta\dot{\boldsymbol{x}} = \textcolor{#7d6cc4}{A}\,\delta\boldsymbol{x} + \textcolor{#7d6cc4}{B}\,\delta\boldsymbol{u}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\delta\boldsymbol{x}(t)} &\quad \textcolor{#bd601c}{\textbf{state deviation}\text{: difference from the nominal state}}
\\ \textcolor{#3078db}{\delta\boldsymbol{u}(t)} &\quad \textcolor{#3078db}{\textbf{input deviation}\text{: correction to the nominal input}}
\\ \textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{system matrix}\text{: the same as in the original system}}
\\ \textcolor{#7d6cc4}{B} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: the same as in the original system}}
\end{aligned}
```

Finite-horizon LQR on them gives:

```math
\boldsymbol{u}(t) = \textcolor{#3078db}{\bar{\boldsymbol{u}}(t)} - \textcolor{#c05192}{K(t)} \left( \textcolor{#bd601c}{\boldsymbol{x}(t) - \bar{\boldsymbol{x}}(t)} \right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{u}}(t)} &\quad \textcolor{#3078db}{\textbf{feedforward}\text{: nominal input of the plan}}
\\ \textcolor{#c05192}{K(t)} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: from the finite-horizon Riccati equation}}
\\ \textcolor{#bd601c}{\boldsymbol{x}(t) - \bar{\boldsymbol{x}}(t)} &\quad \textcolor{#bd601c}{\textbf{state deviation}\text{: actual minus nominal state}}
\end{aligned}
```

Use: follow a nominal trajectory that satisfies the dynamics. $`\bar{\boldsymbol{u}}`$ is the feedforward term. $`-K(t)\,\delta\boldsymbol{x}`$ is the feedback term.

### Linearization along a nominal trajectory

For $`\dot{\boldsymbol{x}} = f(\boldsymbol{x}, \boldsymbol{u})`$ and small deviations:

```math
\delta\dot{\boldsymbol{x}}(t) \approx \textcolor{#7d6cc4}{A(t)}\, \textcolor{#bd601c}{\delta\boldsymbol{x}(t)} + \textcolor{#7d6cc4}{B(t)}\, \textcolor{#3078db}{\delta\boldsymbol{u}(t)}, \qquad A(t) := \frac{\partial f}{\partial \boldsymbol{x}}(\bar{\boldsymbol{x}}(t), \bar{\boldsymbol{u}}(t)), \quad B(t) := \frac{\partial f}{\partial \boldsymbol{u}}(\bar{\boldsymbol{x}}(t), \bar{\boldsymbol{u}}(t))
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A(t)} &\quad \textcolor{#7d6cc4}{\textbf{state Jacobian}\text{: changes along the trajectory}}
\\ \textcolor{#bd601c}{\delta\boldsymbol{x}(t)} &\quad \textcolor{#bd601c}{\textbf{state deviation}\text{: must stay small for this model}}
\\ \textcolor{#7d6cc4}{B(t)} &\quad \textcolor{#7d6cc4}{\textbf{input Jacobian}\text{: changes along the trajectory}}
\\ \textcolor{#3078db}{\delta\boldsymbol{u}(t)} &\quad \textcolor{#3078db}{\textbf{input deviation}\text{: must stay small for this model}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/03_derivatives_jacobians.py`](../../../interactive_math/foundations/03_derivatives_jacobians.py).

Use: apply LQR tracking to a nonlinear system. The same tracking law as above results. An equilibrium satisfies $`f(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}}) = 0`$. Linearization there gives constant $`A`$ and $`B`$.
Example: the inverted pendulum $`m l^{2} \ddot{\theta} = m g l \sin(\theta) + u`$ at the upright equilibrium gives these matrices for the state $`(\theta, \dot{\theta})`$:

```math
A = \begin{bmatrix} 0 & 1 \\ \textcolor{#7d6cc4}{\frac{g}{l}} & 0 \end{bmatrix}, \qquad B = \begin{bmatrix} 0 \\ \textcolor{#7d6cc4}{\frac{1}{m l^{2}}} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{g}{l}} &\quad \textcolor{#7d6cc4}{\textbf{gravity term}\text{: tips the pendulum away from upright}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{m l^{2}}} &\quad \textcolor{#7d6cc4}{\textbf{inverse inertia}\text{: angular acceleration per unit torque}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/17_pendulum_dynamics.py`](../../../interactive_math/robotics/17_pendulum_dynamics.py).

One eigenvalue has a positive real part. PD control or LQR stabilizes it. `jax.jacobian` computes $`A`$ and $`B`$.

### Iterative LQR (iLQR)

Problem: $`\min_{\boldsymbol{u}}\; h(\boldsymbol{x}_N) + \sum_{t=0}^{N-1} g(\boldsymbol{x}_t, \boldsymbol{u}_t)`$ subject to $`\boldsymbol{x}_{t+1} = f(\boldsymbol{x}_t, \boldsymbol{u}_t)`$.

1. Start from a feasible nominal trajectory $`(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}})`$.
2. Backward pass: linearize the dynamics around it. This gives $`A_t`$, $`B_t`$ and $`\boldsymbol{c}_t = 0`$.
3. Backward pass: quadratize the cost around it. This gives $`Q_t, R_t, S_t, \boldsymbol{q}_t, \boldsymbol{r}_t, \alpha_t`$ and the terminal terms.
4. Backward pass: solve the affine LQR problem. The result is $`\delta\boldsymbol{u}_t^{*} = -K_t\, \delta\boldsymbol{x}_t - k_t`$.
5. Forward pass: roll out the nonlinear system from $`\boldsymbol{x}_0`$ with the law below.
6. Set $`(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}}) = (\boldsymbol{x}, \boldsymbol{u})`$.
7. Repeat steps 2 to 6 until the cost or the control sequence stops changing.

The forward pass in step 5 applies this law.

```math
\boldsymbol{u}_{t} = \textcolor{#3078db}{\bar{\boldsymbol{u}}_{t}} - \textcolor{#3078db}{k_{t}} - \textcolor{#c05192}{K_{t}} (\textcolor{#bd601c}{\boldsymbol{x}_{t} - \bar{\boldsymbol{x}}_{t}})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar{\boldsymbol{u}}_{t}} &\quad \textcolor{#3078db}{\textbf{nominal input}\text{: from the last iteration}}
\\ \textcolor{#3078db}{k_{t}} &\quad \textcolor{#3078db}{\textbf{feedforward term}\text{: improves the nominal input}}
\\ \textcolor{#c05192}{K_{t}} &\quad \textcolor{#c05192}{\textbf{feedback gain}\text{: corrects the state deviation}}
\\ \textcolor{#bd601c}{\boldsymbol{x}_{t} - \bar{\boldsymbol{x}}_{t}} &\quad \textcolor{#bd601c}{\textbf{state deviation}\text{: new state minus nominal state}}
\end{aligned}
```

Use: nonlinear dynamics, non-quadratic cost, no hard constraints. The output is a trajectory and its tracking gains.
Practical rules: give a good initial trajectory. Regularize $`H_{xx,t} + \mu I`$ and $`H_{uu,t} + \mu I`$ with $`\mu \gt0`$.
Set a termination rule. Do a line search in the forward pass.

### Differential dynamic programming (DDP)

DDP expands the dynamics to second order also. It adds curvature terms to the backward pass:

```math
\begin{aligned}
H_{xx,t} &:= Q_{t} + A_{t}^{\top} P_{t+1} A_{t} + \sum_{i=1}^{n} \textcolor{#3078db}{p_{t+1,i}} \textcolor{#7d6cc4}{\nabla_{xx}^{2} f_{i}}(\bar{\boldsymbol{x}}_{t}, \bar{\boldsymbol{u}}_{t}),
\\ H_{uu,t} &:= R_{t} + B_{t}^{\top} P_{t+1} B_{t} + \sum_{i=1}^{n} p_{t+1,i} \textcolor{#7d6cc4}{\nabla_{uu}^{2} f_{i}}(\bar{\boldsymbol{x}}_{t}, \bar{\boldsymbol{u}}_{t}),
\\ H_{xu,t} &:= S_{t} + A_{t}^{\top} P_{t+1} B_{t} + \sum_{i=1}^{n} p_{t+1,i} \textcolor{#7d6cc4}{\nabla_{xu}^{2} f_{i}}(\bar{\boldsymbol{x}}_{t}, \bar{\boldsymbol{u}}_{t}).
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{p_{t+1,i}} &\quad \textcolor{#3078db}{\textbf{next cost-to-go slope}\text{: entry }i\text{ of }p_{t+1}}
\\ \textcolor{#7d6cc4}{\nabla_{xx}^{2} f_{i}} &\quad \textcolor{#7d6cc4}{\textbf{state curvature of }f_{i}\text{: missing in iLQR}}
\\ \textcolor{#7d6cc4}{\nabla_{uu}^{2} f_{i}} &\quad \textcolor{#7d6cc4}{\textbf{input curvature of }f_{i}\text{: missing in iLQR}}
\\ \textcolor{#7d6cc4}{\nabla_{xu}^{2} f_{i}} &\quad \textcolor{#7d6cc4}{\textbf{mixed curvature of }f_{i}\text{: missing in iLQR}}
\end{aligned}
```

Use: strongly nonlinear systems. Convergence is often better. Each iteration costs more than an iLQR iteration.

### Model predictive control (MPC)

System $`\boldsymbol{x}_{t+1} = A\boldsymbol{x}_t + B\boldsymbol{u}_t`$ with $`\boldsymbol{x}_t \in \mathcal{X}`$, $`\boldsymbol{u}_t \in \mathcal{U}`$ (convex polyhedral sets). At each time step solve:

```math
\begin{aligned}
\textcolor{#3078db}{J_{0}^{*}(\boldsymbol{x}_{t})} = \min_{\textcolor{#3078db}{\mathcal{U}_{0}}}\;\; & h(\boldsymbol{x}_{N}) + \sum_{k=0}^{\textcolor{#7d6cc4}{N}-1} g(\boldsymbol{x}_{k}, \boldsymbol{u}_{k})
\\ \text{subject to}\;\; & \boldsymbol{x}_{k+1} = A \boldsymbol{x}_{k} + B \boldsymbol{u}_{k}, \quad k = 0, \ldots, N-1,
\\ & \boldsymbol{x}_{k} \in \textcolor{#7d6cc4}{\mathcal{X}}, \quad \boldsymbol{u}_{k} \in \textcolor{#7d6cc4}{\mathcal{U}}, \quad k = 0, \ldots, N-1,
\\ & \boldsymbol{x}_{N} \in \textcolor{#7d6cc4}{\mathcal{X}_{f}}, \quad \boldsymbol{x}_{0} = \boldsymbol{x}_{t}.
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J_{0}^{*}(\boldsymbol{x}_{t})} &\quad \textcolor{#3078db}{\textbf{optimal cost}\text{: best cost from the current state}}
\\ \textcolor{#3078db}{\mathcal{U}_{0}} &\quad \textcolor{#3078db}{\textbf{input sequence}\text{: the inputs }\boldsymbol{u}_{0}, \ldots, \boldsymbol{u}_{N-1}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: number of predicted steps}}
\\ \textcolor{#7d6cc4}{\mathcal{X}} &\quad \textcolor{#7d6cc4}{\textbf{state set}\text{: allowed states}}
\\ \textcolor{#7d6cc4}{\mathcal{U}} &\quad \textcolor{#7d6cc4}{\textbf{input set}\text{: allowed inputs}}
\\ \textcolor{#7d6cc4}{\mathcal{X}_{f}} &\quad \textcolor{#7d6cc4}{\textbf{terminal set}\text{: region where the final state must end}}
\end{aligned}
```

The controller applies only the first optimal input.
This gives a feedback law and a closed-loop system.

```math
\boldsymbol{u}_{t} = \textcolor{#3078db}{\boldsymbol{u}_{t|t}^{*}(\boldsymbol{x}_{t})}, \qquad \boldsymbol{x}_{t+1} = A \boldsymbol{x}_{t} + B \textcolor{#3078db}{\pi_{t}(\boldsymbol{x}_{t})} = \textcolor{#7d6cc4}{f_{\mathrm{cl}}}(\boldsymbol{x}_{t})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{u}_{t|t}^{*}(\boldsymbol{x}_{t})} &\quad \textcolor{#3078db}{\textbf{first optimal input}\text{: for time }t\text{, planned at }t}
\\ \textcolor{#3078db}{\pi_{t}(\boldsymbol{x}_{t})} &\quad \textcolor{#3078db}{\textbf{MPC law}\text{: solve, then apply the first input}}
\\ \textcolor{#7d6cc4}{f_{\mathrm{cl}}} &\quad \textcolor{#7d6cc4}{\textbf{closed-loop dynamics}\text{: plant and MPC law together}}
\end{aligned}
```

The usual stage and terminal costs are quadratic.

```math
h(\boldsymbol{x}_{N}) = \boldsymbol{x}_{N}^{\top} \textcolor{#c05192}{Q_{f}} \boldsymbol{x}_{N}, \qquad g(\boldsymbol{x}_{k}, \boldsymbol{u}_{k}) = \boldsymbol{x}_{k}^{\top} \textcolor{#c05192}{Q} \boldsymbol{x}_{k} + \boldsymbol{u}_{k}^{\top} \textcolor{#c05192}{R} \boldsymbol{u}_{k}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{Q_{f}} &\quad \textcolor{#c05192}{\textbf{terminal weight}\text{: stands for the cost after the horizon}}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state weight}\text{: penalizes large states}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weight}\text{: penalizes large inputs}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/16_mpc.py`](../../../interactive_math/robotics/16_mpc.py).

Symbols: $`N`$ horizon, $`\mathcal{X}_f`$ terminal set, $`h`$ terminal cost, $`g`$ stage cost. $`\boldsymbol{u}_{t+k\vert t}`$ is the input for time $`t+k`$, predicted at time $`t`$.

1. Measure the state $`\boldsymbol{x}_t`$.
2. Solve the finite-horizon problem from $`\boldsymbol{x}_t`$.
3. Apply only the first input $`\boldsymbol{u}_{t\vert t}^{*}`$.
4. Discard the other inputs.
5. Repeat at time $`t+1`$.

Use: a controller that must obey state and input constraints. Quadratic costs with polyhedral constraints give a convex problem. Design rule: the terminal cost stands for the infinite-horizon tail. The terminal set keeps the state in a well-understood region.
These two parts give persistent feasibility and closed-loop stability. The full theory is in Borrelli et al. (2017). 
### Delta input MPC for tracking

This MPC optimizes the input changes instead of the inputs.
The output is the quantity to track.

```math
\boldsymbol{x}_{t+1} = A \boldsymbol{x}_{t} + B \boldsymbol{u}_{t}, \qquad \boldsymbol{u}_{t} = \textcolor{#3078db}{\boldsymbol{u}_{t-1}} + \textcolor{#3078db}{\delta\boldsymbol{u}_{t}}, \qquad \textcolor{#168874}{\boldsymbol{y}_{t}} = \textcolor{#7d6cc4}{C} \boldsymbol{x}_{t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{u}_{t-1}} &\quad \textcolor{#3078db}{\textbf{last input}\text{: applied one step before}}
\\ \textcolor{#3078db}{\delta\boldsymbol{u}_{t}} &\quad \textcolor{#3078db}{\textbf{input change}\text{: the new decision variable}}
\\ \textcolor{#168874}{\boldsymbol{y}_{t}} &\quad \textcolor{#168874}{\textbf{output}\text{: the quantity to track}}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{output matrix}\text{: maps the state to the output}}
\end{aligned}
```

The decision variables are now the input changes.

```math
\textcolor{#3078db}{J_{0}^{*}(\boldsymbol{x}_{t})} = \min_{\textcolor{#3078db}{\delta\boldsymbol{u}_{0}, \ldots, \delta\boldsymbol{u}_{N-1}}}\; \sum_{k=0}^{N-1} y_{k}^{\top} Q \bar{x}_{k} + \delta u_{k}^{\top} \textcolor{#c05192}{R}\, \delta u_{k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{J_{0}^{*}(\boldsymbol{x}_{t})} &\quad \textcolor{#3078db}{\textbf{optimal cost}\text{: best cost from the current state}}
\\ \textcolor{#3078db}{\delta\boldsymbol{u}_{0}, \ldots, \delta\boldsymbol{u}_{N-1}} &\quad \textcolor{#3078db}{\textbf{input changes}\text{: the decision variables}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{change weight}\text{: penalizes jumps in the input}}
\end{aligned}
```

The constraints are the MPC constraints, plus $`y_k = C\boldsymbol{x}_k`$, $`\boldsymbol{u}_k = \boldsymbol{u}_{k-1} + \delta\boldsymbol{u}_k`$ and $`\boldsymbol{u}_{-1} = \boldsymbol{u}(t-1)`$.
This digest copies the cost as the chapter prints it. Judgment: the first term reads like a typo for an output tracking error.
Use: tracking and regulation around nonzero operating points. At steady state the input is constant and $`\delta\boldsymbol{u}_t = 0`$.
Receding horizon principle (3.4.4): virtually all implementations of optimal control re-optimize with new state information.
MPC and trajectory tracking differ mainly in how often and how much they re-optimize.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Open-loop sequence | Exact model, exact state, no disturbance. | A disturbance moves the state. The fixed sequence does not reach the goal. |
| PID regulation | Gains fit the task and the system. | A large $`k_p`$ amplifies noise and oscillates. A large $`k_d`$ slows the response. |
| PID tracking, direct | Slow or smooth reference. | It is heuristic. Small changes in the setup degrade it. Each task needs new gains. |
| Flatness-based PD tracking | The system is differentially flat and $`J`$ is invertible. | The unicycle $`J(\theta, v)`$ is singular at $`v = 0`$. The input map then has no solution. |
| LQR | Linear dynamics, quadratic cost, $`(A,B)`$ stabilizable, $`(Q,A)`$ detectable, $`R \succ 0`$. | It has no constraints. Wrong weights give a poor trade-off between state error and effort. |
| LQR tracking | The nominal trajectory satisfies the dynamics. | An infeasible reference leaves a tracking error (Problem 2, part d). |
| Linearization | Small $`\delta\boldsymbol{x}`$ and $`\delta\boldsymbol{u}`$. | Far from the nominal trajectory the controller performs poorly or destabilizes the system. |
| DP and HJB | The state space is small. | The curse of dimensionality makes high-dimensional systems intractable. |
| iLQR | Good initial trajectory, valid Hessians, no hard constraints. | The result is only locally optimal. $`H_{uu,t}`$ can lose positive definiteness. A long step leaves the valid region. The open-loop sequence alone fails the swing-up (Problem 3). |
| DDP | Second derivatives of the dynamics are available. | The compute and storage cost for each iteration is higher. |
| MPC | The solver finishes in one control period. The model predicts well. | A short horizon brakes too late. The next problem has no feasible solution. |
| MPC without terminal design | Feasibility implies good behavior. | The inputs obey the constraints forever, but the state does not converge. |
| MPC with $`\boldsymbol{x}_N = 0`$ | The horizon reaches the origin. | The controller is suboptimal and can need a longer horizon (Problem 4). |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Closed-loop control law $`\pi(\boldsymbol{x}, t)`$ | The PPO policy of `SO101PickCube` in `third_party/mujoco_playground`. The policy is a learned feedback controller. | Read "policy" as "closed-loop control law" in all RL chapters. The book uses both names. |
| Two-step design | `robot_control_mdps` Exercise 2: quintic spline, IK, then PID. ACT and SmolVLA output a short nominal action sequence; the servos track it. | Draw the feedforward and the feedback path for each of the two pipelines. |
| PID control | `robot_control_mdps/exercises/ex2.py` (`pid_control`, `Kp=150`, `Ki=0`, `Kd=0.01`) and `scripts/pid_control.py`. | Tune $`k_p`$ and $`k_d`$ there. Reproduce the noise and oscillation trade-off of Example 3.1.1. |
| PD loop inside the actuator | `mujoco_menagerie/robotstudio_so101/so101.xml`: position actuators with `kp="998.22"`, `kv="2.731"`, `forcerange="-2.94 2.94"`. | Know that the RL action is a setpoint for this PD loop. System identification fits these gains. |
| Delta input formulation | `pick_cube/so101/task.py` uses `processors.DeltaActions` with `DELTA_ACTION_SCALE`. The source comment names smooth control. | Compare with $`\boldsymbol{u}_t = \boldsymbol{u}_{t-1} + \delta\boldsymbol{u}_t`$. The `action_rate` reward is the $`\delta u^{\top} R\, \delta u`$ term. Judgment: same idea, learned. |
| Robustness to disturbances and delay | `control_delay` randomization (`delay=(0.000, 0.004)`) and the vision randomization in `SO101PickCubeVision`. | Check the sim-to-sim run in plain MuJoCo with the delay at its maximum. |
| LQR and Riccati recursion | Not used directly in the SO-101 RL and IL pipeline. | Use `ch03/lqr.ipynb` as the baseline for value functions. $`\boldsymbol{x}^{\top} P \boldsymbol{x}`$ is an exact optimal cost-to-go. |
| Linearization with JAX | Not used directly. MuJoCo gives the same Jacobians with `mujoco.mjd_transitionFD`. | Judgment: use it only if you add an LQR or iLQR baseline on the SO-101 MJCF. |
| iLQR and DDP | Not used directly. NAVIGATION stage 1 ends with the cart-pole swing-up. | Do Problem 3. It shows why a feedback gain is necessary on top of a planned sequence. |
| MPC | Not used directly for the SO-101. NAVIGATION stage 2 uses it for depth. | Do Problem 4, then run the `TinySDP` `ushape_demo`. |
| Receding horizon principle | ACT predicts an action chunk and re-plans. | Judgment: treat the chunk length as the horizon $`N`$. A shorter executed part gives more feedback. |
| Dynamic programming | `reinforcement_learning` (DQN, PPO, SAC) and PoRA chapters 17 and 18. | Keep the Bellman principle of optimality in mind. LQR is its closed-form special case. |

How MPC in this chapter relates to the three local MPC repositories:

| Item | Chapter 3 MPC | TinySDP | MPCGPU | GLASS |
|---|---|---|---|---|
| Role | The definition of the receding-horizon problem. | A linear MPC solver with an obstacle constraint. | A nonlinear MPC solver for an iiwa14 arm. | The linear-algebra layer below such solvers. |
| Dynamics | Linear time-invariant, $`A`$ and $`B`$. | Linear (double integrator), lifted with $`\mathrm{vec}(\boldsymbol{x}\boldsymbol{x}^{\top})`$. | Nonlinear rigid-body dynamics from GRiD, linearized at each knot point. | None. It has no model. |
| Constraints | Convex polyhedral $`\mathcal{X}`$, $`\mathcal{U}`$ and terminal set $`\mathcal{X}_f`$. | Bounds, cones, half-spaces and a semidefinite constraint for each stage. | Dynamics equality constraints. The ICRA protocol disables joint limits. | Cone and interval projection primitives. |
| Solver | Not specified. `linear_mpc.ipynb` uses `cvxpy`. | ADMM. Each iteration runs a Riccati backward pass and a forward pass. | SQP. A PCG method solves the Schur system of the KKT step on the GPU. | `riccati_gain`, `pcg`, `bdsv`, `potrf`. |
| Link to LQR | The DARE solution is a good terminal cost (Problem 4). | It caches the infinite-horizon `Kinf` and `Pinf`. This is the DARE gain of this chapter. | The KKT system has the block-tridiagonal structure of the LQR problem. | `riccati_gain` computes $`K = (R + B^{\top}PB)^{-1} B^{\top}PA`$. |
| Receding horizon | Apply the first input, then solve again. | The demo applies the first input and replans. A second solver tracks between replans. | One SQP step for each control tick, with a shifted warm start. | Not applicable. |
| Two-step design | Section 3.4.4 joins MPC and tracking. | `solver_psd` plans, `solver_track` tracks. | `mpcsim.cuh` tracks an end-effector reference file. | Not applicable. |
| What the chapter does not cover | Semidefinite constraints, ADMM, SQP, GPU solves. | Read the TinySDP paper for the certificate. | Read chapter 2 for sequential convex programming first. | Read the GLASS digest. |

Order of work: `linear_mpc.ipynb`, then `TinySDP` (CPU, runs today), then `GLASS` example `11_riccati_gain`, then `MPCGPU` (needs submodules). Judgment: none of the three repositories has an SO-101 model. They teach solver structure, not the SO-101 pipeline.

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch03/lqr.ipynb` (example) | Solve the continuous algebraic Riccati equation with SciPy for the double integrator. | 1 |
| `ch03/jax_linearization.ipynb` (example) | Compute $`A`$ and $`B`$ of the inverted pendulum with `jax.jacobian`. | 2 |
| `ch03/exercises/pid_control.ipynb` | Problem 1: PD control of the inverted pendulum. Check the closed-loop eigenvalues. | 3 |
| `ch03/exercises/cartpole_lqr_control.ipynb`, `cartpole_utils.py` | Problem 2: linearize, iterate the Riccati recursion to $`P_\infty`$, balance, then track a sine reference. | 4 |
| `ch03/exercises/cartpole_iterative_lqr.ipynb`, `cartpole_utils.py` | Problem 3: iLQR swing-up. Compare the open-loop sequence with the closed-loop policy. | 5 |
| `ch03/exercises/linear_mpc.ipynb` | Problem 4: linear MPC with `cvxpy`. Study the terminal cost, the terminal constraint and the horizon. | 6 |
| `ch03/exercises/unicycle_trajectory_tracking.ipynb`, `unicycle_utils.py` | Problem 5: polynomial reference in flat outputs, then PD tracking with disturbances. | 7 (optional for the arm) |

Self-check questions:

1. Why does the controller apply only the first MPC input? Answer: the next solve then uses the new state measurement. This embeds feedback.
2. What separates iLQR from DDP? Answer: iLQR linearizes the dynamics to first order. DDP adds second-order dynamics terms to $`H_{xx}`$, $`H_{uu}`$, $`H_{xu}`$.
3. What do the terminal cost and the terminal set do in MPC? Answer: the cost stands for the infinite-horizon tail. The set keeps the state in a manageable region.
4. Which conditions give a unique stabilizing infinite-horizon LQR solution? Answer: $`(A,B)`$ stabilizable, $`(Q,A)`$ detectable, $`Q \succeq 0`$, $`R \succ 0`$.
5. What does iLQR do with the optimal deviations? Answer: it uses them to modify the nominal trajectory, not to drive the deviations to zero.

## Further Reading

- Aström and Murray (2009): feedback control, PID, Bode plots and the Nyquist criterion.
- Bertsekas (2000), "Dynamic Programming and Optimal Control": dynamic programming, HJB, the basis of the Riccati equation.
- Tassa (2011): practical tips and the mathematics of iLQR.
- Borrelli et al. (2017): MPC theory, persistent feasibility, stability, terminal design.
- Rawlings et al. (2017): MPC from principles to applications.
