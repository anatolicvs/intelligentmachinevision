# Closed-Loop Control & Trajectory Tracking

Source: <https://porabook.com/book/closed-loop-control/>. Part I, Robot Motion Planning and Control, Chapter 3. Notebook folder: `third_party/pora-exercises/ch03/`.

## Core Idea

An open-loop control sequence depends only on time, so disturbances, model errors and noise break it. A closed-loop control law $\boldsymbol{u}(t) = \pi(\boldsymbol{x}(t), t)$ reads the current state and corrects the input.
An optimal closed-loop control law is expensive to compute, so the chapter uses the two-step design.
Step 1 computes a nominal trajectory $(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}})$ open-loop, and step 2 tracks it with feedback.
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
| 3.2.1 The Linear Quadratic Regulator | The optimal linear feedback $-K\boldsymbol{x}$ from a Riccati equation. Five variants. |
| 3.2.2 Linear Tracking Problems | Deviation variables have the same linear dynamics. LQR on them gives the tracking law. |
| 3.3.1 DP and HJB | Global optimal policies exist in principle. The curse of dimensionality limits them. |
| 3.3.2 Linear Methods for Nonlinear Tracking | Jacobians along the nominal trajectory give a time-varying linear system for LQR. |
| 3.3.3 iLQR and DDP | One algorithm that gives the nominal trajectory and the tracking gains together. |
| 3.4 Model Predictive Control | Repeated finite-horizon optimization with explicit constraints. The controller applies only the first input. |
| 3.4.3 Delta Input Formulation | MPC that optimizes input increments, for tracking and nonzero operating points. |
| 3.4.4 Receding Horizon Principle | All practical optimal control re-optimizes with new state information. |

## Key Results

### Closed-loop control law and two-step design

$$\boldsymbol{u}(t) = \pi(\boldsymbol{x}(t), t), \qquad \pi : \mathbb{R}^{n} \times \mathbb{R} \rightarrow \mathbb{R}^{m}, \qquad \text{two-step design:}\quad \boldsymbol{u}(t) = \bar{\boldsymbol{u}}(t) + \pi(\boldsymbol{x}(t), \bar{\boldsymbol{x}}(t), t)$$

Symbols: $\boldsymbol{x}$ state, $\boldsymbol{u}$ control input, $\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}}$ nominal trajectory, $\pi$ trajectory-tracking control law.
Use: the frame for all methods below. Exact model, exact state and no disturbance make open loop and closed loop equal.

### PID control

$$u(t) = k_{p} e(t) + k_{i} \int_{0}^{t} e(\tau)\, d\tau + k_{d} \frac{d}{dt} e(t), \qquad e(t) = r(t) - y(t)$$

Symbols: $r$ reference, $y$ measured output, $k_p, k_i, k_d$ gains. P reacts to the current error. I removes the steady-state error. D damps oscillations.
Use: regulation with small implementation effort and small compute, for example on embedded systems.

PD control of the double integrator ($u = -k_p e - k_d \dot{e}$, $e = x_1$) gives the eigenvalues $\lambda = -\frac{k_{d}}{2} \pm \frac{1}{2} \sqrt{k_{d}^{2} - 4 k_{p}}$.
Stability needs $k_p > 0$ and $k_d > 0$. A large $k_p$ amplifies measurement noise and can cause oscillations.

### Tracking for differentially flat systems

A flat system with flat output $\boldsymbol{z}$ becomes a set of integrator chains with virtual input $\boldsymbol{w}$:

$$z_{i}^{(r_{i}+1)} = w_{i}, \qquad e_{i} := z_{i} - z_{d,i}$$

$$w_{i} = w_{d,i} - \sum_{j=0}^{r_{i}} k_{i,j}\, e_{i}^{(j)} \quad\Longrightarrow\quad e_{i}^{(r_{i}+1)} + \sum_{j=0}^{r_{i}} k_{i,j}\, e_{i}^{(j)} = 0$$

Symbols: $z_{d,i}$ reference flat output, $w_{d,i} = z_{d,i}^{(r_i+1)}$, gains $k_{i,j} > 0$. Use: nonlinear tracking reduces to decoupled linear tracking problems, one for each flat output.

Extended unicycle (state $[x, y, v, \theta]$, input $[a, \omega]$, flat output $(x, y)$):

$$\begin{bmatrix} \ddot{x} \\ \ddot{y} \end{bmatrix} = \underbrace{\begin{bmatrix} \cos\theta & -v\sin\theta \\ \sin\theta & v\cos\theta \end{bmatrix}}_{J(\theta, v)} \begin{bmatrix} a \\ \omega \end{bmatrix} =: \begin{bmatrix} w_{1} \\ w_{2} \end{bmatrix}, \qquad \begin{bmatrix} a \\ \omega \end{bmatrix} = J^{-1}(\theta, v) \begin{bmatrix} w_{1} \\ w_{2} \end{bmatrix}$$
$$w_{1} = \ddot{x}_{d} + k_{px}(x_{d} - x) + k_{dx}(\dot{x}_{d} - \dot{x}), \qquad w_{2} = \ddot{y}_{d} + k_{py}(y_{d} - y) + k_{dy}(\dot{y}_{d} - \dot{y})$$

The tracking error converges exponentially to zero. $J$ must be invertible.

### LQR, infinite horizon, continuous time

$$\min_{\boldsymbol{u}} \int_{0}^{\infty} \boldsymbol{x}(t)^{\top} Q \boldsymbol{x}(t) + \boldsymbol{u}(t)^{\top} R \boldsymbol{u}(t)\, dt \quad \text{subject to} \quad \dot{\boldsymbol{x}}(t) = A \boldsymbol{x}(t) + B \boldsymbol{u}(t)$$

$$\boldsymbol{u}(t) = -K \boldsymbol{x}(t), \qquad K = R^{-1} B^{\top} P, \qquad A^{\top} P + P A - P B R^{-1} B^{\top} P + Q = 0$$

Symbols: $Q = Q^{\top} \succeq 0$ state cost, $R = R^{\top} \succ 0$ input cost, $P \succeq 0$ solution of the algebraic Riccati equation.
Conditions: $(A, B)$ stabilizable and $(Q, A)$ detectable. Result: $\dot{\boldsymbol{x}} = (A - BK)\boldsymbol{x}$ is asymptotically stable.
Use: regulate a linear system to the origin. Diagonal $Q$ and $R$ weight each state and each input.
Finite horizon $[0, t_f]$ with terminal cost $\boldsymbol{x}(t_f)^{\top} Q_f \boldsymbol{x}(t_f)$:

$$K^{*}(t) = R^{-1} B^{\top} P(t), \qquad \dot{P}(t) = -A^{\top} P(t) - P(t) A + P(t) B R^{-1} B^{\top} P(t) - Q, \qquad P(t_{f}) = Q_{f}$$

The gain is time-varying. For a long horizon, $P(t)$ converges to $P$. Use the constant gain then.

### LQR, discrete time

Finite horizon, for $\boldsymbol{x}_{t+1} = A\boldsymbol{x}_t + B\boldsymbol{u}_t$, backward from $P_N = Q_f$:

$$P_{t} = Q + A^{\top} P_{t+1} A - A^{\top} P_{t+1} B (R + B^{\top} P_{t+1} B)^{-1} B^{\top} P_{t+1} A$$
$$K_{t} = (R + B^{\top} P_{t+1} B)^{-1} B^{\top} P_{t+1} A, \qquad \boldsymbol{u}_{t} = -K_{t} \boldsymbol{x}_{t}$$

Infinite horizon (discrete-time algebraic Riccati equation, DARE):

$$P = Q + A^{\top} P A - A^{\top} P B (R + B^{\top} P B)^{-1} B^{\top} P A, \qquad K = (R + B^{\top} P B)^{-1} B^{\top} P A$$

Use: any sampled controller. The recursion is dynamic programming on a quadratic cost-to-go.

### LQR, time-varying with cross term

Cost: $\tfrac{1}{2}\boldsymbol{x}_N^{\top} Q_f \boldsymbol{x}_N + \sum_{t=0}^{N-1} \left( \tfrac{1}{2}\boldsymbol{x}_t^{\top} Q_t \boldsymbol{x}_t + \tfrac{1}{2}\boldsymbol{u}_t^{\top} R_t \boldsymbol{u}_t + \boldsymbol{x}_t^{\top} S_t \boldsymbol{u}_t \right)$, dynamics $\boldsymbol{x}_{t+1} = A_t \boldsymbol{x}_t + B_t \boldsymbol{u}_t$.

$$K_{t} = (R_{t} + B_{t}^{\top} P_{t+1} B_{t})^{-1} (B_{t}^{\top} P_{t+1} A_{t} + S_{t}^{\top})$$
$$P_{t} = Q_{t} + A_{t}^{\top} P_{t+1} A_{t} - (A_{t}^{\top} P_{t+1} B_{t} + S_{t}) (R_{t} + B_{t}^{\top} P_{t+1} B_{t})^{-1} (B_{t}^{\top} P_{t+1} A_{t} + S_{t}^{\top})$$

Use: nonstationary dynamics, or an input cost that depends on the state.

### LQR, affine dynamics with linear cost terms

Dynamics $\boldsymbol{x}_{t+1} = A_t \boldsymbol{x}_t + B_t \boldsymbol{u}_t + \boldsymbol{c}_t$. Cost $J = h(\boldsymbol{x}_N) + \sum_{t=0}^{N-1} g(\boldsymbol{x}_t, \boldsymbol{u}_t)$ with:

$$h(\boldsymbol{x}_{N}) = \tfrac{1}{2} \boldsymbol{x}_{N}^{\top} Q_{f} \boldsymbol{x}_{N} + \boldsymbol{q}_{f}^{\top} \boldsymbol{x}_{N} + \alpha_{f}$$
$$g(\boldsymbol{x}_{t}, \boldsymbol{u}_{t}) = \tfrac{1}{2} \boldsymbol{x}_{t}^{\top} Q_{t} \boldsymbol{x}_{t} + \tfrac{1}{2} \boldsymbol{u}_{t}^{\top} R_{t} \boldsymbol{u}_{t} + \boldsymbol{x}_{t}^{\top} S_{t} \boldsymbol{u}_{t} + \boldsymbol{q}_{t}^{\top} \boldsymbol{x}_{t} + \boldsymbol{r}_{t}^{\top} \boldsymbol{u}_{t} + \alpha_{t}$$

Intermediate quantities:

$$\begin{aligned}
\eta_{t} &:= \alpha_{t} + \beta_{t+1} + p_{t+1}^{\top} \boldsymbol{c}_{t} + \tfrac{1}{2} \boldsymbol{c}_{t}^{\top} P_{t+1} \boldsymbol{c}_{t}, \\
h_{x,t} &:= \boldsymbol{q}_{t} + A_{t}^{\top} (p_{t+1} + P_{t+1} \boldsymbol{c}_{t}), \qquad h_{u,t} := \boldsymbol{r}_{t} + B_{t}^{\top} (p_{t+1} + P_{t+1} \boldsymbol{c}_{t}), \\
H_{xx,t} &:= Q_{t} + A_{t}^{\top} P_{t+1} A_{t}, \quad H_{xu,t} := S_{t} + A_{t}^{\top} P_{t+1} B_{t}, \quad H_{uu,t} := R_{t} + B_{t}^{\top} P_{t+1} B_{t}.
\end{aligned}$$

Control law and backward recursion, from $P_N = Q_f$, $p_N = \boldsymbol{q}_f$, $\beta_N = \alpha_f$:

$$\boldsymbol{u}_{t} = -K_{t} \boldsymbol{x}_{t} - k_{t}, \qquad K_{t}^{*} := H_{uu,t}^{-1} H_{xu,t}^{\top}, \qquad k_{t} := H_{uu,t}^{-1} h_{u,t}$$
$$P_{t} := H_{xx,t} - H_{xu,t} K_{t}^{*}, \qquad p_{t} := h_{x,t} - H_{xu,t} k_{t}, \qquad \beta_{t} := \eta_{t} - \tfrac{1}{2} h_{u,t}^{\top} k_{t}$$

Use: the inner solver of iLQR. Linearization and quadratic cost expansion produce exactly this problem.

### LQR tracking

Deviation variables $\delta\boldsymbol{x}(t) = \boldsymbol{x}(t) - \bar{\boldsymbol{x}}(t)$ and $\delta\boldsymbol{u}(t) = \boldsymbol{u}(t) - \bar{\boldsymbol{u}}(t)$ obey $\delta\dot{\boldsymbol{x}} = A\,\delta\boldsymbol{x} + B\,\delta\boldsymbol{u}$.
Finite-horizon LQR on them gives:

$$\boldsymbol{u}(t) = \bar{\boldsymbol{u}}(t) - K(t) \left( \boldsymbol{x}(t) - \bar{\boldsymbol{x}}(t) \right)$$

Use: follow a nominal trajectory that satisfies the dynamics. $\bar{\boldsymbol{u}}$ is the feedforward term. $-K(t)\,\delta\boldsymbol{x}$ is the feedback term.

### Linearization along a nominal trajectory

For $\dot{\boldsymbol{x}} = f(\boldsymbol{x}, \boldsymbol{u})$ and small deviations:

$$\delta\dot{\boldsymbol{x}}(t) \approx A(t)\, \delta\boldsymbol{x}(t) + B(t)\, \delta\boldsymbol{u}(t), \qquad A(t) := \frac{\partial f}{\partial \boldsymbol{x}}(\bar{\boldsymbol{x}}(t), \bar{\boldsymbol{u}}(t)), \quad B(t) := \frac{\partial f}{\partial \boldsymbol{u}}(\bar{\boldsymbol{x}}(t), \bar{\boldsymbol{u}}(t))$$

Use: apply LQR tracking to a nonlinear system. The same tracking law as above results. An equilibrium satisfies $f(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}}) = 0$. Linearization there gives constant $A$ and $B$.
Example: the inverted pendulum $m l^{2} \ddot{\theta} = m g l \sin(\theta) + u$ at the upright equilibrium gives $A = \begin{bmatrix} 0 & 1 \\ \frac{g}{l} & 0 \end{bmatrix}$ and $B = \begin{bmatrix} 0 \\ \frac{1}{m l^{2}} \end{bmatrix}$.
One eigenvalue has a positive real part. PD control or LQR stabilizes it. `jax.jacobian` computes $A$ and $B$.

### Iterative LQR (iLQR)

Problem: $\min_{\boldsymbol{u}}\; h(\boldsymbol{x}_N) + \sum_{t=0}^{N-1} g(\boldsymbol{x}_t, \boldsymbol{u}_t)$ subject to $\boldsymbol{x}_{t+1} = f(\boldsymbol{x}_t, \boldsymbol{u}_t)$.

1. Start from a feasible nominal trajectory $(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}})$.
2. Backward pass: linearize the dynamics around it. This gives $A_t$, $B_t$ and $\boldsymbol{c}_t = 0$.
3. Backward pass: quadratize the cost around it. This gives $Q_t, R_t, S_t, \boldsymbol{q}_t, \boldsymbol{r}_t, \alpha_t$ and the terminal terms.
4. Backward pass: solve the affine LQR problem. The result is $\delta\boldsymbol{u}_t^{*} = -K_t\, \delta\boldsymbol{x}_t - k_t$.
5. Forward pass: roll out the nonlinear system from $\boldsymbol{x}_0$ with the law below.
6. Set $(\bar{\boldsymbol{x}}, \bar{\boldsymbol{u}}) = (\boldsymbol{x}, \boldsymbol{u})$.
7. Repeat steps 2 to 6 until the cost or the control sequence stops changing.

$$\boldsymbol{u}_{t} = \bar{\boldsymbol{u}}_{t} - k_{t} - K_{t} (\boldsymbol{x}_{t} - \bar{\boldsymbol{x}}_{t})$$

Use: nonlinear dynamics, non-quadratic cost, no hard constraints. The output is a trajectory and its tracking gains.
Practical rules: give a good initial trajectory. Regularize $H_{xx,t} + \mu I$ and $H_{uu,t} + \mu I$ with $\mu > 0$.
Set a termination rule. Do a line search in the forward pass.

### Differential dynamic programming (DDP)

DDP expands the dynamics to second order also. It adds curvature terms to the backward pass:

$$\begin{aligned}
H_{xx,t} &:= Q_{t} + A_{t}^{\top} P_{t+1} A_{t} + \sum_{i=1}^{n} p_{t+1,i} \nabla_{xx}^{2} f_{i}(\bar{\boldsymbol{x}}_{t}, \bar{\boldsymbol{u}}_{t}), \\
H_{uu,t} &:= R_{t} + B_{t}^{\top} P_{t+1} B_{t} + \sum_{i=1}^{n} p_{t+1,i} \nabla_{uu}^{2} f_{i}(\bar{\boldsymbol{x}}_{t}, \bar{\boldsymbol{u}}_{t}), \\
H_{xu,t} &:= S_{t} + A_{t}^{\top} P_{t+1} B_{t} + \sum_{i=1}^{n} p_{t+1,i} \nabla_{xu}^{2} f_{i}(\bar{\boldsymbol{x}}_{t}, \bar{\boldsymbol{u}}_{t}).
\end{aligned}$$

Use: strongly nonlinear systems. Convergence is often better. Each iteration costs more than an iLQR iteration.

### Model predictive control (MPC)

System $\boldsymbol{x}_{t+1} = A\boldsymbol{x}_t + B\boldsymbol{u}_t$ with $\boldsymbol{x}_t \in \mathcal{X}$, $\boldsymbol{u}_t \in \mathcal{U}$ (convex polyhedral sets). At each time step solve:

$$\begin{aligned}
J_{0}^{*}(\boldsymbol{x}_{t}) = \min_{\mathcal{U}_{0}}\;\; & h(\boldsymbol{x}_{N}) + \sum_{k=0}^{N-1} g(\boldsymbol{x}_{k}, \boldsymbol{u}_{k}) \\
\text{subject to}\;\; & \boldsymbol{x}_{k+1} = A \boldsymbol{x}_{k} + B \boldsymbol{u}_{k}, \quad k = 0, \ldots, N-1, \\
& \boldsymbol{x}_{k} \in \mathcal{X}, \quad \boldsymbol{u}_{k} \in \mathcal{U}, \quad k = 0, \ldots, N-1, \\
& \boldsymbol{x}_{N} \in \mathcal{X}_{f}, \quad \boldsymbol{x}_{0} = \boldsymbol{x}_{t}.
\end{aligned}$$

$$\boldsymbol{u}_{t} = \boldsymbol{u}_{t|t}^{*}(\boldsymbol{x}_{t}), \qquad \boldsymbol{x}_{t+1} = A \boldsymbol{x}_{t} + B \pi_{t}(\boldsymbol{x}_{t}) = f_{\mathrm{cl}}(\boldsymbol{x}_{t})$$
$$h(\boldsymbol{x}_{N}) = \boldsymbol{x}_{N}^{\top} Q_{f} \boldsymbol{x}_{N}, \qquad g(\boldsymbol{x}_{k}, \boldsymbol{u}_{k}) = \boldsymbol{x}_{k}^{\top} Q \boldsymbol{x}_{k} + \boldsymbol{u}_{k}^{\top} R \boldsymbol{u}_{k}$$

Symbols: $N$ horizon, $\mathcal{X}_f$ terminal set, $h$ terminal cost, $g$ stage cost. $\boldsymbol{u}_{t+k|t}$ is the input for time $t+k$, predicted at time $t$.

1. Measure the state $\boldsymbol{x}_t$.
2. Solve the finite-horizon problem from $\boldsymbol{x}_t$.
3. Apply only the first input $\boldsymbol{u}_{t|t}^{*}$.
4. Discard the other inputs.
5. Repeat at time $t+1$.

Use: a controller that must obey state and input constraints. Quadratic costs with polyhedral constraints give a convex problem. Design rule: the terminal cost stands for the infinite-horizon tail. The terminal set keeps the state in a well-understood region.
These two parts give persistent feasibility and closed-loop stability. The full theory is in Borrelli et al. (2017). 
### Delta input MPC for tracking

$$\boldsymbol{x}_{t+1} = A \boldsymbol{x}_{t} + B \boldsymbol{u}_{t}, \qquad \boldsymbol{u}_{t} = \boldsymbol{u}_{t-1} + \delta\boldsymbol{u}_{t}, \qquad \boldsymbol{y}_{t} = C \boldsymbol{x}_{t}$$
$$J_{0}^{*}(\boldsymbol{x}_{t}) = \min_{\delta\boldsymbol{u}_{0}, \ldots, \delta\boldsymbol{u}_{N-1}}\; \sum_{k=0}^{N-1} y_{k}^{\top} Q \bar{x}_{k} + \delta u_{k}^{\top} R\, \delta u_{k}$$

The constraints are the MPC constraints, plus $y_k = C\boldsymbol{x}_k$, $\boldsymbol{u}_k = \boldsymbol{u}_{k-1} + \delta\boldsymbol{u}_k$ and $\boldsymbol{u}_{-1} = \boldsymbol{u}(t-1)$.
This digest copies the cost as the chapter prints it. Judgment: the first term reads like a typo for an output tracking error.
Use: tracking and regulation around nonzero operating points. At steady state the input is constant and $\delta\boldsymbol{u}_t = 0$.
Receding horizon principle (3.4.4): virtually all implementations of optimal control re-optimize with new state information.
MPC and trajectory tracking differ mainly in how often and how much they re-optimize.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Open-loop sequence | Exact model, exact state, no disturbance. | A disturbance moves the state. The fixed sequence does not reach the goal. |
| PID regulation | Gains fit the task and the system. | A large $k_p$ amplifies noise and oscillates. A large $k_d$ slows the response. |
| PID tracking, direct | Slow or smooth reference. | It is heuristic. Small changes in the setup degrade it. Each task needs new gains. |
| Flatness-based PD tracking | The system is differentially flat and $J$ is invertible. | The unicycle $J(\theta, v)$ is singular at $v = 0$. The input map then has no solution. |
| LQR | Linear dynamics, quadratic cost, $(A,B)$ stabilizable, $(Q,A)$ detectable, $R \succ 0$. | It has no constraints. Wrong weights give a poor trade-off between state error and effort. |
| LQR tracking | The nominal trajectory satisfies the dynamics. | An infeasible reference leaves a tracking error (Problem 2, part d). |
| Linearization | Small $\delta\boldsymbol{x}$ and $\delta\boldsymbol{u}$. | Far from the nominal trajectory the controller performs poorly or destabilizes the system. |
| DP and HJB | The state space is small. | The curse of dimensionality makes high-dimensional systems intractable. |
| iLQR | Good initial trajectory, valid Hessians, no hard constraints. | The result is only locally optimal. $H_{uu,t}$ can lose positive definiteness. A long step leaves the valid region. The open-loop sequence alone fails the swing-up (Problem 3). |
| DDP | Second derivatives of the dynamics are available. | The compute and storage cost for each iteration is higher. |
| MPC | The solver finishes in one control period. The model predicts well. | A short horizon brakes too late. The next problem has no feasible solution. |
| MPC without terminal design | Feasibility implies good behavior. | The inputs obey the constraints forever, but the state does not converge. |
| MPC with $\boldsymbol{x}_N = 0$ | The horizon reaches the origin. | The controller is suboptimal and can need a longer horizon (Problem 4). |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Closed-loop control law $\pi(\boldsymbol{x}, t)$ | The PPO policy of `SO101PickCube` in `third_party/mujoco_playground`. The policy is a learned feedback controller. | Read "policy" as "closed-loop control law" in all RL chapters. The book uses both names. |
| Two-step design | `robot_control_mdps` Exercise 2: quintic spline, IK, then PID. ACT and SmolVLA output a short nominal action sequence; the servos track it. | Draw the feedforward and the feedback path for each of the two pipelines. |
| PID control | `robot_control_mdps/exercises/ex2.py` (`pid_control`, `Kp=150`, `Ki=0`, `Kd=0.01`) and `scripts/pid_control.py`. | Tune $k_p$ and $k_d$ there. Reproduce the noise and oscillation trade-off of Example 3.1.1. |
| PD loop inside the actuator | `mujoco_menagerie/robotstudio_so101/so101.xml`: position actuators with `kp="998.22"`, `kv="2.731"`, `forcerange="-2.94 2.94"`. | Know that the RL action is a setpoint for this PD loop. System identification fits these gains. |
| Delta input formulation | `pick_cube/so101/task.py` uses `processors.DeltaActions` with `DELTA_ACTION_SCALE`. The source comment names smooth control. | Compare with $\boldsymbol{u}_t = \boldsymbol{u}_{t-1} + \delta\boldsymbol{u}_t$. The `action_rate` reward is the $\delta u^{\top} R\, \delta u$ term. Judgment: same idea, learned. |
| Robustness to disturbances and delay | `control_delay` randomization (`delay=(0.000, 0.004)`) and the vision randomization in `SO101PickCubeVision`. | Check the sim-to-sim run in plain MuJoCo with the delay at its maximum. |
| LQR and Riccati recursion | Not used directly in the SO-101 RL and IL pipeline. | Use `ch03/lqr.ipynb` as the baseline for value functions. $\boldsymbol{x}^{\top} P \boldsymbol{x}$ is an exact optimal cost-to-go. |
| Linearization with JAX | Not used directly. MuJoCo gives the same Jacobians with `mujoco.mjd_transitionFD`. | Judgment: use it only if you add an LQR or iLQR baseline on the SO-101 MJCF. |
| iLQR and DDP | Not used directly. NAVIGATION stage 1 ends with the cart-pole swing-up. | Do Problem 3. It shows why a feedback gain is necessary on top of a planned sequence. |
| MPC | Not used directly for the SO-101. NAVIGATION stage 2 uses it for depth. | Do Problem 4, then run the `TinySDP` `ushape_demo`. |
| Receding horizon principle | ACT predicts an action chunk and re-plans. | Judgment: treat the chunk length as the horizon $N$. A shorter executed part gives more feedback. |
| Dynamic programming | `reinforcement_learning` (DQN, PPO, SAC) and PoRA chapters 17 and 18. | Keep the Bellman principle of optimality in mind. LQR is its closed-form special case. |

How MPC in this chapter relates to the three local MPC repositories:

| Item | Chapter 3 MPC | TinySDP | MPCGPU | GLASS |
|---|---|---|---|---|
| Role | The definition of the receding-horizon problem. | A linear MPC solver with an obstacle constraint. | A nonlinear MPC solver for an iiwa14 arm. | The linear-algebra layer below such solvers. |
| Dynamics | Linear time-invariant, $A$ and $B$. | Linear (double integrator), lifted with $\mathrm{vec}(\boldsymbol{x}\boldsymbol{x}^{\top})$. | Nonlinear rigid-body dynamics from GRiD, linearized at each knot point. | None. It has no model. |
| Constraints | Convex polyhedral $\mathcal{X}$, $\mathcal{U}$ and terminal set $\mathcal{X}_f$. | Bounds, cones, half-spaces and a semidefinite constraint for each stage. | Dynamics equality constraints. The ICRA protocol disables joint limits. | Cone and interval projection primitives. |
| Solver | Not specified. `linear_mpc.ipynb` uses `cvxpy`. | ADMM. Each iteration runs a Riccati backward pass and a forward pass. | SQP. A PCG method solves the Schur system of the KKT step on the GPU. | `riccati_gain`, `pcg`, `bdsv`, `potrf`. |
| Link to LQR | The DARE solution is a good terminal cost (Problem 4). | It caches the infinite-horizon `Kinf` and `Pinf`. This is the DARE gain of this chapter. | The KKT system has the block-tridiagonal structure of the LQR problem. | `riccati_gain` computes $K = (R + B^{\top}PB)^{-1} B^{\top}PA$. |
| Receding horizon | Apply the first input, then solve again. | The demo applies the first input and replans. A second solver tracks between replans. | One SQP step for each control tick, with a shifted warm start. | Not applicable. |
| Two-step design | Section 3.4.4 joins MPC and tracking. | `solver_psd` plans, `solver_track` tracks. | `mpcsim.cuh` tracks an end-effector reference file. | Not applicable. |
| What the chapter does not cover | Semidefinite constraints, ADMM, SQP, GPU solves. | Read the TinySDP paper for the certificate. | Read chapter 2 for sequential convex programming first. | Read the GLASS digest. |

Order of work: `linear_mpc.ipynb`, then `TinySDP` (CPU, runs today), then `GLASS` example `11_riccati_gain`, then `MPCGPU` (needs submodules). Judgment: none of the three repositories has an SO-101 model. They teach solver structure, not the SO-101 pipeline.

## Exercises

| Notebook or script | What it trains | Suggested order |
|---|---|---|
| `ch03/lqr.ipynb` (example) | Solve the continuous algebraic Riccati equation with SciPy for the double integrator. | 1 |
| `ch03/jax_linearization.ipynb` (example) | Compute $A$ and $B$ of the inverted pendulum with `jax.jacobian`. | 2 |
| `ch03/exercises/pid_control.ipynb` | Problem 1: PD control of the inverted pendulum. Check the closed-loop eigenvalues. | 3 |
| `ch03/exercises/cartpole_lqr_control.ipynb`, `cartpole_utils.py` | Problem 2: linearize, iterate the Riccati recursion to $P_\infty$, balance, then track a sine reference. | 4 |
| `ch03/exercises/cartpole_iterative_lqr.ipynb`, `cartpole_utils.py` | Problem 3: iLQR swing-up. Compare the open-loop sequence with the closed-loop policy. | 5 |
| `ch03/exercises/linear_mpc.ipynb` | Problem 4: linear MPC with `cvxpy`. Study the terminal cost, the terminal constraint and the horizon. | 6 |
| `ch03/exercises/unicycle_trajectory_tracking.ipynb`, `unicycle_utils.py` | Problem 5: polynomial reference in flat outputs, then PD tracking with disturbances. | 7 (optional for the arm) |

Self-check questions:

1. Why does the controller apply only the first MPC input? Answer: the next solve then uses the new state measurement. This embeds feedback.
2. What separates iLQR from DDP? Answer: iLQR linearizes the dynamics to first order. DDP adds second-order dynamics terms to $H_{xx}$, $H_{uu}$, $H_{xu}$.
3. What do the terminal cost and the terminal set do in MPC? Answer: the cost stands for the infinite-horizon tail. The set keeps the state in a manageable region.
4. Which conditions give a unique stabilizing infinite-horizon LQR solution? Answer: $(A,B)$ stabilizable, $(Q,A)$ detectable, $Q \succeq 0$, $R \succ 0$.
5. What does iLQR do with the optimal deviations? Answer: it uses them to modify the nominal trajectory, not to drive the deviations to zero.

## Further Reading

- Aström and Murray (2009): feedback control, PID, Bode plots and the Nyquist criterion.
- Bertsekas (2000), "Dynamic Programming and Optimal Control": dynamic programming, HJB, the basis of the Riccati equation.
- Tassa (2011): practical tips and the mathematics of iLQR.
- Borrelli et al. (2017): MPC theory, persistent feasibility, stability, terminal design.
- Rawlings et al. (2017): MPC from principles to applications.
