# Open-Loop Control & Trajectory Optimization

Source: <https://porabook.com/book/open-loop-control/>. Part I, Robot Motion Planning and Control. Chapter 2. Notebook folder: `third_party/pora-exercises/ch02/`.

## Core Idea

Chapter 1 gives the model $`\dot{\boldsymbol{x}} = f(\boldsymbol{x}, \boldsymbol{u})`$. This chapter finds the control sequence that makes the model do a task.
The task becomes an optimal control problem: a model, constraints and a cost functional.
The solution is an open-loop control sequence. It is a function of time for one initial state.
Indirect methods optimize first and discretize second. Direct methods discretize first and optimize second.
Differentially flat systems permit a third way: plan a smooth curve in the flat output space.
Mental model: trajectory optimization is a search over functions of time, which a discretization makes finite.

| Term | Meaning in this digest |
|---|---|
| NOC | Necessary optimality condition. |
| costate | The vector $`\boldsymbol{p}(t)`$, the multiplier of the dynamics in the Hamiltonian. |
| TPBVP | Two-point boundary value problem. |
| transcription | The conversion of the continuous problem into a finite-dimensional nonlinear program. |
| flat output | The output $`\boldsymbol{z}`$ that fixes all states and inputs of a differentially flat system. |

## Chapter Map

```mermaid
flowchart TD
    H[Hierarchy: decision-making, motion planning, trajectory optimization, control] --> OCP[2.1 Optimal control problem: model, constraints, cost]
    OCP --> OL[Open-loop control: u is a function of x at t0 and t]
    OL --> IND[2.2 Indirect methods: optimize, then discretize]
    OL --> DIR[2.3 Direct methods: discretize, then optimize]
    OL --> FLAT[2.4 Differentially flat systems]
    IND --> N1[2.2.1 NOCs, unconstrained]
    N1 --> N2[2.2.2 NOCs, equality constraints, Lagrange multipliers]
    N2 --> PMP[2.2.3 Pontryagin's Minimum Principle]
    PMP --> BVP[2.2.4 TPBVP: shooting, collocation, solve_bvp]
    BVP --> FT[Free final time: time scaling to the interval 0 to 1]
    DIR --> TR[Transcription: forward Euler, zero-order hold]
    TR --> COL[2.3.1 Direct collocation: states and controls are variables]
    TR --> SH[2.3.2 Direct shooting: controls are variables]
    FLAT --> PAR[2.4.1 Basis function parameterization]
    PAR --> EQ[2.4.2 Equality constraints: linear system]
    EQ --> TS[2.4.3 Inequality constraints: time scaling]
```

| Section | What it establishes |
|---|---|
| Introduction | The hierarchy of decision-making, motion planning, trajectory optimization and control, with their timescales. |
| 2.1 The Optimal Control Problem | The three components of the problem. Admissibility. Existence, uniqueness and global optimality. Open-loop form. |
| 2.2.1 NOCs, unconstrained | A local minimizer has zero gradient and a positive semidefinite Hessian. |
| 2.2.2 NOCs, constrained | The Lagrange multiplier theorem and the Lagrangian function for equality constraints. |
| 2.2.3 Pontryagin's Minimum Principle | The Hamiltonian, the state and costate equations, the minimum condition and the boundary conditions. |
| 2.2.4 Solving a TPBVP | Shooting and collocation solvers. The standard form. Time scaling for a free final time. |
| 2.3 Direct Methods | Transcription with forward Euler. Zermelo's problem as the example. |
| 2.3.1 Direct Collocation Methods | The dynamics become equality constraints between consecutive discretization points. |
| 2.3.2 Direct Shooting Methods | Forward simulation gives the states. The trade-off against collocation. |
| 2.4 Differentially Flat Systems | The definition of differential flatness. The kinematic car has flat outputs $`(x, y)`$. |
| 2.4.1 to 2.4.3 | Polynomial parameterization, boundary conditions as linear equations, and time scaling for inequality constraints. |

## Key Results

### Optimal control problem

**Cost functional.** Use it to state the performance criterion.

```math
J(\boldsymbol{x}(t), \boldsymbol{u}(t), t) = \textcolor{#168874}{h}(\boldsymbol{x}(t_{f}), t_{f}) + \int_{t_{0}}^{\textcolor{#7d6cc4}{t_{f}}} \textcolor{#168874}{g}(\boldsymbol{x}(t), \boldsymbol{u}(t), t)\,dt
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{h} &\quad \textcolor{#168874}{\textbf{terminal cost}\text{: penalty on the final state and time}}
\\ \textcolor{#7d6cc4}{t_{f}} &\quad \textcolor{#7d6cc4}{\textbf{final time}\text{: fixed, free or infinite}}
\\ \textcolor{#168874}{g} &\quad \textcolor{#168874}{\textbf{running cost}\text{: cost per unit time, such as energy use}}
\end{aligned}
```

- $`h`$: terminal cost. $`g`$: running cost. $`t_{f}`$: final time. It can be fixed, free or infinite.

**Optimal control problem.** Use it as the start point for each method in the chapter.

```math
\begin{aligned} \underset{\textcolor{#3078db}{\boldsymbol{u}(t)}}{\text{minimize}} \quad & \textcolor{#168874}{J}(\boldsymbol{x}(t), \boldsymbol{u}(t), t), \\ \text{subject to} \quad & \dot{\boldsymbol{x}}(t) = \textcolor{#7d6cc4}{f}(\boldsymbol{x}(t), \boldsymbol{u}(t), t), \\ & \boldsymbol{x}(t_{0}) = \boldsymbol{x}_{0}, \quad \boldsymbol{x}(t_{f}) = \boldsymbol{x}_{f}, \\ & \boldsymbol{u}(t) \in \textcolor{#7d6cc4}{\mathcal{U}}, \quad \boldsymbol{x}(t) \in \textcolor{#7d6cc4}{\mathcal{X}}, \quad t_{0} \leq t \leq t_{f}. \end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{u}(t)} &\quad \textcolor{#3078db}{\textbf{control sequence}\text{: the unknown, a function of time}}
\\ \textcolor{#168874}{J} &\quad \textcolor{#168874}{\textbf{cost functional}\text{: the score to minimize}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: the model of Chapter 1}}
\\ \textcolor{#7d6cc4}{\mathcal{U}} &\quad \textcolor{#7d6cc4}{\textbf{allowed controls}\text{: for example actuator limits}}
\\ \textcolor{#7d6cc4}{\mathcal{X}} &\quad \textcolor{#7d6cc4}{\textbf{allowed states}\text{: for example positions on the track}}
\end{aligned}
```

- $`\mathcal{X}`$: allowable set of states. $`\mathcal{U}`$: allowable set of controls.
- A state trajectory and a control sequence are admissible if they stay in $`\mathcal{X}`$ and $`\mathcal{U}`$ at all times.
- A solution does not always exist. A solution is not always unique. The goal is global optimality.

**Open-loop form.** The optimal control is a function of time for a given initial state.

```math
\textcolor{#3078db}{\boldsymbol{u}^{*}(t)} = \ell(\textcolor{#3078db}{\boldsymbol{x}(t_{0})}, t)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{u}^{*}(t)} &\quad \textcolor{#3078db}{\textbf{optimal control}\text{: fixed in advance for each time}}
\\ \textcolor{#3078db}{\boldsymbol{x}(t_{0})} &\quad \textcolor{#3078db}{\textbf{initial state}\text{: the only state that the plan uses}}
\end{aligned}
```

- Closed-loop tracking or receding-horizon re-optimization (Model Predictive Control) adds robustness.

### Indirect methods

**NOCs for an unconstrained problem** $`\text{minimize}_{\boldsymbol{x} \in \mathbb{R}^{n}} f(\boldsymbol{x})`$. Use them to filter candidate minimizers.

```math
\textcolor{#168874}{\nabla f}(\textcolor{#3078db}{\boldsymbol{x}^{*}}) = 0 \;\; \text{(first-order NOC)}, \qquad \textcolor{#168874}{\nabla^{2} f}(\boldsymbol{x}^{*}) \succeq 0 \;\; \text{(second-order NOC)}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\nabla f} &\quad \textcolor{#168874}{\textbf{gradient}\text{: slope of the cost in each direction}}
\\ \textcolor{#3078db}{\boldsymbol{x}^{*}} &\quad \textcolor{#3078db}{\textbf{local minimizer}\text{: the candidate point to test}}
\\ \textcolor{#168874}{\nabla^{2} f} &\quad \textcolor{#168874}{\textbf{Hessian}\text{: curvature of the cost in each direction}}
\end{aligned}
```

**Lagrange multiplier theorem** for $`\text{minimize } f(\boldsymbol{x})`$ subject to $`h_{i}(\boldsymbol{x}) = 0`$, $`i = 1, \ldots, m`$. Use it to find candidate minimizers under equality constraints.

```math
\textcolor{#168874}{\nabla f}(\boldsymbol{x}^{*}) + \sum_{i=1}^{m} \textcolor{#c05192}{\lambda_{i}^{*}}\textcolor{#7d6cc4}{\nabla h_{i}}(\boldsymbol{x}^{*}) = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\nabla f} &\quad \textcolor{#168874}{\textbf{cost gradient}\text{: direction of steepest cost increase}}
\\ \textcolor{#c05192}{\lambda_{i}^{*}} &\quad \textcolor{#c05192}{\textbf{Lagrange multiplier}\text{: weight of constraint }i}
\\ \textcolor{#7d6cc4}{\nabla h_{i}} &\quad \textcolor{#7d6cc4}{\textbf{constraint gradient}\text{: normal to the surface }h_{i} = 0}
\end{aligned}
```

The Lagrangian joins the cost and the constraints in one function. Its gradient in $`\boldsymbol{x}`$ gives the condition above. Its gradient in $`\boldsymbol{\lambda}`$ gives back the constraints.

```math
L(\boldsymbol{x}, \boldsymbol{\lambda}) := \textcolor{#168874}{f(\boldsymbol{x})} + \sum_{i=1}^{m}\textcolor{#c05192}{\lambda_{i}}\textcolor{#7d6cc4}{h_{i}(\boldsymbol{x})}, \qquad \nabla_{\boldsymbol{x}}L(\boldsymbol{x}^{*}, \boldsymbol{\lambda}^{*}) = 0, \qquad \nabla_{\boldsymbol{\lambda}}L(\boldsymbol{x}^{*}, \boldsymbol{\lambda}^{*}) = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{f(\boldsymbol{x})} &\quad \textcolor{#168874}{\textbf{cost}\text{: the function to minimize}}
\\ \textcolor{#c05192}{\lambda_{i}} &\quad \textcolor{#c05192}{\textbf{Lagrange multiplier}\text{: weight of constraint }i}
\\ \textcolor{#7d6cc4}{h_{i}(\boldsymbol{x})} &\quad \textcolor{#7d6cc4}{\textbf{constraint}\text{: zero at each feasible point}}
\end{aligned}
```

- $`\lambda_{i}^{*}`$: Lagrange multipliers. The constraint gradients must be linearly independent at $`\boldsymbol{x}^{*}`$.
- The system has $`n + m`$ equations and $`n + m`$ unknowns.

**Hamiltonian.** It is the analog of the Lagrangian for the infinite-dimensional problem.

```math
H(\boldsymbol{x}(t), \boldsymbol{u}(t), \boldsymbol{p}(t), t) := \textcolor{#168874}{g}(\boldsymbol{x}(t), \boldsymbol{u}(t), t) + \textcolor{#c05192}{\boldsymbol{p}(t)}^{\top}\textcolor{#7d6cc4}{f}(\boldsymbol{x}(t), \boldsymbol{u}(t), t)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{g} &\quad \textcolor{#168874}{\textbf{running cost}\text{: the integrand of the cost functional}}
\\ \textcolor{#c05192}{\boldsymbol{p}(t)} &\quad \textcolor{#c05192}{\textbf{costate}\text{: weight of each state equation}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: rate of change of the state}}
\end{aligned}
```

- $`\boldsymbol{p}(t) \in \mathbb{R}^{n}`$: costate vector.

**Pontryagin's Minimum Principle (PMP).** Use it to get the NOCs of the optimal control problem.

```math
\begin{aligned} \textcolor{#3078db}{\dot{\boldsymbol{x}}^{*}(t)} &= \frac{\partial H}{\partial \boldsymbol{p}}(\boldsymbol{x}^{*}(t), \boldsymbol{u}^{*}(t), \boldsymbol{p}^{*}(t), t), \\ \textcolor{#c05192}{\dot{\boldsymbol{p}}^{*}(t)} &= -\frac{\partial H}{\partial \boldsymbol{x}}(\boldsymbol{x}^{*}(t), \boldsymbol{u}^{*}(t), \boldsymbol{p}^{*}(t), t), \\ \textcolor{#3078db}{\boldsymbol{u}^{*}(t)} &= \arg\min_{\boldsymbol{u} \in \textcolor{#7d6cc4}{\mathcal{U}}} H(\boldsymbol{x}^{*}(t), \boldsymbol{u}, \boldsymbol{p}^{*}(t), t). \end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{\boldsymbol{x}}^{*}(t)} &\quad \textcolor{#3078db}{\textbf{state rate}\text{: equals }f\text{, because }\partial H / \partial \boldsymbol{p} = f}
\\ \textcolor{#c05192}{\dot{\boldsymbol{p}}^{*}(t)} &\quad \textcolor{#c05192}{\textbf{costate rate}\text{: minus the slope of }H\text{ in }\boldsymbol{x}}
\\ \textcolor{#3078db}{\boldsymbol{u}^{*}(t)} &\quad \textcolor{#3078db}{\textbf{optimal control}\text{: minimizes }H\text{ at each instant}}
\\ \textcolor{#7d6cc4}{\mathcal{U}} &\quad \textcolor{#7d6cc4}{\textbf{allowed controls}\text{: for example actuator limits}}
\end{aligned}
```

Boundary conditions, with $`\delta\boldsymbol{x}_{f}`$ and $`\delta t_{f}`$ the variations of the final state and time:

```math
\left[\textcolor{#168874}{\frac{\partial h}{\partial \boldsymbol{x}}}(\boldsymbol{x}^{*}(t_{f}), t_{f}) - \textcolor{#c05192}{\boldsymbol{p}^{*}(t_{f})}\right]^{\top}\textcolor{#bd601c}{\delta\boldsymbol{x}_{f}} + \left[H(\boldsymbol{x}^{*}(t_{f}), \boldsymbol{u}^{*}(t_{f}), \boldsymbol{p}^{*}(t_{f}), t_{f}) + \textcolor{#168874}{\frac{\partial h}{\partial t}}(\boldsymbol{x}^{*}(t_{f}), t_{f})\right]\textcolor{#bd601c}{\delta t_{f}} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\tfrac{\partial h}{\partial \boldsymbol{x}}} &\quad \textcolor{#168874}{\textbf{terminal cost slope}\text{: change of }h\text{ with the final state}}
\\ \textcolor{#c05192}{\boldsymbol{p}^{*}(t_{f})} &\quad \textcolor{#c05192}{\textbf{final costate}\text{: equals }\tfrac{\partial h}{\partial \boldsymbol{x}}\text{ for a free final state}}
\\ \textcolor{#bd601c}{\delta\boldsymbol{x}_{f}} &\quad \textcolor{#bd601c}{\textbf{final state variation}\text{: zero for a fixed final state}}
\\ \textcolor{#168874}{\tfrac{\partial h}{\partial t}} &\quad \textcolor{#168874}{\textbf{terminal cost rate}\text{: change of }h\text{ with the final time}}
\\ \textcolor{#bd601c}{\delta t_{f}} &\quad \textcolor{#bd601c}{\textbf{final time variation}\text{: zero for a fixed final time}}
\end{aligned}
```

- The conditions are $`2n`$ first-order ODEs and $`m`$ algebraic equations.
- The initial state fixes $`n`$ constants. The boundary conditions fix the other $`n`$, or $`n + 1`$ for a free final time.

| Case | Boundary condition at $`t_{f}`$ |
|---|---|
| Fixed final time, fixed final state | $`\boldsymbol{x}^{*}(t_{f}) = \boldsymbol{x}_{f}`$ |
| Fixed final time, free final state | $`\frac{\partial h}{\partial \boldsymbol{x}}(\boldsymbol{x}^{*}(t_{f}), t_{f}) - \boldsymbol{p}^{*}(t_{f}) = 0`$ |
| Free final time, fixed final state | $`H(\boldsymbol{x}^{*}(t_{f}), \boldsymbol{u}^{*}(t_{f}), \boldsymbol{p}^{*}(t_{f}), t_{f}) + \frac{\partial h}{\partial t}(\boldsymbol{x}^{*}(t_{f}), t_{f}) = 0`$ |
| Free final time, free final state | Both conditions: $`n`$ equations and 1 equation. |

**TPBVP standard form.** Solvers such as SciPy `solve_bvp` require it.

```math
\dot{\boldsymbol{z}} = \textcolor{#7d6cc4}{g}(\textcolor{#3078db}{\boldsymbol{z}}, t), \qquad \textcolor{#7d6cc4}{l}(\boldsymbol{z}(t_{0}), \boldsymbol{z}(t_{f})) = 0
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{dynamics of }\boldsymbol{z}\text{: here }g\text{ is not the running cost}}
\\ \textcolor{#3078db}{\boldsymbol{z}} &\quad \textcolor{#3078db}{\textbf{unknowns}\text{: states and costates in one vector}}
\\ \textcolor{#7d6cc4}{l} &\quad \textcolor{#7d6cc4}{\textbf{boundary function}\text{: zero when both end conditions hold}}
\end{aligned}
```

- $`\boldsymbol{z}(t)`$: the unknown functions (states and costates). $`l`$: the two-point boundary constraints.
- Shooting solvers guess the unknown boundary values. Collocation solvers are more robust.

**Procedure: indirect method with `solve_bvp`.**

1. Write the Hamiltonian $`H`$.
2. Derive the state equation, the costate equation and the minimum condition.
3. Solve the minimum condition for $`\boldsymbol{u}^{*}`$ as a function of state and costate.
4. Select the boundary conditions from the table above.
5. Write the conditions in the standard form.
6. Give `solve_bvp` the function `g`, the function `l`, a time mesh and an initial guess.

**Time scaling for a free final time.** Use it to bring a free-final-time problem into the standard form.

1. Define the scaled time $`\tau = t / t_{f}`$ on the interval $`[0, 1]`$.
2. Multiply each time derivative by $`t_{f}`$ (chain rule).
3. Replace $`t_{f}`$ with an auxiliary state $`r`$ with $`\dot{r} = 0`$.

**Example: double integrator with free final time.** $`\ddot{x} = u`$, $`x(0) = 10`$, $`\dot{x}(0) = 0`$, $`x(t_{f}) = 0`$, $`\dot{x}(t_{f}) = 0`$. The state vector has $`x_{1} = x`$ and $`x_{2} = \dot{x}`$.

```math
J(x, u) = \frac{1}{2}\textcolor{#c05192}{\alpha} t_{f}^{2} + \int_{0}^{t_{f}} \frac{1}{2}\textcolor{#c05192}{\beta} u^{2}(t)\,dt, \qquad H = \frac{1}{2}\beta u^{2} + p_{1}x_{2} + p_{2}u, \qquad \textcolor{#3078db}{u^{*}} = -\frac{1}{\beta}\textcolor{#c05192}{p_{2}^{*}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{time weight}\text{: price of a longer maneuver}}
\\ \textcolor{#c05192}{\beta} &\quad \textcolor{#c05192}{\textbf{effort weight}\text{: price of control effort}}
\\ \textcolor{#3078db}{u^{*}} &\quad \textcolor{#3078db}{\textbf{optimal control}\text{: solves }\partial H / \partial u = 0}
\\ \textcolor{#c05192}{p_{2}^{*}} &\quad \textcolor{#c05192}{\textbf{second costate}\text{: weight of }\dot{x}_{2} = u}
\end{aligned}
```

- Costate equations: $`\dot{p}_{1}^{*} = 0`$, $`\dot{p}_{2}^{*} = -p_{1}^{*}`$.
- After time scaling: $`H = \frac{1}{2}\beta r u^{2} + p_{1} r x_{2} + p_{2} r u`$.

### Direct methods

**Forward Euler transcription.** The state and the control are constant on each interval $`[t_{i}, t_{i+1})`$ (zero-order hold).

```math
\textcolor{#3078db}{\boldsymbol{x}_{i+1}} \approx \boldsymbol{x}_{i} + \textcolor{#c05192}{h_{i}}\textcolor{#7d6cc4}{f}(\boldsymbol{x}_{i}, \textcolor{#3078db}{\boldsymbol{u}_{i}}), \qquad h_{i} = t_{i+1} - t_{i}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_{i+1}} &\quad \textcolor{#3078db}{\textbf{next state}\text{: one step after }\boldsymbol{x}_{i}}
\\ \textcolor{#c05192}{h_{i}} &\quad \textcolor{#c05192}{\textbf{step size}\text{: length of interval }i}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{dynamics}\text{: state rate at the start of the step}}
\\ \textcolor{#3078db}{\boldsymbol{u}_{i}} &\quad \textcolor{#3078db}{\textbf{control}\text{: constant over the interval}}
\end{aligned}
```

**Zermelo's problem.** A boat with constant speed $`v`$ and heading $`u(t)`$ crosses a river from $`(0, 0)`$ to $`(M, \ell)`$.

```math
\begin{aligned} \underset{\textcolor{#3078db}{u(t)}}{\text{minimize}} \quad & \textcolor{#168874}{\int_{0}^{t_{f}} u(t)^{2}\,dt}, \\ \text{subject to} \quad & \dot{x}(t) = \textcolor{#7d6cc4}{v}\cos(u(t)) + \textcolor{#7d6cc4}{\text{flow}(y(t))}, \quad \dot{y}(t) = v\sin(u(t)), \\ & (x(0), y(0)) = (0, 0), \quad (x(t_{f}), y(t_{f})) = \textcolor{#168874}{(M, \ell)}, \quad \lvert u(t) \rvert \leq \textcolor{#7d6cc4}{u_{\max}}. \end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{u(t)} &\quad \textcolor{#3078db}{\textbf{heading}\text{: the control, an angle}}
\\ \textcolor{#168874}{\textstyle\int_{0}^{t_{f}} u(t)^{2}\,dt} &\quad \textcolor{#168874}{\textbf{control effort}\text{: the cost to minimize}}
\\ \textcolor{#7d6cc4}{v} &\quad \textcolor{#7d6cc4}{\textbf{boat speed}\text{: constant, relative to the water}}
\\ \textcolor{#7d6cc4}{\text{flow}(y(t))} &\quad \textcolor{#7d6cc4}{\textbf{river current}\text{: pushes along }x\text{, depends on }y}
\\ \textcolor{#168874}{(M, \ell)} &\quad \textcolor{#168874}{\textbf{target point}\text{: }M\text{ along the river, }\ell\text{ across}}
\\ \textcolor{#7d6cc4}{u_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{heading limit}\text{: largest allowed angle}}
\end{aligned}
```

**Direct collocation (state and control parameterization).** Use it when state constraints are important. Each Euler step becomes an equality constraint.

```math
\begin{aligned} \underset{\textcolor{#3078db}{(x, y, u)}}{\text{minimize}} \quad & \textcolor{#168874}{\sum_{i=0}^{N-1} h_{i}u_{i}^{2}}, \\ \text{subject to} \quad & x_{i+1} = x_{i} + h_{i}(v\cos(u_{i}) + \text{flow}(y_{i})), \quad i = 0, \ldots, N-1, \\ & y_{i+1} = y_{i} + h_{i}v\sin(u_{i}), \quad i = 0, \ldots, N-1, \\ & (x_{0}, y_{0}) = (0, 0), \quad (x_{N}, y_{N}) = \textcolor{#168874}{(M, \ell)}, \quad \lvert u_{i} \rvert \leq \textcolor{#7d6cc4}{u_{\max}}. \end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{(x, y, u)} &\quad \textcolor{#3078db}{\textbf{decision variables}\text{: all states and all controls}}
\\ \textcolor{#168874}{\textstyle\sum_{i=0}^{N-1} h_{i}u_{i}^{2}} &\quad \textcolor{#168874}{\textbf{cost}\text{: Euler sum of the control effort}}
\\ \textcolor{#168874}{(M, \ell)} &\quad \textcolor{#168874}{\textbf{target point}\text{: reached at the last grid point}}
\\ \textcolor{#7d6cc4}{u_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{heading limit}\text{: bound at each grid point}}
\end{aligned}
```

1. Stack all $`x_{i}`$, $`y_{i}`$ and $`u_{i}`$ into one decision vector.
2. Write the cost as a function of the decision vector.
3. Write the dynamics and the boundary conditions as equality constraints.
4. Set bounds on the states and the controls.
5. Call the NLP solver (`scipy.optimize.minimize`) with an initial guess.

**Direct shooting (control parameterization).** Use it when the dynamics are complex or come from a black-box simulator.

```math
\underset{\textcolor{#3078db}{u}}{\text{minimize}} \; \textcolor{#168874}{\sum_{i=0}^{N-1} h_{i}u_{i}^{2}} \quad \text{subject to} \quad \textcolor{#3078db}{(x_{N}, y_{N})} = (M, \ell), \quad \lvert u_{i} \rvert \leq \textcolor{#7d6cc4}{u_{\max}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{u} &\quad \textcolor{#3078db}{\textbf{decision variables}\text{: the controls only}}
\\ \textcolor{#168874}{\textstyle\sum_{i=0}^{N-1} h_{i}u_{i}^{2}} &\quad \textcolor{#168874}{\textbf{cost}\text{: the same Euler sum}}
\\ \textcolor{#3078db}{(x_{N}, y_{N})} &\quad \textcolor{#3078db}{\textbf{final position}\text{: simulated from the controls}}
\\ \textcolor{#7d6cc4}{u_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{heading limit}\text{: bound on each control}}
\end{aligned}
```

The same Euler recursion gives the states $`x_{i+1}`$ and $`y_{i+1}`$. They are not decision variables.

1. Take the controls $`u_{0}, \ldots, u_{N-1}`$ as the decision vector.
2. Simulate the dynamics forward from the initial state.
3. Compute the cost and the state constraints from the simulated states.
4. Call the NLP solver with bounds on the controls.

| Property | Direct shooting | Direct collocation |
|---|---|---|
| Decision variables | Controls only | States and controls |
| Problem size | Smaller | Much larger |
| Dynamics | Exact, up to the accuracy of the integrator | Algebraic equality constraints |
| State constraints | Difficult to enforce | Imposed directly |
| Weak point | Integration errors accumulate. Possible instability or infeasibility. | Higher cost. More sensitive to the initial guess. |

### Differentially flat systems

**Differential flatness.** The system $`\dot{\boldsymbol{x}}(t) = f(\boldsymbol{x}(t), \boldsymbol{u}(t))`$ is differentially flat if a function $`\alpha`$ exists with:

```math
\textcolor{#3078db}{\boldsymbol{z}} = \textcolor{#7d6cc4}{\alpha}(\boldsymbol{x}, \boldsymbol{u}, \dot{\boldsymbol{u}}, \ldots, \boldsymbol{u}^{(a)}), \qquad \boldsymbol{x} = \textcolor{#7d6cc4}{\beta}(\boldsymbol{z}, \dot{\boldsymbol{z}}, \ldots, \boldsymbol{z}^{(b)}), \qquad \boldsymbol{u} = \textcolor{#7d6cc4}{\gamma}(\boldsymbol{z}, \dot{\boldsymbol{z}}, \ldots, \boldsymbol{z}^{(c)})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{z}} &\quad \textcolor{#3078db}{\textbf{flat output}\text{: the signal that you plan}}
\\ \textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{flat output map}\text{: from the state, the input and its derivatives}}
\\ \textcolor{#7d6cc4}{\beta} &\quad \textcolor{#7d6cc4}{\textbf{state map}\text{: algebraic, no integration of the dynamics}}
\\ \textcolor{#7d6cc4}{\gamma} &\quad \textcolor{#7d6cc4}{\textbf{input map}\text{: algebraic, no integration of the dynamics}}
\end{aligned}
```

- $`\boldsymbol{z} \in \mathbb{R}^{m}`$: flat output, with the same dimension as $`\boldsymbol{u}`$.
- The flat output fixes states and inputs with no integration of the dynamics.
- The result is a feasible trajectory. It can be slightly sub-optimal.

**Kinematic car.** Its flat outputs are $`(x, y)`$. They give the heading, the speed and the steering angle with no integration.

```math
\textcolor{#3078db}{\theta} = \tan^{-1}\left(\frac{\dot{y}}{\dot{x}}\right), \qquad \textcolor{#3078db}{v} = \frac{\dot{x}}{\cos\theta} \;\text{or}\; v = \frac{\dot{y}}{\sin\theta}, \qquad \textcolor{#3078db}{\phi} = \tan^{-1}\left(\frac{\textcolor{#7d6cc4}{L}\dot{\theta}}{v}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{heading}\text{: direction of the planned velocity}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speed}\text{: from either velocity component}}
\\ \textcolor{#3078db}{\phi} &\quad \textcolor{#3078db}{\textbf{steering angle}\text{: from the turn rate and the speed}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{wheelbase}\text{: distance between the axles}}
\end{aligned}
```

**Trajectory parameterization.** $`\psi_{i}(t)`$: smooth basis functions, for example $`1, t, t^{2}`$. $`\alpha_{i}^{[j]}`$: coefficients. The planner then solves for the coefficients, not for whole curves.

```math
\textcolor{#3078db}{z_{j}(t)} = \sum_{i=1}^{\textcolor{#7d6cc4}{N}}\textcolor{#3078db}{\alpha_{i}^{[j]}}\textcolor{#7d6cc4}{\psi_{i}(t)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{z_{j}(t)} &\quad \textcolor{#3078db}{\textbf{flat output}\text{: component }j\text{, a smooth curve}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{number of terms}\text{: more terms give more freedom}}
\\ \textcolor{#3078db}{\alpha_{i}^{[j]}} &\quad \textcolor{#3078db}{\textbf{coefficients}\text{: the unknown numbers of the plan}}
\\ \textcolor{#7d6cc4}{\psi_{i}(t)} &\quad \textcolor{#7d6cc4}{\textbf{basis functions}\text{: fixed smooth shapes such as }1, t, t^{2}}
\end{aligned}
```

**Boundary conditions as a linear system.** $`z_{j}`$ is linear in the coefficients, so each derivative is linear too.

```math
\textcolor{#7d6cc4}{\begin{bmatrix} \psi_{1}(0) & \ldots & \psi_{N}(0) \\ \vdots & & \vdots \\ \psi_{1}^{(q)}(0) & \ldots & \psi_{N}^{(q)}(0) \\ \psi_{1}(t_{f}) & \ldots & \psi_{N}(t_{f}) \\ \vdots & & \vdots \\ \psi_{1}^{(q)}(t_{f}) & \ldots & \psi_{N}^{(q)}(t_{f}) \end{bmatrix}}\textcolor{#3078db}{\begin{bmatrix} \alpha_{1}^{[j]} \\ \vdots \\ \alpha_{N}^{[j]} \end{bmatrix}} = \textcolor{#168874}{\begin{bmatrix} z_{j}(0) \\ \vdots \\ z_{j}^{(q)}(0) \\ z_{j}(t_{f}) \\ \vdots \\ z_{j}^{(q)}(t_{f}) \end{bmatrix}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\psi_{i}^{(k)}(0),\ \psi_{i}^{(k)}(t_{f})} &\quad \textcolor{#7d6cc4}{\textbf{basis matrix}\text{: derivative }k \le q\text{ of each }\psi_{i}\text{ at both ends}}
\\ \textcolor{#3078db}{\alpha_{i}^{[j]}} &\quad \textcolor{#3078db}{\textbf{coefficients}\text{: the unknowns of flat output }j}
\\ \textcolor{#168874}{z_{j}^{(k)}(0),\ z_{j}^{(k)}(t_{f})} &\quad \textcolor{#168874}{\textbf{boundary values}\text{: given by the start and goal states}}
\end{aligned}
```

- Waypoints add more rows. Too many rows make the system overdetermined. Then add basis functions.

**Time scaling for inequality constraints.** A path parameter $`s(t)`$ separates the geometric path from its timing.

```math
\boldsymbol{x}(t) = \boldsymbol{x}(\textcolor{#3078db}{s(t)}), \qquad s(0) = s_{0}, \quad s(t_{f}) = s_{f}, \quad \textcolor{#3078db}{\dot{s}(t)} > 0
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{s(t)} &\quad \textcolor{#3078db}{\textbf{timing law}\text{: progress along the path at time }t}
\\ \textcolor{#3078db}{\dot{s}(t)} &\quad \textcolor{#3078db}{\textbf{path speed}\text{: positive, so the motion never turns back}}
\end{aligned}
```

**Scalar example.** Straight path $`x(s) = x_{0} + s(x_{f} - x_{0})`$ with a cubic timing law and duration $`T`$:

```math
\textcolor{#3078db}{s(t)} = \frac{3}{T^{2}}t^{2} - \frac{2}{T^{3}}t^{3}, \qquad \lvert\dot{x}\rvert \leq \textcolor{#7d6cc4}{\dot{x}_{\max}} \;\Longrightarrow\; \textcolor{#7d6cc4}{T} \geq \frac{3\textcolor{#7d6cc4}{(x_{f} - x_{0})}}{2\dot{x}_{\max}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{s(t)} &\quad \textcolor{#3078db}{\textbf{cubic timing law}\text{: from 0 at }t = 0\text{ to 1 at }t = T}
\\ \textcolor{#7d6cc4}{\dot{x}_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{speed limit}\text{: largest allowed }\lvert\dot{x}\rvert}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{duration}\text{: the bound gives the shortest safe }T}
\\ \textcolor{#7d6cc4}{(x_{f} - x_{0})} &\quad \textcolor{#7d6cc4}{\textbf{distance}\text{: from start to goal}}
\end{aligned}
```

**Time scaling for kinematic models** $`\dot{\boldsymbol{x}}(t) = G(\boldsymbol{x}(t))\boldsymbol{u}(t)`$. Use it to change the speed along a path and keep its shape.

```math
\frac{d\boldsymbol{x}(s)}{ds} = \textcolor{#7d6cc4}{G}(\boldsymbol{x}(s))\textcolor{#3078db}{\boldsymbol{u}_{g}(s)}, \qquad \boldsymbol{u}_{g}(s) = \frac{\boldsymbol{u}(t)}{\dot{s}(t)}, \qquad \boldsymbol{u}(t) = \textcolor{#3078db}{\dot{s}(t)}\boldsymbol{u}_{g}(s)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{G} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: maps controls to state rates}}
\\ \textcolor{#3078db}{\boldsymbol{u}_{g}(s)} &\quad \textcolor{#3078db}{\textbf{geometric control}\text{: fixes the path, not the timing}}
\\ \textcolor{#3078db}{\dot{s}(t)} &\quad \textcolor{#3078db}{\textbf{path speed}\text{: scales the geometric control in time}}
\end{aligned}
```

1. Select a path parameter $`s`$, for example the arc-length $`s(t) = \int_{0}^{t} v(\tau)\,d\tau`$.
2. Compute $`s(t)`$ for the original trajectory and the interval $`[s_{0}, s_{f}]`$.
3. Compute the geometric control $`\boldsymbol{u}_{g}(s) = \boldsymbol{u}(s(t)) / \dot{s}(t)`$.
4. Define a new timing law $`\tilde{s}(t)`$ on $`[0, \tilde{t}_{f}]`$ with $`\dot{\tilde{s}}(t) \gt0`$, $`\tilde{s}(0) = s_{0}`$ and $`\tilde{s}(\tilde{t}_{f}) = s_{f}`$.
5. Compute the new controls $`\tilde{\boldsymbol{u}}(t) = \boldsymbol{u}_{g}(\tilde{s}(t))\,\dot{\tilde{s}}(t)`$.

**Unicycle with arc-length.** $`v_{g}(s) = 1`$ and $`\omega_{g}(s) = \frac{\omega(s)}{v(s)}`$. For a new speed profile $`\tilde{v}(\tilde{s})`$:

```math
\textcolor{#3078db}{\tilde{\omega}(\tilde{s})} = \textcolor{#3078db}{\frac{\omega(\tilde{s})}{v(\tilde{s})}}\tilde{v}(\tilde{s}), \qquad \textcolor{#3078db}{\tau(s)} = \int_{0}^{s}\frac{1}{\tilde{v}(s')}\,ds'
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tilde{\omega}(\tilde{s})} &\quad \textcolor{#3078db}{\textbf{new turn rate}\text{: matches the new speed profile}}
\\ \textcolor{#3078db}{\tfrac{\omega(\tilde{s})}{v(\tilde{s})}} &\quad \textcolor{#3078db}{\textbf{geometric turn rate}\text{: turn per unit length, kept fixed}}
\\ \textcolor{#3078db}{\tau(s)} &\quad \textcolor{#3078db}{\textbf{new time}\text{: when the robot reaches arc length }s}
\end{aligned}
```

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| Optimal control problem | An admissible optimal control exists. | A solution does not always exist. More than one solution can exist. |
| Minimum-time cost | Only the final time matters. | The solution runs at the actuator and state limits. The motion is not smooth. |
| Open-loop control | The model is exact and no disturbance acts. | It has no feedback. Add closed-loop tracking or receding-horizon re-optimization. |
| First-order and second-order NOCs | $`f \in C^{1}`$ or $`f \in C^{2}`$. | The conditions are necessary only. They filter candidates. |
| Lagrange multiplier theorem | The constraint gradients are linearly independent. Equality constraints only. | The chapter does not treat inequality constraints here. See Bertsekas (2016). |
| PMP | The analyst can derive and solve the NOCs. | The TPBVP is hard for complex nonlinear dynamics or large systems. |
| Shooting solver for a TPBVP | The guess of the unknown boundary values is good. | Numerical instability on long time horizons. Convergence depends strongly on the initial guess. |
| Direct shooting | State constraints are not critical. | State constraints are hard to enforce. Integration errors accumulate. |
| Direct collocation | A larger nonlinear program is affordable. | Higher cost. The solver is more sensitive to the initial guess. |
| Differential flatness | The system has flat outputs. Strict optimality is not necessary. | The trajectory is feasible but can be sub-optimal. |
| Basis function parameterization | The matrix has enough columns and full column rank. | Too many constraints give no feasible solution. Add basis functions at more cost. |
| Time scaling | $`\dot{s}(t) \gt0`$, and a control for the new timing exists. | For general systems time scaling is more complex. It is direct for models $`\dot{\boldsymbol{x}} = G(\boldsymbol{x})\boldsymbol{u}`$. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Hierarchy of layers | Judgment: the PPO policy and the ACT policy merge trajectory optimization and control into one network. | Draw Figure 2.1 for our stack. Mark which layer each of our scripts replaces. |
| Cost functional (running and terminal cost) | Judgment: the reward of `SO101PickCube` in `mujoco_playground/tasks/manipulation/pick_cube/` is a negative running cost. `compute_reward` in `robot_control_mdps/exercises/ex3.py`. | List the reward terms. Mark each as running cost or terminal cost. |
| Control and state constraints | `ACTION_CLIP_MIN`, `ACTION_CLIP_MAX` and `action_clip=(-1.0, 1.0)` in the SO-101 task. `process_action` with `jnt_range` in `ex3.py`. | Check that the same limits apply in training, in `--mode=sim` and in `--mode=real`. |
| Open-loop control | Judgment: an ACT action chunk is a short open-loop control sequence. Replay of a teleoperated episode is open-loop. | Replay one recorded episode open-loop in simulation. Observe the drift with no feedback. |
| Receding-horizon re-optimization | Judgment: ACT predicts a new action chunk before the old chunk ends. | Vary the number of executed actions per chunk in `physicalai` or LeRobot. Compare success rates. |
| Zero-order hold | Judgment: the policy action stays constant for `control_timestep` (0.1 s in the SO-101 vision task). | Count the simulation steps per control step in the environment config. |
| Direct shooting with a black-box simulator | Not used directly in PPO training. Judgment: MuJoCo rollouts make shooting the natural baseline. | Optional: optimize a control sequence for a reach task by shooting through MuJoCo. Chapter 3 extends this to iLQR and MPC. |
| PMP, costate, TPBVP | Not used directly in the SO-101 RL or IL pipeline. | Use it as the theory base for LQR and iLQR in Chapter 3. |
| Basis function parameterization and boundary conditions | `generate_quintic_spline_waypoints` in `robot_control_mdps/exercises/ex2.py`, run by `robot_control_mdps/scripts/quintic_splines.py`. | Derive the quintic coefficients from the linear system with $`q = 2`$. Then implement the function. |
| Time scaling | Judgment: a scripted move of the real arm, for example to the hover pose before an episode. | Use $`T \geq \frac{3(x_{f} - x_{0})}{2\dot{x}_{\max}}`$ per joint to select a safe duration for a cubic move. |
| Differential flatness of car, unicycle, quadrotor | Not used directly. The chapter gives no flat output for a manipulator. | Use it for mobile robots and quadrotors. |

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| `ch02/tpbvp.ipynb` | Complete example. `solve_bvp` on a toy TPBVP in standard form (Algorithm 2.1). | 1 |
| `ch02/free_final_time_optimal_control.ipynb` | Complete example. PMP and time scaling for the double integrator with free final time. | 2 |
| `ch02/zermelos_problem.ipynb` | Complete example. Direct collocation and direct shooting on Zermelo's problem. Uses `zermelo.png`. | 3 |
| `ch02/differentially_flat_planar_quadrotor.ipynb` | Complete example. Flat-output trajectory generation for the planar quadrotor. Uses `ch02/utils.py`. | 4 |
| `ch02/exercises/unicycle_optimal_control.ipynb` | Problem 5. Hamiltonian, NOC ODE, boundary residual and Newton-Raphson single shooting in JAX. | 5 |

Problems 1 to 4 are hand-written: extremal curves, minimum control effort, Zermelo's ship, singular arc for Dubins' car.

Self-check questions:

1. What are the three components of an optimal control problem? Answer: a mathematical model, the physical constraints and a performance criterion.
2. What is the difference between indirect and direct methods? Answer: indirect methods optimize then discretize; direct methods discretize then optimize.
3. How many equations do the PMP conditions give? Answer: $`2n`$ first-order ODEs for state and costate, and $`m`$ algebraic equations for the control.
4. When is direct shooting better than direct collocation? Answer: with complex or black-box dynamics and non-critical state constraints, because the problem is smaller.
5. What does differential flatness remove from trajectory generation? Answer: the integration of the dynamics; the flat output and its derivatives give states and inputs.

## Further Reading

The local copy of the chapter gives full titles for Kirk and How only.

| Reference | The chapter recommends it for |
|---|---|
| Kirk (2004), "Optimal Control Theory: An Introduction", Dover | Indirect methods, calculus of variations, PMP (Chapter 5), general boundary conditions. |
| Bertsekas (2016) | Optimality conditions in finite-dimensional optimization. |
| How (2008), "Lecture Notes for Principles of Optimal Control" | The free-final-time example (Example 6.1). |
| Ascher and Russell (1981) | Reformulation of nonstandard boundary value problems into standard form. |
| Rao (2010) | Direct methods: transcription, collocation, shooting, nonlinear programming. |
| Kelly (2017) | Direct methods and modern optimization-based approaches. |
| Murray (2009) | Differential flatness and its use for trajectory generation. |
