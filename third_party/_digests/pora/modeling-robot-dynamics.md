# Modeling Robot Dynamics

Source: <https://porabook.com/book/modeling-robot-dynamics/>. Part I, Robot Motion Planning and Control. Chapter 1. Notebook folder: `third_party/pora-exercises/ch01/`.

## Core Idea

A robot is a dynamic agent. Its state changes with time.
The chapter gives one format for that change: the state space model $`\dot{\boldsymbol{x}} = f(\boldsymbol{x}, \boldsymbol{u})`$.
Kinematics and dynamics supply the function $`f`$.
Kinematics gives the motion limits from geometry. Dynamics gives the accelerations from forces and torques.
A numerical integrator then turns $`f`$ into a trajectory. This step is "simulation".
Mental model: state, input, $`f`$, integrator. Each simulator step and each RL environment step uses these four parts.

| Term | Meaning in this digest |
|---|---|
| state | The minimal set of variables $`\boldsymbol{x}`$ that fixes the future, given the input. |
| input | The control signal $`\boldsymbol{u}`$. |
| output | The measured variables $`\boldsymbol{y}`$. |
| configuration | The position of each point of the robot. The generalized coordinates $`\boldsymbol{q}`$ represent it. |
| kinematic model | A state space model that comes from the Pfaffian constraints only. |
| time step | The interval $`\Delta t`$ of one integration step. |

## Chapter Map

```mermaid
flowchart TD
    S11[1.1 State space model: state, input, output] --> T[1.1.1 Linear or nonlinear, time-invariant or time-varying]
    S11 --> H[1.1.2 Higher-order ODE to first-order form]
    S11 --> Q[1.2.1 Generalized coordinates q]
    Q --> KC[1.2.2 Kinematic constraints, Pfaffian form]
    KC --> HN[1.2.3 Holonomic and nonholonomic constraints]
    HN --> KM[1.2.4 Kinematic model: q_dot = G u]
    Q --> DM[1.2.5 Dynamics models: Newton-Euler, Lagrange]
    KC --> DM
    H --> DM
    KM --> W[1.3 Unicycle, differential drive, bicycle]
    W --> DE[Dynamic extension: integrator in front of an input]
    S11 --> IVP[1.4 Initial value problem]
    DM --> IVP
    W --> IVP
    IVP --> E[1.4.1 Euler]
    E --> M[1.4.2 Midpoint]
    M --> R[1.4.3 Runge-Kutta-4]
```

| Section | What it establishes |
|---|---|
| 1.1 State Space Models | The definitions of state, input, output, state equation and observation equation. |
| 1.1.1 Types of State Space Models | The classes: linear or nonlinear, time-invariant or time-varying. The standard linear form with $`A, B, C, D`$. |
| 1.1.2 Converting Higher-Order Models | The method to write an $`n`$-th order ODE as $`n`$ first-order ODEs. The double integrator is the example. |
| 1.2.1 Generalized Coordinates | The configuration $`\boldsymbol{q}`$ is only one part of the state. The state usually holds $`\boldsymbol{q}`$ and $`\dot{\boldsymbol{q}}`$. |
| 1.2.2 Kinematic Constraints | The general constraint form and the Pfaffian form. Examples: pendulum and rolling wheel. |
| 1.2.3 Holonomic and Nonholonomic Constraints | A holonomic constraint limits the configurations. A nonholonomic constraint limits only the velocities. |
| 1.2.4 Kinematic Models | The model $`\dot{\boldsymbol{q}} = G(\boldsymbol{q})\boldsymbol{u}`$ satisfies the Pfaffian constraints for each input. |
| 1.2.5 Dynamics Models | Newton's second law, Euler's equation, the Lagrangian and Lagrange's equations with constraints. Four pendulum derivations. |
| 1.3 Wheeled Robot Motion Models | The unicycle, differential drive and bicycle models. The dynamic extension of the unicycle. |
| 1.4 Simulating Robot Dynamics | Simulation is the approximate solution of an initial value problem. Euler, Midpoint and RK4 methods. |

## Key Results

### State space model

**State equation and observation equation.** Use them as the common format for each robot model.

```math
\textcolor{#3078db}{\dot{\boldsymbol{x}}} = \textcolor{#7d6cc4}{f}(\boldsymbol{x}(t), \textcolor{#3078db}{\boldsymbol{u}(t)}), \qquad \textcolor{#168874}{\boldsymbol{y}(t)} = \textcolor{#7d6cc4}{h}(\boldsymbol{x}(t), \boldsymbol{u}(t))
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{\boldsymbol{x}}} &\quad \textcolor{#3078db}{\textbf{state derivative}\text{: how fast the state changes}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{dynamics function}\text{: turns state and input into the state derivative}}
\\ \textcolor{#3078db}{\boldsymbol{u}(t)} &\quad \textcolor{#3078db}{\textbf{input}\text{: the control signal at time }t}
\\ \textcolor{#168874}{\boldsymbol{y}(t)} &\quad \textcolor{#168874}{\textbf{output}\text{: the variables that the sensors measure}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{output function}\text{: maps state and input to the output}}
\end{aligned}
```

- $`\boldsymbol{x} \in \mathbb{R}^{n}`$: state. $`\boldsymbol{u} \in \mathbb{R}^{m}`$: input. $`\boldsymbol{y} \in \mathbb{R}^{q}`$: output.
- $`f`$: dynamics function. $`h`$: function from state and input to output.
- The state is a sufficient statistic of the history of the system.
- State estimation is the inference of the state from the outputs.

**Standard linear form.** Use it when $`f`$ and $`h`$ are linear in $`\boldsymbol{x}`$ and $`\boldsymbol{u}`$, or after linearization.

```math
\dot{\boldsymbol{x}} = \textcolor{#7d6cc4}{A(t)}\boldsymbol{x} + \textcolor{#7d6cc4}{B(t)}\boldsymbol{u}, \qquad \boldsymbol{y} = \textcolor{#7d6cc4}{C(t)}\boldsymbol{x} + \textcolor{#7d6cc4}{D(t)}\boldsymbol{u}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A(t)} &\quad \textcolor{#7d6cc4}{\textbf{dynamics matrix}\text{: how the state drives its own derivative}}
\\ \textcolor{#7d6cc4}{B(t)} &\quad \textcolor{#7d6cc4}{\textbf{control matrix}\text{: how the input drives the state derivative}}
\\ \textcolor{#7d6cc4}{C(t)} &\quad \textcolor{#7d6cc4}{\textbf{output matrix}\text{: how the state appears in the output}}
\\ \textcolor{#7d6cc4}{D(t)} &\quad \textcolor{#7d6cc4}{\textbf{feed-forward matrix}\text{: the direct path from input to output}}
\end{aligned}
```

- $`A`$: dynamics matrix. $`B`$: control matrix. $`C`$: output or sensor matrix. $`D`$: direct or feed-forward matrix.
- A linear system satisfies the superposition principle.
- A time-invariant model has $`f`$ and $`h`$ with no explicit dependence on $`t`$.

**Higher-order ODE to state space form.** Use it for each model that Newton's second law gives.

```math
\textcolor{#3078db}{\theta^{(n)}} + \textcolor{#7d6cc4}{a_{n-1}}\theta^{(n-1)} + \ldots + a_{1}\dot{\theta} + \textcolor{#7d6cc4}{a_{0}}\theta = \textcolor{#3078db}{u}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\theta^{(n)}} &\quad \textcolor{#3078db}{\textbf{highest derivative}\text{: the }n\text{-th time derivative of }\theta}
\\ \textcolor{#7d6cc4}{a_{n-1}} &\quad \textcolor{#7d6cc4}{\textbf{coefficient}\text{: a constant factor on }\theta^{(n-1)}}
\\ \textcolor{#7d6cc4}{a_{0}} &\quad \textcolor{#7d6cc4}{\textbf{coefficient}\text{: a constant factor on }\theta\text{ itself}}
\\ \textcolor{#3078db}{u} &\quad \textcolor{#3078db}{\textbf{input}\text{: drives the highest derivative}}
\end{aligned}
```

1. Define the state $`\boldsymbol{x} := [\theta^{(n-1)}, \theta^{(n-2)}, \ldots, \theta]^{\top}`$.
2. Write $`\dot{x}_{1} = -a_{n-1}x_{1} - \ldots - a_{0}x_{n} + u`$.
3. Write $`\dot{x}_{i} = x_{i-1}`$ for $`i = 2, \ldots, n`$.

**Double integrator.** $`F = m\ddot{s}`$ with $`\boldsymbol{x} := [s, \dot{s}]^{\top}`$ and $`u = F`$:

```math
\dot{\boldsymbol{x}} = \begin{bmatrix} 0 & \textcolor{#7d6cc4}{1} \\ 0 & 0 \end{bmatrix}\textcolor{#3078db}{\boldsymbol{x}} + \begin{bmatrix} 0 \\ \textcolor{#7d6cc4}{\frac{1}{m}} \end{bmatrix}\textcolor{#3078db}{\boldsymbol{u}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{1} &\quad \textcolor{#7d6cc4}{\textbf{matrix entry}\text{: the position derivative equals the velocity}}
\\ \textcolor{#3078db}{\boldsymbol{x}} &\quad \textcolor{#3078db}{\textbf{state}\text{: position }s\text{ and velocity }\dot{s}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{m}} &\quad \textcolor{#7d6cc4}{\textbf{inverse mass}\text{: turns the force into acceleration}}
\\ \textcolor{#3078db}{\boldsymbol{u}} &\quad \textcolor{#3078db}{\textbf{input}\text{: the applied force }F}
\end{aligned}
```

### Kinematics

**Kinematic constraints and Pfaffian form.** Use the Pfaffian form when a constraint is linear in the generalized velocities.

```math
\textcolor{#7d6cc4}{\tilde{a}_{i}(\boldsymbol{q}, \dot{\boldsymbol{q}})} = 0, \qquad \textcolor{#7d6cc4}{\boldsymbol{a}_{i}^{\top}(\boldsymbol{q})}\textcolor{#3078db}{\dot{\boldsymbol{q}}} = 0, \qquad \textcolor{#7d6cc4}{A^{\top}(\boldsymbol{q})}\dot{\boldsymbol{q}} = \boldsymbol{0}, \qquad i = 1, \ldots, \textcolor{#7d6cc4}{k} < n_{g}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tilde{a}_{i}(\boldsymbol{q}, \dot{\boldsymbol{q}})} &\quad \textcolor{#7d6cc4}{\textbf{general constraint}\text{: links coordinates and velocities}}
\\ \textcolor{#7d6cc4}{\boldsymbol{a}_{i}^{\top}(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{Pfaffian vector}\text{: constraint }i\text{, linear in the velocities}}
\\ \textcolor{#3078db}{\dot{\boldsymbol{q}}} &\quad \textcolor{#3078db}{\textbf{generalized velocities}\text{: the time derivative of }\boldsymbol{q}}
\\ \textcolor{#7d6cc4}{A^{\top}(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{constraint matrix}\text{: all }k\text{ Pfaffian vectors as rows}}
\\ \textcolor{#7d6cc4}{k} &\quad \textcolor{#7d6cc4}{\textbf{number of constraints}\text{: fewer than the }n_{g}\text{ coordinates}}
\end{aligned}
```

- $`\boldsymbol{q} \in \mathbb{R}^{n_{g}}`$: generalized coordinates. $`k`$: number of constraints. $`A(\boldsymbol{q}) \in \mathbb{R}^{n_{g} \times k}`$.

**Holonomic constraint.** It has the form $`\tilde{a}_{i}(\boldsymbol{q}) = 0`$. Rigid links and joints of an arm give such constraints.

- $`k`$ holonomic constraints on $`n`$ coordinates leave $`n - k`$ dimensions of accessible configurations.
- The time derivative gives the Pfaffian form:

```math
\textcolor{#7d6cc4}{\frac{\partial \tilde{a}_{i}(\boldsymbol{q})}{\partial t}} = \textcolor{#7d6cc4}{\frac{\partial \tilde{a}_{i}(\boldsymbol{q})}{\partial \boldsymbol{q}}}\textcolor{#3078db}{\dot{\boldsymbol{q}}} = \textcolor{#7d6cc4}{\boldsymbol{a}_{i}^{\top}(\boldsymbol{q})}\dot{\boldsymbol{q}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{\partial \tilde{a}_{i}(\boldsymbol{q})}{\partial t}} &\quad \textcolor{#7d6cc4}{\textbf{constraint rate}\text{: zero, because the constraint holds at all times}}
\\ \textcolor{#7d6cc4}{\tfrac{\partial \tilde{a}_{i}(\boldsymbol{q})}{\partial \boldsymbol{q}}} &\quad \textcolor{#7d6cc4}{\textbf{constraint gradient}\text{: how the constraint changes with }\boldsymbol{q}}
\\ \textcolor{#3078db}{\dot{\boldsymbol{q}}} &\quad \textcolor{#3078db}{\textbf{generalized velocities}\text{: the time derivative of }\boldsymbol{q}}
\\ \textcolor{#7d6cc4}{\boldsymbol{a}_{i}^{\top}(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{Pfaffian vector}\text{: the same gradient, as a row}}
\end{aligned}
```

**Nonholonomic constraint.** It is a Pfaffian constraint with no integral of the form $`\tilde{a}_{i}(\boldsymbol{q}) = 0`$.

- It limits the motion between configurations. It does not limit the accessible configurations.
- The generalized velocities lie in the null space of $`A(\boldsymbol{q})^{\top}`$.

**Examples of constraints.**

| System | Coordinates | Constraint | Class |
|---|---|---|---|
| Pendulum | $`\boldsymbol{q} = [x, y]^{\top}`$ | $`x^{2} + y^{2} - L^{2} = 0`$, Pfaffian vector $`[2x \;\; 2y]`$ | Holonomic |
| Pendulum | $`\boldsymbol{q} = [\theta]`$ | None. $`x = L\sin\theta`$, $`y = -L\cos\theta`$. | No constraint |
| Rolling wheel | $`\boldsymbol{q} = [x, y, \theta]^{\top}`$ | $`\dot{x}\sin\theta - \dot{y}\cos\theta = 0`$ (no-slip) | Nonholonomic |

**Kinematic model.** Use it when you command velocities and the forces are not important.

```math
\dot{\boldsymbol{q}} = \textcolor{#7d6cc4}{G(\boldsymbol{q})}\textcolor{#3078db}{\boldsymbol{u}} = \sum_{i=1}^{\textcolor{#7d6cc4}{n-k}} \textcolor{#7d6cc4}{\boldsymbol{g}_{i}(\boldsymbol{q})}u_{i}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{G(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: maps the inputs to allowed velocities}}
\\ \textcolor{#3078db}{\boldsymbol{u}} &\quad \textcolor{#3078db}{\textbf{input}\text{: one entry for each degree of freedom}}
\\ \textcolor{#7d6cc4}{n-k} &\quad \textcolor{#7d6cc4}{\textbf{number of inputs}\text{: coordinates minus constraints}}
\\ \textcolor{#7d6cc4}{\boldsymbol{g}_{i}(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{motion mode}\text{: one allowed direction of motion}}
\end{aligned}
```

- The columns $`\boldsymbol{g}_{i}`$ of $`G(\boldsymbol{q})`$ span the null space of $`A^{\top}(\boldsymbol{q})`$.
- Thus $`A^{\top}(\boldsymbol{q})G(\boldsymbol{q})\boldsymbol{u} = 0`$ for each input.
- Each input is one degree of freedom.

### Dynamics

**Newton's second law and Euler's equation (Newton-Euler method).** Use them when you can list all forces and moments.

```math
\boldsymbol{F}(\boldsymbol{q}, \dot{\boldsymbol{q}}) = \textcolor{#7d6cc4}{m}\textcolor{#3078db}{\ddot{\boldsymbol{q}}}, \qquad \boldsymbol{M} = \textcolor{#3078db}{\dot{\boldsymbol{H}}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{m} &\quad \textcolor{#7d6cc4}{\textbf{mass}\text{: resists a change of velocity}}
\\ \textcolor{#3078db}{\ddot{\boldsymbol{q}}} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: the response to the total force }\boldsymbol{F}}
\\ \textcolor{#3078db}{\dot{\boldsymbol{H}}} &\quad \textcolor{#3078db}{\textbf{angular momentum rate}\text{: the response to the total moment }\boldsymbol{M}}
\end{aligned}
```

- $`m`$: mass. $`\boldsymbol{F}`$: total force. $`\boldsymbol{M}`$: total external moment. $`\boldsymbol{H}`$: angular momentum about the center of mass.
- A rigid body has three translational and three rotational degrees of freedom.
- Orientation parameterizations: rotation matrices, Euler angles, quaternions.

**Mass-spring-damper.** The chapter names joint compliance, actuator dynamics and contact as applications.

```math
\textcolor{#7d6cc4}{m}\ddot{x} + \textcolor{#7d6cc4}{c}\dot{x} + \textcolor{#7d6cc4}{k}\textcolor{#3078db}{x} = \textcolor{#3078db}{F_{\text{external}}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{m} &\quad \textcolor{#7d6cc4}{\textbf{mass}\text{: resists a change of velocity}}
\\ \textcolor{#7d6cc4}{c} &\quad \textcolor{#7d6cc4}{\textbf{damping coefficient}\text{: sets the force that resists velocity}}
\\ \textcolor{#7d6cc4}{k} &\quad \textcolor{#7d6cc4}{\textbf{spring coefficient}\text{: sets the force that resists displacement}}
\\ \textcolor{#3078db}{x} &\quad \textcolor{#3078db}{\textbf{displacement}\text{: offset from the equilibrium position}}
\\ \textcolor{#3078db}{F_{\text{external}}} &\quad \textcolor{#3078db}{\textbf{external input force}\text{: pushes the mass from outside}}
\end{aligned}
```

- $`k \gt0`$: spring coefficient. $`c \gt0`$: damping coefficient. $`x`$: displacement from equilibrium.

**Lagrange method.** Use it when energies are easier to write than forces.

```math
\textcolor{#7d6cc4}{L(\boldsymbol{q}, \dot{\boldsymbol{q}})} = \textcolor{#7d6cc4}{T(\boldsymbol{q}, \dot{\boldsymbol{q}})} - \textcolor{#7d6cc4}{V(\boldsymbol{q})}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{L(\boldsymbol{q}, \dot{\boldsymbol{q}})} &\quad \textcolor{#7d6cc4}{\textbf{Lagrangian}\text{: the equations of motion follow from it}}
\\ \textcolor{#7d6cc4}{T(\boldsymbol{q}, \dot{\boldsymbol{q}})} &\quad \textcolor{#7d6cc4}{\textbf{kinetic energy}\text{: the energy of the motion}}
\\ \textcolor{#7d6cc4}{V(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{potential energy}\text{: stored energy, such as from gravity}}
\end{aligned}
```

Without constraints, Lagrange's equations give one equation of motion for each coordinate.

```math
\frac{d}{dt}\left(\textcolor{#3078db}{\frac{\partial L}{\partial \dot{\boldsymbol{q}}_{j}}}\right) - \textcolor{#7d6cc4}{\frac{\partial L}{\partial \boldsymbol{q}_{j}}} = Q_{j}, \qquad j = 1, \ldots, \textcolor{#7d6cc4}{n_{g}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tfrac{\partial L}{\partial \dot{\boldsymbol{q}}_{j}}} &\quad \textcolor{#3078db}{\textbf{generalized momentum}\text{: mass times velocity for a point mass}}
\\ \textcolor{#7d6cc4}{\tfrac{\partial L}{\partial \boldsymbol{q}_{j}}} &\quad \textcolor{#7d6cc4}{\textbf{coordinate term}\text{: forces from the energies, such as gravity}}
\\ \textcolor{#7d6cc4}{n_{g}} &\quad \textcolor{#7d6cc4}{\textbf{number of coordinates}\text{: one equation for each coordinate}}
\end{aligned}
```

- $`T`$: kinetic energy. $`V`$: potential energy. $`Q_{j}`$: non-conservative generalized force.

**Lagrange's equations with Pfaffian constraints (standard non-holonomic form).** Use them when Pfaffian constraints limit the velocities. Each constraint adds one force with an unknown multiplier.

```math
\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{\boldsymbol{q}}_{j}}\right) - \frac{\partial L}{\partial \boldsymbol{q}_{j}} = Q_{j} + \sum_{i=1}^{k}\textcolor{#c05192}{\lambda_{i}}\textcolor{#7d6cc4}{a_{ij}(\boldsymbol{q})}, \qquad \textcolor{#7d6cc4}{\boldsymbol{a}_{i}^{\top}(\boldsymbol{q})}\dot{\boldsymbol{q}} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\lambda_{i}} &\quad \textcolor{#c05192}{\textbf{Lagrange multiplier}\text{: how strongly constraint }i\text{ acts}}
\\ \textcolor{#7d6cc4}{a_{ij}(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{constraint direction}\text{: entry }j\text{ of the Pfaffian vector }\boldsymbol{a}_{i}}
\\ \textcolor{#7d6cc4}{\boldsymbol{a}_{i}^{\top}(\boldsymbol{q})} &\quad \textcolor{#7d6cc4}{\textbf{Pfaffian vector}\text{: adds constraint }i\text{ as an extra equation}}
\end{aligned}
```

- $`\lambda_{i}`$: Lagrange multiplier. $`a_{ij}`$: the $`j`$-th component of $`\boldsymbol{a}_{i}(\boldsymbol{q})`$.
- The system has $`n_{g} + k`$ equations and $`n_{g} + k`$ unknowns.
- Independent coordinates on a holonomic system remove the constraint terms.

**Pendulum, four derivations.** The choice of coordinates sets the effort.

| Coordinates | Method | Result |
|---|---|---|
| Cartesian $`[x, y]`$ | Newton | $`\ddot{x} = \frac{1}{L^{2}}(gxy - xv^{2})`$, $`\ddot{y} = -\frac{1}{L^{2}}(gx^{2} + yv^{2})`$, $`v^{2} = \dot{x}^{2} + \dot{y}^{2}`$ |
| Cartesian $`[x, y]`$ | Lagrange, multiplier $`\lambda = \frac{m}{L^{2}}(gy - v^{2})`$ | The same two equations. |
| Angle $`\theta`$ | Euler, $`M = -mgL\sin\theta`$, $`H = mL^{2}\dot{\theta}`$ | $`\ddot{\theta} = -\frac{g}{L}\sin\theta`$ |
| Angle $`\theta`$ | Lagrange, $`T = \frac{1}{2}mL^{2}\dot{\theta}^{2}`$, $`V = -mgL\cos\theta`$ | $`\ddot{\theta} = -\frac{g}{L}\sin\theta`$ |

The angle coordinate needs no constraint and no multiplier. Gravity pulls the mass back toward the bottom.

```math
\textcolor{#3078db}{\ddot{\theta}} = -\frac{\textcolor{#7d6cc4}{g}}{\textcolor{#7d6cc4}{L}}\sin\textcolor{#3078db}{\theta}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\ddot{\theta}} &\quad \textcolor{#3078db}{\textbf{angular acceleration}\text{: the rate of change of }\dot{\theta}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravitational acceleration}\text{: pulls the mass down}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{rod length}\text{: a longer rod swings more slowly}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{angle}\text{: from the vertical, zero at the bottom}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/17_pendulum_dynamics.py`](../../../interactive_math/robotics/17_pendulum_dynamics.py).

### Wheeled robot models

**Unicycle model.** State $`[x, y, \theta]^{\top}`$, input $`[v, \omega]^{\top}`$ (forward speed, rotation rate). Use it when a simple and fast model of a wheeled robot is enough.

```math
\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} = \begin{bmatrix} \textcolor{#7d6cc4}{\cos\theta} & 0 \\ \textcolor{#7d6cc4}{\sin\theta} & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} \textcolor{#3078db}{v} \\ \textcolor{#3078db}{\omega} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\cos\theta} &\quad \textcolor{#7d6cc4}{\textbf{rolling direction}\text{: its }x\text{ component, from the heading }\theta}
\\ \textcolor{#7d6cc4}{\sin\theta} &\quad \textcolor{#7d6cc4}{\textbf{rolling direction}\text{: its }y\text{ component, from the heading }\theta}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{forward speed}\text{: moves the robot along its heading}}
\\ \textcolor{#3078db}{\omega} &\quad \textcolor{#3078db}{\textbf{rotation rate}\text{: turns the heading}}
\end{aligned}
```

**Differential drive model.** Inputs are the wheel rates $`\omega_{r}, \omega_{l}`$. $`r`$: wheel radius. $`L`$: axle width.
Motors set the wheel rates. The next two equations convert them into the unicycle inputs $`v`$ and $`\omega`$.

```math
v = \frac{\textcolor{#7d6cc4}{r}}{2}(\textcolor{#3078db}{\omega_{l} + \omega_{r}}), \qquad \omega = \frac{r}{\textcolor{#7d6cc4}{L}}(\textcolor{#3078db}{\omega_{r} - \omega_{l}})
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{r} &\quad \textcolor{#7d6cc4}{\textbf{wheel radius}\text{: turns a wheel rate into a ground speed}}
\\ \textcolor{#3078db}{\omega_{l} + \omega_{r}} &\quad \textcolor{#3078db}{\textbf{wheel rate sum}\text{: sets the forward speed}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{axle width}\text{: distance between the two wheels}}
\\ \textcolor{#3078db}{\omega_{r} - \omega_{l}} &\quad \textcolor{#3078db}{\textbf{wheel rate difference}\text{: zero drives straight, positive turns left}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/01_differential_drive.py`](../../../interactive_math/robotics/01_differential_drive.py).

Put $`v`$ and $`\omega`$ into the unicycle model. The wheel rates then drive the pose directly.

```math
\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} = \begin{bmatrix} \textcolor{#7d6cc4}{\frac{r}{2}\cos\theta} & \frac{r}{2}\cos\theta \\ \frac{r}{2}\sin\theta & \frac{r}{2}\sin\theta \\ \textcolor{#7d6cc4}{\frac{r}{L}} & \textcolor{#7d6cc4}{-\frac{r}{L}} \end{bmatrix}\begin{bmatrix} \textcolor{#3078db}{\omega_{r}} \\ \textcolor{#3078db}{\omega_{l}} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tfrac{r}{2}\cos\theta} &\quad \textcolor{#7d6cc4}{\textbf{forward share}\text{: each wheel adds half its speed along }x}
\\ \textcolor{#7d6cc4}{\tfrac{r}{L}} &\quad \textcolor{#7d6cc4}{\textbf{turn share}\text{: a forward right wheel turns the robot left}}
\\ \textcolor{#7d6cc4}{-\tfrac{r}{L}} &\quad \textcolor{#7d6cc4}{\textbf{turn share}\text{: a forward left wheel turns the robot right}}
\\ \textcolor{#3078db}{\omega_{r}} &\quad \textcolor{#3078db}{\textbf{right wheel rate}\text{: the input of the right motor}}
\\ \textcolor{#3078db}{\omega_{l}} &\quad \textcolor{#3078db}{\textbf{left wheel rate}\text{: the input of the left motor}}
\end{aligned}
```

**Dynamic extension of the unicycle.** Use it to model actuation limits. State $`(x, y, \theta, v)`$, input $`(\omega, a)`$.

```math
\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \\ \textcolor{#3078db}{\dot{v}} \end{bmatrix} = \begin{bmatrix} v\cos\theta \\ v\sin\theta \\ \textcolor{#3078db}{\omega} \\ \textcolor{#3078db}{a} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{v}} &\quad \textcolor{#3078db}{\textbf{speed derivative}\text{: the speed }v\text{ is now a state}}
\\ \textcolor{#3078db}{\omega} &\quad \textcolor{#3078db}{\textbf{rotation rate}\text{: stays a direct input}}
\\ \textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: the new input that changes }v}
\end{aligned}
```

- A kinematic model assumes direct control of velocities. It is a subsystem of a larger dynamical model.
- An added integrator in front of an input makes the model more realistic.

**Bicycle (simple car) model.** $`(x, y)`$: rear axle center. $`\phi`$: steering angle. $`L`$: wheelbase. Input $`[v, \phi]^{\top}`$. Use it for vehicles that steer with the front wheels, such as cars.

```math
\dot{x} = v\cos\theta, \qquad \dot{y} = v\sin\theta, \qquad \dot{\theta} = \frac{\textcolor{#3078db}{v}}{\textcolor{#7d6cc4}{L}}\tan\textcolor{#3078db}{\phi}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{forward speed}\text{: the car turns only while it moves}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{wheelbase}\text{: distance between the front and rear axles}}
\\ \textcolor{#3078db}{\phi} &\quad \textcolor{#3078db}{\textbf{steering angle}\text{: zero steering drives straight}}
\end{aligned}
```

- The vehicle must steer to follow a curve. It cannot rotate in place.

### Simulation

**Initial value problem.** Simulation is the approximate solution of this problem on a time grid $`t_{0} \lt t_{1} \lt\cdots \lt t_{N} = t`$.

```math
\dot{\boldsymbol{x}} = \textcolor{#7d6cc4}{h}(\boldsymbol{x}(t), t), \quad \boldsymbol{x}(t_{0}) = \textcolor{#3078db}{\boldsymbol{x}_{0}}, \qquad \boldsymbol{x}(t) = \boldsymbol{x}(t_{0}) + \sum_{k=0}^{\textcolor{#7d6cc4}{N}-1}\textcolor{#3078db}{\int_{t_{k}}^{t_{k+1}} h(\boldsymbol{x}(\tau), \tau)\,d\tau}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{derivative function}\text{: gives the state derivative at any time}}
\\ \textcolor{#3078db}{\boldsymbol{x}_{0}} &\quad \textcolor{#3078db}{\textbf{initial state}\text{: where the simulation starts}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{number of steps}\text{: intervals of the time grid}}
\\ \textcolor{#3078db}{\int_{t_{k}}^{t_{k+1}} h(\boldsymbol{x}(\tau), \tau)\,d\tau} &\quad \textcolor{#3078db}{\textbf{change in step }k\text{: what Euler, Midpoint and RK4 approximate}}
\end{aligned}
```

- Here $`h(\boldsymbol{x}(t), t) = f(\boldsymbol{x}(t), \boldsymbol{u}(t))`$. The input is a known function of time or a function of the state.

| Method | Update | Evaluations of $`h`$ per step | Local truncation error |
|---|---|---|---|
| Euler | $`\boldsymbol{x}(t + \Delta t) \approx \boldsymbol{x}(t) + \Delta t \cdot h(\boldsymbol{x}(t), t)`$ | 1 | $`\mathcal{O}(\Delta t^{2})`$ |
| Midpoint | $`\boldsymbol{x}(t + \Delta t) \approx \boldsymbol{x}(t) + \Delta t \cdot h\left(\boldsymbol{x}(t) + \frac{\Delta t}{2} h(\boldsymbol{x}(t), t),\; t + \frac{\Delta t}{2}\right)`$ | 2 | $`\mathcal{O}(\Delta t^{3})`$ |
| RK4 | $`\boldsymbol{x}(t + \Delta t) \approx \boldsymbol{x}(t) + \frac{\Delta t}{6}(k_{1} + 2k_{2} + 2k_{3} + k_{4})`$ | 4 | $`\mathcal{O}(\Delta t^{5})`$ |

**RK4 stages.** Each stage $`k_{i}`$ is a slope: one value of the derivative function $`h`$. The update in the table above takes a weighted mean of the four slopes. The two midpoint slopes count double.

```math
\textcolor{#3078db}{k_{1}} = h(\boldsymbol{x}(t), t), \qquad \textcolor{#3078db}{k_{2}} = h\left(\boldsymbol{x}(t) + \textcolor{#c05192}{\tfrac{\Delta t}{2}}k_{1},\; t + \tfrac{\Delta t}{2}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{k_{1}} &\quad \textcolor{#3078db}{\textbf{start slope}\text{: }h\text{ at the current state}}
\\ \textcolor{#3078db}{k_{2}} &\quad \textcolor{#3078db}{\textbf{midpoint slope}\text{: }h\text{ after a half step along }k_{1}}
\\ \textcolor{#c05192}{\tfrac{\Delta t}{2}} &\quad \textcolor{#c05192}{\textbf{half step}\text{: half of the time step}}
\end{aligned}
```

Stages 3 and 4 continue the chain. Each stage steps along the slope of the stage before it.

```math
\textcolor{#3078db}{k_{3}} = h\left(\boldsymbol{x}(t) + \tfrac{\Delta t}{2}k_{2},\; t + \tfrac{\Delta t}{2}\right), \qquad \textcolor{#3078db}{k_{4}} = h(\boldsymbol{x}(t) + \textcolor{#c05192}{\Delta t}\,k_{3},\; t + \Delta t)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{k_{3}} &\quad \textcolor{#3078db}{\textbf{second midpoint slope}\text{: }h\text{ after a half step along }k_{2}}
\\ \textcolor{#3078db}{k_{4}} &\quad \textcolor{#3078db}{\textbf{end slope}\text{: }h\text{ after a full step along }k_{3}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{time step}\text{: the full step to the end point}}
\end{aligned}
```

**Euler method as a finite difference.** Use it to estimate a derivative from two samples.

```math
\textcolor{#3078db}{\dot{\boldsymbol{x}}(t)} \approx \frac{\textcolor{#3078db}{\boldsymbol{x}(t + \Delta t) - \boldsymbol{x}(t)}}{\textcolor{#c05192}{\Delta t}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\dot{\boldsymbol{x}}(t)} &\quad \textcolor{#3078db}{\textbf{state derivative}\text{: the value that the quotient estimates}}
\\ \textcolor{#3078db}{\boldsymbol{x}(t + \Delta t) - \boldsymbol{x}(t)} &\quad \textcolor{#3078db}{\textbf{state change}\text{: difference of two states, one step apart}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{time step}\text{: the time between the two states}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/03_derivatives_jacobians.py`](../../../interactive_math/foundations/03_derivatives_jacobians.py).

**Generic simulation loop (Algorithm 1.1).**

1. Define the derivative function `h(x, t)`.
2. Set the initial state `x0` and the array of time stamps `t`.
3. For each interval, compute `Δt = t[i+1] - t[i]`.
4. Set `x[i+1] = method(h, x[i], t[i], Δt)`, where `method` is `euler`, `midpoint` or `rk4`.

The chapter example is $`\dot{x}(t) = x(t)\sin^{2}(t)`$, $`x(0) = 1`$, on $`[0, 10]`$ with $`\Delta t = 0.5`$.
Its exact solution is $`x(t) = \exp\left(\frac{t - \sin(t)\cos(t)}{2}\right)`$.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| State space model | The state is finite-dimensional. | A flexible robot needs an infinite-dimensional state. |
| Reduced state | The omitted dynamics are irrelevant to the task. | A racing car needs the engine, tire and suspension dynamics that an urban model omits. |
| Linear model | The system obeys superposition, or stays near the operating point of the linearization. | Most real systems are nonlinear. Chapter 3 treats linearization. |
| Rigid body | The body does not deform. | The model does not describe a flexible structure. |
| No-slip wheel | Static friction stops all lateral wheel motion. | Judgment: a wheel that slides violates the constraint, and the model then gives a wrong pose. |
| Kinematic model | The controller commands velocities directly. | The model ignores how the system generates the velocities. Add integrators for actuation limits. |
| Unicycle model | One no-slip wheel constrains the robot. | It is a low-fidelity model. Refine it when you need precision. |
| Newton method, Cartesian pendulum | The analyst projects the rod force correctly. | The method handles the constraint implicitly. It requires careful force analysis. |
| Pfaffian form of a holonomic constraint | The initial configuration satisfies the constraint. | The Pfaffian form keeps the constraint only from a valid $`\boldsymbol{q}(0)`$. |
| Euler method | $`h`$ is constant in one time step. | Errors accumulate on long trajectories unless the time step is small. |
| Midpoint, RK4 | More evaluations of $`h`$ per step are affordable. | Cost is 2 or 4 evaluations per step. |
| Numerical integration | The methods of 1.4 are enough for the task. | High-fidelity simulation needs more: detailed physics, sensors, pixel rendering. |

## Use in Our Project

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| State, input, output | `robot_control_mdps/exercises/ex3.py` (`get_obs`, `process_action`). The `SO101PickCube` observation and action in `mujoco_playground`. | Write down $`\boldsymbol{x}`$, $`\boldsymbol{u}`$ and $`\boldsymbol{y}`$ for `SO101PickCube`. Judgment: the state-based observation is close to $`\boldsymbol{x}`$. |
| Output and state estimation | `SO101PickCubeVision`: wrist camera and overhead camera images are outputs, not states. | Judgment: treat the vision policy as an implicit state estimator. Compare its success rate with the state-based policy. |
| Generalized coordinates | MuJoCo `qpos` and `qvel` of the SO-101 model. | Print `model.nq` and `model.nv` for the scene. Map each entry to a joint or to the cube. |
| Holonomic constraints | The SO-101 joints. The arm is a holonomic system with joint angles as independent coordinates. | No action. The joint angles satisfy the link constraints implicitly. |
| Nonholonomic constraints, unicycle, differential drive, bicycle | Not used directly. The SO-101 arm has no wheels. | Use them for a mobile base, and for the `ch01` and `ch02` exercises. |
| Lagrange and Newton-Euler dynamics | Not derived by hand. MuJoCo computes the arm dynamics from the XML model. | Derive the pendulum once (Example 1.2.9). Then trust the simulator for six joints. |
| Mass-spring-damper | Judgment: a position-controlled servo joint behaves like this model. See `pid_control` in `robot_control_mdps/exercises/ex2.py`. | Judgment: use `mujoco_playground/tasks/sysid/so101` to fit joint gain and damping to the real arm. |
| Time step of the integrator | `<option timestep="0.002"/>` in `robot_control_mdps/so101_gym/assets/so100_pos_ctrl.xml`. `sim_timestep` and `ctrl_timestep` in `robot_control_mdps/env/so100_tracking_env.py`. | Change the time step in a copy of the XML. Find the value where the simulation diverges. |
| Simulation step versus control step | `cfg.sim.control_timestep = 0.1` in `mujoco_playground/tasks/manipulation/pick_cube/so101/task.py`. `robots/so101/sim/device.py` asserts `control_timestep > simulation_timestep`. | For the sim-to-sim check, compare both time steps between MuJoCo Warp and plain MuJoCo. |
| Finite difference derivative | `mujoco_playground/robots/so101/real/device.py`: joint velocity is the position difference divided by `control_timestep`. | Judgment: expect noise in this velocity on the real arm. Check that training randomizes or filters it. |
| Dynamic extension | Judgment: the `DeltaActions` processor in `so101/task.py` integrates a policy delta into a joint position command. | Read `DELTA_ACTION_SCALE` in `robots/so101/sim/constant.py`. It bounds the command rate per control step. |
| Batched rollout (Problem 3) | Judgment: MuJoCo Warp steps many environments in one batch for PPO in `rsl_rl`. | Do `double_integrator_dynamics.ipynb`. It trains the same batch-dimension habit in NumPy. |
| Disturbances in rollouts (Problem 2) | Judgment: domain randomization in `SO101PickCubeVision` plays the same role. | Run the same control sequence several times in the notebook. Observe the spread of the trajectories. |

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| `ch01/numerical_integration.ipynb` | Complete example. Euler, Midpoint and RK4 on the chapter IVP, against the exact solution. | 1 |
| `ch01/exercises/simulation.ipynb` | Problem 1. Damped pendulum and bicycle dynamics, simulated with SciPy `odeint`. | 2 |
| `ch01/exercises/dynamics.py` | The `Dynamics` base class with `step` and `rollout`. Read it before the next two notebooks. | 3 |
| `ch01/exercises/nonholonomic_wheeled_robot_dynamics.ipynb` | Problem 2. Euler `step` and loop `rollout` for the unicycle with disturbances. Class inheritance. | 4 |
| `ch01/exercises/double_integrator_dynamics.ipynb` | Problem 3. Batched `step` and a `rollout` with one loop for the double integrator. | 5 |

The caption of Algorithm 1.1 names `ch01/simulation.ipynb`. The repository file is `ch01/numerical_integration.ipynb`.

Self-check questions:

1. What is the state of a dynamical system? Answer: the minimal set of variables that, with the future input, fixes the future evolution.
2. Why is the no-slip constraint of the rolling wheel nonholonomic? Answer: no integral of it gives a constraint on $`\boldsymbol{q}`$ alone, so each configuration stays reachable.
3. Which property must the columns of $`G(\boldsymbol{q})`$ have? Answer: they span the null space of $`A^{\top}(\boldsymbol{q})`$.
4. Why is $`\theta`$ a better coordinate than $`[x, y]`$ for the pendulum? Answer: it needs no kinematic constraint and gives $`\ddot{\theta} = -\frac{g}{L}\sin\theta`$ directly.
5. What are the local truncation errors of Euler, Midpoint and RK4? Answer: $`\mathcal{O}(\Delta t^{2})`$, $`\mathcal{O}(\Delta t^{3})`$ and $`\mathcal{O}(\Delta t^{5})`$.

## Further Reading

The local copy of the chapter gives author and year only.

| Reference | The chapter recommends it for |
|---|---|
| Siciliano and Khatib (2007) | A deeper treatment of robot kinematics, dynamics and control. |
| Siciliano et al. (2008) | Robot kinematics and the formulation of the constraint equations. More examples, derivations and exercises. |
| PoRA Chapter 3, <https://porabook.com/book/closed-loop-control/> | Linearization of nonlinear models. |
| PoRA Chapters 11 to 15, from <https://porabook.com/book/localization-filtering/> | State estimation from outputs. |
