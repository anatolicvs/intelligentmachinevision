# Optimal control and MPC: CMU 16-831 lecture 13 digest

> **In one sentence.** This note answers how a robot can make decisions when it knows its dynamics model.
> It covers trajectory optimization, MPC, LQR, SQP/SCP, iLQR/DDP and sampling-based MPC, with interview questions.

| Item | Value |
|---|---|
| Topic | Optimal control with known dynamics: trajectory optimization (TO), model predictive control (MPC), linear quadratic regulator (LQR), SQP/SCP, iLQR/DDP, sampling-based MPC |
| Source | CMU 16-831 L13 "Optimal Control" (Spring 2024, instructor Guanya Shi, LeCAR Lab). Slides: [Lecture_13-Optimal_Control.pdf](../materials/Lecture_13-Optimal_Control.pdf), 40 slides. Slide 40 is "Thank You". |
| Compiled | The original note gives no date. The author read all 40 slides as page images. |
| Read this when | You prepare MPC, LQR, iLQR or MPPI questions for the interview simulation. Or you need the classical-control counterpart of the learned-policy material. |
| Search words | optimal control, MPC, model predictive control, receding horizon, trajectory optimization, LQR, Riccati, DARE, iLQR, DDP, SQP, SCP, MPPI, CEM, CMA-ES |

## At a glance

1. MBRL and optimal control solve the same constrained finite-horizon trajectory-optimization problem.
   "MBRL is basically optimal control with an unknown model." See [section 3.1](#31-finite-horizon-trajectory-optimization).
2. MPC solves a short $`H`$-step problem at every time step and executes only the first input.
   A better terminal cost-to-go $`V_t`$ allows a shorter horizon. See [section 3.2](#32-mpc-and-receding-horizon-control).
3. LQR has no state or action constraints, so dynamic programming solves it analytically.
   It returns feedback gains, at a cost that is linear in the horizon. See [section 3.4](#34-standard-discrete-time-lqr) and [section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics).
4. Additive zero-mean noise does not change the LQR controller. It only adds a constant to the cost (certainty equivalence). See [section 3.5](#35-stochastic-lqr).
5. SQP/SCP affinizes the problem around the current trajectory and solves a QP inside a trust region.
   It is a heuristic that depends on the initialization but often works very well. See [section 3.7](#37-sqp--scp-for-nonconvex-to).
6. iLQR uses the same local approximation.
   It solves it with one Riccati backward pass and one rollout on the real dynamics.
   DDP adds the second-order dynamics terms. See [section 3.8](#38-ilqr-with-explicit-backward-pass) and [section 3.9](#39-newton-view-and-ddp).
7. Sampling-based MPC (MPPI, CEM, CMA-ES) rolls out many sampled input sequences and re-weights them.
   The deck reports 8192 samples, $`H = 40`$, about 80 Hz on a laptop GTX 1660 Ti. See [section 3.10](#310-sampling-based-to-and-mpc).
8. Section 5 holds 21 interview questions with answers.
   Section 6 links the lecture to the Agile Robots job. See [section 5](#5-interview-questions-derivable-from-this-lecture-with-strong-answers) and [section 6](#6-how-this-connects-to-the-agile-robots-job).

## Big picture

```mermaid
flowchart TD
    TO["Trajectory optimization problem (S6)"]
    MPC["MPC: solve an H-step problem at every step"]
    CVX["Convex: QP"]
    LQR["QP without constraints: LQR"]
    NC["Nonconvex problem"]
    SQP["Local optimization: SQP / SCP"]
    ILQR["DP plus local optimization: iLQR / DDP"]
    SMP["Sampling: MPPI, CEM, CMA-ES"]
    TO -->|"solved again at every step"| MPC
    TO --> CVX
    TO --> NC
    CVX --> LQR
    NC --> SQP
    NC --> ILQR
    NC --> SMP
    SQP -->|"solves a QP in each iteration"| CVX
    ILQR -->|"uses the Riccati backward pass"| LQR
```

## Contents

<!-- toc:start -->

- [At a glance](#at-a-glance)
- [Big picture](#big-picture)
- [How to read this note](#how-to-read-this-note)
- [Words and symbols](#words-and-symbols)
  - [Words](#words)
  - [Symbols](#symbols)
  - [Abbreviations](#abbreviations)
- [1. Outline of the deck](#1-outline-of-the-deck)
- [2. Key ideas slide-by-slide (condensed)](#2-key-ideas-slide-by-slide-condensed)
- [3. Key equations and algorithms](#3-key-equations-and-algorithms)
  - [3.1 Finite-horizon trajectory optimization](#31-finite-horizon-trajectory-optimization)
  - [3.2 MPC and receding-horizon control](#32-mpc-and-receding-horizon-control)
  - [3.3 QP form of trajectory optimization](#33-qp-form-of-trajectory-optimization)
  - [3.4 Standard discrete-time LQR](#34-standard-discrete-time-lqr)
  - [3.5 Stochastic LQR](#35-stochastic-lqr)
  - [3.6 General LQR with cross term, linear cost terms and affine dynamics](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics)
  - [3.7 SQP / SCP for nonconvex TO](#37-sqp--scp-for-nonconvex-to)
  - [3.8 iLQR with explicit backward pass](#38-ilqr-with-explicit-backward-pass)
  - [3.9 Newton view and DDP](#39-newton-view-and-ddp)
  - [3.10 Sampling-based TO and MPC](#310-sampling-based-to-and-mpc)
- [4. Claims and numbers worth remembering](#4-claims-and-numbers-worth-remembering)
- [5. Interview questions derivable from this lecture (with strong answers)](#5-interview-questions-derivable-from-this-lecture-with-strong-answers)
- [6. How this connects to the Agile Robots job](#6-how-this-connects-to-the-agile-robots-job)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| [reconstructed] | The slide rendering was ambiguous. The author reconstructed the formula from standard references. Each reconstructed formula carries this mark. |
| [reconstructed remark], [reconstructed practice], [reconstructed mapping] | The same mark on a remark, a practice tip or a mapping of the author. |
| **Check.** | A "verified numerically" statement of the original. |
| unverified | The original could not confirm the statement. Section 6 phrases such statements as general engineering assumptions. |
| S1 to S40 | Slide numbers of the deck. "S13/S25" means that two slides show the same content. |
| Q1 to Q21 | The interview questions of section 5. |
| "The digest" | The original note. The phrase marks text of the author that is not on the slides. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short restatement of an answer. It adds no fact. |

How the author produced the original:

- The author read all 40 slides as page images.
- The author transcribed the equations from the slides.
- Where the rendering was ambiguous, the author reconstructed them from standard references:
  - Bertsekas.
  - Tassa/Erez/Todorov 2012 for iLQR/DDP.
  - Williams et al. 2017 for MPPI.
  - Boyd EE364b for SCP.
- A numpy/torch script verified three results numerically:
  - The general LQR recursion ([section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics)).
  - The DARE fixed point.
  - The MPPI weights.
- The check: Riccati optimal cost = $`V_1(x_1)`$ = direct Newton solution, to 1e-15.
- The script is `verify_lqr.py` in the session scratchpad. It depends only on numpy + torch.

Position in the course and in the material set:

- Topic group 5 "Model-based RL", Part 2 "how can we make decisions if we *know* the dynamics".
- L12 covered control-theory basics: Lyapunov, robust/adaptive control, continuous-time LQR, linearization.
- The lecture after this one covers *unknown* dynamics: model learning, Dreamer, MBRL+MFRL.
- The ETH course repo contains no MPC/LQR/CEM/MPPI material:
  - hw2: PID, IK, Jacobian, PPO on the SO-101 arm in MuJoCo.
  - hw3: teleop, zarr datasets, action chunking, DAgger, goal-conditioned multitask BC.
  - hw4: value/policy iteration, DQN, PPO, SAC.
- So this lecture is the only place in the material set that covers model-based optimal control.
- The interview simulation should therefore treat this lecture as the "classical control" counterpart to the learned-policy material.

| Goal | Read |
|---|---|
| Get the map of the deck in five minutes | [At a glance](#at-a-glance), [section 1](#1-outline-of-the-deck), [section 4](#4-claims-and-numbers-worth-remembering) |
| Follow the deck slide by slide | [Section 2](#2-key-ideas-slide-by-slide-condensed) |
| Learn the formulas of LQR, iLQR and DDP | [Section 3.4](#34-standard-discrete-time-lqr), [section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics), [section 3.8](#38-ilqr-with-explicit-backward-pass), [section 3.9](#39-newton-view-and-ddp) |
| Prepare for the interview | [Section 5](#5-interview-questions-derivable-from-this-lecture-with-strong-answers), [section 6](#6-how-this-connects-to-the-agile-robots-job) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Trajectory optimization | Find the states and inputs over a horizon that minimize the cost and obey the dynamics and constraints. | [Section 3.1](#31-finite-horizon-trajectory-optimization) |
| Open-loop planning | Solve for the whole trajectory once, then hand it to a low-level controller. | [S7](#s7-trajectory-optimization-versus-policy-optimization) |
| Receding horizon | The planning window moves forward with the robot. MPC re-solves at each step. | [Section 3.2](#32-mpc-and-receding-horizon-control) |
| Cost-to-go, terminal cost, value function | The cost from a state to the end. MPC adds it at the end of its short horizon. | [S12](#s12-mpc-properties) |
| Warm start | Start the solver from the previous solution, shifted by one step. | [Section 3.2](#32-mpc-and-receding-horizon-control) |
| Ansatz | An assumed form of the value function, here a quadratic. | [S16 to S18](#s16-to-s18-standard-lqr-warm-up) |
| Riccati recursion | The backward update of the matrix $`P_t`$ in LQR. | [Section 3.4](#34-standard-discrete-time-lqr) |
| Feedback gain | The matrix $`K_t`$ that turns the state into a control correction. | [Section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics) |
| Feedforward term | The constant part $`k_t`$ of the affine control law. | [Section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics) |
| Stabilizable, detectable | Conditions on $`(A, B)`$ and $`(A, Q^{1/2})`$ that give a stabilizing infinite-horizon gain. | [S19](#s19-time-invariant-and-infinite-horizon-lqr) |
| Certainty equivalence | Additive zero-mean noise does not change the optimal controller. | [Section 3.5](#35-stochastic-lqr) |
| Affinize | Replace a function by its first-order Taylor expansion around a point. | [S26 to S28](#s26-to-s28-sqp) |
| Trust region | A bound on the step so that the local approximation stays valid. | [Q13](#q13-trust-region-in-sqp) |
| Backward pass, forward pass | iLQR first computes the gains backward in time, then rolls the feedback law out forward in time. | [Section 3.8](#38-ilqr-with-explicit-backward-pass) |
| Line search | Shrink the step size $`\alpha`$ until the true cost decreases. | [Section 3.8](#38-ilqr-with-explicit-backward-pass) |
| Temperature | The parameter $`\lambda`$ of the MPPI softmax weights. | [S36](#s36-mppi) |
| Elites | The $`K`$ lowest-cost samples that CEM keeps. | [S37](#s37-cem) |
| Model exploitation | The optimizer finds actions where a learned model is optimistic and wrong. | [Q17](#q17-sampling-based-mpc-with-a-learned-model) |
| Action chunk | A short sequence of actions that a learned policy outputs and executes. | [Q16](#q16-mpc-versus-a-learned-policy-and-how-to-combine-them) |
| Bryson's rule | A first choice of $`Q`$ and $`R`$ from the maximum acceptable state and input values. | [Q14](#q14-choosing-q-and-r-and-stabilizing-conditions) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`x_t \in \mathbb{R}^n`$, $`u_t \in \mathbb{R}^m`$ | State and input at time $`t`$. In S33, $`x_t`$ is the Newton iterate. | [Section 3](#3-key-equations-and-algorithms) |
| $`z_t = [x_t; u_t]`$ | State and input, stacked. | [Section 3](#3-key-equations-and-algorithms) |
| $`T`$, $`H`$ | Horizon of the full problem, horizon of MPC. In S33, $`H`$ is also the Hessian. | [Section 3](#3-key-equations-and-algorithms) |
| $`c_t`$, $`f_t`$ | Stage cost and dynamics at time $`t`$. | [Section 3.1](#31-finite-horizon-trajectory-optimization) |
| $`X_t`$, $`U_t`$ | State constraint set and input constraint set. | [Section 3.1](#31-finite-horizon-trajectory-optimization) |
| $`V_t`$ | Value function, cost-to-go or terminal cost. | [Section 3.2](#32-mpc-and-receding-horizon-control) |
| $`Q_t`$, $`R_t`$, $`N_t`$ | State cost, input cost and cross-term matrices. | [S15](#s15-lqr) |
| $`C_t`$, $`l_t`$ | Quadratic and linear cost terms in $`z_t`$. | [S15](#s15-lqr) |
| $`A_t`$, $`B_t`$, $`F_t`$, $`g_t`$ | Dynamics matrices, $`F_t = [A_t \; B_t]`$, and the affine offset. | [S15](#s15-lqr) |
| $`P_t`$, $`r_t`$, $`q_t`$ | Quadratic, linear and constant parts of the value function. | [Section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics) |
| $`K_t`$, $`k_t`$, $`S_t`$ | Feedback gain, feedforward term, and $`S_t = R_t + B_t^\top P_{t+1} B_t`$. | [Section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics) |
| $`W`$ | Covariance of the additive noise $`w_t`$. | [Section 3.5](#35-stochastic-lqr) |
| $`\rho`$ | Spectral radius in $`\rho(A - BK)`$. Also the regularization weight in iLQR and the trust-region ratio in Q13. | [Section 3.4](#34-standard-discrete-time-lqr) |
| $`\epsilon`$ | Trust-region radius. In MPPI, $`\epsilon^k`$ is the sampled noise. | [Section 3.7](#37-sqp--scp-for-nonconvex-to) |
| $`\delta x`$, $`\delta u`$ | Deviations from the current trajectory. | [Section 3.8](#38-ilqr-with-explicit-backward-pass) |
| $`\kappa_t`$, $`\mathcal{K}_t`$ | Feedforward term and feedback gain of the iLQR deviation law. $`K_t = -\mathcal{K}_t`$. | [Section 3.8](#38-ilqr-with-explicit-backward-pass) |
| $`\alpha`$ | Line-search step size. | [Section 3.8](#38-ilqr-with-explicit-backward-pass) |
| $`N`$, $`K`$ | Number of samples, number of CEM elites. | [Section 3.10](#310-sampling-based-to-and-mpc) |
| $`w^{(i)}`$, $`\lambda`$ | Sample weight, MPPI temperature. | [Section 3.10](#310-sampling-based-to-and-mpc) |
| $`\mu`$, $`\Sigma`$ | Mean and covariance of the sampling distribution. | [Section 3.10](#310-sampling-based-to-and-mpc) |
| $`\gamma_\mu`$, $`\gamma_\Sigma`$ | Learning rates of the CMA-ES and DMD-MPC updates. | [Section 3.10](#310-sampling-based-to-and-mpc) |
| $`\eta`$ | Learning rate of gradient descent. In MPPI, the normalizer of the weights. | [Section 3.9](#39-newton-view-and-ddp) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| ADMM | alternating direction method of multipliers |
| AO-RRT | asymptotically optimal RRT |
| BC | behavior cloning |
| CEM | cross-entropy method |
| CMA-ES | covariance matrix adaptation evolution strategy |
| DAgger | Dataset Aggregation |
| DARE | discrete-time algebraic Riccati equation |
| DART | Disturbances for Augmenting Robot Trajectories |
| DDP | differential dynamic programming |
| DMD-MPC | dynamic mirror descent MPC |
| DNN | deep neural network |
| DoF | degrees of freedom |
| DP | dynamic programming |
| DQN | deep Q-network |
| GD | gradient descent |
| GPU | graphics processing unit |
| i.i.d. | independent and identically distributed |
| iLQR | iterative linear quadratic regulator |
| KKT | Karush-Kuhn-Tucker |
| KL | Kullback-Leibler |
| LQG | linear-quadratic-Gaussian control |
| LQR | linear quadratic regulator |
| MBRL | model-based reinforcement learning |
| MFRL | model-free reinforcement learning |
| MPC | model predictive control |
| MPPI | model predictive path integral |
| PETS | probabilistic ensembles with trajectory sampling |
| PSD | positive semidefinite |
| QP | quadratic program |
| RL | reinforcement learning |
| RRT | rapidly-exploring random tree |
| SAC | soft actor-critic |
| SCP | sequential convex programming |
| SQP | sequential quadratic programming |
| TO | trajectory optimization |
| TVLQR | time-varying LQR |
| VLA | vision-language-action |

## 1. Outline of the deck

**Source.** Slides 1 to 40.

> **Plain words.** The deck first states one problem. Then it shows one solver family after the other.

#### S1 to S4. Framing

- Title slide: continuous dynamics $`\dot{x} = f(x, u)`$ versus discrete dynamics $`x_{t+1} = f(x_t, u_t)`$.
- Course structure.
- Outline of the model-based reinforcement learning (MBRL) topic group:
  - Part 1: control basics.
  - Part 2: known dynamics. This is this lecture.
  - Part 3: unknown dynamics. This is the next lecture.

#### S5 to S7. Problem statement

- Recap of control goals.
- "MBRL and optimal control are essentially both solving" the finite-horizon constrained trajectory-optimization (TO) problem.
- Open-loop TO (planning) versus closed-loop policy optimization.
- "MBRL is basically optimal control with an unknown model."

#### S8 to S10. Worked examples

- Minimum-control-energy TO with an obstacle.
- Double integrator: converges in about 4 iterations of sequential convex programming (SCP).
- Unicycle: about 12 iterations.
- "Dynamics matters!"

#### S11 to S12. MPC

- Model predictive control (MPC) with a receding horizon.
- The terminal cost-to-go is $`V_t(x_{t+H})`$.
- The controller executes only $`u^*_{t \mid t}`$.
- MPC is implicitly closed loop.
- A better $`V_t`$ allows a shorter horizon $`H`$.

#### S13 to S14. Solver taxonomy and QP

| Problem | Method |
|---|---|
| Convex | Quadratic program (QP), with the solvers OSQP and Gurobi |
| QP without state or action constraints | Linear quadratic regulator (LQR) |
| Nonconvex | Local optimization: sequential quadratic programming (SQP) and SCP |
| Nonconvex | Dynamic programming (DP) plus local optimization: iterative LQR (iLQR) and differential dynamic programming (DDP) |
| Nonconvex | Sampling: model predictive path integral (MPPI), cross-entropy method (CEM), covariance matrix adaptation evolution strategy (CMA-ES) |

- The QP cost grows cubically in $`T`$ and in $`\dim([x; u])`$.

#### S15 to S19. LQR

**Notation.** The slides use these symbols:

```math
C_t = \begin{bmatrix} Q_t & N_t \\ N_t^\top & R_t \end{bmatrix}, \quad l_t, \quad F_t = \begin{bmatrix} A_t & B_t \end{bmatrix}, \quad g_t
```

- Warm-up: standard LQR.
- Quadratic value function ansatz, Bellman recursion, Riccati backward pass.
- Gain $`K_t`$ and control $`u_t = -K_t x_t`$.
- Time-invariant case and the discrete algebraic Riccati equation (DARE).
- Stabilizability gives $`\rho(A - BK) \lt 1`$.

#### S20. Stochastic LQR

- Additive zero-mean noise that is independent and identically distributed (i.i.d.) leaves the policy unchanged.
- It only adds $`q_t = q_{t+1} + \tfrac{1}{2} \operatorname{Tr}(W P_{t+1})`$ to the value.

#### S21 to S24. General LQR

- Affine dynamics, a cross term $`N_t`$ and linear terms $`l_t`$.
- Value function: $`V_t = \tfrac{1}{2} x^\top P_t x + x^\top r_t + q_t`$.
- Full backward recursion with $`S_t, K_t, k_t, P_t, r_t, q_t`$.
- Control law: $`u_t = -K_t x_t - k_t`$.
- "complexity cubic in dim but linear in T; cannot easily handle constraints".

#### S25 to S30. SQP and SCP

- Affinize the dynamics and the constraints around the current trajectory. Do not use a fixed equilibrium.
- Quadratic cost approximation.
- Trust region $`\lVert z - z^{(i)} \rVert \le \epsilon`$.
- Iterate.
- Initialization options:
  - Shift the previous MPC solution.
  - Heuristic.
  - Search in the style of a rapidly-exploring random tree (RRT).
  - Learning.
- Neural-Swarm2 example: AO-RRT (asymptotically optimal RRT) initialization plus SCP.
- SCP in the generality of Boyd.
- "a heuristic that can fail, depends on initialization, often works very well in practice".

#### S31 to S34. iLQR and DDP

- Same linear-quadratic approximation as SQP.
- Solve it with one Riccati backward pass and one forward simulation with the *real nonlinear dynamics*.
- The feedback structure $`u = -K x - k`$ makes it fast and robust.
- Constraints enter through penalties or augmented Lagrangian.
- Connection to Newton's method: gradient descent (GD) is Newton's method with $`H = I/\eta`$.
- DDP is full second-order. It keeps $`\nabla^2 f_t`$.
- The complexity is linear in the horizon.

#### S35 to S39. Sampling-based TO and MPC

- Generic loop: sample $`N`$ sequences, roll them out, weight them, update the distribution.
- MPPI: softmax weights with temperature $`\lambda`$.
- CEM: top $`K`$ elites.
- CMA-ES and DMD-MPC (dynamic mirror descent MPC): smoothed mean and covariance updates with learning rates.
- Receding horizon: shift $`\mu_t`$ and $`\Sigma_t`$.
- "8192 samples, H = 40, ~80 Hz on a laptop GTX 1660 Ti".
- Crazyflie 2.1 under wind.
- MPPI pseudo-code from Williams et al.

#### S40. End

- No content.

## 2. Key ideas slide-by-slide (condensed)

> **Plain words.** One block for each slide or group of slides. Each block gives the main idea.

#### S1. Title slide

> **Plain words.** A robot state changes by a rule. The rule takes the current state and the input.

Two equivalent views of the dynamics:

- Continuous: $`\dot{x} = dx/dt = f(x, u)`$.
- Discrete: $`x_{t+1} = f(x_t, u_t)`$.

Motivating pictures:

- Quadrotor aerodynamics in wind (Neural-Fly).
- Fluid dynamics (MIT van Rees lab).
- Off-road vehicle (UW Racer team).

Message of the slide: real robot dynamics are hard.
Everything in this lecture assumes that we have some model $`f`$.

#### S3 to S4. Course and outline

> **Plain words.** This lecture is the one that assumes a known model.

This is the one lecture in the MBRL topic group on known dynamics.
The topics:

- Trajectory optimization (TO) and model predictive control (MPC).
- Discrete-time LQR.
- SQP/SCP.
- iLQR/DDP.
- Sampling-based MPC.

#### S5. Recap of control goals

> **Plain words.** A feedback policy turns the measured state into an input. The goal decides how to build it.

Given the dynamics $`f`$, design a *feedback* policy $`u = \pi(x)`$ for one of these goals:

- Stabilization to $`x_d`$.
- Tracking $`x_d(t)`$.
- **Minimizing a cost function** ("it is where RL started!").
- Adaptivity to uncertainty.
- Robustness to disturbance.

Control theory rigorously defines and analyzes these goals.

#### S6. MBRL and optimal control

> **Plain words.** Both fields solve one problem. Find the cheapest states and inputs that obey the dynamics and the limits.

The shared problem:

```math
\begin{aligned}
\min_{x, u} \quad & \sum_{t=1}^{T} c_t(x_t, u_t)
\\ \text{s.t.} \quad & x_{t+1} = f_t(x_t, u_t)
\\ & x_t \in X_t
\\ & u_t \in U_t
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`X_t`$ | State constraint, for example collision avoidance. |
| $`U_t`$ | Input constraint, for example actuation limits. |
| $`T`$ | Horizon. |

The horizon $`T`$ can be fixed and finite, infinite, or a decision variable.
If $`T`$ is a decision variable, the problem is a **time-optimal control** problem.

#### S7. Trajectory optimization versus policy optimization

> **Plain words.** Planning gives one path. A policy gives an action for every state.

- Open-loop TO (planning): solve $`x_{1:T}, u_{1:T}`$ and hand the result to a low-level feedback controller.
- Closed-loop policy optimization: find a policy $`u = \pi(x)`$.
- "MBRL is basically optimal control with an unknown model."
- Today $`f_{1:T}`$ is known. Next lecture it is unknown.

#### S8. Double integrator

> **Plain words.** Move from the start to the goal around a round obstacle. Use as little control effort as possible.

The problem:

```math
\begin{aligned}
\min_{x, u} \quad & \sum_{t=1}^{T} \lVert u_t \rVert_2^2
\\ \text{s.t.} \quad & x_{t+1} = f(x_t, u_t)
\\ & x_0 = [0, 0], \quad x_T = [10, 0], \quad x_t \notin \text{red circle}
\\ & u_t \in U
\end{aligned}
```

The state is $`[x, y, \dot{x}, \dot{y}]`$. The slide gives the dynamics in continuous time:

```math
\dot{\mathbf{x}} = A \mathbf{x} + B \mathbf{u}, \quad A = \begin{bmatrix} 0 & 0 & 1 & 0 \\ 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 \\ 0 & 0 & 0 & 0 \end{bmatrix}, \quad B = \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}
```

- The red circle is an obstacle at about $`(5, 0)`$ with radius about 1.
- The cost is the minimum control energy.
- **Nonconvexity comes only from the obstacle-exclusion constraint.** The dynamics are linear. The cost is convex.
- The solver is SCP. The plot shows the initial guess (triangle), then trajectories 1 to 4. So SCP converges in about 4 iterations.

#### S9. Unicycle

> **Plain words.** Same task with a different robot model. The robot has a forward speed and a turn rate.

The cost and the constraints are the same as in S8. The dynamics are:

```math
\begin{bmatrix} \dot{x} \\ \dot{y} \\ \dot{\theta} \end{bmatrix} = \begin{bmatrix} u_1 \cos\theta \\ u_1 \sin\theta \\ u_2 \end{bmatrix}
```

- $`u_1`$ is the forward speed. $`u_2`$ is the turn rate.
- This problem is "more" nonconvex.
- **Nonconvexity now comes from both the obstacle and the nonlinear (bilinear) dynamics.**
- SCP needs about 12 iterations. The plot shows the initial semicircle, then trajectories 1, 6, 11 and 12.

#### S10. Dynamics matters

> **Plain words.** A different robot model gives a different best path and a different solver effort.

- The task is the same. The dynamics differ.
- The optimal paths differ, and the solver behavior is very different.
- The slide asks a rhetorical question: what happens if we ignore dynamics?
- The answer in the digest: a geometric path planner produces paths that a nonholonomic robot cannot track. Tracking error and constraint violations appear at execution.

#### S11. MPC formulation

> **Plain words.** Plan a few steps ahead. Do the first step. Then plan again from where the robot is.

Solve an $`H`$-step TO problem ($`H \ll T`$) **at every time step**. Start from the measured state $`x_t`$.

```math
\begin{aligned}
\min_{u} \quad & \sum_{h=0}^{H-1} c_{t+h}(x_{t+h}, u_{t+h}) + V_t(x_{t+H})
\\ \text{s.t.} \quad & x_{t+h+1} = f_{t+h}(x_{t+h}, u_{t+h}), \quad h \in [0, H-1]
\\ & x_{t+h} \in X_{t+h}, \quad h \in [1, H]
\\ & u_{t+h} \in U_{t+h}, \quad h \in [0, H-1]
\end{aligned}
```

- The solution is $`u^*_{t \mid t}, \ldots, u^*_{t+H-1 \mid t}`$.
- **Key:** execute only $`u^*_{t \mid t}`$ and re-solve at $`t+1`$.

#### S12. MPC properties

> **Plain words.** The planning window moves forward with the robot. A good estimate of the future cost lets the window be short.

- The forward-moving horizon gives the name receding-horizon control.
- MPC is implicitly closed loop, because $`u^*_{t \mid t}`$ depends on $`x_t`$.
- The cost-to-go, terminal cost or value function $`V_t`$ is important. A better $`V_t`$ allows a **shorter horizon** $`H`$.
- $`V_t`$ can come from heuristics, from offline data or learning (for example a learned value function), or from online estimation.

#### S13 and S25. Solver taxonomy

> **Plain words.** An easy problem has a direct solver. A hard problem needs one of three solver families.

Slides 13 and 25 show this taxonomy.

| Problem | Method |
|---|---|
| Convex | QP |
| QP without state or action constraints | LQR |
| Nonconvex | (a) Local optimization: SQP/SCP |
| Nonconvex | (b) DP plus local optimization: iLQR/DDP |
| Nonconvex | (c) Sampling: MPPI, CEM, CMA-ES |

#### S14. QP-based trajectory optimization

> **Plain words.** A quadratic cost, linear dynamics and linear limits give one standard problem form.

The general QP form.
The stage cost uses $`z_t = [x_t; u_t]`$.
The dynamics are affine.
The constraints are box-type linear constraints.

```math
\begin{aligned}
\min_z \quad & \sum_{t=1}^{T} \tfrac{1}{2} z_t^\top C_t z_t + z_t^\top l_t
\\ \text{s.t.} \quad & x_{t+1} = F_t z_t + g_t
\\ & d_t^{\min} \le D_t z_t \le d_t^{\max}
\end{aligned}
```

- Solvers: OSQP, Gurobi.
- The complexity grows **cubically** as $`T`$ or $`\dim(z_t)`$ increases. This is the generic dense solve.
- QP is the basis of most nonconvex TO and MPC algorithms.

#### S15. LQR

> **Plain words.** Without limits on state and action, the best control has a closed form.

- The dynamics are linear (affine). The cost is quadratic.
- There is **no state or action constraint**. This allows dynamic programming with an analytic solution.

The notation:

```math
\begin{aligned}
C_t &= \begin{bmatrix} Q_t & N_t \\ N_t^\top & R_t \end{bmatrix} \succ 0, \quad C_t \in \mathbb{R}^{(n+m) \times (n+m)}
\\ l_t &= \begin{bmatrix} l_{x,t} \\ l_{u,t} \end{bmatrix}, \quad F_t = \begin{bmatrix} A_t & B_t \end{bmatrix}
\end{aligned}
```

#### S16 to S18. Standard LQR warm-up

> **Plain words.** Guess that the future cost is a bowl shape in the state. Show that the guess holds one step back. Repeat backward in time.

The setting: no cross term ($`N_t = 0`$) and no linear terms ($`l_t = g_t = 0`$).
The ansatz for the value function is $`V_t(x) = \tfrac{1}{2} x^\top P_t x`$.

**Step 1.** Check the ansatz at the last step $`T`$. It holds with $`P_T = Q_T`$.

**Step 2.** Assume that the ansatz holds at $`t+1`$. Use the Bellman recursion.

```math
V_t(x_t) = \min_u \tfrac{1}{2} x_t^\top Q_t x_t + \tfrac{1}{2} u^\top R_t u + V_{t+1}(A_t x_t + B_t u)
```

**Step 3.** Complete the square.
The minimizer is $`u^* = -K_t x_t`$.
The matrix $`P_t`$ follows the Riccati recursion. The formulas are in [section 3.4](#34-standard-discrete-time-lqr).

Remarks:

- The total optimal cost is $`V_1(x_1) = \tfrac{1}{2} x_1^\top P_1 x_1`$.
- **LQR returns a linear feedback controller.**
- It returns not only a sequence of actions but also a sequence of feedback gains.

#### S19. Time-invariant and infinite-horizon LQR

> **Plain words.** If the system does not change over time, one gain can serve for all time.

- For fixed $`A, B, Q, R`$: $`P_T = Q`$, and the backward pass is the same.
- As $`T \to \infty`$, solve for $`P`$ from the DARE:

```math
P = Q + A^\top P A - A^\top P B (R + B^\top P B)^{-1} B^\top P A
```

- The gain $`K`$ is time-invariant. The policy is $`u_t = -K x_t`$.
- If $`(A, B)`$ is stabilizable and (the slide's wording) $`(A^\top, Q)`$ is stabilizable, then $`u = -Kx`$ is stabilizing: $`\rho(A - BK) \lt 1`$.

The standard statement in the digest:

- $`(A, B)`$ is stabilizable.
- $`(A, Q^{1/2})`$ is detectable. This is the dual of the condition that $`(A^\top, Q^{1/2})`$ is stabilizable.
- The slide compresses this.

#### S20. Stochastic LQR and certainty equivalence

> **Plain words.** Random zero-mean pushes cost something on average. They do not change the best control rule.

The dynamics are $`x_{t+1} = A_t x_t + B_t u_t + w_t`$.
The noise is i.i.d. with $`\mathbb{E}[w_t] = 0`$ and $`\mathbb{E}[w_t w_t^\top] = W`$.

- The noise **does not change the policy structure** (certainty equivalence).
- The value is $`V_t(x) = \tfrac{1}{2} x^\top P_t x + q_t`$ with $`q_T = 0`$.
- $`P_t`$, $`K_t`$ and $`u_t`$ stay unchanged.
- The optimal expected cost is $`\tfrac{1}{2} x_1^\top P_1 x_1 + q_1`$.

The recursion for the constant:

```math
q_t = q_{t+1} + \tfrac{1}{2} \operatorname{Tr}(W P_{t+1})
```

#### S21 to S24. General LQR recursion

> **Plain words.** Add cross terms, linear terms and a constant push. The best control is still a linear rule, now with an extra constant part.

The setting: a cross term $`N_t`$, linear cost terms $`l_t`$ and an affine offset $`g_t`$.

- The value function is $`V_t(x) = \tfrac{1}{2} x^\top P_t x + x^\top r_t + q_t`$.
- The start values are $`P_T = Q_T`$, $`r_T = l_{x,T}`$ and $`q_T = 0`$.
- Define $`S_t = R_t + B_t^\top P_{t+1} B_t`$.
- The minimizer is $`u^* = -K_t x_t - k_t`$.

| Part | Formula |
|---|---|
| Feedback gain | $`K_t = S_t^{-1} (B_t^\top P_{t+1} A_t + N_t^\top)`$ |
| Feedforward term | $`k_t = S_t^{-1} (l_{u,t} + B_t^\top P_{t+1} g_t + B_t^\top r_{t+1})`$ |

- Plug the minimizer back in to get $`P_t`$, $`r_t`$ and $`q_t`$. The formulas are in [section 3.6](#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics).
- You need $`q_t`$ only if you want the optimal cost.
- The result is a **time-varying linear feedback controller**.
- Zero-mean i.i.d. noise does not change it.
- "Power of DP: complexity increases cubically as dim([x_t;u_t]) increases, but linearly as T increases! But cannot easily handle state or action constraints."

#### S26 to S28. SQP

> **Plain words.** Replace the hard problem by an easy one near the current guess. Solve the easy one. Repeat.

Initialize a trajectory $`x^{(1)}, u^{(1)}`$. In each iteration $`i`$, follow these steps:

1. Affinize the dynamics around the *current trajectory*. The slide says explicitly: "NOT linearization around some fixed equilibrium point". The formula is below the list.
2. Take a second-order Taylor expansion of the cost.
3. Affinize the constraints: $`d_t^{\min,(i)} \le D_t^{(i)} z_t \le d_t^{\max,(i)}`$.
4. Solve the resulting QP. Add a **trust-region** constraint $`\lVert z_t - z_t^{(i)} \rVert \le \epsilon`$. This keeps the step inside the region where the approximation is valid.
5. Stop when successive iterates are close enough.

```math
x_{t+1} \approx f_t(x_t^{(i)}, u_t^{(i)}) + \nabla f_t(x_t^{(i)}, u_t^{(i)}) \begin{bmatrix} x_t - x_t^{(i)} \\ u_t - u_t^{(i)} \end{bmatrix}
```

The figure of step 3 shows how to convexify a circular keep-out zone into a half-plane. The example is spacecraft collision avoidance.

#### S29. Initialization

> **Plain words.** The solver needs a first guess. The guess can come from several sources.

How to find the initialization $`x^{(1)}, u^{(1)}`$ in SQP-MPC:

- Reuse the last step's solution, shifted by one.
- Use a manual heuristic.
- Search, for example with an RRT-style algorithm.
- Learn it.

Example: Neural-Swarm2 (Shi, Hoenig, Shi, Yue, Chung).
It uses AO-RRT initialization plus SCP for multi-quadrotor planning with learned aerodynamic interactions.

#### S30. SCP

> **Plain words.** SCP repeats one move: build a convex copy of the problem near the estimate, then solve the copy.

Boyd's general form (EE364b) is a nonconvex problem:

```math
\begin{aligned}
\min \quad & f_0(x)
\\ \text{s.t.} \quad & f_i(x) \le 0
\\ & h_j(x) = 0
\end{aligned}
```

- Keep an estimate $`x^{(k)}`$ and a convex trust region $`T^{(k)}`$.
- Build a convex approximation $`\hat{f}_i`$ and an affine approximation $`\hat{h}_j`$ over $`T^{(k)}`$.
- The next estimate $`x^{(k+1)}`$ is the solution of the approximate convex problem.

**Summary:** SQP/SCP is a local method and a heuristic.

- It can fail to find the optimal (or even a feasible) solution.
- The results depend strongly on initialization.
- It often works very well in practice.

#### S31 to S32. iLQR

> **Plain words.** Solve the local problem with the cheap LQR sweep. Then run the new feedback rule on the real model to get the next trajectory.

iLQR makes the same linearization and quadratization as SQP.
It does not use a generic QP solver. It uses the Riccati structure.

- The **backward pass** gives $`u_t = -K_t^{(i)} x_t - k_t^{(i)}`$.
- The **forward pass** rolls this *feedback* law out on the **real nonlinear dynamics**. This gives $`x^{(i+1)}, u^{(i+1)}`$.
- The feedback structure is why iLQR is fast and robust. The forward pass corrects the linearization error by itself.
- Slide 32: one often reformulates the problem in deviation coordinates $`\delta x_t = x_t - x_t^{(i)}`$.
- iLQR does not handle constraints directly. It needs penalties or an augmented Lagrangian.

#### S33 to S34. Newton's method and DDP

> **Plain words.** Newton's method uses curvature to take better steps. iLQR drops part of the curvature. DDP keeps it.

**Newton's method** on $`h(x)`$ follows the majorize-minimize principle:

```math
x_{t+1} = \arg\min_x \tfrac{1}{2} (x - x_t)^\top H (x - x_t) + g^\top (x - x_t)
```

GD is the special case $`H = I/\eta`$.

**iLQR as approximate Newton.** iLQR is an *approximate* Newton method on the unrolled objective:

```math
c_1(x_1, u_1) + c_2(f_1(x_1, u_1), u_2) + c_3(f_2(f_1(x_1, u_1), u_2), u_3) + \cdots
```

It is approximate because it drops the second derivatives of $`f_t`$.

**DDP.** Keep the second-order expansion of $`f_t`$. This gives DDP.

**Scalar 2-step example.** In $`\min_{u_1} c_1(u_1) + c_2(f_1(x_1, u_1))`$, the term $`\nabla^2_{u_1} f_1`$ appears in $`\nabla^2_{u_1} c_2`$.

**Summary of iLQR/DDP:**

- (Approximate) Newton methods for nonconvex TO.
- A QP without state or action constraints.
- Solved by DP and the Riccati equation.
- **Complexity linear in the horizon** (versus cubic for a dense QP).

#### S35. Sampling-based TO and MPC

> **Plain words.** Try many random input sequences. Keep the good ones. Move the random guess toward them.

The generic loop:

1. Sample $`N`$ control sequences from a distribution.
2. Roll them out on the nonlinear dynamics. This gives the costs $`C^{(1)}, \ldots, C^{(N)}`$.
3. Compute the weights $`w^{(1)}, \ldots, w^{(N)}`$.
4. Update the distribution.
5. Repeat until convergence.

Instances: MPPI, CEM, CMA-ES.

#### S36. MPPI

> **Plain words.** A cheap sample gets a large weight. An expensive sample gets a small weight. The new mean is the weighted average.

1. Sample sequences from $`\mathcal{N}(\mu, \Sigma)`$.
2. Compute the weights $`w^{(i)}`$ from the costs. The formula is below the list.
3. Update the mean: $`\mu \leftarrow \sum_i w^{(i)} u^{(i)}_{1:T}`$.
4. Output $`\mu`$.

```math
w^{(i)} = \frac{\exp(-C^{(i)} / \lambda)}{\sum_j \exp(-C^{(j)} / \lambda)}
```

The temperature $`\lambda`$ is positive: $`\lambda \gt 0`$.

#### S37. CEM

> **Plain words.** Keep only the best samples. Refit the random guess to them.

1. Sample sequences from $`\mathcal{N}(\mu, \Sigma)`$.
2. Keep the $`K \ll N`$ best samples (the elites).
3. Set $`\mu`$ to the mean of the elites.
4. Set $`\Sigma`$ to the empirical covariance of the elites.
5. Output $`\mu`$.

#### S38. CMA-ES and DMD-MPC

> **Plain words.** Blend the old guess with the new estimate. A learning rate sets the blend.

This is the unified view. The weights can be exponential, top $`K`$, and so on.
The updates use smoothing. The learning rates are $`\gamma_\mu`$ and $`\gamma_\Sigma`$.

```math
\begin{aligned}
\mu &\leftarrow (1 - \gamma_\mu)\, \mu + \gamma_\mu \sum_i w^{(i)} u^{(i)}
\\ \Sigma &\leftarrow (1 - \gamma_\Sigma)\, \Sigma + \gamma_\Sigma \sum_i (u^{(i)} - \mu)(u^{(i)} - \mu)^\top
\end{aligned}
```

- The unified view is even more general. It can use any parameterized sampling distribution $`\mathcal{N}(\theta)`$. The distribution need not be Gaussian.
- The slide's covariance line omits the weights $`w^{(i)}`$. The standard form includes the weights.

#### S39. Receding horizon and practice

> **Plain words.** Reuse the last answer as the first guess for the next step. This makes sampling usable as MPC.

- At $`t+1`$, reuse $`\mu_t`$ and $`\Sigma_t`$, shifted by one index.
- Why this framework is increasingly popular:
  - It handles complex costs and dynamics, for example non-differentiable ones or a deep neural network (DNN).
  - It parallelizes massively on graphics processing units (GPUs).
  - It is easy to implement.
- **Numbers.** 8192 samples, $`H = 40`$, about 80 Hz on a laptop GPU (GTX 1660 Ti).
- Demo: Crazyflie 2.1 under external wind with a swinging drag plate.
- References shown:
  - Williams et al., "Information Theoretic MPC for Model-Based Reinforcement Learning" (MPPI pseudo-code).
  - Sacks et al., "Deep Model Predictive Optimization" (Sacks, Rana, Huang, Spitzer, Shi, Boots).

## 3. Key equations and algorithms

> **Plain words.** This section gives the formulas and the algorithms of the deck. It treats one method at a time.

**Notation.**

| Symbol | Meaning |
|---|---|
| $`x_t \in \mathbb{R}^n`$ | State |
| $`u_t \in \mathbb{R}^m`$ | Input |
| $`z_t = [x_t; u_t]`$ | State and input, stacked |
| $`T`$ | Horizon |
| $`H`$ | MPC horizon |

### 3.1 Finite-horizon trajectory optimization

**Source.** Slide 6.

> **Plain words.** Pick the cheapest states and inputs. They must obey the dynamics and the limits.

**Rule.**

```math
\begin{aligned}
\min_{x_{1:T},\, u_{1:T}} \quad & \sum_{t=1}^{T} c_t(x_t, u_t)
\\ \text{s.t.} \quad & x_{t+1} = f_t(x_t, u_t) \quad \text{(dynamics)}
\\ & x_t \in X_t \quad \text{(state constraints, e.g. collision avoidance)}
\\ & u_t \in U_t \quad \text{(input constraints, e.g. torque limits)}
\end{aligned}
```

The horizon $`T`$ can be fixed and finite, infinite, or a decision variable (time-optimal control).

### 3.2 MPC and receding-horizon control

**Source.** Slides 11 to 12.

> **Plain words.** Plan a few steps ahead. Apply the first input. Then plan again from the new state.

**Rule.** At each time $`t`$, with the measured state $`x_t`$, solve:

```math
\begin{aligned}
\min_{u_{t:t+H-1}} \quad & \sum_{h=0}^{H-1} c_{t+h}(x_{t+h}, u_{t+h}) + V_t(x_{t+H})
\\ \text{s.t.} \quad & x_{t+h+1} = f_{t+h}(x_{t+h}, u_{t+h}), \quad h = 0, \ldots, H-1
\\ & x_{t+h} \in X_{t+h}, \quad h = 1, \ldots, H
\\ & u_{t+h} \in U_{t+h}, \quad h = 0, \ldots, H-1
\end{aligned}
```

**Steps.**

1. Apply $`u_t = u^*_{t \mid t}`$.
2. Discard the rest of the solution.
3. Re-solve at $`t+1`$. Warm-start from the shifted previous solution.

$`V_t`$ is the terminal cost, the cost-to-go or the value function.
A good $`V_t`$ allows a small $`H`$.

[reconstructed remark] If $`V_t`$ were the exact optimal cost-to-go, $`H = 1`$ would already be optimal.
This is the Bellman equation.

### 3.3 QP form of trajectory optimization

**Source.** Slide 14.

> **Plain words.** A quadratic cost, affine dynamics and linear limits form one standard problem.

**Rule.**

```math
\begin{aligned}
\min_z \quad & \sum_{t=1}^{T} \tfrac{1}{2} z_t^\top C_t z_t + z_t^\top l_t
\\ \text{s.t.} \quad & x_{t+1} = F_t z_t + g_t, \quad t = 1, \ldots, T-1
\\ & d_t^{\min} \le D_t z_t \le d_t^{\max}, \quad t = 1, \ldots, T
\end{aligned}
```

**Numbers.**

- A dense solve costs about $`O((T (n+m))^3)`$.
- Sparse or banded interior-point solvers, or alternating direction method of multipliers (ADMM) solvers such as OSQP, exploit the block-banded structure.
  They get a cost that is roughly linear in $`T`$ in practice. [reconstructed remark]

### 3.4 Standard discrete-time LQR

**Source.** Slides 16 to 19.

> **Plain words.** Guess a bowl-shaped future cost. Check the guess one step back. The check gives the gain and the next bowl.

**Problem.** Minimize the cost with $`Q_t \succeq 0`$ and $`R_t \succ 0`$:

```math
\min \sum_{t=1}^{T} \tfrac{1}{2} x_t^\top Q_t x_t + \tfrac{1}{2} u_t^\top R_t u_t, \qquad x_{t+1} = A_t x_t + B_t u_t
```

**Idea.** Use the value-function ansatz $`V_t(x) = \tfrac{1}{2} x^\top P_t x`$.

**Step 1.** Write the Bellman recursion and group the terms.

```math
\begin{aligned}
V_t(x_t) &= \min_u \tfrac{1}{2} x_t^\top Q_t x_t + \tfrac{1}{2} u^\top R_t u + V_{t+1}(A_t x_t + B_t u)
\\ &= \min_u \tfrac{1}{2} x_t^\top (Q_t + A_t^\top P_{t+1} A_t) x_t + \tfrac{1}{2} u^\top (R_t + B_t^\top P_{t+1} B_t) u + u^\top B_t^\top P_{t+1} A_t x_t
\end{aligned}
```

**Step 2.** Set the gradient with respect to $`u`$ to zero.

```math
\begin{aligned}
u^*_t &= -(R_t + B_t^\top P_{t+1} B_t)^{-1} B_t^\top P_{t+1} A_t x_t = -K_t x_t
\\ P_t &= Q_t + A_t^\top P_{t+1} A_t - A_t^\top P_{t+1} B_t (R_t + B_t^\top P_{t+1} B_t)^{-1} B_t^\top P_{t+1} A_t
\end{aligned}
```

**Steps of the algorithm.**

1. Set $`P_T = Q_T`$.
2. For $`t = T-1, \ldots, 1`$, compute $`P_t`$ (the backward pass) and $`K_t`$.
3. Online, apply $`u_t = -K_t x_t`$.

The optimal cost is $`V_1(x_1) = \tfrac{1}{2} x_1^\top P_1 x_1`$.

**Infinite horizon, time-invariant.** The DARE, the gain and the policy:

```math
\begin{aligned}
P &= Q + A^\top P A - A^\top P B (R + B^\top P B)^{-1} B^\top P A
\\ K &= (R + B^\top P B)^{-1} B^\top P A
\end{aligned}
```

The policy is $`u = -K x`$.
If $`(A, B)`$ is stabilizable and $`(A, Q^{1/2})`$ is detectable, the DARE has a unique stabilizing solution.
Then $`\rho(A - BK) \lt 1`$.

**Check.** Verified numerically on a double integrator with $`\mathrm{dt} = 0.1`$, $`Q = I`$ and $`R = 0.1`$: $`\rho(A - BK) = 0.899`$.

### 3.5 Stochastic LQR

**Source.** Slide 20.

> **Plain words.** Random zero-mean pushes add a constant to the cost. They do not change the controller.

**Rule.** The dynamics are $`x_{t+1} = A_t x_t + B_t u_t + w_t`$.
The noise is i.i.d. with $`\mathbb{E}[w_t] = 0`$ and $`\mathbb{E}[w_t w_t^\top] = W`$.
Then $`V_t(x) = \tfrac{1}{2} x^\top P_t x + q_t`$ with the **same** $`P_t`$ and $`K_t`$ as before, and:

```math
q_T = 0, \qquad q_t = q_{t+1} + \tfrac{1}{2} \operatorname{Tr}(W P_{t+1}), \qquad \text{optimal expected cost} = \tfrac{1}{2} x_1^\top P_1 x_1 + q_1
```

**Why it matters.** This is certainty equivalence.
Additive zero-mean noise costs a constant. It does not change the controller.

**Limit.** [reconstructed remark] The result breaks for multiplicative or state-dependent noise, and for risk-sensitive objectives.

### 3.6 General LQR with cross term, linear cost terms and affine dynamics

**Source.** Slides 21 to 24.

> **Plain words.** The best control is a feedback term plus a constant term. Both come from one backward sweep.

**Problem.**

```math
\min \sum_{t=1}^{T} \tfrac{1}{2} z_t^\top C_t z_t + z_t^\top l_t, \qquad x_{t+1} = A_t x_t + B_t u_t + g_t
```

```math
C_t = \begin{bmatrix} Q_t & N_t \\ N_t^\top & R_t \end{bmatrix}, \qquad l_t = \begin{bmatrix} l_{x,t} \\ l_{u,t} \end{bmatrix}
```

Convention: stage $`T`$ counts only the state terms (terminal cost).

**Idea.** Use the ansatz $`V_t(x) = \tfrac{1}{2} x^\top P_t x + x^\top r_t + q_t`$.
Initialize $`P_T = Q_T`$, $`r_T = l_{x,T}`$ and $`q_T = 0`$.

**Steps.** For $`t = T-1, \ldots, 1`$:

| Quantity | Rule | Note |
|---|---|---|
| $`S_t`$ | $`R_t + B_t^\top P_{t+1} B_t`$ | |
| $`K_t`$ | $`S_t^{-1} (B_t^\top P_{t+1} A_t + N_t^\top)`$ | Feedback gain |
| $`k_t`$ | $`S_t^{-1} (l_{u,t} + B_t^\top P_{t+1} g_t + B_t^\top r_{t+1})`$ | Feedforward |
| $`P_t`$ | $`Q_t + A_t^\top P_{t+1} A_t - K_t^\top S_t K_t`$ | |
| $`r_t`$ | $`l_{x,t} + A_t^\top (P_{t+1} g_t + r_{t+1}) - K_t^\top S_t k_t`$ | |
| $`q_t`$ | $`\tfrac{1}{2} g_t^\top P_{t+1} g_t + g_t^\top r_{t+1} + q_{t+1} - \tfrac{1}{2} k_t^\top S_t k_t`$ | Optional |
| $`u_t`$ | $`-K_t x_t - k_t`$ | Control law |

The output is a time-varying affine feedback law.

**Numbers.** The cost for each step is $`O((n+m)^3)`$.
The total is $`O(T (n+m)^3)`$. This is linear in $`T`$.

**Check.** Numerically verified.
On a random instance with $`n = 3`$, $`m = 2`$ and $`T = 6`$, three values agree to 1e-15.
The three values are the rollout cost, $`V_1(x_1)`$ from $`(P_1, r_1, q_1)`$, and an exact Newton solve over the stacked controls.

### 3.7 SQP / SCP for nonconvex TO

**Source.** Slides 26 to 30.

> **Plain words.** Replace the hard problem near the current guess by a QP. Solve the QP. Move to its solution. Repeat.

**Steps.** Given the iterate $`(x^{(i)}, u^{(i)})`$, build the QP data [reconstructed mapping]:

```math
\begin{aligned}
A_t^{(i)} &= \left. \frac{\partial f_t}{\partial x} \right\rvert_{(i)}
\\ B_t^{(i)} &= \left. \frac{\partial f_t}{\partial u} \right\rvert_{(i)}
\\ g_t^{(i)} &= f_t(x_t^{(i)}, u_t^{(i)}) - A_t^{(i)} x_t^{(i)} - B_t^{(i)} u_t^{(i)}
\\ C_t^{(i)} &= \left. \nabla^2 c_t \right\rvert_{(i)}
\\ l_t^{(i)} &= \left. \nabla c_t \right\rvert_{(i)} - C_t^{(i)} z_t^{(i)}
\end{aligned}
```

The affinized inequality constraints are $`d_t^{\min,(i)} \le D_t^{(i)} z_t \le d_t^{\max,(i)}`$.
An example is a half-plane outside an obstacle.

Solve this QP:

```math
\begin{aligned}
\min_z \quad & \sum_t \tfrac{1}{2} z_t^\top C_t^{(i)} z_t + z_t^\top l_t^{(i)}
\\ \text{s.t.} \quad & x_{t+1} = A_t^{(i)} x_t + B_t^{(i)} u_t + g_t^{(i)}
\\ & d_t^{\min,(i)} \le D_t^{(i)} z_t \le d_t^{\max,(i)}
\\ & \lVert z_t - z_t^{(i)} \rVert \le \epsilon \quad \text{(trust region)}
\end{aligned}
```

- Set $`(x^{(i+1)}, u^{(i+1)})`$ to the QP solution.
- Stop when $`\lVert z^{(i+1)} - z^{(i)} \rVert`$ is small.
- [reconstructed practice]
  - Adapt $`\epsilon`$ by the ratio of the actual to the predicted cost decrease.
  - If $`C_t^{(i)}`$ is indefinite, use a Gauss-Newton or positive semidefinite (PSD) projection. Then each subproblem stays convex.
- SCP generalizes this: any convex approximation of $`f_i`$, and an affine approximation of $`h_j`$ inside a convex trust region.

**Initialization options.**

- Shift the previous MPC solution.
- Use a hand-designed guess.
- Use a sampling-based planner (RRT, AO-RRT).
- Use a learned proposal (a policy network).

### 3.8 iLQR with explicit backward pass

**Source.** Slides 31 to 32. [reconstructed, Tassa et al. 2012 convention]

> **Plain words.** Sweep backward in time to get a feedback law. Sweep forward to test that law on the true model.

**Notation.** The deviation variables are $`\delta x = x - x^{(i)}`$ and $`\delta u = u - u^{(i)}`$.

| Symbol | Meaning |
|---|---|
| $`V'_x`$, $`V'_{xx}`$ | Next-step value expansion |
| $`c_x`$, $`c_u`$, $`c_{xx}`$, $`c_{ux}`$, $`c_{uu}`$ | Cost derivatives |
| $`f_x`$, $`f_u`$ | Dynamics Jacobians |
| $`\kappa_t`$ | Feedforward term of the deviation law |
| $`\mathcal{K}_t`$ | Feedback gain of the deviation law. The digest writes the capital Kappa. |

**Backward pass.** Compute these quantities:

| Quantity | iLQR | Extra term in DDP |
|---|---|---|
| $`Q_x`$ | $`c_x + f_x^\top V'_x`$ | None |
| $`Q_u`$ | $`c_u + f_u^\top V'_x`$ | None |
| $`Q_{xx}`$ | $`c_{xx} + f_x^\top V'_{xx} f_x`$ | $`+ V'_x \cdot f_{xx}`$ |
| $`Q_{ux}`$ | $`c_{ux} + f_u^\top V'_{xx} f_x`$ | $`+ V'_x \cdot f_{ux}`$ |
| $`Q_{uu}`$ | $`c_{uu} + f_u^\top V'_{xx} f_u`$ | $`+ V'_x \cdot f_{uu}`$ |

Then compute the gains and the value expansion:

```math
\begin{aligned}
\kappa_t &= -Q_{uu}^{-1} Q_u, \qquad \mathcal{K}_t = -Q_{uu}^{-1} Q_{ux}
\\ V_x &= Q_x - \mathcal{K}_t^\top Q_{uu} \kappa_t
\\ V_{xx} &= Q_{xx} - \mathcal{K}_t^\top Q_{uu} \mathcal{K}_t
\end{aligned}
```

The optimal deviation is $`\delta u^* = \kappa_t + \mathcal{K}_t \delta x`$.

The slide convention is $`u_t = -K_t x_t - k_t`$ in absolute coordinates.
It corresponds to $`K_t = -\mathcal{K}_t`$, with $`k_t`$ absorbing the nominal terms.
Both are the same affine law.

**Forward pass.** Use a line search with $`\alpha \in (0, 1]`$:

```math
\hat{x}_1 = x_1, \qquad \hat{u}_t = u_t^{(i)} + \alpha \kappa_t + \mathcal{K}_t (\hat{x}_t - x_t^{(i)}), \qquad \hat{x}_{t+1} = f_t(\hat{x}_t, \hat{u}_t)
```

**Acceptance and regularization.**

- Accept the step if the true cost decreased. Otherwise shrink $`\alpha`$.
- Compare the true decrease against the predicted decrease $`-\alpha \sum_t \kappa_t^\top Q_u - \tfrac{\alpha^2}{2} \sum_t \kappa_t^\top Q_{uu} \kappa_t`$.
- Regularize with $`Q_{uu} + \rho I`$ (or $`V'_{xx} + \rho I`$) when $`Q_{uu}`$ is not positive definite.

**Constraints.**

- Box constraints on $`u`$: use a projected or box QP in the backward pass (control-limited DDP).
- General constraints: use penalties or an augmented Lagrangian (AL-iLQR, ALTRO).

**Numbers.** One iteration costs one backward Riccati sweep, $`O(T (n+m)^3)`$, plus one forward simulation.

### 3.9 Newton view and DDP

**Source.** Slides 33 to 34.

> **Plain words.** Newton's method fits a bowl to the cost and jumps to its bottom. iLQR builds a cheaper bowl. DDP builds the full bowl.

**Rule.** The Newton step on $`h(x)`$ uses $`g = \nabla h(x_k)`$ and $`H = \nabla^2 h(x_k)`$:

```math
x_{k+1} = \arg\min_x \tfrac{1}{2} (x - x_k)^\top H (x - x_k) + g^\top (x - x_k)
```

GD is the special case $`H = I/\eta`$.

**Unrolled objective.** Write the TO objective in the controls only:

```math
J(u) = c_1(x_1, u_1) + c_2(f_1(x_1, u_1), u_2) + c_3(f_2(f_1(x_1, u_1), u_2), u_3) + \cdots
```

- The exact Hessian of $`J`$ contains $`\nabla^2 f_t`$ terms (chain rule).
- iLQR drops these terms. This is Gauss-Newton-like.
- DDP keeps them, with the second-order expansion of the dynamics:

```math
x_{t+1} \approx f_t + \nabla f_t \begin{bmatrix} \delta x \\ \delta u \end{bmatrix} + \tfrac{1}{2} \left( \nabla^2 f_t \cdot \begin{bmatrix} \delta x \\ \delta u \end{bmatrix} \right) \begin{bmatrix} \delta x \\ \delta u \end{bmatrix}
```

[reconstructed remark] DDP has locally quadratic convergence.
iLQR is typically linear-to-superlinear. It is cheaper and usually good enough.

### 3.10 Sampling-based TO and MPC

**Source.** Slides 35 to 39.

> **Plain words.** Try many random input sequences. Weight them by their cost. Move the random guess toward the good ones.

**Steps of the generic loop.**

1. Sample $`u^{(1)}_{1:H}, \ldots, u^{(N)}_{1:H} \sim p_\theta`$.
2. Roll them out on $`f`$ (in parallel on a GPU).
3. Compute the costs $`C^{(i)} = \sum_t c_t(x_t^{(i)}, u_t^{(i)})`$.
4. Compute the weights $`w^{(i)}`$.
5. Update $`\theta`$.
6. Repeat. Return $`\mu`$.

#### MPPI update

MPPI uses a Gaussian with softmax weights.

```math
\begin{aligned}
w^{(i)} &= \frac{\exp(-C^{(i)} / \lambda)}{\sum_j \exp(-C^{(j)} / \lambda)}, \quad \lambda \gt 0
\\ \mu &\leftarrow \sum_i w^{(i)} u^{(i)}_{1:H}
\end{aligned}
```

- $`\lambda \to 0`$: the update picks the single best sample (greedy, high variance).
- $`\lambda \to \infty`$: the update is a uniform average (no improvement).

[reconstructed] The details in Williams et al. 2017:

- The per-sample cost is $`S(E^k) = \sum_t q(x_t) + \lambda u_{t-1}^\top \Sigma^{-1} \epsilon_{t-1}^k + \phi(x_T)`$.
- The weights subtract the baseline $`\beta = \min_k S`$ for numerical stability: $`w^k = \exp(-(S^k - \beta)/\lambda)/\eta`$.
- The update is $`u_t \leftarrow u_t + \sum_k w^k \epsilon_t^k`$.
- The controller sends $`u_0`$ to the actuators.
- The controller shifts the sequence: $`u_{t-1} \leftarrow u_t`$. It re-initializes the last element.

The term $`\lambda u^\top \Sigma^{-1} \epsilon`$ is the control cost.
It falls out of the free-energy or Kullback-Leibler (KL) derivation.

#### CEM update

CEM uses an elite update.

- Keep the $`K \ll N`$ lowest-cost samples.
- Iterate a few times per control step.

```math
\mu = \frac{1}{K} \sum_{\text{elites}} u^{(i)}, \qquad \Sigma = \frac{1}{K} \sum_{\text{elites}} (u^{(i)} - \mu)(u^{(i)} - \mu)^\top
```

#### CMA-ES and DMD-MPC update

The digest writes the update in a smoothed and weighted form:

```math
\begin{aligned}
\mu &\leftarrow (1 - \gamma_\mu)\, \mu + \gamma_\mu \sum_i w^{(i)} u^{(i)}
\\ \Sigma &\leftarrow (1 - \gamma_\Sigma)\, \Sigma + \gamma_\Sigma \sum_i w^{(i)} (u^{(i)} - \mu)(u^{(i)} - \mu)^\top
\end{aligned}
```

The covariance line on slide 38 omits the weights $`w^{(i)}`$. See [S38](#s38-cma-es-and-dmd-mpc).

#### Receding horizon and practical knobs

At $`t+1`$, shift $`\mu_t`$ and $`\Sigma_t`$ by one index and reuse them.

Practical knobs [reconstructed practice]:

- $`N`$: 8192 on a laptop GPU in the slide.
- $`H`$: 40 in the slide.
- $`\lambda`$.
- $`\Sigma`$: the exploration noise per actuator.
- The number of inner iterations.
- Time-correlated noise or a spline parameterization of $`u_{1:H}`$, to keep the samples smooth.

## 4. Claims and numbers worth remembering

> **Plain words.** The main claims of the deck and its numbers. Each item names the slides.

1. "MBRL and optimal control are essentially both solving" the same constrained finite-horizon TO problem. "MBRL is basically optimal control with an unknown model." (Slides 6 to 7.)
2. Cost minimization "is where RL started" (slide 5). The horizon $`T`$ as a decision variable gives time-optimal control (slide 6).
3. Examples with a circular obstacle (slides 8 to 9):
   - Double integrator: the nonconvexity comes only from the obstacle. SCP converges in about 4 iterations.
   - Unicycle: the nonconvexity comes from the obstacle **and** the bilinear dynamics. SCP needs about 12 iterations.
4. MPC (slides 11 to 12):
   - Solve an $`H`$-step problem with $`H \ll T`$ at every step. Execute only $`u^*_{t \mid t}`$.
   - MPC is implicitly closed loop.
   - **A better terminal cost-to-go** $`V_t`$ allows a shorter $`H`$.
   - $`V_t`$ comes from heuristics, from offline learning, or from online estimation.
5. A generic QP has a complexity that is cubic in $`T`$ and in $`\dim([x; u])`$. The solvers are OSQP and Gurobi. (Slide 14.)
6. LQR is a QP with no state or action constraints. It has an analytic DP solution (slides 15, 18, 24):
   - It returns **feedback gains**, not just an action sequence.
   - The complexity is **cubic** in $`\dim([x; u])`$ but **linear** in $`T`$.
   - It **cannot easily handle constraints**.
7. Infinite-horizon LQR uses the DARE. Under stabilizability and detectability, $`\rho(A - BK) \lt 1`$. (Slide 19.)
8. Additive zero-mean i.i.d. noise does not change the LQR policy. It adds $`q_t = q_{t+1} + \tfrac{1}{2} \operatorname{Tr}(W P_{t+1})`$. (Slides 20 and 24.)
9. SQP/SCP (slides 26 to 30):
   - It affinizes around the *current trajectory*, not around a fixed equilibrium.
   - It uses a trust region.
   - **It is a heuristic.** It may fail to find the optimal or even a feasible solution. It depends on initialization. It often works very well.
   - Initialization options: a shifted previous solution, a heuristic, RRT-style search (AO-RRT + SCP in Neural-Swarm2), learning.
10. iLQR (slides 31 to 32):
    - Each iteration is one Riccati backward pass plus one forward simulation with the real nonlinear dynamics.
    - It is fast and robust, because the forward pass uses the feedback gains.
    - Constraints need penalties or an augmented Lagrangian.
11. Newton view and DDP (slides 33 to 34):
    - iLQR is an approximate Newton method. It drops $`\nabla^2 f_t`$. DDP keeps it.
    - GD is Newton with $`H = I/\eta`$.
    - The complexity of iLQR/DDP is linear in the horizon.
12. Sampling-based MPC (MPPI, CEM, CMA-ES) (slides 35 to 39):
    - It handles non-differentiable costs and DNN dynamics. It is GPU-parallel. It is easy to implement.
    - **8192 samples**, $`H = 40`$, about 80 Hz on a laptop GTX 1660 Ti.
    - Demo: Crazyflie 2.1 flying under wind with a swinging drag plate.
13. The weights and updates of the three samplers (slides 36 to 38):
    - MPPI: the weight is $`w^{(i)} = \operatorname{softmax}(-C^{(i)}/\lambda)`$. The symbol $`\lambda`$ is the temperature.
    - CEM: it uses the top $`K`$ elites.
    - CMA-ES and DMD-MPC: they add the learning rates $`\gamma_\mu`$ and $`\gamma_\Sigma`$.
14. Referenced works:
    - Neural-Fly (title).
    - Neural-Swarm2 (AO-RRT + SCP).
    - Williams et al., "Information Theoretic MPC for Model-Based RL" (MPPI).
    - Sacks et al., "Deep Model Predictive Optimization".
    - Boyd EE364b, sequential convex programming slides.

**Attribution note.** The 80 Hz figure appears on slide 39 next to the Williams et al. and Sacks et al. references.
It also appears next to the LeCAR Crazyflie photo.
Which paper it comes from is unverified.

## 5. Interview questions derivable from this lecture (with strong answers)

> **Plain words.** Practice questions with model answers. Each answer uses the content of the lecture.

#### Q1. MPC in two minutes and the first action

**Question.** Explain MPC in two minutes and why you execute only the first action.

**Short answer.** MPC re-plans at every tick and applies only the first action. The new plan sees the real state, so errors do not pile up.

**Answer.**

- MPC solves a short-horizon trajectory-optimization problem at every control tick. It starts from the current measured state.
- It minimizes the sum of $`H`$ stage costs plus a terminal cost-to-go $`V(x_{t+H})`$.
- The problem is subject to the dynamics model and to state and input constraints.
- You apply only $`u^*_{t \mid t}`$. Then you re-solve at $`t+1`$, warm-started from the shifted solution.
- Executing only the first action turns an open-loop plan into a feedback law.
- The next solve sees the actual $`x_{t+1}`$, including model error and disturbances. So the next solve corrects the plan continuously.
- Executing the whole $`H`$-step sequence open loop would let errors accumulate for $`H`$ steps.
- Executing one step and re-planning bounds the errors to one step.
- The practical trade-off is compute. The solve must finish inside one control period. An example is 1 to 10 ms at 100 to 1000 Hz for an arm.
- This drives the choice of solver (QP, iLQR or sampling) and the horizon.

#### Q2. Why LQR has a closed form

**Question.** Why can LQR be solved analytically while a general constrained QP cannot, and what extra do you get from LQR?

**Short answer.** Without constraints the value function stays quadratic, so the minimizer has a closed form. LQR also gives a feedback gain for each step.

**Answer.**

- Without state or input constraints, the Bellman recursion stays quadratic.
- If $`V_{t+1}`$ is quadratic and the dynamics are affine, the minimization over $`u`$ is an unconstrained quadratic.
- It has a closed-form minimizer $`u = -K_t x - k_t`$.
- Substituting the minimizer back keeps $`V_t`$ quadratic. This is the Riccati recursion.
- Constraints break this. The minimizer becomes piecewise-affine. The value function becomes piecewise-quadratic. This is what explicit MPC enumerates.
- Beyond an action sequence, LQR gives you a **time-varying feedback gain** $`K_t`$ for free.
- The controller is $`u_t = -K_t x_t - k_t`$. It rejects disturbances along the trajectory without re-solving.
- This is also the reason that the forward pass of iLQR is robust.
- It is also why a tracker around a planned trajectory is the standard way to execute an open-loop plan.
  The tracker uses LQR or time-varying LQR (TVLQR).

#### Q3. Riccati recursion derivation

**Question.** Derive the discrete-time Riccati recursion for standard LQR.

**Short answer.** Guess a quadratic value function. Minimize over the input. The result stays quadratic and gives the gain and $`P_t`$.

**Answer.**

**Step 1.** Take the ansatz $`V_{t+1}(x) = \tfrac{1}{2} x^\top P_{t+1} x`$.

**Step 2.** Write the Bellman equation.

```math
V_t(x) = \min_u \tfrac{1}{2} x^\top Q x + \tfrac{1}{2} u^\top R u + \tfrac{1}{2} (Ax + Bu)^\top P_{t+1} (Ax + Bu)
```

**Step 3.** Expand and group the terms.

```math
\tfrac{1}{2} x^\top (Q + A^\top P_{t+1} A) x + \tfrac{1}{2} u^\top (R + B^\top P_{t+1} B) u + u^\top B^\top P_{t+1} A x
```

**Step 4.** Set the gradient in $`u`$ to zero.

```math
(R + B^\top P_{t+1} B) u + B^\top P_{t+1} A x = 0
```

So $`u^* = -K_t x`$ with $`K_t = (R + B^\top P_{t+1} B)^{-1} B^\top P_{t+1} A`$.

**Step 5.** Substitute $`u^*`$ back. Start from $`P_T = Q_T`$.

```math
P_t = Q + A^\top P_{t+1} A - A^\top P_{t+1} B (R + B^\top P_{t+1} B)^{-1} B^\top P_{t+1} A
```

**Cost.** Each step needs a few matrix products of size $`(n+m)`$ and one $`m \times m`$ solve.
So the total cost is $`O(T (n+m)^3)`$.

#### Q4. Complexity of QP, LQR and sampling

**Question.** Compare the computational complexity of a dense QP, LQR/iLQR and sampling-based MPC as the horizon and the state dimension grow.

**Short answer.** A dense QP is cubic in horizon and size. LQR and iLQR are linear in horizon. Sampling is parallel but needs many samples for long action sequences.

**Answer.**

| Method | Scaling |
|---|---|
| Dense QP over the stacked trajectory | The variables scale as $`T (n+m)`$. A naive factorization costs $`O(T^3 (n+m)^3)`$. |
| Structured QP solver | Roughly linear in $`T`$. Constraints still add iterations. |
| LQR, iLQR, DDP | Linear in $`T`$, cubic in $`n+m`$. No constraint handling. |
| Sampling-based MPC | $`O(N H)`$ model evaluations for each iteration. |

- The slide says "cubically as T or dim increases" for the dense QP.
- Examples of structured solvers: banded Karush-Kuhn-Tucker (KKT), OSQP/ADMM and Riccati-based interior point.
- LQR, iLQR and DDP exploit the DP structure directly.
- Sampling-based MPC is embarrassingly parallel. It is independent of differentiability.
- Its sample complexity grows with $`m H`$. This is the curse of dimensionality in the action-sequence space.
- So it is best for systems with a low $`m`$.
  Or use it when you combine it with a good warm start and a low-dimensional parameterization of $`u_{1:H}`$.

Rule of thumb for an arm with $`n = 14`$, $`m = 7`$ and $`H`$ from 20 to 50:

- iLQR at 100 Hz to 1 kHz in C++ is realistic.
- MPPI runs at 50 to 100 Hz on a GPU with 4k to 16k samples.
- A general constrained QP at 100 Hz needs a structured solver.

#### Q5. SQP/SCP versus iLQR/DDP

**Question.** What is the difference between SQP/SCP and iLQR/DDP? They both linearize.

**Short answer.** Both build the same local approximation. SQP/SCP solves it with a generic QP solver. Instead, iLQR uses a Riccati sweep and a rollout on the true dynamics.

**Answer.**

- Both build a linear-quadratic approximation around the current trajectory.
- SQP/SCP hands the whole approximate problem to a generic QP solver. The problem includes the affinized state and input constraints and a trust region.
- The QP solution is the next iterate.
- iLQR solves the approximate problem by a Riccati backward pass. This is cheap and linear in $`T`$.
- iLQR then does the update by **forward-simulating the resulting feedback law on the true nonlinear dynamics**.
- So the next iterate is always dynamically feasible. The same iteration corrects the linearization error.
- That is why iLQR converges fast and robustly.
- The price is constraint handling. SQP treats constraints natively.
- iLQR needs penalties, an augmented Lagrangian (AL-iLQR, ALTRO) or box-constrained backward passes.
- DDP is iLQR plus the second-order dynamics terms $`V'_x \cdot f_{xx}`$. This makes it a true Newton method.

#### Q6. DDP versus iLQR

**Question.** When would you pick DDP over iLQR?

**Short answer.** Pick DDP for strongly nonlinear dynamics near convergence. In most robotics MPC loops, iLQR is enough.

**Answer.**

- Pick DDP when the dynamics are strongly nonlinear over the horizon and you are close to convergence.
- Examples of strong nonlinearity: contacts, large rotations, aerodynamics.
- Then the second-order dynamics terms of DDP give quadratic convergence and better final accuracy.
- In most robotics MPC loops you are warm-started. You run only 1 to 3 iterations per tick.
- Then the Gauss-Newton-like update of iLQR is adequate and cheaper.
- iLQR needs no dynamics Hessians. These are $`n \times (n+m) \times (n+m)`$ tensors.
- Also $`V'_x \cdot f_{xx}`$ can make $`Q_{uu}`$ indefinite. So DDP needs more regularization.
- I default to iLQR with analytic or autodiff Jacobians. I revisit DDP only if convergence stalls.

#### Q7. MPPI weights, temperature and control cost

**Question.** Explain MPPI: the weights, the temperature, the covariance and the control-cost term. What happens as $`\lambda \to 0`$ or $`\lambda \to \infty`$?

**Short answer.** MPPI weights the rollouts by a softmax of the negative cost. A small temperature picks the best rollout. A large one averages all rollouts.

**Answer.** The steps of MPPI:

1. Sample $`N`$ perturbation sequences $`\epsilon^k \sim \mathcal{N}(0, \Sigma)`$ around the nominal $`u_{1:H}`$.
2. Roll them out.
3. Compute $`S^k = \sum_t q(x_t) + \lambda u_{t-1}^\top \Sigma^{-1} \epsilon_{t-1}^k + \phi(x_H)`$.
4. Subtract the minimum $`\beta`$ for numerical stability.
5. Compute the weights $`w^k = \exp(-(S^k - \beta)/\lambda)/\eta`$.
6. Update $`u_t \leftarrow u_t + \sum_k w^k \epsilon_t^k`$.

What each part does:

- The weights are a softmax over the negative cost.
- $`\lambda \to 0`$: the update collapses to the single best rollout. This is greedy, with high variance and a jittery control.
- $`\lambda \to \infty`$: the update averages all samples equally. There is no improvement.
- $`\Sigma`$ sets the exploration magnitude per actuator.
- If $`\Sigma`$ is too small, you never find a way around an obstacle. If it is too large, the average of the samples is a poor control.
- The term $`\lambda u^\top \Sigma^{-1} \epsilon`$ is the KL/free-energy control cost from the information-theoretic derivation.
- It penalizes deviating from the nominal. It keeps the update a proper importance-sampled expectation.
- In practice you add three things:
  - A warm start (shift by one).
  - Smooth or time-correlated noise.
  - A few inner iterations per tick.

#### Q8. Choosing CEM, MPPI or CMA-ES and the settings N, K, H

**Question.** CEM vs MPPI vs CMA-ES: how do you choose, and how do you pick $`N`$, $`K`$ and $`H`$?

**Short answer.** The three methods are one loop with different weights. Choose by the use case. Set $`N`$ by the GPU budget. Set $`K`$ near 5% to 10% of $`N`$. Set $`H`$ to see the effect of the action.

**Answer.** All three are the same loop with different weighting and update rules:

| Method | Weights and update |
|---|---|
| CEM | The top $`K`$ elites with hard 0/1 weights. A full covariance refit. |
| MPPI | Exponential weights. Usually a fixed covariance. |
| CMA-ES / DMD-MPC | Weighted mean and covariance with learning rates. |

How to choose:

- CEM adapts the covariance. So it is good for one-shot planning with few iterations and multimodal costs.
- MPPI is smoother for real-time receding-horizon control, because the update is a soft average and the covariance is fixed.

How to set the numbers:

- $`N`$: set by the GPU budget and the control period. The slide's 8192 samples at 80 Hz is a good anchor.
- $`K`$: around 5% to 10% of $`N`$.
- $`H`$: long enough to see the consequence of the current action. For an assembly insertion that is maybe 0.5 to 1 s at 50 Hz, which is 25 to 50 steps.
- $`H`$ must also be short enough that the model error over the horizon stays below the tolerance.
- A learned terminal value lets you shorten $`H`$.

#### Q9. Terminal cost-to-go

**Question.** Why does the terminal cost-to-go matter and how would you obtain it?

**Short answer.** The terminal cost sums up the future beyond the horizon. A good one allows a short horizon. A zero one makes the controller short-sighted.

**Answer.**

- The MPC objective is $`\sum_{h \lt H} c + V(x_{t+H})`$.
- If $`V`$ is the true optimal cost-to-go, any $`H \ge 1`$ gives the optimal policy (Bellman).
- If $`V = 0`$, the controller is myopic beyond $`H`$.
- It can drive itself into states that are cheap now but expensive later. Example: approaching a hole fast, then being unable to decelerate.

Sources of $`V`$:

- (a) Heuristics. Examples: the distance to the goal, or an LQR quadratic $`\tfrac{1}{2} x^\top P x`$ from the DARE around the goal.
  - The LQR quadratic is exact for the linearized system. It gives stability guarantees.
- (b) Offline learning. Example: a critic trained from logged or simulated rollouts.
  - The value functions of hw4's deep Q-network (DQN) and soft actor-critic (SAC) are exactly such objects.
- (c) Online estimation.

In a learning pipeline:

- The learned $`V`$ lets you trade an expensive long-horizon optimizer for a short one at deployment.
- So the accuracy of $`V`$ directly sets how short $`H`$ can be.
- Errors in $`V`$ show up as systematic behavior differences. The evaluation stage must detect them.

#### Q10. LQR with additive noise

**Question.** What changes in LQR when the dynamics have additive Gaussian noise? When does that reasoning break?

**Short answer.** Nothing changes in the controller. The value only gains a constant. The result fails for multiplicative noise, partial observability, non-quadratic costs and constraints.

**Answer.**

- Nothing changes in the controller. It uses the same $`P_t`$ and $`K_t`$.
- The value gains only a constant: $`q_t = q_{t+1} + \tfrac{1}{2} \operatorname{Tr}(W P_{t+1})`$.
- The reason is that $`\mathbb{E}[w^\top P w] = \operatorname{Tr}(W P)`$, and the cross terms vanish for zero-mean noise.
- This is certainty equivalence.

The reasoning breaks in these cases:

- The noise is multiplicative or depends on $`x, u`$. Then $`W`$ enters the Riccati recursion. The gain becomes more cautious.
- There is partial observability. You need an estimator. Linear-quadratic-Gaussian control (LQG) separates estimation and control, but only for linear-Gaussian systems.
- The costs are non-quadratic or risk-sensitive.
- There are constraints. Noise makes hard constraints probabilistic. You need tube or stochastic MPC.

For sim2real, additive process-noise injection alone does not change what an LQR-type controller wants to do.
Parameter uncertainty (mass, friction) does.

#### Q11. Sources of nonconvexity and convexification

**Question.** Where does nonconvexity come from in a trajectory-optimization problem, and how do you convexify it?

**Short answer.** Obstacles, nonlinear dynamics and nonconvex costs make the problem nonconvex. Convexification is local, so the initialization decides the result.

**Answer.** Three usual sources:

1. Obstacle or keep-out constraints. The complement of a convex set is nonconvex.
2. Nonlinear dynamics. Examples: bilinear terms like $`v \cos\theta`$, and contact complementarity.
3. Nonconvex costs. Examples: orientation errors on $`\mathrm{SO}(3)`$, and the min of distances.

The double-integrator example of the lecture has only source 1. The unicycle has sources 1 and 2.

Convexification:

- Affinize the dynamics around the current trajectory (SQP, SCP, iLQR).
- Replace an obstacle circle by the supporting half-plane at the closest point (the spacecraft figure).
- Keep a trust region so that the linearization remains valid.
- For contacts, use complementarity relaxations or mode sequences.

All of these are local. So the initialization decides which local optimum you get.

#### Q12. MPC solver failure at runtime

**Question.** Your MPC solver fails to converge or returns infeasible at runtime. What does the deployed system do?

**Short answer.** Design for failure up front. Warm start, soften constraints, bound the solver time, keep the last plan, and fall back to a safe controller.

**Answer.** Design for it up front:

1. Warm start from the shifted previous solution. Then most ticks need 1 to 2 iterations.
2. Soften the state constraints with slack variables and large penalties. Then the QP is always feasible. Keep only the input limits hard.
3. Run the solver with a hard iteration or time budget and a monotone-acceptance line search. Then a partial solve is still a descent step.
4. Keep the last feasible plan and execute its next element. The plan already carries feedback gains if it came from iLQR.
5. Have a watchdog that falls back to a safe controller. Examples: hold position with impedance control, or LQR to the last safe state.
   - The watchdog acts when the solver returns NaNs, violates limits, or misses its deadline for $`k`$ ticks.
6. Log every fallback with the state. Then the evaluation pipeline can turn the logs into regression tests.

The systems-level point: solver health is a first-class signal that should flow into the data pipeline.

#### Q13. Trust region in SQP

**Question.** Why is a trust region needed in SQP and how would you adapt it?

**Short answer.** The QP is valid only near the current point. A trust region keeps the step there. Adapt its size by the ratio of true to predicted decrease.

**Answer.**

- The QP uses a Taylor expansion that is valid only near $`z^{(i)}`$.
- Without a bound on the step, the QP can jump to a point with these problems:
  - The linearized obstacle half-plane has rotated away.
  - The affinized dynamics are wrong.
- Then the "improvement" is fictitious. So the iteration oscillates or diverges.
- The unicycle example needs 12 iterations even with a trust region.
- The trust region $`\lVert z - z^{(i)} \rVert \le \epsilon`$ keeps the steps inside the validity region.

The adaptation is standard trust-region logic:

- Compute the ratio $`\rho = (\text{true cost decrease}) / (\text{model-predicted decrease})`$.
- If $`\rho`$ is close to 1, grow $`\epsilon`$ (for example by a factor of 2).
- If $`\rho`$ is small or negative, shrink $`\epsilon`$ (by a factor of 0.5) and reject the step.
- When constraints are present, use a merit function that includes the constraint violation for the ratio.

#### Q14. Choosing Q and R and stabilizing conditions

**Question.** Infinite-horizon LQR: how do you choose $`Q`$ and $`R`$, and what conditions guarantee a stabilizing gain?

**Short answer.** Stabilizability and detectability guarantee a stabilizing gain. Bryson's rule gives a first choice of $`Q`$ and $`R`$. Then tune in closed-loop simulation.

**Answer.** Conditions:

- $`(A, B)`$ is stabilizable (the uncontrollable modes are stable).
- $`(A, Q^{1/2})`$ is detectable (the unstable modes are penalized).
- Then the DARE has a unique positive semidefinite stabilizing solution, and $`\rho(A - BK) \lt 1`$.

Tuning:

- Start with Bryson's rule: $`Q_{ii} = 1/(\text{max acceptable } x_i)^2`$ and $`R_{jj} = 1/(\text{max acceptable } u_j)^2`$.
- Then iterate on closed-loop simulations.
- Raise $`R`$ to reduce actuator saturation and noise amplification.
- Raise the entries of $`Q`$ for the errors that matter. Example: tool-tip position versus joint velocity.
- For an arm you often design in task space (a linearization around the target pose). Then you map to joint torques with the Jacobian.
- Along a planned trajectory, use the gain schedule from the finite-horizon backward pass (TVLQR). Do not use a single DARE gain.

#### Q15. A planner that ignores dynamics

**Question.** "Dynamics matters": give a concrete example of what goes wrong when a planner ignores dynamics.

**Short answer.** A planner that ignores dynamics gives paths that the robot cannot follow. The tracker fails or grazes the obstacle.

**Answer.**

- The lecture's pair: the same start, goal and obstacle give a smooth arc for the double integrator.
- For the unicycle they give a very different, curvature-limited path.
- A geometric planner that ignores the nonholonomic constraint produces paths with lateral motion that the unicycle cannot execute.
- So the tracking controller either fails or grazes the obstacle.
- The analog in manipulation: planning a fast insertion in joint-position space without torque limits or contact dynamics.
- The low-level controller saturates. The trajectory lags. A position-controlled insertion turns into a jam.
- So a learned policy trained on kinematic demonstrations should be evaluated on the dynamic system.
- Data for imitation learning should come from executions that respected the true dynamics.

#### Q16. MPC versus a learned policy and how to combine them

**Question.** MPC/trajectory optimization versus a learned policy for a precision task: how do you decide, and how do you combine them?
The learned policy is behavior cloning (BC) or a vision-language-action (VLA) policy.

**Short answer.** Decide by what you can model versus what you can collect. Combine them by a hierarchy, by a warm start or a learned value, or by MPC as the teacher.

**Answer.** Decide by what you can model versus what you can collect.

| Option | Wins when | Weak points |
|---|---|---|
| MPC | You have a good dynamics model, an explicit cost and hard constraints (joint, torque and force limits, keep-out zones). | It loses when perception is the bottleneck (contact geometry of a new part, deformable cables). It also loses when the cost is hard to write. |
| Learned policy | Demonstrations are cheap and the task is perceptually rich. | It has no constraint guarantees. Its failure modes are silent. |

- MPC gives you interpretability and guarantees.

In practice you combine them in three ways:

1. Hierarchy. The learned policy outputs a short reference (an action chunk, exactly hw3's action chunking). An MPC/TVLQR/impedance tracker executes it under constraints at high rate.
2. The learned policy as a proposal or warm start for the optimizer. Or a learned value as the MPC terminal cost. Then the optimizer only refines.
3. MPC as the expert or teacher. Generate demonstrations or Dataset Aggregation (DAgger) labels in simulation with an MPC that has privileged state. Then distill them into a vision policy.

The structural link:

- An action chunk of length $`k`$ executed open loop is an MPC with $`H = k`$. It skips re-planning for $`k`$ steps.
- Temporal ensembling of overlapping chunks is a cheap way to recover some of the receding-horizon feedback.

#### Q17. Sampling-based MPC with a learned model

**Question.** How would you use sampling-based MPC with a learned dynamics model, and what can go wrong?

**Short answer.** Replace $`f`$ with a learned model and run MPPI or CEM on GPU batches. The main risk is model exploitation.

**Answer.**

- Replace $`f`$ with a learned model (an ensemble or latent dynamics). Run MPPI/CEM on GPU batches.
- This is the bridge to the next lecture (MBRL).
  The planning is in the style of probabilistic ensembles with trajectory sampling (PETS).
- The main failure is model exploitation. The optimizer finds action sequences where the learned model is optimistic and wrong.
- This happens especially outside the training distribution.

Mitigations:

- Use ensemble disagreement as a cost penalty or as a cap on the horizon.
- Use short horizons plus a learned value.
- Use trajectory sampling across the ensemble members (average the cost over the models).
- Constrain the actions to the data support.

From a pipeline perspective, the planner is also a data-collection engine.
The states where the ensemble disagrees are the most valuable states to collect next.
This turns MPC into an active-learning loop.

#### Q18. Optimal controller as a data generator

**Question.** Using an optimal controller as a data-generation engine: what design decisions ripple downstream?

**Short answer.** An MPC or iLQR expert gives unlimited, consistent demonstrations. Its design choices become hidden choices of the dataset.

**Answer.**

- An MPC/iLQR expert in simulation gives unlimited, consistent, near-optimal demonstrations with privileged state.
- It can serve as the DAgger labeler.

Decisions that propagate:

1. The expert's cost weights define the behavior style that the student imitates (aggressive versus conservative approach speeds). So they become a hidden hyperparameter of the dataset.
2. The expert is deterministic. So the demonstrations lack the action diversity that a multimodal policy needs.
   Inject state noise or reset diversity in the style of DART (Disturbances for Augmenting Robot Trajectories). Otherwise the student is brittle.
3. The expert may use privileged information that the student cannot observe. Then the imitation gap appears as a systematic failure in specific states.
   - DAgger fixes this only if the expert can label off-distribution states. MPC can.
4. An expert that is too good in sim and exploits sim physics (penetration, ideal friction) poisons sim2real.

Therefore:

- Evaluation must compare student versus expert on the same held-out scenes. It must do this on the real system as well.
- Data valuation should down-weight demonstrations whose expert cost was anomalous.

#### Q19. iLQR in numpy for a 2-DoF arm

**Question.** Walk me through implementing iLQR in numpy for an arm with 2 degrees of freedom (2-DoF). Where do the numerical problems come from?

**Short answer.** Loop: simulate, linearize, run the backward pass, run the forward pass with a line search. Numerical trouble comes from $`Q_{uu}`$, scaling, unstable systems and contact.

**Answer.** The loop:

1. Forward-simulate the nominal $`u`$ to get $`x`$.
2. Compute $`f_x`$, $`f_u`$ (finite differences, analytic, or autodiff) and the cost derivatives for each step.
3. Run the backward pass. Compute $`Q_x`$, $`Q_u`$, $`Q_{xx}`$, $`Q_{ux}`$, $`Q_{uu}`$, the gains $`\kappa_t`$, $`\mathcal{K}_t`$, and $`V_x`$, $`V_{xx}`$, from $`T-1`$ down to 1.
4. Run the forward pass with a line search $`\alpha \in \{1, 0.5, 0.25, \ldots\}`$. Use $`u = u_{\text{nom}} + \alpha \kappa + \mathcal{K} (x - x_{\text{nom}})`$ on the true dynamics.
5. Accept the step if the cost decreased. Otherwise shrink $`\alpha`$.
6. Stop when the cost change is below the tolerance.

Numerical problems:

- $`Q_{uu}`$ is not positive definite. Regularize with $`\rho I`$. Increase $`\rho`$ on failed line searches. Decrease it on success.
- The costs are badly scaled. Normalize the state and action units.
- A long horizon with an unstable open-loop system. The forward pass diverges. Shorten the horizon or initialize with a stabilizing controller.
- Finite-difference Jacobians with discontinuous contact dynamics. Use smooth contact models or sampling-based methods instead.

#### Q20. Linearizing around an equilibrium or a trajectory

**Question.** What is the practical difference between "linearizing around an equilibrium" and "linearizing around a trajectory"?

**Short answer.** An equilibrium gives one fixed gain that works near that point. A trajectory gives time-varying gains that work along the whole motion.

**Answer.**

- Around an equilibrium you get a single time-invariant $`(A, B)`$ and one LQR gain. It is valid only near that operating point. This is classical stabilization.
- Around a trajectory you get time-varying $`(A_t, B_t, g_t)`$ along the nominal path.
- Then you use the general LQR recursion with the feedforward $`k_t`$ and the gains $`K_t`$ (TVLQR).
- This is valid along the whole motion. SQP and iLQR do this at every iteration.
- The slide stresses the distinction because students tend to linearize once at the goal.
- Then they wonder why the controller fails far from it.

#### Q21. Taxonomy mapped to robot rates

**Question.** How does the lecture's taxonomy map to what runs on a real robot at different rates?

**Short answer.** A planner runs at a low rate. An MPC or TVLQR tracker runs at a higher rate. A torque loop runs at the highest rate.

**Answer.** The typical stack:

| Layer | Method | Rate | Job |
|---|---|---|---|
| Planner / TO | SQP or iLQR | 1 to 20 Hz | Produces a reference with feedback gains |
| Tracker | MPC or TVLQR | 100 to 1000 Hz | Executes the reference |
| Joint-level loop | Torque / impedance | 1 to 4 kHz | Handles the physics |

- Sampling-based MPC can replace the middle layer when the dynamics are non-differentiable and a GPU is on the robot.
- A learned policy usually sits at the planner level (1 to 30 Hz). It produces action chunks.
- Every layer below the learned policy is where constraints and safety live.
- So evaluation must exercise the full stack, not just the policy in isolation.

## 6. How this connects to the Agile Robots job

> **Plain words.** Eight points that link the lecture to the Agile Robots role.

**Source.** The job brief.

**Company context.** The text uses only what the job brief states:

- Agile Robots SE, Munich.
- Production site in Kaufbeuren, 2300+ employees.
- Mission: "bridge AI and robotics with force-moment sensing + image processing for intelligent precision assembly".

Any further statement about the company's internal control stack is **unverified**.
The points below phrase it as a general engineering assumption.

#### Point 1. MPC versus learned policies for precision assembly

- Insertion, screwing and peg-in-hole are constraint-dominated tasks (force limits, keep-out zones, tolerances).
- In these tasks, classical optimal control still sets the bar for reliability.
- Perception and part variability push toward learned policies (VLA / diffusion / chunked BC).
- The lecture gives the vocabulary for the hybrid that a senior engineer should propose:
  - A learned policy proposes an action chunk or a reference trajectory.
  - An MPC/TVLQR/impedance tracker with hard constraints executes it at high rate.
  - A learned value function shortens the MPC horizon.
- Force-moment sensing enters as a state-dependent cost or constraint in the MPC stage cost. The cost $`c_t`$ includes the wrench error.
- This is exactly the $`X_t`$ and $`c_t`$ design decision from slide 6.

#### Point 2. Action chunking is receding-horizon control without re-planning

- hw3's action chunking and the MPC of this lecture are the same object with different re-planning periods.
- This framing lets you reason about a data decision as a control decision:
  - The data decision is the chunk length in the training set.
  - The control decision is the effective $`H`$ and the feedback latency.
- It is a good example of the "decision at one stage affects another" systems thinking that the role asks for.

#### Point 3. Optimal control as a data-generation engine

- iLQR/SCP/MPPI experts with privileged state in MuJoCo/Isaac Sim can generate unlimited demonstrations and DAgger labels.
- The labels serve imitation learning and VLA post-training.
- The experts can run on procedurally generated scenes.
- The numbers of the lecture anchor how cheap this is: 8192 samples, $`H = 40`$, 80 Hz on a laptop GPU.
- The pipeline consequences are the kind of trade-offs to bring up unprompted:
  - The expert cost weights become dataset hyperparameters.
  - Deterministic experts need injected diversity.
  - Sim-exploiting experts poison sim2real.

#### Point 4. Data valuation via value functions and model disagreement

- The terminal cost-to-go $`V_t`$ learned from offline data (slide 12) is a data-value signal.
- The ensemble disagreement in MBRL planners is another data-value signal.
- New data has the highest marginal value in states where $`V`$ is uncertain or the dynamics ensemble disagrees.
- This links optimal control to the coreset/active-learning items in the "beneficial" list.

#### Point 5. Evaluation frameworks

- An MPC with the true simulator model is a strong, interpretable baseline for every learned policy.
- Cost-based metrics are objective evaluation signals in sim and on hardware. The metrics are $`\sum c_t`$, constraint violations and solver fallbacks.
- Sampling-based MPC tolerates non-differentiable costs.
- So the same cost can be an evaluation metric and a planner objective.
- This keeps evaluation and data generation consistent.

#### Point 6. Sim2real and real-to-sim

- LQR's certainty-equivalence result tells you that additive noise randomization alone does not change what an optimal controller does.
- Parameter uncertainty (mass, friction, compliance) does change it.
- That argues for system identification or residual-dynamics learning (Neural-Fly style) as the real-to-sim step.
- Domain randomization on the identified parameters follows.
- Feedback gains from iLQR/TVLQR make sim-generated trajectories executable on real hardware despite model error.

#### Point 7. Deployment

- The practical MPC points of the lecture translate directly into the "reliable, automatic deployment on robotic platforms" responsibility.
- The MPC points are:
  - Warm start by shifting.
  - Terminal cost.
  - Trust region.
  - Solver time budgets.
  - GPU-parallel rollouts.
- The deployment items are:
  - Real-time budgets.
  - Fallbacks when a solver fails.
  - C++ inner loops with Python orchestration.
  - Logging of solver health as a first-class data stream for the next training round.

#### Point 8. Interview-simulation use

What to expect from each kind of interviewer:

| Interviewer | Likely probes |
|---|---|
| Systems | [Q1](#q1-mpc-in-two-minutes-and-the-first-action), [Q4](#q4-complexity-of-qp-lqr-and-sampling), [Q9](#q9-terminal-cost-to-go), [Q12](#q12-mpc-solver-failure-at-runtime), [Q16](#q16-mpc-versus-a-learned-policy-and-how-to-combine-them), [Q18](#q18-optimal-controller-as-a-data-generator) |
| Research scientist | [Q3](#q3-riccati-recursion-derivation), [Q5](#q5-sqpscp-versus-ilqrddp), [Q7](#q7-mppi-weights-temperature-and-control-cost), [Q10](#q10-lqr-with-additive-noise) |
| Coding round | A numpy LQR/iLQR or CEM/MPPI loop on a double integrator ([Q19](#q19-ilqr-in-numpy-for-a-2-dof-arm)) |

- The coding loop depends only on numpy.
- It is consistent with the toolchain constraint of the simulation.
