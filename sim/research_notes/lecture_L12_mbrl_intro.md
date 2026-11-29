# Model-based RL and control basics: CMU 16-831 lecture 12 digest

> **In one sentence.** This note answers what model-based RL is, how it combines with model-free RL, and which control basics it needs.
> The basics: stability, Lyapunov functions, robust and adaptive control, LQR and linearization.

| Item | Value |
|---|---|
| Topic | Lecture digest of CMU 16-831 L12 "Introduction to Model-based RL and Control" |
| Source | [Lecture_12-MBRL_Intro.pdf](../materials/Lecture_12-MBRL_Intro.pdf) (42 slides). CMU 16-831 Introduction to Robot Learning, Spring 2024. Instructor: Guanya Shi (LeCAR lab, CMU Robotics Institute). Several early slides credit CS285 (UC Berkeley). The stability slides cite Astrom and Murray, Feedback Systems |
| Compiled | The original note gives no date |
| Read this when | You need the control basics behind model-based RL. Or you prepare interview answers that link control theory to robot learning ([section 5](#5-interview-questions-derivable-from-this-lecture), [section 6](#6-connection-to-the-agile-robots-role)) |
| Search words | model-based RL, MBRL, MFRL, optimal control, LQR, Riccati, Lyapunov, stability, ISS, adaptive control, MRAC, residual RL, RMA, CBF, feedback linearization |

## At a glance

1. **MBRL is optimal control with an unknown model.** Both minimize a sum of costs under the dynamics and the constraints.
   See [S10](#s10-the-unified-problem) and [section 3.2](#32-the-unified-optimal-control-and-mbrl-problem).
2. **Model-free RL is general but costly.** It has high variance, poor sample complexity and a safety dilemma. See [S6](#s6-pros-and-cons-of-trial-and-error).
3. **Four ways combine MFRL with models.** Learn a simulator, or build a hybrid (superposition or hierarchical).
   Condition the policy on a model, or guard it with a safety filter.
   See [S18](#s18-example-1-learn-a-simulator-and-do-mfrl) to [S22](#s22-example-4-mfrl-filteredguidedguarded-by-model-based-control).
4. **Stability has three levels.** Stable, asymptotically stable, exponentially stable. For linear systems, the last two coincide. See [section 3.3](#33-stability-definitions).
5. **Exponential stability implies robustness (ISS).** A bounded disturbance gives a bounded error ball. See [S33](#s33-uncertainty-and-input-to-state-stability) and [S34](#s34-integral-control).
6. **A double integrator needs damping.** P control only makes it oscillate. PD control makes it exponentially stable. See [section 3.4](#34-worked-examples).
7. **Integral control is the simplest adaptive control.** It removes a constant disturbance. See [S34](#s34-integral-control) and [S35](#s35-adaptive-control-recipe).
8. **LQR gives the optimal linear feedback gain.** A Riccati equation gives the gain, and the closed loop is stable under mild assumptions. See [section 3.7](#37-linear-systems-and-continuous-time-lqr).
9. **Linearization makes a nonlinear model linear near one point.** The planar drone at hover becomes two chains of integrators. See [section 3.8](#38-linearization-and-the-planar-drone).

## Big picture

```mermaid
flowchart TD
    A["Model-free RL: trial and error"] --> C["MFRL + models: four ways to combine"]
    B["MBRL: optimal control with an unknown model"] --> C
    B --> D["Part 1, this lecture: control basics"]
    B --> J["Part 2, lecture L13: MPC, discrete LQR, iLQR, DDP"]
    B --> K["Part 3, later: model learning"]
    D --> E["Stability and Lyapunov"]
    E -- "exponential stability implies robustness" --> F["Uncertainty: robust control, ISS, integral control"]
    F -- "integral control is the simplest adaptive control" --> G["Adaptive control: MIAC, MRAC"]
    D --> I["Linearization and feedback linearization"]
    I -- "LQR designs the policy for the linearized model" --> H["Linear systems and LQR"]
    I -- "the local model for SQP, SCP, iLQR, DDP" --> J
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
- [2. Key ideas slide-by-slide](#2-key-ideas-slide-by-slide)
- [3. Key equations and algorithms](#3-key-equations-and-algorithms)
  - [3.1 Dynamics models and the RL/control objective](#31-dynamics-models-and-the-rlcontrol-objective)
  - [3.2 The unified optimal-control and MBRL problem](#32-the-unified-optimal-control-and-mbrl-problem)
  - [3.3 Stability definitions](#33-stability-definitions)
  - [3.4 Worked examples](#34-worked-examples)
  - [3.5 Lyapunov sufficient conditions](#35-lyapunov-sufficient-conditions)
  - [3.6 Adaptive control recipe](#36-adaptive-control-recipe)
  - [3.7 Linear systems and continuous-time LQR](#37-linear-systems-and-continuous-time-lqr)
  - [3.8 Linearization and the planar drone](#38-linearization-and-the-planar-drone)
  - [3.9 Residual RL](#39-residual-rl)
  - [3.10 Iterative Residual Policy](#310-iterative-residual-policy)
- [4. Claims and numbers worth remembering](#4-claims-and-numbers-worth-remembering)
- [5. Interview questions derivable from this lecture](#5-interview-questions-derivable-from-this-lecture)
- [6. Connection to the Agile Robots role](#6-connection-to-the-agile-robots-role)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| "reconstructed" | The slide rendering was ambiguous. The equation is the standard form from control theory. |
| "verified numerically", "(verified)", **Check.** | The author re-derived the result numerically with numpy before writing it down. |
| "from memory, unverified" | A paper detail beyond what the slides show. |
| "unverified" | In section 6: a statement about Agile Robots beyond the job description. The note states it as an assumption. |
| **Plain words.**, **Short answer.** | Our restatement in everyday words. It adds no fact. |
| **Source.** | The slides, papers and textbooks behind a block. |
| S1 to S41 | Slide numbers of the deck. "S12 to S14" is a group of slides. |
| Q1 to Q21 | The interview questions of section 5. |

How the author produced the original digest:

- The author read every slide as an image.
- The author transcribed the equations from the slides. Where the rendering was ambiguous, the author reconstructed them from standard control theory and marked them "reconstructed".
- The author re-derived these results numerically with numpy before writing them down:
  - All closed-form solutions in section 3.
  - The PI disturbance-rejection claim.
  - The LQR example.
  - The 2-D drone linearization.
- The numerical tools: RK4 integration, a backward Riccati ODE, finite-difference Jacobians.

Position in the course:

- This is the first lecture of Topic Group 5 (model-based RL).
- It motivates MBRL and control versus model-free RL.
- It surveys real-world MBRL and control systems, and the four ways to combine MFRL with models.
- It covers Part 1 of the topic group: control-theory basics.
  The basics: stability, Lyapunov, robustness and ISS, adaptive control, LQR, linearization, feedback linearization.
- Part 2 (MPC, discrete LQR, SQP/SCP, iLQR/DDP, sampling-based MPC) is lecture L13: [lecture L13 digest](lecture_L13_optimal_control.md). The original adds: "if a teammate wrote it".
- Part 3 (model learning, Dreamer, MBRL+MFRL) is later in the course and not in our materials.

| Goal | Read |
|---|---|
| Get the main idea: MBRL versus MFRL | [Section 1](#1-outline-of-the-deck), [S4](#s4-recap-of-the-rl-objective), [S10](#s10-the-unified-problem), [S11](#s11-open-loop-versus-closed-loop) |
| See how real systems combine learning and models | [S15](#s15-champion-level-drone-racing) to [S22](#s22-example-4-mfrl-filteredguidedguarded-by-model-based-control), [section 3.9](#39-residual-rl), [section 3.10](#310-iterative-residual-policy) |
| Learn the control basics with the formulas | [Section 3.3](#33-stability-definitions) to [section 3.8](#38-linearization-and-the-planar-drone) |
| Prepare for the interview | [Section 4](#4-claims-and-numbers-worth-remembering), [section 5](#5-interview-questions-derivable-from-this-lecture), [section 6](#6-connection-to-the-agile-robots-role) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Dynamics model | The rule that tells how the state changes under an input. | [Section 3.1](#31-dynamics-models-and-the-rlcontrol-objective) |
| Model-free RL | RL that never learns the transition dynamics. It learns from trial and error. | [S4](#s4-recap-of-the-rl-objective) |
| Model-based RL | Optimal control with an unknown model that the system identifies or learns. | [Section 3.2](#32-the-unified-optimal-control-and-mbrl-problem) |
| System identification | Fit the unknown parameters of a known model structure. | [S7](#s7-what-if-we-know-the-transition-dynamics) |
| Open-loop plan | A fixed sequence of states and inputs, computed in advance. | [S11](#s11-open-loop-versus-closed-loop) |
| Closed-loop policy | A rule $`u = \pi(x)`$ that reads the state at each step. | [S11](#s11-open-loop-versus-closed-loop) |
| Time-optimal control | An optimal-control problem in which the horizon is a decision variable. | [S10](#s10-the-unified-problem) |
| Residual | A learned correction on top of a simulator or a hand-made controller. | [S15](#s15-champion-level-drone-racing), [S19](#s19-example-2a-residual-rl) |
| Privileged factors | Quantities that only the simulator knows, such as mass and friction. | [S21](#s21-example-3-mfrl-conditioned-on-or-augmented-by-a-model) |
| Delta dynamics network | A network that predicts how the trajectory changes when the action changes. | [Section 3.10](#310-iterative-residual-policy) |
| Safety filter | A model-based layer that changes the action of a learned policy to keep the system safe. | [S22](#s22-example-4-mfrl-filteredguidedguarded-by-model-based-control) |
| Equilibrium | A state and an input at which the dynamics give zero change. | [S39](#s39-linearization) |
| Stable | Runs that start near each other stay near each other. | [Section 3.3](#33-stability-definitions) |
| Asymptotically stable | Stable, and the runs converge. | [Section 3.3](#33-stability-definitions) |
| Exponentially stable | The runs converge at least as fast as an exponential decay. | [Section 3.3](#33-stability-definitions) |
| Input-to-state stability | Under a disturbance, the state converges to an error ball proportional to the disturbance. | [S33](#s33-uncertainty-and-input-to-state-stability) |
| Lyapunov function | An energy-like positive-definite function. Its decrease proves stability. | [S32](#s32-lyapunov-methods) |
| Single integrator, double integrator | The systems $`\dot{x} = u`$ and $`\ddot{x} = u`$. | [S30](#s30-single-integrator), [S31](#s31-double-integrator) |
| Critically damped | The characteristic polynomial has a double root. Here: $`(s + 1)^2`$, a double pole at -1. | [Section 3.4](#34-worked-examples) |
| Integral control | A controller term that adds the integral of the state. It removes a constant disturbance. | [S34](#s34-integral-control) |
| Adaptive control | Control that estimates unknown system parameters while it runs. | [S35](#s35-adaptive-control-recipe) |
| Feedforward term | The desired acceleration $`\ddot{x}_d`$ in the tracking law. | [S36](#s36-trajectory-tracking) |
| Hurwitz matrix | A matrix whose eigenvalues all have a strictly negative real part. | [S37](#s37-linear-systems) |
| Algebraic Riccati equation | The matrix equation that gives $`P`$, and so the LQR gain. | [S38](#s38-lqr) |
| Linearization | Replace a nonlinear model by its Jacobians at one point. | [S39](#s39-linearization) |
| Feedback linearization | Cancel a known nonlinear term with the input. Then the system is linear. | [S41](#s41-feedback-linearization) |
| Hover | The drone equilibrium $`v = 0`$, $`\theta = 0`$, $`\omega = 0`$, $`T = g`$, $`\tau = 0`$. | [S26](#s26-the-2-d-drone-planar-quadrotor) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`x`$, $`u`$ | The state and the input of control. | [S8](#s8-the-mbrl-and-control-recipe) |
| $`s`$, $`a`$, $`r`$ | The state, the action and the reward of RL. | [S8](#s8-the-mbrl-and-control-recipe) |
| $`c_t`$ | The cost at time $`t`$. | [S10](#s10-the-unified-problem) |
| $`f`$, $`f_t`$ | The dynamics. | [S1](#s1-title) |
| $`\pi_\theta`$, $`\theta`$ | The policy and its parameters. In the drone example, $`\theta`$ is the tilt angle. | [S4](#s4-recap-of-the-rl-objective) |
| $`\tau`$ | A trajectory. In the drone example: the torque. | [S4](#s4-recap-of-the-rl-objective), [S26](#s26-the-2-d-drone-planar-quadrotor) |
| $`T`$ | The horizon. In the drone example: the total thrust. | [S10](#s10-the-unified-problem), [S26](#s26-the-2-d-drone-planar-quadrotor) |
| $`T_i`$, $`\delta a_i`$ | The observed trajectory and a delta action of Iterative Residual Policy. | [S17](#s17-iterative-residual-policy) |
| $`\mathcal{X}_t`$, $`\mathcal{U}_t`$ | The state constraints and the input constraints. | [S10](#s10-the-unified-problem) |
| $`J`$ | The RL objective or the LQR cost. In the drone example: the inertia. | [S5](#s5-reinforce), [S38](#s38-lqr) |
| $`\pi_H`$, $`\pi_m`$, $`\pi_{\text{RL}}`$ | A hand-engineered controller, a model-based controller and an RL policy. | [S19](#s19-example-2a-residual-rl), [S20](#s20-example-2b-cajun) |
| $`z_t`$, $`\hat{z}_t`$ | The environment latent of RMA and its estimate. | [S21](#s21-example-3-mfrl-conditioned-on-or-augmented-by-a-model) |
| $`d`$ | The disturbance. In the drone example: the arm length in $`\tau = (T_2 - T_1)\, d`$. | [S33](#s33-uncertainty-and-input-to-state-stability) |
| $`p`$, $`v`$, $`\omega`$, $`m`$, $`g`$ | Position, velocity, angular rate, mass and gravity of the drone. | [S26](#s26-the-2-d-drone-planar-quadrotor) |
| $`\alpha`$, $`\beta`$, $`\gamma`$ | Positive constants in the stability bounds. | [Section 3.3](#33-stability-definitions) |
| $`\epsilon`$, $`\delta`$ | The distances in the definition of stability. | [Section 3.3](#33-stability-definitions) |
| $`V`$, $`\dot{V}`$ | A Lyapunov function and its time derivative. | [S32](#s32-lyapunov-methods) |
| $`\lambda_{\min}(K)`$ | The smallest eigenvalue of $`K`$. | [S32](#s32-lyapunov-methods) |
| $`k`$, $`K_P`$, $`K_D`$ | The proportional gain and the derivative gain. | [S30](#s30-single-integrator), [S36](#s36-trajectory-tracking) |
| $`x_d`$, $`e`$ | The reference and the tracking error $`e = x - x_d`$. | [S36](#s36-trajectory-tracking) |
| $`a`$, $`\hat{a}`$ | In adaptive control: the unknown parameters and their estimate. | [S35](#s35-adaptive-control-recipe) |
| $`A`$, $`B`$ | The matrices of a linear system $`\dot{x} = Ax + Bu`$. | [S37](#s37-linear-systems) |
| $`K`$, $`K^*`$ | A gain matrix and the optimal LQR gain. | [S37](#s37-linear-systems), [S38](#s38-lqr) |
| $`A_{CL}`$ | The closed-loop matrix $`A - BK`$. | [S37](#s37-linear-systems) |
| $`Q`$, $`R`$, $`P`$ | The state weight, the input weight and the Riccati solution of LQR. | [S38](#s38-lqr) |
| $`x_e`$, $`u_e`$ | The point of linearization. | [S39](#s39-linearization) |
| $`g(x)`$ | The known nonlinear term in feedback linearization. | [S41](#s41-feedback-linearization) |
| $`u'`$ | The auxiliary input in feedback linearization. In residual RL: the executed action. | [S41](#s41-feedback-linearization), [S19](#s19-example-2a-residual-rl) |
| $`h(x)`$ | The function that defines the safety set $`h(x) \ge 0`$. | [Q15](#q15-safe-autonomous-data-collection-rollouts) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| RL | reinforcement learning |
| MFRL | model-free RL |
| MBRL | model-based RL |
| MPC | model predictive control |
| MPPI | model predictive path integral |
| LQR | linear quadratic regulator |
| iLQR | iterative LQR |
| DDP | differential dynamic programming |
| SQP | sequential quadratic programming |
| SCP | sequential convex programming |
| QP | quadratic program |
| ARE | algebraic Riccati equation |
| HJB | Hamilton-Jacobi-Bellman (equation) |
| PMP | Pontryagin maximum principle |
| ODE | ordinary differential equation |
| ISS | input-to-state stability |
| P, PD, PI, PID | proportional, proportional-derivative, proportional-integral, proportional-integral-derivative (control) |
| MIAC | model identification adaptive control |
| MRAC | model reference adaptive control |
| ID, sysID | system identification |
| SISO | single-input single-output |
| CBF | control barrier function |
| SafeDPA | Safe Deep Policy Adaptation |
| RMA | Rapid Motor Adaptation |
| DATT | Deep Adaptive Trajectory Tracking |
| CAJun | continuous adaptive jumping with a learned centroidal controller |
| IRP | Iterative Residual Policy |
| COM | center of mass |
| IMU | inertial measurement unit |
| VIO | visual-inertial odometry |
| MLP | multilayer perceptron |
| RK4 | fourth-order Runge-Kutta integration |
| IL | imitation learning |
| VLA | vision-language-action |
| LLM | large language model |
| PCB | printed circuit board |
| CI | continuous integration |
| TRI | Toyota Research Institute |
| CMU | Carnegie Mellon University |
| UW | University of Washington |

## 1. Outline of the deck

> **Plain words.** The deck starts with model-free reinforcement learning (RL).
> It then shows why a model helps and which real systems use models.
> Control theory fills the rest of the deck.

| Slides | Block | Content |
|---|---|---|
| 1 to 3 | Front matter | Title (Neural-Fly, MIT van Rees fluid dynamics, UW off-road racer as motivating pictures). Recording reminder. Course structure (Topic group 5 is model-based RL, MBRL). |
| 4 to 6 | Recap: model-free RL (MFRL) | RL objective. REINFORCE. Pros and cons of trial and error. |
| 7 to 11 | Why models | When we know or can learn the dynamics. The MBRL/control recipe. Notation (RL versus control). Goals of model-based control. The unified optimal-control problem. Open-loop planning versus closed-loop policy. "MBRL = optimal control with an unknown model". |
| 12 to 17 | Real-world applications | Without learning: Apollo 11, Boston Dynamics Atlas, off-road sampling-based Model Predictive Control (MPC). With learning: champion drone racing, Neural-Fly, Iterative Residual Policy. Drone racing learns perception and dynamics residuals. Neural-Fly: a meta-learned model and adaptive control. Iterative Residual Policy: learned delta-dynamics for rope whipping. |
| 18 to 22 | MFRL + MBRL/control | Four ways to combine. 1: learn a simulator and do MFRL (real to sim to real). 2: hybrid/residual (Residual RL, CAJun). 3: MFRL conditioned on or augmented by a model (RMA, DATT). 4: MFRL filtered/guarded by model-based control (control barrier function (CBF) safety filter, SafeDPA). |
| 23 to 24 | Topic-group outline | Part 1: control basics. Part 2: decision-making with known dynamics. Part 3: learning unknown dynamics. |
| 25 to 27 | Control theory basics | Goals of feedback design. Why continuous time. The 2-D drone running example. The intuitive meaning of stability, robust, adaptive, linearization and the linear quadratic regulator (LQR). |
| 28 to 32 | Stability | Definitions (stable, asymptotically stable, exponentially stable). Single-integrator and double-integrator examples (proportional (P) and proportional-derivative (PD) control). Lyapunov functions. |
| 33 to 35 | Uncertainty and adaptation | Disturbances, robust control, input-to-state stability (ISS). Integral (PI, proportional-integral) control as the simplest adaptive control. The general adaptive-control recipe. MIAC (model identification adaptive control) vs MRAC (model reference adaptive control). |
| 36 | Trajectory tracking | PD feedback + feedforward acceleration. Error dynamics. |
| 37 to 38 | Linear systems and LQR | Closed loop $`A - BK`$ and the Hurwitz condition. Continuous-time LQR, Riccati equation, optimal and stable. |
| 39 to 41 | Linearization | Jacobian linearization about an equilibrium (and about a non-equilibrium point). The 2-D drone linearized at hover. Feedback linearization (cancel a known nonlinearity $`g(x)`$). |
| 42 | Thank you | -- |

## 2. Key ideas slide-by-slide

Each block condenses one slide or one slide group.

> **Plain words.** One short block for each slide.
> The blocks follow the order of the deck.

#### S1. Title

> **Plain words.** A model tells how a machine moves. The lecture uses two forms of a model.

Two model forms frame the whole lecture:

| Form | Model |
|---|---|
| Continuous time | $`\dot{x} = \frac{dx}{dt} = f(x, u)`$ |
| Discrete time | $`x_{t+1} = f(x_t, u_t)`$ |

**Example.** The motivating images:

- Quadrotor aerodynamics in wind (Neural-Fly).
- Fluid dynamics (MIT van Rees lab).
- Off-road vehicle dynamics (UW racer).

**Idea.** Dynamics are everywhere and often partially known.

#### S4. Recap of the RL objective

**Source.** CS285 slide.

> **Plain words.** Pick the policy that gives the highest total reward.

The trajectory distribution and the objective:

```math
\begin{aligned}
p_\theta(\tau) &= p(s_1) \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)
\\ \theta^* &= \arg\max_\theta \mathbb{E}_{\tau \sim p_\theta(\tau)}\left[ \sum_t r(s_t, a_t) \right]
\end{aligned}
```

The same objective holds for model-free and model-based RL.
Model-free RL treats $`p(s' \mid s, a)`$ as unknown.
It "does not even attempt to learn it".

#### S5. REINFORCE

> **Plain words.** Run the policy. Then make the actions of the runs with high reward more likely.

**Steps.**

1. Sample trajectories from $`\pi_\theta`$.
2. Estimate the gradient $`\nabla J`$. The formula is below the list.
3. Update the parameters: $`\theta \leftarrow \theta + \alpha \nabla J`$.

```math
\nabla J \approx \sum_i \left( \sum_t \nabla \log \pi_\theta(a_t^i \mid s_t^i) \right) \left( \sum_t r(s_t^i, a_t^i) \right)
```

The loop picture: generate samples, then fit a model to estimate the return, then improve the policy.
No dynamics model appears anywhere.

#### S6. Pros and cons of trial and error

> **Plain words.** Trying things works on almost every problem. But each try costs data, and a bad try can do harm.

- **Cons.** High variance. Poor sample complexity. Hard to analyze.
- **Safety dilemma.** "you have to try before knowing it is wrong/fatal".
- **Pro.** Very general, with no structural assumptions. So, given enough time, it performs well.
- **Limit.** It is "too general". It may not be optimal for specific problems.

#### S7. What if we know the transition dynamics?

> **Plain words.** If you know the rules of the world, you can use them. If you do not know them, you can learn them.

Often we do know the dynamics:

| Source of the model | Example |
|---|---|
| Games | Atari, Go, chess, DOTA2 |
| First principles | Rigid-body dynamics |
| Simulators | MuJoCo logo |

Often we can learn the dynamics:

| Way to learn | What it does |
|---|---|
| Offline system identification | Fit the unknown parameters of a known model structure. |
| Offline model learning | Fit a general model to data. |
| Online learning | Fit the parameters online. |

The slide says: "Knowing the model often makes things better/easier."

#### S8. The MBRL and control recipe

> **Plain words.** First get the rules of motion. Then decide how to choose actions.

The recipe: "Get the transition dynamics, then figure out how to choose actions."
The slide shows deterministic continuous-time and discrete-time models. Each model has a stochastic version.

The notation of the two fields:

| Field | State | Input | Reward or cost | Tradition |
|---|---|---|---|---|
| Control | $`x`$ | $`u`$ | $`c`$ (cost) | Pontryagin |
| RL | $`s`$ | $`a`$ | $`r`$ (reward) | Bellman |

The sizes: $`x \in \mathbb{R}^n`$ and $`u \in \mathbb{R}^m`$.

#### S9. Goals of model-based control

**Source.** Neural-Fly: Science Robotics 2022. DATT: CoRL 2023 oral.

> **Plain words.** A model lets you design a rule that reads the state and picks the input. The rule can serve five goals.

Given a model, design a feedback policy $`u = \pi(x)`$ with these goals:

1. Stabilize or regulate to a reference $`x_d`$.
2. Track a trajectory $`x_d(t)`$.
3. **Minimize a cost function.** The slide says "it is where RL started".
4. Adapt to uncertainty.
5. Be robust to disturbances.

**Example.**

- Neural-Fly.
- DATT: star-shaped trajectory tracking in wind.

#### S10. The unified problem

> **Plain words.** MBRL and optimal control ask the same question. Find the cheapest states and inputs that obey the dynamics and the limits.

MBRL and optimal control both solve this problem:

```math
\begin{aligned}
\min_{x, u} \quad & \sum_{t=1}^{T} c_t(x_t, u_t)
\\ \text{s.t.} \quad & x_{t+1} = f_t(x_t, u_t)
\\ & x_t \in \mathcal{X}_t
\\ & u_t \in \mathcal{U}_t
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`c_t`$ | The cost. |
| $`\mathcal{X}_t`$ | State constraints, for example collision avoidance. |
| $`\mathcal{U}_t`$ | Control constraints (actuation limits). |
| $`T`$ | The horizon: fixed finite, infinite, or itself a decision variable. |

If $`T`$ is a decision variable, the problem is a time-optimal control problem.

#### S11. Open loop versus closed loop

> **Plain words.** An open-loop plan is a fixed list of inputs. A closed-loop policy reads the state and reacts.

| Kind | What it finds | Note |
|---|---|---|
| Open-loop trajectory optimization (planning) | The trajectories $`x_{1:T}`$ and $`u_{1:T}`$ | Normally handed to a low-level feedback tracker. |
| Closed-loop policy optimization | The policy $`u = \pi(x)`$ | |

The slide asks: "can we directly execute $`u_{1:T}`$?"
No, in general: model error and disturbances accumulate.

<!-- ste-lint: off -->
The slide says: "MBRL is basically optimal control with an unknown model."
<!-- ste-lint: on -->
A deeper course: CMU 16-745 (Zac Manchester).

#### S12 to S14. Applications without learning

> **Plain words.** Some great systems use a model and no learning.

| System | Method |
|---|---|
| Apollo 11 | Trajectory optimization and control (optimal and robust control). |
| Boston Dynamics Atlas | Trajectory optimization and MPC. |
| Off-road autonomy | Sampling-based MPC. |

The off-road paper: "Model Predictive Control for Aggressive Driving Over Uneven Terrain" (Han, Liu, Li, Spitzer, Shi, Boots).

#### S15. Champion-level drone racing

**Source.** Kaufmann, Bauersfeld, Loquercio, Mueller, Koltun, Scaramuzza, Nature 2023.

> **Plain words.** The simulator is wrong in two ways. The system learns these errors from real flights. The simulator then includes them.

**Steps.**

1. Learn a perception residual and a dynamics residual from real-world experience. The dynamics residual is a residual force and torque.
2. Plug both residuals into the simulator.
3. Train the control policy with RL in the simulator.
4. Deploy the policy.

**Numbers.** The on-slide pipeline numbers:

| Stage | Rate |
|---|---|
| IMU (inertial measurement unit) | 200 Hz |
| VIO (visual-inertial odometry) | 100 Hz |
| Camera and gate detector | 30 Hz |
| Kalman filter, giving the observed state | 100 Hz |
| Control policy (MLP 2 x 128, a multilayer perceptron) | 100 Hz |

#### S16. Neural-Fly

**Source.** O'Connell, Shi, Shi, Azizzadenesheli, Anandkumar, Yue, Chung, Science Robotics 7(66), eabm6597, 2022.

> **Plain words.** The wind changes over time. The drone adapts to it fast.

- **Idea.** Fast adaptation to time-varying wind. The method uses a meta-learned dynamics model and adaptive control.
- **Example.** The video shows flight through a gate at 2.2 m/s and 4.6 m/s wind.
- **Numbers.** The wind scale on the slide is 0 to 8 m/s.

#### S17. Iterative Residual Policy

**Source.** Chi, Burchfiel, Cousineau, Feng, Song (Columbia and Toyota Research Institute, TRI). Algorithm: [section 3.10](#310-iterative-residual-policy).

> **Plain words.** Try an action and look at the result. Then learn how a small change of the action moves the result.

The task: goal-conditioned dynamic rope and cloth manipulation ("whipping the rope to a target point").
The method learns a delta dynamics network.

**Steps.**

1. Take the observed trajectory $`T_i`$ and sample delta actions $`\delta a_i`$.
2. Predict the trajectories with the delta dynamics network.
3. Pick the best delta action $`\delta a_i^*`$.
4. Execute $`a_{i+1} = a_i + \delta a_i^*`$.
5. Iterate.

The slide shows three iterations that converge on the target.

#### S18. Example 1: learn a simulator and do MFRL

> **Plain words.** Learn what the real robot does, then train in a simulator that copies it. Then go back to the real robot.

Slides S18 to S22 combine MFRL and MBRL/control.
Example 1 has three stages:

```mermaid
flowchart LR
    A["Real: collect data, learn the model"] --> B["Sim: MFRL"] --> C["Real: deploy"]
```

The slide reuses the drone-racing figure.
The slide asks: "Philosophical question: is MFRL + sim2real MBRL or MFRL?"

#### S19. Example 2a: Residual RL

**Source.** Johannink, Bahl, Nair, Luo, Kumar, Loskyll, Ojea, Solowjow, Levine. Algorithm: [section 3.9](#39-residual-rl).

> **Plain words.** A hand-made controller does the main work. A learned policy adds a small correction.

**Steps.** For each episode:

1. Sample the exploration noise $`\mathcal{N}`$.
2. Sample the start state $`s_0`$.
3. At each step, compute the residual action $`u_t = \pi_\theta(s_t) + \mathcal{N}_t`$.
4. Compute the executed action $`u'_t = u_t + \pi_H(s_t)`$. Here $`\pi_H`$ is the hand-engineered controller.
5. Observe the next state $`s_{t+1} \sim p(\cdot \mid s_t, u'_t)`$.
6. Store $`(s_t, u_t, s_{t+1})`$.
7. Optimize $`\theta`$ with off-policy RL on replay samples.

**Example.** A Siemens block-insertion rig.
The real-world learning curves show residual RL reaching a higher return than "only RL" within about 3K timesteps.

#### S20. Example 2b: CAJun

**Source.** Yang, Shi, Meng, Yu, Zhang, Tan, Boots (UW, CMU, Google DeepMind).

> **Plain words.** A model-based controller and a learned policy share the work. They can work side by side or in two layers.

CAJun: continuous adaptive jumping with a learned centroidal controller.
It has two hybrid architectures:

| Architecture | Form | Extra |
|---|---|---|
| Superposition | $`\pi_m(x) + \pi_{\text{RL}}(x)`$ | With control regularization and online adaptation |
| Hierarchical | High-level RL $`\pi_{\text{RL}}(x)`$ feeds a low-level model-based controller $`\pi_m(x, \pi_{\text{RL}})`$ | |

#### S21. Example 3: MFRL conditioned on or augmented by a model

> **Plain words.** The policy gets a hint about the world. The hint comes from a model.

**RMA, Rapid Motor Adaptation** (Kumar, Fu, Pathak, Malik).

- **Phase 1, in simulation.** An environment-factor encoder $`\mu`$ maps the privileged factors $`e_t`$ to a latent $`z_t`$. The base policy uses $`z_t`$.
- **The privileged factors.** Mass, COM (center of mass), friction, terrain height, motor strength.
- **Phase 2.** An adaptation module $`\phi`$ regresses $`\hat{z}_t`$ from the last 50 proprioceptive state-action pairs, $`x_{t-51 \ldots t-1}`$ and $`a_{t-51 \ldots t-1}`$.

**DATT, Deep Adaptive Trajectory Tracking.**

- A feedforward encoder embeds the reference trajectory $`p^d_{t \ldots t+H}`$ (in body frame).
- A nominal model and L1 adaptive control produce a disturbance estimate $`\hat{d}_t`$.
- The policy outputs the desired collective thrust $`f_\Sigma`$ and the body rate $`\omega`$ to a low-level controller.

#### S22. Example 4: MFRL filtered/guided/guarded by model-based control

**Source.** Cheng, Orosz, Murray, Burdick, "End-to-End Safe RL through Barrier Functions...". Safe Deep Policy Adaptation (SafeDPA): Xiao, He, Dolan, Shi.

> **Plain words.** A model-based safety layer works on top of the learned policy.

A control barrier function (CBF) safety layer:

| Part | Form |
|---|---|
| Plant | $`s_{t+1} = f(s_t) + g(s_t) a_t`$ |
| Executed action | $`u_k^{\text{CBF}} + u_{\theta_k}^{\text{RL}}`$ |

The slide shows Safe Deep Policy Adaptation adapting around car, chair, box and large-chair obstacles.

#### S23 to S24. Topic-group outline

> **Plain words.** The topic group has three parts. Part 1 is this lecture.

| Part | Content |
|---|---|
| Part 1 (this lecture) | Stability and Lyapunov. Uncertainty and robust control. Adaptive control. Linear systems and continuous-time LQR. Linearization. |
| Part 2 | MPC. Discrete-time LQR. Sequential quadratic programming (SQP) and sequential convex programming (SCP). Iterative LQR (iLQR) and differential dynamic programming (DDP). Sampling-based MPC. |
| Part 3 | Model learning. Policy optimization with the learned model. Deep MBRL (Dreamer, MBRL+MFRL). |

#### S25. Why continuous time

> **Plain words.** Control theory states its goals with exact definitions. Continuous time makes these definitions easier.

Control theory "rigorously defines and analyzes" the goals on S9.
The theory uses continuous time for two reasons:

1. Stability concepts are easier to define.
2. The physical world is continuous.

#### S26. The 2-D drone (planar quadrotor)

> **Plain words.** A drone that flies in a plane is the running example.

| Item | Value |
|---|---|
| State | $`x = [p; v; \theta; \omega] \in \mathbb{R}^6`$ |
| Input | $`u = [T; \tau] \in \mathbb{R}^2`$ |
| Gravity | $`\vec{g} = [0; -g]`$ |
| Total thrust | $`T = T_1 + T_2`$ |
| Torque | $`\tau = (T_2 - T_1)\, d`$ |
| Hover equilibrium | $`v = 0`$, $`\theta = 0`$, $`\omega = 0`$, $`T = g \approx 9.81`$, $`\tau = 0`$ (the slide implicitly sets $`m = 1`$) |

The dynamics:

```math
\begin{aligned}
\dot{p} &= v
\\ m\,\dot{v} &= m \vec{g} + T \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}
\\ \dot{\theta} &= \omega
\\ J \dot{\omega} &= \tau
\end{aligned}
```

#### S27. Intuition before math

> **Plain words.** Before the math, each topic gets one question.

| Topic | Intuition |
|---|---|
| Stability | Perturb the system from the equilibrium. Does it come back? |
| Robust control | The model is wrong and "not learnable". |
| Adaptive control | The model is wrong but "learnable". |
| Linearization | Linearize the thrust term of the dynamics. The formula is below the table. |
| LQR | The optimal policy for the linearized model. |

The term that the slide linearizes:

```math
T \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}
```

#### S28 to S29. Stability definitions

**Source.** Formulas: [section 3.3](#33-stability-definitions).

> **Plain words.** Start two runs close together. Stable: they stay close. Asymptotically stable: they also meet. Exponentially stable: they meet fast.

| Kind | Meaning |
|---|---|
| Stable | Nearby starts stay nearby forever. |
| Asymptotically stable | Stable, and the runs converge. |
| Exponentially stable | The runs converge at least as fast as $`\alpha \lVert b - a \rVert e^{-\beta t}`$. |

For linear systems, asymptotic and exponential stability coincide.

#### S30. Single integrator

> **Plain words.** With no input, the state stays where it is. With a pull back that grows with the state, the state decays.

The system is $`\dot{x} = u`$.

| Input | Closed loop | Solution | Result |
|---|---|---|---|
| $`u = 0`$ | $`\dot{x} = 0`$ | $`x(t) = x(0)`$ | Stable, not asymptotically stable |
| $`u = -kx`$ | $`\dot{x} = -kx`$ | $`x(t) = e^{-kt} x(0)`$ | Exponentially stable |

The input $`u = -kx`$ is the **proportional (P) controller**.

The cartoon on the slide:

| Picture | Stability |
|---|---|
| Ball on a hill | Unstable |
| Flat table | Stable |
| Bowl | Exponentially stable |

#### S31. Double integrator

> **Plain words.** A pull like a spring gives an endless swing. A damper makes the swing die out.

The system is $`\ddot{x} = u`$.

| Input | Solution | Result |
|---|---|---|
| $`u = 0`$ | For $`x(0) = 0`$ and $`\dot{x}(0) = \epsilon`$: $`x(t) = \epsilon t`$ | NOT stable |
| $`u = -x`$ | $`x(t) = x(0) \cos t + \dot{x}(0) \sin t`$ | Only stable (undamped oscillation) |
| $`u = -x - 2\dot{x}`$ | $`x(t) = x(0) e^{-t} + (x(0) + \dot{x}(0))\, t e^{-t}`$ | Exponentially stable |

The last input is the **PD controller**. The slide notes: "damping terms for energy dissipation".

#### S32. Lyapunov methods

**Source.** Formulas: [section 3.5](#35-lyapunov-sufficient-conditions).

> **Plain words.** Find an energy-like number. If this number falls along a run, the state settles.

**Problem.** Stability analysis of high-dimensional systems by solving ordinary differential equations (ODEs) is intractable.

**Idea.** Find an energy-like positive-definite function $`V : \mathbb{R}^n \to \mathbb{R}_{\ge 0}`$.

**Rule.** Informal, and these are sufficient conditions:

| Condition | Result |
|---|---|
| $`\dot{V} \le 0`$ | Stable |
| $`\dot{V} \lt 0`$ | Asymptotically stable |
| $`\dot{V} \le -\alpha V`$ | Exponentially stable |

**Example.** The system is $`\dot{x} = u`$ with $`u = -Kx`$. Take $`V = \tfrac{1}{2} x^\top x`$.

```math
\dot{V} = -x^\top K x \le -2 \lambda_{\min}(K)\, V
```

The system is exponentially stable if $`K`$ is positive definite.

#### S33. Uncertainty and input-to-state stability

> **Plain words.** A push from outside disturbs the system. The state then settles in a small ball around the goal, not exactly at the goal.

The system with a disturbance $`d`$:

```math
\dot{x} = f(x, u) + d
```

The disturbance $`d`$ may be time-varying, or it may depend on the state or the action.

- **Robust control.** Robustness to a *bounded* disturbance.
- **Input-to-state stability (ISS).** The state converges not to 0 but to an error ball. The ball is proportional to the disturbance.

**Source.** Textbooks: Zhou and Doyle, Essentials of Robust Control. Dullerud and Paganini, A Course in Robust Control Theory.

#### S34. Integral control

**Source.** Formulas: [section 3.4](#34-worked-examples).

> **Plain words.** A pull toward zero leaves a constant offset when a constant push acts. An integral term removes the offset.

The system is $`\dot{x} = u + d`$.

| Controller | Input | Result |
|---|---|---|
| P | $`u = -kx`$ | $`x(t) = e^{-kt} x(0) + \frac{d}{k}\left(1 - e^{-kt}\right)`$. This is ISS with steady-state error $`d/k`$. |
| PI | $`u = -2x - \int x`$ | The closed loop is $`\ddot{x} = -2\dot{x} - x`$. It is exponentially stable. The disturbance is gone. |

- The slide says: "exponential stability implies robustness".
- Differentiating the closed loop of the PI controller gives the equation in the table.
- Integral control handles constant or slowly varying disturbances.
- It is "the most simple adaptive control".

#### S35. Adaptive control recipe

**Source.** Formulas: [section 3.6](#36-adaptive-control-recipe).

> **Plain words.** The controller does not know some numbers of the system. It keeps an estimate of them. The two families differ in how good the estimate must be.

The unknown parameters are $`a`$. Their estimate is $`\hat{a}`$.

| Part | Form |
|---|---|
| System | $`\dot{x} = f(x, u, a(t))`$ |
| Policy | $`u = \pi(x, \hat{a}; \theta_\pi)`$ |
| Adaptation law | $`\dot{\hat{a}} = \mathcal{A}(\hat{a}(0:t), x(0:t), u(0:t); \theta_{\mathcal{A}})`$ |

The slide also has discrete analogues.

- **MIAC.** Model identification adaptive control, for example L1 adaptive control.
  - It performs system ID while the system runs.
  - The goal: $`\hat{a} \to a`$ "in a good way".
  - It is intuitive, but stability and robustness are tricky.
- **MRAC.** Model reference adaptive control, for example integral control.
  - An ideal reference model defines the desired closed-loop behaviour.
  - It does no explicit system ID.
  - $`\hat{a} \to a`$ "is neither necessary nor important".

#### S36. Trajectory tracking

**Source.** Formulas: [section 3.4](#34-worked-examples).

> **Plain words.** To follow a moving target, add the acceleration that the target needs. Then the error behaves like the simple case.

The system is $`\ddot{x} = u`$. The task is to track $`x_d(t)`$.

```math
u = -K_P (x - x_d) - K_D (\dot{x} - \dot{x}_d) + \ddot{x}_d
```

- The last term is the **feedforward** term: the desired acceleration.
- For setpoints, $`\dot{x}_d = \ddot{x}_d = 0`$.

With $`e = x - x_d`$, the error dynamics are:

```math
\ddot{e} + K_P e + K_D \dot{e} = 0
```

So the feedforward term makes the tracking error go to zero, not the absolute state.
The slide says: "Intuition: predicting feature."

#### S37. Linear systems

**Source.** Formulas: [section 3.7](#37-linear-systems-and-continuous-time-lqr).

> **Plain words.** For a linear system, the eigenvalues of one matrix tell if the loop is stable.

The system is $`\dot{x} = Ax + Bu`$ with the feedback $`u = -Kx`$.
The matrix $`K \in \mathbb{R}^{m \times n}`$ is the gain matrix.
The closed loop is:

```math
\dot{x} = (A - BK)\, x = A_{CL}\, x
```

- The system is exponentially stable if and only if $`A_{CL}`$ is Hurwitz. Hurwitz: all eigenvalues have strictly negative real part.
- The slide says "stable if only non-positive". This is a slide simplification: eigenvalues with zero real part must also be non-defective.
- Ways to design $`K`$: gain tuning or LQR.

#### S38. LQR

**Source.** Formulas: [section 3.7](#37-linear-systems-and-continuous-time-lqr).

> **Plain words.** LQR gives the feedback gain that balances state error against input effort. A function call computes it.

The problem:

```math
\min_u J = \int_0^\infty x^\top Q x + u^\top R u \quad \text{s.t. } \dot{x} = A x + B u
```

The solution:

```math
\begin{aligned}
u &= -K^* x
\\ K^* &= R^{-1} B^\top P
\\ A^\top P + P A + Q &= P B R^{-1} B^\top P
\end{aligned}
```

- The last line is the algebraic Riccati equation (ARE). The matrix $`P`$ is positive definite.
- The derivation uses dynamic programming (HJB, the Hamilton-Jacobi-Bellman equation) or calculus of variations (PMP, the Pontryagin maximum principle).
- The slide says: "You don't have to solve it - just call LQR functions in Python or Matlab."
- Under mild assumptions on $`A, B, Q, R`$, the matrix $`A - BK^*`$ is Hurwitz. So LQR is optimal and stable.
- The next lecture derives the discrete-time case with dynamic programming.

#### S39. Linearization

**Source.** Formulas: [section 3.8](#38-linearization-and-the-planar-drone).

> **Plain words.** Near one point, a curved model looks like a straight one.

About an equilibrium $`(x_e, u_e)`$ with $`f(x_e, u_e) = 0`$:

```math
A = \left. \frac{\partial f}{\partial x} \right\rvert_{(x_e, u_e)}, \qquad B = \left. \frac{\partial f}{\partial u} \right\rvert_{(x_e, u_e)}, \qquad \dot{x} \approx A (x - x_e) + B (u - u_e)
```

- About a non-equilibrium point, add the affine term $`f(x_e, u_e)`$.
- The next lecture uses this for SQP, SCP, iLQR and DDP.

#### S40. The 2-D drone linearized at hover

**Source.** Matrices: [section 3.8](#38-linearization-and-the-planar-drone).

> **Plain words.** At hover, the drone model becomes two chains of integrators.

The result:

```math
\dot{p} = v, \qquad \dot{v} = \begin{bmatrix} -g\,\theta \\ T - g \end{bmatrix}, \qquad \dot{\theta} = \omega, \qquad \dot{\omega} = \tau
```

| Channel | Chain of integrators |
|---|---|
| Lateral | $`\tau \to \omega \to \theta \to v_x \to p_x`$ |
| Vertical | $`T \to v_y \to p_y`$ |

#### S41. Feedback linearization

**Source.** Slotine and Li, Applied Nonlinear Control.

> **Plain words.** If a known nonlinear term acts on the input, cancel it. Then a linear design works.

The system is $`\dot{x} = Ax + B(u + g(x))`$.
The term $`g(x)`$ is nonlinear but *known*.
It "could be anything - a neural network, an LLM".

**Steps.**

1. Define the auxiliary input $`u' = u + g(x)`$. Then $`\dot{x} = Ax + Bu'`$ is linear.
2. Design $`u'`$, for example with LQR.
3. Map back: $`u = u' - g(x)`$.

## 3. Key equations and algorithms

This section gives the key equations and algorithms in clean form.

**Notation.**

| Symbol | Meaning |
|---|---|
| $`x \in \mathbb{R}^n`$ | The state. |
| $`u \in \mathbb{R}^m`$ | The input. |
| $`\lVert \cdot \rVert`$ | The Euclidean norm. |

**Source.** Where the slide rendering was ambiguous, the note gives the standard form and marks it *reconstructed*.

### 3.1 Dynamics models and the RL/control objective

> **Plain words.** A dynamics model tells how the state moves when you apply an input.
> The goal of reinforcement learning stays the same with a model and without a model.

**Rule.** The dynamics model in continuous time and in discrete time:

| Time | Model | Stochastic form |
|---|---|---|
| Continuous time | $`\dot{x} = f(x, u)`$ | $`\dot{x} = f(x, u) + w`$ |
| Discrete time | $`x_{t+1} = f(x_t, u_t)`$ | $`x_{t+1} \sim p(\cdot \mid x_t, u_t)`$ |

**Rule.** The objective of reinforcement learning (RL).
It holds for model-free RL (MFRL) and model-based RL (MBRL) alike.

```math
\begin{aligned}
p_\theta(\tau) &= p(s_1) \prod_{t=1}^{T} \pi_\theta(a_t \mid s_t)\, p(s_{t+1} \mid s_t, a_t)
\\ \theta^* &= \arg\max_\theta \mathbb{E}_{\tau \sim p_\theta}\left[ \sum_t r(s_t, a_t) \right]
\end{aligned}
```

**Steps of REINFORCE.**

1. Sample trajectories $`\{\tau^i\}`$ from the policy $`\pi_\theta`$.
2. Estimate the gradient from the samples. The formula is below the list.
3. Update the parameters: $`\theta \leftarrow \theta + \alpha \nabla_\theta J`$.

```math
\nabla_\theta J \approx \sum_i \left( \sum_t \nabla_\theta \log \pi_\theta(a_t^i \mid s_t^i) \right) \left( \sum_t r(s_t^i, a_t^i) \right)
```

### 3.2 The unified optimal-control and MBRL problem

> **Plain words.** Find the states and the inputs that give the lowest total cost.
> The result must obey the dynamics and stay inside the limits.

**Rule.** The problem:

```math
\begin{aligned}
\min_{x_{1:T},\, u_{1:T}} \quad & \sum_{t=1}^{T} c_t(x_t, u_t)
\\ \text{s.t.} \quad & x_{t+1} = f_t(x_t, u_t)
\\ & x_t \in \mathcal{X}_t
\\ & u_t \in \mathcal{U}_t
\end{aligned}
```

| Line | Name | Example |
|---|---|---|
| $`x_{t+1} = f_t(x_t, u_t)`$ | Dynamics | |
| $`x_t \in \mathcal{X}_t`$ | State constraints | Collision avoidance |
| $`u_t \in \mathcal{U}_t`$ | Input constraints | Torque limits |

**The horizon.** The horizon $`T`$ has one of three forms:

- $`T`$ is fixed and finite.
- $`T`$ is infinite.
- $`T`$ is a decision variable (time-optimal control).

**The two kinds of solution.**

| Solution | What it is | Name |
|---|---|---|
| Open-loop solution | The trajectory $`x_{1:T}, u_{1:T}`$ | Planning |
| Closed-loop solution | The policy $`u = \pi(x)`$ | |

**Why it matters.** MBRL is this problem with $`f`$ unknown and learned.

### 3.3 Stability definitions

**Source.** Astrom and Murray.

> **Plain words.** Start two runs close together.
> A stable system keeps them close, and the stronger kinds of stability also bring them together.

**Setting.** The closed-loop system is $`\dot{x} = f(x, \pi(x)) = f_{CL}(x)`$.
The solution from the start point $`x(0) = a`$ is $`x(t, a)`$.

**Rule: stable (Lyapunov).** For all $`\epsilon \gt 0`$ there exists $`\delta \gt 0`$ such that:

```math
\lVert b - a \rVert \lt \delta \;\Rightarrow\; \lVert x(t, b) - x(t, a) \rVert \lt \epsilon \quad \text{for all } t \ge 0
```

For an equilibrium $`a`$ the bound is $`\lVert x(t, b) - a \rVert \lt \epsilon`$.

**Rule: asymptotically stable.** The system is stable and:

```math
\lim_{t \to \infty} \lVert x(t, b) - x(t, a) \rVert = 0
```

**Rule: exponentially stable.** The system is asymptotically stable and:

```math
\lVert x(t, b) - x(t, a) \rVert \lt \alpha \lVert b - a \rVert e^{-\beta t}, \qquad \alpha, \beta \gt 0
```

**Rule: linear systems.** For linear systems, asymptotic stability and exponential stability are equivalent:

```math
\text{asymptotic} \iff \text{exponential}
```

**Rule: input-to-state stable (ISS).** (informal, reconstructed)

```math
\lVert x(t) \rVert \le \alpha \lVert x(0) \rVert e^{-\beta t} + \gamma \sup_s \lVert d(s) \rVert
```

**Note on the ISS line.**

- The ISS line of the slide literally reads $`\ldots + \gamma \lVert b - a \rVert`$.
- In the standard definition, the second term is proportional to the disturbance bound $`\sup \lVert d \rVert`$.
- The following slide uses this meaning ("error ball proportional to error/disturbance").

### 3.4 Worked examples

**Check.** All examples in this section: verified numerically.

> **Plain words.** Small systems show what each controller does.
> One input holds the state, one pulls it back, one damps it, and one removes a constant push.

**Example 1: single integrator.** The system is $`\dot{x} = u`$. The equilibrium is $`x = 0`$.

| Input | Solution | Result |
|---|---|---|
| $`u = 0`$ | $`x(t) = x(0)`$ | Stable only |
| $`u = -k x`$ | $`x(t) = e^{-k t} x(0)`$ | Exponentially stable (P controller) |

**Example 2: double integrator.** The system is $`\ddot{x} = u`$. The equilibrium is $`(x, \dot{x}) = (0, 0)`$.

| Input | Solution | Result |
|---|---|---|
| $`u = 0`$ | $`x(t) = x(0) + \dot{x}(0)\, t`$ | Unstable (drifts) |
| $`u = -x`$ | $`x(t) = x(0) \cos t + \dot{x}(0) \sin t`$ | Stable only (undamped) |
| $`u = -x - 2\dot{x}`$ | $`x(t) = x(0) e^{-t} + (x(0) + \dot{x}(0))\, t e^{-t}`$ | Exponentially stable (PD, critically damped) |

The characteristic polynomial of the last row is $`s^2 + 2s + 1 = (s + 1)^2`$.

**Example 3: disturbed single integrator.** The system is $`\dot{x} = u + d`$. The disturbance $`d`$ is constant.

The P controller $`u = -k x`$ gives this solution:

```math
x(t) = e^{-k t} x(0) + \frac{d}{k}\left( 1 - e^{-k t} \right)
```

The steady-state error is $`d/k`$ (ISS).

The PI controller is $`u = -2x - \int_0^t x`$.
Differentiate the closed loop:

```math
\ddot{x} + 2\dot{x} + x = 0, \qquad x \to 0, \qquad \int_0^t x \to d
```

The integral state converges to the disturbance.
This is implicit estimation, which is the simplest adaptive control.

**Example 4: trajectory tracking.** The system is $`\ddot{x} = u`$.

```math
u = -K_P (x - x_d) - K_D (\dot{x} - \dot{x}_d) + \ddot{x}_d
```

With the error $`e = x - x_d`$, the closed loop is:

```math
\ddot{e} + K_D \dot{e} + K_P e = 0
```

The error is exponentially stable for $`K_P, K_D \gt 0`$.

### 3.5 Lyapunov sufficient conditions

> **Plain words.** Find an energy-like number that is zero at the goal and positive at each other point.
> If this number does not grow along a run, the system is stable.

**Setting.** The function $`V`$ maps $`\mathbb{R}^n \to \mathbb{R}_{\ge 0}`$.
It is positive definite: $`V(0) = 0`$, and $`V(x) \gt 0`$ otherwise.
Its time derivative is $`\dot{V} = \nabla V \cdot f_{CL}(x)`$.

**Rule.**

| Condition | Result |
|---|---|
| $`\dot{V} \le 0`$ | Stable |
| $`\dot{V} \lt 0`$ for $`x \ne 0`$ | Asymptotically stable |
| $`\dot{V} \le -\alpha V`$ | Exponentially stable, with $`V(t) \le V(0) e^{-\alpha t}`$ |

**Example.** The system is $`\dot{x} = u`$ with $`u = -K x`$. Take $`V = \tfrac{1}{2} x^\top x`$.

```math
\dot{V} = x^\top \dot{x} = -x^\top K x \le -\lambda_{\min}(K) \lVert x \rVert^2 = -2 \lambda_{\min}(K) V
```

The system is exponentially stable if $`K`$ (symmetric) is positive definite.
The bound on the state is:

```math
\lVert x(t) \rVert \le \lVert x(0) \rVert e^{-\lambda_{\min}(K)\, t}
```

### 3.6 Adaptive control recipe

> **Plain words.** The controller does not know some numbers of the system.
> It estimates these numbers while the system runs, and the policy uses the estimate.

**Rule.** The recipe in continuous time and in discrete time:

| Part | Continuous | Discrete |
|---|---|---|
| System | $`\dot{x} = f(x, u, a(t))`$ | $`x_{t+1} = f(x_t, u_t, a_t)`$ |
| Policy | $`u = \pi(x, \hat{a}; \theta_\pi)`$ | $`u_t = \pi(x_t, \hat{a}_t; \theta_\pi)`$ |
| Adaptation | $`\dot{\hat{a}} = \mathcal{A}(\hat{a}(0:t), x(0:t), u(0:t); \theta_{\mathcal{A}})`$ | $`\hat{a}_{t+1} = \mathcal{A}(\hat{a}_{1:t}, x_{1:t}, u_{1:t}; \theta_{\mathcal{A}})`$ |

**The two families.**

| Family | Full form | Example | What it does |
|---|---|---|---|
| MIAC | Model identification adaptive control | L1 adaptive control | Explicit online system ID. It wants $`\hat{a} \to a`$. |
| MRAC | Model reference adaptive control | Integral control | It drives the closed loop toward a reference model. No ID needed. |

### 3.7 Linear systems and continuous-time LQR

> **Plain words.** For a linear system with linear feedback, one matrix decides the stability.
> The linear quadratic regulator gives the feedback gain with the lowest total cost.

**Rule: linear system with linear feedback.**

```math
\dot{x} = A x + B u, \quad u = -K x \;\Rightarrow\; \dot{x} = (A - BK)\, x = A_{CL}\, x
```

The system is exponentially stable if and only if $`A_{CL}`$ is Hurwitz.
Hurwitz: all eigenvalues have $`\operatorname{Re} \lt 0`$.

**Rule: the LQR problem.**

```math
\min_u \; J = \int_0^\infty \left( x^\top Q x + u^\top R u \right) dt, \qquad Q \ge 0, \; R \gt 0, \qquad \text{s.t. } \dot{x} = A x + B u
```

**Rule: the LQR solution.**

```math
\begin{aligned}
u^* &= -K^* x
\\ K^* &= R^{-1} B^\top P
\\ A^\top P + P A + Q - P B R^{-1} B^\top P &= 0
\end{aligned}
```

The last line is the continuous-time algebraic Riccati equation, with $`P \gt 0`$.

**Guarantee.** (reconstructed standard conditions)

- The conditions: $`(A, B)`$ is stabilizable and $`(A, Q^{1/2})`$ is detectable.
- The result: the stabilizing solution $`P`$ exists, and $`A - BK^*`$ is Hurwitz.
- The optimal cost is $`J^* = x(0)^\top P\, x(0)`$.

**Check.** Verified example: the double integrator with $`Q = I`$ and $`R = 1`$.

```math
A = \begin{bmatrix} 0 & 1 \\ 0 & 0 \end{bmatrix}, \qquad B = \begin{bmatrix} 0 \\ 1 \end{bmatrix}, \qquad P = \begin{bmatrix} \sqrt{3} & 1 \\ 1 & \sqrt{3} \end{bmatrix}
```

| Quantity | Value |
|---|---|
| Gain | $`K^* = [1, \sqrt{3}] \approx [1, 1.732]`$ |
| Closed-loop poles | $`-\sqrt{3}/2 \pm 0.5 j`$ |
| Damping ratio | 0.866 |
| Natural frequency | 1 |

### 3.8 Linearization and the planar drone

> **Plain words.** Near one point, a curved model looks like a straight one.
> Linearization replaces the model by its slopes at that point.

**Rule: linearization.** An equilibrium $`(x_e, u_e)`$ satisfies $`f(x_e, u_e) = 0`$.
The matrices $`A`$ and $`B`$ are the derivatives of $`f`$ at the point $`(x_e, u_e)`$:

```math
A = \left. \frac{\partial f}{\partial x} \right\rvert_{(x_e, u_e)}, \qquad B = \left. \frac{\partial f}{\partial u} \right\rvert_{(x_e, u_e)}
```

| Point | Linear model | Note |
|---|---|---|
| About an equilibrium | $`\dot{x} \approx A (x - x_e) + B (u - u_e)`$ | |
| About any point | $`\dot{x} \approx A (x - x_e) + B (u - u_e) + f(x_e, u_e)`$ | Used by SQP/SCP/iLQR/DDP |

**Example: planar drone.** The mass and the inertia are $`m = 1`$ and $`J = 1`$, as on the slides.
The state is $`x = [p_x, p_y, v_x, v_y, \theta, \omega]`$. The input is $`u = [T, \tau]`$.

```math
\dot{p} = v, \qquad \dot{v} = \begin{bmatrix} 0 \\ -g \end{bmatrix} + T \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}, \qquad \dot{\theta} = \omega, \qquad \dot{\omega} = \tau
```

The derivative with respect to the state:

```math
\frac{\partial f}{\partial x} = \begin{bmatrix} 0 & 0 & 1 & 0 & 0 & 0 \\ 0 & 0 & 0 & 1 & 0 & 0 \\ 0 & 0 & 0 & 0 & -T\cos\theta & 0 \\ 0 & 0 & 0 & 0 & -T\sin\theta & 0 \\ 0 & 0 & 0 & 0 & 0 & 1 \\ 0 & 0 & 0 & 0 & 0 & 0 \end{bmatrix}
```

The derivative with respect to the input:

```math
\frac{\partial f}{\partial u} = \begin{bmatrix} 0 & 0 \\ 0 & 0 \\ -\sin\theta & 0 \\ \cos\theta & 0 \\ 0 & 0 \\ 0 & 1 \end{bmatrix}
```

At hover ($`\theta = 0`$, $`T = g`$) the model is:

```math
\dot{v} = \begin{bmatrix} -g\,\theta \\ T - g \end{bmatrix}, \qquad \dot{\theta} = \omega, \qquad \dot{\omega} = \tau
```

**Check.** The controllability matrix $`[B, AB, \ldots, A^5 B]`$ has rank 6 (verified).
Hover is controllable with 2 inputs.

**Rule: feedback linearization.** The system has a known term $`g`$:

```math
\dot{x} = A x + B\,(u + g(x)), \qquad g \text{ known}
```

**Steps.**

1. Define the new input $`u' = u + g(x)`$. Then the system is linear: $`\dot{x} = A x + B u'`$.
2. Design $`u'`$, for example with LQR.
3. Compute the real input: $`u = u' - g(x)`$.

### 3.9 Residual RL

**Source.** Johannink et al., as on the slide.

> **Plain words.** A controller that an engineer wrote gives the base action.
> A learned policy adds a correction to this action.

**Require.** A learnable policy $`\pi_\theta`$ and a hand-engineered controller $`\pi_H`$.

**Steps.** For each episode $`n = 0, \ldots, N-1`$:

1. Initialise the exploration noise process $`\mathcal{N}`$.
2. Sample the start state $`s_0`$.
3. For each step $`t = 0, \ldots, H-1`$:
   1. Compute the residual: $`u_t = \pi_\theta(s_t) + \mathcal{N}_t`$.
   2. Compute the executed input: $`u'_t = u_t + \pi_H(s_t)`$. The executed input is hand-designed plus residual.
   3. Get the next state: $`s_{t+1} \sim p(\cdot \mid s_t, u'_t)`$.
   4. Store $`(s_t, u_t, s_{t+1})`$ in the replay $`R`$.
   5. Sample transitions from $`R`$.
   6. Optimise $`\theta`$ with off-policy RL.

**Note.** The replay stores the residual $`u_t`$, not $`u'_t`$.

### 3.10 Iterative Residual Policy

**Source.** Chi et al., as on the slide.

> **Plain words.** Try an action and look at the result.
> Then pick the change of the action that brings the result closest to the goal.

**Given.** A goal and an initial open-loop action $`a_0`$.

**Steps.** Repeat:

1. Execute the action $`a_i`$.
2. Observe the trajectory $`T_i`$.
3. Sample candidate deltas $`\{\delta a_i\}`$.
4. The delta-dynamics network predicts $`\hat{T}_i(\delta a_i \mid T_i, \delta a_i)`$.
5. Select the best delta. The formula is below the list.
6. Update the action: $`a_{i+1} = a_i + \delta a_i^*`$.

```math
\delta a_i^* = \arg\min_{\delta a_i} \operatorname{distance}(\hat{T}_i, \text{goal})
```

**Idea.** The network predicts *how the trajectory changes* with a change in action.
This is a Jacobian-like local model.

**Why it matters.** This local model is far easier to learn than absolute rope dynamics.

## 4. Claims and numbers worth remembering

> **Plain words.** Eighteen short points to remember from the lecture.

1. **MBRL and optimal control.** The slide says: "MBRL is basically optimal control with an unknown model."
   - Both solve $`\min \sum c_t(x_t, u_t)`$ subject to the dynamics and the constraints.
   - The only difference: whether you are given $`f`$, identify it, or learn it.
2. **The cost of model-free RL.** The costs are variance, sample complexity, opacity and safety: you must try an action before you know it is fatal.
   - Its virtue is generality: no structural assumptions. "given enough time, good performance".
   - But it is "too general" to be optimal for specific problems.
3. **Three ways to obtain a model** (S7). The list has these entries:
   - Known from first principles or from a simulator.
   - Offline system identification (few parameters of a known structure).
   - Offline model learning (a general function class).
   - Online adaptation of parameters.
4. **Four ways to combine MFRL with models** (S18 to S22):
   - Learn a simulator, then do MFRL (real to sim to real).
   - Hybrid/residual (superposition or hierarchical).
   - Condition or augment the policy with model information (RMA latent, DATT disturbance estimate).
   - Filter or guard the policy with model-based safety (CBF).
5. **Drone-racing pipeline numbers** (S15):
   - IMU 200 Hz. VIO 100 Hz. Camera and gate detector 30 Hz.
   - The Kalman-filtered state and the policy run at 100 Hz. The policy is a 2 x 128 MLP.
   - The learned perception residual and dynamics residual make the simulator faithful enough for zero-shot transfer.
   - With this transfer, the policy beats human champions (Nature 2023).
6. **Neural-Fly.** Science Robotics 7(66), 2022.
   - The wind tunnel scale is 0 to 8 m/s. The slide shows demonstrations at 2.2 and 4.6 m/s.
   - The method uses meta-learned residual aerodynamics plus adaptive control. It generalizes to time-varying wind.
7. **Residual RL beats "only RL".** The task is Siemens block insertion. The real-world learning curves show this within a few thousand timesteps (the x-axis on the slide runs to about 3K).
   - The hand-engineered controller supplies the coarse motion.
   - RL learns the contact-rich residual.
8. **RMA.** It regresses the environment latent from the last 50 proprioceptive state-action pairs.
   - The privileged factors in sim: mass, COM, friction, terrain height, motor strength.
9. **The stability hierarchy.** From weakest to strongest: stable (stay close), asymptotically stable (converge), exponentially stable (converge at rate $`e^{-\beta t}`$).
   - For linear systems, the last two coincide.
   - **Exponential stability implies robustness (ISS).** A bounded disturbance gives a bounded error ball.
10. **P and PD control of integrators.**
    - P on a single integrator is exponentially stable.
    - P on a double integrator is only marginally stable (undamped oscillation).
    - **PD is needed**: "damping terms for energy dissipation".
    - The input $`u = -x - 2\dot{x}`$ is critically damped (double pole at $`-1`$).
11. **Integral control is the simplest adaptive control.** It removes constant or slow disturbances.
    - With P only, the steady-state error is $`d/k`$.
12. **The feedforward term.** The term $`\ddot{x}_d`$ converts tracking of a moving reference into regulation of the error $`e`$.
    - Without it, the PD loop lags a moving target.
13. **Lyapunov conditions.** The three conditions $`\dot{V} \le 0`$, $`\dot{V} \lt 0`$ and $`\dot{V} \le -\alpha V`$ give stable, asymptotic and exponential stability.
    - For $`\dot{x} = -Kx`$ with $`V = \tfrac{1}{2} x^\top x`$: $`\dot{V} \le -2 \lambda_{\min}(K)\, V`$.
14. **LQR.** The gain is $`K^* = R^{-1} B^\top P`$. The matrix $`P`$ comes from the ARE $`A^\top P + P A + Q = P B R^{-1} B^\top P`$.
    - It is optimal and closed-loop stable under mild assumptions. The slide advice: "just call the LQR function".
    - Double-integrator example: $`K^* = [1, \sqrt{3}]`$, damping ratio 0.866.
15. **Linearization about a non-equilibrium point keeps the affine term** $`f(x_e, u_e)`$.
    - This is the local model that SQP/SCP/iLQR/DDP iterate on (next lecture).
16. **Feedback linearization.** It cancels a known nonlinearity $`g(x)`$ via $`u = u' - g(x)`$. The term $`g(x)`$ may itself be a neural network.
    - Then any linear design applies to $`u'`$.
17. **MIAC vs MRAC.** Identification-based adaptation (L1) wants parameter convergence.
    - Reference-model adaptation (integral control) does not need $`\hat{a} \to a`$.
18. **Why continuous time in the theory.** Stability is easier to define, and "the physical world is continuous".
    - Discrete time is what we implement.

## 5. Interview questions derivable from this lecture

> **Plain words.** Practice questions for an interview. Each question has a strong answer that ties back to the lecture.

#### Q1. Model-free or model-based RL for an assembly cell

**Question.** Model-free vs model-based RL: how do you choose for a robotic assembly cell?

**Short answer.** Use a model for what you know. Learn only what the model gets wrong. In assembly, contact is the unknown part.

**Answer.**

- Both approaches optimize the same objective. The difference: whether you exploit $`p(s' \mid s, a)`$.
- Model-free RL is general. It pays in variance, sample complexity and safety.
- You discover a fatal action by executing it. This is unacceptable on a 7-axis arm that presses a connector into a PCB (printed circuit board).
- For assembly, the rigid-body part of the dynamics is known from first principles.
- The low-level control is a solved problem: impedance/admittance + PD + feedforward.
- The *unknown* part is contact: friction, tolerances, part variation.
- So I would use a model-based backbone and put learning where the model is wrong.
  - The backbone: trajectory optimization or MPC on the nominal model, with a compliance controller.
  - The learning: a residual policy, a learned contact/insertion model, or a learned high-level policy conditioned on force-torque history.
- Model-free RL directly on torques from scratch is the last resort.
- The concrete decision rule: how much of the dynamics is known, and how expensive is a failed trial.
- Both point toward a hybrid for precision assembly.

#### Q2. The optimal-control problem for peg-in-hole insertion

**Question.** Write the general optimal-control problem and map each term onto peg-in-hole insertion.

**Short answer.** Write the cost, the dynamics and the two kinds of limit. Then name each term for insertion.

**Answer.** The problem:

```math
\begin{aligned}
\min \quad & \sum_t c_t(x_t, u_t)
\\ \text{s.t.} \quad & x_{t+1} = f_t(x_t, u_t)
\\ & x_t \in \mathcal{X}_t
\\ & u_t \in \mathcal{U}_t
\end{aligned}
```

The terms for insertion:

| Term | In peg-in-hole insertion |
|---|---|
| $`x`$ | End-effector pose and twist plus the measured wrench (and possibly a latent for the hole offset). |
| $`u`$ | Cartesian velocity or impedance setpoint. |
| $`c_t`$ | Distance to insertion depth, plus a penalty on lateral force, plus control effort. |
| $`\mathcal{X}_t`$ | No collision with the fixture, and force below a damage threshold (a hard constraint, not a cost). |
| $`\mathcal{U}_t`$ | Joint torque and velocity limits. |
| $`T`$ | Free (time-optimal: insert as fast as safety allows). |

The key modelling decision: $`f_t`$ during contact is the part you do not know.
You either identify it (compliance model, friction cone) or learn it.

#### Q3. Why an open-loop plan is not enough

**Question.** Why can't you just execute an optimized open-loop $`u_{1:T}`$?

**Short answer.** A plan assumes a perfect model and a perfect start. Errors add up. Feedback must correct them.

**Answer.**

- The planner computes the plan under a model and a nominal initial state.
- Any model error, disturbance or state-estimate error integrates over the horizon.
- For a double integrator, a velocity error $`\epsilon`$ becomes a position error $`\epsilon t`$.
- The [S31](#s31-double-integrator) example $`u = 0`$ is exactly an open-loop plan with no feedback.
- The standard fix is a hierarchy:
  - The planner supplies $`x_{1:T}`$ and $`u_{1:T}`$ as *feedforward*.
  - A feedback tracker (PD/LQR around the plan) corrects deviations.
  - Re-planning (MPC) closes the loop at the planning level.
- The [S36](#s36-trajectory-tracking) tracking law $`u = -K_P e - K_D \dot{e} + \ddot{x}_d`$ is the minimal instance of that hierarchy.
- This is also the argument why action chunks from an imitation policy need a compliant low-level tracker underneath.

#### Q4. Stable, asymptotically stable and exponentially stable

**Question.** Define stable, asymptotically stable and exponentially stable. Why does the industry care about exponential rather than asymptotic?

**Short answer.** Exponential stability gives a rate. A rate gives robustness: a small disturbance moves the state only a small distance.

**Answer.**

| Kind | Definition |
|---|---|
| Stable | For every $`\epsilon`$ there is a $`\delta`$. Trajectories that start within $`\delta`$ stay within $`\epsilon`$ forever. |
| Asymptotically stable | Stable, plus convergence. |
| Exponentially stable | The convergence is bounded by $`\alpha \lVert x(0) \rVert e^{-\beta t}`$. |

- For linear systems, the last two coincide. For nonlinear systems, they do not.
- Exponential stability gives *robustness*. With a bounded disturbance, the state converges to a ball. The radius of the ball scales with the disturbance (ISS).
- Example: the P-controlled integrator settles at $`d/k`$.
- Asymptotic stability alone gives no rate, and therefore no such bound.
- An arbitrarily small persistent disturbance can destroy a system that is asymptotically stable.
- On a real robot, every model is wrong.
- So I accept only controllers that I can argue are exponentially stable (or at least ISS) in the nominal model.

#### Q5. Undamped control and the derivative term

**Question.** $`\ddot{x} = u`$ with $`u = -x`$: is it stable? What does the derivative term do? Relate this to tuning a robot joint.

**Short answer.** The input $`u = -x`$ gives an endless swing. The derivative term removes energy and ends the swing.

**Answer.**

| Input | Closed loop | Solution | Result |
|---|---|---|---|
| $`u = -x`$ | $`\ddot{x} = -x`$ | $`x(t) = x(0) \cos t + \dot{x}(0) \sin t`$ | Lyapunov stable, but it never converges. It is an undamped oscillator that conserves energy. |
| $`u = -x - 2\dot{x}`$ | Characteristic polynomial $`s^2 + 2s + 1 = (s + 1)^2`$ | $`x(t) = \left( x(0) + (x(0) + \dot{x}(0))\, t \right) e^{-t}`$ | Critically damped. |

- The D term dissipates energy.
- On a joint with inertia $`J`$, the input $`u = -K_P e - K_D \dot{e}`$ gives $`J \ddot{e} + K_D \dot{e} + K_P e = 0`$.
- The natural frequency is $`\sqrt{K_P / J}`$. The damping ratio is $`K_D / (2 \sqrt{K_P J})`$.
- I tune for a damping ratio of about 0.7 to 1.
- I also tune for a bandwidth below the first structural resonance.
- The bandwidth must also stay below what the sensor noise and the sampling rate tolerate.
- Feedforward and an integral term handle gravity and friction. Do not crank $`K_P`$ for them.
- In the ETH hw2 SO-100 PID (proportional-integral-derivative) exercises, this is exactly what the gains do.

#### Q6. Lyapunov proof for exponential stability

**Question.** Show with a Lyapunov function that $`\dot{x} = -Kx`$ is exponentially stable.

**Short answer.** The energy-like number $`V`$ falls at least as fast as an exponential. So the state decays exponentially.

**Answer.** The proof has four steps.

**Step 1.** Take the Lyapunov function:

```math
V = \tfrac{1}{2} x^\top x
```

**Step 2.** Take the time derivative along the system:

```math
\dot{V} = x^\top \dot{x} = -x^\top K x
```

**Step 3.** Let $`K`$ be symmetric positive definite. Then $`x^\top K x \ge \lambda_{\min}(K) \lVert x \rVert^2 = 2 \lambda_{\min}(K)\, V`$. So:

```math
\dot{V} \le -2 \lambda_{\min}(K)\, V
```

**Step 4.** The bound gives these decay rates:

```math
V(t) \le V(0)\, e^{-2 \lambda_{\min} t}, \qquad \lVert x(t) \rVert \le \lVert x(0) \rVert\, e^{-\lambda_{\min} t}
```

- The point of Lyapunov methods: you never solve the ODE. You certify that an energy-like scalar decreases.
- This is also why learned controllers are hard to certify. You need a $`V`$ for the closed loop with the network inside.
- Neural Lyapunov and CBF methods are the research answer.
- In practice, we wrap learned policies in a model-based safety layer instead ([Q15](#q15-safe-autonomous-data-collection-rollouts)).

#### Q7. Integral action: gain and cost

**Question.** What does integral action buy you and when does it hurt?

**Short answer.** Integral action removes constant offsets. It hurts when the disturbance is fast, when actuators saturate, and in contact.

**Answer.** What it buys:

- The system is $`\dot{x} = u + d`$. The input $`u = -kx`$ leaves a steady-state error $`d/k`$.
- Add the term $`-\int x`$. For $`u = -2x - \int x`$, the closed loop is $`\ddot{x} + 2\dot{x} + x = 0`$.
- So $`x \to 0`$, and the integral state converges to $`d`$.
- Integral control is implicit disturbance estimation: "the simplest adaptive control" (a form of MRAC).
- It removes constant or slowly varying offsets: gravity model error, cable drag, sensor bias.

When it hurts:

- The disturbance is fast. The integral term lags and reduces the phase margin.
- Actuators saturate. The integral term winds up. It needs anti-windup or clamping.
- Contact. Integrating a force error against a stiff surface winds up until the part slips or something breaks.

For insertion, I use integral action on the free-space approach. I disable it or clamp it tightly once contact is detected.

#### Q8. Feedforward and imitation-learning action chunks

**Question.** Why does a tracking controller need the feedforward term $`\ddot{x}_d`$? Connect this to imitation-learning action chunks.

**Short answer.** Without feedforward, the loop must make the needed acceleration from the error alone, so it lags. With feedforward, the reference no longer drives the error.

**Answer.**

- Without feedforward, $`u = -K_P (x - x_d) - K_D (\dot{x} - \dot{x}_d)`$ yields error dynamics that $`\ddot{x}_d`$ drives.
- The loop must generate the required acceleration purely from the error.
- So it lags any moving reference. The lag grows with the reference acceleration.
- Adding $`\ddot{x}_d`$ makes the error dynamics homogeneous: $`\ddot{e} + K_D \dot{e} + K_P e = 0`$.
- So the error converges independent of the reference.
- In practice, on an arm, this is inverse dynamics feedforward: $`M(q)\, \ddot{q}_d + C + g`$.

The link to imitation learning:

- A learned policy emits an action chunk (as in hw3 / ACT / diffusion policy).
- The chunk is a reference $`x_d(t)`$ over a horizon.
- Whether the robot can follow it depends on the tracker. The tracker needs feedforward and adequate bandwidth.
- So the action space and the controller that you choose at data-collection time determine what the policy has to learn. The question: teleop with what tracker?
- If the tracker lagged during the demonstrations, the policy learns to compensate the lag.
- If you later change the tracker, the behaviour of the policy shifts.
- This is a systems-level coupling between collection and deployment. I would pin it down in a spec.

#### Q9. LQR, its guarantees and the choice of Q and R

**Question.** State LQR, its solution, and what the guarantees depend on. How do you choose $`Q`$ and $`R`$?

**Short answer.** LQR minimizes a quadratic cost for a linear system. A Riccati equation gives the feedback gain. The matrices $`Q`$ and $`R`$ are design knobs.

**Answer.** The problem:

```math
\min \int x^\top Q x + u^\top R u \quad \text{s.t. } \dot{x} = A x + B u, \qquad Q \ge 0, \; R \gt 0
```

The solution:

```math
u = -R^{-1} B^\top P\, x, \qquad A^\top P + P A + Q - P B R^{-1} B^\top P = 0
```

- The matrix $`P \gt 0`$ is the stabilizing solution of the Riccati equation.
- The solution follows from HJB with a quadratic value-function ansatz $`V = x^\top P x`$ (or from Pontryagin).
- The guarantee: if $`(A, B)`$ is stabilizable and $`(A, Q^{1/2})`$ is detectable, then $`A - BK^*`$ is Hurwitz. LQR is optimal and stable.
- The optimal cost is $`x_0^\top P x_0`$.

How to choose $`Q`$ and $`R`$:

- $`Q`$ and $`R`$ are design knobs, not physics.
- Start with Bryson's rule: $`1 / (\text{max allowed})^2`$ on the diagonal.
- Then tune by looking at the closed-loop poles, the control saturation and the sensitivity.
- A larger $`R`$ means gentler control. A larger $`Q`$ on a state means tighter regulation.

An example for a whiteboard: the double integrator with $`Q = I`$ and $`R = 1`$ gives $`K = [1, \sqrt{3}]`$. The poles are at $`-0.87 \pm 0.5j`$.

Beyond linear systems, iLQR/DDP re-linearize along a trajectory. Each iteration solves a time-varying LQR problem (next lecture).

#### Q10. Linearizing the planar quadrotor about hover

**Question.** Linearize the planar quadrotor about hover and discuss what it tells you.

**Short answer.** At hover, the model is two chains of integrators. The system is controllable. The linear model hides tilt coupling, thrust saturation and unmodeled aerodynamics.

**Answer.** The state is $`[p, v, \theta, \omega]`$. The input is $`[T, \tau]`$. The model:

```math
\dot{v} = \begin{bmatrix} 0 \\ -g \end{bmatrix} + T \begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}, \qquad \dot{\theta} = \omega, \qquad J \dot{\omega} = \tau
```

At $`\theta = 0`$ and $`T = mg`$, the Jacobians give:

```math
\dot{v} \approx \begin{bmatrix} -g\,\theta \\ (T - mg)/m \end{bmatrix}
```

- The lateral channel is a pure integrator chain: $`\tau \to \omega \to \theta \to v_x \to p_x`$ (four integrators, single input).
- The vertical channel is $`T \to v_y \to p_y`$.
- The system is controllable (rank 6).
- It decouples into two SISO (single-input single-output) chains. This is why cascaded PD/LQR works so well for hover.

What the linear model hides:

- At large tilt, thrust couples into both axes (the $`-T \cos\theta`$ term).
- Thrust saturation.
- Unmodeled aerodynamics. This is exactly what Neural-Fly learns as a residual on top of this nominal model.

#### Q11. Feedback linearization with a learned model

**Question.** What is feedback linearization, and where would a learned model sit in it? Risks?

**Short answer.** Cancel the known nonlinear term so that the plant looks linear. A learned model can supply the term. Model error then comes back as a disturbance.

**Answer.**

- If $`\dot{x} = Ax + B(u + g(x))`$ with $`g`$ known, set $`u = u' - g(x)`$.
- The plant seen by $`u'`$ is linear. You design $`u'`$ with LQR or pole placement.
- Robot arms are the canonical case. Computed-torque control $`\tau = M(q)(v) + C(q, \dot{q})\, \dot{q} + g(q)`$ turns each joint into a double integrator.
- A learned model can supply $`g(x)`$, for example a network for friction or contact residual.
- The slide explicitly notes that $`g`$ "could be a neural network or an LLM, but known".

The risks:

- Cancellation is only as good as the model. So model error re-enters as a disturbance. You need ISS or robust margins, or an adaptive term as in Neural-Fly.
- A learned $`g`$ may be inaccurate outside the training distribution. So I bound its output and monitor a residual statistic.
- The method requires matched uncertainty: the error must enter through $`B`$. This fails for unmodelled dynamics in other channels.

#### Q12. MIAC versus MRAC and RMA

**Question.** MIAC vs MRAC. How does this relate to RMA-style latent adaptation?

**Short answer.** MIAC estimates the true parameters. MRAC only matches a reference behaviour. RMA is close to MRAC, because its latent need not be a physical parameter.

**Answer.**

- Both follow the recipe: the parameters $`a`$ are unknown, the policy is $`\pi(x, \hat{a})`$, and the adaptation law is $`\dot{\hat{a}} = \mathcal{A}(\text{history})`$.
- **MIAC** (e.g. L1 adaptive control) explicitly identifies $`a`$ online. It wants $`\hat{a} \to a`$.
  - It is intuitive. But proving stability of the coupled estimation-control loop is hard.
  - Convergence needs persistent excitation.
- **MRAC** (integral control is the degenerate case) drives the closed loop toward a reference model.
  - The estimate $`\hat{a}`$ need not converge to the truth. Only the closed-loop behaviour matters.
- **RMA** is MRAC-flavoured. The adaptation module regresses a latent $`\hat{z}`$ from 50 steps of proprioceptive history.
  - The latent $`z`$ is whatever the base policy needs. It is not a physical parameter.
  - This design choice is why RMA transfers zero-shot from sim.
  - The training of the latent uses privileged sim factors (mass, COM, friction, terrain, motor strength).
  - Deployment only requires the regressor from observable history.
- For our robots, the analogous latent would be gripper/part properties and hole offset, inferred from force-torque history.

#### Q13. Residual RL for a force-controlled insertion

**Question.** Explain residual RL and how you would set it up for a force-controlled insertion.

**Short answer.** A learned policy adds a small correction to a hand-made controller. Keep the corrections small and keep the controller frozen.

**Answer.**

- The executed action is $`u' = \pi_H(s) + \pi_\theta(s)`$: the hand-engineered controller plus a learned residual.
- Store the residual $`u_t`$ in the replay buffer. Train $`\pi_\theta`$ with off-policy RL.
- It works because $`\pi_H`$ (an impedance controller with a search pattern) supplies a good prior. The prior already reaches the neighbourhood of success.
- So exploration only has to fix contact-rich corrections.
- The slide's Siemens block-insertion curves show residual RL outperforming pure RL within a few thousand steps.

The setup:

| Part | Choice |
|---|---|
| State | Pose, twist, filtered wrench, optionally a hole-image crop. |
| Action | A residual on the Cartesian velocity or the impedance setpoint (not torque). It has a hard clip (e.g. plus or minus 2 mm, plus or minus 2 deg). |
| Reward | Insertion depth progress minus a lateral force penalty. |
| Safety | Force thresholds that abort the episode. |

- Freeze the controller $`\pi_H`$ during training.
- If a controls engineer retunes it, the residual is now wrong. This is another cross-stage coupling.

#### Q14. The real, sim, real loop of the drone-racing paper

**Question.** "Real -> sim -> real": how do you build the loop from the drone-racing paper?
What does it change about the data you collect?

**Short answer.** Fit the simulator errors from real data. Train in the repaired simulator. Then value real data by how much it shrinks the sim-real gap.

**Answer.** The loop:

1. Collect real trajectories with a baseline controller.
2. Fit residual models of what the simulator gets wrong.
   - A dynamics residual: force/torque as a function of state and action.
   - A perception residual: the difference between ground-truth and estimated state, modelled empirically.
3. Inject both residuals into the simulator.
4. Train the policy with model-free RL in the augmented simulator.
5. Deploy.
6. Repeat as the policy visits new states.

The consequences for the pipeline:

- Now the *value* of a real-world trajectory is how much it reduces the sim-real residual error.
- The error counts in the state region that the policy visits. Task success does not measure the value.
- So model uncertainty drives the collection plan: states where the residual model has high variance or extrapolates.
- This is a data-valuation metric that I can compute offline.
- The evaluation of the simulator (rollout error, closed-loop transfer gap) becomes a first-class CI metric. It stands beside the policy success rate.

#### Q15. Safe autonomous data-collection rollouts

**Question.** How do you make autonomous data-collection rollouts safe on a real arm?

**Short answer.** Put a model-based safety filter between the policy and the robot. The filter changes the action as little as it can.

**Answer.**

- This is Example 4 from the lecture: guard the learned policy with model-based control.
- A control barrier function (CBF) filter solves a small QP (quadratic program) at each step.
- It minimally modifies the policy action $`u^{\text{RL}}`$.
- The goal: a safety set $`h(x) \ge 0`$ stays forward-invariant. The set covers joint limits, workspace, and the force limit via the impedance model.
- The condition is $`\dot{h} \ge -\alpha h`$.
- The filter uses the nominal dynamics, which for an arm we know.

Layers on top of the filter:

- Force/torque thresholds that trigger a compliant retract.
- Velocity caps that scale with proximity to obstacles.
- A watchdog on the state estimator.

The result:

- This lets us run overnight autonomous rollouts. This is the cheapest way to scale robot data.
- We log the interventions of the filter as labels ("policy proposed unsafe action here"). This is useful curation signal.

#### Q16. Superposition versus hierarchical hybrids

**Question.** Superposition vs hierarchical hybrids (CAJun). What should the learned policy output?

**Short answer.** Superposition adds a correction on the same level. Hierarchical sends targets down to a model-based controller. The hierarchical form usually suits real hardware better.

**Answer.**

| Hybrid | How it works |
|---|---|
| Superposition | It adds $`\pi_m(x) + \pi_{\text{RL}}(x)`$ at the same level (like residual RL). |
| Hierarchical | RL outputs targets that a model-based low-level controller realises. In CAJun, RL outputs centroidal targets and a learned centroidal controller does the leg control. |

- The hierarchical form is usually better on real hardware.
  - The low-level controller enforces physical constraints.
  - It runs at high rate.
  - It gives the learned policy a low-dimensional, well-conditioned action space.
- The learned policy then runs at 10 to 50 Hz with a longer effective horizon.
- The cost: the interface constrains what RL can do.
- So the choice of action space is a design decision. You must make it *before* data collection, because you record demonstrations and rollouts in that action space.
- For manipulation I would pick end-effector delta pose plus a stiffness command (so the policy can modulate compliance). I would not pick joint torques.

#### Q17. Sampling-based MPC

**Question.** Sampling-based MPC: how does it work, when do you use it, and what is the compute budget?

**Short answer.** Sample many input sequences, run them through the model, and average them by cost. It needs no gradients. The cost is the number of model evaluations.

**Answer.** At each control step:

1. Sample $`K`$ perturbations around the previous control sequence.
2. Roll each one through the model over the horizon $`H`$.
3. Compute the costs.
4. Form the new sequence as a cost-weighted average. MPPI (model predictive path integral) uses the weights $`\exp(-\text{cost}/\lambda)`$.
   - Details of MPPI weights are from general knowledge, not this slide.
5. Execute the first action and shift.

When to use it:

- It handles non-smooth costs, contacts and learned neural models directly, because it needs no gradients.
- It parallelises on a GPU.
- The slide's off-road racing uses it.
- Gradient-based methods (iLQR/SQP) win when the model is smooth and you need precision.
- Sampling wins when the model is a black box.

The budget:

- It needs $`K \times H`$ model evaluations per step.
- Example: 1000 samples x 50 steps at 50 Hz is 2.5M evaluations/s.
- This is fine for an analytic or small-network model. It is not fine for a large one.
- So learned models for MPC must be cheap.

#### Q18. Is MFRL plus sim2real model-based or model-free?

**Question.** "Is MFRL + sim2real model-based or model-free?"

**Short answer.** The optimizer is model-free. The system is model-based, because the simulator is the model.

**Answer.**

- The optimizer is model-free. But the system is model-based: the simulator *is* the model.
- Everything that determines transfer is model engineering: system identification, domain randomization ranges, learned residuals.
- So model-based tools apply:
  - You can evaluate and improve the model independently of the policy (rollout error, residual statistics).
  - You can ask which real data most improves the model.
  - You can use adaptive control ideas (RMA, DATT) to close the remaining gap online.
- I frame every sim2real project as MBRL with a very expensive model.

#### Q19. System identification for a new robot

**Question.** How would you set up system identification for a new robot arriving in the fleet?

**Short answer.** Use three levels. Identify the known structure first. Fit a small network to the leftover error. Adapt online for slow drift.

**Answer.** Three levels from [S7](#s7-what-if-we-know-the-transition-dynamics):

1. **Structured sysID.** The model is a known rigid-body model. The unknowns are link inertias, motor constants, joint friction (Coulomb + viscous) and gear elasticity.
   - Collect excitation trajectories. They must be persistently exciting, e.g. sums of sinusoids within joint limits.
   - Solve the linear-in-parameters least squares.
   - Validate on held-out trajectories via torque prediction error.
2. **Residual model learning.** Fit a small network on the residual between the identified model and the data. It covers the parts that the structure misses (cable drag, temperature).
3. **Online adaptation.** Use integral/L1 terms for slow drift.

Then:

- Automate this as a pipeline stage with a report.
- The report holds the parameter values with confidence intervals, and the validation error.
- The report gates deployment.
- The reason: a mis-identified inertia shows up downstream as tracking error that a learned policy then wrongly compensates.

#### Q20. Evaluating a learned dynamics model

**Question.** How do you evaluate a learned dynamics model before trusting it for planning or data generation?

**Short answer.** One-step error is not enough. Check multi-step rollouts, calibration, closed-loop use and error by state region. Then test whether an optimizer exploits the model.

**Answer.** One-step prediction error is necessary but weak. The relevant metrics:

- Multi-step open-loop rollout error over the planning horizon (compounding error, plotted against horizon).
- Calibration of any predicted uncertainty. Do the 90% intervals cover 90%?
- Closed-loop performance when you optimize an MPC or a policy against the model. Evaluate it on the real system or on a higher-fidelity simulator.
- Error stratified by state region (contact vs free space). The last metric is essential for deciding where to collect more data.

Also test exploitation:

- An optimizer will find the errors of the model.
- Check that planned trajectories do not exploit implausible dynamics (e.g. penetration, free energy).

#### Q21. Where the low-level controller leaks into model performance

**Question.** Where in the pipeline does a decision about the low-level controller leak into model performance?

**Short answer.** Everywhere. The controller shapes the data, so version it with the dataset.

**Answer.** Everywhere.

- The controller defines the action space recorded during teleop ([Q8](#q8-feedforward-and-imitation-learning-action-chunks), [Q16](#q16-superposition-versus-hierarchical-hybrids)).
- Its bandwidth and lag get baked into the demonstrations.
- Its gains determine how much of a disturbance the policy sees, and how much the controller absorbs.
- If someone retunes it between collection and deployment, the dataset is off-distribution without any change to the data.
- So I version the controller with the dataset. The metadata holds the gains, the feedforward model and the sysID parameters, in the zarr/dataset manifest.
- Evaluation runs replay the same controller build.
- This is the kind of stage-to-stage coupling that the lecture's control basics make explicit.

## 6. Connection to the Agile Robots role

**Source.** The job description. Anything more specific about the control stack of Agile Robots is unverified and stated as an assumption.

> **Plain words.** The lecture ideas map onto the work of the role. Seven links follow.

The facts about Agile Robots in this section come only from the job description:

| Fact | Value |
|---|---|
| Headquarters | Munich |
| Production site | Kaufbeuren |
| Employees | 2300+ |
| Mission | Bridge AI and robotics with force-moment sensing plus image processing for intelligent precision assembly |
| Scope of the role | The data-to-model pipeline: collection, generation, valuation, evaluation, post-training, on-robot deployment, VLA (vision-language-action)/imitation learning |

1. **MPC vs learned policies for precision assembly.** The message of the lecture: model-based control owns what is known. Learning owns what is not.
   - Model-based control owns rigid-body dynamics, tracking, stability and constraints.
   - Learning owns contact, part variation and perception.
   - For force-moment-sensing assembly, this suggests a layered deployed system. The layers:
     - A model-based compliant tracker with feedforward at kHz rate.
     - A learned (IL/VLA/residual) policy at tens of Hz. It emits references in a well-conditioned action space.
     - A model-based safety filter.
   - Interview stance: a VLA does not replace the impedance controller. It commands it.
   - You must freeze the choice of that interface before collection.
   - Related: [Q8](#q8-feedforward-and-imitation-learning-action-chunks), [Q16](#q16-superposition-versus-hierarchical-hybrids), [Q21](#q21-where-the-low-level-controller-leaks-into-model-performance).
2. **Sim2real as data generation = MBRL with an expensive model.** Real to sim to real ([S18](#s18-example-1-learn-a-simulator-and-do-mfrl)) is the template for the "Data Generation" responsibility. The steps:
   - Identify the robot ([Q19](#q19-system-identification-for-a-new-robot)).
   - Learn residual dynamics/perception models from real rollouts.
   - Generate synthetic data in Isaac Sim / MuJoCo.
   - Post-train, then deploy.

   Data valuation then has a principled target.
   Real data is valuable where it reduces the residual error of the simulator in states that the policy visits ([Q14](#q14-the-real-sim-real-loop-of-the-drone-racing-paper)).
3. **Adaptive control ideas for deployment robustness.** These ideas keep a policy trained on one fleet working across gripper wear, part batches and temperature:
   - RMA-style latent adaptation from force-torque history.
   - Integral/L1-style disturbance estimation.
   - These mechanisms define which signals we must log at collection time (wrench history, controller state).
   - This is a collection-design decision.
4. **Safety for autonomous rollouts.** CBF/model-based guards ([Q15](#q15-safe-autonomous-data-collection-rollouts)) are the enabler for scaling robot-generated data with autonomous rollouts and scripted policies.
   - Their interventions are free curation labels.
5. **Evaluation frameworks.** The stability/ISS vocabulary gives measurable acceptance criteria for deployment:
   - Tracking error bounds under injected disturbances.
   - Steady-state force error.
   - Recovery time after a perturbation.
   - A learned-model evaluation suite ([Q20](#q20-evaluating-a-learned-dynamics-model)) belongs beside the policy success rate in CI.
6. **Coding-exercise hooks (numpy/torch only).** The exercises:
   - Implement PD + feedforward tracking on a double integrator and show the error dynamics.
   - Implement a continuous-time LQR by integrating the Riccati ODE (verified: $`K = [1, \sqrt{3}]`$ for the double integrator).
   - Implement the action composition and the replay logic of residual RL.
   - Implement a delta-dynamics fit (IRP) on a toy nonlinear system.
   - Linearize the planar drone with finite differences and check controllability.
7. **Assumption to flag in the interview (unverified).** Agile Robots' arms expose a torque- or impedance-controlled interface.
   - If the arms expose only position control, the learned policy must realize the compliance in its action space.
   - Example: admittance from measured wrench.
   - This changes the entire collection setup.
