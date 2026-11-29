# Sim2real and robot simulators: CMU 16-831 lecture L21 digest

> **In one sentence.** This note answers why robot learning uses simulators and how three methods close the gap to reality.

| Item | Value |
|---|---|
| Topic | Digest of the lecture L21 "Robot Simulation and Sim2Real". Course: CMU 16-831 Introduction to Robot Learning, Spring 2024, CMU Robotics Institute. Instructor: Guanya Shi (LeCAR lab). Topic group 8 "Specialized topics". |
| Source | [Lecture_21-Simulation_and_Sim2Real.pdf](../materials/Lecture_21-Simulation_and_Sim2Real.pdf). Deck length: 42 slides (slide 42 is "Thank You"). Slide credits: "some slides are from 22F, 23F, Berkeley CS 285, and CMU 10-703". |
| Compiled | The original note gives no date |
| Read this when | You prepare for the Agile Robots interview and need simulators, sim2real, domain randomization, teacher-student learning or hierarchical control. Or you need a DR range of ABS or H2O |
| Search words | sim2real, real2sim, domain randomization, DR, robust control, adaptive control, privileged teacher, teacher-student, RMA, DATT, CAJun, ABS, H2O, Isaac Gym, MuJoCo |

## At a glance

1. Simulated data is cheap, fast, scalable, safe and labeled, and it causes no wear.
   Model-free RL can need more than 10,000,000 robot interactions. See [section 2.2](#22-why-sim2real-is-useful-but-challenging).
2. A GPU simulator reaches 1284 million steps/s. At 100 Hz that is about 5 months of simulated flight per second.
   See [S17](#s17-extremely-fast-and-scalable-simulation).
3. The gap between simulation and reality has two kinds. A parametric mismatch has wrong parameter values; a non-parametric mismatch misses effects.
   See [section 3.1](#31-dynamics-with-an-uncertainty-parameter).
4. Domain randomization trains one policy over many random worlds. The slide calls it "an approximation of robust control".
   See [section 2.3](#23-domain-randomization-dr) and [section 3.3](#33-domain-randomization-as-robust-control).
5. Learning to adapt trains a teacher with privileged information in sim. A student with real-world inputs only learns from it by imitation learning.
   See [section 2.4](#24-learning-to-adapt) and [section 3.5](#35-learning-to-adapt-and-adaptive-control).
6. The student does not have to imitate actions. RMA predicts a latent, ABS predicts rays, DATT estimates the disturbance.
   See [Q20](#q20-student-learning-outside-the-action-space).
7. A hierarchy lets RL give high-level commands to a model-based controller. CAJun needs 20 min training and little domain randomization.
   See [section 2.5](#25-learning-higher-level-policies) and [section 3.6](#36-hierarchical-policy).
8. The ABS and H2O tables give real DR ranges, for example a control delay of 20 to 60 ms.
   See [DR ranges used on real robots](#dr-ranges-used-on-real-robots).
9. A DR range is a data-generation decision that also changes the evaluation numbers.
   See [Q19](#q19-a-data-generation-decision-that-changes-evaluation).

## Big picture

```mermaid
flowchart TD
    A["Simulators: cheap, fast, safe, labeled data"] --> B["Sim2real gap"]
    B --> C["Parametric mismatch: wrong values of e"]
    B --> D["Non-parametric mismatch: missing terms"]
    C --> K["Real2sim: system identification of e"]
    K --> E["Method 1: domain randomization = robust control"]
    C --> E
    C --> F["Method 2: learning to adapt = adaptive control"]
    E --> H["Both: robust adaptive control"]
    F --> H
    F --> I["Privileged teacher, then student by imitation learning"]
    D --> J["Online disturbance estimate, as in DATT"]
    D --> G["Method 3: higher-level policies = abstraction"]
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
  - [2.1 Robot simulators](#21-robot-simulators)
  - [2.2 Why sim2real is useful but challenging](#22-why-sim2real-is-useful-but-challenging)
  - [2.3 Domain randomization (DR)](#23-domain-randomization-dr)
  - [2.4 Learning to adapt](#24-learning-to-adapt)
  - [2.5 Learning higher-level policies](#25-learning-higher-level-policies)
- [3. Key equations and algorithms](#3-key-equations-and-algorithms)
  - [3.1 Dynamics with an uncertainty parameter](#31-dynamics-with-an-uncertainty-parameter)
  - [3.2 RL objective and why simulation](#32-rl-objective-and-why-simulation)
  - [3.3 Domain randomization as robust control](#33-domain-randomization-as-robust-control)
  - [3.4 DR vs data augmentation](#34-dr-vs-data-augmentation)
  - [3.5 Learning to adapt and adaptive control](#35-learning-to-adapt-and-adaptive-control)
  - [3.6 Hierarchical policy](#36-hierarchical-policy)
  - [3.7 Real-to-sim (system identification)](#37-real-to-sim-system-identification)
- [4. Claims and numbers worth remembering](#4-claims-and-numbers-worth-remembering)
- [5. Interview questions derivable from this lecture](#5-interview-questions-derivable-from-this-lecture)
- [6. How this connects to the Agile Robots role](#6-how-this-connects-to-the-agile-robots-role)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| [reconstructed] or [beyond deck] | A reconstruction by the original author. The cases are in the list below the table. |
| [from memory of the paper, verify before quoting] | A fact about a paper that goes beyond what the slide shows. Q18 uses a short form: details beyond the slides are from memory of the paper; verify. |
| unverified | A statement about Agile Robots that the author did not verify. The note phrases it as a proposal, not as a description. |
| Values read off the plot | The numbers come from reading a plot of a slide. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short restatement of a long answer. It adds no fact. |
| S6, S7 to S8 | A slide or a group of slides. The number is the slide number of the deck. |
| Q1 to Q22 | The interview questions of [section 5](#5-interview-questions-derivable-from-this-lecture). |

The original marks a reconstruction with [reconstructed] or [beyond deck] in two cases:

- An equation on a slide is only a figure fragment (RMA, DATT, CAJun).
- The author adds material that is not on the slide.

Some markers add a reason, for example [reconstructed from L1 theory; the slide only shows the block].

The original describes its reading method: the author rendered all 42 slides as images and read them.
The text was legible.

The original lists these slide typos:

| Slide | Typo | Meaning |
|---|---|---|
| 20 | "intentia" | inertia |
| 34 | "fraction" | friction |
| 18 | "Joonho et al." | Joonho Lee et al. |

| Goal | Read |
|---|---|
| Get the whole story fast | [At a glance](#at-a-glance), [Big picture](#big-picture), [section 1](#1-outline-of-the-deck) |
| Learn the three methods | [Section 2.3](#23-domain-randomization-dr), [section 2.4](#24-learning-to-adapt), [section 2.5](#25-learning-higher-level-policies), then [section 3.3](#33-domain-randomization-as-robust-control), [section 3.5](#35-learning-to-adapt-and-adaptive-control), [section 3.6](#36-hierarchical-policy) |
| Find numbers and DR ranges | [Section 4](#4-claims-and-numbers-worth-remembering), [S17](#s17-extremely-fast-and-scalable-simulation), [S24 to S25](#s24-to-s25-abs-domain-randomization-settings), [S27 to S28](#s27-to-s28-h2o-domain-randomization-settings) |
| Prepare the interview | [Section 5](#5-interview-questions-derivable-from-this-lecture), [section 6](#6-how-this-connects-to-the-agile-robots-role) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Sim2real | Transfer of a policy from simulation to the real robot. | [Section 2.2](#22-why-sim2real-is-useful-but-challenging) |
| Real2sim | Identify the simulator parameters from real logs. It is the first half of real-to-sim-to-real. | [Section 3.7](#37-real-to-sim-system-identification) |
| Physics-based simulator | A simulator in which explicit physical laws govern the simulation process. | [S6](#s6-physics-based-and-data-driven-simulators) |
| Parametric mismatch | The simulator uses different parameter values than reality. | [Section 3.1](#31-dynamics-with-an-uncertainty-parameter) |
| Non-parametric mismatch | The simulator does not model some effects at all. | [Section 3.1](#31-dynamics-with-an-uncertainty-parameter) |
| Domain randomization | Randomize the parameter $`e`$ in simulation. Train one policy that works for many values of $`e`$. | [S23](#s23-key-idea-of-domain-randomization) |
| Data augmentation | Transform the samples of a fixed labeled dataset. The labels do not change. | [Section 3.4](#34-dr-vs-data-augmentation) |
| Robust control | Control that must work for every $`e`$ in a set: the worst case. | [Section 3.3](#33-domain-randomization-as-robust-control) |
| Adaptive control | Control with a policy that adapts to the current $`e`$. | [S30](#s30-key-idea-of-learning-to-adapt) |
| Robust adaptive control | Domain randomization and learning to adapt together. | [S30](#s30-key-idea-of-learning-to-adapt) |
| Privileged information | Information that only the simulator gives, for example contact forces, friction, terrain profile. | [S32 to S34](#s32-to-s34-locomotion-with-a-privileged-teacher) |
| Privileged teacher | A policy that trains in simulation with privileged information. | [S30](#s30-key-idea-of-learning-to-adapt) |
| Student policy | A policy that uses only information available in the real world. It learns from the teacher. | [S30](#s30-key-idea-of-learning-to-adapt) |
| Proprioceptive history | Past readings of the robot's own sensors, such as IMU and joint angles. | [S32 to S34](#s32-to-s34-locomotion-with-a-privileged-teacher) |
| Covariate shift | The student meets states that differ from the states of its training data. | [Algorithm](#algorithm-of-the-privileged-teacher-and-the-student) |
| Identifiability | The parameter $`e`$, or its effect on the dynamics, is recoverable from the history. | [Section 3.5](#35-learning-to-adapt-and-adaptive-control) |
| Extrinsics latent | The short vector $`z_t`$ of RMA that summarizes the environment factors. | [RMA phases](#rma-phases-as-equations) |
| Adaptation module | The RMA network that estimates the latent from the history. | [S35](#s35-rma-student-learning-in-latent-space) |
| L1 adaptive control | The adaptive controller of DATT. It gives an online estimate of the disturbance. | [DATT dynamics](#datt-dynamics-and-the-l1-estimate) |
| Reach-avoid value network | The ABS network that learns from agile-policy rollouts. | [S36](#s36-abs-variant-the-student-predicts-rays) |
| Ground reaction force | The force between a foot and the ground. The CAJun QP optimizes it. | [S40](#s40-cajun-centroidal-rl-and-a-qp-based-mpc) |
| Friction cone | The last two constraints of the CAJun QP, in the pyramid approximation. | [S40](#s40-cajun-centroidal-rl-and-a-qp-based-mpc) |
| Terrain curriculum | Training samples terrains near the policy's capability frontier. | [Q21](#q21-the-automatic-terrain-curriculum) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`x`$, $`x_t`$ | The state. | [Section 3](#3-key-equations-and-algorithms) |
| $`u`$, $`a_t`$ | The action or control. The slides use $`a`$ for the policy output and $`u`$ for the control input. | [Section 3](#3-key-equations-and-algorithms) |
| $`e`$ | The environment or uncertainty parameter. | [Section 3.1](#31-dynamics-with-an-uncertainty-parameter) |
| $`\theta`$ | The policy parameters. | [Section 3](#3-key-equations-and-algorithms) |
| $`f`$ | The dynamics. In the CAJun QP: the foot contact forces. | [S20 to S21](#s20-to-s21-parametric-and-non-parametric-mismatches) |
| $`r_t`$ | The reward at step $`t`$. | [S15](#s15-sample-inefficiency-of-rl) |
| $`T`$ | In S15: the horizon. In section 3.4: an augmentation. | [S15](#s15-sample-inefficiency-of-rl) |
| $`\gamma`$ | The discount factor. | [Section 3.3](#33-domain-randomization-as-robust-control) |
| $`p(e)`$ | The distribution from which DR samples $`e`$. | [Section 3.3](#33-domain-randomization-as-robust-control) |
| $`U(a, b)`$ | The uniform distribution between $`a`$ and $`b`$. | [S24 to S25](#s24-to-s25-abs-domain-randomization-settings) |
| $`\pi(x)`$, $`\pi(x, e)`$ | The robust policy and the adaptive policy. | [S23](#s23-key-idea-of-domain-randomization) |
| $`\pi_s`$, $`\pi_S`$ | The student policy. | [S30](#s30-key-idea-of-learning-to-adapt) |
| $`\pi_T`$ | The teacher policy. | [Algorithm](#algorithm-of-the-privileged-teacher-and-the-student) |
| $`o_t`$ | The observation. | [S32 to S34](#s32-to-s34-locomotion-with-a-privileged-teacher) |
| $`H`$, $`H_t`$ | The history of past observations and actions. | [S32 to S34](#s32-to-s34-locomotion-with-a-privileged-teacher) |
| $`l_t`$, $`\bar{l}_t`$ | The latent of the encoder, and the teacher latent. | [S32 to S34](#s32-to-s34-locomotion-with-a-privileged-teacher) |
| $`\bar{a}_t`$ | The teacher action. | [S32 to S34](#s32-to-s34-locomotion-with-a-privileged-teacher) |
| $`z_t`$, $`\hat{z}_t`$ | The RMA latent and its estimate. | [S35](#s35-rma-student-learning-in-latent-space) |
| $`\mu`$ | In RMA: the environment factor encoder. In the CAJun QP: the friction coefficient. | [S35](#s35-rma-student-learning-in-latent-space) |
| $`\phi`$ | The RMA adaptation module, the DATT feedforward encoder, or the student parameters. | [S35](#s35-rma-student-learning-in-latent-space) |
| $`d`$, $`\hat{d}_t`$ | The unknown disturbance of DATT and its estimate. | [S37](#s37-datt-the-student-predicts-unknown-dynamics) |
| $`h_t`$ | The feedforward embedding of the reference trajectory. | [S37](#s37-datt-the-student-predicts-unknown-dynamics) |
| $`\pi_{\text{RL}}`$, $`\pi_m`$ | The learned high-level policy and the model-based controller. | [S39](#s39-abstraction) |
| $`p_s + p_r`$ | The swing-leg residual trajectory of CAJun. | [S40](#s40-cajun-centroidal-rl-and-a-qp-based-mpc) |
| $`\ddot{q}`$, $`\ddot{q}^{\text{ref}}`$ | The centroidal acceleration and its target. | [S40](#s40-cajun-centroidal-rl-and-a-qp-based-mpc) |
| $`\hat{e}`$ | The parameter that system identification fits to real logs. | [Section 3.7](#37-real-to-sim-system-identification) |
| $`p_{\text{eval}}(e)`$ | A held-out distribution of $`e`$ for evaluation. | [Q19](#q19-a-data-generation-decision-that-changes-evaluation) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| CMU | Carnegie Mellon University |
| RL | reinforcement learning |
| MBRL | model-based reinforcement learning |
| MDP | Markov Decision Process |
| DR | domain randomization |
| IL | imitation learning |
| DAgger | Dataset Aggregation |
| PPO | Proximal Policy Optimization |
| SAC | Soft Actor-Critic |
| TCN | Temporal Convolutional Network |
| MLP | multilayer perceptron |
| RMA | Rapid Motor Adaptation |
| ABS | Agile But Safe |
| H2O | Human2Humanoid |
| DATT | Deep Adaptive Trajectory Tracking |
| CAJun | Continuous Adaptive Jumping using a Learned Centroidal Controller |
| QP | Quadratic Program |
| MPC | Model Predictive Control |
| GRF | ground reaction force |
| CoM | center of mass |
| E2E | end-to-end |
| ERFI | external random force injection |
| PD | proportional-derivative |
| PID | proportional-integral-derivative |
| IK | inverse kinematics |
| MJX | MuJoCo XLA |
| XLA | Accelerated Linear Algebra |
| GPU | graphics processing unit |
| TPU | tensor processing unit |
| RGBD | color images plus depth |
| IMU | inertial measurement unit |
| ROS | Robot Operating System |
| VR | virtual reality |
| AR | augmented reality |
| MPM | Material Point Method |
| CAD | computer-aided design |
| F/T | force/torque |
| VLA | vision-language-action |
| DoF | degrees of freedom |
| MSE | mean squared error |
| CI | continuous integration |
| URDF | Unified Robot Description Format |
| USD | Universal Scene Description |
| sys-ID | system identification |

## 1. Outline of the deck

> **Plain words.** The deck starts with simulators. Then it explains why the gap to reality is hard. Then it gives three methods to close the gap.

| Slides | Section |
|---|---|
| 1 to 5 | Front matter |
| 6 to 13 | Robot simulators |
| 14 to 21 | Why sim2real is useful but hard |
| 22 to 28 | Method 1: Domain randomization |
| 29 to 37 | Method 2: Learning to adapt |
| 38 to 41 | Method 3: Learning higher-level policies |
| 42 | Close |

The content of each section:

- **Slides 1 to 5, front matter.**
  - Title slide: humanoid retargeting in sim and real-time whole-body teleoperation, human2humanoid.com.
  - Recording reminder, course structure, outline.
- **Slides 6 to 13, robot simulators.**
  - Physics-based and data-driven simulators. The simulately.wiki taxonomy table.
  - Isaac Gym, MuJoCo/MJX (MuJoCo XLA), PyBullet, Gazebo.
  - Simulators beyond robotics: games, medical, digital twins, Taichi.
- **Slides 14 to 21, why sim2real is useful but hard.**
  - Reinforcement learning (RL) sample inefficiency: more than 10M interactions.
  - Four advantages of sim data. Throughput numbers of "Learning to Fly in Seconds".
  - Free ground-truth labels and an automatic terrain curriculum.
  - Parametric and non-parametric mismatch.
- **Slides 22 to 28, method 1: domain randomization.**
  - Domain randomization (DR) randomizes $`e`$ in $`x_{t+1} = f(x_t, u_t, e)`$. It gives a single robust policy $`\pi(x)`$.
  - Tobin et al. 2017 on perception DR.
  - The Agile But Safe (ABS) DR table. DR vs data augmentation. The Human2Humanoid (H2O) DR table.
- **Slides 29 to 37, method 2: learning to adapt.**
  - An adaptive policy $`\pi(x, e)`$. A privileged teacher to student pipeline, which is imitation learning (IL).
  - Learning by Cheating.
  - Lee et al. on quadruped locomotion, with a Temporal Convolutional Network (TCN) student on the proprioceptive history.
  - Variants where the student does not imitate actions. Rapid Motor Adaptation (RMA) predicts a latent. ABS predicts rays.
  - Deep Adaptive Trajectory Tracking (DATT) predicts unknown dynamics via L1 adaptive control.
- **Slides 38 to 41, method 3: learning higher-level policies.**
  - Learn $`\pi_{\text{RL}}(x)`$ on top of a model-based controller $`\pi_m(x, \pi_{\text{RL}})`$.
  - CAJun: Continuous Adaptive Jumping using a Learned Centroidal Controller.
  - CAJun uses centroidal RL and a Quadratic Program (QP) in Model Predictive Control (MPC) for ground reaction forces.
  - Advantages over end-to-end RL.
- **Slide 42, close.** Thank you.

The three methods form a ladder of control-theoretic analogies:

| Method | Control-theory analogy |
|---|---|
| Domain randomization | Robust control |
| Learning to adapt | Adaptive control |
| Both together | Robust adaptive control |
| Hierarchical policies | Abstraction, so that RL never has to close the loop on the mismatched low-level dynamics |

## 2. Key ideas slide-by-slide

This section condenses the slides.

### 2.1 Robot simulators

**Source.** Slides 6 to 13.

> **Plain words.** A simulator is a computer program that imitates a robot and its world. Many such programs exist.

#### S6. Physics-based and data-driven simulators

The slide says: "Thanks to computer graphics and computational physics, there are many simulators."

- The lecture focuses on *physics-based* simulators. Explicit physical laws govern the simulation process.
- Non-physics-based (data-driven) simulators exist too. Example: OpenAI Sora.
- The slide shows video generation by Sora: an off-road car and pirate ships in a coffee cup.

#### S7 to S8. Simulator taxonomy

The table follows the simulately.wiki taxonomy.

| Simulator | Physics engine | Rendering | Sensors | Dynamics | GPU-accelerated simulation | Open source |
|---|---|---|---|---|---|---|
| Isaac Sim | PhysX 5 | Rasterization and ray tracing | RGBD, Lidar, force/effort, IMU, contact, proximity | Rigid, soft, cloth, fluid | Yes | No |
| Isaac Gym | PhysX 5, Flex | Rasterization | RGBD, force, contact | Rigid, soft, cloth | Yes | No |
| SAPIEN | PhysX 5, Warp | Rasterization and ray tracing | RGBD, force, contact | Rigid, soft, fluid | No | Yes |
| PyBullet | Bullet | Rasterization | RGBD, force, IMU, tactile | Rigid, soft, cloth | No | Yes |
| MuJoCo | MuJoCo engine | Rasterization | RGBD, force, IMU, tactile | Rigid, soft, cloth | Yes (marked with a caveat symbol, that is, via MJX) | Yes |
| CoppeliaSim | MuJoCo, Bullet, ODE, Newton, Vortex | Rasterization and ray tracing | RGBD, force, contact | Rigid, soft, cloth | No | Yes |
| Gazebo | Bullet, ODE, DART, Simbody | Rasterization | RGBD, Lidar, force, IMU | Rigid, soft, cloth | No | Yes |

RGBD means color images plus depth. IMU means inertial measurement unit. GPU means graphics processing unit.

#### S9. Isaac Gym

> **Plain words.** Isaac Gym runs thousands of copies of the robot world at the same time on one GPU.

- It is end-to-end GPU accelerated.
- It uses massive parallelization of thousands of environments.
- The thumbnails show: Ant, humanoid, Shadow-hand cube, quadruped, Franka, Ingenuity helicopter, and others.

#### S10. MuJoCo

MuJoCo stands for "Multi-Joint dynamics with Contact".

- It is free and open source.
- MuJoCo XLA (MJX) allows GPU/TPU acceleration. XLA means Accelerated Linear Algebra. TPU means tensor processing unit.
- Gym has 11 MuJoCo tasks:
  1. Ant
  2. Half Cheetah
  3. Hopper
  4. Humanoid Standup
  5. Humanoid
  6. Inverted Double Pendulum
  7. Inverted Pendulum
  8. Pusher
  9. Reacher
  10. Swimmer
  11. Walker2D

#### S11. PyBullet

PyBullet is free, open source and Python.

#### S12. Gazebo

Gazebo interfaces nicely with the Robot Operating System (ROS). It is C++.

#### S13. Simulators beyond robotics

- Simulators are also central to games, virtual reality (VR), augmented reality (AR) and graphics.
- They are central to medical applications.
- They are central to manufacturing (digital twins).
- The slide shows Taichi Lang with differentiable physics and Material Point Method (MPM) demos.

### 2.2 Why sim2real is useful but challenging

**Source.** Slides 14 to 21.

> **Plain words.** Real robots learn slowly and wear out. A simulator is fast, safe and cheap. But a simulator never matches the real world exactly.

#### S15. Sample inefficiency of RL

Many robot learning algorithms, especially RL, are very sample inefficient.

The slide illustrates this with rope manipulation. The loop is:

$`x_t \to \pi(x_t; \theta) \to a_t \to x_{t+1}, r_{t+1}`$

The objective is below. The rope task needs "over 10,000,000 robot interactions".

```math
\max_\theta \sum_{t=1}^{T} r_t
```

#### S16. Four advantages of simulated data

1. Cheap, fast and scalable.
2. Safe.
3. Labeled: access to an "oracle" (the ground truth).
4. No wear and tear of the robot.

#### S17. Extremely fast and scalable simulation

The slide says: "Extremely fast and scalable". The example is *Learning to Fly in Seconds* (Eschmann, Albani, Loianno; RLtools).

| Quantity | Value |
|---|---|
| Simulator | Multirotor dynamics simulator on an NVIDIA T2000 laptop GPU |
| Throughput | 1284 million steps/s |
| Parallel environments | 64 blocks x 128 threads = 8192 environments |
| Steps for each environment | 1,000,000 |
| Kernel time | 6380 ms |
| Simulation frequency | 100 Hz |
| Simulated flight per second | About 5 months |
| Speed-up over Flightmare | About 6420x (Flightmare: 200,000 steps/s on a laptop) |
| Policy training | 18 s on a 2020 MacBook Pro (M1) |

#### S18. Get expensive labels for free

The slide says: "Get expensive labels for free".

**Left panel.** Ground truth in PyBullet:

- segmentation
- depth
- optical flow
- surface normals
- object coordinates

**Right panel.** An automatic terrain curriculum from Lee et al., *Learning quadrupedal locomotion over challenging terrain*, Science Robotics 2020.

The terrains have parameters:

| Terrain | Parameters |
|---|---|
| Hills | Roughness, frequency, amplitude |
| Steps | Width, height |
| Stairs | Width, height |

The loop of the curriculum:

1. Randomly sample the initial terrain parameters $`\langle c_{T,0}, w_0 \rangle`$.
2. Propagate particles by a random walk: $`c_{T,i-1} \to c_{T,i}`$.
3. Generate trajectories.
4. Compute the reward.

The simulator provides *privileged terrain information*.

#### S19. Sim2real is never easy

The slide says: "However, sim2real is never easy".

- It is hard to replicate the real world exactly.
- **Non-parametric mismatches.** The simulator does not model some effects at all.
- **Parametric mismatches.** The simulator uses different parameter values than reality.

#### S20 to S21. Parametric and non-parametric mismatches

**Source.** The slides recap the model-based reinforcement learning (MBRL) lectures.

| Mismatch | Examples |
|---|---|
| Parametric | Robot mass/inertia, friction, etc. |
| Non-parametric | Complex aerodynamics, fluid dynamics, tire dynamics |

The dynamics, in continuous and in discrete time:

```math
\dot{x} = \frac{dx}{dt} = f(x, u) \qquad\qquad x_{t+1} = f(x_t, u_t)
```

The slides give these examples:

- The Go1 robot in simulation and on carpet.
- Aerodynamics in wind (Neural-Fly).
- Fluid dynamics (MIT van Rees lab).
- Off-road vehicle dynamics (UW Racer team).

### 2.3 Domain randomization (DR)

**Source.** Slides 22 to 28.

> **Plain words.** Change the simulated world in every run. Train one policy that copes with all these worlds.

#### S23. Key idea of domain randomization

**Idea.** Randomize the environment parameter $`e`$ in the dynamics:

```math
x_{t+1} = f(x_t, u_t, e)
```

- Train a *single* RL policy $`\pi(x)`$ that works for *many* values of $`e`$.
- The slide calls this "an approximation of robust control".

**Original paper.** Tobin, Fong, Ray, Schneider, Zaremba, Abbeel: *Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World*.

- It focused on perception.
- The authors trained an object detector on hundreds of thousands of low-fidelity rendered images.
- The images had random camera positions, lighting, object positions and non-realistic textures.
- The authors then used the detector in the real world with no additional training.

Since then, people use DR on all parts of the simulation: perception, dynamics, sensor input, delay, etc.

#### S24 to S25. ABS: domain randomization settings

**Source.** *Agile But Safe: Learning Collision-Free High-Speed Legged Locomotion* (He, Zhang, Xiao, He, Liu, Shi).
Robot: Unitree Go1.
The tables below follow Table II, "Domain randomization settings for agile policy training".

The notation $`U(a, b)`$ is the uniform distribution between $`a`$ and $`b`$.

**Observation.**

| Parameter | Value |
|---|---|
| Illusion | Enabled |
| Joint position noise | $`U(-0.01, 0.01)`$ rad |
| Joint velocity noise | $`U(-1.5, 1.5)`$ rad/s |
| Angular velocity noise | $`U(-0.2, 0.2)`$ rad/s |
| Projected gravity noise | $`U(-0.05, 0.05)`$ |
| log(ray distance) noise | $`U(-0.2, 0.2)`$ |

**Dynamics.**

| Parameter | Value |
|---|---|
| ERFI-50 | 0.78 N m x difficulty level (external random force injection on joints) |
| Friction factor | $`U(0.4, 1.1)`$ |
| Added base mass | $`U(-1.5, 1.5)`$ kg |
| Joint position biases | $`U(-0.08, 0.08)`$ rad |

**Episode.**

| Parameter | Value |
|---|---|
| Length | $`U(7.0, 9.0)`$ s |
| Initial position | $`x = y = 0`$ |
| Initial yaw | $`U(-\pi, \pi)`$ rad |
| Initial twist | $`U(-0.5, 0.5)`$ m/s or rad/s |
| Goal x position | $`x \sim U(1.5, 7.5)`$ m |
| Goal y position | $`y \sim U(-2.0, 2.0)`$ m |
| Goal heading | $`\operatorname{arctan2}(y_{\text{goal}}, x_{\text{goal}}) + U(-0.3, 0.3)`$ rad |

#### S26. Domain randomization vs data augmentation

> **Plain words.** Data augmentation changes the samples of a fixed dataset. DR changes the world that makes the samples.

DR relates to *data augmentation* in supervised learning, but the two differ.

- **Data augmentation** augments a fixed labeled dataset. Example in ABS: depth images go to a ray-prediction network. The augmentations are horizontal flip, random erase, Gaussian blur and Gaussian noise.
- **DR** randomizes the *generating process* (the Markov Decision Process, MDP). Policy optimization runs against this process.

#### S27 to S28. H2O: domain randomization settings

**Source.** *Human2Humanoid* (He\*, Luo\*, Xiao, Zhang, Kitani, Liu, Shi). Robot: Unitree H1. The tables follow the DR table on the slides.

**Dynamics randomization.**

| Parameter | Value |
|---|---|
| Friction | $`U(0.2, 1.1)`$ |
| Base center of mass (CoM) offset | $`U(-0.1, 0.1)`$ m |
| Link mass | $`U(0.7, 1.3)`$ x default kg |
| P gain | $`U(0.75, 1.25)`$ x default |
| D gain | $`U(0.75, 1.25)`$ x default |
| Torque RFI | 0.1 x torque limit N m |
| Control delay | $`U(20, 60)`$ ms |

**External perturbation.** Push the robot every 5 s with $`v_{xy} = 0.5`$ m/s.

**Randomized terrain.** Flat, rough, low obstacles.

**Fig. 7.** The policy keeps balance under powerful kicking, for both stable and dynamic teleoperated motions. The motions are boxing glove, box handover, stroller and soccer balls.

### 2.4 Learning to adapt

**Source.** Slides 29 to 37.

> **Plain words.** First train a teacher policy that knows which world it is in. Then train a student policy that sees only what the real robot senses. The student learns from the teacher.

#### S30. Key idea of learning to adapt

**Idea.** Use the same randomized $`e`$ as in DR. But train an *adaptive* policy $`\pi(x, e)`$.

- The slide calls this "an approximation of adaptive control".
- It does not conflict with DR. Doing both is robust adaptive control.

**Problem.** In the real world, $`e`$ is usually *unknown*.

**Steps.** The standard pipeline is learning from a privileged teacher:

1. Sim: train a teacher policy $`\pi(x, e)`$ with privileged information.
2. Sim: a student policy $`\pi_s(x, \text{info available in the real world})`$ learns from the teacher $`\pi(x, e)`$.
3. Real: deploy the student $`\pi_s(x, \text{info available in the real world})`$.

Phase 2 is an imitation learning problem (Lecture 6 of the course).

#### S31. Learning by Cheating

**Source.** Chen, Zhou, Koltun, Krähenbühl. Setting: driving in CARLA.

> **Plain words.** First teach an agent that sees everything. Then teach a second agent to copy it from camera images.

- **Stage 1.** A "privileged agent" sees the ground-truth state. The state holds traffic lights and the pose and velocity of other vehicles. It imitates the expert.
- **Stage 2.** A sensorimotor agent with camera input imitates the privileged agent.
- Both stages are IL.

#### S32 to S34. Locomotion with a privileged teacher

**Source.** Lee et al. 2020. Robot: ANYmal on mud, snow, rubble, forest and stairs.

- The privileged information is "almost everything available in sim". It includes contact states, contact forces, terrain profile, friction coefficient and disturbances.
- The student sees only the *proprioceptive history* (IMU, joint angles, etc.).
- The teacher trains with RL (Proximal Policy Optimization, PPO). In the driving example, IL also trained the teacher.
- Saved proprioceptive measurements: one every 0.02 s (50 Hz).

The architecture. MLP means multilayer perceptron.

| Part | Teacher | Student |
|---|---|---|
| Input | Privileged information $`x_t`$ | Proprioceptive history $`H = (h_{t-1}, \dots, h_{t-N})`$ |
| Encoder | MLP encoder | TCN encoder |
| Latent | $`l_t`$ | $`l_t`$ |
| Action head | An MLP maps $`(o_t, l_t)`$ to the action $`\bar{a}_t`$ | A copy of the teacher's MLP action head |
| Training | RL (PPO) | The student trains to imitate the teacher |

#### S35. RMA: student learning in latent space

**Source.** *Rapid Motor Adaptation for Legged Robots* (Kumar, Fu, Pathak, Malik).

> **Plain words.** The student does not copy the actions. It guesses a short code that describes the world. A fixed policy then uses the code.

**Idea.** The student does not have to learn in action space. RMA regresses in *latent space*.

**Phase 1.**

1. The environment factors $`e_t`$ are mass, CoM, friction, terrain height and motor strength.
2. The environment factor encoder $`\mu`$ maps $`e_t`$ to $`z_t`$.
3. The base policy $`\pi(x_t, a_{t-1}, z_t)`$ outputs $`a_t`$.

**Phase 2.**

1. The adaptation module $`\phi`$ maps the history $`(x_{t-51}, a_{t-51}), \dots, (x_{t-1}, a_{t-1})`$ to $`\hat{z}_t`$.
2. Training is regression to $`z_t`$.
3. Freeze the base policy.

**Deploy.** Run the base policy with $`\hat{z}_t`$.

#### S36. ABS variant: the student predicts rays

> **Plain words.** The student predicts ray distances. The ray distances then feed the policy.

The slide shows two pipelines:

| Start | Dataset | Network |
|---|---|---|
| Agile-policy rollouts in sim | Reach-avoid dataset | Reach-avoid value network |
| Sim | Perception dataset (depth image, ray distances) | Ray-prediction network |

#### S37. DATT: the student predicts unknown dynamics

**Source.** Deep Adaptive Trajectory Tracking (DATT), CoRL 2023 (oral).

> **Plain words.** A controller estimates the unknown disturbance. The policy uses this estimate to track the reference path.

**Rule.** The quadrotor model:

```math
\begin{aligned}
\dot{p} &= v
\\ m \dot{v} &= m g + R e_3 f_\Sigma + d
\\ \dot{R} &= R S(\omega)
\\ J \dot{\omega} &= J \omega \times \omega + \tau
\end{aligned}
```

Here $`d`$ is the unknown disturbance.

**Architecture.**

1. Rotate the reference trajectory $`p^d_t, \dots, p^d_{t+H}`$ into the body frame with $`R_t^\top`$.
2. The feedforward encoder $`\phi`$ maps it to the feedforward embedding $`h_t`$.
3. The state is $`x_t`$.
4. The feedback error is in the body frame.
5. The nominal model and the **L1 adaptive control** give the disturbance estimate $`\hat{d}_t`$.
6. The policy net $`\pi`$ takes all of these inputs. It outputs the desired $`f_\Sigma`$ and $`\omega`$.
7. The low-level controller receives $`f_\Sigma`$ and $`\omega`$.

**Plot.** It compares the L1-nonlinear baseline, L1-MPC and L1-DATT on a star-shaped trajectory. The slide also shows a long-exposure photo of the real flight.

### 2.5 Learning higher-level policies

**Source.** Slides 38 to 41.

> **Plain words.** Let the learned policy give only high-level orders. A model-based controller then handles the low-level motion.

#### S39. Abstraction

**Idea.** Learn higher-level policies, not low-level controllers. The reason: the low-level dynamics are very different between simulation and reality.

The block diagram has two blocks:

1. Reinforcement learning produces $`\pi_{\text{RL}}(x)`$.
2. A model-based controller takes it: $`\pi_m(x, \pi_{\text{RL}})`$. Its output goes to the robot.

#### S40. CAJun: centroidal RL and a QP-based MPC

**Source.** *CAJun: Continuous Adaptive Jumping using a Learned Centroidal Controller*, Yang et al., CoRL 2023. Robot: Go1.

> **Plain words.** The learned policy picks speed, step rhythm and foot swing. A solver then computes the ground forces.

**High level.** Centroidal RL outputs:

- the desired base velocity
- the gait frequency
- the swing-leg residual trajectory $`p_s + p_r`$

**Low level.** MPC optimizes the ground reaction force (GRF) with a QP:

```math
\begin{aligned}
\min_f \;& \lVert \ddot{q} - \ddot{q}^{\text{ref}} \rVert_U + \lVert f \rVert_V
\\ \text{s.t. } & \ddot{q} = A f + g
\\ & f_{i,z} = 0 \quad \text{(swing legs)}
\\ & f_{\min} \le f_{i,z} \le f_{\max}
\\ & -\mu f_{i,z} \le f_{i,x} \le \mu f_{i,z}
\\ & -\mu f_{i,z} \le f_{i,y} \le \mu f_{i,z}
\end{aligned}
```

The last two lines are the friction cone, in the pyramid approximation.

#### S41. CAJun vs end-to-end RL

The slide claims robust and adjustable continuous jumping.

**Why it matters.** The advantages of CAJun over end-to-end RL:

- longer jumping distances
- more robust
- data efficient (**20 min training**)
- **little domain randomization**

**Numbers.** The plot "Pronking distance vs payload". Values: read off the plot.

| Method | Pronking distance |
|---|---|
| CAJun | About 5.0 m. Flat from 0 to +4 kg (approx. 4.95 m to 5.08 m). |
| E2E (end-to-end) | About 4.2 m at 0 kg. It decays to about 3.9 m at +4 kg. |

## 3. Key equations and algorithms

> **Plain words.** This section writes the ideas of the slides as formulas.

**Notation.** The slides use $`a`$ for the policy output and $`u`$ for the control input interchangeably.

| Symbol | Meaning |
|---|---|
| $`x`$ | State |
| $`u`$ | Action or control |
| $`e`$ | Environment or uncertainty parameter |
| $`\theta`$ | Policy parameters |

### 3.1 Dynamics with an uncertainty parameter

**Source.** Slides 20, 23, 30.

> **Plain words.** The robot moves by a rule. The rule has an extra input for the world, such as friction or mass.

**Rule.**

```math
\begin{aligned}
\text{continuous:} \quad & \dot{x} = f(x, u)
\\ \text{discrete:} \quad & x_{t+1} = f(x_t, u_t)
\\ \text{with explicit environment parameters:} \quad & x_{t+1} = f(x_t, u_t, e)
\end{aligned}
```

**Parametric mismatch.** The function $`f`$ has the right structure, but $`e_{\text{sim}} \ne e_{\text{real}}`$. Examples: mass, inertia, friction, motor gains, delays.

**Non-parametric mismatch.** The function $`f_{\text{sim}}`$ omits terms entirely. One form is an unmodeled residual $`d`$. [reconstructed: the residual form is my formalization, the slide only names the categories]

```math
f_{\text{real}}(x, u) = f_{\text{sim}}(x, u, e) + d(x, u)
```

The residual $`d`$ stands for aerodynamics, fluids, tire/soil interaction, cable drag and backlash.

### 3.2 RL objective and why simulation

**Source.** Slide 15.

> **Plain words.** The policy must collect as much reward as it can. This needs many trials. A simulator makes the trials cheap.

**Rule.**

```math
\max_\theta \; \mathbb{E}_\tau\left[ \sum_{t=1}^{T} r_t \right] \quad \text{with } a_t = \pi(x_t; \theta), \; x_{t+1} \sim f
```

**Numbers.** Model-free RL routinely needs $`10^7`$ interactions.

- At 10 Hz on a real robot, that is about 12 days of nonstop interaction.
- This count is before failures, resets and hardware wear.
- Hence simulation.

### 3.3 Domain randomization as robust control

**Source.** Slide 23. [reconstructed]

> **Plain words.** Train for the average over many possible worlds. The policy does not know which world it is in.

**Rule.**

```math
\theta^* = \arg\max_\theta \; \mathbb{E}_{e \sim p(e)} \, \mathbb{E}_{\tau \sim p(\tau \mid \theta, e)} \left[ \sum_t \gamma^t r_t \right]
```

- The policy $`\pi_\theta(x)`$ has *no access to* $`e`$. It must be good on average over $`p(e)`$.
- Classical robust control is worst-case: $`\max_\theta \min_{e \in \mathcal{E}} J(\theta, e)`$.
- DR as usually implemented optimizes the *expected* return over $`p(e)`$. This is why the slide calls it an *approximation* of robust control.
- Worst-case or adversarial DR variants push it toward the min-max form. [beyond deck]

**Practical rule.** The support of $`p(e)`$ must cover $`e_{\text{real}}`$.

- Too narrow: the transfer fails.
- Too wide: the policy is conservative and has lower performance.
- CAJun (slide 41) lists "little domain randomization" as an advantage, precisely because heavy DR costs performance.

**Sampling granularity.** [beyond deck, standard practice]

- Per episode in the ABS and H2O tables.
- Sometimes per step for noise terms: resample the observation noise every step.
- Sample friction and mass per episode.

### 3.4 DR vs data augmentation

**Source.** Slide 26.

> **Plain words.** Data augmentation edits the samples of a fixed dataset. DR edits the world that makes the data.

**Data augmentation.** The dataset does not change: $`\mathcal{D} = \{(o_i, y_i)\}`$. The goal is:

```math
\min \; \mathbb{E}_{(o, y) \sim \mathcal{D}} \, \mathbb{E}_{T \sim \text{aug}} \, L(g(T(o)), y)
```

| Symbol | Meaning |
|---|---|
| $`T`$ | An augmentation |
| $`g`$ | The supervised model |
| $`L`$ | The loss |

- The labels do not change under $`T`$.
- Augmentation regularizes a *supervised* model.

**Domain randomization.** DR randomizes the *MDP*.

- The resulting trajectories and rewards change with $`e`$.
- DR regularizes a *policy* against dynamics/observation shift.

**Example.** You can combine both. ABS augments depth images for the ray predictor. ABS randomizes dynamics for the policy.

### 3.5 Learning to adapt and adaptive control

**Source.** Slide 30. [reconstructed]

> **Plain words.** The policy takes the world parameter as an input. The real robot cannot read this parameter. So the robot infers it from its recent history.

**Rule.**

```math
\theta^* = \arg\max_\theta \; \mathbb{E}_{e \sim p(e)} \, \mathbb{E}_\tau \left[ \sum_t \gamma^t r_t \right] \quad \text{with } a_t = \pi_\theta(x_t, e)
```

The robot cannot observe $`e`$ at deployment. So infer it (or a sufficient statistic) from what is observable. That is a history:

```math
H_t = (o_{t-N}, a_{t-N}, \dots, o_{t-1}, a_{t-1})
```

**Identifiability assumption.** The parameter $`e`$ (or its effect on the dynamics) is recoverable from $`H_t`$.

#### Algorithm of the privileged teacher and the student

**Source.** Slides 30, 34. [reconstructed pseudo-code]

> **Plain words.** First train a teacher that knows the world. Then train a student that sees only the robot history. The student learns to copy the teacher.

**Steps.**

1. Phase 1 (sim, RL):
   1. Sample $`e \sim p(e)`$.
   2. Roll out.
   3. Update the teacher $`\pi_T(o_t, e_t)`$ with PPO until it converges.
2. Phase 2 (sim, IL, Dataset Aggregation (DAgger) style):
   1. Initialize the student $`\pi_S(o_t, H_t; \phi)`$. It has a TCN encoder over $`H_t`$. The action head is a copy of the teacher's head.
   2. Repeat the following steps:
      1. Sample $`e \sim p(e)`$.
      2. Roll out with the *student* (or a mixture with the teacher).
      3. Record $`(o_t, H_t, e_t)`$.
      4. Label with the teacher action $`\bar{a}_t = \pi_T(o_t, e_t)`$ and the teacher latent $`\bar{l}_t = \text{enc}_T(e_t)`$.
      5. Update $`\phi`$ to minimize $`\lVert \pi_S(o_t, H_t) - \bar{a}_t \rVert^2 \left( + \lVert l_t - \bar{l}_t \rVert^2 \right)`$.
3. Phase 3 (real): run $`\pi_S`$ on proprioception only.

**Why it matters.**

- **Why DAgger-style rollouts.** If the student only sees teacher-generated states, covariate shift appears the moment its actions differ. This is exactly the hw3 Exercise 2 lesson.
- Lee et al. explicitly use a DAgger-like data aggregation. [from memory of the paper, verify before quoting]
- **Why RL trains the teacher.** There is no human expert for blind locomotion. In Learning by Cheating, IL from human driving trains the teacher itself.

#### RMA phases as equations

**Source.** Slide 35. [reconstructed]

> **Plain words.** The student guesses a short code for the world from the last 50 steps. A fixed policy reads the code.

**Phase 1.** The extrinsics latent $`z_t`$ comes from the environment factors. The base policy acts on it. Train $`\mu`$ and $`\pi`$ jointly with PPO under DR.

```math
z_t = \mu(e_t), \qquad a_t = \pi(x_t, a_{t-1}, z_t)
```

**Phase 2.** The adaptation module $`\phi`$ estimates the latent from the history. The slide shows $`t-51 \dots t-1`$.

```math
\hat{z}_t = \phi(x_{t-k:t-1}, a_{t-k:t-1}), \qquad k = 50
```

The loss is a regression to $`z_t`$. The rollouts use $`(\pi, \hat{z}_t)`$. The base policy $`\pi`$ stays frozen.

```math
\min_\phi \; \mathbb{E}\left[ \lVert \hat{z}_t - z_t \rVert^2 \right]
```

**Deploy.**

```math
a_t = \pi(x_t, a_{t-1}, \hat{z}_t)
```

**Why regress the latent.**

- The supervised targets are low-dimensional and smooth.
- Nobody retrains the base policy, so nothing drifts.
- In the original paper, $`z`$ is 8-dimensional. The adaptation module runs at 10 Hz. The base policy runs at 100 Hz on a Unitree A1. [from memory of the paper, verify before quoting]

#### ABS student as a perception module

**Source.** Slide 36.

> **Plain words.** The vision part becomes a small module that predicts rays. You can test this module alone.

The student predicts rays from depth images. Training uses (depth, ray) pairs from sim.

```math
\widehat{\text{rays}} = g(\text{depth})
```

The policy consumes rays. So the sim2real burden of vision sits in a small supervised module. You can validate this module separately.

The reach-avoid value network $`V_{\text{RA}}(x)`$ trains from agile-policy rollouts.
It works as a safety shield.
It switches to a recovery policy when the value indicates imminent collision.
[from memory of the paper, verify before quoting]

#### DATT dynamics and the L1 estimate

**Source.** Slide 37.

> **Plain words.** An adaptive controller estimates the unknown disturbance on the quadrotor. The RL policy learns to use this estimate.

**Rule.** The quadrotor rigid-body dynamics:

```math
\begin{aligned}
\dot{p} &= v
\\ m \dot{v} &= m g + R e_3 f_\Sigma + d
\\ \dot{R} &= R S(\omega)
\\ J \dot{\omega} &= J \omega \times \omega + \tau
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`d`$ | Unknown force disturbance |
| $`e_3`$ | The vector $`[0, 0, 1]^\top`$ |
| $`S(\cdot)`$ | The skew-symmetric hat map |

The last line is equivalent to:

```math
J \dot{\omega} = -\omega \times J \omega + \tau
```

**Policy input.** The input is $`(h_t, \text{body-frame tracking error}, \hat{d}_t)`$. Here $`h_t = \phi(R_t^\top p^d_{t:t+H})`$ encodes the upcoming reference.

**The L1 adaptive controller** gives $`\hat{d}_t`$.

**Parts of the L1 controller.** [reconstructed from L1 theory; the slide only shows the block]

1. A state predictor, shown below.
2. An adaptation law that drives the prediction error to zero.
3. A low-pass filter on $`\hat{d}`$.

```math
\dot{\hat{v}} = m^{-1}\left( m g + R e_3 f_\Sigma + \hat{d} \right) - A_s (\hat{v} - v)
```

The student here "predicts unknown dynamics". It means that $`\hat{d}`$ is an online estimate of the non-parametric residual. The RL policy learns to exploit it.

### 3.6 Hierarchical policy

**Source.** Slides 39, 40.

> **Plain words.** A learned policy gives slow high-level orders. A model-based controller turns them into fast low-level actions.

**Rule.**

```math
u_t = \pi_m\left( x_t, \pi_{\text{RL}}(x_t) \right)
```

| Symbol | Meaning |
|---|---|
| $`\pi_{\text{RL}}`$ | Learned, high-level, low-rate |
| $`\pi_m`$ | Model-based, high-rate |

**CAJun low-level QP.** It runs at each control step. It works over the stance-foot contact forces $`f = [f_1, \dots, f_4]`$.

```math
\begin{aligned}
\min_f \;& \lVert \ddot{q} - \ddot{q}^{\text{ref}} \rVert_U + \lVert f \rVert_V
\\ \text{s.t. } & \ddot{q} = A f + g \quad \text{(centroidal dynamics, linear in } f \text{)}
\\ & f_{i,z} = 0 \quad \text{for swing legs } i
\\ & f_{\min} \le f_{i,z} \le f_{\max}
\\ & -\mu f_{i,z} \le f_{i,x} \le \mu f_{i,z}, \quad -\mu f_{i,z} \le f_{i,y} \le \mu f_{i,z}
\end{aligned}
```

**Terms of the QP and the torques.** [reconstructed; standard centroidal MPC/QP form]

| Symbol | Meaning |
|---|---|
| $`\ddot{q}^{\text{ref}}`$ | A proportional-derivative (PD) style target acceleration on the centroidal state (position, orientation, velocities). It comes from the RL-commanded base velocity. |
| $`A`$ | Stacks the mapping from foot forces to the CoM linear and angular acceleration |
| $`g`$ | Gravity |

- The RL policy sets the reference velocity, the gait frequency and the swing-leg residual $`p_s + p_r`$.
- Joint torques come from $`\tau = J_i^\top f_i`$ for stance legs, and from swing-leg PD tracking.

### 3.7 Real-to-sim (system identification)

**Source.** [beyond deck, but the natural complement]

> **Plain words.** Measure the real robot. Fit the simulator parameters to the measurements. Then randomize around the fitted values.

**Rule.**

```math
\hat{e} = \arg\min_e \sum_t \left\lVert x^{\text{real}}_{t+1} - f(x^{\text{real}}_t, u^{\text{real}}_t, e) \right\rVert^2
```

- Identify $`\hat{e}`$ from real logs.
- Then randomize $`p(e)`$ *around* $`\hat{e}`$, not around nominal computer-aided design (CAD) values.
- This is the "real2sim" half of real-to-sim-to-real.
- It directly shrinks the required DR width. The CAJun slide shows that a wide DR costs performance.

## 4. Claims and numbers worth remembering

> **Plain words.** This section lists the numbers and claims that you should know by heart.

#### Simulation throughput and cost

| Quantity | Value | Source |
|---|---|---|
| Interactions of model-free RL on a manipulation task | Can need more than 10,000,000 robot interactions | Slide 15 |
| *Learning to Fly in Seconds*: throughput | 1.284e9 sim steps/s on a T2000 laptop GPU | Slide 17 |
| *Learning to Fly in Seconds*: workload | 8192 parallel envs x 1e6 steps in 6380 ms | Slide 17 |
| *Learning to Fly in Seconds*: simulated flight | At 100 Hz, about 5 months of flight per wall-clock second | Slide 17 |
| *Learning to Fly in Seconds*: speed-up | 6420x faster than Flightmare (2e5 steps/s) | Slide 17 |
| *Learning to Fly in Seconds*: training time | A quadrotor policy trains in 18 s on an M1 MacBook Pro | Slide 17 |
| Isaac Gym | "thousands of environments" in parallel, end-to-end on GPU | Slide 9 |
| MuJoCo | 11 Gym tasks. MJX gives GPU/TPU via XLA. | Slide 10 |

#### Advantages of simulated data and free labels

The four advantages of simulated data:

1. Cheap, fast and scalable.
2. Safe.
3. Labeled (oracle).
4. No wear and tear.

The free labels that the lecture lists:

- segmentation
- depth
- optical flow
- surface normals
- object coordinates
- contact states and forces
- terrain profile
- friction
- disturbances

#### Two kinds of gap

| Kind | Examples |
|---|---|
| **Parametric** | Mass, inertia, friction, gains, delays |
| **Non-parametric** | Aerodynamics, fluids, tires, soil: effects with no term in the simulator |

#### DR ranges used on real robots

Good anchors when someone asks: "what would you randomize?"

**ABS (Go1).**

| Parameter | Range |
|---|---|
| Friction | $`U(0.4, 1.1)`$ |
| Added base mass | Plus or minus 1.5 kg |
| Joint position bias | Plus or minus 0.08 rad |
| Joint position noise | Plus or minus 0.01 rad |
| Joint velocity noise | Plus or minus 1.5 rad/s |
| Angular velocity noise | Plus or minus 0.2 rad/s |
| Projected-gravity noise | Plus or minus 0.05 |
| Log-ray noise | Plus or minus 0.2 |
| ERFI-50 | 0.78 N m x difficulty |
| Episode length | 7 to 9 s |
| Goals | 1.5 to 7.5 m ahead, plus or minus 2 m lateral |

**H2O (H1 humanoid).**

| Parameter | Range |
|---|---|
| Friction | $`U(0.2, 1.1)`$ |
| CoM offset | Plus or minus 0.1 m |
| Link mass | 0.7 to 1.3x |
| P and D gains | 0.75 to 1.25x |
| Torque RFI | 0.1 x torque limit |
| **Control delay** | **20 to 60 ms** |
| Pushes | Every 5 s at 0.5 m/s |
| Terrain | Flat, rough, low obstacles |

**Pattern.**

- Friction spans about 2 to 5x.
- Masses vary by plus or minus 30%.
- Gains vary by plus or minus 25%.
- Delays are tens of ms.
- Sensor noise is at the level of the real sensor's spec.

#### Numbers for learning to adapt

- The teacher sees "almost everything available in sim". The student sees the proprioceptive history only.
- The history has one sample every **0.02 s**.
- The teacher trains with **PPO**. The student trains by **IL** (Lecture 6 of 16-831; DAgger in hw3 of the ETH course).
- RMA: a history of **50** $`(x, a)`$ pairs gives the latent $`\hat{z}`$. The base policy stays frozen.
- A student can learn in three places:
  - action space (Lee et al.)
  - latent space (RMA)
  - rays or disturbance (ABS, DATT)

#### Numbers for the hierarchy

- CAJun: RL outputs the base velocity, the gait frequency and the swing residual. The QP-MPC outputs the GRFs.
- CAJun needs **20 min training** and **little DR**.
- CAJun pronks about **5.0 m**, independent of payload up to +4 kg. The E2E policy pronks about 4.2 m and drops to about 3.9 m.
- Rationale in one sentence (slide 39): the low-level dynamics differ most between sim and real. So do not let RL own them.

#### Control-theory mapping

| Method | Control-theory term |
|---|---|
| DR | Robust control |
| Learning to adapt | Adaptive control |
| Both | Robust adaptive control |
| Hierarchy | Abstraction |

## 5. Interview questions derivable from this lecture

> **Plain words.** Each block below holds one interview question with a strong answer.

#### Q1. Why simulate, and what does it cost

**Question.** Why do we bother with simulation for robot learning, and what does it cost us?

**Short answer.** Simulation is cheap, safe, labeled and fast. The cost is the reality gap.

**Answer.** The lecture gives four benefits: cheap/fast/scalable, safe, labeled, and no hardware wear.

- **Scale.** The argument is quantitative.
  - Model-free RL on a rope task needs more than 10M interactions.
  - A GPU simulator such as the *Learning to Fly in Seconds* one reaches 1.28e9 steps/s. That is five months of simulated flight per second.
  - Isaac Gym and MJX run thousands of environments in parallel.
- **Free labels.** They matter as much as speed for a data pipeline.
  - Segmentation, depth, normals, contact forces, friction and terrain are all free in sim.
  - In a real lab, each of those is an expensive or impossible annotation.
- **Cost: the reality gap.**
  - Parametric: wrong mass, friction, gains, delay.
  - Non-parametric: missing physics such as aerodynamics, fluids, cable drag, compliance.
- Everything downstream of sim inherits that gap, from evaluation numbers to deployed behavior.
- So a pipeline that uses sim must also budget for gap measurement and gap reduction.

#### Q2. Parametric and non-parametric mismatch, and the mitigation

**Question.** Define parametric vs non-parametric sim2real mismatch and explain why the distinction changes your mitigation strategy.

**Short answer.** A parametric gap has the right model with wrong values. A non-parametric gap has a missing term. No value of the parameter can fix a missing term.

**Answer.**

- **Parametric.** The model $`x_{t+1} = f(x_t, u_t, e)`$ has the right $`f`$, but $`e_{\text{sim}} \ne e_{\text{real}}`$. Examples: mass/inertia, friction, motor gains, latency.
  - Mitigation 1: system identification (sys-ID) of $`e`$ from real logs (real2sim).
  - Mitigation 2: DR over $`p(e)`$.
  - Mitigation 3: online adaptation to $`e`$.
- **Non-parametric.** The model $`f_{\text{sim}}`$ lacks a term entirely: $`f_{\text{real}} = f_{\text{sim}} + d`$. Examples: aerodynamic wind effects (Neural-Fly), fluid loads, soil/tire interaction.
  - DR over $`e`$ cannot fix this, because no value of $`e`$ reproduces $`d`$.
  - You need one of four things:
    - a richer simulator
    - a learned residual model
    - an online disturbance estimator (DATT's L1 estimate of $`d`$)
    - a hierarchical design, in which the model-based low level absorbs the residual through feedback

**Example.** In a precision-assembly context:

- The parametric list is part compliance, friction, gripper backlash and controller latency.
- The non-parametric list is cable drag, part-to-part surface variation and force/torque (F/T) sensor drift.
- So I would sys-ID the first group. I would design feedback and adaptation for the second.

#### Q3. Domain randomization as an optimization problem

**Question.** Write down domain randomization as an optimization problem. Say precisely why the lecture calls it "an approximation of robust control".

**Short answer.** DR optimizes the average return over sampled worlds. Robust control asks for the worst case. So DR is an approximation.

**Answer.** The optimization problem uses a single policy $`\pi_\theta(x)`$ that never observes $`e`$:

```math
\theta^* = \arg\max_\theta \; \mathbb{E}_{e \sim p(e)} \, \mathbb{E}_\tau \left[ \sum_t \gamma^t r_t \right]
```

- Robust control asks for a guarantee for every $`e`$ in a set. That is the worst case: $`\max_\theta \min_e J`$.
- DR optimizes the expected return under a sampling distribution. So it is an average-case surrogate. That is the "approximation".

The consequences:

1. **Coverage.** $`p(e)`$ must contain $`e_{\text{real}}`$. Otherwise there is no reason to expect transfer.
2. **Conservatism.** Widening $`p(e)`$ trades peak performance for robustness. CAJun lists "little DR" as an advantage precisely for that reason.
3. **Worst-case variants.** Adversarial or curriculum DR exist if you need tail guarantees.

The cure for the conservatism is [Q6](#q6-the-learning-to-adapt-pipeline-and-imitation-learning): give the policy a way to infer $`e`$.

#### Q4. Domain randomization vs data augmentation in practice

**Question.** Domain randomization vs data augmentation: what is the difference, and can you use both?

**Short answer.** Augmentation edits the samples of a fixed dataset. DR edits the world that generates the data. You can use both.

**Answer.**

| Aspect | Data augmentation | Domain randomization |
|---|---|---|
| What it changes | The samples in a *fixed supervised dataset*: $`(o, y) \to (T(o), y)`$ | The *generating process*: the dynamics, sensors, delays and scene of the MDP |
| Example or effect | Flips, erasing, blur, noise on depth images in ABS | The trajectories, rewards and optimal actions themselves change with $`e`$ |
| What it regularizes | The classifier or regressor | A *policy*, against distribution shift in closed loop |

- They compose. ABS trains its ray-prediction network with augmented depth images. ABS trains the locomotion policy with dynamics DR.
- For a vision-language-action (VLA) or IL pipeline, the same split applies.
  - Use image augmentation on the recorded dataset.
  - Use DR (or procedural scene generation) when you generate synthetic episodes.

#### Q5. DR configuration for an RL insertion policy

**Question.** Your task: design the DR configuration for an RL insertion policy.
The robot is a 7-DoF (degrees of freedom) arm with a wrist F/T sensor.
You train the policy in Isaac Sim or MuJoCo. What would you randomize and roughly how much?

**Short answer.** Start from the published ABS and H2O tables. Tighten them around identified values. Then check the result on held-out worlds and on a small real batch.

**Answer.** I would anchor on published tables and then tighten around identified values.

**Dynamics.**

- Friction coefficient across about 2 to 3x (ABS 0.4 to 1.1, H2O 0.2 to 1.1).
- Link and payload mass, plus or minus 30% (H2O 0.7 to 1.3x).
- P/D or impedance gains, plus or minus 25%.
- Joint position bias, plus or minus 0.05 to 0.08 rad.
- Control and observation delay, 20 to 60 ms (H2O).
- External random force injection on joints (ERFI).

**Observation.**

- Joint position noise, about 0.01 rad.
- Velocity noise, about 1 rad/s.
- F/T sensor noise and bias at the datasheet level, plus a slow drift term.
- Camera extrinsics jitter.
- Lighting and texture randomization, if vision is in the loop.

**Task and scene.** Part pose and orientation offsets, hole chamfer/clearance, part CAD tolerance.

**Episode.** Initial pose, goal pose, episode length.

**The systems point.**

- The width of each range is a data-generation decision.
- It shows up as a failed transfer (too narrow). Or it shows up as a timid policy with a lower success rate and a longer cycle time (too wide).
- So I would run real2sim identification first.
- Then I would evaluate on a held-out $`e`$ distribution plus a small real batch, not on the training ranges.

#### Q6. The learning to adapt pipeline and imitation learning

**Question.** Explain the "learning to adapt" pipeline and why its second stage is an imitation learning problem.

**Short answer.** The second stage has an expert, the teacher, and an imitator, the student. That is imitation learning.

**Answer.** An adaptive policy $`\pi(x, e)`$ can outperform a robust $`\pi(x)`$, because it can commit to the current $`e`$. But the real robot cannot observe $`e`$. So the pipeline has three stages:

1. In sim, train a teacher $`\pi_T(o_t, e_t)`$ with privileged info (contacts, friction, terrain, disturbances). Use RL (PPO in Lee et al.).
2. In sim, train a student $`\pi_S(o_t, H_t)`$ that only sees what the real robot sees. The input is the proprioceptive history through a TCN. The student learns to reproduce the teacher.
3. Deploy the student.

Why stage 2 is IL, and why it needs DAgger:

- Stage 2 has an expert (the teacher) and an imitator (the student). So it is IL.
- The student's own actions drift from the teacher's. So you must collect the states under the student's distribution and label them with the teacher. That is DAgger.
- This is exactly the hw3 loop "observe failure -> DAgger -> recompute actions -> retrain".
- The difference: the expert is a network instead of a human. So the labeling is free and unlimited.

#### Q7. RMA vs the teacher-student scheme

**Question.** What does RMA change relative to the teacher-student scheme, and why regress in latent space instead of action space?

**Short answer.** RMA keeps one base policy. It only replaces the source of the latent code. The regression target is small and smooth.

**Answer.** RMA keeps a single base policy $`\pi(x_t, a_{t-1}, z_t)`$ and changes only the way that the system obtains $`z_t`$.

- In training, the privileged encoder $`\mu(e_t)`$ gives $`z_t`$.
- At deployment, an adaptation module $`\phi`$ gives it. Its input is the history of 50 $`(x, a)`$ pairs.
- Training is mean squared error (MSE) regression $`\hat{z} \to z`$ with the base policy frozen.

Benefits:

- The supervised target is low-dimensional and smooth. So the regression is easy and stable.
- The base policy never changes. So there is no risk that the student degrades the control quality.
- The adaptation module can run at a lower rate than the policy.

Limitations:

- **Identifiability.** If two different $`e`$ produce the same proprioceptive history, $`z`$ is ambiguous.
- **Reaction speed.** The history window bounds how fast the estimate can react to a sudden change. Example: a payload dropped mid-task.

ABS and DATT are the same idea with different intermediate targets:

- In ABS, the student predicts rays.
- In DATT, the estimator predicts the disturbance $`d`$.

#### Q8. Choosing DR, adaptation or both

**Question.** When would you choose DR, adaptation, or both?

**Short answer.** Use DR alone for small uncertainty. Use adaptation for wide uncertainty that you can identify. Use both for anything deployed on a fleet.

**Answer.**

- **DR alone.** Use it when both conditions hold:
  - The uncertainty is small enough that one conservative policy is acceptable.
  - Latency and compute for adaptation are not available. Example: a fast reflexive loop.
- **Adaptation.** Use it when all these conditions hold:
  - The range of $`e`$ is wide and the performance cost of conservatism is real. Examples: payload changes, tool changes, part-to-part friction.
  - The parameter $`e`$ is identifiable from available signals. For manipulation, a wrist F/T sensor is the ideal source for that history.
- **Both** ("robust adaptive control" in the slide). This is the default for anything deployed on a fleet.
  - DR covers what adaptation cannot identify.
  - Adaptation recovers performance inside the DR set.
- The decision couples with the data pipeline.
  Adaptation needs the sim to log the privileged $`e`$ alongside every trajectory.
  So the dataset schema must carry it from day one.

#### Q9. Learning by Cheating and the privileged agent

**Question.** Learning by Cheating: what is the privileged agent and how does the idea generalize to manipulation?

**Short answer.** The privileged agent sees the true state. The student imitates it from sensor data. In manipulation, a privileged teacher in sim can supervise a student.

**Answer.**

- **In CARLA.** The privileged agent sees the ground-truth map, the traffic lights, and the poses and velocities of other vehicles.
  It imitates the human expert.
  The sensorimotor agent then imitates the privileged agent from camera images.
- **Why two stages.** They make each IL problem easier.
  - The first stage removes perception.
  - The second stage has an unlimited, queryable expert. No human is in the loop, so DAgger is free.
- **In manipulation.** The privileged state is object pose, contact state, in-hand slip and part clearance.
  - A privileged teacher trained in sim can supervise a vision-based or F/T-based student.
  - The same teacher can label synthetic data for a VLA at zero human cost.

**Limit.** The failure mode is teacher-student information asymmetry.
If the teacher relies on information that the student cannot infer, the student learns an averaged, hesitant behavior.
So choose the privileged set with the student's observability in mind.

#### Q10. Why hierarchical policies transfer better

**Question.** Why do hierarchical (learned high-level + model-based low-level) policies transfer better, and what did CAJun show?

**Short answer.** The low level is where sim and real differ most. A model-based low level with feedback absorbs that mismatch.

**Answer.** Slide 39 gives the reasoning.

- The low-level dynamics are where sim and real differ most (contact, actuator dynamics, latency).
- So an RL policy that emits torques ends up overfitting to the sim version of those dynamics.
- Suppose RL instead emits a low-rate abstraction: the desired base velocity, the gait frequency and the swing-leg residual.
- Suppose also that a QP-based MPC computes the ground reaction forces at high rate from a centroidal model.
- Then the feedback in the MPC absorbs most of the mismatch.

**Numbers.** CAJun's evidence:

- 20 min of training.
- Little DR.
- About 5 m pronking distance. It stays flat with a +4 kg payload.
- An end-to-end policy reaches about 4.2 m. It degrades to about 3.9 m.

**Limit.** The price: you need a decent model and solver at the low level. The abstraction limits what the learner can invent.

#### Q11. Learning vs MPC for precision assembly at Agile Robots

**Question.** For precision assembly at Agile Robots (force-moment sensing plus image processing), where would you put learning versus MPC/impedance control?

**Short answer.** Keep the innermost loop model-based. Put learning above it.

**Answer.** I would keep the innermost loop model-based.

- Use a Cartesian impedance or admittance controller (or a short-horizon MPC).
- Close it on the force-moment sensor at kHz rate, with well-identified stiffness and damping.
- This is exactly the CAJun pattern, where the low level "absorbs" the sim2real gap.

Learning goes above it in one of three places:

1. **A high-level policy.** It outputs target pose/wrench trajectories or impedance-gain schedules at 10 to 50 Hz. This is the $`\pi_{\text{RL}} \to \pi_m`$ structure.
2. **An adaptation module.** It estimates part-specific and tool-specific parameters from the F/T history (RMA-style $`\hat{z}`$). It feeds the low level.
3. **Perception.** DR and procedural rendering in Isaac Sim give free labels for pose estimation.

**Why it matters.**

- This layering makes the deployment path safer. The low-level controller enforces force limits, regardless of what the network outputs.
- You can validate each learned block in isolation. The rays, latents and poses are checkable quantities.
- I would treat end-to-end torque policies for assembly as a research bet, not as the production baseline.

(Which controllers Agile Robots actually runs internally is unverified; the argument is from the lecture's evidence.)

#### Q12. Architecture lessons from Learning to Fly in Seconds

**Question.** What do the *Learning to Fly in Seconds* numbers imply for how you architect a data-generation pipeline?

**Short answer.** For low-dimensional dynamics, throughput is no longer the bottleneck. Fidelity and diversity are.

**Answer.** 1.284e9 steps/s from 8192 environments on a laptop GPU means that throughput is no longer the bottleneck for low-dimensional dynamics. Fidelity and diversity are. So:

1. **Separate two simulators.**
   - Use the fast dynamics-only simulator (MJX / Isaac Gym, thousands of envs, no rendering) for RL and DR sweeps.
   - Use the slower rendered simulator (Isaac Sim with ray tracing) to produce vision data and labels.
2. **Budget the engineering effort toward the gap.** Gap work means real2sim identification, contact modeling and sensor models. Do not budget the effort toward more steps.
3. **Use the speed for evaluation.** Treat the "5 months of flight per second" figure as an argument for cheap large-scale evaluation.
   - You can sweep the whole $`p(e)`$ for every checkpoint.
   - This turns evaluation from a sample into a census.
4. **Watch the human loop.** The 18 s training time is a reminder.
   The human loop dominates the wall clock of a sim-based pipeline: defining tasks, tuning rewards, validating on hardware.
   Tooling investment pays off there.

#### Q13. Choosing a simulator: MuJoCo vs Isaac Sim

**Question.** How do you choose a simulator? Compare MuJoCo and Isaac Sim for this role.

**Short answer.** Use the taxonomy axes. For the job, run both and share one scene definition.

**Answer.** Use the taxonomy axes:

- physics engine (contact quality, soft bodies, fluids)
- rendering (rasterization vs ray tracing for photoreal synthetic data)
- sensor models (RGBD, F/T, IMU, tactile, Lidar)
- GPU parallelism
- licensing/openness
- ecosystem (ROS, URDF/USD import, existing tasks)

URDF means Unified Robot Description Format. USD means Universal Scene Description.

**MuJoCo.**

- Open source, with excellent contact-rich rigid-body dynamics.
- MJX for GPU/TPU.
- Rasterized rendering only. Lightweight.
- Ideal for RL, sys-ID, DR sweeps and continuous integration (CI) style evaluation. The ETH homework uses it for the SO-100/SO-101 arm.

**Isaac Sim.**

- PhysX 5, ray tracing, and a rich sensor set including force/effort and proximity.
- USD scene tooling.
- Ideal for procedural scene generation and free labels for vision.
- Closed source and heavier.

**For the job.** I would run both.

- MuJoCo/MJX is the fast dynamics engine for policy training and evaluation.
- Isaac Sim produces synthetic perception data and digital-twin visualization.
- One shared scene/asset definition keeps the two from drifting apart.

#### Q14. Ground-truth signals from simulation

**Question.** Which ground-truth signals would you log from simulation and how do they feed data valuation and evaluation?

**Short answer.** Log every privileged signal. Use it as targets, coverage metrics, evaluation strata and curricula.

**Answer.** Log everything that the lecture lists as privileged:

- segmentation
- depth
- optical flow
- normals
- object coordinates
- contact states and forces
- friction
- terrain/scene parameters
- disturbances
- the sampled $`e`$

The uses:

1. **Supervision targets** for students: rays, latents, poses.
2. **Coverage metrics.** Look at the joint distribution of $`e`$, contact events and scene parameters.
   It tells you which regions of the task space your dataset covers.
   This is the "coverage/diversity" axis of data valuation.
3. **Evaluation stratification.** Report the success rate as a function of friction, clearance and delay, instead of a single number.
4. **Curricula.** Lee et al.'s automatic terrain curriculum is a data-selection policy. It keeps sampling near the frontier of what the policy can do. That is active learning by another name.

**Why it matters.** The pipeline consequence: privileged fields must be first-class columns in the dataset schema, not a side file.

#### Q15. Quantifying the sim2real gap

**Question.** How would you quantify the sim2real gap before deploying?

**Short answer.** Measure it on three layers: dynamics, policy and signals.

**Answer.** Three layers:

- **Dynamics level.**
  - Replay real $`(x, u)`$ logs through the simulator.
  - Measure the one-step and multi-step prediction error.
  - Fit $`\hat{e}`$ by least squares and inspect the residual. A large structured residual signals a non-parametric gap.
- **Policy level.**
  - Measure the policy's sensitivity to $`e`$ inside the DR set (success vs each parameter).
  - Measure its behavior on the real robot under a fixed protocol.
  - Compute the sim-vs-real correlation of success rates across a set of task variants.
  - If the ranking of the variants agrees, sim is a usable proxy for evaluation, even when the absolute numbers differ.
- **Signal level.** Compare sensor statistics between sim and real: F/T noise spectra, depth image noise.

The lecture's implicit metric is the width of DR needed to transfer. The narrower the $`p(e)`$ that still transfers, the smaller the gap.

#### Q16. Non-parametric gaps with DATT and Neural-Fly

**Question.** Non-parametric gaps: how do DATT and Neural-Fly handle what the simulator cannot model? How would you port that to a force-controlled arm?

**Short answer.** Both estimate the unmodeled residual online. On an arm, the F/T residual plays that role.

**Answer.** Both accept that you cannot model the residual $`d`$ in $`m \dot{v} = m g + R e_3 f_\Sigma + d`$ offline. Both estimate it online.

- DATT uses an L1 adaptive controller (state predictor, adaptation law, low-pass filter) to produce $`\hat{d}_t`$.
- The RL policy trains in sim *with* $`\hat{d}_t`$ as an input. So it learns to exploit the estimate.
- Neural-Fly (from the slide's examples) learns a residual aerodynamic model with online-adapted linear coefficients.

**Example.** On an arm with a wrist F/T sensor, the analogue is direct.

- The measured wrench minus the model-predicted wrench is the residual.
- Feed either the raw residual history or an adaptive estimate into the policy/impedance loop.
- Train the policy in sim with a randomized residual, so that it has seen non-zero $`\hat{d}_t`$ before.

**Why it matters.** That converts an unmodeled effect into an observed input, rather than an unobserved disturbance.

#### Q17. Why DR alone is not enough for H2O

**Question.** Why is domain randomization alone insufficient for H2O-style humanoid teleoperation, and what else did they randomize?

**Short answer.** Dynamics DR covers parameters. A humanoid also faces contact events, so H2O adds perturbations and terrain.

**Answer.**

- Dynamics DR covers parametric uncertainty. It randomizes friction, CoM, link mass, gains, torque noise and a 20 to 60 ms delay.
- But a teleoperated humanoid also faces external contacts that are not part of the nominal task: pushes, handovers, kicks.
- H2O therefore adds external perturbations (a push every 5 s at 0.5 m/s) and randomized terrain (flat, rough, low obstacles).
- The result is a policy that keeps balance under kicks, during both stable and dynamic motions.

**Why it matters.** The lesson for any pipeline: the randomization set must include *events*. Parameters alone are not enough.
The evaluation protocol must include those same events.
Otherwise the robustness that you measure in sim is not the robustness that you get.

#### Q18. The Human2Humanoid pipeline

**Question.** Sketch the Human2Humanoid pipeline and say why it matters for a robot-data pipeline built on human data.

**Short answer.** Human motion becomes robot goals in sim. A policy with heavy DR then tracks the motion on the real robot.

**Answer.** The pipeline:

```mermaid
flowchart LR
    A["Human motion data"] --> B["Retarget onto the humanoid kinematics"]
    B --> C["Filter to what the robot can physically execute"]
    C --> D["Goals for an RL policy trained in sim with heavy DR"]
    E["At deployment: camera plus pose estimator give the human motion in real time"] --> F["The policy tracks the motion on the H1"]
    D --> F
```

Details beyond the slides are from memory of the paper; verify.

**Why it matters.**

- It is a worked example of turning cheap human data (video, mocap) into robot behavior. It needs no robot-collected demonstrations. Sim is the bridge.
- It has the same shape as "egocentric human video -> retargeting -> simulated rollouts -> VLA training data".
- A pipeline must own two things that make it work:
  - the retargeting/feasibility filter (bad targets poison training)
  - the sim2real layer (DR + perturbations) that makes the tracked motions survive contact

#### Q19. A data-generation decision that changes evaluation

**Question.** Give a concrete example of a decision at the data-generation stage silently changing your evaluation results.

**Short answer.** The DR range choice. If training and evaluation share one range, a wider range makes the evaluation harder. Then the sim score can fall while the real result improves.

**Answer.** The example is the DR range choice.

- Suppose training and evaluation both sample $`e`$ from the same $`p(e)`$. Then a wider range makes the *evaluation* task harder.
- So a policy trained with wider DR can show a lower sim success rate while being strictly better on hardware.
- Conversely, tuning the range to make the eval numbers look good produces an optimistic, non-transferable policy.

**Steps.** The fixes:

1. Freeze a held-out evaluation $`p_{\text{eval}}(e)`$ and a set of perturbation events. They do not change when the training DR changes.
2. Report stratified success vs each parameter.
3. Keep a small real-hardware evaluation as the ground truth for the sim-real correlation.

The same logic applies to observation noise, delays and procedural-scene generators. Whoever owns generation must also own the eval-set definition. Otherwise the two drift.

#### Q20. Student learning outside the action space

**Question.** "Student learning does not have to happen in the action space". What are the three variants in the lecture? What is the engineering benefit?

**Short answer.** The student predicts a checkable intermediate quantity. Each intermediate has its own ground truth in sim.

**Answer.** The three variants:

1. **RMA.** The student regresses a latent $`z`$ that summarizes $`e`$.
2. **ABS.** The student predicts ray distances from depth, a perception intermediate.
3. **DATT.** An adaptive estimator predicts the disturbance $`d`$.

**Why it matters.** The benefit is modularity.

- Each intermediate is a checkable quantity with its own ground truth in sim.
- So you can unit-test, monitor and retrain it independently of the policy.
- You can swap sensors. A new depth camera only retrains the ray predictor.
- It also lowers the IL burden. Regressing a small vector is far easier than reproducing a full closed-loop behavior.

**Limit.** The intermediate must be sufficient for control. An information bottleneck chosen badly caps performance.

#### Q21. The automatic terrain curriculum

**Question.** What is the automatic terrain curriculum in Lee et al. and how does it relate to data valuation?

**Short answer.** The curriculum keeps sampling terrains near the edge of what the policy can do. The value of a sample is high when it is informative.

**Answer.** The terrains have parameters. Hills have roughness, frequency and amplitude. Steps and stairs have width and height.

1. Initialize a set of particles over the terrain parameters.
2. Propagate the particles by random walk.
3. Re-weight the particles by how the current policy performs on them.

So training keeps sampling terrains near the policy's capability frontier. They are neither trivially easy nor impossible.

**Why it matters.**

- This is a data-valuation rule embedded in generation. The value of a synthetic sample is high when it is informative for the current model.
- For a manipulation pipeline, the same mechanism applies to part clearance, pose offsets and friction.
- It tells you what *not* to generate: the regions that the policy already solves. That is the "discard" side of data curation.

#### Q22. Ranking the gap-reduction methods by fidelity demand

**Question.** Rank the three gap-reduction methods by how much simulator fidelity they demand.

**Short answer.** Hierarchy demands the least for the low level, DR a moderate amount, and learning to adapt the most.

**Answer.**

| Rank by demand | Method | What it demands from the simulator |
|---|---|---|
| Least | Hierarchy | The least for the low level. The model-based controller runs on the real robot's own model and feedback. But it demands a good model. |
| Middle | DR | Moderate fidelity, plus a correct guess at the uncertainty set. |
| Most | Learning to adapt | The simulator must expose the privileged $`e`$. It must reproduce the effect of $`e`$ on observable signals faithfully enough that the student's inference transfers. |

In practice, the ordering of investment is:

1. Identify what you can (real2sim).
2. Randomize what you cannot identify.
3. Adapt to what is identifiable online.
4. Abstract away what the simulator gets structurally wrong.

## 6. How this connects to the Agile Robots role

> **Plain words.** This section links the lecture to the work in the Agile Robots role.

**Company facts.** This section uses only the facts of the brief:

- Agile Robots SE, Munich.
- Production site in Kaufbeuren.
- 2300+ employees.
- Mission: "bridge AI and robotics with force-moment sensing and image processing for intelligent precision assembly".

**Limit.** Anything about their internal simulators, controllers or data stack is **unverified**. This section phrases it as a proposal, not as a description.

#### Topic 1. Data generation

**Source.** Job bullet: "synthetic and simulation-based data generation, real-to-sim-to-real, procedural task and scene generation".

- The lecture's four advantages of sim data are the business case for a generation pipeline.
- The "free labels" slide is the list of what the pipeline should emit:
  - segmentation
  - depth
  - normals
  - object coordinates
  - contact forces
  - $`e`$
- Real-to-sim-to-real maps onto [section 3.7](#37-real-to-sim-system-identification) plus DR:
  1. Identify $`\hat{e}`$ from real F/T and joint logs.
  2. Randomize $`p(e)`$ around it. Anchor the ranges on the ABS and H2O tables.
  3. Generate.
  4. Close the loop on hardware.
- Procedural task/scene generation is the manipulation analogue of the terrain curriculum.
  - Parameterize parts, clearances, poses and lighting.
  - Sample near the policy's frontier.
  - Log the parameters. Then you can stratify the evaluation.
- Simulator choice: MuJoCo/MJX or Isaac Gym for fast dynamics and RL. Isaac Sim for ray-traced perception data. The job's "beneficial" list names both.

#### Topic 2. MPC vs learned policies for precision assembly

- The lecture's strongest empirical statement is CAJun. RL on top of a model-based low level beats end-to-end RL on robustness, data efficiency (20 min) and DR needs.
- For an assembly cell with force-moment sensing, the analogous split has three parts:
  - An impedance/MPC loop, closed on the F/T sensor at high rate.
  - A learned policy (IL/VLA or RL). It emits pose/wrench targets, gain schedules or skill selection at low rate.
  - An adaptation module. It estimates part and tool parameters from the F/T history.
- This split also defines the deployment path that the job asks to "own".
  - The low level is a safety envelope (force limits, workspace limits).
  - Each learned block has a checkable intermediate ([Q20](#q20-student-learning-outside-the-action-space)).
  - Sim evaluation of the high-level policy is meaningful, because the low level is the same in sim and real.

#### Topic 3. Model evaluation in sim and on hardware

- Freeze a held-out $`p_{\text{eval}}(e)`$ and the perturbation events independently of the training DR ([Q19](#q19-a-data-generation-decision-that-changes-evaluation)).
- Report stratified success-vs-parameter.
- Use the sim-real ranking correlation as the metric that tells you whether you can trust sim as a proxy ([Q15](#q15-quantifying-the-sim2real-gap)).
- GPU-scale simulation makes evaluation a census over $`p(e)`$ for every checkpoint, rather than a sample.

#### Topic 4. Data valuation and curation

- DR width, curriculum sampling and privileged-label logging are the generation-side levers. They determine coverage, redundancy and task relevance.
- The terrain curriculum is a concrete "keep/generate/discard" rule.
- Adaptation-based methods need $`e`$ stored for each trajectory. So the schema decision is a valuation decision.

#### Topic 5. Data collection and human data

- H2O shows the chain: human motion, retargeting, sim RL, real teleoperation.
- The same structure supports egocentric/hand-tracking data for VLA training.
  - A feasibility filter and a sim2real layer are the two components.
  - They decide whether human data becomes useful robot data.
- Teacher-student (Learning by Cheating) means that a privileged sim policy can autonomously label unlimited synthetic episodes. This complements teleoperation and scripted policies.

#### Topic 6. Systems-level reasoning talking points

- A DR range is a data-generation decision. It changes the evaluation numbers and the deployment behavior at the same time.
- The sim/real gap is not one number. It is parametric or non-parametric. Each kind has its own owner: sys-ID, residual estimation or hierarchy.
- Throughput is cheap. Fidelity, identifiability of $`e`$ and eval-set discipline are where engineering investment moves model performance.

#### Cross-references inside this repository

| Homework | Directory | What it implements | Link to this lecture |
|---|---|---|---|
| hw2 | [`robot_control_mdps`](../../robot_control_mdps) | Inverse kinematics (IK), proportional-integral-derivative (PID) control and PPO on the SO-100/SO-101 arm in MuJoCo | The model-based low level and the RL high level of [section 3.6](#36-hierarchical-policy) in miniature |
| hw3 | [`imitation_learning`](../../imitation_learning) | Teleop, zarr datasets, DAgger, and obstacle/cube position randomization | The IL stage of the teacher-student pipeline, and a tiny domain-randomization example |
| hw4 | Not named | PPO and Soft Actor-Critic (SAC) | The teacher-training algorithms |

The hw3 randomization is in [`hw3/sim_env.py`](../../imitation_learning/hw3/sim_env.py). It uses Gaussian noise with a standard deviation of 0.006 to 0.01 m.
