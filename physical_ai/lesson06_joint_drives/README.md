# Lesson 06: a joint drive is a spring and a damper

## Overview

A joint drive pushes a joint with two terms. A spring pulls toward a target angle, and a damper toward a target rate.
USD writes both gains per degree. Newton works per radian, so every angular gain changes by a factor of 57.3 on import.
The solver then decides how the spring and the damper act in one step. An explicit step can blow up where an implicit step holds.
This lesson measures all three facts on a wheel of the SimpleRobot of lesson 05.

| Item | Value |
|---|---|
| Sources | Isaac Sim course, [Building a Simple Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/01-building-a-simple-robot.html): section "Adding a Drive Force to the Rear Wheels" |
| | Isaac Sim course, [Importing URDF Assets](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/ingesting-robot-assets-and-simulating-your-robot-in-isaac-sim/01-importing-urdf-assets.html): section "Open the URDF Importer" |
| | Going Further With Robotics, [Reviewing Configuration Data](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/digital-twin-robotics/02-review-configuration-data.html): section "Converting the Parameters" |
| | Going Further With Robotics, [Configuring the H1 Humanoid](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/digital-twin-robotics/03-configuring-the-h1-humanoid.html): section "Printing articulation data" |
| | Going Further With Robotics, [Import UR10e](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/04-import-ur10e-robot-urdf-importer.html): section "Import UR10e" |
| | Newton course, [Controlling a Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/newton-fundamentals/robot-control.html): sections "A Reusable Scene Builder" and "Torque Control With `Control.joint_f`" |
| | Isaac for Healthcare, [Loading Custom Assets in Isaac Sim](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/02-data-loading/02-loading-custom-assets.html): sections "Add the Phantom model", "Drive Joints With the Physics Inspector" |
| | Sim-to-Real SO-101, [Strategy 4: SAGE](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/15-strategy4-sage.html): section "Verify the Robot Configuration" |
| Your file | [`exercise.py`](exercise.py): 7 functions in 3 tasks and one extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the SimpleRobot rig with one drive, Newton runs with four solvers, the robot on the ground, figures |
| Robot | The SimpleRobot of [lesson 05](../lesson05_urdf_to_usd/README.md). A wheel has a moment of inertia of 7.765778 kg m² about its axle (key `wheel_inertia_kg_m2`). |
| Time | About 2 hours |
| After this lesson | You can convert drive gains between USD and SI. You can choose gains for a natural frequency and a damping ratio. You can predict when a drive step blows up. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.
The healthcare page drives each joint by hand in the Physics Inspector. Here a test drives each joint and measures it.

```mermaid
flowchart LR
    U[USD drive: per degree] --> S[Ex 1: drive_si]
    U --> N[Newton importer: per radian]
    G[Ex 2: pd_gains] --> U
    N --> R[rig: one SimpleRobot wheel]
    R --> F[Featherstone: explicit]
    R --> M[MuJoCo C: implicit damper]
    R --> X[XPBD: drive as a constraint]
    F --> C[step_metrics, velocity_step]
    M --> C
    F --> E[Extension: spectral radius]
```

| Term | Meaning in this lesson |
|---|---|
| drive | The USD API `UsdPhysics.DriveAPI` on a joint: a stiffness, a damping, targets and a force limit |
| stiffness | The spring gain $`k_p`$: torque per radian of angle error (USD: per degree) |
| damping | The damper gain $`k_d`$: torque per radian per second of rate error (USD: per degree per second) |
| natural frequency | $`\omega_n`$ in rad/s: how fast the spring swings without damping |
| damping ratio | $`\zeta`$: 0 swings forever, 1 stops without overshoot |
| overshoot | How far the angle passes the target, as a fraction of the step |
| explicit step | A step that computes the drive torque from the old state |
| implicit step | A step that computes a term of the drive torque from the new state |
| spectral radius | The largest absolute eigenvalue of the step matrix. Above 1 the error grows each step. |
| rig | The SimpleRobot with its chassis fixed 1 m above the ground, so that each wheel turns freely in the air |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton`: pxr 26.8, Newton 1.8.0 and MuJoCo 3.17.0 in one interpreter. `check.py` itself runs in `pora`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Background | [Lesson 05](../lesson05_urdf_to_usd/README.md) for the robot, [lesson 04](../lesson04_drop_test/README.md) for the Euler step. A spring-damper and its eigenvalues. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 06
pixi run --frozen -e newton python physical_ai/lesson06_joint_drives/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 19 open tests.
A task ends when that command reports `DONE`.
The second command writes your figures and results to `figures/quick/exercise/`. It leaves out the robot on the ground.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042548, 2026-11-30) or from the test that the text names.

### Ex 1: the unit of a gain

A drive gain is a torque per angle. USD measures the angle in degrees, and Newton and Isaac Lab in radians.
One radian is 57.3 degrees, so the same spring has a number 57.3 times larger per radian.
Targets convert the other way: 50 degrees per second is 0.8727 radians per second.

A gain per radian is the gain per degree times the degrees in one radian:

```math
\textcolor{#c05192}{k_{\mathrm{rad}}} = \textcolor{#c05192}{k_{\mathrm{deg}}} \cdot \textcolor{#7d6cc4}{\frac{180}{\pi}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_{\mathrm{rad}}} &\quad \textcolor{#c05192}{\textbf{gain per radian}\text{: Newton and Isaac Lab}}
\\ \textcolor{#c05192}{k_{\mathrm{deg}}} &\quad \textcolor{#c05192}{\textbf{gain per degree}\text{: the USD drive}}
\\ \textcolor{#7d6cc4}{\frac{180}{\pi}} &\quad \textcolor{#7d6cc4}{\textbf{degrees in one radian}\text{: about 57.3}}
\end{aligned}
```

A linear drive on a prismatic joint needs no conversion: USD and Newton both use metres.

**Analogy.** A price per gram and a price per kilogram. The same cheese has two numbers, and a shop that mixes them up sells it 1000 times too cheap.

**Do.** Fill in `drive_si(prim)` and `usd_gains(stiffness, damping, target_pos, target_vel)`.
Two traps. A prim can carry the drive instance "linear" instead of "angular". An unauthored force limit means no limit.

**Observe.** The drive values of three course pages, as `drive_si` and as Newton's importer read them (key `units`):

![The drive values of the course pages in USD units and per radian](figures/lesson06_units.png)

| Page | USD value | Per radian (Newton) |
|---|---|---|
| Isaac Sim course, rear wheel | damping 10000, target 50 deg/s | 572957.8, target 0.8726646 rad/s |
| Going Further, H1 elbow table | stiffness 0.698132, damping 0.174533, target 29.79 deg (the start position of the table) | 40.000015, 10.000004, 0.5199336 rad |
| Going Further, H1 printout: hip stiffness, knee damping | stiffness 2.61, damping 0.087 | 149.54198, 4.9847326 |

`test_ex1_drive_si_equals_newtons_importer` compares `drive_si` with Newton on random angular and linear drives.

**Teach back.** An Isaac Lab config gives a stiffness of 40. You type 40 into the USD drive of the same joint. Is the joint stiffer or softer, and by which factor?

<details>
<summary>Model answer</summary>

Stiffer. The USD value 40 means 40 per degree, which is 2291.8 per radian: 57.3 times the Isaac Lab spring.

</details>

**Gap check.** The SAGE page gives `default_kp` 100.0 and `default_kd` 2.0 for the SO-101, with no unit.
Compute both per radian, as if they were per degree: $`100 \cdot 180/\pi`$ = 5729.6 and $`2 \cdot 180/\pi`$ = 114.6.
Then reread "Converting the Parameters" of the Going Further page: which column of its table carries the unit?

**Source pitfall.** The H1 page prints a hip stiffness of 149.54197693 and says the values must match Isaac Lab.
The Isaac Lab hip stiffness is 150 (`H1_CFG` in [`unitree.py`](https://github.com/isaac-sim/IsaacLab/blob/release/3.0.0/source/isaaclab_assets/isaaclab_assets/robots/unitree.py)).
A per-degree value of 2.61 gives exactly the printed number. The exact value is 2.6179939 (key `units.isaac_lab_h1_hip_to_usd`).
So the course asset stores the per-degree gain with too few digits, and the spring is 0.31 % too soft.
The printed knee damping lost its digits in the same way. 0.087 per degree gives 4.9847326, not 5.
`test_ex1_source_pitfall_the_h1_printout_holds_truncated_per_degree_gains` reproduces both printed values with Newton.

### Ex 2: a position drive is a spring

A position drive on a joint without other forces makes a spring-damper.
The natural frequency and the damping ratio describe it fully, so you choose the gains from them.

The drive torque, and the gains for a chosen natural frequency and damping ratio:

```math
\tau = \textcolor{#c05192}{k_p}\,(\textcolor{#168874}{q^*} - \textcolor{#3078db}{q}) + \textcolor{#c05192}{k_d}\,(\dot q^* - \dot q), \qquad \textcolor{#c05192}{k_p} = I\,\textcolor{#7d6cc4}{\omega_n}^2, \qquad \textcolor{#c05192}{k_d} = 2\,\textcolor{#7d6cc4}{\zeta}\,\textcolor{#7d6cc4}{\omega_n}\,I
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{stiffness}\text{: the spring}}
\\ \textcolor{#168874}{q^*} &\quad \textcolor{#168874}{\textbf{target angle}\text{: where the spring pulls}}
\\ \textcolor{#3078db}{q} &\quad \textcolor{#3078db}{\textbf{joint angle}\text{: the state}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{damping}\text{: the damper}}
\\ \textcolor{#7d6cc4}{\omega_n} &\quad \textcolor{#7d6cc4}{\textbf{natural frequency}\text{: your choice, in rad/s}}
\\ \textcolor{#7d6cc4}{\zeta} &\quad \textcolor{#7d6cc4}{\textbf{damping ratio}\text{: your choice}}
\end{aligned}
```

A step response shows both numbers. The overshoot gives the damping ratio, and the time between two passes gives the frequency.

```math
\textcolor{#168874}{\mathrm{OS}} = e^{-\pi \textcolor{#7d6cc4}{\zeta}/\sqrt{1-\zeta^2}}, \qquad \textcolor{#168874}{T_d} = \frac{2\pi}{\textcolor{#7d6cc4}{\omega_n}\sqrt{1-\zeta^2}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\mathrm{OS}} &\quad \textcolor{#168874}{\textbf{overshoot}\text{: measured on the step}}
\\ \textcolor{#7d6cc4}{\zeta} &\quad \textcolor{#7d6cc4}{\textbf{damping ratio}\text{: sets the overshoot alone}}
\\ \textcolor{#168874}{T_d} &\quad \textcolor{#168874}{\textbf{damped period}\text{: measured on the step}}
\\ \textcolor{#7d6cc4}{\omega_n} &\quad \textcolor{#7d6cc4}{\textbf{natural frequency}\text{: in rad/s}}
\end{aligned}
```

**Analogy.** A door closer. Its spring pulls the door shut, and its oil damper stops the slam.

**Do.** Fill in `pd_gains(inertia, wn, zeta)` and `step_metrics(t, q, target)`.
The trap: find each pass of the target between two samples by linear interpolation. A sample index alone gives an error of one step.

**Observe.** A step of 30 degrees on the front left wheel, $`\omega_n`$ = 10 rad/s, in three solvers (key `steps`):

![Position steps of a SimpleRobot wheel for three damping ratios](figures/lesson06_steps.png)

| Damping ratio | Solver, step | Overshoot | Closed form | Measured ratio | Measured frequency |
|---|---|---|---|---|---|
| 0.1 | Featherstone, 0.25 ms | 0.72922 | 0.72925 | 0.10001 | 10.0012 rad/s |
| 0.2 | Featherstone, 0.25 ms | 0.52653 | 0.52662 | 0.20005 | 10.0025 rad/s |
| 0.5 | Featherstone, 0.25 ms | 0.16279 | 0.16303 | 0.50031 | 10.0075 rad/s |
| 0.2 | MuJoCo C, 1 ms | 0.52697 | 0.52662 | 0.19980 | 9.9901 rad/s |
| 0.2 | XPBD, 1 ms | 0.24433 | 0.52662 | 0.40928 | 19.967 rad/s |

Featherstone stays within 0.037 degrees of the closed form over the whole step (key `steps.zeta_0p1`).
XPBD reads the same gains, but it solves the drive as a position constraint. The wheel swings at twice the frequency with less than half the overshoot.
So a gain does not fully define a drive: the solver is part of it.

**Teach back.** The Newton course gives the Panda arm stiffnesses from 4500 down to 100 and dampings of a tenth of each. Which number do you still need to know the damping ratio of a joint?

<details>
<summary>Model answer</summary>

The moment of inertia that the joint moves, with the links beyond it. Then $`\zeta = k_d / (2\sqrt{k_p I})`$.

</details>

**Gap check.** For the wheel, compute $`k_p`$ for $`\omega_n`$ = 10 rad/s: $`7.765778 \cdot 100`$ = 776.58 N m per radian.
Then compute the same spring per degree: 13.554. Which of the two numbers do you type into the USD drive?

### Ex 3: a velocity drive is a damper

A velocity drive has no spring. Its damper pulls the joint rate toward a target, so the rate approaches it exponentially.
The time constant is the inertia divided by the damping. A torque limit turns the start into a straight ramp.
One explicit step multiplies the rate error by a factor. That factor must stay between -1 and 1.

The wheel rate under a velocity drive with a torque limit, and the factor of one explicit step:

```math
I\,\dot{\omega} = \min\!\big(\textcolor{#c05192}{k_d}\,(\textcolor{#168874}{\omega^*} - \textcolor{#3078db}{\omega}),\ \textcolor{#7d6cc4}{\tau_{\max}}\big), \qquad \textcolor{#bd601c}{f} = 1 - \frac{h\,\textcolor{#c05192}{k_d}}{I}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{damping}\text{: the gain of the drive}}
\\ \textcolor{#168874}{\omega^*} &\quad \textcolor{#168874}{\textbf{target rate}\text{: the command}}
\\ \textcolor{#3078db}{\omega} &\quad \textcolor{#3078db}{\textbf{wheel rate}\text{: the state}}
\\ \textcolor{#7d6cc4}{\tau_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{torque limit}\text{: maxForce of the drive}}
\\ \textcolor{#bd601c}{f} &\quad \textcolor{#bd601c}{\textbf{error factor}\text{: of one explicit step}}
\end{aligned}
```

**Analogy.** A cyclist who matches the speed of a friend. The bigger the gap, the harder the cyclist pushes, up to the strength of the legs.

**Do.** Fill in `velocity_step(t, inertia, damping, w_target, max_force)` and `explicit_damper_factor(inertia, damping, h)`.
The trap: after the ramp, the exponential starts at the knee, not at time zero.

**Observe.** The rear left wheel gets a velocity step of 2 rad/s. The time constant is 25 ms, and the torque limit is 77.66 N m (key `velocity`):

![The wheel rate after a velocity step, and the course damping in four solvers](figures/lesson06_velocity.png)

| Solver | Torque limit | Rate after 0.1 s | Closed form | Largest gap |
|---|---|---|---|---|
| MuJoCo C, implicitfast, 0.1 ms | yes | 0.99601 rad/s | 1.0 rad/s (ramp) | 0.0070 rad/s |
| Featherstone, 0.1 ms | no: Newton's Featherstone ignores it | 1.96366 rad/s | 1.96337 rad/s | 0.0015 rad/s |

The ramp in MuJoCo is slower by the factor $`I / (I + h\,k_d)`$. Its implicit damper also acts while the torque is at its limit.
The course damping of 10000 per degree is 572957.8 per radian. On this wheel at 480 Hz, the factor of one explicit step is -152.708.
Featherstone and MuJoCo with the Euler integrator blow up from the first step: 134.1, -20349.4, then about 3.1e6 rad/s.
At step 4 MuJoCo detects a bad acceleration and resets its state: the rate is 0. Then the same sequence starts again.
MuJoCo implicitfast and XPBD reach 0.8727 rad/s within four steps (key `velocity.course_damping`).

With the course drive on both rear wheels, the SimpleRobot drives on the ground. Over the last second its wheels turn at 0.8726646 rad/s.
The chassis moves at 0.32719 m/s, and rolling without slip gives $`\omega r`$ = 0.32725 m/s (key `velocity.robot`).

**Teach back.** Why does a large damping make a velocity drive more stable in Isaac Sim, but unstable in an explicit solver?

<details>
<summary>Model answer</summary>

An implicit drive, as in XPBD here, computes the damper from the new rate. A larger damping only brings the rate closer to the target.
An explicit step multiplies the error by $`1 - h\,k_d/I`$. A large damping makes that factor large and negative, so the error flips sign and grows.

</details>

**Gap check.** Compute the largest stable step of an explicit step with the course damping on the wheel: $`h \lt 2 I / k_d`$ = 2.7e-5 s.
Then reread "Adding a Drive Force to the Rear Wheels" of the Isaac Sim course. Which word of the page tells you the unit of the target?

**Source pitfall.** The Isaac Sim course chooses the damping of 10,000 to ensure stability. That holds for the implicit drive of PhysX.
In an explicit step the same value blows up at once, as the table above shows.
`test_ex3_source_pitfall_the_course_damping_is_stable_only_implicitly` reproduces the first three explicit values from the factor alone.

### Extension: a stiff drive at a coarse step

Featherstone computes the drive torque from the old angle and rate. Then it updates the rate first and the angle second.
One step is a 2 x 2 matrix on the angle error and the rate. Its spectral radius decides whether the error shrinks.

```math
\begin{pmatrix} q_{n+1} \\ v_{n+1} \end{pmatrix} = \begin{pmatrix} 1 - \textcolor{#7d6cc4}{x}^2 & h\,(1 - 2\,\textcolor{#7d6cc4}{\zeta}\,\textcolor{#7d6cc4}{x}) \\ -\omega_n\,\textcolor{#7d6cc4}{x} & 1 - 2\,\textcolor{#7d6cc4}{\zeta}\,\textcolor{#7d6cc4}{x} \end{pmatrix} \begin{pmatrix} q_n \\ v_n \end{pmatrix}, \qquad \textcolor{#7d6cc4}{x} = \omega_n\,h
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{x} &\quad \textcolor{#7d6cc4}{\textbf{stiffness of the step}\text{: natural frequency times step}}
\\ \textcolor{#7d6cc4}{\zeta} &\quad \textcolor{#7d6cc4}{\textbf{damping ratio}\text{: of the drive}}
\end{aligned}
```

The step stays stable while $`x^2 + 4\,\zeta\,x \lt 4`$ and $`\zeta\,x \lt 1`$.
The Going Further page sets a Natural Frequency of 300 for all UR10e joints and gives no unit.
Isaac Lab 3.0 documents the importer formula $`P = m\,f^2`$ ([`urdf_converter_cfg.py`](https://github.com/isaac-sim/IsaacLab/blob/release/3.0.0/source/isaaclab/isaaclab/sim/converters/urdf_converter_cfg.py), class `NaturalFrequencyGainsCfg`, deprecated in 3.0).
It has the form of $`k_p = I\,\omega_n^2`$, so 300 acts as rad/s.
At a 60 Hz step, $`x`$ = 5.

**Analogy.** A child on a swing whom you push from a photo of the last moment. With slow photos, each push comes too late and too strong.

**Do.** Fill in `explicit_pd_radius(wn, zeta, h)`.

**Observe.** The spectral radius over $`\omega_n h`$, and Natural Frequency 300 at 60 Hz in three solvers (key `stability`):

![The spectral radius of one explicit drive step](figures/lesson06_stability.png)

| Solver at 60 Hz, $`\omega_n`$ = 300 rad/s | Damping ratio 0.7 | Damping ratio 2 |
|---|---|---|
| Featherstone (explicit) | blows up, radius 30.2 | blows up |
| MuJoCo C, implicitfast (implicit damper only) | blows up | holds the target |
| XPBD (drive as a constraint) | holds the target | holds the target |

MuJoCo's implicitfast makes the damper implicit and keeps the spring explicit. Its step holds while $`x^2 - 4\,\zeta\,x \lt 4`$.
That boundary is 3.84 for a damping ratio of 0.7 and 8.47 for 2 (test `test_ext_natural_frequency_300_at_60_hz`).
`test_ext_featherstone_diverges_where_the_radius_says` runs the wheel 3 % below and 3 % above the boundary: it decays, then it grows.
A stiff arm servo needs an implicit integrator for the same reason: see exercise 3 of [`fundamentals/mujoco_basics`](../../fundamentals/mujoco_basics/README.md).

**Teach back.** What does "Natural Frequency 300" mean without a unit, and is it safe at a 60 Hz step?

<details>
<summary>Model answer</summary>

By the importer formula it is an angular frequency of 300 rad/s, about 48 Hz. At a 60 Hz step that is $`\omega_n h`$ = 5.
Only a drive with an implicit spring holds it, as in PhysX or XPBD. An explicit controller at 60 Hz blows up.

</details>

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| By which factor does a USD angular gain change on its way to Newton? | Lessons that load USD robots with drives |
| How do you get the damping ratio of a joint from its gains? | Lessons that tune or audit robot gains |
| When does an explicit drive step blow up? | Lessons that run a controller at a fixed rate |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Sim course, Building a Simple Robot | The Angular Drive menu and the Play button | Isaac Sim does not run here. The lesson writes the same drive with pxr. |
| Isaac for Healthcare, Loading Custom Assets | The Physics Inspector and the Franka assets of Isaac for Healthcare | Isaac Sim and course downloads |
| Going Further With Robotics, the H1 pages | Isaac Sim with ROS 2 and the H1 asset | Isaac Sim, the course asset and ROS 2 Humble |
| Sim-to-Real SO-101, SAGE | The SAGE container and the SO-101 | Docker, Isaac Sim and the real arm. The gravity sag of the SO-101 under a drive is exercise 2 of [`fundamentals/mujoco_basics`](../../fundamentals/mujoco_basics/README.md). |
| Newton course, Controlling a Robot | The Franka scene | The Franka asset needs a download with GitPython. The rig of this lesson uses the SimpleRobot. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `drive_si(prim)` | Ex 1 | `{"kind", "stiffness", "damping", "target_pos", "target_vel", "max_force"}` in SI |
| `usd_gains(stiffness, damping, target_pos, target_vel)` | Ex 1 | The same four values per degree |
| `pd_gains(inertia, wn, zeta)` | Ex 2 | `(stiffness, damping)` |
| `step_metrics(t, q, target)` | Ex 2 | `{"overshoot", "period", "zeta", "wn"}` |
| `velocity_step(t, inertia, damping, w_target, max_force)` | Ex 3 | The wheel rate at the times `t` |
| `explicit_damper_factor(inertia, damping, h)` | Ex 3 | $`1 - h\,k_d/I`$ |
| `explicit_pd_radius(wn, zeta, h)` | Extension | The spectral radius of one step |

Public helpers for later lessons. Load them with `course.sibling("06", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `rig_stage` | `rig_stage(joint, **drive) -> Usd.Stage` | The SimpleRobot with a fixed chassis and one drive, in USD units |
| `run_rig` | `run_rig(stage, joint, solver, seconds, dt) -> {"t", "q", "qd"}` | Solvers `featherstone`, `xpbd`, `mujoco`, `mujoco_euler` |
| `newton_drive` | `newton_drive(stage, joint) -> dict` | The drive values that Newton's importer reads |
| `drive_robot` | `drive_robot(seconds=3.0) -> dict` | The SimpleRobot on the ground with the course drive |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 06` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 06 drive_si` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson06_joint_drives/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 06` | `DONE`: 20 passed in 31.0 s (CPU, job 26042548) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 06` | `OPEN`: 19 open, 1 passed, 0 failed (job 26042548) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 06` | 4 PNG files and `results.json`; `run.py` 26.0 s (job 26042548) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 06` | 10 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 06` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 06` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="06" slurms/physical_ai.sh` | Job 26042548: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson06_joint_drives/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson06_joint_drives/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| PhysX, the drive solver of Isaac Sim | It does not run here. XPBD is the closest drive in Newton: a constraint, not an explicit torque. |
| Gravity on the drive | Each wheel turns about an axle through its center of mass. The sag of an arm is the topic of `fundamentals/mujoco_basics`. |
| The acceleration drive type of USD | The rig uses `physics:type` = "force" only |
