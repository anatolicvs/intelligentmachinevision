# Lesson: Asimov 1, an Open Humanoid from Model Files to Motor Limits (`integrations/asimov_1/`)

Source: `menloresearch/asimov-1`, commit `ed233c1` (2026-12-07), in the submodule [`third_party/asimov-1`](https://github.com/menloresearch/asimov-1/tree/ed233c1).
Licenses of the source: CERN-OHL-S-2.0 for the hardware and the model files, GPL-2.0 for the software (section 16).
Manual of the robot: [docs.asimov.inc](https://docs.asimov.inc). Each manual fact below links to its page.
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of commit `ed233c1`.

## 1. Overview

### 1.1 One-page summary

Asimov 1 is a humanoid of 1.2 m and 35 kg with 25 motors ([`README.md`](https://github.com/menloresearch/asimov-1/blob/ed233c1/README.md), line 20).
Upstream holds the mechanical CAD, the electrical CAD and a MuJoCo model with 25 and 27 joints.
It holds no controller and no training code. Its roadmap marks the locomotion policy as coming (`README.md`, line 109).
The manual describes how its team trains the walk in simulation. It gives the actuator numbers and the failures.

This lesson takes the model files and asks one question: what does this robot need to stand and walk?
Each stage answers one part with code, a test and one measurement:

- What a leg motor must turn: a few grams of leg in the air, the whole body on the ground.
- Why the gains of the manual make the robot oscillate: the manual reports that failure.
- How stiff the ankles must be. How hard a push the feet can absorb.
- Which motor reaches its limit first in a planned walk.
- A walking policy trained with mjlab on the upstream model, with the gain rule of this lesson.

Analogy (ours): a bicycle shop gives you a frame, a parts list and a mechanic's notebook.
There is no rider yet. This lesson checks the parts list against the frame.
Then it computes what a rider would ask of each part. At the end it trains a rider in simulation.

Why `integrations/`: the lesson covers one whole robot, from model file to trained policy.
[`integrations/turtlebot3_lime`](../turtlebot3_lime/README.md) and [`integrations/rp1`](../rp1/README.md) do the same for other robots.

### 1.2 Stage map

| Stage | Question | Code | Result |
|---|---|---|---|
| 1 | Does the model match its README and its manual? | `model.py` | [`results/model_audit.json`](results/model_audit.json) |
| 2 | What do the motor numbers mean for a controller? | `actuators.py` | [`results/actuators.json`](results/actuators.json) |
| 3 | What does one joint feel, in the air and on the ground? | `actuators.py` | [`results/damping.json`](results/damping.json) |
| 4 | How much delay does a PD joint tolerate? | `actuators.py` | [`results/pd_delay.json`](results/pd_delay.json) |
| 5 | How stiff must the ankles be to stand? | `balance.py` | [`results/standing.json`](results/standing.json) |
| 6 | Which torque holds a pose on one leg? | `kinematics.py` | [`results/kinematics.json`](results/kinematics.json) |
| 7 | Which push do the feet absorb without a step? | `balance.py` | [`results/balance.json`](results/balance.json) |
| 8 | Which motor reaches its limit first in a walk? | `gait.py` | [`results/gait.json`](results/gait.json) |
| 9 | Can a policy learn to walk on this model? | `mjlab_task.py` | [`results/train.json`](results/train.json) |

### 1.3 Source rule

Each number in this document comes from one of four places:

- a file in `results/`, written by `experiments.py` or by the Slurm job of section 14;
- a test in `tests/test_asimov_1.py`;
- an upstream file, with its line;
- a page of the manual, with its link.

## 2. Terms

| Term | Meaning in this lesson |
|---|---|
| Joint | One revolute joint of the model. The 25-joint model has 25. |
| Stance | The foot is on the ground and does not slip. |
| Swing | The foot is in the air. |
| Effective inertia | The inertia that one joint motor turns when all other joints stay locked. |
| PD joint | A joint with the torque `kp (q_target - q) - kd q'`. MuJoCo calls it a position actuator. |
| Damping ratio | `zeta`. Below 1 a PD joint overshoots its target. |
| Template | The gain rule of the mjlab G1 robot: 10 Hz and damping ratio 2, from the armature alone. |
| Armature | The rotor inertia of a motor, seen at the joint. |
| Rated, peak | The continuous torque and the short-time torque of a motor (manual). |
| MJCF limit | The `actuatorfrcrange` of a joint in the upstream MJCF. |
| CoM | The centre of mass of the whole robot. |
| CoP | The centre of pressure: the point where the ground force acts. It stays inside the feet. |
| LIP | The linear inverted pendulum: a point mass at constant height on a massless leg. |
| Capture point | The CoP position that brings the LIP to rest. |

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_int-asimov-1-architecture.png" alt="model.py loads the upstream MJCF and URDF from third_party/asimov-1 and the numbers of the manual pages (with links); it audits the model and adds the actuators. actuators.py computes the inertia, damping and delay; kinematics.py the leg chain, the ankle map and the torques; balance.py the stand, the capture point and LQR; gait.py, from kinematics.py, the LIP walk and the inverse dynamics. experiments.py runs E1 to E8 from all four and writes results/*.json, which figures.py draws. demo.py renders MuJoCo images of the model. On the training side, mjlab_task.py defines a velocity task from the upstream model, train_asimov.py trains it with PPO on a GPU, and eval_asimov.py writes its results to the same folder." width="920">
</p>

*Read the middle row from left to right: model.py feeds the lesson modules, experiments.py writes the results. The top row trains the velocity task; demo.py renders images from model.py.*

The lesson copies no upstream file. `model.py` reads the MJCF and the URDF from the submodule at run time.

## 4. Prerequisites

| Item | Value |
|---|---|
| Submodule | `git submodule update --init third_party/asimov-1`. The model files need no Git LFS; the CAD files do. |
| Lesson code | The pixi environment `pora` (MuJoCo 4.0.1, NumPy, SciPy, Matplotlib). |
| Images | MuJoCo with EGL: `MUJOCO_GL=egl`. |
| Training | A GPU with compute capability 8.0 or higher, and a uv environment with `mjlab==1.6.1`. The Slurm script builds it under `$IMV_DATA/asimov_1/venv`. |

## 5. Quickstart

Run the commands in the root folder of the repository.

1. Run the experiments (about 2 minutes on one CPU core):

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments
```

2. Draw the figures:

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.figures
```

3. Render the MuJoCo images:

```bash
MUJOCO_GL=egl pixi run --frozen -e pora python -m integrations.asimov_1.demo
```

4. Run the tests:

```bash
PYTHONNOUSERSITE=1 pixi run --frozen -e pora python -m pytest -q integrations/asimov_1
```

5. Train and evaluate the walking policy on a GPU node:

```bash
sbatch --export=ALL,STAGES="env train eval" slurms/asimov_1_lesson.sh
```

*The upstream model, held by PD joints*

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../mlflow_tracking/README.md) turns them into curves and versions. The experiment is `asimov_1`. Read `Train/mean_reward` first, then `Episode_Reward/track_linear_velocity`.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --root "$IMV_DATA/asimov_1/runs"    # step and speed in the terminal
$PY -m integrations.mlflow_tracking.track versions asimov-1-velocity-ppo    # weights with their download command
$PY -m integrations.mlflow_tracking.track sync --root "$IMV_DATA/asimov_1/runs" --experiment asimov_1
```

`sync` needs the running server: start `bash integrations/mlflow_tracking/serve.sh` in a second terminal.

## 6. Stage 1: the model and its audit

The upstream model is a MuJoCo MJCF file and a URDF file. Each exists with 25 and with 27 joints.
The 27-joint model adds a gripper to each hand.
`model.py` loads the files and compares each joint with the manual.

**Analogy (ours).** A new flat comes with a floor plan and a list of the rooms.
Before you buy furniture, you measure the rooms. Some walls are not where the plan says.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e1
```

**Observe.** [`results/model_audit.json`](results/model_audit.json):

| Item | Upstream README or manual | Model | Note |
|---|---|---|---|
| Mass | 35 kg (`README.md`, line 29) | 35.5524 kg (25 joints), 36.7579 kg (27 joints) | MJCF and URDF agree to 1e-6 kg (test) |
| Height | 1.2 m (`README.md`, line 28) | 1.2535 m, mesh top above mesh bottom | |
| Sizes | 25 joints | `nq` 32, `nv` 31, `nu` 0, time step 0.005 s | No actuator: "training adds position actuators programmatically" (MJCF, line 280) |
| CoM | | (-0.0518, 0, 0.6446) m | 5 cm behind the pelvis origin |
| Foot contact | capsules of "approximately 12 mm" radius ([system identification](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-deep-dive-system-identification)) | 4 spheres of 5 mm radius per foot | |
| Hip pitch range | -2.09 to 1.00 rad ([mechanical](https://docs.asimov.inc/asimov/1/overview/system-tour/mechanical)) | -1.57 to 1.57 rad | The manual marks parts of that page as outdated |
| Elbow range | 0 to 2.44 rad | 0 to 2.094 rad | |
| Wrist range | -3.14 to 3.14 rad | 0 to 3.14 rad | |
| Neck pitch range | -0.79 to 0.79 rad | -0.34 to 0.40 rad | |
| Leg torque limits | rated 40, 30, 20, 25 N m (hip pitch, hip roll, hip yaw, knee) | 45, 45, 28, 45 N m | MJCF limit 1.125, 1.5, 1.4 and 1.8 times rated |
| Upper body torque limits | rated values | equal to rated | |
| Neck torque limit | 12 N m | 12 N m (25 joints), 40 N m (27 joints) | The two models differ |
| Armature | manual table | equal for all 25 joints | |
| Wrist axis | (0.766, 0, -0.64) | (0.766, 0.004, -0.643) | |

The parallel ankle gives one more finding.
The manual lists two ankle rows. Row A has rated 40 and peak 145.4 N m.
Row B has rated 17 and peak 57.6 N m.
Each ankle motor is a 12 N m rated, 36 N m peak motor.
A pure pitch torque uses both motors: `tau_pitch = 2 k_pitch tau_motor` (Stage 6).
The peak rows give `k_pitch` 2.019 and `k_roll` 0.8. The rated rows give 1.667 and 0.708.
One linkage cannot have two ratios. So one of the two rows does not describe the same linkage.

**Teach back.**

- Why does the model have no actuators? The training code adds them. Each training stack chooses its own gains.
- Why trust the MJCF over the manual? The manual marks its mechanical page as partly outdated. The MJCF is the file that the simulation uses.

**Gap check.**

- Which ankle ratio is right needs the linkage lengths. Upstream publishes them only in the CAD files (Git LFS).

## 7. Stage 2: the actuator

A controller sees a motor through five numbers of the manual.
The [system identification page](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-deep-dive-system-identification) names them.
They are stiffness and damping, effort limit, torque-speed saturation, armature and delay.
This stage turns the first four into numbers. Stage 4 takes the delay.

**Analogy (ours).** A car has a top speed and a top force. At high speed the engine has less force left.
A motor is the same. Its torque falls on a line as its speed grows.

The mjlab template sets the gains of each joint from its armature alone.
It asks for a 10 Hz joint with damping ratio 2.

```math
\textcolor{#c05192}{k_p} = \textcolor{#7d6cc4}{a}\,\textcolor{#7d6cc4}{\omega}^2,
\qquad
\textcolor{#c05192}{k_d} = 2\,\textcolor{#c05192}{\zeta}\,\textcolor{#7d6cc4}{a}\,\textcolor{#7d6cc4}{\omega}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{stiffness}\text{: torque per radian of error}}
\\ \textcolor{#7d6cc4}{a} &\quad \textcolor{#7d6cc4}{\textbf{armature}\text{: rotor inertia seen at the joint}}
\\ \textcolor{#7d6cc4}{\omega} &\quad \textcolor{#7d6cc4}{\textbf{natural frequency}\text{: 2 pi times 10 Hz}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{damping}\text{: torque per rad/s of speed}}
\\ \textcolor{#c05192}{\zeta} &\quad \textcolor{#c05192}{\textbf{damping ratio}\text{: 2 in the template}}
\end{aligned}
```

The policy outputs an action of about unit size. The action scale turns it into a joint offset.
The manual uses the factor 0.30. The mjlab G1 template uses 0.25.

```math
\textcolor{#3078db}{\Delta q} = \textcolor{#7d6cc4}{c}\,\frac{\textcolor{#7d6cc4}{\tau_{\max}}}{\textcolor{#c05192}{k_p}}\,\textcolor{#3078db}{u}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\Delta q} &\quad \textcolor{#3078db}{\textbf{joint offset}\text{: added to the home angle}}
\\ \textcolor{#7d6cc4}{c} &\quad \textcolor{#7d6cc4}{\textbf{scale factor}\text{: 0.30 in the manual}}
\\ \textcolor{#7d6cc4}{\tau_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{effort limit}\text{: the MJCF torque limit}}
\\ \textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{stiffness}\text{: from the template}}
\\ \textcolor{#3078db}{u} &\quad \textcolor{#3078db}{\textbf{action}\text{: one output of the policy}}
\end{aligned}
```

One unit of action then asks for 0.30 times the effort limit at a still joint.

A DC motor gives its saturation torque at rest. The torque falls on a line to zero at the speed limit.
The continuous effort limit caps the line. mjlab clips each torque this way (`dc_actuator.py`, lines 44 to 49).

```math
\textcolor{#3078db}{\tau_{\text{top}}}(\textcolor{#3078db}{\dot q}) = \min\!\left(\textcolor{#7d6cc4}{\tau_{\text{sat}}}\left(1 - \frac{\textcolor{#3078db}{\dot q}}{\textcolor{#7d6cc4}{\dot q_{\max}}}\right),\ \textcolor{#7d6cc4}{\tau_{\max}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tau_{\text{top}}} &\quad \textcolor{#3078db}{\textbf{largest torque}\text{: at this joint speed}}
\\ \textcolor{#3078db}{\dot q} &\quad \textcolor{#3078db}{\textbf{joint speed}\text{: in rad/s}}
\\ \textcolor{#7d6cc4}{\tau_{\text{sat}}} &\quad \textcolor{#7d6cc4}{\textbf{saturation torque}\text{: the peak at rest}}
\\ \textcolor{#7d6cc4}{\dot q_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{speed limit}\text{: zero torque here}}
\\ \textcolor{#7d6cc4}{\tau_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{effort limit}\text{: the continuous cap}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e2
```

**Observe.** [`results/actuators.json`](results/actuators.json). Rated, peak, speed and armature come from the [mechanical page](https://docs.asimov.inc/asimov/1/overview/system-tour/mechanical):

| Motor family | Joints | Rated / peak (N m) | Speed limit (rad/s) | Template `kp` | Template `kd` | Action scale (rad) | Full effort up to (rad/s) |
|---|---|---|---|---|---|---|---|
| EC-A6416-P2-25 | hip pitch, waist | 40 / 120 | 12.57 | 377.51 | 24.033 | 0.0318 | 8.38 |
| EC-A5013-H17-100 | hip roll, shoulder pitch | 30 / 90 | 3.98 | 434.26 | 27.646 | 0.0207 | 2.653 |
| EC-A3814-H14-107 | hip yaw, shoulder yaw | 20 / 60 | 5.45 | 150.02 | 9.55 | 0.04 | 3.633 |
| EC-A4315-P2-36 | knee, shoulder roll | 25 / 75 | 12.25 | 134.05 | 8.534 | 0.0559 | 8.167 |
| EC-A4310-P2-36 | ankle, elbow, wrist, neck | 12 / 36 | 9.32 | 111.54 | 7.101 | 0.0323 | 6.213 |

The manual doubles the ankle armature, because two motors drive one ankle: template `kp` 223.08, `kd` 14.201.
The action scale here uses the rated torque. The mjlab task of Stage 9 uses the MJCF limit.

**Teach back.**

- Why does the hip roll get the largest `kp`? Its gear has the largest armature, 0.11 kg m^2.
- What does an action of 1 do at the knee? It moves the target by 0.0559 rad.

**Gap check.**

- The template sees only the armature. Stage 3 shows what the leg adds.
- The manual example of the hip pitch uses effort limit 39.40 and saturation 120, plus friction terms.

## 8. Stage 3: what one joint feels

A PD joint and the mass that it moves form a spring and a mass.
In the air the knee motor moves the shank and the foot. On the ground the same motor moves the whole body.

**Analogy (ours).** Push a door with a spring closer. A light door swings shut and stops.
Hang a sack of sand on the door. The same spring now lets it swing past and back several times.

On the ground, the foot does not move. The free joint of the body then follows from the foot Jacobian.
The effective inertia is the kinetic energy of that motion for a unit joint speed.

```math
\textcolor{#7d6cc4}{I_{\text{eff}}} = \textcolor{#3078db}{v}^{\top} \textcolor{#7d6cc4}{M}\,\textcolor{#3078db}{v},
\qquad
\textcolor{#3078db}{v} = \begin{bmatrix} -\textcolor{#7d6cc4}{J_b}^{-1}\textcolor{#7d6cc4}{J_i} \\ \textcolor{#3078db}{e_i} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{I_{\text{eff}}} &\quad \textcolor{#7d6cc4}{\textbf{effective inertia}\text{: what the motor turns}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{body velocity}\text{: for unit joint speed}}
\\ \textcolor{#7d6cc4}{M} &\quad \textcolor{#7d6cc4}{\textbf{mass matrix}\text{: of the whole robot}}
\\ \textcolor{#7d6cc4}{J_b} &\quad \textcolor{#7d6cc4}{\textbf{foot Jacobian, base columns}\text{: six by six}}
\\ \textcolor{#7d6cc4}{J_i} &\quad \textcolor{#7d6cc4}{\textbf{foot Jacobian, joint column}\text{: this joint}}
\\ \textcolor{#3078db}{e_i} &\quad \textcolor{#3078db}{\textbf{unit vector}\text{: this joint moves, others stay}}
\end{aligned}
```

In the air the free joint stays still, and `I_eff` is the diagonal entry of `M`.
The test solves the same constrained system in a second way and gets the same number to 1e-9.

The spring and the mass give the damping ratio. Below 1 the joint overshoots its target.

```math
\textcolor{#c05192}{\zeta} = \frac{\textcolor{#c05192}{k_d}}{2\sqrt{\textcolor{#c05192}{k_p}\,\textcolor{#7d6cc4}{I}}},
\qquad
\textcolor{#bd601c}{\text{overshoot}} = \exp\!\left(-\frac{\pi\,\textcolor{#c05192}{\zeta}}{\sqrt{1-\textcolor{#c05192}{\zeta}^2}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\zeta} &\quad \textcolor{#c05192}{\textbf{damping ratio}\text{: below 1 it overshoots}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{damping}\text{: brakes the speed}}
\\ \textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{stiffness}\text{: pulls to the target}}
\\ \textcolor{#7d6cc4}{I} &\quad \textcolor{#7d6cc4}{\textbf{inertia}\text{: what the joint moves}}
\\ \textcolor{#bd601c}{\text{overshoot}} &\quad \textcolor{#bd601c}{\textbf{overshoot}\text{: past the target, as a fraction}}
\end{aligned}
```

The template picks `zeta = 2` for the armature `a` alone. With the inertia `I` of the leg, its true damping ratio is `zeta sqrt(a / I)`.

**Do.** The experiment steps each left leg joint by 0.02 rad, with the manual gains `kp` 65 and `kd` 5.
In the air the pelvis hangs fixed. On the ground a weld holds the left foot, and MuJoCo steps at 1 ms.
Gravity is off in both cases, so only the spring and the mass act.

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e3
```

**Observe.** [`results/damping.json`](results/damping.json), at the zero pose of the MJCF:

| Joint | Inertia in the air (kg m^2) | Inertia on the ground (kg m^2) | `zeta` in the air | `zeta` on the ground | Overshoot on the ground: formula | MuJoCo | Template `zeta` on the ground |
|---|---|---|---|---|---|---|---|
| hip pitch | 0.7292 | 2.6018 | 0.363 | 0.192 | 0.5404 | 0.5405 | 0.383 |
| hip roll | 0.7397 | 3.3981 | 0.361 | 0.168 | 0.585 | 0.585 | 0.36 |
| hip yaw | 0.0444 | 0.9029 | 1.472 | 0.326 | 0.338 | 0.3437 | 0.41 |
| knee | 0.1519 | 6.2694 | 0.796 | 0.124 | 0.6756 | 0.675 | 0.147 |
| ankle pitch | 0.0593 | 15.9122 | 1.273 | 0.078 | 0.7827 | 0.7816 | 0.119 |
| ankle roll | 0.0569 | 17.1237 | 1.3 | 0.075 | 0.7897 | 0.7891 | 0.115 |

In the air the hip pitch overshoots by 0.2939 (formula) and 0.2975 (MuJoCo). Its first peak comes at 0.3571 s and 0.355 s.

![Inertia and damping ratio](figures/02_inertia_damping.png)

![Step responses](figures/03_step_response.png)

The manual reports this failure in words: "the simulation KP/KD values produced an underdamped system".
The policy then "learned to behave like an underdamped controller" ([system identification](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-deep-dive-system-identification)).
The table shows the size of the effect. On the ground every leg joint has `zeta` below 0.33 with `kp` 65 and `kd` 5.
On the ground the ankle pitch turns 268 times its inertia in the air. The template does not help: its `zeta` 2 becomes 0.115 to 0.41.

**Teach back.**

- Why is the ankle the worst joint on the ground? It turns the whole body about a point a few centimetres above the floor.
- Why can one set of gains not fit both cases? The inertia changes 3.6 to 301 times between swing and stance.

**Gap check.**

- The test locks all other joints. In a real step the other joints move too.
- Friction and the motor drivers add damping on top of these numbers.

## 9. Stage 4: delay

The policy and the motor drivers see the joint state late. The manual models an action delay of 0 to 1 physics step.
It also injects bus delays of about 0.4 to 2 ms before deployment ([policy deployment](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-policy-deployment)).

**Analogy (ours).** You steer a car while you look at a video of the road from one second ago.
At low speed you manage. At high speed each correction comes too late and grows the swerve.

A PD joint with a delay of `d` steps keeps the last `d` states in its state vector.
One time step multiplies that vector by a fixed matrix `A`. It depends on the gains, the inertia `I` of Stage 3 and the delay `d`.
The loop decays when every eigenvalue of `A` lies inside the unit circle.

```math
x_{k+1} = \textcolor{#7d6cc4}{A}(\textcolor{#c05192}{k_p}, \textcolor{#c05192}{k_d}, I, d)\,\textcolor{#3078db}{x_k},
\qquad
\text{stable} \iff \textcolor{#7d6cc4}{\rho}(A) \lt 1
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{step matrix}\text{: one semi-implicit Euler step}}
\\ \textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{stiffness}\text{: acts on the old angle}}
\\ \textcolor{#c05192}{k_d} &\quad \textcolor{#c05192}{\textbf{damping}\text{: acts on the old speed}}
\\ \textcolor{#3078db}{x_k} &\quad \textcolor{#3078db}{\textbf{state}\text{: angle and speed, now and earlier}}
\\ \textcolor{#7d6cc4}{\rho} &\quad \textcolor{#7d6cc4}{\textbf{spectral radius}\text{: largest eigenvalue size}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e4
```

**Observe.** [`results/pd_delay.json`](results/pd_delay.json), time step 5 ms, knee in the air (inertia 0.1519 kg m^2):

| Delay (steps) | Template gains (`kp` 134.05): `rho` | `rho^200` | Run: growth over 200 steps | Manual gains (`kp` 65): `rho` |
|---|---|---|---|---|
| 0 | 0.8782 | 0.0 | 0.0 | 0.91404 |
| 3 | 0.9492 | 3e-05 | 3e-05 | 0.89103 |
| 4 | 1.00418 | 2.30102 | 2.29011 | 0.92866 |
| 6 | 1.05086 | 20360.72 | 23871.25 | 0.99334 |
| 7 | 1.06102 | 139475.1 | 163014.6 | 1.00981 |

The stiffer template knee grows from a delay of 4 steps (20 ms). The softer manual gains grow from 7 steps (35 ms).
For all 27 runs of the three cases, the spectral radius and the step-by-step run agree on stable or unstable.

![Spectral radius against delay](figures/04_pd_delay.png)

**Teach back.**

- Why does a stiffer joint tolerate less delay? It corrects harder, so an old error costs more.
- Why compare with a step-by-step run? The matrix can hold a mistake. The run uses no matrix.

**Gap check.**

- The model has one joint and no foot contact. A delay on the ground also changes the inertia (Stage 3).

## 10. Stage 5: standing on PD ankles

A standing robot with stiff legs is an upside-down pendulum on its ankles.
Gravity pulls it further over when it leans. Near upright, gravity acts like a spring with a negative constant `m g h`.

**Analogy (ours).** Balance a broom on your hand with a rubber band at its foot.
A weak band lets the broom fall. A band stronger than the pull of gravity holds it up.

Two PD ankles hold the body only if their spring is stronger than gravity:

```math
2\,\textcolor{#c05192}{k_p} \gt \textcolor{#7d6cc4}{m}\,\textcolor{#7d6cc4}{g}\,\textcolor{#7d6cc4}{h}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k_p} &\quad \textcolor{#c05192}{\textbf{ankle stiffness}\text{: one ankle pitch joint}}
\\ \textcolor{#7d6cc4}{m} &\quad \textcolor{#7d6cc4}{\textbf{mass above the ankles}\text{: all links but feet}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: 9.81 m/s squared}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{height}\text{: of that mass above the axes}}
\end{aligned}
```

**Do.** The experiment gives the standing robot a pitch rate of 0.05 rad/s. A bisection finds the smallest ankle `kp` that stays up for 5 s.

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e5
```

**Observe.** [`results/standing.json`](results/standing.json). The formula gives `m` 34.027 kg, `h` 0.6288 m and `kp` 104.96 N m/rad.

| Case | Stands at `kp` | Falls at `kp` |
|---|---|---|
| All joints the same `kp`, `kd` 5 | 178.52 | 178.17 |
| Ankles only; other joints 400, `kd` 5 | 134.77 | 134.42 |
| Ankles only; other joints 4000, `kd` = 0.05 `kp` | 116.65 | 116.31 |
| As above, with a stiffer foot contact and a 1 ms step | 106.40 | 106.05 |

The result approaches the formula when the rest of the body becomes rigid. The last case is within 1.4 % of it.
The manual gains `kp` 65, `kd` 5 do not hold the robot: it falls after 2.065 s without any push.
The template ankle (`kp` 223.08) holds it.

![Critical ankle stiffness](figures/05_standing.png)

**Teach back.**

- Why does a soft hip or knee need a stiffer ankle? A soft joint above lets the body sag and lean more.
- Is `kp` 65 a mistake? No. The manual calls it "a safe deployable value". The policy, not the PD alone, keeps the robot up.

**Gap check.**

- The formula uses one rigid body. The robot has 25 joints.
- A policy that moves the ankles can stand with a softer `kp`. This stage tests PD alone.

## 11. Stage 6: the leg and the parallel ankle

The leg in its side view is a chain of two links: thigh 0.2476 m and shank 0.2947 m.
The real ankle has no pitch motor and no roll motor. Two motors A and B drive the foot through two rods.
The [mechanical page](https://docs.asimov.inc/asimov/1/overview/system-tour/mechanical) gives a linear map for it.

**Analogy (ours).** Two people carry a stretcher. Both lift: the stretcher goes up.
One lifts and one lowers: the stretcher tilts.

```math
\textcolor{#3078db}{\theta_p} = \frac{\theta_A - \theta_B}{2\,\textcolor{#7d6cc4}{\kappa_p}},
\qquad
\textcolor{#3078db}{\theta_r} = -\frac{\theta_A + \theta_B}{2\,\textcolor{#7d6cc4}{\kappa_r}},
\qquad
\textcolor{#3078db}{\tau_m} = \textcolor{#7d6cc4}{J}^{\top}\tau_j
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\theta_p} &\quad \textcolor{#3078db}{\textbf{ankle pitch}\text{: foot tip up or down}}
\\ \textcolor{#7d6cc4}{\kappa_p} &\quad \textcolor{#7d6cc4}{\textbf{pitch ratio}\text{: lever lengths of the linkage}}
\\ \textcolor{#3078db}{\theta_r} &\quad \textcolor{#3078db}{\textbf{ankle roll}\text{: foot edge up or down}}
\\ \textcolor{#7d6cc4}{\kappa_r} &\quad \textcolor{#7d6cc4}{\textbf{roll ratio}\text{: lever lengths of the linkage}}
\\ \textcolor{#3078db}{\tau_m} &\quad \textcolor{#3078db}{\textbf{motor torques}\text{: what A and B give}}
\\ \textcolor{#7d6cc4}{J} &\quad \textcolor{#7d6cc4}{\textbf{Jacobian}\text{: joint angles per motor angle}}
\end{aligned}
```

`theta_A` and `theta_B` are the angles of motors A and B. `tau_j` holds the pitch and roll torques of the joint.
In the code, `k_pitch` and `k_roll` stand for the two ratios.
The torques map with the transpose because a linkage keeps the power: `tau_m . omega_m = tau_j . omega_j` (test).

A pose that stands still needs joint torques that balance gravity.
The six rows of the free joint have no motor. So the foot wrench `w` must carry them. Then the joints carry the rest.

```math
\textcolor{#3078db}{\tau} = \textcolor{#168874}{b}(\textcolor{#3078db}{q}) - \textcolor{#7d6cc4}{J_f}^{\top}\textcolor{#3078db}{w},
\qquad
\textcolor{#168874}{b}_{1..6} = \textcolor{#7d6cc4}{J_{f,1..6}}^{\top}\textcolor{#3078db}{w}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tau} &\quad \textcolor{#3078db}{\textbf{joint torques}\text{: hold the pose}}
\\ \textcolor{#168874}{b} &\quad \textcolor{#168874}{\textbf{gravity force}\text{: MuJoCo qfrc\_bias at rest}}
\\ \textcolor{#3078db}{q} &\quad \textcolor{#3078db}{\textbf{pose}\text{: all joint angles}}
\\ \textcolor{#7d6cc4}{J_f} &\quad \textcolor{#7d6cc4}{\textbf{foot Jacobian}\text{: six rows of the foot}}
\\ \textcolor{#3078db}{w} &\quad \textcolor{#3078db}{\textbf{foot wrench}\text{: force and moment from the ground}}
\end{aligned}
```

The test checks each torque against the slope of the potential energy. That computation uses no Jacobian.

**Do.** The experiment crouches both legs by 0.06 m and stands the robot on the left foot only.

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e6
```

**Observe.** [`results/kinematics.json`](results/kinematics.json). The planar leg matches MuJoCo to 1e-7 m. The foot wrench carries 348.769 N, the weight of the robot.

| Left joint | Torque on one leg (N m) | Energy slope (N m) | MJCF limit (N m) | Torque on two legs (N m) |
|---|---|---|---|---|
| hip pitch | 3.263 | 3.263 | 45 | -0.345 |
| hip roll | 32.849 | 32.849 | 45 | 0.035 |
| hip yaw | 18.875 | 18.875 | 28 | 0.019 |
| knee | -33.989 | -33.989 | 45 | -16.081 |
| ankle pitch | 6.977 | 6.977 | 40 | 3.369 |
| ankle roll | -37.85 | -37.85 | 17 | -0.004 |

The ankle roll needs 37.85 N m to hold the body over one foot. Its MJCF limit is 17 N m.
With the peak ratios of Stage 1, the two motors give 25.384 and 21.928 N m. That is above their rated 12 N m and below their peak 36 N m.
So the robot cannot stand on one leg with its CoM between the feet. It must first shift the CoM over the stance foot.
The 0.06 m crouch also puts the ankle pitch at -0.432 rad, outside its range of -0.35 to 0.35 rad.

**Teach back.**

- Why does the hip roll need 32.849 N m on one leg and almost nothing on two? On two legs both feet share the lateral moment.
- Why check with the energy? It is a second computation that shares no code with the Jacobian path.

**Gap check.**

- The two-leg torques use the least-norm split of the two foot wrenches. A real floor can split them differently.
- The linkage ratio is not certain (Stage 1).

## 12. Stage 7: balance and pushes

The feet are a box on the floor: 0.12 m in front of the CoM, 0.0467 m behind it.
The CoP can only move inside this box. So a push larger than some speed needs a step.

**Analogy (ours).** Stand on a bus with your feet together. A soft jolt: your ankles hold you.
A hard jolt: you must take a step.

The LIP keeps its mass at a constant height `h`. Its capture point says where the CoP must sit to stop the mass.
A fixed foot stops every push whose capture point stays inside the foot:

```math
\textcolor{#3078db}{\xi} = x + \frac{\textcolor{#3078db}{\dot x}}{\textcolor{#7d6cc4}{\omega_0}},
\qquad
\omega_0 = \sqrt{\frac{g}{\textcolor{#7d6cc4}{h}}},
\qquad
\textcolor{#3078db}{\dot x_{\max}} = \omega_0\,\textcolor{#7d6cc4}{d}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\xi} &\quad \textcolor{#3078db}{\textbf{capture point}\text{: where the CoP stops the mass}}
\\ \textcolor{#3078db}{\dot x} &\quad \textcolor{#3078db}{\textbf{CoM speed}\text{: right after the push}}
\\ \textcolor{#7d6cc4}{\omega_0} &\quad \textcolor{#7d6cc4}{\textbf{pendulum rate}\text{: how fast a lean grows}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{CoM height}\text{: constant in the LIP}}
\\ \textcolor{#3078db}{\dot x_{\max}} &\quad \textcolor{#3078db}{\textbf{largest push}\text{: no step needed}}
\\ \textcolor{#7d6cc4}{d} &\quad \textcolor{#7d6cc4}{\textbf{margin}\text{: CoM to the foot edge}}
\end{aligned}
```

`x` is the CoM position along the push, and `g` is gravity.

An LQR on the LIP picks the CoP from the CoM state. The foot box clips its output.
The full robot holds its pose with the template PD gains only. A push sets the speed of the whole robot.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e7
```

**Observe.** [`results/balance.json`](results/balance.json). The CoM height is 0.6446 m and `omega_0` is 3.901 1/s.

| Push direction | Margin (m) | Capture-point bound (m/s) | LIP with clipped LQR (m/s) | Full robot, PD only (m/s) |
|---|---|---|---|---|
| forward | 0.1203 | 0.4691 | 0.4737 | 0.1831 |
| backward | 0.0467 | 0.1823 | 0.1841 | 0.1007 |
| left | 0.1365 | 0.5326 | | 0.4226 |

The clipped LQR reaches the bound within 1 %. Nothing on fixed feet can do better.
The full robot with PD only holds 39 % of the forward bound.
A forward push makes it fall backwards: the PD posture springs back past the heel (figure, right).
The manual trains with pushes of about 0.5 m/s ([training environment](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-simulation-training-environment)).
That is above every bound of this table. So the policy must learn to step.

![Push recovery](figures/06_balance.png)

*A forward push of 0.25 m/s*

**Teach back.**

- Why is the backward bound small? The heel is 0.0467 m behind the CoM. The toe is 0.12 m in front.
- Why does a stronger ankle not help beyond the bound? Two ankles at 40 N m could move the CoP 0.2294 m. The foot is shorter than that.

**Gap check.**

- The LIP has no legs and no body rotation. A real robot can also swing its arms or bend at the hip.
- The full-robot test uses fixed PD targets. A policy can move the targets.

## 13. Stage 8: a planned walk against the motors

The LIP gives a walk in closed form. The CoP sits in the middle of the stance foot.
The CoM moves from half a step behind it to half a step ahead in one step time `T`:

```math
\textcolor{#3078db}{x(t)} = \textcolor{#3078db}{x_0}\cosh\frac{t}{\textcolor{#7d6cc4}{T_c}} + T_c\,\textcolor{#3078db}{v_0}\sinh\frac{t}{T_c},
\qquad
T_c = \sqrt{\frac{\textcolor{#7d6cc4}{h}}{g}},
\qquad
x_0 = -\frac{\textcolor{#7d6cc4}{s}}{2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x(t)} &\quad \textcolor{#3078db}{\textbf{CoM position}\text{: from the stance CoP}}
\\ \textcolor{#3078db}{x_0} &\quad \textcolor{#3078db}{\textbf{start position}\text{: half a step behind}}
\\ \textcolor{#7d6cc4}{T_c} &\quad \textcolor{#7d6cc4}{\textbf{time constant}\text{: of the pendulum}}
\\ \textcolor{#3078db}{v_0} &\quad \textcolor{#3078db}{\textbf{start speed}\text{: ends the step at plus s/2}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{CoM height}\text{: 0.62 m here}}
\\ \textcolor{#7d6cc4}{s} &\quad \textcolor{#7d6cc4}{\textbf{step length}\text{: speed times T}}
\end{aligned}
```

The sideways motion follows the same pendulum between the two feet. `gait.py` then does three things:

1. A numeric inverse kinematics puts both feet on their targets. It moves the pelvis until the CoM of the full model follows the LIP.
2. MuJoCo inverse dynamics, with contacts and joint limits off, gives the force of each joint.
3. The six base rows give the wrench of the stance foot. The joint torques follow as in Stage 6.

**Analogy (ours).** An architect draws a bridge. An engineer then checks each beam against its load.
This stage is the engineer. The LIP walk is the drawing.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.asimov_1.experiments --only e8
```

**Observe.** [`results/gait.json`](results/gait.json). CoM height 0.62 m, steps of 0.5 s (0.4 s for 0.5 m/s).
Each cell gives the largest torque of the left leg and its ratio to the MJCF limit:

| Speed (m/s) | Hip pitch | Hip roll | Hip yaw | Knee | Ankle pitch | Ankle roll | CoP inside the foot |
|---|---|---|---|---|---|---|---|
| 0.1 | 10.74 (0.239) | 31.07 (0.691) | 10.76 (0.384) | 23.68 (0.526) | 20.82 (0.52) | 5.12 (0.301) | 100 % |
| 0.2 | 14.07 (0.313) | 31.21 (0.694) | 11.37 (0.406) | 27.32 (0.607) | 23.91 (0.598) | 5.43 (0.319) | 100 % |
| 0.3 | 19.54 (0.434) | 31.56 (0.701) | 12.31 (0.44) | 31.04 (0.69) | 29.32 (0.733) | 5.92 (0.348) | 100 % |
| 0.4 | 31.86 (0.708) | 32.27 (0.717) | 14.24 (0.509) | 34.98 (0.777) | 41.44 (1.036) | 6.6 (0.388) | 96.8 % |
| 0.5 | 45.29 (1.007) | 33.56 (0.746) | 17.36 (0.62) | 45.49 (1.011) | 53.85 (1.346) | 9.72 (0.572) | 60 % |

What the table shows:

- The hip roll needs about 31 N m at every speed. It holds the body sideways over one foot. Its rated torque is 30 N m.
- The knee passes its rated 25 N m from 0.2 m/s on.
- The ankle pitch passes its MJCF limit first, at 0.4 m/s. At 0.5 m/s the hip pitch and the knee follow.
- At 0.5 m/s the full-body CoP leaves the foot in 40 % of the samples. The LIP ignores the mass of the legs.
- The largest joint speed is 6.436 rad/s (knee at 0.5 m/s), 52.5 % of its limit. Torque, not speed, limits this walk.

The flat-foot walk also needs a deep crouch. At 0.2 m/s and a CoM height of 0.62 m, the stance ankle pitch reaches -0.39 rad.
That is outside the range of -0.35 to 0.35 rad. At 0.64 m the legs cannot reach the feet (pose residual 0.198 m).
At 0.5 s per step, steps of 0.25 m are out of reach too (residual 0.208 m).

![Torque demand of the planned walk](figures/07_gait.png)

![Torque-speed limits and the walk](figures/08_torque_speed.png)

*Four poses of the planned walk at 0.4 m/s*

**Teach back.**

- Why does the hip roll load not grow with speed? It depends on the sideways sway, and the sway stays the same.
- Why does the CoP leave the foot at high speed? The swing leg swings fast. Its momentum moves the CoP that the LIP does not see.

**Gap check.**

- The plan switches feet in one instant. The analysis leaves out the samples within 15 ms of a switch.
- A real walk uses heel strike and toe-off. This plan keeps each foot flat.
- This is a plan, not a controller. Stage 9 trains the controller.

## 14. Stage 9: learning to walk with mjlab

Upstream says: train "using Isaac Lab or MJLab templates" (`README.md`, line 48).
The 25-joint MJCF fits the mjlab G1 velocity task name for name: IMU sensors, foot sites and foot geoms.
`mjlab_task.py` takes that task from mjlab 1.6.1 and changes only the robot items:

| Item | Value | Source |
|---|---|---|
| Robot | upstream `asimov_1_25dof.xml`, read from the submodule | upstream `sim-model/` |
| Gains | the template of Stage 2 | mjlab G1 rule |
| Armature, effort limit | `armature` and `actuatorfrcrange` of each MJCF joint | upstream MJCF |
| Action scale | 0.30 times effort limit over stiffness | manual |
| Commands | x -0.8 to 0.8 m/s, y -0.6 to 0.6 m/s, yaw -0.6 to 0.6 rad/s | manual |
| Fall | a tilt above 45 deg ends the episode | manual |

The PPO settings stay those of the G1 task: 24 steps per robot, 5 epochs, 4 minibatches, learning rate 1e-3.

**Analogy (ours).** A driving school uses one car model for all students.
This stage puts a new student into another car with the same pedals.

**Do.**

```bash
sbatch --export=ALL,STAGES="env train eval" slurms/asimov_1_lesson.sh
```

**Observe.** [`results/train.json`](results/train.json).
Slurm job 26173703 trained the policy on one NVIDIA L40S: 4096 robots, 3000 PPO iterations, seed 42, 1519 s.
The run log holds a median of 213291 simulation steps per second.
Slurm job 26173923 then evaluated the last checkpoint `model_2999.pt` on the same GPU type.

| PPO iteration | Mean reward | Mean episode length (steps of 20 ms, at most 1000) |
|---|---|---|
| 0 | -0.4036 | 11.9457 |
| 500 | 22.2224 | 622.11 |
| 1000 | 45.951 | 919.41 |
| 2000 | 40.9564 | 848.71 |
| 2999 | 65.5847 | 997.36 |

The evaluation runs 64 robots for 10 s in play mode (no pushes, no observation noise). Every robot gets the same command.
The speed is the mean over the second half, along the commanded axis:

| Command | Trained policy: falls | Trained policy: speed | Zero action: falls |
|---|---|---|---|
| stand | 0 of 64 | 0.0 m/s | 57 of 64 |
| forward 0.3 m/s | 0 of 64 | 0.004 m/s | 55 of 64 |
| forward 0.5 m/s | 0 of 64 | 0.4248 m/s | 61 of 64 |
| forward 0.8 m/s | 0 of 64 | 0.6952 m/s | 60 of 64 |
| backward 0.5 m/s | 0 of 64 | -0.417 m/s | 60 of 64 |
| left 0.3 m/s | 0 of 64 | 0.0 m/s | 59 of 64 |
| left 0.5 m/s | 0 of 64 | 0.3898 m/s | 59 of 64 |
| turn 0.5 rad/s | 0 of 64 | 0.3299 rad/s | 56 of 64 |

What the tables show:

- No trained robot falls. A zero action leaves the crouched home pose to the PD joints alone.
  Then 55 to 61 of 64 robots fall within 10 s.
- The policy walks forward at 0.5 and 0.8 m/s, and backward at 0.5 m/s. It reaches 83 % to 87 % of the commanded speed.
- The policy stands still for commands of 0.3 m/s. Our reading: the tracking reward is `exp(-e^2 / 0.25)`. Standing with an error of 0.3 m/s still earns 0.698 of it (test).
- The reward still grows at iteration 3000.
- The G1 task gives 20 % of its robots a forward-only command (`rel_forward_envs`). `eval_asimov.py` sets it to 0 for each fixed command.

![Training curve and velocity tracking](figures/09_training.png)

**Teach back.**

- Why does the policy stand where `kp` 65 falls (Stage 5)? The template ankle is stiffer, and the policy moves the targets.
- Why train with 4096 robots at once? PPO needs many short samples. The GPU steps all robots in parallel.

**Gap check.**

- The run uses no action delay, no motor friction and no torque-speed clip. The manual uses all three.
- The reward terms are those of the G1 task. The manual describes its own reward ([reward design](https://docs.asimov.inc/guides/locomotion-training/reinforcement-learning-reward-design)).

Drag the numbers in [`interactive_math/rl/11_tracking_rewards_multi_critic.py`](../../interactive_math/rl/11_tracking_rewards_multi_critic.py): the tracking kernel of HALO and its one-actor, many-critic advantages (third_party/ml-halo).

## 15. Scope

| Item | State |
|---|---|
| The training recipe of the manual | The manual describes it in prose only. Upstream publishes no training code or policy (`README.md`, line 109). Stage 9 uses the mjlab G1 task instead. |
| Action delay, motor friction, torque-speed clip in training | Stages 2 and 4 treat them on one joint. The task of Stage 9 leaves them out. |
| The 27-joint model | Loaded and audited in Stage 1. The experiments use the 25-joint model. |
| CAD and electrical files | The submodule skips Git LFS (`GIT_LFS_SKIP_SMUDGE=1`). The STEP files stay LFS pointers. |
| The upstream script `generate_fabrication_manifest.py` | Needs the CAD files of Git LFS. |

## 16. License

| Part | License | What this lesson does |
|---|---|---|
| Upstream hardware, CAD, electrical and model files | CERN-OHL-S-2.0 (`HARDWARE-LICENSE.txt`) | Reads the MJCF and the URDF from the submodule at run time. Copies no file. |
| Upstream software (`scripts/generate_fabrication_manifest.py`) | GPL-2.0 (`SOFTWARE-LICENSE.txt`) | Not used. |
| Manual pages | no license on the pages | Numbers of specifications only, each with its link. No text. |
| mjlab 1.6.1 | Apache-2.0 | Installed with uv. `mjlab_task.py` imports it. `actuators.py` writes two of its rules again; the file headers say which. |

Both upstream licenses are reciprocal (copyleft). So this lesson ports nothing from upstream.

## 17. API/Interface

| File | Content |
|---|---|
| `model.py` | Load the 25- and 27-joint models, joint table, manual numbers with links, `actuated()` adds PD actuators |
| `actuators.py` | Effective inertia, damping ratio, overshoot, template gains, action scale, torque-speed clip, delayed PD |
| `kinematics.py` | Planar leg, inverse kinematics, crouch, parallel ankle map, foot Jacobian, holding torques, energy check |
| `balance.py` | Critical ankle stiffness, support box, capture point, LQR on the LIP, stand and push tests |
| `gait.py` | LIP walk, pose solver, finite differences, inverse dynamics with one stance foot |
| `experiments.py` | E1 to E8; writes `results/*.json` |
| `figures.py` | Figures 02 to 09 from the results files |
| `demo.py` | MuJoCo images 01 with EGL |
| `mjlab_task.py`, `train_asimov.py`, `eval_asimov.py` | The mjlab task, its training entry point, its evaluation |
| `tests/test_asimov_1.py` | The tests |
| [`slurms/asimov_1_lesson.sh`](../../slurms/asimov_1_lesson.sh) | Stages `lesson`, `env`, `train`, `eval` |

## 18. Verification

| Check | Command | Result |
|---|---|---|
| Tests, pixi environment `pora` | `PYTHONNOUSERSITE=1 pixi run --frozen -e pora python -m pytest -q integrations/asimov_1` | 34 passed, 1 skipped (the mjlab test needs mjlab) |
| Tests, mjlab environment | `PYTHONNOUSERSITE=1 $IMV_DATA/asimov_1/venv/bin/python -m pytest -q integrations/asimov_1/tests -k "mjlab or overshoot or model_counts"` | 6 passed |
| Lesson stage of the Slurm script | `STAGES=lesson bash slurms/asimov_1_lesson.sh`, without Slurm (job `local`) | 112 s: 8 results files, 7 figures, 3 images, 33 passed, 1 skipped (one test less at that time) |
| Training | `sbatch --export=ALL,STAGES="train eval" slurms/asimov_1_lesson.sh` | Slurm 26173703: COMPLETED in 26 min 52 s on an NVIDIA L40S |
| Evaluation | `sbatch --export=ALL,STAGES=eval,RUN_DIR=... slurms/asimov_1_lesson.sh` | Slurm 26173923: COMPLETED in 89 s |

## 19. Related lessons

| Lesson | Link to this lesson |
|---|---|
| [`fundamentals/mujoco_basics`](../../fundamentals/mujoco_basics/README.md) | MuJoCo models, data and stepping |
| [`fundamentals/closed_loop`](../../fundamentals/closed_loop/README.md) | Feedback loops, gains and stability |
| [`integrations/ai4animation`](../ai4animation/README.md) | Humanoid motion from data |
| [`integrations/turtlebot3_lime`](../turtlebot3_lime/README.md) | Another full robot integration |
| [`integrations/rp1`](../rp1/README.md) | Another full robot integration |
| [`hardware/rebot_b601_dm`](../../hardware/rebot_b601_dm/README.md) | Real motors and their limits |
