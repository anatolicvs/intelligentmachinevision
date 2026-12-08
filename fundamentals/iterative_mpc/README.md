# Lesson: Iterative MPC for Path Tracking (`fundamentals/iterative_mpc/`)

Source: `mcarfagno/mpc_python`, commit `540012d` (2026-12-07), MIT license, in the submodule [`third_party/mpc_python`](https://github.com/mcarfagno/mpc_python/tree/540012dfb715142caf992abaae5271dd89d22378).
Digest of the source: `third_party/_digests/mpc_python.md`.
Lesson before this one: [`fundamentals/closed_loop/README.md`](../closed_loop/README.md), lesson 5 (linear MPC).
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of that commit.

## 1. Overview

### 1.1 One-page summary

A car must follow a path and stay inside its limits.
A model predictive controller (MPC) plans the next 5 seconds, applies the first 0.2 seconds, and plans again.
The plan is the answer of an optimization problem.
The car model is nonlinear, but a fast solver needs a linear model.
So the controller makes a linear copy of the model around a guess of the plan, and repeats that.
The name of this method is iterative MPC, or successive linearization.

Analogy (ours): you drive on a mountain road at night.
The headlights show the next 5 meters of road. You plan your steering for that part.
You turn the wheel a little, the car moves, and the headlights show a new part.
You never plan the whole trip. You plan the visible part again and again.

The lesson has seven stages. Each stage has code, a test and one measurement.

| Stage | Idea | File | Upstream |
|---|---|---|---|
| 1. Model | Four numbers describe the car. Two numbers drive it. | [`model.py`](model.py) | Notebook `1.0`, `cvxpy_mpc.py` 163-176 |
| 2. Linear copy | A straight ruler on a curve. It is right near one point. | [`model.py:75`](model.py) | Notebook `1.0`, `cvxpy_mpc.py` 156 |
| 3. One QP | Cost bowl, limit fences, one best plan. | [`controller.py:84`](controller.py) | Notebook `2.0`, `cvxpy_mpc.py` 265 |
| 4. Iteration | Guess, make linear copies, solve, repeat. | [`controller.py:211`](controller.py) | Notebook `2.1`, `cvxpy_mpc.py` 344 |
| 5. Real time | Build the problem once. Change only numbers. | [`controller.py:84`](controller.py), [`:268`](controller.py) | `cvxpy_mpc.py` 265-342 |
| 6. Corridor | An obstacle moves one wall of the lane. | [`scene.py:79`](scene.py), [`controller.py:141`](controller.py) | Notebook `3.0`, `cvxpy_mpc.py` 439 |
| 7. MuJoCo | The same controller drives a car with mass and tires. | [`mujoco_car.py`](mujoco_car.py) | `mpc_demo_mujoco.py` |

Measured on 2026-12-08, Slurm job 26171369, host `node-cf22`, AMD EPYC 9555 (section 14 has all tables):

| Question | Answer |
|---|---|
| How wrong is one linear model after 5 s of a turn? | 10.46 m at the end of the horizon. One model for each step, around the true motion: 0 m. |
| How many QPs does one cycle need from a cold start? | The plan gap falls from 0.52 m to 9.4 mm to 0.38 mm in 3 QPs. |
| How many QPs does one cycle need with a warm start? | One. Tracking error 0.0798 m with 1 QP and 0.0796 m with up to 3 QPs. |
| Does a crude model show in the tracking error? | Only a little: 0.0893 m against 0.0798 m. Feedback hides it. |
| Does it show in the plan? | Yes: median plan gap 0.85 m against 0.00002 m. Limits on the plan then act on states that do not occur. |
| How long does one cycle take? | 2.7 ms median for a period of 200 ms. The solver itself needs 0.34 ms of them. |
| What does "build once" save? | A new CVXPY problem in each cycle costs 35.4 ms. That is 13 times the 2.7 ms. |
| Does the car keep its distance to moving obstacles? | Yes: smallest free distance 0.150 m for a margin of 0.15 m. Without the corridor: -0.236 m, a collision. |
| Which price makes the soft corridor exact? | A linear price above the largest multiplier, 200.6. Then the violation is 0. |
| Does the plan hold on the MuJoCo car? | Yes: error 0.062 m when the controller tracks the rear axle, 0.093 m for the body origin. |

![One lap with moving obstacles: path, error, inputs and the time of each cycle](figures/00_demo.png)

### 1.2 Quick reference

| Component | What it does | Code | Upstream |
|---|---|---|---|
| Car data | Wheelbase, width and the limits of speed, acceleration and steering | [`model.py:20`](model.py) `Vehicle` | `config/mpc.yaml`, `model.vehicle` |
| Model | Time derivative of the state; one Euler step; a rollout | [`model.py:37`](model.py), [`:44`](model.py), [`:49`](model.py) | `cvxpy_mpc.py` 163-176 |
| Slopes | The matrices `A` and `B` of the model at one point | [`model.py:59`](model.py) `jacobians` | `cvxpy_mpc.py` 156 |
| Linear copy | `Ad`, `Bd`, `cd` of one step; exact at its point | [`model.py:75`](model.py) `linearize` | `cvxpy_mpc.py` 156-212 |
| Path | Spline through waypoints; heading and curvature from the spline | [`path.py:33`](path.py) `spline_path` | `utils.py` 6 |
| Projection | Nearest path point: distance along the path and side distance | [`path.py:57`](path.py) `project` | `utils.py` 45 |
| Reference | `N + 1` path points, one for each step of the plan | [`path.py:95`](path.py) `reference` | `utils.py` 79 |
| Ego frame | Moves the reference and the obstacle into the frame of the car | [`path.py:114`](path.py), [`:137`](path.py) | `utils.py` 151, 172 |
| Corridor | Lower and upper side bound for each step, from lane and obstacle | [`scene.py:79`](scene.py) `corridor_bounds` | `cvxpy_mpc.py` 439 |
| Sensor | Nearest obstacle inside range and field of view | [`scene.py:57`](scene.py) `detect` | `utils.py` 306 |
| Settings | Horizon, step, weights, margin, slack mode | [`controller.py:26`](controller.py) `MpcConfig` | `config/mpc.yaml`, `controller` |
| QP | CVXPY problem with parameters, built once | [`controller.py:84`](controller.py) `_build` | `cvxpy_mpc.py` 265 |
| Guess | Last plan, moved one step and set on the measured pose | [`controller.py:177`](controller.py) `initial_guess` | `cvxpy_mpc.py` 484 |
| Cycle | Guess, linear copies, QP, repeat or stop | [`controller.py:211`](controller.py) `solve` | `cvxpy_mpc.py` 344 |
| Brake | The plan when the solver finds no solution | [`controller.py:282`](controller.py) `_brake` | `cvxpy_mpc.py` 513 |
| Cost in NumPy | The QP cost for given states and inputs | [`controller.py:297`](controller.py) `objective` | Ours |
| Plan gap | Distance between the plan of the QP and the nonlinear model | [`simulate.py:81`](simulate.py) `plan_gap` | Ours |
| Loop on the model | Measure, plan, apply the first input, repeat | [`simulate.py:111`](simulate.py) `run_kinematic` | `mpc_demo_nosim.py` 210 |
| MuJoCo car | Loads the MuSHR model; reads the state; sends the commands | [`mujoco_car.py:36`](mujoco_car.py) `MushrCar` | `mpc_demo_mujoco.py` 143 |
| Loop in MuJoCo | The same cycle with delay, compensation and two speed holds | [`mujoco_car.py:85`](mujoco_car.py) `run_mujoco` | `mpc_demo_mujoco.py` 82-97, 459-475 |
| Drawing | Map with plan and corridor; camera images with overlays | [`viz.py:22`](viz.py), [`:61`](viz.py) | `mpc_demo_nosim.py` 321, `mpc_demo_mujoco.py` 149-315 |
| Experiments | E1 to E8, results file and figures | [`experiments.py`](experiments.py) | Ours |
| Demo | One lap, overview figure, animated dashboard | [`demo.py`](demo.py) | Idea: `mpc_demo_nosim.py` |

### 1.3 Source rule

Upstream has the MIT license (`third_party/mpc_python/LICENSE`, Copyright (c) 2022 mcarfagno).
We wrote each file of this lesson after we read the upstream code and its notebooks.
The lesson holds no upstream file. The formulation of the QP follows upstream.
The tests import the upstream controller from the submodule and use it as an oracle.
The MuJoCo car model stays in the submodule. Its source is `prl-mushr/mushr_mujoco_ros` (BSD-3-Clause).
Section 19 lists what is from upstream and what is ours.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| State | The four numbers that describe the car now: x, y, speed, heading. |
| Input | The two numbers that the controller chooses: acceleration and steering angle. |
| Horizon | The part of the future that one plan covers: 25 steps of 0.2 s. |
| Reference | The path points that the plan must be near, one for each step. |
| QP | Quadratic program: quadratic cost, linear limits. It has one best answer. |
| Convex | A cost shape like a bowl. Each downhill walk ends at the same lowest point. |
| Linear copy | A linear model that equals the true model at one point. The formal word is linearization. |
| Operating point | The state and the input where we make a linear copy. |
| Guess | States and inputs for the whole horizon, before the QP runs. |
| Warm start | The guess comes from the last plan. |
| Cold start | The guess is the reference with zero inputs. |
| RTI | Real-time iteration: one QP for each cycle, with a warm start (Diehl et al., 2005). |
| Plan gap | Largest distance between the QP plan and the nonlinear model with the same inputs (ours). |
| Cross-track error | Side distance from the car to the path. A positive value means: left of the path. |
| Corridor | The allowed range of the cross-track error for each step. |
| Slack | A variable that lets a bound give way for a price. |
| Multiplier | The price that the solver reports for one bound: cost saved for each meter of relief. |
| Ego frame | Coordinates with the car at the origin and its heading as the x axis. |
| DPP | The CVXPY rules for a problem with parameters. They let CVXPY compile the problem once. |

### 2.2 Symbols

| Symbol | Meaning | Value or unit | Code |
|---|---|---|---|
| $`x, y`$ | Position of the middle of the rear axle | m | `state[0]`, `state[1]` |
| $`v`$ | Speed | m/s | `state[2]` |
| $`\theta`$ | Heading | rad | `state[3]` |
| $`a`$ | Acceleration | m/s^2 | `u[0]` |
| $`\delta`$ | Steering angle of the front wheels | rad | `u[1]` |
| $`L`$ | Wheelbase | 0.2965 m | `Vehicle.wheelbase` |
| $`\Delta t`$ | Step of the plan and control period | 0.2 s | `MpcConfig.dt` |
| $`N`$ | Number of steps of one plan | 25 | `MpcConfig.horizon` |
| $`A_k, B_k, c_k`$ | Linear copy of step $`k`$ | | `linearize` |
| $`e_k`$ | Error of step $`k`$ in the frame of the path | | `controller.py:110` |
| $`Q, Q_f, R, R_d`$ | Weights of error, last error, input, input change | section 8 | `MpcConfig` |
| $`\ell_k, h_k`$ | Lower and upper bound of the corridor | m | `corridor_bounds` |
| $`s_k`$ | Slack of step $`k`$ | m | `Plan.slack` |
| $`\rho`$ | Price of the slack | 10,000 | `MpcConfig.slack_penalty` |
| $`g`$ | Plan gap | m | `plan_gap` |

## 3. Core Architecture

One control cycle. The numbers are the defaults.

```mermaid
flowchart TD
  M["Measure the state<br/>x, y, v, heading"] --> R["Reference<br/>26 path points, 0.2 s apart<br/>path.py reference"]
  R --> E["Ego frame<br/>car at the origin<br/>path.py to_ego"]
  S["Sensor<br/>nearest obstacle<br/>scene.py detect"] --> C["Corridor<br/>side bounds for 26 steps<br/>scene.py corridor_bounds"]
  E --> C
  E --> G["Guess<br/>last plan, moved one step<br/>controller.py initial_guess"]
  G --> L["25 linear copies<br/>A_k, B_k, c_k<br/>model.py linearize"]
  L --> Q["QP with OSQP<br/>179 variables, 279 limits<br/>controller.py solve"]
  C --> Q
  Q --> T{"Change below<br/>the tolerance,<br/>or last QP?"}
  T -- no --> L
  T -- yes --> U["Apply the first input<br/>a, steering angle"]
  U --> P["Car: model or MuJoCo<br/>0.2 s"]
  P --> M
  Q -. "next cycle" .-> G
```

The files and what they need:

```mermaid
flowchart LR
  model["model.py<br/>car, linear copy"] --> controller["controller.py<br/>QP, cycle"]
  scene["scene.py<br/>lane, obstacles, sensor"] --> controller
  path["path.py<br/>path, reference, frames"] --> scene
  path --> simulate["simulate.py<br/>loop on the model"]
  controller --> simulate
  simulate --> mujoco["mujoco_car.py<br/>loop in MuJoCo"]
  simulate --> experiments["experiments.py<br/>E1 to E8"]
  mujoco --> experiments
  viz["viz.py<br/>drawing"] --> experiments
  viz --> demo["demo.py"]
  simulate --> demo
```

## 4. Prerequisites

| Item | Value |
|---|---|
| Environment | The pixi environment `pora` of this repository |
| Packages | CVXPY 1.9.3, OSQP 1.1.3, Clarabel, NumPy 2.4.6, SciPy 1.17.1, MuJoCo 4.0.1, Matplotlib, Pillow |
| Submodule | `third_party/mpc_python`: the car model for stage 7 and the oracle of 5 tests |
| GPU | Only for the MuJoCo camera images (`MUJOCO_GL=egl`). The controller runs on one CPU core. |
| Knowledge | Lesson 5 of [`closed_loop`](../closed_loop/README.md): a linear MPC as a QP |

Without the submodule, 7 tests skip and stage 7 does not run. Get it with this command:

```bash
git submodule update --init third_party/mpc_python
```

## 5. Quickstart

Run each command in the root folder of the repository.

1. Run the tests (32 tests, about 15 seconds).

   ```bash
   pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc
   ```

2. Run the demo. It drives one lap with moving obstacles and saves `figures/00_demo.png`.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo
   ```

3. Add the animated dashboard, or use the MuJoCo car.

   ```bash
   pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --gif
   pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --plant mujoco --name 00_demo_mujoco
   ```

4. Run all measurements. The camera images need a GPU. Without a GPU, add `--no-render`.

   ```bash
   MUJOCO_GL=egl pixi run --frozen -e pora python -m fundamentals.iterative_mpc.experiments
   ```

5. Run everything on a compute node.

   ```bash
   tools/submit.sh slurms/iterative_mpc.sh
   ```

The animated dashboard shows what the controller thinks in each cycle:

![Dashboard: the plan (green), the corridor (purple), the sensor wedge and the inputs](figures/00_demo.gif)

Use the controller in your own code:

```python
import numpy as np
from fundamentals.iterative_mpc import path, scene
from fundamentals.iterative_mpc.controller import IterativeMpc

track = path.spline_path(scene.WAYPOINTS_X, scene.WAYPOINTS_Y)
mpc = IterativeMpc()                                   # builds the QP once
state = np.array([0.0, 0.3, 0.0, 0.0])                 # x, y, v, heading
ref_world, _ = path.reference(track, state, 1.0, mpc.horizon, mpc.dt)
ref = path.to_ego(state, ref_world)                    # the car is the origin
plan = mpc.solve(np.array([0.0, 0.0, state[2], 0.0]), ref)
a, steer = plan.u[:, 0]                                # give these to the car
```

## 6. Stage 1: the model

Four numbers describe the car: where it is, how fast it moves and where it points.
Two numbers drive it: the pedal and the steering wheel.
The model says how the four numbers change.

**Analogy (ours).** Push a shopping cart with fixed back wheels.
The back wheels cannot slide to the side. So the back of the cart moves only where the cart points.
The front wheels set how fast the cart turns. A faster cart turns faster for the same wheel angle.

**Equations.** The model is the kinematic bicycle (upstream notebook `1.0`; Kong et al., 2015).
The reference point is the middle of the rear axle. The model has no tire slip.

```math
\dot{x} = \textcolor{#3078db}{v}\cos\textcolor{#3078db}{\theta}, \qquad \dot{y} = \textcolor{#3078db}{v}\sin\textcolor{#3078db}{\theta}, \qquad \dot{v} = \textcolor{#3078db}{a}, \qquad \dot{\theta} = \frac{\textcolor{#3078db}{v}\tan\textcolor{#3078db}{\delta}}{\textcolor{#7d6cc4}{L}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speed}\text{: how fast the rear axle moves}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{heading}\text{: where the car points}}
\\ \textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: the first input}}
\\ \textcolor{#3078db}{\delta} &\quad \textcolor{#3078db}{\textbf{steering angle}\text{: the second input}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{wheelbase}\text{: distance between the two axles}}
\end{aligned}
```

The computer needs the model in steps. One forward Euler step moves the state along its derivative for one time step.

```math
\textcolor{#3078db}{x_{k+1}} = \textcolor{#3078db}{x_k} + \textcolor{#7d6cc4}{\Delta t}\; \textcolor{#7d6cc4}{f}(\textcolor{#3078db}{x_k}, \textcolor{#3078db}{u_k})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x_{k+1}} &\quad \textcolor{#3078db}{\textbf{next state}\text{: the state one step later}}
\\ \textcolor{#3078db}{x_k} &\quad \textcolor{#3078db}{\textbf{state}\text{: x, y, speed, heading at step } k}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{step}\text{: 0.2 s}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{model}\text{: the four right sides above}}
\\ \textcolor{#3078db}{u_k} &\quad \textcolor{#3078db}{\textbf{input}\text{: acceleration and steering angle}}
\end{aligned}
```

The car has limits (`config/mpc.yaml`): speed 1.5 m/s, acceleration 1.0 m/s^2, steering angle 0.38 rad.
The acceleration changes by at most 1.0 m/s^2 in one second. The steering angle changes by at most 0.52 rad in one second.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k "jacobians or euler or models_around"
```

**Observe.** Experiment E1, [`experiments.py`](experiments.py) `e1_model`.

| Quantity | Value |
|---|---:|
| Smallest turn radius of the car, `L / tan(0.38)` | 0.742 m |
| Largest curvature that the car can follow | 1.347 1/m |
| Largest curvature of the track (34.32 m long, 686 points) | 0.950 1/m |
| Largest curvature of the slalom (15.12 m long) | 1.285 1/m |
| Position error of one Euler step of 0.2 s (1 m/s, steering 0.3 rad) | 20.8 mm |
| Position error of 25 Euler steps (5 s) | 0.102 m |
| Position error of 2,500 Euler steps of 2 ms | 1.0 mm |

The track fits the car: 0.950 is below 1.347. The slalom is near the limit of the car.
The Euler error is not small: 10 cm in 5 seconds.
The controller and the plant of stages 4 to 6 use the same Euler step. So this error does not show there.
It shows in stage 7, where MuJoCo integrates the motion in steps of 0.01 s.

**Teach back.**

| Question | Answer |
|---|---|
| Why does the heading change faster at a higher speed? | The last equation has the factor `v`. A car that stands still cannot turn. |
| Which states does the position `x`, `y` influence? | None. No right side holds `x` or `y`. Test `test_jacobians_do_not_depend_on_the_position`. |
| Half the step gives which Euler error? | Half the error. Test `test_euler_error_falls_with_the_step_size`. |
| What can this model not show? | Sliding tires, motor delay, roll and pitch. Stage 7 measures some of it. |

**Gap check.**

| Gap | Fact |
|---|---|
| Rear axle | The equations hold for the middle of the rear axle. Another point moves sideways in a turn (stage 7). |
| Speed limit of the model | At a high speed the tires slip and the model fails. This lesson stays at 1.0 to 1.4 m/s. |
| Reverse | The model allows a negative speed. No test of this lesson drives backward. |

## 7. Stage 2: the linear copy

The model has `cos`, `sin` and `tan`. A QP solver accepts only linear relations between its variables.
So we replace the model by a straight version near one point.
Near that point the copy is good. Far from it the copy is wrong.

**Analogy (ours).** Put a ruler on a curved road on a map, so that it touches the road at one point.
Near the touch point the ruler and the road agree.
Twice as far from the point, the ruler is four times as far from the road.

**Equations.** The slopes of the model at the point $`(\bar{x}, \bar{u})`$ are two matrices (upstream `cvxpy_mpc.py` 156-212).
They hold only speed, heading and steering angle of the point. The position does not occur.

```math
A = \begin{bmatrix} 0 & 0 & \cos\textcolor{#3078db}{\bar\theta} & -\textcolor{#3078db}{\bar v}\sin\textcolor{#3078db}{\bar\theta}
\\ 0 & 0 & \sin\textcolor{#3078db}{\bar\theta} & \textcolor{#3078db}{\bar v}\cos\textcolor{#3078db}{\bar\theta}
\\ 0 & 0 & 0 & 0
\\ 0 & 0 & \dfrac{\tan\textcolor{#3078db}{\bar\delta}}{\textcolor{#7d6cc4}{L}} & 0 \end{bmatrix}, \qquad B = \begin{bmatrix} 0 & 0
\\ 0 & 0
\\ 1 & 0
\\ 0 & \dfrac{\textcolor{#3078db}{\bar v}}{\textcolor{#7d6cc4}{L}\cos^2\textcolor{#3078db}{\bar\delta}} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\bar\theta} &\quad \textcolor{#3078db}{\textbf{heading of the point}\text{: where the copy touches}}
\\ \textcolor{#3078db}{\bar v} &\quad \textcolor{#3078db}{\textbf{speed of the point}\text{: scales the turn terms}}
\\ \textcolor{#3078db}{\bar\delta} &\quad \textcolor{#3078db}{\textbf{steering angle of the point}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{wheelbase}\text{: 0.2965 m}}
\end{aligned}
```

The linear copy of one Euler step uses these slopes. It gives the same next state as the model at its own point.

```math
x_{k+1} \approx \textcolor{#7d6cc4}{A_k}\, x_k + \textcolor{#7d6cc4}{B_k}\, u_k + \textcolor{#7d6cc4}{c_k}, \qquad A_k = I + \Delta t\, A, \qquad B_k = \Delta t\, B, \qquad c_k = \Delta t\,\big(f(\textcolor{#3078db}{\bar{x}_k}, \textcolor{#3078db}{\bar{u}_k}) - A\,\bar{x}_k - B\,\bar{u}_k\big)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{A_k} &\quad \textcolor{#7d6cc4}{\textbf{state matrix}\text{: effect of the state now}}
\\ \textcolor{#7d6cc4}{B_k} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: effect of the input}}
\\ \textcolor{#7d6cc4}{c_k} &\quad \textcolor{#7d6cc4}{\textbf{offset}\text{: makes the copy exact at its point}}
\\ \textcolor{#3078db}{\bar{x}_k} &\quad \textcolor{#3078db}{\textbf{state of the point}\text{: from the guess, step } k}
\\ \textcolor{#3078db}{\bar{u}_k} &\quad \textcolor{#3078db}{\textbf{input of the point}\text{: from the guess, step } k}
\end{aligned}
```

A rule for the size of the error (ours). The car has the speed $`v`$. Its heading is $`\Delta\theta`$ away from the point of the copy.

```math
\textcolor{#bd601c}{\varepsilon} \approx \tfrac{1}{2}\; \textcolor{#7d6cc4}{\Delta t}\; \textcolor{#3078db}{v}\; \textcolor{#bd601c}{\Delta\theta}^{2}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{position error}\text{: of one step of the copy}}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{step}\text{: 0.2 s}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speed}\text{: of the car}}
\\ \textcolor{#bd601c}{\Delta\theta} &\quad \textcolor{#bd601c}{\textbf{heading distance}\text{: car heading minus point heading}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k "linear_model or results_file"
pixi run --frozen -e pora python -m fundamentals.iterative_mpc.experiments --only E2 --out /tmp/e2
```

**Observe.** Experiment E2. Left: one step at 1 m/s, with the copy made at heading 0.
Right: 25 steps with a steering angle of 0.25 rad, predicted by three sets of copies.

| Heading away from the point | 5 deg | 10 deg | 20 deg | 40 deg | 80 deg |
|---|---:|---:|---:|---:|---:|
| Position error of one step | 0.76 mm | 3.0 mm | 12.1 mm | 48.1 mm | 184.6 mm |

| Copies for the 25 steps | Position error after 5 s |
|---|---:|
| One copy, made at the start state | 10.46 m |
| One copy for each step, around a straight guess | 10.29 m |
| One copy for each step, around the true motion | 0.00 m |

![E2: error of one step, and three predictions of a turn](figures/01_linearization.png)

Twice the angle gives four times the error. The rule gives 12.2 mm for 20 degrees.
One copy for the whole horizon is useless in a turn: 10 m of error for 5 m of driving.
More copies do not help when the guess is wrong: 10.29 m.
Copies around the true motion have no error. So the quality of the guess decides everything.

**Teach back.**

| Question | Answer |
|---|---|
| Why does the linear copy need the offset `c_k`? | The point of the copy is not the zero state. Without `c_k` the copy is wrong at its own point. |
| Where is the copy exact? | At its point. Test `test_linear_model_is_exact_at_its_point_and_second_order_away`. |
| The plan turns by 90 degrees in 5 s. Is one copy enough? | No. The table shows 185 mm of error for each step at 80 degrees. |
| What must be true so that 25 copies predict well? | The guess must be near the motion that the car will make. |

**Gap check.**

| Gap | Fact |
|---|---|
| The rule | It is our derivation for a heading offset. Other offsets (speed, steering) add more terms. |
| Large angles | At 80 degrees the rule gives 195 mm and the measurement is 184.6 mm. The rule holds for small angles. |
| Euler first | We make the Euler step first and the linear copy second, as upstream does. |

## 8. Stage 3: one quadratic program

With linear copies, the plan for 5 seconds is one QP.
The cost says what a good plan is: near the path, at the right speed, with calm inputs.
The limits say what the car can do.

**Analogy (ours).** The cost is a bowl. The limits are fences in the bowl.
The solver puts a ball into the bowl. The ball rolls to the lowest point inside the fences.
A bowl has one lowest point. So the solver finds the same answer each time, from each start.

**Equations.** The error of step $`k`$ lives in the frame of the reference point (upstream `cvxpy_mpc.py` 214).
Its first entry points along the path. Its second entry points to the left of the path.

```math
\textcolor{#bd601c}{e_k} = \begin{bmatrix} \;\;\cos\textcolor{#168874}{\theta^r_k}\,(\textcolor{#3078db}{x_k} - \textcolor{#168874}{x^r_k}) + \sin\textcolor{#168874}{\theta^r_k}\,(y_k - y^r_k)
\\ -\sin\textcolor{#168874}{\theta^r_k}\,(\textcolor{#3078db}{x_k} - \textcolor{#168874}{x^r_k}) + \cos\textcolor{#168874}{\theta^r_k}\,(y_k - y^r_k)
\\ v_k - v^r_k
\\ \theta_k - \theta^r_k \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e_k} &\quad \textcolor{#bd601c}{\textbf{error}\text{: along, cross, speed, heading}}
\\ \textcolor{#168874}{\theta^r_k} &\quad \textcolor{#168874}{\textbf{reference heading}\text{: direction of the path at step } k}
\\ \textcolor{#3078db}{x_k} &\quad \textcolor{#3078db}{\textbf{planned position}\text{: a variable of the QP}}
\\ \textcolor{#168874}{x^r_k} &\quad \textcolor{#168874}{\textbf{reference position}\text{: the path point of step } k}
\end{aligned}
```

The reference is a set of numbers, not a variable. So the error is linear in the plan, and the cost is quadratic.
The cost adds the errors, the inputs and the changes of the inputs (upstream `cvxpy_mpc.py` 265-342).

```math
\min_{x,\,u}\;\; \sum_{k=1}^{N-1} \textcolor{#bd601c}{e_k}^{\top} \textcolor{#c05192}{Q}\, \textcolor{#bd601c}{e_k} \;+\; e_N^{\top} Q_f\, e_N \;+\; \sum_{k=0}^{N-1} \textcolor{#3078db}{u_k}^{\top} \textcolor{#c05192}{R}\, \textcolor{#3078db}{u_k} \;+\; \sum_{k=0}^{N-1} \textcolor{#3078db}{\Delta u_k}^{\top} \textcolor{#c05192}{R_d}\, \textcolor{#3078db}{\Delta u_k}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e_k} &\quad \textcolor{#bd601c}{\textbf{error}\text{: plan against reference at step } k}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{error weights}\text{: 10, 50, 30, 30}}
\\ \textcolor{#3078db}{u_k} &\quad \textcolor{#3078db}{\textbf{input}\text{: acceleration and steering angle}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input weights}\text{: 10, 10}}
\\ \textcolor{#3078db}{\Delta u_k} &\quad \textcolor{#3078db}{\textbf{input change}\text{: } u_k - u_{k-1}}
\\ \textcolor{#c05192}{R_d} &\quad \textcolor{#c05192}{\textbf{change weights}\text{: 10, 10}}
\end{aligned}
```

The weight of the cross-track error is the largest: 50. The last step has its own weights $`Q_f`$, here equal to $`Q`$.
The change of the first step counts from the input that the car has now: $`\Delta u_0 = u_0 - u_{\text{last}}`$.
The limits of the QP:

```math
\begin{aligned} x_0 &= \textcolor{#168874}{x_{\text{meas}}}, \qquad x_{k+1} = A_k x_k + B_k u_k + c_k
\\ |v_k| &\le \textcolor{#7d6cc4}{v_{\max}} \;\; (k \ge 1), \qquad |a_k| \le \textcolor{#7d6cc4}{a_{\max}}, \qquad |\delta_k| \le \textcolor{#7d6cc4}{\delta_{\max}}
\\ |\Delta a_k| &\le \textcolor{#7d6cc4}{\dot{a}_{\max}}\,\Delta t, \qquad |\Delta \delta_k| \le \textcolor{#7d6cc4}{\dot{\delta}_{\max}}\,\Delta t \end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{x_{\text{meas}}} &\quad \textcolor{#168874}{\textbf{measured state}\text{: the plan starts here}}
\\ \textcolor{#7d6cc4}{v_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{speed limit}\text{: 1.5 m/s}}
\\ \textcolor{#7d6cc4}{a_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{acceleration limit}\text{: 1.0 m/s}^2}
\\ \textcolor{#7d6cc4}{\delta_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{steering limit}\text{: 0.38 rad}}
\\ \textcolor{#7d6cc4}{\dot{a}_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{acceleration rate limit}\text{: 1.0 m/s}^3}
\\ \textcolor{#7d6cc4}{\dot{\delta}_{\max}} &\quad \textcolor{#7d6cc4}{\textbf{steering rate limit}\text{: 0.52 rad/s}}
\end{aligned}
```

Change the weights and the horizon of a linear MPC by hand in [`interactive_math/robotics/16_mpc.py`](../../interactive_math/robotics/16_mpc.py).

The controller plans in the ego frame (upstream notebook `2.2`, `utils.py` 79).
There the measured state is `[0, 0, v, 0]`, and the reference heading starts between -180 and 180 degrees.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k "objective or solvers or limits or frames or upstream_controller"
```

**Observe.** The problem has 179 variables, 914 parameter numbers and 279 limit rows (E5).
Our NumPy function `objective` gives the same cost as CVXPY (test `test_objective_equals_the_value_of_cvxpy`).
OSQP and Clarabel give the same plan to 0.0001 (test `test_two_solvers_agree`).
Our plan equals the upstream plan to 0.0001 for three cycles (test `test_matches_the_upstream_controller`).

Experiment E8 drives the lap in four setups. The path heading goes from 66 to -228 degrees.

| Frame of the QP | Heading that the controller gets | Lap time | Tracking error RMS | Largest heading error |
|---|---|---:|---:|---:|
| Ego | Without jumps | 35.6 s | 0.0798 m | 27.7 deg |
| Ego | From a compass: -180 to 180 deg | 35.6 s | 0.0798 m | 27.7 deg |
| World | Without jumps | 35.6 s | 0.0798 m | 27.7 deg |
| World | From a compass: -180 to 180 deg | 40.6 s | 0.2483 m | 173.1 deg |

The ego frame and the world frame give the same lap. The solve time is also the same: 3.2 ms.
The difference is the heading. The path passes -180 degrees at 25.9 m and at 33.8 m.
There a compass jumps to +180 degrees. In the world frame the heading error then reads 360 degrees.
In the ego frame the car heading is always 0, so no jump can occur.

**Teach back.**

| Question | Answer |
|---|---|
| Why is the error in the frame of the path and not in x and y? | Then one weight acts on the side distance and another on the progress. |
| Why does the cost hold the change of the input? | It makes the steering calm. The rate limit also needs this difference. |
| Why does the speed limit start at step 1? | The plan cannot change step 0. A measured speed above the limit must not break the QP. |
| Why is the reference a parameter and not a variable? | A product of two variables is not quadratic. A number times a variable is linear. |

**Gap check.**

| Gap | Fact |
|---|---|
| Speed above the limit | Upstream limits step 0 too (`cvxpy_mpc.py` 332). At 1.51 m/s its QP fails and it brakes. Test `test_speed_above_the_limit`. |
| No stability proof | The QP has no end set and no end cost from theory. Stability comes from tuning. |
| Reference speed | The reference moves at the target speed, also when the car is slow. |
| Tolerance | OSQP stops at a relative tolerance of 0.001. Two runs agree only from the same solver state. Use `reset()`. |

## 9. Stage 4: the iteration

The QP needs linear copies. The copies need a guess of the plan. The plan is what we want to compute.
The way out: guess, make the copies, solve, and take the answer as the next guess.
After some rounds the plan and the guess agree. Then the copies are right where the plan is.

**Analogy (ours).** One sheet of an atlas shows the round Earth as flat. It is right near its center.
You plan a long route with 25 sheets, each one around the place where you expect to be.
You draw the route. It leaves the centers of some sheets.
You move each sheet to the route and draw again. Soon the route stays in the centers.

**Procedure.** One cycle, [`controller.py:211`](controller.py) (upstream `cvxpy_mpc.py` 344-412):

1. Take the guess: states and inputs for 25 steps.
2. Make one linear copy for each step of the guess.
3. Solve the QP.
4. Compute the largest state change between the answer and the guess.
5. If the change is below the tolerance, or the QP count is at its limit, stop.
6. Take the answer as the new guess and go to step 2.

The guess of the first cycle is the reference with zero inputs: a cold start.
Each later cycle starts from the last plan, moved one step forward: a warm start.
One QP for each cycle with a warm start is the real-time iteration of Diehl et al. (2005).
Upstream uses this as its default (`max_iter = 1`) and names the source in a comment (`cvxpy_mpc.py` 372-388).

A number for the quality of a plan (ours). The QP predicts positions with the linear copies.
The nonlinear model gives the true positions for the same inputs.

```math
\textcolor{#bd601c}{g} = \max_{k}\; \big\lVert\, \textcolor{#3078db}{p^{\text{QP}}_k} - \textcolor{#7d6cc4}{p^{\text{model}}_k} \,\big\rVert
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{g} &\quad \textcolor{#bd601c}{\textbf{plan gap}\text{: 0 means the copies told the truth}}
\\ \textcolor{#3078db}{p^{\text{QP}}_k} &\quad \textcolor{#3078db}{\textbf{planned position}\text{: what the QP expects}}
\\ \textcolor{#7d6cc4}{p^{\text{model}}_k} &\quad \textcolor{#7d6cc4}{\textbf{model position}\text{: nonlinear model, same inputs}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k "shrinks or warm_start or feedback or slalom"
pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --no-obstacles --mode current
pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --no-obstacles --max-iter 3
```

**Observe.** Experiment E3: one cycle from a cold start.
The car is 0.3 m beside the path and 25 degrees off, 1 m before the sharpest turn.

| QPs in the cycle | Change against the guess | Plan gap | Cost that the QP expects | Cost with the nonlinear model |
|---:|---:|---:|---:|---:|
| 1 | 0.553 m | 0.519 m | 144.7 | 231.0 |
| 2 | 0.117 m | 9.4 mm | 128.2 | 127.5 |
| 3 | 0.015 m | 0.38 mm | 127.3 | 127.3 |
| 4 | 0.0022 m | 0.0056 mm | 127.3 | 127.3 |

![E3: what the QP expects against what the car would do, and the fall of the plan gap](figures/02_iterations.png)

The first QP is too hopeful. It expects a cost of 144.7. Its inputs give 231.0 on the nonlinear model.
Each further QP divides the plan gap by more than 20. After three QPs the expectation is true.

Experiment E4: full runs on the model itself. The plant and the model of the controller are the same equations.
So each difference comes from the choice of the linear copies.

Track, 1.0 m/s:

| Linear copies | Lap time | Error RMS | QPs for each cycle | Cycle, median | Plan gap, median | Cycles with a gap above 1 cm |
|---|---:|---:|---:|---:|---:|---:|
| One copy from the current state | 39.0 s | 0.0893 m | 1 | 3.0 ms | 0.846 m | 100 % |
| Cold start, 1 QP | 35.8 s | 0.0816 m | 1 | 3.2 ms | 6.2 mm | 31 % |
| Warm start, 1 QP (real-time iteration) | 35.6 s | 0.0798 m | 1 | 3.2 ms | 0.02 mm | 3.4 % |
| Warm start, at most 3 QPs | 35.8 s | 0.0796 m | 1.65 | 6.0 ms | 0.0001 mm | 0 % |
| Warm start, until converged | 35.8 s | 0.0796 m | 2.12 | 6.0 ms | 0.00001 mm | 0 % |

Slalom, 1.4 m/s:

| Linear copies | Run time | Error RMS | QPs for each cycle | Plan gap, median | Cycles with a gap above 1 cm |
|---|---:|---:|---:|---:|---:|
| One copy from the current state | 13.4 s | 0.0351 m | 1 | 0.986 m | 90 % |
| Cold start, 1 QP | 12.4 s | 0.0249 m | 1 | 29.3 mm | 79 % |
| Warm start, 1 QP (real-time iteration) | 12.4 s | 0.0249 m | 1 | 0.05 mm | 11 % |
| Warm start, at most 3 QPs | 12.4 s | 0.0249 m | 1.79 | 0.0002 mm | 6.5 % |
| Warm start, until converged | 12.4 s | 0.0250 m | 2.71 | 0.00002 mm | 4.8 % |

![E4: driven paths and the plan gap of each cycle](figures/03_closed_loop.png)

Three facts:

1. The tracking error is a weak test. The crude controller follows the track with 0.089 m against 0.080 m.
   The controller plans again each 0.2 s and uses only the first input. Feedback repairs most of a bad plan.
2. The plan gap is a strong test. It differs by a factor of 40,000 between the first row and the third row.
   Each limit on a planned state acts on the plan. With a gap of 0.85 m, such a limit acts on a state that never occurs.
   The plans of the crude controller leave the lane by up to 0.33 m. Its lap takes 39.0 s against 35.6 s.
3. More QPs for each cycle buy almost nothing here. The error stays at 0.080 m and the cycle time doubles.
   Upstream says the same in a comment (`cvxpy_mpc.py` 388). The warm start already holds the result of the last cycles.

**Teach back.**

| Question | Answer |
|---|---|
| Why is one QP enough with a warm start? | The last plan, moved one step, is almost the new plan. So the copies sit at the right places. |
| When is one QP not enough? | After a jump: the first cycle, a new obstacle, a new target. Row 1 of E3 shows it. |
| Why does the crude controller still follow the path? | It plans again each 0.2 s. Only the first input reaches the car. |
| Why is the plan gap important when the tracking is fine? | The corridor of stage 6 limits planned states. A wrong plan makes these limits useless. |
| The largest gap of the warm start is 3.0 m on the track. Where? | In the first cycle. The cold start guesses 1 m/s, and the car stands still. |

**Gap check.**

| Gap | Fact |
|---|---|
| No convergence proof | This loop has no step size control. It can fail for a bad guess. No run of this lesson did. |
| Plan gap | It is our number. It compares with the model of the controller, not with a real car. |
| Jumps | With 1 QP, a cycle after a jump has a poor plan. On the slalom, 11 % of the cycles have a gap above 1 cm. |
| Same plant | In E4 the plant is the model. Stage 7 uses another plant. |

## 10. Stage 5: real time

A plan that arrives late is useless. The control period is 200 ms, so one cycle must be much shorter.
Two ideas make the cycle short: build the problem once, and start the solver from its last answer.

**Analogy (ours).** A tax form has fixed text and empty fields.
The office designs and prints the form once. Each year you only write new numbers into the fields.
CVXPY parameters are the fields. The problem structure is the printed form.

**Method.** [`controller.py:84`](controller.py) builds one CVXPY problem. It holds 914 parameter numbers:
the measured state, the last input, 25 linear copies, the reference and the corridor.
A cycle writes new numbers into the parameters and calls `solve` (upstream does the same, `cvxpy_mpc.py` 265-342).

CVXPY compiles a problem once when it follows the DPP rules (CVXPY documentation, "Disciplined Parametrized Programming").
One rule: a parameter must not multiply another parameter. The cost uses this form to stay inside the rules:

```python
cost = cp.sum_squares(q @ error[:, 1:N])     # q = sqrt(Q); equals the sum of e' Q e
```

OSQP starts each QP from the answer of the last one (`warm_start`).
`reset()` makes the next QP start from zero, so that a run does not depend on earlier runs.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k "dpp or repeats"
pixi run --frozen -e pora python -m fundamentals.iterative_mpc.experiments --only E5 --out /tmp/e5
```

**Observe.** Experiment E5, one CPU core of an AMD EPYC 9555. Times depend on the machine.

| Step | Ours | Upstream |
|---|---:|---:|
| Build the CVXPY expressions | 3.2 ms | not measured |
| First `solve`: CVXPY compiles the problem | 34.0 ms | 316.7 ms |
| Each later cycle, median | 2.73 ms | 4.17 ms |
| Part of it inside OSQP | 0.34 ms | 0.46 ms |
| New problem in each cycle (no reuse), median | 35.4 ms | not measured |
| Control period | 200 ms | 200 ms |
| Variables, limit rows | 179, 279 | 180, 280 |

One cycle uses 1.4 % of the control period. A new problem in each cycle costs 13 times more.
The solver needs only 0.34 ms of the 2.73 ms. The other 88 % is Python: CVXPY fills the parameters and maps them.
Our problem compiles 9 times faster than upstream: we write the cost with whole arrays, upstream sums over the steps.
The demo figure in section 1.1 shows the time of each cycle of a lap against the period.

On an older CPU (Intel Xeon Silver 4114) the same cycle took 9.6 ms and the first `solve` 102 ms.
That run is not in the results file.

**Teach back.**

| Question | Answer |
|---|---|
| What changes between two cycles: the structure or the numbers? | Only the numbers. The horizon, the limits and the cost form stay. |
| Why is the first cycle slow? | CVXPY turns the problem into the matrix form of the solver. It does this once. |
| Where does the time go after that? | 88 % is Python around the solver. A faster solver would save little. |
| What must the car do during the first 34 ms? | Nothing special: 34 ms is still below the period of 200 ms. |

**Gap check.**

| Gap | Fact |
|---|---|
| No deadline | Nothing stops a slow cycle. The largest cycle of a lap with obstacles took 60 ms (E6). |
| Python | The cycle time is Python time. Code generation (for example CVXPYgen) removes it. This lesson did not test that. |
| One machine | We measured one node. Take the ratios, not the milliseconds. |
| No hardware target | A small car computer is slower. The lesson has no number for it. |

## 11. Stage 6: the corridor

An obstacle is a circle. "Stay out of a circle" is not a convex limit.
The lesson follows upstream and turns the obstacle into a limit that the QP accepts.
For each step of the plan, the obstacle closes one side of the lane.

**Analogy (ours).** A bowling lane has two bumpers. A cone stands on the lane.
For the part of the lane beside the cone, one bumper moves in, past the cone.
The ball then has a narrow but free way. A slack is a rubber bumper: it gives way a little, for a fee.

**Method.** [`scene.py:79`](scene.py) (upstream `cvxpy_mpc.py` 439-482):

1. Predict the obstacle for each step with a constant velocity.
2. Look at the obstacle from reference point `k`: how far ahead, how far to the left.
3. If it is less than `radius + clearance` ahead or behind, it is "beside" step `k`.
4. An obstacle on the right of the path, or on it, raises the lower bound. The car passes on the left.
5. An obstacle on the left lowers the upper bound. The car passes on the right.

The clearance is half the car width plus the safety margin: 0.08 m + 0.15 m.
Without an obstacle the corridor is the lane: 0.80 m minus the clearance on each side.
The QP limits the cross-track error of each step. A slack lets the limit give way.

```math
\textcolor{#7d6cc4}{\ell_k} - \textcolor{#bd601c}{s_k} \;\le\; \textcolor{#bd601c}{e^{\text{cross}}_k} \;\le\; \textcolor{#7d6cc4}{h_k} + \textcolor{#bd601c}{s_k}, \qquad s_k \ge 0, \qquad \text{cost} \mathrel{+}= \textcolor{#c05192}{\rho} \sum_{k=1}^{N} s_k
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\ell_k} &\quad \textcolor{#7d6cc4}{\textbf{lower bound}\text{: right wall of the corridor}}
\\ \textcolor{#bd601c}{s_k} &\quad \textcolor{#bd601c}{\textbf{slack}\text{: how far the plan leaves the corridor}}
\\ \textcolor{#bd601c}{e^{\text{cross}}_k} &\quad \textcolor{#bd601c}{\textbf{cross-track error}\text{: side distance to the path}}
\\ \textcolor{#7d6cc4}{h_k} &\quad \textcolor{#7d6cc4}{\textbf{upper bound}\text{: left wall of the corridor}}
\\ \textcolor{#c05192}{\rho} &\quad \textcolor{#c05192}{\textbf{price}\text{: cost of one meter of slack}}
\end{aligned}
```

The price is linear in the slack, not quadratic. A linear price is exact above a threshold
(Nocedal and Wright, "Numerical Optimization", theorem 17.3; Kerrigan and Maciejowski, 2000).

```math
\textcolor{#c05192}{\rho} \;>\; \max_k\, |\textcolor{#c05192}{\lambda_k}| \quad\Longrightarrow\quad s_k = 0 \;\text{ whenever the hard problem has a solution}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\rho} &\quad \textcolor{#c05192}{\textbf{price}\text{: of the slack}}
\\ \textcolor{#c05192}{\lambda_k} &\quad \textcolor{#c05192}{\textbf{multiplier}\text{: price of bound } k \text{ in the hard problem}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k "corridor or sensor or blocked or price or margin"
pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --gif
```

**Observe.** Experiment E6: laps with the three obstacles of `config/simulation.yaml` (radius 0.3 to 0.5 m).

| Run | Lap time | Error RMS | Largest slack of a plan | Smallest free distance | Largest cycle |
|---|---:|---:|---:|---:|---:|
| No obstacles | 35.6 s | 0.0798 m | 0.000 m | no obstacle | 4.5 ms |
| Obstacles stand still | 35.6 s | 0.1572 m | 0.005 m | 0.153 m | 60.5 ms |
| Obstacles move (0.10 to 0.25 m/s) | 35.8 s | 0.1538 m | 0.005 m | 0.150 m | 14.1 ms |
| Obstacles move, one copy from the current state | 39.0 s | 0.1586 m | 0.903 m | 0.133 m | 37.4 ms |
| Obstacles move, the controller does not get them | 35.6 s | 0.0798 m | 0.000 m | -0.236 m | 4.5 ms |

![E6: one moment of the lap with moving obstacles, drawn like the upstream dashboard](figures/04_corridor.png)

The free distance is the gap between the side of the car and the edge of the obstacle.
The car keeps 0.150 m. The margin of the plan is 0.15 m.
The tracking error doubles, and that is correct: the car leaves the path to pass.
Without the corridor the same lap drives 0.236 m into an obstacle.
The crude controller keeps only 0.133 m. Its plans are wrong by 0.95 m (median), so its corridor limits act on wrong states.

One cycle with an obstacle beside a straight path, solved with Clarabel.
The hard problem (no slack) has a largest multiplier of 200.6.

| Price / largest multiplier | 0.1 | 0.5 | 0.9 | 1.1 | 2 | 10 |
|---|---:|---:|---:|---:|---:|---:|
| Violation with a linear price | 195 mm | 22.4 mm | 9.7 mm | 0.0 mm | 0.0 mm | 0.0 mm |
| Violation with a quadratic price | 241 mm | 158 mm | 121 mm | 110 mm | 79 mm | 30 mm |

![E6: corridor violation against the price of the slack](figures/05_exact_penalty.png)

Above the multiplier, the linear price gives the plan of the hard problem: violation 0.
A quadratic price always leaves a violation, at each price of the table.
The default price is 10,000. That is 50 times the multiplier of this case, and the violation is 0.

An obstacle that fills the lane: the lower bound is 0.73 m and the upper bound is 0.57 m. No state fits.

| Corridor | Solver status | Plan |
|---|---|---|
| Hard (no slack) | `infeasible` | Brake: acceleration -1.0 m/s^2, steering 0 |
| Soft (default) | `optimal` | Leaves the corridor by 0.106 m |

**Teach back.**

| Question | Answer |
|---|---|
| Why a corridor and not "distance to the circle is above r"? | The outside of a circle is not convex. A range of the side distance is. |
| Why does the tracking error grow with obstacles? | The car must leave the path to pass. The error measures the distance to the path. |
| Why a slack at all? | A new obstacle can make the hard problem impossible. Then the solver returns no plan. |
| Why a linear price? | Above the largest multiplier it changes nothing when the hard problem has a solution. |
| What does the soft plan do in a blocked lane? | It goes on with the smallest violation. A real car needs a stop rule here. |

**Gap check.**

| Gap | Fact |
|---|---|
| One obstacle | The corridor uses only the nearest obstacle that the sensor sees. |
| Side choice | The rule "right or on the path: pass left" never changes. It does not look for the shorter way. |
| Straight-path picture | The rule measures along the path as if it were straight near the obstacle (upstream comment, `cvxpy_mpc.py` 462-465). |
| Blocked lane | The soft QP drives into the margin. No part of this lesson stops the car. |
| Perfect sensor | The sensor gives the true position and velocity. No noise. |

## 12. Stage 7: the MuJoCo car

Up to here the car was the model itself. A real car has mass, tires with grip, a motor and a steering servo.
MuJoCo simulates such a car. The controller stays the same and now meets a plant that it does not know exactly.

**Analogy (ours).** A pilot trains in a flight simulator before the first real flight.
The simulator is not the plane. But it is a second opinion that does not share the errors of the pilot's own notes.

**Method.** The car is the MuSHR model of upstream (`models/mushr/mush_nano.xml`). It has two commands:
a target for the steering angle and a target for the wheel speed (upstream `mpc_demo_mujoco.py` 459-475).
The controller gives an acceleration. The loop adds it up to a speed target.
[`mujoco_car.py:85`](mujoco_car.py) runs the physics with 0.01 s steps and the controller each 0.2 s.
Both run in one loop with a fixed order.
Upstream runs the controller in a thread against the wall clock. Our loop gives the same numbers in each run.

A real controller needs time to compute. The input then starts late.
The fix of upstream (`mpc_demo_mujoco.py` 82-97): plan from the state that the car will have when the input starts.

```math
\textcolor{#3078db}{\hat{x}} = \textcolor{#168874}{x_{\text{meas}}} + \textcolor{#7d6cc4}{\tau}\; f(x_{\text{meas}},\, \textcolor{#3078db}{u_{\text{prev}}})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\hat{x}} &\quad \textcolor{#3078db}{\textbf{predicted state}\text{: where the plan starts}}
\\ \textcolor{#168874}{x_{\text{meas}}} &\quad \textcolor{#168874}{\textbf{measured state}\text{: at the start of the cycle}}
\\ \textcolor{#7d6cc4}{\tau} &\quad \textcolor{#7d6cc4}{\textbf{delay}\text{: time until the new input acts}}
\\ \textcolor{#3078db}{u_{\text{prev}}} &\quad \textcolor{#3078db}{\textbf{old input}\text{: it still acts for the delay}}
\end{aligned}
```

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc -k mujoco
pixi run --frozen -e pora python -m fundamentals.iterative_mpc.demo --plant mujoco --name 00_demo_mujoco
```

**Observe.** Experiment E7. All laps use the settings of the upstream MuJoCo demo (`mpc_demo_mujoco.py` 348-358).
The horizon is 4.0 s. The error weights are 1, 50, 10, 20.

First, the car without the controller: a constant speed target of 1.0 m/s and a constant steering target.

| Steering target | Steering joint | Speed after 3 s | Turn rate, MuJoCo | Turn rate, model | Side speed of the body origin | Turn rate x 0.158 m |
|---:|---:|---:|---:|---:|---:|---:|
| 0.10 rad | 0.100 rad | 0.963 m/s | 0.328 rad/s | 0.331 rad/s | 0.052 m/s | 0.052 m/s |
| 0.20 rad | 0.200 rad | 0.963 m/s | 0.654 rad/s | 0.663 rad/s | 0.104 m/s | 0.103 m/s |
| 0.38 rad | 0.365 rad | 0.963 m/s | 1.138 rad/s | 1.260 rad/s | 0.183 m/s | 0.180 m/s |

The car reaches 63 % of the speed target after 0.31 s. The steering joint needs 0.01 s.
The turn rate fits the bicycle model within 1.3 % up to 0.2 rad.
At 0.38 rad the joint stops at 0.365 rad, and the turn rate is 10 % below the model.
The body origin moves sideways in a turn. The side speed equals the turn rate times 0.158 m.
So the body origin is 0.158 m ahead of the rear axle. The bicycle model describes the rear axle.

Second, laps. The tracked point is the point of the car that the controller gets as its position.

| Run | Lap time | Error RMS of the tracked point | Median error of the one-step prediction |
|---|---:|---:|---:|
| Plant is the bicycle model | 36.2 s | 0.0786 m | 0 (same equations) |
| MuJoCo, tracked point: body origin (as upstream, `mpc_demo_mujoco.py` 143) | 35.4 s | 0.0931 m | 9.9 mm |
| MuJoCo, tracked point: rear axle | 36.0 s | 0.0619 m | 3.8 mm |
| MuJoCo, rear axle, moving obstacles | 36.0 s | 0.1555 m | 5.0 mm |

The model predicts the rear axle 2.6 times better than the body origin.
The error of one step is 3.8 mm against 9.9 mm.
The tracking error falls from 0.093 m to 0.062 m.
With obstacles the smallest free distance is 0.131 m. The margin of the plan is 0.15 m. The largest slack is 0.027 m.
The MuJoCo laps and the lap on the model differ in more than the plant. So we do not rank them.

Third, a delay between the measurement and the new input (rear axle, no obstacles).

| Delay | Heading error RMS, with compensation | Without | Tracking error RMS, with compensation | Without |
|---:|---:|---:|---:|---:|
| 0 ms | 5.19 deg | 5.19 deg | 0.0619 m | 0.0619 m |
| 40 ms | 5.23 deg | 5.63 deg | 0.0624 m | 0.0616 m |
| 100 ms | 5.36 deg | 6.63 deg | 0.0632 m | 0.0689 m |
| 180 ms | 5.62 deg | 9.79 deg | 0.0643 m | 0.0958 m |

![E7: driven paths, the tracked point, and the effect of the delay](figures/06_mujoco.png)

A delay of 40 ms costs almost nothing. Without the compensation, a delay of 180 ms almost doubles the heading error.
With the compensation the heading error grows by 8 %.
Our cycle time is 3 ms. So this car does not need the compensation with this controller on this computer.

Fourth, how the loop holds the speed target between two cycles (upstream `mpc_demo_mujoco.py` 459-475).

| Speed target between two cycles | Tracking error RMS | Largest speed | Largest drive force |
|---|---:|---:|---:|
| Ramp: grows in each physics step | 0.0619 m | 1.159 m/s | 42.1 N |
| Step: jumps once for each cycle | 0.0617 m | 1.078 m/s | 46.7 N |

The tracking is the same. The ramp needs 10 % less peak force.

![E7: six camera images of the lap with moving obstacles, 0.8 s apart](figures/07_mujoco_strip.png)

The camera images show what upstream draws into the scene.
The path is blue and the lane edges are white. The driven trail is red.
The green dots are the plan of the cycle. The red spheres are the obstacles.

![E7: the MuJoCo car passes two moving obstacles, at twice the real speed](figures/08_mujoco_obstacle.gif)

**Teach back.**

| Question | Answer |
|---|---|
| Why does the body origin track worse than the rear axle? | The model has no side motion. The body origin has one in each turn. |
| Why does the steering command hold between cycles, and the speed target ramp? | The steering angle is an input of the model. The acceleration is the slope of the speed. |
| What does the delay compensation need? | The model, the old input and the size of the delay. |
| The free distance is 0.131 m, not 0.15 m. Why? | The plan uses the bicycle model. The MuJoCo car does not follow it exactly. |

**Gap check.**

| Gap | Fact |
|---|---|
| Not a real car | MuJoCo is a second model. It has no sensor noise, no battery sag and no network delay. |
| Perfect state | The controller reads the true state from the simulation. A real car needs an estimator. |
| Delay stand-in | The delay is a number that we set. The lesson does not run the controller in its own thread. |
| Steering limit | The joint stops at 0.365 rad. The QP still plans with 0.38 rad. |
| Margin | With model error the car comes closer than the margin. Size the margin from such a test. |

## 13. How upstream explains and shows the controller

The source repository teaches with a small set of devices. This lesson keeps each one.

| Device of upstream | Where | What it teaches | In this lesson |
|---|---|---|---|
| Notebook ladder: one change for each notebook | `notebooks/1.0` to `3.1` | The order: model, base MPC, iteration, ego frame, short form, track limits | Stages 1 to 6, one test and one experiment for each step |
| Long comments at the hard places | `cvxpy_mpc.py` 372-388, 462-465 | Why one linear copy fails; what the corridor assumes | Formula cards, "Teach back" and "Gap check" tables |
| Two demos, one controller | `mpc_demo_nosim.py`, `mpc_demo_mujoco.py` | The controller does not depend on the plant | `run_kinematic` and `run_mujoco` share `plan_inputs` |
| Dashboard | `mpc_demo_nosim.py` 321 | Plan, corridor, sensor wedge, trail, three input plots with limits | `demo.py --gif`, figure 04 |
| Overlays in the 3D scene | `mpc_demo_mujoco.py` 149-315 | The plan as dots on the floor, in front of the car | `viz.Recorder`, figures 07 and 08 |
| Showcase table of six animations | `README.md` 16-33 | Three cases (free, static, moving) on two plants | Tables of E6 and E7 with numbers |
| One YAML file for each concern | `config/mpc.yaml`, `config/simulation.yaml` | Each number has one place and one comment | `Vehicle`, `MpcConfig`, `scene.py` constants |
| A printed message on failure | `cvxpy_mpc.py` 513 | The controller must do something when the solver fails | `Plan.ok`, `Plan.status`, the brake plan |

What this lesson adds to the teaching: numbers. Upstream shows that the method works.
The experiments say how wrong a crude model is, how fast the iteration converges, and what each part costs.

## 14. Measured results

All numbers come from [`figures/iterative_mpc_results.json`](figures/iterative_mpc_results.json).
Slurm job 26171369 wrote it on 2026-12-08 in 30 seconds (host `node-cf22`, AMD EPYC 9555, one core).
The sections of the stages show the tables. This table maps them.

| Experiment | Question | Key in the results file | Stage | Figure |
|---|---|---|---|---|
| E1 | Does the model fit the track, and how large is the Euler error? | `E1_model` | 1 | none |
| E2 | How wrong is a linear copy away from its point? | `E2_linearization` | 2 | `01_linearization.png` |
| E3 | What does each further QP add in one cycle? | `E3_iterations` | 4 | `02_iterations.png` |
| E4 | Which choice of copies drives well, and at what cost? | `E4_closed_loop` | 4 | `03_closed_loop.png` |
| E5 | What does "build once" save? | `E5_build_once` | 5 | none |
| E6 | Does the corridor keep the distance? When is the slack exact? | `E6_corridor` | 6 | `04_corridor.png`, `05_exact_penalty.png` |
| E7 | Does the controller hold on another plant? | `E7_mujoco` | 7 | `06_mujoco.png`, `07_mujoco_strip.png`, `08_mujoco_obstacle.gif` |
| E8 | Does the frame of the QP change the result? | `E8_frames` | 3 | none |

Each number of the results file repeats exactly on a second machine, but not the times in milliseconds.
We compared the job with a run on an Intel Xeon Silver 4114.
The tracking errors were the same. The cycles were 3.5 times longer. We did not store that run.

## 15. Which setting do I use?

| Case | Setting | Reason |
|---|---|---|
| Normal driving | `max_iter=1`, warm start (default) | Same tracking as more QPs, half the time (E4). |
| First cycle, or after a jump of the target | `max_iter=3` for that cycle | The plan gap falls from 0.52 m to 0.38 mm (E3). |
| Limits on planned states matter (obstacles) | Never `mode="current"` | Its plans are wrong by 0.85 m (E4, E6). |
| A bound that must hold when it can | `slack="linear"` and a price above the multiplier | Violation 0 above the threshold (E6). |
| A car in MuJoCo or a real car | Give the rear axle position to the controller | The model describes that point (E7). |
| Compute time above a quarter of the period | `compensate=True` with the measured delay | Heading error 5.6 against 9.8 degrees at 180 ms (E7). |
| A heading from a compass | Plan in the ego frame | No jump at 180 degrees (E8). |

## 16. Exercises

Each exercise changes one thing. Run the demo or a short script and compare with the tables.

| Exercise | Change | What to look at |
|---|---|---|
| 1. Short sight | `MpcConfig(horizon_time=1.0)` | Tracking error and steering before the sharp turn. |
| 2. Lazy steering | `MpcConfig(input_rate_cost=(10.0, 500.0))` | The steering plot and the error in the curves. |
| 3. Too fast | `demo --speed 1.4` on the track | Where the speed limit and the steering limit become active. |
| 4. Soft wall | `MpcConfig(slack="quadratic", slack_penalty=400.0)` with obstacles | The smallest free distance against the 0.150 m of E6. |
| 5. Crude model | `demo --mode current` with obstacles | The slack of the plans and the lap time. |
| 6. Late input | `run_mujoco(..., delay=0.18, compensate=False)` | The heading error against row 4 of the delay table. |
| 7. Your own track | New waypoints for `spline_path` | First check `np.abs(track.curvature).max()` against 1.347 1/m. |

## 17. API/Interface

| Call | Input | Output |
|---|---|---|
| `model.step(x, u, dt, wheelbase)` | State (4), input (2) | Next state (4) |
| `model.rollout(x0, controls, dt, wheelbase)` | State, inputs (2, N) | States (4, N+1) |
| `model.linearize(x_bar, u_bar, dt, wheelbase)` | One point | `Ad` (4, 4), `Bd` (4, 2), `cd` (4) |
| `path.spline_path(wx, wy, step=0.05)` | Waypoints | `Path` with `xy`, `heading`, `s`, `curvature` |
| `path.reference(path, state, speed, horizon, dt)` | World state | Reference (4, N+1), path distance |
| `path.to_ego(state, ref)` | World reference | Reference in the frame of the car |
| `path.tracking_errors(path, state)` | World state | Cross-track error (m), heading error (rad) |
| `scene.detect(obstacles, state)` | Obstacles `(x, y, r, vx, vy)` | The nearest one in view, or `None` |
| `IterativeMpc(vehicle=None, config=None)` | `Vehicle`, `MpcConfig` | Controller; builds the QP |
| `IterativeMpc.solve(x0, ref, obstacle=None, max_iter=1, tolerance=1e-2, mode="trajectory", warm_start=True, solver="OSQP", eps=1e-3, guess=None, commit=True)` | Measured state, reference, obstacle, all in one frame | `Plan` |
| `IterativeMpc.reset()` | none | Forgets plan, last input and solver state |
| `Plan` | | `x` (4, N+1) or `None`, `u` (2, N), `ok`, `status`, `iterations`, `changes`, `solve_time`, `solver_time`, `cost`, `slack`, `bounds` |
| `simulate.run_kinematic(mpc, track, start, target_speed, obstacles, frame, **solve_options)` | Controller and track | `Run`; `Run.summary()` gives the table numbers |
| `mujoco_car.run_mujoco(mpc, track, delay=0.0, compensate=True, speed_hold="ramp", point="body", recorder=None, **solve_options)` | Controller and track | `Run` with `extra` signals |
| `simulate.plan_gap(mpc, x0, plan)` | One plan | Plan gap (m) |
| `viz.draw_map(ax, track, ...)` | Matplotlib axis | Draws path, lane, obstacles, trail, plan, corridor, car |
| `viz.Recorder()` | | Camera images with overlays; `save_gif`, `strip` |

The fields of `MpcConfig` and their defaults (upstream `config/mpc.yaml`):

| Field | Default | Meaning |
|---|---|---|
| `horizon_time` | 5.0 s | Length of one plan |
| `dt` | 0.2 s | Step of the plan and control period |
| `state_cost` | 10, 50, 30, 30 | Weights of the errors: along, cross, speed, heading |
| `final_state_cost` | 10, 50, 30, 30 | The same for the last step |
| `input_cost` | 10, 10 | Weights of acceleration and steering angle |
| `input_rate_cost` | 10, 10 | Weights of their changes |
| `safety_margin` | 0.15 m | Extra distance to an obstacle and to the lane edge |
| `slack_penalty` | 10,000 | Price of one meter outside the corridor |
| `track_half_width` | 0.80 m | Path to lane edge; 0 means no lane |
| `slack` | `"linear"` | `"linear"`, `"quadratic"` or `"hard"` |

## 18. Verification

| Check | Command | Result |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q fundamentals/iterative_mpc` | 32 passed (job 26171369: 10.8 s) |
| Experiments | `tools/submit.sh slurms/iterative_mpc.sh` | Job 26171369, completed, 1 min 4 s for tests, experiments and two demos |
| Text rules | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py fundamentals/iterative_mpc/README.md` | exit 0 |
| Formula cards | `python3 tools/formula_check.py check fundamentals/iterative_mpc/README.md` | 0 errors |
| Public export | `pixi run --frozen -e pora python tools/public_export.py check fundamentals/iterative_mpc slurms/iterative_mpc.sh` | 0 findings |

What the tests compare with:

| Our code | Independent computation | Tests |
|---|---|---|
| `jacobians`, `linearize`, `predict_linear` | Central differences; the model itself | 4 |
| `step`, `rollout` | `scipy.integrate.solve_ivp` | 1 |
| `spline_path`, `project`, frames | Finite differences; round trips; upstream `compute_path_from_wp`, `get_ref_trajectory` | 6 |
| `corridor_bounds`, `detect`, obstacles | Upstream `_set_corridor`; hand cases | 4 |
| The QP and the cycle | Upstream `MPC.solve`; Clarabel against OSQP; `objective` in NumPy; the limits | 9 |
| Slack | Multiplier of the hard problem; a blocked lane | 2 |
| Closed loop | Exact repeat; plan gap ratio; free distance with and without corridor | 3 |
| MuJoCo car | Turn rate of the model; side speed of the body origin; a slalom run | 2 |
| Results file | The numbers of E1, E2 and E5 computed again | 1 |

### What did not run, and what the tests do not cover

| Item | State |
|---|---|
| Upstream demos with a window | Not run. The cluster has no display. The tests call the upstream controller without a window. |
| Upstream notebooks | Read, not executed. |
| A real car | No hardware. Stage 7 is a simulation. |
| Sensor noise and a state estimator | Not in this lesson. The controller gets the true state. |
| The controller in its own thread | Not built. A fixed delay stands for the compute time. |
| Code generation, a solver without CVXPY | Not tested. Stage 5 only measures where the time goes. |
| Speeds above 1.4 m/s, reverse driving | Not tested. |
| More than one random case | Each run has no random part. The lesson has no noise sweep. |
| A stability or convergence proof | None. Sections 8 and 9 say so. |

## 19. What is from upstream and what is ours

| Part | Origin |
|---|---|
| Bicycle model, its slopes, the linear copy with an offset | Upstream (`cvxpy_mpc.py` 156-212, notebook `1.0`) |
| Error in the frame of the path; cost with input and input-change terms | Upstream (`cvxpy_mpc.py` 214-342) |
| Limits on speed, inputs and input changes; the last input before the plan | Upstream |
| One CVXPY problem with parameters; OSQP with a warm start | Upstream (`cvxpy_mpc.py` 265-342) |
| Loop of guess, copies and QP; `max_iter` and `tolerance`; the real-time iteration as default | Upstream (`cvxpy_mpc.py` 344-412) |
| Corridor from lane and obstacle; linear slack; the side rule | Upstream (`cvxpy_mpc.py` 439-482) |
| Brake plan on failure | Upstream (`cvxpy_mpc.py` 513) |
| Track, obstacles, sensor range, start, all default numbers | Upstream (`config/*.yaml`) |
| Delay compensation; ramp and step of the speed target | Upstream (`mpc_demo_mujoco.py` 82-97, 459-475) |
| MuSHR car model | `prl-mushr/mushr_mujoco_ros` through upstream; loaded from the submodule |
| What to draw: plan, corridor, sensor wedge, trail, input plots | Upstream (`mpc_demo_nosim.py` 321, `mpc_demo_mujoco.py` 149-315) |
| All code of this folder | Ours, written from the equations and from our reading of upstream |
| Cost and limits written with whole arrays (first `solve` 34 ms against 317 ms) | Ours |
| Speed limit from step 1 on; slack only for the steps 1 to N | Ours |
| Guess: old plan set on the measured pose; last entry from one model step | Ours (upstream repeats the last entry) |
| `mode="current"`: the crude controller, as a comparison | Ours (upstream describes it in a comment) |
| Plan gap; the rule for the error of a linear copy | Ours |
| Path heading and curvature from the spline; projection on segments | Ours (upstream: differences of neighbors, nearest point) |
| `"hard"` and `"quadratic"` slack; the exact-price experiment | Ours; theory: Nocedal and Wright, Kerrigan and Maciejowski |
| `reset()` also resets the solver, so runs repeat exactly | Ours |
| MuJoCo loop with a fixed order; the rear-axle point; the open-loop measurement | Ours |
| Experiments E1 to E8, all numbers, all figures, the analogies | Ours |

Sources of the theory:

| Source | Used for |
|---|---|
| J. Kong, M. Pfeiffer, G. Schildbach, F. Borrelli, "Kinematic and Dynamic Vehicle Models for Autonomous Driving Control Design", IEEE IV 2015 | The kinematic bicycle in MPC; upstream names it in its README |
| M. Diehl, H. G. Bock, J. P. Schloeder, "A Real-Time Iteration Scheme for Nonlinear Optimization in Optimal Feedback Control", SIAM J. Control Optim. 43(5), 2005 | One QP for each cycle with a moved plan |
| J. Nocedal, S. Wright, "Numerical Optimization", 2nd edition, 2006, theorem 17.3 | The exact linear price |
| E. C. Kerrigan, J. M. Maciejowski, "Soft Constraints and Exact Penalty Functions in Model Predictive Control", UKACC Control 2000 | Soft limits in MPC |
| A. Agrawal et al., "Differentiable Convex Optimization Layers", NeurIPS 2019; CVXPY documentation | DPP: a problem with parameters compiles once |
| B. Stellato et al., "OSQP: An Operator Splitting Solver for Quadratic Programs", Math. Prog. Comp. 12, 2020 | The QP solver and its warm start |
| A. Liniger, A. Domahidi, M. Morari, "Optimization-Based Autonomous Racing of 1:43 Scale RC Cars", Optim. Control Appl. Meth. 36, 2015 | Track limits as side bounds; upstream names it at the corridor |
