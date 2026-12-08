# Lesson: TurtleBot3 Lime, a Mobile Manipulator from URDF to Mission (`integrations/turtlebot3_lime/`)

Source: `an-robotics/turtlebot3-lime-isaac-sim`, commit `15eb2f6` (2026-11-19), Apache-2.0, in the submodule [`third_party/turtlebot3-lime-isaac-sim`](https://github.com/an-robotics/turtlebot3-lime-isaac-sim/tree/15eb2f6).
Digest of the source: `turtlebot3-lime-isaac-sim.md` (private notes, not in git).
Lessons before this one: [`fundamentals/mujoco_basics/README.md`](../../fundamentals/mujoco_basics/README.md) and [`fundamentals/mppi/README.md`](../../fundamentals/mppi/README.md).
"Upstream" in this lesson means the source repository. A line number after an upstream file is a line of that commit.

## 1. Overview

### 1.1 One-page summary

Upstream is a course of 17 tutorials. It puts one robot into NVIDIA Isaac Sim and connects it to ROS 2.
The robot is the TurtleBot3 Lime: a base with two driven wheels, an arm with six joints and a gripper.
It has a camera, a 2D lidar and an inertial sensor.
At the end of the course the robot finds a banana, picks it up and puts it into a bowl.

Isaac Sim does not run on the computer of this repository (section 14 says why).
So this lesson builds the same robot in MuJoCo, from the numbers of the upstream robot description.
Then it rebuilds the ideas of the tutorials on that robot, one stage at a time.
Each stage has code, a test and one measurement. Each measurement stands next to the upstream claim.

Analogy (ours): upstream teaches you to drive in one car, on one road.
This lesson gives you another car of the same size and weight, and the same road.
What you learn about steering and braking is the same. The dashboard is different.

| Stage | Idea | File | Upstream tutorial |
|---|---|---|---|
| 1. Robot | A robot description is a tree of bodies and joints. | [`urdf.py`](urdf.py), [`model.py`](model.py) | 01, 02 |
| 2. Tuning | A simulator needs drive gains, friction rules and tyre shapes. | [`model.py`](model.py) `Tuning` | 03 |
| 3. Two wheels | Two wheel speeds make one body velocity. Wheel angles give a pose. | [`diffdrive.py`](diffdrive.py), [`sim.py`](sim.py) | 04, 05, 06, 07 |
| 4. Arm | A smooth target keeps the base level. Three angles reach a point from above. | [`arm.py`](arm.py), [`skills.py`](skills.py) | 04, 12 |
| 5. Sensors | A depth pixel is a point in space. A lidar beam without return is not a distance. | [`sensors.py`](sensors.py), [`perception.py`](perception.py), [`mapping.py`](mapping.py) | 08, 09, 10, 14 |
| 6. Navigation | Cost map, path search, and a controller that samples many futures. | [`navigation.py`](navigation.py) | 11 |
| 7. Mission | See, drive, grasp, carry, release, park. | [`mission.py`](mission.py) `pick_and_place` | 13 |
| 8. Behavior tree | A decision that the robot makes again 10 times each second. | [`bt.py`](bt.py), [`mission.py`](mission.py) `patrol` | 15, 16 |
| 9. ROS 2 | The same topic names as upstream, with MuJoCo behind them. | [`ros_bridge.py`](ros_bridge.py), [`ros_smoke.py`](ros_smoke.py) | 06, 07, 09 |

Measured on 2026-12-08 (section 16 has all tables, and each number has a results file):

| Question | Upstream says | This lesson measured (MuJoCo) |
|---|---|---|
| Does the arm hold its pose without drives? | No: it moves more than 0.5 rad (`isaac/03_before_after.py:161`). | No: 1.73 rad. With drives: 0.001 rad. |
| How far does the base tip when the arm target jumps? | Up to 47 deg (`isaac/04_hello_robot.py:92`). | 39.5 deg. A smooth motion: 0.16 deg. |
| What does caster friction cost in 3 s of driving? | 0.67 m, not 0.87 m (`isaac/03_tune_robot.py:115`). | 0.841 m, not 0.889 m. |
| What turn rate gives a cylinder tyre for a 0.5 rad/s command? | 0.44 rad/s; a sphere tyre 0.50 (`isaac/03_tune_robot.py:136`). | 0.485 rad/s; a sphere tyre 0.499. |
| Does the upstream wheel gain of 100 work? | Yes, in PhysX (`isaac/03_tune_robot.py:44`). | No. The wheel speed jumps between -236 and 243 rad/s. |
| Does the mission put the banana into the bowl? | The check asks for less than 7 cm to the bowl center (`isaac/13_all_together.py:121`). | Yes: 5.2 cm at the end, after 85 s. |
| Does a low battery interrupt the patrol? | Yes (`scripts/patrol.py:105-135`). | Yes: once, at 30 %. All 4 lookouts in 168 s. |

### 1.2 Tutorial map

"Runs here" means: on this repository's computer, with the tools of this repository.

| No. | What the tutorial teaches | Upstream files | The same idea in this repository | Runs here |
|---|---|---|---|---|
| 00 | Install Isaac Sim 6.2 and a ROS 2 Jazzy container. Check `/clock`. | `scripts/setup_isaacsim.sh:33`, `docker/run_ros.sh`, `isaac/00_check_setup.py:84` | Section 14 and [`upstream_check.py`](upstream_check.py) | No. Isaac Sim needs a newer system (section 14). |
| 01 | A scene as a file. A physics step. Four ways to step. | `isaac/01_hello_world.py:82-84` | `build_xml` in [`model.py`](model.py), `LimeSim.step` in [`sim.py`](sim.py) | Partly. The ideas run in MuJoCo. USD does not. |
| 02 | Import a URDF as USD. | `isaac/02_import_urdf.py:127-129`, `scripts/gen_urdf.sh` | Stage 1: URDF to MJCF | Partly. Our converter runs. The USD importer does not. |
| 03 | Tune drives, friction and the solver. Compare before and after. | `isaac/03_tune_robot.py:44-49`, `:113-144`, `isaac/03_before_after.py:157-163` | Stage 2 | Yes, with MuJoCo values. The PhysX gain does not carry over. |
| 04 | Move the robot from Python. | `isaac/04_hello_robot.py:61-115`, `:142-148` | Stages 3 and 4, [`demo.py`](demo.py) `drive` | Yes. The tests use the upstream thresholds. |
| 05 | An Action Graph for keyboard driving. | `isaac/05_action_graph.py:142-144`, `isaac/common/graphs.py:45` | `wheel_speeds` in [`diffdrive.py`](diffdrive.py) | Partly. The math of the controller node runs. No graph editor. |
| 06 | Drive with the ROS 2 topic `/cmd_vel`. | `isaac/06_ros2_drive.py:138`, `isaac/common/graphs.py:45` | Stage 9 | Yes. MuJoCo is behind the topic. |
| 07 | Odometry, TF, joint states, RViz. | `isaac/07_odom_tf.py:138-140`, `isaac/common/graphs.py:84` | Stage 3 (`Odometry`), stage 9 | Partly. The topics run. RViz needs a display. |
| 08 | Camera: color, depth, camera info. | `isaac/08_camera.py:110-113`, `isaac/common/sensors.py:25-43` | Stage 5 | Partly. Images in Python. No ROS image topics. |
| 09 | Lidar and IMU. | `isaac/09_lidar_imu.py:131-134`, `isaac/common/sensors.py:48-88` | Stage 5, stage 9 | Yes. Ray casts replace the RTX lidar. |
| 10 | Object detection with YOLO. | `isaac/10_yolo.py:52`, `:93-99`, `ros2_ws/src/lime_yolo/lime_yolo/yolo_detector.py` | `locate` in [`perception.py`](perception.py) | No. No detector runs. The simulator gives the pixels of an object. |
| 11 | A map of the scene. Navigation with Nav2. | `isaac/11_make_map.py:34-35`, `:62-66`, `isaac/11_nav2.py:109-116`, `config/nav2_params.yaml:78-99` | Stage 6, [`fundamentals/mppi/README.md`](../../fundamentals/mppi/README.md), [`fundamentals/mcl/README.md`](../../fundamentals/mcl/README.md) | Partly. Own planner, the MPPI of this repository. No Nav2, no AMCL. |
| 12 | Arm control with MoveIt 2. | `isaac/12_moveit.py:69`, `:90`, `ros2_ws/src/lime_isaac_moveit/launch/moveit.launch.py` | Stage 4, [`integrations/ros2srrc/README.md`](../ros2srrc/README.md) | Partly. Inverse kinematics and joint interpolation. No collision-aware planner. |
| 13 | Pick and place with all parts. | `isaac/13_all_together.py:130-132`, `scripts/mission.py:361-436` | Stage 7 | Yes, in MuJoCo, with three stand-ins (stage 7). |
| 14 | Make a map with SLAM. | `isaac/14_slam.py:84-95`, `:147-162`, `scripts/scan_fix.py:29` | Stage 5, [`integrations/plain_slam/README.md`](../plain_slam/README.md) | Partly. A map from known poses. No scan matching. |
| 15 | Behavior trees: a patrol with a battery. | `scripts/lime_bt.py:25-59`, `scripts/patrol.py:26-30`, `:105-135` | Stage 8 | Yes. Same tree, own tree library. |
| 16 | Tidy the room: search, check, pick three bananas. | `isaac/16_tidy_room.py:135-137`, `scripts/tidy.py:587-628` | The parts of stages 5 to 8 | No. This lesson does not rebuild it. |

`scripts/` in this table means `ros2_ws/src/lime_isaac_bringup/scripts/`. `config/` means `ros2_ws/src/lime_isaac_bringup/config/`.

### 1.3 Source rule

Each number in this file comes from one of three places.

| Kind | Where |
|---|---|
| Measured here | A file in [`results/`](results/), written by [`experiments.py`](experiments.py) |
| Proven here | A test in [`tests/test_turtlebot3_lime.py`](tests/test_turtlebot3_lime.py) |
| Upstream | An upstream file with its line number |

Upstream never ran here. A sentence that starts with "Upstream says" is a claim of its files.

## 2. Terms

| Word | Meaning in this lesson |
|---|---|
| URDF | The robot description of ROS: links (bodies) and joints, as an XML file. |
| MJCF | The model file of MuJoCo. |
| Drive | The motor model of one joint: a target, a gain and a force limit. |
| Body velocity | Forward speed `v` in m/s and turn rate `w` in rad/s of the base. |
| Odometry | The pose that the robot computes from its wheel angles. |
| Scan | One turn of the lidar: 360 distances, one for each degree. |
| No return | A lidar beam that hit nothing in its range. |
| Cost map | A grid that says how bad each cell is for the center of the robot. |
| Rollout | One simulated future of the robot for one sequence of commands. |
| Tick | One visit of a behavior tree. Each node answers SUCCESS, FAILURE or RUNNING. |
| Control cycle | 1/60 s: 10 physics steps of 1/600 s. Upstream steps Isaac Sim at 60 Hz (`isaac/03_tune_robot.py:174`). |

## 3. Core Architecture

```mermaid
flowchart LR
    U[upstream URDF] -->|urdf.py| F[model/upstream_facts.json]
    F -->|model.py| M[MuJoCo model]
    R[room.py: walls, objects] --> M
    M --> S[sim.py: LimeSim]
    S -->|wheel angles| D[diffdrive.py: odometry]
    S -->|depth image| P[perception.py]
    S -->|scan| N[navigation.py: cost map, A*, MPPI]
    S -->|scan| G[mapping.py]
    A[arm.py: inverse kinematics] --> K[skills.py]
    P --> K
    N --> K
    K --> X[mission.py: pick and place]
    B[bt.py: behavior tree] --> Y[mission.py: patrol]
    N --> Y
    S --> O[ros_bridge.py: ROS 2 topics]
```

The folder `model/` holds one file: the numbers of the URDF as JSON, 17 kB.
The lesson runs without the submodule. The tests against the upstream files skip without it.

## 4. Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (MuJoCo 4.0.1, NumPy, SciPy, Matplotlib, pytest) |
| ROS 2 part | pixi environment `ros` (ROS 2 Jazzy from RoboStack, no root rights) |
| Computer | One CPU core. The camera images need OpenGL (EGL on a computer without a screen). |
| Submodule | `third_party/turtlebot3-lime-isaac-sim`, only for the checks against the upstream files |

## 5. Quickstart

Run each command in the root folder of the repository.

```bash
git submodule update --init third_party/turtlebot3-lime-isaac-sim
pixi run --frozen -e pora python -m pytest -q integrations/turtlebot3_lime
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo patrol
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.upstream_check
pixi run --frozen -e ros python -m integrations.turtlebot3_lime.ros_smoke
```

| Command | Result | Time on one CPU core, about |
|---|---|---|
| `pytest` | `33 passed` | 30 s |
| `demo` | The steps of the pick-and-place mission, then `mission ok` | 10 s |
| `demo patrol` | The lookouts and the charger stop, then `mission ok` | 20 s |
| `experiments` | 9 files in `results/`, 9 figures and one animation in `figures/` | 80 s |
| `upstream_check` | One line for each check, then the counts | 2 s |
| `ros_smoke` | `[lime_ros][test] PASS: 8 of 8 checks` | 15 s |

![The robot in the room, and the view of its camera](figures/01_robot.png)

## 6. Stage 1: the robot from the URDF

A robot description is a family tree. Each body hangs on its parent by one joint.
The file gives each body a mass, and each joint a place, an axis and limits.
A simulator needs exactly this tree. Only the file format differs.

**Analogy (ours).** A recipe in cups and a recipe in grams make the same cake.
The converter changes the units and the words. It must not change the amounts.

[`urdf.py`](urdf.py) reads the upstream URDF and writes the numbers to [`model/upstream_facts.json`](model/upstream_facts.json).
[`model.py`](model.py) builds the MuJoCo model from that file. It makes four choices.

| Choice | Reason |
|---|---|
| A link without mass becomes a site, not a body. | MuJoCo needs a mass for each moving body. A frame needs none. |
| A collision mesh becomes its bounding box. | The lesson holds no mesh file. The largest upstream mesh has 29 MB. |
| A finger is two boxes: a block and a blade. | One box for the whole finger mesh would close the gripper gap. |
| The arm collides with the room, not with the robot. | The boxes of two neighbor links overlap at their joint. Such contacts would lock the arm. |

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.urdf
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments model
```

**Observe.** [`results/model.json`](results/model.json):

| Quantity | URDF | MuJoCo model |
|---|---|---|
| Links, joints, moving joints | 30, 29, 10 | 18 bodies, 10 joints with a motor, 1 free joint |
| Total mass | 3.80971 kg | 3.80971 kg |
| Largest frame error over 50 random arm poses | | 0.000000 m for 5 frames |
| Largest joint limit error | | 0 |
| Shoulder and link lengths for the arm formula | typed in `scripts/mission.py:52-53` | the same 5 numbers, as sums of joint origins |

**Teach back.**

1. Why does the model have 18 bodies when the URDF has 30 links?
2. The camera frame is 5.8 cm above the floor. Which joints of the tree give this number?

**Gap check.**

- The bounding boxes are larger than the meshes. A grasp of a thin object sees a wider finger.
- The audit in section 15 finds three odd numbers in the URDF. The model keeps them as they are.

## 7. Stage 2: tuning

A robot description says what the robot is. It does not say how the motors hold a pose.
An imported robot has no drive gains. Its arm falls down and its casters brake.
Tuning gives each joint a drive and each contact a friction rule.

**Analogy (ours).** A new bicycle comes with loose brakes and flat tyres.
The frame is right. You still must set it up before the first ride.

Upstream tunes four things (`isaac/03_tune_robot.py:44-49`). This lesson sets the same four in MuJoCo.

| Setting | Upstream (PhysX) | This lesson (MuJoCo) |
|---|---|---|
| Wheel drive | velocity drive, damping 100, limit 3 N m | velocity motor, gain 2, limit 3 N m, armature 0.0035 kg m^2 |
| Arm drive | stiffness 200, damping 10, limit 4.1 N m | position motor with the same three numbers |
| Gripper drive | stiffness 1000, damping 20, limit 10 N | the same, on each finger |
| Caster friction | 0, with the combine mode "min" | 0, with contact priority 1 |
| Tyre shape | sphere, not cylinder | sphere, not cylinder |

The wheel gain is the one number that does not carry over. PhysX solves the drive together with the contacts.
MuJoCo adds a motor torque before it solves the contacts.
A clipped torque then acts for one whole physics step. This formula gives the speed change of the wheel in that step.

```math
\Delta\omega = \frac{\textcolor{#7d6cc4}{\tau_{max}}\,\textcolor{#c05192}{\Delta t}}{\textcolor{#7d6cc4}{J}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\tau_{max}} &\quad \textcolor{#7d6cc4}{\textbf{torque limit}\text{: 3 N m at each wheel}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{step size}\text{: 1/600 s of physics}}
\\ \textcolor{#7d6cc4}{J} &\quad \textcolor{#7d6cc4}{\textbf{wheel inertia}\text{: resists a change of speed}}
\end{aligned}
```

The URDF wheel has an inertia of 0.0000207 kg m^2. So one step at the limit changes the speed by 241 rad/s.
The command is 5 rad/s. The wheel overshoots, the torque flips, and the wheel chatters.
The armature adds inertia to the joint. With 0.0035 kg m^2 one step changes the speed by 1.4 rad/s.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments tuning
```

**Observe.** [`results/tuning.json`](results/tuning.json). Each run commands 5 rad/s on both wheels for 3 s. The ideal distance is 0.90 m.

| Wheel drive | Distance | Wheel speed range | Base lifts off |
|---|---|---|---|
| Upstream numbers: gain 100, limit 3 N m | 0.834 m | -236 to 243 rad/s | 1.6 mm |
| Gain 100, no limit | 17.6 m | 5.0 to 5.0 rad/s | 4.3 m |
| Gain 2, limit 3 N m, no armature | 0.889 m | 4.87 to 5.10 rad/s | 1.0 mm |
| Lesson: gain 2, limit 3 N m, armature 0.0035 | 0.889 m | 4.58 to 5.00 rad/s | 0.6 mm |

Without the limit, the gain of 100 asks for a torque that throws a 3.8 kg robot into the air.

| Caster and tyre | Distance in 3 s | Turn rate for a 0.5 rad/s command |
|---|---|---|
| Caster friction 1 | 0.841 m | 0.431 rad/s |
| Caster friction 0, no priority | 0.841 m | 0.431 rad/s |
| Caster friction 0, with priority | 0.889 m | 0.499 rad/s |
| Cylinder tyre (caster tuned) | | 0.485 rad/s |
| Sphere tyre (caster tuned) | | 0.499 rad/s |

The second row is the lesson of this table. MuJoCo takes the larger friction of the two bodies in contact.
The floor has friction 1. So a caster friction of 0 changes nothing.
A contact priority tells MuJoCo to take the numbers of the caster. PhysX has the combine mode "min" for this.

| Robot | Arm moved in 2 s | Finger after the command "open" | Distance in 3 s |
|---|---|---|---|
| As imported (no arm and gripper drive) | 1.73 rad | 0.000 m | 0.834 m |
| Tuned | 0.001 rad | 0.019 m | 0.889 m |

![Three tuning steps](figures/02_tuning.png)

**Teach back.**

1. Why does a caster friction of 0 not help in MuJoCo, without the priority?
2. A cylinder tyre touches the floor on a line. Why does that slow down a turn on the spot?
3. Compute the speed change of one clipped step for an armature of 0.001 kg m^2.

**Gap check.**

- The gain of 2 and the armature are lesson values. They are not upstream numbers.
- The sizes of the effects differ from upstream: 0.841 m against 0.67 m with caster friction.
- The lesson does not model the solver iterations of PhysX (`isaac/03_tune_robot.py:49`).

## 8. Stage 3: two wheels

The base has two driven wheels on one axle. Equal wheel speeds drive straight.
A faster right wheel turns the base to the left.
This formula turns a body velocity into two wheel speeds. Each `/cmd_vel` message goes through it.

```math
\omega_L = \frac{\textcolor{#3078db}{v} - \textcolor{#3078db}{w}\,\textcolor{#7d6cc4}{b}/2}{\textcolor{#7d6cc4}{r}}, \qquad \omega_R = \frac{\textcolor{#3078db}{v} + \textcolor{#3078db}{w}\,\textcolor{#7d6cc4}{b}/2}{\textcolor{#7d6cc4}{r}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{forward speed}\text{: of the axle middle, m/s}}
\\ \textcolor{#3078db}{w} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: left is positive, rad/s}}
\\ \textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{wheel base}\text{: 0.29425 m between the wheels}}
\\ \textcolor{#7d6cc4}{r} &\quad \textcolor{#7d6cc4}{\textbf{wheel radius}\text{: 0.06 m}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/01_differential_drive.py`](../../interactive_math/robotics/01_differential_drive.py).

**Analogy (ours).** A rowing boat has two oars. Pull both and it goes straight.
Pull the right oar harder and the boat turns left.

Odometry runs the formula backward. The robot reads how far each wheel turned and adds up small moves.
This formula gives the length and the turn of one small move.

```math
\Delta s = \textcolor{#7d6cc4}{r}\,\frac{\textcolor{#168874}{\Delta\varphi_L} + \textcolor{#168874}{\Delta\varphi_R}}{2}, \qquad \Delta\theta = \textcolor{#7d6cc4}{r}\,\frac{\textcolor{#168874}{\Delta\varphi_R} - \textcolor{#168874}{\Delta\varphi_L}}{\textcolor{#7d6cc4}{b}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{r} &\quad \textcolor{#7d6cc4}{\textbf{wheel radius}\text{: turns an angle into a length}}
\\ \textcolor{#168874}{\Delta\varphi_L} &\quad \textcolor{#168874}{\textbf{left wheel angle}\text{: measured change, rad}}
\\ \textcolor{#168874}{\Delta\varphi_R} &\quad \textcolor{#168874}{\textbf{right wheel angle}\text{: measured change, rad}}
\\ \textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{wheel base}\text{: turns a length difference into an angle}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/03_odometry_motion_model.py`](../../interactive_math/robotics/03_odometry_motion_model.py).

`integrate` in [`diffdrive.py`](diffdrive.py) moves the pose along the circle arc of these two numbers.
The numbers `r`, `b` and the largest wheel speed of 8.063 rad/s come from the URDF. Upstream types them in `isaac/common/lime.py:9-11`.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo drive
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments odometry
```

**Observe.** [`results/odometry.json`](results/odometry.json). The program of tutorial 04: 0.2 m/s for 3 s, then 45 deg/s for 2 s.
Upstream asks for 0.6 m within 0.06 m and 90 deg within 8 deg (`isaac/04_hello_robot.py:143-144`).

| Robot | Distance: true, odometry | Turn: true, odometry |
|---|---|---|
| Tuned | 0.595 m, 0.600 m | 89.8 deg, 90.0 deg |
| Caster friction 1 | 0.563 m, 0.575 m | 78.1 deg, 82.4 deg |

Odometry knows nothing about slip. With braking casters the wheels slip, and the odometry counts too much.
The tour is 15.9 m long, at 0.2 m/s.
At its end the odometry of the tuned robot is off by 5.3 cm and 1.9 deg.

![The tour and the odometry error](figures/04_odometry.png)

**Teach back.**

1. The robot turns on the spot at 0.5 rad/s. What are the two wheel speeds?
2. Both wheels are at their speed limit in opposite directions. What is the turn rate?
3. Why is the odometry error of the tour so small here? What makes it larger on a real floor?

**Gap check.**

- The `/odom` topic of upstream is the true motion in the simulator (`isaac/common/graphs.py:84`). It is not wheel odometry.
- This simulation has no wheel wear, no bumps and no encoder steps. A real robot drifts more.

## 9. Stage 4: the arm

The arm stands on a light base: the whole robot has 3.8 kg.
When the arm starts fast, the base rocks. A target that moves smoothly prevents this.
This formula moves a joint target from the start angle to the end angle. It starts and stops softly.

```math
q(t) = \textcolor{#3078db}{q_0} + \left(\textcolor{#168874}{q_1} - \textcolor{#3078db}{q_0}\right)\,\frac{1 - \cos\left(\pi\,t/\textcolor{#7d6cc4}{T}\right)}{2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{q_0} &\quad \textcolor{#3078db}{\textbf{start angle}\text{: where the joint is now}}
\\ \textcolor{#168874}{q_1} &\quad \textcolor{#168874}{\textbf{target angle}\text{: where the joint must go}}
\\ \textcolor{#7d6cc4}{T} &\quad \textcolor{#7d6cc4}{\textbf{duration}\text{: seconds for the whole motion}}
\end{aligned}
```

Upstream uses this rule with 1.5 s (`isaac/04_hello_robot.py:87-102`).
`Skills.move_arm` in [`skills.py`](skills.py) sets the duration so that the fastest joint peaks at 30 % of its speed limit.

**Analogy (ours).** Stand in a small boat and lift a heavy bag.
Jerk it up and the boat rocks. Lift it slowly and the boat stays level.

For a grasp from above, the arm acts like a flat arm with two links.
Joint 1 turns the arm toward the object. Joints 2 and 3 set the distance and the height.
This formula gives the elbow angle from the distance and the height. The wrist angle then points the gripper down.

```math
\cos \textcolor{#3078db}{q_3} = \frac{\textcolor{#168874}{\rho}^2 + \textcolor{#168874}{d_z}^2 - \textcolor{#7d6cc4}{L_1}^2 - \textcolor{#7d6cc4}{L_2}^2}{2\,\textcolor{#7d6cc4}{L_1}\,\textcolor{#7d6cc4}{L_2}}, \qquad \textcolor{#3078db}{q_5} = \pi - q_2 - \textcolor{#3078db}{q_3}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{q_3} &\quad \textcolor{#3078db}{\textbf{elbow angle}\text{: the angle of joint 3}}
\\ \textcolor{#168874}{\rho} &\quad \textcolor{#168874}{\textbf{distance}\text{: shoulder to wrist, on the floor}}
\\ \textcolor{#168874}{d_z} &\quad \textcolor{#168874}{\textbf{height}\text{: wrist above the shoulder}}
\\ \textcolor{#7d6cc4}{L_1} &\quad \textcolor{#7d6cc4}{\textbf{upper arm}\text{: 0.124 m}}
\\ \textcolor{#7d6cc4}{L_2} &\quad \textcolor{#7d6cc4}{\textbf{forearm}\text{: 0.1045 m}}
\\ \textcolor{#3078db}{q_5} &\quad \textcolor{#3078db}{\textbf{wrist angle}\text{: makes the gripper point down}}
\end{aligned}
```

Drag the numbers of a two-link arm in [`interactive_math/robotics/02_arm_kinematics.py`](../../interactive_math/robotics/02_arm_kinematics.py).

`top_down_ik` in [`arm.py`](arm.py) follows upstream `scripts/mission.py:52-71`. The wrist is 0.1625 m above the gripper point.
The function returns no angles when the point is out of reach or a joint limit is in the way.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments arm_motion pick_place
```

**Observe.** [`results/arm_motion.json`](results/arm_motion.json): the arm goes from its home pose to the pose `REACH` of tutorial 04.

| Arm target | Largest tilt of the base | Largest joint speed |
|---|---|---|
| Jumps to the new pose | 39.5 deg | 10.6 rad/s |
| Moves smoothly in 1.5 s | 0.16 deg | 1.33 rad/s |

Upstream says: up to 47 deg for the jump, and its check asks for less than 2 deg (`isaac/04_hello_robot.py:92`, `:147`).

![Tilt of the base for the two arm commands](figures/03_arm_tilt.png)

[`results/pick_place.json`](results/pick_place.json), key `ik`: the formula against the kinematics of the URDF.

| Check | Result |
|---|---|
| Targets in front of the robot that the formula reaches | 120 of 216 |
| Largest position error of the formula | 0.000000 m |
| Largest error of the simulated arm at 4 targets | 0.001 m |
| Reach at a height of 0.03 m (grasp) | 0.115 m to 0.200 m in front of the robot |
| Reach at a height of 0.13 m (release) | 0.085 m to 0.180 m |

**Teach back.**

1. Why does the mission stop with the banana 0.16 m in front of the robot?
2. The three tilt angles of joints 2, 3 and 5 add up to 180 deg. What does that do to the gripper?

**Gap check.**

- MoveIt plans a path that avoids collisions. The interpolation here does not look for obstacles.
- The formula covers only a gripper that points straight down. MoveIt solves any pose.
- MoveIt 2 runs in this repository for other arms: [`integrations/ros2srrc/README.md`](../ros2srrc/README.md).

## 10. Stage 5: the sensors

The camera gives a color image and a depth image. A depth pixel says how far away a surface is.
With the place of the pixel in the image, that makes a point in space.
This formula turns one pixel and its depth into a point in the camera frame.

```math
X = \frac{(\textcolor{#168874}{p_x} - \textcolor{#7d6cc4}{c_x})\,\textcolor{#168874}{Z}}{\textcolor{#7d6cc4}{f}}, \qquad Y = \frac{(\textcolor{#168874}{p_y} - \textcolor{#7d6cc4}{c_y})\,\textcolor{#168874}{Z}}{\textcolor{#7d6cc4}{f}}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{p_x} &\quad \textcolor{#168874}{\textbf{pixel column}\text{: counted from the left}}
\\ \textcolor{#7d6cc4}{c_x} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: column 320}}
\\ \textcolor{#168874}{Z} &\quad \textcolor{#168874}{\textbf{depth}\text{: meters along the view axis}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: 462.3 pixels for this camera}}
\\ \textcolor{#168874}{p_y} &\quad \textcolor{#168874}{\textbf{pixel row}\text{: counted from the top}}
\\ \textcolor{#7d6cc4}{c_y} &\quad \textcolor{#7d6cc4}{\textbf{image center}\text{: row 240}}
\end{aligned}
```

The focal length follows from the image width of 640 pixels and the view angle of 1.211 rad (`isaac/common/sensors.py:17-18`).

**Analogy (ours).** You see a street lamp through a window. You know which pane it is behind.
Someone tells you how far away the lamp is. Now you know where it stands.

The lidar sends 360 beams in a flat circle, 5 times each second. Its range is 0.12 m to 3.5 m (`isaac/common/sensors.py:20`).
A beam that hits nothing has no distance. The simulated lidar of upstream writes -1 for it.
ROS says that such a beam must hold `+inf`. A mapper that knows only `inf` reads -1 as a distance.
It then draws a point 1 m away, on the opposite side of the robot. Upstream fixes this with one line (`scripts/scan_fix.py:29`).
`scan_fix` in [`sensors.py`](sensors.py) is that line.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments camera lidar_map
```

**Observe.** [`results/camera.json`](results/camera.json): the robot stands at the start and looks at the four objects.

| Object | Pixels | Error of the center | Radius: found, true |
|---|---|---|---|
| Mug | 3892 | 0.2 cm | 0.039 m, 0.042 m |
| Bottle | 4628 | 0.1 cm | 0.038 m, 0.040 m |
| Bowl (the mug hides a part of it) | 5165 | 4.7 cm | 0.090 m, 0.120 m |

A banana is long. The view angle decides how well the camera finds its center and its direction.
The camera is 0.45 m away. An angle of 0 deg means that the camera looks along the banana.

| View angle | 0 deg | 10 deg | 20 deg | 30 deg | 50 deg | 70 deg | 90 deg |
|---|---|---|---|---|---|---|---|
| Error of the center | 2.2 cm | 4.1 cm | 4.4 cm | 3.2 cm | 2.5 cm | 2.2 cm | 2.2 cm |
| Error of the direction | 2.0 deg | 13.6 deg | 15.9 deg | 11.5 deg | 5.9 deg | 2.8 deg | 0.2 deg |

The camera sees only the near surface. So the center is always about one banana radius too near.
At a flat angle the far half of the banana hides behind the near half.
This is why the mission of upstream looks at the banana a second time, from the side (`scripts/mission.py:370-381`).

![Camera image, depth image, the object pixels on the floor, and the view angle test](figures/05_camera.png)

[`results/lidar_map.json`](results/lidar_map.json): one scan at the start, then a tour with 638 scans.

| Measurement | Result |
|---|---|
| Beams without return in the first scan | 63 of 360 |
| Map from fixed scans: precision, recall | 1.00, 1.00 |
| Map from raw scans, -1 read as a distance: precision, recall | 0.95, 1.00 |
| Map from fixed scans at the odometry poses: precision, recall | 1.00, 1.00 |

Precision is the share of mapped wall cells that are within 0.10 m of a true wall.
Recall is the share of true wall faces that the map has. Both rules are from upstream (`isaac/14_slam.py:147-162`).

![One scan with ghost points, and two maps](figures/06_lidar_map.png)

**Teach back.**

1. A pixel is 100 columns right of the center and has a depth of 1 m. How far to the right is the point?
2. Why does a reading of -1 make a point behind the robot, and not no point?
3. Why is the recall of the raw map still 1.00?

**Gap check.**

- `locate` in [`perception.py`](perception.py) takes the pixels of an object from the simulator. This tests the geometry, not a detector.
- The maps use known poses. SLAM must also find the poses: [`integrations/plain_slam/README.md`](../plain_slam/README.md) and [`fundamentals/landmark_slam/README.md`](../../fundamentals/landmark_slam/README.md).
- The lidar here has no noise, and all beams of a scan leave at the same moment.
- Drag the numbers of a grid map in [`interactive_math/robotics/09_occupancy_grid.py`](../../interactive_math/robotics/09_occupancy_grid.py).

## 11. Stage 6: navigation

Navigation answers one question many times each second: which wheel command brings me nearer to the goal?
Nav2, the tool of upstream, splits the answer into three parts. This lesson has the same three parts.

| Part | Job | Upstream (Nav2) | This lesson |
|---|---|---|---|
| Cost map | Mark the cells that are too near to a wall. | static layer, obstacle layer, inflation layer | `Costmap` in [`navigation.py`](navigation.py) |
| Planner | Find a chain of free cells to the goal. | NavFn (`config/nav2_params.yaml:172`) | `astar` |
| Controller | Choose the wheel command for the next moment. | MPPI (`config/nav2_params.yaml:78`) | `Mppi` of [`fundamentals/mppi/`](../../fundamentals/mppi/README.md) |
| Pose | Know where the robot is on the map. | AMCL, a particle filter | the true pose; the filter is in [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) |

The planner treats the robot as a point. So the cost map makes each wall thicker by the size of the robot.
This formula gives the cost of a cell that is near a wall, but not too near.

```math
c(\textcolor{#168874}{d}) = \exp\left(-\textcolor{#c05192}{k}\,\left(\textcolor{#168874}{d} - \textcolor{#7d6cc4}{r_{robot}}\right)\right)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{d} &\quad \textcolor{#168874}{\textbf{distance}\text{: from the cell to the nearest wall}}
\\ \textcolor{#c05192}{k} &\quad \textcolor{#c05192}{\textbf{scaling}\text{: 3 for each meter, as upstream}}
\\ \textcolor{#7d6cc4}{r_{robot}} &\quad \textcolor{#7d6cc4}{\textbf{robot radius}\text{: 0.25 m; nearer cells are forbidden}}
\end{aligned}
```

Upstream sets an inflation radius of 0.30 m and a scaling of 3 (`config/nav2_params.yaml:129`).
The lesson uses the 0.30 m as a band outside the robot radius. Beyond that band the cost is 0.

**Analogy (ours).** You carry a wide tray through a room. You do not walk along the wall.
You keep half a tray of distance, and you like a bit more.

The controller is the MPPI of this repository, with a new model and a new cost.
The model is a robot that drives forward and turns. The cost likes the path and dislikes walls.
The limits are the limits of upstream: 0.3 m/s and 1.2 rad/s (`config/nav2_params.yaml:90-93`).
The lesson uses 500 rollouts of 28 steps of 0.1 s. Upstream uses 2000 rollouts of 56 steps of 0.05 s.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments navigation
```

**Observe.** [`results/navigation.json`](results/navigation.json): the goal of tutorial 11 is the point (3.2, -1.8).
A traffic cone stands on the straight way. The cone is not in the map (`isaac/common/scene.py:43-45`).
Upstream asks for less than 0.25 m to the goal and an untouched cone (`isaac/11_nav2.py:109-116`).

| Drive | Time | Distance to the goal | Nearest to the cone place | Cone moved |
|---|---|---|---|---|
| No cone | 18.3 s | 0.094 m | 0.232 m | |
| Cone, map only | 44.6 s | 0.093 m | 0.149 m | 0.233 m |
| Cone, map and lidar | 17.1 s | 0.094 m | 0.629 m | 0.000 m |

Without the lidar the robot pushes the cone away. With the lidar the cone is in the cost map before the first plan.

![The cost map with the lidar points, and the three drives](figures/07_navigation.png)

**Teach back.**

1. Why does the cost map grow the walls, and not the robot?
2. The straight way passes the cone place at 0.232 m. Why does the robot hit the cone?
3. What does the controller do with a rollout that enters a forbidden cell?

**Gap check.**

- The robot knows its true pose here. With AMCL the pose has an error that the controller must stand.
- The cost map only adds lidar points. It never clears a cell. A moving obstacle leaves a trail.
- The robot is a disc of 0.25 m here. Upstream uses a rectangle (`config/nav2_params.yaml:144`).
- A plan must keep its commands inside the limits. `navigation.py` sets `feasible_plan=True` for this reason.

## 12. Stage 7: the mission

The mission joins all stages. The steps and their numbers are the steps of upstream (`scripts/mission.py:361-436`).

| Step | What the robot does | Number from upstream |
|---|---|---|
| 1 | It finds the banana and the bowl with the camera. | |
| 2 | It drives to a second view point and looks at the banana again. | 0.45 m away, 55 deg round |
| 3 | It stops with the banana in front of it. | 0.16 m |
| 4 | It moves the gripper above the banana, down, closes, lifts. | heights 0.10 m, 0.03 m, 0.15 m |
| 5 | It drives to the open side of the bowl and looks again. | 0.42 m, then 0.20 m |
| 6 | It moves the gripper above the bowl and opens it. | height 0.13 m |
| 7 | It backs away and lets the navigator park it. | park at (2.8, -1.8) |

**Analogy (ours).** A waiter takes a glass from one table to another.
He looks, walks near, takes the glass with care, carries it high, and puts it down.

Three parts are stand-ins for tools that do not run here.

| Upstream tool | Stand-in | What you lose |
|---|---|---|
| YOLO detector | The simulator gives the pixels of each object. | Wrong and missing detections |
| MoveIt 2 | Inverse kinematics and a smooth joint motion | Collision checks of the arm |
| Nav2 with AMCL | Stage 6 with the true pose | Pose errors |

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments pick_place
```

**Observe.** [`results/pick_place.json`](results/pick_place.json), key `mission`:

| Time | Step | Measured |
|---|---|---|
| 1.0 s | First look | banana at (0.787, -0.112), 1496 pixels; bowl at (0.956, 0.414) |
| 17.0 s | Second look | banana 4.1 cm off, 5021 pixels, direction 5.3 deg (true: 20 deg) |
| 33.3 s | Lifted | banana 0.368 m above the floor, fingers at -0.003 m |
| 43.8 s | Bowl seen from 0.42 m | center 2.0 cm off, radius 0.106 m (true: 0.120 m) |
| 58.9 s | Released | banana 5.5 cm from the bowl center; the bowl radius is 12 cm |
| 85.0 s | Parked | 0.099 m from the park point |

The base tilts by 3.1 deg at most, at 30.8 s: the arm starts to lift the banana.

Upstream checks three things at the end of its mission (`isaac/13_all_together.py:121-128`).

| Check of upstream | Limit | Measured here |
|---|---|---|
| The banana is still in the bowl | less than 7 cm from the bowl center | 5.2 cm |
| The robot stands at the park point | less than 0.3 m away | 0.099 m |
| The mug and the bottle did not move | less than 1 cm | 0.2 cm each: they drop 2 mm onto the floor at the start |

![The path of the mission and four moments](figures/08_pick_place.png)

![The mission as an animation, until the release](figures/08_pick_place.gif)

**Teach back.**

1. The second look is worse than the first one here. Use the view angle table of stage 5 to say why.
2. The gripper closes at -0.003 m and the limit is -0.010 m. What stops it?
3. Why does the robot back away before the navigator takes over?

**Gap check.**

- The second view point is 55 deg round. Here that view line is 26 deg off the banana: a bad angle.
  The banana of upstream is a scanned mesh. The lesson cannot read which way its long side points.
- The banana here is three capsules. The bowl is a ring of 16 boxes. The scanned objects come from an NVIDIA server.
- The fingers have an armature of 0.2 kg each. Without it a 1 g finger sinks into the banana in MuJoCo.
- The camera places the banana 4.1 cm off. So the gripper holds it off its middle. A heavier object can turn in the gripper.

## 13. Stage 8: the behavior tree

A robot program needs a way to change its mind. The battery runs low in the middle of a drive.
A behavior tree asks the whole question again at each tick: what is the most important thing now?
Each node answers SUCCESS, FAILURE or RUNNING. Two node types make the decisions.

| Node | Rule |
|---|---|
| Sequence | Do the children in order. One failure fails the sequence. |
| Selector | Try the children in order of priority. The first one that does not fail wins. |

**Analogy (ours).** A cook follows a recipe step by step. That is a sequence.
The smoke alarm rings. The cook drops the spoon and turns off the stove. That is a selector with a priority.

```mermaid
flowchart TD
    R["Sequence: Lime patrol (asks again at each tick)"] --> B[Battery: drain 5 % for each meter]
    R --> W["Selector: What now?"]
    W --> C["Sequence: Recharge"]
    C --> C1{"Battery below 30 %?"}
    C --> C2[Go to the charger]
    C --> C3[Charge]
    W --> P["Sequence: Patrol"]
    P --> F["For each lookout"]
    F --> V["Selector: Visit it"]
    V --> V1{"Been there?"}
    V --> V2["Sequence: go there, look around, check it off"]
    P --> H[Go home]
```

The tree is the tree of upstream, node for node (`scripts/patrol.py:105-135`). Upstream takes the node types from the library `py_trees`.
[`bt.py`](bt.py) has them in 155 lines. A long action is a Python generator: each tick runs it to its next `yield`.
When a selector takes the tick away, the generator stops at that `yield` and its `finally` block stops the robot.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.demo patrol
pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments patrol
```

**Observe.** [`results/patrol.json`](results/patrol.json):

| Time | Battery | The tree switches to |
|---|---|---|
| 0.5 s | 100 % | Go to the lookout (3.2, -1.8) |
| 30.9 s | 80 % | Go to the lookout (3.3, 1.9) |
| 59.5 s | 62 % | Go to the lookout (0.5, 1.9) |
| 95.7 s | 38 % | Go to the lookout (-1.3, -1.8) |
| 102.6 s | 30 % | Go to the charger: the selector drops the patrol |
| 130.0 s | 23 % | Charge |
| 134.0 s | 100 % | Go to the lookout (-1.3, -1.8), again from the start of the patrol |
| 154.9 s | 91 % | Go home |

The patrol ends after 167.9 s and 19.7 m, 0.089 m from home. The lowest battery level is 21 %.

![The patrol on the map and the battery level](figures/09_patrol.png)

**Teach back.**

1. After the charge, the patrol starts again from the first lookout. Why does the robot not drive to it?
2. The node "Recharge" is a sequence with memory. What happens without the memory when the charge starts?
3. Why is the battery node the first child of the root?

**Gap check.**

- Upstream runs each long action in a thread. A generator needs no thread, but it must give the tick back.
- The tidy mission of tutorial 16 is a larger tree of the same kind (`scripts/tidy.py:587-628`). The lesson does not rebuild it.
- An early version of the charge action here never ended: the battery node took 0.0001 % away at each tick.
  The action now checks the level directly after it adds charge, as upstream does (`scripts/patrol.py:63-68`).

## 14. Stage 9: ROS 2, and how to run the original

### 14.1 The upstream topics with MuJoCo behind them

Upstream connects Isaac Sim to ROS 2 with Action Graphs (`isaac/common/graphs.py`).
[`ros_bridge.py`](ros_bridge.py) gives the MuJoCo robot the same topic names and frames.

| Topic | Type | Direction | Upstream graph |
|---|---|---|---|
| `/clock` | `rosgraph_msgs/Clock` | out | `isaac/common/graphs.py:25` |
| `/cmd_vel` | `geometry_msgs/Twist` | in | `isaac/common/graphs.py:45` |
| `/odom`, `/tf` | `nav_msgs/Odometry`, `tf2_msgs/TFMessage` | out | `isaac/common/graphs.py:84` |
| `/joint_states`, `/isaac_joint_states` | `sensor_msgs/JointState` | out | `isaac/common/graphs.py:84` |
| `/isaac_joint_commands` | `sensor_msgs/JointState` | in | `isaac/common/graphs.py:143` |
| `/scan` | `sensor_msgs/LaserScan` | out | `isaac/common/graphs.py:277` |
| `/imu` | `sensor_msgs/Imu` | out | `isaac/common/graphs.py:316` |

**Do.**

```bash
pixi run --frozen -e ros python -m integrations.turtlebot3_lime.ros_smoke
```

**Observe.** [`results/ros_smoke.json`](results/ros_smoke.json). The test starts the bridge and the node `scan_fix.py` of upstream, unchanged.

| Check | Result |
|---|---|
| `/cmd_vel` with 0.2 m/s for 3 s drives 0.6 m (tutorial 06) | 0.595 m on `/odom` |
| `/tf` has `odom` to `base_footprint` (tutorial 07) | yes |
| `/joint_states` has the 10 moving joints | yes |
| `/scan` has 360 beams and -1 for no return (tutorial 09) | yes |
| The upstream `scan_fix.py` turns each -1 into `inf` on `/scan_fixed` (tutorial 14) | yes |

The bridge has no camera topics. Nav2, MoveIt 2 and slam_toolbox are not in the environment `ros`.

### 14.2 How to run the original

You need another computer. Upstream lists Ubuntu 24.04 and an NVIDIA RTX GPU with 12 GB of memory or more.
It also lists 40 GB of disk and Docker (`README.md:89-90`).
The computer of this repository has an older system library (glibc 2.34; Ubuntu 24.04 has 2.39) and no Docker.

No command of this table ran here. The column "Checked here" says what the files prove.

| Step | Command, in the folder `third_party/turtlebot3-lime-isaac-sim` | Checked here |
|---|---|---|
| 1 | `./scripts/setup_isaacsim.sh` | The script is there and has valid syntax. It installs `isaacsim[all,extscache]==6.2.0.0` with pip, about 24 GB. |
| 2 | `./docker/run_ros.sh true` | Valid syntax. The image starts from `osrf/ros:jazzy-desktop`. The first build takes about 15 min. |
| 3 | `source scripts/isaac_env.sh` | Valid syntax. Read the warning below first. |
| 4 | `python isaac/00_check_setup.py --headless` | The file parses. It has a `--test` mode. |
| 5 | `./docker/run_ros.sh ros2 topic echo /clock --once` | Valid syntax. |
| 6 | `python isaac/04_hello_robot.py --headless --test` | All 19 scripts parse. Each prints a `[NN][test]` line with PASS or FAIL. |
| 7 | `./docker/run_ros.sh ros2 launch lime_isaac_bringup navigation.launch.py` | The 8 launch files that the README names are in their packages. |
| 8 | `tools/run_all_checks.sh` | Valid syntax. It runs 20 checks over the 19 scripts. |

Warning: `scripts/isaac_env.sh:31` sets `OMNI_KIT_ACCEPT_EULA=YES`.
When you source this file, you accept the license of NVIDIA Isaac Sim. Read the license before step 3.
Upstream does not ship Isaac Sim. The NVIDIA terms apply to the pip package (`NOTICE:36-38`).

Two more checks ran with the ROS 2 programs of the environment `ros` ([`results/upstream_check_ros.json`](results/upstream_check_ros.json)):

| Check | Result |
|---|---|
| `colcon list` on `ros2_ws/src` | 5 packages |
| `check_urdf` on the URDF | parsed, root link `base_footprint` |
| Each launch file builds its launch description | 8 of 9; `moveit.launch.py` needs the MoveIt packages |

## 15. Audit of the upstream claims

[`upstream_check.py`](upstream_check.py) reads the upstream files. It runs no upstream program.
Result in [`results/upstream_check.json`](results/upstream_check.json): 32 checks agree, 4 differ, 3 stay open.

| Claim | Source | Result |
|---|---|---|
| 17 tutorials, 00 to 16 | `README.md:53-69` | Agrees: 17 rows, 17 pages, 19 scripts, each with a `--test` mode. |
| Wheel radius, wheel base and wheel speed limit are the URDF numbers | `isaac/common/lime.py:9-11` | Agrees: 0.06 m, 0.29425 m, 8.063 rad/s. |
| The URDF has 10 moving joints | `assets/urdf/turtlebot3_lime.urdf` | Agrees: 30 links, 29 joints, 10 moving. |
| The home pose is inside the joint limits | `isaac/common/lime.py:21-24` | Agrees: upstream changed joint 3 from 1.87 rad to 1.80 rad. The limit is 1.857 rad. |
| The link lengths in the mission are right | `scripts/mission.py:52-53` | Agrees: all 5 numbers are sums of URDF joint origins. |
| The shipped map covers the room | `maps/lime_room.yaml`, `isaac/11_make_map.py:58-61` | Agrees: 128 by 108 cells of 0.05 m. |
| Nav2 drives with MPPI | `config/nav2_params.yaml:78-99` | Agrees: 2000 rollouts, differential-drive model. |
| The ROS 2 packages are complete | `ros2_ws/src/` | Agrees: 5 packages with metadata, 9 launch files parse, 8 YAML files load. |
| Each mesh that the URDF names is there | `assets/urdf/turtlebot3_lime.urdf` | Agrees: 13 mesh files. |
| All tutorials take about 9 hours | `docs/index.md:49-54` | Open: the four parts add up to 8 h. With the setup: 8.5 h to 9 h. |
| Isaac Sim used at most about 3.5 GB of GPU memory | `docs/tutorials/00-setup.md:40` | Open: a measurement on the computer of the author. |
| A GPU with 12 GB is enough | `README.md:89` | Open: not tested here. |
| The user accepts the NVIDIA license | `scripts/isaac_env.sh:31` | Differs: the script accepts it for the user. |
| The two wheel joints have the same data | URDF, wheel joints | Differs: the left joint has damping 0.7 and friction 1.0. The right joint has none. |
| Each link has a measured inertia | URDF, links 4, 5 and 6 | Differs: 0.1 kg m^2 on each axis. A cube of 0.098 kg with that inertia has an edge of 2.5 m. |
| The wheel axes point exactly sideways | URDF, wheel joints | Differs by 0.8 mrad: the angle is -1.57, not -1.5708. |

One more finding is in [`results/lidar_map.json`](results/lidar_map.json). `room.occupancy` makes a map from the box sizes of `isaac/common/scene.py`.
It agrees with the shipped map in 13081 of 13824 cells. Only the shipped map marks the other 743 cells as walls.
Each of them touches a box. The walls of the shipped map are up to two cells thicker than the boxes.
With the tolerance of 0.10 m that upstream uses for maps, precision and recall are both 1.00.

## 16. Measured results

| File in `results/` | Experiment | Stage |
|---|---|---|
| `model.json` | The MuJoCo model against the URDF | 1 |
| `tuning.json` | Wheel drive, caster friction, tyre shape, before and after | 2 |
| `odometry.json` | The program of tutorial 04 and a tour of 15.9 m | 3 |
| `arm_motion.json` | A jump of the arm target against a smooth motion | 4 |
| `camera.json` | Object positions from depth, and the view angle test | 5 |
| `lidar_map.json` | One scan, three maps, the shipped map | 5 |
| `navigation.json` | Three drives to the goal of tutorial 11 | 6 |
| `pick_place.json` | The reach of the arm and the mission | 4, 7 |
| `patrol.json` | The patrol tree | 8 |
| `ros_smoke.json` | The ROS 2 bridge | 9 |
| `upstream_check.json`, `upstream_check_ros.json` | The static checks | 14, 15 |

All runs use one CPU core. The whole set takes 30 s to 80 s. The simulation runs 10 to 35 times faster than real time.

## 17. API/Interface

| Module | Main names | Purpose |
|---|---|---|
| [`urdf.py`](urdf.py) | `extract_facts`, `load_facts` | The URDF as a dict of numbers |
| [`model.py`](model.py) | `Tuning`, `TUNED`, `AS_IMPORTED`, `build_xml`, `build_model` | The MuJoCo model |
| [`sim.py`](sim.py) | `LimeSim`: `cmd_vel`, `move_arm`, `gripper`, `step`, `pose`, `odom`, `scan`, `camera`, `imu` | The simulated robot |
| [`diffdrive.py`](diffdrive.py) | `wheel_speeds`, `body_velocity`, `integrate`, `Odometry` | Stage 3 |
| [`arm.py`](arm.py) | `forward`, `top_down_ik`, `reach_limits` | Stage 4 |
| [`sensors.py`](sensors.py) | `intrinsics`, `unproject`, `scan_fix`, `scan_points` | Stage 5 |
| [`perception.py`](perception.py) | `locate`, `long_object`, `round_object` | Stage 5 |
| [`mapping.py`](mapping.py) | `ScanMap`, `compare_maps` | Stage 5 |
| [`room.py`](room.py) | `world_xml`, `occupancy`, `read_pgm` | The room of the tutorials |
| [`navigation.py`](navigation.py) | `Costmap`, `astar`, `plan_path`, `Navigator` | Stage 6 |
| [`skills.py`](skills.py) | `Skills`: `turn_to`, `drive_to`, `move_arm`, `navigate`, `follow_route` | Calls that return when the motion is over |
| [`bt.py`](bt.py) | `Sequence`, `Selector`, `Action`, `Condition`, `ForEach` | Stage 8 |
| [`mission.py`](mission.py) | `pick_and_place`, `patrol`, `build_patrol_tree` | Stages 7 and 8 |
| [`ros_bridge.py`](ros_bridge.py) | `LimeBridge` | Stage 9 |

A short program:

```python
from integrations.turtlebot3_lime import arm, room
from integrations.turtlebot3_lime.sim import LimeSim
from integrations.turtlebot3_lime.skills import Skills

lime = Skills(LimeSim(world=room.world_xml()))
lime.drive_to(0.4, -0.3)                         # a point on the floor, in meters
lime.move_arm(arm.top_down_ik(0.16, 0.0, 0.10))  # the gripper 0.16 m ahead, 0.10 m high, pointing down
print(lime.sim.pose(), lime.sim.scan()[:5])
```

## 18. Verification

| Check | Command, in the root folder of the repository | Result |
|---|---|---|
| Tests | `pixi run --frozen -e pora python -m pytest -q integrations/turtlebot3_lime` | `33 passed` |
| Experiments | `pixi run --frozen -e pora python -m integrations.turtlebot3_lime.experiments` | 9 results files, 9 figures and one animation |
| Static checks | `pixi run --frozen -e pora python -m integrations.turtlebot3_lime.upstream_check` | 32 agree, 4 differ, 3 open |
| ROS 2 checks | `pixi run --frozen -e ros python -m integrations.turtlebot3_lime.upstream_check --ros` | 2 agree, 1 open |
| ROS 2 bridge | `pixi run --frozen -e ros python -m integrations.turtlebot3_lime.ros_smoke` | 8 of 8 checks pass |
| All of it as one job | `tools/submit.sh slurms/turtlebot3_lime.sh` | the five results above |

Measured on 2026-12-08: the job of the last row passed all five steps in 82 s (Slurm 26172384).
A run on one CPU core without a job gave the same numbers in each results file.

The tests have three groups: 16 for the formulas, 4 against the upstream files, 13 with the simulated robot.
Where a test uses a threshold of an upstream check, a comment names the upstream file and its line.

### What did not run, and what the tests do not cover

| Item | State |
|---|---|
| Isaac Sim 6.2 and all 19 upstream scripts | Not run. The system library is too old, and the NVIDIA license needs a decision of the owner. |
| The ROS 2 container of upstream | Not run. No Docker here. |
| Nav2, AMCL, MoveIt 2, slam_toolbox | Not run. They are not in the environment `ros`. |
| YOLO | Not run. Ultralytics has the AGPL-3.0 license and is not in this repository. |
| The tidy mission of tutorial 16 | Not rebuilt. |
| PhysX against MuJoCo | The lesson compares directions and sizes of effects. It does not claim equal numbers. |
| The bounding boxes of the robot | No test compares them with the meshes. |
| The ROS 2 bridge | The test covers the base topics. No test sends an arm command over ROS 2. |

## 19. What is from upstream and what is ours

| Part | Origin |
|---|---|
| The numbers in `model/upstream_facts.json` | Read from the upstream URDF. The URDF comes from `ROBOTIS-JAPAN-GIT/turtlebot3_lime` (Apache-2.0), see upstream `NOTICE`. |
| The room and the object positions in `room.py` | The numbers of `isaac/common/scene.py` |
| `top_down_ik`, `long_object`, `round_object`, the laws of `turn_to` and `drive_to`, the mission steps | Follow `scripts/mission.py` of upstream, rewritten for this simulator |
| `follow_route`, `compare_maps`, `dilate` | Follow `isaac/14_slam.py` |
| `scan_fix` | The rule of `scripts/scan_fix.py:29` |
| The patrol tree and its numbers | Follow `scripts/patrol.py` |
| The MJCF builder, the simulator class, the navigator, the tree library, the experiments, the ROS 2 bridge | Ours |

Upstream has the Apache-2.0 license, Copyright 2026 An (an-robotics). This repository has the same license.
The lesson holds no upstream file and no mesh. The file `NOTICE` of this repository names the source.
