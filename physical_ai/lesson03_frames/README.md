# Lesson 03: four numbers of a rotation mean nothing without their order

## Overview

A rotation reaches you as numbers: four for a quaternion, three for angles.
The numbers alone do not fix the rotation. A convention must say three things. First, where the scalar of the quaternion sits.
Second, in which order the three angles turn. Third, on which side a move multiplies.
The NVIDIA pages use several conventions, often in the same program. This lesson reads each one and tests it against the libraries that define it.

| Item | Value |
|---|---|
| Sources | Isaac Lab, [SO-101 Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/02-so101-robot.html): section "SO-101 Robot Configuration" |
| | Isaac Lab, [Vial and Rack Scene](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/03-vial-and-rack.html): section "Adding Objects to the Scene" |
| | Going Further With Robotics, [Simulation Interfaces](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/scalable-multi-robot-scene-workflows-using-ros-simulation-interfaces-standard-in-isaac-sim/07-simulation-interfaces-test.html): section "The create_spawn_entity_request method" |
| | Isaac ROS, [Pick and Place Simulation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-ros/latest/accelerating-ros-2-with-nvidia-gpu-powered-libraries-and-ai-models/04-pick-and-place-simulation.html): section "Launch the Core Stack" |
| | Isaac Sim, [Adding Sensors (building)](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/03-adding-sensors.html): section "Creating and Positioning the Camera" |
| | Isaac Sim, [Adding Sensors (ingesting)](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/ingesting-robot-assets-and-simulating-your-robot-in-isaac-sim/03-adding-sensors.html): section "Position and Rotate the Camera" |
| | Assembling Digital Twins, [Using Precision Tools for Accurate Machine Placement](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/materials-assembly/precision-machine-placement.html): section "Property Panel for Direct Entry" |
| | Isaac for Healthcare, [Teleoperation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/03-data-collection/03-teleoperation.html): section "Keyboard Controller for SE(3): Se3Keyboard" |
| | Sim-to-Real SO-101, [Sim-to-Real Strategy 1: Domain Randomization](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/09-strategy1-dr-teleop.html): section "Code Tour: Domain Randomization Implementation" |
| | Physical AI Agent Bootcamp, [Establish the Cube Link](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/establish-the-cube-link.html): section "1. Inspect — Define the Object and Transform Contract" |
| Your file | [`exercise.py`](exercise.py): 9 functions in 3 tasks, NumPy only |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the numbers of the pages, the oracle in Isaac Lab, the figures and the GIF |
| Related lessons | [`mobile_robotics/sheet01_transforms/`](../../mobile_robotics/sheet01_transforms/README.md): homogeneous transforms in 2D |
| Time | About 1.5 hours |
| After this lesson | You can read a quaternion in any order and prove the order with one known rotation. You can predict where a camera of three angles looks. You can choose the side of a product: own frame or world frame. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    N[numbers on a page] --> C1{scalar first or last?}
    C1 -->|Ex 1| Q[quaternion w, x, y, z]
    N --> C2{which angle turns first?}
    C2 -->|Ex 2| R[rotation matrix]
    Q --> R
    R --> C3{own frame or world frame?}
    C3 -->|Ex 3| T[pose: T D or D T]
```

| Term | Meaning in this lesson |
|---|---|
| quaternion | Four numbers for one rotation. Ours keep the scalar first: (w, x, y, z), as OpenUSD and MuJoCo do. |
| XYZW, WXYZ | The two orders of the four numbers. Isaac Lab 3.0 and SciPy (by default) use XYZW. |
| Euler angles | Three angles about X, Y and Z. A rotate op such as `xformOp:rotateXYZ` holds them. |
| rotation order | The letters of a rotate op. The first letter turns first, about the fixed axes of the parent. |
| fixed axes, moving axes | Extrinsic and intrinsic angles. Fixed axes in order XYZ give the same rotation as moving axes in order ZYX. |
| pose | A 4 x 4 matrix with a rotation and a translation. It acts on column vectors. |
| own frame | The frame of the tool, the camera or the child prim: a move multiplies on the right, `T @ D` |
| world frame | The parent frame: a move multiplies on the left, `D @ T` |
| TCP | Tool center point: the origin of the tool frame |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton` of `pixi.toml`: NumPy for the tasks; SciPy, `usd-core` 26.8 and MuJoCo 3.17.0 as oracles. Install it once with `pixi install --frozen -e newton`. |
| Oracle interpreter | Optional: the Isaac Lab 3.0 venv of [`integrations/rp1/`](../../integrations/rp1/README.md) below `$IMV_DATA`. Without it, 3 tests skip. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Background | [Lesson 01](../lesson01_usd_stage/README.md) (up axes). Matrices and vectors. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 03
pixi run --frozen -e newton python physical_ai/lesson03_frames/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 22 open tests.
The second command needs all tasks: it stops with `NotImplementedError` at the first open function.
When you finish all tasks, it writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042147, 2026-11-30) or from the test that the text names.

### Ex 1: where the scalar of a quaternion sits

A unit quaternion holds half the turn angle and the turn axis. The scalar part is the cosine of half the angle.
The pages write the four numbers in two orders: scalar first or scalar last.
Read in the wrong order, the same four numbers give another valid rotation. No error appears.

```math
\textcolor{#168874}{q} = \left(\cos\frac{\textcolor{#3078db}{\theta}}{2},\; \sin\frac{\textcolor{#3078db}{\theta}}{2}\,\textcolor{#7d6cc4}{\hat{k}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{q} &\quad \textcolor{#168874}{\textbf{quaternion}\text{: the four numbers, scalar first}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{angle}\text{: the turn about the axis}}
\\ \textcolor{#7d6cc4}{\hat{k}} &\quad \textcolor{#7d6cc4}{\textbf{axis}\text{: a unit vector}}
\end{aligned}
```

**Analogy.** A date written as 03/04. It is the 3rd of April in one country and the 4th of March in another. Both dates exist, so nothing tells you that you read it wrong.

**Do.** Fill in `to_wxyz`, `quat_mul`, `quat_rotate` and `angle_axis` with NumPy only.
SciPy, OpenUSD, MuJoCo and Isaac Lab are the oracles of the tests (`[forbid]` in `lesson.toml`).

**Observe.** The robot tuple of the Isaac Lab page is (0, 0, 0.7071068, 0.7071068) (key `quaternions.yaw_tuple`).
Read as XYZW, it turns 90 degrees about Z. Read as WXYZ, it turns 180 degrees about (0, 0.707107, 0.707107).

![Four readings: the yaw tuple in both orders, and the place pose by name and with the labels w and x swapped](figures/lesson03_quaternion_order.png)

The place pose of the Isaac ROS page names its fields (key `quaternions.place`). The fields w, x, y and z hold 0.034, 0.996, 0.066 and 0.042.

| Reading | Turn angle | Tool z | Error against the named reading |
|---|---|---|---|
| by field name | 176.1018 degrees | (0.088214, -0.062228, -0.994156): down | 0 |
| the printed numbers as XYZW | 175.184 degrees | (0.088214, 0.128707, -0.987751): still down | 168.0755 degrees |
| the labels w and x swapped | 9.79 degrees | (0.134423, -0.062228, 0.988968): up | 171.5239 degrees |

The norm of the named quaternion is 0.999646, so each function normalizes first.
The first misread keeps the tool z near down. Most of its error of 168.1 degrees is a spin about the tool axis.
Over 1000 random cases, our product agrees with MuJoCo, OpenUSD and SciPy to 1.8e-15 (key `quaternions.library_agreement`).
On 100 cases, Isaac Lab 3.0 agrees after the change from XYZW (key `isaaclab_oracle`).

**Teach back.** Which line of a config tells you the component order?

<details>
<summary>Model answer</summary>

A comment, a type name or a field name such as `XYZW` or `orientation.w`. The position of the numbers never tells you.
Without such a line, test one known rotation. A turn of +90 degrees about Z must put 0.7071 into the z and w slots.

</details>

**Gap check.** Compute the angle of the yaw tuple by hand. As XYZW, $`w = 0.7071068`$, so $`\theta = 2\arccos(0.7071068) = 90`$ degrees.
As WXYZ, $`w = 0`$, so $`\theta = 180`$ degrees. Then reread "SO-101 Robot Configuration" of the Isaac Lab page.

**Source pitfall.** The program writes quaternions in three ways.
The Isaac Lab pages write tuples in XYZW and say so in a comment. The multi-robot page writes tuples in WXYZ and says so in a comment.
The Isaac ROS page names the fields and prints w first. The ROS message itself stores x, y, z, w.
Copy the printed numbers of the ROS command into an XYZW array, and the pose turns by 168.1 degrees.
`test_ex1_the_place_quaternion_and_two_misreads` computes both misreads.

### Ex 2: in which order the three angles turn

Three angles about X, Y and Z give six rotations, one for each order of the axes.
A USD rotate op names its order. `xformOp:rotateXYZ` turns about X first, then Y, then Z. Each turn is about the fixed axes of the parent.
Libraries that read the letters "XYZ" disagree on fixed or moving axes. In SciPy, upper case means moving axes. In MuJoCo, upper case means fixed axes.

```math
\textcolor{#3078db}{R_{XYZ}(\alpha, \beta, \gamma)} = \textcolor{#7d6cc4}{R_Z(\gamma)}\,\textcolor{#c05192}{R_Y(\beta)}\,\textcolor{#168874}{R_X(\alpha)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R_{XYZ}(\alpha, \beta, \gamma)} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: of the op rotateXYZ}}
\\ \textcolor{#7d6cc4}{R_Z(\gamma)} &\quad \textcolor{#7d6cc4}{\textbf{last turn}\text{: about Z, leftmost factor}}
\\ \textcolor{#c05192}{R_Y(\beta)} &\quad \textcolor{#c05192}{\textbf{second turn}\text{: about Y}}
\\ \textcolor{#168874}{R_X(\alpha)} &\quad \textcolor{#168874}{\textbf{first turn}\text{: about X, next to the vector}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/02_rotations_transforms.py`](../../interactive_math/foundations/02_rotations_transforms.py).

**Analogy.** Directions to a house. "Turn left, then go 100 m" and "go 100 m, then turn left" use the same words. They end at different doors.

**Do.** Fill in `euler_to_matrix(angles_deg, order)` and `camera_axes(R)`.
A USD camera looks along its local -Z, and its image up is its local +Y.

**Observe.** The two camera rotations of the Isaac Sim course (key `euler.cameras`):

![Camera frustums of (0, -90, 0) and of (90, -90, 0) under rotateXYZ and rotateYXZ, with the robot forward axis](figures/lesson03_camera_orders.png)

| Angles (X, Y, Z) | Order | Looks along | Image up along |
|---|---|---|---|
| (0, -90, 0) | any | +X | +Y |
| (90, -90, 0) | `rotateXYZ` | +Y | -X |
| (90, -90, 0) | `rotateYXZ` or `rotateZYX` | +X | +Z |

Only the last row gives an upright camera that looks forward on a robot with X forward and Z up.
A camera that Kit wrote carries `xformOp:rotateYXZ`: the test asset `cube_cylinder.usda` of Newton shows it (key `euler.kit_camera`).
For all six orders, our matrices equal the rotate ops of OpenUSD to 1.1e-15 (key `euler.usd_rotate_ops`).
Our "XYZ" equals SciPy "xyz" and MuJoCo "XYZ" to 4.4e-16. It differs from SciPy "XYZ" by 0.195 or more (key `euler.case_convention`).

**Teach back.** Two tools show different pictures from the same camera angles (90, -90, 0). Name the missing fact and the two readings.

<details>
<summary>Model answer</summary>

The rotation order. Under `rotateXYZ` the camera looks along +Y with its image up along -X.
Under `rotateYXZ` it looks along +X with its image up along +Z.

</details>

**Gap check.** The building page sets only "-90 degrees on the Y-axis". With X and Z at 0, where does the image up point?
Along +Y, to the left of a robot with X forward. Which X angle makes the image upright under `rotateYXZ`? 90 degrees.
Then reread "Position and Rotate the Camera" of the ingesting page.

**Source pitfall.** The ingesting page gives the camera rotation as "90, -90, 0.0" and no order. The precision page also enters "Rotate (X, Y, Z)" without an order.
The three angles look forward under `rotateYXZ`, the order of a camera that Kit writes. Under `rotateXYZ` they look sideways.
`test_ex2_the_course_camera_rotations` and `test_ex2_kit_writes_cameras_with_rotate_yxz` show both readings.

### Ex 3: on which side a move multiplies

A move $`D`$ of a pose $`T`$ has two meanings. In the own frame of the tool, the product is $`T D`$. In the world frame, it is $`D T`$.
A turn in the tool frame keeps the TCP in place. The same turn in the world frame swings the TCP around the world axis.

```math
\textcolor{#3078db}{T_{\mathrm{own}}} = \textcolor{#168874}{T}\,\textcolor{#c05192}{D}, \qquad \textcolor{#3078db}{T_{\mathrm{world}}} = \textcolor{#c05192}{D}\,\textcolor{#168874}{T}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{T_{\mathrm{own}}} &\quad \textcolor{#3078db}{\textbf{moved pose}\text{: D in the tool frame}}
\\ \textcolor{#168874}{T} &\quad \textcolor{#168874}{\textbf{pose}\text{: before the move}}
\\ \textcolor{#c05192}{D} &\quad \textcolor{#c05192}{\textbf{move}\text{: a turn, a shift or both}}
\\ \textcolor{#3078db}{T_{\mathrm{world}}} &\quad \textcolor{#3078db}{\textbf{moved pose}\text{: D in the world frame}}
\end{aligned}
```

Drag the numbers in [`interactive_math/foundations/02_rotations_transforms.py`](../../interactive_math/foundations/02_rotations_transforms.py).

A world turn by the angle $`\theta`$ about a unit axis moves a point by a chord.

```math
\textcolor{#bd601c}{\lVert \Delta p \rVert} = 2 \sin\frac{\textcolor{#3078db}{\theta}}{2}\, \textcolor{#7d6cc4}{\lVert p_{\perp} \rVert}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\lVert \Delta p \rVert} &\quad \textcolor{#bd601c}{\textbf{shift}\text{: of the TCP}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{angle}\text{: of the world turn}}
\\ \textcolor{#7d6cc4}{\lVert p_{\perp} \rVert} &\quad \textcolor{#7d6cc4}{\textbf{lever}\text{: distance of the TCP to the axis}}
\end{aligned}
```

**Analogy.** "Turn right" said to a driver and "turn east" said to a driver. The first one depends on the car, the second one on the map.

**Do.** Fill in `pose(q, t)`, `compose_local(T, D)` and `compose_world(T, D)`.

**Observe.** A tool turns again and again by 12 degrees about X (key `frames.gif`). The left tool turns in its own frame, the right one in the world frame:

![A tool turned about X of its own frame (the TCP stays) and about X of the world frame (the TCP circles)](figures/lesson03_local_world.gif)

The TCP moves 0 m in the own frame. In the world frame it moves 0.136 m on each step.
For one turn of 30 degrees, the TCP moves 0.301832 m, and the chord formula gives 0.301832 m (key `frames.tool_point`).

The bootcamp defines LEFT as HOME shifted by -15 along X of the parent (key `frames.named_poses`).
The page gives no numbers for HOME. This lesson puts HOME at (40, 10, 75) with a yaw of 35 degrees.
LEFT lands at (25, 10, 75) each time you press it. A jog of -15 twice lands at (10, 10, 75).
The same shift in the own frame of the cube lands at (27.712719, 1.396353, 75).

The S2R camera event multiplies its random turn on the right, in the camera frame.
Take a camera turned by (60, 0, 90) degrees and 1000 random turns (key `frames.camera_delta`). The two sides differ by up to 7.2049 degrees.
The random turns themselves reach at most 4.9612 degrees. So the side matters more than the noise itself.
On 100 cases, `compose_local` equals `combine_frame_transforms` of Isaac Lab (key `isaaclab_oracle`).

**Teach back.** Why does pressing LEFT twice give the same pose, while a jog of -15 twice does not?

<details>
<summary>Model answer</summary>

LEFT builds its target from the recorded HOME each time: $`D \, T_{\mathrm{HOME}}`$. The result does not depend on the current pose.
A jog multiplies onto the current pose, so each press adds another shift.

</details>

**Gap check.** The teleoperation page maps "Rotate arm along x-axis" to two keys and names no frame. Its text moves the arm "about the tool center point".
Which product keeps the TCP fixed? $`T D`$, the own frame. A TCP sits 0.5 m from a world axis. A world turn of 60 degrees shifts it by $`2 \sin(30^\circ) \cdot 0.5 = 0.5`$ m.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Where does the scalar sit in Isaac Lab 3.0, in OpenUSD and in MuJoCo? | Lesson 09 (grasp poses) and lesson 11 (the SO-101 task) |
| Which axis does `rotateXYZ` turn first? | Lesson 05 (URDF angles) and lesson 07 (camera poses) |
| Does $`T D`$ move a pose in its own frame or in the world frame? | Lesson 09 (grasps relative to an object) |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Adding Sensors (building and ingesting) | The camera creation in the Isaac Sim interface | Isaac Sim does not install here (lesson 00, Ex 3). The lesson computes the camera axes with `pxr`. |
| SO-101 Robot, Vial and Rack Scene | The inspection run `isaaclab zero_agent` of the tutorial | It needs the tutorial repository. The tests call only the math module of Isaac Lab 3.0. |
| Pick and Place Simulation | The Isaac ROS pick and place with cuMotion and FoundationPose | Docker and Isaac ROS containers. The lesson checks the place quaternion only. |
| Teleoperation | The teleoperation app of Isaac for Healthcare | It drives Isaac Sim. Ex 3 shows the two frames of a move. |
| Sim-to-Real Strategy 1 | Teleoperation in the course container | Docker and the SO-101 arm. Ex 3 compares the two sides of the random turn. |
| Using Precision Tools | The transform widget and grid snapping of Kit | Kit does not run here. Ex 2 covers the rotate fields. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `to_wxyz(q, order)` | Ex 1 | (w, x, y, z), for shapes (4,) and (n, 4) |
| `quat_mul(a, b)` | Ex 1 | The Hamilton product: b turns first |
| `quat_rotate(q, v)` | Ex 1 | v turned by q |
| `angle_axis(q)` | Ex 1 | (angle in degrees in [0, 180], unit axis) |
| `euler_to_matrix(angles_deg, order)` | Ex 2 | The 3 x 3 rotation of a USD rotate op |
| `camera_axes(R)` | Ex 2 | `{"look", "up", "right"}` of a USD camera |
| `pose(q, t)` | Ex 3 | The 4 x 4 pose |
| `compose_local(T, D)` | Ex 3 | $`T D`$: the move in the own frame |
| `compose_world(T, D)` | Ex 3 | $`D T`$: the move in the world frame |

The solution uses NumPy only, so every lesson environment can load it: `course.load("03", "solution")`.

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 03` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 03 euler_to_matrix` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson03_frames/run.py` | Writes the figures, the GIF and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 03` | `DONE`: 22 passed in 4.8 s, with the 3 Isaac Lab oracle tests (CPU, job 26042147) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 03` | `OPEN`: 22 open, 0 failed (job 26042147) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 03` | 3 PNG files, 1 GIF and `results.json`; `run.py` 8.7 s (job 26042147) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 03` | 10 references, every fact on its page (job 26042147) |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 03` | 0 findings in 8 files (job 26042147) |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 03` | 0 errors (job 26042147) |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="01 02 03" slurms/physical_ai.sh` | Job 26042147: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson03_frames/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson03_frames/README.md` | 0 errors |
| Public readiness | `pixi run --frozen -e pora python tools/public_export.py check physical_ai/lesson03_frames` | 0 findings |

| Not tested | Reason |
|---|---|
| Rotation orders with a repeated axis, such as ZXZ | USD rotate ops use three different axes. The pages use none of the others. |
| Scale and shear in a pose | The lesson composes rotations and translations only. |
| Isaac Lab 2.x | The oracle venv holds Isaac Lab 3.0 (isaaclab 28.0.0) only. |
