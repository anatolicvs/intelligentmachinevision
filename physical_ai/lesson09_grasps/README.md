# Lesson 09: a grasp is a pose in the object frame

## Overview

A grasp file stores where the gripper sits relative to the object, not where it sits in the world.
The robot turns each grasp into a target of its own base frame. A 5-joint arm reaches only some of those targets, and friction must then carry the load.
So one grasp often fails where a set of grasps succeeds. This lesson builds that chain for the SO-101 and a small box.

| Item | Value |
|---|---|
| Sources | Isaac ROS, [Grasp Authoring](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-ros/latest/accelerating-ros-2-with-nvidia-gpu-powered-libraries-and-ai-models/03-grasp-authoring.html): sections "Using the Grasp Editor" and "Configure Frames" |
| | The same page: section "Generate Multiple Grasps and Export" |
| | Isaac ROS, [Pick and Place Simulation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-ros/latest/accelerating-ros-2-with-nvidia-gpu-powered-libraries-and-ai-models/04-pick-and-place-simulation.html): section "Launch the Core Stack" |
| | Going Further With Robotics, [Control the Robot Using an IK Solver](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/07-control-robot-ik-solver.html): section "Controlling the robot" |
| | Newton course, [Inverse Kinematics](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/newton-fundamentals/inverse-kinematics.html): section "How Newton IK Works" |
| | Isaac Lab, [SO-101 Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/02-so101-robot.html): the page introduction and section "SO-101 Robot Configuration" |
| | Isaac Lab, [Vial and Rack Scene](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/03-vial-and-rack.html): section "Setting the Vial Mass" |
| | Sim-to-Real SO-101, [LeRobot: Background and Community](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/04-lerobot.html): section "Joint Configuration" |
| | Physical AI Agent Bootcamp, [Pick Up the Physical World](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-2-simready-physics/pick-and-package.html): section "Physics-Picker Experience" |
| Open code and models | MuJoCo Menagerie `robotstudio_so101` (Apache-2.0): the arm, its joint limits and its jaws. Isaac Lab 3.0.0 (BSD-3-Clause): `DifferentialIKController`, the oracle of the inverse kinematics step. |
| Your file | [`exercise.py`](exercise.py): 8 functions in 3 tasks, and 2 functions in the extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): frames, the box and its grasp set, the SO-101 kinematics, inverse kinematics, the hold trial, the figures |
| Related code in this repository | [`tools/hero_arm_apple.py`](../../tools/hero_arm_apple.py): an SO-ARM100 picks an apple in MuJoCo, with multi-start inverse kinematics and jaw forces |
| Time | About 2 hours |
| After this lesson | You can turn a stored grasp into a target of the robot base. You can tell why a 5-joint arm misses a target before you run any solver. You can measure the heaviest box that a grasp holds. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    G[grasp set: tool frames in the box frame] --> W[Ex 1: box pose in the world]
    W --> B[target in the base frame, and its pre-grasp]
    B --> P{Ex 2: approach gap small?}
    P -->|no| X[skip: no joint vector reaches it]
    P -->|yes| K[inverse kinematics: grasp and pre-grasp]
    K -->|both reached| H[Ex 3: close, lift, hold]
    K -->|missed| N[next grasp of the set]
    H -->|friction holds| S[pick]
```

| Term | Meaning in this lesson |
|---|---|
| frame | A position and an orientation, written as a 4 x 4 transform |
| tool frame | The frame of the gripper. Its z axis is the approach (palm to finger tips). Its x axis points from the fixed jaw to the moving jaw. |
| grasp | A tool frame in the object frame. A grasp set lists several. |
| pre-grasp | The grasp frame moved back along its own approach axis. The gripper comes from there in a straight line. |
| approach gap | The smallest approach error that the 5-joint arm must accept for a tool frame |
| pickable | The arm reaches the grasp and the pre-grasp of at least one grasp of the set |
| hold trial | Close the jaws on the box, lift 5 cm and hold 1 s. Then measure how far the box moved in the gripper. |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pora` (MuJoCo 4.0.1, NumPy, SciPy). Install it once with `pixi install --frozen -e pora`. |
| Model | `third_party/mujoco_menagerie/robotstudio_so101/` (a git submodule of this repository) |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Isaac Lab interpreter | Optional. One `oracle` test runs Isaac Lab's controller in the venv of [`integrations/rp1/`](../../integrations/rp1/README.md). Without it the test skips. |
| Background | Rigid transforms and quaternions ([`mobile_robotics/sheet01_transforms/`](../../mobile_robotics/sheet01_transforms/README.md)) |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 09
pixi run --frozen -e pora python physical_ai/lesson09_grasps/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 14 open tests.
The second command writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042765, 2026-11-30) or from the test that the text names.
The box is 3 cm thick, 6 cm long and 5 cm tall. The jaws close across its 3 cm.
The robot base sits as in the vial task of the Isaac Lab course. It turns +90 degrees about the world z axis.

### Ex 1: a grasp is a transform

A grasp holds the tool frame relative to the object. When the box moves, the grasp moves with it, and the file stays the same.
The robot needs the target in its own base frame, so it chains three transforms.
The pre-grasp moves back along the tool's own approach axis, not along the world's vertical.

```math
\textcolor{#3078db}{T_{bg}} = \textcolor{#168874}{T_{wb}}^{-1} \, \textcolor{#168874}{T_{wo}} \, \textcolor{#7d6cc4}{T_{og}}, \qquad \textcolor{#3078db}{T_{bp}} = \textcolor{#3078db}{T_{bg}} \, \mathrm{Trans}(0, 0, -\textcolor{#7d6cc4}{b})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{T_{bg}} &\quad \textcolor{#3078db}{\textbf{grasp target}\text{: the tool frame in the base frame}}
\\ \textcolor{#168874}{T_{wb}} &\quad \textcolor{#168874}{\textbf{robot base}\text{ in the world}}
\\ \textcolor{#168874}{T_{wo}} &\quad \textcolor{#168874}{\textbf{object pose}\text{ in the world, from perception}}
\\ \textcolor{#7d6cc4}{T_{og}} &\quad \textcolor{#7d6cc4}{\textbf{grasp}\text{: the tool frame in the object frame}}
\\ \textcolor{#3078db}{T_{bp}} &\quad \textcolor{#3078db}{\textbf{pre-grasp}\text{ in the base frame}}
\\ \textcolor{#7d6cc4}{b} &\quad \textcolor{#7d6cc4}{\textbf{back-off}\text{ along the approach axis: 5 cm}}
\end{aligned}
```

**Analogy.** A key that fits only some locks. The cut of the key does not change when you carry it to another door.

**Do.** Fill in `invert(t)`, `grasp_in_base(t_world_base, t_world_obj, t_obj_grasp)` and `pregrasp(t_base_grasp, back)`.
`helpers.grasp_set()` gives five grasps in our own JSON schema: three from the top, two from the ends.
The wrist-roll axis passes 8 mm from the fixed jaw. So each grasp frame sits 7 mm from the box centre.

**Observe.** The grasp set in the box frame, and the same grasps on three box poses (key `transform.grasps`):

![The grasp set in the box frame and on three box poses](figures/lesson09_grasp_set.png)

The composed frames equal the site frames that MuJoCo computes for a free box, to $`4.4 \times 10^{-16}`$ (key `transform.mujoco_max_abs_diff`).
For the end grasp, the pre-grasp lies 5 cm back on the approach line. A back-off along the world z would put it 7.07 cm from there (key `transform.end_grasp_backoff`).
The run also writes the set as [`figures/lesson09_grasps.json`](figures/lesson09_grasps.json).

**Teach back.** A camera finds the box rotated by 90 degrees. Which of the three transforms changes, and which stays as it was?

<details>
<summary>Model answer</summary>

Only the object pose in the world changes. The grasp file and the base pose stay the same.
The chain then gives new targets in the base frame for every grasp of the set.

</details>

**Gap check.** Rotate the box by 90 degrees about z, and recompute the end grasp by hand.
Its approach turns from $`-y`$ of the box into $`+x`$ of the world.
Then reread "Configure Frames" of the grasp authoring page. It picks a gripper frame and an object frame before it records anything.

**Source pitfall.** The grasp authoring page names both directions of the same transform.
"Using the Grasp Editor" describes the gripper with respect to the object. "Configure Frames" captures the object with respect to the gripper.
The two are inverses. Mix the two, and the end grasp lands more than 2 cm off (`test_ex1_the_direction_of_a_stored_grasp_matters`).

### Ex 2: a 5-joint arm reaches only some poses

The SO-101 has five arm joints. The pan joint turns a vertical plane about the base axis. The next three joints swing the wrist inside that plane, and the wrist roll turns about the approach axis.
So the approach axis always lies in the vertical plane through the base axis and the tool point.
A target whose approach leaves that plane has an approach gap. No joint vector reaches it, and a solver need not try.

```math
\textcolor{#bd601c}{\varepsilon} = \arcsin \left| \textcolor{#3078db}{\mathbf{a}} \cdot \textcolor{#7d6cc4}{\mathbf{n}} \right|
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\varepsilon} &\quad \textcolor{#bd601c}{\textbf{approach gap}\text{: the smallest approach error}}
\\ \textcolor{#3078db}{\mathbf{a}} &\quad \textcolor{#3078db}{\textbf{approach axis}\text{ of the target tool frame}}
\\ \textcolor{#7d6cc4}{\mathbf{n}} &\quad \textcolor{#7d6cc4}{\textbf{plane normal}\text{: horizontal, normal to the base-tool plane}}
\end{aligned}
```

**Analogy.** A desk lamp with a turntable and a hinged arm. It points anywhere in the plane of its arm. To point sideways, it must first turn the whole plane.

**Do.** Fill in `approach_gap(t_base_tcp, pan_axis_xy)` and `pickable(t_world_base, t_world_obj, grasps, reach, pan_axis_xy)`.
`pickable` returns the first grasp of the list whose pre-grasp and grasp `helpers.reach` both reaches. It skips each frame with a gap above 3 degrees.
`helpers.reach` runs damped least squares from several starts. Its step equals Isaac Lab's `DifferentialIKController` with the method "dls" (`test_helper_dls_step_equals_isaac_lab`).

**Observe.** Take 259 random joint vectors with the tool point more than 5 cm from the base axis.
Their gap stays below 0.18 degrees (key `reach.gap_of_reachable_frames`).
The 0.18 degrees come from the model: the wrist-roll axis passes 0.18 mm beside the pan axis (key `reach.arm_plane_offset_m`).
A target that tilts the approach sideways keeps its gap after the best solver run (`test_ex2_no_joint_vector_beats_the_gap`).
`helpers.reach` finds 60 of 60 reachable frames low in front of the robot (key `reach.ik_complete`). It finds 98 of 100 random reachable frames.

200 upright boxes with a random yaw, 12 to 34 cm from the base axis (key `reach.share`):

![The share of boxes that 1, 3 and 5 grasps can pick, and where](figures/lesson09_share.png)

| Grasp set | Pickable boxes |
|---|---|
| 1 grasp: top centre | 50.5 % |
| 3 grasps: and two shifted top grasps | 58.5 % |
| 5 grasps: and two end grasps | 58.5 % |

The shifted top grasps add 8 points at the edge of the reach (key `reach.first_grasp_counts`).
The end grasps add none in 200 poses. Their approach is horizontal, so it must point at the base axis within 3 degrees. A random yaw rarely gives that.

**Teach back.** The planner of the course picked a side grasp for a box on its side. Why does our SO-101 never use its end grasps?

<details>
<summary>Model answer</summary>

The planner of the course drives a UR10e with six joints. It can turn the approach to any direction at a reachable point.
The SO-101 has five joints. A horizontal approach must point at its base axis. So a side grasp works only for boxes that face the robot.

</details>

**Gap check.** A box at the azimuth 0 with its long axis across the radius: its end grasp approaches sideways. Compute the gap: 90 degrees.
`test_ex2_pickable_skips_frames_with_a_gap` checks that `pickable` then calls no solver. Then reread "Controlling the robot" of the IK page: it only warns on an unreachable target.

### Ex 3: friction must carry the weight

A grasp that the arm reaches can still fail. The jaws press with a normal force, and only friction holds the box against gravity.
Each contact carries at most the friction coefficient times its normal force.

```math
\textcolor{#3078db}{m_{\max}} = \frac{\textcolor{#c05192}{\mu} \sum_{j} \textcolor{#168874}{N_{j}}}{\textcolor{#7d6cc4}{g}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{m_{\max}} &\quad \textcolor{#3078db}{\textbf{heaviest box}\text{ that friction can hold [kg]}}
\\ \textcolor{#c05192}{\mu} &\quad \textcolor{#c05192}{\textbf{friction coefficient}\text{ of box and jaws}}
\\ \textcolor{#168874}{N_{j}} &\quad \textcolor{#168874}{\textbf{normal force}\text{ of jaw } j \text{ [N]}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: 9.81 m/s}^2}
\end{aligned}
```

**Analogy.** Carrying a book between two flat hands. Press harder, or use rubber gloves, and a heavier book stays.

**Do.** Fill in `friction_limit(normal_forces, mu, g)`, `held(trial, lift, slip_tol)` and `heaviest(trial, lo, hi, tol)`.
`helpers.hold_trial(mass, mu)` closes the SO-101 jaws on the box with a torque limit of 0.2 N m. It lifts 5 cm and holds 1 s.
A held box rises at least 4.5 cm. During the hold it moves less than 2 mm in the gripper.

**Observe.** The hold trials at a friction coefficient of 0.3 (key `hold.trials`):

![How far the box moves in the gripper, against its mass](figures/lesson09_hold.png)

The jaws press with 2.55 N and 2.53 N on a light box in the air (key `hold.limits`).

| Friction coefficient | Friction limit | Heaviest held box, bisection | Ratio |
|---|---|---|---|
| 0.3 | 0.156 kg | 0.150 kg | 0.966 |
| 0.6 | 0.310 kg | 0.296 kg | 0.954 |

The bisection stops at 0.01 kg. The closed form predicts the heaviest box within 5 %.
The vial of the Isaac Lab course weighs 0.02 kg, so this grasp holds it with a wide margin.
In the animation the box of 0.1 kg rises with the jaws. The box of 0.4 kg stays on the table:

![A held box and a box that stays on the table](figures/lesson09_hold.gif)

**Teach back.** Your grasp test passes in simulation, and the real box slips. Name two numbers of the hold trial that you check first.

<details>
<summary>Model answer</summary>

The friction coefficient of the contact pair, and the normal force that the real gripper gives.
Their product over g must exceed the mass of the box.

</details>

**Gap check.** Compute the limit by hand: $`0.3 \cdot (2.55 + 2.53) / 9.81 = 0.155`$ kg. The table gives 0.156 kg from the unrounded forces.
Then reread "Setting the Vial Mass" of the vial scene page for the mass of the course object.

**Source pitfall.** The grasp authoring page asks you to switch gravity back on for the box. It calls this a workaround for a known issue.
Without gravity a grasp test proves nothing about friction. `test_ex3_with_gravity_off_every_box_is_held` shows it.
Take a box of 0.4 kg at a friction coefficient of 0.3 (key `hold.trials`). It slips out with gravity and stays in the jaws without it.

**Source pitfall.** The LeRobot page of the Sim-to-Real course calls the SO-101 gripper a parallel jaw gripper.
In the Menagerie model the moving jaw turns on a hinge. Between the openings 0.1 rad and 0.5 rad its face turns by 22.9 degrees (`test_fact_five_arm_joints_and_a_rotating_jaw`).
So the jaw faces are parallel at one opening only. A box of another width meets a tilted face.

### Extension: move a body by force, not by its pose

The agent bootcamp builds a picker that drags a simulated object. It forbids moving the object by writing its pose: a force moves it, and the simulation keeps control.
A spring-damper force pulls the object towards the pointer. Contacts can then stop it, as they stop a real hand.
With the critical damping the object reaches its target fastest without overshoot.

```math
\textcolor{#3078db}{F} = \textcolor{#c05192}{k} \, (\textcolor{#168874}{x_{T}} - \textcolor{#3078db}{x}) - \textcolor{#c05192}{c} \, \textcolor{#3078db}{v}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{F} &\quad \textcolor{#3078db}{\textbf{drag force}\text{ on the body [N]}}
\\ \textcolor{#c05192}{k} &\quad \textcolor{#c05192}{\textbf{spring}\text{: 20 N/m here}}
\\ \textcolor{#168874}{x_{T}} &\quad \textcolor{#168874}{\textbf{target}\text{: where the pointer is}}
\\ \textcolor{#3078db}{x} &\quad \textcolor{#3078db}{\textbf{position}\text{ of the body}}
\\ \textcolor{#c05192}{c} &\quad \textcolor{#c05192}{\textbf{damping}\text{ of the drag [N s/m]}}
\\ \textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speed}\text{ of the body}}
\end{aligned}
```

The critical damping is $`c = 2\sqrt{k m}`$ for a body of mass $`m`$.

**Analogy.** A sledge on a rope. You pull, a wall stops the sledge, and the rope stretches. Nobody carries the sledge into the wall.

**Do.** Fill in `drag_force(x, v, target, k, c)` and `critical_damping(k, mass)`. `helpers.drag_run` applies your force to a free box in MuJoCo, with a wall in its way.

**Observe.** A critically damped drag of 5 cm, and a target behind a wall (key `drag`):

![A drag by force against a teleport into a wall](figures/lesson09_drag.png)

The critical damping is 2.83 N s/m. MuJoCo follows the closed form $`x_T - x_T (1 + \omega t) e^{-\omega t}`$ within 0.44 % of the travel (key `drag.free_max_error_of_travel`).
The drag towards a target behind the wall stops the box at the wall (key `drag.wall_drag`). It rests at 100.2 mm with a speed near 0.
The teleport puts the box 20 mm into the wall. The contact solver then throws it out at 0.37 m/s, and it travels on (key `drag.wall_teleport`).

`test_ext_a_teleport_into_a_wall_launches_the_box` checks both runs.

**Teach back.** Why does the teleport throw the box out of the wall, while the drag stops it there?

<details>
<summary>Model answer</summary>

The teleport puts the box 20 mm deep into the wall in one step. The contact solver pushes it out with a large force, and that force gives the box its speed.
The drag lets the contact act from the first touch. The box goes at most 5.9 mm into the wall (key `drag.wall_drag`). The spring then presses it against the wall.

</details>

**Gap check.** Compute the critical damping by hand: $`2\sqrt{20 \cdot 0.1} = 2.83`$ N s/m.
Then reread "Physics-Picker Experience" of the bootcamp page. It names the pose write that the picker avoids.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which transform of the grasp chain changes when the object moves? | Lesson 11 (the vial pose in the observation) |
| Why does a 5-joint arm miss a sideways approach? | Lesson 14 (the SO-101 and its joint limits) |
| What decides the heaviest object that a grasp holds? | Lesson 14 (the real gripper of the SO-101) |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac ROS, Grasp Authoring | The Grasp Editor of Isaac Sim and its YAML export | Isaac Sim does not install here (lesson 00). The lesson writes its own JSON schema. |
| Isaac ROS, Pick and Place Simulation | cuMotion, FoundationPose, RT-DETR and the UR10e scene | Isaac ROS containers need Docker and the course assets |
| Going Further With Robotics, Control the Robot Using an IK Solver | The follow-target example and its target cube | Isaac Sim with a display |
| Newton course, Inverse Kinematics | Newton's batched IK on the Franka | The SO-101 lessons run in `pora`, without Newton. The lesson uses damped least squares in MuJoCo. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `invert(t)` | Ex 1 | 4 x 4 inverse |
| `grasp_in_base(t_world_base, t_world_obj, t_obj_grasp)` | Ex 1 | Tool frame in the base frame |
| `pregrasp(t_base_grasp, back)` | Ex 1 | Pre-grasp frame |
| `approach_gap(t_base_tcp, pan_axis_xy)` | Ex 2 | Degrees |
| `pickable(t_world_base, t_world_obj, grasps, reach, pan_axis_xy, back=0.05, max_gap=3.0)` | Ex 2 | Index of the first executable grasp, or `None` |
| `friction_limit(normal_forces, mu, g=9.81)` | Ex 3 | kg |
| `held(trial, lift=0.05, slip_tol=0.002)` | Ex 3 | `bool` |
| `heaviest(trial, lo, hi, tol=0.005)` | Ex 3 | kg |
| `drag_force(x, v, target, k, c)` | Extension | N |
| `critical_damping(k, mass)` | Extension | N s/m |

Public helpers for later lessons. Load them with `course.sibling("09", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `grasp_set` | `grasp_set(box=BOX) -> list[dict]` | Five grasps: name, position, quaternion WXYZ, approach |
| `base_pose` | `base_pose() -> 4 x 4` | The robot base of the vial task in the world |
| `fk`, `jacobian` | `fk(q) -> 4 x 4`, `jacobian(q) -> 6 x 5` | Tool frame and Jacobian of the SO-101, base frame |
| `reach` | `reach(t_base_tcp) -> {"ok", "q", "pos_err_m", "ang_err_deg"}` | Damped least squares from several starts; 2 mm and 3 degrees |
| `hold_trial` | `hold_trial(mass, mu, squeeze_nm=0.2, gravity=True) -> dict` | Close, lift 5 cm, hold 1 s in MuJoCo |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 09` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 09 approach_gap` | Prints our solution of one function |
| `pixi run --frozen -e pora python physical_ai/lesson09_grasps/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 09` | `DONE`: 17 passed in 23.8 s (job 26042765) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 09` | `OPEN`: 14 open, 3 passed, 0 failed (job 26042765) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 09` | 4 PNG files, 1 GIF, the grasp file and `results.json`; `run.py` 78.7 s (job 26042765) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 09` | 11 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 09` | 0 findings |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 09` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="09 10 11" slurms/physical_ai.sh` | Job 26042765: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson09_grasps/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson09_grasps/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| Collisions of the arm with the table or the box on the way | `reach` checks kinematics only |
| The full arm lifting the box | The hold trial fixes the arm joints. It tests the jaws and friction, not the shoulder torque. |
