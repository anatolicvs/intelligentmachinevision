# Lesson 05: a joint is one frame written twice

## Overview

A URDF file and a USD file describe the same robot in two ways.
URDF hangs each child link at its joint. USD keeps the links as separate rigid bodies and writes each joint frame twice: once in each body.
A converter is right when both copies of every joint frame land on the same place in the world.
This lesson derives the frame values of the Isaac Sim course and writes a converter. An audit checks it against an independent importer.

| Item | Value |
|---|---|
| Sources | Isaac Sim course, [Building a Simple Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/01-building-a-simple-robot.html): sections "Preparing the Chassis" and "Creating and Positioning the Wheels" |
| | The same page: section "Configuring the Revolute Joint" |
| | Isaac Sim course, [Importing URDF Assets](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/ingesting-robot-assets-and-simulating-your-robot-in-isaac-sim/01-importing-urdf-assets.html): sections "Introduction to the Carter Robot" and "Open the URDF Importer" |
| | Isaac Sim course, [Preparing the Simulation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/ingesting-robot-assets-and-simulating-your-robot-in-isaac-sim/02-preparing-the-simulation.html): sections "Run the Simulation" and "Add the Differential Controller" |
| | Going Further With Robotics, [Anatomy of a Robot Asset Structure](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/01-anatomy-of-robot-asset-structure.html): section "URDF Overview" |
| | Isaac Lab, [SO-101 Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-lab/latest/train-a-robot-arm/02-so101-robot.html): the opening of the page |
| | Sim-to-Real SO-101, [Strategy 4: SAGE](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/15-strategy4-sage.html): section "Sources of the Sim-to-Real Gap" |
| Your file | [`exercise.py`](exercise.py): 5 functions in 3 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): a URDF reader, rotations, the USD writer, the SimpleRobot as URDF and as a GUI stage, Newton tables, figures |
| Robots | The SimpleRobot of the Isaac Sim course, as our URDF from the page dimensions. Our arm, Newton's cartpole. |
| | The TurtleBot3 Lime of [`third_party/turtlebot3-lime-isaac-sim`](https://github.com/an-robotics/turtlebot3-lime-isaac-sim/tree/15eb2f6abe7946cb8f9ec387d403e49c1b228ae6) (Apache-2.0) |
| Time | About 2 hours |
| After this lesson | You can derive the local frames of a joint from two body poses. You can convert a URDF joint, its limits and its inertia to USD. You can prove a conversion with an independent importer. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.
The SAGE page lists conversion errors from CAD to URDF to USD as one source of the sim-to-real gap.

```mermaid
flowchart LR
    U[URDF file] --> P[helpers.parse_urdf]
    P --> J[Ex 2: usd_joint, mass_spec]
    J --> W[helpers.convert: USD file]
    W --> NU[Newton add_usd]
    U --> NR[Newton add_urdf]
    NU --> T1[table and poses]
    NR --> T2[table and poses]
    T1 --> A[Ex 3: audit]
    T2 --> A
    F[Ex 1: local_frames] --> J
```

| Term | Meaning in this lesson |
|---|---|
| link | A rigid part of a URDF robot. The converter writes one USD rigid body for each link. |
| joint frame | The frame in which a joint turns or slides. Its X, Y or Z axis is the joint axis in USD. |
| body0, body1 | The two bodies of a USD joint: the parent and the child |
| localPos0, localRot0 | The joint frame in the local space of body0. `localPos1` and `localRot1` give it in body1. |
| frame gap | The angle and the distance between the two world frames that the two bodies give |
| continuous joint | A URDF revolute joint without limits, for example a wheel |
| mimic joint | A joint that follows another joint: follower = multiplier times leader plus offset |
| fixed base | A fixed joint between the world and the root link. A floating base adds 6 degrees of freedom. |
| articulation root | The USD API `ArticulationRootAPI`. It marks the subtree that forms one articulation. |
| principal axes | The axes in which an inertia tensor is diagonal |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton`: pxr 26.8, Newton 1.8.0, SciPy and trimesh in one interpreter. `check.py` itself runs in `pora`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Assets | The submodule `third_party/turtlebot3-lime-isaac-sim` for the Lime test. Newton ships the cartpole. |
| Background | [Lesson 04](../lesson04_drop_test/README.md): rigid bodies and colliders. Quaternions as in [`mobile_robotics/sheet01_transforms`](../../mobile_robotics/sheet01_transforms/README.md). |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 05
pixi run --frozen -e newton python physical_ai/lesson05_urdf_to_usd/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 17 open tests.
A task ends when that command reports `DONE`.
The second command writes your figures and results to `figures/quick/exercise/`. It leaves out the Lime robot.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042548, 2026-11-30) or from the test that the text names.

### Ex 1: one frame written twice

A USD joint names two bodies and gives its frame in the local space of each one.
The two descriptions must agree in the world. If they do not, the solver moves a body until they do.
A local position lives in the scaled space of its body, so the scale of the body divides it.
A local rotation is the rotation of the body undone, then the rotation of the joint frame.

Each body maps its local frame to the same world frame of the joint:

```math
\textcolor{#3078db}{p_J} = p_0 + R_0\,(\textcolor{#7d6cc4}{s_0} \odot \textcolor{#168874}{\ell_0}) = p_1 + R_1\,(\textcolor{#7d6cc4}{s_1} \odot \textcolor{#168874}{\ell_1}), \qquad \textcolor{#3078db}{R_J} = R_0\,\textcolor{#168874}{Q_0} = R_1\,\textcolor{#168874}{Q_1}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{p_J} &\quad \textcolor{#3078db}{\textbf{joint position}\text{: in the world}}
\\ \textcolor{#7d6cc4}{s_0} &\quad \textcolor{#7d6cc4}{\textbf{scale}\text{: of body 0, per axis}}
\\ \textcolor{#168874}{\ell_0} &\quad \textcolor{#168874}{\textbf{localPos0}\text{: authored in body 0}}
\\ \textcolor{#3078db}{R_J} &\quad \textcolor{#3078db}{\textbf{joint rotation}\text{: in the world}}
\\ \textcolor{#168874}{Q_0} &\quad \textcolor{#168874}{\textbf{localRot0}\text{: authored in body 0}}
\end{aligned}
```

The course builds the SimpleRobot in the GUI. The chassis is a cube scaled to (2, 1, 0.5). Each wheel is a cylinder with a turn of 90 degrees about X.
The joint frame keeps the axes of the chassis, so its Y axis is the axle.
Then $`Q_1 = R_1^{-1} R_0\,Q_0 = R_x(90)^{-1}`$: the course value (-90, 0, 0).

**Analogy.** A hinge drawn on two sheets of paper. You tape the sheets together so that the two drawings lie on top of each other.

**Do.** Fill in `local_frames(body0, body1, joint)` and `frame_gap(body0, body1, frames)`.
The trap: `localPos0` is not the offset in metres. pxr multiplies it by the scale of the body.

**Observe.** The front left wheel of the SimpleRobot, before and after the fix of `localRot1` (key `frames`):

![The joint frames of the SimpleRobot, before and after the fix](figures/lesson05_frames.png)

| Value | Before the fix | After the fix |
|---|---|---|
| `localRot1` as XYZ angles | (0, 0, 0) | (-90, 0, 0) |
| `localPos0` in the scaled chassis | (0.25, 0.75, 0) | (0.25, 0.75, 0) |
| pxr's reading of `localPos0` | (0.5, 0.75, 0) m | (0.5, 0.75, 0) m |
| Frame gap | 90 degrees, 0 m | 0 degrees, 0 m |
| Wheel axis where Newton puts the wheel | (0, 0, 1): the wheel lies flat | (0, -1, 0): the axle |

Newton places each child body from the parent and the two local frames. A wrong `localRot1` does not raise an error. It turns the wheel.
`test_ex1_newton_keeps_the_wheel_only_where_the_frames_agree` checks all four wheels.

**Teach back.** The course first sets `localRot0` to zero, then `localRot1` to (-90, 0, 0). Why does `localRot1` take the inverse of the wheel rotation?

<details>
<summary>Model answer</summary>

The joint frame has the axes of the chassis. The wheel prim has a turn of 90 degrees about X.
In the local space of the wheel, the same world frame therefore needs the opposite turn: -90 degrees about X.

</details>

**Gap check.** Compute `localPos0` of the rear right wheel by hand. The wheel sits at (-0.5, -0.75, 0) in the robot frame, and the chassis scale is (2, 1, 0.5).
Then reread "Configuring the Revolute Joint". Which step would change if the chassis had no scale?

### Ex 2: a converter writes each frame twice

URDF gives a joint as one origin in the parent link: the child link frame is the joint frame.
So the converter writes the origin as `localPos0` and `localRot0`, and the identity for the child side.
One twist: a USD joint turns about the X, Y or Z axis of its frame. A URDF axis can point anywhere.
The converter turns the joint frame with a rotation A, so that its X axis becomes the URDF axis:

```math
\textcolor{#168874}{Q_0} = R_{\mathrm{origin}}\,\textcolor{#7d6cc4}{A}, \qquad \textcolor{#168874}{Q_1} = \textcolor{#7d6cc4}{A}, \qquad \textcolor{#7d6cc4}{A}\,\hat{x} = \textcolor{#3078db}{a}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{Q_0} &\quad \textcolor{#168874}{\textbf{localRot0}\text{: origin and alignment}}
\\ \textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{alignment}\text{: turns X onto the URDF axis}}
\\ \textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{URDF axis}\text{: a unit vector}}
\end{aligned}
```

Three more rules complete a joint. USD writes revolute limits in degrees and prismatic limits in metres. A continuous joint is a revolute joint without limits.
A mimic joint uses the PhysX convention: follower plus gearing times leader plus offset is 0. So the gearing is minus the URDF multiplier.
For the mass, URDF gives a full inertia tensor in a tilted frame. USD wants principal moments and the rotation of their axes.

**Analogy.** A recipe from a cookbook in cups, written into a kitchen that measures in grams. Each value needs its own conversion rule.

**Do.** Fill in `usd_joint(joint)` and `mass_spec(inertial)`. `helpers.convert` writes the USD file from your values.
Two traps. A joint along -X needs a turn of 180 degrees, and the cross product of X with -X is zero. The axes of `numpy.linalg.eigh` can form a reflection.

**Observe.** Newton reads each URDF with its URDF importer and our USD file with its USD importer (key `conversions`):

| Robot | URDF joints | Bodies | Degrees of freedom | Colliders | Largest position gap | Largest rotation gap |
|---|---|---|---|---|---|---|
| SimpleRobot (floating) | 4 continuous | 5 | 10 | 5 | 0 m | 1.2e-7 rad |
| Our arm (fixed) | 1 fixed, 2 revolute, 1 prismatic with mimic | 5 | 3 | 5 | 4.2e-7 m | 2.8e-7 rad |
| Newton's cartpole (fixed) | 1 prismatic, 2 continuous | 4 | 3 | 4 | 8.4e-7 m | 1.9e-7 rad |
| TurtleBot3 Lime (floating) | 19 fixed, 2 continuous, 6 revolute, 2 prismatic | 30 | 16 | 16 | 9.6e-7 m | 3.4e-7 rad |

The gaps are the largest over 50 random joint values (10 for the Lime). They stay at the float32 precision of Newton.
Both importers give the same mimic for the arm: `slide` follows `pitch` with 0.005 plus 0.02 times its angle.
The Lime gripper mimic and its 30 masses also agree. Newton's URDF import of the Lime has 33 shapes, because it adds the visual meshes. The colliders agree: 16 and 16.

![The joints of our arm, as Newton reads the URDF and our USD](figures/lesson05_joints.png)

**Teach back.** Why can the converter write the identity for `localPos1`, but not always for `localRot1`?

<details>
<summary>Model answer</summary>

In URDF the child link frame is the joint frame, so its origin is the joint position.
`localRot1` must carry the alignment rotation A. Only a joint along X needs no alignment.

</details>

**Gap check.** The Carter of the Isaac Sim course has a wheel collider with a radius of 0.24 m.
Our SimpleRobot has wheels of radius 0.375 m. At 50 degrees per second, how fast does it drive? Lesson 06 measures it.

**Source pitfall.** The URDF page of the Isaac Sim course says that joints are children of links.
In URDF every joint is a child of the robot element. A joint written inside a link is no joint.
`test_ex2_source_pitfall_a_joint_inside_a_link_is_no_joint` moves one joint of our arm into a link. Our reader and Newton's both lose it (key `pitfalls`).

### Ex 3: the audit

A converter can write a file that loads without an error and still describes another robot.
An audit compares two independent readings of the same robot, quantity by quantity.
Here the reference is Newton's URDF importer. The test object is Newton's USD importer on our file.
The body poses at random joint values test the joint frames, because a wrong frame moves the bodies.

**Analogy.** Two clerks count the same warehouse with two different lists. Each line on which they disagree points to one mistake.

**Do.** Fill in `audit(ref, other, poses_ref, poses_other, tol)`. `helpers.model_table` and `helpers.newton_fk` give the inputs.
Two traps. The free root joint has another name in each importer. Newton stores "no limit" as $`\pm 10^{10}`$ from URDF and as infinity from USD.

**Observe.** The audit of our arm against six conversions (key `audit`):

![The audit of each conversion](figures/lesson05_audit.png)

| Conversion | Checks that fail | Worst value |
|---|---|---|
| Correct | none | |
| `localRot1` = identity | body positions, body rotations | 0.566 m, 2.094 rad |
| Revolute limits in radians | joint limits | 1.965 |
| Inertia without its rpy | inertias | 0.249 (relative) |
| Floating base instead of fixed | degrees of freedom, joint types | 6, 1 |
| Articulation root on the root link | none | |

`test_ex3_audit_finds_each_broken_conversion` requires exactly these failing checks.
It also flips the sign of the mimic gearing: then only the check `mimic` fails.

**Teach back.** Your audit passes all checks, but the robot falls through the floor in a simulation. Name a quantity that the audit does not compare.

<details>
<summary>Model answer</summary>

The collider shapes and sizes. The audit counts colliders but does not compare their geometry.
Another one: the joint drives and their gains, the topic of lesson 06.

</details>

**Gap check.** A fixed base removes the 6 degrees of freedom of a free joint. The Lime has 10 joints that move and 16 degrees of freedom: count them.
Then reread "Open the URDF Importer" of the Isaac Sim course: which option makes the base fixed?

**Source pitfall.** The course page "Preparing the Simulation" calls an articulation root on the chassis link incorrect.
For a floating base, the schema of usd-core 26.8 recommends exactly that place: the root body. Newton reads one articulation from either place.
`test_ex3_source_pitfall_both_places_of_the_articulation_root_work` shows a clean audit for both places on our fixed arm.

**Source pitfall.** The table of "Anatomy of a Robot Asset Structure" says that a fixed joint fixes the robot in place.
A fixed joint glues two links. The Lime has 19 fixed joints and still a floating base with 16 degrees of freedom (key `pitfalls.lime_fixed_joints`).

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| In which space does `localPos0` live? | [Lesson 06](../lesson06_joint_drives/README.md): the drives of the SimpleRobot wheels |
| What does a continuous URDF joint become in USD? | [Lesson 06](../lesson06_joint_drives/README.md): a wheel with a velocity drive |
| Which two importers does an audit compare, and why two? | Every lesson that converts an asset |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Sim course, Building a Simple Robot | The GUI steps: create, scale and rotate prims, the joint menu | Isaac Sim does not run here (lesson 00). `helpers.simple_robot_stage` writes the same prims with pxr. |
| Isaac Sim course, Importing URDF Assets | The URDF importer of Isaac Sim and the Carter robot | Isaac Sim does not run here, and the Carter files are course downloads. Our converter and Newton's importers replace it. |
| Isaac Sim course, Preparing the Simulation | The differential controller in OmniGraph | OmniGraph is part of Isaac Sim |
| Going Further With Robotics, the UR10e page | The ROS 2 importer node and the UR10e description | Isaac Sim with ROS 2 Humble; this repository uses Jazzy |
| Isaac Lab, SO-101 Robot | The Isaac Lab scene of the SO-101 | It needs the course repository; this lesson converts the Lime robot instead |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `local_frames(body0, body1, joint)` | Ex 1 | `(local_pos0, local_rot0, local_pos1, local_rot1)` |
| `frame_gap(body0, body1, frames)` | Ex 1 | `(angle_deg, distance_m)` |
| `usd_joint(joint)` | Ex 2 | `{"type", "axis", "local_pos0", "local_rot0", "local_pos1", "local_rot1", "lower", "upper", "mimic"}` |
| `mass_spec(inertial)` | Ex 2 | `{"mass", "com", "diagonal", "principal_axes"}` |
| `audit(ref, other, poses_ref, poses_other, tol)` | Ex 3 | Rows `{"check", "ok", "worst"}` in a fixed order |

Public helpers for later lessons. Load them with `course.sibling("05", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `parse_urdf` | `parse_urdf(path_or_text) -> dict` | Links, joints, root link |
| `simple_robot_urdf` | `simple_robot_urdf() -> str` | The SimpleRobot as URDF: wheels of radius 0.375 m at (+-0.5, +-0.75, 0) |
| `convert` | `convert(robot, out, usd_joint, mass_spec, *, floating=True, root_on="robot") -> Usd.Stage` | A USD articulation; `out=None` keeps it in memory |
| `newton_model` | `newton_model(source, *, urdf, floating=None, device="cpu")` | A finalized Newton model |
| `model_table`, `newton_fk` | `model_table(model) -> dict`, `newton_fk(model, q_by_joint) -> dict` | Facts and body poses by name |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 05` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 05 usd_joint` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson05_urdf_to_usd/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 05` | `DONE`: 18 passed in 11.8 s (CPU, job 26042548) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 05` | `OPEN`: 17 open, 1 passed, 0 failed (job 26042548) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 05` | 3 PNG files and `results.json`; `run.py` 10.4 s (job 26042548) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 05` | 10 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 05` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 05` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="05" slurms/physical_ai.sh` | Job 26042548: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson05_urdf_to_usd/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson05_urdf_to_usd/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| The geometry of the colliders | The audit counts colliders. It does not compare their shapes or sizes. |
| Planar and floating URDF joints | No single USD joint matches them; `usd_joint` raises `ValueError` |
| Isaac Sim's URDF importer | It does not run here. Newton's URDF importer is the reference. |
