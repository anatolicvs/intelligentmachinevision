# Lesson 04: a cube falls only if the stage says so

## Overview

A solver steps time for every stage. It moves only what the stage describes as a body with mass.
A drop test is therefore a test of the stage: each missing part has its own symptom.
This lesson breaks the drop test of the Isaac Sim course in nine ways. It finds each cause from the schemas alone.
Then it measures the fall itself and the unit of gravity.

| Item | Value |
|---|---|
| Sources | Isaac Sim course, [Building a Simple Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/01-building-a-simple-robot.html): sections "Creating a Visual Mesh" and "Enabling Physics in the Scene" |
| | The same page: section "Simulating Physics With a Ground Plane" |
| | Isaac Sim course, [Foundations of Isaac Sim Scripting With Python](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/developing-robots-with-sil-in-isaac-sim/04-foundations-of-isaac-sim-scripting-with-python.html): section "Write the USD API Script" |
| | Newton course, [Core Concepts and Your First Simulation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/newton-fundamentals/core-concepts.html): sections "The Solver and Simulation Loop", "Accelerating With CUDA Graph Capture" |
| | Newton course, [Controlling a Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/newton-fundamentals/robot-control.html): section "Torque Control With `Control.joint_f`" |
| | Physical AI Agent Bootcamp, [Connect ovphysx and Run the First Drop Test](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-2-simready-physics/connect-ovphysx.html): section "Run the First Drop Test" |
| | Bootcamp, [Prove the Physical Rehearsal](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-2-simready-physics/prove-the-rehearsal.html): sections "Second Drop Test: Give the World Its Rules", "Decide Before You Build" |
| | Isaac for Healthcare, [Loading Custom Assets in Isaac Sim](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/02-data-loading/02-loading-custom-assets.html): section "Add the Phantom model" |
| | Assembling Digital Twins, [Using SimReady Assets](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/using-simready-assets.html): section "Try an Asset in Your Scene" |
| Your file | [`exercise.py`](exercise.py): 9 functions in 3 tasks and one extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the stages of the drop test, Newton and MuJoCo runs, the CUDA graph loop, the figures |
| Time | About 2 hours |
| After this lesson | You can name the cause of a motionless or a vanishing cube from its schemas. You can predict the Euler error of a fall. You can state gravity in the units of a stage and convert a stage to metres. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.
The bootcamp page says it well: a motionless frame is a symptom and needs a diagnosis.
The Digital Twins page adds that a scene with an asset in it proves nothing about its simulation.

```mermaid
flowchart LR
    S[stage: prims and schemas] --> R[Ex 1: stage_report]
    R --> D[diagnose: the first missing part]
    S --> I[Newton add_usd]
    I --> M[model: bodies, shapes, gravity]
    M --> L[loop: clear, collide, step, swap]
    L --> Z[height of the cube]
    Z --> E[Ex 2: the Euler closed form]
    S --> GR[Ex 3: gravity in stage units]
    GR --> SI[to_si: the stage in metres]
    SI --> I
```

| Term | Meaning in this lesson |
|---|---|
| stage | One USD scene: the prims of its layers, with metadata such as `metersPerUnit` and `upAxis` |
| schema | A USD API on a prim, for example `UsdPhysics.RigidBodyAPI`. It adds attributes and a meaning. |
| rigid body | A prim with `RigidBodyAPI`. The solver moves it as one body. |
| collider | A prim with `CollisionAPI`. Other colliders touch it. Under a rigid body it moves with the body. |
| static collider | A collider without a rigid body above it, for example the ground plane |
| kinematic | A rigid body with `physics:kinematicEnabled`. Only its authored motion moves it. |
| physics scene | A `UsdPhysics.Scene` prim. It states gravity in stage units. |
| stage units | The length unit of the stage: `metersPerUnit` metres. The fallback of USD is 0.01 (centimetres). |
| substep | One call of `solver.step`. The Newton course runs 8 substeps for each frame of 1/60 s. |
| semi-implicit Euler | One step: first the velocity changes with the acceleration, then the position with the new velocity |
| specific force | What an accelerometer measures: acceleration minus gravity |
| CUDA graph | A recorded sequence of GPU kernel launches that one call replays |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton`: pxr 26.8, Newton 1.8.0, Warp 1.19.0 and MuJoCo 3.17.0 in one interpreter. `check.py` itself runs in `pora`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| GPU | Not needed. The tests marked `gpu` run in `slurms/physical_ai_gpu.sh`. |
| Background | [Lesson 00](../lesson00_setup/README.md): the device pin and the kernel cache. Python and NumPy. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 04
pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 18 open tests.
A task ends when that command reports `DONE`.
The second command writes your figures and results to `figures/quick/exercise/`.
The first run on a new CPU model takes longer: Warp compiles its CPU kernels once per CPU model.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042548, 2026-11-30) or from the test that the text names.
The GPU numbers come from [`figures/results_gpu.json`](figures/results_gpu.json) (Slurm job 26041731).

### Ex 1: what the solver sees

The Isaac Sim course builds the drop test in four steps. They add a visual cube, a physics scene, a body with a collider and a ground.
Each step changes what the solver sees, and each missing step has its own symptom.
The cause lives in the schemas, so a program can find it before any simulation runs.
The cause list has a fixed order: the first missing part wins.

| Cause | Stage fact | Symptom in Newton |
|---|---|---|
| `no_rigid_body` | no `RigidBodyAPI` | 0 bodies: nothing to step |
| `kinematic` | `kinematicEnabled` true | Time passes, the cube stays |
| `no_mass` | no collider, no mass | Newton gives the body mass 0. It stays. |
| `no_collider` | no collider, but a mass | The cube falls through the ground |
| `no_ground` | no static collider | The cube falls without end |
| `no_scene` | no `PhysicsScene` | None in metres. Newton keeps its default of 9.81 (Ex 3). |
| `units` | `metersPerUnit` unauthored or not 1 | A unit warning, or gravity 100 times too strong (Ex 3) |

**Analogy.** A photo of a ball does not fall. A ball needs a mass to fall, a floor to stop, and the photo needs a world with gravity.

**Do.** Fill in `stage_report(stage)` and `diagnose(report)`.
Two traps. A collider can sit on a child prim of the body. A collider without a body above it is the ground, not a body part.
Do not call Newton or pxr's physics parser: the tests use both as oracles.

**Observe.** `run.py` builds the ten stages of `helpers.CASES` and runs each one for 0.6 s in Newton (key `symptoms`):

![The height of the cube in each broken stage](figures/lesson04_symptoms.png)

| Stage | Cause | Bodies | Height after 0.6 s |
|---|---|---|---|
| `visual_mesh`, `scene_only` | `no_rigid_body` | 0 | no body |
| `kinematic` | `kinematic` | 1 | 1.0 m |
| `no_collider_no_mass` | `no_mass` | 1 | 1.0 m |
| `no_collider`, `no_ground` | `no_collider`, `no_ground` | 1 | -0.771932 m |
| `complete`, `no_scene`, `centimetres` | `ok`, `no_scene`, `units` | 1 | 0.249995 m |
| `units_unauthored` | `units` | 1 | 0.249488 m |

The tests compare the counts of `stage_report` with pxr's physics parser on each stage.
`test_ex1_the_cause_predicts_what_newton_does` checks each symptom of the table in a Newton run.
Two broken stages look complete in the figure: `no_scene` and `centimetres`. Ex 3 explains them and the stage without units.

**Teach back.** The solver steps time, but the cube does not move. Name three causes and the schema that fixes each.

<details>
<summary>Model answer</summary>

No `RigidBodyAPI`: Newton finds no body. A kinematic body: clear `kinematicEnabled`.
No collider and no authored mass: Newton gives mass 0. Add `CollisionAPI`, or `MassAPI` with a mass.

</details>

**Gap check.** Count the complete stage by hand: one body with one collider, one static collider, one scene.
Then count the bootcamp stage of "Prove the Physical Rehearsal": two rigid bodies and eleven colliders.
Which of the eleven colliders belong to a body, and which are static?

### Ex 2: how far one step falls

Newton integrates with semi-implicit Euler. Each substep first adds $`-g\,\Delta t`$ to the velocity, then moves the cube with the new velocity.
The cube therefore falls a little faster than the exact parabola. The gap grows linearly with the step and with the time.

Semi-implicit Euler from rest has a closed form for the height after n steps. Its gap to the parabola is the bias.

```math
z_n = z_0 - \frac{\textcolor{#7d6cc4}{g}\,\textcolor{#c05192}{\Delta t}^2\,n\,(n+1)}{2}, \qquad \textcolor{#bd601c}{b}(t) = \Big(z_0 - \frac{g\,t^2}{2}\Big) - z_n = \frac{\textcolor{#7d6cc4}{g}\,\textcolor{#c05192}{\Delta t}\,t}{2}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: 9.81 m/s}^2\text{ in this lesson}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{substep}\text{: the time of one solver step}}
\\ \textcolor{#bd601c}{b} &\quad \textcolor{#bd601c}{\textbf{bias}\text{: how far Euler falls ahead}}
\end{aligned}
```

The cube touches the ground at the first step n with $`n\,(n+1) \ge 2\,h / (g\,\Delta t^2)`$. Here h is the height of the gap below the cube.

**Analogy.** You walk down a slope in fixed strides. Each stride uses the speed at its end, so you stay slightly ahead of a smooth walker.

**Do.** Fill in `euler_heights(z0, g, dt, n)`, `free_fall_bias(g, dt, t)` and `impact_step(z0, half, g, dt)`.
The trap: the velocity changes first. A loop with the position first gives $`n\,(n-1)`$ instead of $`n\,(n+1)`$.

**Observe.** The cube of the course script falls from 1.0 m with an edge of 0.5 m. The loop is the loop of the Newton course: 60 frames per second, 8 substeps (key `fall`):

![Euler bias for two step sizes, and the ground force](figures/lesson04_fall.png)

| Quantity | Newton (XPBD, CPU) | Closed form |
|---|---|---|
| Bias after 0.3 s, $`\Delta t`$ = 2.083 ms | 3.0654 mm | 3.0656 mm |
| Bias after 0.3 s, $`\Delta t`$ = 1.042 ms | 1.5331 mm | 1.5328 mm |
| Ratio of the two biases | 1.9995 | 2 |
| Largest gap of the trace to `euler_heights` | 3.1e-7 m | 0 |
| First contact | step 188 (0.3917 s) | `impact_step`: 188; parabola: 0.3910 s |
| Rest height | 0.249995 m | 0.25 m |
| Ground force at rest | 1226.26 N | $`m\,g`$ = 1226.25 N (125 kg) |

The trace gap stays at the float32 precision of the solver. The ground force comes from Newton's `SensorContact` and differs from $`m\,g`$ by 1.1e-5 (key `fall.rest`).
MuJoCo drops the same cube and rests at 0.249892 m, within 1 mm of Newton (test `test_ex2_mujoco_gives_the_same_rest`).
Two CPU runs give bit-identical traces (test `test_ex2_two_cpu_runs_are_bit_identical`).
The impact force depends on the contact model. In one XPBD substep it reaches 165622 N. Then it settles at $`m\,g`$.

**Teach back.** Your simulated cube lands 0.6 ms after the parabola says. Is the solver wrong? What do you change to halve the gap?

<details>
<summary>Model answer</summary>

No. Semi-implicit Euler falls ahead of the parabola by $`g\,\Delta t\,t/2`$, and its impact step rounds up to a whole substep.
Halve the substep: the bias halves, and the impact step gets finer.

</details>

**Gap check.** Compute the bias after 0.3 s for $`\Delta t`$ = 1/480 s by hand: $`9.81 \cdot 0.0020833 \cdot 0.3 / 2`$ = 3.07 mm.
Then reread "The Solver and Simulation Loop" of the Newton course. Which line sets $`\Delta t`$?

### Ex 3: gravity in stage units

A `PhysicsScene` states gravity in the length unit of the stage. A magnitude without an authored value means Earth gravity, 9.81 m/s².
In a centimetre stage that is 981 units per second squared.
Newton reads the vector of the scene and does not convert it. Newton also reads every length as metres.
So a stage in metres works. A stage in centimetres gets a warning, and a stage without `metersPerUnit` fails without one.

USD resolves an unauthored gravity magnitude from the unit of the stage:

```math
\textcolor{#3078db}{g_{\mathrm{stage}}} = \frac{\textcolor{#168874}{9.81\ \mathrm{m/s^2}}}{\textcolor{#7d6cc4}{\mathrm{metersPerUnit}}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{g_{\mathrm{stage}}} &\quad \textcolor{#3078db}{\textbf{gravity}\text{: in stage units per second squared}}
\\ \textcolor{#168874}{9.81\ \mathrm{m/s^2}} &\quad \textcolor{#168874}{\textbf{Earth gravity}\text{: in metres}}
\\ \textcolor{#7d6cc4}{\mathrm{metersPerUnit}} &\quad \textcolor{#7d6cc4}{\textbf{stage unit}\text{: metres for one unit}}
\end{aligned}
```

`to_si` converts a stage to metres the way USD composes units. It references each root prim and scales it by `metersPerUnit`.
An authored magnitude needs the same factor, so `to_si` writes it again in the new stage.

**Analogy.** A recipe that says "add 2". Two grams and two kilograms bake different cakes.

**Do.** Fill in `resolved_gravity(stage)` and `to_si(stage)`.
Three traps. The fallback of `metersPerUnit` is 0.01, not 1. A negative or infinite magnitude means Earth gravity. The new scale op must come first in `xformOpOrder`.

**Observe.** The same cube in four stages (key `units`):

![The fall of one cube in four stages](figures/lesson04_units.png)

| Stage | Gravity in Newton | Newton warning | Fall after 0.3 s |
|---|---|---|---|
| metres, with a scene | -9.81 | none | 0.4445154 m |
| centimetres, no scene | -9.81 | `non-unit linear units are not supported` | 0.0044451 m |
| no `metersPerUnit`, with a scene | -981.00006 | none | landed after 0.0396 s |
| centimetres, after `to_si` | -9.81 | none | 0.4445154 m |

Without a scene, the centimetre cube falls 100.0012 times less than the metre cube (key `units.fall_ratio_scene_vs_no_scene_cm`).
The stage without `metersPerUnit` is the worst case. USD reads it as centimetres and resolves 981. Newton reads the lengths as metres and gives no warning.
After `to_si` the centimetre stage falls exactly like the metre stage: the largest gap is 0.0 m (key `units.to_si_max_gap_m`).
`test_ex3_gravity_equals_the_pxr_parser` compares `resolved_gravity` with pxr's parser on 12 random stages.

**Teach back.** The bootcamp stage uses Z up and centimetres. Which two numbers must you check before you trust a drop test of it in Newton?

<details>
<summary>Model answer</summary>

Author `metersPerUnit`. Newton needs the value 1, so convert the stage with `to_si` first.
The gravity magnitude of the scene must be in stage units: 981 for centimetres, or unauthored.

</details>

**Gap check.** A stage has `metersPerUnit` = 0.001 and an authored gravity of 9810. Compute the gravity in m/s²: $`9810 \cdot 0.001`$ = 9.81.
Then reread "Second Drop Test: Give the World Its Rules" of the bootcamp page. Which part of the stage does it call a contract?

**Source pitfall.** The Isaac Sim course says that the physics scene provides gravity.
Newton applies 9.81 along the up axis without any scene: the cube of the metre stage falls the same way.
`test_ex3_source_pitfall_newton_needs_no_scene_for_gravity` shows bit-identical traces with and without the scene.
The bootcamp page has the better rule: author the scene, so that no default decides the result.

**Source pitfall.** The scripting page of the Isaac Sim course sets `gravity = 9.8` with no unit.
The value is in stage units: in a centimetre stage it is 0.098 m/s² (test `test_ex3_source_pitfall_an_authored_9_8_is_in_stage_units`).

### Extension: what an accelerometer on the cube reads

An accelerometer cannot feel gravity alone. It measures the specific force: the acceleration minus gravity.

```math
\textcolor{#168874}{f} = \textcolor{#3078db}{a} - \textcolor{#7d6cc4}{g}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{f} &\quad \textcolor{#168874}{\textbf{reading}\text{: what the accelerometer reports}}
\\ \textcolor{#3078db}{a} &\quad \textcolor{#3078db}{\textbf{acceleration}\text{: of the sensor in the world}}
\\ \textcolor{#7d6cc4}{g} &\quad \textcolor{#7d6cc4}{\textbf{gravity}\text{: the vector (0, 0, -9.81) here}}
\end{aligned}
```

In free fall $`a = g`$, so the reading is 0. At rest $`a = 0`$, so the reading is +9.81 upward.

**Analogy.** In a falling lift your feet float above the scale. On the ground floor the scale shows your weight again.

**Do.** Fill in `central_accel(z, dt)` and `specific_force(acc, gravity)`.

**Observe.** The reading of the Newton trace and of the MuJoCo trace, and MuJoCo's own accelerometer (key `accelerometer`):

![The drop with the MuJoCo accelerometer reading](figures/lesson04_drop.gif)

| Source | Largest reading in the fall | Mean reading at rest |
|---|---|---|
| Newton trace, `specific_force(central_accel(z))` | 0.0090 m/s² | 9.81 m/s² |
| MuJoCo trace, the same functions | 3.2e-11 m/s² | 9.81 m/s² |
| MuJoCo accelerometer sensor | 0.0 m/s² | 9.81 m/s² |

The Newton trace has float32 heights, so its second differences carry noise of about 0.01 m/s².
At impact the MuJoCo sensor peaks at 425.6 m/s².

**Teach back.** A drone hovers at rest. What does its accelerometer read, and what does it read when the motors stop?

<details>
<summary>Model answer</summary>

At rest it reads +9.81 m/s² upward, the specific force of the thrust. With the motors off it falls freely and reads about 0.

</details>

### Extension (GPU): a CUDA graph records and does not step

The Newton course speeds up its loop with a CUDA graph. A capture records the kernel launches of one frame and runs none of them.
A replay runs the recorded launches on the recorded buffers.
So the frame in which a loop captures does not move the robot. Only the replays move it.

**Analogy.** A tape recorder records a song and plays nothing. You hear the song only when you press play.

**Do.** Read `helpers.graph_drop`. Predict the number of substeps after frames 1, 2 and 3 for each loop of the table. Then run `run.py --gpu` on a GPU node.
The speed of a graph against eager steps is the topic of `throughput` in [`fundamentals/gpu_physics/mjwarp_lab.py`](../../fundamentals/gpu_physics/mjwarp_lab.py).

**Observe.** On the H200 of job 26041731, 8 substeps for each frame (key `graph` of `results_gpu.json`):

| Loop | Substeps after frames 1, 2, 3 |
|---|---|
| Eager, no graph | 8, 16, 24 |
| Eager first frame, then capture and replay (Core Concepts) | 8, 16, 24 |
| Capture in the first frame, then replay (Controlling a Robot) | 0, 8, 16 |

The capture leaves the state as it was (test `test_gpu_capture_records_and_does_not_step`).
The replays of the Core Concepts loop equal the eager steps (test `test_gpu_replay_equals_eager_steps`).
One call of 121 frames takes 1.176 s eagerly and 0.281 s with the graph, model build included (key `graph.timing_121_frames`).
The Core Concepts page shows roughly 1376 ms and 167 ms for 120 frames on its own GPU.

**Source pitfall.** The loop of "Controlling a Robot" captures in its first GPU frame. That frame records and does not step, so the robot shows one frame of motion less.
`test_gpu_source_pitfall_capture_in_the_first_frame_loses_that_frame` reproduces it with the falling cube.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which two schemas must a cube have before it falls and stops on a ground? | [Lesson 05](../lesson05_urdf_to_usd/README.md): the converter writes them for each link |
| In which unit does a `PhysicsScene` state its gravity? | [Lesson 06](../lesson06_joint_drives/README.md): the units of a joint drive |
| Why does a smaller step reduce the Euler error? | [Lesson 06](../lesson06_joint_drives/README.md): an explicit drive diverges at a large step |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Sim course, Building a Simple Robot | The Play button, the menu "Rigid Body with Colliders Preset", the collider overlay | Isaac Sim needs glibc 2.35 and a display (lesson 00, Ex 3). The lesson writes the same schemas with pxr. |
| Isaac Sim course, scripting page | The Script Editor, PhysX scene settings (CCD, TGS) and the Core API cuboid | The PhysX schemas and the Core API ship with Isaac Sim only |
| Newton course, Core Concepts | The Viser viewer | A display and a browser. The GIF of this lesson renders the Newton trace with Matplotlib. |
| Physical AI Agent Bootcamp, lab 2 | ovphysx, ovrtx, the Prompt Builder and the OVD report | The ovphysx wheels need glibc 2.35. The coding agent needs an account. |
| Assembling Digital Twins, Using SimReady Assets | SimReady Central assets | NVIDIA asset terms and a download. The cube of this lesson is our own. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `stage_report(stage)` | Ex 1 | `{"meters_per_unit", "meters_per_unit_authored", "up_axis", "scenes", "bodies", "static_colliders"}` |
| `diagnose(report)` | Ex 1 | One name of `CAUSES` |
| `euler_heights(z0, g, dt, n)` | Ex 2 | Heights after steps 1 to n, shape (n,) |
| `free_fall_bias(g, dt, t)` | Ex 2 | Parabola minus Euler height at time t |
| `impact_step(z0, half, g, dt)` | Ex 2 | The first step at or below the rest height |
| `resolved_gravity(stage)` | Ex 3 | `{"source", "stage_units", "si", "meters_per_unit"}` |
| `to_si(stage)` | Ex 3 | A new stage in metres |
| `central_accel(z, dt)` | Extension | Second central differences, shape (n - 2,) |
| `specific_force(acc, gravity)` | Extension | Acceleration minus gravity |

Public helpers for later lessons. Load them with `course.sibling("04", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `drop_stage` | `drop_stage(*, mpu=1.0, up="Z", scene=True, gravity=None, rigid=True, kinematic=False, collider=True, mass=None, ground=True, mesh=False, z0=1.0, size=0.5)` | The drop test as an in-memory stage |
| `newton_import` | `newton_import(stage, device="cpu") -> (model, warnings)` | Newton's USD importer and its warnings |
| `newton_drop` | `newton_drop(stage, seconds=1.0, *, substeps=8, device="cpu", sensor=False)` | Height of body 0 after each substep, the ground force, the model facts |
| `mujoco_drop` | `mujoco_drop(seconds=1.0, dt=1/480, z0=1.0, size=0.5)` | The same cube in MuJoCo, with an accelerometer |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 04` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 04 to_si` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py` | Writes the figures and `results.json` of our solution |
| `pixi run --frozen -e newton python physical_ai/lesson04_drop_test/run.py --gpu` | The GPU part: writes `figures/results_gpu.json` |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 04` | `DONE`: 23 passed in 23.5 s (CPU, job 26042548) |
| Our solution, GPU tests | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --gpu --lesson 04` | `DONE`: 3 passed in 15.9 s (H200, job 26041731) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 04` | `OPEN`: 18 open, 5 passed, 0 failed (job 26042548) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 04` | 3 PNG files, 1 GIF and `results.json`; `run.py` 25.0 s (job 26042548) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 04` | 12 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 04` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 04` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="04" slurms/physical_ai.sh` | Job 26042548: status 0 (all rows above) |
| Slurm, GPU | `tools/submit.sh --export=ALL,LESSONS="04" slurms/physical_ai_gpu.sh` | Job 26041731: status 0; `run.py --gpu` 9.0 s |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson04_drop_test/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson04_drop_test/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| PhysX, the engine of Isaac Sim | It does not run here. Its rule for a body without a collider stays unchecked. |
| Other Newton solvers in the drop | XPBD is the solver of the Newton course. The four solvers of one model are the topic of `compare` in [`newton_lab.py`](../../fundamentals/gpu_physics/newton_lab.py). |
| Rotating bodies in the extension | The cube falls straight. `specific_force` takes world vectors and assumes a sensor that does not rotate. |
