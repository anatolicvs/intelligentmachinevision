# Lesson 01: a USD number has no unit until the stage says so

## Overview

A USD file stores bare numbers. A cube of size 120 can be 120 m, 1.2 m or 0.12 m.
Two values of the stage metadata turn the numbers into a scene: `metersPerUnit` and `upAxis`.
A file that writes neither gets the fallbacks of OpenUSD: centimetres and Y up.
An asset from another tool brings its own units and up axis. The stage corrects them on the prim that references the asset, never in the asset file.

| Item | Value |
|---|---|
| Sources | Assembling Digital Twins, [Workspace Preferences for Assembly](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/workspace-preferences.html): sections "Axis, Units, and Reference Defaults" and "Standards Reference" |
| | Assembling Digital Twins, [Accessing the Course Assets](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/course-application-access.html): section "Workspace Preferences" |
| | Isaac Sim, [Building a Simple Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/01-building-a-simple-robot.html): sections "Enabling Physics in the Scene" and "Simulating Physics With a Ground Plane" |
| | Physical AI Agent Bootcamp, [Establish the Cube Link](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/establish-the-cube-link.html): section "1. Inspect — Define the Object and Transform Contract" |
| | Assembling Digital Twins, [Troubleshooting With Asset Validator](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/asset-validator-troubleshooting.html): section "Common Issues and Easy Fixes" |
| Your file | [`exercise.py`](exercise.py): 6 functions in 3 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): stages, box assets, the arcs of a prim, the scenes of Ex 3, the RoboLab scan, the figures |
| Time | About 1 hour |
| After this lesson | You can read the unit and the up axis of any stage. You can bring an asset with other units into a stage without a change to its file. You can name the cause of a wrong size. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    F[file: bare numbers] --> M[stage metadata: metersPerUnit, upAxis]
    M -->|Ex 1| S[metric size in metres]
    A[asset file: own units, own up axis] -->|reference| P[referencing prim]
    P -->|Ex 2: unitsResolve ops| S
    S -->|Ex 3: compare with the expected size| C[cause: ok, units, up axis, stage units]
```

| Term | Meaning in this lesson |
|---|---|
| stage | The composed scene that OpenUSD builds from one root layer and everything that it pulls in |
| layer | One USD file, or one file in memory |
| stage metadata | Values of the root layer that hold for the whole stage, for example `metersPerUnit` and `upAxis` |
| metersPerUnit | The metres of one unit of the stage. 0.001 means that the numbers are millimetres. |
| upAxis | The axis that points up: `Y` or `Z` |
| fallback | The value that OpenUSD uses when the stage writes nothing: 0.01 and `Y` |
| authored | Written in the file. The file never holds a fallback. |
| reference | An arc that composes another file below a prim of the stage |
| unitsResolve op | A transform op on the referencing prim: `xformOp:scale:unitsResolve` or `xformOp:rotateX:unitsResolve`. It turns asset units and axes into stage units and axes. |
| metric size | The size of the world-space box of a prim, in metres |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton` of `pixi.toml`: `usd-core` 26.8 (the module `pxr`), NumPy, Newton 1.8.0. Install it once with `pixi install --frozen -e newton`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Submodule `third_party/RoboLab` | Optional. Ex 1 and Ex 3 read its scene files. Without it, one test skips. |
| Background | [Lesson 00](../lesson00_setup/README.md). Python. No USD knowledge. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 01
pixi run --frozen -e newton python physical_ai/lesson01_usd_stage/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 15 open tests and 1 passed test.
A task ends when that command reports no open test of the task.
The second command needs all tasks: it stops with `NotImplementedError` at the first open function.
When you finish all tasks, it writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042147, 2026-11-30) or from the test that the text names.

### Ex 1: the stage decides the unit and the up axis

A coordinate in a USD file is a number without a unit. The stage metadata `metersPerUnit` gives the metres of one unit.
The stage metadata `upAxis` names the axis that points up.
A stage that writes neither value still has both: OpenUSD then uses its fallbacks.
The fallbacks are centimetres and Y up. Many tools assume metres and Z up instead.

Each length in metres is the number of the file times the metres of one unit.

```math
\textcolor{#3078db}{\ell} = \textcolor{#168874}{x} \cdot \textcolor{#7d6cc4}{u}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\ell} &\quad \textcolor{#3078db}{\textbf{length}\text{: in metres}}
\\ \textcolor{#168874}{x} &\quad \textcolor{#168874}{\textbf{number}\text{: as the file writes it}}
\\ \textcolor{#7d6cc4}{u} &\quad \textcolor{#7d6cc4}{\textbf{metersPerUnit}\text{: authored, else the fallback 0.01}}
\end{aligned}
```

**Analogy.** A map without a scale bar. A road of 3 cm on the map can be 300 m or 30 km. The scale bar decides, and a missing scale bar does not mean "metres".

**Do.** Fill in `read_metrics(stage)` and `metric_size(prim)`.
`stage.GetMetadata` returns the fallback when the stage writes nothing. `stage.HasAuthoredMetadata` tells the two cases apart.
`read_metrics` must not call the `UsdGeom` stage functions or the validators. The tests use them as the oracle (`[forbid]` in `lesson.toml`).

**Observe.** A stage without metadata reads 0.01 m for each unit and Y up (key `metrics.fresh_stage`).
The validator `StageMetadataChecker` of OpenUSD reports both values as missing (key `metrics.validator_on_fresh_stage`).
One file with one cube of size 120 gives four edges (key `metrics.cube_120`):

![One cube of 120 units read under four stage settings, and the stage metadata of 70 RoboLab scene files](figures/lesson01_metrics.png)

| Stage metadata | Edge of the cube |
|---|---|
| `metersPerUnit = 1` | 120 m |
| `metersPerUnit = 0.01` | 1.2 m |
| `metersPerUnit = 0.001` | 0.12 m |
| not written | 1.2 m (the fallback 0.01) |

The right panel scans the 70 scene files of RoboLab, an open benchmark of NVIDIA (submodule `third_party/RoboLab`, Apache-2.0).
68 files write `metersPerUnit = 1`. Two files write nothing: `marble/marble3.usda` and `marble/marblekitchen.usda` (key `open_scenes.robolab`).
OpenUSD reads these two files in centimetres. Ex 3 shows what that does to a bowl.

**Teach back.** A colleague sends a file with a robot that "is 1.5 tall". What do you read before you place it, and what do you assume if the file writes nothing?

<details>
<summary>Model answer</summary>

Read `metersPerUnit` and `upAxis` of its stage, and check whether the file writes them.
A file that writes nothing is 1.5 cm tall and Y up for OpenUSD. Ask the author, or write the metadata.

</details>

**Gap check.** The bootcamp moves a cube by "15 authored scene units" along X of its parent.
How far is that in metres in a stage with `metersPerUnit = 0.01`? $`15 \cdot 0.01 = 0.15`$ m.
In a stage with `metersPerUnit = 1` it is 15 m. Then reread "1. Inspect — Define the Object and Transform Contract" of the bootcamp page.

**Source pitfall.** The digital-twin page says that Meters Per Unit is "usually set to 1" by default. The Isaac Sim page says that "the default unit in Isaac Sim is meters".
Both defaults belong to the applications: each one writes 1 m into a new stage. Isaac Sim also writes Z up.
They are not defaults of the file format. The digital-twin page itself names Y as the default up axis.
A file that keeps neither value is centimetres and Y up for every other tool.
`test_ex1_fallbacks_are_centimetres_and_y_up` shows the fallbacks. `test_ex3_the_bowl_of_an_open_scene` shows the effect on a real file.

### Ex 2: a reference brings its own units

A reference composes a whole asset file below one prim of the stage. The numbers of the asset stay in its own units and its own axes.
The stage must turn them into stage units and stage axes on the referencing prim.
Kit does this with two transform ops at the end of the op list of that prim: `xformOp:scale:unitsResolve` and `xformOp:rotateX:unitsResolve`.
The RoboLab scene files carry both ops, 3 of each (key `open_scenes.robolab`).
The last op in `xformOpOrder` acts first on the points. So the asset becomes stage units and stage axes before the prim's own translate places it.

The scale is the ratio of the two unit lengths.

```math
\textcolor{#c05192}{k} = \frac{\textcolor{#168874}{u_{\mathrm{asset}}}}{\textcolor{#7d6cc4}{u_{\mathrm{stage}}}}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{k} &\quad \textcolor{#c05192}{\textbf{unitsResolve scale}\text{: stage units for one asset unit}}
\\ \textcolor{#168874}{u_{\mathrm{asset}}} &\quad \textcolor{#168874}{\textbf{asset metersPerUnit}\text{: read from the asset file}}
\\ \textcolor{#7d6cc4}{u_{\mathrm{stage}}} &\quad \textcolor{#7d6cc4}{\textbf{stage metersPerUnit}\text{: the stage setting}}
\end{aligned}
```

The turn about X maps the up axis of the asset onto the up axis of the stage.

```math
\textcolor{#3078db}{R_x(\theta)}\,\textcolor{#168874}{\hat{e}_{\mathrm{asset}}} = \textcolor{#7d6cc4}{\hat{e}_{\mathrm{stage}}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R_x(\theta)} &\quad \textcolor{#3078db}{\textbf{unitsResolve turn}\text{: about X by the angle }\theta}
\\ \textcolor{#168874}{\hat{e}_{\mathrm{asset}}} &\quad \textcolor{#168874}{\textbf{asset up}\text{: the unit vector of its up axis}}
\\ \textcolor{#7d6cc4}{\hat{e}_{\mathrm{stage}}} &\quad \textcolor{#7d6cc4}{\textbf{stage up}\text{: the unit vector of the stage up axis}}
\end{aligned}
```

**Analogy.** A travel adapter on the plug of your charger. You do not rewire the charger. The adapter sits between the charger and the wall.

**Do.** Fill in `units_resolve_scale`, `up_axis_fix` and `reference_asset`.
`reference_asset` reads the metrics of the asset file with your `read_metrics`. It writes each op only when the asset differs from the stage.
Keep both ops at the end of `xformOpOrder`. Write nothing into the asset file.

**Observe.** The page case: a pallet modeled in centimetres arrives in a millimetre stage. The scale is 10 and the turn is 90 degrees (key `units_resolve.page_case`):

![A machine box of a centimetre Y-up file in a millimetre Z-up stage: alone, with no unitsResolve, with the scale only, with scale and turn](figures/lesson01_units_resolve.png)

| Referencing prim | Height of the box in the stage |
|---|---|
| no unitsResolve op | 0.02 m: the numbers in centimetres read as millimetres, and the height lies along Y |
| scale only | 0.2 m: the right unit, but the depth of the box points up |
| scale and turn | 1.2 m: the size of the asset file |

The dashed outline is the asset file opened alone. The op list of the page case is `xformOp:translate`, `xformOp:rotateX:unitsResolve`, `xformOp:scale:unitsResolve`.
The asset file keeps its SHA-256 after the stage saves.
Over 6 asset files and 4 stages, the 24 references keep the metric size of their asset file (key `units_resolve.cases`).
The largest relative error is 4.7e-08 (key `units_resolve.max_rel_error`). OpenUSD computes box extents in float32, so the tests allow 1e-06.

A second engine reads the same metadata in its own way (key `newton_import`).
Newton 1.8.0 turns a Y-up stage so that its up axis becomes Z.
In a millimetre stage it warns that it does not support a `metersPerUnit` other than 1. It keeps the numbers: a box at height 5 mm lands at 5 m.
So the importer of your simulator decides which metadata counts. Check it with a test, as `test_ex2_newton_reads_the_up_axis_but_not_the_units` does.

**Teach back.** Why does the correction go on the referencing prim and not into the asset file?

<details>
<summary>Model answer</summary>

Other stages reference the same asset file, each with its own units.
A change of the file would break each of them. The ops on the referencing prim fix this one stage only.

</details>

**Gap check.** Compute the scale for an asset in metres in a millimetre stage: $`1 / 0.001 = 1000`$.
`test_ex2_units_resolve_scale_of_the_page` checks this case and the case of the page.
Then reread "Axis, Units, and Reference Defaults" of the digital-twin page: the pallet gets "a value of 10".

### Ex 3: diagnose a wrong size

A wrong size has a short list of causes. The stage writes no units. An asset has other units and no scale op. An asset has another up axis and no turn.
Compute the size that each cause predicts. The cause whose prediction matches the measured size is the diagnosis.

| Cause | Prediction that must match the expected size |
|---|---|
| `ok` | the metric size itself |
| `stage_units_unauthored` | the size with 1 m for each unit: the author wrote metres and no metadata |
| `units_not_resolved` | the size times $`k`$ of Ex 2, when the prim has no scale op |
| `up_axis_not_resolved` | the size turned by $`R_x(\theta)`$ of Ex 2, when the prim has no turn op |
| `unknown` | none of the above |

**Analogy.** A doctor with a short list of causes. Each cause predicts a different test result, and the test that matches names the cause.

**Do.** Fill in `diagnose(stage, path, expected_m)`. Check the causes in the order of the table.
`helpers.arc_layers(prim)` gives the asset files that the prim references or loads as a payload. `helpers.xform_op_names(prim)` gives its ops.

**Observe.** `diagnose` names the cause of 5 scenes with one cause each (key `diagnosis.cases`):

![The scenes of Ex 3, the known cause and the cause that diagnose() names](figures/lesson01_diagnosis.png)

The last row is a real file. In RoboLab `marble/marble3.usda`, the bowl is a payload of `objects/ycb/bowl.usd` (key `diagnosis.robolab_bowl`).
The bowl file writes `metersPerUnit = 1`. The scene writes no `metersPerUnit`, so OpenUSD reads it in centimetres.
The scene also lists a sublayer of Kit's Metrics Assembler. OpenUSD cannot open it, so it skips the sublayer with a warning.
The scene carries `xformOp:scale:unitsResolve` of 100 and a second scale of 0.01. Both cancel.
So the bowl numbers stay metre numbers in a centimetre stage. Read with the fallback, the bowl measures 1.6 mm instead of 0.16 m.
`diagnose` names the cause `stage_units_unauthored`.

**Teach back.** A scene shows a machine as a flat plate on the floor, at the right width. Which cause do you suspect first, and why?

<details>
<summary>Model answer</summary>

`up_axis_not_resolved`. The width is right, so the units are right.
The height of a Y-up asset lies along Y in a Z-up stage. So the plate shows the depth as its height.

</details>

**Gap check.** Predict the bowl of the RoboLab scene by hand. Its numbers are metres, and the fallback gives 0.01 m for each unit.
So a bowl of 0.161 m measures $`0.161 \cdot 0.01 = 0.00161`$ m (key `diagnosis.robolab_bowl`).
Reread "Common Issues and Easy Fixes" of the validator page. Its row "No or invalid up axis/units" covers one of the four causes.
Which validator of OpenUSD flags it here? `usdGeomValidators:StageMetadataChecker` (key `metrics.validator_on_fresh_stage`).

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| What does a USD number mean when the stage writes no `metersPerUnit`? | Lesson 04: gravity and heights in stage units |
| Where does the correction of an asset with other units go? | Lesson 02 (layers and references) and lesson 05 (URDF to USD) |
| Which axis points up in a stage without `upAxis`? | Lesson 03 (frames) and lesson 07 (cameras) |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Workspace Preferences for Assembly | The Layers panel and the Metrics Assembler extension of Kit, which write `unitsResolve` ops by themselves | Kit and its extensions do not run on these nodes. `reference_asset` writes the same two ops with `pxr`. |
| Accessing the Course Assets | The download of the course assets (over 700 MB) and the build of the Kit App Template | No Kit here. The lesson makes its own small asset files. |
| Building a Simple Robot | The Isaac Sim interface: a cube, a physics scene and a ground plane | Isaac Sim does not install here (lesson 00, Ex 3). Newton reads the stage instead. |
| Establish the Cube Link | The `ovrtx` and `ovstream` steps of the bootcamp | Their Linux wheels need glibc 2.35. Lesson 03 runs the math of the named poses. |
| Troubleshooting With Asset Validator | The Asset Validator extension of Kit | The validators of OpenUSD (`pxr.UsdValidation`) run instead. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `read_metrics(stage)` | Ex 1 | `{"meters_per_unit", "up_axis", "mpu_authored", "up_authored"}` |
| `metric_size(prim)` | Ex 1 | The world-space box size in metres, shape (3,) |
| `units_resolve_scale(asset_mpu, stage_mpu)` | Ex 2 | The uniform scale from asset units to stage units |
| `up_axis_fix(asset_up, stage_up)` | Ex 2 | The turn about X in degrees: 0, 90 or -90 |
| `reference_asset(stage, path, asset_file, translate=None)` | Ex 2 | The referencing prim, with the `unitsResolve` ops at the end of its op list |
| `diagnose(stage, path, expected_m)` | Ex 3 | One cause of `helpers.CAUSES` |

Later lessons may load the solution: `course.load("01", "solution")`. Lesson 02 uses `read_metrics` in its checklist.

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 01` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 01 reference_asset` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson01_usd_stage/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 01` | `DONE`: 16 passed in 3.7 s (CPU, job 26042147) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 01` | `OPEN`: 15 open, 1 passed, 0 failed (job 26042147) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 01` | 3 PNG files and `results.json`; `run.py` 11.6 s (job 26042147) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 01` | 7 references, every fact on its page (job 26042147) |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 01` | 0 findings in 8 files (job 26042147) |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 01` | 0 errors (job 26042147) |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="01 02 03" slurms/physical_ai.sh` | Job 26042147: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson01_usd_stage/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson01_usd_stage/README.md` | 0 errors |
| Public readiness | `pixi run --frozen -e pora python tools/public_export.py check physical_ai/lesson01_usd_stage` | 0 findings |

| Not tested | Reason |
|---|---|
| Kit's own Metrics Assembler | Kit does not run here. The RoboLab files show the op names that it writes. |
| Units of mass and time (`kilogramsPerUnit`, `timeCodesPerSecond`) | Lesson 04 needs mass and time. This lesson covers length and the up axis. |
| A non-uniform `unitsResolve` scale | Kit writes a uniform scale. The tests cover uniform scales only. |
