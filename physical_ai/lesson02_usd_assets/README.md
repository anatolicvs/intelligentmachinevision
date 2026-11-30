# Lesson 02: the strongest opinion wins, and payloads and instances keep a stage small

## Overview

A stage composes many files. Several files can hold a value for the same attribute.
OpenUSD keeps the value of the strongest layer. A safe edit therefore goes into a layer above the source, never below it.
A large scene stays small for the same reason: the stage composes only what you ask for.
Payloads decide what loads, variants decide which version composes, and instances share one prototype.

| Item | Value |
|---|---|
| Sources | Assembling Digital Twins, [Replacing Materials on Provided Assets](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/materials-assembly/replace-asset-materials.html): section "Create a Material Override Sublayer" |
| | Assembling Digital Twins, [Scene Optimization and Data Integration](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/optimization-data/adding-props-stage.html): section "Creating Organized Layers for Asset Groups" |
| | Assembling Digital Twins, [Understanding OpenUSD Basics](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/openusd-basics.html): section "Why Is OpenUSD Important for Digital Twins?" |
| | Physical AI Agent Bootcamp, [Establish the Cube Link](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/establish-the-cube-link.html): section "1. Inspect — Treat the Camera as a Virtual Sensor" |
| | Assembling Digital Twins, [Best Practices for Managing Given Assets](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/materials-assembly/managing-given-assets.html): section "Choose What to Load" |
| | Assembling Digital Twins, [Open the Factory Environment](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/open-factory-environment.html): section "How Is This Useful?" |
| | Assembling Digital Twins, [Asset Inventory and Data Export](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/optimization-data/asset-inventory-export.html): section "Understanding Stage Traversal" |
| | Going Further With Robotics, [Create a Variant of the UR10e Robot](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/05-create-variant-ur10e-robot-2f140-gripper.html): section "Set the Variant" |
| | Going Further With Robotics, [Assembling a Robot Training Scene](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/06-assembling-robot-training-scene.html): section "Add the UR10e to the stage" |
| | Assembling Digital Twins, [Instancing and Performance Best Practices](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/optimization-data/instancing-best-practices.html): sections "What Are Instances in USD?" and "Understanding the Statistics" |
| | Going Further With Robotics, [Asset Optimizations](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/best-practices-for-robotics-and-openusd/03-asset-optimizations.html): section "Update References to Use the Instanceable Mesh" |
| | Extension: [Troubleshooting With Asset Validator](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/asset-validator-troubleshooting.html), section "Fixing Kinds" |
| | Extension: [Structuring Your Project Folders](https://docs.nvidia.com/learning/physical-ai/assembling-digital-twins/latest/getting-started/project-folder-structure.html), section "Recommended Folder Layout" |
| | Extension: bootcamp, [Inspect What the Scene Is Missing](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-2-simready-physics/inspect-simready-readiness.html), section "Decide Before You Build" |
| Your file | [`exercise.py`](exercise.py): 8 functions in 3 tasks and 1 function in the extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): asset files, the two override workflows, a line of stations, a robot with a variant set, the figures |
| Time | About 2 hours |
| After this lesson | You can predict which layer wins a value. You can edit a scene and keep its source files byte for byte. You can make a large scene cheap with payloads and instances, and count its prims. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart TB
    S[session layer] --> A[app layer: your edits]
    A --> R[source file: protected]
    R --> SUB[its sublayers, first listed first]
    SUB --> REF[references and payloads]
    REF --> V[variant: one choice composes]
    REF --> I[instances: one shared prototype]
    S -.->|Ex 1: the strongest layer wins each value| A
    REF -.->|Ex 2: payloads load on request| L[load set]
    I -.->|Ex 3: prims grow with n, not with n times P| C[prim count]
```

| Term | Meaning in this lesson |
|---|---|
| opinion | A value of an attribute that one layer holds |
| layer stack | The session layer, the root layer and their sublayers, strongest first |
| sublayer | A layer that another layer lists. It is weaker than the layer that lists it. |
| edit target | The layer that receives your edits |
| app layer | A new layer of your own above a protected source file |
| payload | A reference that loads only on request. The prim that holds it stays in the stage. |
| load set | The payloads that the stage has loaded |
| variant set | Named versions of a part of a prim. One selection composes at a time. |
| instance | A prim marked instanceable. Instances with the same composition share one prototype. |
| prototype | The one copy of the shared prims of compatible instances |
| instance proxy | A prim below an instance. It shows the prototype and rejects edits. |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `newton` of `pixi.toml`: `usd-core` 26.8 (the module `pxr`). Install it once with `pixi install --frozen -e newton`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Background | [Lesson 01](../lesson01_usd_stage/README.md): stages, layers and references. This lesson loads its solution for `read_metrics`. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 02
pixi run --frozen -e newton python physical_ai/lesson02_usd_assets/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 20 open tests and 2 passed tests.
The two passed tests check that your functions ask OpenUSD for no answer. They keep passing as you fill in the tasks.
The second command needs all tasks: it stops with `NotImplementedError` at the first open function.
When you finish all tasks, it writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042147, 2026-11-30) or from the test that the text names.

### Ex 1: the strongest opinion wins

OpenUSD ranks the layers of a stage. The session layer comes first, then the root layer, then the sublayers of the root layer.
A layer is stronger than each of its sublayers. Among sibling sublayers, the first one listed is the strongest.
For each value, the stage takes the opinion of the strongest layer that holds one.
So a layer that you add below a file can never override that file. And an edit lands in the file that is the edit target.

| Order | Layer | Example of the page |
|---|---|---|
| 1 | session layer | not saved |
| 2 | root layer: the file that you open | `Machine.usda` when you open the machine itself |
| 3 | sublayers of the root layer, first listed first | `MaterialOverride.usda` |
| 4 | layers of references and payloads | `MaterialLibrary.usda` |

**Analogy.** Transparent sheets on an overhead projector. The top sheet wins where it draws. A sheet that you slide under the pile shows only where no sheet above it draws.

**Do.** Fill in `layer_order(stage)`, `winner(stage, path, name)` and `open_with_app_layer(source, app_path)`.
Compute the order from `subLayerPaths` yourself. A test checks that `layer_order` and `winner` call no layer stack or property stack of OpenUSD.

**Observe.** The same edit of a machine file in two workflows (key `layers.page_workflow` and key `layers.app_layer`):

![The layers of two workflows, strongest at the top, and the layer that wins the color of the housing](figures/lesson02_layer_stack.png)

| Workflow | Layers, strongest first | Wins the color | Binding of the housing | Machine file changed |
|---|---|---|---|---|
| the page: open the machine, add a sublayer | session layer, `Machine.usda`, `MaterialOverride.usda` | `Machine.usda` | `m_Own` | yes |
| an app layer above the machine | session layer, `App.usda`, `Machine.usda` | `App.usda` | `m_PolishedSteel` | no |

Over 50 random trees of sublayers, `layer_order` and `winner` agree with OpenUSD each time (key `layers.random_trees`).

**Teach back.** Why does the material override of the page still change the machine file?

<details>
<summary>Model answer</summary>

The page opens the machine file itself, so the machine file is the root layer.
The reference to the material library and the list of sublayers are edits of that root layer. The save writes them into the machine file.
The override sublayer also ranks below the machine file. So it loses each value that the machine file holds itself.

</details>

**Gap check.** Count the layers of the page's stage: session layer, machine file, override sublayer. The override is third of three.
Where must the override layer go to win? Above the machine file: an app layer that lists the machine file as its sublayer.
Then reread "Create a Material Override Sublayer" of the materials page.

**Source pitfall.** The materials page says that the original asset "remains unchanged and intact".
Its own steps open the machine file itself. They reference the library onto its default prim and create the sublayer inside it.
The save writes both edits into the machine file. If the machine file binds a material to the same prim itself, the override also stays hidden.
`test_ex1_the_page_override_sublayer_loses_and_rewrites_the_machine_file` reproduces both effects with `pxr`.
The props page uses the same pattern for `Factory.usd` and its sublayer `FactoryProps.usd`.
The bootcamp does it the safe way. Its viewer-owned layer sits above the protected scene, and the source hashes stay the same.

### Ex 2: payloads and variants select what composes

A payload is a reference that loads only on request. The prim that holds the payload stays in the stage when nothing loads.
Its own attributes stay readable: a station number, an inventory tag, a transform.
A variant set holds named versions of a part of a prim. An example is a robot with and without a gripper. One selection composes at a time.
Neither loading nor a variant choice changes a source file. The choice lives in the stage.

**Analogy.** A warehouse with labelled shelves. You read the label of each box without opening it. You open only the box you need.

**Do.** Fill in `add_station`, `inventory` and `add_variant`.
`add_station` writes the station id on the station prim, outside the machine file.
`inventory` must find the ids while the stage loads no payload.

**Observe.** One line of 5 stations, each a machine of 20 parts (key `payloads.traverse_counts`):

![Prims that the default walk visits, the station tags found with nothing loaded, and the prims of each variant](figures/lesson02_payloads.png)

| Line file | Load | Prims that `stage.Traverse()` visits |
|---|---|---|
| references | all | 107 |
| references | none | 107: a reference always loads |
| payloads | all | 107 |
| payloads | none | 2 |
| payloads | one station | 23 |

With nothing loaded, `stage.Traverse()` finds 0 station ids. `inventory()` finds all 5: ids 100 to 104 (key `payloads.inventory_unloaded`).
The robot has 4 prims with the variant `None` and 8 with the variant `gripper` (key `payloads.variants`).

**Teach back.** An inventory script reports no machines while the stage loads none of the payloads. Each machine carries its id outside the payload. Why does the script see nothing?

<details>
<summary>Model answer</summary>

`stage.Traverse()` visits only loaded prims. The prim that holds an unloaded payload counts as not loaded. So the walk skips the prim itself, not only its contents.
A walk with a predicate without `Usd.PrimIsLoaded` visits the prim and reads its id.

</details>

**Gap check.** Count the prims of the line by hand. With all loaded: $`2 + 5 \cdot (1 + 20) = 107`$.
With one station loaded: $`2 + 1 + 20 = 23`$. Then reread "Choose What to Load" of the asset page.

**Source pitfall.** The inventory page says that the default walk does not include "unloaded payload contents".
It also skips the prim that holds the unloaded payload. So an id outside the payload drops out of the export. The asset page says that such values stay available.
`test_ex2_inventory_reads_the_ids_of_unloaded_stations` shows the 0 against 5. The page does ask you to load the payloads before you read totals.

### Ex 3: instances share one prototype

Plain references compose a full copy of the asset below each referencing prim.
Instanceable references with the same composition share one prototype. Each instance adds only its own root prim.
The composition decides the sharing, not the file name: two different variant choices of one file make two prototypes.
A prim below an instance is an instance proxy. It shows the prototype and rejects an edit.

The prim count of $`n`$ copies of a prop with $`P`$ prims, below $`p`$ other prims:

```math
\textcolor{#3078db}{N_{\mathrm{plain}}} = \textcolor{#7d6cc4}{p} + \textcolor{#168874}{n}\,\textcolor{#7d6cc4}{P}, \qquad \textcolor{#3078db}{N_{\mathrm{inst}}} = \textcolor{#7d6cc4}{p} + \textcolor{#168874}{n} + \textcolor{#7d6cc4}{P}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{N_{\mathrm{plain}}} &\quad \textcolor{#3078db}{\textbf{plain count}\text{: prims with plain references}}
\\ \textcolor{#7d6cc4}{p} &\quad \textcolor{#7d6cc4}{\textbf{scene prims}\text{: the prims above the copies}}
\\ \textcolor{#168874}{n} &\quad \textcolor{#168874}{\textbf{copies}\text{: the number of references}}
\\ \textcolor{#7d6cc4}{P} &\quad \textcolor{#7d6cc4}{\textbf{prop prims}\text{: the prims of one prop file}}
\\ \textcolor{#3078db}{N_{\mathrm{inst}}} &\quad \textcolor{#3078db}{\textbf{instanced count}\text{: one prototype, one root each}}
\end{aligned}
```

**Analogy.** The letters of a font. The font stores the shape of the letter "e" once. Each "e" on a page holds only its own position and color, so you cannot reshape one "e" alone.

**Do.** Fill in `make_copies(stage, prop_file, n, instanced)` and `prim_budget(stage)`.
`prim_budget` must not call `pxr.UsdUtils`: the tests compare it with the stage statistics of OpenUSD (`[forbid]` in `lesson.toml`).

**Observe.** A prop of 51 prims, from 1 to 1000 copies (key `instancing.rows`):

![Prim count against the number of copies of a 51-prim prop, instanced and not](figures/lesson02_instancing.png)

25 copies give 77 prims with instances and 1276 prims with plain references (key `instancing.at_25`).
`prim_budget` equals the statistics of `UsdUtils.ComputeUsdStageStats` in each row. Four instances of one robot file, one of them with another variant choice, give 2 prototypes (key `instancing.robots_two_variant_choices`).

**Teach back.** Why can an instance not hold its own wheel color?

<details>
<summary>Model answer</summary>

The wheels live in the shared prototype. Each instance shows them through instance proxies, and a proxy rejects an edit.
Put a per-instance value on the instance root, or give the instance its own composition, for example another variant. Then it gets its own prototype.

</details>

**Gap check.** Compute the two counts of the formula for 25 copies: $`1 + 25 \cdot 51 = 1276`$ and $`1 + 25 + 51 = 77`$.
Then reread "Understanding the Statistics" of the instancing page. Its three counters are the three keys of `prim_budget`.

### Extension: a checklist before you publish

A finding that someone can act on names a rule, a severity, a layer and a location. The bootcamp asks the same of its readiness report.
`checklist(stage)` applies four rules of the cited pages. They cover the default prim, the units of lesson 01, the kinds and the asset paths.
A prim with a model kind needs a parent of kind `group` or `assembly` all the way up. An absolute asset path breaks when the project moves.

**Do.** Fill in `checklist(stage)`. Use `Kind.Registry.IsA`, not `IsModel`: the tests use `IsModel` as the oracle.

**Observe.** Newton's example scene `palletizer_scene.usda` has no default prim (key `checklist.palletizer_scene`).
A small training scene with faults of three rules gives 12 findings (key `checklist.training_scene_before`). These are 1 absolute path, 9 kinds and 2 units.
After four fixes in the scene file, the list is empty (key `checklist.training_scene_after`).
The tests compare each rule with an oracle of OpenUSD. The oracles are `IsModel`, the validator `StageMetadataChecker`, and `ComputeAllDependencies` after a move.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which layer wins: a sublayer or the layer that lists it? | Lesson 05: the layers of a converted robot |
| Does `stage.Traverse()` visit a prim whose payload the stage did not load? | Lesson 08: object counts for labels |
| Where can an instance hold a value of its own? | Lesson 08 (randomized props) and lesson 10 (many copies of one environment) |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Replacing Materials on Provided Assets | The material assignment of Kit and the MDL materials of the library | Kit and MDL do not run here. The lesson binds `UsdShade` materials without shaders. |
| Open the Factory Environment | The factory shell of the course assets | The course assets need a download and Kit. The lesson builds its own line of stations. |
| Instancing and Performance Best Practices | The statistics window of Kit | `UsdUtils.ComputeUsdStageStats` gives the same three counters. |
| Create a Variant of the UR10e Robot | The Robot Assembler of Isaac Sim | Isaac Sim does not install here. `add_variant` writes the variant set with `pxr`. |
| Assembling a Robot Training Scene | The Physics Inspector and the UR10e course assets | No Isaac Sim. The extension builds a small training scene from its own parts. |
| Inspect What the Scene Is Missing | The SimReady validator of the bootcamp | Open question Q5 of the plan. The checklist uses the validators of OpenUSD and four rules of its own. |
| Troubleshooting With Asset Validator | The automatic kind fix of the Asset Validator | Kit does not run here. The checklist names each prim, and you fix it. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `layer_order(stage)` | Ex 1 | Layer identifiers, strongest first |
| `winner(stage, path, name)` | Ex 1 | The identifier of the layer that holds the value, or `None` |
| `open_with_app_layer(source, app_path)` | Ex 1 | A stage on a new app layer that lists the source as its sublayer |
| `add_station(stage, path, asset_file, station_id, payload=True)` | Ex 2 | The station prim |
| `inventory(stage, attr)` | Ex 2 | `{prim path: value}`, loaded or not |
| `add_variant(prim, set_name, choices, selection, child="ee_link")` | Ex 2 | The variant set |
| `make_copies(stage, prop_file, n, instanced, parent="/World")` | Ex 3 | The copies |
| `prim_budget(stage)` | Ex 3 | `{"total", "prototypes", "instances"}` |
| `checklist(stage)` | Extension | Findings `{"rule", "severity", "layer", "path", "message"}` |

Later lessons may load the solution: `course.load("02", "solution")`.

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 02` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 02 winner` | Prints our solution of one function |
| `pixi run --frozen -e newton python physical_ai/lesson02_usd_assets/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 02` | `DONE`: 22 passed in 4.0 s (CPU, job 26042147) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 02` | `OPEN`: 20 open, 2 passed, 0 failed (job 26042147) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 02` | 3 PNG files and `results.json`; `run.py` 11.0 s (job 26042147) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 02` | 15 references, every fact on its page (job 26042147) |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 02` | 0 findings in 8 files (job 26042147) |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 02` | 0 errors (job 26042147) |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="01 02 03" slurms/physical_ai.sh` | Job 26042147: status 0 (all rows above) |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson02_usd_assets/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson02_usd_assets/README.md` | 0 errors |
| Public readiness | `pixi run --frozen -e pora python tools/public_export.py check physical_ai/lesson02_usd_assets` | 0 findings |

| Not tested | Reason |
|---|---|
| Opinions inside references and inherits | `winner` reads the layers of the stage only. A reference or an inherit gives `None`. |
| Time samples | The lesson compares default values. Animated values follow the same layer order. |
| Point instancers | The lesson covers instanceable prims. A point instancer is a different kind of instancing. |
