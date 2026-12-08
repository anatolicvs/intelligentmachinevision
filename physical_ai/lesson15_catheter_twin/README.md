# Lesson 15: a CT label volume becomes a closed mesh in metres

## Overview

A segmented CT scan is a grid of label numbers, one for each voxel. A simulator needs closed surfaces in metres instead.
Three steps make the change. Group the labels, extract a closed surface for each group, and write the surfaces in metres.
Each step can break the asset without an error message. Examples are a label outside the table, an inward surface and a stage in millimetres.
The extension computes an X-ray image of the same volume, the image that a catheter navigation shows to the surgeon.

| Item | Value |
|---|---|
| Sources | Isaac for Healthcare, [Converting to USD](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/02-data-loading/05-converting-to-usd.html): the three stages of the converter |
| | Isaac for Healthcare, [Converter Script Fixes](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/utils/README_converter_fixes.html): sections "3. Identify Issues" and "Expected Label Values" |
| | Isaac for Healthcare, [Why Convert a CT Dataset From NIfTI or DICOM to USD?](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/02-data-loading/04-why-convert-to-usd.html): section "Mesh Representation" |
| | Isaac for Healthcare, [The Skill Library](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/agentic-workflows/08-the-skill-library.html): section "Catheter Navigation Skills" |
| | Isaac for Healthcare, [Course Overview](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/agentic-workflows/01-overview.html): section "What Happens Under the Hood?" |
| Your file | [`exercise.py`](exercise.py): 8 functions in 3 tasks and 1 extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the label table, the phantom, the table transform, a Warp kernel for X-ray images, Newton and pxr checks, plots |
| Related code in this repository | [`fundamentals/tsdf_mapping/mesh.py`](../../fundamentals/tsdf_mapping/mesh.py): `extract_mesh` runs marching cubes on a distance field. This lesson runs it on labels and adds the affine, the orientation and the units. |
| Time | About 2.5 hours, 1 more hour for the extension |
| After this lesson | You can group the labels of a segmentation and find the labels that do not fit. You can turn a voxel mask into a closed, outward mesh in metres. You can write a USD stage that Newton reads in the right size. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.
The phantom is our own: analytic shapes, no patient data.

```mermaid
flowchart LR
    V[label volume: one number per voxel] --> G[Ex 1: groups]
    A[affine: index to millimetres] --> M
    G --> M[Ex 2: closed, outward mesh in metres]
    M --> U[Ex 3: USD stage, Z up, metres]
    U --> N[Newton: a sphere rests on the body]
    H[CT values in HU] --> X[Ex 4: line integral per X-ray]
    A --> X
```

| Term | Meaning in this lesson |
|---|---|
| label | The number of one voxel in the segmentation, for example 200 for the body |
| group | A set of labels that becomes one mesh, for example the 27 labels of the spine |
| affine | The 4 x 4 matrix from a voxel index to millimetres in the patient frame |
| patient frame | LPS: x to the patient's left, y to the back, z to the head |
| closed | Every edge of the mesh belongs to exactly two triangles |
| outward | The triangle normals point out of the volume: the signed volume is positive |
| Euler characteristic | $`\chi = V - E + F`$ of a mesh: 2 for each closed surface without a handle |
| HU | Hounsfield units of CT: water 0, air -1000 |
| line integral | The sum of attenuation times path length along one X-ray |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pai`: scikit-image, trimesh, pxr 26.8, Newton 1.8.0 and Warp 1.19.0 in one interpreter. Install it once with `pixi install --frozen -e pai` (needs internet). |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Data | None to download. `run.py` writes the stage to `$IMV_DATA/physical_ai/lesson15/phantom.usda` (default `~/imv_data`). |
| GPU | Not needed. The test marked `gpu` runs in `slurms/physical_ai_gpu.sh`. |
| Background | [Lesson 07](../lesson07_sensors/README.md) (rays). Matrices, cross products. |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 15
pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 17 open tests.
The second command writes your figures and results to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26042418, 2026-11-30) or from the test that the text names.
The GPU numbers come from [`figures/results_gpu.json`](figures/results_gpu.json) (Slurm job 26042075).

The phantom of `helpers.phantom()` is a small torso. It has 64 x 52 x 40 voxels of 1 x 1 x 2 mm.
It holds a body, five vertebrae, two kidneys, a curved vessel and one stray blob.

![Slices of the phantom: CT values and groups](figures/lesson15_slices.png)

The kidneys differ from the body by 10 HU only. The label, not the CT value, says which voxel is a kidney.

### Ex 1: labels become groups, indices become millimetres

A label map holds one number per voxel. A table maps label numbers to groups, for example the 27 labels of the spine to "Spine".
A label outside the table must not disappear without a message. A group without any of its labels is no error, but worth a line in the log.
The affine turns a voxel index into millimetres. Its columns are the index axes, each scaled by its spacing.

```math
\begin{pmatrix} \textcolor{#3078db}{\mathbf{x}} \\ 1 \end{pmatrix}
= \begin{pmatrix} \textcolor{#7d6cc4}{D}\,\mathrm{diag}(\textcolor{#7d6cc4}{\mathbf{s}}) & \textcolor{#7d6cc4}{\mathbf{o}} \\ 0 & 1 \end{pmatrix}
\begin{pmatrix} \textcolor{#168874}{\mathbf{i}} \\ 1 \end{pmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\mathbf{x}} &\quad \textcolor{#3078db}{\textbf{position}\text{: millimetres in the patient frame}}
\\ \textcolor{#7d6cc4}{D} &\quad \textcolor{#7d6cc4}{\textbf{direction}\text{: unit vectors of the index axes}}
\\ \textcolor{#7d6cc4}{\mathbf{s}} &\quad \textcolor{#7d6cc4}{\textbf{spacing}\text{: millimetres between voxel centers}}
\\ \textcolor{#7d6cc4}{\mathbf{o}} &\quad \textcolor{#7d6cc4}{\textbf{origin}\text{: center of voxel (0, 0, 0)}}
\\ \textcolor{#168874}{\mathbf{i}} &\quad \textcolor{#168874}{\textbf{voxel index}\text{: (i, j, k)}}
\end{aligned}
```

Drag the entries of a matrix and watch the sign of its determinant in [`interactive_math/foundations/01_linear_maps.py`](../../interactive_math/foundations/01_linear_maps.py).

**Analogy.** A seating chart. Seat numbers belong to sections, and the hall plan says where each seat stands.

**Do.** Fill in `group_labels` and `affine`.
Three traps. The value 0 is air, not an unexpected label. A group keeps the order of the table. The spacing scales the columns of the direction matrix, not its rows.

**Observe.** The groups of the phantom (key `groups`):

| Group | Voxels | Label values of the group that the volume lacks |
|---|---|---|
| Body | 62208 | 0 |
| Spine | 3360 | 22 of 27 |
| Kidney | 864 | 0 |
| Veins | 1536 | 14 of 16 |

The other 13 groups of the table have no voxel. The stray blob has the label 250, which no group holds: `unexpected` reports it with its 32 voxels.
The normal affine has the determinant +2 and the mirrored one -2 (key `groups.affine`). The voxel volume is 2 mm³ in both.

**Teach back.** Why should a converter report a label that no group holds, instead of dropping its voxels?

<details>
<summary>Model answer</summary>

The label may come from another label table, for example a newer segmentation model. Dropped voxels leave a hole in the body without any error.
A report lets you remap the label or extend the table.

</details>

**Gap check.** Count the label values of the table by hand. Spine has 131, 33 to 56, 97 and 127, so 27 values.
All 17 groups hold 101 values (key `groups.table`). Then reread "Expected Label Values" of the converter page.

**Source pitfall.** The conversion page says that the converter groups 140 labels into 17 categories.
The label list of the converter page holds 101 values in these 17 groups. `test_ex1_the_label_table_of_the_page` counts them.

### Ex 2: a closed, outward surface in metres

Marching cubes puts a surface between the voxels inside and outside a mask, at the level 0.5.
Padding the mask with one layer of air closes the surface where a part touches the border.
The affine maps the vertices to millimetres; a factor 0.001 turns them into metres.
Two things can turn the surface inside out: the convention of the mesher and a mirrored affine.

The divergence theorem gives the volume of a closed mesh from its triangles. The sign tells the orientation.

```math
\textcolor{#3078db}{V} = \frac{1}{6} \sum_{\text{triangles}} \textcolor{#168874}{\mathbf{a}} \cdot (\textcolor{#168874}{\mathbf{b}} \times \textcolor{#168874}{\mathbf{c}})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{V} &\quad \textcolor{#3078db}{\textbf{signed volume}\text{: positive for outward normals}}
\\ \textcolor{#168874}{\mathbf{a}, \mathbf{b}, \mathbf{c}} &\quad \textcolor{#168874}{\textbf{corners}\text{: of one triangle, in order}}
\end{aligned}
```

**Analogy.** Shrink-wrap around a pile of sugar cubes. The wrap is one closed skin, and its outside faces the room.

**Do.** Fill in `mesh_volume`, `mesh_topology` and `mask_to_mesh`.
Three traps. Subtract the padding from the vertices. Turn the faces when the signed volume is negative. Convert to metres after the volume check.

**Observe.** The meshes of the phantom (key `meshes.parts`). trimesh gives the same volume and Euler number for each one:

| Mesh | Triangles | Closed surfaces | Euler characteristic | Mesh volume | Voxel volume |
|---|---|---|---|---|---|
| Body (all labels) | 21836 | 1 | 2 | 1.3589e-4 m³ | 1.3600e-4 m³ |
| Spine | 5100 | 5 | 10 | 6.607e-6 m³ | 6.720e-6 m³ |
| Kidney | 1656 | 2 | 4 | 1.692e-6 m³ | 1.728e-6 m³ |
| Veins | 2964 | 1 | 2 | 3.021e-6 m³ | 3.072e-6 m³ |
| Body, label 200 alone | 31392 | 9 | 16 | 1.2450e-4 m³ | 1.2442e-4 m³ |

![The four meshes in the frame of the table](figures/lesson15_mesh.png)

The two kidneys are ellipsoids of 10 x 8 x 20 mm. Together they hold 1.676e-6 m³ by the formula and 1.692e-6 m³ as a mesh.
The mesher alone gives a negative volume in index space. After the mirrored affine the same triangles give a positive volume (key `meshes.parts.Body.raw_volume_sign`).
A converter without the sign check is right for one scan direction by luck only.
With the check, the mirrored phantom gives the same body volume to the last digit (key `meshes.parts.Body.mirrored_volume_m3`).

The volume error falls with the voxel size (key `meshes.ellipsoid_convergence`):

![The volume error of an ellipsoid against the voxel size](figures/lesson15_volume.png)

At 1 mm voxels the mesh volume is 2.5 % too small, at 0.25 mm 0.44 %. Each halving cuts the error to 0.31, 0.37 and 0.48 of its value.

**Teach back.** The mesh of label 200 alone has 9 closed surfaces and the Euler characteristic 16. Explain both numbers.

<details>
<summary>Model answer</summary>

Label 200 holds only the body voxels that no organ claims. Each vertebra, each kidney and the stray blob leaves a cavity: 8 inner surfaces.
The vessel runs from end to end, so the outer surface has a tunnel, like a ring. A ring has the Euler characteristic 0.
So the sum is $`8 \cdot 2 + 0 = 16`$. The body hull for a simulator is the union of all labels.

</details>

**Gap check.** Compute the volume of one kidney by hand: $`\frac{4}{3}\pi \cdot 5 \cdot 4 \cdot 10 = 837.8`$ mm³.
Then reread "Mesh Representation" of the page "Why Convert a CT Dataset From NIfTI or DICOM to USD?".

### Ex 3: a USD stage in metres that a simulator reads

A stage states its unit (`metersPerUnit`) and its up axis. A USD viewer scales by `metersPerUnit`; a simulator may not.
The points stay in the patient frame. One transform on the root puts the patient on its back on a table.
The body gets a collider, and each mesh gets a semantic label for the camera of lesson 08.

**Analogy.** A parcel for another country. The contents are fine, but the address must follow the format of the receiving post office.

**Do.** Fill in `write_usd`.
Two traps. USD multiplies row vectors, so the matrix of the transform op is the transpose of `to_world`. The extent belongs to the points in the frame of the mesh, not to the world box.

**Observe.** `run.py` writes the stage `$IMV_DATA/physical_ai/lesson15/phantom.usda` (key `usd`).
It has `metersPerUnit` 1.0, the up axis Z and the default prim `/Phantom`.
OpenUSD (`pxr`) reads each mesh back with its label: `body`, `spine`, `kidney` and `veins`.
Each extent equals the one that `pxr` computes from the points.
The body lies on the table from 0.800 m to 0.840 m in height.
Newton imports the stage and drops a sphere of radius 4 mm on the belly. It rests at 0.843989 m, 1.1e-5 m below the 0.844 m of the mesh (key `usd.newton_drop`).

The same body in millimetres with `metersPerUnit` 0.001 is valid USD, and pxr gives the same size in metres.
Newton gives a warning about the non-unit linear units and reads the numbers as metres (key `usd.millimetre_stage`).
Its vertices reach 40.0 instead of 0.04.

**Teach back.** A colleague sends a stage in millimetres. It looks right in a USD viewer and breaks in the simulator. Why?

<details>
<summary>Model answer</summary>

The viewer multiplies each coordinate by `metersPerUnit`. Newton reads the coordinates as metres and only warns.
So the body is 1000 times too large in the simulation. Write the stage in metres, or scale the points before the import.

</details>

**Gap check.** The body is 40 mm deep, from the back to the belly. On a table at 0.8 m its top must be at 0.84 m.
Then reread the stage "Mesh to USD Conversion" on the page "Converting to USD".

**Source pitfall.** The conversion page names the three stages of the converter but not the unit of the mesh points.
`test_ex3_a_millimetre_stage_misleads_newton` shows why the unit matters: a valid stage in millimetres gives Newton a body 1000 times too large.

### Ex 4 (extension): an X-ray image is a line integral

An X-ray loses intensity along its path through the body. Each voxel takes a share that grows with its attenuation and the length of the path in it.
A digitally reconstructed radiograph (DRR) computes that sum for each detector pixel from the CT volume.
The exact walk visits the voxels in the order that the ray crosses their boundary planes.

```math
\frac{\textcolor{#168874}{I}}{\textcolor{#7d6cc4}{I_0}} = \exp\Big(-\sum_{v} \textcolor{#3078db}{\mu_v}\,\textcolor{#7d6cc4}{\ell_v}\Big),
\qquad
\textcolor{#3078db}{\mu_v} = \textcolor{#c05192}{\mu_w}\Big(1 + \frac{\textcolor{#168874}{\mathrm{HU}_v}}{1000}\Big)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{I} &\quad \textcolor{#168874}{\textbf{intensity}\text{: at the detector pixel}}
\\ \textcolor{#7d6cc4}{I_0} &\quad \textcolor{#7d6cc4}{\textbf{intensity}\text{: without the patient}}
\\ \textcolor{#3078db}{\mu_v} &\quad \textcolor{#3078db}{\textbf{attenuation}\text{: of voxel } v \text{, per millimetre}}
\\ \textcolor{#7d6cc4}{\ell_v} &\quad \textcolor{#7d6cc4}{\textbf{path length}\text{: of the ray in voxel } v}
\\ \textcolor{#c05192}{\mu_w} &\quad \textcolor{#c05192}{\textbf{water attenuation}\text{: a parameter, 0.02 per mm here}}
\\ \textcolor{#168874}{\mathrm{HU}_v} &\quad \textcolor{#168874}{\textbf{CT value}\text{: of voxel } v}
\end{aligned}
```

**Analogy.** A stack of tinted glass panes. The darkness behind the stack is the sum of the tints.

**Do.** Fill in `hu_to_mu` and `drr`. Walk in index space: an affine map keeps the parameter of a point on a segment.

**Observe.** The source stands 400 mm in front of the isocenter. The detector lies behind the patient, 600 mm from the source (key `drr`).
The largest line integral is 1.030: the darkest pixel keeps 36 % of the intensity.

![DRR of the phantom, without and with a guide wire](figures/lesson15_drr.png)

The vessel with contrast at 300 HU adds at most 0.0365 to a line integral, 3.6 % less light. Thin as it is, a guide wire at 3000 HU adds 0.108, 10.3 % less light.
A small ball moves by 6 mm and -4 mm. Its image moves by 9.0001 and 6.0001 pixels (key `drr.moved_ball`).
The magnification is 600 / 400 = 1.5.
The Warp kernel of the helpers walks each ray in float32. It differs from our float64 walk by 13.2 float32 epsilons of the largest value.
On an A100 the kernel renders 1024 x 1024 rays in 0.42 ms (key `drr.rows` of `results_gpu.json`).
That is 577 times faster than on the CPU of the same node.

**Teach back.** The wire is thinner than the vessel. Why does it give more contrast in the X-ray image?

<details>
<summary>Model answer</summary>

The image adds attenuation times length. Per millimetre, the wire attenuates $`2.7\,\mu_w`$ more than the blood around it.
The vessel attenuates only $`0.26\,\mu_w`$ more than the body. That factor of ten outweighs the shorter path: 2 mm against 7 mm.

</details>

**Gap check.** Project a point by hand. A shift of 6 mm at the isocenter moves the image by $`6 \cdot 600 / 400 = 9`$ mm.
That is 9 pixels of 1 mm. Then reread "Catheter Navigation Skills" of the skill library.
Its list names the digital twin, the X-ray images and the catheter physics in this order.

### Recall questions

This lesson comes last in the course. These questions link it to the lessons before it.

| Question | Related lesson |
|---|---|
| Which two things can turn a mesh inside out? | Any lesson that imports meshes into a simulator |
| What does a USD viewer do with `metersPerUnit`, and what does Newton do? | Lessons 01 and 04: units of a stage |
| Why is an X-ray image a sum, and a camera image not? | Lesson 07: a depth pixel takes only the first surface |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac for Healthcare, [MAISI Synthetic Medical Data](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/02-data-loading/03-maisi-synthetic-medical-data.html) | CT generation with the MAISI model | A large GPU model bundle. The phantom of the helpers replaces it. |
| Isaac for Healthcare, Converting to USD | The converter with smoothing and mesh reduction, and the scene in Isaac Sim | Smoothing changes the volume that the tests check. Isaac Sim does not install here (lesson 00). |
| Isaac for Healthcare, The Skill Library | The catheter navigation workflow: vessel segmentation, the viewport, the smoke tests | The skills drive Isaac Sim and need a coding agent. This lesson rebuilds the mesh and the X-ray parts. |
| Isaac for Healthcare, The Skill Library | XPBD catheter physics | Not built here. A later lesson on deformable bodies can take it. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `group_labels(labels, groups)` | Ex 1 | `{"map", "names", "counts", "missing", "unexpected"}` |
| `affine(spacing, origin, direction)` | Ex 1 | 4 x 4 matrix: voxel index to millimetres |
| `mesh_volume(vertices, faces)` | Ex 2 | Signed volume |
| `mesh_topology(faces)` | Ex 2 | `{"vertices", "edges", "faces", "euler", "closed", "oriented"}` |
| `mask_to_mesh(mask, affine_mm)` | Ex 2 | `(vertices in metres (V, 3), faces (F, 3))`, closed and outward |
| `write_usd(parts, path, to_world, collider="Body")` | Ex 3 | Writes the stage |
| `hu_to_mu(hu, mu_water=0.02)` | Ex 4 | Attenuation per millimetre |
| `drr(mu, affine_mm, geo)` | Ex 4 | Line integrals (n, n) |

Public helpers for later lessons. Load them with `course.sibling("15", "helpers")`:

| Name | Signature | Contract |
|---|---|---|
| `phantom` | `phantom(spacing=(1, 1, 2), shape=(64, 52, 40), mirror=False) -> dict` | Labels, HU, spacing, origin, direction, analytic truth |
| `patient_to_table` | `patient_to_table() -> (4, 4)` | LPS millimetres to world metres; the patient on the back, Z up |
| `read_stage` | `read_stage(path) -> dict` | Units, up axis and each mesh as pxr reads it |
| `newton_drop` | `newton_drop(path, start_xyz, radius=0.004) -> dict` | Newton imports the stage and drops a sphere on the CPU |
| `drr_warp` | `drr_warp(mu, affine, geo, device="cpu") -> dict` | The X-ray image with a Warp kernel in float32 |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 15` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 15 mask_to_mesh` | Prints our solution of one function |
| `pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py` | Writes the figures, `results.json` and the stage |
| `pixi run --frozen -e pai python physical_ai/lesson15_catheter_twin/run.py --gpu` | The GPU part: writes `figures/results_gpu.json` |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 15` | `DONE`: 18 passed in 7.0 s (CPU, job 26042418) |
| Our solution, GPU test | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --gpu --lesson 15` | `DONE`: 1 passed (A100, job 26042075) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 15` | `OPEN`: 17 open, 1 passed (the facts test), 0 failed (job 26042418) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 15` | 4 PNG files, `results.json` and the stage; `run.py` 8.9 s (job 26042418) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 15` | 7 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 15` | 0 findings in 8 files |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 15` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="07 08 15" slurms/physical_ai.sh` | Job 26042418: status 0 (all CPU rows above) |
| Slurm, GPU | `tools/submit.sh --export=ALL,LESSONS="07 15" slurms/physical_ai_gpu.sh` | Job 26042075: status 0 |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson15_catheter_twin/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson15_catheter_twin/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| Real CT data and real segmentations | The phantom has exact shapes, so the tests can use closed forms |
| Smoothing and mesh reduction | They change the volume; the converter page names them without parameters |
| Scatter, beam hardening and detector noise in the X-ray image | A DRR is the line integral only |
| The Newton drop on a GPU | The drop runs on the CPU; the GPU test covers the X-ray kernel |
