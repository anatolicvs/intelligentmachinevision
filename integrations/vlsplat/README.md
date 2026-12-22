# Lesson: Open-Vocabulary 3D Segmentation with Gaussian Splats and a Scene Graph (`integrations/vlsplat/`)

A robot that must "bring the chair" needs to know which part of its 3D map is the chair.
2D segmentation models give good masks, but only per image, and the masks of two images do not agree.
[VLSplat][up] lifts such 2D masks into a 3D Gaussian Splatting (3DGS) scene.
It then builds a small scene graph of objects and uses CLIP to repair each object in 3D.
This lesson builds the core ideas in small CPU code and tests them. It also runs the real VLSplat on an open scene.

## Overview

### One-page summary

VLSplat has four steps. Each step reads the output of the step before it.

1. Step 0 makes 2D masks with labels: SAM3 text prompts, then SAM2 masks for the rest of the image.
2. Step 1 trains 3DGS with a 16-dim object feature on each Gaussian and a codebook of 256 rows (15000 iterations).
3. Step 2 turns codebook groups into graph nodes. Each node gets a class and a 3D box. A node of a "thing" class also gets a text prompt.
4. Step 3 trains 15000 more iterations. Every 500 iterations it repairs the features of each target node with CLIP.

| Item | Value |
|---|---|
| Repository | [`yuntaeJ/VLSplat`][up], submodule `third_party/VLSplat` |
| Commit | `e70b8054f1679853b5e49ac8d3a403ce3d3540c2` (4 commits in the history) |
| License | No license file at the root. The README asks for the non-commercial 3DGS terms. See "Licenses" |
| Paper | [VLSplat: Vision-Language Guided Object-Centric 3D Gaussian Splatting via Scene Graph][paper], Jeon, Jeon, Jin, Jo and Park, NeurIPS 2026, arXiv 2611.01939 |
| Input | Posed RGB images (a COLMAP model), masks from step 0 |
| Output | Gaussians with object features, a codebook, `scene_graph.json` with classes, boxes and prompts |
| This lesson | 6 CPU modules, 28 tests, a check against 18 upstream functions, numbers in [`results/`](results/) |
| Lesson code | Our own code from the paper and the formulas of the code. The lesson copies no upstream code |
| Upstream runs here | Hypersim scene `ai_048_010` (open data) in place of ScanNet++; four Slurm jobs on nodes with four H200 NVL GPUs. The last job runs one task per GPU |

<p align="center">
  <img src="assets/flow_int-vlsplat-pipeline.png" alt="RGB images with camera poses go to step 0, the masks: upstream SAM3 and SAM2, here Grounding DINO and SAM2. Step 1, the lifting, trains 3DGS with a 16-dim feature for each Gaussian and a codebook of 256 x 16 from the images and the masks. Step 2 turns groups into scene graph nodes with a class, a box and a prompt. Step 3, the refinement, runs every 500 iterations with the CLIP gate and Eq. 6, for 30 rounds. The output, the features and scene_graph.json, gives the render-level mIoU and the point-level mIoU." width="920">
</p>

*Read from left to right; the arrow over the row gives the images to step 1 too, and the output is scored twice below.*

### Quick reference

| Stage | Upstream code at the pinned commit | Code of this lesson | What the small version leaves out |
|---|---|---|---|
| 3DGS basics | [`gaussian_renderer/__init__.py`][renderer], CUDA rasterizer | [`splat.py`](splat.py) | Tiles, spherical harmonics, the backward pass in CUDA |
| Step 1: lifting losses | [`train_vlsplat.py` L119-L274][lift-funcs], loss [L388-L420][loss] | [`lift.py`](lift.py) | The rasterizer: one toy "pixel" is one point |
| Step 2: nodes and boxes | [`build_scene_graph_nodes.py` L127-L631][nodes-geo] | [`graph.py`](graph.py) | Rendering the views for the class votes |
| Step 2: class votes | [`build_scene_graph_nodes.py` L965-L1125][votes] | `graph.vote_class` | The `none` rematch and the finalize step |
| Step 2: edges | [`graph_io.py` L37-L61][edges] | `graph.target_edges` | Nothing |
| Step 3: CLIP gate | [`gaussian_object_completion_clip.py` L204-L387][gate-code] | [`gate.py`](gate.py) | CLIP itself: a differentiable toy embedding takes its place |
| Step 3: Eq. 6 | [`refine_scene_graph.py` L307-L367][eq6] | `gate.feature_update` | Nothing |
| Evaluation | [`exp_eval_common.py` L344-L500][eval2d], [`eval_3d_point_semantic.py` L170-L556][eval3d] | [`metrics.py`](metrics.py) | Panoptic quality |
| Open scene | ScanNet++ and ScanNet v2 (signed terms) | [`hypersim.py`](hypersim.py) | Nothing: it converts a real scene |
| Masks without SAM3 | [`run_masks.sh`][runmasks] | [`masks_gdino_sam2.py`](masks_gdino_sam2.py) | SAM3 |
| Real runs | The shell scripts `1_`, `2_`, `3_` and `test_*.sh` | [`pipeline.py`](pipeline.py), [`slurms/vlsplat_hypersim.sh`](../../slurms/vlsplat_hypersim.sh) | Nothing: the real VLSplat runs |

### Source rule

Each fact about VLSplat links to a file and its lines at the pinned commit. Or it names a part of the paper.
Each number of this lesson comes from a file in [`results/`](results/), from a test, or from a named Slurm job.

### What runs where

| Part | Result | Evidence |
|---|---|---|
| Lesson, all modules | Ran on a CPU: 28 tests in 10 to 45 s, experiments in less than 60 s | [`results/results.json`](results/results.json) |
| Lesson against upstream | 18 upstream functions ran as oracles on a CPU; all agree | [`results/crosscheck_upstream.json`](results/crosscheck_upstream.json) |
| Step 0 with Grounding DINO + SAM2 | Ran: Slurm 26180107, 197 images in 393 s, peak 8729 MiB | [`results/upstream_hypersim.json`](results/upstream_hypersim.json) |
| Steps 1-3, render protocol, and the Unified-Lift baseline | Ran: Slurm 26180300 (seed 0) and 26184359 (seeds 1, 2). Test mIoU, mean of three seeds: 0.672 (VLSplat), 0.652 (Unified-Lift + Ours), 0.645 (step 1 only) | [`results/upstream_hypersim.json`](results/upstream_hypersim.json) |
| Steps 1-3, point protocol | Ran: Slurm 26180301 and 26184359. Mean mIoU of three seeds: 0.444 (VLSplat), 0.435 (Unified-Lift baseline), 0.453 (step 1 only) | [`results/upstream_hypersim.json`](results/upstream_hypersim.json) |
| SAM3 | Replaced by Grounding DINO + SAM2: the weights need an approved access request | Section "Scope and requirements" |
| VLM descriptions (variant `sam3_vlm`) | Replaced by variant `sam3`: a paid API with a key | Section "Scope and requirements" |
| ScanNet++, ScanNet v2, Replica numbers of the paper | Reference: signed terms of use | Section "Scope and requirements" |

## Core Architecture

### Data flow

<p align="center">
  <img src="assets/flow_int-vlsplat-steps.png" alt="Step 0: images/ give sam3_masks/ and sam3_json/ with the labels of 14 prompts, and sam2_masks/ with automatic masks; merge_sam2_sam3.py merges them into object_mask/ and object_mask_json/. Step 1, iterations 0 to 15000: 3DGS with a feature f for each Gaussian, render F and compare it with object_mask, then ProtoNCE on f with Hungarian labels, CE and clustering on C. Step 2: group = argmax f . C_k; a group is eligible with at least 100 Gaussians at cos &gt;= 0.9; the anisotropic graph of Eq. 1 gives pieces, 90 % mass and a box; view votes give the class and a target for a thing class. Step 3, iterations 15000 to 30000: every 500 iterations refit the boxes, then intra (G_in, G_add in the box), inter (groups of no node in the expanded box), and the CLIP gate of Eq. 5 with the feature update of Eq. 6." width="700">
</p>

*Read each frame in the direction of its arrows: step 0 and step 1 from left to right, step 2 from right to left, step 3 from left to right. The arrows between the frames carry the masks and the groups on.*

### Terms

| Term | Meaning in this lesson |
|---|---|
| Gaussian | One 3D primitive of 3DGS: center, covariance, opacity, color, and here a 16-dim feature |
| feature | The 16-dim object feature `f` of a Gaussian (`_objects_dc` upstream) |
| mask | A per-view image of instance ids; the ids of two views do not match |
| codebook | The matrix `C` with 256 rows of 16 numbers; each row is one global object id |
| group | The Gaussians whose feature picks the same codebook row |
| node | A group that passes the eligibility test, with a class and a box (`bbox_tight`) |
| target node | A node with a class in `target_classes`: cabinet, bed, chair, desk, sofa, monitor |
| gate | A number `q` in [0, 1] per candidate Gaussian; it scales the opacity during the CLIP test |
| round | One refinement pass over all target nodes; step 3 runs 30 rounds |
| render protocol | Train on train views with densification; score 2D label maps on test views |
| point protocol | Fixed Gaussians at known 3D points, all views; score one label per Gaussian |

### How VLSplat serves robot learning

The output is an object-level 3D map. Each target node has a class, a text prompt and a 3D box in meters.
A planner can ask for "the chair" and get a box and the Gaussians inside it.
The map is offline and per scene. Steps 1 to 3 took 66 min on one H200 here (Slurm 26180300). So it suits a static room that the robot visits often.

## Prerequisites

| Need | Value |
|---|---|
| Repository | This repository with the submodule: `git submodule update --init third_party/VLSplat` |
| Lesson tests | The `pora` pixi environment of this repository (CPU only) |
| Upstream runs | One GPU with compute capability 8.0, 8.6, 8.9 or 9.0. The upstream README asks for 24 GB or more ([L31][readme-req]). The peak here was 9947 MiB, in step 3 of the render run (seed 2) |
| Tools | `pixi` 0.83 or newer (the tool lock file has format 7) and `git`. `uv` runs as `pixi exec uv`. No conda, no pip into the system |
| Disk | About 35 GB, 14 GB of it the uv cache, under `$IMV_DATA/vlsplat` (environments, weights, the scene, the runs) |
| Accounts | None. No Hugging Face token, no API key, no data-set agreement |

## Quickstart

Run from the repository root. The tests and the experiments need no GPU.

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vlsplat.experiments
```

Install the real VLSplat once, on a login node with network access.
The script makes a pixi tool environment and two uv environments, each from a frozen lock file.
Then it builds the two CUDA extensions with nvcc 12.1.
It then fetches the pinned weights, checks their sha256, and converts the Hypersim scene.

```bash
source tools/env.sh
bash integrations/vlsplat/install.sh
```

Check the lesson against the upstream functions (CPU, about 30 s):

```bash
source tools/env.sh
VLSPLAT=$IMV_DATA/vlsplat
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 PYTHONPATH=. $VLSPLAT/venv/bin/python -m integrations.vlsplat.crosscheck --src $VLSPLAT/src
```

Run the real pipeline as two GPU jobs. Each job uses the whole node: one task per GPU at the same time.
A task is `STAGE[+STAGE...][@SEED]`. Task k runs on GPU k mod 4. Each task writes to its own folder.

```bash
tools/submit.sh --export=ALL,TASKS=masks+smoke --time=0-03:00:00 slurms/vlsplat_hypersim.sh
tools/submit.sh --export=ALL,TASKS="render@0 render@1 render@2 point+point_baseline@0 point+point_baseline@1 point+point_baseline@2" --time=0-04:00:00 slurms/vlsplat_hypersim.sh
```

The first job uses one GPU for about 10 min, because every other stage needs its masks.
The second job puts six tasks of about 80 min each on four GPUs. GPUs 2 and 3 have no work in the second half.
Add `render@3 point+point_baseline@3` to use them for a fourth seed. Task 11 shows how our own runs split the work.

## Tasks

### Task 1: a scene made of Gaussians

3DGS stores a scene as many small, soft ellipsoids. Each one is a Gaussian with a center, a shape, an opacity and a color.
A pixel mixes the Gaussians that cover it, front to back. VLSplat adds one more value per Gaussian: a 16-dim feature.
The same mixing renders a feature image, next to the color image.

```math
\Sigma_i = R_i\,\mathrm{diag}(\textcolor{#3078db}{s_i})^2 R_i^\top, \qquad
\alpha_i(p) = \textcolor{#7d6cc4}{o_i}\,\exp\!\big(-\tfrac12 (p - m_i)^\top {\Sigma'_i}^{-1} (p - m_i)\big)
```

```math
C(p) = \sum_i \textcolor{#3078db}{c_i}\,\alpha_i \prod_{j<i} (1 - \alpha_j), \qquad
F(p) = \sum_i \textcolor{#d0663b}{f_i}\,\alpha_i \prod_{j<i} (1 - \alpha_j)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{s_i} &\quad \textcolor{#3078db}{\textbf{scales}\text{: the three radii of Gaussian } i}
\\ \textcolor{#7d6cc4}{o_i} &\quad \textcolor{#7d6cc4}{\textbf{opacity}\text{: the alpha at the center}}
\\ \textcolor{#3078db}{c_i} &\quad \textcolor{#3078db}{\textbf{color}\text{ of Gaussian } i}
\\ \textcolor{#d0663b}{f_i} &\quad \textcolor{#d0663b}{\textbf{object feature}\text{: 16 numbers, rendered like a color}}
\end{aligned}
```

`m_i` and `Σ'_i` are the 2D center and the 2D covariance after projection, `Σ' = J W Σ Wᵀ Jᵀ` (3DGS paper, Eq. 5).
The CUDA rasterizer of the pinned commit returns the feature image as `render_object` ([`gaussian_renderer/__init__.py`][renderer]).

**Analogy.** Colored glass beads on a window. Each bead tints the light a bit. A bead in front hides part of the beads behind it.

**Do.** Read `composite`, `gaussian_alpha` and `project_covariance` in [`splat.py`](splat.py). Then run:

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests -k "covariance or front_to_back"
```

**Observe.** Three tests pass. Front-to-back compositing equals the back-to-front "over" operator to 1e-12.
The projected 2D covariance agrees with 300000 projected samples within 2 %. The 3D covariance agrees with 400000 samples within 6e-4.

**Teach back.** Say why the feature image needs no new rasterizer.
Expected answer: `F` uses the same weights `α_i Π(1 − α_j)` as the color. Only the values per Gaussian change.

**Gap check.** A usual belief: "the feature of a pixel is the feature of the front Gaussian." It is a weighted mean of many Gaussians.
So a pixel on an object edge mixes two objects. Step 1 must cope with that mix.

### Task 2: masks that do not agree, and the contrastive loss

Step 0 gives each view an instance mask. Id 3 in one view and id 3 in the next view can be two different objects.
So the training cannot use the ids as classes. It uses them only inside one view: "these pixels belong together".
The prototype contrastive loss (ProtoNCE, from PCL, Li et al. 2021) says that, per view ([`train_vlsplat.py` L169-L223][protonce]).

```math
\mathcal{L}_{\text{NCE}} = \frac{1}{K}\sum_{k=1}^{K}\;\sum_{p \in \textcolor{#3078db}{M_k}}
-\log \frac{\exp\big(\hat f_p^\top \textcolor{#7d6cc4}{u_k} / \textcolor{#d0663b}{\phi_k}\big)}
{\sum_{j}\exp\big(\hat f_p^\top \textcolor{#7d6cc4}{u_j} / \textcolor{#d0663b}{\phi_j}\big)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{M_k} &\quad \textcolor{#3078db}{\textbf{mask } k\text{ of this view, with more than 20 of the 32768 sampled pixels}}
\\ \textcolor{#7d6cc4}{u_k} &\quad \textcolor{#7d6cc4}{\textbf{prototype}\text{: mean of the unit features of mask } k\text{, held constant}}
\\ \textcolor{#d0663b}{\phi_k} &\quad \textcolor{#d0663b}{\textbf{concentration}\text{: } \mathrm{clip}(10 \cdot \textstyle\sum\|\hat f - u_k\| / (n_k \log(n_k + 10)),\ 0.5,\ 1)}
\end{aligned}
```

Only the features get this gradient. `u`, `φ` and the norm of `f` are constants (`.detach()` in the code).
A second, small term keeps `‖f‖` near 1: `mean (‖f‖ − 1)²` ([L175][protonce]).

**Analogy.** Each photo comes with a seating plan that uses its own table numbers. You cannot match the numbers between photos.
You can still learn "these guests sit together" from each photo.

**Do.** Read `proto_nce` and `prototypes` in [`lift.py`](lift.py). Then run the toy lifting in `experiments.py`, key `lifting`.
The toy has 6 objects of 120 points and 12 views. Each view sees 2 to 6 objects with random local ids.

**Observe.** `results/results.json`, key `lifting`, three seeds each, 300 iterations:

| Training | Purity at the end | Codebook rows in use |
|---|---|---|
| With ProtoNCE | 1.0, 1.0, 1.0 | 6, 6, 6 |
| Without ProtoNCE (codebook losses only) | 0.189, 0.186, 0.163 | 16, 13, 13 |

![Toy lifting](figures/toy_lifting.png)

**Teach back.** Say why the run without ProtoNCE fails.
Expected answer: the codebook losses see the features through `.detach()`. Without ProtoNCE no loss moves the features, so they stay random.

**Gap check.** The upstream weight of ProtoNCE is `1e-6` ([L420][loss]). That looks like "off". It is not: the loss is a sum over up to 32768 pixels, not a mean.
The toy has no color loss, so it uses its own weights (`1e-2`). The test `test_toy_lifting_needs_the_contrastive_term` checks the toy result.

### Task 3: one codebook for all views

The features now cluster per object, but nothing gives an object one global id. The codebook does that.
For each view, a Hungarian match gives each local mask id its own codebook row ([L247-L261][hungarian]).

```math
\textcolor{#3078db}{\pi} = \arg\max_{\pi\ \text{injective}} \sum_{l} \sum_{p \in M_l} \mathrm{softmax}\big(\textcolor{#7d6cc4}{C} f_p\big)_{\pi(l)}
```

```math
\mathcal{L}_{\text{cls}} = \frac{1}{\log 256}\,\mathrm{mean}_{p:\,\textcolor{#d0663b}{w_p}=1}\ \mathrm{CE}\big(C f_p,\ \pi(l_p)\big), \qquad
\mathcal{L}_{\text{clu}} = \mathrm{mean}_{p:\,\textcolor{#d0663b}{w_p}=1}\ \big\| \hat f_p - C_{\pi(l_p)} \big\|
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\pi} &\quad \textcolor{#3078db}{\textbf{virtual labels}\text{: local mask id to codebook row, one row per mask}}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{codebook}\text{: 256 x 16, Adam with lr 5e-4 (L296-L300)}}
\\ \textcolor{#d0663b}{w_p} &\quad \textcolor{#d0663b}{\textbf{confidence}\text{: 1 if the own prototype wins the softmax by more than 0.2}}
\end{aligned}
```

The confidence uses the ProtoNCE softmax with `φ = clip(0.1 φ, 0.1, 1)` and every mask ([L119-L167][confidence]).
The total loss uses `L_cls` only when some argmax differs from its virtual label ([L401-L407][loss]).
The total loss is `(1 − λ) L1 + λ (1 − SSIM) + 1e-6 L_NCE + 1e-4 L_cls + 1 · L_clu + 1e-6 L_reg` ([L420][loss]; `--weight_loss 1e-0` in `1_train_15k.sh`).
The group of a Gaussian is `argmax_k f · C_k` with the raw rows of `C` ([`build_scene_graph_nodes.py` L657-L663][classids]).

**Analogy.** A coat check. Each guest brings a ticket from home with any number on it. The clerk gives each coat a fixed hook.
The Hungarian match is the clerk: it picks the hooks that the coats already lean toward.

**Do.** Read `virtual_labels`, `classification_loss`, `clustering_loss` and `assign_groups` in [`lift.py`](lift.py). Then run:

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests -k "virtual or clustering or assign"
```

**Observe.** The test compares the match with a search over all 60 injective maps of 3 masks to 5 rows. They agree.
The upstream functions agree (`results/crosscheck_upstream.json`). ProtoNCE has a relative difference of 0.0. The confidence map and the virtual labels differ in 0 pixels.

**Teach back.** Say which tensor `L_cls` and `L_clu` train.
Expected answer: only the codebook. Both read `f` through `.detach()`. The codebook follows the features.

**Gap check.** A usual belief: "the group is the row with the largest cosine." The code takes the largest dot product with the raw rows.
A row with a larger norm wins more often. The thresholds of step 2 then use the cosine to that row.

### Task 4: from a group to an object in 3D

A group can hold floaters: small pieces far from the object, or a second object with a similar feature.
Step 2 keeps a group only with at least 100 Gaussians at cosine >= 0.9 to its row ([L1362-L1377][eligible]).
It then builds a graph over those Gaussians with an anisotropic test (paper Eq. 1, code [L179-L331][aniso]).

```math
(i, j) \in E \iff \|\mu_j - \mu_i\| \le \textcolor{#3078db}{\alpha}\Big(\sqrt{\hat d^\top \Sigma_i \hat d} + \sqrt{\hat d^\top \Sigma_j \hat d}\Big),
\qquad \textcolor{#3078db}{\alpha} = 0.32 + \textcolor{#7d6cc4}{u}\,(2.05 - 0.32)
```

```math
% legend
\begin{aligned}
\hat d &\quad \text{unit direction from } \mu_i \text{ to } \mu_j
\\ \textcolor{#3078db}{\alpha} &\quad \textcolor{#3078db}{\textbf{gap scale}\text{: 1.185 for the default}}
\\ \textcolor{#7d6cc4}{u} &\quad \textcolor{#7d6cc4}{\textbf{overlap tolerance}\text{: 0.5 in the configuration}}
\end{aligned}
```

The configuration key of `u` is `roi_overlap_tolerance` ([config L39][cfg-graph]).
Only the 4 nearest centers are candidates (`roi_k`). The connected components are pieces.
The largest pieces that hold 90 % of the Gaussians define a box. Every Gaussian inside that box stays, and the box of those is `bbox_tight` ([L449-L631][roi]).
A target node can also take other groups ([L1248-L1290][union]). Such a group needs more than 100 Gaussians at cosine > 0.9 to the node's row.

**Analogy.** Beads on threads. Two beads touch when their sizes along the line between them overlap.
A long bead reaches far along its axis, but not to the side.

**Do.** Read `anisotropic_edges`, `components`, `mass_selection` and `roi_box` in [`graph.py`](graph.py).
The experiment builds a toy table. It has a flat top, four long legs, 12 stray points and a far fragment of 25 points.

**Observe.** `results/results.json`, key `graph`:

| Test | Pieces | Gaussians kept | Far fragment kept | Box, x range [m] |
|---|---|---|---|---|
| Isotropic, same volume per Gaussian | 62 | 485 of 497 | 25 of 25 | -0.597 to 2.040 |
| Anisotropic, u = 0.5 | 15 | 461 of 497 | 0 of 25 | -0.600 to 0.597 |
| Anisotropic, u = 0 | 273 | 485 of 497 | 24 of 25 | -0.600 to 2.024 |

![Anisotropic grouping and the box](figures/anisotropic_roi.png)

**Teach back.** Say why the isotropic test keeps the far fragment.
Expected answer: spheres break the long legs and the flat top into many pieces. No small set of pieces holds 90 % of the mass, so the far fragment joins the box.

**Gap check.** The paper says "after discarding spatially isolated components". The code keeps every Gaussian inside the box of the 90 % pieces.
So a stray point inside the box stays, and a straggler of the main part outside that box goes.

### Task 5: a class for each node, and the graph edges

Step 2 renders each node's group into the training views and compares it with the labeled masks ([L965-L1125][votes]).
A view votes only if the group covers at least 1000 pixels inside a 10 % image margin.
Each such view casts one vote: the mask label with the most of those pixels. The label with the most view votes wins.
On equal votes, a label other than `none` wins. Then a label other than `sam2` wins. Last, the larger label string wins.
A node is a target when its class is one of `cabinet bed chair desk sofa monitor` ([config L35][cfg-graph]).
Variant `sam3` sets the prompt to the class name and skips the VLM ([`init_scene_graph.py` L190-L198][variant]).

Two target nodes get an edge when their grown boxes overlap by at least `1e-4` m³ ([`graph_io.py` L37-L61][edges]). Each box grows by 10 % per side.

**Analogy.** A jury. Each camera is a juror that saw the object well enough. One juror, one vote.

**Do.** Read `vote_class`, `eligible_groups` and `target_edges` in [`graph.py`](graph.py). Then run:

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests -k "vote or eligible or target_edges"
```

**Observe.** In `test_vote_rule_and_margin`, a group is half chair, half sofa. The margin removes column 5 only, so sofa has 20 columns and chair 19.
Sofa wins both views. With equal counts the rule picks `sofa` over `chair` and `none`: the string order decides.

**Teach back.** Say what the edges of the graph change in step 3.
Expected answer: nothing. `graph_io.py` says that edges are "written for inspection only" and "never read back" ([L1-L7][graphio-doc]).

**Gap check.** The paper speaks of "neighboring foreground nodes" (Eq. 3). The code does not use the edges for that.
It excludes the groups of every node of the graph from inter-node candidates ([`refine_scene_graph.py` L603-L608][excluded]).

### Task 6: the CLIP gate

Step 3 repairs each target node. It first splits the Gaussians inside the node's box (paper Eq. 2-3, code [L611-L665][refine-nodes]).

| Set | Intra phase | Inter phase |
|---|---|---|
| `G_in` | Node Gaussians in `bbox_tight` with cosine >= `τ_f` = 0.95 to their row | The same |
| `G_add` | Node Gaussians in `bbox_tight` with cosine < 0.95 | Gaussians in the box grown by 10 % whose group belongs to no node |

Each Gaussian of `G_add` gets a gate `q`. VLSplat renders the node from synthetic views and asks CLIP whether the gated Gaussians help.

```math
I^{\text{base}}_v = R_v(\textcolor{#3078db}{G_{\text{in}}}), \qquad I^{\text{gate}}_v = R_v(\textcolor{#3078db}{G_{\text{in}}} \cup \textcolor{#7d6cc4}{q} \odot \textcolor{#d0663b}{G_{\text{add}}}), \qquad
\mathcal{L}_{\text{gate}} = -\frac{1}{M}\sum_{v=1}^{M}\Big[\mathrm{sim}(I^{\text{gate}}_v, t) - \mathrm{sim}(I^{\text{base}}_v, t)\Big]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{G_{\text{in}}} &\quad \textcolor{#3078db}{\textbf{core}\text{: reliable Gaussians of the node}}
\\ \textcolor{#7d6cc4}{q} &\quad \textcolor{#7d6cc4}{\textbf{gates}\text{: sigmoid of a logit, start 0.5, Adam lr 5e-2, 40 steps}}
\\ \textcolor{#d0663b}{G_{\text{add}}} &\quad \textcolor{#d0663b}{\textbf{candidates}\text{: opacity becomes } \mathrm{clamp}(o\,q,\ 10^{-6},\ 1 - 10^{-6})}
\end{aligned}
```

`M` = 4 views per step: 2 random orbit views and their 2 opposite views ([`render_synthetic.py` L249-L260][opposite]).
The views have 224 x 224 pixels and a field of view of 50°. The camera orbits the normalized node center (paper, Section C). The radius is 0.8 to 1.2, the elevation ±30°.
The background is white. `t` is the CLIP text embedding of the node prompt, ViT-L-14 `openai` ([L114-L143][clipwrap]).

**Analogy.** A dimmer switch on each doubtful bead. You turn the dimmers and ask a judge: does the picture look more like a chair than before?

**Do.** Read `optimize_toy_gates`, `toy_clip_embed` and `gated_opacity` in [`gate.py`](gate.py).
The toy node is a 2D chair: a seat in `G_in`, four legs and three blue blobs in `G_add`.
A rotation-invariant "ink" embedding takes the place of CLIP. The target is the embedding of the full chair.

**Observe.** `results/results.json`, key `gate`: the legs end at gates 0.813, 0.784, 0.814 and 0.788, all above `τ_g` = 0.7.
The blobs end at 0.149. The loss falls from 0.0147 to 0.0022 in 40 steps. The 40 steps take about 1 s on a CPU (key `gate.seconds`).

![Toy CLIP gate](figures/toy_gate.png)

**Teach back.** Say why the loss compares with the base image and does not maximize `sim(I_gate, t)` alone.
Expected answer: the base already looks like a chair. The difference measures only what the candidates add.

**Gap check.** A usual belief: "the gate removes the bad Gaussians." It does not change the scene.
The opacity that step 3 copies back is the one that `optimize_gates` never changes ([L433-L436][copyback]).
Only the features change, in Task 7.

### Task 7: the feature update and the refinement rounds

The gates decide the direction of a feature move (paper Eq. 6, code [L307-L367][eq6]).
A candidate with `q >= 0.7` turns toward the node's row `c`. A candidate below turns away. The length `‖f‖` stays.

```math
u' = \mathrm{norm}\big((1 - \textcolor{#3078db}{\rho})\,u \pm \textcolor{#3078db}{\rho}\,c\big), \qquad f' = \|f\|\,u'
```

```math
\textcolor{#7d6cc4}{\text{attract}}:\ a' = \min\big(a + 0.55\,(0.95 - a),\ 0.95\big),\ \rho = \frac{a' - a}{1 - a}; \qquad
\textcolor{#d0663b}{\text{repel}}:\ a' = \max\big(a - \beta\,(a - 0.05),\ 0.05\big),\ \rho = \frac{a - a'}{1 + a}
```

```math
% legend
\begin{aligned}
a &\quad \text{cosine of } u \text{ and } c \text{ before the step}
\\ \textcolor{#3078db}{\rho} &\quad \textcolor{#3078db}{\textbf{step}\text{: clipped to } [-0.5,\ 0.5]}
\\ \textcolor{#7d6cc4}{\text{attract}} &\quad \textcolor{#7d6cc4}{q \ge 0.7\text{: plus sign}}
\\ \textcolor{#d0663b}{\text{repel}} &\quad \textcolor{#d0663b}{q < 0.7\text{: minus sign, } \beta = 0.02 + 0.15\max(0,\ 0.7 - q)}
\end{aligned}
```

Before the normalization, `m · c` equals `a'` exactly. So the cosine after the step is `a' / ‖m‖`.
A round first refits the boxes. Then it runs intra and inter for every target node ([L668-L697][cycle]). It writes all feature moves at the end, averaged per Gaussian.
Rounds run at iterations 15000, 15500, ..., 29500: 30 rounds ([`train_vlsplat.py` L70-L87][schedule]). Each class refines at most its 5 largest nodes ([L566-L585][cap]).

**Analogy.** A compass needle near a magnet. A trusted bead swings toward the magnet. A distrusted bead swings away, but only to "east-west", not to "south".

**Do.** Read `feature_update` in [`gate.py`](gate.py). The experiment applies 30 rounds with a fixed gate to features at cosine 0.9, 0.5, 0.0 and -0.5.

**Observe.** `results/results.json`, key `gate.eq6_trajectories`:

| Gate | Start 0.9 | Start 0.5 | Start 0.0 | Start -0.5 |
|---|---|---|---|---|
| q = 0.9, after 1 round | 0.9466 | 0.8631 | 0.7071 | 0.5 |
| q = 0.9, after 30 rounds | 0.95 | 0.95 | 0.95 | 0.95 |
| q = 0.4, after 1 round | 0.8941 | 0.4849 | 0.0476 | -0.189 |
| q = 0.4, after 30 rounds | 0.5742 | 0.1611 | 0.05 | 0.05 |

![Eq. 6 over 30 rounds](figures/eq6_rounds.png)

**Teach back.** Say why one attract step from cosine 0.0 gives 0.7071 and not 0.5225.
Expected answer: `a' = 0.5225` asks for `ρ = 0.5225`, and the clip gives 0.5. Then `m = 0.5 u + 0.5 c` has cosine 0.7071.

**Gap check.** The paper says that Eq. 6 repels low-gate candidates. For a cosine below the floor 0.05, the code pulls the feature up to 0.05.
The start -0.5 shows it: -0.189 after one round, 0.05 later. "Repel" means "toward orthogonal", not "away as far as possible".

### Task 8: two ways to score

The paper scores two protocols. Both use 13 classes. Both average only over classes that occur in the ground truth.

| Item | Render protocol | Point protocol |
|---|---|---|
| Code | [`exp_eval_common.py` L344-L500][eval2d] | [`eval_3d_point_semantic.py` L170-L556][eval3d] |
| Unit | Pixel of a rendered test view | One Gaussian, matched to a ground-truth point |
| No label in the ground truth | Void (255): the pixel does not count | Id 0: a predicted class on it is a false positive |
| No prediction | Extra column: it lowers the recall of the true class | Id 0: a miss |
| Training | Train split, densification on (`vlsplat_render_scannetpp`) | All views, fixed Gaussians (`vlsplat_point_scannetv2`) |
| Variant † | None | ROI-thing: drop thing-node Gaussians outside the node box |

```math
\mathrm{IoU}_c = \frac{\textcolor{#3078db}{TP_c}}{\textcolor{#3078db}{TP_c} + \textcolor{#7d6cc4}{FP_c} + \textcolor{#d0663b}{FN_c}}, \qquad
\mathrm{Acc}_c = \frac{TP_c}{TP_c + FN_c}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{TP_c} &\quad \textcolor{#3078db}{\textbf{true positives}\text{ of class } c}
\\ \textcolor{#7d6cc4}{FP_c} &\quad \textcolor{#7d6cc4}{\textbf{false positives}\text{: predicted } c\text{, other truth}}
\\ \textcolor{#d0663b}{FN_c} &\quad \textcolor{#d0663b}{\textbf{false negatives}\text{: truth } c\text{, other or no prediction}}
\end{aligned}
```

**Analogy.** Two exams on the same subject. One grades photos of the room, the other grades a list of 3D points.

**Do.** Read [`metrics.py`](metrics.py). Then run:

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests -k "metrics or roi_thing"
```

**Observe.** The render test agrees with the confusion matrix of scikit-learn. The point test shows the false positive on unlabeled truth: IoU of class 1 is 2/3, not 1.
`results/crosscheck_upstream.json`: the upstream functions give the same render mIoU and mAcc, the same point mIoU and the same ROI-thing mask.

**Teach back.** Say why the dagger row of Table 3 (61.89 mIoU) does not compare with the row "Ours" (40.49 mIoU).
Expected answer: they score fewer Gaussians. The ROI-thing mask drops the thing Gaussians outside each node box.

**Gap check.** The paper calls `picture` a stuff class (Section 4). The point evaluation lists `picture` as a thing ([L52][things]), so the ROI-thing mask crops pictures too.

### Task 9: an open scene in the upstream layout

ScanNet++ and ScanNet v2 need a signed agreement, so this lesson uses Hypersim (Apple, CC BY-SA 3.0).
Hypersim renders indoor scenes with exact camera poses, a world position per pixel and NYU40 labels per pixel.
[`hypersim.py`](hypersim.py) reads single files out of the remote scene zip with HTTP range requests.
It writes the folder layout of upstream: `images/`, `sparse/0/` (COLMAP text), `train_test_lists.json`, `gt/render/` and `gt/points/`.

| Choice | Value | Why |
|---|---|---|
| Scene | `ai_048_010`, cameras `cam_00` and `cam_01`, 197 frames | A living room with sofa, chair, desk, cabinet, picture, door and window; a centered camera |
| Camera | PINHOLE, 1024 x 768, `fx = fy = 886.81`, `cx = 512`, `cy = 384` | Horizontal FOV 60°, from `M_cam_from_uv` of the camera CSV |
| Axes | Hypersim: x right, y up, z back. COLMAP: x right, y down, z forward | `R_colmap = R_hypersim · diag(1, −1, −1)` |
| Units | Meters: positions × `meters_per_asset_unit` = 0.01 | Upstream boxes and the edge threshold assume meters |
| Images | Own tone map of `color.hdf5`, one exposure for the scene (scale 0.905) | 3DGS assumes constant colors; the per-frame JPEG previews change exposure |
| Split | Every 8th frame of each camera is a test view: 171 train, 26 test | The `llffhold = 8` habit of 3DGS |
| Points | Position maps, every 4th pixel, voxels of 2 cm: 479386 points | `points3D.ply` for the start, and the point ground truth |
| Labels | NYU40 to the 13 classes with the upstream table ([L137-L150][nyu40]) | The same table as the point evaluation |

The NYU40 table of upstream has no row for `monitor`. This scene has no bed and no curtain. Its ceiling has no label: 0 points carry NYU40 id 22 (`gt/points/`).
Pixel shares of the ground truth, all 197 views (`meta.json`):

| wall | floor | sofa | picture | door | window | chair | desk | cabinet | void |
|---|---|---|---|---|---|---|---|---|---|
| 40.1 % | 14.6 % | 9.5 % | 7.6 % | 3.5 % | 3.4 % | 2.7 % | 2.0 % | 2.0 % | 14.6 % |

**Analogy.** A flight simulator for the method. The data look real, and you know every answer.

**Do.** Read `hypersim_to_colmap`, `tonemap_scale` and `voxel_majority` in [`hypersim.py`](hypersim.py). Then run:

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests -k "camera_conversion or rotmat or tonemap or nyu40"
```

**Observe.** A point on the ray of pixel `(i, j)` projects to `(j + 0.5, i + 0.5)` within 1e-9 px.
On the real scene, the self-check in `meta.json` gives a median reprojection error of 0.10 px. The maximum is 4.46 px.
The conversion ran on a CPU node. It fetched 197 frames in 86 s and wrote the scene (234 MB) in 234 s.

**Teach back.** Say why the y and z axes flip.
Expected answer: Hypersim follows OpenGL (the camera looks along −z, y up). COLMAP and 3DGS look along +z with y down.

**Gap check.** The upstream synthetic orbit uses the world z axis as "up" ([`render_synthetic.py` L221-L247][orbit]).
Hypersim and ScanNet are z-up, so the CLIP views stand upright. A y-up scene would give sideways views.

### Task 10: masks without SAM3

Upstream step 0 asks SAM3 for 14 text prompts per image ([`run_masks.sh`][runmasks]). Hugging Face gates the SAM3 weights.
[`masks_gdino_sam2.py`](masks_gdino_sam2.py) uses Grounding DINO tiny for boxes and SAM2.1 Hiera-L for one mask per box.
It paints the masks in prompt order, like SAM3. Then it runs the upstream clean-up functions unchanged: one mask per wall, floor and ceiling, no duplicates, area >= 500.
Then the upstream SAM2 automatic masks and the upstream merge run as they are.
The merge keeps a SAM2 mask only with area >= 200 and an overlap <= 0.3 with labeled masks ([`merge_sam2_sam3.py` L47-L48][merge]).
It also renames `table` to `desk` and deletes the folders `sam2_*` and `sam3_*` ([L37-L60][merge-rest]).

| Model | Revision | License | Use |
|---|---|---|---|
| `IDEA-Research/grounding-dino-tiny` | `a2bb814` | Apache-2.0 | Boxes, thresholds 0.35 (box) and 0.25 (text) |
| `facebook/sam2.1-hiera-large` (`sam2.1_hiera_large.pt`) | `665f8e2`, sha256 `2647878d...` | Apache-2.0 | Box-to-mask and automatic masks |
| `facebookresearch/sam2` code | `2b90b9f` | Apache-2.0 | Source on `PYTHONPATH`, no CUDA extension |

**Analogy.** A substitute teacher with the same lesson plan. The plan (prompts, clean-up, merge) stays. Only the person who points at things changes.

**Do.** Read `paint_in_prompt_order` and `main` in [`masks_gdino_sam2.py`](masks_gdino_sam2.py).

**Observe.** Slurm job 26180107 ran step 0 on the 197 images of the scene (`results/upstream_hypersim.json`, key `masks`).
The peak memory is the used memory of the GPU, read with `nvidia-smi` every 2 s.

| Step | Time | Peak GPU memory | Output |
|---|---|---|---|
| Grounding DINO + SAM2 per prompt (our script) | 242 s, of it 205 s for the image loop | 3799 MiB | 2811 boxes, 2063 masks after the clean-up |
| SAM2 automatic masks (upstream script) | 73 s | 8729 MiB | Masks without labels |
| Merge (upstream script) | 78 s | CPU only | 4345 masks: 2063 with a label, 2282 SAM2-only |
| All of step 0 | 393 s, the sum of the three steps: 2.0 s per image | | Paper, Table 6: 1.8 s per image with SAM3 on an RTX 3090 |

Masks with a label, per label (key `mask_instances_by_label`; the merge counts `table` as `desk`):

| picture | desk | curtain | floor | sofa | wall | window | chair | ceiling | cabinet | door | bed | monitor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 462 | 256 | 192 | 184 | 171 | 164 | 163 | 142 | 135 | 107 | 76 | 8 | 3 |

![Step-0 masks on a test view](figures/hypersim_masks.png)

**Teach back.** Say what the merge does with a SAM2 mask that covers half of a labeled sofa mask.
Expected answer: it drops it. The overlap 0.5 is above 0.3.

**Gap check.** Grounding DINO is a detector, not a segmenter: one box per object. Stuff such as `Wall` gives one box over many walls, or none.
In the figure, the masks call the left window `curtain`. They also label the ceiling, which the ground truth leaves void.
The ground truth of this scene has no bed, no curtain and no monitor. Step 0 still gives 8, 192 and 3 such masks.
Each error of step 0 reaches every later step.

### Task 11: the real VLSplat on an open scene

The real pipeline runs the upstream scripts at the pinned commit, unchanged, on the Hypersim scene.
[`pipeline.py`](pipeline.py) sets the environment variables of the scripts. It also measures each step and reads the reports.

| Stage | Upstream file | Setting |
|---|---|---|
| Masks | Our `masks_gdino_sam2.py`, then `preprocess/sam2/generate_object_masks_sam2.py` and `preprocess/merge_sam2_sam3.py` | The 14 prompts of `run_masks.sh` |
| Step 1 | `1_train_15k.sh` | `DATASET_CONFIG` = `vlsplat_render_scannetpp` or `vlsplat_point_scannetv2`, `SEED=0` |
| Step 2 | `2_init_scene_graph.sh` | `PIPELINE_VARIANT=sam3`: no VLM |
| Step 3 | `3_train_15k_30k.sh` | The same configuration |
| Baseline | `3_train_15k_30k.sh` with `DATASET_CONFIG=unified_lift+ours_scannetpp`, then `script/prepare_scene_graph_for_unified_lift.py` | "Unified-Lift + Ours" of Table 2: the same masks, no refinement |
| Point baseline | `3_train_15k_30k.sh --unified-lift` with `vlsplat_point_scannetv2`, from the step-1 checkpoint of the point stage | The same comparison on the point protocol |
| Render evaluation | `script/eval_ckpt_semantic_vs_gt.py --split test` | 26 test views, ground truth in `gt/render/` |
| Point evaluation | `script/eval_3d_point_semantic.py --no-panoptic` | 479386 fixed Gaussians, ground truth in `gt/points/` |

**Analogy.** A dress rehearsal on a borrowed stage. The script and the actors are the original ones. The stage is new, and one actor (SAM3) has a stand-in.

**Do.** Submit the two jobs of the Quickstart. Then make the figures and the summary from the job folders:

```bash
source tools/env.sh
VLSPLAT=$IMV_DATA/vlsplat
RUNS=$VLSPLAT/runs
MAPS=$RUNS/26180300
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vlsplat.upstream_figures \
  --scene-dir $VLSPLAT/data/hypersim/ai_048_010 \
  --runs $RUNS/26180107 $RUNS/26180300 $RUNS/26180301 $RUNS/26184359 \
  --view c00_0000 --pred-maps \
  "step 1 only=$MAPS/eval_stage1_only/pred_labels/c00_0000.png" \
  "Unified-Lift + Ours=$MAPS/eval_unified_lift/pred_labels/c00_0000.png" \
  "VLSplat=$MAPS/eval_vlsplat/pred_labels/c00_0000.png"
```

Replace the job numbers with your own. `--runs` takes job folders; a folder with one subfolder per task gives one entry per task.

**Observe.** All numbers come from [`results/upstream_hypersim.json`](results/upstream_hypersim.json), except the wall times of the jobs.

The jobs:

| Slurm job | Stages | Wall time of the job | Result |
|---|---|---|---|
| 26180107 | `masks smoke` | 9 min 7 s (masks: 393 s) | The masks are good. The smoke steps 3 and later stop by design, see [Problems in the runs](#problems-in-the-runs) |
| 26180300 | `render` | 1 h 22 min 12 s | Exit 0 |
| 26180301 | `point` | 1 h 0 min 58 s | Exit 0 |
| 26184359 | one task per GPU: `point_baseline@0`, `render@1`, `render@2`, `point+point_baseline@1`, `point+point_baseline@2` | 1 h 37 min 9 s | Exit 0 |

Each node has 4 NVIDIA H200 NVL GPUs with 143771 MiB each. The wall times come from `sacct`.
Slurm 26180107, 26180300 and 26180301 ran their stages one after the other on GPU 0, with no utilization log.
Slurm 26184359 runs one task per GPU: task k on GPU k mod 4, with 1/4 of the cores each.

Utilization of Slurm 26184359: `nvidia-smi` every 30 s, 195 samples per GPU (`gpu_util.csv` in the job folder). A GPU with no task left counts as 0 % until the job ends.

| GPU | Tasks | Mean utilization | Mean memory used |
|---|---|---|---|
| 0 | `point_baseline@0`, `point+point_baseline@2` | 78.2 % | 6304 MiB |
| 1 | `render@1` | 70.1 % | 6694 MiB |
| 2 | `render@2` | 78.8 % | 7564 MiB |
| 3 | `point+point_baseline@1` | 57.3 % | 4717 MiB |

The steps of the five tasks take 5.8 h in total; the job took 1 h 37 min 9 s. Four tasks at once make a step a little slower. Step 1 of the render run took 877 s alone (seed 0). In the parallel job it took 928 s and 926 s. The time of step 3 also grows with the number of target nodes.

| Seed | Target nodes | Step 3 of the render run |
|---|---|---|
| 0 | 8 | 3051 s |
| 1 | 9 | 3291 s |
| 2 | 11 | 3752 s |

Time and peak GPU memory of each step, seed 0:

| Step | Render run | Point run |
|---|---|---|
| Step 1, iterations 0 to 15000 | 876.9 s, 4843 MiB | 799.7 s, 3257 MiB |
| Step 2, scene graph | 43.1 s, 1889 MiB | 23.9 s, 1505 MiB |
| Step 3, iterations 15000 to 30000 with refinement | 3050.6 s, 9903 MiB | 2829.6 s, 8769 MiB |
| Baseline, iterations 15000 to 30000 without refinement | 882.1 s, 4121 MiB | 853.7 s, 3441 MiB (Slurm 26184359) |
| Graph of the baseline | 13.2 s, 1889 MiB | 11.7 s, 1503 MiB |
| Evaluation of one model | 19.5 to 23.5 s, 2835 MiB | 2.0 s, CPU only |

The paper measures "3 min" per 1000 iterations on an RTX 3090 (Table 6). Step 1 here takes 58 s per 1000 iterations.
The baseline trains the same 15000 iterations as step 3 without refinement, in 882.1 s.
So the refinement (the CLIP gate and Eq. 6) adds 2168 s to the render run.

The scene graphs of seed 0:

| Graph | Nodes | `none` nodes | Target nodes | Edges |
|---|---|---|---|---|
| Render run, step 2 | 74 | 41 | 8: desk 3, cabinet 2, sofa 2, chair 1 | 6 |
| Render run, after step 3 | 74 | 40 | 8: desk 3, cabinet 2, sofa 2, chair 1 | 6 |
| Render run, Unified-Lift baseline | 67 | 33 | 7: desk 2, cabinet 2, sofa 2, chair 1 | 0 |
| Point run, step 2 | 62 | 29 | 8: desk 3, cabinet 2, sofa 2, chair 1 | 6 |
| Point run, after step 3 | 64 | 31 | 8: desk 3, cabinet 2, sofa 2, chair 1 | 6 |
| Point run, Unified-Lift baseline | 51 | 21 | 5: desk 2, cabinet 2, sofa 1 | 0 |

Step 3 keeps the target nodes of step 2. Then `finalize_scene_graph.py` gives groups without a node to the most similar node ([L280-L290][finalize]).
In the render run, this added these groups: desk 1, sofa 1, wall 2, picture 1, window 1.

Render protocol, seed 0: 26 test views. The mean is over the 9 classes in the test ground truth.
Thing and stuff are the splits of the paper (Section 4): cabinet, chair, sofa, desk are the thing classes here.

| Model | mIoU | mAcc | Thing mIoU | Stuff mIoU |
|---|---|---|---|---|
| Every pixel `wall` (a trivial reference) | 0.050 | 0.111 | - | - |
| Step 1 only, 15000 iterations, step-2 graph | 0.621 | 0.656 | 0.606 | 0.633 |
| Unified-Lift + Ours, 30000 iterations, no refinement | 0.646 | 0.694 | 0.639 | 0.651 |
| VLSplat, 30000 iterations, with refinement | 0.676 | 0.722 | 0.647 | 0.699 |
| Paper, Table 2, ScanNet++, Unified-Lift + Ours | - | - | 0.644 | 0.686 |
| Paper, Table 2, ScanNet++, VLSplat | - | - | 0.698 | 0.678 |

Our `metrics.py` gets the same scores from the saved label maps. The upstream report gives mIoU 0.676 for VLSplat; our value is 0.6762.

The paper numbers come from 10 ScanNet++ scenes (Section 4.1), ours from one Hypersim scene. They show the scale only.

IoU per class on the render protocol, seed 0:

| Class | Step 1 only | Unified-Lift + Ours | VLSplat |
|---|---|---|---|
| wall | 0.634 | 0.701 | 0.712 |
| floor | 0.862 | 0.852 | 0.877 |
| cabinet | 0.685 | 0.650 | 0.652 |
| chair | 0.066 | 0.067 | 0.067 |
| sofa | 0.842 | 0.907 | 0.960 |
| door | 0.000 | 0.000 | 0.000 |
| window | 0.795 | 0.767 | 0.972 |
| picture | 0.872 | 0.935 | 0.935 |
| desk | 0.831 | 0.934 | 0.910 |

Point protocol, seed 0: 479386 Gaussians with fixed positions. 68873 of them have the ground truth 0: none of the 13 classes. A prediction on such a point counts as a false positive ([L406-L446][semmetrics]). `ROI-thing` drops the thing points outside the box of their node (`assign_roi_thing_only`). This is the restricted protocol of Table 3 (†).

| Model | mIoU | mAcc | Thing mIoU | Stuff mIoU |
|---|---|---|---|---|
| Step 1 only, step-2 graph | 0.450 | 0.618 | 0.378 | 0.509 |
| Unified-Lift baseline, no refinement | 0.443 | 0.590 | 0.361 | 0.509 |
| VLSplat, with refinement | 0.440 | 0.586 | 0.358 | 0.505 |
| Step 1 only, `ROI-thing` | 0.493 | 0.622 | 0.420 | 0.552 |
| Unified-Lift baseline, `ROI-thing` | 0.208 | 0.242 | 0.000 | 0.374 |
| VLSplat, `ROI-thing` | 0.489 | 0.597 | 0.412 | 0.551 |
| Paper, Table 3, ScanNetV2, VLSplat | 0.405 | 0.595 | - | - |
| Paper, Table 3, ScanNetV2, VLSplat with ROI (†) | 0.619 | 0.791 | - | - |

The step-1-only point evaluation of seed 0 ran after Slurm 26180301, on a CPU, with the same upstream script and arguments.

Three seeds (`SEED` of the upstream scripts, `safe_state`). Render protocol, test mIoU:

| Seed | Slurm job | Step 1 only | Unified-Lift + Ours | VLSplat | Thing, Unified-Lift + Ours | Thing, VLSplat |
|---|---|---|---|---|---|---|
| 0 | 26180300 | 0.621 | 0.646 | 0.676 | 0.639 | 0.647 |
| 1 | 26184359 | 0.659 | 0.676 | 0.709 | 0.726 | 0.738 |
| 2 | 26184359 | 0.655 | 0.634 | 0.632 | 0.721 | 0.724 |
| Mean ± SD | | 0.645 ± 0.021 | 0.652 ± 0.022 | 0.672 ± 0.039 | 0.695 ± 0.049 | 0.703 ± 0.049 |

Point protocol, mIoU:

| Seed | Slurm job | Step 1 only | Unified-Lift baseline | VLSplat | VLSplat, `ROI-thing` |
|---|---|---|---|---|---|
| 0 | 26180301, 26184359 | 0.450 | 0.443 | 0.440 | 0.489 |
| 1 | 26184359 | 0.447 | 0.431 | 0.437 | 0.486 |
| 2 | 26184359 | 0.461 | 0.430 | 0.455 | 0.518 |
| Mean ± SD | | 0.453 ± 0.007 | 0.435 ± 0.007 | 0.444 ± 0.010 | 0.498 ± 0.018 |

SD is the sample standard deviation over the seeds. The tables above this one show seed 0.

Points per class on the point protocol, seed 0:

| Class | Points in the ground truth | Predicted, step 1 only | Predicted, VLSplat |
|---|---|---|---|
| cabinet | 11743 | 19783 | 17955 |
| desk | 3606 | 8193 | 6752 |
| sofa | 16783 | 14162 | 13248 |
| chair | 4587 | 1038 | 1040 |
| door | 6358 | 0 | 0 |

![Test view c00_0000, seed 0: the image, the ground truth, and the three models. Black is void in the ground truth and no class in a prediction.](figures/upstream_eval.png)

**Teach back.** Say why the step-1-only score does not measure the refinement.
Expected answer: step 3 also trains 15000 more iterations. The Unified-Lift baseline trains the same iterations without refinement. On the render protocol (mean of three seeds), the extra iterations add 0.007 mIoU (0.645 to 0.652). The refinement adds 0.020 more (0.652 to 0.672).

**Gap check.** The paper reports the gain on the thing classes (Table 2: 0.644 to 0.698). Here the mean thing mIoU of three seeds changes little (0.695 to 0.703).
The gain over the baseline is +0.030, +0.033, -0.002 for the seeds 0, 1 and 2. In seed 2, `picture` falls from 0.844 to 0.536.
The gain that repeats in all seeds is on `window`, a stuff class, and on `sofa`. Window IoU, baseline to VLSplat: 0.767 to 0.972, 0.682 to 0.977, 0.447 to 0.745. `desk` falls a little in all seeds.
Step 3 refines the target nodes only ([L566-L585][cap]). In seed 0 the final graph has one more window group from `_attach_orphan_groups`. That is a possible cause of the window gain.
On the point protocol (mean of three seeds), the 15000 extra iterations without refinement lower the mIoU (0.453 to 0.435). The refinement takes back 0.009 (0.444). Step 1 only stays the best.
In seed 0, step 3 makes the thing predictions smaller (cabinet 19783 to 17955 points, desk 8193 to 6752). It also removes correct points: the IoU of both classes falls.
One class can change much between seeds: the render IoU of `chair` is 0.067, 0.438, 0.406.
On the render protocol no model predicts `door` (IoU 0 in all seeds): no render graph has a door node. In the figure, the door at the right edge gets `curtain`. Only the final point graph of seed 1 has a door node (door IoU 0.009).
The models label the ceiling. The ground truth of the ceiling is void, so the score ignores these pixels.
All runs use one scene. Three seeds show the spread, but not the effect of other scenes.

## Exercises

Each exercise has its answer in a file of this lesson. Try it first, then compare.

1. **Overlap tolerance.** Run `graph.roi_box` on the toy table of `experiments.toy_table` with `u` = 0, 0.25, 0.5, 0.75 and 1.
   Find the smallest `u` that drops the far fragment. Answer: `results/results.json`, key `exercises.tolerance_sweep`.
   With `u` = 0.25 the box keeps all 25 points of the far fragment. From `u` = 0.5 on, it keeps none.
2. **Eq. 6 by hand.** Take `a` = 0.5 and a gate `q` = 0.4. Compute `β`, `a'`, `ρ` and the cosine after the step.
   Answer: `β` = 0.065, `a'` = 0.47075, `ρ` = 0.0195. Then compare with the row "q = 0.4, after 1 round" of Task 7: 0.4849.
   Say why the result is above `a'`. Hint: `‖m‖` is less than 1.
3. **Gate start value.** Run `gate.optimize_toy_gates(gate.toy_node(), warm_start=w)` for `w` = 0.1, 0.5 and 0.9.
   Answer: `exercises.gate_warm_start`. With 0.1 the legs end at 0.22 to 0.34: below `τ_g`, so Eq. 6 repels good Gaussians.
   With 0.9 the blobs end at 0.50: below `τ_g` again, by a small margin. Say why 40 Adam steps cannot undo a bad start.
4. **A floor for the scores.** Score a model that says `wall` on every pixel of the 26 test views.
   Use `metrics.render_confusion` and `metrics.render_scores` on `gt/render/`. Answer: `results/upstream_hypersim.json`, key `all_wall_baseline`.
   mIoU is 4.98 % and mAcc is 11.1 %. 9 classes occur in the test views, and the model gets one of them right.
5. **Eligibility on the real run.** Load `point_cloud.ply` and `classifier.pth` of the step-1 output.
   Count the groups with at least 100 Gaussians at cosine >= 0.9, as in `graph.eligible_groups`.
   Then count them again at 0.8. Compare the counts with the node count of `scene_graph_sam3.json`.
6. **Another open scene.** Convert a second Hypersim scene with `python -m integrations.vlsplat.hypersim --scene ai_001_001`.
   Check the camera CSV first: `camera_hfov` stops on a camera with a shifted principal point.

## API/Interface

All functions are CPU code with NumPy or PyTorch. The tests in [`tests/test_vlsplat_lesson.py`](tests/test_vlsplat_lesson.py) show each call.

| Module | Function | Input, output |
|---|---|---|
| [`splat.py`](splat.py) | `project_covariance(mu_cam, cov_world, r_cw, fx, fy)` | 3D covariances to 2D covariances, `J W Σ Wᵀ Jᵀ` |
| | `composite(alpha, values, background)` | `(N, P)` alphas, sorted front to back, to the image and the transmittance |
| | `gaussian_alpha`, `render` | 2D Gaussians to alpha maps and an image |
| [`lift.py`](lift.py) | `proto_nce(feat, seg, min_pixnum=20)` | Pixel features `(P, 16)` and local mask ids `(P,)` to the ProtoNCE loss |
| | `confidence_map(feat, seg, threshold=0.2)` | 0 or 1 per pixel |
| | `virtual_labels(seg, logits)` | The Hungarian match: local mask id to codebook row, per pixel |
| | `classification_loss`, `clustering_loss` | The two codebook losses of Task 3 |
| | `assign_groups(feat, codebook)` | Group and cosine per Gaussian (raw rows, as upstream) |
| | `train_toy_lifting(..., use_contrastive=True)` | The toy of Task 2; returns the purity history |
| [`graph.py`](graph.py) | `covariance(scale, quat)` | `R diag(s)² Rᵀ` |
| | `anisotropic_edges(mu, cov, k=4, tolerance=0.5)` | Eq. 1 on the `k` nearest centers; `(E, 2)` edges with `i < j` |
| | `components`, `mass_selection`, `roi_box` | Pieces, the 90 % pieces, the box and the kept Gaussians |
| | `eligible_groups(groups, cos, 0.9, 100)` | The groups that may become nodes |
| | `vote_class(view_labels, view_groups, group)` | The class of a node from the view votes |
| | `target_edges(boxes, 0.1, 1e-4)` | Edges between target nodes from grown boxes |
| [`gate.py`](gate.py) | `gated_opacity(opacity, gate)` | `clamp(o q, 1e-6, 1 − 1e-6)` |
| | `feature_update(feat, c, gates, ...)` | Eq. 6 with the upstream constants |
| | `optimize_toy_gates(node, iters=40, lr=5e-2, warm_start=0.5)` | The toy of Task 6; returns gates and the loss history |
| [`metrics.py`](metrics.py) | `render_confusion`, `render_scores` | The render protocol |
| | `point_scores`, `predict_points`, `roi_thing_mask` | The point protocol and the dagger variant |
| [`hypersim.py`](hypersim.py) | `python -m integrations.vlsplat.hypersim --scene S --cameras C --out DIR` | A Hypersim scene in the upstream layout |
| [`masks_gdino_sam2.py`](masks_gdino_sam2.py) | `python -m integrations.vlsplat.masks_gdino_sam2 --image-dir ...` | `sam3_masks/` and `sam3_json/` without SAM3 |
| [`pipeline.py`](pipeline.py) | `pipeline.py {masks,smoke,render,point,point_baseline} --src --data --run --py` | The upstream steps of one stage on one GPU, with time, peak GPU memory and exit code per step |
| [`crosscheck.py`](crosscheck.py) | `python -m integrations.vlsplat.crosscheck --src DIR` | Lesson against upstream, on random inputs |
| [`upstream_figures.py`](upstream_figures.py) | `python -m integrations.vlsplat.upstream_figures --scene-dir --runs` | Figures and `results/upstream_hypersim.json` |

| File | Key | Value | Effect |
|---|---|---|---|
| [`slurms/vlsplat_hypersim.sh`](../../slurms/vlsplat_hypersim.sh) | `TASKS` | `masks+smoke` (default); for example `render@1 point+point_baseline@1` | The tasks of one job: task k on GPU k mod 4, all at the same time |
| same | `REUSE_RUN` | A task folder with a finished `point` stage | The step-1 checkpoint for a `point_baseline` task without its own `point` stage |
| same | `SCENE` | `ai_048_010` | The Hypersim scene under `$IMV_DATA/vlsplat/data/hypersim/` |
| same | `# imv-gpu:` | `default` | The GPU class of `tools/submit.sh` |
| [`install.sh`](install.sh) | `SCENE`, `CAMERAS` | `ai_048_010`, `cam_00 cam_01` | The scene of the data step |
| same | `SAM2_COMMIT`, `SAM2_HF_REV`, `GDINO_REV`, `CLIP_REV` | Commits and Hugging Face revisions | Pinned inputs, each weight file with its sha256 |
| [`env_vlsplat/pyproject.toml`](env_vlsplat/pyproject.toml) | `torch` | `==2.4.1` from the cu121 index | The training environment, frozen in `uv.lock` |
| [`env_masks/pyproject.toml`](env_masks/pyproject.toml) | `torch` | `==2.10.0` from the cu128 index | The mask environment, frozen in `uv.lock` |

## Verification

### Tests

```bash
CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests -p no:cacheprovider
```

Result: `28 passed, 1 warning in 17.63s`. Each test compares the lesson code with an independent computation:

| Test group | Independent check |
|---|---|
| ProtoNCE, confidence | A loop over pixels; finite differences for the gradient |
| Hungarian match | A search over all injective maps |
| Covariance, projection | Monte Carlo samples |
| Compositing | The back-to-front "over" operator |
| Anisotropic edges, pieces | A brute-force pair test, a union-find |
| Votes, margin, edges | Hand-made views and boxes with a known answer |
| Eq. 6 | The cosine geometry: `m · c = a'` before the normalization |
| Toy gate | Legs above `τ_g`, blobs below |
| Render and point scores | scikit-learn `confusion_matrix`; a hand count |
| Hypersim camera, tone map, labels | SciPy `Rotation`; a ray through a pixel center; the NYU40 table |

### Lesson against upstream

`crosscheck.py` imports the upstream functions at run time and feeds both sides the same random inputs.
[`results/crosscheck_upstream.json`](results/crosscheck_upstream.json) holds the largest difference of each pair:

| Pair | Difference |
|---|---|
| ProtoNCE (relative), norm regularizer, clustering loss | 0, 0, 0 |
| Confidence map, virtual labels, group assignment (different pixels or Gaussians) | 0, 0, 0 |
| Anisotropic edges, target edges (symmetric difference of the edge sets) | 0, 0 (4 edges) |
| Box `bbox_tight` | 0 m |
| Gated opacity | 6.0e-08 (float32) |
| Eq. 6 feature update | 1.8e-15 |
| Render mIoU and mAcc, point mIoU, ROI-thing mIoU | 0 |
| Point predictions, ROI-thing mask (different Gaussians) | 0, 0 |

### Paper against code

| Topic | Paper | Code at the pinned commit |
|---|---|---|
| Edges of the graph | Eq. 3 excludes "neighboring foreground nodes" | The edges are "written for inspection only" ([`graph_io.py` L1-L7][graphio-doc]); inter-node candidates exclude the groups of all nodes ([L603-L608][excluded]) |
| Repulsion | Eq. 6 repels low-gate candidates from the prototype | A cosine below 0.05 moves up to 0.05 ([L307-L367][eq6]; Task 7) |
| Gate and opacity | The gate controls the opacity contribution | Only during the CLIP test; the copied-back opacity is the unchanged one ([L433-L436][copyback]) |
| Removal of isolated pieces | "After discarding spatially isolated components" | All Gaussians inside the box of the 90 % pieces stay ([L535-L631][roi]) |
| Group of a Gaussian | `k̂_i`, a codebook assignment | `argmax f · C_k` with raw rows ([L657-L663][classids]) |
| `picture` | A stuff class (Section 4) | A thing in the point evaluation ([L52][things]) |
| Unlabeled points | Not stated | Ground truth 0 stays in the point evaluation and counts as false positives ([L406-L446][semmetrics]) |
| CLIP model | "the CLIP ViT-L model" (Section 4) | `ViT-L-14` with `openai` weights ([config L77][cfg-refine]); open_clip 3.3.0 warns of a QuickGELU mismatch for this pair |
| Number of refined nodes | All target nodes (Section C) | At most 5 per class, the largest first ([L566-L585][cap]) |
| Python | README: Python 3.8 | Our environment uses Python 3.10 with torch 2.4.1; see the header of `env_vlsplat/pyproject.toml` |

### Claims of the paper and what this lesson can check

| Claim | Source | Check here |
|---|---|---|
| Render level, ScanNet++ thing: mIoU 69.81 against 64.42 for "Unified-Lift + Ours" | Table 2 | Not the same data. Task 11 makes the same comparison on one Hypersim scene. Mean of three seeds: thing mIoU 0.703 against 0.695, mIoU 0.672 against 0.652 |
| Point level, ScanNet v2: mIoU 40.49, 61.89 with ROI-thing (†) | Table 3 | Not the same data. The point runs of Task 11 give 0.444, and 0.498 with ROI-thing (mean of three seeds) |
| The anisotropic test finds better boxes than a Euclidean test (Table 4: 43.88 against 42.70 mIoU) | Table 4 | Task 4 shows the mechanism on a toy table |
| Intra and inter refinement both help (Table 5) | Table 5 | Reference: a check needs ablation runs |
| Masks: 1.8 s per image; lifting: 3 min per 1000 iterations on one RTX 3090 | Table 6 | One H200 here: 2.0 s per image for the masks (Task 10). Step 1 takes 58 s per 1000 iterations (Task 11) |

### Limits of the lesson

- One scene and three seeds per protocol. The paper uses 10 and 7 scenes. A difference of a few points on one scene says little.
- The masks come from Grounding DINO and SAM2, not SAM3. The masks change every later number.
- Hypersim is synthetic. Its labels come from the 3D models, so a few classes (ceiling, curtain, monitor) are void or absent here.
- The toy CLIP is an "ink" embedding. It shows the mechanics of Eq. 5, not the semantics of CLIP.

## Scope and requirements

| Part | Reason | Effect | Open substitute here |
|---|---|---|---|
| SAM3 (`run_masks.sh`) | Hugging Face gates the weights `facebook/sam3`. Access needs an approved request | Step 0 without SAM3 | Grounding DINO tiny + SAM2.1 Hiera-L, Task 10 |
| VLM node review and descriptions (variant `sam3_vlm`) | It calls `google/gemini-3-flash-preview` through OpenRouter, with `OPENROUTER_API_KEY` ([`label_and_describe_nodes.py` L897][vlm]): a paid API with a key | Classes from votes only; the prompt is the class name | Variant `sam3` ([`init_scene_graph.py` L190-L198][variant]) |
| ScanNet++ (render protocol of the paper) | Access needs signed terms of use | No paper numbers to reproduce | Hypersim `ai_048_010` |
| ScanNet v2 (point protocol of the paper) | Access needs a signed terms-of-use form | Same | The same Hypersim scene, voxel points as ground truth |
| Replica | Its license, "Replica Dataset Research Terms", is an agreement that takes effect on access | Same | Same |
| Panoptic quality PRQ(T), PRQ(S) | The instance ground truth of the point protocol uses ScanNet files | No PRQ numbers | `--no-panoptic` |

### Problems in the runs

| Problem | Cause | Effect here |
|---|---|---|
| Smoke run, 600 + 600 iterations: step 2 finds 0 nodes | A node needs a group with at least 100 Gaussians at cosine >= 0.9 ([L1362-L1377][eligible]). After 600 iterations no group meets this rule | The smoke run checks the plumbing only. The full runs train 15000 iterations and find 74 and 62 nodes |
| Smoke run: step 3 stops with `ValueError: max() arg is an empty sequence` | `_attach_orphan_groups` takes `max()` over the owners of all nodes ([`finalize_scene_graph.py` L280-L290][finalize]). A graph with no nodes gives an empty list | An upstream edge case. With nodes, step 3 runs |
| Smoke run: the evaluations stop with `No labeled scene-graph nodes mapped to target classes` | `eval_ckpt_semantic_vs_gt.py` L131-L134 refuses a graph without nodes | Same |
| open_clip 3.3.0 warns `QuickGELU mismatch between final model config (quick_gelu=False) and pretrained tag 'openai' (quick_gelu=True).` | The upstream wrapper loads `ViT-L-14` with the `openai` weights. These weights come from a model with QuickGELU | The text and image encoders run with GELU. The upstream code does the same; the lesson keeps it |
| An unpinned `pip install open_clip_torch` takes version 4.x | open_clip_torch 4.x needs torch >= 2.6, so pip upgrades torch past the 2.4.1 of the README | `env_vlsplat/uv.lock` pins open-clip-torch 3.3.0 with torch 2.4.1 |
| pixi 0.63 cannot read `toolenv.pixi.lock` | The lock file has format 7 | Use pixi 0.83 or newer |
| The norm term does not keep the feature norm near 1 | The term is the mean of (norm - 1) squared ([L174][lift-funcs]). Its weight is `1e-6` ([L420][loss]). Its value climbs from 0.08 at iteration 100 to 1183 at iteration 15000 in the render run of seed 0 | The root of 1183 is 34.4, so a typical rendered feature has a norm near 35. The codebook logits `C f` grow with the norm |
| `sbatch --export=ALL,TASKS=a,b` gives `TASKS=a` | `--export` splits its value at commas | A task joins its stages with `+`, for example `point+point_baseline@1` |

### Licenses

| Part | License | Source of the statement | Use in this lesson |
|---|---|---|---|
| VLSplat code | No license file at the root. The README asks to "follow the original 3D Gaussian Splatting license terms, which restrict use to non-commercial research" | [`README.md` L147-L152][readme-lic]; `git ls-files` at the pinned commit; the headers of `train_vlsplat.py` (L1-L6: "Copyright (C) 2023, Gaussian-Grouping ... All rights reserved") | Submodule pointer only. No upstream file and no translated code in this folder. `crosscheck.py` and `pipeline.py` run the upstream files from the submodule copy at run time |
| `submodules/diff-gaussian-rasterization` | Gaussian-Splatting License of Inria and MPII: "non-commercially", for research and evaluation | Its `LICENSE.md`, L34-L36 | Built at install time under `$IMV_DATA`; not in git |
| `submodules/simple-knn` | "free for non-commercial, research and evaluation use" | The header of `ext.cpp`, L1-L9 | Same |
| GLM (in the rasterizer) | MIT or "The Happy Bunny License" | `third_party/glm/copying.txt` | Same |
| `clip_refine/` | Apache-2.0 (the license text with the blank template notice) | `clip_refine/LICENSE` | Runs from the submodule copy |
| Project page `vlsplat.github.io` | No code license; the page template is CC BY-SA 4.0 (Nerfies) | The page footer | Link only |
| Paper, arXiv 2611.01939 | arXiv non-exclusive distribution license 1.0 | The arXiv abstract page | Short quotes and numbers with their table; no figure |
| Hypersim images, positions and labels | CC BY-SA 3.0 | `apple/ml-hypersim` README, L7 | Downloaded at run time. `figures/hypersim_masks.png` and `figures/upstream_eval.png` show Hypersim images and keep CC BY-SA 3.0 |
| Hypersim metadata CSV files | Part of `apple/ml-hypersim` | Read at commit `3463c5c` at run time | Not copied |
| SAM2 code and `facebook/sam2.1-hiera-large` | Apache-2.0 | `facebookresearch/sam2` LICENSE; the model card | Run time only |
| `IDEA-Research/grounding-dino-tiny` | Apache-2.0 | The model card | Run time only |
| `timm/vit_large_patch14_clip_224.openai` (open_clip `ViT-L-14`, `openai`) | Apache-2.0 on the model card; the OpenAI CLIP code is MIT | The model card; `openai/CLIP` LICENSE | Run time only |
| `transformers`, `open_clip_torch`, PyTorch | Apache-2.0, MIT, BSD-3-Clause | Their repositories | Installed from the lock files |
| Lesson code and text | Apache-2.0 of this repository | `LICENSE`; `NOTICE` (the VLSplat item) | Our own work |

[up]: https://github.com/yuntaeJ/VLSplat

[paper]: https://arxiv.org/abs/2611.01939

[renderer]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/gaussian_renderer/__init__.py

[lift-funcs]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/train_vlsplat.py#L119-L274

[loss]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/train_vlsplat.py#L388-L420

[protonce]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/train_vlsplat.py#L169-L223

[confidence]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/train_vlsplat.py#L119-L167

[hungarian]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/train_vlsplat.py#L247-L261

[schedule]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/train_vlsplat.py#L70-L87

[nodes-geo]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L127-L631

[aniso]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L179-L331

[roi]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L449-L631

[classids]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L657-L663

[votes]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L965-L1125

[union]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L1248-L1290

[eligible]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/build_scene_graph_nodes.py#L1362-L1377

[variant]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/init_scene_graph.py#L190-L198

[vlm]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/label_and_describe_nodes.py#L897

[edges]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/graph_io.py#L37-L61

[graphio-doc]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/graph_io.py#L1-L7

[eq6]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/refine_scene_graph.py#L307-L367

[copyback]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/refine_scene_graph.py#L433-L436

[cap]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/refine_scene_graph.py#L566-L585

[excluded]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/refine_scene_graph.py#L603-L608

[refine-nodes]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/refine_scene_graph.py#L611-L665

[cycle]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/refine_scene_graph.py#L668-L697

[finalize]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/scene_graph_builder/finalize_scene_graph.py#L280-L290

[gate-code]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/clip_refine/gaussian_object_completion_clip.py#L204-L387

[clipwrap]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/clip_refine/gaussian_object_completion_clip.py#L114-L143

[orbit]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/clip_refine/render_synthetic.py#L221-L247

[opposite]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/clip_refine/render_synthetic.py#L249-L260

[cfg-graph]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/config/vlsplat_render_scannetpp.py#L33-L64

[cfg-refine]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/config/vlsplat_render_scannetpp.py#L67-L106

[eval2d]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/script/exp_eval_common.py#L344-L500

[eval3d]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/script/eval_3d_point_semantic.py#L170-L556

[things]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/script/eval_3d_point_semantic.py#L52

[nyu40]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/script/eval_3d_point_semantic.py#L137-L150

[semmetrics]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/script/eval_3d_point_semantic.py#L406-L446

[runmasks]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/preprocess/run_masks.sh

[merge]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/preprocess/merge_sam2_sam3.py#L47-L48

[merge-rest]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/preprocess/merge_sam2_sam3.py#L37-L60

[readme-lic]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/README.md#L147-L152

[readme-req]: https://github.com/yuntaeJ/VLSplat/blob/e70b8054f1679853b5e49ac8d3a403ce3d3540c2/README.md#L31
