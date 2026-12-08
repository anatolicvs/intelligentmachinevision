# Lesson: Camera Poses, Focal Length and Metric Depth from a Video (`integrations/vipe/`)

A robot can learn from videos of people and of other robots. But a video is flat.
A robot needs three facts for each frame. Where was the camera? How wide was its lens? How far is each pixel?
[ViPE][up], the Video Pose Engine of NVIDIA, gives these three things from an ordinary video.
This lesson builds the core of ViPE in small, in NumPy. It then runs the real ViPE on a sample video of a robot.

## Overview

### One-page summary

ViPE is a keyframe SLAM system in the style of DROID-SLAM. It adds three ideas for videos from the web:

1. The focal length is an unknown of the bundle adjustment.
2. A metric depth network pulls the map to the right size in meters.
3. A mask removes moving objects, for example a person or a car, from the bundle adjustment.

| Item | Value |
|---|---|
| Repository | [`nv-tlabs/vipe`][up], submodule `third_party/vipe` |
| Commit | `d48641590f1431963d7b5363b7acf7dcbea6ab4d` of 2026-11-24 |
| License | Apache-2.0 for the ViPE code ([`LICENSE`][license]); vendored parts have other licenses (see "Licenses") |
| Paper | [ViPE: Video Pose Engine for 3D Geometric Perception][paper], Huang, Zhou, Rabeti and others, NVIDIA, arXiv 2508.10934 |
| Input | A video; nothing else |
| Output | For each frame: camera pose, focal length and principal point, metric depth map, instance mask |
| This lesson | 7 NumPy modules, 34 tests, numbers in [`results/`](results/) |
| Lesson code | Own code from the paper. The lesson copies no upstream code |
| Upstream runs here | 10 settings on `assets/examples/DynamicRobot.mp4`, two Slurm jobs, one A100 GPU each |

```mermaid
flowchart LR
    V[Video] --> I["1 First focal length<br/>upstream: GeoCalib<br/>here: a guess 20 % too long"]
    I --> K["2 Keyframes<br/>upstream: flow motion<br/>here: 8 fixed keyframes"]
    K --> F["3 Frontend<br/>keyframes one by one<br/>focal length fixed"]
    F --> B["4 Backend<br/>all keyframes<br/>focal length free"]
    B --> D["5 Dense depth<br/>scale and offset, Eq. 6"]
    D --> O[Poses, focal length,<br/>metric depth]
    M["Mask of moving objects"] --> F
    M --> B
    P["Metric depth prior"] --> F
    P --> B
```

### Quick reference

| Stage | Upstream code at the pinned commit | Code of this lesson | What the small version leaves out |
|---|---|---|---|
| Camera model | [`processors.py` L60-L64][geocalib-focal], Eq. 5 of the paper | [`camera.py`](camera.py) | Lens distortion in the bundle adjustment |
| Test video | Any video | [`scene.py`](scene.py): a room, 8 keyframes, a known answer | Real images; the flow network |
| Bundle adjustment | [`buffer.py`][buffer], [`terms.py` L98-L327][terms], [`solver.py` L116-L202][solver] | [`ba.py`](ba.py) | GPU kernels, the flow network, 1024 keyframes |
| Frontend and backend | [`system.py` L262-L297][system], [`backend.py` L45-L63][backend] | `ba.run` in [`ba.py`](ba.py) | Keyframe selection, pose infill |
| Sparse tracks | [`sparse_tracks/__init__.py` L67-L134][sparse-up] | [`sparse.py`](sparse.py) | cuVSLAM |
| Dense depth | [`alignment.py` L19-L68][align], [`processors.py` L360-L385][momentum] | [`depth_align.py`](depth_align.py) | The video depth network |
| Error measures | Section 4 of the paper | [`metrics.py`](metrics.py) | LightGlue points |
| Use for a robot | Not in ViPE | [`lift.py`](lift.py) | A hand tracker |
| Real runs | [`run.py`][runpy] | [`upstream_run.py`](upstream_run.py), [`upstream_summary.py`](upstream_summary.py) | Nothing: the real ViPE runs |

### Source rule

Each fact about ViPE has a link to a file at the pinned commit. Or it names a section of the paper.
Each number of this lesson comes from a file in [`results/`](results/), from a test, or from a named Slurm job.
A longer private note, `vipe.md` in the private digests folder, holds the full digest.

### What ran and what did not

| Part | Result | Evidence |
|---|---|---|
| Lesson, all modules | Ran on a CPU, 93 s with 12 worker processes | [`results/results.json`](results/results.json), 34 tests |
| Upstream alignment function | Ran as an oracle on a CPU; agrees with the lesson | `test_code_form_matches_upstream_alignment` |
| Upstream splat function | Ran as an oracle on a CPU | `test_upstream_splat_weights` |
| Real ViPE, 9 settings | Ran: Slurm 26173653, one A100-PCIE-40GB, 379 s | [`results/upstream_vipe.json`](results/upstream_vipe.json) |
| Real ViPE, robot mask with dense depth | Ran: Slurm 26173690, one A100-SXM4-40GB, 137.5 s | [`results/upstream_vipe.json`](results/upstream_vipe.json) |
| Default dense depth (UniDepth-L, Depth Anything V2 Base) | Did not run: weights under a non-commercial license | Section "What did not run" |
| Sparse tracks of cuVSLAM | Did not run: the package `vslam` is missing | Section "What did not run" |
| Benchmarks of the paper | Did not run | Section "What did not run" |

## Core Architecture

### Data flow

| Boundary | Data | Shape | Unit and frame |
|---|---|---|---|
| Video to SLAM | Color frames | `(N, H, W, 3)`; the sample has 121 frames of 1920 x 1088 | 24 frames each second |
| Inside SLAM | Frames resized to about 384 x 512, a multiple of 8 ([`system.py` L49-L61][resize]) | `(N, h, w, 3)` | Pixels |
| Flow and disparity grid | One value for each 8 x 8 block | `(K, h/8, w/8)` for K keyframes | Disparity = 1 / depth, in 1/m |
| Lesson grid | 20 x 15 pixels of a 160 x 120 image | `uv (300, 2)`, `disp (8, 300)` | Pixels; 1/m |
| Lesson edges | All pairs with 1 to 3 frames between them | `edges (36, 2)`, `target (36, 300, 2)` | Pixels |
| Output pose | `pose/NAME.npz`, key `data` ([`io.py` L146-L164][io-pose]) | `(N, 4, 4)` | Camera to world, OpenCV: x right, y down, z forward |
| Output intrinsics | `intrinsics/NAME.npz` | `(N, 4)`: fx, fy, cx, cy | Pixels of the original video |
| Output depth | `depth/NAME.zip`, one float16 EXR for each frame | `(N, H, W)` | Meters along the camera axis |

### Terms

| Term | Meaning |
|---|---|
| Pose | Rotation and position of the camera. Here: world to camera, `X_c = R X_w + t` |
| Intrinsics | Focal length `f` and principal point `(c_x, c_y)` in pixels |
| Field of view | The angle that the image covers; it follows from `f` and the image size |
| Disparity | 1 / depth. Near points have a large disparity |
| Keyframe | A frame that the bundle adjustment keeps. ViPE takes a new one when the flow is large enough |
| Flow | Where a pixel of one frame moves to in another frame |
| Bundle adjustment (BA) | One least-squares problem over all poses, all disparities and the focal length |
| Depth prior | The output of a metric depth network: a guess of the depth of each pixel, in meters |
| Mask | A map that marks the pixels of moving objects. The BA gives them weight 0 |
| Shuttle test | Run the video forward and backward. Compare the two camera paths. No ground truth needed |

### How ViPE serves robot learning

| Use | How | Where in this repository |
|---|---|---|
| Hand paths from human videos | Pixel track + depth + camera pose gives a 3D path (Task 9) | [`integrations/video_to_data/README.md`](../video_to_data/README.md): its 4D hand stage uses ViPE |
| Graph SLAM | The BA of ViPE is a pose graph with depth and focal length | [`mobile_robotics/lecture16_graph_slam/README.md`](../../mobile_robotics/lecture16_graph_slam/README.md), [`interactive_math/robotics/11_pose_graph.py`](../../interactive_math/robotics/11_pose_graph.py) |
| Alignment of two paths | ATE and the shuttle test use the best rigid fit | [`interactive_math/robotics/12_icp_procrustes.py`](../../interactive_math/robotics/12_icp_procrustes.py) |
| Least squares | Gauss-Newton with damping solves the BA | [`interactive_math/foundations/07_least_squares.py`](../../interactive_math/foundations/07_least_squares.py) |
| Training data for world models | NVIDIA annotated about 96 M frames with ViPE (paper, abstract and Section 5) | The paper |
| Long videos | MetricTrail, in the same submodule, streams a metric map with a local BA | [`perception/metrictrail_lab.py`](../../perception/metrictrail_lab.py) |

## Prerequisites

| Item | Value |
|---|---|
| Environment of the lesson | `pora` of this repository: NumPy, SciPy, matplotlib, pytest; torch for the two oracle tests |
| Hardware for the lesson | A CPU. All experiments need 93 s with 12 worker processes (`seconds_total` in `results/results.json`) |
| Submodule | `git submodule update --init third_party/vipe`, only for the two oracle tests and the real runs |
| Upstream environment | uv for Python 3.12, pixi for the CUDA 12.8 compiler, outside the repository. [`slurms/vipe_upstream.sh`](../../slurms/vipe_upstream.sh) holds the commands |
| Build tools | [`toolenv.pixi.toml`](toolenv.pixi.toml): the packages of the upstream `envs/cu128.yml`, from conda-forge |
| GPU for upstream | Compute capability 8.0, 8.9 or 9.0: the build targets of the CUDA extension. A V100 (7.0) does not work with this build |

## Quickstart

Run each command in the root folder of the repository.

1. Run the tests.

   ```bash
   PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe
   ```

   Expected: `34 passed`.

2. Run the short tour on one CPU core.

   ```bash
   PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.demo
   ```

3. Run all experiments. The command writes `results/results.json`.

   ```bash
   PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.experiments --workers 12
   ```

4. Make the figures from the results files.

   ```bash
   PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.plots
   ```

5. Run the real ViPE. This step needs the upstream environment and a GPU.

   ```bash
   tools/submit.sh slurms/vipe_upstream.sh
   ```

## Tasks

### Task 1: the pinhole camera

A camera maps a 3D point to a pixel. The focal length says how strongly. A long focal length makes a narrow image.

The pinhole model divides by depth. So a far object looks small, and the image alone does not show its size.

```math
u = \textcolor{#3078db}{f}\,\frac{x}{\textcolor{#3078db}{z}} + \textcolor{#7d6cc4}{c_x}, \qquad v = \textcolor{#3078db}{f}\,\frac{y}{\textcolor{#3078db}{z}} + \textcolor{#7d6cc4}{c_y}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{f} &\quad \textcolor{#3078db}{\textbf{focal length}\text{: pixels for each unit of slope}}
\\ \textcolor{#3078db}{z} &\quad \textcolor{#3078db}{\textbf{depth}\text{: distance along the camera axis}}
\\ \textcolor{#7d6cc4}{c_x} &\quad \textcolor{#7d6cc4}{\textbf{principal point, x}\text{: ViPE uses W / 2}}
\\ \textcolor{#7d6cc4}{c_y} &\quad \textcolor{#7d6cc4}{\textbf{principal point, y}\text{: ViPE uses H / 2}}
\end{aligned}
```

A tool such as GeoCalib gives a field of view. ViPE turns it into a focal length ([`processors.py` L60-L64][geocalib-focal]).

```math
\textcolor{#3078db}{f} = \frac{\textcolor{#7d6cc4}{H}}{2\tan(\textcolor{#3078db}{\theta}/2)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{f} &\quad \textcolor{#3078db}{\textbf{focal length}\text{: the same for x and y}}
\\ \textcolor{#7d6cc4}{H} &\quad \textcolor{#7d6cc4}{\textbf{image height}\text{: in pixels}}
\\ \textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{vertical field of view}\text{: the angle of the image}}
\end{aligned}
```

**Analogy.** A zoom lens and a step toward the object both make the object larger in the image.
One photo cannot tell the two apart. A moving camera can.

**Do.** Read `project`, `unproject` and `fov_to_focal` in [`camera.py`](camera.py). Then run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k "pinhole or focal_from"
```

**Observe.** The numbers are in `results/results.json`, key `camera`.

| Quantity | Value |
|---|---|
| Lesson camera | 160 x 120 pixels, focal length 140 px |
| Vertical field of view | 46.40° |
| Horizontal field of view | 59.49° |
| Focal length for a vertical field of view of 60° at 1088 pixels | 942.24 px |
| Largest error of project after unproject | 1.4e-14 px |

**Teach back.** Say why one image does not give the focal length and the depth together.
Expected answer: `f / z` enters the projection as one ratio. Twice the focal length and twice the depth give the same pixel.

**Gap check.** A usual belief: "ViPE estimates fx and fy separately." It does not: one focal step moves both ([`retractor.py` L53-L64][retractor]).
In the real runs, fx and fy differ by less than 0.6 px out of about 1500 px (`results/upstream_vipe.json`).
The difference comes after the BA: ViPE scales the intrinsics back to the original image size ([`system.py` L319-L324][rescale]).

### Task 2: wide lenses, the unified camera model

Many videos come from wide lenses. A pinhole cannot show a ray at 90° or more. ViPE also supports the unified camera model (paper, Eq. 5).

```math
q(\textcolor{#3078db}{\theta}) = \frac{\tan \textcolor{#3078db}{\theta}}{1 + \textcolor{#7d6cc4}{\alpha}\sqrt{\tan^2 \textcolor{#3078db}{\theta} + 1}}, \qquad r = \textcolor{#3078db}{f}\,q(\textcolor{#3078db}{\theta})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\theta} &\quad \textcolor{#3078db}{\textbf{ray angle}\text{: angle to the camera axis}}
\\ \textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{lens shape}\text{: 0 gives the pinhole}}
\\ \textcolor{#3078db}{f} &\quad \textcolor{#3078db}{\textbf{focal length}\text{: scales the image radius r}}
\end{aligned}
```

**Analogy.** A fisheye lens squeezes the edge of the image, like a map of the whole Earth squeezes the poles.

**Do.** Read `project_unified` and `project_unified_direct` in [`camera.py`](camera.py). The two use different formulas for the same model. Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k unified
```

**Observe.** Key `camera` in `results/results.json`. With α = 0.5, a ray moves toward the center by these amounts:

| Ray angle | 15° | 30° | 45° |
|---|---|---|---|
| Shift against the pinhole | 12.8 px | 29.6 px | 58.0 px |

With α = 0 the two models agree to 2.8e-14 px.

**Teach back.** Say what α = 1 means. Expected answer: the image radius stays finite even for a ray at 90°.

**Gap check.** The lesson uses only the pinhole in its bundle adjustment. The sample video of the real runs also uses the pinhole: `DynamicRobot_camera.txt` says `PINHOLE`.

### Task 3: flow from depth and motion, and the Sampson error

The bundle adjustment compares two things. The flow network says where a pixel went. The poses, the depth and the focal length predict where it went (paper, Eq. 2).

```math
\hat{u}_{ij} = \Pi_{\textcolor{#3078db}{f}}\!\left(\textcolor{#3078db}{T_j T_i^{-1}}\,\Pi^{-1}_{\textcolor{#3078db}{f}}(u, \textcolor{#3078db}{d_i}[u])\right), \qquad \textcolor{#bd601c}{r_{ij}}[u] = \hat{u}_{ij} - \textcolor{#168874}{u^{\mathrm{flow}}_{ij}}[u]
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{f} &\quad \textcolor{#3078db}{\textbf{focal length}\text{: inside project and unproject}}
\\ \textcolor{#3078db}{T_j T_i^{-1}} &\quad \textcolor{#3078db}{\textbf{relative pose}\text{: camera i to camera j}}
\\ \textcolor{#3078db}{d_i} &\quad \textcolor{#3078db}{\textbf{disparity}\text{: 1 / depth in keyframe i}}
\\ \textcolor{#bd601c}{r_{ij}} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: prediction minus measured flow}}
\\ \textcolor{#168874}{u^{\mathrm{flow}}_{ij}} &\quad \textcolor{#168874}{\textbf{flow target}\text{: output of the flow network}}
\end{aligned}
```

The paper also measures how well two frames agree without depth: the Sampson error (Eq. 7).
It is the distance of a pixel to the line on which its match must lie.

```math
\textcolor{#bd601c}{e_S} = \frac{\left| y^\top \textcolor{#7d6cc4}{F} x \right|}{\sqrt{(\textcolor{#7d6cc4}{F} x)_1^2 + (\textcolor{#7d6cc4}{F} x)_2^2 + (\textcolor{#7d6cc4}{F}^\top y)_1^2 + (\textcolor{#7d6cc4}{F}^\top y)_2^2}}, \qquad \textcolor{#7d6cc4}{F} = \textcolor{#3078db}{K}^{-\top} [t]_\times R\, \textcolor{#3078db}{K}^{-1}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e_S} &\quad \textcolor{#bd601c}{\textbf{Sampson error}\text{: pixels off the epipolar line}}
\\ \textcolor{#7d6cc4}{F} &\quad \textcolor{#7d6cc4}{\textbf{fundamental matrix}\text{: geometry of two views}}
\\ \textcolor{#3078db}{K} &\quad \textcolor{#3078db}{\textbf{camera matrix}\text{: holds the focal length}}
\end{aligned}
```

**Analogy.** Two people look at the same lamp from two windows. Each can draw a line on the other's window where the lamp must appear.

**Do.** Read `induced_flow` in [`camera.py`](camera.py) and `sampson` in [`metrics.py`](metrics.py). Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k "induced or sampson"
```

**Observe.** Key `sampson` in `results/results.json`, all edges of the lesson scene ([figure](figures/lift_and_sampson.png), right):

| Focal length / true focal length | 0.8 | 0.9 | 1.0 | 1.1 | 1.2 |
|---|---|---|---|---|---|
| Mean Sampson error, noise-free flow [px] | 0.288 | 0.129 | 0.000 | 0.106 | 0.194 |
| Mean Sampson error, flow noise 0.3 px [px] | 0.343 | 0.217 | 0.169 | 0.202 | 0.263 |

**Teach back.** Say why a wrong focal length raises the Sampson error. Expected answer: `F` holds `K`. A wrong `K` bends each epipolar line away from the true match.

**Gap check.** With flow noise, the minimum stays at the true focal length, but the curve gets flat. A small error in focal length hides in the noise.

### Task 4: the bundle adjustment

The bundle adjustment finds the poses, the disparities and the focal length that best explain all flow at once.
The lesson energy has two of the three terms of Eq. 1 of the paper. They are the dense flow term and the depth prior.

```math
E = \sum_{(i,j)} \sum_{u} \textcolor{#c05192}{w_{ij}[u]}\,\left\lVert \textcolor{#bd601c}{r_{ij}[u]} \right\rVert^2 + \textcolor{#c05192}{\alpha_d} \sum_{i} \sum_{u} \left(\textcolor{#3078db}{d_i[u]} - \textcolor{#168874}{d^{\mathrm{prior}}_i[u]}\right)^2
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_{ij}[u]} &\quad \textcolor{#c05192}{\textbf{flow weight}\text{: confidence; 0 removes the pixel}}
\\ \textcolor{#bd601c}{r_{ij}[u]} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: from Task 3}}
\\ \textcolor{#c05192}{\alpha_d} &\quad \textcolor{#c05192}{\textbf{prior weight}\text{: the paper calls it alpha}}
\\ \textcolor{#3078db}{d_i[u]} &\quad \textcolor{#3078db}{\textbf{disparity}\text{: unknown of the BA}}
\\ \textcolor{#168874}{d^{\mathrm{prior}}_i[u]} &\quad \textcolor{#168874}{\textbf{depth prior}\text{: disparity of the depth network}}
\end{aligned}
```

Each residual holds one disparity only. So the disparity block of the Hessian is diagonal.
The Schur complement removes it, and a small system for the cameras remains ([`solver.py` L116-L202][solver]).

```math
\left(H_{cc} - H_{cd}\,\textcolor{#7d6cc4}{H_{dd}^{-1}}\,H_{dc}\right)\textcolor{#3078db}{\Delta c} = -\textcolor{#bd601c}{g_c} + H_{cd}\,\textcolor{#7d6cc4}{H_{dd}^{-1}}\,\textcolor{#bd601c}{g_d}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{H_{dd}^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{disparity block}\text{: diagonal, so cheap to invert}}
\\ \textcolor{#3078db}{\Delta c} &\quad \textcolor{#3078db}{\textbf{camera step}\text{: 6 numbers per pose, plus f}}
\\ \textcolor{#bd601c}{g_c, g_d} &\quad \textcolor{#bd601c}{\textbf{gradients}\text{: of the energy E}}
\end{aligned}
```

A new keyframe needs a first pose. The frontend repeats half of the last step ([`frontend.py` L69-L74][frontend]).

```math
\textcolor{#3078db}{T_{k+1}} = \exp\!\left(\textcolor{#7d6cc4}{\tfrac{1}{2}} \log\!\left(\textcolor{#3078db}{T_k} \textcolor{#3078db}{T_{k-1}}^{-1}\right)\right) \textcolor{#3078db}{T_k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{T_{k+1}} &\quad \textcolor{#3078db}{\textbf{first guess}\text{: pose of the new keyframe}}
\\ \textcolor{#7d6cc4}{\tfrac{1}{2}} &\quad \textcolor{#7d6cc4}{\textbf{step factor}\text{: half of the last motion}}
\\ \textcolor{#3078db}{T_k, T_{k-1}} &\quad \textcolor{#3078db}{\textbf{last two poses}\text{: world to camera}}
\end{aligned}
```

ViPE has a third term, sparse tracks of cuVSLAM (Eq. 3). It spreads each track onto the four nearest grid pixels with bilinear weights.

```math
\textcolor{#168874}{\bar{u}[p]} = \frac{\sum_k \textcolor{#c05192}{\omega_k(p)}\,\textcolor{#168874}{u_k}}{\sum_k \textcolor{#c05192}{\omega_k(p)}}, \qquad \textcolor{#c05192}{\omega_k(p)} = \left(1 - \lvert x_k - p_x \rvert\right)\left(1 - \lvert y_k - p_y \rvert\right)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\bar{u}[p]} &\quad \textcolor{#168874}{\textbf{splatted target}\text{: flow at grid pixel p}}
\\ \textcolor{#c05192}{\omega_k(p)} &\quad \textcolor{#c05192}{\textbf{bilinear weight}\text{: between 0 and 1}}
\\ \textcolor{#168874}{u_k} &\quad \textcolor{#168874}{\textbf{track}\text{: flow of sparse point k}}
\end{aligned}
```

**Analogy.** Rubber bands hold many photos of one room on a board. The bands pull each photo until all photos agree.
The focal length is the zoom of the copier, the same for all photos.

**Do.** Read `residuals`, `normal_equations`, `schur_solve` and `run` in [`ba.py`](ba.py), and `splat` in [`sparse.py`](sparse.py). Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k "jacobians or schur or constant_velocity or recovers or splat_weights"
```

**Observe.** Key `ba` in `results/results.json`, 3 random scenes, first focal length 168 px, true 140 px ([figure](figures/ba_variants.png)):

| Quantity | Mean | Smallest | Largest |
|---|---|---|---|
| Focal length error | 0.39 % | -0.49 % | 1.26 % |
| Position error after the fit (ATE) | 0.92 cm | 0.35 cm | 1.51 cm |
| Rotation error | 0.055° | 0.031° | 0.069° |
| Scale of the map against the truth | 1.006 | 0.984 | 1.029 |
| Time on one CPU core | 8.35 s | 7.83 s | 8.84 s |

The figure shows the focal length of seed 0. It stays at 168 px in the frontend. It drops to 141.8 px in the backend.

**Teach back.** Say why the frontend keeps the focal length fixed. Expected answer: a few keyframes with little motion do not show the focal length. A free focal length would drift.

**Gap check.** A usual belief: "ViPE uses sparse tracks by default." The default config sets `sparse_tracks: name: dummy`, which turns them off ([`sparse_tracks/__init__.py` L145-L155][sparse-default]).
The upstream splat rule is `x0 = floor(u + 0.5)`, `wx = u - x0` ([`depth.py` L134-L143][splat-up]).
For a fractional part of 0.5 or more, it gives weights outside [0, 1].
At u = 2.7 the weights are 1.3 and -0.3. The test `test_upstream_splat_weights` runs the upstream function.

### Task 5: which motion shows the focal length

A camera that only moves forward or sideways does not show its focal length.
A zoom and a change of depth look alike. A turn of the camera breaks the tie. A turn moves each pixel by an amount that depends on `f`, not on depth.

**Analogy.** Turn your head while you look at a fence. Near and far posts move by the same angle. So the angle tells you the width of your view.

**Do.** Read `exp_yaw` in [`experiments.py`](experiments.py). It changes the total turn of the camera over the 8 keyframes.

**Observe.** Key `yaw` in `results/results.json`, mean of 3 scenes ([figure](figures/focal_vs_rotation.png)):

| Total turn | 0° | 5.7° | 11.5° | 17.2° | 28.6° |
|---|---|---|---|---|---|
| Focal length error, with depth prior | 21.8 % | 1.81 % | 1.05 % | 0.72 % | 0.24 % |
| Focal length error, without depth prior | 22.4 % | 2.22 % | 1.31 % | 0.93 % | 0.32 % |

Without a turn, the focal length stays near its first guess, 20 % too long.

**Teach back.** Say why a dash camera on a straight road gives a poor focal length. Expected answer: the camera only moves forward, so no turn shows `f`.

**Gap check.** The paper unlocks the intrinsics at 8, 16 and 64 keyframes (Section 3.1). The code uses 16, 64 and 256 ([`default.yaml`][slam-cfg]). A short clip with fewer than 16 keyframes gets its focal length only in the final backend.

### Task 6: meters from a depth network

Flow alone gives the shape of the scene, but not its size. A room and a doll house give the same flow.
ViPE adds a metric depth network as a prior. The prior pulls the disparities to values in meters.

A metric network uses the focal length to turn size in the image into distance. A wrong focal length gives a wrong depth.

```math
\textcolor{#168874}{D^{\mathrm{prior}}}(\textcolor{#3078db}{f'}) = \frac{\textcolor{#3078db}{f'}}{\textcolor{#3078db}{f}}\,\textcolor{#168874}{D^{\mathrm{prior}}}(\textcolor{#3078db}{f})
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{D^{\mathrm{prior}}} &\quad \textcolor{#168874}{\textbf{prior depth}\text{: in meters}}
\\ \textcolor{#3078db}{f'} &\quad \textcolor{#3078db}{\textbf{new focal length}\text{: after the backend step}}
\\ \textcolor{#3078db}{f} &\quad \textcolor{#3078db}{\textbf{old focal length}\text{: the first guess}}
\end{aligned}
```

So ViPE scales the prior after each change of the focal length ([`buffer.py` L267-L304][update-prior]). The lesson does the same in `ba.run`.

**Analogy.** A tape measure with the wrong scale gives each length too long by the same factor. Fix the scale, and all lengths come right.

**Do.** Read `Scene.prior_disp` in [`scene.py`](scene.py) and the line after the first half of the backend in `ba.run`. Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k "prior"
```

**Observe.** Key `ba` in `results/results.json`, mean of 3 scenes:

| Variant | Focal length error | ATE | Scale of the map |
|---|---|---|---|
| ViPE design | 0.39 % | 0.92 cm | 1.006 |
| Prior not scaled after the focal change | 0.39 % | 10.11 cm | 0.842 |
| Focal length fixed at the first guess | 20.0 % | 8.86 cm | 1.193 |
| No depth prior | 0.71 % | 52.92 cm | 74.87 |
| First guess 20 % too short | -3.37 % | 2.30 cm | 0.960 |

Without the prior, the map has the right shape but an arbitrary size. After a fit with free scale (Sim(3)), the path error is 0.17 cm.

**Teach back.** Say why "no prior update" finds the right focal length but the wrong scale. Expected answer: the flow fixes `f`. The prior still holds depths from the old `f`, 20 % too long, and it pulls the map to that size.

**Gap check.** The paper weights the prior for each pixel with an uncertainty `m[u]` (Eq. 4). The code uses one weight, `dense_disp_alpha` = 0.001, for all pixels ([`buffer.py` L518-L720][buffer]).

### Task 7: a moving object, and the mask

The bundle adjustment assumes a still world. A person who walks with the camera breaks this.
The pixels of the person do not move in the image. So the BA concludes that the camera does not move either.

ViPE finds moving objects with GroundingDINO and SAM and follows them with a tracker. It gives their pixels weight 0 ([`factor_graph.py` L307][mask-weight]).

```math
\textcolor{#c05192}{w_{ij}[u]} \leftarrow \textcolor{#c05192}{w_{ij}[u]}\cdot \textcolor{#168874}{m_i[u]}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{w_{ij}[u]} &\quad \textcolor{#c05192}{\textbf{flow weight}\text{: as in Task 4}}
\\ \textcolor{#168874}{m_i[u]} &\quad \textcolor{#168874}{\textbf{static mask}\text{: 0 on a moving object}}
\end{aligned}
```

**Analogy.** On a train, the next train starts to move. For a moment you feel that your own train moves. Look at the platform, not at the other train.

**Do.** Read `make_scene` in [`scene.py`](scene.py): with `object_fraction` > 0 it adds a box that moves with the camera. Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k "mask"
```

**Observe.** Key `dynamic` in `results/results.json`, mean of 3 scenes ([figure](figures/dynamic_object.png)):

| Share of pixels on the box | 0 % | 10.6 % | 21.3 % | 32.4 % | 37.6 % |
|---|---|---|---|---|---|
| Rotation error, no mask | 0.055° | 2.55° | 3.79° | 4.86° | 5.18° |
| Rotation error, Huber kernel 1.5 px | 0.055° | 2.55° | 3.73° | 4.81° | 5.37° |
| Rotation error, mask | 0.055° | 0.063° | 0.059° | 0.064° | 0.061° |
| Focal length error, no mask | 0.39 % | -20.9 % | -27.9 % | -31.8 % | -27.5 % |
| Focal length error, mask | 0.39 % | 0.43 % | 0.39 % | 0.30 % | 0.36 % |

**Teach back.** Say why the Huber kernel does not help here. Expected answer: a robust kernel removes rare large errors. The box gives many pixels that agree with each other, so they do not look like outliers.

**Gap check.** The paper says XMem follows the masks (Section 3.2.4). The code uses AOT from Segment-and-Track-Anything.
The default phrases are person, animal, vehicle, ball, balloon, gun, pet, car and bus ([`default.yaml`][pipe-cfg]). "Robot" is not in the list. Task 10 shows the result.

### Task 8: dense depth, scale, offset and momentum

The BA gives depth only for keyframes and on a coarse grid. A video depth network gives a sharp depth for each frame, but without a unit.
ViPE fits a scale and an offset in inverse depth for each frame. Then a momentum smooths the pair over time (paper, Eq. 6).

```math
(\textcolor{#3078db}{a_i}, \textcolor{#3078db}{b_i}) = \arg\min_{a, b} \sum_u \textcolor{#c05192}{M[u]}\left(a\,\textcolor{#168874}{r_i[u]} + b - \frac{1}{\textcolor{#168874}{D_i[u]}}\right)^2, \qquad \bar{a}_i = \textcolor{#c05192}{m}\,\bar{a}_{i-1} + (1 - \textcolor{#c05192}{m})\,\textcolor{#3078db}{a_i}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{a_i, b_i} &\quad \textcolor{#3078db}{\textbf{scale and offset}\text{: of frame i}}
\\ \textcolor{#c05192}{M[u]} &\quad \textcolor{#c05192}{\textbf{fit mask}\text{: static pixels with valid depth}}
\\ \textcolor{#168874}{r_i[u]} &\quad \textcolor{#168874}{\textbf{relative inverse depth}\text{: video depth network}}
\\ \textcolor{#168874}{D_i[u]} &\quad \textcolor{#168874}{\textbf{metric depth}\text{: from the BA and the prior}}
\\ \textcolor{#c05192}{m} &\quad \textcolor{#c05192}{\textbf{momentum}\text{: 0.99 in the code}}
\end{aligned}
```

After a step in the true scale, the smoothed scale covers the fraction `1 - m^k` of the step after `k` frames.
With m = 0.99, it needs 100 frames to cover 63 %.

**Analogy.** A heavy ship does not follow each wave. It also turns slowly when you turn the wheel.

**Do.** Read `fit_affine_inv` and `smooth` in [`depth_align.py`](depth_align.py). Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k "affine or momentum or median or upstream_alignment"
```

**Observe.** Key `depth_align` in `results/results.json` ([figure](figures/depth_alignment.png)):

| Case | Median depth error on static pixels |
|---|---|
| Moving box in the target, mask removes it from the fit (form of Eq. 6) | 0.59 % |
| Moving box in the target, mask sets only the 10 % and 90 % bounds (form of the code) | 16.2 % |
| Moving box in the target, no mask | 17.1 % |
| 5 % outliers 5 times too far, with the 10 % and 90 % bounds | 0.51 % |
| 5 % outliers 5 times too far, without the bounds | 4.07 % |

| Momentum | 0 | 0.9 | 0.99 |
|---|---|---|---|
| Frames to cover 63 % of a step in scale | 1 | 10 | 107 |
| Jitter of the scale before the step (std) | 0.030 | 0.0035 | 0.0016 |

The formula gives 100 frames for m = 0.99, 4.17 s at 24 frames each second. The measured 107 frames include the fit noise.

**Teach back.** Say why ViPE uses a momentum at all. Expected answer: without it, the scale jumps from frame to frame, and the depth video flickers.

**Gap check.** In the upstream function ([`alignment.py` L44-L55][align-mask]), the quantile line replaces the mask of the caller.
So the static mask only sets the bounds. Masked pixels inside the bounds still enter the fit.
The test `test_code_form_matches_upstream_alignment` runs the upstream function and gets the result of the code form.
The 16.2 % above is a worst case: the lesson puts the box twice too far in the target. In ViPE, the target comes from Prior Depth Anything, which also fills the masked area.

### Task 9: from pixels to a 3D hand path

A robot needs a hand path in one fixed frame, in meters. A tracker gives pixels. ViPE gives the camera pose, the focal length and the depth.
The three together lift each pixel to a point in the world.

```math
\textcolor{#3078db}{X_w} = R^\top\!\left(\textcolor{#168874}{z}\,\textcolor{#3078db}{K}^{-1}\begin{bmatrix} \textcolor{#168874}{u} \\ 1 \end{bmatrix} - t\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{X_w} &\quad \textcolor{#3078db}{\textbf{world point}\text{: hand position in meters}}
\\ \textcolor{#168874}{z} &\quad \textcolor{#168874}{\textbf{depth}\text{: metric depth at the pixel}}
\\ \textcolor{#3078db}{K} &\quad \textcolor{#3078db}{\textbf{camera matrix}\text{: holds f and the center}}
\\ \textcolor{#168874}{u} &\quad \textcolor{#168874}{\textbf{pixel}\text{: tracker output for the hand}}
\end{aligned}
```

Here `(R, t)` is the world-to-camera pose of the frame.

**Analogy.** A voice on the phone says "the lamp is 2 m in front of me, a bit left". You also need to know where the caller stands and where the caller looks.

**Do.** Read [`lift.py`](lift.py). Run:

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe -k lift
```

**Observe.** Key `lift` in `results/results.json` ([figure](figures/lift_and_sampson.png), left).
The hand reaches 1.00 m. The camera moves 1.64 m. The depth has 2 % noise.

| Lift | Mean error | Error at the end | Path length / true length |
|---|---|---|---|
| Poses and metric depth of the lesson BA | 2.69 cm | 4.89 cm | 1.041 |
| No poses: points stay in the frame of each camera | 114.6 cm | 233.2 cm | 1.593 |
| Poses without the depth prior | 220.1 cm | 250.2 cm | 0.014 |

**Teach back.** Say why the path without poses is wrong although each point is right in its own camera. Expected answer: each point uses a different frame. The camera motion enters the hand path.

**Gap check.** [`integrations/video_to_data/`](../video_to_data/README.md) lifts hands the same way. Its 4D hand stage takes the camera from ViPE.

### Task 10: the real ViPE on a robot video

The sample `assets/examples/DynamicRobot.mp4` shows a humanoid robot that carries a box. The camera follows the robot.
It has 121 frames of 1920 x 1088 at 24 frames each second. There is no ground truth.
So this task uses the shuttle test of the paper. Run the video forward and reversed, then compare the two paths.

```math
\textcolor{#bd601c}{\text{S-ATE}} = \min_{R,\,t}\sqrt{\frac{1}{N}\sum_{k=1}^{N}\left\lVert \frac{\textcolor{#3078db}{p_k}}{\textcolor{#7d6cc4}{L}} - \left(R\,\frac{\textcolor{#3078db}{q_k}}{\textcolor{#7d6cc4}{L'}} + t\right)\right\rVert^2}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\text{S-ATE}} &\quad \textcolor{#bd601c}{\textbf{shuttle error}\text{: forward against reversed run}}
\\ \textcolor{#3078db}{p_k} &\quad \textcolor{#3078db}{\textbf{forward path}\text{: camera position of frame k}}
\\ \textcolor{#7d6cc4}{L, L'} &\quad \textcolor{#7d6cc4}{\textbf{path lengths}\text{: both paths scaled to 1}}
\\ \textcolor{#3078db}{q_k} &\quad \textcolor{#3078db}{\textbf{reversed path}\text{: put back in frame order}}
\end{aligned}
```

The best rotation `R` and shift `t` come from the method of Umeyama, in `umeyama` of [`metrics.py`](metrics.py).

**Analogy.** Walk a path, then walk it back. If your two maps of the path disagree, at least one map is wrong.

**Do.** Read [`upstream_run.py`](upstream_run.py) for the 10 settings. Look at the video: the camera follows the robot to the right, and the robot gets smaller. Then submit:

```bash
tools/submit.sh slurms/vipe_upstream.sh
```

**Observe.** Key `runs` and `comparisons` in [`results/upstream_vipe.json`](results/upstream_vipe.json), Slurm 26173653 and 26173690 ([figure](figures/upstream_paths.png)):

| Setting | Focal length | Vertical field of view | Path length | Largest turn from frame 0 | Direction from first to last camera (camera 0: x right, z forward) |
|---|---|---|---|---|---|
| `fixedK`: GeoCalib only | 1482.5 px | 40.30° | 5.40 m | 59.2° | (-0.97, -0.09, -0.21) |
| `base`: default phrases | 1721.8 px | 35.07° | 6.34 m | 58.7° | (-0.98, -0.09, -0.18) |
| `nomask`: no masks | 1722.9 px | 35.05° | 6.27 m | 58.6° | (-0.98, -0.09, -0.18) |
| `robotmask`: phrases + robot, box | 1523.9 px | 39.29° | 4.16 m | 17.6° | (0.50, -0.15, -0.85) |
| `noprior`: no depth prior | 1697.8 px | 35.53° | 0.53 | 58.5° | (-0.98, -0.09, -0.20) |
| `base_rev`: reversed video | 1507.5 px | 39.69° | 3.95 m | 17.5° | (-0.71, 0.04, 0.70) |
| `robotmask_rev`: reversed video | 1518.6 px | 39.42° | 4.14 m | 17.4° | (-0.71, 0.04, 0.70) |

| Shuttle test | S-ATE (paths of length 1) | S-Focal |
|---|---|---|
| Default phrases | 0.047 | 4.62° |
| No masks | 0.048 | 4.87° |
| Phrases + robot, box | 0.0012 | 0.13° |

| Masks of the dense runs | Phrases found | Mean share of the image | First 10 frames | Last 10 frames |
|---|---|---|---|---|
| `dense`: default phrases | background, sky | 0 % (sky not counted) | 0 % | 0 % |
| `dense_robotmask`: + robot, box | background, box, bus, robot, sky | 18.8 % | 28.8 % | 7.6 % |

What the numbers say:

- The default phrases find no object in this video. `base` and `nomask` give the same path.
- With the robot masked, the forward and the reversed run agree: S-ATE 40 times smaller, S-Focal 36 times smaller.
- The reversed run without a mask agrees with the masked runs. It starts where the robot covers 7.6 % of the image, not 28.8 %.
- Without the mask, ViPE moves the focal length 16 % away from GeoCalib. With the mask, it moves it 2.8 %.
- Without the depth prior, the path has a length of 0.53 in arbitrary units. The Sim(3) fit to `base` gives a scale of 11.7.

The real system shows the effects of Task 6 and Task 7.
A moving object that follows the camera bends the poses and the focal length. A mask repairs it.
Without the prior, the scale is arbitrary.

**Teach back.** Say how the shuttle test found the failure without ground truth. Expected answer: a correct method gives one path for both directions. The unmasked forward run disagrees with its reversed run.

**Gap check.** The shuttle test measures consistency, not accuracy. Two runs can agree and both be wrong.
The masked runs also agree with the direction in the video: right and back, while the robot gets smaller. That is an observation, not a measurement.

## API/Interface

| Module | Function | Purpose |
|---|---|---|
| [`camera.py`](camera.py) | `project`, `unproject`, `fov_to_focal`, `project_unified`, `induced_flow`, `so3_exp` | Camera models and rigid motion |
| [`scene.py`](scene.py) | `Config`, `make_scene`, `Scene.prior_disp` | A synthetic video with a known answer |
| [`ba.py`](ba.py) | `residuals`, `normal_equations`, `schur_solve`, `solve`, `constant_velocity`, `run` | The bundle adjustment and the ViPE-like driver |
| [`sparse.py`](sparse.py) | `splat` | Sparse tracks onto the grid |
| [`depth_align.py`](depth_align.py) | `fit_affine_inv`, `apply_affine_inv`, `smooth`, `frames_to_follow`, `median_scale` | Eq. 6 and the momentum |
| [`metrics.py`](metrics.py) | `umeyama`, `ate`, `shuttle_ate`, `sampson`, `fundamental`, `focal_error_deg`, `pose_errors` | Error measures of the paper |
| [`lift.py`](lift.py) | `lift_camera`, `lift_world`, `observe`, `hand_path` | Pixels to a 3D path |
| [`experiments.py`](experiments.py) | `main` | All numbers of `results/results.json` |
| [`plots.py`](plots.py) | `main` | All figures, from the results files |
| [`demo.py`](demo.py) | `main` | A short tour |
| [`upstream_run.py`](upstream_run.py) | `prefetch`, `main` | The real ViPE in 10 settings |
| [`upstream_summary.py`](upstream_summary.py) | `main` | The outputs of the real runs as `results/upstream_vipe.json` |

## Verification

| Check | Command | Result |
|---|---|---|
| Tests | `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe` | 34 passed |
| Experiments | `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.experiments --workers 12` | `results/results.json`, 93 s |
| Real ViPE, first 9 settings | `tools/submit.sh slurms/vipe_upstream.sh` | Slurm 26173653, one A100-PCIE-40GB, 379 s, all settings exit 0 |
| Real ViPE, one more setting | The same script with `SETTINGS=dense_robotmask` and `EARLIER_RUNS` | Slurm 26173690, one A100-SXM4-40GB, 137.5 s, exit 0 |
| Build of the upstream environment | `uv sync --frozen --python 3.12` in the pixi tool environment | Exit 0; it builds the CUDA extension |

### Paper against code

| Topic | The paper says | The code does | Measured here |
|---|---|---|---|
| First focal length | GeoCalib on 4 frames, sampled over the video (Section 3.1) | 3 frames at 0 s, 1 s and 2 s ([`processors.py` L48-L52][geocalib-frames]) | GeoCalib gave 1482.5 px for the sample |
| Intrinsics unlock | At 8, 16 and 64 keyframes and at the end | At 16, 64 and 256 keyframes and at the end ([`default.yaml`][slam-cfg]) | The sample has 12 keyframes: only the final backend moves the focal length |
| Depth prior weight | `m[u]` for each pixel (Eq. 4) | One weight, 0.001, for all pixels ([`buffer.py`][buffer]) | Lesson: one weight |
| Metric depth model | Metric3Dv2 in all experiments (footnote 3) | UniDepth-L in `default`, MoGe-2 in `pose_only` | MoGe-2 here |
| Mask tracker | XMem | AOT from Segment-and-Track-Anything | Not compared |
| Sparse tracks | Part of the energy (Eq. 1, Eq. 3) | Off by default ([`sparse_tracks/__init__.py` L145-L155][sparse-default]) | Not run |
| Mask in the depth fit | Static pixels (Section 3.3) | Mask sets only the quantile bounds ([`alignment.py` L44-L55][align-mask]) | Lesson: 0.59 % against 16.2 % in a worst case |
| Splat weights | Bilinear | Weights outside [0, 1] for half of the positions ([`depth.py` L134-L143][splat-up]) | u = 2.7: 1.3 and -0.3 |
| `ba_residual` in `NAME_info.pkl` | Not given | Always 0.0: a default value that no code sets ([`interface.py` L196][interface]) | 0.0 in all 10 runs |

### Claims of the paper

The lesson checks none of these numbers. They need the benchmarks and the default depth models.

| Claim | Where in the paper |
|---|---|
| 3 to 5 frames each second at 640 x 480 on one RTX 5090 | Footnote 2 |
| TUM: ATE 3.6 cm and 1.5 cm; focal error 1.8° and 0.6° | Table 1 |
| KITTI: ATE 9.2 m | Table 2 |
| Depth: RelAbs 0.21 on Sintel, 0.16 on ETH3D | Table 3 |
| Ablation on OpenDV: S-ATE 1.39 for the dense term alone, 1.05 for all terms with the mask (x 1e-2) | Table 4 |
| Data sets: Dynpose-100K++ with 99,501 videos; Wild-SDG-1M with about 78 M frames; Web360 with about 2,000 videos | Section 5 |

### Limits of the lesson

- The lesson has no flow network. Its flow is the true flow plus Gaussian noise.
- The lesson BA uses 8 keyframes and 300 grid pixels. ViPE uses up to 1024 keyframes and a grid at 1/8 of the image.
- The moving box of the lesson moves exactly with the camera. Real objects move in many ways.
- The lesson has a pinhole camera only. It does not estimate lens distortion.
- The real runs use one video without ground truth. The shuttle test shows consistency only.

## What did not run

| Part | Reason | Exact error or source |
|---|---|---|
| Default dense depth of ViPE: UniDepth-L and Prior Depth Anything with Depth Anything V2 Base | Depth Anything V2 Base has CC BY-NC 4.0. The UniDepth code has CC BY-NC 4.0, and its model card names no license. The lesson did not download them | The settings `dense` and `dense_robotmask` use MoGe-2 (MIT) and the small Prior Depth Anything models (Apache-2.0) instead. `run.json` of each setting says so |
| Sparse tracks of cuVSLAM | The package `vslam` is not a dependency of ViPE; `pyproject.toml` names it only for mypy | `ModuleNotFoundError: No module named 'vslam'` (upstream environment, login node, no Slurm job) |
| MetricTrail (ViPE-Long) | Its DINO-DPVO weights have a planned release under the NVIDIA One-Way Noncommercial License ([`README.md` L88-L98][metrictrail]) | Not attempted |
| The benchmarks of the paper | The data sets and the GPU hours | Not attempted |
| The other sample videos | The task asked for one short video | Not attempted |

### Licenses

| Part | License |
|---|---|
| ViPE code | Apache-2.0 ([`LICENSE`][license]) |
| Vendored, BSD and MIT | DROID-SLAM, lietorch: BSD-3-Clause. Metric3Dv2: BSD-2-Clause. nanoflann, PyTorch Scatter and others: BSD or MIT |
| Vendored, Apache-2.0 | Depth Anything V2, Video Depth Anything, Prior Depth Anything, GeoCalib, Grounding DINO, Segment Anything, DINOv2, Depth Anything 3 |
| Vendored, restrictive | UniDepth: CC BY-NC 4.0. UniK3D: CC BY-NC-SA 4.0. Segment and Track Anything: AGPL-3.0. DINOv3: DINOv3 License |
| Source of the vendored licenses | [`THIRD_PARTY_LICENSES.md`][tpl] |
| Weights that ran here, MIT | MoGe-2 ViT-L |
| Weights that ran here, Apache-2.0 | Video Depth Anything Small, Prior Depth Anything (small files), Depth Anything V2 Small, Grounding DINO, BERT base, SAM ViT-B, GeoCalib |
| Weights that ran here, BSD-3-Clause | DeAOT, DROID-SLAM |
| This lesson | Own code from the paper, no upstream code. Two tests load upstream functions from the submodule at run time |

[up]: https://github.com/nv-tlabs/vipe

[paper]: https://arxiv.org/abs/2508.10934

[license]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/LICENSE

[tpl]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/THIRD_PARTY_LICENSES.md

[metrictrail]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/README.md?plain=1#L88-L98

[runpy]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/run.py

[geocalib-frames]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/pipeline/processors.py#L48-L52

[geocalib-focal]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/pipeline/processors.py#L60-L64

[momentum]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/pipeline/processors.py#L360-L385

[align]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/priors/depth/alignment.py#L19-L68

[align-mask]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/priors/depth/alignment.py#L44-L55

[resize]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/system.py#L49-L61

[system]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/system.py#L262-L297

[rescale]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/system.py#L319-L324

[backend]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/backend.py#L45-L63

[frontend]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/frontend.py#L69-L74

[mask-weight]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/factor_graph.py#L307

[buffer]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/buffer.py#L518-L720

[update-prior]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/buffer.py#L267-L304

[terms]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/ba/terms.py#L98-L327

[solver]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/ba/solver.py#L116-L202

[retractor]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/maths/retractor.py#L53-L64

[interface]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/interface.py#L196

[sparse-up]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/sparse_tracks/__init__.py#L67-L134

[sparse-default]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/sparse_tracks/__init__.py#L145-L155

[splat-up]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/utils/depth.py#L134-L143

[io-pose]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/utils/io.py#L146-L164

[slam-cfg]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/configs/slam/default.yaml

[pipe-cfg]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/configs/pipeline/default.yaml
