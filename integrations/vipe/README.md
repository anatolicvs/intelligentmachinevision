# Lesson: Camera Poses, Focal Length and Metric Depth from a Video (`integrations/vipe/`)

A robot can learn from videos of people and of other robots. But a video is flat.
A robot needs three facts for each frame. Where was the camera? How wide was its lens? How far is each pixel?
[ViPE][up], the Video Pose Engine of NVIDIA, gives these three things from an ordinary video.
This lesson builds the core of ViPE in small, in NumPy. It then runs the real ViPE on a sample video of a robot.
Last, it runs ViPE on 160 MuJoCo drone videos and compares each output with the exact ground truth.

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
| This lesson | 7 NumPy modules, 10 modules for the drone test in [`drone/`](drone/), 56 tests, numbers in [`results/`](results/) |
| Lesson code | Own code from the paper. The lesson copies no upstream code |
| Upstream runs here | 10 settings on `assets/examples/DynamicRobot.mp4`, two Slurm jobs, one A100 GPU each. 480 runs on 160 drone videos with ground truth, Slurm 26188281, 4 H200 GPUs (Task 11) |

<p align="center">
  <img src="assets/flow_int-vipe-stages.png" alt="A video goes through the stages. 1 First focal length: upstream GeoCalib, here a guess 20 % too long. 2 Keyframes: upstream flow motion, here 8 fixed keyframes. 3 Frontend: keyframes one by one, focal length fixed. 4 Backend: all keyframes, focal length free. 5 Dense depth: scale and offset, Eq. 6. The output is the poses, the focal length and the metric depth. The mask of moving objects and the metric depth prior go into the frontend and the backend." width="920">
</p>

*Read the middle row from left to right. The mask from above and the depth prior from below go into both the frontend and the backend; the output sits under the last stage.*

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
| Ground-truth test | Not in ViPE | [`drone/`](drone/): MuJoCo drone videos, [`drone/run_vipe.py`](drone/run_vipe.py), [`drone/gt_metrics.py`](drone/gt_metrics.py) | Real camera effects: blur, rolling shutter, distortion |

### Source rule

Each fact about ViPE has a link to a file at the pinned commit. Or it names a section of the paper.
Each number of this lesson comes from a file in [`results/`](results/), from a test, or from a named Slurm job.

### What runs where

| Part | Result | Evidence |
|---|---|---|
| Lesson, all modules | Ran on a CPU, 93 s with 12 worker processes | [`results/results.json`](results/results.json), 34 tests |
| Upstream alignment function | Ran as an oracle on a CPU; agrees with the lesson | `test_code_form_matches_upstream_alignment` |
| Upstream splat function | Ran as an oracle on a CPU | `test_upstream_splat_weights` |
| Real ViPE, 9 settings | Ran: Slurm 26173653, one A100-PCIE-40GB, 379 s | [`results/upstream_vipe.json`](results/upstream_vipe.json) |
| Real ViPE, robot mask with dense depth | Ran: Slurm 26173690, one A100-SXM4-40GB, 137.5 s | [`results/upstream_vipe.json`](results/upstream_vipe.json) |
| Drone videos with ground truth, 160 | Rendered on a CPU in 89.8 s; PPO policy passed all gates in 32 of 48 tries | `flights.json` of the render stage, Task 11 |
| Real ViPE on the drone videos, 3 settings | Ran: Slurm 26188281, 4 H200 NVL, 480 runs in 1525 s, all exit 0 | [`results/drone_vipe.json`](results/drone_vipe.json) |
| Lesson BA and corner tracks on the drone videos | Ran on a CPU, 574 s with 12 worker processes | [`results/drone_vipe.json`](results/drone_vipe.json), keys `lesson_ba`, `tracks` |
| Default dense depth (UniDepth-L, Depth Anything V2 Base) | Replaced by permissive models: weights under a non-commercial license | Section "Scope and requirements" |
| Sparse tracks of cuVSLAM | Needs the package `vslam` | Section "Scope and requirements" |
| Benchmarks of the paper | Reference | Section "Scope and requirements" |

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

   Expected: `56 passed`.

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
   sbatch slurms/vipe_upstream.sh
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
sbatch slurms/vipe_upstream.sh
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

### Task 11: ground truth from a simulator, ViPE on drone video

Task 10 had no ground truth. A simulator has it for every frame: the focal length, the camera pose and the depth of each pixel.
This task flies the Skydio X2 of the drone course in MuJoCo and records its front camera.
Then the real ViPE runs on each video, and each output meets its true value.

<p align="center">
  <img src="assets/flow_int-vipe-drone-task.png" alt="Flights of the PPO policy and 4 scripted motions, 16 seeds each, are rendered in MuJoCo in a plain and a textured scene. The render gives video.mp4 at 640 x 480 and gt.npz with the pose, K and the depth. The real ViPE runs on the videos in the settings dense, fixedK and gtK on a GPU; its errors in focal length, ATE, RPE, scale and depth come from a comparison with gt.npz. gt.npz also feeds the lesson bundle adjustment (true flow plus noise), and the video and gt.npz feed the feature tracks (Shi-Tomasi and Lucas-Kanade)." width="820">
</p>

*Read from left to right: the render gives a video and its ground truth; the video goes to the real ViPE and down to the feature tracks, and the ground truth feeds the tracks, the errors of ViPE and the lesson BA.*

The first card is the bridge between two camera conventions. MuJoCo and OpenGL look along -z with y up. OpenCV and ViPE look along +z with y down.
The two frames differ by a turn of 180° about the x axis ([`conventions.py`](drone/conventions.py)).

```math
T^{\mathrm{cv}}_{wc} = \begin{bmatrix} \textcolor{#3078db}{R^{\mathrm{mj}}_{wc}}\,\textcolor{#7d6cc4}{\mathrm{diag}(1,-1,-1)} & \textcolor{#3078db}{p} \\ 0 & 1 \end{bmatrix}, \qquad \textcolor{#168874}{f} = \frac{H/2}{\tan(\textcolor{#7d6cc4}{\mathrm{fovy}}/2)}, \qquad c_x = \frac{W - 1}{2}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{R^{\mathrm{mj}}_{wc}} &\quad \textcolor{#3078db}{\textbf{MuJoCo camera axes}\text{: columns of cam\_xmat}}
\\ \textcolor{#7d6cc4}{\mathrm{diag}(1,-1,-1)} &\quad \textcolor{#7d6cc4}{\textbf{axis change}\text{: y and z change sign}}
\\ \textcolor{#3078db}{p} &\quad \textcolor{#3078db}{\textbf{camera centre}\text{: cam\_xpos, metres}}
\\ \textcolor{#168874}{f} &\quad \textcolor{#168874}{\textbf{true focal length}\text{: pixels}}
\\ \textcolor{#7d6cc4}{\mathrm{fovy}} &\quad \textcolor{#7d6cc4}{\textbf{vertical field of view}\text{: 90 degrees on the X2}}
\end{aligned}
```

| Item | MuJoCo camera | OpenCV and ViPE |
|---|---|---|
| Viewing direction | -z | +z |
| Image up | +y | -y |
| Image right | +x | +x |
| Pose that the code reads or writes | `data.cam_xpos`, `data.cam_xmat` (columns: camera axes in the world) | `pose/NAME.npz`: camera to world, 4 x 4 |
| Principal point | image centre: (W/2, H/2) with pixel edges at integers | (W - 1)/2 with pixel centres at integers; ViPE writes W/2 |
| Depth of the depth render | distance along the viewing axis (test `test_depth_render_is_planar_depth_along_the_axis`) | the same: ViPE depth is along the camera axis |

The second card holds the error measures ([`gt_metrics.py`](drone/gt_metrics.py)). I fixed the protocol before I read the first ViPE output. One measure came later (`rot_err_fit_deg`, below).

```math
\text{ATE} = \min_{\textcolor{#7d6cc4}{s},R,t}\sqrt{\frac{1}{N}\sum_{k}\left\lVert \textcolor{#168874}{p^{*}_k} - \left(\textcolor{#7d6cc4}{s}\,R\,\textcolor{#3078db}{p_k} + t\right)\right\rVert^2}, \qquad \text{AbsRel} = \frac{1}{|\Omega|}\sum_{u \in \Omega} \frac{\left|\textcolor{#3078db}{d[u]} - \textcolor{#168874}{d^{*}[u]}\right|}{\textcolor{#168874}{d^{*}[u]}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{s} &\quad \textcolor{#7d6cc4}{\textbf{scale of the fit}\text{: Sim(3); s = 1 for SE(3)}}
\\ \textcolor{#168874}{p^{*}_k} &\quad \textcolor{#168874}{\textbf{true camera centre}\text{: MuJoCo, frame k}}
\\ \textcolor{#3078db}{p_k} &\quad \textcolor{#3078db}{\textbf{ViPE camera centre}\text{: frame k}}
\\ \textcolor{#3078db}{d[u]} &\quad \textcolor{#3078db}{\textbf{ViPE depth}\text{: metres, no scale fit}}
\\ \textcolor{#168874}{d^{*}[u]} &\quad \textcolor{#168874}{\textbf{true depth}\text{: 0.1 m to 20 m only}}
\end{aligned}
```

The scale ratio 1/s says how large the ViPE path is against the true path. A turn on the spot has no path, so it has no scale ratio.

The flights and the two scenes ([`flights.py`](drone/flights.py), [`scenes.py`](drone/scenes.py)):

| Motion | What the X2 does | Frames | What it tests |
|---|---|---|---|
| `ppo` | The PPO policy of the drone lesson flies a random track with random mass, motors and wind. Only flights that pass all gates count | 50 each second, until the finish | A real racing flight: turns and moves together |
| `yaw` | A turn of 80° about the optical centre, no move | 120 at 25 each second | Task 5: a turn shows the focal length |
| `forward` | 2.5 m along the camera axis, no turn | 120 at 25 each second | A move along the axis hides the focal length |
| `sideways` | 2.0 m to the image right, no turn | 120 at 25 each second | A move across the axis hides it too |
| `hover` | A drift of 2 cm and 0.5° | 120 at 25 each second | Almost no motion |

| Scene | Floor | Walls | Why |
|---|---|---|---|
| `plain` | Checker floor with a mirror reflection of 0.2, as the drone lessons render it | None: a sky | The look of the drone lessons |
| `textured` | Random noise texture, no reflection | Four walls with random noise texture | Many trackable corners in every direction |

Each seed draws a new start point and heading. The two scenes use the same flights, so each scene comparison uses pairs.
The scene change also removes the mirror reflection. So a difference between the scenes has two causes, not one.

**Analogy.** A driving test on a closed track with a GPS logger. The examiner knows where the car was at each moment.

**Do.**

1. Run the tests of the conventions and the error measures.

   ```bash
   PYTHONNOUSERSITE=1 MUJOCO_GL=egl .pixi/envs/pora/bin/python -m pytest -q integrations/vipe/tests/test_vipe_drone.py
   ```

2. Render the videos with their ground truth. The command needs the drone lesson environment.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD MUJOCO_GL=egl $IMV_DATA/drone_mujoco/venv/bin/python \
     -m integrations.vipe.drone.render --out $IMV_DATA/vipe_drone/videos --seeds 16 \
     --policy $IMV_DATA/drone_mujoco/runs/26187208/AB_s0/final.pt
   ```

3. Run ViPE on all videos, then the evaluation. The job renders the videos too, if step 2 did not run.

   ```bash
   sbatch slurms/vipe_drone.sh
   ```

4. Make the figures.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $IMV_DATA/vipe/venv/bin/python -m integrations.vipe.drone.plots \
     --videos $IMV_DATA/vipe_drone/videos --runs $IMV_DATA/vipe_drone/vipe
   ```

**Observe.** Slurm job 26188281 ran all 480 ViPE runs (160 videos, 3 settings) on 4 NVIDIA H200 NVL in 1525 s. All runs exit 0.
The numbers are in [`results/drone_vipe.json`](results/drone_vipe.json); each video is in [`results/drone_vipe_videos.json`](results/drone_vipe_videos.json).
Each cell has 16 flights: the mean, then the 95 % t interval in brackets. A median follows where a few runs dominate the mean.

| Setting | What ViPE does |
|---|---|
| `dense` | The default pipeline, as in [`upstream_run.py`](upstream_run.py). GeoCalib gives the first focal length. The BA frees it. MoGe-2 gives the depth prior |
| `fixedK` | `pose_only`; the focal length stays at the GeoCalib value |
| `gtK` | `pose_only`; the focal length stays at the true 240 px. [`run_vipe.py`](drone/run_vipe.py) replaces the GeoCalib field of view with the true 90° at run time |

Focal length error in %, key `focal_err_pct` ([figure](figures/drone_focal.png)):

| Motion | Scene | GeoCalib alone (`fixedK`) | ViPE (`dense`) | Lesson BA, exact flow, start +20 % |
|---|---|---|---|---|
| PPO racing | plain | 11.7 [8.6, 14.8] | 0.25 [0.14, 0.37] | 1.2 [-1.4, 3.8]; median 0.01 |
| PPO racing | textured | 3.8 [1.7, 5.9] | 0.36 [0.26, 0.45] | 0.28 [-0.35, 0.91] |
| Yaw only | plain | 11.4 [8.4, 14.3] | 0.21 [0.14, 0.28] | 0.02 [-0.01, 0.05] |
| Yaw only | textured | -8.8 [-10.4, -7.2] | 0.03 [0.02, 0.04] | 0.01 [-0.01, 0.04] |
| Forward only | plain | 26.2 [23.8, 28.5] | -6 [-70, 58]; median -89 | 62 [-29, 154]; median 3.8 |
| Forward only | textured | -13.6 [-15.5, -11.8] | -55 [-102, -8]; median -98 | 171 [19, 323]; median 16 |
| Sideways only | plain | 24.7 [21.7, 27.7] | 274 [211, 337] | 18.9 [17.8, 20.0] |
| Sideways only | textured | -12.0 [-14.7, -9.2] | 1357 [1251, 1463] | 20.7 [19.3, 22.1] |
| Hover | plain | 31.7 [28.4, 35.0] | 17.5 [-2.5, 37.4]; median 4.7 | 0.08 [-0.53, 0.70] |
| Hover | textured | -13.4 [-15.9, -11.0] | 13.5 [-5.2, 32.2]; median 3.7 | 0.08 [-0.36, 0.51] |

What the focal lengths say:

- A turn shows the focal length, as Task 5 predicts. ViPE ends within 0.4 % on yaw and PPO flights. GeoCalib alone was 4 % to 12 % off on the same videos.
- A pure move does not show it. All 32 forward runs end more than 50 % off. 6 of them end with a focal length of 0 px or less.
- ViPE adds its focal step with no lower limit ([`retractor.py` L53-L64][retractor]). It also skips each camera with a focal length of 0 or less. So a focal length that crosses 0 stays there.
- On sideways flights the focal length runs away: +274 % and +1357 %. The lesson BA keeps its first guess there (+19 %, +21 %): the BA has no reason to move it.
- A hover wobbles by 0.5° only. The median focal error is 4.7 % and 3.7 %. But 4 plain runs and 1 textured run end more than 40 % off.

Path and scale, keys `ate_sim3_m`, `ate_se3_m`, `scale_ratio` ([figure](figures/drone_paths.png)). The PPO flights are 8.3 m to 8.6 m long; forward 2.5 m, sideways 2.0 m:

| Motion | Scene | Sim(3) ATE, `dense` | SE(3) ATE, `dense` | Scale ratio, `dense` | Scale ratio, `gtK` | Sim(3) ATE, `gtK` | Sim(3) ATE, lesson BA |
|---|---|---|---|---|---|---|---|
| PPO racing | plain | 35.0 cm [24.0, 45.9] | 117 cm [98, 135] | 1.39 [1.27, 1.51] | 1.39 [1.26, 1.51] | 39.1 cm [25.2, 52.9] | 1.15 cm [0.33, 1.96] |
| PPO racing | textured | 10.1 cm [7.8, 12.3] | 159 cm [155, 162] | 0.38 [0.37, 0.40] | 0.38 [0.37, 0.39] | 10.0 cm [7.7, 12.2] | 0.78 cm [0.47, 1.10] |
| Forward only | plain | 52.0 cm [42.8, 61.3] | median 68 cm | median 1.74 | 0.90 [0.61, 1.20] | 61.2 cm [57.4, 65.1] | median 0.52 cm |
| Forward only | textured | 26.4 cm [13.7, 39.1] | median 393 cm | median 13.6 | 0.56 [0.55, 0.57] | 0.2 cm [0.2, 0.2] | median 0.33 cm |
| Sideways only | plain | 35.0 cm [29.2, 40.9] | 52 cm [39, 64] | 1.78 [1.35, 2.22] | 0.65 [0.49, 0.80] | 41.6 cm [36.2, 46.9] | 0.16 cm [0.13, 0.19] |
| Sideways only | textured | 0.3 cm [0.2, 0.3] | 12 cm [9, 16] | 1.21 [1.15, 1.28] | 0.52 [0.50, 0.53] | 0.1 cm [0.1, 0.1] | 0.12 cm [0.10, 0.15] |
| Yaw only | plain | no path | 0.7 cm [0.5, 0.9] | no path | no path | no path | no path |
| Yaw only | textured | no path | 0.1 cm [0.1, 0.1] | no path | no path | no path | no path |
| Hover | plain | no path | 1.9 cm [0.5, 3.4] | no path | no path | no path | no path |
| Hover | textured | no path | 1.2 cm [1.1, 1.4] | no path | no path | no path | no path |

What the paths say:

- On PPO flights, ViPE gets the shape of an 8.4 m path. After a Sim(3) fit, the error is 10 cm (textured) and 35 cm (plain).
- The size in metres is wrong: 1.39 and 0.38 times the true size. With the true focal length (`gtK`) the size stays the same. So the focal length is not the cause.
- The scale comes from MoGe-2. Its dense depth is 1.32 times (plain) and 0.36 times (textured) the true depth on the same flights (next table).
- With the true focal length, the textured forward and sideways paths are within 0.2 cm. So the forward failure of `dense` comes from the focal length alone.
- The lesson BA shows the rule of Task 6 on exact flow ([figure](figures/drone_focal_scale.png)). A forward path grows with the focal error: scale 1.58 [1.07, 2.09] and 1.73 [1.07, 2.39]. A sideways path keeps scale 1.000 with a focal length 19 % and 21 % too long.
- In the plain scene, the true focal length still leaves 61 cm and 42 cm. The lesson BA, on exact flow, gets 0.52 cm and 0.16 cm there. So the plain images break the matching of ViPE, not the geometry.
- The plain scene has three possible causes. Sky fills half of each scripted frame (share 0.47 to 0.50). The floor pattern repeats. The floor mirrors the gates. This test does not separate the three.

Depth of the `dense` runs, keys `depth_abs_rel`, `depth_delta1`, `depth_abs_rel_median_scaled`, `depth_depth_scale` ([figure](figures/drone_depth.png)):

| Motion | Scene | AbsRel | δ < 1.25 | AbsRel after a median scale for each frame | Depth scale: median of d / d* |
|---|---|---|---|---|---|
| PPO racing | plain | 0.388 [0.322, 0.455] | 0.354 [0.245, 0.462] | 0.145 [0.129, 0.162] | 1.32 [1.23, 1.41] |
| PPO racing | textured | 0.634 [0.610, 0.659] | 0.007 [0.004, 0.010] | 0.164 [0.150, 0.178] | 0.36 [0.34, 0.39] |
| Yaw only | plain | median 0.433 | 0.188 [0.103, 0.272] | median 0.126 | 1.38 [1.20, 1.56] |
| Yaw only | textured | 0.587 [0.481, 0.692] | 0.041 [0.034, 0.049] | median 0.169 | 0.48 [0.46, 0.49] |
| Sideways only | plain | 11.3 [8.2, 14.5] | 0.003 [0.000, 0.006] | 0.212 [0.159, 0.264] | 13.0 [9.8, 16.3] |
| Sideways only | textured | 11.8 [10.8, 12.7] | 0.000 [0.000, 0.000] | 0.145 [0.124, 0.165] | 12.6 [11.7, 13.5] |

What the depth says:

- The shape of the depth is right to about 15 %. On PPO flights, AbsRel after a median scale is 0.145 and 0.164.
- The metric scale is not right. MoGe-2 makes the plain scene 1.32 times too deep and the textured hall 0.36 times too shallow.
- A wrong focal length moves the depth too. ViPE runs MoGe-2 again with each new focal length ([`buffer.py` L267-L304][update-prior], [`moge.py` L147-L164][moge-fov]). The sideways runs end with depth 13.0 and 12.6 times too large.
- The table leaves out the forward and hover cells. A few runs with a collapsed focal length dominate them. All cells are in `results/drone_vipe.json`.

The rotation error after the position fit, `rot_err_deg`, is 98° to 133° on the yaw, forward and sideways flights. The fit of camera centres cannot see a turn about a straight path. So this measure has no meaning there.
The added measure `rot_err_fit_deg` fits the orientations instead (test `test_position_fit_leaves_the_roll_of_a_straight_path_free`).
With it, `dense` errs 1.15° [0.42, 1.88] (plain) and 0.12° [0.10, 0.15] (textured) on PPO flights. On yaw flights it errs 0.13° and 0.02°.

Texture: the same flights in two scenes, keys `tracks` and `paired_texture_effect` ([figure](figures/drone_texture.png)). Corner tracks are Shi-Tomasi corners and pyramidal Lucas-Kanade, checked against the exact flow ([`features.py`](drone/features.py)):

| Motion | Good tracks each frame, plain | Good tracks each frame, textured | Tracks more than 3 px off, plain | Tracks more than 3 px off, textured | Change of the `dense` Sim(3) ATE, textured minus plain |
|---|---|---|---|---|---|
| PPO racing | 355 [339, 371] | 555 [540, 571] | 16.6 % [14.2, 19.0] | 2.3 % [2.1, 2.4] | -24.9 cm [-36.4, -13.4] |
| Yaw only | 425 [406, 443] | 529 [517, 540] | 0.03 % | 0.09 % | no path |
| Forward only | 452 [436, 467] | 562 [544, 581] | 0.54 % | 0.35 % | -25.6 cm [-38.7, -12.6] |
| Sideways only | 459 [431, 487] | 433 [417, 449] | 0.01 % | 0.11 % | -34.8 cm [-40.6, -28.9] |
| Hover | 418 [386, 451] | 418 [402, 434] | 0.01 % | 0.11 % | no path |

On PPO flights in the plain scene, one track in six is more than 3 px off. The 90th percentile of the track error is 14.7 px there, and 0.72 px in the textured hall.
The textured hall has no ceiling. So the sky still fills 18 % to 20 % of a scripted frame and 5 % of a PPO frame.

Runtime and GPU use, key `gpu_phases`. The runner first runs one video on each GPU and measures its peak memory. Then it fills each GPU to 70 % of its memory:

| Phase | Runs | Runs on each GPU | Wall time | Runs each minute | Mean GPU use | Mean GPU memory | Peak GPU memory |
|---|---|---|---|---|---|---|---|
| `calibrate` | 4 | 1 | 124 s | 1.94 | 1.4 % | 1.1 % | 6.4 % |
| `fill` | 476 | 8 | 1393 s | 20.5 | 91.7 % | 47.1 % | 68.2 % |

- One run spends most of its time before the GPU starts. A calibrate run took 123.9 s; ViPE processed its 120 frames in 32.6 s (key `processing_s`).
- So the GPU idles in a single run. Eight runs on each GPU give 10.6 times the throughput.
- The 120 frames in 32.6 s are 3.7 frames each second on one H200. The paper gives 3 to 5 frames each second at 640 x 480 on an RTX 5090 (footnote 2).
- The whole job processed 56,232 frames in 1521 s: 37 frames each second on 4 GPUs.
- Over the whole job, the mean use of each GPU was 81.6 % to 85.4 %. The peak memory was 64 % to 68 % (`nvidia_smi.csv`, 152 samples for each GPU).

The flights: the PPO policy passed all gates in 32 of 48 tries. 15 tries ended in a contact, 1 missed a gate (`flights.json` of the render stage).
The test uses only the 32 good flights. Rendering the 160 videos took 89.8 s on CPU cores.

What you learn here, as interview questions with the measured answer:

| Question | Answer from this task |
|---|---|
| Why does a turn give the focal length and a forward move not? | Yaw flights: 0.21 % and 0.03 % error. Forward flights: all 32 runs more than 50 % off, 6 with a focal length of 0 or less |
| A SLAM path has the right shape. Is it right in metres? | Not here: PPO Sim(3) ATE 10 cm, but SE(3) ATE 159 cm. The path is 0.38 times the true size |
| Where does the metric scale of a monocular SLAM come from? | From the depth network. With the MoGe-2 prior, the dense depth is 0.36 times the true depth, and the path 0.38 times |
| How do you tell a focal-length failure from a matching failure? | Run again with the true focal length. Textured forward: 26.4 cm to 0.2 cm, so the focal length. Plain forward: 52 cm to 61 cm, so the matching |
| What does a wrong focal length do to a depth network that takes the intrinsics? | It moves the depth: sideways runs with +274 % and +1357 % focal error give depth 13.0 and 12.6 times too large |
| Why can a rotation error after ATE alignment lie? | A position fit leaves the turn about a straight path free: 98° to 133° there. A fit of the orientations gives 0.02° to 0.23° on yaw and sideways flights |
| Why does texture matter for visual odometry? | PPO, plain against textured: 355 against 555 good tracks, 16.6 % against 2.3 % bad tracks, Sim(3) ATE 25 cm worse |
| How do you fill 4 GPUs with a job that waits for its start? | Measure the peak memory of one run. Then start 8 runs on each GPU: 1.94 to 20.5 runs each minute, 91.7 % GPU use |
| What changes between the MuJoCo and the OpenCV camera? | A turn of 180° about x: `diag(1, -1, -1)`. The principal point moves by half a pixel. Depth is along the axis in both. Tests in [`test_vipe_drone.py`](tests/test_vipe_drone.py) |

The notebook [`interactive_math/robotics/22_focal_from_motion.py`](../../interactive_math/robotics/22_focal_from_motion.py) lets you drag the turn, the move and the focal guess.
It derives why a move fits every focal length, and why a forward path then grows with the focal guess.

**Teach back.** A drone flies straight forward for 10 m. ViPE starts from a focal length 20 % too long. Say what happens to the focal length, to the depth and to the path.
Expected answer: a move along the axis does not fix the focal length, so it drifts. Here it collapsed in most forward runs (median -89 % and -98 %).
MoGe-2 then gets a wrong field of view, so the depth and the size of the path are wrong too.
With the true focal length, the textured forward paths are within 0.2 cm.

**Gap check.** The test uses rendered images: no motion blur, no rolling shutter, no lens distortion, no auto exposure. A real drone camera has all four.
The numbers hold for this ViPE setup (MoGe-2, small Prior Depth Anything), not for the default models of ViPE.
The plain and textured scenes differ in texture and in the mirror floor. So a scene difference has two causes.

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
| [`drone/conventions.py`](drone/conventions.py) | `c2w_opencv`, `intrinsics`, `focal_from_fovy`, `project_opencv`, `unproject_opencv`, `sky_mask` | MuJoCo camera to OpenCV camera (Task 11) |
| [`drone/scenes.py`](drone/scenes.py) | `build_render_model`, `noise_texture`, `scene_option`, `zfar_m` | The `plain` and `textured` drone scenes |
| [`drone/flights.py`](drone/flights.py) | `scripted`, `ppo`, `body_from_camera` | The five motions of the X2 |
| [`drone/render.py`](drone/render.py) | `main` | Videos with exact pose, intrinsics and depth |
| [`drone/run_vipe.py`](drone/run_vipe.py) | `main`, `patch_true_fov` | The real ViPE on all videos, several runs on each GPU |
| [`drone/gt_metrics.py`](drone/gt_metrics.py) | `trajectory_errors`, `depth_frame`, `depth_errors`, `t_interval` | The error measures of Task 11 |
| [`drone/lesson_ba.py`](drone/lesson_ba.py) | `build_scene`, `run` | The lesson BA on the true flow of a drone video |
| [`drone/features.py`](drone/features.py) | `track_stats`, `true_next` | Corner tracks against the true flow |
| [`drone/evaluate.py`](drone/evaluate.py) | `main`: `lesson`, `vipe`, `summary` | All numbers of `results/drone_vipe.json` |
| [`drone/plots.py`](drone/plots.py) | `main` | The figures `figures/drone_*.png` |

## Verification

| Check | Command | Result |
|---|---|---|
| Tests | `PYTHONNOUSERSITE=1 MUJOCO_GL=egl .pixi/envs/pora/bin/python -m pytest -q integrations/vipe` | 56 passed |
| Experiments | `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m integrations.vipe.experiments --workers 12` | `results/results.json`, 93 s |
| Real ViPE, first 9 settings | `sbatch slurms/vipe_upstream.sh` | Slurm 26173653, one A100-PCIE-40GB, 379 s, all settings exit 0 |
| Real ViPE, one more setting | The same script with `SETTINGS=dense_robotmask` and `EARLIER_RUNS` | Slurm 26173690, one A100-SXM4-40GB, 137.5 s, exit 0 |
| Build of the upstream environment | `uv sync --frozen --python 3.12` in the pixi tool environment | Exit 0; it builds the CUDA extension |
| Ground-truth test on drone videos | `sbatch slurms/vipe_drone.sh` | Slurm 26188281, 4 H200 NVL, 1525 s, 480 runs exit 0, `results/drone_vipe.json` |
| Notebook of Task 11 | `$IMV_DATA/interactive_math/venv/bin/python interactive_math/check.py --drag --wasm interactive_math/robotics/22_focal_from_motion.py` | 8 times PASS |

### Paper against code

| Topic | The paper says | The code does | Measured here |
|---|---|---|---|
| First focal length | GeoCalib on 4 frames, sampled over the video (Section 3.1) | 3 frames at 0 s, 1 s and 2 s ([`processors.py` L48-L52][geocalib-frames]) | GeoCalib gave 1482.5 px for the sample |
| Intrinsics unlock | At 8, 16 and 64 keyframes and at the end | At 16, 64 and 256 keyframes and at the end ([`default.yaml`][slam-cfg]) | The sample has 12 keyframes: only the final backend moves the focal length |
| Depth prior weight | `m[u]` for each pixel (Eq. 4) | One weight, 0.001, for all pixels ([`buffer.py`][buffer]) | Lesson: one weight |
| Metric depth model | Metric3Dv2 in all experiments (footnote 3) | UniDepth-L in `default`, MoGe-2 in `pose_only` | MoGe-2 here |
| Mask tracker | XMem | AOT from Segment-and-Track-Anything | Reference |
| Sparse tracks | Part of the energy (Eq. 1, Eq. 3) | Off by default ([`sparse_tracks/__init__.py` L145-L155][sparse-default]) | Lesson: the splat rule (Task 4) |
| Mask in the depth fit | Static pixels (Section 3.3) | Mask sets only the quantile bounds ([`alignment.py` L44-L55][align-mask]) | Lesson: 0.59 % against 16.2 % in a worst case |
| Splat weights | Bilinear | Weights outside [0, 1] for half of the positions ([`depth.py` L134-L143][splat-up]) | u = 2.7: 1.3 and -0.3 |
| `ba_residual` in `NAME_info.pkl` | Not given | Always 0.0: a default value that no code sets ([`interface.py` L196][interface]) | 0.0 in all 10 runs |
| Focal length update | Intrinsics are BA unknowns (Section 3.2.3) | The code adds each step with no lower limit. A focal length of 0 or less gets no more steps ([`retractor.py` L53-L64][retractor]) | 6 of 32 forward drone runs end at 0 px or less (Task 11) |
| Depth prior after a focal change | Not given | MoGe-2 runs again with the new field of view ([`buffer.py` L267-L304][update-prior], [`moge.py` L147-L164][moge-fov]) | Sideways drone runs: focal +274 % and +1357 %, depth 13.0 and 12.6 times too large |

### Claims of the paper

The lesson checks one of these numbers: the speed (Task 11). The others need the benchmarks and the default depth models.

| Claim | Where in the paper |
|---|---|
| 3 to 5 frames each second at 640 x 480 on one RTX 5090 | Footnote 2. Task 11: 3.7 frames each second for one run at 640 x 480 on one H200 |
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
- Task 10 uses one video without ground truth. The shuttle test shows consistency only.
- Task 11 has ground truth, but its images are renders. They have no blur, no rolling shutter, no lens distortion and no noise.

## Scope and requirements

| Part | Reason | Exact error or source |
|---|---|---|
| Default dense depth of ViPE: UniDepth-L and Prior Depth Anything with Depth Anything V2 Base | Depth Anything V2 Base has CC BY-NC 4.0. The UniDepth code has CC BY-NC 4.0, and its model card names no license | The settings `dense` and `dense_robotmask` use MoGe-2 (MIT) and the small Prior Depth Anything models (Apache-2.0) instead. `run.json` of each setting says so |
| Sparse tracks of cuVSLAM | The package `vslam` is not a dependency of ViPE; `pyproject.toml` names it only for mypy | `ModuleNotFoundError: No module named 'vslam'` (upstream environment, login node, no Slurm job) |
| MetricTrail (ViPE-Long) | Its DINO-DPVO weights have a planned release under the NVIDIA One-Way Noncommercial License | [`README.md` L88-L98][metrictrail] |
| The benchmarks of the paper | They need the data sets and many GPU hours | Paper, Tables 1 to 4 |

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
| Drone scene of Task 11 | Skydio X2 of MuJoCo Menagerie: Apache-2.0 (`third_party/mujoco_menagerie/skydio_x2/LICENSE`). The drone course of [`integrations/drone_mujoco/`](../drone_mujoco/) |
| Weights of Task 11 | The same files as Task 10; the job ran with the Hugging Face cache offline and downloaded nothing |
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

[moge-fov]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/priors/depth/moge.py#L147-L164

[interface]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/interface.py#L196

[sparse-up]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/sparse_tracks/__init__.py#L67-L134

[sparse-default]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/slam/components/sparse_tracks/__init__.py#L145-L155

[splat-up]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/utils/depth.py#L134-L143

[io-pose]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/vipe/utils/io.py#L146-L164

[slam-cfg]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/configs/slam/default.yaml

[pipe-cfg]: https://github.com/nv-tlabs/vipe/blob/d48641590f1431963d7b5363b7acf7dcbea6ab4d/configs/pipeline/default.yaml
