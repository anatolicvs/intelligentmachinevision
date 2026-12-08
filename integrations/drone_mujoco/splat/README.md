# Gaussian Splat Backgrounds for the X2 Gate Course: a Depth Composite, a Test on an Unseen Scene and the Cost for Pixel RL

A 3D Gaussian splat (3DGS) of a real scene can replace the sky and the floor of the gate course.
This lesson trains splats of two public scenes with gsplat.
It puts the MuJoCo gates into a splat scene with a per-pixel depth test.
Then it asks two questions.
Does a splat background help the gate-corner network of the perception lesson on a scene that it never saw?
What does a splat background cost in frames per second for pixel RL?

Both answers come from measured files. The test images are composites and renders, not photos (section 8.3).

| Question | Answer | Evidence |
|---|---|---|
| Does a splat background help on the unseen scene? | A little, as sky replacement. Only `splat_garden` is best or tied for best on both room test sets. On room composites (`hybrid_room`) it reaches 1.31 px mean corner error. Plain sky gives 1.42 px, random textures 2.00 px | Section 8.2; [results/perception_splat_l40s.json](results/perception_splat_l40s.json), Slurm 26188836 |
| Does it cost accuracy elsewhere? | Yes. On the plain course of the lesson, `splat_garden` gives 3.23 px, plain sky 2.29 px | Section 8.2; same file |
| What does it cost in frames per second? | At 128 px and 1,024 worlds, one H200 renders 111,074 frames/s of plain MuJoCo. The hybrid renderer reaches 115.2 frames/s with the garden splat (7.9 M Gaussians), 405.8 with the room splat (2.4 M) | Section 7.1; [results/composite_fps_h200.json](results/composite_fps_h200.json), [results/composite_fps_room_h200.json](results/composite_fps_room_h200.json), Slurm 26188122 |
| What does that mean for pixel PPO? | An estimated 1e8 steps on one H200 take 4.0 h with plain MuJoCo. With a splat in the loop they take 72.2 h (room) to 244.9 h (garden) | Section 9; [results/vision_rl_budget_h200.json](results/vision_rl_budget_h200.json) |

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Renderer of the background | [gsplat](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3) 1.5.3 (Apache-2.0), wheel `pt24cu124`. No Inria rasterizer: its license is non-commercial |
| Renderer of the foreground | MuJoCo Warp raycaster (mujoco_warp 3.9.0.1): RGB and depth of N worlds in one call. Optional: mujofil PBR shading ([`../../mujofil/README.md`](../../mujofil/README.md)) |
| Scenes | Mip-NeRF 360 `garden` (scene A, outdoor, training) and `room` (scene B, indoor, test only), `images_4` |
| Splat training | Own loop on the public gsplat API ([`train_splat.py`](train_splat.py)); 3DGS settings; test view = every 8th image |
| Perception experiment | The training function of [`../perception/README.md`](../perception/README.md); 4 backgrounds x 10 seeds; test on scene B |
| Pipeline | [`slurms/drone_splat_train.sh`](../../../slurms/drone_splat_train.sh) (splats), [`slurms/drone_splat_exp.sh`](../../../slurms/drone_splat_exp.sh) (speed, H200), [`slurms/drone_splat_bench.sh`](../../../slurms/drone_splat_bench.sh) (speed, L40S), [`slurms/drone_splat_perception.sh`](../../../slurms/drone_splat_perception.sh) (perception experiment, L40S); all GPUs of one node |
| Results | [`results/`](results/): one JSON file for each measurement |
| Environment | The uv venv of the mujofil lesson (`$IMV_DATA/mujofil/venv`); the perception venv for the training of the corner network |

### 1.2 Stage map

```mermaid
flowchart LR
  subgraph P1["Part 1: splats"]
    F["fetch_scenes.py<br/>Mip-NeRF 360: garden, room"] --> T["train_splat.py<br/>gsplat, 7k and 30k steps"]
    V["Own video<br/>ViPE, prepare_vipe.py"] -.-> T
  end
  subgraph P2["Part 2: composite and experiments"]
    T --> A["align.py<br/>gravity, scale, origin"]
    A --> BG["background.py<br/>gsplat RGB, depth, alpha"]
    FG["foreground.py<br/>raycaster RGB, depth"] --> C["composite()<br/>per-pixel depth test"]
    BG --> C
    C --> BC["bench_composite.py<br/>frames/s"]
    C --> PD["perception_data.py<br/>banks, hybrid data"]
    PD --> PE["perception_exp.py<br/>4 conditions x 10 seeds"]
    BC --> RB["rl_budget.py<br/>pixel PPO wall time"]
  end
```

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/), from a test, or from a named Slurm job.
Each claim about gsplat, MuJoCo Warp or mujofil names the file and the line at the pinned version.
The literature table is in the private digest `gaussian-splatting-robot-learning.md` (23 papers).

### 1.4 What ran and what did not

| Stage | Slurm job, GPUs | Result files | Outcome | Mean GPU use, GPU 0 to 3 |
|---|---|---|---|---|
| Splat training | 26187611, 4 x H200 NVL | [results/gsplat_scenes_h200.json](results/gsplat_scenes_h200.json) | 4 of 4 splats | 94, 35, 6, 3 % |
| Holes at drone views | None; 1 x V100 | [results/splat_holes_v100.json](results/splat_holes_v100.json) | 256 views of each scene | No log |
| Speed and learner, H200 | 26188122, 4 x H200 NVL | [results/composite_fps_h200.json](results/composite_fps_h200.json), [results/composite_fps_room_h200.json](results/composite_fps_room_h200.json), [results/rl_learner_h200.json](results/rl_learner_h200.json), [results/exp_job_h200.json](results/exp_job_h200.json) | 71 of 72 speed cells, 24 of 24 learner rows. Cancelled after 55 min, after the reruns | 47, 47, 18, 96 % |
| Speed and learner, L40S | 26188125, 4 x L40S | [results/composite_fps_l40s.json](results/composite_fps_l40s.json), [results/composite_fps_room_l40s.json](results/composite_fps_room_l40s.json), [results/rl_learner_l40s.json](results/rl_learner_l40s.json), [results/bench_job_l40s.json](results/bench_job_l40s.json) | 67 of 72 speed cells, 24 of 24 learner rows | 39, 92, 26, 9 % |
| Pixel-PPO budget | None; computed from the files above | [results/vision_rl_budget_h200.json](results/vision_rl_budget_h200.json), [results/vision_rl_budget_l40s.json](results/vision_rl_budget_l40s.json) | An estimate; no PPO run | No log |
| Perception experiment | 26188836, 4 x L40S | [results/perception_splat_l40s.json](results/perception_splat_l40s.json), [results/perception_calib_l40s.json](results/perception_calib_l40s.json), [results/perception_job_l40s.json](results/perception_job_l40s.json) | 40 of 40 trainings: 4 conditions x 10 seeds | 76, 41, 45, 39 % |
| ViPE recipe | None; 1 x V100. ViPE output of Slurm 26173653 | [results/vipe_sample_check_v100.json](results/vipe_sample_check_v100.json) | End to end on the ViPE sample video | No log |

Six speed cells failed, all at 4,096 worlds. The cell timeout is 900 s.

| GPU | Splat | Mode | Image | Failure |
|---|---|---|---|---|
| H200 | garden | hybrid_pbr | 128 px | Timeout: setup of 4,096 mujofil worlds plus 13 steps |
| L40S | garden | hybrid_pbr | 128 px | Timeout |
| L40S | garden | splat | 256 px | Out of GPU memory (Warp graph launch) |
| L40S | garden | hybrid_pbr | 256 px | Out of GPU memory (Warp graph launch) |
| L40S | room | splat | 128 px | Out of GPU memory (Warp graph launch) |
| L40S | room | hybrid | 128 px | Out of GPU memory (Warp graph launch) |

Not run, or not kept:

- No PPO training. Section 9 estimates its wall time from measured parts.
- No test on photos of a real gate (section 8.3).
- No splat of a real flight room. Section 10 ran the recipe on the ViPE sample video only.
- No `hybrid_pbr` cells for the room splat: the room files hold the `splat` and `hybrid` modes only.
- Job 26188122 also rendered perception data with gsplat calls above the limit of section 7.3. None of it entered section 8; the experiment moved to job 26188836 ([results/exp_job_h200.json](results/exp_job_h200.json)).
- The first H200 learner sweep stopped on an illegal memory access. Its rerun in the same job finished all 24 rows.

## 2. Terms

| Term | Meaning in this lesson |
|---|---|
| splat | A trained 3D Gaussian scene: means, rotations, scales, opacities, spherical-harmonic colors (`splats.pt`) |
| capture camera | A camera of the photos of a scene, as COLMAP or ViPE gives it |
| course frame | The frame of the MuJoCo course: z up, meters |
| alignment | The similarity `X_course = s R_a X_colmap + t_a` of [`align.py`](align.py) |
| background | The gsplat render of a splat at a drone camera: RGB, depth, alpha |
| foreground | The raycaster render of the gates (and the X2) without floor and sky: RGB, depth |
| composite | The image that takes the foreground pixel where the gate is nearer than the splat, else the background pixel |
| hole | A pixel of the background with alpha < 0.5: the capture saw nothing there, and gsplat leaves it black |
| bank | Pre-rendered background views without a gate ([`providers.py`](providers.py) serves them) |
| hybrid data | Composite images with one gate and exact corner labels ([`perception_data.py`](perception_data.py)) |
| scene A, scene B | `garden` trains; `room` tests. No image of scene B enters any training |
| corner error | Mean distance in pixels between the 4 predicted and the 4 true gate corners (256 x 192 images) |
| PnP error | Rotation error (degrees) and translation error (% of the distance) of the gate pose from the 4 predicted corners |

## 3. Core Architecture

### 3.1 Data flow

| Boundary | Data | Shape | Unit and frame |
|---|---|---|---|
| Capture to splat | COLMAP `sparse/0` and `images_4` | 185 (garden) and 311 (room) images | COLMAP units, OpenCV camera axes |
| Splat to alignment | Capture camera poses, sparse points | `(n, 3, 3)`, `(n, 3)`, `(m, 3)` | COLMAP units |
| Physics to camera | `cam_xpos`, `cam_xmat` of the X2 front camera, on the GPU | `(N, 3)`, `(N, 3, 3)` | Course frame, MuJoCo camera axes |
| Camera to gsplat | `viewmats` (world to camera) and `Ks` | `(N, 4, 4)`, `(N, 3, 3)` | COLMAP frame, OpenCV axes; translation divided by s |
| gsplat out | RGB, expected depth, alpha (`render_mode="RGB+ED"`) | `(N, H, W, 3)`, `(N, H, W)`, `(N, H, W)` | Depth x s = meters along the optical axis |
| Raycaster out | RGB, planar depth (0 = no hit) | `(N, H, W, 3)`, `(N, H, W)` | Meters along the optical axis |
| Composite out | Image and foreground mask | `(N, H, W, 3)`, `(N, H, W)` | torch.cuda, no host copy |
| Hybrid data | `images`, `corners`, `R`, `t`, `K` | `(N, 192, 256, 3)` uint8, `(N, 4, 2)` | OpenCV pixels (TL, TR, BR, BL), gate pose in the OpenCV camera |

### 3.2 Camera conventions

| Frame | x | y | View direction | Source |
|---|---|---|---|---|
| MuJoCo camera | Image right | Image up | -z | MuJoCo XML reference, `camera` |
| OpenCV and COLMAP camera | Image right | Image down | +z | [COLMAP output format](https://colmap.github.io/format.html) |
| gsplat `viewmats` | As OpenCV | As OpenCV | +z | gsplat 1.5.3 `rasterization()`: world-to-camera matrices |

| Rule | Value | Check |
|---|---|---|
| MuJoCo axes to OpenCV axes | `diag(1, -1, -1)` | `test_mujoco_camera_axes_to_opencv` |
| Focal length | `f = (H / 2) / tan(fovy / 2)`; fovy 90 deg, H 192 gives f = 96 px | `test_intrinsics_match_the_perception_lesson` |
| Principal point, labels (OpenCV) | `((W - 1) / 2, (H - 1) / 2)`: pixel index = pixel centre | `test_principal_point_against_mujoco_renderer` (a `mujoco.Renderer` mask against a ray cast) |
| Principal point, gsplat | `(W / 2, H / 2)`: gsplat evaluates pixel j at `j + 0.5` (`RasterizeToPixels3DGSFwd.cu`, `px = (float)j + 0.5f`) | Same test: `K_gsplat = K_opencv + 0.5` |
| Scale | A rigid `viewmat` cannot hold s. [`cameras.py`](cameras.py) divides the camera translation by s; depth x s gives meters | `test_camera_to_splat_viewmat_is_the_same_camera` |

### 3.3 Gravity, scale and origin of a splat

COLMAP poses have no gravity and no metric scale. [`align.py`](align.py) finds them in four steps.

1. Up guess: the mean image-up axis of the capture cameras.
2. Floor: RANSAC planes near the up guess, below the median camera. The plane with the most inliers gives z.
3. Scale: `s = 1.5 m / median camera height above the floor`. A hand-held capture near eye level is an assumption.
4. Origin and x: the floor point below the mean camera; x is the mean horizontal view direction.

A ViPE capture has metric poses. `scene_meta.json` with `"metric": true` then keeps `s = 1` (section 10).
`test_alignment_recovers_gravity_scale_and_height` checks the four steps on a synthetic scene with a known similarity.

### 3.4 The depth composite

```mermaid
flowchart TB
  S["Physics step of N worlds<br/>MuJoCo Warp, CUDA graph"] --> CP["cam_xpos, cam_xmat<br/>on the GPU"]
  CP --> VM["viewmats_torch<br/>course to COLMAP frame"]
  VM --> GS["gsplat rasterization<br/>RGB, depth x s, alpha"]
  S --> RC["Raycaster<br/>gates and X2, floor in group 3"]
  RC --> D{"fg depth > 0 and<br/>(alpha < 0.5 or fg depth < bg depth)"}
  GS --> D
  D -->|yes| FGP["foreground pixel"]
  D -->|no| BGP["background pixel"]
```

| Design choice | Reason | Source |
|---|---|---|
| Floor to geom group 3 | The raycaster renders groups 0-2; mujofil skips groups 3 and higher. So only gates and drone remain, and depth > 0 is the mask | mujoco_warp `render.py:770-775`; mujofil `scene_bridge.cpp:180-181` |
| Light at the camera | The raycaster has no headlight: gate faces toward the camera stay dark. [`foreground.py`](foreground.py) adds a directional light on the X2 with the headlight color of the model | mujoco_warp `render.py:820-862` (ambient and model lights only) |
| Raycaster depth also for the mujofil foreground | mujofil returns no depth and no alpha (alpha is 255 everywhere) | Own check; [`../../mujofil/README.md`](../../mujofil/README.md) |
| Gate in free space | [`foreground.py`](foreground.py) `sample_gate` needs the splat depth 0.3 m behind the gate at 9 points of its frame | `test_sample_gate_respects_view_and_free_space` |
| Views of the data near the capture | Level views look above the captured part of the Mip-NeRF 360 scenes. Section 7.2 measures this | [`results/splat_holes_v100.json`](results/splat_holes_v100.json) |

## 4. Prerequisites

| Need | Value |
|---|---|
| GPU | CUDA compute capability 7.0 or higher (torch 2.4.1+cu124). The lesson ran on H200 and L40S GPUs (Slurm). A V100 ran the smoke tests and the checks of sections 7.2 and 10.2 |
| Driver | NVIDIA driver with EGL for the mujofil foreground (R525 or newer) |
| OS | Linux x86_64, glibc 2.34 or newer (the mujofil wheel) |
| Disk | About 12 GB for the Mip-NeRF 360 archive; 0.2 to 1.9 GB for each splat |
| Environments | `bash integrations/mujofil/install.sh` (mujofil, gsplat, torch). The perception venv: `bash integrations/drone_mujoco/perception/install_env.sh` |
| Data folder | `$IMV_DATA` from `tools/env.sh` |

## 5. Quickstart

Run each command in the root folder of the repository.

```bash
# 1. Environments (internet), one time
source tools/env.sh
bash integrations/mujofil/install.sh
bash integrations/drone_mujoco/perception/install_env.sh

# 2. Tests (seconds, a CPU is enough; the renderer test needs EGL)
source tools/env.sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl $IMV_DATA/mujofil/venv/bin/python -m pytest -q integrations/drone_mujoco/splat/tests

# 3. Scenes: garden and room of Mip-NeRF 360 (about 12 GB download)
source tools/env.sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 $IMV_DATA/mujofil/venv/bin/python -m integrations.drone_mujoco.splat.fetch_scenes

# 4. Part 1: four splats, one GPU each (15 minutes on an H200 node)
tools/submit.sh slurms/drone_splat_train.sh

# 5. Speed and pixel-RL budget on an H200 node, then on an L40S node (class rtx: full graphics for mujofil)
tools/submit.sh slurms/drone_splat_exp.sh
tools/submit.sh slurms/drone_splat_bench.sh

# 6. Perception experiment on an L40S node: its lesson data renders with mujoco.Renderer
tools/submit.sh --constraint=L40S slurms/drone_splat_perception.sh
```

Expected after step 2: `14 passed` with EGL, `13 passed, 1 skipped` without EGL.

## 6. Stage 1: splats of two public scenes

### 6.1 Training

[`train_splat.py`](train_splat.py) is an own loop on `gsplat.rasterization()` and `DefaultStrategy`.

| Setting | Value | Source |
|---|---|---|
| Loss | 0.8 L1 + 0.2 (1 - SSIM) | Kerbl et al. 2023, Sec. 7.1; gsplat `examples/simple_trainer.py` |
| Spherical harmonics | Degree 3, one degree more every 1000 steps | Same |
| Learning rates | Means 1.6e-4 x scene scale (decay to 1 %), scales 5e-3, rotations 1e-3, opacities 5e-2, SH0 2.5e-3, SHN 2.5e-3 / 20 | Same |
| Densify and prune | `DefaultStrategy` of gsplat 1.5.3 | gsplat `strategy/default.py` |
| Test views | Every 8th image ("llffhold 8") | Mip-NeRF 360 protocol |

### 6.2 Results

Slurm job 26187611, one H200 NVL for each run, all 4 runs at the same time ([`results/gsplat_scenes_h200.json`](results/gsplat_scenes_h200.json)).

| Run | Steps | Gaussians | Train time | Test PSNR | Test SSIM | Train PSNR (subset) | File |
|---|---|---|---|---|---|---|---|
| garden | 30,000 | 7,940,420 | 890 s | 27.27 dB | 0.864 | 29.94 dB | 1,874 MB |
| garden | 7,000 | 2,092,874 | 88 s | 25.94 dB | 0.804 | 26.90 dB | 494 MB |
| room | 30,000 | 2,353,816 | 341 s | 30.28 dB | 0.904 | 34.55 dB | 556 MB |
| room | 7,000 | 718,205 | 46 s | 30.99 dB | 0.929 | 32.93 dB | 169 MB |

| Finding | Evidence |
|---|---|
| garden 30k is close to the paper | 3DGS reports 27.41 dB and 0.868 on garden (Kerbl et al. 2023, per-scene table, `images_4`) |
| room 30k overfits | 30k steps give 0.7 dB less test PSNR than 7k steps, and a train-test gap of 4.3 dB. 3DGS reports 31.47 dB on room at `images_2`, so the numbers do not compare directly |
| GPU use of the job | Mean use 93.5 % on GPU 0 (garden 30k). GPUs 1-3 finished early: 35.3 %, 6.4 %, 3.2 % |

## 7. Stage 2: the hybrid renderer

### 7.1 Frames per second against plain MuJoCo

[`bench_composite.py`](bench_composite.py) times one step: one physics step of N worlds and one front-camera frame per world.
The frame stays a torch.cuda tensor. Each cell runs in its own process.

| Mode | What it renders |
|---|---|
| plain | MuJoCo Warp raycaster with floor and sky of the course |
| splat | gsplat background only |
| hybrid | Raycaster gates + gsplat background + depth composite |
| hybrid_pbr | mujofil PBR gates + raycaster depth as the mask + gsplat background + composite |

Each cell times 10 steps of N worlds. The splats are garden 30k (7,940,420 Gaussians) and room 30k (2,353,816 Gaussians) of section 6.2.
The H200 cells ran in Slurm job 26188122, the L40S cells in job 26188125.

Frames per second at N = 1,024 worlds:

| Mode | Splat | H200, 128 px | H200, 256 px | L40S, 128 px | L40S, 256 px |
|---|---|---|---|---|---|
| plain | none | 111,074 | 31,031 | 113,649 | 30,156 |
| splat | garden | 115.3 | 168.7 | 74.3 | 78.1 |
| hybrid | garden | 115.2 | 168.0 | 74.2 | 79.5 |
| hybrid_pbr | garden | 107.9 | 152.2 | 71.3 | 80.2 |
| splat | room | 407.3 | 511.8 | 248.7 | 262.8 |
| hybrid | room | 405.8 | 506.3 | 248.2 | 261.0 |

Sources: [results/composite_fps_h200.json](results/composite_fps_h200.json), [results/composite_fps_room_h200.json](results/composite_fps_room_h200.json), [results/composite_fps_l40s.json](results/composite_fps_l40s.json), [results/composite_fps_room_l40s.json](results/composite_fps_room_l40s.json).

Frames per second against the number of worlds, H200, 128 px, garden ([results/composite_fps_h200.json](results/composite_fps_h200.json)):

| Worlds N | 1 | 16 | 64 | 256 | 1,024 | 4,096 |
|---|---|---|---|---|---|---|
| plain | 2,746 | 31,844 | 64,862 | 95,826 | 111,074 | 115,571 |
| hybrid | 19.9 | 94.3 | 124.1 | 116.5 | 115.2 | 116.1 |
| Views per gsplat call (`chunk_used`) | 1 | 13 | 13 | 12 | 12 | 12 |

| Finding | Evidence |
|---|---|
| A splat background divides the frame rate by 61 to 1,531 | Plain over hybrid at 1,024 worlds. H200, 128 px: 964 (garden), 274 (room) |
| gsplat sets the cost. The raycaster gates and the depth composite add less than 2 % | Hybrid against splat: all 8 pairs of the first table |
| The gsplat time follows the Gaussian count, not the pixel count | Room has 3.4 times fewer Gaussians and runs 3.0 to 3.5 times faster. In the first table, every splat cell runs faster at 256 px than at 128 px |
| Beyond 64 worlds, more worlds do not raise the hybrid frame rate | The pair cap of section 7.3 allows 12 or 13 garden views per gsplat call (second table) |
| mujofil PBR gates cost at most 9.4 % | hybrid_pbr against hybrid, garden: -6.4 % and -9.4 % on the H200, -3.9 % and +0.9 % on the L40S |
| The H200 renders splats 1.55 to 2.11 times as fast as the L40S. Plain MuJoCo runs equally fast on both | Hybrid, both splats, both image sizes. Plain: 0.98 and 1.03 |
| The pair cap costs speed | Room splat, H200, 128 px, 256 worlds: 706.3 frames/s before the cap, with wrong colors; 420.1 after. Rows with a `rerun` field replaced such first runs |
| Each world renders its own view | `frame_spread`, the pixel standard deviation across worlds: 38.6 to 51.8 (0 to 255 scale) in all cells with N > 1 |

### 7.2 Holes: where the capture saw nothing

The Mip-NeRF 360 cameras look down at the center object: median pitch -27 deg (garden) and -24 deg (room).
A level drone camera sees above that part of the scene. gsplat leaves those pixels black.
[`perception_data.py`](perception_data.py) `holes` measures the share of pixels with alpha < 0.5.
The numbers come from 256 views at 256 x 192 px on a V100 ([`results/splat_holes_v100.json`](results/splat_holes_v100.json)).

| Scene | Views | Mean hole share | Views with at most 10 % holes |
|---|---|---|---|
| garden | Level, pitch -12 to 6 deg | 30.7 % | 0.0 % |
| garden | Capture pitch +-10 deg | 8.6 % | 62.5 % |
| room | Level | 8.7 % | 55.9 % |
| room | Capture pitch +-10 deg | 2.6 % | 92.2 % |

So the data of section 8 uses the capture pitch +-10 deg. It drops each view with more than 10 % holes.
This rule came from this check, before any training run.
For your own capture, film the directions that the drone will see (section 10).

### 7.3 A gsplat limit: 89 million visible pairs per call

gsplat 1.5.3 computes the color of each visible Gaussian-camera pair from its SH coefficients.
The kernel finds the coefficients of pair i at `coeffs + i * K * 3`, with 32-bit unsigned integers (`SphericalHarmonicsCUDA.cu:397`).
With K = 16 coefficients, the address wraps after 2^32 / 48 = 89,478,485 pairs in one `rasterization()` call.

| Fact | Evidence |
|---|---|
| Pairs above the limit get the coefficients of another pair. No error comes back | Own test of `gsplat.spherical_harmonics` with 89,678,485 rows: all rows below the limit are correct, 0.1 % of the rows above it |
| garden 30k has 3.8 million visible pairs per view (mean, 256 x 192 px, the views of section 8). 64 views in one call give 2.4e8 pairs | Own measurement on 2 x 256 views |
| Larger calls can also stop with `an illegal memory access`. The garden splat cells with 256 or more views in one call stopped on the H200 | Slurm 26188122 |
| `SplatScene.pair_cap()` limits the views per call: 75 % of the limit, with 25 % headroom over the fullest view so far. Then garden 30k renders 12 to 14 views per call, room 30k 29 to 32 | [`background.py`](background.py); test `test_pair_cap_stays_below_the_uint32_limit_of_the_sh_kernel` |
| Bench cells from before the cap with more than 16 views per call ran again. Cells with at most 16 views stayed: garden 30k puts at most 6.1e7 visible pairs into such a call. No perception data from before the cap entered section 8 | [results/composite_fps_h200.json](results/composite_fps_h200.json) and [results/exp_job_h200.json](results/exp_job_h200.json), field `note`; sections 1.4 and 7.1 |

On an H200, the 141 GB of memory let such a call run. On the V100 (32 GB), the same call ran out of memory and the chunk became smaller. So the smoke tests did not show the error.

## 8. Stage 3: does a splat background help on an unseen scene?

### 8.1 Design

The training function, the network and the augmentation are those of the perception lesson ([`perception_exp.py`](perception_exp.py)).
Only the background changes. 16,000 training images, 6,000 steps, 10 seeds for each condition.

| Condition | Background of the training images | Class |
|---|---|---|
| `sky` | MuJoCo course render, skybox kept | Plain MuJoCo |
| `procedural` | Sky pixels replaced by random gradients, noise and polygons (lesson default) | Random textures |
| `splat_garden` | Sky pixels replaced by garden splat views (bank) | Splat, scene A |
| `hybrid_garden` | The gate composited by depth into the garden splat | Splat, scene A |

| Test set | Content |
|---|---|
| `sky_room` | The `test_iid` views of the lesson; sky pixels replaced by room splat views |
| `hybrid_room` | The gate composited by depth into the room splat (4,000 images) |
| `hybrid_garden` | Held-out garden capture cameras (every 8th), composited (4,000 images) |
| `course` | The plain course of the lesson, no randomization |

Intervals: Student t over the 10 seeds (95 %). For each seed: bootstrap over the images (corner error), Wilson (pose rate).

One training run uses a small part of a GPU. So the job first runs a calibration on the 4 GPUs.
GPU g runs 1, 4, 8 or 12 short trainings (1,000 steps) at the same time.
The job keeps the largest count that raises the total steps per second by 5 % or more.
The memory must stay below 80 %.
Then that many training processes share each GPU ([`results/`](results/) `perception_calib_*.json`).

### 8.2 Results

Slurm job 26188836 trained the 40 networks on 4 L40S GPUs. One training took 93.9 to 110.7 s ([results/perception_splat_l40s.json](results/perception_splat_l40s.json)).

The calibration kept one training process per GPU ([results/perception_calib_l40s.json](results/perception_calib_l40s.json)):

| Processes on one L40S | Runs finished | Steps/s, all processes | Peak memory |
|---|---|---|---|
| 1 | 1 of 1 | 35.4 | 6.6 of 45.0 GB |
| 4 | 4 of 4 | 49.8 | 36.1 of 45.0 GB (80.2 %) |
| 8 | 5 of 8 | 46.4 | 44.0 of 45.0 GB |
| 12 | 0 of 12 | none | 44.4 of 45.0 GB |

Four processes gave 41 % more steps per second, but their peak memory reached 80.2 %, above the 80 % limit.
So each GPU ran one training, and the mean GPU use stayed at 39 to 76 % ([results/perception_job_l40s.json](results/perception_job_l40s.json)).
The file [results/perception_calib_gpu.json](results/perception_calib_gpu.json) comes from another GPU with 95.6 GB; it records no GPU name and no job.
It chose 4 processes. No result below comes from it.

IPPE PnP on the 4 predicted corners gives the gate pose.
A pose is a success when its rotation error stays below 5 deg and its translation error below 10 %.
Brackets hold the 95 % Student t interval over the 10 seeds. Each column head gives the test set and its number of images.

Mean corner error in pixels (lower is better):

| Training background | `sky_room` (2,000) | `hybrid_room` (4,000) | `hybrid_garden` (4,000) | `course` (1,000) |
|---|---|---|---|---|
| `sky` | 4.82 [4.59, 5.05] | 1.42 [1.35, 1.48] | 1.34 [1.25, 1.43] | 2.29 [2.13, 2.45] |
| `procedural` | 1.37 [1.27, 1.47] | 2.00 [1.94, 2.06] | 1.95 [1.85, 2.05] | 2.55 [2.40, 2.70] |
| `splat_garden` | 1.44 [1.38, 1.51] | 1.31 [1.29, 1.34] | 1.94 [1.80, 2.08] | 3.23 [3.03, 3.44] |
| `hybrid_garden` | 19.15 [18.05, 20.26] | 1.66 [1.50, 1.82] | 0.73 [0.51, 0.94] | 13.49 [13.05, 13.93] |

Pose success rate (higher is better):

| Training background | `sky_room` (2,000) | `hybrid_room` (4,000) | `hybrid_garden` (4,000) | `course` (1,000) |
|---|---|---|---|---|
| `sky` | 0.515 [0.490, 0.541] | 0.828 [0.817, 0.839] | 0.675 [0.638, 0.712] | 0.778 [0.764, 0.791] |
| `procedural` | 0.745 [0.741, 0.749] | 0.750 [0.740, 0.760] | 0.529 [0.495, 0.564] | 0.761 [0.746, 0.775] |
| `splat_garden` | 0.760 [0.751, 0.768] | 0.827 [0.820, 0.834] | 0.492 [0.459, 0.526] | 0.623 [0.601, 0.645] |
| `hybrid_garden` | 0.115 [0.106, 0.124] | 0.768 [0.738, 0.799] | 0.842 [0.790, 0.893] | 0.250 [0.215, 0.284] |

All 40 networks see the same test images.
For each seed, the file also holds image-level intervals: bootstrap for the corner error, Wilson for the pose success rate.
Below, a gap counts only if the seed intervals do not overlap and the gap exceeds these per-seed half-widths.

| Finding | Evidence |
|---|---|
| Only `splat_garden` is best or tied for best on both room tests | `sky_room`: 1.44 px, tied with `procedural` (1.37 px; the intervals overlap). `hybrid_room`: 1.31 px, the lowest |
| On room composites, the gain over plain sky is small | 1.31 against 1.42 px, a gap of 0.10 px; the per-seed bootstrap half-widths reach 0.074 px. The pose success rate is equal: 0.827 and 0.828 |
| On room composites, `splat_garden` beats the random textures of the lesson | 1.31 against 2.00 px; pose success rate 0.827 against 0.750 |
| `sky_room` does not separate `splat_garden` from `procedural` | Corner error: the intervals overlap. Pose success rate 0.760 against 0.745: the gap of 0.015 is below the per-seed Wilson half-widths (0.018 to 0.019) |
| Plain sky fails when the sky changes | `sky` on `sky_room`: 4.82 px, pose success rate 0.515 |
| The splat background costs accuracy on the plain course | `splat_garden` 3.23 px, `procedural` 2.55 px, `sky` 2.29 px. Pose success rate 0.623 against 0.778 for `sky` |
| Garden views do not help on garden composites | `hybrid_garden` test: `splat_garden` 1.94 px, `procedural` 1.95 px, `sky` 1.34 px |
| Composites alone do not carry over to the lesson renders | `hybrid_garden` reaches 0.73 px on held-out garden composites, but 19.15 px on `sky_room` and 13.49 px on `course`. Its training images show the raycaster gate; the lesson renders use `mujoco.Renderer` |
| Composites alone also lose on room composites | `hybrid_garden` 1.66 px, `sky` 1.42 px, `splat_garden` 1.31 px |

Against plain sky, the splat background gains 3.37 px on `sky_room` and 0.10 px on `hybrid_room`.
Against the random textures of the lesson, it ties on `sky_room` and gains 0.68 px on `hybrid_room`.
On the plain course, it loses 0.94 px against plain sky.
Each room test has one other background close to `splat_garden`: `procedural` on `sky_room`, `sky` on `hybrid_room`. No other background is close on both.
Training on composites alone loses to `splat_garden` on every test except its own scene.

### 8.3 Limit

A composite is not a camera image.
The room test images are gsplat renders of MuJoCo gates, not photos of a real gate.
They test generalization to an unseen background, not sim-to-real transfer.
A real test needs photos of a real gate with measured corners (section 11).

## 9. Stage 4: the frames-per-second budget of pixel PPO

[`rl_budget.py`](rl_budget.py) measures the policy and the PPO update of two CNN encoders on one GPU.
It combines them with the renderer numbers into the wall time of a PPO run.

| Quantity | Formula |
|---|---|
| Collect rate (one GPU renders and acts) | `fps_collect = 1 / (1 / fps_render + 1 / fps_policy)` |
| Wall time for S steps, E epochs | `T = S / fps_collect + S x E / fps_update` |

The budget is an estimate, not a PPO run.
It leaves out the physics substeps of a control step, the reward and the loss of other heads.

Inputs: the learner sweeps of [results/rl_learner_h200.json](results/rl_learner_h200.json) (Slurm 26188122) and [results/rl_learner_l40s.json](results/rl_learner_l40s.json) (Slurm 26188125), and the frame rates of section 7.1.
The budget uses the IMPALA CNN, 4 epochs and the fastest minibatch of the sweep.

Learner throughput on one GPU, bf16. Policy: 1,024 worlds. Update: the fastest minibatch of 1,024, 4,096 or 16,384 samples.

| Encoder | Image | Policy, H200 (frames/s) | Update, H200 (samples/s) | Policy, L40S (frames/s) | Update, L40S (samples/s) |
|---|---|---|---|---|---|
| Nature CNN | 128 px | 703,681 | 447,163 | 391,573 | 174,806 |
| IMPALA CNN | 128 px | 78,977 | 32,973 | 53,077 | 22,387 |
| Nature CNN | 256 px | 175,024 | 103,907 | 79,579 | 48,889 |
| IMPALA CNN | 256 px | 20,561 | 8,832 | 12,355 | 5,416 |

Estimated hours for 1e8 PPO steps at 1,024 worlds; one GPU renders and learns ([results/vision_rl_budget_h200.json](results/vision_rl_budget_h200.json), [results/vision_rl_budget_l40s.json](results/vision_rl_budget_l40s.json)).
1e7 steps take one tenth of each value.

| Renderer | H200, 128 px | H200, 256 px | L40S, 128 px | L40S, 256 px |
|---|---|---|---|---|
| Plain MuJoCo (raycaster) | 4.0 | 14.8 | 5.7 | 23.7 |
| gsplat background only, garden (7.9 M Gaussians) | 244.7 | 178.6 | 379.6 | 378.2 |
| Hybrid, raycaster gates, garden | 244.9 | 179.2 | 379.8 | 372.0 |
| Hybrid, mujofil PBR gates, garden | 261.3 | 196.5 | 394.9 | 368.9 |
| gsplat background only, room (2.4 M Gaussians) | 71.9 | 68.2 | 117.2 | 128.5 |
| Hybrid, raycaster gates, room | 72.2 | 68.8 | 117.4 | 129.2 |
| mujofil PBR, train preset, no splat | 20.2 | 33.5 | 19.1 | 38.4 |
| `mujoco.Renderer`, CPU loop, no splat | 144.3 | 157.6 | 11.6 | 30.9 |

The last two rows use the course bench of the mujofil lesson ([`../../mujofil/README.md`](../../mujofil/README.md)); the budget files copy its frame rates.
Collection below means rendering plus policy inference.

| Finding | Evidence |
|---|---|
| With plain MuJoCo, the learner sets the time | The PPO update takes 3.4 of the 4.0 h (H200, 128 px); collection takes 15 % |
| With a splat in the loop, collection sets the time | Collection takes 82 to 99 % of the time in every splat row |
| A splat makes PPO 18 to 62 times slower at 128 px on the H200 | Hybrid with raycaster gates: 72.2 h (room) and 244.9 h (garden), against 4.0 h |
| At 256 px the factor falls to 4.6 and 12.1 | The IMPALA update runs 3.7 times slower at 256 px, so plain MuJoCo also needs 14.8 h |
| The Gaussian count matters more than the GPU | Room hybrid on the L40S: 117.4 h. Garden hybrid on the H200: 244.9 h (both 128 px) |
| `mujoco.Renderer` runs 23 times slower on the H200 than on the L40S | 197.6 against 4,515.2 frames/s at 128 px. [results/exp_job_h200.json](results/exp_job_h200.json) names 2 graphics TPCs on the H200 |

## 10. Your own scene: phone video, ViPE, gsplat

### 10.1 Recipe

ViPE ([`../../vipe/README.md`](../../vipe/README.md)) gives metric camera poses, intrinsics and depth from a video.
[`prepare_vipe.py`](prepare_vipe.py) turns its output into a COLMAP scene for [`train_splat.py`](train_splat.py).

1. Film the room with the phone. Walk one slow loop. Hold the phone at drone height.
2. Point the phone in the directions that the drone camera will see. The drone camera has fovy 90 deg; a phone main camera has about 60 deg. Use the ultra-wide camera if the phone has one.
3. Keep moving people and objects out of the video. A splat holds only a static scene.
4. Copy the video to `$IMV_DATA/vipe/inputs/my_room.mp4`.
5. Run ViPE with the `dense` setting of the ViPE lesson (permissive depth weights only).
6. Convert the ViPE output.
7. Train the splat.
8. Check the holes. Keep the scene if more than half of the views have at most 10 % holes.

```bash
# Steps 6 to 8, from the repository root, after ViPE wrote $IMV_DATA/vipe/runs/my_room/dense
source tools/env.sh
OWN=$IMV_DATA/drone_splat/data/own/my_room
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $IMV_DATA/vipe/venv/bin/python -m integrations.drone_mujoco.splat.prepare_vipe --vipe $IMV_DATA/vipe/runs/my_room/dense --name my_room --out $OWN --every 3
env -u PYTHONPATH PYTHONNOUSERSITE=1 $IMV_DATA/mujofil/venv/bin/python -m integrations.drone_mujoco.splat.train_splat --scene $OWN --images images --steps 7000 --out $IMV_DATA/drone_splat/runs/my_room_7k
env -u PYTHONPATH PYTHONNOUSERSITE=1 $IMV_DATA/mujofil/venv/bin/python -m integrations.drone_mujoco.splat.perception_data holes --run $IMV_DATA/drone_splat/runs/my_room_7k --scene $OWN --n 256 --out $OWN/holes.json
```

| Output of `prepare_vipe.py` | Content |
|---|---|
| `images/frame_NNNNN.jpg` | Every `--every`-th frame of the video |
| `sparse/0/cameras.bin` | One PINHOLE camera per frame: fx, fy, cx, cy of ViPE |
| `sparse/0/images.bin` | World-to-camera poses: the inverse of the ViPE camera-to-world poses |
| `sparse/0/points3D.bin` | ViPE metric depth, back-projected at 400 random pixels per frame (the start of the splat) |
| `scene_meta.json` | `"metric": true`: [`align.py`](align.py) keeps the ViPE scale (s = 1) |

### 10.2 Check on the ViPE sample video

The recipe ran end to end on the sample video of ViPE (`DynamicRobot.mp4`, 121 frames, 1920 x 1088).
The ViPE output is from Slurm job 26173653 of the ViPE lesson ([`results/vipe_sample_check_v100.json`](results/vipe_sample_check_v100.json)).

| Step | Result |
|---|---|
| `prepare_vipe.py --every 2` | 61 frames, 22,902 start points |
| `train_splat.py`, 3,000 steps, V100 | 116 s, 68,123 Gaussians, test PSNR 24.28 dB, SSIM 0.887 (8 test views) |
| Alignment, metric | Floor plane tilt 1.7 deg after alignment; median camera height 2.76 m (no ground truth to check it) |
| Holes at drone views | 45.4 % of the pixels; 8.2 % of the views have at most 10 % holes |

The sample is a poor background: the camera follows a walking robot, so the video covers a narrow cone.
The robot moves, so the splat blurs it. The recipe runs, but a background needs a loop capture of a static room.

## 11. Recommendation

| Use | Recommendation | Evidence |
|---|---|---|
| Perception pretraining | For an unseen scene, train with `splat_garden` sky replacement: only it is best or tied on both room tests. For the plain course, keep `sky`: there `splat_garden` loses 0.94 px | Section 8.2 |
| Vision RL from pixels | Train pixel PPO on plain MuJoCo frames: a splat makes it 18 to 62 times slower (128 px, H200). Keep the splat for short runs or evaluation: 1e7 steps with the room splat take 7.2 h on one H200 | Sections 7.1 and 9 |
| A test set from the owner's room | Film the flight room (section 10). Place a real gate and measure its corners with a tape or an ArUco board. Photos of the real gate, not composites, are the only sim-to-real test | Section 8.3 |
| Real-to-sim evaluation | Fly the policy in the splat of the real room first. A failure there costs no hardware. A success there is no proof for the real flight | Literature digest: GRaD-Nav, SOUS VIDE, FalconGym 2.0 report real tests; their simulated scores are higher |
| Fast background path | AnySplat ([`../../anysplat/README.md`](../../anysplat/README.md)) builds a splat in one forward pass from uncalibrated images. Use it when a per-scene gsplat run is too slow; compare its quality with section 6.2 | AnySplat lesson results |
| Demonstration generation | RoboSplat edits one demonstration in splat space (new object poses, views, lighting) for imitation learning. The RoboSplat lesson (`imitation_learning/robosplat/README.md`) runs it with gsplat | RoboSplat, arXiv 2504.13175, RSS 2025 |
| Costs | One 7k-step splat: 46 to 88 s on an H200. One 30k-step splat: 341 to 890 s. ViPE (`dense` setting) on the 5 s sample video: 74 s on an A100 (Slurm 26173653) | Section 6.2; ViPE lesson |

## 12. API/Interface

| Function | Signature | Returns |
|---|---|---|
| `background.SplatScene` | `SplatScene(run_dir, scene_dir, device="cuda", camera_height_m=1.5)` | Splat on the GPU, alignment `al`, capture cameras, splits `train`, `test`, `all` |
| `SplatScene.render` | `render(V_course, K, width, height, chunk=64)` | `rgb (C, H, W, 3)` in [0, 1], `depth (C, H, W)` m, `alpha (C, H, W)`. Renders at most `pair_cap()` views per gsplat call; halves `chunk` after an out-of-memory error |
| `SplatScene.render_splat_frame` | `render_splat_frame(Vt, K, width, height, chunk=64)` | Same; `Vt` already in the COLMAP frame (`cameras.viewmats_torch`) |
| `SplatScene.sample_views` | `sample_views(n, rng, split="train", yaw_deg=25, pitch_deg=(-12, 6), roll_deg=8, dz=(-0.4, 0.2), dxy=0.15, follow_capture_pitch=False)` | `pos (n, 3)`, `mats (n, 3, 3)` (MuJoCo camera), capture index `(n,)` |
| `foreground.Foreground` | `Foreground(n, width, height, pbr=False, hide_floor=True, headlight=True)` | N worlds; `set_poses`, `step`, `render() -> (rgb, depth)`, `cam_pose_torch()` |
| `foreground.sample_gate` | `sample_gate(rng, cam_pos, cam_mat, K, width, height, dist=(1.2, 5.0), yaw_rel_deg=60, z=(0.75, 1.6), bg_depth=None, clearance=0.3)` | `(pos (3,), yaw)` or `None` |
| `foreground.composite` | `composite(fg_rgb, fg_depth, bg_rgb, bg_depth, bg_alpha, alpha_min=0.5)` | `image (N, H, W, 3)`, `mask (N, H, W)` |
| `cameras.K_opencv`, `cameras.K_gsplat` | `K_opencv(fovy_deg, width, height)` | 3 x 3 intrinsics; gsplat principal point + 0.5 |
| `cameras.viewmats_torch` | `viewmats_torch(cam_xpos, cam_xmat, s, R_a, t_a)` | `(N, 4, 4)` world-to-camera in the COLMAP frame, on the GPU |
| `align.align_scene` | `align_scene(R_wc, t_wc, points, camera_height_m=1.5)` | `s`, `R_a`, `t_a` and diagnostics; `camera_height_m=None` keeps s = 1 |
| `providers.SplatBank` | `SplatBank(path, name)`; `bank(rng, H, W) -> uint8 image` | A picklable background provider for `keypoint_data` |

| Command | Arguments | Output |
|---|---|---|
| `python -m integrations.drone_mujoco.splat.fetch_scenes` | `--root`, `--scenes`, `--images` | `$IMV_DATA/drone_splat/data/m360/SCENE` |
| `python -m integrations.drone_mujoco.splat.train_splat` | `--scene`, `--images`, `--steps`, `--seed`, `--out` | `splats.pt`, `result.json` |
| `python -m integrations.drone_mujoco.splat.perception_data` | `bank`, `hybrid` or `holes`; `--run --scene --split --n --seed --out` | `.npy`, `.npz` or `.json` |
| `python -m integrations.drone_mujoco.splat.bench_composite` | `--modes --res --n --steps --warmup --chunk --run --scene --out` | `composite_fps_TAG.json` |
| `python -m integrations.drone_mujoco.splat.perception_exp` | `data --parts`, `calibrate --k --gpu`, `choose --files`, `worker --shard --nshards`, `summary` | `perception_calib_TAG.json`, `perception_splat_TAG.json` |
| `python -m integrations.drone_mujoco.splat.rl_budget` | `learner` or `table` | `rl_learner_TAG.json`, `vision_rl_budget_TAG.json` |
| `python -m integrations.drone_mujoco.splat.prepare_vipe` | `--vipe --name --out --every --points --max-depth` | A COLMAP scene folder |

## 13. Verification

| Check | Command or file | Expected |
|---|---|---|
| Unit tests | Quickstart step 2 | `14 passed` |
| Camera conventions against MuJoCo | `test_principal_point_against_mujoco_renderer` | Mask centroid within 0.05 px of the ray cast |
| Labels against PnP | `perception_data.py hybrid`: PnP on the true corners gives back `R`, `t` | Error below 1e-6 m in the smoke run |
| Splat quality | [`results/gsplat_scenes_h200.json`](results/gsplat_scenes_h200.json) | garden 30k within 0.2 dB of the paper |
| Frames per second | [`results/`](results/) `composite_fps_*.json` | One row for each mode, resolution and N |
| GPU use | `results/exp_job_*.json`, `gpu_util` of each results file | Mean use of each GPU |

## 14. Licenses

| Item | License | Use here |
|---|---|---|
| gsplat 1.5.3 | Apache-2.0 (`LICENSE` of the wheel, "Copyright 2025 Nerfstudio Team"; tag `v1.5.3` = commit `937e299`). It bundles GLM (MIT) | Python dependency, not copied |
| Inria `diff-gaussian-rasterization`, `simple-knn` | Non-commercial research license | Not used |
| Mip-NeRF 360 captures | CC BY 4.0, as the SMERF project page states for the same captures. The Mip-NeRF 360 page states no license | Downloaded to `$IMV_DATA`; no image in git |
| MuJoCo, MuJoCo Warp | Apache-2.0 | Python dependencies |
| mujofil 0.2.6 | Apache-2.0 | Python dependency (optional PBR foreground) |
| Skydio X2 model | MuJoCo Menagerie, Apache-2.0 | Through the course of [`../scene/course.py`](../scene/course.py) |
| ViPE | Apache-2.0; its default depth weights are non-commercial, the recipe uses the permissive `dense` setting | Section 10 |
| Splats and composites | Derived from CC BY 4.0 captures: credit Barron et al. 2022 if you share them | Not in git |

## 15. Sources

1. Kerbl, Kopanas, Leimkühler, Drettakis. "3D Gaussian Splatting for Real-Time Radiance Field Rendering." ACM TOG 42(4), 2023. [arXiv 2308.04079](https://arxiv.org/abs/2308.04079).
2. Ye et al. "gsplat: An Open-Source Library for Gaussian Splatting." 2024. [arXiv 2409.06765](https://arxiv.org/abs/2409.06765). Code: [nerfstudio-project/gsplat v1.5.3](https://github.com/nerfstudio-project/gsplat/tree/v1.5.3).
3. Barron et al. "Mip-NeRF 360: Unbounded Anti-Aliased Neural Radiance Fields." CVPR 2022. [arXiv 2111.12077](https://arxiv.org/abs/2111.12077). Data: [jonbarron.info/mipnerf360](https://jonbarron.info/mipnerf360/).
4. SMERF project page, section "Datasets" (license of the captures): [smerf-3d.github.io](https://smerf-3d.github.io/).
5. Huang et al. "ViPE: Video Pose Engine for 3D Geometric Perception." 2025. [arXiv 2508.10934](https://arxiv.org/abs/2508.10934).
6. Jiang et al. "AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views." ACM TOG 44(6), 2025. [arXiv 2505.23716](https://arxiv.org/abs/2505.23716).
7. Yang et al. "Novel Demonstration Generation with Gaussian Splatting Enables Robust One-Shot Manipulation" (RoboSplat). RSS 2025. [arXiv 2504.13175](https://arxiv.org/abs/2504.13175).
8. Mnih et al. "Human-level control through deep reinforcement learning." Nature 518, 2015 (Nature CNN).
9. Espeholt et al. "IMPALA." ICML 2018. [arXiv 1802.01561](https://arxiv.org/abs/1802.01561).
10. MuJoCo Warp: [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp), version 3.9.0.1.
