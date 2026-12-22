# AnySplat: Uncalibrated Images to a Gaussian Scene in One Forward Pass, Measured against MuJoCo Ground Truth

AnySplat reads 2 to 64 images of one scene. It needs no camera poses and no intrinsics.
One forward pass gives the camera poses, the intrinsics K, one depth map per image and a 3D Gaussian scene.
A rasterizer then draws the scene from any new camera.
This lesson runs the released model at a pinned commit with pinned weights, without changes.
It reproduces the VR-NeRF rows of the paper's Table 1 on an open subset.
Then it measures the model against exact ground truth: MuJoCo renders of the X2 gate course.
MuJoCo gives the true K, the true poses and the true depth, so each error has a known reference.
The last part uses AnySplat as a background provider for the gate-corner network of the perception lesson.

## Results in brief

| Question | Answer from the runs of this lesson |
|---|---|
| Does the release reproduce the paper? | VR-NeRF, 4 scenes: all four PSNR values of Table 1 are in the 95 % intervals (section 6) |
| How good is K? | Orbit (fovy 60): the focal length is 2 to 6 % short. Flythrough (fovy 90): 18 to 25 % long at N = 16 to 64. A checkerboard calibration: 0.02 to 0.3 % (section 7.4) |
| How good are the poses? | Orbit with texture: 1.6 degrees, all scenes under 5 degrees. No texture: the poses fail. Off-centre principal point: 6.6 degrees (section 7.5) |
| What is the unit? | One AnySplat unit is about 5 m (orbit) or 10 m (flythrough). A Sim(3) is necessary for each comparison (section 7.5.1) |
| How good is the depth? | Shape: AbsRel 0.07 to 0.10. With the scale of the cameras: 0.26 to 0.36 in the flythrough, near the focal error (sections 7.6, 11.2) |
| How fast? | One H200: 0.2 s at 8 views, 1.0 s at 32, 2.8 s at 64. 26 GB at 64 views (section 7.8) |
| Against per-scene 3DGS with true poses and depth? | gsplat passes AnySplat in less than 0.5 s. It reaches 25.7 to 29.6 dB in 30 s. In simulation, use per-scene 3DGS (section 8) |
| Do AnySplat backgrounds help the gate-corner network? | On an unseen real room: yes, -0.19 px. On procedural and plain-sky tests: no, +3.63 px and +0.29 px (section 9) |
| GPU use | B = 8 views per fit step: 2.6 times the views per second. More processes per GPU: no gain for the fit and the proof (section 8.2) |

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [Sage-PhysicalAI/AnySplat](https://github.com/Sage-PhysicalAI/AnySplat/tree/5f5e208) at commit `5f5e208`, cloned into `third_party/AnySplat` (git-ignored) |
| Paper | Jiang et al., "AnySplat: Feed-forward 3D Gaussian Splatting from Unconstrained Views", ACM TOG 44(6), 2025, [arXiv 2505.23716](https://arxiv.org/abs/2505.23716) (v2) |
| Weights | [`lhjiang/anysplat`](https://huggingface.co/lhjiang/anysplat/tree/d2e8c343672646041ad4ea518184968f94362f01), revision `d2e8c34`; 1,190,736,456 weights |
| Environment | uv venv in `$IMV_DATA/anysplat/venv`, Python 3.10, torch 2.2.0 + CUDA 12.1, gsplat 1.4.0; versions in [`env/pins.txt`](env/pins.txt) |
| GPU | bfloat16 is necessary: compute capability 8.0 or higher. The V100 (7.0) fails (section 12). |
| Pipeline | [`slurms/anysplat.sh`](../../slurms/anysplat.sh): 8 stages, all GPUs of one node, 1 to 5 processes per GPU |
| Runs | job 26187647: VR-NeRF rows and background banks. Job 26188120: MuJoCo sweep, fit, proof. 4 x H200 NVL |
| Results | [`results/summary.json`](results/summary.json), [`figures/`](figures/) |

### 1.2 Stage map

<p align="center">
  <img src="assets/flow_int-anysplat-stages.png" alt="On the CPU: scenes makes 112 MuJoCo scenes with 80 views each and the true K, poses and depth; fetch_eyeful.py gets a VR-NeRF subset of 786 images; the proof data runs in the background. On GPU 0, before the parallel stages: the pytest tests, also against gsplat; the bank of AnySplat backgrounds from 3 training scenes and 1 held-out scene; the bench of fit views per second against batch and processes. On GPUs 0 to 3 in parallel: the experiment (N = 2 to 64, 3 processes per GPU; K, pose, depth and held-out views), the VR-NeRF Table 1 rows, the fit of AnySplat against per-scene gsplat with the batch from the bench, and the proof: gate-corner training with 2 backgrounds and 10 seeds, 5 processes per GPU. summarize.py writes results/summary.json and the figures." width="840">
</p>

*Read from left to right. Tiles without the GPU badge run on the CPU; the first frame runs on GPU 0 before GPUs 0 to 3 run the second frame in parallel.*

### 1.3 Source rule

Each number in this file comes from [`results/summary.json`](results/summary.json) or from a log of a named Slurm job.
Each claim about upstream names the file and the line at commit `5f5e208`.
Each claim about the paper names the line of the LaTeX source of arXiv v2 (`source.tex`, 1488 lines).
The upstream code stays in `third_party/AnySplat`. [`upstream.py`](upstream.py) imports it at run time.
This folder holds no upstream file: 27 upstream files carry a CC BY-NC-SA 4.0 header (section 16).

## 2. Terms

| Term | Meaning here |
|---|---|
| Context view | An input image of AnySplat |
| Held-out view | An image that AnySplat does not see. The lesson renders the scene at its camera and compares |
| K | The 3 x 3 intrinsic matrix: focal lengths fx, fy and principal point cx, cy, in pixels |
| Pose | Camera-to-world transform T_wc (4 x 4), OpenCV axes: x right, y down, z forward |
| AnySplat world | The frame of the predictions. The first context camera is near the origin: the camera head predicts it, no code line sets it. The unit is arbitrary |
| Sim(3) alignment | One rotation, one translation and one scale that map the true world into the AnySplat world |
| ATE | Absolute trajectory error: RMS distance of the camera centres after the Sim(3) alignment, in metres |
| RRE, RTA | Relative rotation error and relative translation-direction angle of a camera pair, in degrees |
| AUC@k | Mean over thresholds 1..k degrees of the share of pairs with max(RRE, RTA) under the threshold |
| AbsRel, delta1 | Depth errors: mean of abs(d_pred - d_true) / d_true; share of pixels with max ratio under 1.25 |
| gt-pose protocol | Held-out views rendered at the true poses, mapped by the Sim(3) of the context cameras |
| upstream protocol | Held-out poses from AnySplat itself, as `src/eval_nvs.py:69-88` computes them |
| Fine, coarse, none | Texture of the MuJoCo floor and walls: many small blobs, few large blobs, no texture |
| Orbit, flythrough | Camera paths: a ring around one gate (fovy 60), a line along the course (fovy 90) |
| Bank | A file of pre-rendered background images for the perception data |
| Batch B | The number of views in one optimizer step of a per-scene fit |
| Views per second | The images that a fit uses per second of optimization: steps x B / seconds |

## 3. Core Architecture

The model, as upstream builds it (`src/model/encoder/anysplat.py` at `5f5e208`):

<p align="center">
  <img src="assets/flow_int-anysplat-model.png" alt="N images of 448 x 448 pixels with values 0 to 1 go through the DINOv2 ViT-L patch embedding (p = 14, 1024 tokens per image, d = 1024), then 24 alternating attention layers (frame attention, then global attention, with 1 camera token and 4 register tokens per image). The camera head (4 blocks, 4 iterations) gives 9 numbers: t (3), a quaternion (4), fov_h and fov_w; K follows from f = (H/2) / (tan(fov/2) + 0.001) with cx = W/2 and cy = H/2 fixed. The DPT depth head gives depth and confidence per pixel; back-projection makes X = T_wc (d K^-1 [u, v, 1]). The Gaussian head (DPT features and a 7 x 7 convolution on the image) gives 83 values and 1 confidence per pixel. Voxelization with eps = 0.002 takes the softmax of the confidence in each voxel and the weighted mean of centres and values. The adapter applies the opacity sigmoid, the scale 0.001 softplus (max 0.3), a unit quaternion and SH degree 4. gsplat rasterizes with the covariances given, on a white background." width="920">
</p>

*Read the top row from left to right; the attention output splits into three heads. The vertical arrows give K to the back-projection and the points to the voxelization.*

| Step | Upstream file and line at `5f5e208` |
|---|---|
| Image preparation: shorter side to 448, centre crop | `src/utils/image.py:163-185` |
| Camera and register tokens; RoPE position 0 for these tokens | `src/model/encoder/vggt/models/aggregator.py:125-133`, `:220-235` |
| Pose encoding to K and pose; principal point fixed | `src/model/encoder/vggt/utils/pose_enc.py:56-57`, `:119-125` |
| Depth head and back-projection | `src/model/encoder/anysplat.py:423-431` |
| Voxelization with `torch.unique` and `torch_scatter` | `src/model/encoder/anysplat.py:289-326` |
| Opacity, scale, rotation, covariance | `anysplat.py:488-493`; `src/model/encoder/common/gaussian_adapter.py:113-146` |
| Poses out as camera-to-world; K normalized by W and H | `anysplat.py:566-575` |
| Rasterizer call | `src/model/decoder/decoder_splatting_cuda.py:78-86` |
| Test-time pose alignment | `src/eval_nvs.py:69-88` |

### 3.1 From a 3D Gaussian to a pixel

A Gaussian has a centre mu, a covariance Sigma = R S S^T R^T, an opacity o and a colour.
The camera has the world-to-camera rotation W and K. The rasterizer does these steps:

1. Move the centre into the camera: t = W mu + w.
2. Make the Jacobian J of the pinhole projection at t: rows (fx/z, 0, -fx x/z^2) and (0, fy/z, -fy y/z^2).
3. Project the covariance: Sigma' = J W Sigma W^T J^T + 0.3 I. The 0.3 px^2 term is a low-pass filter: no 2D Gaussian is narrower than 0.55 px.
4. Sort the Gaussians by depth z.
5. For each pixel, from front to back: alpha_i = min(0.999, o_i exp(-0.5 d^T Sigma'^-1 d)), with d = pixel centre - projected centre.
6. Skip alpha_i under 1/255. Add c_i alpha_i T_i. Multiply T by (1 - alpha_i). Stop when T is under 1e-4.
7. Add T times the background colour.

[`splat_math.py`](splat_math.py) does these steps in NumPy. [`tests/test_splat_math_gpu.py`](tests/test_splat_math_gpu.py) compares it with gsplat 1.4.0.
A Monte Carlo test checks step 3: the covariance of projected samples equals Sigma' to 3 %.

### 3.2 Files of the lesson

| File | Does | Runs in |
|---|---|---|
| [`install_env.sh`](install_env.sh), [`env/`](env/) | The uv venv, from [`env/requirements.in`](env/requirements.in); writes [`env/pins.txt`](env/pins.txt) | login node |
| [`upstream.py`](upstream.py) | Loads AnySplat without the VGGT-1B download; checks all checkpoint keys; reconstruct, render, upstream pose alignment | AnySplat venv |
| [`geometry.py`](geometry.py) | Umeyama Sim(3), pose errors, relative errors and AUC, K errors, depth errors, MuJoCo to OpenCV axes | both |
| [`splat_math.py`](splat_math.py) | NumPy 3DGS: covariance, Jacobian, projection, sorted alpha compositing | both |
| [`metrics.py`](metrics.py) | PSNR and SSIM from their definitions; LPIPS (VGG) | AnySplat venv |
| [`scenes.py`](scenes.py) | MuJoCo scenes of the X2 gate course with textures, camera paths, true K, poses, depth | pixi env `pora` |
| [`experiment.py`](experiment.py) | The N sweep on the scenes | AnySplat venv |
| [`fetch_eyeful.py`](fetch_eyeful.py), [`reproduce_vrnerf.py`](reproduce_vrnerf.py) | VR-NeRF subset and the Table 1 rows | AnySplat venv |
| [`gsplat_fit.py`](gsplat_fit.py), [`compare_fit.py`](compare_fit.py) | Per-scene 3DGS and AnySplat post-optimization, PSNR against seconds | AnySplat venv |
| [`fit_bench.py`](fit_bench.py) | Views per second of the fit against the batch size and the processes per GPU; picks both | AnySplat venv |
| [`background.py`](background.py) | The background provider: images in, Gaussian scene out, renders at any pose; the bank | both |
| [`background_proof.py`](background_proof.py) | Gate-corner training with the bank against procedural backgrounds | pixi env `pora` |
| [`summarize.py`](summarize.py) | `results/summary.json` and the figures | AnySplat venv |

## 4. Prerequisites

| Need | Value |
|---|---|
| GPU | Compute capability 8.0 or higher (bfloat16). 27 GB of GPU memory for 64 views (section 7.8) |
| Disk | 2.8 GB weights, 0.4 GB VR-NeRF subset, 3.6 GB scenes (112 scenes, 80 views), 5 GB venv, in `$IMV_DATA/anysplat` |
| Internet | Only for `install_env.sh` and `fetch_eyeful.py`. The Slurm job runs with `HF_HUB_OFFLINE=1` |
| Upstream | `git clone https://github.com/Sage-PhysicalAI/AnySplat third_party/AnySplat`, then `git -C third_party/AnySplat checkout 5f5e208` |
| No account | No Hugging Face login, no terms to accept. The job never downloads `facebook/VGGT-1B` (CC BY-NC 4.0) |

## 5. Quickstart

Run from the repository root:

```bash
# 1. Upstream code, environment, weights and data, one time (internet)
git clone https://github.com/Sage-PhysicalAI/AnySplat third_party/AnySplat
git -C third_party/AnySplat checkout 5f5e208
bash integrations/anysplat/install_env.sh
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$IMV_DATA/anysplat/venv/bin/python" -m integrations.anysplat.fetch_eyeful --out "$IMV_DATA/anysplat/eyeful"

# 2. CPU tests (seconds)
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$IMV_DATA/anysplat/venv/bin/python" -m pytest -q integrations/anysplat/tests

# 3. A small run of all stages (minutes)
tools/submit.sh --time=0-01:00:00 --export=ALL,SMOKE=1,RUN=smoke slurms/anysplat.sh

# 4. The default run: VR-NeRF rows, background banks, 56 scenes (job 26187647: 19 min on 4 x H200)
tools/submit.sh slurms/anysplat.sh

# 5. The run of sections 7 to 9: 112 scenes with 80 views, N up to 64, bench, fit, proof with 10 seeds
#    (job 26188120: 51 min on 4 x H200; it uses the banks of step 4)
tools/submit.sh --time=0-04:00:00 --export=ALL,STAGES="scenes tests bench experiment fit proof",VIEWS=80,SEEDS_SCN=16,\
N_EXP="2 4 8 16 32 64",P_EXP=3,FIT_BATCH=bench,PROOF_SEEDS=10,P_PROOF=5,SCENES_DIR=$IMV_DATA/anysplat/scenes80 slurms/anysplat.sh

# 6. Tables and figures: results/summary.json and figures/
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$IMV_DATA/anysplat/venv/bin/python" -m integrations.anysplat.summarize \
  --run "$IMV_DATA/anysplat/runs/JOB5" --vrnerf-run "$IMV_DATA/anysplat/runs/JOB4" --before-run "$IMV_DATA/anysplat/runs/JOB4"
```

In step 6, replace `JOB4` and `JOB5` with the job numbers that `tools/submit.sh` prints in steps 4 and 5.

## 6. Reproduction: the VR-NeRF rows of Table 1

### 6.1 Choice of benchmark

| Option | Status | Decision |
|---|---|---|
| VR-NeRF (Eyeful Tower), 4 scenes of the paper [L769] | MIT since 2026-03-11, public bucket, no sign-up | used |
| Mip-NeRF360, 4 scenes of the paper | the paper names only indoor scenes [L769] | not used: one open benchmark is enough |
| MatrixCity (Table 2) | large city renders | not used |
| RE10K and CO3Dv2 pose AUC (Table 4) | CO3D-v2 is also training data of AnySplat [L407] | not used: section 7 measures poses with exact ground truth |

### 6.2 Protocol

| Item | Paper | This lesson |
|---|---|---|
| Scenes | apartment, kitchen, raf_furnishedroom, workshop [L769] | same |
| 72 images | "either randomly or based on spatial distribution" [L771] | a random anchor image (seed 0, 1, 2). Only images within 45 degrees of its view direction count. Of these, the 72 nearest to its camera centre ([`fetch_eyeful.py`](fetch_eyeful.py)) |
| Image size | not given | `colmap/images_8` (undistorted, portrait, about 740 x 1121 pixels), then upstream preprocessing: shorter side 448, centre crop 448 x 448 |
| Dense 64 and 32 | 64 + 8 and 32 + 4 views; 1 in 8 test [L467, L771] | 64 + 8: the 72 sorted images, every 9th is a test view. 32 + 4: every second of the 72 images, then every 9th is a test view |
| Sparse 16 and 3 | 1 in 2 test [L771] | the 32 and the 6 nearest images, sorted; every second is a test view (16 + 16, 3 + 3) |
| Target poses | test-time alignment [L394-396] | upstream `src/eval_nvs.py:69-88`, re-implemented in `upstream.predict_extra_poses` |
| Metrics | PSNR, SSIM, LPIPS [L469-477] | same; SSIM and LPIPS settings of `src/evaluation/metrics.py` |
| Repeats | none stated | 3 view selections per scene; the interval is over the 4 scenes (t, n = 4) |

### 6.3 Results

Job 26187647, H200 NVL, one process per GPU. The interval is over the 4 scenes (t, n = 4).
The smoke job 26186766 gave the same 48 rows: the largest difference is 3e-6 dB PSNR.

| Setting | Context views | PSNR | Paper | SSIM | Paper | LPIPS | Paper | Forward s | Peak GB | Gaussians (M) |
|---|---|---|---|---|---|---|---|---|---|---|
| sparse3 | 3 | 16.62 [10.72, 22.52] | 20.63 | 0.695 [0.564, 0.826] | 0.738 | 0.347 [0.305, 0.388] | 0.339 | 0.12 | 4.5 | 0.5 |
| sparse16 | 16 | 22.46 [19.02, 25.90] | 22.32 | 0.777 [0.702, 0.851] | 0.784 | 0.269 [0.150, 0.388] | 0.304 | 0.44 | 8.9 | 2.4 |
| dense32 | 32 | 21.66 [19.56, 23.77] | 23.09 | 0.758 [0.683, 0.833] | 0.781 | 0.284 [0.219, 0.348] | 0.230 | 1.02 | 14.7 | 4.5 |
| dense64 | 64 | 23.59 [18.66, 28.52] | 22.13 | 0.781 [0.641, 0.922] | 0.779 | 0.268 [0.121, 0.415] | 0.250 | 2.79 | 26.2 | 7.9 |

PSNR per scene, mean over the 3 view selections:

| Setting | apartment | kitchen | raf_furnishedroom | workshop | Interval over the 12 selections |
|---|---|---|---|---|---|
| sparse3 | 15.70 | 16.28 | 12.82 | 21.70 | 16.62 [13.26, 19.99] |
| sparse16 | 24.38 | 22.37 | 23.61 | 19.46 | 22.46 [20.61, 24.31] |
| dense32 | 22.68 | 19.84 | 22.61 | 21.53 | 21.66 [19.59, 23.74] |
| dense64 | 26.26 | 23.35 | 25.43 | 19.32 | 23.59 [21.69, 25.49] |

Results:

1. All four paper PSNR values are in the 95 % intervals. So are all four SSIM values and all four LPIPS values.
2. The intervals are wide: 4 scenes, and the scenes differ by up to 9 dB (sparse3: raf 12.82, workshop 21.70).
   With 4 scenes, this lesson cannot confirm or reject a difference of 1 to 2 dB from the paper.
3. sparse3 is 4 dB under the paper value. Three views of a room leave most of the test view unseen.
   The paper does not say how it selects the 6 images [L771]. A different selection can change sparse3 a lot.
4. dense32 is under sparse16 here. In the paper, dense32 is the best row. The order of the rows is not stable with 4 scenes.

## 7. Ground truth: the MuJoCo gate course

### 7.1 Why MuJoCo

A real data set has poses from COLMAP and depth from a sensor. Both have errors of their own.
MuJoCo renders the course with a pinhole camera. So K, each pose and each depth value are exact.
Each error below is the error of AnySplat alone.

### 7.2 Scenes

[`scenes.py`](scenes.py) renders 80 views of 448 x 448 pixels per scene with MuJoCo 4.0.1 (EGL).

| Setting | Values |
|---|---|
| Course | X2 drone, three gates, Menagerie floor and sky, from `integrations/drone_mujoco/scene/course.py` |
| Camera paths | `orbit`: a ring of radius 2.6 to 3.4 m around the middle gate, fovy 60 degrees (f = 388 px). `flythrough`: 80 cameras along the track, x from -0.6 to -9.5 m. Yaw noise 12 degrees, fovy 90 degrees (f = 224 px) |
| Textures | `fine`: 30000 floor blobs of radius 3 to 27 cm, 2500 wall blobs. `coarse`: 1500 floor blobs of radius 16 to 80 cm, 250 wall blobs. `none`: the plain Menagerie checker floor |
| Shifted principal point | `orbit` + `fine`. Each image is a crop of a larger render, with f = 457.26 px. The principal point is (184, 248), not (224, 224): 46.65 px away |
| Seeds | 16 (0 to 15) per setting: 112 scenes. A seed sets the gate layout, the texture and the camera noise |
| Views | the 16 views with i % 5 == 2: held-out views. The N context views: evenly spaced over the other 64 views |
| N | 2, 4, 8, 16, 32, 64 context views |

The orbit path always has fovy 60 and the flythrough path always has fovy 90.
So the path and the field of view change together. Each result below shows their joint effect.

### 7.3 What the experiment measures

[`experiment.py`](experiment.py) runs one forward pass per scene and N, then measures:

| Quantity | Definition |
|---|---|
| Focal error | (f_pred - f_true) / f_true, mean over the context views |
| Principal-point error | distance of (cx, cy) from the true value, in pixels |
| Pose error after Sim(3) | Umeyama fit of the camera centres (N >= 3; for N = 2 the rotation mean and the centre distance). Then rotation error in degrees and ATE in metres |
| Pose error without Sim(3) | both trajectories in the frame of their first camera; centre error without scale, and with the best single scale |
| Relative pose | RRE, RTA, AUC@5/10/30 over all camera pairs (scale-free) |
| Depth | DPT depth of each context view against MuJoCo depth: AbsRel and delta1. Once with the Sim(3) scale, once with the per-image median scale |
| Held-out views, gt-pose | render at the true poses mapped by the Sim(3); with the mean predicted K and with the true K |
| Held-out views, upstream | AnySplat predicts the held-out poses from the images (`src/eval_nvs.py:69-88`) |
| Rendered depth | expected depth / alpha where alpha > 0.5, in metres via the Sim(3) scale |
| Time and memory | forward-pass seconds (CUDA synchronized), peak GPU memory, render milliseconds per view |

All results of sections 7.4 to 7.9 come from job 26188120: 112 scenes, 6 values of N, 672 forward passes.
Each cell is a mean over 16 seeds with a t interval. The rotation share has a Wilson interval.

### 7.4 Intrinsics

AnySplat predicts one field of view per image. The principal point is always the image centre (`pose_enc.py:119-125`).

Focal error in %, signed:

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | -2.5 [-5.9, 1.0] | -5.4 [-7.6, -3.2] | -6.3 [-6.9, -5.6] | -5.6 [-6.3, -4.9] | -4.9 [-5.4, -4.3] | -3.9 [-4.5, -3.3] |
| orbit, coarse | -3.8 [-7.5, -0.1] | -4.9 [-7.8, -2.0] | -5.8 [-6.8, -4.9] | -4.3 [-5.1, -3.4] | -3.1 [-4.1, -2.1] | -1.7 [-2.7, -0.7] |
| orbit, none | -2.1 [-4.2, 0.0] | -2.3 [-3.8, -0.7] | -2.9 [-4.0, -1.7] | -3.5 [-4.3, -2.6] | -3.0 [-3.7, -2.4] | -2.3 [-3.0, -1.7] |
| orbit, fine, shifted cx cy | -2.1 [-5.5, 1.3] | -2.5 [-6.0, 0.9] | -3.4 [-4.1, -2.7] | -2.4 [-3.3, -1.5] | -1.4 [-2.2, -0.6] | -0.2 [-1.0, 0.7] |
| flythrough, fine | 65.3 [52.8, 77.8] | 36.6 [29.9, 43.4] | 23.3 [20.2, 26.5] | 17.9 [15.6, 20.3] | 19.6 [18.2, 21.1] | 19.3 [18.0, 20.6] |
| flythrough, coarse | 60.1 [47.1, 73.1] | 31.2 [23.0, 39.5] | 23.4 [20.2, 26.6] | 21.4 [18.2, 24.5] | 24.8 [22.1, 27.5] | 25.4 [22.9, 27.9] |
| flythrough, none | 27.1 [22.8, 31.3] | 29.3 [26.9, 31.8] | 28.5 [26.5, 30.6] | 26.8 [25.2, 28.4] | 26.7 [25.4, 28.1] | 26.5 [25.3, 27.7] |

Results:

1. Orbit (fovy 60): AnySplat makes the focal length 2 to 6 % too short at all N.
2. Flythrough (fovy 90): AnySplat makes the focal length too long.
   With texture, the error falls from 60 to 65 % at N = 2 to 18 to 21 % at N = 16.
   From N = 16 to N = 64, it does not fall further. More views do not remove this bias.
3. Without texture, the flythrough error is 27 % at every N.
4. The principal-point error of the shifted scenes is 46.65 px at every N and seed. The model cannot move the principal point.

Comparison with a calibration target. The perception lesson calibrates the same MuJoCo camera with OpenCV (Zhang's method, checkerboard):

| Method | Input | Focal error | Source |
|---|---|---|---|
| OpenCV `calibrateCamera`, good views | 2 to 80 checkerboard images, 640 x 480, fovy 90 | median 0.02 to 0.30 % (20 repeats per count) | `integrations/drone_mujoco/perception/results/calibration.json` |
| OpenCV, only fronto-parallel views | 5 to 30 images | 154 to 274 % | same file |
| AnySplat, orbit | 2 to 64 images of the scene, no target | -1.7 to -6.3 % | this section |
| AnySplat, flythrough | 2 to 64 images of the scene, no target | +18 to +65 % | this section |

A calibration with a target and good views is at least 10 times more accurate.
AnySplat needs no target and no special views. Use it for K only when no calibration is possible.

### 7.5 Poses

Rotation error after Sim(3), in degrees:

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 1.86 [1.32, 2.39] | 2.16 [1.82, 2.50] | 1.61 [1.50, 1.71] | 1.66 [1.55, 1.76] | 1.64 [1.56, 1.73] | 1.64 [1.57, 1.71] |
| orbit, coarse | 1.78 [1.23, 2.34] | 1.92 [1.70, 2.14] | 1.55 [1.44, 1.66] | 1.58 [1.49, 1.68] | 1.62 [1.52, 1.71] | 1.64 [1.56, 1.72] |
| orbit, none | 3.94 [-1.32, 9.19] | 58.79 [22.40, 95.17] | 41.69 [10.09, 73.29] | 9.67 [3.93, 15.40] | 6.54 [2.74, 10.35] | 6.69 [2.73, 10.64] |
| orbit, fine, shifted cx cy | 2.77 [1.92, 3.61] | 9.96 [5.52, 14.41] | 6.59 [6.41, 6.76] | 6.65 [6.54, 6.77] | 6.66 [6.54, 6.79] | 6.64 [6.54, 6.74] |
| flythrough, fine | 13.27 [6.85, 19.69] | 35.55 [18.90, 52.19] | 9.15 [5.57, 12.72] | 5.04 [3.67, 6.41] | 3.83 [2.67, 4.98] | 2.94 [2.09, 3.80] |
| flythrough, coarse | 11.65 [6.03, 17.28] | 29.07 [17.44, 40.70] | 8.72 [5.66, 11.78] | 5.68 [3.73, 7.64] | 4.92 [3.46, 6.38] | 4.11 [3.03, 5.19] |
| flythrough, none | 6.99 [2.67, 11.32] | 62.80 [35.64, 89.95] | 37.17 [16.40, 57.95] | 23.83 [14.52, 33.14] | 19.16 [13.23, 25.09] | 14.89 [11.25, 18.53] |

Scenes with a rotation error under 5 degrees (Wilson interval):

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] |
| orbit, coarse | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] | 16/16 [0.81, 1.00] |
| orbit, none | 14/16 [0.64, 0.97] | 7/16 [0.23, 0.67] | 8/16 [0.28, 0.72] | 8/16 [0.28, 0.72] | 10/16 [0.39, 0.82] | 9/16 [0.33, 0.77] |
| orbit, fine, shifted cx cy | 15/16 [0.72, 0.99] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] |
| flythrough, fine | 5/16 [0.14, 0.56] | 1/16 [0.01, 0.28] | 7/16 [0.23, 0.67] | 9/16 [0.33, 0.77] | 12/16 [0.51, 0.90] | 14/16 [0.64, 0.97] |
| flythrough, coarse | 4/16 [0.10, 0.49] | 1/16 [0.01, 0.28] | 7/16 [0.23, 0.67] | 9/16 [0.33, 0.77] | 11/16 [0.44, 0.86] | 11/16 [0.44, 0.86] |
| flythrough, none | 10/16 [0.39, 0.82] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] | 0/16 [0.00, 0.19] | 1/16 [0.01, 0.28] |

ATE after Sim(3), in metres:

| Scene group | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|
| orbit, fine | 0.124 [0.087, 0.161] | 0.089 [0.074, 0.105] | 0.077 [0.068, 0.085] | 0.084 [0.077, 0.092] | 0.093 [0.086, 0.100] |
| orbit, coarse | 0.092 [0.069, 0.115] | 0.084 [0.068, 0.099] | 0.083 [0.071, 0.095] | 0.094 [0.084, 0.105] | 0.100 [0.089, 0.111] |
| orbit, none | 1.730 [0.690, 2.771] | 2.412 [0.608, 4.216] | 1.203 [0.522, 1.884] | 0.712 [0.260, 1.165] | 0.870 [0.350, 1.390] |
| orbit, fine, shifted cx cy | 0.441 [0.044, 0.838] | 0.140 [0.120, 0.160] | 0.133 [0.118, 0.149] | 0.141 [0.127, 0.155] | 0.146 [0.131, 0.161] |
| flythrough, fine | 1.337 [0.395, 2.279] | 0.475 [0.401, 0.550] | 0.401 [0.369, 0.432] | 0.390 [0.362, 0.417] | 0.371 [0.350, 0.392] |
| flythrough, coarse | 0.448 [0.360, 0.536] | 0.368 [0.304, 0.431] | 0.384 [0.341, 0.428] | 0.393 [0.351, 0.435] | 0.385 [0.350, 0.420] |
| flythrough, none | 2.303 [1.874, 2.732] | 1.851 [1.644, 2.058] | 1.547 [1.423, 1.671] | 1.421 [1.282, 1.559] | 1.173 [1.094, 1.252] |

Relative pose AUC@30 (scale-free, all camera pairs):

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 0.860 [0.811, 0.909] | 0.905 [0.888, 0.921] | 0.929 [0.924, 0.933] | 0.924 [0.918, 0.931] | 0.920 [0.914, 0.925] | 0.914 [0.909, 0.919] |
| orbit, coarse | 0.869 [0.833, 0.905] | 0.917 [0.903, 0.932] | 0.930 [0.923, 0.936] | 0.926 [0.919, 0.933] | 0.918 [0.911, 0.925] | 0.912 [0.906, 0.918] |
| orbit, none | 0.823 [0.698, 0.947] | 0.535 [0.338, 0.731] | 0.599 [0.431, 0.766] | 0.741 [0.631, 0.852] | 0.777 [0.677, 0.877] | 0.773 [0.674, 0.871] |
| orbit, fine, shifted cx cy | 0.800 [0.738, 0.862] | 0.707 [0.635, 0.778] | 0.777 [0.770, 0.784] | 0.780 [0.773, 0.787] | 0.778 [0.773, 0.784] | 0.775 [0.769, 0.781] |
| flythrough, fine | 0.096 [-0.040, 0.231] | 0.615 [0.533, 0.696] | 0.762 [0.729, 0.795] | 0.816 [0.801, 0.831] | 0.826 [0.814, 0.838] | 0.833 [0.822, 0.843] |
| flythrough, coarse | 0.206 [0.083, 0.330] | 0.697 [0.625, 0.768] | 0.775 [0.744, 0.807] | 0.794 [0.774, 0.814] | 0.784 [0.758, 0.811] | 0.789 [0.769, 0.810] |
| flythrough, none | 0.106 [0.003, 0.209] | 0.349 [0.281, 0.417] | 0.498 [0.454, 0.542] | 0.519 [0.494, 0.543] | 0.531 [0.493, 0.569] | 0.559 [0.530, 0.587] |

Results:

1. Orbit with texture: 1.6 to 2.2 degrees at all N. All 96 scene-N pairs of each group are under 5 degrees.
2. Without texture, the poses fail. The orbit has 7 to 10 of 16 scenes under 5 degrees for N = 4 to 64.
   The flythrough has 0 or 1 of 16 for N = 4 to 64.
3. Shifted principal point: 6.6 degrees at N >= 8, 0 of 16 scenes under 5 degrees.
   The model must keep cx, cy at the centre, so it turns the camera: atan(46.65 / 457.26) = 5.8 degrees.
4. Flythrough with texture: N = 4 is the worst N (1 of 16 under 5 degrees). The error falls with N, to 2.9 to 4.1 degrees at N = 64.
5. N = 2 is a special case: the Sim(3) has only two centres. Its rotation error is low and its ATE has no meaning (12 m for the flythrough).
6. The first predicted camera is 0.2 to 1.3 degrees from the identity (group means). The camera head predicts it; no code line sets it.

#### 7.5.1 Why the comparison needs a Sim(3)

Images fix a scene only up to a similarity. A similarity has 7 numbers: a rotation and a translation of the world (6), and a scale (1).
AnySplat puts its world near the first camera and uses its own unit.
The table compares the camera centres in three ways:

| Scene group | N | Frame of the first camera, no scale (m) | Frame of the first camera, best scale (m) | Sim(3), all cameras (m) | Sim(3) scale (AnySplat units per m) |
|---|---|---|---|---|---|
| orbit, fine | 8 | 3.47 [3.31, 3.64] | 0.16 [0.15, 0.17] | 0.089 [0.074, 0.105] | 0.198 [0.190, 0.206] |
| orbit, fine | 32 | 3.60 [3.43, 3.77] | 0.15 [0.14, 0.16] | 0.084 [0.077, 0.092] | 0.203 [0.196, 0.210] |
| orbit, coarse | 8 | 3.43 [3.27, 3.60] | 0.15 [0.14, 0.16] | 0.084 [0.068, 0.099] | 0.207 [0.198, 0.216] |
| orbit, coarse | 32 | 3.56 [3.39, 3.72] | 0.15 [0.14, 0.16] | 0.094 [0.084, 0.105] | 0.213 [0.205, 0.222] |
| flythrough, fine | 8 | 4.76 [4.74, 4.77] | 0.55 [0.48, 0.62] | 0.475 [0.401, 0.550] | 0.102 [0.099, 0.105] |
| flythrough, fine | 32 | 4.60 [4.59, 4.61] | 0.48 [0.45, 0.51] | 0.390 [0.362, 0.417] | 0.106 [0.104, 0.107] |
| flythrough, coarse | 8 | 4.75 [4.74, 4.77] | 0.47 [0.40, 0.53] | 0.368 [0.304, 0.431] | 0.104 [0.102, 0.106] |
| flythrough, coarse | 32 | 4.62 [4.61, 4.64] | 0.48 [0.44, 0.52] | 0.393 [0.351, 0.435] | 0.103 [0.101, 0.106] |

Results:

1. Without a scale, the error is 3.4 to 4.8 m. This is the size of the trajectory, not an error of the model.
2. One scale factor brings the orbit error to 0.15 m. The full Sim(3) brings it to 0.08 to 0.09 m.
   The first-camera frame puts all the pose error of camera 1 into each other camera. The Sim(3) spreads it over all cameras.
3. One AnySplat unit is about 5 m in the orbit (0.2 units per m). In the flythrough, it is about 10 m (0.1 units per m).
   The unit changes with the scene. A robot must get the metric scale from another sensor: odometry, a stereo baseline or a known object.

### 7.6 Depth

Depth AbsRel of the context views with the per-image median scale (shape only):

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 0.078 [0.056, 0.101] | 0.117 [0.105, 0.129] | 0.098 [0.091, 0.104] | 0.084 [0.078, 0.089] | 0.074 [0.069, 0.078] | 0.066 [0.062, 0.071] |
| orbit, coarse | 0.080 [0.061, 0.099] | 0.104 [0.091, 0.118] | 0.104 [0.099, 0.109] | 0.095 [0.090, 0.100] | 0.085 [0.080, 0.091] | 0.077 [0.071, 0.082] |
| orbit, none | 0.194 [0.139, 0.250] | 0.262 [0.231, 0.293] | 0.265 [0.233, 0.296] | 0.254 [0.224, 0.284] | 0.232 [0.202, 0.262] | 0.222 [0.189, 0.255] |
| orbit, fine, shifted cx cy | 0.092 [0.070, 0.113] | 0.129 [0.092, 0.165] | 0.098 [0.090, 0.106] | 0.082 [0.076, 0.089] | 0.074 [0.069, 0.079] | 0.067 [0.064, 0.071] |
| flythrough, fine | 0.255 [0.214, 0.295] | 0.125 [0.106, 0.144] | 0.095 [0.088, 0.102] | 0.090 [0.084, 0.096] | 0.091 [0.086, 0.097] | 0.090 [0.085, 0.095] |
| flythrough, coarse | 0.212 [0.182, 0.242] | 0.128 [0.111, 0.145] | 0.101 [0.093, 0.109] | 0.095 [0.088, 0.103] | 0.097 [0.089, 0.105] | 0.094 [0.088, 0.100] |
| flythrough, none | 0.176 [0.158, 0.195] | 0.186 [0.165, 0.208] | 0.161 [0.143, 0.180] | 0.157 [0.138, 0.176] | 0.142 [0.131, 0.153] | 0.137 [0.128, 0.145] |

Depth AbsRel with the scale of the Sim(3) of the cameras (shape and scale):

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 0.139 [0.111, 0.167] | 0.132 [0.119, 0.145] | 0.142 [0.133, 0.151] | 0.104 [0.096, 0.111] | 0.086 [0.080, 0.092] | 0.076 [0.070, 0.081] |
| orbit, coarse | 0.127 [0.103, 0.152] | 0.131 [0.116, 0.145] | 0.152 [0.144, 0.160] | 0.123 [0.116, 0.131] | 0.102 [0.094, 0.110] | 0.089 [0.081, 0.097] |
| orbit, none | 1.945 [-1.735, 5.625] | 0.709 [0.467, 0.950] | 0.825 [0.217, 1.432] | 0.418 [0.341, 0.496] | 0.336 [0.256, 0.415] | 0.325 [0.241, 0.409] |
| orbit, fine, shifted cx cy | 0.158 [0.129, 0.188] | 0.142 [0.103, 0.180] | 0.128 [0.117, 0.140] | 0.099 [0.090, 0.108] | 0.085 [0.077, 0.093] | 0.074 [0.067, 0.081] |
| flythrough, fine | 10.207 [3.495, 16.919] | 0.835 [0.462, 1.209] | 0.334 [0.281, 0.387] | 0.261 [0.227, 0.295] | 0.269 [0.242, 0.295] | 0.270 [0.246, 0.293] |
| flythrough, coarse | 4.224 [0.651, 7.798] | 0.419 [0.330, 0.508] | 0.304 [0.258, 0.350] | 0.303 [0.267, 0.338] | 0.346 [0.301, 0.390] | 0.361 [0.323, 0.399] |
| flythrough, none | 6.857 [4.651, 9.063] | 2.379 [1.908, 2.850] | 1.307 [1.081, 1.533] | 1.019 [0.891, 1.147] | 0.900 [0.764, 1.036] | 0.810 [0.729, 0.891] |

Results:

1. The shape of the depth is good with texture: AbsRel 0.07 to 0.10 at N >= 8, in both paths.
2. With the scale of the cameras, the flythrough AbsRel is 0.26 to 0.36: three times the shape error.
   The depth and the camera trajectory do not agree on one scale. Section 11, question 2, connects this to the focal error.
3. Without texture, the depth is worse (median-scale AbsRel 0.14 to 0.27), and the Sim(3) scale fails with the poses.

### 7.7 Held-out views

PSNR of the 16 held-out views, upstream protocol (AnySplat also predicts the held-out poses):

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 6.24 [6.10, 6.38] | 8.70 [8.34, 9.05] | 12.31 [12.02, 12.60] | 14.79 [14.46, 15.13] | 16.01 [15.68, 16.35] | 16.59 [16.42, 16.76] |
| orbit, coarse | 6.56 [6.38, 6.75] | 9.53 [9.15, 9.91] | 13.50 [13.26, 13.75] | 16.07 [15.75, 16.40] | 17.23 [16.91, 17.55] | 17.91 [17.65, 18.18] |
| orbit, none | 6.27 [5.69, 6.85] | 8.02 [6.64, 9.39] | 13.11 [11.30, 14.92] | 17.24 [15.26, 19.22] | 18.98 [17.48, 20.48] | 20.09 [18.84, 21.33] |
| orbit, fine, shifted cx cy | 6.12 [5.90, 6.35] | 7.94 [7.60, 8.28] | 11.18 [10.85, 11.51] | 13.25 [12.78, 13.72] | 14.33 [13.81, 14.86] | 14.90 [14.49, 15.30] |
| flythrough, fine | 7.27 [6.84, 7.69] | 9.64 [9.16, 10.13] | 11.96 [11.55, 12.38] | 13.56 [13.28, 13.84] | 14.78 [14.46, 15.11] | 15.29 [15.01, 15.56] |
| flythrough, coarse | 7.78 [7.39, 8.18] | 11.08 [10.66, 11.50] | 13.54 [13.10, 13.98] | 15.25 [14.70, 15.80] | 16.29 [15.94, 16.64] | 16.89 [16.49, 17.28] |
| flythrough, none | 10.95 [9.37, 12.54] | 15.12 [14.30, 15.93] | 17.25 [16.76, 17.74] | 19.46 [19.01, 19.92] | 20.64 [20.05, 21.22] | 21.69 [21.10, 22.29] |

LPIPS of the same views (lower is better):

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, fine | 0.794 [0.785, 0.803] | 0.645 [0.614, 0.675] | 0.456 [0.439, 0.473] | 0.349 [0.335, 0.363] | 0.303 [0.291, 0.316] | 0.283 [0.274, 0.293] |
| orbit, coarse | 0.760 [0.739, 0.781] | 0.573 [0.546, 0.601] | 0.412 [0.398, 0.425] | 0.317 [0.305, 0.328] | 0.278 [0.269, 0.288] | 0.260 [0.252, 0.269] |
| orbit, none | 0.646 [0.629, 0.662] | 0.581 [0.538, 0.624] | 0.513 [0.461, 0.565] | 0.438 [0.387, 0.490] | 0.421 [0.379, 0.464] | 0.407 [0.366, 0.448] |
| orbit, fine, shifted cx cy | 0.775 [0.754, 0.796] | 0.693 [0.661, 0.725] | 0.529 [0.510, 0.549] | 0.435 [0.413, 0.457] | 0.395 [0.373, 0.416] | 0.376 [0.358, 0.394] |
| flythrough, fine | 0.762 [0.751, 0.772] | 0.639 [0.601, 0.677] | 0.502 [0.478, 0.527] | 0.441 [0.425, 0.458] | 0.405 [0.388, 0.421] | 0.393 [0.381, 0.406] |
| flythrough, coarse | 0.755 [0.736, 0.774] | 0.552 [0.530, 0.575] | 0.422 [0.405, 0.440] | 0.361 [0.340, 0.382] | 0.325 [0.312, 0.339] | 0.312 [0.298, 0.327] |
| flythrough, none | 0.508 [0.475, 0.541] | 0.437 [0.420, 0.454] | 0.382 [0.363, 0.402] | 0.342 [0.325, 0.359] | 0.320 [0.303, 0.338] | 0.318 [0.299, 0.336] |

The gt-pose protocol and the intrinsics, N = 32:

| Scene group | Focal error (%) | gt-pose PSNR, predicted K | gt-pose PSNR, true K | Upstream PSNR |
|---|---|---|---|---|
| orbit, fine | -4.9 [-5.4, -4.3] | 10.19 [10.04, 10.34] | 9.86 [9.71, 10.01] | 16.01 [15.68, 16.35] |
| orbit, coarse | -3.1 [-4.1, -2.1] | 11.75 [11.47, 12.03] | 11.74 [11.49, 11.99] | 17.23 [16.91, 17.55] |
| orbit, none | -3.0 [-3.7, -2.4] | 17.87 [16.69, 19.06] | 17.67 [16.55, 18.80] | 18.98 [17.48, 20.48] |
| orbit, fine, shifted cx cy | -1.4 [-2.2, -0.6] | 8.26 [8.16, 8.36] | 9.58 [9.43, 9.74] | 14.33 [13.81, 14.86] |
| flythrough, fine | 19.6 [18.2, 21.1] | 10.50 [10.30, 10.70] | 9.70 [9.58, 9.81] | 14.78 [14.46, 15.11] |
| flythrough, coarse | 24.8 [22.1, 27.5] | 11.24 [10.83, 11.64] | 10.32 [10.04, 10.59] | 16.29 [15.94, 16.64] |
| flythrough, none | 26.7 [25.4, 28.1] | 17.17 [16.76, 17.57] | 16.01 [15.51, 16.50] | 20.64 [20.05, 21.22] |

PSNR of the context views, rendered again from the Gaussians:

| Scene group | N = 2 | N = 4 | N = 8 | N = 16 | N = 32 | N = 64 |
|---|---|---|---|---|---|---|
| orbit, coarse | 24.32 [23.87, 24.78] | 20.24 [19.84, 20.63] | 18.73 [18.50, 18.96] | 18.74 [18.51, 18.97] | 18.70 [18.47, 18.93] | 18.64 [18.41, 18.87] |
| flythrough, coarse | 22.23 [20.76, 23.69] | 23.22 [22.50, 23.94] | 20.54 [20.17, 20.92] | 19.84 [19.46, 20.23] | 18.71 [18.32, 19.10] | 18.14 [17.76, 18.51] |

![Held-out views](figures/heldout_examples.png)

The figure shows two held-out views of four scenes at N = 8, seed 0. Each triple is: truth, gt-pose render, upstream-protocol render.
The rows from the top: orbit fine, orbit coarse, flythrough coarse, orbit none.
In the last row, the pose estimate failed: rotation error 167 degrees after Sim(3). So the gt-pose render shows the wrong part of the scene.

Results:

1. More views give better held-out views. Orbit, coarse: 6.6 dB and LPIPS 0.76 at N = 2; 17.9 dB and 0.26 at N = 64.
2. The gain from N = 32 to N = 64 is small: 0.5 to 1.1 dB PSNR, 0.002 to 0.020 LPIPS.
3. On textured scenes, the gt-pose PSNR is 4 to 6 dB under the upstream PSNR.
   The true pose, mapped by the Sim(3), misses the AnySplat geometry by about the ATE (0.08 to 0.4 m).
   A fine texture that moves by a few pixels gives a low PSNR.
   The upstream protocol asks the model for the pose. That pose agrees with the geometry of the model.
   For this reason, the paper aligns the test poses at test time [L394-396].
4. In the flythrough, the predicted K gives a better gt-pose render than the true K (10.50 against 9.70 dB).
   The model made the Gaussians with the predicted K, so the predicted K agrees with them.
5. With the shifted principal point, the true K is better (9.58 against 8.26 dB).
   The true principal point is off-centre. The predicted principal point is always at the centre.
6. The context PSNR falls from 24.3 dB at N = 2 to 18.6 dB at N = 64 (orbit, coarse). The forward pass does not fit each view.
7. Without texture, the PSNR is the highest of all groups. But the LPIPS is worse than with coarse texture (section 11, question 5).

### 7.8 Cost

| N | Forward s, 1 process per GPU | Forward s, 3 processes per GPU | Peak GPU memory (GB) | Gaussians (M) | Render ms per view, 1 process |
|---|---|---|---|---|---|
| 2 | 0.07 to 0.17 | 0.23 to 0.39 | 4.2 | 0.15 to 0.35 | 0.6 to 15.0 |
| 4 | 0.11 to 0.12 | 0.27 to 0.48 | 5.2 | 0.46 to 0.73 | 1.4 to 3.0 |
| 8 | 0.20 to 0.22 | 0.59 to 0.70 | 6.8 | 0.95 to 1.45 | 3.2 to 6.0 |
| 16 | 0.43 to 0.64 | 1.00 to 1.36 | 9.2 to 9.3 | 1.86 to 2.80 | 4.7 to 11.9 |
| 32 | 1.01 to 1.10 | 2.54 to 3.05 | 15.0 to 15.1 | 3.43 to 5.25 | 8.4 to 15.3 |
| 64 | 2.79 (VR-NeRF dense64) | 6.50 to 8.85 | 26.5 to 26.7 | 6.09 to 10.01 | - |

Each range is the range of the 7 group means. The "1 process" columns come from job 26187647 (40-view scenes, N <= 32) and from section 6 (N = 64).
The other columns come from job 26188120. The three processes share one GPU, so each forward pass takes 2.5 to 3 times longer.
The peak memory and the Gaussian count do not depend on the number of processes.

Results:

1. The forward time grows faster than N. It is 0.20 s at N = 8, 1.0 s at N = 32 and 2.8 s at N = 64.
   Each of the 24 global attention blocks (`aggregator.py:108`) attends over all N x 1029 tokens. Their cost grows with N squared.
2. The memory grows about linearly: 4.2 GB at N = 2, 15 GB at N = 32, 26.6 GB at N = 64.
3. The scene keeps 0.08 to 0.17 M Gaussians per context view, from 0.2 M pixels per view (448 x 448). The voxelization merges the rest.

### 7.9 How the errors go together

Spearman rank correlation over the 112 scenes of each N, bootstrap interval (2000 draws):

| N | abs focal error and depth AbsRel (Sim(3) scale) | abs focal error and depth AbsRel (median scale) | abs focal error and rotation error | PSNR and LPIPS (upstream) |
|---|---|---|---|---|
| 2 | 0.63 [0.50, 0.72] | 0.53 [0.35, 0.66] | 0.54 [0.39, 0.65] | -0.49 [-0.64, -0.33] |
| 4 | 0.50 [0.34, 0.64] | -0.09 [-0.27, 0.10] | 0.38 [0.18, 0.53] | -0.89 [-0.92, -0.83] |
| 8 | 0.52 [0.32, 0.69] | -0.07 [-0.27, 0.14] | 0.23 [0.02, 0.42] | -0.87 [-0.92, -0.82] |
| 16 | 0.63 [0.48, 0.76] | 0.16 [-0.03, 0.35] | 0.28 [0.08, 0.45] | -0.65 [-0.76, -0.52] |
| 32 | 0.70 [0.57, 0.81] | 0.34 [0.16, 0.51] | 0.26 [0.05, 0.45] | -0.51 [-0.66, -0.34] |
| 64 | 0.74 [0.61, 0.83] | 0.42 [0.25, 0.58] | 0.23 [0.02, 0.41] | -0.46 [-0.61, -0.28] |

![MuJoCo sweep](figures/mujoco_sweep.png)

Results:

1. The focal error goes with the depth error that includes the scale: rho 0.50 to 0.74.
   At N = 4 to 16, it does not go with the shape error: rho -0.09 to 0.16.
2. PSNR and LPIPS agree on the order of the scenes only partly: rho -0.46 to -0.89.
3. These are correlations over a mix of scene groups. The camera path changes the focal error and the depth error together, so a correlation is not a cause.

## 8. Seconds per scene: AnySplat against per-scene gsplat

### 8.1 Protocol

[`compare_fit.py`](compare_fit.py) takes the 64 textured scenes: `fine` and `coarse`, both paths, 16 seeds.
It uses N = 8 and N = 32 context views. All three methods render the same 16 held-out views.

| Method | Start | Poses and K in the optimization | Steps |
|---|---|---|---|
| AnySplat | one forward pass | the held-out cameras: true poses mapped by the Sim(3) of the context cameras. True K | none |
| AnySplat + post-optimization | the AnySplat Gaussians | the true context poses mapped by the Sim(3), true K, both fixed | 2000 views. Learning rates of the paper [L403]: means 1.6e-4, scales 5e-3, rotations 1e-3, opacities 5e-2, colour 2.5e-3. No densification |
| Per-scene 3DGS (gsplat 1.4.0) | 300000 points from the true depth of the context views. No sky points | true poses, true K | 7000 views. gsplat defaults, `DefaultStrategy` densification. Loss 0.8 L1 + 0.2 (1 - SSIM) |

The paper also optimizes the camera poses in its post-optimization [L403]. This lesson keeps them fixed.

The per-scene baseline has privileged inputs: true poses and true depth. A robot in simulation has both.
On a real robot, poses come from odometry or SLAM and depth from a sensor, with errors of their own.

The time is the optimization time only (CUDA synchronized), without the evaluations.
"Views" counts the images that the optimization has seen. A step with batch B sees B views.

### 8.2 Batch size and processes per GPU

The first full run (job 26187647) used one view per step and one fit process per GPU.
The GPUs showed 86 to 99 % utilization, but only 9.8 to 10.5 GB mean memory of 140 GB.
We stopped the fit stage after 8 fits and measured the alternatives.
[`fit_bench.py`](fit_bench.py) measures the views per second on one scene: `orbit_coarse_s0`, N = 32, 2000 views, densification on.
Job 26188120 ran it on GPU 0 before the other stages:

| Views per step B | Fit processes on the GPU | Views per second, all processes | Peak memory per process (GB) |
|---|---|---|---|
| 1 | 1 | 117.4 | 0.86 |
| 2 | 1 | 194.8 | 1.08 |
| 4 | 1 | 240.8 | 1.46 |
| 8 | 1 | 271.7 | 2.36 |
| 8 | 1, second run | 255.5 | 2.36 |
| 8 | 2 | 241.2 | 2.36 |
| 8 | 4 | 246.4 | 2.37 |
| 8 | 8 | 250.1 | 2.37 |

Each row is one run. The two runs at B = 8 with one process differ by 6 %. Use 6 % as the run-to-run spread.

Results:

1. B = 8 gives 2.3 times the views per second of B = 1: 272 against 117.
2. More processes on the same GPU give no more views per second.
   2, 4 and 8 processes give 241 to 250 views per second in total. One process gives 256 to 272.
   One process keeps the GPU busy. The scene is small: 448 x 448 images and 0.43 M Gaussians need 2.4 GB at B = 8.
3. B = 8 is the largest batch of this lesson. The gsplat batch rule sets beta1 = 1 - 0.1 B for Adam.
   AnySplat has a copy of this rule in `src/post_opt/simple_trainer.py:410-423`. Its own comment says: beta1 is zero at B = 10.
   A larger batch needs a different optimizer rule.

The rule in `fit_bench.py choose` took B = 8 and one process per GPU from these numbers.

The table gives GPU memory and throughput before and after the change. The values come from the `nvidia-smi` log of each job: 30 s samples, 4 GPUs.

| Stage | Job | Setting | Work | Stage time per GPU (s) | Throughput | GPU utilization | Memory, mean (GB) | Memory, max (GB) | Samples per GPU |
|---|---|---|---|---|---|---|---|---|---|
| experiment | 26187647 | 1 process per GPU | 280 forward passes, 3472 context views | 164 to 165 | 21.0 context views per s, node | 24 to 75 % | 10.4 to 11.9 | 16.2 to 17.0 | 5 |
| experiment | 26188120 | 3 processes per GPU | 672 forward passes, 14112 context views | 512 to 571 | 24.7 context views per s, node | 81 to 99 % | 43.9 to 53.6 | 76.6 to 82.3 | 16 to 18 |
| fit | 26187647 | B = 1, 1 process per GPU | 8 fits, then stopped | 260 | gsplat 105.6 [99.4, 111.8] views per s | 86 to 99 % | 9.8 to 10.5 | 14.9 to 15.0 | 8 |
| fit | 26188120 | B = 8, 1 process per GPU | 128 fits | 1747 to 1788 | gsplat 271.8 [265.7, 277.8] views per s | 85 to 89 % | 17.4 to 19.4 | 43.8 to 47.4 | 58 to 60 |
| proof | 26187647 | 1 process per GPU | 6 trainings | 69 to 130 | 69 to 70 s per training | 58 to 96 % | 4.7 to 7.5 | 9.7 to 9.9 | 5 |
| proof | 26188120 | 5 processes per GPU | 20 trainings | 351 to 383 | 5 trainings per GPU in 351 to 383 s | 92 to 100 % | 30.9 to 34.3 | 34.5 | 11 to 13 |

The memory is the `nvidia-smi` value: it includes the cache of the PyTorch allocator. Each GPU has 140 GB.
The fit throughput is a mean over the fits, with a t interval. The other throughput values are single values of the stage.

Results:

1. Experiment: 3 processes per GPU raise the mean memory from about 11 GB to 44 to 54 GB.
   The peak rises to 77 to 82 GB, 55 to 59 % of the GPU.
   The context views per second rise by 18 %. The new run has more work per view: N = 64 and 16 held-out views in place of 8. So 18 % is a lower bound.
2. Fit: B = 8 gives 2.6 times the gsplat views per second (105.6 to 271.8). The AnySplat post-optimization goes from 55.0 to 124.8 views per second.
   The fit memory stays at 17 to 19 GB mean. The scene is small, and more processes give no gain (table above).
3. Proof: 5 processes per GPU raise the mean memory from 5 to 8 GB to 31 to 34 GB. The utilization rises to 92 to 100 %.
   But the trainings per GPU and hour do not rise. 5 trainings together took 351 to 383 s. One after the other, they take 5 x 69 = 345 s.
   The ResNet-18 training at batch 64 already keeps the GPU busy.
4. Whole job: mean utilization 76.2 to 85.1 % per GPU in job 26188120, against 32.5 to 69.4 % in job 26187647.
5. In these stages, more memory does not give more work per second: the GPUs are compute-bound.

### 8.3 Results

Job 26188120: B = 8, one fit process per GPU. Each row has 16 scenes (16 seeds), with a t interval.
The seconds are optimization seconds, without the evaluations.

PSNR of the 16 held-out views (dB):

| Scene group | N | AnySplat forward (s) | AnySplat | gsplat start, 0 s | AnySplat + post-opt, 2000 views | gsplat, 2000 views | gsplat, 7000 views |
|---|---|---|---|---|---|---|---|
| orbit, fine | 8 | 0.21 [0.19, 0.23] | 9.53 [9.39, 9.66] | 11.51 [11.26, 11.75] | 13.57 [13.42, 13.72] in 11.8 s | 20.44 [19.71, 21.17] in 5.4 s | 20.08 [19.37, 20.78] in 21.7 s |
| orbit, fine | 32 | 1.04 [1.00, 1.09] | 9.89 [9.75, 10.03] | 10.45 [10.23, 10.67] | 21.10 [20.49, 21.72] in 26.8 s | 27.10 [26.32, 27.89] in 7.0 s | 28.72 [27.77, 29.68] in 27.0 s |
| orbit, coarse | 8 | 0.21 [0.20, 0.22] | 10.98 [10.82, 11.13] | 12.01 [11.73, 12.29] | 15.57 [15.31, 15.83] in 12.4 s | 21.01 [20.28, 21.73] in 5.5 s | 20.67 [20.00, 21.34] in 21.3 s |
| orbit, coarse | 32 | 1.03 [1.02, 1.04] | 11.74 [11.51, 11.97] | 11.55 [11.25, 11.85] | 23.85 [23.05, 24.66] in 27.2 s | 27.89 [27.12, 28.66] in 7.3 s | 29.59 [28.58, 30.60] in 27.7 s |
| flythrough, fine | 8 | 0.20 [0.20, 0.20] | 9.07 [8.89, 9.26] | 10.70 [10.58, 10.82] | 12.22 [11.73, 12.71] in 10.5 s | 19.68 [19.11, 20.24] in 7.2 s | 18.46 [17.90, 19.02] in 26.5 s |
| flythrough, fine | 32 | 1.01 [1.01, 1.01] | 9.68 [9.57, 9.79] | 9.93 [9.83, 10.03] | 17.82 [17.13, 18.50] in 27.1 s | 25.28 [24.84, 25.71] in 7.9 s | 25.70 [25.17, 26.23] in 28.6 s |
| flythrough, coarse | 8 | 0.25 [0.21, 0.30] | 9.78 [9.46, 10.10] | 11.41 [11.25, 11.57] | 13.90 [13.24, 14.56] in 11.2 s | 20.96 [20.27, 21.65] in 7.2 s | 19.60 [18.84, 20.36] in 26.4 s |
| flythrough, coarse | 32 | 1.02 [1.00, 1.03] | 10.30 [10.03, 10.58] | 10.45 [10.30, 10.60] | 18.83 [18.14, 19.52] in 26.5 s | 27.01 [26.46, 27.57] in 8.3 s | 27.09 [26.44, 27.75] in 29.9 s |

LPIPS of the same views, and the size of the scenes:

| Scene group | N | AnySplat | AnySplat + post-opt | gsplat, 7000 views | Gaussians: AnySplat, gsplat at 7000 views (M) |
|---|---|---|---|---|---|
| orbit, fine | 8 | 0.645 [0.636, 0.654] | 0.413 [0.404, 0.421] | 0.112 [0.105, 0.119] | 1.32, 0.52 |
| orbit, fine | 32 | 0.606 [0.599, 0.614] | 0.186 [0.175, 0.197] | 0.040 [0.035, 0.045] | 4.16, 0.61 |
| orbit, coarse | 8 | 0.561 [0.551, 0.572] | 0.347 [0.335, 0.359] | 0.119 [0.112, 0.126] | 1.27, 0.41 |
| orbit, coarse | 32 | 0.511 [0.500, 0.522] | 0.151 [0.141, 0.160] | 0.044 [0.039, 0.049] | 3.95, 0.48 |
| flythrough, fine | 8 | 0.719 [0.705, 0.733] | 0.538 [0.509, 0.567] | 0.209 [0.198, 0.221] | 0.88, 0.44 |
| flythrough, fine | 32 | 0.683 [0.672, 0.693] | 0.304 [0.281, 0.326] | 0.097 [0.090, 0.105] | 2.78, 0.52 |
| flythrough, coarse | 8 | 0.674 [0.654, 0.694] | 0.487 [0.455, 0.519] | 0.202 [0.187, 0.216] | 0.88, 0.38 |
| flythrough, coarse | 32 | 0.643 [0.623, 0.663] | 0.307 [0.283, 0.330] | 0.090 [0.083, 0.097] | 2.62, 0.43 |

Results:

1. At N = 8, the gsplat start from true depth beats AnySplat before any step. It has 10.7 to 12.0 dB, AnySplat 9.1 to 11.0 dB.
   At N = 32, gsplat passes AnySplat after 0.15 to 0.46 s. In all 128 fits, gsplat passes AnySplat.
2. After 2000 views (5 to 8 s), gsplat has 19.7 to 21.0 dB at N = 8. At N = 32, it has 25.3 to 27.9 dB.
3. At N = 8, 7000 views give a lower PSNR than 2000 views in all four groups. An example: 18.46 against 19.68 dB.
   With 8 views, the fit learns the context views and loses on the held-out views.
4. The post-optimization adds 3 to 5 dB to AnySplat at N = 8, and 8 to 12 dB at N = 32.
   It stays 4 to 8 dB under gsplat at 2000 views.
5. AnySplat keeps 2 to 8 times more Gaussians than gsplat. At N = 32: 2.6 to 4.2 M against 0.4 to 0.6 M.
6. The AnySplat column uses the true poses, mapped by the Sim(3) (gt-pose protocol). The fit methods use the true poses too, so the comparison is fair.
   With its own poses (upstream protocol, section 7.7), AnySplat has 12.0 to 13.5 dB at N = 8. At N = 32, it has 14.8 to 17.2 dB.
   These values are also under gsplat at 2000 views.
7. Batch 8 against batch 1: the earlier job 26187647 fitted 8 scenes with B = 1. These were 40-view scenes (flythrough, coarse, 4 seeds).
   There, gsplat reached 16.1 to 21.0 dB at N = 8 and 24.8 to 29.4 dB at N = 32. The scenes differ, so this is no test of B.

### 8.4 What this means for a robot learning pipeline

1. In simulation, the true poses and the true depth are free. Then per-scene 3DGS is the better tool.
   Its start from true depth already has a higher held-out PSNR than the AnySplat forward pass at N = 8.
   At N = 32, it passes AnySplat after less than 0.5 s. It reaches 25.7 to 29.6 dB after 27 to 30 s.
2. AnySplat + post-optimization with fixed true poses stays under per-scene 3DGS for the same time.
   The AnySplat Gaussians sit where the predicted cameras put them. The Sim(3) of the cameras leaves 0.08 to 0.4 m of error (section 7.5).
   The paper also optimizes the poses in this stage [L403]. This lesson keeps them fixed.
3. Use AnySplat when no poses and no K exist. Examples: photos of a real room, a phone video, a new robot camera.
   Section 9 uses it so: 32 photos of a room give a 3D background in about 1 s.
4. Time per scene on one H200, without the evaluations: AnySplat at N = 32 takes 1.0 s. Per-scene 3DGS takes 27 to 30 s for 7000 views, or 7 to 8 s for 2000 views.
   Per-scene 3DGS also needs the poses and the depth. A real robot gets those from SLAM and a depth sensor.

For context, the splat lesson (`integrations/drone_mujoco/splat`, job 26187611) trained gsplat 1.5.3 on two Mip-NeRF360 scenes with COLMAP poses.
At 7000 steps, garden (1297 x 840 pixels, 161 views) took 88 s for 25.94 dB. Room (779 x 519 pixels, 272 views) took 46 s for 30.99 dB.
Those scenes have more and larger images than the MuJoCo scenes here.

## 9. AnySplat as a background provider for robot perception

### 9.1 The idea

The gate-corner network of the perception lesson learns from MuJoCo renders.
In these renders, the sky is a flat colour. A real camera sees rooms, people and machines behind the gate.
The perception lesson replaces the sky pixels with procedural images: gradients, polygons and lines.
AnySplat can give real backgrounds: a few photos of a room in, a 3D scene out, renders from new poses.
The renders have parallax and correct perspective, so they are not the same image each time.

<p align="center">
  <img src="assets/flow_int-anysplat-bank.png" alt="32 photos of a room (Eyeful Tower, MIT) go through one AnySplat forward pass, 1 s on an H200. The AnySplatScene holds the Gaussians and the predicted cameras. build_bank renders from random poses near the cameras (shift 0.15 x spread, turn up to 10 deg, roll up to 20 deg) and draws again when the mean alpha is under 0.9. bank.npz holds N images of 256 x 192. keypoint_data.build_split puts a bank image into the sky pixels (segment id -1), and train_keypoints.train learns the gate-corner heatmaps." width="920">
</p>

*Read from left to right: photos of a room become a 3D scene, the scene gives background images, and the backgrounds replace the sky of the training images.*

### 9.2 Protocol

| Item | Value |
|---|---|
| Network and training | the perception defaults (`train_keypoints.Config`): ImageNet-pretrained ResNet-18 encoder, 6000 steps, batch 64, AdamW, learning rate 1e-3, warm-up + cosine, full augmentation |
| Data | 16000 training and 1000 validation images per arm, 256 x 192 pixels, fovy 90 degrees (the drone front camera) |
| Arm `procedural` | `ProceduralBackground` of the perception lesson |
| Arm `anysplat` | `BankBackground` with 3000 renders of apartment, kitchen and raf_furnishedroom (32 views each) |
| Seeds | 10 per arm (0 to 9): the training seed of `train_keypoints.Config`. The images of each arm are the same for all seeds |
| Test sets | `test_procedural`: 2000 images. `test_anysplat_train`: 2000, training rooms, new poses. `test_anysplat_heldout`: 2000, the workshop room, which no arm saw. `course`: 1000, plain MuJoCo sky |
| Metric | mean corner error in pixels of the best-validation checkpoint. The t interval is over the 10 seeds. The difference has a Welch t interval |

The two bank test sets have the same gate poses and lights. The procedural test set has other poses:
`ProceduralBackground` draws more numbers from the shared random generator.

### 9.3 Results

Job 26188120, 10 seeds per arm. Mean corner error in pixels, t interval over the seeds:

| Training backgrounds | test_procedural | test_anysplat_train | test_anysplat_heldout | course |
|---|---|---|---|---|
| procedural (10 seeds) | 0.64 [0.63, 0.65] | 0.78 [0.76, 0.80] | 1.01 [0.96, 1.06] | 2.41 [2.22, 2.59] |
| anysplat (10 seeds) | 4.27 [3.94, 4.60] | 0.53 [0.53, 0.54] | 0.82 [0.78, 0.86] | 2.70 [2.52, 2.87] |
| anysplat minus procedural (Welch t) | +3.63 [3.30, 3.96] | -0.25 [-0.27, -0.23] | -0.19 [-0.25, -0.13] | +0.29 [0.06, 0.53] |

Results:

1. Real-room backgrounds help on real-room tests. On the workshop room, which no arm saw, the error falls by 0.19 px (1.01 to 0.82 px).
2. They hurt on procedural backgrounds: 4.27 px against 0.64 px. The AnySplat arm never saw lines and polygons behind the gate.
   Such shapes look like gate edges.
3. On the plain MuJoCo course, the AnySplat arm is worse by 0.29 px [0.06, 0.53].
4. With 3 seeds (job 26187647), the course difference was -0.08 [-0.83, 0.67] px: no decision. 10 seeds give an interval without zero.
5. All test sets are renders. The real-room backgrounds are AnySplat renders of photographed rooms.
6. With 5 trainings on one GPU, each training took 337 to 343 s. Alone, a training takes 69 to 70 s (job 26187647).

## 10. Edge note: the AnySplat encoder on a Jetson Orin

The table joins the H200 measurements with the published Jetson specifications.

| Item | Value | Source |
|---|---|---|
| Weights | 1,190,736,456. In bfloat16: 1.19e9 x 2 bytes = 2.38 GB | `upstream.py` `load_model`, job 26187647 |
| Peak GPU memory, 448 x 448, one process | 4.5 GB at 3 views, 8.9 GB at 16, 14.7 GB at 32, 26.2 GB at 64 | section 6.3 |
| Jetson AGX Orin 64GB | 2048-core Ampere GPU, 64 Tensor Cores, 2 x NVDLA v2, 64 GB LPDDR5 shared by CPU and GPU, 204.8 GB/s | [Jetson Orin page](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/) |
| Jetson Orin NX 16GB | 1024-core Ampere GPU, 32 Tensor Cores, 1 x NVDLA v2, 16 GB, 102.4 GB/s | same page |
| Compute capability of all Orin modules | 8.7: bfloat16 works (8.0 or higher) | [CUDA GPUs](https://developer.nvidia.com/cuda-gpus) |
| Memory bandwidth, H200 node of the runs | 4.8 TB/s per GPU | [H200 page](https://www.nvidia.com/en-us/data-center/h200/) |

What the documents say about a TensorRT engine of the encoder:

| Part of AnySplat | TensorRT path | Source |
|---|---|---|
| ViT-L attention (`F.scaled_dot_product_attention`, `vggt/layers/attention.py:61`) | ONNX `Attention` (4D Q, K, V), or MatMul + Softmax; both supported on the GPU | [onnx-tensorrt operators](https://github.com/onnx/onnx-tensorrt/blob/main/docs/operators.md) (TensorRT 11.5) |
| LayerNorm, GELU, MatMul | supported on the GPU | same |
| DPT heads: Conv, ConvTranspose, ReLU, Resize (linear) | supported on the GPU | same |
| Voxelization: `torch.unique` (`anysplat.py:296`) | ONNX `Unique`: not supported. The output size depends on the data | same |
| Voxelization: `scatter_max`, `scatter_add` | TensorRT supports `ScatterElements`. The voxel count still comes from `Unique` | same |
| gsplat rasterizer | custom CUDA; outside TensorRT; it must build for compute capability 8.7 | gsplat is a CUDA extension |
| DLA | Convolution, deconvolution, fully connected, activation, pooling, batch normalization. No MatrixMultiply or attention in the list. No dynamic shapes. Kernels up to 32 | [Working with DLA](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dla.html), [DLA restrictions](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/dla-layer-restrictions.html) |

Consequences, from the table:

1. The transformer and the heads can go into one TensorRT engine on the Orin GPU.
2. The voxelization and the rasterizer stay in PyTorch and CUDA, outside the engine.
3. The DLA cannot run the transformer. At most, the DPT convolutions could go to the DLA, with GPU fallback for the rest.
4. Memory: 16 views need 8.9 GB on the H200. An Orin NX 16GB shares its 16 GB with the CPU, so 16 views do not fit there. The AGX Orin 64GB has room for 64 views by memory.
5. Speed: the AGX Orin has 4 % of the memory bandwidth of one H200 (204.8 / 4800).

## 11. Interview questions, answered with the measurements

### 11.1 Why does the pose comparison need a Sim(3)?

Images fix a scene only up to a similarity: 3 numbers of rotation, 3 of translation, 1 of scale.
AnySplat puts its world near the first camera and uses its own unit. The ground truth uses the MuJoCo world and metres.
A comparison must first remove these 7 numbers. [`geometry.umeyama_sim3`](geometry.py) finds them by least squares over all camera centres.

| Comparison of the camera centres, orbit, coarse, N = 32 | Error (m) |
|---|---|
| no alignment of the scale | 3.56 [3.39, 3.72] |
| frame of the first camera, best single scale | 0.15 [0.14, 0.16] |
| Sim(3) over all cameras | 0.094 [0.084, 0.105] |

The 3.56 m is the size of the trajectory, not a model error.
The first-camera frame puts the error of camera 1 into all other cameras. The Sim(3) spreads the error over all cameras.
The Sim(3) scale is 0.2 units per metre in the orbit and 0.1 in the flythrough. A robot must get the metric scale from another source.

### 11.2 What does a focal-length error do to depth?

A sideways camera move b shifts a point at depth Z by f b / Z pixels. The images fix this pixel shift.
If the model uses f' = (1 + e) f, the same shift needs b' / Z' = (b / Z) / (1 + e).
So the depth is (1 + e) times too large against the camera motion. The shape of the depth map does not change.

The measurements agree, N = 32:

| Scene group | Focal error e | Depth AbsRel, median scale | Depth AbsRel, Sim(3) scale | Difference |
|---|---|---|---|---|
| orbit, fine | -4.9 % | 0.074 | 0.086 | 0.012 |
| orbit, coarse | -3.1 % | 0.085 | 0.102 | 0.017 |
| flythrough, fine | +19.6 % | 0.091 | 0.269 | 0.178 |
| flythrough, coarse | +24.8 % | 0.097 | 0.346 | 0.249 |

The median scale removes any scale error, so it shows the shape error only. The Sim(3) scale comes from the cameras.
The difference of the two grows with the focal error and is close to it in the flythrough.
Over the scenes, the focal error and the Sim(3)-scale AbsRel have a rank correlation of 0.50 to 0.74 (section 7.9).
The camera path also changes both values, so the table shows agreement, not proof.

### 11.3 Why do more views help, and when do they not help?

More views help where the problem is coverage:

| Quantity | Few views | Many views |
|---|---|---|
| Held-out PSNR, orbit, coarse | 6.56 dB at N = 2 | 17.91 dB at N = 64 |
| Held-out LPIPS, orbit, coarse | 0.760 at N = 2 | 0.260 at N = 64 |
| Rotation error, flythrough, fine | 35.6 degrees at N = 4 | 2.9 degrees at N = 64 |
| Scenes under 5 degrees, flythrough, fine | 1 of 16 at N = 4 | 14 of 16 at N = 64 |

More views do not help where the problem is a bias or missing information:

| Quantity | N = 16 | N = 64 | Cause |
|---|---|---|---|
| Focal error, flythrough, coarse | +21.4 % | +25.4 % | a bias of the model at fovy 90 |
| Rotation error, shifted principal point | 6.65 degrees | 6.64 degrees | the model keeps the principal point at the centre |
| Scenes under 5 degrees, flythrough, none | 0 of 16 | 1 of 16 | no texture, so nothing to match |
| Context-view PSNR, orbit, coarse | 18.74 dB | 18.64 dB | the forward pass does not fit each view |

More views also cost more. N = 8 needs 0.20 s and 6.6 GB. N = 64 needs 2.8 s and 26.2 GB (one process per GPU).
From N = 32 to N = 64, the held-out PSNR gains only 0.5 to 1.1 dB.

### 11.4 How does a 3D Gaussian become a 2D Gaussian in the image?

The perspective projection is not linear. The rasterizer makes it linear at the centre of each Gaussian:

1. W is the world-to-camera rotation. The covariance in the camera is W Sigma W^T.
2. J is the Jacobian of (x, y, z) -> (fx x / z, fy y / z) at the centre.
   Its rows are (fx/z, 0, -fx x/z^2) and (0, fy/z, -fy y/z^2).
3. The 2D covariance is Sigma' = J W Sigma W^T J^T + 0.3 I. The 0.3 px^2 keeps each 2D Gaussian at least about 0.55 px wide.

[`tests/test_splat_math.py:40-55`](tests/test_splat_math.py) samples 400000 points from a 3D Gaussian and projects each point exactly.
The covariance of the projected points equals Sigma' to 3 %.
[`tests/test_splat_math_gpu.py`](tests/test_splat_math_gpu.py) compares the NumPy rasterizer with gsplat 1.4.0.
J grows with f. So a focal error of +25 % makes each 2D Gaussian 25 % wider and taller in pixels.

### 11.5 What does PSNR miss that LPIPS sees?

PSNR is 10 log10(1 / MSE). It compares each pixel with the same pixel and ignores structure.
LPIPS compares deep VGG features. Features respond to edges and texture.

| N = 64, upstream protocol | PSNR (dB) | LPIPS | Scenes under 5 degrees |
|---|---|---|---|
| orbit, none (plain floor) | 20.09 [18.84, 21.33] | 0.407 [0.366, 0.448] | 9 of 16 |
| orbit, coarse (texture) | 17.91 [17.65, 18.18] | 0.260 [0.252, 0.269] | 16 of 16 |

PSNR ranks the plain scenes higher. A plain floor has few pixel differences, even when the geometry is wrong.
LPIPS ranks the textured scenes higher, and so does the pose accuracy.
A second case: the gt-pose renders shift a fine texture by a few pixels. The PSNR falls to 10 to 12 dB, although the scene is good (section 7.7).
Over all scenes, PSNR and LPIPS have a rank correlation of only -0.46 to -0.89 (section 7.9). Report both, and SSIM.

### 11.6 Why does AnySplat fix the principal point, and what does that cost?

The camera head predicts 9 numbers: translation (3), quaternion (4) and two fields of view (2).
The principal point is always the image centre (`pose_enc.py:119-125`). Most cameras have it near the centre.
With the principal point 46.65 px away from the centre:

| Quantity, N = 32 | Principal point at the centre (orbit, fine) | Principal point 46.65 px away |
|---|---|---|
| Rotation error | 1.64 [1.56, 1.73] degrees | 6.66 [6.54, 6.79] degrees |
| Scenes under 5 degrees | 16 of 16 | 0 of 16 |
| gt-pose PSNR, predicted K | 10.19 [10.04, 10.34] dB | 8.26 [8.16, 8.36] dB |

The model turns each camera to explain the offset. The angle of the offset is atan(46.65 / 457.26) = 5.8 degrees.
Before AnySplat, crop each image so that the principal point is at the centre. Calibrate the camera to know the principal point.

### 11.7 The GPU shows 98 % utilization but uses 7 % of its memory. What do you change?

This happened in job 26187647 (section 8.2). Utilization says that a kernel runs; it does not say how much work each kernel does.
The steps, each with a measurement:

1. Give each step more work. B = 8 views per step: 272 views per second, against 117 at B = 1.
2. Run more processes on one GPU, and measure. Here 2 to 8 fit processes gave no gain: one process is compute-bound.
3. Give the job more data: 112 scenes with 80 views, N up to 64, 10 seeds per proof arm.
4. Run more processes where each process waits for the CPU. The experiment ran 3 processes per GPU (section 8.2, GPU table).

The goal is the work per second, not the memory. A small scene does not need 140 GB.

### 11.8 Can AnySplat run on a Jetson Orin?

Section 10 gives the answer from documents. The transformer and the DPT heads can go into a TensorRT engine.
The voxelization (`torch.unique`) and the gsplat rasterizer stay outside the engine.
The DLA cannot run attention. 16 views need about 9 GB on the H200. The Orin NX 16GB shares its 16 GB with the CPU.

### 11.9 How does AnySplat fit into a ROS 2 graph?

The table is a design for such a node.

| Part | Choice |
|---|---|
| Input | `sensor_msgs/msg/Image` keyframes; a keyframe when the robot moved or turned enough |
| Run | one forward pass on a GPU host, after N keyframes |
| Output | `geometry_msgs/msg/PoseArray` (camera poses), `sensor_msgs/msg/PointCloud2` (Gaussian centres) |
| Scale | a Sim(3) to the odometry poses of the same keyframes (section 11.1); then the frames go to `tf2` |
| Check | compare the predicted focal length with `sensor_msgs/msg/CameraInfo`. Section 7.4 shows errors of 2 to 25 % |

## 12. Pitfalls and fixes

| Symptom | Diagnosis | Fix |
|---|---|---|
| `RuntimeError: Current CUDA Device does not support bfloat16` on a V100 | Upstream casts the aggregator to bfloat16 (`src/model/encoder/anysplat.py:135`). The V100 has compute capability 7.0 | The script asks for `A100\|L40S\|H100\|H200`. The CPU tests and the gsplat test run on any GPU |
| `KeyError: 'from_pretrained'` in `load_model` | `from_pretrained` comes from the Hugging Face mixin, not from the class dictionary of VGGT | `load_model` reads the attribute with `.get` and deletes the patch after the load |
| `ModuleNotFoundError: No module named 'setuptools'` at `import gsplat` | gsplat 1.4.0 imports `torch.utils.cpp_extension` at import time. uv venvs have no setuptools | `setuptools==69.5.1` in `env/requirements.in` |
| Sky points at 40 m in the per-scene gsplat start | held-out views see sky directions that no context view saw. The far points leave white holes | 18.6 dB against 22.7 dB after 1000 steps on one scene. The start has no sky points now |
| A job does not end after its last stage | a bare `wait` also waits for the `nvidia-smi -l 30` logger | `wait` on the stage process ids only |
| The job log said "cores: 4" on a 128-core node | `nproc` obeys `OMP_NUM_THREADS=4` | `OMP_NUM_THREADS= nproc` |
| The first predicted camera is not the identity | in a smoke run it was 2.6 degrees and 0.02 units from the identity. The camera head predicts it. No upstream line sets it (`anysplat.py:413-431`, `:566-575`). The paper fixes it only in its evaluation [L466] | the test checks "near the origin": under 10 degrees. The pose error without Sim(3) puts each trajectory into the frame of its own first camera |
| `test_own_render_matches_upstream_decoder`: a few pixels differ | maximum colour difference 0.077, median 1e-7. The own renderer inverted the poses in float64 with NumPy. Upstream inverts in float32 on the GPU. One float32 step in a camera can move a Gaussian over the 1/255 alpha cut-off | the own renderer now inverts like upstream (`decoder_splatting_cuda.py:66`). The test allows no more changed pixels than a 1-ulp change of K makes in the upstream renderer |
| `Warning, cannot find cuda-compiled version of RoPE2D` in each log | the CroCo module (`src/model/encoder/backbone/croco/pos_embed.py:110`) has an optional CUDA kernel. The venv does not build it | no effect: the VGGT aggregator uses its own `RotaryPositionEmbedding2D` (`vggt/models/aggregator.py:15`, `:75`) |
| Job 26187647 wrote no `tests.xml` | Slurm stores the batch script at submission. The `--junitxml` line came after the submission. Python files load at run time, so the new tests ran | job 26188040 ran the tests again and wrote the XML (37 passed). Job 26188120 also wrote it (39 passed) |
| Job 26187647: 3 GPUs waited 340 s for the proof data | the proof data stage ran on the CPU before the GPU stages | the data stage now runs in the background. The proof stage waits for its marker file |
| Job 26187647: the fit used 10 GB of 140 GB at 98 % utilization | one view per step and one process per GPU. `nvtop` showed it during the run | `fit_bench.py` and batched fits: job 26188120, section 8.2 |
| Proof test sets: the gate poses differ between the procedural set and the bank sets | the provider draws from the same random generator as the gate sampler. `ProceduralBackground` draws more numbers | stated in section 9.2. The two bank sets share all poses |
| Forward times of job 26188120 are 2.5 to 3 times longer than in job 26187647 | 3 processes share each GPU | section 7.8 gives both. The single-process times come from job 26187647 |

### Published files

| Repository | Content | Size |
|---|---|---|
| [`mujoco-flythroughs-depth-poses`](https://huggingface.co/datasets/anatolicvs/mujoco-flythroughs-depth-poses/tree/b41a382ba7eb388b4c8ae88c1df78454bc5aca6c) | Fly-throughs with exact depth and camera poses | 3.8 GB |

Each link points to one fixed commit. Download it, then check the SHA-256 of each file:

```bash
hf download anatolicvs/mujoco-flythroughs-depth-poses --repo-type dataset --revision b41a382ba7eb388b4c8ae88c1df78454bc5aca6c \
  --local-dir mujoco_flythroughs_depth_poses
pixi run --frozen -e publish python tools/hf_backup.py verify mujoco_flythroughs_depth_poses
```

The check prints the number of files and `0 problems`.

## 13. API/Interface

### 13.1 Background provider

```python
from integrations.anysplat.background import AnySplatScene, BankBackground, build_bank, intrinsics_for_fov

scene = AnySplatScene.from_images(["a.jpg", "b.jpg", "c.jpg"])   # GPU, one forward pass
scene.save("scene.npz")                                          # Gaussians + predicted cameras + K
scene = AnySplatScene.load("scene.npz")                          # later: no AnySplat model needed
T = scene.sample_poses(rng, n=8, shift=0.15, max_rot_deg=10)     # (8, 4, 4) camera-to-world, OpenCV axes
K = intrinsics_for_fov(90.0, 256, 192)
rgb, depth, alpha = scene.render(T, K, 256, 192)                 # (8, 192, 256, 3) in 0..1; depth, alpha
bank = build_bank([scene], n=1000, width=256, height=192, fovy_deg=90.0)

provider = BankBackground("bank.npz")       # picklable; numpy only
img = provider(rng, 192, 256)               # uint8 (192, 256, 3): the keypoint_data.py provider signature
```

The command line builds a bank from image folders or from the VR-NeRF subset:

```bash
env -u PYTHONPATH PYTHONNOUSERSITE=1 "$IMV_DATA/anysplat/venv/bin/python" -m integrations.anysplat.background \
  --eyeful "$IMV_DATA/anysplat/eyeful" --scenes workshop --out "$IMV_DATA/anysplat/banks/bank_heldout.npz" --n 1000
```

### 13.2 Upstream wrapper

| Function | Input | Output |
|---|---|---|
| `upstream.load_model(device)` | | model, info (weights, key check, load seconds) |
| `upstream.preprocess(rgb)` | uint8 (H, W, 3) | tensor (3, 448, 448) in 0..1, and the 3 x 3 pixel map A with K_out = A K_in |
| `upstream.reconstruct(model, images)` | (V, 3, 448, 448) in 0..1 | `Reconstruction`: Gaussians, T_wc, K in pixels, depth, seconds, peak memory |
| `upstream.render(model, gaussians, T_wc, K, h, w)` | poses, K in pixels | colour, depth (sum of w_i z_i), alpha |
| `upstream.predict_extra_poses(model, ctx, tgt, T_ctx)` | context and target images | target T_wc and K, scale factor (upstream protocol) |

### 13.3 Per-scene fit and its throughput

```python
from integrations.anysplat import gsplat_fit as GF

init = GF.init_from_depth(rgb, depth, T_wc, K)        # (V, 3, H, W) in 0..1, metres, camera-to-world, 3 x 3
hist = GF.fit(init, imgs, T_wc, K, eval_fn, 7000, [0, 1000, 7000], densify=True, batch=8)
# hist[i]: step (views seen), opt_step, batch, fit_seconds, n_gaussians, peak_mem_gb, and the eval_fn values
```

`batch` is the number of views per Adam step, 1 to 8. The learning rates grow with sqrt(batch); the step count falls by 1/batch.

```bash
python -m integrations.anysplat.fit_bench run --scene F.npz --n 32 --batch 8 --views 2000 --out DIR
python -m integrations.anysplat.fit_bench choose --dir DIR      # writes DIR/bench.json: batch, procs_per_gpu
```

### 13.4 Slurm settings

| Variable | Default | Meaning |
|---|---|---|
| `STAGES` | `scenes tests bank experiment vrnerf fit proof` | the stages to run; `bench` is the eighth stage |
| `RUN` | the job id | folder `$IMV_DATA/anysplat/runs/RUN` |
| `SMOKE` | 0 | 1: one seed, N = 2 and 8, short fits, 200 images per proof split |
| `VIEWS`, `SEEDS_SCN` | 40, 8 | cameras per scene, seeds per scene setting |
| `N_EXP`, `P_EXP` | `2 4 8 16 32`, 1 | context views of the experiment, experiment processes per GPU |
| `FIT_BATCH`, `FIT_PROCS` | 1, 1 | views per fit step and fit processes per GPU; `FIT_BATCH=bench` takes both from the bench stage |
| `PROOF_SEEDS`, `P_PROOF` | 3, 1 | seeds per proof arm, proof processes per GPU |
| `SCENES_DIR`, `BANKS`, `PROOF_DATA` | `$IMV_DATA/anysplat/{scenes,banks,proof_data}` | input and cache folders |

The results of this README come from this call (job 26188120):

```bash
tools/submit.sh --time=0-04:00:00 --export=ALL,STAGES="scenes tests bench experiment fit proof",VIEWS=80,SEEDS_SCN=16,\
N_EXP="2 4 8 16 32 64",P_EXP=3,FIT_BATCH=bench,PROOF_SEEDS=10,P_PROOF=5,SCENES_DIR=$IMV_DATA/anysplat/scenes80 slurms/anysplat.sh
```

The VR-NeRF rows and the background banks come from job 26187647 (`tools/submit.sh slurms/anysplat.sh`).

## 14. Verification

| Check | Result | Source |
|---|---|---|
| pytest on an H200, all tests | 39 passed | job 26188120, `tests.xml` |
| Own renderer against the upstream decoder, same Gaussians and cameras | 8.7e-6 of the pixels differ by more than 1e-3. Max 0.0028, median 1.8e-7 | job 26188120, `tests.xml` properties |
| Upstream renderer against itself with K changed by 1 ulp | 9.6e-5 of the pixels differ by more than 1e-3. Max 0.0038 | same |
| First predicted camera, `orbit_tex_s0`, views 0, 6, 12, 18 | 2.2 degrees from the identity. Centre at 0.022 x the camera spread | same |
| Principal point of the prediction | exactly 224, 224 at 448 x 448 | `test_principal_point_is_centre_and_first_camera_near_origin` |
| Checkpoint keys | 0 missing, 0 unexpected; 1,190,736,456 weights | `results/summary.json` `model` |
| Same input, two jobs | VR-NeRF: 48 rows of jobs 26186766 and 26187647, largest difference 3e-6 dB PSNR | section 6.3 |
| pytest without a GPU | 31 passed, 3 skipped (the GPU tests) | `pytest -q integrations/anysplat/tests` |

The own renderer differs from upstream less than a 1-ulp change of K changes upstream itself.

## 15. What is from upstream and what is ours

| Part | Origin |
|---|---|
| AnySplat model, decoder, pose encoding, evaluation code | upstream `5f5e208`, imported at run time, unchanged |
| The VGGT-1B download in the constructor | an empty VGGT replaces it at run time. All weights come from the AnySplat checkpoint. Key check: 0 missing, 0 unexpected |
| Test-time pose alignment | re-implemented in `upstream.predict_extra_poses`, after `src/eval_nvs.py:69-88` |
| Metrics | own code: PSNR and SSIM from the definitions (SSIM equals scikit-image to 1e-6, test); LPIPS from the `lpips` package |
| Scenes, camera paths, textures | own code on the X2 course of `integrations/drone_mujoco/scene/course.py` |
| Sim(3), pose AUC, K and depth errors | own code; AUC equals the upstream histogram definition (test) |
| NumPy rasterizer | own code after gsplat 1.4.0 (`csrc/rasterize_to_pixels_fwd.cu`); test against gsplat |
| Per-scene gsplat fit | own code on gsplat 1.4.0 `rasterization` and `DefaultStrategy`. The batch rule for Adam follows gsplat `simple_trainer.py` (copy in AnySplat `src/post_opt/simple_trainer.py:410-423`) |
| Background provider, bank, proof | own code; the proof calls the perception lesson (`keypoint_data.py`, `train_keypoints.py`) unchanged |

## 16. Licenses

| Part | License | Published here? | Source |
|---|---|---|---|
| Own code of this folder | Apache-2.0 (repository `LICENSE`) | yes | repository root |
| AnySplat repository | MIT (root `LICENSE`) | no: linked at `5f5e208`, read at run time | `third_party/AnySplat/LICENSE` |
| 27 upstream files with Naver headers: CroCo, DUSt3R heads, `src/utils/*.py`, `vggt_dpt_gs_head.py` | CC BY-NC-SA 4.0 | no | file headers |
| `src/model/encoder/vggt/` (34 files, Meta headers point to the root license) | VGGT code: CC BY-NC 4.0 from 2025-03-16, "VGGT License" from 2025-07-29 | no | VGGT `LICENSE.txt` at commits `40eb1c5cf3` and `a1179fe98a` |
| `vggt/layers/*`, `src/post_opt/lib_bilagrid.py`, `src/utils/render.py` | Apache-2.0 | no | file headers |
| `src/model/transformer/*` | MIT | no | file headers |
| `src/misc/colmap_utils.py` (not imported for inference) | Inria: non-commercial research and evaluation | no | file header |
| `lhjiang/anysplat` weights | MIT label on the model card. The paper initializes the transformer and depth head from VGGT [L456, L764]; VGGT-1B is CC BY-NC 4.0 | no: downloaded at run time, never redistributed. Use only for non-commercial research | HF API `cardData.license`; paper |
| `facebook/VGGT-1B` | CC BY-NC 4.0 | not downloaded | HF API |
| `facebook/VGGT-1B-Commercial` | gated, manual approval | not used | HF API |
| gsplat 1.4.0 | Apache-2.0 | no (pip wheel) | gsplat repository |
| torch_scatter, xformers, lpips | MIT, BSD-3-Clause, BSD-2-Clause | no (pip) | package metadata |
| VGG-16 and ResNet-18 ImageNet weights (torchvision) | BSD-3-Clause (torchvision) | no (download at run time) | torchvision |
| Eyeful Tower (VR-NeRF) images | MIT since 2026-03-11 (CC BY-NC 4.0 before) | no: `fetch_eyeful.py` downloads them. No figure of this folder shows them | [EyefulTower README](https://github.com/facebookresearch/EyefulTower) |
| AnySplat training data (9 datasets [L407]) | not used. DL3DV has a gate on Hugging Face (automatic terms) | no | HF API |

## 17. Sources

| Source | Use |
|---|---|
| [arXiv 2505.23716 v2](https://arxiv.org/abs/2505.23716), LaTeX source | method, Table 1, Table 4, Table 5, settings |
| [AnySplat at `5f5e208`](https://github.com/Sage-PhysicalAI/AnySplat/tree/5f5e208) | code facts with file and line |
| [`lhjiang/anysplat` at `d2e8c34`](https://huggingface.co/lhjiang/anysplat/tree/d2e8c343672646041ad4ea518184968f94362f01) | weights, `config.json` (voxel size 0.002, `opacity_conf` false) |
| [gsplat 1.4.0](https://github.com/nerfstudio-project/gsplat/tree/v1.4.0) | rasterizer, `_torch_impl.py:105-118` (projection) |
| [EyefulTower](https://github.com/facebookresearch/EyefulTower) | data and license |
| [VGGT](https://github.com/facebookresearch/vggt) | code license history |
| Wang et al. 2004 (SSIM), Zhang et al. 2018 (LPIPS), Kerbl et al. 2023 (3DGS), Umeyama 1991 (Sim(3)) | metric and method definitions |
| NVIDIA Jetson Orin, CUDA GPUs, TensorRT DLA, onnx-tensorrt pages | section 10 |
