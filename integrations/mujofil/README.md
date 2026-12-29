# mujofil on the X2 Gate Course: Batched PBR Camera Frames in torch.cuda, Measured against mujoco.Renderer and the MuJoCo Warp Raycaster

mujofil renders N MuJoCo Warp worlds with the Filament PBR engine and hands the frames to torch on the GPU.
This lesson installs the released wheel and runs the self-contained checks of upstream.
Then it measures camera frames per second on the X2 gate course of the drone lessons.
It compares mujofil with `mujoco.Renderer` and with the MuJoCo Warp raycaster, for N = 1 to 2048 worlds.
It also fixes one bug: the stock batch class freezes a camera that rides on a moving body.

| Question | Answer on the X2 course (front camera, 128 x 128 px) | Evidence |
|---|---|---|
| Does mujofil run headless on an H200? | Yes: EGL and Vulkan both render; `mujofil-doctor` passes on H200 NVL and L40S | [`results/upstream_h200.json`](results/upstream_h200.json), [`results/upstream_l40s.json`](results/upstream_l40s.json) |
| Fastest camera frames | MuJoCo Warp raycaster: 116,987 frames/s (H200) and 153,726 frames/s (L40S) at N = 2048 | [`results/course_fps_h200.json`](results/course_fps_h200.json), [`results/course_fps_l40s.json`](results/course_fps_l40s.json) |
| mujofil, preset `train` | At most 1,689 frames/s (H200) and 2,233 frames/s (L40S). Flat from N = 64 on | Same files |
| `mujoco.Renderer` | 198 frames/s on the H200, 4,524 on the L40S (N = 2048). On the L40S it is twice as fast as mujofil on this course | Same files |
| Why is the H200 slow for rasterization? | Only two TPCs of a Hopper GPU run pixel shaders. The two 4096 x 4096 shadow maps of the course cost 95 % of a frame there | Section 7.3; NVIDIA H100 architecture whitepaper V1.02, p. 18 |

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [tau-intelligence/mujofil](https://github.com/tau-intelligence/mujofil/tree/339a0fa) at commit `339a0fa` (2026-06-27), cloned into `third_party/mujofil` (git-ignored) |
| Package | PyPI `mujofil` 0.2.6 (the same commit): one prebuilt wheel per CPython 3.10 to 3.13, `manylinux_2_34_x86_64`. Nothing is compiled |
| License | Apache-2.0, also the vendored Filament fork |
| Environment | uv venv in `$IMV_DATA/mujofil/venv`: mujofil 0.2.6, mujoco 3.9.0, mujoco-warp 3.9.0.1, warp 1.14.0, torch 2.4.1+cu124, gsplat 1.5.3 ([`env/pyproject.toml`](env/pyproject.toml), [`env/uv.lock`](env/uv.lock)) |
| Scene | The fixed, rotated X2 gate course of [`../drone_mujoco/scene/course.py`](../drone_mujoco/scene/course.py); the X2 front camera |
| Pipeline | [`slurms/mujofil_bench.sh`](../../slurms/mujofil_bench.sh): upstream checks and the course benchmark, all GPUs of one node |
| Results | [`results/`](results/): `upstream_TAG.json`, `course_fps_TAG.json` for each GPU type |

### 1.2 Stage map

<p align="center">
  <img src="assets/flow_int-mujofil-stages.png" alt="install.sh builds a uv venv from env/uv.lock and a copy of the upstream tree. upstream_check.py runs doctor, minimal_render, test_layered and 2 benchmarks on a GPU and writes results/upstream_TAG.json. bench_course.py renders the X2 course with 7 renderers, N = 1 to 2048 worlds, at 128 and 256 px on a GPU. It writes results/course_fps_TAG.json and gives the hybrid_pbr foreground to the splat lesson." width="650">
</p>

*Read from left to right: install.sh prepares both scripts, each script writes its results file, and the arrow under the lower row takes the course benchmark to the splat lesson.*

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/), from a test, or from a named Slurm job.
Each claim about mujofil names the file and the line at commit `339a0fa` (path relative to `third_party/mujofil`).

### 1.4 Runs

| Part | Result | Evidence |
|---|---|---|
| Install from the wheel | Ran; no compile step | [`install.sh`](install.sh), [`env/uv.lock`](env/uv.lock) |
| Upstream checks, 8 scripts | All exit 0 on H200 NVL (Slurm 26187672) and L40S (Slurm 26187676) | [`results/upstream_h200.json`](results/upstream_h200.json), [`results/upstream_l40s.json`](results/upstream_l40s.json) |
| Upstream regression gates of `HANDOFF.md` | Need the private asset folder of the upstream authors | Section 6 |
| Course benchmark, 7 renderers, N = 1 to 2048, 128 and 256 px | Ran on H200 NVL (799 s) and L40S (919 s) | [`results/course_fps_h200.json`](results/course_fps_h200.json), [`results/course_fps_l40s.json`](results/course_fps_l40s.json) |
| Cost of one `mujoco.Renderer` frame: shadows, shadow-map size, multisampling | Ran on H200 NVL (Slurm 26188066), L40S (Slurm 26188067), V100 (no job) | [`results/`](results/) `render_cost_*.json` |

## 2. Terms

| Term | Meaning in this lesson |
|---|---|
| world | One copy of the MuJoCo state. MuJoCo Warp steps N worlds in one call |
| host MjData | One CPU `mujoco.MjData` for each world. mujofil reads the poses of geoms and cameras from it |
| frame | One RGB image of one world from the X2 front camera |
| step | One physics step of N worlds plus one frame of each world, as a torch.cuda tensor |
| frames per second | N x steps / wall time |
| zero-copy | No pixel passes through the CPU. Copies from GPU memory to GPU memory still happen |
| preset | A named set of Filament render options (`QUALITY_PRESETS`) |
| backend | The graphics API under Filament: OpenGL through EGL (`gl`) or Vulkan (`vulkan`) |

## 3. Core Architecture

### 3.1 The path of a frame

<p align="center">
  <img src="assets/flow_int-mujofil-frame-path.png" alt="MuJoCo Warp steps N worlds on the GPU. geom_xpos and geom_xmat go to N host MjData through .numpy(), from the GPU to the CPU. A C++ loop over the worlds fills the SceneBridge, which folds the view of each world into the instance transforms. Filament draws all worlds in one instanced draw through EGL on one GPU. After one flushAndWait, CUDA-GL interop copies the images from device to device, and DLPack hands them to torch.cuda as one (N, H, W, 4) tensor." width="920">
</p>

*Read from left to right. The labels on the arrows name the call that moves the data; only the host MjData step leaves the GPU.*

| Step | Fact | Source |
|---|---|---|
| Pose input | `ParallelScene._sync_host` copies `geom_xpos` and `geom_xmat` of all worlds to the host MjData | `mujofil/__init__.py:1125-1135` |
| Camera input | The batch path reads `cam_xpos` and `cam_xmat` of each host MjData | `native/vendor/core/scene_bridge.cpp:932-933` |
| Draw | One shared projection; the view matrix of world w goes into the instance transforms of its geoms ("view folding") | `native/render_module.cpp:185-205` |
| Sync | One `flushAndWait` for the whole batch | `native/renderer_gl.cpp:545` |
| GL to CUDA | Each GL texture is registered with CUDA once; `cudaMemcpy2DFromArray` copies it, device to device | `native/renderer_gl.cpp:391-410`, `:566-577` |
| Vulkan to CUDA | Exportable memory (`OPAQUE_FD`), then `cudaImportExternalMemory`; the CUDA device matches the Vulkan device by UUID | `native/renderer_warp.cpp:216-223`, `:371-394` |
| Output | A DLPack capsule on `kDLCUDA`; torch flips the rows, because OpenGL starts at the bottom row | `native/render_module.cpp:239-244`, `mujofil/__init__.py:852-869` |

### 3.2 Presets

`QUALITY_PRESETS` (`mujofil/__init__.py:408-421`):

| Preset | SSAO | SSR | Shadows | MSAA | Use in this lesson |
|---|---|---|---|---|---|
| `eval` (= `high`) | Ultra | On | On | 4x | `mujofil_eval` |
| `train` | Off | Off | On | Off | `mujofil_train`, `mujofil_vulkan` |
| `medium` | High | Off | On | 4x | - |
| `fast` | Off | Off | On | 4x | - |
| `ultra` | Ultra | On | On | 8x, bloom | - |
| `raw` | Off | Off | Off | Off | Upstream check `minimal_raw_gl`, camera test |

### 3.3 Two traps and their fixes

| Trap | Effect | Fix in this lesson |
|---|---|---|
| Frozen egocentric camera | `_sync_host` copies geom poses only. The host `cam_xpos` keeps the first pose, so the X2 camera does not move with the X2 | [`course_scene.py`](course_scene.py) `EgoParallelScene` also copies `cam_xpos` and `cam_xmat`. `test_egocentric_camera_follows_the_drone` shows the bug and the fix |
| GPU choice on a node with several GPUs | The GL backend opens the first EGL device (`native/renderer_gl.cpp:72-93`); the Vulkan backend takes the first Vulkan device. `CUDA_VISIBLE_DEVICES` moves neither. With `CUDA_VISIBLE_DEVICES=1`, the GL backend stops: `GL renderer: cudaGraphicsGLRegisterImage: invalid device ordinal` | All mujofil runs use GPU 0. `mujoco.Renderer` takes its EGL device from `MUJOCO_EGL_DEVICE_ID`, an index into the EGL device list. That list can differ from the GPU list: a V100 node lists 3 EGL devices for 1 GPU. On the H200 and L40S nodes, EGL devices 0 to 3 are GPUs 0 to 3. [`egl_devices.py`](egl_devices.py) matches both lists by PCI address |

Without the second fix, every EGL renderer of a job uses GPU 0: mean use 89.8 % on GPU 0, below 0.2 % on GPUs 1-3.
The benchmark gives each renderer group its own GPU.

### 3.4 What mujofil does not give

| Missing | Effect | Source |
|---|---|---|
| Depth, segmentation, alpha | The splat lesson takes depth and masks from the MuJoCo Warp raycaster | Alpha is 255 in every pixel (own check) |
| Geom groups 3 and higher | Not drawn; the splat lesson uses this to hide the floor | `native/vendor/core/scene_bridge.cpp:180-182` |
| aarch64 (Jetson, Grace) and glibc < 2.34 | No wheel | `README.md:257-261` |
| mujoco 3.10 | The wheel reads MjModel at the struct offsets of mujoco 3.9; 3.10 crashes | `pyproject.toml:23-30` |

## 4. Prerequisites

| Need | Value |
|---|---|
| GPU and driver | NVIDIA, driver R525 or newer, with EGL (and Vulkan for the Vulkan backend) |
| OS | Linux x86_64, glibc 2.34 or newer |
| Tools | `pixi` (gives `uv`), `git` |
| Data folder | `$IMV_DATA` |
| Upstream tree | `third_party/mujofil` at commit `339a0fa`: `git clone https://github.com/tau-intelligence/mujofil third_party/mujofil && git -C third_party/mujofil checkout 339a0fa` |

## 5. Quickstart

Run each command in the root folder of the repository.

```bash
# 1. Environment and a copy of the upstream tree (internet), one time
bash integrations/mujofil/install.sh

# 2. Tests (about 10 s; the camera test needs a GPU with EGL)
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOFIL_QUIET=1 MUJOCO_GL=egl $IMV_DATA/mujofil/venv/bin/python -m pytest -q integrations/mujofil/tests

# 3. One benchmark cell on the local GPU
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOFIL_QUIET=1 MUJOCO_GL=egl $IMV_DATA/mujofil/venv/bin/python -m integrations.mujofil.bench_course --renderers mujofil_train mjwarp --res 128 --n 64

# 4. The full benchmark on a whole node, one job for each GPU type
sbatch slurms/mujofil_bench.sh
sbatch --constraint=L40S slurms/mujofil_bench.sh
```

Expected after step 2: `6 passed` with a GPU, `5 passed, 1 skipped` without.

## 6. Upstream checks

The six regression gates of upstream (`HANDOFF.md:137-147`) read scenes from a private asset folder of the authors.
One of them, `test_batch.py`, is not in the repository.
[`upstream_check.py`](upstream_check.py) runs the scripts that need only the repository.

| Check | H200 NVL | L40S | What it shows |
|---|---|---|---|
| `doctor` | Pass | Pass | GPU, driver, torch, EGL and Vulkan loaders; one render on each backend |
| `minimal_train_gl` (128 px, N = 32) | 2,362 frames/s | 3,065 frames/s | Upstream example, preset `train` |
| `minimal_eval_gl` | 319 frames/s | 893 frames/s | Preset `eval` |
| `minimal_raw_gl` | 4,741 frames/s | 2,755 frames/s | Preset `raw` |
| `minimal_train_vulkan` | 1,478 frames/s | 2,579 frames/s | Vulkan backend |
| `layered` | Pass, 16 of 16 worlds distinct | Pass | N worlds in one pass |
| `vs_mjwarp`, `bench_rl` | Exit 0 | Exit 0 | Upstream comparison with MuJoCo Warp and the RL benchmark run to the end |

Each number is one run of the upstream script, so it varies by some percent from run to run.

## 7. Frames per second on the X2 course

### 7.1 Method

| Renderer | What one step does |
|---|---|
| `mujofil_train` | MuJoCo Warp step (CUDA graph), `EgoParallelScene` render, preset `train`, GL backend |
| `mujofil_eval` | The same, preset `eval` (all effects on) |
| `mujofil_vulkan` | The same as `mujofil_train`, Vulkan backend |
| `mujoco` | MuJoCo Warp step; qpos to the host; `mj_kinematics` and one `mujoco.Renderer` frame per world; frames to the GPU |
| `mujoco_pool` | P = min(N, 28) worker processes. Each has CPU physics and one `mujoco.Renderer`. Frames go to shared memory, then to the GPU |
| `mjwarp` | MuJoCo Warp step and the MuJoCo Warp raycaster, RGB |
| `mjwarp_rgbd` | The same, RGB and depth (the foreground of the splat lesson) |

Each cell (renderer, resolution, N) runs in its own process: 3 warm-up steps, then 10 timed steps.
The X2 hovers; the drone poses spread along the course ([`course_scene.py`](course_scene.py) `drone_poses`).

Frames per second at 128 x 128 px (all N: [`results/course_fps_h200.json`](results/course_fps_h200.json), [`results/course_fps_l40s.json`](results/course_fps_l40s.json)):

| Renderer | H200, N = 1 | H200, N = 256 | H200, N = 2048 | L40S, N = 1 | L40S, N = 256 | L40S, N = 2048 |
|---|---|---|---|---|---|---|
| `mjwarp` | 2,828 | 83,087 | 116,987 | 4,186 | 121,973 | 153,726 |
| `mjwarp_rgbd` | 2,828 | 78,315 | 106,725 | 4,220 | 96,339 | 112,659 |
| `mujofil_train` | 478 | 1,675 | 1,603 | 423 | 1,649 | 2,233 |
| `mujofil_vulkan` | 590 | 1,533 | 1,443 | 602 | 1,511 | 1,590 |
| `mujofil_eval` | 404 | 1,180 | 960 | 321 | 747 | 1,123 |
| `mujoco` | 174 | 197 | 198 | 1,158 | 4,462 | 4,524 |
| `mujoco_pool` | 185 | 179 | 181 | 1,533 | 4,881 | 4,947 |

| 256 x 256 px, N = 2048 | `mjwarp` | `mujofil_train` | `mujoco` |
|---|---|---|---|
| H200 | 34,664 | 1,552 | 194 |
| L40S | 44,429 | 2,190 | 3,487 |

| Finding | Evidence |
|---|---|
| At N = 2048 the raycaster gives 69 to 73 times the frames of mujofil. It has no PBR, no shadows and no headlight | Table above; mujoco_warp `render.py:820-862` |
| mujofil stops scaling at N = 64 on both GPUs | `mujofil_train` 1,612 (H200) and 2,143 (L40S) at N = 64 |
| On the L40S, `mujoco.Renderer` with a CPU loop is twice as fast as mujofil on this course. Upstream reports the opposite on its scene: 1.27 to 2.12 times in favor of mujofil (RTX 4060 Laptop, `README.md:62-71`) | Table above. The scenes differ |
| The process pool gives no gain on one GPU: the GPU, not the CPU, limits `mujoco.Renderer` | `mujoco_pool` with 28 processes against `mujoco` with one process |
| Two cells are outliers. L40S: `mjwarp_rgbd` at N = 1024 (45,949). H200: `mujofil_train` at 256 px, N = 256 (818) | One run of 10 steps per cell |

### 7.3 Why `mujoco.Renderer` is slow on the H200

[`render_cost.py`](render_cost.py) times one world, render only, and switches the costs off one by one.
The table gives the median over the 4 GPUs of each node, at 128 x 128 px ([`results/`](results/) `render_cost_*.json`).

| GPU | Course model | Shadow map 1024 | No shadows | No multisampling | No shadows, no multisampling |
|---|---|---|---|---|---|
| H200 NVL | 201 | 1,282 | 4,026 | 203 | 4,979 |
| L40S | 4,269 | 4,868 | 9,109 | 4,740 | 11,738 |
| V100 (login node, 1 GPU) | 1,619 | 2,230 | 4,150 | 1,746 | 5,643 |

The course has two lights that cast shadows, with a 4096 x 4096 shadow map each.
On the H200, these two depth passes take 95 % of a frame. Without shadows, the H200 renders as fast as a V100.
The NVIDIA whitepaper gives the reason: only two TPCs of an H100 run vertex, geometry and pixel shaders (V1.02, p. 18).
The H200 has the same Hopper chip.
CUDA work (the raycaster, gsplat) uses all SMs and does not have this limit.

## 8. What it means for the drone lessons

| Need of the drone lessons | Recommendation |
|---|---|
| Pixel RL at large N | The MuJoCo Warp raycaster: more than 100,000 frames/s on one GPU. Add the camera headlight of [`../drone_mujoco/splat/foreground.py`](../drone_mujoco/splat/foreground.py), because the raycaster has none |
| PBR images (perception data, videos) | mujofil through `EgoParallelScene`, about 1,600 to 2,200 frames/s. Or `mujoco.Renderer` on an L40S: 4,500 frames/s with MuJoCo shading |
| Depth or masks for the splat composite | The raycaster: mujofil returns no depth and no alpha |
| GPU choice for rasterization | L40S (full graphics). Not H100 or H200, or turn the shadow maps down (`visual/quality/shadowsize`) |
| GPU choice for the raycaster, gsplat and training | H200 or L40S; the raycaster ran 1.3 times faster on the L40S at N = 2048 |
| Several GPUs | mujofil uses the first EGL device only. Run one mujofil process per node, on GPU 0 |
| Jetson or Grace | No mujofil wheel for aarch64 |

## 9. API/Interface

| Function | Signature | Returns |
|---|---|---|
| `course_scene.make_scene` | `make_scene(num_worlds, width, height, preset="train", ego_fix=True, **kw)` | An `EgoParallelScene` (or the stock `ParallelScene` with `ego_fix=False`) |
| `course_scene.drone_poses` | `drone_poses(n, seed=0)` | `(n, 7)` free-joint poses. Ranges: x -6 to 0.5 m, y -0.8 to 0.8 m, z 0.6 to 1.6 m, yaw +-30 deg |
| `course_scene.set_drone_poses` | `set_drone_poses(scene, qpos7)` | Writes the poses to the GPU state, then runs kinematics and camlight on the GPU |
| `course_scene.hover` | `hover(scene)` | Sets the hover thrust (`HOVER_THRUST_N` = 1.325 kg x 9.81 / 4) on all rotors |
| `render_pool.RenderPool` | `RenderPool(processes, n, res, seed=0)`; `step() -> (n, res, res, 3)` uint8 | CPU physics and `mujoco.Renderer` in worker processes |
| `scene.render` | `render(camera="front")` | torch.cuda uint8 `(N, H, W, 4)` |
| `egl_devices.egl_index` | `egl_index(gpu)` | EGL index for `MUJOCO_EGL_DEVICE_ID`: the first EGL device on the PCI address of nvidia-smi GPU `gpu`. Without a match: `gpu` |

| Command | Arguments | Output |
|---|---|---|
| `python -m integrations.mujofil.bench_course` | `--renderers --res --n --steps --warmup --timeout --out` | `course_fps_TAG.json`: one row for each cell |
| `python -m integrations.mujofil.upstream_check` | `--src SRC --out FILE` | `upstream_TAG.json`: exit code, time and last lines of each check |
| `bash integrations/mujofil/install.sh` | Steps `venv`, `src` | `$IMV_DATA/mujofil/venv`, `$IMV_DATA/mujofil/src` |

| Environment variable | Effect |
|---|---|
| `MUJOFIL_BACKEND` | `gl` (default) or `vulkan` (`mujofil/__init__.py:156-205`) |
| `MUJOFIL_QUIET` | `1` hides the Filament log |
| `MUJOCO_EGL_DEVICE_ID` | EGL device of `mujoco.Renderer`. mujofil ignores it. Get the value for GPU g with `python -m integrations.mujofil.egl_devices --gpu g` |

## 10. Verification

| Check | Command or file | Expected |
|---|---|---|
| Unit tests | Quickstart step 2 | `6 passed` |
| Upstream doctor | `results/upstream_TAG.json`, row `doctor` | `[ OK ]` for the GL and Vulkan renders |
| Benchmark rows | `results/course_fps_TAG.json` | One row for each renderer, resolution and N; an `error` field for a failed cell |
| GPU use | `mean_gpu_util_pct` in `course_fps_TAG.json` | Each GPU group above 0 % |

## 11. Licenses

| Item | License | Use here |
|---|---|---|
| mujofil 0.2.6, Filament fork | Apache-2.0 | Wheel from PyPI; `third_party/mujofil` is a git-ignored clone |
| MuJoCo 3.9.0, MuJoCo Warp 3.9.0.1, Warp 1.14.0 | Apache-2.0 | Python dependencies |
| Skydio X2 model | MuJoCo Menagerie, Apache-2.0 | Through [`../drone_mujoco/scene/course.py`](../drone_mujoco/scene/course.py) |
| This lesson | Apache-2.0 (the repository license) | Own code; no upstream file is copied |

## 12. Sources

1. mujofil: [tau-intelligence/mujofil](https://github.com/tau-intelligence/mujofil/tree/339a0fa), commit `339a0fa`; PyPI `mujofil` 0.2.6.
2. Filament: [google/filament](https://github.com/google/filament), the engine of the mujofil fork (v1.56.3).
3. MuJoCo Warp: [google-deepmind/mujoco_warp](https://github.com/google-deepmind/mujoco_warp), version 3.9.0.1.
4. MuJoCo: Todorov, Erez, Tassa. "MuJoCo: A physics engine for model-based control." IROS 2012.
5. MuJoCo Menagerie: [google-deepmind/mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), `skydio_x2`.
