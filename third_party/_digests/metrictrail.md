# MetricTrail (`nv-tlabs/vipe`)

## Overview

**MetricTrail** (*"MetricTrail: Revisiting the Power of Metric Depth and Local Optimization for Long-Sequence Streaming 3D Reconstruction"*) is a streaming visual odometry and dense 3D reconstruction system from the **NVIDIA Spatial Intelligence Lab (SIL)** (in collaboration with SJTU, University of Toronto / Vector Institute, and Stanford University). Rather than expanding global attention windows or training heavy recurrent memory networks on long videos, MetricTrail revisits **DPVO**'s (Deep Patch Visual Odometry) sparse sliding-window bundle adjustment and proves two key architectural insights:

1. **Single-image metric depth as a persistent soft constraint:** Per-frame metric depth predictions (from `MoGe-2 ViT-L` or `Depth Pro 2`) initialize DPVO's `1::4` patch inverse depths and remain active as **soft quadratic prior factors** inside local Gauss-Newton bundle adjustment, eliminating monocular scale drift without enlarging the optimization window.
2. **Zero-initialized residual DINOv3 patch fusion (`DinoAugmentedPatchifier`):** Frozen `DINOv3 ViT-S/16` patch tokens are projected via $`1\times 1`$ adapters into DPVO's matching (`128-D`) and context (`384-D`) streams with zero-initialized output projections, preserving exact pretrained DPVO behavior at step 0 while learning semantic/textureless disambiguation from short video clips only.

| Item | Value |
|---|---|
| Project page | <https://research.nvidia.com/labs/sil/projects/metrictrail/> |
| Paper | [`research/metrictrail_2611.07555.pdf`](../../research/metrictrail_2611.07555.pdf) ([arXiv:2611.07555](https://arxiv.org/abs/2611.07555)) + companion ViPE paper [`research/vipe_2508.10934.pdf`](../../research/vipe_2508.10934.pdf) ([arXiv:2508.10934](https://arxiv.org/abs/2508.10934)) |
| Upstream code | `https://github.com/nv-tlabs/vipe.git` (`third_party/vipe`, commit `d486415`, `vipe/metrictrail/`) |
| Weights | `https://huggingface.co/nvidia/MetricTrail` (`DINO-DPVO` + `MoGe-2` / `DepthPro2` + `DINOv3 ViT-S/16`) |
| License | Apache-2.0 (NVIDIA ViPE/MetricTrail code), MIT (vendored DPVO), BSD-3-Clause (LieTorch); weights under NVIDIA Noncommercial License |
| Repo integration | [`perception/metrictrail_lab.py`](../../perception/metrictrail_lab.py) (runnable streaming local BA + metric-depth soft-prior ablation + FLOPs/FPS benchmark) |

## Core Architecture

```mermaid
flowchart LR
    VID["Streaming RGB Video<br/>(e.g. 280x504 cover-crop)"] --> CAL["Stage 1: SharedK Calibration<br/>RGB-only ViPE BA + MoGe-2 FP32<br/>(or sensor K bypass)"]
    VID --> DEP["Async CUDA Stream<br/>MoGe-2 / DepthPro2 FP16<br/>(depth_queue = 4)"]
    VID --> DINO["Frozen DINOv3 ViT-S/16<br/>+ Zero-Init 1x1 Residual Adapter"]
    DEP -->|"1::4 disparity grid<br/>+ valid mask"| DPVO["DINO-DPVO Sliding-Window BA<br/>Reprojection + Metric Prior Weight"]
    DINO -->|"fmap (128D) + imap (384D)"| DPVO
    CAL -->|"Frozen SharedK"| DPVO
    DPVO --> OUT["Metric SE(3) Poses + Dense Depth<br/>+ Filtered PLY Point Cloud"]
    OUT -.->|"Optional SALAD + PyPose"| LC["CPU Sim(3)/SE(3) Loop Closure"]
```

| Module in `third_party/vipe/vipe/metrictrail/` | Engineering Role |
|---|---|
| `calibration/` (`engine.py`, `policy.py`, `cache.py`) | `SharedK` single-intrinsics estimation on initial keyframes (FP32 MoGe-2); SHA256-verified frozen calibration cache; automatic fallback to median depth-provider focal if degenerate. |
| `dino_fusion.py` | `FrozenDinoV3` (BGR→RGB + ImageNet norm + isolated right/bottom pad to multiple of 16) + `resize_dino_to_dpvo_raster` (interpolate in padded space then crop to avoid boundary compression!) + `DinoAugmentedPatchifier`. |
| `dpvo/metric_depth.py` | `prepare_metric_disparity` subsamples $`d = 1/z`$ at exact `[..., 1::4, 1::4]` coordinates matching DPVO's `Patchifier`; invalid pixels receive median initialization with `weight = 0.0` so they never corrupt BA. |
| `dpvo/ba.py` & `csrc/dpvo/` | Fast Schur-complement CUDA Gauss-Newton bundle adjustment augmenting optical-flow reprojection residuals with per-patch inverse-depth prior residuals $`w_i^{\text{prior}}(d_i - d_i^{\text{metric}})^2`$. |
| `focal_refine/` | Optional Stage-B `RoMa` revisit-pair focal refinement with GT-free routing and acceptance gate (used on VBR). |
| `optional/loop_closure.py` | Optional CPU `PyPose` + `SciPy` sparse pose-graph optimization consuming external `DINO-SALAD` loop candidates. |
| `pointcloud.py` | Back-projects aligned per-frame depth maps with strict geometric consistency filtering into `.ply` dense reconstructions. |

## Key Quantitative Benchmarks (from Paper & Upstream Repo)

| Benchmark / Sequence | Metric | Baselines | MetricTrail (MoGe-2) | MetricTrail (DepthPro2-H+) | Runtime & Memory |
|---|---|---|---|---|---|
| **Oxford Spires** (3,840 frames, 0.80 km) | Long-seq ATE $`\downarrow`$ | LingBot-Map: `27.27 m`, HorizonStream: `25.48 m` | **`5.71 m`** (uncal avg `1.77 m`, cal `1.71 m`) | **`1.21 m`** uncal / **`1.16 m`** cal | Bounded window |
| **KITTI Odometry** (avg across seqs, +LC) | ATE (m) $`\downarrow`$ | Monocular SLAM baselines drift $`\gt15\text{ m}`$ | `9.78 m` (uncal+LC), `7.39 m` (cal+LC), `3.00 m` (stereo+LC) | **`6.37 m`** (uncal+LC), **`5.85 m`** (cal+LC), **`2.52 m`** (stereo+LC) | — |
| **KITTI-02** (supplied intrinsics, A100) | Speed & Peak VRAM | Global BA methods OOM on $`\gt3\text{k}`$ frames | **12.70 FPS** (~12 FPS MoGe-2) | **14–16 FPS** (`DepthPro2-H+` / `-L`) | **3.21 GB** peak GPU VRAM |

## Subtle Engineering Discoveries in Upstream Source

1. **Padded-raster coordinate alignment (`dino_fusion.py:35-77`):** `DINOv3` requires dimensions divisible by 16 while DPVO runs at stride 4 (e.g., `280×504` pads height `280→288` for DINO). Directly resizing DINO's token grid to `(70, 126)` would squish 8 pixels of replicate padding into valid image pixels! MetricTrail resizes to `(72, 126)` first and crops `[:70, :126]`.
2. **In-place autograd version guard (`dino_fusion.py:291-315`):** DPVO's `set_depth()` mutates `patches[:, :, 2]` in place, bumping the tensor version counter and breaking backward through `patches[:, :, :2]` XY slices unless coordinates are `.detach().clone()`d first.
3. **Automatic FP32 non-finite recovery (`README_metrictrail.md:46-49`):** Tracking runs fast in FP16/BF16 autocast by default, but if any pose becomes `NaN`/`Inf` on an extreme motion clip, `nonfinite_recovery` automatically reloads clean weights in pure FP32 (TF32 disabled) and re-tracks.

## Integration in `intelligentmachinevision`

- **Feeding Nvblox & Manipulation (`perception/`):** On a mobile manipulator (`TurtleBot3 Lime`) or wrist/extrinsic camera rig (`reBot-Arm B601-DM`), `isaac_ros_nvblox` requires **metric-scale camera poses + metric depth**. Monocular SLAM without metric priors drifts in scale, causing TSDF surfaces to double-wall and ESDF clearances to misalign by centimeters. MetricTrail provides bounded-VRAM metric poses and depth from a single RGB camera!
- **Runnable Scientific Proof (`perception/metrictrail_lab.py`):** Demonstrates and benchmarks (1) zero-init residual DINOv3 fusion (`DinoAugmentedPatchifier` contract), (2) `1::4` disparity alignment, and (3) sliding-window Gauss-Newton BA across 3 regimes (*Monocular Unconstrained* vs *Rigid Noisy Depth Pinning* vs *MetricTrail Soft Depth Prior*), reporting exact ATE, scale drift, parameter counts, MACs/FLOPs, latency, and FPS.
