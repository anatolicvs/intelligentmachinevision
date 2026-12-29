# Perception labs and lessons (`perception/`)

## Overview

This folder has three small labs and three lessons. Each lab copies the main idea of a paper into one Python file and tests it on synthetic data. The lessons run released software and released models, and measure them.

### Labs

| Lab | Question | Result |
|---|---|---|
| [`metrictrail_lab.py`](metrictrail_lab.py) | How much does metric depth reduce the position error of a moving camera? | The simulated path is 8 m long (5 seeds). Without metric depth, the error is 0.352 m. The depth of one frame gives 0.030 m, and an average over 8 frames gives 0.0016 m. |
| [`nvblox_lab.py`](nvblox_lab.py) | Does the weight $`1/z^2`$ help when the depth noise grows with $`z^2`$? | The surface error falls from 13.84 mm to 2.70 mm. Over 10 seeds it falls by 81.0 ± 1.4 %. |
| | How long does a person stay in the map after they leave? | Between 0.4 s and 33.4 s ([table](#time-until-the-map-is-free)). |
| | Can a distance field push an arm path out of an obstacle? | The smallest clearance of the path changes from −72.5 mm to +42.9 mm. |
| [`click3r_and_bispectrum_lab.py`](click3r_and_bispectrum_lab.py) | How many marked points correct a point map with a wrong scale? | The median error falls from 139.5 mm to 13.8 mm with 8 points. |
| | Does a rotation-invariant feature recognize a part at each camera roll? | 100 % accuracy over 25 angles, against 44.5 % for a small CNN. Both networks see only −15° to 15° in training. |

### Lessons

| Lesson | Topic | Result |
|---|---|---|
| [`object_map/`](object_map/README.md) | A list of believed objects, logged to Rerun. An object counts after M detections in N frames. | M = 1, 3, 5 give a precision of 0.904, 0.953, 0.995 and a recall of 0.997, 0.954, 0.910 (5 seeds). |
| [`recosplat/`](recosplat/README.md) | ReCoSplat ([arXiv 2603.09968](https://arxiv.org/abs/2603.09968)): a Gaussian scene that grows with a camera stream | RealEstate10K, 1,648 videos: PSNR within 0.04 dB of the paper. The cache compression turns 4,926 MB into 334 MB at 256 views. |
| [`rememsplat/`](rememsplat/README.md) | ReMemSplat ([arXiv 2612.17335](https://arxiv.org/abs/2612.17335)): a streaming Gaussian map with a memory and a repair step | 4 of 5 TartanAir rows lie within the 95 % interval. The memories shrink the map from 2.34 M to 1.21 M Gaussians at the same PSNR. The repair step adds 3.33 dB. |

<p align="center">
  <img src="assets/flow_per-perception-four-stacks.png" alt="Three labs with synthetic data. metrictrail_lab.py uses no other folder. nvblox_lab.py uses the TSDF and ESDF code of fundamentals/tsdf_mapping and the MuJoCo model of the reBot-Arm B601-DM. click3r_and_bispectrum_lab.py uses SO2onDisk and CnonCn from third_party/bispectrum. The pick-and-place script agents/spatialclaw_workflow uses parts of nvblox_lab.py and click3r_and_bispectrum_lab.py. The policy benchmark uses SO2onDisk through click3r_and_bispectrum_lab.py. Each lab also writes one figure and one JSON file to perception/figures/." width="630">
</p>

*Read from left to right: inputs, labs, and the folders that use parts of a lab.*

The distance maps have their own lesson with the math: [`fundamentals/tsdf_mapping/`](../fundamentals/tsdf_mapping/README.md). Read it before `nvblox_lab.py`.

## Core Architecture

| Lab | Source | Part that follows the source | Simplification |
|---|---|---|---|
| `metrictrail_lab.py` | MetricTrail (paper), `third_party/vipe` | The depth grid, the resize of the image tokens, the zero initialization | The position errors come from a noise model with a drift set by hand. No bundle adjustment runs. All network weights are random. |
| `nvblox_lab.py` | nvblox (paper), `third_party/nvblox` | The rules for surface update, decay, free space and distance field, in NumPy | The scene has boxes and a floor. The largest weight of a voxel is 20; the default of nvblox is 5. |
| `click3r_and_bispectrum_lab.py` | Click3R (paper), selective $`G`$-bispectrum (paper) | The modules `SO2onDisk` and `CnonCn`, loaded from `third_party/bispectrum` | The Click3R adapter is small and untrained, and the point test does not use it. The test fits a shift, a scale or an affine map to the marked points. |

### Time until the map is free

A person walks through the view of a depth camera. The table gives the seconds from their exit until the cost map is free again (key `h2_mapping_modes`).

| Scenario | `static_tsdf` | `dynamic` | `human_with_static_tsdf` |
|---|---|---|---|
| The camera watches the person leave | 0.4 s | 1.1 s | 1.1 s |
| The camera turns away when the person leaves | 33.3 s | 1.1 s | 1.1 s |
| The person stands still for 3 s, then leaves, and the camera turns away | 33.4 s | 33.4 s | 1.1 s |

A camera that looks at the empty place removes the old surface. Without this view, only the decay removes it. The decay rules predict 33.4 s for the surface map and 1.2 s for the occupancy map.

### Two results that need care

- The token fusion does not help in this small test. After 60 training steps, the fused features match 88.3 % of the stripe cells, and the CNN features alone 96.9 %. The tokens come from random weights.
- More marked points do not always help. With 0, 1, 2, 4 and 8 points, the error is 139.5, 27.0, 18.9, 35.7 and 13.8 mm. With 4 points, the affine map has as many unknowns as equations, so it follows the noise.

## Prerequisites

| Item | Detail |
|---|---|
| Python environment | `third_party/mujoco_playground/.venv`, with MuJoCo, PyTorch and Matplotlib |
| Submodules | `third_party/bispectrum` and `third_party/reBot-DevArm` (arm model) |
| Hardware | A CPU for the three labs. The check against the real nvblox needs a GPU with compute capability 7.5 or higher. |

Each lesson has its own list of requirements.

## Quickstart

Run the labs from the repository root:

```bash
PY=third_party/mujoco_playground/.venv/bin/python
$PY perception/metrictrail_lab.py
$PY perception/nvblox_lab.py
$PY perception/click3r_and_bispectrum_lab.py
```

## API/Interface

| Command | Figure | Values |
|---|---|---|
| `metrictrail_lab.py` | [`01_metrictrail_streaming_slam_ablation.png`](figures/01_metrictrail_streaming_slam_ablation.png) | [`metrictrail_summary.json`](figures/metrictrail_summary.json) |
| `nvblox_lab.py` | [`02_nvblox_modes_and_b601_collision_free_planning.png`](figures/02_nvblox_modes_and_b601_collision_free_planning.png) | [`nvblox_summary.json`](figures/nvblox_summary.json) |
| `click3r_and_bispectrum_lab.py` | [`03_click3r_and_bispectrum_geometric_vision.png`](figures/03_click3r_and_bispectrum_geometric_vision.png) | [`click3r_bispectrum_summary.json`](figures/click3r_bispectrum_summary.json) |
| `nvblox_torch_check.py` | none | [`nvblox_torch_check.json`](figures/nvblox_torch_check.json) |

## Verification

[`nvblox_torch_check.py`](nvblox_torch_check.py) gives the same 8 depth images to the real nvblox and to the NumPy lesson. Both maps have the same 138,756 observed voxels, and their distances differ by 0.000 mm (H200 GPU, `nvblox_torch` 0.0.10). The job also runs the unit tests of `nvblox_torch`:

```bash
sbatch slurms/nvblox_torch_check.sh
```
