# splat_analyzer

## Overview

`splat_analyzer` finds objects in a 3D Gaussian splat from a text prompt. It needs no annotation and no training.
Author: Nigel Hartman. Upstream: <https://github.com/nigelhartman/splat_analyzer.git>. Commit `a3cd884` (2026-07-20). License: MIT.
The input is a `.ply` or `.spz` splat file and a prompt such as `"chair, table"`.
The output is one 3D bounding box (position and size) for each object, in `interactions.json`.
Nothing in this digest was run. All commands come from the repository files.

## Core Architecture

```mermaid
flowchart LR
    A[Splat .ply or .spz] --> B[render_cameras.py: density-aware camera sampler]
    B --> C[Renderer: gsplat on CUDA, gsplat-metal on Apple]
    C --> D[frames/: RGB and depth, transforms.json: camera poses]
    D --> E[OWLv2: 2D boxes for each prompt label in each frame]
    E --> F[Lift: back-project each box with the depth map]
    F --> G[Cluster: fuse detections of all views, one 3D box for each object]
    G --> H[interactions.json]
```

| Path | Role |
|---|---|
| `run_local.py` | Command-line entry point. |
| `pipeline.py` | `run_pipeline`: render, detect, lift, cluster, write the output. |
| `render_cameras.py` | Camera placement and rendering of RGB and depth. |
| `renderers/` | Backends: `gsplat_backend.py` (CUDA), `gsplat_metal_backend.py` (Apple). |
| `config.py` | `PipelineConfig`, the single source of defaults. |
| `server.py`, `webapp/` | FastAPI server with REST API, web page and admin panel. |
| `viewer/` | A splat viewer page. |
| `Dockerfile`, `deploy.sh`, `Caddyfile` | Server deployment. |

## Key Facts

| Item | Value | Source |
|---|---|---|
| Detector | OWLv2, `google/owlv2-base-patch16-ensemble`, from Hugging Face `transformers` 4.50.3. | `pipeline.py:146` |
| Renderer | `gsplat` 1.5.3. It compiles CUDA extensions at install. | `requirements.txt` |
| Image size | 512 x 512. | `config.py` |
| Quality presets | `low` 24 frames, `medium` 90 frames, `high` 192 frames. | `config.py` |
| Camera placement | Density-aware band-pass sampler with a Poisson-disk minimum distance. Seed 42. | `config.py` |
| Lift to 3D | `_unproject_box(box_2d, depth, K_inv, c2w)`. | `pipeline.py:51` |
| Clustering | Greedy, with a fixed anchor for each cluster. Default radius 0.5 m, 3 objects for each label. | `pipeline.py:76` |
| Box position | Score-weighted mean of the member detections. | `pipeline.py:118` |
| Box size | Median of the member sizes, 0.1 minimum. | `pipeline.py:119` |
| Filters | `score_threshold` 0.12, `min_votes` 8, `min_peak_score` 0.40. | `config.py` |
| Other pins | `numpy<2`, `opencv-python-headless` 4.11.0.86, `scipy` 1.15.3. | `requirements.txt` |

## Quickstart

The README installs with `pip` in a venv. These commands use `uv` in its place. They are not tested.
Set `TORCH_CUDA_ARCH_LIST` for the GPU: `8.0` for A100, `8.9` for L40S, `9.0` for H100.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/splat_analyzer
module load maxwell pixi
pixi exec uv venv --python 3.11 .venv
pixi exec uv pip install --python .venv/bin/python torch torchvision --index-url https://download.pytorch.org/whl/cu121
export TORCH_CUDA_ARCH_LIST=9.0
pixi exec uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python run_local.py --ply /data/dust/user/oezkanay/scene.ply --prompt "cube, robot arm" --quality low
```

| Output in `./out_NAME/` | Content |
|---|---|
| `interactions.json` | Label, position and size of each object. |
| `frames/` | Rendered RGB and depth views. |
| `transforms.json` | Camera poses. |

## How It Connects to Our Purpose

```mermaid
flowchart LR
    V[Phone video of the real table] --> S[pysfm or mast3r-slam: poses]
    S --> G[Splat training: Brush, VLSplat step 1]
    G --> A[splat_analyzer: 3D boxes of cube, bin, arm base]
    A --> M[MuJoCo scene: place geoms at the box positions]
    M --> T[Train or evaluate the SO-101 policy in a copy of the real scene]
```

| Use | Detail |
|---|---|
| Real-to-sim layout | The 3D boxes give the position and size of the table objects. Use them to place geoms in the MJCF scene. |
| Task setup check | Compare the measured cube start region with the reset range of `SO101PickCube`. |
| Compare with `VLSplat` | `VLSplat` gives per-Gaussian semantics after training. This tool gives boxes with no training. |
| Portfolio item | It shows open-vocabulary detection, multi-view geometry and 3D fusion in one small pipeline. |

Judgment: the pipeline is a good computer-vision study object. Read `pipeline.py` with PoRA chapters 6, 7 and 10.
The lift step is back-projection with the camera matrix. The cluster step is data association across views.

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| Scale | A splat from SfM has no metric scale. Fix the scale with one known length, for example the cube edge. |
| Box accuracy | The clustering radius is 0.5 m and the minimum size is 0.1. That is coarse for a 2 cm cube. Lower both for table scenes. |
| Axis-aligned boxes | The output has position and size only, no rotation. |
| `gsplat` build | It compiles CUDA code. It needs `nvcc` and a matching compiler. Use `/software/cuda/` on the cluster. |
| `numpy<2` | It conflicts with the course pixi environment. Use a separate venv. |
| First run | It downloads the OWLv2 weights from the Hugging Face Hub. |
| No splat in the repository | `viewer/splats` is empty. Bring your own `.ply` file. |
| Server mode | It needs Docker. Use the local command line on the cluster. |
| V100 nodes | Not usable for current torch wheels. A cu121 wheel may still work there; not tested. |
