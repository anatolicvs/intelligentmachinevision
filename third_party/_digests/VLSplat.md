# VLSplat

## Overview

VLSplat lifts 2D semantic masks into object-centric 3D Gaussian groups.
A scene graph with language priors then refines the groups under CLIP guidance.
Authors: Yuntae Jeon, Younho Jeon, Sujin Jin, Sungho Jo, Seunghee Park (NeurIPS 2026 BibTeX entry).
Upstream: `https://github.com/yuntaeJ/VLSplat.git`. Project page: `https://vlsplat.github.io/`.
License: no root `LICENSE` file. The README requires the non-commercial 3D Gaussian Splatting terms.
An arXiv link is not found in repo.

## Core Architecture

```mermaid
flowchart TD
    I[images + COLMAP sparse/0] --> P[Stage 0: SAM3 text prompts + SAM2 fill]
    P --> M[object_mask, object_mask_json]
    I --> S1[Step 1: 3DGS + 256-entry codebook, 15k iterations]
    M --> S1
    S1 --> S2[Step 2: codebook groups to graph nodes, 3D boxes, edges]
    S2 --> V[VLM class review and description via OpenRouter]
    V --> G[scene_graph_sam3_vlm.json]
    G --> S3[Step 3: intra-node and inter-node CLIP refinement, 15k to 30k]
    S3 --> F[scene_graph.json + point_cloud at iteration 30000]
    F --> E2[2D render eval]
    F --> E3[3D point eval: mIoU, mAcc]
```

| Directory | Role |
|---|---|
| `preprocess/` | Stage 0: SAM3 and SAM2 mask generation (`run_masks.sh`). |
| `train_vlsplat.py` | Training loop for steps 1 and 3. |
| `config/` | One Python config per setup: paths, training mode, graph and refinement settings. |
| `scene_graph_builder/` | Graph construction, VLM labelling, per-round refinement, final graph. |
| `clip_refine/` | Synthetic object views and the CLIP opacity gate. |
| `script/` | Evaluation scripts and the Unified-Lift baseline graph. |
| `scene/`, `gaussian_renderer/`, `utils/`, `arguments/` | 3DGS core. |
| `submodules/` | `diff-gaussian-rasterization` and `simple-knn` (vendored CUDA sources). |

## Key Facts

| Item | Value |
|---|---|
| Task solved | Open-vocabulary 3D semantic segmentation of indoor scenes with 3DGS. |
| Model / method | 3DGS with a per-Gaussian codebook feature, scene graph, CLIP-gated feature refinement. Refinement updates features only, not geometry. |
| Inputs | RGB frames, a COLMAP model, `train_test_lists.json`, ground truth for evaluation. |
| Outputs | Gaussian checkpoints, `scene_graph.json`, predicted label maps, mIoU and mAcc. |
| Datasets | ScanNet++ (scene `8b5caf3398`, render protocol). ScanNet v2 (scene `scene0590_00`, point protocol). |
| Python version | 3.8 for `vlsplat`. 3.12 for the `sam3` preprocessing environment. |
| Main dependencies, `vlsplat` | torch 2.4.1, torchvision 0.19.1, CUDA 12.1 wheels, plyfile 0.8.1, open_clip_torch, lpips, scikit-learn, gcc/g++ 12. |
| Main dependencies, `sam3` | torch 2.10.0, torchvision 0.25.0, CUDA 12.8 wheels, SAM3, SAM2, timm >=1.0.17, hydra-core >=1.3.2. |
| CLIP model | OpenCLIP `ViT-L-14`, pretrained `openai`, 224x224 renders. |
| VLM | `google/gemini-3-flash-preview` through the OpenRouter HTTP API. |
| GPU need | One GPU with 24 GB or more. |
| Supported robots or sensors | Not found in repo. The input is posed RGB images only. |

## Quickstart

Install the training environment (source: `README.md`). Run from the repo root.

```bash
conda create -n vlsplat python=3.8 -y
conda activate vlsplat
pip install torch==2.4.1 torchvision==0.19.1 torchaudio==2.4.1 \
    --index-url https://download.pytorch.org/whl/cu121
pip install plyfile==0.8.1 tqdm scipy wandb opencv-python scikit-learn lpips open_clip_torch
CC=gcc-12 CXX=g++-12 pip install submodules/diff-gaussian-rasterization --no-build-isolation
pip install submodules/simple-knn --no-build-isolation
export OPENROUTER_API_KEY='sk-or-...'
```

Install the mask environment (source: `README.md`).

```bash
conda create -n sam3 python=3.12 pip -y
conda activate sam3
pip install torch==2.10.0 torchvision==0.25.0 \
    --index-url https://download.pytorch.org/whl/cu128
git clone https://github.com/facebookresearch/sam3.git preprocess/sam3/sam3
git clone https://github.com/facebookresearch/sam2.git preprocess/sam2/sam2
SAM2_BUILD_CUDA=0 pip install --no-build-isolation \
    -e preprocess/sam3/sam3 -e preprocess/sam2/sam2 \
    -r preprocess/requirements.txt \
    'setuptools<81' 'opencv-python<4.12' scipy matplotlib
mkdir -p preprocess/sam3/weights preprocess/sam2/weights
hf auth login
hf download facebook/sam3 sam3.pt --local-dir preprocess/sam3/weights
curl -fL --retry 3 \
    https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_large.pt \
    -o preprocess/sam2/weights/sam2.1_hiera_large.pt
```

Build the masks (source: `README.md`, `preprocess/run_masks.sh`).

```bash
conda activate sam3
DATASET=scannetpp SCENE=8b5caf3398 bash preprocess/run_masks.sh
```

The masks go to `data/scannetpp/8b5caf3398/object_mask/`, `object_mask_json/` and `object_mask_vis/`.

Train (source: `README.md`, `1_train_15k.sh`, `2_init_scene_graph.sh`, `3_train_15k_30k.sh`).

```bash
conda activate vlsplat
export DATASET_CONFIG=vlsplat_render_scannetpp SCENE=8b5caf3398
bash 1_train_15k.sh
bash 2_init_scene_graph.sh
bash 3_train_15k_30k.sh
```

| Step | Output path |
|---|---|
| 1 | `output/scannetpp/8b5caf3398/base_15k/` |
| 2 | `base_15k/point_cloud/iteration_15000/scene_graph_sam3_vlm.json` |
| 3 | `output/scannetpp/8b5caf3398/vlsplat_30k/point_cloud/iteration_30000/scene_graph.json` |

Evaluate (source: `README.md`). The repo has no separate inference script.

```bash
SCENE=8b5caf3398 bash test_vlsplat_2d_render.sh
SCENE=scene0590_00 bash test_vlsplat_3d_point.sh
```

The 2D evaluation writes `pred_labels/`, `pred_viz/`, `gt_viz/`, `rgb/` and `diff_overlay/`.
These folders go under `<iteration_30000>/semantic_eval_test/`.

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| Supported arms | Not found in repo. |
| Supported cameras | Not found in repo. Any camera works if COLMAP gives poses. |
| LeRobot integration | Not found in repo. |
| Data recording | Not found in repo. |
| Rerun visualization | Not found in repo. |
| Deployment runtime | Not found in repo. Training is offline and per scene. |
| Use for robot learning | The output is an object-level 3D map: class, text description and 3D box per node. |
| Own scenes | Supply `images/` and `sparse/0/`. Edit `TEXT_PROMPTS` in `preprocess/run_masks.sh` for new classes. |
| Class list limit | `target_classes` in `config/*.py` lists six indoor classes. Edit the list for tabletop objects. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The README installs with conda, not pixi. | Rebuild both environments in pixi with the same pins. |
| The rasterizer build needs `gcc-12` and `g++-12` plus a CUDA toolkit. | Load a GCC 12 module, or install `gxx_linux-64=12` from conda-forge. |
| Python 3.8 is end of life. | Keep it in an isolated environment. Do not mix it with the `sam3` environment. |
| Training needs 24 GB or more of GPU memory. | Use an L40S or H200 node. A 16 GB V100 is below the stated need. |
| Step 2 calls `https://openrouter.ai/api/v1/chat/completions`. | Run step 2 on a node with internet. Or export `PIPELINE_VARIANT=sam3` before steps 2 and 3. |
| Step 2 sends scene images to a third-party API. | Check your data terms first. Set `OPENROUTER_USAGE_LOG` to a file to log usage. |
| `facebook/sam3` is a gated model. | Request access. Run `hf auth login` on a login node. |
| `train_vlsplat.py` opens a network GUI socket on `127.0.0.1:6009`. | Set `PORT` to a free port per job when two jobs share a node. |
| The scripts use relative paths `./data` and `./output`. | `cd` to the repo root in the Slurm script. Or set `DATASET_ROOT_DIR` and `OUTPUT_DIR`. |
| Scripts 2 and 3 need the step 1 checkpoint `chkpnt15000.pth`. | Run the three steps in order in one job, or chain jobs with `--dependency=afterok`. |
| `--resolution 2` halves the image size in steps 1 and 3. | Keep it for memory. Change it in the shell scripts if you need full resolution. |
| Point-level mode freezes Gaussian positions and disables densification. | Use `vlsplat_point_scannetv2` only when geometry comes from the dataset. |
| The install lists `wandb`, but the Python code does not import it. | Read the terminal log. No TensorBoard writer is found in repo. |
| The repo ships no data. | Get ScanNet++ and ScanNet v2 from their owners. Put each scene under `data/<dataset>/<scene>/`. |
| No root license file. Submodule and README terms forbid commercial use. | Use for research only. |
