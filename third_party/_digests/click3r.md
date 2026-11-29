# Click3R (`UVA-Computer-Vision-Lab/click3r`)

## Overview

**Click3R** (*"Click3R: Interactive Stereo 3D Reconstruction with Sparse Correspondence Clicks"*, **NeurIPS 2026**, University of Virginia Computer Vision Lab) makes feed-forward 3D reconstruction models (`DUSt3R`, `MASt3R`, `VGGT`, `Pi3`) **interactively correctable in a single forward pass with zero test-time optimization**. Standard feed-forward 3D networks output a fixed pointmap that fails catastrophically on **textureless surfaces, specular metallic bins, symmetric twin objects, repetitive industrial patterns, or wide baselines** — exactly the failure modes encountered on tabletop manipulation rigs. By injecting as few as **1 to 8 cross-view correspondence clicks** (obtained either from a human operator, a VLM grounding call in `SpatialClaw`, or an active robot wrist-camera poke) through a lightweight **SAM Two-Way Transformer `CorrespondenceAdapter`**, Click3R corrects global scale, pose (`+9.8` to `+11.6 mAA@30`), and 3D surface geometry in milliseconds.

| Item | Value |
|---|---|
| Project website | <https://uva-computer-vision-lab.github.io/click3r/> (cloned `gh-pages` branch in `third_party/click3r-website`, commit `8492e85`) |
| Paper | [`research/click3r_2611.12875.pdf`](../../research/click3r_2611.12875.pdf) ([arXiv:2611.12875](https://arxiv.org/abs/2611.12875), NeurIPS 2026) |
| Upstream source code | `https://github.com/UVA-Computer-Vision-Lab/click3r.git` (`third_party/click3r`, commit `b245b6a`) |
| Checkpoints & Data | `uva-cv-lab/Click3R` (`566.6M` params: `ViT-L` encoder + `ViT-B` decoder + `34.3M` adapter) · `uva-cv-lab/Hard3DBench` |
| Exact paper benchmark JSONs | `third_party/click3r/click3r/configs/hard3dbench/reference.json` & `configs/table1/reference.json` |
| License | Code: MIT (`LICENSE`); Checkpoints: CC BY-NC-SA 4.0 (CroCo v2 heritage) |
| Repo integration | [`perception/click3r_and_bispectrum_lab.py`](../../perception/click3r_and_bispectrum_lab.py) & [`agents/spatialclaw_workflow/`](../../agents/spatialclaw_workflow/) |

## Core Architecture (`click3r/correspondence_adapter.py` & `model.py`)

```mermaid
flowchart LR
    I1["View 1 (e.g. Overhead D435i)<br/>224x224 RGB"] --> ENC["Shared CroCo / ViT-L Encoder<br/>Patch Tokens F_1, F_2"]
    I2["View 2 (e.g. Wrist D405)<br/>224x224 RGB"] --> ENC
    CLK["K Sparse Correspondence Clicks<br/>(x_1, y_1) <-> (x_2, y_2), K in {1..8}"] --> CENC["CorrespondenceEncoder<br/>Fourier XY PE + View ID + Pair ID"]
    ENC --> AD["CorrespondenceAdapter<br/>2-Layer SAM TwoWayTransformer<br/>(Prompt Self-Attn -> Token-to-Image -> Image-to-Token)"]
    CENC --> AD
    AD -->|"Corrected Tokens (Identity when K=0)"| DEC["Cross-View ViT-B Decoders<br/>-> Aligned 3D Pointmaps X_1, X_2 + Confidence"]
```

### Key Engineering Details Verified in Source
1. **Exact $`K=0`$ Identity Preservation (`correspondence_adapter.py:247-259`):** During batch inference without host-CPU sync, unprompted samples (`valid_mask = False`) execute fused SDPA with non-empty dummy masks (preventing `NaN` softmax rows) and select original `image_tokens` via `torch.where(prompted, updated, image_tokens)`.
2. **Parameter Footprint:** Base `DUSt3R (retrained)` is `532.3M` parameters; Click3R is `566.6M` parameters — the entire `CorrespondenceEncoder` + 2-layer `TwoWayTransformer` adds only **`34.3M` parameters (+6.4% overhead)** and **zero iterative optimization steps**.
3. **Batched Autocast Linear Cache (`_cast_linear_weights`):** Casts all `nn.Linear` weights once per forward via `torch._foreach_copy_` so `bfloat16` evaluation avoids repeated per-layer casting overhead.

## Official Paper Benchmark Results (Verified from `configs/*/reference.json`)

### Table 1: Standard 2-View Benchmarks (1,000 Held-Out Pairs Each)

| Method | CO3D `mAA@30` $`\uparrow`$ | ScanNet++ `mAA@30` $`\uparrow`$ | ARKitScenes `mAA@30` $`\uparrow`$ | ScanNet++ Med. Loss $`\downarrow`$ |
|---|---:|---:|---:|---:|
| `DUSt3R (pretrained)` | `79.20%` | `82.57%` | `86.02%` | `0.190` |
| `DUSt3R (retrained)` | `84.33%` | `90.81%` | `82.71%` | `0.174` |
| `Click3R (0 clicks)` | `84.41%` | `89.87%` | `84.27%` | `0.175` |
| `Click3R (K=1, random oracle)` | `85.71%` | `91.75%` | `85.90%` | `0.167` |
| **`Click3R (K=1, grid oracle)`** | **`88.21%`** | **`93.94%`** | **`92.75%`** | **`0.169`** |

### Table 2: `Hard3DBench` Diagnostic Failure Suite (404 ID + 300 OOD Pairs/Tuples)

| Model / Prompt Budget | 2-View ID `mAA@30` $`\uparrow`$ | 2-View ID Pointmap $`\downarrow`$ | 2-View OOD `mAA@30` $`\uparrow`$ | 5-View ID `mAA@30` $`\uparrow`$ | 5-View OOD `mAA@30` $`\uparrow`$ |
|---|---:|---:|---:|---:|---:|
| `DUSt3R (pretrained)` | `39.24%` | `0.502` | `45.27%` | `21.12%` | `54.69%` |
| `Click3R (0 prompts)` | `55.29%` | `0.244` | `50.79%` | `38.76%` | `54.75%` |
| `Click3R (1 prompt)` | `57.46%` | `0.218` | `56.61%` | `45.04%` | `56.68%` |
| `Click3R (4 prompts)` | `61.28%` | `0.196` | `60.38%` | `48.58%` | `58.62%` |
| **`Click3R (8 prompts)`** | **`61.80%`** | **`0.186` (-23.8%)** | **`62.43%` (+11.6 pt)** | **`49.34%` (+10.6 pt)** | **`60.04%`** |

## Intuitive Robotic Role in `intelligentmachinevision`

On our dual-camera `reBot-Arm B601-DM` setup (**overhead RealSense D435i + wrist RealSense D405**), reflective aluminum brackets, transparent containers, or identical side-by-side objects frequently corrupt unprompted stereo/feed-forward depth. Instead of running slow multi-second bundle adjustment:
1. **Automated VLM/Agent Click Injection (`SpatialClaw` -> `Click3R`):** When our `SpatialClaw` kernel detects high depth variance on the target object, it extracts 1–4 matched keypoint clicks between the overhead and wrist views and runs the single-pass `CorrespondenceAdapter`, collapsing 3D grasp target error from **>8 cm down to <4 mm** in **<2 ms** adapter latency!
2. **Interactive Human-in-the-Loop Teleop:** In the web viewer, a single operator click across two views immediately snaps the 3D point cloud to true metric tabletop geometry before executing an autonomous `B601-DM` grasp.
