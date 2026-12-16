# ReCoSplat: a Gaussian Scene That Grows with a Camera Stream

ReCoSplat reads a video in chunks of 4 to 8 pictures and returns 3D Gaussians, camera poses and focal lengths.
After each chunk the scene is complete, and any new camera can look at it. No optimization runs on the scene.
This tutorial runs the released model, opens its two main ideas with small tested code, and measures both.
MuJoCo gives exact poses, depths and pictures for the measurements. RealEstate10K gives the comparison with the paper.

![One chunk of the stream passes the network, the render-and-compare step and the heads, and ends in the scene](figures/pipeline.png)

## Overview

| Question | Measured answer |
|---|---|
| Does the release give the numbers of the paper? | RealEstate10K, 1,648 videos: PSNR within 0.04 dB of the paper in 4 of 4 rows. The pose AUC is up to 0.037 higher, and it changes with the GPU type ([rows](#the-rows-of-the-paper)) |
| How good is a stream with given poses? | Room, 64 views: 30.7 ± 0.2 dB on held-out pictures |
| What does a stream without poses cost? | The same rooms: 2.7 ± 0.3 dB less at the known pose. The rotation error is 0.5 ± 0.2 degrees |
| How fast is it? | 71 views/s over 256 views, and 69 at the end (H200 NVL) |
| What does the cache compression save? | 256 views: 4,926 MB become 334 MB, 93.2 % less |
| What does the model do with a wrong pose? | It hides new points and does not move them: it undoes at most 10 % of the error ([section](#render-and-compare)) |

| Item | Value |
|---|---|
| Paper | Cheng et al., "ReCoSplat: Online Feed-Forward Gaussian Splatting via Render-and-Compare", 3DV 2027, [arXiv 2603.09968](https://arxiv.org/abs/2603.09968) (v2) |
| Code | [peelstnac/ReCoSplat](https://github.com/peelstnac/ReCoSplat/tree/2aed81e3c4a591b487eb2a8630df12124521e229) at `2aed81e`, submodule `third_party/ReCoSplat` |
| Weights | [chfrn/ReCoSplat](https://huggingface.co/chfrn/ReCoSplat/tree/5d0da4d3d2dd58f4fba8622098aa5894a38338f2) at `5d0da4d`: 1,123,228,119 numbers, 4.49 GB, MIT |
| Background | [AnySplat](../../integrations/anysplat/README.md): the offline relative, and the steps [from a 3D Gaussian to a pixel](../../integrations/anysplat/README.md#31-from-a-3d-gaussian-to-a-pixel) |

### Terms

| Term | Meaning here |
|---|---|
| Stream, chunk | The pictures in the order of the camera path, and 8 of them in one step |
| Pose | The camera-to-world matrix of a picture, with x right, y down, z forward |
| Assembly pose | The pose that puts the new Gaussians into the scene: a given pose or a predicted pose |
| Held-out view | A picture that the model never reads. The scores compare it with a render |
| Known pose | The held-out camera stands at its true pose. One similarity transform maps this pose into the world of the model |
| After refinement | 100 small steps then move the held-out camera until the render fits the picture. The paper scores streams without poses in this way |
| K | The focal lengths and the principal point of the camera |

| Input mode | Poses from | K from | Name in the code |
|---|---|---|---|
| Given poses, given K | you | you | `posed_calibrated` |
| Own poses, given K | the model | you | `unposed_calibrated` |
| Own poses, own K | the model | the model (focal lengths) | `unposed_uncalibrated` |

## Core Architecture

The model keeps two things between the chunks: a cache of old attention tokens and the Gaussian scene.
The new chunk reads both. Then it adds to both. No step reads a later picture.

| Step | Input | Output | Upstream code |
|---|---|---|---|
| Picture encoder (DINOv2 ViT-L/14) | 8 pictures, 224 x 224 | 256 patch tokens for each view, 2 focal lengths | [`local_global.py`](https://github.com/peelstnac/ReCoSplat/blob/2aed81e3c4a591b487eb2a8630df12124521e229/recosplat/model/backbone/local_global.py) |
| Attention network, 36 blocks | 261 tokens for each view, the cache | Features of width 2048, the new cache | [`local_global.py`](https://github.com/peelstnac/ReCoSplat/blob/2aed81e3c4a591b487eb2a8630df12124521e229/recosplat/model/backbone/local_global.py) |
| Camera head | Features | One pose for each view | [`camera_head.py`](https://github.com/peelstnac/ReCoSplat/blob/2aed81e3c4a591b487eb2a8630df12124521e229/recosplat/model/heads/camera_head.py) |
| Render and compare | The old scene, the assembly poses, the pictures | 1024 tokens for each view | [`guidance_renderer.py`](https://github.com/peelstnac/ReCoSplat/blob/2aed81e3c4a591b487eb2a8630df12124521e229/recosplat/model/reco/guidance_renderer.py) |
| Point and Gaussian heads | Features, the tokens of the comparison | One Gaussian for each pixel, in the camera frame | [`predictor.py`](https://github.com/peelstnac/ReCoSplat/blob/2aed81e3c4a591b487eb2a8630df12124521e229/recosplat/model/ar/predictor.py) |

Each view therefore adds 224 x 224 = 50,176 Gaussians. The renderer skips each Gaussian with an opacity below 0.005.

### Assembly Poses

The heads give points in the frame of their own camera. The assembly pose moves them into the world:

```math
S_t = S_{t-1} \cup \textcolor{#3078db}{A_t}\,\textcolor{#168874}{G_t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{A_t} &\quad \textcolor{#3078db}{\textbf{assembly pose}\text{: true in training, predicted at inference}}
\\ \textcolor{#168874}{G_t} &\quad \textcolor{#168874}{\textbf{new Gaussians}\text{: predicted in the camera frame}}
\end{aligned}
```

In training, the pose is the true one. With predicted poses, the network would have to learn points and poses through one product.
The paper measures the cost on DL3DV with 32 views. True training poses give 21.35 dB, predicted ones 20.78 dB.
At inference without poses, the network meets a new input: an assembly pose with an error.

A small error already costs much. To first order, a turn and a side step move the picture by this many pixels:

```math
\Delta u = \textcolor{#7d6cc4}{f}\left(\textcolor{#bd601c}{\theta} + \frac{\textcolor{#bd601c}{s}}{\textcolor{#168874}{z}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: in pixels}}
\\ \textcolor{#bd601c}{\theta} &\quad \textcolor{#bd601c}{\textbf{turn error}\text{: in radians}}
\\ \textcolor{#bd601c}{s} &\quad \textcolor{#bd601c}{\textbf{step error}\text{: to the side, in metres}}
\\ \textcolor{#168874}{z} &\quad \textcolor{#168874}{\textbf{depth}\text{: distance of the point}}
\end{aligned}
```

[`pose_gap.py`](pose_gap.py) computes the exact shift and its cost on textures with the spectrum of natural pictures.
At 224 pixels and a field of view of 60 degrees, f is 194 pixels.

| Pose error | Shift (px) | PSNR of a picture against its shifted copy |
|---|---|---|
| Turn of 0.5 degrees | 1.69 | between 33.0 dB (1 px) and 27.3 dB (2 px) |
| Turn of 1 degree | 3.39 | between 27.3 dB (2 px) and 22.3 dB (4 px) |
| Turn of 1 degree and a step of 5 cm at 3 m | 6.62 | between 22.3 dB (4 px) and 18.5 dB (8 px) |

### Render and Compare

A pose alone does not show its error, because each pose is a legal pose. A render shows it.
The model draws the old scene at the assembly pose of the new picture. The heads receive both pictures.
With a right pose they agree. With a wrong pose, one is a shifted copy of the other.
`pose_gap.py` reads the shift back from such a pair. Its error is 0.02 pixels with 5 % noise in the render.

So the signal is in the pair. [`probe.py`](probe.py) measures what the released network does with it.
The stream holds 64 views with given poses. The cameras of the last chunk get a known error.
In this mode the render is the only path from a pose to the heads. The test hides the render and then finds no change in the points.

![The new points undo almost nothing of a pose error. Fewer of them stay visible. The PSNR near the last chunk falls](figures/probe.png)

| Error of the last 8 poses | Undone, real videos | Undone, rooms | Visible points, real videos | Visible points, rooms | PSNR, real videos (dB) | PSNR, rooms (dB) | PSNR with the render hidden: real, rooms (dB) |
|---|---|---|---|---|---|---|---|
| None | no error | no error | 27 ± 2 % | 44 ± 1 % | 24.2 ± 1.0 | 30.7 ± 0.4 | 19.7, 27.3 |
| Turn 0.5 degrees | 2 ± 1 % | 4 ± 1 % | 26 ± 2 % | 47 ± 2 % | 21.9 ± 0.8 | 27.0 ± 0.5 | 19.1, 25.8 |
| Turn 1 degree | 3 ± 1 % | 2 ± 0 % | 19 ± 2 % | 44 ± 4 % | 21.3 ± 0.8 | 24.7 ± 0.6 | 18.6, 24.3 |
| Turn 2 degrees | 4 ± 1 % | 1 ± 1 % | 11 ± 2 % | 33 ± 5 % | 20.9 ± 0.8 | 23.6 ± 0.7 | 17.9, 22.8 |
| Turn 8 degrees | 7 ± 1 % | 1 ± 1 % | 7 ± 2 % | 20 ± 2 % | 19.2 ± 0.7 | 22.0 ± 0.6 | 16.1, 20.1 |
| Step 2 % of the depth | 5 ± 4 % | -2 ± 1 % | 21 ± 2 % | 42 ± 1 % | 20.7 ± 0.8 | 25.4 ± 0.4 | 18.2, 24.2 |
| Step 8 % of the depth | -2 ± 5 % | -1 ± 1 % | 9 ± 2 % | 26 ± 1 % | 20.0 ± 0.9 | 24.1 ± 0.4 | 16.6, 21.9 |

Three results follow from 64 real videos and 16 rooms:

1. The points do not move back. The heads undo 1 to 7 % of a turn.
2. The points become transparent. At 8 degrees, 7 % instead of 27 % of the new points stay visible in the real videos.
3. The comparison still helps. At each error, the PSNR is higher than with a hidden render.

This fits the training, where each assembly pose was the true one. A render at a wrong pose did not occur there.
The module helps the scene to stay consistent. It does not replace good poses.

"Render hidden" replaces the render by the learned signal "no scene yet". It is an intervention on the released weights.
The paper trains a second model without the module. With own poses on DL3DV (32 views), it loses 0.485 dB: 21.932 dB against 22.417 dB.

### The KV Cache and Its Compression

In a global attention layer, each token of the new chunk looks at all old tokens. The layer needs a key and a value of each old token.
A cache keeps them, so the network does not compute them again. The result does not change: a test compares both ways.
The size grows with the number of views:

```math
B = 2\,\textcolor{#7d6cc4}{L}\,\textcolor{#3078db}{V}\cdot 261\cdot 1024\cdot 2\ \text{bytes}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{caching layers}\text{: 18, or 8 after the truncation}}
\\ \textcolor{#3078db}{V} &\quad \textcolor{#3078db}{\textbf{views in the cache}\text{: all, or a selection}}
\end{aligned}
```

One view in one layer needs 1.07 MB: keys and values, 261 tokens, width 1024, 2 bytes for each number.
ReCoSplat makes both factors smaller:

| Step | Rule | 64 views | 256 views | 600 views |
|---|---|---|---|---|
| No compression | 18 layers keep all views | 1,232 MB | 4,926 MB | 11,546 MB |
| Early-layer truncation | The first 10 layers keep nothing. L falls from 18 to 8 | 547 MB | 2,189 MB | 5,131 MB |
| Selective retention | 8 views of the first chunk stay, then 1 view of each chunk. V falls from 256 to 39 | 289 MB | 750 MB | 1,578 MB |
| Both (released) | L = 8, V = 39 at 256 views | 128 MB | 334 MB | 701 MB |

[`kv_cache.py`](kv_cache.py) counts these bytes. The running model holds exactly the same number in all 40 measured cases.

![Cache size, peak GPU memory and speed against the number of views, for the four cache policies](figures/cache_and_speed.png)

The scene is now the larger state. Each view adds 5.02 MB of Gaussians, so 256 views hold 1,284 MB against 333.5 MB of cache.

## Prerequisites

| Need | Value |
|---|---|
| GPU | NVIDIA with compute capability 7.0 or higher, and 10 GB of memory for 64 views |
| Attention kernel | Upstream asks for flash attention in bfloat16: capability 8.0 or higher. [`upstream.py`](upstream.py) computes the attention in float32 on older GPUs. The PSNR then changes by at most 0.02 dB on average ([measured](#attention-in-float32)) |
| Disk | 11 GB in `$IMV_DATA/recosplat`, and 17 GB more while the script builds |
| Tools | [pixi](https://pixi.sh) for the repository. The install script gets uv and the CUDA 12.4 compiler itself |
| Internet | For the install script. The jobs `probe` and `re10k` also load pictures |
| AnySplat rows | The environment of [`integrations/anysplat/install_env.sh`](../../integrations/anysplat/install_env.sh) |

No account and no token is necessary.

## Quickstart

Run each command in the root folder of the repository.

1. Run the CPU tests. They need no weights and no GPU.

   ```bash
   source tools/env.sh
   pixi run --frozen -e pora python -m pytest -q perception/recosplat/tests
   ```

2. Print the cache count and the cost of a pose error.

   ```bash
   pixi run --frozen -e pora python -m perception.recosplat.kv_cache
   pixi run --frozen -e pora python -m perception.recosplat.pose_gap
   ```

3. Build the environment and get the weights. This takes about 11 minutes.

   ```bash
   bash perception/recosplat/install_env.sh
   ```

4. Render a room with 80 true cameras, and run the model on it.

   ```bash
   pixi run --frozen -e pora python -m perception.recosplat.room --out "$IMV_DATA/recosplat/room" --seeds 0
   PYTHONNOUSERSITE=1 "$IMV_DATA/recosplat/venv/bin/python" -m perception.recosplat.kaggle.run_small \
     --scene "$IMV_DATA/recosplat/room/room_s0.npz" --out "$IMV_DATA/recosplat/room"
   ```

5. Look at `held_out.png` and `results.json` in `$IMV_DATA/recosplat/room`.

The experiments below run as Slurm jobs. The smoke run takes one scene of each stage:

```bash
tools/submit.sh --export=ALL,SMOKE=1,RUN=smoke slurms/recosplat.sh
tools/submit.sh --export=ALL,STAGES="tests speed",RUN=speed slurms/recosplat.sh
tools/submit.sh --export=ALL,STAGES="tests probe",RUN=probe slurms/recosplat.sh
tools/submit.sh --array=0-5 --export=ALL,STAGES="experiment anysplat",RUN=main slurms/recosplat.sh
tools/submit.sh --array=0-1 --export=ALL,STAGES=re10k,PROTOCOLS=re10k_64,RUN=re10k_64v slurms/recosplat.sh
tools/submit.sh --array=0-2 --export=ALL,STAGES=re10k,PROTOCOLS=re10k_128,P_RE10K=5,RUN=re10k_128v slurms/recosplat.sh
tools/submit.sh --array=0-1 --export=ALL,STAGES=re10k,MODES=posed_calibrated,P_RE10K=3,RUN=re10k_posed slurms/recosplat.sh
tools/submit.sh --time=0-01:00:00 --export=ALL,STAGES=float32,RUN=float32 slurms/recosplat.sh
```

Submit the last line to another GPU type than the 64-view rows. It shows how much the GPU type changes the scores.

| Run | Slurm job | GPUs | Time |
|---|---|---|---|
| smoke | 26292723 | 1 x A100 80GB PCIe | 33 min |
| speed | 26292049 | 1 x H200 NVL | 15 min |
| probe | 26292257 | 4 x H200 NVL | 11 min |
| main | 26292048 | 6 nodes with 1 x H200 NVL | 2 h 24 min (slowest node) |
| re10k_64v | 26292259 | 2 nodes with 4 x H200 NVL | 2 h 47 min |
| re10k_128v | 26292261 | 3 nodes with 4 x A100 80GB | 3 h 56 min |
| re10k_posed | 26292384 | 2 nodes with 4 x A100 40GB | 25 min |
| float32 | 26301814 | 4 x H200 NVL | 16 min |

Then draw the tables and figures:

```bash
R=$IMV_DATA/recosplat/runs
pixi run --frozen -e pora python -m perception.recosplat.report --main "$R/main" --speed "$R/speed" --probe "$R/probe" \
  --re10k "$R/re10k_64v" "$R/re10k_128v" --re10k-check "$R/re10k_posed" --expected third_party/ReCoSplat/results \
  --float32 "$R/float32"
```

[`kaggle/notebooks/`](kaggle/notebooks/recosplat-online-gaussian-splatting.ipynb) holds an end-to-end demonstration for one T4.
It runs the model on one room and shows held-out views, a flight around the scene and depth maps.
It then measures the quality, the cache and the probe, and compares them with the paper.
A T4 computes the attention in float32. [`kaggle/proof/proof.json`](kaggle/proof/proof.json) records two complete runs of the notebook with this kernel.

## API/Interface

```python
import torch
from perception.recosplat import upstream as U

encoder = U.load_model("cuda")                   # released weights, released cache policy
U.set_mode(encoder, "unposed_calibrated")        # one of the three input modes
r = U.run_stream(encoder, images, K)             # images (V, 3, 224, 224) in [0, 1]; K (3, 3), divided by the image size
scene = U.prune(r.gaussians)                     # the Gaussians that the renderer keeps
T = torch.tensor(r.T_wc[:1], dtype=torch.float32, device="cuda")
picture, alpha = U.render(scene, T, torch.tensor(K, dtype=torch.float32))
```

| Call | Does |
|---|---|
| `set_mode(encoder, mode)` | Selects who gives the poses and who gives K |
| `set_policy(encoder, policy)` | Selects one of the four cache policies of the table above |
| `run_stream(encoder, images, K, T_wc, first, chunk)` | One pass over the stream. `T_wc` only with given poses. The first chunk has 8 views, later ones 4 to 8 |
| `StreamResult` | `gaussians`, `T_wc`, `focal`, `depth`, `scale`, the seconds and the cache bytes of each chunk, the peak memory |
| `prune`, `render` | The visible Gaussians, and their picture at any pose. `render` is differentiable in the pose |

| File | Content |
|---|---|
| [`kv_cache.py`](kv_cache.py) | The count of the cache, and a small attention layer with and without a cache (NumPy) |
| [`pose_gap.py`](pose_gap.py) | The shift of a wrong pose, its cost, and the shift that a pair of pictures shows (NumPy) |
| [`upstream.py`](upstream.py) | Loads and calls the released model, and measures time, memory and cache |
| [`room.py`](room.py), [`views.py`](views.py), [`refine.py`](refine.py) | The room, the streams with all scores, the refinement of held-out cameras |
| [`experiment.py`](experiment.py), [`anysplat_compare.py`](anysplat_compare.py) | Both models on the same streams |
| [`speed.py`](speed.py), [`probe.py`](probe.py) | Speed and memory, and the pose-error probe |
| [`re10k.py`](re10k.py), [`crosscheck.py`](crosscheck.py), [`fetch.py`](fetch.py) | The rows of the paper, the check of the own code against the upstream scores, the downloads |
| [`report.py`](report.py) | Writes [`results/`](results/) and [`figures/`](figures/) |
| [`kaggle/`](kaggle/) | The Kaggle notebook: builder, measurements, pictures, the record of its test runs |

Upstream processes a stream in one call and reserves the cache for its known length. The computation stays causal: a test adds later views and finds the same early Gaussians.

## Verification

### The Rows of the Paper

RealEstate10K is the one data set of the paper with an open copy and no agreement to accept.
The stage `re10k` runs the upstream evaluation without changes on all its scenes.
The rows with 64 views ran on H200 NVL GPUs, the rows with 128 views on A100 80GB GPUs.

| Protocol | Poses | Number | Paper | Measured | Difference | Scenes |
|---|---|---|---|---|---|---|
| 64 views | own | PSNR (dB) | 25.705 | 25.686 | -0.019 | 1648 of 1648 |
| 64 views | own | SSIM | 0.873 | 0.873 | +0.000 | 1648 of 1648 |
| 64 views | own | LPIPS | 0.128 | 0.128 | -0.000 | 1648 of 1648 |
| 128 views | own | PSNR (dB) | 24.713 | 24.736 | +0.023 | 1648 of 1648 |
| 128 views | own | SSIM | 0.844 | 0.846 | +0.002 | 1648 of 1648 |
| 128 views | own | LPIPS | 0.155 | 0.154 | -0.001 | 1648 of 1648 |
| 64 views | given | PSNR (dB) | 25.830 | 25.816 | -0.014 | 1648 of 1648 |
| 64 views | given | SSIM | 0.884 | 0.884 | +0.000 | 1648 of 1648 |
| 64 views | given | LPIPS | 0.120 | 0.120 | -0.000 | 1648 of 1648 |
| 128 views | given | PSNR (dB) | 24.957 | 24.917 | -0.040 | 1648 of 1648 |
| 128 views | given | SSIM | 0.864 | 0.865 | +0.001 | 1648 of 1648 |
| 128 views | given | LPIPS | 0.143 | 0.142 | -0.001 | 1648 of 1648 |
| 64 views | own | Pose AUC at 5 degrees | 0.689 | 0.726 | +0.037 | 1648 of 1648 |
| 64 views | own | Pose AUC at 10 degrees | 0.839 | 0.858 | +0.019 | 1648 of 1648 |
| 64 views | own | Pose AUC at 20 degrees | 0.917 | 0.926 | +0.009 | 1648 of 1648 |
| 128 views | own | Pose AUC at 5 degrees | 0.666 | 0.676 | +0.010 | 1648 of 1648 |
| 128 views | own | Pose AUC at 10 degrees | 0.823 | 0.828 | +0.005 | 1648 of 1648 |
| 128 views | own | Pose AUC at 20 degrees | 0.905 | 0.907 | +0.002 | 1648 of 1648 |

The upstream repository accepts a difference of 0.10 dB in PSNR and 0.005 in SSIM, LPIPS and pose AUC. All 12 picture scores are inside.
4 of the 6 pose values are outside. All of them are higher than in the paper, by up to 0.037.
With 128 views, 13 videos have a camera at the place of the first camera. Their translation error has no value, and the metric counts them as failed.

The GPU type explains a part of the pose difference. Two facts make this check possible:

1. GPUs of one type give equal rows. The 1,648 videos with 128 views and given poses give the same scores on A100 80GB and A100 40GB.
2. The camera head gives the same poses with and without given poses. The pose error of each video is equal in both modes.

So a run with given poses also measures the pose AUC. The same videos with 64 views ran on a second GPU type:

| Number | H200 NVL | A100 40GB | Paper |
|---|---|---|---|
| PSNR, given poses (dB) | 25.816 | 25.824 | 25.830 |
| Pose AUC at 5 degrees | 0.726 | 0.700 | 0.689 |
| Pose AUC at 10 degrees | 0.858 | 0.844 | 0.839 |
| Pose AUC at 20 degrees | 0.926 | 0.920 | 0.917 |

Between the two types, the pose error of one video moves by 0.50 degrees on average.
The largest change is 2.42 degrees. The PSNR of one video moves by 0.04 dB on average. The picture scores stay inside the upstream limit.
The pose AUC at 5 degrees moves by 0.027, 5 times the upstream limit. The upstream repository names no GPU for its evaluation.

The own loader and renderer of this folder also scored 20 videos with given poses on each GPU type.
The mean difference from the upstream scores is -0.01 dB (H200 NVL) and -0.03 dB (A100 40GB).
The largest difference in one video is 0.22 dB.

| Data set of the paper | Access |
|---|---|
| RealEstate10K | Open copy of the pixelSplat chunks: used here |
| ACID | Open copy of 176 GB. The paper reports only poses for it: not used here |
| DL3DV-Benchmark | The Hugging Face page asks for an agreement to its terms |
| ScanNet | A signed agreement to the terms of use |
| ScanNet++ | An account and an application for access |

### Streams with Exact Ground Truth

Three MuJoCo scenes give the streams. The room has natural textures and seven objects on three quarters of a circle.
The gate course comes from the [AnySplat tutorial](../../integrations/anysplat/README.md#72-scenes), with an orbit (60 degrees) and a flythrough (90 degrees).
Each row is a mean over 16 scenes with the 95 % interval. Both models see the same views and the same 16 held-out pictures.

![Rotation error and PSNR against the number of views for the three input modes and AnySplat](figures/modes.png)

| Scene | Views | Model and input | Rotation error (deg) | Depth AbsRel | PSNR, known pose (dB) | PSNR, after refinement (dB) | LPIPS, known pose |
|---|---|---|---|---|---|---|---|
| room | 8 | ReCoSplat: given poses, given K | given | 0.078 ± 0.001 | 27.2 ± 0.3 | not necessary | 0.119 |
| room | 8 | ReCoSplat: own poses, given K | 0.41 ± 0.20 | 0.078 ± 0.001 | 26.4 ± 0.2 | 27.2 ± 0.3 | 0.142 |
| room | 8 | ReCoSplat: own poses, own K | 0.53 ± 0.17 | 0.082 ± 0.003 | 24.1 ± 0.6 | 26.6 ± 0.2 | 0.217 |
| room | 8 | AnySplat (offline): own poses, own K | 1.89 ± 0.04 | 0.141 ± 0.005 | 17.4 ± 0.3 | 20.9 ± 0.2 | 0.460 |
| room | 64 | ReCoSplat: given poses, given K | given | 0.075 ± 0.001 | 30.7 ± 0.2 | not necessary | 0.063 |
| room | 64 | ReCoSplat: own poses, given K | 0.51 ± 0.16 | 0.075 ± 0.001 | 28.1 ± 0.4 | 29.9 ± 0.2 | 0.109 |
| room | 64 | ReCoSplat: own poses, own K | 0.55 ± 0.21 | 0.085 ± 0.004 | 24.1 ± 1.0 | 28.1 ± 0.5 | 0.224 |
| room | 64 | AnySplat (offline): own poses, own K | 2.07 ± 0.04 | 0.121 ± 0.003 | 17.9 ± 0.3 | 22.5 ± 0.3 | 0.434 |
| orbit, fine | 8 | ReCoSplat: given poses, given K | given | 0.155 ± 0.031 | 15.6 ± 0.6 | not necessary | 0.282 |
| orbit, fine | 8 | ReCoSplat: own poses, given K | 0.90 ± 0.29 | 0.155 ± 0.031 | 13.7 ± 0.5 | 15.3 ± 0.6 | 0.391 |
| orbit, fine | 8 | ReCoSplat: own poses, own K | 0.86 ± 0.29 | 0.151 ± 0.030 | 13.1 ± 0.5 | 14.8 ± 0.4 | 0.427 |
| orbit, fine | 8 | AnySplat (offline): own poses, own K | 1.61 ± 0.10 | 0.098 ± 0.006 | 9.7 ± 0.1 | 12.6 ± 0.2 | 0.546 |
| orbit, fine | 64 | ReCoSplat: given poses, given K | given | 0.168 ± 0.008 | 20.6 ± 0.3 | not necessary | 0.111 |
| orbit, fine | 64 | ReCoSplat: own poses, given K | 0.61 ± 0.25 | 0.167 ± 0.008 | 17.2 ± 0.5 | 19.8 ± 0.3 | 0.193 |
| orbit, fine | 64 | ReCoSplat: own poses, own K | 0.74 ± 0.19 | 0.162 ± 0.007 | 14.1 ± 0.6 | 17.6 ± 0.5 | 0.333 |
| orbit, fine | 64 | AnySplat (offline): own poses, own K | 1.64 ± 0.07 | 0.067 ± 0.005 | 10.1 ± 0.1 | 14.8 ± 0.1 | 0.478 |
| flythrough, fine | 8 | ReCoSplat: given poses, given K | given | 0.188 ± 0.013 | 10.8 ± 0.1 | not necessary | 0.629 |
| flythrough, fine | 8 | ReCoSplat: own poses, given K | 9.54 ± 3.03 | 0.188 ± 0.013 | 10.3 ± 0.2 | 12.7 ± 0.2 | 0.662 |
| flythrough, fine | 8 | ReCoSplat: own poses, own K | 34.32 ± 23.48 | 0.197 ± 0.012 | 9.7 ± 0.2 | 11.1 ± 0.3 | 0.737 |
| flythrough, fine | 8 | AnySplat (offline): own poses, own K | 9.15 ± 3.57 | 0.094 ± 0.006 | 9.2 ± 0.2 | 12.2 ± 0.3 | 0.673 |
| flythrough, fine | 64 | ReCoSplat: given poses, given K | given | 0.230 ± 0.007 | 11.4 ± 0.1 | not necessary | 0.663 |
| flythrough, fine | 64 | ReCoSplat: own poses, given K | 5.38 ± 1.98 | 0.251 ± 0.008 | 11.1 ± 0.1 | 13.1 ± 0.1 | 0.674 |
| flythrough, fine | 64 | ReCoSplat: own poses, own K | 10.96 ± 3.26 | 0.291 ± 0.019 | 10.6 ± 0.1 | 11.7 ± 0.1 | 0.736 |
| flythrough, fine | 64 | AnySplat (offline): own poses, own K | 2.94 ± 0.85 | 0.090 ± 0.005 | 9.9 ± 0.1 | 13.9 ± 0.2 | 0.624 |

1. At the known pose with 64 views, given poses are worth 2.7 ± 0.3 dB in the room. On the orbit they are worth 3.4 ± 0.4 dB.
2. More views help with given poses: the room rises from 27.2 to 30.7 dB. With own poses and own K, it stays near 24 dB.
3. A given K is worth 1.8 ± 0.5 dB after the refinement (room, 64 views).
4. Here both models use own poses and own K. After the refinement, ReCoSplat minus AnySplat is +5.6 ± 0.5 dB in the room.
   On the orbit it is +2.7 ± 0.5 dB, on the flythrough -2.2 ± 0.2 dB. AnySplat sees all views at once, with four times the pixels.
5. Both models score low on the flythrough. Its path, its field of view and its texture all differ from the room.
   So this test does not separate the causes.

The rotation error follows one similarity transform of all camera centres. The depth error takes the best scale of each picture.
All groups, also the ones with coarse and without texture, are in [`results/modes.json`](results/modes.json). There, a focal error is the mean of the x and the y direction.

![Held-out views after 64 views: true picture, ReCoSplat in three modes, AnySplat](figures/held_out_views.png)

Longer streams of the same scenes, 320 pictures on the path, 8 scenes for each row:

| Scene | Views | Model and input | Rotation error (deg) | Depth AbsRel | PSNR, known pose (dB) | PSNR, after refinement (dB) | LPIPS, known pose |
|---|---|---|---|---|---|---|---|
| room | 64 | ReCoSplat: given poses, given K | given | 0.076 ± 0.003 | 30.7 ± 0.3 | not necessary | 0.066 |
| room | 64 | ReCoSplat: own poses, given K | 0.66 ± 0.33 | 0.076 ± 0.002 | 28.3 ± 0.6 | 29.9 ± 0.4 | 0.108 |
| room | 64 | ReCoSplat: own poses, own K | 0.60 ± 0.28 | 0.086 ± 0.005 | 24.2 ± 1.8 | 28.1 ± 0.9 | 0.229 |
| room | 64 | AnySplat (offline): own poses, own K | 2.08 ± 0.10 | 0.123 ± 0.003 | 18.0 ± 0.6 | 22.6 ± 0.4 | 0.443 |
| room | 128 | ReCoSplat: given poses, given K | given | 0.072 ± 0.003 | 30.8 ± 0.3 | not necessary | 0.063 |
| room | 128 | ReCoSplat: own poses, given K | 0.53 ± 0.26 | 0.073 ± 0.003 | 26.7 ± 0.9 | 29.4 ± 0.6 | 0.138 |
| room | 128 | ReCoSplat: own poses, own K | 0.99 ± 0.24 | 0.082 ± 0.008 | 23.6 ± 1.6 | 27.5 ± 1.1 | 0.248 |
| room | 128 | AnySplat (offline): own poses, own K | 2.13 ± 0.04 | 0.118 ± 0.004 | 18.0 ± 0.6 | 22.7 ± 0.4 | 0.442 |
| room | 256 | ReCoSplat: given poses, given K | given | 0.073 ± 0.003 | 29.3 ± 0.8 | not necessary | 0.086 |
| room | 256 | ReCoSplat: own poses, given K | 0.52 ± 0.26 | 0.073 ± 0.002 | 24.7 ± 0.9 | 27.9 ± 0.7 | 0.197 |
| room | 256 | ReCoSplat: own poses, own K | 0.83 ± 0.41 | 0.082 ± 0.007 | 22.7 ± 1.2 | 26.4 ± 1.0 | 0.290 |

With given poses, the room keeps 29.3 dB at 256 views. With own poses, the score at the known pose falls from 28.3 to 24.7 dB.
The paper shows the same order on DL3DV: the loss from 32 to 256 views is larger without poses.

### Speed and Memory

One H200 NVL, stream without poses, chunks of 8, median of 5 runs:

| Views | Speed, whole stream (views/s) | Speed, last chunk (views/s) | Last chunk, no compression | Peak memory (GiB) | Peak memory, no compression |
|---|---|---|---|---|---|
| 8 | 81.4 | 81.4 | 81.1 | 6.6 | 6.6 |
| 64 | 75.8 | 73.0 | 66.7 | 7.2 | 8.3 |
| 128 | 73.5 | 70.8 | 58.7 | 7.9 | 10.0 |
| 256 | 71.5 | 68.6 | 47.9 | 9.6 | 13.8 |
| 400 | 69.5 | 63.8 | 38.8 | 12.3 | 19.0 |
| 600 | 67.7 | 62.6 | 32.2 | 15.2 | 25.0 |

The paper reports 45.1 views/s over 256 views and 41.1 at the end, on an RTX 6000 Ada. Here the two values are 71.5 and 68.6.
At 600 views, the compression saves 9.8 GiB of peak memory. The paper gives 22.3 GiB without it and less than 12 GiB with it.
The peak here is higher, 15.2 GiB with compression. The stream keeps 10.8 million visible Gaussians, and the render of the old scene loads all of them.
With chunks of 4, the speed is 54.2 views/s over 256 views.

### Attention in Float32

A GPU below compute capability 8.0, for example the T4 of Kaggle, has no flash attention in bfloat16.
There, [`upstream.py`](upstream.py) computes each attention call in float32. The weights stay the same.
The stage `float32` runs both kernels on one GPU type (H200 NVL). It uses the same 16 rooms and 16 textured orbits.

| Scene | Views | Input | Rotation error (deg): bfloat16, float32 | PSNR, known pose (dB): bfloat16, float32 | Float32 minus bfloat16, known pose (dB) | Float32 minus bfloat16, after refinement (dB) |
|---|---|---|---|---|---|---|
| room | 8 | given poses, given K | given | 27.2, 27.2 | +0.00 ± 0.01 | not necessary |
| room | 8 | own poses, given K | 0.41, 0.53 | 26.4, 26.3 | -0.00 ± 0.03 | -0.01 ± 0.01 |
| room | 8 | own poses, own K | 0.53, 0.74 | 24.1, 24.1 | +0.00 ± 0.07 | +0.02 ± 0.03 |
| room | 64 | given poses, given K | given | 30.7, 30.8 | +0.01 ± 0.01 | not necessary |
| room | 64 | own poses, given K | 0.51, 0.44 | 28.1, 28.1 | +0.01 ± 0.03 | -0.02 ± 0.02 |
| room | 64 | own poses, own K | 0.55, 0.64 | 24.1, 24.1 | +0.01 ± 0.02 | -0.00 ± 0.04 |
| orbit, fine | 8 | given poses, given K | given | 15.6, 15.6 | -0.01 ± 0.01 | not necessary |
| orbit, fine | 8 | own poses, given K | 0.90, 1.14 | 13.7, 13.7 | -0.01 ± 0.02 | -0.01 ± 0.01 |
| orbit, fine | 8 | own poses, own K | 0.86, 1.08 | 13.1, 13.1 | +0.01 ± 0.03 | +0.00 ± 0.02 |
| orbit, fine | 64 | given poses, given K | given | 20.6, 20.6 | -0.00 ± 0.02 | not necessary |
| orbit, fine | 64 | own poses, given K | 0.61, 0.51 | 17.2, 17.2 | -0.00 ± 0.03 | -0.01 ± 0.01 |
| orbit, fine | 64 | own poses, own K | 0.74, 0.72 | 14.1, 14.1 | -0.00 ± 0.04 | -0.00 ± 0.02 |

1. The picture scores stay. In all 12 rows, the mean PSNR changes by at most 0.02 dB. This holds at the known pose and after the refinement.
2. The poses move a little. The mean rotation error changes by at most 0.25 degrees. The interval of the change excludes zero in 1 row: the room with 8 views, own poses and own K.

### Tests

| Command | Result |
|---|---|
| `pytest perception/recosplat/tests` without a GPU | 56 passed, 1 skipped: the file of GPU tests |
| The same in the environment of `install_env.sh` on a GPU | 67 passed in 27 s on one H200 NVL |

The GPU tests compare the cache bytes with the count, and the own renderer with the upstream one.
They also check that later views leave the early Gaussians as they are.

### Limits

| Limit | Evidence |
|---|---|
| Pose errors stay in the scene | The probe: 1 degree costs 2.9 dB in real videos and 6.0 dB in rooms near the last chunk |
| A wide field of view | Flythrough at 90 degrees: 11.4 dB with given poses. The own focal length is 84 % too long |
| Surfaces without texture | Orbit without texture: the own poses have a rotation error of 72 degrees |
| Memory grows with the stream | The scene keeps each Gaussian: 5.02 MB for each view |
| Size of the pictures | 224 x 224 pixels, the size of the released weights |
| Attention in float32 | GPUs below compute capability 8.0 need it. The PSNR changes by at most 0.02 dB on average, the rotation error by at most 0.25 degrees |

## Licenses and Sources

| Part | License | Use here |
|---|---|---|
| This folder | Apache-2.0 | Own code, written from the paper and from the behavior of the interface |
| ReCoSplat code | None stated: all rights stay with the authors | Submodule, called from a copy. No line of it is in this folder |
| ReCoSplat weights | MIT (model card) | Downloaded, SHA-256 checked |
| gsplat 1.5.3 | Apache-2.0 | Compiled by the install script |
| diff-gaussian-rasterization-w-pose | Inria and MPII, non-commercial research | Only the upstream evaluation (stage `re10k`) calls it |
| lpips 0.1.4, VGG-16 weights of torchvision | BSD | Metric |
| RealEstate10K | Camera data: CC BY 4.0 (Google). Frames: their owners | Loaded for the evaluation, not shown and not stored |
| MuJoCo | Apache-2.0 | Scenes |
