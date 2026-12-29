# ReMemSplat: a Gaussian map that grows with the picture stream

A camera with known poses moves through a scene and sends pictures without an end.
ReMemSplat turns them into one map of 3D Gaussians, 24 pictures at a time, without any optimization for the scene.
It looks at its own map first. New Gaussians appear only where the map is empty or wrong.
Then a second network repairs the Gaussians that the new pictures show.

This lesson runs the released model at a pinned commit. It explains each part with small tested code.
It reproduces the TartanAir rows of the paper. It also measures the model against simulated scenes with exact cameras.

![One chunk of the stream](figures/pipeline.png)

## 1. Overview

| Question | Answer from the runs of this lesson |
|---|---|
| Does the released model give the published numbers? | 4 of 5 TartanAir rows lie within the 95 % interval. V1 with 256 views: 25.13 dB, paper 25.34 dB (section 6.2) |
| What do the two memories add? | A smaller map at the same quality. On TartanAir with 256 views, the map shrinks from 2.34 M to 1.21 M Gaussians. PSNR changes by +0.20 dB (section 6.3) |
| What does the refiner add? | +3.33 dB of PSNR on all 48 trajectories. A stream of 256 views then takes 58 s instead of 7 s (section 6.3) |
| Does the map stop growing when the camera comes back? | Nearly. The same 48 views a second time add 6 % of the first new tokens in the room (section 6.5) |
| How good is it against ReCoSplat and AnySplat? | On the same simulated views, all parts of ReMemSplat give the best PSNR in 11 of 11 rows. ReCoSplat needs 2.9 to 3.6 times more Gaussians at 64 views (section 6.4) |
| How fast is it? | Both memories alone: 83 views per second at 1024 views. All parts: 2.7 views per second (section 6.7) |
| Does it work on a live stream? | The protocol takes the unit of length from all views, also later ones. A unit from chunk 1 alone changes PSNR by -0.42 to +0.88 dB (section 6.6) |

| Item | Value |
|---|---|
| Paper | An et al., "Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval", [arXiv 2612.17335](https://arxiv.org/abs/2612.17335) |
| Upstream | [cvlab-kaist/ReMemSplat](https://github.com/cvlab-kaist/ReMemSplat/tree/329e0a91199395a889de1aa59a562baf6b5a6d0b) at commit `329e0a9`, submodule `third_party/ReMemSplat` |
| Weights | [`honggyuAn/ReMemSplat`](https://huggingface.co/honggyuAn/ReMemSplat/tree/c89744f85fde63e19eaaf44223c732b42ec8c595) at `c89744f`, 1,618,367,602 numbers in the generator file |
| Use of the weights | CC BY-NC 4.0: non-commercial use only. This repository does not contain them |
| Input | Pictures, poses, K, and one length that fixes the unit of the scene |
| Output | Gaussians with position, size, rotation, opacity and colour; a PLY file for any splat viewer |

Words of this document:

| Word | Meaning |
|---|---|
| Stream, chunk | The ordered pictures; 24 pictures that enter the network together |
| View | One picture with its camera |
| Token | A vector of 1536 numbers for one small region. The network turns it into 32 Gaussians |
| Map | All Gaussians so far |
| Held-out view | A picture that the model never sees. The test renders the map in its camera and compares the two pictures |
| PSNR | Picture quality in dB. 3 dB more means half the squared error |

## 2. Core Architecture

### 2.1 The problem: the nearest splat wins

A ray passes through many Gaussians. Each one takes a share of the colour, and the near ones take theirs first.
With opacity $`\alpha_i`$ from near to far, the weight of splat $`i`$ is

```math
w_i = \alpha_i \prod_{j<i} (1 - \alpha_j)
```

Assume that every chunk draws its own copy of a wall, and that each copy has a small depth error.
The picture then shows the nearest copy, not the mean copy. More copies make it worse:

| Copies of the wall | 1 | 2 | 3 | 10 |
|---|---|---|---|---|
| Mean depth error of the visible copy, in units of one error | 0.00 | -0.56 | -0.85 | -1.54 |

Averaging would shrink the error with more pictures. Alpha blending does the opposite.
[`blend.py`](blend.py) holds both formulas. The tests compare them with known values and with a simulation.

### 2.2 The idea on a flat wall

[`flatland.py`](flatland.py) keeps only the core: a wall with a pattern, a moving camera, flat splats, and 10 chunks.
Each patch of a new layer has a random depth error. Three maps compete, and 20 random walls give the means.

| Depth error of a patch | Map | Splats | Views of chunk 1: first, last (dB) | All views (dB) |
|---|---|---|---|---|
| 1 cm | a layer for every chunk | 3200 | 35.4, 28.1 | 25.3 |
| 1 cm | only where the map fails | 1379 | 35.4, 32.9 | 28.3 |
| 1 cm | and old splats get repaired | 929 | 43.3, 50.6 | 51.5 |
| 2 cm | a layer for every chunk | 3200 | 30.3, 23.1 | 20.5 |
| 2 cm | only where the map fails | 1830 | 30.3, 27.1 | 22.8 |
| 2 cm | and old splats get repaired | 996 | 39.4, 45.9 | 45.8 |
| 4 cm | a layer for every chunk | 3200 | 25.4, 18.7 | 16.7 |
| 4 cm | only where the map fails | 2346 | 25.4, 20.6 | 17.9 |
| 4 cm | and old splats get repaired | 1061 | 34.3, 41.2 | 38.7 |
| 8 cm | a layer for every chunk | 3200 | 20.4, 15.2 | 14.0 |
| 8 cm | only where the map fails | 2763 | 20.4, 15.8 | 14.6 |
| 8 cm | and old splats get repaired | 1224 | 28.3, 34.1 | 31.0 |

![The flat world: number of splats, and quality of the first views](figures/flatland.png)

- A layer for every chunk destroys the first views, because new errors land in front of old splats.
- The render test saves splats. It cannot remove a wrong splat that already stands in front.
- Only the repair step moves old splats. With it, later pictures improve the first views.

The same three steps exist in the real model. The next sections show them.

### 2.3 Spatial memory: look before you build

Before a chunk enters, the model renders its map into the 24 new cameras. Each patch of 14 x 14 pixels gets two numbers:
the empty share $`1 - a`$, and the mean colour error $`e`$. The need for new Gaussians is

```math
n = \max\!\left(1 - a,\ \frac{e - 0.03}{0.07}\right), \qquad
s = \mathrm{sigmoid}\big(\mathrm{MLP} + 10\,(n - 0.1)\big)
```

The second term stays between 0 and 1. The small network MLP also sees the picture features of the patch.
It starts at zero, so the training starts from the plain rule and then corrects it.

```python
import numpy as np
from perception.rememsplat import memory as M

alpha = np.array([1.0, 1.0, 0.0])   # covered, covered, empty
error = np.array([0.02, 0.20, 0.0]) # right colour, wrong colour, nothing there
print(M.need(alpha, error))                              # [0. 1. 1.]
print(M.selection_score(M.need(alpha, error)).round(2))  # [0.27 1.   1.  ] before the training
```

The scores decide how many tokens start: $`K = 0.8 \sum s`$. A weighted k-means then places them.
Patches with a high score pull the cluster centres, so tokens gather where the map fails.
The first chunk has no map. It starts one token for each patch: 24 x 18 x 18 = 7776 tokens, or 248,832 Gaussians.

[`memory.py`](memory.py) writes these steps in NumPy. The tests compare each one with the released functions.

### 2.4 Token memory: ask the old tokens that can see you

The decoder builds new Gaussians from picture features. It also reads old tokens, so that it knows the near parts of the map.
Reading all of them costs too much. The rule is a vote: project each old token into the 24 cameras and count the hits.
The 2048 tokens with the most votes join the decoder. Random numbers break ties.

```python
import numpy as np
from perception.rememsplat import memory as M

K = np.array([[100.0, 0, 50], [0, 100, 50], [0, 0, 1]])
cameras = np.stack([np.eye(4)] * 3)
cameras[1, :3, :3] = np.diag([-1.0, 1, -1])  # camera 2 looks backwards
cameras[2, 0, 3] = 5.0                       # camera 3 stands 5 m to the right
tokens = np.array([[0.0, 0, 2], [2.5, 0, 6], [0, 9, 1]])
print(M.views_that_see(tokens, cameras, K, 100))  # [1 2 0]
```

The vote knows no occlusion. A token behind a wall counts as visible.

### 2.5 Refiner: repair what the new pictures show

Both memories decide what to add. Wrong old Gaussians stay in the way, as in section 2.2.
The refiner changes them in four steps:

1. Choose the Gaussians: all new ones, and old ones with a summed weight $`w`$ above 0.01 in the new views.
2. Render them together with the fixed rest. Compare the pictures with the truth in the chunk and in old views.
3. Give each Gaussian the error at its place. Let it talk to its 8 nearest neighbours.
4. Add a small change to its position, size, rotation, opacity and colour. Repeat from step 2, four times in total.

Step 1 needs the weight of each Gaussian in each picture. One backward pass gives all of them, because the picture is
linear in the colours: $`\partial\,\mathrm{pixel} / \partial\,\mathrm{colour}_i = w_i`$. A test in `tests/test_blend.py` shows it.

### 2.6 What grows with the stream

| Part | Size | Grows with |
|---|---|---|
| Map of the generator | 92 bytes for each Gaussian (23 numbers) | new content |
| Map of the refiner | 236 bytes for each Gaussian (59 numbers, finer colour model) | new content |
| Token store | 1536 numbers for each token, and its 32 Gaussians | new content; nothing leaves the store |
| Old views of the refiner | all old views, up to 1000 | number of views: the time of a chunk grows |
| Picture network and decoder | fixed for a chunk | nothing |

## 3. Prerequisites

| Item | Value |
|---|---|
| GPU | NVIDIA, compute capability 7.0 or newer. Peak memory: 7.9 GiB for both memories at 128 views, 53.0 GiB for all parts at 1024 views (section 6.7). The longest TartanAir trajectory needs 97.9 GiB (section 8) |
| Disk | 14 GB for the environment and the weights under `$IMV_DATA/rememsplat` |
| Software | Linux, [pixi](https://pixi.sh). The install script brings Python 3.10, torch 2.6.0 with CUDA 12.4 and the compiler |
| Settings | `IMV_DATA` names the folder for large data (default `~/imv_data`) |

Licenses of everything that this lesson runs or downloads. The repository contains none of the weights and pictures,
except the small samples in `figures/`.

| Part | License | Consequence |
|---|---|---|
| ReMemSplat code, `329e0a9` | Apache-2.0 | Free use; the lesson runs a copy of the commit |
| ReMemSplat weights, `c89744f` | CC BY-NC 4.0, they contain the Depth Anything 3 Giant weights | Non-commercial use only. Do not pass them on as part of a product |
| ReSplat code with `pointops`, `cae7ddc` | MIT | Free use; the refiner calls its update blocks |
| Depth Anything 3 code, `3d835ec` | Apache-2.0 | Free use |
| DA3NESTED-GIANT-LARGE weights, `8615eef` | CC BY-NC 4.0 | Non-commercial use only. Necessary for your own pictures and for TartanAir |
| TartanAir and TartanAir V2 | CC BY 4.0 on the project page; the download repository carries a BSD-3-Clause tag | Name the authors (section 9) |
| VGG-16 weights for LPIPS | torchvision, BSD-3-Clause; LPIPS package BSD-2-Clause | Free use |

## 4. Quickstart

Run all commands from the repository root.

1. Build the environment. It takes about 15 minutes and fetches 7 GB of weights.

   ```bash
   bash perception/rememsplat/install_env.sh
   ```

2. Render a small room with 80 views in MuJoCo. The files of this quickstart go to `$IMV_DATA/rememsplat/quickstart`.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   OUT=$IMV_DATA/rememsplat/quickstart
   MUJOCO_GL=egl pixi run --frozen -e pora python -m perception.recosplat.room --out "$OUT" --seeds 0 --views 80
   ```

3. Stream the room through the model. The demo holds out every fifth view.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   OUT=$IMV_DATA/rememsplat/quickstart
   PY=$IMV_DATA/rememsplat/venv/bin/python
   $PY -m perception.rememsplat.demo --scene "$OUT/room_s0.npz" --out "$OUT/room"
   ```

   The folder `room` now holds three files. `map.ply` opens in any splat viewer.
   `held_out.png` shows true pictures above rendered ones. `summary.json` holds the numbers.
   The run of this lesson ([`results/demo.json`](results/demo.json)) gave PSNR 31.68 dB on 16 held-out views. The map holds 421,921 Gaussians after 64 views.
   Another GPU can change the last digits.

4. Use your own pictures. The model reads the `transforms.json` of nerfstudio, which COLMAP tools can write.
   This example writes the room in that format first. The second command fetches 6.8 GB (non-commercial license).

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   OUT=$IMV_DATA/rememsplat/quickstart
   PY=$IMV_DATA/rememsplat/venv/bin/python
   $PY -m perception.rememsplat.demo --scene "$OUT/room_s0.npz" --export "$OUT/pictures"
   $PY -m perception.rememsplat.fetch depth --out "$OUT/da3"
   $PY -m perception.rememsplat.demo --transforms "$OUT/pictures/transforms.json" --depth-model "$OUT/da3" \
     --out "$OUT/from_pictures"
   ```

   Here a depth network estimates the unit of length, because real pictures have no exact depth. Its unit is 3.2679 m, and the exact depth gives 3.2675 m. The held-out PSNR is 31.64 dB.

5. Repeat all measurements on a Slurm cluster. One call uses all GPUs of a node.

   ```bash
   sbatch --export=ALL,RUN=main slurms/rememsplat.sh
   ```

6. Write the result files and the figures from the run folder.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   pixi run --frozen -e pora python -m perception.rememsplat.report --run "$IMV_DATA/rememsplat/runs/main"
   ```

## 5. API/Interface

| File | Content |
|---|---|
| [`blend.py`](blend.py), [`memory.py`](memory.py), [`flatland.py`](flatland.py) | The ideas of section 2 in NumPy |
| [`upstream.py`](upstream.py) | The released model: `load_model`, `set_variant`, `prepare`, `run_stream`, `render` |
| [`demo.py`](demo.py) | One stream in, one map out |
| [`experiment.py`](experiment.py) | Simulated streams, parts on and off, wrong unit, repeated views |
| [`benchmark.py`](benchmark.py) | TartanAir with the protocol and the metric code of the authors |
| [`fetch.py`](fetch.py) | Downloads with pinned commits and checksums; single trajectories out of remote zip files |
| [`report.py`](report.py) | `results/*.json`, the figures and the tables of this document |
| [`slurms/rememsplat.sh`](../../slurms/rememsplat.sh) | All GPU stages |

The model as a Python object. Save the code below as `example.py` and run it from the repository root:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PYTHONPATH=. "$IMV_DATA/rememsplat/venv/bin/python" example.py
```

```python
import os

import numpy as np
from perception.rememsplat import upstream as U

d = np.load(os.path.expandvars("$IMV_DATA/rememsplat/quickstart/room_s0.npz"))
model = U.load_model(refiner=True)
U.set_variant(model, "full")
data = U.prepare(model, d["rgb"], d["K"], d["T_wc"], d["depth"])
result = U.run_stream(model, data)
print(result.chunk_tokens, result.map_sizes)  # new tokens of each chunk, Gaussians after each chunk
```

| Argument | Shape | Meaning |
|---|---|---|
| `rgb` | (V, H, W, 3), uint8 | Pictures in capture order |
| `K` | (3, 3) | Focal lengths and centre in pixels of `rgb` |
| `T_wc` | (V, 4, 4) | Camera-to-world matrices, axes right, down, forward |
| `depth` | (V, H, W), metres | Only its median sets the unit. An estimate is enough (section 6.6) |

`set_variant` takes a row of `upstream.VARIANTS`:

| Variant | Parts |
|---|---|
| `full` | Everything, released settings |
| `generator` | Both memories, no refiner: the fast choice |
| `spatial`, `chunks` | Without the token memory; without both memories |
| `chunks_refined` | Refiner only |
| `full_history48`, `full_history96` | The refiner compares with at most 48 or 96 old views, not 1000 |
| `full_steps1`, `full_steps2` | Fewer refiner steps |

## 6. Verification

All numbers below come from [`results/`](results/). An interval is the 95 % Student interval over scenes or trajectories.
[`tests/test_readme.py`](tests/test_readme.py) compares each table with the result files.

### 6.1 Tests

The tests of the NumPy code need no GPU and no weights:

```bash
PYTHONNOUSERSITE=1 pixi run --frozen -e pora python -m pytest -q perception/rememsplat/tests
```

The environment of the install script also runs the tests against the released code and the released weights:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PYTHONNOUSERSITE=1 "$IMV_DATA/rememsplat/venv/bin/python" -m pytest -q perception/rememsplat/tests
```

| Where | Result |
|---|---|
| CPU, environment `pora` | 52 passed, 2 skipped in 4.42 s |
| GPU, environment of the install script | 62 passed in 121.61 s on one NVIDIA H200 NVL |

The GPU tests check token counts, the world frame, the unit of length, repeated views and the refiner.

### 6.2 The published rows on TartanAir

The protocol of the paper holds out every third frame. The other frames enter in chunks of 24, at 252 x 252 pixels.
The metric code is the one of the authors. LPIPS is a learned distance between pictures; lower is better.

| Data set, input views | Trajectories | PSNR (dB) | Paper | SSIM | Paper | LPIPS | Paper | Gaussians (M) | Paper |
|---|---|---|---|---|---|---|---|---|---|
| V1, 128 | 54 | 26.05 ± 1.03 | 26.66 | 0.788 | 0.802 | 0.230 | 0.298 | 0.58 | 0.80 |
| V1, 256 | 48 | 25.13 ± 0.99 | 25.34 | 0.763 | 0.778 | 0.259 | 0.237 | 1.03 | 1.37 |
| V1, 512 | 30 | 23.45 ± 1.02 | 23.80 | 0.726 | 0.739 | 0.295 | 0.261 | 1.91 | 2.36 |
| V1, all, 96 old views | 54 | 22.13 ± 1.01 | 24.37 | 0.672 | 0.731 | 0.341 | 0.272 | 2.54 | 2.87 |
| V2, 512 | 20 | 21.62 ± 1.05 | 22.45 | 0.627 | 0.628 | 0.360 | 0.359 | 2.08 | 2.08 |

4 of 5 rows lie within the 95 % interval of the published PSNR. There, this run stays 0.21 to 0.83 dB below the paper.
The row with all views differs by 2.24 dB.
Here the refiner of this run compares with 96 old views on every trajectory (`configs/rememsplat_refiner_long.yaml`).
The upstream script `scripts/run_benchmark.py` takes this setting only after an out-of-memory error.
Fewer old views cost PSNR: 48 in place of up to 1000 cost 1.60 dB at 256 views (section 6.3).
On V1 the maps hold 73 to 88 % of the published number of Gaussians.
On V2 both give 2.08 M. No file of the paper or the code explains the difference on V1.

![TartanAir: this run against the paper](figures/tartanair.png)

![TartanAir V2: truth, both memories, all parts](figures/tartanair_renders.png)

*Pictures: TartanAir V2, Carnegie Mellon University, CC BY 4.0, cropped and resized. Second and third row: renders of the model.*

### 6.3 Which part does the work?

The released model runs with parts switched off, on 48 trajectories with 256 input views. The weights stay the same.
The paper reports this table too. Its rows can come from other weights, so only the last rows are a strict repetition.

| Parts | PSNR (dB) | Paper | SSIM | LPIPS | Gaussians (M) | Seconds |
|---|---|---|---|---|---|---|
| No memory, no refiner | 21.59 ± 0.92 | 15.88 | 0.665 | 0.296 | 2.34 | 5.1 |
| Spatial memory | 21.62 ± 0.92 | 22.75 | 0.654 | 0.311 | 1.21 | 7.1 |
| Spatial and token memory | 21.80 ± 0.91 | 22.96 | 0.656 | 0.314 | 1.21 | 6.6 |
| No memory, with refiner | 25.04 ± 1.02 |  | 0.772 | 0.240 | 2.06 | 99.1 |
| All parts | 25.13 ± 0.99 | 25.34 | 0.763 | 0.259 | 1.03 | 58.1 |
| All parts, 48 old views for the refiner | 23.53 ± 0.95 |  | 0.735 | 0.287 | 1.01 | 42.5 |
| All parts, 1 refiner step | 24.52 ± 0.98 |  | 0.741 | 0.270 | 1.16 | 29.3 |
| All parts, 2 refiner steps | 24.97 ± 0.99 |  | 0.756 | 0.261 | 1.10 | 38.7 |

Differences on the same trajectory say more than the means, because the trajectories differ a lot:

| Added part | Change of PSNR (dB) | Trajectories that gain |
|---|---|---|
| Spatial memory | +0.03 ± 0.10 | 22 of 48 |
| Token memory | +0.17 ± 0.10 | 37 of 48 |
| Refiner, with both memories | +3.33 ± 0.28 | 48 of 48 |
| Both memories, with the refiner | +0.09 ± 0.08 | 34 of 48 |
| 48 old views in place of all | -1.60 ± 0.34 | 0 of 48 |

- The refiner does most of the work: +3.33 dB, on every trajectory.
- Each memory changes PSNR by less than 0.2 dB.
  They halve the map: 2.06 M Gaussians without them, 1.03 M with them, both with the refiner.
- The token memory adds +0.17 dB. The paper reports +0.21 dB (22.75 to 22.96).
- Each refiner step adds less: +2.72 dB, then +0.45 dB, then +0.16 dB for steps 3 and 4.
- The first row is 5.7 dB above the paper.
  The paper describes this row as ZipSplat on each chunk alone. Here the released model runs with both memories off.
  Both rows have no memory, but they need not share the weights.
- The text of the paper gives the refiner 48 old views. The released file gives it up to 1000.
  The published PSNR fits 1000: with 48, every trajectory loses, by 1.60 dB on average.

### 6.4 Simulated scenes with exact cameras

MuJoCo renders a room and a course with three gates. Poses, K and depth are exact, and no data set license applies.
All models see the same streams and the same held-out views, at 224 x 224 pixels. ReCoSplat gets the same poses and K.
AnySplat gets pictures only, so its poses carry errors that the score includes. The scenes come from
[`perception/recosplat/room.py`](../recosplat/room.py) and [`integrations/anysplat/scenes.py`](../../integrations/anysplat/scenes.py).
PSNR in dB; "fine", "coarse" and "none" name the texture:

| Scene, stream views | ReMemSplat, no memory | Both memories | All parts | ReCoSplat | AnySplat |
|---|---|---|---|---|---|
| Room, 16 | 27.98 ± 0.37 | 27.98 ± 0.37 | 30.41 ± 0.25 | 29.05 ± 0.26 | 17.84 ± 0.32 |
| Room, 64 | 27.61 ± 0.30 | 27.57 ± 0.26 | 30.84 ± 0.22 | 30.75 ± 0.23 | 17.87 ± 0.32 |
| Room, 256 | 26.53 ± 0.46 | 27.54 ± 0.37 | 30.03 ± 0.31 | 29.30 ± 0.76 | 17.98 ± 0.60 |
| Orbit, fine, 64 | 18.44 ± 0.22 | 18.44 ± 0.23 | 21.33 ± 0.18 | 20.61 ± 0.28 | 10.12 ± 0.11 |
| Orbit, fine, 256 | 16.96 ± 0.19 | 17.17 ± 0.23 | 21.16 ± 0.33 | 19.15 ± 0.66 | 10.11 ± 0.28 |
| Flythrough, fine, 64 | 17.57 ± 0.22 | 17.55 ± 0.20 | 20.47 ± 0.25 | 11.42 ± 0.09 | 9.94 ± 0.11 |
| Flythrough, fine, 256 | 16.43 ± 0.47 | 16.08 ± 0.51 | 20.20 ± 0.55 | 11.24 ± 0.12 | 10.06 ± 0.20 |
| Orbit, coarse, 64 | 21.18 ± 0.25 | 21.12 ± 0.23 | 23.94 ± 0.19 | 21.12 ± 0.58 | 11.92 ± 0.24 |
| Flythrough, coarse, 64 | 19.91 ± 0.36 | 19.90 ± 0.33 | 22.55 ± 0.42 | 12.31 ± 0.17 | 10.50 ± 0.22 |
| Orbit, none, 64 | 25.70 ± 0.26 | 25.71 ± 0.26 | 28.02 ± 0.26 | 25.73 ± 0.39 | 18.48 ± 0.96 |
| Flythrough, none, 64 | 24.82 ± 0.39 | 24.47 ± 0.37 | 27.33 ± 0.43 | 20.61 ± 0.21 | 17.29 ± 0.42 |

Gaussians in the map, in millions:

| Scene, stream views | ReMemSplat, no memory | Both memories | All parts | ReCoSplat | AnySplat |
|---|---|---|---|---|---|
| Room, 16 | 0.17 | 0.17 | 0.17 | 0.54 | 2.58 |
| Room, 64 | 0.64 | 0.43 | 0.42 | 1.51 | 7.71 |
| Room, 256 | 2.55 | 0.61 | 0.50 | 3.44 | 23.51 |
| Orbit, fine, 64 | 0.61 | 0.49 | 0.46 | 1.66 | 8.84 |
| Orbit, fine, 256 | 2.44 | 1.38 | 0.96 | 5.12 | 28.26 |
| Flythrough, fine, 64 | 0.60 | 0.45 | 0.40 | 1.44 | 6.09 |
| Flythrough, fine, 256 | 2.35 | 1.35 | 0.79 | 5.05 | 16.89 |
| Orbit, coarse, 64 | 0.60 | 0.43 | 0.40 | 1.21 | 9.66 |
| Flythrough, coarse, 64 | 0.60 | 0.36 | 0.31 | 1.09 | 6.19 |
| Orbit, none, 64 | 0.61 | 0.37 | 0.32 | 0.95 | 10.04 |
| Flythrough, none, 64 | 0.59 | 0.26 | 0.21 | 0.61 | 7.93 |

![Held-out views of three scenes after 64 stream views](figures/renders.png)

- All parts of ReMemSplat give the highest PSNR in 11 of 11 rows.
- ReCoSplat comes close in the room: 30.75 against 30.84 dB at 64 views.
  On the flythrough it drops to 11.42 dB, and its renders show ghost copies of the gates.
- AnySplat gets no poses, so its own camera errors enter its score.
  With 100 pose steps on each held-out picture, it reaches 22.50 dB in the room at 64 views.
- ReCoSplat stores 2.9 to 3.6 times more Gaussians than ReMemSplat at 64 views.
- Up to 64 views, the memories change PSNR by at most 0.35 dB.
  At 256 views of the room they add +1.01 dB. They cut the map from 2.55 M to 0.61 M Gaussians.

### 6.5 What happens along the stream

![Size of the map and quality near chunk 1 along a stream of 256 views](figures/stream.png)

The upper row shows the size of the map. The lower row scores the held-out views of chunk 1 after each chunk.

- Without memory, each chunk adds 7,776 tokens, or 248,832 Gaussians. In the room, a later chunk with both memories adds 1,283 tokens on average.
- The views of chunk 1 get worse in every variant. Later chunks put Gaussians in front of them (section 2.2).
  After 256 views of the room, these views lose 4.64 dB without memory. They lose 2.08 dB with both memories and 2.64 dB with all parts.
- The refiner keeps these views higher: 31.48 dB at the end, against 29.47 dB without it.

A direct test of the spatial memory: the same 48 views enter four times.

| Scene | Parts | New tokens in lap 1 | Lap 2 | Lap 3 | Lap 4 | Gaussians at the end (M) |
|---|---|---|---|---|---|---|
| Room | no memory | 15,552 | 15,552 | 15,552 | 15,552 | 1.91 |
| Room | both memories + refiner | 12,334 | 118 | 133 | 166 | 0.33 |
| Room | both memories | 12,472 | 704 | 816 | 947 | 0.45 |
| Orbit, fine | no memory | 15,552 | 15,552 | 15,552 | 15,552 | 1.82 |
| Orbit, fine | both memories + refiner | 13,143 | 2,877 | 3,019 | 3,490 | 0.59 |
| Orbit, fine | both memories | 13,352 | 6,652 | 7,362 | 7,901 | 1.03 |
| Flythrough, fine | no memory | 15,552 | 15,552 | 15,552 | 15,552 | 1.79 |
| Flythrough, fine | both memories + refiner | 12,852 | 2,480 | 2,739 | 3,178 | 0.51 |
| Flythrough, fine | both memories | 13,032 | 5,374 | 5,985 | 6,436 | 0.90 |

- Without memory, every lap adds the same 15,552 tokens.
- With both memories, lap 2 adds 5.6 % of lap 1 in the room. With the refiner, it adds 1.0 %.
- On the gate course, each later lap still adds 5,374 to 7,901 tokens with both memories.
  There, many patches still fail the render test of the spatial memory, so new tokens start there.

### 6.6 The unit of length

The network needs the size of the scene: it divides all positions by the median distance of the visible surface.
What happens if this number is wrong? Change of PSNR in dB at 64 views, for a unit that is wrong by a factor:

| Scene | Parts | x 0.25 | x 0.5 | x 0.8 | x 1.25 | x 2 | x 4 |
|---|---|---|---|---|---|---|---|
| Room | both memories | -5.61 ± 0.30 | +0.66 ± 0.23 | +0.29 ± 0.08 | -0.45 ± 0.12 | -1.36 ± 0.15 | -1.63 ± 0.40 |
| Room | both memories + refiner | -3.55 ± 0.15 | -0.13 ± 0.09 | +0.08 ± 0.04 | -0.19 ± 0.07 | -0.72 ± 0.09 | -1.70 ± 0.22 |
| Orbit, fine | both memories | -5.44 ± 0.37 | -0.17 ± 0.23 | +0.30 ± 0.06 | -0.47 ± 0.06 | -1.39 ± 0.13 | -2.42 ± 0.19 |
| Orbit, fine | both memories + refiner | -4.53 ± 0.36 | -0.50 ± 0.15 | +0.08 ± 0.04 | -0.23 ± 0.04 | -0.78 ± 0.10 | -1.83 ± 0.25 |
| Flythrough, fine | both memories | -1.18 ± 0.28 | +0.17 ± 0.17 | +0.47 ± 0.09 | -0.82 ± 0.10 | -3.83 ± 0.27 | -7.11 ± 0.24 |
| Flythrough, fine | both memories + refiner | -1.74 ± 0.22 | -0.46 ± 0.13 | +0.06 ± 0.07 | -0.18 ± 0.09 | -2.25 ± 0.31 | -7.38 ± 0.27 |

- A unit 20 % too small (x 0.8) changes PSNR by +0.06 to +0.47 dB.
- A factor of 2 costs 0.72 to 3.83 dB, a factor of 4 up to 7.38 dB.
- The metric depth network of the Quickstart is far closer than that: its unit differs by 0.01 %.

The protocol takes this unit from all views of the stream, also from the later ones. A live stream cannot do that.
The streams of 256 views of section 6.5 therefore run again. This time the unit comes from the 24 views of chunk 1:

| Scene | Parts | Unit of chunk 1 / unit of all views | PSNR, unit of all views (dB) | PSNR, unit of chunk 1 (dB) | Change (dB) |
|---|---|---|---|---|---|
| Room | both memories | 0.85 ± 0.02 | 27.54 ± 0.37 | 27.71 ± 0.30 | +0.17 ± 0.10 |
| Room | both memories + refiner | 0.85 ± 0.02 | 30.03 ± 0.31 | 30.08 ± 0.27 | +0.05 ± 0.05 |
| Orbit, fine | both memories | 1.31 ± 0.22 | 17.17 ± 0.23 | 16.75 ± 0.26 | -0.42 ± 0.32 |
| Orbit, fine | both memories + refiner | 1.31 ± 0.22 | 21.16 ± 0.33 | 20.96 ± 0.27 | -0.21 ± 0.20 |
| Flythrough, fine | both memories | 0.44 ± 0.05 | 16.08 ± 0.51 | 16.95 ± 0.56 | +0.88 ± 0.24 |
| Flythrough, fine | both memories + refiner | 0.44 ± 0.05 | 20.20 ± 0.55 | 20.67 ± 0.53 | +0.47 ± 0.19 |

The unit of chunk 1 is 0.44 to 1.31 times the unit of all views. PSNR changes by -0.42 to +0.88 dB.

### 6.7 Time and memory

Four long trajectories of TartanAir, one process alone on one GPU (NVIDIA H100 NVL). The paper used one H100.

| Parts | Views | Views per second | Paper | Peak memory (GiB) | Paper | Gaussians (M) | PSNR (dB) |
|---|---|---|---|---|---|---|---|
| All parts | 128 | 14.0 | 26.8 | 17.2 | 15.7 | 0.59 | 23.04 |
| All parts | 256 | 9.3 | 24.4 | 22.4 | 19.8 | 1.02 | 22.00 |
| All parts | 512 | 5.9 | 20.3 | 29.0 | 26.2 | 1.79 | 22.71 |
| All parts | 1024 | 2.7 | 16.0 | 53.0 | 37.8 | 3.68 | 20.75 |
| All parts, 48 old views | 128 | 15.7 | 26.8 | 16.6 | 15.7 | 0.58 | 22.15 |
| All parts, 48 old views | 256 | 12.8 | 24.4 | 20.1 | 19.8 | 1.00 | 20.38 |
| All parts, 48 old views | 512 | 11.9 | 20.3 | 21.3 | 26.2 | 1.75 | 20.85 |
| All parts, 48 old views | 1024 | 9.1 | 16.0 | 33.9 | 37.8 | 3.61 | 18.59 |
| Both memories | 128 | 91.7 | 54.8 | 7.9 | 9.8 | 0.68 | 20.14 |
| Both memories | 256 | 85.8 | 72.8 | 8.6 | 12.0 | 1.26 | 18.89 |
| Both memories | 512 | 85.6 | 84.6 | 11.1 | 18.1 | 2.37 | 18.86 |
| Both memories | 1024 | 82.8 | 81.9 | 20.1 | 34.9 | 4.82 | 16.96 |

- Both memories alone keep the speed of the paper: 82.8 views per second at 1024 views, the paper reports 81.9.
- All parts run 1.9 to 6.0 times slower than the paper. Their speed falls with the stream: 14.0 views per second at 128 views, 2.7 at 1024.
- With 48 old views, the refiner reaches 9.1 views per second at 1024 views. This costs PSNR (section 6.3).
- Peak memory of all parts at 1024 views: 53.0 GiB. The paper reports 37.8 GiB.

## 7. The paper and the released code differ

The weights and the code define the model of this lesson. These points differ from the text of the paper:

| Paper | Released code |
|---|---|
| The refiner changes tokens, and the head decodes them again | It changes the 59 numbers of each Gaussian directly |
| The refiner knows which tokens are new, and sees the error before the chunk | Both inputs are off, and the weight file holds no weights for them |
| Repaired tokens replace the stored ones | The token memory keeps the tokens from before the repair |
| Memory tokens do not change inside the decoder | They join the self-attention and change in each layer |
| The refiner compares with 48 random old views | It takes up to 1000 old views, those that see most of the chosen Gaussians |
| The score network sees opacity and colour error | It also sees the 1536 features of the patch, and a fixed rule gives the start value |
| Each chunk depends on the past only | The unit of length is a median over all views of the stream, also the later ones |

The last point matters for a robot. A real stream has no later views, so it needs a unit from the first chunk.
Section 6.6 measures this case: a unit from chunk 1 changes PSNR by -0.42 to +0.88 dB.

## 8. Limits

| Limit | Detail |
|---|---|
| License of the weights | CC BY-NC 4.0: non-commercial use only. The metric depth model has the same license |
| Parts switched off | Section 6.3 switches parts off in one set of weights. A model trained without a part can behave differently |
| Time of the refiner | It compares with up to 1000 old views. A chunk therefore takes longer as the stream grows. Speed: 14.0 views per second at 128 views, 2.7 at 1024 |
| Map copies | The released evaluation keeps a copy of the map after each chunk on the GPU. This memory grows with the square of the chunks. At 1024 views the copies hold 9.1 of 20.1 GiB |
| Token memory | It counts the views that see a token and ignores occlusion. A token behind a wall counts as visible |
| Longest trajectory | 2803 input views need 97.9 GiB of GPU memory, with 96 old views for the refiner. An 80 GB GPU is too small |
| AnySplat | It reads all views at once. At 256 views it needs 95 GB of GPU memory, more than an 80 GB GPU has |
| Simulated scenes | Simple rooms and gates with synthetic textures. They lie outside the training data (DL3DV) |
| Spread | TartanAir trajectories differ a lot: the 95 % intervals of the means are about 1 dB wide on each side |

## 9. Sources

| Source | Use here |
|---|---|
| An et al., "Feed-Forward Long Sequence Streaming 3D Gaussian Splatting with Token Memory Retrieval", [arXiv 2612.17335](https://arxiv.org/abs/2612.17335), CC BY 4.0 | Method, protocol, published numbers |
| [cvlab-kaist/ReMemSplat](https://github.com/cvlab-kaist/ReMemSplat/tree/329e0a91199395a889de1aa59a562baf6b5a6d0b), `329e0a9`, Apache-2.0 | Model code and metric code, called and not copied |
| [cvg/resplat](https://github.com/cvg/resplat/tree/cae7ddc4cdbd80e05e9f5fa00f5ea02c4e9056b1), `cae7ddc`, MIT | Update blocks of the refiner |
| [ByteDance-Seed/Depth-Anything-3](https://github.com/ByteDance-Seed/Depth-Anything-3/tree/3d835ec1a5802d64a8b8b15f817a1ab54809bfe4), `3d835ec`, Apache-2.0 | Metric depth for the unit of length |
| Wang et al., "TartanAir: A Dataset to Push the Limits of Visual SLAM", IROS 2020. Links: [arXiv 2003.14338](https://arxiv.org/abs/2003.14338), [tartanair.org](https://tartanair.org). License: CC BY 4.0 | Trajectories of sections 6.2, 6.3 and 6.7 |
| Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering", ACM TOG 42(4), 2023, [arXiv 2308.04079](https://arxiv.org/abs/2308.04079) | Gaussians and alpha blending |

