# VGGT: cameras and depth from a handful of photos

## 1. Overview

VGGT (Wang et al., CVPR 2025) is a neural network. It reads photos of one scene in any order.
One pass gives the camera, the depth map and the 3D points of each photo.
This lesson rebuilds the model, repeats one table of the paper and measures where it helps the [scan-to-simulation testbed](../../real2sim2real/README.md).
The testbed runs it as the plugin `poses.vggt`.

<p align="center">
  <img src="assets/flow_vggt-pipeline.png" alt="Photos in any order go through VGGT, which gives cameras and depth in one pass. A second look with another reference photo stops a guessed path. The refinement matches SIFT features and runs bundle adjustment. The metric stage adds metres, and the splat stage builds the scene." width="920">
</p>

Read from left to right. The dark tile is a check: every photo set must pass it before the later stages see it.

Start with the notebook [`vggt.ipynb`](vggt.ipynb). It goes from the first token to the finished comparison.
Two chapters of the interactive book explain the ideas in your browser: [VGGT](../../interactive_math/real2sim2real/25_vggt_few_photos.py) and [Photos to pick](../../interactive_math/real2sim2real/73_photos_to_pick.py).

### Results in brief

| Question | Answer |
|---|---|
| Does the rebuilt model equal the official code? | Yes, up to rounding, on a V100 and on an A100 (`tests/test_mini_vggt.py`) |
| Where does the network find matches? | In the global attention of rounds 11 to 16. The best head finds the right patch in 40 % of the cases, DINOv2 alone in 25 % |
| What happens without the exchange between photos? | The camera score AUC@30 falls from 0.76 to 0.01 (ETH3D, 10 photos) |
| How far off are the points on ETH3D? | 0.355 m with depth and camera, 0.313 m with the point head. The paper reports 0.677 m and 0.709 m under its own protocol |
| Which unit do the results have? | The mean distance of the points from the first camera is about 0.9. One unit was 1.9 to 22.7 m on ETH3D |
| When does it help? | With 3 to 20 photos from different sides, where COLMAP places few cameras (table below) |
| When does it fail? | On a walk around a table in our rendered room: the path is about 1 m wrong. The second look stops 50 of these 50 runs |

Camera score AUC@30, mean over the scenes. A photo without a camera counts as a miss.

| Photos | ETH3D: COLMAP | VGGT | VGGT + refinement | Mip-NeRF 360: COLMAP | VGGT | VGGT + refinement |
|---|---|---|---|---|---|---|
| 3 | 0.12 | 0.64 | 0.64 | 0.05 | 0.86 | 0.86 |
| 5 | 0.18 | 0.68 | 0.68 | 0.17 | 0.91 | 0.91 |
| 10 | 0.29 | 0.76 | 0.76 | 0.19 | 0.95 | 0.95 |
| 20 | 0.58 | 0.80 | 0.84 | 0.45 | 0.95 | 0.95 |

<p align="center">
  <img src="figures/few_photos.png" alt="Camera score against the number of photos, on ETH3D and on Mip-NeRF 360. VGGT starts at 0.64 and 0.86 with three photos. COLMAP starts near 0.1 and rises to about 0.5 with twenty photos." width="760">
</p>

The lines are means over the scenes. The bands are 95 % intervals.

The same comparison for the whole chain, on five Mip-NeRF 360 scenes. The value is the PSNR of held-out photos in dB. The number in brackets counts the scenes in which all photos got a camera.

| Photos | COLMAP | VGGT | VGGT + refinement |
|---|---|---|---|
| 9 | none (0 of 5) | 14.3 (5 of 5) | 14.3 (5 of 5) |
| 17 | 17.2 (1 of 5) | 16.3 (5 of 5) | 16.4 (5 of 5) |
| 33 | 20.8 (4 of 5) | 18.9 (5 of 5) | 21.0 (5 of 5) |

The last test goes all the way to a robot. Photos of a real kitchen counter pass through every stage, and an arm picks up a candle in simulation.

| Photos | Scene settles with COLMAP | Scene settles with VGGT | Picks of 10 with VGGT, three photo sets |
|---|---|---|---|
| 5 | 0 of 3 | 0 of 3 | none |
| 9 | 0 of 3 | 1 of 3 | 10, 0, 0 |
| 17 | 0 of 3 | 3 of 3 | 6, 6, 10 |

VGGT finds all cameras already with 5 photos. The scene needs more, because every surface must be visible.
The rendered table gives another picture. On photos from one side COLMAP found the path in 9 of 9 sets, VGGT in 6 of 9. [Your own photos](../../real2sim2real/docs/your_own_photos.md) has the full table.
The 36 scenes of the rendered table are public in [`r2s-photos-to-pick-scenes`](https://huggingface.co/datasets/anatolicvs/r2s-photos-to-pick-scenes).

### Which poses plugin to use

| Capture | Plugin | Reason |
|---|---|---|
| Phone app with ARKit poses | `poses.arkit` | The poses are in metres already |
| Many photos with much overlap | `poses.colmap` | On 12 to 48 photos of the rendered room it is 2 to 11 mm off |
| 3 to 20 photos from different sides | `poses.vggt` | COLMAP places all cameras in at most 19 % of these photo sets |
| Video in time order | `poses.lingbot` or `poses.colmap` | `poses.vggt` holds all photos in memory at once |
| Commercial use | not `poses.vggt` with the default weights | The weights `facebook/VGGT-1B` are CC BY-NC 4.0 |

## 2. Core Architecture

| Part | What it does | Function in `mini_vggt.py` |
|---|---|---|
| Patch tokens | DINOv2 ViT-L/14 turns each 14 x 14 patch into 1024 numbers | `dino_tokens` |
| Backbone | 24 rounds. The frame block looks inside one photo, the global block across all photos | `backbone` |
| Camera head | Nine numbers for each photo: position, orientation, field of view. Four steps | `camera_head` |
| Dense head | Depth or points with a confidence, from the tokens of rounds 5, 12, 18 and 24 | `dense_head` |

<p align="center">
  <img src="figures/matches_by_block.png" alt="Share of right matches in each global attention block. The curve stays near chance, rises from round 10, peaks at about 40 percent in rounds 15 and 16 and falls after round 17." width="560">
</p>

The matches appear in the middle of the network.

The first photo has its own camera token. Its camera is the reference for all results.

The plugin adds two checks around the network:

1. The second look runs VGGT again with the middle photo as the reference. It compares each photo pair in the two results. The stage stops when fewer than half of the pairs agree within 15 degrees.
2. The refinement matches SIFT features and runs bundle adjustment. The plugin keeps it only if 90 % of the photos have enough matches and the error is under 2 pixels.

The reprojection error of the refinement cannot replace the second look. In the rendered room the refinement passed its check in 13 of 25 runs with a wrong path.

### Limits of the measurements

| Limit | Consequence |
|---|---|
| The paper leaves the masks and the average of the ETH3D test open | Compare our numbers with each other, not digit by digit with the paper |
| In the paper depth and camera beat the point head | We cannot confirm it: the difference is -0.043 m, 95 % interval -0.107 to 0.006 m |
| The limit of the second look comes from 11 ETH3D and 4 Mip-NeRF 360 scenes | We tested it on 194 other photo sets. It stopped 15 of 26 bad ones and 5 of 168 good ones |
| The training data of VGGT may hold similar scenes | The scores can be lower on your photos |

## 3. Prerequisites

| Item | Value |
|---|---|
| GPU | 20 GB for the notebook, which holds two copies of the model. The backbone needs 8 GB for 10 photos and 25 GB for 200 |
| Submodule | [`third_party/vggt`](https://github.com/facebookresearch/vggt) |
| Weights | [`facebook/VGGT-1B`](https://huggingface.co/facebook/VGGT-1B), 5 GB, CC BY-NC 4.0: research and teaching only |
| Data for the experiments | ETH3D training scenes (CC BY-NC-SA 4.0) and Mip-NeRF 360 |
| Folder for large files | `IMV_DATA`, default `~/imv_data` |

## 4. Quickstart

Run all commands from the repository root.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
git submodule update --init third_party/vggt
bash real2sim2real/envs/vggt.sh
$IMV_DATA/real2sim2real/envs/vggt/bin/python -m ipykernel install --user --name vggt
```

Open `integrations/vggt/vggt.ipynb` with the kernel `vggt`. The photos of the notebook are in this folder.

Run the plugin on your own photos:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export PHOTOS=$HOME/my_photos
$IMV_DATA/real2sim2real/envs/core/bin/python - <<'PY'
import os
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle(os.environ["IMV_DATA"] + "/real2sim2real/scenes/my_scene").create()
dispatch.run(scene, "capture.images", {"path": os.environ["PHOTOS"]})
print(dispatch.run(scene, "poses.vggt", {}))
dispatch.run(scene, "metric.mono_depth", {})
dispatch.run(scene, "recon.gsplat", {})
PY
```

Repeat all measurements on a machine with GPUs:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
$IMV_DATA/real2sim2real/envs/vggt/bin/python -m integrations.vggt.eth3d fetch
sbatch slurms/vggt.sh
```

## 5. API/Interface

Parameters of `poses.vggt`:

| Parameter | Default | Meaning |
|---|---|---|
| `second_look` | `true` | Run the second pass with another reference photo |
| `min_agreement` | `0.5` | Share of photo pairs that must agree. In three wrong paths it was 0.58 to 0.63, so check the splat under 0.7 |
| `on_doubt` | `stop` | `keep` goes on and writes `in_doubt: true` in the report |
| `refine` | `true` | SIFT matches and bundle adjustment after the network |
| `max_frames` | `300` | Upper limit for one pass |
| `checkpoint` | none | Path of other weights, for example a local copy of `facebook/VGGT-1B-Commercial` |

The stage writes `cameras.json`, `points.npz`, `network.npz` and `vggt_report.json`. The first two have the layout of `poses.colmap`.

Files of this lesson:

| File | Content |
|---|---|
| [`mini_vggt.py`](mini_vggt.py) | The model as plain functions |
| [`eth3d.py`](eth3d.py) | Download of ETH3D and depth maps from the laser scans |
| [`lab.py`](lab.py) | The five experiments: `runtime`, `points`, `inside`, `few`, `chain` |
| [`report.py`](report.py) | One results file from all runs |
| [`pictures.py`](pictures.py) | The rendered photos of the notebook |
| [`results/summary.json`](results/summary.json) | Every number of this page and of the notebook |

## 6. Verification

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
$IMV_DATA/real2sim2real/envs/vggt/bin/python -m pytest -q integrations/vggt/tests
```

The tests compare each output with the official code. They also check the scores on cases with a known answer.
