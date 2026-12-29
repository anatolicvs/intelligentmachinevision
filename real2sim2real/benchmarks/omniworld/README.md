# OmniWorld geometry benchmark: how good are the cameras and depths of the video path?

## 1. Overview

The testbed in [`real2sim2real/`](../../README.md) turns a video into a physics scene.
It first answers two questions for each frame. Where was the camera? How far away is each pixel?
A wrong answer moves every object in the scene, so this folder measures both answers.

OmniWorld-Game gives the reference. Its frames come from computer games, and the game itself knows every depth.
The authors estimated the camera poses: first a coarse guess, then point tracks and bundle adjustment.
The dataset has 30.75 TB. This benchmark uses only its geometry test: 49 short sequences, 51 GB.

<p align="center">
  <img src="assets/flow_omniworld-geometry-bench.png" alt="OmniWorld on the Hub, then fetch.py with 51 GB, then 49 sequences with 200 frames each. Two branches follow: the models VGGT-1B and Depth Anything 3 metric, and the pipeline with COLMAP and the Depth Anything 3 scale. Both feed the metrics, which write omniworld_geometry.json." width="920">
</p>

*Read from left to right: the frames feed two branches, and both branches meet in the metrics.*

| Question | Answer from the runs of this folder |
|---|---|
| Does COLMAP find the camera path? | In 33 of 49 scenes. There it placed at least 95 of 100 frames, with a path error below 1 % of the path length. The median error over all scenes is 0.28 % |
| Is the answer the same if you run it again? | Not on hard scenes. A second run also got 33 scenes, but only 29 scenes were good in both runs |
| Does the metric stage work on every video? | No. It finished 38 of 49 scenes. In the other 11 it found no flat floor or table, and it needs one to find "up" |
| Is the size right? | The scenes come out too small, by 6 % to 52 %. Only 4 scenes have a true size, so this is a hint and not a measurement |
| How good is the depth of one frame? | About 17 % off for both networks, after a match of the size |

All numbers come from [`real2sim2real/results/omniworld_geometry.json`](../../results/omniworld_geometry.json).

### 1.1 Words used here

| Word | Meaning in everyday words |
|---|---|
| depth map | A picture that stores a distance for each pixel instead of a colour |
| camera pose | Where the camera stood and which way it looked |
| COLMAP | A program that finds the camera poses from the photos alone, by matching small image details |
| registered | COLMAP found a pose for this frame |
| VGGT, Depth Anything 3 (DA3) | Neural networks that guess depth from pictures. VGGT also guesses the camera poses |
| Abs Rel | The mean depth error as a share of the true depth. 0.10 means 10 % off. Lower is better |
| delta < 1.25 | The share of pixels whose depth is at most 25 % off. Higher is better |
| alignment | One stretch factor for the guess before the comparison, because photos alone do not tell the size |
| ATE | The typical distance (root mean square) between the guessed and the reference camera path, after the best fit. Here as a share of the path length |
| RPE rotation | The error of the turn between two neighbouring frames, in degrees |
| 95 % interval | The range of the mean if you draw the 49 sequences again at random (bootstrap) |

## 2. Core Architecture

| File | What it does |
|---|---|
| [`fetch.py`](fetch.py) | Downloads the geometry test at a pinned revision, writes a SHA-256 list, unpacks the first 200 frames of each sequence. It refuses to pass 150 GB |
| [`data.py`](data.py) | Reads frames, depth, intrinsics and camera poses |
| [`metrics.py`](metrics.py) | Depth errors with four alignments, and path errors |
| [`run.py`](run.py) | The four steps `models`, `poses`, `metric` and `report` |
| [`colmap_threads.py`](colmap_threads.py) | Runs the `poses.colmap` plugin with a fixed number of threads |

| Step | Hardware | Input | What runs |
|---|---|---|---|
| models | GPU | Frames 0 to 199 | VGGT-1B and DA3METRIC-LARGE, with the depth protocol of the OmniWorld paper |
| poses | CPU | Every second frame, 100 frames | `capture.images`, `poses.colmap` |
| metric | GPU | The same 100 frames | `metric.mono_depth`, then all errors |
| report | CPU | One JSON file for each sequence | Means and 95 % intervals |

The thread limit matters. COLMAP (pycolmap 3.12.6) opens one matching thread for each core of the machine.
On a node with many cores the threads overflow a fixed table in OpenBLAS, its maths library. The program then crashes or hangs.
[`colmap_threads.py`](colmap_threads.py) sets 16 threads. Each stage also has a time limit of one hour and one retry.

## 3. Prerequisites

| Item | Value |
|---|---|
| Submodule | `git submodule update --init third_party/vggt` |
| Python | `bash real2sim2real/envs/gsplat.sh` (models and pipeline) and `bash real2sim2real/envs/core.sh` (tests) |
| Disk | 63 GB in `$IMV_DATA/omniworld/` after unpacking, 114 GB while unpacking |
| GPU | One GPU for the `models` step. Our run used up to 18 GB of its memory (sampled log) |
| Licenses | OmniWorld: CC BY-NC-SA 4.0. VGGT-1B weights: CC BY-NC 4.0. Both forbid commercial use |

No game frame is in this repository. Keep the data and any model trained on it private.

## 4. Quickstart

Run each block from the repository root.

1. Run the tests on a CPU. Expected: `17 passed`. Without the data, pytest skips one test.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/real2sim2real/envs/core/bin/python" -m pytest real2sim2real/benchmarks/omniworld/tests -q
```

2. Download and unpack the data. Expected last line: `49 sequences into .../bench_f200; archives deleted`.

```bash
python3 -m real2sim2real.benchmarks.omniworld.fetch download
python3 -m real2sim2real.benchmarks.omniworld.fetch extract
```

3. Run COLMAP on CPU nodes, three nodes at once. It takes up to 90 min (job 26341220).

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
RUN=$IMV_DATA/omniworld/runs/main
sbatch --export=ALL,RUN=$RUN real2sim2real/slurms/omniworld_colmap.sh
```

4. After step 3, run the networks and the report on a GPU node. On four H200 the networks take 35 min (job 26326971). The rest takes 5 min (job 26341221).

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
RUN=$IMV_DATA/omniworld/runs/main
sbatch --export=ALL,RUN=$RUN real2sim2real/slurms/omniworld_geometry.sh
```

A stopped job loses only the sequence it worked on. Submit the same line again to continue.

## 5. API/Interface

| Command | Output |
|---|---|
| `python -m real2sim2real.benchmarks.omniworld.run models --out RUN --shard 0/4` | `RUN/vggt/*.json`, `RUN/da3_metric/*.json` |
| `python -m real2sim2real.benchmarks.omniworld.run poses --out RUN --workers 8` | `RUN/pipeline_scenes/`, `RUN/pipeline_stages/*.json` |
| `python -m real2sim2real.benchmarks.omniworld.run metric --out RUN --workers 8 --gpus 4` | `RUN/pipeline/*.json` |
| `python -m real2sim2real.benchmarks.omniworld.run report --out RUN` | `real2sim2real/results/omniworld_geometry.json` |

## 6. Verification

### 6.1 Depth from the networks

Mean over 49 sequences, with the 95 % interval in brackets. The paper row is the VGGT row of its Table 2.

| Method | Mono Abs Rel | Mono delta | Video Abs Rel, one scale | Video Abs Rel, scale and shift |
|---|---|---|---|---|
| VGGT-1B, ours, 49 sequences | 0.175 (0.152 to 0.204) | 0.776 (0.735 to 0.811) | 0.220 (0.160 to 0.301) | 0.173 (0.134 to 0.220) |
| DA3 metric, ours, 49 sequences | 0.172 (0.146 to 0.203) | 0.788 (0.747 to 0.825) | 0.302 (0.214 to 0.416) | 0.234 (0.185 to 0.291) |
| VGGT, paper, 18 sequences | 0.531 | 0.554 | 0.440 | 0.194 |

Our VGGT errors are much lower than the errors in the paper, except with scale and shift. So this is not a reproduction of the paper.
The paper does not name its 18 sequences. That choice alone cannot explain the gap: our 18 worst sequences have a mean of 0.260, half of 0.531.
The paper does not describe how it treats invalid pixels, such as the sky. Our metrics leave them out. We did not find the cause of the gap.

"Mono" matches the size of each frame alone. "Video" uses one size for the whole sequence, so it also punishes a depth that drifts.
DA3 looks at one frame at a time, and its video error is higher than its mono error. VGGT sees 100 frames together and drifts less.

### 6.2 The pipeline of the testbed

| Measure | Mean (95 % interval) | Median | Scenes |
|---|---|---|---|
| Frames placed by COLMAP, of 100 | 95.9 (90.2 to 99.7) | 100 | 49 |
| Path error, share of the path length | 0.045 (0.025 to 0.068) | 0.0028 | 49 |
| Turn error between frames, degrees | 0.36 (0.14 to 0.63) | 0.04 | 49 |
| Depth Abs Rel, one scale | 0.364 (0.240 to 0.529) | 0.244 | 38 |
| VGGT path error, for comparison | 0.036 (0.020 to 0.056) | 0.0097 | 49 |

Read the mean and the median together. Most scenes are good and a few are far off, so the mean lies far above the median.
VGGT saw the first 100 frames and COLMAP every second of 200. The last row therefore shows the order of size and no ranking.
The COLMAP runs use the lens model `PINHOLE` with two focal lengths. The plugin default is `SIMPLE_PINHOLE` with one.

### 6.3 Two runs of COLMAP

| Outcome | Scenes |
|---|---|
| Good in both runs | 29 |
| Good in the reported run only | 4 |
| Good in the second run only | 4 |
| Good in neither run | 12 |

The second run had no thread limit, and 8 of its COLMAP processes crashed. So it is not a clean repeat.
Some difference can come from the crash fault, and some from the random choices inside COLMAP. The two runs cannot separate them.
So look at the camera path of your own video before you trust the scene. If it looks wrong, run COLMAP again.

### 6.4 Poses from a network: `poses.lingbot`

The plugin [`poses.lingbot`](../../plugins/poses_lingbot.py) asks the network LingBot-Map 1.0 for a first path. Then it refines this path with matched image details.
It ran on the same frames as COLMAP. A scene is good under the same rule as above.

| Method | Good scenes of 49 | Mean path error (95 % interval) | Median | Worst scene |
|---|---|---|---|---|
| `poses.colmap` | 33 | 4.5 % (2.5 to 6.8) | 0.28 % | 29.6 % |
| Network alone | 40 | 0.71 % (0.60 to 0.84) | 0.60 % | 2.5 % |
| `poses.lingbot`: network, then refinement | 44 | 0.35 % (0.21 to 0.53) | 0.15 % | 3.2 % |
| COLMAP, and `poses.lingbot` only if COLMAP loses frames | 35 | 4.2 % (2.2 to 6.4) | 0.28 % | 29.6 % |

The last row shows why a fallback is not enough. COLMAP often places all frames and still gets the path wrong, so nothing triggers the fallback.
The refinement passed its own check in 48 scenes. It improved the path in 43 of them and made it worse in 5.
One scene takes 239 s on average, of which the network takes 16 s. The network needs 11.2 GiB of GPU memory.

The authors trained the network on 31 sources. OmniWorld is not in their list, but a private game dataset is. Some games can be in both.

All numbers come from [`omniworld_lingbot.json`](../../results/omniworld_lingbot.json). To run it again:

```bash
bash real2sim2real/envs/lingbot.sh
sbatch real2sim2real/slurms/omniworld_lingbot.sh
```

### 6.5 Checks

| Check | Command | Expected |
|---|---|---|
| Tests | Quickstart step 1 | `17 passed` |

Sources: Slurm 26326971 (models), 26341220 (COLMAP) and 26341221 (metric stage and report). Eight scenes of the COLMAP step ran on a second machine, with the same code and thread count.
One scene hit the time limit of one hour and finished in its second try.

## 7. Limits

| Limit | Effect |
|---|---|
| Game scenes, mostly outdoors | They are harder than a tabletop scan. The numbers do not predict the error on your table |
| The zoom changes inside a sequence | `poses.colmap` assumes one fixed lens for the whole video |
| The reference poses are estimates of the authors | A small path error can also come from the reference |
| 4 scenes with a true size | The size error has no useful interval |
| One run of the networks | The interval covers the choice of scenes only |
