# Lesson: cuVSLAM, GPU Visual Odometry and SLAM (`integrations/cuvslam/`)

Source: [cuVSLAM](https://github.com/nvidia-isaac/cuVSLAM) by NVIDIA. The lesson uses the Python wheel 17.0.1 (tag `v17.0.1`, commit `51631ba`, 2026-10-13).
The paper is Korovko et al., "cuVSLAM: CUDA accelerated visual odometry and mapping", [arXiv:2506.04359](https://arxiv.org/abs/2506.04359).
`U:` means the upstream repository at tag `v17.0.1`. "Paper" means the arXiv version of 2025-07-09.
"Measured" numbers come from the Slurm jobs that the Verification section names.
The JSON files in [`results/`](results/) hold each number of the tables.

---

## Overview

<p align="center">
  <img src="figures/cuvslam_pipeline.png" alt="Flights of the ViPE drone lesson and loops through a MuJoCo room go to a stereo and IMU render, then to cuVSLAM on the GPU, then to the scores and the results. Harder motion, less texture and light jumps go back to the flights." width="900">
</p>

| Question | Answer |
|---|---|
| What is it? | A CUDA library that finds the pose of a camera rig from its images. It takes mono, stereo, stereo plus IMU, RGB-D or many cameras. A SLAM back end adds loop closure. |
| What do you learn? | How to feed a rig to cuVSLAM, how each mode behaves, and how to score a path against the truth. |
| What do you need first? | Python, NumPy, a rotation matrix. The ViPE drone lesson ([`integrations/vipe/`](../vipe/README.md)) gives the flights. |
| How long does it take? | 10 minutes to install. About 25 minutes for the full study on one node with 4 GPUs. |
| How do you know it is right? | Tests check the rotations and the IMU baseline. The EuRoC check compares with the paper. A score against exact MuJoCo truth checks every run. |
| What does it add to the repository? | Metric scale. The monocular ViPE runs of the drone lesson have a free scale; a stereo rig fixes it. |

**The one idea.** Two cameras a known distance apart see each point twice. The shift between the two images gives the depth in metres.
With depth, each new frame needs only a pose fit against known 3D points. So stereo odometry has a true scale and drifts slowly.
A mono camera has no such ruler. A world twice as big, seen from twice as far, gives the same images. So its scale stays free.

---

## Core Architecture

### The modes

From the upstream README (U: `README.md`, "Tracking modes"):

| Mode | Sensors | Scale | This lesson |
|---|---|---|---|
| `Mono` | 1 camera | Free (one unknown factor) | `mono` |
| `Multicamera` | 2 or more cameras, at least one stereo pair | Metric | `stereo` |
| `Inertial` | 1 stereo pair and 1 IMU | Metric | `inertial` |
| `RGBD` | 1 camera with aligned depth | Metric | Not used |
| `Multisensor` | Cameras with or without depth, 0 or 1 IMU | Metric | Not used |

SLAM is a second stage on top of a mode. `Tracker(rig, odom_cfg, slam_cfg)` turns it on (U: `python/tracker.py` L52-L74). This lesson calls it `slam`.

### Inside cuVSLAM

The paper splits the library into a frontend and a backend (Paper, Section 2):

| Part | What it does | Paper |
|---|---|---|
| 2D module | Selects keypoints on a uniform grid and tracks them from frame to frame. Few tracks left: a new keyframe. | Section 2.1, Figure 2 |
| 3D module | Triangulates landmarks at each keyframe. Sparse bundle adjustment in CUDA refines the local map. | Section 2.2 |
| Stereo | Tracks only the left image on normal frames. Uses both images at keyframes. | Section 2.2 |
| Visual-inertial | Estimates gravity, then fuses IMU and image factors in each pose step and in the bundle adjustment. | Section 2.4, Figure 4 |
| SLAM | Keeps a map of keyframes. Searches near poses, matches landmarks, adds loop edges, optimizes the pose graph. | Section 2.7 |

### Files of this lesson

| File | What it does | Runs in |
|---|---|---|
| [`setup.sh`](setup.sh) | Pulls a Python 3.12 container, installs the wheel and the CUDA 12.6 math libraries | Any node |
| [`py.sh`](py.sh) | Runs the Python of the container with the GPU | GPU node |
| [`render.py`](render.py) | A stereo rig with an IMU flies loops through a MuJoCo room: 6 conditions | Drone lesson environment |
| [`drone_stereo.py`](drone_stereo.py) | Adds a right camera to each ViPE drone flight | Drone lesson environment |
| [`track.py`](track.py) | Runs cuVSLAM in each mode, scores each run against the truth | Container |
| [`euroc.py`](euroc.py) | Fetches EuRoC sequences, runs cuVSLAM on them | Container |
| [`evaluate.py`](evaluate.py) | Tables and JSON of one job | Drone lesson environment |
| [`plots.py`](plots.py) | The figure of the Verification section | `pora` environment (matplotlib) |
| [`metrics.py`](metrics.py) | Rotations, quaternions, IMU dead reckoning | Both |
| [`../../slurms/cuvslam.sh`](../../slurms/cuvslam.sh) | The full study as one job | GPU node |

The error measures come from [`integrations/vipe/drone/gt_metrics.py`](../vipe/drone/gt_metrics.py). So the drone numbers of both lessons use one protocol.

### Conventions

| Item | Value | Source |
|---|---|---|
| Camera frame | x right, y down, z forward (OpenCV) | U: `python/cuvslam2.cpp` L181-L184 |
| Quaternion order | x, y, z, w | U: `python/cuvslam2.cpp` L183 |
| Rig frame | The left camera: `rig_from_camera` of camera 0 is the identity | `track.py`, `make_rig` |
| World frame | The rig at the first tracked frame | Measured: the first pose is the identity |
| After a tracking loss | Odometry starts a new world frame | U: `python/tracker.py` L85-L87 |
| Time stamps | Nanoseconds, increasing | U: `python/tracker.py` L100 |

`track.py` scores the longest run of tracked frames. It reports the tracked fraction next to the error, so a loss stays visible.

---

## Prerequisites

| Item | Value | Why |
|---|---|---|
| GPU | Compute capability 8.0 or newer (A100, L40S, H100, H200) | Measured: on a V100 (7.0) each `track` call fails with `[CUDA] error invalid device symbol(13)` |
| Container | Singularity or Apptainer | The wheels need glibc 2.35 or newer (`manylinux_2_35`, `manylinux_2_39`). The cluster has glibc 2.34. |
| Disk | About 3 GB in `$IMV_DATA/cuvslam` | Wheel 116 MB, CUDA libraries, container 50 MB, renders |
| MuJoCo renders | The drone lesson environment (`$IMV_DATA/drone_mujoco/venv`), `MUJOCO_GL=egl` | Same MuJoCo (4.1.0) as the ViPE drone videos |
| ViPE drone videos | `$IMV_DATA/vipe_drone/videos` from [`slurms/vipe_drone.sh`](../../slurms/vipe_drone.sh) | Only for the drone comparison |
| Rendered sequences on the Hub | [160 drone flights](https://huggingface.co/datasets/anatolicvs/drone-stereo-flights-160/tree/ebcb6ef88a3a93c7f5abba67b1921ab02133639a) (5.0 GB), [120 room loops](https://huggingface.co/datasets/anatolicvs/mujoco-room-stereo-imu-loops-120/tree/7ddc457de8d46b09226467cb35e0aa53235ba935) (21.8 GB) | Skip the render stage |

The rendered sequences are public, one tar file for each sequence (without the cuVSLAM estimates).
Fetch them instead of rendering, check each file against `backup.json`, then unpack:

```bash
hf download anatolicvs/drone-stereo-flights-160 --repo-type dataset \
  --revision ebcb6ef88a3a93c7f5abba67b1921ab02133639a --local-dir drone_tars
mkdir -p $IMV_DATA/cuvslam/drone
for t in drone_tars/sequences/*.tar; do tar -xf "$t" -C $IMV_DATA/cuvslam/drone; done
```

The room loops work the same way: repository `anatolicvs/mujoco-room-stereo-imu-loops-120`, commit `7ddc457de8d46b09226467cb35e0aa53235ba935`, folder `$IMV_DATA/cuvslam/room`.

**License.** cuVSLAM is under the NVIDIA Community License (U: `LICENSE`, version of 2026-02-25).
It allows commercial use and derivative works, but only on NVIDIA platforms (Section 2).
This repository holds no cuVSLAM code: `setup.sh` downloads the wheel from the GitHub release at install time.

---

## Quickstart

Run each block from the repository root.

1. Install cuVSLAM in the container. Any node works.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   bash integrations/cuvslam/setup.sh
   ```

   The last line prints `cuvslam 17.0.1`.

2. Render a 10-second loop through the room.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD MUJOCO_GL=egl $IMV_DATA/drone_mujoco/venv/bin/python \
     -m integrations.cuvslam.render --out $IMV_DATA/cuvslam/smoke/rich10 --condition rich --duration 10
   ```

3. Track it in all five modes on a GPU node.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   sbatch --time=0-00:20:00 --export=ALL,STAGES=smoke slurms/cuvslam.sh
   ```

4. Read the result: one JSON line for each mode.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   cat $IMV_DATA/cuvslam/jobs/*/runs_smoke.jsonl
   ```

On an H200 (job 26213134), stereo ends 0.8 cm from the true 4.9 m path. Mono finds the shape (10.4 cm after a scale fit) but a path 4.3 times too long.

---

## API/Interface

### The smallest stereo tracker

This is the core of `track.py`. It takes the calibration from `meta.json` and the frames from `left/` and `right/`.

```python
import cuvslam
import numpy as np

def camera(meta, x_offset):
    return cuvslam.Camera(size=(meta["width"], meta["height"]), principal=(meta["cx"], meta["cy"]),
                          focal=(meta["fx"], meta["fy"]),
                          rig_from_camera=cuvslam.Pose(rotation=[0, 0, 0, 1], translation=[x_offset, 0, 0]))

rig = cuvslam.Rig([camera(meta, 0.0), camera(meta, meta["baseline_m"])], [])
cfg = cuvslam.Tracker.OdometryConfig(async_sba=False, rectified_stereo_camera=True,
                                     odometry_mode=cuvslam.Tracker.OdometryMode.Multicamera)
tracker = cuvslam.Tracker(rig, cfg)
for t_ns, left, right in frames:              # uint8 gray images, time in nanoseconds
    estimate, _ = tracker.track(t_ns, [left, right])
    if estimate.world_from_rig is not None:    # None: no pose for this frame
        pose = estimate.world_from_rig.pose    # .translation (m), .rotation (x, y, z, w)
```

| Setting | Value here | Why |
|---|---|---|
| `async_sba` | `False` | The bundle adjustment finishes inside `track`, so a replay gives the same poses each run |
| `rectified_stereo_camera` | `True` for the renders, `False` for EuRoC | The renders are ideal pinhole pairs. EuRoC has lens distortion and a small rotation between the cameras |
| `SlamConfig(sync_mode=True)` | In mode `slam` | Loop closure runs inside `track`; `get_all_slam_poses()` gives the optimized path at the end |

### Sequence folder

`render.py` and `drone_stereo.py` write this layout. Any other source can write it too.

| File | Content |
|---|---|
| `left/000000.png`, `right/000000.png` | 8-bit gray frames |
| `left_video/000000.png` | Drone only: the frames of the ViPE H.264 video, for the mono run |
| `frames.csv` | `frame,t_ns` |
| `imu.csv` | Room only: `t_ns,gx,gy,gz,ax,ay,az`; rad/s and m/s², in the frame of the left camera |
| `gt.npy` | (N, 4, 4) world_from_left-camera, OpenCV convention |
| `meta.json` | `width`, `height`, `fx`, `fy`, `cx`, `cy`, `baseline_m`, `condition`; IMU noise for the room |

### Commands

| Command | What it does |
|---|---|
| `python -m integrations.cuvslam.render --all --seeds 20 --out DIR --workers 32` | 6 conditions x 20 seeds of 30-second room loops |
| `python -m integrations.cuvslam.drone_stereo --videos DIR --out DIR --workers 32` | A stereo copy of each ViPE drone video |
| `py.sh -m integrations.cuvslam.track --seq DIR ... --modes mono stereo inertial slam imu --out FILE` | One JSON line for each run: tracked fraction, ATE, RPE, drift, time |
| `python -m integrations.cuvslam.euroc fetch --out DIR MH_01_easy` | One EuRoC sequence from the ETH archive, by HTTP range requests |
| `py.sh -m integrations.cuvslam.euroc track --data DIR --out FILE MH_01_easy` | cuVSLAM on EuRoC, scored in the body frame of the truth |
| `python -m integrations.cuvslam.evaluate --runs JOBDIR --vipe FILE [--euroc FILE] --out DIR` | The tables of this README and `results/*.json` |
| `python -m integrations.cuvslam.plots --data DIR --results DIR --out PNG` | The figure of the Verification section |

---

## Use It in the Ongoing Research

### 1. Drone flights: metric poses next to ViPE

The ViPE lesson renders 160 X2 drone videos with exact truth. ViPE finds the shape of each path, but the scale is free.
`drone_stereo.py` adds a right camera 7.5 cm from the front camera. Same flight, same scene, same truth.

1. Render the stereo copies (CPU cores, EGL).

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD MUJOCO_GL=egl $IMV_DATA/drone_mujoco/venv/bin/python \
     -m integrations.cuvslam.drone_stereo --videos $IMV_DATA/vipe_drone/videos --out $IMV_DATA/cuvslam/drone --workers 32
   ```

2. Track them and compare with ViPE.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   sbatch --export=ALL,STAGES="track eval" slurms/cuvslam.sh
   ```

`meta.json` of each copy holds `gt_matches_vipe_m`, the largest difference to the ViPE truth. It is 0.0 for all 160 videos.

### 2. Your own MuJoCo scene

Write the sequence folder from your scene. Then run `track.py` on it. The steps:

1. Put two cameras on one body, `baseline_m` apart along the camera x axis. `drone_stereo.py` moves one camera instead.
2. Render gray frames into `left/` and `right/`. Write `frames.csv` with the time of each frame.
3. Save the true camera poses with `integrations.vipe.drone.conventions.c2w_opencv` into `gt.npy`.
4. Write `meta.json` with the intrinsics. `integrations.vipe.drone.conventions.intrinsics` gives them from the field of view.
5. For mode `inertial`, write `imu.csv`. `render.imu_stream` shows the noise model.

### 3. Stress conditions

`render.CONDITIONS` holds the 6 room conditions. Add one line to add a condition.

| Condition | Change from `rich` |
|---|---|
| `rich` | Patterned walls and floor, 40 objects, 30 s at 1x speed |
| `sparse` | Plain walls and floor, 4 plain objects |
| `fast2x`, `fast3x` | The loop flown 2 or 3 times faster in the same 30 s |
| `light` | The main light jumps between 30 % and 130 % each 1.5 s |
| `blur` | 2x speed, each frame the mean of 6 renders over a 25 ms exposure |

### 4. Toward the robot

cuVSLAM is the engine of the Isaac ROS Visual SLAM package for ROS 2 (U: `README.md`, "ROS2 Support").
The wheels also exist for Jetson Orin and Jetson Thor (U: `README.md`, "Install from Wheels").
Paper, Table 1: a stereo frame takes 1.8 ms on a Jetson AGX Orin, 0.4 ms on an RTX 4090.
So the same `Rig` and `OdometryConfig` of this lesson carry over to a Jetson on the drone.

---

## Verification

Each number below comes from a file in [`results/`](results/) and from the job that its table names. All jobs ran on NVIDIA H200 NVL GPUs.

### Tests

```bash
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/cuvslam
```

It prints `15 passed`. The tests need no GPU. They check these parts:

- Rotations: a quaternion round trip, and each rig pose is a rotation with a level camera.
- The IMU: exact samples integrate back to the path, and the noise has the white-noise level of EuRoC.
- The scores: lost frames drop out, and the score uses the longest tracked run.
- The room: each condition builds a scene, and each seed flies its own loop.
- The EuRoC calibration reader and the tables of `evaluate.py`.

### EuRoC against the paper

Job 26213413 ran each sequence in one process on one GPU. The error is the SE(3) ATE of the body frame against the truth of the data set.

| Sequence | Path | Stereo | Stereo + IMU | Stereo + SLAM |
|---|---|---|---|---|
| MH_01_easy | 80.5 m | 4.6 cm, 0.52 ms | 4.4 cm, 2.04 ms | 4.3 cm, 1.29 ms |
| V1_01_easy | 58.6 m | 6.4 cm, 0.48 ms | 4.4 cm, 1.77 ms | 4.1 cm, 1.49 ms |
| Paper, mean of all EuRoC sequences but V2_03; time on an RTX 4090 | | 13 cm, 0.4 ms | 19 cm, 1.3 ms | 5.4 cm |

The paper values come from Table 2 (errors) and Table 1 (time for each call).
With SLAM, both sequences end under 5 cm. The abstract of the paper gives the same bound for EuRoC.
The paper means include the hard sequences, so they are larger than the values of these two easy ones.
A stereo frame takes 0.5 ms on the H200, near the 0.4 ms of the paper.

### Room: six conditions, 20 seeds

Job 26213551 rendered 120 loops and ran 600 tracker runs on 4 GPUs in 226 s.
Each cell is the ATE in cm: the median of 20 seeds, then the smallest and the largest value.
`IMU only` integrates the IMU from the true start pose and velocity. It is the baseline without a camera.

| Condition | Path | IMU only | Mono, Sim(3) | Stereo | Stereo + IMU | Stereo + SLAM |
|---|---|---|---|---|---|---|
| rich | 15 m | 84 (11 to 243) | 7.0 (3.6 to 132) | 3.1 (1.2 to 7.3) | 2.2 (1.1 to 3.3) | 1.8 (1.2 to 6.1) |
| light | 15 m | 84 (11 to 243) | 9.7 (3.1 to 40) | 2.8 (1.0 to 8.0) | 2.0 (1.3 to 4.4) | 1.9 (0.8 to 5.8) |
| fast2x | 31 m | 82 (34 to 243) | 10.6 (5.6 to 100) | 4.0 (2.0 to 15.8) | 1.9 (1.3 to 2.8) | 1.4 (1.0 to 2.8) |
| fast3x | 46 m | 118 (50 to 286) | 16.0 (5.5 to 54) | 6.1 (3.8 to 28.8) | 2.4 (1.7 to 3.3) | 1.5 (1.0 to 9.7) |
| blur | 31 m | 82 (34 to 243) | 50 (16 to 191) | 7.8 (4.3 to 19.5) | 4.3 (2.7 to 8.7) | 3.0 (2.2 to 5.1) |
| sparse | 15 m | 84 (11 to 243) | 195 (143 to 213) | 303 (84 to 883) | 7,970 (38 to 15.8 million); 7 of 20 runs lose track | 284 (132 to 1,041) |

<p align="center">
  <img src="figures/cuvslam_results.png" alt="Left: the position error along one PPO drone flight. Stereo stays between 0.1 and 1 cm; mono with a fitted scale stays between 20 cm and 2.6 m. Right: the median ATE of 20 seeds for stereo, stereo plus IMU and SLAM in six room conditions, on a log scale. All textured conditions stay under 10 cm; the sparse room goes to meters, and stereo plus IMU to 80 m." width="900">
</p>

What the numbers say:

1. **Stereo gives the true scale.** On the rich loop, stereo ends 3.1 cm off over 15 m, 0.20 % of the path. Mono finds the shape only after a scale fit, and its error is 2 to 6 times larger.
2. **The IMU helps most when the images get hard.** Fast motion: 6.1 cm becomes 2.4 cm. Blur: 7.8 cm becomes 4.3 cm. The IMU alone drifts 84 cm in 30 s, so it needs the camera.
3. **Loop closure gives the lowest error in each textured condition**, 1.4 to 3.0 cm. The path crosses itself and the rig turns more than once, so the SLAM back end sees old places again.
4. **Light jumps from 30 % to 130 % change nothing measurable.** The rich and light rows agree within the spread of the seeds.
5. **A sparse scene breaks every visual mode**, with 2 to 3 m of error on a 15 m loop. Stereo plus IMU diverges: 7 of 20 runs lose track, and the median error is 80 m. The IMU alone ends at 84 cm. So watch the tracked features of each frame: `tracker.get_last_observations(0)` gives them (U: `examples/kitti/track_kitti.py` L119). Do not trust the visual pose when their count drops.
6. **cuVSLAM on the GPU does not give bit-identical results.** Two jobs (26213228 and 26213500) tracked the same 25 textured room loops. 44 % of the stereo runs agreed to the last digit; the median difference was 0.8 %. Mono runs differed by 20 % (median). So compare modes over many seeds, not over one run.

### Drone flights: cuVSLAM next to ViPE

Job 26213551 ran 480 tracker runs on the 160 drone flights in 106 s. The ViPE values come from [`../vipe/results/drone_vipe_videos.json`](../vipe/results/drone_vipe_videos.json) (job 26188281).
Each cell is the mean of 16 flights with its 95 % interval. Mono cuVSLAM reads the decoded H.264 frames, the same input as ViPE.
ViPE `gtK` knows the true intrinsics; ViPE `dense` finds them itself. Yaw and hover flights have no path, so a Sim(3) fit has no scale ("no path").

| Motion | Scene | cuVSLAM stereo, SE(3) | cuVSLAM mono, Sim(3) | ViPE `gtK`, Sim(3) | ViPE `dense`, Sim(3) | ViPE `dense`, SE(3) |
|---|---|---|---|---|---|---|
| ppo | plain | 1.01 cm [0.83, 1.19] | 174.6 cm [164.2, 185.0] | 39.1 cm [25.2, 52.9] | 35.0 cm [24.0, 45.9] | 116.6 cm [98.3, 135.0] |
| ppo | textured | 0.43 cm [0.36, 0.49] | 112.6 cm [78.4, 146.8] | 10.0 cm [7.7, 12.2] | 10.1 cm [7.8, 12.3] | 158.7 cm [155.2, 162.3] |
| forward | plain | 0.36 cm [0.28, 0.44] | 48.2 cm [34.0, 62.5] | 61.2 cm [57.4, 65.1] | 52.0 cm [42.8, 61.3] | 351.7 cm [-31.7, 735.2] |
| forward | textured | 0.18 cm [0.15, 0.21] | 16.9 cm [15.9, 17.9] | 0.2 cm [0.2, 0.2] | 26.4 cm [13.7, 39.1] | 1122.6 cm [392.5, 1852.7] |
| sideways | plain | 0.54 cm [0.40, 0.68] | 12.1 cm [11.4, 12.7] | 41.6 cm [36.2, 46.9] | 35.0 cm [29.2, 40.9] | 51.7 cm [39.0, 64.3] |
| sideways | textured | 0.27 cm [0.21, 0.32] | 14.4 cm [14.0, 14.8] | 0.1 cm [0.1, 0.1] | 0.3 cm [0.2, 0.3] | 12.4 cm [8.7, 16.1] |
| yaw | plain | 0.30 cm [0.24, 0.36] | no path | no path | no path | 0.7 cm [0.5, 0.9] |
| yaw | textured | 0.26 cm [0.24, 0.29] | no path | no path | no path | 0.1 cm [0.1, 0.1] |
| hover | plain | 0.23 cm [0.19, 0.27] | no path | no path | no path | 1.9 cm [0.5, 3.4] |
| hover | textured | 0.28 cm [0.25, 0.31] | no path | no path | no path | 1.2 cm [1.1, 1.4] |

What the numbers say:

1. **Stereo cuVSLAM ends within 1.1 cm on every motion, in metres.** It tracked all 160 flights without a loss. On moving flights, ViPE `dense` in SE(3) ends 12 cm to 11 m off. A depth network sets its scale.
2. **With one camera on a textured scene, ViPE `gtK` is better**: 0.1 to 10 cm against 14 to 113 cm. On plain scenes, mono cuVSLAM wins forward (48 cm against 61 cm) and sideways (12 cm against 42 cm).
3. **Mono cuVSLAM is weak on the PPO flights**, 113 to 175 cm. These flights cover 8.4 m in about 2 s (105 frames at 50 fps). A likely cause: a mono tracker needs parallax to build its first map, and so short a flight gives little.
4. Stereo SLAM changes the error of a flight by 0.02 cm on average. These short flights give the back end little to correct.
5. So, on a robot with two cameras, use stereo cuVSLAM for metric poses. Use ViPE for a video from one camera, for example a human demonstration.

### Jobs

| Job | What | Hardware | Time |
|---|---|---|---|
| 26213134 | `smoke`: 5 modes on a 10 s loop | 1 GPU | 17 s |
| 26213413 | `euroc`: MH_01_easy and V1_01_easy in 3 modes | 1 GPU | 2 min 32 s |
| 26213551 | `render track eval`: 120 room loops, 160 drone copies, 1,080 tracker runs, tables and figure | 4 GPUs, 128 cores | 15 min 26 s |

The GPUs ran at about 25 % in job 26213551. Each run reads PNG files on the cores, and this sets the speed, so 16 processes share each GPU.
