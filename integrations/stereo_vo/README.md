# Stereo_VO: stereo visual odometry on the drone flights (`integrations/stereo_vo/`)

Source: [Stereo_VO](https://github.com/Tim-HW/Stereo_VO) by Timothée Fréville, MIT license, ROS 2 package `twin_vo`, commit [`374efde`](https://github.com/Tim-HW/Stereo_VO/tree/374efdec348e5c1f62de1bf34e5a39293a46e611) (2026-12-16).
Its course of 11 modules is online at <https://tim-hw.github.io/Stereo_VO/>.
`U:` means the upstream repository at that commit. "Measured" numbers come from the jobs of the section Verification.
The JSON files in [`results/`](results/) hold each number of the tables.

---

## Overview

<p align="center">
  <img src="assets/pipeline.png" alt="One frame of twin_vo as a row of tiles: a rectified stereo pair goes to Track (KLT with a round trip), Depth (z = f b / d), Motion (PnP with RANSAC) and Window (GTSAM over 10 frames), then out as ROS 2 odometry and TF. A dashed arrow carries the tracks and the pose back to Track for the next frame." width="900">
</p>

Read the tiles from left to right: one frame of twin_vo. The dashed frame is the C++ core without ROS. The dashed arrow carries the state to the next frame.

| Question | Answer |
|---|---|
| What is it? | A stereo visual odometry in C++ for ROS 2. Two calibrated cameras give the motion of the robot in metres, with no GPS and no IMU. A sliding window of 10 frames refines each pose with GTSAM. |
| What do you learn? | How each stage turns pixels into metres. How to build and run the ROS 2 package without root and without a display. How to score it against exact ground truth. |
| What do you need first? | The cuVSLAM lesson ([`integrations/cuvslam/`](../cuvslam/README.md)): its drone flights and room loops are the data here. Notebooks 23 to 27 of [`interactive_math/robotics/`](../../interactive_math/robotics/) teach the mathematics of each stage. |
| How long does it take? | 15 minutes to install and build. The full study takes about one hour on one CPU node. |
| How do you know it is right? | Every run is scored with the protocol of the cuVSLAM lesson. The same scoring code reproduces the published cuVSLAM numbers to 1e-15 m. An own NumPy copy of the pipeline has tests for each stage. |
| What does it add to the repository? | An open stereo VO whose every stage you can read, next to the closed cuVSLAM library, on the same frames. |

Two cameras a known distance apart see each corner twice. The shift between the two images gives the depth in metres, $Z = f\,b/d$.
The depths of the last frame and the pixels of the new frame then fix the motion of the camera. That motion is in metres too.
On the drone of this repository the two cameras sit 7.5 cm apart, so $f\,b$ is 18 px m. On the KITTI car of upstream it is 386 px m.

---

## Core Architecture

### One frame of twin_vo

`StereoOdometry::process` runs four stages for each frame (U: [`twin_vo/src/stereo_odometry.cpp` L21-L102](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/stereo_odometry.cpp#L21-L102)).

| Stage | What the code does | Upstream file |
|---|---|---|
| 1 Track | Pyramidal KLT from left image k-1 to left image k, 21 x 21 window, 3 levels. Each track goes back to image k-1; a round trip over 1 px drops it | [`feature_tracker.cpp` L35-L61](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/frontend/feature_tracker.cpp#L35-L61) |
| 2 Motion | The tracks that had a depth in frame k-1 give 3D-2D matches. `cv::solvePnPRansac`: at most 100 iterations, 2 px, confidence 0.999. Then Levenberg-Marquardt on the inliers. Too few inliers (30): the last motion again | [`pnp_motion.cpp` L18-L50](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/motion/pnp_motion.cpp#L18-L50) |
| 3 Depth | Below 300 features: new FAST corners, 10 px apart. Every feature: KLT from left to right on the same row, then back. Disparity 1 to 250 px; $z = f\,b/d$ | [`stereo_matcher.cpp` L22-L56](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/frontend/stereo_matcher.cpp#L22-L56) |
| 4 Window | GTSAM fixed-lag smoother over 10 frames. One stereo factor $(u_L, u_R, v)$ per sighting, 1 px with a Huber kernel. A weak motion factor from PnP. At most 150 factors per frame. A landmark joins at its second sighting. Older frames become a prior | [`sliding_window_ba.cpp` L64-L170](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/backend/sliding_window_ba.cpp#L64-L170) |
| Output | `kitti_runner`: frame index and a 3 x 4 camera-to-world matrix per line. `stereo_vo_node`: `nav_msgs/Odometry` on `/stereo_vo/odometry` and TF `odom` to `camera_optical` | [`trajectory_writer.cpp` L17-L24](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/trajectory_writer.cpp#L17-L24), [`stereo_vo_node.cpp` L1-L17](https://github.com/Tim-HW/Stereo_VO/blob/374efdec348e5c1f62de1bf34e5a39293a46e611/twin_vo/src/stereo_vo_node.cpp#L1-L17) |

The world frame is the first camera frame, in optical axes: x right, y down, z forward.

### The study

<p align="center">
  <img src="assets/study.png" alt="The drone flights and room loops go to a KITTI view and then to twin_vo (kitti_runner and ROS 2). The same flights go straight to the own NumPy VO and to cuVSLAM, which runs on a GPU. All three trackers go to one scoring step (ATE, RPE, scale) and then to the results files." width="760">
</p>

Read the figure from left to right. Three trackers read the same stereo frames; one scoring function compares them.

| Method | What runs | Where the poses come from |
|---|---|---|
| twin_vo | `kitti_runner`, no ROS, bundle adjustment on | `run_twin_vo.py --modes ba` |
| twin_vo, PnP only | `kitti_runner --no-ba`: PnP motion alone, RANSAC at 0.5 px | `run_twin_vo.py --modes pnp` |
| twin_vo, ROS 2 | `kitti_reader` publishes JPEG images at 10 frames per second; `stereo_vo_node` tracks them | `run_ros.py` |
| NumPy VO | The own NumPy and SciPy copy of the four stages ([`numpy_vo/`](numpy_vo/)) | `run_numpy_vo.py --modes ba` |
| NumPy VO, PnP only | The same without the window | `run_numpy_vo.py --modes pnp` |
| cuVSLAM stereo | cuVSLAM 17.0.1 on a GPU, saved by the cuVSLAM lesson (job 26213551) | `est_stereo.npy` of each sequence folder |

### The own NumPy VO

[`numpy_vo/`](numpy_vo/) follows the stages and the default numbers of twin_vo. It holds no upstream code. Four choices differ on purpose:

| Stage | twin_vo | NumPy VO | Why |
|---|---|---|---|
| Corners | FAST, threshold 20 | Shi-Tomasi: the smaller eigenvalue of the gradient matrix | No FAST in NumPy; the eigenvalue is the quantity that notebook 24 teaches |
| Minimal sample of RANSAC | 5 points, EPnP (OpenCV `SOLVEPNP_ITERATIVE`) | 3 points with depth in both frames, Kabsch fit in 3D | Three points need fewer samples; each hypothesis is still scored by the 2D reprojection error |
| Order in a frame | Motion first, then stereo matching | Stereo matching of the tracked features first | The 3-point sample needs the depth of frame k |
| Old frames of the window | Marginalized into a linear prior (GTSAM) | Dropped; the oldest frame of the window is held fixed | A dense marginal prior costs much more in NumPy; notebook 26 compares both on a linear toy |

| File | What it does |
|---|---|
| [`numpy_vo/geometry.py`](numpy_vo/geometry.py) | Rotations, the rectified stereo camera $(u_L, u_R, v)$ and its Jacobians |
| [`numpy_vo/frontend.py`](numpy_vo/frontend.py) | Image pyramid, pyramidal Lucas-Kanade (Bouguet 2001), round-trip check, corners, stereo matching |
| [`numpy_vo/pnp.py`](numpy_vo/pnp.py) | RANSAC sample count, Kabsch, reprojection error, Levenberg-Marquardt refinement |
| [`numpy_vo/window_ba.py`](numpy_vo/window_ba.py) | Sliding window: landmark book-keeping as twin_vo, Huber IRLS, Levenberg-Marquardt with the Schur complement |
| [`numpy_vo/pipeline.py`](numpy_vo/pipeline.py) | The frame loop of `StereoOdometry::process` |

### Files of this folder

| File | What it does | Runs in |
|---|---|---|
| [`pixi.toml`](pixi.toml), [`pixi.lock`](pixi.lock) | RoboStack Jazzy, GTSAM 4.3, OpenCV 4, compilers: conda packages only | `$STEREO_VO_WS/env` |
| [`install_env.sh`](install_env.sh) | Copies the manifest and the lock file to the work folder and installs there | any node with internet |
| [`env.sh`](env.sh) | Activates the environment and the colcon workspace; keeps ROS 2 traffic on the machine | sourced |
| [`build.sh`](build.sh) | `colcon build` of the upstream package `twin_vo`, out of source: no file is written into the submodule | any node |
| [`sequences.py`](sequences.py) | A KITTI view of each cuVSLAM sequence: links `image_0`, `image_1`, `calib.yaml`, `poses.txt` | environment |
| [`run_twin_vo.py`](run_twin_vo.py) | `kitti_runner` on many views, one process pinned to each core | environment |
| [`run_ros.py`](run_ros.py) | `kitti_reader` and `stereo_vo_node` for each view, one `ROS_DOMAIN_ID` for each parallel run | environment |
| [`run_numpy_vo.py`](run_numpy_vo.py) | The NumPy VO on many sequences | environment |
| [`evaluate.py`](evaluate.py) | Scores every run with `integrations/cuvslam/track.py` `score()`; writes `results/*.json` | environment |
| [`report.py`](report.py) | The tables of this README from `results/*.json` | environment |
| [`figures.py`](figures.py) | The two tile figures, and the SVG text inside notebook 23 | `pora` or any Python with `rsvg-convert` |
| [`../../slurms/stereo_vo.sh`](../../slurms/stereo_vo.sh) | All stages as one job on one CPU node | CPU node |

---

## Prerequisites

| Item | Value | Why |
|---|---|---|
| Hardware | A CPU node. No GPU | twin_vo and the NumPy VO run on the CPU |
| Disk | About 6 GB in `$IMV_DATA/stereo_vo` | pixi environment, colcon workspace, trajectories |
| pixi | 0.63 or newer can read the lock file | `install_env.sh`, `env.sh` |
| Data | The sequence folders of the cuVSLAM lesson: `$IMV_DATA/cuvslam/drone` (160 flights) and `$IMV_DATA/cuvslam/room` (120 loops) | `slurms/cuvslam.sh`, stage `render` |
| cuVSLAM poses | `est_stereo.npy` in each sequence folder | `slurms/cuvslam.sh`, stage `track` |
| Sequences on the Hub | [drone flights](https://huggingface.co/datasets/anatolicvs/drone-stereo-flights-160/tree/ebcb6ef88a3a93c7f5abba67b1921ab02133639a) and [room loops](https://huggingface.co/datasets/anatolicvs/mujoco-room-stereo-imu-loops-120/tree/7ddc457de8d46b09226467cb35e0aa53235ba935); the fetch commands are in the cuVSLAM lesson, section Prerequisites | Skip the render stage |
| Estimated paths on the Hub | [`anatolicvs/stereo-vo-drone-room-trajectories`](https://huggingface.co/datasets/anatolicvs/stereo-vo-drone-room-trajectories/tree/d23cc9e129d891456ec71c00f8b76301e6253b90), commit `d23cc9e`: the paths of the 5 runs of twin_vo, the NumPy VO and ROS 2 (no cuVSLAM output), and the results files | Score without a new run |

The environment resolves to GTSAM 4.3.0, OpenCV 4.13.0, Eigen 5.0.1 and rclcpp 28.1.21 (ROS 2 Jazzy) on Python 3.12.16 (`pixi.lock`).
`pixi.toml` pins OpenCV 4: twin_vo asks CMake for the module `calib3d`, and OpenCV 5 moves `solvePnPRansac` into a module `3d`.
GTSAM must be 4.3 or newer for its `std::shared_ptr` interface (U: `twin_vo/package.xml` L20-L22).

Stereo_VO has the MIT license (U: `LICENSE`). This folder holds no upstream file: `build.sh` links the submodule into a workspace outside the repository.
The KITTI images and the KITTI-derived files of the upstream course are CC BY-NC-SA 3.0. This folder uses no KITTI data.

---

## Quickstart

Run each block from the repository root.

1. Install the environment. Any node with internet works.

   ```bash
   bash integrations/stereo_vo/install_env.sh
   ```

2. Build twin_vo. The last lines list `kitti_runner`, `stereo_vo_node` and `kitti_reader`.

   ```bash
   bash integrations/stereo_vo/build.sh
   ```

3. Make the KITTI views of the drone flights.

   ```bash
   source integrations/stereo_vo/env.sh
   python -m integrations.stereo_vo.sequences --src $IMV_DATA/cuvslam/drone --out $STEREO_VO_WS/seq/drone
   ```

4. Track one flight offline, then score it.

   ```bash
   source integrations/stereo_vo/env.sh
   python -m integrations.stereo_vo.run_twin_vo --views $STEREO_VO_WS/seq/drone/textured-forward-s00/ \
       --out $STEREO_VO_WS/smoke --workers 2
   python -c "from integrations.stereo_vo.evaluate import load_kitti_txt, score_run; import numpy as np, os; \
   gt = np.load(os.environ['IMV_DATA'] + '/cuvslam/drone/textured-forward-s00/gt.npy'); \
   print(score_run(load_kitti_txt(__import__('pathlib').Path(os.environ['STEREO_VO_WS'] + '/smoke/textured-forward-s00_ba.txt'), len(gt)), gt)['ate_se3_m'])"
   ```

5. Run the same flight through ROS 2, headless.

   ```bash
   source integrations/stereo_vo/env.sh
   python -m integrations.stereo_vo.run_ros --views $STEREO_VO_WS/seq/drone/textured-forward-s00/ --fps 10 \
       --out $STEREO_VO_WS/smoke_ros --workers 1
   cat $STEREO_VO_WS/smoke_ros/runs.jsonl
   ```

6. Run the full study as one job. The stage `eval` overwrites results files of another job folder only with `FORCE=1`.

   ```bash
   tools/submit.sh --export=ALL,FORCE=1 slurms/stereo_vo.sh
   ```

---

## API/Interface

### Commands

| Command | What it does |
|---|---|
| `python -m integrations.stereo_vo.sequences --src DIR --out DIR` | One KITTI view for each sequence folder of DIR |
| `python -m integrations.stereo_vo.run_twin_vo --views DIR/*/ --modes ba pnp --out DIR --workers N` | `kitti_runner` with and without bundle adjustment; `runs.jsonl` with time, PnP failures and window restarts |
| `python -m integrations.stereo_vo.run_ros --views DIR/*/ --fps 10 --out DIR --workers N` | ROS 2 nodes for each view; `--fps native` plays at the camera rate |
| `python -m integrations.stereo_vo.run_numpy_vo --seq DIR/*/ --modes ba pnp --out DIR --workers N` | The NumPy VO; `--set max_stereo_factors=1000` changes one config key; room loops use `--room-seeds 0,1` by default |
| `python -m integrations.stereo_vo.evaluate --job JOBDIR --set drone --src DIR --cuvslam FILE --out FILE` | Scores and summaries; checks the cuVSLAM poses against the published lesson numbers |
| `python -m integrations.stereo_vo.report` | The tables of this README |

A finished run is skipped when a job runs again: a preempted job resumes where it stopped.

### The KITTI view

| File | Content |
|---|---|
| `image_0`, `image_1` | Links to `left/` and `right/` of the sequence folder: 8-bit gray PNG, names `000000.png` and up |
| `calib.yaml` | `fx`, `fy`, `cx`, `cy` and `stereo_baseline` from `meta.json`; the other keys at the defaults of `config/kitti.yaml` |
| `poses.txt` | The truth in the KITTI format, relative to the first frame. `kitti_reader` reads it |
| `source.txt` | The path of the sequence folder |

### Scores

`evaluate.py` scores every method with `score()` of [`integrations/cuvslam/track.py`](../cuvslam/track.py): the longest run of tracked frames, then [`integrations/vipe/drone/gt_metrics.py`](../vipe/drone/gt_metrics.py).

| Key | Meaning |
|---|---|
| `ate_se3_m` | RMS position error after the best rotation and shift (no scale): the headline of the tables |
| `ate_start_m` | RMS position error with both paths in their first frame, no fit |
| `end_m` | Position error of the last frame, both paths in their first frame |
| `rpe_metric_m`, `rpe_metric_deg` | Error of the motion over 5 frames, without a scale fit |
| `scale_ratio` | Length of the estimated path over the true one, from the Sim(3) fit |

The ROS runs score the frames that the node wrote. A frame dropped by the queue is a gap, as in `evaluate_kitti.py` (U: `twin_vo/python/evaluate_kitti.py` L96-L98).

---

## Results

### Drone flights: 160 flights, 6 methods

Each cell is the ATE in cm after the best rotation and shift. It is the mean of 16 flights with its 95 % interval, as in the cuVSLAM lesson.
A flight has 96 to 120 frames. It goes 2.5 m forward or sideways, turns on the spot or hovers. A PPO flight covers 8.4 m in about 2 s.
"lost" marks runs with no score: a path that left the scene (beyond 1000 km) or a run that stopped.

| Motion | Scene | twin_vo | twin_vo, PnP only | twin_vo, 500 factors | twin_vo, ROS 2 | NumPy VO | NumPy VO, PnP only | cuVSLAM stereo |
|---|---|---|---|---|---|---|---|---|
| ppo | plain | 55.78 [35.35, 76.22] | 35.88 [19.53, 52.24]; 4 lost | 56.54 [35.99, 77.10] | 50.50 [32.55, 68.45] | 63.13 [43.27, 82.99] | 33.82 [16.81, 50.83] | 1.01 [0.83, 1.19] |
| ppo | textured | 1.98 [0.65, 3.30] | 0.46 [0.38, 0.53] | 0.63 [0.47, 0.78] | 1.90 [0.81, 2.99] | 2.47 [0.33, 4.60] | 1.20 [1.00, 1.40] | 0.43 [0.36, 0.49] |
| forward | plain | 0.68 [0.59, 0.77] | 1.13 [0.98, 1.29] | 0.68 [0.59, 0.77] | 0.63 [0.53, 0.74] | 1.29 [1.09, 1.49] | 1.61 [1.36, 1.85] | 0.36 [0.28, 0.44] |
| forward | textured | 0.42 [0.33, 0.50] | 0.21 [0.18, 0.23] | 0.28 [0.23, 0.33] | 0.47 [0.36, 0.58] | 0.68 [0.53, 0.83] | 0.45 [0.36, 0.54] | 0.18 [0.15, 0.21] |
| sideways | plain | 0.72 [0.59, 0.85] | 1.70 [1.57, 1.83] | 0.73 [0.60, 0.86] | 0.70 [0.56, 0.84] | 1.53 [1.16, 1.91] | 3.34 [2.57, 4.12] | 0.54 [0.40, 0.68] |
| sideways | textured | 0.15 [0.12, 0.18] | 0.23 [0.20, 0.27] | 0.22 [0.20, 0.25] | 0.15 [0.13, 0.18] | 0.14 [0.11, 0.18] | 0.28 [0.25, 0.31] | 0.27 [0.21, 0.32] |
| yaw | plain | 0.39 [0.35, 0.43] | 0.33 [0.26, 0.40] | 0.39 [0.35, 0.43] | 0.34 [0.30, 0.38] | 0.38 [0.31, 0.44] | 0.53 [0.44, 0.62] | 0.30 [0.24, 0.36] |
| yaw | textured | 0.40 [0.31, 0.49] | 0.14 [0.12, 0.16] | 0.20 [0.16, 0.23] | 0.40 [0.31, 0.48] | 0.29 [0.25, 0.34] | 0.18 [0.15, 0.22] | 0.26 [0.24, 0.29] |
| hover | plain | 0.17 [0.15, 0.20] | 0.21 [0.19, 0.24] | 0.17 [0.15, 0.20] | 0.16 [0.14, 0.19] | 0.33 [0.26, 0.40] | 0.44 [0.37, 0.50] | 0.23 [0.19, 0.27] |
| hover | textured | 0.12 [0.10, 0.13] | 0.09 [0.08, 0.11] | 0.09 [0.07, 0.10] | 0.12 [0.10, 0.13] | 0.10 [0.09, 0.12] | 0.09 [0.07, 0.10] | 0.28 [0.25, 0.31] |

Source: [`results/stereo_vo_drone.json`](results/stereo_vo_drone.json). The RPE over 5 frames and the path-length ratio of every cell are in the same file.

What the numbers say:

1. A 7.5 cm stereo rig gives millimetre paths on textured flights. Without the window, twin_vo ends at 0.09 to 0.46 cm. cuVSLAM ends at 0.18 to 0.43 cm.
2. On textured flights the window with its default cap of 150 stereo factors for each frame raises the error. Forward: 0.21 cm without it, 0.42 cm with it. PPO: 0.46 cm against 1.98 cm.
3. A cap of 500 factors brings the window back near PnP: 0.28 cm forward, 0.63 cm PPO. On plain flights the cap changes nothing. There the window helps: sideways 1.70 cm without it, 0.72 cm with it.
4. Fast flights over a plain floor break both stereo VOs. On the plain PPO flights twin_vo ends 36 to 57 cm off; cuVSLAM ends 1.01 cm off. PnP fails on 122 of 1692 frames with the window and on 393 without it (`runs.jsonl` of the job). Then twin_vo repeats the last motion. 4 of 16 runs without the window leave the scene.
5. Through ROS 2 twin_vo gives the offline numbers. The node wrote 18,619 of 18,744 frames at 5 frames per second. 8 runs shared one node. Plain forward: 0.63 cm against 0.68 cm offline.
6. The NumPy VO shows the same pattern as twin_vo. The window helps on plain flights (sideways 3.34 to 1.53 cm) and does not on textured ones. With 1000 factors for each frame its textured PPO error falls from 2.47 cm to 0.61 cm.

### Room loops: 120 loops of 15 to 46 m

Each cell is the ATE in cm: the median of 20 seeds, then the smallest and the largest value. The cuVSLAM lesson uses the same form.
The NumPy VO ran on seeds 0 and 1 of each condition only. It needs 0.4 to 0.8 s per frame, and a loop has 900 frames.

| Condition | twin_vo | twin_vo, PnP only | twin_vo, 500 factors | NumPy VO | NumPy VO, PnP only | cuVSLAM stereo |
|---|---|---|---|---|---|---|
| rich | 6.1 (3.4 to 9.9) | 3.4 (1.2 to 9.5) | 3.1 (2.1 to 6.2) | 7.3 (3.9 to 10.8) | 6.8 (3.9 to 9.7) | 3.1 (1.2 to 7.3) |
| light | 5.2 (3.0 to 11.7) | 3.6 (1.5 to 8.5) | 3.1 (1.8 to 5.4) | 8.1 (4.5 to 11.7) | 6.1 (3.5 to 8.8) | 2.8 (1.0 to 8.0) |
| fast2x | 8.3 (3.5 to 15.8) | 3.1 (1.6 to 7.3) | 4.1 (2.1 to 6.0) | 15.5 (6.2 to 24.8) | 6.4 (4.9 to 7.9) | 4.0 (2.0 to 15.8) |
| fast3x | 9.5 (5.1 to 21.2) | 3.4 (2.1 to 4.7) | 4.6 (3.3 to 7.6) | 21.7 (8.8 to 34.6) | 11.1 (6.4 to 15.7) | 6.1 (3.8 to 28.8) |
| blur | no score; 20 lost | no score; 20 lost | no score; 20 lost | 388.3 (278.3 to 498.3) | 247.8 (161.2 to 334.3) | 7.8 (4.3 to 19.5) |
| sparse | no score; 20 lost | 215.4 (213.9 to 216.6) | no score; 20 lost | 220.9 (98.1 to 343.6) | 216.0 (215.8 to 216.2) | 303.3 (84.5 to 883.3) |

Source: [`results/stereo_vo_room.json`](results/stereo_vo_room.json), also with the end-point error and the RPE.

What the numbers say:

1. On the four textured conditions, twin_vo without the window matches cuVSLAM. It ends 3.4 against 3.1 cm on the rich loops, 3.4 against 6.1 cm at 3 times the speed.
2. The window with 150 factors doubles the error on these 900-frame loops (6.1 cm rich). With 500 factors it is back at 3.1 cm. On KITTI, upstream reports the opposite order (0.96 % drift with the window, 1.78 % without, U: `course/tools/results.json`). There the rig has $f\,b$ = 386 px m; here it has 41 px m.
3. Motion blur and the sparse room stop twin_vo. Every window run on these loops ends early: GTSAM throws an indeterminate-system exception and `kitti_runner` exits with status 1. Without the window, PnP fails on 9,895 of 18,000 blurred frames. It fails on 17,980 of 18,000 sparse frames. The blurred loops end with cuVSLAM at 7.8 cm; in the sparse room it ends meters off too.

---

## Verification

### Tests

```bash
source integrations/stereo_vo/env.sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q -p no:cacheprovider integrations/stereo_vo/tests
```

It prints `26 passed`. The tests need no compiled program and no GPU. They check these parts:

- Geometry: rotation round trips, back-projection against projection, the stereo Jacobians against central differences.
- Front end: Lucas-Kanade finds known sub-pixel and large shifts. The round trip drops a changed patch. Stereo matching gives the depth of a plane. Corners keep their spacing.
- RANSAC: the sample count against the Fischler-Bolles example and a Monte Carlo run; the motion under 30 % gross errors.
- Window: the Schur solve equals the dense solve, a window converges to the truth, the landmark book-keeping keeps 11 frames.
- End to end: the NumPy VO tracks a camera in front of a rendered wall to under 1 cm.
- Tools: the KITTI pose files and the scores of a perfect and a scaled path. Also the SVG text inside notebook 23.

### Scoring check

`evaluate.py` scores the saved cuVSLAM poses of the cuVSLAM lesson again. It reproduces the published ATE of all 160 flights to 1e-15 m. It reproduces all 120 room loops to 1e-14 m (`cuvslam_check` in the results files).

### Jobs

| Job | What | Hardware | Time |
|---|---|---|---|
| Slurm 26317721 | All stages on CPU nodes; preempted 3 times, then resumed | 72 to 128 cores | 39 min in the last part |
| Interactive allocation 26317092 | twin_vo and the NumPy VO on the room loops. The 500-factor runs. The ROS 2 pass at 5 frames per second | 64 cores, shared | about 50 min |
| Slurm 26322013 | `STAGES=eval` on the study folder: both results files | CPU node | 2 min |

The deterministic stages (twin_vo offline, the NumPy VO) give the same file in every job. The study folder `$STEREO_VO_WS/runs/study_2026-12-18` links each stage once. So each number of the tables comes from one run.

### Notebooks

Notebooks 23 to 27 of `interactive_math/robotics/` teach the stages. They cover stereo depth, Lucas-Kanade tracking, RANSAC and PnP, the sliding window and the error measures.
Each one passes the 10 checks of `interactive_math/check.py --drag --wasm`.
