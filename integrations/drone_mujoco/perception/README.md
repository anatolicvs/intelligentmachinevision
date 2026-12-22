# Drone Perception: Camera Geometry, Calibration, Features and a Gate-Corner Network

This lesson teaches the vision part of the drone course from first principles.
It uses the X2 drone and the gate course of `integrations/drone_mujoco/scene/course.py`.
Each claim has a measurement from this folder. Each measurement has a 95 % interval.
Part 1 to part 5 cover classical computer vision: camera model, calibration, frames, feature matching and PnP.
Part 6 and part 7 cover deep learning: a gate-corner network, its training trade-offs and its ONNX export.
All images come from MuJoCo renders with known camera poses.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Scene | X2 drone (MuJoCo Menagerie `skydio_x2`, Apache-2.0) and 3 gates of `integrations/drone_mujoco/scene/course.py` |
| Camera | Front camera `front`, fovy 90 degrees. Parts 1 to 5 render 640 x 480; parts 6 and 7 render 256 x 192 |
| Classical parts | 5 scripts, CPU only, 40 cores, 36 worker processes. Section 6 to section 10 |
| Network | ResNet-18 trunk, 3 deconvolutions, soft-argmax: 12,750,661 weights. Section 11 |
| Sweep | 135 runs in 3 jobs: data size, pretraining, regularization, hue augmentation, optimizer, batch size, near distractors. 5 seeds per configuration. Section 11 |
| Export | ONNX opset 17, batch 1 and dynamic batch, with a JSON contract. Section 12 |
| Results | [`results/`](results/): JSON files and figures. Raw runs stay in `$IMV_DATA/drone_mujoco/perception/runs` |

What the runs measured:

| Question | Answer from this folder |
|---|---|
| Does the OpenCV model of the MuJoCo camera hit the rendered pixels? | Yes. Mean error 0.116 px (95 %: 0.113 to 0.119) over 2005 markers. The pixel-edge convention gives 0.717 px |
| Does a low reprojection RMS prove a good calibration? | No. 30 fronto-parallel views give RMS 0.077 px, but the focal length is 154 % wrong |
| How many views does Zhang calibration need here? | 3 to 4 good views give a model error of 1.6 px. More views stop at about 1 px, set by the corner detector |
| When does two-view geometry fail? | Repetitive floor texture: 0 of 24 pairs at 0.79 m baseline. Textureless scenes: 30 keypoints, 3 to 5 of 24 pairs |
| Why 4 gate corners and not 3? | P3P gives 2 to 4 poses in 775 of 840 views. The 4th corner picks the true pose in 840 of 840 |
| What sets the gate pose error? | Far frontal views: the plane pose is ill-conditioned. 0.5 px of corner noise gives 14 degrees at 10 m |
| What does ImageNet pretraining buy? | 0.64 px against 0.83 px on `test_iid` (16000 images). Scratch with 64000 images (0.80 px) stays behind pretraining with 4000 images (0.78 px) |
| Why does the network fail on the plain course? | A second gate of almost the same size splits the heatmap. The training data had other gates only 2.5 to 8 m behind the target |
| Does a data fix work? | Yes. Train with other gates 0.3 to 3 m behind the target. Course error: 2.44 px to 0.72 px. Pose success: 0.75 to 0.93. Cost on `test_iid`: +0.05 px |
| Does the ONNX file match PyTorch? | Max corner difference 6.1e-5 px on 64 images, batch 1 to 64 |

### 1.2 Stage map

<p align="center">
  <img src="assets/flow_int-drone-perception-stages.png" alt="scene/course.py builds the X2 drone and 3 gates. Every part starts from this scene: part 1, the camera model (K, MuJoCo to OpenCV); part 2, calibration (checkerboard, distortion); part 3, frames (SE(3), quaternions); part 4, features (ORB, SIFT, E, H), which also uses part 3; part 5, the gate pose (colour detector and PnP), which also uses part 1; and the data of part 6 (domain randomization and a background provider). The part 6 sweep trains on the GPU: 135 runs in 3 jobs. Part 7 exports ONNX and JSON for the edge and ROS 2 stages in other folders." width="920">
</p>

*Read the scene first: it feeds all parts in the middle row. The arrow under the row joins part 1 to part 5; part 6 turns down and the bottom row runs from right to left.*

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/).
Section 5 gives the commands that make these files.
A claim about a library names its documentation at the installed version, or a paper.
A claim about the scene names the file and the line.

## 2. Terms

| Term | Meaning here |
|---|---|
| MuJoCo camera frame | +x right, +y up, the camera looks along -z [S1] |
| OpenCV camera frame | +x right, +y down, the camera looks along +z |
| Intrinsics `K` | Focal length `f` in pixels and principal point `(cx, cy)` |
| Extrinsics `(R, t)` | Map a world point into the OpenCV camera frame: `X_c = R X_w + t` |
| Distortion coefficients | Brown-Conrady `(k1, k2, p1, p2)` in the OpenCV order [S1] [S2] |
| Reprojection RMS | RMS pixel distance between detected corners and the corners of the fitted model, on the calibration views |
| Held-out RMS | The same distance on 30 views that the calibration did not see, after `solvePnP` with the fitted model |
| Model error | Pixel distance between the true and the fitted camera model for the same ray, over the image (`camera.ray_error_px`) |
| View | One rendered image with a known camera pose |
| Pair | Two frames of one flight, for relative pose |
| Corner | One of the 4 outer corners of the front face of a gate, order TL, TR, BR, BL |
| Pose success | Rotation error below 5 degrees and translation error below 10 % of the distance |
| Split | One data set of part 6: `train`, `train_near`, `val`, `test_iid`, `shift_colour`, `shift_light`, `course` |
| Run | One training of one configuration with one seed |
| Sweep | All 135 runs of part 6 |
| Near distractor | Another gate 0.3 to 3 m behind the target gate, in the `train_near` split |
| Background provider | A function `(rng, h, w) -> image or None` that paints the sky pixels of a training image |

## 3. Core Architecture

| File | Part | What it does |
|---|---|---|
| [`camera.py`](camera.py) | 1, 2 | `K` from fovy, MuJoCo-to-OpenCV extrinsics, projection, distortion, Newton undistortion, model error |
| [`transforms.py`](transforms.py) | 3 | SE(3) compose and inverse, quaternion orders, the world-body-camera chain, `look_at` |
| [`scenes.py`](scenes.py) | all | Gate corners, corner markers, checkerboard model, textured and textureless worlds |
| [`exp_geometry.py`](exp_geometry.py) | 1, 3 | Projection against segmentation centroids; frame chain against `cam_xpos` and `cam_xmat` |
| [`calibration.py`](calibration.py) | 2 | Distorted board renders, Zhang calibration, view-count sweep, degenerate view sets |
| [`trajectory.py`](trajectory.py) | 4, 5 | A flight through the gates at 2 m/s with coordinated-turn roll |
| [`features.py`](features.py) | 4 | ORB and SIFT pairs, ratio test, essential matrix, homography, scale, failure scenes |
| [`gate_pose.py`](gate_pose.py) | 5 | Colour and contour detector, IPPE PnP, P3P solution count, distance and angle grid |
| [`keypoint_data.py`](keypoint_data.py) | 6 | Domain-randomized renders, 7 splits, near distractors, background provider |
| [`keypoint_net.py`](keypoint_net.py) | 6 | ResNet-18, 3 deconvolutions, soft-argmax with a learned temperature |
| [`train_keypoints.py`](train_keypoints.py) | 6 | `train(cfg, background)`, GPU augmentation, metrics, sweep shards, classical baseline |
| [`export_onnx.py`](export_onnx.py) | 7 | ONNX export, parity check, CPU latency, accuracy of the file, JSON contract |
| [`report.py`](report.py) | all | Compact result files and figures in `results/` |
| [`../../../slurms/drone_perception.sh`](../../../slurms/drone_perception.sh) | 6, 7 | One Slurm job: data, CPU parts, sweep, baseline, export |

The frames of one camera image:

<p align="center">
  <img src="assets/flow_int-drone-perception-frames.png" alt="The world frame W has z up. T_WB, from the freejoint qpos (wxyz), gives the body frame B of the X2. T_BC, from pos and xyaxes of the camera 'front', gives the MuJoCo camera frame C: -z forward, y up. diag(1, -1, -1) turns it into the OpenCV camera frame: +z forward, y down. K maps it to the pixel (u, v), with pixel centres at integers." width="920">
</p>

*Read from left to right: each arrow names the transform from one frame to the next.*

## 4. Prerequisites

| Item | Value |
|---|---|
| Python environment | `$IMV_DATA/drone_mujoco/perception/venv`, made by [`install_env.sh`](install_env.sh) from [`requirements.lock.txt`](requirements.lock.txt) |
| Main versions | Python 3.12, MuJoCo 4.1.0, OpenCV 5.1.0 (`opencv-python-headless` 5.1.0.95), torch 2.15.0+cu132, torchvision 0.29.2, onnx 1.23.2, onnxruntime 1.32.0 |
| Renderer | `MUJOCO_GL=egl` with a GPU, or `MUJOCO_GL=osmesa` |
| GPU | Compute capability 7.5 or newer. The torch 2.15 cu132 wheel has no kernels for 7.0 (V100) |
| Pretrained weights | torchvision `ResNet18_Weights.IMAGENET1K_V1`, file `resnet18-f37072fd.pth`, in `$IMV_DATA/drone_mujoco/perception/torch_home`. See section 17 for its terms |
| Shared settings | [`tools/env.sh`](../../../tools/env.sh) sets `IMV_DATA` |

## 5. Quickstart

Run all commands from the repository root.

1. Make the environment one time. It needs the internet.

   ```bash
   bash integrations/drone_mujoco/perception/install_env.sh
   ```

2. Run part 1 to part 5 on the CPU. Each script writes one JSON file.

   ```bash
   source tools/env.sh
   PY=$IMV_DATA/drone_mujoco/perception/venv/bin/python
   OUT=$IMV_DATA/drone_mujoco/perception/runs/cv
   export MUJOCO_GL=egl PYTHONNOUSERSITE=1 PYTHONPATH=$PWD OMP_NUM_THREADS=1
   $PY -m integrations.drone_mujoco.perception.exp_geometry --out $OUT
   $PY -m integrations.drone_mujoco.perception.calibration --out $OUT --workers 36
   $PY -m integrations.drone_mujoco.perception.features --out $OUT --workers 36
   $PY -m integrations.drone_mujoco.perception.gate_pose --out $OUT --workers 36
   ```

3. Run part 6 as 3 Slurm jobs. Each job uses all GPUs of its node. The jobs are independent.

   ```bash
   tools/submit.sh slurms/drone_perception.sh                                    # main set, 64 runs
   tools/submit.sh --export=ALL,STAGES="data bench train export",SET=more,TRAIN_SIZE=64000 slurms/drone_perception.sh
   tools/submit.sh --export=ALL,STAGES="data train",SET=near,USE_MPS=1 slurms/drone_perception.sh
   ```

4. Export the 2 `near` networks of section 12 on the CPU.

   ```bash
   source tools/env.sh
   P=$IMV_DATA/drone_mujoco/perception
   for m in pre_s2:onnx_near_pre scratch_s3:onnx_near_scratch; do
     PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $P/venv/bin/python -m integrations.drone_mujoco.perception.export_onnx \
       --checkpoint $P/runs/JOB3/sweep/checkpoints/near_n16000_${m%%:*}.pt --data $P/data --out $P/${m##*:}
   done
   ```

5. Write the result files and figures of this folder. Replace `JOB1`, `JOB2` and `JOB3` with the job ids.

   ```bash
   source tools/env.sh
   P=$IMV_DATA/drone_mujoco/perception
   MUJOCO_GL=egl PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $P/venv/bin/python -m integrations.drone_mujoco.perception.report \
     --run $P/runs/JOB1 $P/runs/JOB2 $P/runs/JOB3 --onnx $P/onnx_near_pre $P/onnx_near_scratch \
     --cv $P/runs/cv --data $P/data --out integrations/drone_mujoco/perception/results
   ```

## 6. Part 1: the camera model

### 6.1 Theory

MuJoCo gives the camera a vertical field of view `fovy` in degrees [S1].
For an image of height `H`, the focal length in pixels is `f = (H / 2) / tan(fovy / 2)`.
Pixels are square, so `fx = fy = f`.
OpenCV puts pixel centres at integer coordinates, so the image centre is `((W - 1) / 2, (H - 1) / 2)`.
The MuJoCo 4.1.0 documentation uses the same rule for `principalpixel` [S1].
A MuJoCo camera looks along -z with y up [S1]. OpenCV looks along +z with y down.
A rotation of 180 degrees about x, `diag(1, -1, -1)`, maps one frame to the other.

`camera.extrinsics_from_mj` turns `cam_xpos` and `cam_xmat` into OpenCV extrinsics:

```text
R = diag(1, -1, -1) @ cam_xmat.T
t = -R @ cam_xpos
```

### 6.2 Experiment

`exp_geometry.part1_camera` puts 4 small spheres on the outer corners of each gate (radius 0.02 m, geom group 4).
It renders 300 random views of the course with segmentation.
The centroid of each sphere's pixels is the measured image point.
The script then projects the sphere centres with each candidate model.
A sphere projects to an ellipse, so its centroid can differ from the projected centre by a small amount.

### 6.3 Results

Source: [`results/geometry.json`](results/geometry.json). The interval is a bootstrap of the mean over markers.

| Model | 1280 x 960 (2005 markers) | 640 x 480 (550 markers) |
|---|---|---|
| OpenCV centres, `cx = (W - 1) / 2` | 0.116 px (0.113 to 0.119) | 0.123 px (0.118 to 0.128) |
| Pixel edges, `cx = W / 2` | 0.717 px (0.713 to 0.721) | 0.714 px (0.705 to 0.722) |
| `course.project_points` | 0.717 px (0.713 to 0.721) | 0.714 px (0.706 to 0.722) |
| fovy read as the horizontal field of view | 74.6 px (72.5 to 76.7) | 56.3 px (54.0 to 58.4) |

| Check | Result |
|---|---|
| Mean signed error `(du, dv)` of the OpenCV model, 1280 x 960 | (0.0024, 0.0024) px. Both intervals contain 0 |
| Corners in front of the camera without the axis flip | 0 of 800 (200 views x 4 corners) |
| Wall time | 48 s, one process |

The OpenCV model has no measurable bias.
The pixel-edge model has an offset of half a pixel in u and in v: `0.5 * sqrt(2) = 0.707` px.
`course.project_points` uses `u = W / 2 + f x / z` (`integrations/drone_mujoco/scene/course.py:350`).
Its pixel coordinates sit 0.5 px right and 0.5 px down from the OpenCV convention.
This matters when its points feed an OpenCV function such as `solvePnP`.

## 7. Part 2: calibration

### 7.1 Theory

Zhang calibration fits `K` and the distortion from several views of a planar board [S3].
Each view of a plane gives a homography. Each homography gives 2 constraints on `K`.
The fit then minimizes the reprojection error over all corners with Levenberg-Marquardt.
The reprojection RMS measures how well the model fits the calibration views.
It does not measure whether the model is right in the parts of the image without corners.

### 7.2 Experiment

`calibration.py` renders a 10 x 7 checkerboard (9 x 6 inner corners, 3 cm squares) at 640 x 480.

1. MuJoCo renders a pinhole image with a 120 px border at the same focal length.
2. `cv2.remap` applies the true distortion `(k1, k2, p1, p2) = (-0.30, 0.09, 0.0010, -0.0007)`.
3. The script adds Gaussian noise with sigma 2 grey levels.
4. `cv2.findChessboardCornersSB` finds the corners. `cv2.calibrateCamera` fits `K`, `k1`, `k2`, `p1`, `p2` (k3 fixed).
5. One pass drops each view with a per-view RMS above 3 times the median.
6. The model error compares the fitted and the true model over a grid of image points, every 8 px.

There are 3 view sets:

| Set | Views | Board tilt | Distance |
|---|---|---|---|
| good | 150 (120 for calibration, 30 held out) | 10 to 55 degrees | 0.22 to 0.55 m |
| fronto_parallel | 40 | 0 degrees | 0.22 to 0.55 m |
| central_small | 40 | 10 to 55 degrees | 0.45 to 0.8 m, all corners in the central 40 % of the image |

Each table row uses 20 random subsets of the set. The interval is the order-statistic 95 % interval of the median.

### 7.3 Results

Source: [`results/calibration.json`](results/calibration.json). Figure: [`results/figures/calibration.png`](results/figures/calibration.png).

| Set, views | Reprojection RMS (px) | Held-out RMS (px) | Model error, radius < 200 px | Model error, radius >= 300 px | Focal error (%) |
|---|---|---|---|---|---|
| good, 2 | 0.092 (0.077 to 0.123) | 0.161 (0.142 to 0.232) | 1.69 (1.33 to 5.85) | 8.74 (4.03 to 14.5) | 0.23 (-0.40 to 0.43) |
| good, 3 | 0.081 (0.071 to 0.094) | 0.109 (0.100 to 0.149) | 1.12 (0.55 to 1.72) | 2.37 (1.74 to 5.77) | 0.02 (-0.16 to 0.26) |
| good, 5 | 0.097 (0.086 to 0.114) | 0.099 (0.091 to 0.131) | 0.64 (0.54 to 1.08) | 3.59 (2.39 to 7.50) | 0.17 (-0.29 to 0.27) |
| good, 10 | 0.097 (0.086 to 0.114) | 0.087 (0.082 to 0.103) | 0.54 (0.34 to 0.67) | 3.07 (1.81 to 3.66) | 0.19 (0.03 to 0.25) |
| good, 30 | 0.100 (0.095 to 0.115) | 0.084 (0.082 to 0.093) | 0.37 (0.28 to 0.59) | 1.98 (1.36 to 2.52) | 0.16 (0.10 to 0.22) |
| good, 50 | 0.099 (0.095 to 0.113) | 0.082 (0.081 to 0.086) | 0.25 (0.18 to 0.35) | 1.96 (1.46 to 2.80) | 0.14 (0.11 to 0.21) |
| good, 80 | 0.106 (0.099 to 0.111) | 0.082 (0.081 to 0.085) | 0.52 (0.24 to 0.62) | 2.65 (2.07 to 2.84) | 0.24 (0.16 to 0.29) |
| fronto_parallel, 30 | 0.077 (0.074 to 0.078) | 2.95 (2.90 to 3.02) | 525 (462 to 672) | 22600 (19800 to 29300) | 154 (148 to 167) |
| central_small, 30 | 0.092 (0.091 to 0.093) | 0.165 (0.162 to 0.173) | 0.97 (0.80 to 1.16) | 11.2 (7.9 to 12.1) | -0.01 (-0.12 to 0.07) |

The image corners sit 399 px from the centre. In the good views, 7349 of 7613 board corners lie within 200 px of it. 264 lie at 200 to 300 px.

| Check | Result |
|---|---|
| Corner detector error, good set | Mean 0.21 px, 95th percentile 0.42 px, max 19.4 px (one view) |
| Radial bias of the detector, good set | +0.05 px below 100 px radius, -0.04 px at 200 to 300 px. Fronto-parallel set: -0.22 px at 200 to 300 px |
| k3 free instead of fixed, 5 good views | Model error at radius >= 300 px: 5.72 px against 3.59 px |
| Wall time | 25 s, 36 workers |

What the table shows:

- The fronto-parallel set has the lowest reprojection RMS and the worst model. All boards are parallel to the image, so `f` and the board distance trade off [S3].
- The central_small set fits the centre to 0.97 px. The error at the image corners is 11.2 px, where no board corner was.
- The held-out RMS on good views catches the fronto-parallel failure (2.95 px). It misses the central_small failure, because its held-out views also cover the centre only.
- More good views improve the centre: 1.69 px with 2 views, 0.25 px with 50 views. The image corners stay at about 2 px: no view puts a board corner there.
- At 80 views, 11 of 20 subsets have a principal point error of 0.31 to 0.78 px. The other 9 have 0.06 to 0.24 px. One candidate cause: a view with a small corner error below the 0.5 px drop rule.
- MuJoCo 4.1.0 has a camera attribute `distortion` [S1]. `mujoco.Renderer` ignored it in this run: section 14.

## 8. Part 3: frames and quaternions

### 8.1 Theory

The pose of the camera in the world is a chain: `T_WC = T_WB @ T_BC`.
`T_WB` comes from the freejoint `qpos`: position, then a quaternion in the order `(w, x, y, z)`.
`T_BC` comes from the `pos` and `xyaxes` of camera `front` in the body.
`scipy.spatial.transform.Rotation.from_quat` reads `(x, y, z, w)` (scipy 1.18.1 default).
The inverse of `[R t; 0 1]` is `[R^T, -R^T t; 0 1]`.

### 8.2 Results

Source: [`results/geometry.json`](results/geometry.json), key `part3_transforms`, 500 random drone poses.

| Check | Result |
|---|---|
| Chain `T_WB @ T_BC` against MuJoCo `cam_xpos` | Max error 8.9e-16 m |
| Chain rotation against `cam_xmat` | Max entry error 7.8e-16 |
| `se3_inv(T) @ T` against the identity | Max error 1.3e-15 |
| Own `quat_to_mat` against `mju_quat2Mat` | Max angle 2.1e-6 degrees |
| scipy fed `(w, x, y, z)` without reordering | Mean angle error 141.8 degrees (min 15.4, max 179.9) |
| Composition in the wrong order, `T_BC @ T_WB` | Mean position error 6.53 m |
| `T_BC` of camera `front` | Camera at body `(-0.165, 0, 0.06)`; camera x = body +y, camera y = body +z |

A quaternion read in the wrong order gives a valid rotation, so no check fails at once.
Only a test against a second source, here `cam_xmat`, catches it.

## 9. Part 4: feature matching and two-view geometry

### 9.1 Theory

| Matrix | Maps | Degrees of freedom | Minimum points |
|---|---|---|---|
| Homography `H` | Plane points between two views | 8 (3 x 3, up to scale) | 4 [S4] |
| Fundamental `F` | Point to epipolar line, any scene | 7 (up to scale, det 0) | 7 [S4] |
| Essential `E = [t]x R` | The same in normalized coordinates | 5 (3 rotation, 2 translation direction) | 5 [S5] |

`E` has rank 2 and two equal singular values [S4].
`recoverPose` returns `t` with unit length: the scale of the translation is not in the images [S2].
The ratio test keeps a match if the best distance is below a fraction of the second best [S6]. The fraction is 0.75 for SIFT and 0.8 for ORB.
Cross-check keeps a match when each point is the other's best match.

### 9.2 Experiment

`trajectory.flight` flies the drone through the 3 gates at 2 m/s, 30 frames per second.
`features.py` makes pairs of frames 1, 3, 6 and 12 frames apart.
These gaps give median baselines of 0.07, 0.20, 0.40 and 0.79 m.
It also makes pure rotations of 3, 8 and 15 degrees about the camera centre.

| Scene | What it changes |
|---|---|
| `course` | The plain course: the Menagerie floor is a checker texture [S19] |
| `textured` | Noise texture on the floor and 4 walls (`scenes.add_textured_world`) |
| `textureless` | Grey floor, flat sky |

For each pair the script finds the essential matrix with RANSAC (1 px), then `recoverPose`.
The rendered depth gives the true match for each keypoint: a match is right within 3 px.
A pair succeeds with rotation error below 2 degrees and translation direction error below 10 degrees.
Each condition has 24 pairs. Rates have Wilson 95 % intervals; medians have order-statistic intervals.

### 9.3 Results

Source: [`results/features.json`](results/features.json). Figure: [`results/figures/features.png`](results/figures/features.png).

Match precision of SIFT, median over pairs, ratio test / cross-check:

| Scene | 0.07 m | 0.20 m | 0.40 m | 0.79 m |
|---|---|---|---|---|
| textured | 0.98 / 0.92 | 0.96 / 0.83 | 0.95 / 0.73 | 0.92 / 0.57 |
| course | 0.71 / 0.71 | 0.44 / 0.37 | 0.19 / 0.15 | 0.05 / 0.05 |
| textureless | 0.71 / 0.70 | 0.46 / 0.50 | 0.33 / 0.36 | 0.35 / 0.29 |

Pose success, SIFT with the ratio test (Wilson 95 % interval):

| Scene | 0.07 m | 0.20 m | 0.40 m | 0.79 m |
|---|---|---|---|---|
| textured | 23/24 (0.80 to 0.99) | 24/24 (0.86 to 1.00) | 21/24 (0.69 to 0.96) | 19/24 (0.60 to 0.91) |
| course | 14/24 (0.39 to 0.76) | 8/24 (0.18 to 0.53) | 1/24 (0.01 to 0.20) | 0/24 (0.00 to 0.14) |
| textureless | 5/24 (0.09 to 0.40) | 4/24 (0.07 to 0.36) | 5/24 (0.09 to 0.40) | 3/24 (0.04 to 0.31) |

| Check | Result |
|---|---|
| Keypoints per frame, SIFT, median | textured 1393, course 187 to 200, textureless 30 |
| ORB with the ratio test, textured, 0.07 m | 10/24 (0.24 to 0.61): median translation direction error 11.1 degrees |
| Pure rotation, SIFT, textured | Rotation error 0.06, 0.05, 0.06 degrees for 3, 8, 15 degrees. No translation direction exists |
| `E` of `findEssentialMat`, 918 translation pairs | Median `s2/s1` = 1.0000, median `s3/s1` = 9.1e-16 |
| Linear 8-point `E` on the inliers, 912 pairs | Median `s3/s1` = 1.6e-4, max 0.51: not an essential matrix before projection to `(s, s, 0)` |
| Wall time | 112 s, 36 workers |

Gate face, 21 frames, 0.40 m baseline, 0.5 px corner noise (`features.gate_face_experiment`):

| Check | Result (median, 95 % interval) |
|---|---|
| Transfer error of `H` from the 4 corners | 0.79 px (0.64 to 0.85) |
| Transfer error of the true `H = K (R + t n^T / d) K^-1` | 9.2e-14 px |
| Epipolar error of `F` from plane points only | 3.17 px (1.95 to 9.75) |
| Epipolar error of `F` from points in general position | 0.43 px (0.31 to 0.59) |
| `decomposeHomographyMat`: solutions, best rotation error, best normal error | 4; 1.05 degrees (0.75 to 1.87); 12.2 degrees (5.5 to 28.7) |

What the tables show:

- The ratio test matters more as the baseline grows: SIFT precision 0.92 against 0.57 at 0.79 m.
- The checker floor of the course repeats, so the descriptors repeat. Precision falls to 0.05, and no pair succeeds at 0.79 m.
- Points on one plane do not fix `F`. A homography explains them, and `F` keeps one free direction.
- A pure rotation gives an exact rotation but no translation direction. The homography `K R K^-1` explains the motion.

## 10. Part 5: gate pose from 4 corners

### 10.1 Theory

PnP finds the camera pose from known 3D points and their pixels.
3 points give up to 4 poses [S2] [S9]. A 4th point picks one of them.
For 4 coplanar points, IPPE returns 2 poses [S2] [S8].
The 2 poses are near each other when the plane faces the camera and the perspective effect is small.

### 10.2 Experiment

`gate_pose.py` places one red gate at 1.2 m height and hides the others.
The camera sees the gate from 7 distances (1.5 to 10 m) and 6 view angles (0 to 75 degrees). Each cell has 20 views.
The detector finds the red pixels in HSV, takes the largest contour and its convex hull.
It reduces the hull to 4 points and refines each edge with a Huber line fit.
The oracle uses the true corners plus Gaussian noise of 0.5 px.

### 10.3 Results

Source: [`results/gate_pose.json`](results/gate_pose.json). Figure: [`results/figures/gate_pose.png`](results/figures/gate_pose.png).
Median over 20 views, with the order-statistic 95 % interval.

| Distance, angle | Detector corner error (px) | Detector rotation error (deg) | Oracle rotation error (deg) | Detector translation error (%) |
|---|---|---|---|---|
| 1.5 m, 0 deg | 0.57 (0.53 to 0.59) | 0.15 (0.13 to 0.54) | 2.55 (1.56 to 3.76) | 0.36 (0.34 to 0.39) |
| 1.5 m, 60 deg | 1.62 (1.05 to 3.27) | 0.82 (0.32 to 2.09) | 0.30 (0.15 to 0.45) | 0.92 (0.43 to 1.78) |
| 3 m, 0 deg | 0.58 (0.49 to 0.62) | 1.97 (0.85 to 2.23) | 5.56 (4.81 to 6.06) | 0.66 (0.60 to 0.73) |
| 3 m, 45 deg | 2.80 (2.79 to 2.84) | 2.82 (2.80 to 2.88) | 0.46 (0.42 to 0.71) | 1.16 (1.15 to 1.18) |
| 6 m, 0 deg | 0.56 (0.49 to 0.59) | 5.22 (3.70 to 5.71) | 8.81 (6.97 to 11.71) | 1.15 (0.92 to 1.29) |
| 6 m, 45 deg | 1.50 (1.47 to 1.55) | 3.63 (3.52 to 3.76) | 1.35 (0.99 to 1.66) | 0.81 (0.76 to 0.95) |
| 10 m, 0 deg | 0.59 (0.50 to 0.62) | 9.76 (6.88 to 11.80) | 14.06 (12.13 to 16.41) | 1.32 (0.91 to 1.92) |
| 10 m, 60 deg | 1.19 (1.13 to 1.22) | 3.50 (3.28 to 3.65) | 1.68 (1.51 to 2.28) | 1.42 (1.05 to 1.50) |

| Check | Result |
|---|---|
| Detection rate, all 840 views | 835 of 840. The misses are 5 views at 1.5 m and 75 degrees |
| P3P solutions on the first 3 corners, 840 views | 1: 65, 2: 528, 3: 28, 4: 219 |
| The 4th corner picks the true P3P solution | 840 of 840 |
| Flight through the plain course, 70 frames with the full gate | 69/70 detected (0.92 to 1.00). Corner 3.68 px, rotation 3.13 degrees, translation 1.48 % |
| Flight through the textured world | 70/70 detected. Corner 9.73 px (8.46 to 11.58), rotation 19.3 degrees (12.6 to 26.0) |
| Wall time | 9 s, 36 workers |

What the tables show:

- Far frontal views have the largest rotation error. Random corner noise of 0.5 px gives 14 degrees at 10 m. The translation stays within 2.2 %.
- Oblique views fix the rotation better: 1.68 degrees at 10 m and 60 degrees.
- The detector has a bias of 1 to 4 px at oblique views. The side faces of the 0.1 m thick gate join the contour.
- A bias that moves all 4 corners outward changes the scale, not the rotation. So the detector beats the oracle at near frontal views.
- In the textured world, red patches of the floor join the gate blob. The colour rule fails without a shape check.

## 11. Part 6: the gate-corner network

### 11.1 Theory

| Idea | Here |
|---|---|
| Heatmap regression | The network makes one 48 x 64 heatmap for each corner, at 1/4 of the input resolution [S11] |
| Soft-argmax | A softmax turns each heatmap into weights. The expected cell position is the corner. The loss reaches the pixel directly [S12] |
| Pretraining | The ResNet-18 trunk starts from ImageNet weights (`pre`) or from random weights (`scratch`) [S10] |
| Underfitting | Train and validation errors stay high together. More capacity or more steps help |
| Overfitting | The train error falls; the validation error stops falling or rises. More data or regularization help |
| Regularization | Augmentation (random similarity, colour, noise) and weight decay. The best-validation weights act as early stopping |
| AdamW | Adam with decoupled weight decay [S13] |
| Warmup and cosine | A linear ramp over the first 5 % of steps, then a cosine decay to 0 [S14] [S15] |
| Linear scaling rule | For SGD, scale the learning rate with the batch size [S15] |
| Domain randomization | Random colours, lights, textures and clutter make the real scene one more variation [S16] |

The network has 3 parts. ResNet-18 up to `layer4` gives features at stride 32.
3 transposed convolutions (stride 2, 128 channels) bring them to stride 4. A 1 x 1 convolution makes 4 heatmaps.
The soft-argmax has a learned temperature. Cell `(j, i)` maps to pixel `(4 j + 1.5, 4 i + 1.5)`.
The loss is the L1 pixel distance of each corner divided by 4, for corners inside the image.

### 11.2 Data

`keypoint_data.py` renders 256 x 192 images through camera `front` (`f = 96` px).
The target is one gate. The camera distance is 1.2 to 7 m (log-uniform). The view angle is up to 60 degrees; the roll is up to 30 degrees.

| Randomized item | Range |
|---|---|
| Gate colour | Hue 0 to 360 degrees without 150 to 210 degrees (cyan), saturation 0.6 to 1, value 0.5 to 1 |
| Other gates | Each one: 2.5 to 8 m behind the target (probability 0.5), or out of view |
| Lights | Scale 0.45 to 1.0, tint within 10 %, random direction of the second light |
| Floor | Menagerie checker, one of 4 noise textures, or plain; random colour |
| Clutter | Up to 16 boxes, spheres, cylinders, capsules and ellipsoids, never on the line from the camera to the gate |
| Sky | The background provider: a gradient with noise, polygons and lines by default |
| Sensor | Gaussian blur (sigma 0.3 to 1, half of the images), gamma 0.8 to 1.25, noise sigma 0 to 5 |

| Split | Images | What changes against `train` |
|---|---|---|
| `train` | 16000 or 64000 | (the runs use the first 250, 1000, 4000, 16000 or 64000). The first 16000 samples of both files have the same labels |
| `train_near` | 16000 | New seed. Each other gate: 0.3 to 3 m behind the target (probability 0.4). Else 2.5 to 8 m behind (0.3), or out of view (0.3). A near gate stays 0.2 m deeper than the target or more |
| `val` | 1000 | New seed. Selects the best-validation weights |
| `test_iid` | 2000 | New seed |
| `shift_colour` | 1000 | Gate hue only in the held-out band 150 to 210 degrees |
| `shift_light` | 1000 | Light scale 0.12 to 0.3 and a strong orange or blue tint |
| `course` | 1000 | The plain course: no randomization, red, green and blue gates, 1.2 to 4 m |

Figure: [`results/figures/data_splits.jpg`](results/figures/data_splits.jpg).
Job 26187205 rendered the first 22000 images in 283 s with one worker (section 14).
Job 26188121 rendered the 64000-image `train` split in 439 s with 128 workers. Job 26188284 rendered `train_near` in 118 s with 64 workers.

### 11.3 Sweep design

The default run: AdamW, learning rate 1e-3, weight decay 0.05, warmup and cosine, batch 64, full augmentation, 6000 steps.
The table gives the changes from the default.
Each run keeps the weights with the lowest validation error (one evaluation each 200 steps).
Job 26187205 ran the main set (64 runs, seeds 0 to 2; seeds 0 and 1 for `batch`).
Job 26188121 ran the follow-up set (26 runs). It added the size group at 64000 images, and seeds 3 and 4 for the other sizes.
Job 26188284 ran the near set (45 runs): the `near` group and the missing seeds of the other groups. So each configuration has seeds 0 to 4.

| Group | Runs | What changes | Question |
|---|---|---|---|
| `size` | 2 inits x 5 sizes x 5 seeds | `pre` or `scratch`; 250, 1000, 4000, 16000 or 64000 images | Does ImageNet pretraining help, and when? |
| `reg` | 3 settings x 2 sizes x 5 seeds | `none`: no augmentation, no weight decay. `wd`: weight decay 0.05 only. `aug`: augmentation only. 250 and 1000 images | What stops overfitting on small data? |
| `hue` | 5 seeds | `full_hue`: the augmentation also rotates the hue. 16000 images | Does colour augmentation close the colour shift? |
| `opt` | 3 settings x 5 seeds | AdamW constant 1e-3; SGD (Nesterov momentum 0.9, weight decay 1e-4) constant 0.02; SGD warmup and cosine 0.02. 4000 images | Optimizer and schedule |
| `batch` | 5 settings x 5 seeds | SGD, 96 epochs of 4000 images. Batch 32, 128 or 512. `scaled`: learning rate 0.04 x batch / 128. `fixed`: 0.04 | Linear scaling rule |
| `near` | 2 inits x 5 seeds | `train_near` in place of `train`, 16000 images | Do near distractors in training fix the plain course? |

The `opt` group reuses `size_n4000_pre` (AdamW, warmup and cosine) as a reference row.
The `batch` group reuses `opt_sgd_warmup_cosine`: SGD at batch 64 and learning rate 0.02 = 0.04 x 64 / 128.
The tables give the mean over seeds and a 95 % t interval (5 seeds, t = 2.78). The interval covers the seed only: the data and the test images stay fixed.
Figures: [`results/figures/learning_curves.png`](results/figures/learning_curves.png), [`results/figures/size_sweep.png`](results/figures/size_sweep.png), [`results/figures/optimizer.png`](results/figures/optimizer.png).

### 11.4 Results

Source: [`results/keypoints.json`](results/keypoints.json). Each cell gives the mean over the seeds and the 95 % t interval.
The corner error is the mean distance of the 4 corners in pixels (256 x 192 image). It uses the best-validation weights.
Each group has 5 seeds (0 to 4).

#### Data size and pretraining

| Run | test_iid | shift_colour | shift_light | course | Pose success, test_iid |
|---|---|---|---|---|---|
| `size_n250_pre` | 2.34 (2.32 to 2.35) | 3.04 (2.98 to 3.09) | 4.40 (4.24 to 4.56) | 6.89 (6.56 to 7.22) | 0.46 (0.45 to 0.46) |
| `size_n250_scratch` | 2.98 (2.86 to 3.10) | 4.06 (3.97 to 4.15) | 5.92 (5.69 to 6.14) | 6.51 (5.92 to 7.11) | 0.35 (0.35 to 0.36) |
| `size_n1000_pre` | 1.26 (1.25 to 1.26) | 1.51 (1.48 to 1.54) | 2.52 (2.47 to 2.57) | 6.25 (5.96 to 6.54) | 0.71 (0.71 to 0.71) |
| `size_n1000_scratch` | 1.49 (1.48 to 1.51) | 2.03 (1.99 to 2.07) | 3.23 (3.07 to 3.39) | 3.19 (2.51 to 3.86) | 0.64 (0.63 to 0.64) |
| `size_n4000_pre` | 0.78 (0.77 to 0.79) | 0.92 (0.91 to 0.93) | 1.57 (1.50 to 1.64) | 3.04 (2.81 to 3.27) | 0.83 (0.82 to 0.83) |
| `size_n4000_scratch` | 0.97 (0.96 to 0.97) | 1.25 (1.23 to 1.27) | 2.02 (1.95 to 2.08) | 1.54 (1.28 to 1.80) | 0.75 (0.74 to 0.75) |
| `size_n16000_pre` | 0.64 (0.63 to 0.64) | 0.75 (0.74 to 0.77) | 1.17 (1.14 to 1.20) | 2.44 (2.17 to 2.71) | 0.86 (0.86 to 0.86) |
| `size_n16000_scratch` | 0.83 (0.82 to 0.84) | 1.05 (1.03 to 1.07) | 1.56 (1.51 to 1.61) | 1.16 (1.01 to 1.31) | 0.78 (0.78 to 0.79) |
| `size_n64000_pre` | 0.61 (0.61 to 0.62) | 0.72 (0.71 to 0.74) | 1.13 (1.10 to 1.16) | 2.27 (2.05 to 2.49) | 0.86 (0.85 to 0.87) |
| `size_n64000_scratch` | 0.80 (0.79 to 0.82) | 0.99 (0.97 to 1.00) | 1.54 (1.51 to 1.57) | 1.09 (0.84 to 1.34) | 0.79 (0.78 to 0.80) |

What the table shows:

- ImageNet pretraining lowers the error on the 3 randomized test splits at each size. The gain is largest with 250 images: 2.34 px against 2.98 px.
- Scratch with 64000 images (0.80 px) does not beat pretraining with 4000 images (0.78 px).
- 4 times more data, 16000 to 64000 images, gives 0.64 to 0.61 px. All runs use 6000 steps of 64 images. So a 64000-image run sees each image 6 times, a 16000-image run 24 times.
- The pose success stays at 0.86 with a corner error of 0.64 px. Far frontal gates limit the rotation, as in part 5 (section 10.3).
- Dark light (`shift_light`) doubles the error: 1.17 px against 0.64 px.
- On the plain course, pretraining is worse from 1000 images on: 2.44 px against 1.16 px at 16000 images. Section 11.5 shows what goes wrong and tests a fix.

Figure: [`results/figures/size_sweep.png`](results/figures/size_sweep.png).

#### Regularization on small data (pretrained)

| Run | Best validation error | Final train error | Final gap (validation - train) | Rise of the validation error after its minimum | Best step | test_iid |
|---|---|---|---|---|---|---|
| `reg_n250_none` | 5.18 (5.09 to 5.27) | 0.04 (0.04 to 0.04) | 5.17 (5.10 to 5.25) | 0.03 (0.01 to 0.05) | 5480 (5103 to 5857) | 5.10 (5.00 to 5.20) |
| `reg_n250_wd` | 5.23 (5.14 to 5.31) | 0.04 (0.04 to 0.04) | 5.22 (5.15 to 5.29) | 0.04 (0.00 to 0.07) | 5400 (5007 to 5793) | 5.12 (5.04 to 5.21) |
| `reg_n250_aug` | 2.42 (2.39 to 2.44) | 0.25 (0.24 to 0.25) | 2.18 (2.15 to 2.20) | 0.01 (0.00 to 0.01) | 5720 (5584 to 5856) | 2.35 (2.32 to 2.38) |
| `reg_n1000_none` | 2.40 (2.38 to 2.42) | 0.05 (0.04 to 0.05) | 2.36 (2.34 to 2.38) | 0.00 (0.00 to 0.01) | 5680 (5303 to 6057) | 2.41 (2.39 to 2.42) |
| `reg_n1000_wd` | 2.42 (2.38 to 2.45) | 0.05 (0.04 to 0.05) | 2.37 (2.34 to 2.41) | 0.01 (0.00 to 0.01) | 5600 (5207 to 5993) | 2.40 (2.38 to 2.42) |
| `reg_n1000_aug` | 1.24 (1.22 to 1.26) | 0.31 (0.30 to 0.31) | 0.94 (0.91 to 0.96) | 0.00 (0.00 to 0.00) | 5840 (5632 to 6048) | 1.27 (1.26 to 1.28) |

What the table shows:

- Without augmentation, the network fits the 250 train images to 0.04 px. The validation error stays at 5.18 px. This is overfitting.
- Weight decay 0.05 alone has no effect: 5.23 px. Augmentation alone halves the error: 2.42 px.
- The validation error does not rise again. It stays on a plateau, and the best step comes late (5400 to 5840 of 6000). The rise after the minimum is at most 0.04 px. So early stopping gains almost nothing here.

Figure: [`results/figures/learning_curves.png`](results/figures/learning_curves.png).

#### Hue augmentation and the colour shift (pretrained, 16000 images)

| Run | test_iid | shift_colour | shift_light | course |
|---|---|---|---|---|
| `size_n16000_pre` | 0.64 (0.63 to 0.64) | 0.75 (0.74 to 0.77) | 1.17 (1.14 to 1.20) | 2.44 (2.17 to 2.71) |
| `hue_n16000_fullhue` | 0.66 (0.64 to 0.67) | 0.68 (0.68 to 0.69) | 1.06 (1.01 to 1.11) | 2.09 (1.81 to 2.38) |

- With `full_hue`, the error on the held-out hues falls from 0.75 to 0.68 px. That is the level of `test_iid`: the colour gap closes.
- It also helps in dark light: 1.06 px against 1.17 px.

#### Optimizer and schedule (pretrained, 4000 images, batch 64)

| Run | Best validation error | Final validation error | test_iid | Best step |
|---|---|---|---|---|
| AdamW 1e-3, warmup and cosine (`size_n4000_pre`) | 0.72 (0.70 to 0.73) | 0.72 (0.71 to 0.73) | 0.78 (0.77 to 0.79) | 5840 (5729 to 5951) |
| AdamW 1e-3, constant | 0.93 (0.89 to 0.97) | 1.09 (0.82 to 1.37) | 0.99 (0.96 to 1.03) | 5320 (4943 to 5697) |
| SGD 0.02, warmup and cosine | 0.87 (0.85 to 0.90) | 0.87 (0.85 to 0.90) | 0.91 (0.90 to 0.93) | 5840 (5632 to 6048) |
| SGD 0.02, constant | 0.91 (0.90 to 0.93) | 0.93 (0.91 to 0.94) | 0.97 (0.96 to 0.99) | 5920 (5784 to 6056) |

- The schedule matters more than the optimizer. AdamW with warmup and cosine gives 0.78 px; AdamW at a constant rate gives 0.99 px.
- At a constant rate, the final validation error of AdamW changes from seed to seed: 0.92 to 1.47 px. The cosine decay removes this noise. The best-validation weights hide it.
- SGD with Nesterov momentum gives 0.91 px with the schedule and 0.97 px without it.

Figure: [`results/figures/optimizer.png`](results/figures/optimizer.png).

#### Batch size and the linear scaling rule (SGD, 96 epochs of 4000 images)

| Batch | Learning rate | Rule | Steps | Best validation error | Final train error | test_iid |
|---|---|---|---|---|---|---|
| 32 | 0.01 | scaled | 12000 | 0.87 (0.84 to 0.89) | 0.51 (0.51 to 0.51) | 0.90 (0.89 to 0.92) |
| 32 | 0.04 | fixed | 12000 | 0.71 (0.69 to 0.74) | 0.42 (0.41 to 0.43) | 0.76 (0.74 to 0.77) |
| 64 | 0.02 | scaled | 6000 | 0.87 (0.85 to 0.90) | 0.51 (0.51 to 0.52) | 0.91 (0.90 to 0.93) |
| 128 | 0.04 | reference | 3000 | 0.89 (0.88 to 0.89) | 0.53 (0.52 to 0.54) | 0.92 (0.90 to 0.94) |
| 512 | 0.16 | scaled | 750 | 1.31 (1.00 to 1.62) | 0.89 (0.65 to 1.12) | 1.30 (1.02 to 1.58) |
| 512 | 0.04 | fixed | 750 | 1.28 (1.25 to 1.31) | 0.87 (0.85 to 0.90) | 1.28 (1.25 to 1.31) |

- With the scaled rate, batch 32, 64 and 128 give the same error: 0.90, 0.91 and 0.92 px. The linear scaling rule predicts this [S15].
- The rule fails at batch 512: 1.30 px. With a fixed number of epochs, batch 512 gets 750 steps, 8 for each epoch. Its train error stays at 0.89 px: it underfits. Goyal et al. report no loss of accuracy up to batch 8192, with 1.28 million ImageNet images [S15].
- Batch 512 at rate 0.16 is unstable. 2 seeds reach 1.04 to 1.06 px, 3 seeds 1.33 to 1.56 px.
- The rule keeps the error constant. It does not find the best rate. At batch 32, the unscaled rate 0.04 gives 0.76 px, the best of the group.


#### Network against the classical colour detector

Source: [`results/classical_baseline.json`](results/classical_baseline.json). The detector of part 5 gets the true hue of the target gate. The network does not get it.
The corner error of the detector counts the detected images only. Its pose success counts all images.

| Split | Detector: found | Detector: corner error, mean (median) | Detector: pose success | `size_n16000_pre`: corner error, pose success | `near_n16000_pre`: corner error, pose success |
|---|---|---|---|---|---|
| `test_iid` | 1917/2000 | 30.7 (1.86) | 0.50 (0.48 to 0.52) | 0.64, 0.86 | 0.69, 0.84 |
| `shift_colour` | 966/1000 | 32.3 (3.12) | 0.41 (0.38 to 0.44) | 0.75, 0.80 | 0.80, 0.79 |
| `shift_light` | 525/1000 | 90.2 (90.98) | 0.005 (0.002 to 0.012) | 1.17, 0.75 | 1.24, 0.73 |
| `course` | 1000/1000 | 1.04 (0.83) | 0.986 (0.977 to 0.992) | 2.44, 0.75 | 0.72, 0.93 |

- In the randomized splits the detector often fails: mean corner error 30.7 px, median 1.86 px. In part 5, other objects of the gate colour joined the blob (section 10.3).
- In dark light the detector finds 525 of 1000 gates. Its pose success is 0.005; the network keeps 0.75.
- On the plain course the detector is the best method: pose success 0.986. It knows the hue, and the course has no clutter.

### 11.5 The course failure and its fix

Source: [`results/course_analysis.json`](results/course_analysis.json), seed 0 of each network, 1000 `course` images.
The course gates have fixed colours, so the colour detector of part 5 finds the other gates in each image.
A failure is an image with a mean corner error above 10 px. Rates have Wilson 95 % intervals.

| Network (seed 0) | Mean error | Failures | Another gate visible in a failure | Its size against the target, median | A predicted corner within 5 px of another gate | Another gate visible in a success, its size |
|---|---|---|---|---|---|---|
| `size_n16000_pre_s0` | 2.24 px | 61 | 61/61 (0.94 to 1.00) | 0.98 | 7/61 | 793/939, 0.55 |
| `size_n16000_scratch_s0` | 0.98 px | 7 | 6/7 (0.49 to 0.97) | 0.93 | 0/7 | 848/993, 0.58 |
| `hue_n16000_fullhue_s0` | 1.93 px | 45 | 45/45 (0.92 to 1.00) | 0.94 | 7/45 | 809/955, 0.56 |
| `size_n64000_pre_s0` | 2.56 px | 78 | 78/78 (0.95 to 1.00) | 0.94 | 19/78 | 776/922, 0.55 |
| `size_n64000_scratch_s0` | 1.02 px | 5 | 5/5 (0.57 to 1.00) | 1.23 | 1/5 | 849/995, 0.58 |
| `near_n16000_pre_s0` | 0.74 px | 2 | 1/2 (0.09 to 0.91) | 2.03 | 0/2 | 853/998, 0.58 |
| `near_n16000_scratch_s0` | 0.73 px | 2 | 1/2 (0.09 to 0.91) | 2.03 | 0/2 | 853/998, 0.58 |

The softmax heatmap of each failing corner (`size_n16000_pre_s0`, 113 corners with an error above 10 px):

| Check | Result |
|---|---|
| Heatmap mass within 8 px of the true corner, median | 0.23 |
| Heatmap mass within 8 px of a corner of the other gate, median | 0.26 |
| Corners with at least 0.2 of the mass at both places | 18 of 113 |

What the analysis shows:

- Each failure of the pretrained network has a second gate in view: 61 of 61. Its median size is 0.98 of the target. In the successes, the other gate is smaller: 0.55.
- The heatmap puts mass on both gates. The soft-argmax returns the mean of the heatmap, so the corner lands between the gates. Only 7 of 61 failures put a corner on the other gate.
- The randomized data put other gates 2.5 to 8 m behind the target, where they look smaller. `train_near` tests this cause.
- The scratch network has the same failure, but less often: 7 failures against 61. More data (64000 images) does not remove it: 78 failures.

The fix changes the data, not the network. `train_near` also puts other gates 0.3 to 3 m behind the target (section 11.2). All 5 seeds:

| Run | test_iid | shift_colour | shift_light | course | Pose success, course |
|---|---|---|---|---|---|
| `size_n16000_pre` | 0.64 (0.63 to 0.64) | 0.75 (0.74 to 0.77) | 1.17 (1.14 to 1.20) | 2.44 (2.17 to 2.71) | 0.75 (0.72 to 0.79) |
| `near_n16000_pre` | 0.69 (0.68 to 0.69) | 0.80 (0.79 to 0.82) | 1.24 (1.20 to 1.28) | 0.72 (0.69 to 0.75) | 0.93 (0.91 to 0.94) |
| `size_n16000_scratch` | 0.83 (0.82 to 0.84) | 1.05 (1.03 to 1.07) | 1.56 (1.51 to 1.61) | 1.16 (1.01 to 1.31) | 0.84 (0.82 to 0.87) |
| `near_n16000_scratch` | 0.88 (0.87 to 0.90) | 1.10 (1.07 to 1.12) | 1.67 (1.61 to 1.73) | 0.72 (0.71 to 0.74) | 0.94 (0.93 to 0.95) |

- The course error falls from 2.44 to 0.72 px with pretraining, and from 1.16 to 0.72 px from scratch. The pose success on the course rises from 0.75 to 0.93.
- The cost: 0.05 px on `test_iid`, which has no near distractors.
- With near distractors, the gap between pretraining and scratch on the course is gone: 0.72 against 0.72 px.
- The colour detector with the known gate hue still has the best course pose success: 0.986 (section 11.4).

Figures: [`results/figures/course_failures.jpg`](results/figures/course_failures.jpg) (`size_n16000_pre_s0`) and [`results/figures/course_failures_near.jpg`](results/figures/course_failures_near.jpg) (`near_n16000_pre_s0`). Green circles: true corners. Magenta crosses: predictions.


### 11.6 Compute: throughput, memory and wall time

Each job wrote `nvidia-smi` samples every 30 s to `gpu_util.csv` in its run folder. Throughput is all training images of a job divided by the time of its train stage.

| Job | GPUs | Work | Processes per GPU | Wall time | Train stage | Mean GPU use in the train stage | GPU memory in the train stage: mean, peak | Training images/s |
|---|---|---|---|---|---|---|---|---|
| 26187205 | 1 x A100 PCIe 40 GB | Data with 1 worker, parts 1 to 5, main set (64 runs) | 3, no MPS | 9107 s | 8765 s | 95.9 % (whole job) | 19.0 GiB, 27.4 GiB of 40 GiB | 2804 |
| 26188121 | 4 x H200 NVL | 64000 images, bench, follow-up set (26 runs), export | 3, MPS | 1149 s | 389 s | 85.5, 84.1, 71.5, 71.5 % | 11.1 GiB, 17.6 GiB of 140 GiB | 25666 (6417 per GPU) |
| 26188284 | 2 x H100 NVL | `train_near`, near set (45 runs) | 3, MPS | 1351 s | 1198 s | 96.4, 94.1 % | 17.3 GiB, 23.9 GiB | 14424 (7212 per GPU) |

Job 26188121 measured the throughput of 1 to 10 training processes per GPU, without and with CUDA MPS.
Each process ran 300 steps of batch 64 on the 16000-image split. Source: [`results/bench.json`](results/bench.json).

| Processes per GPU | CUDA MPS | Images/s per GPU (min to max over 4 GPUs) | Peak memory per GPU | Share of 140 GiB |
|---|---|---|---|---|
| 1 | off | 2449 (2444 to 2451) | 6.8 GiB | 5 % |
| 3 | off | 4292 (4123 to 4762) | 16.6 GiB | 12 % |
| 6 | off | 4404 (4194 to 4919) | 36.0 GiB | 26 % |
| 10 | off | 4337 (4200 to 4396) | 57.0 GiB | 41 % |
| 3 | on | 6597 (6374 to 6825) | 19.1 GiB | 14 % |
| 6 | on | 6521 (6223 to 7332) | 33.9 GiB | 24 % |
| 10 | on | 6119 (5879 to 6346) | 48.9 GiB | 35 % |

What the bench shows:

- Without MPS, the processes of one GPU take turns. 3 processes give 4292 images/s; 10 processes give no more.
- MPS lets the kernels of 3 processes run at the same time: 6597 images/s, 2.7 times 1 process.
- More processes fill more memory but lower the throughput. 10 processes with MPS use 35 % of the memory and give 6119 images/s.
- The batch size is a variable of this study (section 11.4). So the jobs kept batch 64 and ran 3 processes per GPU with MPS.
- The main set ran before the bench, on one A100 without MPS. It needed 8765 s for 64 runs. The H100 job trained 45 runs in 1198 s.

## 12. Part 7: ONNX export

### 12.1 What the export does

`export_onnx.py` loads a checkpoint and writes 3 files into one folder:

1. `gate_keypoints_b1.onnx`: batch 1, opset 17. A fixed shape suits TensorRT engines on an edge device.
2. `gate_keypoints_dyn.onnx`: the batch axis is dynamic.
3. `gate_keypoints.json`: the contract of section 15.2 and the terms of the weights. It also holds the parity, the latency and the accuracy of the file itself.

The export uses the TorchScript path of `torch.onnx.export` (`dynamo=False`). `onnx.checker` checks each file.
The parity check runs the same 64 `test_iid` images through PyTorch and ONNX Runtime on the CPU.
The accuracy check runs the whole `test_iid` and `course` splits through the ONNX file.

### 12.2 Which network to export

The `near` runs of section 11.5 fix the course failure at a small cost in distribution.
So the lesson exports the `near` network with the lowest validation error, once with ImageNet pretraining and once from scratch.
The scratch network has no ImageNet terms (section 17).

| Export folder in `$IMV_DATA/drone_mujoco/perception/` | Checkpoint | Terms of the weights |
|---|---|---|
| `onnx_near_pre` | `near_n16000_pre_s2` (job 26188284) | ImageNet: non-commercial research and education only |
| `onnx_near_scratch` | `near_n16000_scratch_s3` (job 26188284) | Rendered data only |

### 12.3 Results

Source: [`results/onnx_onnx_near_pre.json`](results/onnx_onnx_near_pre.json) and [`results/onnx_onnx_near_scratch.json`](results/onnx_onnx_near_scratch.json).

| Check | `onnx_near_pre` | `onnx_near_scratch` |
|---|---|---|
| Max corner difference to PyTorch, batch 1, 7, 32, 64 | 4.6e-05 px | 6.1e-05 px |
| Max score difference to PyTorch | 7.5e-07 | 1.5e-06 |
| ONNX file on `test_iid`: corner error, pose success | 0.68 px, 0.854 (0.838 to 0.869) | 0.87 px, 0.766 (0.747 to 0.784) |
| ONNX file on `course`: corner error, pose success | 0.72 px, 0.928 (0.910 to 0.942) | 0.70 px, 0.937 (0.920 to 0.950) |
| CPU latency, batch 1, 1 thread: median (90th percentile) | 106 ms (120 ms) | 101 ms (104 ms) |
| CPU latency, batch 1, 4 threads: median (90th percentile) | 30 ms (41 ms) | 29 ms (31 ms) |
| File size | 51.0 MB each file | 51.0 MB each file |

The latency comes from one Intel Xeon Silver 4114 CPU at 2.20 GHz. The script used ONNX Runtime 1.32.0 on the CPU, 10 warm-up calls and 100 timed calls.
It is a reference point for this CPU only. The edge stage measures its own device.
The ONNX files give the corner errors of their training runs within 0.004 px, and the pose success within 0.004.
The training runs evaluate in bfloat16 on the GPU; the ONNX files run in float32 on the CPU.
`export_onnx.py` writes the ONNX files to `$IMV_DATA`. [`results/`](results/) holds their JSON contracts.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`drone-gate-keypoint-nets`](https://huggingface.co/anatolicvs/drone-gate-keypoint-nets/tree/624c58ce0e7de735052ae4c2dc2642892ca21a41) | Keypoint networks trained from random weights | 1.5 GB |
| [`drone-gate-keypoints-mujoco`](https://huggingface.co/datasets/anatolicvs/drone-gate-keypoints-mujoco/tree/4f3ef28d63ec018abd1642a133024c934029b93b) | Training, validation and test images with exact corners and poses | 26.9 GB |

Each link points to one fixed commit. Download it, then check the SHA-256 of each file:

```bash
hf download anatolicvs/drone-gate-keypoint-nets --revision 624c58ce0e7de735052ae4c2dc2642892ca21a41 \
  --local-dir drone_gate_keypoint_nets
pixi run --frozen -e publish python tools/hf_backup.py verify drone_gate_keypoint_nets
hf download anatolicvs/drone-gate-keypoints-mujoco --repo-type dataset --revision 4f3ef28d63ec018abd1642a133024c934029b93b \
  --include "test_iid_2000*" --include backup.json --local-dir drone_gate_keypoints_mujoco
pixi run --frozen -e publish python tools/hf_backup.py verify drone_gate_keypoints_mujoco --partial
```

The check prints the number of files and `0 problems`. The `--include` option gets one part only. Without it, drop `--partial`.

## 13. Interview questions, answered by the runs

Each answer names the section with the measurement.

| Question | Answer | Section |
|---|---|---|
| What is in `K`, and how do you get it from a MuJoCo camera? | `fx = fy = (H / 2) / tan(fovy / 2)`, `cx = (W - 1) / 2`, `cy = (H - 1) / 2`. fovy is vertical. Read as horizontal, the error is 74.6 px at 1280 x 960 | 6 |
| Why does a 0.5 px offset matter? | The pixel-edge convention gives 0.717 px error against 0.116 px. The offset is systematic, so averaging does not remove it | 6 |
| Does a low reprojection RMS prove a good calibration? | No. 30 fronto-parallel views: RMS 0.077 px, focal error 154 %. Check held-out views and the coverage of the image | 7 |
| Why tilt the board? | A tilted plane gives constraints on `f` that a parallel plane cannot give. Zhang needs views with different orientations [S3] | 7 |
| Why can the image corners be wrong after a good calibration? | No board corner was beyond 300 px. The model error there stays at about 2 px with 2 to 80 views; the centre reaches 0.25 px | 7 |
| How do you find a quaternion order bug? | Compare with a second source. scipy fed `(w, x, y, z)` gives a valid rotation with a mean error of 141.8 degrees | 8 |
| What is the rank of `E`, and why? | 2. `E = [t]x R`, and `[t]x` has rank 2. The two non-zero singular values are equal. Measured: `s3/s1` = 9.1e-16 | 9 |
| How many degrees of freedom have `H`, `F` and `E`? | 8, 7 and 5. Minimum points: 4, 7 and 5 | 9 |
| Can monocular two-view geometry give the translation length? | No. `recoverPose` returns a unit vector. `t` and `3.7 t` reproject equally well (test) | 9, 16 |
| Why does the course scene break feature matching? | The checker floor repeats. SIFT precision falls to 0.05 at 0.79 m; 0 of 24 pairs succeed | 9 |
| Why does a pure rotation give no translation? | All points satisfy `x2 = K R K^-1 x1`. The epipolar constraint holds for any `t` direction | 9 |
| Why can `F` fail on a planar gate face? | Plane points fit a homography and leave `F` one free direction: 3.17 px against 0.43 px for general points | 9 |
| How many points does PnP need? | 3 points give up to 4 poses (2 or more in 775 of 840 views). The 4th point picks the true one (840 of 840). 4 coplanar points with IPPE give 2 candidates | 10 |
| Why is a far frontal gate hard? | Little perspective. The two IPPE poses come close; 0.5 px noise gives 14 degrees of rotation error at 10 m | 10 |
| Why does a soft-argmax head fail between two similar objects? | It returns the mean of the heatmap. A heatmap with 2 peaks gives a point between them, on neither object (section 11.5) | 11.5 |
| Pretrained or from scratch? | Pretrained, on the training distribution, at each data size: 0.64 against 0.83 px at 16000 images. On the plain course it was worse: 2.44 against 1.16 px | 11.4 |
| More data or better data? | 4 times more images gave 0.03 px. Near distractors in the same number of images cut the course error from 2.44 to 0.72 px | 11.4, 11.5 |
| How do you see overfitting? | Train error 0.04 px, validation error 5.18 px with 250 images and no augmentation. The validation error did not rise again; it stayed flat | 11.4 |
| Weight decay or augmentation? | Augmentation: 5.18 to 2.42 px. Weight decay 0.05 alone changed nothing | 11.4 |
| AdamW or SGD? | The schedule mattered more: AdamW 0.78 px with warmup and cosine, 0.99 px at a constant rate | 11.4 |
| Does the linear scaling rule hold? | From batch 32 to 128, yes: 0.90 to 0.92 px. At batch 512 with the same epochs, no: 750 steps underfit | 11.4 |
| How do you close a colour gap? | Hue augmentation: 0.75 to 0.68 px on held-out hues | 11.4 |
| How do you use a large GPU well? | Measure. Here 3 processes per GPU with CUDA MPS gave 2.7 times the throughput of 1 process. More processes used more memory and gave less | 11.6 |
| How do you check an ONNX export? | Compare PyTorch and ONNX Runtime on the same inputs, for each batch size. Then run the test split through the file itself | 12 |

## 14. Pitfalls and fixes

| Symptom | Diagnosis | Fix |
|---|---|---|
| `cv2.undistortPointsIter` does not exist in OpenCV 5.1.0 | The function is missing from the Python module | `camera.undistort_normalized`: Newton iterations with the analytic Jacobian. Round trip 1e-9 px (test) |
| Corner errors of 40 to 50 px after calibration | `findChessboardCornersSB` numbered the grid from another outer corner. A 9 x 6 board has a 180-degree symmetry | `calibration.order_like` takes the order that fits the known truth. A real calibration needs an asymmetric target such as ChArUco |
| One good view with a 19.4 px corner error | The detector locked onto a wrong grid position | One drop pass for views above 3 x the median per-view RMS (at least 0.5 px) |
| `cv2.findEssentialMat` raised an assertion in its polynomial solver | Near-duplicate points | The pair counts as a failure |
| MuJoCo camera `distortion="-0.3 0.09 0.001 -0.0007"` had no effect on the image | `mujoco.Renderer` drew a pinhole image. Detected corners: 0.13 to 0.22 px from the pinhole projection, 52 px from the distorted projection at the image edge | `cv2.remap` of a padded pinhole render. Numbers: `results/calibration.json`, key `mujoco_native_distortion` |
| Plain course: 0 of 24 pairs at 0.79 m | The Menagerie checker floor repeats. Matches jump between equal squares | The `textured` scene shows the method; the `course` scene shows the failure |
| Colour detector in the textured world: rotation error 19.3 degrees | Red floor patches join the red gate blob | Kept as a failure case. A shape check or the network of part 6 is the fix |
| Keypoint labels with gate distances below 1.2 m and view angles near 150 degrees | The labels used the camera extrinsics in place of the gate pose in the camera frame | `R_gc = R R_WG`, `t_gc = R p_WG + t`. PnP on the true corners now returns the label pose exactly |
| GPU training on a V100 | torch 2.15.0+cu132 has no kernels for compute capability 7.0 | The job asks for A100, L40S, H100 or H200 |
| Data and CPU stages of job 26187205 ran with 1 worker | `nproc` obeys `OMP_NUM_THREADS=1`, and the script set it first | The script now calls `env -u OMP_NUM_THREADS nproc`. Parts 1 to 5 of this file come from a 40-core node with 36 workers |
| Pretrained networks fail on the plain course: 2.44 px against 1.16 px from scratch | In each failure above 10 px, a second gate of almost the same size is visible. The heatmap puts mass on both gates. The randomized data had other gates only 2.5 to 8 m behind the target (section 11.5) | `train_near` adds other gates 0.3 to 3 m behind the target. Course error 0.72 px for both starts |
| The validation error did not rise in the regularization runs | The best step is 5400 to 5840 of 6000. The error stays on a plateau | The lesson shows the gap and the plateau. Early stopping gains at most 0.04 px |
| The linear scaling rule failed at batch 512 | 96 epochs of 4000 images are 750 steps at batch 512. The train error stays at 0.89 px. Rate 0.16 is unstable over seeds | Kept as a result (section 11.4) |
| A heatmap analysis of the course failures gave wrong numbers | `predict()` called `model.train()` at its end. The later heatmap pass used BatchNorm batch statistics | `predict()` now restores the mode of the model. This bug did not change the training runs: their loop is in train mode |
| The identity check of job 26188121 printed "first 16000 train images equal: False" | The labels are equal. 1934 of the first 2000 images differ in 0.05 % of their values, by at most 3 grey levels. The 64000-image split came from H200 EGL renders, the 16000-image split from A100 renders | The check now reports the labels and the pixel difference apart |
| More processes per GPU did not raise the throughput, so GPU memory stayed at 14 % | ResNet-18 at 256 x 192 and batch 64 fills the compute units with 3 processes and MPS (section 11.6) | 3 processes per GPU with MPS. A larger batch would change the study variable |
| The main set ran 2.5 h on one A100 without MPS | One GPU, and without MPS the processes take turns (section 11.6) | The later jobs used all GPUs of the node and MPS: 6417 and 7212 images/s per GPU against 2804 |

## 15. API/Interface

### 15.1 Training entry point

```python
from integrations.drone_mujoco.perception.train_keypoints import Config, train

result = train(Config(name="my_run", n_train=16000, steps=6000), background=my_provider)
```

| Argument | Meaning |
|---|---|
| `cfg` | A `Config`: data size, pretrained or scratch, optimizer, learning rate, schedule, augmentation, seed |
| `background` | A background provider, or `None` for `ProceduralBackground`. The data cache uses its `name` attribute |
| `data_dir` | Folder of the `.npz` splits. Default `$IMV_DATA/drone_mujoco/perception/data` |
| `out_dir` | Writes `runs/NAME.json` and `checkpoints/NAME.pt` (the weights with the lowest validation error) |

A background provider is a callable `provider(rng, h, w)` that returns a `uint8` image of shape `(h, w, 3)` or `None`.
The renderer pastes it into the pixels with segmentation id -1 (no geometry).
`keypoint_data.KeepSky` keeps the MuJoCo sky. A Gaussian-splatting renderer can be a provider.
The first call with a new provider name renders and caches all splits for that name.

### 15.2 ONNX contract

| Item | Value |
|---|---|
| Files | `gate_keypoints_b1.onnx` (batch 1), `gate_keypoints_dyn.onnx` (dynamic batch), `gate_keypoints.json` |
| Input `image` | `float32`, `[batch, 3, 192, 256]`, RGB, NCHW |
| Normalization | `x = (rgb / 255 - mean) / std`, mean `(0.485, 0.456, 0.406)`, std `(0.229, 0.224, 0.225)` |
| Output `corners` | `float32`, `[batch, 4, 2]`, pixel `(u, v)` in the 256 x 192 input, order TL, TR, BR, BL, pixel centres at integers |
| Output `score` | `float32`, `[batch, 4]`, peak of each softmax heatmap |
| 3D points for PnP | Gate frame, metres: `(0.05, -0.65, 0.7)`, `(0.05, 0.65, 0.7)`, `(0.05, 0.65, -0.7)`, `(0.05, -0.65, -0.7)` |
| Camera for the input | `K = [[96, 0, 127.5], [0, 96, 95.5], [0, 0, 1]]` (fovy 90 degrees at 256 x 192) |
| Other JSON keys | `files` (sha256 of each file), `training_config`, `parity_onnxruntime_cpu_vs_torch_cpu`, `latency_onnxruntime_cpu`, `accuracy_onnxruntime_cpu`, `weights_terms` |

## 16. Verification

| Check | Command (repository root) | Result |
|---|---|---|
| Tests (CPU) | `CUDA_VISIBLE_DEVICES= MUJOCO_GL=egl PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $IMV_DATA/drone_mujoco/perception/venv/bin/python -m pytest -q integrations/drone_mujoco/perception` | 30 passed in 36 s |

The tests check these facts:

| Test | Fact |
|---|---|
| `test_projection_matches_segmentation_subpixel` | Part 1 errors on 25 fresh views: OpenCV model below 0.25 px, pixel-edge model 0.55 to 0.9 px |
| `test_distortion_round_trip_and_opencv` | Own distortion equals `cv2.projectPoints`; Newton undistortion round trip below 1e-9 px |
| `test_board_render_detects_corners_subpixel` | A rendered, distorted board gives a median corner error below 0.4 px |
| `test_quaternion_orders`, `test_chain_matches_mujoco_cam_xpos_xmat` | wxyz against `mju_quat2Mat` and scipy; the frame chain against MuJoCo |
| `test_essential_matrix_has_rank_two_with_equal_singular_values` | Linear 8-point `E` on exact points: `s3/s1 < 1e-8`, `s1 = s2`; `[t]x R` has singular values `(|t|, |t|, 0)` |
| `test_homography_from_four_points_is_exact_for_a_plane` | 4 points fix `H`; 36 other plane points transfer within 0.01 px |
| `test_monocular_scale_is_free` | Triangulation with `t` and `3.7 t` reprojects both images equally well |
| `test_pnp_four_coplanar_corners_exact_and_p3p_ambiguous` | IPPE on 4 exact corners returns the pose; P3P returns more than 1 pose |
| `test_augmentation_moves_keypoints_with_the_image` | The affine augmentation moves a bright dot and its label together within 0.1 px |
| `test_soft_argmax_pixel_mapping` | Heatmap cell `(j, i)` maps to pixel `(4 j + 1.5, 4 i + 1.5)` |
| `test_onnx_export_parity` | ONNX Runtime matches torch within 0.01 px |
| `test_background_provider_replaces_the_sky` | A provider image fills exactly the pixels without geometry |
| `test_near_distractors_keep_the_target_the_nearest_gate` | In 40 `train_near` samples, each visible other gate is 0.2 m deeper than the target or more |
| `test_results_*` | Quoted numbers in `results/`. Pretraining helps in distribution and hurts the course. `train_near` fixes the course. Augmentation beats weight decay. ONNX matches PyTorch |

## 17. Licenses

| Item | License or terms | Use here |
|---|---|---|
| This folder | Apache-2.0 (repository license) | Original code |
| MuJoCo Menagerie `skydio_x2` | Apache-2.0 (`third_party/mujoco_menagerie/skydio_x2/LICENSE`, commit `526cc49`) | Loaded through `scene/course.py`; no file copied |
| MuJoCo 4.1.0, OpenCV 5.1.0, torch, torchvision, onnx, onnxruntime | Apache-2.0, Apache-2.0, BSD-3-Clause, BSD-3-Clause, Apache-2.0, MIT | Installed packages, not copied |
| torchvision ResNet-18 ImageNet weights | torchvision: the models "may have their own licenses or terms and conditions derived from the dataset" [S17] | Fine-tuned in the `pre` runs. Not redistributed |
| ImageNet (ILSVRC 2012) | Terms of access: "Researcher shall use the Database only for non-commercial research and educational purposes" [S18] | The weights come from this data. Treat the fine-tuned checkpoints of the `pre` runs and `onnx_near_pre` as non-commercial. The `scratch` runs and `onnx_near_scratch` do not use them |

The checkpoints and ONNX files stay in `$IMV_DATA`. This folder holds no weights.

## 18. Sources

| Id | Source |
|---|---|
| S1 | MuJoCo 4.1.0 XML reference, `camera`: "The camera is looking along the -Z axis of its frame. The +X axis points to the right, and the +Y axis points up"; `fovy`: "Vertical field-of-view"; `distortion` and `principalpixel`. https://mujoco.readthedocs.io/en/4.1.0/XMLreference.html#body-camera |
| S2 | OpenCV 5.1.0 docstrings, `opencv-python-headless` 5.1.0.95. `help(cv2.findEssentialMat)`: five-point solver, RANSAC. `help(cv2.recoverPose)`: `t` has unit length. `help(cv2.solveP3P)`: "up to 4 solutions". `help(cv2.solvePnPGeneric)`: IPPE "Returns 2 solutions". `help(cv2.decomposeHomographyMat)`: "up to four" solutions |
| S3 | Z. Zhang, "A flexible new technique for camera calibration", IEEE TPAMI 22(11):1330-1334, 2000. doi:10.1109/34.888718 |
| S4 | R. Hartley, A. Zisserman, *Multiple View Geometry in Computer Vision*, 2nd ed., 2004. Chapter 4: homography. Chapter 9: F and E |
| S5 | D. Nister, "An efficient solution to the five-point relative pose problem", IEEE TPAMI 26(6):756-770, 2004 |
| S6 | D. Lowe, "Distinctive image features from scale-invariant keypoints", IJCV 60(2):91-110, 2004 |
| S7 | E. Rublee et al., "ORB: an efficient alternative to SIFT or SURF", ICCV 2011 |
| S8 | T. Collins, A. Bartoli, "Infinitesimal plane-based pose estimation", IJCV 109(3):252-286, 2014 |
| S9 | X.-S. Gao et al., "Complete solution classification for the perspective-three-point problem", IEEE TPAMI 25(8):930-943, 2003 |
| S10 | K. He et al., "Deep residual learning for image recognition", CVPR 2016, arXiv:1512.03385 |
| S11 | B. Xiao, H. Wu, Y. Wei, "Simple baselines for human pose estimation and tracking", ECCV 2018, arXiv:1804.06208 |
| S12 | X. Sun et al., "Integral human pose regression", ECCV 2018, arXiv:1711.08229 |
| S13 | I. Loshchilov, F. Hutter, "Decoupled weight decay regularization", ICLR 2019, arXiv:1711.05101 |
| S14 | I. Loshchilov, F. Hutter, "SGDR: stochastic gradient descent with warm restarts", ICLR 2017, arXiv:1608.03983 |
| S15 | P. Goyal et al., "Accurate, large minibatch SGD: training ImageNet in 1 hour", arXiv:1706.02677, 2017 |
| S16 | J. Tobin et al., "Domain randomization for transferring deep neural networks from simulation to the real world", IROS 2017, arXiv:1703.06907 |
| S17 | torchvision v0.29.2 `README.md`, section "Pre-trained Model License", lines 91-95. https://github.com/pytorch/vision/blob/v0.29.2/README.md |
| S18 | ImageNet-1k dataset card, terms of access. https://huggingface.co/datasets/ILSVRC/imagenet-1k |
| S19 | MuJoCo Menagerie commit `526cc49`, `skydio_x2/scene.xml`: lines 13 (gradient skybox), 16 (checker ground, `texrepeat="5 5"`), 20 and 21 (two lights) |
