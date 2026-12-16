# Computer Vision Geometry, Calibration, and Matching

## Overview

This folder implements first-principles computer vision for the wheel-loader perception pipeline.
It covers camera models, Zhang checkerboard calibration, rotation self-calibration, ground-position error budgets, and two-view feature matching.
Each claim relies on unit tests and measured JSON outputs in [results/](results/).

![Computer vision pipeline of integrations/policy_api/cv](figures/cv_pipeline.png)

Four quantitative findings anchor this work:

- **Prototype audit:** The Colab prototype flips ground coordinates by `-height / Yc`. It also assumes `f = 640 px`, half the video median `1337.0 px`.
- **Calibration degeneracy:** Parallel or fronto-parallel checkerboards drop Zhang matrix `V` to rank 2. Training RMS stays `0.68 px` while focal error jumps to `66.4 px` and `527.9 px`.
- **Ground error budget:** Pitch uncertainty drives `90.4%` of variance at the optical center. Projecting box centers instead of bottom centers overestimates loader range by `40.0%`.
- **Matching robustness:** Classical ORB and SIFT break under heavy dust (`67%` failure). Learned LoFTR keeps `0%` failure under dust and low contrast, at `5.22 s` CPU latency.

## Core Architecture

The package separates geometry, calibration, self-calibration, rendering, and matching into small modules.
Every script writes reproducible statistics to [results/](results/) and caches large frames outside the repository in `$POLICY_API_ROOT/cv`.

### Coordinate Frames and Ground Mapping

[camera.py](camera.py) chains four transformations from image pixels to world ground coordinates:

1. Undistort pixel `(u, v)` through the inverse Brown-Conrady model to normalized `(xn, yn)`.
2. Form camera ray `d_C = (xn, yn, 1)` in OpenCV axes (`x` right, `y` down, `z` forward).
3. Transform ray origin and direction into world frame `W` using `T_WC = T_WM T_MC`.
4. Intersect the ray with ground plane `z_W = 0` for rays below the horizon (`d_W.z < 0`).

For points on `z_W = 0` without lens distortion, the map reduces to homography `H = K [r1 r2 t]`.
Its inverse gives inverse perspective mapping (`ipm`) and metric bird's-eye views (`birdseye`).

### Camera Calibration

[calib.py](calib.py) implements Zhang's closed-form solution from scratch alongside OpenCV Levenberg-Marquardt refinement (`cv2.calibrateCamera`).
Each board view yields homography `H` and two linear constraints on `B = K^-T K^-1`:

```text
h1^T B h2 = 0,    h1^T B h1 - h2^T B h2 = 0
```

Symmetric matrix `B` holds five independent degrees of freedom up to scale.
Three tilted views fix `B`.
Two tilted views fix `B` when zero skew (`B12 = 0`) adds a fifth equation.
Parallel boards repeat the same two equations and leave `V` at rank 2.

![Calibration accuracy, reprojection RMS trap, and board tilt sweep](figures/calib_curves.png)

### Rotation Self-Calibration and Ground Error Budget

[focal.py](focal.py) estimates focal length `f` from uncalibrated video pairs when the camera mainly rotates.
Under pure rotation, `H = K R K^-1` holds at all depths.
The solver minimizes `c(f) = || M(f) M(f)^T - I ||_F` over `f`, where `M(f) = K(f)^-1 H K(f) / det(.)^(1/3)`.
Pure roll about the optical axis satisfies `K R_z K^-1 = R_z`, leaving `f` unobservable.
Camera translation introduces parallax and raises `c(f)`, so thresholding `c(f) <= 0.01` rejects translating pairs.

[budget.py](budget.py) propagates focal, height, pitch, and pixel-row uncertainties into ground coordinates using exact Jacobians from [../geometry.py](../geometry.py).
It cross-checks linear propagation against `20,000`-sample Monte Carlo draws.
It also measures unmodeled ground slope `Z = Y tan(alpha)` and box-center versus bottom-center bias on [../reference/labels.json](../reference/labels.json).

![Rotation self-calibration, loader video focal estimates, and ground variance shares](figures/focal_budget.png)

### Feature Matching and Two-View Geometry

[scene.py](scene.py) ray-casts a textured site with exact depth and poses.

[matching.py](matching.py) and [learned.py](learned.py) run ORB, SIFT, DISK+LightGlue, and LoFTR with RANSAC and USAC_MAGSAC.

[video.py](video.py) evaluates classical matchers on the loader video using yellow masking and shot cuts.
No video frame or screenshot enters this repository.

![Matcher degradation robustness, RANSAC vs MAGSAC, and loader video masking](figures/matching_robustness.png)

## Prerequisites

Run commands from the repository root after setting up the parent environment:

1. Create the shared virtual environment with [../install_env.sh](../install_env.sh).
2. Fetch the loader video into `$POLICY_API_ROOT/videos` with [../fetch.py](../fetch.py).
3. Install the pinned Kornia overlay into `$POLICY_API_ROOT/cv_overlay` with [install_env.sh](install_env.sh).
4. Optional: pass `--weights` to download DISK, LightGlue, and LoFTR checkpoints into `$POLICY_API_ROOT/cv/torch_home`.

```bash
bash integrations/policy_api/install_env.sh
bash integrations/policy_api/cv/install_env.sh
bash integrations/policy_api/cv/install_env.sh --weights
```

All scripts run through [run.sh](run.sh).
This wrapper sources `tools/env.sh`, isolates `PYTHONNOUSERSITE=1`, and puts `$POLICY_API_ROOT/cv_overlay` on `PYTHONPATH`.

## Quickstart

Run commands from the repository root.

Run the full unit test suite on CPU:

```bash
bash integrations/policy_api/cv/run.sh -m pytest -q integrations/policy_api/cv/tests
```

Run the calibration experiments (views sweep, rendered boards, and degenerate views):

```bash
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.calib sweep --workers 16
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.calib images --workers 16
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.calib degenerate --workers 16
```

Run rotation self-calibration and the ground error budget (run `video` before `budget`):

```bash
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.focal points --workers 16
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.focal synthetic --workers 16
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.focal video --workers 16
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.focal budget
```

Run synthetic and loader-video matching benchmarks, then regenerate figures:

```bash
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.matching synthetic --methods orb sift --part all --workers 12
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.matching video --methods orb sift --workers 12
OMP_NUM_THREADS=24 bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.matching synthetic --methods orb sift disk_lightglue loftr --part stress --tag _learned --workers 12
bash integrations/policy_api/cv/run.sh -m integrations.policy_api.cv.plots
```

## API/Interface

| Module | Role | Key Entry Points | Output File |
|---|---|---|---|
| [camera.py](camera.py) | SE(3) frames, Brown-Conrady distortion, ray-ground map, IPM, BEV | `pixel_to_world`, `ground_homography`, `birdseye`, `box_ground_points` | Unit tested |
| [calib.py](calib.py) | Zhang closed-form, board renderer, OpenCV LM calibration | `zhang_closed_form`, `calibrate`, `sweep`, `images`, `degenerate` | `results/calib_*.json` |
| [focal.py](focal.py) | Pure-rotation self-calibration, Jacobian and Monte Carlo budgets | `focal_from_homography`, `error_budget`, `monte_carlo`, `video_estimate` | `results/focal_*.json` |
| [budget.py](budget.py) | Prototype audit, calibration tiers, labeled boxes, slope bias | `sloped_ground_forward`, `prototype_audit`, `labeled_box_study`, `run` | `results/focal_budget.json` |
| [scene.py](scene.py) | Ray-cast synthetic site with depth, haze, dust, moving boxes | `Scene.render`, `trajectory`, `relative_pose` | Cache in `$POLICY_API_ROOT/cv` |
| [matching.py](matching.py) | ORB/SIFT matching, RANSAC/MAGSAC homography and essential pose | `opencv_match`, `two_view`, `evaluate_pair`, `run_synthetic` | `results/matching_synthetic*.json` |
| [learned.py](learned.py) | Kornia wrappers for DISK+LightGlue and LoFTR with mask guards | `device`, `disk_lightglue`, `loftr` | Used by `matching.py` |
| [video.py](video.py) | Loader frame cache, shot cuts, HSV yellow mask, video matching | `frame_cache`, `cuts_and_shots`, `yellow_mask`, `run` | `results/matching_video.json` |
| [plots.py](plots.py) | Tile architecture diagram and Matplotlib result figures | `make_pipeline_diagram`, `make_calib_figure`, `make_focal_budget_figure`, `make_matching_figure` | `figures/*.{svg,png}` |

Configuration variables live in [run.sh](run.sh) and [../pins.py](../pins.py):

| Variable | File | Default | Effect |
|---|---|---|---|
| `POLICY_API_ROOT` | [run.sh](run.sh), [../pins.py](../pins.py) | `$IMV_DATA/policy_api` | Stores venv, overlay, caches, and weights outside git |
| `CV_DEVICE` | [learned.py](learned.py) | Auto (`cuda` if SM >= 8.0 else `cpu`) | Overrides PyTorch device for DISK+LightGlue and LoFTR |
| `OMP_NUM_THREADS` | [run.sh](run.sh) | `8` | Sets single-process thread count (pool workers force `1`) |

## Verification

Unit tests pass on CPU: `bash integrations/policy_api/cv/run.sh -m pytest -q integrations/policy_api/cv/tests` reports `47 passed`.
All numbers below come directly from the saved JSON files in [results/](results/).

### Calibration Results

Source: [results/calib_sweep.json](results/calib_sweep.json) (`25` seeds per cell, truth `fx = fy = 1100 px`, `k1 = -0.12`).

| Views | Noise (px) | Train RMS (px) | Held-out RMS (px) | Median absolute `fx` error (px) | Closed-form absolute `fx` error (px) | Full-frame ray error (px) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.50 | 0.673 | 4.118 | 207.38 | n/a | 236.05 |
| 2 | 0.50 | 0.678 | 0.886 | 30.14 | 109.31 | 34.28 |
| 3 | 0.50 | 0.675 | 0.731 | 13.49 | 145.26 | 16.96 |
| 5 | 0.50 | 0.687 | 0.704 | 6.82 | 42.73 | 8.55 |
| 10 | 0.50 | 0.682 | 0.688 | 3.69 | 35.74 | 5.01 |
| 20 | 0.50 | 0.686 | 0.687 | 1.82 | 13.32 | 4.59 |
| 30 | 0.50 | 0.689 | 0.688 | 1.49 | 13.84 | 3.20 |

Rendered checkerboards with `cv2.cornerSubPix` achieve `0.0663 px` overall corner RMS with `0` missed boards across `380` renders.
At `10` rendered views, median `|fx|` error reaches `0.09 px` and ray error reaches `0.47 px` ([results/calib_images.json](results/calib_images.json)).

Source: [results/calib_degenerate.json](results/calib_degenerate.json) (`10` views, `0.50 px` noise, `25` seeds).

| Pose set | Noise-free `V` rank | Train RMS (px) | Median absolute `fx` error (px) | Median absolute `cx` error (px) | Ray error (px) |
|---|---:|---:|---:|---:|---:|
| General (up to 45 deg tilt) | 5 | 0.687 | 3.36 | 3.70 | 7.04 |
| Parallel (fixed 30 deg tilt) | 2 | 0.683 | 66.41 | 25.63 | 55.54 |
| Fronto-parallel (0 deg tilt) | 2 | 0.682 | 527.90 | 23.29 | 184.53 |

Increasing board tilt cuts median `|fx|` error steadily: `455.78 px` (`0 deg`) to `2.52 px` (`60 deg`).
Intermediate tilts give `94.58 px` (`5 deg`), `24.78 px` (`10 deg`), `9.23 px` (`20 deg`), and `3.36 px` (`45 deg`).

### Self-Calibration and Ground Error Budget Results

Source: [results/focal_points.json](results/focal_points.json) (`0.5 px` noise) and [results/focal_synthetic.json](results/focal_synthetic.json).

- **Pan/tilt observability:** Median relative focal error drops from `1.03%` at `0.5 deg` to `0.05%` at `16 deg`.
- **Roll degeneracy:** Pure optical-axis roll keeps median relative error between `59.7%` and `69.2%` at every angle.
- **Parallax bias:** Rendered pure pan holds `0.28%` to `0.39%` error (`cost <= 0.0028`). Driving at `1.5 m/s` raises cost to `0.049` through `0.208` and error to `7.5%` through `19.1%`.

Source: [results/focal_video.json](results/focal_video.json) (loader video, `4` cuts at frames `380, 793, 1209, 1569`).

| Variant | Tested Pairs | Accepted Pairs | All-Shot Median `f` (px) | Shot 1 Median `f` (px) | Shot 3 Median `f` (px) | Shot 4 Median `f` (px) |
|---|---:|---:|---:|---:|---:|---:|
| Masked full frame | 650 | 78 | 1337.0 | 1355.8 | 1241.0 | 1373.5 |
| Unmasked full frame | 650 | 71 | 1314.7 | 1339.5 | 1274.2 | 1426.7 |
| Masked upper half | 650 | 5 | 1193.8 | n/a | 1193.8 | n/a |

The masked full-frame median `1337.0 px` implies `51.2 deg` horizontal FOV, `2.09x` the prototype assumption `640.0 px` (`90 deg`).

Source: [results/focal_budget.json](results/focal_budget.json) (`f = 1337.0 px`, `h = 2.0 m`, `pitch = 10 deg`, `sigma_h = 0.05 m`, `sigma_pitch = 1.0 deg`, `sigma_v = 5.0 px`, `sigma_f = 265.4 px`).

| Image Row `v` | Ground `Y` (m) | Linear `sigma_Y` (m) | MC 5..95% Range (m) | Pitch Share | Focal Share | Dominant Term |
|---:|---:|---:|---|---:|---:|---|
| 320 | 13.73 | 1.84 | `[11.28, 18.00]` | 83.1% | 9.6% | Pitch |
| 360 (`cy`) | 11.34 | 1.22 | `[9.62, 13.74]` | 90.4% | 0.0% | Pitch |
| 450 | 8.11 | 0.80 | `[6.77, 9.52]` | 57.6% | 33.4% | Pitch |
| 550 | 6.12 | 0.70 | `[4.88, 7.25]` | 26.8% | 67.2% | Focal |
| 650 | 4.89 | 0.64 | `[3.73, 5.89]` | 14.6% | 81.1% | Focal |

Key operational takeaways from [results/focal_budget.json](results/focal_budget.json):

- **Board calibration eliminates focal error:** At `10 deg` pitch and row `650`, board calibration (`sigma_f = 0.13 px`) cuts `sigma_Y` from `0.64 m` to `0.08 m`.
- **Prototype bias:** Assuming `f = 640 px` underestimates range by `14.1%` at row `400` and `40.2%` at row `650`.
- **Box ground point:** Across `26` labeled frames, box center adds `+1.90 m` (`+40.0%`) range bias on `machine`. It adds `+1.71 m` (`+36.2%`) on `dump` and `+1.17 m` (`+16.9%`) on `bucket`.
- **Ground slope:** An unmodeled `+2.0 deg` uphill slope biases flat-ground range by `+1.39 m` (`+16.8%`) at row `400`.

### Matching and Two-View Geometry Results

Source: [results/matching_synthetic.json](results/matching_synthetic.json) (`8` pairs per cell) and [results/matching_synthetic_learned.json](results/matching_synthetic_learned.json) (`3` pairs per cell on CPU with `24` PyTorch threads, `gap = 10`).

| Condition (`gap = 10`) | ORB `t_dir` (deg) / Fail | SIFT `t_dir` (deg) / Fail | DISK+LG `t_dir` (deg) / Fail | LoFTR `t_dir` (deg) / Fail |
|---|---|---|---|---|
| Clean | 0.59 / 0% | 0.65 / 0% | 2.02 / 0% | 1.34 / 0% |
| Haze (`0.08`) | 0.87 / 0% | 1.00 / 33% | 0.87 / 0% | 0.62 / 0% |
| Heavy dust (`0.7`) | 42.54 / 67% | 21.98 / 67% | 2.30 / 0% | 2.27 / 0% |
| Low contrast (`0.1`) | 18.84 / 0% | 15.20 / 67% | 13.02 / 0% | 0.66 / 0% |
| Moving box (unmasked) | 1.42 / 0% | 2.90 / 33% | 4.43 / 33% | 1.04 / 0% |
| Moving box (masked) | 0.58 / 0% | 0.74 / 0% | 1.29 / 0% | 0.43 / 0% |

Median CPU pair latency on clean frames is `0.06 s` (ORB), `0.51 s` (SIFT), `5.22 s` (LoFTR), and `9.84 s` (DISK+LightGlue).

Ablations from [results/matching_synthetic.json](results/matching_synthetic.json) and [results/matching_video.json](results/matching_video.json):

- **Small baseline (`clean`, `gap = 1`):** A `0.05 m` baseline yields `62%` SIFT translation failure (`174.25 deg` median error) despite `0.034 deg` rotation error.
- **USAC_MAGSAC vs RANSAC (`moving_box`, `gap = 10`):** MAGSAC cuts ORB `t_dir` error from `1.06 deg` to `0.17 deg`. It cuts SIFT error from `1.41 deg` to `0.26 deg` (`0%` failure).
- **Lowe ratio (`clean`, `gap = 30`):** Setting `ratio = 1.0` cuts SIFT precision from `0.812` to `0.297`. Pose failure rises from `0%` to `50%`.
- **Loader video masking:** Unmasked pairs place `27.5%` to `39.2%` of homography inliers on moving yellow machines. Masking yellow paint drops this to `0.0%` through `0.2%` and raises `gap = 1` SIFT homography inliers from `68.8%` to `81.2%`.
- **Shot cuts:** Across cuts, median SIFT homography inlier ratio drops from `61.8%` through `81.2%` (within-shot) to `11.7%` through `14.6%`.

### What We Tried and Changed

Five measured defects surfaced during testing and live sweeps:

1. **Closed-form SVD crash ([calib.py](calib.py)):** Empty, coincident, or non-finite inputs crashed `np.linalg.svd(v)` inside `zhang_closed_form`. Guarding point spread, DLT scaling, system shape, and rank now returns `ok = False` with explicit reasons.
2. **Calibration summary crash ([calib.py](calib.py)):** Running `calib degenerate` failed with `KeyError: 'heldout_rms_px'` in `summarize`. Filtering optional metric keys resolved the crash.
3. **Essential-matrix degeneracy crash ([matching.py](matching.py)):** Collinear strips, duplicate points, and `NaN` pairs triggered an OpenCV `solvePoly` assertion in `cv2.findEssentialMat`. Adding a 2D-spread check, finite-row filtering, multi-candidate `recoverPose`, and `cv2.error` guards eliminated all crashes.
4. **LoFTR dual-mask indexing bug ([learned.py](learned.py)):** A tuple loop held a stale reference to unfiltered `p2`, raising `IndexError` with two masks. Sequential filtering and SM >= 8.0 CUDA gating fixed both bugs.
5. **Process-pool thread oversubscription ([common.py](common.py)):** Multiprocessing workers inherited multi-threaded BLAS/OpenCV defaults and stalled under load. Forcing single-threaded BLAS/OpenMP/OpenCV in `pool_map` workers made all sweeps finish cleanly.
