# ROS 2 pipeline from perception to control

## Overview

This module wraps the policy API geometry, freshness rules, and TensorRT Florence-2 detector in a four-node ROS 2 pipeline.
Each node runs as an independent OS process over Cyclone DDS on `LOCALHOST`.
Experiments measure QoS queue buildup, Python executor vs GIL contention, raw image DDS copy cost, and live GPU TensorRT inference.
No real machine receives `/decision/cmd` commands, and no real robot runs here.

## Core Architecture

![Four-process ROS 2 DDS pipeline from camera frames to control commands and JSONL timing logs](figures/ros2_pipeline.png)

### Term table

| Term | Meaning in this folder |
|---|---|
| Capture stamp | `Header.stamp` assigned by `camera_node` and preserved verbatim by every downstream node |
| QoS policy | DDS reliability (`best_effort` or `reliable`) and history depth (`1` or `50`) |
| Decision age | Elapsed time from capture stamp of the latest ground target to a 20 Hz control tick |
| Stale stop | Zero-velocity `TwistStamped` published when decision age exceeds `max_age_s` (`0.5 s`) |
| JSONL log | Per-node memory-buffered timing log flushed on clean `SIGTERM` shutdown |

### Four-node graph and shared invariants

| Node | Module | Subscribes | Publishes | Shared policy API logic |
|---|---|---|---|---|
| `camera` | `camera_node.py` | none | `/camera/image_raw` (`Image`), `/camera/camera_info` (`CameraInfo`) | Preloaded video or synthetic RGB8 frames at 30 Hz |
| `perception` | `perception_node.py` | `/camera/image_raw` | `/perception/pile_pixel` (`PointStamped`) | `schema.plan` bottom-center box target; `edge` TRT or PyTorch Florence-2 |
| `geometry` | `geometry_node.py` | `/camera/camera_info`, `/perception/pile_pixel` | `/geometry/pile_ground` (`PointStamped`) | Calls `geometry.pixel_to_ground` directly |
| `decision` | `decision_node.py` | `/geometry/pile_ground` | `/decision/cmd` (`TwistStamped`, 20 Hz) | Rejects stale frames (`age > max_age_s`); matches `freshness.decision_age` |

Every node preserves the original camera capture stamp in `header.stamp`.
`experiments.py` joins the four JSONL logs by integer nanosecond stamp (`common.stamp_key`) and cross-checks live decision age against top-level `freshness.decision_age`.

## Prerequisites

- Repository root as current working directory.
- Pixi `ros` environment installed from `pixi.toml` (Python 3.12.16, ROS 2 Jazzy, `rmw_cyclonedds_cpp`, `rclpy`).
- For GPU TensorRT runs (`experiments gpu_trt`): built `vision_fp16.engine` in `$POLICY_API_ROOT/edge/` and `$POLICY_API_ROOT/edge_venv` (see [`../edge/README.md`](../edge/README.md)).
- For CPU tests and `qos`, `executor`, `transport`, and `pipeline` experiments: no GPU required.

## Quickstart

Run all commands from the repository root.

1. Run the ROS 2 unit and live four-process DDS test suite (10 tests).

```bash
bash integrations/policy_api/ros2/run.sh pytest
```

2. Launch all four nodes with the default freshness-first parameters (`config/pipeline.yaml`).

```bash
bash integrations/policy_api/ros2/run.sh launch \
  source:=synthetic duration:=5.0 backend:=stub service_ms:=50.0
```

3. Run the measured CPU experiments (`qos`, `executor`, `transport`, `pipeline`) and regenerate figures.

```bash
bash integrations/policy_api/ros2/run.sh experiments all
bash integrations/policy_api/ros2/run.sh figures
```

4. Run the GPU Florence-2 comparison (`torch_fp16` vs `trt_fp16`) on a GPU node.

```bash
bash integrations/policy_api/ros2/run.sh experiments gpu_trt
```

## API/Interface

### Configuration files

| File | Key parameters | Purpose |
|---|---|---|
| `config/pipeline.yaml` | `qos_reliability: best_effort`, `qos_depth: 1`, `max_age_s: 0.5`, `control_hz: 20.0`, `stop_dist_m: 1.5` | Default freshness-first control pipeline |
| `config/reliable_queue.yaml` | `qos_reliability: reliable`, `qos_depth: 50`, `service_ms: 100.0` | FIFO backlog comparison showing stale-stop failure |

### Launch arguments and helper commands

`launch/pipeline.launch.py` accepts `params_file`, `source` (`video` or `synthetic`), `duration`, `backend` (`stub` or `florence`), `service_ms`, `vision` (`torch_fp16` or `trt_fp16`), and `log_dir`.
`run.sh` configures `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, and `ROS_DOMAIN_ID`, then dispatches `pytest`, `launch`, `experiments`, or `figures`.

## Verification

### Automated test suite

All 10 tests pass (`bash integrations/policy_api/ros2/run.sh pytest`).
Unit tests verify stamp rollover, QoS profiles, bottom-center parity with `schema.plan`, `Twist` signs, and stale-stop zeroing.
Config tests verify YAML defaults and launch declarations.
Live tests verify `geometry.pixel_to_ground`, four-process DDS round-trips, and exact parity with `freshness.decision_age`.

### Experiment 1: QoS under 3x overload (`results/qos.json`)

Camera publishes `1280 x 720` RGB8 frames (`2.76 MB`) at 30 Hz (180 frames in 6.0 s).
Perception runs at 100 ms per frame (`3x` slower than camera period).

| Case | Processed | Drop rate | Cam->Perc p50 (ms) | E2E ground p50 (ms) | Decision age p95 (ms) | Stale stops |
|---|---|---|---|---|---|---|
| `best_effort_depth1` | 58 | 67.8 % | 13.62 | 133.58 | 239.74 | 0 / 116 (0.0 %) |
| `reliable_depth50` | 68 | 62.2 % | 1,618.26 | 1,756.74 | 1,867.98 | 105 / 115 (91.3 %) |

### Experiment 2: Executor model vs Python GIL (`results/executor.json`)

Camera publishes `640 x 360` frames at 30 Hz (150 frames in 5.0 s).
Perception spends 80 ms either releasing the GIL (`sleep`, modeling C++/GPU inference) or holding the GIL (`spin`, pure Python compute).

| Case | Perception rate (Hz) | Detect p50 / p95 (ms) | E2E ground p50 (ms) | Decision age p50 / p95 (ms) | Stale stops |
|---|---|---|---|---|---|
| `single_sleep` | 11.40 | 80.09 / 80.10 | 375.51 | 387.14 / 486.89 | 4 / 98 (4.1 %) |
| `multi_sleep` | 18.68 | 92.78 / 300.01 | 201.83 | 235.67 / 579.00 | 10 / 97 (10.3 %) |
| `single_spin` | 11.82 | 80.01 / 99.27 | 350.25 | 385.52 / 472.20 | 3 / 97 (3.1 %) |
| `multi_spin` | 13.48 | 99.43 / 256.72 | 380.10 | 470.13 / 624.31 | 33 / 96 (34.4 %) |

### Experiment 3: Inter-process DDS raw image transport (`results/transport.json`)

Four resolutions replay for 4.0 s (120 frames) with a `0 ms` stub detector (`best_effort` depth 1).

| Resolution | Frame size (MB) | Camera publish p50 (ms) | Cam->Perc DDS p50 / p95 (ms) | E2E ground p50 (ms) | Perception rate (Hz) |
|---|---|---|---|---|---|
| `320 x 180` | 0.17 | 0.11 | 0.24 / 0.58 | 0.88 | 30.26 |
| `640 x 360` | 0.69 | 0.30 | 0.53 / 0.96 | 1.71 | 22.38 |
| `1280 x 720` | 2.76 | 3.55 | 1.89 / 2.55 | 7.54 | 29.21 |
| `1920 x 1080` | 6.22 | 3.95 | 5.18 / 6.46 | 13.00 | 27.60 |

![Measured ROS 2 QoS overload, executor x GIL, and DDS transport results](figures/ros2_experiments.png)

### Experiment 4: Full four-process GPU Florence-2 pipeline (`results/pipeline_gpu_trt.json`)

Real `loader` video (`1280 x 720`, 300 frames, 30 Hz) drives `perception_node` with Florence-2 (beam 1) on H200 NVL.
The CPU stub baseline (`results/pipeline_cpu.json`, 25 ms, 180 frames) runs at `29.4 Hz` with `44.81 ms` e2e p50.

| Vision backend | Processed / 300 | Rate (Hz) | Detect p50 / p95 (ms) | E2E ground p50 (ms) | Decision age p50 / p95 (ms) | Stale stops |
|---|---|---|---|---|---|---|
| `torch_fp16` | 154 | 15.47 | 54.69 / 57.23 | 72.80 | 107.32 / 140.65 | 1 / 177 (0.6 %) |
| `trt_fp16` | 179 | 17.87 | 50.37 / 66.54 | 70.19 | 93.38 / 143.36 | 1 / 189 (0.5 %) |

The control node and `freshness.decision_age` give the same p50 (`107.32 ms` and `93.38 ms`).
The single stale stop in each GPU run occurs during the first-frame warmup spike (`max 1,087 ms` for `torch_fp16`, `max 504 ms` for `trt_fp16`).

### Choices and their measurements

| Choice | Measurement | Source |
|---|---|---|
| `best_effort` with depth 1 for the images | Under 3x overload the p95 decision age is `240 ms`. With a `reliable` queue of depth 50, an image waits `1.62 s` (median). The p95 decision age is then `1,868 ms`, and 91.3 % of the control ticks are stale stops. | `results/qos.json` |
| Executor type by the kind of work | When the detector releases the GIL, `MultiThreadedExecutor` with `ReentrantCallbackGroup` raises the rate from `11.40 Hz` to `18.68 Hz` (1.64x). When it holds the GIL, the p95 detect time rises from `99.3 ms` to `256.7 ms`. The stale stops rise from 3.1 % to 34.4 %. | `results/executor.json` |
| Two Python environments in one node | ROS 2 comes from the pixi environment `ros`. `EDGE_SITE_PACKAGES` adds TensorRT 11.5 from `$POLICY_API_ROOT/edge_venv`. The image conversion takes `0.01 ms`, and the pipeline runs at `17.87 Hz`. | `results/pipeline_gpu_trt.json` |
