# Edge Inference Optimization for Florence-2

## Overview

This module optimizes the `Florence-2-large` vision encoder for low-latency deployment.
It benchmarks CPU and GPU preprocessing, exports ONNX graphs, and builds TensorRT 11.5 engines.
Every engine undergoes latency, throughput, token cosine similarity, and end-to-end 4-object detection IoU verification.
All measurements run on NVIDIA H200 NVL GPUs.
Jetson AGX Orin 64GB and Jetson Orin Nano 8GB numbers reflect datasheet roofline ceilings only.
No Jetson hardware runs in this module.

## Core Architecture

![Edge optimization pipeline from video frames to TensorRT engines and roofline verification](figures/edge_pipeline.png)

### Term table

| Term | Meaning in this folder |
|---|---|
| Vision encoder | `Florence-2-large` DaViT backbone plus projector (`363.9M` parameters, `768 x 768` in, `577 x 1024` out) |
| Strongly typed engine | TensorRT 11.5 engine that reads each layer precision directly from the ONNX graph |
| Q/DQ graph | ONNX graph carrying `QuantizeLinear` and `DequantizeLinear` nodes from NVIDIA ModelOpt |
| Batching latency tax | Oldest frame age at 30 fps: $`\text{age}(B) = \frac{B - 1}{30\,\text{Hz}} + L(B)`$ |
| Dense ceiling | Hardware compute peak without 2:4 structured sparsity (half of published sparse specs) |

### Scope boundary

The vision encoder runs once per frame (`1,490.37 GFLOPs` at batch 1) and exports cleanly with a dynamic batch axis.
The text encoder and 12-layer autoregressive beam-search decoder remain in PyTorch.
`bench.py` patches `model.model.get_image_features` with the TensorRT engine so end-to-end detection runs through the full detector.
Calibration frames for INT8 come strictly from the `train` split (`common.frame_rows("train", 128)`), never from `test`.

### Jetson Orin compute blocks

No Jetson hardware runs in this module. This table is a deployment plan from NVIDIA documents, not a measurement.
The specifications are those of Jetson AGX Orin 64GB ([technical brief TB_10749-001_v1.2](https://www.nvidia.com/content/dam/en-zz/Solutions/gtcf21/jetson-orin/nvidia-jetson-agx-orin-technical-brief.pdf)).

| Block | Specification | Use in this pipeline (plan) | Limit that decides |
|---|---|---|---|
| CPU | 12-core Arm Cortex-A78AE, 2.2 GHz | Tokenizer, beam search control, ROS 2 executors | CPU preprocessing costs `11.78 ms` for each frame on the x86 node of this study. Keep pixels off the CPU. |
| GPU | Ampere, 2048 CUDA cores, 64 Tensor Cores | Vision encoder as a TensorRT FP16 engine, then the decoder | The FP16 dense peak of `42.5` TFLOP/s gives a `35.07 ms` ceiling for the encoder (roofline table). |
| DLA | 2 x NVDLA v2.0: fixed function for convolution networks | At most the convolution layers of the encoder | DLA runs FP16 and INT8 only, with static shapes. Other layers fall back to the GPU ([TensorRT DLA guide](https://docs.nvidia.com/deeplearning/tensorrt/latest/inference-library/work-with-dla.html)). INT8 PTQ of this encoder failed, so an INT8 plan needs QAT first. |
| PVA | PVA v2: two vector processors for filtering, warping, pyramids and feature detection | Image pyramid and feature tracking of the [`../cv/`](../cv/README.md) matching, through VPI | The PVA saves power. VPI gives each stream one of the two vector processors ([VPI architecture](https://docs.nvidia.com/vpi/architecture.html)). |
| VIC | Fixed-function 2D engine: rescale and color conversion | Color conversion and resize of the camera frame before the encoder | VIC takes this work from the GPU ([VPI architecture](https://docs.nvidia.com/vpi/architecture.html)). |
| Memory | 64 GB LPDDR5, 204.8 GB/s, one DRAM for all blocks | Frame buffers that stay in place between capture, preprocessing and the engine | The encoder is compute bound on every target (roofline table), so memory bandwidth does not limit it. |

The engines of this study use TensorRT 11.5. TensorRT 11.5 has no NVIDIA JetPack build.
On Jetson AGX Orin the DLA path needs TensorRT 11.4.1 on JetPack 7.2.2 or later.
Jetson Orin Nano 8GB has no DLA and no PVA. Its GPU has 1024 CUDA cores and 32 Tensor Cores, with 8 GB of LPDDR5 at 102 GB/s ([module comparison](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson-orin/)).

### Roofline model

The roofline model limits the speed of a network by compute or by memory bandwidth.
Arithmetic intensity is the number of FLOPs for each byte that the network moves.
The symbols: batch size $`B`$, parameter count $`P`$, bytes per parameter $`b_p`$ and activation bytes per frame $`A_1`$.

```math
\textcolor{#3078db}{I(B, p)} = \frac{B \cdot \text{FLOPs}_1}{\textcolor{#168874}{P \cdot b_p} + B \cdot \textcolor{#168874}{A_1}}, \quad \textcolor{#7d6cc4}{I^*} = \frac{\textcolor{#7d6cc4}{\text{Peak}_{\text{dense}}}}{\textcolor{#7d6cc4}{\text{BW}}}, \quad \textcolor{#3078db}{\text{Ceiling}(I)} = \min(\text{Peak}_{\text{dense}},\, \text{BW} \cdot I)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{I(B, p)} &\quad \textcolor{#3078db}{\textbf{arithmetic intensity}\text{: FLOPs for each byte moved}}
\\ \textcolor{#168874}{P \cdot b_p} &\quad \textcolor{#168874}{\textbf{weight bytes}\text{: read one time for each batch}}
\\ \textcolor{#168874}{A_1} &\quad \textcolor{#168874}{\textbf{activation bytes}\text{: moved for each frame}}
\\ \textcolor{#7d6cc4}{\text{Peak}_{\text{dense}},\ \text{BW}} &\quad \textcolor{#7d6cc4}{\textbf{device limits}\text{: peak FLOPs per second, bytes per second}}
\\ \textcolor{#7d6cc4}{I^*} &\quad \textcolor{#7d6cc4}{\textbf{ridge point}\text{: above it, compute limits the speed}}
\\ \textcolor{#3078db}{\text{Ceiling}(I)} &\quad \textcolor{#3078db}{\textbf{speed limit}\text{: most FLOPs per second at this intensity}}
\end{aligned}
```

`roofline.py` counts exact `Conv` (`70.64 GFLOPs`) and `MatMul` (`1,419.73 GFLOPs`) operations from `vision_fp32.onnx`.
When `onnx.shape_inference` leaves dynamic `unk__*` dimensions, `roofline.py` runs one ONNX Runtime CPU pass (`0` skipped ops).
PyTorch `FlopCounterMode` confirms the identical total (`1,490.37 GFLOPs` at `768 x 768`).

## Prerequisites

- Repository root as current working directory.
- Edge Python 3.12.16 environment built by `bash integrations/policy_api/edge/install_env.sh` (pinned in `env/requirements.lock.txt`).
- Pinned versions verified in `results/preprocess_threads1.json`: PyTorch `2.15.0+cu132`, TensorRT `11.5.0.63`, ONNX `1.21.0`, ONNX Runtime `1.30.0`, NVIDIA ModelOpt `0.48.0`, Transformers `5.25.1`.
- Extracted frames and local `Florence-2-large` weights in `$POLICY_API_ROOT`.
- NVIDIA GPU for TensorRT build and GPU benchmarks; CPU suffices for `pytest` and `roofline.py`.

## Quickstart

Run all commands from the repository root.

1. Run the CPU unit and ONNX parity test suite (13 tests).

```bash
source tools/env.sh
export POLICY_API_ROOT="$IMV_DATA/policy_api"
MPLBACKEND=Agg PYTHONPATH="$(pwd)" \
  "$POLICY_API_ROOT/edge_venv/bin/python" -m pytest -q integrations/policy_api/edge/tests
```

2. Recompute `results/roofline.json` and regenerate all figures in `edge/figures/`.

```bash
bash integrations/policy_api/edge/run.sh roofline
```

3. Run the GPU preprocessing, ONNX export, TensorRT build, and benchmark stages on a GPU node.

```bash
bash integrations/policy_api/edge/run.sh preprocess --frames 300 --threads 1
bash integrations/policy_api/edge/run.sh preprocess --frames 300 --threads 8
bash integrations/policy_api/edge/run.sh export --calib 128
bash integrations/policy_api/edge/run.sh trt_engine build --max-batch 32
bash integrations/policy_api/edge/run.sh bench all
```

## API/Interface

| Module | Entry point | Outputs |
|---|---|---|
| `common.py` | `pixel_values(rgb)`, `cosine_rows(a, b)`, `box_iou(a, b)`, `frame_age_ms(B, L)` | Shared preprocessing, parity metrics, and host info |
| `preprocess.py` | `run.sh preprocess --frames 300 --threads 1\|8` | `results/preprocess_threads{1,8}.json` |
| `export.py` | `run.sh export --calib 128` | `vision_*.onnx` in `$POLICY_API_ROOT/edge/`, `results/export.json` |
| `trt_engine.py` | `run.sh trt_engine build --max-batch 32` | `vision_*.engine` (profile 0: B=1, profile 1: B=1..32), `results/build.json` |
| `bench.py` | `run.sh bench [latency\|accuracy\|e2e\|pipeline\|all]` | `results/{latency,accuracy,e2e,pipeline}.json` |
| `roofline.py` | `run.sh roofline` | `results/roofline.json`, 5 figures in `edge/figures/` |
| `run.sh` | `bash integrations/policy_api/edge/run.sh <module> [args]` | Launches module inside isolated `edge_venv` |

## Verification

### Automated test suite

All 13 CPU tests pass in 8.32 s (`pytest -q integrations/policy_api/edge/tests`).
Unit tests verify `pixel_values`, `cosine_rows`, `box_iou` parity with `schema.iou`, and BT.601 YUV conversion.
Integration tests verify ONNX export, ORT parity, `patch_vision` mock engines, and dynamic `Reshape` FLOP recovery.

### Preprocessing and full detector budget

CPU vs GPU preprocessing (`results/preprocess_threads1.json`, `results/preprocess_threads8.json`, 300 frames, `1280 x 720` to `768 x 768`):

| Step | 1 CPU thread p50 (ms) | 8 CPU threads p50 (ms) | GPU (H200 NVL) p50 (ms) |
|---|---|---|---|
| H.264 decode (`1280 x 720`) | 1.49 | 0.27 | n/a |
| Resize bicubic (Pillow / OpenCV) | 6.57 / 0.50 | 6.54 / 0.10 | n/a |
| Normalize + CHW (NumPy) | 4.56 | 3.97 | n/a |
| Full CPU path (`pixel_values`) | 11.78 | 11.15 | n/a |
| Pinned YUV420 upload to GPU | n/a | n/a | 0.038 |
| Full GPU path (YUV420 -> normalized tensor) | n/a | n/a | 0.165 (71x vs CPU) |
| JPEG decode (Pillow CPU vs nvJPEG GPU) | 2.00 | 2.00 | 0.57 (batch 8: 1.13) |

GPU and CPU normalized tensors match within `0.0234` mean absolute difference.

Full Florence-2 detector stage breakdown (`results/pipeline.json`, PyTorch FP16, H200 NVL):

| Detector stage | p50 (ms) | p95 (ms) | Share of 33.3 ms (30 fps) budget |
|---|---|---|---|
| HF image processor (CPU) | 4.29 | 4.57 | 12.9 % |
| Vision encoder (PyTorch FP16) | 12.67 | 12.71 | 38.0 % |
| Text encoder (PyTorch FP16) | 2.15 | 2.20 | 6.5 % |
| Generate (1 prompt, beam 1, 11 tokens) | 46.62 | 47.25 | 139.9 % |
| Generate (1 prompt, beam 3, 11 tokens) | 60.12 | 63.37 | 180.4 % |
| Generate (4 prompts batched, beam 1) | 72.79 | 74.92 | 218.4 % |
| Generate (4 prompts batched, beam 3) | 102.57 | 103.88 | 307.7 % |

![Preprocessing steps and full Florence-2 detector latency budget](figures/pipeline_breakdown.png)

### TensorRT engines, latency, and accuracy (`build.json`, `latency.json`, `accuracy.json`, `e2e.json`)

| Variant | Engine (MB) | B=1 p50 (ms) | B=1 FPS | B=16 FPS | Cosine mean (128 frames) | E2E box IoU (256 pairs) | Pairs IoU >= 0.5 |
|---|---|---|---|---|---|---|---|
| `torch_fp32` | n/a | 58.44 | 17.1 | 25.0 | reference | 1.0000 | 100.0 % |
| `torch_fp16` | n/a | 12.69 | 79.0 | 135.6 | 0.9999 | 0.9998 | 100.0 % |
| `trt_fp32` (TF32) | 1,474.8 | 12.17 | 72.5 | 99.8 | 0.9999 | 1.0000 | 100.0 % |
| `trt_fp16` | 846.3 | 7.66 | 105.9 | 163.4 | 0.9999 | 0.9998 | 100.0 % |
| `trt_int8_entropy` | 410.6 | 7.82 | 120.5 | 191.9 | 0.5266 | 0.3077 | 21.1 % |
| `trt_int8_max` | 409.8 | 7.63 | 120.9 | 191.9 | 0.5171 | 0.3276 | 27.0 % |
| `trt_int8_max_fp32hp` | 418.9 | 8.23 | 114.6 | 177.5 | 0.5175 | 0.3424 | 29.3 % |
| `trt_int8_max_fp16_nomha` | 409.5 | 7.87 | 122.8 | 198.2 | 0.5172 | 0.3229 | 27.3 % |
| `trt_int8_max_fp32hp_nomha` | 418.9 | 10.20 | 93.1 | 146.2 | 0.5170 | 0.3272 | 24.6 % |

`trt_fp16` delivers a 7.6x batch-1 speedup over `torch_fp32` and 1.66x over `torch_fp16` with `0.9998` mean box IoU (`1.000` median).
Batching lifts throughput (`105.9` to `163.4` FPS at B=16).
On one 30 fps camera, batching raises oldest frame age from `9.5 ms` (B=1) to `597.6 ms` (B=16).

![Batch-1 latency, throughput scaling, and batching latency tax on H200 NVL](figures/latency_throughput.png)

### Roofline and Jetson datasheet ceilings (`results/roofline.json`)

The DaViT vision encoder executes `1,490.37 GFLOPs` per `768 x 768` frame (`363.9M` parameters).
Arithmetic intensity starts at `1,017` (FP32), `2,021` (FP16), and `3,992` (INT8) FLOP/byte at batch 1.
Every hardware target sits strictly in the compute-bound regime from batch 1 onward.

| Hardware target | Source status | FP16 dense peak (TFLOP/s) | Ridge FP16 (FLOP/byte) | B=1 ceiling latency / FPS | Measured H200 `trt_fp16` |
|---|---|---|---|---|---|
| NVIDIA H200 NVL ([datasheet](https://www.nvidia.com/en-us/data-center/h200/)) | Measured on GPU | 835.5 | 174.1 | 1.78 ms / 560.6 FPS | 157.9 TF (18.9 % B=1), 243.5 TF (29.1 % B=16) |
| Jetson AGX Orin 64GB (TB_10749-001_v1.2) | Datasheet only, not measured | 42.5 | 207.5 | 35.07 ms / 28.5 FPS | Not measured on Jetson |
| Jetson Orin Nano 8GB ([datasheet](https://www.nvidia.com/en-us/autonomous-machines/embedded-systems/jetson/back-to-school/)) | Datasheet only, not measured | 16.75 | 164.2 | 88.98 ms / 11.2 FPS | Not measured on Jetson |

On H200 NVL, `torch_fp32` uses IEEE FP32 (`25.6` to `37.2` TFLOP/s, 42.6 to 62.1 % of `60.0` TFLOP/s peak).
`trt_fp32` enables Hopper TF32 Tensor Cores (`108.1` to `148.7` TFLOP/s, 25.9 to 35.6 % of `417.8` TFLOP/s).
At 100 % datasheet utilization, `768 x 768` DaViT-large reaches `28.5 FPS` on AGX Orin (`< 30 FPS`).
Real-time edge deployment requires smaller input resolution or a smaller vision backbone.

![Roofline plot comparing H200 NVL measurements against H200 and Jetson Orin datasheet ceilings](figures/roofline.png)

### What we tried and changed

- **INT8 PTQ collapse (`accuracy.json`, `e2e.json`)**: `entropy` and `max` engines (493 Q/DQ pairs) dropped cosine to `0.517` to `0.527`. End-to-end IoU fell to `0.308` to `0.328`. Keeping FP32 sensitive ops (`fp32hp`) or skipping attention (`nomha`, 373 pairs) still scored `0.517` cosine and `0.323` to `0.342` IoU. ORT CPU checks showed `0.483` to `0.510` cosine on the ONNX graphs before TensorRT built them. We rejected INT8 PTQ and kept `trt_fp16`.
- **Autoregressive decoder bottleneck (`pipeline.json`)**: Vision TensorRT saves `5.0 ms` per frame (`12.69 ms` to `7.66 ms`), while 4-prompt beam-3 decoding takes `102.6 ms`. Meeting 30 fps (`33.3 ms`) requires a single-pass detector head or smaller vision backbone.
- **ONNX shape inference bug (`roofline.py`)**: Standard `onnx.shape_inference` left `1,258` symbolic `unk__*` dims on dynamic reshapes. Naive FLOP counting dropped from `1,490.37` to `3.64` GFLOPs (409x error). Adding an ONNX Runtime CPU shape fallback resolved every op (`0` skipped) and matched PyTorch `FlopCounterMode` (`1,490.37 GFLOPs`).
