# Policy API for construction machines

## Overview

This project presents my computer vision work on one problem.
A camera watches a construction machine, and a served model gives the next step.
The work starts from my [Colab prototype](https://colab.research.google.com/drive/1nyxxi1sFW2KaBBU-9IfQK8Q5MW28AbS9) and ends as a measured system.

The notebook [`demo.ipynb`](demo.ipynb) is the walk-through.
It goes through the system in order: detection, fine-tuning with LoRA, evaluation, geometry, the action model and serving.
Each section says what I chose and why, runs the code on site video and shows the result.
The stored notebook holds the outputs of a run on 4 x NVIDIA H200 NVL.
The two videos carry no license. The stored figures show the boxes on a gray canvas and hold no video pixel.
`FRAMES=1` runs the same notebook with the frames in each figure and stores it as `demo_with_frames.ipynb` (Quickstart step 4).
[`kaggle/demo_kaggle.ipynb`](kaggle/demo_kaggle.ipynb) holds sections 1 to 5 for one GPU, without the action model.

A camera stream replays frames at 30 frames/s and queries a served vision-language policy.
Each response returns one work-cycle phase, four object boxes, and one next target pixel.
The geometry module projects that target pixel onto a flat ground plane.
No command reaches a physical machine, and no real robot runs in this folder.

The project has five parts:

| Part | Focus | Key verified result |
|---|---|---|
| Walk-through ([`demo.ipynb`](demo.ipynb)) | Each step of the system in order, each with a measurement; FLUX 3 Action behind an API | See [Notebooks](#notebooks) |
| Core (`integrations/policy_api/`) | Teacher-student distillation, DL sweeps, Ray Serve + vLLM | Load test with replayed clips: 41 / 80 / 110 answers per second on 1 / 2 / 4 GPUs; student LoRA IoU 0.64 to 0.65 |
| Computer vision ([`cv/README.md`](cv/README.md)) | Calibration degeneracy, error budget, dust matching | Pitch drives 90.4 % of the ground variance at the image center; machine masking lifts SIFT inliers to 81.2 % |
| Edge inference ([`edge/README.md`](edge/README.md)) | ONNX, TensorRT 11.5, INT8 PTQ failure, roofline | `trt_fp16` runs 7.66 ms at batch 1 (7.6x over FP32) with 0.9998 box IoU |
| ROS 2 pipeline ([`ros2/README.md`](ros2/README.md)) | 4-process DDS pipeline, QoS, executor x GIL, GPU TRT | `best_effort` depth 1 cuts stale stops from 91.3 % to 0.0 % under 3x overload |

## Core Architecture

![System pipeline of the policy API](figures/system.png)

### Term table

| Term | Meaning in this folder |
|---|---|
| Clip | Two frames separated by 1.0 s from the same camera shot |
| Teacher | `Qwen/Qwen3.5-397B-A17B-FP8` labeling training clips under guided JSON decoding |
| Student | `Qwen/Qwen3-VL-2B-Instruct` with a LoRA adapter serving live clips |
| Reference | Test labels in `reference/labels.json` (122 clips, 35 with boxes). A general multimodal language model set them from the frames in one pass. No person checked them. |
| Automatic labels | Teacher boxes of all 480 sampled frames in `reference/auto_labels.json`: the training examples of the notebooks |
| Replica | One Ray Serve actor running one vLLM engine on one GPU |
| Decision age | Time from capture of the newest completed clip to the current control tick |

### Data sources and splits

The default run downloads two public videos from the Physical Intelligence API beta post (2026-10-13).
`fetch.py` verifies each file with SHA-256 and never commits frames to git.
An optional third site video ([YouTube `Qxo5OFgVT4M`](https://www.youtube.com/watch?v=Qxo5OFgVT4M), Earth Work KH) tests the `bulldozer` schema via `sources.py`.
Users supply that copyrighted video locally and never commit video or frames to git.

| Source | Machine | Resolution and rate | Clips (train / gap / test) | Work-cycle phases |
|---|---|---|---|---|
| `loader` | `wheel_loader` | 1280 x 720, 30.0 fps | 297 total across both default videos (train), 10 gap, 173 test | `approach_pile`, `scoop`, `reverse`, `approach_truck`, `dump`, `return` |
| `excavator` | `excavator` | 1920 x 1080, 30.0 fps | Split by contiguous end-of-video blocks with 1.0 s gap | `dig`, `swing_loaded`, `dump`, `swing_back` |
| `bulldozer` (optional) | `bulldozer` | 1280 x 720, 59.94 fps (60.01 s clip) | 195 train, 5 gap, 101 test (5 shots, 4 cuts) | `approach_pile`, `push`, `spread`, `reverse` |

PyAV decoding stays on camera pace on CPU (`results/quality.json`, `results/bulldozer_site.json`).
Median lateness is 0.05 ms (p99 0.06 ms) across `loader`, `excavator`, and `bulldozer`.

### Geometry and prototype fixes

This folder started from an earlier [Colab Florence-2 prototype](https://colab.research.google.com/drive/1nyxxi1sFW2KaBBU-9IfQK8Q5MW28AbS9).
Code inspection and unit tests found five defects in that prototype.

| Prototype defect | Fix in this folder | Verified evidence |
|---|---|---|
| `pixel_to_world` used `s = -h / Yc` | Correct ray-plane intersection `X = h * xn / D`, `Y = h * N / D` | Pixel `(960, 600)` maps to `(1.21, 1.65)` m, not `(-1.21, -1.65)` m |
| 30 deg pitch with `f = 640` px puts horizon at row `-9.5` | Enforce horizon check (`max_pitch_deg = 29.36 deg` for 1280 x 720) | Videos show sky; uncalibrated ground distances stay assumed only |
| Projected bounding-box center onto ground | Project bottom-center `( (x0 + x1) / 2, y1 )` in `schema.plan` | Box centers overestimate loader range by 40.0 % (`cv/README.md`) |
| Free-text action prompt echoed instructions | Enforce strict JSON schema in `schema.py` via vLLM guided decoding | 0 parse errors across all teacher and student evaluations |
| Florence-2 LoRA trained on raw pixels and prompt tokens | Quantize boxes to `0..999` `<loc_k>` tokens and mask prompt labels | Mean box IoU rises from 0.11 (`pixels`) and 0.64 (`prototype`) to 0.78 (`fixed`) |

The camera has focal length $`f`$, height $`h`$ above the ground and downward pitch $`\theta`$.
A pixel first becomes a ray. The pitch then turns the ray into a downward part and a forward part.

```math
x_n = \frac{\textcolor{#168874}{u} - c_x}{\textcolor{#7d6cc4}{f}}, \quad y_n = \frac{\textcolor{#168874}{v} - c_y}{\textcolor{#7d6cc4}{f}}, \quad \textcolor{#3078db}{D} = \sin\textcolor{#7d6cc4}{\theta} + y_n \cos\textcolor{#7d6cc4}{\theta}, \quad \textcolor{#3078db}{N} = \cos\textcolor{#7d6cc4}{\theta} - y_n \sin\textcolor{#7d6cc4}{\theta}
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{u,\ v} &\quad \textcolor{#168874}{\textbf{pixel}\text{: column and row of the target}}
\\ \textcolor{#7d6cc4}{f} &\quad \textcolor{#7d6cc4}{\textbf{focal length}\text{: pixels for one unit of slope}}
\\ \textcolor{#3078db}{D} &\quad \textcolor{#3078db}{\textbf{downward part}\text{: how fast the ray drops}}
\\ \textcolor{#7d6cc4}{\theta} &\quad \textcolor{#7d6cc4}{\textbf{pitch}\text{: how far the camera looks down}}
\\ \textcolor{#3078db}{N} &\quad \textcolor{#3078db}{\textbf{forward part}\text{: how fast the ray moves ahead}}
\end{aligned}
```

The ray meets the flat ground after a drop of $`h`$. A row above the horizon row never meets the ground.

```math
\textcolor{#3078db}{X} = \textcolor{#7d6cc4}{h}\,\frac{x_n}{D}, \quad \textcolor{#3078db}{Y} = \textcolor{#7d6cc4}{h}\,\frac{N}{D}, \quad \textcolor{#7d6cc4}{v_{\text{horizon}}} = c_y - f \tan\theta
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{X} &\quad \textcolor{#3078db}{\textbf{side position}\text{: ground point left or right of the camera}}
\\ \textcolor{#7d6cc4}{h} &\quad \textcolor{#7d6cc4}{\textbf{camera height}\text{: sets the scale of both distances}}
\\ \textcolor{#3078db}{Y} &\quad \textcolor{#3078db}{\textbf{forward distance}\text{: ground point ahead of the camera}}
\\ \textcolor{#7d6cc4}{v_{\text{horizon}}} &\quad \textcolor{#7d6cc4}{\textbf{horizon row}\text{: no ground point above this row}}
\end{aligned}
```

![Ground-plane sensitivity under assumed camera parameters](figures/geometry.png)

### Serving and freshness control

Ray Serve places one vLLM replica on each GPU (`serve.py`).
Each stream in `client.py` sends clips at 2.0 clips/s with a 500 ms deadline.
Freshness-first admission keeps at most one request in flight per stream (`freshness.py`).
When a newer clip arrives while one clip waits, the slot overwrites the stale clip.
Late answers for an older frame never overwrite a newer answer.

## Prerequisites

- Repository root as current working directory.
- Python 3.12.16 environment from `install_env.sh` or the pinned vLLM container (`vllm/vllm-openai:v0.35.0-x86_64`) with `install_overlay.sh`.
- `install_env.sh` builds the environment with uv from the hash-pinned `env/requirements.lock.txt`. Each command below starts Python with `uv run`. pixi provides uv.
- For GPU labeling, training, and 4-replica serving: 4 x NVIDIA H200 NVL GPUs (141 GB each).
- For CPU tests and figure regeneration: no GPU required.

Pinned models in `pins.py` (all permissive licenses, pinned by exact commit SHA):

| Role | Repository | Revision | License | Size |
|---|---|---|---|---|
| Teacher | `Qwen/Qwen3.5-397B-A17B-FP8` | `ea5b4f81096f3901c91dea97f81324302495781d` | Apache-2.0 | 406.2 GB |
| Student | `Qwen/Qwen3-VL-2B-Instruct` | `89644892e4d85e24eaac8bacfd4f463576704203` | Apache-2.0 | 4.27 GB |
| Baseline | `florence-community/Florence-2-large` | `4271c66b88cdbc05735372ec13b2360108de5317` | MIT | 1.56 GB |

## Quickstart

Run all commands from the repository root.

1. Load repository paths and verify the data directory.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export POLICY_API_ROOT="${POLICY_API_ROOT:-$IMV_DATA/policy_api}"
```

2. Run the CPU test suite (87 tests, offline).

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export POLICY_API_ROOT="${POLICY_API_ROOT:-$IMV_DATA/policy_api}"
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 MPLBACKEND=Agg PYTHONPATH="$PWD" \
  pixi exec --spec uv uv run --no-project --python "$POLICY_API_ROOT/venv/bin/python" \
  python -m pytest -q integrations/policy_api/tests
```

3. Regenerate all figures and print result tables from committed JSON files.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export POLICY_API_ROOT="${POLICY_API_ROOT:-$IMV_DATA/policy_api}"
run() { MPLBACKEND=Agg PYTHONPATH="$PWD" pixi exec --spec uv uv run --no-project --python "$POLICY_API_ROOT/venv/bin/python" python "$@"; }
run -m integrations.policy_api.report system
run -m integrations.policy_api.report figures
run -m integrations.policy_api.report tables
```

4. Execute the notebooks on a GPU node. The job stores each notebook with its outputs.

```bash
bash sbatch slurms/policy_api_notebook.sh
bash sbatch --export=ALL,NOTEBOOK=kaggle slurms/policy_api_notebook.sh
bash sbatch --export=ALL,FRAMES=1 slurms/policy_api_notebook.sh
```

The third command shows the video frames in each figure. It stores that notebook as `demo_with_frames.ipynb` beside `demo.ipynb`. Git ignores that file.

5. Run the GPU pipelines through the Slurm scripts in `slurms/`.

```bash
bash sbatch slurms/policy_api_fetch.sh
bash sbatch slurms/policy_api_pipeline.sh
bash sbatch slurms/policy_api_dl.sh
bash sbatch slurms/policy_api_bench.sh
bash sbatch slurms/policy_api_flux_gpus.sh
```

6. Measure another GPU type. The job leaves the stored notebook as it is and adds one file to `results/gpu_runs/`.

```bash
bash sbatch --constraint=H100 --export=ALL,NOTEBOOK=kaggle,KEEP=0 slurms/policy_api_notebook.sh
bash sbatch --constraint=H100 slurms/policy_api_flux_gpus.sh
```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../mlflow_tracking/README.md) turns them into curves and versions. The experiment is `policy_api`. Read `eval/held_out_loss` first and compare it with `eval/train_loss`. A growing gap means that the adapter learns the training clips by heart.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match policy_api/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions qwen3-vl-2b-construction-policy-lora    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

### Core Python modules

| Module | CLI or public entry point | Role |
|---|---|---|
| `pins.py` | Constants (`VIDEOS`, `MODELS`, `PHASES`, `TEST_BLOCKS`) | Pins dataset hashes, model revisions, and splits |
| `sources.py` | `default_sources()`, `load_sources(path)` | Loads default videos or custom `sources.json` clips |
| `fetch.py` | `python -m integrations.policy_api.fetch` | Downloads pinned videos and verifies SHA-256 digests |
| `frames.py` | `python -m integrations.policy_api.frames` | Detects shot cuts, builds clips, and measures decode pace |
| `schema.py` | `parse(raw, machine)`, `plan(answer, machine)`, `json_schema(machine)` | Validates structured JSON and computes bottom-center targets |
| `geometry.py` | `pixel_to_ground(cam, u, v)`, `jacobian(cam, u, v)` | Projects pixels to flat ground and computes sensitivity |
| `freshness.py` | `LatestSlot`, `decision_age(...)` | Enforces latest-frame admission and measures decision age |
| `label.py` | `python -m integrations.policy_api.label` | Runs teacher auto-labeling and vLLM student evaluation |
| `finetune.py` | `python -m integrations.policy_api.finetune` | Trains `Qwen3-VL-2B` LoRA adapters with shot-level validation |
| `florence.py` | `python -m integrations.policy_api.florence` | Evaluates and fine-tunes `Florence-2-large` detection baselines |
| `dl.py` | `python -m integrations.policy_api.dl` | Runs the 16-run ablation study and GPU memory probes |
| `serve.py` | `python -m integrations.policy_api.serve` | Deploys Ray Serve vLLM replicas (`POST /remote/infer`) |
| `client.py` | `python -m integrations.policy_api.client` | Drives multi-stream camera replay (`--policy fresh\|queue`) |
| `bench.py` | `python -m integrations.policy_api.bench` | Runs latency, scaling, SIGKILL crash, netem, and overload tests |
| `report.py` | `python -m integrations.policy_api.report [system\|geometry\|figures\|tables]` | Writes `geometry.json`, PNG/SVG figures, and tables |

### Notebooks

| Notebook | Content | Run |
|---|---|---|
| [`demo.ipynb`](demo.ipynb) | Sections 1 to 5: detection, LoRA fine-tuning, quality and latency, pixel to ground, FLUX 3 Action behind an API. Sections 6 and 7: Ray Serve with vLLM, operational evidence | `slurms/policy_api_notebook.sh` on a node with 4 GPUs |
| [`kaggle/demo_kaggle.ipynb`](kaggle/demo_kaggle.ipynb) | Sections 1 to 5 on one GPU; downloads the videos and the model | `NOTEBOOK=kaggle`, or a Kaggle GPU session with the two label files as a dataset |

Each notebook defines its functions one time.
Sections 1 to 4 and the planner of section 5 need no module of this folder.
The action model of section 5 calls `vla/flux3_action/`.
Sections 6 and 7 of `demo.ipynb` call `serve.py`, `client.py` and `analysis.py`.

### HTTP serving contract

`serve.py` exposes `POST /remote/infer` (and optional `/local/infer` fallback) on port `8000`.
A request is JSON with `machine`, `capture_ts` (capture time in seconds) and `images`.
`images` holds two base64 JPEG frames, the older frame first.
A response returns `status`, the validated `answer` (`phase` and four boxes), the planner `target` and the server timing `server_ms`.

## Verification

### Automated test suite

All 87 CPU tests pass offline (`pytest -q integrations/policy_api/tests`, command in Quickstart step 2).
Test files cover `test_analysis_florence.py`, `test_dl.py`, `test_frames_sources.py`, `test_freshness.py`, `test_geometry.py`, `test_schema.py`, and `test_stats.py`.
Both `Qwen3.5-397B` and `Qwen3-VL-2B` pass the coordinate-system probe as `relative_0_1000` (mean errors `1.95` and `8.55` in `0..1000` units).

### Quality against reference and teacher (`results/quality.json`)

Test split covers 173 clips (108 reference phases, 114 reference boxes across 35 frames).
Intervals report 95 % Wilson intervals for shares and bootstrap intervals for means.

| Model | Ref phase accuracy | Ref mean box IoU | Ref target object | Throughput (clips/s) | Parse errors |
|---|---|---|---|---|---|
| `teacher` (397B FP8) | 0.52 [0.43, 0.61] | 0.67 [0.62, 0.71] | 0.64 [0.46, 0.79] | 10.8 | 0 |
| `florence` (zero-shot) | n/a | 0.60 [0.53, 0.67] | n/a | 12.4 | 0 |
| `florence_lora` (`fixed`) | n/a | 0.78 [0.73, 0.83] | n/a | 12.7 | 0 |
| `student_base` (2B, 640x360) | 0.09 [0.05, 0.16] | 0.00 [0.00, 0.00] | 0.57 [0.39, 0.73] | 49.9 | 0 |
| `student_lora0` (seed 0) | 0.39 [0.30, 0.48] | 0.64 [0.60, 0.68] | 0.54 [0.36, 0.70] | 35.8 | 0 |
| `student_lora1` (seed 1) | 0.42 [0.33, 0.51] | 0.65 [0.60, 0.69] | 0.54 [0.36, 0.70] | 36.1 | 0 |
| `student_lora2` (seed 2) | 0.38 [0.29, 0.47] | 0.64 [0.59, 0.68] | 0.57 [0.39, 0.73] | 36.2 | 0 |
| `student_lora0_320` (320x180) | 0.31 [0.23, 0.41] | 0.52 [0.47, 0.57] | 0.61 [0.42, 0.76] | 49.8 | 0 |

![Phase accuracy and box IoU against reference labels](figures/quality.png)

On `bulldozer` (`results/bulldozer_site.json`, 101 test clips, 0 reference labels), all three LoRA seeds match 0.99 [0.95, 1.00] teacher phases.
They reach 0.64 to 0.65 box IoU against the teacher at 29.9 to 30.2 clips/s with 0 parse errors.
The zero-shot student reaches 0.01 phase agreement and 0.00 box IoU at 42.1 clips/s.
`student_lora0_320` reaches 0.99 phase agreement and 0.54 box IoU at 39.1 clips/s.

The trained adapters are public under Apache-2.0. The training videos carry no license, and no frame is in the repositories.

| Adapter | Hugging Face | Kaggle |
|---|---|---|
| Student, seeds 0 to 2 | [qwen3-vl-2b-construction-policy-lora](https://huggingface.co/anatolicvs/qwen3-vl-2b-construction-policy-lora) | [copy](https://www.kaggle.com/models/aytacozkan/qwen3-vl-2b-construction-policy-lora) |
| Florence-2 | [florence-2-construction-boxes-lora](https://huggingface.co/anatolicvs/florence-2-construction-boxes-lora) | [copy](https://www.kaggle.com/models/aytacozkan/florence-2-construction-boxes-lora) |

`python -m integrations.policy_api.hub check --out hub_check.json` downloads them and measures them on the test clips.
With transformers instead of vLLM, the box IoU is 0.64, 0.65 and 0.64 for the three seeds and 0.78 for Florence-2.

### Fine-tuning study (`results/dl.json`)

The DL study holds out whole shots (`loader` shot 3 and `excavator` shot 1, 59 clips) from 238 training clips.
All three seeds reach lowest validation loss at epoch 5 (`0.697` to `0.713`).
By epoch 12, validation loss rises to `0.792` to `0.807`.
Inference engines (`vLLM` and PyTorch transformers) agree on 16/16 validation phases with 0.956 to 0.976 mean box IoU.

| Sweep factor | Setting | Best epoch | Best val loss | Best val IoU | Peak GPU mem (GiB) |
|---|---|---|---|---|---|
| Baseline (3 seeds) | `ex=238`, `r=16`, `lr=2e-4` | 5 | 0.697 to 0.713 | 0.60 to 0.63 | 29.1 |
| Data size | `ex=24` / `60` / `119` | 11 / 7 / 5 | 0.830 / 0.794 / 0.749 | 0.54 / 0.59 / 0.63 | 29.0 to 29.1 |
| LoRA rank | `r=2` / `8` / `64` | 11 / 6 / 3 | 0.732 / 0.707 / 0.686 | 0.61 / 0.63 / 0.63 | 28.9 / 29.0 / 29.9 |
| Learning rate | `2e-5` / `1e-3` / `5e-3` | 11 / 3 / 12 | 0.806 / 0.732 / 2.167 | 0.57 / 0.63 / 0.00 | 29.1 |
| Memory probe | `mb8` / `mb8+ckpt` / `mb32+ckpt` | n/a | n/a | 18.0 / 13.5 / 14.9 samp/s | 47.0 / 16.7 / 53.8 |

![Student training and held-out validation curves](figures/dl_curves.png)

![One-factor sweeps over data size, LoRA rank, and learning rate](figures/dl_sweeps.png)

![Florence-2 target encoding comparison on test clips](figures/dl_florence_targets.png)

### Serving benchmarks (`results/serving.json`)

Single-stream serving (`replicas=1`, 120 clips, 2.0 clips/s) achieves p50 280 ms, p95 337 ms, and cold start 34.1 s.

Each stream replays recorded clips. It stands for one camera; the test uses no camera.

| Replicas | Cold start (s) | Replayed streams in real time (<= 500 ms p95) | Peak throughput (answers/s) | Peak per GPU (answers/s) |
|---|---|---|---|---|
| 1 | 35.1 | 8 (p95 424 ms, 16.0 ans/s) | 40.6 (at 32 streams) | 40.6 |
| 2 | 32.1 | 16 (p95 494 ms, 32.0 ans/s) | 80.3 (at 64 streams) | 40.2 |
| 4 | 37.2 | 24 (p95 466 ms, 48.0 ans/s) | 110.0 (at 64 streams) | 27.5 |

![Serving latency and throughput scaling across 1, 2, and 4 GPU replicas](figures/serving_scale.png)

| Stress test | Setup | Key measured outcome |
|---|---|---|
| Replica crash (`SIGKILL`) | 4 replicas, 32 streams, kill at 30.1 s | 8 in-flight HTTP 500 at kill; 0 failures sent after kill; detected in 0.7 s; replacement ready in 29.9 s |
| Network delay (`netem`) | 3 remote replicas, 16 streams, local 320x180 fallback | At 300 ms RTT, p95 decision age is 1,500 ms remote-only vs 500 ms with fallback (99.4 % local) |
| Overload (128 streams) | `queue` (FIFO) vs `fresh` (drop stale) | `queue`: p95 latency 2,443 ms (max 4,273 ms), p95 age 2,500 ms. `fresh`: p95 latency 1,365 ms, p95 age 2,000 ms |

![Serving recovery after SIGKILL to one of four replicas](figures/serving_kill.png)

![Decision age under emulated RTT with and without local fallback](figures/serving_netem.png)

![Peak latency per second under 128-stream overload: FIFO queue vs freshness-first](figures/serving_overload.png)

### Choices and their measurements

| Choice | Measurement | Source |
|---|---|---|
| Boxes for Florence-2 as `<loc_k>` tokens with `k` from 0 to 999, and no loss on the prompt | Reference IoU `0.78 [0.73, 0.83]`. The encoding of the prototype (raw pixels and a loss on the prompt) gives `0.64`. Raw pixels alone give `0.11`: 238 of 4,092 coordinates lie above bin 999. | `results/dl.json` |
| Learning rate `2e-4` for the student LoRA, best epoch by the loss on a held-out shot | All three seeds have their best epoch at 5. With `5e-3` the student does not learn: held-out loss `2.167`, phase accuracy `0.00`, IoU `0.00`. | `results/dl.json` |
| Number of replicas | 1 replica gives `40.6` answers/s, 2 give `80.3`, 4 give `110.0` (`27.5` per GPU). The KV cache of a replica stays below 1.2 %. With 4 replicas and 32 streams, the p95 latency is `508 ms`, 8 ms over the `500 ms` limit. | `results/serving.json` |
| Drop stale frames under overload (128 streams) | The p95 latency is `1,365 ms`, 44 % lower than with a queue. The p95 decision age falls from `2,500 ms` to `2,000 ms`. The queue answers every clip, but its latency rises to `4,273 ms`. | `results/serving.json` |
