# AnyFlow 2.0: 4-Step Text-to-Video with Wan2.1-T2V-14B (`integrations/anyflow/`)

## Overview

AnyFlow is a video diffusion distillation method from NVIDIA.
A teacher model such as Wan2.1-T2V-14B needs 50 classifier-free guidance steps.
Those 50 steps require 100 calls to the 14B network for one clip.
The AnyFlow 2.0 student makes the same clip in 4 calls.
The student learns jumps between two noise levels and a velocity curve inside each jump.
The authors released code and LoRA weights for Wan2.1-T2V-14B and MiniMax H3 33B.

This directory runs the Apache-2.0 Wan2.1 path from `AnyFlow2.0/demo.py`.
It excludes the MiniMax H3 models because their community license restricts territory and model-improvement use.
The scripts time each stage of the 4-step student against the 50-step teacher on identical prompts and seeds.
They also generate construction-site clips with a JSON manifest for synthetic perception streams.
The upstream code lives in the git submodule [`third_party/AnyFlow`](https://github.com/NVlabs/AnyFlow/tree/4574824f514fbd34db6e67e4e80ba52dd31e254c).
Our scripts only read that submodule.

| Part | Result | Evidence |
|---|---|---|
| Environment: Python 3.12, PyTorch 2.11.0+cu130, diffusers 0.42.1, 85 pins | Installs with uv. `install_env.sh check` passes. | [`requirements-anyflow.lock.txt`](requirements-anyflow.lock.txt) |
| 4-step student, 832 x 480, 81 frames | 17.29 s mean per clip on one H200 NVL. Repeat runs match bitwise in 8-bit frames. | [`results/repro_full.json`](results/repro_full.json), Slurm 26236124 |
| 50-step teacher, same prompts and seed | 357.13 s mean per clip across 100 network calls. | [`results/repro_full.json`](results/repro_full.json) |
| Speed-up | 20.7x for full generation, 23.2x for sampling alone. | [`results/repro_full.json`](results/repro_full.json) |
| Quality proxy (OpenCLIP ViT-H-14 text-video score) | Student 37.63 vs teacher 38.87 (mean of 4 prompts; delta -0.14 to -2.97). | [`results/repro_full.json`](results/repro_full.json) |
| Construction-site clips | 20 clips and manifest in 139 s on 4 GPUs, model load included. | Slurm 26236124, `$ANYFLOW_HOME/site_clips/full/manifest.json` |
| Batch-size pilot (1, 4, 8, 12 clips per call) | Peak throughput at batch 1 (831.1 clips/h/node). Batch 12 hits CUDA OOM at 115,565 MiB. | [`results/repro_batchpilot.json`](results/repro_batchpilot.json), Slurm 26236378 |
| GPU utilization (models loaded) | 94.1 % to 95.3 % in reproduction, 94.4 % to 99.9 % in site clips, 95.4 % to 96.6 % in batch pilot. | `results/repro_full.json`, `results/repro_batchpilot.json` |

| File | Purpose |
|---|---|
| [`install_env.sh`](install_env.sh) | Builds `$ANYFLOW_HOME/venv`, downloads pinned weights (`fetch`), checks the venv against the lock (`check`). |
| [`requirements-anyflow.in`](requirements-anyflow.in), [`requirements-anyflow.lock.txt`](requirements-anyflow.lock.txt) | Direct dependencies and 85 locked pins. |
| [`wan_anyflow.py`](wan_anyflow.py) | Loads the student and teacher pipelines. Times each stage with CUDA synchronization. |
| [`reproduce.py`](reproduce.py) | Runs one prompt and seed on one GPU: student 3 times, then teacher once. |
| [`clip_score.py`](clip_score.py) | Computes OpenCLIP ViT-H-14 text-video scores across 16 evenly spaced frames. |
| [`site_clips.py`](site_clips.py), [`site_prompts.json`](site_prompts.json) | Generates construction-site clips in shards or batches and validates the JSON manifest. |
| [`summarize.py`](summarize.py), [`timing.py`](timing.py) | Parses `ANYFLOW_TIME` lines, `nvidia-smi` CSVs, and host logs into one results JSON. |
| [`tests/test_anyflow_tools.py`](tests/test_anyflow_tools.py) | 23 CPU tests for timing, log parsers, prompt expansion, sharding, batching, and manifests. |
| [`results/`](results) | `repro_full.json` (81 frames), `repro_smoke.json` (17-frame pilot), `repro_batchpilot.json` (batch sweep). |
| [`../../slurms/anyflow_repro.sh`](../../slurms/anyflow_repro.sh) | Runs all stages on one multi-GPU node with one prompt, shard, or batch size per GPU. |

### Reproduction Settings

The Hugging Face Space `Enderfga/AnyFlow2` runs MiniMax H3 33B models.
This directory runs the Wan2.1 example from `AnyFlow2.0/demo.py` with `task=wan_t2v`.

| Setting | Space (MiniMax H3) | `demo.py`, Wan2.1 | Our run |
|---|---|---|---|
| Model | H3-T2VA-33B and H3-Ref2VA-33B with AnyFlow 2.0 LoRAs | Wan2.1-T2V-14B with AnyFlow 2.0 LoRA | Same as `demo.py` |
| Output | 1344 x 768, 124 frames, 24 fps, with audio | 832 x 480, 81 frames, 16 fps | Same as `demo.py` |
| Steps, guidance | 4, CFG-distilled | 4, guidance 1.0 | Same as `demo.py` |
| Scheduler | shift 12, final step size scale 0.5 (Ref2VA 0.6) | shift 10, final step size scale 0.3 | Same as `demo.py` |
| Seed | 1, CPU generator | 1, CPU generator | 1, CPU generator |
| Prompts | 3 T2V examples: golden retriever, jeep chase, koala at piano | Validation prompt 8 (jeep) | Prompts 3, 8, 30 (Space scenes) and 13 (tractor) |
| LoRA | Merged into base weights | Loaded as PEFT adapter | Merged into base weights |
| Teacher | None | None | `diffusers.WanPipeline` defaults: 50 steps, guidance 5.0 |

Prompts 3, 8, and 30 in `assets/validation/wan/eval_caption_t2v.json` match the three Space scenes.
The Space uses longer H3 captions for those scenes.

## Core Architecture

<p align="center">
  <img src="assets/flow_int-anyflow-architecture.png" alt="A prompt and a CPU seed go to the UMT5 text encoder (timer text_encoding). The student WanAnyFlow2 samples with 4 network calls and a 128-basis head; the teacher WanPipeline uses 50 CFG steps, that is 100 calls (timer sampling_step). Both decode with the shared Wan VAE (vae_decode). The MP4 writer saves the clip with its SHA-256 (postprocess, video_write). OpenCLIP ViT-H-14 scores 16 frames into clip_scores.json, site_clips.py merges the clips into manifest.json, and summarize.py writes results/repro_*.json." width="920">
</p>

*Read the top row from left to right. The lower row holds the teacher, which shares the encoder and the decoder, and the merge of the clips for the web page.*

| # | Stage of one clip | Calls of the 14B network | Timer name |
|---|---|---:|---|
| 1 | Encode the prompt with the UMT5 text encoder. | 0 | `text_encoding` |
| 2 | Draw initial noise with a CPU generator and the seed. | 0 | none |
| 3 | Student runs 4 flow-map steps. Teacher runs 50 CFG steps (100 calls). | 4 or 100 | `sampling_step` |
| 4 | Decode latents with the shared Wan VAE. | 0 | `vae_decode` |
| 5 | Post-process frames and encode the MP4 file. | 0 | `postprocess`, `video_write` |

The student time grid is `1000, 958.33, 866.67, 500`, then `0`.
Each student step computes `x_r = x_t - (t - r) u`.
The AnyFlow 2.0 curvature head builds `u` from 128 velocity bases.
Generation time equals `text_encoding + sampling_step + vae_decode`.
Model loading, post-processing, and MP4 encoding stay outside generation time.

Upstream code paths at commit `4574824`:

| Part | Code |
|---|---|
| Student pipeline | [`AnyFlow2.0/anyflow/pipelines/pipeline_wan_anyflow2.py`](https://github.com/NVlabs/AnyFlow/blob/4574824f514fbd34db6e67e4e80ba52dd31e254c/AnyFlow2.0/anyflow/pipelines/pipeline_wan_anyflow2.py) |
| Curvature head | [`AnyFlow2.0/anyflow/models/transformer_wan_anyflow2_model.py`](https://github.com/NVlabs/AnyFlow/blob/4574824f514fbd34db6e67e4e80ba52dd31e254c/AnyFlow2.0/anyflow/models/transformer_wan_anyflow2_model.py) |
| Scheduler | [`AnyFlow2.0/anyflow/schedulers/scheduling_flowmap_euler_discrete.py`](https://github.com/NVlabs/AnyFlow/blob/4574824f514fbd34db6e67e4e80ba52dd31e254c/AnyFlow2.0/anyflow/schedulers/scheduling_flowmap_euler_discrete.py) |
| Demo settings | [`AnyFlow2.0/demo.py`](https://github.com/NVlabs/AnyFlow/blob/4574824f514fbd34db6e67e4e80ba52dd31e254c/AnyFlow2.0/demo.py), function `inference_wan_t2v` |

## Prerequisites

| Item | Requirement |
|---|---|
| GPU | Ampere or newer GPU with at least 80 GB VRAM per process for bfloat16 14B models. |
| Disk | 85 GB for weights, 6 GB for `$ANYFLOW_HOME/venv`, and about 1 GB per run. |
| Tools | `git`, `pixi` (provides `uv`), and Slurm for `slurms/anyflow_repro.sh`. |
| Network | Needed only for `install_env.sh` and `install_env.sh fetch`. GPU jobs run with `HF_HUB_OFFLINE=1`. |
| Hugging Face token | Optional. None of the downloaded repositories require gating. |

### License Terms

| Item | License | Terms that apply here |
|---|---|---|
| AnyFlow code (`third_party/AnyFlow`) | Apache-2.0 | Read without modification. |
| `Wan-AI/Wan2.1-T2V-14B-Diffusers` | Apache-2.0 | Base model and 50-step teacher. |
| `dc-ai/AnyFlow2-LoRA-Collections` (Wan LoRA) | Apache-2.0 | 4-step student LoRA weights. |
| `laion/CLIP-ViT-H-14-laion2B-s32B-b79K` | MIT | Frame-level text-video quality proxy. |
| MiniMax H3 models of the Space | MiniMax H3 Community License | Excludes the EU, UK, Republic of Korea, and USA. Section V.3 forbids using outputs to improve other AI models. Excluded here. |

This directory uses only the first four items.
Generated clips follow the Apache-2.0 terms of Wan2.1 and the Wan LoRA.

## Quickstart

Run every block from the repository root.

1. Initialize the `third_party/AnyFlow` submodule:

```bash
git submodule update --init third_party/AnyFlow
```

2. Build the Python environment in `$ANYFLOW_HOME/venv`:

```bash
bash integrations/anyflow/install_env.sh
```

3. Fetch the pinned model weights (85 GB):

```bash
bash integrations/anyflow/install_env.sh fetch
```

4. Run the CPU test suite without a GPU:

```bash
pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/anyflow/tests
```

5. Validate the Slurm resource request without submitting a job:

```bash
tools/submit.sh --test-only slurms/anyflow_repro.sh
```

6. Run the 17-frame smoke pilot:

```bash
tools/submit.sh --time=0-01:00:00 --export=ALL,SMOKE=1 slurms/anyflow_repro.sh
```

7. Submit the full 81-frame reproduction and site-clip job:

```bash
tools/submit.sh slurms/anyflow_repro.sh
```

8. Submit the 4-GPU batch-size pilot for batch sizes 1, 4, 8, and 12:

```bash
tools/submit.sh --time=0-01:00:00 --export=ALL,RUN=batchpilot,STAGES="tests pilot summary" slurms/anyflow_repro.sh
```

9. Run one prompt on one GPU without Slurm:

```bash
source tools/env.sh
ANYFLOW_HOME="${ANYFLOW_HOME:-$IMV_DATA/anyflow}"
HF_HUB_OFFLINE=1 "$ANYFLOW_HOME/venv/bin/python" integrations/anyflow/reproduce.py \
  --models "$ANYFLOW_HOME/models" --prompt-index 8 --seed 1 --out "$ANYFLOW_HOME/runs/manual"
```

## API/Interface

### CLI Entry Points

| Script | Runtime | Purpose and key flags |
|---|---|---|
| `integrations/anyflow/install_env.sh` | bash + pixi | Modes: `install`, `check`, `fetch`, `lock`. Uses `ANYFLOW_HOME` (default `$IMV_DATA/anyflow`). |
| `integrations/anyflow/reproduce.py` | `$ANYFLOW_HOME/venv/bin/python` | Runs student and teacher for `--prompt-index`, `--seed`, `--student-runs`, `--num-frames`, `--teacher-steps`, `--out`. |
| `integrations/anyflow/clip_score.py` | `$ANYFLOW_HOME/venv/bin/python` | Scores every `run_*.json` video in `--run-dir` using `--clip-dir`. Writes `clip_scores.json`. |
| `integrations/anyflow/site_clips.py` | `$ANYFLOW_HOME/venv/bin/python` (`list` and `merge` work in repo pixi) | Subcommands: `list`, `generate` (`--shard`, `--num-shards`, `--batch-size`, `--limit`, `--seeds`), `merge`. |
| `integrations/anyflow/summarize.py` | stdlib (repo pixi or venv) | Reads `--run-dir` and optional `--site-dir`. Writes `results/repro_NAME.json` and prints summary tables. |
| `integrations/anyflow/timing.py` | stdlib module | Exports `StageTimer`, `parse_timing_log`, `summarize_run`, `speedup`, `parse_nvidia_smi_csv`, `parse_host_csv`. |
| `integrations/anyflow/wan_anyflow.py` | `$ANYFLOW_HOME/venv/bin/python` | Exports `load_student`, `load_teacher`, `generate`, `generate_batch`, `frames_sha256`, `write_video`, `memory_snapshot`. |

### Slurm Job Variables (`slurms/anyflow_repro.sh`)

| Variable | Default | Effect |
|---|---|---|
| `STAGES` | `tests repro clip site summary` | Space-separated stage list; add `pilot` for the batch-size sweep. |
| `PROMPTS` | `8 3 30 13` | Indices in `eval_caption_t2v.json`, distributed across node GPUs. |
| `SEED` | `1` | CPU generator seed for reproduction runs. |
| `STUDENT_RUNS` | `3` | Student runs per prompt; run 0 warms up CUDA kernels. |
| `NUM_FRAMES` | `81` | Frame count per clip (17 when `SMOKE=1`). |
| `TEACHER_STEPS` | empty (`50`) | Overrides `diffusers.WanPipeline` steps (2 when `SMOKE=1`). |
| `SITE_SEEDS`, `SITE_BATCH` | spec seeds (`1 2`), `1` | Seeds and batch size for `site_clips.py generate`. |
| `PILOT_BATCHES`, `PILOT_CLIPS`, `PILOT_SEEDS` | `1 4 8 12`, `24`, `1 2 3` | Batch sizes (one per GPU), clip cap, and seed pool for stage `pilot`. |
| `SMOKE`, `RUN` | `0`, `full` (`smoke` if `SMOKE=1`) | Selects smoke parameters and output suffix `results/repro_RUN.json`. |
| `ANYFLOW_HOME` | `$IMV_DATA/anyflow` | Storage root outside git for venv, weights, runs, and site clips. |

### Site Clips and Manifest Contract (`anyflow-site-clips/1`)

`site_clips.py` expands [`site_prompts.json`](site_prompts.json) in order: scene text, condition text, and camera text.

| Scenes | Conditions | Seeds | Clips |
|---|---|---|---:|
| `wheel_loader` (loads gravel into articulated dump truck), `mini_excavator` (moves soil between piles) | `dust`, `low_sun`, `overcast`, `night_work_lights`, `rain` | 1, 2 | 20 |

`--batch-size B` runs `B` clips in one pipeline call.
Each clip keeps its own CPU generator, so initial noise does not depend on `B`.
Clips live under `$ANYFLOW_HOME/site_clips/` and stay outside git.
The clips of the full run, with timing and CLIP scores, are public: [`anyflow-wan-student-teacher-clips`](https://huggingface.co/datasets/anatolicvs/anyflow-wan-student-teacher-clips/tree/71f719267f52749a40eff6ea93f34a433409bb49).
Perception code can use them as synthetic camera inputs to test detectors and trackers.
Model outputs remain test inputs, not evidence about real construction sites.

`manifest.json` defines the consumer contract.
Readers must check `format` first or call `site_clips.load_manifest(path, check_files=True)`.

| Key | Type | Meaning |
|---|---|---|
| `format` | string | Always `anyflow-site-clips/1`. |
| `generator.method` | string | `AnyFlow 2.0 flow-map student, 4 steps`. |
| `generator.code` | object | Upstream `repo` URL and pinned `commit` SHA. |
| `generator.base_model`, `generator.lora` | object | Hub `repo` and `revision`; LoRA also records `file`, `sha256`, and `merged`. |
| `generator.scheduler` | object | `class`, `shift`, and `final_step_size_scale`. |
| `generator.dtype`, `generator.torch`, `generator.diffusers` | string | Precision and runtime package versions. |
| `prompt_spec` | object | Spec file name and SHA-256 digest. |
| `clips[]` | list | Clip records sorted by `id`. |
| `clips[].id` | string | Lowercase identifier such as `wheel_loader__dust__s1`. |
| `clips[].file` | string | Relative MP4 file name in the manifest directory (no `..`, no absolute paths). |
| `clips[].scene`, `clips[].condition`, `clips[].prompt`, `clips[].seed` | string, string, string, int | Scene id, weather/light id, full prompt text, and integer seed. |
| `clips[].steps`, `clips[].guidance_scale` | int, float | `4` and `1.0`. |
| `clips[].height`, `clips[].width`, `clips[].num_frames`, `clips[].fps` | int | `480`, `832`, `81`, and `16` in the full run. |
| `clips[].sha256` | string | SHA-256 hash of the MP4 file. |
| `clips[].generation_seconds`, `clips[].wall_seconds`, `clips[].peak_allocated_mib` | float | Per-clip measurements (optional outside contract). |

## Verification

### Automated and Slurm Checks

| Check | Command | Result |
|---|---|---|
| CPU tests (repo pixi) | `pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/anyflow/tests` | 23 passed |
| CPU tests (AnyFlow venv) | `PYTHONNOUSERSITE=1 $ANYFLOW_HOME/venv/bin/python -m pytest -q -p no:cacheprovider integrations/anyflow/tests` | 23 passed |
| CPU CLI entry points | `summarize.py --help`, `site_clips.py list`, `clip_score.py --help`, `reproduce.py --help` | All exit 0 (20 prompt records from `list`) |
| Environment lock check | `bash integrations/anyflow/install_env.sh check` | torch 2.11.0+cu130, torchvision 0.26.0+cu130, diffusers 0.42.1, transformers 5.14.1, peft 0.20.0, accelerate 1.16.0, open_clip_torch 4.3.0, numpy 1.26.4 |
| LoRA SHA-256 | Compare local `AnyFlow2-Wan2.1-T2V-14B-4step.pt` against Hub LFS hash | `473b4b7f...2e72c9d8`, exact match |
| Student timesteps | `FlowMapDiscreteScheduler(shift=10.0, final_step_size_scale=0.3).set_timesteps(4)` | `[1000.0, 958.33, 866.67, 500.0]` |
| Smoke run (`SMOKE=1`) | 17 frames, 2 teacher steps, all stages | Slurm 26235871, 5 min 48 s, exit 0, 19 tests passed in job, [`results/repro_smoke.json`](results/repro_smoke.json) |
| Full reproduction run | `tools/submit.sh slurms/anyflow_repro.sh` | Slurm 26236124, 13 min 54 s, exit 0, 20 tests passed in job, [`results/repro_full.json`](results/repro_full.json) |
| Batch-size pilot | `STAGES="tests pilot summary"`, batches 1, 4, 8, 12 | Slurm 26236378, 8 min 11 s, exit 1 (batch 12 OOM at 115,565 MiB), 23 tests passed in job, [`results/repro_batchpilot.json`](results/repro_batchpilot.json) |
| Manifest verification | `site_clips.load_manifest(path, check_files=True)` on smoke and full manifests | Smoke: 10 clips match; Full: 20 clips match |

### Full Run: Time and Speed-up (Slurm 26236124)

Slurm 26236124 ran on 4 NVIDIA H200 NVL GPUs (143,771 MiB each) and 128 CPUs.
Total wall time was 13 min 54 s.
Each GPU ran one prompt with seed 1: student 3 times, then teacher once.
Student run 0 warmed up CUDA kernels (19.0 to 20.2 s).
Measured times average runs 1 and 2.
Both measured runs produced identical 8-bit frame hashes on all 4 prompts.
Student CLIP scores evaluate run 1.

| Prompt | Student (s) | Teacher (s) | Speed-up, generation | Speed-up, sampling | Student CLIP | Teacher CLIP |
|---|---:|---:|---:|---:|---:|---:|
| 3, golden retriever | 17.2 | 356.1 | 20.7 | 23.2 | 38.30 | 38.58 |
| 8, jeep (prompt of `demo.py`) | 17.3 | 356.8 | 20.6 | 23.2 | 38.51 | 38.65 |
| 13, tractor | 17.4 | 358.9 | 20.7 | 23.2 | 33.57 | 35.17 |
| 30, koala at the piano | 17.3 | 356.8 | 20.7 | 23.2 | 40.12 | 43.09 |

| Stage, mean of 4 prompts | Student | Teacher |
|---|---:|---:|
| Text encoding (s) | 0.03 | 0.06 |
| Network calls (NFE) | 4 | 100 |
| Sampling (s) | 15.29 | 355.11 |
| Seconds per network call | 3.82 | 3.55 |
| VAE decode (s) | 1.96 | 1.96 |
| Generation total (s) | 17.29 | 357.13 |

One student call takes about 8 % longer than one teacher call because it evaluates the 128-basis curvature head.
The 20.7x speed-up comes from 4 calls versus 100.

### Memory, Utilization and Throughput (Slurm 26236124)

Each reproduction process holds the student, teacher, text encoder, and VAE on one GPU (65,777 MiB after load).

| Measure | Reproduction stage (4 prompts) | Site-clip stage (20 clips, batch 1) |
|---|---:|---:|
| Peak allocated by PyTorch, one GPU (MiB) | 76,116 (student), 70,348 (teacher) | 48,806 (student only) |
| Peak used, `nvidia-smi`, one GPU (MiB) | 78,821 (54.8 %) | 51,427 (35.8 %) |
| Mean GPU utilization, whole stage | 58.4 % to 59.2 % | 61.6 % to 68.6 % |
| Mean GPU utilization, models loaded | 94.1 % to 95.3 % | 94.4 % to 99.9 % |
| Peak host RAM (GiB) | 209.6 of 1,510.4 | 173.3 of 1,510.4 |
| Mean 1-minute host load | 10.6 | 9.8 |
| Wall time of stage (s) | 683 | 139 |

Computed 4-GPU node throughput from Slurm 26236124:

| Case | Clips per hour |
|---|---:|
| Student, generation time only (`4 * 3600 / 17.29`) | 833 |
| Teacher, generation time only (`4 * 3600 / 357.13`) | 40 |
| Site-clip stage measured, model load included (`20 * 3600 / 139`) | 518 |

### Batch-Size Pilot (Slurm 26236378)

Slurm 26236378 tested batch sizes 1, 4, 8, and 12 in parallel across 4 H200 NVL GPUs.
Each GPU targeted 24 clips at 81 frames and 832 x 480 resolution.
Batch 0 warmed up kernels and stays outside throughput averages.
The job exited with code 1 because GPU 3 hit CUDA out-of-memory at batch size 12 during batch 0.
Host stats across 97 samples: 128 CPUs, mean load 12.7 (max 60.8), peak RAM 213.6 of 1,510.4 GiB.

| Batch size | GPU | Timed clips | Seconds per clip | Clips/h (1 GPU) | Clips/h (4 GPUs) | PyTorch peak (MiB) | `nvidia-smi` peak (MiB) | Loaded GPU util |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0 | 23 | 17.33 | 207.8 | 831.1 | 48,806 | 51,427 (35.8 %) | 95.4 % |
| 4 | 1 | 20 | 17.60 | 204.5 | 818.2 | 79,630 | 88,007 (61.2 %) | 96.5 % |
| 8 | 2 | 16 | 17.76 | 202.7 | 811.0 | 120,728 | 136,787 (95.1 %) | 96.6 % |
| 12 | 3 | 0 (OOM) | n/a | n/a | n/a | 115,565 (at OOM) | 47,167 (32.8 %, 5 s poll) | n/a |

One 81-frame Wan2.1-T2V-14B clip already saturates the H200 NVL compute engine at batch 1 (95.4 % loaded utilization).
Batch sizes 4 and 8 raise VRAM to 61.2 % and 95.1 %.
Meanwhile, node throughput drops slightly from 831.1 to 811.0 clips/h.
Therefore `SITE_BATCH=1` remains the optimal default.

### Quality Proxy (CLIP Text-Video Score)

`clip_score.py` takes 16 evenly spaced frames and computes 100 times the mean OpenCLIP ViT-H-14 cosine similarity.

| Measure | Student | Teacher |
|---|---:|---:|
| Mean of 4 prompts | 37.63 | 38.87 |
| Student minus teacher (prompts 3, 8, 13, 30) | -0.27, -0.14, -1.60, -2.97 | |

CLIP truncates text at 77 tokens and evaluates each frame independently without motion or physics cues.
This proxy compares student against teacher on identical prompts and seeds; it does not replace VBench.
Our teacher uses `diffusers.WanPipeline` defaults without the Wan negative prompt or skip-layer guidance from training.

### Sources

| Source | Use |
|---|---|
| Gu et al., "AnyFlow: Any-Step Video Diffusion Model with On-Policy Flow Map Distillation", [arXiv 2605.13724](https://arxiv.org/abs/2605.13724) | Method 1.0 |
| Gu et al., "AnyFlow 2.0: Large-Scale Video Diffusion Distillation with Distributional Trajectory Regression", [arXiv 2612.05524](https://arxiv.org/abs/2612.05524) | Method 2.0, paper results |
| <https://github.com/NVlabs/AnyFlow> at `4574824` | Official code and `demo.py` settings |
| <https://huggingface.co/spaces/Enderfga/AnyFlow2> at `598847f` | Space settings and example prompts |
| <https://huggingface.co/Wan-AI/Wan2.1-T2V-14B-Diffusers> at `38ec498` | Base model and 50-step teacher |
| <https://huggingface.co/dc-ai/AnyFlow2-LoRA-Collections> at `273d88c` | 4-step student LoRA |
| <https://huggingface.co/laion/CLIP-ViT-H-14-laion2B-s32B-b79K> at `1c2b849` | OpenCLIP ViT-H-14 proxy model |
