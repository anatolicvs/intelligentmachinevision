# Diffusion Policy on PushT with LeRobot 0.7 (`imitation_learning/diffusion_pusht_rerun/lerobot07/`)

This folder trains and evaluates the PushT diffusion policy of [the fork lesson](../README.md) with LeRobot 0.7.0.
It keeps the recipe of the July 2024 fork and runs multiple training seeds on every GPU of a node.
Four 1,000-step pilots verified the pipeline, decoder fix, packing throughput, and storage use.
The full run then trained 26 seeds for 20,000 steps each (Slurm job `26245194`).
The 26 policies reach 33.1 % [31.6, 34.5] success on 500 episodes for each seed.
The fork run reached 33.8 % with one seed, so the LeRobot 0.7 port repeats the fork result.

## Overview

### Summary

| Item | Value |
|---|---|
| LeRobot | 0.7.0 from PyPI (`lerobot[pusht,diffusion,training]`). Lock [`env/uv.lock`](env/uv.lock) pins 121 packages (`exclude-newer` 2026-12-10). |
| Versions | Python 3.12.16, PyTorch 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26), gym-pusht 0.1.8, gymnasium 1.4.0, pymunk 6.11.1. Also diffusers 0.39.0, accelerate 1.16.0, PyAV 15.1.0, TensorBoard 2.22.0. |
| Data set | [`lerobot/pusht`][pusht-v30], tag `v3.0`, commit `b1c3ecb`. `CODEBASE_VERSION = "v3.0"` (`datasets/dataset_metadata.py` L64). 206 episodes, 25,650 frames, 6 SHA-256-pinned files. |
| Published policy | [`lerobot/diffusion_pusht`][ref-main], branch `main`, commit `046fc28` (processor format). Model card: 200,000 steps, 65.4 % [61.1, 69.4] on 500 episodes. |
| Recipe | [`pins07.py`](pins07.py) `RECIPE` matches `diffusion.yaml` of the fork (commit `4e3c0ef`). Learnable parameters: 262,709,026, equal to the fork run. |
| Pilots | Slurm `26235822`, `26236144`, `26236306`, and `26236569`: 1,000 steps on 4 NVIDIA H200 NVL GPUs, 100 evaluation episodes per policy. |
| Full run | Slurm `26245194`: 26 seeds, 20,000 steps per seed, 13 runs on each of 2 NVIDIA H100 NVL GPUs. 500 evaluation episodes per policy (seeds 100000 to 100499). |
| Result | 26 seeds: 33.1 % [31.6, 34.5] success. Published policy in the same evaluation: 63.6 % [59.3, 67.7]. Source: [`results/summary.json`](results/summary.json). |
| Tests | [`tests/test_lerobot07.py`](tests/test_lerobot07.py): 87 CPU tests pass in the lesson environment. |

<p align="center">
  <img src="assets/flow_il-lerobot07-pipeline.png" alt="install_env.sh runs uv sync --frozen and writes ENV_MANIFEST.json. fetch07.py gets the dataset v3.0 and the published main policy, checks SHA-256 and writes FETCH_MANIFEST.json. The check stage tests the manifests and the dataset hashes and runs 87 pytest checks. The train stage (pool07.py calls run07.py) puts NSEEDS runs across all GPUs, with one AV1 thread and no optimizer save. The eval stage (eval07.py) runs lerobot-eval shards across the GPUs over seeds 100000 to 100499 and merges them. report07.py writes summary.json, 3 figures and 1 video." width="920">
</p>

*Read from left to right: each tile is one stage of the job, from the locked environment to the report.*

### Differences from the fork run

Each LeRobot 0.7.0 line number points to the PyPI wheel.
The test `test_cited_lines_of_lerobot_0_7` verifies every line.

| Item | Fork run (July 2024) | LeRobot 0.7 run | Effect |
|---|---|---|---|
| Data format | v1.5 (`c1df3ab`): 206 H.264 files, `yuv444p`. | v3.0 (`b1c3ecb`): 1 AV1 file (`libdav1d`), `yuv420p`. | Episode 0 (161 frames) differs by 0.81 mean, 14 p99, 181 max of 255. |
| Image normalization | Mean 0.5, standard deviation 0.5 ([`diffusion.yaml` L10-L14][cfg-stats]). | ImageNet mean and standard deviation (`use_imagenet_stats=True`, `configs/default.py` L49, `datasets/factory.py` L215). | Different input scale. Both runs train ResNet-18 from random weights. |
| State and action bounds | Fixed min and max ([`diffusion.yaml` L15-L22][cfg-stats]). | Min and max of `meta/stats.json`. | Largest difference is `1.4e-05` (`FETCH_MANIFEST.json`). |
| Library defaults | Values of `diffusion.yaml`. | Flags set horizon 16, action steps 8, crop 84 x 84, random backbone, and group norm. Flags also set shared encoder, batch 64, and sync envs. | Test `test_recipe_flags_give_the_fork_values` checks each flag. |
| Episode start state | `gym-pusht` 0.1.5 uses `np.random.RandomState(seed)`. | `gym-pusht` 0.1.8 uses the env generator. | Seed 100000 starts at (235, 124) in 0.1.5 vs (113, 100) in 0.1.8. Cross-part tests stay unpaired. |
| Video decoding | PyAV, one file per episode. | PyAV with `OneThreadAv` in [`run07.py`](run07.py) (one decoder thread). | Identical tensors (`test_one_decoder_thread_gives_the_same_frames`). CPU time drops from 14.12 ms to 2.85 ms per sample. |
| Training logs | Offline Weights & Biases plus `train_log.jsonl`. | `run07.py` replaces `TrackioLogger` (`scripts/lerobot_train.py` L568, L907, L1019) to write `train_log.jsonl` and TensorBoard events. | No cloud upload. No effect on training numbers. |
| Checkpoints | Every 5,000 steps with optimizer state. | Final step only. `--no-optimizer-state` skips `optimizer_state.safetensors` (`common/train_utils.py` L408). | Cuts peak disk use from 3.15 GB to 1.05 GB per seed. |
| Evaluation seeds | Stored per episode in `eval_info.json`. | Omitted (`scripts/lerobot_eval.py` L1001). [`eval07.py`](eval07.py) assigns `START + i` (L584). | Merged `eval_info.json` preserves exact seed order. |
| Published reference | Branch `v1.1` (2024 Hydra weights). | `v1.1` fails in 0.7 (`ValueError: Missing 'type' field in config.json`). Uses branch `main` (`046fc28`). | Reference policy differs from the fork part. |

### Verified pilot results (1,000 steps)

All numbers come from `report/summary.json` and Slurm logs under `$IMV_DATA/diffusion_pusht_rerun/lerobot07/runs/`.
Each pilot ran 1,000 training steps on 4 NVIDIA H200 NVL GPUs (143,771 MiB each).
Each pilot then evaluated 100 episodes per policy.

| Pilot | Job | Layout (`WORKERS`) | Train wall | Step time (1 / 2 / max runs) | Published `main` (100 eps) | Outcome and finding |
|---|---|---|---:|---|---|---|
| 1 | `26235822` | `1 2 1 2` (`4`) | 500 s | 0.386-0.388 s / 0.387-0.391 s | 64.0 % [54.2, 72.7] | Stock PyAV threads choked CPU (load 101.7, `dataloading_s` 0.351 s). `report07.py` failed on negative `yerr` rounding at 0.0 %; fixed. |
| 2 | `26236144` | `1 2 1 2` (`12`) | 203 s | 0.0320 s / 0.0696-0.0705 s | 64.0 % [54.2, 72.7] | `OneThreadAv` cut step time 12x (31.3 vs 28.4-28.7 steps/s/GPU). VRAM: 6,147 MiB (1 run), 12,290 MiB (2 runs). Completed. |
| 3 | `26236306` | `1 2 1 2` (`12`) | 224 s | 0.0319 s / 0.0701-0.0703 s | 61.0 % [51.2, 70.0] | Full 50-episode in-training evals took 37.2-37.8 s (1 run) and 44.8-56.7 s (2 runs). Wall throughput rose from 6.2 to 9.0 steps/s/GPU. Completed. |
| 4 | `26236569` | `4 8 16 21` (`2`) | 1,740 s | 0.147 s / 0.315 s / 0.581 s / 0.764 s | 61.0 % [51.2, 70.0] | 47 of 49 seeds finished. GPU 3 (21 runs) hit 128,997 MiB (89.7 % VRAM) and 96.3 % util. |

Pilot 4 packing throughput on 4 NVIDIA H200 NVL GPUs (`smoke_26236569/report/summary.json`):

| GPU | Runs at once | Median step time | Step throughput | Wall time (1,000 steps + 2 evals) | Wall throughput | Peak VRAM (train) | Mean GPU util (train) |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4 | 0.146-0.148 s | 27.14 steps/s | 412 s | 9.71 steps/s | foreign step after 14:28 | 23.4 % |
| 1 | 8 | 0.305-0.325 s | 25.39 steps/s | 726 s | 11.02 steps/s | 49,144 MiB (34.2 %) | 42.5 % |
| 2 | 16 | 0.581-0.584 s | 27.52 steps/s | 1,380 s | 11.59 steps/s | 98,285 MiB (68.4 %) | 77.1 % |
| 3 | 21 | 0.763-0.764 s | 27.51 steps/s | 1,740 s | 12.07 steps/s | 128,997 MiB (89.7 %) | 96.3 % |

At 1,000 steps (5 % of full training), seeds reach 0 % to 1 % success.
Their mean maximum reward ranges from 0.195 to 0.272.
In Pilot 4, GPUs 2 and 3 ran 12 evaluation shards each (`EVAL_SHARD=100`) using 24,470 to 24,530 MiB.
That equals about 2,044 MiB per shard at 85.5 % to 86.6 % mean utilization.

### Full run results (20,000 steps)

All numbers come from [`results/summary.json`](results/summary.json) of Slurm job `26245194`.
The job trained the seeds 100000 to 100025 on 2 NVIDIA H100 NVL GPUs (95,830 MiB each).
Each GPU trained 13 runs at the same time.
It then evaluated each policy on the same 500 episodes (environment seeds 100000 to 100499).

| Policy | Episodes | Success | 95 % interval | Mean maximum reward |
|---|---:|---:|---|---:|
| This run, 26 seeds (mean of the seed rates) | 26 x 500 | 33.1 % | [31.6, 34.5], Student t over seeds | 0.856 |
| This run, seed 100000 | 500 | 34.4 % (172) | [30.4, 38.7], Wilson | 0.861 |
| Fork run, seed 100000 (Slurm `26180778`) | 500 | 33.8 % (169) | [29.8, 38.1], Wilson | 0.850 |
| Published `main` policy, this evaluation | 500 | 63.6 % (318) | [59.3, 67.7], Wilson | 0.957 |
| Published `main` policy, model card (seeds 1000 to 1499) | 500 | 65.4 % (327) | [61.1, 69.4], Wilson | 0.955 |

Success of each seed after 20,000 steps (500 episodes each):

| Seeds | Success (%) |
|---|---|
| 100000 to 100012 | 34.4, 31.8, 32.4, 33.8, 32.4, 34.0, 27.8, 35.8, 28.2, 35.6, 23.4, 34.0, 35.2 |
| 100013 to 100025 | 34.2, 25.2, 36.4, 31.2, 34.4, 38.4, 34.2, 37.2, 30.2, 33.2, 35.2, 35.4, 36.4 |

The seed rates have a standard deviation of 3.6 points. The lowest seed reaches 23.4 % and the highest 38.4 %.

| Comparison | Difference | 95 % interval (Newcombe) | Reading |
|---|---:|---|---|
| Seed 100000: this run minus fork run | +0.6 points | [-5.3, 6.5] | No measurable change from the port. The fork rate lies inside the t interval of the 26 seeds. |
| Published `main`: this evaluation minus model card | -1.8 points | [-7.7, 4.1] | The evaluation pipeline repeats the model card. |
| Published `main` here minus published `v1.1` in the fork part (62.0 %) | +1.6 points | [-4.4, 7.6] | Both published weights perform alike. |
| Each seed against the published policy, same 500 episodes | -25.2 to -40.2 points | McNemar exact p below 2e-15 for every seed | The 20,000-step policies stay below the published policy. |

The published policy trained for 200,000 steps (model card). This recipe trains for 20,000 steps, as the fork run did.
The data format, the image normalization and the `gym-pusht` version changed in the port. The success rate did not.

| Cost item | Value |
|---|---|
| Job time | 4 h 20 min 46 s: check 136 s, train 13,698 s, evaluation 1,806 s. |
| Training speed | Median step 0.488 s with 13 runs on one GPU. The node completes 38.0 steps/s over all 26 runs. |
| GPU load in training | 99.6 % mean utilization, 79,849 MiB peak (83.3 % of the GPU memory) on each GPU. |
| CPU load in training | 34.0 % of 96 cores busy on average. |
| Evaluation | 135 shards of 100 episodes (27 policies), 24 shards per GPU at a time. |
| Final loss | Mean of the last 20 logged values: 0.0203 over the seeds (0.0197 to 0.0210). |
| Evaluation in training | 50 episodes every 1,500 steps. Seed 100000 stays at 0 % up to step 6,000 and reaches 38 % at step 18,000. |

![Training loss and gradient norm: the 26 seeds of this run and the fork run](results/fig_training_07.png)

![Success in the evaluations during training, 50 episodes each: 26 seeds, their mean and the fork run](results/fig_eval_during_training_07.png)

![Final success of each seed, of the fork run and of the published policies, 500 episodes each](results/fig_final_eval_07.png)

One evaluation episode of seed 100000 (environment seed 100000) is in [`results/eval_seed100000_episode_seed100000.mp4`](results/eval_seed100000_episode_seed100000.mp4).

### Ten times more steps (200,000)

The published policy wins almost twice as many episodes. Its model card names 200,000 steps. So I guessed that the steps make the difference.
I trained four seeds for 200,000 steps, one on each of four NVIDIA H200 NVL GPUs. Nothing else in the recipe changed.
All policies play the same 500 episodes. The numbers and the command are in [`results/long.json`](results/long.json).

| Policy | Steps | Success | 95 % interval |
|---|---:|---:|---|
| 26 seeds, mean | 20,000 | 33.1 % | [31.6, 34.5], Student t over seeds |
| 4 seeds, mean | 200,000 | 63.6 % | [58.8, 68.3], Student t over seeds |
| Seed 100000 | 200,000 | 67.6 % (338) | [63.4, 71.6], Wilson |
| Published `main` policy | 200,000 | 64.4 % (322) | [60.1, 68.5], Wilson |

The guess was right: with the same number of steps, my policies reach the published one. The other three seeds win 60.4, 63.2 and 63.0 %.
The training took 2 h 1 min. Seed 100000 is public as [`anatolicvs/diffusion-pusht`](https://huggingface.co/anatolicvs/diffusion-pusht): tag `v1` has 20,000 steps and tag `v2` has 200,000.
The lesson [Serve a robot policy on several GPUs](../../../integrations/gpu_serving_k8s/README.md) puts both versions into service.

```bash
TRAIN_STEPS=200000 NSEEDS=4 LAYOUT="1 1 1 1" sbatch slurms/diffusion_pusht_lerobot07.sh
```

## Core Architecture

### Process packing and memory sizing

`lerobot-train` trains one seed on one GPU and uses about 6,147 MiB of GPU memory at batch size 64.
To fill 80 % to 90 % of GPU memory without changing the fork batch size, [`slurms/diffusion_pusht_lerobot07.sh`](../../../slurms/diffusion_pusht_lerobot07.sh) packs multiple seeds per GPU:

- Training capacity per GPU: `int(VRAM_SHARE * GPU_MIB / RUN_MIB)` with defaults `VRAM_SHARE=0.90` and `RUN_MIB=6200`. That gives 20 runs on H200, 13 on H100, 11 on A100 80 GB, and 6 on L40S.
- Evaluation concurrency per GPU: `min(int(VRAM_SHARE * min_GPU_MIB / EVAL_MIB), NCPU / (NGPU * OMP_NUM_THREADS))` with defaults `EVAL_SHARD=100`, `EVAL_MIB=2400`, and `OMP_NUM_THREADS=2`.
- [`pool07.py`](pool07.py) assigns each waiting seed to the GPU with the most free slots and sets `CUDA_VISIBLE_DEVICES`.

### Several runs on one GPU

Without help, the runs on one GPU take turns: the GPU computes for one run and the others wait.
The NVIDIA [Multi-Process Service](https://docs.nvidia.com/deploy/mps/index.html) (MPS) lets them compute at the same time.
I measured both ways on NVIDIA H200 NVL GPUs, with 1,000 steps for each run.

| Runs on one GPU | Steps/s of all runs, without MPS | Steps/s of all runs, with MPS |
|---:|---:|---:|
| 1 | 31.3 | 31.0 |
| 2 | 28.7 | 38.3 |
| 4 | 27.4 | 41.2 |
| 8 | 27.5 | 41.4 |

One run alone already shows 95 % GPU use in `nvidia-smi`. MPS still gets more work out of the same GPU.
More than four runs bring no more speed. They only fill the memory.
The Slurm job uses MPS by default, and `MPS=0` turns it off. [`results/mps.json`](results/mps.json) holds the numbers and the command.

### Wrapper patches (`run07.py`)

[`run07.py`](run07.py) modifies no installed LeRobot files.
It applies three in-memory patches before calling `runpy.run_module("lerobot.scripts.lerobot_train", run_name="__main__", alter_sys=False)`:

1. Replaces `lerobot.common.trackio_utils.TrackioLogger` with `JsonlLogger` to write `train_log.jsonl` and TensorBoard scalars. Logged tags include `loss`, `grad_norm`, `lr`, `samples_per_s`, `step_s`, `update_s`, `dataloading_s`, `gpu_mem_gb`, and eval metrics.
2. Replaces `lerobot.datasets.video_utils.av` with `OneThreadAv` so every spawned DataLoader worker (`__mp_main__`) decodes AV1 with `thread_count = 1`.
3. With `--no-optimizer-state`, replaces `save_optimizer_state` in `lerobot.common.train_utils` and `lerobot.optim.optimizers` with a no-op.

### Storage and cache isolation

The optimizer state of one seed takes 2.10 GB, so 49 seeds write 103 GB at the same time.
The pipeline keeps these writes small and away from the home folder:

- `pool07.py` passes `--no-optimizer-state` by default so each seed writes only `pretrained_model/` (1.05 GB) and tiny metadata.
- `slurms/diffusion_pusht_lerobot07.sh` sets `TMPDIR`, `TEMP`, `TMP`, `MPLCONFIGDIR`, `TRITON_CACHE_DIR`, and XDG state/config/data folders to node-local storage (`$SLURM_TMPDIR` or `/tmp/imv_l07_<job>_<pid>`, deleted on exit).
- Bulk caches (`HF_HOME`, `HF_HUB_CACHE`, `HF_DATASETS_CACHE`, `HF_LEROBOT_HOME`, `TORCH_HOME`, `XDG_CACHE_HOME`) stay strictly inside `$IMV_DATA/diffusion_pusht_rerun/lerobot07/`.
- After `eval` exits 0, `PRUNE_CHECKPOINTS` removes throwaway weights (`keep_first` keeps `seed100000` in full mode; `all` removes all pilot weights).
- `report07.py` computes Student-t 95 % quantiles with a table up to 30 degrees of freedom. Above 30, `t975` runs Simpson-rule bisection for any seed count.

## Prerequisites

| Need | Detail |
|---|---|
| GPU | NVIDIA GPU node with compute capability 7.5 or higher (PyTorch 2.15.0+cu132). |
| Disk | `$IMV_DATA/diffusion_pusht_rerun/lerobot07/`: environment 7.8 GB, published checkpoint 1.0 GB, data set 8 MB. Peak run disk is 1.05 GB per seed during `train` and `eval`, then 1.2 GB after `PRUNE_CHECKPOINTS=keep_first`. |
| Internet | Needed only for `install_env.sh` and `fetch07.py`. The Slurm job runs offline (`HF_HUB_OFFLINE=1`). |
| Tools | `pixi` (runs `uv` via `pixi exec`), `git`, and submodule `third_party/lerobot-rerun-train-viz` for recipe comparison tests. |
| Data folder | `$IMV_DATA/diffusion_pusht_rerun/lerobot07` (override `LEROBOT07_ROOT`). |
| Trained weights | The kept checkpoint (seed 100000, step 20,000) is public: [`anatolicvs/diffusion-pusht-lerobot07-20k`](https://huggingface.co/anatolicvs/diffusion-pusht-lerobot07-20k/tree/1d7730b98646041c72952f843eee13dd125bc63c), commit `1d7730b`. The other 25 seeds kept only their evaluations. |

Fetch the checkpoint, then check each file against `backup.json`:

```bash
hf download anatolicvs/diffusion-pusht-lerobot07-20k --revision 1d7730b98646041c72952f843eee13dd125bc63c --local-dir pusht_lerobot07
```

## Quickstart

Run each command from the repository root.

1. Install the locked LeRobot 0.7.0 environment and write `ENV_MANIFEST.json`.

   ```bash
   bash imitation_learning/diffusion_pusht_rerun/lerobot07/install_env.sh
   ```

2. Fetch the pinned `v3.0` data set and published `main` policy, and write `FETCH_MANIFEST.json`.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   L07=$IMV_DATA/diffusion_pusht_rerun/lerobot07
   env PYTHONNOUSERSITE=1 HF_HOME=$L07/hf_home CUDA_VISIBLE_DEVICES= $L07/venv/bin/python \
       imitation_learning/diffusion_pusht_rerun/lerobot07/fetch07.py --legacy-probe \
       --fork-data $IMV_DATA/diffusion_pusht_rerun/data/lerobot/pusht
   ```

3. Run the 87 CPU tests.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   L07=$IMV_DATA/diffusion_pusht_rerun/lerobot07
   PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
       $L07/venv/bin/python -m pytest -q -p no:cacheprovider imitation_learning/diffusion_pusht_rerun/lerobot07/tests
   ```

4. Validate the Slurm request without queuing a job.

   ```bash
   sbatch --test-only slurms/diffusion_pusht_lerobot07.sh
   ```

5. Submit a 1,000-step pilot run (6 seeds, 100 evaluation episodes).

   ```bash
   sbatch --time=01:30:00 --export=ALL,SMOKE=1,NSEEDS=6,LAYOUT="1 2 1 2" slurms/diffusion_pusht_lerobot07.sh
   ```

6. Submit the 20,000-step full run. It writes `imitation_learning/diffusion_pusht_rerun/lerobot07/results/`.

   ```bash
   sbatch slurms/diffusion_pusht_lerobot07.sh
   ```

7. View training and evaluation curves in TensorBoard.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
   tensorboard --logdir "$TENSORBOARD_ROOT/diffusion_pusht_rerun"
   ```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `diffusion_pusht_rerun`. Read `eval/pc_success` first. The training loss alone does not rank the seeds.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match diffusion_pusht_rerun/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions diffusion-pusht-lerobot07-20k    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

| File | Role |
|---|---|
| [`pins07.py`](pins07.py) | Pins data set `v3.0` and published `main` SHA-256 hashes, seeds, `RECIPE` flags, and eval shards. |
| [`install_env.sh`](install_env.sh), [`env/pyproject.toml`](env/pyproject.toml), [`env/uv.lock`](env/uv.lock) | Builds `$IMV_DATA/diffusion_pusht_rerun/lerobot07/venv` with `uv sync --frozen` and writes `ENV_MANIFEST.json`. |
| [`fetch07.py`](fetch07.py) | Downloads data set and published policy into `$L07`, verifies SHA-256 hashes, runs `--legacy-probe` and `--fork-data`. |
| [`run07.py`](run07.py) | Wraps `lerobot-train`: JSONL + TensorBoard logger, one-thread PyAV decoder, and `--no-optimizer-state`. |
| [`pool07.py`](pool07.py) | Schedules multi-seed trainings across GPUs by capacity and writes `train_runs.json`. |
| [`eval07.py`](eval07.py) | Runs sharded `lerobot-eval` across GPUs, assigns exact episode seeds, merges `eval_info.json`. |
| [`report07.py`](report07.py) | Writes `summary.json`, `train_log.json`, `eval_episodes.json`, three PNG figures, and one MP4 video. |
| [`tests/test_lerobot07.py`](tests/test_lerobot07.py) | 87 tests covering pins, cited lines, fork-recipe match, parameter count, wrapper patches, sharding, pool, and report math. |
| [`slurms/diffusion_pusht_lerobot07.sh`](../../../slurms/diffusion_pusht_lerobot07.sh) | End-to-end Slurm job (`check train eval report`) with auto GPU sizing, cache isolation, and checkpoint pruning. |

| Slurm variable | Default | Purpose |
|---|---|---|
| `SMOKE` | `0` | Set `1` for 1,000-step pilot and 100-episode evaluation. |
| `STAGES` | `check train eval report` | Space-separated subset of stages to run. |
| `LAYOUT` | auto (`0.90 * VRAM / 6200`) | Concurrent training runs per GPU. |
| `MPS` | `1` | The runs of one GPU compute at the same time. Set `0` to let them take turns. |
| `NSEEDS` | sum of `LAYOUT` | Total training seeds starting at `100000`. |
| `WORKERS` | `clamp(cores / active - 2, 1, 12)` | DataLoader workers per training process. |
| `EVAL_SHARD` | `100` | Episodes per `lerobot-eval` shard process. |
| `EVAL_PER_GPU` | `min(0.90 * VRAM / 2400, cores / (NGPU * OMP))` | Concurrent `lerobot-eval` shards per GPU. |
| `KEEP_OPTIMIZER_STATE` | `0` | Set `1` to write 2.10 GB `optimizer_state.safetensors` per seed. |
| `PRUNE_CHECKPOINTS` | `keep_first` (pilot: `all`) | Post-eval cleanup: `none`, `keep_first`, or `all`. |
| `TENSORBOARD_ROOT` | `$IMV_DATA/tensorboard` | Root directory for TensorBoard event files. |

## Verification

| Check | Command (repository root) | Result |
|---|---|---|
| Lesson tests (0.7 env) | `export IMV_DATA=${IMV_DATA:-$HOME/imv_data}; L07=$IMV_DATA/diffusion_pusht_rerun/lerobot07; PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 $L07/venv/bin/python -m pytest -q -p no:cacheprovider imitation_learning/diffusion_pusht_rerun/lerobot07/tests` | `87 passed in 55.74s` |
| Report on Pilot 4 data | `export IMV_DATA=${IMV_DATA:-$HOME/imv_data}; L07=$IMV_DATA/diffusion_pusht_rerun/lerobot07; PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= LEROBOT07_ROOT=$L07 $L07/venv/bin/python imitation_learning/diffusion_pusht_rerun/lerobot07/report07.py --run $L07/runs/smoke_26236569 --out /tmp/verify_report07 --mode smoke --job 26236569` | Exit 0; wrote `summary.json`, 3 PNGs, 1 MP4 (47 seeds + published) |
| Slurm script syntax | `bash -n slurms/diffusion_pusht_lerobot07.sh` | Exit 0 (`bash -n OK`) |
| Slurm dry run | `sbatch --test-only slurms/diffusion_pusht_lerobot07.sh` | Accepted by Slurm |
| Full run | `sbatch slurms/diffusion_pusht_lerobot07.sh` | Slurm `26245194`: stages `check`, `train` and `eval` exit 0. 26 seeds: 33.1 % [31.6, 34.5]. |

[pusht-v30]: https://huggingface.co/datasets/lerobot/pusht/tree/b1c3ecbae7f244acc039a3dbc255a00dad1372b9

[ref-main]: https://huggingface.co/lerobot/diffusion_pusht/tree/046fc281b07dcb97b191aaf3d48b457347f3dabe

[cfg-stats]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L10-L22
