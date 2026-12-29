# Lesson: Diffusion Policy on PushT, Trained With the Rerun Fork of LeRobot (`imitation_learning/diffusion_pusht_rerun/`)

PushT is a small game for a robot. A round agent pushes a grey T-shaped block onto a light green T-shaped target.
A diffusion policy plays the game from a 96 x 96 image and the position of the agent.
It starts from random moves and corrects them in 100 small steps.
After the last step, a smooth path of 16 positions remains. The agent does 8 of them, from the current step on.
[Rerun][rerun] is a viewer for data that changes in time. The fork `rerun-io/lerobot` sends the training curves to Rerun.
It also sends the evaluation episodes. You see the loss and the behaviour of the policy on one time line.
This lesson runs the command of the fork's README, unchanged, on one GPU of a node.
It saves the Rerun data to a file. It measures our policy and the published policy on the same 500 seeds.
It stages the weights for the Hugging Face Hub.

## Overview

### One-page summary

| Item | Value |
|---|---|
| Repository | [`rerun-io/lerobot`][fork], branch `alexander/train_viz`, submodule `third_party/lerobot-rerun-train-viz` |
| Commit | `4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4` of 2024-07-12, a fork of LeRobot of July 2024 |
| License | Apache-2.0 for the fork; MIT for the data set `lerobot/pusht`; Apache-2.0 for the reference policy |
| Data set | [`lerobot/pusht`][pusht-data] at commit `c1df3ab` (branch `v1.5`): 206 episodes, 25,650 frames at 10 frames per second |
| Reference policy | [`lerobot/diffusion_pusht`][ref-model] at commit `859723f` (branch `v1.1`): the same policy settings, 200,000 steps. Its card names LeRobot commit `d747195`, the data set branch `v1.3` and an RTX 3090 |
| Command | The block of [`README.md` L8-L22][readme-cmd] of the fork, with `seed=100000` written out |
| Our policy | 20,000 steps, one seed. Weights staged as `anatolicvs/diffusion-pusht-rerun-20k` |
| Lesson code | Our own: a wrapper, the pins, the statistics, the report. It copies no upstream code |
| Runs | Slurm 26180778: the full run on one NVIDIA L40S. Slurm 26180559 and 26184388: short tests |
| LeRobot 0.7 port | [`lerobot07/README.md`](lerobot07/README.md): same recipe on LeRobot 0.7.0, PyTorch 2.15.0+cu132, dataset v3.0. Four 1,000-step pilots, then a full run of 26 seeds at 20,000 steps: 33.1 % [31.6, 34.5] success on 500 episodes for each seed. The published checkpoint reaches 63.6 % in the same evaluation |

<p align="center">
  <img src="assets/flow_il-pusht-pipeline.png" alt="install_env.sh builds the uv environment with the fork exported from the pinned commit. fetch.py gets the data set and the reference policy at pinned commits and checks their SHA-256. The check stage tests the manifests, the hash of the fork and the tests. The train stage uses all GPUs at once: GPU 0 trains seed 100000 and writes train.rrd; GPUs 1 to 3 train seeds 100001 to 100003, run the repeat check and the reference evaluation. The eval stage runs eval.py of the fork in shards over seeds 100000 to 100499 on 4 GPUs. The report writes results/summary.json, figures and a video. stage_release.py writes the model folder and its card, with no upload." width="920">
</p>

*Read from left to right: each tile is one stage of the job, from the environment to the staged model folder.*

### The four ideas

| Idea | What it is | Where the fork does it |
|---|---|---|
| PushT | A 2D game of [`gym-pusht`][gym-pusht] 0.1.5. The reward of a step is the covered part of the target divided by 0.95, at most 1. The episode succeeds when the block covers more than 95 % of the target. It stops after 300 steps. | `gym_pusht/envs/pusht.py` lines 181 and 256-258, `gym_pusht/__init__.py` line 6 (PyPI package) |
| Diffusion policy | Training adds noise to a demonstrated path of 16 actions. A U-Net learns to predict the noise from the image, the agent position and the noise level. At run time, the U-Net removes noise from a random path in 100 steps. | [`modeling_diffusion.py` L279-L342][loss] (training), [L202-L228][sample] (sampling) |
| Action chunk | The policy plans 16 positions. It uses the 8 positions from the current step on, then plans again. | [`modeling_diffusion.py` L129-L139][queue], [L273-L275][chunk] |
| Rerun | A log of named entities on a time line. The fork logs the loss, the gradient norm, the learning rate and 4 episodes for each evaluation. The viewer shows them in one layout. | [`train.py` L194-L199][train-log], [L468-L494][train-init], [`eval.py` L370-L371][eval-log] |

**Analogy.** A sculptor removes a little stone in each pass. After 100 passes a statue remains.
The policy removes a little noise in each step. After 100 steps a path of moves remains.
The image of the game decides what "a little" means in each step.

### Results

All numbers come from [`results/summary.json`](results/summary.json) of Slurm job 26180778.
The brackets give the 95 % interval: the Wilson score interval for a success rate, the normal interval for a mean.
Both policies ran on the same 500 seeds, 100000 to 100499: the protocol of the reference card.

| Policy | Training steps | Episodes | Successes | Success rate | Mean maximum reward |
|---|---:|---:|---:|---|---|
| Ours, seed 100000 | 20,000 | 500 | 169 | 33.8 % [29.8, 38.1] | 0.850 [0.833, 0.866] |
| `lerobot/diffusion_pusht`, our evaluation | 200,000 | 500 | 310 | 62.0 % [57.7, 66.1] | 0.949 [0.936, 0.963] |
| `lerobot/diffusion_pusht`, its `eval_info.json` | 200,000 | 500 | 319 | 63.8 % [59.5, 67.9] | 0.959 [0.947, 0.971] |

![Success rate and mean maximum reward of the final evaluation, with 95 % intervals](results/fig_final_eval.png)

| Finding | Numbers (`summary.json` key) |
|---|---|
| The reference is better than our policy on the same seeds. | 115 episodes succeed with both, 54 only with ours, 195 only with the reference, 136 with none. Exact McNemar test: p = 6.6e-20 (`final_eval.ours_vs_reference`) |
| Our evaluation of the reference agrees with its card. | 62.0 % against 63.8 %. The same seed gives the same outcome in 313 of 500 episodes; McNemar p = 0.56 (`final_eval.reference_vs_published`) |
| Single episodes of the reference differ from its card. | 187 of 500 seeds change the outcome. The 100 denoising steps start from random numbers on the GPU. Our evaluation ran on an L40S; the card names an RTX 3090 for the training only |
| The training ran deterministically. | A second run of 400 steps repeated the start. Loss, gradient norm and learning rate were bit-identical at the 8 logged steps 0 to 350 (`repeat`) |
| The loss falls fast, then slowly. | 1.112 at step 0, 0.0114 at step 19,950; mean of the last 20 logged values 0.0216 (`train`) |

![Loss, gradient norm and learning rate of the run](results/fig_training.png)

The success rate during training stays at 0 % to 4 % up to step 10,500. Then it rises to 36 % at step 19,500.
Each point is 50 episodes, so its interval is wide: 36 % has the interval [24.1, 49.9].
The upstream run of the reference card reports 58 % at step 20,000 (`eval_pc_success.csv` of the reference).
That value lies above our interval. The two runs differ in the learning rate at that step.
Our cosine schedule ends at step 20,000: the logged rate at step 19,950 is 1.6e-09.
The upstream schedule runs for 200,000 steps, so its rate at step 20,000 is still close to 1e-4.
One training seed cannot show how much the seed alone changes the rate.

![Success rate during training with Wilson intervals, and the upstream points](results/fig_eval_during_training.png)

| Step | Success rate, 50 episodes | Mean maximum reward |
|---:|---|---:|
| 1,500 to 6,000 | 0.0 % [0.0, 7.1] at each of the 4 evaluations | 0.224 to 0.483 |
| 7,500 | 4.0 % [1.1, 13.5] | 0.616 |
| 9,000 | 0.0 % [0.0, 7.1] | 0.579 |
| 10,500 | 2.0 % [0.4, 10.5] | 0.636 |
| 12,000 | 12.0 % [5.6, 23.8] | 0.773 |
| 13,500 | 26.0 % [15.9, 39.6] | 0.778 |
| 15,000 | 18.0 % [9.8, 30.8] | 0.788 |
| 16,500 | 38.0 % [25.9, 51.8] | 0.878 |
| 18,000 | 36.0 % [24.1, 49.9] | 0.889 |
| 19,500 | 36.0 % [24.1, 49.9] | 0.870 |

The video [`results/eval_ours_seed100000.mp4`](results/eval_ours_seed100000.mp4) shows our policy on seed 100000.
That episode fails. The code of the model card ran on 10 seeds on a V100: 3 of 10 succeed
([`results/card_snippet.json`](results/card_snippet.json)).

### Source rule

Each fact about the fork has a link to a file at commit `4e3c0ef`. Each fact about PushT names a file of `gym-pusht` 0.1.5.
Each number comes from a file in [`results/`](results/), from a test, or from a named Slurm job.

### What ran

| Part | Result | Evidence |
|---|---|---|
| `install_env.sh` | Ran. 122 packages from `env/uv.lock`; Python 3.10.22, PyTorch 2.3.1+cu121, rerun-sdk 0.17.0 | `ENV_MANIFEST.json` in the data folder; `summary.json` key `environment` |
| `fetch.py` | Ran. Data set: 222 files, 25,650 rows, table SHA-256 equal to `pins.py`. Reference: `model.safetensors` 1,050,862,612 bytes, SHA-256 equal to `pins.py` | `FETCH_MANIFEST.json` in the data folder; `summary.json` key `inputs` |
| Short test, Slurm 26180559 | The first form of the job: all 5 stages exit 0 in 3 min 47 s on one NVIDIA L40S | The job log |
| Short test of the current form, Slurm 26184388 | All parts exit 0 in 3 min on 4 NVIDIA L40S. Training of 4 seeds, the repeat and the reference ran at the same time. Then 4 checkpoints ran in shards. Mean GPU use: 43 %, 79 %, 37 % and 47 % (GPU 0 to 3) | `report/summary.json` of the run folder, key `gpu_utilization` |
| Full run, Slurm 26180778 | All stages exit 0 in 82 min. Train 3,688 s, repeat 69 s, evaluation of ours 589 s, of the reference 581 s. The stages ran one after the other on GPU 0 | [`results/summary.json`](results/summary.json) key `stages` |
| Repeat check | Bit-identical at the 8 logged steps 0 to 350 | `summary.json` key `repeat` |
| Rerun recordings | Written. `train.rrd` 104.4 MB, `eval_ours.rrd` 20.4 MB, `eval_reference.rrd` 13.2 MB, `repeat.rrd` 0.09 MB | `summary.json` keys `rrd_bytes`, `rrd_location`. `rerun print` lists the entities and the blueprint |
| Model folder for the Hub | Staged: the three model files and the model card | [`results/checkpoint.json`](results/checkpoint.json) |
| Kaggle notebook `diffusion-pusht-rerun-hub-eval` | Ran twice on a local V100 with the staged folder. The second run used the notebook's own install. Both runs: 15 of 50 episodes succeed (30.0 %, [19.1, 43.8]) | [`kaggle/proof.json`](kaggle/proof.json) |
| Weights & Biases | Offline only; no upload | `WANDB_MODE=offline` in the job |

### Differences from the README of the fork

| Difference | Reason | Effect |
|---|---|---|
| `seed=100000` on the command line | The default of [`diffusion.yaml` L7][cfg-seed], written out | None: the same value |
| `hydra.run.dir` points into the run folder | The job writes into the data folder, not into `outputs/` | None on the numbers |
| `rr.init(..., spawn=True)` becomes `spawn=False` and `rr.save(FILE)` | A cluster node has no screen for the viewer | The recording goes to a `.rrd` file. Open it later with `rerun FILE.rrd` |
| Deterministic kernels; `cudnn.benchmark` stays off | A second run must give the same numbers. [`train.py` L303][train-bench] and [`eval.py` L547][eval-bench] switch the benchmark mode on | Slower kernels; the repeat stage measures the result |
| Final evaluation in shards of 50 seeds (current form of the job) | One process for all 500 seeds leaves 3 of 4 GPUs idle | The same seeds and rates; single episodes can differ, because each shard seeds its own random numbers. `results/` comes from one process (Slurm 26180778) |
| The data set comes from `DATA_DIR`, not from the Hub | The job runs offline at a pinned commit. Without `DATA_DIR`, [`utils.py` L104][utils-load] reads the branch `v1.5`, which can move | The same rows: `fetch.py` checks the SHA-256 of the table |
| `rerun-sdk` 0.17.0, not 0.16.1 | `poetry.lock` lists 0.16.1, but [`pyproject.toml`][fork-pyproject] asks for `>=0.17.0,<0.18.0`. We follow `pyproject.toml` | The fork runs on 0.17.0. The test `test_uv_lock_has_the_versions_of_the_fork_poetry_lock` allows this one change only |
| `av` 12.2.0 for `pyav` 12.2.0 | PyPI no longer serves the name `pyav` | None: the same PyAV release |
| Weights & Biases offline | The README sets `WANDB_MODE=offline` too | The run writes no cloud log. `run_upstream.py` taps `Logger.log_dict` into `train_log.jsonl` |

## Core Architecture

### The job on one node

A job of this cluster always gets a whole node with 4 GPUs. `train.py` of the fork trains on one GPU only.
Thus the job puts independent work on the other GPUs at the same time.

| Stage | GPU 0 | GPU 1 | GPU 2 | GPU 3 |
|---|---|---|---|---|
| `train` | Training, seed 100000 | Training, seed 100001; repeat check; reference shards | Training, seed 100002; reference shards | Training, seed 100003; reference shards |
| `eval` | Shards of our 4 checkpoints | Shards | Shards | Shards |

`eval_shards.py` starts one process for each shard of 50 seeds and puts it on the GPU with the fewest processes.
It allows 6 processes on a GPU, and 3 on a GPU that also trains. One process needs 3.4 GB at 50 environments.
After the last shard, it joins the episodes in seed order into one `eval_info.json`.
Each shard seeds its own random numbers with its first seed. Thus single episodes can differ from a run with one process.
The job writes `nvidia-smi` samples every 30 s to `gpu_util.csv`; `report.py` gives the mean for each GPU.
The full run in `results/` comes from the first form of the job, Slurm 26180778. Its stages ran one after the other on GPU 0.

### The wrapper

`run_upstream.py` changes no file of the fork. It patches two objects in memory, then starts the fork's script with `runpy`.

<p align="center">
  <img src="assets/flow_il-pusht-wrapper.png" alt='1. The Slurm stage calls run_upstream.py train with --rrd train.rrd, --deterministic and the overrides. 2. The wrapper replaces rr.init of the rerun module: spawn=False, then rr.save(train.rrd). 3. It wraps Logger.log_dict, so that each dict goes to train_log.jsonl. 4. It sets deterministic kernels and ignores the benchmark switch. 5. It starts lerobot.scripts.train of the fork with runpy and the overrides as sys.argv. 6. The fork calls rr.init("lerobot", spawn=True) at L468. 7. No viewer starts; every rr.log goes to train.rrd. 8. The fork calls rr.log during training and evaluation.' width="850">
</p>

*Follow the numbers: the solid arrows are calls, the dashed arrow is the reply of the patched rerun module; steps 3 and 4 stay inside the wrapper.*

`eval.py` calls no `rr.init`. Its `rr.log` calls at [L370-L371][eval-log] need a recording, so the wrapper opens one: `rr.init("lerobot_eval", spawn=True)`, patched as above.

### What the fork logs to Rerun

| Entity path | When | Value | Source |
|---|---|---|---|
| `train_info/loss`, `grad_norm`, `lr`, `update_time_secs`, `dataloading_time_secs` | Every `log_freq` = 50 steps | One scalar each, time = the step | [`train.py` L194-L199][train-log] |
| `eval_marker` | Start, and at each evaluation | A square wave of +1000 and -1000. It flips at each evaluation | [`train.py` L248-L249][train-marker], [L439-L447][train-flip] |
| `simulated_episode/0` to `/3` | At each evaluation (every 1,500 steps) | The frames of the first 4 episodes | [`eval.py` L361-L371][eval-log], called from [`train.py` L360-L370][train-eval] |
| Blueprint | Once, at the start | 4 image views, 4 time series, one plot of the loss with the marker | [`train.py` L470-L494][train-init] |

The episode frames get a time on the step axis. Frame `i` of an episode that ends at frame `d` gets the time
`step + i * eval_freq / (1.4 * d)` ([`eval.py` L370][eval-log]). Thus the 4 videos play over 71 % of the interval to the next evaluation.
The viewer shows them next to the loss curve of those steps.

### The policy

| Setting | Value | Source |
|---|---|---|
| Image encoder | ResNet-18 from random weights, group norm, random crop 84 x 84 in training | [`diffusion.yaml` L78-L82][cfg-vision] |
| Observation history | 2 steps | [`diffusion.yaml` L58][cfg-horizon] |
| Planned path, executed part | 16 actions, 8 actions | [`diffusion.yaml` L59-L60][cfg-horizon] |
| U-Net widths | 512, 1024, 2048 | [`diffusion.yaml` L85][cfg-unet] |
| Noise steps | 100 in training, 100 at run time; schedule `squaredcos_cap_v2`; the U-Net predicts the noise | [`diffusion.yaml` L92-L101][cfg-noise] |
| Optimizer | Adam: learning rate 1e-4, betas 0.95 and 0.999, weight decay 1e-6. Cosine schedule with 500 warm-up steps. Batch size 64, gradient clip 10 | [`diffusion.yaml` L31-L38][cfg-train], [`train.py` L74-L89][train-optim] |
| Evaluation during training | 50 episodes, 50 environments in one batch, seeds from 100000 | [`diffusion.yaml` L51-L52][cfg-eval], [`train.py` L366][train-eval] |
| Learnable parameters | 262,709,026 | `train.py` log line, from [`train.py` L339][train-params] |

## Prerequisites

| Need | Detail |
|---|---|
| GPU | A node with 4 NVIDIA GPUs of compute capability 7.0 or higher (PyTorch 2.3.1 with CUDA 12.1 wheels). With fewer GPUs, the job puts GPU `i` of its plan on GPU `i mod N` |
| Disk | In the data folder: environment 7.6 GB, data set and reference policy 1.1 GB. The full run 26180778 used 15 GB: 4 checkpoints with optimizer state and the recordings. The current form trains 4 seeds, so plan for about 60 GB |
| Internet | For `install_env.sh` and `fetch.py` only. The Slurm job runs offline. |
| Tools | `pixi` (it runs `uv` with `pixi exec`), `git`, the submodule `third_party/lerobot-rerun-train-viz` at its recorded commit |
| Data folder | `$IMV_DATA/diffusion_pusht_rerun`, or the variable `DIFFUSION_PUSHT_ROOT` |

## Quickstart

Run each command from the repository root.

1. Install the environment and export the fork:

   ```bash
   bash imitation_learning/diffusion_pusht_rerun/install_env.sh
   ```

2. Download the data set and the reference policy:

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   DPR=$IMV_DATA/diffusion_pusht_rerun
   env PYTHONNOUSERSITE=1 PYTHONPATH=$DPR/src HF_HOME=$DPR/hf_home DIFFUSION_PUSHT_ROOT=$DPR \
       $DPR/venv/bin/python imitation_learning/diffusion_pusht_rerun/fetch.py
   ```

3. Run the short test: 4 trainings of 60 steps, 4 episodes for each checkpoint, about 3 minutes.

   ```bash
   sbatch --export=ALL,SMOKE=1 slurms/diffusion_pusht_rerun.sh
   ```

4. Run the full experiment. It writes `results/` of this folder. The first form took 82 minutes.

   ```bash
   sbatch slurms/diffusion_pusht_rerun.sh
   ```

5. Stage the model folder for the Hub. Use the job id of step 4. Nothing goes to the Hub.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   DPR=$IMV_DATA/diffusion_pusht_rerun
   JOB=26180778
   STAGE=$IMV_DATA/hf_staging/diffusion-pusht-rerun-20k
   $DPR/venv/bin/python imitation_learning/diffusion_pusht_rerun/stage_release.py copy --run $DPR/runs/$JOB --stage $STAGE
   $DPR/venv/bin/python imitation_learning/diffusion_pusht_rerun/stage_release.py card --run $DPR/runs/$JOB --stage $STAGE
   ```

6. Open the training recording on a machine with a screen. Use the same Rerun version:

   ```bash
   pip install rerun-sdk==0.17.0
   rerun train.rrd
   ```

## API/Interface

| File | Role |
|---|---|
| [`pins.py`](pins.py) | Every pin: fork commit and digest, data set and reference commits with SHA-256, seed, overrides. `python pins.py train` prints the overrides. |
| [`env/pyproject.toml`](env/pyproject.toml), [`env/uv.lock`](env/uv.lock) | The environment: the versions of the fork's `poetry.lock`, Python 3.10, `exclude-newer` 2024-07-13 |
| [`env/requirements.lock.txt`](env/requirements.lock.txt) | `uv export` of `uv.lock`, for the Kaggle notebook |
| [`install_env.sh`](install_env.sh) | Builds the environment with `uv sync --frozen`. Exports the fork with `git archive`. Writes `ENV_MANIFEST.json`. |
| [`fetch.py`](fetch.py) | Downloads the data set and the reference at their commits. Checks each SHA-256. Builds the `DATA_DIR` layout. Writes `FETCH_MANIFEST.json`. |
| [`run_upstream.py`](run_upstream.py) | The wrapper: `run_upstream.py train\|eval --rrd FILE [--log FILE] [--deterministic] -- ARGS` |
| [`eval_shards.py`](eval_shards.py) | Runs the evaluation in shards on all GPUs and joins the shards: `eval_shards.py --run RUN --policy NAME=FOLDER --gpus 0,1,2,3 --per-gpu 6` |
| [`stats.py`](stats.py) | Wilson interval, normal interval of a mean, paired table and exact McNemar test |
| [`report.py`](report.py) | `results/summary.json`, `train_log.json`, `eval_episodes.json`, three figures, one video |
| [`stage_release.py`](stage_release.py) | `copy`: the three model files and `results/checkpoint.json`. `card`: the model card `README.md` |
| [`card_snippet.py`](card_snippet.py) | The code of the model card: load the policy, run 10 episodes |
| [`kaggle/build_notebook.py`](kaggle/build_notebook.py) | Builds [`kaggle/diffusion_pusht_rerun_hub_eval.ipynb`](kaggle/diffusion_pusht_rerun_hub_eval.ipynb). `--check` tests it, `--stage DIR` writes the Kaggle folder. The notebook downloads `anatolicvs/diffusion-pusht-rerun-20k` (or the folder in `DPR_MODEL`), plays 50 seeds, and saves a video and an `.rrd` file |
| [`slurms/diffusion_pusht_rerun.sh`](../../slurms/diffusion_pusht_rerun.sh) | The job: stages `check train repeat eval report`. Variables `SMOKE`, `STAGES`, `RUN`, `RESULTS` |
| [`lerobot07/`](lerobot07/README.md), [`slurms/diffusion_pusht_lerobot07.sh`](../../slurms/diffusion_pusht_lerobot07.sh) | LeRobot 0.7.0 continuation: multi-seed GPU packing, TensorBoard logging, quota-safe checkpointing, 87 tests |

| Output in `results/` | Content |
|---|---|
| `summary.json` | Job, GPU, stage times, GPU use, versions, pins, training, extra seeds, evaluations, repeat check, recording sizes, final evaluation |
| `train_log.json` | Each logged training step: loss, gradient norm, learning rate, times |
| `eval_episodes.json` | Seed, success, maximum reward and reward sum of each of the 2 x 500 final episodes |
| `checkpoint.json` | Size and SHA-256 of the three staged model files |
| `card_snippet.json` | The output of `card_snippet.py` on the staged folder: 10 episodes on a V100 |
| `fig_training.png`, `fig_eval_during_training.png`, `fig_final_eval.png` | The figures of this README |
| `eval_ours_seed100000.mp4` | Our policy on seed 100000 |

## Verification

| Check | Command (repository root) | Result |
|---|---|---|
| Tests in the lesson environment | `PYTHONNOUSERSITE=1 PYTHONPATH=$IMV_DATA/diffusion_pusht_rerun/src $IMV_DATA/diffusion_pusht_rerun/venv/bin/python -m pytest -q imitation_learning/diffusion_pusht_rerun/tests` | `34 passed` |
| Tests in the `pora` environment | `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q imitation_learning/diffusion_pusht_rerun/tests` | `32 passed, 2 skipped`: `rerun-sdk` and `datasets` are missing there |
| Lock file is current | `pixi exec uv lock --check --project imitation_learning/diffusion_pusht_rerun/env` | `Resolved 122 packages` |
| Notebook is current | `python3 imitation_learning/diffusion_pusht_rerun/kaggle/build_notebook.py --check` | `the notebook is up to date` |
| LeRobot 0.7 tests | `PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 $IMV_DATA/diffusion_pusht_rerun/lerobot07/venv/bin/python -m pytest -q -p no:cacheprovider imitation_learning/diffusion_pusht_rerun/lerobot07/tests` | `87 passed` |

| Test | What it proves |
|---|---|
| `test_fork_commit_is_the_recorded_submodule_commit` | `pins.FORK_COMMIT` equals `git ls-tree HEAD third_party/lerobot-rerun-train-viz` |
| `test_uv_lock_has_the_versions_of_the_fork_poetry_lock` | Each shared package of `uv.lock` has the version of the fork's `poetry.lock`, except `rerun-sdk` |
| `test_train_overrides_are_the_readme_command_with_the_seed` | The overrides are the README command of the fork plus `seed=100000` |
| `test_patch_rerun_*` | The wrapper turns `spawn` off and writes a `.rrd` file with the real SDK |
| `test_eval_shards_give_each_seed_once`, `test_merge_of_shards_*`, `test_run_pool_*` | The shards cover seeds 100000 to 100499 once, join without a gap, and spread over the GPUs |
| `test_extra_seed_runs_change_only_the_seed` | The runs with seeds 100001 to 100003 differ from the main run in the seed only |
| `test_make_deterministic_ignores_the_benchmark_switch_of_the_fork` | `cudnn.benchmark = True` of the fork has no effect |
| `test_wilson_*`, `test_mcnemar_*`, `test_paired_*` | The intervals and the test match their definitions |
| `test_build_data_dir_writes_the_layout_of_the_fork` | `fetch.py` builds the `DATA_DIR` layout from a cache with linked files |
| `test_kaggle_notebook_is_built_from_the_current_files` | The notebook carries the current files, has no outputs, and each code cell compiles |
| `test_model_card_numbers_come_from_the_results` | The model card shows the numbers of `results/summary.json` and the hash of `results/checkpoint.json` |

[rerun]: https://rerun.io

[fork]: https://github.com/rerun-io/lerobot/tree/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4

[readme-cmd]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/README.md#L8-L22

[fork-pyproject]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/pyproject.toml

[pusht-data]: https://huggingface.co/datasets/lerobot/pusht/tree/c1df3abeac5765aa90727551dc559f91bb6df247

[ref-model]: https://huggingface.co/lerobot/diffusion_pusht/tree/859723ffc87bb0a43d8bbc41e8913deb69b5317a

[gym-pusht]: https://pypi.org/project/gym-pusht/0.1.5/

[loss]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/common/policies/diffusion/modeling_diffusion.py#L279-L342

[sample]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/common/policies/diffusion/modeling_diffusion.py#L202-L228

[queue]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/common/policies/diffusion/modeling_diffusion.py#L129-L139

[chunk]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/common/policies/diffusion/modeling_diffusion.py#L273-L275

[train-log]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L194-L199

[train-marker]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L248-L249

[train-bench]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L303

[train-optim]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L74-L89

[train-params]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L339

[train-eval]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L360-L370

[train-flip]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L439-L447

[train-init]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/train.py#L468-L494

[eval-log]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/eval.py#L361-L371

[eval-bench]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/scripts/eval.py#L547

[utils-load]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/common/datasets/utils.py#L83-L104

[cfg-seed]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L7

[cfg-train]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L31-L38

[cfg-eval]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L51-L52

[cfg-horizon]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L58-L60

[cfg-vision]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L78-L82

[cfg-unet]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L85

[cfg-noise]: https://github.com/rerun-io/lerobot/blob/4e3c0ef1b32a2a2c177f30255eb0cf2c1d6bf9f4/lerobot/configs/policy/diffusion.yaml#L92-L101
