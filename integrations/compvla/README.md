# CompVLA: Full-Scale Training of the Official Model (`integrations/compvla/`)

## Overview

CompVLA is a robot policy that predicts a motion and, for each step, a stiffness and a virtual displacement.
The authors released the model code, the training code and the demonstrations. They released no trained weights.
This directory trains the official model on the official data, with the settings of the paper.
The upstream code is the git submodule [`third_party/CompVLA`](https://github.com/compvla/CompVLA/tree/8393e22e01ee90cd884c8198a4151c9166aca34e). Our files only read it.
The method, the claims of the paper and our checks of them are in the digest `third_party/_digests/compvla.md`.

The directory answers three questions:

1. Does the official code install and run without conda, in a folder outside the repository?
2. Does the official conversion give the training sets, and can it also give a held-out set?
3. What does a trained model predict on demonstrations that the training never read?

No robot is part of this work. Question 3 has a prediction error as its answer, not a success rate.

| Part | Status on 2026-11-30 | Evidence |
|---|---|---|
| Environment: Python 3.11, LeRobot v0.4.3, PyTorch 2.7.1, 116 pins | Installs in 135 s. The venv takes 8.0 GB. | `results/install.json` |
| Start weights and tokenizer | On disk. The weights take 14.0 GB. The tokenizer has 257,153 tokens. | `results/install.json` |
| Conversion with the official code | 400 training episodes with 100,492 frames. 42 held-out episodes with 10,462 frames. | `results/datasets.json` |
| Training with one GPU for each task | Runs. 4.08 billion trainable parameters, 3.36 s for each step, 43,055 MiB of GPU memory. | `results/train_standin_*.json` |
| Training with 4 GPUs for one task | Runs. 1.11 s for each step, 44,727 MiB on one GPU. | `results/train_standin_ddp_Dispense.json` |
| Continue after a stop | Runs. The second job continues at step 30 with the learning rate of the first job. | [Verification](#verification) |
| Held-out test | Runs on real checkpoints. After 200 steps a policy is at the mean-action baseline, as it must be. | `results/open_loop_standin_*.json` |
| Full training: 4 tasks, 100,000 steps each | **Running** since 2026-11-30. About 3.3 s for each step: about 93 hours. No trained model yet. | `results/train_full_*.json` |

| File | Purpose |
|---|---|
| [`install_env.sh`](install_env.sh) | Creates the environment in `$COMPVLA_HOME/venv`. Fetches the start weights and the tokenizer. `check` compares the venv with the lock file. |
| [`requirements-compvla.in`](requirements-compvla.in), [`requirements-compvla.lock.txt`](requirements-compvla.lock.txt) | The 4 direct requirements and the 116 locked pins. |
| [`convert.sh`](convert.sh) | Runs the official conversion for the training split and for the held-out split. The submodule stays clean. |
| [`dataset_report.py`](dataset_report.py) | Episodes, frames and sizes of the converted data sets as JSON. Standard library only. |
| [`train_report.py`](train_report.py) | Loss, speed, GPU memory and checkpoint sizes of a training run as JSON and a figure. |
| [`open_loop_eval.py`](open_loop_eval.py), [`open_loop_metrics.py`](open_loop_metrics.py) | Tests each checkpoint on held-out demonstrations. The errors are in physical units. |
| [`tests/test_compvla_training_tools.py`](tests/test_compvla_training_tools.py) | 16 tests of the error measures and of the log reader. NumPy only. |
| [`results/`](results) | The JSON files of the runs in [Verification](#verification). No host name, no absolute path. The full run adds the folder `figures/`. |
| [`../../slurms/compvla_convert.sh`](../../slurms/compvla_convert.sh) | The conversion as one CPU job. |
| [`../../slurms/compvla_train.sh`](../../slurms/compvla_train.sh) | Training, report and held-out test as one GPU job. One model for each task. The tasks share the GPUs of the node. |

## Core Architecture

```mermaid
flowchart LR
  ZIP["Released demonstrations<br/>4 tasks, 442 episodes"] --> CONV["convert.sh<br/>official code, CPU"]
  CONV --> TRAIN_SET["Training sets<br/>first 100 episodes of a task"]
  CONV --> HELD["Held-out sets<br/>the other 7 to 15 episodes"]
  PI0["Start weights<br/>lerobot/pi0_base"] --> JOB
  TOK["PaliGemma tokenizer<br/>gated"] --> JOB
  TRAIN_SET --> JOB["slurms/compvla_train.sh<br/>official train.py<br/>one GPU for each task"]
  JOB --> CKPT["Checkpoints<br/>each 10,000 steps"]
  JOB --> REP["train_report.py<br/>loss, speed, memory"]
  CKPT --> EVAL["open_loop_eval.py<br/>predicted chunk against<br/>the demonstration"]
  HELD --> EVAL
  EVAL --> RES["results/*.json<br/>figures/*.png"]
  REP --> RES
```

The training settings are the settings of the paper. The job script passes no other value to `train.py`.

| Setting | Value | Paper | Official code |
|---|---|---|---|
| Models | One for each task: Erase, Pivot, PnP, Dispense | [§5.1 L228] | `scripts/train_compvla.sh` (one `TASK`) |
| Training episodes | The first 100 of a task | [§5.1 L228] | `README.md:71` |
| Steps, batch size | 100,000 and 32 | [App. A.1 L404] | `configs/config_compvla.yaml:36-37` |
| Precision | bfloat16 with gradient checkpointing | [App. A.1 L404] | `config_compvla.yaml:9-10` |
| Trainable parts | VLM, Action Expert and Compliance Expert | [§5.1 L232] | `config_compvla.yaml:15` |
| Optimizer | AdamW, peak learning rate 2.5e-5 | [App. A.1 L404] | `config_compvla.yaml:22` |
| Schedule | 1,000 warm-up steps, decay to 2.5e-6 over 30,000 steps, then constant | [App. A.1 L404] | `config_compvla.yaml:19-21` |
| Start weights | `lerobot/pi0_base` at revision `26b99b9` | [App. A.1 L404] | `README.md:47-50` |
| Chunk | 25 steps at 10 Hz | [App. A.1 L373] | `config_compvla.yaml:16-18` |
| Joint angles as extra target | Yes | [App. A.1 L404] | `config_compvla.yaml:23` |
| Checkpoints, log lines | Each 10,000 steps, each 10 steps | not stated | `config_compvla.yaml:32-33` |
| Seed | 1000, one seed | not stated | LeRobot default |

Line tags `[L...]` refer to the LaTeX source of the paper, as in the digest.

Differences from the upstream instructions. Each one is ours.

| Topic | Upstream | Here | Reason |
|---|---|---|---|
| Environment | conda, Python 3.11, FFmpeg 7.1.1 (`README.md:14-33`) | uv, Python 3.11, a lock file with 116 pins | This repository uses pixi and uv only. |
| pandas | not pinned | `pandas<3` (2.3.3) | LeRobot v0.4.3 is older than pandas 3. |
| Video reader | LeRobot default | PyAV (`--dataset.video_backend=pyav`) | PyAV brings its own FFmpeg libraries. No FFmpeg install is necessary. |
| Working directory | The repository root: it gets `datasets/`, `checkpoints/`, `train_results/` | `$COMPVLA_HOME`, outside each git work tree | The submodule stays clean. Weights stay out of git. |
| Held-out split | The episodes after the first 100 stay unused. | A second data set for each task | A test needs data that the training never read. |
| Optimizer state | Each checkpoint keeps it. | Only the last checkpoint keeps it (`KEEP_STATES=last`) | It only serves to continue a run. |
| Network in a job | Not stated | None: `HF_HUB_OFFLINE=1`, no Weights and Biases | Each input is on disk before the job starts. |

## Prerequisites

| Item | Value |
|---|---|
| Tools | git, [pixi](https://pixi.sh) (it gives uv). Slurm for the job scripts; each script also runs with plain `bash`. |
| Site settings | [`tools/site.example.sh`](../../tools/site.example.sh): the data folder `IMV_DATA` and the Slurm partitions. Default data folder: `~/imv_data`. |
| GPU for training | 80 GB of memory or more. Full fine-tuning does not fit 32 GB (`third_party/CompVLA/README.md:109`). |
| Hugging Face account | Access to the gated repository `google/paligemma-3b-pt-224` (the tokenizer). Open its page and accept the Gemma license. A fine-grained token also needs "Read access to contents of all public gated repos you can access". |
| Demonstrations | The four zip files of the release, 5.77 GB, CC BY 4.0 (link: `third_party/CompVLA/README.md:55`). |
| Disk in `$IMV_DATA/compvla` | 46 GB before the training. Release: 12.8 GB (zip files and unzipped files). Data sets: 2.6 GB. Environment with its download cache: 17 GB. Start weights: 14 GB. The full training adds about 96 GB for each task. That is 10 checkpoints of 8.2 GB and one optimizer state of 13.8 GB. |

## Quickstart

Run each command in the root folder of the repository.

1. Create the environment (135 s, 8.0 GB).

   ```bash
   bash integrations/compvla/install_env.sh
   ```

2. Download the start weights (14.0 GB, not gated).

   ```bash
   bash integrations/compvla/install_env.sh fetch
   ```

3. Download the tokenizer. Give the token of an account that has access.

   ```bash
   HF_TOKEN=hf_your_token bash integrations/compvla/install_env.sh tokenizer
   ```

4. Unzip the demonstrations.

   ```bash
   source tools/env.sh
   mkdir -p "$IMV_DATA/compvla/raw_data"
   for TASK in Erase Pivot PnP Dispense; do unzip -q "$IMV_DATA/compvla/raw_zips/$TASK.zip" -d "$IMV_DATA/compvla/raw_data"; done
   ```

5. Convert the demonstrations into the training sets and the held-out sets.

   ```bash
   tools/submit.sh slurms/compvla_convert.sh
   ```

6. Check the training path with a short run. It makes no trained model.

   ```bash
   tools/submit.sh --time=0-02:00:00 --export=ALL,RUN=smoke,TASKS=Dispense,STEPS=300,SAVE_FREQ=300 slurms/compvla_train.sh
   ```

7. Train the four models with the settings of the paper.

   ```bash
   tools/submit.sh slurms/compvla_train.sh
   ```

8. If a job ends before step 100,000, submit the command of step 7 again. Each task continues from its last checkpoint.

Without Slurm, step 5 is `bash integrations/compvla/convert.sh` and steps 6 and 7 are `bash slurms/compvla_train.sh` with the same variables.

## API/Interface

### Folders in `$COMPVLA_HOME` (default `$IMV_DATA/compvla`)

| Folder | Content | Written by |
|---|---|---|
| `venv/`, `uv_cache/`, `uv_python/` | The Python environment | `install_env.sh` |
| `checkpoints/pi0/` | The start weights | `install_env.sh fetch` |
| `hf_home/` | The Hugging Face cache with the tokenizer | `install_env.sh tokenizer` |
| `raw_data/<Task>/<episode>/` | The unzipped release | you |
| `raw_heldout/<Task>/` | Links to the episodes after the first 100 | `convert.sh` |
| `datasets/lerobot/<Task>/` | Training set, LeRobot v3.0 | `convert.sh` |
| `datasets/lerobot_heldout/<Task>/` | Held-out set, LeRobot v3.0 | `convert.sh` |
| `train_results/<RUN>/<Task>/checkpoints/<step>/` | `pretrained_model/` and, for the last step, `training_state/` | `slurms/compvla_train.sh` |
| `train_results/<RUN>/logs/` | Training logs with a time on each line, GPU logs, test logs | `slurms/compvla_train.sh` |

### Variables of `slurms/compvla_train.sh`

| Variable | Default | Meaning |
|---|---|---|
| `TASKS` | `Erase Pivot PnP Dispense` | The tasks to train. A task waits when each GPU group is in use. |
| `RUN` | `full` | Name of the run and of its output folder |
| `STEPS`, `BATCH` | `100000`, `32` | Training steps and batch size |
| `SAVE_FREQ`, `LOG_FREQ` | `10000`, `10` | Steps between checkpoints and between log lines |
| `WORKERS`, `SEED` | `8`, `1000` | Data loader processes for each training process, random seed |
| `GPUS_PER_TASK` | `auto` | GPUs of one task. `auto`: the GPUs of the node divided by the number of tasks. Each process takes `BATCH / GPUS_PER_TASK` samples, so one step keeps `BATCH` samples. A run must keep the value of its first job. |
| `THREADS` | `8` | CPU threads of each training process |
| `TRAIN_PARTS` | `[true, true, true]` | Trainable flags for VLM, Action Expert and Compliance Expert |
| `KEEP_STATES` | `last` | `last`: only the last checkpoint keeps its optimizer state. `all`: each one keeps it. |
| `EVAL` | `1` | Run `open_loop_eval.py` after the training of a task |
| `EXTRA_ARGS` | empty | More options for `train.py` |

The variables of `convert.sh` are in its header: `TASKS`, `SPLITS`, `TRAIN_EPISODES`, `PARALLEL`, `FORCE`.

### Errors of the held-out test

`open_loop_eval.py` gives a stored frame to the policy and compares the 25 predicted actions with the 25 recorded ones.
Each error is a mean in three stages. The stages are the valid steps of a chunk, the frames of an episode and the episodes.
The interval is a 95 % bootstrap interval over episodes.

| Error | Unit | Meaning |
|---|---|---|
| `angular_velocity`, `linear_velocity` | rad/s, m/s | Length of the difference of the TCP twist parts |
| `gripper_wrong` | share | Steps with the wrong gripper command |
| `stiffness_translation`, `stiffness_rotation` | N/m, Nm/rad | Difference of the stiffness along the contact direction |
| `displacement`, `rotation_displacement` | m, rad | Length of the difference of the virtual displacement |
| `force`, `torque` | N, Nm | Difference of the commanded wrench: stiffness times displacement |
| `contact` | counts | Steps where label and prediction have a displacement: hits, misses, false alarms |
| `loss_action_expert`, `loss_compliance_expert` | none | The training loss of each expert on the tested frames |

The force error is the most direct number. With the TCP on the reference pose, the controller of the paper commands the force "stiffness times displacement".
For a label, this force is the force of the demonstration (test `test_commanded_force_of_a_label_is_the_demonstrated_force`).

Two baselines need no model:

| Baseline | Prediction | Its force error |
|---|---|---|
| `no_contact` | The recorded motion, full stiffness, no displacement | The mean force of the demonstration: a perfect position-only policy misses exactly this force. |
| `mean_action` | The mean action of the training set | The error of a policy that ignores its input |

## Verification

### Checks without a GPU

| Check | Command (root folder of the repository) | Result on 2026-11-30 |
|---|---|---|
| Tests of the tools | `pixi run --frozen python -m pytest -q -p no:cacheprovider integrations/compvla/tests` | 16 passed |
| Environment against the lock file | `bash integrations/compvla/install_env.sh check` | Equal. The command prints the package versions. |
| Tokenizer without network | `HF_HUB_OFFLINE=1`, then `AutoTokenizer.from_pretrained("google/paligemma-3b-pt-224")` | `GemmaTokenizerFast`, 257,153 tokens |
| Job script with stand-in programs | By hand, with a stand-in `python` and `nvidia-smi` | 3 tasks share 2 GPUs. A failed task gives exit code 1. A finished task does not train again. |
| Resume guard | By hand, with a checkpoint that stores batch 8 | 2 GPUs: the script stops and names `GPUS_PER_TASK=4`. 4 GPUs: it continues. |

### Conversion

One CPU job (Slurm 26040756), 25 min 53 s, exit code 0. Source: [`results/datasets.json`](results/datasets.json).

| Task | Training episodes | Training frames | Held-out episodes | Held-out frames |
|---|---:|---:|---:|---:|
| Erase | 100 | 32,277 | 7 | 2,756 |
| Pivot | 100 | 23,482 | 15 | 3,341 |
| PnP | 100 | 22,051 | 9 | 1,769 |
| Dispense | 100 | 22,682 | 11 | 2,596 |
| Sum | 400 | 100,492 | 42 | 10,462 |

The training sets take 2.36 GB and the held-out sets 0.26 GB. One frame is 0.1 s.
Each training frame count equals the count of the label lesson ([`vla/figures/compvla/labels.json`](../../vla/figures/compvla/labels.json)).
In the action statistics of the data sets, four stiffness channels have a standard deviation of 0. The digest explains why.

### Path checks on H200 GPUs

Four short jobs checked the path before the full training. They make no CompVLA model.
The account had no access to the gated tokenizer at that time, so a stand-in tokenizer (`google-bert/bert-base-uncased`) took its place.
The stand-in gives wrong prompt tokens. Speed, memory, checkpoints and the test tool do not depend on the tokens.
The stand-in code is not in the repository. We deleted the checkpoints of these jobs.

| Check | Slurm job | Layout | Result |
|---|---|---|---|
| Training, 200 steps, 2 tasks | 26041025 | 1 GPU for each task, batch 32 | 4,079,375,152 trainable parameters. 3.36 s for each step. 43,055 MiB of GPU memory. Loss 0.70 in the first 100 steps, 0.34 in the last 100. |
| Checkpoint | 26041025 | | Model 8.2 GB, optimizer state 13.8 GB. The script removed the state of the first checkpoint after the second save. |
| Held-out test | 26041571 | 1 GPU for each task | 86 to 112 s for each checkpoint. |
| Training, 60 steps, 1 task | 26041757 | 4 GPUs, batch 8 for each process | Log line: `Effective batch size: 8 x 4 = 32`. 1.11 s for each step. 44,727 MiB on one GPU. |
| Continue from step 30 | 26041850 | 4 GPUs | The run continues to step 60. Learning rate at steps 40, 50, 60: 1.1e-05, 5.7e-06, 2.9e-06, as in the first job. |

The held-out test of the Dispense checkpoint after 200 steps ([`results/open_loop_standin_Dispense.json`](results/open_loop_standin_Dispense.json)):

| Prediction | Force error | Linear velocity error |
|---|---:|---:|
| Policy after 200 steps | 3.43 N (3.20 to 3.63) | 44.5 mm/s |
| Baseline `mean_action` | 3.66 N | 44.8 mm/s |
| Baseline `no_contact` | 2.85 N | 0 mm/s |

A policy after 200 steps knows about as much as the mean action. The tool shows that: both rows are close.
A trained policy must be below the `no_contact` row in force error. That row is the mean force of the held-out demonstrations.

Speed for each GPU layout ([`results/train_standin_Dispense.json`](results/train_standin_Dispense.json), [`results/train_standin_ddp_Dispense.json`](results/train_standin_ddp_Dispense.json)):

| GPUs for one task | Seconds for each step | Hours for 100,000 steps | GPU hours for one task |
|---:|---:|---:|---:|
| 1 | 3.36 | 93 | 93 |
| 4 | 1.11 | 31 | 123 |

Four GPUs for one task are 3.0 times as fast and cost 32 % more GPU hours.
A read-only sampler in job 26041757 measured one busy CPU core and 36 threads for each training process ([`results/cpu_sample_26041757.json`](results/cpu_sample_26041757.json)).
Before the `THREADS` variable, each process had 165 to 190 threads.

### Full training

| Item | Value |
|---|---|
| Job | Slurm 26041806, submitted 2026-11-30 with `tools/submit.sh --time=6-00:00:00 slurms/compvla_train.sh` and the real tokenizer |
| Layout | One node, 4 tasks, one H200 GPU for each task, batch 32 |
| First snapshot | Step 60 on each task: 3.32 to 3.35 s for each step and 43,059 MiB of GPU memory. Source: [`results/train_full_Erase.json`](results/train_full_Erase.json) and the three other files. |
| Expected length | About 93 hours for the training, then the held-out test of 10 checkpoints for each task |
| State | **Running.** No trained model and no held-out result exist yet. |

Each task writes its files when its training ends: `results/train_full_<Task>.json`, `results/open_loop_full_<Task>.json` and two figures in `figures/`.
Until then, `train_full_<Task>.json` holds a snapshot. This command makes a new snapshot:

```bash
source tools/env.sh
"$IMV_DATA/compvla/venv/bin/python" integrations/compvla/train_report.py --run full --task Erase
```

## Limits

| Limit | Fact |
|---|---|
| No robot | The test is open-loop. A small prediction error does not prove that the policy solves the task. On a robot, each error changes the next image. |
| No controller | The authors did not release the impedance controller. [`vla/vla_lab/compvla_methods.py`](../../vla/vla_lab/compvla_methods.py) has the control law of the paper as tested code, on a point mass only. |
| Small held-out sets | 7 to 15 episodes for each task. The intervals over episodes are wide. |
| Same operator, same scenes | The held-out episodes come from the same recording sessions as the training episodes. They test memorization, not a new scene. |
| One seed | Each model has one training run, as in the paper. |
| Baselines of the paper | This directory does not train pi0, ForceVLA or TA-VLA. The official code holds CompVLA only. |
| Gated tokenizer | A training job stops in its first minute when the tokenizer is not on disk. |
| License of the weights | The start weights carry the Gemma license. A model that this directory trains is a changed copy of them. It stays in `$COMPVLA_HOME`, not in git. |
