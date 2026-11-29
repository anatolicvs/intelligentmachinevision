# Lesson E: pi0.5 on LIBERO, with error bars

## Overview

LIBERO is a simulated table with a robot arm and household objects.
A task is one sentence, for example "put the bowl on the plate".
The policy sees two camera images and moves the arm.
The simulator checks the goal after each step. If the goal holds, the trial is a success.
A success rate is successes divided by trials. It is a count, and a count has an error bar.

Analogy: a driving test with 10 routes. The examiner starts each route from 50 marked places.
The score is the share of passed drives.
The same driver gets a different score on a second day. The error bar says how different.

This lesson closes one gap of the ICLR 2026 digest [`iclr26_vla.md`](../../third_party/_digests/iclr26_vla.md).
Its section "Not tested" says: "We trained and evaluated no VLA on these benchmarks."
Lesson A of that digest gives the statistics. This lesson gives the real trials.

| Question | Answer (measured on 2026-11-28 and 2026-11-29) |
|---|---|
| Which policy? | `pi05_libero`: the official openpi checkpoint of pi0.5 for LIBERO, 12.44 GB. We did not train it. |
| Which benchmark? | 4 LIBERO task suites x 10 tasks x 50 trials = 2,000 trials. |
| Our success rate | 1,933 of 2,000 trials: 96.65 %. The 95 % Wilson interval is 95.8 % to 97.4 %. |
| Published rate | 96.85 % (openpi `examples/libero/README.md:71`) |
| Verdict | Not distinguishable. Our rate minus the published rate is -0.2 points (interval -1.3 to +0.9). |
| Repeat with seed 8 | 1,932 of 2,000 trials: 96.60 %. 103 of the 2,000 trials changed their result. |
| Cost | 3 h 39 min of GPU time on four A100 nodes. The longest job took 1 h 25 min. The policy server uses 8,652 MiB of GPU memory. |
| Training path | Verified with 1,000 LoRA steps of pi0 on the LIBERO data. The loss goes from 0.1829 to 0.0403. Speed: 0.345 steps for each second. GPU memory: 33,382 MiB. This is no trained policy. |

![Success rate of each task suite with its interval, this run and the published rate](../figures/libero/libero_eval_suites.png)

Figure 1: blue is this run, orange is the published rate. Each line is a 95 % Wilson interval.
The numbers are in the first table of [Verification](#verification) and in [`libero_eval.json`](../figures/libero/libero_eval.json).

### Terms

| Term | Meaning in this lesson |
|---|---|
| Task suite | 10 tasks that test one kind of knowledge. |
| Task | One sentence and one goal. |
| Start state | Positions of all objects at the start. LIBERO stores 50 start states for each task. |
| Trial | One run of one task from one start state. The file names say "episode" for a trial. |
| Success | The simulator reports that all goal conditions hold. |
| Success rate | Successes divided by trials. |
| Wilson interval | The 95 % interval of a success rate, from lesson A. |
| Policy server | The process that holds the model on the GPU. |
| Client | The process that runs the simulator and asks the policy server for actions. |
| Action chunk | The 10 next actions that the policy server returns in one call. |
| Published rate | The rate in the openpi README. |
| Repeat | A second run of ours with seed 8. |

### What the four task suites test

The LIBERO README names 130 tasks in four task suites (`third_party/openpi/third_party/libero/README.md:28`).
openpi reports four sets of 10 tasks (`third_party/openpi/examples/libero/README.md:69-71`).
The column "What changes" is our reading of the 40 task sentences. The sentences are in the task table below.

| Task suite | What changes between its 10 tasks | Example task | Step limit |
|---|---|---|---:|
| `libero_spatial` | The place of the black bowl. The goal is the same: the bowl on the plate. | "pick up the black bowl next to the ramekin and place it on the plate" | 220 |
| `libero_object` | The object. The goal is the same: the object in the basket. | "pick up the milk and place it in the basket" | 280 |
| `libero_goal` | The goal. The task sentences name one cabinet, one stove, one bowl. | "open the middle drawer of the cabinet" | 300 |
| `libero_10` | All of it. 9 of the 10 tasks have two parts. | "turn on the stove and put the moka pot on it" | 520 |

Source of the step limits: `third_party/openpi/examples/libero/main.py:60-67`.

## Core Architecture

One Slurm job runs one task suite. The job has two processes on one GPU node.

```mermaid
flowchart LR
    subgraph JOB["Slurm job: slurms/vla_libero_eval.sh, one task suite, one GPU"]
        direction LR
        subgraph SRV["Policy server: openpi environment, Python 3.11, JAX"]
            CKPT[("checkpoint pi05_libero<br/>12.44 GB")] --> POL["libero_policy_server.py<br/>pi0.5, flow matching"]
        end
        subgraph CLI["Client: LIBERO environment, Python 3.8"]
            SIM["LIBERO simulator<br/>MuJoCo, EGL rendering"]
            CL["libero_eval_client.py"]
            SIM -- "2 images 256 x 256, gripper pose" --> CL
            CL -- "1 action = 7 numbers" --> SIM
        end
        CL -- "websocket on 127.0.0.1:<br/>2 images 224 x 224, 8 state numbers, task sentence" --> POL
        POL -- "action chunk: 10 actions" --> CL
    end
    CL --> EP[/"episodes_SUITE_JOB.jsonl<br/>one line for each trial"/]
    JOB --> RUN[/"run_SUITE_JOB.json<br/>gpu_SUITE_JOB.csv"/]
    CL --> VID[/"failure videos<br/>IMV_DATA folder"/]
    EP --> REP["libero_eval_report.py<br/>statistics of lesson A"]
    RUN --> REP
    PUB["published rates<br/>openpi README"] --> REP
    REP --> OUT[/"vla/figures/libero/<br/>libero_eval.json, 2 figures"/]
```

| Component | What it does | Code |
|---|---|---|
| Slurm script | Starts the policy server. Waits for `/healthz`. Runs the client. Stops the policy server. Writes the run summary. | [`slurms/vla_libero_eval.sh`](../../slurms/vla_libero_eval.sh) |
| Policy server | Loads the checkpoint. Answers each request with an action chunk. Listens on `127.0.0.1` only. | [`vla/tools/libero_policy_server.py`](../tools/libero_policy_server.py), openpi `scripts/serve_policy.py:88-117` |
| Client | Runs the trials. Writes one JSON line for each trial. | [`vla/tools/libero_eval_client.py`](../tools/libero_eval_client.py), openpi `examples/libero/main.py:48-186` |
| Simulator | Steps the physics at 20 actions for each second. Renders 2 cameras. Checks the goal. | LIBERO `libero/libero/envs/env_wrapper.py:14-36`, `bddl_base_domain.py:800-809` |
| Goal check | A success needs all goal conditions of the task file. | LIBERO `libero/libero/envs/problems/libero_tabletop_manipulation.py:135-143` |
| Report tool | Counts the successes. Adds the intervals. Compares with the published rates. | [`vla/tools/libero_eval_report.py`](../tools/libero_eval_report.py) |
| Statistics | Wilson interval, interval of a difference, exact power. | [`vla/vla_lab/benchmark_stats.py`](../vla_lab/benchmark_stats.py) (lesson A) |
| Checkpoint download | Fetches the checkpoint over HTTPS. Checks the size and the hash of each file. | [`vla/tools/openpi_fetch_checkpoint.py`](../tools/openpi_fetch_checkpoint.py) |

LIBERO paths are relative to `third_party/openpi/third_party/libero/`. openpi paths are relative to `third_party/openpi/`.

### One trial, step by step

Source: `vla/tools/libero_eval_client.py`. The order is the order of openpi `examples/libero/main.py:92-158`.

1. The client resets the simulator.
2. The client sets the start state with the number of the trial.
3. The client sends the action "do nothing" for 10 steps. The objects come to rest.
4. The client rotates the two images by 180 degrees. The training data has this rotation.
5. The client resizes the two images to 224 x 224 pixels.
6. The client sends the images, 8 state numbers and the task sentence to the policy server.
7. The policy server returns an action chunk of 10 actions.
8. The client executes the first 5 actions of the action chunk.
9. The simulator checks the goal after each action.
10. The trial ends as a success when the goal holds.
11. The trial ends as a failure at the step limit.

The 8 state numbers are the gripper position (3), the gripper rotation (3) and the two finger positions (2).

### The protocol numbers

| Number | Value | Source |
|---|---:|---|
| Trials for each task | 50 | openpi `examples/libero/main.py:38` |
| Start states for each task in LIBERO | 50 | counted with `get_task_init_states` for all 40 tasks |
| Seed of the simulator | 7 | openpi `examples/libero/main.py:45` |
| Steps without action at the start | 10 | openpi `examples/libero/main.py:37` |
| Image side from the simulator | 256 pixels | openpi `examples/libero/main.py:18` |
| Image side for the policy | 224 pixels | openpi `examples/libero/main.py:28` |
| Actions in an action chunk | 10 | openpi `src/openpi/training/config.py:745` |
| Actions that the client executes from an action chunk | 5 | openpi `examples/libero/main.py:29` |
| Numbers in one action | 7 | openpi `src/openpi/policies/libero_policy.py:95-100` |
| Flow-matching steps for one action chunk | 10 | openpi `src/openpi/models/pi0.py:222` |
| Actions for each second | 20 | LIBERO `libero/libero/envs/env_wrapper.py:27` |
| Training of the checkpoint | 30,000 steps with batch size 256 from `pi05_base` | openpi `src/openpi/training/config.py:744-762` |

A test compares the client numbers with `main.py`: `test_client_protocol_constants_are_the_constants_of_openpi_main`.

### Changes against openpi

The trial loop follows openpi `examples/libero/main.py` (Apache-2.0). These are the changes:

| Change | openpi | This lesson | Reason |
|---|---|---|---|
| Output | Logs the totals. | One JSON line for each trial. | An error bar needs the counts for each task. |
| Error of the policy server | Counts each later trial as a failure (`main.py:160-162`). | Stops the run with exit code 2. | A dead server must not lower the success rate. |
| Error of the simulator | Counts the trial as a failure. | The same. The JSON line stores the error text. | The same count, more information. |
| Tasks | All tasks of the task suite. | All tasks, or the tasks in `TASK_IDS`. | A smoke run needs 2 tasks. |
| Videos | One video for each task and result (`main.py:168-174`). | One video for each failure. | Failures teach the most. |
| Network interface | All interfaces (`scripts/serve_policy.py:113`). | `127.0.0.1` only. | Other hosts cannot send requests. |
| Installation | Docker, or `pip install -e` (`examples/libero/README.md:13-51`). | No Docker. `PYTHONPATH` points to the sources. | No `sudo` on the cluster. The openpi tree stays clean. |

## Prerequisites

All large files are below `$IMV_DATA/openpi/`. The next table calls this directory `$D`.
`IMV_DATA` is the folder for large data. `tools/env.sh` sets it from your site file, default `~/imv_data`.

| Item | Location | Size | License |
|---|---|---:|---|
| openpi, commit `215abfb` | `third_party/openpi` | | Apache-2.0 (`LICENSE`) |
| openpi environment (Python 3.11.18, jax 0.5.3) | `$D/venv` | 9.8 GB | |
| LIBERO, commit `f78abd6` | `third_party/openpi/third_party/libero` | 483 MB | MIT for the code (`LICENSE`). CC BY 4.0 for the datasets (`README.md:166-170`). |
| LIBERO environment (Python 3.8.20, mujoco 3.2.3, robosuite 1.4.1, numpy 1.22.4, torch 1.11.0+cu113) | `$D/libero_venv` | 5.1 GB | |
| Checkpoint `pi05_libero` | `$D/checkpoints/pi05_libero` | 12.44 GB, 16 files | See the next paragraph. |
| LIBERO configuration file | `$D/libero_config/config.yaml` | 5 lines | Ours. The Slurm script writes it. |
| GPU node | A100, L40S, H100 or H200 (compute capability 8.0 or higher). `tools/submit.sh` adds the partition and the constraint of your site file. | | |

License of the checkpoint: the bucket folder has no license file.
The openpi README states no license for the checkpoints.
The openpi repository has two license files: `LICENSE` (Apache-2.0) and `LICENSE_GEMMA.txt` (Gemma Terms of Use).
We use the checkpoint for this evaluation only. We do not publish it.

Install pixi (https://pixi.sh). Then run these commands one time, from the repository root, on a node with internet.
They write to `$D`.

```bash
D="${IMV_DATA:-$HOME/imv_data}/openpi"
export UV_CACHE_DIR=$D/uv_cache UV_PYTHON_INSTALL_DIR=$D/uv_python UV_PYTHON_PREFERENCE=only-managed

# 1. LIBERO sources (submodule of openpi)
git -C third_party/openpi submodule update --init third_party/libero

# 2. Python 3.8 environment for the simulator
pixi exec uv venv --python 3.8 $D/libero_venv
(cd third_party/openpi && pixi exec uv pip sync --python $D/libero_venv/bin/python \
    examples/libero/requirements.txt third_party/libero/requirements.txt packages/openpi-client/pyproject.toml \
    --extra-index-url https://download.pytorch.org/whl/cu113 --index-strategy=unsafe-best-match)

# 3. Checkpoint: print the size, then download and check each file
pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi05_libero --list
pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi05_libero
```

Three facts about this installation:

| Fact | Detail | Source |
|---|---|---|
| LIBERO asks a question at the first import. | It finds no configuration file, then it calls `input()`. A batch job has no keyboard. | LIBERO `libero/libero/__init__.py:65-71` |
| The fix | The Slurm script writes `config.yaml` and sets `LIBERO_CONFIG_PATH`. The openpi Dockerfile does the same. | `slurms/vla_libero_eval.sh`, openpi `examples/libero/Dockerfile:50-57` |
| 6 checkpoint files have no MD5 in the bucket. | They are uploads in parts. The bucket gives a CRC32C for them. The download tool checks it. | `$D/checkpoints/pi05_libero/_fetch_manifest.json`: 10 MD5, 6 CRC32C |

## Quickstart

Run all commands from the repository root.

```bash
# 1. Smoke run: 1 task suite, 2 tasks, 2 trials for each task (about 2 minutes on an A100)
tools/submit.sh --time=00:40:00 \
    --export=ALL,TASK_IDS=0-1,TRIALS=2,OUT_DIR="${IMV_DATA:-$HOME/imv_data}/openpi/libero_eval/smoke" \
    slurms/vla_libero_eval.sh

# 2. Full run: 4 task suites in 4 jobs, 10 tasks x 50 trials each
tools/submit.sh --array=0-3 slurms/vla_libero_eval.sh

# 3. Repeat with another seed, into a second directory
tools/submit.sh --array=0-3 --export=ALL,SEED=8,OUT_DIR=$PWD/vla/libero_eval/episodes_seed8 slurms/vla_libero_eval.sh

# 4. Report: table on the screen, JSON file and 2 figures in vla/figures/libero/
pixi run --frozen python vla/tools/libero_eval_report.py --repeat vla/libero_eval/episodes_seed8

# 5. Tests of this lesson (CPU, no LIBERO necessary)
pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_libero_eval_report.py vla/tests/test_openpi_train_log.py

# 6. Is our client the client of openpi? Three clients on the same 40 trials (about 21 minutes)
tools/submit.sh slurms/vla_libero_upstream_check.sh
```

`tools/submit.sh` adds the partition, the GPU constraint and the log folder of your site file (template: `tools/site.example.sh`).
Plain `sbatch` works too with your own options, for example `sbatch -p gpu --gres=gpu:1 slurms/vla_libero_eval.sh`.

Look at a failure. The client writes a video for each failure:

```bash
ls "${IMV_DATA:-$HOME/imv_data}/openpi/libero_eval/videos/"
```

Each directory there has the name of a Slurm job. A file name has the task suite, the task id and the trial.

## API/Interface

### Variables of `slurms/vla_libero_eval.sh`

| Variable | Default | Meaning |
|---|---|---|
| `SUITE` | `libero_spatial` | `libero_spatial`, `libero_object`, `libero_goal` or `libero_10`. In an array job, index 0 to 3 selects the task suite. |
| `TRIALS` | `50` | Trials for each task. LIBERO has 50 start states for each task. |
| `SEED` | `7` | Seed of the simulator. |
| `OUT_DIR` | `vla/libero_eval/episodes` | Directory of the output files. |
| `TASK_IDS` | empty: all 10 tasks | For example `0-1` or `0,3,7`. |
| `VIDEOS` | `failures` | `failures`, `all` or `none`. |
| `OPENPI_ROOT` | `$IMV_DATA/openpi` | Directory with `venv`, `libero_venv`, `checkpoints`, `cache`. |
| `CONFIG` | `pi05_libero` | openpi configuration name. |
| `CHECKPOINT` | `$OPENPI_ROOT/checkpoints/$CONFIG` | Checkpoint directory. |

### The two other Slurm scripts

| Script | What it does | Variables | Output |
|---|---|---|---|
| [`slurms/vla_libero_upstream_check.sh`](../../slurms/vla_libero_upstream_check.sh) | Runs openpi `main.py`, our client and our client again on trial 0 of each task. Tests the simulator alone for determinism. | `SUITES`, `SEED`, `HASHSEED`, `XLA_DETERMINISTIC`, `OUT`, `OPENPI_ROOT` | `vla/figures/libero/upstream_check.json` |
| [`slurms/vla_libero_train_check.sh`](../../slurms/vla_libero_train_check.sh) | Checks the training path: normalization statistics, a short LoRA fine-tune, a load test of the checkpoint. | `CONFIG`, `STEPS`, `EXP`, `MAX_FRAMES`, `BASE_PARAMS`, `OUT`, `OPENPI_ROOT` | `vla/figures/libero/train_check.json` |

The file header of each script lists the defaults.

### Output files

| File | Content |
|---|---|
| `$OUT_DIR/episodes_SUITE_JOB.jsonl` | One JSON line for each trial. |
| `$OUT_DIR/run_SUITE_JOB.json` | Node, GPU, times, peak GPU memory, exit code, commits. |
| `$OUT_DIR/gpu_SUITE_JOB.csv` | One line each 15 s: seconds, MiB in use on the GPU, MiB of the policy server. |
| `$OPENPI_ROOT/libero_eval/videos/JOB/*.mp4` | One video for each failure, 224 x 224 pixels, 10 frames for each second. |
| `$OPENPI_ROOT/logs/libero_server_JOB.log` | Log of the policy server. |
| `vla/figures/libero/libero_eval.json` | The report: task suites, average, 40 tasks, repeat, runtime. |
| `vla/figures/libero/libero_eval_suites.png`, `libero_eval_tasks.png` | Figures 1 and 2. |

### Keys of one trial line

| Key | Type | Meaning |
|---|---|---|
| `suite` | text | Task suite. |
| `task_id` | integer | 0 to 9. |
| `task` | text | Task sentence. |
| `trial` | integer | 0 to 49. Also the number of the start state. |
| `success` | true or false | The simulator reported the goal. |
| `steps` | integer | Actions of the policy that the simulator executed. A failure has the step limit. |
| `seconds` | number | Wall time of the trial. |
| `seed` | integer | Seed of the simulator. |
| `max_steps` | integer | Step limit of the task suite. |
| `infer_calls`, `infer_ms_mean`, `infer_ms_max` | numbers | Calls of the policy server, and the server time for a call in milliseconds. |
| `error` | text or null | Error text of the simulator. |
| `job`, `host` | text | Slurm job and node. |

The first 8 keys are the contract between the client and the report tool. A test checks it.

### Functions of the report tool

| Function | Input | Output |
|---|---|---|
| `read_episodes(paths)` | Episode files | List of trial lines. One trial in two files is an error. |
| `rate_row(successes, trials)` | Counts | Rate and Wilson interval in percent. |
| `published_successes(rate_percent, trials)` | A published rate | The success count, or an error if the rate does not fit the trial count. |
| `compare(successes, trials, pub_successes, pub_trials)` | Two counts | Difference in points, its interval, the verdict. |
| `build_report(episodes, runs)` | Trial lines and run summaries | The dictionary of `libero_eval.json`. |
| `repeat_rows(first, second)` | Two runs of ours | The rates of the repeat and the difference between the two runs. |

The verdict is "distinguishable" if the 95 % interval of the difference does not contain 0.
This is the decision rule of lesson A (`benchmark_stats.distinguishable`).

## Verification

### Measured: the four task suites

Run with seed 7, 50 trials for each task. Source: [`libero_eval.json`](../figures/libero/libero_eval.json), keys `suites` and `average`.

| Task suite | Successes / trials | Rate | 95 % Wilson interval | Published rate | Ours minus published, in points | Verdict |
|---|---:|---:|---:|---:|---:|---|
| `libero_spatial` | 492 / 500 | 98.4 % | 96.9 % to 99.2 % | 98.8 % | -0.4 (-2.1 to +1.2) | not distinguishable |
| `libero_object` | 488 / 500 | 97.6 % | 95.9 % to 98.6 % | 98.2 % | -0.6 (-2.5 to +1.3) | not distinguishable |
| `libero_goal` | 489 / 500 | 97.8 % | 96.1 % to 98.8 % | 98.0 % | -0.2 (-2.1 to +1.7) | not distinguishable |
| `libero_10` | 464 / 500 | 92.8 % | 90.2 % to 94.8 % | 92.4 % | +0.4 (-2.9 to +3.7) | not distinguishable |
| **Average** | 1,933 / 2,000 | 96.65 % | 95.8 % to 97.4 % | 96.85 % | -0.2 (-1.3 to +0.9) | not distinguishable |

How to read one row: the rate is the count in column 2. The interval says where the true rate can be.
The last number pair is the 95 % interval of the difference. If it contains 0, the verdict is "not distinguishable".

The published rates have no counts (`third_party/openpi/examples/libero/README.md:69-71`).
We assume 500 trials for each task suite: 10 tasks x 50 trials, the default of `examples/libero/main.py:38`.
Each published rate x 500 is a whole number: 494, 491, 490 and 462. Their sum is 1,937 of 2,000, or 96.85 %.
This fits the published average. It is evidence for the assumption, not a proof.

### Measured: each task

![Success rate of each task with its interval, four panels](../figures/libero/libero_eval_tasks.png)

Figure 2: one dot for each task. A line is the 95 % Wilson interval of 50 trials. The dashed line is 90 %.

| Count | Value |
|---|---:|
| Tasks | 40 |
| Tasks with 50 of 50 successes | 19 |
| Tasks under 90 % | 2 |
| Tasks with the whole interval under 90 % | 1 |
| Trials with a simulator error | 0 |

One task alone tells little: 49 of 50 is 98 %, with an interval from 89.5 % to 99.6 %.

| Task suite | Id | Task sentence | Successes / trials | Rate | 95 % Wilson interval |
|---|---:|---|---:|---:|---:|
| `libero_spatial` | 0 | pick up the black bowl between the plate and the ramekin and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 1 | pick up the black bowl next to the ramekin and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 2 | pick up the black bowl from table center and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 3 | pick up the black bowl on the cookie box and place it on the plate | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_spatial` | 4 | pick up the black bowl in the top drawer of the wooden cabinet and place it on the plate | **44 / 50** | **88 %** | 76.2 % to 94.4 % |
| `libero_spatial` | 5 | pick up the black bowl on the ramekin and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 6 | pick up the black bowl next to the cookie box and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 7 | pick up the black bowl on the stove and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 8 | pick up the black bowl next to the plate and place it on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_spatial` | 9 | pick up the black bowl on the wooden cabinet and place it on the plate | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_object` | 0 | pick up the alphabet soup and place it in the basket | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_object` | 1 | pick up the cream cheese and place it in the basket | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_object` | 2 | pick up the salad dressing and place it in the basket | 48 / 50 | 96 % | 86.5 % to 98.9 % |
| `libero_object` | 3 | pick up the bbq sauce and place it in the basket | 46 / 50 | 92 % | 81.2 % to 96.8 % |
| `libero_object` | 4 | pick up the ketchup and place it in the basket | 47 / 50 | 94 % | 83.8 % to 97.9 % |
| `libero_object` | 5 | pick up the tomato sauce and place it in the basket | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_object` | 6 | pick up the butter and place it in the basket | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_object` | 7 | pick up the milk and place it in the basket | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_object` | 8 | pick up the chocolate pudding and place it in the basket | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_object` | 9 | pick up the orange juice and place it in the basket | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_goal` | 0 | open the middle drawer of the cabinet | 47 / 50 | 94 % | 83.8 % to 97.9 % |
| `libero_goal` | 1 | put the bowl on the stove | 48 / 50 | 96 % | 86.5 % to 98.9 % |
| `libero_goal` | 2 | put the wine bottle on top of the cabinet | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_goal` | 3 | open the top drawer and put the bowl inside | 47 / 50 | 94 % | 83.8 % to 97.9 % |
| `libero_goal` | 4 | put the bowl on top of the cabinet | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_goal` | 5 | push the plate to the front of the stove | 48 / 50 | 96 % | 86.5 % to 98.9 % |
| `libero_goal` | 6 | put the cream cheese in the bowl | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_goal` | 7 | turn on the stove | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_goal` | 8 | put the bowl on the plate | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_goal` | 9 | put the wine bottle on the rack | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_10` | 0 | put both the alphabet soup and the tomato sauce in the basket | 46 / 50 | 92 % | 81.2 % to 96.8 % |
| `libero_10` | 1 | put both the cream cheese box and the butter in the basket | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_10` | 2 | turn on the stove and put the moka pot on it | 47 / 50 | 94 % | 83.8 % to 97.9 % |
| `libero_10` | 3 | put the black bowl in the bottom drawer of the cabinet and close it | 49 / 50 | 98 % | 89.5 % to 99.6 % |
| `libero_10` | 4 | put the white mug on the left plate and put the yellow and white mug on the right plate | 48 / 50 | 96 % | 86.5 % to 98.9 % |
| `libero_10` | 5 | pick up the book and place it in the back compartment of the caddy | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_10` | 6 | put the white mug on the plate and put the chocolate pudding to the right of the plate | 46 / 50 | 92 % | 81.2 % to 96.8 % |
| `libero_10` | 7 | put both the alphabet soup and the cream cheese box in the basket | 50 / 50 | 100 % | 92.9 % to 100.0 % |
| `libero_10` | 8 | put both moka pots on the stove | **31 / 50** | **62 %** | 48.2 % to 74.1 % |
| `libero_10` | 9 | put the yellow and white mug in the microwave and close it | 47 / 50 | 94 % | 83.8 % to 97.9 % |

![Eight frames of one failed trial](../figures/libero/failure_goal_task00_trial01.png)

Figure 3: a failure of `libero_goal` task 0, trial 1, "open the middle drawer of the cabinet". Time goes from left to right.
The arm pulls a drawer open. The simulator reports no success in 300 steps.
We did not find out which drawer it is.
Command: `vla/tools/libero_video_sheet.py`, see its file header.

### Measured: the repeat with seed 8

The best test of an error bar is a second run.
The policy, the tasks and the start states are the same. The seed of the simulator is 8, not 7.
Source: `libero_eval.json`, key `repeat`.

| Task suite | Seed 7 | Seed 8 | Rate, seed 8 | 95 % Wilson interval | Seed 7 minus seed 8, in points | Seed 7 against seed 8 | Seed 8 against published |
|---|---:|---:|---:|---:|---:|---|---|
| `libero_spatial` | 492 / 500 | 492 / 500 | 98.4 % | 96.9 % to 99.2 % | +0.0 (-1.7 to +1.7) | not distinguishable | not distinguishable |
| `libero_object` | 488 / 500 | 492 / 500 | 98.4 % | 96.9 % to 99.2 % | -0.8 (-2.7 to +1.0) | not distinguishable | not distinguishable |
| `libero_goal` | 489 / 500 | 489 / 500 | 97.8 % | 96.1 % to 98.8 % | +0.0 (-2.0 to +2.0) | not distinguishable | not distinguishable |
| `libero_10` | 464 / 500 | 459 / 500 | 91.8 % | 89.1 % to 93.9 % | +1.0 (-2.3 to +4.4) | not distinguishable | not distinguishable |
| **Average** | 1,933 / 2,000 | 1,932 / 2,000 | 96.60 % | 95.7 % to 97.3 % | +0.1 (-1.1 to +1.2) | not distinguishable | not distinguishable |

| Count over the two runs | Value |
|---|---:|
| Trials in the two runs (same task, same start state) | 2,000 |
| Trials with a different result | 103 |
| Trials that failed two times | 16 |
| Largest change of one task | `libero_10` task 8: 31/50 and 26/50 |
| Double failures that chance gives, with one failure rate for all trials | 2.3 |
| Double failures that chance gives, with one failure rate for each task | 10.7 |

Reading: seed 7 has 67 failures and seed 8 has 68. 51 of the 67 failures of seed 7 are successes with seed 8.
Thus a failure is in most cases not a property of the start state.
Failures follow the task: one rate for each task explains 10.7 of the 16 double failures.
The hard task is `libero_10` task 8, "put both moka pots on the stove".
Its counts are 31/50 with seed 7 and 26/50 with seed 8.
Note: the seed also moves some objects a little (`examples/libero/main.py:195`), so the two scenes are not identical.

### What the error bars mean

Take the claim "we reproduce 96.9 %". The published average is 96.85 %. The claim can mean four things:

| Reading of the claim | What our run says |
|---|---|
| "Our rate is 96.85 %." | No run can show this. Our rate is 96.65 %, with an interval from 95.8 % to 97.4 %. |
| "Our rate is not distinguishable from the published rate." | Yes. The difference is -0.2 points. Its interval is -1.3 to +0.9 points and contains 0. |
| "The two true rates differ by less than 1 point." | Not shown. The interval of the difference is not inside -1 to +1 points. |
| "pi0.5 solves 97 % of such tasks." | Not shown. LIBERO fixes the 40 tasks and their start states. The interval says nothing about new tasks. |

How sharp is this comparison? Lesson A gives the exact power of the decision rule:

| Comparison | Trials for each side | Smallest drop found in 80 % of the cases | Chance to find a drop of 1 point | False alarms |
|---|---:|---:|---:|---:|
| One task suite, near 98 % | 500 | 3.3 points | 16 % | 4.0 % |
| The four task suites, near 96.85 % | 2,000 | 1.7 points | 39 % | 4.9 % |

Thus this lesson can find a broken installation. It cannot confirm the second digit of 96.85 %.

What the interval does not cover:

| Not covered | Why it matters |
|---|---|
| The published trial count | We assume 500 for each task suite. With fewer trials the published interval is wider. |
| Dependent trials | The formulas assume independent trials with one rate. Here 10 tasks have 10 different rates, and LIBERO fixes the start states. |
| Another training run | We tested one checkpoint. A second training run gives a different policy. |
| New tasks, new objects, a real robot | The trials come from 40 fixed tasks in one simulator. |
| Hardware and software of the published run | Not stated in the openpi README. Ours: A100, jax 0.5.3, mujoco 3.2.3. |

### Runtime and GPU memory

Source: `libero_eval.json`, key `runtime`. It comes from the `run_*.json` files and from the trial lines.

| Task suite | Slurm job | Node, GPU | Server ready | Job time | Mean time of a trial | Mean steps | Policy calls | Median time of a policy call | Peak GPU memory: policy server | Peak GPU memory: all |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `libero_spatial` | 26016088 | `node-7edb`, A100-PCIE-40GB | 15 s | 44 min 33 s | 5.3 s | 106 | 10,749 | 80.8 ms | 8,652 MiB | 9,403 MiB |
| `libero_object` | 26016089 | `node-552a`, A100-PCIE-40GB | 15 s | 48 min 59 s | 5.8 s | 144 | 14,568 | 80.4 ms | 8,642 MiB | 9,331 MiB |
| `libero_goal` | 26016090 | `node-41d1`, A100-PCIE-40GB | 25 s | 41 min 12 s | 4.9 s | 115 | 11,708 | 81.3 ms | 8,640 MiB | 9,315 MiB |
| `libero_10` | 26016086 | `node-529c`, A100-PCIE-40GB | 26 s | 1 h 25 min | 10.1 s | 276 | 27,807 | 80.0 ms | 8,638 MiB | 9,769 MiB |

Sum of the four jobs: 3 h 39 min of GPU time for 2,000 trials and 64,832 policy calls.
The policy server needs 8,652 MiB of GPU memory. With the EGL renderer of the client the GPU holds 9,769 MiB.
JAX took memory as needed (`XLA_PYTHON_CLIENT_PREALLOCATE=false`), so these numbers are the real use.
The first policy call of a job takes 12.3 s to 13.8 s: JAX compiles the model.

### Is our client the client of openpi? Is a run deterministic?

We changed the client, so we must show that the trials are the same.
`slurms/vla_libero_upstream_check.sh` runs three clients on the same 40 trials (trial 0 of each task).
Each client gets a fresh policy server. The clients are: the unchanged openpi `main.py`, our client, our client again.

| Slurm job | Setting | Tasks | openpi and ours: same result | openpi and ours: same steps | Ours two times: same result | Ours two times: same steps | File |
|---|---|---:|---:|---:|---:|---:|---|
| 26017124 | default, 4 task suites | 40 | 39 | 6 | 39 | 7 | `upstream_check.json` |
| 26017125 | `PYTHONHASHSEED=0` for the clients, 2 task suites | 20 | 20 | 9 | 18 | 5 | `upstream_check_hashseed0.json` |
| 26017221 | `XLA_FLAGS=--xla_gpu_deterministic_ops=true` for the policy server, 2 task suites | 20 | 20 | 4 | 19 | 4 | `upstream_check_xla_deterministic.json` |
| 26017355 | default, `libero_goal` only | 10 | 10 | 4 | 10 | 5 | `upstream_check_sim.json` |
| 26017373 | default, `libero_goal` only | 10 | 9 | 2 | 9 | 2 | `upstream_check_images.json` |

Reading of job 26017124: openpi and our client give the same result in 39 of 40 tasks.
Two runs of our own client agree in 39 of 40 tasks.
The step counts are equal in only 6 and 7 tasks.
Mean steps: openpi 150.9, ours 155.2, ours again 154.3.
Thus the difference between the two clients is not larger than the difference between two runs of one client.
This check cannot show more, because a run is not deterministic:

| Question | Test | Result |
|---|---|---|
| Is the physics deterministic? | `vla/tools/libero_sim_determinism.py`: 150 fixed actions in 2 processes, hash of all simulator states | Yes. The hashes are equal in jobs 26017355 and 26017373. |
| Are the camera images deterministic? | The same 2 processes, hash of all images | No. The hashes differ in the 2 jobs. |
| How large is the image difference? | Third-person image of 256 x 256 x 3 values, job 26017373 | Step 1: 0 different values. Step 150: 3 of 196,608 values differ, by 1 of 255. |
| Does a fixed Python hash seed help? | `PYTHONHASHSEED=0` | No. See the table above. |
| Does a deterministic GPU mode of the policy server help? | `--xla_gpu_deterministic_ops=true` | No. See the table above. |

Thus the renderer is one cause: a few pixel values differ by 1 from process to process.
Our reading: the policy gets slightly different images and gives slightly different actions. Contacts make the difference larger.
We did not test if the policy server is a second cause.
Consequence: the seed does not fix the result of a trial. A success rate is a sample, also with a fixed seed.

### Checks

Dates: the jobs ran on 2026-11-28 and 2026-11-29. All nodes have an A100 GPU. The Slurm log of each job is `vla_libero_*_JOB.out`.

| Check | Command (from the repository root) | Result |
|---|---|---|
| Checkpoint | `pixi run --frozen python -I vla/tools/openpi_fetch_checkpoint.py pi05_libero` | 16 files, 12.44 GB: 10 checked by MD5, 6 by CRC32C. |
| CRC32C check itself | A second library (`crc32c`) on one 2.4 GB file, and the test text "123456789" | The two libraries agree. The test text gives the known value. |
| openpi tree stays clean | `git -C third_party/openpi status --short` | No output. |
| Smoke run | Command 1 of the [Quickstart](#quickstart) | Job 26016014: 4 of 4 trials, 1 min 37 s. |
| Smoke run with videos | Command 1 with `SUITE=libero_10,VIDEOS=all` in the `--export` list | Job 26016063: 4 of 4 trials, 4 videos, 1 min 21 s. |
| Full run, seed 7 | Command 2 of the Quickstart | Jobs 26016086, 26016088, 26016089, 26016090: COMPLETED, 2,000 trials, no simulator error. |
| Repeat, seed 8 | Command 3 of the Quickstart | Jobs 26016212, 26016213, 26016230, 26016260: COMPLETED, 2,000 trials. |
| Client against openpi `main.py` | Command 6 of the Quickstart | Job 26017124, `node-2880`, 20 min 51 s. See the section above. |
| Training path | `tools/submit.sh slurms/vla_libero_train_check.sh` | Job 26018133, `node-b77d`, COMPLETED in 55 min 52 s: "training path verified". |
| Report | Command 4 of the Quickstart | Wrote `libero_eval.json` and 2 figures. |
| Tests of this lesson | Command 5 of the Quickstart | 37 passed: 30 for the report, 7 for the training log. |
| All tests in `vla/tests` | `pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests` | 149 passed, 6 skipped. |
| Code check | `pixi exec ruff check --isolated --line-length 160 --select E,F,W,B` on the new Python files | All checks passed. |
| This file | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py vla/libero_eval/README.md` | Exit status 0: no long sentence. |

What the tests cover (37 tests, CPU only, synthetic trial lines):

| Group | Tests |
|---|---|
| Trial files | Keys of a line, empty lines, one trial in two files is an error, a missing key is an error. |
| Published rates | The 4 rates fit 500 trials and give 96.85 %. The numbers equal the openpi README. |
| Protocol numbers | Step limits, wait steps, image size, replan interval and seed equal openpi `main.py`. |
| Statistics | `rate_row` equals the Wilson interval of SciPy. `compare` gives the verdict of lesson A. |
| Report | Counts of task suites and tasks, tasks under 90 %, an incomplete task suite gives no average. |
| Repeat | Differences between two runs, changed trials, largest task change. |
| Tools | Task id parser, frame selection of the video sheet, the command line of the report. |
| Training log | Step lines, rate without the compile step, GPU peaks, checkpoint list, verdict rules. |

### Training path

This check answers one question. Can this cluster run the openpi fine-tuning code on the LIBERO data?
It makes no policy: 1,000 steps are 3 % of the 30,000 steps of the config.
Verdict of `vla/tools/openpi_train_log.py`: **training path verified**.
The verdict needs a lower loss at the end and a saved checkpoint with parameters.

Run the check from the repository root:

```bash
tools/submit.sh slurms/vla_libero_train_check.sh
```

| Item | Value | Source |
|---|---|---|
| Slurm job | 26018133 on `node-b77d`, A100 80GB PCIe with 81,920 MiB | `train_check.json` |
| Config | `pi0_libero_low_mem_finetune`: pi0 with LoRA adapters, batch size 32, no moving average of the weights | openpi `src/openpi/training/config.py:678-698` |
| Base weights | `pi0_base`: 33 files, 12.01 GB, each file checked by MD5 | `$D/checkpoints/pi0_base/_fetch_manifest.json` |
| Data | `physical-intelligence/libero`: 1,693 episodes, 273,465 frames, 40 tasks, 10 frames for each second | `meta/info.json` of the dataset |
| Data size and license | 1,693 Parquet files, 34.94 GB, CC-BY-4.0. The images are in the Parquet files: no video decoding, no FFmpeg. | Hub listing, files on disk |
| Normalization statistics | From a random sample of 20,000 frames, 4 min 45 s | `train_check.json` |
| Loss at step 0 | 0.1829 | training log |
| Loss at step 950 (mean of the last 50 steps) | 0.0403 | training log |
| Speed | 0.345 steps for each second, or 2.90 s for a step. Step 0 with the compile time is not in this number. | training log |
| Training time | 50 min 31 s for 1,000 steps, with model load, compile and checkpoint save | `train_check.json` |
| Peak GPU memory | 33,382 MiB for the training process | `gpu_26018133.csv` |
| Checkpoint | Step 999: `_CHECKPOINT_METADATA`, `assets`, `params`, `train_state`; 37 files, 9.38 GB | `train_check.json`, key `checkpoints` |
| Load test | The checkpoint loads as a policy. One inference on the openpi example input gives finite actions. Exit code 0. | job log |
| Clean-up | We deleted this checkpoint on 2026-11-29 to free disk space. The job log and `train_check.json` remain. Run the job again to make a new checkpoint. | `$D/train/logs/` |

Loss of the training log. Step 0 is one step. Each later value is the mean of the 50 steps before it.

| Step | 0 | 50 | 100 | 250 | 500 | 750 | 950 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loss | 0.1829 | 0.1356 | 0.1155 | 0.0725 | 0.0493 | 0.0426 | 0.0403 |

What we learned on the way:

| Fact | Detail |
|---|---|
| No FFmpeg necessary | This dataset stores images, not videos. The failed openpi test of lesson D decoded a video (`pytest_26014788_src.log`). |
| The hub limits anonymous downloads | The first download stopped after 496 of 1,693 files with HTTP 429. The header of the Slurm script has the command that worked. |
| The first load copies the data | LeRobot writes an Arrow copy of 33 GiB to `$D/hf_home/datasets`. You can delete it after the run. We deleted it on 2026-11-29; the next run writes it again. |
| The training log has carriage returns | openpi prints one in front of each "Step" line. The log tool reads bytes for this reason. |
| openpi has no LoRA config for pi0.5 on LIBERO | `pi05_libero` is a full fine-tune with batch size 256 (`config.py:744-762`). We used the pi0 LoRA config. |

### Not tested

| Item | Reason |
|---|---|
| Other policies (pi0, pi0-FAST, OpenVLA, others) | We ran one checkpoint: `pi05_libero`. |
| `libero_90` | openpi publishes no rate for it. The client supports it. |
| The published trial count | Not stated by openpi. We assume 500 for each task suite. |
| More than 2 seeds | Seeds 7 and 8 only. |
| The cause of each failure | We looked at 8 frames of one failure. No analysis of the 67 failure videos of seed 7. |
| The policy server as a cause of non-determinism | Not isolated. We tested the simulator alone and 2 settings. |
| L40S, H100 and H200 nodes for the evaluation | All evaluation jobs got A100 nodes. |
| EGL on V100 nodes | Not tried. The Slurm constraint excludes V100. |
| The Docker path of openpi | Not used: no Docker and no `sudo` on the cluster. |
| openpi's own checkpoint download (`gsutil`) | Not used. Our tool fetched the checkpoint over HTTPS. |
| The license terms of the checkpoint | Not clarified. See [Prerequisites](#prerequisites). |
| Dependent trials | The intervals assume independent trials. We have no model for the dependence. |
| A real robot, other benchmarks (CALVIN, SIMPLER) | Not run. |
| The success rate of the 1,000-step checkpoint | Not evaluated. The check proves the training path, not a policy. |
| A full training run (30,000 steps) | Not run. At the measured speed it needs about 24 hours on one A100. |
| Fine-tuning of pi0.5 (`pi05_libero`, batch size 256) | Not run. openpi states more than 70 GB of GPU memory for a full fine-tune (`README.md:30`). |
| Normalization statistics from all frames | Not computed. The check used a random sample of 20,000 of 273,465 frames. |
| The PyTorch training path of openpi, and a restart from a checkpoint | Not run. |
| H100 and H200 nodes for the training check | Not used. The job got an A100 with 80 GB. |
