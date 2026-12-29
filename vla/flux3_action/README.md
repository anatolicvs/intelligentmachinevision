# FLUX 3 Action: a World Action Model on DROID, and a Local Collect, Train, Serve, Evaluate Loop

All numbers on this page come from the Slurm job [`slurms/flux3_action.sh`](../../slurms/flux3_action.sh) and the files in [`results/`](results/).

FLUX 3 Action (Black Forest Labs) reads three camera images, the joint state of a Franka arm and one instruction.
It writes the next 32 joint targets: 2.13 s of motion at 15 Hz.
One 7B transformer denoises these 32 actions together with 8 future video latents.
This lesson does three things with the released DROID policy:

1. It measures the policy on recorded DROID episodes: action error, chunk latency and GPU memory of four packages.
2. It runs the policy in a MuJoCo task with the same cameras, state and action contract.
3. It runs a small copy of the loop of a hosted robot-policy service. The loop collects demonstrations,
   fine-tunes, serves and evaluates. The failures decide what to collect next.

## 1. Overview

### 1.1 Questions

| Question | Section |
|---|---|
| How close are the predicted chunks to the recorded DROID commands, for each package and sampler setting? | 6 |
| What does each package cost in latency and GPU memory on one H200? | 6 |
| Does the released policy solve a simulated task with the DROID contract without training? | 8 |
| How much does a LoRA on 100 simulated demonstrations help? | 8 |
| Do demonstrations on failure seeds help more than demonstrations on random seeds? | 8 |
| What does network delay do when the robot does not wait for the policy? | 9 |

### 1.2 Stage map

| Stage | What it does | Hardware | Output under `$F3/runs/RUN/` |
|---|---|---|---|
| `check` | local files, both environments, GPUs | CPU | log |
| `droid` | 14 offline runs on recorded DROID windows, one queue per GPU | 4 GPUs | `droid/*.json`, `droid_report.json` |
| `collect1` | 100 expert demonstrations (2 tasks x 50 seeds), parallel to `droid` | CPU cores, EGL | `data/round1` |
| `zeroshot` | the released policy in MuJoCo, 400 test episodes | 4 GPUs x 3 workers, 16 episodes per call | `eval/zero_shot.json` |
| `probe` | 3 LoRA steps for each batch size; the largest that fits sets the batch | 4 GPUs | `probe.tsv` |
| `train1` | LoRA on round 1, one rank per GPU | 4 GPUs | `train/round1` |
| `eval1` | round-1 adapter on 400 mining episodes and 400 test episodes | 4 GPUs x 3 workers | `eval/mine_1.json`, `eval/round1.json` |
| `collect2` | round 2 = round 1 + expert demonstrations on the failed mining seeds | CPU cores | `data/round2` |
| `control` | the same number of new demonstrations on random seeds; train and evaluate | all | `eval/round2_random.json` |
| `train2`, `eval2` | LoRA on round 2; test episodes | 4 GPUs | `eval/round2.json` |
| `serve` | round-2 adapter behind the gateway; the simulation runs on during inference | 4 GPUs | `eval/serve.json` |
| `report` | JSON tables and figures | CPU | [`results/`](results/) |

## 2. Terms

| Term | Meaning on this page |
|---|---|
| Chunk | The 32 actions of one policy call. |
| Package | One released checkpoint: `root`, `gd`, `sd` or `fp8r`. |
| Stream | One group of tokens with its own input layer: text, observed video, future video, state, actions. |
| Window | One DROID time step `s` with its three images, its state and the 32 recorded commands `s .. s+31`. |
| Hold baseline | The current state repeated 32 times as the command. |
| Test seeds | MuJoCo layouts 10000-10199 of each task. No demonstration uses them. |
| Mining seeds | Layouts 20000-20199. The round-1 policy runs on them; its failures choose the round-2 data. |
| Round | One pass of collect, train and evaluate. |
| Gateway | A WebSocket server around one policy; one request per chunk. |
| Real-time episode | The simulation does not wait for the policy: the arm holds its last command during the latency. |

## 3. Core Architecture

### 3.1 The model in four equations

Flow matching on all denoised tokens, video `v` and actions `a`, with noise `e ~ N(0, I)`:

```
x_t = t e + (1 - t) x_0                                    x_0 at t = 0, noise at t = 1
target = e - x_0                                           the network predicts this velocity
loss = 1.0 * mean_video |f(x_t) - target|^2 + 0.5 * mean_action |f(x_t) - target|^2
```

Fine-tuning draws two times for each window (`configuration_flux3.py:111-115`, `:162-166`; `modeling_flux3.py:479-484`):

| Stream | Time |
|---|---|
| Actions | `t_a`: logit-logistic with width 0.75, then the shift 42 |
| Future video | `t_v = sigmoid(N(1.08, 1))` |
| Observed frame, state, text | 0 |

Sampling solves the flow ODE from `t = 1` to `t = 0` with Cosmos UniPC (order 2) on the grid

```
sigma_i = 5 s_i / (1 + 4 s_i),   s_i = linspace(0.999, 0, n + 1)        n = 4: ticks 999, 937, 833, 624
```

Guidance is per stream, with the empty instruction as the unconditional input:

```
f_video  = f(x | "") + 4 (f(x | text) - f(x | ""))
f_action = f(x | "") + 1 (f(x | text) - f(x | "")) = f(x | text)
```

The action stream takes the conditional prediction. It still depends on the video guidance.
From the second step on, the action tokens attend to video tokens that the guided updates moved.

### 3.2 Data contract

| Field | Value | Source |
|---|---|---|
| Cameras | wrist, exterior 1, exterior 2: RGB 360 x 640, keys `observation.images.wrist_image_left`, `exterior_image_1_left`, `exterior_image_2_left` | package `config.json` |
| Canvas | wrist on top, both exteriors at half size below: 540 x 640, reflect padded to 544 x 736 | `f3/packing.py:137-180` |
| State | 7 joint positions (rad), gripper closed fraction (0 open, 1 closed) | `config.json`, Cosmos3-DROID |
| Action | 32 x 8: absolute joint targets (rad), gripper command, 15 Hz | `config.json` |
| Normalization | identity; inside, the model multiplies actions by 2 and flips the gripper to `1 - x` | `config.json` |

### 3.3 Tokens of one chunk

| Stream | Tokens | Time ids on a 10 ms clock |
|---|---|---|
| Instruction | 80: the chat template gives 15 tokens for `put the red cube in the bowl`, padded to a multiple of 80 | 0 |
| Observed frame | 17 x 20 = 340 | 0 |
| Future video | 8 latent frames x 340 = 2720 | 26, 53, 80, ..., 213 (`floor(400 i / 15)`) |
| State | 1 | 0 |
| Actions | 32 | 6, 13, 20, 26, ..., 213 (`floor(100 (k + 1) / 15)`) |

The last action and the last latent frame share id 213: both describe the scene 32/15 s after the observation.

### 3.4 Packages

| Package | Sampler | Network calls per chunk | Weights |
|---|---|---|---|
| `root` | 4 steps, guidance 4 / 1 | 8 | BF16, 6,947,058,944 parameters |
| `gd` | 4 steps, guidance 1 / 1 (guidance distilled) | 4 | BF16 |
| `sd` | 1 step (tick 999) | 1 | BF16 |
| `fp8r` | as `root` | 8 | 335 linear weights in FP8 E4M3 with one FP32 scale per row; the DROID action layers in BF16 |

LeRobot 0.7 loads the BF16 packages. The `fp8r` package needs the flux-action code: its `config.json` uses the native schema.

### 3.5 The loop

<p align="center">
  <img src="assets/flow_vla-flux3-action-loop.png" alt="collect1 records scripted expert demonstrations on the CPU. train1 trains a LoRA on 4 GPUs. eval1 runs the test seeds and the mining seeds. The failed mining seeds go to collect2: round 1 plus failure demonstrations. The control arm takes the same count of fresh seeds: random demonstrations, a LoRA and an evaluation. train2 trains a LoRA on 4 GPUs; eval2 runs the test seeds, and serve puts the adapter behind a WebSocket gateway (sync, rt 0, 50 and 150 ms)." width="920">
</p>

*Read the top row from left to right. The arrow under eval1 starts the control arm with the same count of fresh seeds; train2 feeds both eval2 and the gateway.*

The control arm adds the same number of demonstrations on fresh random seeds.
The difference between the two round-2 adapters measures the value of failure-driven selection.

## 4. Prerequisites

| Item | Value |
|---|---|
| Model access | Accept the license of `black-forest-labs/flux-3-action-droid` and `black-forest-labs/flux-3-action-base` on the Hub with your account. |
| Token | `HF_TOKEN` in a file that you source at run time. |
| GPUs | 4 GPUs with 80 GB or more for the full job; one root package needs about 32 GB. |
| Disk | 46 GB (DROID packages), 11 GB (encoders), 0.8 GB (DROID sample), demonstrations and checkpoints of the runs. |
| Environments | Two uv environments: LeRobot 0.7.0 and flux-action at a pinned commit (section 13). |

## 5. Quickstart

```bash
# 1. Environments, one time (internet)
bash vla/flux3_action/install_env.sh
F3=$IMV_DATA/flux3_action

# 2. Access and downloads, one time (internet). Exit code 3: a gated repository is closed for this token.
TOKEN_FILE=~/.config/hf/token.env
set -a; source "$TOKEN_FILE"; set +a
$F3/venv/bin/python -m vla.flux3_action.preflight
$F3/venv/bin/python -m vla.flux3_action.fetch

# 3. Tests (CPU, 58 tests across 7 files)
$F3/venv/bin/python -m pytest -q vla/flux3_action/tests

# 4. A pilot of all stages with tiny sizes (4 GPUs)
sbatch --time=02:00:00 --export=ALL,SMOKE=1,RUN=smoke,WPG=1 slurms/flux3_action.sh

# 5. The full run (4 GPUs, 16 h time limit)
sbatch slurms/flux3_action.sh

# 6. Tables and figures again from an existing run
$F3/venv/bin/python -m vla.flux3_action.report --run "$F3/runs/main" --out vla/flux3_action/results
$F3/venv/bin/python -m vla.flux3_action.figures --results vla/flux3_action/results

# 7. Training curves and success rates of the LoRA runs
tensorboard --logdir "$TENSORBOARD_ROOT/flux3_action"
```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `flux3_action`. Read `train/loss` first, then `eval/eval_loss` on held-out episodes.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match flux3_action/    # step, loss and remaining time in the terminal
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## 6. Offline: recorded DROID windows

Data: the pinned Cosmos3-DROID sample of flux-action (`docs/prepare.md`), first data and video files of `success`.
27 episodes lie in them completely; 26 have a window that the keep ranges allow.
The full job takes 4 evenly spaced windows per episode (104 windows).
The pilot run (`SMOKE=1`, job `26236639`, plus four initial runs from `26235976`) evaluates 1 window per episode (26 windows).

One window gives the inputs at frame `s` and the 32 recorded commands `s .. s+31`.
The measure is the mean absolute error of the 7 arm joints over the chunk, in rad.
The hold baseline repeats the state at `s`. The 95 % interval is a bootstrap over windows.
Latency measures one `predict` call with CUDA synchronization after 2 warmup calls, alone on its GPU.
It includes text encoding, VAE encoding and all sampler steps.

### 6.1 Pilot measurements (26 DROID windows, H200 NVL)

Hold baseline arm MAE across the 26 windows: `0.1399 rad` ([`results/droid.json`](results/droid.json)).

| Run | Loader | Steps | CFG (v/a) | Arm MAE (rad) [95 % CI] | Gripper MAE | p50 (s) | Load / peak (GiB) | Throughput |
|---|---|---:|---:|---|---:|---:|---:|---:|
| `root` | LeRobot | 4 | 4 / 1 | `0.0485` [0.0429, 0.0539] | `0.011` | `1.023` | `23.6` / `31.4` | n/a |
| `root_native` | native | 4 | 4 / 1 | `0.0478` [0.0423, 0.0530] | `0.011` | `0.711` | `23.6` / `24.2` | `1.41 win/s` |
| `root_b16` (batch 16) | LeRobot | 4 | 4 / 1 | `0.0481` [0.0427, 0.0533] | `0.011` | `1.022` | `23.6` / `34.4` | `1.05 win/s` |
| `root_g2a1` | LeRobot | 4 | 2 / 1 | `0.0469` [0.0406, 0.0533] | `0.011` | `1.026` | `23.6` / `31.4` | n/a |
| `root_steps1` | LeRobot | 1 | 4 / 1 | `0.0328` [0.0296, 0.0361] | `0.010` | `0.491` | `23.6` / `31.4` | `2.05 win/s` |
| `gd` | LeRobot | 4 | 1 / 1 | `0.0419` [0.0374, 0.0467] | `0.012` | `0.668` | `23.6` / `31.4` | n/a |
| `sd` | LeRobot | 1 | 1 / 1 | `0.0361` [0.0319, 0.0403] | `0.007` | `0.400` | `23.6` / `31.4` | `2.53 win/s` |
| `fp8r` | native | 4 | 4 / 1 | `0.0498` [0.0441, 0.0555] | `0.004` | `0.927` | `17.4` / `18.1` | n/a |

![Offline DROID arm joint error over the chunk, sampler steps and guidance](results/droid.png)

- Every released package reduces arm error to `23 %`–`36 %` of the hold baseline (`0.1399 rad`).
- `root_native` cuts single-chunk p50 latency by 30 % (`0.711 s` vs `1.023 s`) and peak memory by `7.2 GiB`.
- `fp8r` reduces peak allocated memory to `18.1 GiB` while keeping arm MAE within the `root` confidence interval.
- Batched `root_b16` matches single-window `root` within `0.0051 rad` mean (`0.0543 rad` max) at `+3.0 GiB` peak.
- One-step runs (`root_steps1`, `sd`) reach lower offline L1 error because they shrink toward the conditional mean.

## 7. The MuJoCo task

`sim.py` builds the scene: the Panda arm and hand of MuJoCo Menagerie, a table, an open bowl and two cubes.
The instruction names one cube: "put the red cube in the bowl" or "put the green cube in the bowl".
The seed sets the positions of the bowl and the cubes. All three lie in a 0.28 m x 0.48 m area.
Centers: cube to bowl at least 0.15 m, cube to cube at least 0.10 m.

| Item | DROID | This task |
|---|---|---|
| Cameras | wrist, two exterior, 360 x 640 | wrist on the hand, two exterior in front at the left and the right, 360 x 640 |
| State | 7 joint angles (rad), gripper closed fraction | the same |
| Action | 7 absolute joint targets, gripper command, 15 Hz | the same; the finger servo gets `(1 - g) * 255` |
| Gripper | Robotiq 2F-85 | Franka hand |

One control step holds the action for 1/15 s: 68 physics steps of 0.98 ms.
An episode ends at success or after 300 steps (20 s).
Success: the target cube is inside the bowl, at rest, and no finger touches it.

The scripted expert plans top-down grasps with damped least-squares inverse kinematics.
It moves between waypoints with a minimum-jerk profile and starts from any state.
`collect.py` runs the expert on many cores and writes a LeRobot v3 dataset with the camera keys of DROID.
It checks that every camera has one video frame per row.

## 8. The loop: zero shot, round 1, round 2

| Step | Data | Policy |
|---|---|---|
| Zero shot | none | the `root` package |
| Round 1 | 100 expert demonstrations: seeds 0-49 of each task | LoRA on round 1 |
| Mining | 400 episodes of the round-1 adapter on seeds 20000-20199 | gives the failed seeds |
| Round 2 | round 1 + expert demonstrations on up to 100 failed mining seeds | LoRA on round 2 |
| Control | round 1 + the same number of demonstrations per task on new seeds 30000+ | LoRA on the control set |

All adapters see the same 400 test episodes (seeds 10000-10199 of each task).
The interval of a success rate is the 95 % Wilson interval.

The LoRA follows the recipe `lora.json` of the DROID package.
It puts rank-32 adapters on the attention and MLP projections of all DiT blocks.
Learning rate 1e-4, gradient clipping 1, caption dropout 0.1.
The fresh DROID input and output layers train in full (`modeling_flux3.py:243-249`).
Three choices differ from the recipe:

| Setting | Recipe | Here | Reason |
|---|---|---|---|
| Batch | 2 per GPU, 4 accumulation steps | the largest batch per GPU that fits (`probe`), no accumulation | use the GPU memory |
| Length | 10,000 steps | a fixed number of training windows: `SAMPLES / (batch x GPUs)` steps | the same data budget for every batch size |
| EMA | `{"enable": true, "decay": 0.999}` | constant EMA, decay `1 - 10 / steps`, at most 0.999 | LeRobot 0.7 does not parse the recipe block; the time constant stays a tenth of the run |

The evaluation uses the EMA weights (`checkpoints/last/pretrained_model_ema`).

### 8.1 Pilot training and closed-loop measurements (job 26236639, SMOKE=1)

The pilot job (`SMOKE=1`, 4 x H200 NVL) trains LoRA rank 32 (`136,839,168` learnable of `7,083,898,112` parameters).
It runs batch 32 per GPU (128 global) for 20 steps (`2,560` windows) on 8 to 12 expert demonstrations ([`results/training.json`](results/training.json)).

| Run | Demos (red/green) | Frames | Wall (s) | GPU-h | Train loss (step 5 -> 20) | Eval loss (step 5 -> 20) | Action MSE (step 5 -> 20) |
|---|---:|---:|---:|---:|---|---|---|
| `round1` | 8 (4 / 4) | 722 | 731 | `0.81` | `0.305 -> 0.225` | `0.2974 -> 0.2147` | `0.247 -> 0.099` |
| `round2_random` | 12 (4 / 8) | 1,092 | 725 | `0.81` | `0.311 -> 0.227` | `0.2897 -> 0.2012` | `0.258 -> 0.102` |
| `round2` | 12 (4 / 8) | 1,075 | 725 | `0.81` | `0.292 -> 0.220` | `0.2967 -> 0.2119` | `0.222 -> 0.092` |

All three runs write clean scalars to TensorBoard under `$TENSORBOARD_ROOT/flux3_action/` with zero NaN values.
Eval loss drops monotonically in all three rounds.
The pilot closed loop ([`results/sim.json`](results/sim.json)) exercises every stage, but 20 steps do not yet reach grasp success:

| Evaluation | Episodes | Success | 95 % Wilson CI | Chunk p50 (s) | Chunk p95 (s) |
|---|---:|---:|---|---:|---:|
| `zero_shot` (job `26235976`) | 4 | `0/4` | `[0.000, 0.490]` | `1.010` | `1.707` |
| `mine_1` (batch 2) | 8 | `0/8` | `[0.000, 0.324]` | `2.803` | `3.420` |
| `round1` (batch 2) | 8 | `0/8` | `[0.000, 0.324]` | `2.807` | `3.088` |
| `round2_random` (batch 2) | 8 | `0/8` | `[0.000, 0.324]` | `2.809` | `3.097` |
| `round2` (batch 2) | 8 | `0/8` | `[0.000, 0.324]` | `2.809` | `3.092` |

![Closed-loop success rates and 95 % Wilson intervals in the pilot run](results/loop.png)

The pilot script used `head -n 4` on `failed_seeds.txt`, which picked four green failures and zero red failures.
`slurms/flux3_action.sh` now selects failed seeds round-robin across tasks.
Non-zero closed-loop comparison between failure mining and random data awaits the full `SMOKE=0` run (`100+` demos, `40,000` windows).

## 9. Serving and network delay

`gateway.py` serves one policy over a WebSocket. One msgpack request per chunk carries the three images,
the state and the instruction. The client sleeps half of the added delay before the request and half after the answer.

| Condition | Simulation during the call | Added delay | Pilot success | Client p50 (s) | Server p50 (s) |
|---|---|---:|---:|---:|---:|
| `sync 0` | waits | 0 ms | `0/2` | `1.544` | `1.543` |
| `rt 0` | runs on: arm holds last command | 0 ms | `0/2` | `1.497` | `1.496` |
| `rt 50` | runs on: arm holds last command | 50 ms | `0/2` | `1.551` | `1.500` |
| `rt 150` | runs on: arm holds last command | 150 ms | `0/2` | `1.649` | `1.498` |

In a real-time episode a chunk starts at the action whose time the latency has reached:
`start = ceil(latency x 15)`. Each gateway has its GPU alone, and one client sends one chunk request at a time.
Measured client latency matches `server_s + delay_ms` within `~1.5 ms` of WebSocket and msgpack overhead ([`results/sim.json`](results/sim.json)).

## 10. Resources and cost

The job logs `nvidia-smi` (utilization, memory, power) and `vmstat` every 15 s for the whole job.
`report.py` gives for each stage the mean GPU utilization, the peak GPU memory and the CPU load.
Training throughput (windows per second), the peak allocated memory and the losses come from the LeRobot log
and from TensorBoard.

### 10.1 LoRA batch probe and stage profile (4 x H200 NVL, 140.4 GiB)

| Batch / GPU | Global batch | Exit | Probe peak alloc (GiB) | Update (s) | Steady throughput |
|---:|---:|---:|---:|---:|---:|
| 8 | 32 | 0 | `41.94` | `5.580` | `5.73 win/s` |
| 16 | 64 | 0 | `57.76` | `11.071` | `5.78 win/s` |
| 24 | 96 | 0 | `73.57` | `16.667` | `5.76 win/s` |
| 32 | 128 | 0 | `89.39` | `22.230` | `5.76 win/s` |
| 48 | 192 | 1 (OOM) | n/a | n/a | n/a |

Memory grows linearly by `+15.82 GiB` per `+8` batch per GPU ([`results/training.json`](results/training.json)).
Eval and EMA add `+8.16 GiB` allocated during training (`89.39 -> 97.55 GiB`) plus `~10 GiB` caching overhead (`107.55 GiB` `nvidia-smi`).
`slurms/flux3_action.sh` therefore caps probe selection at `78 %` of GPU memory (`~88–91 %` real VRAM in training).

| Stage (job `26236639`) | Minutes | Mean GPU util (%) | Max GPU mem (GiB) | Max VRAM (%) | Throughput |
|---|---:|---:|---:|---:|---:|
| `droid` (4 runs) | `2.45` | `13.1` | `39.52` | `28.2` | n/a |
| `probe` (5 sizes) | `16.37` | `35.0` | `137.15` | `97.7` | n/a |
| `train1` (20 steps) | `12.18` | `70.4` | `107.54` | `76.6` | `3.50 win/s` wall |
| `eval1` (16 ep, `WPG=1`) | `2.37` | `47.4` | `38.83` | `27.7` | `405.6 ep/h` |
| `control` (collect+train+eval) | `13.65` | `67.7` | `107.55` | `76.6` | `3.53 win/s` wall |
| `train2` (20 steps) | `12.08` | `71.0` | `107.55` | `76.6` | `3.53 win/s` wall |
| `eval2` (8 ep, `WPG=1`) | `1.20` | `49.8` | `38.83` | `27.7` | `400.0 ep/h` |
| `serve` (4 gateways, 8 ep) | `1.20` | `41.7` | `39.52` | `28.1` | `400.0 ep/h` |

Two settings fill the GPUs during full evaluation (`SMOKE=0`).
`WPG=auto` runs 3 workers per GPU on `>=130 GiB` GPUs (2 on `>=90 GiB`, 1 on `80 GiB`).
Each worker runs 16 episodes in lockstep: one call samples the chunks of all running episodes.
LeRobot 0.7 samples a batch one window at a time (`modeling_flux3.py:621-645`).
`runner.chunk_batch` gives the DiT all windows in one call per sampler step.
Every window starts from the noise of a one-window call, so it gets the same chunk up to BF16 rounding.
The `droid` stage measures that difference (`vs_single` in [`results/droid.json`](results/droid.json): mean `0.0051 rad`, max `0.0543 rad`).

## 11. API/Interface

| Module | Purpose |
|---|---|
| `pins.py` | Revisions, checksums, the data contract and the local paths. |
| `preflight.py` | Access to both gated repositories and the local files. |
| `fetch.py` | Downloads at the pinned revisions; SHA-256 of every file. |
| `droid_data.py` | Cosmos3-DROID episodes, keep ranges, frames and windows. |
| `runner.py` | One `predict(obs) -> (32, 8)` over LeRobot and flux-action, LoRA checkpoints, and `predict_batch` with one DiT call per sampler step. |
| `infer_droid.py` | Offline runs on DROID windows: error, latency, memory. |
| `sim.py` | The MuJoCo task and its scripted expert. |
| `collect.py` | Expert demonstrations as a LeRobot v3 dataset, one process per core. |
| `sim_eval.py` | Closed-loop episodes (one at a time or in lockstep), Wilson intervals, failure seeds. |
| `train.py` | `lerobot-train` with TensorBoard event files, and the recipe copy that LeRobot 0.7 parses. |
| `gateway.py` | WebSocket server and client with emulated network delay. |
| `report.py`, `figures.py` | Tables and figures of one run. |

## 12. Verification

All 58 CPU tests across the 7 files pass in `$F3/venv/bin/python -m pytest -v vla/flux3_action/tests`.

| Test file | Tests | What it checks |
|---|---:|---|
| `tests/test_contract.py` | 10 | Canvas against numpy; token counts; time ids against exact fractions; flow-matching pairs; package configs. |
| `tests/test_sampler.py` | 9 | Shifted grid; UniPC against diffusers; convergence to exact Gaussian flow; per-stream guidance. |
| `tests/test_checkpoint.py` | 6 | Parameter count, `gd` and `sd` layouts, FP8 dtypes and row scales, manifests. |
| `tests/test_droid_data.py` | 3 | Episodes and keep ranges as flux-action documents them; seek decoding against sequential decoding. |
| `tests/test_loop.py` | 12 | Gateway messages, delay, readonly arrays; real-time and lockstep episodes; Wilson intervals; failure selection; report scrubbing. |
| `tests/test_train_log.py` | 5 | TensorBoard folder rule and scalars; `lerobot-train` logger methods; LeRobot 0.7 recipe copy. |
| `tests/test_sim.py` | 13 | MuJoCo task, scripted expert, lossless dataset writer and frame-drop detection. |

## 13. Reproducibility

| Pin | Value | Where |
|---|---|---|
| DROID packages | `black-forest-labs/flux-3-action-droid` at `7305ef6d95de95ca4100c2e117c23ce580307335`; SHA-256 of each `model.safetensors` from its `manifest.json` | `pins.py`, `fetch.py` |
| Encoders | `black-forest-labs/flux-3-action-base` at `62878e2925e59b7a89ec14463ce89932624c490d`; SHA-256 from the Hub file metadata | `fetch.py` |
| LeRobot environment | Python 3.12, torch 2.10.0 (CUDA 12.8), `lerobot[flux3]==0.7.0`, transformers 5.22.2, NATTEN 0.21.6; lock file `env/uv.lock` | `install_env.sh` |
| flux-action environment | commit `aea7863fbbbda1e282fa7bde2054e290bf09b3f8` and its own `uv.lock` (transformers 5.16.1) | `install_env.sh` |
| DROID sample | `nvidia/Cosmos3-DROID` at `5c11a20accb11497270a5247a7f1e66ad04c956c`, files and SHA-256 of the flux-action sample lock; keep ranges `KarlP/droid` at `bcb840c3b496533e0adf548a54b51f2f00057837` | `pins.py` |
| Franka model | MuJoCo Menagerie `franka_emika_panda` at the commit of the submodule `third_party/mujoco_menagerie` | `install_env.sh` |
| Sampler noise | a fixed seed for each chunk (`inference_seed` 0 of the package) | package `config.json` |
| Simulation | the seed fixes the layout; the expert is deterministic | `sim.py` |

`install_env.sh` writes `ENV_MANIFEST.json` with the installed versions. `fetch.py` writes `FETCH_REPORT.json`
with one checksum result for each file.

## 14. Licenses

| Item | License | In this repository |
|---|---|---|
| Lesson code, tests, Slurm job | Apache-2.0 | yes |
| FLUX 3 Action weights (DROID packages, base encoders) | FLUX Kommunity License (gated) | no: downloaded at run time |
| LeRobot 0.7.0 (`lerobot.policies.flux3`) | Apache-2.0 | no: installed |
| flux-action | Apache-2.0 | no: archived at run time from the pinned commit |
| Qwen3-VL-4B-Instruct (unmodified copy in `text_encoder/` of the base repository) | Apache-2.0 (its `README.md`) | no |
| Cosmos3-DROID sample | OpenMDW-1.1 | no: downloaded at run time |
| MuJoCo Menagerie `franka_emika_panda` | Apache-2.0 | no: read from the submodule |

## 15. Sources

| Source | Used for |
|---|---|
| Model card `black-forest-labs/flux-3-action-droid` and the variant READMEs | packages, sampler settings, RoboLab-120 number |
| `lerobot/policies/flux3/` of `lerobot==0.7.0` | architecture, packing, sampler, training loss |
| flux-action `docs/setup.md`, `docs/prepare.md`, `docs/so101-lora.md` | native loader, DROID sample, LoRA recipe |
| Physical Intelligence, "Announcing our API beta", 2026-10-13 | the collect, train, test and use-the-failures loop |
| DROID hardware shopping list, <https://droid-dataset.github.io/droid/hardware-setup/shopping-list> | the DROID gripper (Robotiq 2F-85) |
