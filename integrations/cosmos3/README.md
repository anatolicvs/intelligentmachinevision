# Cosmos 3 on a Slurm cluster: a world-action model that you can run

## Overview

Cosmos 3 is one network that reads text, video and robot actions. It also writes them.
This lesson runs it on a Slurm cluster: no Docker, no sudo, no Hugging Face token.
You run the tests of the framework. You run three action modes on one robot clip.
Then you run a public LIBERO policy in the simulator and compare it with pi0.5.

Analogy (ours): a chess player holds the board in the mind.
The player predicts the board after a move, names the move between two boards, and picks the next move.
Cosmos 3 does the same three things. The camera picture is the board. The robot action is the move.

Read first: [`third_party/_digests/cosmos-framework.md`](../../third_party/_digests/cosmos-framework.md).
The digest holds the long term table and the source of each fact. This file is the lesson: do, observe, explain.

| Lesson | Question | You run | Measured here |
|---|---|---|---|
| 1 | Does the framework install on glibc 2.34? | `install_env.sh` | Yes. 445 packages. The highest need is `GLIBC_2.34`. |
| 2 | Do its tests pass without a GPU and without a model? | `tools/submit.sh slurms/cosmos3_tests.sh` | 3,174 of 3,226 pass. 2 fail. 1 has an error. pytest skips 49. |
| 3 | What do forward dynamics, inverse dynamics and a policy do with one clip? | `tools/submit.sh slurms/cosmos3_infer.sh` | 1.2 to 3.8 s for each sample. Nano action error: 0.0055 (inverse dynamics) against 0.139 (policy). |
| 4 | How does a recorded action become model numbers? | `cosmos3_methods.py`, `libero_data_check.py` | 7 numbers become 10. One sample is 300 video tokens and 16 action tokens. |
| 5 | For which robots can a checkpoint act? | `action_head_audit.py` | The Edge base model: 10 trained rows, Bridge and DROID among them. Not LIBERO. Not SO-101. |
| 6 | How good and how fast is the public LIBERO policy? | `tools/submit.sh slurms/cosmos3_libero_eval.sh` | 476 of 500 trials (95.2 %). pi0.5 with the same seed: 464 of 500. Planned test: not distinguishable. The lead rests on one task. 1.59 s for one chunk of 16 actions on an A100. |

Terms of this lesson. One term for each concept:

| Term | Meaning |
|---|---|
| Mode | The task of one request: `forward_dynamics`, `inverse_dynamics`, `wam`, `policy` or `reasoner`. |
| Clean, noisy | The request gives a clean part. The model makes a noisy part from noise. |
| Action chunk | The actions of one model call. Here: 16 steps of 10 numbers. |
| Domain | The id of a robot type or of another action source, such as camera motion. It selects one row of the action tables of the model. |
| Policy server | A process that holds the model on a GPU and answers requests with action chunks. |
| Client | The process that owns the simulator or the robot. It sends pictures and executes actions. |
| Trial | One episode of one task from one start state. |
| Wilson interval | The 95 % range of a success rate that we measured with a limited number of trials. |
| Difference interval | The 95 % range of the difference between two success rates. |
| Data directory | `COSMOS_ROOT`, default `$IMV_DATA/cosmos`. All large files are there. |
| Submodule | `third_party/cosmos-framework`. The lesson reads it and never writes into it. |

## Core Architecture

The lesson on the cluster. Dashed lines: the code that the jobs read.

```mermaid
flowchart TB
  subgraph LOGIN["Login node, with internet"]
    I1["install_env.sh<br/>uv sync, hf command, FFmpeg, glibc audit"]
    I2["install_libero_env.sh<br/>Python 3.10, robosuite, LIBERO"]
    F1["fetch_assets.py<br/>size check, then download"]
    F2["fetch_inputs.sh<br/>3 sample files with SHA-256"]
  end
  subgraph DATA["Data directory"]
    V["venv<br/>Python 3.13, torch 2.10"]
    LV["libero_venv<br/>Python 3.10, mujoco 2.3.7"]
    HF["hf_home, checkpoints, data, inputs"]
    OUT["outputs, libero_eval, logs"]
  end
  I1 --> V
  I2 --> LV
  F1 --> HF
  F2 --> HF
  subgraph JOBS["Slurm jobs, no internet necessary"]
    T["cosmos3_tests.sh<br/>CPU node, no GPU"]
    N["cosmos3_infer.sh<br/>GPU node, 1 GPU"]
    E["cosmos3_libero_eval.sh<br/>GPU node, 1 GPU with 80 GB"]
  end
  V --> T
  V --> N
  V --> E
  LV --> E
  HF --> N
  HF --> E
  T --> OUT
  N --> OUT
  E --> OUT
  OUT --> RES["integrations/cosmos3/results<br/>JSON, JSONL, PNG"]
  SUB["third_party/cosmos-framework<br/>read only"] -.-> T
  SUB -.-> N
  SUB -.-> E
```

| File | Role | Tests |
|---|---|---|
| `env.sh` | Paths and variables. Each script sources it. | used by all jobs |
| `install_env.sh` | The framework environment, the `hf` command, FFmpeg, the audit. | run 2 times, see Verification |
| `glibc_audit.py` | Reads each compiled file. Reports a file that this node cannot load. | `tests/test_glibc_audit.py` |
| `run_upstream_tests.sh`, `junit_summary.py` | The CPU tests of the framework in 6 parallel runs, and their count. | `tests/test_junit_summary.py` |
| `env_check.py` | Imports, one GPU operation, attention backends, video decoding. | in `slurms/cosmos3_infer.sh` |
| `fetch_assets.py`, `fetch_inputs.sh` | Downloads with a size check and with checksums. No token. | `tests/test_tools.py` |
| `infer_inputs.py`, `infer_report.py` | Local sample files. Time, memory, action error, video error, two figures. | `tests/test_tools.py` |
| `cosmos3_methods.py` | 11 steps of the action path as small numpy functions. | `tests/test_cosmos3_methods.py`: each step against the framework |
| `libero_data_check.py` | The data step of the LIBERO recipe on the real data. | run on CPU, `results/libero_data_check.json` |
| `action_head_audit.py` | Lists the domains with a trained row in a checkpoint. | `tests/test_tools.py` |
| `compat_overrides.py` | Gives an old export the configuration fields of the new framework. | `tests/test_tools.py` |
| `libero_policy_server.py` | Starts the upstream LIBERO server with the guardrails off. | `tests/test_libero_policy_server.py` |
| `policy_probe.py` | Sends real requests to the server. Measures time and message size. | `tests/test_tools.py` |
| `libero_report.py` | One line for each trial. Comparison of two policies with intervals. | `tests/test_tools.py` |
| `install_libero_env.sh` | The simulator environment and the LIBERO sources. | used by the evaluation job |

## Prerequisites

| Item | Value | Check |
|---|---|---|
| Cluster | Slurm, RHEL 9, glibc 2.34 | `ldd --version` |
| Tools | pixi (https://pixi.sh). It gives uv 0.11.29 through `pixi exec`. | `pixi --version` |
| Site settings | Optional file `~/.config/imv/site.sh`, from the template `tools/site.example.sh`. It sets `IMV_DATA` and the Slurm values. | `source tools/env.sh && echo "$IMV_DATA"` |
| Internet | For the install and the downloads only. Use a login node. | `curl -sI https://huggingface.co` |
| GPU | One A100, L40S, H100 or H200. Never a V100. The Nano jobs ran on GPUs with 80 GB or more. Peak in `nvidia-smi`, whole GPU: 39,449 MiB (lesson 3), 40,615 MiB (lesson 6, server and simulators). We did not try a GPU with 40 GB. | `sinfo -o "%P %f"` |
| Disk | 98 GB in the data directory after all lessons. | `du -sh "$IMV_DATA/cosmos"` |
| Token | None. Each download is public. | `fetch_assets.py` sends `token=False` |
| Container | None. The `srun` of our cluster has no `--container-image` option. | `srun --help` |
| Submodule | `third_party/cosmos-framework` at commit `1f17379` | `git -C third_party/cosmos-framework rev-parse HEAD` |

Downloads. `fetch_assets.py` reads each size before it starts. It stops at an item above 80 GB.

| Key | Repository | Size | License | Lesson |
|---|---|---:|---|---|
| `edge` | `nvidia/Cosmos3-Edge` | 9.18 GB | OpenMDW-1.1 | 3, 5 |
| `nano` | `nvidia/Cosmos3-Nano` | 34.99 GB | OpenMDW-1.1 | 3 |
| `wan_vae` | `Wan-AI/Wan2.2-TI2V-5B`, file `Wan2.2_VAE.pth` | 2.82 GB | Apache-2.0 | 3, 6 |
| `libero_policy` | `nvidia/cosmos3-nano-libero10-sft-exports`, folder `iter2000` | 31.51 GB | NVIDIA Open Model License | 5, 6 |
| `libero_10` | dataset `nvidia/LIBERO_LeRobot_v3`, folder `libero_10` | 0.63 GB | OpenMDW-1.1 | 4 |
| sample files | 3 files of `nvidia-cosmos/cosmos-dependencies` | 1.9 MB | as the framework | 3 |
| LIBERO | `Lifelong-Robot-Learning/LIBERO`, commit `f78abd6` | 696 MB | MIT | 6 |

The same repository also holds a folder `iter1000`. 14 more repositories have `sdg-export` in the name.
`sdg` = synthetic data generation: policies trained on real demonstrations plus restyled or doubled demonstrations.
We use the plain SFT export `iter2000`.

## Quickstart

Run each block from the repository root, in a shell on a login node. Each block sets its own variables.
`tools/submit.sh` adds the partition, the GPU constraint and the log folder from your site file.
Plain `sbatch` works too with your own options, for example `sbatch -p gpu --gres=gpu:1 slurms/NAME.sh`.

### Install, one time

```bash
bash integrations/cosmos3/install_env.sh
bash integrations/cosmos3/install_libero_env.sh
bash integrations/cosmos3/fetch_inputs.sh
source integrations/cosmos3/env.sh
"$COSMOS_PY" integrations/cosmos3/fetch_assets.py --list
"$COSMOS_PY" integrations/cosmos3/fetch_assets.py --all
```

The line with `--list` prints the sizes and downloads nothing. The line with `--all` downloads 79 GB.

### Lesson 1: the environment

The documents demand glibc 2.35 and Docker. Our cluster has glibc 2.34 and no Docker.
A demand in a document is not a measurement. We measure which library version each compiled file needs.

Do:

```bash
source integrations/cosmos3/env.sh
python3 integrations/cosmos3/glibc_audit.py --site "$COSMOS_VENV" --json "$COSMOS_ROOT/logs/glibc_audit.json"
```

Observe (2026-11-29):

| Quantity | Value |
|---|---|
| Time of `uv sync` | 185 s |
| Packages | 445. torch 2.10.0+cu130, Python 3.13.14 |
| Compiled files | 1,105 in 125 wheels |
| Wheels that this node cannot load | 0 |
| Highest glibc need | `GLIBC_2.34`: `transformer_engine`, `megatron-core`, `flash_attn_3_nv`, `debugpy`, `cryptography` |
| Highest wheel tag | `manylinux_2_34` (2 wheels). No tag is above it. |
| Extra parts that the documents do not name for this case | FFmpeg libraries, `uv` on `PATH` at run time, an environment for the `hf` command |
| Size | 16 GB for the environment and the uv cache together. They share files through hard links. |

Teach-back question: `ldd --version` says 2.34. The system libc also defines some `GLIBC_2.35` symbols. Why is a version number not sufficient?
Answer to check: a file needs symbols, not a version number. The audit looks up each needed symbol in the system libraries.

### Lesson 2: the tests of the framework

Before you trust a result of a large code base, run its own tests on your machine.

Do:

```bash
tools/submit.sh slurms/cosmos3_tests.sh
```

Observe (Slurm 26018199, a CPU node, no GPU, 9 min 38 s). Result files: `results/tests_26018199.md`, `results/tests_26019313.md`.

| Run | Tests | Passed | Failed | Error | Skipped | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| `mot` | 1,044 | 1,011 | 0 | 0 | 33 | 563.0 |
| `model_rest` | 823 | 817 | 2 | 0 | 4 | 344.4 |
| `inference` | 486 | 485 | 0 | 0 | 1 | 240.0 |
| `data` | 569 | 560 | 0 | 0 | 9 | 225.6 |
| `rest` | 298 | 295 | 0 | 1 | 2 | 198.8 |
| `action_stats` | 6 | 6 | 0 | 0 | 0 | 6.7 |
| **Total** | 3,226 | 3,174 | 2 | 1 | 49 | |

| Finding | Detail |
|---|---|
| The 2 failures | `load_balancing_test.py`: `test_sample_load_balancing_corrects_cp_gradients_without_changing_loss` and `test_sample_load_balancing_cp_correction_with_separate_dp_and_cp_meshes`. |
| Their message | `torch.testing.assert_close(router.weight.grad, expected_gradient)`: "Mismatched elements: 6 / 6", "Greatest relative difference: 0.5". |
| Their cause | Not found. They fail in all three test jobs (Slurm 26017965, 26018199, 26019313), on three CPU nodes. This is no diagnosed bug. |
| The 1 error | `tests/automl/workload_test.py`: `ModuleNotFoundError: No module named 'automl_core'`. Our environment does not contain this package. The AutoML guide installs it from a separate source repository (`third_party/cosmos-framework/docs/automl.md:46-55`). We did not install it. |
| The 49 skips | 32: a window rule of the test. 9: need a local Edge snapshot. 2: need CUDA. 2: no `lance` package. 4: other. |
| Selection | Marker `L0 and CPU`, without `cosmos_framework/posttrain`. 2,766 collected tests are outside the marker. |
| Slurm state | `FAILED`, exit code 1. This is correct: 2 tests failed, and 1 test file has an error. |
| Second run | Slurm 26019313, a CPU node with another CPU type, 12 min 41 s: the same counts. |
| Our tests | 115 passed on a CPU node (Slurm 26019605). |

Teach-back question: the job state is `FAILED`. Is the environment broken?
Answer to check: no. The exit code is 1 when one test fails or has an error. 3,174 tests of the same environment pass. Read the two test names before you decide.

### Lesson 3: three action modes on one clip

The clip shows a robot arm that lifts a steel bowl. It has 17 frames and 16 recorded actions.
We give the model different parts of this clip. Each time the model makes the absent part.

| Mode | The request gives | The model makes | We compare with |
|---|---|---|---|
| `forward_dynamics` | first frame, 16 actions | 16 frames | the recorded frames (PSNR) |
| `inverse_dynamics` | 17 frames | 16 actions | the recorded actions (MSE) |
| `wam` (policy sample) | first frame, instruction | 16 actions and 16 frames | both |
| `reasoner` | one picture, one question | text | our own look at the picture |

Do:

```bash
source tools/env.sh
tools/submit.sh slurms/cosmos3_infer.sh
tools/submit.sh --time=01:00:00 --export=ALL,CHECKPOINT=Cosmos3-Nano \
    --constraint="${IMV_GPU_CONSTRAINT_80GB:?set it in your site file}" slurms/cosmos3_infer.sh
cat "$IMV_DATA/cosmos/outputs/infer_26019137/report.md"
```

`IMV_GPU_CONSTRAINT_80GB` comes from your site file. It selects the GPUs with 80 GB for the Nano model.
When the variable is empty, the shell stops the command and prints the message.
An empty `--constraint` removes the GPU constraint, so the job can start on a V100.
The last line shows the report of our Nano job. For your job, use its id.

Observe. Edge: Slurm 26018294, GPU node `node-7edb`, A100-PCIE-40GB, 3 min 11 s. Nano: Slurm 26019137, GPU node `node-5452`, A100-SXM4-80GB, 5 min 21 s.
Clip: 640 x 480, 5 frames for each second, instruction "Put the pot to the left of the purple item."
30 denoising steps, guidance 1.0, seed 0. Time = mean of 2 runs after 1 warm-up run.

| Mode | Model | Time for one sample | First sample | Peak GPU memory | Action MSE | PSNR, frames 1 to 16 |
|---|---|---:|---:|---:|---:|---:|
| `forward_dynamics` | Edge | 1.23 s | 32 s | 12,333 MiB | | 25.04 dB |
| `forward_dynamics` | Nano | 2.44 s | 28 s | 36,623 MiB | | 26.65 dB |
| `inverse_dynamics` | Edge | 1.74 s | 19 s | 15,621 MiB | 0.0078 | |
| `inverse_dynamics` | Nano | 3.77 s | 20 s | 39,449 MiB | 0.0055 | |
| `wam` | Edge | 1.19 s | 13 s | 11,853 MiB | 0.238 | 22.50 dB |
| `wam` | Nano | 2.44 s | 14 s | 36,563 MiB | 0.139 | 23.11 dB |
| `reasoner` | Edge | 3.70 s | 8.6 s | 7,523 MiB | | |
| `reasoner` | Nano | 0.84 s | 1.7 s | 17,549 MiB | | |

The action numbers of the sample file are in the range from -1 to 1. The MSE is in these units.

![Nano: recorded clip, forward dynamics, policy and inverse dynamics, frames 0, 4, 8, 12, 16](results/infer_26019137_frames.png)

![Nano: the 10 action numbers over 16 steps: recorded, inverse dynamics, policy](results/infer_26019137_actions.png)

What we saw in the outputs:

| Output | Observation |
|---|---|
| Recorded clip | The gripper moves into the bowl, closes at step 8 and lifts the bowl. |
| Forward dynamics, both models | The bowl goes up with the gripper, as in the clip. The PSNR at frame 1 is 36.3 dB (Edge) and 36.5 dB (Nano). At frame 16 it is 20.2 dB and 22.6 dB. |
| Forward dynamics, Nano, frame 16 | A small dark spot stays on the table where the bowl was. The clip has no such spot. |
| Inverse dynamics, both models | The blue line follows the black line in all 10 numbers. The largest errors are at the sharp peaks of step 3. |
| Policy, Nano | It also grasps and lifts the bowl, but 2 steps earlier: the gripper closes at step 6. |
| Policy, Edge | Another future: the gripper closes at step 6 and opens at step 13. The bowl stays on the table. |
| Reasoner, Nano | `A pair of robotic arms are positioned on a table with a wooden box in the middle.` Correct for the picture. |
| Reasoner, Edge | First a reasoning text, then one sentence about two robot arms, wooden structures, a person and a lab. Correct. It calls the red apple a "red ball". |

How to read the numbers:

| Number | Meaning |
|---|---|
| Inverse dynamics has an error 25 to 31 times smaller than the policy. | It sees all frames: one action sequence explains them. The policy sees one frame: many futures are possible. |
| A policy error of 0.14 is no proof of a bad policy. | The recorded future is one sample. Only a closed-loop run measures a policy (lesson 6). |
| The first sample of an action mode takes 13 to 32 s. | The framework compiles the model at the first call. Warm up before you measure. |
| The Edge Reasoner needs more time than the Nano Reasoner here. | Edge wrote a reasoning text first: more tokens. Nano wrote one sentence. |
| In the action modes, Nano needs 2.5 to 3.1 times the GPU memory of Edge. It needs 2.0 to 2.2 times the time. | 15.75 against 3.86 billion parameters (`third_party/cosmos-framework/docs/models/README.md:25-27`). Its forward dynamics is 1.6 dB better here. |
| The sample files carry the limits `golden_mse_max` 0.05 and `golden_psnr_min` 14.0. | No code of the clone reads them. By our MSE over all 160 numbers, both models are inside the limit for inverse dynamics. Both are outside it for the policy sample. All PSNR values are above 14 dB. |
| The paper reports 25.52 dB for a post-trained Nano on DROID (Table 18). | Another dataset and a post-trained model. Our 26.65 dB is one Bridge clip. Do not compare them as equal tests. |

Teach-back question: why does the model need 30 calls to make 16 actions?
Answer to check: the actions start as pure noise. Each call estimates the direction from noise to data. The sampler moves a part of the way in each step.

### Lesson 4: from a recorded action to model numbers

A dataset stores an action in the units of the robot controller. A model wants numbers of one size.
This lesson does each step by hand on the real LIBERO-10 data.

```mermaid
flowchart LR
  A["Stored action<br/>7 numbers:<br/>position 3, axis-angle 3, gripper 1"] --> B["Rotation as a matrix"]
  B --> C["rot6d: first 2 columns<br/>10 numbers"]
  C --> D["Scale with q01 and q99<br/>to -1 ... 1, then clamp"]
  D --> E["Pad to 64 slots"]
  E --> F["Row 5 of the action table<br/>64 numbers to 4,096"]
  F --> G["One token for each step<br/>16 tokens"]
```

Do:

```bash
source integrations/cosmos3/env.sh
(cd "$COSMOS_ROOT" && CUDA_VISIBLE_DEVICES="" "$COSMOS_PY" "$COSMOS3_INTEGRATION/libero_data_check.py" \
    --root "$COSMOS_ROOT/data/LIBERO_LeRobot_v3/libero_10" --sample 0 \
    --figure "$COSMOS3_INTEGRATION/figures/libero_sample_0.png" \
    --json "$COSMOS3_INTEGRATION/results/libero_data_check.json")
```

Then do the same steps by hand:

```bash
PYTHONPATH=integrations/cosmos3 python3 - <<'PY'
import numpy as np
import cosmos3_methods as m

raw = np.array([[0.02, -0.01, 0.0, 0.0, 0.0, 0.1, 1.0]])    # position change, axis-angle, gripper
model = m.libero_action_to_model(raw)                         # 10 numbers
print(model.round(4))
print(m.sequence_plan("wam", video_length=17, action_length=16))
print(m.sequence_plan("forward_dynamics", video_length=17, action_length=16))
print(m.vision_token_count(m.closest_canvas(256, 512), frames=17))
PY
```

It prints the 10 numbers, the two plans and the token count 300.

Observe (CPU only, result file `results/libero_data_check.json`):

| Quantity | Value |
|---|---|
| Data | 379 episodes, 101,469 frames, 10 tasks, 20 frames for each second, 1.41 hours |
| Episode length | 150 to 505 frames, mean 267.7 |
| Stored action | 7 numbers. Position between -0.9375 and 0.9375. Gripper exactly 0 or 1 (54.6 % are 1). |
| Round trip 7 → 10 → 7 | Largest error 5.3e-16 |
| One training sample of the upstream class | video `[3, 17, 256, 512]`, action `[16, 10]`, mode `wam`, 94,250 samples |
| Picture inside the model | 256 x 512 becomes 160 x 320 in a canvas of 192 x 320. A mirror image fills the rest. |
| Tokens of one sample | 300 video tokens (5 latent frames x 60) and 16 action tokens |
| Statistics of the recipe against LIBERO-10 alone | `q01` differs by up to 0.174 in position, `q99` by up to 0.166 |
| Values that the scaling cuts, recipe statistics | position 0.50 %, rotation 3.97 %, gripper 0 % |
| Values that the scaling cuts, statistics of this data | position 1.63 %, rotation 1.67 % |
| Sample count in the statistics file | `num_samples_stats: 10000` |

![One LIBERO-10 training sample: frames 0, 8 and 16. Left: third-person camera. Right: wrist camera.](figures/libero_sample_0.png)

The picture shows a Franka arm over a wooden table with mugs and plates.
The caption of the sample is `put the white mug on the left plate and put the yellow and white mug on the right plate`.

Teach-back question: the recipe statistics cut 3.97 % of the rotation values. Is this a defect?
Answer to check: not by itself. The file is not the statistics of LIBERO-10 alone. The policy and the server must use the same file. A new dataset needs its own file.

### Lesson 5: for which robots can a checkpoint act

The model has one table row for each domain. A row without training gives random actions.
The bias of a new row is exactly zero. Thus the bias shows which rows had a training step.

Do:

```bash
source integrations/cosmos3/env.sh
(cd "$COSMOS_ROOT" && CUDA_VISIBLE_DEVICES="" "$COSMOS_PY" -I "$COSMOS3_INTEGRATION/action_head_audit.py" \
    --checkpoint "$HF_HOME/hub/models--nvidia--Cosmos3-Edge/snapshots/6afc1256321c3a8e623d89be3bc5117a1e90f96b" \
                 "$COSMOS_ROOT/checkpoints/cosmos3-nano-libero10-sft-exports/iter2000" \
    --json "$COSMOS3_INTEGRATION/results/action_head_audit.json")
```

Observe:

| Checkpoint | Table size | Trained rows | LIBERO | Bridge | DROID | SO-101 |
|---|---|---|---|---|---|---|
| `nvidia/Cosmos3-Edge` | 32 rows, 64 slots, hidden size 2,048 | 1, 2, 3, 6, 7, 8, 12, 13, 15, 20 | no | yes | yes | no |
| LIBERO export `iter2000` | 32 rows, 64 slots, hidden size 4,096 | 5 | yes | no | no | no |

Rows 1, 2 and 3 are no robot types: `av`, `camera_pose` and `hand_pose` (`cosmos_framework/data/generator/action/utils/domain_utils.py:8-10`).
The Bridge clip of lesson 3 uses row 7. This is why the Edge base model can act on it.
The tool loads two small tables. It does not load the model.

Teach-back question: the domain table has an id for the SO-101. Why can no public base model drive it?
Answer to check: an id is a row number. Training must fill the row. Our audit finds a zero bias in rows 25, 26 and 27.

### Lesson 6: the LIBERO policy in a closed loop

Open-loop numbers say little about a policy. In a closed loop the policy acts on its own results.
A server holds the model. A client holds the simulator. They talk over HTTP.

```mermaid
sequenceDiagram
  participant C as Client (Python 3.10, MuJoCo, 8 simulators)
  participant S as Policy server (Python 3.13, 1 GPU)
  C->>S: GET / (wait until the model is in memory)
  loop until success or 520 steps
    C->>S: POST /predict_batch: one picture of 256 x 512 for each simulator, the instruction
    S->>S: 30 denoising steps
    S-->>C: one chunk of 16 actions x 10 numbers for each simulator
    C->>C: rot6d to axis-angle, gripper to -1 ... 1, then 16 simulator steps
  end
```

Do:

```bash
tools/submit.sh --time=01:00:00 --export=ALL,TASK_IDS="0 8",TRIALS=2,NUM_ENVS=2 slurms/cosmos3_libero_eval.sh
tools/submit.sh --array=0-4 --time=04:00:00 slurms/cosmos3_libero_eval.sh
```

The first job is a smoke run: 2 tasks x 2 trials. The second line starts 5 jobs with 2 tasks each: 500 trials.

Then compare with `pi05_libero` of [`vla/libero_eval/`](../../vla/libero_eval/README.md):

```bash
source integrations/cosmos3/env.sh
"$COSMOS_PY" integrations/cosmos3/libero_report.py compare \
    --ours integrations/cosmos3/results/episodes_libero_10_26018867.jsonl \
           integrations/cosmos3/results/episodes_libero_10_26018869.jsonl \
           integrations/cosmos3/results/episodes_libero_10_26018870.jsonl \
           integrations/cosmos3/results/episodes_libero_10_26018871.jsonl \
           integrations/cosmos3/results/episodes_libero_10_26018872.jsonl \
    --other vla/libero_eval/episodes/episodes_libero_10_26016086.jsonl \
    --json integrations/cosmos3/results/libero_compare.json
```

Two more comparisons. Two files after `--other` count together. `--skip-tasks` leaves a task out on both sides:

```bash
source integrations/cosmos3/env.sh
OURS=$(ls integrations/cosmos3/results/episodes_libero_10_2601886[79].jsonl integrations/cosmos3/results/episodes_libero_10_2601887[012].jsonl)
SEED7=vla/libero_eval/episodes/episodes_libero_10_26016086.jsonl
SEED8=vla/libero_eval/episodes_seed8/episodes_libero_10_26016212.jsonl
"$COSMOS_PY" integrations/cosmos3/libero_report.py compare --ours $OURS --other $SEED7 $SEED8 \
    --other-name "pi05_libero, seeds 7 and 8" --json integrations/cosmos3/results/libero_compare_seeds_7_8.json
"$COSMOS_PY" integrations/cosmos3/libero_report.py compare --ours $OURS --other $SEED7 $SEED8 --skip-tasks 8 \
    --other-name "pi05_libero, seeds 7 and 8" --json integrations/cosmos3/results/libero_compare_without_task_8.json
```

Observe, part 1: the server would not start. Three blockers, in this order:

| Slurm | Exact message | Cause | Fix in this lesson |
|---|---|---|---|
| 26018577 | "Error: Access denied. This repository requires approval." then `CalledProcessError` for `hf download ... nvidia/Cosmos-Guardrail1` | The LIBERO server switches the guardrails on. The guardrail model needs an approved login. The server has no flag for it. | `libero_policy_server.py` sets `guardrails=False`, as the upstream RoboLab server does. |
| 26018629 | `ValueError('Checkpoint path /home/.../cosmos-workflows/deps/cosmos-framework/examples/checkpoints/wan22_vae/Wan2.2_VAE.pth does not exist.')` | The export stores the tokenizer path of the training machine. | Override `model.config.tokenizer.vae_path`, as the upstream guide shows. |
| 26018647 | `ConfigAttributeError('Missing key lidar_patch_spatial_hw\n    full_key: config.diffusion_expert_config.lidar_patch_spatial_hw\n    object_type=dict')` | The export is from commit `c23e51f`. Commit `1f17379` reads 12 newer fields. | `compat_overrides.py` gives each field the default of its class. |

Observe, part 2: the wire and the speed (30 denoising steps, one chunk of 16 actions):

| Quantity | A100 80GB PCIe (4 nodes) | H100 NVL (1 node) |
|---|---:|---:|
| `/predict_batch`, 1 simulator | 1.59 s | 0.98 s |
| `/predict_batch`, 8 simulators | 8.3 s | 3.85 s |
| `/predict`, 1 simulator, with 17 video frames as PNG | 3.22 s | 2.45 s |
| First call of a new batch size (compile) | 18 to 51 s | 16 to 44 s |
| Server ready after start | 41 to 99 s | 88 s |
| Server GPU memory, peak | 31,714 to 31,902 MiB | 32,042 MiB |

| Message | Size |
|---|---:|
| Request: one PNG of 256 x 512, the instruction | 466,704 bytes |
| Answer of `/predict_batch`: 16 x 10 numbers as JSON | 3,519 to 3,530 bytes |
| Answer of `/predict`: the same and 17 PNG frames | 1,134,731 to 1,135,198 bytes |

The code says that a batch is "~N x faster than N serial /predict calls" (`action_policy_server_libero.py:934`).
Measured for N = 8: 3.1 times on the A100 and 5.1 times on the H100.
The batch call also skips the video. Against 8 calls of `/predict_batch` with 1 simulator, the gain is 1.5 times (A100) and 2.0 times (H100).
At 20 actions for each second, one chunk is 0.8 s of robot motion. The server needs 1.59 s for it on an A100.
In the simulator this is no problem: the simulator waits. A real robot must wait too, or use fewer denoising steps.

Observe, part 3: the result. Slurm array 26018867: 5 jobs, 31 to 46 min each, 3.42 GPU hours in total.
Nodes: 4 with an A100 80GB PCIe, 1 with an H100 NVL. The H100 job ran tasks 8 and 9.
500 trials, seed 7, 1,540 batched model calls. No trial has an error text. All 24 failures reach the step limit.
The smoke run 26018720 (4 of 4 trials) is not part of the 500 trials.

| Comparison | Cosmos3-Nano LIBERO-10 SFT | `pi05_libero` | Difference in points (95 % interval) | Verdict |
|---|---:|---:|---:|---|
| All tasks, pi0.5 seed 7 (the planned comparison) | 476 / 500 (95.2 %) | 464 / 500 (92.8 %) | +2.4 (-0.6 to +5.4) | not distinguishable |
| All tasks, pi0.5 seeds 7 and 8 | 476 / 500 (95.2 %) | 923 / 1,000 (92.3 %) | +2.9 (+0.2 to +5.3) | distinguishable |
| 9 tasks without task 8, pi0.5 seeds 7 and 8 | 427 / 450 (94.9 %) | 866 / 900 (96.2 %) | -1.3 (-4.0 to +0.9) | not distinguishable |
| Task 8 alone, pi0.5 seed 7 | 49 / 50 (98.0 %) | 31 / 50 (62.0 %) | +36.0 (+21.2 to +49.9) | distinguishable |

The lead of Cosmos 3 rests on one task. Without task 8, pi0.5 (seeds 7 and 8) has 1.3 points more: not distinguishable.
The Wilson interval of 476 / 500 is 93.0 % to 96.8 %.
The model card states 95.1 ± 0.1 % for the seeds 0, 1 and 2. This value is inside our interval.
The paper states 97.4 % for its own training run. This value is above our interval.

Each task, against `pi05_libero` with seed 7:

| Task | Cosmos3-Nano LIBERO-10 SFT | `pi05_libero`, seed 7 | Difference in points (95 % interval) | Verdict |
|---|---:|---:|---:|---|
| 0: `put both the alphabet soup and the tomato sauce in the basket` | 48 / 50 | 46 / 50 | +4.0 (-6.6 to +15.2) | not distinguishable |
| 1: `put both the cream cheese box and the butter in the basket` | 50 / 50 | 50 / 50 | +0.0 (-7.1 to +7.1) | not distinguishable |
| 2: `turn on the stove and put the moka pot on it` | 47 / 50 | 47 / 50 | +0.0 (-10.9 to +10.9) | not distinguishable |
| 3: `put the black bowl in the bottom drawer of the cabinet and close it` | 48 / 50 | 49 / 50 | -2.0 (-11.6 to +7.0) | not distinguishable |
| 4: `put the white mug on the left plate and put the yellow and white mug on the right plate` | 47 / 50 | 48 / 50 | -2.0 (-12.6 to +8.2) | not distinguishable |
| 5: `pick up the book and place it in the back compartment of the caddy` | 46 / 50 | 50 / 50 | -8.0 (-18.8 to +0.6) | not distinguishable |
| 6: `put the white mug on the plate and put the chocolate pudding to the right of the plate` | 47 / 50 | 46 / 50 | +2.0 (-9.3 to +13.5) | not distinguishable |
| 7: `put both the alphabet soup and the cream cheese box in the basket` | 48 / 50 | 50 / 50 | -4.0 (-13.5 to +3.7) | not distinguishable |
| 8: `put both moka pots on the stove` | 49 / 50 | 31 / 50 | +36.0 (+21.2 to +49.9) | distinguishable |
| 9: `put the yellow and white mug in the microwave and close it` | 46 / 50 | 47 / 50 | -2.0 (-13.5 to +9.3) | not distinguishable |

How to read the result:

| Point | Detail |
|---|---|
| The planned comparison says "not distinguishable". | Same task suite, same trial count, same seed: +2.4 points, interval from -0.6 to +5.4. |
| A second seed of pi0.5 changes the verdict. | Thus the difference of the totals is at the edge of what 500 trials can show. |
| The lead rests on one task. | Task 8, `put both moka pots on the stove`: 49 of 50 against 31 of 50 (seed 7) and 26 of 50 (seed 8). |
| On the other 9 tasks pi0.5 has 1.3 points more. | Interval from -4.0 to +0.9: not distinguishable. |
| 10 task comparisons at 95 % give a false verdict in some runs. | The interval of task 8 is far from 0. The interval of task 5 with both seeds is not: -17.9 to -0.4. |
| The harness differs too. | Step limit, cameras and chunk use differ. See the next table. A harness effect is possible. |
| A model card gives a scale for the training seed. | The card of `nvidia/cosmos3-nano-libero10-sdg-export-D`: "differences under 2.5 points are within the training-seed spread". Our +2.4 is below it. |
| Steps of a successful trial | Cosmos 3: 250.2 policy steps on average. pi0.5: 257.4. |

The two runs differ in more than the model:

| Item | Cosmos3-Nano LIBERO-10 SFT | `pi05_libero` |
|---|---|---|
| Client | upstream `closed_loop_eval.py` | `vla/tools/libero_eval_client.py` |
| Simulator code | LIBERO `f78abd6` | LIBERO `f78abd6` |
| Trials and seed | 10 tasks x 50 start states, seed 7 | the same |
| Pictures | two cameras of 256 x 256, side by side in one picture | two cameras of 224 x 224, as two inputs |
| Robot state as input | none | 8 numbers |
| Actions executed from one chunk | 16 of 16 | 5 of 10 |
| Policy steps in one trial | 510 at most: the 10 wait steps are inside the limit of 520 | 520 at most: the 10 wait steps are outside |
| Time for one model call | 1.59 s on an A100 80GB | median 80.0 ms on an A100 40GB |
| Server GPU memory, peak | 31,714 to 32,042 MiB | 8,638 MiB |

Teach-back question: both policies are near 95 %. Which one is better?
Answer to check: The planned test says "not distinguishable": +2.4 points, interval from -0.6 to +5.4. The lead rests on one task. pi0.5 answers 20 times faster and needs a quarter of the GPU memory. "Better" depends on the task and on the time budget.

## API/Interface

### Tools

Run each tool with `"$COSMOS_PY"` after `source integrations/cosmos3/env.sh`. `glibc_audit.py` also runs with the system `python3`.

| Tool | Arguments | Output |
|---|---|---|
| `glibc_audit.py` | `--site DIR`, `--system-lib-dir DIR`, `--json FILE` | One line for each wheel. Exit code 1 if a wheel has a file that the node cannot load. |
| `env_check.py` | `--video FILE`, `--json FILE` | Imports, GPU operation, attention backends, video decoding. |
| `fetch_assets.py` | item keys, or `--all`, or `--list`; `--limit-gb N`; `--json FILE` | Size check, then download. Exit code 2 for a gated or too large item. |
| `infer_inputs.py` | `--upstream DIR`, `--assets DIR`, `--out DIR`, sample names, `--set KEY=JSON` | Sample files with local paths in place of URLs. |
| `infer_report.py` | `--run DIR`, `--assets DIR`, `--job ID`, `--copy FILE` | `report.json`, `report.md`, two figures. |
| `libero_data_check.py` | `--root DIR`, `--sample N`, `--figure FILE`, `--json FILE` | Dataset facts, statistics check, one training sample. |
| `action_head_audit.py` | `--checkpoint DIR ...`, `--ask NAME ...`, `--json FILE` | Trained rows of the action tables with the domain names. |
| `compat_overrides.py` | `--checkpoint DIR`, `--reference NAME`, `--json FILE` | One override line for each absent configuration field. |
| `libero_policy_server.py` | all arguments of the upstream server | The upstream server, with the guardrails off. |
| `policy_probe.py` | `--url URL`, `--prompt TEXT`, `--repeats N`, `--batches N ...`, `--timeout S`, `--json FILE` | Fields, sizes and times of real requests. |
| `libero_report.py convert` | `--suite`, `--seed`, `--job`, `--host`, `--wait-steps`, `--out FILE`, summary files | One JSON line for each trial. Exit code 2 if a trial has an error text. |
| `libero_report.py compare` | `--ours FILE ...`, `--other FILE ...`, `--ours-name`, `--other-name`, `--skip-tasks N ...`, `--json FILE` | A table with Wilson intervals and difference intervals. |
| `junit_summary.py` | `--json FILE`, XML files | Test counts of pytest result files. |

### The functions of `cosmos3_methods.py`

Each function has a test that compares it with the code of the framework.

| Step | Function | Upstream code |
|---|---|---|
| Which parts are clean | `sequence_plan` | `cosmos_framework/data/generator/action/utils/transforms.py:286-414` |
| Rotation as 6 numbers | `matrix_to_rot6d`, `rot6d_to_matrix` | `cosmos_framework/data/generator/action/utils/pose_utils.py:189-199` |
| LIBERO action, 7 numbers to 10 | `libero_action_to_model` | `cosmos_framework/data/generator/action/datasets/libero_lerobot_dataset.py:298-306` |
| Model action back to the simulator | `model_action_to_libero` | `cosmos_framework/simulation/libero/closed_loop_eval.py:507-533,580-602` |
| Six statistics of an action set | `action_stats` | `tools/compute_action_stats.py:32-95` |
| Scale to -1 ... 1 and back | `normalize_action`, `denormalize_action` | `cosmos_framework/data/generator/action/utils/action_processing.py:85-104,237-275` |
| 10 numbers in 64 slots | `pad_action` | `cosmos_framework/model/generator/omni_mot_model.py:2811-2813` |
| One projection for each robot type | `domain_aware_linear` | `cosmos_framework/model/generator/mot/domain_aware_linear.py:77-82` |
| Mix data and noise | `flow_interpolate` | `cosmos_framework/model/generator/diffusion/rectified_flow.py:205-210` |
| Noise levels of the sampler | `shift_sigma`, `sigma_schedule`, `euler_sample` | `cosmos_framework/model/generator/diffusion/samplers/fm_solvers_unipc.py:99-105,181-188` |
| Picture size and token count | `closest_canvas`, `fit_into_canvas`, `vision_token_count` | `cosmos_framework/data/generator/action/utils/transforms.py:94-236` |

### Slurm scripts

| Script | Node, limit | Variables | Output |
|---|---|---|---|
| `slurms/cosmos3_tests.sh` | CPU node, 2 h, 16 CPUs, 64 GB | `MARK`, `SHARDS`, `TEST_TIMEOUT`, `RUN_OURS`, `COSMOS_ROOT` | `$COSMOS_ROOT/logs/tests_JOB/`, `results/tests_JOB.{json,md}` |
| `slurms/cosmos3_infer.sh` | GPU class `default`, 1.5 h | `CHECKPOINT`, `MODES`, `WARMUP`, `ITERATIONS`, `RUN_TIMEOUT`, `EXTRA_ARGS` | `$COSMOS_ROOT/outputs/infer_JOB/`, `results/infer_JOB.json` and 2 figures |
| `slurms/cosmos3_libero_eval.sh` | GPU class `80gb`, 12 h | `SUITE`, `TRIALS`, `SEED`, `TASK_IDS`, `NUM_ENVS`, `OUT_DIR`, `CHECKPOINT`, `WAN_VAE_PATH`, `SERVER_ARGS`, `TASK_TIMEOUT` | `$COSMOS_ROOT/libero_eval/JOB/`, `results/{episodes,run,probe}_libero_10_JOB.*` |

Each script has the header style of `slurms/vla_openpi_check.sh`. Each long step runs under `timeout`, so a stalled step ends the job.
A GPU script names its class in the line `# imv-gpu: CLASS`. `tools/submit.sh` maps the class to the values of your site file.

### Policy-server protocols

One table for the four policy servers that this repository can reach.

| | Cosmos 3 LIBERO server | Cosmos 3 RoboLab server (DROID) | openpi server | RoboDojo XPolicyLab server |
|---|---|---|---|---|
| Transport | HTTP, one POST for each chunk | WebSocket | WebSocket | WebSocket |
| Encoding | JSON. Pictures as base64 PNG. | msgpack with NumPy arrays | msgpack with NumPy arrays | msgpack with NumPy arrays |
| Request fields | `image`, `prompt`, `domain_name`, `image_size`. Batch: `items`. | `observation/image` or three camera keys, `observation/joint_position`, `observation/gripper_position`, `prompt` | `observation/image`, `observation/wrist_image`, `observation/state`, `prompt` | `func_name`: `reset`, `update_obs` with `obs`, `get_action` |
| Answer fields | `action`, `video`. Batch: `actions`. On error: `error`. | `action`, and `video` if switched on | `actions`, `policy_timing`, `server_timing` | a list of actions with `arm_joint_state` and `ee_joint_state` |
| Action chunk | 16 steps x 10 numbers. The client executes all 16. | 32 steps x 8 joint numbers at 15 Hz | `pi05_libero`: 10 steps. Our client executes 5. | A list from one `get_action` call. Our SO-101 client executes all of it. |
| Health and metadata | `GET /`, `GET /info` | `/healthz`. Empty metadata at connect. | `/healthz`. Metadata at connect. | ping each 20 s |
| Default address | `0.0.0.0:8000`, no password | `0.0.0.0:8000` | `0.0.0.0` | `0.0.0.0:19000` |
| Calls at the same time | One at a time: a lock around the model | Not read | One at a time for each connection | Not read |
| Time for one call | 1.59 s on an A100 80GB, 0.98 s on an H100 [run] | Not run. 4 denoising steps by default. | `pi05_libero`: median 80.0 ms on an A100 [run of `vla/libero_eval`] | 2.1 ms mean for a small RL policy [NAVIGATION] |
| Source | `cosmos_framework/scripts/action_policy_server_libero.py:4-11,497-499,652,931-977,1196-1313` | `cosmos_framework/scripts/action_policy_server_robolab.py:4-10,70-75,232-256,330-352` | `third_party/openpi/src/openpi/serving/websocket_policy_server.py:20-87`, `third_party/openpi/src/openpi/policies/policy.py:93-103`, `vla/tools/libero_eval_client.py:120-135,179` | `third_party/RoboDojo/XPolicyLab/client_server/ws/model_server.py:53-59`, `integrations/robodojo/so101_client.py:69-87` |

All paths of the first two columns are below `third_party/cosmos-framework/`.
`[NAVIGATION]` = the row "RoboDojo protocol" in `third_party/NAVIGATION.md`.

What the table teaches:

| Point | Detail |
|---|---|
| The Cosmos RoboLab server reuses the openpi server class. | An openpi client can talk to a Cosmos 3 DROID policy without new code. |
| The LIBERO server is a different design. | JSON and PNG over HTTP are easy to debug with `curl`. One request is 0.47 MB. |
| The time for the model is 99 % of a Cosmos call. | The transport is not the bottleneck. The 30 denoising steps are. |
| No server checks who sends a request. | Bind to `127.0.0.1` on a shared cluster. Our Slurm script does it. |

### Slurm use: the AutoML guide against this repository

| Topic | `docs/automl-slurm.md` and its examples | This repository |
|---|---|---|
| Who submits | A controller job on a CPU node submits one GPU job for each candidate (`docs/automl-slurm.md:3-7`). | You submit each job with `tools/submit.sh`. |
| Controller | 4 CPUs, 16 GB, 1 hour, `--requeue`, `--signal=B:USR1@300` (`examples/automl/slurm_controller.sbatch:5-16`). | None. |
| Software on the node | A container image `.sqsh` through Pyxis or Enroot: `srun --container-image=...` (`docs/automl-slurm.md:24,44`, `tools/cosmos_workflows/templates/slurm/singlenode.sbatch.tmpl:44-46`). | No container. A uv environment in the data directory. Our cluster has no Pyxis and no Enroot. |
| GPU request | `--gres=gpu:N` (`singlenode.sbatch.tmpl:14`). Example: 8 GPUs, 64 CPUs, exclusive (`examples/automl/reasoner-slurm.yaml:43-45`). | One GPU. `tools/submit.sh` adds the constraint of the GPU class from the site file. Our cluster takes no `--gres`. |
| Partition, account | Placeholders `REPLACE_CPU_PARTITION` and `REPLACE_ACCOUNT` (`slurm_controller.sbatch:6-7`). | The site file sets the partitions. No account line. |
| Time limit | 14,400 s for each candidate (`reasoner-slurm.yaml:46`). | 1.5 h, 2 h and 12 h. Each step has its own `timeout`. |
| After a stop by the scheduler | `--requeue` (`singlenode.sbatch.tmpl:20`). | No requeue. The evaluation job skips a task that has a `summary.json`. |
| Stop of a job | The controller needs `scancel` (`docs/automl-slurm.md:4-5`). | Rule here: never `scancel`. A script ends itself. |
| Storage | Read-only mounts for models and data. One writable trial directory (`docs/automl-slurm.md:44-46`). | The data directory for large files. The submodule stays clean. |
| Many runs | One GPU job for each candidate. | `--array=0-4`: 5 jobs of 2 LIBERO tasks. |
| State of validation | "one full-data WTS trial on eight A100 GPUs", "has not completed the full four-trial search" (`docs/automl-slurm.md:10-11`). | Each script ran here. See Verification. |

All paths of the middle column are below `third_party/cosmos-framework/`.
AutoML tunes Reasoner SFT only (`docs/automl.md:7`). We did not run it.

## Verification

All checks: 2026-11-28 and 2026-11-29, on our Slurm cluster, no container, no token.

| Check | Command | Result |
|---|---|---|
| Install | `bash integrations/cosmos3/install_env.sh` | `uv sync` 185 s. 445 packages. The final script into an empty directory: exit code 0 after 383 s. |
| glibc audit | `python3 integrations/cosmos3/glibc_audit.py --site "$COSMOS_VENV"` | 1,105 files in 125 wheels. 0 wheels blocked. Exit code 0. |
| GPU check | step 1 of `slurms/cosmos3_infer.sh`, Slurm 26018294, A100-PCIE-40GB | 13 modules import. Backends `flash2`, `cudnn`, `natten`. Attention differs from PyTorch by 0.00317 at most. |
| Framework tests | `tools/submit.sh slurms/cosmos3_tests.sh`, Slurm 26018199, a CPU node | 3,226 tests: 3,174 passed, 2 failed, 1 error, 49 skipped. |
| Our tests | `"$COSMOS_PY" -m pytest -q -p no:cacheprovider -o addopts= -c /dev/null --rootdir integrations/cosmos3 integrations/cosmos3/tests` | 115 passed (Slurm 26019605). |
| Inference, Edge | `tools/submit.sh slurms/cosmos3_infer.sh`, Slurm 26018294 | 4 of 4 modes. Exit code 0. 3 min 11 s. |
| Inference, Nano | the same with `CHECKPOINT=Cosmos3-Nano`, Slurm 26019137, A100-SXM4-80GB | 4 of 4 modes. Exit code 0. 5 min 21 s. |
| First inference job | Slurm 26018253 | All 4 modes stopped with exit code 1: `FileNotFoundError: [Errno 2] No such file or directory: 'uv'`. Slurm shows `COMPLETED`: the job returns the exit code of the report step, and that step returned 0. The current `infer_report.py` returns 1 for this output (re-run on 2026-11-30). Fix: `env.sh` puts the environment on `PATH`. |
| Data check | `libero_data_check.py`, CPU only | 379 episodes. One upstream training sample built. |
| Action head audit | `action_head_audit.py` | 10 trained rows in Edge. 1 in the LIBERO export. |
| Server start, unchanged | Slurm 26018577, 26018629, 26018647 | 3 blockers, see lesson 6. |
| Smoke run | Slurm 26018720, A100 80GB, 5 min 47 s | 4 of 4 trials. Server ready after 76 s. Peak 31,902 MiB. |
| LIBERO-10, 500 trials | `tools/submit.sh --array=0-4 --time=04:00:00 slurms/cosmos3_libero_eval.sh`, Slurm 26018867. Our submission limited the GPU types to A100-PCIE-80GB and H100. | 5 jobs, all `COMPLETED`. 500 trials, 476 successes, 0 trials with an error. 3.42 GPU hours. |
| Submodule clean | `git -C third_party/cosmos-framework status --porcelain --ignored` | 0 lines after each job. |
| No token in a file | `grep -rl "hf_[A-Za-z0-9]\{20,\}"` on results and logs | 0 files. |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py integrations/cosmos3/README.md` | 0 long, 0 passive, 0 filler |

Not tested:

| Item | Reason |
|---|---|
| SFT training of a policy | The recipe needs 16 GPUs, or one GPU with 256 GB. |
| Plain prompts without `--format-prompt-as-json True` | The model card states 0 %. We kept the flag. |
| The seeds 0, 1 and 2 of the model card | We used seed 7, as `vla/libero_eval`. One seed. |
| Fewer denoising steps for the LIBERO policy | Not tried. It would show the price of speed. |
| The DROID policy checkpoints, the RoboLab server, the RoboCasa server | Not downloaded. Code read only. |
| The guardrails | The model needs an approved login. |
| The Edge base model as a LIBERO policy | It has no trained LIBERO row (lesson 5). |
| Cosmos3-Super, sound, text-to-image, transfer, the world-simulation models | Outside the robot question. |
| Post-training with RL, AutoML, quantization, NIM, the other backends | Documents read only. |
| `tools/compute_action_stats.py` on the real data | Our numpy version ran. The upstream tool did not. |
| A second run of each timing on another day | All timings are from 2026-11-29. Each inference timing comes from one job. |
| A real robot | No hardware. |
