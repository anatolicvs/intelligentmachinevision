# SageVLA-A2: Fine-Tune a 5.4B Flow-Matching VLA and Run It on a Simulated SO-101 Arm

SageVLA-A2 is a vision-language-action model of Shanghai AI Laboratory (2026).
One Qwen3.5-4B backbone reads a history clip, the instruction, two camera views and the joint state.
It can write a plan in words. A second, smaller transformer reads the cache of the backbone and makes 50 joint targets with flow matching.
This lesson installs the released code with pins and runs the base model on a new robot.
Then it fine-tunes the model on our SO-101 demonstrations with the upstream script and DeepSpeed ZeRO-2 on 4 GPUs.
At the end it runs the model in closed loop in MuJoCo. The protocol is that of the Nemotron-VLA lesson ([`vla/nemotron_vla/`](../nemotron_vla/README.md), section 10).
Only the instruction names the goal side. One Slurm job does all stages.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [Sage-PhysicalAI/SageVLA-A-series](https://github.com/Sage-PhysicalAI/SageVLA-A-series/tree/f52d2252f9daecb7a12054e3e3bcc994267addbd), commit `f52d225`, a plain clone in `third_party/SageVLA-A-series`. CC BY-NC-SA 4.0 |
| Paper | [arXiv 2612.06090](https://www.alphaxiv.org/abs/2612.06090): "SageVLA-A2: Zero-Shot Instruction Following with Unified Autoregressive Reasoning" |
| Base model | [InternRobotics/SageVLA-A2-base](https://huggingface.co/InternRobotics/SageVLA-A2-base/tree/de8f3625c0e65c2b8a9601bf6b0e59df76b60f7a) `de8f3625`: Qwen3.5-4B backbone + 825M action expert, 10.83 GB in bf16 |
| Task | MuJoCo Playground `SO101PickCube` with two goals (left, right). Scene, expert and protocol of `vla/nemotron_vla/` (read only) |
| Pipeline | [`slurms/sagevla_a2.sh`](../../slurms/sagevla_a2.sh): 9 stages, one node with 4 GPUs |
| Results | [`results/summary.json`](results/summary.json), [`results/table.md`](results/table.md), figures in [`results/figures/`](results/figures/) |

| Result | Value |
|---|---|
| Fine-tuned model, closed loop | 5/40 and 9/40 in mode `none`, 6/40 and 7/40 in mode `text` (training wording, new wording). All 160 episodes: 27 (95 % interval 0.12 to 0.23) |
| Base model, zero-shot | 0/40 and 0/40. All 80 episodes: 0 (0.00 to 0.05) |
| Goal side | No cube ends at the other goal (0 of 160). 27 of the 29 lifted cubes end at the named goal |
| Nemotron-VLA with the same inputs (`so101_vision`) | 1/40 and 4/40 |
| Open loop, 10 held-out episodes | Mean squared error of the joint targets: 0.027 rad² (fine-tuned), 0.066 rad² (base) |
| Chunk time, one model alone on one H200 NVL | 289 ms in mode `none`, 986 ms in mode `text` |
| Fine-tune | 3,000 steps of 64 samples in 3 h 25 min on 4 x H200 NVL. GPU use 91.5 to 93.4 %, peak 103.9 of 140.4 GiB for each GPU |

Fine-tuning teaches the goal side from the words. It does not teach a reliable grasp: in 131 of 160 episodes the cube centre ends lower than 5 cm.
Section 9 has the diagnosis.

### 1.2 Stage map

<p align="center">
  <img src="assets/flow_vla-sagevla-a2-stages.png" alt="install_env.sh and fetch.py pin the code, build the venv, download the weights and check the SHA-256 of each file. collect runs on the CPU with 124 workers: the PPO expert records 600 episodes and 10 held-out episodes. convert writes LeRobot v3.0 with AV1 video, language segments and delta statistics. open loop runs the base model on the held-out data on GPU 0 and 1. train runs the upstream lerobot_train.py on 4 GPUs with ZeRO-2 and Muon. eval uses 4 GPUs and the CPU: 32 policy servers and 32 MuJoCo clients for the fine-tuned and the zero-shot base model. report gives Wilson intervals, the latency and the Nemotron-VLA comparison; stage.py fills the Hugging Face and Kaggle folders." width="920">
</p>

*Read the top row from left to right; the open-loop test branches off after the conversion and joins the report.*

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/) or from a command in section 15.
Each claim about upstream names a file and a line at commit `f52d225`.
The repository holds no upstream code line: upstream has a non-commercial license (CC BY-NC-SA 4.0).
The lesson links upstream files or reads them at run time from the clone in the data folder.

## 2. Terms

| Term | Meaning here |
|---|---|
| VLA | Vision-language-action model: images and words in, robot actions out |
| Backbone | Qwen3.5-4B: a vision encoder and 32 language layers. 8 layers use full attention, 24 use Gated DeltaNet (a linear recurrence) |
| Action expert | A second Qwen3.5 text stack with width 1024 (825M weights). It reads the cache of the backbone and denoises the action chunk |
| Mixture of transformers (MoT) | Two transformers with separate weights that attend to each other's keys and values at some layers |
| Flow matching | Training: mix the true chunk with noise at a random time and learn the velocity from noise to data. Test: 10 Euler steps from noise |
| Chunk | 50 future joint targets. The policy executes 25 of them, then plans again |
| Delta action | The joint target minus the current joint angle (arm joints). The gripper stays absolute |
| History clip | Up to 32 earlier frames of the side camera, 15 frames apart (0.3 s at 50 Hz) |
| Reasoning mode | `none`: the expert acts on the prefix alone. `text`: the backbone first writes Memory, Scene and Subtask |
| Closed loop | The VLA acts, MuJoCo steps, the VLA sees the result. Errors can grow |
| Open loop | The VLA predicts chunks on recorded expert frames. The error to the expert chunk is the MSE |
| Wilson interval | A 95 % interval for a success rate from k successes in n episodes |

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_vla-sagevla-a2-model.png" alt="The prefix is one causal pass of Qwen3.5-4B over the history clip (side camera, up to 32 frames), the instruction with the control mode and the output list, and the side and wrist_cam images with the state token (32 slots). An optional text (Memory, Scene, Subtask) follows. The action expert (width 1024) reads the K/V of 8 full-attention layers of the prefix, the K/V of the text and noise of 50 x 32. 10 Euler steps give a chunk of 50 x 32. The schema maps slots 0-4 to the arm and slot 7 to the gripper: delta + state, then a = target / scale." width="920">
</p>

*Read from left to right: the frame is the prefix; its K/V and the optional text feed the action expert, which turns noise into a chunk in 10 Euler steps.*

| Part | Upstream source at `f52d225` |
|---|---|
| Joint layer: the expert queries attend to [backbone K/V, expert K/V] at full-attention layers. Gated DeltaNet layers run in each model alone | [`modeling_sagevla_a2.py:301-446`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py#L301-L446) |
| Action expert: Qwen3.5 text config with width 1024 and the same layer types | [`modeling_sagevla_a2.py:449-475`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py#L449-L475) |
| Loss: text + FAST + future images + 10 x flow matching, K = 4 noise draws for one backbone pass | [`modeling_sagevla_a2.py:913-985`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py#L913-L985) |
| Time draw: Beta(1.5, 1) x 0.999 + 0.001, as in pi0 | [`modeling_sagevla_a2.py:837-840`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py#L837-L840) |
| Inference: one prefix stage, then Euler steps that reuse the cache | [`modeling_sagevla_a2.py:1248-1341`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/src/lerobot/policies/sagevla_a2/modeling_sagevla_a2.py#L1248-L1341) |
| Deployment path that [`policy.py`](policy.py) follows | [`deploy/infer_sagevla_a2.py:757-878`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/deploy/infer_sagevla_a2.py#L757-L878) |
| History clip slots | [`context_sampling_sagevla_a2.py:45-60`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/src/lerobot/policies/sagevla_a2/context_sampling_sagevla_a2.py#L45-L60) |

The key property: the expert never decodes text or images. It reads the cache of one backbone pass.
Thus mode `none` costs one prefix pass and 10 small expert passes for each chunk.

Comparison with the other action heads of this repository:

| | SageVLA-A2 (this lesson) | Nemotron-VLA ([`vla/nemotron_vla/`](../nemotron_vla/README.md)) | pi0 ([`integrations/openpi/`](../../integrations/openpi/README.md)) |
|---|---|---|---|
| Backbone | Qwen3.5-4B, fine-tuned end to end | RADIO + Nemotron Nano 9B, frozen | PaliGemma (Gemma 2B) |
| Action head | 825M flow-matching expert, shared K/V at 8 of 32 layers | DDPM head with 20 steps on 3 pooled tokens | flow-matching expert, shared K/V at every layer |
| Extra targets | text, FAST tokens, future images (IBQ) | none | none |
| History | 32 frames | none | none |

The flow-matching basics (time draw, block mask, Euler steps, cache) are in [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md).

## 4. The SO-101 Task and the Robot Schema

The scene, the expert and the success rule come from [`vla/nemotron_vla/`](../nemotron_vla/README.md) (section 10 there). This lesson imports them and does not change them.

| Item | Value | Source |
|---|---|---|
| Scene | MuJoCo Playground `SO101PickCube`, 50 Hz control. Demonstrations: 250 steps (5 s). Evaluation: 300 steps (6 s) | `vla/nemotron_vla/pins.py` |
| Goals | `left` (0.25, 0.09, 0.15) and `right` (0.25, -0.09, 0.15), in metres | `vla/nemotron_vla/pins.py` |
| Success | The cube centre is within 5 cm of the named goal at the last step | `so101_sim.Scene.outcome` |
| Cameras | `side` (fixed) and `wrist_cam`, 224 x 224 RGB | `vla/nemotron_vla/pins.py` |
| Expert | The PPO policy of the Nemotron-VLA lesson, `$IMV_DATA/nemotron_vla/expert/seed0/model_999.pt`. It sees the full observation with the goal | `slurms/sagevla_a2.sh` |

SageVLA-A2 has one shared 32-slot layout for all robots. A robot schema (a YAML file) puts the joints of a robot into these slots.
Our schema [`schema/so101_mujoco.yaml`](schema/so101_mujoco.yaml) copies the single-arm layouts of the pretraining data. The arm joints go to slots 0 to 4, the gripper to slot 7.

<p align="center">
  <img src="assets/flow_vla-sagevla-a2-schema.png" alt="The policy action a has 6 numbers; the MuJoCo control is a x scale + hover. env_to_action gives the joint target minus hover (6 numbers, radians, clipped to the control range). The arm takes target - state, the gripper stays absolute: the delta action (6). The schema reorder puts the arm into slots 0-4 and the gripper into slot 7; the other 26 slots are 0." width="740">
</p>

*Read from left to right; the labels on the arrows name each conversion.*

| Choice | Value | Reason |
|---|---|---|
| State | `obs[0:6]`: joint angles minus the hover pose | The same unit as the action target. The policy gets no other observation value |
| Action | joint target minus hover, `target = a x scale` | `convert.env_to_action`. The inverse `action_to_env` divides by the scale |
| Action mode | `delta` for the arm (5 joints), absolute for the gripper | The base checkpoint and the upstream tutorial use `delta` |
| Scale | `12.5 x forcerange / stiffness` for the arm, `25 x forcerange / stiffness` for the gripper | Playground so101 `task.py`, lines 124 to 135 |

The policy never sees the goal position. Only the instruction (`... on the left` or `... on the right`) tells the side.
That is the test of section 10 of the Nemotron-VLA lesson: does the VLA read the side from the words?

## 5. Demonstrations and the LeRobot Data Set

### 5.1 Collect

[`collect.py`](collect.py) runs the PPO expert of the Nemotron-VLA lesson with the episode plan of that lesson.
It records both cameras, the observation and the action at each step.

| Set | Episodes | Seeds | Use |
|---|---|---|---|
| Training | 600 runs (300 for each goal, `DEMOS_PER_GOAL` in `pins.py`). The expert failed in 8: 592 kept, 298 left and 294 right | the plan of `vla/nemotron_vla/data.py` | fine-tuning |
| Held-out | 10 (episodes 600 to 609 of the same plan, 5 for each goal) | not in the training set | open-loop MSE |
| Evaluation | 80 for each model and mode | 10000 + i (`pins.SO101_EVAL_SEED`) | closed loop, section 8 |

Check: `collect.py --compare` reads the demonstrations of the Nemotron-VLA run and compares the physics digest of each common episode. Main run: 100 common episodes, 100 with an equal digest.

### 5.2 Convert

[`convert.py`](convert.py) writes a LeRobot v3.0 data set with the upstream writer:

| Feature | Type | Note |
|---|---|---|
| `observation.images.side` | video (AV1, PyAV `libsvtav1`) | The history clip reads only video features (upstream `context_sampling_sagevla_a2.py:98-103`) |
| `observation.images.wrist_cam` | video | |
| `observation.state` | float32 (6) | `obs[0:6]` |
| `action` | float32 (6) | joint target minus hover |
| `task` | text | the training instruction of the goal |
| `meta/episodes_language.jsonl` | Memory, Scene, Subtask | 3 segments for each episode, our rule (below) |

The language segments are our rule, not upstream data. Upstream trains the text targets on its own annotations.

| Segment | Ends when | Subtask text |
|---|---|---|
| reach | the gripper is within 2 cm of the cube | `move the gripper to the cube` |
| lift | the cube centre is higher than 5 cm | `grasp the cube and lift it` |
| move | the episode ends | `move the cube to the <goal> and hold it there` |

Only the last Subtask names the side. The Scene text never names it.

Checks of the conversion (from `conversion.json` of the run):

| Check | Value |
|---|---|
| Cube position from the stored observation against MuJoCo | Maximum 14.2 mm (training set), 3.8 mm (held-out). In the worst episode (292), the cube moves 8.8 mm between the last two observations |
| PSNR of the decoded video against the raw frames, episode 0 | Side 34.05 dB, wrist 34.21 dB (held-out: 33.99 dB, 34.39 dB) |

### 5.3 Normalization statistics

The upstream script `util_scripts/compute_norm_stats_single.py` computes mean and standard deviation of the state and of the delta chunks (50 steps).
The training and the policy read the same file: `$HF_LEROBOT_HOME/stats/delta/<data set>/stats.json`.

## 6. Environment and Downloads

[`install_env.sh`](install_env.sh) makes the environment in `$IMV_DATA/sagevla_a2` in 4 steps:

| Step | Result | Pin |
|---|---|---|
| 1 | `src/`: `git archive` of the upstream commit, plus our schema | `pins.UPSTREAM_COMMIT` |
| 2 | `venv/`: Python 3.11, torch 2.10.0 (CUDA 12.8), transformers 5.2.0, flash-linear-attention 0.5.0, tilelang 0.1.16, deepspeed 0.19.5 | [`env/requirements.lock.txt`](env/requirements.lock.txt) |
| 3 | The Transformers patch of upstream step 7: the SageVLA-A2 copy of `modeling_qwen3_5.py` | upstream `tutorials/installation.md` |
| 4 | `ffmpeg/`: FFmpeg 7.1 shared libraries from conda-forge, for torchcodec | [`env/ffmpeg.pixi.lock`](env/ffmpeg.pixi.lock) |

tilelang is necessary only for training on Hopper GPUs (H100, H200). There, flash-linear-attention 0.5.0 refuses its Triton backward pass of the gated delta rule with Triton 3.4 or newer. The reason is wrong results (`fla/ops/common/chunk_o.py:715`, fla issue #640). With tilelang installed, fla uses its TileLang kernel. The TileLang kernel compiles with `nvcc`. Thus the job sets `CUDA_HOME` to a complete CUDA toolkit of the node.
The check stage runs [`check_fla.py`](check_fla.py) on GPU 0. It compares the forward and backward pass of the kernel (bfloat16) with the float32 reference of fla (`naive_recurrent_gated_delta_rule`).

Result on the H200 NVL of the main run, from `$IMV_DATA/sagevla_a2/runs/main/check_fla.json`. Shapes: sequence 512, 4 heads of 128 x 128. Relative error: norm of the difference / norm of the reference.

| Quantity | Relative error |
|---|---|
| Output | 0.00568 |
| Gradient of q, k, v | 0.006, 0.00625, 0.00542 |
| Gradient of the gate g and of beta | 0.00602, 0.00535 |

The check passes below 0.05. The errors are those of bfloat16 inputs (8 mantissa bits: about 0.004 for one rounding).

[`fetch.py`](fetch.py) downloads 4 Hugging Face repositories at fixed revisions and writes the SHA-256 of each file to `MANIFEST.json`.
No repository has a gate. No account is necessary.

| Key | Repository | Size | License (model card) |
|---|---|---|---|
| base | `InternRobotics/SageVLA-A2-base` | 10.85 GB (10 files) | CC BY-NC-SA 4.0 |
| qwen | `Qwen/Qwen3.5-4B` | 9.34 GB (14 files) | Apache-2.0 |
| fast | `physical-intelligence/fast` | 7 files | Apache-2.0 |
| ibq | `TencentARC/IBQ-Tokenizer-16384-Pretrain` | 0.89 GB (4 files) | Apache-2.0 |

The model code builds the Qwen3.5 backbone from `Qwen/Qwen3.5-4B` before it loads the SageVLA-A2 weights. Thus the Qwen download is necessary also for inference.

## 7. Fine-Tuning

The train stage runs the upstream trainer `src/lerobot/scripts/lerobot_train.py` with the arguments of the upstream launcher [`launch/sagevla_a2_finetune.sh`](https://github.com/Sage-PhysicalAI/SageVLA-A-series/blob/f52d2252f9daecb7a12054e3e3bcc994267addbd/launch/sagevla_a2_finetune.sh#L68-L120) (lines 68 to 120).
All weights train: the backbone, the vision encoder and the action expert.

| Setting | Upstream launcher | This lesson | Why the change |
|---|---|---|---|
| Steps | 30,000 | 3,000: 192,000 samples / (16 x 4 GPUs) | Budget: one node for one job. 1.30 epochs of our 148,000 frames |
| Warmup steps | 1,000 | 7.5 % of the steps: 225 | Shorter run |
| Batch | 8 for each GPU | 16 for each GPU (section 7.1) | Fill the GPU memory |
| Optimizer | Muon (matrices) + AdamW, lr 5e-5, warmup then cosine decay to 5e-6 (`CosineDecayWithWarmupSchedulerConfig`) | same | |
| Precision | bf16 weights, fp32 masters (DeepSpeed ZeRO-2) | same | |
| Gradient checkpointing | on, 8 full-attention layers not checkpointed | same | |
| Attention | `flash_attention_2` (upstream `configuration_sagevla_a2.py:170`) | `sdpa` | flash-attn needs a source build. SDPA needs no extra package |
| Statistics | external, `delta` | same, from section 5.3 | |
| Save and log | every 10,000 and 200 steps | at the end, every 25 steps | Short run |
| wandb | on | off | No account |

The learning rate stays at the upstream 5e-5 for each batch size.

### 7.1 Batch size probe

At batch 8, the fine-tune used 57 to 67 GB of each 80 GB A100 in the smoke run. An H200 NVL has 141 GB.
Thus the `probe` stage measures before the fine-tune. It runs 12 training steps with each batch size of `TRAIN["batch_probe"]`: 8, 16, 24 and 32 for each GPU ([`probe.py`](probe.py)).
For each run, `nvidia-smi` records the GPU memory each second. The log gives the time of each step; the first 3 steps hold the compilation.
The probe keeps the batch size with the most samples per second at or under 80 % of the GPU memory. It stops after the first run over the cap or with an error.

Result of the main run (`results/summary.json`, key `probe`). Each GPU has 140.4 GiB.

| Batch for each GPU | Global batch | s per step | Samples per s | Peak GPU memory | Share of the GPU memory |
|---|---|---|---|---|---|
| 8 | 32 | 3.256 | 9.83 | 67.2 GiB | 48 % |
| **16** | 64 | 5.734 | 11.16 | 101.5 GiB | 72 % |
| 24 | 96 | 8.228 | 11.67 | 136.6 GiB | 97 %, over the cap |

Batch 24 went over the cap, so the probe stopped before batch 32. It chose batch 16.
Against the planned batch 8, the memory use went from 48 % to 72 %. The throughput went from 9.83 to 11.16 samples per second (+14 %).
Batch 24 gave 4.6 % more throughput at 97 % of the memory.
The fine-tune then ran at 15.88 samples per second: 4.03 s per step, median of 108 log lines. This is faster than the 5.73 s of the probe.

### 7.2 Loss

Loss terms of the run (`train.log`, one line every 25 steps, 120 lines):

| Term | What it scores | Step 25 | Mean of the first 10 % | Mean of the last 10 % |
|---|---|---|---|---|
| `loss` | the total | 13.34 | 6.834 | 4.177 |
| `loss_action` | flow matching of the action expert | 0.133 | 0.0834 | 0.04075 |
| `loss_fast` | FAST action tokens of the backbone | 4.122 | 3.418 | 2.888 |
| `loss_text` | Memory, Scene and Subtask text | 2.093 | 0.200 | 0.000 |
| `loss_future` | IBQ tokens of a future image | 5.793 | 2.381 | 0.882 |
| Gradient norm | | 82.7 | 16.0 | 3.53 |

The total is text + FAST + future + 10 x action: 0.000 + 2.888 + 0.882 + 0.4075 = 4.1775, as in the log (4.177).
`loss_text` falls to 0.000 (3 decimals in the log) by step 100. Our texts come from fixed templates (section 5.2), and the backbone learns them fast.
The loss still falls at the end: 4.261 in the 10 % before the last, 4.177 in the last 10 %.

![Training loss](results/figures/train_loss.png)

## 8. Closed-Loop Evaluation Protocol

The protocol is the one of the Nemotron-VLA lesson, section 10. The lesson code does not change it.

| Item | Value |
|---|---|
| Episodes | 20 for each goal and each instruction set: 80 for each model and reasoning mode |
| Instruction sets | training wording (`lift the cube and hold it on the left`) and new wording (`pick up the block and move it to the left side`) |
| Seeds | 10000 + i, the same plan for all models (`vla/nemotron_vla/data.py`, `episode_plan`) |
| Length | 300 control steps (6 s) |
| Success | cube centre within 5 cm of the named goal at the last step |
| Outcome classes | `named_goal`, `other_goal` (wrong side), `elsewhere` (near no goal). Also `lifted`: cube centre higher than 5 cm at the end (`vla/nemotron_vla/report.py`, `outcomes`) |
| Interval | Wilson 95 % |
| Execution | 25 of the 50 actions of each chunk, then a new chunk (12 chunks for each episode) |

<p align="center">
  <img src="assets/flow_vla-sagevla-a2-eval-loop.png" alt="The MuJoCo client runs on the CPU, the policy server on a GPU. 1. The client sends reset(instruction, seed, reasoning). For 300 control steps: 2. the client sends act(state, side image, wrist image). 3. The server checks its queue. 4. If the queue is empty (every 25 steps), it runs the prefix pass (with the text in mode text) and 10 Euler steps. 5. It answers with one joint target. 6. The client runs a MuJoCo step at 50 Hz. 7. At the end the client sends the episode (chunk times, texts)." width="920">
</p>

*Read the numbers in order: the top frame is the server, the lower frame the client. The dashed arrow repeats the step 300 times.*

[`serve.py`](serve.py) holds one model on one GPU. [`evaluate.py`](evaluate.py) runs the shard `k` of the episode plan: each job with index `i` such that `i mod 16 = k`.
The eval stage starts 32 servers and 32 clients at the same time. Each GPU holds 4 fine-tuned and 4 base servers (`EVAL_SERVERS_PER_GPU`), about 11 GB each. Next to them, the open-loop test of the fine-tuned model runs on GPU 0 and GPU 1.
The number of servers does not change the outcome. The client waits for each chunk, and each job keeps its seed.

## 9. Results

### 9.1 Closed loop on the SO-101

Source: [`results/table.md`](results/table.md) and [`results/summary.json`](results/summary.json) (keys `eval_so101`, `outcomes`, `base_zero_shot`, `nemotron_vla`).
Each row has 40 episodes: 20 for each goal. "train" uses the training instructions, "paraphrase" the new wordings. All rows use the same seeds.

| Model | Reasoning | Instructions | Left | Right | All | 95 % Wilson | Nearest is goal | Other goal | Median ms per chunk (shared GPU) |
|---|---|---|---|---|---|---|---|---|---|
| SageVLA-A2 fine-tuned | none | train | 2/20 | 3/20 | 5/40 | 0.05 to 0.26 | 21 | 0 | 984.0 |
| SageVLA-A2 fine-tuned | none | paraphrase | 6/20 | 3/20 | 9/40 | 0.12 to 0.38 | 21 | 0 | 1588.4 |
| SageVLA-A2 fine-tuned | text | train | 3/20 | 3/20 | 6/40 | 0.07 to 0.29 | 21 | 0 | 2285.8 |
| SageVLA-A2 fine-tuned | text | paraphrase | 3/20 | 4/20 | 7/40 | 0.09 to 0.32 | 24 | 0 | 2138.2 |
| SageVLA-A2 base, zero-shot | none | train | 0/20 | 0/20 | 0/40 | 0.00 to 0.09 | 14 | 0 | 1685.0 |
| SageVLA-A2 base, zero-shot | none | paraphrase | 0/20 | 0/20 | 0/40 | 0.00 to 0.09 | 14 | 0 | 1574.9 |
| Nemotron-VLA vision | - | train | 0/20 | 1/20 | 1/40 | 0.00 to 0.13 | 20 | 1 | - |
| Nemotron-VLA vision | - | paraphrase | 0/20 | 4/20 | 4/40 | 0.04 to 0.23 | 19 | 0 | - |
| Nemotron-VLA state | - | train | 13/20 | 9/20 | 22/40 | 0.40 to 0.69 | 22 | 18 | - |
| Nemotron-VLA state | - | paraphrase | 16/20 | 4/20 | 20/40 | 0.35 to 0.65 | 22 | 18 | - |
| Nemotron-VLA state_centered | - | train | 20/20 | 20/20 | 40/40 | 0.91 to 1.00 | 40 | 0 | - |
| Nemotron-VLA state_centered | - | paraphrase | 20/20 | 0/20 | 20/40 | 0.35 to 0.65 | 20 | 20 | - |

![Where the cube ends](results/figures/so101_outcomes.png)

Outcome classes of the fine-tuned model (`outcomes`):

| Reasoning | Instructions | Named goal | Other goal | Elsewhere | Lifted (centre above 5 cm) | Median distance of a lifted cube to the named goal |
|---|---|---|---|---|---|---|
| none | train | 5 | 0 | 35 | 6 | 1.8 cm |
| none | paraphrase | 9 | 0 | 31 | 10 | 2.5 cm |
| text | train | 6 | 0 | 34 | 6 | 1.1 cm |
| text | paraphrase | 7 | 0 | 33 | 7 | 1.1 cm |

The base model lifts the cube in 0 of 80 episodes.

1. Fine-tuning lifts the success rate above zero. Fine-tuned: 27 of 160 (0.12 to 0.23). Base, zero-shot: 0 of 80 (0.00 to 0.05). The intervals do not overlap.
2. The model takes the goal side from the words. No cube ends at the other goal (0 of 160). 27 of the 29 lifted cubes end within 5 cm of the named goal.
3. The new wordings do not lower the rate: 9/40 and 7/40 against 5/40 and 6/40.
4. The grasp is the bottleneck. In 131 of 160 episodes the cube centre ends lower than 5 cm. "Nearest is goal" is 21 to 24 of 40, near the chance value of 20.
5. Nemotron-VLA `so101_state` and `so101_state_centered` read the vector from the gripper to the cube in the state. They lift the cube in 158 of 160 episodes.
   SageVLA-A2 gets no cube position: only the joints and the two images. `so101_vision` has the same inputs: 5 of 80, cube lifted in 7 of 80.
   Fine-tuned SageVLA-A2 in mode `none`: 14 of 80 (0.11 to 0.27) against 5 of 80 (0.03 to 0.14) for `so101_vision`. The intervals overlap. Thus the data shows no clear difference.
6. `so101_state_centered` succeeds in 40 of 40 episodes with the training wording. With the new wording, it puts 20 of 40 cubes at the other goal. SageVLA-A2 puts none there.

### 9.2 What the model writes in mode `text`

[`evaluate.py`](evaluate.py) keeps the texts of the first 3 chunks of each episode and up to 8 distinct texts. Example: training wording, goal left, episode 0 (a failure):

| Step | Memory | Scene | Subtask |
|---|---|---|---|
| 0 | move the gripper to the cube | The gripper is at the cube on the table. | grasp the cube and lift it |
| 25 | grasp the cube and lift it | The gripper holds the cube above the table. | move the cube to the left and hold it there |
| 50 | move the gripper to the cube | The gripper is at the cube on the table. | grasp the cube and lift it |

Counts over the 80 episodes of the fine-tuned model in mode `text`:

| Check | Episodes |
|---|---|
| A Subtask names the named side | 80 of 80 |
| A Subtask names the other side | 0 of 80 |
| The Scene "The gripper holds the cube above the table" occurs | 80 of 80 |
| That Scene occurs, but the cube centre ends lower than 5 cm | 67 of 80 |
| That Scene occurs at step 25 or 50 | 37 of 80 |

In the demonstrations, the cube centre passes 5 cm at step 23: median, 90 % by step 27. Source: `meta/episodes_language.jsonl` of the data set.
Thus the text follows the time course of the demonstrations. It also goes back to "grasp the cube" after a miss, as at step 50 above.
With the new wording, the texts use the noun of the instruction ("block").

### 9.3 What fine-tuning changed

[`stage.py`](stage.py) compares the fine-tuned file with the base file (`compare_base.json` in the staged folder):

| Part | Tensors | Changed |
|---|---|---|
| Qwen3.5 model (`model.qwen.model`) | 722 | 713 |
| Action expert layers (`model.action_expert.layers`) | 424 | 423 |
| Other parts: output head (`model.qwen.lm_head`), state and action projections, time MLP, norm, marker embeddings, schema version | 16 | 15 |
| All | 1,162 | 1,151 |

Of 5,413,718,561 parameters, 5,413,716,160 changed. Thus full fine-tuning changed all parts of the model.

### 9.4 Open loop on held-out demonstrations

The upstream test `tests/openloop_sagevla_a2.py` predicts a chunk of 50 steps every 50 frames of 10 held-out episodes (2,500 frames).
It adds the state back to the delta. Then it compares the joint targets with those of the expert, in radians.

| Model | Reasoning | Mean squared error (rad²) | ms per chunk |
|---|---|---|---|
| fine-tuned | none | 0.0268 | 1511 |
| fine-tuned | text | 0.0238 | 4160 |
| base | none | 0.0659 | 945 |
| base | text | 0.0706 | 1775 |

The base runs had one GPU each. The fine-tuned runs shared GPU 0 and GPU 1 with 8 eval servers each. Thus their times are longer.

Error for each joint (`rms_rad_per_joint` in `openloop`), mode `none`. A constant prediction at the mean target has an error equal to the spread of the targets:

| Joint | Fine-tuned, RMS error (rad) | Base, RMS error (rad) | Spread of the expert targets (standard deviation, rad) |
|---|---|---|---|
| shoulder_pan | 0.141 | 0.257 | 0.395 |
| shoulder_lift | 0.212 | 0.377 | 0.317 |
| elbow_flex | 0.143 | 0.191 | 0.161 |
| wrist_flex | 0.126 | 0.206 | 0.166 |
| wrist_roll | 0.124 | 0.237 | 0.194 |
| gripper | 0.210 | 0.228 | 0.191 |

Fine-tuning lowers the error of each joint. But for the gripper the error (0.210 rad) is larger than the spread (0.191 rad): in mode `none`, the gripper command is no better than a constant.
In mode `text` it is a little better: 0.174 rad.
A grasp needs the gripper to close at the right step. This agrees with the grasp failures of section 9.1.

### 9.5 Videos

[`results/videos/`](results/videos/) has 16 files of the side camera. For each model: the first 2 episodes of each of the first 4 shards.
The file name gives the model, the mode, the instruction set, the goal, the episode and the outcome. Two of the 8 fine-tuned videos show a success: left 18 and right 19.

### 9.6 Diagnosis

| Observation | Evidence |
|---|---|
| The goal side is right | 0 of 160 cubes at the other goal. The text names the named side in 80 of 80 episodes |
| The grasp fails | 131 of 160 cubes end lower than 5 cm. In mode `none`, the open-loop gripper error is above the spread of the targets |
| The grasp happens in the first chunk | The expert lifts the cube by step 23 (median). The policy executes the first 25 actions of a chunk without new images |
| The demonstrations show almost no second try | 90 % of the demonstrations lift the cube by step 27 |
| The training is short | 3,000 steps and 1.30 epochs; the upstream launcher uses 30,000 steps. The loss still falls at the end (section 7.2) |

The diagnosis points to three remedies:

1. More training steps.
2. Demonstrations with recovery after a missed grasp (DAgger with the PPO expert).
3. RL post-training with the closed-loop success as the reward (section 13).

## 10. Latency and GPU Use

Two latency numbers answer two questions:

| Number | Where | What it includes |
|---|---|---|
| Chunk time in the closed loop (section 9) | `evaluate.py`, each chunk | 8 servers share each GPU, and an open-loop test also runs on GPU 0 and 1. The time includes waiting |
| Chunk time alone | [`bench.py`](bench.py), stage `bench` | One model alone on one GPU. It replays a held-out episode and plans every 25 steps. The first 2 chunks are warm-up |

Result of the main run (`results/summary.json`, key `bench`, 10 chunks for each mode):

| Run | Float type | Reasoning | First chunk (ms) | Median (ms) | p90 (ms) | GPU memory (GB) |
|---|---|---|---|---|---|---|
| base_bf16 | bfloat16 | none | 760.9 | 290.5 | 302.6 | 11.03 |
| base_bf16 | bfloat16 | text | 1084.0 | 1228.2 | 1314.8 | 11.03 |
| ft_bf16 | bfloat16 | none | 842.1 | 289.4 | 307.0 | 11.02 |
| ft_bf16 | bfloat16 | text | 774.7 | 985.8 | 1071.8 | 11.02 |
| ft_fp16 | float16 | none | 32097.5 | 393.8 | 395.5 | 11.21 |
| ft_fp16 | float16 | text | 1241.5 | 938.6 | 977.4 | 11.21 |

float16 (the T4 path of the Kaggle notebook) against bfloat16, same chunks:

| Reasoning | Max difference (rad) | Mean difference (rad) | Latency ratio float16 / bfloat16 |
|---|---|---|---|
| none | 0.03464 | 0.00065 | 1.36 |
| text | 0.01001 | 0.00039 | 0.95 |

The chunk times of the closed loop (section 9.1, 984 to 2286 ms) are 3 to 8 times longer. There, 8 servers share each GPU.

The first chunk of each process is slow. The Triton kernels of flash-linear-attention compile and tune at the first call (`triton.autotune`).
The paper gives 764.5 ms (text) and 128.6 ms (action only) for one chunk (`source.tex` L743), a ratio of 5.9. Our ratio is 3.4 for the fine-tuned model (985.8 / 289.4 ms) and 4.2 for the base model (1228.2 / 290.5 ms).
Our times are longer than those of the paper: 289 against 128.6 ms in mode `none`.
The paper measures on one RTX 5090 (`source.tex` L737). It does not give the history length, the compilation or the attention kernel. We use one H200 NVL and SDPA.
Thus the absolute times do not compare.

GPU use of the main jobs. Sources: `gpu_util_JOB.csv` (one sample every 30 s), key `gpu_util` of `results/summary.json`, the times of the stage logs.

| Job | Stages | Duration | Mean GPU use (4 GPUs) | Peak memory for each GPU (of 140.4 GiB) |
|---|---|---|---|---|
| 26188138 | collect and convert (CPU), open loop of the base model, then the Triton guard of section 12 | 41 min | 13 to 16 % | 19.5 GiB |
| 26189048 | check and probe | 15 min | 15 to 25 % | 136.6 GiB (batch 24) |
| 26189048 | train | 3 h 25 min | 91.5 to 93.4 % | 103.9 GiB (74 %), mean 101.8 GiB |
| 26192247 | eval: 32 servers, 32 clients, open loop of the fine-tuned model | 10 min | 60 to 65 % | 100.8 GiB on GPU 0 and 1 (72 %), 89.8 GiB on GPU 2 and 3 (64 %) |
| 26192247 | bench and report | 3 min | 0 % in the samples | 11.2 GiB |

The train and eval stages use 64 % to 74 % of the GPU memory. The bench stage uses one model alone on one GPU on purpose: it measures latency.

## 11. Published Weights and the Kaggle Notebook

[`stage.py`](stage.py) prepares the two folders for the Hugging Face and Kaggle uploads.

| Folder | Content |
|---|---|
| `$IMV_DATA/hf_staging/sagevla-a2-so101-mujoco/` | `model.safetensors`, `config.json`, `stats.json`, `README.md` (model card), `SHA256SUMS`, `results/summary.json`, `compare_base.json` |
| `$IMV_DATA/kaggle_staging/models/sagevla-a2-so101-mujoco/` | `model-metadata.json`, `pytorch/so101-mujoco/model-instance-metadata.json` and the same files |

Staged files (`SHA256SUMS` in both folders):

| File | Size (bytes) | SHA-256 |
|---|---|---|
| `model.safetensors` | 10,834,087,536 | `352774b315f6ec74a79d6eeee8db3f94bf7c533da88d85de43a17e61397b5eff` |
| `config.json` | 2,748 | `b36c2aeb1d3baedd6ddd057cb2351d894ff9baf6d253de1fdeb8e00dfd76494b` |
| `stats.json` | 11,503 | `9a39914966b41d89d9792ef0efd76a7baceb7afd7cdc999a8718d569f74ca8a4` |

The card has the license CC BY-NC-SA 4.0 and the attribution to Shanghai AI Laboratory. It also has the Qwen, FAST and IBQ licenses and the results of section 9.
In `config.json`, the trainer writes the local path of the base snapshot as `pretrained_path`. The staged copy names `InternRobotics/SageVLA-A2-base` instead. Only the training code reads this field.

[`kaggle/build_kaggle.py`](kaggle/build_kaggle.py) writes the notebook [`kaggle/notebooks/sagevla-a2-so101-reproduce.ipynb`](kaggle/notebooks/sagevla-a2-so101-reproduce.ipynb):

1. It installs a client environment (MuJoCo Playground, `uv sync --frozen`) and a server environment (the lesson lock file without DeepSpeed).
2. It clones the upstream code at the pinned commit and applies the Transformers patch.
3. It downloads Qwen3.5-4B, FAST, IBQ and the fine-tuned checkpoint. It checks the SHA-256 of each checkpoint file.
4. It runs 2 episodes for each goal with the training instructions (1 on the CPU). It compares each episode with the cluster run.

What runs where (measured, section 11.1):

| Hardware | Result |
|---|---|
| T4 (sm_75, 16 GB) | float16 with `policy.use_fp16_autocast`. Upstream hard-codes bfloat16 autocast (`modeling_sagevla_a2.py:213-217`); the T4 has no bfloat16 tensor cores |
| P100 (sm_60) | Does not run on the GPU. Measured on a P100: `CUDA error: no kernel image is available for execution on the device`. The torch 2.10 CUDA 12.8 wheels start at sm_70 |
| CPU | 40 GB of RAM or more: float32, 36.4 GB peak. Less RAM: bfloat16, 23.9 GB peak, slower. Section 11.1 has the times |
| flash-attn | Not needed: the notebook and the lesson use SDPA |

### 11.1 Local test of the notebook

We ran the notebook with `jupyter nbconvert --execute` ([`kaggle/proof_job.sh`](kaggle/proof_job.sh), [`kaggle/proof/proof.json`](kaggle/proof/proof.json)):

| Run | Device | Float type | USER | Episodes | Success | Same outcome as the cluster run | ms per chunk | All cells (min) |
|---|---|---|---|---|---|---|---|---|
| gpu_user | Tesla V100-SXM2-32GB | float16 | not root | 4 | 0 | 2/4 | 1400 | 9.0 |
| gpu_root | Tesla V100-SXM2-32GB | float16 | root | 4 | 0 | 2/4 | 1515 | 9.0 |
| cpu_user | CPU, 72 cores | float32 | not root | 2 | 0 | 2/2 | 12081 | 10.4 |
| cpu4_user | CPU, 4 cores | float32 | not root | 2 | 0 | 2/2 | 20511 | 14.3 |
| cpu4_bf16_user | CPU, 4 cores | bfloat16 | not root | 2 | 0 | 2/2 | 129707 | 62.0 |

These runs used the smoke checkpoint (8 training steps) and the reference of the smoke run: 4 episodes.
A GPU run plays 4 episodes, and 2 of them have a reference. Both agree.
The notebook names the final checkpoint and the reference of the main run (80 episodes). The files have the same format and size, and the code path is the same.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`sagevla-a2-so101-mujoco`](https://huggingface.co/anatolicvs/sagevla-a2-so101-mujoco) | Fine-tuned weights, config and statistics, CC BY-NC-SA 4.0 | 10.8 GB |

Download it:

```bash
hf download anatolicvs/sagevla-a2-so101-mujoco --local-dir sagevla_a2_so101_mujoco
```

## 12. Lessons Learned

Each row is a problem that the pipeline met, its cause and the fix.

| Symptom | Diagnosis | Fix |
|---|---|---|
| The open-loop stage stopped: `ValueError: Repo '.' has no video camera mapped to observation.images.image0` | The history clip reads earlier frames only from video features (upstream `context_sampling_sagevla_a2.py:98-103`). Our first data set stored PNG image features | [`convert.py`](convert.py) writes AV1 video features (`use_videos=True`). PSNR check in section 5.2 |
| `OSError: Could not load this library: .../libtorchcodec_image.so` (`undefined symbol: torch_from_blob`) | torchcodec 1.0.0 expects a newer torch than 2.10. The nodes also have no system FFmpeg | Pin `torchcodec==0.10.0`. Install FFmpeg 7.1 shared libraries from conda-forge (`install_env.sh` step 4). Set `LD_LIBRARY_PATH` only for the commands that read the data set |
| Offline load of Qwen: `IncompleteSnapshotError` (missing `.gitattributes`) | `huggingface_hub` 1.33 refuses a cached snapshot with fewer files than the repository, when offline | [`fetch.py`](fetch.py) downloads all files of each repository |
| DeepSpeed 0.19.5 install: `No module named 'setuptools'` | The DeepSpeed build reads `setuptools` from the target venv | `setuptools>=71,<81` (the upstream range) in [`env/requirements.in`](env/requirements.in); DeepSpeed builds without build isolation |
| Train stage: `ModuleNotFoundError: No module named 'vla'`, then `could not convert string to float: ''` | Our helper that reads the training pins ran Python without the repository on `PYTHONPATH`. The trainer then got empty values | The helper calls the same `pin` function as the rest of the script |
| Upstream `tutorials/installation.md` step 7 says that two `modeling_qwen3_5.py` copies are identical | They differ by one blank line (line 52) | `install_env.sh` copies the SageVLA-A2 copy only |
| Eval stage: all outputs were present, but the job did not stop | A bare `wait` in the eval stage also waited for the `nvidia-smi -l 30` sampler, a background child that never ends | The stage waits only for the process numbers that it started |
| Kaggle notebook on the CPU, float32: 36.4 GB peak host memory | The model loads in float32 on the host (21.7 GB for 5.4B weights) and the CPU path keeps it there | The notebook reads the RAM size. Below 40 GB it uses bfloat16: 23.9 GB peak, but 35.4 s per chunk on 16 threads. A RAM check prints a warning |
| Main job 26188138 on 4 x H200 NVL: probe and train stage, `RuntimeError: Triton >= 3.4.0 on Hopper GPUs produces incorrect results for gated chunk_bwd_dqkwg (see #640). Please install tilelang` | A guard of flash-linear-attention 0.5.0 (`fla/ops/common/chunk_o.py:715`). The smoke runs used A100 GPUs, which the guard does not stop. Also, our probe took a failed run for a too-large batch and started the fine-tune with batch 8 | tilelang 0.1.16 in the lock file, `CUDA_HOME` in the job, a gradient check in the check stage (section 6). The probe stops the job if a run fails for a reason other than out of memory |
| Local test of the TileLang kernel on a V100: `fatal error: cuda_runtime.h: No such file or directory` | The CUDA 12 folders of that machine hold `nvcc` but no runtime headers. CUDA 13 does not compile for sm_70 | The job takes the newest toolkit with `nvcc` and `cuda_runtime.h`. The gradient check ran on the H200 instead |
| The model card of the smoke run gave 4,000 steps and batch 8. The run had 8 steps | `stage.py` read the planned values in `pins.py` | `stage.py` reads `train_plan.json` of the run |

## 13. Questions and Short Answers

| Question | Short answer from this lesson |
|---|---|
| Why a separate action expert and not action tokens? | The expert denoises 50 continuous targets in 10 cheap steps on the cache of one backbone pass. Action tokens (FAST) need one decoder pass per token. SageVLA-A2 trains both and acts with the expert |
| Why does mode `none` cost so much less than mode `text`? | In mode `text` the 4B backbone first decodes the Memory, Scene and Subtask text token by token. Then the expert acts. Section 10 has the measured ratio |
| What does fine-tuning change? | All weights. Section 9.3 counts the changed tensors against the base file |
| How do you move a VLA to a new robot? | A robot schema maps joints to the shared slots. Delta actions and per-robot statistics make the numbers comparable to pretraining |
| How do you check that the VLA reads the instruction? | Put the goal only in the words. Count `other_goal` outcomes. Test new wordings. Section 9 |
| What is the evidence that the comparison is fair? | Same scene, same seeds, same success rule, same episode plan as Nemotron-VLA. The demonstrations repeat the Nemotron-VLA demonstrations bit for bit (section 5.1) |
| What would you do next for RL post-training? | Use the closed-loop outcome of section 9 as the reward. The 10 Euler steps are deterministic, thus a chunk has no likelihood for a policy gradient. Two options: add noise to the Euler steps, or train a small residual policy on the chunk. [`vla/rl_post_training/`](../rl_post_training/README.md) runs GRPO and GDPO on the DDPM head of Nemotron-VLA, whose steps are Gaussian |

## 14. Tests and Checks

| Command | What it checks |
|---|---|
| `pixi run --frozen -e pora python -m pytest -q vla/sagevla_a2/tests` | Action scale and inverse, clipping, language segments, cube positions. The state holds no goal. Evaluation plan and shards, Wilson intervals, train-log parser, 32-slot schema |
| `pixi run --frozen -e pora python -m pytest -q vla/sagevla_a2/kaggle/tests` | The notebook is the current build and carries the repository files unchanged. No outputs, no upstream code, no private path. Pins agree with the lesson |

Results of the last check:

| Check | Result |
|---|---|
| Lesson tests, lesson venv | 16 passed |
| Lesson tests, `pora` | 15 passed, 1 skipped (it needs `lerobot`) |
| Kaggle tests | 8 passed |
| `ruff check` on `vla/sagevla_a2`, `slurms/` | no finding |

## 15. Reproduce

```bash
# 1. Environment (a node with internet), then the weights with SHA-256 checks
bash vla/sagevla_a2/install_env.sh
$IMV_DATA/sagevla_a2/venv/bin/python -m vla.sagevla_a2.fetch
# 2. Smoke run: 6 demonstrations, 8 training steps, 1 episode for each goal and set
sbatch --export=ALL,SMOKE=1,RUN=smoke slurms/sagevla_a2.sh
# 3. Main run: one node with 4 GPUs
sbatch --export=ALL,RUN=main slurms/sagevla_a2.sh
# 4. Hugging Face and Kaggle upload folders
$IMV_DATA/sagevla_a2/venv/bin/python -m vla.sagevla_a2.stage --run $IMV_DATA/sagevla_a2/runs/main \
    --summary vla/sagevla_a2/results/summary.json
# 5. The Kaggle notebook and its local test
python vla/sagevla_a2/kaggle/build_kaggle.py --hub $IMV_DATA/hf_staging/sagevla-a2-so101-mujoco \
    --reference $IMV_DATA/sagevla_a2/runs/main
sbatch --constraint=V100 vla/sagevla_a2/kaggle/proof_job.sh       # GPU runs, as user and as root
sbatch -p "$IMV_CPU_PARTITION" --export=ALL,RUNS="cpu4_user cpu4_bf16_user" \
    vla/sagevla_a2/kaggle/proof_job.sh                                     # 4 cores, as a Kaggle CPU session
python vla/sagevla_a2/kaggle/build_kaggle.py --collect $IMV_DATA/sagevla_a2/kaggle_proof/job_*/* --note "..."
python vla/sagevla_a2/kaggle/build_kaggle.py
```

The Nemotron-VLA lesson must run first: its environment, its PPO expert and its `results/summary.json` are inputs here.

## 16. Licenses and Sources

| Part | License | Source |
|---|---|---|
| Lesson files in `vla/sagevla_a2/`, `slurms/sagevla_a2.sh` | Apache-2.0 (repository license) | this repository |
| SageVLA-A-series code | CC BY-NC-SA 4.0, Copyright (c) 2026 Shanghai AI Laboratory. Not in this repository | `LICENSE` at `f52d225` |
| `configuration_sagevla_a2.py`, `modeling_sagevla_a2.py` | Apache-2.0 file headers (Physical Intelligence, Hugging Face) inside the CC BY-NC-SA repository | file headers at `f52d225` |
| SageVLA-A2-base weights | CC BY-NC-SA 4.0, no gate | Hugging Face API, `cardData.license` |
| Our fine-tuned weights | CC BY-NC-SA 4.0 (a derivative of SageVLA-A2-base), with attribution | `stage.py` model card |
| Qwen/Qwen3.5-4B, physical-intelligence/fast, TencentARC/IBQ-Tokenizer-16384-Pretrain | Apache-2.0 | Hugging Face API at the pinned revisions |
| MuJoCo Playground, MuJoCo Menagerie SO-101 | Apache-2.0 | `vla/nemotron_vla/README.md` |
