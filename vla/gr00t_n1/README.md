# GR00T N1 2B: the Humanoid VLA Read From Its Code, Measured Open Loop and Post-Trained

GR00T N1 is the open vision-language-action model of NVIDIA for humanoid robots.
It reads one camera image, one instruction and the joint state of the robot. It writes the next 16 joint targets.
This lesson runs the released 2B model on recorded GR-1 episodes and opens each part of one call.
It measures the action error against the recorded actions and the time of a call.
It also measures the effect of the denoising steps and of the instruction.
Then it post-trains the model with the upstream script on 100 CanSort episodes, with four seeds at the same time.
The lesson scores the post-trained models on 50 held-out episodes.
Our own short copy of the flow-matching sampler gives the same actions as the upstream head, bit for bit.
One Slurm job does all of it on one node with 4 GPUs. Each number comes from a file in [`results/`](results/).
All results are open loop on recorded data. No number comes from a simulator rollout or a real robot.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream code | [NVIDIA/Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T/tree/755876a9afdb41ca6eb6383b36f4a0adb085c73f), tag `n1-release`, commit `755876a`, Apache-2.0. Cloned by `install_env.sh` |
| Model | [`nvidia/GR00T-N1-2B`](https://huggingface.co/nvidia/GR00T-N1-2B/tree/fc879581ca32f4f6d6e02cf0cc80452f6b0c3873), revision `fc87958`: 2,190,016,752 weights in bfloat16 ([`results/inspect.json`](results/inspect.json)) |
| Paper | Bjorck et al., "GR00T N1: An Open Foundation Model for Generalist Humanoid Robots", [arXiv 2503.14734](https://arxiv.org/abs/2503.14734) |
| Data | `demo_data/robot_sim.PickNPlace` of the upstream repository (5 episodes). CanSort of [`nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f) (`gr1_arms_only.CanSort`): episodes 0 to 99 for training, 950 to 999 held out |
| Pipeline | [`slurms/gr00t_n1.sh`](../../slurms/gr00t_n1.sh): 8 stages on 4 x H200 NVL, 58 minutes |
| Results | [`results/summary.json`](results/summary.json), figures in [`results/figures/`](results/figures/) |
| Code | Python modules in this folder; tests in [`tests/`](tests/) |

### 1.2 Main results

| Question | Answer | Section |
|---|---|---|
| Does our own Euler sampler give the upstream actions? | Yes: largest difference 0.0 over 15 calls on the real weights (K = 1 to 16, 3 seeds) | 3.4 |
| Does our evaluation repeat the upstream script? | Upstream `eval_policy.py`, 4 runs: MSE 0.303 to 0.362. Ours, same protocol: 0.325 | 7.1 |
| Which K gives the lowest MSE? | K = 1 (0.929); K = 16 gives 1.127. One step returns close to the mean action, and the mean minimizes the MSE | 7.2 |
| How fast is one call? | 30.1 ms with K = 4 on one H200, batch 1. Each Euler step costs about 3.9 ms. Batch 512: 571 chunks/s | 7.3 |
| Does the model read the instruction? | Another object name: no measurable change. An empty instruction lowers the MSE by 9 % (demo) and 48 % (CanSort) | 7.4 |
| What does post-training change on held-out episodes? | MSE 0.830 before, 0.0036 after (mean of 4 seeds). Holding the current joint state gives 0.087. The released model is worse than this; the post-trained models are 24 times better | 7.5 |
| Does the job use the node? | Post-training: 4 GPUs at 86 to 89 % use, 80 % memory (112 of 140 GiB), 211 samples/s for each GPU | 7.6 |

### 1.3 Stage map

![The GR00T N1 lesson](results/figures/pipeline.png)

### 1.4 Source rule

Each number comes from a file in `results/`, written by the job of section 5.
Each claim about the code names a file and its lines at commit `755876a` of Isaac-GR00T.
Paths start at the root of that repository, for example `gr00t/model/policy.py:184`.
Each claim about the paper names a section, a table or an equation of arXiv 2503.14734 v2.

## 2. Terms

| Term | Meaning in this lesson |
|---|---|
| Backbone | Eagle-2: SigLIP vision tower, pixel shuffle, MLP, then the first 12 layers of the SmolLM2 language model |
| VL tokens | The output of the backbone: image tokens and text tokens, width 1536 |
| Action head | `FlowmatchingActionHead`: state encoder, action encoder, diffusion transformer (DiT), action decoder |
| Embodiment slot | One of 32 index positions of the body-specific MLPs. The tag `gr1` selects slot 24 |
| Chunk | 16 future actions, predicted in one call |
| Flow time tau | 0 is pure noise, 1 is the action chunk (the convention of the code) |
| K | The number of Euler steps from noise to the chunk |
| Episode | One recorded demonstration. Demo episodes are 328 to 470 steps long; CanSort episodes 276 to 349, at 20 Hz |
| Noise sample | One draw of the initial noise. The evaluation predicts 8 or 16 noise samples for each observation in one batched call |
| Open-loop MSE | Mean squared error between predicted and recorded joint targets, in radians squared, on recorded episodes |
| Statistics | The minimum and maximum of each action dimension. They map actions to [-1, 1] and back |

## 3. Core Architecture

### 3.1 One call, step by step

The shapes come from one call on demo episode 0, step 0 ([`results/inspect.json`](results/inspect.json)).

| Step | Tensor | Code |
|---|---|---|
| 1. Observation | Image 256 x 256 x 3 (uint8). State: 4 groups, 26 joint angles. Instruction: "pick the pear from the counter and place it in the plate" | `gr00t/experiment/data_config.py:49-95` |
| 2. Image transform | center crop 95 %, resize to 224 x 224 | `data_config.py:101-102` |
| 3. State transform | sin and cos of each angle: 52 numbers, padded with zeros to 64 | `data_config.py:112-113`, `gr00t/model/transforms.py:194-224` |
| 4. Prompt | chat format: a system message, then the image and the instruction as the user turn. 99 tokens, of which 64 are image tokens | `transforms.py:163-171` |
| 5. Vision | SigLIP, 27 layers: 16 x 16 patches of width 1152. Pixel shuffle 0.5: 64 tokens of width 4608. `mlp1` maps them to 2048 | `gr00t/model/backbone/eagle2_hg_model/modeling_eagle_chat.py:222-266` |
| 6. Language model | The image tokens replace the `<IMG_CONTEXT>` placeholders. The first 12 of 24 SmolLM2 layers run | `gr00t/model/backbone/eagle_backbone.py:52-70`, `:113-114` |
| 7. VL tokens | the last hidden state, a linear map 2048 to 1536: 99 x 1536 | `eagle_backbone.py:127-128` |
| 8. Noise | 16 x 32 numbers from one `torch.randn` | `gr00t/model/action_head/flow_matching_action_head.py:334-338` |
| 9. Tokens of the DiT | one state token (MLP of slot 24) and 16 action tokens (MLP of slot 24, with the flow time) | `flow_matching_action_head.py:329`, `:352-362` |
| 10. DiT | 16 blocks. Even blocks attend to the 99 VL tokens; odd blocks attend to the 17 own tokens | `gr00t/model/action_head/cross_attention_dit.py:273-289` |
| 11. Velocity | decoder MLP of slot 24 on the last 16 tokens: 16 x 32 | `flow_matching_action_head.py:370-372` |
| 12. Euler steps | steps 9 to 11 run K times; each step adds velocity / K | `flow_matching_action_head.py:344-375` |
| 13. Actions | The first 26 of 32 numbers, mapped back with the statistics. Result: 4 groups of 16 x 7 or 16 x 6 | `gr00t/data/transform/state_action.py:205-208` |

Paper Sec. 2.1 says "we use the representations from the 12th layer". The code removes layers 13 to 24 (`eagle_backbone.py:113-114`).
In transformers 4.45.2 the last hidden state comes after the final RMSNorm of the model.
So the head sees layer 12 through that norm (`transformers/models/llama/modeling_llama.py:1019-1023`).

### 3.2 Where the weights are

| Module | Weights | Share |
|---|---|---|
| SigLIP vision tower | 412,442,352 | 18.8 % |
| `mlp1`, vision to language | 13,644,800 | 0.6 % |
| SmolLM2, 12 kept layers and embeddings | 906,045,440 | 41.4 % |
| Linear map 2048 to 1536 | 3,147,264 | 0.1 % |
| DiT, 16 blocks | 537,803,776 | 24.6 % |
| State encoder, 32 slots | 52,510,720 | 2.4 % |
| Action encoder, 32 slots | 228,212,736 | 10.4 % |
| Action decoder, 32 slots | 34,636,800 | 1.6 % |
| Position embedding | 1,572,864 | 0.1 % |
| Total | 2,190,016,752 | 100 % |

The backbone holds 1,335,279,856 weights; the paper gives "1.34B in the VLM" (Sec. 2).
Each embodiment slot holds 9,855,008 weights. Upstream initializes a slot with W = 0.02 N(0, 1) and b = 0 (`flow_matching_action_head.py:70-71`).
In the released weights, 10 of the 32 slots differ from this start. These are the slots 17 to 20, 24 and 27 to 31.
Slot 31 (`new_embodiment`) has a trained action encoder and decoder, but its state encoder still has b = 0.

### 3.3 Flow matching in the action head

Training draws noise and a flow time, mixes the action chunk with the noise, and fits the velocity:

```math
x_\tau = (1-\tau)\,\varepsilon + \tau A, \qquad
v^\star = A - \varepsilon, \qquad
\mathcal{L} = \frac{\sum m \odot \bigl(V_\theta(x_\tau, \tau) - v^\star\bigr)^2}{\sum m}
```

Inference starts at noise and takes K Euler steps of size 1/K:

```math
x_0 = \varepsilon \sim \mathcal{N}(0, I), \qquad x_{k+1} = x_k + \tfrac{1}{K}\, V_\theta\bigl(x_k, \lfloor 1000\,k/K \rfloor\bigr)
```

| Fact | Code or paper | Checked by |
|---|---|---|
| The mix and the target velocity `action - noise` | `flow_matching_action_head.py:286-287` | `test_our_sampler_equals_upstream_get_action` |
| tau = (s - u) / s with u ~ Beta(1.5, 1) and s = 0.999 | `flow_matching_action_head.py:259-261`, paper Sec. 2.1 | `test_flow_time_distribution_of_training` |
| E[tau] = 0.3994 and P(tau < 0.5) = 0.647: training sees noisy inputs more often | derived from the line above | same test |
| u can pass s, so tau goes down to -0.001 (probability 0.0015) | derived | same test |
| The network sees the integer bucket floor(1000 tau), not tau | `flow_matching_action_head.py:290`, `:345-346` | `test_integer_time_bucket_equals_the_upstream_float_rule` |
| For K = 16 the buckets are 0, 62, 125, 187, ...: the true flow time 1/16 = 0.0625 becomes 0.062 | derived | `test_time_bucket_floors_the_flow_time_for_k_16` |
| Paper eq. 1 writes the target as `eps - A`. With the update `+ V / K` that sign moves away from the action | paper Sec. 2.1 | `test_paper_sign_of_the_velocity_does_not_reach_the_action` |
| The `config.json` of the weights sets K = 16. `scripts/eval_policy.py` and paper Sec. 2.1 use K = 4 | `config.json` of the weights, `scripts/eval_policy.py:76-80` | `results/inspect.json` |

### 3.4 Our sampler

[`flow_euler.py`](flow_euler.py) writes the inference loop again in about 40 lines.
`euler_sample` integrates any velocity function. `gr00t_velocity` builds the tokens of the DiT from the upstream modules.
`check_real_head` runs it and the upstream `get_action` on the same backbone output and the same noise.
The test uses the real weights in bfloat16, K = 1, 2, 4, 8, 16 and 3 seeds.
The actions are equal: largest difference 0.0 ([`results/flow_euler_check.json`](results/flow_euler_check.json)).

### 3.5 Statistics and the embodiment tag

The policy maps the actions from [-1, 1] back to radians with the statistics of `experiment_cfg/metadata.json` (`gr00t/model/policy.py:240-258`).
The released file holds the statistics of the pre-training data for `gr1`. Post-training writes the statistics of its training split (`gr00t/experiment/runner.py:74-84`).
The ranges differ by a large factor. Example: `right_arm`, joint 0. The released range is -2.32 to 1.78 rad. The CanSort train split has -1.04 to 0.31 rad.
Section 7.5 measures how much of the post-training gain comes from the statistics alone.

## 4. Prerequisites

| Need | Value |
|---|---|
| GPU | Compute capability 8.0 or newer: the Eagle-2 config asks for flash-attention 2. One call needs 4.2 GiB. Post-training with batch 192 needs 111 GiB. The run used 4 x H200 NVL (140 GiB each) |
| CPU | 128 cores for the job: 4 post-training runs with 30 data loader processes each |
| Disk | 13.4 GiB in `$GR00T_N1_ROOT` (default `$IMV_DATA/gr00t_n1`). Parts: venv 8.8 GiB, Python 0.2 GiB, model 4.1 GiB, data 0.2 GiB, upstream clone 83 MiB. Each post-trained model adds 8.2 GiB |
| Internet | Only for `install_env.sh`. The job runs offline (`HF_HUB_OFFLINE=1`) |
| Tools | git, `uv` (here through `pixi exec uv`), `rsvg-convert` for the PNG of the stage map |
| License | The weights are for "research or evaluation purposes only" (NVIDIA OneWay Noncommercial License). See section 13 |

## 5. Quickstart

From the repository root:

```bash
# 1. Upstream clone at the pin, venv from the lock file, model and data with hashes (one time, internet)
bash vla/gr00t_n1/install_env.sh
G=${GR00T_N1_ROOT:-$IMV_DATA/gr00t_n1}
# 2. CPU tests (one minute)
PYTHONPATH=$PWD $G/venv/bin/python -m pytest -q vla/gr00t_n1/tests
# 3. A small run of all stages (10 minutes)
sbatch --time=0-01:00:00 --export=ALL,SMOKE=1,RUN=smoke slurms/gr00t_n1.sh
# 4. The full run
sbatch slurms/gr00t_n1.sh
# 5. Only some stages again, for example the evaluation of the post-trained models and the report
sbatch --export=ALL,STAGES="evalft report" slurms/gr00t_n1.sh
# 6. Loss, grad norm, learning rate, samples/s, GPU memory and held-out MSE of each seed (the job sets TENSORBOARD_ROOT)
$G/venv/bin/tensorboard --logdir "$TENSORBOARD_ROOT/gr00t_n1"
```

Each stage skips work whose output exists. Delete the output of a stage to run it again.
A gated download needs a Hugging Face token. The lesson needs none: model and data are open.

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `gr00t_n1`. Read `train/loss` during the training. `eval/cansort_heldout_mse_all` follows at its end.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match gr00t_n1/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions gr00t-n1-2b-cansort-finetunes    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## 6. The open-loop protocol

### 6.1 The upstream rule

`gr00t/utils/eval.py:37-121` scores a policy on one recorded episode:

1. At each step t with t mod 16 = 0, the policy predicts a chunk.
   The input is the recorded observation of step t.
2. The rule compares prediction j of the chunk with the recorded action of step t + j.
3. The MSE is the mean over all steps and all dimensions of the chosen groups (`eval.py:85`).

`scripts/eval_policy.py` uses this rule with `right_arm` and `right_hand`, the first 150 steps and K = 4.

### 6.2 Our implementation

[`common.chunked_rollout`](common.py) reads each observation one time for each chunk, not each step.
The recorded action of step t + j is row j of the action window of step t.
The window has the delta indices 0 to 15 (`data_config.py:65`).
`test_chunked_rollout_equals_upstream_calc_mse` checks the result against the upstream `calc_mse_for_single_trajectory`: relative difference below 1e-12.
[`openloop.py`](openloop.py) adds four things:

| Addition | Why |
|---|---|
| All 4 action groups, and each group alone | The right arm alone hides the hands, which have the largest error |
| 8 noise samples in one batched call (16 for the demo instruction test) | The spread over noise is part of the result. A model call with batch 8 takes 34.7 ms, with batch 1 25.7 ms (section 7.3) |
| One seed for each episode | Each K, each instruction and each model sees the same noise. So each difference is a paired difference |
| A 95 % interval from a bootstrap over episodes (10,000 resamples) | Episodes, not noise samples, are the independent units |

All rows of a batch hold the same prompt, so the tokenizer adds no padding.
This matters: the DiT ignores the padding mask of the VL tokens (`cross_attention_dit.py:283-288`; `test_dit_cross_attention_ignores_the_padding_mask`).
Row 0 of a batch gets the noise of a single call. Its actions differ from the single call by at most 0.012 rad, from bfloat16 rounding.
Other noise samples differ by up to 0.338 rad ([`results/inspect.json`](results/inspect.json), `batch_of_8`).

## 7. Results

### 7.1 The upstream script as anchor

The job runs `scripts/eval_policy.py` unchanged 4 times ([`results/upstream_eval_policy.json`](results/upstream_eval_policy.json)).
The script sets no seed, so its number moves between runs.

| Evaluation | MSE, right arm and right hand, 5 episodes, 150 steps, K = 4 |
|---|---|
| Upstream `eval_policy.py`, runs 1 to 4 | 0.303, 0.313, 0.356, 0.362 |
| Ours, same protocol, mean of 8 noise samples | 0.325 |
| Ours, each episode (0 to 4) | 0.134, 0.057, 0.029, 0.281, 1.124 |

Episode 4 holds most of the error in both evaluations (upstream: 1.149 to 1.466).

### 7.2 Denoising steps K

![Error and latency against K](results/figures/ksweep.png)

Demo data, all 4 groups, 5 episodes x 8 noise samples, full episodes ([`results/openloop_demo_ksweep.json`](results/openloop_demo_ksweep.json)):

| K | MSE | 95 % interval | MSE(K) - MSE(16), paired | 95 % interval | Spread over noise samples (std of the MSE) |
|---|---|---|---|---|---|
| 1 | 0.929 | 0.809 to 1.020 | -0.199 | -0.249 to -0.134 | 0.009 |
| 2 | 1.033 | 0.874 to 1.166 | -0.095 | -0.133 to -0.055 | 0.035 |
| 4 | 1.100 | 0.914 to 1.247 | -0.027 | -0.046 to -0.006 | 0.064 |
| 8 | 1.123 | 0.931 to 1.268 | -0.005 | -0.013 to 0.004 | 0.078 |
| 16 | 1.127 | 0.941 to 1.267 | 0 | | 0.084 |

Fewer steps give a lower MSE. The flow-matching target explains it.
At tau = 0 the input is pure noise, so the best velocity is E[A | observation] - noise.
One Euler step from the noise then lands on E[A | observation], the mean action. The mean minimizes the expected squared error.
More steps follow the flow to a sample of the action distribution. A sample adds its own spread to the error.
The data agree. With K = 1 the 8 noise samples give almost one answer (spread 0.009). With K = 16 the spread is 0.084.
So the open-loop MSE rewards the mean action. It does not measure whether a chunk is a valid motion.
K = 4, the value of the paper, is within 0.027 of K = 16.

### 7.3 Latency and throughput

One H200 NVL, nothing else on the node, 200 timed calls after 20 warm-up calls, CUDA synchronized ([`results/latency.json`](results/latency.json)).
The 10 % and 90 % quantiles are within 0.3 ms of each median.

| Part, batch 1 | K = 1 | K = 2 | K = 4 | K = 8 | K = 16 |
|---|---|---|---|---|---|
| Transforms (CPU) | 2.9 ms | | | | |
| Backbone | 9.4 ms | | | | |
| Action head | 4.1 ms | 8.0 ms | 15.9 ms | 31.6 ms | 62.9 ms |
| Whole `get_action` | 18.2 ms | 22.2 ms | 30.1 ms | 45.7 ms | 77.2 ms |

Each Euler step costs about 3.9 ms; the backbone runs one time for each call.
The README of `n1-release` gives L40 times: 22.92 ms for the backbone, 4 x 9.90 ms for the head (`README.md:278-286`).

| Batch, K = 4, model call | 1 | 8 | 32 | 128 | 512 | 1024 |
|---|---|---|---|---|---|---|
| Time | 25.7 ms | 34.7 ms | 70.8 ms | 235 ms | 896 ms | 1800 ms |
| Chunks per second | 39 | 231 | 452 | 545 | 571 | 569 |
| Peak memory | 4.1 GiB | 4.2 GiB | 4.5 GiB | 5.5 GiB | 9.6 GiB | 15.0 GiB |

The throughput stops to grow from batch 128 on. Memory is not the limit: batch 1024 needs 15 GiB of 140 GiB.

### 7.4 The instruction

![Instruction: recorded, empty or wrong](results/figures/language.png)

Each episode runs with three instructions and the same noise: the recorded one, an empty string, and a wrong one.
The wrong instruction names another object (demo data: the instruction of the next episode) or swaps "blue" and "red" (CanSort).

| Data | Recorded | Empty | Wrong | Empty - recorded, paired | Wrong - recorded, paired |
|---|---|---|---|---|---|
| Demo, 5 episodes x 16 noise samples | 1.110 | 1.014 | 1.101 | -0.097 (-0.141 to -0.052), 5 of 5 episodes lower | -0.009 (-0.036 to 0.025) |
| CanSort held-out, 50 episodes x 8 noise samples | 0.830 | 0.434 | 0.839 | -0.396 (-0.411 to -0.380), 50 of 50 lower | +0.009 (+0.001 to +0.017), 30 of 50 higher |

The intervals are 95 % bootstrap intervals over episodes. For scale: two noise samples of one episode differ by 0.057 (demo) and 0.041 (CanSort) in median.
On the demo data, another object name does not change the error. On CanSort, the swapped colour raises it by 1 %.
An empty instruction lowers the error on both data sets. Section 7.2 gives the reason why a lower MSE need not mean a better chunk.
The open-loop MSE cannot tell whether the arm moves to the named object. That needs a closed-loop test in a simulator.

### 7.5 Post-training on CanSort

![Post-training on CanSort](results/figures/posttrain.png)

The job runs the upstream `scripts/gr00t_finetune.py` with its defaults:

| Setting | Value | Source |
|---|---|---|
| Trained parts | Vision tower and `mlp1`, projectors of the action head, DiT. The language model stays frozen | `scripts/gr00t_finetune.py:65-75`, `gr00t/model/backbone/eagle_backbone.py:160-167` |
| Optimizer | AdamW (betas 0.95, 0.999), learning rate 1e-4, cosine schedule, warmup 5 %, weight decay 1e-5, bfloat16 | `gr00t_finetune.py:81-87`, `:165-179` |
| Steps and batch | 3000 steps, batch 192 (the probe stage, section 7.6). About 18 passes over the 100 train episodes | `results/probe.json`, `results/trainer_state_seed0.json` |
| Seeds | 0 to 3, one for each GPU, all at the same time | [`finetune.py`](finetune.py) |
| Embodiment | `--embodiment-tag gr1`: slot 24 of the released weights | section 3.5 |

The policy without learning keeps the current joint state for the whole chunk ([`baseline.py`](baseline.py)).
Its MSE is the scale: a model above it has not learned how the joints move.

| Policy, 50 held-out episodes | left_arm | right_arm | left_hand | right_hand | all (95 % interval) |
|---|---|---|---|---|---|
| Hold the current joint state | 0.0102 | 0.0092 | 0.180 | 0.175 | 0.0869 (0.0851 to 0.0887) |
| GR00T-N1-2B | 0.054 | 0.061 | 0.728 | 2.734 | 0.830 (0.802 to 0.858) |
| Same weights, statistics of the train split | 0.069 | 0.062 | 0.454 | 0.40 | 0.233 (0.228 to 0.238) |
| Post-trained, mean of 4 seeds | 0.00106 | 0.00156 | 0.0039 | 0.0086 | 0.00360, seed std 0.00004 |

1. The released model is 9.5 times worse than holding still. The hands carry most of the error.
2. The statistics of the train split alone lower the MSE to 28 % of the base value, mostly in the hands. The arms do not improve. The model stays 2.7 times worse than holding still.
3. Post-training lowers the MSE to 0.43 % of the base value and to 4.1 % of the hold policy. All 4 seeds are below both on each of the 50 episodes. The seeds give 0.00357 to 0.00366.
4. On the first 25 train episodes the post-trained models give 0.0026 to 0.0028; on the held-out episodes, 0.0036.
   The hold policy gives 0.087 on the held-out episodes and on all 100 train episodes. So the two splits are alike.
5. The loss is 1.47 to 1.53 at step 10 and 0.019 in the last 100 steps (mean). Each seed gives the same curve.

The instruction after post-training (same protocol as section 7.4, 8 noise samples):

| Seed | Empty - recorded, paired | Wrong colour - recorded, paired |
|---|---|---|
| 0 | +1.1 % (-1.6 % to +3.5 %) | +0.5 % (-0.1 % to +1.1 %) |
| 1 | +2.0 % (-0.1 % to +4.0 %) | +0.2 % (-0.5 % to +0.9 %) |
| 2 | +3.9 % (+1.5 % to +6.2 %) | +0.5 % (-0.1 % to +1.0 %) |
| 3 | +5.0 % (+2.4 % to +7.4 %) | +0.7 % (+0.3 % to +1.1 %) |

Before post-training, the empty instruction lowered the error by 48 %. After it, the empty instruction raises the error a little; the effect is clear for 2 of 4 seeds.
The swapped colour changes the mean error by less than 1 %.
All numbers of this section are open-loop numbers on recorded episodes of one simulated task. They do not tell how often the robot sorts the can in closed loop.

### 7.6 Use of the node

The GPU and CPU columns come from [`results/node_usage.json`](results/node_usage.json): nvidia-smi every 15 s, and `/proc/stat` for the CPU.
The throughput comes from `summary.json` (`openloop_work`, `posttrain.training`, `latency`) and `probe.json`.
The node has 4 x H200 NVL (140 GiB each) and 128 cores. The job took 58 minutes.

| Stage | Minutes | GPU use, mean | GPU memory, peak | CPU busy | Throughput |
|---|---|---|---|---|---|
| tests (pytest on GPU 1, inspection on GPU 2) | 0.6 | below 1 % | 2.6 GiB | 1 % | 26 tests passed |
| latency (alone on purpose, GPU 0) | 2.6 | 73 % | 31.2 GiB | 5 % | 571 chunks/s at batch 512 |
| base (44 processes on 4 GPUs) | 1.8 | 54 to 57 % | 41 to 57 GiB | 9 % | 437 chunks/s, CanSort held-out |
| probe (one batch size for each GPU) | 1.7 | 29 to 56 % | 82 to 127 GiB | 29 % | 130 to 155 samples/s |
| post-training (one seed for each GPU) | 46.4 | 86 to 89 % | 111.8 GiB (80 %) | 29 % | 208 to 214 samples/s for each GPU, 844 on the node |
| evaluation of the post-trained models (12 processes for each GPU) | 5.0 | 40 to 45 % | 61.7 GiB | 9 % | 188 to 190 chunks/s for each seed |

The probe chooses the largest batch whose peak reserved memory stays below `PROBE_MAX_PCT` % of the GPU (default 90).
Batch 224 needs 90.2 % and does not fit. The run uses batch 192 (79.4 %).
`results/probe.json` of this run records a limit of 80 %; both limits give batch 192.
In the evaluation stages, each process loads the model first. With 12 processes on one GPU, this takes up to 167 s, most of the stage.

Post-training writes TensorBoard events for each seed: loss, grad norm, learning rate, samples/s, GPU memory and the open-loop MSE.
The folder is `$TENSORBOARD_ROOT/gr00t_n1/` (the job sets `TENSORBOARD_ROOT=$IMV_DATA/tensorboard`):

```bash
tensorboard --logdir "$TENSORBOARD_ROOT/gr00t_n1"
```

## 8. Traps in the upstream code

| Trap | Effect | Code | How the lesson handles it |
|---|---|---|---|
| `--num-gpus 1` sets `CUDA_VISIBLE_DEVICES=0` | Several one-GPU runs on one node all land on GPU 0 | `scripts/gr00t_finetune.py:229-230` | [`finetune.py`](finetune.py) calls `main()` of the script and keeps the GPU of the job |
| The script sets the seed to 42 | "Several seeds" are the same run | `gr00t_finetune.py:188` | `finetune.py` replaces it and checks that the upstream value is still 42 |
| The DiT ignores the padding mask | In a batch with prompts of different length, padding tokens enter the cross-attention | `cross_attention_dit.py:283-288` | Batches hold one prompt; a test shows the effect |
| The statistics come from the checkpoint | A model scored with the statistics of other data gives a large error | `policy.py:240-258` | Section 7.5 separates statistics and weights |
| The data set writes `meta/stats.json` at first use | Four parallel runs write it at the same time | `gr00t/data/dataset.py:309-323` | `fetch.py` computes it one time for each split and stores its hash |
| The trainer saves `checkpoint-N` with the optimizer state at the last step | 18 GB for each run that no stage reads | `transformers` `Trainer` | The job deletes it after post-training |
| `--report-to` other than `wandb` becomes TensorBoard after the trainer exists | The trainer keeps the callbacks of the first value | `gr00t/experiment/runner.py:64`, `:108-112` | The job sets `none` and reads `trainer_state.json` |
| The model card names T5 as the text encoder | The code uses SmolLM2-1.7B-Instruct inside Eagle-2 | `gr00t/model/backbone/eagle2_hg_model/config.json:16` | Section 3.1 follows the code |

## 9. API/Interface

| Module | Entry point | What it does |
|---|---|---|
| [`pins.py`](pins.py) | constants, `root()` | Upstream commit, model and data revisions, split, paths under `$GR00T_N1_ROOT` |
| [`fetch.py`](fetch.py) | `python -m vla.gr00t_n1.fetch [--verify]` | Model and CanSort files at their revisions, the two split folders with their statistics, `MANIFEST.json` with hashes |
| [`common.py`](common.py) | `load_policy`, `load_dataset`, `chunked_rollout`, `batch_obs`, `group_mse`, `cluster_bootstrap_ci` | The upstream policy and data set as `eval_policy.py` builds them; the protocol of section 6 |
| [`flow_euler.py`](flow_euler.py) | `euler_sample`, `gr00t_velocity`, `check_real_head` | Our sampler and its check against the upstream head |
| [`inspect_model.py`](inspect_model.py) | `python -m vla.gr00t_n1.inspect_model --out FILE` | Weights of each module, settings, the tensors of one call, the embodiment slots |
| [`latency.py`](latency.py) | `python -m vla.gr00t_n1.latency --out FILE` | Time of each part for each K; batched throughput |
| [`openloop.py`](openloop.py) | `python -m vla.gr00t_n1.openloop --dataset D --steps K.. --modes M.. --samples N [--model DIR] [--stats D] [--shard I N]` | The evaluation of section 6; `--merge` joins shards |
| [`finetune.py`](finetune.py) | `python -m vla.gr00t_n1.finetune --seed S [--tb-name NAME] -- UPSTREAM_ARGS` | The upstream post-training script with a seed, the GPU of the job and a TensorBoard log. `--log-eval` adds the held-out MSE, `--from-state` writes the log of a run from its `trainer_state.json` |
| [`baseline.py`](baseline.py) | `python -m vla.gr00t_n1.baseline --dataset D --out FILE` | The policy that keeps the current joint state, scored with the protocol of section 6 |
| [`report.py`](report.py) | `python -m vla.gr00t_n1.report --results DIR [--run DIR]` | `summary.json`, `node_usage.json`, figures |

## 10. Verification

| Check | Command | Result |
|---|---|---|
| Tests on the CPU | `pytest -q vla/gr00t_n1/tests` (venv of section 5) | 30 passed, 2 skipped (the 2 GPU tests) |
| Tests on the GPU, in the job | stage `tests` | 26 passed, 2 skipped (both need the finished run) |
| Our sampler against the upstream head | stage `tests`, `flow_euler.check_real_head` | 15 of 15 equal, largest difference 0.0 |
| Our protocol against `calc_mse_for_single_trajectory` | `test_chunked_rollout_equals_upstream_calc_mse` | relative difference below 1e-12 at 16, 50 and 53 steps |
| Our protocol against `eval_policy.py` | stage `base` | 0.325 against 0.303 to 0.362 (section 7.1) |
| Hashes of model, data and statistics | `python -m vla.gr00t_n1.fetch --verify` | no mismatch |
| Full pipeline | `sbatch slurms/gr00t_n1.sh` | 8 stages, 58 minutes, exit code 0 |
| Summary from the raw files | `test_summary_is_recomputed_from_the_raw_results` | passed |

Each test and what it shows:

| Test | Shows |
|---|---|
| `test_euler_follows_a_straight_path_exactly` | Euler steps reach the end of a straight flow for K = 1, 2, 4, 5, 8 |
| `test_paper_sign_of_the_velocity_does_not_reach_the_action` | The sign of paper eq. 1 does not reach the action |
| `test_time_bucket_floors_the_flow_time_for_k_16`, `test_integer_time_bucket_equals_the_upstream_float_rule` | The bucket rule of section 3.3 |
| `test_our_sampler_equals_upstream_get_action` | Our sampler gives the upstream actions on a small head with random weights (K = 1 to 16) |
| `test_flow_time_distribution_of_training` | The flow-time numbers of section 3.3 on 400,000 draws |
| `test_dit_cross_attention_ignores_the_padding_mask` | The padding mask has no effect on the DiT output |
| `test_chunked_rollout_equals_upstream_calc_mse`, `test_instruction_override_reaches_the_policy` | The protocol of section 6 |
| `test_batched_rollout_gives_one_result_for_each_noise_sample`, `test_merge_joins_the_shards_of_one_evaluation` | Batching, observation cache, shards |
| `test_split_is_disjoint_and_ordered`, `test_split_folders_hold_only_their_episodes` | The CanSort split |
| `test_real_model_chunk_shapes_and_our_sampler`, `test_row_of_a_batched_call_equals_a_single_call` | The same on the real weights (GPU) |
| `test_train_statistics_equal_the_metadata_of_the_post_trained_model` | `--stats cansort_train` gives exactly the statistics that post-training stores |
| `test_summary_is_recomputed_from_the_raw_results` | `summary.json` follows from the raw result files |
| `test_hold_baseline_repeats_the_state_of_step_t` | The baseline of section 7.5 |
| `test_result_files_store_portable_paths` | Result files hold `$GR00T_N1_ROOT`, not the paths of one machine |
| `test_tensorboard_callback_logs_each_logging_step`, `test_tensorboard_log_of_a_finished_run` | The TensorBoard log of post-training |

## 11. Reproducibility

| What | Pin |
|---|---|
| Upstream code | Isaac-GR00T `755876a`; the job stops if the clone has another commit or local changes |
| Python packages | [`env/uv.lock`](env/uv.lock): 143 packages, Python 3.10, torch 2.5.1+cu124, transformers 4.45.2, flash-attn 2.7.1.post4 |
| Weights | revision `fc87958`, SHA-256 of `model.safetensors` `a7ec1577...7d56` in `MANIFEST.json` |
| Data | revision `ea7ac0b`; SHA-256 of each meta file and of the statistics of both splits |
| Noise | one seed for each episode; 8 noise samples in one call |
| Post-training | seeds 0 to 3, one for each GPU; batch from the probe stage |

The upstream `eval_policy.py` sets no seed, so its number differs between runs (section 7.1).
Rows of a batch and a single call differ by bfloat16 rounding, at most 0.012 rad (section 6.2).
[`env/pyproject.toml`](env/pyproject.toml) leaves out tensorflow and tensorrt of the upstream list: no file in `gr00t/` or `scripts/` imports them.
The headless OpenCV build of the main list replaces `opencv_python`; both give the same `cv2` module.

## 12. What is from upstream and what is ours

| Part | Source |
|---|---|
| Model, transforms, data set, policy, post-training script | Isaac-GR00T `755876a`, unchanged, cloned outside the repository |
| Evaluation rule of section 6.1 | `gr00t/utils/eval.py` |
| Post-training settings except seed, batch and steps | `scripts/gr00t_finetune.py` defaults: AdamW (0.95, 0.999), learning rate 1e-4, cosine, 5 % warm-up. Trained: vision tower, `mlp1`, projectors, DiT. LLM frozen |
| Our sampler, the protocol with noise samples, paired intervals, shards | Ours |
| CanSort split, statistics of the split, the statistics experiment | Ours |
| Hold baseline, batch probe, latency, node use, TensorBoard log, report | Ours |

## 13. Licenses

| Material | License | In git |
|---|---|---|
| Our code in `vla/gr00t_n1/` and `slurms/gr00t_n1.sh` | Apache-2.0 (this repository) | Yes |
| NVIDIA/Isaac-GR00T | Apache-2.0 | No. `install_env.sh` clones it |
| `nvidia/GR00T-N1-2B` | NVIDIA OneWay Noncommercial License, section 3.3: "non-commercially" means "for research or evaluation purposes only" | No. `fetch.py` downloads it |
| CanSort data | CC BY 4.0 (data set card) | No. `fetch.py` downloads it |
| Post-trained models of this lesson | They derive from the weights above: research or evaluation only | No. On the Hub: [`gr00t-n1-2b-cansort-finetunes`](https://huggingface.co/anatolicvs/gr00t-n1-2b-cansort-finetunes) |

Fetch the four post-trained models at the pinned commit, then check the SHA-256 of each file (35 GB):

```bash
hf download anatolicvs/gr00t-n1-2b-cansort-finetunes --revision b9c5d8017604d76d507289f61bd94b7ea61707de --local-dir gr00t_n1_cansort
```

## 14. Sources

| Source | Used for |
|---|---|
| [NVIDIA/Isaac-GR00T at `755876a`](https://github.com/NVIDIA/Isaac-GR00T/tree/755876a9afdb41ca6eb6383b36f4a0adb085c73f) | All code facts; the L40 timing in `README.md:278-286` |
| [nvidia/GR00T-N1-2B at `fc87958`](https://huggingface.co/nvidia/GR00T-N1-2B/tree/fc879581ca32f4f6d6e02cf0cc80452f6b0c3873) | Weights, `config.json`, `experiment_cfg/metadata.json`, license |
| [nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim at `ea7ac0b`](https://huggingface.co/datasets/nvidia/PhysicalAI-Robotics-GR00T-X-Embodiment-Sim/tree/ea7ac0b68f87da62f1e726771bba0fe74300802f) | CanSort episodes |
| Bjorck et al., [arXiv 2503.14734](https://arxiv.org/abs/2503.14734) v2 | Sec. 2 (size, latency), Sec. 2.1 (layer 12, eq. 1, flow time, K = 4), Sec. 2.3 (frozen language model), Table 6 (post-training settings) |
