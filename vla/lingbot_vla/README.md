# LingBot-VLA: a Two-Arm VLA Model, Opened Up

LingBot-VLA reads three camera images, one instruction and the joint state of a robot with two arms.
It writes the next 50 joint targets as one block, the action chunk.
It starts with random numbers and improves them in 10 small steps, as pi0 does.
A large vision-language model reads the images and the words one time. A small action expert does the steps.
This lesson opens one call of the released model and changes one input at a time.
Then it builds a small model with the same parts and trains it on CPU cores.
The small model runs live in a notebook.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [lingbot-vla](https://github.com/Robbyant/lingbot-vla/tree/4eb34b7693a0565c67433f8fac9c59a2e67eb60b) as the submodule `third_party/lingbot-vla`, commit `4eb34b7` (2026-06-12), Apache-2.0 |
| Paper | "A Pragmatic VLA Foundation Model", [arXiv 2601.18692](https://arxiv.org/abs/2601.18692) (v4, 2026-06-15) |
| Real model in this lesson | `robbyant/lingbot-vla-4b-posttrain-robotwin`: 4,197,425,739 weights (`results/real_model.json`) |
| Real observations | 16 frames of 16 episodes of the RoboTwin 2.0 task `click_bell`, LeRobot dataset `hxma/RoboTwin-LeRobot-v3.0` |
| One call | 264 prefix tokens (208 real), 51 suffix tokens, 10 denoising steps |
| Time of one call | 0.424 s: prefix pass 0.059 s, then 0.036 s for each step (NVIDIA L40S, bfloat16) |
| GPU memory | 8,178 MiB after loading, 9,721 MiB at the peak (`torch.cuda`) |
| Small model | [`tiny_lingbot.py`](tiny_lingbot.py): 116,546 weights, trained by [`train.py`](train.py) on CPU cores. Success on 200 new toy scenes: 40.5 % to 97.0 % over 4 seeds (section 9) |
| Live notebook | [`explore.py`](explore.py), marimo: the small model runs in NumPy while you drag the numbers |
| GPU run | [`slurms/lingbot_vla_lesson.sh`](../../slurms/lingbot_vla_lesson.sh), Slurm jobs 26173638 and 26173682 on 2026-12-08 |

The path of one call, with the measured numbers of job 26173682:

```mermaid
flowchart TD
  IMG["3 camera images, 480 x 640<br/>squashed to 224 x 224"] --> VIT["Qwen2.5-VL vision tower<br/>256 patches -> 64 tokens per image"]
  TXT["'&lt;bos&gt;' + task + newline<br/>16 real tokens in 72 slots"] --> PRE
  VIT --> PRE["prefix: 264 tokens, 208 real<br/>width 2048"]
  PRE --> VLM["VLM expert, 36 layers<br/>one pass: 0.059 s"]
  VLM --> KV["cache: keys and values<br/>of the prefix"]
  STA["state: 14 joints in 75 slots"] --> SUF["suffix: 1 state token + 50 action tokens<br/>width 768"]
  NOI["noise: 50 x 75"] --> SUF
  SUF --> ACT["action expert, 36 layers, AdaRMSNorm<br/>one step: 0.036 s"]
  KV --> ACT
  ACT --> EUL["x = x + dt v, dt = -0.1"]
  EUL -->|"10 steps"| SUF
  EUL --> OUT["chunk 50 x 75 -> 14 real joints<br/>back to robot units"]
```

### 1.2 Where LingBot-VLA sits next to pi0, pi0.5 and openpi

LingBot-VLA follows the pi0 recipe: two experts, one attention, flow matching, a prefix cache.
The [openpi lesson](../../integrations/openpi/README.md) opens pi0.5 in the same way. Read it first or next.
The table lists what changes. The openpi lines are at commit `215abfb` of `third_party/openpi`.

| Item | pi0 | pi0.5 | LingBot-VLA |
|---|---|---|---|
| Vision-language model | PaliGemma: SigLIP + Gemma 2B, width 2048, 18 layers (`gemma.py:79-86`) | The same | Qwen2.5-VL-3B: width 2048, 36 layers (`results/real_model.json`) |
| Tokens of one 224 x 224 image | 256 | 256 | 64: 2 x 2 patches merged into one token |
| Action expert | Gemma 300M: width 1024, 18 layers (`gemma.py:69-77`) | The same | Qwen2 layers: width 768, 36 layers, 128 numbers for each head |
| Robot state | One token in the suffix (`pi0.py:151-157`) | Text in the prompt, or not used (`pi0_config.py:33-41`) | One token in the suffix, its own block |
| Time input | Concatenated with each action, then an MLP (`pi0.py:171-177`) | A time MLP feeds adaRMS only (`pi0.py:162-169`) | Both: the concat MLP and AdaRMSNorm |
| Action numbers | Padded to 32 | Padded to 32 | Named joint groups in 75 slots, a joint mask in the loss |
| Flow loss | Squared error | Squared error | L1 in all released configs |
| Training time sampler | `jax.random.beta(1.5, 1)` (`pi0.py:197`) | The same | A sampler that is not Beta(1.5, 1): card 8 |
| Depth | No | No | Optional: 8 queries for each camera copy depth features of LingBot-Depth |
| Training data | Paper of pi0 | Paper of pi0.5 | About 20,000 hours, 9 two-arm robot types (paper section 3.1) |

The training-data rows of pi0 and pi0.5 are in the papers and in the openpi lesson. This lesson did not check them.

### 1.3 Quick reference

All links point to commit `4eb34b7`.

| Part | Upstream lines | Our code |
|---|---|---|
| Two experts, one attention per layer | [`modeling_lingbot_vla.py:1240-1349`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1240-L1349) | `tiny_lingbot.JointLayer` |
| AdaRMSNorm | [`modeling_lingbot_vla.py:1043-1086`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1043-L1086) | `mechanisms.ada_rms_norm` |
| Training time | [`modeling_lingbot_vla.py:1544-1547`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1544-L1547), [`utils.py:59-62`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L59-L62) | `mechanisms.training_time` |
| Prefix tokens and depth queries | [`modeling_lingbot_vla.py:1549-1614`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1549-L1614) | `TinyLingBot.embed_prefix` |
| Suffix tokens and time | [`modeling_lingbot_vla.py:1616-1664`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1616-L1664) | `TinyLingBot.embed_suffix` |
| Loss | [`modeling_lingbot_vla.py:1666-1742`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1666-L1742), joint mask at [`1425-1431`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1425-L1431) | `TinyLingBot.loss`, `mechanisms.flow_loss` |
| Sampler with the cache | [`modeling_lingbot_vla.py:1744-1828`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1744-L1828) | `TinyLingBot.sample`, `TinyNumpy.sample` |
| Depth query mask and loss | [`modeling_lingbot_vla.py:1830-1902`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1830-L1902) | `mechanisms.depth_query_mask`, `TinyLingBot.depth_predictions` |
| Block mask, time features, RoPE | [`utils.py:33-95`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L33-L95), [`utils.py:177-206`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L177-L206) | `mechanisms.make_att_2d_masks`, `sinusoidal_time`, `apply_rope` |
| Normalize, prompt | [`transform.py:31-110`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/transform.py#L31-L110), [`transform.py:237-283`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/transform.py#L237-L283) | `mechanisms.normalize`, `format_prompt` |
| Unified action space | [`vla_data/utils.py:282-348`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/utils.py#L282-L348) | `mechanisms.pack_unified`, `unpack_unified` |
| Deploy: resize, transforms, sampler | [`lingbot_vla_policy.py:50-281`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/deploy/lingbot_vla_policy.py#L50-L281) | `real_model.Opened` |

### 1.4 Source rule

Each number of our runs comes from a file in [`results/`](results/), a test or a named Slurm job log.
Numbers of the paper carry their table or section. Numbers of a config carry the file and line.

## 2. Terms

| Word | Meaning here |
|---|---|
| Prefix | Image tokens of three cameras and up to 72 text tokens |
| Suffix | One state token and 50 action tokens |
| VLM expert | The weights of Qwen2.5-VL-3B: they process the prefix |
| Action expert | 36 smaller Qwen2 layers: they process the suffix |
| Mixture of transformers | Two sets of weights, one attention over all tokens in each layer (paper section 4.1) |
| Action chunk | The next `H` targets as one output, `H = 50` |
| Denoising step | One Euler step from a noisy chunk toward the chunk |
| Cache | Keys and values of the prefix tokens in each layer |
| Model units | Numbers after normalization and padding to 75 slots |
| Robot units | Joint angles in radians, gripper from 0 to 1 |
| Joint mask | 75 flags: 1 for the real joints of this robot |
| Open-loop error | Mean absolute difference between a chunk and the recorded 50 actions of the same frame |
| `img_masks` | One flag for each camera: 0 removes the camera from the attention |
| Closed loop | The policy runs `k` actions of a chunk, then gets new images and a new state |
| `k` | Actions run per call. The policy drops the rest of the chunk |
| Seed | The number that fixes the start weights and the data order of one training run |

| Symbol | Meaning | Name in the code |
|---|---|---|
| $`A`$ | The recorded chunk, `H` x 75 | `actions` |
| $`\epsilon`$ | Noise with the shape of the chunk | `noise` |
| $`t`$ | Time of the code: 1 is noise, 0 is the chunk. The paper uses $`s = 1 - t`$ | `time` |
| $`x_t`$ | The noisy chunk at the time $`t`$ | `x_t` |
| $`v_\theta`$ | The velocity that the action expert predicts | `v_t` |
| $`o`$ | Observation: images, prompt, state | `images`, `lang_tokens`, `state` |
| $`N`$ | Number of denoising steps, 10 by default | `num_steps` |

## 3. Core Architecture

```mermaid
flowchart LR
  MECH["mechanisms.py<br/>NumPy: masks, time, flow, norms, data"] --> TINY["tiny_lingbot.py<br/>PyTorch model"]
  TOY["toy_task.py<br/>3 cameras, 2 arms, 2 bells"] --> TRAIN["train.py<br/>7 variants"]
  TINY --> TRAIN
  TRAIN --> RES["results/*.json<br/>tiny_lingbot_base.npz"]
  RES --> NP["tiny_numpy.py<br/>NumPy mirror"]
  NP --> NB["explore.py<br/>marimo notebook"]
  UP["third_party/lingbot-vla"] --> REAL["real_model.py<br/>the released model, opened"]
  REAL --> RES
  RES --> FIG["figures.py -> figures/"]
  MECH --> TEST["tests/<br/>against upstream functions"]
  UP --> TEST
```

| File | Role |
|---|---|
| [`mechanisms.py`](mechanisms.py) | The formulas of the cards in NumPy. The tests compare them with the upstream functions |
| [`toy_task.py`](toy_task.py) | Toy scenes, an expert, rendering of three cameras, closed-loop rollout |
| [`tiny_lingbot.py`](tiny_lingbot.py) | The small model in PyTorch: each part names the upstream lines it follows |
| [`tiny_numpy.py`](tiny_numpy.py) | The same inference in NumPy for the notebook |
| [`train.py`](train.py) | Trains 7 variants, evaluates them, writes `results/tiny_training.json` and `results/beta_sampler.json` |
| [`real_model.py`](real_model.py) | One call of the real model in its steps, then the experiments: `results/real_model.json` |
| [`figures.py`](figures.py) | Draws [`figures/`](figures/) from the result files |
| [`demo.py`](demo.py) | Prints one call of the small model and the main numbers of the real model |
| [`explore.py`](explore.py) | The live notebook |
| [`install_real_model.sh`](install_real_model.sh) | Builds the environment of the real model outside the repository |
| [`tests/`](tests/test_lingbot_vla_lesson.py) | One test or more for each formula card |

## 4. Prerequisites

| Need | Value |
|---|---|
| Small model, tests | The pixi environment `pora`: NumPy, PyTorch, SciPy, Matplotlib, pytest |
| Notebook | The interactive_math environment: marimo 0.26.0, wigglystuff 0.6.2, NumPy, SciPy. No PyTorch |
| Real model | A uv environment from [`install_real_model.sh`](install_real_model.sh): CPython 3.12, torch 2.8.0, transformers 4.51.3, flash-attn 2.8.3, lerobot 0.4.2 |
| GPU | One GPU with 16 GB or more, Ampere or newer (flash-attn). The runs used an L40S: 9,721 MiB at the peak |
| Disk | 16.8 GB for the checkpoint, 23 MB for the RoboTwin task, 9.6 GB for the environment |

## 5. Quickstart

```bash
# tests of the lesson (pora environment)
PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q vla/lingbot_vla
# the notebook (interactive_math environment)
marimo edit vla/lingbot_vla/explore.py
# small model: one call and the numbers of the real model
python -m vla.lingbot_vla.demo
# real model: install one time, then submit
bash vla/lingbot_vla/install_real_model.sh
tools/submit.sh --export=ALL,STAGES="model" slurms/lingbot_vla_lesson.sh
# small model: train 7 variants x 4 seeds (2 calls of 14 runs here), then draw the figures
python -m vla.lingbot_vla.train --workers 14 --seeds 2
python -m vla.lingbot_vla.train --workers 14 --seeds 2 --first-seed 2 --append
python -m vla.lingbot_vla.figures
```

## 6. Stage 1: one call, opened up

[`real_model.py`](real_model.py) loads the server class of upstream, `LingbotVLAServer`, with the RoboTwin checkpoint.
It runs each part of one call alone: prefix pass, steps with the cache, way back to robot units.
It checks each part against the upstream sampler. The first frame is episode 0, frame 0, of `click_bell`.

**Card 1: the token count.** Each camera image becomes 224 x 224 pixels.
Qwen2.5-VL cuts it into patches of 14 x 14 pixels and merges 2 x 2 patches into one token.

```math
\textcolor{#7d6cc4}{n_\text{img}} = \textcolor{#168874}{V} \cdot \frac{(224/\textcolor{#7d6cc4}{p})^2}{\textcolor{#7d6cc4}{m}^2} = 3 \cdot \frac{16^2}{4} = 192, \qquad \textcolor{#3078db}{n_\text{prefix}} = \textcolor{#7d6cc4}{n_\text{img}} + \textcolor{#7d6cc4}{L} = 264
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{n_\text{img}} &\quad \textcolor{#7d6cc4}{\textbf{image tokens}\text{: of all cameras}}
\\ \textcolor{#168874}{V} &\quad \textcolor{#168874}{\textbf{cameras}\text{: top and two wrists}}
\\ \textcolor{#7d6cc4}{p} &\quad \textcolor{#7d6cc4}{\textbf{patch size}\text{: 14 pixels}}
\\ \textcolor{#7d6cc4}{m} &\quad \textcolor{#7d6cc4}{\textbf{merge}\text{: 2 x 2 patches, one token}}
\\ \textcolor{#3078db}{n_\text{prefix}} &\quad \textcolor{#3078db}{\textbf{prefix length}\text{: images and text slots}}
\\ \textcolor{#7d6cc4}{L} &\quad \textcolor{#7d6cc4}{\textbf{text slots}\text{: 72, padded}}
\end{aligned}
```

Source: [`transform.py:133-194`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/transform.py#L133-L194).
Tests: `test_tokens_per_view_and_prefix_length`, `test_token_counts_match_the_real_model`.
The real call has the shapes `images [3, 256, 1176]` and `prefix_embeddings [1, 264, 2048]` (`results/real_model.json`).
pi0 needs 256 tokens for one image. LingBot needs 64, so three cameras cost less than one camera of pi0.

The prompt is `"<bos>" + task + "\n"` ([`transform.py:265-266`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/transform.py#L265-L266)).
The Qwen tokenizer has no `<bos>` token. It reads `<b`, `os`, `>` as three text tokens: 16 real tokens in 72 slots.
Test: `test_prompt_format_and_the_real_tokenizer`.

**Card 2: the block mask.** All tokens are in one attention. Three blocks set who reads whom:
[images, text], [state], [actions] (paper section 4.1).

```math
\textcolor{#3078db}{\text{allowed}_{ij}} = \big[\, \textcolor{#7d6cc4}{c_j} \le \textcolor{#7d6cc4}{c_i} \,\big] \cdot \textcolor{#168874}{m_i}\, \textcolor{#168874}{m_j}, \qquad \textcolor{#7d6cc4}{c_i} = \sum_{k \le i} \textcolor{#c05192}{a_k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\text{allowed}_{ij}} &\quad \textcolor{#3078db}{\textbf{mask entry}\text{: token i can read token j}}
\\ \textcolor{#7d6cc4}{c_i} &\quad \textcolor{#7d6cc4}{\textbf{block number}\text{: counts the block starts}}
\\ \textcolor{#168874}{m_i} &\quad \textcolor{#168874}{\textbf{real-token flag}\text{: 0 for padding}}
\\ \textcolor{#c05192}{a_k} &\quad \textcolor{#c05192}{\textbf{start flag}\text{: 1 at state and first action}}
\end{aligned}
```

Source: [`utils.py:65-95`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L65-L95) and the flags at [`modeling_lingbot_vla.py:1662`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1662).
Tests: `test_block_mask_equals_upstream_make_att_2d_masks`, `test_block_mask_of_the_real_call`.
In the real call our mask equals the upstream mask in all 99,225 entries. No prefix token reads an action.
The state token reads no action. Each action reads the 208 real prefix tokens.
A camera with `img_masks = 0` gets $`m = 0`$ for its 64 tokens: no token reads it.

**Card 3: the depth queries.** The depth variant adds 8 learnable queries for each camera, after the image tokens.
They read only their own camera. Images and text cannot read them. The suffix reads all of them.

```math
\textcolor{#3078db}{\text{allowed}}(\textcolor{#168874}{q_v}, j) = \big[\, j \in \textcolor{#168874}{I_v} \cup \textcolor{#168874}{Q_v} \,\big] \cdot \textcolor{#168874}{m_v}, \qquad \textcolor{#3078db}{\text{allowed}}(i, \textcolor{#168874}{q_v}) = 0 \ \text{for}\ i \in \text{prefix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\text{allowed}} &\quad \textcolor{#3078db}{\textbf{mask entry}\text{: after card 2}}
\\ \textcolor{#168874}{q_v} &\quad \textcolor{#168874}{\textbf{query}\text{: one of 8 for camera v}}
\\ \textcolor{#168874}{I_v} &\quad \textcolor{#168874}{\textbf{image tokens}\text{: the 64 of camera v}}
\\ \textcolor{#168874}{Q_v} &\quad \textcolor{#168874}{\textbf{queries}\text{: the 8 of camera v}}
\\ \textcolor{#168874}{m_v} &\quad \textcolor{#168874}{\textbf{camera flag}\text{: img\_masks of camera v}}
\end{aligned}
```

Source: [`modeling_lingbot_vla.py:1830-1849`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1830-L1849).
Tests: `test_depth_query_mask_equals_upstream`, `test_depth_query_mask_rules`.

![Attention mask of one call, without and with depth queries](figures/sequence_mask.png)

**Analogy.** An advisor and a sculptor share one table. The advisor reads the photos and the order, then leaves notes.
The sculptor reads the notes at every pass. The notes never change, because the advisor never looks at the block.

**Do.**

| Task | Where |
|---|---|
| Predict the prefix length for two cameras and 72 text slots. Check with `mechanisms.sequence_layout(views=2)` | [`mechanisms.py`](mechanisms.py) |
| Switch a camera off in section 2 of the notebook. Predict where the attention of the actions goes | [`explore.py`](explore.py) |
| Find the rows of the state token in the mask figure. Which columns are black? | [`figures/sequence_mask.png`](figures/sequence_mask.png) |

**Observe.** The prefix never reads the suffix, so its keys and values are the same in every step.
That makes the cache exact: our loop with the cache and the upstream sampler differ by 0.0 (`checks` in `results/real_model.json`).

| Part of one call (median of repeats) | Time |
|---|---|
| Image encoder, 3 images | 0.032 s |
| Prefix pass (image encoder included) | 0.059 s |
| One suffix step with the cache | 0.036 s |
| One pass of all tokens without the cache | 0.077 s |
| `sample_actions`, 5 steps | 0.241 s |
| `sample_actions`, 10 steps | 0.424 s |
| `LingbotVLAServer.infer` with transforms | 0.438 s |

![Times of one call and the 10 steps](figures/real_call.png)

One step costs 61 % of the prefix pass here. Without the image encoder, the prefix pass takes about 0.027 s (0.059 s - 0.032 s): less than one step.
A step has far fewer multiply-adds: 51 tokens of width 768 against 264 tokens of width 2048.
But it has as many layers (36), and each AdaRMSNorm adds two linear layers.
At batch 1 in eager PyTorch, the count of small GPU operations sets the time more than the multiply-adds.
In pi0.5 one step cost 2.17 ms against 18.6 ms for the prefix (openpi lesson, H200): 12 %.

**Teach back.** Why can the state token not read the actions, and why does that matter for the cache?

**Gap check.** If the answer is unclear, read card 2 again and section 6 of the [openpi lesson](../../integrations/openpi/README.md).

## 7. Stage 2: time, norms and the flow

**Card 4: positions.** All tokens get rotary positions in one count. Padded text does not count.

```math
\textcolor{#3078db}{p_i} = \sum_{k \le i} \textcolor{#168874}{m_k} - 1, \qquad \textcolor{#3078db}{\text{RoPE}}(\textcolor{#3078db}{x}, \textcolor{#3078db}{p})_{1,2} = \big(x_1 \cos \textcolor{#7d6cc4}{\omega} p - x_2 \sin \textcolor{#7d6cc4}{\omega} p,\ x_2 \cos \textcolor{#7d6cc4}{\omega} p + x_1 \sin \textcolor{#7d6cc4}{\omega} p\big)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{p_i} &\quad \textcolor{#3078db}{\textbf{position}\text{: of token i}}
\\ \textcolor{#168874}{m_k} &\quad \textcolor{#168874}{\textbf{real-token flag}\text{: 0 for padding}}
\\ \textcolor{#3078db}{\text{RoPE}} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: of each pair of numbers}}
\\ \textcolor{#3078db}{x} &\quad \textcolor{#3078db}{\textbf{query or key}\text{: one head}}
\\ \textcolor{#3078db}{p} &\quad \textcolor{#3078db}{\textbf{position}\text{: from the left part}}
\\ \textcolor{#7d6cc4}{\omega} &\quad \textcolor{#7d6cc4}{\textbf{frequency}\text{: } 10000^{-2k/d}}
\end{aligned}
```

Source: [`modeling_lingbot_vla.py:1709`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1709) and [`utils.py:177-206`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L177-L206).
Tests: `test_positions_and_rope_equal_upstream`, `test_rope_keeps_length_and_depends_on_distance_only`.
This is the plain 1D RoPE of pi0 with base 10000. LingBot drops the 3D M-RoPE of Qwen2.5-VL, although the VLM came with it.

**Card 5: the time features.** The time $`t`$ becomes sines and cosines with periods from 0.004 to 4.

```math
\textcolor{#3078db}{\phi(t)} = \big[\sin(2\pi t / \textcolor{#7d6cc4}{P_k}),\ \cos(2\pi t / \textcolor{#7d6cc4}{P_k})\big]_{k}, \qquad \textcolor{#7d6cc4}{P_k} = 0.004 \cdot 1000^{k/(\textcolor{#7d6cc4}{d}/2 - 1)}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\phi(t)} &\quad \textcolor{#3078db}{\textbf{time features}\text{: d numbers}}
\\ \textcolor{#7d6cc4}{P_k} &\quad \textcolor{#7d6cc4}{\textbf{period}\text{: from 0.004 to 4}}
\\ \textcolor{#7d6cc4}{d} &\quad \textcolor{#7d6cc4}{\textbf{width}\text{: 768 in the action expert}}
\end{aligned}
```

Source: [`utils.py:33-56`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L33-L56). Tests: `test_sinusoidal_time_equals_upstream`, `test_time_features_of_the_real_call`.
LingBot uses $`\phi(t)`$ two times. It concatenates $`\phi(t)`$ with each action token and mixes them with an MLP, as pi0 does.
It also feeds $`\phi(t)`$ to every norm of the action expert, as pi0.5 does with its time MLP (card 9).

**Card 9: AdaRMSNorm.** Each norm of the action expert gets a scale and a shift from the time.

```math
\textcolor{#3078db}{y} = \big(1 + \textcolor{#c05192}{\gamma}(\textcolor{#3078db}{\phi(t)})\big) \odot \textcolor{#c05192}{w} \odot \frac{\textcolor{#3078db}{h}}{\text{rms}(\textcolor{#3078db}{h})} + \textcolor{#c05192}{\beta}(\textcolor{#3078db}{\phi(t)})
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{y} &\quad \textcolor{#3078db}{\textbf{output}\text{: of the norm}}
\\ \textcolor{#c05192}{\gamma} &\quad \textcolor{#c05192}{\textbf{scale layer}\text{: linear, starts at zero}}
\\ \textcolor{#3078db}{\phi(t)} &\quad \textcolor{#3078db}{\textbf{time features}\text{: card 5}}
\\ \textcolor{#c05192}{w} &\quad \textcolor{#c05192}{\textbf{norm weight}\text{: as in RMSNorm}}
\\ \textcolor{#3078db}{h} &\quad \textcolor{#3078db}{\textbf{hidden state}\text{: of one token}}
\\ \textcolor{#c05192}{\beta} &\quad \textcolor{#c05192}{\textbf{shift layer}\text{: linear, starts at zero}}
\end{aligned}
```

Source: [`modeling_lingbot_vla.py:1043-1086`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1043-L1086).
Tests: `test_ada_rms_norm_starts_as_rms_norm_and_equals_torch_module`, `test_ada_rms_norm_equals_upstream_module`, `test_action_expert_size_matches_the_checkpoint`.
With zero layers the norm is a plain RMSNorm, so training starts from the pi0 form.
In the checkpoint the scale layers are far from zero.
The mean of $`\lvert\gamma\rvert`$ over all layers is 4.04 at $`t = 1`$ and 5.03 at $`t = 0`$.
The two layers cost 85,045,248 of the 440,857,344 weights of the action expert (`results/real_model.json`).

**Card 6: the path and the step.** The code mixes noise and chunk on a straight line, then walks back in Euler steps.

```math
\textcolor{#3078db}{x_t} = t\,\textcolor{#bd601c}{\epsilon} + (1 - t)\,\textcolor{#168874}{A}, \qquad \textcolor{#168874}{u} = \textcolor{#bd601c}{\epsilon} - \textcolor{#168874}{A}, \qquad \textcolor{#3078db}{x} \leftarrow \textcolor{#3078db}{x} + \textcolor{#c05192}{\Delta t}\, \textcolor{#3078db}{v_\theta}(\textcolor{#3078db}{x}, t, \textcolor{#168874}{o}), \quad \textcolor{#c05192}{\Delta t} = -1/\textcolor{#7d6cc4}{N}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x_t} &\quad \textcolor{#3078db}{\textbf{noisy chunk}\text{: noise at time 1}}
\\ \textcolor{#bd601c}{\epsilon} &\quad \textcolor{#bd601c}{\textbf{noise}\text{: standard normal}}
\\ \textcolor{#168874}{A} &\quad \textcolor{#168874}{\textbf{chunk}\text{: the recorded actions}}
\\ \textcolor{#168874}{u} &\quad \textcolor{#168874}{\textbf{target velocity}\text{: from chunk to noise}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{step}\text{: negative, toward time 0}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{steps}\text{: 10 by default}}
\end{aligned}
```

Source: [`modeling_lingbot_vla.py:1691-1692`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1691-L1692) and [`1779-1793`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1779-L1793).
Tests: `test_noisy_chunk_and_target`, `test_euler_with_the_ideal_velocity_of_one_demo_is_exact`, `test_paper_time_and_code_time`.
The paper writes the same path with $`s = 1 - t`$: $`A_{t,s} = sA + (1-s)\epsilon`$ and the target $`A - \epsilon`$ (eq. 3 and 4).
Paper eq. 3 gives $`\mathcal{N}(sA, (1 - s)I)`$. The variance of $`(1-s)\epsilon`$ is $`(1-s)^2`$: a typo. Test: `test_paper_eq3_variance_is_squared`.

The real sampler keeps the time and $`\Delta t`$ in bfloat16 ([`modeling_lingbot_vla.py:1779-1781`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1779-L1781)).
So the times drift: 1.0, 0.8984, 0.7969, ..., 0.0952 in job 26173682. The step count stays 10 for every tested $`N`$.
The float schedule 1.0, 0.9, ... changes the chunk by at most 0.023 in model units. Test: `test_bfloat16_time_schedule_of_the_sampler`.

**Card 7: the loss.** The released configs use the L1 error. The paper writes the squared error.
Only the real joints count.

```math
\textcolor{#bd601c}{L} = \frac{1}{|\textcolor{#168874}{J}|\,\textcolor{#7d6cc4}{H}} \sum_{h=1}^{\textcolor{#7d6cc4}{H}} \sum_{j \in \textcolor{#168874}{J}} \big|\, \textcolor{#3078db}{v_{\theta,hj}} - \textcolor{#168874}{u_{hj}} \,\big|
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{L} &\quad \textcolor{#bd601c}{\textbf{loss}\text{: L1, type L1\_fm}}
\\ \textcolor{#168874}{J} &\quad \textcolor{#168874}{\textbf{real joints}\text{: the joint mask}}
\\ \textcolor{#7d6cc4}{H} &\quad \textcolor{#7d6cc4}{\textbf{chunk length}\text{: 50}}
\\ \textcolor{#3078db}{v_{\theta,hj}} &\quad \textcolor{#3078db}{\textbf{predicted velocity}\text{: step h, joint j}}
\\ \textcolor{#168874}{u_{hj}} &\quad \textcolor{#168874}{\textbf{target velocity}\text{: card 6}}
\end{aligned}
```

Source: [`modeling_lingbot_vla.py:1425-1431`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1425-L1431), [`1738-1740`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1738-L1740), `loss_type: L1_fm` in `configs/vla/robotwin_load20000h.yaml:22`.
Tests: `test_flow_loss_l1_and_l2_with_joint_mask`, `test_ideal_velocity_is_the_minimiser_of_the_squared_loss`.
The squared loss learns the mean velocity over the demonstrations. The L1 loss learns a median. Section 9 compares both.

**Card 8: the training time.** The code draws the time from this rule (paper eq. 4 says uniform):

```math
\textcolor{#3078db}{t} = 0.999 \cdot \frac{\textcolor{#bd601c}{U}^{1/\textcolor{#7d6cc4}{\alpha}}}{\textcolor{#bd601c}{U}^{1/\textcolor{#7d6cc4}{\alpha}} + \textcolor{#bd601c}{V}^{1/\textcolor{#7d6cc4}{\beta}}} + 0.001, \qquad \textcolor{#7d6cc4}{\alpha} = 1.5,\ \textcolor{#7d6cc4}{\beta} = 1
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{training time}\text{: of one sample}}
\\ \textcolor{#bd601c}{U} &\quad \textcolor{#bd601c}{\textbf{uniform number}\text{: in 0 to 1}}
\\ \textcolor{#7d6cc4}{\alpha} &\quad \textcolor{#7d6cc4}{\textbf{first shape}\text{: 1.5}}
\\ \textcolor{#bd601c}{V} &\quad \textcolor{#bd601c}{\textbf{uniform number}\text{: independent of U}}
\\ \textcolor{#7d6cc4}{\beta} &\quad \textcolor{#7d6cc4}{\textbf{second shape}\text{: 1}}
\end{aligned}
```

Source: [`utils.py:59-62`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/utils.py#L59-L62), called at [`modeling_lingbot_vla.py:1545`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1545).
This is Joehnk's method without its rejection step. Joehnk keeps a draw only when $`U^{1/\alpha} + V^{1/\beta} \le 1`$.
Without the rejection the draws are not Beta(1.5, 1). openpi and LeRobot draw a real Beta sample.

| Sampler, 2,000,000 draws before the scaling | Mean | Variance | Share above 0.9 | Share below 0.1 | KS distance to Beta(1.5, 1) |
|---|---|---|---|---|---|
| Beta(1.5, 1), exact | 0.600 | 0.0686 | 0.146 | 0.032 | 0 |
| Upstream `sample_beta` | 0.558 | 0.0444 | 0.067 | 0.015 | 0.157 |
| Joehnk with the rejection step (`mechanisms.sample_beta_joehnk`) | 0.600 | 0.0686 | 0.146 | 0.032 | 0.0004 |

The rejection step keeps 40.0 % of the draws (`results/beta_sampler.json`).

![The upstream time sampler against Beta(1.5, 1)](figures/beta_sampler.png)

Tests: `test_time_sampler_equals_upstream_sample_beta`, `test_upstream_time_sampler_is_not_beta`, `test_beta_results_file`.
The upstream sampler gives fewer times near 1, where the chunk is almost pure noise. Section 9 trains with both.

**Analogy.** The sculptor works with a clock. LingBot shows the clock on each tool and in the light of the room.
The pi0 sculptor sees the clock only on the tools. The pi0.5 sculptor sees only the light.

**Do.**

| Task | Where |
|---|---|
| Set $`N = 1`$ in section 1 of the notebook. Predict if one jump lands near the demonstration | [`explore.py`](explore.py) |
| Compute the bfloat16 times for $`N = 3`$ and check them in the test | `test_bfloat16_time_schedule_of_the_sampler` |
| Draw 100,000 times with `mechanisms.training_time` with and without `exact_beta`; compare the means | [`mechanisms.py`](mechanisms.py) |

**Observe.** One jump from the noise at time 1 lands 0.019 from the final chunk (model units, real joints).
The velocity stays almost constant over the 10 steps (root mean square 0.53 to 0.62): the path is nearly straight.

**Teach back.** Why does a straight path let one Euler step land close to the end?

**Gap check.** If the answer is unclear, read stages 1 to 3 of [`fundamentals/flow_matching`](../../fundamentals/flow_matching/README.md).

## 8. Stage 3: experiments with the real model

[`real_model.py`](real_model.py) changes one input at a time on 16 frames of 16 episodes (frames 0, 10, 20 or 30).
It keeps the noise fixed in each comparison. The error is the mean absolute difference to the recorded 50 actions.

| Change | Open-loop error |
|---|---|
| None: own prompt, three cameras, 10 steps, noise seed 0 | 0.00776 |
| Hold the current state for 50 steps, no model | 0.20957 |
| Mean over 8 noise seeds | 0.00687; standard deviation over seeds 0.0046 |
| Best of 8 noise seeds for each frame | 0.00501 |
| Denoising steps 1, 2, 3, 5, 10, 20 (mean of 4 seeds) | 0.00629, 0.00557, 0.00662, 0.00641, 0.00706, 0.01086 |
| Empty prompt | 0.04051 |
| Prompt of another task: "Open the microwave door." | 0.01819 |
| Prompt of another task: "Stack the three blocks on top of each other." | 0.04933 |
| Top camera only (`img_masks`) | 0.48984 |
| Wrist cameras only | 0.08783 |
| No left wrist camera | 0.33137 |
| State: left waist + 0.1 rad | 0.00990; the first action of that joint moves 0.031 rad, the last 0.021 rad |
| State: right waist + 0.1 rad | 0.01046; the first action moves 0.058 rad, the last 0.027 rad |

![The real model: steps, cameras, prompt](figures/real_experiments.png)

What the numbers show:

1. Two steps gave the smallest error. Twenty steps gave the largest. More steps add bfloat16 error, and the path is nearly straight.
2. The prompt matters little on this task: all frames show one bell. A wrong prompt still gives a 4 to 12 times smaller error than holding still.
3. A camera off is far outside the training data. The top camera alone is worse than holding still.
4. The model follows the images more than the state. A state 0.1 rad off moves the first action by 0.031 to 0.058 rad.
5. The error is largest in the middle of the chunk: 0.01175 at step 18 of 50 (`mae_by_chunk_index`).
   It is smallest near the start: 0.00391 at step 2.

These frames come from the RoboTwin demonstrations. The checkpoint trained on all RoboTwin tasks with augmentation.
So the model probably saw these frames. The errors measure recall, not success on new scenes.

**Analogy.** A pianist plays a known piece. You hide the sheet music, and the pianist still plays it.
You cover the keyboard, and the pianist stops.

**Do.**

| Task | Where |
|---|---|
| Predict the error with only the right wrist camera, then add it to `stage_experiments` | [`real_model.py`](real_model.py) |
| Look at the steps panel. Which $`N`$ would you deploy? | [`figures/real_experiments.png`](figures/real_experiments.png) |
| Change the experiment in section 4 of the notebook | [`explore.py`](explore.py) |

**Observe.** The camera experiment changes the error by a factor of up to 63. The prompt changes it by up to 6.

**Teach back.** Why is "top camera only" worse than "hold the state"?

**Gap check.** If the answer is unclear, read card 2 about $`m_j`$ and the paper, section 4.1, on the three cameras.

## 9. Stage 4: a small model with the same parts

The real model is too large to train here. [`tiny_lingbot.py`](tiny_lingbot.py) keeps each part and shrinks the sizes.
[`toy_task.py`](toy_task.py) gives it a task with the same kinds of input.

**The toy task.** A table holds a red bell and a blue bell on pedestals of height $`h`$ from 0 to 1.
Each of two arms has a hand (x, y, z) and a gripper. The sentence names one arm and one bell.
The expert moves the named hand toward the bell top by 0.08 table units in each step.
Near the top it closes the gripper. The other hand holds still, as in the `click_bell` demonstrations.
A success needs the named hand within 0.07 of the bell top and a closed gripper.
The top camera shows a higher bell as a larger disk. So the height is only in the size of the disk.

![The toy task: three camera views at the start and the demonstration](figures/toy_task.png)

| Item | Toy | LingBot-VLA on RoboTwin |
|---|---|---|
| Cameras | Top and two wrists, 12 x 12 pixels, 3 channels | Top and two wrists, 224 x 224 pixels |
| Image tokens for each camera | 9: patches of 2 x 2 pixels, then 2 x 2 patches merged | 64 |
| Words | Up to 8 words from a list of 13, 3 sentence forms | Up to 72 Qwen tokens |
| State | 2 hands and 2 grippers: 8 numbers in 10 slots | 14 numbers in 75 slots |
| Chunk | $`H = 12`$ | $`H = 50`$ |
| Episode | 24 steps | 75 to 80 frames in the 16 test episodes (`frames` in `results/real_model.json`) |

| Part | Small model | LingBot-VLA |
|---|---|---|
| Weights | 116,546 (129,859 with depth queries) | 4,197,425,739 |
| VLM expert | Width 48, 3 layers, MLP 96 | Width 2048, 36 layers, MLP 11008 |
| Action expert | Width 32, 3 layers, MLP 64 | Width 768, 36 layers, MLP 2752 |
| Attention | 4 query heads, 2 key-value heads, 8 numbers each, one attention for both experts | 16 query heads, 2 key-value heads, 128 numbers each |
| Time input | Concat MLP and AdaRMSNorm | The same |
| Loss, time sampler | L1, upstream sampler | The same |
| Depth (variant) | 4 queries for each camera; teacher: the 6 x 6 height map of the camera | 8 queries for each camera; teacher: LingBot-Depth tokens |

**Training.** 16,000 steps of 64 samples, AdamW, learning rate 1e-3 after 100 warmup steps.
The rate stays constant, as in the RoboTwin config. The data are 400 demonstrations of 24 steps.
Half of the training states get Gaussian noise (standard deviation 0.06) on the named hand.
The target is then the expert chunk from the moved state, as in DART.
Without this noise a policy never sees a state off the demonstration path.
[`train.py`](train.py) trains 7 variants with 4 seeds each: two calls of 14 processes, one CPU thread each.
The calls took 68 and 69 minutes (`calls` in `results/tiny_training.json`).

**Evaluation.** 200 new scenes. The policy runs $`k`$ actions of each chunk.
Then it gets new images and a new state and makes a new chunk.
The tables give the mean of the 4 seeds and, in brackets, the range over the seeds.

**Results.** A success needs the named hand within 0.07 of the bell top and a closed gripper after 24 steps.
The open-loop error compares one chunk with the expert chunk at a random frame, in robot units.

| Variant | One change against `base` | Success, $`k = 4`$ | Open-loop error, 10 steps | Height error at the chunk end | Flow loss, last 100 steps |
|---|---|---|---|---|---|
| `base` | None | 77.5 % (40.5 to 97.0) | 0.0163 | 0.049 | 0.0531 |
| `l2` | Squared flow loss (paper eq. 4) | 69.1 % (46.0 to 87.0) | 0.0186 | 0.049 | 0.0143 |
| `no_ada` | Plain RMSNorm: time only through the concat MLP | 85.5 % (54.5 to 98.0) | 0.0145 | 0.039 | 0.0528 |
| `exact_beta` | Exact Beta(1.5, 1) time sampler | 89.5 % (79.0 to 96.5) | 0.0142 | 0.041 | 0.0563 |
| `depth` | 4 depth queries for each camera, depth loss weight 0.1 | 87.6 % (79.5 to 96.5) | 0.0136 | 0.041 | 0.0498 |
| `few` | 60 demonstrations in place of 400 | 2.2 % (1.0 to 3.5) | 0.0821 | 0.233 | 0.0404 |
| `few_depth` | 60 demonstrations, with the depth queries | 2.3 % (1.5 to 3.5) | 0.0801 | 0.238 | 0.0407 |

![The small model: variants, chunk length, steps](figures/tiny_results.png)

The `base` model with the chunk length and two changes during the episode:

| Actions run per call $`k`$ | 1 | 2 | 4 | 8 | 12 |
|---|---|---|---|---|---|
| Calls in one episode | 24 | 12 | 6 | 3 | 2 |
| Success | 69.5 % (41.5 to 95.0) | 77.8 % (44.0 to 96.5) | 77.5 % (40.5 to 97.0) | 66.0 % (24.5 to 90.0) | 55.6 % (20.0 to 83.0) |
| Success, bell pushed 0.12 at step 8 | not run | 74.2 % (39.5 to 95.5) | 73.4 % (34.0 to 96.0) | not run | 46.9 % (14.0 to 71.0) |
| Success, prompt names the other bell from step 6 | not run | 77.8 % (38.0 to 96.0) | 64.4 % (29.0 to 91.5) | not run | 4.2 % (1.0 to 10.5) |

| Denoising steps $`N`$, `base` | 1 | 2 | 5 | 10 |
|---|---|---|---|---|
| Success, $`k = 4`$ | 72.5 % (36.5 to 92.5) | 77.2 % (40.5 to 97.0) | 77.5 % (39.5 to 97.5) | 77.5 % (40.5 to 97.0) |

| Denoising steps $`N`$, `base` | 1 | 2 | 3 | 5 | 10 | 20 |
|---|---|---|---|---|---|---|
| Open-loop error | 0.0201 | 0.0150 | 0.0152 | 0.0153 | 0.0163 | 0.0173 |

| Input change, `base`, $`k = 4`$ | Success | Mean end error |
|---|---|---|
| All cameras, own prompt | 77.5 % (40.5 to 97.0) | 0.088 |
| Top camera only | 0.0 % (0.0 to 0.0) | 0.394 |
| Wrist cameras only | 18.8 % (6.0 to 28.0) | 0.273 |
| No camera | 0.0 % (0.0 to 0.0) | 0.515 |
| Empty prompt | 17.6 % (8.0 to 27.0) | 0.539 |

| 10 steps of the small model, one CPU thread | Batch 1 | Batch 64 |
|---|---|---|
| With the prefix cache | 67 ms | 253 ms |
| Without the cache | 90 ms | 572 ms |

What the numbers show:

1. The seed matters more than most single changes. The four `base` seeds reach 40.5 % to 97.0 % at $`k = 4`$.
   This spread is no trial noise. The 95 % Wilson intervals of the best and the worst seed are 93.6 to 98.6 %
   and 33.9 to 47.4 % (`test_tiny_seed_spread_is_not_trial_noise`).
   So four seeds cannot rank `base`, `l2`, `no_ada`, `exact_beta` and `depth`: their ranges overlap.
2. The count of demonstrations is the clear effect. 60 demonstrations give 1.0 to 3.5 % success.
   Their flow loss is the lowest of the L1 variants (0.0404 against 0.0531): the model learns 60 scenes by heart.
   The depth loss does not help them (2.3 %).
3. The depth queries raised the worst seed: 79.5 % against 40.5 % for `base`. The best seed stays near 97 %.
   With 2 steps each depth seed reached 90 % or more.
4. The chunk length trades calls against reaction. Success falls from 77.8 % at $`k = 2`$ to 55.6 % at $`k = 12`$.
   A push of the bell costs little at $`k = 2`$ (74.2 %) and much at $`k = 12`$ (46.9 %).
5. A new instruction needs a new call before the hand reaches the wrong bell. At $`k = 2`$ the success stays 77.8 %.
   At $`k = 12`$ it falls to 4.2 %. The second call comes at step 12.
   By then the hand can be at the wrong bell with a closed gripper. No demonstration shows such a state.
6. The images carry the goal. The top camera alone gives 0 %, the wrist cameras alone 18.8 %, no camera 0 %.
   The empty prompt gives 17.6 %. As in the real model, a camera off is outside the training data.
7. One step loses a little: 72.5 % against 77.5 % for 10 steps. The open-loop error is smallest at $`N = 2`$ (0.0150).
   It grows to 0.0173 at $`N = 20`$. The real model in stage 3 showed the same direction.
8. The cache saves time also here. On one CPU thread, 10 steps for 64 scenes take 253 ms with the cache and 572 ms without.

**Analogy.** A learner driver practises on 400 streets and learns the rule. With 60 streets the driver learns
the streets by heart. On a new street the driver does not know the way, although the practice went better.

**Do.**

| Task | Where |
|---|---|
| Drag $`k`$ from 1 to 12 with a push of 0.12. Predict the success first | Section 3 of [`explore.py`](explore.py) |
| Switch the top camera off and look at the attention bars | Section 2 of [`explore.py`](explore.py) |
| Train `base` and `few` for 4,000 steps: `python -m vla.lingbot_vla.train --variants base,few --seeds 1 --steps 4000 --out /tmp/lingbot_tiny` | [`train.py`](train.py) |

**Observe.** The notebook runs `base` with seed 0. On the 200 test scenes it reached 93.5 % at $`k = 4`$.
It reads the height only from the disk size: its height error at the chunk end is 0.034 (`z_last_step_mae`).

**Teach back.** Why does `few` reach the lowest flow loss and still fail on new scenes?
Why does a long chunk fail when the instruction changes during the episode?

**Gap check.** If the answers are unclear, read stage 3 of the [openpi lesson](../../integrations/openpi/README.md).
For the seed spread, read lesson A of [`vla/README.md`](../README.md) on error bars of success rates.

## 10. Stage 5: the data path

**Card 10: normalization and the unified action space.** Each robot has named joint groups.
Each group goes into its own slot. Zeros fill each slot and the end up to 75 numbers. A joint mask marks the real numbers.
RoboTwin uses the `bounds_99` normalization.

```math
\textcolor{#3078db}{\tilde a} = 2\,\frac{\textcolor{#168874}{a} - \textcolor{#7d6cc4}{q_{01}}}{\textcolor{#7d6cc4}{q_{99}} - \textcolor{#7d6cc4}{q_{01}} + 10^{-6}} - 1, \qquad \textcolor{#3078db}{s} = \big[\textcolor{#3078db}{\tilde a}_\text{arm}, 0, \dots \,|\, \textcolor{#3078db}{\tilde a}_\text{gripper}, 0, \dots \,|\, 0, \dots\big] \in \mathbb{R}^{\textcolor{#7d6cc4}{75}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\tilde a} &\quad \textcolor{#3078db}{\textbf{normalized value}\text{: q01 to q99 becomes -1 to 1}}
\\ \textcolor{#168874}{a} &\quad \textcolor{#168874}{\textbf{joint value}\text{: radians or gripper}}
\\ \textcolor{#7d6cc4}{q_{01}} &\quad \textcolor{#7d6cc4}{\textbf{1 \% quantile}\text{: from the norm file}}
\\ \textcolor{#7d6cc4}{q_{99}} &\quad \textcolor{#7d6cc4}{\textbf{99 \% quantile}\text{: from the norm file}}
\\ \textcolor{#3078db}{s} &\quad \textcolor{#3078db}{\textbf{model vector}\text{: slots, then padding}}
\\ \textcolor{#7d6cc4}{75} &\quad \textcolor{#7d6cc4}{\textbf{max dim}\text{: max\_action\_dim}}
\end{aligned}
```

Source: [`transform.py:31-110`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/transform.py#L31-L110) and [`vla_data/utils.py:306-348`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/data/vla_data/utils.py#L306-L348).
Tests: `test_normalization_equals_upstream_normalizer`, `test_unified_action_space_equals_upstream_pad_and_concat`.
The RoboTwin robot config maps 14 numbers into `arm.position` (12) and `effector.position` (2).
So the real call has 14 real numbers of 75. pi0 pads every robot to 32 numbers.
LingBot keeps a fixed slot for each named group. The same slot means the same joint type on every robot.

**Card 11: the depth loss.** The depth variant adds a second loss.
A cross-attention head reads the image tokens and the queries of one camera. It must predict the LingBot-Depth tokens.

```math
\textcolor{#bd601c}{L_\text{total}} = \textcolor{#bd601c}{L} + \textcolor{#c05192}{\lambda} \cdot \text{smoothL1}\big(\textcolor{#3078db}{\text{Proj}}(\textcolor{#3078db}{Q}), \textcolor{#168874}{D}\big), \qquad \textcolor{#c05192}{\lambda} = 0.004
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{L_\text{total}} &\quad \textcolor{#bd601c}{\textbf{total loss}\text{: flow plus depth}}
\\ \textcolor{#bd601c}{L} &\quad \textcolor{#bd601c}{\textbf{flow loss}\text{: card 7}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{depth weight}\text{: from the config}}
\\ \textcolor{#3078db}{\text{Proj}} &\quad \textcolor{#3078db}{\textbf{head}\text{: cross-attention, 1024 out}}
\\ \textcolor{#3078db}{Q} &\quad \textcolor{#3078db}{\textbf{queries}\text{: VLM outputs, card 3}}
\\ \textcolor{#168874}{D} &\quad \textcolor{#168874}{\textbf{depth tokens}\text{: of LingBot-Depth}}
\end{aligned}
```

Source: [`modeling_lingbot_vla.py:1851-1902`](https://github.com/Robbyant/lingbot-vla/blob/4eb34b7693a0565c67433f8fac9c59a2e67eb60b/lingbotvla/models/vla/pi0/modeling_lingbot_vla.py#L1851-L1902), weight in `configs/vla/real_load20000h_depth.yaml:53`.
Test: `test_smooth_l1_and_query_tokens`. The paper writes plain L1 (eq. 5). The code uses smooth L1.
The teacher runs only during training. At inference the queries stay in the prefix; nothing reads depth.

**Analogy.** A student copies the notes of a tutor who can see depth. At the exam the tutor is gone, but the notes stay.

**Do.**

| Task | Where |
|---|---|
| Pack 7 arm joints of one arm with `mechanisms.pack_unified` into `{'arm.position': 14, 'effector.position': 2}` | [`mechanisms.py`](mechanisms.py) |
| Compare `depth` and `few_depth` with `base` and `few` in section 9 | `results/tiny_training.json` |

**Observe.** The joint mask of the real call has 14 real numbers. The other 61 numbers of each action carry no loss.

**Teach back.** Why does the loss skip the padded numbers, and what does the model write there?

**Gap check.** If the answer is unclear, read `test_unified_action_space_equals_upstream_pad_and_concat`.

## 11. Verification

| Check | Command | Result |
|---|---|---|
| Tests, pixi environment `pora` | `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q vla/lingbot_vla` | 36 passed, 2 skipped (no `transformers` there) |
| Tests against upstream, LingBot environment | `$IMV_DATA/lingbot_vla/venv/bin/python -m pytest -q vla/lingbot_vla -k upstream` | 8 passed, 1 skipped (no SciPy there), 29 deselected |
| Our mask against the upstream mask, real call | `results/real_model.json`, `one_call.mask` | Equal in all 99,225 entries |
| Our 10 steps against `sample_actions` | `results/real_model.json`, `one_call.checks` | Largest difference 0.0 |
| Time features and AdaRMSNorm against upstream, checkpoint weights | `results/real_model.json`, `one_call.checks` | Largest differences 5e-05 and 0.0 |
| Cache of the small model | `test_tiny_model_cache_equals_joint_pass` | Largest difference below 1e-5 |
| NumPy mirror against PyTorch | `test_tiny_numpy_mirror_equals_torch` | Largest difference below 2e-4 |
| Notebook | `marimo check vla/lingbot_vla/explore.py`, then `python vla/lingbot_vla/explore.py` | No findings; the script run ends with exit code 0. Its 5 test functions pass with pytest |
| Formula cards | `python3 tools/formula_check.py check vla/lingbot_vla/README.md` | 0 errors, 0 warnings |
| Sentence rules | `ste_lint.py vla/lingbot_vla/README.md` | 0 long, 0 passive, 0 filler |
| Public files | `tools/public_export.py check vla/lingbot_vla slurms/lingbot_vla_lesson.sh` | 0 findings in 24 files |

The tests have three groups.

| Group | Needs | Without it |
|---|---|---|
| Formulas, toy task, small model, stored results | NumPy, PyTorch, SciPy | Runs in each environment |
| Our functions against the upstream functions | The submodule and `transformers` | Skips with the reason |
| Stored results | `results/*.json` | Skips with the reason |

### What did not run, and what the tests do not cover

| Topic | State |
|---|---|
| Task success of the real model | Not run. RoboTwin 2.0 needs the SAPIEN simulator; the numbers of stage 3 are open-loop errors |
| Frames outside the training data | Not run. The 16 frames come from RoboTwin demonstrations, probably seen in training |
| The depth checkpoints | Not run. They need LingBot-Depth and MoGe-2 at training time only; inference has the same path |
| Training or fine-tuning of the real model | Not run. The configs use 8 GPUs |
| `use_compile=True` | Not run. All times are eager PyTorch with flash-attn in the vision tower |
| A GPU other than the NVIDIA L40S | Not run. The times change with the GPU |
| The small model with pretrained parts | It has none. It shows the structure, not the knowledge |
| More seeds of the small model | Not run. Four seeds cannot rank five of the seven variants (section 9) |
| Stage `tiny` of the Slurm script | Not run under Slurm. The same command ran on 14 cores outside Slurm (`calls` in `results/tiny_training.json`) |
| Trial runs while we built the toy task | Not kept. Shorter runs (2,000 to 8,000 steps) read the images less well; no file holds them |

## 12. What is from upstream and what is ours

| Thing | Origin |
|---|---|
| `LingbotVLAServer`, the model classes, the transforms, the configs | Upstream, called from the submodule, unchanged |
| The weights and the RoboTwin frames | Downloads from Hugging Face by [`install_real_model.sh`](install_real_model.sh). Not in this repository |
| The split of one call, the checks, the experiments | Ours, in [`real_model.py`](real_model.py). Each part calls upstream methods |
| [`mechanisms.py`](mechanisms.py), the small model, the toy task, the notebook, the tests | Ours. Written from the paper and the upstream lines of section 1.3. We copied no upstream code |
| The analogies | Ours |

The upstream code has the Apache-2.0 license. It permits a copy with attribution.
This lesson copies no upstream code. The tests load the upstream functions from the submodule and compare.

## 13. Licenses

| Part | License | Note |
|---|---|---|
| Upstream code, `third_party/lingbot-vla` | Apache-2.0 (`LICENSE` of the repository) | `LEGAL.md` adds: the Chinese comments govern when comments conflict |
| Weights `robbyant/lingbot-vla-4b*` | The model card text says Apache-2.0; the card metadata has no license field | The weights continue Qwen2.5-VL-3B-Instruct. Its Qwen Research License can bind derived weights |
| `Qwen/Qwen2.5-VL-3B-Instruct` (config and tokenizer only) | Qwen Research License | No gate. We downloaded no weights of it; the LingBot checkpoint holds its own |
| `hxma/RoboTwin-LeRobot-v3.0`, task `click_bell` | apache-2.0 tag on the dataset card | A third-party conversion of RoboTwin 2.0 (MIT) |
| This lesson | Apache-2.0, as the repository | No upstream code inside |

No repository of this lesson has a gate. This lesson accepted no license on behalf of anybody.
Before any use beyond research, the owner must decide on the weights.

## 14. Sources

| Source | Used for |
|---|---|
| Wu et al., "A Pragmatic VLA Foundation Model", [arXiv 2601.18692](https://arxiv.org/abs/2601.18692) (v4) | Architecture (section 4.1), eqs. 1 to 5, data (section 3), efficiency (section 4.2), Tables 1 and 2 |
| The lingbot-vla code at commit [`4eb34b7`](https://github.com/Robbyant/lingbot-vla/tree/4eb34b7693a0565c67433f8fac9c59a2e67eb60b) | Each line reference of this README |
| Black et al., "pi0: A Vision-Language-Action Flow Model for General Robot Control", [arXiv 2410.24164](https://arxiv.org/abs/2410.24164) | The two experts, the block mask, the flow steps |
| Physical Intelligence, "pi0.5: a Vision-Language-Action Model with Open-World Generalization", [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) | The time through adaptive norms |
| Bai et al., "Qwen2.5-VL Technical Report", [arXiv 2502.13923](https://arxiv.org/abs/2502.13923) | The vision tower and the 2 x 2 merge |
| Joehnk, "Erzeugung von betaverteilten und gammaverteilten Zufallszahlen", Metrika 8 (1964) | The Beta sampler with the rejection step (card 8) |
| Laskey et al., "DART: Noise Injection for Robust Imitation Learning", [arXiv 1703.09327](https://arxiv.org/abs/1703.09327) | The state noise of the toy demonstrations |
| The openpi code at commit `215abfb` (submodule `third_party/openpi`) | The pi0 and pi0.5 rows of section 1.2 |
| The digest `lingbot-vla.md` in the private digests folder | Paper and code side by side, the gaps, the licenses of each checkpoint |
