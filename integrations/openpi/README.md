# openpi: the Model Behind pi0 and pi0.5, Opened Up

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anatolicvs/intelligentmachinevision/blob/main/integrations/openpi/colab/openpi_three_models.ipynb)

A robot policy of the pi0 family reads camera images, one sentence and the robot state.
It writes the next actions as one block, the action chunk.
It does not write the chunk in one pass. It starts with random numbers and improves them in 10 small steps.
This lesson opens one such call of the real model and shows each step with numbers.
Then it builds a small model with the same structure that trains on one CPU core.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [openpi](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479) as the submodule `third_party/openpi`, commit `215abfb` (2026-08-24), Apache-2.0 |
| Real model in this lesson | Checkpoint `pi05_libero`: 3,353,433,872 weights (`results/real_model.json`) |
| Real observations | 32 frames of the LIBERO demonstrations, LeRobot dataset `physical-intelligence/libero` |
| One call | 968 prefix tokens, 10 suffix tokens, 10 denoising steps |
| Time of one call | Prefix pass 18.6 ms, then 2.17 ms for each step (NVIDIA H200 NVL) |
| Notebook | [`colab/openpi_three_models.ipynb`](colab/openpi_three_models.ipynb): trains small versions of pi0, pi0-FAST and pi0.5 in the browser. Our test run took 6 minutes on a Tesla V100 with 2 CPU threads |
| Small model | [`tiny_pi.py`](tiny_pi.py): 207,330 weights, PyTorch, 505 s of training on one CPU core |
| GPU run | [`slurms/openpi_lesson.sh`](../../slurms/openpi_lesson.sh), Slurm job 26172379 on 2026-12-08 |
| Tests | 28 in [`tests/`](tests/test_openpi_lesson.py); section 13 gives the counts for each environment |

The path of one call, with the measured numbers of `pi05_libero`:

<p align="center">
  <img src="assets/flow_int-openpi-one-call.png" alt="2 camera images and 1 empty slot, 224 x 224 x 3 each, go through the SigLIP image encoder: 3 x 256 tokens. The prompt has 20 real tokens in 200 slots and goes through the token embedding. Both form the prefix: 968 tokens, 532 real, width 2048. The VLM expert, 18 layers, reads the prefix once in 18.6 ms and keeps the keys and values of the prefix in a cache. Noise of 10 x 32 numbers forms the suffix: 10 action tokens of width 1024. The action expert, 18 layers, reads the suffix and the cache in 2.17 ms for each step and gives the velocity v. The Euler step x = x - 0.1 v goes back to the suffix for 10 steps; then the chunk of 10 actions goes back to robot units." width="920">
</p>

*Read the top two rows from left to right: the prefix runs once and fills the cache. The cache drops into the action expert; the dashed arrow repeats the Euler step 10 times.*

### 1.2 What the repository had before, and what was missing

The repository already used openpi as a finished product.

| Lesson | What it does with openpi | Number and source |
|---|---|---|
| K9, [`vla/tools/iclr26_action_tokenizers.py`](../../vla/tools/iclr26_action_tokenizers.py) | The action tokens of pi0-FAST | 70 tokens become 15.8 for 1 s of motion ([`TEACHING.md`](../../third_party/TEACHING.md), row K9) |
| K11, [`slurms/vla_openpi_check.sh`](../../slurms/vla_openpi_check.sh) | Time of one `policy.infer`, images of noise | `pi05_droid` 82.7 ms, `pi0_fast_droid` 237.4 ms (Slurm 26014788) |
| K12, [`vla/tools/openpi_real_frames.py`](../../vla/tools/openpi_real_frames.py) | Open-loop error on 320 real DROID frames | 0.119 against 0.160 for a zero action (Slurm 26016177) |
| K13, [`vla/libero_eval/`](../../vla/libero_eval/README.md) | Task success of `pi05_libero` in the simulator | 1,933 of 2,000 trials (Slurm 26016086, 26016088 to 26016090) |
| Lesson E, training path | 1,000 LoRA steps with the upstream scripts | Loss 0.1829 to 0.0403, 33,382 MiB (Slurm 26018133) |
| [`integrations/serving_reliability/`](../serving_reliability/README.md) | `pi05_libero` behind a server with replicas | p50 44.1 ms for one chunk (Slurm 26171445) |
| [`integrations/compvla/`](../compvla/README.md) | Fine-tunes pi0 through the LeRobot port in PyTorch | See its README |
| [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md) | The math of flow matching and a cache with 10 toy tokens | Math and tested toy code |

This lesson looks inside the model. It adds these parts:

| Missing before | Stage of this lesson |
|---|---|
| Token counts and the attention mask of a real call | 1 |
| The 10 denoising steps of a real call, and what the cache saves | 1 |
| How steps, prompt, cameras, noise and state change the chunk | 2 |
| A model of our own with the same structure, tested against the upstream functions | 3 |
| The values of one frame after each transform, and the way back | 4 |
| Which weights a LoRA run trains, and the loss on frames outside the run | 5 |

### 1.3 Quick reference

Each link opens the upstream file at the pinned commit.

| Part | Upstream lines | Ours |
|---|---|---|
| Attention mask from blocks | [`pi0.py:19-44`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L19-L44) | `tiny_pi.make_attention_mask` |
| Time features | [`pi0.py:48-63`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L48-L63) | `tiny_pi.time_embedding` |
| Prefix tokens | [`pi0.py:106-137`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L106-L137) | `TinyPi.embed_prefix` |
| Suffix tokens | [`pi0.py:140-186`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L140-L186) | `TinyPi.embed_suffix` |
| Loss | [`pi0.py:189-214`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L189-L214) | `TinyPi.compute_loss` |
| Sampling with the cache | [`pi0.py:217-279`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L217-L279) | `TinyPi.sample_actions` |
| Two experts, one attention | [`gemma.py:158-249`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L158-L249) | `tiny_pi.JointBlock` |
| Sizes of the experts, LoRA ranks | [`gemma.py:58-110`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L58-L110) | `TinyPiConfig` |
| Model config, freeze filter | [`pi0_config.py:18-117`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L18-L117) | `real_model.stage_lora` counts it |
| Policy: transforms around the sampler | [`policy.py:24-106`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/policy.py#L24-L106) | `real_model.OpenedModel` |
| LIBERO adapter | [`libero_policy.py:30-100`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/policies/libero_policy.py#L30-L100) | `data_path.py` walks through it |
| Normalize and the way back | [`transforms.py:115-180`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L115-L180) | `toy_task.ActionStats` |
| Training configs for LIBERO | [`config.py:653-763`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L653-L763) | `finetune_probe.py` uses one |
| Training step | [`train.py:137-191`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py#L137-L191) | `finetune_probe.py` calls it |

### 1.4 Source rule

Upstream has the Apache-2.0 license. The weights come from Gemma and follow the Gemma Terms of Use.
Both texts are in the submodule: `LICENSE` and `LICENSE_GEMMA.txt`.
We wrote each file of this lesson after we read the upstream code. The lesson holds no upstream file.
The large model runs only through upstream classes and methods. The small model is our code.
The lesson stores no weights, no checkpoint and no dataset. Section 14 lists what is from upstream.

## 2. Terms

### 2.1 Words

| Word | Meaning |
|---|---|
| VLA | Vision-language-action model: images and text in, robot actions out |
| Prefix | The image tokens and the prompt tokens |
| Suffix | The action tokens. pi0 adds one state token in front of them |
| VLM expert | The weights for the prefix: PaliGemma with Gemma 2B |
| Action expert | The second, smaller set of weights. It processes the suffix |
| Action chunk | The next `H` actions as one output |
| Denoising step | One Euler step from a noisy chunk toward the action chunk |
| Cache | The keys and values of the prefix tokens for each layer |
| Model units | Actions after `Normalize` and padding to 32 numbers |
| Robot units | Actions as the dataset stores them: 7 numbers for LIBERO |
| Open-loop error | The mean absolute difference between a chunk and the human chunk of the same frame |

### 2.2 Symbols

| Symbol | Meaning | In the code |
|---|---|---|
| $`A`$ | The action chunk of the demonstration, `H` x 32 | `actions` |
| $`\epsilon`$ | Noise with the shape of the chunk | `noise` |
| $`t`$ | Time of the flow. 1 is noise, 0 is the action | `time` |
| $`x_t`$ | The noisy chunk at the time $`t`$ | `x_t` |
| $`v_\theta`$ | The velocity that the model predicts | `v_t` |
| $`o`$ | The observation: images, prompt, state | `observation` |
| $`N`$ | Number of denoising steps, 10 by default | `num_steps` |
| $`H`$ | Chunk length: 50 by default, 10 for `pi05_libero` | `action_horizon` |

The pi0 paper counts the time the other way: 0 is noise and 1 is the action.
The upstream comment at [`pi0.py:226-227`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L226-L227) says so.
This lesson uses the time of the code in each formula.

## 3. Core Architecture

<p align="center">
  <img src="assets/flow_int-openpi-files.png" alt="The GPU job slurms/openpi_lesson.sh runs scripts on the classes and methods of third_party/openpi: real_model.py runs one call in steps and the experiments, data_path.py sends one frame through each transform, finetune_probe.py runs 200 LoRA steps with two schedules. One CPU core runs the small model: toy_task.py gives the picture, sentence, state and chunk, tiny_pi.py is the small model built on fundamentals/flow_matching (time draw, block mask, Euler), and train_tiny.py trains and tests it. Each script writes one JSON file in results/; figures.py draws 5 figures from real_model.json, finetune_probe.json and tiny_pi.json." width="650">
</p>

*Read from left to right. The upper frame is the GPU job, and the lower frame runs on one CPU core. `figures.py` reads the result files of the real model, the probe and the small model.*

| File | Role |
|---|---|
| [`real_model.py`](real_model.py) | Loads `pi05_libero`. Compiles the parts of one call as separate functions. Runs stages 1 and 2. |
| [`data_path.py`](data_path.py) | Applies the upstream transforms one at a time and records the values. Stage 4. |
| [`finetune_probe.py`](finetune_probe.py) | Calls the upstream training step on a fixed list of frames. Stage 5. |
| [`tiny_pi.py`](tiny_pi.py) | The small model: tokens, two experts, mask, loss, sampler with a cache. Stage 3. |
| [`toy_task.py`](toy_task.py) | The toy data: a table with two blocks, a sentence, a curved path to the named block. |
| [`train_tiny.py`](train_tiny.py) | Trains the small model and repeats the experiments of stage 2 on it. |
| [`figures.py`](figures.py) | Draws the figures from the result files. |
| [`tests/test_openpi_lesson.py`](tests/test_openpi_lesson.py) | 28 tests in three groups. Section 13. |
| [`tests/test_tiny_family.py`](tests/test_tiny_family.py) | 28 tests of the small pi0-FAST and pi0.5 (`tiny_family.py`) and of their training script (`train_family.py`). |

## 4. Prerequisites

| Item | Value |
|---|---|
| Small model, figures, tests of group 1 | The pixi environment `pora` of this repository. No GPU, no download. |
| Real model | The Python environment of openpi in `$IMV_DATA/openpi/venv` (JAX 0.5.3) and one GPU |
| Checkpoints | `pi05_libero` for stages 1 and 2. `pi0_base` for stage 5 |
| Data | The LIBERO demonstrations in LeRobot format, 273,465 frames |
| Install | The install blocks of [`slurms/vla_libero_eval.sh`](../../slurms/vla_libero_eval.sh) and [`slurms/vla_libero_train_check.sh`](../../slurms/vla_libero_train_check.sh) |
| GPU memory | nvidia-smi showed 8,847 MiB for stages 1 and 2 and 33,447 MiB for stage 5 |
| Knowledge | [`fundamentals/flow_matching`](../../fundamentals/flow_matching/README.md), stages 1 to 3: path, velocity, Euler step |

The script needs a GPU with compute capability 8.0 or higher. A GPU with 40 GB of memory is enough for the values above.
The run of this README used one NVIDIA H200 NVL.

## 5. Quickstart

Run each command in the root folder of the repository.

1. Run the tests that need no weights (about 30 seconds).

   ```bash
   pixi run --frozen -e pora python -m pytest integrations/openpi/tests -q
   ```

2. Train the small model and run its experiments (about 8 minutes on one core).

   ```bash
   pixi run --frozen -e pora python -m integrations.openpi.train_tiny
   ```

3. Run the real model on a GPU node (about 7 minutes on one NVIDIA H200 NVL).

   ```bash
   sbatch slurms/openpi_lesson.sh
   ```

4. Draw the figures from the result files.

   ```bash
   pixi run --frozen -e pora python -m integrations.openpi.figures
   ```

Step 3 writes `results/real_model.json`, `results/data_path.json` and `results/finetune_probe.json`.
Step 2 writes `results/tiny_pi.json`. All numbers of this README come from these four files.

### Watch the training and its versions

The runs write TensorBoard event files, and [MLflow tracking](../mlflow_tracking/README.md) turns them into curves and versions. There are two experiments. `openpi_finetune` holds `train/loss` of the full fine-tunes, `openpi_tiny_family` holds `test/success` of the small models.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track versions openpi-libero-finetunes    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

The curves of a full fine-tune appear after the training, when the report stage reads `train.log`. During the training, read `$IMV_DATA/openpi/finetune/<config>/<run>/train.log`.

## 6. Stage 1: one call, opened up

The model reads the images and the prompt one time. This is the expensive part.
Then it turns noise into an action chunk in 10 cheap steps.
Each step asks one question: in which direction is the noise, seen from here?
The model then moves a tenth of the way in the opposite direction.

**Analogy (ours).** An advisor and a sculptor work on one order.
The advisor looks at the photos, reads the order one time and leaves notes on the table.
The sculptor starts with a rough block and makes 10 passes over it.
At each pass the sculptor reads the notes again. The advisor does not look a second time.

**The tokens.** The prefix holds 256 tokens for each of 3 camera slots and 200 prompt slots.
LIBERO has 2 cameras. The third slot holds a black image, and the mask removes its tokens.
The prompt of the first frame is this sentence:

> put the white mug on the plate and put the chocolate pudding to the right of the plate

It needs 20 of the 200 slots. So 532 of 968 prefix tokens are real.
The suffix holds one token for each of the 10 actions.

**The mask.** A token can read another token when its block number is not smaller.
The block number is a cumulative sum over a list of flags.

```math
\textcolor{#3078db}{\text{allowed}_{ij}} = \big[\, \textcolor{#7d6cc4}{c_j} \le \textcolor{#7d6cc4}{c_i} \,\big] \cdot \textcolor{#168874}{m_i}\, \textcolor{#168874}{m_j}, \qquad \textcolor{#7d6cc4}{c_i} = \sum_{k \le i} \textcolor{#c05192}{a_k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\text{allowed}_{ij}} &\quad \textcolor{#3078db}{\textbf{mask entry}\text{: token i can read token j}}
\\ \textcolor{#7d6cc4}{c_i} &\quad \textcolor{#7d6cc4}{\textbf{block number}\text{: counts the block starts up to i}}
\\ \textcolor{#168874}{m_i} &\quad \textcolor{#168874}{\textbf{real-token flag}\text{: 0 for padding}}
\\ \textcolor{#c05192}{a_k} &\quad \textcolor{#c05192}{\textbf{start flag}\text{: 1 where a new block starts}}
\end{aligned}
```

The prefix is one block. The first action token starts the next block ([`pi0.py:181-182`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L181-L182)).
So the prefix cannot read the actions, and each action reads the whole prefix and all actions.
This one rule makes the cache exact: the prefix result does not depend on the noisy chunk.

![Tokens and attention mask of one call](figures/01_tokens_and_mask.png)

**The step.** The model starts at time 1 with noise and walks to time 0.

```math
\textcolor{#3078db}{x_{t+\Delta t}} = \textcolor{#3078db}{x_t} + \textcolor{#c05192}{\Delta t}\; \textcolor{#3078db}{v_\theta}(\textcolor{#3078db}{x_t}, t, \textcolor{#168874}{o}), \qquad \textcolor{#c05192}{\Delta t} = -\frac{1}{\textcolor{#7d6cc4}{N}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{x_t} &\quad \textcolor{#3078db}{\textbf{noisy chunk}\text{: noise at time 1}}
\\ \textcolor{#c05192}{\Delta t} &\quad \textcolor{#c05192}{\textbf{step size}\text{: negative, toward time 0}}
\\ \textcolor{#3078db}{v_\theta} &\quad \textcolor{#3078db}{\textbf{velocity}\text{: points from action to noise}}
\\ \textcolor{#168874}{o} &\quad \textcolor{#168874}{\textbf{observation}\text{: images and prompt, read one time}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{number of steps}\text{: 10 by default}}
\end{aligned}
```

Source: [`pi0.py:228`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L228) and [`pi0.py:271`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L271).
Drag the numbers of one Euler step in [`interactive_math/learning/03_diffusion_flow.py`](../../interactive_math/learning/03_diffusion_flow.py).

**Do.**

```bash
sbatch --export=ALL,STAGES="model" slurms/openpi_lesson.sh
```

**Observe.** Source: `results/real_model.json`, keys `structure`, `one_call` and `timing`. Job 26172379, NVIDIA H200 NVL.

| Denoising step | Time $`t`$ | RMS of the velocity | Distance to the final chunk | Error of one jump |
|---:|---:|---:|---:|---:|
| 0 | 1.0 | 0.942 | 0.937 | 0.0183 |
| 1 | 0.9 | 0.940 | 0.843 | 0.0191 |
| 2 | 0.8 | 0.941 | 0.749 | 0.0192 |
| 3 | 0.7 | 0.942 | 0.655 | 0.0185 |
| 4 | 0.6 | 0.941 | 0.561 | 0.0174 |
| 5 | 0.5 | 0.940 | 0.467 | 0.0169 |
| 6 | 0.4 | 0.938 | 0.373 | 0.0133 |
| 7 | 0.3 | 0.937 | 0.279 | 0.0099 |
| 8 | 0.2 | 0.935 | 0.185 | 0.0057 |
| 9 | 0.1 | 0.919 | 0.092 | 0.0000 |

The units are model units over the 7 real action numbers.
"Error of one jump" asks: what if the model stops here and jumps to $`x_t - t\,v`$?
At step 0 this jump is already 0.018 away from the 10-step result.
The velocity keeps almost the same size and direction. The straightness of the path is 0.9995; 1 is a straight line.

![The 10 denoising steps of one call](figures/02_one_call.png)

| Part of the call | Time (median of 20 runs) |
|---|---:|
| Image encoder and prompt embedding alone | 8.3 ms |
| Prefix pass: embedding and the 18 layers of the VLM expert | 18.6 ms |
| One suffix step with the cache | 2.17 ms |
| One joint pass of all tokens, without the cache | 21.0 ms |
| Upstream sampler, 10 steps | 39.4 ms |
| 10 joint passes, the cost without the cache | 210 ms |
| `policy.infer`: transforms, sampler, transforms back | 50.3 ms |

The cache makes 10 steps 5.3 times cheaper than 10 joint passes.
One more step costs 2.08 ms in the upstream sampler.

The final chunk in robot units, first and last action, against the human chunk of the same frame:

| | dx | dy | dz | rot 1 | rot 2 | rot 3 | gripper |
|---|---:|---:|---:|---:|---:|---:|---:|
| Model, action 1 | -0.004 | 0.035 | -0.382 | 0.027 | -0.076 | -0.008 | 1.002 |
| Human, action 1 | -0.011 | 0.000 | -0.378 | 0.029 | -0.076 | -0.014 | 1.000 |
| Model, action 10 | 0.005 | -0.004 | -0.212 | 0.057 | 0.026 | -0.004 | 0.999 |
| Human, action 10 | 0.000 | 0.000 | -0.198 | 0.050 | 0.016 | -0.000 | 1.000 |

The open-loop error of this chunk is 0.0066. A zero action has 0.266 on the 32 frames.

**Teach back.**

| Question | Answer |
|---|---|
| Why can the model keep the prefix result? | No prefix token reads an action token. The figure marks these entries as "blind". |
| Are our steps the upstream sampler? | Yes. Our 10 steps and `sample_actions` differ by at most 0.0020. bfloat16 keeps about 3 digits. |
| Why is the suffix step so cheap? | It runs 10 tokens through the smaller expert. The prefix pass runs 968 tokens through the larger one. |
| What does the black camera slot cost? | 256 token slots. The mask removes them from the attention, not from the arrays. |
| Why is the first one-jump error small? | The velocity at time 1 already points near the final chunk. Stage 2 measures this. |

**Gap check.**

| Gap | Fact |
|---|---|
| One frame | The step table is one call on one frame. Stage 2 uses 32 frames. |
| GPU type | The times are for one NVIDIA H200 NVL. Lesson K11 measured 82.7 ms for `pi05_droid` on an A100. |
| pi0 has one more token | pi0 puts the state in the suffix. `pi05_libero` has no state token. |
| Memory | JAX used 6,876 MiB at the peak. nvidia-smi showed 8,847 MiB. |

## 7. Stage 2: experiments with the real model

One call gives one chunk. This stage changes one thing at a time and looks at the chunk again.
The noise stays the same in each comparison. So each difference comes from the one change.

**Analogy (ours).** A cook tests a recipe. The cook changes one ingredient and keeps all others.
Only then does the taste tell which ingredient matters.

**Do.** The command is the one of stage 1. The stage `model` runs both.

**Observe.** Source: `results/real_model.json`, key `experiments`. 32 frames, one from each of 32 episodes, seed 0.
RMS values are in model units. The open-loop error is in robot units.

| Denoising steps | RMS to the 10-step chunk | RMS to the 50-step chunk | Open-loop error | Time of the sampler |
|---:|---:|---:|---:|---:|
| 1 | 0.060 | 0.070 | 0.0178 | 20.7 ms |
| 2 | 0.036 | 0.047 | 0.0185 | 22.8 ms |
| 3 | 0.025 | 0.037 | 0.0188 | 24.8 ms |
| 5 | 0.014 | 0.027 | 0.0206 | 29.0 ms |
| 10 | 0.000 | 0.014 | 0.0212 | 39.4 ms |
| 20 | 0.009 | 0.006 | 0.0224 | 60.2 ms |
| 50 | 0.014 | 0.000 | 0.0239 | 122.5 ms |

| Change, 10 steps, same noise | RMS to the reference chunk | Open-loop error |
|---|---:|---:|
| Reference | 0.000 | 0.0212 |
| Wrong prompt | 0.093 | 0.0412 |
| Empty prompt | 0.062 | 0.0311 |
| Base camera black | 0.181 | 0.0749 |
| Wrist camera black | 0.441 | 0.2128 |
| Both cameras black | 0.585 | 0.2739 |
| Random state | 0.000 | 0.0212 |
| Another noise seed (8 seeds) | 0.066 | 0.0187 |
| Mean chunk of 8 seeds | | 0.0156 |
| Zero action | | 0.2663 |

![Steps, changed inputs and the loss over time](figures/03_experiments.png)

What the numbers say:

1. One step is close to 10 steps: RMS 0.060. Two noise seeds differ by 0.066.
2. Fewer steps give a smaller open-loop error. One step gives an average answer, and an average is near the human chunk.
3. The wrist camera matters most: RMS 0.441. The base camera: 0.181.
4. A wrong prompt changes the chunk less than a black camera: RMS 0.093.
5. A random state changes nothing: RMS 0.0 on each frame.

Point 5 has a reason in the code. A pi0.5 model has no state token ([`pi0.py:151`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L151)).
It reads the state as text in the prompt when `discrete_state_input` is true.
`pi05_libero` sets it to false ([`config.py:745`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L745)). So this checkpoint never sees the state.

The loss of the trained model at fixed times explains point 1.

```math
\textcolor{#bd601c}{L}(t) = \mathbb{E}\, \big\| \textcolor{#3078db}{v_\theta}(\textcolor{#3078db}{x_t}, t, \textcolor{#168874}{o}) - (\textcolor{#bd601c}{\epsilon} - \textcolor{#168874}{A}) \big\|^2, \qquad \textcolor{#3078db}{x_t} = t\,\textcolor{#bd601c}{\epsilon} + (1 - t)\,\textcolor{#168874}{A}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{L} &\quad \textcolor{#bd601c}{\textbf{loss}\text{: squared error of the velocity}}
\\ \textcolor{#3078db}{v_\theta} &\quad \textcolor{#3078db}{\textbf{velocity}\text{: what the model predicts}}
\\ \textcolor{#3078db}{x_t} &\quad \textcolor{#3078db}{\textbf{noisy chunk}\text{: mix of noise and action}}
\\ \textcolor{#168874}{o} &\quad \textcolor{#168874}{\textbf{observation}\text{: images and prompt}}
\\ \textcolor{#bd601c}{\epsilon} &\quad \textcolor{#bd601c}{\textbf{noise}\text{: standard normal numbers}}
\\ \textcolor{#168874}{A} &\quad \textcolor{#168874}{\textbf{human chunk}\text{: the target of the flow}}
\end{aligned}
```

Source: [`pi0.py:199-200`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L199-L200) and [`pi0.py:214`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L214).
At $`t = 1`$ the input is pure noise. The best answer is then the noise minus the mean human chunk.
So the smallest loss at $`t = 1`$ is the spread of the human chunks for one observation.

| Time $`t`$ | 0.02 | 0.1 | 0.3 | 0.5 | 0.7 | 0.9 | 0.999 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Loss, 7 real action numbers | 0.3966 | 0.0762 | 0.0112 | 0.0078 | 0.0053 | 0.0039 | 0.0034 |

Source: key `loss`, 16 frames with 2 noise draws each.
The loss at $`t = 0.999`$ is 0.0034: an RMS of 0.059 in model units.
The samples of the model agree: two noise seeds differ by an RMS of 0.066.
So this checkpoint holds a narrow set of chunks for one observation. One step from pure noise lands near it.
The frames are training frames. A part of this small spread can be memory.
Our loss function and the upstream `compute_loss` agree: the largest difference is 0.

**Teach back.**

| Question | Answer |
|---|---|
| Why keep the noise the same? | Two noise seeds alone change the chunk by RMS 0.066. A smaller effect would hide in it. |
| Is one step enough for LIBERO? | The chunks are close: RMS 0.060 to the 10-step chunk. Task success needs a closed-loop test, as in lesson K13. |
| Why is the open-loop error not a score? | The mean of 8 chunks has a smaller error than one chunk. A robot cannot run a mean of plans that differ. |
| Which input could you remove with the least change? | The state: it changes nothing. Then the prompt. |
| Why is the loss large near $`t = 0`$? | The input is almost the action. The target still holds the noise, which the input hides. |

**Gap check.**

| Gap | Fact |
|---|---|
| Task success | These are differences between chunks. Lesson K13 has the success of this checkpoint: 1,933 of 2,000. |
| Cost of a success number | A success number needs 500 trials for each task suite and each setting (lesson K13). This lesson has 13 settings. |
| Training frames | The config `pi05_libero` trains on this dataset. So the model probably saw these frames. |
| One chunk for each frame | The step and input rows use one noise draw for each frame. |
| Wrong prompt | It is the prompt of another frame of the 32, picked without regard to the scene. |

## 8. Stage 3: a small model with the same structure

The real model is too large to change and train in a lesson. So we build a small one.
It keeps each structural part of stage 1 and drops each pretrained part.
You can read it in one sitting: [`tiny_pi.py`](tiny_pi.py) has about 290 lines.

**Analogy (ours).** A flight school does not start with an airliner. It starts with a small plane.
The small plane has the same controls: stick, pedals, throttle. Only the size differs.

**The toy task.** A square table holds a red block, a green block and the hand.
A 16 x 16 picture shows them. A sentence names one block, for example "go to the red block".
The answer is a chunk of 8 position steps on a curved path to that block.
The curve bends left or right with equal chance. So one observation has two good chunks.

| Part | pi0 in openpi | Small model | Upstream lines |
|---|---|---|---|
| Image tokens | SigLIP, 256 tokens for each image | Linear layer on 4 x 4 patches, 16 tokens | [`pi0.py:106-124`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L106-L124) |
| Prompt tokens | Gemma embedding, 48 slots | Embedding of 8 words, 5 slots with a mask | [`pi0.py:126-134`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L126-L134) |
| State token | Linear layer on the state | The same | [`pi0.py:151-157`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L151-L157) |
| Action tokens with the time | Action and time features through an MLP | The same | [`pi0.py:159-177`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L159-L177) |
| Two experts | Width 2048 and 1024, 18 layers | Width 64 and 32, 3 layers | [`gemma.py:158-249`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/gemma.py#L158-L249) |
| Mask | Cumulative sum of block starts | The same rule | [`pi0.py:40-44`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L40-L44) |
| Loss | Time draw, noisy chunk, target | The same formulas | [`pi0.py:197-214`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L197-L214) |
| Sampler | Prefix pass, then Euler steps with the cache | The same order | [`pi0.py:233-278`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0.py#L233-L278) |
| Tokens of one call | 816 prefix, 51 suffix | 21 prefix, 9 suffix | Counts of pi0: 3 x 256 + 48 and 1 + 50 |
| Weights | About 3.3 billion | 207,330 | `results/tiny_pi.json` |

"Two experts" is the part that most pictures of pi0 hide.
Each layer has two sets of weights: one for prefix tokens, one for suffix tokens.
Each set makes its own queries, keys and values. All keys and values then go into one attention.
So an action token reads the picture and the sentence in each layer, with its own smaller weights.

**Proof against upstream.** The tests call the upstream functions and compare the numbers.

| Claim | How the test proves it | Test |
|---|---|---|
| Our mask is the upstream mask | Random masks through `make_attn_mask` and through ours | `test_our_mask_is_make_attn_mask_of_openpi` |
| Our time features are the upstream ones | The same times through `posemb_sincos` and through ours | `test_our_time_embedding_is_posemb_sincos_of_openpi` |
| Time 1 is noise; the target is noise minus action | The upstream `compute_loss` runs with a known velocity in place of the network | `test_compute_loss_of_openpi_uses_our_noisy_actions_and_our_target` |
| Our sampler is the upstream loop | The upstream `sample_actions` runs with the same known velocity | `test_sample_actions_of_openpi_is_our_euler_sampler` |
| The cache changes no number | Sampling with and without the cache | `test_prefix_cache_gives_the_same_chunk_as_the_full_pass` |

The third test is the proof of the time convention by code.
It gives the upstream method an object with a known velocity function in place of the network.
The upstream lines 192 to 214 then run unchanged: noise, time, noisy chunk, target, loss.
The test also computes the loss with the paper convention. That number differs by more than 0.1.

**Do.**

```bash
pixi run --frozen -e pora python -m integrations.openpi.train_tiny
```

**Observe.** Source: `results/tiny_pi.json`. 3,000 training steps, batch 128, 505 s on one CPU thread.
The loss falls from 1.211 to 0.207. The test set has 1,000 new scenes.
"Bend" is the side offset of the path: 1 for a demonstration, 0 for a straight line.

| Denoising steps | Reaches the named block | Bend | RMS to the 10-step chunk |
|---:|---:|---:|---:|
| 1 | 100.0 % | 0.08 | 0.519 |
| 2 | 100.0 % | 0.68 | 0.222 |
| 3 | 99.8 % | 0.88 | 0.118 |
| 5 | 99.6 % | 0.96 | 0.041 |
| 10 | 99.6 % | 0.98 | 0.000 |
| 20 | 99.4 % | 0.99 | 0.016 |
| 50 | 99.4 % | 0.99 | 0.034 |

| Change, 10 steps, same noise | Reaches the named block | Reaches the other block |
|---|---:|---:|
| Reference | 99.6 % | 0.0 % |
| Wrong prompt | 0.0 % | 98.8 % |
| Empty prompt | 2.9 % | 4.6 % |
| Image black | 3.3 % | 3.0 % |
| Random state | 4.3 % | 1.4 % |

![The small model on the toy task](figures/04_small_model.png)

Compare with stage 2:

1. One step reaches the block but loses the curve: bend 0.08 against 0.98. It gives the mean of the two good chunks.
2. The noise chooses the side. In 99.3 % of the scenes, 8 seeds give both sides.
3. The mean of 8 chunks has a bend of 0.28. It is no demonstration.
4. The loss at $`t = 0.999`$ is 0.328. The real model had 0.0034. Two good chunks give a large spread.
5. The wrong prompt sends the hand to the other block in 98.8 % of the scenes.
6. This model reads its state: a random state leaves 4.3 % success. `pi05_libero` does not.

So the number of steps matters when one observation has several good answers.
For the LIBERO checkpoint of stage 2 the answers are close, and one step is near 10 steps.

The cache of the small model is exact: the largest difference is 0.
It saves attention pairs: 3,141 in place of 9,000 for 10 steps.
It saves little time here: 3.4 ms for a suffix step against 5.6 ms for a joint pass.
With 21 prefix tokens the fixed cost of each PyTorch call is larger than the attention.

**Teach back.**

| Question | Answer |
|---|---|
| Why must both experts have the same head size? | Their keys and values go into one attention. The widths can differ; the head size cannot. |
| What does the state token read? | The prefix and itself. It starts its own block, so it cannot read the actions. |
| Why does one step give a straight path? | At time 1 the input is pure noise. The best velocity then points to the mean chunk. |
| Which test separates the two time conventions? | `test_compute_loss_of_openpi_uses_our_noisy_actions_and_our_target`. The paper convention differs by more than 0.1. |
| What did the pretrained parts give the real model? | Vision and language from web data. The small model learns 8 words and 3 picture channels. |

**Gap check.**

| Gap | Fact |
|---|---|
| No pretrained parts | No SigLIP, no Gemma. The small model shows the structure, not the knowledge. |
| Positions | The small model adds learned position vectors. Gemma uses rotary positions with the `positions` argument. |
| pi0 form only | The suffix has a state token and the action-time MLP. The adaptive norms of pi0.5 are not in it. |
| Number type | float32. openpi uses bfloat16 for the large weights. |
| One seed | One training run with seed 0. |
| Batch size | Batch 64 with the same steps did not learn the task: 3.0 % success (`results/tiny_pi_batch64.json`, made with `--batch 64`). |
| Toy task | 2 action numbers and 2 modes. A real robot has more of both. |

## 9. Stage 4: the data path

The model never sees the numbers of the robot. It sees numbers near -1 to 1 in 32 slots.
A list of transforms makes them, and a second list turns the output back.
A wrong unit in this path gives a policy that moves the wrong way. No error message shows it.

**Analogy (ours).** A translator stands on each side of a phone call.
One turns your words into the language of the other side. One turns the answer back.
The call fails when the two translators use different dictionaries.

The dictionary is the file `norm_stats.json` of the checkpoint. `pi05_libero` uses quantiles.

```math
\textcolor{#3078db}{z} = 2\,\frac{\textcolor{#168874}{x} - \textcolor{#7d6cc4}{q_{01}}}{\textcolor{#7d6cc4}{q_{99}} - \textcolor{#7d6cc4}{q_{01}} + 10^{-6}} - 1
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{z} &\quad \textcolor{#3078db}{\textbf{model value}\text{: what the network reads}}
\\ \textcolor{#168874}{x} &\quad \textcolor{#168874}{\textbf{robot value}\text{: state or action number}}
\\ \textcolor{#7d6cc4}{q_{01}} &\quad \textcolor{#7d6cc4}{\textbf{1 \% quantile}\text{: maps to -1}}
\\ \textcolor{#7d6cc4}{q_{99}} &\quad \textcolor{#7d6cc4}{\textbf{99 \% quantile}\text{: maps to 1}}
\end{aligned}
```

Source: [`transforms.py:141-145`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L141-L145).
pi0 uses the mean and the standard deviation ([`transforms.py:137-139`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L137-L139)).
The choice is one line: [`config.py:187`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L187).

**Do.** The tool needs no GPU and no weights. It needs the openpi environment and the dataset.

```bash
sbatch --export=ALL,STAGES="data" slurms/openpi_lesson.sh
```

**Observe.** Source: `results/data_path.json`. It holds frame 40 of episode 0 with this prompt:

> put the white mug on the left plate and put the yellow and white mug on the right plate

The table shows the first 4 numbers of the state and of the first action for `pi05_libero`.

| After this transform | State | First action | Images |
|---|---|---|---|
| Dataset sample | -0.087, -0.127, 0.555, 3.196 (8) | -0.163, -0.016, -0.252, -0.024 (10 x 7) | 2 of 256 x 256 x 3 |
| `RepackTransform` | The same | The same | New key names |
| `LiberoInputs` | The same | The same | 3 of 256 x 256 x 3; the third is black and masked |
| `Normalize` | 0.079, -0.524, -0.154, 0.923 | -0.307, -0.058, -0.268, -0.280 | The same |
| `ResizeImages` | The same | The same | 3 of 224 x 224 x 3 |
| `TokenizePrompt` | The same | The same | Plus 200 token ids and a mask |
| `PadStatesAndActions` | 32 numbers | 10 x 32 | The same |
| Back: `Unnormalize` | -0.087, -0.127, 0.555, 3.196 | -0.163, -0.016, -0.252, -0.024 | |
| Back: `LiberoOutputs` | | -0.163, -0.016, -0.252, -0.024 (10 x 7) | |

The way back gives the dataset actions again. The largest error is 1.1e-16.

The LoRA config `pi0_libero_low_mem_finetune` has one more transform, `DeltaActions`.
It subtracts the state from the first 6 action numbers ([`transforms.py:204-222`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/transforms.py#L204-L222)).

| After this transform | First action, 4 numbers |
|---|---|
| Dataset sample | -0.163, -0.016, -0.252, -0.024 |
| `DeltaActions` | -0.076, 0.111, -0.807, -3.220 |
| `Normalize` with mean and standard deviation | -0.429, 0.107, -0.006, -0.710 |
| Back: `Unnormalize` | -0.076, 0.111, -0.807, -3.220 |
| Back: `AbsoluteActions` | -0.163, -0.016, -0.252, -0.024 |

The fourth number moves from -0.024 to -3.220.
It is a small rotation change minus one axis-angle number of the gripper pose, 3.196.
The LIBERO actions are pose changes already. The upstream comment says that old pi0 checkpoints used this transform.
See [`config.py:336-337`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L336-L337). The way back is exact here too: 1.1e-07.

The prompt has two formats ([`tokenizer.py:22-48`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/tokenizer.py#L22-L48)):

| Format | Tokens | Text |
|---|---:|---|
| pi0: text only | 21 of 48 | `put the white mug on the left plate and put the yellow and white mug on the right plate` |
| pi0.5 with the state in the text | 59 of 200 | `Task: put the white mug on the left plate and put the yellow and white mug on the right plate, State: 138 60 108 246 143 149 252 1; Action:` |

Each state number becomes one of 256 bins. `pi05_libero` uses the first format with 200 slots (stage 2, point 5).

**Teach back.**

| Question | Answer |
|---|---|
| Why 32 action numbers for a robot with 7? | One model serves many robots. `PadStatesAndActions` fills the others with 0. |
| Where do the statistics come from at inference? | From the `assets` folder of the checkpoint, not from your dataset. |
| What happens to a value outside the quantiles? | It leaves the range -1 to 1. The transform does not clip. |
| Why does `LiberoOutputs` keep 7 numbers? | The model returns 32. The first 7 are the robot action. |
| Which transform would break the policy silently? | `DeltaActions` on data that holds pose changes already, without the matching statistics. |

**Gap check.**

| Gap | Fact |
|---|---|
| One frame | The table is one frame. The round trip holds for each frame by the formulas. |
| Statistics of the LoRA config | They come from a sample of 20,000 frames ([`slurms/vla_libero_train_check.sh`](../../slurms/vla_libero_train_check.sh)). |
| Images | The table shows shapes. `Observation.from_dict` maps uint8 to -1 to 1 after the transforms. |
| Training augmentation | Random crop, rotation and color changes happen later, inside the loss. This tool does not run them. |

## 10. Stage 5: fine-tuning

Fine-tuning starts from a pretrained checkpoint and continues with your data.
A config names four things: the model, the data with its transforms, the start weights and what stays frozen.

**Analogy (ours).** A pianist learns a new piece. The hands already know how to play.
The pianist does not learn the piano again. Only a small part of the skill changes.

| Config | Trains | Batch, steps | Source |
|---|---|---|---|
| `pi0_libero` | All weights of pi0 | 32, 30,000 | [`config.py:653-672`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L653-L672) |
| `pi0_libero_low_mem_finetune` | LoRA matrices, the image encoder, the projections | 32, 30,000 | [`config.py:679-698`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L679-L698) |
| `pi05_libero` | All weights of pi0.5 | 256, 30,000 | [`config.py:744-763`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/training/config.py#L744-L763) |

The LoRA config freezes the paths with `llm` and without `lora` ([`pi0_config.py:88-117`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/src/openpi/models/pi0_config.py#L88-L117)).
The image encoder has the path `img`. So the filter does not freeze it.

| Part of pi0 with LoRA | All weights | Trainable |
|---|---:|---:|
| Image encoder | 414,803,696 | 414,803,696 |
| VLM token embedding | 526,647,296 | 0 |
| VLM transformer | 2,009,753,600 | 27,869,184 |
| Action expert | 333,583,360 | 22,118,400 |
| Action and time projections | 3,248,160 | 3,248,160 |
| Total | 3,288,036,112 | 468,039,440 |
| Of these, LoRA matrices | 49,987,584 | 49,987,584 |

Source: `results/real_model.json`, key `lora`. 14.2 % of the weights train, and most of them are the image encoder.

**Do.** The stage runs 200 steps two times: with the schedule of the config and with a short warm-up.

```bash
sbatch --export=ALL,STAGES="finetune" slurms/openpi_lesson.sh
```

The probe uses the upstream `init_train_state` and `train_step` ([`train.py:85-191`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/scripts/train.py#L85-L191)).
Ours are the fixed list of 256 frames, the batch of 8 and the loss measurement.
The measurement uses the same noise and the same times before and after. So it shows the weights, not the luck of a draw.

**Observe.** Source: `results/finetune_probe.json`, job 26172379, NVIDIA H200 NVL.

| Measure | Schedule of the config | Short warm-up |
|---|---:|---:|
| Warm-up steps | 1,000 | 20 |
| Learning rate at the last step | 5.0e-06 | 2.5e-05 |
| Loss on the training frames, step 0 | 0.1625 | 0.1625 |
| Loss on the training frames, step 200 | 0.0783 | 0.0462 |
| Loss on 16 frames outside the run, step 0 | 0.1461 | 0.1461 |
| Loss on these frames, step 200 | 0.0866 | 0.0566 |
| Time of one step (median) | 0.316 s | 0.316 s |
| First step with the compile | 29 s | 30 s |
| GPU memory, nvidia-smi, after the run | 33,449 MiB | 33,447 MiB |
| GPU memory, peak of the JAX arrays | 18,469 MiB | 18,470 MiB |

![Loss of the LoRA probe](figures/05_finetune.png)

The loss falls in both runs, also on frames from episodes that the run never saw.
The short warm-up reaches a lower loss in 200 steps. The config warms up for 1,000 steps.
The earlier check of lesson E ran 1,000 steps at batch 32 (Slurm 26018133).
Its loss fell from 0.1829 to 0.0403, and nvidia-smi showed 33,382 MiB.
The tool nvidia-smi shows almost the same memory for batch 8 and batch 32.
So this number is the pool that JAX took, not the need of one step. The JAX peak is the better number.
Upstream states more than 22.5 GB for LoRA ([`README.md:26-30`](https://github.com/Physical-Intelligence/openpi/blob/215abfb217dbac7d5f1273282331b9b1866c0479/README.md#L26-L30)).

**Teach back.**

| Question | Answer |
|---|---|
| Is this LoRA run cheap in trainable weights? | No. 468,039,440 weights train. The filter does not freeze the image encoder. |
| Why measure with fixed noise? | The loss of one batch moves with its noise and its times. The right panel of the figure shows it. |
| Why does the config schedule still lower the loss? | Its learning rate rises to 5.0e-06 in 200 steps. That is enough to lower the loss. |
| What must exist before a training run? | The statistics file. `compute_norm_stats.py` writes it. |
| Does a lower loss mean a better policy? | Not by itself. Lesson K13 measures success in the simulator. |

**Gap check.**

| Gap | Fact |
|---|---|
| Probe size | 200 steps on 256 frames. The config asks for 30,000 steps on 273,465 frames. |
| Checkpoint | The probe saves nothing. It measures the loss only. |
| Data loader | The frames come from a fixed list, not from the upstream loader. The transforms are the upstream ones. |
| Frames outside the run | They are from other episodes of the same dataset, not from new tasks. |
| One seed | One run for each schedule. |
| Full fine-tuning | Upstream states more than 70 GB of GPU memory for it. |

### 10.1 The full LIBERO fine-tunes on the Hub

`slurms/openpi_finetune.sh` trained all three models for 30,000 steps on 4 H200 GPUs.
The final weights are public in [`anatolicvs/openpi-libero-finetunes`](https://huggingface.co/anatolicvs/openpi-libero-finetunes/tree/c025ae1a5d9c90f789f2c98d9ed172fabef68e92), one folder for each config.
Each folder holds `params/`, `assets/` (normalization statistics), `results.json` and `SHA256SUMS`.

| Folder | Model | Success, 2,000 LIBERO trials, 95 % Wilson | Source |
|---|---|---|---|
| `pi0_libero/` | pi0 | 92.25 % [91.00, 93.34] | `results/finetune_pi0_libero.json` |
| `pi0_fast_libero/` | pi0-FAST | 93.5 % [92.33, 94.5] | `results/finetune_pi0_fast_libero.json` |
| `pi05_libero/` | pi0.5 | 97.0 % [96.16, 97.66] | `results/finetune_pi05_libero.json` |

Fetch one model at the pinned Hub commit, then check every file against its hash:

```bash
hf download anatolicvs/openpi-libero-finetunes --revision c025ae1a5d9c90f789f2c98d9ed172fabef68e92 \
  --include "pi05_libero/*" --local-dir openpi_libero
(cd openpi_libero/pi05_libero && sha256sum -c --quiet SHA256SUMS && echo "all files match")
```

The weights derive from Gemma, so the Gemma Terms of Use apply. The Hub repository holds the terms and the notice.

## 11. Stage 6: where the rest of the repository continues

This lesson explains the inside of the model. Other lessons use the model as a whole.

| You want to know | Go to | What you find |
|---|---|---|
| Why the flow matching formulas hold | [`fundamentals/flow_matching`](../../fundamentals/flow_matching/README.md) | Path, velocity, the time density of pi0, guidance |
| How pi0-FAST turns actions into tokens | Lesson K9, [`vla/tools/iclr26_action_tokenizers.py`](../../vla/tools/iclr26_action_tokenizers.py) | Bins against FAST: 70 tokens become 15.8 |
| How fast the models answer | Lesson K11, [`slurms/vla_openpi_check.sh`](../../slurms/vla_openpi_check.sh) | `pi05_droid` 82.7 ms, `pi0_fast_droid` 237.4 ms |
| How the model does on real robot frames | Lesson K12, [`vla/tools/openpi_real_frames.py`](../../vla/tools/openpi_real_frames.py) | Open-loop error on 320 DROID frames |
| If the robot completes the task | Lesson K13, [`vla/libero_eval`](../../vla/libero_eval/README.md) | `pi05_libero`: 1,933 of 2,000 trials |
| How to serve the model to many clients | [`integrations/serving_reliability`](../serving_reliability/README.md) | Replicas, failover, latency under load |
| Fine-tuning through another code base | [`integrations/compvla`](../compvla/README.md) | pi0 from `lerobot/pi0_base` with LeRobot in PyTorch |
| A flow-matching VLA with the paper convention | [`vla/vla_lab/models.py`](../../vla/vla_lab/models.py) | `FlowMatchingVLA`: time 0 is noise there |

Two notes on these links.
The serving lesson measured p50 44.1 ms for one chunk of `pi05_libero`. Stage 1 explains the parts of this time.
The CompVLA lesson uses the LeRobot port, which is another code base.

## 12. API/Interface

| Command | Purpose | Main options |
|---|---|---|
| `python -m integrations.openpi.real_model` | Stages 1 and 2 | `--checkpoint`, `--dataset`, `--out`, `--frames` (32), `--noise-seeds` (8), `--seed` (0) |
| `python -m integrations.openpi.data_path` | Stage 4 | `--dataset`, `--assets`, `--delta-assets`, `--episode` (0), `--frame` (40), `--out` |
| `python -m integrations.openpi.finetune_probe` | Stage 5 | `--base-params`, `--assets`, `--dataset`, `--scripts`, `--arm`, `--warmup`, `--steps` (200), `--batch` (8) |
| `python -m integrations.openpi.train_tiny` | Stage 3 | `--steps` (3000), `--batch` (128), `--seed` (0), `--threads` (1), `--out` |
| `python -m integrations.openpi.figures` | The 5 figures | None |

The first three commands need the openpi environment. [`slurms/openpi_lesson.sh`](../../slurms/openpi_lesson.sh) sets it up.

| Variable of the Slurm script | Default | Meaning |
|---|---|---|
| `STAGES` | `data model finetune tests` | The stages to run, with spaces between them |
| `FRAMES` | 32 | Frames for stage 2 |
| `STEPS` | 200 | LoRA steps for each schedule |
| `BATCH` | 8 | Batch size of the LoRA steps |
| `OUT_DIR` | `integrations/openpi/results` | Folder for the result files |
| `OPENPI_ROOT` | `$IMV_DATA/openpi` | Environment, checkpoints, dataset, statistics |

| Function of [`tiny_pi.py`](tiny_pi.py) | Input | Output |
|---|---|---|
| `make_attention_mask(input_mask, ar_mask)` | Real-token flags, block-start flags | Mask, batch x tokens x tokens |
| `time_embedding(t, width)` | Times, an even width | Sine and cosine features |
| `noisy_actions(noise, actions, t)` | Noise, chunk, time | $`x_t`$ |
| `flow_loss(velocity, noise, actions)` | Prediction and the pair | Loss for each step of the chunk |
| `euler_sample(velocity_fn, noise, num_steps)` | A velocity function, noise | The chunk at time 0 |
| `TinyPi.prefix_pass(obs)` | Image, prompt, mask | Prefix mask and the cache |
| `TinyPi.suffix_step(obs, prefix_mask, cache, x_t, t)` | The cache and a noisy chunk | Velocity |
| `TinyPi.sample_actions(obs, noise, num_steps, use_cache)` | Observation, noise | Chunk in model units |

## 13. Verification

| Check | Command | Result |
|---|---|---|
| Tests, pixi environment `pora` | `pixi run --frozen -e pora python -m pytest integrations/openpi/tests -q` | 49 passed, 7 skipped in 33 s |
| Tests, openpi environment, CPU | `JAX_PLATFORMS=cpu $IMV_DATA/openpi/venv/bin/python -m pytest integrations/openpi/tests -q` | 55 passed, 1 skipped in 120 s |
| Tests, openpi environment, GPU and weights | Stage `tests` of `slurms/openpi_lesson.sh`, Slurm job 26172423, `tests/test_openpi_lesson.py` | 28 passed in 30 s |
| Our steps against the upstream sampler | `results/real_model.json`, `one_call` | Largest difference 0.0020 in model units |
| Our steps against `policy.infer` | `results/real_model.json`, `one_call` | Largest difference 0.0010 in robot units |
| Our loss against the upstream `compute_loss` | `results/real_model.json`, `loss` | Largest difference 0 |
| Round trip of the actions | `results/data_path.json` | 1.1e-16 and 1.1e-07 |
| Cache of the small model | `results/tiny_pi.json`, `cache` | Largest difference 0 |

The tests have three groups.

| Group | Tests | Needs | Without it |
|---|---:|---|---|
| Small model, toy task, helpers, stored results | 23 | PyTorch and NumPy | Runs in each environment |
| Our functions against the upstream functions | 4 | JAX and the openpi package | Skips with the reason |
| Opened call against the upstream sampler | 1 | The checkpoint `pi05_libero` and a GPU | Skips with the reason |

### Scope of the numbers

| Topic | Scope |
|---|---|
| Settings of stage 2 | The numbers are differences between chunks. Lesson K13 measures task success. |
| Real model of stages 1 and 2 | `pi05_libero`. |
| Seeds | Each experiment has one seed. |
| GPU | All times are for one NVIDIA H200 NVL. The times change with the GPU. |
| Small model | It trains on the toy task. Its picture encoder is a linear layer on 4 x 4 patches. |

## 14. What is from upstream and what is ours

| Thing | Origin |
|---|---|
| The classes `Pi0`, `Policy`, the transforms, `train_step`, the configs | Upstream, called from the submodule, unchanged |
| The weights `pi05_libero` and `pi0_base`, the LIBERO frames | Upstream downloads. Not in this repository |
| The split of one call into four compiled functions | Ours, in [`real_model.py`](real_model.py). Each function calls upstream methods |
| The experiments, the loss at fixed times, the weight counts | Ours |
| The small model, the toy task, the tests | Ours. The structure follows the upstream lines of section 1.3 |
| The analogies | Ours |
| Time draw, block mask and Euler method for the small model | [`fundamentals/flow_matching`](../../fundamentals/flow_matching/README.md), imported |

## 15. Sources

| Source | Used for |
|---|---|
| Black et al., "pi0: A Vision-Language-Action Flow Model for General Robot Control", [arXiv 2410.24164](https://arxiv.org/abs/2410.24164) | The action expert, the mask in blocks, 10 steps, the time convention of the paper |
| Pertsch et al., "FAST: Efficient Action Tokenization for Vision-Language-Action Models", [arXiv 2501.09747](https://arxiv.org/abs/2501.09747) | The tokens of pi0-FAST (stage 6) |
| Physical Intelligence, "pi0.5: a Vision-Language-Action Model with Open-World Generalization", [arXiv 2504.16054](https://arxiv.org/abs/2504.16054) | The state as text, the time through adaptive norms |
| Driess et al., "Knowledge Insulating Vision-Language-Action Models", [arXiv 2505.23705](https://arxiv.org/abs/2505.23705) | Named by the upstream README for pi0.5. The open training code has the flow loss only |
| The openpi code at commit `215abfb` | Each line reference of this README |
