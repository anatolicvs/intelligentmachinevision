# LLM Post-Training: SFT, DPO, GRPO and Distillation on Your Own GPUs

A pretrained language model continues text. Post-training turns it into a model that does a task.
The [Together Post-Training Cookbook](https://github.com/togethercomputer/post-training-cookbook) holds recipes for this step.
Its training loops run on your computer, and a paid service does the GPU work.
This lesson replaces the service with one file, [`local_session.py`](local_session.py).
The loops of the cookbook then run unchanged on your own GPUs. They need no account and no API key.

## Overview

| Item | Value |
|---|---|
| Question | What does each post-training method change in a model, and how do you see it in the log? |
| Upstream | Submodule [`third_party/post-training-cookbook`](https://github.com/togethercomputer/post-training-cookbook/tree/2c14662349b2487a4f369ee4176f2729a9e989d8), commit `2c14662` (2026-12-15), Apache-2.0 |
| Concepts | The [post-training documentation](https://docs.together.ai/docs/post-training/overview), read on 2026-12-16 |
| Ours | The local session, the losses in PyTorch, the runs, the tests and eight interactive notebooks |
| Models | `Qwen/Qwen3.5-2B`, `Qwen/Qwen3.5-0.8B` and its base version, Apache-2.0, pinned in [`pins.py`](pins.py) |
| Hardware | One node with 4 NVIDIA H200 NVL GPUs and 128 CPU cores. Up to two runs share one GPU. 97 runs in 8 Slurm jobs |
| Results | [`results/summary.json`](results/summary.json). Each number of this page comes from this file, a test or the log of a named job |

### The methods

| Method | You have | The model learns | Interactive notebook |
|---|---|---|---|
| Supervised fine-tuning (SFT) | Good answers | To write such answers | [The loss mask and next-token cross-entropy](../../interactive_math/post_training/01_sft_masked_cross_entropy.py) |
| LoRA, the adapter under every method | Little memory | Through two small matrices beside each frozen one | [A low-rank correction of frozen weights](../../interactive_math/post_training/02_lora.py) |
| Direct preference optimization (DPO) | Pairs: answer A is better than answer B | To raise A relative to B | [The preference margin](../../interactive_math/post_training/03_dpo_preference_margin.py) |
| Group relative policy optimization (GRPO) | A function that scores an answer | To prefer its own better answers | [The group mean as baseline](../../interactive_math/post_training/04_grpo_group_advantage.py) |
| Policy losses | Answers of a slightly older model | How far one update may go | [One ratio, six policy losses](../../interactive_math/post_training/05_policy_loss_variants.py) |
| Distillation | A stronger model | To copy its choices, token by token | [Forward KL, reverse KL and the teacher signal](../../interactive_math/post_training/06_distillation_kl.py) |
| Multi-turn GRPO | An environment that answers tool calls | To act over several turns | [Episodes and stale policies](../../interactive_math/post_training/07_multi_turn_stale_policies.py) |
| The sampling temperature, a trap under every GRPO method | Samples at a temperature below 1 | A push toward random text that grows with the length of wrong answers | [A push that comes from the length of the answers](../../interactive_math/post_training/08_sampling_temperature.py) |

The notebooks also run in the browser: <https://intelligentmachinevision.xyz>, area "LLM post-training".

### Terms

| Term | Meaning on this page |
|---|---|
| Token | A short piece of text, the unit that the model reads and writes |
| Log-probability | The logarithm of the probability that the model gives to one token, after the tokens before it |
| Completion | One sampled answer |
| Generator | The copy of the model that samples completions |
| Trainer | The copy of the model that gets the gradients |
| Adapter | The LoRA matrices. The base model stays frozen |
| Session | One adapter with its optimizer. Several sessions share one base model |
| Group | All completions of one prompt in one training step |
| Advantage | Reward of a completion minus the mean reward of its group |
| Ratio | Probability of a token under the trainer, divided by its probability under the generator |

## Core Architecture

<p align="center">
  <img src="assets/flow_rl-post-training-local-session.png" alt="The loop of the cookbook stays unchanged: the dataset gives prompts, the score gives advantages, the advantages give samples. local_session.py puts the work on one GPU. The prompts go to the vLLM generator (sample), which returns tokens and log-probabilities for the score. The samples go to the PyTorch trainer with LoRA and AdamW (forward_backward); the trainer runs optim_step on itself and sends the weights to the generator as an adapter file (weights_sync)." width="920">
</p>

*The top frame is the cookbook loop, the lower frame the local GPU. Follow the arrows from the prompts down to the generator and round the circle.*

One GRPO step has six parts. The right column names the code that does the part here.

| Part | Operation | Here |
|---|---|---|
| 1 | Sample a group of completions for each prompt | vLLM, all groups in one continuous batch |
| 2 | Score each completion | `datasets/rewards.py` of the cookbook |
| 3 | Subtract the group mean | `grpo/samples.py` of the cookbook |
| 4 | Compute the loss and the gradients | [`losses.py`](losses.py), micro-batches with equal length |
| 5 | Clip the gradient norm and apply AdamW | `LocalSession._optim_step` |
| 6 | Publish the adapter | A safetensors file in shared memory; vLLM loads it under a new name |

SFT and DPO use parts 4 and 5 only. DPO computes its loss in the loop and sends the gradients of the log-probabilities.

### Is the local trainer right?

The trainer and the generator are two different programs. Both must give the same probability to the same token.
The mean ratio on fresh samples tests the template, the precision, the adapter and the alignment at once. It must be 1.

The runs below publish the weights after every step. Source: key `parity` of [`results/summary.json`](results/summary.json).

| Runs | Steps | Mean ratio of each run | Largest deviation of one step | KL (k3) per token, mean of each run |
|---|---:|---|---:|---|
| GSM8K, Qwen3.5-2B, learning rate 2e-5: 4 GRPO and 4 importance sampling | 800 | 0.999974 to 1.000014 | 0.000537 | 0.000279 to 0.000326 |
| The same at learning rate 5e-5 | 320 | 0.999973 to 1.000048 | 0.000549 | 0.000259 to 0.000360 |
| Tool game, Qwen3.5-0.8B, lockstep: 4 runs | 128 | 0.999827 to 1.000074 | 0.001866 | 0.000373 to 0.000447 |

The mean ratio stays within 0.0002 of 1 in every run.
A KL near 0.0003 per token remains: both programs compute in bfloat16, but with different GPU kernels.
On a CPU, `test_first_generated_batch_has_ratio_one_and_drifts_after_a_step` checks the same rule with a tiny model.

## Prerequisites

| Item | Value |
|---|---|
| GPU | One NVIDIA GPU with compute capability 8.0 or higher. One 2B GRPO run used at most 61,197 MiB of an H200 NVL (job 26300913). The trainer took 15.1 GiB of it, vLLM its share of 0.30. For a smaller GPU, lower `--engine-memory`. This lesson tested no smaller GPU |
| Tools | [pixi](https://pixi.sh) for uv. [`install_env.sh`](install_env.sh) builds everything else |
| Environment | [`env/uv.lock`](env/uv.lock): Python 3.12, torch 2.14.0, vLLM 0.35.0, PEFT 0.22.0, Together SDK 3.7.0 (its data types only) |
| Disk | 30 GB below `$IMV_DATA/post_training` |
| Data | GSM8K (MIT), HelpSteer3 (CC-BY-4.0), No Robots (CC-BY-NC-4.0), DeepMath-103K (MIT), RLVR-IFEval (ODC-BY), 24-game (Apache-2.0) |

One difference from the lock file of the cookbook: it asks for NumPy 2.4. The lesson pins NumPy 2.3.5, because vLLM 0.35.0 needs a version below 2.4.

## Quickstart

Run each command in the root folder of the repository.

1. Get the cookbook.

   ```bash
   git submodule update --init third_party/post-training-cookbook
   ```

2. Build the environment and download the models and the data.

   ```bash
   bash reinforcement_learning/post_training/install_env.sh
   ```

3. Run the tests on a CPU (about 3 minutes).

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   CUDA_VISIBLE_DEVICES= "$IMV_DATA/post_training/venv/bin/python" -m pytest -q reinforcement_learning/post_training/tests
   ```

4. Train one model on one GPU: 20 GRPO steps.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   export HF_HOME=$IMV_DATA/post_training/hf_home HF_HUB_OFFLINE=1 WANDB_MODE=disabled USE_HUB_KERNELS=0
   "$IMV_DATA/post_training/venv/bin/python" reinforcement_learning/post_training/recipes.py grpo \
       --set num_steps=20 validation_interval=10 --name first_run
   ```

5. Run every experiment of this page. Each command submits one job for one node.

   ```bash
   sbatch slurms/post_training.sh
   sbatch --export=ALL,STAGES=temperature,SEEDS="0 1" slurms/post_training.sh
   sbatch --export=ALL,STAGES=losses,GROUP=lr5e-5,GRPO_SET="learning_rate=5e-5 num_steps=40 validation_interval=10" slurms/post_training.sh
   ```

6. When the three jobs have ended, build the report (section [Rebuild the report](#rebuild-the-report)).

A second submit of the same command continues an interrupted job: it skips each run that has a `summary.json`.

Step 4 prints the accuracy on the validation questions at steps 0, 10 and 20.
The first training step compiles GPU kernels, so it takes longer than the others.

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `post_training`. Read `val/reward_mean` first, then `fb/loss/kl_policy/mean` for the distance from the policy that wrote the samples.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match post_training/    # step, loss and remaining time in the terminal
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## Results

[`report.py`](report.py) reads the run folders and writes [`results/summary.json`](results/summary.json) and the figures.
Each number below comes from this file, a test or the log of a named Slurm job.
Section [Verification](#verification) names the job of each run.

### How to read the numbers

| Item | Meaning |
|---|---|
| `81.6 [80.3, 82.8]` | Mean over the seeds and its 95 % t interval, in percent unless the row names another unit |
| Seeds | 4 for each arm, 2 in the stage temperature. A seed sets the adapter start and the sampling. The data order is the same for every seed |
| Difference | Arm minus reference, in points, with a 95 % t interval. Separate runs: Welch's interval. Arms of one run: the paired interval |
| n.s. | Not significant: the interval of the difference holds 0 |
| Test accuracy | Greedy answers to the 1,318 GSM8K test questions, scored right or wrong by the GSM8K reward of the cookbook |
| Validation accuracy | Greedy answers to 400 questions of the training split that the run does not train on |

The intervals show the spread between seeds only. Every run answers the same test questions.
Greedy decoding in vLLM is not exactly repeatable.
The same base model scored between 72.8 % and 74.6 % in four evaluations of the same test set.

### The sampling temperature

The cookbook samples GRPO answers at temperature 0.7.
The loss of this lesson takes the log-probabilities of the model itself, at temperature 1.
The stage temperature trains GRPO on GSM8K with both temperatures, with and without the penalty on long answers.
Each run: Qwen3.5-2B, 50 steps, learning rate 2e-5, 2 seeds for each arm.
[Notebook 08](../../interactive_math/post_training/08_sampling_temperature.py) derives the push that this mismatch causes.

| Temperature | Length penalty | Validation accuracy, step 50: mean (seeds) | Test accuracy of each seed | Mean log-probability of a sampled token, step 50: mean (seeds) |
|---:|---|---|---|---|
| 0.7 | no | 62.3 (59.5 to 65.0) | 63.9, 57.7 | -4.14 (-4.16 to -4.12) |
| 0.7 | yes | 55.5 (48.2 to 62.7) | 50.1, 64.6 | -4.55 (-4.76 to -4.34) |
| 1.0 | no | 82.9 (82.5 to 83.2) | 80.8, 78.3 | -0.36 (-0.36 to -0.36) |
| 1.0 | yes | 79.8 (79.5 to 80.0) | 77.4, 76.4 | -0.31 (-0.35 to -0.28) |

At 0.7, the mean log-probability of a sampled token falls from about -0.25 to below -4 in all four runs.
The answers turn into random text. The validation accuracy drops from about 77 % to between 48.2 % and 65.0 %.
At 1.0, the log-probability stays between -0.51 and -0.22. The validation accuracy rises to between 79.5 % and 83.2 %.
With 2 seeds, the t interval is too wide for the test accuracy.
Temperature 1.0 minus 0.7 is +18.7 [-23.4, +60.9] points without the penalty and +19.5 [-73.2, +112.2] with it, both n.s.
The evidence is the collapse in all four runs at 0.7 and in none at 1.0.
So every GRPO run of this lesson samples at 1.0 (`OVERRIDES` in [`recipes.py`](recipes.py)).

![Validation accuracy and mean log-probability of a sampled token at temperature 0.7 and 1.0](figures/temperature.png)

Lines: mean of 2 seeds. Bands: smallest to largest seed. Solid: with the length penalty. Dashed: without it.

### Groups without a signal

GRPO learns only from a group whose answers differ in reward.
The stage probe samples 64 answers to each of 200 GSM8K training questions with Qwen3.5-2B.
Then it counts the groups of G answers in which all answers get the same reward.

| Temperature | Accuracy | Questions always right | Questions always wrong | No signal, G = 2 | G = 4 | G = 8 | G = 16 | Formula with one accuracy for all questions, G = 8 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.5 | 75.8 | 45 | 5 | 82.1 | 67.4 | 55.0 | 44.4 | 10.9 |
| 0.7 | 74.0 | 22 | 4 | 79.6 | 62.8 | 48.0 | 34.7 | 9.0 |
| 1.0 | 65.8 | 2 | 6 | 73.4 | 51.6 | 33.4 | 19.4 | 3.5 |

The formula $`p^G + (1-p)^G`$ of [notebook 04](../../interactive_math/post_training/04_grpo_group_advantage.py) gives every question the same accuracy $`p`$.
It predicts 3.5 % at G = 8 and temperature 1.0. The measurement gives 33.4 %.
Most questions are easy or hard for the model, and few lie between.
A higher temperature spreads the answers. At 1.0 only 2 of 200 questions are always right; at 0.5, 45 are.

![Histogram of the share of right answers per question, and the share of groups without a signal against the group size](figures/probe.png)

Left: questions by their share of right answers at temperature 0.7. Right: groups without a signal; dotted: the formula with the mean accuracy.

### Policy losses with a fresh and a stale generator

Each run trains Qwen3.5-2B with GRPO on GSM8K.
It takes 100 steps of 16 questions with 8 answers each, learning rate 2e-5, LoRA rank 32.
A fresh generator gets the new weights after every step.
A stale generator gets them every 10 steps, so 9 of 10 updates use samples of an older model.
On fresh samples, every loss gives the same gradient (`test_on_policy_every_loss_gives_the_advantage`).
So the fresh arm runs only GRPO and importance sampling.

| Arm | Test accuracy | Minus fresh GRPO | Minus stale GRPO | KL (k3) per token, trainer against generator | Test answer length, tokens |
|---|---|---|---|---:|---:|
| Before training | 73.7 [72.4, 75.0] | | | | |
| GRPO (token clip), fresh | 81.6 [80.3, 82.8] | reference | | 0.0003 | 270 |
| Importance sampling, fresh | 82.6 [81.7, 83.5] | +1.1 [-0.2, +2.3], n.s. | | 0.0003 | 243 |
| GRPO (token clip), stale | 77.4 [75.7, 79.1] | -4.2 [-5.8, -2.5] | reference | 0.0005 | 300 |
| Importance sampling, stale | 80.4 [78.4, 82.5] | -1.1 [-3.2, +0.9], n.s. | +3.0 [+0.9, +5.1] | 0.0025 | 281 |
| CISPO, stale | 82.0 [80.3, 83.7] | +0.4 [-1.3, +2.1], n.s. | +4.6 [+2.6, +6.5] | 0.0024 | 273 |
| DRO, stale | 81.5 [78.4, 84.6] | -0.1 [-3.4, +3.3], n.s. | +4.1 [+1.0, +7.2] | 0.0025 | 263 |
| GSPO (sequence clip), stale | 81.7 [77.2, 86.2] | +0.2 [-4.5, +4.8], n.s. | +4.3 [-0.5, +9.1], n.s. | 0.0183 | 239 |
| DPPO, stale | 79.5 [77.3, 81.7] | -2.1 [-4.3, +0.1], n.s. | +2.1 [-0.2, +4.3], n.s. | 0.0012 | 270 |

GRPO with fresh weights gains 7.9 [6.3, 9.4] points over the base model, paired by seed.
Importance sampling with fresh weights does not differ significantly from GRPO, as equal gradients predict.
A stale generator costs GRPO 4.2 [2.5, 5.8] points.
Stale GRPO also keeps the smallest drift, a KL of 0.0005 per token.
Its clip hits 0.09 % of the tokens at the upper bound and 0.08 % at the lower bound.
No other stale loss differs significantly from fresh GRPO.
CISPO, DRO and importance sampling with a stale generator beat stale GRPO by 3.0 to 4.6 points.
GSPO drifts most, with a KL of 0.018, and its seeds spread most.

![GSM8K validation accuracy, drift between trainer and generator, and test accuracy for each loss at learning rate 2e-5](figures/losses.png)

Left: validation accuracy, mean of 4 seeds, band from the smallest to the largest seed.
Middle: KL between trainer and generator per token. A stale arm climbs until each weight sync, then drops.
Right: test accuracy. Dot: mean. Bar: 95 % interval. Ticks: the seeds.

### The same losses at learning rate 5e-5

The group `lr5e-5` repeats the stage with learning rate 5e-5 for 40 steps and validates every 10 steps.

| Arm | Test accuracy | Minus fresh GRPO | Minus stale GRPO | KL (k3) per token, trainer against generator | Test answer length, tokens |
|---|---|---|---|---:|---:|
| Before training | 73.4 [72.7, 74.1] | | | | |
| GRPO (token clip), fresh | 82.0 [80.3, 83.6] | reference | | 0.0003 | 212 |
| Importance sampling, fresh | 81.0 [78.3, 83.8] | -1.0 [-3.8, +1.8], n.s. | | 0.0003 | 248 |
| GRPO (token clip), stale | 74.6 [73.1, 76.1] | -7.4 [-9.2, -5.6] | reference | 0.0013 | 283 |
| Importance sampling, stale | 79.8 [77.2, 82.4] | -2.2 [-4.7, +0.3], n.s. | +5.2 [+2.6, +7.8] | 0.0340 | 197 |
| CISPO, stale | 80.7 [79.5, 81.9] | -1.3 [-2.9, +0.4], n.s. | +6.1 [+4.6, +7.6] | 0.0260 | 225 |
| DRO, stale | 73.8 [68.6, 79.0] | -8.2 [-13.6, -2.7] | -0.8 [-6.2, +4.6], n.s. | 0.0286 | 252 |
| GSPO (sequence clip), stale | 71.5 [56.9, 86.1] | -10.5 [-25.1, +4.2], n.s. | -3.1 [-17.8, +11.6], n.s. | 0.0343 | 316 |
| DPPO, stale | 76.6 [73.9, 79.3] | -5.4 [-8.1, -2.6] | +2.0 [-0.7, +4.7], n.s. | 0.0036 | 294 |

Fresh GRPO gains 8.6 [6.8, 10.3] points over the base model in 40 steps, paired by seed.
Against fresh GRPO, stale GRPO loses 7.4 [5.6, 9.2] points.
Stale DRO loses 8.2 [2.7, 13.6], and stale DPPO 5.4 [2.6, 8.1].
Stale CISPO and stale importance sampling do not differ significantly from fresh GRPO.
They beat stale GRPO by 6.1 [4.6, 7.6] and 5.2 [2.6, 7.8] points.
Two of the four stale GSPO runs end below the base model, at 59.5 % and 69.4 %.
The two groups ran for different numbers of steps, so these tables do not compare the learning rates.

Two results repeat at both learning rates.
A stale generator hurts GRPO, and CISPO and importance sampling beat stale GRPO.
The page computes 13 differences for each learning rate, without a correction for multiple tests.
A single significant row can be chance.

![The same three panels at learning rate 5e-5, 40 steps](figures/losses_high_rate.png)

### SFT, then GRPO

The recipe `sft_then_grpo.py` runs SFT on the GSM8K solutions, then GRPO from the SFT weights.
The model is Qwen3.5-0.8B-Base. SFT: 20 steps of 8 examples, learning rate 1e-4.
GRPO: 60 steps of 16 questions with 8 answers, learning rate 5e-5.
The second arm runs the same GRPO from the base model.

| Model | Test accuracy | Answer tokens |
|---|---|---:|
| Base model | 59.1 [58.6, 59.7] | 237 |
| After SFT | 38.4 [37.4, 39.4] | 160 |
| GRPO alone | 63.9 [62.1, 65.7] | 267 |
| SFT, then GRPO | 61.3 [60.3, 62.3] | 170 |

Here SFT costs 20.8 [19.5, 22.0] points, and the answers get shorter.
GRPO from the SFT weights ends 2.2 [0.9, 3.5] points above the base model.
It ends 2.6 [1.1, 4.1] points below GRPO alone. All three differences pair the runs by seed.
After SFT, 35.3 % of the groups have no signal in the first 10 GRPO steps, against 15.9 % without SFT.
The difference is +19.4 [+15.1, +23.7] points, paired by seed.
In this setup, the SFT phase does not help. The result holds for this model and these step counts only.

![Validation accuracy during GRPO, groups without a signal, and final test accuracy with and without SFT](figures/handoff.png)

### DPO on HelpSteer3

The run trains Qwen3.5-2B for 200 steps of 8 preference pairs, learning rate 5e-5, beta 0.1.
After the length limit of 2,048 tokens, 1,383 training pairs and 350 held-out pairs remain (logs of job 26292025).

| Held-out pairs, step 200 | Value |
|---|---|
| Pairs in which the chosen response gains more | 61.6 [60.0, 63.1] % |
| Margin: gain of the chosen minus gain of the rejected response, log-probability | 6.76 [6.61, 6.91] |
| Gain of the chosen response | +16.41 [+16.17, +16.64] |
| Gain of the rejected response | +9.65 [+9.34, +9.95] |

DPO raises both responses, and the chosen one more. Only the margin enters the loss.
From step 60 on, the held-out accuracy stays between 60.6 % and 62.6 %.
The training loss, mean of the 4 seeds, stays below 0.1 in each of the last 15 steps.
So the model fits its training pairs much better than new pairs.
At step 0, the policy equals the reference. Every margin is 0, and the cookbook counts such a tie as wrong.

![Held-out preference accuracy, and the change of the log-probability of the chosen and the rejected response](figures/dpo.png)

### SFT on No Robots

The run trains Qwen3.5-2B for 200 steps of 8 examples, learning rate 1e-4. The recipe has no held-out set.
The mean training loss of the first 10 steps is 2.074 [2.073, 2.075].
The mean of the last 10 steps is 2.024 [2.023, 2.025].
This shows the fit only, not the quality of the answers. One run takes 3 minutes.

### Multi-turn tool use: lockstep against async

Qwen3.5-0.8B plays the tool game of the cookbook: 52 tasks, up to 6 turns, 50 steps, learning rate 5e-5.
Lockstep collects all episodes of a step with the current weights.
Async keeps 4 groups in flight and drops a group that is more than 1 step old.

| Metric | Lockstep | Async | Async minus lockstep |
|---|---|---|---|
| Validation reward, step 50 | 0.971 [0.953, 0.989] | 0.971 [0.941, 1.002] | +0.000 [-0.031, +0.031], n.s. |
| Seconds for one step | 12.6 [9.4, 15.8] | 11.6 [9.1, 14.0] | -1.0 [-4.3, +2.2], n.s. |
| Seconds to collect the episodes of a step | 10.5 [8.0, 12.9] | 8.3 [6.1, 10.4] | -2.2 [-4.8, +0.4], n.s. |
| KL (k3) per token, trainer against generator | 0.0004 [0.0003, 0.0005] | 0.0037 [0.0008, 0.0066] | +0.0033 [+0.0004, +0.0062] |
| Mean age of a sample, steps | | 0.57 [0.48, 0.66] | |
| Groups dropped as too old, each step | | 0.31 [0.22, 0.40] | |

The base model starts at a validation reward of 0.635. Both modes reach 0.95 or more after 10 steps.
So the task is too easy to separate the two modes.
Async saves no significant time here, and it raises the KL from 0.0004 to 0.0037.
A model call with a missing argument makes a tool of the cookbook raise an exception, and the run stops.
[`recipes.py`](recipes.py) returns an error text to the model instead ([`tests/test_recipes.py`](tests/test_recipes.py)).

![Validation reward of the tool game, and seconds for one step, lockstep against async](figures/tools.png)

### Distillation of three experts into one student

The recipe `math_ifeval_game24.py` trains three GRPO experts: math (DeepMath-103K), instruction following (RLVR-IFEval) and the game of 24.
The cookbook uses a 27B model. This lesson uses Qwen3.5-2B.
Each expert trains for 50 steps. Then a new student learns from all three for 50 steps.
For each student token, the expert of the prompt's domain gives the signal: the reverse KL.
The test sets hold 500, 464 and 362 prompts, answered greedily.

| Model | Math | IFEval | Game of 24 |
|---|---|---|---|
| Base model | 29.3 [23.6, 35.1] | 68.6 [67.6, 69.6] | 52.3 [48.2, 56.3] |
| Math expert | 41.6 [38.1, 45.1] | 69.2 [66.3, 72.1] | 27.1 [11.3, 43.0] |
| IFEval expert | 37.6 [35.9, 39.4] | 77.9 [72.2, 83.6] | 63.5 [51.9, 75.1] |
| Game-of-24 expert | 36.5 [25.4, 47.6] | 70.6 [67.9, 73.2] | 50.3 [1.7, 98.9] |
| Student | 42.1 [37.6, 46.6] | 76.3 [72.0, 80.7] | 49.5 [2.1, 96.8] |

The student gains 12.8 [6.6, 18.9] points on math and 7.8 [3.5, 12.0] on IFEval over the base model.
On game of 24, the student minus the base model is -2.8 [-49.5, +43.8], n.s.
The student does not differ significantly from the expert of any domain, paired by seed.
Student minus expert: math +0.5 [-2.4, +3.4], IFEval -1.6 [-3.5, +0.4], game of 24 -0.8 [-2.5, +0.8].

The game of 24 shows reward hacking.
Its reward pays for any expression that uses each number once, and more for a result near 24.
In seed 2, the expert answers with one short expression of the four numbers, 16 tokens on average.
It earns a mean reward of 0.469 but solves only 8.0 % of the test prompts.
The student of seed 2 copies it: 16 tokens, 8.3 %.
The cookbook gives the same warning: read the answers of an expert before you distill it.

![Test accuracy of the base model, the three experts and the student, and the reverse KL of the student against each teacher](figures/mopd.png)

### Limits

| Limit | Effect |
|---|---|
| 4 seeds for each arm, 2 in the stage temperature | Wide intervals. The temperature result is not significant |
| No correction for multiple tests | A single significant difference can be chance |
| One test set for every seed | The intervals leave out the error of the test sample |
| Greedy decoding is not exactly repeatable | One base model scored 72.8 % to 74.6 % on the same questions |
| The two loss groups ran 100 and 40 steps | The tables do not compare the learning rates |
| One probe run, 200 questions | The skip shares carry no interval |
| DPO and SFT on No Robots | No check of the generated answers. DPO reports held-out pairs, SFT only the training loss |
| Tool game | Too easy: both modes saturate after 10 steps |
| Distillation, game of 24 | One expert hacked the reward, so the game-of-24 intervals span almost 100 points |
| Hardware | Only H200 NVL GPUs. Only LoRA, no full-weight training |

## API/Interface

### Commands

| Command | Recipe of the cookbook | What it runs |
|---|---|---|
| `recipes.py grpo` | `recipes/grpo/gsm8k.py` | GRPO on GSM8K, then the test questions. `--loss` picks the policy loss, `--sync-every N` makes the generator stale |
| `recipes.py sft_then_grpo` | `recipes/sft_then_grpo.py` | SFT, GRPO from its weights, and GRPO from the base model |
| `recipes.py dpo` | `recipes/dpo/helpsteer3.py` | DPO on preference pairs |
| `recipes.py sft` | `recipes/sft/no_robots.py` | SFT on instructions that people wrote |
| `recipes.py tools` | `recipes/grpo/tool_use_game.py`, `tool_use_game_async.py` | Multi-turn GRPO with tools, in lockstep or async |
| `recipes.py mopd` | `recipes/mopd/math_ifeval_game24.py` | Three experts, one student, the full evaluation |
| `recipes.py probe` | ours | 64 answers to each of 200 questions, to count groups without a signal |

| Option | Meaning |
|---|---|
| `--set FIELD=VALUE` | Any field of the recipe's config, for example `learning_rate=2e-5` |
| `--seed N` | Adapter initialization and sampling |
| `--group`, `--name` | The run folder `$PT_ROOT/runs/GROUP/NAME` |
| `--engine-memory X` | Share of the GPU memory for vLLM |

`OVERRIDES` in [`recipes.py`](recipes.py) lists every field that differs from the cookbook.

### The local session

| Object | Operation | Meaning |
|---|---|---|
| `session.generator` | `sample`, `sample_batch` | Completions with log-probabilities at temperature 1. `prompt_logprobs=True` scores given tokens |
| `session.trainer` | `forward` | Log-probability of each trained target, without a gradient |
| `session.trainer` | `forward_backward` | One of the seven losses of `losses.py`. Gradients add up |
| `session.trainer` | `custom_forward_backward` | Takes the gradient of your own loss for each log-probability |
| `session.trainer` | `optim_step` | Gradient clipping, AdamW, then empty gradients |
| `session.trainer` | `weights_sync` | Publishes the adapter to the generator |
| `session` | `create_training_checkpoint` | Adapter, optimizer and step counter. A later session can start from it |

To write your own loop, create a resource and a session:

```python
import local_session

with local_session.LocalResources("Qwen/Qwen3.5-0.8B", with_generator=True) as resource:
    with resource.create_session(lora_config={"rank": 16, "alpha": 32}) as session:
        ...   # sample, score, forward_backward, optim_step, weights_sync
```

### What the local session does not do

| Feature of the service | Here |
|---|---|
| Full-weight training and the Muon optimizer | Not implemented. The session stops with a clear error |
| Background and pipeline weight sync | Every publish is synchronous |
| Mixture-of-experts routing replay | Not implemented |
| The loss code of the service | Not public. `losses.py` follows the documentation and the papers |

## Verification

### Tests

The 72 tests in [`tests/`](tests) run on a CPU in 152 seconds. A tiny random Qwen3.5 model stands in for the real one.

| File | What it checks |
|---|---|
| [`tests/test_losses.py`](tests/test_losses.py) | Each policy loss against finite differences and hand-made cases. On fresh samples, every loss gives the advantage |
| [`tests/test_local_session.py`](tests/test_local_session.py) | The local session: forward pass, micro-batches, custom loss, ratio 1 on fresh samples, weight sync, checkpoints. One step each of DPO, GRPO and distillation |
| [`tests/test_notebook_math.py`](tests/test_notebook_math.py) | The formulas of the notebooks against `losses.py` and the cookbook |
| [`tests/test_recipes.py`](tests/test_recipes.py) | A wrong tool call gets an error text |
| [`tests/test_report.py`](tests/test_report.py) | The t table and the coverage of both intervals. The share of groups without a signal. The numbers of notebook 08 against `results/summary.json` |

### Runs

Each group folder lies below `$PT_ROOT/runs/`. Each run folder holds the files of the cookbook and a `summary.json`.
[`report.py`](report.py) reads only the runs with a `summary.json`.

| Stage | Group folder | Runs | Slurm jobs |
|---|---|---:|---|
| temperature | `main_temperature` | 8 | 26292568 |
| probe | `main_probe` | 1 | 26292395 |
| losses, learning rate 2e-5 | `main_losses` | 32 | 26292395, 26300912 |
| losses, learning rate 5e-5 | `lr5e-5_losses` | 32 | 26292396, 26300913 |
| handoff | `main_handoff` | 4 | 26292397 |
| dpo | `main_dpo` | 4 | 26292025 |
| sft | `main_sft` | 4 | 26292025 |
| tools | `main_tools` | 8 | 26292397 |
| mopd | `main_mopd` | 4 | 26300914 |

Each job copies the Python files of the lesson to `$PT_ROOT/runs/code_JOB` and runs that copy.
The two jobs of each loss group ran byte-identical copies.
Each job also writes `nvidia-smi` samples every 30 s to `$PT_ROOT/runs/gpu_util_JOB.csv`.

| Job | Runs on one GPU | Largest memory on one GPU | GPU utilization, mean of the samples |
|---|---|---:|---|
| 26300912 | 2 | 122,561 MiB | 92.5 % over 4 GPUs |
| 26300913 | 1, on 3 GPUs | 61,197 MiB | 59.3 % to 72.3 % on the 3 busy GPUs |
| 26300914 | 1 distillation run | 85,543 MiB | 83.3 % over 4 GPUs |

### Rebuild the report

Run the commands in the root folder of the repository. The report takes about 10 seconds on a CPU.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
"$IMV_DATA/post_training/venv/bin/python" reinforcement_learning/post_training/report.py --group main
```
