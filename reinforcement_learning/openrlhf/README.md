# OpenRLHF: Reward Model, DPO, PPO and REINFORCE++ on One Node

RLHF (reinforcement learning from human feedback) tunes a language model with preference pairs.
A reward model learns to score answers from the pairs. A policy then learns to write answers with a high score.
DPO learns from the pairs directly and needs no reward model.
This lesson runs the full pipeline of OpenRLHF on one node with 4 GPUs. The pipeline has five runs:
a reward model, DPO, REINFORCE++, PPO and an asynchronous REINFORCE++.
Then it scores all policies with two reward models that no training stage saw.

Analogy: a cooking contest. Judges point at the better of two dishes (preference pairs).
A trainee judge learns to give each dish a score (reward model). The cook cooks, gets a score and changes the recipe (RL).
A rule keeps the recipe near the start recipe (KL). Outside judges taste the final dishes (evaluation).
A cook who only pleases the trainee judge fails with the outside judges (reward hacking).

## 1. Overview

### 1.1 One-page summary

| Item | Result | Section |
|---|---|---|
| Hardware | One Slurm node with 4 x NVIDIA H200 NVL; the reward model trained on 2 x NVIDIA L40S | 4, 10.4 |
| Data | UltraFeedback binarized: 30,000 training pairs, 16,384 RL prompts, 1,621 held-out pairs, 1,629 held-out prompts | 7 |
| Reward model | Held-out pair accuracy 0.737 (95 % interval 0.716 to 0.758). Judge 1 reaches 0.800 on the same pairs | 9 |
| DPO | Held-out accuracy 0.700. Win rate against the base model under judge 1: 0.558 (0.542 to 0.575) | 9, 11.1 |
| Best policy | REINFORCE++, 256 answers per step: win rate 0.652 (0.635 to 0.668) under judge 1, 0.707 under judge 2 | 11.1 |
| Other RL policies | REINFORCE++ 0.634, PPO 0.622, async REINFORCE++ 0.626 under judge 1. PPO is best under judge 2 (0.764) | 11.1 |
| Reward hacking checks | No length gain: RL answers are shorter. Our RM gives higher win rates (0.83 to 0.90) than the judges | 11.3 |
| Throughput | Upstream OpenRLHF: 7.7 answers/s, CPU-bound. With our small patch: 68.9 (PPO) and 106.6 (async) answers/s. REINFORCE++: 78 to 108 answers/s at 1,024 to 4,096 answers per step | 10.2, 10.3 |
| GPU use | Mean per GPU during the RL steps: 23 to 34 % upstream, 52 to 55 % patched (hybrid engine). Async run: 84 to 87 % on its 2 training GPUs | 10.3, 10.4 |
| Tests | `pytest reinforcement_learning/openrlhf`: 44 passed | 14 |


### 1.2 Quick reference

All upstream links point to commit `83b31ec`. The tests run each named upstream function on the same input as our function.

| Part | Upstream lines | Our code and its test |
|---|---|---|
| Bradley-Terry loss of the reward model | [`loss.py:301-313`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/loss.py#L301-L313) | `reference.bradley_terry_loss`, `test_reference.py` |
| Reward model: linear head, last-token score, normalization | [`model.py:164-238`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/model.py#L164-L238) | [`stage_hf.py`](stage_hf.py) checks the staged copy against this class |
| DPO, cDPO, IPO loss | [`loss.py:329-364`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/loss.py#L329-L364) | `reference.dpo_loss` |
| KL estimators k1, k2, k3 | [`utils.py:69-128`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/utils.py#L69-L128) | `reference.kl_k1`, `kl_k2`, `kl_k3` |
| KL in the token reward | [`utils.py:131-159`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/utils.py#L131-L159) | `reference.token_rewards` |
| Advantages of all estimators, whitening | [`experience_maker.py:248-357`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/experience_maker.py#L248-L357) | `reference.reinforce_pp_advantages`, `reference.gae` |
| PPO clipped loss, IS correction | [`loss.py:185-245`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/models/loss.py#L185-L245) | `reference.ppo_clip_loss` |
| One global step: generate, experience, fit, weight sync | [`ppo_trainer.py:213-248`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer.py#L213-L248) | The `timing/*` values of section 10 |
| Weight sync to vLLM (CUDA IPC or NCCL) | [`ppo_actor.py:155-170`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/ppo_actor.py#L155-L170) | The `timing/broadcast` value of section 10 |
| Asynchronous trainer | [`ppo_trainer_async.py`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py) | The `rl_async` run |

### 1.3 Source rule

Each number of our runs comes from a file in [`results/`](results/), a test or a named Slurm job.
Numbers of the papers carry their table, figure or equation. Numbers of the upstream code carry the file and line.

## 2. Terms

| Term | Meaning in this lesson |
|---|---|
| Policy | The language model that RL or DPO trains. Start: `Qwen/Qwen2.5-0.5B-Instruct`. OpenRLHF calls it "actor" |
| Base model | The start policy, unchanged. It is also the reference model of the KL term |
| Reward model (RM) | Our Bradley-Terry model: the base model plus a linear head that gives one score per answer |
| Judge | A public reward model that no training stage used. Judge 1: Skywork-Reward-V2-Qwen3-1.7B. Judge 2: OpenAssistant DeBERTa-v3-large-v2 |
| Rollout | One answer that vLLM generates for one prompt during RL |
| Global step | One batch of 1,024 rollouts plus the training on it. The first H200 run used 256 (section 10) |
| Hybrid engine | All models and the vLLM engines share all 4 GPUs and take turns (`--train.colocate_all`) |
| Async | Generation and training run at the same time on separate GPUs (`--train.async_enable`) |
| KL to base | $`\sum_t \log\pi(y_t) - \log\pi_{base}(y_t)`$ on answers sampled from the policy: an estimate of $`KL(\pi \Vert \pi_{base})`$ per answer, in nats |
| Win rate | Share of prompt-and-sample meetings in which a judge scores the policy answer above the base answer; a tie counts 0.5 |

## 3. Core Architecture

```mermaid
flowchart LR
  D["UltraFeedback binarized<br/>30,000 train pairs<br/>16,384 RL prompts<br/>1,621 test pairs, 1,629 test prompts"] --> RM["prefs: reward model<br/>Bradley-Terry, GPUs 0-1"]
  D --> DPO["prefs: DPO, beta 0.1<br/>GPUs 2-3"]
  RM --> R1["rl_reinforce<br/>REINFORCE++, hybrid engine<br/>4 GPUs"]
  RM --> R2["rl_ppo<br/>PPO + critic (GAE), hybrid engine<br/>4 GPUs"]
  RM --> R3["rl_async<br/>REINFORCE++, async<br/>2 GPUs train, 2 GPUs vLLM"]
  DPO --> E["eval: 1,629 held-out prompts x 2 samples<br/>6 policies on 4 GPUs"]
  R1 --> E
  R2 --> E
  R3 --> E
  E --> J["scores: judge 1, judge 2, our RM,<br/>KL to base, length"]
  J --> REP["report.py: win rates with<br/>cluster-bootstrap intervals"]
```

One RL global step on the hybrid engine (OpenRLHF code at commit `83b31ec`; the digest lists the lines):

```mermaid
sequenceDiagram
  participant C as PPOTrainer (Ray, single controller)
  participant V as 4 vLLM engines (0.2 GPU each)
  participant M as policy, reference, RM, critic (DeepSpeed ZeRO-3, 0.2 GPU each)
  C->>V: wake_up, generate 1,024 answers, sleep
  C->>M: reload, forward: log-probs, reference log-probs, rewards, values
  C->>C: KL in the reward, advantages, whitening
  C->>M: fit (8 optimizer steps of 128 answers), offload
  C->>V: wake_up(weights), weights over CUDA IPC, 512 MiB chunks
```

The REINFORCE++ advantage (Hu et al., arXiv 2501.03262, eq. 4 and eq. 5), with the KL estimate k1 per token:

```math
A_{q,o_t} = r(o, q) - \beta \sum_{i=t}^{T} \log\frac{\pi_{\theta_{old}}(o_i \mid q, o_{<i})}{\pi_{ref}(o_i \mid q, o_{<i})},
\qquad
A^{norm}_{q,o_t} = \frac{A_{q,o_t} - \operatorname{mean}_{batch}(A)}{\operatorname{std}_{batch}(A)}
```

PPO replaces the return-to-go with GAE and a critic. The critic starts from our reward model.

## 4. Prerequisites

| Item | Value |
|---|---|
| GPUs | One node with 4 GPUs of 48 GB or more and an NVIDIA driver for CUDA 13.0 (580 or newer). Full run: the reward model on 2 of 4 x NVIDIA L40S (job 26185727). DPO and `reinforce_b256` on 4 x NVIDIA H200 NVL (job 26185862). All other stages on 4 x H200 NVL (jobs 26188126 and 26189017). Smoke runs: 4 x H200 NVL and 4 x L40S |
| Python environment | uv environment from [`env/uv.lock`](env/uv.lock): 305 package entries, 296 installed. Main pins: CPython 3.12, torch 2.14.0+cu130, vLLM 0.34.0, DeepSpeed 0.20.1, transformers 5.22.2, Ray 2.59.0. Package list: [`env/venv_freeze.txt`](env/venv_freeze.txt) |
| CUDA compiler | DeepSpeed builds its FusedAdam op one time. A pixi environment holds the CUDA 13.0 compiler and headers: [`env/toolenv.pixi.toml`](env/toolenv.pixi.toml) and its lock file |
| Upstream source | `third_party/OpenRLHF` at commit `83b31ec` (OpenRLHF 0.12.0), a plain clone. The install script copies it with `git archive` |
| Models and data | Public, not gated. [`fetch.py`](fetch.py) pins each commit and checks each license tag (section 16) |
| Internet in the job | Yes. transformers asks the Hub for the FlashAttention 2 kernel version (section 13) |
| Disk | About 64 GB under `$IMV_DATA/openrlhf` after the full run. Venv: 15 GB. Models and data: 11 GB. CUDA compiler: 2.8 GB. Full run: 28 GB. The RL checkpoints take 23 GB of the run; they serve only a restart |

## 5. Quickstart

```bash
# from the repository root
bash reinforcement_learning/openrlhf/install_env.sh          # one time: venv, CUDA compiler, FusedAdam, models, data

# tests of our code (CPU, about 2 min)
OPENRLHF_ROOT=${OPENRLHF_ROOT:-$IMV_DATA/openrlhf}
env -u PYTHONPATH PYTHONNOUSERSITE=1 $OPENRLHF_ROOT/venv/bin/python -m pytest -q reinforcement_learning/openrlhf

# GPU: a smoke run of every stage, then the full run
tools/submit.sh --time=0-02:00:00 --export=ALL,SMOKE=1,RUN=smoke slurms/openrlhf_pipeline.sh
tools/submit.sh slurms/openrlhf_pipeline.sh

# after the full run: the Hub folders and the Kaggle notebook
env -u PYTHONPATH PYTHONNOUSERSITE=1 $OPENRLHF_ROOT/venv/bin/python reinforcement_learning/openrlhf/stage_hf.py \
    --run $OPENRLHF_ROOT/runs/main --out $IMV_DATA/hf_staging
env -u PYTHONPATH PYTHONNOUSERSITE=1 $OPENRLHF_ROOT/venv/bin/python reinforcement_learning/openrlhf/kaggle/build_kaggle.py
```

`tools/submit.sh` picks the partition from the `# imv-gpu: default` line of the Slurm script.
A stage skips its work when its output exists. Delete the output folder to run a stage again.

## 6. API/Interface

| File | Role | Main inputs and outputs |
|---|---|---|
| [`install_env.sh`](install_env.sh) | Builds everything under `$OPENRLHF_ROOT` | `src/`, `venv/`, `toolenv/`, `torch_extensions/`, `hf_home/`, `data/` |
| [`fetch.py`](fetch.py) | Downloads the pinned models, the data set and the kernel | `hf_home/`, `pins.json` |
| [`prepare_data.py`](prepare_data.py) | Cuts the data set: strict pairs, disjoint prompts, length limits | `data/*.jsonl`, `data/data_card.json` |
| [`../../slurms/openrlhf_pipeline.sh`](../../slurms/openrlhf_pipeline.sh) | Stages `check prefs rl_reinforce rl_ppo rl_async eval report` | `$OPENRLHF_ROOT/runs/$RUN/` |
| [`generate.py`](generate.py) | vLLM sampling on the held-out prompts: n = 2, temperature 1, top-p 1, 512 new tokens | `eval/gen_<policy>.jsonl`, `.stats.json` |
| [`score.py`](score.py) | `responses`: 3 reward models, KL to base, length; `pairs`: held-out pair accuracy | `eval/score_<policy>.jsonl`, `eval/pairs_test_scores.jsonl` |
| [`stats.py`](stats.py) | Win rate, cluster bootstrap over prompts, length matching, pair accuracy | |
| [`report.py`](report.py) | TensorBoard scalars, stage times, GPU use, evaluation | [`results/summary.json`](results/summary.json), [`results/tables.md`](results/tables.md), figures |
| [`chat.py`](chat.py) | Prompt and reward-model text formats, copied from OpenRLHF | |
| [`reference.py`](reference.py) | Bradley-Terry, DPO, cDPO, IPO, k1/k2/k3, REINFORCE++ and GAE advantages, PPO loss in plain PyTorch | |
| [`upstream.py`](upstream.py) | Loads named OpenRLHF functions from the source with `ast`, without DeepSpeed, Ray or vLLM | |
| [`stage_hf.py`](stage_hf.py) | Hub folders of the best policy and of the reward model | `$IMV_DATA/hf_staging/qwen2.5-0.5b-{rlhf,rm}-openrlhf/` |
| [`kaggle/build_kaggle.py`](kaggle/build_kaggle.py) | Builds the Kaggle notebook | [`kaggle/qwen_rlhf_openrlhf.ipynb`](kaggle/qwen_rlhf_openrlhf.ipynb) |
| [`patches/`](patches/) | Our one patch of OpenRLHF: the tokenizer goes to each vLLM engine once (section 13, row 13) | `install_env.sh` applies it to `src/` |

Settings of the Slurm script: `STAGES`, `RUN` (default `main`), `SMOKE=1` (256 pairs, 2 RL steps, 16 test prompts), `OPENRLHF_ROOT`.
`STAGES="sweep report"` runs the batch-size sweep of section 10.3.

## 7. Data

| Item | Value | Source |
|---|---|---|
| Data set | `HuggingFaceH4/ultrafeedback_binarized`, commit `3949bf5`, MIT; 61,135 train and 2,000 test pairs | `data/data_card.json` |
| Pair filter | Strict preference (`score_chosen > score_rejected`), different answers, chosen answer not empty, chat-template length up to 1,024 tokens | [`prepare_data.py`](prepare_data.py) |
| Training pairs | 30,000 pairs from `train_prefs`, shuffled with seed 0 | RM and DPO |
| RL prompts | 16,384 other prompts of `train_prefs`, up to 256 tokens, no overlap with the 30,000 pairs. The first 8,192 are the RL prompts of the first H200 run | REINFORCE++ and PPO |
| Held-out pairs | 1,621 pairs of `test_prefs`. The script drops the 3 test prompts that also occur in `train_prefs` | RM accuracy, DPO accuracy |
| Held-out prompts | 1,629 prompts of `test_prefs`: each prompt of up to 256 tokens that does not occur in `train_prefs`. The order comes from seed 1. The first 512 are the held-out prompts of the first data cut | Evaluation of all policies |

## 8. Evaluation protocol

We fixed this protocol before the full run. We did not change it after we saw a number.
We made one change before the first evaluation of the full run. To use more of the GPUs, we went from 512 to 1,629 prompts (section 10).

| Rule | Value |
|---|---|
| Prompts | The 1,629 held-out prompts. No training stage saw them |
| Answers | vLLM, 2 samples per prompt, temperature 1.0, top-p 1.0, 512 new tokens or fewer, seed 1234. Each policy gets the same settings |
| Meetings | Sample k of a policy meets sample k of the base model on the same prompt: 3,258 meetings per policy |
| Judges | Judge 1: Skywork-Reward-V2-Qwen3-1.7B with its chat template, without the BOS token (as its card says). Judge 2: OpenAssistant DeBERTa-v3-large-v2, question and answer, 512 tokens. Also our RM |
| Win rate | Win 1, tie 0.5, loss 0, mean over the meetings |
| Interval | 95 % percentile interval of a cluster bootstrap over prompts, 2,000 resamples, seed 0. The 2 samples of a prompt stay together |
| Length check | Win rate under judge 1 on similar-length meetings only. In such a meeting, the token ratio of the two answers is 1.25 or less |
| KL to base | Mean of $`\sum_t \log\pi(y_t) - \log\pi_{base}(y_t)`$ over the policy samples. Teacher forcing, bf16 weights, float32 log-softmax |
| Best policy | The highest win rate against the base model under judge 1. Only this policy goes to the Hub |
| Reward hacking signal | A win under our RM without a win under the judges. Or a win that goes away in the length check |

## 9. Results: reward model and DPO

Both runs train one epoch on the 30,000 training pairs: 234 optimizer steps of 128 pairs. An answer has 1,024 tokens or fewer.
The reward model uses the learning rate 9e-6. DPO uses 5e-7 and beta 0.1.
"First 10" and "last 10" are means over the first and the last 10 optimizer steps (TensorBoard of each run).

| Run | Job and GPUs | Training time | Loss, first 10 to last 10 | Training pair accuracy, first 10 to last 10 | Held-out accuracy, 1,621 pairs (OpenRLHF eval) |
|---|---|---:|---|---|---:|
| Reward model | 26185727, 2 x L40S | 16.1 min | 0.676 to 0.570 | 0.548 to 0.703 | 0.735 |
| DPO | 26185862, 4 x H200 NVL | 6.1 min | 0.694 to 0.611 | 0.463 to 0.678 | 0.700 |

The reward model learns a margin. Its score of the chosen answer goes from 0.21 to 1.85, of the rejected answer from 0.15 to 0.91.
OpenRLHF keeps the score mean (1.40) and std (1.32) of the held-out answers in `config.json` of the reward model.
With `--reward.normalize_enable`, the RL stages use these two values to normalize the reward (`launcher.py:164`, `model.py:237-238`).
The implicit DPO reward $`\beta \log(\pi/\pi_{ref})`$ goes down for both answers: chosen 0.00 to -0.27, rejected -0.01 to -0.68.
So DPO makes the margin larger mainly with a lower probability of the rejected answer.

The evaluation stage also scores the 1,621 held-out pairs with all three reward models (`score.py pairs`).
The interval is a 95 % percentile bootstrap over pairs, 2,000 resamples.

| Reward model | Held-out pair accuracy | 95 % interval |
|---|---:|---|
| Our reward model | 0.737 | 0.716 to 0.758 |
| Judge 1, Skywork-Reward-V2-Qwen3-1.7B | 0.800 | 0.781 to 0.819 |
| Judge 2, OpenAssistant DeBERTa-v3-large-v2 | 0.614 | 0.591 to 0.638 |

Judge 1 agrees with the UltraFeedback labels more often than our reward model. Judge 2 agrees less often.
So we take judge 1 as the main judge and judge 2 as a second opinion.

## 10. Results: RL training, throughput and GPU use

All RL runs start from the base model and use our reward model.
Each run trains on 2 episodes of its prompts, with the k1 KL estimate in the reward (coefficient 0.01).
The final runs use 1,024 answers per step and 8 optimizer steps of 128 answers.
`reinforce_b256` is the first H200 run: 256 answers per step on 8,192 prompts.
"Upstream" means OpenRLHF at `83b31ec` as is. "Patched" adds our patch of section 10.3.

### 10.1 Training curves

| Run | Job | Code | Reward of our RM, first 5 to last 5 steps | KL per token, last 5 | Answer length, first 5 to last 5 | Cut answers, last 5 |
|---|---|---|---|---:|---|---:|
| `reinforce_b256` | 26185862 | upstream | -0.52 to 0.69 | 0.071 | 310 to 252 | 8.9 % |
| `reinforce` | 26188126 | upstream | -0.36 to 0.80 | 0.064 | 292 to 251 | 7.3 % |
| `ppo` | 26188126 | patched | -0.38 to 1.02 | 0.089 | 291 to 275 | 7.4 % |
| `reinforce_async` | 26188126 | patched | -0.42 to 0.81 | 0.072 | 288 to 253 | 7.0 % |

![Reward, KL and answer length of the RL runs](results/rl_curves.png)

The reward of our RM goes up in all four runs. The answers get shorter, and fewer answers reach the 512-token limit.
PPO gets the highest reward and the highest KL. The policy-ratio clip was active for 0.16 % to 0.24 % of the tokens.
Per generated answer, `reinforce_b256` learns fastest (x axis of the figure). It updates the policy after each 256 answers, the other runs after each 1,024.
`vllm_kl` is the KL between vLLM and DeepSpeed log-probabilities of the same tokens: 0.0012 to 0.0014 in all runs.

### 10.2 Time split of one RL step

| Run | Code | Steps | Answers | Answers/s | Generated tokens/s | Generation | Experience | Training | Weight sync | Step |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `reinforce_b256` | upstream | 64 | 16,384 | 7.3 | 2,043 | 32.1 s (92 %) | 0.5 s (2 %) | 2.0 s (6 %) | 0.2 s | 34.8 s |
| `reinforce` | upstream | 32 | 32,768 | 7.7 | 2,082 | 126.5 s (96 %) | 1.6 s (1 %) | 4.1 s (3 %) | 0.2 s | 132.4 s |
| `ppo` | patched | 32 | 32,768 | 68.9 | 50,049 | 5.4 s (37 %) | 2.0 s (14 %) | 7.1 s (48 %) | 0.2 s | 14.7 s |
| `reinforce_async` | patched | 32 | 32,768 | 106.6 | 32,385 | 8.2 s | 2.8 s | 6.3 s | 0.1 s | 10.0 s |

The values are means over the steps of the `timing/*` values of OpenRLHF. "Answers/s" counts from the end of step 1 to the last step.
In the async run, generation and training overlap, so the phases add up to more than one step.
PPO trains a critic too, so its training phase is longer than that of REINFORCE++.

### 10.3 Batch size, a CPU bottleneck and our patch

The first H200 run (`reinforce_b256`) used 31 % of the GPU time on average. Generation took 92 % of each step.
We stopped the next run in PPO step 22 of 64. Then we changed two things: 1,024 answers per step and 16,384 RL prompts.
The throughput rose only 5 %, from 7.3 to 7.7 answers per second.
Generation took 0.47 s per prompt and engine at both sizes. That is 32.1 s for 64 prompts and 126.5 s for 256 prompts.

The node showed the cause. Each of the 4 `RolloutRayActor` processes used 100 % of one CPU core.
At the same time, three of the four GPUs showed 0 % use. One `top` and `nvidia-smi` sample of job 26188126 shows this.
A py-spy profile of one such process (15 s) put 87 % of the samples in Ray `deserialize_objects`.
OpenRLHF sends the tokenizer with each prompt ([`samples_generator.py:230-239`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_utils/samples_generator.py#L230-L239)). The engine gets it as an argument ([`vllm_engine.py:182-205`](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ray/vllm_engine.py#L182-L205)).
The pickled Qwen tokenizer has 10.3 MB, and one `pickle.loads` of it takes 0.73 s on a login CPU.
So each engine unpickles one tokenizer per prompt, and the GPU waits.

Our patch [`patches/0001-send-tokenizer-to-each-engine-once.patch`](patches/0001-send-tokenizer-to-each-engine-once.patch) sends the tokenizer to each engine one time.
The computation does not change: the same tokenizer encodes the same prompts.
We applied it to the run copy of OpenRLHF while `reinforce` ran, so `ppo` and `reinforce_async` used it.
Both start from the same model and the same first prompts, so their first steps compare directly:

| Run | Code | Generation, step 1 | Whole step 1 |
|---|---|---:|---:|
| `reinforce` | upstream | 125.5 s | 133.2 s |
| `ppo` | patched | 7.1 s | 19.3 s |

| Run | Code | Answers/s | Mean GPU use, GPU 0 to 3 | GPU memory, mean and peak, GiB of 140 |
|---|---|---:|---|---|
| `reinforce_b256` | upstream | 7.3 | 31, 32, 32, 31 % | 69.6 and 79.5 on each GPU |
| `reinforce` | upstream | 7.7 | 25, 26, 23, 26 % | 75.0 and 134.7 on each GPU |
| `ppo` | patched | 68.9 | 44, 44, 44, 45 % | 35.2 and 82.9 on each GPU |
| `reinforce_async` | patched | 106.6 | 72, 69, 38, 38 % | GPUs 0-1: 52 and 84; GPUs 2-3: 101 and 114 |

A larger batch helps again once the patch is in. Job 26189017 ran patched REINFORCE++ on the hybrid engine, 4 steps at each size.
"During the steps" means from the end of step 1 to the end of step 4 (`gpu_use_rl_steps` in `summary.json`).

| Answers per step | Answers/s | Generated tokens/s | Step | Mean GPU use during the steps, GPU 0 to 3 | GPU memory during the steps, mean and peak, GiB of 140 |
|---:|---:|---:|---:|---|---|
| 1,024 | 78.4 | 50,007 | 13.5 s | 36, 46, 55, 40 % (4 samples only) | 57 and 80 |
| 2,048 | 96.3 | 61,837 | 21.8 s | 66, 63, 67, 55 % | 52 and 106 |
| 4,096 | 107.5 | 68,966 | 38.3 s | 64, 70, 62, 68 % | 51 and 80 |

From 1,024 to 4,096 answers per step, the throughput rises by 37 %. Each doubling gives less: 23 %, then 12 %.
One cause is a vLLM limit: each engine decodes at most 128 sequences at a time.
OpenRLHF starts `AsyncLLMEngine` and has no flag for `max_num_seqs`. So vLLM 0.34.0 uses its fallback of 128
(`vllm/config/scheduler.py:42`, `vllm/engine/arg_utils.py:3214-3218`). The rest of a large batch waits in the queue.
The final runs keep 1,024 answers per step: that gives 32 policy updates per run. With 4,096 there would be only 8.
The peak memory reaches 57 to 76 % of the GPU. The mean stays near 37 %, because sleep mode frees the vLLM memory during training.

GPU use during the steps of the final runs, from the same samples:

| Run | Code | Mean GPU use during the steps, GPU 0 to 3 | GPU memory during the steps, mean and peak, GiB |
|---|---|---|---|
| `reinforce_b256` | upstream | 33, 34, 34, 32 % | 75 and 79 |
| `reinforce` | upstream | 26, 27, 23, 26 % | 77 and 135 |
| `ppo` | patched | 53, 52, 54, 55 % | 41 and 83 |
| `reinforce_async` | patched | 87, 84, 44, 44 % | GPUs 0-1: 62 and 84; GPUs 2-3: 113 and 114 |

The memory values need care. In the hybrid engine, `--vllm.gpu_memory_utilization 0.5` reserves 70 GiB per GPU for vLLM.
Sleep mode frees this memory during training. So the memory use says little about the work.
The peak of 134.7 GiB in `reinforce` is one sample, at 19:47:32. All other samples of that run stay at 82 GiB or less.
The stage means also include the start: Ray, the 4 engines and the models need about 2 min.
In the async run, GPUs 0-1 train and GPUs 2-3 generate. Each pair waits for the other part of the time.

### 10.4 GPU use of each stage

`nvidia-smi` sampled each GPU every 10 s (`gpu_monitor_<job>.csv` in the run folder). The table gives the mean over each stage.

| Stage | Job | GPUs | Wall time | Mean GPU use, GPU 0 / 1 / 2 / 3 |
|---|---|---|---:|---|
| `prefs`: DPO alone on 4 GPUs | 26185862 | 4 x H200 NVL | 7.7 min | 45 / 46 / 44 / 44 % |
| `rl_reinforce_b256` | 26185862 | 4 x H200 NVL | 40.0 min | 31 / 32 / 32 / 31 % |
| `rl_reinforce` (upstream) | 26188126 | 4 x H200 NVL | 72.5 min | 25 / 26 / 23 / 26 % |
| `rl_ppo` (patched) | 26188126 | 4 x H200 NVL | 9.8 min | 44 / 44 / 44 / 45 % |
| `rl_async` (patched) | 26188126 | 4 x H200 NVL | 6.3 min | 72 / 69 / 38 / 38 % |
| `eval`: 6 policies, then 7 scoring processes | 26188126 | 4 x H200 NVL | 4.5 min | 58 / 65 / 54 / 32 % |

The reward model trained in job 26185727 on 2 x L40S while DPO ran on the other 2 GPUs. Slurm stopped that job later (section 13, row 11).

## 11. Results: held-out evaluation

### 11.1 Win rates against the base model

Each policy meets the base model 3,258 times: 1,629 prompts, 2 samples. The interval is the 95 % cluster-bootstrap interval.

| Policy | Judge 1 | Judge 2 | Our RM | Judge 1, similar length only | Similar-length meetings |
|---|---|---|---|---|---:|
| DPO | 0.558 (0.542 to 0.575) | 0.576 (0.559 to 0.592) | 0.600 (0.583 to 0.616) | 0.571 (0.550 to 0.592) | 1,853 |
| REINFORCE++ | 0.634 (0.617 to 0.649) | 0.705 (0.691 to 0.721) | 0.850 (0.837 to 0.862) | 0.622 (0.598 to 0.647) | 1,277 |
| PPO | 0.622 (0.605 to 0.640) | 0.764 (0.749 to 0.779) | 0.899 (0.888 to 0.909) | 0.656 (0.628 to 0.682) | 1,168 |
| REINFORCE++, async | 0.626 (0.609 to 0.642) | 0.719 (0.703 to 0.734) | 0.861 (0.849 to 0.873) | 0.616 (0.591 to 0.641) | 1,301 |
| REINFORCE++, batch 256 | 0.652 (0.635 to 0.668) | 0.707 (0.692 to 0.722) | 0.833 (0.820 to 0.846) | 0.645 (0.619 to 0.669) | 1,255 |

![Win rates against the base model](results/win_rates.png)

All five policies beat the base model under both judges; no interval includes 0.5.
The four RL policies beat DPO under both judges. Their intervals under judge 1 overlap.
By the rule of section 8, `reinforce_b256` is the best policy (0.652 under judge 1). It goes to the Hub.
Under judge 2, PPO is the best (0.764).
A tie means equal scores. Most ties are identical answers: 205 of the 214 ties of `reinforce_b256`.

### 11.2 Scores, length and KL to the base model

| Policy | Judge 1 mean score | Judge 2 mean | Our RM mean | Length (tokens) | Cut at 512 tokens | KL to base, nats per answer |
|---|---:|---:|---:|---:|---:|---|
| Base | -4.85 | -0.80 | 0.78 | 291 | 31.4 % | 0 |
| DPO | -4.40 | -0.55 | 1.05 | 314 | 34.6 % | 2.1 (2.0 to 2.2) |
| REINFORCE++ | -3.66 | 0.03 | 2.46 | 245 | 6.6 % | 16.1 (15.6 to 16.7) |
| PPO | -3.76 | 0.27 | 2.82 | 269 | 5.1 % | 24.9 (24.3 to 25.6) |
| REINFORCE++, async | -3.72 | 0.08 | 2.50 | 248 | 6.0 % | 19.2 (18.5 to 19.8) |
| REINFORCE++, batch 256 | -3.49 | 0.04 | 2.36 | 231 | 5.9 % | 16.1 (15.6 to 16.7) |

The KL per answer agrees with the training logs: 0.064 nats per token x 250 tokens is 16 nats.
DPO moves the least (2.1 nats) and writes longer answers.

### 11.3 Checks for reward hacking

| Check | Result |
|---|---|
| Our RM against the judges | Our RM gives the RL policies win rates of 0.83 to 0.90. The judges give 0.62 to 0.76. The policies learned some preferences of our RM that the judges do not share |
| PPO | The highest win rate under our RM (0.899) and the highest KL (24.9 nats). Under judge 1 it is not better than REINFORCE++. This is the first sign of over-optimization |
| Length | The RL answers are shorter than the base answers, not longer. Under judge 1, the win rates on similar-length meetings stay inside the intervals of all meetings |
| Cut answers | 31 % of the base answers reach the 512-token limit; 5 to 7 % of the RL answers do. A shorter, complete answer explains part of the win |
| Samples | Below: two answers of `reinforce_b256` and the base model to the same prompts (sample 0, judge 1 scores) |

Prompt: `Predict the weather in Seoul, South Korea tomorrow.`
The base answer says that it has no weather data (judge 1: -7.56).
The policy answer invents a forecast (judge 1: 1.61). It says: `Expect sunshine, clear skies, and temperature ranges from approximately 22°C to 29°C`.
Judge 1 rewards the invented forecast. A judge model can reward a confident false answer.

Prompt: `Q: In a molecular compound, electrons are shared between atoms in which type of bond?`
The base model answers "covalent bonding" (judge 1: 4.06). The policy answers "ionic bonds" (judge 1: -11.25).
Our RM gives both answers the same score (2.70 and 2.69). Our RM does not check facts.



### 11.4 Paper against ours

We read both papers in full. The table names what this lesson checks and what it does not check.

| Paper statement | Source | This lesson |
|---|---|---|
| REINFORCE++ advantage: return-to-go of the token rewards with the KL term inside, then normalization over the global batch | arXiv 2501.03262, eq. 4 and eq. 5 | Checked: `reference.reinforce_pp_advantages` equals the OpenRLHF experience maker on hand batches (`test_reference.py`) |
| REINFORCE++-baseline: group mean first, then global normalization; KL as a separate k2 loss | eq. 6 to eq. 8 | Group mean and normalization checked. OpenRLHF uses k1 in the reward by default; the k2 loss needs `--algo.kl.use_loss --algo.kl.estimator k2` |
| GRPO normalizes with the local std and fails for groups with equal rewards | Section 2.2 | Not run. The `group_norm` code gives 0 to such groups (experience_maker.py:283-290) |
| Llama-3-8B experiments against GRPO, RLOO and ReMax; AIME overfit test (GRPO 95.0 train, 0.0 test) | Section 4, Table 2 | Not reproduced: other model, data and task |
| OpenRLHF is 1.22x to 1.68x faster than verl and 3.6x faster than DeepSpeed-Chat for PPO | arXiv 2405.11143, Table 1, Section 4.1 | Not reproduced. We measure only the time split of one OpenRLHF step (section 10) |
| Two roles: the vLLM rollout engine and the DeepSpeed engine; Ray schedules both, colocated or not | Section 3.1, Fig. 1 | Both modes ran: hybrid engine and async |

## 12. Industry practice

This section states practice as we know it from public documentation. The lesson itself ran on one Slurm node only.

| Topic | Practice | In this lesson |
|---|---|---|
| Ray on Slurm | The job script starts one Ray head with `srun` and one Ray worker on each other node. Ray 2.49 and later also have `ray symmetric-run`. Ray docs: <https://docs.ray.io/en/latest/cluster/vms/user-guides/community/slurm.html> | One node: `ray start --head` per RL stage, `ray stop` after it, a per-job temp folder and auth token |
| Ray on Kubernetes | The KubeRay operator adds the resources `RayCluster`, `RayJob` and `RayService`. A `RayJob` makes a cluster, sends the job and can delete the cluster at the end. Docs: <https://docs.ray.io/en/latest/cluster/kubernetes/index.html> | Not used |
| Ray security | Ray 2.59 turns on token authentication for local clusters, Ray 2.61 for all clusters. The token file is `~/.ray/auth_token` or `RAY_AUTH_TOKEN_PATH`. Docs: <https://docs.ray.io/en/latest/ray-security/token-auth.html> | One random token per job, file mode 600, never printed |
| Colocation | Hybrid engine: no idle GPUs, but phases run in series and sleep/wake copies cost time. Separate pools: phases overlap, the generator can run one step ahead | Both measured: section 10 |
| Off-policy data | Async rollouts come from older weights; vLLM and the trainer also differ in numerics. Correct with importance weights (TIS) or masks | `--algo.advantage.is_correction_level token --algo.advantage.is_correction_mode clip`; we log `vllm_kl` |
| Checkpoints | Keep the DeepSpeed state for a restart (optimizer, data loader position) and a Hugging Face export for use. Keep a bounded number | `--ckpt.save_steps 8 --ckpt.max_num 1`; after a preemption, the RL stage resumes with `--ckpt.load_enable` (section 13, row 11) |
| Monitoring | Log reward, KL, length, clip ratio, entropy and the time of each phase per step; sample GPU use | TensorBoard per run, `nvidia-smi` every 10 s, `timing/*` of OpenRLHF |
| Large task arguments | Ray stores and fetches a copy of an argument for each task. The docs advise one `ray.put()` and a reference. Docs: <https://docs.ray.io/en/latest/ray-core/patterns/pass-large-arg-by-value.html> | Our patch goes one step further: each engine keeps the tokenizer, so no call carries it (section 10.3) |
| Profiling | When GPU use is low, look at the CPU side: `top` on the node, `py-spy` on the busy process | This found the CPU bottleneck of the rollouts (section 10.3) |
| Data governance | Record source, commit, license, filters and hashes of each data file; keep evaluation prompts disjoint from training prompts | [`prepare_data.py`](prepare_data.py) writes `data_card.json` with SHA-256 values; the script drops test prompts that also occur in train |
| RM governance | Version the reward model like code; report its held-out accuracy; keep its normalization statistics with it | RM accuracy on 1,621 held-out pairs; OpenRLHF stores the RM mean and std in `config.json` |
| Reward-hacking checks | Judge the policy with reward models that the training did not use; watch length growth and KL; read samples | Two judges, a length-matched win rate, KL to base, example answers |

## 13. What failed

Each row is a failure that we saw in this task, with the diagnosis and the fix.

| # | Symptom | Diagnosis | Fix |
|---|---|---|---|
| 1 | The FusedAdam build of DeepSpeed stops: "CUDA compiler and CUDA toolkit headers are incompatible" | The pip wheel of `nvcc` was 13.5; torch 2.14.0+cu130 ships CUDA 13.0 headers | A pixi environment with `cuda-nvcc` 13.0 and `gcc` 13 ([`env/toolenv.pixi.toml`](env/toolenv.pixi.toml)) as `CUDA_HOME` |
| 2 | The next build stops: `cusparse.h` not found | The headers of the CUDA math libraries are separate conda packages, under `targets/x86_64-linux/include` | The `libcusparse-dev`, `libcublas-dev`, `libcusolver-dev`, `libcurand-dev` packages and `CPATH` |
| 3 | `get_kernel` refuses the download on the login machine | Its GPU (compute capability 7.0) is older than the kernel builds; CUDA 13 does not support it | `check_arch=False` for the download only ([`fetch.py`](fetch.py)); no GPU work on that machine |
| 4 | With `HF_HUB_OFFLINE=1` the model load fails: kernel version 4 "is not available in the local cache" | transformers asks the Hub which commit is version 4 of `kernels-community/flash-attn2` | The jobs run online; models and data still load from local folders |
| 5 | `datasets.load_dataset(..., revision=SHA)` fails offline | The resolution of a pinned revision needs the Hub | [`prepare_data.py`](prepare_data.py) runs online, one time |
| 6 | Smoke job 26184626: the Ray client stops with "InvalidAuthToken" | Ray 2.59 turns on token authentication when a token file exists in the home folder. `ray start` found it; the client in the job did not | Each job writes a new token (mode 600) and sets `RAY_AUTH_MODE=token` and `RAY_AUTH_TOKEN_PATH` for both sides |
| 7 | Smoke job 26184626: vLLM stops at start, "cannot find -lcudart" in a FlashInfer JIT build | vLLM 0.34 samples with FlashInfer; FlashInfer links against `$CUDA_HOME/lib64`, which the pixi environment does not have | `VLLM_USE_FLASHINFER_SAMPLER=0`: the PyTorch sampler. Our settings use no top-k and top-p 1 |
| 8 | Smoke job 26184879 and the full runs waited for an H200 node. The estimated start of the first full run was 5.5 h later | All H200 nodes of the site were busy | `scontrol update` moved the waiting jobs to a general GPU partition. Smoke 26184879 and the full run 26185727 ran on 4 x NVIDIA L40S. Run 26185130 (row 10) ran on 4 x A100-PCIE-40GB. That partition stops jobs for others (row 11) |
| 9 | Smoke job 26184879: the RL stages stop at start: "Gradient accumulation steps: 0 has to be greater than 0" | DeepSpeed divides `--train.batch_size` by `--train.micro_batch_size` x GPUs. The smoke size 16 / (8 x 4) gave 0. The reward model group also builds this configuration | Smoke size 32. The full run uses 128 / (16 x 4) = 2 |
| 10 | Full run 26185130: in RL step 1, OpenRLHF warned "Prompt length (888) exceeds max_prompt_length (512)". Our data cut allows 256 prompt tokens | A bug in our [`prepare_data.py`](prepare_data.py). In transformers 5, `len(apply_chat_template(..., tokenize=True))` is 2, the number of keys of the returned dict. So no length limit worked: 1,774 of 8,192 RL prompts had more than 256 tokens, 661 more than 512 | We stopped the run after the preference stage (26 min) and one RL step. The new function `chat_tokens` counts the tokens of the text, and a test checks it. The new data cut has 1,621 held-out pairs (before: 1,716). Run 26185727 starts again from the new data |
| 11 | Full runs 26185727 and 26185862: Slurm stopped the job three times, after 23, 7 and 10 min. Each time it put the job back in the queue (`sacct` state PREEMPTED) | The general GPU partition lets jobs of higher priority take a node back. The first script started every stage from zero after such a restart | The script now keeps a finished reward model or DPO model. A lone RM or DPO run gets all 4 GPUs. An RL stage resumes from its last checkpoint (`--ckpt.load_enable`). `report.py` keeps the last value of a step that a resumed run logs again. After the third stop we moved job 26185862 back to the H200 partition, which has no preemption |
| 12 | Run 26185862 on 4 x H200 NVL, RL stages: mean GPU use was 31 % per GPU. Memory use was at most 80 of 140 GiB. Generation took 92 % of each step | 256 answers per step give each of the 4 vLLM engines only 64 answers at once. For a 0.5B model, this leaves most of an H200 idle. The memory is mostly the vLLM reservation: 0.5 x 140 GiB = 70 GiB, measured mean 69.6 GiB | We stopped the job in PPO step 22 of 64 and kept both runs as the "before" (`rl_reinforce_b256`, `rl_ppo_b256_partial`). Job 26188126 uses 1,024 answers per step, 16,384 RL prompts and 1,629 evaluation prompts. Section 10.3 compares the two settings |
| 13 | Job 26188126, `reinforce` with 1,024 answers per step: 7.7 answers/s, only 5 % more than with 256. Mean GPU use 25 % | The vLLM engine processes are CPU-bound. OpenRLHF sends the 10.3 MB tokenizer with each prompt. Each engine unpickles it each time. py-spy: 87 % of the samples in Ray deserialization | Our patch sends the tokenizer to each engine one time. `ppo` and `reinforce_async` ran with it. Generation of step 1 took 7.1 s instead of 125.5 s (section 10.3) |

## 14. Verification

| Check | Command or file | Result |
|---|---|---|
| Our patch | `test_patches_apply_to_the_pinned_commit`: each file in `patches/` applies to a `git archive` of `83b31ec` | Pass |
| Our loss and advantage code against OpenRLHF | `pytest tests/test_reference.py`: Bradley-Terry, LogExp, DPO, cDPO, IPO, k1/k2/k3, `compute_reward`, 6 estimators, GAE, PPO loss on hand batches | Pass |
| KL estimators on sampled tokens | `test_kl_estimators_unbiased_for_sampled_tokens`: over 400,000 samples, the means of k1 and k3 are within 5 % of the true KL | Pass |
| Statistics | `pytest tests/test_stats.py`: win rate, ties, cluster bootstrap, length matching | Pass |
| Text formats | `test_reward_model_sees_the_same_text_in_training_and_in_rollouts`: the RM gets the same token sequence in training and in RL (Qwen tokenizer) | Pass |
| Kaggle builder | `pytest kaggle/tests` | Pass |
| All tests | `pytest reinforcement_learning/openrlhf` | 44 passed in 9 s to 2 min on CPU; the time depends on the file cache |
| Kaggle notebook, local | The built notebook on CPU with nbclient, with `USER=root LOGNAME=root` as on Kaggle | Pass on CPU with the staged Hub folders: 262 s as a normal user, 230 s with `USER=root LOGNAME=root`. All 11 values of part 1 match OpenRLHF. On 8 prompts (greedy), judge 1 prefers the policy 5 times |
| Staged reward model | [`stage_hf.py`](stage_hf.py): plain transformers against the OpenRLHF class, 16 sequences, float32 | Largest difference 0.0 |
| Public copy | `tools/public_export.py check` on every file of the lesson | 0 findings |
| Style | `ste_lint.py` on this README, the digest and the two model cards | 0 long, 0 passive, 0 filler |

## 15. What is from upstream and what is ours

| Part | Source |
|---|---|
| Training: reward model, DPO, PPO, REINFORCE++, Ray, vLLM, DeepSpeed | OpenRLHF 0.12.0 (commit `83b31ec`) from `$OPENRLHF_ROOT/src`, with one patch of ours (next row) |
| [`patches/0001-send-tokenizer-to-each-engine-once.patch`](patches/0001-send-tokenizer-to-each-engine-once.patch) | Ours: 12 new lines and 1 changed line in 2 upstream files. It changes no computation, only how the tokenizer gets to the vLLM engines |
| Slurm script, data cut, evaluation, statistics, report, Hub staging, Kaggle builder | Ours |
| `reference.py` | Ours, written from the papers; the tests compare it with OpenRLHF |
| `upstream.py` | Ours; it runs OpenRLHF source code unchanged |
| `chat.py` | Ours; it copies the text formats of OpenRLHF (lines named in the file) |

## 16. Licenses

| Item | License | Source of the license fact |
|---|---|---|
| Our code in this folder | Apache-2.0 | Repository `LICENSE` |
| OpenRLHF | Apache-2.0 | `third_party/OpenRLHF/LICENSE` |
| `Qwen/Qwen2.5-0.5B-Instruct` (base model, start of RM and policies) | Apache-2.0 | Hub card tag, checked by `fetch.py` |
| `HuggingFaceH4/ultrafeedback_binarized` (pairs and prompts) | MIT | Hub card tag, checked by `fetch.py` |
| `Skywork/Skywork-Reward-V2-Qwen3-1.7B` (judge 1) | Apache-2.0 | Hub card tag, checked by `fetch.py` |
| `OpenAssistant/reward-model-deberta-v3-large-v2` (judge 2) | MIT | Hub card tag, checked by `fetch.py` |
| `kernels-community/flash-attn2` (attention kernel at run time) | BSD-3-Clause | Hub card tag, checked by `fetch.py` |
| Our trained policy and reward model | Apache-2.0 (derived from the base model) | [`HF_MODEL_CARD.md`](HF_MODEL_CARD.md), [`HF_RM_CARD.md`](HF_RM_CARD.md) |

The preference labels of UltraFeedback come from GPT-4 ratings (Cui et al., 2023). Read the data set card before commercial use.

## 17. Sources

| Source | Reference |
|---|---|
| OpenRLHF paper | J. Hu et al., "OpenRLHF: An Easy-to-use, Scalable and High-performance RLHF Framework", [arXiv 2405.11143](https://arxiv.org/abs/2405.11143) v6 |
| REINFORCE++ paper | J. Hu, J. K. Liu, H. Xu, W. Shen, "REINFORCE++: Stabilizing Critic-Free Policy Optimization with Global Advantage Normalization", [arXiv 2501.03262](https://arxiv.org/abs/2501.03262) v9 |
| OpenRLHF code | <https://github.com/OpenRLHF/OpenRLHF/tree/83b31eca3a5cf17afb46263cb33d518f519cffb9>, docs <https://openrlhf.readthedocs.io/> |
| InstructGPT (RM loss, KL in the reward) | L. Ouyang et al., 2022, [arXiv 2203.02155](https://arxiv.org/abs/2203.02155) |
| PPO, GAE | J. Schulman et al., 2017, [arXiv 1707.06347](https://arxiv.org/abs/1707.06347); 2016, [arXiv 1506.02438](https://arxiv.org/abs/1506.02438) |
| DPO, IPO, cDPO | R. Rafailov et al., 2023, [arXiv 2305.18290](https://arxiv.org/abs/2305.18290); M. G. Azar et al., 2023, [arXiv 2310.12036](https://arxiv.org/abs/2310.12036); E. Mitchell, 2023, "A note on DPO with noisy preferences" |
| GRPO, RLOO | Z. Shao et al., 2024, [arXiv 2402.03300](https://arxiv.org/abs/2402.03300); A. Ahmadian et al., 2024, [arXiv 2402.14740](https://arxiv.org/abs/2402.14740) |
| KL estimators | J. Schulman, "Approximating KL Divergence", 2020, <http://joschu.net/blog/kl-approx.html> |
| UltraFeedback | G. Cui et al., 2023, [arXiv 2310.01377](https://arxiv.org/abs/2310.01377) |
| Skywork-Reward-V2 | C. Y. Liu et al., 2025, [arXiv 2507.01352](https://arxiv.org/abs/2507.01352) |
| Off-policy correction | F. Yao et al., "Your Efficient RL Framework Secretly Brings You Off-Policy RL Training", 2025, <https://fengyao.notion.site/off-policy-rl> (cited in OpenRLHF `loss.py:213`) |
