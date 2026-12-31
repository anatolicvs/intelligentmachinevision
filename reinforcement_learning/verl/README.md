# verl: GRPO Post-Training of a Language Model on 4 GPUs

verl is an open library for the reinforcement learning (RL) post-training of language models.
It comes from the HybridFlow paper (EuroSys 2025) and runs on Ray, FSDP or Megatron, and vLLM or SGLang.
This lesson trains `Qwen/Qwen2.5-1.5B-Instruct` with GRPO on the GSM8K math word problems, with verl on 4 GPUs of one node.
It measures the test score before and after the training, and the served model under load.

Analogy: verl is a kitchen with one head chef and many cooks.
The head chef (one Python process, the "single controller") holds the recipe: generate, score, compute advantages, update.
The cooks (Ray actors on the GPUs) do the work. The same cooks write the answers (vLLM) and learn from them (FSDP), one after the other.

Scores on the 1,319 test questions with greedy answers, in percent with the 95 % interval (Slurm 26185145):

| Score | Before | After GRPO |
|---|---|---|
| `strict`: the number after the last `#### ` is right (the training reward) | 8.3 [6.8, 9.8] | 77.1 [74.8, 79.4] |
| `last_number`: the last number of the answer is right | 68.4 [65.9, 70.9] | 77.0 [74.8, 79.3] |
| `format`: the answer ends with `#### NUMBER` | 11.2 [9.5, 12.9] | 98.8 [98.2, 99.4] |

Most of the step in `strict` is the answer format. `last_number` does not need the format: it rises by 8.6 points.
The scores of each question are in [`results/eval/`](results/eval/), the 58 training steps in [`results/metrics/grpo.jsonl`](results/metrics/grpo.jsonl).

![Reward and test score during the training](figures/reward_curves.png)

*Left: mean reward of the 1,024 answers of each step. Right: `strict` score on the test questions, every 10 steps.
The model learns the answer format in the first 10 steps. The published model is the last step, 58: no step was chosen by its test score.*

The same job then serves the trained model with vLLM and sends 512 requests, 128 at a time.
Each request starts with the same 8 solved examples. Prefix caching keeps the work for this shared text and uses it again:

| vLLM server | GPUs (H200 NVL) | Output tokens/s | Latency p95 (s) | Time to first token p50 (ms) |
|---|---|---|---|---|
| Prefix caching off | 1 | 10,853 | 4.11 | 38.2 |
| Prefix caching on | 1 | 20,860 | 1.92 | 20.2 |
| Prefix caching on, two copies of the model | 2 | 25,403 | 1.64 | 13.8 |

![Throughput, latency and time to first token against the number of concurrent requests](figures/serving.png)

*Solid lines: long shared text (`few_shot`). Dashed lines: only the question (`zero_shot`); there, the cache has almost nothing to keep.
`pc` is prefix caching, `dp2` is two copies of the model. Each point is one run; the raw data are in [`results/serve/`](results/serve/).*

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [verl-project/verl](https://github.com/verl-project/verl/tree/da2978ea1dff19a50f3e19606c31db41f785eb78), commit `da2978e` (2026-12-08), version `0.11.0.dev`, Apache-2.0. A plain clone in `third_party/verl` (not a submodule) |
| Paper | Sheng et al., "HybridFlow: A Flexible and Efficient RLHF Framework", [arXiv 2409.19256](https://arxiv.org/abs/2409.19256), EuroSys 2025 |
| Model | `Qwen/Qwen2.5-1.5B-Instruct`, revision `989aa79`, Apache-2.0 |
| Data | `openai/gsm8k`, config `main`, revision `740312a`, MIT: 7,473 train and 1,319 test questions |
| Method | GRPO (Shao et al., 2024, [arXiv 2402.03300](https://arxiv.org/abs/2402.03300)), 8 answers for each question, PPO clip, KL loss to the reference model |
| Our code | [`gsm8k_eval.py`](gsm8k_eval.py), [`gsm8k_rewards.py`](gsm8k_rewards.py), [`serve_bench.py`](serve_bench.py), [`toy_core_algos.py`](toy_core_algos.py), [`kaggle_eval.py`](kaggle_eval.py), [`report.py`](report.py), [`stage_hub.py`](stage_hub.py), [`install_env.sh`](install_env.sh), [`slurms/verl_gsm8k.sh`](../../slurms/verl_gsm8k.sh), the GDPO fix [`env/gdpo_v1_reward_keys.patch`](env/gdpo_v1_reward_keys.patch) (it shows lines of verl, Apache-2.0) |
| Jobs | Slurm 26185145 (2026-12-08): checks, base score, GRPO in 889 s, merge, final score, load test. The stages `pair`, `async` and `async_sep` ran as smoke tests of 4 steps (Slurm 26185144) |
| Tests | `pytest reinforcement_learning/verl` in the verl environment: 28 passed, 1 skipped, 2026-12-29 |
| Kaggle notebook | [Run it on Kaggle](https://www.kaggle.com/code/aytacozkan/verl-grpo-on-gsm8k-with-qwen2-5-1-5b), source [`kaggle/verl_gsm8k_grpo.ipynb`](kaggle/verl_gsm8k_grpo.ipynb): the GRPO math of verl on a hand-made batch (CPU), then base against post-trained model on 250 test questions. 7.5 minutes on two T4 ([`results/kaggle/`](results/kaggle/t4x2_2026-12-31.json)) |
| Hugging Face | [`qwen2.5-gsm8k-grpo-verl`](https://huggingface.co/anatolicvs/qwen2.5-gsm8k-grpo-verl) (merged safetensors and a model card) |

### 1.2 Quick reference

All upstream links point to commit `da2978e`. `U` stands for `https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78`.

| Part | Upstream lines | Our use |
|---|---|---|
| Entry point, Hydra, `ray.init` only when no cluster runs | [`main_ppo.py:66-87`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/main_ppo.py#L66-L87), [`:174`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/main_ppo.py#L174) | The job starts Ray first; the driver joins with `RAY_ADDRESS` |
| Trainer modes `sync`, `colocate_async`, `separate_async` | [`ppo_trainer.yaml:277-339`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/config/ppo_trainer.yaml#L277-L339) | Stages `grpo`, `async`, `async_sep` |
| Step order: gen, reward, old_log_prob, ref, adv, update_actor | [`trainer_base.py:615-659`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/v1/trainer_base.py#L615-L659) | `timing_s/*` in the log of each step |
| GRPO advantage | [`core_algos.py:268-331`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/core_algos.py#L268-L331) | Run unchanged by [`toy_core_algos.py`](toy_core_algos.py) on 8 answers |
| GDPO advantage | [`core_algos.py:362-466`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/core_algos.py#L362-L466) | Stage `pair`, with our fix [`env/gdpo_v1_reward_keys.patch`](env/gdpo_v1_reward_keys.patch) |
| PPO clip, dual clip | [`core_algos.py:1305-1394`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/core_algos.py#L1305-L1394) | `clip_ratio` 0.2, `clip_ratio_c` 3.0 (defaults) |
| Loss aggregation | [`core_algos.py:1140-1200`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/core_algos.py#L1140-L1200) | `token-mean` (default) |
| KL estimators k1, k2, k3 | [`core_algos.py:2237-2266`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/core_algos.py#L2237-L2266) | `low_var_kl` (k3), coefficient 0.001 |
| Rollout correction (TIS) | [`rollout_corr_helper.py:531-616`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/rollout_corr_helper.py#L531-L616) | Token IS, cap 2.0, on every run |
| Checkpoint and resume | [`trainer_base.py:928-1054`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/trainer/ppo/v1/trainer_base.py#L928-L1054) | `resume_mode=auto`, the crash test |
| GSM8K data and reward | [`examples/data_preprocess/gsm8k.py`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/examples/data_preprocess/gsm8k.py), [`reward_score/gsm8k.py`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/experimental/reward_loop/reward_score/gsm8k.py) | Unchanged; our evaluation imports the scorer |
| File logger | [`tracking.py:646-665`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/utils/logger/tracking.py#L646-L665) | One JSON line for each step; [`report.py`](report.py) reads it |
| Merge to Hugging Face format | [`model_merger/__main__.py`](https://github.com/verl-project/verl/blob/da2978ea1dff19a50f3e19606c31db41f785eb78/verl/model_merger/__main__.py) | Stage `merge` |

### 1.3 Source rule

Each number of our runs comes from a test or a named Slurm job.
Numbers of the paper carry their section. Facts of the upstream code carry the file and line at `da2978e`.

## 2. Terms

| Word | Meaning here |
|---|---|
| Rollout, answer | One completion of the model for one question |
| Group | The 8 answers to the same question (`actor_rollout_ref.rollout.n=8`) |
| Step | One update of the policy: 128 questions, 1,024 answers, 2 optimizer steps of 64 questions each |
| Single controller | The one driver process that holds the RL loop and calls the worker groups (HybridFlow, §3) |
| Worker group | A set of Ray actors, one for each GPU, that one call reaches together |
| Resource pool | The GPUs that a worker group gets. One pool for all models: colocated. Several pools: split (disaggregated) |
| Hybrid engine | Training (FSDP) and generation (vLLM) share the GPUs. vLLM sleeps during the update and gets the new weights after it |
| Weight sync | The copy of the new policy weights into the inference engine |
| Off-policy | An answer from an older policy than the one that the update changes |
| IS weight | Importance-sampling weight: the probability ratio of two policies for one token |
| TIS | Truncated IS: the IS weight with an upper cap (here 2.0) |
| strict | verl's GSM8K reward: the number after the last `#### ` equals the reference |
| flexible | verl's other GSM8K score: the last number of the text, as text, equals the reference |
| last_number | Our variant of flexible: commas, `$` and a final period go away first |

## 3. Core Architecture

One Slurm job gets one node with 4 GPUs. The job starts a Ray head on the node, then the verl driver.
With more nodes, the job starts one Ray worker on each other node (`srun`), and `trainer.nnodes` follows the node count.

<p align="center">
  <img src="assets/flow_rl-verl-architecture.png" alt="One Slurm job runs on one node with 4 GPUs. The driver main_ppo (TaskRunnerV1 and PPOTrainer, the single controller) calls the four ActorRolloutRef workers of the global_pool, 4 colocated GPUs; each holds the FSDP actor and reference and a vLLM replica. 1: generate. The answers go to the TransferQueue, which carries the samples between the stages; the StreamingDataloader puts in the prompts and checks their staleness. The reward workers (CPU) compute the GSM8K score and put it back: 2, reward. Then the driver calls worker 0 for 3 old log-prob, 4 ref log-prob, 5 advantage and 6 update, and for 7 the weight sync (sleep, wake)." width="920">
</p>

*Everything runs in one Slurm job on one node; the frame is the global_pool of 4 colocated GPUs. Follow the numbers 1 to 7.*

One step of the `sync` mode:

<p align="center">
  <img src="assets/flow_rl-verl-sync-step.png" alt="1. The driver asks vLLM (4 replicas) to generate 1,024 answers (timing_s/gen). 2. vLLM returns the answers and the rollout log-probs. 3. The driver computes the reward (timing_s/reward). 4. The FSDP actor and reference compute the old log-prob and the ref log-prob. 5. The driver computes the GRPO advantage (timing_s/adv). 6. The FSDP actor updates: 2 mini-batches, PPO clip, KL loss (timing_s/update_actor). 7. The FSDP actor syncs the weights to vLLM, and vLLM wakes up (timing_s/update_weights)." width="650">
</p>

*Follow the numbers from the driver in the middle; steps 3 and 5 stay inside the driver.*

| Trainer mode | What overlaps | Source |
|---|---|---|
| `sync` | Nothing. vLLM sleeps after the generation; the weight sync runs at the end of the step | `trainer_sync.py:24-44` |
| `colocate_async` | Partial rollout: the generation of the next batch starts before the update and continues after the weight sync. Some answers then come from the older policy | `trainer_colocate_async.py:19-47` |
| `separate_async` | Rollout GPUs and trainer GPUs are separate. The rollout never stops; the trainer sends weights every `parameter_sync_step` mini-batches over NCCL | `trainer_separate_async.py:45-80` |

## 4. Prerequisites

| Item | Value |
|---|---|
| GPUs | 4 GPUs with 80 GB or more for the default job (measured on 4 x NVIDIA H200 NVL, 140 GB). |
| Environment | [`install_env.sh`](install_env.sh): `uv sync --frozen --all-packages --extra fsdp --extra vllm` from the upstream `uv.lock`, CPython 3.12. Main pins in [`env/pins.json`](env/pins.json): torch `2.14.0+cu130`, vLLM `0.34.0`, transformers `5.18.0`, Ray `2.55.1`, TransferQueue `0.1.12`. The full list: [`env/venv_freeze.txt`](env/venv_freeze.txt) |
| Data and model | Public, not gated. The install script downloads them at pinned revisions and runs the upstream data script |
| CPU parts | The `pora` environment of the repository for the tests and [`report.py`](report.py) |
| Disk | About 11 GB for the environment, 3 GB for the model, about 40 GB for the checkpoints of all runs |

## 5. Quickstart

```bash
# one time, on a machine with internet (writes $IMV_DATA/verl)
git clone https://github.com/verl-project/verl third_party/verl
git -C third_party/verl checkout da2978ea1dff19a50f3e19606c31db41f785eb78
bash reinforcement_learning/verl/install_env.sh

# tests (CPU). The pora run skips the tests that need verl; the verl environment runs all
pixi run --frozen -e pora python -m pytest -q reinforcement_learning/verl
env -u PYTHONPATH PYTHONNOUSERSITE=1 PYTHONPATH=$PWD $IMV_DATA/verl/venv/bin/python -m pytest -q reinforcement_learning/verl

# the GRPO math of verl on a hand-made batch (CPU, 2 s)
pixi run --frozen -e pora python -m reinforcement_learning.verl.toy_core_algos --source $IMV_DATA/verl/src

# GPU: a smoke run (4 steps of each run), then the two main jobs
sbatch --export=ALL,SMOKE=1,SET=smoke slurms/verl_gsm8k.sh
sbatch --export=ALL,SET=full,STAGES="check eval_base grpo merge eval_final serve",MODELS=grpo slurms/verl_gsm8k.sh
sbatch --export=ALL,SET=full,STAGES="check pair async async_sep merge eval_final",MODELS="grpo2 gdpo async async_sep" slurms/verl_gsm8k.sh

# results and figures (CPU)
pixi run --frozen -e pora python reinforcement_learning/verl/report.py --run $IMV_DATA/verl/runs/full --smoke $IMV_DATA/verl/runs/smoke
```

To scale out, add nodes: `sbatch --nodes=2 --export=ALL,STAGES="check grpo" slurms/verl_gsm8k.sh`.
The job then starts Ray workers on the other nodes and sets `trainer.nnodes=2`.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`qwen2.5-gsm8k-grpo-verl`](https://huggingface.co/anatolicvs/qwen2.5-gsm8k-grpo-verl) | Merged weights after GRPO, with the tokenizer | 3.1 GB |

Download it:

```bash
hf download anatolicvs/qwen2.5-gsm8k-grpo-verl --local-dir qwen2_5_gsm8k_grpo_verl
```

## 6. API/Interface

| File | Purpose |
|---|---|
| [`slurms/verl_gsm8k.sh`](../../slurms/verl_gsm8k.sh) | All stages: check, base evaluation, training runs, crash test, merge, final evaluation, load test |
| [`gsm8k_eval.py`](gsm8k_eval.py) | GSM8K test score with vLLM, one process for each GPU. Writes the scores and all completions |
| [`gsm8k_rewards.py`](gsm8k_rewards.py) | The two rewards of the GRPO-against-GDPO pair, for `reward.custom_reward_function` |
| [`serve_bench.py`](serve_bench.py) | Load test of a vLLM OpenAI server: latency, time to first token, throughput, Prometheus counters |
| [`toy_core_algos.py`](toy_core_algos.py) | Takes the advantage, loss and correction functions out of the upstream text with `ast` and runs them on 8 answers |
| [`kaggle_eval.py`](kaggle_eval.py) | The GSM8K protocol with transformers only (Kaggle, CPU) |
| [`report.py`](report.py) | `results/summary.json`, `results/eval/`, `results/serve/`, `results/metrics/`, `figures/` |
| [`stage_hub.py`](stage_hub.py) | The Hugging Face folder: weights, card, record, checksums. It uploads nothing |
| [`env/gdpo_v1_reward_keys.patch`](env/gdpo_v1_reward_keys.patch) | Our fix for GDPO in the V1 trainer. It fetches the reward keys and finds the last token with the response mask |
