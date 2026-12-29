# LLM Agent RL: PPO with a Critic against GRPO without One

An LLM agent acts as an actor. The language model picks each token, and its reply acts on an environment.
PPO adds a critic, a second network that predicts the return of each token.
GRPO drops the critic and compares each episode with other episodes from the same start.
This lesson trains `Qwen/Qwen2.5-0.5B-Instruct` on 5 x 5 and 7 x 7 multi-turn grid tasks with both methods.
The notebook [`llm_agent_rl.ipynb`](llm_agent_rl.ipynb) explains both advantage estimators with sliders and real token outputs.
The notebook [`interactive_math/rl/14_llm_agent_rl.py`](../../interactive_math/rl/14_llm_agent_rl.py) compares the credit, noise and bias of PPO with a critic and GRPO on an exact walk.

The seed-0 PPO and GRPO models are on the Hub: [`anatolicvs/qwen2.5-0.5b-grid-agent-rl`](https://huggingface.co/anatolicvs/qwen2.5-0.5b-grid-agent-rl). Twelve new seeds with `--deterministic` agree with the table above. The notebook [`../kaggle/grid_agent_ppo_grpo_hub.ipynb`](../kaggle/grid_agent_ppo_grpo_hub.ipynb) runs them.

## Overview

| Item | Value |
|---|---|
| Question | Does a learned critic (PPO, GAE) learn a multi-turn task faster than a group baseline (GRPO)? |
| Tasks | [`grid_task.py`](grid_task.py): a robot on a 5 x 5 or 7 x 7 grid. Reward is 1 at the goal within the step budget, else 0 |
| Model | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) at revision `7ae5576`, Apache-2.0 |
| Lesson code | [`agent_rl.py`](agent_rl.py): rollouts, advantages, update loop; [`report.py`](report.py): metrics, intervals, figures |
| Reused code | `gae`, `ppo_clip_loss`, `kl_k3`, `whiten` from [`../openrlhf/reference.py`](../openrlhf/reference.py); `cluster_bootstrap` from [`../openrlhf/stats.py`](../openrlhf/stats.py) |
| Tests | 23 tests in [`tests/`](tests): 18 in `test_agent_rl.py`, 5 in `test_hub.py`; CPU, 19.5 s |
| 5 x 5 runs | 2 methods x 12 seeds, 100 updates of 256 episodes, 4 x NVIDIA H200 NVL ([`../../slurms/llm_agent_rl.sh`](../../slurms/llm_agent_rl.sh)) |
| 7 x 7 runs | 2 methods x 4 seeds, 150 updates of 256 episodes, 4 x NVIDIA H200 NVL (co-located CUDA MPS job step) |
| 5 x 5 result | Both lift greedy success from 0.065 to 0.964 (PPO) and 0.992 (GRPO). PPO minus GRPO: -0.028 [-0.101, +0.015] |
| 7 x 7 result | Both lift greedy success from 0.065 to 1.000 [1.000, 1.000]. PPO minus GRPO AUC: +0.000 [-0.084, +0.063] |

| Term | Meaning in this lesson |
|---|---|
| Policy | The language model that generates one move word and an end-of-turn token on each turn |
| Reference model | Frozen bfloat16 copy of `Qwen/Qwen2.5-0.5B-Instruct` for the KL penalty |
| Critic | PPO only: a second copy of the base model with a linear value head $`V_\phi(s_t)`$ |
| Action token | A token that the policy generates; environment observation tokens carry mask 0 |
| Group | $`G = 8`$ sampled episodes that share one start-goal pair in one update |
| Area under the curve | Mean greedy evaluation success across all checkpoints of one run |

## Core Architecture

<p align="center">
  <img src="assets/flow_rl-llm-agent-rl-update.png" alt="Sample 32 starts x 8 episodes, 256 episodes per update. Run a batched multi-turn rollout with model.generate and grid_task.py. Mask the generated action tokens and skip the environment tokens. The PPO branch uses the critic V, GAE and whitening; the GRPO branch normalizes with the group mean and std. Both feed the clipped surrogate with the k3 KL, minibatch 64, 1 epoch. Every 10 updates a greedy evaluation runs on 200 fixed starts. report.py writes summary.json, curves.csv, examples.json and the figures." width="920">
</p>

*Read from left to right: the mask feeds one of the two branches, and the evaluation every 10 updates goes to the report.*

| Actor-critic role | Mapping in this lesson |
|---|---|
| State $`s_t`$ | System prompt and all tokens so far, including environment text |
| Action $`a_t`$ | Next generated token; one reply holds one move word and `<\|im_end\|>` |
| Actor $`\pi_\theta(a_t \mid s_t)`$ | Language model with float32 weights and bfloat16 forward passes |
| Reward | 1 at the final action token of a successful episode, else 0; a program verifies it |
| Critic | PPO: $`V_\phi(s_t)`$, base model copy plus zero-initialized linear head. GRPO: none |
| Trust region | Clipped probability ratio ($`\epsilon = 0.2`$) plus $`k_3`$ KL penalty ($`\beta = 0.01`$) |

Environment tokens enter the context, but they are not actions. They get no log-probability, no value and no gradient.

Both methods minimize the same token loss over the action tokens (PPO, Schulman et al. 2017, Eq. 7).
The first term raises the probability of tokens with a positive advantage, inside a clip range.
The second term keeps the policy near the reference model.

```math
L = -\frac{1}{N}\sum_{t} \min\big(\textcolor{#c05192}{\rho_t}\,\textcolor{#168874}{A_t},\ \mathrm{clip}(\textcolor{#c05192}{\rho_t}, 1-\textcolor{#7d6cc4}{\epsilon}, 1+\textcolor{#7d6cc4}{\epsilon})\,\textcolor{#168874}{A_t}\big) + \textcolor{#c05192}{\beta}\,\frac{1}{N}\sum_t \textcolor{#bd601c}{\big(e^{\Delta_t} - \Delta_t - 1\big)}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\rho_t} &\quad \textcolor{#c05192}{\textbf{probability ratio}\text{: new policy against the sampling policy}}
\\ \textcolor{#168874}{A_t} &\quad \textcolor{#168874}{\textbf{advantage}\text{: how much better the token was than expected}}
\\ \textcolor{#7d6cc4}{\epsilon} &\quad \textcolor{#7d6cc4}{\textbf{clip range}\text{: the largest ratio change that counts}}
\\ \textcolor{#c05192}{\beta} &\quad \textcolor{#c05192}{\textbf{KL weight}\text{: strength of the pull to the reference model}}
\\ \textcolor{#bd601c}{e^{\Delta_t} - \Delta_t - 1} &\quad \textcolor{#bd601c}{\textbf{KL estimate}\text{: distance from the reference model}}
\end{aligned}
```

Drag the clip range in [`interactive_math/rl/08_ppo_clip.py`](../../interactive_math/rl/08_ppo_clip.py).

Here $`\rho_t = \pi_\theta(a_t\mid s_t)/\pi_{\text{old}}(a_t\mid s_t)`$ and $`\Delta_t = \log\pi_{\text{ref}}(a_t\mid s_t) - \log\pi_\theta(a_t\mid s_t)`$.
The second term is the $`k_3`$ KL estimator to the reference model. Only the advantage $`A_t`$ differs:

| Method | Advantage $`A_t`$ |
|---|---|
| GRPO (Shao et al. 2024) | $`A_i = (R_i - \mu)/(\sigma + \varepsilon)`$ over $`G`$ episodes per start, population $`\sigma`$. Every token of episode $`i`$ gets $`A_i`$ |
| PPO with GAE (Schulman et al. 2016) | $`\delta_t = r_t + \gamma V(s_{t+1}) - V(s_t)`$, $`A_t = \sum_l (\gamma\lambda)^l \delta_{t+l}`$ on action tokens, then whitened over the batch |

## Prerequisites

| Item | Requirement |
|---|---|
| GPUs | One 4-GPU node. Use 48 GiB GPUs for 1 run per GPU, or 140 GiB H200 GPUs for 3 runs per GPU |
| Python environment | Locked uv environment from [`env/uv.lock`](env/uv.lock) under `$IMV_DATA/llm_agent_rl/venv` |
| Core packages | CPython 3.12, torch 2.9.1 (CUDA 12.8), transformers 4.57.3, huggingface_hub, numpy, matplotlib, pytest, tensorboard |
| Base model | `Qwen/Qwen2.5-0.5B-Instruct` at revision `7ae557604adf67be50417f59c2c2f167def9a775` (Apache-2.0, un-gated) |
| Notebook runtime | Repository `pora` pixi environment (NumPy, Matplotlib, ipywidgets, PyTorch) |
| Storage | `$IMV_DATA/llm_agent_rl/` holds `venv/`, `hf_home/` and `runs/`; TensorBoard writes to `$TENSORBOARD_ROOT/llm_agent_rl` |

## Quickstart

Run all commands from the repository root.

1. Install the environment and download the pinned model weights once on a machine with internet access:

```bash
bash reinforcement_learning/llm_agent_rl/install_env.sh
```

2. Run all 23 unit tests on CPU with the local Qwen2.5 tokenizer:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
LAR_ROOT=${LAR_ROOT:-$IMV_DATA/llm_agent_rl}
PY="$LAR_ROOT/venv/bin/python"
MODEL=$(HF_HOME="$LAR_ROOT/hf_home" HF_HUB_OFFLINE=1 "$PY" -c \
  "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen2.5-0.5B-Instruct', revision='7ae557604adf67be50417f59c2c2f167def9a775', local_files_only=True))")
LLM_AGENT_RL_MODEL="$MODEL" CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 \
  "$PY" -m pytest -q reinforcement_learning/llm_agent_rl/tests
```

3. Open the interactive notebook on CPU:

```bash
pixi run --frozen -e pora jupyter lab reinforcement_learning/llm_agent_rl/llm_agent_rl.ipynb
```

4. Validate the Slurm script, run a short pilot and launch the full 5 x 5 comparison:

```bash
sbatch --test-only slurms/llm_agent_rl.sh
sbatch --time=01:00:00 --export=ALL,MODE=pilot slurms/llm_agent_rl.sh
sbatch slurms/llm_agent_rl.sh
```

5. Run the longer 7 x 7 grid comparison (4 seeds, 150 updates, 2 runs per GPU):

```bash
sbatch --time=03:00:00 \
  --export=ALL,RUN_NAME=grid7,SEEDS="0 1 2 3",UPDATES=150,RUNS_PER_GPU=2,TRAIN_ARGS="--size 7 --starts 32 --group 8 --minibatch 64 --micro 16 --eval-every 10 --eval-episodes 200 --memory-fraction 0.32",OUT_DIR=reinforcement_learning/llm_agent_rl/results/grid7,FIG_DIR=reinforcement_learning/llm_agent_rl/figures/grid7 \
  slurms/llm_agent_rl.sh
```

6. Regenerate report artifacts from an existing run folder on CPU:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
LAR_ROOT=${LAR_ROOT:-$IMV_DATA/llm_agent_rl}
PYTHONNOUSERSITE=1 "$LAR_ROOT/venv/bin/python" reinforcement_learning/llm_agent_rl/report.py \
  --run "$LAR_ROOT/runs/main" \
  --out reinforcement_learning/llm_agent_rl/results \
  --fig reinforcement_learning/llm_agent_rl/figures
```

7. View TensorBoard training logs:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
tensorboard --logdir "$TENSORBOARD_ROOT/llm_agent_rl"
```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `llm_agent_rl`. Read `eval/success` first, then `eval/invalid` for answers that are no legal move.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match llm_agent_rl/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions qwen2.5-0.5b-grid-agent-rl    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

### Files

| Path | Role | Main outputs |
|---|---|---|
| [`grid_task.py`](grid_task.py) | Multi-turn grid environment, prompt builder, move parser, shortest-path expert | `GridEpisode`, `sample_instances` |
| [`agent_rl.py`](agent_rl.py) | Batched rollouts, action masking, PPO and GRPO training loop, TensorBoard logger | `log.jsonl`, `config.json`, `examples.json` |
| [`report.py`](report.py) | Aggregates seeds, runs cluster bootstrap, renders figures | `summary.json`, `curves.csv`, `examples.json`, PNGs |
| [`install_env.sh`](install_env.sh) | Installs locked uv venv and verifies Apache-2.0 model tags | `$IMV_DATA/llm_agent_rl/{venv,hf_home}` |
| [`../../slurms/llm_agent_rl.sh`](../../slurms/llm_agent_rl.sh) | Multi-GPU wave scheduler (`check`, `train`, `report`) | `$IMV_DATA/llm_agent_rl/runs/$RUN_NAME/` |
| [`llm_agent_rl.ipynb`](llm_agent_rl.ipynb) | Interactive lesson notebook for 5 x 5, 7 x 7, GAE and GRPO | Executed tables, curves, slider widgets |

### Training setup and configuration

| Setting | 5 x 5 value | 7 x 7 value | Source |
|---|---|---|---|
| Grid and budget | 5 x 5, Manhattan distance >= 2, budget = distance + 2 (max 10) | 7 x 7, distance >= 2, budget = distance + 2 (max 14) | `grid_task.py` |
| Seeds and updates | 12 seeds (0 to 11), 100 updates (25,600 episodes) | 4 seeds (0 to 3), 150 updates (38,400 episodes) | `results/{,grid7/}summary.json` |
| Batch and microbatch | 32 starts x 8 = 256 episodes; minibatch 64, micro 24, 1 epoch | 32 starts x 8 = 256 episodes; minibatch 64, micro 16, 1 epoch | `slurms/llm_agent_rl.sh` |
| Optimizer | AdamW, policy lr 2e-06, critic lr 1e-05, value head lr 1e-04 | Same | `agent_rl.py` |
| Loss and GAE | clip 0.2, KL coef 0.01, $`\gamma`$ = 1.0, $`\lambda`$ = 0.95, grad norm 1.0 | Same | `agent_rl.py` |
| Sampling and eval | temperature 1, max 8 new tokens; greedy eval on 200 fixed starts every 10 updates | Same | `agent_rl.py` |
| Precision | float32 policy and critic weights, bfloat16 autocast, frozen bfloat16 reference | Same | `agent_rl.py` |
| Intervals | 95 % cluster bootstrap over whole seeds, 10,000 resamples | Same | `../openrlhf/stats.py` |

Rollouts run in-process with `model.generate` of Hugging Face Transformers rather than an external inference server.
On the 5 x 5 runs, rollouts take 2.9 to 3.5 s of each 11.1 to 13.9 s update.
An inference server can save at most 20 to 31 % of wall time and must sync new weights every update.

## Verification

### Unit tests

All 23 tests in [`tests/`](tests) pass on CPU in 19.5 s with the pinned Qwen2.5 tokenizer: 18 in `test_agent_rl.py`, 5 in `test_hub.py`.

| Equation or invariant | Code | Test (`tests/test_agent_rl.py`) |
|---|---|---|
| Group-normalized advantage | `agent_rl.py: group_advantages` | `test_group_advantages_by_hand` |
| GAE over action tokens | `../openrlhf/reference.py: gae`, `agent_rl.py: terminal_rewards` | `test_gae_monte_carlo_td_and_between`, `test_gae_ignores_padding_after_a_short_episode` |
| Clipped loss and $`k_3`$ KL | `../openrlhf/reference.py: ppo_clip_loss, kl_k3` | `test_clipped_surrogate_and_kl_by_hand` |
| Action-only token mask | `agent_rl.py: pad_batch, action_logprobs` | `test_pad_batch_selects_only_generated_tokens`, `test_action_logprobs_equal_the_full_softmax` |
| Chat-template parity | `agent_rl.py: rollout` | `test_rollout_tokens_equal_the_chat_template` |
| Environment rules | `grid_task.py` | `test_expert_reaches_the_goal_in_the_shortest_path`, `test_budget_invalid_reply_and_border`, `test_parse_move`, `test_instances_keep_the_minimum_distance` |
| End-to-end training loop | `agent_rl.py: train` | `test_two_updates_of_a_tiny_model` (PPO and GRPO) |

### 5 x 5 grid results

Source: [`results/summary.json`](results/summary.json), Slurm job `26236189` (12 seeds each, 100 updates).

| Method | Seeds | Start | After 10 updates | Final | 95 % interval | Area under the curve | Final turns |
|---|---:|---:|---|---:|---|---:|---:|
| PPO (critic, GAE) | 12 | 0.065 | 0.311 [0.277, 0.347] | 0.964 | [0.895, 1.000] | 0.770 | 4.052 |
| GRPO (group baseline) | 12 | 0.065 | 0.313 [0.271, 0.354] | 0.992 | [0.980, 1.000] | 0.788 | 4.489 |

PPO minus GRPO on 5 x 5: final success -0.028 [-0.101, +0.015]; area under the curve -0.018 [-0.059, +0.024].
Final invalid reply rate is 0.000 for both methods.

![5 x 5 success curves](figures/success_curves.png)

### 7 x 7 grid results

Source: [`results/grid7/summary.json`](results/grid7/summary.json), job step inside `26236138` (4 seeds each, 150 updates).

| Method | Seeds | Start | After 10 updates | Final | 95 % interval | Area under the curve | Final turns |
|---|---:|---:|---|---:|---|---:|---:|
| PPO (critic, GAE) | 4 | 0.065 | 0.283 [0.256, 0.309] | 1.000 | [1.000, 1.000] | 0.815 | 5.330 |
| GRPO (group baseline) | 4 | 0.065 | 0.309 [0.250, 0.368] | 1.000 | [1.000, 1.000] | 0.814 | 5.939 |

PPO minus GRPO on 7 x 7: final success +0.000 [+0.000, +0.000]; area under the curve +0.000 [-0.084, +0.063].
All 4 seeds of both methods reach 1.000 greedy success with 0.000 invalid replies at update 150.

![7 x 7 success curves](figures/grid7/success_curves.png)

### Training signals

5 x 5 grid (12 seeds per method). Cells hold medians across updates and seeds; the last column holds a mean:

| Updates | KL, PPO | KL, GRPO | PPO: explained variance (median) | GRPO: groups with equal rewards |
|---|---:|---:|---:|---:|
| 1 to 10 | 0.144 | 0.120 | 0.013 | 0.603 |
| 11 to 30 | 0.409 | 0.366 | 0.547 | 0.671 |
| 31 to 60 | 0.564 | 0.559 | 0.017 | 0.890 |
| 61 to 100 | 0.582 | 0.548 | -0.055 | 0.932 |

![5 x 5 training signals](figures/training_signals.png)

7 x 7 grid (4 seeds per method; same aggregation over `grid7/*/seed*/log.jsonl`):

| Updates | KL, PPO | KL, GRPO | PPO: explained variance (median) | GRPO: groups with equal rewards |
|---|---:|---:|---:|---:|
| 1 to 10 | 0.134 | 0.107 | 0.014 | 0.692 |
| 11 to 30 | 0.266 | 0.254 | 0.671 | 0.755 |
| 31 to 60 | 0.461 | 0.449 | 0.115 | 0.847 |
| 61 to 100 | 0.471 | 0.507 | 0.011 | 0.946 |
| 101 to 150 | 0.458 | 0.501 | -0.161 | 0.969 |

![7 x 7 training signals](figures/grid7/training_signals.png)

KL is the mean $`k_3`$ per action token. Explained variance is $`1 - \mathrm{Var}(R - V)/\mathrm{Var}(R)`$ on action tokens.

### What the numbers show

- Success curves overlap within their 95 % intervals on both grids. The learned critic gives no significant sample-efficiency gain here.
- Episodes stay short on both grids: about 9 action tokens on 5 x 5 and 12 on 7 x 7.
- The PPO critic tracks return variance during learning. Median explained variance peaks at 0.547 (5 x 5) and 0.671 (7 x 7).
- Once nearly every episode succeeds, return variance vanishes and explained variance drops near zero or negative.
- GRPO loses gradient signal as success saturates: 93.2 % (5 x 5) and 96.9 % (7 x 7) of late groups tie.
- On 5 x 5, PPO seed 4 oscillates late and finishes at 0.585, widening the PPO interval.
- On 7 x 7, PPO solves the evaluation set in slightly fewer turns than GRPO (5.330 against 5.939 turns).
- The critic adds memory and wall time on dedicated 5 x 5 runs. PPO uses 38.71 GiB and 13.93 s per update; GRPO uses 31.42 GiB and 11.07 s.

### Compute

| Item | 5 x 5 dedicated run (`results/summary.json`) | 7 x 7 co-located run (`results/grid7/summary.json`) |
|---|---|---|
| Hardware | 4 x NVIDIA H200 NVL (140.4 GiB), 128 cores | 4 x NVIDIA H200 NVL (140.4 GiB), 128 cores |
| Schedule | 24 runs in 2 waves of 12 (3 per GPU), 0.85 h | 8 runs in 1 wave (2 per GPU), 2.01 h |
| GPU utilization | 99.1 to 99.9 % mean across GPUs | 100.0 % mean (shared with 176 offline RL processes) |
| Node GPU memory | 101.1 to 113.2 GiB mean, 112.2 to 125.6 GiB peak | 95.3 to 117.9 GiB mean, 138.8 to 139.3 GiB peak |
| Node CPU busy | 4.8 % mean | 50.2 % mean (includes co-located offline RL) |
| Per-run peak memory | GRPO 31.42 GiB, PPO 38.71 GiB | GRPO 28.86 GiB, PPO 35.49 GiB (`--micro 16`) |
| Per-run throughput | GRPO 23.49 ep/s (11.07 s/upd), PPO 22.17 ep/s (13.93 s/upd) | GRPO 9.98 ep/s (27.93 s/upd), PPO 6.45 ep/s (43.30 s/upd) |

The 7 x 7 run shared the node through CUDA MPS with 176 offline actor-critic processes.
Its timings and GPU memory include that shared workload.
All 8 runs of `grid7` wrote TensorBoard event logs to `$TENSORBOARD_ROOT/llm_agent_rl/`.

### Sources

- J. Schulman et al., "Proximal Policy Optimization Algorithms", [arXiv 1707.06347](https://arxiv.org/abs/1707.06347).
- J. Schulman et al., "High-Dimensional Continuous Control Using Generalized Advantage Estimation", [arXiv 1506.02438](https://arxiv.org/abs/1506.02438).
- Z. Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models" (GRPO), [arXiv 2402.03300](https://arxiv.org/abs/2402.03300).
- Qwen Team, "Qwen2.5 Technical Report", [arXiv 2412.15115](https://arxiv.org/abs/2412.15115).
- Berkeley CS 185/285 Deep RL, Spring 2026, LLM RL assignment ([PDF](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw4.pdf)), Sections 2.2 and 2.3.

Related lessons:
- Offline actor-critic agents: [`../offline_actor_critic/README.md`](../offline_actor_critic/README.md).
- Interactive GAE and PPO clip notebooks: [`../../interactive_math/rl/07_gae.py`](../../interactive_math/rl/07_gae.py), [`../../interactive_math/rl/08_ppo_clip.py`](../../interactive_math/rl/08_ppo_clip.py).
- OpenRLHF reference code: [`../openrlhf/README.md`](../openrlhf/README.md).
