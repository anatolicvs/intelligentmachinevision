# Offline Actor-Critic: SAC+BC, IQL and FQL on OGBench

An offline reinforcement learning agent trains from a fixed dataset and never acts in the environment during training.
An actor-critic agent trains a critic to predict action returns and an actor to pick high-value actions.
Offline, the critic stays reliable near dataset actions, but the actor can query out-of-distribution actions where Q values explode.
This lesson completes SAC+BC, IQL and FQL, checks each loss by hand, and sweeps all three on OGBench.
The notebook [`offline_actor_critic.ipynb`](offline_actor_critic.ipynb) illustrates each algorithm with 1-D interactive sliders.

## Overview

| Item | Value |
|---|---|
| Question | How do SAC+BC, IQL and FQL perform on fixed OGBench datasets, and how sensitive is each to $`\alpha`$? |
| Upstream starter | Berkeley CS 185/285 Spring 2026 offline RL starter code, commit `59e40fc`, MIT ([`src/LICENSE`](src/LICENSE)) |
| Lesson code | Completed agents in [`src/agents/`](src/agents/), scheduler [`experiments.py`](experiments.py), reporter [`report.py`](report.py) |
| Tasks | `cube-single-play-singletask-task1-v0` (28-D obs, 5-D action) and `antsoccer-arena-navigate-singletask-task1-v0` (42-D obs, 8-D action) |
| Tests | 26 tests in [`tests/test_losses.py`](tests/test_losses.py), CPU, 18.8 s |
| Full sweep | 22 (algorithm, task, $`\alpha`$) settings x 8 seeds = 176 runs of 1,000,000 steps ([`../../slurms/offline_actor_critic.sh`](../../slurms/offline_actor_critic.sh)) |
| Evaluation protocol | Seeds 0 and 1 select $`\alpha`$; held-out seeds 10 to 15 report final success with 95 % cluster-bootstrap intervals |
| Result on cube-single | FQL 94.7 %, SAC+BC 93.3 %, IQL 90.3 % success on the report seeds. The three intervals overlap. |
| Result on antsoccer | FQL 41.0 %, IQL 20.3 %, SAC+BC 14.7 %. The FQL interval lies above the other two. |
| Source of the results | [`results/summary.json`](results/summary.json) of Slurm job `26236138`: 176 of 176 runs finished. |

| Term | Meaning in this lesson |
|---|---|
| Dataset | Fixed 1,000,000-transition OGBench replay buffer; reward is -1 per step and 0 at the goal |
| Target critic $`\bar Q_j`$ | Slow Polyak copy of critic $`Q_{\phi_j}`$ updated with rate $`\tau = 0.005`$ |
| Weight $`\alpha`$ | Scalar that trades critic maximization against staying close to dataset behavior |
| Selection seeds | Seeds 0 and 1, used exclusively to choose the best $`\alpha`$ per (algorithm, task) |
| Report seeds | Seeds 10 to 15, held out from $`\alpha`$ selection and pooled via cluster bootstrap |
| CUDA MPS | Multi-Process Service daemon that lets many small training processes share one GPU concurrently |

## Core Architecture

<p align="center">
  <img src="assets/flow_rl-offline-actor-critic-sweep.png" alt="The OGBench offline dataset has 1M transitions per task. Three agents learn from it: SAC+BC (Q max + alpha * BC MSE), IQL (expectile V and an AWR actor) and FQL (a 10-step flow and a 1-step distill). experiments.py launch runs them on 4 GPUs with CUDA MPS. experiments.py select picks the best alpha on seeds 0 and 1. report.py uses the held-out seeds 10 to 15, the cluster bootstrap and the figures." width="770">
</p>

*Read from left to right: one dataset, three agents, one launch, then the selection seeds and the report seeds.*

All three agents use two critics $`Q_{\phi_1}, Q_{\phi_2}`$ and target networks $`\bar Q_1, \bar Q_2`$ with Polyak rate 0.005.

| Agent | Critic target | Actor objective |
|---|---|---|
| SAC+BC (Haarnoja et al. 2018; Fujimoto and Gu 2021) | $`y = r + \gamma(1-d)\,\tfrac12\sum_j \bar Q_j(s', a')`$, $`a' \sim\pi(\cdot\mid s')`$ | $`-\tfrac12\sum_i Q_i(s, a_\pi) + \alpha \tfrac{1}{\lvert A\rvert}\lVert a - a_\pi\rVert^2 + \beta \log\pi(a_\pi\mid s)`$ |
| IQL (Kostrikov et al. 2021) | $`y = r + \gamma(1-d)V(s')`$; $`V`$ minimizes $`\ell_2^\tau(V(s) - \min_i \bar Q_i(s,a))`$, $`\tau = 0.9`$ | $`-\min(e^{\alpha A}, 100)\log\pi(a\mid s)`$, $`A = \min_i Q_i(s,a) - V(s)`$ |
| FQL (Park et al. 2025) | $`y = r + \gamma(1-d)\,\tfrac12\sum_j \bar Q_j(s', \mathrm{clip}(\pi_\omega(s', z)))`$ | Flow matching for $`\pi_v`$; $`-\tfrac12\sum_i Q_i(s, \mathrm{clip}(\pi_\omega)) + \alpha\tfrac{1}{\lvert A\rvert}\lVert\pi_\omega(s,z) - \pi_v(s,z)\rVert^2`$ |

Here $`\ell_2^\tau(x) = \lvert\tau - \mathbb{1}(x\gt0)\rvert x^2`$ denotes the expectile loss.
In FQL, $`\pi_v`$ integrates 10 Euler steps from Gaussian noise $`z`$ as a stop-gradient target for the one-step actor $`\pi_\omega`$.

## Prerequisites

| Item | Requirement |
|---|---|
| GPUs | One node with 4 GPUs (CUDA 12.8 driver; CUDA MPS recommended for parallel small-MLP runs) |
| Python environment | Locked uv environment from [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) under `$IMV_DATA/offline_actor_critic/venv` |
| Core packages | CPython 3.12, torch 2.9.1 (CUDA 12.8), ogbench 1.2.0, mujoco 3.4.0, numpy 2.2.6, matplotlib, pytest, tensorboard 2.20.0 |
| Datasets | `cube-single-play-v0` and `antsoccer-arena-navigate-v0` (about 630 MB under `$IMV_DATA/offline_actor_critic/ogbench_data`) |
| Notebook runtime | Repository `pora` pixi environment (NumPy, Matplotlib, ipywidgets) |
| Storage | `$IMV_DATA/offline_actor_critic/` holds `venv/`, `ogbench_data/` and `runs/`; TensorBoard uses `$TENSORBOARD_ROOT/offline_actor_critic` |

## Quickstart

Run all commands from the repository root.

1. Build the locked environment and download both OGBench datasets once on a machine with internet access:

```bash
bash reinforcement_learning/offline_actor_critic/install_env.sh
```

2. Run the 33 unit tests on CPU (26 of the losses, 7 of the Hub files):

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
OAC_ROOT=${OAC_ROOT:-$IMV_DATA/offline_actor_critic}
CUDA_VISIBLE_DEVICES="" PYTHONNOUSERSITE=1 \
  "$OAC_ROOT/venv/bin/python" -m pytest -q reinforcement_learning/offline_actor_critic/tests
```

3. Open the interactive notebook on CPU:

```bash
pixi run --frozen -e pora jupyter lab reinforcement_learning/offline_actor_critic/offline_actor_critic.ipynb
```

4. Validate the Slurm script, run a throughput pilot and submit the full 176-run sweep:

```bash
sbatch --test-only slurms/offline_actor_critic.sh
sbatch --time=01:00:00 --export=ALL,MODE=pilot slurms/offline_actor_critic.sh
sbatch slurms/offline_actor_critic.sh
```

A stopped sweep resumes automatically from each run's latest `checkpoint.pt` when resubmitted.

5. Generate the results and figures from a finished sweep:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
OAC_ROOT=${OAC_ROOT:-$IMV_DATA/offline_actor_critic}
RUN="$OAC_ROOT/runs/main"
PY="$OAC_ROOT/venv/bin/python"
PYTHONNOUSERSITE=1 "$PY" reinforcement_learning/offline_actor_critic/experiments.py select \
  --exp "$RUN/exp" --seeds 0 1 --out "$RUN/selection.json" && \
PYTHONNOUSERSITE=1 "$PY" reinforcement_learning/offline_actor_critic/report.py \
  --run "$RUN" \
  --out reinforcement_learning/offline_actor_critic/results \
  --fig reinforcement_learning/offline_actor_critic/figures
```

Alternatively, submit the Slurm report stage:

```bash
sbatch --time=00:30:00 --export=ALL,MODE=report slurms/offline_actor_critic.sh
```

6. View TensorBoard training logs:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
TENSORBOARD_ROOT=${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}
tensorboard --logdir "$TENSORBOARD_ROOT/offline_actor_critic"
```

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `offline_actor_critic`. Read `eval/success_rate` first. `critic/q_max` shows a critic that grows without a limit.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match offline_actor_critic/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions ogbench-offline-actor-critic    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

### Files

| Path | Role | Main outputs |
|---|---|---|
| [`src/agents/sacbc_agent.py`](src/agents/sacbc_agent.py) | SAC+BC critic, reparameterized actor, dual entropy beta, Polyak update | `SACBCAgent` |
| [`src/agents/iql_agent.py`](src/agents/iql_agent.py) | Expectile value loss, value/critic updates, AWR actor, Polyak update | `IQLAgent` |
| [`src/agents/fql_agent.py`](src/agents/fql_agent.py) | Flow matching velocity loss, 10-step Euler sampler, 1-step distilled actor | `FQLAgent` |
| [`src/scripts/run.py`](src/scripts/run.py) | Single-run training loop, checkpoint resume, CSV and TensorBoard logging | `eval.csv`, `train.csv`, `agent.pt`, `checkpoint.pt` |
| [`experiments.py`](experiments.py) | CLI (`plan-bench`, `plan-sweep`, `select`, `launch`, `bench-summary`) | `plan_*.jsonl`, `launch.jsonl`, `selection.json`, `bench.json` |
| [`report.py`](report.py) | Aggregates sweep runs, computes cluster-bootstrap intervals, renders PNGs | `results/summary.json`, `results/curves.csv`, `figures/*.png` |
| [`../../slurms/offline_actor_critic.sh`](../../slurms/offline_actor_critic.sh) | Whole-node CUDA MPS launcher (`MODE=pilot`, `full`, or `report`) | `$IMV_DATA/offline_actor_critic/runs/$RUN_NAME/` |
| [`offline_actor_critic.ipynb`](offline_actor_critic.ipynb) | Interactive 1-D notebook plus cluster result cells | Interactive plots and Part 1 summary |

### Experiment configuration

| Setting | Value | Source |
|---|---|---|
| Tasks | `cube-single-play-singletask-task1-v0` (200 steps), `antsoccer-arena-navigate-singletask-task1-v0` (1,000 steps) | `experiments.py` |
| Networks and optimizer | 4 x 256 MLPs, Adam lr 3e-4, batch size 256, discount 0.99, Polyak 0.005 | `src/configs/*_config.py` |
| Alpha grid | SAC+BC and FQL: cube {30, 100, 300, 1000}, antsoccer {1, 3, 10, 30}; IQL: {1, 3, 10} | `experiments.py: ALPHAS` |
| Training and eval | 1,000,000 steps; evaluate 50 episodes every 100,000 steps | `slurms/offline_actor_critic.sh` |
| Seed split | Selection seeds `0 1`; held-out report seeds `10 11 12 13 14 15` | `slurms/offline_actor_critic.sh` |
| Selection rule | Highest mean over selection seeds of the last 3 evaluations | `experiments.py: cmd_select` |
| Slurm overrides | `MODE`, `OAC_ROOT`, `RUN_NAME`, `SLOTS` (default 24), `MPS` (default 1), `STEPS`, `OUT_DIR` | `slurms/offline_actor_critic.sh` |

### Changes from the upstream starter code

Each edit in `src/` carries a `Lesson change` comment:
- `src/agents/{sacbc,iql,fql}_agent.py`: fill in every algorithm update and Polyak target update.
- `src/scripts/run.py`: disable Weights and Biases by default, drop the cloud launcher and add TensorBoard logging.
- `src/configs/{sacbc,iql,fql}_config.py`: read the dataset directory from `OGBENCH_DATA_DIR`.
- `pyproject.toml` and `uv.lock`: remove `modal` and add `pytest` and `tensorboard==2.20.0`.

## Verification

### Unit tests

All 26 unit tests in [`tests/test_losses.py`](tests/test_losses.py) pass on CPU in 18.8 s.
Each test replaces MLPs with known linear stubs and checks every agent output against an independent NumPy calculation.

| Equation or invariant | Code (`src/agents/`) | Test (`tests/test_losses.py`) |
|---|---|---|
| SAC+BC critic target and loss | `sacbc_agent.py: update_q` | `test_bellman_target_by_hand`, `test_sacbc_critic_loss` |
| SAC+BC actor loss and gradient | `sacbc_agent.py: update_actor` | `test_sacbc_actor_loss_terms`, `test_sacbc_actor_gradient_reaches_the_actor_through_q` |
| IQL expectile regression | `iql_agent.py: iql_expectile_loss, update_v` | `test_expectile_loss_by_hand`, `test_expectile_loss_minimizer_is_the_tau_expectile`, `test_iql_value_loss` |
| IQL critic and AWR actor | `iql_agent.py: update_q, update_actor` | `test_iql_critic_loss`, `test_iql_awr_weights_and_actor_loss`, `test_iql_alpha_zero_is_behavior_cloning` |
| FQL flow matching and Euler sampler | `fql_agent.py: update_bc_actor, get_bc_action` | `test_fql_flow_matching_loss`, `test_euler_flow_reaches_the_single_data_action`, `test_euler_flow_with_a_constant_field_and_the_clip` |
| FQL critic and one-step actor | `fql_agent.py: update_q, update_onestep_actor` | `test_fql_critic_loss_uses_the_clipped_onestep_action`, `test_fql_onestep_distillation_and_q_terms`, `test_fql_flow_target_gets_no_gradient` |
| Target Polyak averaging | `*_agent.py: update_target_critic` | `test_polyak_update` (all 3 agents) |
| Evaluation action sampling | `*_agent.py: get_action` | `test_evaluation_actions` |
| Full 4 x 256 MLP update | `*_agent.py: update` | `test_full_update_with_the_course_networks` (all 3 agents) |

### Pilot throughput benchmark

Slurm job `26235810` ran `MODE=pilot` (15,000 steps per run on 4 x NVIDIA H200 NVL, 128 cores).
`bench.json` records steady throughput between 30 % and 100 % of training steps:

| GPU | Layout | Parallel runs | Total GPU steps/s | Mean steps/s per run |
|---:|---|---:|---:|---:|
| 0 | `8:mps` | 8 | 1,651.4 | 206.4 |
| 1 | `16:mps` | 16 | 2,284.1 | 142.8 |
| 2 | `24:mps` | 24 | 2,259.4 | 94.1 |
| 3 | `16:plain` | 16 | 432.1 | 27.0 |

CUDA MPS raises per-GPU throughput by 5.3x at 16 concurrent processes (2,284.1 against 432.1 steps/s).

### Full sweep results

Slurm job `26236138` ran the 176 runs on 4 x NVIDIA H200 NVL (44 slots per GPU, CUDA MPS).
All 176 runs ended with exit code 0. The sweep stage took 10 h 19 min.
The stages `check`, `plan_sweep`, `sweep`, `select` and `report` each ended with exit code 0.
All numbers below come from [`results/summary.json`](results/summary.json).

The report seeds 10 to 15 did not take part in the selection of $`\alpha`$.
Each seed runs 50 evaluation episodes after 1,000,000 steps, so each row pools 300 episodes.
The interval is a 95 % cluster bootstrap that resamples whole seeds.

| Task | Agent | Selected $`\alpha`$ | Final success | 95 % interval | Seeds 10 to 15 (%) | Best evaluation in training |
|---|---|---:|---:|---|---|---:|
| cube-single | FQL | 100 | 94.7 % | [90.7, 98.0] | 98, 100, 98, 86, 92, 94 | 99.3 % |
| cube-single | SAC+BC | 300 | 93.3 % | [90.3, 95.3] | 94, 86, 96, 94, 94, 96 | 99.3 % |
| cube-single | IQL | 1 | 90.3 % | [85.7, 93.7] | 90, 92, 80, 90, 96, 94 | 98.0 % |
| antsoccer | FQL | 10 | 41.0 % | [33.0, 51.0] | 48, 36, 36, 26, 62, 38 | 53.7 % |
| antsoccer | IQL | 10 | 20.3 % | [13.7, 27.3] | 34, 10, 22, 12, 28, 16 | 29.7 % |
| antsoccer | SAC+BC | 10 | 14.7 % | [9.7, 20.3] | 10, 26, 8, 22, 10, 12 | 30.0 % |

![Success during training of the selected settings on the report seeds](figures/success_curves.png)

| Finding | Evidence |
|---|---|
| The cube task does not rank the agents. | The three intervals overlap: FQL [90.7, 98.0], SAC+BC [90.3, 95.3], IQL [85.7, 93.7]. |
| FQL is the best agent on antsoccer. | FQL [33.0, 51.0] lies above IQL [13.7, 27.3] and SAC+BC [9.7, 20.3]. |
| SAC+BC loses success late on antsoccer. | Its best evaluation in training is 30.0 %. Its final success is 14.7 %. |
| The last evaluation is lower than the best one for every agent. | See the last column. A report of the best evaluation would overstate each agent. |

The sweep shows how much each agent depends on $`\alpha`$.
Each cell pools the 8 seeds of one setting (selection seeds and report seeds).

| Agent | Task | Final success for each $`\alpha`$ (8 seeds, selected value in bold) |
|---|---|---|
| SAC+BC | cube-single | 30: 66.8 %, 100: 92.3 %, **300: 94.3 %**, 1000: 75.8 % |
| SAC+BC | antsoccer | 1: 1.0 %, 3: 13.8 %, **10: 17.0 %**, 30: 2.3 % |
| IQL | cube-single | **1: 91.5 %**, 3: 80.8 %, 10: 84.0 % |
| IQL | antsoccer | 1: 10.0 %, 3: 13.5 %, **10: 19.8 %** |
| FQL | cube-single | 30: 52.3 %, **100: 95.3 %**, 300: 97.8 %, 1000: 94.3 % |
| FQL | antsoccer | 1: 0.5 %, 3: 17.3 %, **10: 44.5 %**, 30: 5.8 % |

![Success during training for each alpha, mean over 8 seeds](figures/alpha_sweep.png)

| Finding | Evidence |
|---|---|
| SAC+BC and FQL need the right $`\alpha`$. | On antsoccer, FQL falls from 44.5 % at $`\alpha = 10`$ to 17.3 % at 3 and 5.8 % at 30. |
| IQL depends least on $`\alpha`$. | Its range is 80.8 % to 91.5 % on cube and 10.0 % to 19.8 % on antsoccer. |
| Too little weight on the data fails as well as too much. | SAC+BC on cube: 66.8 % at $`\alpha = 30`$, 94.3 % at 300, 75.8 % at 1000. |
| Two selection seeds can tie. | FQL on cube: $`\alpha = 100`$ and 300 both score 0.977. The rule keeps the first value. Over 8 seeds, 300 reaches 97.8 % and 100 reaches 95.3 %. |

The reward is -1 for each step and 0 at the goal. With discount 0.99, a true Q value lies between -100 and 0.
The critics stay near this range on the report seeds (statistics of the last training step):

| Task | Agent | Lowest Q | Mean Q | Highest Q |
|---|---|---:|---:|---:|
| cube-single | FQL | -52.3 | -28.7 | 0.05 |
| cube-single | SAC+BC | -71.4 | -42.5 | 0.20 |
| cube-single | IQL | -55.7 | -42.7 | 0.14 |
| antsoccer | FQL | -101.4 | -88.7 | -14.93 |
| antsoccer | IQL | -98.9 | -67.4 | -7.58 |
| antsoccer | SAC+BC | -99.8 | -94.5 | -17.81 |

Other checks:

- Notebook: [`offline_actor_critic.ipynb`](offline_actor_critic.ipynb) holds its executed outputs. Part 1 reads `results/summary.json` and `results/curves.csv`.
- TensorBoard: this sweep wrote CSV logs. A new submission also writes event files to `$TENSORBOARD_ROOT/offline_actor_critic/`.

### Sources

- Berkeley CS 185/285 Deep RL, Spring 2026, offline RL assignment ([PDF](https://rail.eecs.berkeley.edu/deeprlcourse/static/homeworks/hw5.pdf)), starter commit `59e40fc035374fd9b29195a4c3bef02690b515b5` (MIT, [`src/LICENSE`](src/LICENSE)).
- T. Haarnoja et al., "Soft Actor-Critic: Off-Policy Maximum Entropy Deep Reinforcement Learning with a Stochastic Actor", [arXiv 1801.01290](https://arxiv.org/abs/1801.01290).
- S. Fujimoto and S. S. Gu, "A Minimalist Approach to Offline Reinforcement Learning", [arXiv 2106.06860](https://arxiv.org/abs/2106.06860).
- I. Kostrikov, A. Nair and S. Levine, "Offline Reinforcement Learning with Implicit Q-Learning", [arXiv 2110.06169](https://arxiv.org/abs/2110.06169).
- X. B. Peng et al., "Advantage-Weighted Regression: Simple and Scalable Off-Policy Reinforcement Learning", [arXiv 1910.00177](https://arxiv.org/abs/1910.00177).
- Y. Lipman et al., "Flow Matching for Generative Modeling", [arXiv 2210.02747](https://arxiv.org/abs/2210.02747).
- S. Park, Q. Li and S. Levine, "Flow Q-Learning", [arXiv 2502.02538](https://arxiv.org/abs/2502.02538).
- S. Park et al., "OGBench: Benchmarking Offline Goal-Conditioned RL", [arXiv 2410.20092](https://arxiv.org/abs/2410.20092).

Related lessons:
- Tabular conservative Q-learning: [`../offline_rl/README.md`](../offline_rl/README.md).
- Offline-to-online fine-tuning: [`../offline_to_online/README.md`](../offline_to_online/README.md).
- Actor-critic for LLM agents: [`../llm_agent_rl/README.md`](../llm_agent_rl/README.md).
- Interactive offline RL overestimation notebook: [`../../interactive_math/rl/10_offline_rl.py`](../../interactive_math/rl/10_offline_rl.py).
- The notebook [`interactive_math/rl/12_offline_actor_critic.py`](../../interactive_math/rl/12_offline_actor_critic.py) shows why a Gaussian policy with a BC penalty lands between two modes.
- The 36 final policies are on the Hugging Face Hub: [`anatolicvs/ogbench-offline-actor-critic`](https://huggingface.co/anatolicvs/ogbench-offline-actor-critic). The Kaggle notebook [`../kaggle/offline_rl_ogbench_hub.ipynb`](../kaggle/offline_rl_ogbench_hub.ipynb) loads and evaluates them.
