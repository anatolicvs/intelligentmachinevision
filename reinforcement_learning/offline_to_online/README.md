# Offline to Online RL in MuJoCo

## Overview

A policy first learns from a fixed offline dataset for 500k updates.
Then the policy acts in MuJoCo for 100k online steps.
At step 500k, the data distribution shifts from offline demonstrations to online rollouts.
This shift causes a sharp drop in success rate, called the unlearning dip.
The notebook [`interactive_math/rl/13_offline_to_online.py`](../../interactive_math/rl/13_offline_to_online.py) derives the unlearning dip, the chunk backup and best-of-N selection in exact small models.

The 112 policies of Part III are on the Hugging Face Hub: [`anatolicvs/ogbench-offline-to-online`](https://huggingface.co/anatolicvs/ogbench-offline-to-online). The notebook [`../kaggle/offline_to_online_ogbench_hub.ipynb`](../kaggle/offline_to_online_ogbench_hub.ipynb) evaluates them.

This lesson compares eight offline-to-online methods on three OGBench MuJoCo tasks.
Seven methods come from the handout. The eighth method is our own chunked FQL agent (`QCFQLAgent`).
It combines action chunking, best-of-N selection and symmetric offline-online batches.

| Item | Value | Source |
|---|---|---|
| Question | Which method avoids the unlearning dip and improves online? | U1 |
| Tasks | `cube-single`, `cube-double`, `antsoccer-arena-navigate`, task 1 each, 1M transitions | U1, P1 |
| Algorithms | SAC+BC, FQL, FQL + offline data, FQL + WSRL, IFQL, DSRL, QSM, QCFQL | U1, ours |
| Code | `src/` from the course starter (MIT) with all TODOs solved; `src/agents/qcfql_agent.py` | U2, ours |
| Tests | `tests/`: 70 unit tests covering losses, targets, chunks, runner claims, run locks, CUDA graphs, released policies | ours |
| Presentation | [`offline_to_online.ipynb`](offline_to_online.ipynb): interactive sliders, results, reveal.js slides | ours |
| Deployment | [`deploy.py`](deploy.py): unseen episode seeds, MuJoCo videos, GPU and CPU latency | ours |
| Slurm | [`slurms/offline_to_online.sh`](../../slurms/offline_to_online.sh), [`slurms/offline_to_online_deploy.sh`](../../slurms/offline_to_online_deploy.sh) | ours |

### Terms

| Term | Definition |
|---|---|
| Offline phase | Gradient updates from the fixed dataset only, with no environment interaction. |
| Online phase | Environment rollouts stored in a replay buffer with continual gradient updates. |
| BC weight $`\alpha`$ | Weight of the behavior-cloning penalty that keeps actions near data actions. |
| Unlearning dip | Success rate at step 500k minus the lowest evaluation in steps 500k to 520k. |
| Flow policy | Velocity network $`v(s, x, t)`$ integrated for 10 Euler steps from Gaussian noise. |
| Action chunk | Sequence of $`h`$ consecutive actions predicted once and played open loop. |
| Success rate | Share of evaluation episodes reaching the goal (25 mid-run, 100 final). |

## Core Architecture

<p align="center">
  <img src="assets/flow_rl-offline-to-online-waves.png" alt="The OGBench dataset has 1M transitions. The offline phase runs 500k updates and writes agent_offline.pt. The online phase runs 100k env steps from it, directly or through the wave 2 variants (retain K, WSRL W). It writes eval.csv, agent.pt and done.json. Wave 3 runs 8 fresh seeds and an ablation; report.py makes the tables and plots in results/, deploy.py tests unseen seeds, the latency and makes GIFs." width="770">
</p>

*Read the top row from left to right, then the lower rows from right to left. The arrow over wave 2 is the direct way to the online phase.*

### Algorithms

Let $`B`$ be a batch of $`(s, a, r, s', d)`$ transitions with terminal flag $`d`$.
Target critics $`\bar Q`$ track critics $`Q`$ by Polyak averaging with rate 0.005.
Each network uses four 512-unit layers with layer normalization.

| Method | Critic target $`y`$ | Actor objective (minimized) | Source |
|---|---|---|---|
| SAC+BC | $`r + \gamma(1-d)\tfrac12\sum_j \bar Q_j(s', a')`$, $`a' \sim \pi(s')`$ | $`-\tfrac12\sum_j Q_j(s,\tilde a) + \alpha\tfrac{1}{\lvert A\rvert}\lVert\tilde a - a\rVert^2 + \beta\log\pi(\tilde a\mid s)`$ | U1 Eqs. 1-4 |
| FQL | $`r + \gamma(1-d)\tfrac12\sum_j \bar Q_j(s', \mu(s', z'))`$ | Flow BC $`\lVert v(s, x_t, t) - (a-z)\rVert^2`$; one-step $`\alpha\lVert\mu(s,z) - a^{\text{flow}}\rVert^2 - \tfrac12\sum_j Q_j`$ | P2, U1 |
| IFQL | $`r + \gamma(1-d)V(s')`$, expectile fit $`V`$ to $`\min_j \bar Q_j`$ | Flow BC only; acts via best of $`N`$ flow samples under $`\min_j Q_j`$ | P3, U1 |
| DSRL | $`r + \gamma(1-d)\tfrac12\sum_j \bar Q_j(s', a^{\text{flow}}(s', \sigma_z w'))`$ | Noise actor $`\alpha\log\pi_w(w\mid s) - Q_w(s,\sigma_z w)`$; $`Q_w`$ fits $`Q(s, a^{\text{flow}})`$ | P4, U1 |
| QSM | $`r + \gamma(1-d)\min_j \bar Q_j(s', a')`$, DDPM $`a'`$ | $`\lVert -\epsilon_\theta(s, a_t, t) - \eta\nabla_a Q(s, a_t)\rVert^2 + \alpha\lVert\epsilon_\theta - \epsilon\rVert^2`$ | P5, U1 |
| QCFQL | Chunk backup $`R_h + \gamma^h(1-d_h)\tfrac12\sum_j \bar Q_j(s_{+h}, \mu(s_{+h}, z'))`$ | Chunk FQL; acts via best of $`N`$ one-step chunks under mean $`Q`$ | P7, P8, ours |

Key implementation details verified by `tests/`:

* Flow matching samples $`x_t = (1-t)z + ta`$ with $`z \sim N(0,I)`$ and $`t \sim U[0,1]`$.
* SAC+BC tunes $`\beta`$ to target entropy $`-\lvert A\rvert/2`$; DSRL tunes $`\alpha`$ to $`-\lvert A\rvert`$.
* IFQL minimizes $`\lvert\tau - 1(Q-V \lt 0)\rvert(Q-V)^2`$ with expectile $`\tau`$.
* QSM uses a 10-step cosine schedule ($`s=0.08`$) with inverse temperature $`\eta`$.
* The DDPM sampler of QSM clips the action to $`[-1, 1]`$ after each step, as the public code of P10 does.
* Section 4.1 copies $`K`$ offline transitions into the online buffer before online step 1.
* Section 4.2 (WSRL) runs the offline policy for $`W`$ steps with no gradient updates.

### Own Method: Chunked FQL (QCFQL)

Long-horizon tasks such as `cube-double` require up to 500 control steps.
Chunking collapses $`h`$ steps into one backup with discount $`\gamma^h`$, accelerating reward propagation.
Symmetric sampling keeps offline data in every online batch so the critic stays anchored.

| Component | Behavior | Default | Source |
|---|---|---|---|
| Action chunks | Actor and critic operate on $`h \cdot \lvert A\rvert`$ vectors inside one episode | $`h = 5`$ | P7 |
| Best-of-N | One-step policy draws $`N`$ chunks; mean critic picks the highest value | $`N = 16`$ | P7, ours |
| Symmetric batches | Each online batch draws 50 % offline chunks and 50 % online chunks | `offline_ratio=0.5` | P8 |
| CUDA graph | `GraphedUpdate` replays each full update step as one CUDA graph | `cuda_graph=1` | ours |

Setting $`h = 1`$, $`N = 1`$ and `offline_ratio=0.0` recovers standard FQL.

## Prerequisites

| Item | Requirement |
|---|---|
| Python | 3.11.15 managed by `uv` from [`pyproject.toml`](pyproject.toml) and [`uv.lock`](uv.lock) |
| Core packages | `torch 2.9.1+cu128`, `mujoco 3.4.0`, `ogbench 1.2.0`, `gymnasium 1.2.3`, `numpy 2.2.6`, `tensorboard 2.20.0` |
| Notebook group | `ipywidgets 8.1.9`, `jupyterlab 4.6.7`, `nbconvert 7.18.0`, `ipykernel 7.4.0` |
| Datasets | `cube-single-play-v0.npz` (`80f3b6fd27f4f9d9`), `cube-double-play-v0.npz` (`a73d1a33d029cedb`), `antsoccer-arena-navigate-v0.npz` (`8bff51c5cd6f3134`) |
| Data root | Set `IMV_DATA` (default `~/imv_data`); datasets and venv live under `$IMV_DATA/offline_to_online` |

1. Create the `uv` environment with notebook tools from this lesson directory.

```bash
cd reinforcement_learning/offline_to_online
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
UV_PROJECT_ENVIRONMENT="$O2O/venv" uv sync --frozen --no-install-project --group notebook --python 3.11
```

2. Download the three OGBench datasets once on a machine with internet access.

```bash
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
PY="$O2O/venv/bin/python"
"$PY" -c "import ogbench
for n in ['cube-single-play-singletask-task1-v0', 'cube-double-play-singletask-task1-v0',
          'antsoccer-arena-navigate-singletask-task1-v0']:
    ogbench.make_env_and_datasets(n, dataset_dir='$O2O/ogbench_data')"
```

## Quickstart

1. Run the unit test suite from `reinforcement_learning/offline_to_online`.

```bash
cd reinforcement_learning/offline_to_online
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
PYTHONNOUSERSITE=1 "$O2O/venv/bin/python" -m unittest discover -s tests -v
```

2. Run a short FQL sanity training run (2k offline updates, 1k online steps).

```bash
cd reinforcement_learning/offline_to_online
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
PY="$O2O/venv/bin/python"
OGBENCH_DATA_DIR="$O2O/ogbench_data" PYTHONPATH=src "$PY" src/scripts/train_offline_online.py \
  --run_group quick --base_config fql --env_name cube-single-play-singletask-task1-v0 \
  --seed 0 --alpha 300 --offline_training_steps 2000 --online_training_steps 1000 \
  --eval_interval 1000 --num_eval_trajectories 5 --log_interval 500 --save_root "$O2O/exp"
```

3. Build tables and figures from finished runs.

```bash
cd reinforcement_learning/offline_to_online
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
PYTHONNOUSERSITE=1 "$O2O/venv/bin/python" report.py --runs "$O2O/runs/main" --out results
```

4. Deploy a trained checkpoint in MuJoCo on unseen episode seeds.

```bash
cd reinforcement_learning/offline_to_online
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
RUN_DIR="$O2O/runs/main/s3_yours/cube-single_full_sd0_a300.0_online_offline"
MUJOCO_GL=egl OGBENCH_DATA_DIR="$O2O/ogbench_data" PYTHONNOUSERSITE=1 "$O2O/venv/bin/python" deploy.py \
  --run_dir "$RUN_DIR" --episodes 50 --out "$O2O/deploy/quickstart"
```

5. Export the interactive notebook as reveal.js slides.

```bash
cd reinforcement_learning/offline_to_online
O2O="${IMV_DATA:-$HOME/imv_data}/offline_to_online"
O2O_STATIC=1 OGBENCH_DATA_DIR="$O2O/ogbench_data" PYTHONNOUSERSITE=1 \
  "$O2O/venv/bin/jupyter" nbconvert --to slides --execute offline_to_online.ipynb
```

6. Submit the full multi-stage experiment and deployment workflow via Slurm from the repository root.

```bash
sbatch --test-only slurms/offline_to_online.sh
sbatch --time=0-00:35:00 --export=ALL,STAGE=pilot slurms/offline_to_online.sh
sbatch --time=1-00:00:00 --export=ALL,STAGE=wave1+wave3 slurms/offline_to_online.sh
sbatch slurms/offline_to_online_deploy.sh
```

`STAGE=wave1+wave3` runs both stages in one job. Wave 3 starts only when wave 1 ends without a failed run.
Submit the deployment job after the training job ends.

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `offline_to_online`. Read `eval/success_rate` first. `train/critic/q_max` shows a critic that grows without a limit.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match offline_to_online/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions ogbench-offline-to-online    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

### Scripts and Entry Points

| File | Command | Purpose |
|---|---|---|
| `src/scripts/train_offline_online.py` | `--base_config fql --env_name ...` | Runs offline training, online fine-tuning, TensorBoard logging and checkpoints. |
| [`experiments.py`](experiments.py) | `list STAGE` / `run STAGE --out DIR` | Schedules `smoke`, `pilot`, `wave1`, `wave2` or `wave3` across GPUs with claims and run locks. |
| [`report.py`](report.py) | `--runs DIR --out results` | Aggregates finished runs (`done.json`) into `results.json`, `tables.md` and PNG plots. |
| [`deploy.py`](deploy.py) | `--run_dir DIR ...` / `--summarize OUT` | Evaluates checkpoints on unseen seeds (100000+), measures latency and writes MP4/GIF rollouts. |
| [`monitor_summary.py`](monitor_summary.py) | `MON_DIR [--runs DIR]` | Summarizes GPU utilization, VRAM peak, CPU load and update throughput. |
| [`teach.py`](teach.py) | imported by notebook and tests | Computes exact 1-D math primitives behind the presentation sliders. |

### Experiment Stages

| Stage | Runs | Description |
|---|---|---|
| `smoke` | 21 | 2k offline and 1k online steps per agent across all three environments. |
| `pilot` | `4 * PER_GPU` | 20k offline and 5k online steps load test across one 4-GPU node. |
| `wave1` | 176 + 36 deferred | Selection grids (seeds 0, 1); auto-launches `wave2` once FQL finishes step 500k. |
| `wave2` | 36 | Section 4.1 (`offline_data`) and Section 4.2 (`wsrl_steps`) from best offline FQL. |
| `wave3` | 160 | Best configuration per method on 8 fresh seeds (2-9) plus QCFQL ablations. |

### One Writer for One Run

Several jobs can work on the same stage folder. Two rules keep each run folder with one writer.

| Rule | Mechanism | Code |
|---|---|---|
| A training process owns its run folder. | It creates `run.lock` with `O_EXCL` and refreshes the file time every 30 s. A second process stops with exit code 75. | `src/infrastructure/run_lock.py` |
| A lock without an owner is free again. | A lock that is older than 600 s counts as stale. The next process takes it over. | `run_lock.py: STALE_S` |
| The runner does not start a run that is in work. | It skips a run with a fresh lock and checks again every 60 s. It starts the run only if no `done.json` appears. | `experiments.py: run_locked, execute` |
| The runner reads only complete log lines. | It skips a line that has no line end, a wrong field count or a value that is no number. | `src/infrastructure/csv_rows.py` |
| The runner does not leave processes behind. | When the runner ends by an error or a signal, it stops its training processes first. | `experiments.py: stop_children` |
| A job runs a copy of the code. | The Slurm script copies `experiments.py` and `src/` into `runs/main/code_<job id>/`. A later edit cannot change a run in progress. | `slurms/offline_to_online.sh` |

### Key Environment Variables

| Variable | Default | Effect |
|---|---|---|
| `IMV_DATA` | `~/imv_data` | Base data directory holding `offline_to_online/` and `tensorboard/`. |
| `TENSORBOARD_ROOT` | `$IMV_DATA/tensorboard` | Root for TensorBoard event files (`$TENSORBOARD_ROOT/offline_to_online/<run>`). |
| `OGBENCH_DATA_DIR` | `$IMV_DATA/offline_to_online/ogbench_data` | Path to `.npz` datasets (staged to `/dev/shm` in Slurm runs). |
| `PER_GPU` | `44` | Concurrent training processes per GPU under CUDA MPS; capped to 90 % GPU memory. |
| `O2O_STATIC` | unset | Set `1` to render static plots in `offline_to_online.ipynb` for slide export. |

## Verification

### Unit Tests

All 70 unit tests in `tests/` pass on GPU (0 skipped).
On a CPU-only node, 69 tests pass and 1 CUDA-graph parity test skips.

| Test file | Count | Checks |
|---|---|---|
| `tests/test_agents.py` | 21 | SAC+BC, FQL, IFQL, DSRL, QSM losses, Polyak updates, LayerNorm, DDPM schedule and sampler |
| `tests/test_deploy.py` | 3 | Wilson 95 % intervals, checkpoint name parsing, pooled summary rows |
| `tests/test_experiments.py` | 18 | Wave 1 size (176), claims, memory capping, deferred filtering, complete-row reader, run locks, runner stop |
| `tests/test_run_lock.py` | 5 | Lock owner, refusal of a second process, takeover of a stale lock, heartbeat |
| `tests/test_teach.py` | 7 | 1-D BC trade-off, offline share, expectiles, best-of-N PMF, flow map, chunks |
| `tests/test_training.py` | 13 | Chunk buffers, WSRL warmup, UTD, symmetric batches, TensorBoard, CUDA graph parity |

### Multi-Process GPU Throughput Pilots

Each pilot runs 20k offline updates and 5k online steps across 4 H200 NVL GPUs (128 cores) with CUDA MPS.

| Runs per GPU | Update path | Node updates/s | GPU use (mean of 4) | GPU memory peak | CPU busy |
|---|---|---|---|---|---|
| 28 | eager PyTorch | 2364 | 86 % | 24 % | 30 % |
| 36 | one CUDA graph per update | 3870 | 89 % | 35 % | 34 % |
| 48 | CUDA graph + TF32 | 4736 | 80 % | 47 % | 37 % |

The largest training job ran 282 runs in 8 h 50 min on one node of this type.
It did 5422 updates per second at a mean GPU use of 95 %.

### Measured Training Results

All numbers in this section come from `results/results.json` and `results/deploy.json`.
`report.py` builds these files, [`results/tables.md`](results/tables.md) and the figures from the run folders.
The set has 372 runs. Each run has 500k offline updates and 100k online steps.
212 runs use the selection seeds 0 and 1. 160 runs use the fresh seeds 2 to 9.
Final success is the success rate of 100 evaluation episodes at the end of a run.
A value with ± is the mean of 8 seeds with its 95 % confidence interval.

#### Comparison With the Handout

The handout (U1) gives a success rate that each method must exceed.
Each row is the configuration with the highest value for that method and task.
Each value is the mean of the seeds 0 and 1.

| Method | Task | When | Handout lower limit (%) | Measured (%) | Configuration |
|---|---|---|---|---|---|
| SAC+BC | `cube-single` | Step 500k | 75 | 96 | `a300` |
| FQL | `cube-single` | Step 500k | 80 | 90 | `a300` |
| FQL | `cube-double` | Step 500k | 30 | 40 | `a300` |
| FQL | `antsoccer` | Step 500k | 30 | 40 | `a10` |
| IFQL | `cube-single` | Step 500k | 60 | 82 | `e0.95` |
| IFQL | `cube-double` | Step 500k | 20 | 62 | `e0.95` |
| IFQL | `antsoccer` | Step 500k | 15 | 30 | `e0.9` |
| DSRL | `cube-single` | Step 500k | 70 | 92 | `n1.0` |
| DSRL | `cube-double` | Step 500k | 10 | 70 | `n0.8` |
| DSRL | `antsoccer` | Step 500k | 5 | 40 | `n0.8` |
| QSM | `cube-single` | Step 500k | 50 | 90 | `i10_a100` |
| QSM | `cube-double` | Step 500k | 10 | 34 | `i10_a100` |
| QSM | `antsoccer` | Step 500k | 35 | 24 | `i100_a100` |
| QCFQL (own) | `cube-double` | End of the run | 95 | 100 | `utd2` |
| QCFQL (own) | `antsoccer` | End of the run | 45 | 59 | `c10` |

QSM on `antsoccer` gives 24 % at step 500k. The handout value is 35 %.
In the offline phase, the mean of the two seeds of `i10_a10` goes up to 34 % (step 450k).
All other values are above the handout limits.

#### Part I: BC Weight on `cube-single`

| Method | Configuration | Success at 500k (%) | Dip (points) | Final success (%) | Final of each seed (%) |
|---|---|---|---|---|---|
| SAC+BC | `a30` | 70 | 34 | 98 | 97, 98 |
| SAC+BC | `a100` | 92 | 6 | 97 | 95, 99 |
| SAC+BC | `a300` | 96 | 8 | 93 | 92, 94 |
| SAC+BC | `a1000` | 82 | 30 | 52 | 69, 35 |
| FQL | `a10` | 16 | 16 | 8 | 17, 0 |
| FQL | `a30` | 66 | 56 | 31 | 32, 30 |
| FQL | `a100` | 86 | 46 | 67 | 63, 71 |
| FQL | `a300` | 90 | 14 | 88 | 81, 94 |
| FQL | `a1000` | 90 | 8 | 96 | 97, 96 |

![Part I: success rate on cube-single](results/part1_cube_single.png)

![Part I: critic values at the switch to the online phase](results/part1_switch.png)

A low BC weight gives a large dip. FQL with `a30` loses 56 points in the first 20k online steps.
For SAC+BC with `a30`, the mean Q falls from -22 to -42 and -39 in these steps (two seeds).
The critic loss rises from 0.6 to 3.0 and 3.8.
SAC+BC with the highest BC weight `a1000` falls from 82 % at step 500k to 52 % at the end.

#### Part II: Best Configuration of Each Method

Each row is the configuration with the highest final success (seeds 0 and 1).

| Task | Method | Best configuration | Success at 500k (%) | Dip (points) | Final success (%) | Final of each seed (%) |
|---|---|---|---|---|---|---|
| `cube-single` | SAC+BC | `a30` | 70 | 34 | 98 | 97, 98 |
| `cube-single` | FQL | `a1000` | 90 | 8 | 96 | 97, 96 |
| `cube-single` | FQL + offline data | `a300_k100000` | 90 | -6 | 100 | 100, 99 |
| `cube-single` | FQL + WSRL | `a300_w1000` | 90 | 12 | 98 | 98, 97 |
| `cube-single` | IFQL | `e0.95` | 82 | 36 | 94 | 93, 94 |
| `cube-single` | DSRL | `n1.0` | 92 | 8 | 80 | 86, 75 |
| `cube-single` | QSM | `i10_a100` | 90 | 4 | 100 | 100, 99 |
| `cube-single` | QCFQL (own) | `c10` | 84 | -16 | 100 | 100, 100 |
| `cube-double` | SAC+BC | `a30` | 18 | 10 | 24 | 1, 48 |
| `cube-double` | FQL | `a1000` | 8 | 8 | 2 | 0, 5 |
| `cube-double` | FQL + offline data | `a300_k100000` | 40 | -4 | 95 | 96, 94 |
| `cube-double` | FQL + WSRL | `a300_w20000` | 40 | 10 | 44 | 48, 41 |
| `cube-double` | IFQL | `e0.95` | 62 | 36 | 34 | 64, 4 |
| `cube-double` | DSRL | `n0.8` | 70 | 46 | 24 | 48, 0 |
| `cube-double` | QSM | `i30_a100` | 8 | 8 | 2 | 0, 5 |
| `cube-double` | QCFQL (own) | `utd2` | 70 | -24 | 100 | 99, 100 |
| `antsoccer` | SAC+BC | `a30` | 4 | 4 | 0 | 1, 0 |
| `antsoccer` | FQL | `a30` | 4 | 2 | 2 | 0, 3 |
| `antsoccer` | FQL + offline data | `a10_k1000000` | 40 | 0 | 62 | 60, 65 |
| `antsoccer` | FQL + WSRL | `a10_w20000` | 40 | -2 | 20 | 16, 24 |
| `antsoccer` | IFQL | `e0.85` | 20 | 16 | 2 | 4, 1 |
| `antsoccer` | DSRL | `n1.0` | 20 | 20 | 2 | 2, 2 |
| `antsoccer` | QSM | `i10_a10` | 20 | 20 | 0 | 1, 0 |
| `antsoccer` | QCFQL (own) | `c10` | 0 | -6 | 59 | 59, 59 |

![Section 4.1: offline data in the online buffer](results/part2_offline_data.png)

![Section 4.2: WSRL](results/part2_wsrl.png)

![Section 4.5: QSM](results/part2_qsm.png)

Of the handout methods, FQL with offline data in the online buffer is the best on the two hard tasks.
With it, FQL ends at 95 % on `cube-double` and at 62 % on `antsoccer`. Without it, FQL ends at 2 % on each task.
QSM ends at 100 % on `cube-single`. On the two hard tasks, its online phase ends at 2 % and 0 %.
The figures of the other sweeps are in [`results/`](results/).

#### Part III: Seven Methods on Fresh Seeds

Each method uses its best configuration of Part II on 8 seeds that the selection did not use.
Of SAC+BC and FQL, the table has the method with the higher final success, as the handout specifies.

| Task | Method | Configuration | Success at 500k (%) | Dip (points) | Final success (%) | Final of each seed (%) |
|---|---|---|---|---|---|---|
| `cube-double` | SAC+BC | `a30` | 20 | 14 | 14 ± 13 | 46, 2, 21, 0, 0, 17, 5, 17 |
| `cube-double` | FQL + offline data | `a300_k100000` | 40 | -16 | 92 ± 7 | 95, 83, 98, 99, 95, 97, 76, 93 |
| `cube-double` | FQL + WSRL | `a300_w20000` | 61 | 10 | 78 ± 6 | 81, 82, 71, 85, 64, 81, 85, 79 |
| `cube-double` | IFQL | `e0.95` | 28 | 21 | 17 ± 25 | 0, 9, 40, 0, 0, 3, 0, 82 |
| `cube-double` | DSRL | `n0.8` | 52 | 41 | 13 ± 17 | 0, 0, 30, 5, 0, 57, 11, 2 |
| `cube-double` | QSM | `i30_a100` | 10 | 10 | 0 ± 0 | 0, 0, 0, 0, 0, 0, 0, 0 |
| `cube-double` | QCFQL (own) | `utd2` | 46 | -30 | 99 ± 1 | 100, 98, 99, 100, 100, 96, 100, 98 |
| `antsoccer` | FQL | `a30` | 6 | 6 | 0 ± 0 | 0, 0, 0, 0, 1, 0, 0, 0 |
| `antsoccer` | FQL + offline data | `a10_k1000000` | 60 | 16 | 59 ± 8 | 60, 44, 57, 61, 68, 51, 76, 56 |
| `antsoccer` | FQL + WSRL | `a10_w20000` | 64 | 9 | 39 ± 8 | 48, 45, 43, 18, 41, 40, 31, 44 |
| `antsoccer` | IFQL | `e0.85` | 24 | 24 | 1 ± 2 | 0, 6, 0, 0, 1, 0, 0, 4 |
| `antsoccer` | DSRL | `n1.0` | 25 | 25 | 0 ± 0 | 0, 0, 0, 0, 0, 0, 0, 0 |
| `antsoccer` | QSM | `i10_a10` | 28 | 28 | 0 ± 0 | 0, 0, 1, 0, 0, 1, 0, 1 |
| `antsoccer` | QCFQL (own) | `c10` | 0 | -2 | 60 ± 5 | 58, 54, 54, 55, 67, 64, 69, 62 |

![Part III: seven methods on fresh seeds](results/part3_compare.png)

QCFQL has the highest mean on the two tasks: 99 ± 1 % on `cube-double` and 60 ± 5 % on `antsoccer`.
FQL with offline data is second: 92 ± 7 % and 59 ± 8 %. On `antsoccer`, the two intervals overlap.
WSRL is third: 78 ± 6 % and 39 ± 8 %. No other method has a mean above 17 %.

#### Part III: Ablation of QCFQL

Each variant removes one part of QCFQL. The seeds are the 8 fresh seeds.

| Task | Variant of QCFQL | Success at 500k (%) | Dip (points) | Final success (%) | Final of each seed (%) |
|---|---|---|---|---|---|
| `cube-double` | All parts | 46 | -30 | 99 ± 1 | 100, 98, 99, 100, 100, 96, 100, 98 |
| `cube-double` | No action chunks ($`h = 1`$) | 22 | -2 | 91 ± 4 | 91, 88, 94, 85, 96, 97, 88, 87 |
| `cube-double` | No best-of-N ($`N = 1`$) | 27 | -32 | 99 ± 1 | 99, 99, 96, 100, 100, 100, 100, 99 |
| `cube-double` | No offline data in the batch | 53 | 34 | 56 ± 39 | 96, 72, 92, 0, 95, 92, 0, 0 |
| `antsoccer` | All parts | 0 | -2 | 60 ± 5 | 58, 54, 54, 55, 67, 64, 69, 62 |
| `antsoccer` | No action chunks ($`h = 1`$) | 8 | 8 | 1 ± 1 | 0, 0, 2, 0, 2, 0, 2, 1 |
| `antsoccer` | No best-of-N ($`N = 1`$) | 1 | -3 | 54 ± 7 | 62, 55, 59, 59, 61, 53, 44, 40 |
| `antsoccer` | No offline data in the batch | 0 | 0 | 0 ± 0 | 0, 0, 0, 0, 0, 0, 0, 0 |

![QCFQL configurations on the selection seeds](results/part3_yours.png)

The offline data in each batch has the largest effect.
Without it, 3 of 8 seeds end at 0 % on `cube-double`, and all seeds end at 0 % on `antsoccer`.
Action chunks are necessary on `antsoccer`: the variant without them ends at 1 ± 1 %.
On `cube-double`, the variant without chunks ends at 91 ± 4 %.
Best-of-N has a small effect: 99 ± 1 % on `cube-double` and 54 ± 7 % on `antsoccer` without it.

### MuJoCo Deployment on Unseen Episode Seeds

`deploy.py` plays the final checkpoint of each fresh-seed run of Part III in MuJoCo.
It uses 50 episode seeds that the training did not use (100000 to 100049).
Each row is the sum of 8 checkpoints: 400 episodes. The table has 112 checkpoints.
The latency is the time of one policy call.
The devices are one H200 NVL GPU and one thread of an EPYC 9555 CPU.
The largest p95 latency is 7.9 ms. The control period is 50 ms at 20 Hz and 100 ms at 10 Hz.

| Task | Method | Configuration | Successes | Success (%) | Wilson 95 % (%) | Mean steps | Control rate (Hz) | GPU p95 (ms) | CPU p95 (ms) |
|---|---|---|---|---|---|---|---|---|---|
| `cube-double` | SAC+BC | `a30` | 58 of 400 | 14.5 | 11.4 to 18.3 | 450 | 20 | 0.23 | 0.13 |
| `cube-double` | FQL + offline data | `a300_k100000` | 357 of 400 | 89.2 | 85.8 to 91.9 | 122 | 20 | 0.22 | 0.16 |
| `cube-double` | FQL + WSRL | `a300_w20000` | 322 of 400 | 80.5 | 76.3 to 84.1 | 154 | 20 | 0.22 | 0.15 |
| `cube-double` | IFQL | `e0.95` | 64 of 400 | 16.0 | 12.7 to 19.9 | 443 | 20 | 1.21 | 7.94 |
| `cube-double` | DSRL | `n0.8` | 59 of 400 | 14.8 | 11.6 to 18.6 | 440 | 20 | 1.25 | 1.12 |
| `cube-double` | QSM | `i30_a100` | 0 of 400 | 0.0 | 0.0 to 0.9 | 500 | 20 | 1.82 | 1.29 |
| `cube-double` | QCFQL (own) | `utd2` | 396 of 400 | 99.0 | 97.5 to 99.6 | 40 | 20 | 0.52 | 1.40 |
| `antsoccer` | FQL | `a30` | 1 of 400 | 0.2 | 0.0 to 1.4 | 999 | 10 | 0.16 | 0.11 |
| `antsoccer` | FQL + offline data | `a10_k1000000` | 260 of 400 | 65.0 | 60.2 to 69.5 | 663 | 10 | 0.16 | 0.11 |
| `antsoccer` | FQL + WSRL | `a10_w20000` | 149 of 400 | 37.2 | 32.6 to 42.1 | 803 | 10 | 0.16 | 0.11 |
| `antsoccer` | IFQL | `e0.85` | 3 of 400 | 0.8 | 0.3 to 2.2 | 996 | 10 | 1.14 | 7.90 |
| `antsoccer` | DSRL | `n1.0` | 1 of 400 | 0.2 | 0.0 to 1.4 | 998 | 10 | 1.18 | 1.07 |
| `antsoccer` | QSM | `i10_a10` | 0 of 400 | 0.0 | 0.0 to 0.9 | 1000 | 10 | 1.74 | 1.22 |
| `antsoccer` | QCFQL (own) | `c10` | 264 of 400 | 66.0 | 61.2 to 70.5 | 692 | 10 | 1.10 | 5.74 |

QCFQL solves 396 of 400 episodes on `cube-double` and 264 of 400 episodes on `antsoccer`.

![QCFQL on cube-double](media/cube-double_yours_utd2.gif) ![QCFQL on antsoccer](media/antsoccer_yours_c10.gif)

### Related Lessons

* [`../offline_rl/`](../offline_rl/): offline conservatism with CQL on a grid world.
* [`../offline_actor_critic/`](../offline_actor_critic/): offline actor-critic baselines.
* [`../../vla/flow_rl_steering/`](../../vla/flow_rl_steering/): latent-space steering of flow policies (DSRL idea).

### Sources

| Id | Source |
|---|---|
| U1 | Berkeley CS 185/285, Spring 2026, default final project "Offline to Online RL", handout |
| U2 | `berkeleydeeprlcourse/homework_spring2026`, commit `59e40fc`, `final_project_offline_online/problem`, MIT ([`LICENSE-MIT`](LICENSE-MIT)) |
| P1 | Park et al., OGBench: Benchmarking Offline Goal-Conditioned RL, arXiv 2410.20092 |
| P2 | Park et al., Flow Q-Learning, arXiv 2502.02538 |
| P3 | Kostrikov et al., Offline RL with Implicit Q-Learning, arXiv 2110.06169 |
| P4 | Wagenmaker et al., Steering Your Diffusion Policy with Latent Space RL (DSRL), arXiv 2506.15799 |
| P5 | Psenka et al., Learning a Diffusion Model Policy from Rewards via Q-Score Matching, arXiv 2312.11752 |
| P6 | Zhou et al., Efficient Online RL Fine-Tuning Need Not Retain Offline Data (WSRL), arXiv 2412.07762 |
| P7 | Li et al., Reinforcement Learning with Action Chunking (QC), arXiv 2507.07969 |
| P8 | Ball et al., Efficient Online RL with Offline Data (RLPD), arXiv 2302.02948 |
| P9 | Nakamoto et al., Cal-QL, arXiv 2303.05479 |
| P10 | Li et al., Q-learning with Adjoint Matching, arXiv 2601.14234; code `ColinQiyangLi/qam`, `agents/dcgql.py` (QSM baseline) |
