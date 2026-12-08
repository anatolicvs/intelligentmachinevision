# Ray RLlib: Actor-Learner Training of MuJoCo Robots on Slurm

Ray RLlib trains reinforcement-learning policies with many processes at the same time.
Env runners step the simulator on CPU cores. Learners train the network on GPUs.
This lesson reads the new API stack of Ray 2.61.0 and runs it in Slurm jobs.
It compares PPO, APPO and SAC on `HalfCheetah-v5` and measures how APPO scales.
It kills env runners during a run, restores a checkpoint and exports metrics to Prometheus.
Last, it trains an SO-101 arm to put a cube at a named goal and exports the policy to ONNX.

Analogy: the env runners are the workers on a factory floor. The learners are the engineers in the office.
Samples go from the floor to the office. New weights go back to the floor, sometimes late.
APPO accepts that delay and corrects for it with V-trace. PPO stops the floor until the office is ready.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [ray-project/ray](https://github.com/ray-project/ray/tree/57eb4449db0fd947ffd304817e4e063bcf7adeb3), tag `ray-2.61.0`, commit `57eb444` (2026-11-30), Apache-2.0. A plain shallow sparse clone in `third_party/ray` (not a submodule, not in git) |
| Docs | [RLlib 2.61.0](https://docs.ray.io/en/releases-2.61.0/rllib/), new API stack only |
| Our code | [`train.py`](train.py), [`algos.py`](algos.py), [`probe_learner.py`](probe_learner.py), [`vtrace.py`](vtrace.py), [`fault.py`](fault.py), [`so101_env.py`](so101_env.py), [`so101_eval.py`](so101_eval.py), [`pick_checkpoint.py`](pick_checkpoint.py), [`policy.py`](policy.py), [`export_onnx.py`](export_onnx.py), [`gym_eval.py`](gym_eval.py), [`report.py`](report.py) |
| Jobs | [`slurms/rllib_compare.sh`](../../slurms/rllib_compare.sh), [`rllib_scaling.sh`](../../slurms/rllib_scaling.sh), [`rllib_so101.sh`](../../slurms/rllib_so101.sh), [`rllib_multinode.sh`](../../slurms/rllib_multinode.sh), [`rllib_appo_buffer.sh`](../../slurms/rllib_appo_buffer.sh), [`rllib_batch_sweep.sh`](../../slurms/rllib_batch_sweep.sh) |
| Tests | [`tests/`](tests/): 34 tests on CPU, about 1 min (section 15) |
| (a) PPO, APPO, SAC | `HalfCheetah-v5`, 9 seeds of PPO and APPO, 3 of SAC. Return without exploration: PPO 1715 [1376, 2053] after 5 M env steps. APPO 1114 to 1481, by buffer. SAC 1980 [1739, 2221] after 0.33 M (section 8) |
| (b) APPO scaling | 48,086 sampled steps/s with 110 env runners on one node. With 4 learners, APPO trains 1.74 steps for each sampled step (section 9) |
| (c) SO-101 word goal | APPO seed 1, picked checkpoint: 40/40. Its ONNX export on 100 new episodes: 98/100 [0.93, 0.99]; the rsl_rl expert 100/100 (section 10) |
| (d) Fault tolerance | We killed 8 of 32 env runners. All 32 ran again after 10 s; sampling was back at the baseline in the next iteration. The restore kept the counters and the weights (section 11) |
| (e) Metrics | Prometheus scrape of the Ray metrics agent and a Grafana dashboard with 12 panels (section 12) |
| Two nodes | One Ray cluster over 2 CPU nodes: 182 env runners, 56,490 sampled steps/s (section 7.1) |
| Main finding | APPO samples 1.6 to 1.7 times faster than PPO with the same env runners. With the lesson buffer it learns less per env step. The buffer has a large effect. On `HalfCheetah-v5` the `reuse` buffer got to a return of 1000 before PPO. On `InvertedPendulum-v5` no APPO buffer came near PPO. The APPO KL coefficient of RLlib 2.61 drifts to 0.0 or to 1e9 (section 13.1). The GPUs stay almost idle: CPU MuJoCo limits the throughput (sections 9, 13.11) |
| Kaggle | [`kaggle/build_kaggle.py`](kaggle/build_kaggle.py) writes [`kaggle/rllib_appo_so101.ipynb`](kaggle/rllib_appo_so101.ipynb): APPO on CPU, V-trace by hand, the SO-101 policy evaluated |
| Hub staging | `$IMV_DATA/hf_staging/so101-wordgoal-rllib-appo/`: ONNX, safetensors, model card. Not uploaded |

### 1.2 Quick reference

All upstream links point to commit `57eb444`, folder `python/ray/rllib/`.

| Part | Upstream lines | Our code |
|---|---|---|
| V-trace targets and advantages | [`vtrace_torch_v2.py:131-174`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/algorithms/impala/torch/vtrace_torch_v2.py#L131-L174) | [`vtrace.py`](vtrace.py) (NumPy), [`tests/test_vtrace.py`](tests/test_vtrace.py) |
| APPO loss: target policy as pi, `is_ratio` clip 0 to 2, clipped surrogate, KL loss | [`appo_torch_learner.py:155-194`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/algorithms/appo/torch/appo_torch_learner.py#L155-L194) | [`probe_learner.py`](probe_learner.py): the same loss plus diagnostics |
| Target network update period | [`appo_learner.py:106-113`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/algorithms/appo/appo_learner.py#L106-L113) | APPO recipe in [`algos.py`](algos.py) |
| KL coefficient update after each gradient update | [`appo_learner.py:135-140`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/algorithms/appo/appo_learner.py#L135-L140), [`appo_torch_learner.py:240-251`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/algorithms/appo/torch/appo_torch_learner.py#L240-L251) | Measured in section 13 |
| Policy lag of a sample | [`torch_learner.py:662-669`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/core/learner/torch/torch_learner.py#L662-L669) | `policy_lag_*` in [`probe_learner.py`](probe_learner.py) |
| Fault-tolerance defaults | [`algorithm_config.py:601-616`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/algorithms/algorithm_config.py#L601-L616) | [`fault.py`](fault.py) |
| Env-runner restart by Ray Core (`max_restarts`) | [`env_runner_group.py:144-148`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/env/env_runner_group.py#L144-L148) | Measured in section 11 |
| Observation filter `MeanStdFilter` | [`utils/filter.py:401-406`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/utils/filter.py#L401-L406) | `DeployPolicy` in [`policy.py`](policy.py), inside the ONNX graph |
| Checkpoints `save_to_path`, `restore_from_path`, `from_checkpoint` | [`utils/checkpoints.py:95`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/utils/checkpoints.py#L95), [`:330`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/utils/checkpoints.py#L330), [`:426`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/utils/checkpoints.py#L426) | `--auto-resume` in [`train.py`](train.py), `restore` in [`fault.py`](fault.py) |
| PPO recipe for MuJoCo | [`examples/algorithms/ppo/benchmark_ppo_mujoco.py:98-111`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/examples/algorithms/ppo/benchmark_ppo_mujoco.py#L98-L111) | [`algos.py`](algos.py) |
| SAC recipe for HalfCheetah | [`examples/algorithms/sac/halfcheetah_sac.py:19-59`](https://github.com/ray-project/ray/blob/57eb4449db0fd947ffd304817e4e063bcf7adeb3/python/ray/rllib/examples/algorithms/sac/halfcheetah_sac.py#L19-L59) | [`algos.py`](algos.py) |

### 1.3 Source rule

Each number of our runs comes from a file in [`results/`](results/), a test or a named Slurm job.
[`report.py`](report.py) writes the files of `results/` and `figures/` from the run folders.
Numbers of the upstream code carry the file and line. Facts of the docs carry the URL of the 2.61.0 docs.

## 2. Terms

| Word | Meaning here |
|---|---|
| Env runner | A Ray actor that steps the environment with an inference copy of the policy and returns episodes (`EnvRunner`) |
| Learner | A Ray actor with the training copy of the policy, the loss and the optimizer (`Learner`). One GPU each here |
| Driver | The Python process that holds the `Algorithm` and calls `train()` once for each iteration |
| Aggregator actor | A CPU actor that turns episodes into train batches for a learner (APPO, IMPALA) |
| Behavior policy `mu` | The policy version that sampled the steps, on the env runner |
| Target policy `pi` | The policy that the learner corrects towards. In APPO: the target network, not the current network |
| Policy lag | Gradient updates of the learner minus the updates of the weights that sampled the step |
| Sampled steps | Environment steps that the env runners return |
| Trained steps | Steps that the learners use for gradient updates. APPO trains a batch more than once, so trained > sampled |
| Iteration | One call of `Algorithm.train()`; at least 5 s here (`min_time_s_per_iteration`) |
| Ray cluster | The Ray head process and the Ray worker processes of one Slurm job |

| Symbol | Meaning | Name in the code |
|---|---|---|
| $`\bar\rho`$ | Clip of the importance weight in the value target | `vtrace_clip_rho_threshold` (1.0) |
| $`\bar c`$ | Clip of the trace weight | constant 1.0 in `vtrace_torch_v2.py:139` |
| $`\bar\rho^{pg}`$ | Clip of the weight in the policy gradient | `vtrace_clip_pg_rho_threshold` (1.0) |
| $`N`$ | Batches in the APPO circular buffer | `circular_buffer_num_batches` |
| $`K`$ | Largest number of passes over one batch | `circular_buffer_iterations_per_batch` |
| freq | Target update frequency | `target_network_update_freq` |

## 3. Core Architecture

```mermaid
flowchart LR
  subgraph Job["Slurm job: one Ray cluster"]
    subgraph Driver["Driver: Algorithm.train()"]
      TS["training_step()"]
    end
    subgraph ER["Env runners (1 CPU each)"]
      E1["MuJoCo env + RLModule (inference)<br/>MeanStdFilter connector"]
      E2["... N env runners"]
    end
    subgraph LG["LearnerGroup (1 GPU each)"]
      L1["Learner 1: loss + optimizer"]
      L2["Learner M: DDP copy"]
    end
    TS -- "sample (PPO, SAC: wait;<br/>APPO: no wait)" --> E1
    TS --> E2
    E1 -- "episodes" --> L1
    E2 -- "episodes" --> L2
    L1 <-- "all-reduce" --> L2
    L1 -- "weights + weights_seq_no" --> TS
    TS -- "weights" --> E1
  end
  ER -. "Ray metrics agent :8090" .-> P["Prometheus (Bearer token)"]
  LG -.-> P
  P --> G["Grafana dashboard<br/>grafana/rllib_dashboard.json"]
```

PPO samples from all env runners, waits, trains several epochs, then sends new weights.
APPO does not wait. Each env runner samples with the weights it has. The learner trains on what arrives.
So a step can come from a policy that is several updates old. V-trace corrects the value targets for that lag.

V-trace target ([IMPALA, arXiv 1802.01561](https://arxiv.org/abs/1802.01561), Section 4.1, Eq. 1):

```math
v_s = V(x_s) + \sum_{t=s}^{s+n-1} \gamma^{t-s} \Big(\prod_{i=s}^{t-1} c_i\Big)\, \rho_t \big(r_t + \gamma V(x_{t+1}) - V(x_t)\big),
\qquad \rho_t = \min\Big(\bar\rho, \tfrac{\pi(a_t|x_t)}{\mu(a_t|x_t)}\Big),\quad c_i = \min\Big(\bar c, \tfrac{\pi(a_i|x_i)}{\mu(a_i|x_i)}\Big)
```

The code computes it backwards with Remark 1 of the paper:
$`v_s - V(x_s) = \delta_s V + \gamma c_s (v_{s+1} - V(x_{s+1}))`$ (`vtrace_torch_v2.py:153-157`).
With $`\pi = \mu`$ and $`\bar\rho, \bar c \ge 1`$, $`v_s`$ is the n-step return. Our test checks this.

APPO puts the IMPACT method ([arXiv 1912.00167](https://arxiv.org/abs/1912.00167)) on top of IMPALA:

| Part | What RLlib 2.61 does | Source |
|---|---|---|
| Target network | A copy of the policy and value nets. V-trace uses it as $`\pi`$ | `appo_torch_learner.py:155-165` |
| Importance ratio | `is_ratio = clip(mu / pi_target, 0, 2)`; 2.0 is a constant | `appo_torch_learner.py:168-172` |
| Surrogate | PPO clip on `is_ratio * pi / mu` with `clip_param` | `appo_torch_learner.py:173-181` |
| KL loss | `KL(pi_target, pi)` times an adaptive coefficient: x1.5 above 2 x target, x0.5 below 0.5 x target | `appo_torch_learner.py:190-194`, `:240-251` |
| Circular buffer | N batches; the learner draws one at random, at most K times each | `appo/utils.py:26-60` |
| Target update | After `freq x N x K x batch` trained steps | `appo_learner.py:106-113` |

SAC is off-policy: it stores all steps in a replay buffer and trains on random samples of it.
RLlib's SAC reuses the DQN training step (`sac.py:563`, `dqn.py:621`) with twin Q networks and a tuned entropy weight.

## 4. Prerequisites

| Item | Value |
|---|---|
| Machine | Linux x86-64. A laptop with 4 cores runs the tests and the small runs. The experiments use whole Slurm nodes |
| Tools | [pixi](https://pixi.sh) (the scripts call `pixi exec uv`), git |
| Python environment | `$IMV_DATA/rllib/venv`: CPython 3.12.16, `ray[rllib,default]==2.61.0`, torch 2.15.0, gymnasium 1.2.2, onnxruntime 1.32.0. All 182 versions: [`env/pins.txt`](env/pins.txt) |
| SO-101 task | The MuJoCo Playground copy of the Nemotron-VLA lesson (`bash vla/nemotron_vla/install_env.sh`). Without it, the SO-101 parts do not import |
| Data folder | `IMV_DATA` (default `~/imv_data`). The venv, the runs and Prometheus go to `$IMV_DATA/rllib/` |
| Prometheus | Optional, for section 12: the release binary 3.16.0 in `$IMV_DATA/rllib/prometheus/` |
| GPU jobs | Slurm, one whole node with 4 GPUs. `tools/submit.sh` adds the partition of your site file |

## 5. Quickstart

### 5.1 Laptop or one CPU machine

```bash
# from the repository root
bash reinforcement_learning/rllib/install_env.sh
PY=${IMV_DATA:-$HOME/imv_data}/rllib/venv/bin/python
export PYTHONPATH=$PWD PYTHONNOUSERSITE=1 OMP_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0
# tests (CPU, about 1 min)
$PY -m pytest -q -p no:cacheprovider reinforcement_learning/rllib/tests
# APPO on InvertedPendulum-v5: 2 env runners, the learner in the driver, 4 minutes
$PY -m reinforcement_learning.rllib.train --algo APPO --env InvertedPendulum-v5 --env-runners 2 --learners 0 \
    --max-minutes 4 --max-env-steps 300000 --out runs/appo_pendulum
tail -n 1 runs/appo_pendulum/metrics.jsonl
```

### 5.2 One Slurm node

Each job starts a Ray head inside the job (`ray_cluster.sh`). It samples GPU and CPU use every 30 s. It stops Ray at the end.

```bash
# from the repository root
tools/submit.sh slurms/rllib_compare.sh      # (a) PPO, APPO, SAC on HalfCheetah-v5, 3 seeds
tools/submit.sh slurms/rllib_scaling.sh      # (b) scaling, (d) fault test, (e) metrics
tools/submit.sh slurms/rllib_so101.sh        # (c) SO-101 word goal, evaluation, ONNX export
tools/submit.sh slurms/rllib_appo_buffer.sh  # APPO buffer settings (section 13.1)
tools/submit.sh slurms/rllib_batch_sweep.sh  # GPU memory against batch size (section 13.11)
tools/submit.sh --export=ALL,SMOKE=1 slurms/rllib_compare.sh   # a smoke run of a few minutes
```

### 5.3 Several Slurm nodes

```bash
# from the repository root: 2 CPU nodes, one Ray cluster
tools/submit.sh slurms/rllib_multinode.sh
```

The first node of the job starts the Ray head. `srun` starts one Ray worker on each other node.
The driver then sees the cores of all nodes. `config.json` of the run lists the env runners on each node.

### 5.4 Tables and figures

```bash
# from the repository root; RUNS is the run folder of the lesson
RUNS=${IMV_DATA:-$HOME/imv_data}/rllib/runs
$PY -m reinforcement_learning.rllib.gym_eval $RUNS/compare_JOBID/PPO_s* $RUNS/compare_JOBID/APPO_s* --episodes 10
$PY -m reinforcement_learning.rllib.report --compare $RUNS/compare_JOBID --scaling $RUNS/scaling_JOBID \
    --so101 $RUNS/so101_JOBID,$RUNS/so101_JOBID2 --multinode $RUNS/multinode_JOBID --buffer $RUNS/appo_buffer_JOBID \
    --batch-sweep $RUNS/batch_sweep_JOBID
```

Replace `JOBID` with the Slurm job number of each run. `--so101` takes the folders of several seeds:
the first one holds the export for the table of section 10.

## 6. API/Interface

| File | Content |
|---|---|
| [`train.py`](train.py) | One algorithm on one task. Writes `config.json`, `metrics.jsonl`, `summary.json`, `checkpoint/`. `--auto-resume` continues from `checkpoint/` after a Slurm requeue |
| [`algos.py`](algos.py) | `build_config(algo, env, scale=..., recipe="mujoco" or "so101")`: the `AlgorithmConfig` of PPO, APPO and SAC |
| [`probe_learner.py`](probe_learner.py) | `VTraceProbeAPPOLearner`: the APPO learner of RLlib plus the V-trace clip fractions and the policy lag |
| [`vtrace.py`](vtrace.py) | V-trace in NumPy, from Eq. 1 and Remark 1 of the paper |
| [`fault.py`](fault.py) | `kill`: SIGKILL of env-runner processes during APPO; `restore`: a new driver from the checkpoint |
| [`metrics_query.py`](metrics_query.py) | Parses Prometheus text; reads ranges back from the Prometheus HTTP API |
| [`so101_env.py`](so101_env.py) | `SO101WordGoal-v0`: the SO-101 pick task of MuJoCo Playground with a word goal, as a gymnasium env |
| [`so101_eval.py`](so101_eval.py) | The deploy protocol of `vla/nemotron_vla`: 20 episodes for each goal, Wilson intervals. `--eval-seed` and `--episodes` give new episodes |
| [`pick_checkpoint.py`](pick_checkpoint.py) | The kept checkpoint with the highest training success of a run (`train.py --keep-checkpoints`) |
| [`policy.py`](policy.py) | `DeployPolicy`: the observation filter and the policy mean as one torch module |
| [`export_onnx.py`](export_onnx.py) | ONNX export, ONNX Runtime against torch, CPU latency at batch 1 |
| [`stage_hub.py`](stage_hub.py) | Copies the export files and writes the model card for the Hub. No upload |
| [`gym_eval.py`](gym_eval.py) | Deterministic returns of a checkpoint without Ray: the saved filter and network, the mean action (section 13.2) |
| [`eval_filter_check.py`](eval_filter_check.py) | Reads the observation filter of the evaluation env runner before and after `Algorithm.evaluate()` (section 13.2) |
| [`sysmon.py`](sysmon.py) | Samples the CPU use of the node into the run folder, next to the `nvidia-smi` samples |
| [`report.py`](report.py) | `results/*.json` and `figures/*.png` from the run folders |
| [`ray_cluster.sh`](ray_cluster.sh) | Ray head and workers inside a Slurm job, GPU and CPU sampling, teardown |
| [`install_env.sh`](install_env.sh) | Makes the venv `$IMV_DATA/rllib/venv` from the pins in [`env/`](env/) |
| [`kaggle/build_kaggle.py`](kaggle/build_kaggle.py) | Writes the Kaggle notebook; [`kaggle/proof_job.sh`](kaggle/proof_job.sh) runs it in an empty folder |
| [`grafana/rllib_dashboard.json`](grafana/rllib_dashboard.json) | Grafana dashboard: throughput, lag, restarts, step times, CPU and GPU use |

Main options of `train.py`:

| Option | Default | Effect |
|---|---|---|
| `--algo` | (required) | `PPO`, `APPO` or `SAC` |
| `--env` | `HalfCheetah-v5` | A gymnasium id or `SO101WordGoal-v0` |
| `--env-runners` | 8 | `num_env_runners` |
| `--learners` | 1 | `num_learners`; 0 puts the learner into the driver |
| `--gpus-per-learner` | 0 | `num_gpus_per_learner`; a share above 1 must be a whole number |
| `--aggregators` | 0 | `num_aggregator_actors_per_learner` (APPO) |
| `--max-env-steps`, `--max-minutes` | 1e6, 600 | Stop rules. After a resume the minutes count from the start of the first segment |
| `--ray-address auto` | off | Joins the Ray cluster of the job |
| `--ray-metrics` | off | Exports our numbers as Ray gauges `rllib_lesson_*` |
| `--keep-checkpoints` | off | Also keeps a copy of each checkpoint in `checkpoints/iter_N` |
| `--overrides` | `{}` | A JSON dict for `AlgorithmConfig.update_from_dict`, for example a batch size |

## 7. Ray on Slurm: one node and two nodes

[`ray_cluster.sh`](ray_cluster.sh) follows the manual start of the Ray docs for Slurm
([Ray on Slurm](https://docs.ray.io/en/releases-2.61.0/cluster/vms/user-guides/community/slurm.html)):

1. The batch script starts `ray start --head` on the first node of the job, with `--temp-dir /tmp/ray_JOBID`.
2. One `srun --overlap` step starts `ray start --address HEAD:6379 --block` on each other node.
3. The batch script waits until `ray.nodes()` reports all nodes alive.
4. The drivers join with `--ray-address auto`. They run as Ray jobs on the shared cluster.
5. An exit trap runs `ray stop`. The end of the job stops the worker step.

The Ray docs recommend `ray symmetric-run` for Ray 2.49 and later. We start the processes by hand,
because the docs name the manual start for nodes that other jobs can share.

| Setting | Why |
|---|---|
| `--num-cpus` from `nproc` without `OMP_NUM_THREADS` | GNU `nproc` honors `OMP_NUM_THREADS`. With `OMP_NUM_THREADS=1` Ray got 1 CPU (section 13) |
| `RAY_USAGE_STATS_ENABLED=0` | `ray start` sends usage statistics unless you switch them off |
| Short `--temp-dir` | Ray puts Unix sockets there; the path length has a limit near 100 bytes |
| Token file `~/.ray/auth_token` | Token authentication is on by default in Ray 2.61. The metrics endpoint then answers 401 without the token |
| `--auto-resume`, skip of finished runs | Preemptible partitions requeue a job. The scripts continue from the last checkpoint |

### 7.1 Result: one Ray cluster over two nodes

[`slurms/rllib_multinode.sh`](../../slurms/rllib_multinode.sh) runs APPO on `HalfCheetah-v5` for 8 minutes.
All env runners sample on CPU cores. One learner trains on 4 CPU cores of the head node. Source: [`results/multinode.json`](results/multinode.json).

| Item | Slurm job 26185258 |
|---|---|
| Nodes | 2 CPU nodes, 192 cores in one Ray cluster |
| Env runners | 182: 91 on each node (`env_runners_per_node` in `config.json`) |
| Sampled env steps per second | 56,490 (median of the iterations) |
| Trained env steps per second | 27,878 |
| Training return | 1611 after 26.8 M env steps and 484 s, 1 seed |
| Mean policy lag | 18.7 gradient updates |
| CPU use of the head node | 46.2 % (mean of 30-s samples) |

The CPU learner trains about half of the sampled steps.
The circular buffer of APPO then drops the oldest batches before the learner reads them.
A GPU learner or more learners would train more of them (section 9).
An earlier two-node job (26185127) had 2 x 128 cores and 246 env runners.
It used the APPO buffer of the RLlib example (N = 16, K = 10, freq 2).
It sampled 97,581 env steps per second. Its return was 1174 after 46.6 M env steps and 482 s.


## 8. Experiment (a): PPO, APPO and SAC on HalfCheetah-v5

[`slurms/rllib_compare.sh`](../../slurms/rllib_compare.sh) runs PPO, APPO and SAC on `HalfCheetah-v5` on one Ray cluster.
Node: 96 cores (Intel Xeon Gold 6442Y), 4 x NVIDIA L40S. Slurm job 26185136.
Each SAC run has 1 env runner and 1 learner with its own GPU (GPUs 0 to 2). The SAC runs ran for the whole job.
Next to SAC, waves of 6 PPO and APPO runs ran. Each of these runs has 11 env runners and a 0.16 share of GPU 3.
Each PPO and APPO run stops at 5 M env steps. The three APPO rows differ only in the buffer (section 13.1).
We stopped the job after 178 minutes (section 13.11). So SAC has 0.33 M env steps, not the planned 1 M.

Values: mean over the seeds with a 95 % t-interval. "Mean action" is the return of the final checkpoint without
exploration, 10 episodes for each seed ([`gym_eval.py`](gym_eval.py)). The time to a return of 1000 uses the
training return (mean of the last 20 episodes). Source: [`results/compare.json`](results/compare.json).

| Run | Seeds | Env steps | Wall time, min | Sampled steps/s (median of seeds) | Training return at the end | Return, mean action (`gym_eval.py`) | RLlib `evaluate()` | Minutes to training return 1000 |
|---|---|---|---|---|---|---|---|---|
| PPO | 9 | 5.02 M | 14.6 [14.5, 14.6] | 5,464 | 1468 [1283, 1654] | 1715 [1376, 2053] | 411 [38, 783] | 4.6 [4.1, 5.1] (9 of 9) |
| APPO, `lesson` buffer (N 4, K 2) | 9 | 5.03 M | 9.7 [9.6, 9.7] | 8,704 | 1071 [968, 1174] | 1114 [945, 1284] | 568 [385, 751] | 8.4 [7.4, 9.5] (7 of 9) |
| APPO, `reuse` buffer (N 4, K 10) | 9 | 5.01 M | 11.9 [11.9, 12.0] | 7,080 | 1344 [1276, 1412] | 1384 [1315, 1453] | 724 [590, 858] | 3.6 [2.8, 4.4] (9 of 9) |
| APPO, `example` buffer (N 16, K 10) | 9 | 5.02 M | 11.9 [11.9, 12.0] | 7,077 | 1294 [1233, 1355] | 1481 [1421, 1541] | 422 [322, 522] | 8.7 [8.0, 9.4] (9 of 9) |
| SAC | 3 | 0.33 M | 177.5 [176.9, 178.0] | 28 | 2124 [1044, 3204] | 1980 [1739, 2221] | - | 17.4 [11.9, 22.8] (3 of 3) |

| Job use (30-s samples, whole job) | GPU 0 | GPU 1 | GPU 2 | GPU 3 | CPU, all cores |
|---|---|---|---|---|---|
| Mean | 1.8 % | 1.8 % | 1.8 % | 31.1 % | 33.9 % |

![HalfCheetah-v5: training return against env steps and against wall time](figures/compare_returns.png)

| Finding | Evidence |
|---|---|
| SAC learns the most per env step. After 0.33 M env steps its training return is 2124; PPO has 1468 after 5 M | Training return column |
| Without exploration, SAC (1980) and PPO (1715) are not different at 95 %: the intervals overlap | Mean-action column |
| SAC is the slowest per minute: 28 env steps/s, 17.4 min to a return of 1000. PPO needs 4.6 min (section 13.6) | Steps/s and time columns |
| APPO samples 1.6 times faster than PPO with the same 11 env runners: 8,704 against 5,464 steps/s | Steps/s column |
| With the `lesson` buffer, APPO ends lower than PPO: 1114 against 1715 without exploration | Mean-action column |
| The `reuse` buffer gets APPO to a return of 1000 first: 3.6 min against 4.6 min for PPO. The intervals touch | Time column |
| `Algorithm.evaluate()` reports much less than `gym_eval.py` for each PPO and APPO row | Section 13.2 |
| The GPUs are almost idle. The SAC GPUs had a mean use of 1.8 %; the shared GPU 3 had 31.1 % | Job use table |

The job used all 4 GPUs: SAC on GPUs 0 to 2, the waves on GPU 3. The mean CPU use was only 34 %.
The waves ran for 94 of the 179 minutes. In the other 85 minutes only the 3 SAC runs ran, and most cores were idle.

## 9. Experiment (b): APPO scaling

[`slurms/rllib_scaling.sh`](../../slurms/rllib_scaling.sh) runs APPO on `HalfCheetah-v5` for 5 minutes at each point.
The points run one after the other, so that each point has the node alone.
Node: 128 cores (AMD EPYC 7513), 4 x NVIDIA A100-SXM4-80GB. Each learner has 1 GPU.
The largest point uses the cores that remain after the learners and Ray: 110 env runners.
Source: [`results/scaling.json`](results/scaling.json), Slurm job 26185138. Values: median of the iterations after the first two.

| Point | Env runners | Learners (GPUs) | Aggregators per learner | Sampled steps/s | Trained steps/s | Trained / sampled | Policy lag, mean (p95) | rho > 1 | Learner update, s |
|---|---|---|---|---|---|---|---|---|---|
| `n4_l1` | 4 | 1 | 0 | 3,949 | 7,905 | 2.00 | 5.5 (7) | 0.488 | 0.014 |
| `n16_l1` | 16 | 1 | 0 | 12,572 | 25,383 | 2.02 | 7.0 (8) | 0.375 | 0.017 |
| `n64_l1` | 64 | 1 | 0 | 42,460 | 24,532 | 0.58 | 9.4 (10) | 0.360 | 0.035 |
| `n110_l1` | 110 | 1 | 0 | 48,086 | 21,349 | 0.44 | 11.4 (12) | 0.363 | 0.041 |
| `n110_l2` | 110 | 2 | 0 | 47,053 | 39,074 | 0.83 | 11.4 (12) | 0.368 | 0.046 |
| `n110_l4` | 110 | 4 | 0 | 47,162 | 81,932 | 1.74 | 10.9 (11) | 0.390 | 0.047 |
| `n110_l4_a2` | 110 | 4 | 2 | 45,052 | 85,834 | 1.91 | 11.7 (12) | 0.433 | 0.043 |

![APPO scaling: sampled and trained steps per second, policy lag](figures/appo_scaling.png)

| Finding | Evidence |
|---|---|
| Sampling scales almost linearly up to 64 env runners: 987 steps/s for each env runner at 4, 663 at 64 | `n4_l1` to `n64_l1` |
| From 64 to 110 env runners, sampling grows only 13 %: each env runner then gives 437 steps/s | `n64_l1`, `n110_l1` |
| One learner trains each sampled step 2 times (K = 2) up to 16 env runners. At 110 env runners it trains only 0.44 times | Trained / sampled |
| More learners fix this: 2 learners give 0.83, 4 learners 1.74 | `n110_l2`, `n110_l4` |
| Aggregator actors add about 5 % trained throughput (1.91) | `n110_l4_a2` |
| The policy lag grows from 5.5 to about 11 gradient updates. More learners do not raise it | Lag column |
| V-trace clips the weight of 36 % to 49 % of the steps. With `pi` near `mu`, about half of the ratios lie above 1 | rho > 1 column |
| The GPUs are almost idle: mean use 5 % to 8 % for each GPU. A 64-64 MLP is too small to load an A100 | Job use below; `algos.py` (network) |

| Job use (30-s samples, whole job with sections 11 and 12) | GPU 0 | GPU 1 | GPU 2 | GPU 3 | CPU, all cores |
|---|---|---|---|---|---|
| Mean | 8.4 % | 7.7 % | 5.1 % | 4.7 % | 40.0 % |

Each scaling point runs alone, so that the points do not share cores. A throughput measurement needs this.
The 1-learner points use 1 GPU; the job reserves the other 3 GPUs for the 2- and 4-learner points.

Each point has 1 seed and 5 minutes. The returns at the end are 704 to 968 for 6 points.
The run `n110_l4_a2` fell to a return of about -620 in its first 7 iterations and stayed there.
We did not repeat it, so we do not know if the aggregators or the seed caused it.


## 10. Experiment (c): SO-101 word goal, evaluation and ONNX export

The task: the SO-101 arm of MuJoCo Playground (`SO101PickCube`) picks a cube and puts it at a goal.
A word names the goal: `left` or `right`. [`so101_env.py`](so101_env.py) wraps the scene of
[`vla/nemotron_vla/so101_sim.py`](../../vla/nemotron_vla/so101_sim.py) without a change to it.

| Item | Value |
|---|---|
| Observation | 26 values. Joint positions (6), joint velocities (6), gripper to cube (3), cube to goal (3). Last action (6), goal one-hot (2) |
| Action | 6 joint-target offsets, clipped to +-15 (the expert reaches 13) |
| Reward | The reward of the Playground task, unchanged |
| Episode | 300 control steps of 0.02 s |
| Network | MLP 512-256-128, ELU, separate actor and critic, `MeanStdFilter`: as the rsl_rl expert |
| Protocol | `vla/nemotron_vla/pins.py`: evaluation seed 10000, 20 episodes for each goal. Success: the cube centre ends within 5 cm of the named goal |
| Reference | The rsl_rl PPO expert of the Nemotron-VLA lesson, `$IMV_DATA/nemotron_vla/expert/seed0/model_999.pt` |

[`slurms/rllib_so101.sh`](../../slurms/rllib_so101.sh) trains APPO and PPO at the same time on one node.
Each algorithm gets 59 env runners and 2 learners with 1 GPU each. Both use `entropy_coeff` 0.005 and the `lesson` APPO buffer (`algos.py`).
`train.py --keep-checkpoints` keeps the checkpoint of every 5 minutes.

| Seed | Slurm jobs | Node | Training time | Job use: mean GPU use (GPUs 0 to 3), busy cores |
|---|---|---|---|---|
| 0 | 26185256, then 26187722 (`--auto-resume`) | 128 cores (AMD EPYC 75F3), 4 x A100-PCIE-40GB | 133 min: we stopped it after the third preemption (section 13.7) | 2.2, 3.4, 2.1, 2.2 %; 98.7 of 128 |
| 1 | 26186757 | 128 cores (AMD EPYC 9555), 4 x H200 NVL | 82 min: we stopped it for the GPU memory rule (section 13.11) | 3.2, 2.9, 1.7, 4.6 %; 97.6 of 128 |

The planned training time was 270 minutes for each seed. Busy cores: `sysmon.py` (`/proc/stat`), mean of the 30-s samples
of the training jobs. Source: `utilization_by_job_run` in [`results/so101_summary.json`](results/so101_summary.json).

Values at the end of training; "highest" is over the run. Training success: share of the last 200 training episodes.

| Run | Seed | Env runners, learners | Env steps | Wall time, min | Sampled steps/s | Highest training success (at min) | Training success at the end | Entropy at the highest success, at the end | KL coefficient at the end |
|---|---|---|---|---|---|---|---|---|---|
| APPO | 1 | 59, 2 | 83.4 M | 82 | 17,186 | 98 % (61) | 59 % | 10.8, 12.2 | 0.0e+00 |
| PPO | 1 | 59, 2 | 48.2 M | 81 | 9,916 | 100 % (29) | 27 % | 4.0, 27.3 | - |
| APPO | 0 | 59, 2 | 86.7 M | 133 | 10,938 | 95 % (101) | 53 % | 12.5, 14.3 | 1.9e-01 |
| PPO | 0 | 59, 2 | 52.5 M | 134 | 6,589 | 100 % (56) | 0 % | 2.3, 24.6 | - |

![SO-101: training return and training success of APPO and PPO](figures/so101_training.png)

| Finding | Evidence |
|---|---|
| Both algorithms learn the task in both seeds: the training success reaches 95 % to 100 % | Highest-success column |
| PPO gets there first: 100 % after 29 and 56 min. APPO has its highest value (98 %, 95 %) after 61 and 101 min | Same column, minutes |
| Both forget it again. At the end, APPO has 53 % and 59 %, PPO 27 % and 0 % | Success-at-the-end column |
| In PPO the policy entropy jumps within 3 to 5 iterations, and the success falls with it. At the end the entropy is 24.6 and 27.3 | Entropy column, section 13.12 |
| APPO samples 1.7 times faster than PPO on the same node: 17,186 against 9,916 steps/s (seed 1) | Steps/s column |
| The H200 node (EPYC 9555) samples 1.5 to 1.6 times faster than the A100 node (EPYC 75F3). MuJoCo runs on the CPU | Steps/s, seed 1 against seed 0 |
| The KL coefficient of APPO seed 1 ends at 0.0 (section 13.1). Seed 0 has 0.19: the restore reset it (section 13.7) | KL column |

Evaluation: the deploy protocol of `vla/nemotron_vla` (seed 10000, 20 episodes for each goal), on CPU, without exploration.
"Final" is the checkpoint at the end of training. "Picked" is the kept checkpoint with the highest training success
([`pick_checkpoint.py`](pick_checkpoint.py)). The rule reads training numbers only; the evaluation episodes stay unseen.
We evaluated each picked checkpoint once. Source: [`results/so101_summary.json`](results/so101_summary.json).

| Policy | Seed | Checkpoint | Success, all [Wilson 95 %] | Left | Right |
|---|---|---|---|---|---|
| RLlib APPO | 1 | final | 22/40 [0.40, 0.69] | 12/20 | 10/20 |
| RLlib APPO | 1 | iteration 660 (training success 95 %) | 40/40 [0.91, 1.00] | 20/20 | 20/20 |
| RLlib PPO | 1 | final | 17/40 [0.29, 0.58] | 17/20 | 0/20 |
| RLlib PPO | 1 | iteration 307 (training success 99 %) | 39/40 [0.87, 1.00] | 19/20 | 20/20 |
| RLlib APPO | 0 | final | 18/40 [0.31, 0.60] | 10/20 | 8/20 |
| RLlib APPO | 0 | iteration 1260 (training success 87 %) | 36/40 [0.77, 0.96] | 18/20 | 18/20 |
| RLlib PPO | 0 | final | 0/40 [0.00, 0.09] | 0/20 | 0/20 |
| RLlib PPO | 0 | iteration 587 (training success 66 %) | 32/40 [0.65, 0.90] | 14/20 | 18/20 |
| rsl_rl PPO expert | 0 | `model_999.pt` | 39/40 [0.87, 1.00] | 20/20 | 19/20 |
| ONNX export (APPO) | 1 | `policy.onnx` of `APPO_s1/checkpoints/iter_00660` | 40/40 [0.91, 1.00] | 20/20 | 20/20 |
| ONNX export (APPO) | 0 | `policy.onnx` of `APPO_s0/checkpoints/iter_01260` | 35/40 [0.74, 0.95] | 17/20 | 18/20 |

The final checkpoints are poor: 0 to 22 successes of 40. The picked checkpoints have 32 to 40.
The best is APPO seed 1, iteration 660: 40 of 40, as the expert (39 of 40). The intervals of the two overlap.

The export stage of `rllib_so101.sh` exports the evaluated policy with the most successes of its job.
This choice uses the evaluation episodes, so the numbers above are optimistic for the chosen policy.
So we evaluated both exports and the expert again on new episodes. Evaluation seed 20000, 50 episodes for each goal:
`so101_eval.py --eval-seed 20000 --episodes 50 --tag _fresh` (Slurm job 26188137).

| Policy | Seed | Success, all [Wilson 95 %] | Left | Right |
|---|---|---|---|---|
| ONNX export (APPO) | 1 | 98/100 [0.93, 0.99] | 50/50 | 48/50 |
| ONNX export (APPO) | 0 | 96/100 [0.90, 0.98] | 48/50 | 48/50 |
| rsl_rl PPO expert | 0 | 100/100 [0.96, 1.00] | 50/50 | 50/50 |

On new episodes, both APPO exports are near the expert. Their intervals overlap the interval of the expert.

ONNX export ([`export_onnx.py`](export_onnx.py)): the mean of the Gaussian policy and the `MeanStdFilter` in one graph, opset 17.
722,598 bytes, 179,596 parameters. Latency: batch 1, 1 thread, 2000 calls after 200 warm-up calls.

| Export | CPU of the measurement | Largest error, 4096 random observations | Largest error, 600 episode observations | ONNX Runtime, median (p99) | PyTorch, median (p99) |
|---|---|---|---|---|---|
| APPO seed 1, iteration 660 (staged) | AMD EPYC 7402 | 6.7e-6 | 5.7e-6 | 0.043 ms (0.053) | 0.137 ms (0.152) |
| APPO seed 0, iteration 1260 | Intel Xeon Gold 6442Y | 6.7e-6 | 7.6e-6 | 0.020 ms (0.024) | 0.076 ms (0.083) |

ONNX Runtime is 3.2 to 3.9 times faster than PyTorch eager at batch 1. The errors are float32 rounding: the actions reach +-15.
[`stage_hub.py`](stage_hub.py) copies the staged export and the evaluation summaries to
`$IMV_DATA/hf_staging/so101-wordgoal-rllib-appo/` and writes the model card. The card names the choice and shows the
table of new episodes. We did not upload it.

## 11. Experiment (d): fault tolerance and checkpoint restore

[`fault.py`](fault.py) runs APPO on `HalfCheetah-v5` with 32 env runners and 1 learner on 1 GPU.
It trains 4 minutes. Then it kills 8 env-runner processes with SIGKILL and trains 4 more minutes. It does this two times.
Then it saves a checkpoint. A new driver process restores the checkpoint and trains 3 more minutes.
Source: [`results/scaling.json`](results/scaling.json) (key `fault`), Slurm job 26185138, same node as section 9.

![Sampled steps per second and healthy env runners; red lines: SIGKILL](figures/fault_recovery.png)

| Round | Killed | Healthy env runners, lowest | Time until 32 are healthy again | Lowest sampled steps/s | Sampled steps/s after the restart | Restarts (counter) |
|---|---|---|---|---|---|---|
| Baseline | - | 32 | - | - | 25,695 (median) | 0 |
| 1 | 8 of 32 | 24 | 10.2 s | 4,840 | 25,700 | 8 |
| 2 | 8 of 32 | 24 | 10.4 s | 5,167 | 25,620 | 16 |

| Checkpoint and restore | Value |
|---|---|
| Counters in the checkpoint | Iteration 144, 18,083,264 env steps sampled, 18,061 episodes |
| Time to save | 0.05 s |
| Time to restore (`Algorithm.from_checkpoint`, a new driver with 32 env runners) | 18.9 s |
| Learner weights after the restore | Equal to the weights on disk (SHA-256 of all tensors): true |
| First iteration after the restore | Iteration 145, 18,120,128 env steps: the counters go on. Return 2368 |
| Checkpoint metadata | `rllib_checkpoint.json`: checkpoint version 2.1, Ray 2.61.0 |

| Finding | Source |
|---|---|
| The run goes on with 24 env runners. Ray Core restarts the 8 dead actors, because RLlib creates them with `max_restarts` | `env_runner_group.py:144-148` |
| The restart takes about 10 s, not the 60 s of `delay_between_env_runner_restarts_s`. That delay applies only when a call inside the actor raises an exception | `actor_manager.py:203-216`, `algorithm_config.py:612` |
| In the iteration of the kill, sampling falls to about 20 % of the baseline. 24 of 32 env runners would give 75 % | Table above |
| The time resolution is one iteration (at least 5 s) | `min_time_s_per_iteration` in `algos.py` |


## 12. Experiment (e): Prometheus metrics and a Grafana dashboard

Ray starts a metrics agent on each node. It exposes Prometheus text on `--metrics-export-port` (8090 here)
([cluster metrics](https://docs.ray.io/en/releases-2.61.0/cluster/metrics.html)).
`rllib_scaling.sh` starts Prometheus 3.16.0 during the fault test of section 11:

1. It copies the `prometheus.yml` that Ray writes into its session folder. That file finds the targets through `prom_metrics_service_discovery.json`.
2. It adds the token block below, because Ray 2.61 needs the token (section 13.5).
3. It starts Prometheus with a scrape interval of 10 s.
4. After the test, [`metrics_query.py`](metrics_query.py) reads the time series back through the HTTP API.

```yaml
  authorization:
    type: Bearer
    credentials_file: TOKEN_FILE   # rllib_scaling.sh puts the absolute path of ~/.ray/auth_token here; never print the token
```

| Item | Value |
|---|---|
| Metric names in Prometheus | 273 |
| Series read back | 88 metric names (RLlib, node CPU, GPU and memory), 792,822 points, 10-s step, 952 s |
| Saved scrape | [`results/metrics_scrape.prom`](results/metrics_scrape.prom): 69 metric names, 62 of them from RLlib. Addresses, host names and session ids removed |
| Name rule | Prometheus shows each Ray metric with the prefix `ray_`. Counters end with `_total` |
| Check of the counters | The rate of `ray_rllib_env_runner_num_env_steps_sampled_counter_total` over all env runners gives 25,568 steps/s (median, baseline). `fault.py` measured 25,695 steps/s |

[`grafana/rllib_dashboard.json`](grafana/rllib_dashboard.json) has 12 panels.
Each query uses only names of the saved scrape; a test checks this.

| Panel | Query |
|---|---|
| Sampled env steps per second | `sum(rate(ray_rllib_env_runner_num_env_steps_sampled_counter_total[1m]))` |
| Trained env steps per second | `sum(rate(ray_rllib_learner_all_modules_num_env_steps_trained_counter_total[1m]))` |
| Training-step time p50, p95 | `histogram_quantile(0.95, sum by (le) (rate(ray_rllib_algorithm_training_step_time_bucket[5m])))` |
| Learner update time p95 | `histogram_quantile(0.95, sum by (le) (rate(ray_rllib_learner_update_inner_update_time_bucket[5m])))` |
| Dropped steps of the circular buffer | `sum(rate(ray_rllib_utils_circular_buffer_put_ts_dropped_counter_total[1m]))` |
| Healthy env runners, restarts, policy lag, rho clip fraction, return | The gauges `ray_rllib_lesson_*` of `train.RayGauges` |
| Node CPU, GPU use | `ray_node_cpu_utilization`, `ray_node_gpus_utilization` |

To use it: add Prometheus as a data source in Grafana, then import the JSON file (Dashboards, New, Import).
Ray also writes its own dashboards to `/tmp/ray_JOBID/session_latest/metrics/grafana/dashboards/`. They have no RLlib panels.


## 13. What failed

### 13.1 APPO learns less per env step than PPO

The first APPO recipe of this lesson used the circular buffer of the RLlib example `pendulum_appo.py`.
[`slurms/rllib_appo_buffer.sh`](../../slurms/rllib_appo_buffer.sh) compares four buffer settings and PPO on `InvertedPendulum-v5`.
Each setting has 5 seeds, about 400,000 env steps, 4 env runners and a CPU learner.
Slurm jobs 26185384, 26185436 and 26185465; source: [`results/appo_buffer.json`](results/appo_buffer.json).

| Setting | N | K | freq | Sampled steps between target updates | Return at 400k steps, mean [95 % CI] | Seeds above 500 | Mean policy lag | KL coefficient at the end |
|---|---|---|---|---|---|---|---|---|
| `lesson` APPO | 4 | 2 | 1 | 4,096 | 95 [54, 137] | 0 of 5 | 3.5 | 0.0e+00 to 1.1e-16 |
| `default` APPO | 8 | 2 | 2 | 16,384 | 128 [41, 214] | 0 of 5 | 3.5 | 0.0e+00 to 4.3e-01 |
| `example` APPO | 16 | 10 | 2 | 32,768 | 47 [21, 73] | 0 of 5 | 53.6 | 9.1e-04 to 3.4e+00 |
| `reuse` APPO | 4 | 10 | 1 | 4,096 | 195 [-11, 401] | 0 of 5 | 25.3 | 0.0e+00 to 2.6e+09 |
| `ppo` PPO | - | 15 epochs | - | - | 949 [899, 999] | 5 of 5 | - | - |

![InvertedPendulum-v5: APPO buffer settings and PPO](figures/appo_buffer.png)

The column "sampled steps between target updates" is `freq x N x batch` (batch 1024).
It follows from `appo_learner.py:106-113` when the learner trains each batch K times.

| Finding | Evidence |
|---|---|
| PPO solves the task in 400k env steps; no APPO setting reaches 500 | Table above |
| The buffer of the example is the worst setting. Its policy lag is about 15 times that of `lesson` | `example` against `lesson` |
| More passes over each batch (K = 10) help APPO, but the spread across seeds grows | `reuse` against `lesson` |
| The KL coefficient leaves any useful range. It ends at 0.0 or near 1e9 | Last column |

The KL coefficient changes after each gradient update, not after each target update (`appo_learner.py:135-140`).
Each change multiplies it by 1.5 or 0.5 (`appo_torch_learner.py:240-251`).
About 1,075 halvings in a row give exactly 0.0 in float64. The KL loss then has no effect.
0.0 is a fixed point: 1.5 x 0.0 = 0.0. In the SO-101 APPO run the KL rose to 0.047 (above 2 x 0.01), and the coefficient stayed 0.0.
PPO uses each sample in 15 epochs; APPO uses each batch at most K times. This difference fits the ranking.
We did not test it further.

On `HalfCheetah-v5` (section 8, 9 seeds each) APPO also samples faster, and the `lesson` buffer also learns least.
But there the K = 10 settings come close to PPO, and `example` gives the best APPO return.
So the ranking of the buffer settings depends on the task. Tune N, K and freq for each task.
The SO-101 runs (section 10) use the `lesson` buffer: we chose it before the HalfCheetah buffer runs.

### 13.2 `Algorithm.evaluate()` under-reports the returns

`train.py` calls `Algorithm.evaluate()` after training: 10 episodes, no exploration, 1 evaluation env runner.
Its returns were far below the training returns, and they changed much from seed to seed.
[`gym_eval.py`](gym_eval.py) evaluates the same checkpoints without Ray: the filter and the network of the
checkpoint, the mean action, 10 episodes. Source: [`results/compare.json`](results/compare.json), job 26185136.

| Algorithm | Seeds | Training return, last 20 episodes | `gym_eval.py`, mean action | RLlib `evaluate()` |
|---|---|---|---|---|
| PPO | 9 | 1468 [1283, 1654] | 1715 [1376, 2053] | 411 [38, 783] |
| APPO | 9 | 1071 [968, 1174] | 1114 [945, 1284] | 568 [385, 751] |

[`eval_filter_check.py`](eval_filter_check.py) restores two checkpoints and reads the `MeanStdFilter` of each env runner.
Then a blocking `set_state` call sends the filter state of the local env runner to the evaluation env runner.
Source: [`results/evaluate_filter_check.json`](results/evaluate_filter_check.json), run inside job 26185136.

| Checkpoint | Filter count, local env runner | Eval env runner: before, after `evaluate()` 1, after 2 | Eval returns before (3 episodes) | After `evaluate()` 1 (3 episodes) | After a blocking `set_state` (5 episodes) | `gym_eval.py` (10 episodes) |
|---|---|---|---|---|---|---|
| `PPO_s1` | 5,034,926 | 0; 13,013; 26,026 | -16.9, -15.4, -13.7 | 1370.5, -192.4, 1365.1 | 1691.6, 1650.2, 1667.8, 1654.6, 1702.8 (count 5,034,926) | 1666 |
| `APPO_s2` | 342,673 | 0; 13,013; 26,026 | 9.8, 17.9, 14.3 | 882.9, 838.9, 717.0 | 1023.5, 1051.9, 1002.4, 1039.9, 1027.3 (count 342,673) | 1027 |

The evaluation env runner counts only its own observations: 13 episodes of 1001 observations give 13,013.
So `evaluate()` never gives it the filter state of the training env runners. It normalizes with statistics of a few episodes.
A blocking `set_state` call moves the state, and the returns then agree with `gym_eval.py`.
`evaluate()` sends that state with an asynchronous `set_state` call and a timeout of 0 s
(`algorithm.py:1460`, `env_runner_group.py:673`). The default limit is 1 request in flight for each env runner
(`algorithm_config.py:336`). We did not prove which of these steps drops the state.
The two checkpoints gave almost the same `evaluate()` means: 626 and 626, then 416 and 416. We cannot explain this.
The lesson therefore reports `gym_eval.py` returns. SO-101 uses its own evaluation (section 10).


### 13.3 Ray saw 1 CPU

`ray_cluster.sh` first read the core count with `nproc`. The lesson environment sets `OMP_NUM_THREADS=1`.
GNU `nproc` honors `OMP_NUM_THREADS`, so it printed 1. Ray then had 1 CPU and the env runners waited for CPUs.
A test job (26184882) showed it. The fix: `env -u OMP_NUM_THREADS nproc` (`rllib_ncpu` in `ray_cluster.sh`).

### 13.4 A GPU share above 1

A smoke run with 1 seed asked for 1.5 GPUs for each PPO learner. Ray stopped with
`GPU resource quantities >1 must be whole numbers. The specified quantity 1.5 is invalid.`
`rllib_compare.sh` now caps the share at 1.0.

### 13.5 Prometheus got no Ray metrics

Ray 2.61 switches token authentication on by default. The metrics endpoint then answers 401 without the token.
We checked it with `curl` inside job 26185136: 401 without the token, 200 with it.
The first fault job (26184957) therefore scraped 5 metric names, none of them from Ray.
The fix: `rllib_scaling.sh` adds `authorization: type: Bearer` with `credentials_file` to the Prometheus configuration.

### 13.6 SAC is slow and leaves its GPU idle

SAC learns the most per env step (section 8), but each run sampled only about 28 env steps per second.
In its 178 minutes each run sampled 0.33 M env steps, not the 1 M steps of the upstream example.
Each SAC learner had its own L40S GPU. The mean use of these 3 GPUs was 1.8 % (section 8).
Each learner made about 63,000 gradient updates (batch 256): 178 minutes / 63,000 is about 170 ms for each update.
Source: `num_target_updates` and `env_steps_trained` (16.2 M = 63,201 x 256) in `metrics.jsonl` of `SAC_s0`.

We sampled the stacks of one SAC driver and of its learner actor with `py-spy` (60 s each, job 26185136).
The two processes take turns. `ps` showed 48 % of one core for the driver, 47 % for the learner, 10 % for the env runner.

| Process | Share of the busy samples | Code |
|---|---|---|
| Driver | 43 %: `LearnerGroup.update` sends the sampled episodes to the learner actor. Pickling alone is 25 % | `dqn.py:711` |
| Driver | 29 %: the prioritized episode replay buffer samples 256 steps as episode objects | `dqn.py:683`, `prioritized_episode_buffer.py:505` |
| Driver | 7 %: the new priorities go back into the buffer | `dqn.py:748` |
| Learner | 39 %: unpickling the episodes (`_frombuffer`, `_deserialize_pickle5_data`) | Ray serialization |
| Learner | 17 %: the learner connector turns the episodes into a train batch | `learner.py:1709` |
| Learner | 13 %: the forward pass, the backward pass and the optimizer step of the twin-Q networks | `torch_learner.py:532` |

So the GPU computes for a small part of each update. The rest is Python work on the CPU for each batch of 256 steps.
A GPU does not make this SAC recipe faster. More SAC runs on the same node do: each run keeps about 1 core busy.
Single-process SAC codes keep the replay buffer in the training process, for example
[CleanRL `sac_continuous_action.py`](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/sac_continuous_action.py).
Then no batch crosses a process boundary. We did not test this with RLlib. Raw stacks: `sac_profile/` in the run folder (not in git).


### 13.7 Preemption

The partition with free GPU nodes preempts jobs and requeues them.
Slurm preempted the scaling job 26185138 three times in its first 15 minutes.
It preempted the first SO-101 job (26185137) once; job 26185256 replaced it with checkpoints every 5 minutes.
All scripts skip finished runs. `train.py --auto-resume` continues from the last checkpoint and keeps the wall clock.

Seed 0 of SO-101 had three more preemptions (jobs 26185256, 26187722): two near 100 min, one at 133 min.
The next start estimate was 2 hours later. So we stopped the training of seed 0 after 133 min.
A CPU job (26187994) ran the evaluation and the pick stage. Slurm preempted it too, so the export ran inside job 26185136.

A restore does not keep the KL coefficient of APPO. `Learner.get_state` saves the module, the optimizer and the metrics
(`learner.py:1615-1626`), not `curr_kl_coeffs_per_module` (`appo_learner.py:61`). After the restart the coefficient began again at 1.0:

| Iteration of APPO seed 0 | 1200 (checkpoint) | 1205 (first after the restart) | 1206 | 1207 | 1208 |
|---|---|---|---|---|---|
| KL coefficient | 0.0 | 1.0 | 0.5 | 0.33 | 0.14 |

Source: `metrics.jsonl` of the run. In the last 33 minutes the coefficient moved between 1e-13 and 4.1. It did not reach 0.0 again.

### 13.8 Shutdown messages with several learners

With 2 or 4 learners, the end of a run printed errors after the last iteration. The results were complete.

| Job | Message |
|---|---|
| Smoke job 26184957, points `n110_l2` and `n110_l4` | `RuntimeError: ProcessGroupNCCL not initialized` |
| Job 26185138, points `n110_l2` and `n110_l4` | `Torch process group shutdown timed out after 30 seconds` (warning) |

### 13.9 The docs name another checkpoint file

The checkpoint docs name a `metadata.json` file in each checkpoint folder
([checkpoints](https://docs.ray.io/en/releases-2.61.0/rllib/checkpoints.html); `doc/source/rllib/checkpoints.md:23, 141, 161`).
Ray 2.61.0 writes `rllib_checkpoint.json` with the same keys: Ray version, Ray commit, checkpoint version 2.1.
`train.py --auto-resume` therefore looks for `rllib_checkpoint.json`.

### 13.10 Smaller items

| Item | Effect | Fix |
|---|---|---|
| `ray stop` on a shared machine | It stops every Ray process of the user on that machine, also those of other jobs | The scripts run `ray stop` only inside their own job, which has the whole node |
| Usage statistics | `ray start` sends them unless `RAY_USAGE_STATS_ENABLED=0` or `--disable-usage-stats` | `ray_cluster.sh` sets both |
| A URL conflict of `mujoco-warp` in the install | `uv pip install` stopped on two sources for one package | `--no-sources` in `install_env.sh` |
| Deprecation warnings of the default APPO and PPO modules | `RLModule(config=...)` warnings in every log | None; they come from RLlib's own default modules |
| The first two-node run | It used the old APPO buffer (N = 16, K = 10, freq 2) | Job 26185258 repeated it with the lesson recipe (section 7.1) |



### 13.11 GPU memory

The rule of this repository for GPU jobs: use 60 % to 80 % of the GPU memory. Two ways get there: a larger batch,
or more processes on each GPU. The throughput must still rise. The jobs of sections 8 to 11 used much less.
Source: `nvidia-smi` every 30 s. The share uses the nominal memory of the GPU.

| Job | GPU | Highest memory used | Share |
|---|---|---|---|
| Compare 26185136 (section 8) | L40S, 48 GB | 1,107 MiB on the SAC GPUs, 6,479 MiB on the shared GPU 3 | 2.3 %, 13 % |
| Scaling 26185138 (section 9) | A100-SXM4, 80 GB | 1,227 MiB | 1.5 % |
| SO-101 seed 0 (section 10) | A100-PCIE, 40 GB | 1,495 MiB | 3.6 % |
| SO-101 seed 1 (section 10) | H200 NVL, 141 GB | 1,505 MiB | 1.0 % |

So we stopped the two jobs that had more than 30 minutes left (compare and SO-101 seed 1).
Then [`slurms/rllib_batch_sweep.sh`](../../slurms/rllib_batch_sweep.sh) measured memory and throughput against the batch size.
Slurm job 26188113: 128 cores of an AMD EPYC 9555 node, 4 x H200 NVL. Each phase runs 6 minutes.
The memory and use columns skip the first minute of a phase (`nvidia-smi` every 5 s).
Source: [`results/batch_sweep.json`](results/batch_sweep.json).

SO-101: APPO and PPO at the same time, 59 env runners and 2 learners (1 GPU each) for each algorithm:

| Phase | APPO batch per learner | PPO batch per learner (minibatch) | GPU memory, highest GPU | GPU use, GPUs 0 to 3 (%) | APPO sampled steps/s | APPO trained steps/s | APPO learner update, s | PPO sampled steps/s |
|---|---|---|---|---|---|---|---|---|
| `so101_x1` | 8,192 | 32,768 (8,192) | 1,503 MiB (1.0 %) | 3.8, 1.4, 1.9, 3.8 | 17,730 | 36,076 | 0.060 | 10,302 |
| `so101_x4` | 32,768 | 65,536 (16,384) | 2,075 MiB (1.4 %) | 0.5, 1.8, 1.2, 0.3 | 18,347 | 37,569 | 0.153 | 10,638 |
| `so101_x16` | 131,072 | 131,072 (32,768) | 3,931 MiB (2.7 %) | 0.0, 2.9, 0.3, 1.5 | 18,294 | 36,717 | 0.296 | 10,869 |

SAC on `HalfCheetah-v5`: 8 runs at the same time, 2 on each GPU (`--gpus-per-learner 0.5`), 1 env runner each:

| Phase | SAC batch | Runs (2 on each GPU) | GPU memory, highest GPU | GPU use, GPUs 0 to 3 (%) | Sampled steps/s, sum of runs | Trained steps/s, sum of runs | Gradient updates/s, sum of runs |
|---|---|---|---|---|---|---|---|
| `sac_b256` | 256 | 8 | 2,649 MiB (1.8 %) | 32.4, 25.4, 19.4, 24.3 | 502 | 25,711 | 100.4 |
| `sac_b4096` | 4,096 | 8 | 3,069 MiB (2.1 %) | 1.8, 2.2, 0.8, 1.8 | 48 | 39,619 | 9.7 |
| `sac_b65536` | 65,536 | 8 | 9,649 MiB (6.7 %) | 0.0, 1.1, 0.0, 2.8 | - | - | - (no iteration after the first update ended in 3.7 min; we stopped the job) |

| Finding | Evidence |
|---|---|
| SO-101: a 16 times larger batch raises the GPU memory from 1.0 % to 2.7 %. Sampling rises only 3 % (APPO) and 6 % (PPO) | SO-101 table |
| At each batch size APPO trains about 2 steps for each sampled step (K = 2). So the learners keep up, and the 118 CPU env runners set the throughput | Trained / sampled |
| A larger batch only makes fewer and larger updates: the APPO update takes 0.06 s, then 0.30 s | Update column |
| For 60 % memory, a straight line through the SO-101 points needs about 4.3 M steps for each learner. That is about 8 minutes of sampling for one update | 1,503 MiB at 8,192 steps, 3,931 MiB at 131,072 steps: 20 KB for each step |
| SAC: RLlib keeps 200 updates for each 1000 sampled steps at each batch size. So a 16 times larger batch makes each env step 16 times more work | `env_steps_trained` in `metrics.jsonl` |
| With batch 4096, one SAC update takes 0.82 s instead of 0.08 s. The GPU use falls from 19-32 % to below 2.5 % | SAC table |
| The SAC time goes into the transfer of the sampled episodes to the learner (section 13.6). That work grows with the batch; the GPU waits | Section 13.6 |
| 2 SAC runs on each GPU gave each run 62 env steps/s. Job 26185136 gave 28 with 1 run on each GPU, on another node with more load | SAC table, section 13.6 |

So in this lesson a larger batch does not raise the throughput. The memory target is out of reach while the
throughput rises. The limit is CPU MuJoCo. More processes raise the GPU use: 2 SAC runs on each GPU gave 19 % to 32 %.
More seeds at the same time do the same. GPU simulators fill the GPU (section 14). We did not train again with a larger batch.

### 13.12 SO-101: the policy noise jumps after the peak

Section 10 shows the pattern in all four SO-101 runs: the training success reaches 95 % to 100 %, then falls.
In PPO the fall starts with a jump of the policy entropy within a few iterations (`metrics.jsonl` of the runs):

| Run | Iterations | Policy entropy | Training return | Training success |
|---|---|---|---|---|
| PPO seed 1 | 370 to 373 (minute 43) | 6.0 to 61.2 | 52.4 to -124.6 | 99 % to 54 % |
| PPO seed 0 | 576 to 581 (minute 100) | 7.9 to 54.6 | 43.6 to -112.3 | 97 % to 55 % |

RLlib reports the entropy of the diagonal Gaussian as the sum over the 6 action dimensions
(`torch_distribution.py:223-224`). For one dimension it is 1.419 + log(sigma).
So an entropy of 61 gives a geometric-mean sigma of about 6,500 for each joint. The action limit is 15.
RLlib clamps log(sigma) only at +-20 (`log_std_clip_param`, `default_model_config.py:169-175`, `ppo_catalog.py:178`).
At the end of training the PPO entropy was lower again: 24.6 and 27.3, a sigma of 15 and 23. That is still the size of the action range.
APPO shows no such jump. Its highest entropy was 13.0 and 14.3 (sigma about 2.6), but its training success also fell (section 10).

Possible causes of the PPO jump. We did not test them:

| Possible cause | Where |
|---|---|
| PPO has no KL loss (`use_kl_loss=False`) and 8 epochs on each batch. Only the ratio clip limits a step | [`algos.py`](algos.py) lines 88-90 |
| The network computes log(sigma) from the hidden features (`free_log_std=False`). One update of the last layer can move all 6 values far | `default_model_config.py:169` |
| The entropy bonus (`entropy_coeff` 0.005) rewards a larger sigma | [`algos.py`](algos.py) lines 88, 110 |

For clipped actions, Fujita and Maeda give a policy gradient with less variance (CAPG, [arXiv 1802.07564](https://arxiv.org/abs/1802.07564)).
RLlib 2.61 does not have it. What we did: [`pick_checkpoint.py`](pick_checkpoint.py) picks the kept checkpoint with the highest training success.
The tests for the causes are in the list of section 15: `use_kl_loss=True`, `free_log_std=True`, `entropy_coeff` 0.

## 14. Industry practice

| Topic | Practice | Here |
|---|---|---|
| Cluster manager | Kubernetes with [KubeRay](https://docs.ray.io/en/releases-2.61.0/cluster/kubernetes/index.html): a `RayCluster` or `RayJob` resource, head and worker pods | Slurm: one Ray cluster for each batch job |
| Autoscaling | The Ray autoscaler adds worker pods or VMs when tasks wait for resources | None: a Slurm job has a fixed node count |
| Env-runner failures | Restart the actor, go on with the healthy ones (`restart_failed_env_runners=True`) | Measured in section 11 |
| Learner and head failures | Production restarts the run from the last checkpoint | Not tested; `--auto-resume` after a Slurm requeue |
| Checkpoints | Save often to shared storage; keep several; test the restore | Every 5 to 10 min; SO-101 keeps each one (`--keep-checkpoints`); the restore test of section 11 |
| Model choice | Choose the checkpoint on a validation number; report the test number on data that the choice did not see | The pick by training success, then new evaluation episodes (section 10) |
| Metrics | Prometheus scrapes each Ray node; Grafana shows Ray's dashboards plus own panels; alerts on throughput and restarts | Section 12 |
| Spot and preemptible capacity | Cheap nodes that the provider takes back; checkpoints and requeue make them usable | Slurm preempted and requeued the GPU jobs of this lesson (section 13) |
| Versions | RLlib changed its API stack in 2.x; pin the Ray version and test the checkpoint format on an upgrade | `ray==2.61.0` and 181 other pins in `env/pins.txt` |
| Simulation throughput | Many CPU env runners for CPU simulators. GPU simulators (MJX, MuJoCo Warp, Isaac Lab) put thousands of envs on one GPU | CPU MuJoCo; the rsl_rl expert of the Nemotron-VLA lesson uses MuJoCo Warp |

## 15. Verification

| Check | Command (from the repository root) | Result |
|---|---|---|
| Tests | `$PY -m pytest -q -p no:cacheprovider reinforcement_learning/rllib/tests` (environment of section 5.1) | 34 passed in 59 s (CPU, 1 thread) |
| V-trace against RLlib | `tests/test_vtrace.py` | Eq. 1, Remark 1 and `vtrace_torch` of RLlib agree to 1e-10 (two clip settings) |
| Deploy module against RLlib | `tests/test_lesson.py` | `DeployPolicy` equals filter + `forward_inference` to 1e-6; ONNX equals torch to 1e-5 |
| Grafana queries | `tests/test_lesson.py::test_dashboard_queries_use_scraped_metrics` | Each `ray_*` name of the dashboard is in `results/metrics_scrape.prom` |
| Kaggle notebook is current | `python reinforcement_learning/rllib/kaggle/build_kaggle.py --check` | Up to date (32 cells, no stored outputs) |
| Kaggle notebook runs | [`kaggle/proof_job.sh`](kaggle/proof_job.sh): `jupyter nbconvert --execute` in an empty folder, as a user and as `root` | Slurm job 26188183, 48 cores for each run: exit 0 as a user (325 s) and as `root` (293 s). APPO on `InvertedPendulum-v5`: 0.30 M env steps, return without exploration 218 and 118. SO-101 with the staged ONNX file: 40/40 in both runs, as on the cluster |
| Leak check | `python tools/public_export.py check reinforcement_learning/rllib` and each job script | 0 findings |
| Style | `ste_lint.py README.md` | 0 long, 0 passive, 0 filler |

### What did not run, and what the tests do not cover

| Item | Reason |
|---|---|
| KubeRay, the Ray autoscaler | The cluster runs Slurm only (section 14) |
| A learner failure, a head-node failure | Not tested. The fault-tolerance page of the docs covers env runners only. `--auto-resume` after a requeue is our only cover |
| Several seeds for scaling and fault points | One seed for each point; section 9 names the one point that failed |
| SAC with more than one learner, SAC on SO-101 | SAC is too slow here (section 13.6); `algos.py` refuses the SO-101 recipe for SAC |
| SAC to 1 M env steps | We stopped the job at 0.33 M env steps for the GPU memory rule (section 13.11) |
| SO-101 training to 270 minutes | Preemptions stopped seed 0 at 133 min; we stopped seed 1 at 82 min (section 10) |
| Tests of the causes of section 13.12 | Not run: `use_kl_loss=True`, `free_log_std=True`, `entropy_coeff` 0. Each needs SO-101 runs of 1 to 2 hours |
| More than 2 seeds on SO-101 | The interval of the evaluation covers the episodes, not the training seeds |
| Upload to the Hugging Face Hub and to Kaggle | Not in the scope of this lesson. The files wait in `$IMV_DATA/hf_staging/` |
| A real SO-101 arm | Simulation only |
| `train.py`, `fault.py`, `report.py` end to end | The Slurm jobs run them; the tests cover their pure functions only |


## 16. What is from upstream and what is ours

| Part | Origin |
|---|---|
| RLlib, Ray Core, the APPO, PPO and SAC code | Upstream, installed from PyPI (`ray==2.61.0`). Not copied |
| `probe_learner.py` | Ours. A subclass of `APPOTorchLearner`; it calls the upstream loss and adds diagnostics |
| `vtrace.py`, all tests | Ours, from the equations of the IMPALA paper |
| The recipes in `algos.py` | Ours. They start from the upstream examples (section 1.2) and change what section 13 names |
| `so101_env.py`, `so101_eval.py` | Ours. They use the SO-101 scene and the protocol of `vla/nemotron_vla` without a change |
| `ray_cluster.sh` | Ours, after the manual start of the Ray docs for Slurm |
| Prometheus configuration | Ray writes `prometheus.yml`; our job adds the `authorization` block |

## 17. Licenses

| Item | License |
|---|---|
| Our code in this folder | Apache-2.0, the license of this repository |
| Ray and RLlib 2.61.0 | Apache-2.0 |
| Prometheus 3.16.0 | Apache-2.0 |
| MuJoCo | Apache-2.0 |
| MuJoCo Playground (`SO101PickCube`) | Apache-2.0 |
| MuJoCo Menagerie `robotstudio_so101` | Apache-2.0 |
| gymnasium 1.2.2 (`HalfCheetah-v5`, `InvertedPendulum-v5`) | MIT |
| The exported SO-101 policy | Apache-2.0 |

## 18. Sources

| Source | Used for |
|---|---|
| Ray at commit `57eb444` (tag `ray-2.61.0`), `python/ray/rllib/` | Code facts with file and line |
| [RLlib key concepts](https://docs.ray.io/en/releases-2.61.0/rllib/key-concepts.html), [algorithms](https://docs.ray.io/en/releases-2.61.0/rllib/rllib-algorithms.html), [scaling guide](https://docs.ray.io/en/releases-2.61.0/rllib/scaling-guide.html) | Architecture, scaling knobs |
| [Fault tolerance](https://docs.ray.io/en/releases-2.61.0/rllib/rllib-fault-tolerance.html), [checkpoints](https://docs.ray.io/en/releases-2.61.0/rllib/checkpoints.html) | Sections 11, 13 |
| [Cluster metrics](https://docs.ray.io/en/releases-2.61.0/cluster/metrics.html), [Ray on Slurm](https://docs.ray.io/en/releases-2.61.0/cluster/vms/user-guides/community/slurm.html) | Sections 7, 12 |
| L. Espeholt et al., "IMPALA", [arXiv 1802.01561](https://arxiv.org/abs/1802.01561), Section 4, Eq. 1, Remark 1 | V-trace |
| M. Luo et al., "IMPACT", [arXiv 1912.00167](https://arxiv.org/abs/1912.00167) | APPO target network and circular buffer |
| Digest `rllib.md` in the private wiki folder `_digests/` | Code and docs digest, not in git |
