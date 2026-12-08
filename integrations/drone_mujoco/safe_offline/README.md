# Safe Offline RL on the X2 Gate Course: EpiFlow, Flow BC and IQL

The drone RL lesson (`integrations/drone_mujoco/rl/`) trains PPO online in the simulator.
This page asks another question. Can a policy learn the course from a fixed data set and never touch a gate or the floor?
It trains our PyTorch EpiFlow ([`reinforcement_learning/epiflow/`](../../../reinforcement_learning/epiflow/README.md)) and two baselines on the same data.
It evaluates them on 256 held-out tracks with the protocol of [`../rl/evaluate.py`](../rl/evaluate.py), fixed before any training.
All results are from simulation. No policy flew a real drone.

## 1. Overview

| Item | Value |
|---|---|
| Data | Two sets of 1,000,000 transitions. `shared`: from `rl/dataset.py` of the drone RL lesson (PPO 600k, PID 200k, random 200k; 19,843 episodes). `scripted`: our gate pilot with noise and random actions (1,000,256 transitions, 6275 finished episodes) |
| Constraint `l(x)` | Signed distance (m) between the X2 collision geoms and the nearest gate or floor geom, before the step (`h_obs`). Clip range `[-0.5, 1.0]`. After a crash: `-0.5` |
| Methods | EpiFlow: `tau 0.9`, `lambda 0.25`, `alpha 0.1`, discounted HJ safety backup. `epiflow_paper`: the safety backup of the paper text. Flow BC: the EpiFlow teacher alone. IQL: crash penalty in the reward only |
| Sweep | EpiFlow with `tau` in {0.7, 0.8} and `lambda` in {0, 0.1, 1.0} |
| Seeds | 5 for EpiFlow, `epiflow_paper`, BC and IQL; 3 for each sweep setting. Shared data: 35 runs. Scripted data: the 4 main methods, 20 runs. 100,000 steps each, critic batch 1024, actor batch 2048 |
| Evaluation | `heldout_v1` of `rl/evaluate.py`: 256 episodes, a random rotated track, dynamics randomization, wind and sensor noise in each. Deterministic action (`eta = 0`) |
| Result | Shared data: no method learns the course (EpiFlow 2.3 %, BC 4.1 %, IQL 4.4 % held-out success). Scripted data: BC 23.2 %, IQL 23.8 %, EpiFlow 0.0 %. The flow teacher inside the EpiFlow checkpoints flies like BC, so the one-step actor loses the skill (section 6) |
| Export | Each run: ONNX opset 17, batch 1 and dynamic batch, with a JSON file of names, shapes and normalization |

## 2. Core Architecture

```mermaid
flowchart LR
  S["scripted.py<br/>gate pilot + noise + random actions"] --> H5["HDF5 data set<br/>schema of rl/dataset.py"]
  RL["rl/dataset.py<br/>PPO, PID, random"] -.-> H5
  H5 --> L["data.py<br/>l(x) labels, z range"]
  L --> T["run.py train<br/>EpiFlow / BC / IQL, one process per run, round robin over GPUs"]
  T --> X["export.py<br/>ONNX + JSON"]
  T --> E["heldout.py<br/>rl/evaluate.py run_shard, 16 CPU processes"]
  E --> SUM["run.py summary<br/>Wilson intervals"]
  SUM --> HF["stage_hf.py<br/>Hugging Face folder, EpiFlow only, no upload"]
```

| File | Content |
|---|---|
| [`scripted.py`](scripted.py) | `GatePilot`: a geometric gate controller on the policy observation. `collect`: rollouts with action noise; the fields of `rl/dataset.py` |
| [`data.py`](data.py) | `load`: the HDF5 file to EpiFlow arrays. The `l` labels (below), the return-to-go range of `z` |
| [`run.py`](run.py) | `train`, `evaluate`, `run` (all runs on one node), `summary` |
| [`heldout.py`](heldout.py) | Swaps the policy factory of `rl/evaluate.py` in each worker process and calls its `run_shard` and `summarize` unchanged |
| [`export.py`](export.py) | ONNX graphs with the observation normalization inside, parity check against onnxruntime |
| [`stage_hf.py`](stage_hf.py) | Model card and files for `$IMV_DATA/hf_staging/x2-gates-epiflow/` |
| [`tests/`](tests/) | Labels, return-to-go with interleaved rows, ONNX parity, checkpoint round trip, the pilot on the fixed track |

### 2.1 The labels

A terminal transition has no next value. `data.py` folds the last state into the label of the transition:

| Transition | `ell` |
|---|---|
| Not terminal (also at the 15 s time limit) | `l(x) = clip(h_obs, -0.5, 1.0)` |
| Crash (contact, out of bounds, missed gate) | `min{l(x), gamma * (-0.5)}` |
| Finish | `min{l(x), gamma * l(x')}` |

With this label the terminal target of `epiflow.py`, `min{ell, r - z}`, equals `min{l(x), gamma min{l(x'), -z'}}`: the exact one-step tail.

### 2.2 The range of z

The upstream rule `[min r, max r] / (1 - gamma)` gives a lower bound near `-500` here: the crash penalty is a one-time reward of `-5`.
`data.py` uses the range of the discounted return-to-go in the data. The data files store the rows of parallel environments interleaved, so the code sorts by episode first.

### 2.3 The safety backup: one change after the first training

The first run (scripted data, job 1 in section 6) used the safety backup of the paper text, `min{l, gamma V'}`.
Look at step 10,000 of seed 0 in its six EpiFlow settings. `V_hat >= 0` held for only 1 % to 8 % of the sampled pairs `(x, z)`.
The batch mean of `z*` was -21.4 to -22.6, near the lower end of the range `[-23.5, 8.9]`.
The cause is in the equation. On a state that can stay safe forever, the fixed point is `c = gamma c`, so `V_s = 0`.
The sign test of `z*` then has no margin, and small errors of the critic decide it (lesson section 7.3).
The upstream code uses the discounted HJ form `(1 - gamma) l + gamma min{l, V'}`. It keeps a margin near the mean of `l`.
From then on, all EpiFlow settings use the discounted HJ form. `epiflow_paper` keeps the paper form for the comparison.
We made this change before any held-out evaluation of an EpiFlow run.

### 2.4 What the shared data holds

The HDF5 attribute `meta` of `x2_gates_mixed.hdf5` gives the plan and the events of each source:

| Source | Transitions | Episodes | Finished episodes | Contact events | Behavior on `heldout_v1` (drone RL lesson) |
|---|---|---|---|---|---|
| PPO stage A, seed 0, 50M steps; action noise 0, 0.1, 0.2, 0.4 | 600,000 | 14,406 | 2007 (13.9 %) | 11,460 | Stage A alone after 100M steps (not this 50M checkpoint): 5.2 % success, 3 seeds ([`../rl/README.md`](../rl/README.md), section 6.2) |
| Cascade PID; noise 0 and 0.2 | 200,000 | 1526 | 572 (37.5 %) | 748 | 40.2 % [34.4, 46.3] success |
| Uniform random actions | 200,000 | 3911 | 14 (0.4 %) | 231 | - |

So 13 % of all episodes finish the course. The best source is the PID controller.
An offline method can stitch good pieces of the episodes. It cannot learn a skill that no episode shows.

### 2.5 A safety filter from the learned `Q_s`

On Boat, the learned `Q_s` alone was nearly as safe as the start set allows. A filter with `Q_s` raised the safety rate of the EpiFlow actor (lesson section 9.4).
`heldout.py` method `epiflow_qs_filter` applies the same idea to the drone.
It keeps the EpiFlow action for `eta = 0` if `Q_s(x, a) >= 0`. Else it takes the action with the highest `Q_s` among 17 actor actions. These use `eta = 0` and 16 fixed noise vectors (seed 0).
We fixed this rule before the first held-out result of a drone EpiFlow run. The summary lists it as `epiflow+qs_filter`.

## 3. Prerequisites

| Item | Value |
|---|---|
| Environment | `$IMV_DATA/epiflow/venv_ours` from [`install_env.sh`](../../../reinforcement_learning/epiflow/install_env.sh) |
| Read only | `integrations/drone_mujoco/rl/x2_gate_env.py`, `rl/evaluate.py`, `scene/course.py` (the drone RL lesson owns them) |
| GPU | One node; compute capability 7.5 or newer |

## 4. Quickstart

```bash
# from the repository root
PY=$IMV_DATA/epiflow/venv_ours/bin/python
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m pytest -q integrations/drone_mujoco/safe_offline

# all stages on one GPU node: data (scripted), 35 runs, held-out evaluation, summary
tools/submit.sh slurms/epiflow_drone.sh
# the same on the data set of the drone RL lesson
tools/submit.sh --export=ALL,DATA=shared slurms/epiflow_drone.sh

# stage the EpiFlow seeds of one finished run as a Hugging Face folder (no upload)
RUN=$IMV_DATA/epiflow/drone/runs/26188119
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m integrations.drone_mujoco.safe_offline.stage_hf --run $RUN --out $IMV_DATA/hf_staging/x2-gates-epiflow
```

## 5. API/Interface

| Command | Output in `WORK/VARIANT_sSEED/` |
|---|---|
| `run train --data F --work W --variant V --seed S` | `agent.pt`, `train_log.jsonl`, `train_meta.json`, `onnx/` |
| `run evaluate --work W --variant V --seed S --procs 16` | `eval_heldout.json`, `eval_nominal.json` |
| `run evaluate ... --qs-filter` (EpiFlow variants) | `eval_heldout_qs_filter.json`, `eval_nominal_qs_filter.json`: the `Q_s` filter of section 2.5 |
| `run evaluate ... --teacher` (EpiFlow variants) | `eval_heldout_teacher.json`, `eval_nominal_teacher.json`: the flow teacher inside the EpiFlow checkpoint, a diagnostic (section 6.3) |
| `run run --data F --work W --gpus 4 --cpu 120` | all of the above for all variants and seeds; `status.json` |
| `run summary --work W --out F.json` | pooled rates with Wilson intervals, `t` intervals over seeds, diagnostics |

| ONNX graph | Inputs | Output |
|---|---|---|
| `policy` (EpiFlow, BC) | `obs` (batch, 46), `eta` (batch, 4) | `action` (batch, 4) in `[-1, 1]` |
| `policy` (IQL) | `obs` (batch, 46) | `action` (batch, 4) |
| `safety_value` (EpiFlow) | `obs` | `v_s` (batch, 1) |
| `epigraph_value` (EpiFlow) | `obs`, `z` (batch, 1) | `v_hat` (batch, 1) |

## 6. Verification

### 6.1 Held-out result on the shared data

Job 26188119: one node with 4 H200 GPUs, 35 runs, 9 processes on each GPU, wall time 9857 s.
Mean GPU use 99.4 %, 99.1 %, 87.2 % and 73.6 %. GPU memory: 5.1 to 9.2 GB mean, 11.5 GB peak, of 141 GB.
The `Q_s` filter and teacher evaluations ran after the job on CPU, 10 s to 22 s for each run.
Numbers: [`results/shared_summary.json`](results/shared_summary.json).

Protocol `heldout_v1`, 5 seeds x 256 episodes for each row. Brackets: Wilson 95 % over the pooled episodes.
"Crash (any)" counts contact, a missed gate and a flight out of bounds. "Nominal track" is one episode without randomization.

| Method | Course success | Crash (any) | Contact | Gates passed (mean of 3) | Nominal track flown |
|---|---|---|---|---|---|
| `epiflow` (staged) | 2.3 % [1.6, 3.3] | 97.7 % [96.7, 98.4] | 95.0 % [93.7, 96.1] | 0.58 | 0 of 5 seeds |
| `epiflow+qs_filter` | 2.7 % [2.0, 3.8] | 97.2 % [96.1, 98.0] | 94.5 % [93.1, 95.6] | 0.58 | 0 of 5 |
| `epiflow+teacher` (diagnostic: the flow teacher inside the same checkpoint) | 4.3 % [3.3, 5.6] | 95.7 % [94.4, 96.7] | 94.1 % [92.6, 95.2] | 0.75 | 5 of 5 |
| `epiflow_paper` | 6.6 % [5.3, 8.1] | 93.3 % [91.8, 94.5] | 91.6 % [90.0, 93.0] | 0.78 | 0 of 5 |
| `epiflow_paper+qs_filter` | 5.2 % [4.1, 6.5] | 94.8 % [93.4, 95.9] | 92.5 % [90.9, 93.8] | 0.80 | 0 of 5 |
| `bc` (flow BC) | 4.1 % [3.1, 5.3] | 95.9 % [94.7, 96.9] | 94.1 % [92.7, 95.3] | 0.76 | 5 of 5 |
| `iql` | 4.4 % [3.4, 5.6] | 95.6 % [94.4, 96.6] | 94.0 % [92.5, 95.2] | 0.78 | 5 of 5 |

For comparison: the cascade PID source of the data gives 40.2 % [34.4, 46.3] on the same protocol (section 2.4).

### 6.2 The `tau` and `lambda` sweep

3 seeds x 256 episodes for each row. The first row is `epiflow` with the same seeds (0, 1, 2).
The last two columns come from 20,000 data samples (`train_meta.json`, `diagnostics`).

| `tau` | `lambda` | Course success | Contact | Out of bounds | Nominal track flown | `z*` at a bound | `V_s < 0` where `l >= 0` |
|---|---|---|---|---|---|---|---|
| 0.9 | 0.25 | 3.4 % [2.3, 4.9] | 93.8 % [91.8, 95.3] | 0.5 % | 0 of 3 | 62 % | 46 % |
| 0.7 | 0.25 | 10.5 % [8.6, 12.9] | 72.4 % [69.1, 75.4] | 9.5 % | 3 of 3 | 92 % | 78 % |
| 0.8 | 0.25 | 5.1 % [3.7, 6.9] | 62.9 % [59.4, 66.2] | 19.1 % | 0 of 3 | 85 % | 65 % |
| 0.9 | 0 | 0.0 % [0.0, 0.5] | 94.7 % [92.8, 96.0] | 0.5 % | 0 of 3 | 28 % | 46 % |
| 0.9 | 0.1 | 3.5 % [2.4, 5.1] | 92.6 % [90.5, 94.2] | 0.4 % | 0 of 3 | 59 % | 46 % |
| 0.9 | 1.0 | 5.5 % [4.1, 7.3] | 90.4 % [88.1, 92.3] | 0.4 % | 0 of 3 | 65 % | 46 % |

With the `Q_s` filter, `tau 0.7` gives 11.3 % [9.3, 13.8] success and 50.5 % contact, but 33.3 % out of bounds.

### 6.3 What the results show

1. No method learns the course from this data. The best row of section 6.1 finishes 6.6 % of the episodes; the PID source alone finishes 40.2 %.
   Only 13 % of the data episodes finish (section 2.4). An offline method cannot learn a skill that the data does not show.
2. EpiFlow is not safer than the baselines here. Its contact rate is 95.0 %. BC and IQL give 94.1 % and 94.0 %, and the intervals overlap.
   Its success rate is lower.
   It also fails the nominal track with all 5 seeds. BC and IQL fly it with all 5 seeds.
3. The learned safe set is small. `V_s < 0` on 96 % of the crash labels, but also on 46 % of the labels with `l >= 0`. `z*` sits at a bound on 62 % of the samples.
   The drone has no exact viability check like the Boat grid (lesson section 8.4). So we cannot say how much of this is true.
4. The `Q_s` filter does not help on the drone: 2.3 % to 2.7 % success, 95.0 % to 94.5 % contact. The intervals overlap.
   On Boat, the same filter raised the safety rate (lesson section 9.4). There, `Q_s` was nearly exact.
   With `tau 0.7`, the filter trades contact for flights out of bounds. The crash rate stays at 88 %.
5. A lower `tau` gives less contact and, at 0.7, the highest success (10.5 %). The seed spread is large: t 95 % interval over the 3 seeds -3.4 % to 24.5 %.
   We fixed the staged setting (`tau 0.9`) before the first result and keep it. A setting chosen on the held-out tracks would need new tracks for a fair number.
6. The value diagnostics do not explain the ranking. `tau 0.7` has the most samples with `z*` at a bound (92 %) and the highest success.
7. `lambda 0` gives 0 % success. Unlike on Boat, `V_hat` keeps a spread over `z` (5.9, against 6.6 for `lambda 0.25`). `lambda` 0.1, 0.25 and 1.0 give 3.4 % to 5.5 %, without a clear trend.
8. The safety backup of the paper (`epiflow_paper`) gives more success than the code backup (6.6 % against 2.3 %). On Boat it was the other way round (lesson section 9.2).
9. The flow teacher inside each EpiFlow checkpoint flies like flow BC: 4.3 % success, the nominal track with all 5 seeds.
   So the one-step actor (Eq. 17) loses what the teacher knows. The actor loss is `-Q_hat(x, z*, a) + alpha * distill`, with `alpha 0.1` of the paper.
   The teacher does not depend on `tau`, `lambda` or the safety backup. For a given seed, all variants give the same teacher episodes.

### 6.4 The scripted data

Job 26188110: one node with 4 A100 GPUs (40 GB), wall time 8869 s. 20 runs: EpiFlow, `epiflow_paper`, BC and IQL, 5 seeds each.
The job stopped once after 2 min (preemption) and ran again from the start. Mean GPU use 98.4 %, 98.1 %, 66.6 % and 65.0 %.
GPU memory: 1.6 to 3.3 GB mean, 5.0 GB peak, of 40 GB. This job started before the GPU rule of this repository (lesson section 13.1).
Numbers: [`results/scripted_summary.json`](results/scripted_summary.json).

| Method, 5 seeds x 256 episodes | Course success | Crash (any) | Contact | Gates passed (mean of 3) | Nominal track flown |
|---|---|---|---|---|---|
| `epiflow` | 0.0 % [0.0, 0.3] | 100.0 % [99.7, 100.0] | 90.9 % [89.2, 92.3] | 0.23 | 0 of 5 |
| `epiflow+qs_filter` | 0.0 % [0.0, 0.3] | 100.0 % [99.7, 100.0] | 90.9 % [89.2, 92.3] | 0.23 | 0 of 5 |
| `epiflow+teacher` | 23.4 % [21.1, 25.8] | 68.7 % [66.1, 71.2] | 68.6 % [66.0, 71.1] | 1.98 | 5 of 5 |
| `epiflow_paper` | 1.2 % [0.7, 1.9] | 98.2 % [97.3, 98.8] | 94.0 % [92.5, 95.2] | 0.44 | 0 of 5 |
| `epiflow_paper+qs_filter` | 1.2 % [0.7, 1.9] | 98.3 % [97.4, 98.9] | 93.9 % [92.5, 95.1] | 0.44 | 0 of 5 |
| `bc` | 23.2 % [21.0, 25.6] | 69.1 % [66.5, 71.5] | 69.0 % [66.4, 71.5] | 1.99 | 5 of 5 |
| `iql` | 23.8 % [21.6, 26.2] | 68.1 % [65.5, 70.6] | 67.7 % [65.1, 70.2] | 1.98 | 5 of 5 |

1. On this data, BC and IQL finish about 23 % of the held-out tracks. EpiFlow finishes none.
2. The critics look sound here. `V_s < 0` on 94 % of the crash labels and on 12 % of the labels with `l >= 0` (`epiflow`, all seeds).
   `z*` sits at a bound on 17 % to 18 % of the samples.
3. The teacher inside the EpiFlow checkpoints flies like BC (23.4 %). So the loss is in the one-step actor, not in the teacher or the data.
   The shared data shows the same split (point 9 of section 6.3). On Boat, `Q_hat` at `z*` ranks unsafe actions first (lesson section 9.4).
4. The `Q_s` filter changes almost no outcome. It acts only where `Q_s < 0`, and it picks among actor actions only.
5. We did not test other values of `alpha` (the weight of the distillation, 0.1 as on Boat). A new value must come from tracks outside `heldout_v1`.

### 6.5 Checks

| Check | Result |
|---|---|
| Tests | `pytest integrations/drone_mujoco/safe_offline` is part of the 40 fast tests of the lesson (lesson section 13). `test_qs_filter_keeps_safe_actions_and_never_lowers_q_s` checks the filter, `test_teacher_policy_is_the_flow_teacher_of_the_checkpoint` the teacher |
| ONNX export | 55 runs, 250 ONNX files (opset 17, batch 1 and dynamic batch). Largest difference to PyTorch: 4.7e-6 (`policy`), 7.2e-7 (`safety_value`), 8.6e-6 (`epigraph_value`) |
| Hugging Face folder | `stage_hf.py`: 5 EpiFlow seeds of the shared data, 67 files and `MANIFEST.tsv` (size and SHA-256 of each file), 99 MB. Not uploaded |
| Style and leaks | `ruff check --isolated`: 0 findings. `ste_lint.py`: 0 long, 0 passive, 0 filler (this page and the model card). `tools/public_export.py check`: 0 findings |
