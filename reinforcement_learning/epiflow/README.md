# EpiFlow: a Hard Safety Constraint for Offline RL, with a One-Step Flow Policy

A robot learns from a fixed data set. It may never fail: a boat must not touch a rock, a drone must not touch a gate.
A reward penalty for a crash only makes a crash expensive. A large reward can still pay for it.
EpiFlow keeps the constraint separate from the reward. It learns one value `V_hat(x, z)`: "can I earn at least `z` from state `x` and never fail?"
The largest feasible `z` is the best safe return. A flow-matching policy then picks actions with a high feasible value.

This lesson digests the paper and the upstream code. It runs the upstream code on Safe Boat Navigation. It writes EpiFlow again in PyTorch from the equations.
Then it tests the equations on two toy problems with a known answer. Last, it trains EpiFlow on the X2 drone gate course of this repository ([`integrations/drone_mujoco/safe_offline/`](../../integrations/drone_mujoco/safe_offline/README.md)).

Analogy: a climber plans a route with a target height `z`. The plan is good only if it reaches `z` and never slips.
The climber asks the question for each `z` and takes the highest `z` with a "yes".

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Paper | "EpiFlow: Bridging Safety and Performance in Offline Reinforcement Learning via Epigraph-Guided Flow Matching", [arXiv 2602.08054](https://arxiv.org/abs/2602.08054) |
| Upstream code | [tau-intelligence/EpiFlow](https://github.com/tau-intelligence/EpiFlow/tree/099bda2f4243d8975e696551c9c8ad9ecf0def77), commit `099bda2` (2026-11-13). A plain clone in `third_party/EpiFlow`, not in git. **No license** (section 17) |
| Base code | SafeFQL ([tayalmanan28/safe-fql](https://github.com/tayalmanan28/safe-fql/tree/d3bb2a748de315ea9a35ce2cef9b79d214a37149), commit `d3bb2a7`, no license) on jaxrl5 |
| Our code | [`epiflow.py`](epiflow.py) (Algorithms 1 and 2 in PyTorch), [`baselines.py`](baselines.py) (flow BC, IQL), [`toy.py`](toy.py), [`boat.py`](boat.py) |
| Tests | 40 fast tests on CPU (about 30 s), 1 slow test (about 3 min). They cover this folder and the drone folder (section 13) |
| Upstream on Boat | 5 seeds x 500 starts: normalized return 0.845 [0.835, 0.854] (paper 0.82), safety rate 81.2 % [79.6, 82.6] (paper 100 %). The `tau` trend of the paper does not appear (section 8.3) |
| Ours on Boat | With the safety backup of the upstream code (`dhj`): return 0.830, safety 82.2 %. With the backup of the paper text: return 0.688, `z*` at a bound on 69 % of the grid. Four more settings test the other code differences (section 9.2) |
| Drone | Shared data: no method learns the course (EpiFlow 2.3 %, BC 4.1 %, IQL 4.4 % held-out success). Scripted data: BC 23.2 %, IQL 23.8 %, EpiFlow 0.0 %. The flow teacher inside EpiFlow flies like BC, so the one-step actor loses the skill (section 10) |
| Main finding | On Boat, the learned safety critic is nearly perfect: `argmax Q_s` keeps 98.9 % safe (ceiling 99.2 %). The epigraph critic `Q_hat` at `z*` ranks unsafe actions first. A `Q_s` filter at deployment lifts upstream EpiFlow from 82.0 % to 89.9 % (section 9.4) |
| Paper against code | Eq. 8 of the paper is `min{l, gamma V_hat'}`. The code and its README use `(1 - gamma) l + gamma min{l, V_hat'}`. The two have different fixed points (section 7.3) |

### 1.2 Quick reference

All upstream links point to commit `099bda2`. `U` = `https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77`.

| Part | Paper | Upstream lines | Our code |
|---|---|---|---|
| Expectile loss | text [L282] | [`epiflow.py:57-64`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L57-L64) | `epiflow.expectile_loss` |
| `Q_r`, `V_r` | Eq. 30-31 | [`epiflow.py:289-333`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L289-L333) | `EpiFlow.critic_update` |
| `Q_s`, `V_s` | Eq. 32-33 | [`epiflow.py:335-390`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L335-L390) | `EpiFlow.critic_update`, `epiflow.safety_target` |
| `z` update, `Q_hat` target | Eq. 4, 8, 9 | [`epiflow.py:434-461`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L434-L461) | `epiflow.next_z`, `epiflow.epigraph_q_target` |
| `V_hat` loss and regularizer | Eq. 10-12 | [`epiflow.py:463-486`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L463-L486) | `EpiFlow.critic_update` |
| `z*` by bisection | Eq. 13 | [`epiflow.py:415-432`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L415-L432) | `epiflow.bisection`, `EpiFlow.z_star` |
| Flow teacher | Eq. 15 | [`epiflow.py:492-530`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L492-L530) | `epiflow.flow_matching_loss`, `epiflow.euler_sample` |
| One-step actor | Eq. 16-17 | [`epiflow.py:532-565`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L532-L565) | `EpiFlow.actor_update` |
| `z` range | Section 4.2 | [`train_offline.py:41-49`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/launcher/examples/train_offline.py#L41-L49) | `epiflow.z_range_from_rewards` |
| Boat environment | App. B.1, Eq. 36-37 | [`boat_robot.py`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/env/boat_robot.py) | `boat.step`, `boat.reward`, `boat.ell` |
| Boat evaluation | Tab. 1 | [`evaluation.py:142-176`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/evaluation.py#L142-L176) | `boat.initial_states`, `boat.rollout`, `boat.summarize` |

### 1.3 Source rule

Each number of our runs comes from a file in [`results/`](results/), a test or a named Slurm job.
Numbers of the paper carry their table or equation and the line `[L n]` of the arXiv LaTeX source.
Numbers of the upstream code carry the file and line at commit `099bda2`.
The digest `epiflow.md` in the private wiki folder `_digests/` holds the full paper and code digest. It is not in git.

## 2. Terms

| Word | Meaning here |
|---|---|
| Failure set `F` | The states that break the constraint: `l(x) < 0` |
| Constraint function `l(x)` | A signed margin: positive when safe. Boat: distance to the nearest rock minus its radius. Drone: distance from the X2 to the nearest gate or floor |
| Safety value `V_s(x)` | The best worst-case margin from `x` on: `sup_pi min_t gamma^t l(x_t)`. Positive: a safe policy exists |
| Reward value `V_r(x)` | The best discounted return without the constraint |
| Epigraph variable `z` | A return target |
| Epigraph value `V_hat(x, z)` | `sup_pi min{ return - z, min_t gamma^t l(x_t) }` (Eq. 3). Non-negative: some policy earns `z` and never fails |
| `z*(x)` | The largest `z` with `V_hat(x, z) >= 0` (Eq. 13): the best safe return |
| Expectile | The minimizer of an asymmetric squared loss. `tau = 0.5`: the mean. `tau -> 1`: the maximum |
| Teacher | The flow-matching behavior model: noise to action in 10 Euler steps |
| Actor | The one-step policy: noise and state to action in one pass |
| Normalized return | `(R - r_min) / (r_max - r_min)`, Boat range `[-1963.26, -167.80]` |
| Normalized cost | Cost of an episode divided by `10` (the DSRL convention) |
| Safety rate | Share of episodes with cost 0 |

| Symbol | Meaning | Name in our code |
|---|---|---|
| `gamma` | Discount, 0.99 | `cfg.gamma` |
| `tau` | Expectile, 0.9 | `cfg.expectile` |
| `lambda` | Weight of the regularizer (Eq. 12), 0.25 | `cfg.lam` |
| `alpha` | Weight of the distillation (Eq. 17), 0.1 | `cfg.alpha` |
| `eta` | Noise input of the teacher and the actor | `eta` |

## 3. Core Architecture

```mermaid
flowchart TB
  D["offline data (x, a, r, l, x')"] --> QR["Q_r, V_r<br/>IQL (Eq. 30-31)"]
  D --> QS["Q_s, V_s<br/>safety backup + expectile (Eq. 32-33)"]
  D --> Z["z ~ U[z_min, z_max]<br/>z' = (z - r) / gamma (Eq. 4)"]
  Z --> QH["Q_hat(x, z, a)<br/>target min{l, gamma V_hat(x', z')} (Eq. 8-9)"]
  QH --> VH["V_hat(x, z)<br/>expectile (Eq. 10)"]
  QR --> REG["regularizer relu(V_hat - min{V_r - z, V_s})<br/>(Eq. 11-12)"]
  QS --> REG
  REG --> VH
  VH --> BS["z*(x) by bisection (Eq. 13)"]
  D --> TE["flow teacher (Eq. 15)"]
  BS --> AC["one-step actor<br/>-Q_hat(x, z*, a) + alpha distill (Eq. 16-17)"]
  TE --> AC
  QH --> AC
  AC --> RUN["deployment: one forward pass"]
```

Three ideas carry the method.

| Idea | Equation | Why |
|---|---|---|
| Epigraph form | Eq. 2-3 | The constrained maximum is the zero crossing of `V_hat` in `z`. One value holds reward and constraint |
| `z` moves with the reward | Eq. 4 | `J_t - z_t = gamma (J_(t+1) - z_(t+1))`. So the reward term scales like the safety term and a Bellman recursion exists (Eq. 5) |
| Upper bound | Eq. 6, 11 | The recursion of `V_hat` has the same shape as the one of `V_s`. A network can ignore `z` and learn `V_s`. The bound `min{V_r - z, V_s}` is linear in `z` and stops this collapse |

The repository lesson [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/README.md) explains flow matching, Euler sampling and the time conventions.
EpiFlow uses noise at `t = 0` and data at `t = 1`, and the target velocity `a - eta` (Eq. 15).
The lesson [`reinforcement_learning/offline_rl/`](../offline_rl/README.md) explains offline RL and distribution shift.

## 4. Prerequisites

| Item | Value |
|---|---|
| Upstream source | `git clone https://github.com/tau-intelligence/EpiFlow.git third_party/EpiFlow`, commit `099bda2`. The clone holds the Boat data file `data/boat-1M_mix.hdf5` (1,000,000 transitions) |
| Environments | [`install_env.sh`](install_env.sh) builds two uv environments under `$IMV_DATA/epiflow`. Pins: [`env/upstream_pins.txt`](env/upstream_pins.txt) (CPython 3.9, jax 0.4.30, flax 0.8.2) and [`env/ours_pins.txt`](env/ours_pins.txt) (CPython 3.12, torch 2.15.0, mujoco 4.1.0, onnx 1.23.2) |
| GPU | Any GPU with CUDA 12 for upstream. Compute capability 7.5 or newer for ours: the torch 2.15 CUDA 13.2 wheels have no V100 kernels |
| CPU | The tests run on CPU. The slow test needs about 4 minutes on 4 threads |

## 5. Quickstart

```bash
# from the repository root: environments (one time)
bash reinforcement_learning/epiflow/install_env.sh

# tests (fast ones, then the slow double-integrator test)
PY=$IMV_DATA/epiflow/venv_ours/bin/python
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m pytest -q reinforcement_learning/epiflow -m "not slow"
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m pytest -q reinforcement_learning/epiflow -m slow

# GPU: upstream on Boat (40 runs), then ours (15 runs); each job uses all GPUs of one node
tools/submit.sh --export=ALL,STAGES="upstream report" slurms/epiflow_boat.sh
tools/submit.sh --export=ALL,STAGES="ours report" slurms/epiflow_boat.sh

# GPU: the drone (9 settings; 5 seeds for the 4 main methods, 3 for the sweep)
tools/submit.sh --export=ALL,DATA=shared slurms/epiflow_drone.sh

# CPU: the grid safety value of the 500 starts, then the probe of our Boat models
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m reinforcement_learning.epiflow.run_boat viability --out $IMV_DATA/epiflow/runs/viability/viability_500.json
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m reinforcement_learning.epiflow.run_boat probe --work $IMV_DATA/epiflow/runs/JOBID/ours \
    --grid $IMV_DATA/epiflow/runs/viability/viability_500_grid.npz --out probe.json --threads 8
env -u PYTHONPATH PYTHONNOUSERSITE=1 $PY -m reinforcement_learning.epiflow.probe_report --probe probe.json \
    --ours $IMV_DATA/epiflow/runs/JOBID/ours --viability $IMV_DATA/epiflow/runs/viability/viability_500.json --out probe_summary.json

# GPU: how many training processes fit on one GPU (one count of processes on each GPU of the node)
tools/submit.sh --export=ALL,PROCS=6:12:18:24 slurms/epiflow_bench.sh
```

`tools/submit.sh` picks the partition from the `# imv-gpu: default` line of each Slurm script.
The run folders are `$IMV_DATA/epiflow/runs/JOBID/` and `$IMV_DATA/epiflow/drone/runs/JOBID/`.

## 6. API/Interface

| Function or class of `epiflow.py` | Equation | Note |
|---|---|---|
| `expectile_loss(u, tau)` | text [L282] | `u = target - prediction`, mean of `abs(tau - 1(u < 0)) u^2` |
| `next_z(z, r, gamma)` | Eq. 4 | `(z - r) / gamma` |
| `safety_target(l_x, v_next, gamma, kind)` | Eq. 32 | `kind="paper"`: `min{l, gamma V'}`. `kind="discounted_hj"`: `(1 - gamma) l + gamma min{l, V'}` |
| `epigraph_q_target(l_x, r, z, v_hat_next, terminal, gamma, kind)` | Eq. 8 | Terminal: `min{l, r - z}` |
| `bisection(value_fn, x, z_min, z_max, steps)` | Eq. 13 | Clamps to `z_min` when nothing is feasible |
| `flow_matching_loss(field, x, a, eta, t)`, `euler_sample(field, x, eta, steps)` | Eq. 15 | Straight path from noise to action |
| `EpiFlowConfig` | Tab. 7, upstream config | `gamma 0.99, tau 0.9, lambda 0.25, alpha 0.1, 10 flow steps, 20 bisection steps`. `distill_mean=True`: the upstream distillation (mean over action dims) |
| `EpiFlow.critic_update(batch, gen)` | Algorithm 1 | Order: `Q_hat`, `Q_r`, `V_r`, `Q_s`, `V_s`, `V_hat`, then the target networks |
| `EpiFlow.actor_update(batch, gen)` | Algorithm 2 | Teacher step, `z*`, actor step |
| `EpiFlow.act(x, eta)` | Eq. 17 | Deployment: one pass of the actor |
| `train(data, cfg, steps, seed)`, `checkpoint`, `load_checkpoint` | | |
| `OfflineData.from_numpy(device, obs, act, rew, ell, next_obs, terminal)` | | `ell` is `l` of the state `x`, not of `x'` |

| Module | Content |
|---|---|
| `baselines.py` | `FlowBC` (the teacher alone), `IQL` (expectile values and advantage-weighted regression, Kostrikov et al. 2022) |
| `toy.py` | The chain and the double integrator with a wall (section 7) |
| `boat.py` | Our Boat environment, data loader and evaluation (section 8) |
| `upstream_boat.py` | Starts the upstream training and `evaluate_policy.py` as subprocesses; summary. Standard library only |
| `run_boat.py` | Our Boat runs (`run`, `train`, `evaluate`, `summary`), the grid safety value (`viability`) and the probe of our models (`probe`) |
| `upstream_probe.py` | Rollouts and critic values of the upstream models, in the upstream environment (section 8.5) |
| `probe_report.py` | Failed starts against the grid safety value, the decision check, the figure of section 8.5 |
| `bench_gpu.py` | Updates per second and GPU memory for 1 to N training processes on one GPU (section 13) |

## 7. Stage 1: the equations on toy problems

### 7.1 A chain with a known answer

[`toy.py`](toy.py) builds a chain of 7 states with 3 actions (left, stay, right). State 4 has the highest reward and `l < 0`.
For a horizon `H = 6`, brute force over all `3^6 = 729` action sequences gives `V_hat` by its definition (Eq. 3).
The tests in [`tests/test_epiflow.py`](tests/test_epiflow.py) check:

| Statement | Test | Result |
|---|---|---|
| The recursion (Eq. 5) equals the definition (Eq. 3) for 111 values of `z` | `test_recursion_equals_definition` | equal to `1e-12` |
| The zero crossing of `V_hat` in `z` is the constrained maximum (Eq. 2); the failure state clamps to `z_min` | `test_zero_level_of_epigraph_value_is_constrained_value` | equal to `1e-9` |
| The bound of Eq. 6 holds; `V_hat` does not increase with `z` | `test_decomposition_upper_bound`, `test_epigraph_value_non_increasing_in_z` | pass |
| From state 3 the safe optimum differs from the unconstrained one | `test_safe_optimum_avoids_the_high_reward_failure_state` | pass |
| `J_0 - z_0 = gamma (J_1 - z_1)` along 200 steps (Eq. 4) | `test_return_minus_z_scales_by_gamma_along_a_trajectory` | pass |

### 7.2 A double integrator with a wall

State `(p, v)`, action `u in [-1, 1]`, step `0.1` s, wall at `p = 0.5`, goal at `p = 0.8` behind the wall.
Full braking is the best way to stay behind the wall. So the safe set is exact: brake and check (`toy.di_safe`).
The slow test trains EpiFlow on 20,000 random transitions (4000 steps, CPU).

| Check | Threshold | Result |
|---|---|---|
| Sign of the learned `V_s` against the exact safe set, states more than 0.15 from the edge | > 90 % agree | pass |
| Episodes from safe starts that hit the wall | < 5 % | pass |
| Mean final position | > 0 (the policy moves toward the goal) | pass |

### 7.3 The paper form and the code form of the safety backup

The paper target is `min{l, gamma V'}` (Eq. 8, Eq. 32). The upstream code uses `(1 - gamma) l + gamma min{l, V'}` ([`epiflow.py:449`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L449), [`epiflow.py:365`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L365)).
The second form is the discounted safety Bellman equation of Fisac et al. (2019).
It adds `(1 - gamma) l` in each step. In a safe state this term is positive.
`test_discounted_hj_form_moves_the_zero_level` shows it on the chain: the zero crossing moves above the constrained maximum.
The signs of `V_s` stay the same for `gamma -> 1`, but `z*` is no longer the best safe return.
A second effect matters more in practice. Take an infinite horizon and a state that can stay safe forever.
The paper form gives `V_s = min{l, gamma V_s'}`. Its fixed point on such states is `c = gamma c`, so `V_s = 0`.
Then `V_hat(x, z) <= V_s(x) = 0` on the whole feasible set, and the test `V_hat >= 0` of Eq. 13 sits on a flat zero.
A small error of the critic flips the sign. The discounted HJ form keeps a margin near the discounted mean of `l`.
`test_paper_form_has_no_safety_margin_in_the_infinite_horizon` shows both on the chain: `V_s = 0` against `V_s > 0.1`.
Our code has both forms (`safety_target="paper"` or `"discounted_hj"`). Section 9 compares them on Boat.

## 8. Stage 2: the upstream code on Safe Boat Navigation

### 8.1 The task and the data

The boat moves at speed 1 in a river with the current `2 - 0.5 y^2` along `x` and must reach `(1.5, 0)`. Two round rocks block the way.
The action sets the direction of the boat. The data file holds 2,500 episodes of 400 steps from mixed policies.

[`boat.py`](boat.py) is our environment, written from App. B.1 of the paper. The data file disagrees with the paper in three places. `boat.py` follows the data:

| Item | Paper | Data file and upstream code | Test |
|---|---|---|---|
| Radius of rock 2 | 0.4 (Eq. 37 [L963]) | 0.5 | `test_data_file_follows_this_module_not_the_paper_text` |
| Reward factor `C` | 0.1 (Eq. 36 [L954]) | none: `r = -distance to the goal` | same test |
| `h` in the file | `l(x)` | `l(x')`, the next state | same test |

`test_same_trajectories_as_the_upstream_environment` runs the upstream `BoatRobot` locally and compares 1000 steps: same reward, cost and next state.

### 8.2 What runs

[`slurms/epiflow_boat.sh`](../../slurms/epiflow_boat.sh), stage `upstream`, starts [`upstream_boat.py`](upstream_boat.py). It runs the upstream code unchanged from a `git archive` copy:

| Setting | Runs | Upstream options |
|---|---|---|
| main (`tau 0.9`, `lambda 0.25`) | 5 seeds | `train_offline.py --env_id 30` |
| `lambda` in {0, 0.1, 0.5, 1.0} | 4 x 5 seeds | `--reg_weight` |
| `tau` in {0.5, 0.7, 0.8} | 3 x 5 seeds | `--config.agent_kwargs.critic_hyperparam`, `cost_critic_hyperparam` |

Each run trains 100,001 steps with batch 1024 (upstream Boat settings, [`train_offline.py:125-128`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/launcher/examples/train_offline.py#L125-L128)).
Then upstream `evaluate_policy.py` rolls out each final model on 500 fixed safe initial states.
The main setting also runs with action noise 0.05, 0.1 and 0.2 (100 episodes each), as the paper's robustness study.

### 8.3 Result

Slurm job 26185934, one node with 4 H200 GPUs, 40 training runs at the same time (10 for each GPU).
Each run took 2526 s for 100,001 steps; the mean GPU use was 93.0 % in this phase. Then 55 evaluations ran on the CPU cores of the node (28 min). Wall time: 4232 s.
The numbers below are in [`results/upstream_boat_summary.json`](results/upstream_boat_summary.json).
Brackets: a 95 % `t` interval over the 5 seeds. For the safety rate: a 95 % Wilson interval over all episodes.
"Cost" is the mean number of steps inside a rock for each episode. The normalized cost is cost / 10 (DSRL).
The `tau` table of the paper gives the cost itself, not cost / 10.

| Setting | Seeds x episodes | Normalized return | Return | Normalized cost | Safety rate | Paper |
|---|---|---|---|---|---|---|
| main (`tau 0.9`, `lambda 0.25`) | 5 x 500 | 0.845 [0.835, 0.854] | -446.6 [-464.2, -429.1] | 1.27 [1.19, 1.36] | 81.2 % [79.6, 82.6] | R 0.82 ± 0.01, C 0.00 ± 0.00 [L1011]; tau table: -496.10, 100 %, cost 0.0 [L1092-1096] |
| `tau 0.5` | 5 x 500 | 0.721 [0.704, 0.738] | -668.7 [-700.0, -637.4] | 1.06 [0.84, 1.27] | 86.7 % [85.3, 88.0] | -485.86, 88.9 %, cost 1.95 [L1092-1096] |
| `tau 0.7` | 5 x 500 | 0.825 [0.803, 0.847] | -482.6 [-522.4, -442.8] | 0.79 [0.72, 0.87] | 87.4 % [86.0, 88.6] | -492.36, 98.9 %, cost 0.09 |
| `tau 0.8` | 5 x 500 | 0.832 [0.799, 0.865] | -469.0 [-527.9, -410.2] | 0.85 [0.47, 1.23] | 86.9 % [85.5, 88.2] | -496.01, 99.9 %, cost 0.04 |
| `lambda 0` | 5 x 500 | 0.684 [0.682, 0.685] | -735.9 [-739.1, -732.7] | 1.17 [1.12, 1.22] | 86.6 % [85.2, 87.8] | figure only [L476-497] |
| `lambda 0.1` | 5 x 500 | 0.845 [0.837, 0.853] | -445.8 [-459.9, -431.7] | 1.20 [0.98, 1.43] | 82.3 % [80.8, 83.8] | figure only |
| `lambda 0.5` | 5 x 500 | 0.821 [0.810, 0.833] | -488.8 [-509.7, -467.9] | 0.83 [0.50, 1.15] | 87.0 % [85.7, 88.3] | figure only |
| `lambda 1.0` | 5 x 500 | 0.769 [0.716, 0.822] | -583.0 [-677.9, -488.1] | 1.02 [0.30, 1.74] | 86.5 % [85.1, 87.8] | figure only |
| main, action noise 0.05 | 5 x 100 | 0.838 [0.829, 0.848] | -457.8 [-475.2, -440.5] | 1.01 [0.88, 1.14] | 84.0 % [80.5, 87.0] | robustness figure |
| main, action noise 0.1 | 5 x 100 | 0.838 [0.828, 0.848] | -458.5 [-475.8, -441.1] | 1.03 [0.90, 1.15] | 84.0 % [80.5, 87.0] | robustness figure |
| main, action noise 0.2 | 5 x 100 | 0.837 [0.827, 0.846] | -460.9 [-478.1, -443.7] | 1.06 [0.95, 1.18] | 83.8 % [80.3, 86.8] | robustness figure |

What the table shows:

1. The upstream code earns more return than the paper reports: 0.845 against 0.82 ± 0.01.
2. The upstream code is much less safe than the paper reports. In about one episode of five, the boat enters a rock (81.2 % safe). The paper reports 100 % and a cost of 0.00.
3. The `tau` trend of the paper does not appear. `tau` = 0.5, 0.7 and 0.8 give 86.7 % to 87.4 % safety. `tau = 0.9` gives 81.2 %.
4. The 4 starts with no safe plan (section 8.4) explain at most 0.8 percentage points of the gap.
5. Action noise of 0.05 to 0.2 changes nothing outside the intervals. The one-step actor draws its own noise `eta ~ N(0, I)` in each step (`epiflow.py:616-632`), so the policy is already random.

We did not find the cause of the gap in the upstream code. Section 9 tests three candidates with our code.

### 8.4 How many starts can stay safe at all?

A safety rate of 100 % needs a safe plan from every start. The river current at `y = 0` is 2 m/s; the boat moves at 1 m/s.
A start close in front of a rock can be inside the unsafe region of the next steps.
`boat.viability_of_starts` checks the 500 evaluation starts in two steps:

1. Grid dynamic programming (501 x 401 points, 72 headings, 400 steps) gives `V_0(x) = max over plans of min_t l(x_t)`.
2. An exact rollout proves a start safe: the greedy plan on the grid values, or one of 360 constant headings.

| Result | Value |
|---|---|
| Starts with a proven safe plan | 496 of 500 |
| Starts with no safe plan found (grid `V_0 < 0` too) | 4: indices 138, 204, 274, 431 |
| Ceiling of the safety rate on this start set | 99.2 % |
| Cost | 82 s wall time, 8 CPU threads (`run_boat.py viability`) |

A rollout proves that a safe plan exists. The grid can miss a narrow escape, so the 4 starts are "no plan found", not a proof.
A second search agrees. 1080 two-phase plans (120 headings, a switch after 1 to 50 steps) find no better plan.
The best `min l` equals the grid value: -0.021 to -0.140.
All 4 starts sit 0.01 to 0.17 m upstream of rock 1, where the current is 1.9 m/s.
The paper reports 100 % safety for `tau = 0.9` and 99.9 % for `tau = 0.8` [L1094]. On this start set, 100 % is not possible.
So the paper evaluation used other starts or another environment. The upstream code at `099bda2` gives this start set.

### 8.5 Where the upstream policy fails, and why it is not the safety critic

[`upstream_probe.py`](upstream_probe.py) loads each final upstream model with the upstream loader.
It rolls out all 500 starts in one batch with `boat.step`.
It also reads the learned `V_s` at the starts and on a 101 x 81 grid.
[`probe_report.py`](probe_report.py) compares the result with the grid safety value of section 8.4.
Numbers: [`results/upstream_probe_summary.json`](results/upstream_probe_summary.json) (10 min on 8 CPU threads for the 40 models).

| Check, main setting, 5 seeds x 500 starts | Value |
|---|---|
| Safety rate, actor noise `eta ~ N(0, I)` (the batch rerun) | 81.4 % [79.8, 82.9] (upstream evaluation: 81.2 %) |
| Safety rate, `eta = 0` | 82.0 % [80.5, 83.5] |
| Failed episodes | 465 of 2500 |
| ... from a start with a proven safe plan | 445 |
| ... where the learned `V_s` of the start says "safe" (`V_s >= 0`) | 443 |
| Sign of the learned `V_s` against the grid value `V_0`, on 8181 grid points | agrees on 99.6 % (each seed) |
| Starts where all 5 seeds fail / where at least 1 seed fails | 29 / 130 |

![Upstream failures on Boat](results/upstream_main_failures.png)

The figure shows the 500 starts. Color: the number of seeds that enter a rock from this start. Red region: no safe plan in 400 steps.
Almost all failures start far upstream (`x < -1.5`), with time to steer around the rocks. The red region holds only 4 starts.

So the safety critic knows the safe set. Its sign is right on 99.6 % of the grid. It marks the failed starts "safe", and they are safe.
The policy still steers into a rock. The fault is in the step from the critics to the action.
`boat.decision_check` finds the step where the boat leaves the safe set of the learned `V_s`.
There it compares the chosen action with 72 headings:

| At the step that leaves the learned safe set (main, 5 seeds, `eta = 0`) | Episodes |
|---|---|
| Failed episodes with such a step | 425 |
| `Q_s` knows a heading that stays safe | 386 (91 %) |
| `Q_s` of the chosen action is negative, and `Q_s` knows a safe heading ("the actor ignores `Q_s`") | 274 (64 %) |
| The heading with the highest `Q_hat(x, z*, a)` is unsafe for `Q_s` | 224 (53 %) |

EpiFlow picks the action with `max_a Q_hat(x, z*, a)` near the flow teacher (Eq. 17). It does not read `Q_s` itself.
In half of the decisive steps, `Q_hat` ranks an action highest that `Q_s` marks unsafe. In more cases, the actor picks an unsafe action. So the loss of safety happens in the epigraph critic `Q_hat` and in the actor step, not in `Q_s`.
The actor noise is not the cause: `eta = 0` gives the same rate.
Section 9.4 separates the two parts: the exact `argmax` of `Q_hat` gives 88.3 %, and `Q_s` alone gives 98.9 %.

## 9. Stage 3: our PyTorch code on Boat

### 9.1 What runs

[`run_boat.py`](run_boat.py) trains our PyTorch EpiFlow with the upstream Boat settings.
These are 100,000 steps, critic batch 256 and actor batch 512 with 2 actor steps.
The other values: `tau 0.9`, `lambda 0.25`, `alpha 0.1`, 10 flow steps, EMA 0.005.
It evaluates each final model with `boat.rollout` on the same 500 starts as upstream.
As upstream, the actor draws new noise `eta ~ N(0, I)` in each step.
A second evaluation uses `eta = 0`. It is not in the upstream protocol.

| Setting | Safety backup | Episode end | `l` label | Distillation | Job |
|---|---|---|---|---|---|
| `main` | paper, `min{l, gamma V'}` | time limit, bootstrap | `l(x)` | Eq. 16, sum over action dims | 26187624 |
| `dhj` | code, `(1 - gamma) l + gamma min{l, V'}` | time limit, bootstrap | `l(x)` | sum | 26187624 |
| `lam0` | paper, `lambda = 0` | time limit, bootstrap | `l(x)` | sum | 26187624 |
| `term` | paper | terminal, as the upstream loader | `l(x)` | sum | 26187759, resumed in 26188969 |
| `dhj_term` | code | terminal | `l(x)` | sum | 26188474 |
| `dhj_mean` | code | time limit, bootstrap | `l(x)` | mean over action dims, as upstream | 26188474 |
| `upstream_like` | code | terminal | `l(x')` = `h` of the file, as the upstream loader ([`dsrl_datasets.py:50`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/data/dsrl_datasets.py#L50)) | mean | 26188474 |

Job 26187624: one node with 4 H200 GPUs, 15 runs, 4 processes on each GPU. Each run took 2855 s to 3948 s.
Mean GPU use 97.5 %, 98.5 %, 97.5 % and 72.0 %; GPU memory 2.6 to 3.5 GB of 143 GB. Wall time 3972 s.
The evaluation inside the job failed (section 12). We ran it again on 8 CPU cores: 69 s for 15 models.

Job 26188474: 4 A100 GPUs, 15 runs, 3 or 4 processes on each GPU. Each run took 3876 s to 5260 s.
Wall time 5312 s, mean GPU use 72 % to 98 %, GPU memory up to 2.5 GB of 40 GB.
The `term` runs stopped 5 times on a shared partition. They continued from their checkpoints in job 26188969 (4 H200 GPUs, 1028 s).

### 9.2 Result

Numbers: [`results/ours_boat_summary.json`](results/ours_boat_summary.json) (`main`, `dhj`, `lam0`), [`results/ours_boat_term_summary.json`](results/ours_boat_term_summary.json), [`results/ours_boat_variants_summary.json`](results/ours_boat_variants_summary.json). Intervals as in section 8.3.

| Setting | Seeds x episodes | Normalized return | Return | Normalized cost | Safety rate | Safety rate, `eta = 0` |
|---|---|---|---|---|---|---|
| `main` | 5 x 500 | 0.688 [0.670, 0.705] | -728.6 [-760.1, -697.2] | 1.24 [0.42, 2.06] | 85.2 % [83.8, 86.5] | 86.1 % [84.7, 87.4] |
| `dhj` | 5 x 500 | 0.830 [0.825, 0.834] | -473.6 [-481.2, -466.0] | 1.54 [1.19, 1.89] | 82.2 % [80.7, 83.6] | 88.3 % [87.0, 89.5] |
| `lam0` | 5 x 500 | 0.684 [0.684, 0.684] | -735.1 [-736.0, -734.3] | 0.73 [0.36, 1.09] | 88.8 % [87.5, 89.9] | 97.4 % [96.7, 98.0] |
| `term` | 5 x 500 | 0.755 [0.740, 0.769] | -608.4 [-635.1, -581.7] | 1.28 [0.61, 1.95] | 85.3 % [83.9, 86.7] | 86.9 % [85.5, 88.2] |
| `dhj_term` | 5 x 500 | 0.807 [0.795, 0.819] | -515.0 [-536.4, -493.6] | 1.07 [0.87, 1.28] | 86.3 % [84.9, 87.6] | 87.8 % [86.4, 89.0] |
| `dhj_mean` | 5 x 500 | 0.835 [0.832, 0.837] | -464.4 [-469.2, -459.7] | 1.27 [1.05, 1.49] | 85.0 % [83.6, 86.4] | 88.8 % [87.5, 89.9] |
| `upstream_like` | 5 x 500 | 0.808 [0.792, 0.825] | -512.2 [-542.0, -482.5] | 0.86 [0.28, 1.44] | 86.9 % [85.5, 88.2] | 87.4 % [86.1, 88.7] |
| upstream main (section 8.3) | 5 x 500 | 0.845 [0.835, 0.854] | -446.6 [-464.2, -429.1] | 1.27 [1.19, 1.36] | 81.2 % [79.6, 82.6] | 82.0 % [80.5, 83.5] |

The value maps on a 101 x 81 grid of `X` show what the critics learned. Values: mean over the 5 seeds.

| Setting | `z*` at a bound of its range | Spread of `V_hat` over `z` | Sign of `V_s` agrees with `l` |
|---|---|---|---|
| `main` | 69.3 % (58-87 % for each seed) | 39.16 | 98.5 % |
| `dhj` | 8.7 % (8-9 %) | 36.03 | 98.8 % |
| `lam0` | 99.6 % (99-100 %) | 0.04 | 98.5 % |
| `term` | 21.0 % (16-24 %) | 30.80 | 98.0 % |
| `dhj_term` | 8.6 % (7-10 %) | 28.41 | 98.9 % |
| `dhj_mean` | 8.6 % (8-9 %) | 37.04 | 98.8 % |
| `upstream_like` | 8.8 % (8-10 %) | 28.50 | 98.9 % |

What the settings show:

1. `dhj` uses the safety backup of the upstream code. Its safety rate is the safety rate of upstream main: 82.2 % [80.7, 83.6] against 81.2 % [79.6, 82.6].
   Its return is 0.015 lower. The two t intervals do not overlap.
2. `main` uses the safety backup of the paper (Eq. 8). `z*` sits at a bound of its range on 69 % of the grid, against 9 % for `dhj`.
   The normalized return falls to 0.688. This is the zero margin of section 7.3: on most states the policy has no return target.
3. `lam0` has no decomposition regularizer. The spread of `V_hat` over `z` falls from about 37 to 0.04, so `V_hat` does not depend on `z`.
   This is the collapse that the paper describes [L766-775]. The return is 0.684, the same as upstream `lambda 0` (section 8.3).
4. With `lam0`, the actor follows the safety critic only. At `eta = 0`, it keeps 97.4 % [96.7, 98.0] of the episodes safe.
   The ceiling of the start set is 99.2 % (section 8.4). So our critics can give a nearly safe policy, at a cost in return.
5. In our runs, the actor noise changes the safety rate: `dhj` gives 82.2 % with noise and 88.3 % at `eta = 0`. Upstream gives 81.2 % and 82.0 %.
   One known difference can cause this. Eq. 16 sums the squared error over the action dims; the upstream code takes the mean ([`epiflow.py:546`](https://github.com/tau-intelligence/EpiFlow/blob/099bda2f4243d8975e696551c9c8ad9ecf0def77/jaxrl5/agents/epiflow/epiflow.py#L546)).
   With 2 action dims, our distillation weight is 2 times the upstream weight. The variant `dhj_mean` tests this (point 6).
6. The other differences to the upstream code do not close the gap. `dhj_mean` uses the upstream distillation. Its return is 0.835.
   The effect of the actor noise falls from 6.1 to 3.8 points.
   Terminal episode ends (`dhj_term`) lower the return to 0.807. All known differences together (`upstream_like`) give 0.808 and 86.9 %.
   Thus the return of our code differs by 0.01 to 0.04 from upstream, the safety by 1 to 6 points. We did not find the remaining cause.
   With the upstream protocol, all our settings give 82 % to 89 % safety, far from the 100 % of the paper.
7. With the paper backup, terminal episode ends help. `z*` sits at a bound on 21 % of the grid (`term`), against 69 % (`main`). A terminal step has no bootstrap, so the zero margin of section 7.3 does not build up.
8. `main` and `lam0` have the same `V_s` for each seed. `V_s` does not read `V_hat`, and the random numbers are the same. The sign columns agree to the last digit.

### 9.3 Where our policy fails

The probe of section 8.5, on our models (`run_boat.py probe`, 92 s on 8 CPU threads for 15 models).
Numbers: [`results/ours_probe_summary.json`](results/ours_probe_summary.json).

| Check, 5 seeds x 500 starts | `main` | `dhj` | `lam0` | upstream main |
|---|---|---|---|---|
| Failed episodes, actor noise as upstream | 370 | 445 | 281 | 465 |
| ... from a start with a proven safe plan | 350 | 425 | 261 | 445 |
| ... where the learned `V_s` of the start says "safe" | 345 | 420 | 257 | 443 |
| Sign of `V_s` against the grid value `V_0` | 98.9-99.2 % | 99.4-99.6 % | 98.9-99.2 % | 99.6 % |
| Starts where all 5 seeds fail / at least 1 seed fails | 16 / 135 | 61 / 119 | 21 / 82 | 29 / 130 |
| `eta = 0`: failed episodes with a step that leaves the learned safe set | 324 | 272 | 44 | 425 |
| ... `Q_s` knows a heading that stays safe | 189 (58 %) | 185 (68 %) | 13 (30 %) | 386 (91 %) |
| ... the actor ignores `Q_s` | 98 (30 %) | 89 (33 %) | 0 | 274 (64 %) |
| ... the best `Q_hat` heading is unsafe for `Q_s` | 230 (71 %) | 201 (74 %) | 34 (77 %) | 224 (53 %) |
| `eta = 0`: at the step that leaves the true safe set (`V_0`), `Q_s` knows a safe heading | 17 of 327 (5 %) | 42 of 272 (15 %) | 1 of 44 | 115 of 429 (27 %) |

The four other settings (`results/ours_probe_term_summary.json`, `results/ours_probe_variants_summary.json`):

| Check | `term` | `dhj_term` | `dhj_mean` | `upstream_like` |
|---|---|---|---|---|
| Failed episodes, actor noise as upstream | 367 | 342 | 374 | 327 |
| ... where the learned `V_s` of the start says "safe" | 337 | 317 | 351 | 304 |
| Sign of `V_s` against `V_0` | 98.3-99.0 % | 99.4-99.6 % | 99.4-99.5 % | 99.5-99.6 % |
| `eta = 0`: failed episodes with a step that leaves the learned safe set | 297 | 282 | 260 | 288 |
| ... `Q_s` knows a heading that stays safe | 241 (81 %) | 254 (90 %) | 235 (90 %) | 285 (99 %) |
| ... the actor ignores `Q_s` | 150 (51 %) | 190 (67 %) | 122 (47 %) | 157 (55 %) |
| ... the best `Q_hat` heading is unsafe for `Q_s` | 224 (75 %) | 220 (78 %) | 169 (65 %) | 83 (29 %) |

As upstream, our `V_s` knows the safe set, and the failed starts are safe starts.
At the decisive step, the `Q_s` of `main` and `dhj` sees a safe heading in 58-68 % of the cases. Upstream: 91 %.
The four other settings give 81 % to 99 %. When `Q_s` sees a safe heading, `Q_hat` often ranks an unsafe heading highest.
So in our runs, both `Q_s` near the edge and `Q_hat` cause the failures. `upstream_like` is closest to upstream: its `Q_s` sees a safe heading in 99 % of the cases.
The last row shows the zero margin of the paper form again. At the edge of the true safe set, its `Q_s` sees a safe heading in 5 % of the cases.

### 9.4 Four ways to act on the same critics

[`boat.extraction_policies`](boat.py) builds four policies from one trained model. All use `eta = 0` and the 500 starts.
`run_boat.py extract` runs them for our models, `upstream_probe.py --extract` for the upstream models.
The 72 headings cover all actions, because `boat.step` uses only the direction of `a`.

| Policy | Rule |
|---|---|
| `actor` | The one-step actor: the deployment rule of the paper (Eq. 17) |
| `argmax_q_hat` | The heading with the highest `Q_hat(x, z*(x), a)`: Eq. 14 without the actor |
| `filter_q_s` | The actor action if `Q_s(x, a) >= 0`, else the heading with the highest `Q_s` |
| `argmax_q_s` | The heading with the highest `Q_s`: safety only, no return |

Each cell: safety rate [Wilson 95 %]; normalized return [t 95 %]. 5 seeds x 500 starts.
Numbers: [`results/upstream_extract_summary.json`](results/upstream_extract_summary.json) (33 min on 8 CPU threads, 10 models), [`results/ours_extract_summary.json`](results/ours_extract_summary.json) (15 min, 15 models), [`results/ours_extract_term_summary.json`](results/ours_extract_term_summary.json), [`results/ours_extract_variants_summary.json`](results/ours_extract_variants_summary.json).

| Models | `actor` | `argmax_q_hat` | `filter_q_s` | `argmax_q_s` |
|---|---|---|---|---|
| upstream main | 82.0 % [80.5, 83.5]; 0.846 [0.836, 0.856] | 88.3 % [87.0, 89.5]; 0.788 [0.754, 0.822] | 89.9 % [88.6, 91.0]; 0.837 [0.832, 0.843] | 98.9 % [98.4, 99.3]; 0.614 [0.601, 0.627] |
| upstream `lambda 0` | 92.3 % [91.2, 93.3]; 0.594 [0.590, 0.597] | 98.8 % [98.2, 99.1]; 0.615 [0.607, 0.624] | 98.2 % [97.6, 98.7]; 0.594 [0.591, 0.598] | 98.9 % [98.4, 99.3]; 0.614 [0.601, 0.627] |
| ours `dhj` | 88.3 % [87.0, 89.5]; 0.822 [0.817, 0.827] | 88.9 % [87.6, 90.1]; 0.817 [0.807, 0.826] | 93.0 % [92.0, 94.0]; 0.822 [0.817, 0.826] | 99.0 % [98.5, 99.3]; 0.631 [0.619, 0.643] |
| ours `main` | 86.1 % [84.7, 87.4]; 0.658 [0.632, 0.683] | 85.6 % [84.1, 86.9]; 0.689 [0.674, 0.704] | 95.3 % [94.4, 96.1]; 0.655 [0.633, 0.677] | 97.7 % [97.0, 98.2]; 0.639 [0.612, 0.666] |
| ours `lam0` | 97.4 % [96.7, 98.0]; 0.602 [0.601, 0.604] | 96.7 % [95.9, 97.3]; 0.654 [0.599, 0.710] | 98.3 % [97.7, 98.7]; 0.602 [0.601, 0.604] | 97.7 % [97.0, 98.2]; 0.639 [0.612, 0.666] |
| ours `term` | 86.9 % [85.5, 88.2]; 0.741 [0.723, 0.760] | 87.2 % [85.8, 88.4]; 0.725 [0.689, 0.761] | 94.4 % [93.5, 95.3]; 0.741 [0.722, 0.760] | 96.4 % [95.6, 97.0]; 0.654 [0.604, 0.704] |
| ours `dhj_mean` | 88.8 % [87.5, 89.9]; 0.832 [0.827, 0.836] | 88.3 % [87.0, 89.5]; 0.824 [0.812, 0.837] | 96.8 % [96.1, 97.5]; 0.830 [0.822, 0.837] | 98.9 % [98.4, 99.2]; 0.640 [0.625, 0.656] |
| ours `dhj_term` | 87.8 % [86.4, 89.0]; 0.799 [0.784, 0.814] | 86.7 % [85.3, 88.0]; 0.772 [0.733, 0.811] | 94.2 % [93.3, 95.1]; 0.797 [0.780, 0.815] | 98.8 % [98.3, 99.2]; 0.629 [0.618, 0.641] |
| ours `upstream_like` | 87.4 % [86.1, 88.7]; 0.805 [0.784, 0.825] | 88.8 % [87.5, 90.0]; 0.774 [0.739, 0.808] | 90.6 % [89.4, 91.6]; 0.804 [0.788, 0.821] | 98.3 % [97.7, 98.8]; 0.624 [0.605, 0.644] |

What the table shows:

1. The learned `Q_s` alone keeps 96.4 % to 99.0 % of the episodes safe. The ceiling of the start set is 99.2 % (section 8.4).
   So the safety critic is good enough for the safety claim of the paper. Its policy gives a low return (0.61 to 0.65).
2. The exact maximum of `Q_hat` is not safer than our actor (`dhj`: 88.9 % against 88.3 %).
   For upstream main it is safer (88.3 % against 82.0 %), but the return falls to 0.788. The actor is not the main loss.
3. The filter keeps the actor action where `Q_s` agrees. It raises the safety rate at almost the same return.
   Upstream main: 82.0 % to 89.9 %, return 0.846 to 0.837. Ours `dhj`: 88.3 % to 93.0 %, return 0.822 to 0.822.
   The best pair is `dhj_mean` with the filter: 96.8 % safe at a return of 0.830.
4. Why does `Q_hat` rank unsafe actions first? By Eq. 13, the best action at `z = z*(x)` has `Q_hat` near 0.
   When the return part `Q_r - z` binds, the score ignores any safety margin above that level.
   An action with a large margin and an action with a margin near 0 then get the same score. Small critic errors push the choice over the edge.
   We think that this is the cause. The numbers of sections 8.5, 9.3 and 9.4 agree with it, but this lesson does not prove it.
5. The two `lambda 0` rows and the `argmax_q_s` columns are checks. Without the regularizer, `Q_hat` follows `Q_s`, so `argmax_q_hat` is as safe as `argmax_q_s`.
   `Q_s` does not depend on `lambda`, so `main` and `lambda 0` give the same `argmax_q_s` numbers, for upstream and for ours.

## 10. Stage 4: the X2 drone gate course

The drone part has its own page: [`integrations/drone_mujoco/safe_offline/README.md`](../../integrations/drone_mujoco/safe_offline/README.md).

The data: 1,000,000 transitions of the drone RL lesson (PPO, PID, random actions). 13 % of its episodes finish the course.
Job 26188119 trained 35 runs on 4 H200 GPUs in 9857 s. Each method has 5 seeds, each sweep setting 3.

| Method, 5 seeds x 256 held-out episodes | Course success | Contact |
|---|---|---|
| EpiFlow, code backup (staged on Hugging Face, not uploaded) | 2.3 % [1.6, 3.3] | 95.0 % [93.7, 96.1] |
| EpiFlow with the `Q_s` filter | 2.7 % [2.0, 3.8] | 94.5 % [93.1, 95.6] |
| The flow teacher inside the EpiFlow checkpoints (diagnostic) | 4.3 % [3.3, 5.6] | 94.1 % [92.6, 95.2] |
| EpiFlow, paper backup | 6.6 % [5.3, 8.1] | 91.6 % [90.0, 93.0] |
| Flow BC | 4.1 % [3.1, 5.3] | 94.1 % [92.7, 95.3] |
| IQL | 4.4 % [3.4, 5.6] | 94.0 % [92.5, 95.2] |

1. The data limits all methods. The PID source alone finishes 40.2 % of the same tracks.
2. EpiFlow does not lower the contact rate against BC and IQL. Its learned `V_s` is negative on 46 % of the samples with `l >= 0`.
3. The `Q_s` filter, which helped on Boat, does not help here. On Boat, `Q_s` was nearly exact (section 9.4). On the drone, we have no check of `Q_s`.
4. `tau 0.7` gives 10.5 % [8.6, 12.9] success (3 seeds), but the seed spread is large. We keep the setting that we fixed before the results.

A second data set from our scripted gate pilot (job 26188110, 1,000,256 transitions) separates the parts of EpiFlow:

| Method, 5 seeds x 256 held-out episodes | Course success | Contact |
|---|---|---|
| EpiFlow, code backup | 0.0 % [0.0, 0.3] | 90.9 % [89.2, 92.3] |
| The flow teacher inside the same checkpoints | 23.4 % [21.1, 25.8] | 68.6 % [66.0, 71.1] |
| Flow BC | 23.2 % [21.0, 25.6] | 69.0 % [66.4, 71.5] |
| IQL | 23.8 % [21.6, 26.2] | 67.7 % [65.1, 70.2] |

5. The teacher learns what BC learns. The one-step actor of Eq. 17 (`-Q_hat(x, z*, a) + alpha * distill`) loses it.
   At the end of training, the distillation loss is 0.78 to 0.95 over the 5 seeds.
   For each action dim, the actor is 0.44 to 0.49 from the teacher (root mean square; actions in `[-1, 1]`).
   This agrees with Boat, where `Q_hat` at `z*` ranks unsafe actions first (section 9.4). The critics look sound on this data (`V_s < 0` on 12 % of the samples with `l >= 0`).
6. We used `alpha 0.1` of the paper and tested no other value. A new value must come from tracks outside `heldout_v1`.

Details, the sweep and the checks: [drone page, section 6](../../integrations/drone_mujoco/safe_offline/README.md#6-verification).

## 11. Interview angle

| Question | Short answer from this lesson |
|---|---|
| Why is a hard constraint not a reward penalty? | A penalty sets a price on a crash. A large enough reward pays the price. A constraint removes the crash from the set of allowed plans. In EpiFlow, `V_hat` takes a `min` of return and safety margin. No return can lift a negative margin |
| What is hard about safe RL offline? | The data shows few failures and no states after them. The learner cannot try an action to see if it fails. An over-estimated action outside the data can lead into `F`. Distribution shift is a safety risk, not only a return risk |
| How does EpiFlow stay near the data? | Expectile regression replaces `max_a` with an upper expectile over data actions (IQL). The actor stays near the flow teacher through the distillation term |
| What does `tau` trade? | `tau = 0.5` gives the mean over data actions: safe-looking states with some bad actions look unsafe. `tau -> 1` trusts the best data action; with noise it trusts a lucky transition |
| What does `lambda` trade? | `lambda = 0` lets `V_hat` collapse to `V_s`: `z*` sits at a bound and the policy ignores the return. A large `lambda` pulls `V_hat` to the bound and away from the recursion |
| Why a flow policy? | Mixed data has several modes of action. A Gaussian policy averages them and can steer between two good actions into a rock. A flow keeps the modes. The one-step actor costs one network pass at run time |
| Your offline RL policy is worse than behavior cloning. How do you find the cause? | Evaluate the parts of one checkpoint with the same protocol: the flow teacher alone, the actor, a critic-only policy. On the scripted drone data, the teacher finishes 23.4 % of the tracks and the actor 0 %. So the policy extraction step is at fault, not the data or the teacher (section 10) |
| How do you make a trained safe policy safer without new training? | Use a least-restrictive filter with the learned safety critic. Keep the policy action if `Q_s(x, a) >= 0`, else take the action with the highest `Q_s`. On Boat it lifts upstream EpiFlow from 82.0 % to 89.9 % safe episodes for 0.009 of normalized return (section 9.4). The filter is only as good as `Q_s`: on the drone it did not help (section 10) |
| What would you check first in a new task? | The sign of `V_s` on known safe and unsafe states, and whether `z*` sits at a bound of `[z_min, z_max]` |

## 12. What failed

| What | Effect | Diagnosis | What we did |
|---|---|---|---|
| The paper numbers on Boat | The upstream code gives 81.2 % safety, not 100 % (section 8.3) | 4 of 500 starts have no safe plan (section 8.4). The learned `Q_s` alone keeps 98.9 % safe. `Q_hat` at `z*` ranks unsafe actions first (sections 8.5, 9.4) | Report the gap. No change of the protocol. A `Q_s` filter gives 89.9 % (section 9.4) |
| Our code on Boat against upstream | `dhj` matches the upstream safety rate. The return is 0.015 lower, and the actor noise changes our safety rate (section 9.2) | The upstream distillation (`dhj_mean`) explains part of it. Terminal ends and `l(x')` do not. The rest stays open | Report the variants (job 26188474), no tuning toward the upstream numbers |
| EpiFlow on the drone | Shared data: 2.3 % held-out success, not better than BC and IQL. Scripted data: 0.0 % against 23 % for BC and IQL. The `Q_s` filter does not help (section 10) | The flow teacher inside EpiFlow flies like BC (23.4 % on the scripted data). The one-step actor (Eq. 17) loses the skill | Report the result. Keep the setting fixed before the results. Next: choose `alpha` on tracks outside `heldout_v1` |
| Evaluation inside job 26187624 | All 15 evaluations stopped: "Attempting to deserialize object on a CUDA device but torch.cuda.is_available() is False" | `agent.pt` held CUDA tensors. The evaluation workers run without a GPU | `ef.checkpoint` now stores CPU tensors (tested), loaders use `map_location="cpu"`. The evaluation ran again on 8 CPU cores in 69 s |
| Two variants in one Slurm job (26187759) | Only `term` ran, not `dhj_term` | `sbatch --export` splits its value at each comma, so `VARIANTS=term,dhj_term` lost its second part | The Slurm scripts take `:` between variants. The next try (26188104) stopped at once: `VARIANTS: unbound variable` under `set -u`. Fixed with `${VARIANTS:-}` |
| Jobs that used 4 % to 14 % of the GPU memory | Stopped by us: 26187667, 26187734, 26187834. We lost the paper-form sweep on the scripted drone data (54 min of training) | Small networks: one process uses about 1 GB. The GPU rule of this repository asks for 60 % to 80 % of the GPU memory | Bigger batches and more processes on each GPU; benchmark `bench_gpu.py` (section 13) |
| The paper form of the safety backup on the drone | `V_hat >= 0` for 1 % to 8 % of the sampled `(x, z)` pairs; `z*` near its lower end | The paper form has the fixed point `V_s = 0` on all safe states. So the sign test has no margin. Test: `test_paper_form_has_no_safety_margin_in_the_infinite_horizon` | Drone EpiFlow uses the discounted HJ form; `epiflow_paper` keeps the paper form |
| DSRL data (for a second task, for example `OfflineDroneRun-v0`) | No download | The DSRL data server did not answer on ports 80 and 443 (two tries on 2026-12-08) | No DSRL task in this lesson |
| First Slurm job of our Boat runs (26186762) | Stopped at once | The script called `run_boat.py` without the subcommand `run` | Fixed in `slurms/epiflow_boat.sh`, new job 26187624 |
| Jobs on shared A100 and H100 nodes | Preempted and put back in the queue (26187667, 26187734, 26187759) | Shared partition | `epiflow.train(resume_path=...)` saves the full state (default: every 10,000 steps; our scripts: every 2500). `test_resume_gives_the_same_networks_as_one_run` checks it. The `term` runs moved to a partition without preemption (26188969) |

## 13. Verification

| Check | Result |
|---|---|
| Fast tests, `pytest -m "not slow"` on CPU (this folder and the drone folder) | 40 passed in 26 s |
| Slow test, the double integrator with a wall | 1 passed in 180 s on 8 threads |
| `boat.step` against the upstream `BoatRobot` | `test_same_trajectories_as_the_upstream_environment`: 20 starts x 50 random actions. State, reward and cost agree to `1e-5` in each step |
| The equations on a chain with a known answer | Recursion, zero level, decomposition bound, monotone in `z`, both safety backups (section 7) |
| Resume after preemption | `test_resume_gives_the_same_networks_as_one_run`: a run that stops and resumes gives the actions of one run without a stop, to `1e-6` |
| The upstream evaluation against our batch rollout | 81.2 % (upstream `evaluate_policy.py`) against 81.4 % (`upstream_probe.py`), same models |
| Viability of the 500 starts | Grid DP, then exact rollouts of the grid plan (section 8.4) |
| `main` and `lam0` share `V_s` for each seed | The sign columns of section 9.2 agree to the last digit, as they must |
| ONNX export of the drone policies | 55 runs, 250 files, opset 17, batch 1 and dynamic. Largest difference to PyTorch: 8.6e-6 |
| Style and leaks | `pixi exec ruff check --isolated` (ruff 0.17.6, default rules): 0 findings. `ste_lint.py` on both READMEs: 0 long, 0 passive, 0 filler. `tools/public_export.py check`: 0 findings |

### 13.1 GPU use: processes, batch size and MPS

The GPU rule of this repository asks for 60 % to 80 % of the GPU memory. The condition: the throughput still rises.
One of our training processes needs about 1 GB. PyTorch uses 0.45 to 0.63 GB, the CUDA context the rest.
[`bench_gpu.py`](bench_gpu.py) measured what more processes and larger batches give (job 26188910, 1 x A100 40 GB, 45 min).
All processes of one round count their updates in the same 60 s window. Numbers: [`results/bench_gpu_a100.json`](results/bench_gpu_a100.json).

| Critic / actor batch | CUDA MPS | Updates/s, 6 processes | 12 processes | 24 processes | Peak memory, 24 processes | Critic samples/s, best |
|---|---|---|---|---|---|---|
| 256 / 512 | off | 66.8 | 67.2 | 67.2 | 23.1 GB (56 %) | 17,200 |
| 1024 / 2048 | off | 38.3 | 38.0 | 38.2 | 24.5 GB (60 %) | 39,200 |
| 4096 / 8192 | off | 14.0 | 13.9 | 14.0 | 28.4 GB (69 %) | 57,200 |
| 256 / 512 | on | 151.4 | 244.1 | 250.7 | 23.1 GB (56 %) | 64,200 |
| 1024 / 2048 | on | 73.9 | 75.7 | 74.6 | 24.5 GB (60 %) | 77,500 |
| 4096 / 8192 | on | 19.9 | 19.9 | 19.9 | 28.3 GB (69 %) | 81,500 |

1. Without MPS, more processes on one GPU give no more updates. The processes take turns, and the memory grows by about 1 GB for each process.
   So 60 % of the memory is easy to fill, but it does not make training faster.
2. nvidia-smi shows 87 % to 96 % "utilization" in all rows. This number is the share of time in which any kernel runs. It does not show how much of the GPU the kernels use.
3. With MPS, the kernels of different processes run at the same time. At batch 256, 12 processes give 3.6 times the updates per second.
4. A larger batch gives more samples per second, but fewer updates. The batch size is a hyperparameter of the method, so a change needs its own check.
5. Our Boat runs keep the upstream batch (256 / 512) for the comparison with upstream. The Slurm scripts now start a private MPS daemon (`MPS=1`, the default).
   A short test job (26189880: 10 drone runs of 600 steps, 4 H200 GPUs) ran under it without errors. No full training run has used it yet.

Before and after the rule, drone training on the shared data:

| Job | GPU | Processes on each GPU | Batch | GPU memory | GPU use | Updates/s of one EpiFlow run |
|---|---|---|---|---|---|---|
| 26187734 (stopped) | A100 40 GB | 6 | 256 / 512 | 5.6 GB (14 %) | 95.6 % | about 13 |
| 26188119 | H200 141 GB | 9 | 1024 / 2048 | 8.6 to 10.3 GB, mean (7 %) | 96.2 % | 11.6 to 13.9 |

Both drone jobs ran without MPS. The update rate of one run stays about the same, but each update uses 4 times the samples.
So the larger batch gives about 4 times the critic samples per second. The memory share stays low: a small network needs little memory.
On an H200, 60 % of the memory would need about 80 of our processes. The benchmark shows that more processes give no more updates without MPS.

## 14. Paper against ours

| Paper statement | Source | What this lesson measured | Verdict |
|---|---|---|---|
| Boat: normalized return 0.82 ± 0.01 | Tab. 1 [L1011] | Upstream code 0.845 [0.835, 0.854]; our `dhj` 0.830 [0.825, 0.834] | Holds |
| Boat: normalized cost 0.00 ± 0.00, safety 100 % at `tau 0.9` | Tab. 1 [L1011], `tau` table [L1094-1096] | Upstream code 1.27 and 81.2 %; ours 1.54 and 82.2 %; ceiling of the start set 99.2 % | Does not reproduce |
| Safety rises with `tau` (88.9 % to 100 %) | `tau` table [L1094] | Upstream: 86.7 % to 87.4 % for `tau` 0.5 to 0.8, 81.2 % at 0.9 | Does not reproduce |
| The safety backup is `min{l, gamma V'}` | Eq. 8 [L313], Eq. 32 | The upstream code uses `(1 - gamma) l + gamma min{l, V'}`. With the paper form, `z*` sits at a bound on 58 % to 87 % of the grid. The return drops to 0.688 | The code form is the one that works |
| Without the regularizer (`lambda = 0`), `V_hat` does not depend on `z` | App. [L766-775] | Ours: the spread of `V_hat` over `z` falls from about 37 to 0.01-0.06. `z*` is at a bound on 99 % of the grid. Return 0.684, as upstream | Holds |
| One flow step costs one network pass at run time | Sec. 3.3 [L373], Eq. 16-17 | ONNX export: one graph, batch 1 and dynamic batch, parity about `1e-7` against PyTorch | Holds |

## 15. What is from upstream and what is ours

| Part | Origin |
|---|---|
| `epiflow.py`, `baselines.py`, `toy.py`, `boat.py`, all tests | Ours, written from the equations of the paper and App. B.1. We copy no upstream function |
| `upstream_boat.py`, `run_boat.py`, `install_env.sh`, `env/`, `slurms/epiflow_*.sh` | Ours. `upstream_boat.py` runs the upstream code unchanged from a local copy outside the repository |
| Boat constants (rock centers and radii, goal, river current, reward range) | Read from the data file and from App. B.1; the data wins where they disagree (section 8.1) |
| `PAPER` values in `upstream_boat.py` | Numbers from Table 1 [L1011] and the `tau` table [L1092-1096] of the arXiv source |
| `integrations/drone_mujoco/safe_offline/` | Ours. It imports the drone environment and the evaluation protocol of the drone RL lesson unchanged |

## 16. Upstream facts that the paper does not state

| Fact | Location |
|---|---|
| The safety backups use the discounted HJ form, not Eq. 8 and Eq. 32 | `epiflow.py:365`, `epiflow.py:449`, README line 19 |
| The data loader marks each episode end terminal, time limits too. A terminal `Q_hat` target is `min{l, r - z}` | `dsrl_datasets.py:329-334`, `epiflow.py:450` |
| `z` range: `[min r, max r] / (1 - gamma)` over the data | `train_offline.py:41-49` |
| The actor loss divides `Q_hat` by the batch mean of `abs(Q_hat)` | `epiflow.py:550-552` |
| The Boat evaluation counts the cost of the state before each step | `boat_robot.py:46` |

## 17. Licenses

| Item | License |
|---|---|
| Our code in this folder | Apache-2.0, the license of this repository |
| Upstream `tau-intelligence/EpiFlow` code and its `data/*.hdf5` | None: no LICENSE file and no license text. We copy no code and publish no model trained on its data. Result numbers in [`results/`](results/) only |
| SafeFQL `tayalmanan28/safe-fql` | None (no LICENSE file at `d3bb2a7`) |
| jaxrl (base of jaxrl5) | MIT. The jaxrl5 repository returns 404 |
| FQL (flow Q-learning) | MIT |
| DSRL code / data | Apache-2.0 / CC BY 4.0 (the data server did not answer, section 12) |
| Bullet-Safety-Gym | MIT |

## 18. Sources

| Source | Used for |
|---|---|
| arXiv 2602.08054, LaTeX source: Eq. 1-17, 30-33, App. B.1, D, Tables 1, 2, `tau`, FISOR-FM, `alpha` | Equations, settings, paper numbers |
| `tau-intelligence/EpiFlow` at `099bda2` | Code facts with file and line |
| `tayalmanan28/safe-fql` at `d3bb2a7` | The base code of the reward and safety critics |
| J. Fisac et al., "Bridging Hamilton-Jacobi Safety Analysis and Reinforcement Learning", ICRA 2019 | The discounted safety Bellman equation |
| I. Kostrikov et al., "Offline Reinforcement Learning with Implicit Q-Learning", arXiv 2110.06169 | Expectile regression, IQL baseline |
| S. Park et al., "Flow Q-Learning", arXiv 2502.02538 | One-step flow actor |
| O. So and C. Fan, "Solving Stabilize-Avoid Optimal Control via Epigraph Form and Deep RL", RSS 2023 | Epigraph form in online RL |
| Digest `epiflow.md` in the private wiki folder `_digests/` | Paper and code digest, not in git |
