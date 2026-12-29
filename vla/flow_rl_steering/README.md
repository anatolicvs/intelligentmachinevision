# Residual RL against Noise Steering: RL Post-Training of a Frozen Flow Policy

A frozen generalist policy improves with RL in two cheap ways.
A residual policy adds a small correction to each action of the frozen model.
Noise steering (DSRL) chooses the start noise of the frozen flow sampler.
The frozen model then produces every action.
A survey of VLA research for ICLR 2027 states a limit of noise steering.
Steering can only reach what the base policy can already do.
This lesson tests that claim in MuJoCo on a frozen flow-matching chunk policy.
Both action spaces share the same step budget, reward and frozen base.

## 1. Overview

### 1.1 Summary

| Item | Value |
|---|---|
| Question | Can noise steering leave the support of the demonstrations? Can a bounded residual? |
| Task | A point robot drives around a box to a goal (MuJoCo 3.5, `env.py`) |
| Reward | Geodesic path progress, plus 1 at goal, minus 0.5 on contact |
| Base policy | Flow-matching chunk policy (8 commands, 0.4 s), behavior cloning on imperfect demos, frozen |
| Two data sets | narrow: errors per episode, 0.05 m/s step noise; wide: 0.6 m/s step noise |
| Two scenes | nominal: the box of the demonstrations; blocked: a taller box that blocks demonstrated paths |
| Methods | residual PPO, residual SAC, noise PPO, DSRL-SAC (`b = 1.5`), DSRL-SAC (`b = 3.0`) |
| Budget | 2,000,000 control steps for each run, 16 seeds for each method, data set and scene |
| Pipeline | [`slurms/flow_rl_steering.sh`](../../slurms/flow_rl_steering.sh), 4 GPUs, 128 cores; TensorBoard events for every training run |
| Results | [`results/summary.json`](results/summary.json) and the figures in [`results/`](results/) (Slurm job 26236608) |

### 1.2 Answers from the measured runs

| Question | Finding (Slurm 26236608, [`results/summary.json`](results/summary.json)) |
|---|---|
| Do both methods solve the nominal scene? | Yes. All four RL methods reach 98.8 % to 100.0 % on narrow data (base 46.2 %). On wide data they reach 91.1 % to 99.8 % (base 49.5 %). |
| Can noise steering leave demonstrated paths on narrow data? | No at `b = 1.5`. The oracle, `noise PPO` and `DSRL-SAC` all score 0.0 % in the blocked scene. At `b = 3.0`, the oracle reaches 60.0 %, yet `DSRL-SAC` stays at 0.0 %. |
| Can a bounded residual leave demonstrated paths on narrow data? | Yes. `residual PPO` (`beta = 0.5`) reaches 96.3 % (96.0 to 96.4 % over 16 seeds; oracle 92.5 %). In the support probe, 99.9 % of its chunks exceed `e = 0.05` at `b = 1.5`, and 93.4 % exceed it at `b = 3.0`. |
| Can noise steering leave demonstrated paths on wide data? | Yes. Wide step noise (0.6 m/s) widens the chunk image. At `h = 0.55`, the `b = 1.5` oracle reaches 41.5 % and `b = 3.0` reaches 100.0 %. `noise PPO` reaches 15.2 % (7.6 to 23.5 %, max seed 48.6 %) with 0.0 % chunks above `e = 0.05`. |
| Does the same residual still win on wide data? | No. `residual PPO` (`beta = 0.5`) drops to 1.1 % (0.7 to 1.6 %; oracle 2.0 %). The bound `beta = 0.5` cannot cancel 0.6 m/s base spread and steer around the box. Raising `beta` to 1.0 lifts the oracle to 96.0 %. |
| Why do all SAC variants score 0.0 % in the blocked scene? | SAC locks into braking short of the box to avoid the -0.5 contact penalty. Four of five blocked SAC settings end in 100.0 % time-out. `residual SAC` on wide data ends in 63.2 % time-out and 36.8 % contact. |

The support limit of noise steering is the image of the noise box `Phi(s, [-b, b]^16)`, not the demonstrated trajectories.
Narrow per-step noise keeps that image tight around the demonstrations.
Wide per-step noise widens the image enough for correlated chunks to build new detours.
Feasibility alone does not guarantee learning: off-policy SAC fails even where the oracle reaches 60.0 % to 100.0 %.

### 1.3 Stage map

| Stage | Module | Output |
|---|---|---|
| 1. Demonstrations and base policy | `pretrain.py` (`expert.py`, `flow_policy.py`) | `base.pt`, `pretrain.json` |
| 2. Oracle: can each action space express a box-aware expert? | `oracle.py` | `oracle.json` |
| 3. RL runs | `sweep.py` runs `run.py` (`steering.py`, `ppo.py`, `sac.py`) | `runs/<scene>/<method>/seed<k>.json` |
| 4. Support probe: do executed chunks lie in the image of the noise box? | `probe.py` | `probe.json` |
| 5. Report | `report.py` | `results/`, the tables of this README |

## 2. Terms

| Term | Meaning |
|---|---|
| Chunk | 8 velocity commands (x and y) that the robot executes one after the other; D = 16 numbers |
| Base policy | The frozen flow-matching model; it maps an observation and a start noise to a chunk |
| Image of the noise box | All chunks that the base makes from a start noise in the box [-b, b]^16 at one state |
| Support | The chunks and paths that the demonstrations contain |
| Residual | A correction that the RL policy adds to the chunk of the base |
| Oracle | A test without learning: the best chunk of an action space toward a known good chunk |

## 3. Core Architecture

### 3.1 Pipeline and action adapters

<p align="center">
  <img src="assets/flow_vla-flow-rl-steering-pipeline.png" alt="A scripted expert in the nominal scene (h = 0.25) with narrow or wide noise gives the demonstrations. pretrain.py trains a flow-matching behavior cloning policy for 30k steps and freezes it as base.pt. oracle.py tests the noise and residual feasibility for box heights 0.25 to 0.60. sweep.py and run.py run 288 RL runs of 2M steps each, nominal and blocked (h = 0.55), through the chunk adapters of steering.py: the residual a = clip(Phi(s, w) + beta y, -1, 1) and the noise (DSRL) a = Phi(s, b y) with b y in [-b, b]^16. NavBatch (env.py) rolls out MuJoCo 3.5 in C threads. probe.py inverts the flow and refines the box with Adam to get the distance e_b(s, a). report.py writes results/summary.json, figures and tables from the oracle and the probe. tb.py writes TensorBoard events for 290 run dirs." width="920">
</p>

*Read from left to right along the middle row. The oracle in the top row and the probe both feed the report; the frame holds the two chunk adapters of steering.py.*

### 3.2 Task

The robot is a sphere (radius 0.05 m, mass 1 kg) on two slide joints.
Two velocity servos (gain 15 N s/m) follow the commands, each in [-1, 1] m/s.
MuJoCo steps 0.01 s; one control step holds a command for 5 MuJoCo steps (20 Hz).
An episode has at most 80 control steps (4 s).
The start lies left of the box and the goal right of it.
Both have a random height in [-0.45, 0.45] m.
The robot does not observe the box.
Its observation is (x, y, vx, vy, goal x, goal y).

| Scene | Box half sizes (m) | Paths of the demonstrations |
|---|---|---|
| nominal | 0.15 x 0.25 | pass at a height of 0.27 to 0.40 m: free |
| blocked | 0.15 x 0.55 | pass at a height of at most 0.40 m: they collide |

Reward for each control step (d: length of the shortest path around the box to the goal, `env.py`, `geodesic`):

```math
r_t = d_{t-1} - d_t + \mathbb{1}[\text{success}] - 0.5 \cdot \mathbb{1}[\text{contact}]
```

Success occurs when the center comes within 0.08 m of the goal before any contact.
Contact with the box or a wall ends the episode.

### 3.3 Base policy

Flow matching uses the time convention of [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/): t = 0 is noise and t = 1 is data.

```math
x_t = (1 - t)\,w + t\,a, \qquad \mathcal{L}(\theta) = \mathbb{E}\,\big\| v_\theta(x_t, t, s) - (a - w) \big\|^2, \qquad w \sim \mathcal{N}(0, I)
```

The sampler is deterministic for a given start noise w (10 Euler steps):

```math
x_0 = w, \qquad x_{k+1} = x_k + \tfrac{1}{10}\, v_\theta(x_k, k/10, s), \qquad \Phi(s, w) = x_{10}
```

The base policy plays Φ(s, w) with w ~ N(0, I).

### 3.4 The two action spaces

The RL policy outputs y in [-1, 1]^16, once for each chunk.
An adapter turns y into the executed chunk (`steering.py`):

```math
\text{residual:}\quad a = \mathrm{clip}\big(a_\text{base} + \beta\, y,\ -1,\ 1\big), \quad a_\text{base} = \Phi(s, w),\ w \sim \mathcal{N}(0, I)
```

```math
\text{noise (DSRL):}\quad a = \Phi(s, b\, y), \qquad b\,y \in [-b, b]^{16}
```

With noise steering every executed chunk lies in the image Φ(s, [-b, b]^16).
DSRL bounds the box on purpose.
Noise far outside N(0, I) falls out of distribution for the sampler (DSRL, App. B).
A residual can leave the image by up to β in each command.
The residual sees a_base in its observation.
Both RL policies also see the elapsed share of the episode, t / 80.
Thus the time limit is part of the state.

| Setting | Value | Source |
|---|---|---|
| β (residual) | 0.5 m/s | ours |
| b (noise) | 1.5; 3.0 as a second setting | DSRL uses 1.5 on Robomimic (App. C) and 1 to 3 online (App. B) |

### 3.5 Learners

PPO (`ppo.py`) uses a Gaussian policy with a state-independent standard deviation, a value head and GAE.
The clip loss calls `ppo_loss` of [`vla/rl_post_training/algorithms.py`](../rl_post_training/algorithms.py).
The mean layer starts at zero.
Thus the initial residual policy matches the base policy, and the initial noise policy starts at zero noise.

```math
\hat A_t = \sum_{l \ge 0} (\gamma\lambda)^l\, \delta_{t+l}, \quad \delta_t = r_t + \gamma V(s_{t+1}) - V(s_t); \qquad
L = -\mathbb{E}\big[\min(\rho \hat A,\ \mathrm{clip}(\rho, 1-\epsilon, 1+\epsilon)\, \hat A)\big]
```

SAC (`sac.py`) uses a tanh-squashed Gaussian actor, two critics with layer norm and an automatic temperature.
SAC in the noise space implements DSRL-SAC (DSRL, Sec. 5).

```math
y_Q = r + \gamma (1 - \text{done}) \big(\min_j \bar Q_j(o', y') - \alpha \log \pi(y' \mid o')\big), \quad
L_\pi = \mathbb{E}\big[\alpha \log \pi(y \mid o) - \min_j Q_j(o, y)\big]
```

```math
\log \pi(y \mid o) = \log \mathcal{N}(u; \mu, \sigma) - \textstyle\sum_i \log\big(1 - \tanh^2 u_i\big), \qquad y = \tanh u
```

### 3.6 Oracle and support probe

The oracle (`oracle.py`) tests whether an action space can express a good detour without learning.
A noise-free expert plans each chunk a* around the true box with MuJoCo.
The residual oracle plays clip(a_base + β clip((a* - a_base)/β)).
The noise oracle plays Φ(s, w*), where w* solves:

```math
w^* = \arg\min_{w \in [-b, b]^{16}} \big\| \Phi(s, w) - a^* \big\|^2
```

The search starts at the inverse of the flow.
The Euler steps run backward, as in Flow Reversal Steering and FlowDAgger.
Then Adam refines w inside the box (`flow_policy.py`, `invert` and `refine`).

The support probe (`probe.py`) asks the same question about chunks that a trained policy executes:

```math
e_b(s, a) = \min_{w \in [-b, b]^{16}} \mathrm{rms}\big(\mathrm{clip}(\Phi(s, w), -1, 1) - a\big)
```

An error e_b = 0 means that noise steering with bound b can play this chunk.
DSRL chunks have e_b = 0 by construction, so their measured e_b checks the solver.

### 3.7 Statistics

| Quantity | Interval |
|---|---|
| Success of one policy over its episodes (base, oracle) | Wilson 95 % (`stats.py`, `wilson`) |
| Mean success over the seeds of an RL method | percentile bootstrap 95 %, 10,000 resamples (`stats.py`, `bootstrap_mean`) |

Each RL run ends with 1000 evaluation episodes of its deterministic policy.
Episode i uses the same start and goal in every method.

## 4. Prerequisites

| Item | Requirement |
|---|---|
| Environment | Default pixi environment of this repository (`pixi.toml`: Python 3.12, MuJoCo 3.5, PyTorch, matplotlib, TensorBoard) |
| CPU tests | Any Linux or macOS CPU; runs 24 tests in 27 to 89 s |
| Full sweep | One GPU node with 4 GPUs and 128 CPU cores (`slurms/flow_rl_steering.sh`, ~2 h wall-clock for 288 runs) |
| Trained weights | Both base policies and all RL runs of the main sweep are public: [`anatolicvs/flow-rl-steering-point-robot`](https://huggingface.co/anatolicvs/flow-rl-steering-point-robot) |

Fetch them instead of training, then check each file against `backup.json`:

```bash
hf download anatolicvs/flow-rl-steering-point-robot \
  --local-dir $IMV_DATA/flow_rl_steering/main
```

## 5. Quickstart

Run all commands from the repository root.

1. Load repository environment variables (`IMV_DATA` and `TENSORBOARD_ROOT`):

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
```

2. Run the CPU test suite:

```bash
pixi run --frozen python -m pytest vla/flow_rl_steering/tests -q
```

3. Submit the full 5-stage pipeline on a 4-GPU node:

```bash
sbatch slurms/flow_rl_steering.sh
```

4. Re-run only the report stage from an existing output folder:

```bash
sbatch --export=ALL,STAGES="report" slurms/flow_rl_steering.sh
```

5. Inspect training curves in TensorBoard:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
TENSORBOARD_ROOT="${TENSORBOARD_ROOT:-$IMV_DATA/tensorboard}"
pixi run --frozen tensorboard --logdir "$TENSORBOARD_ROOT/flow_rl_steering"
```

6. Run individual stages locally without Slurm:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
OUT="$IMV_DATA/flow_rl_steering/local"
pixi run --frozen python -m vla.flow_rl_steering.pretrain --style narrow --out "$OUT/narrow"
pixi run --frozen python -m vla.flow_rl_steering.oracle --base "$OUT/narrow/base.pt" --out "$OUT/narrow/oracle.json"
pixi run --frozen python -m vla.flow_rl_steering.run --base "$OUT/narrow/base.pt" --method dsrl_sac --variant blocked \
    --seed 0 --out "$OUT/narrow/runs/blocked/dsrl_sac/seed0.json"
pixi run --frozen python -m vla.flow_rl_steering.probe --run-dir "$OUT/narrow" --out "$OUT/narrow/probe.json"
pixi run --frozen python -m vla.flow_rl_steering.report --root "$OUT" --results vla/flow_rl_steering/results
```

Each training run writes TensorBoard events.
They record losses, gradient norms, learning rate, evaluation success, training return, control steps per second and peak GPU memory.

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../../integrations/mlflow_tracking/README.md) turns them into curves and versions. The experiment is `flow_rl_steering`. Read `eval/success` first, then `eval/collision` and `eval/timeout` for the kind of failure.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match flow_rl_steering/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions flow-rl-steering-point-robot    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## 6. Setup

| Part | Setting |
|---|---|
| Demonstrations | 2000 episodes of a scripted expert in the nominal scene, failures included (`expert.py`) |
| Expert routing | Coin flip passes above or below the box with random clearance and speed per episode |
| narrow data | clearance beyond the radius U(-0.08, 0.10) m, speed U(0.3, 1.0) m/s, command noise 0.05 m/s |
| wide data | clearance U(0, 0.10) m, speed U(0.45, 1.0) m/s, command noise 0.6 m/s |
| Base policy, network | MLP 3 x 512 (SiLU); input s, x_t, t and Fourier features of t |
| Base policy, sampler | chunk of 8 commands; 10 Euler steps |
| Base policy, training | 30,000 Adam steps; batch 4096; learning rate 1e-3 with cosine decay |
| RL observation | s, t/80, and a_base for the residual (7 or 23 numbers) |
| Action spaces | residual β = 0.5; noise b = 1.5, and b = 3.0 for DSRL-SAC in the blocked scene |
| PPO, data | 1024 scenes; 4 decisions for each scene and iteration; 10 epochs; minibatch 1024 |
| PPO, loss and network | clip 0.2; γ = 0.99; λ = 0.95; learning rate 3e-4; 2 x 256 Tanh |
| SAC, data | 256 scenes; 8 gradient steps after each batched decision; batch 8192; replay 1,000,000 |
| SAC, loss and network | 3 x 2048 Tanh with layer norm; learning rate 3e-4; τ = 0.005; target entropy 0 |
| SAC, warm-up | the first 50,000 control steps play the base policy |
| Budget | 2,000,000 control steps for each run, the SAC warm-up included |
| Evaluation | every 100,000 steps on 200 episodes; final check on 1000 episodes; deterministic mean policy |
| Seeds | 16 for each method, data set and scene |
| Numerics | float32, TF32 tensor cores for matrix products |
| Oracle | 200 episodes for each box height, 200 Adam steps for each noise search |
| Support probe | seeds 0 to 3 of each method, 100 episodes each; 300 Adam steps for each chunk |

SAC keeps the width of DSRL (2048 on Robomimic Lift, Can and Square, DSRL App. C).
It changes the batch size and update ratio for GPU throughput.
DSRL takes at least 20 updates of batch 256 across 4 scenes (App. B and C): 1280 samples per transition.
This lesson takes 8 updates of batch 8192 across 256 scenes: 256 sampled transitions per new transition.
The budget counts environment steps, so every method gets the same data.

## 7. Results

### 7.1 Base policies

Both data sets give a base near 50 % success in the nominal scene, and 0 % in the blocked scene.
Most failures are contacts with the box: the data contains clearances below the sphere radius.

<!-- table:base -->
| Data | Variant | Demo success | Base success | 95 % Wilson | Contact | Time-out | Episodes |
|---|---|---|---|---|---|---|---|
| narrow | nominal | 43.6 % | 46.2 % | 44.0 to 48.4 | 46.8 % | 7.0 % | 2000 |
| narrow | blocked |  | 0.0 % | 0.0 to 0.2 | 100.0 % | 0.0 % | 2000 |
| wide | nominal | 44.9 % | 49.5 % | 47.4 to 51.7 | 45.6 % | 4.9 % | 2000 |
| wide | blocked |  | 0.0 % | 0.0 to 0.2 | 100.0 % | 0.0 % | 2000 |
<!-- /table:base -->

### 7.2 Oracle: which action space can express the detour?

The oracle plays the best chunk of each action space toward a noise-free expert that knows the box.
With the narrow data, the image of the noise box shrinks fast as the box grows.
With the wide data, the same image still holds many detours.
A residual of β = 0.5 cannot cancel the wide base spread.

![Oracle success against the box height, both data sets](results/oracle.png)

Narrow data:

<!-- table:oracle_narrow -->
| Action space | half height 0.25 | half height 0.3 | half height 0.35 | half height 0.4 | half height 0.45 | half height 0.5 | half height 0.55 | half height 0.6 |
|---|---|---|---|---|---|---|---|---|
| expert itself | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| residual, beta = 0.25 | 77.0 % | 75.0 % | 77.0 % | 68.0 % | 48.0 % | 23.0 % | 2.0 % | 0.0 % |
| residual, beta = 0.5 | 99.5 % | 99.5 % | 99.5 % | 99.5 % | 97.5 % | 96.5 % | 92.5 % | 74.5 % |
| residual, beta = 1.0 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| noise, b = 1.5 | 100.0 % | 100.0 % | 100.0 % | 90.5 % | 27.5 % | 0.0 % | 0.0 % | 0.0 % |
| noise, b = 3.0 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 95.5 % | 60.0 % | 12.5 % |
<!-- /table:oracle_narrow -->

Wide data:

<!-- table:oracle_wide -->
| Action space | half height 0.25 | half height 0.3 | half height 0.35 | half height 0.4 | half height 0.45 | half height 0.5 | half height 0.55 | half height 0.6 |
|---|---|---|---|---|---|---|---|---|
| expert itself | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % |
| residual, beta = 0.25 | 56.0 % | 42.5 % | 14.5 % | 3.0 % | 1.0 % | 0.0 % | 0.0 % | 0.0 % |
| residual, beta = 0.5 | 89.0 % | 87.5 % | 73.5 % | 50.0 % | 23.5 % | 6.0 % | 2.0 % | 0.5 % |
| residual, beta = 1.0 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 99.5 % | 98.0 % | 96.0 % | 92.5 % |
| noise, b = 1.5 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 99.5 % | 65.5 % | 41.5 % | 7.0 % |
| noise, b = 3.0 | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 100.0 % | 79.5 % |
<!-- /table:oracle_wide -->

### 7.3 RL on the narrow data

<!-- table:rl_narrow -->
| Variant | Method | Success | 95 % interval | Seeds | Wall-clock, s (median) | Steps/s (median) |
|---|---|---|---|---|---|---|
| nominal | base (frozen) | 46.2 % | 44.0 to 48.4 (Wilson) | 1 |  |  |
| nominal | residual PPO | 98.8 % | 98.6 to 99.0 (bootstrap) | 16 | 1495 | 1343 |
| nominal | residual SAC | 100.0 % | 100.0 to 100.0 (bootstrap) | 16 | 3361 | 595 |
| nominal | noise PPO | 99.8 % | 99.4 to 100.0 (bootstrap) | 16 | 1508 | 1346 |
| nominal | DSRL-SAC (noise) | 100.0 % | 100.0 to 100.0 (bootstrap) | 16 | 3452 | 580 |
| blocked | base (frozen) | 0.0 % | 0.0 to 0.2 (Wilson) | 1 |  |  |
| blocked | residual PPO | 96.3 % | 96.0 to 96.4 (bootstrap) | 16 | 1594 | 1268 |
| blocked | residual SAC | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 3253 | 615 |
| blocked | noise PPO | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 1624 | 1239 |
| blocked | DSRL-SAC (noise) | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 3471 | 577 |
| blocked | DSRL-SAC, b = 3 | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 3313 | 604 |
<!-- /table:rl_narrow -->

![Final success, narrow data](results/final_success_narrow.png)

![Success during training, nominal scene](results/curves_nominal.png)

![Success during training, blocked scene](results/curves_blocked.png)

### 7.4 RL on the wide data

<!-- table:rl_wide -->
| Variant | Method | Success | 95 % interval | Seeds | Wall-clock, s (median) | Steps/s (median) |
|---|---|---|---|---|---|---|
| nominal | base (frozen) | 49.5 % | 47.4 to 51.7 (Wilson) | 1 |  |  |
| nominal | residual PPO | 91.1 % | 90.1 to 92.1 (bootstrap) | 16 | 1526 | 1323 |
| nominal | residual SAC | 97.6 % | 96.7 to 98.1 (bootstrap) | 16 | 3369 | 594 |
| nominal | noise PPO | 99.5 % | 99.4 to 99.7 (bootstrap) | 16 | 1577 | 1282 |
| nominal | DSRL-SAC (noise) | 99.8 % | 99.5 to 100.0 (bootstrap) | 16 | 3398 | 589 |
| blocked | base (frozen) | 0.0 % | 0.0 to 0.2 (Wilson) | 1 |  |  |
| blocked | residual PPO | 1.1 % | 0.7 to 1.6 (bootstrap) | 16 | 1518 | 1336 |
| blocked | residual SAC | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 3399 | 589 |
| blocked | noise PPO | 15.2 % | 7.6 to 23.5 (bootstrap) | 16 | 1447 | 1392 |
| blocked | DSRL-SAC (noise) | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 3267 | 613 |
| blocked | DSRL-SAC, b = 3 | 0.0 % | 0.0 to 0.0 (bootstrap) | 16 | 3283 | 610 |
<!-- /table:rl_wide -->

![Final success, wide data](results/final_success_wide.png)

### 7.5 Support probe

The probe measures e, the distance of each executed chunk to the image of the box b = 1.5 (section 3.6).

<!-- table:probe_narrow -->
| Variant | Policy | Success | Chunks | Median e (b = 1.5) | Chunks e > 0.05 (b = 1.5) | Chunks e > 0.05 (b = 3.0) | Successful episodes with a chunk e > 0.05 (b = 1.5) |
|---|---|---|---|---|---|---|---|
| nominal | base (frozen) | 46.0 % | 566 | 0.004 | 0.2 % | 0.0 % | 2.2 % |
| nominal | DSRL-SAC (noise) | 100.0 % | 3975 | 0.000 | 0.0 % | 0.0 % | 0.0 % |
| nominal | residual SAC | 100.0 % | 3893 | 0.042 | 35.8 % | 6.0 % | 99.5 % |
| nominal | residual PPO | 98.5 % | 2761 | 0.175 | 99.8 % | 93.2 % | 100.0 % |
| nominal | noise PPO | 100.0 % | 2079 | 0.000 | 0.0 % | 0.0 % | 0.0 % |
| blocked | base (frozen) | 0.0 % | 349 | 0.003 | 0.3 % | 0.0 % |  |
| blocked | DSRL-SAC (noise) | 0.0 % | 3022 | 0.000 | 0.0 % | 0.0 % |  |
| blocked | DSRL-SAC, b = 3 | 0.0 % | 4000 | 0.002 | 0.0 % | 0.0 % |  |
| blocked | residual SAC | 0.0 % | 4000 | 0.069 | 76.0 % | 13.8 % |  |
| blocked | residual PPO | 96.2 % | 3195 | 0.196 | 99.9 % | 93.4 % | 100.0 % |
| blocked | noise PPO | 0.0 % | 2038 | 0.000 | 0.0 % | 0.0 % |  |
<!-- /table:probe_narrow -->

<!-- table:probe_wide -->
| Variant | Policy | Success | Chunks | Median e (b = 1.5) | Chunks e > 0.05 (b = 1.5) | Chunks e > 0.05 (b = 3.0) | Successful episodes with a chunk e > 0.05 (b = 1.5) |
|---|---|---|---|---|---|---|---|
| nominal | base (frozen) | 48.0 % | 651 | 0.026 | 33.0 % | 0.2 % | 97.9 % |
| nominal | DSRL-SAC (noise) | 100.0 % | 3627 | 0.000 | 0.0 % | 0.0 % | 0.0 % |
| nominal | residual SAC | 98.0 % | 3419 | 0.043 | 45.1 % | 2.4 % | 99.2 % |
| nominal | residual PPO | 91.2 % | 3339 | 0.075 | 64.1 % | 2.6 % | 100.0 % |
| nominal | noise PPO | 99.5 % | 2100 | 0.000 | 0.0 % | 0.0 % | 0.0 % |
| blocked | base (frozen) | 0.0 % | 378 | 0.028 | 34.4 % | 0.0 % |  |
| blocked | DSRL-SAC (noise) | 0.0 % | 4000 | 0.000 | 0.0 % | 0.0 % |  |
| blocked | DSRL-SAC, b = 3 | 0.0 % | 4000 | 0.000 | 8.3 % | 0.0 % |  |
| blocked | residual SAC | 0.0 % | 3669 | 0.077 | 65.2 % | 0.9 % |  |
| blocked | residual PPO | 1.8 % | 1910 | 0.117 | 76.4 % | 8.6 % | 100.0 % |
| blocked | noise PPO | 22.5 % | 3871 | 0.000 | 0.0 % | 0.0 % | 0.0 % |
<!-- /table:probe_wide -->

![Distance of the executed chunks to the image of the box, narrow data](results/support_probe_narrow.png)

![Distance of the executed chunks to the image of the box, wide data](results/support_probe_wide.png)

![Paths in the blocked scene, narrow data](results/paths_blocked_narrow.png)

![Paths in the blocked scene, wide data](results/paths_blocked_wide.png)

### 7.6 Compute

One Slurm job runs all stages on one node with 4 NVIDIA H200 NVL GPUs and 128 cores.
`mujoco.rollout` steps all scenes of one process in C threads.
The sweep starts a run when its GPU has room in the memory plan.
`results/nvidia_smi.csv`, `results/cpu_mpstat.log` and `results/loadavg.log` hold the samples, every 5 s.

<!-- table:resources -->
| Resource (RL stage) | Measured |
|---|---|
| RL stage | 288 runs, 578,480,418 control steps in 6424 s: 90,051 control steps/s for the node |
| GPU 0 | utilization 95.8 % (mean); memory 66.5 GiB mean, 94.3 GiB peak, of 140.4 GiB |
| GPU 1 | utilization 99.0 % (mean); memory 60.2 GiB mean, 76.8 GiB peak, of 140.4 GiB |
| GPU 2 | utilization 94.9 % (mean); memory 59.0 GiB mean, 78.4 GiB peak, of 140.4 GiB |
| GPU 3 | utilization 98.4 % (mean); memory 62.3 GiB mean, 76.1 GiB peak, of 140.4 GiB |
| CPU, 128 cores | busy 43.4 % (mean), 50.6 % (peak); load average 117.7 (mean) |
<!-- /table:resources -->

## 8. What this means for RL post-training of VLAs

### 8.1 The true ceiling of noise steering is the chunk image

The ICLR 2027 survey says noise steering stays inside what the base policy already does.
Our two data sets sharpen that claim.
The real ceiling is the per-chunk image `Phi(s, [-b, b]^16)`, not the demonstrated trajectories.
With narrow data (0.05 m/s step noise), the image stays close to the demonstrated paths.
At `h = 0.55`, the `b = 1.5` noise oracle gets 0.0 %, and both noise RL methods get 0.0 %.
With wide data (0.6 m/s step noise), the same `b = 1.5` box spans far wider chunks.
Correlated noise choices then steer around the taller box where no demonstration ever passed.
`noise PPO` reaches 15.2 % mean (up to 48.6 % on one seed, 10 of 16 seeds above 1 %).
Every executed chunk of `noise PPO` stays inside `b = 1.5` (`0.0 %` above `e = 0.05`).
Base success alone hides this gap: both frozen bases score 0.0 % in the blocked scene.
An offline oracle or flow-inversion probe exposes steerability before spending RL compute.

### 8.2 A bounded residual wins on tight bases and fails on noisy bases

On the narrow base, `residual PPO` (`beta = 0.5`) escapes the noise box and solves the blocked scene at 96.3 %.
Its probe confirms that 99.9 % of executed chunks lie outside `b = 1.5` and 93.4 % lie outside `b = 3.0`.
Every successful episode (100.0 %) relies on out-of-image chunks.
On the wide base, the same residual bound collapses to 1.1 % (oracle 2.0 %, contact 79.4 %).
It also trails noise steering on the nominal wide scene (91.1 % against 99.5 % and 99.8 %).
A residual adds to a random base sample `a_base = Phi(s, w)`.
When `a_base` carries 0.6 m/s spread, `beta = 0.5` spends its budget canceling noise instead of steering.
Raising `beta` to 1.0 lifts the wide residual oracle from 2.0 % to 96.0 %.
Pair small residuals with low-variance or deterministic base actions, or scale `beta` above the base spread.

### 8.3 Feasibility does not guarantee exploration

The oracle separates action-space capacity from RL optimization.
In four blocked settings, the oracle reaches 41.5 % to 100.0 %:
- narrow residual `beta = 0.5`: 92.5 %
- narrow noise `b = 3.0`: 60.0 %
- wide noise `b = 1.5`: 41.5 %
- wide noise `b = 3.0`: 100.0 %

Yet `residual SAC`, `DSRL-SAC` and `DSRL-SAC, b = 3` all end at 0.0 % across all 16 seeds.
The trajectory plots (`paths_blocked_narrow.png`, `paths_blocked_wide.png`) show the cause.
With zero initial successes and a -0.5 contact penalty, SAC learns to brake in front of the box.
Four of five blocked SAC groups finish with 100.0 % time-out and 0.0 % contact.
Even in the nominal narrow scene, `DSRL-SAC` dips from 100 % near 0.4M steps to 1 % near 0.8M before recovering.
PPO climbs smoothly from the start and explores around the box.
Here SAC runs 7,640 to 8,184 updates over 2M steps (256 samples per transition against DSRL's 1,280).
When zero-shot success starts at 0 %, off-policy RL needs stronger exploration, higher UTD or flow-inversion targets.

### 8.4 Choosing an action space for VLA post-training

| Regime | Preferred action space | Evidence from job 26236608 |
|---|---|---|
| Goal lies inside base support | Noise steering (`DSRL-SAC` or `noise PPO`) | Nominal: 99.5 % to 100.0 % on both bases; black-box base access only |
| Goal lies outside support, tight base | Residual RL (`residual PPO`) | Narrow blocked: 96.3 % against 0.0 % for noise steering |
| Goal lies outside support, noisy base | Noise steering (`noise PPO`, larger `b`) or large residual (`beta >= 1.0`) | Wide blocked: `noise PPO` 15.2 % against `residual PPO` 1.1 % (`beta = 0.5`); `beta = 1.0` oracle 96.0 % |
| Zero initial success with contact penalty | On-policy PPO or inversion-guided targets before SAC | Blocked SAC: 0.0 % in all 5 groups despite 41.5 % to 100.0 % oracle |

### 8.5 Limits of this experiment

This benchmark uses a 2D state-based MuJoCo sphere (6D state, 16D chunk), not camera images on a multi-DOF arm.
SAC uses batch 8192 and 8 updates per 256-scene step (~8k total updates) for 4-GPU throughput.
A higher update-to-data ratio or different penalty scaling could change SAC exploration in the blocked scene.
Flow inversion appears in the offline oracle and support probe, not as an online RL bootstrap.

## 9. API/Interface

| Module | CLI or public entry point | Role |
|---|---|---|
| `env.py` | `NavBatch`, `geodesic`, `touching`, `box_distance` | Batched MuJoCo 3.5 scenes, contact test, geodesic progress reward |
| `expert.py` | `STYLES`, `expert_command`, `collect`, `chunks` | Scripted narrow and wide demonstration generator |
| `flow_policy.py` | `FlowConfig`, `FlowPolicy` (`phi`, `sample`, `invert`, `refine`), `train_base` | Flow-matching chunk policy, backward Euler inversion, box Adam refinement |
| `pretrain.py` | `python -m vla.flow_rl_steering.pretrain --style {narrow,wide} --out DIR` | Trains and freezes `base.pt`; writes `pretrain.json` |
| `oracle.py` | `python -m vla.flow_rl_steering.oracle --base FILE --out FILE` | Measures best-chunk feasibility over box half heights 0.25 to 0.60 |
| `steering.py` | `SteeredBatch`, `evaluate`, `EVAL_SEED` | Residual and noise adapters; paired deterministic evaluation |
| `ppo.py` | `PPOConfig`, `ActorCritic`, `gae`, `update` | Gaussian PPO with GAE and clipped objective |
| `sac.py` | `SACConfig`, `Actor`, `Critic`, `Replay`, `SAC`, `tanh_gaussian_log_prob` | Tanh-squashed SAC with LayerNorm critics and auto temperature |
| `run.py` | `python -m vla.flow_rl_steering.run --base FILE --method M --variant V --seed K --out FILE` | Runs one 2M-step RL seed; saves `.json`, `.pt` and TensorBoard events |
| `sweep.py` | `python -m vla.flow_rl_steering.sweep --group SPEC --seeds N --gpus G` | Schedules parallel RL processes across GPUs under a memory plan |
| `probe.py` | `python -m vla.flow_rl_steering.probe --run-dir DIR --out FILE` | Computes `e_b(s, a)` for executed chunks and saves seed-0 trajectories |
| `report.py` | `python -m vla.flow_rl_steering.report --root DIR --results DIR [--job-logs DIR] [--readme FILE]` | Writes `summary.json`, figures, scrubbed resource logs and README tables |
| `stats.py` | `wilson`, `bootstrap_mean` | 95 % Wilson and percentile bootstrap intervals |
| `tb.py` | `writer`, `gpu_memory_gib` | TensorBoard writer rooted at `$TENSORBOARD_ROOT/flow_rl_steering` |

## 10. Verification

### 10.1 Unit tests (`tests/`)

`pixi run --frozen python -m pytest vla/flow_rl_steering/tests -q` checks each algorithm against an independent computation.
All 24 tests pass (26.75 s on compute node in job 26236608; 88.73 s on login CPU).

| Test | Independent computation |
|---|---|
| Velocity servo of MuJoCo | the implicit Euler recurrence v' = (v + h k u)/(1 + h k), and the continuous solution |
| Contact test `touching` | MuJoCo collision detection (`mj_forward`, `ncon`) at 4000 random positions, both boxes |
| Batched `step_chunk` (one `mujoco.rollout` call) | single `mj_step` calls on one `MjData`, stopped at the first contact |
| Shaped reward | the sum of rewards telescopes to d_0 - d_T plus bonus minus penalty |
| `geodesic` | hand-computed paths, and a search over all orders of the box corners |
| Noise-free expert with clearance | succeeds in all 128 episodes |
| Wilson interval | `scipy.stats.binomtest(...).proportion_ci(method="wilson")` |
| Bootstrap interval | the normal approximation |
| Flow-matching batch | the interpolation and the target written out |
| Sampler Φ | `fundamentals.flow_matching.fields.euler` |
| Inversion and box refine | the round trip Φ(s, invert(a)) = a; the box holds |
| Adapters | Φ(s, 1.5 y) for noise; the bound β for the residual |
| GAE | the discounted sum of TD errors |
| PPO loss | the clip objective written out |
| Tanh-Gaussian log-probability | `torch.distributions.TransformedDistribution` in float64 |
| SAC target | the soft Bellman backup written out |

### 10.2 Full GPU run (Slurm job 26236608)

| Check | Measured result |
|---|---|
| Job outcome | Exit status 0 in 6,697 s (01:51:41) on 4 NVIDIA H200 NVL GPUs and 128 cores |
| RL completion | 288 of 288 runs exited 0 (144 narrow, 144 wide; 16 seeds per cell); 0 non-finite train metrics |
| TensorBoard | 290 non-empty event directories under `$IMV_DATA/tensorboard/flow_rl_steering` (2 pretrain + 288 RL) |
| Solver sanity (`probe.py`) | `DSRL-SAC` and `noise PPO` chunks give median `e = 0.000` and 0.0 % chunks above 0.05 at `b = 1.5` |
| Table parity | All 8 README tables match `results/summary.json` and raw job outputs |

## 11. Related lessons

| Lesson | Link |
|---|---|
| Flow matching from first principles | [`fundamentals/flow_matching/`](../../fundamentals/flow_matching/) |
| PPO and GRPO post-training of a VLA | [`vla/rl_post_training/`](../rl_post_training/) |
| Offline-to-online RL with a DSRL agent on OGBench | [`reinforcement_learning/offline_to_online/`](../../reinforcement_learning/offline_to_online/) |

## 12. Sources

| Source | Used for | Code |
|---|---|---|
| Wagenmaker et al., "Steering Your Diffusion Policy with Latent Space Reinforcement Learning" (DSRL), arXiv [2506.15799](https://arxiv.org/abs/2506.15799) | the latent-action MDP, the noise box, DSRL-SAC and its settings | `steering.py:64` (a = Φ(s, b y)); `run.py:31` (b = 1.5); `sac.py:125`, `sac.py:139`, `sac.py:145` |
| NVIDIA SRL, "Robot VLA/WAM research snapshot for ICLR 2027", section "RL for VLAs" ([page](https://research.nvidia.com/labs/srl/projects/vla-iclr-2027/#rl-for-vlas)) | the claim under test | |
| "Object-Centric Residual RL", arXiv [2606.18953](https://arxiv.org/abs/2606.18953) | the residual a = a_base ⊕ π_res(s), with a_base in the observation | `steering.py:52` (a_base), `steering.py:66` (bounded residual) |
| Flow Reversal Steering, arXiv [2606.13675](https://arxiv.org/abs/2606.13675); FlowDAgger, arXiv [2607.08877](https://arxiv.org/abs/2607.08877) | inversion of the flow, then a local refinement | `flow_policy.py:88` (`invert`), `flow_policy.py:99` (`refine`); `oracle.py:60`; `probe.py:56` |
| Lipman et al., "Flow Matching for Generative Modeling", arXiv [2210.02747](https://arxiv.org/abs/2210.02747) | the flow-matching loss | `flow_policy.py:146`, `flow_policy.py:147`, `flow_policy.py:164` (loss); `flow_policy.py:78` (Euler step) |
| Schulman et al., PPO, arXiv [1707.06347](https://arxiv.org/abs/1707.06347); GAE, arXiv [1506.02438](https://arxiv.org/abs/1506.02438) | PPO, GAE | `ppo.py:65` (TD error of GAE), `ppo.py:83` (clip loss via `ppo_loss`) |
| Haarnoja et al., SAC, arXiv [1801.01290](https://arxiv.org/abs/1801.01290), [1812.05905](https://arxiv.org/abs/1812.05905) | SAC, the tanh change of variables, the automatic temperature | `sac.py:65` (log-probability), `sac.py:125` (critic target), `sac.py:139` (actor), `sac.py:145` (temperature) |
| Wilson (1927); Efron and Tibshirani (1993) | the intervals | `stats.py:18` (Wilson), `stats.py:28` (bootstrap) |
| MuJoCo `rollout` module ([docs](https://mujoco.readthedocs.io/en/stable/python.html#rollout)) | batched stepping in C threads | `env.py:181`; contact test `env.py:78`; reward `env.py:210` |
