# Drone RL: PPO Flies the Skydio X2 Through Three Gates, then Learns Wind and Model Errors

A Skydio X2 quadrotor flies through three gates in MuJoCo.
A PPO policy sends collective thrust and body rates at 50 Hz.
Our rate controller and the X2 mixer turn them into four rotor thrusts at 250 Hz.
Stage A trains the policy on one track with the nominal model.
Stage B continues the training with random tracks, model errors, Dryden wind, latency and sensor noise.
A fixed held-out test of 256 episodes measures each policy and our own cascade PID baseline.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Vehicle | Skydio X2 of [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/526cc497b73413ecd990200b926be9357c6e6b26/skydio_x2), commit `526cc49`, Apache-2.0: 1.325 kg, four rotors with 0 to 13 N each |
| Course | Three gates of 1.1 m x 1.2 m and a finish plane; a fixed track and random tracks ([`../scene/course.py`](../scene/course.py)) |
| Simulator | MuJoCo 4.1.0 on the CPU; physics at 500 Hz, rate loop at 250 Hz, policy at 50 Hz |
| Action | Collective thrust and body rates (CTBR), as Kaufmann et al. 2022 and 2023 |
| Training | Our own PPO in PyTorch ([`ppo.py`](ppo.py)), CPU only; 9 runs at the same time on one 128-core node |
| Test | `heldout_v1` ([`evaluate.py`](evaluate.py)): 256 random rotated tracks with random conditions, seeds that training never uses |
| Shared data | 1,000,000 transitions for safe offline RL ([`DATASET.md`](DATASET.md)) |
| Exports | safetensors, ONNX (opset 17, batch 1 and dynamic batch), parity check, model card, Kaggle notebook |
| Results | [`results/summary.json`](results/summary.json), videos in [`results/videos/`](results/videos/) |

Results of Slurm job 26187208 (one node, 128 cores, 42 min 40 s). Each policy flew the 256 held-out episodes:

| Question | Answer |
|---|---|
| Does stage A alone fly the held-out test? | No. 5.2 % success (3 seeds, 95 % t interval 0.6 to 9.8 %). It finishes the fixed track of its training in 1.84 to 1.94 s. |
| Does stage B fix it? | Yes. A then B: 78.0 % [76.0, 80.0]. The PID baseline: 40.2 % [34.4, 46.3]. |
| Does stage A help stage B? | No. B from scratch with the same total steps: 85.9 % [79.2, 92.7]. Paired difference: -7.9 points [-11.2, -4.7]. |
| With equal steps in the stage B condition? | Still no: B from scratch at 50M steps gives 81.4 %; paired difference -3.4 points [-6.5, -0.1]. |
| Do the stage B policies still fly the fixed track? | No: 0 of 6 finish it. They hit the blue gate. Its 76-degree approach is outside all 20,000 random tracks we checked. |
| Do the ONNX and the PyTorch policy agree? | Yes: max action difference 1.1e-6, and the same outcome and end time in 256 of 256 episodes. |

### 1.2 Stage map

<p align="center">
  <img src="assets/flow_int-drone-rl-stages.png" alt="scene/course.py builds the X2 with 3 mocap gates and the front and chase cameras. x2_gate_env.py adds the CTBR action, the rate loop and the mixer, wind, model errors and noise. Three trainings start from the environment: pid_baseline.py (a cascade PID), PPO stage A (nominal model, fixed track) and PPO from scratch in the stage B conditions. PPO stage B continues stage A on random tracks and conditions. evaluate.py tests all four policies on heldout_v1, 256 episodes. dataset.py records 1M transitions with h from stage A and the PID. export.py writes stage B as safetensors and ONNX for the CPU notebook in kaggle/ and for the Hugging Face staging folder with the model card." width="840">
</p>

*Read from left to right: the environment trains three policies, stage A goes on to stage B. evaluate.py tests all four, dataset.py records stage A and the PID, export.py ships stage B.*

## 2. Terms

| Term | Meaning |
|---|---|
| W | World frame: z up, the course runs along -x |
| B | MuJoCo body frame of the X2. The nose points along -x_B. |
| F | Flight frame: forward-left-up, x_F = nose. R_BF = diag(-1, -1, 1). |
| CTBR | Collective thrust and body rates: the 4 action values |
| Stage A | Training with the nominal model on the fixed rotated track, no wind, no noise |
| Stage B | Training with random tracks, model errors, wind, latency and sensor noise |
| Arm | One training schedule: "A only", "A then B" or "B from scratch" |
| Held-out test | The 256 episodes of `heldout_v1` in `evaluate.py` |
| Success | All three gates in order, then the finish plane, without a crash |
| Crash | Contact with a gate or the floor, a gate plane crossed outside the opening, or the drone left the bounds |
| h | Signed distance (m) from the X2 collision geoms to the nearest gate or floor geom; h < 0 means contact |

## 3. Core Architecture

### 3.1 Frames and transforms

The Menagerie X2 nose points along body -x. Three facts show it:

| Fact | Source |
|---|---|
| The visual mesh carries `quat="0 0 1 1"`. A render from -x shows the gimbal lens. | `x2.xml:37`, our renders |
| The Menagerie `track` camera sits at x = -1 m and looks toward +x, at the nose. | `x2.xml:35` |
| AutonomousDroneMujoco also flies along -x: its yaw target is atan2(dy, dx) + 180 degrees. | `drone_control.py:163` at `8b1e8eb` |

The policy sees and commands everything in the flight frame F.

| Quantity | MuJoCo gives | We convert |
|---|---|---|
| Linear velocity of the free joint | `qvel[0:3]` in W | v_F = R_WF^T v_W |
| Angular velocity of the free joint | `qvel[3:6]` in B | omega_F = R_BF^T omega_B = (-wx, -wy, wz) |
| Orientation | quaternion W <- B | R_WF = R_WB R_BF |
| Gate corners | world points | (p_corner - p_drone) in F |

The test `test_observation_frames` checks that the first gate lies ahead (+x_F) at the start.

### 3.2 Control loop rates

<p align="center">
  <img src="assets/flow_int-drone-rl-rates.png" alt="The policy runs at 50 Hz and sends the action a_t (CTBR) to the latency buffer. The buffer passes a_(t - latency), with a latency of 0 to 40 ms, to the rate loop and mixer at 250 Hz. For 5 ticks, the rate loop computes tau = J K (omega_des - omega_gyro) + omega x J omega and sends 4 desaturated rotor thrust commands to MuJoCo, which runs 2 physics steps at 500 Hz with a first-order motor lag. Then MuJoCo returns a noisy observation to the policy." width="740">
</p>

*Read from left to right. The inner dashed arrow repeats 5 ticks of 2 physics steps; the outer dashed arrow returns the noisy observation to the policy.*

| Loop | Rate | Why |
|---|---|---|
| Physics | 500 Hz (dt 2 ms) | Motor lag of 10 to 40 ms needs several steps per time constant |
| Rate loop and mixer | 250 Hz | A flight controller runs the rate loop faster than the policy; Kaufmann et al. 2023 leave it to the flight controller |
| Policy | 50 Hz | A 2 x 128 MLP; one evaluation takes microseconds, the sensors set the limit on a real vehicle |

The mixer solves [F, tau_x, tau_y, tau_z] = A T for the four rotor thrusts T.
A has the rows 1, r_y, -r_x and c_i, with c_i = -+0.0201 from the actuator gear (`x2.xml:55-58`).
When a rotor saturates, the mixer keeps roll and pitch first, then the collective, and drops yaw last.
Plain clipping lifts the drone during a hard yaw command (`test_mixer_yaw_has_lowest_priority`).

### 3.3 Environment

| Part | Our choice | Source |
|---|---|---|
| Observation (46) | Position, velocity in F, R_WF, body rates, 4 corners of the next two gates in F, last action | Kaufmann et al. 2023, Methods: position, velocity, rotation matrix, next-gate corners, last action |
| Action (4) | c = clip(g (1 + 2 a0), 0, 3 g), omega_des = a[1:4] x (5, 5, 2.5) rad/s | CTBR: Kaufmann et al. 2022 (arXiv:2202.10796) |
| Reward | r = 3 (d_(t-1) - d_t) + 0.001 exp(-10 delta^4) - 0.002 \|omega_cmd\| - 0.001 \|Delta a\|^2 - 5 crash | Form of Kaufmann et al. 2023; the coefficients are ours |
| Episode | 15 s; a crash or the finish ends it | ours |
| Start | Start pose (0, 0, 1). In training, 25 % of the episodes start in front of a later gate. | Kaufmann et al. 2023 reset each agent at a random gate |

### 3.4 Disturbances

| Disturbance | Stage B range | Source |
|---|---|---|
| Mass | x 0.8 to 1.2 | Molchanov et al. 2019 (arXiv:1903.04628): about 20 % around nominal works best |
| Inertia | x 0.8 to 1.2 per axis | same |
| Thrust constant | x 0.9 to 1.1 per rotor | ours |
| Motor lag | first-order, tau 10 to 40 ms (nominal 20 ms) | RotorS `firefly.xacro:37-38`: 12.5 ms up, 25 ms down |
| Rotor drag | F = -m R D R^T v_rel, d_x, d_y 0.2 to 0.6 1/s | Faessler et al. 2018 (arXiv:1712.02402): 0.24 to 0.54 measured |
| Latency | 0 to 40 ms on the action | ours |
| Sensor noise | position 0.02 m, velocity 0.05 m/s, attitude 0.01 rad, gyro 0.02 rad/s | Molchanov et al. 2019 also add Gaussian sensor noise |
| Mean wind | 0 to 3 m/s, random horizontal direction | ours |
| Turbulence | Dryden, MIL-F-8785C low altitude, W20 0 to 15 kt ("light") | MathWorks "Dryden Wind Turbulence Model (Continuous)" |

The Dryden model in [`physics.py`](physics.py) uses an exact discrete update.
The u gust is a Gauss-Markov process. The v and w gusts come from critically damped second-order filters.
The test `test_dryden_stationary_std_and_u_correlation` checks the standard deviations and the u correlation.
MuJoCo adds the body drag through `opt.wind` with the air density of `x2.xml:4`.

### 3.5 Cascade PID baseline

[`pid_baseline.py`](pid_baseline.py) sees the same 46 observation values and sends the same CTBR action.

| Loop | Law |
|---|---|
| Guidance | Velocity field around the gate axis; an approach cone of 35 degrees; back off outside the cone |
| Velocity | PI with an integral clamp, plus gravity |
| Attitude | omega = -k e_R with e_R = vee(R_d^T R - R^T R_d) / 2 (Lee, Leok and McClamroch, arXiv:1003.2005, eq. 8) |

We tuned 11 gain settings on 128 development episodes (seed 123), apart from the held-out seeds.

### 3.6 PPO

| Setting | Value | Source |
|---|---|---|
| Network | actor and critic MLP 2 x 128, LeakyReLU 0.2 | Kaufmann et al. 2023 |
| Optimizer | Adam 3e-4, adaptive on KL (target 0.01) | Schulman et al. 2017; the KL rule is ours |
| Rollout | 16 vehicles x 64 steps per worker, one update stale (pipelined) | ours |
| PPO | clip 0.2, 4 epochs, 4 minibatches, gamma 0.99, GAE lambda 0.95 | arXiv:1707.06347, arXiv:1506.02438 |
| Time limit | bootstrap with gamma V(last observation) | ours |
| Observation normalization | running mean and variance, clip at 10 | ours |

Why our own PPO: each worker steps a batch of MuJoCo vehicles and holds a copy of the actor.
Thus one message of about 90 kB goes out and one rollout segment comes back per iteration.
A library PPO would step one Python environment per process.

## 4. Prerequisites

| Item | Value |
|---|---|
| Python environment | uv venv `$IMV_DATA/drone_mujoco/venv`, Python 3.12.16; pins in [`requirements.lock.txt`](requirements.lock.txt) |
| Menagerie | `third_party/mujoco_menagerie`, or `IMV_MENAGERIE` = a Menagerie root. The `skydio_x2` folder is the same as at `526cc49`. |
| Rendering | `MUJOCO_GL=egl` for the videos |
| Compute | One CPU node; 128 cores give the timings below. No GPU. |

## 5. Quickstart

Run all commands from the repository root.

```bash
# 1. Environment, one time
pixi exec uv venv --python 3.12 "$IMV_DATA/drone_mujoco/venv"
pixi exec uv pip install --python "$IMV_DATA/drone_mujoco/venv/bin/python" \
  --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple \
  --index-strategy unsafe-best-match -r integrations/drone_mujoco/rl/requirements.lock.txt
# 2. Tests (seconds)
PY="$IMV_DATA/drone_mujoco/venv/bin/python"
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl "$PY" -m pytest -q integrations/drone_mujoco/scene integrations/drone_mujoco/rl
# 3. The full experiment: 9 PPO runs, evaluation (about 43 min on 128 cores)
sbatch slurms/drone_rl.sh
```

Single steps, from the repository root:

```bash
PY="$IMV_DATA/drone_mujoco/venv/bin/python"
RUN="$IMV_DATA/drone_mujoco/runs/my_run"
export PYTHONNOUSERSITE=1 PYTHONPATH="$PWD" OMP_NUM_THREADS=1
# Stage A, then stage B from its checkpoint (20 workers each)
"$PY" -m integrations.drone_mujoco.rl.train --stage A --steps 50000000 --seed 0 --workers 20 --run-dir "$RUN/A_s0"
"$PY" -m integrations.drone_mujoco.rl.train --stage B --steps 50000000 --seed 0 --workers 20 \
  --init "$RUN/A_s0/final.pt" --run-dir "$RUN/AB_s0"
# Held-out test of the PID and of the stage-B policy
"$PY" -m integrations.drone_mujoco.rl.evaluate --policy pid --out "$RUN/eval/heldout_pid.json"
"$PY" -m integrations.drone_mujoco.rl.evaluate --policy "$RUN/AB_s0/final.pt" --out "$RUN/eval/heldout_AB_s0_final.json"
# Video: front and chase cameras in a crosswind of 3 m/s
MUJOCO_GL=egl "$PY" -m integrations.drone_mujoco.rl.video --policy "$RUN/AB_s0/final.pt" --out "$RUN/ab_crosswind.mp4"
```

## 6. Experiment

### 6.1 Design

We fixed the arms, the step budget and the test before the first evaluation of a trained policy.

| Arm | Training | Policy steps |
|---|---|---|
| A only | stage A for S_A + S_B | 100M |
| A then B | stage A for S_A, then stage B from that checkpoint for S_B | 50M + 50M |
| B from scratch | stage B conditions from random weights for S_A + S_B | 100M |
| PID baseline | no training; gains tuned on 128 development episodes | - |

S_A = S_B = 50M policy steps at 50 Hz. Each arm has the seeds 0, 1 and 2.
The test `heldout_v1` in [`evaluate.py`](evaluate.py) has 256 episodes. Each episode has its own random rotated track and its own condition.
The seeds of the tracks (10,000,000 + i) and the conditions (20,000,000 + i) are not training seeds.
A training track comes from a seed in [0, 2^31). It equals a test track with a probability of about 0.1 per run.
Every policy starts at the start pose and acts with the mean of its Gaussian.

Statistics, fixed in [`report.py`](report.py) before the first evaluation:

| Quantity | Interval |
|---|---|
| Rate of one policy (256 episodes) | 95 % Wilson |
| Mean of one policy (gates, lap time) | 95 % percentile bootstrap, 10,000 resamples |
| Arm (3 seeds) | 3-seed mean with a 95 % t interval (df 2); pooled Wilson interval of 768 episodes |
| Arm against arm | paired bootstrap over the 256 episodes: all policies meet the same tracks and conditions |

### 6.2 Held-out test

Source: [`results/summary.json`](results/summary.json), per-episode files in [`results/eval/`](results/eval/).

| Arm | Seeds | Success, mean [t 95 %] | Per seed (%) | Pooled successes [Wilson 95 %] | Crash, pooled [Wilson 95 %] | Gates passed [bootstrap 95 %] | Lap time, s [bootstrap 95 %] |
|---|---|---|---|---|---|---|---|
| PID baseline | - | 40.2 % | 40.2 | 103/256 [34.4, 46.3] | 59.8 % [53.7, 65.6] | 2.00 [1.86, 2.13] | 4.91 [4.71, 5.15] |
| A only, at 50M | 3 | 4.4 % [1.5, 7.4] | 4.7, 3.1, 5.5 | 34/768 [3.2, 6.1] | 95.6 % [93.9, 96.8] | 0.80 [0.73, 0.86] | 2.07 [1.97, 2.23] |
| A only, at 100M | 3 | 5.2 % [0.6, 9.8] | 3.1, 6.6, 5.9 | 40/768 [3.8, 7.0] | 94.8 % [93.0, 96.2] | 0.77 [0.71, 0.84] | 1.97 [1.91, 2.03] |
| A then B | 3 | 78.0 % [76.0, 80.0] | 78.9, 77.7, 77.3 | 599/768 [74.9, 80.8] | 22.0 % [19.2, 25.1] | 2.67 [2.61, 2.72] | 2.18 [2.17, 2.20] |
| B from scratch | 3 | 85.9 % [79.2, 92.7] | 84.4, 84.4, 89.1 | 660/768 [83.3, 88.2] | 14.1 % [11.8, 16.7] | 2.83 [2.80, 2.87] | 1.79 [1.77, 1.80] |
| B from scratch, at 50M (added) | 3 | 81.4 % [74.8, 88.0] | 80.5, 79.3, 84.4 | 625/768 [78.5, 84.0] | 18.6 % [16.0, 21.5] | 2.76 [2.72, 2.80] | 1.81 [1.80, 1.83] |

The row "B from scratch, at 50M" is a post-hoc addition. It uses the 50M checkpoints of the scratch runs and the same test.
This row compares the arms at the same number of steps in the stage B condition.
Almost every crash is a contact with a gate frame. Missed gates: 2 of 768 (A then B), 4 of 768 (B from scratch), 7 of 256 (PID).

| Paired difference of success (points) | Value [bootstrap 95 %] |
|---|---|
| A then B minus A only (100M) | +72.8 [+68.4, +77.1] |
| A then B minus B from scratch (100M) | -7.9 [-11.2, -4.7] |
| A then B minus B from scratch at 50M | -3.4 [-6.5, -0.1] |
| A then B minus PID | +37.8 [+31.2, +44.5] |
| B from scratch minus PID | +45.7 [+39.2, +52.2] |

Result: stage A did not help. A then B is worse than B from scratch at equal total steps, and also at equal stage B steps.
The training curves show the cost. A then B starts stage B at 14 to 18 % training success (first 20 updates).
It needs the full 50M steps to reach 72 to 75 %. B from scratch reaches 77 to 80 % in the same number of stage B steps.
A possible reason: the stage-A policy starts stage B with an action standard deviation of 0.18 to 0.38.
A new policy starts with 0.5 on all four actions. Source: the `std` field of each `train_log.jsonl`.

### 6.3 The fixed track of stage A

`nominal_fixed_v1`: the fixed rotated track, nominal dynamics, no wind, no noise. One deterministic episode per policy.

| Arm | Finished | Lap time (s) |
|---|---|---|
| PID baseline | 1 of 1 | 4.90 |
| A only, at 50M and at 100M | 6 of 6 | 1.84 to 1.94 |
| A then B | 0 of 3 | - (2 gates) |
| B from scratch, at 50M and at 100M | 0 of 6 | - (2 gates) |

[`fixed_track_check.py`](fixed_track_check.py) flies these episodes again and records the end state ([`results/fixed_track_check.json`](results/fixed_track_check.json)).

| Measurement | Value |
|---|---|
| Contact of the 6 final stage B policies | 5 x rotor 1 on the right post of the blue gate, 1 x rotor 3 on its top bar |
| Contact of the 3 scratch policies at 50M | 3 x rotor 1 on the right post of the blue gate |
| Position at the contact | 0.04 to 0.28 m before the gate plane, 0.24 to 0.90 m to the side of the centre |
| Speed and direction at the contact | 2.2 to 4.9 m/s; 51 to 90 degrees off the gate normal |
| Approach line green gate to blue gate, fixed track | 76.0 degrees off the blue normal |
| Same angle in 20,000 random rotated tracks | largest 74.5 degrees; 70 degrees or more in 0.25 % of the tracks |

The stage B policies fly to the blue gate from the side and touch the post.
The fixed track has a sharper approach than any random track that we checked.
AutonomousDroneMujoco fails at the same gate (section 10.1).

### 6.4 Success by condition

Pooled over the 3 seeds of each arm, with 95 % Wilson intervals (`success_by_mean_wind_ms`, `success_by_latency_s` in `summary.json`):

| Mean wind | PID | A then B | B from scratch |
|---|---|---|---|
| 0 to 1 m/s | 40/86: 47 % [36, 57] | 199/258: 77 % [72, 82] | 224/258: 87 % [82, 90] |
| 1 to 2 m/s | 31/91: 34 % [25, 44] | 236/273: 86 % [82, 90] | 256/273: 94 % [90, 96] |
| 2 to 3 m/s | 32/79: 41 % [30, 52] | 164/237: 69 % [63, 75] | 180/237: 76 % [70, 81] |

| Latency | PID | A then B | B from scratch |
|---|---|---|---|
| 0 to 20 ms | 62/143: 43 % [36, 52] | 328/429: 76 % [72, 80] | 366/429: 85 % [82, 88] |
| 20 to 40 ms | 41/113: 36 % [28, 45] | 271/339: 80 % [75, 84] | 294/339: 87 % [83, 90] |

The PPO policies lose success above 2 m/s of mean wind. Latency up to 40 ms shows no clear effect on them.
The pooled intervals ignore the seed-to-seed spread. Read them as a guide, not as a test.

### 6.5 Training curves

![Training success of the 9 runs](results/training_curves.png)

Each curve shows the training success in its own training condition, with random starts. Thus the curves of different arms do not compare directly; the held-out test does.

### 6.6 Compute

| Item | Value |
|---|---|
| Node | one CPU node, 128 cores (AMD EPYC 75F3), no GPU |
| Runs | 9 at the same time; 20 simulation workers each with 16 vehicles, one learner with 2 threads |
| Load | 6 runs (126 workers) at the start, 9 runs (180 workers) after 50M steps; load average up to 149 |
| Training wall time | 2522 s for 750M policy steps (7.5 billion physics steps) |
| Speed per run | 34,000 to 42,000 policy steps/s |
| Evaluation | 30 s for 13 policies on 2 tests |
| Job | 42 min 40 s with the unit tests |
| Why CPU | The network is tiny, and the simulation runs on the CPU. A GPU would idle. |

## 7. Offline dataset

[`dataset.py`](dataset.py) writes `$IMV_DATA/drone_mujoco/offline/x2_gates_mixed.hdf5`. [`DATASET.md`](DATASET.md) lists its fields and its content.

The safe offline RL lessons read this file. The PPO part comes from the first stage-A checkpoint (seed 0, 50M steps).

| Source | Share | Episodes | Finish | Contact | Missed gate | Out of bounds |
|---|---|---|---|---|---|---|
| PPO stage A, action noise sigma 0, 0.1, 0.2, 0.4 | 60 % | 14,406 | 2,007 | 11,460 | 559 | 0 |
| Cascade PID, sigma 0 and 0.2 | 20 % | 1,526 | 572 | 748 | 80 | 1 |
| Uniform random actions | 20 % | 3,911 | 14 | 231 | 627 | 2,915 |

| Check | Value |
|---|---|
| Transitions | 1,000,000 in 19,843 episodes |
| h < 0 exactly on the contact steps | 12,439 of 12,439 (`test_collected_transitions_are_consistent` checks it on new data) |
| Smallest h | -0.165 m |
| Build | 166 s with 8 processes; 356 MB with gzip |
| SHA-256 | `d10bcb0162daaf0bbc0850265d3ada987b4c7733d7435d8108794347f0db2023` |

The stage-A policy flies the nominal track well but crashes often in the stage B condition. Thus the PPO part holds many contacts.
The random episodes finish 14 times: 25 % of the episodes start in front of a later gate or the finish.

## 8. Exports

[`export.py`](export.py) writes the deployment files of one checkpoint. [`hf_stage.py`](hf_stage.py) adds the held-out results and a model card.

| File | Content |
|---|---|
| `model.safetensors` | actor weights, `obs_mean`, `obs_var`, `log_std` |
| `config.json` | observation layout, action meaning, loop rates, training settings |
| `policy.onnx` | opset 17, input `obs` (batch, 46), output `action` (batch, 4); normalization and clip inside the graph |
| `policy_b1.onnx` | the same graph with batch 1, for runtimes with static shapes |
| `io_spec.json` | names, shapes, dtypes and SHA-256 of both ONNX files |
| `parity.json` | max abs action difference against the PyTorch checkpoint |

The parity check uses 2048 observations. 90 % come from PID flights in the stage B condition; 10 % get added N(0, 3^2) noise.
It compares the PyTorch checkpoint with the deploy module, both ONNX files and a NumPy forward pass of `model.safetensors`.
The tolerance is 1e-4. We use the TorchScript ONNX exporter (`dynamo=False`); it writes opset 17 directly.

The staged policy is "A then B", seed 0 (`AB_s0/final.pt`, 100M policy steps in total).

| Check | Result |
|---|---|
| Max abs action difference to PyTorch | deploy module 1.1e-6, `policy.onnx` 1.1e-6, `policy_b1.onnx` 4.8e-7, NumPy 1.3e-6 |
| Held-out test with `policy.onnx` | 78.9 % [73.5, 83.5], the same as the PyTorch checkpoint |
| Episodes with the same outcome and end time as PyTorch | 256 of 256 |
| SHA-256 of `policy.onnx` | `04a2938706750ec3f091a736548041df6e72c41ced2e3531510fc46a0949ee52` |

`hf_stage.py` writes the Hugging Face folder `$IMV_DATA/hf_staging/x2-gate-ppo/` with a model card (Apache-2.0).

### 8.1 Kaggle notebook

[`kaggle/build_kaggle.py`](kaggle/build_kaggle.py) builds [`kaggle/notebooks/x2-gate-ppo-evaluate.ipynb`](kaggle/notebooks/x2-gate-ppo-evaluate.ipynb), as `vla/nemotron_vla/kaggle/` does.
The notebook writes the lesson files with `%%writefile` cells and installs the pinned packages with uv.
It downloads the Menagerie X2 at `526cc49`.
It gets the policy files from the Hub over HTTPS and checks the SHA-256 of each file against [`kaggle/reference/policy.json`](kaggle/reference/policy.json).
Then it runs the held-out test with `policy.onnx` on the CPU and compares each episode with [`kaggle/reference/heldout.json`](kaggle/reference/heldout.json).
At last, it records one crosswind video.

The notebook reads the policy from the Hub repository `anatolicvs/x2-gate-ppo`, or from a local folder in `X2_POLICY_DIR`.
[`kaggle/proof_local.sh`](kaggle/proof_local.sh) runs the notebook twice with `jupyter nbconvert --execute`. It reads the staged folder through `X2_POLICY_DIR`.

| Local run ([`kaggle/proof/proof.json`](kaggle/proof/proof.json)) | Wall time | Install | Held-out test | Same outcome as the reference | Renderer |
|---|---|---|---|---|---|
| user account | 62 s | 12.6 s | 5.8 s | 256/256 | EGL |
| `USER=root LOGNAME=root` | 58 s | 15.2 s | 4.4 s | 256/256 | EGL |

The second run sets only the environment variables of Kaggle; the process does not run with user id 0.

## 9. Videos

[`video.py`](video.py) records one flight on the fixed rotated track. The left half shows the front camera, the right half the chase camera.
The grey spheres mark the gate centres and the finish (MuJoCo sites).
Crosswind: a mean wind of 3 m/s along +y and Dryden turbulence with W20 = 15 kt. Calm: no wind.
Both scenarios use the nominal dynamics and the sensor noise of stage B.

Each video shows one episode. One episode gives no rate; the held-out test gives the rates.

| Video | Policy | Scenario | Outcome |
|---|---|---|---|
| [`pid_calm.mp4`](results/videos/pid_calm.mp4) | PID baseline | calm | finish, 3 gates, 4.90 s |
| [`pid_crosswind.mp4`](results/videos/pid_crosswind.mp4) | PID baseline | crosswind | contact after 2 gates, 4.28 s |
| [`stageA_s0_calm.mp4`](results/videos/stageA_s0_calm.mp4) | stage A, seed 0, 50M | calm | finish, 3 gates, 1.88 s |
| [`stageA_s0_crosswind.mp4`](results/videos/stageA_s0_crosswind.mp4) | stage A, seed 0, 50M | crosswind | contact after 1 gate, 0.92 s |
| [`stageB_s0_calm.mp4`](results/videos/stageB_s0_calm.mp4) | A then B, seed 0 | calm | contact at the blue gate after 2 gates, 1.76 s |
| [`stageB_s0_crosswind.mp4`](results/videos/stageB_s0_crosswind.mp4) | A then B, seed 0 | crosswind | finish, 3 gates, 2.40 s |

The stage B policy finishes the fixed track in the crosswind but not in calm air (section 6.3).
A JSON file next to each video holds the outcome and the scenario.

## 10. The three sources of this lesson

### 10.1 AutonomousDroneMujoco (dg7s, commit `8b1e8eb`, no license)

We ran the upstream course unchanged, 100 seeds per variant, MuJoCo 3.3.7.
We read its code and copied none of it.

| Track | Rotated gates | Wind | Full success (no contact) | Upstream assert |
|---|---|---|---|---|
| fixed | no | no | 100 % [96, 100] | 100 % |
| fixed | yes | no | 0 % [0, 4] | 100 % |
| fixed | no | yes | 81 % [72, 87] | 100 % |
| random | yes | yes | 76 % [67, 83] | 99 % |

The upstream assert checks only the distance to the finish. MuJoCo resolves the gate contacts, and the drone flies on.
Thus the assert reports 99 to 100 % in every variant.
The upstream PID aims at the gate centre and ignores the gate yaw.
On the fixed rotated track, rotor 1 hits the blue post in all 100 runs.
The upstream clone lacks the `assets/` folder; a link to the Menagerie X2 assets fixes it.
Our course takes the gate sizes and the fixed track from it (`scene.xml:23-42`, `drone_control.py:19-50`).
Our crash rule counts every contact.

### 10.2 MuJoCo-drones-gym (tau-intelligence, commit `664e736`, MIT)

| README claim | Our check |
|---|---|
| GPU-vectorized environments | `MJXVectorAviary.reset` fails at this commit |
| Dryden wind turbulence | first-order filters with fixed intensities; the wind wrapper gives a force of about 6e-6 N |
| Domain randomization | mass and inertia do not reach the MuJoCo model |
| Explicit dynamics (`DYN`) | quaternion convention mismatch: the axes swap |
| Gymnasium API | `check_env` passes on 4 environments; 41/41 tests pass |

We use none of its code. Our Dryden model, motor lag and domain randomization are our own.

### 10.3 The MuJoCo 3.1.1 models page

The page [mujoco.readthedocs.io/en/3.1.1/models.html](https://mujoco.readthedocs.io/en/3.1.1/models.html) is a gallery of MuJoCo Menagerie.
It is not a list of the `model/` folder of the mujoco repository.
MuJoCo 4.1.0 loads 22 of the 48 files of that folder at tag 3.1.1. The `<composite>` element is gone, and some plugins are missing.
The X2 of this lesson comes from Menagerie. Menagerie commit `9bac002` fixed the sign of the X2 yaw gear.

## 11. Lessons from development

| Setting | What happened | Fix |
|---|---|---|
| Reward with k_perc 0.02, k_prog 1 (dev run, 0.83M steps) | The policy hovered for the full 15 s: 0 % success, 0 % crash. The perception term paid 0.02 x 750 steps = 15, more than the progress of about 9. | k_perc 0.001 |
| k_perc 0.001, k_prog 1 (dev run, 2.6M steps) | Still mostly hover: episodes of 13.3 s, 6.2 % training success | k_prog 3 (section 3.3) |
| k_prog 2 against 3 (dev runs, 1.7M steps each) | Mean return 1.0 against 4.8; training success 6.7 % against 10.6 %. k_prog 3 reached 91 % training success at 6M steps. | k_prog 3 for all runs |
| Mixer with plain clipping | A large yaw command saturated two rotors. The clip raised the total thrust, and the PID drone climbed and crashed. | Desaturation with priorities (section 3.2) |
| PID that aims at the gate centre | Side approaches to rotated gates hit the posts, as in AutonomousDroneMujoco | Approach cone along the gate normal |
| Environment loop with control at 500 Hz | 410 to 576 microseconds per step | Rate loop at 250 Hz, two physics steps per tick, preallocated views: 180 to 250 microseconds |
| PPO update in series with the rollouts | The learner took 0.5 s per update and idled the workers | Pipelining: the workers collect with the weights of one update before |
| Fixed learning rate 3e-4 | Approximate KL of 0.03 to 0.05 per update | Adaptive learning rate on KL (target 0.01) |
| `check_env` of Gymnasium | The `info` dicts shared arrays between steps | Copies in `X2GateEnv` |
| A development script with a spawn pool and no `__main__` guard | Each worker ran the script again and started its own pool. The pool restarted workers without end. | The guard. Every pool of this lesson runs under `if __name__ == "__main__"`. |
| A unit test that moves the drone | The jump earned a progress reward, so `test_missed_gate_and_contact` failed. The physics was correct. | The test resets the progress distance after the move. |

### 11.1 Negative results of the experiment

| Result | Value | Section |
|---|---|---|
| Stage A alone does not transfer to the held-out test | 5.2 % [0.6, 9.8] success at 100M steps (3 seeds) | 6.2 |
| Stage A before stage B costs success | -7.9 points [-11.2, -4.7] against B from scratch at equal total steps; -3.4 [-6.5, -0.1] at equal stage B steps | 6.2 |
| The stage B policies lose the fixed track of stage A | 0 of 9 policies (3 A then B, 6 scratch) finish it; all hit the blue gate | 6.3 |
| Strong wind still hurts | A then B: 69 % [63, 75] at 2 to 3 m/s against 86 % [82, 90] at 1 to 2 m/s | 6.4 |
| The PID baseline fails more often than it finishes | 40.2 % [34.4, 46.3] success; 146 of 256 episodes end with a contact | 6.2 |

The comparison has 3 seeds per arm. The t intervals are wide: B from scratch spans 79.2 to 92.7 %.

## 12. Questions and short answers

| Question | Short answer from this lesson |
|---|---|
| Which frame does the policy see, and why? | The flight frame F. It is the same for every heading, so the policy needs no heading-specific weights. Section 3.1. |
| Where does MuJoCo give the angular velocity of a free joint? | In the body frame (`qvel[3:6]`). The linear velocity is in the world frame. |
| Why CTBR and not four rotor thrusts? | The rate loop hides the motor and the mixer. Kaufmann et al. 2022 report a better transfer with CTBR. |
| Why three loop rates? | The motor lag needs fast physics. The rate loop must be faster than the policy. The policy needs fresh sensors. Section 3.2. |
| What does 40 ms latency cost? | Two policy periods of delay. `test_latency_delays_the_response` shows the response shift. A then B: 76 % [72, 80] success with 0 to 20 ms, 80 % [75, 84] with 20 to 40 ms. PID: 43 % and 36 %. |
| What limits real time here? | The simulation: about 4,500 to 5,600 environment steps per second per core. The policy takes microseconds. |
| How do you report a success rate? | With its n and a 95 % Wilson interval; across seeds also with a t interval. Section 6. |

## 13. API/Interface

| Module | Entry point |
|---|---|
| [`../scene/course.py`](../scene/course.py) | `build_course(track, rotated, seed) -> MjModel`, `GATE_SPEC`, `FRONT_CAMERA`, `CHASE_CAMERA`, `gate_layout`, `set_gate_layout`, `project_points` |
| [`x2_gate_env.py`](x2_gate_env.py) | `X2GateEnv(EnvConfig)` (Gymnasium), `BatchX2GateEnv(n, cfg, seed)`, `stage_config(name)`, `eval_config(name)` |
| [`physics.py`](physics.py) | `X2Geometry.from_model`, `RateController`, `DrydenWind`, `dryden_params`, `rotor_drag_force` |
| [`pid_baseline.py`](pid_baseline.py) | `CascadePID(n).act(obs) -> action` |
| [`ppo.py`](ppo.py), [`train.py`](train.py) | `python -m integrations.drone_mujoco.rl.train --stage {A,B,scratch} --steps N --seed S` |
| [`evaluate.py`](evaluate.py) | `python -m integrations.drone_mujoco.rl.evaluate --policy {pid,FILE.pt,FILE.onnx} --protocol {heldout,nominal} --out FILE.json` |
| [`report.py`](report.py) | `python -m integrations.drone_mujoco.rl.report --eval RUN/eval --out results/summary.json [--plot PNG] [--copy-evals DIR]` |
| [`dataset.py`](dataset.py) | `python -m integrations.drone_mujoco.rl.dataset --ppo FILE.pt --out FILE.hdf5` |
| [`export.py`](export.py) | `python -m integrations.drone_mujoco.rl.export --ckpt FILE.pt --out DIR` |
| [`video.py`](video.py) | `python -m integrations.drone_mujoco.rl.video --policy FILE --out FILE.mp4 [--wind-ms 0 --w20-knots 0]` |
| [`fixed_track_check.py`](fixed_track_check.py) | `python -m integrations.drone_mujoco.rl.fixed_track_check --policy FILE... --out FILE.json` |
| [`hf_stage.py`](hf_stage.py) | `python -m integrations.drone_mujoco.rl.hf_stage --ckpt FILE.pt --summary results/summary.json --eval FILE.json --out DIR` |
| [`kaggle/build_kaggle.py`](kaggle/build_kaggle.py) | builds `kaggle/notebooks/x2-gate-ppo-evaluate.ipynb`; `--check`, `--pin-policy DIR`, `--reference FILE.json`, `--collect RUN...` |
| [`kaggle/proof_local.sh`](kaggle/proof_local.sh) | runs the notebook as the user and with `USER=root`; writes `kaggle/proof/proof.json` |

## 14. Verification

Run the checks from the repository root.

```bash
PY="$IMV_DATA/drone_mujoco/venv/bin/python"
# Unit tests: course, frames, mixer, Dryden, env, PID, dataset, export, report, Kaggle builder
env -u PYTHONPATH PYTHONNOUSERSITE=1 MUJOCO_GL=egl "$PY" -m pytest -q integrations/drone_mujoco/scene integrations/drone_mujoco/rl
# Lint
"$PY" -m ruff check integrations/drone_mujoco/scene integrations/drone_mujoco/rl
# The notebook matches the lesson files
.pixi/envs/pora/bin/python integrations/drone_mujoco/rl/kaggle/build_kaggle.py --check
```

Results on 2026-12-08:

| Check | Result |
|---|---|
| pytest, lesson venv, `MUJOCO_GL=egl` | 61 passed, 0 skipped |
| ruff | 0 findings |
| `build_kaggle.py --check` | the notebook is up to date |
| Unit tests at the start of Slurm job 26187208 | 1 failed, 47 passed: `test_missed_gate_and_contact` (a test bug, see section 11) |

## 15. Licenses

| Part | License |
|---|---|
| Code of this lesson | Apache-2.0 (this repository) |
| Skydio X2 model | Apache-2.0, MuJoCo Menagerie |
| AutonomousDroneMujoco | no license: read and run locally only; no code copied |
| MuJoCo-drones-gym | MIT; no code copied |
| Dataset, weights, videos | generated by this lesson |

## 16. Sources

| Source | Used for |
|---|---|
| Kaufmann et al. 2023, "Champion-level drone racing using deep reinforcement learning", Nature 620:982-987, doi 10.1038/s41586-023-06419-4 | observation, reward form, network, random gate resets |
| Kaufmann et al. 2022, "A Benchmark Comparison of Learned Control Policies for Agile Quadrotor Flight", ICRA, arXiv:2202.10796 | CTBR action |
| Molchanov et al. 2019, "Sim-to-(Multi)-Real: Transfer of Low-Level Robust Control Policies to Multiple Quadrotors", arXiv:1903.04628 | domain randomization ranges, motor lag, sensor noise |
| Faessler et al. 2018, "Differential Flatness of Quadrotor Dynamics Subject to Rotor Drag", arXiv:1712.02402 | rotor drag model and coefficients |
| Lee, Leok, McClamroch, "Control of Complex Maneuvers for a Quadrotor UAV using Geometric Methods on SE(3)", arXiv:1003.2005 | attitude error of the PID baseline |
| Schulman et al. 2017, arXiv:1707.06347; Schulman et al. 2015, arXiv:1506.02438 | PPO, GAE |
| MIL-F-8785C (1980); MathWorks, "Dryden Wind Turbulence Model (Continuous)" | Dryden turbulence |
| RotorS, ethz-asl/rotors_simulator `cd813b7`, `firefly.xacro:37-38` | motor time constants |
