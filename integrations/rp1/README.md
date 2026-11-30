# RoboParty RP1: model audit, training check and a GPU-to-CPU MuJoCo test (`integrations/rp1/`)

## Overview

RP1 is an open-source humanoid robot of RoboParty. Its files are in many repositories.
This directory answers three questions with code that runs on our Slurm cluster:

1. Are the robot model files correct, and does MuJoCo load them?
2. Do the policy files that RoboParty ships make the simulated robot walk?
3. Does the RoboParty training code run on this cluster without a container?

The answers are yes, with limits. The numbers are in [Verification](#verification).

| Question | Answer |
|---|---|
| 1 | Yes for the body. MuJoCo loads all 8 files. URDF and MJCF of the variant `hand` differ in 78 finger-joint values. |
| 2 | Yes for the 6 velocity policies, in a clean simulation. Three other policies did not run. |
| 3 | Yes, without 3 packages of the lock file. The Isaac Sim path did not run. |

The training code simulates with MuJoCo Warp inside Newton, on a GPU.
Our test runs the exported policy in CPU MuJoCo with the deploy control loop.
The result files call this test `sim2sim`. Both simulators are MuJoCo, so it is no test against a second physics engine.

The analysis of the full stack is in the digest [`third_party/_digests/rp1.md`](../../third_party/_digests/rp1.md).

Analogy (ours): the model file is the body and the policy file is the reflexes.
The deploy config is the nerve wiring between the two.
A policy that gets its inputs in the wrong order still gives numbers, but the robot falls.
Thus the test of our wiring is hard and simple: the robot must walk.

Everything in this directory is ours. We copied no code and no config block from a RoboParty repository.
Our code reads their files at run time.

| File set that we read | Where | License | Use |
|---|---|---|---|
| Model files (MJCF, URDF, STL) | [`third_party/rp1_description`](../../third_party/rp1_description), commit `7b7d807` | None. No LICENSE file, API license `null`. | Local evaluation only. |
| Deploy configs and ONNX policies | `roboparty_inference`, commit `fd7dfc9`, in the data directory | GPL-3.0 | Read at run time. Not copied. |
| Training code | `roboparty_train` `1d7fa2f`, `robolab` `5be2222`, `rsl_rl` `9fb0cc6`, Isaac Lab `v3.0.0` | `roboparty_train`: none. The other three: BSD-3-Clause. | Called as programs. |

The renders of the model files stay private, because the model files have no license.
These are `rp1_variants.png`, `rp1_rerun_viewer.png` and the 8 files `rp1_*_mjcf.png` and `rp1_*_urdf.png` in [`figures/`](figures).
The public copy of this repository leaves them out. The two reward plots in `figures/` are ours and stay in.

| File | Purpose |
|---|---|
| [`rp1_common.py`](rp1_common.py) | Paths, the four model variants, the deploy config reader, model loading, geometry helpers. |
| [`audit_models.py`](audit_models.py) | All checks on the 4 MJCF and 4 URDF files, the URDF against MJCF comparison, the renders. |
| [`policy_runner.py`](policy_runner.py) | The deploy control loop around an ONNX policy, in plain CPU MuJoCo. |
| [`eval_policy.py`](eval_policy.py) | Seeded episodes: falls, tracking error, torque use, velocity use, the layout table. |
| [`rerun_log.py`](rerun_log.py) | One Rerun recording: the URDF model moved by the states of one episode. |
| [`check_recording_view.py`](check_recording_view.py) | Draws the recording in the Rerun web Viewer with headless Chrome. |
| [`mjwarp_check.py`](mjwarp_check.py) | Steps the model in MuJoCo Warp on a GPU and compares it with CPU MuJoCo. |
| [`train_report.py`](train_report.py) | Reads the TensorBoard file of a training run. Says if the reward rises. |
| [`report_tables.py`](report_tables.py) | Prints the result files as Markdown tables. The tables below come from it. |
| [`install_env.sh`](install_env.sh), [`requirements.lock.txt`](requirements.lock.txt) | The Python environment and the `roboparty_inference` clone. |
| [`install_upstream_train.sh`](install_upstream_train.sh) | Isaac Lab 3.0.0 and `roboparty_train` without a container. |
| [`tests/`](tests) | 72 tests: models, runner, report, result files. |
| [`results/`](results), [`figures/`](figures) | The numbers and pictures of the Slurm jobs in Verification. |
| [`../../slurms/rp1_audit.sh`](../../slurms/rp1_audit.sh) | Tests, audit, policy evaluation, recording, MuJoCo Warp check. One GPU node, 3 minutes. |
| [`../../slurms/rp1_train.sh`](../../slurms/rp1_train.sh) | Upstream training, ONNX export, reward report, evaluation in CPU MuJoCo. One GPU node. |

What runs here, and what does not:

| Part | Status on 2026-11-29 | Evidence |
|---|---|---|
| The 8 model files in MuJoCo 4.0.1 | Runs. No invalid inertia, no absent mesh, no self-contact. | Slurm 26017571 |
| The 6 shipped velocity policies in plain MuJoCo | Runs. 0 falls in 240 episodes. | Slurm 26017571 |
| The model in MuJoCo Warp (pixi `gpusim`) | Runs. 4,096 worlds on one A100. | Slurm 26017571 |
| Upstream training `RP1-Flat` without a container | Runs after one change of the install command. The reward rises. | Slurm 26017044, 26017925 |
| ONNX export of the new checkpoint and our evaluation of it | Runs. | Slurm 26017044, 26017778 |
| Isaac Sim (PhysX) path of the training code | Not tried. Its 24 `isaacsim` wheels carry only the tag `manylinux_2_35`. | `roboparty_train/uv.lock` |
| Policies `interrupt`, `wave`, `ufo` | Not run. They need inputs that our runner does not build. | `eval_policy.py:NOT_EVALUATED` |
| A real RP1 | We have none. No code here drives hardware. | ours |

## Core Architecture

```mermaid
flowchart TD
  subgraph THEIRS["Files of RoboParty, read at run time"]
    DESC["rp1_description<br/>4 MJCF, 4 URDF, STL meshes"]
    CFG["roboparty_inference<br/>robots/NAME/configs/*.yaml"]
    ONNX["roboparty_inference<br/>robots/NAME/models/*.onnx"]
    TRAIN["roboparty_train + robolab<br/>task RP1-Flat"]
  end
  subgraph OURS["integrations/rp1 (ours)"]
    COMMON["rp1_common.py<br/>variants, config reader, loaders"]
    AUDIT["audit_models.py"]
    RUNNER["policy_runner.py<br/>Rp1Simulation"]
    EVAL["eval_policy.py"]
    RR["rerun_log.py"]
    WARP["mjwarp_check.py"]
    REPORT["train_report.py"]
  end
  DESC --> COMMON
  CFG --> COMMON
  COMMON --> AUDIT --> A1["results/model_audit.json<br/>figures/rp1_*.png"]
  COMMON --> RUNNER
  ONNX --> RUNNER --> EVAL --> E1["results/policy_eval.json"]
  EVAL --> TRACE["trace .npz"] --> RR --> RRD["rp1_24dof_walk.rrd"]
  COMMON --> WARP --> W1["results/mjwarp_check.json"]
  TRAIN --> JOB["slurms/rp1_train.sh<br/>train, export"] --> REPORT --> T1["results/train_proof.json"]
  JOB --> NEW["exported/policy.onnx"] --> EVAL
```

The control loop of `Rp1Simulation` follows the deploy node of `roboparty_inference`.
`I:` means `roboparty_inference/`. One loop pass is one control period.

| Step | What happens | Rule in the deploy code |
|---|---|---|
| 1 | Each `decimation` periods: build one frame from the robot state. | `I:src/obs_manager.cpp:190-246` |
| 2 | Clip the frame. Put it into the history of `frame_stack` frames. | `I:src/inference_node.cpp:487-489`, `35-62` |
| 3 | Run the ONNX file: history in, one number for each joint out. | `I:src/inference_node.cpp:513-515` |
| 4 | Joint target = default angle + scale x clipped output. | `I:src/inference_node.cpp:523-528` |
| 5 | Each period: low-pass the target with the factor `act_alpha`. | `I:src/inference_node.cpp:354-356` |
| 6 | Torque = `kp` x (target - angle) - `kd` x speed. Clip it to the motor limit. | Robot: the motor does this, `I:src/inference_node.cpp:358`. Here: `policy_runner.py`. |
| 7 | Step the physics one time. | ours |
| 8 | Fall rule: stop if the gravity z value in the base frame is above `gravity_z_upper`. | `I:src/obs_manager.cpp:203-207` |

Two timings exist. `deploy` reads the period, the decimation and `act_alpha` from the deploy config.
`train` uses the values of the training task: 5 ms physics, 4 steps for each policy step, no low-pass.
Source of the `train` values: `robolab/robolab/tasks/direct/base/base_config.py:257-259`.

## Prerequisites

| Item | Value |
|---|---|
| Cluster | Slurm, glibc 2.34. No container. |
| Tools | pixi (https://pixi.sh). pixi gives `uv`. |
| Site settings | Optional file `~/.config/imv/site.sh`, from the template `tools/site.example.sh`. It sets `IMV_DATA` and the Slurm values. |
| Model files | `third_party/rp1_description` at `7b7d807` (273 MB with its `.git`). |
| RP1 environment | `$IMV_DATA/rp1/venv`: Python 3.12, MuJoCo 4.0.1, ONNX Runtime 1.32.0, rerun-sdk 0.44.0. 1.5 GB. |
| pixi environments | `pora` runs the audit and 69 of the 72 tests. `gpusim` runs the MuJoCo Warp check. |
| Training environment (optional) | `$IMV_DATA/rp1/train_ws/roboparty_train/.venv`: torch 2.11.0, Isaac Lab 3.0.0, Newton 1.6.1, MuJoCo 3.12.0. 13 GB. |
| Browser check (optional) | `$IMV_DATA/web_viewer_check/venv` with Playwright, and a Chrome build for the option `--chrome` of `check_recording_view.py`. |
| GPU | A100, L40S, H100 or H200 for the renders (EGL), the MuJoCo Warp check and the training. The physics of the audit runs on CPU. |
| Internet | Only for the two install scripts. |

The scripts change no pixi file and no existing environment of the repository.

## Quickstart

Run each block from the repository root. Each block sets its own variables.
Install pixi (https://pixi.sh). `source tools/env.sh` loads your site file and sets `IMV_DATA`.
`tools/submit.sh` adds the partition, the GPU constraint and the log folder from your site file.
Plain `sbatch` works too with your own options, for example `sbatch -p gpu --gres=gpu:1 slurms/NAME.sh`.

Install one time, on a node with internet:

```bash
bash integrations/rp1/install_env.sh
```

Run the audit with a pixi environment, on any node:

```bash
source tools/env.sh
pixi run --frozen -e pora python integrations/rp1/audit_models.py \
    --out "$IMV_DATA/rp1/quick/model_audit.json"
pixi run --frozen -e pora python -m pytest integrations/rp1/tests -q -p no:cacheprovider
```

Evaluate one shipped policy and write the recording:

```bash
source tools/env.sh
PY=$IMV_DATA/rp1/venv/bin/python
REC=$IMV_DATA/rp1/recordings
$PY integrations/rp1/eval_policy.py --robot rp1_24dof --config default --episodes 20
$PY integrations/rp1/eval_policy.py --robot rp1_24dof --config default --episodes 2 --seconds 12 \
    --trace $REC/rp1_24dof_walk_trace.npz
$PY integrations/rp1/rerun_log.py --trace $REC/rp1_24dof_walk_trace.npz --out $REC/rp1_24dof_walk.rrd
```

View the recording from your laptop:

```bash
source tools/env.sh
PY=$IMV_DATA/rp1/venv/bin/python
$PY tools/serve_recordings.py "$IMV_DATA/rp1/recordings" --port 9100
# on the laptop: forward port 9100 with `ssh -L 9100:localhost:9100`
# then open http://localhost:9100/?rrd=rp1_24dof_walk.rrd
```

Run all checks in one Slurm job:

```bash
tools/submit.sh slurms/rp1_audit.sh
```

Install the upstream training code and run the proof run:

```bash
source tools/env.sh
bash integrations/rp1/install_upstream_train.sh
tools/submit.sh slurms/rp1_train.sh
# smoke test, 3 minutes. The report goes to the data directory, so the proof files here stay:
tools/submit.sh --export=ALL,NUM_ENVS=1024,MAX_ITERATIONS=20,REPORT_DIR=$IMV_DATA/rp1/quick slurms/rp1_train.sh
```

Print the tables of this page again from the result files:

```bash
source tools/env.sh
pixi run --frozen -e pora python integrations/rp1/report_tables.py variants policies train
```

## API/Interface

| Script | Main options | Output |
|---|---|---|
| `audit_models.py` | `--render` (needs `MUJOCO_GL=egl`), `--quick`, `--out FILE` | `results/model_audit.json`, `figures/rp1_VARIANT_FORMAT.png`, `figures/rp1_variants.png` |
| `eval_policy.py` | `--all`, or `--robot`, `--config`, `--policy FILE`, `--timing deploy\|train`, `--episodes`, `--seconds`, `--seed0`, `--trace FILE` | `results/policy_eval.json` (`--all`), or `--out FILE` |
| `rerun_log.py` | `--trace FILE`, `--out FILE` | One `.rrd` file |
| `check_recording_view.py` | `RECORDING`, `--shot PNG`, `--flags egl\|software`, `--wait` | Two PNG files of the browser window |
| `mjwarp_check.py` | `--variant`, `--nworld`, `--steps`, `--out FILE` | One JSON line, exit status 0 if the states agree |
| `train_report.py` | `--run DIR`, `--job`, `--task`, `--num-envs` | `results/train_proof.json`, `figures/rp1_train_reward.png` |
| `report_tables.py` | Table names: `variants`, `checks`, `joints`, `joints24`, `urdf_mjcf`, `policies`, `layout`, `layout28`, `train`, `train_sim2sim`, `train_full`, `train_full_sim2sim`, `paired` | Markdown on stdout |

Environment variables of all scripts:

| Variable | Default | Meaning |
|---|---|---|
| `RP1_ROOT` | `$IMV_DATA/rp1` | Root of the environment, the clones, the runs and the recordings. |
| `RP1_DESCRIPTION_DIR` | `third_party/rp1_description` | The model files. |
| `RP1_INFERENCE_DIR` | `$RP1_ROOT/clones/roboparty_inference` | The deploy configs and the ONNX files. |
| `RP1_FIGURES_DIR` | `integrations/rp1/figures` | Target of the renders. |

Python interface:

| Name | What it gives |
|---|---|
| `rp1_common.VARIANTS` | The 4 variants: `24dof`, `28dof`, `hand_fixed`, `hand`. Each has an MJCF path, a URDF path and a deploy directory. |
| `rp1_common.load_mjcf(variant, floor)` | The MJCF model as it is, plus our floor plane. |
| `rp1_common.load_urdf_floating(variant, floor)` | The URDF model with a free base, visual meshes, motors and armature. The file does not change. |
| `rp1_common.load_deploy_config(robot, name)` | `DeployConfig`: layout, frame count, period, decimation, gains, default pose, command range. |
| `rp1_common.joint_map(model)` | Names and addresses of the driven body joints, in the order of the deploy config. |
| `policy_runner.ObservationStack` | The frame history in the order `obs_major` or `frame_major`. `layout_table()` gives the index of each block. |
| `policy_runner.OnnxPolicy(path, obs_size, action_size)` | ONNX Runtime session on one thread. It refuses a file with other sizes. |
| `policy_runner.Rp1Simulation(variant, cfg, policy, timing)` | `reset()`, `set_command()`, `step()`. One `step()` is one policy period. |
| `audit_models.stand_test(model, joints, cfg, seconds, gain_scale)` | Stand time, base drift, largest torque ratio. |

Input of the policy `rp1_24dof/models/policy.onnx`: 243 numbers. Output: 24 numbers, one for each joint.
The layout is `obs_major`: each field holds its 3 frames, oldest first.
The config line is `I:robots/rp1_24dof/configs/default.yaml:5`. The 28-DoF policy has 279 inputs in the same order.

| Input index | Field | Frames | Size of one frame | Content | Source |
|---|---|---|---|---|---|
| 0 to 8 | `ang_vel` | 3 | 3 | Base angular velocity in the base frame [rad/s] | `I:src/obs_manager.cpp:190-195` |
| 9 to 17 | `gravity_b` | 3 | 3 | Gravity direction in the base frame, length 1 | `I:src/obs_manager.cpp:197-211` |
| 18 to 26 | `cmd_vel` | 3 | 3 | Command: forward speed, side speed, yaw rate | `I:src/obs_manager.cpp:213-218` |
| 27 to 98 | `dof_pos` | 3 | 24 | Joint angle minus default angle [rad] | `I:src/obs_manager.cpp:220-224` |
| 99 to 170 | `dof_vel` | 3 | 24 | Joint speed [rad/s] | `I:src/obs_manager.cpp:234-239` |
| 171 to 242 | `last_action` | 3 | 24 | The last policy output, after the clip | `I:src/obs_manager.cpp:241-246` |

| Output index | Joint group | Count |
|---|---|---|
| 0 to 5 | Left leg: hip pitch, hip roll, hip yaw, knee, ankle pitch, ankle roll | 6 |
| 6 to 11 | Right leg, same order | 6 |
| 12 to 13 | Waist roll, waist yaw | 2 |
| 14 to 18 | Left arm: shoulder pitch, shoulder roll, shoulder yaw, elbow, wrist | 5 |
| 19 to 23 | Right arm, same order | 5 |

The joint order is the order of the motors in `mjcf/robot_24dof.xml`. The config maps it with `usd2urdf`, which is the identity here.
The values of scale, default pose and gains stay in the config file.
`results/policy_eval.json` gives the line of each key (`layout.config_lines`).

## Verification

All rows: 2026-11-28 and 2026-11-29, unless a row names another date. Our Slurm cluster, glibc 2.34, no container.
Audit run: Slurm 26017571 on `node-037b` (AMD EPYC 75F3, NVIDIA A100 40 GB), 2 min 51 s, exit code 0.
Command: `tools/submit.sh slurms/rp1_audit.sh`. Evidence: the log of Slurm job 26017571.
Training run: Slurm 26017044 on the same GPU node (NVIDIA A100 40 GB), 23 min 54 s, exit code 0.
Command: `tools/submit.sh --export=ALL,SIM2SIM=0 slurms/rp1_train.sh`. Step 5 ran after the job, on another node.

| Check | Command | Result |
|---|---|---|
| Tests, RP1 environment | Step 1 of `slurms/rp1_audit.sh` | 67 passed. The suite had 67 tests then. On 2026-11-30 all 72 tests passed. |
| Tests, pixi `pora` | `pixi run --frozen -e pora python -m pytest integrations/rp1/tests -q` | 2026-11-30: 69 passed, 3 skipped (no ONNX Runtime in `pora`) |
| Model audit | Step 2 | 8 of 8 files load. 0 invalid inertia values. 0 absent meshes. 0 self-contacts at two poses. |
| URDF against MJCF | Step 2 | 0 value differences for `24dof`, `28dof`, `hand_fixed`. 78 for `hand`, all in finger joints. Body positions agree to 0.000001 mm. |
| Shipped policies | Step 3 | 6 policies x 2 timings x 20 episodes of 10 s: 0 falls of 240. |
| Recording | Step 4 | `rerun rrd verify`: 1 file verified without error. 39.2 MB, 600 steps, 12 s. |
| Recording in a browser | Step 4, `check_recording_view.py` | Chrome 155 with WebGL2 on the A100 drew the robot, the path and both plots. No error mark. |
| MuJoCo Warp | Step 5, pixi `gpusim` | 4,096 worlds, 656,485 world steps per second. Largest joint position (`qpos`) difference to CPU MuJoCo after 20 steps: 1.1e-7. |
| Upstream install | `bash integrations/rp1/install_upstream_train.sh` | 17 `RP` tasks listed, 8 of them `RP1-`. |
| Upstream training | `slurms/rp1_train.sh`, Slurm 26017044 | 600 PPO iterations, 4,096 worlds, 1,367 s. Mean reward: first tenth -4.72, last tenth 3.94. |
| ONNX export | Step 3 of `slurms/rp1_train.sh` | `policy.onnx` with 243 inputs and 24 outputs, written by the upstream play script. |
| New policy in plain MuJoCo | Step 5 of `slurms/rp1_train.sh` | 0 falls in 20 episodes. Forward speed error 0.18 m/s. It turns on the spot. It does not track speed commands: its mean forward and side speeds stay below 0.1 m/s. For a forward command of 0.6 m/s it moves 0.02 m in 10 s (seed 1001). |
| Whole training script | Slurm 26017778, 1,024 worlds, 20 iterations | All 5 steps ran in 2 min 02 s. The policy of 20 iterations fell in 20 of 20 episodes, as expected. |
| Full training run | Slurm 26017925, 4,096 worlds, 9,001 iterations | 18,913 s on one A100. Mean reward: first tenth 1.95, last tenth 26.21. |
| Full-run policy in plain MuJoCo | Step 5 of the same job | 0 falls in 20 episodes. Forward speed error 0.034 m/s, worst episode 0.183 m/s. Shipped policy: 0.022 and 0.038 m/s. Our policy tracks speed worse. With 20 episodes, the paired interval of the mean difference includes zero (table below). |

The proof run of 600 iterations is "training path verified". It is not a trained policy.
The full run has the upstream length of 9,001 iterations (`robolab/robolab/tasks/direct/base/agents/rp1_agent_cfg.py:20`).
It took 5 h 15 min on one A100. Its policy tracks speed worse than the shipped policy.
Mean forward speed error: 0.034 against 0.022 m/s. Worst episode: 0.183 against 0.038 m/s.
With 20 episodes, the paired 95 % interval of the difference still includes zero: -0.007 to +0.031 m/s.

Paired test on the same 20 seeded commands. Difference of the mean velocity error, with a 95 % t interval.
Command: `pixi run --frozen -e pora python integrations/rp1/report_tables.py paired`.

| Axis | Full run minus shipped policy | Full run minus proof run |
|---|---|---|
| Forward speed vx [m/s] | +0.012 (-0.007 to +0.031), worse in 12 of 20 | -0.146 (-0.224 to -0.067), worse in 4 of 20 |
| Side speed vy [m/s] | +0.005 (-0.007 to +0.018), worse in 13 of 20 | -0.078 (-0.127 to -0.029), worse in 4 of 20 |
| Yaw rate [rad/s] | +0.000 (-0.009 to +0.009), worse in 9 of 20 | -0.013 (-0.045 to +0.018), worse in 7 of 20 |

One difference shows in single episodes. For a slow backward command (vx = -0.18 m/s, seed 1019) our policy stands still.
It moves 0.07 m in 10 s. The shipped policy walks back 1.94 m. We trained with one seed only. We did not run a second training seed.

![Reward, episode length and two reward terms of the full run of 9,001 iterations.](figures/rp1_train_reward_9001.png)

### Models

Source: `results/model_audit.json`. Printed with `report_tables.py variants`.
PD law of the stand test: `tau = clip(kp * (q_default - q) - kd * qd, -tau_max, tau_max)`, one time for each physics step.
"Deploy gains": `kp` and `kd` of the deploy config. "Stiff gains" (ours): `kp` times 8, `kd` times the square root of 8.

| File | nq | nv | nu | Bodies | Hinge joints | Motors + position actuators | Mass [kg] | Height [m] | Stand, deploy gains [s] | Stand, stiff gains [s] | Drift, stiff gains [mm] | Time step [ms] | Steps/s, 1 core | Real-time factor |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `mjcf/robot_24dof.xml` | 31 | 30 | 24 | 25 | 24 | 24 + 0 | 39.11 | 1.321 | 1.40 | 20 | 28 | 5 | 20,918 | 105 |
| `urdf/rp1_24dof.urdf` | 31 | 30 | 24 | 25 | 24 | 24 + 0 | 39.11 | 1.321 | 1.40 | 20 | 27 | 2 | 18,526 | 37 |
| `mjcf/robot.xml` | 35 | 34 | 28 | 29 | 28 | 28 + 0 | 40.73 | 1.321 | 1.44 | 20 | 29 | 5 | 18,441 | 92 |
| `urdf/rp1.urdf` | 35 | 34 | 28 | 29 | 28 | 28 + 0 | 40.73 | 1.321 | 1.44 | 20 | 29 | 2 | 16,477 | 33 |
| `mjcf/robot_hand_fixed.xml` | 35 | 34 | 28 | 63 | 28 | 28 + 0 | 41.35 | 1.321 | 1.43 | 20 | 31 | 5 | 15,925 | 80 |
| `urdf/rp1_hand_fixed.urdf` | 35 | 34 | 28 | 63 | 28 | 28 + 0 | 41.35 | 1.321 | 1.43 | 20 | 31 | 2 | 13,954 | 28 |
| `mjcf/robot_hand.xml` | 57 | 56 | 40 | 63 | 50 | 28 + 12 | 41.35 | 1.321 | 1.43 | 20 | 31 | 5 | 11,165 | 56 |
| `urdf/rp1_hand.urdf` | 57 | 56 | 28 | 63 | 50 | 28 + 0 | 41.35 | 1.321 | 1.43 | 20 | 31 | 2 | 6,811 | 14 |

![The four variants, MJCF above and URDF below. Each panel: visual geoms left, collision geoms right.](figures/rp1_variants.png)

What the table shows:

- The robot falls after 1.4 s under the deploy gains alone. This is no model error.
  Gravity pulls a standing body over with `m g h` = 237 N m for each radian of lean (24-DoF model).
  The two ankle pitch joints push back with 2 x 25 = 50 N m for each radian. The policy must balance the robot.
- With stiff gains the robot stands for the full 20 s. The base moves 27 to 31 mm and tilts 4.4 degrees at most.
- With the shipped policy and a zero command the robot stands 10 s and moves 7 mm (episode seed 1000).
- The height is 1.321 m. The product page says 1.35 m.
- The mass of the 24-DoF model is 39.11 kg. The product page says "about 39 kg".
- The URDF files use a 2 ms time step in MuJoCo, the MJCF files 5 ms. Compare the steps for each second, not the factor.

URDF against MJCF. Printed with `report_tables.py urdf_mjcf`:

| Variant | URDF moving joints | MJCF hinge joints | Mass, URDF XML [kg] | Mass, MJCF [kg] | Mass, URDF as MuJoCo loads it [kg] | Value mismatches | Largest body position difference [mm] | URDF collision geoms | MJCF collision geoms |
|---|---|---|---|---|---|---|---|---|---|
| 24dof | 24 | 24 | 39.109 | 39.109 | 35.814 | 0 | 0.000000 | 14 cylinder, 22 mesh | 41 capsule |
| 28dof | 28 | 28 | 40.726 | 40.726 | 37.431 | 0 | 0.000000 | 14 cylinder, 26 mesh | 45 capsule |
| hand_fixed | 28 | 28 | 41.354 | 41.354 | 38.059 | 0 | 0.000001 | 22 cylinder, 58 mesh, 16 sphere | 85 capsule |
| hand | 50 | 50 | 41.354 | 41.354 | 38.059 | 78 | 0.000001 | 22 cylinder, 58 mesh, 16 sphere | 85 capsule |

Three differences are no value mismatch, but they change a simulation:

| Difference | URDF | MJCF | Effect |
|---|---|---|---|
| Collision shapes | Meshes, cylinders and spheres | Capsules only | The URDF model is slower, and its contact points differ. |
| Joint speed limit | 13.6, 15.7 or 16.2 rad/s for each body joint | None | A MuJoCo simulation of the MJCF file has no speed limit. |
| MuJoCo default load of the URDF | Fixed base, no actuator, armature 0, base mass absent | Free base, motors, armature from 0.003 to 0.029 | Use `load_urdf_floating`, or use the MJCF file. |

The README of the hub names variants with 24, 28, 30 and 42 DoF (`third_party/RP1/README.md:85`).
`rp1_description` at `7b7d807` has files for 24 and 28 body joints, and for 28 body joints with two hands.
The hand file has 50 hinge joints and 40 actuators. No file has the 2 head joints of the 30 and 42 DoF robots.

### Shipped policies

Source: `results/policy_eval.json`. Printed with `report_tables.py policies`.
Each episode: flat floor, friction 1.0, no pushes, joint noise of 0.05 rad at the start, a random yaw.
The first 8 commands are the limits of the command range. The other 12 are random inside the range.
The errors are means over the last 8 s of each episode: |mean speed - command|.

| Policy file | Model | Timing | Episodes | Falls | Error vx [m/s] | Error vy [m/s] | Error yaw rate [rad/s] | Worst episode (vx / vy / yaw rate) | Largest torque / limit | Steps with a saturated motor [%] | Largest joint speed / limit | Policy call [ms] |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `rp1_24dof/models/policy.onnx` | 24dof | deploy: 2 ms x 10, alpha 0.33 | 20 | 0 | 0.022 | 0.033 | 0.025 | 0.038 / 0.084 / 0.190 | 0.57 | 0.00 | 0.43 | 0.034 |
| `rp1_24dof/models/policy.onnx` | 24dof | train: 5 ms x 4, alpha 1 | 20 | 0 | 0.023 | 0.031 | 0.022 | 0.038 / 0.086 / 0.195 | 0.58 | 0.00 | 0.49 | 0.033 |
| `rp1_24dof/models/policy_rough.onnx` | 24dof | deploy: 2 ms x 10, alpha 0.33 | 20 | 0 | 0.033 | 0.045 | 0.026 | 0.098 / 0.115 / 0.217 | 0.86 | 0.00 | 0.40 | 0.034 |
| `rp1_24dof/models/policy_rough.onnx` | 24dof | train: 5 ms x 4, alpha 1 | 20 | 0 | 0.034 | 0.045 | 0.023 | 0.108 / 0.111 / 0.217 | 0.84 | 0.00 | 0.43 | 0.033 |
| `rp1_24dof/models/policy_amp.onnx` | 24dof | deploy: 2 ms x 10, alpha 0.33 | 20 | 0 | 0.072 | 0.100 | 0.065 | 0.500 / 0.501 / 0.333 | 0.98 | 0.00 | 0.83 | 0.055 |
| `rp1_24dof/models/policy_amp.onnx` | 24dof | train: 5 ms x 4, alpha 1 | 20 | 0 | 0.071 | 0.101 | 0.066 | 0.500 / 0.501 / 0.333 | 0.97 | 0.00 | 0.86 | 0.055 |
| `rp1_24dof/models/policy_soft.onnx` | 24dof | deploy: 2 ms x 10, alpha 0.33 | 20 | 0 | 0.058 | 0.040 | 0.036 | 0.237 / 0.104 / 0.287 | 0.92 | 0.00 | 0.75 | 0.122 |
| `rp1_24dof/models/policy_soft.onnx` | 24dof | train: 5 ms x 4, alpha 1 | 20 | 0 | 0.060 | 0.036 | 0.036 | 0.238 / 0.104 / 0.288 | 0.90 | 0.00 | 0.79 | 0.122 |
| `rp1/models/policy.onnx` | 28dof | deploy: 4 ms x 5, alpha 1 | 20 | 0 | 0.029 | 0.036 | 0.019 | 0.183 / 0.087 / 0.218 | 0.66 | 0.00 | 0.43 | 0.035 |
| `rp1/models/policy.onnx` | 28dof | train: 5 ms x 4, alpha 1 | 20 | 0 | 0.029 | 0.036 | 0.020 | 0.183 / 0.087 / 0.218 | 0.66 | 0.00 | 0.46 | 0.035 |
| `rp1/models/policy_rough.onnx` | 28dof | deploy: 4 ms x 5, alpha 1 | 20 | 0 | 0.032 | 0.040 | 0.016 | 0.088 / 0.118 / 0.191 | 0.81 | 0.00 | 0.46 | 0.035 |
| `rp1/models/policy_rough.onnx` | 28dof | train: 5 ms x 4, alpha 1 | 20 | 0 | 0.032 | 0.040 | 0.016 | 0.090 / 0.118 / 0.191 | 0.81 | 0.00 | 0.53 | 0.035 |

What the table shows:

- No policy fell. The largest torque stayed below the motor limit in all 240 episodes.
- The timing changes little: the largest change of a mean error is 0.004 m/s.
- `policy_amp.onnx` did not move for a pure backward command and for the two pure side commands. Its worst error is thus 0.50 m/s.
- Some policies stand still for a small command. `policy.onnx`, seed 1015: the command was 0.23 rad/s, the robot turned at 0.04 rad/s.
- This is a clean simulation. It says nothing about pushes, slopes or a real robot.

![Left: the recording in the Rerun web Viewer at 12 s. Right: forward speed against the command, and the largest torque ratio.](figures/rp1_rerun_viewer.png)

### Training check

Source: `results/train_proof.json` and `results/train_proof_sim2sim.json`. Printed with `report_tables.py train train_sim2sim`.

| Series | TensorBoard tag | Samples | Mean of first tenth | Mean of last tenth | Min | Max |
|---|---|---|---|---|---|---|
| mean_reward | Train/mean_reward | 600 | -4.723 | 3.943 | -6.761 | 5.905 |
| mean_episode_length | Train/mean_episode_length | 600 | 15.43 | 627.1 | 3.74 | 738.8 |
| track_lin_vel_xy_exp | Episode_Reward/track_lin_vel_xy_exp | 600 | 0.004577 | 0.3028 | 0.001469 | 0.3521 |
| track_ang_vel_z_exp | Episode_Reward/track_ang_vel_z_exp | 600 | 0.003316 | 0.3266 | 0.000828 | 0.37 |
| termination_penalty | Episode_Reward/termination_penalty | 600 | -0.2 | -0.1001 | -0.2 | -0.07724 |
| action_std | Policy/mean_std | 600 | 0.8111 | 0.4624 | 0.459 | 1.002 |
| steps_per_second | Perf/total_fps | 600 | 4.412e+04 | 4.572e+04 | 1.49e+04 | 4.681e+04 |

![Reward and episode length of the proof run, Slurm 26017044.](figures/rp1_train_reward.png)

| Policy | Iterations | Falls in 20 episodes | Forward speed error [m/s] |
|---|---|---|---|
| Ours, smoke run (Slurm 26017778) | 20 | 20 | no episode reached the end |
| Ours, proof run (Slurm 26017044) | 600 | 0 | 0.180 |
| Shipped `rp1_24dof/models/policy.onnx` | not stated | 0 | 0.022 |

How the install differs from the upstream README:

| Step | Upstream command | Here |
|---|---|---|
| Environment | `uv sync --locked` | Stops: `omniverseclient` has only a `manylinux_2_35` wheel. |
| Environment, changed | none | `uv sync --locked --no-install-package omniverseclient --no-install-package ovstage --no-install-package usd-optimize` |
| Check | `isaaclab list_envs --keyword RP` | Works. 17 tasks. |
| Train | `python robolab/scripts/rsl_rl/train.py --task=RP1-Flat --viz=none --logger=tensorboard --num_envs=4096` | Works on an A100 node. |

The install log is `${IMV_LOGS:-logs}/rp1_isaaclab_native_probe.log`.

### Limits and what we did not test

| Item | State |
|---|---|
| A second training seed of the full run | Not run. One full run of `RP1-Flat` with seed 1. |
| Tasks `RP1-Rough`, `RP1-AMP`, `RP1-BeyondMimic`, `RP1-Parkour`, `RP1-Interrupt` | Listed by the program. Not run. We do not know if they need one of the three absent packages. |
| Pushes, slopes, friction changes in the evaluation | Not tested. |
| DC motor limit of the training (torque falls with speed) | Not in our runner. We clip at the peak torque. Source: `robolab/robolab/assets/robots/roboparty_actuators.py:83-89`. |
| Action delay of 0 to 10 ms of the training | Not in our runner. Source: `robolab/robolab/assets/robots/roboparty.py:335-336`. |
| The closed-chain ankle of the real robot | The model has two serial ankle joints. The deploy code converts: `I:src/utils/decouple_rp1.cpp`. Not checked. |
| A second physics engine | Not tested. Training uses MuJoCo Warp inside Newton (log of Slurm 26017925). Our test uses CPU MuJoCo. |
| V100 GPUs | No log shows a GPU step on a V100. All RP1 batch jobs ran on A100 nodes. |
