# exploy: a trained policy as one ONNX file (`integrations/exploy/`)

## Overview

A trained policy needs code around it.
One part builds the observation vector from the robot state. One part scales the action into joint targets.
This directory exports that code and the trained actor into one ONNX file with
exploy. It then proves that the file gives the same actions as PyTorch.

Policy: Agility Digit V3 velocity locomotion, `model_11999.pt` of Slurm job 25768273
([`slurms/mjlab_rl.sh`](../../slurms/mjlab_rl.sh)).

| What | File before this step | File after this step |
|---|---|---|
| Written by | mjlab, during training | `export_trained_policy.py` with exploy |
| Input | `obs`, 84 numbers that the deploy code must build | 6 robot state tensors, 2 memory tensors, 1 step count |
| Output | `actions`, 20 raw numbers | Joint position targets for 26 joints, and `actions`, `obs` |
| Code that the deploy side must write | Observation vector, action scale, default pose, last action | Sensor read and motor write |

Everything in this directory is ours. The submodules `third_party/exploy` and `third_party/mjlab-agility` stay unchanged.

| File | Purpose |
|---|---|
| [`export_trained_policy.py`](export_trained_policy.py) | Loads the checkpoint, checks the weights, exports with exploy, runs the exploy evaluator. |
| [`verify_onnx.py`](verify_onnx.py) | Four checks: parity on N states, simulator rollouts, CPU latency, cross-check with the mjlab file. |
| [`digit_export.py`](digit_export.py) | Shared code: build the environment, load the actor, register the exploy inputs and outputs. |
| [`onnx_policy.py`](onnx_policy.py) | `ExployOnnxPolicy`: runs an exploy file with ONNX Runtime. Needs numpy and onnxruntime only. |
| [`build_cpp.sh`](build_cpp.sh) | Builds the exploy C++ controller in a copy outside the submodule. Runs its 154 tests and the loopback example. |
| [`check_cpp_loopback.py`](check_cpp_loopback.py) | Compares the C++ loopback run with the same loop in Python. |
| [`install_env.sh`](install_env.sh), [`requirements.lock.txt`](requirements.lock.txt) | Create the Python environment outside the repository. |
| [`tests/`](tests) | 8 tests without a simulator, 6 tests on the exported file, 2 exploy adapter tests on Digit V3 (`EXPLOY_SIM_TESTS=1`). |
| [`../../slurms/exploy_export.sh`](../../slurms/exploy_export.sh) | Runs all steps on one CPU node. |

## Core Architecture

<p align="center">
  <img src="assets/flow_int-exploy-architecture.png" alt="The checkpoint model_11999.pt holds the trained actor (84 -&gt; 128 -&gt; 128 -&gt; 128 -&gt; 20). With the mjlab play environment Mjlab-Velocity-Flat-Digit-V3 (1 world, CPU), digit_export.build_policy_bundle loads it with runner.load and a weight check. export_trained_policy.py calls exploy export_environment_as_onnx and writes digit_v3_flat_policy.onnx: 217 kB, 9 inputs, 7 outputs. Seven checks use the file: the exploy evaluate() with 2 episodes x 100 steps; parity on N states, PyTorch against ONNX Runtime; rollouts with the same seed, where PyTorch and ONNX drive the simulator; latency on 1 CPU thread; a cross-check of the obs output against the mjlab policy-only file; the C++ OnnxRLController in a loopback of 100 cycles, which check_cpp_loopback.py compares with Python; and tests/test_exported_artifact.py with ONNX Runtime only." width="920">
</p>

*Read the top row from left to right. The arrows under the ONNX file fan out to the checks in the middle row; the C++ controller has its own check below.*

| Check | Question | Pass rule |
|---|---|---|
| Weight check | Does the exported actor hold the checkpoint weights? | Difference to the checkpoint: 0. Difference to a new actor: more than 0. |
| exploy evaluator | Does the file follow the simulator step by step? | exploy tolerance 1e-5 (`third_party/exploy/python/exploy/exporter/core/evaluator.py:192-193`) |
| Parity | Same state in, same observation and action out? | Maximum absolute difference 1e-4 or less |
| Rollouts | Same return when the file drives the simulator? | Relative difference of the return 2 % or less, for each seed |
| Cross-check | Is the actor in the file the actor that mjlab exported? | Maximum absolute action difference 1e-4 or less |
| C++ loopback | Does the C++ controller compute the same numbers as Python? | Printed values agree within 1e-4 (4 printed decimals) |

## Prerequisites

| Item | Value |
|---|---|
| Cluster | Slurm, glibc 2.34. No GPU and no container necessary. |
| Tools | pixi (https://pixi.sh). pixi gives `uv`. |
| Data folder | `$IMV_DATA`, default `~/imv_data` |
| Submodules | `third_party/exploy` at `53f3222`, `third_party/mjlab-agility` at `c6be1fb` |
| Checkpoint | `~/mjlab_runs/logs/rsl_rl/digit_velocity_flat/2026-11-13_01-04-20/model_11999.pt` |
| Python environment | `$IMV_DATA/exploy/venv`: Python 3.12, torch 2.9.0, mjlab 1.1.1, rsl_rl 4.0.1, onnxruntime 1.32.0, numpy 2.3.4. 9 GB. |
| C++ environment (optional) | `$IMV_DATA/exploy/cpp/exploy_53f3222/.pixi`: gcc 14.4, CMake 4.4, onnxruntime-cpp 1.26.0. 6 GB. |
| Internet | Only for the two install commands. The Slurm job needs none. |

The Python environment repeats the package set of `third_party/mjlab-agility/.venv` and adds onnxruntime.
No existing environment of the repository changes.

## Quickstart

Run all commands from the repository root.

1. Create the Python environment (one time, on a node with internet):

```bash
bash integrations/exploy/install_env.sh
```

2. Optional: build the C++ controller (one time, on a node with internet):

```bash
bash integrations/exploy/build_cpp.sh
```

3. Submit the job:

```bash
sbatch slurms/exploy_export.sh
```

4. Read the result:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
grep SUMMARY "$(ls -t "${IMV_LOGS:-logs}"/exploy_export_*.out | head -n 1)"
```

A smoke test takes 6 minutes: `sbatch --export=ALL,QUICK=1 slurms/exploy_export.sh`.
Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/exploy_export.sh`.

Run the steps by hand on an interactive node. The first export takes 4 minutes:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled
PY=$IMV_DATA/exploy/venv/bin/python
$PY integrations/exploy/export_trained_policy.py
$PY integrations/exploy/verify_onnx.py --samples 200 --episodes 1 --steps 100
$PY -m pytest -q -p no:cacheprovider integrations/exploy/tests
```

## API/Interface

### The exported file

| Direction | Tensor | Shape |
|---|---|---|
| in | `ctx.step_count` | scalar int32 |
| in | `cmd.se2_velocity.twist` | 1 x 3 |
| in | `obj.robot.torso.w_Q_b` | 1 x 4, order (w, x, y, z) |
| in | `obj.robot.joints.pos`, `obj.robot.joints.vel` | 1 x 26 each |
| in | `sensor.imu.robot_imu_lin_vel.lin_vel_b_rt_w_in_b` | 1 x 3 |
| in | `sensor.imu.robot_imu_ang_vel.ang_vel_b_rt_w_in_b` | 1 x 3 |
| in, out | `memory.actions.in`, `memory.actions.out` | 1 x 20 |
| in, out | `memory.joint_pos.processed_actions.in`, `.out` | 1 x 20 |
| out | `actions` | 1 x 20 |
| out | `obs` | 1 x 84 |
| out | `output.joint_targets.robot.joint_pos.pos`, `.vel`, `.effort` | 1 x 26 each |

Call the file 200 times each second (`update_rate` in the metadata).
Each fourth call (`step_count % 4 == 0`) runs the policy. The other calls repeat the joint target.
The joint order and the gains are in the metadata keys `obj.robot.joints` and `output.joint_targets.robot.joint_pos`.

### `ExployOnnxPolicy`

Run the file without a simulator and without torch:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
cd integrations/exploy
"$IMV_DATA/exploy/venv/bin/python" - <<'PY'
import os
import pathlib

import numpy as np
from onnx_policy import ExployOnnxPolicy

data = pathlib.Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
policy = ExployOnnxPolicy(data / "exploy/exports/digit_v3_flat/digit_v3_flat_policy.onnx")
state = {name: np.zeros(policy.input_shape(name), np.float32) for name in policy.state_input_names}
state["obj.robot.torso.w_Q_b"][0, 0] = 1.0  # upright torso
state["cmd.se2_velocity.twist"][0, 0] = 0.5  # 0.5 m/s forward
for cycle in range(8):  # 8 cycles of 5 ms
    out = policy.run(state, step_count=cycle)  # the object keeps the memory tensors
print(out["output.joint_targets.robot.joint_pos.pos"].round(3))
PY
```

| Member | Action |
|---|---|
| `state_input_names` | Inputs that the caller supplies: no memory, no step count. |
| `run(inputs, step_count, keep_memory=True)` | One inference. Returns a dict from output name to array. |
| `reset_memory(values=None)` | Sets the memory inputs to zero, or to the given arrays. |
| `time_inference(inputs, step_count, runs, warmup)` | Latency statistics in milliseconds. |
| `metadata`, `decimation`, `describe()` | Metadata of the file and its signature. |

### Command options

| Script | Option | Default |
|---|---|---|
| both | `--task` | `Mjlab-Velocity-Flat-Digit-V3` |
| both | `--checkpoint` | `model_11999.pt` (path in Prerequisites) |
| both | `--out` | `$IMV_DATA/exploy/exports/digit_v3_flat` |
| `export_trained_policy.py` | `--eval-episodes`, `--eval-steps` | 2, 100 (the values of the exploy example) |
| `export_trained_policy.py` | `--verbose-eval` | off. Prints the exploy mismatch tables. |
| `verify_onnx.py` | `--samples` | 1000 |
| `verify_onnx.py` | `--episodes`, `--steps` | 5, 500 |
| `verify_onnx.py` | `--latency-runs` | 5000 |

The variables of the Slurm script are in its header: `TASK`, `CHECKPOINT`, `OUT`, `SAMPLES`, `EPISODES`, `STEPS`, `QUICK`, `CPP`, `EXPLOY_ROOT`.

### Output files

All in `$IMV_DATA/exploy/exports/digit_v3_flat/`:

| File | Content |
|---|---|
| `digit_v3_flat_policy.onnx` | The file to deploy. |
| `debug/` | Three graphs that exploy writes for inspection with Netron. Do not deploy them. |
| `export_report.json` | Weight check, inputs, outputs, metadata keys, evaluator result, versions. |
| `verify_report.json` | Parity, rollouts, latency, cross-check, versions, CPU model. |
| `parity_dataset.npz` | The N states with the PyTorch observations and actions. A test replays them without a simulator. |
| `cpp_loopback.log`, `cpp_loopback_report.json` | Output of the C++ example and its comparison with Python. |

## Verification

Run of 2026-11-28: Slurm 26014560 on a CPU node (AMD EPYC 9554), 5 min 33 s, exit code 0.
Command: `sbatch slurms/exploy_export.sh`. Source: the log of Slurm job 26014560.

| Step | Check | Result |
|---|---|---|
| 1 | exploy core tests | 60 passed |
| 2 | `tests/test_onnx_policy.py` | 8 passed |
| 3 | Weight check | Difference to the checkpoint 0.0. Iteration 11999. The network differs from a new network by up to 1.73. |
| 3 | Export and exploy evaluator | 217,509 bytes. Evaluator passed (2 x 100 steps, tolerance 1e-5). |
| 4 | Parity, N = 1,000 states | Observations 0.0. Actions 7.63e-6 at a largest action of 20.06. Joint targets 3.87e-7 rad. |
| 4 | Rollouts, 5 seeds x 500 steps | Mean return 34.1335 (PyTorch) and 34.1335 (ONNX). Largest difference of one seed 0.094 (0.29 %). No fall. |
| 4 | Latency, 1 thread | Mean 0.040 ms, p99 0.048 ms. Inside the simulator loop: mean 0.17 ms. Policy period 20 ms. |
| 4 | Cross-check with the mjlab file | Action difference 0.0 on 200 states |
| 5 | `tests/test_exported_artifact.py`, `tests/test_upstream_mjlab_adapter.py` | 8 passed |
| 6 | C++ unit tests | 154 passed |
| 6 | C++ loopback against Python | 100 cycles, 1,600 values, largest difference 5.0e-5 |

| Per seed | 100 | 101 | 102 | 103 | 104 |
|---|---|---|---|---|---|
| Return, PyTorch policy | 34.2190 | 35.1795 | 33.0772 | 34.9271 | 33.2644 |
| Return, ONNX file | 34.2190 | 35.0943 | 33.1716 | 34.9262 | 33.2565 |

The simulator repeats exactly for equal actions: PyTorch two times with seed 100 gives a difference of 0.0.
The action difference of 1e-5 grows in contact dynamics. That gives the small differences in the table.

Other runs on 2026-11-28:

| Run | Result |
|---|---|
| Slurm 26014388, same command, same node | Exit code 0. Same numbers. |
| Slurm 26014261, `QUICK=1`, a CPU node (Intel Xeon E5-2640 v4) | Exit code 0 in 6 min. Latency mean 0.110 ms, p99 0.137 ms. |
| `bash integrations/exploy/install_env.sh` into an empty directory | Exit code 0 in 1 min 35 s |

### Limits

| Limit | Detail |
|---|---|
| C++ loopback | The loopback run has no physics. It checks the C++ numbers against Python. |
| One task | The scripts target the flat Digit V3 task. The rough task adds a height scan input. |
| First cycles of the C++ controller | It starts with step count 1 and zero memory. For 3 cycles the file commands 0 rad on all joints. Hold the robot with your own code in that time. |
| CPU simulator | One simulator step takes 36 ms on an EPYC 9554 core and 86 ms on our interactive node. |
| Seeded rollouts need a timer reset | mjlab 1.1.1 does not restart the `push_robot` timer at a reset (`third_party/mjlab-agility/src/mjlab/managers/event_manager.py:224-232`). `verify_onnx.reset_env` restarts it. Without that, one seed gave returns from 5.14 to 6.11 in 100 steps. |
| Trace rule | A direct buffer copy in `apply_actions` (`out[:] = memory`) exports the old value. A comment in `tests/test_onnx_policy.py` gives the rule. |
| SO-101 | Its training environment is `reaf.simulation.torch` in `mujoco_playground`: PyTorch, but exploy has adapters for mjlab and Isaac Lab only. An `ExportableEnvironment` subclass is necessary first. |
