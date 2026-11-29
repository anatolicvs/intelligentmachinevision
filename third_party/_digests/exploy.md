# exploy (RAI Institute, v0.1.0, `53f3222`)

## Overview

A trained robot policy is a function from one list of numbers to another list of numbers.
The robot does not give the first list. Code must build it from joint angles, the IMU and the command.
The robot cannot use the second list. Code must scale it into joint targets.
In training, this code is Python inside the simulator environment.
Exploy records this code and the policy into one ONNX file. A C++ controller runs the file on the robot.

Analogy (ours): a policy-only ONNX file is a letter in a foreign language.
The receiver must translate each question into that language and each answer back.
A translation error gives a wrong answer and no error message.
Exploy puts the translator into the envelope.

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/rai-opensource/exploy>, branch `main` | `.gitmodules:134-136` |
| Checkout | [`third_party/exploy`](../exploy), commit `53f3222` (2026-10-14). Same as the upstream head on 2026-11-28. | `git log -1`, `gh api repos/rai-opensource/exploy/commits/main` |
| Name | "**EX**port and de**PLOY** reinforcement learning policies" | `E:README.md:3` |
| Version | 0.1.0, released 2026-03-11. One release tag: `v0.1.0`. | `E:CITATION.cff`, `E:pyproject.toml:8`, `gh api .../releases` |
| Authors | Dario Bellicoso, Annika Wollschläger (Robotics and AI Institute) | `E:README.md:30` |
| License | MIT, copyright 2026 RAI Institute | `E:LICENSE`, `E:README.md:301-306` |
| Maintenance | "light maintenance": no promise of new features | `E:README.md:274` |
| Size | Exporter 5,695 Python lines (core 2,191, mjlab 1,305, isaaclab 2,199). Controller 5,966 C++ lines, tests 2,946. | `cat ... \| wc -l` on 2026-11-28 |
| Documentation | <https://rai-opensource.github.io/exploy>. Two tutorials in the checkout: exporter (1,030 lines), controller (812 lines). | `E:docs/tutorial/` |
| Our integration | [`integrations/exploy/`](../../integrations/exploy/README.md), [`slurms/exploy_export.sh`](../../slurms/exploy_export.sh) | ours |

Citation keys: `E:` = `third_party/exploy/`. `X:` = `E:python/exploy/exporter/`. `C:` = `E:control/`.
`M:` = `third_party/mjlab-agility/src/mjlab/`. `[run]` = a number from our Slurm job in the Verification section.

What runs in this repository, and what does not:

| Part | Status on 2026-11-28 | Where |
|---|---|---|
| exploy core tests (CPU) | Runs. 60 passed. | Step 1 of `slurms/exploy_export.sh` |
| Export of a trained mjlab policy (Agility Digit V3, `model_11999.pt`) | Runs on a CPU node. The exploy evaluator passed. | `integrations/exploy/export_trained_policy.py` |
| The ONNX file in ONNX Runtime (Python) | Runs. Same actions as the PyTorch policy; numbers below. | `integrations/exploy/verify_onnx.py` |
| C++ controller: build, unit tests, loopback example | Runs with the exploy pixi lock file, without a container. 154 tests passed. | `integrations/exploy/build_cpp.sh` |
| Upstream mjlab example (`export-mjlab`, Unitree G1) | Not run. The Agility fork of mjlab registers no G1 task. Our script replaces it. | `M:tasks/velocity/config/digit_v3/__init__.py:11-33` |
| Isaac Lab export (`export-isaaclab`) | Not tried. The `isaacsim` 5.1 and `isaaclab` wheels carry the tag `manylinux_2_35`; the nodes have glibc 2.34. No other wheel in the lock file has this tag. | `E:pixi.toml:460`, `grep manylinux_2_35 pixi.lock` |
| ROS wrapper `exploy_vendor` | Not built. It needs a colcon workspace with `onnxruntime` installed in it. | `E:ros/exploy_vendor/package.xml:18-19` |
| A real robot | No robot ran this file. The loopback run has no physics. | ours |

## Terms

| Term | Meaning in this digest | Source |
|---|---|---|
| Environment logic | The code around the policy: it builds observations and processes actions. | `E:README.md:18-24` |
| Policy-only file | An ONNX file with the network alone. Input: the observation vector. | `E:README.md:18-20` |
| Whole-step file | The exploy ONNX file. Input: robot state. Output: joint targets. | `E:README.md:22-24` |
| `ExportableEnvironment` | Adapter class with 12 abstract methods. One subclass for each simulator framework. | `X:core/exportable_environment.py:11-80` |
| `ContextManager` | The list of named inputs, outputs and memory elements of one export. | `X:core/context_manager.py:11-20` |
| `Input`, `Output` | A name and a callback that returns one tensor of the environment. | `X:core/components.py:10-36`, `73-83` |
| `Memory` | A value that must stay between two calls. One input `memory.NAME.in`, one output `memory.NAME.out`. | `X:core/components.py:112-146` |
| Decimation | Number of physics steps for each policy step. Digit V3: 4 (200 Hz physics, 50 Hz policy). | `X:frameworks/mjlab/env.py:99-101`, `[run]` |
| Step count | Integer input `ctx.step_count`. It selects the branch of the file. | `X:core/utils/onnx.py:67-81` |
| Default graph | Branch for `step_count % decimation == 0`: observations, actor, action processing. | `X:core/exporter.py:58-64`, `127-139` |
| ProcessActions graph | Branch for all other step counts: it applies the stored action again. | `X:core/exporter.py:62-64`, `141-144` |
| Dangling input | A registered input that the traced code never reads. The exporter drops it and prints its name. | `X:core/utils/onnx.py:8-27`, `X:core/exporter.py:252-261` |
| Matcher | C++ object that maps one tensor name to one robot quantity. | `E:docs/tutorial/controller/controller_tutorial.md:449-455` |
| Loopback | Example robot interface: the commanded joint target is the measured joint state of the next cycle. | `E:examples/controller/loopback_state_interface.hpp:8-11` |

## Core Architecture

```mermaid
flowchart LR
  subgraph TRAIN["Training side (Python, PyTorch)"]
    ENV["Simulator environment<br/>mjlab or Isaac Lab"]
    ACT["Trained rsl_rl actor<br/>MLP or RNN"]
    ADP["ExportableEnvironment adapter<br/>data proxies replace simulator buffers"]
    CTX["ContextManager<br/>Input, Output, Memory, Group"]
    ENV --> ADP --> CTX
  end
  subgraph EXPORT["exploy exporter"]
    T1["Trace 1: Default graph<br/>observations, actor, action processing"]
    T2["Trace 2: ProcessActions graph<br/>apply the stored action"]
    WRAP["If node on ctx.step_count % decimation"]
    T1 --> WRAP
    T2 --> WRAP
  end
  CTX --> T1
  ACT --> T1
  CTX --> T2
  WRAP --> ONNX["One ONNX file<br/>graph + metadata: joint names, gains, rate"]
  ONNX --> EVAL["evaluate(): simulator and file side by side"]
  ONNX --> PYRT["ONNX Runtime in Python<br/>(ours: ExployOnnxPolicy)"]
  ONNX --> CPP["C++ OnnxRLController<br/>matchers map tensor names"]
  CPP --> IFACE["RobotStateInterface<br/>CommandInterface<br/>DataCollectionInterface"]
  IFACE --> ROBOT["Robot, simulator or loopback"]
  CPP -.-> ROS["ros/exploy_vendor<br/>ament_cmake wrapper"]
```

| Stage | What happens | Source |
|---|---|---|
| 1. Adapter | The mjlab adapter replaces `entity._data` with `EntityDataSource`: plain tensors, one for each body. `cleanup()` restores the data. | `X:frameworks/mjlab/env.py:71-87`, `106-117` |
| 2. Registration | Helper functions register commands, body states, joint states, sensors, memory and joint targets by name. | `X:frameworks/mjlab/inputs.py:20-225`, `memory.py:10-40`, `outputs.py:16-77` |
| 3. Actor | `make_exportable_actor` wraps an rsl_rl `MLPModel` or `RNNModel`. An RNN hidden state becomes memory. | `X:frameworks/mjlab/actor.py:67-96`, `X:core/actor.py:58-103` |
| 4. Trace | `torch.onnx.export` runs two times with `dynamo=False`: one time for each graph. | `X:core/exporter.py:219-239` |
| 5. Wrap | One `If` node selects the graph. The file gets opset 20 and IR version 11. | `X:core/utils/onnx.py:45-115`, `X:core/exporter.py:23-24` |
| 6. Metadata | Source of the model, date, exploy version, decimation, `sim_dt`, `update_rate`, joint names, gains, command ranges. | `X:core/exporter.py:263-294`, `X:frameworks/mjlab/env.py:162-177` |
| 7. Evaluate | The simulator and the file run side by side. Observations, actions and outputs must agree within 1e-5. | `X:core/evaluator.py:184-247`, `192-193` |
| 8. Deploy | `create()` loads the file and matches each tensor. `init()` prepares the interfaces. `update()` runs one cycle. | `E:docs/tutorial/controller/controller_tutorial.md:25-35`, `246-284` |

## How the export finds the inputs

The exporter does not parse the environment code.
It runs the code one time and records which tensors the code reads.

| Rule | Detail | Source |
|---|---|---|
| Identity, not name | An input becomes a graph input only if the traced code reads the exact tensor object of its callback. | `E:docs/tutorial/exporter/exporter_tutorial.md:323-330` |
| Computed values need storage | A value that the code computes at each access is a new object. `DerivedTensor.materialize()` stores it one time. | `X:core/derived_tensors.py:26-64`, `103-142` |
| One tensor for each body | `TensorProxy` splits a `(batch, bodies, 3)` tensor along the body axis. Each body then is one input. | `X:core/tensor_proxy.py:8-30` |
| Unused inputs go away | The exporter prints each dropped input. | `X:core/exporter.py:252-261` |
| Batch size 1 | The mjlab adapter reshapes the observation to `(1, -1)`. The file holds one robot. | `X:frameworks/mjlab/env.py:119-121` |
| No observation noise | The adapter raises an error if a term has noise. Use the `play=True` task config. | `X:frameworks/mjlab/env.py:152-158` |

Our Digit V3 export shows the rule `[run]`. The script registered 161 inputs. The file kept 8 of them, plus the step count.
The 153 dropped inputs are body positions, orientations and velocities, and two empty terrain joint inputs.
The 7 observation terms do not read them.

## The file of the Digit V3 policy

`[run]`: read from the exported file with ONNX Runtime.
The policy-only file that mjlab wrote during training has one input, `obs [1, 84]`, and one output, `actions [1, 20]`.

| Direction | Tensor | Shape | Meaning |
|---|---|---|---|
| in | `ctx.step_count` | scalar int32 | Selects the branch. |
| in | `cmd.se2_velocity.twist` | 1 x 3 | Commanded forward speed, side speed, turn rate. |
| in | `obj.robot.torso.w_Q_b` | 1 x 4 | Torso orientation (w, x, y, z). The graph computes the gravity direction from it. |
| in | `obj.robot.joints.pos`, `obj.robot.joints.vel` | 1 x 26 each | Joint positions and velocities. |
| in | `sensor.imu.robot_imu_lin_vel.lin_vel_b_rt_w_in_b` | 1 x 3 | IMU linear velocity. |
| in | `sensor.imu.robot_imu_ang_vel.ang_vel_b_rt_w_in_b` | 1 x 3 | IMU angular velocity. |
| in, out | `memory.actions` | 1 x 20 | The last action. It is part of the observation. |
| in, out | `memory.joint_pos.processed_actions` | 1 x 20 | The scaled action with the default pose added. |
| out | `actions` | 1 x 20 | Raw policy output. Zero in the ProcessActions branch. |
| out | `obs` | 1 x 84 | The observation vector that the graph built. Zero in the ProcessActions branch. |
| out | `output.joint_targets.robot.joint_pos.pos`, `.vel`, `.effort` | 1 x 26 each | Joint targets for the robot. |

| Metadata key | Value in our file |
|---|---|
| `model_source` | Path, SHA-256 and iteration (11999) of the checkpoint. Our script writes it. |
| `decimation`, `sim_dt`, `update_rate` | 4, 0.005 s, 200.0 Hz |
| `obs_term_names` | The 7 observation terms, in order |
| `base_names` | `{"robot": "torso"}` |
| `obj.robot.joints` | 26 joint names: the order of the joint inputs |
| `cmd.se2_velocity.twist` | Command ranges of the task |
| `output.joint_targets.robot.joint_pos` | 26 joint names, each with stiffness and damping |
| `exploy_version`, `date_exported (YYMMDD.HHMMSS)` | 0.1.0 and the export time |

## C++ controller

The controller is a loop with three plugs.
One plug reads the robot and writes joint targets. One plug reads the operator command. One plug logs data.
The tensor names in the file tell the controller which plug each number comes from.

| Item | Fact | Source |
|---|---|---|
| Main class | `OnnxRLController(state, command, data_collection)` | `C:src/controller.cpp:13-15` |
| Cycle | read inputs → inference → write outputs → observers and data collection | `C:src/controller.cpp:93-106` |
| Rate | The controller reads `update_rate` from the metadata. For Digit V3: 200 Hz. | `C:src/context.cpp:20-25`, `[run]` |
| Interfaces | `RobotStateInterface` (723 lines), `CommandInterface`, `DataCollectionInterface`: virtual methods. Most have a default body. | `C:include/exploy/state_interface.hpp:204`, `command_interface.hpp:47`, `data_collection_interface.hpp:16` |
| Built-in matchers | 24: 18 for one tensor, 6 for a group of tensors. `create()` registers them. | `C:src/controller.cpp:21-44` |
| Worker modes | `SYNC`: all in the calling thread. `ASYNC`: inference in a second thread; a late result skips one cycle. | `E:docs/tutorial/controller/controller_tutorial.md:330-378` |
| Runtime options | Threads, execution mode, CPU or CUDA provider. Default: 1 thread. | `E:docs/tutorial/controller/controller_tutorial.md:286-325` |
| Custom tensors | Register your own `Matcher` before `create()`. Each tensor needs exactly one matcher. | `E:docs/tutorial/controller/controller_tutorial.md:449-455`, `800-812` |
| ROS | `exploy_vendor` is an `ament_cmake` interface library around `exploy::exploy`. It has no node. | `E:ros/exploy_vendor/CMakeLists.txt:6-26` |

The tensor names are the contract between the exporter and the controller:

| Name pattern | Robot quantity | Source |
|---|---|---|
| `obj.ROBOT.joints.pos`, `.vel` | Joint state, in the order of the `joint_names` metadata | `C:include/exploy/matcher.hpp:231-232` |
| `obj.ROBOT.BODY.w_Q_b`, `.pos_b_rt_w_in_w`, `.lin_vel_b_rt_w_in_b`, `.ang_vel_b_rt_w_in_b` | Body or base state | `C:src/matcher.cpp:338-350` |
| `sensor.imu.NAME.lin_vel_b_rt_w_in_b`, `.ang_vel_b_rt_w_in_b`, `.w_Q_b` | IMU | `C:src/matcher.cpp:195-239` |
| `sensor.ray_caster.NAME.height` | Height scan | `C:src/matcher.cpp:277` |
| `cmd.se2_velocity.NAME`, `cmd.se3_pose.NAME`, `cmd.boolean.NAME`, `cmd.float.NAME`, `cmd.joint_pos.NAME` | Operator commands | `C:src/matcher.cpp:415-512` |
| `memory.NAME.in`, `memory.NAME.out` | The controller copies `out` to `in` after each inference. | `C:src/matcher.cpp:538`, `C:src/components.cpp:749-753` |
| `output.joint_targets.ROBOT.TERM.pos`, `.vel`, `.effort` | Joint commands and gains | `C:include/exploy/matcher.hpp:323-324` |
| `ctx.step_count` | The controller adds 1 before each inference. | `C:src/components.cpp:733-738` |

## Requirements

| Item | Value | Source |
|---|---|---|
| Python | 3.11 or newer. The pixi environments for mjlab and Isaac Lab pin 3.11. | `E:pyproject.toml:5`, `E:pixi.toml:411`, `450` |
| Python packages (core) | numpy, onnx, onnxruntime, onnxscript, torch. The pixi file adds `numpy<2`. | `E:pyproject.toml:53-57`, `E:pixi.toml:365` |
| Extras | `exploy[mjlab]` → `mjlab` (pixi: 1.2.0, `mujoco-warp<3.9.1`). `exploy[isaaclab]` → Isaac Sim 5.1.0.0, torch 2.7.0, `rsl-rl-lib<4`. | `E:pyproject.toml:61-63`, `E:pixi.toml:414-419`, `449-460` |
| C++ | CMake 3.22 or newer, C++20, warnings are errors. Eigen 3.4, fmt 9.1, nlohmann_json 3.11, onnxruntime-cpp 1.24.2 or newer. | `C:CMakeLists.txt:3`, `26`, `29-32`, `52`, `E:pixi.toml:357-361` |
| Install (Python) | `pip install git+https://github.com/rai-opensource/exploy.git` | `E:README.md:79` |
| Install (C++) | `cmake -S control/ -B build/`, then build and install | `E:README.md:101-103` |
| Install (ROS) | Copy `ros/exploy_vendor` into a colcon workspace. `colcon build --packages-up-to exploy_vendor`. | `E:README.md:125-130` |
| GPU | The README example "assumes you have an NVIDIA GPU". The mjlab example sets the device `cpu`. | `E:README.md:138`, `E:examples/exporter_scripts/mjlab/export_mjlab.py:95` |
| Upstream CI | Ubuntu 22.04: core tests, C++ build and tests. The framework exports are not in CI. | `E:.github/workflows/test.yml:26-53` |

What we used on our cluster (glibc 2.34, no Docker), 2026-11-28:

| Question | Result | Evidence |
|---|---|---|
| Does the exporter need `numpy<2`? | No. The 60 core tests and the Digit export pass with numpy 2.3.4. | `[run]` step 1 and 3 |
| Does mjlab 1.1.1 with rsl_rl 4.0.1 work? | Yes. The pixi file pins mjlab 1.2.0. The Agility fork is 1.1.1. | `[run]` step 3 |
| Does the export need a GPU? | No. MuJoCo Warp compiles CPU kernels: 1 to 4 minutes for a new CPU model. With a filled cache the export takes 17 s. | `[run]`, CPU nodes |
| Does a Python wheel need glibc 2.35? | No. The newest tag in our environment is `manylinux_2_34` (3 wheels). | `grep Tag: .../*.dist-info/WHEEL` |
| Does the exploy pixi environment `cpp` run? | Yes. `pixi.toml:10-11` declares glibc 2.35. pixi 0.83 prints a warning and runs: no locked package needs 2.35. | `pixi run --frozen -e cpp cmake --version` |
| Toolchain in that environment | gcc 14.4.0, CMake 4.4.2, onnxruntime-cpp 1.26.0, Eigen 5.0.1, fmt 12.1.0 | `ls .pixi/envs/cpp/conda-meta` |

## Upstream examples

| pixi task | What it exports or runs | Source |
|---|---|---|
| `export-mjlab` | `Mjlab-Velocity-Flat-Unitree-G1` with the mjlab framework | `E:pixi.toml:285-286` |
| `export-isaaclab` | `Isaac-Velocity-Rough-G1-Play-v0`. Also: a G1 RNN task and ANYmal-C. | `E:pixi.toml:323-326` |
| `run-cpp-example-mjlab`, `run-cpp-example-isaaclab` | The loopback controller, 100 cycles, on the file of the export task | `E:pixi.toml:161-178` |
| `test-python-core` | `pytest -m core`: 60 tests | `E:pixi.toml:94` |
| `build-cpp`, `test-cpp` | CMake build with Ninja, then `ctest` | `E:pixi.toml:130-145` |

## Limits and edge cases

| Limit or edge case | What to do | Source |
|---|---|---|
| The example scripts export an untrained actor. They build a new runner and never load a checkpoint. | Call `runner.load(checkpoint)` before the export. Check the weights against the file. Our script does both. | `E:examples/exporter_scripts/mjlab/export_mjlab.py:109-124`, `integrations/exploy/digit_export.py` |
| The environment code must be PyTorch, and it needs an adapter. Adapters exist for Isaac Lab and mjlab only. | SO-101 task (`reaf.simulation.torch`, PyTorch): write an `ExportableEnvironment` subclass. JAX code (`xsoma`, `xmimic`): write it again in PyTorch first. | `E:README.md:26`, `38-39`, `X:core/exporter.py:225`, `third_party/mujoco_playground/mujoco_playground/tasks/manipulation/pick_cube/so101/task.py:27-32` |
| The exporter uses the old TorchScript tracer (`dynamo=False`). torch 2.9 prints a deprecation warning. | No action now. A later torch release can remove the tracer. | `X:core/exporter.py:238`, `[run]` |
| A direct copy between two buffers (`out[:] = memory`) exports the old memory value. | Put an expression on the right side. Always run `evaluate()`. | our test `integrations/exploy/tests/test_onnx_policy.py`, 2026-11-28 |
| The outputs `actions` and `obs` are zero in the ProcessActions branch. | Read them only when `step_count % decimation == 0`. | `X:core/exporter.py:122-123`, `[run]` |
| The C++ controller starts with the step count 1 and zero memory. For the first 3 cycles (15 ms) the Digit file commands 0 rad on all joints, not the default pose. | Hold the robot with your own code for the first `decimation` cycles, or write the memory first. | `C:src/components.cpp:733-738`, `745-747`, `[run]` loopback log |
| The controller has no limit check and no watchdog. Its one guard: `update()` returns false if an interface gives no value. | Keep a safety layer outside the file and the controller. | our read of `C:src/controller.cpp:145-175`, `C:src/components.cpp:718-722` |
| The file holds one robot (batch 1) and one fixed decimation. | Export again after a change of the control rate. | `X:frameworks/mjlab/env.py:119-121`, `X:core/utils/onnx.py:77-79` |
| mjlab IMU sensors have no type field. The example reads the type from the sensor name. | Keep `imu`, `lin_vel` or `ang_vel` in the sensor name. | `E:examples/exporter_scripts/mjlab/export_mjlab.py:42-58` |
| `debug/NAME_optimized.onnx` needs the same ONNX Runtime version on both sides. | Deploy the main file only. | `E:docs/tutorial/exporter/exporter_tutorial.md:449-453` |
| The mjlab adapter tests of exploy use the G1 task. In this repo, 2 of the 4 tests stop with a `KeyError`. | `integrations/exploy/tests/test_upstream_mjlab_adapter.py` gives the same 2 tests the Digit V3 environment. Both pass. | `X:frameworks/mjlab/tests/conftest.py:55`, `[run]` step 5 |
| A physics difference in a rollout grows with time. | Compare actions on the same states first. Compare returns second. | `[run]`, rollout rows below |

## Connection to this repository

Before this step, the repository had trained policies and policy-only files.
The deploy code had to repeat the observation and action code by hand.

| Repo part | Connection | Status |
|---|---|---|
| [`third_party/mjlab-agility`](mjlab-agility.md), `slurms/mjlab_rl.sh` | Source of the trained Digit V3 checkpoint. mjlab writes a policy-only ONNX file; exploy adds the code around it. | Done: `slurms/exploy_export.sh` |
| [`SIM2REAL.md`](../SIM2REAL.md), section 12 | The SO-101 deploy loop does steps 2 to 9 in Python by hand, and "No ONNX export exists". A whole-step file can hold the observation math (steps 3, 4) and the action math (step 7). | Pattern shown on Digit V3. Not done for SO-101: exploy has no adapter for its `reaf` environment. |
| `reinforcement_learning/envs/so100_rl_env.py` | A small PyTorch `ExportableEnvironment` for this environment is the next exercise. | Open |
| `hardware/rebot_b601_dm/deploy_bridge.py` | A `RobotStateInterface` can wrap the Damiao motor path. `B601SafetySupervisor` stays outside the file. | Open |
| `integrations/ros2/` | `exploy_vendor` can replace the Python commander with a C++ node. `onnxruntime-cpp` must go into the pixi `ros` environment first. | Open |
| `integrations/robodojo/` | Other deployment form: the policy stays in Python behind a WebSocket. exploy removes the Python process from the robot. | Comparison only |
| `isaac-sim/`, `vla/` | No direct use. The Isaac Lab adapter targets Isaac Sim 5.1. VLA models are not rsl_rl actors. | None |

## Feynman loop

| Step | Content |
|---|---|
| Summary | The policy alone is half of the controller. The other half is the code that makes its inputs and uses its outputs. Exploy saves both halves in one file. It then checks the file against the simulator. |
| Analogy | The letter with the translator in the envelope (Overview). The tensor names are the address labels: the C++ controller reads a label and knows which sensor belongs to it. |
| Teach-back question | The Digit V3 file has 8 state and memory inputs. The policy network has 84 inputs. Where do the other numbers come from, and what breaks if the robot code builds them by hand? |
| Answer to check | The graph computes them. It rotates gravity with the torso quaternion. It subtracts the default pose from the joint positions. It reads the last action from memory. Hand-built code can use another joint order, another default pose or another scale. The policy then gets wrong inputs without an error. |
| Gap check 1 | Can you explain why a registered input can vanish from the file? If not, read "How the export finds the inputs". |
| Gap check 2 | Can you explain why the file has an `If` node? If not, read the Terms rows "Default graph" and "ProcessActions graph". |
| Gap check 3 | Open: this repository has no test with real hardware, no latency number on a robot computer and no SO-101 export. |

## Verification

All rows: 2026-11-28, our Slurm cluster, CPU only, glibc 2.34.
Main run: Slurm 26014560 on a CPU node (AMD EPYC 9554), 5 min 33 s, exit code 0.
Command: `tools/submit.sh slurms/exploy_export.sh`. Log: the log of Slurm job 26014560.
Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/exploy_export.sh`.

| Step | Check | Result |
|---|---|---|
| 1 | exploy core tests, `pytest -m core` | 60 passed in 7.0 s |
| 2 | Our unit tests without a simulator (`integrations/exploy/tests/test_onnx_policy.py`) | 8 passed |
| 3 | Trained weights in the exported actor | Maximum difference to `model_11999.pt`: 0.0 (13 tensors). Iteration 11999. |
| 3 | Export | 217,509 bytes. 161 registered inputs, 153 dropped, 9 graph inputs. Opset 20, IR version 11. |
| 3 | exploy `evaluate()`, 2 episodes x 100 steps, tolerance 1e-5 | Passed |
| 4 | Parity on 1,000 simulator states, PyTorch policy against ONNX Runtime | Maximum absolute difference: observations 0.0, actions 7.63e-6 (largest action 20.06), joint targets 3.87e-7 rad |
| 4 | ProcessActions branch holds the joint target | Difference 0.0 on 3,000 calls |
| 4 | Rollouts in the simulator, 5 seeds x 500 steps (10 s each), pushes on | Mean return: PyTorch 34.1335, ONNX 34.1335. Largest difference of one seed: 0.094 (0.29 %). No fall. |
| 4 | Noise floor of the simulator: PyTorch two times with one seed | Difference 0.0 |
| 4 | Cross-check with the policy-only file of mjlab, 200 states | Maximum action difference 0.0 |
| 4 | Latency of one call, 1 thread, 5,000 calls | Mean 0.040 ms, p99 0.048 ms, maximum 0.051 ms. Policy period: 20 ms. |
| 4 | Latency of the ProcessActions branch | Mean 0.016 ms |
| 4 | Latency of the policy-only file of mjlab | Mean 0.0085 ms. The code around the policy costs 0.032 ms. |
| 5 | Tests on the exported file, and the 2 exploy mjlab adapter tests on Digit V3 | 8 passed |
| 6 | C++ controller: build with gcc 14.4, unit tests | 154 tests passed |
| 6 | C++ loopback example on the Digit V3 file, 100 cycles | Exit code 0. 25 policy steps. |
| 6 | C++ numbers against the same loop in Python, 1,600 printed values | Maximum difference 5.0e-5 (the print has 4 decimals) |

Other runs on the same day:

| Run | Node | Result |
|---|---|---|
| Slurm 26014388, same command | The same CPU node | Exit code 0. Same parity, return and loopback numbers as the main run. |
| Slurm 26014261, `QUICK=1` | A second CPU node (Intel Xeon E5-2640 v4) | Exit code 0 in 6 min. Latency of one call: mean 0.110 ms, p99 0.137 ms. |
| `pixi run --frozen -e cpp build-cpp` and `test-cpp` in the copy | An interactive node | Build 2 min 28 s. 154 tests passed. No glibc override necessary. |
| exploy mjlab framework tests, unchanged | The interactive node | 2 passed, 2 errors: `KeyError: 'Mjlab-Velocity-Flat-Unitree-G1'` |
| `bash integrations/exploy/install_env.sh` into an empty directory | The interactive node | Exit code 0 in 1 min 35 s |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/exploy.md` | 0 long |

How to read the rollout row: the actions differ by 1e-5 or less at each step.
Contact dynamics makes this difference larger with time. Thus one seed differs by 0.29 % after 10 s.
The parity row is the strict test. The rollout row shows that the difference has no effect on the task.

| Not verified | Reason |
|---|---|
| A real robot, a robot computer, a real-time kernel | No hardware. |
| `WorkerMode::ASYNC`, the CUDA provider | The loopback example uses the defaults. |
| The rough-terrain task (height scan input) and RNN actors | Not exported here. The exploy core tests cover an RNN actor on a toy environment. |
| Isaac Lab export | Not tried: the Isaac Sim 5.1 wheels carry the tag `manylinux_2_35`. |
| The ROS wrapper | Not built. |
