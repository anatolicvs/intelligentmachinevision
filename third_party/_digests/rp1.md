# RP1 (RoboParty, hub `310a5c1`): the open humanoid stack and how we can use it

## Overview

RP1 is a humanoid robot, 1.35 m tall, about 39 kg, with 24 to 42 driven joints.
RoboParty publishes all of it: the mechanical drawings, the boards and the motor modules.
It also publishes the robot models, the training code and the robot code.
The repository `Roboparty/RP1` holds no code. It is a table of contents: its tables link 16 other repositories.

We have no RP1. Thus the question for this repository is: which parts run on a cluster without the robot?
Three parts do, and we ran them on our Slurm cluster on 2026-11-29:

1. The robot model loads in MuJoCo. All 8 model files pass our checks.
2. RoboParty ships trained walking policies as ONNX files. Six of them walk in plain MuJoCo: 0 falls in 240 episodes.
3. The RoboParty training code runs here without a container. In 600 PPO iterations the mean reward rose from -4.72 to 3.94.

Analogy (ours): the hub is the cover of a service manual for a car.
The model files are the drawings, the policy files are the driver, the training code is the driving school.
We cannot drive the car, but we can test the driver and the school in a simulator.

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/Roboparty/RP1>, branch `main` | `.gitmodules:194-196` |
| Checkout | [`third_party/RP1`](../RP1), commit `310a5c1` (2026-11-25) | `git log -1` |
| Content of the hub | `README.md`, `README.zh-CN.md`, `CITATION.cff`, `LICENSE`, 11 files in `assets/`. No code. | `ls` |
| Created | 2026-10-01. 1,251 stars on 2026-11-28. | `gh api repos/Roboparty/RP1` |
| License of the hub | GPL-3.0. "See each sub-repository for its applicable license." | `H:LICENSE`, `H:README.md:186-187` |
| Name to cite | "RoboParty RP1" | `H:README.md:140`, `H:CITATION.cff:2` |
| Product page | <https://roboparty.com/products/RP1> | `H:CITATION.cff:9` |
| Model files | [`third_party/rp1_description`](../rp1_description), commit `7b7d807` (2026-11-16). No license file. | `git log -1`, `ls -a` |
| Our integration | [`integrations/rp1/`](../../integrations/rp1/README.md), [`slurms/rp1_audit.sh`](../../slurms/rp1_audit.sh), [`slurms/rp1_train.sh`](../../slurms/rp1_train.sh) | ours |

Citation keys:
`H:` = `third_party/RP1/`. `D:` = `third_party/rp1_description/`.
`C:` = `$IMV_DATA/rp1/clones/`. `I:` = `C:roboparty_inference/`. `L:` = `C:robolab/robolab/`. `T:` = `C:roboparty_train/`.
`$IMV_DATA` = the folder for large data outside the repository ([`tools/env.sh`](../../tools/env.sh), default `~/imv_data`).
`$IMV_LOGS` = the log folder of [`tools/submit.sh`](../../tools/submit.sh), default `logs/`.
`P:` = the product page, read with defuddle on 2026-11-29. The page is in Chinese; the English terms are ours.
`API` = `gh api repos/Roboparty/NAME` on 2026-11-28. `[audit]` = Slurm 26017571. `[train]` = Slurm 26017044. `[full]` = Slurm 26017925.

What runs in this repository, and what does not:

| Part | Status on 2026-11-29 | Where |
|---|---|---|
| Model files in MuJoCo 4.0.1 | Runs. 8 of 8 files load and pass the checks. | `integrations/rp1/audit_models.py`, `[audit]` |
| Shipped ONNX policies in plain MuJoCo | Runs. 6 velocity policies, 0 falls in 240 episodes. | `integrations/rp1/eval_policy.py`, `[audit]` |
| Model in MuJoCo Warp | Runs. 4,096 worlds, 656,485 world steps per second on one A100. | `integrations/rp1/mjwarp_check.py`, `[audit]` |
| Upstream training, task `RP1-Flat` | Runs without a container, after one change of the install command. The full run of 9,001 iterations gives a policy that tracks like the shipped one. | `slurms/rp1_train.sh`, `[train]`, `[full]` |
| ONNX export of our checkpoint, then our evaluation | Runs. 0 falls in 20 episodes. The policy does not track the command yet. | `[train]` |
| Isaac Sim (PhysX) path of the training | Not tried. Its 24 `isaacsim` wheels carry only the tag `manylinux_2_35`. | `T:uv.lock` |
| Deploy code on a robot computer | Not built. It needs ROS 2, CAN-FD motors and an IMU. | `C:roboparty_deploy/README.md:4`, `I:robots/rp1/robot.yaml:1-17` |
| The behavior models UFO, P-BFM, I-BFM | Not run. License CC BY-NC 4.0. The stated runs use 8 GPUs. | `API`, their README files |
| A real RP1 | We have none. | ours |

## Terms

| Term | Meaning in this digest | Source |
|---|---|---|
| Hub | The repository `Roboparty/RP1`. It links the sub-repositories. | `H:README.md:63` |
| Sub-repository | One repository of `github.com/Roboparty` that the hub links. | `H:README.md:59-123` |
| Variant | One model file set: 24 DoF, 28 DoF, hands fixed, hands driven. | `D:mjcf/`, `D:urdf/` |
| DoF | Degree of freedom: one driven joint. | `H:README.md:85` |
| Deploy config | One YAML file of `roboparty_inference`. It holds the layout, the gains and the default pose of one policy. | `I:robots/rp1_24dof/configs/default.yaml` |
| Shipped policy | An ONNX file in `I:robots/NAME/models/`. | `find C: -name '*.onnx'` |
| Frame | The observation of one policy step: 81 numbers for 24 DoF. | `I:robots/rp1_24dof/configs/default.yaml:5` |
| `obs_major` | Order of the policy input: each field holds its 3 frames, oldest first. | `I:src/inference_node.cpp:35-62` |
| Decimation | Control periods for each policy step. | `I:robots/rp1_24dof/configs/default.yaml:10` |
| Deploy timing | Period, decimation and low-pass of the deploy config. 24 DoF: 2 ms, 10, 0.33. | `I:robots/rp1_24dof/configs/default.yaml:8-12` |
| Train timing | Values of the training task: 5 ms, 4, no low-pass. | `L:tasks/direct/base/base_config.py:257-259` |
| Sim-to-sim | A policy runs in a simulator that did not train it. Here: plain CPU MuJoCo. | [`SIM2REAL.md`](../SIM2REAL.md) |
| Proof run | Our short training run. It proves the path, not a policy. | `[train]` |
| MJWarp path | Isaac Lab 3.0.0 with the Newton physics engine and its MuJoCo Warp solver. The upstream default. | `T:README.md:32`, `94` |
| ROMOMO | The joint module family of RoboParty. | `H:README.md:73` |

## Core Architecture

The hub README shows the stack as one figure. This is our drawing of its content.
Source: the text labels of `H:assets/architecture-en.svg` and the alt text in `H:README.md:52`.

```mermaid
flowchart LR
  subgraph IN["Input and perception"]
    ESTOP["E-stop"]
    HUMAN["XR mocap, gamepad"]
    SENSE["IMU, camera, LiDAR"]
  end
  subgraph BASE["Motion control base"]
    RETARGET["Motion retargeting<br/>GMR, SOMA, HHTools"]
    POLICY["Motion policies<br/>BeyondMimic, MimicLite, UFO, IBFM, PBFM"]
    RETARGET --> POLICY
  end
  subgraph RT["Real-time control, 500 Hz"]
    DECODE["Action decoding"]
    LINK["Serial-link solving"]
    DECODE --> LINK
  end
  subgraph BODY["Whole-body execution"]
    MOTOR["ROMOMO joint modules"]
    HAND["RP hand"]
  end
  HUMAN --> RETARGET
  SENSE --> POLICY
  POLICY --> DECODE
  LINK --> MOTOR
  LINK --> HAND
  MOTOR -->|"feedback"| DECODE
  ESTOP --> RT
```

The same stack as files. Each layer is one or more sub-repositories:

```mermaid
flowchart TD
  HW["rp1_hardware, ROMOMO, rp_dexhand<br/>drawings, boards, modules"] --> DESC["rp1_description<br/>MJCF, URDF, meshes"]
  DATA["human-humanoid-tools, GMR<br/>motion retargeting"] --> MOTION["robolab/data/motions<br/>rp1_amp, rp1_bm"]
  DESC --> LAB["robolab + rsl_rl in roboparty_train<br/>Isaac Lab 3.0.0, tasks RP1-*"]
  MOTION --> LAB
  LAB --> ONNX["policy.onnx"]
  ONNX --> INF["roboparty_inference<br/>ROS 2 node, ONNX Runtime"]
  INF --> DRV["roboparty_motors, roboparty_imu<br/>CAN-FD drivers"]
  FW["RP1_firmware<br/>Linux BSP, USB-CAN bridge"] --> DRV
  DRV --> ROBOT["RP1"]
  JOY["roboparty_joystick<br/>Android console"] --> INF
  DESC -.-> OURS["integrations/rp1 (ours)<br/>audit, sim-to-sim, Rerun"]
  ONNX -.-> OURS
  INF -.->|"configs, policies"| OURS
```

The control architecture in the code. One policy step:

| Stage | What the code does | Rate | Source |
|---|---|---|---|
| Input | Gamepad axes or a `cmd_vel` message give forward speed, side speed and yaw rate. The config clips them. | event | `I:src/ros_interface.cpp:322-329`, `454-456` |
| Perception | IMU over CAN: orientation and angular velocity. Joint angle and speed from the motors. | each period | `I:robots/rp1/robot.yaml:1-6`, `I:src/robot_interface.cpp:214-223` |
| Observation | 6 fields make one frame. The node keeps 3 frames. | 50 Hz | `I:src/obs_manager.cpp:190-246`, `I:src/inference_node.cpp:35-62` |
| Motion policy | ONNX Runtime on one thread with real-time priority 35. | 50 Hz | `I:src/inference_node.cpp:423`, `513-515` |
| Action decoding | Target = default angle + scale x output. A low-pass smooths the target. | 500 Hz (24 DoF), 250 Hz (28 DoF) | `I:src/inference_node.cpp:354-356`, `523-528`, `I:robots/rp1/configs/default.yaml:12` |
| Serial-link solving | The real ankle has two motors on one closed linkage. The code converts joint values to motor values. | each period | `I:src/utils/decouple_rp1.cpp`, `I:robots/rp1/robot.yaml:37-39` |
| Execution | The motors run the PD law on the target. 4 CAN-FD buses. Control thread with real-time priority 45. | 500 Hz | `I:src/inference_node.cpp:358`, `388`, `I:robots/rp1/robot.yaml:14-16` |
| Safety | Fall, joint out of range or a motor silent for 100 ms: the node stops. | each step | `I:src/obs_manager.cpp:203-207`, `225-231`, `I:src/robot_interface.cpp:500-516` |

The figure says 500 Hz. The 24-DoF config agrees: its period is 2 ms. The 28-DoF config has 4 ms.
Sources: `I:robots/rp1_24dof/configs/default.yaml:12`, `I:robots/rp1/configs/default.yaml:12`.

## Inventory

Sizes and push dates: `API`. License: the LICENSE file if we have the clone, else `API` and the file read through it.
"Clone" = the commit in `C:`. Clones are shallow.

| Repository | What it is | Size | Last push | License | Language | Needs to run | Clone |
|---|---|---|---|---|---|---|---|
| `RP1` | The hub: README, citation, figures. | 32 MB | 2026-11-25 | GPL-3.0 | none | Nothing. | submodule `310a5c1` |
| `RP1_description` | MJCF and URDF models with STL meshes for 4 variants. No README. | 210 MB | 2026-11-24 | none | none | A simulator that reads MJCF or URDF. | `third_party/rp1_description` `7b7d807` |
| `roboparty_train` | Workspace file for training: `pyproject.toml`, `uv.lock`, two submodules. | 0.1 MB | 2026-11-18 | none (the README badge says BSD-3) | none | Isaac Lab 3.0.0, Python 3.12, uv, one GPU. | `1d7fa2f` |
| `robolab` | Isaac Lab extension: tasks `RP1-*` and `RPO-*`, robot configs, motion data. | 74 MB | 2026-11-18 | BSD-3-Clause | Python | Isaac Lab 3.0.0. | `5be2222` |
| `rsl_rl` | Fork of RSL-RL 5.5.1 with AMP and symmetry support. | 0.6 MB | 2026-10-27 | BSD-3-Clause text | Python | PyTorch. | `9fb0cc6` |
| `roboparty_deploy` | ROS 2 workspace for the robot: 5 submodules, docs, kernel packages. | 40 MB | 2026-11-20 | GPL-3.0 | Shell | ROS 2 Humble or Jazzy, the robot. | `c774a67` |
| `roboparty_inference` | ROS 2 C++ node: observation, ONNX Runtime, action, safety. Holds the configs and 9 RP1 policies. | 270 MB | 2026-11-27 | GPL-3.0 | C++ | ROS 2, ONNX Runtime 1.21, motors and IMU. | `fd7dfc9` |
| `roboparty_motors` | Motor drivers for 5 motor families over CAN. | 2.2 MB | 2026-11-11 | GPL-3.0 | C++ | CAN hardware. | `015ebe2` |
| `roboparty_imu` | IMU drivers for 2 sensor types. | 1.2 MB | 2026-11-23 | GPL-3.0 | C | The sensor. | `091d11b` |
| `roboparty_navigation` | LiDAR localization (FAST-LIO 2) with an adapter to Nav2. | 0.2 MB | 2026-11-11 | GPL-3.0 | Python | ROS 2, Nav2, a Livox LiDAR. | `ceedc03` |
| `RP1_firmware` | Entry point for the Linux board package and the USB-CAN bridge firmware. | 0.02 MB | 2026-10-08 | GPL-3.0 | none | The RoboPi board. | `1cfbe77` |
| `rp1_hardware` | SolidWorks sources, drawings, board files, harness drawings, part lists. | 444 MB | 2026-11-14 | CERN-OHL-W-2.0, docs CC BY-SA 4.0 | none | CAD and board tools. | no, README by `API` |
| `ROMOMO` | Data sheets, drawings and test reports of the joint modules. No software. | 27 MB | 2026-10-14 | CC-BY-4.0 | none | Nothing. | no, README by `API` |
| `rp_dexhand` | RP Hand: documents, wiring, CAD, URDF and MJCF, SDK entry point. | 2.1 MB | 2026-11-06 | none selected | Python | The hand, CAN-FD. | `338b53f` |
| `rp1_test` | Test rigs, a test dashboard and 18 whole-robot test methods. | 709 MB | 2026-10-19 | Apache-2.0 | Python | Docker, the rigs. | no, README by `API` |
| `roboparty_joystick` | Android operator console with a software stop. | 0.5 MB | 2026-11-10 | GPL-3.0 | Kotlin | Android, the robot. | `991f904` |
| `MimicLite` | Landing page for a motion tracking system. The code is in 4 repositories of other owners. | 14 MB | 2026-10-15 | GPL-3.0 | none | Those 4 repositories. | `8976240` |
| `UFO` | Unsupervised RL for humanoids on mjlab. Supports G1, RP1 and RPO. | 342 MB | 2026-11-23 | CC BY-NC 4.0 | Python | mjlab, PyTorch 2.7.1. The stated runs use 8 GPUs. | no, README by `API` |
| `P-BFM` | Behavior model with depth input, on mjlab. It supports RP1 with 24 joints. | 746 MB | 2026-11-17 | CC BY-NC 4.0 | Python | mjlab 1.4, MuJoCo 3.8, 8 GPUs. | no, README by `API` |
| `I-BFM-Code` | Behavior model for box tasks. G1 code, RP1 training configs. | 57 MB | 2026-11-19 | CC BY-NC 4.0 | Python | MuJoCo, 8 H200 GPUs. | no, README by `API` |
| `PredActor` | Action diffusion for G1. The hub says RP1 support comes later. | 20 MB | 2026-10-28 | MIT | Python | MuJoCo for the evaluation, Isaac Lab for data. | no, README by `API` |
| `INTACT-JEPA` | World model research code. The hub says RP1 support comes later. | 157 MB | 2026-07-30 | MIT | Python | Not read in detail. | no, README by `API` |
| `PartyMimic` | Motion tracking for G1 and RP1 on mjlab. One GPU. Ships `checkpoints/rp1_mlp.pt`. | 328 MB | 2026-11-25 | MIT | Python | mjlab 1.6 or newer, torch 2.9.0. | `0c17a63` |
| `GMR` | Fork of the motion retargeting tool GMR. | 40 MB | 2026-05-28 | MIT | Python | Python 3.10, MuJoCo viewer. | no, README by `API` |
| `human-humanoid-tools` | HHTools: desktop tool that retargets human motion to a robot URDF. | 268 MB | 2026-11-06 | Apache-2.0 | Python | A desktop. | no, README by `API` |
| `legged_lab` | Older Isaac Lab extension for the robot Atom01. No RP1. | 7 MB | 2026-01-07 | Apache-2.0 | Python | Isaac Lab 2.3.1. | `da16d66` |
| `roboparty_xr_teleop` | Arm teleoperation with a PICO headset for the older robot RPO. | 79 MB | 2026-11-06 | GPL-3.0 | Python | ROS 2, the headset, the robot. | no, README by `API` |
| `Party_OS` | Roadmap page of the RoboParty lab with links. | 1.3 MB | 2026-11-28 | GPL-3.0 | Python | Nothing. | `1362d86` |

`PartyMimic` and `Party_OS` are not in the tables of the hub. The citation text names them (`H:README.md:151`).
The organization has 83 public repositories (`gh api orgs/Roboparty/repos`). The table holds the ones that matter for RP1.

Findings of the inventory:

- `rp1_description` and `roboparty_train` have no license. By default all rights stay with the owner. We use them for local evaluation only.
- The three behavior model repositories forbid commercial use.
- The deploy guide for RP1 is "Coming soon" (`C:roboparty_deploy/README.md:23`). The guide for the older robot RPO exists.
- `roboparty_train` has no sim-to-sim script. We searched all clones for "mujoco" and "sim2sim": no script for RP1.
- The hub lists three projects with "RP1 support coming soon" (`H:README.md:118-120`).

## The robot model

A model file tells the simulator the shape, the mass and the motors of each body part.
A wrong value there gives a policy that works in simulation and fails on the robot. Thus we check the files first.

All numbers: `[audit]`, `integrations/rp1/results/model_audit.json`, MuJoCo 4.0.1, one core of an AMD EPYC 75F3.

| File | nq | nv | nu | Bodies | Hinge joints | Motors + position actuators | Mass [kg] | Height [m] | Stand, deploy gains [s] | Stand, stiff gains [s] | Drift, stiff gains [mm] | Time step [ms] | Steps/s, 1 core |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `mjcf/robot_24dof.xml` | 31 | 30 | 24 | 25 | 24 | 24 + 0 | 39.11 | 1.321 | 1.40 | 20 | 28 | 5 | 20,918 |
| `urdf/rp1_24dof.urdf` | 31 | 30 | 24 | 25 | 24 | 24 + 0 | 39.11 | 1.321 | 1.40 | 20 | 27 | 2 | 18,526 |
| `mjcf/robot.xml` | 35 | 34 | 28 | 29 | 28 | 28 + 0 | 40.73 | 1.321 | 1.44 | 20 | 29 | 5 | 18,441 |
| `urdf/rp1.urdf` | 35 | 34 | 28 | 29 | 28 | 28 + 0 | 40.73 | 1.321 | 1.44 | 20 | 29 | 2 | 16,477 |
| `mjcf/robot_hand_fixed.xml` | 35 | 34 | 28 | 63 | 28 | 28 + 0 | 41.35 | 1.321 | 1.43 | 20 | 31 | 5 | 15,925 |
| `urdf/rp1_hand_fixed.urdf` | 35 | 34 | 28 | 63 | 28 | 28 + 0 | 41.35 | 1.321 | 1.43 | 20 | 31 | 2 | 13,954 |
| `mjcf/robot_hand.xml` | 57 | 56 | 40 | 63 | 50 | 28 + 12 | 41.35 | 1.321 | 1.43 | 20 | 31 | 5 | 11,165 |
| `urdf/rp1_hand.urdf` | 57 | 56 | 28 | 63 | 50 | 28 + 0 | 41.35 | 1.321 | 1.43 | 20 | 31 | 2 | 6,811 |

The URDF rows are the URDF files with a free base and motors that our loader adds in memory.
MuJoCo alone loads a URDF file with a fixed base, no motor and armature 0.

![The four variants, MJCF above and URDF below. Each panel: visual geoms left, collision geoms right.](../../integrations/rp1/figures/rp1_variants.png)

| Check | Result for all 8 files | Method |
|---|---|---|
| Mesh loading | 29 to 68 mesh files for each model. 0 absent, 0 without vertices. | `audit_models.mesh_check` |
| Inertia in the XML source | 25 to 63 bodies for each file. 0 invalid: mass above 0, positive definite, triangle rule. | `audit_models.inertia_check_source` |
| Inertia after the compile step | 0 invalid. | `audit_models.inertia_check_compiled` |
| Self-contact at the default pose and at the zero pose | 0 contacts. | `audit_models.self_collision` |
| Stand test, deploy gains | The robot falls after 1.40 to 1.44 s. | `audit_models.stand_test` |
| Stand test, stiff gains (ours: `kp` x 8) | The robot stands 20 s. Drift 27 to 31 mm, tilt 4.4 degrees at most, no motor at its limit. | `audit_models.stand_test` |
| URDF against MJCF, body joints | 0 differences in limits, torque, damping, friction, armature and mass. | `audit_models.compare_urdf_mjcf` |
| URDF against MJCF, body positions at 20 random poses | Largest difference 0.000001 mm. | same |
| URDF against MJCF, `hand` variant | 78 differences, all in the 22 finger joints. | same |

Joints and motors of the 28-DoF model (`D:mjcf/robot.xml:288-315`, `D:urdf/rp1.urdf`).
The right side mirrors the range of the left side for hip roll, knee, shoulder pitch, shoulder roll and elbow.

| Joint (left side) | Range [rad] | Torque limit [N m] | Speed limit in the URDF [rad/s] | Armature [kg m²] |
|---|---|---|---|---|
| Hip pitch | -2.86 to 2.86 | 140 | 13.61 | 0.0291 |
| Hip roll | -0.74 to 2.60 | 140 | 13.61 | 0.0291 |
| Hip yaw | -2.76 to 2.76 | 55 | 16.23 | 0.0088 |
| Knee | -2.83 to 0.06 | 140 | 13.61 | 0.0291 |
| Ankle pitch | -0.78 to 0.61 | 64 | 15.71 | 0.0063 |
| Ankle roll | -0.26 to 0.26 | 64 | 15.71 | 0.0063 |
| Waist roll | -0.70 to 0.70 | 140 | 13.61 | 0.0291 |
| Waist yaw | -2.91 to 2.91 | 140 | 13.61 | 0.0291 |
| Shoulder pitch | -3.40 to 2.35 | 55 | 16.23 | 0.0088 |
| Shoulder roll | -0.47 to 2.90 | 32 | 15.71 | 0.0031 |
| Shoulder yaw | -2.87 to 2.87 | 32 | 15.71 | 0.0031 |
| Elbow | -1.60 to 1.24 | 32 | 15.71 | 0.0031 |
| Wrist roll (24 DoF: the one wrist joint) | -2.56 to 2.56 | 32 | 15.71 | 0.0031 |
| Wrist yaw, wrist pitch (28 DoF only) | -1.22 to 1.22 | 32 | 15.71 | 0.0031 |

All body joints: damping 0.01, friction loss 0.1 N m (`D:mjcf/robot.xml:10`).
All body actuators are torque motors with gear 1. The model has no gains. The gains are in the deploy config.
The 12 hand actuators are position servos with `kp` 50 and `kv` 2 (`D:mjcf/robot_hand.xml`, `[audit]`).

Findings of the audit:

| Finding | Evidence | What it means for us |
|---|---|---|
| The deploy gains cannot hold the robot alone. | `m g h` = 237 N m/rad for 24 DoF. Both ankle pitch gains: 2 x 25 = 50 N m/rad. Fall after 1.40 s. | Normal for a learned walker. Each test needs a policy or stiff gains. |
| URDF and MJCF agree in all values of the body joints. | 0 differences in 3 variants, 0.000001 mm in positions. | Either file is a valid source. |
| The collision shapes differ. | URDF: 22 meshes and 14 cylinders. MJCF: 41 capsules (24 DoF). | Train and test with the MJCF file. It is also faster. |
| MuJoCo does not read `armature` from the URDF. | URDF XML: 0.0031 to 0.0291. Loaded by MuJoCo: 0. | A URDF load without our fix gives joints with too little inertia. |
| The MJCF has no joint speed limit. | URDF: 13.61 to 16.23 rad/s. MJCF: none. | Count speed limit use in each evaluation. We do. |
| The hub names 30 and 42 DoF variants. No model file has the head joints. | `H:README.md:85`. Files: 24, 28, and 28 with 12 hand actuators. | The PRO robot with a head and hands has no full model here. |
| The model is 1.321 m tall. The product page says 1.35 m. | `[audit]`, `P:` | 29 mm are open. We did not find the reason. |
| The model masses agree with the product page. | 39.11 kg and 41.35 kg. Page: "about 39 kg" and "about 41 kg". | Good sign for the mass values. |
| The motor numbers of the training code agree with the module data sheets. | Rated torque 44 and 10 N m, rated speed 80 and 60 RPM: `L:assets/robots/roboparty.py:305-316`, ROMOMO README table. | The motor limits come from test reports. |

## The shipped policies

A policy file is a function. 243 numbers go in, 24 numbers come out, 50 times each second.
The robot code must build the 243 numbers in the exact order of the training.
RoboParty ships no simulator script that does this. Our runner does it from the deploy config.

| File in `I:robots/` | Inputs | Outputs | Config | Kind | We ran it |
|---|---|---|---|---|---|
| `rp1_24dof/models/policy.onnx` | 243 | 24 | `default.yaml` | Velocity command, flat ground | yes |
| `rp1_24dof/models/policy_rough.onnx` | 243 | 24 | `rough.yaml` | Velocity command, rough ground | yes, on a flat floor |
| `rp1_24dof/models/policy_amp.onnx` | 243 | 24 | `amp.yaml` | Velocity command, motion prior (AMP) | yes |
| `rp1_24dof/models/policy_soft.onnx` | 648 | 24 | `soft.yaml` | Velocity command, 8 frames | yes |
| `rp1/models/policy.onnx` | 279 | 28 | `default.yaml` | Velocity command, 28 DoF | yes |
| `rp1/models/policy_rough.onnx` | 279 | 28 | `rough.yaml` | Velocity command, 28 DoF, rough ground | yes, on a flat floor |
| `rp1_24dof/models/policy_interrupt.onnx` | 246 | 24 | `interrupt.yaml` | Walk while the arms follow outside targets (our reading) | no |
| `rp1_24dof/models/policy_wave.onnx` | 126 | 24 | `beyondmimic.yaml` | Motion tracking of `wave.npz` | no |
| `rp1_24dof/models/policy_ufo.onnx` | 646 | 24 | `ufo.yaml` | Behavior model with a latent vector | no |

Result of `[audit]`: 20 seeded episodes of 10 s for each policy and timing. Flat floor, friction 1.0, no pushes.
Errors: |mean speed - command| over the last 8 s, mean over the episodes.

| Policy file | Model | Timing | Episodes | Falls | Error vx [m/s] | Error vy [m/s] | Error yaw rate [rad/s] | Largest torque / limit | Largest joint speed / limit |
|---|---|---|---|---|---|---|---|---|---|
| `rp1_24dof/models/policy.onnx` | 24dof | deploy | 20 | 0 | 0.022 | 0.033 | 0.025 | 0.57 | 0.43 |
| `rp1_24dof/models/policy.onnx` | 24dof | train | 20 | 0 | 0.023 | 0.031 | 0.022 | 0.58 | 0.49 |
| `rp1_24dof/models/policy_rough.onnx` | 24dof | deploy | 20 | 0 | 0.033 | 0.045 | 0.026 | 0.86 | 0.40 |
| `rp1_24dof/models/policy_rough.onnx` | 24dof | train | 20 | 0 | 0.034 | 0.045 | 0.023 | 0.84 | 0.43 |
| `rp1_24dof/models/policy_amp.onnx` | 24dof | deploy | 20 | 0 | 0.072 | 0.100 | 0.065 | 0.98 | 0.83 |
| `rp1_24dof/models/policy_amp.onnx` | 24dof | train | 20 | 0 | 0.071 | 0.101 | 0.066 | 0.97 | 0.86 |
| `rp1_24dof/models/policy_soft.onnx` | 24dof | deploy | 20 | 0 | 0.058 | 0.040 | 0.036 | 0.92 | 0.75 |
| `rp1_24dof/models/policy_soft.onnx` | 24dof | train | 20 | 0 | 0.060 | 0.036 | 0.036 | 0.90 | 0.79 |
| `rp1/models/policy.onnx` | 28dof | deploy | 20 | 0 | 0.029 | 0.036 | 0.019 | 0.66 | 0.43 |
| `rp1/models/policy.onnx` | 28dof | train | 20 | 0 | 0.029 | 0.036 | 0.020 | 0.66 | 0.46 |
| `rp1/models/policy_rough.onnx` | 28dof | deploy | 20 | 0 | 0.032 | 0.040 | 0.016 | 0.81 | 0.46 |
| `rp1/models/policy_rough.onnx` | 28dof | train | 20 | 0 | 0.032 | 0.040 | 0.016 | 0.81 | 0.53 |

- 0 falls in 240 episodes. No motor reached its torque limit in a control step.
- The forward walk at 0.6 m/s gave 0.567 m/s (seed 1001, `policy.onnx`).
- `policy_amp.onnx` stood still for a pure backward command and for both pure side commands.
- The observation and action layout, with file and line, is in the [integration README](../../integrations/rp1/README.md#apiinterface).

![The recording in the Rerun web Viewer: the URDF model at the end of a 12 s walk, the path, the speed and the torque ratio.](../../integrations/rp1/figures/rp1_rerun_viewer.png)

The recording is `$IMV_DATA/rp1/recordings/rp1_24dof_walk.rrd` (39 MB).
The command to view it is in the [integration README](../../integrations/rp1/README.md#quickstart).

## Training on this cluster

The training code is an extension of Isaac Lab. Isaac Lab once needed Isaac Sim, and Isaac Sim needs glibc 2.35.
Isaac Lab 3.0.0 has a second physics engine, Newton with the MuJoCo Warp solver. `roboparty_train` uses it by default.
That path needs no Isaac Sim. So the question was: does it install on glibc 2.34?

| Step | Command | Result here | Evidence |
|---|---|---|---|
| 1 | `uv sync --locked` (upstream) | Stops. `omniverseclient` 2.74.0 has only a `manylinux_2_35` wheel. | `$IMV_LOGS/rp1_isaaclab_native_probe.log` |
| 2 | The same, without `omniverseclient` and `ovstage` | Stops at `usd-optimize` 1.3.1, same reason. | same log |
| 3 | The same, without the three packages | Installs 200 packages, 13 GB. | same log |
| 4 | `isaaclab list_envs --keyword RP` | 17 tasks, 8 of them `RP1-`. | our run on `node-6360` |
| 5 | `train.py --task=RP1-Flat`, 1,024 worlds, 20 iterations | Exit 0, 63 s of training. | Slurm 26016936 |
| 6 | `slurms/rp1_train.sh`: 4,096 worlds, 600 iterations, export | Exit 0. The reward rises. | `[train]` |

The three options that we had to judge, and the one that we found:

| Option | Needs | Blocks | Hours of work | Lost against upstream |
|---|---|---|---|---|
| (a) Isaac Lab with PhysX in a Singularity container | An Isaac Sim 6.2 image and the `physx` extra inside it. | No built image exists today. The upstream README warns that PhysX training can be slow. | 4 to 8 (estimate) | Nothing. But it gains only the Kit viewer. |
| (a2) Isaac Lab with Newton MJWarp, no container (found here) | The install command of step 3. | Nothing for `RP1-Flat`. Other tasks: not tested. | 0, done | Nothing found for `RP1-Flat`. |
| (b) RP1 in `mjlab-agility` with our own velocity task | A robot config, a task config, reward tuning. | Nothing technical. The model runs in MuJoCo Warp, `[audit]`. | 8 to 16 until it walks (estimate) | The motor limit model, 33 tuned reward terms, the symmetry loss, the gravel terrain, the AMP, BeyondMimic and Parkour tasks. |
| (c) RP1 in `mujoco_playground` | A robot scene and a new velocity task. | Our checkout has one legged task, G1 tracking. It has no ONNX export. | 16 to 24 (estimate) | All of (b), and no task to start from. |

Sources for the table: `T:README.md:32`, `94-99`, `157`; `T:uv.lock`; `L:tasks/direct/base/rp1_env_cfg.py:43-213`;
`L:assets/robots/roboparty_actuators.py:83-89`; `L:tasks/direct/base/agents/rp1_agent_cfg.py:54-59`;
[`mujoco_playground.md`](mujoco_playground.md); `ls isaac-sim/singularity/`, `ls ~/containers/`.

Verdict: option (a2) is the best one, and it runs. We did not build (b) or (c).

The proof run `[train]`: task `RP1-Flat`, 4,096 worlds, 600 iterations, seed 1, one A100 40 GB, 1,367 s.

| Series | Mean of the first 60 iterations | Mean of the last 60 iterations |
|---|---|---|
| Mean reward of one episode | -4.72 | 3.94 |
| Mean episode length [steps of 20 ms] | 15.4 | 627 |
| Reward term: linear velocity tracking | 0.005 | 0.303 |
| Reward term: termination penalty | -0.200 | -0.100 |
| Simulation steps per second (all worlds) | 44,121 | 45,724 |

![Reward and episode length of the proof run.](../../integrations/rp1/figures/rp1_train_reward.png)

The proof run alone is "training path verified". It is not a trained policy.
The upstream run length is 9,001 iterations (`L:tasks/direct/base/agents/rp1_agent_cfg.py:19`).
The full run `[full]` has that length. It used 4,096 worlds, seed 1 and one A100 40 GB.
Training took 18,913 s, 2.1 s for each iteration.

| Series, full run `[full]` | Mean of the first tenth | Mean of the last tenth |
|---|---|---|
| Mean reward of one episode | 1.95 | 26.21 |
| Mean episode length [steps of 20 ms] | 437 | 870 |
| Reward term: linear velocity tracking | 0.214 | 0.687 |
| Reward term: yaw rate tracking | 0.226 | 0.641 |

![Reward, episode length and two reward terms of the full run.](../../integrations/rp1/figures/rp1_train_reward_9001.png)

The same job exported the checkpoint with the upstream play script. Our runner then tested the file:

| Policy | PPO iterations | Falls in 20 episodes | Error vx [m/s] | Source |
|---|---|---|---|---|
| Ours, smoke run | 20 | 20 | no episode reached the end | Slurm 26017778 |
| Ours, proof run | 600 | 0 | 0.180 | `[train]`, `integrations/rp1/results/train_proof_sim2sim.json` |
| Ours, full run | 9,001 | 0 | 0.034 | `[full]`, `integrations/rp1/results/train_full_9001_sim2sim.json` |
| Shipped `rp1_24dof/models/policy.onnx` | not stated | 0 | 0.022 | `[audit]` |

These four rows are the best check of our runner. A policy with more training falls less and tracks better.
If our observation order was wrong, the shipped policy would fall too.

Paired test: each policy ran the same 20 seeded commands (seeds 1000 to 1019).
The table gives the difference of the mean velocity error, with a 95 % t interval.
Command: `pixi run --frozen -e pora python integrations/rp1/report_tables.py paired`.

| Axis | Full run minus shipped policy | Full run minus proof run |
|---|---|---|
| Forward speed vx [m/s] | +0.012 (-0.007 to +0.031), worse in 12 of 20 | -0.146 (-0.224 to -0.067), worse in 4 of 20 |
| Side speed vy [m/s] | +0.005 (-0.007 to +0.018), worse in 13 of 20 | -0.078 (-0.127 to -0.029), worse in 4 of 20 |
| Yaw rate [rad/s] | +0.000 (-0.009 to +0.009), worse in 9 of 20 | -0.013 (-0.045 to +0.018), worse in 7 of 20 |

Result: the full run is not distinguishable from the shipped policy on these 20 commands. It is better than the proof run in vx and vy.
Single episodes show one difference. For a slow backward command (vx = -0.18 m/s, seed 1019) our policy stands still.
The shipped policy walks back with an error of 0.011 m/s. We did not find the cause.

## Sim-to-real row for RP1

The rows are the rows of the table in [`SIM2REAL.md`](../SIM2REAL.md), section 15.
The cells describe the task `RP1-Flat` and the deploy node. We read the code. We ran the training with these settings.

| Mechanism | RP1 | Source |
|---|---|---|
| Friction randomized | yes: static 0.3 to 1.6, dynamic 0.3 to 1.2, foot torsional friction 0.005 to 0.2 | `L:tasks/direct/base/base_config.py:152-163`, `L:tasks/direct/base/mdp/events.py:26-54`, `L:tasks/direct/base/rp1_env_cfg.py:246-248` |
| Motor gains randomized | yes: `kp` and `kd` x 0.8 to 1.2 | `L:tasks/direct/base/base_config.py:194-203`, `L:tasks/direct/base/rp1_env_cfg.py:255-257` |
| Mass randomized | yes: torso ±2 kg, limb links x 0.8 to 1.2, torso center of mass ±4 cm | `L:tasks/direct/base/rp1_env_cfg.py:242-245`, `253-254` |
| Armature or joint friction randomized | yes: armature x 0.8 to 1.2, joint friction x 0.8 to 1.2 | `L:tasks/direct/base/base_config.py:204-213`, `L:tasks/direct/base/rp1_env_cfg.py:258-259` |
| Encoder offset randomized | yes: default joint angle ±0.01 rad | `L:tasks/direct/base/mdp/events.py:13-23`, `L:tasks/direct/base/rp1_env_cfg.py:249-251` |
| Observation noise | yes: gyro 0.2, gravity 0.05, joint angle 0.01, joint speed 0.5 | `L:tasks/direct/base/base_config.py:134-140`, `L:tasks/direct/base/rp1_env_cfg.py:222`, `L:tasks/direct/base/base_env.py:264-265` |
| Critic sees more than the actor | yes: base velocity, foot contact and force, air time, foot clearance, joint acceleration, torque | `L:tasks/direct/base/base_env.py:169-180`, `L:tasks/direct/base/rp1_env_cfg.py:224-225` |
| Action delay in training | yes, 0 to 10 ms: 0 to 2 physics steps of 5 ms, new at each reset | `L:assets/robots/roboparty.py:335-336`, `L:tasks/direct/base/base_config.py:259` |
| Model identified from the real robot | partly: motor limits are "measured" and agree with the module test reports. No identification code or data. | `L:assets/robots/roboparty_actuators.py:94`, ROMOMO README table |
| ONNX export | yes | `C:robolab/scripts/rsl_rl/play.py:92-101`, `[train]` |
| Sim-to-sim script for the policy | no script in the stack. Ours: `integrations/rp1/eval_policy.py`. | search in `C:`, `[audit]` |
| Real robot code with safety logic | yes: fall rule, joint range check, motor silence check, real-time threads. Not run by us. | `I:src/obs_manager.cpp:203-207`, `225-231`, `I:src/robot_interface.cpp:500-516` |

RP1 fills 10 of 12 rows with a plain "yes". Of the five repositories in section 15, only `ml-halo` fills more.
The one gap is the sim-to-sim script. Our integration fills it.

## How we can use it

Ranked by value for this repository against effort. "Runs here" names what we ran, not what we read.

| # | Option | What we gain | Evidence that it runs here | Effort | Risk | License effect |
|---|---|---|---|---|---|---|
| 1 | Sim-to-sim test bed: model and shipped policies in plain MuJoCo | A humanoid that walks on CPU. A second robot for our export, Rerun and ROS tools. | `[audit]`: 240 episodes, 0 falls, 67 tests. | Done | The model has no license. The policies are in a GPL repository. | Our code is ours. Do not copy or publish their files. |
| 2 | Upstream training without a container | The full RoboParty pipeline on our cluster. The first working Isaac Lab 3.0.0 here. | `[train]`: 600 iterations, reward -4.72 to 3.94, export. `[full]`: 9,001 iterations. | Done for `RP1-Flat` | Three packages are absent. Other tasks can need them. | `robolab`, `rsl_rl`, Isaac Lab: BSD-3-Clause. `roboparty_train`: none. |
| 3 | Full training run, then our evaluation against the shipped policy | A lesson for `SIM2REAL.md`: train, export, test in a second simulator, compare. | `[full]`: 9,001 iterations, 0 falls in 20 episodes, not distinguishable from the shipped policy. | Done for `RP1-Flat`, one training seed | Low. | Same as 2. |
| 4 | `PartyMimic`: motion tracking for RP1 on mjlab | A tracking policy under MIT. It ships `rp1_mlp.pt`. It fits the `xmimic` lessons. | Not installed. Its lock file has no wheel that needs glibc above 2.34. | 4 to 8 h (estimate) | Its evaluator needs a patched outside repository. Some motion data needs a signed request. | MIT. The motion data has its own terms. |
| 5 | Our own RP1 task in `mjlab-agility`, then a whole-step ONNX file with `exploy` | The observation code inside the policy file, as for Digit V3. | The model runs in MuJoCo Warp, `[audit]`. The task does not exist. | 8 to 16 h (estimate) | Reward tuning for a new robot. It repeats upstream work. | Ours. Take gains from `robolab` (BSD-3-Clause), not from the GPL config. |
| 6 | The deploy node as a pattern for real robot code | Layout strings in a config, policy switch with a smooth start, three safety checks. | Read only. | 2 h to write the pattern down | None. | GPL-3.0: learn from it, copy nothing. |
| 7 | Behavior models: `UFO`, `P-BFM`, `I-BFM-Code`, and `policy_ufo.onnx` | Prompted whole-body behavior, the newest method in the stack. | Not run. | Days, and 8 GPUs for the stated runs | High. | CC BY-NC 4.0: no commercial use. |
| 8 | Isaac Lab with PhysX in a container | Only the Kit viewer and the PhysX path. | No image exists today. | 4 to 8 h | Image build. | NVIDIA terms of Isaac Sim. |
| 9 | RP1 in `mujoco_playground` | Nothing that option 5 does not give. | Not built. | 16 to 24 h | No template, no export. | Ours. |
| 10 | Buy an RP1 | A robot for all of the above. | Not applicable. | Not applicable | The page states no price. The RP1 deploy guide is not out. | Hardware files: CERN-OHL-W-2.0. |

Recommendation:

1. Keep options 1 and 2. They exist and they have tests: `tools/submit.sh slurms/rp1_audit.sh` takes 3 minutes.
2. Do option 3 next. It costs one GPU job and gives the repository its first full humanoid sim-to-sim lesson.
3. Do option 4 after that, if motion tracking is a goal. It is the only RP1 learning code with an MIT license.
4. Do option 5 only if a whole-step ONNX file for a humanoid is necessary.
5. Do not do options 8 and 9. They add no ability.
6. Do not buy the robot now. The rule in `NAVIGATION.md` stays: no source gives a price.

Parts with no role for us now: `rp1_hardware`, `rp1_test`, `RP1_firmware`, `roboparty_joystick`, `roboparty_navigation`, `roboparty_xr_teleop`.
They need the robot. `legged_lab`, `GMR` and `MimicLite` hold no RP1 code.

## Hardware facts

Source of all rows: `P:` (saved copy: `$IMV_DATA/rp1/web/rp1_product.md`). We did not check them.

| Item | RP1 open-source edition | RP1 open-source edition PRO |
|---|---|---|
| Height | 1.35 m | 1.35 m |
| Mass with end effectors and battery | about 39 kg | about 41 kg |
| Standing size | 1350 x 450 x 200 mm | 1350 x 450 x 200 mm |
| Driven joints | 24: legs 2 x 6, waist 2, arms 2 x 5 | 30: legs 2 x 6, waist 2, arms 2 x 7, head 2 |
| End effector | Protective hand | Hand with 6 driven joints |
| Camera | none | 1 RGB camera |
| Compute | RK3588S, optional Orin NX 16 GB | same |
| Top running speed | 4 m/s or less | same |
| Payload | 3 kg | same |
| Peak torque of the largest module | 160 N m | same |
| Battery | 6 Ah, 3 h (measured by the maker), hot swap | same |
| Emergency stop | Remote and body-worn device, three paths | same |
| Price | Not stated. The page gives an email address for two other editions. | Not stated. |

The numbers 24, 28, 30 and 42 of the hub README follow from this table:
24 = 5-joint arms. 28 = 7-joint arms. 30 = 28 and 2 head joints. 42 = 30 and 2 x 6 hand joints.
This is our reading. The hub README gives no list.

The module data sheet table in the ROMOMO README gives two modules (`API`, 2026-11-28):

| Module | Voltage | Gear ratio | Rated speed | Peak speed | Rated torque | Peak torque |
|---|---|---|---|---|---|---|
| RMM10062-2E | 48 V | 22 | 80 RPM | 130 RPM | 44 N m | 160 N m |
| RMM6562-2E | 48 V | 19.5 | 60 RPM | 200 RPM | 10 N m | 35 N m |

The model uses 140 N m for the large joints and 32 N m for the arm joints. Both are below the peak values of the data sheet.

## Limits and edge cases

| Limit or edge case | What to do | Source |
|---|---|---|
| The upstream install command stops on glibc 2.34. | Use `integrations/rp1/install_upstream_train.sh`. It leaves three packages out. | install log, `T:uv.lock` |
| The upstream play script never ends. | Stop it after the export. `slurms/rp1_train.sh` does this. | `IsaacLab-3.0.0/source/isaaclab_rl/isaaclab_rl/entrypoints/common.py:1154-1175` |
| The upstream default logger is wandb. | Pass `--logger=tensorboard` and set `WANDB_MODE=disabled`. | `L:tasks/direct/base/agents/rp1_agent_cfg.py:22` |
| The training writes generated USD files into the `robolab` clone. | Keep the workspace outside of `third_party/`. Ours is in `$IMV_DATA`. | `L:assets/robots/roboparty.py:228-232` |
| MuJoCo loads a URDF with a fixed base and armature 0. | Use `rp1_common.load_urdf_floating`, or the MJCF file. | `integrations/rp1/tests/test_models.py` |
| A NumPy integer does not equal a MuJoCo enum inside `in (...)`. | Convert with `int()` first. Our height helper had this bug. | `integrations/rp1/rp1_common.py`, `geom_z_extent` |
| A Rerun URDF root frame is not the world. | Log the base pose as a transform from the root link frame to a named world frame. | `integrations/rp1/rerun_log.py`, Viewer error text of our first file |
| The 28-DoF and 24-DoF configs use other periods and low-pass factors. | Read them from the config. Never hard-code 500 Hz. | `I:robots/rp1/configs/default.yaml:8-12`, `I:robots/rp1_24dof/configs/default.yaml:8-12` |

## Connection to this repository

| Repo part | Connection | Status |
|---|---|---|
| [`SIM2REAL.md`](../SIM2REAL.md), section 15 | RP1 is a sixth column. It has all mechanisms but the sim-to-sim script. | Row above. Not yet in the file. |
| [`mjlab-agility`](mjlab-agility.md), `slurms/mjlab_rl.sh` | Same solver family (MuJoCo Warp), other framework. We trained the Digit V3 policy here. RP1 comes with nine policy files. | Comparison only |
| [`exploy`](exploy.md), `integrations/exploy/` | The RP1 policies are policy-only files. Our runner is the hand-written code that exploy removes. | Open: option 5 |
| `tools/sim2sim_eval.py` | Same idea for the SO-101 arm. The RP1 runner adds the frame history and the low-pass. | Separate code |
| [`rerun`](rerun.md), section 12 | We used the `animated_urdf` pattern with a 24-joint robot and a moving base. | Done: `integrations/rp1/rerun_log.py` |
| [`xmimic`](xmimic.md), [`xsoma`](xsoma.md), [`ml-halo`](ml-halo.md) | G1 research code. `PartyMimic` is the RP1 code of the same kind, with an MIT license. | Open: option 4 |
| `isaac-sim/singularity/` | Not necessary for RP1 training. The MJWarp path needs no Isaac Sim. | No action |
| [`NAVIGATION.md`](../NAVIGATION.md), "Robot recommendation" | RP1 changes nothing: no price, no RP1 deploy guide. | No action |
| `vla/`, `perception/`, `fundamentals/` | No direct use. RP1 has no manipulation task and no camera in the open edition. | None |

## Feynman loop

| Step | Content |
|---|---|
| Summary | RP1 is a robot that you can read from the screw to the policy. We read it, and we ran the parts that need no robot. The model is sound, the shipped policies walk, the training runs. |
| Analogy | The service manual (Overview). We tested the driver and the driving school in our own simulator. |
| Teach-back question | The robot falls in 1.4 s under the PD law alone, but it walks with the policy. The gains are the same. Why? |
| Answer to check | A standing body tips with 237 N m for each radian. The ankle gains give 50 N m for each radian. The policy moves the joint targets all the time, so the feet push the body back. The PD law holds one fixed pose. |
| Gap check 1 | Can you say why a wrong field order gives no error message? If not, read "The shipped policies". |
| Gap check 2 | Can you say why the training needs no container here? If not, read "Training on this cluster". |
| Gap check 3 | Open: we trained no policy to the end, and nothing ran on a robot. |

## What remains unknown

| Question | Why it is open |
|---|---|
| Price and delivery of an RP1 | The product page gives none. |
| License of `rp1_description` and `roboparty_train` | No LICENSE file. The README badge of `roboparty_train` says BSD-3, which is no grant. |
| Which training config made the shipped policies | No file states it. `rp1_24dof/models/policy.onnx` names PyTorch 2.7.0; the workspace pins 2.11.0. |
| Do the other `RP1-` tasks run here | We ran `RP1-Flat` only. |
| How much the training seed changes the full-run policy | One training seed only. |
| Why our policy stands still for a slow backward command | Seed 1019 of the paired test. Not investigated. |
| Behavior on a real RP1, with pushes or on slopes | No robot. Our evaluation is clean. |
| The 29 mm between the model height and the product page | Not found. |
| Models for the head joints (30 and 42 DoF) | Not in `rp1_description` at `7b7d807`. |
| Source and terms of the motion files in `robolab/data/motions` | The repository is BSD-3-Clause. The files name no source data set. |
| Content of the six papers | We opened the abstract pages of the five arXiv papers. We did not read the papers. |

## Verification

All rows: our Slurm cluster, glibc 2.34, no container. Dates: 2026-11-28 and 2026-11-29.
Run the commands from the repository root, after `source tools/env.sh`: it sets `$IMV_DATA`.
Plain `sbatch` works too with your own options, for example `sbatch -p gpu --gres=gpu:1 slurms/rp1_audit.sh`.

| Check | Command or evidence | Result |
|---|---|---|
| Audit job | `tools/submit.sh slurms/rp1_audit.sh` | Slurm 26017571, `node-037b`, A100 40 GB, 2 min 51 s, status 0. |
| Tests | Step 1 of that job; and `pixi run --frozen -e pora python -m pytest integrations/rp1/tests -q` | 67 passed. In `pora`: 64 passed, 3 skipped. |
| Models | Step 2 | 8 files, tables above. |
| Shipped policies | Step 3 | 240 episodes, 0 falls. |
| Recording | Step 4 | `rerun rrd verify`: no error. Chrome 155 drew it with WebGL2 on the A100; we looked at the picture. |
| MuJoCo Warp | Step 5 | 4,096 worlds. Largest difference to CPU MuJoCo after 20 steps: 1.1e-7. |
| Upstream install | `bash integrations/rp1/install_upstream_train.sh` steps, run by hand first | 200 packages, 13 GB. Log: `$IMV_LOGS/rp1_isaaclab_native_probe.log`. |
| Upstream smoke run | `sbatch` of a first script | Slurm 26016936, A100, 1,024 worlds, 20 iterations, exit 0. |
| Proof run | `tools/submit.sh --export=ALL,SIM2SIM=0 slurms/rp1_train.sh` | Slurm 26017044, `node-037b`, 23 min 54 s, exit 0. |
| Whole training script | `tools/submit.sh --export=ALL,NUM_ENVS=1024,MAX_ITERATIONS=20,REPORT_DIR=$IMV_DATA/rp1/quick slurms/rp1_train.sh` | Slurm 26017778, 2 min 02 s, all 5 steps. |
| Full run | `tools/submit.sh --export=ALL,MAX_ITERATIONS=9001,REPORT_DIR=$IMV_DATA/rp1/full_9001 slurms/rp1_train.sh` | Slurm 26017925, `node-2880`, A100 40 GB, 5 h 17 min, all 5 steps. Its report and its sim-to-sim file are in `integrations/rp1/results/train_full_9001*.json`. |
| Paired test | `pixi run --frozen -e pora python integrations/rp1/report_tables.py paired` | The table above. `test_full_run_files` asserts its statements: 69 tests pass in `pora`, 3 skipped. |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/rp1.md integrations/rp1/README.md` | Exit status 0. |

Both install scripts ran as files on the installed state: exit status 0, 8 `RP1-` tasks listed.
The clone-by-commit steps ran one more time in an empty directory. They gave the pinned commits.
Not run: a full install with the scripts from an empty directory. We did those steps by hand (log above).

## Sources

| Source | What we used | How |
|---|---|---|
| `Roboparty/RP1` at `310a5c1` | README, citation file, figure labels | read in full |
| `Roboparty/RP1_description` at `7b7d807` | All 6 MJCF and 4 URDF files, meshes | loaded and tested |
| `Roboparty/roboparty_inference` at `fd7dfc9` | Node source, 9 configs, 9 RP1 policies | source read, 6 policies run |
| `Roboparty/robolab` at `5be2222`, `Roboparty/rsl_rl` at `9fb0cc6`, `Roboparty/roboparty_train` at `1d7fa2f` | Task `RP1-Flat`, robot config, agent config | read, and run in `[train]` |
| Isaac Lab `v3.0.0` (`e3f7d9f`) | Train and play entry points, delayed actuator | run, partly read |
| `Roboparty/PartyMimic` at `0c17a63` | README, `pyproject.toml`, `uv.lock` | read |
| Other sub-repositories | README and file list | read through the GitHub API |
| <https://roboparty.com/products/RP1> | Hardware table | read with defuddle, 2026-11-29 |
| P-BFM, [arXiv:2610.15833](https://arxiv.org/abs/2610.15833), Wang et al., ICLR 2027 | Title and abstract page | opened |
| I-BFM, [arXiv:2610.06129](https://arxiv.org/abs/2610.06129), Han et al., ICRA | Title and abstract page | opened |
| PredActor, [arXiv:2609.24840](https://arxiv.org/abs/2609.24840), Ye et al., ICRA | Title and abstract page | opened |
| From Hitter to Player, [arXiv:2610.14067](https://arxiv.org/abs/2610.14067), Dong et al., ICRA | Title and abstract page | opened |
| INTACT, [arXiv:2607.26056](https://arxiv.org/abs/2607.26056), Sun, Zhao and Zhang, ICLR | Title and abstract page | opened |
| VIStream, <https://github.com/CN-MingZheLiu/vistream>, Liu, ICRA | Link in the hub README | not opened |

The venues are the ones in `H:README.md:127-132`. We did not check them.
