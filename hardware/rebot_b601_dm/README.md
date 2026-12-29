# Seeed Studio reBot-Arm B601-DM: simulation model and safety supervisor

## Overview

This folder models the **Seeed Studio reBot-Arm B601-DM** (<https://www.seeedstudio.com/reBot-Arm-B601-DM-p-6740.html>, SKU `100065783`). It is the target arm for trained RL and VLA policies. The vendor CAD, URDF and MuJoCo MJCF files are in [`third_party/reBot-DevArm`](https://github.com/Seeed-Projects/reBot-DevArm/tree/7c85670dd922af13c16cf90278fb2280b675b00d).

<p align="center">
  
  
</p>

<p align="center">
  <img src="assets/flow_b601-supervisor.png" alt="A policy joint target from the simulation and the gravity and payload torque of the ReBotB601Twin (MuJoCo, vendor MJCF) go into the B601SafetySupervisor: step clamp, joint limits, and stale, overspeed and NaN checks. It writes 7 DamiaoMITCommand records, which are Python objects and no CAN frames. The next step sends them to the real arm through the vendor LeRobot plugin." width="690">
</p>

*Read from left to right. The supervisor also checks for stale, overspeed and NaN input. The dashed arrow is the next step.*

### Vendor data

The vendor gives these values. We read the product page on 2026-11-30.

| Item | reBot-Arm B601-DM | Source |
|---|---|---|
| Arm | 6 joints and 1 gripper. The 6 joints match the 6 degrees of freedom of a gripper pose in $`\mathrm{SE}(3)`$: position and orientation. | `third_party/reBot-DevArm/README.md` line 190 |
| Motors | 3 × Damiao DM4340P and 4 × Damiao DM4310. | Vendor BOM, `third_party/reBot-DevArm/hardware/reBot_B601_DM/readme.md` lines 144-145 |
| Reach | 767 mm with the gripper, 607 mm without it. | Vendor README line 187; product page |
| Payload | 1.5 kg without the gripper. The vendor recommends a working radius below 70 % of the reach (450 mm). | Vendor README lines 185-186; product page; `Performance_Testing.md` in `third_party/reBot-DevArm/hardware/reBot_B601_DM/performance_testing/` |
| Repeatability | < ±0.2 mm. | Vendor README line 189 |
| Weight | ≈ 4.5 kg. | Vendor README line 188 |
| Build | CNC parts of 5052 aluminum. The gripper runs on an MGN9 linear rail. | Vendor BOM lines 105-121 and 150 |
| Licenses | OSHWA certificate `CN000024`. Hardware under CERN-OHL-W-2.0, software under Apache-2.0. | Vendor README lines 9 and 11-12 |

<p align="center">
  
  
</p>

### SO-101 and B601-DM in simulation

| Item | SO-101 | reBot-Arm B601-DM | Source |
|---|---|---|---|
| Motors | 6 × Feetech STS3215 servos | See the vendor data | `third_party/SIM2REAL.md`, section 5 |
| Joints in the model | 5 arm joints and 1 gripper joint | 6 arm joints and 2 finger joints; one finger follows the other | `third_party/mujoco_menagerie/robotstudio_so101/so101.xml` lines 104-222; [`figures/b601_dm_summary.json`](figures/b601_dm_summary.json) key `urdf` |
| Torque limit in the model | 2.94 N·m (actuator force range) | 27 N·m for joints 1-3, 7 N·m for joints 4-6 (URDF effort) | `so101.xml` line 38; key `urdf.joints` |
| Largest sampled reach | 0.444 m: gripper body to the model origin, 900 samples | 0.809 m: tool point to the base, 1,600 samples | Keys `workspace.so101_max_reach_m` and `workspace.max_reach_from_base_m` |

The two reach values use different reference points. Compare them only roughly.

## Core Architecture

| File | Contents |
|---|---|
| [`kinematics_and_twin.py`](kinematics_and_twin.py) | Parses `ReBot_Arm_DM.urdf` and loads `rebotarm_b601_colored.xml` in MuJoCo. It computes FK, the 6 × 6 Jacobian and damped least-squares IK. It also computes Yoshikawa manipulability, link collision spheres and the static holding torque with a payload. `perception/nvblox_lab.py` uses the collision spheres. |
| [`deploy_bridge.py`](deploy_bridge.py) | `DamiaoMITCommand` holds one MIT command per motor, with CAN ids `0x01` to `0x07` set in code. `B601SafetySupervisor` clamps each step and the joint limits. It latches a damped gravity hold on overspeed, non-finite or stale data. It also plans a quintic park ramp. `ReBotB601PolicyBridge` packs joint state into RoboDojo and LeRobot observation dictionaries. |
| [`generate_figures.py`](generate_figures.py) | Runs the simulation checks of the Verification section. It writes the figure and `figures/b601_dm_summary.json`. |

## Prerequisites

| Item | Detail |
|---|---|
| Python environment | `third_party/mujoco_playground/.venv`, with MuJoCo and NumPy. |
| Submodules | `third_party/reBot-DevArm` (URDF and MJCF) and `third_party/mujoco_menagerie` (SO-101 model). |
| For the real arm | The arm, a 24 V supply, the USB-CAN driver board and G-clamps, after the vendor LeRobot guide. The guide names Ubuntu 22.04 or 24.04 on x86, with Python 3.12. |

## Quickstart

Run the simulation checks from the repository root:

```bash
third_party/mujoco_playground/.venv/bin/python hardware/rebot_b601_dm/generate_figures.py
```

The bring-up steps for the arm come from the vendor LeRobot guide (<https://wiki.seeedstudio.com/rebot_arm_b601_dm_lerobot/>, read on 2026-11-30):

```bash
# 1. Install the vendor LeRobot plugins and the motorbridge motor SDK on the workstation:
pip install lerobot-robot-seeed-b601 lerobot-teleoperator-rebot-arm-102 motorbridge

# 2. One-time zero-pose calibration (24 V supply such as the LRS-350-24 on, gripper fully closed, base held by G-clamps):
lerobot-calibrate \
    --robot.type=seeed_b601_dm_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=follower1 \
    --robot.can_adapter=damiao
```

## API/Interface

| Name | Use |
|---|---|
| `ReBotB601Twin().solve_ik_6d(target_pos, target_approach_dir)` | Damped least squares on the position and the approach direction. It returns joint angles, the position error and a success flag. |
| `ReBotB601Twin().gravity_and_payload_torque(q_arm, payload_kg)` | Static holding torque of the 6 arm joints. |
| `B601SafetySupervisor(twin).compute_safe_mit_commands(q_target_raw, q_current, dq_current, obs_age_s=...)` | Returns 7 `DamiaoMITCommand` records and a status dictionary. |
| `ReBotB601PolicyBridge(twin).pack_robodojo_obs(q_arm, gripper_open_m)` | Returns a RoboDojo observation dictionary. |

`B601HardwareConfig` in `deploy_bridge.py` sets these defaults:

| Key | Value |
|---|---|
| `control_hz` | 50.0 |
| `max_step_rad` | 0.06 |
| `max_vel_rads` | 2.5 (the overspeed guard trips at 2.5 times this value) |
| `stale_timeout_s` | 0.15 |
| `damping_only_kd_scale` | 1.5 |

## Verification

### Simulation checks

`generate_figures.py` parses the vendor URDF and loads the vendor MJCF in MuJoCo. Source of the results: [`figures/b601_dm_summary.json`](figures/b601_dm_summary.json).

| Check | Result | Source |
|---|---|---|
| URDF | 6 revolute and 2 prismatic joints. The links weigh 4.93 kg in total; the vendor gives ≈ 4.5 kg. | Key `urdf` |
| IK on a pick-and-place path of 4 waypoints | Errors of 0.354, 0.518, 1.831 and 1.697 mm. | Key `ik_waypoint_errors_mm` |
| IK method | Damped least squares on position and approach direction. It stops at 2 mm position error and a direction error of 0.06 (cross-product norm). Otherwise it reports success up to 5 mm, without a direction check. | `solve_ik_6d` in `kinematics_and_twin.py` |
| Workspace | 1,600 random joint samples. The largest tool-point distance from the base is 0.809 m. | Key `workspace` |
| Static torque with a 1.5 kg payload | Joint 2 needs up to 86.82 % of its 27 N·m limit. The targets reach from 0.22 m to 0.62 m at a height of 0.18 m. | Key `payload_1_5kg_max_j2_utilization_pct` |
| Safety supervisor | A stale observation from step 82 on latches the damped gravity hold. At the last step, each joint is within 0.0045 rad of its step-82 position. | Keys `safety_fault_latched`, `post_fault_drift_rad` |

The static torque has two parts. One is the gravity term of MuJoCo (`qfrc_bias` with the joints at rest). The other is the payload weight at the tool point. The supervisor check uses a simple joint model. The model has hand-set inertias and damping, and it takes the gravity torque from MuJoCo.

The tool point is the `tcp` site of the vendor model. It lies 105 mm behind the fingertips. The path tests the IK and the supervisor, not a grasp. At the grasp pose, the fingertips are below the table top.

![reBot-Arm B601-DM simulation profile](figures/rebot_b601_dm_engineering_profile.png)

| Panel | How to read it |
|---|---|
| (a) | The arm at the start and at the 4 waypoints. The dashed line is the path of the tool point. |
| (b) | One dot for each random joint sample. The dashed line is the working radius that the vendor recommends. |
| (c) | The holding torque as a share of the peak torque (27 and 7 N·m), not of a continuous rating. The dotted line is the limit that the supervisor sets for its gravity feed-forward. Joint 2 crosses it at about 0.6 m, outside the working radius of the vendor. |
| (d) | The target and the simulated angle of joint 2. The green line is the motor torque, 3.3 to 19.9 N·m. The shaded part starts with the stale observation: the supervisor holds the arm and ignores the target. |

### Unit test

| Item | Status |
|---|---|
| The URDF has 6 arm joints and a total mass of 4.8 to 5.1 kg. | Unit test |
| IK reaches one target with an error below 3 mm. | Unit test |
| The payload torque for 1.5 kg is finite for all 6 joints. | Unit test |
| A normal step gives 7 commands, and the first has `kp > 0`. | Unit test |
| An observation that is 0.5 s old latches the damped gravity hold with `kp = 0`. | Unit test |
| The RoboDojo observation holds a 6-joint state. | Unit test |
