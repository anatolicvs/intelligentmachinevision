# Seeed Studio reBot-Arm B601-DM: simulation model and safety supervisor

## Overview

**Status:** simulation and unit tests only. The arm has not arrived: `third_party/SIM2REAL.md` (section 18, item 4) calls it incoming. The code in this folder has no hardware I/O, so it has never moved a motor.

This folder models the **Seeed Studio reBot-Arm B601-DM** (<https://www.seeedstudio.com/reBot-Arm-B601-DM-p-6740.html>, SKU `100065783`). It is the planned real arm for trained RL and VLA policies. The vendor CAD, URDF and MuJoCo MJCF files are in [`third_party/reBot-DevArm`](../../third_party/reBot-DevArm) (digest: [`third_party/_digests/rebot-b601-dm.md`](../../third_party/_digests/rebot-b601-dm.md)).

<p align="center">
  <img src="images/01_rebot_b601_dm_hero.jpg" width="46%" alt="Seeed Studio reBot-Arm B601-DM Assembled Kit" />
  <img src="images/08_rebot_b601_dm_hardware_overview.png" width="49%" alt="reBot-Arm B601-DM Hardware Overview" />
</p>

```mermaid
flowchart LR
    POL["Policy joint target<br/>(simulation only)"] --> SUP["B601SafetySupervisor<br/>step clamp, joint limits,<br/>stale, overspeed and NaN checks"]
    TWIN["ReBotB601Twin<br/>(MuJoCo, vendor MJCF)"] -->|"gravity + payload torque"| SUP
    SUP --> CMD["7 DamiaoMITCommand records<br/>(Python objects, no CAN frames)"]
    CMD -.->|"planned, not built"| ARM["Real arm through the<br/>vendor LeRobot plugin"]
```

### Vendor data

The vendor gives these values. We did not measure them. We read the product page on 2026-11-30.

| Item | reBot-Arm B601-DM | Source |
|---|---|---|
| Arm | 6 joints and 1 gripper. The 6 joints match the 6 degrees of freedom of a gripper pose in $`\mathrm{SE}(3)`$: position and orientation. | `third_party/reBot-DevArm/README.md` line 190 |
| Motors | 3 × Damiao DM4340P and 4 × Damiao DM4310. | Vendor BOM, `third_party/reBot-DevArm/hardware/reBot_B601_DM/readme.md` lines 144-145 |
| Reach | 767 mm with the gripper, 607 mm without it. | Vendor README line 187; product page |
| Payload | 1.5 kg without the gripper. The vendor recommends 70 % of the reach. | Vendor README lines 185-186; product page |
| Repeatability | < ±0.2 mm. | Vendor README line 189 |
| Weight | ≈ 4.5 kg. | Vendor README line 188 |
| Build | CNC parts of 5052 aluminum. The gripper runs on an MGN9 linear rail. | Vendor BOM lines 105-121 and 150 |
| Licenses | OSHWA certificate `CN000024`. Hardware under CERN-OHL-W-2.0, software under Apache-2.0. | Vendor README lines 9 and 11-12 |

<p align="center">
  <img src="images/09_rebot_b601_dm_hardware_specs.png" width="48%" alt="reBot-Arm B601-DM Specifications" />
  <img src="images/12_follower_wiring_overview_dm.png" width="48%" alt="reBot-Arm B601-DM Power & USB-CAN Wiring" />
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
| [`kinematics_and_twin.py`](kinematics_and_twin.py) | Parses `ReBot_Arm_DM.urdf` and loads `rebotarm_b601_colored.xml` in MuJoCo. It computes FK, the 6 × 6 Jacobian and damped least-squares IK. It also computes Yoshikawa manipulability, link collision spheres and payload torques (`mj_inverse`). `perception/nvblox_lab.py` uses the collision spheres. |
| [`deploy_bridge.py`](deploy_bridge.py) | `DamiaoMITCommand` holds one MIT command per motor, with CAN ids `0x01` to `0x07` set in code. It does not encode CAN frames. `B601SafetySupervisor` clamps each step and the joint limits. It latches a damped gravity hold on overspeed, non-finite or stale data. It also plans a quintic park ramp. `ReBotB601PolicyBridge` packs joint state into RoboDojo and LeRobot observation dictionaries. It has no action path and no hardware I/O. |
| [`generate_figures.py`](generate_figures.py) | Runs the simulation checks of the Verification section. It writes the figure and `figures/b601_dm_summary.json`. |
| [`images/`](images/) | 12 vendor product, actuator, spec and USB-CAN wiring images + [`manifest.json`](images/manifest.json). |

## Prerequisites

| Item | Detail |
|---|---|
| Python environment | `third_party/mujoco_playground/.venv`, with MuJoCo and NumPy. |
| Submodules | `third_party/reBot-DevArm` (URDF and MJCF) and `third_party/mujoco_menagerie` (SO-101 model). |
| For the arm (not here yet) | The arm, a 24 V supply, the USB-CAN driver board and G-clamps, after the vendor LeRobot guide. The guide names Ubuntu 22.04 or 24.04 on x86, with Python 3.12. |

## Quickstart

Run the simulation checks and the unit test from the repository root:

```bash
third_party/mujoco_playground/.venv/bin/python hardware/rebot_b601_dm/generate_figures.py
third_party/mujoco_playground/.venv/bin/python -m pytest -q tests/test_integrated_portfolio_suite.py::test_rebot_b601_dm_kinematics_and_safety_interlock
```

`generate_figures.py` writes an absolute figure path into `b601_dm_summary.json`. Make it relative before a commit.

We plan these bring-up steps for the arm. Nobody has run them here. They come from the vendor LeRobot guide (<https://wiki.seeedstudio.com/rebot_arm_b601_dm_lerobot/>, read on 2026-11-30):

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

`B601HardwareConfig` in `deploy_bridge.py` (lines 26-35) sets these defaults:

| Key | Value |
|---|---|
| `control_hz` | 50.0 |
| `max_step_rad` | 0.06 |
| `max_vel_rads` | 2.5 (the overspeed guard trips at 2.5 times this value, line 75) |
| `stale_timeout_s` | 0.15 |
| `damping_only_kd_scale` | 1.5 |

## Verification

### Simulation checks

`generate_figures.py` parses the vendor URDF and loads the vendor MJCF in MuJoCo. Source of the results: [`figures/b601_dm_summary.json`](figures/b601_dm_summary.json).

| Check | Result | Source |
|---|---|---|
| URDF | 6 revolute and 2 prismatic joints. The links weigh 4.93 kg in total; the vendor gives ≈ 4.5 kg. | Key `urdf` |
| IK on a pick-and-place path of 4 waypoints | Errors of 0.354, 0.518, 1.831 and 1.697 mm. | Key `ik_waypoint_errors_mm` |
| IK method | Damped least squares on position and approach direction. It stops at 2 mm position error and a direction error of 0.06 (cross-product norm). Otherwise it reports success up to 5 mm, without a direction check. | `kinematics_and_twin.py` lines 190-251 |
| Workspace | 1,600 random joint samples. The largest tool-point distance from the base is 0.809 m; 70 % of it is 0.566 m. | Key `workspace` |
| Static torque with a 1.5 kg payload | Joint 2 needs up to 86.82 % of its 27 N·m limit. The targets reach from 0.22 m to 0.62 m at a height of 0.18 m. | Key `payload_1_5kg_max_j2_utilization_pct`; `generate_figures.py` lines 64-80 |
| Safety supervisor | A stale observation from step 82 on latches the damped gravity hold. At the last step, each joint is within 0.00457 rad of its step-82 position. | Keys `safety_fault_latch_verified`, `post_fault_drift_rad`; lines 82-102 |

The static torque comes from MuJoCo `mj_inverse` plus the payload weight at the tool point. The supervisor check uses a simple joint model with hand-set inertias (`generate_figures.py` line 95). It takes the gravity torque from MuJoCo, but it steps neither MuJoCo dynamics nor the arm.

![reBot-Arm B601-DM simulation profile](figures/rebot_b601_dm_engineering_profile.png)

Notes on the figure:

- The title says "Verified". Read it as "computed in simulation".
- Panel (b) labels the SO-101 with "~350 mm", but our SO-101 samples reach 0.444 m.
- Panel (c) divides by the peak torque limits (27 and 7 N·m), not by continuous ratings. The 85 % line is a value in the code, not a vendor rating. Joint 2 crosses this line only beyond the shaded 70 % reach band.
- Panel (d) shows the simple joint model, not the arm. "Actual B601-DM q2" means the simulated joint. Around the grasp, this joint oscillates, and the commanded J2 torque changes sign several times.

### Tests and gaps

The unit test `test_rebot_b601_dm_kinematics_and_safety_interlock` in `tests/test_integrated_portfolio_suite.py` covers this folder. It passed on 2026-11-30.

| Item | Status |
|---|---|
| The URDF has 6 arm joints and a total mass of 4.8 to 5.1 kg. | Unit test |
| IK reaches one target with an error below 3 mm. | Unit test |
| The payload torque for 1.5 kg is finite for all 6 joints. | Unit test |
| A normal step gives 7 commands, and the first has `kp > 0`. | Unit test |
| An observation that is 0.5 s old latches the damped gravity hold with `kp = 0`. | Unit test |
| The RoboDojo observation holds a 6-joint state. | Unit test |
| Overspeed guard, non-finite guard, step clamp, park ramp and LeRobot observation keys. | No test |
| CAN frame encoding. | No code |
| Motor ids, gains and the LeRobot commands on the arm. | Not run: no arm |
