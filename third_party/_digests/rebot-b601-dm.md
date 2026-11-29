# Seeed Studio reBot-Arm B601-DM (`reBot-DevArm`)

## Overview

The **Seeed Studio reBot-Arm B601-DM** (SKU `100065783`, catalog `p-6740`) is an OSHWA-certified (`CN000024`), **100% open-source 6-DoF + 1-DoF parallel-gripper desktop manipulator** engineered specifically for Embodied AI, imitation learning (**Hugging Face LeRobot** & **Intel Physical AI Studio**), **NVIDIA Isaac Sim**, **ROS 2**, and **Pinocchio** torque/kinematic control. Unlike hobby Feetech serial-servo arms (`SO-101`, ~0.2 kg payload, gear backlash), the **B601-DM** uses industrial-grade **Damiao (DM) Quasi-Direct-Drive (QDD) brushless CAN actuators** (`3× DM-J4340P-2EC` at the base/shoulder/elbow + `4× DM-J4310-2EC` at the 3-axis spherical wrist and crossed-rack linear-rail gripper), delivering **1.5 kg rated payload**, **767 mm reach**, and **< ±0.2 mm repeatability** at ~4.5 kg arm mass.

| Item | Value |
|---|---|
| Product page | <https://www.seeedstudio.com/reBot-Arm-B601-DM-p-6740.html> (SKU `100065783`, ~$1,499–$1,695 USD assembled kit without PSU) |
| Official hardware/URDF/MJCF repo | `https://github.com/Seeed-Projects/reBot-DevArm.git` (`third_party/reBot-DevArm`, commit `7c85670`) |
| Official Wiki | <https://wiki.seeedstudio.com/rebot_arm_b601_dm_lerobot/> · <https://wiki.seeedstudio.com/rebot_b601_dm_getting_started/> |
| Licenses | Hardware CAD/BOM: **CERN-OHL-W-2.0** (commercial use allowed since May 11, 2026); Firmware/SDK: **Apache-2.0** |
| Local URDF & MuJoCo MJCF | `third_party/reBot-DevArm/Rebot_Arm_description/DM/urdf/ReBot_Arm_DM.urdf` & `DM/mjcf/rebotarm_b601_colored.xml` |
| Downloaded product & wiring images | [`hardware/rebot_b601_dm/images/`](../../hardware/rebot_b601_dm/images/) (12 official photos/schematics + `manifest.json`) |
| Repo deployment package | [`hardware/rebot_b601_dm/`](../../hardware/rebot_b601_dm/README.md) (kinematics, MuJoCo twin, payload torque analysis, Damiao MIT CAN safety bridge, LeRobot/RoboDojo policy adapter) |

## Complete Mechanical & Actuator Architecture

Exact parameters verified directly from `ReBot_Arm_DM.urdf`, `rebotarm_b601_colored.xml`, and `hardware/reBot_B601_DM/readme.md`:

| Joint | Kinematic Role | Actuator Model | CAN Cmd / Fbk ID | URDF Range (rad / deg) | Peak Effort | Link Mass (kg) |
|---|---|---|---|---|---|---|
| `base_link` | Tabletop mounting base | — | — | Fixed | — | `0.8366` |
| `joint1` | Base yaw (`shoulder_pan`) | `DM-J4340P-2EC` (V4) | `0x01` / `0x11` | `[-2.80, +2.80]` (`±160.4°`, sw `±150°`) | `27.0 N·m` | `0.1613` (`link1`) |
| `joint2` | Shoulder pitch (`shoulder_lift`) | `DM-J4340P-2EC` (V4) | `0x02` / `0x12` | `[-3.14, 0.00]` (`-180°..0°`) | `27.0 N·m` | `1.3266` (`link2`, `-0.264 m` upper arm) |
| `joint3` | Elbow pitch (`elbow_flex`) | `DM-J4340P-2EC` (V4) | `0x03` / `0x13` | `[-3.14, 0.00]` (`-180°..0°`) | `27.0 N·m` | `0.8353` (`link3`, `+0.2426 m` forearm) |
| `joint4` | Wrist pitch (`wrist_flex`) | `DM-J4310-2EC` (V4) | `0x04` / `0x14` | `[-1.87, +1.57]` (`-107°..+90°`) | `7.0 N·m` | `0.5200` (`link4`) |
| `joint5` | Wrist yaw (`wrist_yaw`) | `DM-J4310-2EC` (V4) | `0x05` / `0x15` | `[-1.57, +1.57]` (`±90°`) | `7.0 N·m` | `0.3830` (`link5`) |
| `joint6` | Wrist roll (`wrist_roll`) | `DM-J4310-2EC` (V4) | `0x06` / `0x16` | `[-3.14, +3.14]` (`±180°`) | `7.0 N·m` | `0.3663` (`link6`) |
| `finger_left` / `_right` | Crossed-rack MGN9 linear gripper | `DM-J4310-2EC` (V4) | `0x07` / `0x17` | `[0.00, 0.05 m]` per finger (`100 mm` span, mimic `-1`) | `8.0 N` | `0.3882` palm + `2×0.0559` fingers |

Total modeled mass from URDF inertial tags: **`4.929 kg`** (with gripper & fasteners; bare spec `≈ 4.5 kg`). TCP site sits at `(-0.105, 0, 0) m` in `end_link` (`0.15539 m` beyond `link6`), giving **767 mm total reach**.

## Hardware Purchase & Workstation Integration Checklist

| Component | Recommended Part / SKU | Specification & Critical Notes |
|---|---|---|
| **Follower Arm** | `reBot-Arm B601-DM Assembled Kit` (`100065783`) | Ships **without** 24V PSU or G-clamps by default. v1.1 (2026-06-25) includes CNC `02_Base_Reinforcement_Part`, `DM4340P` on J1, and molded XT30 2+2 harnesses. |
| **Follower Power Supply** | Mean Well `LRS-350-24` (`24V / 14.6A`, 350W) or Seeed `p-6874` | Connect via signal/power separation board (`XT30 2+2`). Add **Rebotic Power Discharge / E-Stop Module (`p-6988`)** to absorb regenerative braking spikes! |
| **CAN Interface** | Damiao `USB-to-CAN` Driver Board (`p-6706`, included) | Enumerates on Linux as `/dev/ttyACM0` (`--robot.can_adapter=damiao`) or native `can0` (`socketcan`). Remove `brltty` on Ubuntu so `/dev/ttyUSB*` isn't hijacked. |
| **Leader Arm (Teleop)** | `Star-Arm 102-LD` / `reBot Arm 102` (`p-6765`) + `12V 2A–10A` PSU | Connects over USB-C (`/dev/ttyUSB0`). Supported natively in both LeRobot (`lerobot-teleoperator-rebot-arm-102`) and `physical-ai-studio` (`Star Arm 102-LD Leader`). |
| **Cameras & Mounts** | Wrist: `Intel RealSense D405` or `D435i` / `Orbbec Gemini 2`; Overhead: `D435i` | Official printable STEP mounts in `third_party/reBot-DevArm/hardware/camera-mounts/b601-camera-mounts/` (`D405_305_Mount.step`, `D435_Gemini2_Mount.step`, `UVC32_mount.step`). |
| **Table Clamping** | `2× 6-inch G-clamps` | Mandatory before enabling MIT torque mode; peak J2 torque (`27 N·m`) will tip an unclamped base. |

## Software Ecosystem & Sim-to-Real Comparison: SO-101 vs. reBot B601-DM

```mermaid
flowchart LR
    subgraph TRAIN["Cluster Training & Sim Testbed (DESY Maxwell)"]
        MJ["MuJoCo Twin (rebotarm_b601_colored.xml)<br/>+ Isaac Sim USD + Nvblox ESDF"]
        POL["Trained Policies:<br/>PPO / SAC / ACT / GR00T FlowMatching /<br/>SigmaDistilledVLA / BispectrumVLA"]
        RDJ["RoboDojo XPolicyLab Server<br/>+ RoboLab Smoothness Gate (ISJ / SPARC)"]
        MJ --> POL --> RDJ
    end
    subgraph DEPLOY["Workstation + Physical reBot B601-DM"]
        SAFE["B601SafetySupervisor<br/>Step/Vel Clamp + Gravity Comp +<br/>Stale Frame Watchdog + Park Ramp"]
        CAN["motorbridge / LeRobot Plugin<br/>Damiao USB-CAN (/dev/ttyACM0, 200 Hz MIT)"]
        ARM["Physical reBot-Arm B601-DM<br/>+ Wrist D405 + Overhead D435i"]
        SAFE --> CAN --> ARM
    end
    RDJ -->|"ws:// msgpack or ONNX"| SAFE
```

| Dimension | SO-101 (`Feetech STS3215`) | Seeed `reBot-Arm B601-DM` (`Damiao QDD`) | Impact on Policy Deployment |
|---|---|---|---|
| **Degrees of Freedom** | **5-DoF** arm + 1-DoF jaw (underactuated orientation!) | **6-DoF** spherical-wrist arm + 1-DoF parallel gripper | B601-DM achieves arbitrary SE(3) 6D grasp poses (`eef_9d` DROID/GR00T compatible!). |
| **Actuation & Control Law** | Hobby serial bus servo, position ticks `0..4095`, ~2.9 N·m | QDD brushless FOC CAN motor, **MIT impedance** $`\tau = k_p \Delta q + k_d \Delta \dot q + \tau_{\text{ff}}`$, up to **27 N·m** | True compliant contact, zero-backlash<±0.2 mm precision, and clean gravity compensation. |
| **Payload & Reach** | ~0.2 kg, ~350 mm reach | **1.5 kg** payload, **767 mm** reach | Enables real household objects (YCB fruit, mugs, tools, bins) matching `RoboLab-120` & `urdf2vla`. |
| **LeRobot & Studio Drivers** | `lerobot[feetech]`, `physicalai-so101-plugin` | `lerobot-robot-seeed-b601`, `motorbridge`, `ReBot B601 DM Follower` plugin in `physical-ai-studio` | Drop-in compatible with our existing LeRobot v2.1/v3 and `physicalai fit/export/run` pipeline. |

## Critical Hardware Traps & Safety Rules (Verified from Docs)

1. **Never click "Set CAN ID" in `DMTool` with motors daisy-chained:** Broadcasting a CAN ID write on the shared XT30 2+2 bus overwrites *every* connected motor to the same ID. Configure single motors only if replacing an actuator (kits ship pre-addressed `0x01..0x07`).
2. **Delete stale LeRobot calibration caches before recalibrating:** `~/.cache/huggingface/lerobot/calibration/{robots,teleoperators}` raises a conflict if old JSONs remain. Calibrate B601-DM once at zero pose with **gripper fully closed**.
3. **Smooth MIT ramp-out on stop:** Dropping $`k_p \to 0`$ abruptly lets the 2.16 kg upper/forearm fall under gravity. Always ramp to park pose or maintain $`\tau_{\text{grav}}(q)`$ feedforward with $`k_d`$ damping before power-off (implemented in `hardware/rebot_b601_dm/deploy_bridge.py`).
