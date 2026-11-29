# Seeed Studio reBot-Arm B601-DM — Hardware Integration & Sim-to-Real Deployment

This package integrates the **Seeed Studio reBot-Arm B601-DM** (<https://www.seeedstudio.com/reBot-Arm-B601-DM-p-6740.html>, SKU `100065783`) as our primary **6-DoF + 1-DoF real-world deployment manipulator** for trained RL and Vision-Language-Action (VLA) policies. Full mechanical CAD, URDF, and MuJoCo MJCF assets live in [`third_party/reBot-DevArm`](../../third_party/reBot-DevArm) (digest: [`third_party/_digests/rebot-b601-dm.md`](../../third_party/_digests/rebot-b601-dm.md)).

<p align="center">
  <img src="images/01_rebot_b601_dm_hero.jpg" width="46%" alt="Seeed Studio reBot-Arm B601-DM Assembled Kit" />
  <img src="images/08_rebot_b601_dm_hardware_overview.png" width="49%" alt="reBot-Arm B601-DM Hardware Overview" />
</p>

## 1. Why `reBot-Arm B601-DM` Upgrades Our Sim-to-Real Pipeline

| Specification | Hobby `SO-101` (`Feetech STS3215`) | **Seeed `reBot-Arm B601-DM` (`Damiao QDD`)** | Engineering Advantage |
|---|---|---|---|
| **Kinematic DoF** | 5-DoF arm + 1 jaw (underactuated orientation) | **6-DoF spherical-wrist arm + 1 parallel gripper** | Full $`\mathrm{SE}(3)`$ 6D grasp pose control (`eef_9d` DROID/GR00T ready) |
| **Actuators** | 6× STS3215 serial bus (`2.94 N·m` stall) | **3× `DM-J4340P-2EC` (`27 N·m`) + 4× `DM-J4310-2EC` (`7 N·m`)** | Quasi-direct-drive FOC CAN bus, MIT impedance + gravity feedforward |
| **Reach & Payload** | ~350 mm reach · ~0.2 kg payload | **767 mm reach** (`500+ mm` 70% zone) · **1.5 kg payload** | Handles real YCB objects, mugs, fruit, tools (`RoboLab-120` scale) |
| **Repeatability** | ~2–5 mm (gearbox backlash) | **< ±0.2 mm** (CNC 5052 Al + MGN9 crossed-rack rail) | Reliable fine-clearance insertion & multi-view camera calibration |
| **Open Source** | Open STL + Feetech SDK | **OSHWA `CN000024` · CERN-OHL-W-2.0 CAD + Apache-2.0 SDK** | Complete STEP CAD, URDF, MuJoCo MJCF, Isaac Sim USD, LeRobot plugin |

<p align="center">
  <img src="images/09_rebot_b601_dm_hardware_specs.png" width="48%" alt="reBot-Arm B601-DM Specifications" />
  <img src="images/12_follower_wiring_overview_dm.png" width="48%" alt="reBot-Arm B601-DM Power & USB-CAN Wiring" />
</p>

## 2. Verified Digital Twin, Workspace & Torque Analysis

Running `python hardware/rebot_b601_dm/generate_figures.py` loads the official `ReBot_Arm_DM.urdf` and `rebotarm_b601_colored.xml` directly in **MuJoCo**, verifying 6D DLS IK (`< 1 mm` waypoint error), comparing the 3D reachability cloud against `SO-101`, computing static actuator utilization under a `1.5 kg` rated payload, and testing our `B601SafetySupervisor` under injected telemetry faults:

![reBot-Arm B601-DM Engineering Profile](figures/rebot_b601_dm_engineering_profile.png)

## 3. Workstation Bring-Up & Policy Deployment Commands

```bash
# 1. Install official Seeed B601-DM LeRobot & Damiao CAN drivers on workstation (Ubuntu 22.04 / 24.04):
pip install lerobot-robot-seeed-b601 lerobot-teleoperator-rebot-arm-102 motorbridge

# 2. One-time zero-pose calibration (24V LRS-350-24 on, gripper fully closed, clamped with 2x G-clamps):
lerobot-calibrate \
    --robot.type=seeed_b601_dm_follower \
    --robot.port=/dev/ttyACM0 \
    --robot.id=follower1 \
    --robot.can_adapter=damiao

# 3. Verify digital twin, torque margins, and MIT safety supervisor locally:
third_party/mujoco_playground/.venv/bin/python hardware/rebot_b601_dm/generate_figures.py
```

## 4. Module Map

| File | Description |
|---|---|
| [`kinematics_and_twin.py`](kinematics_and_twin.py) | Parses `ReBot_Arm_DM.urdf`, wraps `rebotarm_b601_colored.xml` in MuJoCo, computes 6D FK/Jacobian/DLS-IK, Yoshikawa manipulability, 3D link collision spheres (used by `perception/nvblox_lab.py`), and `mj_inverse` payload torques. |
| [`deploy_bridge.py`](deploy_bridge.py) | `DamiaoMITCommand` (`0x01..0x07`), `B601SafetySupervisor` (step clamp, overspeed & stale-frame watchdog switching cleanly to damped gravity hold, quintic park ramp), and `ReBotB601PolicyBridge` (RoboDojo XPolicyLab + LeRobot state/action adapters). |
| [`images/`](images/) | 12 official Seeed Studio `reBot-Arm B601-DM` product, actuator, spec, and USB-CAN wiring images + [`manifest.json`](images/manifest.json). |
