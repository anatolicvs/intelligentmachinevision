# Isaac Sim 6.2 × TurtleBot3 Lime Integrated Lab (`isaac-sim/`)

This directory transfers the algorithms and theory you learned across `intelligentmachinevision`
(`fundamentals/closed_loop/`, `fundamentals/tsdf_mapping/`, `pora_solutions/ch12–ch15`,
`robot_control_mdps/`, and `reinforcement_learning/`) onto the **TurtleBot3 Lime** mobile
manipulator from [`third_party/turtlebot3-lime-isaac-sim`](https://github.com/an-robotics/turtlebot3-lime-isaac-sim/tree/15eb2f6abe7946cb8f9ec387d403e49c1b228ae6)
(full digest: `third_party/_digests/turtlebot3-lime-isaac-sim.md`).

Everything is engineered for an **HPC cluster**: **Slurm** for job submission,
**Singularity** instead of Docker, and **remote viewing on macOS** (Rerun 3D web viewer,
Isaac Sim WebRTC LiveStream, noVNC RViz2, and Foxglove Studio).

---

## 1. Architecture & Dual-Backend Design

```mermaid
flowchart LR
    subgraph LEARNED["Learned Modules in intelligentmachinevision"]
        CL["fundamentals/closed_loop<br/>PID, Flat Tracking, LQR"]
        FU["PoRA Ch. 12-15<br/>Bias-Aware EKF, EKF-SLAM, NIS/NEES"]
        MP["fundamentals/tsdf_mapping<br/>TSDF + ESDF depth fusion"]
        RL["reinforcement_learning/<br/>PPOAgent, SACAgent, DQN"]
    end
    subgraph LAB["isaac-sim/lime_lab/ + tutorials/01..06"]
        API["Unified TurtleBot3 Lime API<br/>(URDF/USD geometry + lime_room)"]
        TWIN["--backend twin<br/>Fast CPU/GPU digital twin<br/>(pixi, runs today)"]
        ISAAC["--backend isaac<br/>Isaac Sim 6.2 + ROS 2 Jazzy<br/>(Singularity on an RTX GPU node)"]
    end
    subgraph MAC["Remote Viewing on macOS (SSH tunnel)"]
        RR["Rerun 3D Web Viewer (:9100)"]
        WR["Isaac Sim WebRTC (:8211/:49100)"]
        NV["noVNC RViz2 (:6080) / Foxglove (:8765)"]
    end
    CL --> API
    FU --> API
    MP --> API
    RL --> API
    API --> TWIN
    API --> ISAAC
    TWIN --> RR
    ISAAC --> WR
    ISAAC --> RR
    ISAAC --> NV
```

Why two backends behind one API?
- **`--backend twin`** runs immediately in the repository's `pixi` environment on any login or GPU node — no 24 GB container required to iterate, unit-test, train multi-seed RL policies, run EKF sensor-fusion ablations, or generate 3D Rerun `.rrd` recordings.
- **`--backend isaac`** runs the **exact same tutorial scripts** inside `isaac_sim_62.sif` (Singularity Ubuntu 24.04) on RTX GPU nodes (`L40S`, `RTX6000`, `A6000`), loading `turtlebot3_lime_tuned.usda`, RTX LiDAR, RealSense D435, physics IMU, and ROS 2 Jazzy Action Graphs.

---

## 2. Tutorial Curriculum (`isaac-sim/tutorials/`)

| # | Script | Transferred Project Topic | Lime × Isaac Sim Connection | Key Proof (`--test`) |
|---|---|---|---|---|
| 01 | [`01_lime_physics_and_control.py`](tutorials/01_lime_physics_and_control.py) | `fundamentals/closed_loop/` (PID, flat tracking, LQR) + `robot_control_mdps/` (quintic splines) | Lime 01–05: sphere vs cylinder tyre scrub, caster `combine=min`, smooth arm motion avoiding 47° nose-tipping | Sphere tyres match 0.50 rad/s; PID beats PD gravity sag; closed-loop flatness & LQR beat open-loop under slip. |
| 02 | [`02_sensor_fusion_ekf.py`](tutorials/02_sensor_fusion_ekf.py) | PoRA Ch. 12 & 15 (`BiasAwareLimeEKF`, Joseph covariance, NIS $`\chi^2`$ gating, NEES) | Lime 07 & 09: fuses noisy `/odom` + biased `/imu` gyro + 2D LiDAR landmarks | Recovers injected gyro bias (`0.14 rad/s`), rejects injected 3 m LiDAR outliers, cuts RMSE >3× vs raw odom. |
| 03 | [`03_lidar_slam_and_tsdf_map.py`](tutorials/03_lidar_slam_and_tsdf_map.py) | PoRA Ch. 14 (`LimeEKFSLAM`) + `fundamentals/tsdf_mapping/` (TSDF/ESDF) | Lime 08, 11, 14: RTX LiDAR `-1.0` phantom walls vs `scan_fix` (`+inf`), map precision/recall, D435 depth | `scan_fix` boosts map precision to >95%; EKF-SLAM localizes landmarks; TSDF fuses D435 depth to ESDF clearance. |
| 04 | [`04_rl_navigation_ppo_sac.py`](tutorials/04_rl_navigation_ppo_sac.py) | `reinforcement_learning/` (`PPOAgent`, `SACAgent`, `DQN`) **+ PoRA Ch. 15 EKF Fusion** | `LimeNavEnv` in `lime_room` with selectable `--obs-source {truth, raw_odom, ekf_fused}` | Trains your own `PPOAgent`/`SACAgent`/`DQN` directly; proves EKF-fused observations dramatically beat raw drifting odometry. |
| 05 | [`05_rl_arm_reaching_ppo_sac.py`](tutorials/05_rl_arm_reaching_ppo_sac.py) | `reinforcement_learning/` (`PPOAgent`, `SACAgent`, 19-D `SO100RLEnv` contract) + `robot_control_mdps/` DLS IK | Lime 12–13: 6-DoF OpenManipulator SARA arm vs analytical `top_down_ik` | Analytical IK `< 1 mm`, DLS IK `< 5 mm`, and RL tracking error decreases across training iterations. |
| 06 | [`06_full_autonomy_fusion_rl.py`](tutorials/06_full_autonomy_fusion_rl.py) | Full autonomy stack (FSM/BT + EKF + Occupancy/TSDF + Navigation + Analytical IK + Quintic arm motion) | Lime 13, 15, 16: autonomous banana pick-and-place + corner parking in `lime_room` | All 8 stages complete using EKF-fused pose, base tilt `< 2°`, exports `.rrd` for macOS Rerun viewer. |

---

## 3. Quickstart: Run & Test Today (CPU / Pixi)

From the repository root:

```bash
source tools/env.sh

# 1. Run the full integration test suite
pixi run pytest -q isaac-sim/tests

# 2. Run any tutorial with automatic verification + PNG figures + .npz telemetry
pixi run python isaac-sim/tutorials/01_lime_physics_and_control.py --test
pixi run python isaac-sim/tutorials/02_sensor_fusion_ekf.py --test
pixi run python isaac-sim/tutorials/03_lidar_slam_and_tsdf_map.py --test
pixi run python isaac-sim/tutorials/04_rl_navigation_ppo_sac.py --algo ppo --compare-fusion --test
pixi run python isaac-sim/tutorials/05_rl_arm_reaching_ppo_sac.py --algo ppo --test
pixi run python isaac-sim/tutorials/06_full_autonomy_fusion_rl.py --test

# 3. Export recorded episodes to interactive 3D Rerun (.rrd) files for macOS
third_party/mujoco_playground/.venv/bin/python isaac-sim/tools/export_rerun.py isaac-sim/outputs
```

---

## 4. Cluster Setup: Singularity (Replacing Docker) + Slurm

The compute nodes run EL9 (glibc 2.34) without Docker, while Isaac Sim 6.2 requires
Ubuntu 24.04 (glibc 2.39) and ROS 2 Jazzy. Two Singularity recipes in `isaac-sim/singularity/`
solve this cleanly:

| Image in `$SIF_DIR` (default `~/containers/`) | Definition | Role | Approx. Size |
|---|---|---|---|
| `isaac_sim_62.sif` | [`singularity/isaac_sim_62.def`](singularity/isaac_sim_62.def) | Ubuntu 24.04 + Python 3.12 + Isaac Sim 6.2 (`pip`) + `charset_normalizer` fix + bundled ROS 2 Jazzy bridge + `rerun-sdk` | ~24 GB |
| `ros2_jazzy_lime.sif` | [`singularity/ros2_jazzy_lime.def`](singularity/ros2_jazzy_lime.def) | ROS 2 Jazzy + Nav2 + MoveIt 2 + `slam_toolbox` + Ultralytics YOLO + `py_trees` + `foxglove_bridge` + noVNC/RViz2 | ~9 GB |

### Build the Singularity Containers (One Time)

```bash
# Run from the repository root.
# On a node with internet access (uses SINGULARITY_CACHEDIR, default ~/scache):
bash isaac-sim/singularity/build_containers.sh all
# Or via Slurm if compute nodes have outbound internet:
tools/submit.sh --export=ALL,TARGET=all slurms/isaac_build_sif.sh

# Build the TurtleBot3 Lime ROS 2 workspace into a writable overlay (keeps submodule clean):
isaac-sim/singularity/run_ros.sh build
```

### Lift Heavy Tasks via Slurm

```bash
# Run from the repository root.

# Multi-seed RL training (PPO + EKF sensor fusion) on a GPU node (A100/L40S/H100/H200):
tools/submit.sh --array=0-4 --export=ALL,TASK=nav,ALGO=ppo,OBS_SOURCE=ekf_fused,ITERS=100 slurms/isaac_lime_rl.sh

# 6-DoF SARA arm SAC training on a GPU node:
tools/submit.sh --export=ALL,TASK=arm,ALGO=sac,ITERS=80 slurms/isaac_lime_rl.sh

# Full Isaac Sim 6.2 simulation on RTX GPU (L40S / RTX6000 / A6000):
tools/submit.sh --export=ALL,TUTORIAL=isaac-sim/tutorials/06_full_autonomy_fusion_rl.py,BACKEND=isaac slurms/isaac_lime_sim.sh

# Upstream Tutorial 14 (SLAM) with both Isaac Sim 6.2 + ROS 2 Jazzy Singularity containers:
tools/submit.sh --export=ALL,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/14_slam.py,BACKEND=isaac,WITH_ROS=1,ROS_CMD="ros2 launch lime_isaac_bringup slam.launch.py rviz:=false" slurms/isaac_lime_sim.sh
```

> **GPU class rule:** `tools/submit.sh` reads the marker `# imv-gpu: CLASS` of a script. It adds the partition and the constraint of that class from your site file (`tools/site.example.sh`).
> - **RTX rendering (Isaac Sim 6.2 cameras, RTX LiDAR, WebRTC):** class `rtx`, a GPU with RT cores (`L40S`, `RTX6000`, `A6000`). The driver on our cluster is `580.178.04`, matching upstream Isaac Sim 6.2 testing.
> - **RL training on `--backend twin`:** class `default`, one of `A100`, `L40S`, `H100`, `H200` (never V100 — `torch 2.14+cu130` lacks `sm_70`).

---

## 5. Viewing Cluster Runs Remotely on macOS

Heavy simulation and training stay on the cluster; your MacBook only opens an SSH tunnel and a browser or thin streaming client.

| View Mode | Best For | Cluster Command | macOS Client & URL |
|---|---|---|---|
| **1. Rerun 3D Web Viewer** *(works today!)* | 3D trajectories, EKF 2 $`\sigma`$ ellipses, LiDAR scans, arm stick-figure, D435 RGB/depth, maps, RL curves | `tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=isaac-sim/outputs slurms/isaac_lime_view.sh` | Browser: `http://localhost:9100` |
| **2. Isaac Sim WebRTC LiveStream** | Live photorealistic Isaac Sim 6.2 RTX viewport & GUI | `tools/submit.sh --export=ALL,MODE=webrtc,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/09_lidar_imu.py slurms/isaac_lime_view.sh` | [NVIDIA Isaac Sim WebRTC Streaming Client](https://docs.isaacsim.omniverse.nvidia.com/) → `127.0.0.1` |
| **3. noVNC (RViz2 in Browser)** | Interactive RViz2, Nav2 goals, MoveIt MotionPlanning panel | `tools/submit.sh --export=ALL,MODE=novnc,ROS_LAUNCH="ros2 launch lime_isaac_bringup view_sensors.launch.py" slurms/isaac_lime_view.sh` | Browser: `http://localhost:6080/vnc.html` |
| **4. Foxglove Studio** | Low-bandwidth live ROS 2 topics, TF, `/scan`, `/odom`, camera images | `tools/submit.sh --export=ALL,MODE=foxglove slurms/isaac_lime_view.sh` | Foxglove Studio (macOS app/web) → `ws://localhost:8765` |

### One-Command macOS Tunnel Helper

Copy [`tools/macos_tunnel.sh`](tools/macos_tunnel.sh) to your MacBook (or run it directly if synced), passing the compute node printed in the Slurm log:

```bash
# On your MacBook:
./macos_tunnel.sh gpu-node-1 rerun       # forwards port 9100 -> http://localhost:9100
./macos_tunnel.sh gpu-node-1 webrtc      # forwards 8211 + 49100 -> Isaac Sim WebRTC client
./macos_tunnel.sh gpu-node-1 all         # forwards Rerun, WebRTC, noVNC, Foxglove & TensorBoard
```

Or run the raw one-liner on macOS (e.g. for Rerun on compute node `gpu-node-1`):
```bash
ssh -N -L 9100:gpu-node-1.example.org:9100 login.example.org
```
Then open `http://localhost:9100` in Safari or Chrome.
