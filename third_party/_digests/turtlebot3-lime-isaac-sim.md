# turtlebot3-lime-isaac-sim

## Overview

`turtlebot3-lime-isaac-sim` is a 17-part beginner-to-advanced NVIDIA **Isaac Sim 6.2** and **ROS 2 Jazzy** tutorial series built around one mobile manipulator: the **TurtleBot3 Lime** (ROBOTIS Japan).
The robot combines a differential-drive mobile base, a 6-DoF OpenManipulator "SARA" arm with a parallel mimic gripper, an Intel RealSense D435 RGB-D camera, an LDS-01 2D LiDAR, and an IMU.

| Item | Value |
|---|---|
| Upstream | `https://github.com/an-robotics/turtlebot3-lime-isaac-sim.git` |
| Commit | `15eb2f6` (branch `main`) |
| License | Apache-2.0 (`LICENSE`, `NOTICE`; robot packages derived from `ROBOTIS-JAPAN-GIT/turtlebot3_lime`, ported from Humble to Jazzy) |
| Website | <https://an-robotics.github.io/turtlebot3-lime-isaac-sim/> |
| Local submodule | `third_party/turtlebot3-lime-isaac-sim/` |
| Project integration | `isaac-sim/` (transferred algorithms, Singularity containers, Slurm scripts, macOS viewing) |

Every tutorial pairs a **GUI walkthrough** with a **standalone Python script** (`isaac/00_check_setup.py` to `isaac/16_tidy_room.py`) that supports `--headless`, `--test` (automated ground-truth pass/fail verification), and `--record NAME` (headless video/image capture).

## Core Architecture

Upstream runs Isaac Sim 6.2 natively on Ubuntu 24.04 (via a repo-local Python 3.12 `.venv` with bundled ROS 2 Jazzy bridge libraries) alongside a Docker container (`osrf/ros:jazzy-desktop`) holding Nav2, MoveIt 2, `ros2_control`, `slam_toolbox`, Ultralytics YOLO, and `py_trees`.
On the Maxwell cluster (EL9 / glibc 2.34, no Docker daemon), both sides move into **Singularity** containers (`isaac-sim/singularity/`) sharing the compute node network namespace over UDP-only FastDDS.

```mermaid
flowchart LR
    subgraph IS["Isaac Sim 6.2 (Singularity: isaac_sim_62.sif, RTX GPU)"]
        USD["assets/usd/turtlebot3_lime_tuned.usda<br/>+ lime_room + YCB objects"]
        AG["OmniGraph Action Graphs<br/>Clock, DiffDrive, Odom/TF, JointCmd,<br/>D435 RGB-D, RTX LiDAR, IMU"]
        USD --> AG
    end
    subgraph ROS["ROS 2 Jazzy (Singularity: ros2_jazzy_lime.sif)"]
        RSP["robot_state_publisher + scan_fix"]
        NAV["Nav2 + AMCL + slam_toolbox"]
        MOV["ros2_control + MoveIt 2"]
        PER["lime_yolo (Ultralytics YOLO11)"]
        BT["py_trees mission / patrol / tidy"]
        RSP --> NAV
        PER --> BT
        NAV --> BT
        MOV --> BT
    end
    subgraph VIEW["Remote macOS Viewing (SSH tunnel)"]
        WEBRTC["Isaac Sim WebRTC LiveStream"]
        RRD["Rerun Web Viewer (.rrd)"]
        NOVNC["noVNC (RViz2) / Foxglove"]
    end
    AG <-- "FastDDS UDP (config/fastdds.xml)<br/>/clock /cmd_vel /odom /tf /scan /imu<br/>/camera/camera/* /isaac_joint_*" --> ROS
    IS --> WEBRTC
    IS --> RRD
    ROS --> NOVNC
```

| Directory | Role |
|---|---|
| `isaac/` | 18 standalone Python scripts (`00_check_setup.py` .. `16_tidy_room.py`, plus `03_before_after.py`). |
| `isaac/common/` | Reusable helpers: `cli.py`, `paths.py`, `lime.py` (robot constants & `add_lime`), `looks.py` (solid-level mesh painting), `scene.py` (`lime_room` + YCB objects + physics), `sensors.py` (D435, RTX LiDAR, IMU), `graphs.py` (8 OmniGraph builders), `recorder.py` (Replicator MP4/PNG). |
| `assets/urdf/` | Generated `turtlebot3_lime.urdf` + `meshes/d435.dae`. |
| `assets/usd/` | Imported `turtlebot3_lime/turtlebot3_lime.usda` (with `Physics` variants) and tuned override layer `turtlebot3_lime_tuned.usda`. |
| `assets/scenes/` | `lime_room.usda` (6 m × 5 m room, 0.6 m walls, 3 obstacles, 4 YCB objects). |
| `ros2_ws/src/turtlebot3_lime/` | Vendored `turtlebot3_lime_description` & `turtlebot3_lime_moveit_config` ported from Humble to Jazzy (SRDF `home` `joint3` patched from `1.87` to `1.80` inside URDF limit `1.8567`). |
| `ros2_ws/src/lime_isaac_bringup/` | Launch files, Nav2 & `slam_toolbox` configs, pre-built map (`maps/lime_room.*`), `scan_fix.py`, `mission.py`, `lime_bt.py`, `patrol.py`, `tidy.py`. |
| `ros2_ws/src/lime_isaac_moveit/` | `moveit.launch.py`, `JointStateTopicSystem` (`ros2_control` over `/isaac_joint_states` and `/isaac_joint_commands`), `arm_demo.py`. |
| `ros2_ws/src/lime_yolo/` | Ultralytics YOLO ROS 2 node publishing `/detections` (`Detection2DArray`) and `/detections/image`. |
| `docker/` | Upstream `ros_jazzy/Dockerfile`, `entrypoint.sh`, `run_ros.sh`, `ros_clean.sh` (replaced by Singularity in `isaac-sim/singularity/`). |
| `config/fastdds.xml` | UDPv4-only FastDDS profile (avoids shared-memory transport failure across container boundaries). |
| `scripts/`, `tools/` | `setup_isaacsim.sh`, `isaac_env.sh`, `build_ws.sh`, `gen_urdf.sh`, `run_all_checks.sh`, `stop_isaac.sh`. |

## Key Facts

| Item | Value | Source |
|---|---|---|
| Simulator | Isaac Sim `6.2.0.0` (pip `isaacsim[all,extscache]==6.2.0.0`, Python 3.12, PhysX TGS, 60 Hz `dt=1/60`). | `scripts/setup_isaacsim.sh` |
| Mobile base | Differential drive: `WHEEL_RADIUS = 0.06 m`, `WHEEL_BASE = 0.29425 m`, `MAX_WHEEL_SPEED = 8.063 rad/s`, footprint `[-0.205, 0.075] × [-0.165, 0.165] m`. | `isaac/common/lime.py`, `tidy.py` |
| Arm & gripper | 6-DoF OpenManipulator SARA (`joint1`..`joint6`), `ARM_HOME = [0, -1.10, 1.80, 0, 0.98, 0]`, shoulder at `(-0.024, 0, 0.2065)` m, links `L1=0.124, L2=0.1045, L3=0.1625` m; prismatic gripper `[-0.010, 0.019]` m with mimic right finger. Total: 10 DoF. | `lime.py`, `mission.py` |
| Camera | RealSense D435 at `camera_color_optical_frame`: 640×480, `HFOV = 1.211 rad` (69.4°), RGB + aligned `32FC1` depth + `camera_info`; optional 160×120 @ 10 Hz `depth_pcl` for Nav2 costmaps. | `sensors.py`, `graphs.py` |
| LiDAR | RTX LiDAR (`RPLIDAR_S2E` base reconfigured as LDS-01) at `base_scan`: 360 beams/rev, 5 Hz (`1800 Hz` firing), range `0.12 .. 3.5 m`. No-return beams emit `-1.0`. | `sensors.py` |
| IMU | Physics IMU attached to `base_link` offset `+0.033 m` in Z (`imu_link` is massless), `readGravity=True`. | `sensors.py`, `graphs.py` |
| Room & objects | `lime_room`: `x ∈ [-2, 4]`, `y ∈ [-2.5, 2.5]` m; 3 box obstacles (Pillar, Crate, Divider); 4 NVIDIA YCB props (Mug, Banana, Bowl, Mustard Bottle) + Traffic Cone (T11/15) + 2 hidden Bananas (T16). | `scene.py` |
| GPU & VRAM | NVIDIA RTX GPU with ≥12 GB VRAM (peak measured ~3.5 GB in T13/14/16 on RTX 5080, driver 580). On Maxwell: `L40S`, `RTX6000`, or `A6000` (driver `580.178.04`). | `README.md`, `00-setup.md` |
| Disk footprint | ~24 GB Isaac Sim pip env + ~9 GB ROS 2 Jazzy container (~35–40 GB total). | `00-setup.md` |

## Complete 17-Tutorial Map & Connections to This Project

| # | Upstream Script & ROS Stack | Key Concepts Taught | Connected Project Material (`intelligentmachinevision`) |
|---|---|---|---|
| 00 | `00_check_setup.py` | `SimulationApp`, ROS 2 bridge, `/clock`, FastDDS UDP | `isaac-sim/singularity/`, `slurms/isaac_lime_sim.sh` |
| 01 | `01_hello_world.py` | USD stage, prims, `RigidBodyAPI`, `CollisionAPI`, `SimulationManager` | `isaac-sim/tutorials/01_lime_physics_and_control.py` |
| 02 | `02_import_urdf.py` | `URDFImporter`, `fix_base=False`, `merge_fixed_joints=False`, `Physics` variant (`physx`) | `fundamentals/gpu_physics/` (MJCF/URDF/USD comparison) |
| 03 | `03_tune_robot.py`, `03_before_after.py` | Implicit PD/velocity drives, USD deg-vs-rad units, caster `combine_mode="min"`, sphere vs cylinder tyres, solver iterations (64/4), USD override layers | `fundamentals/closed_loop/` (PD vs PID), `isaac-sim/tutorials/01_lime_physics_and_control.py` |
| 04 | `04_hello_robot.py` | `Articulation` API, `DifferentialController`, cosine arm interpolation preventing 47° nose-tipping | `robot_control_mdps/` (quintic splines), `isaac-sim/tutorials/01_lime_physics_and_control.py` |
| 05 | `05_action_graph.py` | OmniGraph visual/scripted execution graphs (`OnPlaybackTick`, `DifferentialController`) | `isaac-sim/lime_lab/sim_backend.py` |
| 06 | `06_ros2_drive.py` | ROS 2 bridge, `/clock`, `/cmd_vel`, 60 Hz real-time rate limiting | `integrations/ros2/`, `third_party/_digests/ros2.md` |
| 07 | `07_odom_tf.py` + `view_robot.launch.py` | `/odom`, `/tf` (`odom -> base_footprint`), `/joint_states`, `robot_state_publisher`, RViz | `isaac-sim/tutorials/02_sensor_fusion_ekf.py` |
| 08 | `08_camera.py` | RealSense D435 pinhole model, USD `-Z/+Y` vs ROS optical `+Z/-Y` (180° X rotation), RGB + `32FC1` depth | PoRA Ch. 6 (`pora_solutions/ch06`), `fundamentals/tsdf_mapping/`, `isaac-sim/tutorials/03_lidar_slam_and_tsdf_map.py` |
| 09 | `09_lidar_imu.py` + `view_sensors.launch.py` | RTX LiDAR (`LDS-01` config) + physics IMU (`readGravity=True`) | PoRA Ch. 12 & 15 (`pora_solutions/ch12`, `ch15`), `isaac-sim/tutorials/02_sensor_fusion_ekf.py` |
| 10 | `10_yolo.py` + `yolo.launch.py` | ROS 2 Ultralytics YOLO11 node, `Detection2DArray`, CPU inference throttled to 5 Hz | PoRA Ch. 10 (`pora_solutions/ch10`), `isaac-sim/tutorials/06_full_autonomy_fusion_rl.py` |
| 11 | `11_make_map.py`, `11_nav2.py` + `navigation.launch.py` | `isaacsim.asset.gen.omap`, ROS map format, Nav2 + AMCL, dynamic obstacle costmap (traffic cone) | PoRA Ch. 4 & 13 (`pora_solutions/ch04`, `ch13`), `isaac-sim/tutorials/03_lidar_slam_and_tsdf_map.py` + `04_rl_navigation_ppo_sac.py` |
| 12 | `12_moveit.py` + `moveit.launch.py` + `arm_demo` | `ros2_control` `JointStateTopicSystem` (`/isaac_joint_states`, `/isaac_joint_commands`), MoveIt 2 OMPL | `robot_control_mdps/`, `reinforcement_learning/` (`SO100RLEnv`), `isaac-sim/tutorials/05_rl_arm_reaching_ppo_sac.py` |
| 13 | `13_all_together.py` + `lime_full.launch.py` + `mission` | Closed-loop pick-and-place: YOLO + depth 3D unprojection + PCA object axis + analytical `top_down_ik` + YCB convexDecomposition + rubber friction + Nav2 | `isaac-sim/tutorials/05_rl_arm_reaching_ppo_sac.py` + `06_full_autonomy_fusion_rl.py` |
| 14 | `14_slam.py` + `slam.launch.py` + `scan_fix` | `slam_toolbox` mapping, `-1.0 -> +inf` scan fix, automated precision/recall map grading | PoRA Ch. 14 (`pora_solutions/ch14`), `third_party/plain_slam_ros2`, `isaac-sim/tutorials/03_lidar_slam_and_tsdf_map.py` |
| 15 | `15_behavior_tree.py` + `patrol` | `py_trees` reactive behavior trees, threaded `Action` with clean Nav2 preemption on low battery | PoRA Ch. 16 (`finite-state-machines`), `isaac-sim/tutorials/06_full_autonomy_fusion_rl.py` |
| 16 | `16_tidy_room.py` + `tidy.launch.py` + `tidy` | Full autonomous multi-object tidy mission: depth floor clustering, dynamic `/known_things` costmap layer, YOLO verification, multi-banana pick-and-place | `isaac-sim/tutorials/06_full_autonomy_fusion_rl.py` |

## Engineering Discoveries & Traps (Verified Upstream)

| Discovery | Measured Effect | Fix in Repo |
|---|---|---|
| USD angular drive units are **per degree**, Python Articulation API uses **per radian** | Wrong gains by $`180/\pi \approx 57.3\times`$ | `angular_gain_to_usd(g) = g * pi / 180` in `03_tune_robot.py`. |
| URDF importer 6.2 leaves `Physics` variant unselected | Robot has no physics / no articulation root | Select `variants=[("Physics", "physx")]` (baked into `turtlebot3_lime_tuned.usda`). |
| PhysX default friction combine mode is `average` | 0-friction casters on default floor brake robot (0.67 m instead of 0.87 m) | Set `PhysxMaterialAPI` friction combine mode to `min` on caster material. |
| Wide cylinder tyre collider scrubs during turns | Turn rate 0.44 rad/s for 0.50 rad/s command (-12%) | Disable cylinder collider, add `purpose="guide"` sphere collider of radius 0.06 m (`0.50 rad/s` exact). |
| Step-jumping arm joint targets tips the mobile base | Reaction torque pitches base up to **47°** onto its nose | Smooth cosine interpolation over 1.5 s (`04_hello_robot.py`) keeps tilt `< 2°`. |
| RTX LiDAR emits `-1.0` for no-return rays (ROS REP 117 expects `+inf`) | `slam_toolbox` turns `-1.0` into phantom points 1 m behind the beam → **137 cm** map drift | `scan_fix.py` converts `< range_min` to `+inf` → drift drops to **7 cm** (2.4 cm at end). |
| Pip-installed Isaac Sim 6.2 ships conflicting `charset_normalizer` C extensions | Core extensions (`isaacsim.core.experimental.prims`) fail at GUI startup | Preload via `zz_preload_charset_normalizer.pth` in `site-packages`. |
| `uv pip install` fails on Isaac Sim 6.2 pre-release deps (`tinyobjloader`, `mujoco-usd-converter`) | Resolution error | Use plain `python -m pip install` inside the container venv. |
| `SimulationApp.close()` can return exit code 0 after an internal failure | Slurm sees job `COMPLETED` even if script failed | Parse `[NN][test] ... PASS` or verify output artifacts explicitly (`tools/run_all_checks.sh`). |
| YCB banana/mug convex hull creates oversized/creeping colliders | Gripper cannot grasp banana; mug slides by itself | Use `convexDecomposition` + 32 solver position iterations + rubber friction `1.0`. |
| Upstream SRDF `home` has `joint3 = 1.87` beyond URDF limit `1.8567` | MoveIt refuses to plan from start state | Patched to `1.80` rad in vendored SRDF and `lime.py`. |

## Cluster Adaptation (DESY Maxwell: Slurm + Singularity + macOS Viewing)

| Upstream Requirement | Maxwell Cluster Reality | Solution in `isaac-sim/` |
|---|---|---|
| Ubuntu 24.04 (glibc 2.39) for Isaac Sim 6.2 | Compute nodes run EL9 (glibc 2.34) | Build Ubuntu 24.04 Singularity image `isaac_sim_62.sif` (`isaac-sim/singularity/isaac_sim_62.def`). |
| Docker for ROS 2 Jazzy (`docker/run_ros.sh`) | No Docker daemon; `singularity-ce 4.5.1` available | Build `ros2_jazzy_lime.sif` (`isaac-sim/singularity/ros2_jazzy_lime.def`) + `run_ros.sh`. |
| Shared host network (`--network host`) | Singularity shares host network by default | Keep `config/fastdds.xml` (UDPv4) + isolate per-user `ROS_DOMAIN_ID=$(( $(id -u) % 100 + 1 ))` and `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`. |
| Read-write container & Omniverse shader caches | `.sif` images are read-only squashfs | Bind writable cache dirs under `/data/dust/user/oezkanay/.cache/isaac_sim/` and colcon overlay under `/data/dust/user/oezkanay/ros2_ws/lime_isaac/`. |
| Local RTX GPU (≥12 GB VRAM, driver 580) | Maxwell `allgpu`/`maxgpu` has `L40S`, `RTX6000`, `A6000` (driver `580.178.04`) | Slurm scripts request `--partition=allgpu --constraint="L40S|RTX6000|A6000"` (avoiding V100 and non-RT GPUs for RTX rendering). |
| Local desktop GUI + RViz2 | Heavy compute on cluster, viewing on macOS laptop | 4 SSH-tunneled modes: (1) Isaac Sim WebRTC LiveStream, (2) Rerun web viewer (`tools/serve_recordings.py` + `.rrd`), (3) noVNC browser RViz2, (4) Foxglove Studio bridge. |

## Verification

| Check | Status | Notes |
|---|---|---|
| Submodule added at `third_party/turtlebot3-lime-isaac-sim` | Verified | Commit `15eb2f6`, clean working tree. |
| Transferred algorithms (`isaac-sim/lime_lab/` + `tutorials/01..06` + `tests/`) | Verified on CPU twin (`pixi`) | Full pytest suite, EKF NEES consistency, RL PPO/SAC/DQN training & fusion ablation, Rerun `.rrd` export. |
| Singularity containers (`isaac_sim_62.sif`, `ros2_jazzy_lime.sif`) | Recipe & Slurm jobs ready | Build via `sbatch slurms/isaac_build_sif.sh` (~35 GB disk, internet required on build node). |
| Isaac Sim 6.2 RTX backend on Maxwell compute node | Ready to run | Submit `sbatch slurms/isaac_lime_sim.sh` after building `isaac_sim_62.sif`. |
