# Lesson: LiDAR-Inertial Odometry, SLAM and Localization (`integrations/plain_slam/`)

Source: `plain_slam_ros2` by Naoki Akai, commit `0c4b610`, in [`third_party/plain_slam_ros2`](../../third_party/plain_slam_ros2).
The digest with each equation and each source line is [`third_party/_digests/plain_slam_ros2.md`](../../third_party/_digests/plain_slam_ros2.md).
`P:` means `third_party/plain_slam_ros2/`. "Ours" marks a statement, a number or a check that the repository does not make.
"Measured" numbers come from Slurm job 26017718 (max-wn046, 2026-11-29) or from the tests.
The file [`figures/plain_slam_results.json`](figures/plain_slam_results.json) holds each number of the tables.

---

## Overview

### One-page summary

| Question | Answer |
|---|---|
| What is it? | Three ROS 2 programs in plain C++. They do odometry from a 3D LiDAR and an IMU, SLAM with loop closure, and localization. |
| What do you learn? | 3D scan matching with planes, IMU fusion, drift, loop closure, and how to measure each of them against the truth. |
| What do you need first? | Python, NumPy, the idea of a rotation matrix. [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) helps. |
| How long does it take? | 1 minute for one run. 24 minutes for the full study on Slurm. One afternoon for the exercises. |
| How do you know it is right? | 40 tests check the simulated sensor rig and the metrics. 116 runs with 5 seeds give the tables. |
| What does it add to the repo? | The first lesson that finds a pose from raw 3D points. See "Where this continues the other lessons". |

**The one idea.** The IMU guesses the motion between two scans. The scan corrects the guess against the walls of the last scans.
The corrected poses drift slowly. A pose graph removes the drift when the sensor sees an old place again.

**Plain words for each part.**
Odometry is a step count with a correction: quick, smooth, and wrong by a little more after each metre.
SLAM is odometry plus a memory of places. Localization is the correction against a finished map: no drift, but you need the map.

```mermaid
flowchart LR
    A["explain<br/>digest + this file"] --> B["do<br/>make a bag, start the nodes,<br/>change one parameter"]
    B --> C["observe<br/>ATE, RPE, time for each scan,<br/>figures, Rerun"]
    C -->|"teach back: exercises"| A
```

What we found (measured, details in the section Verification):

| # | Finding | Number (mean of 5 seeds; rows 2, 3 and 11: one run) |
|---|---|---|
| 1 | The LIO with the upstream parameters follows the 132 m path within centimetres. | ATE 5.2 cm, RPE 9.1 mm over 1 s |
| 2 | One scan costs a third of the scan period on one CPU core. | 32.5 ms CPU for each scan, worst wait 81 ms |
| 3 | A pose belongs to the end of its scan, not to its stamp. | ATE 5.7 cm at the end, 10.4 cm at the stamp |
| 4 | The LiDAR noise sets the error. The IMU errors matter little. | Range noise 100 mm: 10.1 cm. IMU errors times 25: 6.4 cm |
| 5 | A coarser scan filter is better and cheaper here. A finer one fails. | 0.4 m: 2.4 cm. 0.05 m: diverged in 4 of 5 seeds |
| 6 | Loose coupling is faster and less exact. | 16.8 cm at 38 % of the CPU time |
| 7 | With the upstream loop parameters the SLAM node breaks the map before lap 1 ends. | ATE 9.5 m in 5 of 5 seeds |
| 8 | With one stricter threshold the pose graph beats the LIO. | 3.5 cm, 1.7 cm below the LIO of the same run |
| 9 | Localization in a saved map has no drift. | 3.2 cm in the map frame, 2.5 cm at the last pose |
| 10 | A LiDAR with one ring (the Lime robot) does not work with this node. | Diverged in 5 of 5 seeds |
| 11 | On a real hand-held recording the LIO stays within decimetres of the reference. | ATE 9 cm on 97 m (06_dynamic_spinning) |

### Where this continues the other lessons

| Lesson | What it taught | What this lesson adds |
|---|---|---|
| [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md) | SLAM with point landmarks in 2D: FastSLAM against EKF-SLAM, with data association. | SLAM with no landmarks: raw 3D points, planes, and a pose graph over keyframes. |
| [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) | Localization in a known 2D grid map with many pose guesses. It can start with no pose. | Localization in a 3D point map with one pose guess. It needs a start pose, and it is exact to centimetres. |
| [`fundamentals/tsdf_mapping/`](../../fundamentals/tsdf_mapping/README.md), `perception/nvblox_lab.py` | A 3D map from depth images and known poses. | The poses. Open: feed them into the TSDF. |
| [`freiburg_ss23.md`](../../third_party/_digests/freiburg_ss23.md), ICP lectures | Scan matching in 2D, point to point. | Point-to-plane matching in 3D with a robust loss, and its failure with one ring. |
| `isaac-sim/lime_lab/sensor_fusion.py` | An EKF that joins wheel odometry and an IMU. | A filter with 24 states that joins an IMU and 10,000 plane distances for each scan. |
| [`integrations/ros2/`](../ros2/smoke_test.sh) | Topics, MCAP bags, the pixi environment `ros`. | A C++ package built with colcon, and a bag player that waits for the node. |
| New here | | Drift as a number (RPE), global consistency as a number (ATE), loop closure that can also break a map. |

### Quick reference

Run each command from `repository root`.
`ROS` means `pixi run --frozen -e ros`, after `source /etc/profile.d/modules.sh && module load maxwell pixi`.

| Stage | Plain words | Source | Test | Our code |
|---|---|---|---|---|
| 1. Scene | One floor of a building with rooms, pillars and a loop corridor. | ours | `test_scene_has_only_static_geoms` | [`scene.py`](scene.py) |
| 2. True motion | A rig goes two times around the loop. It rests 3 s first. | ours | `test_the_rig_is_still_during_the_rest_at_the_start_and_at_the_end` | [`rig.py`](rig.py) `pose_at` |
| 3. LiDAR | 32 rings, 512 columns, 10 turns each second. Each column has its own pose. | `P:src/ros_utils.cpp:131-158` | `test_each_column_is_cast_from_the_pose_of_its_own_time` | [`scene.py`](scene.py) `cast_scans` |
| 4. IMU | True rates and forces at 200 Hz, plus noise, bias and bias walk. | `P:src/imu_preintegrator.cpp:59-78` | `test_imu_integration_returns_the_true_path` | [`rig.py`](rig.py) `ideal_imu`, `add_imu_errors` |
| 5. Bag | Three topics in an MCAP file: cloud, IMU, true pose. | `P:README.md:45-53` | `test_bag_has_the_topics_fields_and_time_order_that_the_node_needs` | [`make_bag.py`](make_bag.py) |
| 6. Replay | Send one scan, wait for the pose, send the next scan. | `P:src/lio_3d_node.cpp:154-200` | repeat check in the study | [`replay.py`](replay.py) |
| 7. Errors | ATE for the whole path, RPE for the drift over 1 s. | Sturm 2012 | `test_ate_of_independent_noise_is_its_standard_deviation` | [`metrics.py`](metrics.py) |
| 8. Study | Ablations with 5 seeds, loop closure, localization. | ours | Slurm job | [`experiments.py`](experiments.py) |

| Task | Command |
|---|---|
| Build the nodes (47 to 73 s, one time) | `ROS bash integrations/plain_slam/build_ws.sh` |
| Run the 40 tests (4 to 8 s) | `ROS python -m pytest -q -p no:cacheprovider integrations/plain_slam/tests` |
| One run with your own values | `ROS python -m integrations.plain_slam.replay --help` |
| All experiments on Slurm | `sbatch slurms/plain_slam.sh` |
| Print the tables of this file | `python3 integrations/plain_slam/tables.py integrations/plain_slam/figures/plain_slam_results.json` |

### Terms

| Term | Meaning |
|---|---|
| LIO | LiDAR-inertial odometry: the pose from scans and IMU samples, with no global map. Node `lio_3d_node`. |
| Scan | One turn of the LiDAR: 16,384 points here. |
| Truth | The pose that the simulator used. The bag carries it on `/sim/truth/pose`. No node reads it. |
| ATE | Absolute trajectory error. Fit the estimated path to the true path with one rigid motion. Take the root mean square of the distances. |
| RPE | Relative pose error. Compare the motion over 1 s in the estimate and in the truth. It shows drift. |
| Drift | Error that grows with the path. An odometry has drift. |
| Keyframe | A scan that goes into a map. |
| Loop edge | "Keyframe A and keyframe B see the same place, and this is their relative pose." GICP finds it. |
| Seed | Start value of the random numbers of the sensor noise. The path is the same for each seed. |
| Locked replay | Our player waits for the answer of the node before it sends the next scan. |
| Diverged | A run with an ATE above 1 m (our rule). |

---

## Core Architecture

### Files and data flow

```mermaid
flowchart TD
    S["scene.py<br/>MuJoCo scene, 55 static geoms"] --> C["cast_scans()<br/>mj_multiRay, one call for each column"]
    R["rig.py<br/>true path, IMU model, LiDAR pattern"] --> C
    C --> K[("clean scans<br/>cache, no noise")]
    K --> M["make_bag.py<br/>adds noise for one seed"]
    R --> M
    M --> B[("MCAP bag<br/>/sim/lidar/points, /sim/imu, /sim/truth/pose")]
    B --> P["replay.py<br/>locked player + recorder"]
    P -->|"IMU, cloud"| L["lio_3d_node<br/>(unchanged upstream binary)"]
    L -->|"pose, deskewed cloud"| G["slam_3d_node<br/>(optional)"]
    L -->|"/pslam/imu_pose"| P
    G -->|"TF map to odom, pose graph"| P
    P --> J["run.json, run.npz"]
    J --> E["experiments.py<br/>seeds, ablations, statistics"]
    E --> F["figures/plain_slam_results.json<br/>figures/0*.png"]
    J --> V["to_rerun.py<br/>one .rrd recording"]
```

| File | Content |
|---|---|
| [`rig.py`](rig.py) | Pure functions: rotations, the path, the IMU model, the LiDAR pattern, the point layout. NumPy only. |
| [`scene.py`](scene.py) | The building as MuJoCo geoms, and the ray casting. |
| [`make_bag.py`](make_bag.py) | Clean scans (cached), then one bag for each seed and noise level. |
| [`replay.py`](replay.py) | Starts the nodes, plays one bag, records the poses, computes the errors of one run. |
| [`metrics.py`](metrics.py) | ATE, RPE, interpolation of the truth, the 95 % interval over seeds. |
| [`experiments.py`](experiments.py) | The study: which runs, in which order, and the statistics. |
| [`plots.py`](plots.py), [`tables.py`](tables.py), [`to_rerun.py`](to_rerun.py) | Figures, the tables of this file, the Rerun recording. |
| [`real_bag.py`](real_bag.py) | Prepares one sequence of the Newer College Dataset for `replay.py`. |
| [`build_ws.sh`](build_ws.sh) | colcon build in a workspace outside the repository. |
| [`tests/`](tests) | 40 tests. |

### The simulated rig

Plain words: we need the truth, so we make the world ourselves.
The building is a box of 32 m by 20 m with an island in the middle. The corridor around the island is the loop.
Six walls with door openings cut the corridor into rooms. Pillars and furniture break the symmetry.

![Top view of the scene, the true path and two estimates](figures/01_scene_and_trajectories.png)

| Item | Value | Source |
|---|---|---|
| Scene | 55 static geoms: walls of 0.2 m, 12 pillars, 14 boxes, 4 ceiling beams, ceiling at 3.2 m | [`scene.py`](scene.py) `scene_primitives` |
| Path | 2 laps, 131.7 m, 112.7 s. Lap 2 runs 5 % nearer to the center. | [`rig.py`](rig.py) `PathConfig` |
| Motion | Top speed 2.2 m/s, turn rate below 22 degrees/s, height ± 0.10 m, roll ± 3 degrees, pitch ± 2 degrees | `test_path_speed_and_rates_stay_in_the_range_of_a_hand_held_rig` |
| Start | 3 s at rest, tilted by 2 and -1.5 degrees. The node needs 1 s at rest for gravity. | `P:src/gravity_direc_estimator.cpp:31` |
| LiDAR | 32 rings from -22.5 to +22.5 degrees, 512 columns, 10 Hz, 0.3 to 40 m, 16,384 points for each scan | [`rig.py`](rig.py) `LidarConfig` |
| LiDAR mount | 0.10 m in front of the IMU and 0.15 m above it, no rotation | [`rig.py`](rig.py) `LidarConfig.t_bl` |
| Range noise (base) | Gaussian, 10 mm, along the ray | [`make_bag.py`](make_bag.py) `BASE_RANGE_SIGMA` |
| IMU | 200 Hz. Gravity 9.79 m/s², the constant of the node. | `P:include/plain_slam/types.hpp:73` |
| IMU errors at factor 1 | Gyro: noise 3.5e-3 rad/s, bias 5e-3 rad/s. Accelerometer: noise 0.025 m/s², bias 0.05 m/s². Slow bias walk. | [`rig.py`](rig.py) `ImuNoise` |
| Stamps | Unix time from 1,700,000,000 s. A scan starts half an IMU period after an IMU sample. | [`make_bag.py`](make_bag.py) `EPOCH`, [`rig.py`](rig.py) `scan_starts` |
| Bag | 455 MB: 1,127 clouds, 22,545 IMU samples, 22,545 true poses | `rig_meta.json` of the bag |

The point format is the generic one of the node (`P:README.md:48-53`).
It has `x`, `y`, `z`, `intensity` as float32 and `timestamp` as float64 in seconds.
The node reads no `ring` field. The points are in time order, because the node takes the IMU window from the first and the last point.
The scan has the skew of a real sensor. The ray casting uses the pose of each column at its own instant.

### One scan in the node

Plain words, in the order of the code (`P:src/lio_3d_interface.cpp:119-267`):

1. Take the IMU samples of this scan. Add them up: this is the predicted pose.
2. Move each point into the frame of the pose at the end of the scan.
3. Keep one point for each cube of 10 cm.
4. For each point, find the nearest map point and the small plane around it.
5. Ask the filter for the pose that makes the points lie on their planes and that agrees with the IMU.
6. Repeat steps 4 and 5 up to 5 times.
7. If the sensor moved 5 m, add this scan to the map and drop the oldest of 10 scans.

The digest has the equations, the default values and the source lines of each step.
See its sections "Stages of the LIO" and "Stages of the SLAM node".

### The player that waits

`ros2 bag play` sends at the recorded rate. The node then loses a scan if the machine is slow for a moment.
The lost scans change with the load, so two runs differ. Our player removes this effect:

| Step | What `replay.py` does | Why |
|---|---|---|
| 1 | It looks for other ROS nodes on its domain and stops if it finds one. | Another job on the machine must not hear our topics. |
| 2 | It sends the IMU samples up to the next cloud. It counts the `/pslam/imu_odom` answers. | The node has used each sample before the scan comes. |
| 3 | It sends the cloud and waits for `/pslam/imu_pose` with the same stamp. | The node gets each scan. The wait is the time for one scan. |
| 4 | With the SLAM node: it waits for the transform `map` to `odom` of that stamp. | The SLAM node sees each scan too. |
| 5 | At the end it reads the CPU time of each node and sends SIGINT. | The SLAM node writes its map at shutdown. |

Measured: two locked runs of the same bag gave the same 1,117 poses, bit for bit (largest difference 0.0 m).
A run with `ros2 bag play` (mode `realtime`) is in the study as a check.

### Ours versus the repository

| Item | Repository | This lesson | Why |
|---|---|---|---|
| ROS version | Tested with Humble on Ubuntu 22.04 (`P:README.md:59`) | Jazzy from RoboStack in the pixi environment `ros` | The environment of this repo. The code builds without a change. |
| Dependencies | Installed with `sudo` (`P:README.md:63-87`) | conda packages: sophus, nanoflann 2.0.1, yaml-cpp, eigen 5.0.1 | No root on the cluster. |
| Build flag | none | `-DEIGEN3_INCLUDE_DIRS=$CONDA_PREFIX/include/eigen3` | Eigen 5 sets no such variable; one target then finds no `Eigen/Core`. |
| Parameters | Edit the files in `config/`, build again (`P:README.md:105`) | A new parameter directory for each run, given as `param_files_dir` | Many runs at the same time, no rebuild. |
| Sensor | Livox Mid-360 defaults | `lidar_type:=sim`, `acc_scale` 1.0, our mount | Our IMU reports m/s². |
| Player | `ros2 bag play` | Locked player (and `ros2 bag play` as a check) | The same result on each machine. |
| Viewer | RViz | Figures and one Rerun recording | No display on the cluster. |
| Truth | none in the package; the README shows a map of the Newer College Dataset | Simulated truth, ATE, RPE, 5 seeds | An error needs a truth. |
| `map_cloud_dir` | `/tmp/pslam_data/` | A directory in `/dev/shm` for each run | The SLAM node clears the directory at start and reads its files often. |
| Loop parameters | `error_average_th` 1.0 | Also 0.5, 0.3, 0.2, 0.1 and "off" | The default broke the map of our building. |
| Source patches | none | None. The directory `patches/` does not exist. | Nothing was necessary. |

---

## Prerequisites

| Item | Value |
|---|---|
| Machine | A DESY Maxwell node. CPU only. The study used 10 runs at the same time. |
| Environment | pixi environment `ros` of the root `pixi.toml` (ROS 2 Jazzy, colcon, MuJoCo 4.0.1). No change to `pixi.toml`. |
| Submodule | `third_party/plain_slam_ros2` at `0c4b610`. The build and the runs write nothing into it. |
| Workspace | `/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws`: `src/` (a link), `build/`, `install/`, `log/`, `data/`, `runs/`, `recordings/` |
| Rerun (optional) | The venv `/data/dust/group/it/crystalsfirst/aytac/rerun_env/venv` with rerun-sdk 0.44.0. Install note: `slurms/object_map_rerun.sh`. |
| Disk | 0.5 GB for the base bag and the cache. The full study writes 19 GB of bags and removes them at its end. |
| ROS domain | Each run sets `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and its own `ROS_DOMAIN_ID`. Never the default 0. |

---

## Quickstart

Each block sets its own variables. Run from the repository root.

1. Build the nodes.

```bash
cd repository root
source /etc/profile.d/modules.sh && module load maxwell pixi
pixi run --frozen -e ros bash integrations/plain_slam/build_ws.sh
```

2. Run the tests.

```bash
cd repository root
source /etc/profile.d/modules.sh && module load maxwell pixi
pixi run --frozen -e ros python -m pytest -q -p no:cacheprovider integrations/plain_slam/tests
```

3. Make one bag (seed 7). The first call ray-casts 18 million rays: 6 s with 12 processes. Later calls read a cache.

```bash
cd repository root
source /etc/profile.d/modules.sh && module load maxwell pixi
BAG=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/data/bags/base_seed7
pixi run --frozen -e ros python -m integrations.plain_slam.make_bag --out $BAG --seed 7 --workers 8
pixi run --frozen -e ros ros2 bag info $BAG
```

4. Play it into the LIO node. The command prints the errors. Use a free domain number from 1 to 101.

```bash
cd repository root
source /etc/profile.d/modules.sh && module load maxwell pixi
BAG=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/data/bags/base_seed7
OUT=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/manual/base_seed7
pixi run --frozen -e ros python -m integrations.plain_slam.replay --bag $BAG --out $OUT --domain 87
```

5. Change one thing and run again. Three examples:

```bash
cd repository root
source /etc/profile.d/modules.sh && module load maxwell pixi
BAG=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/data/bags/base_seed7
RUNS=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/manual
export PLAIN_SLAM_SCRATCH=/dev/shm
# a coarser scan filter
pixi run --frozen -e ros python -m integrations.plain_slam.replay --bag $BAG --out $RUNS/voxel02 --domain 87 \
    --set scan_cloud_preprocess.filter_size=0.2
# the SLAM node with the upstream loop parameters
pixi run --frozen -e ros python -m integrations.plain_slam.replay --bag $BAG --out $RUNS/slam --domain 87 --slam
# the SLAM node with a stricter loop test; keep its map files
pixi run --frozen -e ros python -m integrations.plain_slam.replay --bag $BAG --out $RUNS/slam02 --domain 87 --slam \
    --slam-set loop_closure.error_average_th=0.2 --keep-clouds
```

6. Localize in the map of step 5.

```bash
cd repository root
source /etc/profile.d/modules.sh && module load maxwell pixi
BAG=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/data/bags/base_seed7
RUNS=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/runs/manual
pixi run --frozen -e ros python -m integrations.plain_slam.replay --bag $BAG --out $RUNS/localize --domain 87 \
    --localizer-map $RUNS/slam02/slam_data
```

7. Run the full study on Slurm (24 minutes), or the smoke test (3 minutes).

```bash
cd repository root
sbatch slurms/plain_slam.sh
sbatch --export=ALL,QUICK=1 slurms/plain_slam.sh
```

8. Look at the map and the paths in Rerun. The study writes one recording.

```bash
RRD=/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/recordings/plain_slam_26017718.rrd
/data/dust/group/it/crystalsfirst/aytac/rerun_env/venv/bin/rerun $RRD
```

Without a display, serve the directory and open the page through an SSH tunnel:

```bash
cd repository root
third_party/mujoco_playground/.venv/bin/python tools/serve_recordings.py \
    /data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/recordings --port 9100
# on your laptop: ssh -L 9100:localhost:9100 LOGIN_NODE, then open http://localhost:9100
```

### Exercises (teach back)

Do each exercise first. Then compare with the measured number in the section Verification.

| # | Exercise | How to check |
|---|---|---|
| 1 | Explain to a friend why an IMU alone gives no usable path. Then compute: which position error does a wrong gravity of 0.02 m/s² give after 10 s? | 1.0 m. `test_imu_integration_returns_the_true_path` measures it. |
| 2 | The node stamps a pose with the start of the scan. Find the true time of the pose with ground truth only. | Table "Which time does a pose belong to". Code: `replay.py`, key `ate_rmse_by_time_offset`. |
| 3 | Predict: does the path error grow more with 25 times the IMU errors or with 10 times the range noise? Then run both. | Table "LIO variants", rows `imu_x25` and `range_100mm`. |
| 4 | Halve the voxel size of the scan filter. Predict the error and the CPU time. | Rows `voxel_0.05` and `voxel_0.05_points_50000`. The result surprised us. |
| 5 | Run the SLAM node with the upstream values and open the Rerun recording. At which second does the map break, and where is the rig then? | Figure 02. The red curve jumps at second 42.5. The rig is in the south corridor, before the end of lap 1. |
| 6 | Why can a loop edge be wrong although GICP reports convergence? Read `P:src/gicp.cpp:171-180` and the two thresholds. | Digest, section "Limits and edge cases". |
| 7 | Make a bag with `--rings 1`. Explain the result with the plane fit of stage 5a. | Row `ring1`, figure 07. A ring gives points on a line; a line has no single plane. |
| 8 | Localize with a start pose that is 2 m wrong (`--set initial_pose.translation=[2,0,0]`). What happens, and what would MCL do? | Not measured here. The search gate is 1 m (`estimator.max_correspondence_dist`). |
| 9 | Teach back: what is the difference between ATE and RPE? Which one does loop closure improve? | ATE. Compare the columns of the table "SLAM variants" with the RPE of the LIO. |

---

## API/Interface

| Command or function | Input | Output |
|---|---|---|
| `python -m integrations.plain_slam.make_bag --out DIR --seed N [--imu-scale F] [--range-sigma M] [--rings N] [--gravity G] [--quick]` | Seed and noise levels | A ROS 2 bag (MCAP) with `rig_meta.json` |
| `python -m integrations.plain_slam.replay --bag DIR --out DIR --domain N [--set K=V] [--slam] [--slam-set K=V] [--localizer-map DIR] [--mode locked or realtime] [--keep-clouds]` | One bag, parameter changes | `run.json`, `run.npz`, node logs, the two parameter files |
| `python -m integrations.plain_slam.experiments --out DIR [--workers N] [--domain-base N] [--seeds ...] [--only NAME ...] [--quick]` | The study plan | `figures/plain_slam_results.json` |
| `python -m integrations.plain_slam.plots --runs DIR --results FILE --out DIR` | A study | `0*.png` |
| `python -m integrations.plain_slam.to_rerun --runs DIR --out FILE.rrd` (Rerun venv) | A study | One recording |
| `python3 integrations/plain_slam/tables.py FILE.json` | The results file | The tables of this file |
| `rig.pose_at(cfg, t)` | Path settings, times | True position and rotation |
| `rig.ideal_imu(cfg, t, gravity)` | Path settings, times | Gyro and accelerometer readings without errors |
| `rig.add_imu_errors(gyro, accel, dt, noise, scale, rng)` | Readings, error model, factor | Readings with errors, the bias of each sample |
| `rig.points_from_ranges(lidar, ranges, cos, start, sigma, rng)` | True ranges of one scan | Point array in the layout of the message |
| `scene.cast_scans(path, lidar, starts)` | Scan start times | True ranges and incidence cosines |
| `metrics.ate(est_pos, ref_pos)` | Two paths | RMSE, mean, maximum, the aligned path |
| `metrics.rpe(est_pos, est_rot, ref_pos, ref_rot, pairs)` | Two pose lists, index pairs | Translation RMSE, rotation mean |
| `metrics.summary(values)` | One value for each seed | Mean, standard deviation, 95 % interval |
| `replay.run(bag, out, domain, lio_set, slam, slam_set, localizer_map, mode)` | The same as the command | The content of `run.json` |

Topics of the bag (inputs of the node):

| Topic | Type | Content |
|---|---|---|
| `/sim/lidar/points` | `sensor_msgs/msg/PointCloud2` | 24 bytes for each point: `x`, `y`, `z`, `intensity` (float32), `timestamp` (float64, s) |
| `/sim/imu` | `sensor_msgs/msg/Imu` | Angular rate in rad/s, specific force in m/s². No orientation. |
| `/sim/truth/pose` | `geometry_msgs/msg/PoseStamped` | True pose of the IMU frame in the world, 200 Hz |

Keys of `run.json` (one run):

| Key | Content |
|---|---|
| `lio`, `slam_online` | `ate_rmse`, `ate_max`, `rpe_trans_rmse`, `rpe_rot_mean_deg`, `rot_err_mean_deg`, `end_error_percent`, `diverged` |
| `ate_rmse_by_time_offset` | ATE when a pose belongs to the start, the middle or the end of its scan |
| `latency_ms`, `cpu_ms_per_scan`, `cpu_load_percent`, `peak_rss_mb` | Time and memory of the nodes |
| `graph`, `slam_map_pcd`, `lio_map_points` | Keyframes, loop edges, map sizes |
| `events`, `log_counts` | Waits that ran out, warnings of the nodes |

---

## Verification

All rows: 2026-11-29, DESY Maxwell, CPU only.

| Check | Command | Result |
|---|---|---|
| Build from an empty workspace | `pixi run --frozen -e ros bash integrations/plain_slam/build_ws.sh` | 4 executables, no source change. 73 s on max-wng012 and 47 s in job 26018196 on max-wn155, each from an empty workspace. |
| Submodule stays clean | `git -C third_party/plain_slam_ros2 status --short` | No output. No `build/`, `install/` or `log/` in the repository from this lesson. |
| Tests | `pixi run --frozen -e ros python -m pytest -q -p no:cacheprovider integrations/plain_slam/tests` | 40 passed in 7 s. |
| Smoke test on Slurm, new workspace | `sbatch --export=ALL,QUICK=1,PLAIN_SLAM_WS=... slurms/plain_slam.sh` | Job 26018196 on max-wn155 (AMD EPYC 9554): build in 47 s, 40 tests passed, ray casting in the job. 22 runs, 7 figures, 1 recording. 2 min 22 s, exit code 0. |
| Full study on Slurm | `sbatch slurms/plain_slam.sh` | Job 26017718 on max-wn046: 40 tests passed, 116 runs, 7 figures, 1 recording. 23 min 28 s, exit code 0. |
| The same study a second time | `sbatch --export=ALL,STEPS="build test study" slurms/plain_slam.sh` | Job 26017351, 21 min 55 s: 98 of 100 runs give the same ATE as in job 26017718. Two SLAM runs differ. |
| Repeat of one run | Two serial runs of the base bag | 1117 poses, largest difference 0.0 m. |
| Other ROS nodes on the machine | `replay.py` looks at its domain before it starts | The three jobs used the domains 78 to 87, 56 to 65 and 67 to 76. No run found another node. Another ROS job used domain 41 on max-wng012 during our tests there (domains 87 to 99). |
| Real recording | `python -m integrations.plain_slam.replay --bag .../newer_college/06_dynamic_spinning/ros2_compact ...` | ATE 9.3 cm against the reference of the data set. |
| Rerun recording | `rerun rrd stats FILE.rrd` | 99 chunks, 33 entity paths, 7,924 rows; 418,168 map points. No viewer opened the file. |
| Style of this file | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py integrations/plain_slam/README.md` | 0 `long`. |

The smoke test wrote `figures/quick/`. This file does not use those files.

### Measured results

Job 26017718 ran on max-wn046 (Intel Xeon E5-2640 v4, 2.40 GHz).
It made 110 pool runs, 5 serial runs and 1 mapping run in 23 minutes.
A cell with "±" holds the mean over 5 seeds and the half width of the 95 % Student t interval.
The range of the seeds follows in brackets.
The seeds change the sensor noise only. The path and the scene are the same.

#### Base run, runtime and CPU load

The serial runs ran alone on the node, before the pool. Seed 0.

| Run | Scans used | ATE RMSE [cm] | Time from scan to pose [ms]: mean, median, p95, max | CPU LIO [ms for each scan] | CPU load LIO [% of one core] | CPU SLAM [ms for each scan] | Peak memory LIO, SLAM [MB] |
|---|---|---|---|---|---|---|---|
| `serial_base_a` | 1117 of 1127 | 5.70 | 31.1, 29.1, 42.5, 81.4 | 32.5 | 32 | nan | 55, nan |
| `serial_base_b` | 1117 of 1127 | 5.70 | 31.0, 29.1, 42.3, 78.8 | 32.4 | 32 | nan | 57, nan |
| `serial_slam_err0.2` | 1117 of 1127 | 3.59 | 31.2, 29.2, 42.4, 79.7 | 32.6 | 32 | 18.5 | 54, 98 |
| `serial_slam_default` | 1117 of 1127 | 924.26 | 31.4, 29.3, 42.7, 79.3 | 33.3 | 33 | 48.9 | 55, 127 |
| `serial_realtime` | 1117 of 1127 | 5.70 | not measured | 34.5 | 34 | nan | 59, nan |

| Check | Result |
|---|---|
| Repeat | `serial_base_a` and `serial_base_b`: the same 1117 poses, largest difference 0.0 m. |
| `ros2 bag play` at rate 1 | ATE 5.70 cm, 0 of 1127 scans got no pose. The locked player gave 5.70 cm. |
| Second study | Job 26017351 ran 20 of the 22 variants earlier. All 70 LIO and localization runs: the same ATE to the last digit. |
| Second study, SLAM runs | 28 of 30 runs: the same ATE. One `slam_noloop` run differs by 0.03 mm, one diverged `slam_default` run by 0.25 m. |
| Pool against serial | The pool shares the node between 10 runs. CPU for each scan: 42.7 ms in the pool, 32.5 ms alone. |

How to read the time columns: "time from scan to pose" includes the transport of 393 kB between two processes.
"CPU" is the process time of the node divided by the scans. Compare the CPU column of the pool tables row against row only.

![Time for each scan, and the pose time test](figures/06_timing_and_pose_time.png)

#### Which time does a pose belong to?

| Truth taken at | ATE RMSE of the base run [cm] |
|---|---|
| The header stamp (start of the scan) | 10.37 |
| The middle of the scan | 7.06 |
| The end of the scan (stamp + 0.1 s) | 5.70 |

The node integrates the IMU samples of the whole scan before it matches (`P:src/lio_3d_interface.cpp:187-190`).
Thus all error numbers of this lesson compare a pose with the truth at the scan end.

#### LIO: sensor noise, voxel size, coupling, gravity, one ring

| Variant | Value | ATE RMSE [cm] | ATE minus base, same seed [cm] | RPE over 1 s [mm] | Rotation error [deg] | End error [% of path] | CPU for each scan [ms] | Diverged | Not converged (scans) |
|---|---|---|---|---|---|---|---|---|---|
| `base` | upstream defaults | 5.2 ± 0.9 (4.4 to 6.1) | base | 9.1 ± 0.5 (8.5 to 9.6) | 0.24 ± 0.02 (0.21 to 0.25) | 0.11 ± 0.01 (0.10 to 0.13) | 42.7 ± 0.7 (42.1 to 43.5) | 0 of 5 | 0 ± 0 (0 to 0) |
| `imu_x0` | 0 | 4.9 ± 0.2 (4.6 to 5.1) | -0.3 ± 0.9 (-1.1 to 0.6) | 9.3 ± 0.3 (9.0 to 9.7) | 0.22 ± 0.02 (0.20 to 0.24) | 0.11 ± 0.01 (0.10 to 0.11) | 42.4 ± 0.4 (41.9 to 42.6) | 0 of 5 | 0 ± 0 (0 to 0) |
| `imu_x5` | 5 | 4.9 ± 0.2 (4.7 to 5.1) | -0.3 ± 1.0 (-1.4 to 0.7) | 9.7 ± 0.5 (9.2 to 10.1) | 0.23 ± 0.03 (0.19 to 0.25) | 0.11 ± 0.02 (0.09 to 0.12) | 42.8 ± 1.0 (41.9 to 43.6) | 0 of 5 | 0 ± 0 (0 to 0) |
| `imu_x25` | 25 | 6.4 ± 1.2 (5.1 to 7.5) | 1.2 ± 0.9 (0.3 to 2.0) | 11.1 ± 0.8 (10.4 to 11.7) | 0.35 ± 0.05 (0.30 to 0.40) | 0.16 ± 0.03 (0.13 to 0.19) | 43.5 ± 0.9 (42.6 to 44.6) | 0 of 5 | 0 ± 0 (0 to 0) |
| `range_0mm` | 0 | 4.3 ± 0.3 (4.1 to 4.7) | -0.9 ± 1.1 (-1.8 to 0.3) | 9.1 ± 0.3 (8.8 to 9.4) | 0.17 ± 0.01 (0.16 to 0.18) | 0.09 ± 0.01 (0.08 to 0.10) | 42.2 ± 1.1 (41.4 to 43.5) | 0 of 5 | 0 ± 0 (0 to 0) |
| `range_30mm` | 30 | 6.2 ± 0.6 (5.7 to 6.9) | 1.0 ± 0.4 (0.4 to 1.4) | 11.4 ± 0.3 (11.1 to 11.7) | 0.24 ± 0.02 (0.22 to 0.27) | 0.11 ± 0.01 (0.10 to 0.13) | 43.3 ± 0.3 (42.9 to 43.5) | 0 of 5 | 0 ± 0 (0 to 0) |
| `range_100mm` | 100 | 10.1 ± 0.9 (9.2 to 11.2) | 4.9 ± 1.3 (3.4 to 6.0) | 25.8 ± 1.0 (24.5 to 26.5) | 0.41 ± 0.04 (0.38 to 0.47) | 0.22 ± 0.02 (0.20 to 0.24) | 56.9 ± 0.9 (55.9 to 57.9) | 0 of 5 | 0 ± 0 (0 to 0) |
| `voxel_0.05` | 0.05 | 8455.7 ± 11797.7 (8.8 to 22668.0) | 8450.5 ± 11797.7 (3.1 to 22663.2) | 9676.4 ± 13161.5 (15.5 to 26385.5) | 59.55 ± 82.07 (0.39 to 162.66) | 354.77 ± 519.91 (0.20 to 1009.87) | 42.3 ± 26.4 (40.3 to 44.4) | 4 of 5 | 93 ± 104 (0 to 209) |
| `voxel_0.2` | 0.2 | 3.0 ± 0.5 (2.4 to 3.6) | -2.2 ± 1.2 (-3.4 to -1.2) | 4.7 ± 0.1 (4.6 to 4.8) | 0.16 ± 0.03 (0.12 to 0.19) | 0.07 ± 0.02 (0.06 to 0.10) | 26.8 ± 0.4 (26.5 to 27.2) | 0 of 5 | 0 ± 0 (0 to 0) |
| `voxel_0.4` | 0.4 | 2.4 ± 0.6 (2.0 to 3.0) | -2.8 ± 1.0 (-4.1 to -2.2) | 4.5 ± 0.1 (4.3 to 4.6) | 0.13 ± 0.02 (0.10 to 0.15) | 0.05 ± 0.02 (0.03 to 0.08) | 16.9 ± 0.4 (16.6 to 17.2) | 0 of 5 | 0 ± 0 (0 to 0) |
| `points_50000` | voxel 0.1, cap 50000 | 5.0 ± 0.4 (4.6 to 5.4) | -0.2 ± 1.1 (-1.5 to 0.4) | 9.3 ± 0.2 (9.1 to 9.4) | 0.23 ± 0.04 (0.19 to 0.27) | 0.11 ± 0.02 (0.08 to 0.13) | 45.4 ± 1.0 (44.3 to 46.5) | 0 of 5 | 0 ± 0 (0 to 0) |
| `voxel_0.05_points_50000` | voxel 0.05, cap 50000 | 3007.4 ± 5979.8 (7.0 to 11442.0) | 3002.2 ± 5979.9 (0.9 to 11437.0) | 10944.4 ± 21492.5 (17.2 to 41447.5) | 17.95 ± 28.56 (0.26 to 56.03) | 199.99 ± 414.37 (0.13 to 784.96) | 61.3 ± 2.8 (58.9 to 64.8) | 4 of 5 | 38 ± 34 (0 to 68) |
| `loose` | loose | 16.8 ± 1.3 (16.0 to 18.7) | 11.6 ± 1.1 (10.6 to 13.0) | 27.6 ± 1.5 (25.8 to 29.0) | 0.65 ± 0.12 (0.56 to 0.82) | 0.32 ± 0.02 (0.30 to 0.35) | 16.2 ± 0.3 (15.8 to 16.4) | 0 of 5 | 0 ± 0 (0 to 0) |
| `gravity_9.81` | 9.81 | 5.1 ± 0.6 (4.4 to 5.7) | -0.1 ± 0.8 (-1.0 to 0.6) | 9.4 ± 0.4 (9.0 to 9.8) | 0.22 ± 0.03 (0.18 to 0.26) | 0.11 ± 0.01 (0.10 to 0.13) | 39.8 ± 0.4 (39.5 to 40.2) | 0 of 5 | 0 ± 0 (0 to 0) |
| `ring1` | 1 | 20214.4 ± 20393.3 (5354.4 to 44491.8) | 20209.2 ± 20393.2 (5350.0 to 44486.9) | 24711.1 ± 24171.3 (7150.6 to 55490.0) | 115.09 ± 40.19 (66.56 to 143.35) | 1196.45 ± 1195.09 (308.91 to 2697.65) | no value | 5 of 5 | 62 ± 40 (27 to 93) |
| `localize` | map of seed 100 | 2.5 ± 0.0 (2.5 to 2.5) | -2.7 ± 0.9 (-3.6 to -1.9) | 4.9 ± 0.0 (4.9 to 4.9) | 0.03 ± 0.00 (0.03 to 0.04) | 0.03 ± 0.00 (0.03 to 0.03) | 35.7 ± 1.1 (34.6 to 36.5) | 0 of 5 | 0 ± 0 (0 to 0) |

![LIO error against IMU errors and range noise](figures/03_noise_ablations.png)

![Voxel size of the scan filter, the cap of point pairs, loose coupling](figures/04_voxel_and_coupling.png)

How to read the rows:

| Group | Reading |
|---|---|
| IMU errors | Factor 0 and 5: no change outside the interval. Factor 25 (bias sigma 0.125 rad/s and 1.25 m/s²): plus 1.2 ± 0.9 (0.3 to 2.0) cm. The scan corrects the IMU each 0.1 s. |
| Range noise | The error grows with the noise: 4.3, 5.2, 6.2, 10.1 cm for 0, 10, 30, 100 mm. With no noise the error is not zero. |
| Voxel size | 0.2 m and 0.4 m are better than the default 0.1 m, and they need less CPU time. For 0.4 m: -2.8 ± 1.0 cm against the base run of the same seed. |
| Voxel size 0.05 m | Diverged in 4 of 5 seeds. In 3 seeds the node stopped with signal 6 near scan 850, in a door of lap 2. |
| Coupling | Loose coupling: 3.2 times the ATE, 0.38 times the CPU time. |
| Gravity | An IMU in a 9.81 m/s² world gives the same error as in the 9.79 m/s² world of the code. |
| One ring | Diverged in 5 of 5 seeds. The node stopped with signal 6 in each run. |

The cap test (rows `points_50000` and `voxel_0.05_points_50000`):

| Scan filter | Cap 10,000 pairs (default) | Cap 50,000 pairs |
|---|---|---|
| 0.1 m | ATE 5.2 cm, 0 of 5 diverged | ATE 5.0 ± 0.4 (4.6 to 5.4) cm, 0 of 5 diverged, CPU 45.4 ms |
| 0.05 m | 4 of 5 diverged | ATE 3007.4 ± 5979.8 (7.0 to 11442.0) cm, 4 of 5 diverged, CPU 61.3 ms |

Reading: the cap is not the cause. With 50,000 pairs the 0.1 m filter gives the same error within the interval.
The 0.05 m filter still fails.
We did not find the cause. It is exercise 4.

#### Drift and loop closure

| Variant | Value | ATE RMSE of the SLAM pose [cm] | SLAM minus LIO, same run [cm] | ATE RMSE of the final keyframes [cm] | Keyframes | Loop edges | CPU of the SLAM node for each scan [ms] | Diverged |
|---|---|---|---|---|---|---|---|---|
| `slam_default` | upstream defaults | 951.1 ± 77.8 (884.6 to 1053.9) | 945.9 ± 78.2 (879.8 to 1049.5) | 857.6 ± 132.2 (679.3 to 940.7) | 53 ± 3 (49 to 54) | 175 ± 10 (163 to 182) | 68.6 ± 9.4 (56.1 to 74.2) | 5 of 5 |
| `slam_noloop` | off | 5.2 ± 0.9 (4.4 to 6.1) | 0.0 ± 0.0 (-0.0 to 0.0) | 4.3 ± 0.7 (3.7 to 5.1) | 29 ± 0 (29 to 29) | 0 ± 0 (0 to 0) | 11.1 ± 0.2 (10.9 to 11.3) | 0 of 5 |
| `slam_err0.5` | error_average_th 0.5 | 1099.1 ± 7.6 (1089.7 to 1103.9) | 1093.9 ± 7.2 (1084.7 to 1097.8) | 747.6 ± 35.3 (721.4 to 789.7) | 50 ± 1 (49 to 51) | 85 ± 6 (80 to 92) | 63.0 ± 1.7 (61.3 to 64.4) | 5 of 5 |
| `slam_err0.3` | error_average_th 0.3 | 4.6 ± 0.1 (4.5 to 4.8) | -0.6 ± 0.8 (-1.4 to 0.1) | 4.4 ± 0.1 (4.3 to 4.5) | 29 ± 0 (29 to 29) | 32 ± 0 (32 to 32) | 22.8 ± 0.5 (22.2 to 23.2) | 0 of 5 |
| `slam_err0.2` | error_average_th 0.2 | 3.5 ± 0.2 (3.2 to 3.6) | -1.7 ± 0.8 (-2.5 to -0.8) | 2.7 ± 0.1 (2.5 to 2.9) | 29 ± 0 (29 to 29) | 12 ± 0 (12 to 12) | 22.4 ± 0.7 (21.6 to 23.1) | 0 of 5 |
| `slam_err0.1` | error_average_th 0.1 | 4.4 ± 1.8 (3.0 to 6.1) | -0.8 ± 1.0 (-1.8 to 0.0) | 3.7 ± 1.5 (2.6 to 5.1) | 29 ± 0 (29 to 29) | 1 ± 2 (0 to 3) | 22.7 ± 0.3 (22.5 to 23.0) | 0 of 5 |

![Position error over time: LIO, SLAM with the upstream parameters, SLAM with a stricter test](figures/02_error_over_time.png)

![Loop closure variants](figures/05_loop_closure.png)

How to read the rows:

| Row | Reading |
|---|---|
| `slam_noloop` | No loop edge: the SLAM pose is the LIO pose. This is the "without loop closure" row. |
| `slam_default`, `slam_err0.5` | The node accepts wrong loop edges before lap 1 ends. In seed 0 the error passes 1 m at second 42.5. The graph then moves the path by metres. |
| `slam_err0.2` | 12 edges. The SLAM pose is better than the LIO pose of the same run in each seed. Difference: -1.7 ± 0.8 cm (-2.5 to -0.8). |
| `slam_err0.2`, seed 0 | After lap 1 (second 59.4) the error drops from 12.2 cm to 4.9 cm. At the end: 4.8 cm, the LIO has 16.6 cm (first pose aligned). |
| `slam_err0.3` | 32 edges. The gain against the LIO is inside the interval: -0.6 ± 0.8 (-1.4 to 0.1) cm. |
| `slam_err0.1` | The test is too strict: 0 to 3 edges. The result is the LIO result, with luck in some seeds. |
| Choice of 0.2 | We tried 5 values on seed 0 first and then ran all seeds. No held-out scene exists: the value fits this building. |

Why the default fails here: this is our reading of the code, not a measured cause.
The test accepts an edge if the mean distance to the nearest neighbour is below 1.0 m.
In a building, floor and ceiling points are near each other for almost any pose. GICP also stops after one small step.
The book of the repository warns that a wrong edge can make the optimization fail (`P:doc/en/graph_slam.tex:411-413`).

#### Localization in a saved map

The map comes from one SLAM run with seed 100 and `error_average_th` 0.2: 2.38 million points in 24 files.
The LIO node then runs with `use_as_localizer` on the bags of seeds 0 to 4.

| Number | Value [cm] |
|---|---|
| ATE with its own alignment | 2.51 ± 0.00 (2.51 to 2.52) |
| Error in the map frame, alignment of the mapping run | 3.17 ± 0.01 (3.16 to 3.18) |
| Largest error in the map frame | 5.46 ± 0.02 (5.44 to 5.49) |
| Error at the last pose | 2.50 ± 0.03 (2.46 to 2.53) |
| End error of the LIO alone (first pose aligned) | 14.5 ± 1.9 (12.7 to 16.6) |

The RMSE values of the five seeds agree within 0.02 cm. Thus the error of the localizer is the error of its map, not the sensor noise.

![Localization against odometry, and the one-ring run](figures/07_localization_and_one_ring.png)

#### Map size and memory

| Variant | LIO map [thousand points] | Map updates | SLAM map file [million points] | SLAM map file [MB] | Peak memory LIO [MB] | Peak memory SLAM [MB] |
|---|---|---|---|---|---|---|
| `base` | 64.5 ± 0.4 (64.2 to 65.1) | 41 ± 1 (40 to 41) | no SLAM node |  | 57 ± 3 (55 to 61) |  |
| `voxel_0.4` | 58.8 ± 0.3 (58.6 to 59.1) | 54 ± 1 (54 to 55) | no SLAM node |  | 54 ± 5 (50 to 59) |  |
| `range_100mm` | 81.7 ± 0.2 (81.5 to 81.9) | 103 ± 0 (103 to 103) | no SLAM node |  | 57 ± 2 (55 to 60) |  |
| `slam_noloop` | 64.5 ± 0.4 (64.2 to 65.1) | 41 ± 1 (40 to 41) | 2.38 ± 0.00 (2.38 to 2.38) | 38.0 ± 0.0 (38.0 to 38.0) | 57 ± 3 (54 to 60) | 91 ± 5 (88 to 97) |
| `slam_err0.2` | 64.5 ± 0.4 (64.2 to 65.1) | 41 ± 1 (40 to 41) | 2.38 ± 0.00 (2.38 to 2.38) | 38.0 ± 0.0 (38.0 to 38.0) | 56 ± 3 (52 to 58) | 96 ± 2 (94 to 98) |
| `slam_default` | 64.5 ± 0.4 (64.2 to 65.1) | 41 ± 1 (40 to 41) | 4.31 ± 0.22 (4.01 to 4.42) | 69.0 ± 3.6 (64.2 to 70.8) | 55 ± 4 (50 to 58) | 134 ± 10 (122 to 143) |
| `localize` | 221.4 ± 0.0 (221.4 to 221.4) | 1 ± 0 (1 to 1) | no SLAM node |  | 142 ± 2 (140 to 144) |  |

#### A real recording: Newer College Dataset

The README of the repository names this data set (`P:README.md:30`). We ran its smallest sequence.

| Item | Value |
|---|---|
| Sequence | 06_dynamic_spinning: hand-held Ouster OS1-64 with its IMU, 1202 scans of 65,536 points, IMU at 100 Hz, 120 s |
| Reference | `registered_poses.csv` of the data set: 1237 poses from a survey scanner map. License CC BY-NC-SA 4.0. |
| Node settings | `lidar_type:=generic` (the format with 5 fields), the mount of the data set calibration, `acc_scale` 1.0. All other values: upstream defaults. |
| Scans with a pose | 1190 of 1202 inside the reference time |
| ATE RMSE, largest error | 9.3 cm, 25.3 cm on 97 m of path |
| Time for each scan | CPU 51 ms. Wait: mean 50 ms, p95 60 ms. The scan period is 100 ms. |
| Clouds sent again | 2 of 1202 clouds (0.7 MB each) got no answer in 5 s |
| Pose time test | ATE 9.3 cm at the scan end, 12.9 cm at the stamp: the same answer as in the simulation |
| Loose coupling | ATE 9.0 cm, CPU 23 ms for each scan |
| SLAM, upstream loop parameters | 6 keyframes, 7 loop edges, ATE 9.3 cm: no gain, no damage |
| SLAM, `error_average_th` 0.2 | 7 keyframes, 0 loop edges, ATE 9.3 cm |
| Input | A compact copy of the clouds: valid points of each second column, 29,775 points on average (`real_bag.py`, `compact`) |

How to read it: the reference path stays inside a box of 1.0 m by 1.3 m. The pose graph thus has almost no work.
The ATE has two error sources that the simulation does not have: the reference itself, and a possible frame offset.
One run, no seeds: this is a check that the node works on real data, not a benchmark.

#### Cost of the study

| Item | Value |
|---|---|
| Bags | 46 bags, 18.8 GB, written in 30 s and removed at the end. `data/bags/base_seed0` stays (455 MB). |
| Ray casting | 18,464,768 rays (1,127 scans) in 5.5 s with 12 processes on max-wng012. The two studies read them from the cache. Job 26018196 cast the 578,816 rays of the smoke test in 0.8 s. |
| Study | 23 minutes for 116 runs with 10 workers. Whole job: 23 min 28 s. |
| Rerun recording | `/data/dust/group/it/crystalsfirst/aytac/plain_slam_ws/recordings/plain_slam_26017718.rrd`, 6.5 MB |

### Not tested

| Item | Status |
|---|---|
| `lidar_lidar_calibration_node`, `pc2_to_pcd_node` | Built. Not run. |
| `lidar_type: livox` | Not run. No Livox data here. |
| `lidar_type: ouster` with the full clouds of 3.1 MB | 100 scans ran: 86 used, ATE 1.1 cm. 4 of the 100 clouds got no answer. A full run stalled. |
| Cause of the lost 3.1 MB clouds | Not found. Our guess: the kernel receive buffer of 208 kB (`net.core.rmem_max`). The real run uses a compact copy. |
| Frame of the real reference | The data set gives the pose of one frame of its rig. The node gives the IMU pose. We did not check or remove an offset. |
| RPE and rotation error of the real run | Not valid without that offset. They are not in the table. |
| Other sequences of the data set | Not run: 26 to 171 GB for each sequence. |
| Loop closure in a larger or outdoor scene | Not run. The threshold 0.2 m fits this building. |
| Cause of the failure with the 0.05 m scan filter | Not found. The cap of point pairs is not the cause. |
| Cause of signal 6 | Not found. We read no core file. |
| ROS 2 Humble, the upstream target | Not run. We used Jazzy. |
| Launch files, RViz | Not used. |
| A robot computer, real time on a robot | Not run. The serial rows come from one cluster CPU. |
| TurtleBot3 Lime | Not run: it has a 2D LiDAR. The digest lists the gap. |
| Rerun viewer | The job wrote the recording and we read its statistics. No viewer opened it. |
| Timing of the pool | 10 runs share one node. Use the serial rows for absolute times. |
| Repeat of SLAM runs | Not exact: the SLAM node lost its first full cloud in 57 of 60 runs, not in all. |
