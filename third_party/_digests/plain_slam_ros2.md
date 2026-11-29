# plain_slam_ros2 (Naoki Akai, `0c4b610`)

## Overview

Plain words: a spinning laser scanner gives a cloud of 3D points ten times each second.
The software asks one question for each cloud: where is the sensor now?
The right answer puts the new points on the walls of the old points.
A motion sensor (IMU) gives a first guess of that pose 200 times each second.
The answer to the question corrects the guess. The corrected poses in a row are the path.
This is LiDAR-inertial odometry (LIO). Small errors add up, so the path drifts.
A second program stores some clouds as keyframes. It looks for old keyframes near the new one.
It then moves all keyframes a little, so that the map agrees with itself. This is SLAM with loop closure.
A third mode uses a stored map and makes no new map. This is localization.

Analogy (ours): you walk through a dark building with a torch and count your steps.
The step count is the IMU. It is quick, and it gets worse with each step.
The torch shows the walls. You compare them with the walls that you saw a moment ago, and you correct your step count.
When you see the entrance again, you know your total error. You then correct the whole sketch of the building.

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/NaokiAkai/plain_slam_ros2> | `git -C third_party/plain_slam_ros2 remote -v` |
| Checkout | [`third_party/plain_slam_ros2`](../plain_slam_ros2), commit `0c4b610` (2026-03-30). Same as the upstream head on 2026-11-28. | `git log -1` |
| Author | Naoki Akai | `P:LICENSE.txt:1` |
| Content | 4 executables: `lio_3d_node`, `slam_3d_node`, `pc2_to_pcd_node`, `lidar_lidar_calibration_node` | `P:CMakeLists.txt:29`, `72`, `112`, `142` |
| Size | 18 C++ files and 15 headers, 5,427 lines with comments. The README counts 1,871 code lines for the core. | `wc -l` on 2026-11-28, `P:README.md:155` |
| Book | 6 chapters with the mathematics, as LaTeX and PDF, English and Japanese | `P:doc/en/*.tex`, `P:doc/en/book.pdf` |
| Tested by upstream | Ubuntu 22.04 with ROS 2 Humble | `P:README.md:59` |
| License | Free for academic and personal use. No commercial use without written permission. | `P:LICENSE.txt:4-10` |
| Our integration | [`integrations/plain_slam/`](../../integrations/plain_slam/README.md), [`slurms/plain_slam.sh`](../../slurms/plain_slam.sh) | ours |

Citation keys: `P:` = `third_party/plain_slam_ros2/`. `B:` = `P:doc/en/`.
`[run]` = a number from Slurm job 26017718 in the Verification section.
"Ours" marks a statement or a number that the repository does not make.

What runs in this repository, and what does not:

| Part | Status on 2026-11-29 | Where |
|---|---|---|
| colcon build with ROS 2 Jazzy in the pixi environment `ros` | Runs. 4 executables in 73 s. One CMake variable is necessary. | `integrations/plain_slam/build_ws.sh` |
| `lio_3d_node` on a simulated rig with ground truth | Runs headless. Numbers below. | `integrations/plain_slam/replay.py` |
| `slam_3d_node` with the upstream parameters | Runs, and breaks the map before the first lap ends. | Section "Limits and edge cases", `[run]` |
| `slam_3d_node` with one stricter threshold | Runs. The path error is smaller than with the LIO alone. | `[run]` |
| Localization mode of `lio_3d_node` | Runs in a map that `slam_3d_node` wrote. | `[run]` |
| `lidar_lidar_calibration_node`, `pc2_to_pcd_node` | Built. Not run. | Section "Not verified" |
| RViz configurations | Not used: the cluster nodes have no display. Rerun shows the result. | `P:config/lio_3d.rviz` |
| A real LiDAR | One public recording ran (Newer College Dataset). No robot of this repository. | ours |

## Terms

| Term | Meaning in this digest | Source |
|---|---|---|
| Scan | The points of one turn of the LiDAR, one `PointCloud2` message. | `P:src/lio_3d_node.cpp:154` |
| IMU frame, LiDAR frame | Frames of the two sensors. `Til` maps a LiDAR point into the IMU frame. | `P:include/plain_slam/types.hpp:66` |
| Odometry frame | Frame of the LIO result. Its z axis points up. Its origin is the first IMU pose. | `P:src/lio_3d_interface.cpp:273-279` |
| Map frame | Frame of the SLAM result. The SLAM node sends the transform from map to odometry. | `P:src/slam_3d_node.cpp:159-162` |
| State | Pose, velocity, gyro bias, accelerometer bias, gravity vector, LiDAR mount: 24 numbers. | `P:include/plain_slam/types.hpp:60-75`, `B:tight_coupling.tex:8-13` |
| Preintegration | Sum up the IMU samples between two scans into one motion. | `P:src/imu_preintegrator.cpp:41-83` |
| Deskew | Move each point of a scan to the pose of the scan end. The sensor moved during the turn. | `P:src/imu_preintegrator.cpp:211-249` |
| Scan matching | Find the pose at which the scan fits the map. | `B:scan_matching.tex:6-41` |
| Point-to-plane residual | Distance from a scan point to the plane of the nearest map point. | `B:scan_matching.tex:45-52` |
| Normal map | The local map of the LIO: points of the last keyframes, with a plane normal for each point. | `P:src/normal_map.cpp:43-73` |
| Keyframe | A pose whose scan goes into a map. | `P:src/keyframe_detector.cpp:40-56` |
| Loose coupling | Scan matching gives a pose. A separate rule then corrects the IMU state. | `B:loose_coupling.tex:28-36` |
| Tight coupling | One filter update uses the scan residuals and the IMU prediction together. | `B:tight_coupling.tex:133-212` |
| IEKF | Iterated extended Kalman filter: the update of the tight coupling. | `B:tight_coupling.tex:182-206` |
| HGO | Hierarchical geometric observer: the correction rule of the loose coupling. | `B:loose_coupling.tex:35` |
| GICP | Generalized ICP: scan matching that weights each point pair with the shape of both neighbourhoods. | `B:graph_slam.tex:281-294` |
| Pose graph | Keyframe poses (nodes) and relative poses between them (edges). | `B:graph_slam.tex:19-66` |
| Odometry edge, loop edge | Edge from the LIO between two keyframes in a row. Edge from GICP between two near keyframes. | `P:src/slam_3d_interface.cpp:172-180`, `223-231` |

## Core Architecture

```mermaid
flowchart LR
    LID["LiDAR<br/>sensor_msgs/PointCloud2<br/>x y z intensity + time of each point"]
    IMU["IMU<br/>sensor_msgs/Imu, 100 to 200 Hz"]
    subgraph LIO["lio_3d_node (odometry or localization)"]
        G["1. gravity direction<br/>mean of 1 s at rest"]
        PRE["2. IMU preintegration<br/>predicted state + covariance"]
        DSK["3. deskew to the scan end"]
        VOX["4. voxel filter"]
        EST["5. estimator<br/>tight: IEKF, loose: Gauss-Newton + HGO"]
        MAP["6. normal map<br/>last 10 keyframes, lazy normals"]
        G --> PRE --> DSK --> VOX --> EST
        MAP <--> EST
    end
    PCD[("map_cloud*.pcd")]
    subgraph SLAM["slam_3d_node"]
        ACC["7. join 5 scans, voxel filter"]
        KF["8. keyframe test"]
        LOOP["9. GICP against the 10 nearest keyframes"]
        PGO["10. pose graph optimization"]
        ACC --> KF --> LOOP --> PGO
    end
    LID --> DSK
    IMU --> G
    IMU --> PRE
    EST -->|"/pslam/imu_pose, TF odom to imu"| OUT1["pose at each scan"]
    PRE -->|"/pslam/imu_odom"| OUT2["pose at each IMU sample"]
    EST -->|"/pslam/imu_pose + /pslam/deskewed_scan_cloud"| ACC
    PGO -->|"TF map to odom, /pslam/pose_graph_*"| OUT3["corrected poses, map"]
    PGO -->|"at shutdown"| PCD
    PCD -.->|"use_as_localizer: true"| MAP
```

| Stage | What happens | Source |
|---|---|---|
| 1. Gravity | The node averages the accelerometer for 1 s. It turns the start pose so that this mean points up. The node uses no scan before that. | `P:src/gravity_direc_estimator.cpp:31`, `52-72`, `P:src/lio_3d_interface.cpp:123-126`, `273-283` |
| 2. Predict | The IMU samples with a time inside the scan move the state and its covariance. | `P:src/lio_3d_interface.cpp:158-190`, `P:src/imu_preintegrator.cpp:41-153` |
| 3. Deskew | Each point gets the pose of its own time. The node then expresses it in the frame of the scan end. | `P:src/imu_preintegrator.cpp:211-249` |
| 4. Filter | One point (the centroid) stays for each voxel of 0.1 m. | `P:src/voxel_grid_filter.cpp:38-67`, `P:src/lio_3d_interface.cpp:196-197` |
| 5. Estimate | At most 5 iterations. Each iteration finds the nearest map point and its plane for up to 10,000 scan points. | `P:src/joint_optimizer.cpp:72-217`, `P:src/hierarchical_geometric_observer.cpp:63-114` |
| 6. Map | A new keyframe goes into the map after 5 m of motion. A second trigger: fewer than 95 % of the points found a plane. | `P:src/lio_3d_interface.cpp:256-266` |
| 7. Accumulate | The SLAM node joins 5 deskewed scans into one cloud in the IMU frame of the last scan. | `P:src/slam_3d_interface.cpp:100-127` |
| 8. Keyframe | New keyframe after 10 m. A second trigger: fewer than 95 % of the points are within 0.5 m of the local map. | `P:src/slam_3d_interface.cpp:150-157`, `402-419` |
| 9. Loop search | GICP aligns the new keyframe with each of the 10 nearest old keyframes within 30 m. | `P:src/slam_3d_interface.cpp:182-232`, `421-439` |
| 10. Optimize | If GICP gave a new edge, Gauss-Newton moves all keyframe poses. | `P:src/slam_3d_interface.cpp:235-244`, `P:src/graph_optimizer.cpp:89-157` |

## Stages of the LIO, with the equations

### Stage 2: IMU preintegration

Plain words: the gyroscope says how fast the sensor turns. The accelerometer says how the speed changes.
Add them up in small steps and you get a pose. Gravity must come off the accelerometer first.

For each IMU sample with gyro $\omega$, accelerometer $a$ and step $\Delta t$ (`P:src/imu_preintegrator.cpp:59-78`, `B:loose_coupling.tex:67-75`):

$$R \leftarrow R\,\exp\big((\omega - b^\omega)^\wedge \Delta t\big), \quad a_W = R\,(a - b^a) - g, \quad t \leftarrow t + v\,\Delta t + \tfrac12 a_W \Delta t^2, \quad v \leftarrow v + a_W \Delta t$$

| Fact | Detail | Source |
|---|---|---|
| Gravity | $g = (0, 0, 9.79)$ m/s² at the start. It is a part of the state. No parameter sets it. | `P:include/plain_slam/types.hpp:73` |
| Accelerometer unit | The node multiplies each reading by `acc_scale`. Upstream value: 9.79, for a Livox IMU that reports in g. | `P:src/lio_3d_interface.cpp:271`, `P:config/lio_3d_params.yaml:14` |
| IMU window | The samples with a time between the first and the last point of the scan. | `P:src/lio_3d_interface.cpp:158-174` |
| Buffer | The last 1,000 IMU samples. | `P:src/lio_3d_interface.cpp:32` |
| Step size | Time between two IMU messages. The first step is 1/200 s. | `P:src/lio_3d_node.cpp:209-217` |
| Process noise | Fixed diagonal: 1e5, 1e6, 1e4, 1e5 for gyro, accelerometer and the two bias walks. | `P:src/imu_preintegrator.cpp:30-34` |
| Order of the rule | First order. Ours: 1.05 cm error after 10 s at 200 Hz without noise, 0.10 cm at 2,000 Hz. | `integrations/plain_slam/tests/test_rig.py`, `test_imu_integration_returns_the_true_path` |

### Stage 3: Deskew

Plain words: during one turn of 0.1 s the sensor moves. A wall then looks bent.
The node knows the pose at each IMU sample of the turn. It moves each point into the frame of the last pose.

$$p^{\text{end}} = T_{\text{end}}^{-1}\; T(\tau)\; p(\tau), \qquad T(\tau) = \text{pose at the time } \tau \text{ of the point}$$

Source: `P:src/imu_preintegrator.cpp:219`, `235-247`, `B:loose_coupling.tex:105-158`.
A point that is newer than the last IMU sample of the scan stays as it is (`P:src/imu_preintegrator.cpp:231-233`).

### Stage 5a: Scan matching with planes

Plain words: take a scan point. Find the nearest map point. Fit a small plane through its 10 neighbours.
The error is how far the scan point is above or below that plane. Move the pose until the sum of these errors is small.

$$r_i = n_i^\top \big(q_i - T\,p_i\big), \qquad E(T) = \sum_i \rho\big(r_i^2\big)$$

| Fact | Detail | Source |
|---|---|---|
| Residual | $q_i$ is the nearest map point of $T p_i$, $n_i$ its normal. $\rho$ is the Huber loss with delta 0.1 m. | `P:src/joint_optimizer.cpp:93-100`, `150-153`, `B:scan_matching.tex:45-52` |
| Normal | Smallest eigenvector of the covariance of 10 neighbours. The node adds 1e-3 to the diagonal. | `P:src/normal_map.cpp:105-122`, `142`, `B:scan_matching.tex:75-104` |
| Plane test | The node drops a point if the smallest eigenvalue is more than 20 % of the sum of the three. | `P:src/normal_map.cpp:130-140` |
| Lazy normals | The node computes a normal at the first use of a map point and stores it. | `P:src/normal_map.cpp:102-103`, `147-150`, `B:loose_coupling.tex:254-255` |
| Search gate | No pair if the nearest map point is farther than 1.0 m. | `P:src/normal_map.cpp:84-93`, `P:config/lio_3d_params.yaml:37` |
| Pose update | Left multiplication: $T \leftarrow \exp(\delta\xi^\wedge)\,T$. | `P:src/hierarchical_geometric_observer.cpp:105-107`, `B:scan_matching.tex:132-138` |

### Stage 5b: Tight coupling (IEKF, the default)

Plain words: the IMU prediction and the scan are two opinions about the same pose.
The filter weights them with their uncertainties and gives one answer. It repeats this with new point pairs, at most 5 times.

$$K = \big(J^\top R^{-1} J + \bar\Sigma^{-1}\big)^{-1} J^\top R^{-1}, \qquad x \leftarrow x \boxplus \Big(-K r - (I - K J)\,H^{-1}\,(x \boxminus x^{1})\Big)$$

| Fact | Detail | Source |
|---|---|---|
| Equation | $J$ stacks the residual Jacobians, $\bar\Sigma$ is the predicted covariance, $x^1$ the prediction. | `B:tight_coupling.tex:184-206`, `P:src/joint_optimizer.cpp:165-196` |
| Measurement weight | $R^{-1} = 0.1 / N$ for $N$ point pairs, not below 1e-6. | `P:src/joint_optimizer.cpp:142-143` |
| Jacobian columns | Pose and LiDAR mount only. The columns for velocity, biases and gravity are comments in the code. | `P:src/joint_optimizer.cpp:105-129`, `112-122` |
| Why that works | The gain $K$ still moves these states through the cross terms of the covariance. The book states it. | `B:tight_coupling.tex:257-262` |
| Convergence | The step norm must be below 0.1 after 3 or more iterations. | `P:src/joint_optimizer.cpp:212-216`, `P:config/lio_3d_params.yaml:38` |
| No convergence | The node prints a warning and keeps the IMU prediction as the state. | `P:src/joint_optimizer.cpp:219-221`, `P:src/lio_3d_interface.cpp:213-218` |
| Input cloud | The voxel-filtered scan. | `P:src/lio_3d_interface.cpp:213-216` |

### Stage 5c: Loose coupling (HGO)

Plain words: first find the pose from the scan alone. Then pull the IMU state a fixed part of the way towards it.

With the pose difference $t^d$, $q^d$ between scan matching and prediction (`B:loose_coupling.tex:204-217`, `P:src/hierarchical_geometric_observer.cpp:134-161`):

$$t \leftarrow \hat t + \Delta t\,\gamma_3\, t^d, \quad v \leftarrow \hat v + \Delta t\,\gamma_4\, t^d, \quad b^a \leftarrow \hat b^a - \Delta t\,\gamma_5\, \hat R^\top t^d, \quad b^\omega \leftarrow \hat b^\omega - \Delta t\,\gamma_2\, q^d_w\, q^d_v$$

| Fact | Detail | Source |
|---|---|---|
| Gains | $\gamma_1 \ldots \gamma_5$ = 4.0, 1.0, 4.5, 11.25, 2.25. Fixed in the code. | `P:src/hierarchical_geometric_observer.cpp:30-34` |
| Origin | The observer of Direct LIO (Chen 2023, Lopez 2023). The book calls it simple, not best. | `B:loose_coupling.tex:35-36`, `B:root.bib:81-94` |
| Input cloud | The scan before the voxel filter. | `P:src/lio_3d_interface.cpp:204` |
| Point budget | The loop stops after 10,000 pairs. A scan of 16,384 points in time order thus uses its first 61 %. | `P:src/hierarchical_geometric_observer.cpp:55-58`, `97-100`, ours |
| Not estimated | Gravity and the LiDAR mount. | `B:tight_coupling.tex:245-247` |

### Stage 6: Local map

| Fact | Detail | Source |
|---|---|---|
| Content | The scans of the last 10 keyframes, joined and voxel-filtered at 0.1 m. One KD-tree (nanoflann). | `P:src/normal_map.cpp:43-73`, `P:config/lio_3d_params.yaml:27-28` |
| Update rule | Motion above 5 m or 1,000 degrees, or active points below 95 %. At most one update each second. | `P:src/lio_3d_interface.cpp:256-266`, `P:config/lio_3d_params.yaml:18-20` |
| First scan | The first scan after the gravity step makes the map. The node estimates no pose for it. | `P:src/lio_3d_interface.cpp:145-155` |
| Cost | The map is the largest cost of the LIO, says the book. | `B:loose_coupling.tex:278` |

## Stages of the SLAM node, with the equations

Plain words: the SLAM node trusts the LIO for the motion between two scans.
It adds its own knowledge only at keyframes: "this keyframe sees the same walls as that old keyframe".

| Stage | Equation or rule | Source |
|---|---|---|
| Pose between keyframes | $T^{\text{slam}} \leftarrow T^{\text{slam}}\,(T^{\text{odom}}_{k-1})^{-1}\,T^{\text{odom}}_{k}$ | `P:src/slam_3d_interface.cpp:95-98` |
| Odometry edge | $E_{i,i+1} = (T^{\text{odom}}_{i})^{-1}\,T^{\text{odom}}_{i+1}$ between two keyframes in a row | `P:src/slam_3d_interface.cpp:172-180`, `B:graph_slam.tex:37-39` |
| Loop edge | GICP gives a pose $T_i$ of the new keyframe against the old keyframe $j$. $E_{i,j} = T_i^{-1} T_j$. | `P:src/slam_3d_interface.cpp:206-231`, `B:graph_slam.tex:55-65` |
| GICP cost | $\sum_i \rho\big(d_i^\top (C^q_i + R\,C^p_i R^\top)^{-1} d_i\big)$ with $d_i = \bar q_i - T \bar p_i$ | `P:src/gicp.cpp:139-156`, `B:graph_slam.tex:291-294` |
| Loop test | GICP converged. The mean neighbour distance is below 1.0 m. More than 50 % of the points have a pair. | `P:src/slam_3d_interface.cpp:223-224`, `P:config/slam_3d_params.yaml:14-15` |
| Graph residual | $r_{i,j} = \log\big(E_{i,j}^{-1}\,T_i^{-1}\,T_j\big)^\vee$ | `P:src/graph_optimizer.cpp:51`, `B:graph_slam.tex:102-104` |
| Graph solver | Gauss-Newton, sparse LDLT, at most 10 iterations, Huber delta 0.1. Node 0 has a prior of weight 1,000. | `P:src/graph_optimizer.cpp:29-33`, `105-131`, `137-149` |
| Output | Transform map to odometry $= T^{\text{slam}}\,(T^{\text{odom}})^{-1}$ at each scan. | `P:src/slam_3d_node.cpp:159-162` |
| Map file | At shutdown: all keyframe clouds in the map frame, 100,000 points for each `.pcd` file. | `P:src/slam_3d_node.cpp:124-127`, `P:src/slam_3d_interface.cpp:294-327` |

Localization mode (`use_as_localizer: true`):

| Fact | Detail | Source |
|---|---|---|
| Map source | All `.pcd` files of `map_cloud_dir`. They become one keyframe of the normal map. | `P:src/lio_3d_node.cpp:132-146`, `P:src/lio_3d_interface.cpp:303-340` |
| Estimator | The same as in odometry mode. The map does not change. | `P:src/lio_3d_interface.cpp:254-255` |
| Start pose | `initial_pose` of the parameter file, then the gravity step. No global search. | `P:src/lio_3d_interface.cpp:63-74` |
| Frames | The node still sends the transform `odom` to `imu`. It sends no transform from `map`. | `P:README.md:131-133` |

## Inputs, outputs, parameters

Inputs of `lio_3d_node`:

| Input | Type | Detail | Source |
|---|---|---|---|
| `pointcloud_topic` (default `/livox/lidar`) | `sensor_msgs/msg/PointCloud2` | QoS sensor data, keep last 1 | `P:src/lio_3d_node.cpp:78-83` |
| `imu_topic` (default `/livox/imu`) | `sensor_msgs/msg/Imu` | QoS sensor data, keep last 10,000 | `P:src/lio_3d_node.cpp:85-90` |

The parameter `lidar_type` selects how the node reads the cloud (`P:src/lio_3d_node.cpp:159-166`):

| `lidar_type` | Fields that the node reads | Time of a point | Source |
|---|---|---|---|
| `livox` | `x`, `y`, `z`, `intensity` (float32), `timestamp` (float64) | `timestamp` in nanoseconds | `P:src/ros_utils.cpp:39-67` |
| `ouster` | `x`, `y`, `z`, `intensity` (float32), `t` (uint32) | header stamp + `t` nanoseconds | `P:src/ros_utils.cpp:85-114` |
| any other text | `x`, `y`, `z`, `intensity` (float32), `timestamp` (float64) | `timestamp` in seconds | `P:src/ros_utils.cpp:131-158`, `P:README.md:48-53` |

The node reads no `ring` field. A missing field gives no error: the offset stays -1 (`P:src/ros_utils.cpp:125-129`).
The points must be in time order: the first and the last point give the IMU window (`P:src/lio_3d_interface.cpp:158-159`).

Outputs:

| Topic or frame | Type | Content | Source |
|---|---|---|---|
| `/pslam/imu_pose` | `geometry_msgs/msg/PoseStamped` | IMU pose in `odom` after each scan. Stamp = header stamp of the scan. | `P:src/lio_3d_node.cpp:179-180` |
| `/pslam/imu_odom` | `nav_msgs/msg/Odometry` | Pose and velocity after each IMU sample, with covariance | `P:src/lio_3d_node.cpp:233-237` |
| TF `odom` to `imu` | `tf2_msgs/msg/TFMessage` | The same pose as `/pslam/imu_pose` | `P:src/lio_3d_node.cpp:182-183` |
| `/pslam/aligned_scan_cloud` | `PointCloud2` | Deskewed scan in `odom` | `P:src/lio_3d_node.cpp:185-189` |
| `/pslam/deskewed_scan_cloud` | `PointCloud2` | Deskewed scan in `imu`. Input of the SLAM node. | `P:src/lio_3d_node.cpp:191-193` |
| `/pslam/lio_map_cloud` | `PointCloud2`, latched | The normal map, at each map update | `P:src/lio_3d_node.cpp:195-199` |
| TF `map` to `odom` | `TFMessage` | Correction of the SLAM node | `P:src/slam_3d_node.cpp:159-162` |
| `/pslam/filtered_map_cloud` | `PointCloud2`, latched | All keyframe clouds, filtered, in `map` | `P:src/slam_3d_node.cpp:165-168` |
| `/pslam/pose_graph_nodes`, `_odom_edges`, `_loop_edges` | `visualization_msgs/msg/Marker` | The graph for RViz | `P:src/slam_3d_node.cpp:170-185` |
| `/pslam/pose_graph_poses` | `geometry_msgs/msg/PoseArray` | All keyframe poses after each graph change | `P:src/slam_3d_node.cpp:187-188` |
| `map_cloud_dir/map_cloud*.pcd` | binary PCD | The map, at shutdown of the SLAM node | `P:src/slam_3d_interface.cpp:294-327` |

The SLAM node reads `/pslam/imu_pose` and `/pslam/deskewed_scan_cloud` with an exact time match (`P:src/slam_3d_node.cpp:62-76`).

Parameters of the LIO (`P:config/lio_3d_params.yaml`, read by `P:src/lio_3d_interface.cpp:59-117`):

| Key | Default | Meaning | Line |
|---|---|---|---|
| `initial_pose.translation`, `.rotation_matrix` | zero, identity | Start pose in `odom` | 1-3 |
| `extrinsics.imu_to_lidar.translation` | (0.0110, 0.02329, -0.04412) | LiDAR in the IMU frame (Livox Mid-360) | 8 |
| `imu_params.acc_scale` | 9.79 | Factor on the accelerometer | 14 |
| `keyframe.distance_th`, `angle_th` | 5.0 m, 1000 degrees | Motion that makes a keyframe | 18-19 |
| `keyframe.min_active_points_rate` | 0.95 | Below this rate of matched points: new keyframe | 20 |
| `scan_cloud_preprocess.clip_range` | 1.0 m | Points nearer than this go away | 23 |
| `scan_cloud_preprocess.filter_size` | 0.1 m | Voxel size of the scan filter | 24 |
| `normal_map.num_keyframes`, `filter_size` | 10, 0.1 m | Size of the local map | 27-28 |
| `normal_map.num_normal_points`, `normal_eigen_val_thresh` | 10, 0.2 | Plane fit | 29-30 |
| `estimator.use_loose_coupling` | false | false = IEKF, true = HGO | 33 |
| `estimator.huber_delta` | 0.1 m | Robust loss | 34 |
| `estimator.num_max_iteration`, `num_max_matching_points` | 5, 10000 | Budget of one scan | 35-36 |
| `estimator.max_correspondence_dist`, `convergence_th` | 1.0 m, 0.1 | Search gate, step limit | 37-38 |

Parameters of the SLAM node (`P:config/slam_3d_params.yaml`, read by `P:src/slam_3d_interface.cpp:59-82`):

| Key | Default | Meaning | Line |
|---|---|---|---|
| `preprocess.accumulation_cycle`, `scan_cloud_filter_size` | 5, 0.1 m | Scans for each cloud, voxel size | 2-3 |
| `keyframe.distance_th`, `min_local_map_matching_rate` | 10.0 m, 0.95 | Keyframe rules | 6, 8 |
| `loop_closure.num_loop_candidates` | 10 | Nearest keyframes that GICP tries | 11 |
| `loop_closure.loop_detection_distance_thresh`, `_height_thresh` | 30.0 m, 10.0 m | Largest distance of a candidate | 12-13 |
| `loop_closure.error_average_th` | 1.0 m | Largest mean neighbour distance of an accepted edge | 14 |
| `loop_closure.active_points_rate_th` | 0.5 | Smallest rate of points with a pair | 15 |
| `loop_closure.gicp_max_iteration`, `gicp_epsilon` | 5, 0.5 | GICP stops when the step is below epsilon | 16-17 |
| `loop_closure.gicp_max_correspondence_dist`, `gicp_huber_delta` | 10.0 m, 0.5 | GICP pair gate and robust loss | 18-19 |
| `pose_graph.huber_delta` | 0.1 | Robust loss of the graph | 22 |

ROS parameters (`P:config/lio_3d_config.yaml:1-18`, `P:config/slam_3d_config.yaml:1-17`):
`lidar_type`, `use_as_localizer`, `map_cloud_dir`, `param_files_dir`, the topic names, `odom_frame`, `imu_frame`, `map_frame`.

## What "plain" means

Plain words: the author wrote the estimators by hand, so that a learner can read each line.

| Item | Fact | Source |
|---|---|---|
| Claim | "relies only on Sophus (which in turn depends on Eigen), nanoflann, and YAML" | `P:README.md:16` |
| Not used | PCL, GTSAM, Ceres, g2o, small_gicp, OpenMP. The package reads and writes `.pcd` files with its own code. | `P:CMakeLists.txt:9-23`, `P:README.md:125`, `P:src/io.cpp:153-308` |
| Written by hand | Voxel filter, plane fit, Gauss-Newton, IEKF, GICP, pose graph solver, Lie group Jacobians | `P:src/*.cpp` |
| One more dependency | Boost: `boost::circular_buffer` holds the IMU samples and the keyframes. The README does not name it. | `P:include/plain_slam/lio_3d_interface.hpp:34`, `P:include/plain_slam/normal_map.hpp:27` |
| ROS side | `rclcpp`, `tf2_ros`, `message_filters` (not in `package.xml`; it comes with `tf2_ros`) | `P:src/slam_3d_node.cpp:35-36`, `P:package.xml:12-21` |
| Single thread | No thread pool. One scan takes 32 ms of one CPU core on our rig. | `P:src/lio_3d_node.cpp:259-264`, `[run]` |
| Purpose | A learner must see how the optimization works. Large systems hide it. | `B:introduction.tex:84-92` |

## Sensors, data sets and license

| Item | Fact | Source |
|---|---|---|
| Sensors | "Livox and Ouster LiDAR sensors are officially supported" | `P:README.md:43` |
| Default mount | Livox Mid-360. A comment gives the values of an Ouster OS1. | `P:config/lio_3d_params.yaml:8-11` |
| Other LiDAR | Send the 5 fields of the table above and set another `lidar_type`. | `P:README.md:45-53` |
| Data set in the README | Newer College Dataset, "tested with ROS 1" | `P:README.md:30` |
| That data set | Hand-held Ouster OS1-64 with IMU, ground truth from a survey scanner. CC BY-NC-SA 4.0. 7.7 to 171 GB for each sequence of the 2020 set. | <https://ori-drs.github.io/newer-college-dataset/>, read on 2026-11-29 |
| Files in the checkout | Three `.pcd` clouds of two Mid-360 units for `lidar_lidar_calibration_node`. No bag. | `P:data/`, `P:src/lidar_lidar_calibration_node.cpp:33-35` |
| License | Non-commercial use only. Cite the author. Keep the license file in copies. | `P:LICENSE.txt:8-16` |
| `package.xml` | License field: "TODO: License declaration". Version 0.0.0. | `P:package.xml:5`, `8` |

Papers that the book cites for the methods (`B:root.bib`):

| Topic | Papers |
|---|---|
| LiDAR odometry and LIO | LOAM (Zhang 2014), FAST-LIO and FAST-LIO2 (Xu 2021, 2022), LIO-SAM (Shan 2020), GLIM (Koide 2024) |
| Loose coupling | Direct LIO (Chen 2023), its observer (Lopez 2023) |
| Loop search | Generalized-ICP (Segal 2009) |
| IMU | On-manifold preintegration (Forster 2017) |

## Limits and edge cases

| Limit or edge case | What to do | Source |
|---|---|---|
| The build stops with "Eigen/Core: No such file" for `lidar_lidar_calibration_node`. Eigen 5 of conda-forge sets no `EIGEN3_INCLUDE_DIRS`. | Pass `-DEIGEN3_INCLUDE_DIRS=$CONDA_PREFIX/include/eigen3` to CMake. No source change. | `P:CMakeLists.txt:152`, colcon log of 2026-11-13 |
| The pose of a scan belongs to the end of the scan. Its stamp is the start of the scan. | Add one scan period to the stamp before you compare with other data. `[run]`: ATE 5.7 cm at the end, 10.4 cm at the start. | `P:src/lio_3d_node.cpp:180`, `P:src/lio_3d_interface.cpp:187-190`, `[run]` |
| The rig must stand still for the first second. | Start the recording at rest. | `P:src/gravity_direc_estimator.cpp:31` |
| Gravity is 9.79 m/s² in the code. | `[run]`: an IMU with 9.81 gives the same error. The filter corrects the gravity vector. | `P:include/plain_slam/types.hpp:73`, `[run]` |
| With the upstream loop parameters the SLAM node accepted wrong loop edges in our building. The map broke: ATE 9.5 m. | Lower `error_average_th`. 0.2 m worked in 5 of 5 seeds. The source says that these conditions need tuning. | `P:src/slam_3d_interface.cpp:188-189`, `223-224`, `B:graph_slam.tex:411-413`, `[run]` |
| `gicp_epsilon` 0.5 ends GICP after the first small step. | Known when you read a loop edge as "converged". | `P:src/gicp.cpp:171-180`, `P:config/slam_3d_params.yaml:17` |
| The SLAM node reads its keyframe files again at each new keyframe. | Put `map_cloud_dir` on a local disk. On a network disk one keyframe took up to 2.7 s. | `P:src/slam_3d_interface.cpp:350-400`, ours |
| The SLAM node removes all files of `map_cloud_dir` at start. | Give it its own directory. End the path with `/`. | `P:src/slam_3d_node.cpp:52-53`, `P:src/slam_3d_interface.cpp:346-347` |
| The subscriptions are best effort. The SLAM node lost the first full cloud in 57 of our 60 SLAM runs. | No action. The SLAM node uses the relative motion; one lost scan is harmless. | `P:src/slam_3d_node.cpp:68-69`, `[run]` |
| A LiDAR with one ring (2D) makes the LIO diverge in 5 of 5 seeds. The node stopped with signal 6. | Use a 3D LiDAR. See "Connection to this repository". | `[run]` |
| In localization mode the node reads the map before the parameter file. | `normal_map.filter_size` of the file has no effect on that map. The code default 0.1 m applies. | `P:src/lio_3d_node.cpp:136`, `148`, `P:src/normal_map.cpp:34` |
| No global localization and no recovery. | Give a start pose near the truth. For a global search see `fundamentals/mcl/`. | `P:src/lio_3d_interface.cpp:63-74` |
| The loop search costs more with each keyframe file. | For long runs raise `keyframe.distance_th`. | `P:src/slam_3d_interface.cpp:350-368` |

## Connection to this repository

Plain words: the repository had localization in a known 2D map and SLAM with point landmarks.
It had 3D mapping with known poses. It had no method that finds the pose from raw 3D scans.
This stack adds it.

| Repo part | Connection | Status |
|---|---|---|
| [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) | Both localize in a known map. MCL keeps many pose guesses and can start without a pose. The localizer here keeps one pose and needs a start pose. | Compared in the lesson |
| [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md) | Both are SLAM. There: point landmarks with known or unknown identity. Here: no landmarks, raw points and planes, a pose graph. | Compared in the lesson |
| [`fundamentals/tsdf_mapping/`](../../fundamentals/tsdf_mapping/README.md), `perception/nvblox_lab.py` | They build a 3D map from depth images with known poses. This stack gives the poses. | Open: feed the LIO poses into the TSDF |
| [`freiburg_ss23.md`](freiburg_ss23.md) | The course teaches ICP and scan matching in 2D. Stage 5a is the 3D point-to-plane form. | Explained in the lesson |
| `pora_solutions/ch14/pose_graph_slam.ipynb` | The same pose graph idea in 2D. Here: SE(3), written by hand. | Reference |
| [`integrations/ros2/`](ros2.md) | The same pixi environment `ros`, the same MCAP bags. | Used |
| `tools/serve_recordings.py`, [`rerun.md`](rerun.md) | The lesson writes one Rerun recording of the map and the paths. | Used |
| `isaac-sim/lime_lab/`, [`turtlebot3-lime-isaac-sim.md`](turtlebot3-lime-isaac-sim.md) | The Lime robot has a 2D LiDAR (LDS-01, 360 beams, 5 Hz, 3.5 m) and an IMU. | Does not fit: see below |

The gap between this stack and the TurtleBot3 Lime:

| Need of `lio_3d_node` | The Lime robot has | Gap |
|---|---|---|
| `PointCloud2` with a time for each point | `sensor_msgs/LaserScan` on `/scan` | A converter node. It is small: angle and `time_increment` give x, y and the time. |
| Points on planes in 3 directions | One ring at one height | The plane fit has no vertical neighbours. Height, roll and pitch get no LiDAR correction. |
| A 3D LiDAR | A 2D LiDAR | `[run]`: with one ring of our rig the LIO diverged in 5 of 5 seeds. |
| Range for a local map of 10 keyframes at 5 m | 3.5 m range | Keyframe rules need new values. Not tried. |

Open work, in three steps:

1. Add a 3D LiDAR to the Lime scene of Isaac Sim (an RTX LiDAR with a multi-ring profile).
2. Publish `PointCloud2` with a time for each point.
3. Run this lesson on that data.

Without these steps, use `slam_toolbox` for the Lime robot, as the Lime tutorial 14 does.

## Feynman loop

| Step | Content |
|---|---|
| Plain words | The IMU gives a quick guess of the motion. The scan gives a slow but exact check against the walls. A filter joins both. Keyframes and a graph repair the drift at a revisit. |
| Analogy | The walker with step count and torch (Overview). The step count is the IMU, the torch is the LiDAR, the sketch of the building is the pose graph. |
| Teach-back question | The node publishes a pose with the stamp of the scan start. Which time does the pose belong to, and how can you find out without the source code? |
| Answer to check | The end of the scan. The IMU samples of the whole scan move the state before the match. Test: compare with ground truth at three time offsets. The smallest error wins: 5.7 cm at the end, 10.4 cm at the start. |
| Gap check 1 | Can you explain why velocity and biases change, although their Jacobian columns are zero? If not, read stage 5b. |
| Gap check 2 | Can you explain why a loop edge can be wrong, although GICP reports convergence? If not, read the rows on `gicp_epsilon` and `error_average_th`. |
| Gap check 3 | Open: this repository has no run on its own robot. The Lime robot has no 3D LiDAR. |

## Verification

All rows: 2026-11-29, DESY Maxwell, CPU only. Main run: Slurm 26017718 on max-wn046, 23 min 28 s, exit code 0.
Command: `sbatch slurms/plain_slam.sh`. Log: `logs/plain_slam_26017718.out`.
Numbers: [`integrations/plain_slam/figures/plain_slam_results.json`](../../integrations/plain_slam/figures/plain_slam_results.json).
"±" gives the half width of the 95 % interval over 5 seeds of the sensor noise.

| Check | Result |
|---|---|
| colcon build, Jazzy, gcc 15.3, Eigen 5.0.1, Sophus 1.24.6, nanoflann 2.0.1 | 4 executables, no source change. 73 s on max-wng012 and 47 s in job 26018196 on max-wn155, each from an empty workspace. |
| Our tests (rig, scene, bag, metrics) | 40 passed |
| Simulated run | 1127 scans of 16,384 points, 22545 IMU samples, 131.7 m in 112.7 s, two laps of a building |
| LIO, upstream parameters | ATE RMSE 5.2 ± 0.9 (4.4 to 6.1) cm. RPE over 1 s 9.1 ± 0.5 (8.5 to 9.6) mm. No scan without convergence. |
| Time of one scan (serial run) | CPU 32.5 ms, 32 % of one core. Wait for the pose: mean 31.1 ms, largest 81 ms. |
| Pose time | ATE 5.70 cm with the truth at the scan end, 10.37 cm at the stamp |
| Repeat | Two runs of one bag: the same 1117 poses, difference 0.0 m |
| IMU errors times 25 | ATE 6.4 ± 1.2 (5.1 to 7.5) cm |
| Range noise 0, 30, 100 mm | ATE 4.3, 6.2, 10.1 cm |
| Scan filter 0.05, 0.2, 0.4 m | Diverged in 4 of 5 seeds; 3.0 cm; 2.4 cm |
| Loose coupling | ATE 16.8 ± 1.3 (16.0 to 18.7) cm at 38 % of the CPU time |
| IMU with gravity 9.81 | ATE 5.1 ± 0.6 (4.4 to 5.7) cm |
| One ring | Diverged in 5 of 5 seeds |
| SLAM, upstream loop parameters | ATE 9.51 ± 0.78 (8.85 to 10.54) m, 175 ± 10 (163 to 182) loop edges, diverged in 5 of 5 seeds |
| SLAM, loop search off | ATE 5.2 ± 0.9 (4.4 to 6.1) cm: the LIO result |
| SLAM, `error_average_th` 0.2 | ATE 3.5 ± 0.2 (3.2 to 3.6) cm. Final keyframes 2.7 ± 0.1 (2.5 to 2.9) cm. 12 loop edges in each seed. |
| SLAM minus LIO of the same run, threshold 0.2 | -1.7 ± 0.8 (-2.5 to -0.8) cm |
| Localization in a saved map | Error in the map frame 3.17 ± 0.01 (3.16 to 3.18) cm. At the last pose 2.50 ± 0.03 (2.46 to 2.53) cm. |
| `ros2 bag play` in place of our player | ATE 5.70 cm, 0 scans without a pose |
| Real recording, 06_dynamic_spinning | ATE 9.3 cm on 97 m against the reference of the data set |
| Second study, Slurm 26017351 | 98 of 100 runs give the same ATE. Two SLAM runs differ: 0.03 mm, and 0.25 m in a diverged run. |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/plain_slam_ros2.md`: 0 long |

## Not verified

| Item | Reason |
|---|---|
| `lidar_lidar_calibration_node` | Built only. It reads fixed relative paths of two Mid-360 clouds. |
| `pc2_to_pcd_node` | Built only. |
| `lidar_type: livox` and `ouster` | The rig sends the generic format. The Ouster parser ran on 100 real scans only: the full clouds of 3.1 MB got lost too often. |
| ROS 2 Humble, the upstream target | We built with Jazzy. |
| RViz configurations, the launch files | No display. Our driver starts the executables with parameters. |
| Real-time behaviour on a robot computer | The timing rows come from a cluster CPU. |
| Outdoor scenes, long paths, a moving scene | The simulated building is 32 m by 20 m and static. |
| The mathematics of the book against the code, line by line | We compared the equations of this digest only. |
