# Isaac ROS Nvblox (`nvblox` v0.0.10 + `isaac_ros_nvblox` v5.0)

## Overview

Plain words: nvblox turns depth images and camera poses into a 3D map on the GPU.
From the map it computes, for each point in space, the distance to the nearest obstacle.
A mobile robot reads a horizontal slice of that distance as a Nav2 cost map.
An arm planner reads the 3D distance and its gradient to keep the arm away from obstacles.

| Item | Value | Source |
|---|---|---|
| Docs (ROS) | <https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html> | live site |
| Docs (core library) | <https://nvidia-isaac.github.io/nvblox/v0.0.10/> | live site |
| Docs mirror | `third_party/_web/isaac_ros_nvblox/` (25 pages) and `third_party/_web/nvblox_core/` (18 pages), 2026-11-16 | `PAGES.md` in each |
| Live version on 2026-11-28 | Isaac ROS 5.1. Against the 5.0 mirror only version strings changed: numbers, parameters and topics are the same. | live diff of all 25 pages |
| Paper | [`research/nvblox_2211.00714.pdf`](../../research/nvblox_2211.00714.pdf), Millane et al., ICRA 2024 | arXiv 2211.00714 |
| Core library | [`third_party/nvblox`](../nvblox), tag v0.0.10 (`7f4d5de`), CUDA C++ plus `nvblox_torch` | submodule |
| ROS 2 packages | [`third_party/isaac_ros_nvblox`](../isaac_ros_nvblox), tag v5.0-0 (`79654d2`) | submodule |
| License | Apache-2.0 | `nvblox_core/md/index.md:78` |

What runs in this repository, and what does not:

| Part | Status on 2026-11-28 | Where |
|---|---|---|
| The nvblox rules in NumPy, with tests | Runs. 21 tests pass. | [`fundamentals/tsdf_mapping/`](../../fundamentals/tsdf_mapping/README.md) |
| Mapping modes, weighting, ESDF arm planning | Runs. Results below. | [`perception/nvblox_lab.py`](../../perception/nvblox_lab.py) |
| Real nvblox (`nvblox_torch` 0.0.10, CUDA) | Runs on Maxwell GPU nodes without a container (H200, Slurm 26008457). Not on the V100: it needs compute capability 7.5 or more. | [`slurms/nvblox_torch_check.sh`](../../slurms/nvblox_torch_check.sh), [`perception/nvblox_torch_check.py`](../../perception/nvblox_torch_check.py) |
| ROS 2 nodes, Nav2 plugin, RealSense, ZED, Ouster | Does not run here. It needs the Isaac ROS environment: Ubuntu 24.04 and ROS 2 Lyrical. | `R:index.md:239-241` |

Citation keys in this digest: `R:` = `third_party/_web/isaac_ros_nvblox/md/repositories_and_packages/isaac_ros_nvblox/`,
`C:` = `third_party/_web/isaac_ros_nvblox/md/concepts/scene_reconstruction/`, `N:` = `third_party/_web/nvblox_core/md/`,
`P:` = `R:isaac_ros_nvblox/api/parameters.md`, `T:` = `R:isaac_ros_nvblox/api/topics_and_services.md`.
`[src]` marks a fact from the source code, not from the docs.

## Terms

| Term | Meaning |
|---|---|
| Voxel | A small cube of space. ROS default: 0.05 m (`P:124`). |
| Block | 8 x 8 x 8 voxels. Blocks sit in a GPU hash table; only blocks that a ray reached exist (`N:pages/technical_details.md:36-56`). |
| TSDF | Truncated signed distance along the view ray: positive in front of a surface, negative behind, cut at 4 voxels. |
| Occupancy | Log-odds that a voxel holds an obstacle. 0.5 = unknown. |
| Freespace layer | Per voxel: has it been free for 1 s or more? Used by the `dynamic` mode (Dynablox). |
| ESDF | Distance to the nearest surface voxel, in the whole map, not only near surfaces. |
| Slice | A horizontal band of the ESDF, reduced to 2D: the `DistanceMapSlice` message for Nav2. |
| Mapper | One map with its layers. `static_mapper` and `dynamic_mapper` run side by side (`P:130-163`). |

## Core Architecture

```mermaid
flowchart LR
  subgraph IN["Inputs per camera i = 0..3 (T:15-25)"]
    D["depth/image + camera_info"]
    CO["color/image (optional)"]
    PO["pose from TF (Visual SLAM)"]
    MK["mask/image (human node, camera_0)"]
    LI["pointcloud (3D LiDAR)"]
  end
  subgraph SM["static_mapper"]
    TS["TSDF layer<br/>40 Hz integrate, 5 Hz decay"]
    FS["Freespace layer<br/>(dynamic mode)"]
    ES["ESDF + slice<br/>5 Hz"]
    ME["Mesh<br/>5 Hz"]
  end
  subgraph DM["dynamic_mapper (dynamic / human modes)"]
    OC["Occupancy layer<br/>10 Hz decay toward 0.5"]
    DE["ESDF + slice"]
  end
  D --> TS
  PO --> TS
  LI --> TS
  CO --> ME
  TS --> FS
  FS -->|"pixels in high-confidence freespace = dynamic"| OC
  MK -->|"people pixels"| OC
  TS --> ES
  OC --> DE
  ES --> CMB["combined_map_slice = min(static, dynamic)"]
  DE --> CMB
  ES --> NAV["nvblox_nav2 costmap layer"]
  CMB --> NAV
  ME --> RV["nvblox_rviz_plugin / Foxglove"]
```

### Mapping modes

Plain words: the default map assumes the world stands still.
Two other modes keep moving things in a separate map that forgets them.

| `mapping_type` | `static_mapper` | `dynamic_mapper` | Node | Source |
|---|---|---|---|---|
| `static_tsdf` (default) | TSDF | off | `nvblox_node` | `P:134-159` |
| `static_occupancy` | occupancy | off | `nvblox_node` | `P:139-140` |
| `dynamic` | TSDF + freespace layer | dynamic obstacles, occupancy | `nvblox_node` | `P:145-147` |
| `human_with_static_tsdf` | TSDF | people, occupancy | `nvblox_human_node` | `P:150-152` |
| `human_with_static_occupancy` | occupancy | people, occupancy | `nvblox_human_node` | `P:154-157` |

How each mode routes one depth frame ([src] `nvblox/include/nvblox/mapper/internal/impl/multi_mapper_impl.h:23-126`):

| Mode | TSDF gets | Occupancy layer gets |
|---|---|---|
| `static_tsdf` | All pixels | nothing |
| `dynamic` | All pixels | Pixels whose 3D point lies in high-confidence freespace |
| `human_with_*` | Pixels outside the people mask | Pixels inside the people mask |

The `dynamic` mode keeps the moving object in the TSDF too.
The static ESDF ignores surface voxels that lie in high-confidence freespace ([src] `esdf_integrator.h:64-70`).

## Algorithms

### 1. Projective TSDF update

Plain words: project each voxel into the depth image. Compare its depth with the measured depth.
Average the difference into the voxel, weighted by how much to trust this view.

$$d_k = \operatorname{clip}\!\left(\frac{w\,(z_m - z_v) + W_{k-1}\, d_{k-1}}{w + W_{k-1}},\ -\delta,\ \delta\right), \qquad W_k = \min(W_{k-1} + w,\ W_{\max})$$

| Symbol | Meaning | Default | Source |
|---|---|---|---|
| $z_m$, $z_v$ | Measured depth at the pixel, depth of the voxel center | | [src] `projective_tsdf_integrator_impl.cuh:32-106` |
| $\delta$ | Truncation: 4 voxels | 0.2 m at 5 cm voxels | `P:199` |
| $W_{\max}$ | Weight cap: the map can still change | 5.0 | `P:197` |
| $w$ | Weight of one view: `kInverseSquareWeight`, $1/z_v^2$ | default | `P:200` |
| other weightings | constant, constant drop-off, inverse square drop-off, inverse square TSDF distance penalty | | `P:200` |

The example config `nvblox_base.yaml` overrides the weighting to `inverse_square_tsdf_distance_penalty` ([src] line 78).
Voxels more than $\delta$ behind the surface stay unchanged: the camera cannot see them.
A voxel that projects into an invalid depth pixel loses weight by the factor 0.8 (`P:198`).

### 2. Decay: how the map forgets

| Layer | Rule | Rate | Clears after | Source |
|---|---|---|---|---|
| TSDF (every mode) | weight × 0.95 for voxels that the last frame did not observe; below 0.001 the voxel is unknown | 5 Hz | 167 decays = 33.4 s from weight 5 (our arithmetic) | `P:68`, `P:202-205`, [src] `nvblox_node.cpp:595-600`, `depth_observation_space.h:30-55` |
| Occupancy (dynamic, human) | log-odds + logit(0.4) if occupied, + logit(0.55) if free, stop at 0.5 | 10 Hz | 12 decays = 1.2 s from the clamp logit(0.99) (our arithmetic) | `P:67`, `P:182`, `P:193`, [src] `occupancy_decay_integrator_impl.cuh:36-66`, `projective_occupancy_integrator_impl.cuh:71-72` |

"Without the decay observed dynamic objects stay in the map even if not seen for a long time period" (`P:217`).

### 3. Freespace and dynamic detection (Dynablox)

Plain words: a voxel that stayed free for 1 s becomes "high-confidence free".
A depth point that lands in such a voxel belongs to something that moved in: it is dynamic.
An object that stays 2 s loses that status and becomes part of the static map.

| Rule | Default | Source |
|---|---|---|
| Occupied if TSDF distance ≤ 0.15 m | `max_tsdf_distance_for_occupancy_m` | `P:187` |
| Free after 1 s without occupancy, all 26 neighbors free too | 1000 ms, `check_neighborhood` True | `P:171`, `P:192` |
| Back to occupied after 2 s of continuous occupancy | 2000 ms | `P:191` |
| Occupancy streak survives 0.2 s gaps | 200 ms | `P:188` |
| Paper | Schmid et al., Dynablox, RA-L 2023 | `C:nvblox/technical_details.md:39-44` |
| Limit | Objects slower than the odometry drift stay undetected | `C:nvblox/technical_details.md:54` |

### 4. ESDF, slice and cost map

| Step | Rule | Default | Source |
|---|---|---|---|
| Sites | Seen voxels with abs(TSDF) ≤ 1 voxel | `esdf_integrator_max_site_distance_vox` 1.0 | `P:177` |
| Range | ESDF stops at 2 m | `esdf_integrator_max_distance_m` 2.0 | `P:176` |
| Mode | 2D slice by default | `esdf_mode` 2d | `P:72` |
| Slice band | minimum over z in [min, max] | 0.0 m to 1.0 m | `P:180-181` |
| Unknown cells | +1000 optimistic or -1000 pessimistic; pessimistic is default | `output_pessimistic_distance_map` True | `P:69-70`, `P:99` |
| Nav2 plugin | `nvblox::nav2::NvbloxCostmapLayer`, reads `/nvblox_node/static_map_slice` | `max_obstacle_distance` 1.0, `inflation_distance` 0.5, `max_cost_value` 252 | [src] `nvblox_costmap_layer.cpp:39-56` |

Example slice bands come from [src] `nvblox_examples_bringup/config/nvblox/`.
RealSense: -0.1 to 0.3 m. Isaac Sim: 0.09 to 0.65 m. Ouster OS1: -0.9 to 0.9 m, with 0.1 m voxels.

### 5. Arm planning from the ESDF

Plain words: put balls on the arm links. ESDF at the ball center minus the radius is the free space of that ball.
The gradient of the ESDF points away from the obstacle. A planner moves the path along it.
`nvblox_torch` returns the ESDF and its gradient for any query points (`N:pages/torch_examples_gradients.md:69`).

## Packages, topics, services

| Package | Function | Directory in v5.0 |
|---|---|---|
| `nvblox_ros` | ROS 2 wrapper, `nvblox_node`, `nvblox_human_node` | `nvblox_ros/` |
| `nvblox_nav2` | Nav2 costmap layer for nvblox slices | `nvblox_nav2/` |
| `nvblox_msgs` | `DistanceMapSlice`, `Mesh`, `FilePath`, `EsdfAndGradients` and 7 more | `nvblox_msgs/` |
| `nvblox_rviz_plugin` | Shows the nvblox mesh type in RViz | `nvblox_rviz_plugin/` |
| `nvblox_examples_bringup` | Launch files and configs of all examples | `nvblox_examples/nvblox_examples_bringup/` |
| `realsense_splitter` | Emitter-on frames to nvblox, emitter-off frames to Visual SLAM | `nvblox_examples/realsense_splitter/` |
| `multi_realsense_emitter_synchronizer` | Same emitter state on synchronized cameras | `nvblox_examples/multi_realsense_emitter_synchronizer/` |
| `nvblox_image_padding` | Pads and crops images to the segmentation input size | `nvblox_examples/nvblox_image_padding/` |
| `semantic_label_conversion` | Isaac Sim semantic labels to nvblox masks | `nvblox_examples/semantic_label_conversion/` |
| `nvblox_ros_common` | Shared utilities | `nvblox_ros_common/` |
| `isaac_ros_nvblox` | Meta-package | `isaac_ros_nvblox/` |
| Not in the docs | `nvblox_foxglove`, `nvblox_message_adapters`, `nvblox_ros_python_utils`, `nvblox_test`, `nvblox_test_data` | [src] |

| Topic or service | Type | Use | Source |
|---|---|---|---|
| `camera_{i}/depth/image` | `sensor_msgs/Image` | Depth, float m or uint16 mm | `T:21` |
| `~/static_map_slice` | `nvblox_msgs/DistanceMapSlice` | Input of `nvblox_nav2` | `T:49` |
| `~/combined_map_slice` | `nvblox_msgs/DistanceMapSlice` | Minimum of static and dynamic slices | `T:57-58` |
| `~/mesh` | `nvblox_msgs/Mesh` | Input of `nvblox_rviz_plugin` | `T:42` |
| `~/dynamic_occupancy_layer` | `sensor_msgs/PointCloud2` | People or dynamic voxels | `T:52` |
| `~/save_ply`, `~/save_map`, `~/load_map` | `nvblox_msgs/FilePath` | Mesh and map files | `T:69-76` |
| `~/get_esdf_and_gradient` | `nvblox_msgs/EsdfAndGradients` | Dense ESDF and gradient in a box | `T:69-76` |

Error in the docs (5.0 and 5.1): the topics page names `mesh_update_rate_hz` and `esdf_update_rate_hz`.
The parameters page has `update_mesh_rate_hz` and `update_esdf_rate_hz` (`P:114-115`).

## Performance (upstream, voxel 0.05 m)

Source: `R:index.md:27-197`, unchanged in 5.1. Each stage runs at its own rate. Do not add the rows into one frame time.

| Dataset | Stage | RTX 5090 | RTX 3090 | A3000 laptop | AGX Thor | AGX Orin | Orin Nano |
|---|---|---:|---:|---:|---:|---:|---:|
| Replica | TSDF | 0.1 ms | 0.5 ms | 0.3 ms | 0.4 ms | 0.8 ms | 2.1 ms |
| Replica | Color | 0.3 ms | 0.7 ms | 0.7 ms | 0.8 ms | 1.1 ms | 3.6 ms |
| Replica | Meshing | 0.3 ms | 0.7 ms | 1.3 ms | 1.4 ms | 2.3 ms | 13 ms |
| Replica | ESDF | 0.3 ms | 0.8 ms | 1.2 ms | 1.0 ms | 1.7 ms | 6.2 ms |
| Replica | Dynamics | 0.7 ms | 1.7 ms | 1.4 ms | 1.4 ms | 2.0 ms | n/a |
| Redwood | TSDF | 0.09 ms | 0.2 ms | 0.2 ms | 0.2 ms | 0.5 ms | 1.2 ms |
| Redwood | Color | 0.3 ms | 0.5 ms | 0.5 ms | 0.6 ms | 0.8 ms | 2.6 ms |
| Redwood | Meshing | 0.2 ms | 0.3 ms | 0.5 ms | 0.8 ms | 0.9 ms | 4.2 ms |
| Redwood | ESDF | 0.3 ms | 0.8 ms | 1.0 ms | 1.0 ms | 1.5 ms | 5.1 ms |
| Redwood | Dynamics | 0.4 ms | 1.0 ms | 0.7 ms | 0.8 ms | 1.2 ms | n/a |

Camera limits on Jetson AGX Orin 64 GB, RealSense at 30 Hz: 4 static, 3 segmentation, 4 detection, 4 dynamic.
On x86 with live cameras: 1 camera per mode (`C:nvblox/index.md:41-43`).

## All documentation subjects and where this repository covers them

| Doc subject (pages) | What it teaches | Repository coverage |
|---|---|---|
| Concept, technical details (`C:nvblox/index.md`, `C:nvblox/technical_details.md`, `N:pages/technical_details.md`) | Layers, blocks, modes, Dynablox | Sections 1-4 above. NumPy: [`tsdf.py`](../../fundamentals/tsdf_mapping/tsdf.py), `NvbloxModeMap` in [`nvblox_lab.py`](../../perception/nvblox_lab.py). |
| Parameters (`P:`) | 65 general, 43 mapper parameters | Defaults used by the lab carry `P:` line numbers in the code. |
| Topics and services (`T:`) | ROS interface | Tables above. Not runnable here. |
| Quickstart (`R:isaac_ros_nvblox/index.md`) | Isaac Sim rosbag replay, `ros-lyrical-isaac-ros-nvblox` | Not runnable: needs the Isaac ROS environment. |
| RealSense, multi-RealSense, ZED, Ouster OS1 tutorials (`C:nvblox/tutorials/`) | Live cameras, people modes, LiDAR | Not runnable: no camera, no ROS. Nearest: [`isaac-sim/`](../../isaac-sim/README.md) tutorial 03 fuses simulated D435 depth with this lesson. |
| Troubleshooting (3 pages) | RealSense backend, DDS buffers, Isaac Sim floor | Not applicable without ROS. |
| Core C++ library, sensors, renderer (`N:pages/core_library_*`, `N:pages/renderer_*`) | `Mapper`, pinhole and LiDAR models, Vulkan renderer | Camera model in [`tsdf.project`](../../fundamentals/tsdf_mapping/tsdf.py). C++ build: not done. |
| `nvblox_torch` examples (`N:pages/torch_examples_*`) | Reconstruction, ESDF, gradients, voxels, deep features, RealSense | Runs on Maxwell GPU nodes. Cross-check: [`perception/nvblox_torch_check.py`](../../perception/nvblox_torch_check.py), section "Real nvblox against the NumPy lesson". Not yet run: the SUN3D, gradient and deep-feature examples. |
| Limitations (`N:pages/limitations.md`) | Memory cubic in resolution; no dynamics in `nvblox_torch` | The mode experiment H2 uses the NumPy model because `nvblox_torch` has no dynamic mode (`N:pages/limitations.md:15`). |
| Performance (`R:index.md`) | Per-stage GPU times | Table above. Our own GPU timing: below. |

## Real nvblox against the NumPy lesson

Plain words: we fed the same 8 depth images to the real nvblox library and to our NumPy lesson.
The two TSDF maps are the same. This shows that the lesson follows the nvblox update rule exactly.

| Quantity | NumPy lesson | Real nvblox (H200) |
|---|---:|---:|
| Observed voxels (1 cm, ball scene) | 138,756 | 138,756 (Jaccard 1.0) |
| TSDF difference in the surface band, mean and p95 | 0.000 mm | 0.000 mm |
| Mean weight in the band (cap 5) | 4.9438 | 4.9438 |
| TSDF vs exact distance in the band | 7.872 mm | 7.872 mm |
| ESDF vs exact distance in free space | 3.623 mm | 3.956 mm |
| GPU time per depth frame (median), ESDF update | n/a | 0.642 ms, 6.949 ms |

The TSDF band error is no bug. The TSDF stores the distance along the view ray, not the Euclidean distance.
The ESDFs differ a little: SciPy computes an exact distance transform, nvblox propagates a wavefront.
Source: `perception/figures/nvblox_torch_check.json`. Environment: `/data/dust/group/it/crystalsfirst/aytac/nvblox_torch/venv`.

## Experiments in this repository

Plain words: the experiments test what the docs claim, with the upstream rules and default numbers.
They run in NumPy on the CPU. Run: `pixi run --frozen -e gpusim python perception/nvblox_lab.py`.

| Hypothesis | Setup | Result on 2026-11-28 | Source |
|---|---|---|---|
| H1: $1/z^2$ weighting beats constant weighting | 4 close views, 10 far views, noise $\sigma_z = 0.014\, z^2$ | Surface RMSE 13.84 → 2.70 mm; −81.0 ± 1.4 % over 10 seeds | `perception/figures/nvblox_summary.json` |
| H2a: camera keeps watching | Intruder present 2.0-3.5 s | Cleared after 0.4 s (`static_tsdf`), 1.1 s (`dynamic`, `human_with_static_tsdf`) | same |
| H2b: camera turns away | Same intruder | `static_tsdf` 33.3 s (predicted 33.4 s); occupancy modes 1.1 s (predicted 1.2 s) | same |
| H2c: intruder stands still 3 s | Present 2.0-5.0 s, then camera turns away | `dynamic` 33.4 s: after 2 s it became static. `human_with_static_tsdf` 1.1 s | same |
| H3: ESDF gradients fix an arm path | B601-DM twin, wall between pick and place | Clearance −72.5 mm → +42.9 mm | same |

What H2 teaches:

| Observation | Reason |
|---|---|
| A watched ghost clears fastest in `static_tsdf`. | Free-space rays overwrite the TSDF at once. The occupancy modes wait for the 10 Hz decay. |
| An unwatched ghost stays 33 s in `static_tsdf`. | Only the 5 Hz TSDF decay removes it. |
| `dynamic` cannot tell a person who stops from furniture. | After 2 s of occupancy the freespace resets (`P:191`). The people mode keeps people separate by class. |

The old H2 of 2026-11-27 gave `static_tsdf` a different camera path than the other modes. That made the comparison unfair. This version replaces it.

## Limits

| Limit | Source |
|---|---|
| Poor depth gives a poor map. | `N:pages/limitations.md:7` |
| Memory grows with the cube of the resolution. The map can run out of GPU memory. | `N:pages/limitations.md:11` |
| `nvblox_torch` has no dynamic mode and no incremental visualization. | `N:pages/limitations.md:15-17` |
| Dynamic detection needs accurate poses. | `C:nvblox/technical_details.md:54` |
| `nvblox_torch` wheels need compute capability 7.5 or more: no V100. | `N:pages/installation.md:31`, wheel kernels sm_75 to sm_90 (cuobjdump) |

## Verification

| Check | Command | Result on 2026-11-28 |
|---|---|---|
| Lesson tests | `pixi run --frozen -e gpusim gpu-test` | 34 passed (13 GPU physics, 21 mapping) |
| Lab tests | `third_party/mujoco_playground/.venv/bin/python -m pytest -q tests/test_integrated_portfolio_suite.py` | 7 passed |
| Lab | `pixi run --frozen -e gpusim python perception/nvblox_lab.py` | numbers above, 16 s |
| Real nvblox | `sbatch slurms/nvblox_torch_check.sh` | Slurm 26008457 on an H200: 21 upstream tests passed; cross-check table above |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/isaac_ros_nvblox.md` | 0 long |
