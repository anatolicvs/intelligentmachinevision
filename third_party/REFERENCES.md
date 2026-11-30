# References

This file lists every source that `third_party/` uses. Each repository is a git submodule at the commit in the table. One exception: `bispectrum-website` holds plain files. Rows that say "clone in `$IMV_DATA`" are not submodules.
`$IMV_DATA` is the folder for large data outside the repository. [`tools/env.sh`](../tools/env.sh) sets it. Default `~/imv_data`.
The digest of each source is a private note in `third_party/_digests/`. That folder is not in git.

## Repositories

| Repository | Upstream | Commit | License | Use in this project |
|---|---|---|---|---|
| mujoco_playground | <https://github.com/google-deepmind/mujoco_playground> | `6664040` | Apache-2.0 | GPU simulation and PPO training. SO-101 tasks, deploy and teleoperation code. |
| mujoco_menagerie | <https://github.com/google-deepmind/mujoco_menagerie> | `370c439` | MIT, plus one license for each model | Robot models for training and for the live viewer. |
| physical-ai-studio | <https://github.com/open-edge-platform/physical-ai-studio> | `8f13241` | Apache-2.0 | Imitation learning: ACT, SmolVLA, Pi0.5 on LeRobot 0.6. |
| RoboDojo | <https://github.com/RoboDojo-Benchmark/RoboDojo> | `f57e163` | MIT | Policy-server protocol (`XPolicyLab`) and staged manipulation metrics (`integrations/robodojo/`, `benchmarks/`). |
| RoboLab | <https://github.com/NVlabs/RoboLab> | `9cce00c` | Apache-2.0 | 120-task VLA competency taxonomy, 4-axis OOD shifts, and biomechanical smoothness (`ISJ`, `SPARC`) integrated in `benchmarks/unified_policy_benchmark.py`. |
| examples-monorepo | <https://github.com/rerun-io/examples-monorepo> | `59b2d3a` | No root license file | Perception packages: depth, segmentation, SLAM, TensorRT export. |
| trossen-oss | <https://github.com/rerun-io/trossen-oss> | `beebd8c` | MIT or Apache-2.0 | Rerun data pipeline: collect, refine, train. |
| lerobot-rerun-train-viz | <https://github.com/rerun-io/lerobot> (branch `alexander/train_viz`) | `4e3c0ef` | Apache-2.0 | Pattern for training plots in Rerun. Read only. |
| rerun | <https://github.com/rerun-io/rerun> (tag `0.44.0`) | `f346ba2` | MIT or Apache-2.0 | Source and documentation of the Rerun SDK, Viewer and CLI. Read only; LFS files are pointers. Digest [`rerun.md`](_digests/rerun.md). Lab `perception/object_map/`. |
| pora-exercises | <https://github.com/StanfordASL/pora-exercises> | `02ee142` | No license file | Notebooks of "Principles of Robot Autonomy". |
| robotics | <https://github.com/gtbook/robotics> | `7b786c5` | BSD-3-Clause (code). The prose has its own terms. | Notebooks of "Introduction to Robotics and Perception". |
| xsoma | <https://github.com/nico-bohlinger/xsoma> | `835410a` | MIT | G1 locomotion in JAX. Frontier stage. |
| xmimic | <https://github.com/nico-bohlinger/xmimic> | `54860e1` | MIT | G1 motion tracking in JAX. Frontier stage. |
| mjlab-agility | <https://github.com/nguyenvchuong/mjlab-agility> | `c6be1fb` | Apache-2.0 | Digit V3 locomotion with ONNX export. Frontier stage. |
| exploy | <https://github.com/rai-opensource/exploy> | `53f3222` | MIT | Export of a trained policy with its observation and action code to one ONNX file; C++ ONNX Runtime controller. Used in `integrations/exploy/`. |
| RP1 | <https://github.com/Roboparty/RP1> | `310a5c1` | GPL-3.0 | Hub of the RoboParty RP1 humanoid stack. No code. Digest: [`rp1.md`](_digests/rp1.md). |
| rp1_description | <https://github.com/Roboparty/RP1_description> | `7b7d807` | none (no LICENSE file) | MJCF and URDF models of RP1. Local evaluation only. `integrations/rp1/` reads them. |
| roboparty_inference (clone in `$IMV_DATA`) | <https://github.com/Roboparty/roboparty_inference> | `fd7dfc9` | GPL-3.0 | Deploy configs and 9 RP1 ONNX policies. `integrations/rp1/` reads them at run time. Nothing copied. |
| robolab (clone in `$IMV_DATA`) | <https://github.com/Roboparty/robolab> | `5be2222` | BSD-3-Clause | Isaac Lab tasks `RP1-*`. `slurms/rp1_train.sh` runs `RP1-Flat`. |
| rsl_rl, RoboParty fork (clone in `$IMV_DATA`) | <https://github.com/Roboparty/rsl_rl> | `9fb0cc6` | BSD-3-Clause | PPO with symmetry and AMP for `robolab`. |
| roboparty_train (clone in `$IMV_DATA`) | <https://github.com/Roboparty/roboparty_train> | `1d7fa2f` | none (no LICENSE file) | Workspace and lock file of the RP1 training. |
| IsaacLab (clone in `$IMV_DATA`) | <https://github.com/isaac-sim/IsaacLab> | `e3f7d9f` (`v3.0.0`) | BSD-3-Clause | Training framework of `robolab`. Runs here with the Newton MJWarp solver, no container. |
| roboparty_deploy (clone in `$IMV_DATA`) | <https://github.com/Roboparty/roboparty_deploy> | `c774a67` | GPL-3.0 | ROS 2 deploy workspace. Read only. |
| PartyMimic (clone in `$IMV_DATA`) | <https://github.com/Roboparty/PartyMimic> | `0c17a63` | MIT | Motion tracking for G1 and RP1 on mjlab. Read only: option 4 of the digest. |
| MimicLite, RP1_firmware, roboparty_joystick, rp_dexhand, roboparty_imu, roboparty_motors, roboparty_navigation, legged_lab, Party_OS (clones in `$IMV_DATA`) | `https://github.com/Roboparty/NAME` | `8976240`, `1cfbe77`, `991f904`, `338b53f`, `091d11b`, `015ebe2`, `ceedc03`, `da16d66`, `1362d86` | GPL-3.0; `rp_dexhand`: none selected; `legged_lab`: Apache-2.0 | Read for the inventory of the digest. No role now. |
| isaaclab-microduck | <https://github.com/kabilankb/isaaclab-microduck> | `4310fe0` | Apache-2.0 | Biped on Isaac Lab. Reference only. |
| ml-halo | <https://github.com/apple-aiml-research/ml-halo> | `35d8334` | Apple sample code license | Perceptive humanoid motion. Reference only. |
| VLSplat | <https://github.com/yuntaeJ/VLSplat> | `e70b805` | No root license. 3DGS non-commercial terms apply. | Open-vocabulary 3D segmentation on Gaussian splats. |
| VABAR | <https://github.com/BerkeleyAutomation/VABAR> | `64b594e` | Apache-2.0 | Benchmark for agentic manipulation: 6 task classes on Newton. Installed without RTX; suites build. |
| splat_analyzer | <https://github.com/nigelhartman/splat_analyzer> | `a3cd884` | MIT | 3D object boxes in a Gaussian splat. Real-to-sim layout. |
| TinySDP | <https://github.com/A2R-Lab/TinySDP> | `3acf0f9` | MIT | MPC with a semidefinite obstacle constraint. |
| GLASS | <https://github.com/A2R-Lab/GLASS> | `faf2c7a` | MIT | CUDA linear-algebra primitives for solvers. |
| MPCGPU | <https://github.com/A2R-Lab/MPCGPU> | `3a55f78` | MIT | GPU nonlinear MPC. |
| ergodic-control-sandbox | <https://github.com/MurpheyLab/ergodic-control-sandbox> | `c8b7f60` | GPL-3.0 | Six tutorial notebooks for ergodic control. We read and run them only. `fundamentals/ergodic_control/` holds no notebook code. Digest [`ergodic-control.md`](_digests/ergodic-control.md). |
| survey-physics-embedded-robot-learning | <https://github.com/TUM-AVS/survey-physics-embedded-robot-learning> | `1c59576` | Apache-2.0 | Literature catalog, 375 references. |
| ros2_ros2 | <https://github.com/ros2/ros2> (branch `rolling`) | `f6edfcd` | No license file in the repository | The list `ros2.repos` of the ROS 2 core repositories. Reading only. |
| ros2_examples | <https://github.com/ros2/examples> (branch `rolling`) | `74deefc` | Apache-2.0 | 23 minimal ROS 2 packages. Templates for the lab in `integrations/ros2/`. |
| ros2srrc | <https://github.com/IFRA-Cranfield/ros2srrc> (branch `jazzy`) | `387b262` | Apache-2.0 | One `/Move` action for 15 industrial arms: MoveIt 2, `ros2_control`, Gz Harmonic. Built and run in `integrations/ros2srrc/`. The local branch `humble` keeps `84e20d9`. Digest [`ros2srrc.md`](_digests/ros2srrc.md). |
| abb_ros2_msgs (clone in `$IMV_DATA/ros2srrc_ws/src/`) | <https://github.com/gbartyzel/abb_ros2_msgs> (branch `rolling`) | `071bb1f` | BSD-3-Clause | `ros2srrc_execution` needs `abb_robot_msgs` to build. |
| IFRA_ObjectPose (clone in `$IMV_DATA/ros2srrc_ws/src/`) | <https://github.com/IFRA-Cranfield/IFRA_ObjectPose> (branch `jazzy`) | `2300467` | Apache-2.0 | Install step of `ros2srrc`. Built, not used in a check. |
| ros2_RobotiqGripper (clone in `$IMV_DATA/ros2srrc_ws/src/`) | <https://github.com/IFRA-Cranfield/ros2_RobotiqGripper> (branch `jazzy`) | `7e13464` | Apache-2.0 | `ExecuteProgram.py` imports its client. |
| IFRA_LinkAttacher (clone in `$IMV_DATA/ros2srrc_ws/src/`) | <https://github.com/IFRA-Cranfield/IFRA_LinkAttacher> (branch `jazzy`) | `1a32b46` | Apache-2.0 | The Gz world of `ros2srrc` loads its plugin. |
| plain_slam_ros2 | <https://github.com/NaokiAkai/plain_slam_ros2> | `0c4b610` | Custom: free for academic and personal use, no commercial use without written permission (`LICENSE.txt`) | LiDAR-inertial odometry, SLAM with loop closure and localization in plain C++ for ROS 2. Built and measured in `integrations/plain_slam/`. Digest [`plain_slam_ros2.md`](_digests/plain_slam_ros2.md). |
| ros_k8s | <https://github.com/fujitatomoya/ros_k8s> | `53a607c` | CC BY 4.0 | ROS 2 on Kubernetes. Reference only. |
| awesome-robotics-projects | <https://github.com/mjyc/awesome-robotics-projects> | `9943f0e` | CC0-1.0 | Link list of open robot projects. |
| turtlebot3-lime-isaac-sim | <https://github.com/an-robotics/turtlebot3-lime-isaac-sim> | `15eb2f6` | Apache-2.0 | 17 Isaac Sim 6.2 + ROS 2 Jazzy tutorials for the TurtleBot3 Lime mobile manipulator. Adapted to Slurm/Singularity and integrated with project RL, control, mapping and sensor fusion in `isaac-sim/`. |
| urdf2vla | <https://github.com/momoiorg-repository/urdf2vla> | `5aff381` | Apache-2.0 | End-to-end URDF → Isaac Lab Arena 3.0 (Isaac Sim 6.2) → LeRobot v2.1 → NVIDIA Isaac GR00T N1.7 fine-tuning & ZMQ evaluation pipeline. Adapted to Slurm and Singularity, and integrated as runnable tutorials in `vla/`. |
| vipe (MetricTrail) | <https://github.com/nv-tlabs/vipe> | `d486415` | Apache-2.0 / MIT / BSD-3 | NVIDIA Spatial Intelligence Lab **MetricTrail** streaming 3D reconstruction (`vipe/metrictrail/`). It uses soft metric depth priors in local BA and zero-init DINOv3 patch fusion (`perception/metrictrail_lab.py`). |
| nvblox & isaac_ros_nvblox | <https://github.com/nvidia-isaac/nvblox>, <https://github.com/NVIDIA-ISAAC-ROS/isaac_ros_nvblox> | `public` / `main` | Apache-2.0 | Real-time GPU $8^3$ block-hashed TSDF, Dynamic/People occupancy decay, 2D Nav2 costmap slicing, and 3D ESDF manipulator clearance (`fundamentals/tsdf_mapping/`, `perception/nvblox_lab.py`). |
| reBot-DevArm | <https://github.com/Seeed-Projects/reBot-DevArm> | `7c85670` | Apache-2.0 / Open Hardware | Official Seeed Studio **reBot-Arm B601-DM** URDF, MJCF, Damiao CAN-FD specs, and camera brackets (`hardware/rebot_b601_dm/`). |
| SpatialClaw | <https://github.com/NVlabs/SpatialClaw> | `486b1b9` | NVIDIA Source Code License-NC | NeurIPS 2026 stateful Python code-as-action spatial reasoning agent (`agents/spatialclaw_workflow/`). |
| click3r & click3r-website | <https://github.com/UVA-Computer-Vision-Lab/click3r> (`main` & `gh-pages`) | `b245b6a` / `8492e85` | MIT (code), CC BY-NC-SA 4.0 (weights) | NeurIPS 2026 single-pass interactive stereo 3D pointmap refinement with $1..8$ correspondence clicks (`perception/click3r_and_bispectrum_lab.py`). |
| bispectrum & bispectrum-website | <https://github.com/geometric-intelligence/bispectrum>, <https://johmathe.github.io/bispectrum/> | `fbda28f` | MIT | NeurIPS 2026 selective $G$-bispectra (`SO2onDisk`, `CnonCn`, `DnonDn`) for complete, invertible group-invariant perception & equivariant VLA control (`perception/click3r_and_bispectrum_lab.py`, `benchmarks/`). |
| nemotron-vla | <https://github.com/keivalya/nemotron-vla> | `2221539` | MIT | Open-source VLA reference pairing NVIDIA RADIO + Nemotron Nano 9B v2 + Cross-Attention + Diffusion Head; combined with `nvidia/nemotron-labs-sigma` distillation in `SigmaDistilledVLA` (`benchmarks/`). |
| robotics_transformer (RT-1) | <https://github.com/google-research/robotics_transformer> | `4569641` | Apache-2.0 | Official RT-1: FiLM-EfficientNet, TokenLearner, 256-bin action tokenizer, 3 checkpoints with 6 data files in Git LFS. The clone takes 4.46 GB: 2.30 GB of files and 2.16 GB in its `.git` folder (`integrations/robotics_transformer/results/disk_usage.json`). The training checkpoint `rt1multirobot/ckpt-589960` ends early upstream; its SavedModel runs. Runs here: [`integrations/robotics_transformer/`](../integrations/robotics_transformer/README.md). Digests [`robotics_transformer.md`](_digests/robotics_transformer.md), [`rt-x.md`](_digests/rt-x.md). |
| open_x_embodiment | <https://github.com/google-deepmind/open_x_embodiment> | `9eeb68b` | Apache-2.0 (code), CC-BY-4.0 (data) | OXE dataset colabs and Flax RT-1-X. Data used here: LeRobot port `lerobot/utokyo_xarm_pick_and_place` in `$IMV_DATA/oxe/`. |
| openpi | <https://github.com/Physical-Intelligence/openpi> | `215abfb` | Apache-2.0 (code); the repository also has `LICENSE_GEMMA.txt` | Official pi0, pi0-FAST and pi0.5 code. `third_party/openpi` is the submodule: a real directory. The uv environment, 4 checkpoints (45 GB), FFmpeg 7 libraries and a DROID sample are in `$IMV_DATA/openpi`. Its `repo` entry is a link back to the submodule. Tests, inference and real frames: `slurms/vla_openpi_check.sh`. Digest [`iclr26_vla.md`](_digests/iclr26_vla.md). |
| LIBERO | <https://github.com/Lifelong-Robot-Learning/LIBERO> | `f78abd6` | MIT (code), CC BY 4.0 (datasets) | Benchmark of lesson E. It is the submodule `third_party/libero` of openpi, not a submodule of this repository. Its Python 3.8 environment (5.1 GB) is in `$IMV_DATA/openpi/libero_venv`. Lesson: [`vla/libero_eval/`](../vla/libero_eval/README.md). |
| cosmos-framework | <https://github.com/NVIDIA/cosmos-framework> | `1f17379` | OpenMDW-1.1 (code and models); vendored code Apache-2.0 | Training and serving framework of the Cosmos 3 world models. `third_party/cosmos-framework` is the submodule. The folder `$IMV_DATA/cosmos` holds the uv environment (16 GB) and 3 model checkpoints (76 GB). It also holds the LIBERO-10 data and the LIBERO simulator environment. Lesson [`integrations/cosmos3/`](../integrations/cosmos3/README.md), jobs `slurms/cosmos3_*.sh`. Digest [`cosmos-framework.md`](_digests/cosmos-framework.md). |
| CompVLA | <https://github.com/compvla/CompVLA> | `8393e22` | Apache-2.0 (code), CC BY 4.0 (demonstrations) | Official CompVLA: model, training code and the conversion from raw Franka data to LeRobot (30 files). No trained weights and no controller. `vla/tests/test_compvla_methods.py` imports its label code. Demonstrations: `$IMV_DATA/compvla/raw_data/`. Training with its `train.py`: [`integrations/compvla/`](../integrations/compvla/README.md). |

The course base of this repository is <https://github.com/mees-robot-learning-course/ethz-course-2026>.

## Books and Courses

| Source | Link | Use |
|---|---|---|
| Gammelli, Lorenzetti, Luo, Zardini, Pavone. "Principles of Robot Autonomy". Cambridge University Press, 2026. | <https://porabook.com/book/>, [arXiv 2608.03496](https://arxiv.org/abs/2608.03496) | The main text. 22 chapter digests in `_digests/pora/`. |
| Dellaert, Hutchinson. "Introduction to Robotics and Perception". | <https://www.roboticsbook.org> | Second text for perception and estimation. |
| Stanford AA203 and AA174A lecture recordings | <https://porabook.com/lectures/> | Lectures for the book chapters. |
| "Introduction to Mobile Robotics", University of Freiburg, SS 2016. | <http://ais.informatik.uni-freiburg.de/teaching/ss16/robotics/index_en.php> | Probabilistic robotics, filters, SLAM. |
| "Introduction to Mobile Robotics", University of Freiburg, SS 2023. | <http://ais.informatik.uni-freiburg.de/teaching/ss23/robotics/index_en.php> | The course of [`mobile_robotics/`](../mobile_robotics/README.md): 14 lessons. Slides, sheets, solutions and frameworks stay in a private copy; the page states no license. Digest [`freiburg_ss23.md`](_digests/freiburg_ss23.md). |
| OpenAI Spinning Up, "Running Experiments" | <https://spinningup.openai.com/en/latest/user/running.html> | Experiment discipline: seeds and grids. |
| Stable-Baselines3, PPO | <https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html> | Reference PPO implementation. |
| Murray. "Optimization-Based Control", version 2.3h, 2023. Supplement to Åström and Murray, "Feedback Systems", 2nd edition. | <https://fbswiki.org/wiki/index.php/Supplement:_Optimization-Based_Control> | Second text for control and estimation. Digest [`obc.md`](_digests/obc.md). Cross-checks in `fundamentals/closed_loop/obc_crosscheck.py`. Private copy in `_web/obc/`: individual use only, no reproduction. |

## Papers

| Paper | Link | Use |
|---|---|---|
| "A Decade of Learning-Based Control: From Theoretic Foundations to Practical Deployment". CDC tutorial paper, 2026. | [arXiv 2610.29187](https://arxiv.org/abs/2610.29187), <https://learning-based-control.github.io/tutorial/> | Stability and safety of learned controllers. Abstract and site read. |
| TUM-AVS. Survey of physics-embedded robot learning. 2026. | [arXiv 2609.22319](https://arxiv.org/abs/2609.22319) | Taxonomy of physics in robot learning. |
| A2R Lab. TinySDP. RSS 2026. | [arXiv 2605.13748](https://arxiv.org/abs/2605.13748) | Semidefinite MPC. |
| A2R Lab. GLASS. 2026. | [arXiv 2609.28179](https://arxiv.org/abs/2609.28179) | GPU linear algebra for robotics. |
| A2R Lab. MPCGPU. ICRA 2024. | [arXiv 2309.08079](https://arxiv.org/abs/2309.08079) | GPU nonlinear MPC. |
| Apple. HALO. 2026. | [arXiv 2611.06908](https://arxiv.org/abs/2611.06908) | Perceptive whole-body humanoid motion. |
| NVIDIA SIL. "MetricTrail: Revisiting the Power of Metric Depth and Local Optimization for Long-Sequence Streaming 3D Reconstruction". 2026. | [`research/metrictrail_2611.07555.pdf`](../research/metrictrail_2611.07555.pdf), [arXiv 2611.07555](https://arxiv.org/abs/2611.07555) | Streaming metric SLAM & zero-init DINOv3 patch fusion (`perception/metrictrail_lab.py`). |
| NVIDIA. "ViPE: Video Pose Engine for 3D Geometric Perception". 2025. | [`research/vipe_2508.10934.pdf`](../research/vipe_2508.10934.pdf), [arXiv 2508.10934](https://arxiv.org/abs/2508.10934) | Companion calibration & pose engine under `third_party/vipe`. |
| Millane et al. "nvblox: GPU-Accelerated Incremental Signed Distance Field Mapping". ICRA 2024. | [`research/nvblox_2211.00714.pdf`](../research/nvblox_2211.00714.pdf), [arXiv 2211.00714](https://arxiv.org/abs/2211.00714) | Block-hashed TSDF/ESDF & dynamic occupancy (`perception/nvblox_lab.py`). |
| NVIDIA & KAIST. "SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning". NeurIPS 2026. | [`research/spatialclaw_2606.13673.pdf`](../research/spatialclaw_2606.13673.pdf), [arXiv 2606.13673](https://arxiv.org/abs/2606.13673) | Stateful Python code-as-action spatial agent (`agents/spatialclaw_workflow/`). |
| UVA CV Lab. "Click3R: Interactive Stereo 3D Reconstruction with Sparse Correspondence Clicks". NeurIPS 2026. | [`research/click3r_2611.12875.pdf`](../research/click3r_2611.12875.pdf), [arXiv 2611.12875](https://arxiv.org/abs/2611.12875) | Single-pass interactive stereo pointmaps (`perception/click3r_and_bispectrum_lab.py`). |
| Mathé, Myers Lantow, Mataigne, Miolane. "bispectrum: Selective G-Bispectra Made Practical". NeurIPS 2026. | [`research/bispectrum_2605.07270.pdf`](../research/bispectrum_2605.07270.pdf), [arXiv 2605.07270](https://arxiv.org/abs/2605.07270) | Linear-complexity complete group invariants (`SO2onDisk`, `CnonCn`) for vision & VLA. |
| NVIDIA. "Large Language Continuous Diffusion Models" (`Nemotron-Labs-Sigma`). 2026. | [`research/nemotron_sigma_2610.02665.pdf`](../research/nemotron_sigma_2610.02665.pdf), [arXiv 2610.02665](https://arxiv.org/abs/2610.02665) | Continuous block diffusion + few-step trajectory distillation (`SigmaDistilledVLA`). |
| NVIDIA. "GR00T 2: Scaling Robot Foundation Models for Generalization, Dexterity, and Adaptation". Whitepaper, 2026. | [`research/gr00t2_whitepaper.pdf`](../research/gr00t2_whitepaper.pdf), [project page](https://research.nvidia.com/labs/gear/gr00t-2/) | World-action model; digest [`gr00t-2.md`](_digests/gr00t-2.md); code [`vla/vla_lab/gr00t2_methods.py`](../vla/vla_lab/gr00t2_methods.py). |
| Schulman et al. "Proximal Policy Optimization Algorithms". 2017. | [`research/ppo_1707.06347.pdf`](../research/ppo_1707.06347.pdf), [arXiv 1707.06347](https://arxiv.org/abs/1707.06347) | Digest [`ppo.md`](_digests/ppo.md); tests `reinforcement_learning/tests/test_ppo_paper.py`. |
| Brohan et al. "RT-2: Vision-Language-Action Models Transfer Web Knowledge to Robotic Control". 2023. | [`research/rt2_2307.15818.pdf`](../research/rt2_2307.15818.pdf), [arXiv 2307.15818](https://arxiv.org/abs/2307.15818) | Digest [`rt-x.md`](_digests/rt-x.md). |
| Brohan et al. "RT-1: Robotics Transformer for Real-World Control at Scale". 2022. | [arXiv 2212.06817](https://arxiv.org/abs/2212.06817) | Digest [`robotics_transformer.md`](_digests/robotics_transformer.md); code `third_party/robotics_transformer`. |
| Kim, Ha, Park, Song, Jeong, Hwang, Fu, Park. "CompVLA: A Variable Compliance Vision-Language-Action Model for Contact-rich Manipulation". CoRL 2026. | [`research/compvla_2609.23614.pdf`](../research/compvla_2609.23614.pdf), [arXiv 2609.23614](https://arxiv.org/abs/2609.23614) | Stiffness and virtual displacement as part of the action. Digest [`compvla.md`](_digests/compvla.md); code [`vla/vla_lab/compvla_methods.py`](../vla/vla_lab/compvla_methods.py). |
| Grisetti, Stachniss, Burgard. "Improved Techniques for Grid Mapping With Rao-Blackwellized Particle Filters". IEEE Transactions on Robotics 23(1), 2007. | [Authors' PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti07tro.pdf) | The paper behind Freiburg lecture 15. [`lecture15_grid_slam/`](../mobile_robotics/lecture15_grid_slam/README.md) compares its proposal (eq. 15-17) with the form of the deck. |
| Grisetti, Kümmerle, Stachniss, Burgard. "A Tutorial on Graph-Based SLAM". IEEE Intelligent Transportation Systems Magazine 2(4):31-43, 2010. | [PDF](http://www2.informatik.uni-freiburg.de/~stachnis/pdf/grisetti10titsmag.pdf) | Edge error, Jacobians, $H$ and $b$, the anchor and the block count of [`lecture16_graph_slam/`](../mobile_robotics/lecture16_graph_slam/README.md). |
| Madsen, Nielsen, Tingleff. "Methods for Non-Linear Least Squares Problems", 2nd edition. DTU, 2004. | [PDF](https://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf) | The damping update of Levenberg-Marquardt (Algorithm 3.16) in `lecture16_graph_slam`. |
| Carlone, Censi. "From Angular Manifolds to the Integer Lattice: Guaranteed Orientation Estimation With Application to Pose Graph Optimization". IEEE Transactions on Robotics 30(2):475-492, 2014. | <https://lucacarlone.mit.edu/datasets/> | The data set page asks for this citation. It is the source of the Intel, MIT and M3500 graphs of `lecture16_graph_slam`. |
| Olson, Leonard, Teller. "Fast Iterative Alignment of Pose Graphs with Poor Initial Estimates". ICRA 2006. | Cited on <https://lucacarlone.mit.edu/datasets/> | The Manhattan world M3500, and the idea of `simulate_manhattan` in `lecture16_graph_slam`. |
| Arun, Huang, Blostein. "Least-Squares Fitting of Two 3-D Point Sets". IEEE Transactions on Pattern Analysis and Machine Intelligence 9(5), 1987. | DOI 10.1109/TPAMI.1987.4767965 | The reflection case of the SVD step in [`sheet10_icp/`](../mobile_robotics/sheet10_icp/README.md). |
| Likhachev, Gordon, Thrun. "ARA*: Anytime A* with Provable Bounds on Sub-Optimality". NIPS 2003. | none | The cost bound of weighted A* in [`sheet11_planning/`](../mobile_robotics/sheet11_planning/README.md). |
| Brock, Khatib. "High-Speed Navigation Using the Global Dynamic Window Approach". ICRA 1999. | none | The DWA of `sheet11_planning`, as Ögren and Leonard describe it. |
| Ögren, Leonard. "A Convergent Dynamic Window Approach to Obstacle Avoidance". IEEE Transactions on Robotics 21(2), 2005. | none | Section II gives the DWA terms that `sheet11_planning` uses. |
| Open X-Embodiment Collaboration. "Open X-Embodiment: Robotic Learning Datasets and RT-X Models". 2023. | [`research/open_x_embodiment_2310.08864.pdf`](../research/open_x_embodiment_2310.08864.pdf), [arXiv 2310.08864](https://arxiv.org/abs/2310.08864) | Digest [`rt-x.md`](_digests/rt-x.md). |
| Pertsch et al. "FAST: Efficient Action Tokenization for Vision-Language-Action Models". 2025. | [arXiv 2501.09747](https://arxiv.org/abs/2501.09747) | DCT and byte-pair action tokens. Lesson B in [`iclr26_vla.md`](_digests/iclr26_vla.md); code [`vla/vla_lab/action_chunk_tokenizers.py`](../vla/vla_lab/action_chunk_tokenizers.py). |
| Zhou et al. "BEAST: Efficient Tokenization of B-Splines Encoded Action Sequences for Imitation Learning". 2025. | [arXiv 2506.06072](https://arxiv.org/abs/2506.06072) | B-spline action tokens. Lesson B in [`iclr26_vla.md`](_digests/iclr26_vla.md). |
| Liang et al. "Discrete Diffusion VLA: Bringing Discrete Diffusion to Action Decoding in Vision-Language-Action Policies". 2025. | [arXiv 2508.20072](https://arxiv.org/abs/2508.20072) | Masked discrete diffusion decoding. Lesson C in [`iclr26_vla.md`](_digests/iclr26_vla.md); code [`vla/vla_lab/discrete_diffusion.py`](../vla/vla_lab/discrete_diffusion.py). |
| Yue, Le. "Imitation Learning" tutorial, ICML 2018. | [`imitation_learning/tutorials/icml2018_il/icml2018_imitation_learning_tutorial.pdf`](../imitation_learning/tutorials/icml2018_il/icml2018_imitation_learning_tutorial.pdf), <https://sites.google.com/view/icml2018-imitation-learning/> | Lesson with BC vs DAgger experiment. |
| Kumar, Levine. "Offline Reinforcement Learning: From Algorithms to Practical Challenges", NeurIPS 2020 tutorial. | [`reinforcement_learning/offline_rl/offline_rl_tutorial_slides.pdf`](../reinforcement_learning/offline_rl/offline_rl_tutorial_slides.pdf), Colab copy in the same folder | Lesson [`offline_rl/`](../reinforcement_learning/offline_rl/README.md). |
| NVIDIA. "RoboLab: Open and Reproducible Embodied Intelligence Evaluation". RSS 2026. | [`research/robolab_2604.09860.pdf`](../research/robolab_2604.09860.pdf), [arXiv 2604.09860](https://arxiv.org/abs/2604.09860) | 120-task competency suite, OOD perturbations, and `ISJ`/`SPARC` smoothness metrics. |
| RoboDojo & XPolicyLab Teams. "RoboDojo" & "XPolicyLab". 2026. | [`research/robodojo_2607.04434.pdf`](../research/robodojo_2607.04434.pdf), [`research/xpolicylab_2608.09892.pdf`](../research/xpolicylab_2608.09892.pdf) | Unified WebSocket policy protocol & staged manipulation benchmark. |
| Sun, Bilaloglu, Rao, Ivic, Sartoretti, Fitzsimons, Abraham, Calinon, Murphey. "Ergodic Control and Controlled Diffusion for Robot Learning: Review and Tutorial". 2026. | [`research/ergodic_control_2609.13295.pdf`](../research/ergodic_control_2609.13295.pdf), [arXiv 2609.13295](https://arxiv.org/abs/2609.13295) | Digest [`ergodic-control.md`](_digests/ergodic-control.md); lesson [`fundamentals/ergodic_control/`](../fundamentals/ergodic_control/README.md). |
| Wang et al. "P-BFM: Perceptive Behavioral Foundation Models for Humanoid Control via Unsupervised Reinforcement Learning". ICLR 2027, as the RP1 README states. | [arXiv 2610.15833](https://arxiv.org/abs/2610.15833) | Cited by the RP1 hub. Abstract page opened, paper not read. |
| Han et al. "I-BFM: Reward-Conditioned Robust Humanoid Interaction via Unsupervised Reinforcement Learning". ICRA, as the RP1 README states. | [arXiv 2610.06129](https://arxiv.org/abs/2610.06129) | Cited by the RP1 hub. Abstract page opened, paper not read. |
| Ye et al. "PredActor: Predictive Action Diffusion for Steerable Onboard Humanoid Control". ICRA, as the RP1 README states. | [arXiv 2609.24840](https://arxiv.org/abs/2609.24840) | Cited by the RP1 hub. Abstract page opened, paper not read. |
| Dong et al. "From Hitter to Player: Separating Motor Execution and Strategy in Competitive Humanoid Table Tennis". ICRA, as the RP1 README states. | [arXiv 2610.14067](https://arxiv.org/abs/2610.14067) | Cited by the RP1 hub. Abstract page opened, paper not read. |
| Sun, Zhao, Zhang. "INTACT: Isomorphic Intent-to-Action Learning for Search-Free World Models". ICLR, as the RP1 README states. | [arXiv 2607.26056](https://arxiv.org/abs/2607.26056) | Cited by the RP1 hub. Abstract page opened, paper not read. |
| Liu. "VIStream: Bringing Inertial Sensing to Streaming Geometric Foundation Models". ICRA, as the RP1 README states. | <https://github.com/CN-MingZheLiu/vistream> | Cited by the RP1 hub. Not opened. |
| Segal, Haehnel, Thrun. "Generalized-ICP". RSS 2009. | Cited in `third_party/plain_slam_ros2/doc/en/root.bib` | Loop search of `slam_3d_node`. Digest [`plain_slam_ros2.md`](_digests/plain_slam_ros2.md). |
| Xu, Cai, He, Lin, Zhang. "FAST-LIO2: Fast Direct LiDAR-Inertial Odometry". IEEE T-RO 2022. | Cited in `root.bib` | Iterated Kalman filter LIO: the form of the tight coupling in `plain_slam_ros2`. |
| Chen, Nemiroff, Lopez. "Direct LiDAR-Inertial Odometry". ICRA 2023. Lopez. "A contracting hierarchical observer for pose-inertial fusion". [arXiv 2303.02777](https://arxiv.org/abs/2303.02777). | Cited in `root.bib` | The observer of the loose coupling. |
| Forster, Carlone, Dellaert, Scaramuzza. "On-Manifold Preintegration for Real-Time Visual-Inertial Odometry". IEEE T-RO 2017. | Cited in `root.bib` | IMU preintegration. |
| Sturm, Engelhard, Endres, Burgard, Cremers. "A Benchmark for the Evaluation of RGB-D SLAM Systems". IROS 2012. | Not in the repository | Definitions of ATE and RPE in `integrations/plain_slam/metrics.py`. |
| Ramezani, Wang, Camurri, Wisth, Mattamala, Fallon. "The Newer College Dataset: Handheld LiDAR, Inertial and Vision with Ground Truth". IROS 2020. | [doi 10.1109/IROS45743.2020.9340849](https://doi.org/10.1109/IROS45743.2020.9340849) | Real-data check of `integrations/plain_slam/`. |
| Liu, Zhu, Gao, Feng, Liu, Zhu, Stone. "LIBERO: Benchmarking Knowledge Transfer for Lifelong Robot Learning". 2023. | [arXiv 2306.03310](https://arxiv.org/abs/2306.03310) | The benchmark of lesson E. Not opened: the facts come from the repository files. |
| NVIDIA. "Cosmos 3: Omnimodal World Models for Physical AI". Technical report, 2026-06-22, 139 pages. | [`research/cosmos3_technical_report.pdf`](../research/cosmos3_technical_report.pdf), <https://research.nvidia.com/labs/cosmos-lab/cosmos3/technical-report.pdf> | Two-tower architecture, action representation, action data, LIBERO-10 and RoboLab results. Pages 1, 7-14, 24-25, 31-32 and 65-70 read. Digest [`cosmos-framework.md`](_digests/cosmos-framework.md). |

The arXiv numbers of the repository papers come from the repository files. Nobody opened them.

## Tools and Web Pages

| Source | Link | Use |
|---|---|---|
| MuJoCo live viewer | <https://live.mujoco.org/> | Look at a robot model in the browser. |
| python-control 0.10.2 | <https://python-control.readthedocs.io/en/0.10.2/> | Reference for `lqr`, `dlqr`, `dlqe` and `linearize` in the OBC cross-checks. uv environment `$IMV_DATA/obc/venv`. |
| Rerun, "What is Rerun" | <https://rerun.io/learn/what-is-rerun> | The data layer for robot episodes. |
| Rerun web viewer JavaScript package | <https://ref.rerun.io/docs/js/stable/web-viewer/index.html> | Embedded viewer in `tools/serve_recordings.py`. |
| Rerun snippet index | <https://github.com/rerun-io/rerun/blob/latest/docs/snippets/INDEX.md> | Logging patterns. `lerobot_export` for dataset export. |
| Rerun example: DROID semantic search | <https://rerun.io/examples/robotics/droid_semantic_search> | Search episodes by text or image. |
| Rerun example: LeRobot | <https://rerun.io/examples/generative-vision/lerobot> | Training plots in Rerun. |
| Rerun example: animated URDF | <https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd> | A URDF driven by logged joint states. Digest: [`rerun.md`](_digests/rerun.md), section 12. Idea for the README image; credits in `assets/readme/CREDITS.md`. |
| `rerun-lerobot` | <https://pypi.org/project/rerun-lerobot/> | Rerun recordings to LeRobot v3 datasets. |
| SciPy `linear_sum_assignment` | <https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.linear_sum_assignment.html> | Assignment solver of the object map (`perception/object_map/tracker.py`). |
| gpuasm | <https://gpuasm.com/> | Inspect GPU machine code of simulation and solver kernels. |
| SASS King, Part 1 | <https://florianmattana.com/posts/sass_king/> | How to read NVIDIA SASS. |
| NVIDIA Isaac ROS 5.0 | <https://blogs.nvidia.com/blog/isaac-ros-5-0-agentic-open-source-robotics/> | GPU perception on the robot computer. |
| Isaac ROS Nvblox | <https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html> | 3D reconstruction and cost maps. |
| L. Carlone, 2D pose-graph data sets | <https://lucacarlone.mit.edu/datasets/> | The Intel, MIT and M3500 g2o files of `lecture16_graph_slam`. The page gives no license for the data files. |
| SE-Sync repository, `data/` folder (commit `9b631b6`) | <https://github.com/david-m-rosen/SE-Sync> | Four more g2o graphs of `lecture16_graph_slam`. The LGPL-3.0 covers the code only. |
| g2o, `g2o/core/robust_kernel_impl.cpp` | <https://github.com/RainerKuemmerle/g2o> | The Huber and Cauchy kernels of `lecture16_graph_slam`. |
| GR00T 2 project page | <https://research.nvidia.com/labs/gear/gr00t-2/> | Videos and charts of GR00T 2; mirror in `$IMV_DATA/gr00t-2/site/`. |
| PhysicalAI Human-1M-100K | <https://huggingface.co/datasets/nvidia/PhysicalAI-Human-1M-100K> | 100,000 h egocentric human video, CC-BY-4.0; card and LeRobot v3.0 samples in `$IMV_DATA/gr00t-2/human-1m-100k/`. |
| CompVLA article and project page | <https://www.microsoft.com/en-us/research/articles/compvla-stiffness-as-a-learnable-action-for-robots/>, <https://compvla.github.io/> | Article of Microsoft Research Asia and the project page with videos; copies in `$IMV_DATA/compvla/site/`. |
| CompVLA demonstrations | <https://drive.google.com/drive/folders/15SLhbUN81K4f6syi3K83eudc17dwK3hx> | 442 teleoperated Franka episodes of 4 tasks with wrist force and torque. CC BY 4.0, 5.77 GB of zip files. Copy: `$IMV_DATA/compvla/raw_data/`. |
| LeRobot v0.4.3 | <https://github.com/huggingface/lerobot/tree/v0.4.3> | Apache-2.0. The base of the CompVLA code. `integrations/compvla/install_env.sh` installs it from the git tag. |
| `lerobot/pi0_base` | <https://huggingface.co/lerobot/pi0_base> | Start weights of the CompVLA training, 14.0 GB, Gemma license, not gated. Copy: `$IMV_DATA/compvla/checkpoints/pi0/`. |
| `google/paligemma-3b-pt-224` | <https://huggingface.co/google/paligemma-3b-pt-224> | Tokenizer of pi0 and CompVLA. Gemma license, gated: an account must accept the license on the model page. |
| M. Reuss, "State of VLA Research at ICLR 2026" (blog post, October 2025) | <https://mbreuss.github.io/blog_post_iclr_26_vla.html> | Map of the ICLR 2026 VLA submissions and a guide to benchmark numbers. Digest [`iclr26_vla.md`](_digests/iclr26_vla.md); private copy in `third_party/_web/iclr26_vla/`. |
| FAST+ action tokenizer | <https://huggingface.co/physical-intelligence/fast> | Official FAST tokenizer (Apache-2.0), revision `ec4d7aa7`; copy in `$IMV_DATA/openpi/hf_fast/`. Compared with our tokenizer in lesson B. |
| DROID 1.0.1, LeRobot v2.1 copy | <https://huggingface.co/datasets/cadene/droid_1.0.1> | 95,600 Franka episodes, revision `56b622ac`. The dataset card has the tag `apache-2.0`. We use 40 episodes (95.5 MB) in `$IMV_DATA/openpi/droid_sample/`. Use: open-loop prediction with `pi05_droid`, lesson D, part 2 of [`iclr26_vla.md`](_digests/iclr26_vla.md). |
| FFmpeg 7.1.5 shared build | <https://github.com/BtbN/FFmpeg-Builds/releases/tag/autobuild-2026-07-31-14-10> | LGPL-3.0 build with the codecs inside the 7 FFmpeg libraries. Copy in `$IMV_DATA/openpi/ffmpeg7/lib/`. It lets torchcodec 0.4.0 load in the openpi environment. Tool: `vla/tools/openpi_fetch_ffmpeg.py`. |
| openpi checkpoint `pi05_libero` | `gs://openpi-assets/checkpoints/pi05_libero`, named in `third_party/openpi/examples/libero/README.md:66` | pi0.5 fine-tuned on LIBERO: 16 files, 12.44 GB. Copy in `$IMV_DATA/openpi/checkpoints/pi05_libero`. The bucket folder has no license file. Evaluated in lesson E. |
| LIBERO demonstrations in LeRobot format | <https://huggingface.co/datasets/physical-intelligence/libero> | 1,693 episodes, 34.94 GB, CC-BY-4.0. Copy in `$IMV_DATA/openpi/hf_home/lerobot/`. Data of the training path check of lesson E. |
| Isaac Sim 6.2.0 and NuRec | <https://radiancefields.com/nvidia-isaac-sim-6-2-0-turns-on-gaussian-depth-and-albedo-for-nurec-scenes> | Gaussian-splat scenes as simulation assets. |
| Seeed reBot Arm for VLA research | <https://www.seeedstudio.com/blog/2026/11/09/choose-a-robot-arm-to-buy-for-vla-research-seeed-rebot-arm-is-built-for-it-industrial-precision-with-nvidia-isaac-and-hf-lerobot/> | Robot purchase decision. The page was not readable; facts come from search results. |
| Seeed reBot DevArm design files | <https://github.com/Seeed-Projects/reBot-DevArm> | Open hardware of the reBot arm. |
| ROS 2 Jazzy: distributions and EOL dates | <https://docs.ros.org/en/jazzy/Releases.html> | Support window in [`ros2_jazzy.md`](_digests/ros2_jazzy.md). Read from `ros2/ros2_documentation`, branch `jazzy`, `aa1ff893b0`. |
| ROS 2 Jazzy release notes | <https://docs.ros.org/en/jazzy/Releases/Release-Jazzy-Jalisco.html> | Platforms, default RMW, Gz Harmonic pairing. Same source. |
| ROS 2 Iron and Humble release notes | <https://docs.ros.org/en/jazzy/Releases/Release-Iron-Irwini.html>, <https://docs.ros.org/en/jazzy/Releases/Release-Humble-Hawksbill.html> | Discovery variables, launch changes, Humble baseline. |
| ROS 2 RMW pages | <https://docs.ros.org/en/jazzy/Installation/RMW-Implementations.html>, <https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Different-Middleware-Vendors.html> | Default RMW and selection rule. |
| REP 2000 | <https://github.com/ros-infrastructure/rep/blob/master/rep-2000.rst> (`11ca24a41f`) | LTS rule, tiers, Jazzy window. |
| `ros2_control` and `ros2_controllers` migration guides "Humble to Jazzy" | <https://github.com/ros-controls/ros2_control/blob/jazzy/doc/migration.rst> (`6f85954fc0`), <https://github.com/ros-controls/ros2_controllers/blob/jazzy/doc/migration.rst> (`59aaadd757`) | Changes that matter for the `ros2srrc` build. |
| MoveIt 2 migration notes | <https://github.com/moveit/moveit2/blob/jazzy/MIGRATION.md> (`daf89d3031`) | `.hpp` headers, `planning_plugins`, adapter lists. |
| `gz_ros2_control` documentation and `ros_gz` README | <https://github.com/ros-controls/gz_ros2_control/blob/jazzy/doc/index.rst> (`5bd7d79825`), <https://github.com/gazebosim/ros_gz/blob/jazzy/README.md> (`018ed089f9`) | Command interfaces in Gz; ROS and Gazebo pairs. |
| Newer College Dataset (2020 set, Ouster OS1-64) | <https://ori-drs.github.io/newer-college-dataset/>, files <https://huggingface.co/datasets/ori-drs/newer_college_dataset> | Hand-held LiDAR and IMU with ground truth, CC BY-NC-SA 4.0. Sequence `06_dynamic_spinning` (7.7 GB) in `$IMV_DATA/plain_slam_ws/data/newer_college/`. |
| Cosmos 3 model collection | <https://huggingface.co/collections/nvidia/cosmos3> | 18 public `nvidia/Cosmos3-*` model repositories, OpenMDW-1.1 for 16 of them. Sizes and gate state in the digest [`cosmos-framework.md`](_digests/cosmos-framework.md). |
| Model card `nvidia/cosmos3-nano-libero10-sft-exports` | <https://huggingface.co/nvidia/cosmos3-nano-libero10-sft-exports> | Cosmos3-Nano LIBERO-10 policy, NVIDIA Open Model License. Card: 95.1 ± 0.1 % over 3 seeds. Ours: 476 / 500 with seed 7 (Slurm 26018867). |
| Dataset `nvidia/LIBERO_LeRobot_v3` | <https://huggingface.co/datasets/nvidia/LIBERO_LeRobot_v3> | LIBERO in LeRobot 3.0 format at 20 frames for each second, OpenMDW-1.1. The folder `libero_10` (0.63 GB) is in `$IMV_DATA/cosmos/data`. |

## Not in Git

| Item | Reason |
|---|---|
| `third_party/_web/` | Local copies of web pages and book chapters. Their authors hold the copyright of the text. |
| `third_party/_digests/` | Our digests of the sources. They are private working notes. |
| Python environments (`.venv`, `.pixi`) | Build them with the commands in `NAVIGATION.md`. |
| Training runs, datasets, model weights | They stay on the cluster, in `$IMV_DATA` and below the home directory. |
