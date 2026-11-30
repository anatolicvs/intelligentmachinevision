# Navigation: From Book to Simulation to Robot

## Overview

This folder holds 54 git submodules, counted on 2026-11-30. It also holds the digests of the web sources, courses and books.
The goal is one loop: read a chapter, run the code, train a policy, run it on a real arm.
Status: no policy has run on a real arm yet. All closed-loop results below come from simulation.
The three course directories in the repository root are the base. This folder adds current tools on top.
The public copy leaves out their course base files, because those files have no license.

Start with these three documents. This file is the map of all the rest.

| Document | Read it for |
|---|---|
| [TEACHING.md](TEACHING.md) | The learning path: 40 PoRA notebooks, the lessons, the ROS 2 lab, with a progress tool. |
| [SIM2REAL.md](SIM2REAL.md) | The SO-101 pipeline from training to the real arm, stage by stage, with code references. |
| [../fundamentals/closed_loop/README.md](../fundamentals/closed_loop/README.md) | Closed-loop control (PoRA chapter 3) as tested code, on the SO-101 model too. |
| [../fundamentals/landmark_slam/README.md](../fundamentals/landmark_slam/README.md) | FastSLAM 1.0 against EKF-SLAM (Freiburg SS23 sheet 09) as tested code, with a ground-truth simulator and measured consistency. |
| [../fundamentals/mcl/README.md](../fundamentals/mcl/README.md) | Map-based Monte Carlo localization (Freiburg SS23 sheets 04 to 06) as tested code. Tracking, global localization and the kidnapped robot, with measured success rates. |
| [../mobile_robotics/README.md](../mobile_robotics/README.md) | The Freiburg SS23 course "Introduction to Mobile Robotics" as 14 lessons: sheets 00 to 11, lectures 15 and 16. Scaffolds, tests, measured figures and the progress tool `check.py`. |
| [../fundamentals/ergodic_control/README.md](../fundamentals/ergodic_control/README.md) | Ergodic control (Sun et al., arXiv 2609.13295) as tested code. Fourier metric, SMC, iLQR and HEDAC against three baselines; a search task for the TurtleBot3 Lime, with measured times. |
| [../interactive_math/README.md](../interactive_math/README.md) | 41 marimo notebooks on the mathematics under the lessons. You drag a number in a formula, and a plot answers. Recall app and Anki deck. |

| Course directory | Old name | Topic |
|---|---|---|
| `robot_control_mdps` | `hw2_robot_control_mdps` | Robot control and MDPs. |
| `imitation_learning` | `hw3_imitation_learning` | Behavior cloning, DAgger, teleoperation. |
| `reinforcement_learning` | `hw4_reinforcement_learning` | DQN, PPO, SAC. |

| Term | Meaning in this document |
|---|---|
| repository root | The top directory of this repository. Run each command block from there. |
| `$IMV_DATA` | The folder for large data: datasets, checkpoints, Python environments. [`tools/env.sh`](../tools/env.sh) sets it. Default `~/imv_data`. |
| digest | A private note that explains one repository or the web sources. `third_party/_digests/` is a local folder, not in git. |
| PoRA | The book "Principles of Robot Autonomy", <https://porabook.com/>. |
| policy | A trained network that maps observations to actions. |
| live viewer | The MuJoCo browser simulator at <https://live.mujoco.org/>. |
| login node | A cluster node with internet. Install and download there. |
| compute node | A node that Slurm gives to a job. Assume no internet. |

```mermaid
flowchart LR
    A[Read: PoRA chapter] --> B[Exercise: pora-exercises, gtbook, course directories]
    B --> C[Look: live viewer, menagerie model]
    C --> D[Train: Slurm job, mujoco_playground or reinforcement_learning]
    D --> E[Inspect: TensorBoard, Rerun]
    E --> F[Cross-check: play the checkpoint in CPU MuJoCo]
    F --> G[Real arm: SO-101 deploy, LeRobot data]
    G -->|failures become new data and new randomization| D
```

## Core Architecture

The table sorts the repositories into 12 groups. Most rows link the digest. Read the digest before you open the repository.

| Group | Repository | What it gives | Runs on the cluster |
|---|---|---|---|
| Teaching | [pora-exercises](_digests/pora-exercises.md) | 40 notebooks for PoRA, 15 chapters. Work copy and progress tool: [TEACHING.md](TEACHING.md). | Yes. pixi environment `pora`. All 14 examples pass (2026-11-13, `pora_work/STATUS.md`). |
| Teaching | [robotics](_digests/robotics.md) | The Dellaert and Hutchinson book: 53 book notebooks (61 tracked, 43 with code), gtsam. | Yes, CPU. uv environment with Python 3.13 outside the repository, then `tools/submit.sh slurms/gtbook_notebooks.sh`. All 43 code notebooks pass (Slurm 26013600 and 26013688, 2026-11-28). `S53`, `S54` and `S76` need internet. |
| Teaching | [survey-physics-embedded-robot-learning](_digests/survey-physics-embedded-robot-learning.md) | 375 references on physics in robot learning. | Reading only. |
| Teaching | [awesome-robotics-projects](_digests/awesome-robotics-projects.md) | A link list of open robot projects. | Reading only. |
| RL in simulation | [mujoco_playground](_digests/mujoco_playground.md) | GPU MuJoCo Warp, PPO, SO-101, Trossen, G1. Real SO-101 deploy code. | Yes. Installed. PPO ran on H100 and H200 nodes: Slurm 25764774, 25764966, 25764967. |
| RL in simulation | [mjlab-agility](_digests/mjlab-agility.md) | Digit V3 velocity locomotion, ONNX export. | Yes. Installed. Smoke run: Slurm 25766449. Full run: Slurm 25768273, 12,000 iterations, `model_11999.pt`. |
| RL in simulation | [exploy](_digests/exploy.md) | Export of a trained policy with its observation and action code to one ONNX file. C++ ONNX Runtime controller. | Yes, CPU, no container. `tools/submit.sh slurms/exploy_export.sh` (Slurm 26014560): trained Digit V3 policy exported and verified. Isaac Lab export: not tried (wheels need glibc 2.35). |
| RL in simulation | [RP1](_digests/rp1.md) (RoboParty) | Open humanoid stack: MJCF and URDF models and 9 shipped ONNX policies. The training code uses Isaac Lab 3.0.0 with the Newton MJWarp solver. | Yes, no container. `tools/submit.sh slurms/rp1_audit.sh` (Slurm 26017571): 8 model files pass, 6 shipped policies walk in plain MuJoCo, 0 falls in 240 episodes. `tools/submit.sh slurms/rp1_train.sh` (Slurm 26017044): upstream task `RP1-Flat`, 600 iterations, training path verified. Full run of 9,001 iterations (Slurm 26017925): its policy tracks like the shipped one, not distinguishable on 20 paired commands. PhysX path: not tried (wheels need glibc 2.35). |
| RL in simulation | [xsoma](_digests/xsoma.md) | G1 rough-terrain locomotion in JAX, 15-minute runs. | Not tried. Not installed. |
| RL in simulation | [xmimic](_digests/xmimic.md) | G1 whole-body motion tracking in JAX, world model. | Not tried. It needs a data download. |
| RL in simulation | [isaaclab-microduck](_digests/isaaclab-microduck.md) | Microduck biped on Isaac Lab with Newton. | Not tried. It needs full Isaac Sim and conda. |
| RL in simulation | [ml-halo](_digests/ml-halo.md) | Apple HALO: perceptive humanoid motion for G1. | Not tried. No weights, and the install needs `sudo`. |
| Imitation and VLA | [physical-ai-studio](_digests/physical-ai-studio.md) | Record, train, export, deploy ACT, Pi0.5, SmolVLA. Drivers for SO-101, WidowX AI, reBot B601. | Library: yes. ACT on `lerobot/pusht`, 70,000 steps, one seed (Slurm 25766181): 1 of 50 benchmark episodes succeeds (2.0 %). Studio app: not tried (workstation). |
| Imitation and VLA | [urdf2vla](_digests/urdf2vla.md) | End-to-end URDF → Isaac Lab Arena 3.0 → HDF5 v2 → LeRobot v2.1 → GR00T N1.7 fine-tuning & ZMQ eval (`vla/`). | Upstream host tests: 81 passed, 9 skipped (2026-11-30). Our tutorials `vla/tutorials/01..06` ran on the CPU with a NumPy tabletop simulator. Isaac Lab Arena and GR00T N1.7: not run. No container exists. |
| Imitation and VLA | [RoboLab](_digests/RoboLab.md) | 120 evaluation tasks on Isaac Lab, 4-axis OOD perturbations, and `ISJ`/`SPARC` biomechanical trajectory smoothness. | Its trajectory metrics (`ISJ`, `SPARC`) run on our NumPy toy task in [`benchmarks/unified_policy_benchmark.py`](../benchmarks/unified_policy_benchmark.py): one seed, 48 episodes for each regime. The 120 Isaac Lab tasks: not run, because no Isaac Sim image exists. |
| Imitation and VLA | [RoboDojo](_digests/RoboDojo.md) | Manipulation benchmark with `XPolicyLab` WebSocket policy-server protocol & staged scoring. | Policy server with our PPO policy: 5 of 5 episodes in CPU MuJoCo, a smoke test ([`integrations/robodojo/`](../integrations/robodojo/)). On a toy task in [`benchmarks/`](../benchmarks/), the unified adapter measured WebSocket round trips of 0.8 to 4.7 ms. Simulator: not installable (glibc 2.35). |
| Imitation and VLA | [Nemotron-Sigma & VLA](_digests/nemotron-sigma-vla.md) (`nemotron-vla`) | Continuous block diffusion trajectory distillation (`NFE=2..16` + `-spec`) transferred to `SigmaDistilledVLA`. | Toy only. On the NumPy task of [`benchmarks/unified_policy_benchmark.py`](../benchmarks/unified_policy_benchmark.py), our re-implementation `SigmaDistilledVLA` (NFE 2) solves 25.0 % of the clean episodes. One seed, 48 episodes. The upstream code did not run. |
| Imitation and VLA | [GR00T 2](_digests/gr00t-2.md) (paper only) | NVIDIA world-action model: one 2B video DiT predicts future video and the action chunk. It learns from 402,730 h of human video. | Weights not public (2026-11-28). Three paper algorithms (Bradley-Terry Elo, GRPO advantages with memory, visual-steering marks) run as tested code in [`vla/vla_lab/gr00t2_methods.py`](../vla/vla_lab/gr00t2_methods.py). 12 tests pass (2026-11-30). `vla/` has scripts for GR00T N1.7 fine-tuning, but they never ran. |
| Imitation and VLA | [CompVLA](_digests/compvla.md) (`CompVLA`) | A pi0-based VLA that also predicts a stiffness and a virtual displacement for each action. An impedance controller executes them. Official model, training and label code (Apache-2.0); 442 demonstrations with wrist force (CC BY 4.0). | Weights and controller not public (2026-11-30). The label rule and the control law run as tested code in [`vla/vla_lab/compvla_methods.py`](../vla/vla_lab/compvla_methods.py): 32 tests pass. The label rule equals the official code on 400 released demonstrations (CPU, 3 min). Training of the official model: [`integrations/compvla/`](../integrations/compvla/README.md). Path checks pass on H200 GPUs (Slurm 26041025, 26041757, 26041850): 3.36 s for each step at batch 32. The full run of 4 tasks with 100,000 steps each is in progress since 2026-11-30 (Slurm 26041806). |
| Imitation and VLA | [RT-1, RT-2, RT-X](_digests/rt-x.md) (`robotics_transformer`, `open_x_embodiment`) | Robot actions as 256-bin text tokens; Open X-Embodiment: 1M+ episodes, 22 robots. RT-2 weights are not public. | Yes: RT action tokens on a real OXE dataset in [`vla/tools/oxe_action_tokens.py`](../vla/tools/oxe_action_tokens.py) (8 tests pass, 2026-11-30). RT-1 runs on CPU: see [RT-1](_digests/robotics_transformer.md). |
| Imitation and VLA | [RT-1](_digests/robotics_transformer.md) (`robotics_transformer`) | Official RT-1 in TensorFlow 2.11: FiLM-EfficientNet-B3, TokenLearner, 8-layer Transformer, 11 action tokens for each step. 3 checkpoints. | Yes, on CPU: [`integrations/robotics_transformer/`](../integrations/robotics_transformer/README.md) (Slurm 26034618). 33 upstream tests pass, and the 3 SavedModels run. Our NumPy detokenize gives every SavedModel action bit for bit. The open-source code gives the SavedModel tokens for embeddings of norm 0 or 1. The `rt1multirobot` training checkpoint ends early upstream. GPU: not set up. |
| Imitation and VLA | [State of VLA Research at ICLR 2026](_digests/iclr26_vla.md) (blog post, `openpi`) | Map of the ICLR 2026 VLA papers in 9 trends, with a guide to benchmark numbers. Table of 58 sources: 48 with public code, each with its license. | Yes: 4 lessons in [`vla/`](../vla/README.md) (error bars, action-chunk tokenizers, discrete diffusion, openpi). 71 tests pass, 2 skip (Slurm 26014806). `pi05_droid` runs at 82.7 ms per call on an A100 (Slurm 26014788). On 320 real DROID frames, its open-loop joint velocity error is 0.119 (Slurm 26016177). "Repeat the last action" has 0.131. |
| Imitation and VLA | [LIBERO](../vla/libero_eval/README.md) (submodule of `openpi`) | Simulated manipulation benchmark: 4 task suites of 10 tasks, 50 fixed start states for each task. MIT. | Yes: lesson E in [`vla/libero_eval/`](../vla/libero_eval/README.md). The public checkpoint `pi05_libero` solves 1,933 of 2,000 trials on A100 nodes: 96.65 % (95.8 % to 97.4 %). The published 96.85 % is not distinguishable. |
| Imitation and VLA | [cosmos-framework](_digests/cosmos-framework.md) (`cosmos-framework`, Cosmos 3) | NVIDIA world-action models: one network for text, video and robot actions. Modes: forward dynamics, inverse dynamics, policy. Trainer, checkpoints, three policy servers. 18 public model repositories. | Yes, without Docker and without a token: lesson in [`integrations/cosmos3/`](../integrations/cosmos3/README.md). 3,174 of 3,226 CPU tests pass; 2 fail, 1 has an error, 49 skip (Slurm 26018199). Edge and Nano run 4 modes on one A100 (Slurm 26018294, 26019137). The public LIBERO-10 policy: 476 / 500 (Slurm 26018867). Against 464 / 500 of `pi05_libero` seed 7: +2.4 points (-0.6 to +5.4), not distinguishable. Against both `pi05_libero` seeds (923 / 1,000): +2.9 points (+0.2 to +5.3), distinguishable. Without task 8: -1.3 points (-4.0 to +0.9), not distinguishable. One chunk of 16 actions takes 1.59 s on an A100. SFT not run: the recipe needs 16 GPUs. |
| Imitation and VLA | [ICML 2018 IL tutorial](../imitation_learning/tutorials/icml2018_il/README.md) (slides PDF) | BC, DAgger, inverse RL; BC error O(T^2 eps). | Yes: BC vs DAgger compounding-error experiment, slopes 1.82 and 1.04 (3 tests pass, 2026-11-30). |
| Simulation basics | [MuJoCo tutorial](../fundamentals/mujoco_basics/README.md) (`google-deepmind/mujoco` `python/tutorial.ipynb` @ `4fd02699`) | MJCF, MjModel/MjData, stepping, chaos and timestep, contacts, friction, actuators, sensors, rendering. | Yes. `slurms/mujoco_tutorial.sh`: 49/49 cells with EGL on A100 (Slurm 26012851, 25.5 s) and OSMesa on CPU (Slurm 26012852, 188 s). 39 tests. |
| RL in simulation | [Offline RL tutorial](../reinforcement_learning/offline_rl/README.md) (NeurIPS 2020 Colab and slides) | Distributional shift, FQI overestimation, CQL. | Yes: 175 runs on Slurm (`slurms/offline_rl_lab.sh`, Slurm 26009077), 8 tests. |
| RL in simulation | [PPO](_digests/ppo.md) (paper, Stable-Baselines3, course code) | Clipped surrogate, GAE, three-way comparison. | Yes: 14 conformance tests of `ex3_ppo.py` pass (2026-11-30); clip sweep with 3 seeds on Slurm in [`reinforcement_learning/experiments/`](../reinforcement_learning/experiments/README.md). |
| Agentic Robotics | [SpatialClaw](_digests/SpatialClaw.md) | NeurIPS 2026 stateful Python code-as-action spatial agent (`NVlabs/SpatialClaw`). | Scripted only. [`agents/spatialclaw_workflow/`](../agents/spatialclaw_workflow/) runs fixed Python programs on 8 toy scenes; no language model writes code. Its success rates (100 %, 25 %, 12.5 %) follow from the scripts. The upstream agent did not run. |
| Hardware & Twin | [reBot-Arm B601-DM](_digests/rebot-b601-dm.md) (`reBot-DevArm`) | Vendor URDF and MJCF of the 6-DoF Seeed Studio arm with Damiao CAN-FD motors. | Simulation only; the arm has not arrived. Our MuJoCo model, IK, torque check and safety latch in [`hardware/rebot_b601_dm/`](../hardware/rebot_b601_dm/) pass one unit test. The code has no hardware I/O. |
| Perception | [MetricTrail](_digests/metrictrail.md) (`vipe`) | NVIDIA SIL streaming 3D reconstruction: local BA + soft metric depth prior + zero-init DINOv3 patch fusion. | Toy only. [`perception/metrictrail_lab.py`](../perception/metrictrail_lab.py) re-implements the BA and depth-prior rules on synthetic data (5 seeds). The upstream `vipe` code did not run. |
| Perception | [Isaac ROS Nvblox](_digests/isaac_ros_nvblox.md) (`nvblox` v0.0.10, `isaac_ros_nvblox` v5.0) | GPU TSDF/ESDF mapping in 8x8x8 voxel blocks, five `mapping_type`s (static, occupancy, Dynablox dynamic, people), Nav2 cost map slice. | Upstream ROS stack: not built here (needs an Isaac ROS container). The `nvblox_torch` 0.0.10 wheel ran on an H200 node (Slurm 26008457). 21 upstream tests pass. Its TSDF matches our NumPy TSDF: Jaccard 1.0 of the observed voxels. Our NumPy rules: [`fundamentals/tsdf_mapping/`](../fundamentals/tsdf_mapping/README.md) (21 tests pass, 2026-11-30) and [`perception/nvblox_lab.py`](../perception/nvblox_lab.py) (weighting, mode decay/freespace, B601-DM ESDF planning). |
| Perception | [Click3R](_digests/click3r.md) (`click3r`, `click3r-website`) | NeurIPS 2026 interactive single-pass stereo 3D pointmap correction from 1 to 8 clicks + `Hard3DBench`. | Toy only. [`perception/click3r_and_bispectrum_lab.py`](../perception/click3r_and_bispectrum_lab.py) measures a re-implemented adapter on a synthetic tabletop. Its `Hard3DBench` numbers are the paper's numbers from `reference.json`, not our measurement. |
| Perception | [Bispectrum](_digests/bispectrum.md) (`bispectrum`, `bispectrum-website`) | NeurIPS 2026 selective $`G`$-bispectra (`SO2onDisk`, `CnonCn`) for lossless rotational invariance. | Toy only. The upstream `SO2onDisk` module runs on synthetic roll tests in [`perception/click3r_and_bispectrum_lab.py`](../perception/click3r_and_bispectrum_lab.py) and in `BispectrumActVLA` of [`benchmarks/`](../benchmarks/). |
| Imitation and VLA | [VABAR](_digests/VABAR.md) | 12 benchmark cells for agentic manipulation on Newton. Scripted routines and Graph-as-Policy graphs. | Installed without the RTX renderer (`vabar` 1.0.0, no `ovrtx`). The `vabar probe` run of the digest has no saved log. Routines and graphs not run. |
| Perception | [VLSplat](_digests/VLSplat.md) | Open-vocabulary 3D segmentation on Gaussian splats. | Not tried. Not installed. The digest names a 24 GB GPU and gcc-12. |
| Perception | [examples-monorepo](_digests/examples-monorepo.md) | 44 Rerun packages: depth, segmentation, SLAM, hand pose, TensorRT export. | Not tried. It needs glibc 2.35; the nodes have 2.34. |
| Perception | [splat_analyzer](_digests/splat_analyzer.md) | 3D object boxes in a Gaussian splat from a text prompt. OWLv2, no training. | Not tried. Not installed. The digest plans its own venv. |
| Data | [trossen-oss](_digests/trossen-oss.md) | Rerun pipeline: MCAP to recordings, query, train. Native pixi. | Not tried. Not installed. Its viewer would need a tunnel. |
| Data | [rerun](_digests/rerun.md) (tag `0.44.0`) | The Rerun source and documentation: data model, blueprints, dataframe queries, size rules, the `animated_urdf` example. | Yes, CPU. uv environment `$IMV_DATA/rerun_env/venv` (rerun-sdk 0.44.0). Lab [`perception/object_map/`](../perception/object_map/README.md): 51 tests pass (2026-11-30), `tools/submit.sh slurms/object_map_rerun.sh` (Slurm 26014509). The web Viewer ran in headless Chrome on a GPU node (Slurm 26016921). Not run: `animated_urdf.py` (LFS pointers), a browser on a laptop. |
| Optimal control | [TinySDP](_digests/TinySDP.md) | ADMM MPC with a semidefinite obstacle constraint. | Yes, CPU. Built and run on 2026-11-30: `ushape_demo` certified all steps. |
| Optimal control | [GLASS](_digests/GLASS.md) | CUDA linear-algebra primitives for robot solvers. | Not re-checked. The digest reports a V100 run with CUDA 12.8, but saved no log. |
| Optimal control | [MPCGPU](_digests/MPCGPU.md) | GPU nonlinear MPC for an iiwa14 arm. | Not yet. Submodules are empty. |
| Optimal control | [ergodic-control-sandbox](_digests/ergodic-control.md) (MurpheyLab, GPL-3.0; tutorial paper arXiv 2609.13295) | Six notebooks: Fourier ergodic metric, SMC, iLQR, HEDAC, kernel metric, kernel metric on SO(3). | Yes, CPU. uv environment `$IMV_DATA/ergodic/venv`, then `tools/submit.sh slurms/ergodic_control.sh` (Slurm 26015262, 2026-11-28): 6 of 6 notebooks pass. Our code holds no notebook code: [`fundamentals/ergodic_control/`](../fundamentals/ergodic_control/README.md), 45 tests, 710 runs. |
| ROS | [ros2](_digests/ros2.md) (`ros2_ros2`, `ros2_examples`) | The ROS 2 core: repository map and 23 minimal example packages. Lab with the SO-101 in `integrations/ros2/`. | Yes. pixi environment `ros` (Jazzy). The smoke test passed on 2026-11-13 and 2026-11-30. |
| ROS | [ros2srrc](_digests/ros2srrc.md) (branch `jazzy`, `387b262`) | One action `/Move` for 15 industrial arms (ABB, UR, KUKA, Staubli, AR4). It uses MoveIt 2 with the Pilz planner, `ros2_control` and Gz Harmonic. Distribution digest: [ros2_jazzy](_digests/ros2_jazzy.md). | Yes, CPU, no display, no container. Own pixi workspace in [`integrations/ros2srrc/`](../integrations/ros2srrc/README.md) (RoboStack Jazzy, 12 GB in `$IMV_DATA` with the build, 2026-11-30). `tools/submit.sh slurms/ros2srrc_build.sh` (Slurm 26016948): 35 of 35 packages built, mock hardware PASS, Gz server PASS. Slurm 26016949: all 15 robots pass in both modes. Not run: real robots, multi-arm, grasping. |
| ROS | [plain_slam_ros2](_digests/plain_slam_ros2.md) (Naoki Akai, `0c4b610`, non-commercial license) | LiDAR-inertial odometry (IEKF or loose coupling), SLAM with GICP loop edges and a pose graph, localization in a saved map. Plain C++ on Sophus, nanoflann and yaml-cpp. | Yes, CPU. colcon build in the pixi environment `ros`, workspace `$IMV_DATA/plain_slam_ws`, then `tools/submit.sh slurms/plain_slam.sh` (Slurm 26017718, 2026-11-29). Lesson with simulated ground truth: [`integrations/plain_slam/`](../integrations/plain_slam/README.md). The upstream loop parameters break the map of our scene; `error_average_th` 0.2 works. |
| ROS | [Isaac ROS 5.0](_digests/isaac_ros_5.md) (NVIDIA blog) | GPU packages on ROS Lyrical; skills and documents for AI coding agents; partner uses. | Reading only. The ROS nodes need Ubuntu 24.04. The core library runs here: the `nvblox_torch` wheel ran on an H200 node (Slurm 26008457). |
| Teaching | [Freiburg Mobile Robotics SS23](_digests/freiburg_ss23.md) (course, private copy in `_web/freiburg_ss23/`) | Bayes filters, motion and sensor models, MCL, EKF-SLAM, FastSLAM, grid SLAM, graph SLAM, ICP, planning. | Yes, CPU. Lessons: [`mobile_robotics/`](../mobile_robotics/README.md), 14 of 14 `DONE` on 2026-11-30 (Slurm 26025295, 26025317, 26025304, 26033783). Deeper: [`fundamentals/landmark_slam/`](../fundamentals/landmark_slam/README.md) (Slurm 26014067, 37 tests) and [`fundamentals/mcl/`](../fundamentals/mcl/README.md) (Slurm 26014148, 53 tests). Coverage map and the 7 experiments in the digest. |
| Teaching | [OBC](_digests/obc.md) (R. M. Murray, "Optimization-Based Control", private copy in `_web/obc/`) | Two-part controller design, gain schedules, LQR, receding horizon control with terminal costs, Kalman filter, LQG, sensor fusion. 13 python-control notebooks. | Yes, CPU. uv environment `$IMV_DATA/obc/venv`. `tools/submit.sh slurms/obc_check.sh` (Slurm 26013654): 49 tests pass, 10 of 13 notebooks pass. Cross-checks: [`fundamentals/closed_loop/obc_crosscheck.py`](../fundamentals/closed_loop/obc_crosscheck.py). |
| ROS | [ros_k8s](_digests/ros_k8s.md) | ROS 2 on Kubernetes tutorials. | No. Needs `sudo` and Docker. |
| Isaac Sim & Mobile Manipulation | [turtlebot3-lime-isaac-sim](_digests/turtlebot3-lime-isaac-sim.md) | 17 Isaac Sim 6.2 + ROS 2 Jazzy tutorials for TurtleBot3 Lime. Robot: diff-drive, 6-DoF arm, D435, 2D LiDAR, IMU. Software: Nav2, MoveIt 2, YOLO, SLAM, Behavior Trees. | No. Isaac Sim never ran here: both Singularity builds failed (Slurm 25890738, 25890778), and a Podman build failed too. Our 6 tutorials in `isaac-sim/` ran only on a NumPy twin on the CPU. |
| Assets | `mujoco_menagerie` | Robot models. The playground and the live viewer read them. | Yes. |
| Teaching | wigglystuff (`koaning/wigglystuff`, MIT, `6da45d3` = release 0.6.2) | Widgets for marimo. `TangleLatex` makes the numbers of a LaTeX formula draggable. | Yes, CPU and browser. [`interactive_math/`](../interactive_math/README.md) uses wigglystuff 0.6.2 from PyPI: 369 of 369 draggable numbers change an output (2026-11-30). |

The web sources have one digest: [web_sources.md](_digests/web_sources.md).
The GPU assembly tool gpuasm has its own digest: [gpuasm.md](_digests/gpuasm.md).

## Prerequisites

| Item | Value | Source |
|---|---|---|
| Environment tools | `pixi` and `uv` only. No conda, no `sudo`. | Rule of this repository. |
| pixi | Install pixi (<https://pixi.sh>). `tools/env.sh` warns when it is not on `PATH`. | `tools/env.sh` |
| uv | `pixi exec uv`. Our cluster has no `uv` binary on `PATH`. | Checked 2026-11-30: `command -v uv` finds none. |
| Site file | `~/.config/imv/site.sh`: modules, `IMV_DATA`, `IMV_LOGS`, Slurm partitions and GPU constraints. Template: [`tools/site.example.sh`](../tools/site.example.sh). | `tools/env.sh` |
| GPU types to use | A100, L40S, H100, H200. | See the next row. |
| GPU type to avoid | V100. The CUDA 13 PyTorch builds of the pixi environments and of the playground have no `sm_70` kernels. | `torch._C._cuda_getArchFlags()` on 2026-11-30: `2.14.0+cu130`, `2.15.0+cu132` and `2.11.0+cu130` list `sm_75` to `sm_120` only. The older CUDA 12 builds of openpi, exploy, nvblox_torch, VABAR and mjlab-agility still list `sm_70`. |
| Slurm logs | `$IMV_LOGS/%x_%j.out`. The default of `IMV_LOGS` is `logs/` in the repository root. | `tools/submit.sh` |
| GPU request | No `--gres` line: our cluster gives the full node to the job. Set `IMV_GPU_GRES` when your cluster needs one. | `tools/submit.sh`, `tools/site.example.sh` |

Each GPU script carries one marker line, for example `# imv-gpu: default`.
`tools/submit.sh` maps the class to the partition and the GPU constraint of your site file.
The class `default` asks for compute capability 8.0 or higher (A100, L40S, H100, H200). Thus a job does not start on a V100.
The course pixi environment has the same limit: `torch 2.14.0+cu130` has no `sm_70` kernel either.
Plain `sbatch` works too with your own options, for example `sbatch -p gpu --gres=gpu:1 slurms/NAME.sh`.

## Quickstart

Run each command block from the repository root.

### 1. Look at a robot in the browser

Open the arm of `imitation_learning` and `reinforcement_learning` in the live viewer:

<https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/trs_so_arm100/scene.xml>

Change the path after `model=github:` to open a different public model. The pattern is `OWNER/REPO/BRANCH/PATH.xml`.
The live viewer runs physics only. It cannot run a policy network.
To watch a trained policy, use the playground web viewer in step 4.

### 2. Train a homework agent on the cluster

```bash
tools/submit.sh --export=ALL,ALGO=ppo slurms/course_rl.sh
```

`ALGO` is `dqn`, `ppo` or `sac`. The job writes to `reinforcement_learning/logs/$ALGO/`.
The training scripts take no options. Set hyperparameters in `reinforcement_learning/exercises/ex3_ppo_config.py` first.
Status: `course_rl.sh` has not run as a job yet.

### 3. Train a GPU-simulation policy on the cluster

The playground environment lives in `third_party/mujoco_playground/.venv` (13 GB on 2026-11-30).
Run this block only if that directory is missing:

```bash
cd third_party/mujoco_playground
pixi exec uv sync --extra rl --frozen --managed-python --python 3.12
```

Submit the cart-pole task, then the SO-101 pick task with five seeds:

```bash
tools/submit.sh slurms/playground_rl.sh
tools/submit.sh --array=0-4 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
```

Each run writes `model_ITERATION.pt` and TensorBoard files to `~/rslrl_logs/ENV_NAME/seedN_JOBID/`.
So far, only seed 0 of the pick task ran (job 25764966).

### 4. Inspect the result

```bash
pixi run tensorboard --logdir "$HOME/rslrl_logs" --port 6006
```

Convert the training curves of one run to a Rerun recording. Then open it in the Rerun web viewer:

```bash
RUN=$(ls -d "$HOME"/rslrl_logs/SO101PickCube/seed0_* | tail -1)
third_party/mujoco_playground/.venv/bin/python tools/tb_to_rrd.py "$RUN"
third_party/mujoco_playground/.venv/bin/rerun "$RUN/training.rrd" --web-viewer
```

The `rerun` command line collects anonymous usage data. `rerun analytics disable` stops it.

Play a checkpoint in the playground web viewer. Set `RUN` to one run directory first:

```bash
RUN=$(ls -d "$HOME"/rslrl_logs/CartpoleBalance/seed0_* | tail -1)
cd third_party/mujoco_playground
.venv/bin/python -m mujoco_playground.rl.rsl_rl.play --env=CartpoleBalance --resume_path="$RUN" --port=8080
```

Run the play command on a node with a supported GPU. Forward port 8080 or 6006 with `ssh -L` to your laptop.

### 4b. Check the policy in CPU MuJoCo

Training uses MuJoCo Warp on the GPU. This check runs the same policy in plain C MuJoCo on the CPU.
Both use the same physics model. Thus it is a cross-check of two MuJoCo builds, not of two physics engines.
[SIM2REAL.md](SIM2REAL.md), section 10, explains the method and the results of both policies:

```bash
third_party/mujoco_playground/.venv/bin/python tools/sim2sim_eval.py --env SO101PickCube \
    --run "$HOME/rslrl_logs/SO101PickCube/seed0_25764966" --episodes 20
```

The script writes `sim2sim_cpp.json` with the success rate into the run directory. It needs no GPU.

### 4c. Train an imitation policy

```bash
tools/submit.sh --job-name=act_pusht slurms/physicalai_fit.sh
```

The job trains ACT on `lerobot/pusht` with `physical-ai-studio`, then runs the 50-episode benchmark and an ONNX export.
Job 25766181 ran it: 1 of 50 benchmark episodes succeeded (2.0 %).
The run directory is `~/physicalai_runs/JOBNAME_JOBID/`.

### 5. Train the SO-101 arm and watch it in a browser

```mermaid
flowchart LR
    T[playground_rl.sh: SO101PickCube or SO101PickCubeVision] --> C[model_N.pt]
    C --> P[playground_view.sh MODE=play: live web viewer, port 8080]
    C --> R[playground_view.sh MODE=record: plain MuJoCo, MCAP]
    R --> V[view_log --save: Rerun .rrd]
    V --> W[rerun FILE.rrd --web-viewer]
    L[Leader arm: teleop.py --sim] --> R2[MCAP episodes] --> V
```

Train the state policy and the wrist-camera policy:

```bash
tools/submit.sh --time=0-06:00:00 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
tools/submit.sh --time=1-00:00:00 --export=ALL,ENV_NAME=SO101PickCubeVision slurms/playground_rl.sh
```

Serve the live web viewer for the newest state run:

```bash
tools/submit.sh --export=ALL,ENV_NAME=SO101PickCube slurms/playground_view.sh
```

The job log prints the `ssh -L` command and the address `http://localhost:8080`.

Record episodes of the wrist-camera policy as Rerun recordings. This mode has not run yet:

```bash
tools/submit.sh --export=ALL,MODE=record,NUM_EPISODES=5 slurms/playground_view.sh
```

Open one recording in a browser. Set `FILE` to a `.rrd` file that the job printed:

```bash
FILE=$(find "$HOME/rslrl_logs/SO101PickCubeVision" -name '*.rrd' | head -1)
third_party/mujoco_playground/.venv/bin/rerun "$FILE" --web-viewer
```

Browse all recordings in one page with the embedded Rerun web viewer:

```bash
third_party/mujoco_playground/.venv/bin/python tools/serve_recordings.py "$HOME/rslrl_logs" --port 9100
```

Forward port 9100 with `ssh -L 9100:localhost:9100`. Then open `http://localhost:9100`.
The first start downloads the viewer package from the npm registry to `~/.cache/rerun-web-viewer/VERSION/`.
The playground environment has rerun-sdk 0.42.0. That viewer version takes 72 MB there.

| Browser view | Shows | Needs |
|---|---|---|
| [live viewer, SO-101 model](https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/robotstudio_so101/scene.xml) | The arm model and its physics. No policy. | Nothing. |
| Playground web viewer | The trained policy, live and interactive. Job 25765345 started it; no browser opened it yet. | A job on a supported GPU and a port forward. |
| Rerun web viewer | Recorded episodes: joints, wrist camera, actions on one timeline. | A `.rrd` file. |
| Recordings page (`tools/serve_recordings.py`) | Every `.rrd` file below one directory, with a file list and a filter. | A browser with WebGL2. |

Teleoperation (`tasks/teleop/so101`) needs a real SO-101 leader arm, also with `--sim`. It waits for the hardware purchase.
Teleoperation gives demonstrations, not a policy. Train on them with `physical-ai-studio` (ACT, SmolVLA).
The package `rerun-lerobot` converts Rerun recordings to a LeRobot v3 dataset. That is the bridge from episodes to training.
The Rerun DROID semantic search example can index these episodes later. See [web_sources.md](_digests/web_sources.md).

## API/Interface

### Slurm scripts

| Script | Trains | Variables | Output |
|---|---|---|---|
| `slurms/course_rl.sh` | Your own DQN, PPO, SAC from `reinforcement_learning`. Not submitted yet. | `ALGO` | `reinforcement_learning/logs/$ALGO/` |
| `slurms/playground_rl.sh` | PPO in `mujoco_playground`. | `ENV_NAME`, `SEED`, `OVERRIDES`, `LOG_ROOT`, `EXTRA_ARGS` | `$LOG_ROOT/$ENV_NAME/seed$SEED_$JOBID/` |
| `slurms/mjlab_rl.sh` | PPO for Digit V3 locomotion in `mjlab-agility`. | `TASK`, `NUM_ENVS`, `MAX_ITERATIONS`, `SEED`, `LOG_ROOT`, `EXTRA_ARGS` | `$LOG_ROOT/logs/rsl_rl/digit_velocity_flat/TIMESTAMP/` |
| `slurms/exploy_export.sh` | Nothing (CPU check): exports the trained Digit V3 policy with exploy to one ONNX file. Then verifies it against PyTorch, the simulator and the C++ controller. | `TASK`, `CHECKPOINT`, `OUT`, `SAMPLES`, `EPISODES`, `STEPS`, `QUICK`, `CPP`, `EXPLOY_ROOT` | `$IMV_DATA/exploy/exports/digit_v3_flat/` |
| `slurms/ros2srrc_build.sh` | Nothing (CPU check): builds the `ros2srrc` colcon workspace outside the repository. Then it moves an ABB IRB-120 through `/Move` with mock hardware and in Gz Harmonic (server only). | `PACKAGE`, `CONFIG`, `CLEAN`, `RENDER`, `SWEEP`, `ROS2SRRC_WS` | `$ROS2SRRC_WS/build_report.tsv`, `$IMV_LOGS/ros2srrc/JOB/{mock,gz}/check_report.json`, `.../sweep/sweep.tsv` |
| `slurms/rp1_audit.sh` | Nothing (GPU node for the renders, physics on CPU). It runs the RP1 model audit and the shipped ONNX policies in plain MuJoCo. It writes one Rerun recording and checks MuJoCo Warp. | `QUICK`, `EPISODES`, `SECONDS_EP`, `NWORLD`, `RP1_ROOT`, `PYW` | `integrations/rp1/results/{model_audit,policy_eval,mjwarp_check}.json`, `integrations/rp1/figures/rp1_*.png`, `$IMV_DATA/rp1/recordings/rp1_24dof_walk.rrd` |
| `slurms/rp1_train.sh` | PPO for RP1 locomotion with the upstream `roboparty_train` code (Isaac Lab 3.0.0, Newton MJWarp, no container). Then ONNX export, reward report and sim-to-sim evaluation. | `TASK`, `NUM_ENVS`, `MAX_ITERATIONS`, `SEED`, `EXPORT`, `SIM2SIM`, `REPORT`, `REPORT_DIR`, `RP1_ROOT`, `LOG_ROOT`, `EXTRA_ARGS` | `$LOG_ROOT/logs/rsl_rl/rp1_24dof_flat/TIMESTAMP/` with `exported/policy.onnx`, `integrations/rp1/results/train_proof.json` |
| `slurms/physicalai_fit.sh` | ACT, SmolVLA or Pi0.5 with `physical-ai-studio`. | `CONFIG`, `POLICY`, `MAX_STEPS`, `BENCH_EPISODES`, `EXPORT_BACKEND`, `CKPT_EVERY`, `VIDEO_BACKEND` | `~/physicalai_runs/NAME_JOBID/` |
| `slurms/playground_view.sh` | Nothing. It shows or records a trained policy. Only the play mode ran (job 25765345). | `MODE`, `ENV_NAME`, `RUN`, `PORT`, `NUM_EPISODES` | Web viewer on `PORT`, or `RUN/episodes/*.rrd` |
| `slurms/isaac_build_sif.sh` | Builds Singularity containers (`isaac_sim_62.sif`, `ros2_jazzy_lime.sif`) replacing Docker. Both runs failed (Slurm 25890738, 25890778). No image exists. | `TARGET`, `SIF_DIR` | `~/containers/*.sif` |
| `slurms/isaac_lime_sim.sh` | Runs Isaac Sim 6.2 Lime tutorials (upstream `00`–`16` or `isaac-sim/tutorials/`) + optional ROS 2 Singularity stack. Never run: there is no Isaac Sim image. | `TUTORIAL`, `BACKEND`, `WITH_ROS`, `VIEW_MODE`, `EXTRA_ARGS` | `~/isaac_lime_runs/` + optional WebRTC/Rerun/noVNC |
| `slurms/isaac_lime_rl.sh` | Trains course RL (`PPO`, `SAC`, `DQN` from `reinforcement_learning/`) on Lime navigation (with EKF sensor fusion) or 6-DoF arm reaching. Never run as a job. | `TASK`, `ALGO`, `OBS_SOURCE`, `BACKEND`, `SEED` | `~/isaac_lime_runs/rl/` (checkpoints, TensorBoard, `.rrd`) |
| `slurms/isaac_lime_view.sh` | Serves interactive remote views for macOS: Isaac Sim WebRTC, Rerun web viewer, noVNC RViz2, or Foxglove. Only `MODE=rerun` ran, with the twin outputs (Slurm 25890740). | `MODE`, `PORT`, `RUN_DIR`, `TUTORIAL` | Prints `ssh -L` command and browser URL for macOS |
| `slurms/vla_build_sif.sh` | Builds Singularity containers (`urdf2vla_arena.sif`, `urdf2vla_gr00t.sif`) replacing Docker for `urdf2vla`. Never run: no image exists. | `TARGET`, `SIF_DIR` | `~/containers/*.sif` |
| `slurms/vla_pipeline.sh` | Runs `vla/tutorials/01..06` GPU-accelerated (`MODE=tutorials`) or upstream `urdf2vla` Phases 1–3a inside Singularity (`MODE=urdf2vla`). Never run as a job. | `MODE`, `PROJECT`, `NUM_DEMOS`, `EPOCHS`, `OUT_ROOT` | `~/vla_runs/` or `$PROJECT` |
| `slurms/vla_train_groot.sh` | GPU-first VLA training: `ENGINE=vla_lab` (Flow-Matching & ACT) or `ENGINE=gr00t` (GR00T N1.7 ≥44 GB VRAM + disk preflight + `release_check`). Never run. | `ENGINE`, `PROJECT`, `DATASET`, `MAX_STEPS`, `EPOCHS` | `~/vla_runs/train/` or `$PROJECT/training/` |
| `slurms/vla_iclr26_lessons.sh` | Two toy transformers of 0.57M parameters (lesson C). Lessons A and B are CPU measurements. It runs the lesson tests first. It takes the first pixi that reads `pixi.lock`. Thus it also runs on nodes with an old default pixi. | `LESSONS`, `STEPS`, `SEEDS`, `TAG`, `OPENPI_ROOT`, `PIXI`, `PIXI_FALLBACK` | `vla/figures/iclr26/lesson_{a,b,c}_*.{json,png}` |
| `slurms/vla_openpi_check.sh` | Nothing (GPU check). It sets up FFmpeg 7 for torchcodec and runs openpi's own tests. Then it runs inference with `pi05_droid` and `pi0_fast_droid`. Last, it runs `pi05_droid` on real DROID frames (open loop). | `OPENPI_ROOT`, `RUN_TESTS`, `RUN_CHECK`, `RUN_REAL`, `CONFIGS`, `FFMPEG_LIB`, `TEST_TIMEOUT` | `vla/figures/iclr26/lesson_d_openpi.json`, `vla/figures/iclr26/lesson_d_real_frames.{json,png}`, `$OPENPI_ROOT/logs/pytest_<job>_{src,scripts}.{log,xml}` |
| `slurms/vla_libero_eval.sh` | Nothing (evaluation): the openpi policy server and a LIBERO client for one task suite. `--array=0-3` runs the 4 task suites. | `SUITE`, `TRIALS`, `SEED`, `OUT_DIR`, `TASK_IDS`, `VIDEOS`, `OPENPI_ROOT`, `CONFIG`, `CHECKPOINT` | `vla/libero_eval/episodes/{episodes,run,gpu}_<suite>_<job>.*`, failure videos in `$OPENPI_ROOT/libero_eval/videos/<job>/` |
| `slurms/vla_libero_upstream_check.sh` | Nothing (check): openpi `main.py`, our client and our client again on trial 0 of each task. It also tests the simulator alone. | `SUITES`, `SEED`, `HASHSEED`, `XLA_DETERMINISTIC`, `OUT`, `OPENPI_ROOT` | `vla/figures/libero/upstream_check.json` |
| `slurms/vla_libero_train_check.sh` | pi0 with LoRA on the LIBERO data for 1,000 steps. It checks the training path of openpi; it makes no policy. | `CONFIG`, `STEPS`, `EXP`, `MAX_FRAMES`, `BASE_PARAMS`, `OUT`, `OPENPI_ROOT` | `vla/figures/libero/train_check.json`, `$OPENPI_ROOT/train/checkpoints/<config>/<experiment>/` |
| `slurms/cosmos3_tests.sh` | Nothing (CPU check): the `L0 and CPU` tests of `cosmos-framework` in 6 parallel runs, then the 115 tests of `integrations/cosmos3`. | `MARK`, `SHARDS`, `TEST_TIMEOUT`, `RUN_OURS`, `COSMOS_ROOT` | `$IMV_DATA/cosmos/logs/tests_JOB/`, `integrations/cosmos3/results/tests_JOB.{json,md}` |
| `slurms/cosmos3_infer.sh` | Nothing (GPU check): environment check, then Cosmos3-Edge or Cosmos3-Nano on one robot clip in 4 modes. Time, peak memory, action error, PSNR, two figures. | `CHECKPOINT`, `MODES`, `WARMUP`, `ITERATIONS`, `RUN_TIMEOUT`, `EXTRA_ARGS`, `COSMOS_ROOT` | `$IMV_DATA/cosmos/outputs/infer_JOB/`, `integrations/cosmos3/results/infer_JOB.json` and 2 PNG files |
| `slurms/cosmos3_libero_eval.sh` | Nothing (evaluation): the Cosmos 3 LIBERO policy server (HTTP) and the upstream LIBERO client on one GPU with 80 GB. `--array=0-4` gives 5 jobs of 2 tasks. | `SUITE`, `TRIALS`, `SEED`, `TASK_IDS`, `NUM_ENVS`, `OUT_DIR`, `CHECKPOINT`, `WAN_VAE_PATH`, `SERVER_ARGS`, `TASK_TIMEOUT`, `COSMOS_ROOT` | `$IMV_DATA/cosmos/libero_eval/JOB/`, `integrations/cosmos3/results/{episodes,run,probe}_libero_10_JOB.*` |
| `slurms/rl_experiment_grid.sh` | One experiment of a grid per array task (PPO or DQN from `reinforcement_learning/experiments/`). The launcher submits it: `python -m experiments.run ... --backend slurm`. | `MANIFEST`, `TASK_INDEX` | `reinforcement_learning/logs/experiments/` |
| `slurms/landmark_slam.sh` | Nothing (CPU estimation study): tests, the sheet 09 demo, then 7 experiments of FastSLAM 1.0 against EKF-SLAM. | `QUICK`, `ONLY`, `WORKERS` | `fundamentals/landmark_slam/figures/{landmark_slam_results.json, 0*.png}` |
| `slurms/mcl.sh` | Nothing (CPU estimation study): tests, then 3,400 runs of map-based Monte Carlo localization. | `QUICK`, `WORKERS` | `fundamentals/mcl/figures/{mcl_results.json, 0*.png, 10_lime_room.png}` |
| `slurms/object_map_rerun.sh` | Nothing (CPU perception study): tests, the object-map scenario on 5 seeds, the M-of-N study. Then the evaluation from the `.rrd` files. | `SEEDS`, `FRAMES`, `SWEEP`, `VENV`, `OUT_ROOT` | `$OUT_ROOT/<job id>/*.rrd`, `perception/object_map/figures/{object_map_eval.json, 0*.png}` |
| `slurms/ergodic_control.sh` | Nothing (CPU control study): tests, the demo, then 710 runs of ergodic control against three baselines. Then the six sandbox notebooks. | `QUICK`, `WORKERS`, `NOTEBOOKS`, `VENV`, `RUNS` | `fundamentals/ergodic_control/figures/{ergodic_results.json, ergodic_results.paths.npz, 0*.png}`, `$RUNS/upstream_<job id>/report.json` |
| `slurms/plain_slam.sh` | Nothing (CPU study): colcon build of `plain_slam_ros2`, then 40 tests. Then 116 runs of the LIO and SLAM nodes on a simulated LiDAR and IMU bag with ground truth. Then figures and one Rerun recording. | `QUICK`, `STEPS`, `WORKERS`, `SEEDS`, `OUT`, `KEEP_BAGS`, `PLAIN_SLAM_WS`, `VENV` | `integrations/plain_slam/figures/{plain_slam_results.json, 0*.png}`, `$PLAIN_SLAM_WS/runs/<job id>/runs/NAME/{run.json, run.npz}`, `$PLAIN_SLAM_WS/recordings/plain_slam_<job id>.rrd` |
| `slurms/obc_check.sh` | Nothing (CPU check): the closed-loop lesson tests with python-control, the OBC cross-checks, then the 13 OBC notebooks. | `VENV`, `NOTEBOOKS`, `OBC_SRC`, `NB_TIMEOUT` | `fundamentals/closed_loop/figures/obc_*.{json,png}`, `third_party/_web/obc/run_report.json` |
| `slurms/gtbook_notebooks.sh` | Nothing (CPU check): runs the gtbook notebooks headless in the stages `core`, `offline`, `online` or `custom`. | `STAGES`, `NOTEBOOKS`, `WORKERS`, `TIMEOUT`, `NO_NET`, `GTBOOK`, `VENV`, `OUT_ROOT`, `RUN_ID` | `$GTBOOK/runs/<job id>/report.tsv` and one `summary.json` for each stage |
| `slurms/vla_eval_view.sh` | Co-hosted ZMQ `evaluate_vla` (`MODE=eval`), Rerun web viewer (`MODE=rerun`), Viser `urdf2vla view` (`MODE=viser`), or Isaac Sim WebRTC (`MODE=webrtc`). Never run. | `MODE`, `PROJECT`, `MODEL`, `REPLAY`, `RUN_DIR`, `PORT` | `eval_report.yaml`, videos, or macOS `ssh -L` viewer URL |

`course_rl.sh` and `playground_rl.sh` follow one pattern: submit from the repository root, activate without a re-solve, run a preflight, then start.
The preflight runs one real GPU operation. `torch.cuda.is_available()` alone is `True` on a V100 too.
A job array gives one run for each seed. This is the Spinning Up rule: never compare algorithms on one seed.

### The book, chapter by chapter

Every chapter of PoRA has a full digest: [_digests/pora/README.md](_digests/pora/README.md).
Each digest gives the key equations, the failure modes, the link to the SO-101 code and the notebooks to run.
The index ranks the chapters for this project and lists ten errors found in the book text.

| Read first | Why |
|---|---|
| [decision-making](_digests/pora/decision-making.md), [reinforcement-learning](_digests/pora/reinforcement-learning.md), [imitation-learning](_digests/pora/imitation-learning.md) | They explain the code that already trains. |
| [modeling-robot-dynamics](_digests/pora/modeling-robot-dynamics.md), [closed-loop-control](_digests/pora/closed-loop-control.md) | They explain the simulator and the PD loop under the policy. |
| [camera-models](_digests/pora/camera-models.md), [sensor-fusion](_digests/pora/sensor-fusion.md) | They set the calibration, bias and delay checks for the real arm. |

### Learning path

Do the stages in order. Each stage names the reading, the code and the proof that you finished.

| Stage | Read (PoRA) | Second source | Code | Done when |
|---|---|---|---|---|
| 0. Math | none | [`interactive_math/`](../interactive_math/README.md): 41 notebooks | Stages 1 and 2: `robotics/01`, `02`, `14` to `17`. Stage 2b: `robotics/18`. Stage 3: `robotics/13`. Stage 4: `foundations/01`, `02`, `robotics/12`. Stage 5: `foundations/03` to `07`, `robotics/03` to `11`. Stage 6: `foundations/08`, `rl/01` to `09`. Stage 8: `rl/10`, `learning/`. | Before a stage, you answer the Teach back question of each of its notebooks without notes. |
| 1. Dynamics and control | [modeling-robot-dynamics](https://porabook.com/book/modeling-robot-dynamics/), [open-loop-control](https://porabook.com/book/open-loop-control/), [closed-loop-control](https://porabook.com/book/closed-loop-control/) | AA203 lectures 6 to 12 | `pora-exercises/ch01` to `ch03`, `robot_control_mdps` | Your iLQR swings up the cart-pole. |
| 2. MPC in depth | [closed-loop-control](https://porabook.com/book/closed-loop-control/) | `TinySDP`, `GLASS`, `MPCGPU` digests | `pora-exercises/ch03/exercises/linear_mpc.ipynb`, `TinySDP` `ushape_demo` | Your linear MPC holds its constraints. You explain the `TinySDP` certificate from its paper, not from the book. |
| 2b. Coverage and search | none | Sun et al., arXiv 2609.13295, chapters 3 and 4; [ergodic-control](_digests/ergodic-control.md) digest | `fundamentals/ergodic_control/` (`demo.py`, `slurms/ergodic_control.sh`) | You explain why iLQR reaches a lower metric than SMC. In your run, HEDAC finds the object sooner than the lawnmower. |
| 3. Planning | [motion-planning](https://porabook.com/book/motion-planning/) | gtbook `S55` | `pora-exercises/ch04` (`a_star.py`, `rrt.py`) | RRT finds a path in your own map. |
| 4. Perception | [robot-sensors](https://porabook.com/book/robot-sensors/) to [object-detection](https://porabook.com/book/object-detection/) | gtbook `S53`, `S54`, `S74`, `S76` | `pora-exercises/ch06`, `ch08`, `ch09`, `ch10` | You calibrate a camera, run ICP, train the CNN and run the detector. Hand-eye calibration is not in the book; use `cv2.calibrateHandEye`. |
| 5. Estimation and SLAM | [localization-filtering](https://porabook.com/book/localization-filtering/) to [sensor-fusion](https://porabook.com/book/sensor-fusion/) | Freiburg lectures 05 to 18, gtbook `S44`, `S64` | `pora-exercises/ch11` to `ch15` | Pose-graph SLAM removes the drift with a loop closure. Your EKF SLAM estimates the four landmarks. |
| 6. RL basics | [decision-making](https://porabook.com/book/decision-making/), [reinforcement-learning](https://porabook.com/book/reinforcement-learning/) | AA203 lectures 16 to 19, SB3 PPO page, the PPO, GAE and SAC papers. The chapter stops at A2C. | `pora-exercises/ch17`, `ch18`, `reinforcement_learning` ex1 to ex4 | Your PPO matches SB3 PPO on the SO-100 task over 5 seeds. |
| 7. RL at scale | [reinforcement-learning](https://porabook.com/book/reinforcement-learning/) | `mujoco_playground` digest. PPO is not in the book. | `slurms/playground_rl.sh` with `SO101PickCube` | The policy picks the cube in the web viewer. |
| 8. Imitation and VLA | [imitation-learning](https://porabook.com/book/imitation-learning/) | AA203 lecture 15, `physical-ai-studio` digest. ACT and action chunking are not in the book. | `imitation_learning`, `physicalai fit` with ACT | ACT trains on your own recorded episodes. |
| 9. Data layer | none | Rerun course, `trossen-oss` digest | `pixi run download` to `pixi run train` in `trossen-oss` | You query episodes by a quality metric. |
| 10. Sim-to-real | none (the book has no method) | `mujoco_playground/docs/sim2real.rst`, `sysid.rst`, deploy README | `so101/deploy/run.py --mode=sim`, then `--mode=real` | The simulation policy picks a real cube. |
| 9b. ROS 2 | [software](_digests/pora/software.md) digest | [ros2](_digests/ros2.md) digest, stages R1 to R8 | `integrations/ros2/`, `pixi run -e ros ros-smoke` | Your own node reads `/joint_states`. The commander works as an action server. |
| 10b. Supervisor | [finite-state-machines](https://porabook.com/book/finite-state-machines/) | none | A state machine (Idle, Homing, Running, Stopped) around `deploy/run.py` | The arm stops safely on each fault that you inject. |
| 11. Frontier | none | `xsoma`, `xmimic`, `mjlab-agility`, `ml-halo`, `VLSplat`, `RoboLab` digests | One repository of your choice | You reproduce one published number. |

A reader with a perception background can do stages 4 and 5 fast. Then spend the time on stages 7, 8 and 10.

### Evaluation with RoboDojo

RoboDojo separates the simulator from the policy. A policy server answers observations with action chunks over WebSocket.
Its robots are dual ARX X5 arms with 14-D actions at 25 Hz. The SO-101 has one arm and 6-D actions.

```mermaid
flowchart LR
    D1[RoboDojo LeRobot v3 data] --> T[Train ACT or SmolVLA: physical-ai-studio]
    D2[SO-101 teleoperation episodes] --> T
    R[Playground PPO checkpoint] --> A
    T --> A[Policy adapter: XPolicyLab/policy/NAME/model.py]
    A --> S[Policy server: update_obs, get_action, reset]
    S --> C1[RoboDojo simulator client: needs Isaac Sim]
    S --> C2[Our SO-101 client: MuJoCo, then the real arm]
    C1 --> M[success_rate and staged score]
    C2 --> M
```

| Our asset | Usable in RoboDojo | What is necessary |
|---|---|---|
| Playground PPO checkpoint | Protocol only | An adapter. The robot and the tasks differ. |
| ACT or SmolVLA trained on SO-101 episodes | Protocol only | An adapter. 6-D single arm against 14-D dual arm. |
| ACT or SmolVLA trained on RoboDojo data | Yes, with adapter | Train on the `lerobot_v3.0` export, 120 GB. |
| SO-101 as a RoboDojo robot | No | USD asset, cuRobo config, robot class, scene layouts. Low feasibility. |
| MCAP and Rerun episodes | No | Our own converter to LeRobot v3. |

The bridge is in `integrations/robodojo/`. It uses RoboDojo's own WebSocket server and client classes.

| File | Role |
|---|---|
| `playground_ppo_model.py` | Policy adapter with the XPolicyLab contract: `update_obs`, `get_action`, `reset`. It loads a playground PPO checkpoint. |
| `serve_policy.py` | Starts XPolicyLab's `PolicyServer` with that adapter. |
| `so101_client.py` | Simulator client: the SO-101 task in plain CPU MuJoCo. It writes `_result.json` with `success_rate`, `score` and latency. |

Run both processes on one node, from the repository root. No GPU is necessary:

```bash
PY=third_party/mujoco_playground/.venv/bin/python
RUN=$HOME/rslrl_logs/SO101PickCube/seed0_25764966
$PY integrations/robodojo/serve_policy.py --run "$RUN" --port 19000 &
$PY integrations/robodojo/so101_client.py --url ws://127.0.0.1:19000 --episodes 20 --out "$HOME/eval_result/so101"
kill %1
```

The observation uses the RoboDojo single-arm keys plus one extension, `additional_info.policy_obs`.
The extension carries the actor input. The state policy reads the cube position, and RoboDojo has no key for object state.
The action is the raw policy output. The task scales it and adds it to the hover pose. RoboDojo's `joint` mode sends targets in rad.

What RoboDojo gives the pipeline now, without its simulator:

1. One policy interface for RL and imitation policies. The same server can drive the simulation and, later, the real arm.
2. One metric rule: `success_rate` and a staged `score` for each task.
3. A large bimanual dataset to pretrain ACT or SmolVLA before the SO-101 episodes exist.

The digest has the exact contract, an adapter sketch and both plans. None of its commands has run here.

### Sim-to-real method

```mermaid
flowchart TD
    S1[System identification: measure servo gains, friction, delay] --> S2[Model: update the MJCF]
    S2 --> S3[Train with domain randomization]
    S3 --> S4[Cross-check: play in CPU MuJoCo, not in MuJoCo Warp]
    S4 --> S5[Real arm at low speed, logged with Rerun]
    S5 --> S6{Task succeeds?}
    S6 -->|no| S7[Compare real and simulated logs joint by joint]
    S7 --> S1
    S6 -->|yes| S8[Record episodes, train ACT or SmolVLA, compare with the RL policy]
```

| Gap | Tool in this folder |
|---|---|
| Actuator model | System identification and teleoperation tools in `mujoco_playground`. |
| Contact and friction | Domain randomization in `SO101PickCubeVision`, `xsoma`, `mjlab-agility`. |
| Camera appearance | Vision randomization in the playground. Gaussian-splat scenes: Isaac Sim NuRec, `VLSplat`. |
| Latency | `control_delay` randomization in `pick_cube/so101/task.py`. `xsoma` has action delay too. Measure the real delay. |
| Debugging | Rerun recordings of the real run next to the simulated run. |
| Deploy code differs from training code | `exploy`: the observation and action code is inside the ONNX file. See [`integrations/exploy/`](../integrations/exploy/README.md). |

### Robot recommendation

Buy one SO-101 leader and follower pair, two USB cameras, and use your existing workstation GPU for inference.

| Criterion | SO-101 pair | Seeed reBot B601-DM | Trossen WidowX AI |
|---|---|---|---|
| Price | Not verified: no source in this folder. | Not verified: the Seeed pages answer HTTP 403 here. Search results: 1,197 to 1,299 USD ([web_sources](_digests/web_sources.md)). The [B601 digest](_digests/rebot-b601-dm.md) gives 1,499 to 1,695 USD for the assembled kit. | Not verified. |
| Same model as the course | Yes. `robot_control_mdps` and `imitation_learning` use `so101_gym`. `reinforcement_learning` uses the SO-100. | No. | No. |
| Simulation task in `mujoco_playground` | `SO101PickCube`, `SO101PickCubeVision`. | None. | `TrossenPickCube`, `TrossenPickCubeVision`. |
| Real-robot code in `mujoco_playground` | Yes: `so101/deploy/run.py --mode=real`. | No. | No. |
| Driver in `physical-ai-studio` | Yes, default dependency. Bimanual too. | Yes, plugin. | Yes, default dependency. |
| LeRobot | The default arm. | Native since v0.6.0, per the vendor. | Supported. |
| Model in the live viewer | Yes. | Not in `mujoco_menagerie`. | Yes (`trossen_wxai`). |
| Payload and precision | Low. Hobby servos with backlash. | 1.5 kg, below 0.2 mm (vendor claim). | Higher than the SO-101. |

Reasons for the SO-101:

1. Every stage of the learning path has code for it, from `robot_control_mdps` to the real deploy script.
2. It is the only arm here with simulation task, system identification and real driver in one repository.
3. The low price lets you buy the leader arm too. Teleoperation data is necessary for stages 8 and 10.
4. Its backlash and weak servos make the sim-to-real gap large. That is the subject you want to practice.

Buy the reBot B601-DM as the second arm when the SO-101 limits you. The signs are payload, repeatability or VLA tasks with fine contact.
Check the price and the repeatability on the Seeed page first. The Seeed pages answer HTTP 403 to this cluster (checked 2026-11-30).
Do not buy a legged robot now. The G1 repositories need a robot above this budget class.
RoboParty RP1 does not change this. Its product page states no price, and its RP1 deploy guide is "Coming soon" (read 2026-11-29, [digest](_digests/rp1.md)).
`isaaclab-microduck` states that its policies are a simulation milestone and do not transfer yet.

| Purchase list | Note |
|---|---|
| SO-101 follower and leader | Buy the assembled kit, or print the parts. Feetech STS3215 servos. |
| 2 USB cameras | One on the wrist, one above the table. |
| Camera with depth (later) | An Intel RealSense opens Isaac ROS Nvblox and FoundationPose. Mount it above the table. Check the minimum depth range of the model first. |
| Jetson (later) | Only for Isaac ROS on the robot. Not necessary for LeRobot on a workstation. |

## Verification

| Check | Command or evidence | Result (2026-11-12 unless the row names a date) |
|---|---|---|
| Repositories present | `git config --file .gitmodules --get-regexp path` on 2026-11-30 | 54 submodules in `third_party/`. `_digests/` and `_web/` are not in git: they hold private notes and private copies. |
| Digests against the linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/*.md` on 2026-11-30 | Not yet clean: exit status 1, 84 sentences over 20 words in 9 of the 50 digests. |
| Playground install | `third_party/mujoco_playground/.venv/bin/python -c "import torch, mujoco, warp"` | torch 2.11.0+cu130, mujoco 4.0.1, warp 1.18.0. |
| `SO101PickCube` training | Job 25764966 on an H200 node | 1000 iterations, one seed. Training loop 15 min 58 s, job 20 min 7 s. `Metrics/success` 0.9965 at the last iteration, a training metric. Task, reward and PPO settings are upstream: the job set only `ENV_NAME`. |
| `tools/tb_to_rrd.py` | Run on the `SO101PickCube` run | 60 tags, 60,000 points, `training.rrd` of 1.5 MB. Not opened in a viewer. |
| Recordings page | Headless Chrome 155 on a GPU node, Slurm 26016921 (2026-11-28) | The page drew an object-map recording: 7 of 7 checks of `perception/object_map/check_web_viewer.py` (way A, software WebGL2). Not opened from a laptop. |
| GPU-to-CPU MuJoCo cross-check | `tools/sim2sim_eval.py`, CPU MuJoCo | State policy: 99 of 100 episodes. Vision policy: 87 of 100. Both on 2026-11-13, one training seed each. |
| PoRA notebooks | `python tools/pora_check.py run --all` on 2026-11-13 | 14 of 14 examples pass. 26 exercises are open, as expected. |
| Lessons in `fundamentals/` | `pixi run --frozen -e pora fund-test` on 2026-11-30 | 225 passed, 6 skipped. The closed-loop lesson alone: 46 passed, 3 skipped. |
| ROS 2 | `pixi run --frozen -e ros ros-smoke`, commander logs in `$IMV_LOGS/ros/` | The commander reached the hover pose over ROS topics in 5 runs: 4 on 2026-11-13, 1 on 2026-11-30. Largest joint error 0.0004 to 0.0007 rad. The run of 2026-11-30 printed `SMOKE TEST PASSED`. |
| RoboDojo protocol | Policy server and `so101_client.py` on the login node | 5 of 5 episodes, `success_rate` 1.0, 2.1 ms mean inference latency. This is a smoke test: one seed, 5 episodes. |
| `physical-ai-studio` | `slurms/physicalai_fit.sh` on an H200 node | Slurm 25766180: 300 ACT steps on `lerobot/pusht`, checkpoint, 3-episode benchmark, ONNX export (134 MB). Success 0 of 3, as expected after 300 steps. |
| `mjlab-agility` | `slurms/mjlab_rl.sh` on an H200 node | Slurm 25766449: 256 worlds, 60 PPO iterations. Training loop 31 s, job 3 min 38 s. The job wrote 3 checkpoints and an ONNX file. Mean reward -6.24, as expected after 60 iterations. Full run on 2026-11-13: Slurm 25768273, 2,048 worlds, one seed, 12,000 iterations. Training loop 2 h 42 min, job 2 h 46 min. Mean reward at the last iteration: 41.98. |
| `exploy` | `tools/submit.sh slurms/exploy_export.sh` on a CPU node, 2026-11-28 | Slurm 26014560: 60 exploy core tests passed. Trained Digit V3 policy exported (217,509 bytes). 1,000 states: largest action difference to PyTorch 7.63e-6. 5 rollouts of 500 steps: mean return 34.13 for both, largest difference of one seed 0.29 %. One call takes 0.040 ms. C++ controller: 154 tests passed. |
| `ros2srrc` | `tools/submit.sh slurms/ros2srrc_build.sh` on a CPU node, 2026-11-28 | Slurm 26016948 (5 min 11 s, no GPU, no display): 38 tests passed. 35 of 35 colcon packages built without the patched MoveIt 2 header. IRB-120, 6 requests through `/Move` and `/Robmove`: PASS with mock hardware (joint error 1.6e-15 rad). PASS in Gz Harmonic too (4.4e-6 rad). Upstream demo program: 17 of 17 steps in both modes. A Gz camera gives images without a display (llvmpipe). Slurm 26016949: 15 robots, 30 of 30 checks PASS; Gz joint error 1.1e-7 to 2.0e-3 rad. Fast DDS fails 3 of 3 runs; `integrations/ros2srrc/env.sh` sets Cyclone DDS. |
| RP1 model and shipped policies | `tools/submit.sh slurms/rp1_audit.sh` on an A100 node, 2026-11-29 | Slurm 26017571: 67 tests passed, 2 min 51 s. 8 model files: 0 invalid inertia values, 0 absent meshes, 0 self-contacts. URDF and MJCF agree in all body joint values. 6 shipped policies, 2 timings, 20 episodes each: 0 falls of 240. Headless Chrome 155 drew the Rerun recording. MuJoCo Warp: 4,096 worlds, 656,485 world steps per second. |
| RP1 upstream training | `tools/submit.sh slurms/rp1_train.sh` on an A100 node, 2026-11-28 | Slurm 26017044: `RP1-Flat`, 4,096 worlds, one seed, 600 iterations in 1,367 s, no container. Mean reward: first tenth -4.72, last tenth 3.94. The exported policy: 0 falls in 20 sim-to-sim episodes, forward speed error 0.18 m/s. This is "training path verified", not a trained policy. The install leaves three packages out, because their wheels need glibc 2.35. Full run: Slurm 26017925, one seed, 9,001 iterations in 18,913 s. Its policy: 0 falls in 20 episodes, forward speed error 0.034 m/s against 0.022 m/s for the shipped policy. Paired on the same 20 commands, the difference is not distinguishable in vx, vy and yaw rate. |
| Object map lab with Rerun | `tools/submit.sh slurms/object_map_rerun.sh` on a CPU node, 2026-11-28 | Slurm 26014509: 37 tests passed, 20 runs, 6 files passed `rerun rrd verify`, 1 min 37 s. Confirmed objects over 5 seeds: precision 0.953, recall 0.954, position error 7.6 mm. Headless Chrome 155 drew the recording in the web Viewer (Slurm 26016921). Way A and way B each pass 7 of 7 checks of `perception/object_map/check_web_viewer.py`. An `ssh -L` tunnel between two cluster nodes carried the two ways (Slurm 26016728, 26017042). 51 tests pass on 2026-11-30. Not opened in a browser with a display, and not from a laptop. |
| Ergodic control lesson | `tools/submit.sh slurms/ergodic_control.sh` on a CPU node, 2026-11-28 | Slurm 26015262: 45 tests passed, 710 runs in 46.8 s on 32 CPUs. 6 of 6 sandbox notebooks pass. Job time 3 min 32 s. Metric after 180 s over 10 seeds, single integrator: iLQR 0.0007, SMC 0.0057, lawnmower 0.308. |
| plain_slam lesson | `tools/submit.sh slurms/plain_slam.sh` on a CPU node, 2026-11-29 | Slurm 26017718: 40 tests passed, 116 runs, job time 23 min 28 s. LIO over 5 seeds: ATE 5.2 ± 0.9 cm on 132 m. Each ± is the half width of a 95 % interval. A serial run needs 32.5 ms CPU for each scan. SLAM with the upstream loop parameters: ATE 9.5 m, diverged in 5 of 5 seeds. With `error_average_th` 0.2: 3.5 ± 0.2 cm. Localization in a saved map: 3.2 cm. One-ring LiDAR: diverged in 5 of 5 seeds. Smoke test in a new workspace: Slurm 26018196, 2 min 22 s. |
| LIBERO evaluation of `pi05_libero` | `tools/submit.sh --array=0-3 slurms/vla_libero_eval.sh` on A100 nodes, 2026-11-28 | Slurm 26016086 and 26016088 to 26016090: 1,933 of 2,000 trials, 96.65 % (95.8 % to 97.4 %). Published 96.85 %: not distinguishable. The test counts the published rate as 1,937 of 2,000 trials, because the openpi README gives no trial count. Repeat with seed 8: 1,932. 37 tests pass (2026-11-30). |
| openpi training path on LIBERO data | `tools/submit.sh slurms/vla_libero_train_check.sh` on an A100 with 80 GB, 2026-11-29 | Slurm 26018133: 1,000 LoRA steps of pi0 in 50 min 31 s. Loss 0.1829 to 0.0403, 0.345 steps for each second, 33,382 MiB, checkpoint of 9.38 GB loads. Training path verified; no trained policy. |
| Cosmos 3 | `tools/submit.sh slurms/cosmos3_tests.sh`, `tools/submit.sh slurms/cosmos3_infer.sh`, `tools/submit.sh --array=0-4 --time=04:00:00 slurms/cosmos3_libero_eval.sh`, 2026-11-29 | No container, no token, glibc 2.34: 1,105 compiled files, none needs more. Slurm 26018199: 3,226 framework tests, 3,174 passed, 2 failed, 1 error, 49 skipped. Slurm 26018294 and 26019137 (A100), 3 world-model modes: Edge 1.2 to 1.7 s per sample, Nano 2.4 to 3.8 s. Slurm 26018867: LIBERO-10 policy 476 / 500, no trial with an error. `pi05_libero` seed 7: 464 / 500. Difference +2.4 points (-0.6 to +5.4), not distinguishable. Against both `pi05_libero` seeds: +2.9 points (+0.2 to +5.3), distinguishable. Without task 8: -1.3 points (-4.0 to +0.9), not distinguishable. 115 own tests pass (Slurm 26019605). The unchanged LIBERO server does not start: it needs the gated `nvidia/Cosmos-Guardrail1`. |
| `VABAR` | `vabar probe` on an A100 node, 2026-11-13 (digest) | No saved log or results file. The digest describes the run. Routines and graphs not run. |
| Web viewer | Job 25765345 with the trained SO-101 policy | The log shows `Launching viewer...`, then the job ran to its 20-minute limit. An HTTP check with `curl` has no saved output. No browser opened the page. |
| V100 limit | `torch._C._cuda_getArchFlags()` of the three CUDA 13 PyTorch builds, 2026-11-30 | `sm_75` to `sm_120`: no kernel for a V100 (`sm_70`). On a V100 node, `vla/tutorials/05` fell back to the CPU (`vla/outputs/tutorial05/05_summary.json`). |
| Slurm smoke job | `sacct -j 25764774 --format=JobID,State,Elapsed,NodeList` | COMPLETED in 2 min 13 s on an H100 node. `CartpoleBalance`, 200 iterations, mean reward 994.52. |
| `TinySDP` | `ushape_demo`, built out of tree with GCC 11.5.0, 2026-11-30 | Ran 44 s, exit status 0. Goal reached at step 13. All steps certified. |
| `GLASS` | Examples 07, 11, 16 with CUDA 12.8 on a V100 | Not re-checked. The digest reports a pass, but saved no log. |
| Interactive math | `interactive_math/check.py --drag --wasm`, one run for each notebook, 2026-11-30 | 41 of 41 notebooks pass all 8 checks. 612 tests pass. 369 of 369 draggable numbers change an output. The 41 pages load in headless Chrome 155 in 23 to 40 s. A new export of each notebook equals its page in `_site/`. Recall deck: 245 cards. The recall app passes 4 tests. |

### Open items

| Item | State |
|---|---|
| `slurms/course_rl.sh` | Syntax checked with `bash -n` (2026-11-30). Not submitted. |
| Seeed reBot pages | HTTP 403 again on 2026-11-30. The facts come from search results. |
| ACT on PushT, full run | Slurm 25766181: 70,000 steps in 1 h 13 min, one seed. The 50-episode benchmark: 1 success (2.0 %). The cause of the low rate is still open. |
| `SO101PickCubeVision` training | Done. Job 25764967 with the upstream settings: 3000 iterations, one seed. Training loop 2 h 34 min, job 2 h 38 min. `Metrics/success` 0.953 at the last iteration. |
| `MODE=record` of `playground_view.sh` | Not run. The vision run that it needs finished (job 25764967). |
| Off-screen rendering | Works on a compute node: EGL drew 49 of 49 tutorial cells on an A100 (Slurm 26012851). The vision training renders its camera on the GPU (job 25764967). |
| `MPCGPU` | Its 4 nested submodules are empty (2026-11-30). Run `git submodule update --init --recursive` before a build. |
| `RoboDojo` simulator | Not installable here: the nodes have glibc 2.34 and the Isaac Sim 5.1 wheel needs 2.35. A container is the only route. That breaks the pixi and uv rule. Thus it is an open decision. |
| `RoboDojo` policy server | Works with our PPO policy through `integrations/robodojo/` (5 of 5 episodes, a smoke test). `unified_policy_adapter.py` also serves ACT, but only the toy task of `benchmarks/` used it. |
| `VABAR` | Installed without `ovrtx` (it needs glibc 2.35). No routine or graph ran. The graphs need a VLM key and the gated SAM 3 model. |
| `RoboLab` | 9.7 GiB on disk. Needs Isaac Sim and an RTX GPU with 48 GB. |
| Isaac Sim repositories | They need conda or Docker in their own instructions. `isaac-sim/singularity/` has Singularity recipes, but both builds failed (Slurm 25890738: a script error; 25890778: no fakeroot mapping). Isaac Sim has not run here. |
| `uv.lock` in `mujoco_playground` | Unchanged (checked 2026-11-30). The install used `--frozen` and left out the `dev` group. |
