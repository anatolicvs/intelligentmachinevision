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
| [../fundamentals/iterative_mpc/README.md](../fundamentals/iterative_mpc/README.md) | Iterative MPC for path tracking (after `mcarfagno/mpc_python`) as tested code. Bicycle model, linear copies, one QP for each cycle with CVXPY and OSQP. Obstacle corridor and a MuJoCo car, with measured plan gap and cycle times. |
| [../fundamentals/mppi/README.md](../fundamentals/mppi/README.md) | MPPI path tracking (after `MizuhoAOKI/python_simple_mppi`) as tested code in NumPy and JAX. Fan of weighted rollouts, measured comparison with the iterative MPC, and one notebook for cloud and cluster. |
| [../fundamentals/gpu_mpc/README.md](../fundamentals/gpu_mpc/README.md) | The linear solve of MPC on a GPU (after `A2R-Lab/MPCGPU`) as tested NumPy code. Schur complement, block-tridiagonal PCG, stair preconditioner, warm start. Checked against a dump of the GPU program. Section 13 tells you how to build and use MPCGPU. |
| [../fundamentals/flow_matching/README.md](../fundamentals/flow_matching/README.md) | Flow matching for robot actions (S. Yun, study notes, 2026) as tested code. Line velocity, average field, training by regression, Euler sampling, guidance, action chunk and cache, with measured numbers. |
| [../integrations/serving_reliability/README.md](../integrations/serving_reliability/README.md) | Policy serving as tested code: HTTP server with health and readiness, dynamic batching and a load generator. A GPU monitor and a supervisor with fault injection. Measured latency, throughput, recovery and replica scale for the SO-101 vision policy and pi05_libero. |
| [../integrations/modelopt_inference/README.md](../integrations/modelopt_inference/README.md) | ModelOpt save and restore as tested code for two trained policies (RP1 walking MLP, SO-101 vision actor). INT8 calibration, bitwise restore proof, failure cases, ONNX Q/DQ, TensorRT engines. Measured latency, throughput, size, action error and task result. Digest: _digests/nvidia_modelopt_save_load.md. |
| [../vla/sketchvlm.md](../vla/sketchvlm.md) | SketchVLM read for VLA: a VLM writes strokes on a grid, and a converter draws them. The document shows where a sketch sits between language and action. It has one comparison table and a tested example from sketch to action chunks. |
| [../fundamentals/physics_priors/README.md](../fundamentals/physics_priors/README.md) | Physics priors in a learner (after the survey of Piccinini et al., arXiv 2609.22319) as tested code. A catalog reader, one pendulum with three doors for the prior, and a Lagrangian network. `MAP.md` places the 22 classes in this repository. |
| [../integrations/vabar/README.md](../integrations/vabar/README.md) | The VABAR benchmark as a lesson in six stages. Task class, layout sampler, goal check, scoring by object and by instance, failure source, feedback loop. The upstream routines ran on a GPU. |
| [../integrations/dimos/README.md](../integrations/dimos/README.md) | Agent tools for a robot, after DimOS. A skill is a method with a text. One tool call crosses four borders. A capability lock keeps two motions apart. Read it after [`integrations/rua/`](../integrations/rua/README.md). |
| [../integrations/turtlebot3_lime/README.md](../integrations/turtlebot3_lime/README.md) | The TurtleBot3 Lime of the 17 Isaac Sim tutorials, rebuilt in MuJoCo in nine stages. Drives, odometry, sensors, navigation with MPPI, pick and place, patrol with a behavior tree. It has a map of the 17 tutorials and an audit of the upstream claims. A guide tells you how to run the original. |
| [../integrations/asimov_1/README.md](../integrations/asimov_1/README.md) | The Asimov 1 humanoid (Menlo Research) from its MJCF to motor limits in nine stages. It audits the model against the README and the manual. It covers effective inertia and damping in swing and stance, PD delay and the critical ankle stiffness. Then holding torques, the parallel ankle, the capture point, pushes and the torque demand of a planned LIP walk. Last stage: an mjlab velocity policy trained on the upstream model. |
| [../integrations/openpi/README.md](../integrations/openpi/README.md) | The openpi model opened up. One call of `pi05_libero` in its steps: tokens, attention mask, 10 denoising steps, cache. Experiments on 32 LIBERO frames. A small PyTorch model with the same structure, tested against the upstream functions. The data path and a LoRA probe. |
| [../vla/lingbot_vla/README.md](../vla/lingbot_vla/README.md) | LingBot-VLA opened up. One call of the RoboTwin checkpoint in its steps: 264 prefix tokens, block mask, 10 steps with the cache. Experiments on 16 RoboTwin frames. 11 formula cards, each tested against the upstream functions. A small PyTorch model with the same parts, trained in 7 variants; its NumPy mirror runs in a marimo notebook. Read it after [`integrations/openpi/`](../integrations/openpi/README.md). |
| [../fundamentals/lidar_inertial_odometry/README.md](../fundamentals/lidar_inertial_odometry/README.md) | LiDAR-inertial odometry after GenZ-LIO as tested NumPy code. A PD controller sets the voxel leaf size. Point-to-plane and point-to-point residuals have one variance each. A voxel-pruned search and an iterated Kalman update complete the filter. Corridor worlds with measured errors, beside the original program on the same data. |
| [../imitation_learning/kaggle/README.md](../imitation_learning/kaggle/README.md) | Two self-contained Kaggle notebooks for imitation learning. Notebook 1: BC against DAgger on a toy lane (CPU). Notebook 2: our CompVLA fine-tune of pi0 from the Hugging Face Hub on one 16 GB GPU. A builder writes them from the lesson files. |
| [../reinforcement_learning/kaggle/README.md](../reinforcement_learning/kaggle/README.md) | Two self-contained Kaggle notebooks for the RL laboratory. Notebook 1 repeats the offline RL lesson (FQI, CQL; 175 runs). Notebook 2 repeats the PPO clip and KL grids of the SO-100 reach task. Each notebook compares its numbers with the repository. |
| [../integrations/ai4animation/README.md](../integrations/ai4animation/README.md) | Neural character animation after AI4AnimationPy, on the Unitree Go1, in five stages. Scripted trot data, then the phase from a Fourier layer. Codebook matching against a plain network. The generator on its own output, then the poses as motor targets in MuJoCo. It also says where animation and robot control differ. |
| [../integrations/video_to_data/README.md](../integrations/video_to_data/README.md) | Video to Data (NVIDIA) as a lesson: from one human video to robot data in six stages. The video is a synthetic MuJoCo video with ground truth. Each stage has a measured error. The CHORD reward compares the wrench that the contacts can make on the object. The upstream Warp kernels are the test oracle. |
| [../integrations/vipe/README.md](../integrations/vipe/README.md) | ViPE (NVIDIA Video Pose Engine) as a lesson: camera poses, focal length and metric depth from one video. A NumPy bundle adjustment uses dense flow, a metric depth prior and a free focal length. It corrects a focal length that starts 20 % wrong to within 0.39 %. A mask repairs a moving object. The real ViPE runs on a robot video in 10 settings. The shuttle test finds the failure of the default mask phrases. Task 11 runs the real ViPE on 160 MuJoCo drone videos with exact ground truth (Slurm 26188281, 4 H200): a turn fixes the focal length within 0.4 %, a forward move collapses it, and the metric scale follows the MoGe-2 depth bias (0.38 to 1.39 times). |
| [../integrations/vlsplat/README.md](../integrations/vlsplat/README.md) | VLSplat as a lesson: open-vocabulary 3D segmentation on Gaussian splats. CPU code for ProtoNCE and the codebook with a Hungarian match, the anisotropic grouping of Eq. 1, the CLIP gate of Eq. 5 and the feature update of Eq. 6; 28 tests and a check against 18 upstream functions. The real VLSplat runs on the open Hypersim scene `ai_048_010`, with Grounding DINO + SAM2 in place of the gated SAM3, for three seeds. Mean render test mIoU: 0.672 for VLSplat, 0.652 for the Unified-Lift baseline with the same iterations, 0.645 after step 1. Mean point mIoU: 0.444, 0.435 and 0.453. |
| [../reinforcement_learning/openrlhf/README.md](../reinforcement_learning/openrlhf/README.md) | OpenRLHF as a lesson: the RLHF pipeline on one node with 4 GPUs, on Qwen2.5-0.5B-Instruct. The pipeline trains a reward model, DPO, REINFORCE++, PPO and async REINFORCE++. Two reward models that no stage saw judge all policies. Best held-out win rate against the base model under judge 1: 0.652 (0.635 to 0.668), REINFORCE++. A small patch of ours removes a CPU bottleneck of the rollouts: 7.7 to 68.9 answers/s. |
| [../reinforcement_learning/epiflow/README.md](../reinforcement_learning/epiflow/README.md) | EpiFlow (arXiv 2602.08054) as a lesson: a hard safety constraint in offline RL, with a one-step flow policy. Our PyTorch code follows the equations and passes two toy problems with a known answer. The upstream code on Safe Boat Navigation: return 0.845 (paper 0.82), safety 81.2 % (paper 100 %). The learned safety critic alone keeps 98.9 % of the episodes safe. X2 gate course, scripted data: flow BC finishes 23.2 % of the held-out tracks, EpiFlow 0.0 %. Drone page: [`integrations/drone_mujoco/safe_offline/`](../integrations/drone_mujoco/safe_offline/README.md). |
| [../integrations/drone_mujoco/perception/README.md](../integrations/drone_mujoco/perception/README.md) | Drone perception from first principles, on MuJoCo renders of the X2 gate course. Camera model, calibration, frames, feature matching and the gate pose from 4 corners. A ResNet-18 gate-corner network in 135 runs: data size, pretraining, regularization, optimizer, batch size. On the course, a second gate of almost the same size splits the heatmap. Training data with near gates cuts the course error from 2.44 to 0.72 px. The ONNX file matches PyTorch within 6.1e-5 px. |
| [../integrations/anysplat/README.md](../integrations/anysplat/README.md) | AnySplat as a lesson: uncalibrated images to poses, K, depth and Gaussians in one forward pass. The release gives the four VR-NeRF PSNR values of Table 1 within the 95 % intervals. MuJoCo renders of the X2 gate course give exact K, poses and depth. With true poses and depth, per-scene gsplat passes AnySplat in less than 0.5 s. AnySplat backgrounds help the gate-corner network on an unseen room (-0.19 px), not on the plain course (+0.29 px). |
| [../integrations/mujofil/README.md](../integrations/mujofil/README.md) | mujofil on the X2 gate course: batched PBR frames of MuJoCo Warp worlds, handed to torch on the GPU. Frames per second against `mujoco.Renderer` and the MuJoCo Warp raycaster, for 1 to 2048 worlds. At 2048 worlds, the raycaster gives 116,987 frames/s on an H200; mujofil gives at most 1,689. Two shadow maps take 95 % of a `mujoco.Renderer` frame on the H200. A fix for a camera that rides on a moving body. |
| [../integrations/drone_mujoco/splat/README.md](../integrations/drone_mujoco/splat/README.md) | Gaussian splat backgrounds for the X2 gate course. With gsplat 1.5.3, the lesson trains splats of two Mip-NeRF 360 scenes. A per-pixel depth test puts the MuJoCo gates into a splat. Does a splat background help the gate-corner network on an unseen scene? What does it cost in frames per second for pixel RL? The results text is in progress. |
| [../physical_ai/kaggle/README.md](../physical_ai/kaggle/README.md) | Five Kaggle CPU notebooks for 14 lessons of `physical_ai/`. Each carries its lesson files, makes pinned `uv` environments, runs `run.py` and the tests. Then it compares each number with the committed `results.json`. |
| [../interactive_math/README.md](../interactive_math/README.md) | 45 marimo notebooks on the mathematics under the lessons. You drag a number in a formula, and a plot answers. Recall app and Anki deck. Web site: https://intelligentmachinevision.xyz |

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
| Teaching | pora-exercises | 40 notebooks for PoRA, 15 chapters. Work copy and progress tool: [TEACHING.md](TEACHING.md). | Yes. pixi environment `pora`. All 14 examples pass (2026-11-13, `pora_work/STATUS.md`). |
| Teaching | robotics | The Dellaert and Hutchinson book: 53 book notebooks (61 tracked, 43 with code), gtsam. | Yes, CPU. uv environment with Python 3.13 outside the repository, then `tools/submit.sh slurms/gtbook_notebooks.sh`. All 43 code notebooks pass (Slurm 26013600 and 26013688, 2026-11-28). `S53`, `S54` and `S76` need internet. |
| Teaching | survey-physics-embedded-robot-learning (TUM-AVS, `1c59576`, Apache-2.0) | Catalog of the survey "Embedding Physics Priors in Robot Learning": 375 references, 282 methods in 22 classes. Digest `survey-physics-embedded-robot-learning.md`. | Yes, CPU. Our reader and lesson: [`fundamentals/physics_priors/`](../fundamentals/physics_priors/README.md), `tools/submit.sh slurms/physics_priors.sh` (Slurm 26172076 and 26172245, 2026-12-08). 30 tests pass. The catalog has no solver code. |
| Teaching | awesome-robotics-projects | A link list of open robot projects. | Reading only. |
| RL in simulation | mujoco_playground | GPU MuJoCo Warp, PPO, SO-101, Trossen, G1. Real SO-101 deploy code. | Yes. Installed. PPO ran on H100 and H200 nodes: Slurm 25764774, 25764966, 25764967. |
| RL in simulation | mjlab-agility | Digit V3 velocity locomotion, ONNX export. | Yes. Installed. Smoke run: Slurm 25766449. Full run: Slurm 25768273, 12,000 iterations, `model_11999.pt`. |
| RL in simulation | exploy | Export of a trained policy with its observation and action code to one ONNX file. C++ ONNX Runtime controller. | Yes, CPU, no container. `tools/submit.sh slurms/exploy_export.sh` (Slurm 26014560): trained Digit V3 policy exported and verified. Isaac Lab export: not tried (wheels need glibc 2.35). |
| RL in simulation | RP1 (RoboParty) | Open humanoid stack: MJCF and URDF models and 9 shipped ONNX policies. The training code uses Isaac Lab 3.0.0 with the Newton MJWarp solver. | Yes, no container. `tools/submit.sh slurms/rp1_audit.sh` (Slurm 26017571): 8 model files pass, 6 shipped policies walk in plain MuJoCo, 0 falls in 240 episodes. `tools/submit.sh slurms/rp1_train.sh` (Slurm 26017044): upstream task `RP1-Flat`, 600 iterations, training path verified. Full run of 9,001 iterations (Slurm 26017925): its policy tracks like the shipped one, not distinguishable on 20 paired commands. PhysX path: not tried (wheels need glibc 2.35). |
| RL in simulation | xsoma (`411e629`, MIT) | G1 rough-terrain velocity tracking in JAX with a learned world model. The policy trains by the gradient of the exact reward through 48 imagined steps. Model example of proof by run files. | Yes. uv environment outside the repository. Slurm 26171356 and 26171455 on 4 x A100 40 GB. Target in 1.08 min (4 GPUs) and 3.61 min (1 GPU). The FastSAC and PPO baselines did not run. Lesson [`integrations/xsoma/`](../integrations/xsoma/README.md). |
| RL in simulation | xmimic | G1 whole-body motion tracking in JAX, world model. | Not tried. It needs a data download. |
| RL in simulation | isaaclab-microduck | Microduck biped on Isaac Lab with Newton. | Not tried. It needs full Isaac Sim and conda. |
| RL in simulation | ml-halo | Apple HALO: perceptive humanoid motion for G1. | Not tried. No weights, and the install needs `sudo`. Its tracking reward and its multi-critic PPO: [`interactive_math/rl/11_tracking_rewards_multi_critic.py`](../interactive_math/rl/11_tracking_rewards_multi_critic.py). |
| Imitation and VLA | physical-ai-studio | Record, train, export, deploy ACT, Pi0.5, SmolVLA. Drivers for SO-101, WidowX AI, reBot B601. | Library: yes. ACT on `lerobot/pusht`, 70,000 steps, one seed (Slurm 25766181): 1 of 50 benchmark episodes succeeds (2.0 %). Studio app: not tried (workstation). |
| Imitation and VLA | lerobot-rerun-train-viz (`rerun-io/lerobot`, branch `alexander/train_viz`, `4e3c0ef`, Apache-2.0) | LeRobot of July 2024 that logs the training to Rerun: loss, gradient norm, learning rate, an evaluation marker and 4 rendered episodes for each evaluation on one time line. Lesson: [`imitation_learning/diffusion_pusht_rerun/README.md`](../imitation_learning/diffusion_pusht_rerun/README.md). | Yes. The README command, a diffusion policy on `lerobot/pusht`, 20,000 steps, one seed (Slurm 26180778, one L40S, 61 min of training). Final evaluation on seeds 100000 to 100499: 169 of 500 episodes succeed (33.8 %, Wilson [29.8, 38.1]). The reference `lerobot/diffusion_pusht` (200,000 steps) on the same seeds: 310 of 500 (62.0 %, [57.7, 66.1]). Rerun recordings in files (train 104 MB); weights staged for the Hub, not uploaded. uv environment outside the repository. |
| Imitation and VLA | urdf2vla | End-to-end URDF → Isaac Lab Arena 3.0 → HDF5 v2 → LeRobot v2.1 → GR00T N1.7 fine-tuning & ZMQ eval (`vla/`). | Upstream host tests: 81 passed, 9 skipped (2026-11-30). Our tutorials `vla/tutorials/01..06` ran on the CPU with a NumPy tabletop simulator. Isaac Lab Arena and GR00T N1.7: not run. No container exists. |
| Imitation and VLA | RoboLab | 120 evaluation tasks on Isaac Lab, 4-axis OOD perturbations, and `ISJ`/`SPARC` biomechanical trajectory smoothness. | Its trajectory metrics (`ISJ`, `SPARC`) run on our NumPy toy task in [`benchmarks/unified_policy_benchmark.py`](../benchmarks/unified_policy_benchmark.py): one seed, 48 episodes for each regime. The 120 Isaac Lab tasks: not run, because no Isaac Sim image exists. |
| Imitation and VLA | RoboDojo | Manipulation benchmark with `XPolicyLab` WebSocket policy-server protocol & staged scoring. | Policy server with our PPO policy: 5 of 5 episodes in CPU MuJoCo, a smoke test ([`integrations/robodojo/`](../integrations/robodojo/)). On a toy task in [`benchmarks/`](../benchmarks/), the unified adapter measured WebSocket round trips of 0.8 to 4.7 ms. Simulator: not installable (glibc 2.35). |
| Imitation and VLA | Nemotron-Sigma & VLA (`nemotron-vla`) | Continuous block diffusion trajectory distillation (`NFE=2..16` + `-spec`) transferred to `SigmaDistilledVLA`. | End to end in [`vla/nemotron_vla/`](../vla/nemotron_vla/README.md) (Slurm 26179729, 26182898): the upstream MetaWorld result repeats (cell 27 10/10, cell 28 7/8, as upstream); held-out start states 129/160. On the SO-101 in MuJoCo, the upstream design picks the goal side at chance (22/40), because the left and right text vectors have cosine 0.9998; with centered text vectors 40/40, new wordings 20/40. Sigma: on the NumPy task of [`benchmarks/unified_policy_benchmark.py`](../benchmarks/unified_policy_benchmark.py), `SigmaDistilledVLA` (NFE 2) solves 25.0 % of the clean episodes (one seed, 48 episodes). |
| Imitation and VLA | Rerun web viewer 0.37.1 (`rerun_0.37.1`, `99d2315`, plain clone; MIT or Apache-2.0), vLLM 0.35.0 (`vllm_0.35.0`, `4cc0dd4`, plain clone; Apache-2.0) | SO-101 episodes of the Nemotron-VLA lesson as Rerun recordings in a browser, and a live page: a visitor types an instruction, vLLM embeds it, the VLA drives the arm in MuJoCo and the episode streams into the viewer. | Yes. Lesson [`integrations/rerun_web/`](../integrations/rerun_web/README.md). The recordings repeat the evaluation outcome in 10 of 11 episodes. vLLM text vectors agree with transformers (cosine 0.9978 or more), but batched instructions get different vectors and flipped verdicts, so the server embeds one instruction at a time (79/80 same verdict). New wordings succeed in 206/320 episodes [0.590, 0.694]. About 6 sessions fill one RTX A6000. |
| Imitation and VLA | GR00T 2 (paper only) | NVIDIA world-action model: one 2B video DiT predicts future video and the action chunk. It learns from 402,730 h of human video. | Weights not public (2026-11-28). Three paper algorithms (Bradley-Terry Elo, GRPO advantages with memory, visual-steering marks) run as tested code in [`vla/vla_lab/gr00t2_methods.py`](../vla/vla_lab/gr00t2_methods.py). 12 tests pass (2026-11-30). `vla/` has scripts for GR00T N1.7 fine-tuning, but they never ran. |
| Imitation and VLA | CompVLA (`CompVLA`) | A pi0-based VLA that also predicts a stiffness and a virtual displacement for each action. An impedance controller executes them. Official model, training and label code (Apache-2.0); 442 demonstrations with wrist force (CC BY 4.0). | Weights and controller not public (2026-11-30). The label rule and the control law run as tested code in [`vla/vla_lab/compvla_methods.py`](../vla/vla_lab/compvla_methods.py): 32 tests pass. The label rule equals the official code on 400 released demonstrations (CPU, 3 min). Training of the official model: [`integrations/compvla/`](../integrations/compvla/README.md). Path checks pass on H200 GPUs (Slurm 26041025, 26041757, 26041850): 3.36 s for each step at batch 32. The full run of 4 tasks with 100,000 steps each is in progress since 2026-11-30 (Slurm 26041806). |
| Imitation and VLA | RT-1, RT-2, RT-X (`robotics_transformer`, `open_x_embodiment`) | Robot actions as 256-bin text tokens; Open X-Embodiment: 1M+ episodes, 22 robots. RT-2 weights are not public. | Yes: RT action tokens on a real OXE dataset in [`vla/tools/oxe_action_tokens.py`](../vla/tools/oxe_action_tokens.py) (8 tests pass, 2026-11-30). RT-1 runs on CPU: see RT-1. |
| Imitation and VLA | RT-1 (`robotics_transformer`) | Official RT-1 in TensorFlow 2.11: FiLM-EfficientNet-B3, TokenLearner, 8-layer Transformer, 11 action tokens for each step. 3 checkpoints. | Yes, on CPU: [`integrations/robotics_transformer/`](../integrations/robotics_transformer/README.md) (Slurm 26034618). 33 upstream tests pass, and the 3 SavedModels run. Our NumPy detokenize gives every SavedModel action bit for bit. The open-source code gives the SavedModel tokens for embeddings of norm 0 or 1. The `rt1multirobot` training checkpoint ends early upstream. GPU: not set up. |
| Imitation and VLA | State of VLA Research at ICLR 2026 (blog post, `openpi`) | Map of the ICLR 2026 VLA papers in 9 trends, with a guide to benchmark numbers. Table of 58 sources: 48 with public code, each with its license. | Yes: 4 lessons in [`vla/`](../vla/README.md) (error bars, action-chunk tokenizers, discrete diffusion, openpi). 71 tests pass, 2 skip (Slurm 26014806). `pi05_droid` runs at 82.7 ms per call on an A100 (Slurm 26014788). On 320 real DROID frames, its open-loop joint velocity error is 0.119 (Slurm 26016177). "Repeat the last action" has 0.131. The model itself, opened up: [`integrations/openpi/`](../integrations/openpi/README.md) (Slurm 26172379). |
| Imitation and VLA | [LIBERO](../vla/libero_eval/README.md) (submodule of `openpi`) | Simulated manipulation benchmark: 4 task suites of 10 tasks, 50 fixed start states for each task. MIT. | Yes: lesson E in [`vla/libero_eval/`](../vla/libero_eval/README.md). The public checkpoint `pi05_libero` solves 1,933 of 2,000 trials on A100 nodes: 96.65 % (95.8 % to 97.4 %). The published 96.85 % is not distinguishable. |
| Imitation and VLA | lingbot-vla (Robbyant, `4eb34b7`, Apache-2.0) | LingBot-VLA: Qwen2.5-VL-3B and a 36-layer action expert in one attention. Flow matching over chunks of 50 actions; optional depth queries distilled from LingBot-Depth. Training, deploy server, RoboTwin and real-robot configs. | Yes, one GPU. The uv environment is outside the repository (torch 2.8.0, transformers 4.51.3, flash-attn 2.8.3). The RoboTwin checkpoint runs on an L40S: 0.424 s for one call, 9,721 MiB peak (Slurm 26173682). Our lesson: [`vla/lingbot_vla/`](../vla/lingbot_vla/README.md). |
| Imitation and VLA | SketchVLM (`sketchvlm`, `b82f1ae`, no license) | A harness with no training: a grid on the image, one system prompt, stroke XML to SVG. 7 image tasks. No weights, no training code, no robot interface. | Read and audited on a CPU, with no model call (2026-12-08). Our code follows the equations of the paper: [`vla/sketch_lab/`](../vla/sketch_lab/sketch.py), 22 tests, 4 with the upstream code as the oracle. Document: [`vla/sketchvlm.md`](../vla/sketchvlm.md). |
| Imitation and VLA | cosmos-framework (`cosmos-framework`, Cosmos 3) | NVIDIA world-action models: one network for text, video and robot actions. Modes: forward dynamics, inverse dynamics, policy. Trainer, checkpoints, three policy servers. 18 public model repositories. | Yes, without Docker and without a token: lesson in [`integrations/cosmos3/`](../integrations/cosmos3/README.md). 3,174 of 3,226 CPU tests pass; 2 fail, 1 has an error, 49 skip (Slurm 26018199). Edge and Nano run 4 modes on one A100 (Slurm 26018294, 26019137). The public LIBERO-10 policy: 476 / 500 (Slurm 26018867). Against 464 / 500 of `pi05_libero` seed 7: +2.4 points (-0.6 to +5.4), not distinguishable. Against both `pi05_libero` seeds (923 / 1,000): +2.9 points (+0.2 to +5.3), distinguishable. Without task 8: -1.3 points (-4.0 to +0.9), not distinguishable. One chunk of 16 actions takes 1.59 s on an A100. SFT not run: the recipe needs 16 GPUs. |
| Imitation and VLA | [ICML 2018 IL tutorial](../imitation_learning/tutorials/icml2018_il/README.md) (slides PDF) | BC, DAgger, inverse RL; BC error O(T^2 eps). | Yes: BC vs DAgger compounding-error experiment, slopes 1.82 and 1.04 (3 tests pass, 2026-11-30). |
| Simulation basics | [MuJoCo tutorial](../fundamentals/mujoco_basics/README.md) (`google-deepmind/mujoco` `python/tutorial.ipynb` @ `4fd02699`) | MJCF, MjModel/MjData, stepping, chaos and timestep, contacts, friction, actuators, sensors, rendering. | Yes. `slurms/mujoco_tutorial.sh`: 49/49 cells with EGL on A100 (Slurm 26012851, 25.5 s) and OSMesa on CPU (Slurm 26012852, 188 s). 39 tests. |
| Simulation basics | mujofil (tau-intelligence, `339a0fa` = PyPI 0.2.6, plain clone, Apache-2.0) | N MuJoCo Warp worlds rendered with the Filament PBR engine; the frames go to torch on the GPU. Prebuilt wheels only (`manylinux_2_34`), no compile step. | Yes, from a uv environment outside the repository. 8 upstream checks exit 0 on H200 NVL (Slurm 26187672) and L40S (Slurm 26187676). The regression gates did not run: they need a private asset folder of the authors. On the X2 course at 128 px, mujofil gives at most 1,689 frames/s on the H200. The MuJoCo Warp raycaster gives 116,987 at 2048 worlds. Lesson [`integrations/mujofil/`](../integrations/mujofil/README.md), with a fix for the frozen camera of the stock batch class. |
| RL in simulation | [Offline RL tutorial](../reinforcement_learning/offline_rl/README.md) (NeurIPS 2020 Colab and slides) | Distributional shift, FQI overestimation, CQL. | Yes: 175 runs on Slurm (`slurms/offline_rl_lab.sh`, Slurm 26009077), 8 tests. |
| RL in simulation | PPO (paper, Stable-Baselines3, course code) | Clipped surrogate, GAE, three-way comparison. | Yes: 14 conformance tests of `ex3_ppo.py` pass (2026-11-30); clip sweep with 3 seeds on Slurm in [`reinforcement_learning/experiments/`](../reinforcement_learning/experiments/README.md). |
| RL in simulation | GDPO (NVlabs, `4ad86b4`, plain clone; license unclear: Apache-2.0 file, README says NVIDIA Source Code License-NC) | Several rewards in GRPO: normalize each reward per group, then the weighted sum over the batch (arXiv 2601.05242). | Yes. Lesson [`reinforcement_learning/gdpo/`](../reinforcement_learning/gdpo/README.md): 77 tests, Figure 3 recounted (59 of 59 points), arm experiment with 480 CPU runs. Upstream TRL GSM8K GRPO vs GDPO on 4 x L40S (smoke Slurm 26181208, full Slurm 26183138, test again Slurm 26188241): training curves within 0.033 of the upstream figure; on the test set GRPO and GDPO do not differ (greedy correctness 0.725 and 0.723, base 0.567). |
| RL in simulation | OpenRLHF (`83b31ec`, v0.12.0, plain clone, Apache-2.0) | RLHF on Ray, vLLM and DeepSpeed: Bradley-Terry reward model, DPO, IPO and cDPO, PPO with a critic, REINFORCE++. A hybrid engine shares all GPUs; async training splits them (arXiv 2405.11143, 2501.03262). | Yes. Lesson [`reinforcement_learning/openrlhf/`](../reinforcement_learning/openrlhf/README.md): 44 tests compare our losses and advantages with the OpenRLHF functions. Qwen2.5-0.5B-Instruct on 4 x H200 NVL (Slurm 26185862, 26188126, 26189017). The reward model trained on 2 x L40S (Slurm 26185727). Held-out win rate against the base model (judge 1): REINFORCE++ 0.652, PPO 0.622, DPO 0.558. A patch of ours removes a CPU bottleneck of the rollouts: 7.7 to 68.9 answers/s. |
| RL in simulation | EpiFlow (tau-intelligence, `099bda2`, plain clone; no license) | Offline RL with a hard safety constraint: an epigraph value `V_hat(x, z)` and a one-step flow policy (arXiv 2602.08054). Base code SafeFQL (`d3bb2a7`, no license) on jaxrl5. | Yes. The upstream JAX code ran unchanged on Safe Boat Navigation: 40 runs on 4 x H200 (Slurm 26185934). Return 0.845 [0.835, 0.854] (paper 0.82), safety 81.2 % [79.6, 82.6] (paper 100 %). Our PyTorch EpiFlow: Slurm 26187624, 26188474, 26188969. X2 drone: Slurm 26188119 (shared data) and 26188110 (scripted data). Lesson [`reinforcement_learning/epiflow/`](../reinforcement_learning/epiflow/README.md): 40 fast tests and 1 slow test. |
| RL in simulation | ai4animationpy (`0feae69`, CC BY-NC 4.0) | Python framework for neural character animation: codebook matching (SIGGRAPH 2024), periodic autoencoder (DeepPhase), run-time controllers for biped and quadruped. Kinematic only: no physics. | Yes, without a window. uv environment outside the repository. Slurm 26172490 (CPU): 6 network files load, the quadruped controller runs for 8 s with the character `wolf`. The unchanged program does not start on Linux without CUDA (3 defects). Lesson [`integrations/ai4animation/`](../integrations/ai4animation/README.md). |
| RL in simulation | AutonomousDroneMujoco, MuJoCo-drones-gym, Menagerie `skydio_x2` | PPO gate racing of the Skydio X2 with collective thrust and body rates, Dryden wind, domain randomization, an offline dataset and ONNX. | Yes. Lesson [`integrations/drone_mujoco/rl/`](../integrations/drone_mujoco/rl/README.md) (Slurm 26187208, 128 CPU cores, 43 min). Held-out 256 tracks: A then B 78.0 % [76.0, 80.0], B from scratch 85.9 % [79.2, 92.7], PID 40.2 % [34.4, 46.3]. Stage A first costs -7.9 points [-11.2, -4.7]. Randomized policies fail the fixed track: its 76° approach is outside the random-track distribution. Model: [`anatolicvs/x2-gate-ppo`](https://huggingface.co/anatolicvs/x2-gate-ppo). |
| RL in simulation | Ray RLlib (`third_party/ray`, tag `ray-2.61.0`, `57eb444`, plain clone; Apache-2.0) | Distributed PPO, APPO (V-trace) and SAC on Slurm: env runners, learners, fault tolerance, Prometheus metrics, ONNX export. | Yes. Lesson [`reinforcement_learning/rllib/`](../reinforcement_learning/rllib/README.md). HalfCheetah-v5, 9 seeds: PPO 1715 [1376, 2053] after 5 M env steps; APPO 1114 [945, 1284] at 1.6 times the sampling rate. APPO sampling reaches 48,086 env steps/s with 110 env runners. SO-101 word goal: the APPO ONNX policy succeeds 98/100 on new episodes [0.93, 0.99]. RLlib `evaluate()` under-reports, because the evaluation runner does not get the training MeanStdFilter state. |
| Agentic Robotics | SpatialClaw | NeurIPS 2026 stateful Python code-as-action spatial agent (`NVlabs/SpatialClaw`). | Scripted only. [`agents/spatialclaw_workflow/`](../agents/spatialclaw_workflow/) runs fixed Python programs on 8 toy scenes; no language model writes code. Its success rates (100 %, 25 %, 12.5 %) follow from the scripts. The upstream agent did not run. |
| Agentic Robotics | real2worlds2real (Gu et al., `789c25a`, MIT) | A coding agent builds a twin and cousins from video, calibrates physics to motion, develops the policy, and stores skills. Harness, 40 skills, station, five USDZ scenes. | In part, CPU. uv environment outside the repository. Seven parts run (`integrations/real2worlds2real/upstream_check.py`, 2026-12-08). Reconstruction needs Blender 4.5, Isaac Sim 5.1 and the agent model: not run. Our lesson: [`integrations/real2worlds2real/`](../integrations/real2worlds2real/README.md), 27 tests pass. |
| Human video to robot data | video_to_data (NVIDIA, `1e862a8`, Apache-2.0) | A pipeline from one human video to a robot policy. An agent cuts the video, and containers rebuild hands and object in 3D. CHORD trains a policy with a reward on the contact wrench. FlashCHORD is the part without Isaac Sim. | Partly. FlashCHORD runs from a uv environment outside the repository. 651 of 706 tests pass on one GPU and a short FlashSAC training runs. The reconstruction containers and Isaac Lab do not run here. Lesson [`integrations/video_to_data/`](../integrations/video_to_data/README.md). |
| Agentic Robotics | rua (Hebbian Robotics, `3aca310`, MIT) | Server between an LLM agent and the SO-101: typed jobs, compiler, runtime, lease, trace. | Yes, CPU. Source build outside the repository (`integrations/rua/build_upstream.sh`); simulated arm only. The real server drives our Menagerie SO-101 plant. Our lesson: [`integrations/rua/`](../integrations/rua/README.md), 102 tests pass and 5 skip without the server (107 with it). No real arm, no LLM, no cameras. |
| Agentic Robotics | dimos (Dimensional Inc., `c9c5595`, Apache-2.0) | Agentic operating system for robots. Modules in worker processes, typed streams, `@skill` methods as MCP tools, a capability lock, a LangGraph agent, drivers, simulators. | Yes, CPU. The environment is outside the repository: `uv sync --frozen` with four extras (240 packages, 5.9 GB). LFS data not downloaded. The real MCP server serves our Menagerie SO-101. Our lesson: [`integrations/dimos/`](../integrations/dimos/README.md), 28 tests pass and 4 skip without DimOS (32 with it). No real LLM, no hardware, no Go2 or G1 simulation. With the LCM transport DimOS calls `sudo` on its own: use Zenoh or the guard of the lesson. |
| Hardware & Twin | reBot-Arm B601-DM (`reBot-DevArm`) | Vendor URDF and MJCF of the 6-DoF Seeed Studio arm with Damiao CAN-FD motors. | Simulation only; the arm has not arrived. Our MuJoCo model, IK, torque check and safety latch in [`hardware/rebot_b601_dm/`](../hardware/rebot_b601_dm/) pass one unit test. The code has no hardware I/O. |
| Hardware & Twin | asimov-1 (menloresearch, `ed233c1`, CERN-OHL-S-2.0 hardware and model, GPL-2.0 software) | Open humanoid, 1.2 m, 35 kg, 25 joints. Mechanical and electrical CAD (STEP in Git LFS), MJCF and URDF with 25 and 27 joints. No controller and no training code; the manual describes the training in prose. | Yes, the model (CAD not fetched). Lesson `integrations/asimov_1/`. mjlab 1.6.1 PPO: Slurm 26173703 (L40S, 3000 iterations, 26 min 52 s). Evaluation Slurm 26173923: 0 of 64 falls, 0.4248 m/s at a 0.5 m/s command. |
| Perception | MetricTrail (`vipe`) | NVIDIA SIL streaming 3D reconstruction: local BA + soft metric depth prior + zero-init DINOv3 patch fusion. | Toy only. [`perception/metrictrail_lab.py`](../perception/metrictrail_lab.py) re-implements the BA and depth-prior rules on synthetic data (5 seeds). MetricTrail did not run (weights not released); the ViPE pipeline runs, see the ViPE row. |
| Perception | ViPE (`vipe`, NVIDIA, `d486415`, Apache-2.0; vendored CC BY-NC, AGPL-3.0 parts) | Video Pose Engine: intrinsics, camera poses and metric depth from an ordinary video. Keyframe BA in the DROID-SLAM style, with a metric depth prior, a free focal length and masks of moving objects. Dense depth comes from an affine fit of Video Depth Anything. | Runs from a uv environment outside the repository (`$IMV_DATA/vipe/`). 10 settings on `DynamicRobot.mp4` ran on one A100 (Slurm 26173653, 26173690) with permissive weights only. Lesson [`integrations/vipe/`](../integrations/vipe/README.md). Ground-truth test: 480 runs on 160 MuJoCo drone videos, Slurm 26188281 on 4 H200 NVL, `integrations/vipe/results/drone_vipe.json`. |
| Perception | Isaac ROS Nvblox (`nvblox` v0.0.10, `isaac_ros_nvblox` v5.0) | GPU TSDF/ESDF mapping in 8x8x8 voxel blocks, five `mapping_type`s (static, occupancy, Dynablox dynamic, people), Nav2 cost map slice. | Upstream ROS stack: not built here (needs an Isaac ROS container). The `nvblox_torch` 0.0.10 wheel ran on an H200 node (Slurm 26008457). 21 upstream tests pass. Its TSDF matches our NumPy TSDF: Jaccard 1.0 of the observed voxels. Our NumPy rules: [`fundamentals/tsdf_mapping/`](../fundamentals/tsdf_mapping/README.md) (21 tests pass, 2026-11-30) and [`perception/nvblox_lab.py`](../perception/nvblox_lab.py) (weighting, mode decay/freespace, B601-DM ESDF planning). |
| Perception | Click3R (`click3r`, `click3r-website`) | NeurIPS 2026 interactive single-pass stereo 3D pointmap correction from 1 to 8 clicks + `Hard3DBench`. | Toy only. [`perception/click3r_and_bispectrum_lab.py`](../perception/click3r_and_bispectrum_lab.py) measures a re-implemented adapter on a synthetic tabletop. Its `Hard3DBench` numbers are the paper's numbers from `reference.json`, not our measurement. |
| Perception | Bispectrum (`bispectrum`, `bispectrum-website`) | NeurIPS 2026 selective $`G`$-bispectra (`SO2onDisk`, `CnonCn`) for lossless rotational invariance. | Toy only. The upstream `SO2onDisk` module runs on synthetic roll tests in [`perception/click3r_and_bispectrum_lab.py`](../perception/click3r_and_bispectrum_lab.py) and in `BispectrumActVLA` of [`benchmarks/`](../benchmarks/). |
| Imitation and VLA | VABAR (`64b594e`, Apache-2.0) | 12 benchmark cells for agentic manipulation on Newton. Scripted routines and Graph-as-Policy graphs. Lesson: [`integrations/vabar/README.md`](../integrations/vabar/README.md). | Yes, routines only. Installed without the RTX renderer. Slurm 26172071 and 26172240: `tool_hanging/L1` 22 and 20 of 30. Slurm 26172190: `syringe_packing/L1` 3 of 30. Seed check: 120 of 120 stored poses equal. No graph ran. |
| Perception | VLSplat (`e70b805`, no root license; the README asks for the non-commercial 3DGS terms) | Open-vocabulary 3D segmentation on Gaussian splats: codebook lifting, a scene graph of objects with boxes, CLIP-gated refinement of the object features. | Runs from two uv environments outside the repository (`$IMV_DATA/vlsplat/`). Steps 0 to 3, both evaluations and both Unified-Lift baselines ran on the open Hypersim scene `ai_048_010` with three seeds, on H200 NVL nodes (Slurm 26180107, 26180300, 26180301, 26184359). SAM3 (gated) is replaced by Grounding DINO + SAM2; the VLM step (paid API) is off with `PIPELINE_VARIANT=sam3`. Lesson [`integrations/vlsplat/`](../integrations/vlsplat/README.md). |
| Perception | AnySplat (Sage-PhysicalAI, `5f5e208`, plain clone; MIT root license, 27 files CC BY-NC-SA 4.0; weights `lhjiang/anysplat` `d2e8c34`, non-commercial use only) | Feed-forward 3D Gaussian splatting (arXiv 2505.23716). From 2 to 64 images without poses or K, one pass gives poses, K, depth and Gaussians. | Yes, from a uv environment outside the repository. The model needs bfloat16, so compute capability 8.0 or higher; the V100 fails. Slurm 26187647 (VR-NeRF rows, background banks) and 26188120 (MuJoCo sweep, fit, proof) on 4 x H200 NVL. All four VR-NeRF PSNR values of Table 1 lie in the 95 % intervals. One forward pass on an H200: 0.2 s at 8 views, 2.8 s at 64. Lesson [`integrations/anysplat/`](../integrations/anysplat/README.md), 39 tests. |
| Perception | gsplat (`nerfstudio-project/gsplat`, PyPI 1.4.0 and 1.5.3 = `937e299`, Apache-2.0) | CUDA rasterizer and training tools for 3D Gaussian splats. No Inria rasterizer: its license is non-commercial. | Yes. Version 1.4.0 is the per-scene 3DGS baseline of the AnySplat lesson (Slurm 26188120). Version 1.5.3 trains the Mip-NeRF 360 splats of [`integrations/drone_mujoco/splat/`](../integrations/drone_mujoco/splat/README.md). There, a depth test puts the MuJoCo gates into the splat. The results text of that lesson is in progress. |
| Perception | Menagerie `skydio_x2` (`526cc49`, Apache-2.0), OpenCV 5.1.0, torchvision ResNet-18 | The X2 front camera on the gate course of the drone RL lesson. Calibration, features, two-view geometry and PnP from OpenCV; an ImageNet ResNet-18 trunk from torchvision. | Yes. Lesson [`integrations/drone_mujoco/perception/`](../integrations/drone_mujoco/perception/README.md), 30 tests. Parts 1 to 5 run on CPU cores. The gate-corner network: 135 runs in 3 jobs (Slurm 26187205, 26188121, 26188284). Pretraining: 0.64 px against 0.83 px on `test_iid`. Near gates in the data cut the course error from 2.44 to 0.72 px. The ImageNet weights carry non-commercial terms. |
| Perception | examples-monorepo | 44 Rerun packages: depth, segmentation, SLAM, hand pose, TensorRT export. | Not tried. It needs glibc 2.35; the nodes have 2.34. |
| Perception | splat_analyzer | 3D object boxes in a Gaussian splat from a text prompt. OWLv2, no training. | Not tried. Not installed. The digest plans its own venv. |
| Data | trossen-oss | Rerun pipeline: MCAP to recordings, query, train. Native pixi. | Not tried. Not installed. Its viewer would need a tunnel. |
| Data | rerun (tag `0.44.0`) | The Rerun source and documentation: data model, blueprints, dataframe queries, size rules, the `animated_urdf` example. | Yes, CPU. uv environment `$IMV_DATA/rerun_env/venv` (rerun-sdk 0.44.0). Lab [`perception/object_map/`](../perception/object_map/README.md): 51 tests pass (2026-11-30), `tools/submit.sh slurms/object_map_rerun.sh` (Slurm 26014509). The web Viewer ran in headless Chrome on a GPU node (Slurm 26016921). Not run: `animated_urdf.py` (LFS pointers), a browser on a laptop. |
| Optimal control | TinySDP | ADMM MPC with a semidefinite obstacle constraint. | Yes, CPU. Built and run on 2026-11-30: `ushape_demo` certified all steps. |
| Optimal control | GLASS | CUDA linear-algebra primitives for robot solvers. | Not re-checked. The digest reports a V100 run with CUDA 12.8, but saved no log. |
| Optimal control | MPCGPU (`3a55f78`, MIT) | GPU nonlinear MPC for an iiwa14 arm: PCG on the Schur system, one CUDA block for each knot. | Built and run on an A100 (Slurm 26171347, 2026-12-08) and on a V100. Lesson [`fundamentals/gpu_mpc/`](../fundamentals/gpu_mpc/README.md). PCG with 512 knots does not start on the A100. |
| Optimal control | ergodic-control-sandbox (MurpheyLab, GPL-3.0; tutorial paper arXiv 2609.13295) | Six notebooks: Fourier ergodic metric, SMC, iLQR, HEDAC, kernel metric, kernel metric on SO(3). | Yes, CPU. uv environment `$IMV_DATA/ergodic/venv`, then `tools/submit.sh slurms/ergodic_control.sh` (Slurm 26015262, 2026-11-28): 6 of 6 notebooks pass. Our code holds no notebook code: [`fundamentals/ergodic_control/`](../fundamentals/ergodic_control/README.md), 45 tests, 710 runs. |
| Optimal control | mpc_python (mcarfagno, `540012d`, MIT) | Iterative linear MPC path tracker with CVXPY and OSQP. A toy demo, a MuJoCo demo with the MuSHR car, and 12 tutorial notebooks. | Yes, CPU. pixi environment `pora`, then `tools/submit.sh slurms/iterative_mpc.sh` (Slurm 26171369, 2026-12-08). 32 tests pass. The upstream controller is the oracle of 5 tests. Its demos with a window did not run. Our code: [`fundamentals/iterative_mpc/`](../fundamentals/iterative_mpc/README.md). |
| Optimal control | python_simple_mppi (MizuhoAOKI, `ee3e3bf`, MIT) | MPPI in plain NumPy for a pendulum, a cart-pole and a vehicle with obstacles, with animations of the sampled rollouts. | Yes, CPU. pixi environment `pora`, then `tools/submit.sh slurms/mppi_lesson.sh` (Slurm 26171607, 2026-12-08). 47 tests pass. Two upstream controllers are test oracles. Three upstream examples ran to the end; the video save of the fourth did not end. Our code: [`fundamentals/mppi/`](../fundamentals/mppi/README.md). |
| ROS | ros2 (`ros2_ros2`, `ros2_examples`) | The ROS 2 core: repository map and 23 minimal example packages. Lab with the SO-101 in `integrations/ros2/`. | Yes. pixi environment `ros` (Jazzy). The smoke test passed on 2026-11-13 and 2026-11-30. |
| ROS | ros2srrc (branch `jazzy`, `387b262`) | One action `/Move` for 15 industrial arms (ABB, UR, KUKA, Staubli, AR4). It uses MoveIt 2 with the Pilz planner, `ros2_control` and Gz Harmonic. Distribution digest: ros2_jazzy. | Yes, CPU, no display, no container. Own pixi workspace in [`integrations/ros2srrc/`](../integrations/ros2srrc/README.md) (RoboStack Jazzy, 12 GB in `$IMV_DATA` with the build, 2026-11-30). `tools/submit.sh slurms/ros2srrc_build.sh` (Slurm 26016948): 35 of 35 packages built, mock hardware PASS, Gz server PASS. Slurm 26016949: all 15 robots pass in both modes. Not run: real robots, multi-arm, grasping. |
| ROS | plain_slam_ros2 (Naoki Akai, `0c4b610`, non-commercial license) | LiDAR-inertial odometry (IEKF or loose coupling), SLAM with GICP loop edges and a pose graph, localization in a saved map. Plain C++ on Sophus, nanoflann and yaml-cpp. | Yes, CPU. colcon build in the pixi environment `ros`, workspace `$IMV_DATA/plain_slam_ws`, then `tools/submit.sh slurms/plain_slam.sh` (Slurm 26017718, 2026-11-29). Lesson with simulated ground truth: [`integrations/plain_slam/`](../integrations/plain_slam/README.md). The upstream loop parameters break the map of our scene; `error_average_th` 0.2 works. |
| State estimation | genz-lio (cocel-postech, `51527d0`, GPL-2.0-only) | LiDAR-inertial odometry for confined and open scenes: adaptive voxelization by PD control, hybrid-metric update, voxel-pruned search. C++17 core, Python bindings, ROS 1 and ROS 2 nodes. | Yes, CPU, without root. The wheel `genz-lio` 0.1.1 in an own environment (Python 3.12): 159 upstream Python tests pass, 1 skips. The C++ core builds with `-DGENZ_LIO_WITH_YAML=OFF`: 17 of 17 tests pass. No recorded sequence ran. Our code: [`fundamentals/lidar_inertial_odometry/`](../fundamentals/lidar_inertial_odometry/README.md), which holds no upstream file. |
| ROS | Isaac ROS 5.0 (NVIDIA blog) | GPU packages on ROS Lyrical; skills and documents for AI coding agents; partner uses. | Reading only. The ROS nodes need Ubuntu 24.04. The core library runs here: the `nvblox_torch` wheel ran on an H200 node (Slurm 26008457). |
| Teaching | Freiburg Mobile Robotics SS23 (course, private copy in `_web/freiburg_ss23/`) | Bayes filters, motion and sensor models, MCL, EKF-SLAM, FastSLAM, grid SLAM, graph SLAM, ICP, planning. | Yes, CPU. Lessons: [`mobile_robotics/`](../mobile_robotics/README.md), 14 of 14 `DONE` on 2026-11-30 (Slurm 26025295, 26025317, 26025304, 26033783). Deeper: [`fundamentals/landmark_slam/`](../fundamentals/landmark_slam/README.md) (Slurm 26014067, 37 tests) and [`fundamentals/mcl/`](../fundamentals/mcl/README.md) (Slurm 26014148, 53 tests). Coverage map and the 7 experiments in the digest. |
| Teaching | OBC (R. M. Murray, "Optimization-Based Control", private copy in `_web/obc/`) | Two-part controller design, gain schedules, LQR, receding horizon control with terminal costs, Kalman filter, LQG, sensor fusion. 13 python-control notebooks. | Yes, CPU. uv environment `$IMV_DATA/obc/venv`. `tools/submit.sh slurms/obc_check.sh` (Slurm 26013654): 49 tests pass, 10 of 13 notebooks pass. Cross-checks: [`fundamentals/closed_loop/obc_crosscheck.py`](../fundamentals/closed_loop/obc_crosscheck.py). |
| ROS | ros_k8s | ROS 2 on Kubernetes tutorials. | No. Needs `sudo` and Docker. |
| Isaac Sim & Mobile Manipulation | turtlebot3-lime-isaac-sim (an-robotics, `15eb2f6`, Apache-2.0) | 17 Isaac Sim 6.2 + ROS 2 Jazzy tutorials for the TurtleBot3 Lime. URDF import, drive tuning, Action Graphs, sensors, YOLO, Nav2 with MPPI, MoveIt 2, pick and place, SLAM, behavior trees. | The original: no. Isaac Sim never ran here: both Singularity builds failed (Slurm 25890738, 25890778), and a Podman build failed too. The ideas: yes, CPU. Lesson [`integrations/turtlebot3_lime/`](../integrations/turtlebot3_lime/README.md) rebuilds the robot in MuJoCo from the URDF numbers. `tools/submit.sh slurms/turtlebot3_lime.sh` (Slurm 26172384, 2026-12-08): 33 tests pass. Static checks of upstream: 32 agree, 4 differ, 3 open. ROS 2 bridge: 8 of 8 with the unchanged upstream `scan_fix.py`. Pick and place: banana 5.2 cm from the bowl center. Not run: Nav2, MoveIt 2, slam_toolbox, YOLO. The 6 tutorials in `isaac-sim/` ran only on a NumPy twin. |
| Assets | `mujoco_menagerie` | Robot models. The playground and the live viewer read them. | Yes. |
| Teaching | wigglystuff (`koaning/wigglystuff`, MIT, `6da45d3` = release 0.6.2) | Widgets for marimo. `TangleLatex` makes the numbers of a LaTeX formula draggable. | Yes, CPU and browser. [`interactive_math/`](../interactive_math/README.md) uses wigglystuff 0.6.2 from PyPI: 369 of 369 draggable numbers change an output (2026-11-30). |

The web sources have one digest: web_sources.md.
The GPU assembly tool gpuasm has its own digest: gpuasm.md.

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
The Rerun DROID semantic search example can index these episodes later. See web_sources.md.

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
| `slurms/iterative_mpc.sh` | One GPU, only for the MuJoCo camera images (`RENDER=0`: no GPU). Tests, the experiments E1 to E8 and two demos of the iterative MPC lesson. The controller runs on one CPU core. | `RENDER`, `OUT` | `$OUT/{iterative_mpc_results.json, 0*.png, 0*.gif}`; copy them to `fundamentals/iterative_mpc/figures/` |
| `slurms/mpcgpu_demo.sh` | One GPU: builds MPCGPU and QDLDL and runs the upstream tests and gates. Then the timing and tracking runs for 32 to 512 knots and the matrix dump. | see the script head | `fundamentals/gpu_mpc/figures/mpcgpu_upstream_results.json`, `data/iiwa_schur_n64.npz`, raw output under `$IMV_DATA/mpcgpu/runs/<job>/` |
| `slurms/physics_priors.sh` | CPU node, 16 cores, no GPU. Catalog statistics and the experiments E1 to E7 (211 short trainings). Then the generated documents and the tests of the physics priors lesson. | `QUICK`, `EXPERIMENTS`, `TESTS`, `WORKERS`, `RUNS` | `fundamentals/physics_priors/results/{catalog_stats.json, physics_priors_results.json, curves.json}`, `fundamentals/physics_priors/figures/0*.png` |
| `slurms/vabar_routine.sh` | One GPU: the upstream VABAR seed check of 12 cells, the scripted routines on frozen cells, one recorded episode. | see the script head | `integrations/vabar/results/upstream_*.json` |
| `slurms/turtlebot3_lime.sh` | CPU node, no GPU. The experiments, the figures, the static checks of upstream and the tests of the TurtleBot3 Lime lesson. | see the script head | `integrations/turtlebot3_lime/results/*.json`, `integrations/turtlebot3_lime/figures/` |
| `slurms/openpi_lesson.sh` | One GPU: pi0 with LoRA for 200 steps, two schedules (stage `finetune`). The other stages are inference, a CPU data walk and the tests. | `STAGES`, `FRAMES`, `STEPS`, `BATCH`, `OUT_DIR`, `OPENPI_ROOT` | `integrations/openpi/results/{real_model,data_path,finetune_probe}.json` |
| `slurms/lingbot_vla_lesson.sh` | The small model of the lesson: 7 variants x 4 seeds on the CPU cores (stage `tiny`, no GPU needed). The other stages are one call of LingBot-VLA-4B with its experiments (stage `model`, one GPU) and the tests. | `STAGES`, `FRAMES`, `SEEDS`, `WORKERS`, `OUT_DIR`, `LINGBOT_ROOT` | `vla/lingbot_vla/results/{real_model,tiny_training,beta_sampler}.json`, `vla/lingbot_vla/results/tiny_lingbot_base.npz` |
| `slurms/vipe_upstream.sh` | One GPU (compute capability 8.0, 8.9 or 9.0). The real ViPE on `DynamicRobot.mp4` in 10 settings: masks, prior, fixed intrinsics, reversed video, dense depth with permissive weights. Then the summary. | see the script head | `integrations/vipe/results/upstream_vipe.json`, `$IMV_DATA/vipe/runs/<job id>/` |
| `slurms/vipe_drone.sh` | One whole node, all GPUs (compute capability 8.0, 8.9 or 9.0). Renders 160 MuJoCo X2 videos if missing, runs the lesson BA, then ViPE in 3 settings (dense, fixedK, gtK) on each video: 1 run per GPU to measure memory, then fill to 70 %. Then the evaluation. | see the script head | `integrations/vipe/results/drone_vipe.json`, `drone_vipe_videos.json`, `$IMV_DATA/vipe_drone/` |
| `slurms/vlsplat_hypersim.sh` | The whole node: one task per GPU at the same time (compute capability 8.0, 8.6, 8.9 or 9.0; peak 9947 MiB per task here), with nvidia-smi samples every 30 s. A task is `STAGE[+STAGE...][@SEED]`. Stage `masks`: Grounding DINO + SAM2, then the upstream SAM2 masks and merge. Stage `render`: steps 1 to 3, the Unified-Lift baseline and three render evaluations. Stage `point`: steps 1 to 3 with fixed Gaussians and two point evaluations. Stage `point_baseline`: the Unified-Lift baseline on points. Stage `smoke`: 600 + 600 iterations. | `TASKS`, `SCENE`, `SEED`, `REUSE_RUN` | `$IMV_DATA/vlsplat/runs/<job id>/<task>/results_<stage>.json`, `gpu_util.csv`, `integrations/vlsplat/results/upstream_hypersim.json` |
| `slurms/openrlhf_pipeline.sh` | One node with 4 GPUs. Stage `prefs` trains the reward model and DPO at the same time. Then it trains REINFORCE++, PPO and async REINFORCE++ with Ray and vLLM. Stage `eval` samples 6 policies and scores them with 3 reward models. Stage `sweep` (not in the default list) measures throughput at 1,024 to 4,096 answers per step. | `STAGES`, `RUN`, `SMOKE`, `OPENRLHF_ROOT` | `$OPENRLHF_ROOT/runs/$RUN/`, `reinforcement_learning/openrlhf/results/{summary.json, tables.md}` and figures |
| `slurms/epiflow_boat.sh` | EpiFlow on Safe Boat Navigation, several training processes on each GPU of the node. Stage `upstream`: the upstream JAX code with the `lambda` and `tau` sweeps, then its evaluation on the CPU cores. Stage `ours`: our PyTorch EpiFlow on the same data and starts. | `STAGES`, `EPIFLOW_ROOT`, `RUN`, `PER_GPU`, `MAX_STEPS`, `VARIANTS`, `MPS` | `$EPIFLOW_ROOT/runs/<run>/` with `gpu_util.csv` and JSON summaries; copy them to `reinforcement_learning/epiflow/results/` after a check |
| `slurms/epiflow_drone.sh` | Safe offline RL on the X2 gate course. Stage `data`: the scripted pilot data on all cores (not with `DATA=shared`). Stage `train`: EpiFlow, flow BC and IQL with 5 seeds, the `tau` and `lambda` sweep with 3, over all GPUs. Each finished run gets the held-out evaluation on the CPU. | `STAGES`, `DATA`, `STEPS`, `PER_GPU`, `VARIANTS`, `RUN`, `DATA_STEPS`, `MPS` | `$EPIFLOW_ROOT/drone/runs/<run>/`, `integrations/drone_mujoco/safe_offline/results/{shared,scripted}_summary.json` |
| `slurms/epiflow_bench.sh` | Nothing (GPU benchmark). It counts the EpiFlow updates per second for several training processes on each GPU. Three batch sizes, each without and with CUDA MPS. | `PROCS`, `WINDOW`, `BATCHES`, `MPS_MODES` | `$EPIFLOW_ROOT/bench/<job id>/bench_<batch>_mps_<mode>.json`; copy: `reinforcement_learning/epiflow/results/bench_gpu_a100.json` |
| `slurms/drone_perception.sh` | The gate-corner network of the drone perception lesson, `SLOTS` processes on each GPU. Parts 1 to 5 (camera model, calibration, features, gate pose) run on the CPU cores at the same time. Stage `bench` tests 1 to 10 processes per GPU, without and with CUDA MPS. Stage `export` writes the ONNX file. | `STAGES`, `RUN`, `SLOTS`, `SET`, `USE_MPS`, `TRAIN_SIZE` | `$IMV_DATA/drone_mujoco/perception/runs/<run>/` with `gpu_util.csv`; `report.py` writes `integrations/drone_mujoco/perception/results/` |
| `slurms/anysplat.sh` | All GPUs of one node; bfloat16 needs an Ampere or newer GPU. Stages: MuJoCo scenes with exact K, poses and depth, tests, background banks, bench, the AnySplat sweep. Then it runs the VR-NeRF rows of Table 1, seconds per scene against gsplat, and the gate-corner proof. | `STAGES`, `RUN`, `SMOKE`, `VIEWS`, `SEEDS_SCN`, `N_EXP`, `P_EXP`, `FIT_BATCH`, `FIT_PROCS`, `PROOF_SEEDS`, `P_PROOF` | `$IMV_DATA/anysplat/runs/<run>/` with `gpu_util.csv`; `summarize.py` writes `integrations/anysplat/results/summary.json` and `figures/` |
| `slurms/mujofil_bench.sh` | Nothing (render benchmark) on the whole node. GPU 0: the upstream mujofil checks, then mujofil with GL and Vulkan. GPUs 1 to 3: the MuJoCo Warp raycaster, `mujoco.Renderer`, and `mujoco.Renderer` in a process pool. All mujofil runs share GPU 0: mujofil renders on the first EGL device only. | `MUJOFIL_ROOT`, `NS`, `RES`, `STEPS` | `integrations/mujofil/results/{upstream,course_fps}_TAG.json` (TAG: the GPU type), `$MUJOFIL_ROOT/runs/<job id>/gpu_util.csv` |
| `slurms/mujofil_render_cost.sh` | Nothing (render cost), one copy on each GPU. It times one `mujoco.Renderer` frame of the X2 course, then without shadows, with smaller shadow maps and without multisampling. | `MUJOFIL_ROOT` | `integrations/mujofil/results/render_cost_TAG.json` (GPU 0), `render_cost_TAG_gpuG.json` (other GPUs) |
| `slurms/drone_splat_train.sh` | gsplat splats of the Mip-NeRF 360 scenes of the drone splat lesson. `RUNS` lists `SCENE:STEPS` pairs, by default garden and room at 7,000 and 30,000 steps. Each GPU runs one queue. | `RUNS`, `SPLAT_ROOT`, `MUJOFIL_ROOT` | `$SPLAT_ROOT/runs/SCENE_STEPS/{splats.pt, result.json}`, `integrations/drone_mujoco/splat/results/gsplat_scenes_TAG.json` |
| `slurms/drone_splat_exp.sh` | Nothing (speed, on a GPU for CUDA work). GPUs 0 to 2: the composite benchmark with the mujofil foreground, and plain, splat and hybrid modes. GPU 3: the learner throughput of pixel PPO. Then the budget table. | `SCENE_A`, `SCENE_B`, `STEPS_TAG`, `NS`, `SPLAT_ROOT`, `MUJOFIL_ROOT` | `integrations/drone_mujoco/splat/results/`: `composite_fps_TAG.json`, `composite_fps_room_TAG.json`, `rl_learner_TAG.json`, `vision_rl_budget_TAG.json`, `exp_job_TAG.json` |
| `slurms/drone_splat_bench.sh` | The speed part of `drone_splat_exp.sh` on a GPU with full graphics, for the mujofil foreground. It runs no perception experiment. | `SCENE_A`, `SCENE_B`, `STEPS_TAG`, `NS`, `SPLAT_ROOT`, `MUJOFIL_ROOT` | The files of `drone_splat_exp.sh` for this GPU type, and `bench_job_TAG.json` |
| `slurms/drone_splat_perception.sh` | Stage 3 of the splat lesson on a GPU with full graphics. Does a splat background help the gate-corner network on an unseen scene? Data, a calibration of the trainings per GPU, then 4 conditions x 10 seeds. | `SCENE_A`, `SCENE_B`, `STEPS_TAG`, `PERCEPTION_ROOT`, `SPLAT_ROOT` | `$SPLAT_ROOT/perception/job_<id>/`, `integrations/drone_mujoco/splat/results/perception_{calib,splat,job}_TAG.json` |
| `slurms/asimov_1_lesson.sh` | PPO for the Asimov 1 velocity task (mjlab 1.6.1 on the upstream MJCF), then its evaluation. Stage `lesson` runs E1 to E8, the figures, the MuJoCo images and the tests in `pora`. | `STAGES`, `NUM_ENVS`, `MAX_ITERATIONS`, `SEED`, `RUN_DIR` | `$IMV_DATA/asimov_1/runs/JOB/asimov_1_velocity/DATE/`, `integrations/asimov_1/results/*.json`, `integrations/asimov_1/figures/` |
| `slurms/genz_lio_lesson.sh` | CPU only, 32 cores. Tests, the experiments, the demo and the figures of the LiDAR-inertial odometry lesson. With `GENZ_LIO_PYTHON` it also runs the original program and 4 oracle tests. | `ONLY`, `SEEDS`, `WORKERS`, `QUICK`, `GENZ_LIO_PYTHON` | `fundamentals/lidar_inertial_odometry/{data/*.json, figures/0*.png}` |
| `slurms/kaggle_imitation.sh` | One GPU. Proof of the two notebooks of `imitation_learning/kaggle/` without Kaggle. It runs the VLA check with a 15 GB memory cap. It also runs both notebooks top to bottom. The job makes no request to the Hub. | `STEPS`, `TASKS`, `HELDOUT_TASKS`, `CAP_GB`, `FLOAT32`, `NB_MODE` | `imitation_learning/kaggle/proof/proof.json` (through `collect_proof.py`) |
| `slurms/kaggle_rl.sh` | CPU only. Runs one notebook of `reinforcement_learning/kaggle/` headless in an empty folder and writes `proof.json`. | `NOTEBOOK`, `MODE`, `GRIDS`, `WORKERS`, `RUNS`, `JUPYTER` | `reinforcement_learning/kaggle/proof/` |
| `slurms/ai4animation_lesson.sh` | Nothing on a GPU (CPU, 2 threads). The small generators and phase models of the AI4Animation lesson, then the upstream check and the tests. | see the script head | `integrations/ai4animation/results/{results.json,upstream_check.json}`, `figures/0*.png` |
| `slurms/video_to_data_upstream.sh` | One GPU. The upstream FlashCHORD tests and the oracle of the lesson on the GPU. Then a short FlashSAC training and the upstream evaluation. | see the script head | `integrations/video_to_data/results/upstream_gpu.json`, `$IMV_DATA/video_to_data/runs/<job id>/` |
| `slurms/kaggle_physical_ai.sh` | CPU, 4 cores. Proof run of the five Kaggle notebooks of `physical_ai/`, each in an empty folder. | `MODE`, `NOTEBOOKS`, `TAG`, `PROOF`, `THREADS`, `COLD` | `$PROOF/runs/<notebook>_<MODE>_<TAG>/physical_ai_out/comparison.json`, then `physical_ai/kaggle/proof.json` |
| `slurms/mppi_lesson.sh` | CPU, 32 cores. Experiments E1 to E7, the tests and the notebook of the MPPI lesson. | `QUICK`, `WORKERS`, `RUNS` | `fundamentals/mppi/figures/{mppi_results.json, 0*.png, 0*.gif}`, `$RUNS/notebook_<job>/` |
| `slurms/mppi_accelerator.sh` | One GPU. Cycle time of the JAX engine and the notebook on a GPU. | `VENV`, `QUICK`, `RUNS` | entry `E6_timing_gpu` in the results file, `figures/06_timing.png` |
| `slurms/xsoma_lesson.sh` | Nothing (CPU): 55 trainings of the toy task of the xsoma lesson, the gradient and world-model comparisons. | see the script head | `integrations/xsoma/results/toy_*.json`, `figures/toy_*.png` |
| `slurms/xsoma_repro.sh` | One GPU node (4 GPUs): the upstream xsoma trainings for 1 and 4 GPUs and the upstream check tools. Then a new process evaluates each checkpoint. | see the script head | `integrations/xsoma/results/repro_gpu.json`, `figures/repro_curves.png` |
| `slurms/serving_reliability.sh` | One GPU node (each GPU): tests, actor export against rsl_rl, then startup, parity, sweep, fault, scale, failover | `CHECKPOINT`, `WEIGHTS`, `OUT`, `STAGES`, `REPLICAS`, `QUICK` | `results/policy_gpu.json`, `*_fault_requests.json`, `*_failover_requests.json` |
| `slurms/serving_reliability_cpu.sh` | Nothing (CPU): the same stages with PyTorch or NumPy on the CPU | `WEIGHTS`, `OUT`, `STAGES`, `REPLICAS`, `QUICK`, `BACKEND` | `results/policy_cpu.json` and request files |
| `slurms/serving_reliability_vla.sh` | One GPU node: pi05_libero behind the same server; startup, parity, sweep, scale, failover | `OPENPI_ROOT`, `CONFIG`, `CHECKPOINT`, `OUT`, `STAGES`, `REPLICAS` | `results/vla_gpu.json`, `vla_gpu_failover_requests.json` |
| `slurms/modelopt_inference.sh` | One GPU node: tests, build when files are missing, GPU and one-thread CPU measurement, CLI call with the INT8 engine | `MODELOPT_PY`, `DATA`, `ARTIFACTS`, `OUT`, `MODELS`, `CALLS`, `REBUILD` | `integrations/modelopt_inference/results/latency_gpu.json`, `latency_cpu.json` |
| `slurms/plain_slam.sh` | Nothing (CPU study): colcon build of `plain_slam_ros2`, then 40 tests. Then 116 runs of the LIO and SLAM nodes on a simulated LiDAR and IMU bag with ground truth. Then figures and one Rerun recording. | `QUICK`, `STEPS`, `WORKERS`, `SEEDS`, `OUT`, `KEEP_BAGS`, `PLAIN_SLAM_WS`, `VENV` | `integrations/plain_slam/figures/{plain_slam_results.json, 0*.png}`, `$PLAIN_SLAM_WS/runs/<job id>/runs/NAME/{run.json, run.npz}`, `$PLAIN_SLAM_WS/recordings/plain_slam_<job id>.rrd` |
| `slurms/obc_check.sh` | Nothing (CPU check): the closed-loop lesson tests with python-control, the OBC cross-checks, then the 13 OBC notebooks. | `VENV`, `NOTEBOOKS`, `OBC_SRC`, `NB_TIMEOUT` | `fundamentals/closed_loop/figures/obc_*.{json,png}`, `third_party/_web/obc/run_report.json` |
| `slurms/gtbook_notebooks.sh` | Nothing (CPU check): runs the gtbook notebooks headless in the stages `core`, `offline`, `online` or `custom`. | `STAGES`, `NOTEBOOKS`, `WORKERS`, `TIMEOUT`, `NO_NET`, `GTBOOK`, `VENV`, `OUT_ROOT`, `RUN_ID` | `$GTBOOK/runs/<job id>/report.tsv` and one `summary.json` for each stage |
| `slurms/vla_eval_view.sh` | Co-hosted ZMQ `evaluate_vla` (`MODE=eval`), Rerun web viewer (`MODE=rerun`), Viser `urdf2vla view` (`MODE=viser`), or Isaac Sim WebRTC (`MODE=webrtc`). Never run. | `MODE`, `PROJECT`, `MODEL`, `REPLAY`, `RUN_DIR`, `PORT` | `eval_report.yaml`, videos, or macOS `ssh -L` viewer URL |

`course_rl.sh` and `playground_rl.sh` follow one pattern: submit from the repository root, activate without a re-solve, run a preflight, then start.
The preflight runs one real GPU operation. `torch.cuda.is_available()` alone is `True` on a V100 too.
A job array gives one run for each seed. This is the Spinning Up rule: never compare algorithms on one seed.

### The book, chapter by chapter

Every chapter of PoRA has a full digest: _digests/pora/README.md.
Each digest gives the key equations, the failure modes, the link to the SO-101 code and the notebooks to run.
The index ranks the chapters for this project and lists ten errors found in the book text.

| Read first | Why |
|---|---|
| decision-making, reinforcement-learning, imitation-learning | They explain the code that already trains. |
| modeling-robot-dynamics, closed-loop-control | They explain the simulator and the PD loop under the policy. |
| camera-models, sensor-fusion | They set the calibration, bias and delay checks for the real arm. |

### Learning path

Do the stages in order. Each stage names the reading, the code and the proof that you finished.

| Stage | Read (PoRA) | Second source | Code | Done when |
|---|---|---|---|---|
| 0. Math | none | [`interactive_math/`](../interactive_math/README.md): 45 notebooks | Stages 1 and 2: `robotics/01`, `02`, `14` to `17`. Stage 2b: `robotics/18`. Stage 2c: `robotics/19`. Stage 2d: `robotics/20`. Stage 3: `robotics/13`. Stage 4: `foundations/01`, `02`, `robotics/12`. Stage 5: `foundations/03` to `07`, `robotics/03` to `11`, `21`. Stage 6: `foundations/08`, `rl/01` to `09`. Stage 7: `rl/11`. Stage 8: `rl/10`, `learning/`. | Before a stage, you answer the Teach back question of each of its notebooks without notes. |
| 1. Dynamics and control | [modeling-robot-dynamics](https://porabook.com/book/modeling-robot-dynamics/), [open-loop-control](https://porabook.com/book/open-loop-control/), [closed-loop-control](https://porabook.com/book/closed-loop-control/) | AA203 lectures 6 to 12 | `pora-exercises/ch01` to `ch03`, `robot_control_mdps` | Your iLQR swings up the cart-pole. |
| 2. MPC in depth | [closed-loop-control](https://porabook.com/book/closed-loop-control/) | `TinySDP`, `GLASS`, `MPCGPU` digests | `pora-exercises/ch03/exercises/linear_mpc.ipynb`, `TinySDP` `ushape_demo` | Your linear MPC holds its constraints. You explain the `TinySDP` certificate from its paper, not from the book. |
| 2a. Nonlinear MPC in real time | none | mpc_python digest; Diehl et al. 2005 (real-time iteration) | `fundamentals/iterative_mpc/` (`demo.py`, `slurms/iterative_mpc.sh`) | You explain why one QP for each cycle is enough with a warm start. In your run, the plan gap of the crude controller (`--mode current`) is above 0.5 m. |
| 2c. MPC by sampling | none | python_simple_mppi digest; Williams et al., arXiv 1707.02342 | `fundamentals/mppi/` (`mppi_path_tracking.ipynb`, `slurms/mppi_lesson.sh`) | You explain why more samples do not close the tracking gap to the iterative MPC. In your run, the input error against the LQR falls with slope near -0.5. |
| 2d. MPC on a GPU | none | MPCGPU digest; Adabag et al., arXiv 2309.08079; Bu and Plancher, arXiv 2309.06427 | `fundamentals/gpu_mpc/` (`demo.py`, `slurms/mpcgpu_demo.sh`) | You explain why the stair preconditioner halves the CG iterations. In your run, a warm start cuts the iterations inside one cycle. |
| 2b. Coverage and search | none | Sun et al., arXiv 2609.13295, chapters 3 and 4; ergodic-control digest | `fundamentals/ergodic_control/` (`demo.py`, `slurms/ergodic_control.sh`) | You explain why iLQR reaches a lower metric than SMC. In your run, HEDAC finds the object sooner than the lawnmower. |
| 3. Planning | [motion-planning](https://porabook.com/book/motion-planning/) | gtbook `S55` | `pora-exercises/ch04` (`a_star.py`, `rrt.py`) | RRT finds a path in your own map. |
| 4. Perception | [robot-sensors](https://porabook.com/book/robot-sensors/) to [object-detection](https://porabook.com/book/object-detection/) | gtbook `S53`, `S54`, `S74`, `S76` | `pora-exercises/ch06`, `ch08`, `ch09`, `ch10` | You calibrate a camera, run ICP, train the CNN and run the detector. Hand-eye calibration is not in the book; use `cv2.calibrateHandEye`. |
| 5. Estimation and SLAM | [localization-filtering](https://porabook.com/book/localization-filtering/) to [sensor-fusion](https://porabook.com/book/sensor-fusion/) | Freiburg lectures 05 to 18, gtbook `S44`, `S64` | `pora-exercises/ch11` to `ch15` | Pose-graph SLAM removes the drift with a loop closure. Your EKF SLAM estimates the four landmarks. |
| 6. RL basics | [decision-making](https://porabook.com/book/decision-making/), [reinforcement-learning](https://porabook.com/book/reinforcement-learning/) | AA203 lectures 16 to 19, SB3 PPO page, the PPO, GAE and SAC papers. The chapter stops at A2C. | `pora-exercises/ch17`, `ch18`, `reinforcement_learning` ex1 to ex4 | Your PPO matches SB3 PPO on the SO-100 task over 5 seeds. |
| 7. RL at scale | [reinforcement-learning](https://porabook.com/book/reinforcement-learning/) | `mujoco_playground` digest. PPO is not in the book. | `slurms/playground_rl.sh` with `SO101PickCube` | The policy picks the cube in the web viewer. |
| 8. Imitation and VLA | [imitation-learning](https://porabook.com/book/imitation-learning/) | AA203 lecture 15, `physical-ai-studio` digest. ACT and action chunking are not in the book. | `imitation_learning`, `physicalai fit` with ACT | ACT trains on your own recorded episodes. |
| 8a. Flow matching | none | S. Yun, "Flow matching: from noise to robot actions" (web post); flow-matching-devsangho digest | `fundamentals/flow_matching/` (`demo.py`) | You explain why the training loss stays near 4.7. In your run, one Euler step puts each sample on the data mean. |
| 8b. Physics priors | none | Piccinini et al. 2026 (survey, arXiv 2609.22319); survey-physics-embedded-robot-learning digest | `fundamentals/physics_priors/` (`routes.py`, `lagrangian.py`, `MAP.md`) | You name the door of a method and say if it needs the prior at inference. In your run, the encoded learner has the smallest error outside the data. |
| 9. Data layer | none | Rerun course, `trossen-oss` digest | `pixi run download` to `pixi run train` in `trossen-oss` | You query episodes by a quality metric. |
| 10. Sim-to-real | none (the book has no method) | `mujoco_playground/docs/sim2real.rst`, `sysid.rst`, deploy README | `so101/deploy/run.py --mode=sim`, then `--mode=real` | The simulation policy picks a real cube. |
| 9b. ROS 2 | software digest | ros2 digest, stages R1 to R8 | `integrations/ros2/`, `pixi run -e ros ros-smoke` | Your own node reads `/joint_states`. The commander works as an action server. |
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
| Price | Not verified: no source in this folder. | Not verified: the Seeed pages answer HTTP 403 here. Search results: 1,197 to 1,299 USD (web_sources). The B601 digest gives 1,499 to 1,695 USD for the assembled kit. | Not verified. |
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
RoboParty RP1 does not change this. Its product page states no price, and its RP1 deploy guide is "Coming soon" (read 2026-11-29, digest).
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
| Iterative MPC lesson | `tools/submit.sh slurms/iterative_mpc.sh` on a GPU node, 2026-12-08 | Slurm 26171369: 32 tests passed in 10.8 s. Experiments E1 to E8 took 30 s. Job time 1 min 4 s. Lap error 0.0798 m with one QP for each cycle; cycle 2.7 ms (median) for a period of 200 ms. Smallest free distance to moving obstacles 0.150 m for a margin of 0.15 m. |
| MPPI lesson | `tools/submit.sh slurms/mppi_lesson.sh` on a CPU node and `slurms/mppi_accelerator.sh` on a GPU node, 2026-12-08 | Slurm 26171607: 47 tests passed, experiments E1 to E7 in 154 s, notebook 29 of 29 code cells. Lap error 0.107 m for MPPI with 1,000 samples against 0.080 m for the iterative MPC. Slurm 26171642 (one H200): JAX cycle 1.2 ms for 1,000 samples and 1.45 ms for 100,000. Two MPPI runs get stuck; we tested no fix. |
| GPU MPC lesson | `tools/submit.sh slurms/mpcgpu_demo.sh` on a GPU node, 2026-12-08 | Slurm 26171347 (one A100, 55 min). PCG against QDLDL: 1.5, 3.4, 7.1, 11.6 times faster (mean) for 32 to 256 knots. Our CPU is about 1.8 times slower than the CPU of the paper. Thus the ratios are higher than in the paper. PCG with 512 knots did not start. Upstream host tests 21 passed, GPU gates 54 passed and 1 failed. Lesson tests: 35 passed, 1 skipped. |
| Physics priors lesson | `tools/submit.sh slurms/physics_priors.sh` in two parts on a CPU node, 2026-12-08 | Slurm 26172076: 211 trainings of E1 to E7 in 111 s. Slurm 26172245: generated documents current, 30 tests passed in 33 s. Outside error with a prior 20 % too soft: black box 3.91, encoded 0.637 rad/s². Lagrangian network against plain network on fast cart motions: 1.33 against 4.17. |
| DimOS lesson | `pixi run --frozen -e pora python -m pytest -q integrations/dimos` on 2026-12-08; the same with the DimOS environment | 28 passed, 4 skipped; 32 passed with DimOS 0.0.16. Upstream, 4 test folders: 1461 passed, 6 failed, 7 skipped, 10 errors. The causes: missing extras, no git checkout, one path cause. |
| TurtleBot3 Lime lesson | `tools/submit.sh slurms/turtlebot3_lime.sh`, 2026-12-08 | Slurm 26172384 (82 s): 33 tests passed. Static checks of upstream: 32 agree, 4 differ, 3 open. ROS 2 bridge: 8 of 8 checks. Navigation with a cone that is not in the map: 0.094 m from the goal, cone not touched. Isaac Sim did not run. |
| openpi model lesson | `tools/submit.sh slurms/openpi_lesson.sh` on one H200, 2026-12-08 | Slurm 26172379: 968 prefix tokens (532 real) and 10 suffix tokens. Prefix pass 18.6 ms, one suffix step 2.17 ms, 10 steps 39.4 ms against 210 ms without the cache. Our steps against the upstream sampler: 0.0020. A random state changes nothing. LoRA probe: loss 0.1625 to 0.0462 in 200 steps, 0.316 s per step, JAX peak 18,469 MiB. Slurm 26172423: 28 tests passed; 23 pass without weights. |
| LingBot-VLA lesson | `tools/submit.sh --export=ALL,STAGES="model" slurms/lingbot_vla_lesson.sh` on one L40S, 2026-12-08; `python -m vla.lingbot_vla.train` on 14 CPU cores | Slurm 26173682: 264 prefix tokens (208 real), 51 suffix tokens, 4,197,425,739 weights. Prefix pass 0.059 s, one suffix step 0.036 s, 10 steps 0.424 s, 9,721 MiB peak. Our steps against `sample_actions`: 0.0. Top camera only: error 0.490 against 0.0078. Small model: 14 CPU processes outside Slurm, 2 calls of 68 and 69 min, 7 variants x 4 seeds. Success at k = 4 on 200 new toy scenes: `base` 40.5 % to 97.0 %, 60 demonstrations 1.0 % to 3.5 %. Tests: 36 passed, 2 skipped (pora); 8 passed, 1 skipped (LingBot environment, `-k upstream`). |
| ViPE lesson | `tools/submit.sh slurms/vipe_upstream.sh` on one A100 with 40 GB, 2026-12-08 | `PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vipe`: 56 passed. `python -m integrations.vipe.experiments --workers 12`: 93 s. Slurm 26173653 (9 settings, 379 s) and 26173690 (`dense_robotmask`, 137.5 s): all exit 0. Shuttle S-ATE 0.047 with the default phrases, 0.0012 with `robot` and `box` added. Not run: UniDepth-L and Depth Anything V2 Base (CC BY-NC), cuVSLAM sparse tracks (`vslam` missing), MetricTrail. Drone ground truth: Slurm 26188281 (4 H200 NVL, 480 runs, 1525 s, all exit 0; 20.5 runs/min with 8 per GPU against 1.94 with 1 per GPU). |
| VLSplat lesson | `tools/submit.sh slurms/vlsplat_hypersim.sh`: Slurm 26180107, 26180300 and 26180301 with one stage list each on GPU 0 of a 4 x H200 NVL node, Slurm 26184359 with five tasks on all four GPUs, 2026-12-08 | `CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 .pixi/envs/pora/bin/python -m pytest -q integrations/vlsplat/tests`: 28 passed. Slurm 26180107: masks of 197 images in 393 s; the smoke steps 3 and later stop on a graph without nodes, by design. Slurm 26180300 (render, seed 0, exit 0) and 26180301 (point, seed 0, exit 0). Slurm 26184359 (exit 0, 1 h 37 min, mean GPU utilization 78.2, 70.1, 78.8 and 57.3 %): seeds 1 and 2 and the point baselines. Mean of three seeds: render mIoU 0.672 (VLSplat), 0.652 (Unified-Lift), 0.645 (step 1 only); point mIoU 0.444, 0.435, 0.453. Not run: SAM3 (gated), the VLM labels (paid API), ScanNet++, ScanNet v2 and Replica (terms of use), PRQ. |
| OpenRLHF lesson | `tools/submit.sh slurms/openrlhf_pipeline.sh`: Slurm 26185727 (reward model on 2 x L40S), 26185862, 26188126 and 26189017 (4 x H200 NVL), 2026-12-08 | `pytest reinforcement_learning/openrlhf`: 44 passed. Reward model, held-out pairs: accuracy 0.737 (0.716 to 0.758); judge 1 reaches 0.800. Win rate against the base model under judge 1: REINFORCE++ (256 answers per step) 0.652 (0.635 to 0.668), DPO 0.558. RL answers are shorter than the base answers: no length gain. Upstream rollouts: 7.7 answers/s, CPU-bound. With our patch: 68.9 (PPO) and 106.6 (async). Mean GPU use during the RL steps (hybrid engine): 23 to 34 % upstream, 52 to 55 % patched. |
| EpiFlow lesson | `tools/submit.sh slurms/epiflow_boat.sh`, `slurms/epiflow_drone.sh` and `slurms/epiflow_bench.sh`, 2026-12-08 | `pytest -m "not slow"`: 40 passed in 26 s; the slow double-integrator test passed in 180 s. Boat, upstream code (Slurm 26185934, 40 runs on 4 x H200): return 0.845 [0.835, 0.854], safety 81.2 % [79.6, 82.6]. The paper reports 0.82 and 100 %. Ours with the code backup (Slurm 26187624): 0.830 and 82.2 %. A `Q_s` filter lifts upstream EpiFlow from 82.0 % to 89.9 % safe. Drone, scripted data (Slurm 26188110): BC 23.2 %, IQL 23.8 %, EpiFlow 0.0 % held-out success. ONNX: 250 files, largest difference to PyTorch 8.6e-6. Slurm 26188910 (1 x A100): with CUDA MPS at batch 256, 12 processes give 3.6 times the updates per second. |
| Drone perception lesson | `tools/submit.sh slurms/drone_perception.sh` with `SET` main, more and near, 2026-12-08. Slurm 26187205 (1 x A100 40 GB), 26188121 (4 x H200 NVL), 26188284 (2 x H100 NVL) | `pytest -q integrations/drone_mujoco/perception` on the CPU: 30 passed in 36 s. Camera model: mean error 0.116 px over 2005 markers. 30 fronto-parallel views: RMS 0.077 px, but the focal length is 154 % wrong. 135 runs, 5 seeds per configuration. `test_iid`: 0.64 px with pretraining, 0.83 px from scratch. Course: 2.44 to 0.72 px with near gates in the data, pose success 0.75 to 0.93. ONNX against PyTorch: 6.1e-5 px at most. CUDA MPS: 6597 images/s per GPU with 3 processes, 2.7 times 1 process. |
| AnySplat lesson | `tools/submit.sh slurms/anysplat.sh`: Slurm 26187647 (19 min) and 26188120 (sections 7 to 9, 51 min), both on 4 x H200 NVL, 2026-12-08 | 39 tests passed on an H200; 31 passed and 3 skipped without a GPU. VR-NeRF, 4 scenes: all four PSNR values of Table 1 lie in the 95 % intervals. The smoke job 26186766 gives the same 48 rows within 3e-6 dB. Own renderer against upstream: 8.7e-6 of the pixels differ by more than 1e-3. Orbit poses with texture: 1.6 to 2.2 degrees, all under 5 degrees. With true poses and depth, gsplat passes AnySplat in all 128 fits. Backgrounds, 10 seeds: -0.19 px on an unseen room, +0.29 px on the plain course. |
| mujofil lesson | `tools/submit.sh slurms/mujofil_bench.sh` on H200 NVL (Slurm 26187672, 799 s) and L40S (Slurm 26187676, 919 s); `slurms/mujofil_render_cost.sh` (Slurm 26188066, 26188067), 2026-12-08 | The README expects `6 passed` with a GPU. 8 upstream checks exit 0 on both GPU types. At 128 px and 2048 worlds: raycaster 116,987 (H200) and 153,726 (L40S) frames/s. `mujoco.Renderer` gives 198 and 4,524 frames/s; mujofil `train` at most 1,689 and 2,233. One world on the H200 without shadows: 4,026 against 201 frames/s. The first benchmark (Slurm 26186346) ran all EGL work on GPU 0; the lesson discards it. |
| Drone splat lesson | `tools/submit.sh` with `slurms/drone_splat_train.sh`, `drone_splat_exp.sh`, `drone_splat_bench.sh` and `drone_splat_perception.sh` | The README expects `14 passed` with EGL, `13 passed, 1 skipped` without. Its results text is in progress, so this row gives no measured number yet. |
| Asimov 1 lesson | `tools/submit.sh --export=ALL,STAGES="train eval" slurms/asimov_1_lesson.sh` (partition set on the command line), 2026-12-08 | Slurm 26173703 (L40S, 26 min 52 s): 3000 iterations, mean reward 65.58 at the end, still rising. Slurm 26173923 (89 s): 0 of 64 falls on 8 commands. Speed 0.4248 m/s at a 0.5 command, 0.6952 at 0.8. The policy stands still at 0.3 m/s. Lesson stage 112 s. pytest: 34 passed, 1 skipped. |
| LiDAR-inertial odometry lesson | `tools/submit.sh --export=ALL,GENZ_LIO_PYTHON=... slurms/genz_lio_lesson.sh` on a CPU node, 2026-12-08 | Slurm 26172378: 23 tests passed, 4 oracle tests passed, job time 13 min 42 s. Corridor with small clutter (`piles`, 20 m, 5 seeds): ATE 2.45 m with planes only. With the hybrid metric: 0.49 m. Bare corridor: each filter fails, also the original program (13.4 to 15.9 m). Our leaf-size controller agrees with the original one within 1.2 mm over 413 scans. |
| Kaggle notebooks, imitation learning | `tools/submit.sh slurms/kaggle_imitation.sh` on cluster GPUs, 2026-12-08 | 15 tests passed. Notebook 1 (BC against DAgger): 118 of 118 numbers equal the repository, also with Python 3.13.18 and NumPy 2.1.3. Notebook 2 (CompVLA from the Hub) on a Tesla P100 with 16 GB: 109 s (Slurm 26172333). Its mean difference is 0.0017 standard deviations. Full mode: 1193 s, 9 of 9 held-out errors in the interval (Slurm 26172334). Wrong weights fail the check (Slurm 26172479). float32 does not fit 16 GB. On Kaggle (`imitation_learning/kaggle/proof/kaggle_runs.json`): notebook 1 reproduces the repository in about 100 s. Notebook 2 passes on a Tesla T4 with files from the Hub in 307 s. |
| Kaggle notebooks, reinforcement learning | `tools/submit.sh slurms/kaggle_rl.sh` on CPU nodes, 2026-12-08 | 27 tests passed. Offline RL notebook on AMD EPYC: 175 of 175 runs equal the repository (Slurm 26172248, 74 s). PPO notebook, full mode: 39 of 39 runs equal in each row (Slurm 26172209, 3229 s with 40 workers). On Intel Xeon the numbers drift: 167 of 175 offline runs have the same return (Slurm 26172176). No run on Kaggle. |
| AI4Animation lesson | `tools/submit.sh slurms/ai4animation_lesson.sh` on a CPU node, 2026-12-08 | Slurm 26172490: 12 min 26 s, 22 tests passed. Phase with Fourier layer: 0.05 Hz frequency error; without: 2.17 Hz. Own output for 30 s: foot lift 1.61 x data (plain network) against 1.02 (codebook matching). Go1 with motor springs only: 0.58 of the commanded speed, 0.02 with 25 % torque, no fall. Upstream quadruped controller ran without a window after 3 workarounds. |
| Video to Data lesson | `tools/submit.sh slurms/video_to_data_upstream.sh` on one A100 with 40 GB, 2026-12-08 | `pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q`: 29 passed, 2 skipped. `python -m integrations.video_to_data.run_experiments`: all stages in 191 s on one CPU core. Slurm 26172242 (48 min): 651 of 706 upstream tests pass, 55 skip; 20,000,768 training steps in 33 min. Evaluation (Slurm 26172509): MPPE 4.19 cm, success rate 0.42. Not run: reconstruction containers, Isaac Lab, the full training recipe. |
| Kaggle notebooks, physical AI | `tools/submit.sh --export=ALL,TAG=slurm,COLD=2 slurms/kaggle_physical_ai.sh`, 2026-12-08 | Slurm 26172469: five notebooks, 94 s to 408 s each. Each run and each test passed, and no committed value is in the class `different`. 48 gate tests pass. On Kaggle, version 2 (`physical_ai/kaggle/kaggle_runs.json`): 125 s to 460 s each, 14 lessons, 261 tests passed. 3,036 of 3,166 values are exact, none is in the class `different`. No notebook for lessons 00 and 12, the GPU parts, S1 and S2. |
| XSoma lesson | `tools/submit.sh slurms/xsoma_lesson.sh` (CPU) and `slurms/xsoma_repro.sh` (4 x A100 40 GB), 2026-12-08 | Slurm 26171488: 55 toy trainings in 8 min 29 s. Slurm 26171356 with evaluation 26171455: 6 of 6 upstream runs pass the target. Time to target: 1.08 min on 4 GPUs and 3.61 min on 1 GPU. Upstream on H100: 0.77 and 2.50 min. Audit: 17 of 18 upstream statements follow from its files. 31 tests passed. No baseline ran. |
| Flow matching lesson | `pixi run --frozen -e pora python -m pytest -q fundamentals/flow_matching`, then `python -m fundamentals.flow_matching.experiments`, on a CPU node, 2026-12-08 | 42 tests passed in 12 s. 9 experiments in 113 s; a second run gives the same 343 values. Loss of the exact field 4.729, of the network 4.841. One Euler step puts each sample on the data mean (1.8e-14). Samples that equal a training point with the exact field: 0.05 % for 10 steps, 98.4 % for 1,000. |
| Serving reliability | `tools/submit.sh slurms/serving_reliability.sh`, `_cpu.sh`, `_vla.sh`, 2026-12-08 | Slurm 26171456 (4 x H200): p50 0.200 ms and 43,888 requests/s for one replica. Four replicas: 148,228 requests/s; the first run gave 128,813. Crash to ready 1.86 s, hang 4.25 s, failover 0 of 9,556 failed. Slurm 26171457 (CPU): 19,214 requests/s. Slurm 26171445 (pi05_libero): p50 44.1 ms, 91.3 requests/s on 4 GPUs, failover 0 of 422 failed. 65 tests passed. |
| ModelOpt inference | `tools/submit.sh slurms/modelopt_inference.sh` on one H200, 2026-12-08 | Slurm 26171641: restore is bitwise equal on 10,000 (RP1) and 4,000 (SO-101) observations. TensorRT INT8 against PyTorch FP32 at batch 1: p50 0.051 against 0.073 ms (RP1), 0.081 against 0.122 ms (SO-101). INT8 against the FP32 engine: 1.11 times for RP1, slower for SO-101 at batch 1024. Task in simulation: RP1 0 falls of 20; SO-101 371 against 380 picks of 400. 34 tests passed in the ModelOpt environment. |
| plain_slam lesson | `tools/submit.sh slurms/plain_slam.sh` on a CPU node, 2026-11-29 | Slurm 26017718: 40 tests passed, 116 runs, job time 23 min 28 s. LIO over 5 seeds: ATE 5.2 ± 0.9 cm on 132 m. Each ± is the half width of a 95 % interval. A serial run needs 32.5 ms CPU for each scan. SLAM with the upstream loop parameters: ATE 9.5 m, diverged in 5 of 5 seeds. With `error_average_th` 0.2: 3.5 ± 0.2 cm. Localization in a saved map: 3.2 cm. One-ring LiDAR: diverged in 5 of 5 seeds. Smoke test in a new workspace: Slurm 26018196, 2 min 22 s. |
| LIBERO evaluation of `pi05_libero` | `tools/submit.sh --array=0-3 slurms/vla_libero_eval.sh` on A100 nodes, 2026-11-28 | Slurm 26016086 and 26016088 to 26016090: 1,933 of 2,000 trials, 96.65 % (95.8 % to 97.4 %). Published 96.85 %: not distinguishable. The test counts the published rate as 1,937 of 2,000 trials, because the openpi README gives no trial count. Repeat with seed 8: 1,932. 37 tests pass (2026-11-30). |
| openpi training path on LIBERO data | `tools/submit.sh slurms/vla_libero_train_check.sh` on an A100 with 80 GB, 2026-11-29 | Slurm 26018133: 1,000 LoRA steps of pi0 in 50 min 31 s. Loss 0.1829 to 0.0403, 0.345 steps for each second, 33,382 MiB, checkpoint of 9.38 GB loads. Training path verified; no trained policy. |
| Cosmos 3 | `tools/submit.sh slurms/cosmos3_tests.sh`, `tools/submit.sh slurms/cosmos3_infer.sh`, `tools/submit.sh --array=0-4 --time=04:00:00 slurms/cosmos3_libero_eval.sh`, 2026-11-29 | No container, no token, glibc 2.34: 1,105 compiled files, none needs more. Slurm 26018199: 3,226 framework tests, 3,174 passed, 2 failed, 1 error, 49 skipped. Slurm 26018294 and 26019137 (A100), 3 world-model modes: Edge 1.2 to 1.7 s per sample, Nano 2.4 to 3.8 s. Slurm 26018867: LIBERO-10 policy 476 / 500, no trial with an error. `pi05_libero` seed 7: 464 / 500. Difference +2.4 points (-0.6 to +5.4), not distinguishable. Against both `pi05_libero` seeds: +2.9 points (+0.2 to +5.3), distinguishable. Without task 8: -1.3 points (-4.0 to +0.9), not distinguishable. 115 own tests pass (Slurm 26019605). The unchanged LIBERO server does not start: it needs the gated `nvidia/Cosmos-Guardrail1`. |
| `VABAR` | Slurm 26172006, 26172071, 26172195, 26172240, 26172190 (2026-12-08) | `integrations/vabar/results/upstream_*.json`. The seed check and the routines ran. No graph ran. |
| Web viewer | Job 25765345 with the trained SO-101 policy | The log shows `Launching viewer...`, then the job ran to its 20-minute limit. An HTTP check with `curl` has no saved output. No browser opened the page. |
| V100 limit | `torch._C._cuda_getArchFlags()` of the three CUDA 13 PyTorch builds, 2026-11-30 | `sm_75` to `sm_120`: no kernel for a V100 (`sm_70`). On a V100 node, `vla/tutorials/05` fell back to the CPU (`vla/outputs/tutorial05/05_summary.json`). |
| Slurm smoke job | `sacct -j 25764774 --format=JobID,State,Elapsed,NodeList` | COMPLETED in 2 min 13 s on an H100 node. `CartpoleBalance`, 200 iterations, mean reward 994.52. |
| `TinySDP` | `ushape_demo`, built out of tree with GCC 11.5.0, 2026-11-30 | Ran 44 s, exit status 0. Goal reached at step 13. All steps certified. |
| `GLASS` | Examples 07, 11, 16 with CUDA 12.8 on a V100 | Not re-checked. The digest reports a pass, but saved no log. |
| Interactive math | `interactive_math/check.py --drag --wasm`, one run for each notebook, 2026-11-30 | 41 of 41 notebooks pass all 8 checks. 612 tests pass. 369 of 369 draggable numbers change an output. The 41 pages load in headless Chrome 155 in 23 to 40 s. A new export of each notebook equals its page in `_site/`. Recall deck: 245 cards. The recall app passes 4 tests. |
| Interactive math, 45 notebooks | `interactive_math/check.py --drag --wasm interactive_math/`, one run, 2026-12-08 | 45 of 45 notebooks pass all 8 checks. 658 tests pass. 399 of 399 draggable numbers change an output. The 45 pages load in headless Chrome 155 in 21 to 26 s. A new export of each notebook equals its page in `_site/`. Recall deck: 268 cards. The recall app passes 4 tests. |

### Open items

| Item | State |
|---|---|
| `slurms/course_rl.sh` | Syntax checked with `bash -n` (2026-11-30). Not submitted. |
| Seeed reBot pages | HTTP 403 again on 2026-11-30. The facts come from search results. |
| ACT on PushT, full run | Slurm 25766181: 70,000 steps in 1 h 13 min, one seed. The 50-episode benchmark: 1 success (2.0 %). The cause of the low rate is still open. |
| `SO101PickCubeVision` training | Done. Job 25764967 with the upstream settings: 3000 iterations, one seed. Training loop 2 h 34 min, job 2 h 38 min. `Metrics/success` 0.953 at the last iteration. |
| `MODE=record` of `playground_view.sh` | Not run. The vision run that it needs finished (job 25764967). |
| Off-screen rendering | Works on a compute node: EGL drew 49 of 49 tutorial cells on an A100 (Slurm 26012851). The vision training renders its camera on the GPU (job 25764967). |
| `MPCGPU` | Build QDLDL first. The build needs `nvcc` of CUDA 12 and Python 3.11 or newer. PCG with 512 knots fails on an A100: `too many blocks in cooperative launch`. One upstream GPU test needs `pinocchio` with `liburdfdom`. |
| `RoboDojo` simulator | Not installable here: the nodes have glibc 2.34 and the Isaac Sim 5.1 wheel needs 2.35. A container is the only route. That breaks the pixi and uv rule. Thus it is an open decision. |
| `RoboDojo` policy server | Works with our PPO policy through `integrations/robodojo/` (5 of 5 episodes, a smoke test). `unified_policy_adapter.py` also serves ACT, but only the toy task of `benchmarks/` used it. |
| `VABAR` | Installed without `ovrtx` (it needs glibc 2.35). Routines ran for `tool_hanging/L1`, `syringe_packing/L1`, `syringe_packing/L2` and `tool_sorting/L1`. No graph ran: the graphs need a VLM key and the gated SAM 3 model. Level 2 of tool hanging, gear meshing and cable insertion ship no routine. |
| `RoboLab` | 9.7 GiB on disk. Needs Isaac Sim and an RTX GPU with 48 GB. |
| Isaac Sim repositories | They need conda or Docker in their own instructions. `isaac-sim/singularity/` has Singularity recipes, but both builds failed (Slurm 25890738: a script error; 25890778: no fakeroot mapping). Isaac Sim has not run here. |
| `uv.lock` in `mujoco_playground` | Unchanged (checked 2026-11-30). The install used `--frozen` and left out the `dev` group. |
