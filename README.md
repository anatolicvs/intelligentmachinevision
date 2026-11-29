# intelligentmachinevision

<p align="center">
  <img src="assets/readme/so100_apple.jpg" alt="The SO-ARM100 robot arm holds a red apple in its gripper, above a wood block" width="820">
</p>

<p align="center"><sub>
Robot arm: <a href="https://github.com/TheRobotStudio/SO-ARM100">SO-ARM100</a> by The Robot Studio, Apache-2.0.
Model: <a href="https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100">MuJoCo Menagerie</a>, Apache-2.0.
Idea and colors: the <a href="https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd">URDF example</a> of Rerun.
Physics: MuJoCo. Picture: Blender Cycles. Apple, scene and pick motion: ours.
Credits, method and measured grasp: <a href="assets/readme/CREDITS.md"><code>assets/readme/CREDITS.md</code></a>.
</sub></p>

## Overview

This repository is a practice loop for robot learning.
The loop is: read, simulate, train, check in a second simulator, run on a real arm.
The target robot is the SO-101 arm with a wrist camera and an overhead camera.
The work covers deep reinforcement learning, imitation learning and computer vision for manipulation.

```mermaid
flowchart LR
    A[Read: Principles of Robot Autonomy] --> B[Exercise: course directories, notebooks]
    B --> C[Train: PPO on GPU simulation, ACT on demonstrations]
    C --> D[Inspect: TensorBoard, Rerun, browser viewers]
    D --> E[Sim-to-sim: the policy in plain MuJoCo]
    E --> F[Real SO-101 arm]
    F -->|failures become data and randomization| C
```

## Core Architecture

| Path | Content |
|---|---|
| `robot_control_mdps/` | Course part: robot control, kinematics, MDPs. |
| `imitation_learning/` | Course part: behavior cloning, DAgger, teleoperation. |
| `reinforcement_learning/` | Course part: DQN, PPO, SAC, written by hand. |
| `slurms/` | Slurm scripts for the cluster: RL training, imitation learning, browser views. |
| `tools/` | Sim-to-sim evaluation, TensorBoard to Rerun converter, recordings page, PoRA notebook checker. |
| `fundamentals/` | Book chapters as tested code. First lesson: closed-loop control, `fundamentals/closed_loop/README.md`. |
| `pora_work/` | Your work copy of the PoRA exercise notebooks, with `STATUS.md`. |
| `integrations/robodojo/` | RoboDojo policy server for our policies and an SO-101 MuJoCo client. |
| `integrations/ros2/` | ROS 2 lab: the simulated SO-101 behind ROS topics. |
| `isaac-sim/` | Isaac Sim 6.2 lab with the TurtleBot3 Lime. Topics: transferred control, bias-aware EKF sensor fusion, SLAM and TSDF mapping. Tutorials in `reinforcement_learning/`: PPO, SAC, DQN. Tools: Singularity containers, Slurm jobs, macOS remote viewers. |
| `vla/` | URDF-to-VLA lab from `third_party/urdf2vla`: a runnable curriculum in 6 parts. It connects `robot_control_mdps/`, `isaac-sim/` and `imitation_learning/` to LeRobot v2.1. Training: GR00T N1.7 flow matching and ACT. Checks: offline `release_check`, closed-loop evaluation through ZeroMQ. Tools: Singularity containers, GPU-first Slurm scripts, macOS viewers (Rerun, Viser, WebRTC). |
| `third_party/` | Upstream repositories as git submodules (including `turtlebot3-lime-isaac-sim` and `urdf2vla`). |
| `sim/` | Private interview preparation material. |

## Prerequisites

| Item | Value |
|---|---|
| Environment tools | `pixi` and `uv`. On the Maxwell cluster: `module load maxwell pixi`. |
| GPU | A100, L40S, H100 or H200. V100 nodes cannot run the current PyTorch wheels. |
| Submodules | `git submodule update --init --depth 1 third_party/mujoco_playground` gets one repository. |

Do not get all submodules at once without a reason. `RoboLab` is 9.7 GB.

## Quickstart

```bash
git clone git@github.com:anatolicvs/intelligentmachinevision.git
cd intelligentmachinevision
git submodule update --init --depth 1 third_party/mujoco_playground third_party/mujoco_menagerie
```

Then follow the Quickstart of [third_party/NAVIGATION.md](third_party/NAVIGATION.md).

## Verification

| Result | Evidence |
|---|---|
| SO-101 pick-cube policy, PPO, 1000 iterations | Success metric 0.997 in the training simulator. |
| The same policy in plain CPU MuJoCo | 3 of 3 episodes succeeded (`tools/sim2sim_eval.py`). |
| The same policy behind the RoboDojo policy protocol | 5 of 5 episodes, 2.1 ms inference latency (`integrations/robodojo/`). |
| Browser view of the trained policy | The web viewer answered from the cluster node. |
| openpi `pi05_libero` on the LIBERO benchmark, 2,000 trials | 1,933 successes: 96.65 % (95.8 % to 97.4 %). The published 96.85 % is not distinguishable (`vla/libero_eval/`). |

The full list of checks and open items is in the Verification section of the guide.

## References

The complete reference list is in [third_party/REFERENCES.md](third_party/REFERENCES.md).

| Group | Main sources |
|---|---|
| Course base | [mees-robot-learning-course/ethz-course-2026](https://github.com/mees-robot-learning-course/ethz-course-2026) |
| Books | [Principles of Robot Autonomy](https://porabook.com/book/), [Introduction to Robotics and Perception](https://www.roboticsbook.org) |
| Simulation and RL | [mujoco_playground](https://github.com/google-deepmind/mujoco_playground), [mujoco_menagerie](https://github.com/google-deepmind/mujoco_menagerie), [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) |
| Imitation learning and evaluation | [physical-ai-studio](https://github.com/open-edge-platform/physical-ai-studio), [urdf2vla](https://github.com/momoiorg-repository/urdf2vla), [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo), [RoboLab](https://github.com/NVlabs/RoboLab), [VABAR](https://github.com/BerkeleyAutomation/VABAR) |
| VLA research | [State of VLA Research at ICLR 2026](https://mbreuss.github.io/blog_post_iclr_26_vla.html), [openpi](https://github.com/Physical-Intelligence/openpi), [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) |
| Data and visualization | [Rerun](https://rerun.io/learn/what-is-rerun), [trossen-oss](https://github.com/rerun-io/trossen-oss), [examples-monorepo](https://github.com/rerun-io/examples-monorepo), [MuJoCo live viewer](https://live.mujoco.org/) |
| Optimal control | [TinySDP](https://github.com/A2R-Lab/TinySDP), [GLASS](https://github.com/A2R-Lab/GLASS), [MPCGPU](https://github.com/A2R-Lab/MPCGPU), [arXiv 2610.29187](https://arxiv.org/abs/2610.29187) |
