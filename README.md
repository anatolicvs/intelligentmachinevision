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

> [!NOTE]
> This repository is under construction.
> Its primary purpose is to share my robot-learning experience in interactive form at [intelligentmachinevision.xyz](https://intelligentmachinevision.xyz/).

This repository is a non-profit, open-source testbed for current robot-learning technologies.
It is also a practice loop for robot learning.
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
| Environment tools | [`pixi`](https://pixi.sh) and [`uv`](https://docs.astral.sh/uv/). On a Slurm cluster, put module commands and partitions into a site file: [`tools/site.example.sh`](tools/site.example.sh). |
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

## Learning Path

Start at step 1, or at the first step that is new to you. Each step builds on the steps before it.

| Step | What you do | Start here |
|---|---|---|
| 1. Math | Drag the numbers of the core formulas and watch a plot answer: Gaussians, Bayes' rule, Kalman filter, LQR, PPO. | [`interactive_math/`](interactive_math/) |
| 2. Mobile robotics | Write the algorithms of a full course yourself: motion models, filters, mapping, SLAM, scan matching. | [`mobile_robotics/`](mobile_robotics/README.md), then `pixi run --frozen -e pora mr-status` |
| 3. Fundamentals | Read a lesson, run its tests, change one parameter and compare the figures. | [`fundamentals/`](fundamentals/), then `pixi run --frozen -e pora fund-test` |
| 4. Book exercises | Fill the exercise blocks of the notebooks of the book "Principles of Robot Autonomy". | [`pora_work/`](pora_work/README.md), then `pixi run --frozen -e pora pora-status` |
| 5. Reinforcement learning | Write DQN, PPO and SAC yourself, then train them in simulation. | [`reinforcement_learning/`](reinforcement_learning/README.md), then `pixi run --frozen rl-smoke-a` |
| 6. Imitation learning | Train behavior cloning and DAgger, then action chunking and vision-language-action policies. | [`imitation_learning/`](imitation_learning/README.md), then [`vla/`](vla/README.md) |
| 7. Toward the real arm | Check a trained policy in a second simulator, serve it, and drive the simulated arm through ROS 2. | [`integrations/`](integrations/), then `pixi run --frozen -e ros ros-smoke` |

### How to read a formula

The lessons color each part of a formula by its role. The colors mean the same in every document and every notebook.

| Color | Role of the part |
|---|---|
| $`\textcolor{#3078db}{\textbf{blue}}`$ | state: what the robot estimates or controls |
| $`\textcolor{#bd601c}{\textbf{orange}}`$ | uncertainty: variance, noise, error |
| $`\textcolor{#168874}{\textbf{green}}`$ | data: measurement, reward, sample |
| $`\textcolor{#c05192}{\textbf{pink}}`$ | weight: gain, step size, probability |
| $`\textcolor{#7d6cc4}{\textbf{purple}}`$ | model: discount, horizon, matrix, threshold |

A legend under each formula names each colored part and says what it does. The rules are in [`tools/formula_style.md`](tools/formula_style.md).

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

## License

The [Apache License 2.0](LICENSE) covers the original work in this repository.
Third-party material keeps its own terms. [NOTICE](NOTICE) lists each exception: the course base files, the PoRA exercise copies, `sim/`, the paper PDFs and the git submodules.
