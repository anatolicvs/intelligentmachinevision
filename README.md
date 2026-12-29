# intelligentmachinevision

<p align="center">
  <img src="assets/readme/so100_apple.jpg" alt="Rendered simulation, not a photo: the SO-ARM100 robot arm holds a red apple above a wood block" width="820">
</p>

<p align="center"><sub>
Robot arm: <a href="https://github.com/TheRobotStudio/SO-ARM100">SO-ARM100</a> by The Robot Studio, Apache-2.0.
Model: <a href="https://github.com/google-deepmind/mujoco_menagerie/tree/main/trs_so_arm100">MuJoCo Menagerie</a>, Apache-2.0.
Idea and colors: the <a href="https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd">URDF example</a> of Rerun.
Physics: MuJoCo. Picture: a Blender Cycles render of the last simulation frame, not a photo.
Apple, scene and scripted pick motion: ours. No learned policy moves this arm.
Credits, method and measured grasp: <a href="assets/readme/CREDITS.md"><code>assets/readme/CREDITS.md</code></a>.
</sub></p>

## Overview

This repository is a non-profit, open-source testbed for current robot-learning technologies.
Here I test, analyze and share what I learn from state-of-the-art research and industry tools.
Each topic becomes runnable code: a tested lesson, a measured experiment or an interactive notebook.
The website [intelligentmachinevision.xyz](https://intelligentmachinevision.xyz/) shows the ongoing projects with their models and benchmarks.

The work covers deep reinforcement learning, imitation learning, vision-language-action models and computer vision for manipulation.
The target robot is the SO-101 arm with a wrist camera and an overhead camera.
Each topic follows the same loop: read, exercise, train on a GPU, inspect, and cross-check the policy in CPU MuJoCo.

To run the notebooks and the lessons that need no GPU in your browser, open a [GitHub Codespace](https://codespaces.new/anatolicvs/intelligentmachinevision?quickstart=1).
[`.devcontainer/README.md`](.devcontainer/README.md) lists what it installs.

<p align="center">
  <img src="assets/readme/practice_loop.png" alt="The practice loop: read, exercise, then train on a GPU, inspect and cross-check the policy in CPU MuJoCo inside the simulation box, then the real SO-101 arm as the next step. Failures go back into training as data and randomization." width="920">
</p>

## Measured Results

Each row is a finished experiment. Its folder holds the code, the command and the results file.

| Topic | Result | Folder |
|---|---|---|
| Model serving on several GPUs | One answer of my fine-tuned vision-language model takes about 0.3 s. In a load test with recorded clips, 1 GPU gives 41 answers per second and 4 GPUs give 110. | [`integrations/policy_api/`](integrations/policy_api/README.md) |
| Real-to-sim-to-real | A digital twin of a scene lets a robot practice in simulation. `./start` builds one from 24 rendered pictures, and a simulated robot lifts a tin. It takes two minutes and needs no GPU. | [`real2sim2real/`](real2sim2real/README.md) |
| Robot policy on Kubernetes | With TensorRT, one GPU steers 384 simulated robots in time, and four GPUs steer 1,536. The policy gets a new version from Hugging Face while 64 robots play: 37,262 requests, none lost, and the robots win 65.6 % instead of 34.6 % of the games. | [`integrations/gpu_serving_k8s/`](integrations/gpu_serving_k8s/README.md) |
| Training agent | A language model reads the results of robot trainings and plans the next ones. Its recipes win 74.3 % of new games (mean of 16 searches), and random recipes win 44.3 %. Optuna wins 67.9 %, and this gap can be chance (p = 0.51). One search failed, and a test of each setting shows why. | [`agents/training_agent/`](agents/training_agent/README.md) |
| TensorRT | The image encoder needs 7.7 ms for one picture. PyTorch needs 12.7 ms on the same H200 GPU, also in half precision. | [`integrations/policy_api/edge/`](integrations/policy_api/edge/README.md) |
| Kubernetes: speed | 250 simulated robot picks take 506 s with 1 pod and 13 s with 64 pods. | [`integrations/pipeline_k8s/`](integrations/pipeline_k8s/README.md) |
| Kubernetes: updates | A ROS 2 perception node gets a new version while test images arrive 20 times per second. It loses no image in 5 of 5 updates. | [`integrations/ros_k8s/`](integrations/ros_k8s/README.md) |
| MLflow | Each training gets one record with its curves, its code version and its weights. One command trains it again. | [`integrations/mlflow_tracking/`](integrations/mlflow_tracking/README.md) |
| Generative models on a Slurm cluster | One job trains 26 diffusion policies on 2 GPUs and keeps both 99.6 % busy. They repeat the success rate of the original code in the PushT game: 33.1 % against 33.8 %. With ten times more steps, my policies win 63.6 %, as many as the published one (64.4 %). | [`imitation_learning/diffusion_pusht_rerun/`](imitation_learning/diffusion_pusht_rerun/README.md) |
| Reinforcement learning of a language model | GRPO on 4 GPUs raises the correct answers on 1,319 math questions from 68.4 % to 77.0 %. | [`reinforcement_learning/verl/`](reinforcement_learning/verl/README.md) |

## Core Architecture

| Path | Content |
|---|---|
| `imitation_learning/` | Course part: behavior cloning, DAgger, teleoperation. |
| `reinforcement_learning/` | Course part: DQN, PPO and SAC without an RL library. The exercise files come from the course base (see References). |
| `slurms/` | Slurm scripts for the cluster: RL training, imitation learning, browser views. |
| `fundamentals/` | Lessons from books, courses and papers as tested code. First lesson: closed-loop control, `fundamentals/closed_loop/README.md`. |
| `integrations/robodojo/` | RoboDojo policy server for our policies and an SO-101 MuJoCo client. |
| `integrations/ros2/` | ROS 2 lab: the simulated SO-101 behind ROS topics. |
| `isaac-sim/` | TurtleBot3 Lime lab: 6 tutorials on control, bias-aware EKF fusion, EKF-SLAM, TSDF mapping and PPO. They run on a NumPy twin of the robot, on the CPU. |
| `vla/` | VLA lessons. Tutorials 01 to 06, adapted from `third_party/urdf2vla`, run on the CPU with a NumPy tabletop simulator. Small policies in 8 closed-loop episodes: flow matching over ZeroMQ 6 of 8, ACT 8 of 8. |
| `third_party/` | Upstream repositories as git submodules (including `turtlebot3-lime-isaac-sim` and `urdf2vla`). |

## Prerequisites

| Item | Value |
|---|---|
| Environment tools | [`pixi`](https://pixi.sh) 0.68 or newer, and [`uv`](https://docs.astral.sh/uv/). On a Slurm cluster, give `sbatch` your own partition, for example `sbatch -p gpu --gres=gpu:1 slurms/NAME.sh`. |
| Models and data | `pixi global install huggingface_hub` installs the command `hf`. The models and data sets of this repository need no account. |
| GPU | A100, L40S, H100 or H200. The CUDA 13 PyTorch builds of the pixi environments and of the playground have kernels for `sm_75` to `sm_120` only. A V100 (`sm_70`) cannot run them. |
| Submodules | `git submodule update --init --depth 1 third_party/mujoco_playground` gets one repository. |

Do not get all submodules at once without a reason. `RoboLab` alone takes 9.7 GiB on disk.

## Quickstart

```bash
git clone https://github.com/anatolicvs/intelligentmachinevision.git
cd intelligentmachinevision
git submodule update --init --depth 1 third_party/mujoco_playground third_party/mujoco_menagerie
```

Then follow the Quickstart of [third_party/NAVIGATION.md](third_party/NAVIGATION.md).

## Learning Path

Start at the first step that is new to you. Each step builds on the steps before it.

| Step | What you do | Start here |
|---|---|---|
| Mobile robotics | Write the algorithms of a full course yourself: motion models, filters, mapping, SLAM, scan matching. | [`mobile_robotics/`](mobile_robotics/README.md), then `pixi run --frozen -e pora mr-status` |
| Fundamentals | Read a lesson, run its tests, change one parameter and compare the figures. | [`fundamentals/`](fundamentals/), then `pixi run --frozen -e pora fund-test` |
| Imitation learning | Train behavior cloning and DAgger, then action chunking and vision-language-action policies. | `imitation_learning/`, then [`vla/`](vla/README.md) |
| Toward the real arm | Check a trained policy in CPU MuJoCo, serve it, and drive the simulated arm through ROS 2. | [`integrations/`](integrations/), then `pixi run --frozen -e ros ros-smoke` |

### How to read a formula

The lessons color the key parts of a formula by their role. The colors mean the same in every document and every notebook.

| Color | Role of the part |
|---|---|
| $`\textcolor{#3078db}{\textbf{blue}}`$ | state: what the robot estimates or controls |
| $`\textcolor{#bd601c}{\textbf{orange}}`$ | uncertainty: variance, noise, error |
| $`\textcolor{#168874}{\textbf{green}}`$ | data: measurement, reward, sample |
| $`\textcolor{#c05192}{\textbf{pink}}`$ | weight: gain, step size, probability |
| $`\textcolor{#7d6cc4}{\textbf{purple}}`$ | model: discount, horizon, matrix, threshold |

A legend under each colored formula names each colored part and says what it does.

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

Copyright 2026 Aytac Oezkan

The [Apache License 2.0](LICENSE) covers the original work in this repository.
Third-party material keeps its own terms. [NOTICE](NOTICE) lists each exception, for example the git submodules under `third_party/`.
