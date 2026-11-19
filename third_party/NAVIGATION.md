# Navigation: From Book to Simulation to Robot

## Overview

This folder holds 27 repositories and the digests of 19 web sources.
The goal is one loop: read a chapter, run the code, train a policy, run it on a real arm.
The three course directories in the repository root are the base. This folder adds current tools on top.

Start with these three documents. This file is the map of all the rest.

| Document | Read it for |
|---|---|
| [TEACHING.md](TEACHING.md) | The learning path: 40 PoRA notebooks, the lessons, the ROS 2 lab, with a progress tool. |
| [SIM2REAL.md](SIM2REAL.md) | The SO-101 pipeline from training to the real arm, stage by stage, with code references. |
| [../fundamentals/closed_loop/README.md](../fundamentals/closed_loop/README.md) | Closed-loop control (PoRA chapter 3) as tested code, on the SO-101 model too. |

| Course directory | Old name | Topic |
|---|---|---|
| `robot_control_mdps` | `hw2_robot_control_mdps` | Robot control and MDPs. |
| `imitation_learning` | `hw3_imitation_learning` | Behavior cloning, DAgger, teleoperation. |
| `reinforcement_learning` | `hw4_reinforcement_learning` | DQN, PPO, SAC. |

| Term | Meaning in this document |
|---|---|
| course root | `repository root` |
| digest | One file in `third_party/_digests/` that explains one repository or the web sources. |
| PoRA | The book "Principles of Robot Autonomy", <https://porabook.com/>. |
| policy | A trained network that maps observations to actions. |
| live viewer | The MuJoCo browser simulator at <https://live.mujoco.org/>. |
| login node | A Maxwell node with internet. Install and download there. |
| compute node | A node that Slurm gives to a job. Assume no internet. |

```mermaid
flowchart LR
    A[Read: PoRA chapter] --> B[Exercise: pora-exercises, gtbook, course directories]
    B --> C[Look: live viewer, menagerie model]
    C --> D[Train: Slurm job, mujoco_playground or reinforcement_learning]
    D --> E[Inspect: TensorBoard, Rerun]
    E --> F[Sim-to-sim check: play the checkpoint]
    F --> G[Real arm: SO-101 deploy, LeRobot data]
    G -->|failures become new data and new randomization| D
```

## Core Architecture

The repositories fall into six groups. Each row links the digest. Read the digest before you open the repository.

| Group | Repository | What it gives | Runs on the cluster |
|---|---|---|---|
| Teaching | [pora-exercises](_digests/pora-exercises.md) | 40 notebooks for PoRA, 15 chapters. Work copy and progress tool: [TEACHING.md](TEACHING.md). | Yes. pixi environment `pora`. All 14 examples pass. |
| Teaching | [robotics](_digests/robotics.md) | The Dellaert and Hutchinson book, 53 notebooks, gtsam. | Yes, CPU. |
| Teaching | [survey-physics-embedded-robot-learning](_digests/survey-physics-embedded-robot-learning.md) | 375 references on physics in robot learning. | Reading only. |
| Teaching | [awesome-robotics-projects](_digests/awesome-robotics-projects.md) | A link list of open robot projects. | Reading only. |
| RL in simulation | [mujoco_playground](_digests/mujoco_playground.md) | GPU MuJoCo Warp, PPO, SO-101, Trossen, G1. Real SO-101 deploy code. | Yes. Installed and tested. |
| RL in simulation | [mjlab-agility](_digests/mjlab-agility.md) | Digit V3 velocity locomotion, ONNX export. | Yes. Installed, smoke run passed, full run submitted. |
| RL in simulation | [xsoma](_digests/xsoma.md) | G1 rough-terrain locomotion in JAX, 15-minute runs. | Yes. Not installed. |
| RL in simulation | [xmimic](_digests/xmimic.md) | G1 whole-body motion tracking in JAX, world model. | Yes. Needs a data download. |
| RL in simulation | [isaaclab-microduck](_digests/isaaclab-microduck.md) | Microduck biped on Isaac Lab with Newton. | Hard. Full Isaac Sim, conda. |
| RL in simulation | [ml-halo](_digests/ml-halo.md) | Apple HALO: perceptive humanoid motion for G1. | Hard. No weights, needs `sudo`. |
| Imitation and VLA | [physical-ai-studio](_digests/physical-ai-studio.md) | Record, train, export, deploy ACT, Pi0.5, SmolVLA. Drivers for SO-101, WidowX AI, reBot B601. | Library: yes, installed, ACT training runs. Studio app: workstation. |
| Imitation and VLA | [RoboLab](_digests/RoboLab.md) | 120 evaluation tasks on Isaac Lab for VLA policies. | Hard. RTX rendering, 48 GB GPU. |
| Imitation and VLA | [RoboDojo](_digests/RoboDojo.md) | Manipulation benchmark with a policy-server protocol. 70 policy adapters in `XPolicyLab`. | Policy server: yes, tested with our SO-101 policy. Simulator: no, Isaac Sim 5.1 needs glibc 2.35. |
| Imitation and VLA | [VABAR](_digests/VABAR.md) | 12 benchmark cells for agentic manipulation on Newton. Scripted routines and Graph-as-Policy graphs. | Yes, without the RTX renderer. Installed. All 6 suites build. Routines and graphs not run. |
| Perception | [VLSplat](_digests/VLSplat.md) | Open-vocabulary 3D segmentation on Gaussian splats. | Yes. 24 GB GPU, gcc-12. |
| Perception | [examples-monorepo](_digests/examples-monorepo.md) | 44 Rerun packages: depth, segmentation, SLAM, hand pose, TensorRT export. | Uncertain. Needs glibc 2.35; the nodes have 2.34. |
| Perception | [splat_analyzer](_digests/splat_analyzer.md) | 3D object boxes in a Gaussian splat from a text prompt. OWLv2, no training. | Yes, in its own venv. Not installed. |
| Data | [trossen-oss](_digests/trossen-oss.md) | Rerun pipeline: MCAP to recordings, query, train. Native pixi. | Yes, CPU. Viewer needs a tunnel. |
| Optimal control | [TinySDP](_digests/TinySDP.md) | ADMM MPC with a semidefinite obstacle constraint. | Yes, CPU. Built and run. |
| Optimal control | [GLASS](_digests/GLASS.md) | CUDA linear-algebra primitives for robot solvers. | Yes. Use CUDA 12 on V100. |
| Optimal control | [MPCGPU](_digests/MPCGPU.md) | GPU nonlinear MPC for an iiwa14 arm. | Not yet. Submodules are empty. |
| ROS | [ros2](_digests/ros2.md) (`ros2_ros2`, `ros2_examples`) | The ROS 2 core: repository map and 23 minimal example packages. Lab with the SO-101 in `integrations/ros2/`. | Yes. pixi environment `ros` (Jazzy). Smoke test passed. |
| ROS | [ros2srrc](_digests/ros2srrc.md) | ROS 2 Humble and MoveIt 2 for ABB, UR, KUKA, AR4. | No. Needs an Ubuntu 22.04 desktop. |
| ROS | [ros_k8s](_digests/ros_k8s.md) | ROS 2 on Kubernetes tutorials. | No. Needs `sudo` and Docker. |
| Assets | `mujoco_menagerie` | Robot models. The playground and the live viewer read them. | Yes. |

The web sources have one digest: [web_sources.md](_digests/web_sources.md).
The GPU assembly tool gpuasm has its own digest: [gpuasm.md](_digests/gpuasm.md).

## Prerequisites

| Item | Value | Source |
|---|---|---|
| Environment tools | `pixi` and `uv` only. No conda, no `sudo`. | Your instruction. |
| pixi on Maxwell | `module load maxwell pixi` | `ligandml/slurms/fragflow.sh` |
| uv on Maxwell | `pixi exec uv`. No `uv` binary is on `PATH`. | Tested 2026-11-12. |
| GPU partitions | `maxgpu` (7 days), `hpcgwgpu` (H200 nodes), `allgpu`. | `sinfo` |
| GPU types to use | A100, L40S, H100, H200. | See the next row. |
| GPU type to avoid | V100. Current PyTorch wheels have no `sm_70` kernels. | Tested: `no kernel image is available`. |
| Slurm logs | `logs/%x_%j.out` | `fragflow.sh` pattern. |
| GPU request | No `--gres` line. Maxwell gives the full node to the job. | `fragflow.sh` pattern. |

The Slurm scripts set `--constraint="A100|L40S|H100|H200"`. This keeps a job off the V100 nodes.
The course pixi environment has the same limit: `torch 2.14.0+cu130` fails on a V100 at the first tensor operation.

## Quickstart

### 1. Look at a robot in the browser

Open the arm of `imitation_learning` and `reinforcement_learning` in the live viewer:

<https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/trs_so_arm100/scene.xml>

Change the path after `model=github:` to open a different public model. The pattern is `OWNER/REPO/BRANCH/PATH.xml`.
The live viewer runs physics only. It cannot run a policy network.
To watch a trained policy, use the playground web viewer in step 4.

### 2. Train a homework agent on the cluster

```bash
cd repository root
sbatch --export=ALL,ALGO=ppo slurms/course_rl.sh
```

`ALGO` is `dqn`, `ppo` or `sac`. The job writes to `reinforcement_learning/logs/$ALGO/`.
The training scripts take no options. Set hyperparameters in `reinforcement_learning/exercises/ex3_ppo_config.py` first.

### 3. Train a GPU-simulation policy on the cluster

The playground environment is installed in `third_party/mujoco_playground/.venv` (6.7 GB).
Run this block only if that directory is missing:

```bash
cd repository root/third_party/mujoco_playground
module load maxwell pixi
pixi exec uv sync --extra rl --frozen --managed-python --python 3.12
```

Submit the cart-pole task, then the SO-101 pick task with five seeds:

```bash
cd repository root
sbatch slurms/playground_rl.sh
sbatch --array=0-4 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
```

Each run writes `model_ITERATION.pt` and TensorBoard files to `/data/dust/user/oezkanay/rslrl_logs/ENV_NAME/seedN_JOBID/`.
The partition `hpcgwgpu` started a test job at once on 2026-11-12. Add `--partition=hpcgwgpu` when `maxgpu` is full.

### 4. Inspect the result

```bash
cd repository root
module load maxwell pixi
pixi run tensorboard --logdir /data/dust/user/oezkanay/rslrl_logs --port 6006
```

Convert the training curves of one run to a Rerun recording. Then open it in the Rerun web viewer:

```bash
cd repository root
RUN=$(ls -d /data/dust/user/oezkanay/rslrl_logs/SO101PickCube/seed0_* | tail -1)
third_party/mujoco_playground/.venv/bin/python tools/tb_to_rrd.py "$RUN"
third_party/mujoco_playground/.venv/bin/rerun "$RUN/training.rrd" --web-viewer
```

The `rerun` command line collects anonymous usage data. `rerun analytics disable` stops it.

Play a checkpoint in the playground web viewer. Set `RUN` to one run directory first:

```bash
RUN=$(ls -d /data/dust/user/oezkanay/rslrl_logs/CartpoleBalance/seed0_* | tail -1)
cd repository root/third_party/mujoco_playground
.venv/bin/python -m mujoco_playground.rl.rsl_rl.play --env=CartpoleBalance --resume_path="$RUN" --port=8080
```

Run the play command on a node with a supported GPU. Forward port 8080 or 6006 with `ssh -L` to your laptop.

### 4b. Check the policy in a second simulator

Training uses MuJoCo Warp on the GPU. This check runs the same policy in plain C MuJoCo on the CPU.
[SIM2REAL.md](SIM2REAL.md), section 10, explains the method and the results of both policies:

```bash
cd repository root
third_party/mujoco_playground/.venv/bin/python tools/sim2sim_eval.py --env SO101PickCube \
    --run /data/dust/user/oezkanay/rslrl_logs/SO101PickCube/seed0_25764966 --episodes 20
```

The script writes `sim2sim_cpp.json` with the success rate into the run directory. It needs no GPU.

### 4c. Train an imitation policy

```bash
cd repository root
sbatch --job-name=act_pusht slurms/physicalai_fit.sh
```

The job trains ACT on `lerobot/pusht` with `physical-ai-studio`, then runs the 50-episode benchmark and an ONNX export.
The run directory is `/data/dust/user/oezkanay/physicalai_runs/JOBNAME_JOBID/`.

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
cd repository root
sbatch --partition=hpcgwgpu --time=0-06:00:00 --export=ALL,ENV_NAME=SO101PickCube slurms/playground_rl.sh
sbatch --partition=hpcgwgpu --time=1-00:00:00 --export=ALL,ENV_NAME=SO101PickCubeVision slurms/playground_rl.sh
```

Serve the live web viewer for the newest state run:

```bash
cd repository root
sbatch --export=ALL,ENV_NAME=SO101PickCube slurms/playground_view.sh
```

The job log prints the `ssh -L` command and the address `http://localhost:8080`.

Record episodes of the wrist-camera policy as Rerun recordings:

```bash
cd repository root
sbatch --export=ALL,MODE=record,NUM_EPISODES=5 slurms/playground_view.sh
```

Open one recording in a browser. Set `FILE` to a `.rrd` file that the job printed:

```bash
FILE=$(find /data/dust/user/oezkanay/rslrl_logs/SO101PickCubeVision -name '*.rrd' | head -1)
repository root/third_party/mujoco_playground/.venv/bin/rerun "$FILE" --web-viewer
```

Browse all recordings in one page with the embedded Rerun web viewer:

```bash
cd repository root
third_party/mujoco_playground/.venv/bin/python tools/serve_recordings.py /data/dust/user/oezkanay/rslrl_logs --port 9100
```

Forward port 9100 with `ssh -L 9100:localhost:9100`. Then open `http://localhost:9100`.
The first start downloads the viewer package (70 MB) from the npm registry to `~/.cache/rerun-web-viewer/`.

| Browser view | Shows | Needs |
|---|---|---|
| [live viewer, SO-101 model](https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/robotstudio_so101/scene.xml) | The arm model and its physics. No policy. | Nothing. |
| Playground web viewer | The trained policy, live and interactive. | A job on a supported GPU and a port forward. |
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
| `slurms/course_rl.sh` | Your own DQN, PPO, SAC from `reinforcement_learning`. | `ALGO` | `reinforcement_learning/logs/$ALGO/` |
| `slurms/playground_rl.sh` | PPO in `mujoco_playground`. | `ENV_NAME`, `SEED`, `OVERRIDES`, `LOG_ROOT`, `EXTRA_ARGS` | `$LOG_ROOT/$ENV_NAME/seed$SEED_$JOBID/` |
| `slurms/mjlab_rl.sh` | PPO for Digit V3 locomotion in `mjlab-agility`. | `TASK`, `NUM_ENVS`, `MAX_ITERATIONS`, `SEED`, `LOG_ROOT`, `EXTRA_ARGS` | `$LOG_ROOT/logs/rsl_rl/digit_velocity_flat/TIMESTAMP/` |
| `slurms/physicalai_fit.sh` | ACT, SmolVLA or Pi0.5 with `physical-ai-studio`. | `CONFIG`, `POLICY`, `MAX_STEPS`, `BENCH_EPISODES`, `EXPORT_BACKEND`, `CKPT_EVERY`, `VIDEO_BACKEND` | `/data/dust/user/oezkanay/physicalai_runs/NAME_JOBID/` |
| `slurms/playground_view.sh` | Nothing. It shows or records a trained policy. | `MODE`, `ENV_NAME`, `RUN`, `PORT`, `NUM_EPISODES` | Web viewer on `PORT`, or `RUN/episodes/*.rrd` |

Both scripts follow `fragflow.sh`: submit from the course root, activate without a re-solve, run a preflight, then start.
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
| 1. Dynamics and control | [modeling-robot-dynamics](https://porabook.com/book/modeling-robot-dynamics/), [open-loop-control](https://porabook.com/book/open-loop-control/), [closed-loop-control](https://porabook.com/book/closed-loop-control/) | AA203 lectures 6 to 12 | `pora-exercises/ch01` to `ch03`, `robot_control_mdps` | Your iLQR swings up the cart-pole. |
| 2. MPC in depth | [closed-loop-control](https://porabook.com/book/closed-loop-control/) | `TinySDP`, `GLASS`, `MPCGPU` digests | `pora-exercises/ch03/exercises/linear_mpc.ipynb`, `TinySDP` `ushape_demo` | Your linear MPC holds its constraints. You explain the `TinySDP` certificate from its paper, not from the book. |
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

Stages 4 and 5 fit your perception background. You can do them fast and spend the time on stages 7, 8 and 10.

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

Run both processes on one node. No GPU is necessary:

```bash
cd repository root
PY=third_party/mujoco_playground/.venv/bin/python
RUN=/data/dust/user/oezkanay/rslrl_logs/SO101PickCube/seed0_25764966
$PY integrations/robodojo/serve_policy.py --run "$RUN" --port 19000 &
$PY integrations/robodojo/so101_client.py --url ws://127.0.0.1:19000 --episodes 20 --out /data/dust/user/oezkanay/eval_result/so101
kill %1
```

The observation uses the RoboDojo single-arm keys plus one extension, `additional_info.policy_obs`.
The extension carries the actor input. The state policy reads the cube position, and RoboDojo has no key for object state.
The action is the raw policy output. The task scales it and adds it to the hover pose. RoboDojo's `joint` mode sends targets in rad.

What RoboDojo gives the pipeline now, without its simulator:

1. One policy interface for RL and imitation policies. The same server drives simulation and the real arm.
2. One metric rule: `success_rate` and a staged `score` for each task.
3. A large bimanual dataset to pretrain ACT or SmolVLA before the SO-101 episodes exist.

The digest has the exact contract, an adapter sketch and both plans. All of its commands are untested.

### Sim-to-real method

```mermaid
flowchart TD
    S1[System identification: measure servo gains, friction, delay] --> S2[Model: update the MJCF]
    S2 --> S3[Train with domain randomization]
    S3 --> S4[Sim-to-sim: play in plain MuJoCo, not in the training simulator]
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

### Robot recommendation

Buy one SO-101 leader and follower pair, two USB cameras, and use your existing workstation GPU for inference.

| Criterion | SO-101 pair | Seeed reBot B601-DM | Trossen WidowX AI |
|---|---|---|---|
| Price | About 230 USD in parts. 250 to 600 USD as a kit. | About 1,200 to 1,300 USD. | Not verified. |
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
Check the price and the repeatability on the Seeed page first. The Seeed blog was not readable from this node.
Do not buy a legged robot now. The G1 repositories need a robot above this budget class.
`isaaclab-microduck` states that its policies are a simulation milestone and do not transfer yet.

| Purchase list | Note |
|---|---|
| SO-101 follower and leader | Buy the assembled kit, or print the parts. Feetech STS3215 servos. |
| 2 USB cameras | One on the wrist, one above the table. |
| Camera with depth (later) | An Intel RealSense opens Isaac ROS Nvblox and FoundationPose. Mount it above the table: consumer depth cameras start at about 0.5 m. |
| Jetson (later) | Only for Isaac ROS on the robot. Not necessary for LeRobot on a workstation. |

## Verification

| Check | Command or evidence | Result on 2026-11-12 |
|---|---|---|
| Repositories present | `ls repository root/third_party` | 22 repositories, `_digests/`, `_web/`. |
| Old paths still work | `ls -l /data/dust/user/oezkanay/src/mujoco_playground` | Symlink into `third_party/`. |
| Digests pass the linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/*.md` | See the linter run. |
| Playground install | `third_party/mujoco_playground/.venv/bin/python -c "import torch, mujoco, warp"` | torch 2.11.0+cu130, mujoco 4.0.1, warp 1.18.0. |
| `SO101PickCube` training | Job 25764966 on an H200 node | 1000 iterations in 20 min. `Metrics/success` 0.997. |
| `tools/tb_to_rrd.py` | Run on the `SO101PickCube` run | 60 tags, 60,000 points, `training.rrd` of 1.5 MB. Not opened in a viewer. |
| Recordings page | Headless browser on the login node | The page, the file list and the viewer Wasm load. Rendering failed: the test browser has no WebGL2. |
| Sim-to-sim | `tools/sim2sim_eval.py`, CPU MuJoCo | State policy: 99 of 100 episodes. Vision policy: 87 of 100. Both on 2026-11-13. |
| PoRA notebooks | `python tools/pora_check.py run --all` on 2026-11-13 | 14 of 14 examples pass. 26 exercises are open, as expected. |
| Closed-loop lesson | `pixi run -e pora fund-test` on 2026-11-13 | 21 tests passed. |
| ROS 2 | `pixi run -e ros ros-smoke` on 2026-11-13 | Passed. The arm reaches the hover pose over ROS topics, error 0.0004 rad. |
| RoboDojo protocol | Policy server and `so101_client.py` on the login node | 5 of 5 episodes, `success_rate` 1.0, 2.1 ms mean inference latency. |
| `physical-ai-studio` | `slurms/physicalai_fit.sh` on an H200 node | Slurm 25766180: 300 ACT steps on `lerobot/pusht`, checkpoint, 3-episode benchmark, ONNX export (134 MB). Success 0 of 3, as expected after 300 steps. |
| `mjlab-agility` | `slurms/mjlab_rl.sh` on an H200 node | Slurm 25766449: 256 worlds, 60 PPO iterations in 3 min 38 s. The job wrote 3 checkpoints and an ONNX file. Mean reward -6.24, as expected after 60 iterations. Full run: Slurm 25768273. |
| `VABAR` | `vabar probe` on an A100 node | 5 of 6 suites passed. `syringe_packing` failed in the probe only; a benchmark variant of it ran 20 steps with `vabar run`. |
| Web viewer | Job 25765345, `curl http://max-hpcgwg001.desy.de:8080/` | HTTP 200 with the trained SO-101 policy. Not opened in a real browser. |
| V100 limit | Cart-pole run on `the cluster login node` | Fails: `no kernel image is available`. |
| Slurm smoke job | `sacct -j 25764774 --format=JobID,State,Elapsed,NodeList` | COMPLETED in 2 min 13 s on an H100 node. `CartpoleBalance`, 200 iterations, mean reward 994.52. |
| `TinySDP` | `ushape_demo`, built out of tree | Ran 41 s, all steps certified. |
| `GLASS` | Examples 07, 11, 16 with CUDA 12.8 on a V100 | Compiled and passed. |

### Open items

| Item | State |
|---|---|
| `slurms/course_rl.sh` | Syntax checked. Not submitted. |
| Seeed reBot blog | HTTP 403. The facts come from search results. |
| ACT on PushT, full run | Slurm 25766181 completed in 1 h 13 min. The success number is not read yet. |
| `SO101PickCubeVision` training | Job 25764967 completed: 3000 iterations in 2 h 38 min, `Metrics/success` 0.953. |
| `MODE=record` of `playground_view.sh` | Not tested. It needs the finished vision run. |
| Off-screen rendering | EGL failed on the login node. Not tested on a compute node. Training does not render. |
| `MPCGPU` | Run `git submodule update --init --recursive` before a build. |
| `RoboDojo` simulator | Not installable here: the nodes have glibc 2.34 and the Isaac Sim 5.1 wheel needs 2.35. A container is the only route. That breaks the pixi and uv rule, thus it needs your decision. |
| `RoboDojo` policy server | Works with our PPO policy through `integrations/robodojo/`. The ACT adapter is not written. |
| `VABAR` | Installed without `ovrtx` (it needs glibc 2.35). No routine or graph was run. The graphs need a VLM key and the gated SAM 3 model. |
| `RoboLab` | 9.7 GB clone. Needs Isaac Sim and an RTX GPU with 48 GB. |
| Isaac Sim repositories | They need conda or Docker in their own instructions. A pixi or uv route is not written yet. |
| `uv.lock` in `mujoco_playground` | Unchanged. The install used `--frozen` and left out the `dev` group. |
