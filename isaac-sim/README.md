# TurtleBot3 Lime lab (`isaac-sim/`)

## Overview

Six tutorials apply methods of this repository to one robot, the TurtleBot3 Lime. It has a base with two driven wheels, a 6-DoF arm and a gripper. The data of the robot and of the room `lime_room` come from the submodule [`third_party/turtlebot3-lime-isaac-sim`](https://github.com/an-robotics/turtlebot3-lime-isaac-sim/tree/15eb2f6abe7946cb8f9ec387d403e49c1b228ae6).

There are two simulators with the same interface:

- `twin` is a simplified NumPy model on the CPU. All results on this page come from it.
- `isaac` is Isaac Sim 6.2 in a Singularity container, on a GPU with RT cores.

<p align="center">
  <img src="assets/flow_isaac-dual-backend.png" alt="Four sets of methods go into the package lime_lab: PID, flat tracking and LQR of fundamentals/closed_loop, the EKF and EKF-SLAM of the PoRA chapters 12 to 15, TSDF and ESDF of fundamentals/tsdf_mapping, and PPO, SAC and DQN of reinforcement_learning. lime_lab holds the data of the robot and the room and has two simulators with the same interface. The twin is a NumPy model on the CPU. The other one is Isaac Sim 6.2 in a Singularity container on a GPU with RT cores. Both write recordings for Rerun. Isaac Sim can also publish ROS 2 topics for RViz2 and Foxglove." width="760">
</p>

*Read from left to right. Both simulators have the same interface. The dashed arrow is an option of the Isaac Sim backend.*

| # | Script | Methods | Result on the twin |
|---|---|---|---|
| 01 | [`01_lime_physics_and_control.py`](tutorials/01_lime_physics_and_control.py) | PID, flat tracking and LQR of [`fundamentals/closed_loop/`](../fundamentals/closed_loop/README.md) | Error at the goal with noisy speed commands: open loop 2.34 m, flat tracking 0.52 m, LQR 0.004 m |
| 02 | [`02_sensor_fusion_ekf.py`](tutorials/02_sensor_fusion_ekf.py) | EKF with states for the sensor biases (PoRA chapters 12 and 15) | Position RMSE: odometry 0.268 m, EKF without bias states 0.022 m, EKF with bias states 0.006 m |
| 03 | [`03_lidar_slam_and_tsdf_map.py`](tutorials/03_lidar_slam_and_tsdf_map.py) | Occupancy grid, EKF-SLAM (PoRA chapter 14), TSDF and ESDF of [`fundamentals/tsdf_mapping/`](../fundamentals/tsdf_mapping/README.md) | LiDAR hits on a wall: 82.3 % in raw scans, 100 % in corrected scans. Mean landmark error of EKF-SLAM: 0.063 m |
| 04 | [`04_rl_navigation_ppo_sac.py`](tutorials/04_rl_navigation_ppo_sac.py) | PPO, SAC and DQN of `reinforcement_learning/` | PPO after 10,240 steps, 8 test episodes: 7 goals with the EKF pose, 2 goals with odometry |
| 05 | [`05_rl_arm_reaching_ppo_sac.py`](tutorials/05_rl_arm_reaching_ppo_sac.py) | PPO and SAC for the arm, and two IK solvers | Mean position error: PPO 19.9 cm after 10,240 steps, `dls_ik` 0.08 mm on the kinematic model |
| 06 | [`06_full_autonomy_fusion_rl.py`](tutorials/06_full_autonomy_fusion_rl.py) | EKF pose, IK, quintic joint profiles, occupancy grid | 8 of 8 stages, 0.08 m from the parking goal. Mean position error: EKF 0.005 m, odometry 0.83 m |

The results are the output of `--test` with the default seeds (2026-12-23). Read them with these points in mind:

- Tutorial 03: Isaac Sim writes `-1.0` for a beam without return. A mapper that reads it as a range gets a phantom point. The point is 1 m away, on the opposite side of the beam. The map of the whole tour hides most of this effect. Its precision is 98.5 % with raw scans and 100 % with corrected scans.
- Tutorial 04: the test episodes have larger sensor errors than the training episodes.
- Tutorial 06: the script runs a fixed list of stages, without a learned policy. The twin does not move the banana. The run checks the motions of the robot, not the grasp.

## Core Architecture

| File in `lime_lab/` | Role |
|---|---|
| [`constants.py`](lime_lab/constants.py) | Geometry, limits and sensor values of the robot, and the layout of the room |
| [`kinematics.py`](lime_lab/kinematics.py) | Wheel speeds, forward kinematics of the arm, two IK solvers, joint profiles |
| [`control.py`](lime_lab/control.py) | Flat tracking, LQR, and the drive to a waypoint |
| [`sensor_fusion.py`](lime_lab/sensor_fusion.py) | EKF with bias states, EKF-SLAM, NEES |
| [`mapping.py`](lime_lab/mapping.py) | Occupancy grid, map score, TSDF and ESDF |
| [`sim_backend.py`](lime_lab/sim_backend.py) | The two simulators and `make_backend` |
| [`rl_envs.py`](lime_lab/rl_envs.py), [`rl_bridge.py`](lime_lab/rl_bridge.py) | Gymnasium environments, and the training loops for PPO, SAC and DQN |
| [`rerun_logger.py`](lime_lab/rerun_logger.py) | Records an episode as `.npz` and converts it to a Rerun file |

Both simulators have the methods `reset` and `step`. Inside they differ:

| Point | `twin` | `isaac` |
|---|---|---|
| Base | Unicycle with a lag of 0.06 s | PhysX with the tuned robot model of the submodule |
| Arm | Six independent joints with PID control and a gravity load | PhysX joint drives |
| LiDAR | Ray casting against the boxes of the room | The same ray casting |
| Odometry, IMU, landmarks | The true state plus noise | The true state plus noise |
| Depth images | Ray casting (`render_depth`) | Not in the observation |
| Collision flag | Set at walls and obstacles | Always false |
| ROS 2 | None | `enable_ros2=True` publishes the simulated camera, LiDAR and IMU |

## Prerequisites

| Item | Needed for | Detail |
|---|---|---|
| Submodule | All tutorials | `git submodule update --init third_party/turtlebot3-lime-isaac-sim` |
| pixi | The twin | The default environment of the repository |
| `rerun-sdk` | Rerun files | For example in `third_party/mujoco_playground/.venv` |
| Singularity and a GPU with RT cores | Isaac Sim | See [Containers and Slurm](#containers-and-slurm) |

If your copy of the repository has no folder `reinforcement_learning/exercises/`, build it once, from the repository root.
The command fetches the files from the repository of the course and fills in our lines:

```bash
python -c "from reinforcement_learning.kaggle.course_fill import build_lab; build_lab('rl_lab')"
export PYTHONPATH=$PWD/rl_lab/reinforcement_learning
```

## Quickstart

Run the tests and the tutorials from the repository root:

```bash
pixi run pytest -q isaac-sim/tests
pixi run python isaac-sim/tutorials/01_lime_physics_and_control.py --test
pixi run python isaac-sim/tutorials/02_sensor_fusion_ekf.py --test
pixi run python isaac-sim/tutorials/03_lidar_slam_and_tsdf_map.py --test
pixi run python isaac-sim/tutorials/04_rl_navigation_ppo_sac.py --algo ppo --compare-fusion --test
pixi run python isaac-sim/tutorials/05_rl_arm_reaching_ppo_sac.py --algo ppo --test
pixi run python isaac-sim/tutorials/06_full_autonomy_fusion_rl.py --test
```

Each tutorial writes a figure, an episode (`.npz`) and a summary (`.json`) to `isaac-sim/outputs/tutorialNN/`.

Convert the episodes and look at them in a browser, at `http://localhost:9100`:

```bash
PY=third_party/mujoco_playground/.venv/bin/python
$PY isaac-sim/tools/export_rerun.py isaac-sim/outputs
$PY shared/serve_recordings.py isaac-sim/outputs --port 9100
```

## API/Interface

```python
import sys

sys.path.insert(0, "isaac-sim")
from lime_lab.sim_backend import make_backend

sim = make_backend("twin", seed=0)
obs = sim.reset(pose=(0.0, 0.0, 0.0))
for _ in range(60):  # 60 steps of 1/60 s
    obs = sim.step(v_cmd=0.2, w_cmd=0.0)
print(obs.true_pose, obs.odom_pose)
```

| Option | Tutorials | Meaning |
|---|---|---|
| `--backend auto`, `twin` or `isaac` | All | `auto` takes Isaac Sim if it is installed, else the twin. Tutorials 04 and 05 start with `twin`. |
| `--test` | All | Prints the checks. The exit code is 1 if a check fails. |
| `--out DIR` | All | Output folder |
| `--algo ppo`, `sac` or `dqn` | 04, 05 | RL method. Tutorial 05 has no `dqn`. |
| `--obs-source truth`, `ekf_fused` or `raw_odom` | 04 | Source of the pose in the observation |
| `--compare-fusion` | 04 | Tests the trained policy with all three sources |
| `--iters N` | 04, 05 | Length of the training |

### Containers and Slurm

The wheels of Isaac Sim 6.2 need glibc 2.35 or newer. The container has Ubuntu 24.04, so the host can be older.

| Image | Definition | Content |
|---|---|---|
| `isaac_sim_62.sif` | [`isaac_sim_62.def`](singularity/isaac_sim_62.def) | Ubuntu 24.04, Python 3.12, Isaac Sim 6.2 |
| `ros2_jazzy_lime.sif` | [`ros2_jazzy_lime.def`](singularity/ros2_jazzy_lime.def) | ROS 2 Jazzy, Nav2, MoveIt 2, slam_toolbox, YOLO, Foxglove bridge, noVNC |

Before you build:

1. Read the NVIDIA license of Isaac Sim. The image sets `OMNI_KIT_ACCEPT_EULA=YES`, which accepts it.
2. Make sure that your account has a range of subordinate user ids (`/etc/subuid`). `singularity build --fakeroot` needs it.
3. Plan the disk space. The [upstream setup page](https://github.com/an-robotics/turtlebot3-lime-isaac-sim/blob/15eb2f6abe7946cb8f9ec387d403e49c1b228ae6/docs/tutorials/00-setup.md) gives 24 GB for Isaac Sim and 9 GB for the ROS image.

```bash
bash isaac-sim/singularity/build_containers.sh all   # on a node with internet access, output in ~/containers
isaac-sim/singularity/run_ros.sh build               # compiles the ROS 2 packages of the submodule
```

Submit the longer runs as Slurm jobs:

```bash
# PPO on the twin, five seeds
sbatch --array=0-4 --export=ALL,TASK=nav,ALGO=ppo,OBS_SOURCE=ekf_fused,ITERS=100 slurms/isaac_lime_rl.sh
# Tutorial 06 in Isaac Sim
sbatch --export=ALL,TUTORIAL=isaac-sim/tutorials/06_full_autonomy_fusion_rl.py,BACKEND=isaac slurms/isaac_lime_sim.sh
# Upstream tutorial 14 (SLAM) in Isaac Sim, with the ROS 2 container on the same node
sbatch --export=ALL,TUTORIAL=third_party/turtlebot3-lime-isaac-sim/isaac/14_slam.py,BACKEND=isaac,WITH_ROS=1,ROS_CMD="ros2 launch lime_isaac_bringup slam.launch.py rviz:=false" slurms/isaac_lime_sim.sh
```

Isaac Sim needs a GPU with RT cores, for example an L40S. For training on the twin, a GPU with compute capability 8.0 or higher is enough: PyTorch uses the GPU, and the twin stays on the CPU.

### View a run from your own computer

Set `MODE` for `slurms/isaac_lime_view.sh`. The job log prints the name of the node.

| `MODE` | Shows | Connection |
|---|---|---|
| `rerun` | Recorded episodes | SSH tunnel, then `http://localhost:9100` |
| `novnc` | RViz2 | SSH tunnel, then `http://localhost:6080/vnc.html`. The page asks for the password of the job. |
| `foxglove` | ROS 2 topics | SSH tunnel, then `ws://localhost:8765` in Foxglove |
| `webrtc` | The window of Isaac Sim | [WebRTC client of NVIDIA](https://docs.isaacsim.omniverse.nvidia.com/6.2.0/installation/manual_livestream_clients.html), TCP port 49100 and UDP port 47998. An SSH tunnel does not forward UDP: your computer must reach the node directly. |

```bash
# On the cluster. "rerun" needs no GPU, so it can run on a CPU node.
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
sbatch --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=isaac-sim/outputs slurms/isaac_lime_view.sh
# On your own computer, with the node name of the job log:
isaac-sim/tools/macos_tunnel.sh gpu-node-1 rerun
```

#### Password of the `novnc` desktop

Every user who can reach the node can open the page, so a password protects the desktop.
Each job makes a new random password and prints it in its log. The script closes this log for other users.

The password does not guard the X display on the node: another user of the same node can open it.
If your cluster shares nodes between users, add `--exclusive` to the `sbatch` command.

```bash
# On the cluster: start the desktop.
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
sbatch --export=ALL,MODE=novnc slurms/isaac_lime_view.sh
# When the job runs: show the SSH command, the address and the password.
grep -h '\[isaac_lime_view\]' "${IMV_LOGS:-logs}"/isaac_lime_view_*.out
```

1. Run the SSH command of the log on your own computer.
2. Open the address in your browser.
3. Select "Connect".
4. Enter the password of the log.

## Verification

`pixi run pytest -q isaac-sim/tests` prints `14 passed` (2026-12-24, CPU). The tests use the twin.

The twin has these limits:

- It is not calibrated with a real robot. The arm inertia, the gravity load and the formula for the base tilt are estimates.
- The landmarks have known ids, and no wall hides them. The EKF errors above are therefore a best case.
- Tutorial 03 builds its maps at the true pose.
