# ros2srrc

## Overview

`ros2srrc` means "ROS 2 Sim-to-Real Robot Control".
The IFRA Group at Cranfield University made it (authors: Mikel Bueno Viso, Seemal Asif, Phil Webb).
Upstream URL: `https://github.com/IFRA-Cranfield/ros2srrc.git`. The checked-out branch is `humble`.
License: Apache-2.0 (`LICENSE.md`).
The repo gives one set of launch files for many industrial arms.
The same `/Move` and `/Robmove` actions control the Gazebo robot and the real robot.

## Core Architecture

```mermaid
flowchart TD
    CFG[packages/ros2srrc_ROBOT/config/configurations.yaml] --> L{ros2srrc_launch}
    R[ros2srrc_robots: URDF, meshes, controllers] --> L
    EE[ros2srrc_endeffectors: gripper URDF, controllers] --> L
    L -->|simulation.launch.py| GZ[Gazebo Classic + ros2_control]
    L -->|moveit2.launch.py| MV[Gazebo Classic + MoveIt 2 + RViz]
    L -->|bringup_abb / bringup_ur| REAL[Real ABB or UR driver + MoveIt 2 + RViz]
    MV --> EX[ros2srrc_execution: /Move, /Robmove action servers, /Robpose topic]
    REAL --> EX
    P[programs/NAME.yaml] --> EP[ExecuteProgram.py]
    EP --> EX
    D[ros2srrc_data: action and msg types] --> EX
```

| Directory | Role |
|---|---|
| `ros2srrc_robots/` | Per robot: `urdf/`, `meshes/`, `config/` (controllers, joint limits). 15 robots. |
| `ros2srrc_endeffectors/` | 8 end-effectors: URDF, meshes, controller config. |
| `packages/` | 15 thin packages `ros2srrc_ROBOT`. Each holds `config/configurations.yaml` and cell URDF files. |
| `ros2srrc_launch/` | `gazebo/simulation.launch.py`, `moveit2/moveit2.launch.py`, `bringup/bringup_abb.launch.py`, `bringup/bringup_ur.launch.py`. |
| `ros2srrc_moveit/` | One `.srdf` per robot and gripper pair. One shared `ros2srrc.rviz`. |
| `ros2srrc_execution/` | C++ action servers (`move.cpp`, `robmove.cpp`, `robpose.cpp`). Python tools. Demo programs in `programs/`. |
| `ros2srrc_data/` | Custom `action/` and `msg/` definitions. |
| `ros2srrc_gazebo/` | Two worlds: `empty.world`, `ros2srrc_gazebo.world`. |
| `multi-arm/` | Dual-arm launch files (`ros2srrc_multiarm`) and 3 example cells (`ros2srrc_ma_examples`). |
| `include/` | `move_group_interface_improved.h`, a patched MoveIt 2 header. |
| `instructions/` | 4 guides: installation, launch, robot operation, program execution. |

## Key Facts

| Item | Value | Source |
|---|---|---|
| ROS 2 distribution | Humble, on Ubuntu 22.04. | `instructions/Installation.md` |
| Simulator | Gazebo Classic, with `gazebo_ros2_control` pinned to 0.4.6. | `instructions/Installation.md` |
| Motion planning | MoveIt 2 (binary `ros-humble-moveit`). | `instructions/Installation.md` |
| Supported robots | ABB IRB-120, IRB-1200, IRB-1600, IRB-6640. Annin Robotics AR4. Universal Robots UR3, UR3e, UR5, UR5e, UR10, UR10e, UR16e, UR20. KUKA LBR-iiwa. Staubli RX-160. | `README.md` |
| Supported end-effectors | Schunk EGP-64, Zimmer GPP5010NC, Robotiq HandE, Robotiq 2f-85, Robotiq 2f-140, AR4 gripper, two custom vacuum grippers. | `README.md` |
| Real-robot launch files | ABB and UR only. | `ros2srrc_launch/bringup/` |
| Dependencies (apt) | `ros-humble-moveit`, `ros-humble-ros2-control`, `ros-humble-ros2-controllers`, `ros-humble-gripper-controllers`, `gazebo`, `ros-humble-gazebo-ros-pkgs`, `ros-humble-xacro`, `ros-humble-rmw-cyclonedds-cpp`, `ros-humble-ur`. | `instructions/Installation.md` |
| Dependencies (source) | `abb_ros2`, `IFRA_LinkAttacher`, `IFRA_ObjectPose`, `IFRA_LinkPose`, `ros2_RobotiqGripper`. | `instructions/Installation.md` |
| RMW | CycloneDDS: `export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. | `instructions/Installation.md` |
| GPU need | Not found in repo. | - |
| Robot prices | Not found in repo. | - |

## Quickstart

All commands come from `instructions/Installation.md` unless a step names another file.
Prerequisite: Ubuntu 22.04 with ROS 2 Humble and a `~/dev_ws` workspace.

1. Install MoveIt 2 and the control packages.

```sh
sudo apt install ros-humble-moveit
sudo apt install ros-dev-tools ros-humble-xacro
sudo apt install ros-humble-ros2-control ros-humble-ros2-controllers ros-humble-gripper-controllers
sudo apt install gazebo ros-humble-gazebo-ros-pkgs
sudo apt install ros-humble-rmw-cyclonedds-cpp
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

2. Copy `include/move_group_interface_improved.h` into `/opt/ros/humble/include/moveit/move_group_interface`. Source: `include/README.md`.
3. Build `gazebo_ros2_control` 0.4.6 from source.

```sh
cd ~/dev_ws/src
git clone https://github.com/ros-controls/gazebo_ros2_control.git
cd gazebo_ros2_control
git reset --hard 9a3736c
cd ~/dev_ws
colcon build
```

4. Install the robot drivers.

```sh
mkdir -p ~/dev_ws/src/ABBDriver
cd ~/dev_ws/src/ABBDriver
git clone https://github.com/PickNikRobotics/abb_ros2.git -b rolling
sudo rosdep init
rosdep update
vcs import < abb_ros2/abb.repos
rosdep install -r --from-paths . --ignore-src --rosdistro $ROS_DISTRO -y
sudo apt-get install ros-humble-ur
```

5. Clone the IFRA packages and `ros2srrc`. Then build.

```sh
cd ~/dev_ws/src
git clone https://github.com/IFRA-Cranfield/IFRA_LinkAttacher.git
git clone https://github.com/IFRA-Cranfield/IFRA_ObjectPose.git
git clone https://github.com/IFRA-Cranfield/IFRA_LinkPose.git
git clone https://github.com/IFRA-Cranfield/ros2_RobotiqGripper.git
git clone https://github.com/IFRA-Cranfield/ros2srrc
cd ~/dev_ws
colcon build
```

6. Launch a Gazebo simulation. Source: `instructions/ROS2EnvironmentLaunch.md`.

```sh
ros2 launch ros2srrc_launch simulation.launch.py package:=ros2srrc_irb120 config:=irb120_1
```

7. Launch Gazebo with MoveIt 2 and RViz. Source: launch syntax from `instructions/ROS2EnvironmentLaunch.md`, config ID from `packages/README.md`.

```sh
ros2 launch ros2srrc_launch moveit2.launch.py package:=ros2srrc_ar4 config:=ar4_2
```

8. Send a joint move. Source: `instructions/RobotOperation.md`.

```sh
ros2 action send_goal -f /Move ros2srrc_data/action/Move "{action: 'MoveJ', movej: {joint1: 0.00, joint2: 0.00, joint3: 0.00, joint4: 0.00, joint5: 0.00, joint6: 0.00}, speed: 1.0}"
ros2 topic echo /Robpose
```

9. Run a demo program. Source: command syntax from `instructions/ProgramExecution.md`, program file `ros2srrc_execution/programs/ar4_demo.yaml`.

```sh
ros2 run ros2srrc_execution ExecuteProgram.py package:="ros2srrc_execution" program:="ar4_demo"
```

10. Connect a real UR3. Source: `instructions/ROS2EnvironmentLaunch.md` (see the launch-name risk below).

```sh
ros2 launch ros2srrc_launch bringup.launch.py package:=ros2srrc_ur3 config:=ur3_3 robot_ip:=0.0.0.0
```

## How to Use It for Learning

| Order | Part | What it teaches | Where it runs |
|---|---|---|---|
| 1 | `packages/README.md`, one `configurations.yaml` | How one config ID selects robot, gripper and URDF. | Any machine. Reading only. |
| 2 | `ros2srrc_robots/ur3/` or `ros2srrc_robots/ar4/` | URDF, xacro, `ros2_control` controller files. | Any machine. Reading only. |
| 3 | `simulation.launch.py` | Gazebo spawn, joint state broadcaster, joint trajectory controller. | Desktop with Ubuntu 22.04. |
| 4 | `moveit2.launch.py` and the `/Move` actions | MoveJ, MoveL, MoveR, MoveROT, MoveRP, MoveG. Joint space against Cartesian space. | Desktop. The launch file starts RViz. |
| 5 | `ExecuteProgram.py` and `programs/*.yaml` | Pick-and-place sequences as data. | Desktop. |
| 6 | `ros2srrc_execution/src/*.cpp` | MoveIt 2 `MoveGroupInterface` in C++ action servers. | Any machine. Reading only. |
| 7 | `bringup_ur.launch.py`, `bringup_abb.launch.py` | The same actions on a real arm. | Real UR or ABB robot. |
| 8 | `multi-arm/README.md` | Two arms, one `ros2_control` setup, namespaced `move_group`. | Desktop. |

| Target | Result |
|---|---|
| Slurm GPU cluster (headless, no root) | The install uses `sudo apt` and a root-owned header copy. The repo gives no container, conda or pixi path. |
| Desktop with Ubuntu 22.04 | All simulation steps run here. |
| Low-cost real robot | The Annin Robotics AR4 is the only hobby-class arm in the list. The repo has no bringup launch file for it. |

This repo teaches classical manipulation control with MoveIt 2. It contains no RL and no perception code.

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The docs call `bringup.launch.py`. The directory holds `bringup_abb.launch.py` and `bringup_ur.launch.py` only. | Use `bringup_ur.launch.py` for UR robots. Use `bringup_abb.launch.py` for ABB robots. |
| A docs example uses `package:=ros2srrc_irb1200 config:=irb120_2`. That ID is not in the IRB-1200 package. | Use `config:=irb1200_2`. |
| The current `gazebo_ros2_control` release has URDF processing problems (per the install guide). | Build commit `9a3736c` (version 0.4.6) from source. |
| The action servers need the patched `move_group_interface.h`. | Copy the header before you run `colcon build`. Keep a backup of the original. |
| Gazebo Classic is the only simulator. The launch files always start RViz in MoveIt mode. | Plan for a machine with a display. A headless switch is not found in repo. |
| The `speed` field accepts values in (0, 1]. Zero is not valid. | Start a real robot at `speed: 0.01` to `0.1`. |
| A simulated grasp uses the `IFRA_LinkAttacher` plugin, not contact physics. | Do not use these grasps to test grasp stability. |
| The section "Connecting to Real Robots" is empty ("WILL BE INCLUDED SOON"). | Read the UR and ABB driver docs for the network setup. |
| Multi-arm supports two arms only. Program execution is not implemented for multi-arm. | Send `/Move` goals to each namespace by hand. |
| The install guide clones `abb_ros2` from the `rolling` branch into a Humble workspace. | If the build fails, check the `abb_ros2` branch list. |
| The README links point to the `humble` branch. | Stay on `humble`. This digest covers the `humble` branch only. |
