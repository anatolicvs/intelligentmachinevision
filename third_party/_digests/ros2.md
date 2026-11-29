# ROS 2

## Overview

ROS 2 (Robot Operating System 2) is not an operating system. It is a set of libraries and tools.
It lets many small programs of one robot talk to each other. Each program does one job.
Source: the GitHub organization <https://github.com/ros2>, read on 2026-11-13.

| Question | Answer |
|---|---|
| Why do robots use it? | A robot has many parts: motor driver, camera, planner, logger. ROS 2 gives them one common language. |
| Does our SO-101 pipeline need it? | No. `mujoco_playground` and LeRobot talk to the servos directly. |
| Why learn it then? | Most industrial arms, mobile robots and research labs use it. MoveIt 2, Nav2 and `ros2_control` need it. |
| Does it run on the Maxwell cluster? | Yes. pixi installs it from RoboStack. No `sudo`, no Docker. Tested. |
| What is in this repository? | A pixi environment `ros`, a lab in `integrations/ros2/`, and two submodules. |

| Term | Meaning |
|---|---|
| node | One program. Example: a camera driver. |
| topic | A named channel. Nodes publish messages to it and subscribe to it. |
| message | One data packet with a fixed type. Example: `sensor_msgs/JointState`. |
| service | A request with one answer. Example: "reset the arm". |
| action | A long task with feedback and a result. Example: "move to this pose". |
| parameter | A setting of a node that you can read and change at run time. |
| launch file | A script that starts many nodes together. |
| bag | A recording of topics in a file. `ros2 bag record` writes it. |
| tf2 | The library that keeps the coordinate frames of the robot. |
| distribution | One release of ROS 2. `jazzy` is the long-term release that we use. |
| RoboStack | A project that builds ROS packages for conda and pixi. |

## Core Architecture

Your code is at the top. Each layer below hides one more detail. Each box is one repository of the organization.

```mermaid
flowchart TD
    APP[Your node: Python or C++] --> CL[Client libraries: rclpy, rclcpp]
    CL --> RCL[rcl: the common C core]
    RCL --> RMW[rmw: the middleware interface]
    RMW --> DDS[Transport: rmw_fastrtps, rmw_cyclonedds, rmw_zenoh]
    IDL[rosidl: turns .msg files into code] --> CL
    MSG[common_interfaces: sensor_msgs, geometry_msgs] --> IDL
    TOOLS[Tools: ros2cli, launch, rosbag2, rviz, geometry2] --> CL
```

The organization has 146 repositories. 109 are active and 37 are archived.
The file `third_party/ros2_ros2/ros2.repos` is the official list of one release: 103 repositories from 13 organizations. 54 of them are in `ros2`.

| Layer | Repository | Stars | What it is | You touch it |
|---|---|---|---|---|
| Entry | `ros2/ros2` | 6312 | The list `ros2.repos` of all core repositories. No code. | To see the map. |
| Docs | `ros2/ros2_documentation` | 1070 | The source of <https://docs.ros.org>. | Read the built site. |
| Examples | `ros2/examples` | 988 | 23 minimal packages: publisher, subscriber, service, action. | Yes. Copy from here. |
| Examples | `ros2/demos` | 658 | Larger demos. `demo_nodes_cpp` and `demo_nodes_py` come from here. | Yes, to test an install. |
| Client library | `ros2/rclpy` | 489 | The Python API. | Yes, in each Python node. |
| Client library | `ros2/rclcpp` | 826 | The C++ API. | Yes, in each C++ node. |
| Core | `ros2/rcl` | 172 | The C core under both client libraries. | No. |
| Middleware | `ros2/rmw` | 121 | The interface between ROS 2 and a transport. | No. |
| Transport | `ros2/rmw_fastrtps`, `rmw_cyclonedds`, `rmw_zenoh` | 209, 178, 511 | Three transports. You select one with `RMW_IMPLEMENTATION`. | Only for network problems. |
| Messages | `ros2/common_interfaces` | 400 | Standard message types. | Yes. Use these before you define your own. |
| Messages | `ros2/rosidl` | 112 | The generator from `.msg` to code. | When you define a message. |
| Tools | `ros2/ros2cli` | 272 | The `ros2` command: `topic`, `node`, `bag`, `run`. | Yes, all the time. |
| Tools | `ros2/launch`, `launch_ros` | 156, 84 | Launch files. | Yes. |
| Tools | `ros2/rosbag2` | 448 | Recording and replay. It can write MCAP. | Yes. |
| Tools | `ros2/rviz` | 502 | The 3D viewer. It needs a display. | On a workstation. |
| Tools | `ros2/geometry2` | 157 | tf2, the coordinate frames. | Yes, with a camera or a mobile base. |
| Tools | `ros2/ros2_tracing`, `realtime_support` | 273, 82 | Timing analysis and jitter tests. | For latency work. |
| Robot model | `ros2/urdf` | 15 | The parser of the URDF robot format. | Through other packages. |

The arm stack is not in this organization. `ros2_control` is at <https://github.com/ros-controls>. MoveIt 2 is at <https://github.com/moveit>.
The pixi environment installs `ros2_control` and `ros2_controllers`. It does not install MoveIt 2.

## Prerequisites

| Item | Value | Source |
|---|---|---|
| Environment | pixi environment `ros` in the root `pixi.toml` | `[feature.ros]` |
| Channel | `robostack-jazzy`, then `conda-forge` | `pixi search` on 2026-11-13 |
| Main package | `ros-jazzy-desktop` 0.11.0 | The solved environment |
| Python | 3.12 | The solved environment |
| Size on disk | 10 GB, 348 ROS packages | `du -sh .pixi/envs/ros`, `ros2 pkg list` |
| Display | Not necessary for nodes, topics and bags. Necessary for `rviz2` and `rqt`. | Test |
| Internet | Only for the install. | Test |

Other distributions exist on RoboStack too: `humble` (0.10.0) and `kilted` (0.12.0).

## Quickstart

### 1. Install

```bash
cd repository root
module load maxwell pixi
pixi install -e ros
```


### 2. Keep your traffic on your machine

ROS 2 nodes find each other on the network automatically. A login node has other users.
Set these two variables in each shell before you start a node:

```bash
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=$(( $(id -u) % 100 + 1 ))
```

### 3. Test the install: a C++ node talks to a Python node

Shell 1:

```bash
cd repository root
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=$(( $(id -u) % 100 + 1 ))
pixi run -e ros ros2 run demo_nodes_cpp talker
```

Shell 2:

```bash
cd repository root
export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export ROS_DOMAIN_ID=$(( $(id -u) % 100 + 1 ))
pixi run -e ros ros2 run demo_nodes_py listener
```

Shell 2 prints `I heard: [Hello World: N]` two times each second.

### 4. Run the SO-101 lab

```bash
cd repository root
pixi run -e ros ros-smoke
```

The script starts the simulated arm, records a bag, moves the arm to the hover pose and prints `SMOKE TEST PASSED`.

## API/Interface

### The SO-101 lab

```mermaid
flowchart LR
    CMD[so101_commander: sends a smooth target] -->|"/so101/joint_command"| SIM[so101_sim: MuJoCo SO-101]
    SIM -->|"/joint_states, 50 Hz"| CMD
    SIM -->|"/joint_states"| BAG[ros2 bag record: MCAP file]
    CMD -->|"/so101/joint_command"| BAG
    REAL[Real SO-101 driver node: not written] -.same two topics.-> CMD
```

| File in `integrations/ros2/` | Role |
|---|---|
| `so101_sim_node.py` | Node `so101_sim`. It steps MuJoCo and publishes the joint state. It takes position targets. |
| `so101_commander.py` | Node `so101_commander`. It reads the pose, then sends a cosine profile to the hover pose. |
| `smoke_test.sh` | Starts both nodes and a bag recorder. Checks the result. |

| Topic | Type | Direction | Content |
|---|---|---|---|
| `/joint_states` | `sensor_msgs/JointState` | sim to all | 6 joint names, position in rad, velocity in rad/s, 50 Hz |
| `/so101/joint_command` | `sensor_msgs/JointState` | commander to sim | 6 joint names, position target in rad |

The idea of the lab: the commander does not know that the arm is simulated.
A driver node for the real arm with the same two topics can replace `so101_sim`. The commander stays unchanged.
This is the same idea as the policy server in [`../SIM2REAL.md`](../SIM2REAL.md), section 11: one interface, two worlds.

The lab loads `mujoco_menagerie/robotstudio_so101/scene.xml` directly. It uses the menagerie motor values, not the identified ones of the playground.

### Commands for daily use

Run each command with `pixi run -e ros` in front, from the repository root.

| Command | Shows |
|---|---|
| `ros2 node list` | The nodes that run now. |
| `ros2 topic list --no-daemon --spin-time 5` | The topics. The two options make it reliable with `LOCALHOST` discovery. |
| `ros2 topic echo /joint_states --once` | One message. |
| `ros2 topic hz /joint_states` | The message rate. |
| `ros2 interface show sensor_msgs/msg/JointState` | The fields of a message type. |
| `ros2 bag record --storage mcap --output DIR --topics /joint_states` | Records to MCAP. |
| `ros2 bag info DIR` | The content of a recording. |
| `ros2 pkg list` | All installed packages. |

### Learning path

Do the stages in order. The tutorials are on <https://docs.ros.org/en/jazzy/Tutorials.html>.

| Stage | Read | Do | Done when |
|---|---|---|---|
| R1. Concepts | PoRA digest [`pora/software.md`](pora/software.md). Tutorials, part "Beginner: CLI tools". | Quickstart steps 3 and 4. Use each command of the table above. | You explain node, topic, service and action without notes. |
| R2. Read a node | `integrations/ros2/so101_sim_node.py` (90 lines). | Change `PUBLISH_HZ` to 100. Check with `ros2 topic hz`. | The rate that you measure is 100 Hz. |
| R3. Write a node | `third_party/ros2_examples/rclpy/topics/minimal_publisher` and `minimal_subscriber`. | Write a node that subscribes to `/joint_states` and prints the largest joint speed. | Your node prints a value while the commander moves the arm. |
| R4. Service and action | `ros2_examples/rclpy/services`, `rclpy/actions`. | Turn the commander into an action server "move to pose" with feedback. | `ros2 action send_goal` moves the arm. |
| R5. Build a package | Tutorials, part "Beginner: Client libraries" (colcon, `package.xml`). | Put the lab into one `ament_python` package. Build it with `colcon build`. | `ros2 run so101_lab so101_sim` starts the node. |
| R6. Record and replay | `rosbag2` README. | Record a move. Replay the commands with `ros2 bag play` into a fresh simulation. | The replayed arm ends at the same pose. |
| R7. Controller framework | `ros2_control` documentation at <https://control.ros.org>. | Read how a hardware interface and `joint_trajectory_controller` connect. | You name the three parts: hardware interface, controller manager, controller. |
| R8. Real arm | [`../SIM2REAL.md`](../SIM2REAL.md), section 12. | Write a driver node for the real SO-101 with the two lab topics. | The commander moves the real arm. |

Stages R1 to R6 run on the cluster today. R7 is reading. R8 needs the arm.

### How ROS 2 maps to the tools that the pipeline uses now

| Need | Without ROS 2 (the pipeline now) | With ROS 2 |
|---|---|---|
| Talk to the servos | `lerobot` Feetech bus in `mujoco_playground` | A driver node, or a `ros2_control` hardware interface |
| Send observations to a policy | Python function call, or the RoboDojo WebSocket server | Topics |
| Record a run | MCAP through the playground logger | `ros2 bag record --storage mcap` |
| View a run | Rerun | `rviz2`, or Rerun |
| Plan a collision-free motion | Not in the pipeline | MoveIt 2 |
| Fixed control rate | A Python loop with a timer | A node timer; `ros2_control` for strict timing |

Both worlds write MCAP. The message layout inside differs: the playground writes its own feature map, ROS 2 writes its message types.

## Verification

| Check | Command | Result on 2026-11-13 |
|---|---|---|
| Install | `pixi install -e ros` | Passed. 348 packages, `ROS_DISTRO=jazzy`, Python 3.12.16. |
| C++ to Python | `demo_nodes_cpp talker` with `demo_nodes_py listener` | The listener received 13 messages in 8 s. |
| SO-101 lab | `pixi run -e ros ros-smoke` | `goal reached, largest joint error 0.0004 rad`. `SMOKE TEST PASSED`. |
| Bag | `ros2 bag info` in the smoke test | MCAP file, 819 messages: 719 on `/joint_states`, 100 on `/so101/joint_command`. |
| `ros2_control` present | `ros2 pkg list` | `controller_manager`, `joint_trajectory_controller`, `ros2_controllers` are in the list. |

| Not verified | Reason |
|---|---|
| `rviz2`, `rqt` | They need a display. |
| `colcon build` of an own package | Stage R5 is your exercise. The tools `colcon`, `cmake` and compilers are in the environment. |
| Nodes on two different cluster nodes | `LOCALHOST` discovery blocks it on purpose. |
| MoveIt 2 | Not installed. |

| Practitioner note | What to do |
|---|---|
| A background job of a shell script ignores Ctrl-C (SIGINT). | Stop `ros2 bag record` with `kill -TERM`. It then closes the file correctly. |
| `ros2 topic list` shows only `/rosout` and `/parameter_events`. | Add `--no-daemon --spin-time 5`. |
| A node from an old test still runs and sends messages. | `pkill -u $USER -x talker`, or use a new `ROS_DOMAIN_ID`. |
| Two older repositories in `third_party/` use ROS 2: `ros2srrc`, `ros_k8s`. | `ros_k8s` needs Kubernetes. The `humble` branch of `ros2srrc` needs Ubuntu 22.04. Its `jazzy` branch builds and runs here in its own pixi workspace: [`integrations/ros2srrc/`](../../integrations/ros2srrc/README.md). See their digests. |

See also: [`ros2_jazzy.md`](ros2_jazzy.md) (the Jazzy distribution) and [`ros2srrc.md`](ros2srrc.md). MoveIt 2 and Gz Harmonic run in the separate pixi workspace of `integrations/ros2srrc/` (Slurm 26016948).
