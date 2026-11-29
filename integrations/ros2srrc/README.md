# ros2srrc on a Slurm cluster: MoveIt 2, `ros2_control` and Gz Harmonic without a display

## Overview

An industrial arm does not get joint angles from a script.
It gets a request, for example "move the tool 5 cm down on a straight line".
A planner makes a trajectory from the request. A controller follows the trajectory. A driver moves the motors.
`ros2srrc` (IFRA Group, Cranfield University) packs this chain for 15 arms behind one action, `/Move`.
This directory builds its `jazzy` branch on a Slurm cluster and proves that a robot moves.
No `sudo`, no Docker, no display.

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/IFRA-Cranfield/ros2srrc>, branch `jazzy`, commit `387b262` (2026-11-11) | `git -C third_party/ros2srrc log -1` |
| Digests | [`third_party/_digests/ros2srrc.md`](../../third_party/_digests/ros2srrc.md), [`ros2_jazzy.md`](../../third_party/_digests/ros2_jazzy.md) | ours |
| Environment | pixi workspace of this directory: 903 conda packages from RoboStack Jazzy and conda-forge, 0 PyPI packages | `pixi.toml`, `pixi.lock` |
| Workspace | `$IMV_DATA/ros2srrc_ws/`: `env/`, `src/`, `build/`, `install/`, `log/` | `install_env.sh`, `build_ws.sh` |
| Main result | Slurm 26016948, a CPU node, 5 min 11 s: 35 of 35 packages built, mock hardware PASS, Gz Harmonic PASS | section Verification |
| Robot of the checks | ABB IRB-120 without a gripper (`ros2srrc_irb120`, `irb120_1`) | `S:packages/ros2srrc_irb120/config/configurations.yaml:4-8` |
| All 15 robots | Slurm 26016949: 30 of 30 motion checks PASS and 30 of 30 demo programs PASS (mock hardware and Gz) | section Verification |

Citation keys: `S:` = `third_party/ros2srrc/`. `[run]` = Slurm 26016948 on 2026-11-28.
`[try]` = a run by hand on an interactive node on 2026-11-28. "Ours" marks our code and our reading.

| File | Role |
|---|---|
| `pixi.toml`, `pixi.lock` | The environment. Conda packages only. |
| `sources.tsv` | The 4 extra source repositories: URL, branch, commit, license. |
| `env.sh` | Activates the environment and the workspace. Sets the RMW and keeps the traffic on the node. |
| `install_env.sh` | Installs the environment and clones the sources. It needs internet. |
| `build_ws.sh` | `colcon build` outside the repository. Writes `build_report.tsv`. |
| `check_moveit_header.sh` | Reports if the sources need the patched MoveIt 2 header of upstream. Read-only. |
| `launch/headless.launch.py` | Starts one robot without a GUI: `hardware:=mock` or `hardware:=gz`. |
| `check_motion.py` | Sends 6 requests through `/Move` and `/Robmove`. Measures. Prints PASS or FAIL. |
| `run_program.py` | Runs one upstream sequence program with `ExecuteProgram.py`. Prints PASS or FAIL. |
| `run_check.sh` | Launch, both checks, clean stop. One command for each hardware mode. |
| `sweep_robots.sh` | `run_check.sh` for each of the 15 robots. |
| `check_rendering.sh`, `worlds/camera_probe.sdf` | Probe: does a Gz camera give images without a display? |
| `srrc_lib.py`, `tests/test_srrc_lib.py` | The pure-Python parts and their 38 tests. |
| [`slurms/ros2srrc_build.sh`](../../slurms/ros2srrc_build.sh) | All steps as one Slurm job on a CPU node. |

### What `ros2srrc` gives that the SO-101 lab lacks

The SO-101 lab is [`integrations/ros2/`](../ros2/): two Python nodes and two topics.

| Capability | SO-101 lab (`integrations/ros2/`) | `ros2srrc` (this directory) |
|---|---|---|
| Command | A joint target on the topic `/so101/joint_command` (`so101_sim_node.py:6`) | An action with a result: `/Move`, `/Robmove` (`S:ros2srrc_execution/src/move.cpp:176-181`) |
| Motion types | One: joint target with a cosine profile (`so101_commander.py:58-63`) | Six: MoveJ, MoveL, MoveR, MoveROT, MoveRP, MoveG (`S:ros2srrc_execution/src/move.cpp:310-452`) |
| Straight line of the tool | No | Yes: Pilz LIN planner (`S:ros2srrc_execution/src/move.cpp:344`) |
| Inverse kinematics | No | Yes: KDL plugin of MoveIt 2 (`S:ros2srrc_robots/irb120/config/kinematics.yaml:2`) |
| Collision check of the plan | No | Yes: adapters of `move_group` (`S:ros2srrc_launch/moveit2/moveit2.launch.py:353-362`) |
| Limit check before the move | Clip to the actuator range (`so101_sim_node.py:60`) | Refusal with a message (`S:ros2srrc_execution/src/movej.cpp:81-90`) |
| Controller layer | None: the node writes `data.ctrl` | `ros2_control`: `joint_trajectory_controller` at 250 Hz (`S:ros2srrc_robots/irb120/config/controller.yaml:4-10`) |
| Same code for simulator and robot | The topic names | The hardware plugin in the URDF (`S:ros2srrc_robots/irb120/urdf/irb120_ros2control.xacro:72-87`) |
| Task as data | No | Yes: YAML program with steps (`S:ros2srrc_execution/programs/irb120_demo.yaml`) |
| Simulator | MuJoCo | Gz Harmonic, or no simulator (mock hardware, ours) |
| Robot | SO-101, 5 joints and a gripper | 15 industrial arms, 6 or 7 joints. No SO-101. |

### Open work: the SO-101 behind `/Move`

Not done. This is the list of parts that `ros2srrc` reads for each robot. Each row is our reading of the code.

| Part | What `ros2srrc` needs | State for the SO-101 |
|---|---|---|
| URDF with a `<ros2_control>` tag | `ros2srrc_robots/ROBOT/urdf/` and a cell URDF in `packages/ros2srrc_ROBOT/urdf/` | Open. This repository has the MJCF model only (`third_party/mujoco_menagerie/robotstudio_so101/so101.xml`). |
| Hardware plugin | Gz, a real driver, or mock hardware | Open. RoboStack lists `ros-jazzy-topic-based-ros2-control` 0.3.0 and `ros-jazzy-mujoco-ros2-control` 0.1.4 (`pixi search`, not installed, not tested). The first one can use the two topics of `so101_sim_node.py`. |
| Controllers | `config/controller.yaml`, `config/controller_moveit2.yaml` | Open. 5 arm joints for the trajectory controller, 1 gripper controller. |
| Limits | `joint_limits.yaml` with velocity and acceleration, `pilz_cartesian_limits.yaml`, `joint_specifications.yaml` in degrees | Open. The Pilz planner needs an acceleration limit for each joint. |
| SRDF | A group with the name `ROBOT_arm` (`S:ros2srrc_execution/src/move.cpp:551`) | Open. |
| Kinematics | `kinematics.yaml` | Open, and a real limit: the arm has 5 joints. MoveL, MoveROT, MoveRP and `/Robmove` ask for a full 6-D pose. MoveJ and MoveR need no inverse kinematics. |
| Robot package | `ros2srrc_so101` with `config/configurations.yaml` | Open. |
| Units | MoveJ takes degrees (`S:ros2srrc_execution/src/movej.cpp:96`). Our lab uses radians. | Convert at the caller. |

## Core Architecture

```mermaid
flowchart TD
  subgraph CLIENTS["Clients (this directory)"]
    CHK["check_motion.py<br/>6 requests, joint error, time"]
    PRG["run_program.py<br/>upstream ExecuteProgram.py, 17 steps"]
  end
  subgraph SRRC["ros2srrc_execution (upstream C++)"]
    MOVE["move<br/>action /Move"]
    ROBMOVE["robmove<br/>action /Robmove"]
    ROBPOSE["robpose<br/>topic /Robpose, 20 Hz"]
  end
  CHK -->|"MoveJ, MoveR, MoveL"| MOVE
  CHK -->|"PTP pose"| ROBMOVE
  PRG --> MOVE
  ROBPOSE --> CHK
  MOVE -->|"MoveGroupInterface"| MG["move_group (MoveIt 2.12.4)<br/>Pilz planner: PTP, LIN"]
  ROBMOVE --> MG
  MG -->|"FollowJointTrajectory"| JTC["joint_trajectory_controller<br/>250 Hz"]
  JTC --> CM["controller manager (ros2_control 4.49.0)"]
  CM --> HW{"hardware:="}
  HW -->|"mock"| MOCK["mock_components/GenericSystem<br/>command becomes state"]
  HW -->|"gz"| GZ["gz_ros2_control in gz sim -s<br/>Gz Harmonic 8.10.0, DART physics"]
  MOCK --> JSB["joint_state_broadcaster<br/>topic /joint_states"]
  GZ --> JSB
  JSB --> MG
  JSB -->|"measured joints"| CHK
  URDF["xacro of the robot package<br/>+ to_mock_hardware() for mock"] --> RSP["robot_state_publisher<br/>topic /robot_description"]
  RSP --> CM
```

| Stage | What happens | Source |
|---|---|---|
| 1. Configuration | `package:=` and `config:=` select one entry of `configurations.yaml`: URDF file, robot name, gripper name. | `srrc_lib.load_configuration`, `S:ros2srrc_launch/moveit2/moveit2.launch.py:75-97` |
| 2. Description | xacro makes the URDF. For `hardware:=mock` we replace the Gz plugin by `mock_components/GenericSystem` and drop the `<gazebo>` tags. | `srrc_lib.to_mock_hardware` |
| 3. Controllers | Two spawners activate `joint_state_broadcaster` and `joint_trajectory_controller`. | `launch/headless.launch.py` |
| 4. Planner | `move_group` starts with one pipeline: Pilz. No sampling planner. | `srrc_lib.moveit_parameters`, `S:ros2srrc_launch/moveit2/moveit2.launch.py:340-365` |
| 5. Interface | `move`, `robmove` and `robpose` start 3 s after the planner. | `launch/headless.launch.py` |
| 6. Request | `/Move` checks the joint limits, plans, executes and returns one text, for example `MoveJ:SUCCESS`. | `S:ros2srrc_execution/src/move.cpp:297-492` |
| 7. Measurement | The check reads `/joint_states` 1 s after each result and compares it with the goal. | `check_motion.py` |

## Prerequisites

| Item | Value | Source |
|---|---|---|
| Cluster | Slurm, glibc 2.34. The lock file needs glibc 2.28 or newer. | `ldd --version`, `pixi.lock` line 7 |
| pixi | pixi 0.83.0 (https://pixi.sh). An older pixi (0.63) cannot read the lock file. | `[try]`: "Lock-file version 7 is newer than supported" |
| Internet | Only for `install_env.sh`, for example on the login node. The Slurm job needs none. | `[run]` |
| Disk | 11 GB environment. 1.0 GB for `build/`, `install/` and `log/`. All in `$IMV_DATA/ros2srrc_ws`. | `du -sh` on 2026-11-28 |
| Submodule | `third_party/ros2srrc` on branch `jazzy`, commit `387b262` | `git -C third_party/ros2srrc rev-parse --short HEAD` |
| Extra sources | 4 repositories, cloned to `$ROS2SRRC_WS/src` (table below) | `sources.tsv` |
| GPU, display | Not necessary. | `[run]`: 0 GPUs, `DISPLAY` empty |
| Patched MoveIt 2 header | Not necessary for `jazzy`. | `check_moveit_header.sh`, section API/Interface |

| Extra source | URL and branch | Commit | License | Why |
|---|---|---|---|---|
| `abb_ros2_msgs` | <https://github.com/gbartyzel/abb_ros2_msgs>, `rolling` | `071bb1f` | BSD-3-Clause | `ros2srrc_execution` needs `abb_robot_msgs` to build (`S:ros2srrc_execution/CMakeLists.txt:53`). |
| `IFRA_ObjectPose` | <https://github.com/IFRA-Cranfield/IFRA_ObjectPose>, `jazzy` | `2300467` | Apache-2.0 | Upstream install step (`S:instructions/Installation.md:101-103`). |
| `ros2_RobotiqGripper` | <https://github.com/IFRA-Cranfield/ros2_RobotiqGripper>, `jazzy` | `7e13464` | Apache-2.0 | `ExecuteProgram.py` imports its client (`S:ros2srrc_execution/python/ExecuteProgram.py:56`). |
| `IFRA_LinkAttacher` | <https://github.com/IFRA-Cranfield/IFRA_LinkAttacher>, `jazzy` | `1a32b46` | Apache-2.0 | The Gz world loads its plugin (`S:ros2srrc_gz/worlds/ros2srrc_gz.sdf:49`). Not in the upstream install guide. |

The upstream guide installs the complete ABB driver with `vcs import < abb_ros2/abb.repos` (`S:instructions/Installation.md:83-86`).
That list names `gbartyzel/abb_ros2_msgs`. We build this one repository. The real ABB and UR drivers are not here.

## Quickstart

All commands run from the repository root. `IMV_DATA` is the data folder, default `~/imv_data` ([`tools/env.sh`](../../tools/env.sh)).

1. Install the environment and the sources. Use a node with internet. Time: 2 to 3 minutes.

```bash
bash integrations/ros2srrc/install_env.sh
```

2. Build and check on a CPU node. Time: 5 minutes.

```bash
tools/submit.sh slurms/ros2srrc_build.sh
```

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/ros2srrc_build.sh`.

3. Read the result. The last line is `[ros2srrc] RESULT PASS: unit tests, build, mock hardware and Gz Harmonic`.

```bash
source tools/env.sh
grep -E 'SUMMARY|RESULT' "${IMV_LOGS:-logs}"/ros2srrc_build_*.out | tail -n 25
```

4. Run one mode by hand, for example on an interactive node. Each command prints PASS or FAIL.

```bash
bash integrations/ros2srrc/run_check.sh mock
bash integrations/ros2srrc/run_check.sh gz
```

5. Drive the robot yourself. Shell 1 starts the robot.

```bash
source integrations/ros2srrc/env.sh
ros2 launch integrations/ros2srrc/launch/headless.launch.py hardware:=mock
```

6. Shell 2 sends one joint goal in degrees. The answer is `result: MoveJ:SUCCESS`.

```bash
source integrations/ros2srrc/env.sh
ros2 action send_goal /Move ros2srrc_data/action/Move "{action: MoveJ, movej: {joint1: 30.0, joint2: -20.0, joint3: 25.0, joint4: 10.0, joint5: 60.0, joint6: -45.0}, speed: 1.0}"
ros2 topic echo --once /joint_states
```

7. Use a different robot. The IDs are in `third_party/ros2srrc/packages/ros2srrc_ROBOT/config/configurations.yaml`.

```bash
PACKAGE=ros2srrc_ur3 CONFIG=ur3_1 bash integrations/ros2srrc/run_check.sh gz
```

## API/Interface

### Scripts

| Script | Variables or arguments | Output |
|---|---|---|
| `install_env.sh` | `ROS2SRRC_WS` | `$ROS2SRRC_WS/env/.pixi/envs/default`, `$ROS2SRRC_WS/src/` |
| `build_ws.sh` | `ROS2SRRC_WS`, `JOBS`, `CLEAN` | `build/`, `install/`, `log/`, `build_report.tsv` |
| `check_moveit_header.sh` | `ROS2SRRC_WS` | Exit status 0: no patch necessary. 1: the sources need the patch. |
| `run_check.sh mock` or `gz` | `PACKAGE`, `CONFIG`, `PROGRAM`, `OUT`, `RENDERING`, `CHECK_ARGS`, `RMW_IMPLEMENTATION` | `launch.log`, `check_report.json`, `program.log`, `program_report.json` |
| `check_motion.py` | `--package`, `--config`, `--label`, `--sim-time`, `--speed`, `--joint-tolerance`, `--position-tolerance`, `--report` | Last line `[srrc_check] PASS` or `[srrc_check] FAIL` |
| `run_program.py` | `--program`, `--robot`, `--label`, `--ros2-run`, `--log`, `--report` | Last line `[srrc_program] PASS` or `[srrc_program] FAIL` |
| `sweep_robots.sh` | Modes as arguments. `ROBOTS`, `OUT` | `sweep.tsv` |
| `check_rendering.sh` | Variants as arguments: `egl`, `egl-mesa`, `xvfb-mesa`. `OUT`, `WAIT` | One PASS or FAIL line for each variant |
| `slurms/ros2srrc_build.sh` | `PACKAGE`, `CONFIG`, `CLEAN`, `RENDER`, `SWEEP`, `ROS2SRRC_WS` | Log `$IMV_LOGS/ros2srrc_build_JOB.out`, reports in `$IMV_LOGS/ros2srrc/JOB/`. `IMV_LOGS` default: `logs/`. |

| Launch argument of `headless.launch.py` | Values | Default |
|---|---|---|
| `package` | A robot package of `ros2srrc` | `ros2srrc_irb120` |
| `config` | An ID of its `configurations.yaml` | `irb120_1` |
| `hardware` | `mock`: no simulator, wall clock. `gz`: Gz Harmonic server, simulation clock. | `mock` |
| `rendering` | `true` adds `--headless-rendering` and the camera image bridge. | `false` |
| `world` | SDF world for `hardware:=gz` | `ros2srrc_gz/worlds/ros2srrc_gz.sdf` |

### The `ros2srrc` interface

Goal of `/Move` (`ros2srrc_data/action/Move`, `S:ros2srrc_data/action/Move.action:1-8`): `action`, `speed` and one input field.

| `action` | Input field | Unit | Meaning | Planner | Source |
|---|---|---|---|---|---|
| `MoveJ` | `movej` (`joint1` to `joint7`) | degrees | Absolute joint goal | PTP | `S:ros2srrc_execution/src/move.cpp:310-331`, `movej.cpp:96` |
| `MoveR` | `mover` (`joint`, `value`) | degrees | Turn one joint by a relative angle | PTP | `move.cpp:349-370`, `mover.cpp:92-98` |
| `MoveL` | `movel` (`x`, `y`, `z`) | metres | Move the tool by a relative vector on a straight line | LIN | `move.cpp:333-347`, `movel.cpp:57-59` |
| `MoveROT` | `moverot` (`yaw`, `pitch`, `roll`) | degrees | Turn the tool frame | PTP | `move.cpp:372-386` |
| `MoveRP` | `moverp` (6 values) | metres, degrees | Turn the tool around a point | PTP | `move.cpp:388-402` |
| `MoveG` | `moveg` | 0 to 100 | Gripper opening in percent | none: gripper action | `move.cpp:404-452`, `moveg.cpp:77-79` |

| Other interface | Type | Content | Source |
|---|---|---|---|
| `/Robmove` | action `ros2srrc_data/action/Robmove` | Absolute tool pose (position and quaternion), `type` PTP or LIN | `S:ros2srrc_data/action/Robmove.action:1-12`, `S:ros2srrc_execution/src/robmove.cpp:181-195` |
| `/Robpose` | topic `ros2srrc_data/msg/Robpose` | Current tool pose, each 50 ms | `S:ros2srrc_execution/src/robpose.cpp:96-114` |
| Program | YAML file in `PACKAGE/programs/` | `Specifications` and a `Sequence` of steps | `S:instructions/ProgramExecution.md:28-34` |

| Result text of `/Move` | Meaning | Source |
|---|---|---|
| `MoveJ:SUCCESS` | Planned and executed. | `move.cpp:468` |
| `MoveJ:FAILED. Reason -> Planning failed.` | The planner gave no trajectory. | `move.cpp:478` |
| `MoveJ:FAILED. Reason -> Execution error.` | The controller did not accept or finish the trajectory. | `move.cpp:472` |
| `MoveJ:FAILED. Reason -> For the requested input, the following joints are outside their limit -> [joint1]` | A goal is outside `joint_specifications.yaml`. No plan. | `movej.cpp:112`, `move.cpp:484` |

The action server reports the status `SUCCEEDED` in each of these cases (`move.cpp:473`, `479`, `485`). Read the text.

### The motion check

HOME, WORK and LINE come from the upstream demo program of the robot (`srrc_lib.demo_reference`).
HOME is its first MoveJ. WORK is its last MoveJ before the first MoveL. LINE is its first MoveL.

| Step | Request | Measured | PASS rule |
|---|---|---|---|
| 1 | MoveJ to WORK plus offsets (20, -10, 10, 10, -15, 20 degrees) | Joint error to the goal, from `/joint_states` | Result SUCCESS and error at most 0.01 rad |
| 2 | MoveR: `joint1` by +25 degrees | Joint error to the goal | Same |
| 3 | MoveL: half of LINE at the speed of LINE | Tool displacement from `/Robpose` against the request | SUCCESS and error at most 0.005 m |
| 4 | MoveJ with `joint1` 30 degrees over its limit | Joint motion | The result is a failure and the robot does not move |
| 5 | `/Robmove` PTP to the pose after step 2 | Tool position against that pose | SUCCESS and error at most 0.005 m |
| 6 | MoveJ to HOME | Joint error to the goal | SUCCESS and error at most 0.01 rad |

Each step also reports the wall time and the ROS time from goal to result.
It reports the stage where the request stopped: done, limits, planning or execution.
The verdict is PASS only if all 6 steps pass. A timeout is a FAIL with a reason.
The trajectory controller of upstream checks no goal error (`S:ros2srrc_robots/irb120/config/controller.yaml:30-32`).
Thus `SUCCESS` alone does not show that the robot is at the goal. The check measures it.

### Differences to upstream

| Topic | Upstream | Here | Why |
|---|---|---|---|
| Install | `sudo apt install ros-jazzy-...` on Ubuntu 24.04 (`S:instructions/Installation.md:36-73`) | RoboStack conda packages in a pixi workspace | No `sudo` on the cluster. |
| Patched MoveIt 2 header | Copy `move_group_interface_improved.h` into the MoveIt 2 include directory (`S:include/README.md:25-35`) | No copy. The conda environment stays unchanged. | The patch adds one line, `inline MoveGroupInterface(){}` (line 149 of that file). The `humble` sources need it for 4 global objects. The `jazzy` sources hold `std::unique_ptr<MoveGroupInterface>` and include the stock header (`S:ros2srrc_execution/src/move.cpp:55`, `78`). `[run]`: the build passes. |
| Workspace | `~/dev_ws` | `$ROS2SRRC_WS`, outside the repository | Build files stay out of git. |
| Build | `colcon build` | Plus `-DBUILD_TESTING=OFF -DCMAKE_BUILD_TYPE=Release` and 4 directory options | No lint packages in the environment. |
| Launch | `moveit2.launch.py` starts the Gz GUI and RViz (`S:ros2srrc_launch/moveit2/moveit2.launch.py:190`, `421-445`) | `headless.launch.py`: `gz sim -s`, no RViz | No display in a batch job. |
| Mock hardware | None. The xacro argument `bringup` selects Gz or the real driver. | `hardware:=mock` | A check without a simulator. |
| Static transform `world` to `base_link` | Published with zeros (`S:ros2srrc_launch/moveit2/moveit2.launch.py:240-246`) | Not published | The URDF has this chain with an offset of 0.505 m (`S:packages/ros2srrc_irb120/urdf/irb120.urdf.xacro:99-110`). `[try]`: `tf2_echo world base_link` gives (0, 0, 0.505). |
| Gripper controller lookup | Looks in `~/dev_ws/src/ros2srrc/...` (`S:ros2srrc_launch/moveit2/moveit2.launch.py:124-130`) | Looks in the installed package | The fixed path exists only in the upstream workspace layout. |
| Program start | `ros2 run ros2srrc_execution ExecuteProgram.py ...` | `python INSTALL/lib/ros2srrc_execution/ExecuteProgram.py ...` | The script starts with `#!/usr/bin/python3`: Python 3.9 on our cluster. |
| abseil | Not a topic with `apt` | Pin `libabseil = "20260526.*"` in `pixi.toml` | Two RoboStack binaries link `libabsl_*.so.2605.0.0` and declare no dependency. |
| RMW | Cyclone DDS (`S:instructions/Installation.md:70-73`) | The same. `env.sh` sets it. | With Fast DDS, 3 of 3 runs failed here `[try]`. |

### Limits that the checks showed

| Limit or edge case | What to do | Evidence |
|---|---|---|
| `speed` scales the velocity only. `/Move` keeps the acceleration scaling at 1.0. | For a LIN move, start from a pose far from a singularity, as the demo programs do. | `S:ros2srrc_execution/src/move.cpp:557-558`; `[try]` UR3 near its stretched home pose: "Joint acceleration limit of elbow_joint violated ... 5.45018, while the limit is 5" |
| In Gz the joints follow the planned velocity. No position loop corrects the end point. | Expect a small end error that changes from run to run. Measure it. | `gz_ros2_control` `gz_system.cpp:783-797` (branch `jazzy`); Slurm 26016526: 1.1e-3 rad, `[run]`: 4.4e-6 rad |
| The `move` process names all its nodes `move`. ROS prints "Publisher already registered for node name". | No action. `ros2 node list` shows the name several times. | `S:ros2srrc_launch/moveit2/moveit2.launch.py:475-477`, `[run]` launch log |
| At the stop, upstream nodes can end with exit code -6. Mock run: 3 of 3. Gz run: 1 of 3. | No action. `run_check.sh` counts only the errors before the stop. | `[run]` launch logs |
| `ExecuteProgram.py` returns exit status 0 after a failed step. | Read its text. `run_program.py` does this. | `S:ros2srrc_execution/python/ExecuteProgram.py:370-375` |
| The Gz world loads the sensor system with the `ogre2` renderer. | No action for a world without a camera: Gz then starts no renderer. | `S:ros2srrc_gz/worlds/ros2srrc_gz.sdf:145-147`, `[run]` launch log |

## Verification

All rows: 2026-11-28, our Slurm cluster. Main run: Slurm 26016948 on a CPU node.
CPU: AMD EPYC 9554. GPUs: 0. `DISPLAY`: empty. Time: 5 min 11 s. Exit code 0.
Command: `tools/submit.sh slurms/ros2srrc_build.sh`. Source: the log of Slurm job 26016948.

| Step | Check | Result |
|---|---|---|
| 1 | Unit tests, `python -m pytest -q integrations/ros2srrc/tests` | 38 passed |
| 2 | `check_moveit_header.sh` | 0 includes of the patched header, 0 global objects, 3 `unique_ptr`. No patch necessary. |
| 2 | Clean `colcon build`, 16 CPUs | 35 of 35 packages built in 2 min 13 s. 0 failed, 0 skipped. |
| 2 | Files changed in `third_party/ros2srrc` by the build | 0 |
| 3 | Mock hardware, motion check | PASS, 6 of 6 steps. Planner success 6 of 6 (step 4 stops before the planner). |
| 3 | Mock hardware, upstream program `irb120_demo` | PASS, 17 of 17 steps in 19.8 s. Joint error at the end: 1.6e-15 rad. |
| 4 | Gz Harmonic server, motion check | PASS, 6 of 6 steps. |
| 4 | Gz Harmonic server, upstream program `irb120_demo` | PASS, 17 of 17 steps in 19.5 s. Joint error at the end: 1.6e-6 rad. |
| 3, 4 | Lines with ERROR or "process has died" in the launch logs before the stop | 0 (the octomap notice of `move_group` not counted) |
| 5 | Camera probe, 3 variants | 3 of 3 gave a 160 x 120 image through `ros_gz_image`. Renderer: llvmpipe, OpenGL 4.5, Mesa 25.2.7. |

Motion check of `[run]`, robot `irb120_1`, `--speed 0.5`:

| Step | Request | Result text | Mock: time, error | Gz: time (simulation clock), error |
|---|---|---|---|---|
| 1 MoveJ | joints (20, -10, 10, 10, 75, 20) degrees | `MoveJ:SUCCESS` | 0.324 s, 1.3e-15 rad | 0.308 s, 1.0e-6 rad |
| 2 MoveR | `joint1` +25 degrees | `MoveR:SUCCESS` | 0.375 s, 1.3e-15 rad | 0.356 s, 4.4e-6 rad |
| 3 MoveL | y +0.05 m, LIN, speed 0.1 | `MoveL:SUCCESS` | 0.572 s, 1.8e-10 m | 0.556 s, 1.3e-7 m |
| 4 MoveJ outside the limit | `joint1` 195 degrees, limit 165 | `MoveJ:FAILED. Reason -> ... outside their limit -> [joint1]` | 0.010 s, no motion | 0.012 s, no motion |
| 5 Robmove | PTP to the pose after step 2 | `RobMove: SUCCESS` | 0.228 s, 4.9e-9 m | 0.212 s, 3.9e-7 m |
| 6 MoveJ | HOME (0, 0, 0, 0, 90, 0) degrees | `MoveJ:SUCCESS` | 0.527 s, 1.6e-15 rad | 0.504 s, 6.3e-7 rad |

Other runs on the same day:

| Run | Where | Result |
|---|---|---|
| Slurm 26016526, same script, first version of the check | The same CPU node | Exit code 0 in 6 min 23 s. Mock PASS, Gz PASS. Gz joint error of step 1: 1.1e-3 rad. |
| `bash integrations/ros2srrc/install_env.sh`, environment present | Interactive node | Exit code 0. First `pixi install`: 2 min 5 s. |
| Fast DDS: `RMW_IMPLEMENTATION=rmw_fastrtps_cpp bash integrations/ros2srrc/run_check.sh mock`, 3 times | Interactive node | FAIL, 3 of 3. Log: "Failed to fetch current robot state", then `move` ends with exit code -11. |
| Upstream command `ros2 run ros2srrc_execution ExecuteProgram.py ...` | Interactive node | Fails: `ModuleNotFoundError: No module named 'rclpy._rclpy_pybind11'` |
| Gripper configuration `irb120_2` (Schunk EGP-64), mock and Gz, by hand | Interactive node | 4 controllers active. `MoveG` 50 gives both fingers 0.0135 m. `MoveJ:SUCCESS`. One try for each mode. |
| Unchanged upstream `moveit2.launch.py` with Gz GUI and RViz on an Xvfb display, software OpenGL | Interactive node | The check passes: 6 of 6 steps, largest joint error 1.0e-5 rad. One try. |
| Environment without the abseil pin | Interactive node | Gz mode fails: `libabsl_hash.so.2605.0.0: cannot open shared object file` |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py integrations/ros2srrc/README.md` | 0 long |

Sweep over the 15 robots in 2 modes: Slurm 26016949 on the same CPU node, 52 min 52 s.
The job ended on 2026-11-29 at 00:37.
Command: `tools/submit.sh --time=0-02:00:00 --export=ALL,CLEAN=0,RENDER=0,SWEEP=1 slurms/ros2srrc_build.sh`.
Result: 30 of 30 motion checks PASS, 30 of 30 demo programs PASS.
Largest joint error: 2.2e-15 rad with mock hardware, 1.1e-7 to 2.0e-3 rad in Gz. Largest tool position error: 1.3e-5 m.

| Robot | Configuration | Joints | Mock: check, largest joint error | Gz: check, largest joint error | Program steps (mock, Gz) | Program time (mock, Gz) |
|---|---|---|---|---|---|---|
| `ar4` | `ar4_1` | 6 | PASS, 7.8e-16 rad | PASS, 1.1e-7 rad | PASS 17 of 17, PASS 17 of 17 | 92.1 s, 91.9 s |
| `iiwa` | `iiwa_1` | 7 | PASS, 2.2e-15 rad | PASS, 1.2e-4 rad | PASS 13 of 13, PASS 13 of 13 | 25.3 s, 25.2 s |
| `irb120` | `irb120_1` | 6 | PASS, 1.6e-15 rad | PASS, 4.2e-4 rad | PASS 17 of 17, PASS 17 of 17 | 19.7 s, 19.5 s |
| `irb1200` | `irb1200_1` | 6 | PASS, 1.6e-15 rad | PASS, 1.1e-3 rad | PASS 17 of 17, PASS 17 of 17 | 22.7 s, 22.6 s |
| `irb1600` | `irb1600_1` | 6 | PASS, 1.8e-15 rad | PASS, 3.9e-4 rad | PASS 17 of 17, PASS 17 of 17 | 22.9 s, 22.9 s |
| `irb6640` | `irb6640_1` | 6 | PASS, 1.8e-15 rad | PASS, 1.0e-6 rad | PASS 17 of 17, PASS 17 of 17 | 51.7 s, 51.7 s |
| `rx160` | `rx160_1` | 6 | PASS, 2.0e-15 rad | PASS, 2.7e-4 rad | PASS 17 of 17, PASS 17 of 17 | 20.9 s, 20.8 s |
| `ur10` | `ur10_1` | 6 | PASS, 2.2e-15 rad | PASS, 1.4e-4 rad | PASS 13 of 13, PASS 13 of 13 | 103.7 s, 103.6 s |
| `ur10e` | `ur10e_1` | 6 | PASS, 2.2e-15 rad | PASS, 4.0e-5 rad | PASS 13 of 13, PASS 13 of 13 | 103.7 s, 103.6 s |
| `ur16e` | `ur16e_1` | 6 | PASS, 2.2e-15 rad | PASS, 6.4e-5 rad | PASS 13 of 13, PASS 13 of 13 | 67.7 s, 67.7 s |
| `ur20` | `ur20_1` | 6 | PASS, 2.2e-15 rad | PASS, 1.1e-3 rad | PASS 13 of 13, PASS 13 of 13 | 103.7 s, 103.6 s |
| `ur3` | `ur3_1` | 6 | PASS, 2.2e-15 rad | PASS, 1.9e-3 rad | PASS 13 of 13, PASS 13 of 13 | 35.8 s, 35.5 s |
| `ur3e` | `ur3e_1` | 6 | PASS, 2.2e-15 rad | PASS, 2.0e-3 rad | PASS 13 of 13, PASS 13 of 13 | 35.8 s, 35.6 s |
| `ur5` | `ur5_1` | 6 | PASS, 2.2e-15 rad | PASS, 1.7e-4 rad | PASS 13 of 13, PASS 13 of 13 | 67.7 s, 67.6 s |
| `ur5e` | `ur5e_1` | 6 | PASS, 2.2e-15 rad | PASS, 1.4e-4 rad | PASS 13 of 13, PASS 13 of 13 | 67.8 s, 67.6 s |

| Not tested | Reason |
|---|---|
| A real ABB or UR robot, the real drivers `abb_ros2` and `ur_robot_driver` | No hardware. The drivers are not in the environment. |
| The Gz GUI and RViz on a CPU node | One try on the interactive node only. That node has a GPU; the try forced software OpenGL. |
| Multi-arm launch files (`multi-arm/`) | They build. No run. |
| MoveROT, MoveRP, LIN through `/Robmove` in our check | The upstream demo program uses MoveROT. Our 6 steps do not. |
| Grasping an object, `IFRA_LinkAttacher` services, `SpawnObject.py` | The plugin loads (`/ATTACHLINK`, `/DETACHLINK` exist). No object test. |
| The vacuum gripper client | Upstream marks it "not implemented in Gz Harmonic yet" (`S:instructions/ProgramExecution.md:202`). |
| The gtest of `linkattacher_test` | We build with `-DBUILD_TESTING=OFF`. |
| The cause of the Fast DDS failure | Effect measured, cause not found. |
| The SO-101 behind `/Move` | Open work, see Overview. |
