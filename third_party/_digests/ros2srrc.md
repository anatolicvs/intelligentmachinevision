# ros2srrc (IFRA-Cranfield, branch `jazzy`, `387b262`)

## Overview

`ros2srrc` means "ROS 2 Sim-to-Real Robot Control".
It gives 15 industrial arms one common remote control: the action `/Move`.
A request says what the arm must do. Two examples: "go to these joint angles", "move the tool 10 cm on a straight line".
MoveIt 2 plans the motion. `ros2_control` executes it. The same request works in the simulator and on the real arm.
The difference is one plugin name in the robot description.

Analogy (ours): `/Move` is the order pad of a restaurant.
The guest writes "MoveL, 10 cm up". The kitchen (MoveIt 2) decides how to make it.
The waiter (`ros2_control`) brings it to the table. The guest does not see if the table is real or simulated.

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/IFRA-Cranfield/ros2srrc>, branches `humble`, `humble-gzfortress`, `jazzy` | `git ls-remote` on 2026-11-28 |
| Checkout | [`third_party/ros2srrc`](../ros2srrc), branch `jazzy`, commit `387b262` (2026-11-11). Same as the upstream head on 2026-11-28. | `git log -1`, `git ls-remote` |
| Old checkout | Local branch `humble`, commit `84e20d9`. The table "Differences to `humble`" uses it. | `git branch -vv` |
| Authors | Mikel Bueno Viso, Seemal Asif, Phil Webb (IFRA Group, Cranfield University) | `S:README.md:21-23` |
| License | Apache-2.0 | `S:LICENSE.md`, `S:README.md:202` |
| Target of upstream | Ubuntu 24.04, ROS 2 Jazzy, Gz Harmonic, MoveIt 2 | `S:instructions/Installation.md:9`, `25`, `36`, `64` |
| Size | 692 tracked files, 209 MB (274 mesh files). C++ 1,757 lines. Python tools 2,206 lines. Launch files 2,815 lines. | `git ls-files`, `wc -l` on 2026-11-28 |
| Content | 15 robots, 8 end-effector directories, 37 configurations, 36 SRDF files, 15 demo programs | `ls`, our count of `configurations.yaml` |
| Our integration | [`integrations/ros2srrc/`](../../integrations/ros2srrc/README.md), [`slurms/ros2srrc_build.sh`](../../slurms/ros2srrc_build.sh) | ours |
| Distribution | [`ros2_jazzy.md`](ros2_jazzy.md): what Jazzy is and what changed since Humble | ours |

Citation keys: `S:` = `third_party/ros2srrc/` on branch `jazzy`. `X:` = `S:ros2srrc_execution/`. `L:` = `S:ros2srrc_launch/`.
`humble:` = the same path on the local branch `humble`. `I:` = `integrations/ros2srrc/`.
`[run]` = Slurm 26016948 on 2026-11-28. `[sweep]` = Slurm 26016949. `[try]` = a run by hand on an interactive GPU node (the `[try]` node).

What runs in this repository, and what does not:

| Part | Status on 2026-11-28 | Where |
|---|---|---|
| Build of all 24 `ros2srrc` packages and 11 packages of 4 extra repositories | Runs. 35 of 35 built on a CPU node, without the patched MoveIt 2 header. | `[run]` step 2 |
| `/Move` and `/Robmove` with `ros2_control` mock hardware | Runs. PASS for the ABB IRB-120. | `[run]` step 3 |
| The same in Gz Harmonic, server only | Runs. PASS for the ABB IRB-120. | `[run]` step 4 |
| The upstream demo program (`ExecuteProgram.py`, 17 steps) | Runs in both modes, started with the Python of the environment. | `[run]` steps 3 and 4 |
| All 15 robots | Runs. 30 of 30 motion checks and 30 of 30 demo programs PASS (15 robots, 2 modes). | `[sweep]` |
| One gripper configuration (`irb120_2`, Schunk EGP-64, `MoveG`) | Runs in both modes. One try for each mode. | `[try]` |
| Unchanged upstream launch file with Gz GUI and RViz | Runs on an Xvfb display with software OpenGL. One try. | `[try]` |
| Upstream command `ros2 run ros2srrc_execution ExecuteProgram.py` | Fails here: the script asks for `/usr/bin/python3` (Python 3.9). | `[try]` |
| Default RMW of Jazzy (Fast DDS) | Fails here: 3 of 3 runs. Upstream asks for Cyclone DDS. | `[try]` |
| Real ABB or UR robot, multi-arm, grasping of objects | Not run. | section "Not tested" |

## Terms

| Term | Meaning in this digest | Source |
|---|---|---|
| Robot package | A thin package `ros2srrc_ROBOT`: `config/configurations.yaml` and cell URDF files. | `S:packages/README.md:25-49` |
| Configuration | One entry of that file: `ID`, `Name`, `urdf`, `rob`, `ee`. The launch argument `config:=ID` selects it. | `S:packages/ros2srrc_irb120/config/configurations.yaml:4-8` |
| Cell URDF | The robot on its stand, with or without a gripper. It includes the robot macro. | `S:packages/ros2srrc_irb120/urdf/irb120.urdf.xacro:51-110` |
| `bringup` | xacro argument. `false`: the Gz hardware plugin. `true`: the real driver plugin. | `S:ros2srrc_robots/irb120/urdf/irb120_ros2control.xacro:72-87` |
| `/Move` | Action with 6 motion types and one text result. | `S:ros2srrc_data/action/Move.action:1-12` |
| `/Robmove` | Action: absolute tool pose, PTP or LIN. | `S:ros2srrc_data/action/Robmove.action:1-12` |
| `/Robpose` | Topic: current tool pose, each 50 ms. | `X:src/robpose.cpp:96-114` |
| PTP, LIN | Motion commands of the Pilz planner. PTP: each joint moves to its goal. LIN: the tool moves on a straight line. | `X:src/move.cpp:324`, `344` |
| Program | A YAML file with `Specifications` and a `Sequence` of steps. `ExecuteProgram.py` sends one request for each step. | `S:instructions/ProgramExecution.md:28-34` |
| Joint specifications | Limits in degrees. `/Move` checks a MoveJ goal against them before it plans. | `S:ros2srrc_robots/irb120/config/joint_specifications.yaml:2-4`, `X:src/movej.cpp:81-90` |
| Mock hardware | `mock_components/GenericSystem` of `ros2_control`: each command becomes the state. Ours, not upstream. | `I:srrc_lib.py` |
| HOME, WORK, LINE | Poses that our check reads from the demo program of a robot. | `I:srrc_lib.py`, function `demo_reference` |

## Core Architecture

```mermaid
flowchart TD
  CFG["packages/ros2srrc_ROBOT<br/>configurations.yaml, cell URDF"] --> LAUNCH{"ros2srrc_launch<br/>simulation or moveit2"}
  ROB["ros2srrc_robots<br/>macro, meshes, controller and limit files"] --> LAUNCH
  EE["ros2srrc_endeffectors<br/>gripper URDF and controllers"] --> LAUNCH
  SRDF["ros2srrc_moveit<br/>36 SRDF files"] --> LAUNCH
  WORLD["ros2srrc_gz<br/>world, 250 Hz, DART"] --> LAUNCH
  LAUNCH --> GZ["Gz Harmonic<br/>gz_ros2_control: controller manager inside the server"]
  LAUNCH --> MG["move_group<br/>one pipeline: Pilz"]
  LAUNCH --> IF["ros2srrc_execution<br/>move, robmove, robpose"]
  DATA["ros2srrc_data<br/>Move, Robmove, Sequence actions and 9 messages"] --> IF
  PROG["programs/NAME.yaml"] --> EP["ExecuteProgram.py<br/>one /Move request for each step"]
  EP --> IF
  IF -->|"MoveGroupInterface"| MG
  MG -->|"FollowJointTrajectory"| GZ
  IF -->|"GripperCommand"| GZ
  OURS["ours: headless.launch.py<br/>gz sim -s or mock hardware, no RViz"] -.-> MG
  OURS -.-> IF
```

| Directory | Role | Source |
|---|---|---|
| `packages/` | 15 robot packages. Each installs `config/` and `urdf/` only. | `S:packages/ros2srrc_irb120/CMakeLists.txt` |
| `ros2srrc_robots/` | For each robot: macro, meshes, `controller.yaml`, `controller_moveit2.yaml`, `joint_limits.yaml`, `joint_specifications.yaml`, `kinematics.yaml`, `pilz_cartesian_limits.yaml`. | `ls S:ros2srrc_robots/irb120/config` |
| `ros2srrc_endeffectors/` | 8 directories: `ar4gripper`, `egp64`, `gpp5010nc`, `ls_vgr`, `ls_vgr_amrc`, `robotiq_2f85`, `robotiq_epick`, `robotiq_hande`. | `ls` |
| `ros2srrc_moveit/` | One SRDF for each robot and gripper pair. One RViz file. | `ls S:ros2srrc_moveit/config` |
| `ros2srrc_launch/` | 2 launch files: `gazebo/simulation.launch.py` (337 lines), `moveit2/moveit2.launch.py` (612 lines). | `wc -l` |
| `ros2srrc_execution/` | 3 C++ programs (`move`, `robmove`, `robpose`), Python tools, 15 demo programs. | `X:CMakeLists.txt:59-76`, `140-150` |
| `ros2srrc_data/` | 3 actions and 9 generated messages. | `S:ros2srrc_data/CMakeLists.txt:47-60` |
| `ros2srrc_gz/` | 2 worlds: `default.sdf`, `ros2srrc_gz.sdf`. | `ls S:ros2srrc_gz/worlds` |
| `multi-arm/` | Dual-arm launch files and 3 example cells. They have no program execution. | `S:multi-arm/README.md:30-36` |
| `include/` | `move_group_interface_improved.h`: a MoveIt 2 header of the Humble time with one added line. | `S:include/README.md:17` |

## How one request becomes motion

The request goes through 7 stations. Each station can stop it, and the result text names the station.

| Stage | What happens | Source |
|---|---|---|
| 1. Selection | The launch file reads `package:=` and `config:=` from `sys.argv`. It finds the entry in `configurations.yaml`. | `L:moveit2/moveit2.launch.py:67-97`, `138-169` |
| 2. Description | xacro builds the URDF with `EE`, `EE_name` and `prefix`. The `<ros2_control>` tag names the Gz plugin. | `L:moveit2/moveit2.launch.py:205-228`, `S:ros2srrc_robots/irb120/urdf/irb120_ros2control.xacro:70-77` |
| 3. Simulator | `gz sim -r -v 1 WORLD` starts server and GUI. `ros_gz_sim create` spawns the robot from the topic `robot_description`. | `L:moveit2/moveit2.launch.py:185-193`, `249-259` |
| 4. Controllers | After the spawn, two spawners start `joint_state_broadcaster` and `joint_trajectory_controller` (250 Hz, position and velocity commands). | `L:moveit2/moveit2.launch.py:538-556`, `S:ros2srrc_robots/irb120/config/controller.yaml:4-28` |
| 5. Planner | 2 s later `move_group` and RViz start. Pipeline: `pilz_industrial_motion_planner/CommandPlanner`, default `PTP`. | `L:moveit2/moveit2.launch.py:340-365`, `572-589` |
| 6. Interface | 5 s after the spawn, `move`, `robmove` and `robpose` start. Each builds a `MoveGroupInterface` for the group `ROBOT_arm`. | `L:moveit2/moveit2.launch.py:591-609`, `X:src/move.cpp:550-561` |
| 7. Request | `/Move` accepts each goal. A thread reads the action name, computes the target, sets the planner name, plans and executes. | `X:src/move.cpp:189-266`, `297-492` |

The 6 motion types of `/Move`:

| `action` | Input and unit | What the code does | Planner | Source |
|---|---|---|---|---|
| `MoveJ` | 6 or 7 joint angles in degrees | Limit check, then degrees to radians, then `setJointValueTarget`. | PTP | `X:src/move.cpp:310-331`, `X:src/movej.cpp:79-97` |
| `MoveR` | Joint name `jointN` and a relative angle in degrees | Adds the angle to the current joint value. Limit check. | PTP | `X:src/move.cpp:349-370`, `X:src/mover.cpp:92-98` |
| `MoveL` | Vector `x`, `y`, `z` in metres | Adds the vector to the current tool position. The orientation stays. | LIN | `X:src/move.cpp:333-347`, `X:src/movel.cpp:57-59` |
| `MoveROT` | `yaw`, `pitch`, `roll` in degrees | Turns the tool frame. | PTP | `X:src/move.cpp:372-386` |
| `MoveRP` | A point and 3 angles | Turns the tool around the point. | PTP | `X:src/move.cpp:388-402` |
| `MoveG` | 0 to 100 | Converts percent to a finger position. Sends `GripperCommand` goals to the gripper controllers. No MoveIt 2. | none | `X:src/move.cpp:404-452`, `X:src/moveg.cpp:77-85`, `99-134` |

| Result text | Where it comes from |
|---|---|
| `MoveJ:SUCCESS` | `X:src/move.cpp:468` |
| `MoveJ:CANCELED` | `X:src/move.cpp:461` |
| `MoveJ:FAILED. Reason -> Planning failed.` | `X:src/move.cpp:478` |
| `MoveJ:FAILED. Reason -> Execution error.` | `X:src/move.cpp:472` |
| `MoveJ:FAILED. Reason -> For the requested input, the following joints are outside their limit -> [joint1]` | `X:src/movej.cpp:112`, `X:src/move.cpp:484` |

## Default numbers

| Quantity | Value | Source |
|---|---|---|
| Controller rate | 250 Hz | `S:ros2srrc_robots/irb120/config/controller.yaml:4` |
| Simulator step | 0.004 s, real-time factor 1.0, DART physics | `S:ros2srrc_gz/worlds/ros2srrc_gz.sdf:52-60` |
| `/Robpose` period | 50 ms | `X:src/robpose.cpp:97` |
| IRB-120 joint limits for MoveJ | Max (165, 110, 70, 160, 120, 400) degrees. Min (-165, -110, -110, -160, -120, -400). | `S:ros2srrc_robots/irb120/config/joint_specifications.yaml:3-4` |
| IRB-120 joint velocity and acceleration limits | 4.36 to 7.33 rad/s, 17.45 to 29.32 rad/s² | `S:ros2srrc_robots/irb120/config/joint_limits.yaml:2-31` |
| IRB-120 Cartesian limits of the Pilz planner | 1.0 m/s, 2.25 m/s², 1.57 rad/s | `S:ros2srrc_robots/irb120/config/pilz_cartesian_limits.yaml:2-5` |
| `speed` field | Velocity scaling of the request. The docs give the range (0, 1]. The code does not check it. | `S:instructions/RobotOperation.md:48`, `X:src/move.cpp:323` |
| Acceleration scaling | 1.0, fixed at the start of `move` | `X:src/move.cpp:557-558` |
| Trajectory goal tolerance | None: `stopped_velocity_tolerance: 0.0`, `goal_time: 0.0` | `S:ros2srrc_robots/irb120/config/controller.yaml:30-32` |
| Wait for the first joint state | 1 s (the MoveIt 2 default) at the start, 10 s in a request | `X:src/move.cpp:560`, `314` |
| IRB-120 demo program | 17 steps: 3 MoveJ, 2 MoveR, 10 MoveL, 2 MoveROT | `X:programs/irb120_demo.yaml` |

## The 15 robots

Each robot package has one configuration without a gripper (`ee: "none"`). Our sweep used it.
Check = the 6 requests of `I:check_motion.py`. Program = the upstream demo program of the robot.

Sweep over the 15 robots in 2 modes: Slurm 26016949 on a CPU node, 52 min 52 s.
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

| Robot | Configurations with a gripper | Source |
|---|---|---|
| `irb120` | `irb120_2`, `irb120_21` (Schunk EGP-64), `irb120_3` (vacuum gripper `ls_vgr`) | `S:packages/ros2srrc_irb120/config/configurations.yaml` |
| `irb1200`, `irb6640` | `irb1200_2` (EGP-64), `irb6640_2` (Zimmer GPP5010NC) | same file of each package |
| `ur3` | `ur3_2` (Robotiq 2F-85), `ur3_3` (Robotiq Hand-E), `ur3_4` (Robotiq E-Pick) | same |
| `ur3e`, `ur5`, `ur5e`, `ur10`, `ur10e`, `ur16e` | `_2` (Robotiq 2F-85), `_3` (Robotiq Hand-E) | same |
| `iiwa`, `ar4` | `iiwa_2` (Robotiq 2F-85), `ar4_2` (AR4 gripper) | same |
| `irb1600`, `rx160`, `ur20` | None | same |

## Requirements

| Item | Upstream | Here | Source |
|---|---|---|---|
| Operating system | Ubuntu 24.04, `sudo apt` | Our cluster (EL 9, glibc 2.34), no `sudo` | `S:instructions/Installation.md:9` |
| ROS 2 and MoveIt 2 | `ros-jazzy-moveit` | RoboStack: MoveIt 2.12.4 | `S:instructions/Installation.md:36`, `I:pixi.lock` |
| Control | `ros-jazzy-ros2-control`, `-ros2-controllers`, `-gripper-controllers` | RoboStack: 4.49.0, 4.43.0, 4.43.0 | `S:instructions/Installation.md:56-58` |
| Simulator | `gz-harmonic`, `ros-jazzy-ros-gz`, `ros-jazzy-gz-ros2-control` | RoboStack: gz-sim 8.10.0, `ros_gz` 1.0.24, `gz_ros2_control` 1.2.20 | `S:instructions/Installation.md:64-68` |
| RMW | Cyclone DDS | The same: 2.2.4 | `S:instructions/Installation.md:71-73` |
| ABB driver | `abb_ros2` with 4 repositories from `abb.repos` | Only `abb_ros2_msgs`: the build needs `abb_robot_msgs`. | `S:instructions/Installation.md:83-86`, `X:CMakeLists.txt:53` |
| UR driver | `ros-jazzy-ur` | Not installed. Simulation needs no driver. | `S:instructions/Installation.md:95` |
| IFRA packages | `IFRA_ObjectPose`, `ros2_RobotiqGripper` (branch `jazzy`) | The same, plus `IFRA_LinkAttacher` | `S:instructions/Installation.md:101-106`, `S:ros2srrc_gz/worlds/ros2srrc_gz.sdf:49` |
| MoveIt 2 header | Copy the patched file into the include directory | Not necessary | next section |
| Display | Gz GUI and RViz start in each launch file | Not necessary with our launch file | `L:moveit2/moveit2.launch.py:190`, `421-445` |
| GPU | Not named | Not necessary | `[run]`: 0 GPUs |

## The patched MoveIt 2 header

A C++ object without an empty constructor cannot be a global variable that the program fills later.
The Humble code wanted such a global `MoveGroupInterface`. Thus upstream added an empty constructor to the MoveIt 2 header.
The Jazzy code holds a pointer and needs no change of MoveIt 2. The install guide still tells you to copy the file.

| Question | Answer | Evidence |
|---|---|---|
| What is the patch? | One line: `inline MoveGroupInterface(){}`. | `S:include/move_group_interface_improved.h:149`, `S:include/README.md:17` |
| Why did upstream want it? | The program creates a global object one time. Upstream reports 1 to 1.5 s less delay for each request. | `S:include/README.md:21` |
| Does `humble` need it? | Yes. 15 includes of the patched file and 4 global objects. | `humble:ros2srrc_execution/src/move.cpp:54`, `74-75`, `I:check_moveit_header.sh` on `humble` |
| Does `jazzy` need it? | No. 0 includes. 3 `std::unique_ptr<MoveGroupInterface>`, filled with `std::make_unique` in `main`. | `X:src/move.cpp:55`, `78`, `554`, `I:check_moveit_header.sh` |
| Does the guide still ask for it? | Yes: step 5 of the install guide. | `S:instructions/Installation.md:39` |
| Does the RoboStack header have the constructor? | No. | `grep` in `move_group_interface.hpp` of MoveIt 2.12.4 |
| Does the build pass without the patch? | Yes: 35 of 35 packages. | `[run]` step 2 |
| Is the file in `include/` a Jazzy header? | No. It is the same file as on `humble`. It differs from the 2.12.4 header in 214 lines. | `git diff humble jazzy -- include/`, `diff` |
| What did we change in the conda environment? | Nothing. | `I:check_moveit_header.sh` is read-only |

## Differences to `humble`

`git diff --stat humble jazzy`: 274 files changed, 4,902 insertions, 7,128 deletions.

| Topic | `humble` (`84e20d9`) | `jazzy` (`387b262`) | Source |
|---|---|---|---|
| System | Ubuntu 22.04, ROS 2 Humble | Ubuntu 24.04, ROS 2 Jazzy | `Installation.md:9` on both branches |
| Simulator | Gazebo Classic: `gazebo_ros`, `spawn_entity.py` | Gz Harmonic: `ros_gz_sim`, `create` | `humble:ros2srrc_launch/moveit2/moveit2.launch.py:178`, `228`; `L:moveit2/moveit2.launch.py:187`, `250-251` |
| World package | `ros2srrc_gazebo` with `.world` files | `ros2srrc_gz` with `.sdf` files | `git ls-tree` |
| Hardware plugin | `gazebo_ros2_control/GazeboSystem`, built from source at 0.4.6 | `gz_ros2_control/GazeboSimSystem`, binary package | `humble:ros2srrc_robots/irb120/urdf/irb120_ros2control.xacro:75`, `humble:instructions/Installation.md:74-84` |
| MoveIt 2 header | Patched `.h` file, global objects | Stock `.hpp` file, `std::unique_ptr` | section above |
| Planner parameter | `planning_plugin` (one text) | `planning_plugins` (list), request and response adapter lists | `humble:ros2srrc_launch/moveit2/moveit2.launch.py:294-295`, `L:moveit2/moveit2.launch.py:346-364` |
| `MoveG` | A second `MoveGroupInterface` for the gripper | Direct `GripperCommand` goals to the gripper controllers | `humble:ros2srrc_execution/src/move.cpp:75`, `X:src/moveg.cpp:99-134` |
| Real robot launch | `bringup_abb.launch.py`, `bringup_ur.launch.py` | None in `ros2srrc_launch`. The docs still name `bringup.launch.py`. | `git ls-tree`, `S:instructions/ROS2EnvironmentLaunch.md:23-29` |
| Extra IFRA packages | `IFRA_LinkAttacher`, `IFRA_ObjectPose`, `IFRA_LinkPose`, `ros2_RobotiqGripper` | The guide names `IFRA_ObjectPose` and `ros2_RobotiqGripper`. The world also needs `IFRA_LinkAttacher`. | `humble:instructions/Installation.md:114-125`, `S:instructions/Installation.md:101-106` |
| Grippers | 8 directories, with Robotiq 2F-140 | 8 directories: 2F-140 removed, E-Pick added. The README still lists the 2F-140. | `git diff --stat`, `S:README.md:165-175` |
| `Action.msg` | With `attach` and `detach` fields | Without them | `git diff humble jazzy -- ros2srrc_data/msg/Action.msg` |
| Multi-arm | Present | Present, changed for Gz Harmonic | `S:multi-arm/README.md:5` |

## Limits and edge cases

| Limit or edge case | What to do | Source |
|---|---|---|
| Each launch file starts the Gz GUI. `moveit2.launch.py` also starts RViz. No switch exists. | Use `I:launch/headless.launch.py`, or give the upstream file an Xvfb display. | `L:moveit2/moveit2.launch.py:190`, `421-445`, `[try]` |
| The scripts start with `#!/usr/bin/python3` (20 files). | Start them with the Python of the environment. `I:run_program.py` does this. | `X:python/ExecuteProgram.py:1`, `[try]` |
| The gripper controller lookup uses the fixed path `~/dev_ws/src/ros2srrc/...`. In another workspace the launch file starts no gripper controller. | Keep the upstream layout, or use our launch file. | `L:moveit2/moveit2.launch.py:124-130`, `222-225` |
| `move` uses the first robot state without a check. With Fast DDS the state did not come in 1 s, and `move` ended with exit code -11. | Use Cyclone DDS, as upstream says. | `X:src/move.cpp:560`, `S:instructions/Installation.md:70-73`, `[try]` 3 of 3 runs |
| `speed` scales the velocity. The acceleration scaling stays 1.0. A LIN move near a singular pose fails in the planner. | Start LIN moves from a pose like the WORK pose of the demo program. | `X:src/move.cpp:557-558`, `[try]`: "Joint acceleration limit of elbow_joint violated" |
| The trajectory controller claims position and velocity. In Gz the velocity command wins. No loop corrects the end point. | Measure the end error. Slurm 26016526: 1.1e-3 rad. `[run]`: 4.4e-6 rad. | `S:ros2srrc_robots/irb120/config/controller.yaml:21-23`, [`ros2_jazzy.md`](ros2_jazzy.md) |
| The controller checks no goal tolerance. `SUCCESS` does not prove that the arm is at the goal. | Compare `/joint_states` with the goal. `I:check_motion.py` does this. | `S:ros2srrc_robots/irb120/config/controller.yaml:30-32` |
| The action server reports the status `SUCCEEDED` also for a failed request. | Read the result text. | `X:src/move.cpp:473`, `479`, `485` |
| `ExecuteProgram.py` ends with exit status 0 after a failed step. | Read its text output. | `X:python/ExecuteProgram.py:370-375` |
| `ros2srrc_data` generates a `Sequence` action. No program in the tree serves it. | Run sequences with `ExecuteProgram.py`. | `S:ros2srrc_data/CMakeLists.txt:58`, `grep` in `X:src` |
| The launch files publish a static transform `world` to `base_link` with zeros. The URDF has the same chain with a 0.505 m offset. | Our launch file does not publish it. | `L:moveit2/moveit2.launch.py:240-246`, `S:packages/ros2srrc_irb120/urdf/irb120.urdf.xacro:99-110` |
| The launch argument `name="move"` renames all nodes of the `move` process. ROS warns 16 times in one run. | No action. | `L:moveit2/moveit2.launch.py:454`, `476`, `[run]` Gz launch log |
| All gripper files use `position_controllers/GripperActionController`. `ros2_controllers` announces its removal. | It loads in 4.43.0. Plan a change for a later distribution. | `S:ros2srrc_endeffectors/egp64/config/controller.yaml:7`, [`ros2_jazzy.md`](ros2_jazzy.md) |
| A simulated grasp uses the `IFRA_LinkAttacher` plugin, not contact physics. | Do not use these grasps to test grasp stability. | `S:ros2srrc_gz/worlds/ros2srrc_gz.sdf:49` |
| The section "Connecting to Real Robots" is empty. | Read the driver documentation of ABB and UR. | `S:instructions/ROS2EnvironmentLaunch.md:44-50` |
| Multi-arm: 2 arms only, and no program execution. | Send `/Move` goals to each namespace by hand. | `S:multi-arm/README.md:30-36` |
| The multi-arm launch writes `/tmp/multiarm_controller.yaml`. | Two users on one node write the same file. Not run here. | `S:multi-arm/ros2srrc_multiarm/launch/python/tmpCTRLfile.py:231` |
| The install guide installs the ABB driver from the branch `rolling`. | For simulation, build `abb_ros2_msgs` only. | `S:instructions/Installation.md:83` |

## Connection to this repository

Before this step the repository had ROS 2 nodes that send joint targets on a topic.
Now it also has the industrial pattern: request, planner, controller, hardware plugin.

| Repo part | Connection | Status |
|---|---|---|
| [`integrations/ros2/`](ros2.md) (SO-101 lab) | The lab sends joint targets on a topic. `ros2srrc` adds planning, limits, straight lines and a result. | Comparison in `I:README.md` |
| SO-101 behind `/Move` | Needs a URDF with a `<ros2_control>` tag, an SRDF, limit files and a robot package. The arm has 5 joints: pose goals need care. | Open. List in `I:README.md` |
| `fundamentals/closed_loop/` | The lesson explains feedback. The Gz end error here shows a path without a position loop. | Example for the lesson. No code link. |
| [`SIM2REAL.md`](../SIM2REAL.md) | `ros2srrc` shows the "same interface, other hardware plugin" form of sim-to-real. It has no SO-101 and no learned policy. | Pattern only |
| `isaac-sim/` (TurtleBot3 Lime, MoveIt 2 in a container) | Same MoveIt 2 concepts. Here they run without a container. | Comparison only |
| [`exploy.md`](exploy.md) | A learned policy gives joint targets. `joint_trajectory_controller` can take them, with the limits of `ros2_control`. | Idea. Not built. |

## Feynman loop

| Step | Content |
|---|---|
| Summary | You do not send angles to the motors. You send a request. A planner makes a trajectory, a controller follows it, a plugin talks to the robot or to the simulator. The answer is one text. |
| Analogy | The order pad of the restaurant (Overview). The plugin is the door of the kitchen. The same order goes to a real kitchen or to a toy kitchen. |
| Teach-back question | The check sends `MoveJ` with `joint1: 195`. The arm does not move, and no planner runs. Which station stopped the request, and which file holds the number that it used? |
| Answer to check | The `move` node stopped it before planning (`movej.cpp:81-90`). The limit is 165 degrees in `ros2srrc_robots/irb120/config/joint_specifications.yaml`. MoveIt 2 and the controller got no request. The result text is "FAILED ... outside their limit -> [joint1]". The action server reports `SUCCEEDED` anyway. |
| Gap check 1 | Can you say why `MoveJ:SUCCESS` does not prove that the arm is at the goal? If not, read "Limits and edge cases". |
| Gap check 2 | Can you say why the Jazzy branch needs no patched MoveIt 2 header? If not, read "The patched MoveIt 2 header". |
| Gap check 3 | Open: no real robot ran here, and no gripper took an object. |

## Verification

All rows: 2026-11-28, our Slurm cluster, CPU only, glibc 2.34.
Main run: Slurm 26016948, 5 min 11 s, exit code 0. The CPU node had an AMD EPYC 9554, 0 GPUs and no display.
Command: `tools/submit.sh slurms/ros2srrc_build.sh`. Log: the log of Slurm job 26016948.
Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/ros2srrc_build.sh`.

| Step | Check | Result |
|---|---|---|
| 1 | Unit tests of our Python code | 38 passed |
| 2 | Clean `colcon build` of 35 packages with gcc 15.3.0, no patched header | 35 built, 0 failed, 0 skipped. 2 min 13 s. 0 files changed in the submodule. |
| 3 | Mock hardware: 6 requests through `/Move` and `/Robmove` (IRB-120) | PASS. Largest joint error 1.6e-15 rad. Largest tool position error 4.9e-9 m. |
| 3 | Mock hardware: `irb120_demo`, 17 steps | PASS in 19.8 s |
| 4 | Gz Harmonic server: the same 6 requests | PASS. Largest joint error 4.4e-6 rad. Largest tool position error 3.9e-7 m. |
| 4 | Gz Harmonic server: `irb120_demo`, 17 steps | PASS in 19.5 s. Joint error at the end 1.6e-6 rad. |
| 3, 4 | Planner | 5 of 5 planned requests got a plan. The sixth request must fail before planning, and it did. |
| 3, 4 | Time of one request (MoveJ, 20 degrees, `speed` 0.5) | Mock 0.324 s. Gz 0.308 s of simulation time. |
| 5 | Camera sensor in Gz without a display, 3 variants | 3 of 3 gave images. Renderer: llvmpipe (software), OpenGL 4.5, Mesa 25.2.7. |

Other runs on the same day:

| Run | Node | Result |
|---|---|---|
| Slurm 26016526, same script, first version of the check | The same CPU node | Exit code 0. Mock PASS, Gz PASS. Gz joint error of the first MoveJ: 1.1e-3 rad. |
| Slurm 26016949, `SWEEP=1`: 15 robots, mock hardware and Gz | The same CPU node | 30 of 30 motion checks PASS. 30 of 30 demo programs PASS. Gz joint error: 1.1e-7 to 2.0e-3 rad. |
| Fast DDS, mock hardware, 3 runs | The `[try]` node | FAIL, 3 of 3 |
| Gripper configuration `irb120_2`, `MoveG` 50, mock and Gz | The `[try]` node | Both fingers at 0.0135 m of 0.027 m. One try for each mode. |
| Unchanged `moveit2.launch.py` on an Xvfb display | The `[try]` node | Our 6 requests pass. Largest joint error 1.0e-5 rad. One try. |
| `I:check_moveit_header.sh` on the branch `humble` | The `[try]` node | Exit status 1: "the sources need the patched header" |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/ros2srrc.md` | 0 long |

| Not tested | Reason |
|---|---|
| A real ABB or UR robot, `abb_ros2`, `ur_robot_driver` | No hardware. The environment has no driver. |
| The `humble` branch | It needs Gazebo Classic and the patched header. |
| Multi-arm launch files | They build. No run. |
| Grasping an object, `SpawnObject.py`, the link attacher services | The plugin loads. No object test. |
| `MoveROT` and `MoveRP` in our 6 requests | The demo programs use `MoveROT`; they pass. `MoveRP`: no run. |
| Gripper configurations of other robots | One configuration tried (`irb120_2`). |
| The Gz GUI and RViz on a CPU node | The Xvfb try ran on the `[try]` node, a GPU node. |
| The gtest of `linkattacher_test` | We build with `-DBUILD_TESTING=OFF`. |
