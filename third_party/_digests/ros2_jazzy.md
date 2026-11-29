# ROS 2 Jazzy Jalisco (`jazzy`)

## Overview

Plain words: ROS 2 comes in releases. One release is a "distribution" and has a name.
`jazzy` is the distribution of May 2024. It gets fixes until May 2029.
The packages of one distribution fit together: MoveIt 2, `ros2_control`, the simulator bridge.
The packages of two distributions do not fit together. Thus you select one distribution and stay on it.

Analogy (ours): a distribution is one edition of a set of school books.
The exercise book gives page numbers. They are correct only if all books are from the same edition.

| Item | Value | Source |
|---|---|---|
| Name | Jazzy Jalisco, "the tenth release of ROS 2" | `[D2]` line 15 |
| Release date | May 23, 2024 | `[D1]` lines 128-129 |
| End of life | May 2029 | `[D1]` line 131, `[R1]` line 1088 |
| Tier 1 platforms | Ubuntu 24.04 (Noble) on amd64 and arm64. Windows 10 on amd64. | `[D2]` lines 26-27 |
| Tier 2 platform | RHEL 9 on amd64 | `[D2]` line 31 |
| Python | 3.12.3 on Ubuntu 24.04. 3.9.16 on RHEL 9. Minimum: 3.8. | `[D2]` lines 89, 112 |
| C++ | Minimum: C++17 | `[D2]` line 88 |
| Default RMW | `rmw_fastrtps_cpp` (eProsima Fast DDS 2.14.0) | `[D2]` lines 69, 80, 124 |
| Other Tier 1 RMW | `rmw_cyclonedds_cpp` (Eclipse Cyclone DDS 0.10.4), `rmw_connextdds` | `[D2]` lines 71, 122 |
| Simulator | Gazebo Harmonic: "the recommended Gazebo release" | `[D2]` lines 102, 170 |
| Our install | Channel `robostack-jazzy`, Python 3.12.16, conda packages, no `sudo` | `integrations/ros2srrc/pixi.lock` |

Citation keys: `[D1]` to `[G3]` are the rows of the table "Sources" at the end.
`S:` = `third_party/ros2srrc/` (branch `jazzy`, `387b262`). `[run]` = Slurm job 26016948 on 2026-11-28.
`[try]` = a run by hand on the node `max-wng012` on 2026-11-28.

What runs in this repository, and what does not:

| Part | Status on 2026-11-28 | Where |
|---|---|---|
| ROS 2 Jazzy core: nodes, topics, bags | Runs. | pixi environment `ros`, [`ros2.md`](ros2.md) |
| MoveIt 2, `ros2_control`, Gz Harmonic | Runs without a display on a CPU node. | [`integrations/ros2srrc/`](../../integrations/ros2srrc/README.md), `[run]` |
| MoveIt 2 with the default RMW (Fast DDS) | Fails here: 3 of 3 runs. Cyclone DDS passes. | `[try]`, section "RMW" |
| Camera sensor in Gz without a display | Runs with software rendering (llvmpipe). | `[run]` step 5 |
| `ros2 run` of a script with `#!/usr/bin/python3` | Fails here. That path is Python 3.9 on Maxwell. | `[try]`, section "Python" |
| RViz, Gz GUI | Not started. | - |
| A real robot, a real-time kernel | Not here. | - |

## Terms

| Term | Meaning in this digest | Source |
|---|---|---|
| Distribution | One release of ROS 2 with one fixed set of package versions. | `[D1]` |
| LTS | Long-term support: a distribution with 5 years of fixes. The releases of even years are LTS: Humble, Jazzy. | `[R1]` lines 47-52, 65-67 |
| EOL | End of life: the date after which a distribution gets no fix. | `[D1]` line 116 |
| Tier | Level of platform support. Tier 1: tests run often, and an error there can delay a release. | `[R1]` lines 77-81, `[D2]` lines 22-33 |
| RMW | "ROS middleware": the layer that sends messages. A node selects it with `RMW_IMPLEMENTATION`. | `[D8]` line 29, `[D5]` lines 84-88 |
| DDS | The network standard behind most RMW layers. Fast DDS and Cyclone DDS implement it. | `[D4]` lines 8-10 |
| RoboStack | The project that builds ROS packages for conda. Channel: `robostack-jazzy`. | [`ros2.md`](ros2.md) |
| Gz Harmonic | The Gazebo release for Jazzy. Command: `gz sim`. Library here: gz-sim 8.10.0. | `[D2]` line 170, `[G2]` line 9, `conda-meta/gz-sim8-*.json` |
| Gazebo Classic | The old simulator (version 11). ROS 2 Humble lists it. It is a different program. | `[D7]` line 102, `[D6]` line 23 |
| Vendor package | A ROS package that only brings one Gazebo library, for example `gz_sim_vendor`. | `[D2]` lines 172-181 |
| `ros2_control` | The framework between controllers and hardware. Its core is the controller manager. | `[G1]` line 11, `[C1]` lines 30-34 |
| Hardware plugin | The part of `ros2_control` that talks to one robot or simulator. | `[G1]` lines 104-106 |
| MoveIt 2 | The motion planning framework. Its server node is `move_group`. | `S:ros2srrc_launch/moveit2/moveit2.launch.py:392-395` |
| Planning pipeline | One planner plugin with its request and response adapters. | `[M1]` lines 12-37 |

## Core Architecture

```mermaid
flowchart TD
  RS["RoboStack conda packages<br/>build 25, Python 3.12"] --> CORE["ROS 2 Jazzy core<br/>rclcpp 28.1.22, rclpy 7.1.12, launch 3.4.12"]
  CORE --> RMW{"RMW_IMPLEMENTATION"}
  RMW -->|"default"| FAST["rmw_fastrtps_cpp 8.4.4<br/>fails here with MoveIt 2"]
  RMW -->|"used here"| CYC["rmw_cyclonedds_cpp 2.2.4"]
  CORE --> MV["MoveIt 2.12.4<br/>move_group, Pilz planner"]
  CORE --> CM["ros2_control 4.49.0<br/>controller manager"]
  MV -->|"FollowJointTrajectory action"| JTC["joint_trajectory_controller 4.43.0"]
  CM --> JTC
  CM --> HW{"hardware plugin"}
  HW -->|"no simulator"| MOCK["mock_components/GenericSystem"]
  HW -->|"simulator"| GZP["gz_ros2_control/GazeboSimSystem 1.2.20"]
  GZP --> GZ["Gz Harmonic<br/>gz-sim 8.10.0, server only"]
  GZ <-->|"ros_gz_bridge 1.0.24: /clock"| CORE
```

The version numbers come from `conda-meta/` of the installed environment (`install_env.sh` prints them).

## Support window

Plain words: an LTS distribution lives 5 years. A distribution between two LTS releases lives 18 months.
Source of the rule: `[R1]` lines 50 and 58.

| Distribution | Release date | EOL date | Source |
|---|---|---|---|
| Humble Hawksbill | May 23, 2022 | May 2027 | `[D1]` lines 138-141 |
| Iron Irwini | May 23, 2023 | December 4, 2024 | `[D1]` lines 133-136 |
| Jazzy Jalisco | May 23, 2024 | May 2029 | `[D1]` lines 128-131 |
| Kilted Kaiju | May 23, 2025 | December 2026 | `[D1]` lines 123-126 |
| Lyrical Luth | May 22, 2026 | May 2031 | `[D1]` lines 118-121 |

| Fact for this repository | Detail | Source |
|---|---|---|
| Time left | On 2026-11-28 Jazzy has 30 months of support left. Humble has 6 months. | Our count from the table |
| A newer LTS exists | Lyrical Luth. `ros2srrc` has no branch for it: `humble`, `humble-gzfortress`, `jazzy`. | `git ls-remote` on 2026-11-28 |
| RoboStack build for Python 3.12 | Build 25, dated 2026-10-08. Our lock file pins it. | `conda-meta/ros2-rclcpp-*.json` |
| RoboStack build for Python 3.14 | Build 31, dated 2026-11-20: `ros2-rclcpp-28.1.23-np2py314h53a0733_31`. | `pixi search ros2-rclcpp` |
| Why we keep Python 3.12 | It is the Python of Jazzy on Ubuntu 24.04. The root environment `ros` uses it too. | `[D2]` line 112, root `pixi.toml` |
| Package names | RoboStack now names packages `ros2-NAME`. `ros-jazzy-NAME` is an alias that depends on it. | `conda-meta/ros-jazzy-moveit-*.json` |

## Jazzy and Gz Harmonic

Plain words: before Jazzy you selected a Gazebo version yourself. Jazzy names one: Harmonic.

| Fact | Detail | Source |
|---|---|---|
| One Gazebo for each ROS release | "For every ROS 2 release, there will be a recommended, supported Gazebo release." | `[D2]` lines 168-170 |
| The pair | Jazzy with Harmonic. The `ros_gz` branch is `jazzy`. | `[D2]` line 170, `[G2]` line 9 |
| Humble | Its table lists Gazebo Classic 11 and Gazebo Fortress. `ros_gz` pairs Humble with Fortress. | `[D7]` lines 102-104, `[G2]` line 5 |
| Other pairs | Possible, but "not as well tested or integrated". | `[D2]` line 203 |
| Vendor packages | A package depends on `gz_sim_vendor`. Then it calls `find_package(gz-sim8)`. | `[D2]` lines 172-197 |
| Example in our build | `linkattacher_ros2` does this. It builds here. | `IFRA_LinkAttacher/linkattacher_ros2/CMakeLists.txt`, `[run]` step 2 |
| Bridge | `ros_gz_bridge` copies Gz topics to ROS 2. The robot needs `/clock`. | `S:ros2srrc_launch/moveit2/moveit2.launch.py:195-201` |
| Control | `gz_ros2_control` runs the controller manager inside the Gz server. | `[G1]` line 11 |
| Server only | `gz sim -s` starts no GUI. Our launch file uses it. | `integrations/ros2srrc/launch/headless.launch.py` |
| Camera without a display | `gz sim -s --headless-rendering` gave 160 x 120 images on a CPU node. Renderer: llvmpipe. | `[run]` step 5 |

Gz has two ways to move a joint from `ros2_control`:

| Command interface | What Gz does | Source |
|---|---|---|
| Velocity | "The velocity requested by the controller is applied directly to the joint as is." | `[G1]` line 479 |
| Position | Gz computes a velocity: gain x position error x update rate. Default gain: 0.1. | `[G1]` lines 217-218, 482-484 |
| Both claimed | The velocity command wins. The code tests `VELOCITY` first. | `[G3]` lines 783-797 |

`ros2srrc` claims both interfaces (`S:ros2srrc_robots/irb120/config/controller.yaml:21-23`).
Thus its Gz joints integrate the planned velocity. No position loop corrects the end point.
Measured in Gz after a move of 0.349 rad: 1.1e-3 rad in Slurm 26016526 (0.31 % of the move).
The same step in `[run]` ended 1.0e-6 rad from the goal. Mock hardware: 1.3e-15 rad.
Over the 15 robots (Slurm 26016949) the largest Gz joint error of a check was 1.1e-7 to 2.0e-3 rad.

## Changes since Humble that matter for this build

### `ros2_control`

| Change (Humble to Jazzy) | Effect here | Source |
|---|---|---|
| The controller manager reads the URDF from the topic `robot_description`. The `description` parameter is gone. | Our mock launch starts `robot_state_publisher` and gives no URDF to `ros2_control_node`. Log: "Subscribing to '/robot_description' topic". | `[C1]` lines 34, 92, `[try]` |
| Controllers ignore the global arguments of the process. The guide says: use `--param-file` of the spawner. | No change was necessary. Controller manager 4.49.0 passes its own `--params-file` to each controller. The one YAML file of upstream works. | `[C1]` lines 13-14, `[run]` launch log |
| Each joint of the `<ros2_control>` tag must be in the URDF. Mimic joints use the URDF `<mimic>` tag. | It matters for the grippers. Not tested here. | `[C1]` lines 44-50 |
| `position_controllers/GripperActionController` "will be removed". The new one: `parallel_gripper_action_controller/GripperActionController`. | All 6 gripper files of `ros2srrc` use the old type. They load in Jazzy 4.43.0. | `[C3]` line 9, `S:ros2srrc_endeffectors/egp64/config/controller.yaml:7` |
| `joint_trajectory_controller`: it always holds the position at activation. It now uses the tolerances of an action goal. | The upstream file sets `goal_time: 0.0`. The controller reports success without a check of the end error. | `[C3]` lines 19, 24, `S:ros2srrc_robots/irb120/config/controller.yaml:30-32` |
| The controller manager tries the real-time scheduler `SCHED_FIFO` on each kernel. | Log on the cluster: "Could not enable FIFO RT scheduling policy ... Operation not permitted". The checks pass. | `[C2]` line 52, `[run]` launch log |
| The spawner argument `--controller-type` is gone. The type is in the YAML file. | The upstream files give the type in YAML. | `[C2]` line 86, `S:ros2srrc_robots/irb120/config/controller.yaml:6-10` |

### MoveIt 2

| Change | Effect here | Source |
|---|---|---|
| All headers have the extension `.hpp`. The `.h` files give a deprecation message. | The `jazzy` sources include `move_group_interface.hpp`. The `humble` sources include a patched `.h` file. | `[M1]` line 6, `S:ros2srrc_execution/src/move.cpp:55` |
| The pipeline has a list `planning_plugins`. Before: one `planning_plugin`. | Upstream changed the key. | `[M1]` lines 12-17, `S:ros2srrc_launch/moveit2/moveit2.launch.py:345-348` |
| Request adapters and response adapters are two lists. | Upstream gives 4 request adapters and 2 response adapters. | `[M1]` lines 18-37, `S:ros2srrc_launch/moveit2/moveit2.launch.py:353-363` |
| `std::expected` is not in ROS 2 yet. `rcpputils` brings `tl::expected`. | MoveIt 2.12.4 exports `tl::expected`. Upstream adds a CMake alias. Build note: "Package 'tl_expected' is deprecated". | `[D2]` lines 511-516, `S:ros2srrc_execution/CMakeLists.txt:29-34`, `[run]` build log |
| No patched MoveIt header | `jazzy` holds the interface in a `std::unique_ptr`. The conda header stays unchanged. | [`ros2srrc.md`](ros2srrc.md), `integrations/ros2srrc/check_moveit_header.sh` |

### launch

| Change | Effect here | Source |
|---|---|---|
| The Jazzy release notes list no change of `launch`. | None. | `[D2]`, search for "launch" |
| Iron deprecates `LaunchConfigurationEquals`. `PythonExpression` can import modules. New: `LaunchLogDir`. | The `ros2srrc` launch files use none of them. | `[D3]` lines 311-342, 618-627 |
| Gz start | Jazzy: include `ros_gz_sim/launch/gz_sim.launch.py` with `gz_args`. Humble branch: `gazebo_ros/launch/gazebo.launch.py`. | `S:ros2srrc_launch/moveit2/moveit2.launch.py:185-193`, `humble:ros2srrc_launch/moveit2/moveit2.launch.py:178` |
| Robot spawn | Jazzy: `ros_gz_sim create`. Humble branch: `gazebo_ros spawn_entity.py`. | `S:ros2srrc_launch/moveit2/moveit2.launch.py:249-259`, `humble:` same file, line 228 |
| Arguments | Upstream reads `package:=` and `config:=` from `sys.argv`. It declares no launch argument. | `S:ros2srrc_launch/moveit2/moveit2.launch.py:67-72` |

### RMW

| Fact | Detail | Source |
|---|---|---|
| Default | Fast DDS in Humble, Iron and Jazzy. No change. | `[D7]` line 67, `[D3]` line 67, `[D2]` line 69, `[D4]` line 16 |
| Selection rule | With more than one RMW installed, Fast DDS is the default. `RMW_IMPLEMENTATION` selects another one. | `[D5]` lines 84-88 |
| Discovery (Iron) | `ROS_AUTOMATIC_DISCOVERY_RANGE` is new. Iron deprecates `ROS_LOCALHOST_ONLY`. | `[D3]` lines 211-222 |
| Our setting | `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` and one `ROS_DOMAIN_ID` for each Slurm job. | `integrations/ros2srrc/env.sh` |
| Upstream advice | Use Cyclone DDS "to fix cycle time issues in jazzy-moveit". | `S:instructions/Installation.md:70-73` |
| Our test with Fast DDS | 3 runs, 3 failures. 2 times the `move` node got no joint state in 1 s and stopped with exit code -11. 1 time a goal got no result in 120 s. | `[try]`, logs `mock_fastdds*/launch.log` |
| Our test with Cyclone DDS | Each run passed. | `[run]`, `[try]` |
| Other RMW | Zenoh is a non-DDS RMW. Not tried here. | `[D4]` line 12 |

### Python

| Fact | Detail | Source |
|---|---|---|
| Jazzy on Ubuntu 24.04 | Python 3.12.3: the system Python is the ROS Python. | `[D2]` line 112 |
| Maxwell (EL 9) | `/usr/bin/python3` is Python 3.9.25. The conda environment has Python 3.12.16. | `[try]` `/usr/bin/python3 --version` |
| Effect | 20 `ros2srrc` scripts start with `#!/usr/bin/python3`. `ros2 run` then loads `rclpy` with Python 3.9 and stops. | `S:ros2srrc_execution/python/ExecuteProgram.py:1`, `[try]` |
| Error text | `ModuleNotFoundError: No module named 'rclpy._rclpy_pybind11'` | `[try]` log `mock_try2/program.log` |
| What we do | We start the installed script with the Python of the environment. | `integrations/ros2srrc/run_program.py` |

## RoboStack on Maxwell: what we measured

| Question | Result | Evidence |
|---|---|---|
| Is a separate pixi workspace possible? | Yes. 903 conda packages (384 ROS packages), 0 PyPI packages, 11 GB. | `integrations/ros2srrc/pixi.lock`, `du -sh` |
| Which glibc does the lock file need? | 2.28 or newer (the pixi default). The nodes have 2.34. | `pixi.lock` line 7, `ldd --version` |
| Do the binaries fit together without a pin? | No. `ros2-ros-gz-bridge` 1.0.24 and `ros2-gz-ros2-control` 1.2.20 link `libabsl_*.so.2605.0.0`. They declare no abseil dependency. The solver installed abseil 20260817. | `ldd`, `conda-meta/*.json` |
| Error without the pin | `parameter_bridge: error while loading shared libraries: libabsl_hash.so.2605.0.0` | `[try]` log `gz_try1/launch.log` |
| Fix | One line in the manifest: `libabseil = "20260526.*"`. | `integrations/ros2srrc/pixi.toml` |
| Check after the fix | `ldd` on 1,913 libraries and programs of the environment: 0 lines with "not found". | `[try]` |
| Compiler | gcc 15.3.0 and CMake 4.5.1 from conda-forge. CMake warns: "Compatibility with CMake < 3.10 will be removed". | `[run]` build log |
| Time | `pixi install`: 2 min 5 s. Clean `colcon build` of 35 packages: 2 min 13 s on 16 CPUs. | `[try]`, `[run]` |

## Feynman loop

| Step | Content |
|---|---|
| Plain words | A distribution is one fixed set of package versions. Jazzy is the set of May 2024. It pairs with Gz Harmonic. Code for Humble needs changes, because package names, plugin names and parameter names changed. |
| Analogy | The school book edition (Overview). A second analogy: the RMW is the postal service. The letters are the same; one service lost our letters, a second one did not. |
| Teach-back question | The upstream guide sets `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`. Jazzy has a default RMW. What is the default, what happened here with it, and how did we see it? |
| Answer to check | The default is Fast DDS (`rmw_fastrtps_cpp`). With it the `move` node got no joint state in 1 s: "Failed to fetch current robot state". The node stopped with exit code -11, and `/Move` did not answer. With Cyclone DDS all checks passed. |
| Gap check 1 | Can you say why the Humble branch of `ros2srrc` does not build in this environment? If not, read the section "MoveIt 2" and [`ros2srrc.md`](ros2srrc.md). |
| Gap check 2 | Can you say which of the two command interfaces moves a Gz joint of `ros2srrc`? If not, read "Jazzy and Gz Harmonic". |
| Gap check 3 | Open: we did not find the cause of the Fast DDS failure. We measured the effect only. |

## Verification

All rows: 2026-11-28, DESY Maxwell, glibc 2.34.

| Check | Command or evidence | Result |
|---|---|---|
| Environment and build | `sbatch slurms/ros2srrc_build.sh`, steps 1 and 2 | `[run]`: 38 tests passed. 35 of 35 packages built. |
| MoveIt 2 and `ros2_control`, mock hardware | Same job, step 3 | PASS |
| MoveIt 2 and Gz Harmonic, server only | Same job, step 4 | PASS |
| All 15 robots of `ros2srrc`, both modes | Slurm 26016949 (`SWEEP=1`) | 30 of 30 motion checks PASS. 30 of 30 demo programs PASS. |
| Camera sensor without a display | Same job, step 5 | 3 of 3 variants gave images. Renderer: llvmpipe, OpenGL 4.5, Mesa 25.2.7. |
| Fast DDS | `RMW_IMPLEMENTATION=rmw_fastrtps_cpp bash integrations/ros2srrc/run_check.sh mock`, 3 times | FAIL, 3 of 3 |
| Shared libraries | `ldd` on each file of the list, then `grep "not found"` | 0 lines after the abseil pin |
| Sources of this digest | `curl` of the files in the table "Sources" on 2026-11-28 | Each row gives the commit that we read. |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/ros2_jazzy.md` | 0 long |

| Not verified | Reason |
|---|---|
| The cause of the Fast DDS failure | We measured 3 failures. We did not debug the middleware. |
| Zenoh, Connext | Not installed. |
| RoboStack build 31 with Python 3.14 | Our manifest pins Python 3.12. |
| Ubuntu 24.04 with `apt` packages | No such machine here. The version numbers of `apt` can differ from RoboStack. |
| The rendered pages of docs.ros.org | See the note below the table "Sources". |

## Sources

| Key | Page | Source file that we read | Commit |
|---|---|---|---|
| `[D1]` | <https://docs.ros.org/en/jazzy/Releases.html> | `source/Releases.rst` of <https://github.com/ros2/ros2_documentation>, branch `jazzy` | `aa1ff893b0` |
| `[D2]` | <https://docs.ros.org/en/jazzy/Releases/Release-Jazzy-Jalisco.html> | `source/Releases/Release-Jazzy-Jalisco.rst`, same repository | `aa1ff893b0` |
| `[D3]` | <https://docs.ros.org/en/jazzy/Releases/Release-Iron-Irwini.html> | `source/Releases/Release-Iron-Irwini.rst` | `aa1ff893b0` |
| `[D4]` | <https://docs.ros.org/en/jazzy/Installation/RMW-Implementations.html> | `source/Installation/RMW-Implementations.rst` | `aa1ff893b0` |
| `[D5]` | <https://docs.ros.org/en/jazzy/Concepts/Intermediate/About-Different-Middleware-Vendors.html> | `source/Concepts/Intermediate/About-Different-Middleware-Vendors.rst` | `aa1ff893b0` |
| `[D6]` | <https://docs.ros.org/en/jazzy/Tutorials/Advanced/Simulators/Gazebo/Gazebo.html> | `source/Tutorials/Advanced/Simulators/Gazebo/Gazebo.rst` | `aa1ff893b0` |
| `[D7]` | <https://docs.ros.org/en/jazzy/Releases/Release-Humble-Hawksbill.html> | `source/Releases/Release-Humble-Hawksbill.rst` | `aa1ff893b0` |
| `[D8]` | <https://docs.ros.org/en/jazzy/How-To-Guides/Working-with-multiple-RMW-implementations.html> | `source/How-To-Guides/Working-with-multiple-RMW-implementations.rst` | `aa1ff893b0` |
| `[R1]` | REP 2000, "ROS 2 Releases and Target Platforms" | `rep-2000.rst` of <https://github.com/ros-infrastructure/rep>, branch `master` | `11ca24a41f` |
| `[C1]` | `ros2_control` migration guide "Humble to Jazzy" | <https://github.com/ros-controls/ros2_control/blob/jazzy/doc/migration.rst> | `6f85954fc0` |
| `[C2]` | `ros2_control` release notes "Humble to Jazzy" | <https://github.com/ros-controls/ros2_control/blob/jazzy/doc/release_notes.rst> | `6f85954fc0` |
| `[C3]` | `ros2_controllers` migration guide "Humble to Jazzy" | <https://github.com/ros-controls/ros2_controllers/blob/jazzy/doc/migration.rst> | `59aaadd757` |
| `[M1]` | MoveIt 2 migration notes | <https://github.com/moveit/moveit2/blob/jazzy/MIGRATION.md> | `daf89d3031` |
| `[G1]` | `gz_ros2_control` documentation | <https://github.com/ros-controls/gz_ros2_control/blob/jazzy/doc/index.rst> | `5bd7d79825` |
| `[G2]` | `ros_gz` README, table of ROS and Gazebo pairs | <https://github.com/gazebosim/ros_gz/blob/jazzy/README.md> | `018ed089f9` |
| `[G3]` | `gz_ros2_control` source | <https://github.com/ros-controls/gz_ros2_control/blob/jazzy/gz_ros2_control/src/gz_system.cpp> | `5bd7d79825` |

Note on docs.ros.org: the site answered `defuddle parse URL --md` with a bot check page (Anubis), not with the page.
We did not go around the check. docs.ros.org builds its pages from the repository `ros2/ros2_documentation`.
We read these source files with `curl` from GitHub. The line numbers are the lines of the source files.
