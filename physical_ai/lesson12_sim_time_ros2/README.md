# Lesson 12: in software in the loop, the simulator owns the clock

## Overview

A software-in-the-loop (SIL) test runs the robot software against a simulator instead of a robot.
The test repeats only when two rules hold. The simulator publishes the time, and the controller acts on simulator steps.
This lesson builds a small diff-drive simulator and a controller as ROS 2 nodes. Then it breaks the rules and keeps them.

| Item | Value |
|---|---|
| Sources | Isaac Sim, [Software-in-the-Loop (SIL)](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/developing-robots-with-sil-in-isaac-sim/02-software-in-the-loop-sil.html): section "Looking Ahead: SIL vs. HIL" |
| | Isaac Sim, [Using OmniGraph to Drive a Robot](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/developing-robots-with-sil-in-isaac-sim/03-using-omnigraph-to-drive-a-robot-in-isaac-sim.html): sections "Configure the Differential Controller Node" and "Key Points About the Graph" |
| | Going Further, [Simulation Environment and Clock Publisher](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/digital-twin-robotics/06-create-simulation-environment-and-clock-publisher.html): sections "Add and Configure Physics Scene" and "Create ROS clock" |
| | Going Further, [Run Locomotion Policy With Teleoperation](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/digital-twin-robotics/07-run-locomotion-policy-with-teleoperation.html): section "Set up the Controller" |
| | Going Further, [Introducing Simulation Interfaces](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/scalable-multi-robot-scene-workflows-using-ros-simulation-interfaces-standard-in-isaac-sim/06-simulation-interfaces.html): section "Overview" |
| | Going Further, [Simulation Interfaces Test Script](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/scalable-multi-robot-scene-workflows-using-ros-simulation-interfaces-standard-in-isaac-sim/07-simulation-interfaces-test.html): section "Navigation waypoint" |
| | Going Further, [Set Up Additional ROS Features](https://docs.nvidia.com/learning/physical-ai/going-further-with-robotics/latest/scalable-multi-robot-scene-workflows-using-ros-simulation-interfaces-standard-in-isaac-sim/03-setting-up-additional-ros-features.html): section "Create Auto Name Space attribute" |
| | Isaac Sim, [Accessing Data](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/building-your-first-robot-in-isaac-sim/04-accessing-data.html): section "Running and Visualizing in RViz" |
| | Isaac ROS, [Grasp Authoring](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-ros/latest/accelerating-ros-2-with-nvidia-gpu-powered-libraries-and-ai-models/03-grasp-authoring.html): section "Launching Isaac Sim and Loading the Scene" |
| | Isaac Sim, [Setting Up the Jetson Environment](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-sim/latest/leveraging-ros-2-and-hil-in-isaac-sim/03-setting-up-the-jetson-environment.html): section "What You’ll Need" |
| | Isaac ROS, [NITROS](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-ros/latest/an-introduction-to-ai-based-robot-development-with-isaac-ros/05-what-is-nitros.html): section "How NITROS Works" |
| | Agent Bootcamp, [Establish the Cube Link](https://docs.nvidia.com/learning/physical-ai/physical-ai-agent-bootcamp/latest/lab-1-rtx-viewport/establish-the-cube-link.html): section "1. Inspect — Define the Object and Transform Contract" |
| Your file | [`exercise.py`](exercise.py): 13 functions in 3 tasks and 2 extensions |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): the ROS 2 nodes of simulator and controller, the runs, the transport facts, the figures |
| Time | About 2 hours |
| After this lesson | You can make a simulator own the clock. You can run a controller in lockstep. You can record a run and simulate it again, bit for bit. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    S[simulator node: step k] -->|/clock, odom, /tf at k dt| C[controller node, use_sim_time]
    C -->|cmd_vel stamped k dt| S
    S -->|waits at each control step| S
    S -->|applied commands, odom| B[MCAP bag]
    B -->|replay: simulate again| R[same odom, bit for bit]
```

| Term | Meaning in this lesson |
|---|---|
| SIL | Software in the loop: the robot software talks to a simulator instead of a robot |
| sim time | The time of the simulator: step count times the step, here 5 ms |
| `/clock` | The ROS 2 topic of the sim time. A node with `use_sim_time` reads its clock from it. |
| control step | Every 4th simulator step, 50 Hz. The controller acts there. |
| lockstep | The simulator waits at each control step until the command of that step arrives |
| free run | The simulator follows the wall clock and applies the newest command that arrived |
| QoS | Quality of service of a topic: here the history (keep last 10, or keep all) and reliability |
| bag | A recording of ROS 2 messages; here in the MCAP file format |
| frame id | The name of a coordinate frame in TF, for example `odom` or `sim_lidar` |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `ros` (ROS 2 Jazzy from RoboStack: rclpy, tf2_ros, rosbag2 with MCAP). `check.py` starts it with `pixi run`. One test also starts `pora`. |
| Working directory | The repository root |
| Private copy of the NVIDIA pages | Not needed. Only `check.py cite` and `check.py copycheck` read it. |
| Network | Each run draws a ROS domain from 1 to 101 and uses LOCALHOST discovery. Two runs on one machine meet only when they draw the same domain. |
| Background | [`mobile_robotics/sheet02_locomotion`](../../mobile_robotics/sheet02_locomotion/README.md) (diff drive), lesson 00 (records of runs) |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 12
pixi run --frozen -e ros python physical_ai/lesson12_sim_time_ros2/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 14 open tests.
A task ends when that command reports `DONE`. The second command writes your figures to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26043075, 2026-11-30) or from the test that the text names.

### Ex 1: the simulator owns the clock

The simulator steps its physics 200 times a second. The physics scene of the Going Further page does the same ("Time Steps Per Second" 200).
After each step it publishes `/clock`, the odometry and the transform `odom` to `base_link`, all with the same stamp.
The stamp comes from an integer step count, so it never drifts.
The command gets the limits of the Differential Controller node of the OmniGraph page: 2.0 m/s and 3.0 rad/s.
Wheel distance 0.413 m and wheel radius 0.14 m turn it into wheel speeds. Then the robot moves on the exact arc.

The exact arc moves the robot along the chord of its turn. Euler steps would cut the corner of each arc.

```math
\begin{aligned}
x' &= x + \textcolor{#3078db}{v}\,\textcolor{#7d6cc4}{\Delta t}\,\frac{\sin(\textcolor{#3078db}{\omega}\textcolor{#7d6cc4}{\Delta t}/2)}{\textcolor{#3078db}{\omega}\textcolor{#7d6cc4}{\Delta t}/2}\,\cos\!\Big(\theta + \frac{\textcolor{#3078db}{\omega}\textcolor{#7d6cc4}{\Delta t}}{2}\Big)
\\ y' &= y + \textcolor{#3078db}{v}\,\textcolor{#7d6cc4}{\Delta t}\,\frac{\sin(\textcolor{#3078db}{\omega}\textcolor{#7d6cc4}{\Delta t}/2)}{\textcolor{#3078db}{\omega}\textcolor{#7d6cc4}{\Delta t}/2}\,\sin\!\Big(\theta + \frac{\textcolor{#3078db}{\omega}\textcolor{#7d6cc4}{\Delta t}}{2}\Big)
\\ \theta' &= \theta + \textcolor{#3078db}{\omega}\,\textcolor{#7d6cc4}{\Delta t}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{v} &\quad \textcolor{#3078db}{\textbf{speed}\text{: the clamped forward command in m/s}}
\\ \textcolor{#7d6cc4}{\Delta t} &\quad \textcolor{#7d6cc4}{\textbf{step}\text{: 5 ms of sim time}}
\\ \textcolor{#3078db}{\omega} &\quad \textcolor{#3078db}{\textbf{turn rate}\text{: the clamped turn command in rad/s}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/01_differential_drive.py`](../../interactive_math/robotics/01_differential_drive.py).

**Analogy.** A referee with a whistle. The game time runs only on the referee's watch, never on the watches of the players.

**Do.** Fill in `sim_stamp`, `clamp_twist`, `wheel_speeds` and `step_pose`. The node `helpers.SimNode` calls them.
Two traps. Keep the stamp in integers. A turn rate of 0 must give the straight line without a division by zero.

**Observe.** A subscriber with reliable, keep-all QoS gets one `/clock` message for each step (key `clock.received_keep_all`): 2001 messages for 2000 steps.
Each stamp equals $`k \cdot 5`$ ms exactly. The controller node runs with `use_sim_time`, and its clock reads 10 s at the end (key `clock.controller_clock_ns`).
The 10 s of sim time took 0.96 s of wall time (key `clock.wall_seconds`).

![Received /clock messages for two QoS profiles](figures/lesson12_clock.png)

The QoS profile decides if a count holds (key `clock.qos_busy_simulator`). A busy simulator publishes 200 messages with one executor pass for each.
A subscriber with the default profile (keep last 10) receives 76 of them. A reliable keep-all subscriber receives all 200.
The test `test_ex1_step_pose_equals_diffdrive_of_sheet_02` compares `step_pose` with `diffdrive` of sheet 02 in the environment `pora`.

**Teach back.** Why must a SIL simulator publish `/clock` after every physics step, and not on a timer of its own?

<details>
<summary>Model answer</summary>

The nodes compute their time from `/clock`. A message after each step gives each node the exact time of each state.
A timer of its own samples the steps at random points. Then a node sees a time that no state had.

</details>

**Gap check.** A float sum of 0.005 s over 1,000,000 steps does not give 5000 s exactly; `test_ex1_sim_stamp_counts_in_integers` shows it.
Compute $`1{,}000{,}000 \cdot 5{,}000{,}000`$ ns by hand: 5000 s, exactly. Then reread "Create ROS clock" of the Going Further page.
It drives the clock with "On Physics Step" and sets "Reset on Stop".

### Ex 2: the controller acts on simulator steps

The controller answers each odometry message whose stamp lies on a control step, every 20 ms of sim time.
Its command carries that same stamp. The simulator waits at each control step until this command arrives.
This is lockstep. The start order of the processes no longer matters, and neither does the speed of the machine.
The Going Further page asks you to start the controller before the simulation, "otherwise the robot will fall over".
In lockstep the simulator waits for a late controller instead.

**Analogy.** A chess clock. A player moves only after the other player pressed the clock.

**Do.** Fill in `due(t_ns, period_ns)` for the controller and `may_step(step, every, command_step)` for the simulator.
`helpers.run` starts both nodes in one process, with the controller first or late.

**Observe.** Lockstep gives the same path to the last bit when the controller starts first or 0.5 s late (key `lockstep.same_path_both_start_orders`).
The simulator applies exactly 500 commands in 2000 steps (key `lockstep.commands_used`).

![x over sim time for two start orders, lockstep and free run](figures/lesson12_start_order.png)

In free run, a wall-clock timer at 50 Hz sends the commands. The simulator follows the wall clock (key `free_run`).
The first command takes effect at step 4 or 5 of the eight runs, not at step 0 (key `free_run.first_command_step`).
So each free path lies 12 mm to 15 mm away from the lockstep path (key `free_run.max_deviation_from_lockstep_m`).
The free runs also differ among each other by up to 3.0 mm (key `free_run.max_distance_to_free_run_1_m`).
They fall into two groups: the runs whose first command came at step 4, and those at step 5.
A controller that starts 0.5 s late leaves the robot still for 105 steps (key `free_run.first_command_step_controller_late`).
Its path lies up to 0.315 m away from the lockstep path (key `free_run.controller_late_max_deviation_m`).

![Distance of eight free runs to the lockstep path and to free run 1](figures/lesson12_spread.png)

**Teach back.** The test script of the Simulation Interfaces Test page gave different results from run to run. Why?

<details>
<summary>Model answer</summary>

The script paces its commands with wall-clock sleeps, for example `asyncio.sleep(0.05)` between three `cmd_vel` messages.
The simulator steps at its own pace, so the number of steps between two commands changes from run to run.
A sim-time controller in lockstep, or the standard service `/step_simulation`, fixes the steps between two commands.

</details>

**Gap check.** How many simulator steps lie between two commands in lockstep? $`20 / 5 = 4`$.
In free run, count the steps of `free_run.first_command_step` again. Then reread "Overview" of the Introducing Simulation Interfaces page.
It lists `/step_simulation` and the action `/simulate_steps`. They step a paused simulator by a given number of frames.

### Ex 3: record what the simulator applied, then replay

A bag records messages with their time. A replay feeds the recorded commands to a fresh simulator and compares the new odometry with the old one.
The bag must hold the step at which the simulator applied each command. The send time of the controller is not enough.
Then a replay repeats even a free run, bit for bit.

**Analogy.** A chess notation. It records the move and its number, so anyone can play the game again.

**Do.** Fill in `write_bag`, `read_bag` and `replay`. Use `rosbag2_py` with the storage `mcap`.
`replay` gets the update of one simulator step from `helpers.make_step`.

**Observe.** The replay of a free run from its bag gives the recorded odometry bit for bit (key `replay.free_run_replay_equal`).
Two replays agree, and so does the replay of a lockstep run (keys `replay.two_replays_equal` and `replay.lockstep_replay_equal`).
The free-run bag holds 1251 messages in 797,734 bytes (keys `replay.free_run_messages` and `replay.free_run_mcap_bytes`).
A replay with the stamps of the controller misses the path by up to 4.2 mm (key `replay.replay_by_sent_stamp_max_error_m`).

![Distance of two replays to the recorded path](figures/lesson12_replay.png)

`test_ex3_bag_round_trip` checks your bag against the file `metadata.yaml` of rosbag2: the storage and the count of each topic.

**Teach back.** A replay of a recorded test shows another path than the recording. Name the two facts that the bag must hold.

<details>
<summary>Model answer</summary>

Each command that the simulator applied, and the sim-time step at which it applied it.
The wall-clock time of a message or the stamp of the sender does not fix the step.

</details>

**Gap check.** The recorded run changed its applied command 250 times, and the controller sent 249 commands (keys `replay.applied_changes` and `replay.commands_sent`).
Why is the first number one larger? Hint: the simulator applies the command (0, 0) before the first command arrives.

### Source pitfall: a fixed frame is a frame id, not a topic

The Accessing Data page asks you to note the frame id of the lidar, for example `sim_lidar`.
Two steps later it sets the RViz Fixed Frame to the topic name `scan_lidar`. TF knows only frame ids.
`test_pitfall_a_fixed_frame_is_a_frame_id_not_a_topic` looks up both names in a tf2 buffer of the running simulator.
The frame id gives the lidar mount (0.1, 0, 0.3) m, and the topic name raises `LookupException` (key `tf_pitfall`).

### Extension A: namespaces and frame prefixes

Two robots in one simulation need their own topics and their own frames.
A node namespace moves relative topic names, for example `odom` to `/carter1/odom`. A frame id gets no namespace, so it needs a prefix.
The Going Further page names the robots `carter1` and `carter2` with the attribute `isaac:namespace`.

**Do.** Fill in `topic_name(namespace, name)` and `frame_name(prefix, frame)`.
The test compares `topic_name` with the name resolution of rclpy itself.

**Observe.** The graph holds the topics of both robots (key `two_robots.topics`; the results file writes them without the leading slash).
Only robot 1 gets commands. TF puts robot 2 at its spawn pose (0, 2) m and 90 degrees (key `two_robots.world_to_base`).
Robot 2 moves 0 m (key `two_robots.robot2_max_motion_m`).

![Two robots in the world frame](figures/lesson12_two_robots.png)

### Extension B: named poses with request ids

The Agent Bootcamp page compares relative jogs with named poses, and it asks for a request id on each command.
A network can deliver a command twice. A named pose with a request id is idempotent: a repeat changes nothing.
A relative jog adds its step again.
The id matters when a copy arrives late, after a newer request. The test sends such late copies too.

**Do.** Fill in `apply_named` and `apply_jogs`.

**Observe.** In 1000 random streams with repeated requests, the named poses end at the last requested pose every time (key `named_poses`).
The jogs end elsewhere in 685 of the 1000 streams.

### Facts: domain ids, ports and link rate

These facts need no task. `helpers.py` computes them, and `test_facts_safe_domain_ids_match_the_page` is the one facts test.
The port rule of DDS-RTPS gives each domain $`d`$ a block of UDP ports. Participant $`i`$ gets two unicast ports of its own.

```math
\textcolor{#3078db}{p} = \textcolor{#7d6cc4}{7400} + \textcolor{#7d6cc4}{250}\,\textcolor{#168874}{d} + \textcolor{#7d6cc4}{o} + \textcolor{#7d6cc4}{2}\,\textcolor{#168874}{i}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{p} &\quad \textcolor{#3078db}{\textbf{port}\text{: a UDP port of the participant}}
\\ \textcolor{#7d6cc4}{7400} &\quad \textcolor{#7d6cc4}{\textbf{base}\text{: the first port of domain 0}}
\\ \textcolor{#7d6cc4}{250} &\quad \textcolor{#7d6cc4}{\textbf{domain gain}\text{: ports for each domain}}
\\ \textcolor{#168874}{d} &\quad \textcolor{#168874}{\textbf{domain id}\text{: the value of ROS\_DOMAIN\_ID}}
\\ \textcolor{#7d6cc4}{o} &\quad \textcolor{#7d6cc4}{\textbf{offset}\text{: 0, 1, 10 or 11 by port kind}}
\\ \textcolor{#168874}{i} &\quad \textcolor{#168874}{\textbf{participant}\text{: its index in the domain}}
\end{aligned}
```

| Fact | Value | Key or test |
|---|---|---|
| Ports of domain 0, participant 0 | 7400, 7401, 7410, 7411 | key `facts.ports_domain_0` |
| Domain ids whose ports stay out of the Linux ephemeral range 32768 to 60999 | 0 to 101 and 215 to 232 | key `facts.safe_domains`; the Grasp Authoring page names the same ranges |
| Participants of domain 101 below that range | 54 | key `facts.max_participants_domain_101` |
| Participants of domain 232 below port 65535 | 63 | key `facts.max_participants_domain_232` |
| A participant binds the unicast ports of the rule | yes, for a random domain | `test_facts_a_participant_binds_the_unicast_ports_of_the_rule` |
| An uncompressed 640 x 480 RGB stream at 30 fps | 27,648,000 bytes/s | key `facts.image_640x480x3_30fps_bytes_per_s` |
| Gigabit Ethernet | 125,000,000 bytes/s | key `facts.gigabit_ethernet_bytes_per_s` |

The Jetson page says that Wi-Fi will not suffice for HIL. One raw camera stream already takes 22 % of a gigabit link (key `facts.image_share_of_gigabit`).

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| Which node owns the time in a SIL test, and how do the other nodes read it? | Lesson 14: the real SO-101 loop has no such clock |
| What must a bag hold so that a replay repeats a run? | Lesson 13: a dataset records actions with frame indices |
| Why does a frame id need a robot prefix, while a topic name gets the namespace by itself? | Multi-robot tasks |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Isaac Sim, Using OmniGraph to Drive a Robot | Isaac Sim, the Nova Carter asset and the OmniGraph Action Graph | Isaac Sim does not install on these nodes (lesson 00). Our simulator node does the same job in Python. |
| Isaac Sim, Accessing Data | RViz and the lidar of Isaac Sim | No display. A tf2 buffer does the lookup that RViz does. |
| Going Further, Introducing Simulation Interfaces | The service `/step_simulation` of `simulation_interfaces` | The package is not in the environment `ros` yet. Our lockstep uses the stamp of the command instead. |
| Going Further, Run Locomotion Policy With Teleoperation | The H1 policy and teleoperation | Isaac Sim and a keyboard |
| Isaac ROS, NITROS | Handles instead of copies between nodes | NITROS needs Isaac ROS containers and a GPU. rclpy has no intra-process path. |
| Isaac Sim, Setting Up the Jetson Environment | HIL on a Jetson over Ethernet | No Jetson |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `sim_stamp(step, dt_ns)` | Ex 1 | `(sec, nanosec)` of step `step` |
| `clamp_twist(v, w, v_max, w_max)` | Ex 1 | `(v, w)` inside the limits |
| `wheel_speeds(v, w, track, radius)` | Ex 1 | `(left, right)` in rad/s |
| `step_pose(pose, v, w, dt)` | Ex 1 | `(x, y, theta)` on the exact arc |
| `due(t_ns, period_ns)` | Ex 2 | `True` on a control step |
| `may_step(step, every, command_step)` | Ex 2 | `True` if the simulator may advance |
| `write_bag(path, records)` | Ex 3 | The number of messages written to an MCAP bag |
| `read_bag(path)` | Ex 3 | `[(topic, message, t_ns), ...]` |
| `replay(applied, n_steps, dt_ns, pose0, step)` | Ex 3 | Rows `(t_ns, x, y, theta)` of steps 0 to `n_steps` |
| `topic_name(namespace, name)` | Extension A | The resolved topic name |
| `frame_name(prefix, frame)` | Extension A | `prefix/frame` |
| `apply_named(requests, home, offsets)`, `apply_jogs(...)` | Extension B | The final target |

Public helpers for later lessons. Load them with `course.sibling("12", "helpers")`. They need the environment `ros`.

| Name | Contract |
|---|---|
| `run(mod, steps=..., lockstep=True, controller_delay_s=0.0)` | One run of simulator and controller; returns the odometry log, the applied commands and the clock stamps |
| `make_step(mod)` | The update of one simulator step: clamp, wheel speeds, exact arc |
| `rtps_ports(domain, participant)`, `safe_domains()` | The DDS-RTPS port rule |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 12` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 12 step_pose` | Prints our solution of one function |
| `pixi run --frozen -e ros python physical_ai/lesson12_sim_time_ros2/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 12` | `DONE`: 16 passed in 7.4 s (job 26043075) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 12` | `OPEN`: 14 open, 2 passed, 0 failed (job 26043075) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 12` | 5 PNG files and `results.json` (job 26043075) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 12` | 14 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 12` | 0 findings |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 12` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="12 13 14" slurms/physical_ai.sh` | Job 26043075: status 0 |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson12_sim_time_ros2/README.md` | 0 `long` findings |
| Formula cards | `python3 tools/formula_check.py check physical_ai/lesson12_sim_time_ros2/README.md` | 0 errors |

| Not tested | Reason |
|---|---|
| Two simulator processes on two machines | The tests keep DDS on one machine (LOCALHOST discovery) |
| The default QoS loss as a test | The count depends on the machine; `run.py` measures it, and the README reports it |
| Free-run spread as a test | It depends on the load of the machine; the tests assert only the lockstep properties |
