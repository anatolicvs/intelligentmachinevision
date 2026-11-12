# Robot Autonomy Software

Source: <https://porabook.com/book/software/>. Getting started, before Part I.
Notebook folder: none.

## Core Idea

An autonomy stack is many software components that run concurrently and exchange data.
The chapter presents the Robot Operating System (ROS) as the de facto standard to connect them.
ROS is not an operating system. It is middleware: tools, libraries and conventions for modular, distributed robot software.
Keep one mental model: a graph. Nodes compute, topics carry messages, and no node knows the other nodes.
The chapter is an orienting overview, not a tutorial. It states that ROS changes and that alternatives exist.

## Chapter Map

```mermaid
flowchart TD
    A[Why robot software is different: concurrency, devices, modularity, shared libraries] --> B[Need for robotics middleware]
    B --> C[History: STAIR 2007, Willow Garage, ROS 1.0 in 2010, OSRF 2012]
    C --> D[ROS 2: DDS, real-time, security, quality of service]
    B --> E[Design philosophy: peer-to-peer, multi-language, tools-based, thin, open-source]
    E --> F[Core concepts]
    F --> F1[Node: one process]
    F --> F2[Message and topic: publish and subscribe]
    F --> F3[Service: request and response]
    F --> F4[Package: unit of code organization]
    F --> G[Software as the glue of autonomy]
```

| Section | What it establishes |
|---|---|
| Why robot software is different | Four requirements: multitasking, device control, object-oriented abstraction, community libraries. |
| A brief history of ROS | From the Stanford STAIR project to Open Robotics. Why ROS 2 replaced ROS 1. |
| Design philosophy of ROS | Five principles. |
| Core ROS concepts | Nodes, messages, topics, services, packages. |
| Software as the glue | Autonomy runs as a distributed graph of asynchronous components. |

## Key Results

The chapter has no equations. Its results are concepts.

| Name | What the chapter says | When to use it |
|---|---|---|
| Middleware | ROS gives communication, configuration and coordination. It is not an operating system. | To connect many processes or machines. |
| Node | One executable process with one well-defined function. A system has many nodes. | One node for each sensor driver, estimator, planner or controller. |
| Message | A data structure with a user-specified type. | Each sensor reading, estimate or command. |
| Topic | A named channel. Publishers and subscribers know only the topic name and message type. | Unidirectional streaming data: sensors, state estimates, commands. |
| Service | A synchronous request and response with two message types. | Parameter queries, configuration changes, one-off computations. |
| Package | A directory with nodes, libraries, data and configuration. The unit of distribution. | To share and reuse functionality between robots. |
| Peer-to-peer | Processes on different machines find and connect to each other at runtime. | Embedded controller, edge device and cloud server in one system. |
| Multi-language | Interfaces do not depend on a programming language. | Compiled code for time-critical parts, scripts for experiments. |
| Tools-based | Separate tools launch, inspect, log, replay and visualize. | Debug a running system without a new build. |
| Thin | Algorithms and drivers are standalone libraries with minimal ROS dependence. | Test and reuse code outside ROS. |
| Free and open-source | BSD license. | Academic and commercial use. |

ROS 1 limits that the chapter names: no real-time guarantees, no deterministic communication, weak multi-robot support on unreliable networks.
ROS 2 uses the Data Distribution Service (DDS). It adds real-time communication, security, multi-robot support and quality-of-service control.

## Assumptions and Failure Modes

| Method | Assumption | How it fails in practice |
|---|---|---|
| ROS 1 | A research setting with a reliable network. | Safety-critical and real-time applications showed its limits. ROS 2 is the redesign. |
| Publish and subscribe | Data is a unidirectional stream. | A request that needs an answer needs a service. |
| Many small nodes | The system gains from modularity. | Judgment: one arm with one policy gains little. Message transport adds latency and setup work. |
| This chapter | It is a snapshot of current practice. | The chapter states that ROS and its alternatives change regularly. Check the online documentation. |

## Use in Our Project

Our stack does not use ROS. No file in `mujoco_playground`, `imitation_learning`, `reinforcement_learning` or `pora-exercises` imports `rclpy` or `rospy`.
The playground uses the `reaf` and `gdm_robotics` libraries, not ROS. Judgment: LeRobot and Physical AI Studio need no ROS.

| Concept from the chapter | Where it appears in our pipeline | Concrete thing to do |
|---|---|---|
| Node | Judgment: one Python process holds the camera read, the policy and the servo write. | Keep one process for the SO-101. Split it only if the camera read blocks the control step. |
| Topic and message | Judgment: MCAP channels of `tasks/teleop/so101` and Rerun entity paths have the same role for logged data. | Give each stream a fixed name and type. Do this before the first recording. |
| Service | Not used directly. | Useful for a calibration request in a larger system. |
| Package | Python packages with `uv` extras (`rl`, `so101`) and pixi environments. | Keep one environment for each repository, as `NAVIGATION.md` says. |
| Tools-based (log, replay, visualize) | `real/view_log.py` and the Rerun viewer. TensorBoard for training. | Record each real run. Replay it next to the simulated run. |
| Thin | The policy checkpoint `model_N.pt` does not depend on a transport layer. | Keep policy code free of device code. Then a ROS wrapper stays possible. |
| Components at different rates | `--control_freq_hz` in `so101/deploy/run.py`. Camera frame rate. | Log a timestamp for each camera frame and each action. |
| ROS 2 itself | `third_party/ros2srrc` and `third_party/ros_k8s`. Neither runs on the cluster. Isaac ROS needs a Jetson or a local GPU. | Postpone ROS. Start it when you add a mobile base, MoveIt 2, Nav2 or Nvblox. |

Judgment: the chapter's graph model still applies. Our run loop is a graph with three nodes that share one process.
Judgment: MCAP is also the default bag format of ROS 2. Our logs stay readable if we move to ROS later.

## Exercises

| Notebook or script in `third_party/pora-exercises` | What it trains | Suggested order |
|---|---|---|
| None. The chapter has no exercise and the repository has no ROS code. | Nothing. | Optional: the ROS 2 tutorials in `third_party/_digests/ros2srrc.md` on an Ubuntu desktop. |

Self-check questions:

1. Is ROS an operating system?
   No. It is a middleware framework: tools, libraries and conventions.
2. What do a publisher and a subscriber know about each other?
   Nothing. They share only the topic name and the message type.
3. When do you use a service and not a topic?
   For a synchronous request and response, for example a map query.
4. Why did ROS 2 replace ROS 1?
   ROS 1 had no real-time guarantees, no deterministic communication and weak multi-robot support.
5. What does "thin" mean?
   Core algorithms and drivers are standalone libraries with minimal dependence on ROS.

## Further Reading

The chapter cites two ROS references by number only. The local copy has no reference list.
It advises the reader to use the online ROS resources, which the maintainers update continually.
