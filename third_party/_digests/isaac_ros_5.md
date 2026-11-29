# Isaac ROS 5.0 (NVIDIA blog, ROSCon 2026)

## Overview

Plain words: ROS is the common toolbox that most robot software uses.
Isaac ROS is NVIDIA's set of ROS packages that run the heavy parts on a GPU.
The heavy parts: seeing depth, finding objects, building a 3D map, planning an arm motion.
Release 5.0 adds a second user besides the human developer: an AI coding agent.
The release ships "skills" and documentation that an agent can follow to build a robot application.

Analogy: ROS is the workshop. Isaac ROS adds power tools to it.
Version 5.0 also adds printed work instructions, so that an assistant can use the power tools for you.

| Item | Value |
|---|---|
| Source | <https://blogs.nvidia.com/blog/isaac-ros-5-0-agentic-open-source-robotics/> |
| Published | 2026-09-22 at ROSCon Toronto; modified 2026-10-29 |
| Mirror | `third_party/_web/isaac_ros_5.md` (identical to the live text on 2026-11-28) |
| Kind of source | A company blog: announcements and partner statements. It holds one benchmark-style number and no method detail. |
| Related digests | [`isaac_ros_nvblox.md`](isaac_ros_nvblox.md) (the mapping packages, in depth), [`ros2.md`](ros2.md), [`gr00t-2.md`](gr00t-2.md) |

`B:n` = paragraph n of the blog, counted without images and empty lines.

## Terms

| Term | Meaning | Source |
|---|---|---|
| ROS | Open framework of tools, libraries and standards for robot software; "nearly 1.3 million ROS users" | B:4-5 |
| Isaac ROS | "a collection of GPU-accelerated packages built on ROS" | B:2 |
| Agentic workflow | An AI agent does development steps: setup, code navigation, building an application | B:3, B:7 |
| Skill | A reusable workflow that a developer or an AI agent can run | B:10 |
| Agent-ready documentation | Documentation written so that an agent can understand the tools | B:10 |
| ROS Lyrical | The ROS 2 release that Isaac ROS 5.0 supports, on Ubuntu 24.04 | B:8 |
| Jetson | NVIDIA's on-robot computers, from Orin Nano to Thor | B:31-32 |

## Core Architecture

```mermaid
flowchart TB
  DEV["Developer"] --> AG["AI coding agent"]
  AG --> SK["Isaac skills + agent-ready docs<br/>setup, manipulation, pick and place,<br/>FoundationStereo fine-tuning (B:10-13)"]
  DEV --> SK
  SK --> PK["Isaac ROS packages on ROS Lyrical<br/>perception, mapping, motion planning (B:2, B:8)"]
  PK --> MT["Accelerated memory transport in ROS Lyrical<br/>vendor-neutral, CUDA as the example (B:8-9)"]
  PK --> JET["Jetson Orin Nano ... Jetson Thor<br/>on the robot (B:31-32)"]
  SIM["Isaac Sim: test before deployment (B:20, B:24, B:26)"] --> PK
```

## What the release adds

| Addition | What the blog says | Source | In this repository |
|---|---|---|---|
| ROS Lyrical and Ubuntu 24.04 | Supported by Isaac ROS 5.0 | B:8 | The pixi `ros` environment uses Jazzy. The nvblox docs require Lyrical: [`isaac_ros_nvblox.md`](isaac_ros_nvblox.md). |
| Accelerated memory transport | NVIDIA and the Open Source Robotics Alliance added a standard data-handling interface to ROS Lyrical. It lets software pass data efficiently across hardware, GPUs included. | B:8-9 | Not used. Plain words: two ROS nodes can hand over a GPU image without a copy through the CPU. |
| Isaac skills | Reusable workflows for setup and manipulation, for people and agents | B:10 | Not used. The blog does not say where to download them. |
| FoundationStereo fine-tuning skill | An agent helps adapt the stereo depth model to your cameras and scene | B:11 | Not run. |
| FoundationPose inference library | Object pose estimation and tracking "up to 5.5x faster". The blog gives no baseline. | B:12 | Not run. Candidate for `perception/` and the B601-DM pick task. Code: `nvidia-isaac/foundation-pose-inference-library` (Apache-2.0). |
| Pick and place skill | Connects detection, depth estimation and pose output; standalone | B:13 | Our arm pipeline: [`hardware/rebot_b601_dm/`](../../hardware/rebot_b601_dm/README.md), `perception/nvblox_lab.py` (H3). |
| Scalable compute | Jetson Orin Nano to Jetson Thor | B:32 | GR00T 2 Turbo runs on Thor at 124 ms: [`gr00t-2.md`](gr00t-2.md). nvblox timings per Jetson: [`isaac_ros_nvblox.md`](isaac_ros_nvblox.md). |

## Who uses it (partner statements)

| Partner | Statement | Source | Link to this repository |
|---|---|---|---|
| AgenticROS (sponsored by RealSense) | Connects Isaac ROS with Nemotron models and NemoClaw blueprints, so that agents can interact with ROS robots | B:16 | Nemotron: [`nemotron-sigma-vla.md`](nemotron-sigma-vla.md). Agent kernel: [`SpatialClaw.md`](SpatialClaw.md). |
| RealSense | Optimizes its depth cameras (D585 Pro) and an SDK for Isaac ROS and Jetson Thor | B:16 | The RealSense tutorials of nvblox: [`isaac_ros_nvblox.md`](isaac_ros_nvblox.md). |
| Intrinsic | Open Machine Tending Solution in the open-source Intrinsic Core, with FoundationPose | B:17-18 | none |
| Seeed Studio | Uses Isaac ROS with the reBot Arm on Jetson Thor: perception, spatial understanding, motion planning | B:19 | The blog links the B601-**RS** kit. Our arm is the B601-**DM**: [`rebot-b601-dm.md`](rebot-b601-dm.md). |
| Magna | Perception, synchronized data collection, GR00T deployment, Isaac Sim hardware-in-the-loop tests | B:20-21 | GR00T: [`gr00t-2.md`](gr00t-2.md), [`vla/`](../../vla/README.md). |
| Prefix.dev (Pixi) | Reproducible environments that join ROS and CUDA | B:22 | This repo uses pixi for all environments (`pixi.toml`). |
| Foxglove | Visualization and debugging; supports 3D topics, nvblox meshes, rosbags | B:23 | `isaac-sim/` viewing notes. |
| Flexiv | Rizon 4 arm: from Isaac Sim tests to the real robot | B:24-25 | none |
| Ekumen | Isaac ROS inside Nav2 stacks: docking, 3D obstacles, visual localization, motion planning. `isaac_ros_cumotion` plans a collision-free arm path "in roughly 2 to 5 milliseconds". | B:26-27 | Our NumPy ESDF planner takes about 2 s on a CPU for one arm path around one wall (`perception/figures/nvblox_summary.json`, H3). |
| Stereolabs (Ouster) | ZED cameras with Isaac ROS | B:28 | ZED tutorial of nvblox. |
| Mentee Robotics | Isaac ROS as the perception backbone of the MenteeBot humanoid, on Orin and Thor | B:34-35 | none |
| Universal Robots | Isaac ROS inside its AI Accelerator SDK; robots adapt to parts that are not placed exactly | B:36 | none |
| ROBOTIS | Integrates Isaac ROS and cuMotion into the AI Worker robot | B:37-38 | TurtleBot3: [`turtlebot3-lime-isaac-sim.md`](turtlebot3-lime-isaac-sim.md). |
| FieldAI, Noble Machines | Isaac ROS on Jetson for on-robot models and general-purpose robots | B:39-40 | none |

## What this means for this repository

| Question | Answer | Evidence |
|---|---|---|
| Can the Isaac ROS nodes run on Maxwell? | Not directly. They need Ubuntu 24.04 with ROS Lyrical. A Singularity image is the path; container builds are blocked here (no subuid entry). | [`isaac_ros_nvblox.md`](isaac_ros_nvblox.md), handover note |
| Can the core libraries run on Maxwell? | Yes for nvblox: `nvblox_torch` runs on GPU nodes without a container. | `sbatch slurms/nvblox_torch_check.sh` (Slurm 26008457) |
| Does the blog name cuVSLAM, Nav2 cost maps or DGX Spark? | No. Those facts come from the nvblox documentation. | audit of 2026-11-28 |
| What is the idea to take away? | Write tools and documents so that an agent can run them: clear commands, exact paths, checks with expected output. This repo's READMEs follow the same rule. | B:10 |

Teach-back question: "What is new in 5.0 for a person who never uses an AI agent?"
Gap check: four things. ROS Lyrical support, the memory transport, the faster FoundationPose library,
and the standalone pick-and-place workflow. The skills are optional.

## Not covered by the blog

| Item | Note |
|---|---|
| Numbers | Only two: "up to 5.5x faster" (no baseline) and "2 to 5 milliseconds" (one partner demo). |
| How the memory transport works | The linked alliance page returned HTTP 403 on 2026-11-28. Unread. |
| Where to download the skills | Not stated in the blog. |
