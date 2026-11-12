# awesome-robotics-projects

## Overview

`awesome-robotics-projects` is a curated link list of robotics projects, tools and companies.
The maintainer is GitHub user `mjyc`.
Upstream URL: `https://github.com/mjyc/awesome-robotics-projects.git`.
License: CC0 1.0 Universal (`LICENSE`).
The repo holds two files: `README.md` (281 lines) and `LICENSE`. It holds no code.
The list describes itself as "open-source, affordable, less-known, or visionary robotics projects".

## Core Architecture

```mermaid
flowchart TD
    R[README.md] --> P[Robot projects: untitled first list, 56 entries]
    R --> L[Library, Framework, SDK]
    L --> L1[Robots]
    L --> L2[Autonomous Driving]
    L --> L3[ML and Vision]
    R --> C[Command Line Tools]
    R --> V[Data Visualization and UI]
    R --> S[Simulators]
    R --> D[Dataset]
    R --> DEP[Deployment]
    R --> H[Hardware Communities]
    R --> E[Conferences and Events]
    R --> N[Newsletter + Bloggers]
    R --> T[Robotics Tooling Companies + Deployment and DevEnv]
    R --> A[Related Awesome Lists + Self-Advertisement]
```

| Directory | Role |
|---|---|
| repo root | `README.md` is the complete list. `LICENSE` is the CC0 text. |

The list is flat. Each entry is one line: link, dash, short description.

## Key Facts

The list gives no prices. The "Price hint" column quotes the cost words of the list only.

| Category | Entries most useful for a low-cost learner | Price hint in the list |
|---|---|---|
| Robot projects: arms | LeRobot (AI for real-world robotics). Forte ("Strong, Accurate, and Low-Cost Robot Manipulator"). Openmanipulator (open software and hardware arm). UMIRobot (simple 3D printable arm). Thor (DIY 3D printable arm). | "Low-Cost" for Forte. No number. |
| Robot projects: mobile bases | Linorobot ("low-cost open-source mobile robots"). TurtleBot ("Low-cost, personal robot kit"). Maker's Pet ("Extremely low-cost" ROS2 pet robot). OpenBot (smartphone as robot). ROSbot 2.0. | "low-cost" for three entries. No number. |
| Robot projects: race cars | AWS DeepRacer (1/18 scale car for RL models). MuSHR ("Affordable, open-source robotic race car"). | "Affordable" for MuSHR. No number. |
| Robot projects: legged | Open Duck Mini v2. Stanford Doggo. CHAMP (quadruped controller ROS package). Berkeley Humanoid Lite ("Accessible" 3D-printed humanoid). Open Dynamic Robot Initiative. | No number. |
| Robot projects: hands and learning hardware | ROBEL ("affordable, reliable hardware robot designs"). TriFinger. RUKA. BiDexHand. Dobb-E (household manipulation learning). | "affordable" for ROBEL. No number. |
| Robot projects: learning code | PythonRobotics (Python sample code for robotics algorithms). PyRobot. Bobble-Bot (real-time control principles). | - |
| Library, Framework, SDK: Robots | `unitreerobotics/unitree_sdk2`. `facebookresearch/home-robot`. `copper-project/copper-rs`. `facebookresearch/pyrobot`. | - |
| Library, Framework, SDK: Autonomous Driving | `commaai/openpilot`. `autowarefoundation/autoware.universe`. `ApolloAuto/apollo`. | - |
| Library, Framework, SDK: ML and Vision | `borglab/gtsam`. `nano-pgo` (single-file Python pose-graph optimization). `facebookresearch/theseus`. `KFCore` (Kalman filter library). `any4lerobot`. | - |
| Command Line Tools | Pixi for robotics (blog post). ROSA (ROS agent). ROSBoard. TermViz (ROS visualization on the terminal). `ros command`. | - |
| Data Visualization and UI | rerun.io. `rosetta` (ROS 2 to LeRobot bridge). `mujoco-scene-editor`. URDF-Architect (URDF modeler with MuJoCo export). `ros2_bag_exporter`. | - |
| Simulators | MuJoCo. NVIDIA Isaac Sim. Gazebo. LIBERO (lifelong robot learning benchmark). SimplerEnv (policy evaluation for real robot setups). | - |
| Dataset | `nvidia/PhysicalAI-Autonomous-Vehicles`. YCB Benchmarks object and model set. (The category has 2 entries.) | - |
| Deployment | ROS Kubernetes / KubeEdge (`fujitatomoya/ros_k8s`). (The category has 1 entry.) | - |
| Hardware Communities | adafruit. hackaday and hackaday.io. hackster.io. instructables. | - |
| Conferences and Events | ROSCon. Robotics Summit and Expo. BARS. TEROS. | - |
| Newsletter | Weekly Robotics. IEEE Spectrum Robotics. The Robot Report. Bloggers: `sergeylevine.substack.com`, `roboticseabass.com`. | - |
| Robotics Tooling Companies | FogROS2 (cloud compute for ROS 2). Open Navigation LLC. Transitive Robotics. Roboto (robotics data). ROS Development Studio. | - |
| Deployment and DevEnv (not robotics-specific) | balena. MENDER. Synpse. | - |
| Related Awesome Lists | Awesome Robot Operating System 2. Awesome Robotics Libraries. Awesome Robotic Tooling. Awesome Weekly Robotics. `awesome-cloud-robotics`. | - |

| Item | Value |
|---|---|
| Total lines | 281 |
| Top-level sections | 13 |
| Prices in the list | Not found in repo. |
| Install or run commands | Not found in repo. |
| GPU need | None. |

## Quickstart

The repo has no install command and no run command.
The two commands below come from this digest, not from the repo. They only read the file.

```bash
grep -n '^##' /data/dust/user/oezkanay/src/ethz-course-2026/third_party/awesome-robotics-projects/README.md
grep -n -i 'low-cost\|affordable\|3d print' /data/dust/user/oezkanay/src/ethz-course-2026/third_party/awesome-robotics-projects/README.md
```

## How to Use It for Learning

| Order | Action | What it gives |
|---|---|---|
| 1 | Open the LeRobot entry. | The list calls it "State-of-the-art AI for real-world robotics". |
| 2 | Open the Simulators section. Compare MuJoCo and NVIDIA Isaac Sim. | Simulator candidates for RL training. The list does not state GPU or headless support. |
| 3 | Open the mobile-base entries: Linorobot, TurtleBot, Maker's Pet. | Candidates for a first low-cost robot with ROS 2. |
| 4 | Open PythonRobotics and `nano-pgo`. | Small reference code for planning, control and SLAM. |
| 5 | Open TermViz and rerun.io. | TermViz shows ROS data in a terminal. rerun.io is an open-source visualization tool. |
| 6 | Open the Pixi blog post. | A package manager for robotics, which matches a pixi-based cluster. |
| 7 | Open `rosetta`. | A bridge between ROS 2 topics and LeRobot policies. |

| Target | Result |
|---|---|
| Slurm cluster, headless | The list itself needs no compute. Each linked project has its own needs; the list does not state them. |
| Desktop | Not needed for the list. |
| Real robot | The first list is the buying and building shortlist. Check each price on the linked page. |

Links between this list and the other digests:

| Entry in the list | Related local repo |
|---|---|
| ROS Kubernetes / KubeEdge | `third_party/ros_k8s` |
| `borglab/gtsam` | `third_party/robotics` (the gtbook uses GTSAM) |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The list gives no prices and no dates per entry. | Open each link. Do not treat "affordable" as a number. |
| The first list mixes hobby kits with industrial robots (ANYMal C, Magni, DG-5F). | Filter by the words "3D printed", "low-cost", "open-source". |
| Dobb-E occurs two times in the first list. | Ignore the duplicate. |
| The CRISP entry links to the list repo itself, not to a CRISP project. | Search for the CRISP controllers by name. |
| The list does not show the maintenance status of an entry. | Check the last commit date of a project before you invest time. |
| The list names LeRobot but names no specific low-cost LeRobot arm. | Read the LeRobot docs for the supported arms. |
| Several links are news posts or videos, not repos (DUMMY, Just1, Nguyen Vincent's robot). | Expect a build log, not installable code. |
| The list holds FogROS and Autoware.AI. It marks FogROS as deprecated. | Use FogROS2 and `autoware.universe`. |
| Category "Dataset" holds 2 entries. Category "Deployment" holds 1 entry. | Use the "Related Awesome Lists" section for more entries. |
| The repo has no link checker (two files only). | Verify a link before you depend on it. |
