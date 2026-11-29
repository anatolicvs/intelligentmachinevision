# ros_k8s

## Overview

`ros_k8s` is a tutorial set for ROS 1 and ROS 2 on Kubernetes and KubeEdge clusters.
Tomoya Fujita is the author (`README.md`, section Author).
Upstream URL: `https://github.com/fujitatomoya/ros_k8s.git`.
License: Creative Commons Attribution 4.0 International (`LICENSE`).
The repo holds docs, Dockerfiles, install scripts and Kubernetes manifests. It holds no ROS package source code.

## Core Architecture

```mermaid
flowchart LR
    A[scripts/install_k8s_packages.sh] --> B[Docker + kubectl + kind]
    C[docker/Dockerfile.*] --> D[Image tomoyafujita/ros:TAG]
    B --> E[kind cluster: 1 control-plane + 2 workers]
    E --> F[Cilium CNI + multicast 239.255.0.1]
    D --> G[kind load docker-image]
    G --> E
    F --> H[kubectl apply -f yaml/ros2-*.yaml]
    H --> I[talker / listener pods]
    H --> J[gz-sim-server pod + ros_gz_bridge]
    J -->|ROS 2 DDS| K[ros2-gz-teleop pod]
    J -->|gz-transport 239.255.0.7| L[Gazebo GUI pod on display node]
```

| Directory | Role |
|---|---|
| `docs/` | 12 tutorials: install, cluster setup, KubeEdge, kind, ROS 1 and ROS 2 deployments, Gazebo, OpenKruise, troubleshooting. |
| `yaml/` | 23 manifests: the kind config, ROS 1 and ROS 2 samples, Gazebo, GPU, micro-ROS agent, Headlamp admin. |
| `docker/` | 4 Dockerfiles: `noetic`, `jazzy`, `rolling`, `jazzy-gazebo`. |
| `scripts/` | Install of Kubernetes packages, install of the Cilium CLI, image build, symlink fix. |
| `presentation/` | Two slide decks (ROS By the Bay 2023, Overview 2026) as `.md`, `.html`, `.pdf`. |
| `images/` | Figures for the docs. |
| `.github/workflows/` | CI: image build, codespell, branch mirror, stale issues. |

## Key Facts

| Item | Value | Source |
|---|---|---|
| ROS 2 distribution | Jazzy (LTS) and Rolling. ROS 1 Noetic stays for reference (EOL May 2025). | `README.md` |
| Simulator | Gazebo Harmonic, through `ros-jazzy-ros-gz`. | `docker/Dockerfile.jazzy-gazebo` |
| Supported robots | No real robot. The simulation uses `vehicle_blue` and `vehicle_green` from the `diff_drive.sdf` world. `turtlesim` is a GUI sample. | `docs/ROS2_Gazebo_Simulation.md`, `yaml/ros2-turtlesim.yaml` |
| Edge hardware | Raspberry Pi 4/5 (arm64) as cluster nodes. ESP32, STM32 and Raspberry Pi Pico through a micro-ROS agent pod. | `docs/Install_Kubernetes_Packages.md`, `docs/Setup_KubeEdge.md` |
| Host OS | Ubuntu 24.04 LTS, amd64 or aarch64. | `README.md` |
| Dependencies | Docker and containerd 2.x, Kubernetes v1.37, kind v0.33.0, Cilium v1.20.x, KubeEdge v1.23.1 (optional), Helm (GPU sample). | `README.md`, `docs/ROS2_Deployment_Intermediate.md` |
| Python dependency | `codespell` only (docs lint). | `requirements.txt` |
| RMW | Fast DDS discovery server sample. The images also install `rmw-cyclonedds-cpp`. | `yaml/ros2-fastdds-discovery-server.yaml`, `docker/Dockerfile.jazzy-gazebo` |
| GPU need | None for the samples. One optional sample requests `nvidia.com/gpu: 1`. | `yaml/ros2-nvidia-gpu.yaml` |
| Root need | The install script requires `sudo`. kind requires membership of the `docker` group. | `docs/Install_Kubernetes_Packages.md`, `docs/Setup_Virtualized_Cluster.md` |

## Quickstart

Start in the repository root. The `cd` of step 1 enters `third_party/ros_k8s`. All later commands run there.
The docs show a `>` prompt; the blocks below omit it.

1. Install Docker, kubectl and kind. Source: `docs/Install_Kubernetes_Packages.md`.

```bash
cd third_party/ros_k8s
sudo ./scripts/install_k8s_packages.sh
```

2. Create the 3-node kind cluster. Source: `docs/Setup_Virtualized_Cluster.md`.

```bash
kind create cluster --config=./yaml/kind-multiple-node.yaml
```

3. Deploy Cilium. Source: `docs/Setup_Virtualized_Cluster.md`. The Cilium CLI install script is `scripts/install_cilium_cli.sh`.

```bash
cilium install --version 1.20.2
cilium status --wait
```

4. Enable multicast for DDS discovery. Source: `docs/Setup_Virtualized_Cluster.md`.

```bash
cilium config set multicast-enabled true
cilium multicast add --group-ip 239.255.0.1
```

5. Deploy the talker and listener sample. Source: `docs/ROS2_Deployment_Demonstration.md`.

```bash
kubectl apply -f ./yaml/ros2-sample.yaml
kubectl get pods -o wide
kubectl logs deployment/ros2-listener-3 --tail=2
```

6. Build and load the Gazebo image. Source: `docs/ROS2_Gazebo_Simulation.md`.

```bash
docker build --rm -f ./docker/Dockerfile.jazzy-gazebo -t tomoyafujita/ros:jazzy-gazebo .
kind load docker-image tomoyafujita/ros:jazzy-gazebo
```

7. Deploy the headless Gazebo server and the ROS 2 application. Source: `docs/ROS2_Gazebo_Simulation.md`.

```bash
cilium multicast add --group-ip 239.255.0.7
kubectl label nodes kind-worker2 nodetype=simserver
kubectl label nodes kind-worker nodetype=edgedevice
kubectl apply -f ./yaml/ros2-gazebo.yaml
kubectl exec --stdin --tty deployment/ros2-gz-teleop -- /bin/bash
```

8. Drive the robot from inside the pod. Source: `docs/ROS2_Gazebo_Simulation.md`.

```bash
source /opt/ros/jazzy/setup.bash
ros2 topic pub -t 20 -r 10 /model/vehicle_blue/cmd_vel geometry_msgs/msg/Twist "{linear: {x: 0.5}, angular: {z: 0.2}}"
ros2 topic echo /model/vehicle_blue/odometry --once --field pose.pose.position
```

9. Delete the cluster. Source: `docs/Setup_Virtualized_Cluster.md`.

```bash
kind delete cluster
```

The shortest test needs Docker only, no Kubernetes. Source: `docs/ROS2_Gazebo_Simulation.md`, section Local Development with Container.

```bash
docker run -it --rm tomoyafujita/ros:jazzy-gazebo /bin/bash
source /opt/ros/jazzy/setup.bash
gz sim -s -r -v 1 diff_drive.sdf &
```

## How to Use It for Learning

| Order | Part | What it teaches | Where it runs |
|---|---|---|---|
| 1 | `docs/ROS2_Gazebo_Simulation.md`, local container section | Headless `gz sim -s`, `ros_gz_bridge`, `cmd_vel` and odometry. | A machine with Docker. No display. |
| 2 | `docs/Setup_Virtualized_Cluster.md` | A kind cluster, Cilium, multicast for DDS. | A machine with Docker and the `docker` group. |
| 3 | `docs/ROS2_Deployment_Demonstration.md` | DDS discovery across pods, `ROS_DOMAIN_ID`, localhost-only mode. | kind cluster. |
| 4 | `docs/ROS2_Deployment_Intermediate.md` | Zero-copy shared memory, Fast DDS discovery server, SROS 2 enclaves, GPU pods. | kind cluster. The GUI sample needs a physical node with an X server. |
| 5 | `docs/Setup_KubeEdge.md` | Cloud and edge nodes, micro-ROS agent for microcontrollers. | Real edge hardware, for example a Raspberry Pi. |
| 6 | `docs/Robotics_System_General.md`, `docs/ROS2_Deployment_OpenKruise.md` | CPU and memory reservation, in-place updates of robot software. | kind cluster or physical cluster. |

| Target | Result |
|---|---|
| Slurm GPU cluster (no root, no Docker stated) | The repo gives no rootless path. Kubernetes in Docker does not fit a Slurm job. |
| Workstation or laptop with Docker | Steps 1 to 4 and 6 run here. |
| Desktop with a display | The Gazebo GUI (`yaml/ros2-gazebo-gui.yaml`) and `turtlesim` run here. |
| Real robot | Use this repo for the deployment layer only. It has no robot driver. |

Value for sim-to-real: this repo teaches deployment of ROS 2 containers to a robot computer. It does not teach control, perception or RL.

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The default kind CNI (`kindnet`) has no multicast. ROS 2 discovery fails across nodes. | Use `yaml/kind-multiple-node.yaml`. Deploy Cilium. Enable multicast. |
| Cilium multicast is a beta feature. It needs VXLAN tunnel mode and kernel 5.10 or later (amd64). | Check with `kubectl get configmap cilium-config -n kube-system -o yaml`. |
| Gazebo transport uses group `239.255.0.7`, not the DDS group `239.255.0.1`. | Add both groups with `cilium multicast add`. |
| Each pod has a different hostname. The default `GZ_PARTITION` then differs per pod. | Set the same `GZ_PARTITION` in all Gazebo containers. The manifest sets `ros_k8s`. |
| kind nodes have no display. | Run GUI samples on a physical node with an X server. |
| kind cannot use a GPU without a Docker daemon change on the host. | Read the note in `docs/ROS2_Deployment_Intermediate.md` before you try the GPU sample. |
| The `tomoyafujita/ros:rolling` image uses Ubuntu 26.04. | Build `ros:jazzy` from `docker/Dockerfile.jazzy` if you want the LTS base. |
| KubeEdge v1.23.1 is verified with Kubernetes v1.30 to v1.32 only. | Install with `sudo KUBERNETES_VERSION=v1.32 ./scripts/install_k8s_packages.sh -k`. |
| `yaml/ros2-sample-hostnic.yaml` and the host-network samples hold fixed node names. | Replace the node names with the names from `kubectl get nodes`. |
| The install script changes system packages. | Do not run it on a shared cluster login node. |
