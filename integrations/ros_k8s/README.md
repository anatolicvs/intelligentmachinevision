# ROS 2 on Kubernetes: deploy a robot application, break it, and measure the repair

## Overview

A robot runs three ROS 2 programs: a camera node, a perception node and a decision node.
This folder deploys them as Kubernetes workloads and measures what the robot sees when something changes or fails.
The tests cover an update, a crash, a hang, a lost node, a lost cloud and a bad radio link.
Two numbers measure each one. The first is the longest time without a fresh target. The second counts the camera frames that never give a target.

The cluster is real Kubernetes v1.37.4: the official API server, etcd, controller manager, scheduler, kube-proxy and CoreDNS.
A small node agent in Python takes the place of the kubelet and the container runtime.
So the lab needs no root and no Docker. It lives in private Linux namespaces and ends with its command.

The tutorials of [fujitatomoya/ros_k8s](https://github.com/fujitatomoya/ros_k8s/tree/ce1f4c7) gave the starting point.
This folder checks each of their manifests against the API server and runs their ROS 2 samples in the lab.

![Longest time without a fresh target for each fault and each change](figures/time_without_target.png)

The figure shows one dot for each run. The dashed line is the age limit: after 0.5 s without a fresh target the robot stops.

<!-- table:claims -->
| Claim | Evidence | Results file |
|---|---|---|
| Kubernetes replaces a deleted perception pod without help. | New pod Ready after 2.87 ± 0.38 s; 2.19 ± 0.05 s without a target; 10 runs. | `reconcile.json` |
| The scheduler keeps one GPU for one pod and says why a pod waits. | Third pod with `nvidia.com/gpu: 1`: `0/4 nodes are available: 1 node(s) had untolerated taint(s), 3 Insufficient nvidia.com/gpu`. | `placement.json` |
| Multicast discovery stops at the node in a routed pod network. | Two nodes: 0 of 5 runs with an image, against 5 of 5 in the flat network. | `discovery.json` |
| Two discovery servers on the host network survive a restart of everything. | Server and two nodes replaced at once: 5 of 5 connected; one server in the pod network: 0 of 5. | `discovery_restart.json` |
| A readiness probe and `maxSurge: 1` update perception without a gap. | Longest time without a target 0.05 s, 0 lost frames; `Recreate`: 4.58 ± 0.21 s. | `rollout.json` |
| A liveness probe on the executor repairs a hang; a probe on the input does harm. | Hang found after 6.56 ± 1.11 s. Camera off for 60 s: 4 needless restarts. | `probes.json` |
| A second perception pod hides a lost GPU node. | Two pods: 0.06 ± 0.01 s without a target. One pod: 54.1 ± 6.3 s with a 5 s toleration, 349 ± 9 s with the default 300 s. | `node_loss_*.json` |
| The robot works on without the API server. | 60 s outage: 0 lost frames; a crash in the outage repaired 5 of 5 times. | `edge_api_down.json` |
| A short toleration on an edge node breaks a working loop after a network cut. | 90 s cut, toleration 5 s: 2 pods replaced after the cut; without a limit: 0. | `edge_cut.json` |
| On a lossy link, reliable images need kernel settings for IP fragments. | 3 % loss, reliable with a queue of 20: 11 % of the images arrive; with the tuned kernel: 97 %. | `radio.json` |
| The upstream manifests are valid Kubernetes objects. | 20 of 23 files pass a server-side dry run; 2 need the OpenKruise definitions. | `upstream_manifests.json` |
<!-- /table -->

### What is real and what the lab emulates

| Part | In this lab | In a production cluster |
|---|---|---|
| API server, etcd, controller manager, scheduler, kube-proxy, CoreDNS, `kubectl` | The official binaries, pinned by version and SHA-256 in [`binaries.txt`](binaries.txt). | The same programs. |
| Node agent | [`k8slab/agent.py`](k8slab/agent.py): node object, lease, pod watch, volumes, probes, back-off, graceful deletion, `kubectl logs`. | kubelet |
| Container runtime | [`k8slab/shim.py`](k8slab/shim.py): own mount, PID, network, IPC and UTS namespace for each container. | containerd and runc |
| Images | An image name stands for files of this machine. `ros:jazzy` is the pixi environment `ros`, read-only. The lab pulls nothing. | Registry images |
| Pod network | [`k8slab/net.py`](k8slab/net.py): one network namespace for each node and each pod, veth pairs, bridges, routes or VXLAN. | A CNI plugin |
| Nodes | Four network namespaces on one machine. They share one kernel, one clock and the CPUs. | Separate machines |
| Memory limit | The cgroup of the systemd user session. The kernel ends the container (`OOMKilled`). | The same mechanism |
| CPU limit | Not enforced: the table in [Requests and limits](#2-labels-selectors-requests-and-limits) shows it. | CFS quota of the cgroup |
| GPU | `nvidia.com/gpu: 1` is a number in the node status. The pod gets no device. | Device plugin |
| ROS 2 traffic | Real Fast DDS UDP packets between the namespaces. `tc netem` adds delay and loss. | The same packets on real links |

### Terms

| Term | Meaning in this folder |
|---|---|
| Node | A machine of the cluster. Here: `cloud`, `robot-1`, `gpu-1`, `gpu-2`. |
| Pod | One or more containers with one network address. |
| Workload | An object that keeps pods running: Deployment, DaemonSet, StatefulSet. |
| Desired state | What the objects ask for. Controllers act until the cluster matches it. |
| Target | One message of the perception node: the position of the bright block in one camera frame. |
| Fresh target | A target for a frame that had no target before. |
| Gap | The longest time between two fresh targets at the decision node. |
| Lost frame | A camera frame that never gave a target at the decision node. |
| Age limit | `MAX_AGE_S` = 0.5 s. The decision node sends zero speed when its newest target is older. |
| Discovery | How two DDS participants learn the addresses of each other. |
| Routed pod network | Each node has its own pod subnet and routes to the others, as `kindnet` does. Multicast stays inside one node. |
| Flat pod network | All pods share one Ethernet segment through VXLAN. Multicast reaches all nodes, as Cilium gives it with multicast on. |
| Edge node | A node that can lose its link to the control plane: here `robot-1`. |

## Core Architecture

![The robot application: camera pod, perception pod on a GPU node, decision pod, robot](figures/pipeline.png)

The camera node publishes a gray 160 x 120 image at 20 Hz with one bright block that moves.
The perception node finds the block and publishes its position with the stamp of the frame.
The decision node turns the newest target into a speed command at 20 Hz.
Each node writes one JSON line for each event, so the experiments can follow each frame by its stamp.

| Workload | Kind | Where and why | Update | Probes |
|---|---|---|---|---|
| `camera` | DaemonSet | Each node with `nodetype=robot`: the camera is there. | Rolling, one node after the other | startup, liveness and readiness on `/livez` and `/readyz` |
| `perception` | Deployment | A node with `nodetype=gpu` and a free `nvidia.com/gpu`. | `maxSurge: 1`, `maxUnavailable: 0`: the new pod first | the same three |
| `decision` | Deployment | `nodetype=robot`. It commands the robot. | `Recreate`: two decision nodes never drive one robot | the same three |
| `discovery` | StatefulSet, 2 pods | `nodetype=robot`, host network. | One pod after the other | readiness: the UDP port is open |

<!-- table:nodes -->
| Node | Address | CPU (allocatable) | Memory (allocatable) | Labels and taints | `nvidia.com/gpu` |
|---|---|---|---|---|---|
| `cloud` | 172.30.0.10 | 4 (3500m) | 8 GiB (7 GiB) | `nodetype=cloud`, taint `node-role.kubernetes.io/control-plane:NoSchedule` | none |
| `gpu-1` | 172.30.0.12 | 8 (7500m) | 32 GiB (31 GiB) | `nodetype=gpu` | 1 |
| `gpu-2` | 172.30.0.13 | 8 (7500m) | 32 GiB (31 GiB) | `nodetype=gpu` | 1 |
| `robot-1` | 172.30.0.11 | 4 (3) | 8 GiB (7 GiB) | `nodetype=robot` | none |
<!-- /table -->

The CPU and memory numbers are what the agent reports to the scheduler. The real machine is larger.

### How a pod starts in the lab

1. The scheduler binds the pod to a node. This is the official `kube-scheduler`.
2. The node agent of that node sees the pod in its watch stream.
3. The agent makes the pod sandbox: a network namespace, a veth pair to the bridge `cni0`, one address.
4. The shim starts each container in its own mount and PID namespace. ConfigMaps and Secrets become files.
5. The agent runs the startup, liveness and readiness probes and writes the pod status to the API server.
6. The endpoint slice controller adds a Ready pod to its Services. kube-proxy writes the nftables rules.

| Program | Role | File |
|---|---|---|
| `lab.sh` | Command line: `doctor`, `up`, `down`, `kubectl`, `exec`, `run`, `validate`, `test`. | [`lab.sh`](lab.sh), [`k8slab/__main__.py`](k8slab/__main__.py) |
| Cluster start and stop | Certificates, control plane, one agent and one kube-proxy for each node, CoreDNS. | [`k8slab/cluster.py`](k8slab/cluster.py), [`k8slab/pki.py`](k8slab/pki.py) |
| Node agent | The teaching kubelet. Its rules are pure functions with tests. | [`k8slab/agent.py`](k8slab/agent.py), [`k8slab/logic.py`](k8slab/logic.py) |
| Container shim | Namespaces, mounts, memory cgroup, capabilities, PID 1 of the container. | [`k8slab/shim.py`](k8slab/shim.py) |
| Network | Node and pod namespaces, bridges, routes, VXLAN, cable cut, `tc netem`. | [`k8slab/net.py`](k8slab/net.py) |
| Robot application | Load the manifests, change them for an experiment, read the logs of the nodes. | [`k8slab/robot.py`](k8slab/robot.py) |
| ROS 2 nodes | Camera, perception, decision, health server. | [`nodes/`](nodes/) |
| Manifests | Our own objects for the robot application. | [`manifests/`](manifests/), [`kustomization.yaml`](kustomization.yaml) |
| Experiments | One function for each question; each writes `results/NAME.json`. | [`experiments.py`](experiments.py) |
| Upstream check | Dry run of each upstream manifest, then a run of the ROS 2 samples. | [`validate_upstream.py`](validate_upstream.py) |
| Report | Tables of this page and the figures, from `results/`. | [`report.py`](report.py) |

### Design decisions in the manifests

| Decision | Reason | Measured in |
|---|---|---|
| `kustomization.yaml` puts the node code into a ConfigMap with a hash in its name. | New code gives a new name, the pod template changes, and the Deployments roll out. No image build. | [Rolling update](#5-rolling-update-without-a-gap) |
| Two discovery servers in a StatefulSet on the host network, each behind its own Service. | A restart of one server leaves the other. A new server pod keeps the address of the node. | [Discovery server restart](#3-ros_domain_id-and-discovery-across-pods) |
| `start.sh` checks that each server name resolves before ROS 2 starts. | Fast DDS reads the names one time. A name that fails leaves the node alone with a healthy process. | [Edge cut](#8-the-edge-without-the-cloud) |
| Perception: `maxSurge: 1`, `maxUnavailable: 0` and a readiness probe on the output. | The old pod serves until the new pod sends targets. | [Rolling update](#5-rolling-update-without-a-gap) |
| Liveness probe on the executor, not on the input. | A missing camera is not a fault of perception. A restart does not bring the camera back. | [Probes](#4-ros-2-qos-and-the-probes-of-kubernetes) |
| Perception tolerates a lost node for 5 s, not the default 300 s. | The GPU node is in the cloud. Another GPU node can take over. | [Lost node](#7-a-lost-node) |
| Decision and discovery tolerate a lost node without a limit. | They run on the robot. The robot works on when its link is down. | [Edge cut](#8-the-edge-without-the-cloud) |

## Prerequisites

| Need | Check |
|---|---|
| Linux on x86_64 with unprivileged user and network namespaces | `bash integrations/ros_k8s/lab.sh doctor` |
| The programs `unshare`, `nsenter`, `ip`, `bridge`, `tc`, `nft` | `bash integrations/ros_k8s/lab.sh doctor` |
| [pixi](https://pixi.sh) and the environment `ros` of [`pixi.toml`](../../pixi.toml): ROS 2 Jazzy, `rclpy`, `rmw_fastrtps_cpp` | `pixi run --frozen -e ros python -c "import rclpy"` |
| About 420 MB for the pinned binaries in `$IMV_DATA/ros_k8s` (default `~/imv_data/ros_k8s`) | `bash integrations/ros_k8s/install.sh --check` |
| Optional: a systemd user manager that delegates the memory controller. Without it, the lab cannot enforce memory limits. | `lab.sh doctor`, line "memory limits" |

## Quickstart

Run all commands from the repository root.

1. Download the pinned binaries and check their SHA-256.

   ```bash
   bash integrations/ros_k8s/install.sh
   ```

2. Check what the machine allows.

   ```bash
   bash integrations/ros_k8s/lab.sh doctor
   ```

3. Start the cluster in a first terminal. It runs until Ctrl-C.

   ```bash
   bash integrations/ros_k8s/lab.sh up
   ```

4. In a second terminal, show the four nodes.

   ```bash
   bash integrations/ros_k8s/lab.sh kubectl get nodes -o wide
   ```

5. Deploy the robot application. `kubectl` runs in this folder, so `.` is the kustomization.

   ```bash
   bash integrations/ros_k8s/lab.sh kubectl apply -k .
   ```

6. Wait until all pods are Ready.

   ```bash
   bash integrations/ros_k8s/lab.sh kubectl wait --for=condition=Ready pod --all --timeout=120s
   ```

7. Show where the scheduler put each pod.

   ```bash
   bash integrations/ros_k8s/lab.sh kubectl get pods -o wide
   ```

8. Ask the decision node whether it gets fresh targets.

   ```bash
   bash integrations/ros_k8s/lab.sh exec decision -- python3 -c "import urllib.request as u; print(u.urlopen('http://127.0.0.1:8080/readyz').read().decode())"
   ```

9. Delete the perception pod. The Deployment makes a new one at once.

   ```bash
   bash integrations/ros_k8s/lab.sh kubectl delete pod -l app=perception
   bash integrations/ros_k8s/lab.sh kubectl wait --for=condition=Ready pod -l app=perception --timeout=60s
   ```

10. Stop the cluster.

    ```bash
    bash integrations/ros_k8s/lab.sh down
    ```

11. Run one experiment with two repetitions into a folder of your choice.

    ```bash
    bash integrations/ros_k8s/lab.sh run reconcile --reps 2 --out /tmp/ros_k8s_try
    ```

12. Check the upstream manifests with a server-side dry run.

    ```bash
    bash integrations/ros_k8s/lab.sh validate --out /tmp/ros_k8s_try
    ```

13. Run all tests.

    ```bash
    bash integrations/ros_k8s/lab.sh test
    ```

14. Check that the tables of this page match `results/`.

    ```bash
    pixi run --frozen -e ros python integrations/ros_k8s/report.py --check
    ```

`bash integrations/ros_k8s/lab.sh run all` repeats every measurement of this page. The table [Experiments](#experiments) gives the time of each.
Several experiments can run at the same time, because each one has its own namespaces.

### The same manifests on kind

A reader with Docker can deploy the manifests of this folder on [kind](https://kind.sigs.k8s.io/).
The lab did not run these commands, because the machine has no Docker.
The node code and the two discovery servers did run in the official `ros:jazzy` image: see [Verification](#verification).

```bash
kind create cluster --config third_party/ros_k8s/yaml/kind-multiple-node.yaml
kubectl label node kind-worker nodetype=robot
kubectl label node kind-worker2 nodetype=gpu
kubectl proxy --port=8001 &
curl -s -X PATCH -H "Content-Type: application/json-patch+json" \
  -d '[{"op": "add", "path": "/status/capacity/nvidia.com~1gpu", "value": "1"}]' \
  http://127.0.0.1:8001/api/v1/nodes/kind-worker2/status
kubectl apply -k integrations/ros_k8s
kubectl get pods -o wide
```

The patch gives `kind-worker2` one GPU as a number, as the lab does.
Our manifests use the discovery servers, not multicast, so the default CNI of kind is enough.

## API/Interface

### Commands of `lab.sh`

| Command | Effect |
|---|---|
| `doctor` | Shows which features of the machine the lab can use. |
| `up [--mode flat]` | Starts a cluster and keeps it until Ctrl-C or `down`. The default pod network is `routed`. |
| `down` | Stops the cluster that `up` started. |
| `kubectl ARGS` | The official `kubectl` inside the running cluster, in this folder. |
| `exec POD [-c NAME] -- CMD` | Runs a command in a container of the running cluster. It replaces `kubectl exec`. The command gets the namespaces of the container, not its memory limit. |
| `shell` | A shell inside the namespaces of the running cluster. |
| `run NAME ... [--reps N] [--out DIR]` | Runs experiments, each in a cluster of its own. `run list` shows them. |
| `validate [--run] [--out DIR]` | The dry run of each upstream manifest; with `--run` also the ROS 2 samples. |
| `test [PYTEST ARGS]` | All tests. |

### Experiments

<!-- table:experiments -->
| Name | Repetitions | What it measures | Minutes for the run of this page |
|---|---|---|---|
| `reconcile` | 10 | Delete the perception pod again and again: who notices, and how long does each step take? | 1.2 |
| `placement` | 5 | What the scheduler accepts, what it refuses and what it says. Then the memory limit and the CPU limit. | 0.5 |
| `discovery` | 5 | Which discovery setting connects two pods: on one node and on two nodes, in both pod networks? | 6.8 |
| `discovery_restart` | 5 | Five discovery designs. Replace the server, then a client. Replace server and clients at the same time. | 26.7 |
| `probes` | 5 | A hang and a lost camera against two liveness probes. Then a pod that is never Ready, and a QoS mismatch. | 18.4 |
| `rollout` | 5 | Update the perception node with four strategies, and count what the decision node misses. | 4.3 |
| `crash` | 10 | SIGKILL to the perception process, and the back-off of a container that always fails. | 4.7 |
| `node_loss_tolerate_5s` | 5 | Lost GPU node, the pod tolerates it for 5 s, the other GPU node is free. | 6.0 |
| `node_loss_default` | 3 | Lost GPU node with the default toleration of 300 s that the API server adds to each pod. | 18.4 |
| `node_loss_two_replicas` | 5 | Lost GPU node with a second perception pod that already runs on the other GPU node. | 6.0 |
| `edge_api_down` | 5 | Stop the API server for 60 s. Does the robot go on, and who repairs a crash in this time? | 10.8, 3 variants at the same time |
| `edge_cut` | 5 | Cut the robot from the cluster for 90 s: evictions, and a crash while the cable is out. | 17.1, 5 variants at the same time |
| `radio` | 5 | Packet loss on the link of the robot: three QoS settings, with and without a kernel setting. | 34.0 |
<!-- /table -->

### Settings of the ROS 2 nodes

The ConfigMaps `robot-settings` and `ros2-network` in [`manifests/10-config.yaml`](manifests/10-config.yaml) hold the settings. Each container reads them as environment variables at its start.

| Variable | Default | Meaning |
|---|---|---|
| `ROS_DOMAIN_ID` | `42` | Only participants with the same number see each other. |
| `ROS_DISCOVERY_SERVER` | `discovery-0:11811;discovery-1:11812` | The two discovery servers. The position in the list is the server ID. |
| `RMW_IMPLEMENTATION` | `rmw_fastrtps_cpp` | The ROS 2 middleware: Fast DDS. |
| `CAMERA_HZ`, `CONTROL_HZ` | `20`, `20` | Frame rate of the camera and command rate of the decision node. |
| `MAX_AGE_S` | `0.5` | The age limit of a target. |
| `INFERENCE_MS` | `10` | Time that the perception node adds to each frame, as a neural network would. |
| `IMAGE_QOS`, `IMAGE_DEPTH` | `best_effort`, `1` | Reliability and queue depth of the image topic. Writer and reader must agree. |
| `LIVE_MAX_AGE_S` | `1.0` | `/livez` fails when the executor did not run for this time. |
| `WARMUP_S` | `0` | Seconds of warm-up before the perception node reports Ready. |
| `SKIP_NAME_CHECK` | not set | Set it to skip the name check of `start.sh`. |

### Health endpoints of each node

| Path | 200 when | Used by |
|---|---|---|
| `/livez` | A ROS timer ran less than `LIVE_MAX_AGE_S` ago. | startup and liveness probes |
| `/readyz` | The node does its work. Camera: a frame went out less than 1 s ago. Perception: a target went out less than 1 s ago, and the topic has a reader. Decision: a target came less than 1 s ago. | readiness probe |
| `/inputz` | The input of the node is less than 1 s old. | The probe experiment only: a liveness probe here is a mistake. |

### Results files

Each `results/NAME.json` has a `meta` block: experiment, repetitions, date, Kubernetes version, ROS distribution, middleware, kernel, host pseudonym, wall time.
Each repetition is a row. `summary` holds, for each number, the mean, the 95 % Student t interval, the range and all values.
The tables below show the mean and the half width of the interval, or one number when all runs agree.

## 1. Desired state and reconciliation

A Deployment does not start pods. It states a wish: one perception pod with this template.
The ReplicaSet controller compares the wish with the pods that exist and creates or deletes pods.
The scheduler picks a node, and the node agent starts the containers.
Nobody tells the cluster to repair a deleted pod. The difference between wish and fact is the order.

`run reconcile` deletes the perception pod ten times and records each step of the repair.

<!-- table:reconcile -->
| Event | Time after the deletion (s) |
|---|---|
| The scheduler bound the new pod to a node | 0.021 ± 0.002 |
| The pod has a network and an address | 0.125 ± 0.007 |
| The process started | 0.269 ± 0.034 |
| The startup probe passed: ROS 2 runs | 1.874 ± 0.375 |
| The readiness probe passed: a target went out | 2.875 ± 0.376 |
<!-- /table -->

- The control plane reacts fast: the new pod has a node after a few milliseconds.
- Most of the time goes to ROS 2 itself: the process start, the discovery and the first image.
- A pod without an owner does not come back. `results/reconcile.json` field `bare_pod_exists_after_10_s` is `false`.

## 2. Labels, selectors, requests and limits

The scheduler needs a node that matches the `nodeSelector` of the pod and has room for its requests.
The pod must also tolerate each taint of that node.
An extended resource such as `nvidia.com/gpu` is a whole number. Two pods never share one GPU.
When no node fits, the pod stays `Pending` and the scheduler writes the reason into the pod.

`run placement` sends pods with different wishes and records the decision.

<!-- table:placement -->
| Pod | It asks for | Node | Answer of the scheduler |
|---|---|---|---|
| `robot-label` | label `nodetype=robot` | robot-1 | - |
| `gpu-first` | 1 GPU | gpu-2 | - |
| `gpu-second` | 1 GPU | gpu-1 | - |
| `gpu-third` | 1 GPU | stays `Pending` | `0/4 nodes are available: 1 node(s) had untolerated taint(s), 3 Insufficient nvidia.com/gpu.` |
| `gpu-on-robot` | 1 GPU and `nodetype=robot` | stays `Pending` | `0/4 nodes are available: 1 Insufficient nvidia.com/gpu, 1 node(s) had untolerated taint(s), 2 node(s) didn't match Pod's node affinity/selector.` |
| `cloud-no-toleration` | `nodetype=cloud` | stays `Pending` | `0/4 nodes are available: 1 node(s) had untolerated taint(s), 3 node(s) didn't match Pod's node affinity/selector.` |
| `cloud-toleration` | `nodetype=cloud` and a toleration | cloud | - |
| `memory-64Gi` | 64 GiB of memory | stays `Pending` | `0/4 nodes are available: 1 node(s) had untolerated taint(s), 3 Insufficient memory.` |
| `robot-cpu-1` | 1 CPU on the robot | robot-1 | - |
| `robot-cpu-2` | 1 CPU on the robot | robot-1 | - |
| `robot-cpu-3` | 1 CPU on the robot | robot-1 | - |
| `robot-cpu-4` | 1 CPU on the robot | stays `Pending` | `0/4 nodes are available: 1 Insufficient cpu, 1 node(s) had untolerated taint(s), 2 node(s) didn't match Pod's node affinity/selector.` |
| `robot-no-request` | the robot, no request | robot-1 | - |
<!-- /table -->

A request is for the scheduler: it reserves room. A limit is for the node: the kernel enforces it.
A pod with limits and no requests gets requests equal to its limits, and the class `Guaranteed`.

<!-- table:limits -->
| Container | Limit | Result |
|---|---|---|
| Needs 200 MiB | 64Mi memory | `OOMKilled`, exit code 137, in 5 of 5 runs |
| Busy loop | 0.2 CPU | uses 0.99 ± 0.01 CPU in 5 samples of 1 s |
| Only limits: `cpu: 100m`, `memory: 64Mi` | - | requests become `cpu: 100m`, `memory: 64Mi`; class `Guaranteed` |
<!-- /table -->

- The robot offers 3 CPUs, so the fourth pod that asks for 1 CPU stays `Pending`.
- The memory limit works: the kernel ends each container that grows past 64 MiB.
- The CPU limit does nothing in this lab. A busy loop uses a whole CPU against a limit of 0.2. A real node throttles it.

## 3. ROS_DOMAIN_ID and discovery across pods

Before two ROS 2 nodes exchange data, each must learn the address of the other. DDS calls this discovery.
By default each participant sends multicast announcements to the group 239.255.0.1.
`ROS_DOMAIN_ID` selects the UDP ports, so two domains do not see each other (upstream `Trouble_Shooting.md`, line 450).
A pod has its own network namespace. Its multicast reaches the other pods only if the pod network carries it.

`run discovery` starts a camera pod and a perception pod, on one node and on two nodes, in both pod networks.
Each case runs five times. A cell shows the runs with a first image, and the mean time to that image.

<!-- table:discovery -->
| Discovery | Routed, same node | Routed, two nodes | Flat, same node | Flat, two nodes |
|---|---|---|---|---|
| Multicast (default) | 5 of 5, 0.07 s | 0 of 5 | 5 of 5, 0.07 s | 5 of 5, 0.09 s |
| `ROS_STATIC_PEERS` | 5 of 5, 0.07 s | 5 of 5, 0.15 s | 5 of 5, 0.12 s | 5 of 5, 0.09 s |
| `ROS_DISCOVERY_SERVER` | 5 of 5, 0.67 s | 5 of 5, 0.74 s | 5 of 5, 0.68 s | 5 of 5, 0.88 s |
| `ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST` | 0 of 5 | 0 of 5 | 0 of 5 | 0 of 5 |
| Multicast, different `ROS_DOMAIN_ID` | 0 of 5 | 0 of 5 | 0 of 5 | 0 of 5 |
<!-- /table -->

- In the routed network multicast stays inside the node. Upstream asks for Cilium with multicast for this reason.
- `ROS_STATIC_PEERS` and the discovery server use unicast. They work in both networks.
- `LOCALHOST` keeps discovery inside the pod: two pods never meet.

Pods with `hostNetwork: true` share the address of the node. Two of them on one node behave differently:

<!-- table:host_network -->
| Two pods on one node | Runs with a message |
|---|---|
| `hostNetwork: true` | 0 of 5 |
| `hostNetwork: true` and `hostIPC: true` | 5 of 5 |
<!-- /table -->

Fast DDS sees one host and sends the data through shared memory in `/dev/shm`.
Each pod has its own `/dev/shm`, so the data never arrives. `hostIPC: true` shares it.

### Discovery server restart

With a discovery server, each node registers with the server and learns the other nodes from it.
The question: what happens when a new server pod replaces the old one, while the nodes run on?
`run discovery_restart` compares five designs, five times each.

<!-- table:discovery_restart -->
| Design | First start | Lost frames while the server is away | Server replaced, then a client | Server and two clients replaced at once |
|---|---|---|---|---|
| One server, headless Service | 5 of 5, 13.2 s | 3 ± 5 | 0 of 5 | 0 of 5 |
| One server, Service with cluster IP | 5 of 5, 4.3 s | 7 ± 11 | 0 of 5 | 0 of 5 |
| One server, host network | 5 of 5, 4.3 s | 0 | 5 of 5, 1.9 s | 1 of 5, 2.3 s |
| No server, static peers | 5 of 5, 2.5 s | no server | no server | 3 of 4, 1.9 s |
| Two servers, host network (our manifest) | 5 of 5, 4.1 s | 0 | 5 of 5, 1.9 s | 5 of 5, 4.1 s |
<!-- /table -->

- While the server is away, the data keeps flowing: the nodes already know each other. A few frames get lost in some runs.
- A headless Service gives the name only to a Ready pod. The nodes start first, fail the name check and wait for the back-off.
- A new server pod in the pod network has a new address. The running nodes keep the old one, so a new node finds nobody.
- On the host network the new server pod has the old address. The running nodes find it again.
- Two servers survive a restart of everything at once. That is the design of [`manifests/20-discovery.yaml`](manifests/20-discovery.yaml).

## 4. ROS 2 QoS and the probes of Kubernetes

Kubernetes knows three probes. A startup probe waits for a slow start.
A liveness probe restarts a container that hangs. A readiness probe removes a pod from its Services.
ROS 2 traffic does not go through Services. DDS finds the pods by itself.
So readiness does not stop the data of a pod, and a probe that asks the wrong question does harm.

`run probes` puts a hang into the executor of the perception node with SIGUSR1. The process stays alive, but no callback runs.

<!-- table:hang -->
| Probe design | Detected (s) | SIGKILL (s) | New process (s) | Longest time without a target (s) |
|---|---|---|---|---|
| No liveness probe | never | never | never | more than 30 (end of the test) |
| Liveness probe on the executor | 6.56 ± 1.11 | 7.57 ± 1.11 | 7.65 ± 1.12 | 9.06 ± 1.12 |
<!-- /table -->

The next test switches the camera off for 60 s and back on, with two liveness probes.

<!-- table:camera_off -->
| Liveness probe asks | Restarts of perception | Camera back to first target (s) |
|---|---|---|
| Does my executor run? (`/livez`) | 0 | 0.54 ± 0.61 |
| Is my input fresh? (`/inputz`) | 4 | 37.56 ± 0.78 |
<!-- /table -->

- A liveness probe on the executor finds the hang, and the restart repairs it.
- A liveness probe on the input restarts a healthy perception node four times. The back-off then delays the return of the stream.
- A pod that is never Ready still sends its targets: `results/probes.json` field `unready_pod_still_publishes`.
- A reliable reader and a best-effort writer do not match. The pod stays Running, and ROS 2 only logs a warning. Only a readiness probe on the output shows it: field `qos_mismatch`.

## 5. Rolling update without a gap

A change to the pod template makes a new ReplicaSet. The Deployment moves pods from the old one to the new one.
`maxSurge` and `maxUnavailable` decide the order. The readiness probe decides when a new pod counts.
`run rollout` changes the version of the perception node five times for each strategy.
The new pod needs 3 s of warm-up before it reports Ready.

<!-- table:rollout -->
| Strategy | Kubernetes reports the end after (s) | Longest time without a target (s) | Lost frames | Frames with two answers |
|---|---|---|---|---|
| `Recreate` | 6.33 ± 0.73 | 4.58 ± 0.21 | 91 ± 4 | 0 |
| `maxSurge: 0`, `maxUnavailable: 1` | 6.14 ± 0.77 | 4.61 ± 0.79 | 91 ± 16 | 0 |
| `maxSurge: 1`, no probe | 0.78 ± 0.05 | 4.07 ± 0.07 | 80 ± 1 | 0 |
| `maxSurge: 1`, readiness probe (our manifest) | 6.44 ± 0.74 | 0.05 | 0 | 13 ± 7 |
<!-- /table -->

![Targets of the old and the new version during one update for each strategy](figures/rollout.png)

Each mark is one target at the decision node, blue from the old pod and orange from the new pod.

- Only the new pod first with a readiness probe has no gap. For a short time both pods send, so some frames get two targets.
- Without a probe Kubernetes ends the update in under a second and stops the old pod. The new pod is not ready yet.
- With one free GPU only, the surge pod stays `Pending` and the old pod keeps working: field `surge_without_free_gpu`.

## 6. A crash and the back-off

When a container ends, the node agent starts it again in the same pod. That is `restartPolicy: Always`.
A container that fails again and again waits longer before each start. The wait doubles: 10 s, 20 s, 40 s, up to 300 s.
`run crash` sends SIGKILL to the perception process ten times.

<!-- table:crash -->
| Step after SIGKILL | Time (s) |
|---|---|
| The agent sees that the process ended | 0.52 ± 0.21 |
| The new process starts | 0.62 ± 0.22 |
| Longest time without a target | 2.45 ± 0.25 |
| Lost frames | 48 ± 5 |
<!-- /table -->

Three containers that always fail show the back-off. The table gives the time between two starts, over three pods.

<!-- table:crash_loop -->
| Starts | Time between them (s) |
|---|---|
| 1 to 2 | 0.1 |
| 2 to 3 | 10.3 |
| 3 to 4 | 20.2 |
| 4 to 5 | 40.2 |
| 5 to 6 | 80.9 |
| state after 170 s | `back-off 160s restarting failed container=main` |
<!-- /table -->

## 7. A lost node

The node agent renews its lease each 10 s. After 50 s without a renewal the controller manager marks the node `NotReady`.
Source: `kube-controller-manager --help` of v1.37.4, flag `--node-monitor-grace-period`.
Then the taint `node.kubernetes.io/unreachable` goes on the node. A pod leaves after its toleration time.
The API server gives each pod a toleration of 300 s, unless the pod has its own (`--default-unreachable-toleration-seconds`).
`run node_loss_*` pulls the network cable of the GPU node that runs perception.

<!-- table:node_loss -->
| Setup | Runs | Node `NotReady` (s) | Pod evicted (s) | New pod Ready (s) | Longest time without a target (s) | Lost frames |
|---|---|---|---|---|---|---|
| 1 pod, toleration 300 s (default) | 3 | 47.1 ± 9.5 | 347.2 ± 9.4 | 349.4 ± 9.4 | 349.0 ± 9.4 | 6,979 ± 188 |
| 1 pod, toleration 5 s | 5 | 46.9 ± 6.4 | 52.0 ± 6.4 | 54.7 ± 6.4 | 54.1 ± 6.3 | 1,080 ± 126 |
| 2 pods on 2 nodes | 5 | 50.3 ± 2.4 | - | - | 0.06 ± 0.01 | 0 |
<!-- /table -->

- With one pod the robot is blind until a new pod runs on the other GPU node.
- A shorter toleration cuts that time from about six minutes to about one minute. Our manifest uses 5 s.
- A second pod on the other node hides the loss: the decision node takes the targets of the survivor.

## 8. The edge without the cloud

KubeEdge runs a part of the node agent on the edge device. It keeps the pods and their ConfigMaps on the local disk.
When the cloud is away, the device goes on and even repairs a crash from that copy.
The lab has the same idea as an option of the agent (`"edge": true`). It is not KubeEdge.

`run edge_api_down` stops the API server for 60 s while the whole loop runs on `robot-1`. After 15 s it kills the perception process.

<!-- table:api_down -->
| In the 60 s without an API server | Lost frames before the crash | Crash repaired without the API server | Time without a target after the crash (s) |
|---|---|---|---|
| The agent keeps running | 0 | 5 of 5 | 2.55 ± 0.04 |
| The agent restarts too | 0 | 0 of 5 | 42.83 ± 0.49 |
| The agent restarts, with a copy on its disk | 0 | 5 of 5 | 1.77 ± 0.09 |
<!-- /table -->

- The running pods do not need the API server. The decision node loses no frame before the crash.
- The node agent repairs the crash from its memory.
- An agent that restarts during the outage knows nothing. With the copy on its disk it starts the pods again.

`run edge_cut` pulls the cable of the robot for 90 s instead. Now the cloud also loses the robot, and the taints apply.
In three variants the perception process dies 30 s into the cut.

<!-- table:edge_cut -->
| Variant | Stream runs at the end of the cut | Stream runs 90 s after the cut | Pods replaced after the cut | Longest time without a target in the cut (s) | Longest time without a target after the cut (s) |
|---|---|---|---|---|---|
| Toleration 5 s, no crash | 5 of 5 | 5 of 5 | 2 | 0.06 ± 0.01 | 3.48 ± 2.36 |
| Toleration without a limit, no crash | 5 of 5 | 5 of 5 | 0 | 0.06 ± 0.01 | 0.06 |
| Crash, no name check at the start | 0 of 5 | 0 of 5 | 0 | 60.00 ± 0.02 | 100.83 ± 0.96 |
| Crash, name check at the start | 0 of 5 | 5 of 5 | 0 | 60.00 ± 0.01 | 28.13 ± 0.21 |
| Crash, name check, DNS also on the robot | 5 of 5 | 5 of 5 | 0 | 2.37 ± 0.41 | 0.06 ± 0.00 |
<!-- /table -->

- During the cut the robot works on: the pods run and the discovery servers are on the robot.
- With a toleration of 5 s the cloud deletes the robot pods. When the cable returns, the agent ends them and starts new ones.
- A container that restarts during the cut asks the DNS of the cloud for the names of the discovery servers.
- Without the name check, ROS 2 starts alone and stays alone.
- With the name check, the container fails and retries until the names resolve again. The back-off of these failed starts delays the stream after the cut.
- A DNS server on each node keeps the names on the robot. The lab runs CoreDNS on the network of each node, as NodeLocal DNSCache does.

## 9. A bad radio link

The robot sends each image as one UDP message of about 19 KB. The IP layer cuts it into packets of 1,480 bytes.
One lost packet loses the whole image, so the image arrives with the probability (1 - p)^n for n packets.
A reliable writer sends the lost parts again. Its queue and the memory of the kernel set the limits.
`run radio` adds 5 ms of delay and packet loss to the link of the robot.

<!-- table:radio -->
| Images | Delivered at 0 % loss (%) | at 1 % (%) | at 3 % (%) | Delay p95 at 1 % (ms) | Delay p95 at 3 % (ms) | Incomplete packets in the kernel at 3 % (MiB) |
|---|---|---|---|---|---|---|
| calculation for one try | 100 | 87 | 65 |  |  |  |
| best effort | 100 | 87 | 34 | 17 | 17 | 4.0 |
| reliable, queue 1 | 100 | 88 | 33 | 17 | 17 | 4.0 |
| reliable, queue 20 | 100 | 99 | 11 | 590 | 1,924 | 4.0 |
| best effort, kernel tuned | 100 | 87 | 64 | 17 | 17 | 0.8 |
| reliable, queue 20, kernel tuned | 100 | 100 | 97 | 560 | 940 | 3.3 |
<!-- /table -->

![Delivered images against packet loss, with the default and the tuned kernel settings](figures/radio.png)

The dashed curve is the calculation for one try. Each small dot is one run of 15 s.

- At 1 % loss best effort follows the calculation: each lost packet costs a whole image.
- Reliable with a queue of 1 does not help. The next image replaces the image that waits for a repair.
- Reliable with a queue of 20 repairs almost all images at 1 % loss. The delay grows to several hundred milliseconds.
- At 3 % loss the incomplete images fill the reassembly memory of the kernel: 4 MiB here. Then the kernel drops new fragments of complete images too.
- The ROS 2 guide "DDS tuning information" gives the remedy: `ipfrag_time=3`, `ipfrag_high_thresh=134217728`. With it, best effort follows the calculation again, and a queue of 20 repairs most images.

The guide lives in [ros2/ros2_documentation](https://github.com/ros2/ros2_documentation/blob/jazzy/source/How-To-Guides/DDS-tuning.rst), section "Cross-vendor tuning".
It names 262144 bytes as the default of `ipfrag_high_thresh`. The kernel of this machine reports 4194304: field `kernel_default`.
A pod sets these values with `securityContext.sysctls`. The names `net.*` belong to the network namespace of the pod.
A real kubelet accepts `net.ipv4.ipfrag_*` only from its list `--allowed-unsafe-sysctls`. Source: the Kubernetes page "Using sysctls in a Kubernetes Cluster".

## Upstream tutorials

### Server-side dry run of each manifest

`lab.sh validate` sends each object of each file in `third_party/ros_k8s/yaml` with `kubectl apply --dry-run=server`.
Then it loads the two OpenKruise definitions and sends the failed objects again.

<!-- table:upstream -->
| File | Objects | Server-side dry run | Reason |
|---|---|---|---|
| `headlamp-admin.yaml` | 2 | passes | - |
| `kind-multiple-node.yaml` | 1 | not an API object | It is the input of the `kind` program, not an object of the Kubernetes API. |
| `ros1-daemonset.yaml` | 1 | passes | - |
| `ros1-multinode-hostnic.yaml` | 3 | passes | - |
| `ros1-multinode.yaml` | 6 | passes | - |
| `ros2-config.yaml` | 4 | passes | - |
| `ros2-data-sharing.yaml` | 1 | passes | - |
| `ros2-domain-configmap.yaml` | 4 | passes | - |
| `ros2-fastdds-discovery-server-apps.yaml` | 6 | passes | - |
| `ros2-fastdds-discovery-server.yaml` | 4 | passes | - |
| `ros2-gazebo-gui.yaml` | 1 | passes | - |
| `ros2-gazebo.yaml` | 2 | passes | - |
| `ros2-kruise-cloneset.yaml` | 1 | passes with the CRD | The kind `CloneSet` exists only after the installation of OpenKruise. |
| `ros2-kruise-daemonset.yaml` | 1 | passes with the CRD | This `DaemonSet` belongs to `apps.kruise.io`, so it also needs OpenKruise. |
| `ros2-localhost.yaml` | 2 | passes | - |
| `ros2-microros-agent.yaml` | 2 | passes | - |
| `ros2-nvidia-gpu.yaml` | 1 | passes | - |
| `ros2-sample-hostnic.yaml` | 2 | passes | - |
| `ros2-sample.yaml` | 6 | passes | - |
| `ros2-security-config.yaml` | 1 | passes | - |
| `ros2-security-sample.yaml` | 2 | passes | - |
| `ros2-turtlesim.yaml` | 3 | passes | - |
| `ubuntu24-daemonset.yaml` | 1 | passes | - |
<!-- /table -->

### The ROS 2 samples in the lab

`lab.sh validate --run` applies the ROS 2 samples unchanged, in both pod networks, and counts the messages of each listener.
The image names `tomoyafujita/ros:*` stand for the pixi environment, as `ros:jazzy` does.

<!-- table:upstream_run -->
| Sample | Messages, routed network | Messages, flat network |
|---|---|---|
| `ros2-sample.yaml`: 3 talkers, 3 listeners, multicast | ros2-listener-1 (same node): 17; ros2-listener-2 (same node): 18; ros2-listener-3 (other node): 0 | ros2-listener-1 (same node): 20; ros2-listener-2 (other node): 20; ros2-listener-3 (same node): 20 |
| `ros2-localhost.yaml`: `LOCALHOST` in each pod | 8 listeners, 14 messages each | 8 listeners, 11 to 14 messages each |
| `ros2-domain-configmap.yaml`: domains 5 and 10 from a ConfigMap | ros2-fastdds-listener-id10: 0; ros2-fastdds-listener-id5: 0 | ros2-fastdds-listener-id10: 18; ros2-fastdds-listener-id5: 18 |
| `ros2-fastdds-discovery-server*.yaml`: two servers, headless Services | ros2-listener-1: 24; ros2-listener-2: 24; ros2-listener-3: 24 | ros2-listener-1: 24; ros2-listener-2: 24; ros2-listener-3: 24 |
| `ros2-data-sharing.yaml`: zero copy in one pod | 8 listeners, 11 messages each | not run |
| `ros2-security-*.yaml`: SROS 2 enclaves | restarts 2, exit code 250: `failed to initialize rcl node: This Fast DDS version doesn't have the security libraries` | not run |
| `ros2-nvidia-gpu.yaml`: 1 GPU | scheduled on `gpu-1` | not run |
<!-- /table -->

### Fact check of the upstream documentation

<!-- table:fact_check -->
| Upstream text | Statement | Test in the lab | Result |
|---|---|---|---|
| [`ROS2_Deployment_Demonstration.md` line 10](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Demonstration.md#L10) | Most CNI plugins carry no multicast, so DDS discovery fails across nodes. | Routed network, two nodes: 0 of 5 runs with an image; one node: 5 of 5. | Agrees. |
| [`ROS2_Deployment_Intermediate.md` line 134](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Intermediate.md#L134) | The discovery server sample needs no multicast. | Routed network: 24, 24, 24 messages for the three listeners. | Agrees. |
| [`ROS2_Deployment_Intermediate.md` line 152](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Intermediate.md#L152) | `-i` is mandatory with Fast DDS 2.x. | Without `-i`: `Server id is mandatory if not defined in the XML file: use -i or --server-id option.`, then `exit 1`. | Agrees. |
| [`ROS2_Deployment_Intermediate.md` line 222](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Intermediate.md#L222) | Without `ROS_SUPER_CLIENT=true`, `ros2 topic list` shows two topics. | Without: 2 topics; with: 5 topics. | Agrees. |
| [`ROS2_Deployment_Intermediate.md` line 117](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Intermediate.md#L117) | Fast DDS puts its shared memory files on the tmpfs of the pod. | `ls /dev/shm` in a listener container: `fastrtps_6008393ed619e3f7`, `fastrtps_6008393ed619e3f7_el`, and more. | Agrees. |
| [`ROS2_Deployment_Intermediate.md` line 600](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Intermediate.md#L600) | A pod that asks for more GPUs than the cluster has stays `Pending`. | `0/4 nodes are available: 1 node(s) had untolerated taint(s), 3 Insufficient nvidia.com/gpu` | Agrees. |
| [`Robotics_System_General.md` line 111](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/Robotics_System_General.md#L111) | "`Allocatable` CPU is now set to 2 and memory is 4GB as specified." | The printed 3482965601 bytes are 7995408Ki minus 4 GiB minus 5 %: 3.24 GiB. `test_allocatable_gives_the_number_of_the_upstream_example` computes the same number. | The printed value is right. The text could say that 4 GiB is the reservation, and the rest is allocatable. |
| [`ROS2_Deployment_Demonstration.md` line 177](https://github.com/fujitatomoya/ros_k8s/blob/ce1f4c7762a407c6200a6b53a541825f4974823b/docs/ROS2_Deployment_Demonstration.md#L177) | Enable `hostNetwork: true` when the containers need the host interface. | Two host-network pods on one node: 0 of 5 runs with an image; with `hostIPC: true`: 5 of 5. | A note on `hostIPC` would help: Fast DDS then uses shared memory. |
<!-- /table -->

## Verification

| Check | Command | Result |
|---|---|---|
| Rules of the node agent against independent numbers: Student t table, the allocatable example of upstream, back-off, probes, address order | `bash integrations/ros_k8s/lab.sh test tests/test_logic.py` | see below |
| Stream analysis on streams made by hand | `bash integrations/ros_k8s/lab.sh test tests/test_stream.py` | see below |
| Node agent against the real control plane: isolation, DNS, Services, volumes, Jobs, probes, grace period, logs, memory limit | `bash integrations/ros_k8s/lab.sh test tests/test_lab.py` | see below |
| Tables of this page against `results/` | `pixi run --frozen -e ros python integrations/ros_k8s/report.py --check` | exit 0 |

<!-- table:tests -->
| File | Tests | Passed | Failed | Seconds |
|---|---|---|---|---|
| `test_lab.py` | 20 | 20 | 0 | 44 |
| `test_logic.py` | 37 | 37 | 0 | 0 |
| `test_stream.py` | 6 | 6 | 0 | 0 |
<!-- /table -->

The node code also ran outside the lab, in the official image `ros:jazzy` with two discovery servers.
[`image_check.sh`](image_check.sh) does it with Docker, or with Apptainer or Singularity.

<!-- table:image_check -->
| Item | Value |
|---|---|
| Image | `ros:jazzy`: Ubuntu 24.04.5 LTS |
| ros-jazzy-ros-base | 0.11.0-1noble.20261105.164630 |
| ros-jazzy-fastrtps | 2.14.7-1noble.20260911.035053 |
| ros-jazzy-rclpy | 7.1.13-1noble.20261105.084753 |
| python3-numpy | 1:1.26.4+ds-6ubuntu1 |
| `/readyz` of camera | 200: `ok: 270 frames, 1 readers` |
| `/readyz` of perception | 200: `ok: last result 0.03 s ago, 1 readers` |
| `/readyz` of decision | 200: `ok: last target 0.03 s ago` |
| Targets at the decision node | 369 |
<!-- /table -->

## Scope of the numbers

- All nodes of one run share one machine, one kernel and its CPUs. Other jobs ran on the machine at the same time.
- The results files come from three machines of the same Linux kernel. The field `host` names each machine by a pseudonym.
- The node agent is Python. Its timings follow the defaults of the kubelet: probe periods, a relist each 1 s, a lease each 10 s. They are not kubelet timings.
- The perception node finds a bright block. A neural network would add load, and `INFERENCE_MS` adds only its time.
- No number here comes from a real robot or a real radio.

## Origin and license

The code, the manifests and the text of this folder are original work under the Apache-2.0 license of this repository.
The tutorials [fujitatomoya/ros_k8s](https://github.com/fujitatomoya/ros_k8s/tree/ce1f4c7) by Tomoya Fujita (CC BY 4.0) gave the questions and two ideas.
[`manifests/20-discovery.yaml`](manifests/20-discovery.yaml) follows the idea of `yaml/ros2-fastdds-discovery-server.yaml`: two servers behind Service names.
The node labels `nodetype` follow `yaml/ros2-domain-configmap.yaml`. This folder copies no upstream text or YAML.
`install.sh` downloads Kubernetes v1.37.4, etcd v3.7.5, CoreDNS v1.14.6 and two OpenKruise v1.9.2 definitions, all Apache-2.0. They are not part of the repository.
