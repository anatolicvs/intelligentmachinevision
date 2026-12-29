# A robot benchmark on Kubernetes, without root and next to Slurm

## Overview

The OpenArm benchmark of [`real2sim2real/openarm`](../../real2sim2real/openarm/README.md) asks one question: does the robot hold an object by friction alone?
It runs 250 simulated picks: 50 layouts with 5 values of finger friction.
This folder runs that benchmark on a real [Kubernetes](https://github.com/kubernetes/kubernetes/tree/v1.37.4) cluster.
The machine needs no root account and no Docker.
Then it breaks the cluster during the run and checks every pick against the result file in git.

The same image also runs under Slurm with Apptainer or Singularity.
So you see what each scheduler gives you for the same work.

![One image definition, two schedulers](assets/flow_pipeline-k8s-two-paths.png)

*Read from left to right. The upper path uses Kubernetes, the lower path uses Slurm; both write the same shard files.*

The cluster is not a simulation. The control plane and the kubelets are the official v1.37.4 binaries, with etcd v3.7.5.
containerd and crun start the pods. All nodes of the cluster share one machine, and the whole cluster can live inside one Slurm job.
The sister lesson [`integrations/ros_k8s`](../ros_k8s/README.md) gives the control plane. Its nodes run a small Python agent; the nodes here run the real kubelet.

### Results

#### How fast

<!-- table:scale -->
| Pods at a time | Runs | Kubernetes, mean (range) | Speed-up | Same shards from the SIF, no Kubernetes |
| --- | --- | --- | --- | --- |
| 1 | 1 | 506.4 s | 1.0 | not run |
| 4 | 3 | 128.8 s (127.0 to 129.9) | 3.9 | not run |
| 16 | 3 | 37.8 s (36.0 to 38.8) | 13.4 | 32.3 s (32.2 to 32.5) |
| 64 | 3 | 13.0 s (12.9 to 13.2) | 39.0 | 10.7 s (10.6 to 10.9) |
<!-- end:scale -->

The benchmark has 50 shards. One shard holds the 5 friction values of one layout.
The speed-up compares each row with one pod at a time.
A pod costs a few seconds before its first pick: Kubernetes starts it, then Python loads MuJoCo.
With 64 places for 50 shards, the slowest shard and that start time set the end.
With 64 at a time, Kubernetes adds about 2 s to the same shards from the SIF.
The row with 16 is no fair race: the pods spread over 64 cores, the SIF runs stay on 16.

#### What happens when something breaks

<!-- table:faults -->
| Fault | Runs | Shards started again | First new pod after | Last shard done | Shards done |
| --- | --- | --- | --- | --- | --- |
| None | 3 | 0 |  | 38.1 s (37.7 to 38.9) | 50 of 50 |
| SIGKILL to the program of one pod | 3 | 1, 1, 1 | 10.0 s (10.0 to 10.0) | 39.0 s (37.8 to 40.3) | 50 of 50 |
| `kubectl delete pod` | 3 | 1, 1, 1 | 12.0 s (12.0 to 12.0) | 38.0 s (37.8 to 38.3) | 50 of 50 |
| One of four nodes lost, with its pods | 3 | 4, 4, 4 | 58.6 s (56.9 to 61.9) | 82.9 s (80.7 to 86.8) | 50 of 50 |
<!-- end:faults -->

Each fault happens after 10 finished shards, with 16 pods at a time.
Kubernetes starts only the lost shards again, without help.
A lost shard waits about 10 s before its next try. That is the back-off of the Job controller.
A lost node takes longest. The control plane waits 50 s for a sign of life, and the pods tolerate 5 s more.

The lost node also shows a trap. All 50 shards had results, and the Job still did not become `Complete`.
Kubernetes waits for the end of every pod, but the dead node has no kubelet that reports it.
The four pods of that node stay in `Terminating`. In each run the Job was still open 20 s after the last shard.
An operator who knows that the machine is off gives the node this taint:

```bash
kubectl taint node worker-1 node.kubernetes.io/out-of-service=nodeshutdown:NoExecute
```

The Job was then complete after 5 to 11 s. The experiment does this step by itself.

#### The numbers are the numbers in git

<!-- table:same -->
| Path | Runs | Same outcome | Every digit equal | Largest difference of the lift height |
| --- | --- | --- | --- | --- |
| Kubernetes, no fault | 13 | 3250 of 3250 | 130 of 3250 | 15 µm |
| Kubernetes, with a fault | 9 | 2250 of 2250 | 90 of 2250 | 15 µm |
| SIF on the same machine | 6 | 1500 of 1500 | 60 of 1500 | 15 µm |
| SIF in a Slurm array on several machines | 1 | 250 of 250 | 35 of 250 | 15 µm |
<!-- end:same -->

Success and failure agree for every pick with [`openarm_benchmark_openarm_truth.json`](../../real2sim2real/results/openarm_benchmark_openarm_truth.json).
The last digits of the floating-point numbers differ between processor types.
So compare outcomes, and give a tolerance for lengths.

## Core Architecture

### Words used here

| Word | Meaning |
|---|---|
| Shard | One part of the work: the picks of one layout. |
| Pod | The unit that Kubernetes starts: here one container with one shard. |
| Indexed Job | A Kubernetes object that says "finish shards 0 to 49, 16 at a time". Each pod reads its number from `JOB_COMPLETION_INDEX`. |
| kubelet | The official program on each node. It starts the pods and reports their state. |
| Image archive | One file with the image, from `podman save`. |
| SIF | The one-file image format of Apptainer and Singularity. |
| User namespace | A Linux feature: a normal account is root inside its own small world, and only there. |

### Files

| File | Role |
|---|---|
| [`Containerfile`](Containerfile) | The one image definition: Python, MuJoCo, the benchmark code. |
| [`build_image.sh`](build_image.sh) | Builds it without root. Writes the archive for containerd and the SIF from that archive. |
| [`worker.py`](worker.py) | The program in the container: one shard, or the merge. It knows no scheduler. |
| [`manifests/benchmark.yaml`](manifests/benchmark.yaml), [`manifests/merge.yaml`](manifests/merge.yaml) | The Indexed Job and the merge Job. |
| [`cluster.py`](cluster.py) | Nodes with kubelet, containerd, crun and the CNI plugin `bridge`, on top of the control plane of `ros_k8s`. |
| [`experiments.py`](experiments.py), [`demo.sh`](demo.sh) | The measurements and their command line. |
| [`slurms/pipeline_k8s.sh`](../../slurms/pipeline_k8s.sh) | The whole cluster as one Slurm job. |
| [`slurms/pipeline_array.sh`](../../slurms/pipeline_array.sh), [`merge_array.sh`](merge_array.sh) | The same shards as a Slurm array, no Kubernetes. |

### Why a retry is safe

1. A shard depends only on its number. A second try gives the same picks.
2. A shard writes to a temporary name and renames the file at the end. A killed shard leaves no half file under the real name.
3. The merge refuses a missing shard, a double shard and a missing pick.

Kubernetes can start one index two times, for example after a lost node.
So these three rules are not optional.

### A kubelet with one user ID

The [Kubernetes guide for rootless nodes](https://kubernetes.io/docs/tasks/administer-cluster/kubelet-in-userns/) asks for a range of extra user IDs in `/etc/subuid`.
Many computing centres give no such range. The cluster here runs with one ID, because of these settings:

| Obstacle | Setting | Where |
|---|---|---|
| The kubelet cannot write kernel settings of the machine. | Feature gate `KubeletInUserNamespace` (beta since v1.37). | `kubelet_config` |
| An image holds files of several owners. | The build ignores the owners and makes one layer with files of root. | `build_image.sh` |
| The upstream `pause` container runs as user 65535. | A copy of it that runs as root of the user namespace. | `build_image.sh` |
| containerd asks for terminals of group 5. crun stops with `mount devpts: Invalid argument`. | A wrapper removes `gid=5` from the container configuration. | `crun_wrapper` |
| crun makes a kernel keyring for each container. The key limit of the account ends this with `Disk quota exceeded`. | The wrapper adds `--no-new-keyring`. All containers share one keyring. | `crun_wrapper` |
| The account may not write cgroups. | `cgroupsPerQOS: false`, `disable_cgroup = true`, `--cgroup-manager=disabled`. | `cluster.py` |
| The kubelet writes to fixed paths in `/var/lib` and `/var/log`. | Each node has its own mount namespace with empty folders there. | `start_containerd` |

### Slurm with Apptainer, or Kubernetes?

| Question | Slurm + Apptainer or Singularity | Kubernetes |
|---|---|---|
| What is it made for? | Jobs that start, compute and end, on shared machines with a queue. | Services that must stay up, and jobs next to them. |
| Who starts a lost shard again? | `--requeue` after a node failure. A program that fails stays failed until you submit it again. | The Job controller, for both cases, with a limit for each shard. |
| How do you say "16 at a time"? | `--array=0-49%16` | `parallelism: 16` |
| Shard number | `SLURM_ARRAY_TASK_ID` | `JOB_COMPLETION_INDEX` |
| Merge after the shards | `--dependency=afterok:JOB` | A second Job that a script or a workflow tool such as Argo Workflows creates. |
| Fair share, long queues, MPI, whole nodes | Built in. | Needs additions, for example Kueue. |
| Update without a gap, health checks, a stable address | Not its task. | Built in: see [`ros_k8s`](../ros_k8s/README.md). |
| Image | SIF, one file on the shared disk. It runs as you. | OCI image from a registry. |
| Can Kubernetes run a SIF? | | Not with containerd. Sylabs archived its [singularity-cri](https://github.com/sylabs/singularity-cri) plugin. Build the SIF from the OCI image instead. |

For this benchmark alone, on a cluster with Slurm, take the Slurm array: it is one short script.
Take Kubernetes when the pipeline must run in a cloud or on robots, or beside services, or must repair itself.
Keep the program free of both, as `worker.py` does. Then the choice stays open.

## Prerequisites

| Need | Check |
|---|---|
| Linux on x86_64, cgroup v2, unprivileged user namespaces, overlay mounts in them (kernel 5.11 or newer) | `bash integrations/pipeline_k8s/demo.sh doctor` |
| Podman, and Apptainer or Singularity, for the image build | `podman --version` |
| [pixi](https://pixi.sh) 0.68 or newer, with the environment `ros` of [`pixi.toml`](../../pixi.toml): it holds the Python of the cluster scripts | `pixi run --frozen -e ros python --version` |
| 8 CPU cores for a try, 64 for the full table | `nproc` |
| About 0.7 GB in `$IMV_DATA` (default `~/imv_data`) | `df -h ~` |

## Quickstart

Run all commands from the repository root.

1. Download the control plane.

   ```bash
   bash integrations/ros_k8s/install.sh
   ```

2. Download the kubelet and the container runtime.

   ```bash
   bash integrations/pipeline_k8s/install.sh
   ```

3. Build the image archive and the SIF.

   ```bash
   bash integrations/pipeline_k8s/build_image.sh
   ```

4. Download the scene with the OpenArm.

   ```bash
   export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
   hf download anatolicvs/openarm-r2s-scenes --repo-type dataset \
     --revision 7dba860e70e39e607667847adb5f0d73b6828458 --include "truth/*" \
     --local-dir "$IMV_DATA/real2sim2real/openarm_release"
   ```

5. Check the machine.

   ```bash
   bash integrations/pipeline_k8s/demo.sh doctor
   ```

6. Start a cluster with two nodes, run two shards and show the pods. This takes less than a minute.

   ```bash
   bash integrations/pipeline_k8s/demo.sh smoke
   ```

7. Repeat every measurement, on this machine or as one Slurm job.

   ```bash
   bash integrations/pipeline_k8s/demo.sh all
   sbatch slurms/pipeline_k8s.sh
   sbatch slurms/pipeline_k8s.sh node node node
   ```

8. Run the same shards as a Slurm array.

   ```bash
   sbatch slurms/pipeline_array.sh
   ```

On a cluster that already exists, push the image to its registry. Then set `image:` and the two volumes in `manifests/`, and use `kubectl apply -f`.

## API/Interface

| Command of `demo.sh` | What it does |
|---|---|
| `doctor` | Shows which files and which kernel features are there. |
| `smoke` | Two nodes, two shards, then the list of nodes and pods and one log. |
| `scale`, `faults`, `sif` | One group of measurements. Writes `results/NAME.json`. |
| `node` | Loses one of four nodes. Writes `results/node_loss.json`. |
| `all` | All groups, with one node loss. |
| `test` | The unit tests, then `smoke`. |

| Variable | Default | Meaning |
|---|---|---|
| `WORKERS`, `CPUS_PER_NODE` | `4`, `16` | Size of the cluster. The product must fit the machine. |
| `SCENE_DIR` | the scene of step 4 | A `robot.openarm` folder of another scene. |
| `PIPELINE_K8S_HOME` | `$IMV_DATA/k8s_demo` | Binaries, images and run folders. |
| `RESULTS_DIR` | `integrations/pipeline_k8s/results` | Where the result files go. |

## Verification

```bash
bash integrations/pipeline_k8s/demo.sh test
python3 integrations/pipeline_k8s/report.py --check
```

The tests check the shards, the merge, the node configuration, the manifests and every committed result file. Then they start a cluster.

### Limits

- All nodes share one machine. The lost node is a set of killed processes and a cut virtual cable, not a broken computer.
- Nothing enforces CPU or memory limits. The scheduler counts the requests, and `taskset` keeps each node on its cores.
- The kubelet cannot read the size of the disk in memory, so it does not evict pods under pressure.
- There is no cluster DNS and no kube-proxy, because the Jobs need no Service. `ros_k8s` shows both.
- The cluster ends with its command. It is for learning and tests, not for a service.

## Sources

| Source | Used for |
|---|---|
| [kubernetes/kubernetes v1.37.4](https://github.com/kubernetes/kubernetes/blob/v1.37.4/pkg/features/kube_features.go) | State of the feature gate `KubeletInUserNamespace` |
| [Running node components as a non-root user](https://kubernetes.io/docs/tasks/administer-cluster/kubelet-in-userns/) | Settings of kubelet and containerd |
| [Jobs](https://kubernetes.io/docs/concepts/workloads/controllers/job/) | Indexed Jobs, `backoffLimitPerIndex`, two pods for one index |
| [Node shutdown](https://kubernetes.io/docs/concepts/cluster-administration/node-shutdown/) | The taint `out-of-service` |
| [Apptainer: Docker and OCI](https://apptainer.org/docs/user/main/docker_and_oci.html) | A SIF from a `docker-archive` |
