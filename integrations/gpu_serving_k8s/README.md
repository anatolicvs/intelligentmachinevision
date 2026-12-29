# Serve a robot policy on several GPUs, and update it while the robots work

## Overview

A simulated robot pushes a T-shaped block onto a target. Its policy, the trained network, does not run on the robot.
Every 0.8 s the robot sends two camera pictures over the network and gets its next eight moves back.
This folder runs the policy on [Kubernetes](https://github.com/kubernetes/kubernetes/tree/v1.37.4), with one server on each GPU of a machine.
No step needs root.

![From two versions on Hugging Face to robots that play](assets/flow_gpu-serving-k8s.png)

*Read from left to right. The dashed frame is the Kubernetes cluster. Its Service sends each request to a server that is ready.*

I built this folder as a circle: a question, a guess, an experiment, a result, and the next question.
A guess that failed stays in the text, because it shows why the final way is needed.
Every number comes from a file in [`results/`](results), and one command repeats each experiment.

### 1. Can Kubernetes give each server its own GPU, without root?

My guess: yes, with the [device plugin](https://github.com/NVIDIA/k8s-device-plugin) of NVIDIA and its default settings.

| Try | What happened | What I changed |
| --- | --- | --- |
| 1 | The container did not start. The list of the GPU files asks for the user group of the screen, and my cluster has one group. | I took the screen devices out of the list. A policy needs no screen. |
| 2 | The container did not start. The list names a socket in `/run`, and the cluster has its own `/run`. | I took the files of `/run` out of the list. |
| 3 | The servers were ready, but every request ended after 10 s without an answer. Server and robot sit on one network bridge, so the answer went back directly. The robot did not know the sender and dropped it. | The node now also replaces the address of the sender. |
| 4 | It works. Each server sees one GPU, and a fifth server on a machine with four GPUs waits: `Insufficient nvidia.com/gpu`. | |

### 2. Is one server fast enough for a robot?

A robot makes 10 moves per second and gets 8 moves for each request. So the answer must come in less than 0.8 s.
The network of the policy starts from noise and cleans it in 100 passes. That is the setting of the training.

My guess: a GPU at 100 % does all it can.

<!-- table:engines -->
| Network | Passes | Answer for 1 robot | Answer for 64 robots | Answers/s of one GPU |
| --- | --- | --- | --- | --- |
| PyTorch, 32 bit | 100 | 402 ms | 526 ms | 122 |
| PyTorch, 32 bit | 10 | 41 ms | 54 ms | 1,183 |
| PyTorch, 16 bit | 100 | 398 ms | 464 ms | 138 |
| PyTorch, 16 bit | 10 | 41 ms | 49 ms | 1,317 |
| TensorRT, 16 bit | 100 | 96 ms | 163 ms | 392 |
| TensorRT, 16 bit | 10 | 11 ms | 18 ms | 3,468 |
<!-- end:engines -->

With PyTorch and 100 passes, one answer takes 0.4 s. For 64 robots at once it takes 0.53 s. That fits into 0.8 s, but not twice.

### 3. The GPU is busy. Busy with what?

[NVIDIA Nsight Systems](https://docs.nvidia.com/nsight-systems/index.html) writes down every program that runs on the GPU.

<!-- table:profile -->
| Network | One answer | GPU busy | Kernel with the most time | Its share of the busy time |
| --- | --- | --- | --- | --- |
| PyTorch, 32 bit | 432 ms | 88 % | `nchwToNhwcKernel` | 65 % |
| TensorRT, 16 bit | 128 ms | 60 % | `sm90_xmma_fprop_implicit` | 42 % |
<!-- end:profile -->

My guess was wrong. With PyTorch, most of the busy time goes to `nchwToNhwcKernel`.
This kernel computes nothing. It copies numbers into another order before each convolution, again and again.
[TensorRT](https://github.com/NVIDIA/TensorRT) picks one order for the whole network when it builds the engine.
With TensorRT, the first kernel of the list is a convolution, so the GPU now does real work.
The table of step 2 shows the result: 96 ms instead of 402 ms. It also shows that 16-bit numbers alone bring little.

### 4. Does the network need all 100 passes?

The sampler [DDIM](https://arxiv.org/abs/2010.02502) can jump over most of them.
My guess: ten passes are ten times faster, and the robot loses some games.
Version `v2` plays the same 500 start positions with each setting. Kubernetes spreads the games over all GPUs as one Job.

<!-- table:passes -->
| Passes for one answer | Games | Won |
| --- | --- | --- |
| 100 | 500 | 67.4 % (63.2 to 71.4) |
| 20 | 500 | 67.2 % (63.0 to 71.2) |
| 10 | 500 | 63.4 % (59.1 to 67.5) |
| 5 | 500 | 65.0 % (60.7 to 69.1) |
<!-- end:passes -->

The first half of the guess was right, see the table of step 2. The second half was not: the intervals overlap, so I cannot measure a loss.
From here on, the servers use 10 passes when nothing else is written.

### 5. Many robots ask at the same moment. Who waits?

One answer for 32 robots takes hardly longer than an answer for one robot. So a server must collect the requests.
A server that starts at once may take one robot alone, and the other 31 robots wait until it ends.
My guess: a server that waits 20 ms before each answer takes all of them together and serves more robots.

<!-- table:gather -->
| Passes | The server waits | Median answer | 95 % faster than | Answers/s |
| --- | --- | --- | --- | --- |
| 100 | 0 ms | 0.49 s | 0.50 s | 24.7 |
| 100 | 20 ms | 0.56 s | 0.56 s | 23.7 |
| 10 | 0 ms | 0.04 s | 0.09 s | 37.9 |
| 10 | 20 ms | 0.06 s | 0.07 s | 37.2 |
<!-- end:gather -->

My guess was wrong. The typical answer gets slower by the wait, and the number of answers does not grow.
The server already collects requests without a wait: all robots that ask during one answer share the next one.
So the server starts at once, and the setting `GATHER_MS` stays at 0.

### 6. What do more GPUs bring?

My guess: twice the GPUs serve twice the robots.
The number of simulated robots grows step by step. "Served in time" means that 95 % of the answers came in less than 0.8 s.

<!-- table:scale -->
| Network | Passes | GPUs | Robots served in time | Answers/s | 95 % faster than |
| --- | --- | --- | --- | --- | --- |
| PyTorch, 32 bit | 100 | 1 | 64 | 48 | 0.57 s |
| PyTorch, 32 bit | 100 | 2 | none, already late with 64 | 46 | 0.81 s |
| PyTorch, 32 bit | 100 | 4 | none, already late with 128 | 91 | 0.82 s |
| TensorRT, 16 bit | 100 | 1 | 384 | 339 | 0.49 s |
| TensorRT, 16 bit | 100 | 2 | 768 | 659 | 0.68 s |
| TensorRT, 16 bit | 100 | 4 | 1,536 | 1,288 | 0.68 s |
| PyTorch, 32 bit | 10 | 1 | 1,024 or more | 755 | 0.69 s |
| PyTorch, 32 bit | 10 | 2 | 1,536 | 1,298 | 0.70 s |
| PyTorch, 32 bit | 10 | 4 | 2,048 or more | 2,104 | 0.44 s |
<!-- end:scale -->

With TensorRT the guess was right: 384, 768 and 1,536 robots on 1, 2 and 4 GPUs.
With PyTorch and 100 passes it was wrong. A second GPU makes 64 robots late, although one GPU served them in time.

One server pulls its robots into step: they ask together and share each answer. With several servers this order is lost.
A robot may then ask when its server has already started. It waits for two answers: the running one and its own.
So one answer must take less than half of the time that the robot has. PyTorch with 100 passes needs 0.4 s, exactly the half.

"Or more" means that my simulated robots ran out before the servers did. The 51 steps of this test hold 512,587 requests, and none failed.

### 7. Can the policy change while the robots play?

Version `v1` trained for 20,000 steps, version `v2` for 200,000 steps.
All robots play without a break. Kubernetes replaces one server after the other, and later goes back to `v1`.

<!-- table:update -->
| Version | Whole games | Won |
| --- | --- | --- |
| v1 | 668 | 34.6 % (31.1 to 38.3) |
| v2 | 424 | 65.6 % (60.9 to 69.9) |
<!-- end:update -->

The robots sent 37,262 requests during both changes, and none failed. The better version wins almost twice as many games.
A game counts only if one version gave all its answers.

### 8. What if a server dies?

I kill the program of one server while the robots play.

<!-- table:fault -->
|  | Requests | Failed | Answers/s | 95 % faster than |
| --- | --- | --- | --- | --- |
| All servers work | 1496 | 0 | 74.8 | 0.09 s |
| One server is gone | 848 | 27 | 74.3 | 0.09 s |
<!-- end:fault -->

Kubernetes noticed the dead server after 1.1 s and sent the robots to the other three. The new server was ready after 11 s.
27 requests failed in that time. A robot sends a failed request again after 0.2 s, so the games went on.
An update loses no request, but a crash does: a dead server cannot say goodbye.

## Core Architecture

### Words used here

| Word | Meaning |
| --- | --- |
| Policy | The trained network. Two pictures and two positions go in, the next eight target positions come out. |
| Pass | One run of the network. It takes a part of the noise out of the answer. |
| Pod | The smallest unit that Kubernetes starts. Here: one server with one GPU, or one group of simulated robots. |
| Deployment | The order "keep N of these pods alive". |
| Service | One fixed address for all servers. It knows which ones are ready. |
| Engine | A network that TensorRT has prepared for one type of GPU. |

### Files

| File | Task |
| --- | --- |
| [`policy.py`](policy.py) | Loads one version of the policy and answers for many robots at once |
| [`networks.py`](networks.py) | The 16-bit network, the ONNX export and the TensorRT engine |
| [`server.py`](server.py) | The web server of one GPU: `/act`, `/ready` and `/metrics` for Prometheus |
| [`player.py`](player.py) | Simulated robots that play PushT and write down each request |
| [`gpu_cluster.py`](gpu_cluster.py) | Adds the GPUs to the cluster of [`pipeline_k8s`](../pipeline_k8s/README.md) |
| [`manifests/policy.yaml`](manifests/policy.yaml) | The Service and the Deployment. Read this file first. |
| [`experiments.py`](experiments.py) | The experiments on the cluster |
| [`publish.py`](publish.py), [`mlflow_log.py`](mlflow_log.py) | A checkpoint becomes a tag on Hugging Face; the results become runs in MLflow |
| [`bench.py`](bench.py), [`engines.sh`](engines.sh), [`profile.sh`](profile.sh) | One server without Kubernetes: time and Nsight recording |

### How a server uses its GPU well

Requests that arrive during a pass wait in a queue. The next pass takes all of them together, up to 64.
For 64 robots, an answer takes only a little longer than for one robot. So the wait costs less than 64 single answers.

### From a training to a running version

1. Train. Each run writes its curves and its settings:

```bash
TRAIN_STEPS=200000 sbatch slurms/diffusion_pusht_lerobot07.sh
```

2. Publish the checkpoint as the next tag on Hugging Face. `publish.py` refuses a tag that exists.

```bash
python integrations/gpu_serving_k8s/publish.py CHECKPOINT/pretrained_model YOU/diffusion-pusht v3
```

3. Link the tag with the run in [MLflow](../mlflow_tracking/README.md). From then on, a version leads back to its settings, its curves and its code.

```bash
python -m integrations.mlflow_tracking.track register --run EVENT_FOLDER --repo YOU/diffusion-pusht --revision v3 --alias serving
```

4. Change one word in the Deployment. Kubernetes does the rest:

```bash
kubectl set env deployment/policy MODEL_VERSION=v3
```

### How an update loses no request

1. Kubernetes tells one server to stop. The server first leaves the Service and answers what it already has.
2. A new server starts on the free GPU, loads the new version and runs one pass as a warm-up.
3. Only then `/ready` answers with 200, and the Service sends requests to it.
4. The next server follows. All other servers answer meanwhile.

## Prerequisites

| Need | Why |
| --- | --- |
| Linux with user namespaces and [Podman](https://podman.io) | The cluster and the image, without root |
| One or more NVIDIA GPUs, driver 560 or newer | Kubernetes gives one GPU to each server |
| A GPU of the generation Turing or newer for TensorRT and Nsight | Both tools have dropped older GPUs. The rest also runs on a V100. |
| 60 GB of free memory in `/dev/shm`, 30 GB on the disk | The image holds PyTorch, LeRobot and TensorRT |
| [pixi](https://pixi.sh) 0.68 or newer, and this repository | All other programs come with it |

## Quickstart

Run all commands from the root of the repository.

1. Get the programs of Kubernetes and NVIDIA, both versions of the policy, and build the image:

```bash
bash integrations/gpu_serving_k8s/install.sh
```

2. Start the cluster, put a server on each GPU and let robots play for 20 s:

```bash
bash integrations/gpu_serving_k8s/serve.sh smoke
```

The last lines show the servers and the numbers. `"failed": 0` means that every request got its answer.

3. Repeat one experiment of the circle:

```bash
bash integrations/gpu_serving_k8s/engines.sh
bash integrations/gpu_serving_k8s/profile.sh pytorch
bash integrations/gpu_serving_k8s/serve.sh passes
bash integrations/gpu_serving_k8s/serve.sh gather
bash integrations/gpu_serving_k8s/serve.sh scale
bash integrations/gpu_serving_k8s/serve.sh update
bash integrations/gpu_serving_k8s/serve.sh fault
```

4. Or run everything on one Slurm node:

```bash
sbatch slurms/gpu_serving_k8s.sh
```

## API/Interface

| Request | Answer |
| --- | --- |
| `POST /act` with 55,312 bytes: 2 pictures of 96 x 96 x 3 as `uint8`, then 2 positions as `float32` | `{"targets": 8 positions, "version": "v1", "server": "NAME"}` |
| `GET /ready` | 200 with the version, or 503 while the model loads |
| `GET /metrics` | Counters and times for Prometheus |

| Setting in `manifests/policy.yaml` | Values |
| --- | --- |
| `MODEL_VERSION` | `v1` or `v2`, the tags on Hugging Face |
| `PASSES` | 1 to 100 |
| `GATHER_MS` | how long a server waits for more robots before a pass |
| `ENGINE` | `pytorch`, `pytorch16` or `tensorrt` |

| Variable of the scripts | Meaning | Default |
| --- | --- | --- |
| `GPU_SERVING_HOME` | Folder of the programs, models and runs | `$IMV_DATA/gpu_serving_k8s` |
| `IMAGE_STORE` | Folder of Podman, on a local disk or in memory | `/dev/shm/gpu_serving_images_UID` |
| `RESULTS` | Folder of the result files | the folder of the run |

## Verification

| Check | Command |
| --- | --- |
| Server: own answer for each robot, shared passes, wrong input, not ready while loading | `bash integrations/gpu_serving_k8s/box.sh python -m unittest test_server` |
| Counting functions against rows made by hand | `bash integrations/gpu_serving_k8s/serve.sh test` |
| Tables of this page against `results/` | `python3 integrations/gpu_serving_k8s/report.py --check` |

### Limits

- All servers share one machine. The network between two machines is not part of the test.
- The robots are simulated. A request travels inside one machine, so a real network adds its own time.
- The cluster has no login and no encryption for the robots. Do not open it to the internet.

## Sources

- Policy and training: [`lerobot07`](../../imitation_learning/diffusion_pusht_rerun/lerobot07/README.md)
- [Diffusion Policy](https://arxiv.org/abs/2303.04137), [DDIM](https://arxiv.org/abs/2010.02502), [LeRobot](https://github.com/huggingface/lerobot)
- [Device plugin](https://github.com/NVIDIA/k8s-device-plugin) and [Container Toolkit](https://github.com/NVIDIA/nvidia-container-toolkit) of NVIDIA
