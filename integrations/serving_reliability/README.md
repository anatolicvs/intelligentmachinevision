# Serving reliability: a policy server with measured latency, monitoring and recovery

## Overview

A robot asks a policy for its next action many times each second.
This folder puts a trained policy behind a server and measures how the server behaves.
It measures the speed, the load limit, and the time that the service needs to come back after a failure.
Each number below comes from a results file that a named Slurm job wrote.

The page [`portfolio.html`](portfolio.html) shows the same evidence for a reader with two minutes.
It is one file with no external requests.

| Claim | Evidence | File | Slurm job |
|---|---|---|---|
| The server gives the answers of the trained policy. | 64 served answers differ from the NumPy reference by at most 2.9e-06. The exported actor differs from the rsl_rl actor by 0.0 (PyTorch) and 7.6e-06 (NumPy). | `results/policy_gpu.json`, field `parity` | 26171456 |
| One replica answers one client in 0.20 ms. | p50 0.200 ms, p95 0.209 ms, p99 0.214 ms, 24,774 requests, 0 failed. | `results/policy_gpu.json`, field `sweep` | 26171456 |
| Dynamic batching raises the limit of one replica 8.3 times. | 5,269 requests/s without batching, 43,888 requests/s with batching at 128 clients, p99 3.29 ms. | `results/policy_gpu.json`, field `sweep` | 26171456 |
| Throughput grows with one replica for each GPU. | 1, 2, 4 replicas on H200 GPUs: 32,455, 64,585, 148,228 requests/s. That is 4.57 times for 4 replicas; the first run gave 3.73 times. | `results/policy_gpu.json`, field `scale` | 26171456 |
| The supervisor repairs a crash without a person. | SIGKILL: detected after 149 ms, ready again after 1856 ms, 8 requests failed, 8 of 8 clients back. | `results/policy_gpu.json`, field `fault` | 26171456 |
| The supervisor finds a hang that leaves the process alive. | SIGSTOP: detected after 791 ms, ready again after 4245 ms, 32 requests failed, 8 of 8 clients back. | `results/policy_gpu.json`, field `fault` | 26171456 |
| A second replica hides the crash from the clients. | 2 replicas, SIGKILL to one: 0 of 9,556 requests failed, 8 attempts failed, slowest answer 251 ms. | `results/policy_gpu.json`, field `failover` | 26171456 |
| The monitor records the GPUs and the process during each run. | 1,133 samples for each of 4 GPUs: utilization, memory, power, temperature. Process state and `/metrics` scrape each 0.5 s. | `results/policy_gpu.json`, field `monitor` | 26171456 |
| The same pipeline runs without a GPU. | CPU node: p50 0.72 ms for one client, 19,214 requests/s at 128 clients, crash to ready 1909 ms. | `results/policy_cpu.json` | 26171457 |
| The pipeline serves a large model too. | `pi05_libero` on one H200: p50 44.1 ms for one action chunk, cold start 59 s. 1, 2, 4 replicas: 22.7, 45.6, 91.3 requests/s. | `results/vla_gpu.json` | 26171445 |

Each run used one node of a research cluster.
The section [Scope of the numbers](#scope-of-the-numbers) tells how to read them.

### Terms

| Term | Meaning in this folder |
|---|---|
| Replica | One server process with one copy of the model. On a GPU node each replica has its own GPU. |
| Client | One simulated robot. It sends an observation and waits for the action. |
| Request | One observation that needs one answer. A request can use several attempts. |
| Attempt | One HTTP exchange. An attempt fails on a refused connection, a timeout or the status 503. |
| Deadline | The time after which a client gives up on a request. The request then counts as failed. |
| Alive | The process listens: `/healthz` answers 200. |
| Ready | The server holds the warm model: `/readyz` answers 200. |
| Crash | The process ends. Here: the signal SIGKILL. |
| Hang | The process lives and does not answer. Here: the signal SIGSTOP. |
| Closed loop | A client sends its next request when the last answer is there. |
| Paced | A client sends at a fixed rate, as a robot control loop does. |

## Core Architecture

<p align="center">
  <img src="assets/flow_int-serving-architecture.png" alt="One Slurm job on one node. experiment.py runs the stages and injects faults: it starts the clients and sends SIGKILL or SIGSTOP to the servers. The client processes of loadgen.py run a closed loop or a paced loop with retry and failover and send POST /act. monitor.py samples nvidia-smi, /proc and /metrics of the servers. The fleet has one replica for each GPU: supervisor.py probes /readyz, starts and kills server.py, which has an event loop, a model worker and dynamic batching. experiment.py, the clients and monitor.py write results/*.json, and report.py makes the figures, summary.md and portfolio.html." width="600">
</p>

*Read from the left: the experiment, the clients and the monitor each act on the server and write the results; the supervisor and the server form one replica for each GPU.*

The supervisor is a state machine. Tests drive it with numbers, without a process or a socket.

<p align="center">
  <img src="assets/flow_int-serving-supervisor-states.png" alt="spawn starts a replica in STARTING. When /readyz answers 200, it goes to READY. A process that ends, or a start timeout (kill), goes from STARTING to BACKOFF. From READY, a process that ends (crash) or 3 failed probes in a row (hang, kill) go to BACKOFF. When the wait is over, BACKOFF spawns again and goes to STARTING. More than 5 restarts in 60 s go from BACKOFF to FAILED, the end." width="920">
</p>

*Read from left to right. The arrow above the row is a failed start, the arrow under it is the next spawn after the wait, and more than 5 restarts in 60 s end in FAILED.*

| File | Content |
|---|---|
| [`server.py`](server.py) | HTTP server on the loopback interface. One event loop thread, one worker thread that owns the model. |
| [`backends.py`](backends.py) | The models: the SO-101 actor in NumPy, the same actor in PyTorch, and an openpi policy. |
| [`policy_net.py`](policy_net.py) | The SO-101 vision actor as a NumPy forward pass. The reference for the tests and the parity check. |
| [`export_weights.py`](export_weights.py) | Writes the actor of an rsl_rl checkpoint to one `.npz` file and compares it with rsl_rl. |
| [`loadgen.py`](loadgen.py) | The clients. Records each request: start time, latency, attempts, replica, batch size. |
| [`supervisor.py`](supervisor.py) | `SupervisorCore` (state machine) and `Replica` (the thread that runs one server process). |
| [`monitor.py`](monitor.py) | Time series of the GPUs, of each server process and of each `/metrics` scrape. |
| [`experiment.py`](experiment.py) | The stages: startup, parity, sweep, fault, scale, failover. Writes the results file. |
| [`stats.py`](stats.py) | Percentiles, summaries and time bins. Pure Python. |
| [`schema.py`](schema.py) | Checks a results file. The report stops on a file that breaks the schema. |
| [`report.py`](report.py) | Figures, `results/summary.md` and `portfolio.html` from the results files. |

### Design decisions

| Decision | Reason |
|---|---|
| Two endpoints, `/healthz` and `/readyz`. | A large model loads for a minute. The process is alive in that time, but it must get no traffic. |
| The server takes only what waits in the queue as a batch (`--max-wait-ms 0`). | A fixed wait adds latency for a single client. A batch from the queue costs one client nothing. |
| The supervisor probes `/readyz`, and does not only watch the process. | A hung process still exists. Only a probe that fails can find it. |
| The first restart has no wait; the next ones wait 0.5 s, 1 s, 2 s, up to 8 s. | A single crash must heal fast. A crash loop must not burn the node. |
| The clients hold the list of replicas and fail over. | It needs no extra process. The cost: each client must know each replica. |
| The server and the load generator use only the standard library and NumPy. | The same code runs in three Python environments: the test one, the PyTorch one and the openpi one. |
| The faults are signals to the job's own server process. | The test stays inside the job. It touches no other job and no other user. |
| The server listens on `127.0.0.1` only. | It has no password. On a shared cluster each host could send requests to an open port. |

## Prerequisites

| Need | Detail |
|---|---|
| The repository environment | `pixi` with the `pora` environment: tests, the NumPy backend, the report. |
| PyTorch with CUDA | The MuJoCo Playground environment in `third_party/mujoco_playground/.venv`. Install: [`slurms/playground_rl.sh`](../../slurms/playground_rl.sh). |
| A trained checkpoint | `SO101PickCubeVision`, the output of `slurms/playground_rl.sh`. The export writes `$IMV_DATA/serving_reliability/so101_vision_actor.npz`. |
| For the large model | The openpi environment and the checkpoint `pi05_libero` in `$IMV_DATA/openpi`. Install: [`slurms/vla_libero_eval.sh`](../../slurms/vla_libero_eval.sh). |
| A GPU for the GPU runs | Compute capability 8.0 or higher. The scale stage uses each GPU of the node. |

Without a checkpoint the server uses random weights (`--seed`). All tests run that way.

## Quickstart

1. Run the tests on a CPU.

   ```bash
   pixi run --frozen -e pora python -m pytest integrations/serving_reliability/tests -q
   ```

2. Start one server with random weights.

   ```bash
   pixi run --frozen -e pora python -m integrations.serving_reliability.server --backend numpy --port 8100
   ```

3. Ask the server in a second terminal.

   ```bash
   curl -s http://127.0.0.1:8100/readyz
   curl -s http://127.0.0.1:8100/metrics
   ```

4. Run all stages in the short form on a CPU. This takes about 2 minutes.

   ```bash
   pixi run --frozen -e pora python -m integrations.serving_reliability.experiment \
       --profile policy --backend numpy --quick --out /tmp/serving_quick.json
   ```

5. Submit the GPU run.

   ```bash
   tools/submit.sh slurms/serving_reliability.sh
   ```

6. Submit the CPU run.

   ```bash
   tools/submit.sh slurms/serving_reliability_cpu.sh
   ```

7. Submit the run with the large model.

   ```bash
   tools/submit.sh slurms/serving_reliability_vla.sh
   ```

8. Build the figures, the tables and the page.

   ```bash
   pixi run --frozen -e pora python -m integrations.serving_reliability.report
   ```

## Measured results

All tables of all runs: [`results/summary.md`](results/summary.md). The runs:

| Run | Slurm job | Node | GPUs | CPU | CPU cores | Backend | Wall s |
|---|---|---|---|---|---|---|---|
| policy_gpu | 26171456 | node-cf22 | 4 x NVIDIA H200 NVL | AMD EPYC 9555 64-Core Processor | 128 | torch on cuda | 289 |
| policy_cpu | 26171457 | node-48fa | none | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | 40 | torch on cpu | 282 |
| vla_gpu | 26171445 | node-cf82 | 4 x NVIDIA H200 NVL | AMD EPYC 9555 64-Core Processor | 128 | openpi on cuda | 413 |

### Latency and throughput of one replica

The stage uses closed-loop load. Each level runs 6 s; the first 1 s do not count.

| Mode | Clients | Requests/s | p50 ms | p95 ms | p99 ms | Mean ms | Failed | Mean batch | Forward pass ms | GPU % | Server CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no batching | 1 | 4,934 | 0.201 | 0.209 | 0.213 | 0.202 | 0 | 1.0 | 0.139 | 30.9 | 93 |
| no batching | 2 | 5,254 | 0.381 | 0.396 | 0.404 | 0.380 | 0 | 1.0 | 0.182 | 32.2 | 117 |
| no batching | 4 | 5,269 | 0.759 | 0.779 | 0.805 | 0.759 | 0 | 1.0 | 0.182 | 32.6 | 117 |
| no batching | 8 | 5,223 | 1.530 | 1.561 | 1.637 | 1.532 | 0 | 1.0 | 0.183 | 32.0 | 117 |
| no batching | 16 | 5,249 | 3.046 | 3.097 | 3.176 | 3.048 | 0 | 1.0 | 0.182 | 32.4 | 117 |
| no batching | 32 | 5,269 | 6.070 | 6.166 | 6.221 | 6.073 | 0 | 1.0 | 0.182 | 32.6 | 117 |
| no batching | 64 | 5,173 | 12.360 | 12.532 | 12.675 | 12.374 | 0 | 1.0 | 0.185 | 32.0 | 116 |
| no batching | 128 | 5,150 | 24.855 | 25.015 | 25.080 | 24.855 | 0 | 1.0 | 0.186 | 32.0 | 116 |
| dynamic batching | 1 | 4,955 | 0.200 | 0.209 | 0.214 | 0.202 | 0 | 1.0 | 0.139 | 31.0 | 93 |
| dynamic batching | 2 | 5,328 | 0.376 | 0.397 | 0.405 | 0.375 | 0 | 1.0 | 0.180 | 32.9 | 118 |
| dynamic batching | 4 | 9,346 | 0.427 | 0.455 | 0.476 | 0.428 | 0 | 2.5 | 0.198 | 30.9 | 121 |
| dynamic batching | 8 | 15,616 | 0.511 | 0.534 | 0.554 | 0.512 | 0 | 5.0 | 0.233 | 26.8 | 124 |
| dynamic batching | 16 | 23,874 | 0.669 | 0.696 | 0.723 | 0.670 | 0 | 8.5 | 0.318 | 21.7 | 128 |
| dynamic batching | 32 | 33,083 | 0.964 | 1.005 | 1.070 | 0.967 | 0 | 16.0 | 0.470 | 17.4 | 133 |
| dynamic batching | 64 | 39,466 | 1.578 | 1.891 | 1.996 | 1.621 | 0 | 32.1 | 0.493 | 15.1 | 113 |
| dynamic batching | 128 | 43,888 | 2.898 | 3.107 | 3.294 | 2.916 | 0 | 49.6 | 0.607 | 11.9 | 122 |

![Throughput and latency against the number of clients](figures/01_throughput_latency.png)

![Latency distribution for each client count](figures/02_latency_distribution.png)

What the numbers show:

- Without batching the replica stops near 5,269 requests/s. More clients only wait longer.
- With batching the forward pass serves up to 64 requests at one time.
- The GPU is not the limit for this small model. Its utilization falls from 31 % to 12 % as the batches grow.
- The probable limit is the Python code of the server: one event loop thread and one worker thread. The server process uses 122 % of one CPU core at 128 clients.
- On the CPU node the forward pass takes 0.50 ms against 0.14 ms on the GPU, for one request.

### The failure test

8 clients send at 50 Hz for 40 s. The deadline of a request is 1000 ms.
The job sends SIGKILL at 10 s and SIGSTOP at 25 s to the server process.

| Run | Fault | Detected ms | Wait ms | Start to ready ms | Signal to ready ms | Failed requests | Failed attempts | Longest gap ms | Clients back |
|---|---|---|---|---|---|---|---|---|---|
| policy_gpu | SIGKILL (one replica) | 149 | 20 | 1,686 | 1,856 | 8 | 434 | 1,877 | 8 of 8 |
| policy_gpu | SIGSTOP (one replica) | 791 | 511 | 2,943 | 4,245 | 32 | 886 | 4,209 | 8 of 8 |
| policy_gpu | SIGKILL (failover) | 155 | 20 | 1,899 | 2,074 | 0 | 8 | 271 | 8 of 8 |
| policy_cpu | SIGKILL (one replica) | 43 | 20 | 1,846 | 1,909 | 8 | 476 | 1,849 | 8 of 8 |
| policy_cpu | SIGSTOP (one replica) | 821 | 507 | 1,854 | 3,183 | 24 | 711 | 3,124 | 8 of 8 |
| policy_cpu | SIGKILL (failover) | 20 | 20 | 1,869 | 1,909 | 0 | 8 | 37 | 8 of 8 |
| vla_gpu | SIGKILL (failover) | 307 | 20 | 12,076 | 12,403 | 0 | 17 | 682 | 4 of 4 |

| Column | Meaning |
|---|---|
| Detected ms | From the signal to the moment the supervisor knows. |
| Wait ms | The back-off before the new process starts. The hang is the second restart in the window, so it waits 0.5 s. |
| Start to ready ms | From the new process to `/readyz` = 200: Python start, model load, warm-up. |
| Failed requests | Requests with no answer before the deadline. |
| Failed attempts | HTTP exchanges that failed. The clients made them again by themselves. |
| Longest gap ms | The longest time in which one client got no answer. |

![Crash and hang of the only replica](figures/03_recovery_timeline.png)

![Crash of one of two replicas with failover](figures/06_failover.png)

What the numbers show:

- All clients came back after each fault. Nobody started a client or a server by hand.
- The crash of the only replica leaves each robot without an action for about 1.9 s. The hang costs about 4.2 s.
- Most of that time is the start of the new process (1.7 s), not the detection.
- The hang takes longer to find: three probes with a timeout of 250 ms must fail first.
- With a second replica the crash costs 0 failed requests. The clients of the dead replica get their answer from the other one.
- On the GPU node the supervisor sees the crash after 149 ms and 155 ms. On the CPU node it sees it after 43 ms and 20 ms.
  A probable cause: the operating system must first release the GPU state of the dead process.

Totals of the paced stages:

| Run | Stage | Clients | Hz | Seconds | Requests | Failed | Skipped ticks | Failed attempts | p50 ms | p99 ms |
|---|---|---|---|---|---|---|---|---|---|---|
| policy_gpu | fault | 8 | 50 | 40 | 13,651 | 40 | 2,349 | 1,320 | 0.208 | 0.229 |
| policy_gpu | failover | 8 | 50 | 24 | 9,556 | 0 | 44 | 8 | 0.211 | 0.330 |
| policy_cpu | fault | 8 | 50 | 40 | 14,090 | 32 | 1,910 | 1,187 | 0.982 | 1.524 |
| policy_cpu | failover | 8 | 50 | 24 | 9,600 | 0 | 0 | 8 | 0.884 | 1.187 |
| vla_gpu | failover | 4 | 2 | 53 | 422 | 0 | 0 | 17 | 43.978 | 69.586 |

A skipped tick is a control tick that a client did not send, because it still waited for an answer.

### GPU monitoring

![GPU time series of the policy job](figures/04_gpu_timeseries.png)

The monitor samples each GPU each 250 ms.
In this job GPU 0 was between 33 and 36 deg C, and drew between 74 and 102 W.
One replica holds 731 MiB of GPU memory.
After each fault the memory of that GPU falls to 0 MiB. It comes back with the new process.

### Scale: one replica for each GPU

| Run | Replicas | Clients | Requests/s | Speedup | p50 ms | p99 ms | Failed | GPU % (mean of used GPUs) | Power W (mean of used GPUs) |
|---|---|---|---|---|---|---|---|---|---|
| policy_gpu | 1 | 32 | 32,455 | 1.00 | 0.98 | 1.08 | 0 | 16.6 | 101 |
| policy_gpu | 2 | 64 | 64,585 | 1.99 | 0.99 | 1.11 | 0 | 16.8 | 99 |
| policy_gpu | 4 | 128 | 148,228 | 4.57 | 0.98 | 1.13 | 0 | 20.7 | 99 |
| policy_cpu | 1 | 32 | 9,838 | 1.00 | 3.23 | 3.65 | 0 | - | - |
| policy_cpu | 2 | 64 | 20,566 | 2.09 | 3.09 | 3.73 | 0 | - | - |
| policy_cpu | 4 | 128 | 40,229 | 4.09 | 3.12 | 3.90 | 0 | - | - |
| vla_gpu | 1 | 2 | 22.7 | 1.00 | 87.95 | 88.33 | 0 | 89.9 | 290 |
| vla_gpu | 2 | 4 | 45.6 | 2.01 | 87.86 | 88.99 | 0 | 89.9 | 293 |
| vla_gpu | 4 | 8 | 91.3 | 4.02 | 87.69 | 88.32 | 0 | 90.1 | 292 |

![Throughput against the number of replicas](figures/05_replica_scaling.png)

Each replica is one more server process on one more GPU, with its own client processes.
The replicas share nothing, so the throughput grows about in step with the number of replicas.
For `pi05_libero` the GPU is the limit, and the speedup for 4 replicas is 4.02.
For the small policy the speedup differs between the two GPU runs (3.73 and 4.57).
In the second run one replica answered 372,544 requests; each of the other three answered about 222,783.
The GPU of that replica ran at 31 % against 17 %. This one replica explains the value above 4.
A probable cause is the way closed-loop clients group into batches.
Read the speedup as "near linear".

### Two GPU runs of the same script

The script ran two times on the same node. The file of the first run is `results/policy_gpu_run1.json`.

| Number | Slurm 26171429 | Slurm 26171456 |
|---|---|---|
| p50 ms, 1 client | 0.200 | 0.200 |
| Peak requests/s, 1 replica | 43,544 | 43,888 |
| Requests/s, 1 replica (scale stage) | 34,577 | 32,455 |
| Requests/s, 4 replicas | 128,813 | 148,228 |
| Speedup | 3.73 | 4.57 |
| Crash detected ms | 193 | 149 |
| Crash to ready ms | 2,016 | 1,856 |
| Hang detected ms | 851 | 791 |
| Hang to ready ms | 3,263 | 4,245 |
| Failed requests, fault stage | 32 | 40 |
| Failed requests, failover stage | 0 | 0 |

The latency and the one-replica numbers repeat within a few percent.
The start of a new process takes between 1.7 s and 2.9 s.
Thus the recovery times differ by up to 1 s.
The first run stored its numbers with 4 decimals, so its `parity` field shows 0.0.

### The large model

The same server, supervisor, monitor and load generator serve the openpi checkpoint `pi05_libero` (JAX).
One request holds 302,192 bytes: two images of 224 x 224 pixels, the state and the prompt.
The answer is one action chunk of shape [10, 7].
The first start takes 59.0 s from the process start to ready.
Later starts in the same job take between 12.1 s and 24.2 s.
A probable cause is the file cache of the node.
The first start reads the checkpoint of 12 GB from the shared file system.
Here the GPU is the limit, so the requests of more clients wait in the queue.

| Mode | Clients | Requests/s | p50 ms | p95 ms | p99 ms | Mean ms | Failed | Mean batch | Forward pass ms | GPU % | Server CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no batching | 1 | 23 | 44.129 | 44.271 | 44.329 | 44.141 | 0 | 1.0 | 43.708 | 89.9 | - |
| no batching | 2 | 23 | 88.195 | 88.450 | 88.567 | 88.199 | 0 | 1.0 | 44.085 | 90.0 | - |
| no batching | 4 | 23 | 176.282 | 176.623 | 177.268 | 176.270 | 0 | 1.0 | 44.052 | 90.0 | - |

![Latency of pi05_libero on one GPU](figures/07_vla_latency.png)

Failover with 2 replicas: 4 clients send at 2 Hz for 53 s. The job sends SIGKILL to replica 0 at 10 s.

- 0 of 422 requests failed. 17 attempts failed.
- 15 of these attempts got the status 503 from replica 0 while it loaded the model. Each client asks its home replica again each second.
- The slowest answer in the window took 226 ms.
- The killed replica was ready again after 12.4 s. In that time one replica carried all clients.
- 4 of 4 clients got answers at the end.

![pi05_libero: crash of one of two replicas](figures/09_vla_failover.png)

![GPU time series of the pi05_libero job](figures/08_vla_gpu_timeseries.png)

One `pi05_libero` replica holds up to 8,839 MiB of GPU memory. GPU 0 reached 92 % utilization, 301 W and 54 deg C.

## API/Interface

### Endpoints of the server

| Method and path | Answer | Use |
|---|---|---|
| `GET /healthz` | 200 `alive` as soon as the process listens. | Is the process there? |
| `GET /readyz` | 200 `ready` when the model is warm. 503 `loading` before, 503 `draining` after SIGTERM. | Can this replica take traffic? The supervisor and a load balancer ask this. |
| `GET /metrics` | Counters in the Prometheus text format: `sr_requests_total`, `sr_errors_total`, `sr_rejected_total`, `sr_batches_total`, `sr_infer_seconds_total`, `sr_queue_seconds_total`, `sr_in_flight`, `sr_ready`, `sr_load_seconds`. | Monitoring. |
| `GET /info` | JSON: backend, model, device, batch settings. | Which model is this? |
| `POST /act` | 200 with the action as bytes. 400 for a bad body, 503 when not ready, 413 above 8 MiB. Headers: `X-Batch`, `X-Queue-Us`, `X-Infer-Us`, `X-Replica`. | One observation in, one action out. |

| Backend | Request body | Answer body |
|---|---|---|
| `numpy`, `torch` | 801 float32 values, little endian: 33 state values, then the image 3 x 16 x 16. | 6 float32 values. |
| `openpi` | An uncompressed `.npz` file with `image`, `wrist_image` (224 x 224 x 3, uint8), `state` (8 float32) and `prompt`. | The action chunk as float32 values; the shape is in `/info`. |

### Command lines

| Command | Main options |
|---|---|
| `python -m integrations.serving_reliability.server` | `--backend numpy\|torch\|openpi`, `--port`, `--max-batch`, `--max-wait-ms`, `--weights`, `--device`, `--config`, `--checkpoint` |
| `python -m integrations.serving_reliability.experiment` | `--profile policy\|vla`, `--backend`, `--device`, `--weights`, `--stages`, `--replicas`, `--quick`, `--out`, `--log-dir` |
| `python -m integrations.serving_reliability.export_weights` | `--checkpoint`, `--out`, `--tolerance` |
| `python -m integrations.serving_reliability.report` | none |

### Slurm scripts

| Script | Model and device | Variables |
|---|---|---|
| [`slurms/serving_reliability.sh`](../../slurms/serving_reliability.sh) | SO-101 actor, PyTorch, each GPU of one node | `CHECKPOINT`, `WEIGHTS`, `OUT`, `STAGES`, `REPLICAS`, `QUICK` |
| [`slurms/serving_reliability_cpu.sh`](../../slurms/serving_reliability_cpu.sh) | SO-101 actor, PyTorch or NumPy, CPU | `WEIGHTS`, `OUT`, `STAGES`, `REPLICAS`, `QUICK`, `BACKEND` |
| [`slurms/serving_reliability_vla.sh`](../../slurms/serving_reliability_vla.sh) | `pi05_libero`, JAX, each GPU of one node | `OPENPI_ROOT`, `CONFIG`, `CHECKPOINT`, `OUT`, `STAGES`, `REPLICAS` |

### Results file

One file for each run, schema `serving_reliability/1`. [`schema.py`](schema.py) checks it.
All times are seconds after the start of the monitor.

| Field | Content |
|---|---|
| `meta` | Node pseudonym, Slurm job, date, Python, NumPy, CPU model, CPU cores, GPUs, wall time. |
| `model`, `settings` | Backend, weights, request size; stage lengths, deadline, probe and supervisor settings. |
| `startup`, `parity` | Cold start to ready; served answers against the reference. |
| `sweep` | One row for each mode and client count: percentiles, throughput, batch size, GPU means, 101 latency quantiles. |
| `fault`, `failover` | Totals, one entry for each signal, and a timeline with 0.1 s bins. |
| `scale` | One row for each replica count. |
| `events` | Each supervisor event: `spawn`, `ready`, `inject_SIGKILL`, `exit_detected`, `hang_detected`, `stopped`. |
| `monitor` | The GPU, process and scrape time series, and the start time of each stage. |
| `not_run` | Stages that failed, with the reason. |

The files `*_fault_requests.json` and `*_failover_requests.json` hold each request of the paced stages.

## Verification

| Check | Command | Result |
|---|---|---|
| Unit and live tests, CPU | `pixi run --frozen -e pora python -m pytest integrations/serving_reliability/tests -q` | 65 passed |
| Percentiles | `tests/test_stats.py` compares `stats.percentile` with `numpy.percentile` on 6 sample sizes and 9 percentiles. | passed |
| Supervisor state machine | `tests/test_supervisor.py`: 11 tests with a simulated clock: crash, hang, start timeout, back-off, crash loop, window. | passed |
| Results schema | `tests/test_schema.py`: a good file passes, the check finds 18 kinds of damage, each real results file passes. | passed |
| The real loop | `tests/test_live.py`: a supervised server process on a CPU; alive before ready, SIGKILL, SIGSTOP, SIGTERM drain, client recovery. | passed |
| Exported actor against rsl_rl | Step 2 of `slurms/serving_reliability.sh`: 256 observations through rsl_rl `CNNModel`, the PyTorch module and NumPy. | Slurm 26171456: difference 0.0 (PyTorch) and 7.6e-06 (NumPy) |
| Served answers | Stage `parity`: 64 requests through HTTP against the NumPy forward pass; a short body must give 400. | Slurm 26171456: largest difference 2.9e-06, status 400 |
| GPU run | `tools/submit.sh slurms/serving_reliability.sh` | Slurm 26171456: all stages ran in 289 s, `not_run` is empty |
| CPU run | `tools/submit.sh slurms/serving_reliability_cpu.sh` | Slurm 26171457: all stages ran in 282 s, `not_run` is empty |
| Large model run | `tools/submit.sh slurms/serving_reliability_vla.sh` | Slurm 26171445: stages ran in 413 s, `not_run` holds nothing |
| Report | `pixi run --frozen -e pora python -m integrations.serving_reliability.report` | Checks each results file against the schema, then writes the figures, `results/summary.md` and `portfolio.html`. |

## Scope of the numbers

| Setting | How to read the numbers |
|---|---|
| One node | All traffic is on the loopback interface. The numbers hold no network time between client and server. |
| Client-side failover | The clients hold the list of replicas. A new model version needs a restart of each replica. |
| Synthetic requests | The `pi05_libero` requests hold random images, so that run measures time, not task success. |
| Closed-loop load | Closed-loop load hides queue time. Read each latency as "at this number of clients". |
| One run for each number | Each number is one run of some seconds on a shared research cluster. The GPU script ran two times. There are no confidence intervals. |
| Two fault types | The fault stages inject a process crash and a process hang. |
| No TLS, no authentication | Run the server on the loopback interface only. |
| One request for each forward pass of the large model | The openpi backend does not batch requests. |


## Origin

| Part | Source |
|---|---|
| Server, load generator, supervisor, monitor, experiment, report, tests | Written for this repository. |
| The actor layout | rsl_rl `CNNModel` (`models/cnn_model.py`, `get_latent`) and the padding rule of `modules/cnn.py`, `_compute_padding`. Runner settings: MuJoCo Playground `env_rl_config.py`. |
| The checkpoint | Trained here with [`slurms/playground_rl.sh`](../../slurms/playground_rl.sh), task `SO101PickCubeVision`. |
| The openpi calls | `create_trained_policy` and `infer`, as in openpi `scripts/serve_policy.py` and [`vla/tools/libero_policy_server.py`](../../vla/tools/libero_policy_server.py). |
| Task success of `pi05_libero` | [`vla/libero_eval/README.md`](../../vla/libero_eval/README.md). This folder measures time only. |
