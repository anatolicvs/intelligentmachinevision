# Measured results

Made by `report.py` from the results files. Do not edit.


## Runs

| Run | Slurm job | Node | GPUs | CPU | CPU cores | Backend | Wall s |
|---|---|---|---|---|---|---|---|
| policy_gpu | 26171456 | node-cf22 | 4 x NVIDIA H200 NVL | AMD EPYC 9555 64-Core Processor | 128 | torch on cuda | 289 |
| policy_cpu | 26171457 | node-48fa | none | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | 40 | torch on cpu | 282 |
| vla_gpu | 26171445 | node-cf82 | 4 x NVIDIA H200 NVL | AMD EPYC 9555 64-Core Processor | 128 | openpi on cuda | 413 |

## policy_gpu: start and correctness

```json
{
 "startup": {
  "cold_start_to_ready_s": 1.8876,
  "server_load_s": 1.75
 },
 "parity": {
  "kind": "values",
  "requests": 64,
  "reference": "NumPy forward pass (policy_net.py)",
  "max_abs_diff": 2.86102e-06,
  "action_abs_mean": 2.32413,
  "bad_body_status": 400
 },
 "model": {
  "backend": "torch",
  "weights": "file",
  "config": null,
  "request_bytes": 3204,
  "model": "SO101PickCubeVision actor",
  "device": "cuda",
  "parameters": 245094,
  "content": "float32[801] -> float32[6]",
  "gpu": "NVIDIA H200 NVL",
  "replica": 0,
  "max_batch": 64,
  "max_wait_ms": 0.0
 },
 "not_run": []
}
```

## policy_gpu: load sweep, one replica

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

## policy_cpu: start and correctness

```json
{
 "startup": {
  "cold_start_to_ready_s": 1.8364,
  "server_load_s": 1.632
 },
 "parity": {
  "kind": "values",
  "requests": 64,
  "reference": "NumPy forward pass (policy_net.py)",
  "max_abs_diff": 5.48363e-06,
  "action_abs_mean": 2.32413,
  "bad_body_status": 400
 },
 "model": {
  "backend": "torch",
  "weights": "file",
  "config": null,
  "request_bytes": 3204,
  "model": "SO101PickCubeVision actor",
  "device": "cpu",
  "parameters": 245094,
  "content": "float32[801] -> float32[6]",
  "replica": 0,
  "max_batch": 64,
  "max_wait_ms": 0.0
 },
 "not_run": []
}
```

## policy_cpu: load sweep, one replica

| Mode | Clients | Requests/s | p50 ms | p95 ms | p99 ms | Mean ms | Failed | Mean batch | Forward pass ms | GPU % | Server CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no batching | 1 | 1,384 | 0.723 | 0.761 | 0.806 | 0.721 | 0 | 1.0 | 0.514 | - | 88 |
| no batching | 2 | 1,743 | 1.142 | 1.210 | 1.338 | 1.145 | 0 | 1.0 | 0.557 | - | 115 |
| no batching | 4 | 1,743 | 2.284 | 2.368 | 2.590 | 2.293 | 0 | 1.0 | 0.557 | - | 115 |
| no batching | 8 | 1,747 | 4.569 | 4.708 | 4.874 | 4.579 | 0 | 1.0 | 0.556 | - | 115 |
| no batching | 16 | 1,724 | 9.269 | 9.487 | 9.592 | 9.281 | 0 | 1.0 | 0.563 | - | 114 |
| no batching | 32 | 1,733 | 18.455 | 18.748 | 18.846 | 18.470 | 0 | 1.0 | 0.561 | - | 114 |
| no batching | 64 | 1,687 | 37.444 | 39.606 | 39.959 | 37.936 | 0 | 1.0 | 0.575 | - | 114 |
| no batching | 128 | 1,708 | 73.990 | 78.504 | 78.990 | 74.985 | 0 | 1.0 | 0.569 | - | 115 |
| dynamic batching | 1 | 1,403 | 0.716 | 0.766 | 0.814 | 0.711 | 0 | 1.0 | 0.501 | - | 88 |
| dynamic batching | 2 | 1,732 | 1.149 | 1.214 | 1.318 | 1.153 | 0 | 1.0 | 0.560 | - | 115 |
| dynamic batching | 4 | 2,774 | 1.435 | 1.520 | 1.637 | 1.440 | 0 | 2.5 | 0.739 | - | 117 |
| dynamic batching | 8 | 4,223 | 1.890 | 2.009 | 2.097 | 1.892 | 0 | 4.2 | 0.925 | - | 120 |
| dynamic batching | 16 | 7,446 | 2.146 | 2.276 | 2.388 | 2.147 | 0 | 14.1 | 1.104 | - | 121 |
| dynamic batching | 32 | 10,521 | 3.030 | 3.221 | 3.348 | 3.040 | 0 | 21.1 | 1.510 | - | 130 |
| dynamic batching | 64 | 14,954 | 4.270 | 4.490 | 4.592 | 4.278 | 0 | 37.3 | 2.137 | - | 134 |
| dynamic batching | 128 | 19,214 | 6.652 | 6.915 | 7.033 | 6.658 | 0 | 64.0 | 3.308 | - | 135 |

## vla_gpu: start and correctness

```json
{
 "startup": {
  "cold_start_to_ready_s": 58.9877,
  "server_load_s": 58.678
 },
 "parity": {
  "kind": "shape",
  "requests": 3,
  "all_finite": true,
  "values_per_answer": [
   70,
   70,
   70
  ],
  "action_shape": [
   10,
   7
  ],
  "latency_ms": [
   46.9084,
   44.2847,
   44.2722
  ]
 },
 "model": {
  "backend": "openpi",
  "weights": null,
  "config": "pi05_libero",
  "request_bytes": 302192,
  "model": "pi05_libero",
  "device": "cuda",
  "content": "npz(image uint8[224,224,3], wrist_image uint8[224,224,3], state float32[8], prompt) -> float32[H,7]",
  "action_shape": [
   10,
   7
  ],
  "replica": 0,
  "max_batch": 1,
  "max_wait_ms": 0.0
 },
 "not_run": []
}
```

## vla_gpu: load sweep, one replica

| Mode | Clients | Requests/s | p50 ms | p95 ms | p99 ms | Mean ms | Failed | Mean batch | Forward pass ms | GPU % | Server CPU % |
|---|---|---|---|---|---|---|---|---|---|---|---|
| no batching | 1 | 23 | 44.129 | 44.271 | 44.329 | 44.141 | 0 | 1.0 | 43.708 | 89.9 | - |
| no batching | 2 | 23 | 88.195 | 88.450 | 88.567 | 88.199 | 0 | 1.0 | 44.085 | 90.0 | - |
| no batching | 4 | 23 | 176.282 | 176.623 | 177.268 | 176.270 | 0 | 1.0 | 44.052 | 90.0 | - |

## Faults

| Run | Fault | Detected ms | Wait ms | Start to ready ms | Signal to ready ms | Failed requests | Failed attempts | Longest gap ms | Clients back |
|---|---|---|---|---|---|---|---|---|---|
| policy_gpu | SIGKILL (one replica) | 149 | 20 | 1,686 | 1,856 | 8 | 434 | 1,877 | 8 of 8 |
| policy_gpu | SIGSTOP (one replica) | 791 | 511 | 2,943 | 4,245 | 32 | 886 | 4,209 | 8 of 8 |
| policy_gpu | SIGKILL (failover) | 155 | 20 | 1,899 | 2,074 | 0 | 8 | 271 | 8 of 8 |
| policy_cpu | SIGKILL (one replica) | 43 | 20 | 1,846 | 1,909 | 8 | 476 | 1,849 | 8 of 8 |
| policy_cpu | SIGSTOP (one replica) | 821 | 507 | 1,854 | 3,183 | 24 | 711 | 3,124 | 8 of 8 |
| policy_cpu | SIGKILL (failover) | 20 | 20 | 1,869 | 1,909 | 0 | 8 | 37 | 8 of 8 |
| vla_gpu | SIGKILL (failover) | 307 | 20 | 12,076 | 12,403 | 0 | 17 | 682 | 4 of 4 |

## Paced stages, totals

| Run | Stage | Clients | Hz | Seconds | Requests | Failed | Skipped ticks | Failed attempts | p50 ms | p99 ms | Answered by replica |
|---|---|---|---|---|---|---|---|---|---|---|---|
| policy_gpu | fault | 8 | 50 | 40 | 13651 | 40 | 2349 | 1320 | 0.208 | 0.229 | [13611] |
| policy_gpu | failover | 8 | 50 | 24 | 9556 | 0 | 44 | 8 | 0.211 | 0.330 | [4344, 5212] |
| policy_cpu | fault | 8 | 50 | 40 | 14090 | 32 | 1910 | 1187 | 0.982 | 1.524 | [14058] |
| policy_cpu | failover | 8 | 50 | 24 | 9600 | 0 | 0 | 8 | 0.884 | 1.187 | [4394, 5206] |
| vla_gpu | failover | 4 | 2 | 53 | 422 | 0 | 0 | 17 | 43.978 | 69.586 | [161, 261] |

## Replica scale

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

## Two GPU runs of the same script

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
