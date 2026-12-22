# Measured results

Each number on this page comes from a result file of the repository. `collect.py` reads the files and writes this page.
The robots and the scenes are simulated where the text says so. The column n gives the number of runs, calls or GPUs behind a value.

| Finding | Group |
|---|---|
| [For classic camera rendering, the L40S is 21 times as fast as the H200](#raster-render) | One task on different GPUs |
| [For Gaussian splats the order turns: the H200 is 1.9 to 2.0 times as fast as the L40S](#splat-render) | One task on different GPUs |
| [The fastest of 4 GPU types runs 3.4 times as many ray-triangle tests as the slowest](#perception-ray-triangle) | One task on different GPUs |
| [The fastest of 4 GPU types runs 3.3 times as many volume-rendering samples as the slowest](#perception-volume-render) | One task on different GPUs |
| [A PPO update from camera images runs 1.6 to 2.6 times as fast on the H200 as on the L40S](#rl-learner) | Work in one second |
| [Finding one object takes 1.6 times as long on the H100 node as on the H200 node](#grounding-latency) | One task on different GPUs |
| [The same LoRA fine-tuning runs 1.6 times as fast on the H200 node](#lora-training) | One task on different GPUs |
| [Four copies of a robot foundation model answer 4.0 times as many requests as one](#vla-replicas) | One task on different GPUs |
| [GR00T N1 plans its next actions in 30 ms with four denoising steps](#groot-latency) | Time for one answer |
| [FP16 and TensorRT make the image encoder 7.6 times as fast as plain PyTorch](#tensorrt-encoder) | Time for one answer |
| [With 128 clients, batching answers 8.5 times as many requests on the same GPU](#policy-batching) | Work in one second |
| [With a second copy, the pause after a killed server is 6.9 times shorter, and no request fails](#server-failover) | Recovery after a failure |
| [Kubernetes with 64 pods finishes the robot benchmark 39 times as fast as with one](#kubernetes-scale) | Deployment |
| [After a killed program, a deleted pod or a lost node, Kubernetes starts the lost work again](#kubernetes-recovery) | Recovery after a failure |
| [The same GPU reaches 164 times the speed when each byte gets more work](#roofline) | Work in one second |

## One task on different GPUs

<a id="raster-render"></a>

### For classic camera rendering, the L40S is 21 times as fast as the H200

Is the most expensive GPU always the fastest one?

| Case | GPU | frames/s | n |
|---|---|---|---|
| Camera image with shadows | NVIDIA L40S | 4,269 | 4 |
| Camera image with shadows | Tesla V100-PCIE-32GB | 1,619 | 1 |
| Camera image with shadows | NVIDIA H200 NVL | 201 | 4 |

A higher value is better. A classic renderer draws triangles with the graphics units of the chip. Data-center chips of the H100 and H200 family keep only two processor clusters that can do this work. The L40S is a graphics chip, and all its clusters draw. In this scene, two large shadow maps take most of the time on the H200.

Simulated drone course in MuJoCo 3.9.0, one camera, 128 x 128 pixels, render time only. The value is the median over the GPUs of one node (n). The host processors differ.

Lesson: [integrations/mujofil](../../integrations/mujofil). Chapters: [perception/03_visibility_z_buffer.py](../../interactive_math/perception/03_visibility_z_buffer.py), [perception/01_pinhole_camera.py](../../interactive_math/perception/01_pinhole_camera.py), [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [render_cost_h200.json](../../integrations/mujofil/results/render_cost_h200.json), [render_cost_h200_gpu1.json](../../integrations/mujofil/results/render_cost_h200_gpu1.json), [render_cost_h200_gpu2.json](../../integrations/mujofil/results/render_cost_h200_gpu2.json), [render_cost_h200_gpu3.json](../../integrations/mujofil/results/render_cost_h200_gpu3.json), [render_cost_l40s.json](../../integrations/mujofil/results/render_cost_l40s.json), [render_cost_l40s_gpu1.json](../../integrations/mujofil/results/render_cost_l40s_gpu1.json), [render_cost_l40s_gpu2.json](../../integrations/mujofil/results/render_cost_l40s_gpu2.json), [render_cost_l40s_gpu3.json](../../integrations/mujofil/results/render_cost_l40s_gpu3.json), [render_cost_v100.json](../../integrations/mujofil/results/render_cost_v100.json).

<a id="splat-render"></a>

### For Gaussian splats the order turns: the H200 is 1.9 to 2.0 times as fast as the L40S

Which GPU renders a photo-real splat background faster?

| Case | GPU | frames/s | n |
|---|---|---|---|
| Room, 2.4 million Gaussians | NVIDIA H200 NVL | 507 |  |
| Garden, 7.9 million Gaussians | NVIDIA H200 NVL | 171 |  |
| Room, 2.4 million Gaussians | NVIDIA L40S | 263 |  |
| Garden, 7.9 million Gaussians | NVIDIA L40S | 84.3 |  |

A higher value is better. A splat renderer is a compute program. It uses all processors of the chip and reads millions of Gaussians from memory for each image. So it does not need the graphics units. A fast memory can help too; we did not measure its share. More Gaussians cost more time on both GPUs.

Simulated drone view with a splat background behind a ray-cast foreground, 256 x 256 pixels, 256 worlds. One run of 10 steps for each value, the same software versions.

Lesson: [integrations/drone_mujoco/splat](../../integrations/drone_mujoco/splat). Chapters: [perception/08_volume_rendering.py](../../interactive_math/perception/08_volume_rendering.py), [real2sim2real/30_gaussian_splatting.py](../../interactive_math/real2sim2real/30_gaussian_splatting.py), [real2sim2real/31_3dgrt_ray_tracing.py](../../interactive_math/real2sim2real/31_3dgrt_ray_tracing.py). Data: [composite_fps_h200.json](../../integrations/drone_mujoco/splat/results/composite_fps_h200.json), [composite_fps_l40s.json](../../integrations/drone_mujoco/splat/results/composite_fps_l40s.json), [composite_fps_room_h200.json](../../integrations/drone_mujoco/splat/results/composite_fps_room_h200.json), [composite_fps_room_l40s.json](../../integrations/drone_mujoco/splat/results/composite_fps_room_l40s.json).

<a id="perception-ray-triangle"></a>

### The fastest of 4 GPU types runs 3.4 times as many ray-triangle tests as the slowest

How many times in one second can a GPU ask whether a ray hits a triangle?

| Case | GPU | ray-triangle tests/s | n |
|---|---|---|---|
| Ray-triangle test | NVIDIA L40S | 1.95 billion | 4 |
| Ray-triangle test | Tesla V100-PCIE-32GB | 2.03 billion | 1 |
| Ray-triangle test | NVIDIA A100-PCIE-40GB | 3.34 billion | 4 |
| Ray-triangle test | NVIDIA H200 NVL | 6.58 billion | 1 |

A higher value is better. PyTorch runs this kernel as a chain of small operations, and each one reads and writes large arrays. So the memory speed sets much of the time. In a plain copy test, the fastest of these memories is 5.7 times as fast as the slowest. The kernel ranks the GPUs in the same order as the copy test.

Our benchmark bench_perception.py with PyTorch 2.4.1+cu124 on each GPU: the same code, the same seed, 60 repeats, float32. The value is the median over the GPUs of one node (n). The inputs are synthetic, and the results agree with a NumPy reference.

Lesson: [interactive_math/evidence](../../interactive_math/evidence). Chapters: [perception/04_ray_triangle_bvh.py](../../interactive_math/perception/04_ray_triangle_bvh.py), [perception/02_rays_and_depth.py](../../interactive_math/perception/02_rays_and_depth.py), [perception/01_pinhole_camera.py](../../interactive_math/perception/01_pinhole_camera.py). Data: [nvidia_a100_pcie_40gb.json](../../interactive_math/evidence/results/nvidia_a100_pcie_40gb.json), [nvidia_h200_nvl.json](../../interactive_math/evidence/results/nvidia_h200_nvl.json), [nvidia_l40s.json](../../interactive_math/evidence/results/nvidia_l40s.json), [tesla_v100_pcie_32gb.json](../../interactive_math/evidence/results/tesla_v100_pcie_32gb.json).

<a id="perception-volume-render"></a>

### The fastest of 4 GPU types runs 3.3 times as many volume-rendering samples as the slowest

How fast can a GPU add up color and depth along camera rays?

| Case | GPU | samples/s | n |
|---|---|---|---|
| Volume rendering along a ray | NVIDIA L40S | 4.37 billion | 4 |
| Volume rendering along a ray | Tesla V100-PCIE-32GB | 3.47 billion | 1 |
| Volume rendering along a ray | NVIDIA A100-PCIE-40GB | 5.76 billion | 4 |
| Volume rendering along a ray | NVIDIA H200 NVL | 11.35 billion | 1 |

A higher value is better. PyTorch runs this kernel as a chain of small operations, and each one reads and writes large arrays. So the memory speed sets much of the time. In a plain copy test, the fastest of these memories is 5.7 times as fast as the slowest. The order of the GPUs is close to the order of the copy test, but not the same. We did not measure the cause.

Our benchmark bench_perception.py with PyTorch 2.4.1+cu124 on each GPU: the same code, the same seed, 60 repeats, float32. The value is the median over the GPUs of one node (n). The inputs are synthetic, and the results agree with a NumPy reference.

Lesson: [interactive_math/evidence](../../interactive_math/evidence). Chapters: [perception/08_volume_rendering.py](../../interactive_math/perception/08_volume_rendering.py), [perception/07_sampling_interpolation.py](../../interactive_math/perception/07_sampling_interpolation.py), [real2sim2real/31_3dgrt_ray_tracing.py](../../interactive_math/real2sim2real/31_3dgrt_ray_tracing.py). Data: [nvidia_a100_pcie_40gb.json](../../interactive_math/evidence/results/nvidia_a100_pcie_40gb.json), [nvidia_h200_nvl.json](../../interactive_math/evidence/results/nvidia_h200_nvl.json), [nvidia_l40s.json](../../interactive_math/evidence/results/nvidia_l40s.json), [tesla_v100_pcie_32gb.json](../../interactive_math/evidence/results/tesla_v100_pcie_32gb.json).

<a id="grounding-latency"></a>

### Finding one object takes 1.6 times as long on the H100 node as on the H200 node

Does a newer GPU make a model that finds objects by name faster?

| Case | GPU | ms | n |
|---|---|---|---|
| Image encoder | NVIDIA H100 NVL | 14.0 |  |
| Image encoder | NVIDIA H200 NVL | 13.7 |  |
| One object | NVIDIA H100 NVL | 82.8 |  |
| One object | NVIDIA H200 NVL | 52.7 |  |
| Four objects | NVIDIA H100 NVL | 132 |  |
| Four objects | NVIDIA H200 NVL | 87.9 |  |

A lower value is better. The image encoder is one large block of work. Both GPUs finish it in almost the same time (14.0 and 13.7 ms). The model then writes the box as words, one word after the other. Each word is a small job that the host processor must start, and the two nodes have different processors. We did not measure the share of the processor and the share of the GPU memory separately.

Florence-2-large with greedy decoding, batch size 1, one run on each node, the same PyTorch and Transformers versions. Host processors: Intel(R) Xeon(R) Gold 6442Y with the H100, AMD EPYC 9555 64-Core Processor with the H200.

Lesson: [integrations/policy_api](../../integrations/policy_api). Chapters: [learning/05_attention.py](../../interactive_math/learning/05_attention.py), [real2sim2real/23_florence2_grounding.py](../../interactive_math/real2sim2real/23_florence2_grounding.py), [mlsys/06_edge_budget.py](../../interactive_math/mlsys/06_edge_budget.py). Data: [nvidia_h100_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h100_nvl.json), [nvidia_h200_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h200_nvl.json).

<a id="lora-training"></a>

### The same LoRA fine-tuning runs 1.6 times as fast on the H200 node

How long does a small fine-tuning take?

| Case | GPU | examples/s | n |
|---|---|---|---|
| LoRA fine-tuning | NVIDIA H100 NVL | 30.9 |  |
| LoRA fine-tuning | NVIDIA H200 NVL | 50.5 |  |

A higher value is better. LoRA trains two thin matrices beside each large frozen matrix, so one GPU and a few minutes are enough. Both GPUs run the image encoder at the same speed, so the chip alone does not explain the gap. The nodes also differ in the host processor and in the GPU memory; we did not measure the shares separately.

Florence-2-large, 827 training examples, 5 epochs, batch size 16, one GPU, one run on each node, the same software versions.

Lesson: [integrations/policy_api](../../integrations/policy_api). Chapters: [post_training/02_lora.py](../../interactive_math/post_training/02_lora.py), [mlsys/02_training_memory.py](../../interactive_math/mlsys/02_training_memory.py). Data: [nvidia_h100_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h100_nvl.json), [nvidia_h200_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h200_nvl.json).

<a id="vla-replicas"></a>

### Four copies of a robot foundation model answer 4.0 times as many requests as one

How much speed does each additional GPU add?

| Case | GPU | requests/s | n |
|---|---|---|---|
| 1 GPU | NVIDIA H200 NVL | 22.7 |  |
| 2 GPUs | NVIDIA H200 NVL | 45.6 |  |
| 4 GPUs | NVIDIA H200 NVL | 91.3 |  |

A higher value is better. Each copy of the model has its own GPU and shares nothing with the others. The GPU does almost all the work of a request. So each new GPU adds one more full share of answers.

pi0.5 with the public LIBERO weights. A request has two camera images, and an answer has 10 actions. Two clients for each copy, one run. The requests are synthetic.

Lesson: [integrations/serving_reliability](../../integrations/serving_reliability). Chapters: [vla/01_pi0_flow_policy.py](../../interactive_math/vla/01_pi0_flow_policy.py), [vla/03_pi05_knowledge_insulation.py](../../interactive_math/vla/03_pi05_knowledge_insulation.py), [mlsys/05_serving_queues.py](../../interactive_math/mlsys/05_serving_queues.py). Data: [vla_gpu.json](../../integrations/serving_reliability/results/vla_gpu.json).

## Time for one answer

<a id="groot-latency"></a>

### GR00T N1 plans its next actions in 30 ms with four denoising steps

Can a robot foundation model answer fast enough for a control loop?

| Case | GPU | ms | n |
|---|---|---|---|
| 1 denoising step | NVIDIA H200 NVL | 18.2 | 200 |
| 2 denoising steps | NVIDIA H200 NVL | 22.2 | 200 |
| 4 denoising steps | NVIDIA H200 NVL | 30.1 | 200 |
| 8 denoising steps | NVIDIA H200 NVL | 45.7 | 200 |
| 16 denoising steps | NVIDIA H200 NVL | 77.2 | 200 |

A lower value is better. The model looks at the image and reads the task one time. After that it cleans a noisy action plan in small steps. So the time is a fixed part plus about 3.9 ms for each step. Fewer steps give a faster answer.

GR00T N1 policy call with preprocessing, batch size 1, median over n calls on one GPU. Input: a recorded robot observation. No robot moved.

Lesson: [vla/gr00t_n1](../../vla/gr00t_n1). Chapters: [learning/03_diffusion_flow.py](../../interactive_math/learning/03_diffusion_flow.py), [real2sim2real/62_flow_matching_chunk.py](../../interactive_math/real2sim2real/62_flow_matching_chunk.py). Data: [latency.json](../../vla/gr00t_n1/results/latency.json).

<a id="tensorrt-encoder"></a>

### FP16 and TensorRT make the image encoder 7.6 times as fast as plain PyTorch

How much speed comes from the number format and the compiler?

| Case | GPU | ms | n |
|---|---|---|---|
| PyTorch, FP32 | NVIDIA H200 NVL | 58.4 | 300 |
| PyTorch, FP16 | NVIDIA H200 NVL | 12.7 | 300 |
| TensorRT, FP32 | NVIDIA H200 NVL | 12.2 | 300 |
| TensorRT, FP16 | NVIDIA H200 NVL | 7.7 | 300 |

A lower value is better. Half precision gives most of the gain: 4.6 times in PyTorch, because the GPU has special units for short numbers. TensorRT joins layers and adds 1.7 times. The FP32 engine of TensorRT is also fast: it uses the TF32 units, and the PyTorch FP32 run does not.

Image encoder of Florence-2-large, one image of 768 x 768 pixels, median over n calls, one GPU. With the FP16 engine, the final boxes on the test frames are almost identical to the reference. INT8 is not in this list: it changed the boxes too much.

Lesson: [integrations/policy_api/edge](../../integrations/policy_api/edge). Chapters: [mlsys/03_quantization.py](../../interactive_math/mlsys/03_quantization.py), [mlsys/06_edge_budget.py](../../interactive_math/mlsys/06_edge_budget.py). Data: [latency.json](../../integrations/policy_api/edge/results/latency.json).

## Work in one second

<a id="rl-learner"></a>

### A PPO update from camera images runs 1.6 to 2.6 times as fast on the H200 as on the L40S

How many camera images can reinforcement learning digest in one second?

| Case | GPU | samples/s | n |
|---|---|---|---|
| Small image network | NVIDIA H200 NVL | 447,163 |  |
| Small image network | NVIDIA L40S | 174,806 |  |
| Deep residual network | NVIDIA H200 NVL | 32,973 |  |
| Deep residual network | NVIDIA L40S | 21,103 |  |

A higher value is better. The learner reads each image, runs the network forward and backward, and changes the weights. The small network does little arithmetic for each byte that it reads. So the memory speed counts more, and the gap is larger. The deep network does more arithmetic for each byte, and the gap shrinks. This reading fits the numbers; we did not measure the memory traffic itself.

PPO update on random images of 128 x 128 pixels with minibatches of 16,384 samples. One GPU, one run, the same software versions. The images are synthetic, so this is the speed of the learner alone.

Lesson: [integrations/drone_mujoco/splat](../../integrations/drone_mujoco/splat). Chapters: [rl/08_ppo_clip.py](../../interactive_math/rl/08_ppo_clip.py), [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [rl_learner_h200.json](../../integrations/drone_mujoco/splat/results/rl_learner_h200.json), [rl_learner_l40s.json](../../integrations/drone_mujoco/splat/results/rl_learner_l40s.json).

<a id="policy-batching"></a>

### With 128 clients, batching answers 8.5 times as many requests on the same GPU

What does a server gain when it answers waiting robots together?

| Case | GPU | requests/s | n |
|---|---|---|---|
| 1 client, one by one | NVIDIA H200 NVL | 4,934 |  |
| 1 client, batched | NVIDIA H200 NVL | 4,955 |  |
| 8 clients, one by one | NVIDIA H200 NVL | 5,223 |  |
| 8 clients, batched | NVIDIA H200 NVL | 15,616 |  |
| 128 clients, one by one | NVIDIA H200 NVL | 5,150 |  |
| 128 clients, batched | NVIDIA H200 NVL | 43,888 |  |

A higher value is better. One forward pass for many observations costs little more than one pass for a single observation. The server takes all requests that wait and answers them in one pass. With one client nobody waits, so batching changes nothing. It also does not cost anything there.

A small grasp policy (245,094 parameters) behind an HTTP server, one replica, closed-loop clients on the same node, one run. The robot is simulated.

Lesson: [integrations/serving_reliability](../../integrations/serving_reliability). Chapters: [mlsys/05_serving_queues.py](../../interactive_math/mlsys/05_serving_queues.py). Data: [policy_gpu.json](../../integrations/serving_reliability/results/policy_gpu.json).

<a id="roofline"></a>

### The same GPU reaches 164 times the speed when each byte gets more work

Why does a GPU rarely reach the speed on its data sheet?

| Case | GPU | TFLOP/s | n |
|---|---|---|---|
| 1 operation for each byte | NVIDIA H100 NVL | 3.0 |  |
| 8 operations for each byte | NVIDIA H100 NVL | 23.9 |  |
| 63 operations for each byte | NVIDIA H100 NVL | 174 |  |
| 455 operations for each byte | NVIDIA H100 NVL | 399 |  |
| 1,365 operations for each byte | NVIDIA H100 NVL | 497 |  |

A higher value is better. A GPU must first fetch the numbers and then calculate with them. With little work for each byte, the processors wait for the memory. With much work for each byte, the arithmetic is the limit, and the curve is flat.

Matrix products in FP16 with a growing batch, one GPU, median of repeated runs. The peak is the measured one, not the value of the data sheet.

Lesson: [integrations/mlsysbook](../../integrations/mlsysbook). Chapters: [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [roofline.json](../../integrations/mlsysbook/results/roofline.json).

## Recovery after a failure

<a id="server-failover"></a>

### With a second copy, the pause after a killed server is 6.9 times shorter, and no request fails

How long does a robot wait when its policy server dies?

| Case | GPU | ms | n |
|---|---|---|---|
| Small policy, one copy | NVIDIA H200 NVL | 1,877 |  |
| Small policy, second copy ready | NVIDIA H200 NVL | 271 |  |
| pi0.5, second copy ready | NVIDIA H200 NVL | 682 |  |

A lower value is better. With one copy, every client waits until a new server has started. With a second copy, the client sends the request again to the copy that still runs. The large model shows why this matters. Its restart takes 12 s, but the clients wait less than one second.

We stop one server process with SIGKILL under steady load, one time for each case. The value is the longest time in which one client got no answer. Failed requests: 8, 0 and 0, in the order of the rows. The clients are simulated.

Lesson: [integrations/serving_reliability](../../integrations/serving_reliability). Chapters: [mlsys/05_serving_queues.py](../../interactive_math/mlsys/05_serving_queues.py), [real2sim2real/64_closed_loop_rollout.py](../../interactive_math/real2sim2real/64_closed_loop_rollout.py). Data: [policy_gpu.json](../../integrations/serving_reliability/results/policy_gpu.json), [vla_gpu.json](../../integrations/serving_reliability/results/vla_gpu.json).

<a id="kubernetes-recovery"></a>

### After a killed program, a deleted pod or a lost node, Kubernetes starts the lost work again

What happens to the work when a part of the cluster dies?

| Case | GPU | s | n |
|---|---|---|---|
| Program killed | none | 10.0 | 3 |
| Pod deleted | none | 12.0 | 3 |
| Whole node lost | none | 58.6 | 3 |

A lower value is better. Kubernetes soon sees that a program or a pod is gone, and then waits before the next try. A lost node only stops talking. The control plane must wait before it believes that the node is dead, so this repair takes longest.

The simulated grasp benchmark with 16 pods at a time. One fault in each run, mean over n runs. The value is the time from the fault to the first new pod. Each run ends with all 50 shards. After a node loss, an operator must mark the node as off before Kubernetes calls the job complete.

Lesson: [integrations/pipeline_k8s](../../integrations/pipeline_k8s). Chapters: [real2sim2real/13_evaluation.py](../../interactive_math/real2sim2real/13_evaluation.py), [mlsys/05_serving_queues.py](../../interactive_math/mlsys/05_serving_queues.py). Data: [faults.json](../../integrations/pipeline_k8s/results/faults.json), [node_loss.json](../../integrations/pipeline_k8s/results/node_loss.json).

## Deployment

<a id="kubernetes-scale"></a>

### Kubernetes with 64 pods finishes the robot benchmark 39 times as fast as with one

How much time does a cluster save on a large robot evaluation?

| Case | GPU | s | n |
|---|---|---|---|
| 1 pod at a time | none | 506 | 1 |
| 4 pods at a time | none | 129 | 3 |
| 16 pods at a time | none | 37.8 | 3 |
| 64 pods at a time | none | 13.0 | 3 |

A lower value is better. The benchmark consists of independent episodes, so the pods never wait for each other. The gain stays below the number of pods for two reasons. Each pod needs time to start, and 50 shards cannot fill 64 pods.

50 shards with 250 simulated grasp episodes on the CPU. A real Kubernetes v1.37.4 control plane with 4 worker nodes on one machine. Mean over n runs. All runs give the same episode outcomes as the reference.

Lesson: [integrations/pipeline_k8s](../../integrations/pipeline_k8s). Chapters: [real2sim2real/13_evaluation.py](../../interactive_math/real2sim2real/13_evaluation.py), [learning/04_success_rate_intervals.py](../../interactive_math/learning/04_success_rate_intervals.py). Data: [scale.json](../../integrations/pipeline_k8s/results/scale.json).

## All perception kernels

[`bench_perception.py`](bench_perception.py) runs the same kernels on each GPU type with PyTorch 2.4.1+cu124.
The first row is a copy inside the GPU memory: it shows the memory speed.

| Kernel, work in one second | NVIDIA L40S | Tesla V100-PCIE-32GB | NVIDIA A100-PCIE-40GB | NVIDIA H200 NVL |
|---|---|---|---|---|
| `memory_copy`, bytes | 653.99 billion | 820.78 billion | 1.38 trillion | 3.72 trillion |
| `pixel_to_ray`, rays | 5.06 billion | 4.79 billion | 9.14 billion | 19.23 billion |
| `pixel_to_ray_matmul`, rays | 7.71 billion | 7.34 billion | 3.85 billion | 19.52 billion |
| `project_points`, points | 5.47 billion | 4.40 billion | 6.15 billion | 12.64 billion |
| `bilinear_resize`, images | 26,022 | 27,011 | 50,225 | 119,191 |
| `ray_triangle`, ray-triangle tests | 1.95 billion | 2.03 billion | 3.34 billion | 6.58 billion |
| `volume_render`, samples | 4.37 billion | 3.47 billion | 5.76 billion | 11.35 billion |
| GPUs measured | 4 | 1 | 4 | 1 |

Both `pixel_to_ray` rows compute the same rays. The first one writes the rotation as three products. The second one calls the matrix library. On the NVIDIA A100-PCIE-40GB, the library call is the slower way; the cause is not measured. So measure a kernel on the GPU that will run it.

To measure one more GPU type, submit the job with its name, from the repository root:

```bash
tools/submit.sh --constraint=L40S slurms/perception_bench.sh
python interactive_math/evidence/collect.py
```
