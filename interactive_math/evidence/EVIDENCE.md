# Measured results

Each number on this page comes from a result file of the repository. `collect.py` reads the files and writes this page.
The robots and the scenes are simulated where the text says so. The column n gives the number of runs, calls or GPUs behind a value.

| Finding | Group |
|---|---|
| [For classic camera rendering, the L40S is 21 times as fast as the H200](#raster-render) | One task on different GPUs |
| [The fastest of 5 GPU types runs 3.4 times as many ray-triangle tests as the slowest](#perception-ray-triangle) | One task on different GPUs |
| [The fastest of 5 GPU types runs 3.3 times as many volume-rendering samples as the slowest](#perception-volume-render) | One task on different GPUs |
| [A PPO update on images runs 1.6 to 2.6 times as fast on the H200 as on the L40S](#rl-learner) | Work in one second |
| [Finding one object takes 1.6 times as long on the H100 node as on the H200 node](#grounding-latency) | One task on different GPUs |
| [The same LoRA fine-tuning runs 1.6 times as fast on the H200 node](#lora-training) | One task on different GPUs |
| [The same 3D Gaussian training takes 1.9 times as long on the A100 as on the H200](#splat-training) | One task on different GPUs |
| [GR00T N1 plans its next actions in 30 ms with four denoising steps](#groot-latency) | Time for one answer |
| [FP16 and TensorRT make the image encoder 7.6 times as fast as plain PyTorch](#tensorrt-encoder) | Time for one answer |
| [Kubernetes with 64 pods finishes the robot benchmark 39 times as fast as with one](#kubernetes-scale) | Deployment |
| [After a killed program, a deleted pod or a lost node, Kubernetes starts the lost work again](#kubernetes-recovery) | Recovery after a failure |
| [The same GPU reaches 164 times the speed when each byte gets more work](#roofline) | Work in one second |

## One task on different GPUs

<a id="raster-render"></a>

### For classic camera rendering, the L40S is 21 times as fast as the H200

Which GPU type renders a camera image fastest?

| Case | GPU | frames/s | n |
|---|---|---|---|
| Camera image with shadows | NVIDIA L40S | 4,269 | 4 |
| Camera image with shadows | Tesla V100-PCIE-32GB | 1,619 | 1 |
| Camera image with shadows | NVIDIA H200 NVL | 201 | 4 |

A higher value is better. On the first H200 of the node, one image takes 4.98 ms with shadow maps of 4096 pixels, 0.78 ms with maps of 1024 pixels and 0.25 ms without shadows. (`render_cost_h200.json: rows[0].ms_per_frame, rows[2].ms_per_frame, rows[4].ms_per_frame`) On the first L40S, the same three cases take 0.23, 0.26 and 0.11 ms. (`render_cost_l40s.json: rows[0].ms_per_frame, rows[2].ms_per_frame, rows[4].ms_per_frame`)

mujoco.Renderer, X2 course, front camera, one world, render only, MuJoCo 3.9.0, 128 x 128 pixels. (`what, mujoco, rows[0].res`) The value is the median over the GPUs of one node (n). (`egl_device, job`)

Make it again, from the repository root: `sbatch slurms/mujofil_render_cost.sh`.

Lesson: [integrations/mujofil](../../integrations/mujofil). Chapters: [perception/03_visibility_z_buffer.py](../../interactive_math/perception/03_visibility_z_buffer.py), [perception/01_pinhole_camera.py](../../interactive_math/perception/01_pinhole_camera.py), [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [render_cost_h200.json](../../integrations/mujofil/results/render_cost_h200.json), [render_cost_h200_gpu1.json](../../integrations/mujofil/results/render_cost_h200_gpu1.json), [render_cost_h200_gpu2.json](../../integrations/mujofil/results/render_cost_h200_gpu2.json), [render_cost_h200_gpu3.json](../../integrations/mujofil/results/render_cost_h200_gpu3.json), [render_cost_l40s.json](../../integrations/mujofil/results/render_cost_l40s.json), [render_cost_l40s_gpu1.json](../../integrations/mujofil/results/render_cost_l40s_gpu1.json), [render_cost_l40s_gpu2.json](../../integrations/mujofil/results/render_cost_l40s_gpu2.json), [render_cost_l40s_gpu3.json](../../integrations/mujofil/results/render_cost_l40s_gpu3.json), [render_cost_v100.json](../../integrations/mujofil/results/render_cost_v100.json).

<a id="perception-ray-triangle"></a>

### The fastest of 5 GPU types runs 3.4 times as many ray-triangle tests as the slowest

How many times in one second can a GPU ask whether a ray hits a triangle?

| Case | GPU | ray-triangle tests/s | n |
|---|---|---|---|
| Ray-triangle test | NVIDIA L40S | 1.95 billion | 4 |
| Ray-triangle test | Tesla V100-PCIE-32GB | 2.03 billion | 1 |
| Ray-triangle test | NVIDIA A100-PCIE-40GB | 3.34 billion | 4 |
| Ray-triangle test | NVIDIA H100 NVL | 5.94 billion | 2 |
| Ray-triangle test | NVIDIA H200 NVL | 6.58 billion | 1 |

A higher value is better. In a plain copy test, the fastest of these memories is 5.7 times as fast as the slowest. (`kernels.memory_copy.per_second_median_gpu`) This kernel ranks the GPUs in the same order as the copy test. (`kernels.ray_triangle.per_second_median_gpu, kernels.memory_copy.per_second_median_gpu`)

The program bench_perception.py with PyTorch 2.4.1+cu124 on each GPU type: seed 0, 60 repeats, float32. (`benchmark, torch, seed, kernels.ray_triangle.repeats, dtype`) The value is the median over the GPUs of one node (n). (`kernels.ray_triangle.per_second_median_gpu, gpus_measured`) The result differs from a NumPy reference by at most 1.3e-06. (`max_abs_difference_to_numpy.ray_triangle`)

Make it again, from the repository root: `sbatch slurms/perception_bench.sh`.

Lesson: [interactive_math/evidence](../../interactive_math/evidence). Chapters: [perception/04_ray_triangle_bvh.py](../../interactive_math/perception/04_ray_triangle_bvh.py), [perception/02_rays_and_depth.py](../../interactive_math/perception/02_rays_and_depth.py), [perception/01_pinhole_camera.py](../../interactive_math/perception/01_pinhole_camera.py). Data: [nvidia_a100_pcie_40gb.json](../../interactive_math/evidence/results/nvidia_a100_pcie_40gb.json), [nvidia_h100_nvl.json](../../interactive_math/evidence/results/nvidia_h100_nvl.json), [nvidia_h200_nvl.json](../../interactive_math/evidence/results/nvidia_h200_nvl.json), [nvidia_l40s.json](../../interactive_math/evidence/results/nvidia_l40s.json), [tesla_v100_pcie_32gb.json](../../interactive_math/evidence/results/tesla_v100_pcie_32gb.json).

<a id="perception-volume-render"></a>

### The fastest of 5 GPU types runs 3.3 times as many volume-rendering samples as the slowest

How fast can a GPU add up color and depth along camera rays?

| Case | GPU | samples/s | n |
|---|---|---|---|
| Volume rendering along a ray | NVIDIA L40S | 4.37 billion | 4 |
| Volume rendering along a ray | Tesla V100-PCIE-32GB | 3.47 billion | 1 |
| Volume rendering along a ray | NVIDIA A100-PCIE-40GB | 5.76 billion | 4 |
| Volume rendering along a ray | NVIDIA H100 NVL | 10.93 billion | 2 |
| Volume rendering along a ray | NVIDIA H200 NVL | 11.35 billion | 1 |

A higher value is better. In a plain copy test, the fastest of these memories is 5.7 times as fast as the slowest. (`kernels.memory_copy.per_second_median_gpu`) This kernel ranks the NVIDIA L40S above the Tesla V100-PCIE-32GB; the copy test ranks it below. The cause is not measured. (`kernels.volume_render.per_second_median_gpu, kernels.memory_copy.per_second_median_gpu`)

The program bench_perception.py with PyTorch 2.4.1+cu124 on each GPU type: seed 0, 60 repeats, float32. (`benchmark, torch, seed, kernels.volume_render.repeats, dtype`) The value is the median over the GPUs of one node (n). (`kernels.volume_render.per_second_median_gpu, gpus_measured`) The result differs from a NumPy reference by at most 1.1e-06. (`max_abs_difference_to_numpy.volume_render`)

Make it again, from the repository root: `sbatch slurms/perception_bench.sh`.

Lesson: [interactive_math/evidence](../../interactive_math/evidence). Chapters: [perception/08_volume_rendering.py](../../interactive_math/perception/08_volume_rendering.py), [perception/07_sampling_interpolation.py](../../interactive_math/perception/07_sampling_interpolation.py), [real2sim2real/31_3dgrt_ray_tracing.py](../../interactive_math/real2sim2real/31_3dgrt_ray_tracing.py). Data: [nvidia_a100_pcie_40gb.json](../../interactive_math/evidence/results/nvidia_a100_pcie_40gb.json), [nvidia_h100_nvl.json](../../interactive_math/evidence/results/nvidia_h100_nvl.json), [nvidia_h200_nvl.json](../../interactive_math/evidence/results/nvidia_h200_nvl.json), [nvidia_l40s.json](../../interactive_math/evidence/results/nvidia_l40s.json), [tesla_v100_pcie_32gb.json](../../interactive_math/evidence/results/tesla_v100_pcie_32gb.json).

<a id="grounding-latency"></a>

### Finding one object takes 1.6 times as long on the H100 node as on the H200 node

Does the GPU type change the time to find an object by name?

| Case | GPU | ms | n |
|---|---|---|---|
| Image encoder | NVIDIA H100 NVL | 14.0 |  |
| Image encoder | NVIDIA H200 NVL | 13.7 |  |
| One object | NVIDIA H100 NVL | 82.8 |  |
| One object | NVIDIA H200 NVL | 52.7 |  |
| Four objects | NVIDIA H100 NVL | 132 |  |
| Four objects | NVIDIA H200 NVL | 87.9 |  |

A lower value is better. Both GPUs finish the image encoder in almost the same time (14.0 and 13.7 ms). (`latency_ms/image encoder`) The image processor runs on the host processor: 5.7 ms on the H100 node and 4.1 ms on the H200 node. (`latency_ms/image processor (CPU)`) The two nodes have different host processors. Their share in the rest of the gap is not measured. (`cpu`)

The model is Florence-2-large. (`integrations/policy_api/pins.py`) Greedy decoding. PyTorch 2.14.0+cu130 and Transformers 5.25.1 on both nodes. (`latency_ms, torch, transformers`) Host processors: Intel(R) Xeon(R) Gold 6442Y with the H100, AMD EPYC 9555 64-Core Processor with the H200. (`cpu`)

Make it again, from the repository root: `sbatch slurms/policy_api_notebook.sh`.

Lesson: [integrations/policy_api](../../integrations/policy_api). Chapters: [learning/05_attention.py](../../interactive_math/learning/05_attention.py), [real2sim2real/23_florence2_grounding.py](../../interactive_math/real2sim2real/23_florence2_grounding.py), [mlsys/06_edge_budget.py](../../interactive_math/mlsys/06_edge_budget.py). Data: [nvidia_h100_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h100_nvl.json), [nvidia_h200_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h200_nvl.json).

<a id="lora-training"></a>

### The same LoRA fine-tuning runs 1.6 times as fast on the H200 node

How long does a LoRA fine-tuning take?

| Case | GPU | examples/s | n |
|---|---|---|---|
| LoRA fine-tuning | NVIDIA H100 NVL | 30.9 |  |
| LoRA fine-tuning | NVIDIA H200 NVL | 50.5 |  |

A higher value is better. The whole fine-tuning takes 134 s on the H100 node and 82 s on the H200 node. (`training/seconds`) The image encoder alone takes almost the same time on both GPUs (14.0 and 13.7 ms). (`latency_ms/image encoder`) The two nodes differ in the host processor and in the GPU memory too. The share of each is not measured. (`cpu, gpu_memory_gib`)

The model is Florence-2-large. (`integrations/policy_api/pins.py`) 827 training examples, 5 epochs, batch size 16. (`training/examples, training/epochs, training/batch`) PyTorch 2.14.0+cu130 and Transformers 5.25.1 on both nodes. (`torch, transformers`)

Make it again, from the repository root: `sbatch slurms/policy_api_notebook.sh`.

Lesson: [integrations/policy_api](../../integrations/policy_api). Chapters: [post_training/02_lora.py](../../interactive_math/post_training/02_lora.py), [mlsys/02_training_memory.py](../../interactive_math/mlsys/02_training_memory.py). Data: [nvidia_h100_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h100_nvl.json), [nvidia_h200_nvl.json](../../integrations/policy_api/results/gpu_runs/nvidia_h200_nvl.json).

<a id="splat-training"></a>

### The same 3D Gaussian training takes 1.9 times as long on the A100 as on the H200

How long does the training of 3D Gaussians take on each GPU type?

| Case | GPU | s | n |
|---|---|---|---|
| 3D Gaussian training | NVIDIA H200 NVL | 45.7 | 3 |
| 3D Gaussian training | NVIDIA H100 NVL | 61.3 | 3 |
| 3D Gaussian training | NVIDIA L40S | 74.3 | 3 |
| 3D Gaussian training | NVIDIA A100-PCIE-40GB | 87.2 | 3 |

A lower value is better. The GPU computed for 85 % of the time on the H200 and 88 % on the A100, but only for 65 % on the H100 and 64 % on the L40S. In the rest it waited. (`rows[2].mean, rows[15].mean, rows[41].mean, rows[28].mean`) On every GPU, the backward pass of the rasterizer takes the largest share of the computing time: 27 to 36 %. (`rows[4].mean, rows[17].mean, rows[43].mean, rows[30].mean`) The three runs on the L40S differ most: 69 to 82 s. (`rows[39].min, rows[39].max`)

Synthetic tabletop, 48 pictures of 640 x 480 pixels, 7,000 training steps. (`splat_conditions.scene, splat_conditions.frames, splat_conditions.image, splat_conditions.steps`) The value is the mean of three runs (n). PyTorch 2.4.1 and gsplat 1.5.3 on every node. (`splat_conditions.torch, splat_conditions.gsplat`) The image quality on hidden views differs by at most 0.06 dB between the GPUs. (`rows[1].mean, rows[14].mean, rows[40].mean, rows[27].mean`)

Make it again, from the repository root: `sbatch real2sim2real/slurms/r2s_gpu_profile.sh`.

Lesson: [real2sim2real](../../real2sim2real). Chapters: [real2sim2real/30_gaussian_splatting.py](../../interactive_math/real2sim2real/30_gaussian_splatting.py), [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [gpu_profile.json](../../real2sim2real/results/gpu_profile.json).

## Time for one answer

<a id="groot-latency"></a>

### GR00T N1 plans its next actions in 30 ms with four denoising steps

How long does a robot foundation model need for its next actions?

| Case | GPU | ms | n |
|---|---|---|---|
| 1 denoising step | NVIDIA H200 NVL | 18.2 | 200 |
| 2 denoising steps | NVIDIA H200 NVL | 22.2 | 200 |
| 4 denoising steps | NVIDIA H200 NVL | 30.1 | 200 |
| 8 denoising steps | NVIDIA H200 NVL | 45.7 | 200 |
| 16 denoising steps | NVIDIA H200 NVL | 77.2 | 200 |

A lower value is better. Of one call, the transforms take 2.9 ms and the backbone takes 9.4 ms. (`batch_1.transforms.median_ms, batch_1.backbone.median_ms`) The action head takes 4.1 ms for 1 step and 62.9 ms for 16 steps: about 3.9 ms for each more step. (`batch_1.head_1.median_ms, batch_1.head_16.median_ms`)

The program times the whole policy call of GR00T-N1-2B on one recorded observation. No robot moved. (`vla/gr00t_n1/latency.py`) Batch size 1, median over 200 calls after 20 warm-up calls, PyTorch 2.5.1+cu124. (`repeats, warmup, batch_1.policy_1.n, env.torch`)

Make it again, from the repository root: `sbatch slurms/gr00t_n1.sh`.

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

A lower value is better. Half precision gives most of the gain: 4.6 times in PyTorch. (`variants.torch_fp32.batch1_profile0.p50_ms, variants.torch_fp16.batch1_profile0.p50_ms`) With the same number format, TensorRT adds 1.7 times. (`variants.torch_fp16.batch1_profile0.p50_ms, variants.trt_fp16.batch1_profile0.p50_ms`)

The model is Florence-2-large. (`integrations/policy_api/pins.py`) The program times its vision encoder, with the input already on the GPU. (`integrations/policy_api/edge/bench.py`) Batch size 1, median over 300 calls after 50 warm-up calls, GPU 0 of the node. (`iters, warmup, variants.torch_fp32.batch1_profile0.n, gpu.visible_devices`) PyTorch 2.15.0+cu132, TensorRT 11.5.0.63. (`versions.torch, versions.tensorrt`)

Make it again, from the repository root: `bash integrations/policy_api/edge/run.sh bench latency`.

Lesson: [integrations/policy_api/edge](../../integrations/policy_api/edge). Chapters: [mlsys/03_quantization.py](../../interactive_math/mlsys/03_quantization.py), [mlsys/06_edge_budget.py](../../interactive_math/mlsys/06_edge_budget.py). Data: [latency.json](../../integrations/policy_api/edge/results/latency.json).

## Work in one second

<a id="rl-learner"></a>

### A PPO update on images runs 1.6 to 2.6 times as fast on the H200 as on the L40S

How many images can a PPO update digest in one second?

| Case | GPU | samples/s | n |
|---|---|---|---|
| Small image network | NVIDIA H200 NVL | 447,163 |  |
| Small image network | NVIDIA L40S | 174,806 |  |
| Deep residual network | NVIDIA H200 NVL | 32,973 |  |
| Deep residual network | NVIDIA L40S | 21,103 |  |

A higher value is better.

The program measures a PPO update on random images. (`integrations/drone_mujoco/splat/rl_budget.py`) Images of 128 x 128 pixels, 4,096 worlds, minibatches of 16,384 samples. The small image network is `nature_cnn`, and the deep residual network is `impala_cnn`. (`rows[5].res, rows[5].n_worlds, rows[5].minibatch, rows[5].encoder, rows[11].encoder`) PyTorch 2.4.1+cu124 on both GPU types. (`torch`)

Make it again, from the repository root: `sbatch slurms/drone_splat_bench.sh`.

Lesson: [integrations/drone_mujoco/splat](../../integrations/drone_mujoco/splat). Chapters: [rl/08_ppo_clip.py](../../interactive_math/rl/08_ppo_clip.py), [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [rl_learner_h200.json](../../integrations/drone_mujoco/splat/results/rl_learner_h200.json), [rl_learner_l40s.json](../../integrations/drone_mujoco/splat/results/rl_learner_l40s.json).

<a id="roofline"></a>

### The same GPU reaches 164 times the speed when each byte gets more work

How does the speed of a GPU change with the work for each byte?

| Case | GPU | TFLOP/s | n |
|---|---|---|---|
| 1 operation for each byte | NVIDIA H100 NVL | 3.0 |  |
| 2 operations for each byte | NVIDIA H100 NVL | 6.0 |  |
| 4 operations for each byte | NVIDIA H100 NVL | 12.0 |  |
| 8 operations for each byte | NVIDIA H100 NVL | 23.9 |  |
| 16 operations for each byte | NVIDIA H100 NVL | 47.3 |  |
| 32 operations for each byte | NVIDIA H100 NVL | 92.1 |  |
| 63 operations for each byte | NVIDIA H100 NVL | 174 |  |
| 124 operations for each byte | NVIDIA H100 NVL | 302 |  |
| 241 operations for each byte | NVIDIA H100 NVL | 399 |  |
| 455 operations for each byte | NVIDIA H100 NVL | 399 |  |
| 819 operations for each byte | NVIDIA H100 NVL | 481 |  |
| 1,365 operations for each byte | NVIDIA H100 NVL | 497 |  |
| 2,048 operations for each byte | NVIDIA H100 NVL | 494 |  |
| 2,731 operations for each byte | NVIDIA H100 NVL | 477 |  |

A higher value is better. At 1 operation for each byte, the GPU reaches 3.0 TFLOP/s. The copy speed of its memory, 3,552 GB/s, allows 3.6 TFLOP/s there. (`rows[4].tflops, measured.copy_bandwidth_gb_s`) From 140 operations for each byte on, the limit is the measured peak of 497 TFLOP/s. (`measured.ridge_flop_per_byte.fp16, measured.peak_tflops.fp16`)

Matrix products in FP16 with a batch that grows from 1 to 8,192, median of 20 runs, on one NVIDIA H100 NVL. (`rows[4].op, rows[4].dtype, rows[4].m, rows[4].reps, rows[4].median_ms, meta.gpu`) The peak is the measured one. (`measured.peak_tflops.fp16`)

Make it again, from the repository root: `sbatch integrations/mlsysbook/slurm_gpu.sh`.

Lesson: [integrations/mlsysbook](../../integrations/mlsysbook). Chapters: [mlsys/01_iron_law_roofline.py](../../interactive_math/mlsys/01_iron_law_roofline.py). Data: [roofline.json](../../integrations/mlsysbook/results/roofline.json).

## Recovery after a failure

<a id="kubernetes-recovery"></a>

### After a killed program, a deleted pod or a lost node, Kubernetes starts the lost work again

What happens to the work when a part of the cluster dies?

| Case | GPU | s | n |
|---|---|---|---|
| Program killed | none | 10.0 | 3 |
| Pod deleted | none | 12.0 | 3 |
| Whole node lost | none | 58.6 | 3 |

A lower value is better. The Job controller of Kubernetes makes a failed pod again after a back-off delay that starts at 10 s. (https://kubernetes.io/docs/concepts/workloads/controllers/job/#pod-backoff-failure-policy)

16 pods at a time, one fault in each run, mean over n runs. The value is the time from the fault to the first new pod. Each run ends with all 50 shards. (`faults.json: runs.end_container[0].parallelism, runs.end_container[0].event, runs.end_container[0].first_new_pod_after_s, runs.end_container[0].succeeded`) After a node loss, the job is still open 20 s after the last shard. It is complete 4.8 to 10.8 s after the out-of-service taint on the node. (`node_loss.json: runs[0].event.open_20_s_after_last_shard, runs[0].event.complete_after_taint_s`)

Make it again, from the repository root: `sbatch slurms/pipeline_k8s.sh && sbatch slurms/pipeline_k8s.sh node node node`.

Lesson: [integrations/pipeline_k8s](../../integrations/pipeline_k8s). Chapters: [real2sim2real/13_evaluation.py](../../interactive_math/real2sim2real/13_evaluation.py), [mlsys/05_serving_queues.py](../../interactive_math/mlsys/05_serving_queues.py). Data: [faults.json](../../integrations/pipeline_k8s/results/faults.json), [node_loss.json](../../integrations/pipeline_k8s/results/node_loss.json).

## Deployment

<a id="kubernetes-scale"></a>

### Kubernetes with 64 pods finishes the robot benchmark 39 times as fast as with one

How much time does a cluster save on a robot benchmark?

| Case | GPU | s | n |
|---|---|---|---|
| 1 pod at a time | none | 506 | 1 |
| 4 pods at a time | none | 129 | 3 |
| 16 pods at a time | none | 37.8 | 3 |
| 64 pods at a time | none | 13.0 | 3 |

A lower value is better. With one pod at a time, the 50 shards work for 346 s and the run takes 506 s: about 3.2 s for each pod outside its work. (`runs[0].work_seconds, runs[0].wall_s`) With 64 pods allowed, Kubernetes creates 50 pods: one for each shard. (`runs[7].pods_created`)

Each shard is a part of the OpenArm friction benchmark. (`integrations/pipeline_k8s/worker.py`) 50 shards with 250 episodes. All runs give the same episode outcomes as the reference. (`runs[0].succeeded, runs[0].against_reference.episodes, runs[0].against_reference.same_outcome`) Kubernetes v1.37.4 with 4 worker nodes of 16 processor cores on one machine. Mean over n runs. (`kubernetes, nodes, cpus_per_node, machine.cpu_model, summary[1].runs`)

Make it again, from the repository root: `sbatch slurms/pipeline_k8s.sh`.

Lesson: [integrations/pipeline_k8s](../../integrations/pipeline_k8s). Chapters: [real2sim2real/13_evaluation.py](../../interactive_math/real2sim2real/13_evaluation.py), [learning/04_success_rate_intervals.py](../../interactive_math/learning/04_success_rate_intervals.py). Data: [scale.json](../../integrations/pipeline_k8s/results/scale.json).

## All perception kernels

<a id="perception-kernels"></a>

### The GPU with the fastest memory is also the fastest in 6 of 6 perception kernels

[`bench_perception.py`](bench_perception.py) runs the same kernels on each GPU type. The program bench_perception.py with PyTorch 2.4.1+cu124: seed 0, 60 repeats, float32. (`benchmark, torch, seed, kernels.memory_copy.repeats, dtype`) Each value is the work in one second, as the median over the GPUs of one node. (`kernels.memory_copy.per_second_median_gpu, gpus_measured`)

| Kernel, work in one second | NVIDIA L40S | Tesla V100-PCIE-32GB | NVIDIA A100-PCIE-40GB | NVIDIA H100 NVL | NVIDIA H200 NVL |
|---|---|---|---|---|---|
| `memory_copy`, bytes | 653.99 billion | 820.78 billion | 1.38 trillion | 3.48 trillion | 3.72 trillion |
| `pixel_to_ray`, rays | 5.06 billion | 4.79 billion | 9.14 billion | 16.89 billion | 19.23 billion |
| `pixel_to_ray_matmul`, rays | 7.71 billion | 7.34 billion | 3.85 billion | 19.42 billion | 19.52 billion |
| `project_points`, points | 5.47 billion | 4.40 billion | 6.15 billion | 12.24 billion | 12.64 billion |
| `bilinear_resize`, images | 26,022 | 27,011 | 50,225 | 108,184 | 119,191 |
| `ray_triangle`, ray-triangle tests | 1.95 billion | 2.03 billion | 3.34 billion | 5.94 billion | 6.58 billion |
| `volume_render`, samples | 4.37 billion | 3.47 billion | 5.76 billion | 10.93 billion | 11.35 billion |
| GPUs measured | 4 | 1 | 4 | 2 | 1 |

Both `pixel_to_ray` rows compute the same rays: each differs from the NumPy reference by at most 1.4e-07. (max_abs_difference_to_numpy.pixel_to_ray, max_abs_difference_to_numpy.pixel_to_ray_matmul) On the NVIDIA A100-PCIE-40GB, `pixel_to_ray_matmul` reaches 0.42 times the speed of `pixel_to_ray`. On the other GPU types it is the faster one. The cause is not measured. (kernels.pixel_to_ray.per_second_median_gpu, kernels.pixel_to_ray_matmul.per_second_median_gpu)

To measure one more GPU type, submit the job with its name, from the repository root:

```bash
sbatch --constraint=L40S slurms/perception_bench.sh
python interactive_math/evidence/collect.py
```
