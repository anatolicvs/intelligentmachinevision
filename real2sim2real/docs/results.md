# All results

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

Each row answers one question and names the file with the numbers.

| Question | Answer from the runs of this folder |
|---|---|
| Does the metric stage find the world? ([theory](../../interactive_math/real2sim2real/04_metric_world.py)) | Synthetic scan: table top at 0.7394 m against 0.74 m, floor tilt 0.01 degrees |
| Does dense LiDAR depth help the splat? ([theory](../../interactive_math/real2sim2real/05_recon_depth_loss.py)) | Depth error 0.0304 to 0.0168 (AbsRel), image quality 35.45 to 35.15 dB (`results/recon_synthetic.json`) |
| Does a public photo scan work without phone sensors? ([theory](../../interactive_math/real2sim2real/21_colmap_sfm.py)) | 24 of 25 photos placed, 0.36 px error; the scene settles with 5 µm drift (`results/public_scan_kitchen.json`) |
| How many photos does a scene need? ([theory](../../interactive_math/real2sim2real/73_photos_to_pick.py)) | Real kitchen counter, `poses.vggt`: 17 photos give a stable scene in 3 of 3 sets. 9 photos do so in 1 of 3. COLMAP gives none (`results/photos_to_pick.json`, see [Your own photos](your_own_photos.md#how-many-photos-does-a-scene-need)) |
| Can the G1 walk while its arms move? ([theory](../../interactive_math/real2sim2real/11_g1_walking.py)) | 0 falls in 100 episodes of 20 s, also with 0.3 kg in one hand. Walking error 0.056 m/s (`results/g1_loco.json`) |
| Can the G1 walk, grasp, carry and place? ([theory](../../interactive_math/real2sim2real/13_evaluation.py)) | The expert wins 50 of 50 recorded and 200 of 200 held-out seeds, 0 falls (`results/g1_expert_tabletop_r2s.json`) |
| Is the G1 grasp friction alone? ([theory](../../interactive_math/real2sim2real/09_friction_grasp.py)) | Hand friction 0.01 or 0.02: the tin never lifts (0 of 20 each). At 0.05 it lifts 20 of 20 (`results/g1_expert_tabletop_r2s.json`) |
| Can a scripted robot pick by friction alone? ([theory](../../interactive_math/real2sim2real/10_no_shortcut_audit.py)) | TidyBot succeeds on 50 of 50 recorded and 200 of 200 held-out seeds (`results/tidybot_expert_synthetic.json`). The pads hold 65 to 86 N; the load is 2.45 N (`results/tidybot_grip_bench.json`) |
| Does the scene load in Isaac Sim 6.2? ([theory](../../interactive_math/real2sim2real/14_splat_to_usd.py)) | On an L40S both splat formats render; NuRec matches gsplat at 23.09 dB PSNR. Under PhysX the bulldozer moves 15 nm in 5 s (`results/isaac_usd_kitchen.json`) |
| Can you watch a splat learn in a browser? ([theory](../../interactive_math/real2sim2real/15_usd_gaussian_schemas.py)) | 3DGRUT trains the garden scene for 4000 steps in a live viser view. A frame takes 12 ms. A second run with a test pass reaches 27.14 dB PSNR (`results/live_3dgrut_garden.json`) |
| Can TidyBot take a candle off a scanned counter and hold it? ([theory](../../interactive_math/real2sim2real/54_friction_hold.py)) | Mip-NeRF 360 counter scene (see [Remove and hold on a scanned counter](robots.md#remove-and-hold-on-a-scanned-counter-mip-nerf-360)). Recorded seeds: 49 of 50. Held-out seeds: 186 of 200, Wilson 95 % 0.886 to 0.958. Pad friction 0.02 holds 0 of 20 (`results/mipnerf360_counter_tidybot.json`) |
| Can the G1 take the same candle off and hold it standing? ([theory](../../interactive_math/real2sim2real/54_friction_hold.py)) | 18 of 50 recorded and 87 of 200 held-out seeds, Wilson 95 % 0.368 to 0.504, 0 falls (`results/mipnerf360_counter_g1.json`) |
| Can pi0.5 learn the tabletop task from the expert episodes? ([theory](../../interactive_math/real2sim2real/64_closed_loop_rollout.py)) | TidyBot LoRA, 4 seeds: 62 of 400 held-out episodes, Wilson 95 % 0.123 to 0.194. G1 LoRA: 142 of 400, Wilson 95 % 0.310 to 0.403. Without training, pi0.5 DROID wins 0 of 100 for each robot (see [pi0.5 LoRA policies](robots.md#pi05-lora-policies)) |
| Can pi0.5 learn remove and hold on the scanned counter? ([theory](../../interactive_math/real2sim2real/64_closed_loop_rollout.py)) | G1 LoRA: 144 of 400, Wilson 95 % 0.314 to 0.408. Its expert wins 87 of 200 held-out seeds. TidyBot LoRA: 14 of 400, 0.021 to 0.058 (see [pi0.5 LoRA policies](robots.md#pi05-lora-policies)) |
| Does a video fixer repair a sparse capture? ([theory](../../interactive_math/real2sim2real/36_artifixer3d_distillation.py)) | ArtiFixer3D raises test PSNR over the 3DGUT base. Eyeful kitchen, 160 photos: +1.29 to +1.48 dB. Mip-NeRF 360 counter, 9 photos: +1.59 to +1.87 dB. The per-view fixer alone can lower PSNR (see [ArtiFixer](comparisons.md#artifixer-when-a-generative-fixer-helps)) |
| Does a soft-body simulator rank policies like the real robot? ([theory](../../interactive_math/real2sim2real/72_sim_real_rank_agreement.py)) | Rope, 6 ACT checkpoints: Pearson r 0.909 against the real counts of the paper, bootstrap 95 % 0.533 to 0.975. T-block, 4 DP checkpoints: 0.982, 0.612 to 0.997 ([`softbody_eval/`](../softbody_eval/README.md)) |
| Does a preview in a second physics engine choose better grasps? | OpenArm pick, 100 held-out seeds, scene from video: 99.0 %. The default plan gets 72 %. The paired gain is 27 points, 95 % 18 to 36. With a wrong pose, mass and friction: 98.3 % against 76 % (`results/openarm_preview_benchmark.json`, see [Preview before the motion](robots.md#preview-before-the-motion)) |
| What does the robot do after a failed pick? | OpenArm, tin moved by 0 to 10 cm. The same motion again saves 17 of 133 failed picks. A recovery skill saves 91 of 133. A look before the first try gives 350 of 360 ([`recovery/`](../recovery/README.md)) |
| Does practice help with a slippery hand? | OpenArm, friction 0.1 instead of 1.0, 200 new places. The script lifts the tin at 32, a planner that knows the friction at 80. Four policies trained in 8,192 copies of the scene lift it at 200 each ([`rl/`](../rl/README.md)) |

## Benchmark protocol

<p align="center">
  <img src="../assets/protocol.png" alt="Four comparisons, one per row: truth plugins against our plugins, measured as volume and position error, with their limits; depth weight 0 against 0.1, measured as PSNR and AbsRel in recon_synthetic.json; pretrained pi0.5 DROID against pi0.5 LoRA, measured as success rate; recorded seeds against held-out seeds, measured as expert success." width="820">
</p>

Read each row from left to right. It shows the reference, what the benchmark compares with it, the measure and the file with the number.

The folder [`benchmarks/omniworld/`](../benchmarks/omniworld/README.md) tests the video path against exact truth on 49 game sequences.
COLMAP finds a good camera path in 33 of 49 scenes. The metric stage finishes 38 of 49: it needs a flat floor or table in view.

A video does not hold the size of a room. The depth network can guess it wrong on close-up scenes.
Give `metric.mono_depth` one measured length to fix the size: `ruler: {frame: 44, a: [112, 365], b: [118, 478], length_m: 0.070}`.
`frame` counts from 1. `a` and `b` are the two ends in pixels.
The plugin `poses.lingbot` finds a good path in 44 of the same 49 scenes.

The folder [`benchmarks/nabla/`](../benchmarks/nabla/README.md) compares MuJoCo C, MuJoCo Warp and NablaEngine on exported scenes.
NablaEngine is about 3 times as fast as MuJoCo Warp on scenes with a few objects. MuJoCo C stays the engine of the testbed.

## Checks

| Check | File | What it finds |
|---|---|---|
| No shortcuts | `core/audit.py` | Welds, tendons, mocap pushers, glue friction, teleports, applied forces and later model edits |
| Isaac Sim export | `tools/isaac_usd_check.py`, run by `real2sim2real/slurms/r2s_isaac_usd.sh` | Both splat formats render at the held-out cameras, and the bodies rest for 5 s |

## What the GPU does

NVIDIA Nsight Systems watched two stages of this folder on four GPU types, three runs on each.
The stage `splat` trains the 3D Gaussians of the synthetic tabletop: 7,000 steps, seed 0 (`experiments/recon_sweep.py`). Then it draws the hidden views.
The stage `policy` asks the pi0.5 LoRA policy `phone_near_1000_seed0` for 30 answers (`experiments/policy_speed.py`).
Each cell is the mean of three runs. `results/gpu_profile.json` holds every value with its smallest and largest run.

| GPU | Train the Gaussians | PSNR | GPU busy | Largest kernel | One answer, median | 95th percentile | GPU busy |
|---|---|---|---|---|---|---|---|
| H200 NVL | 45.7 s | 35.00 dB | 85 % | 36 % | 68.8 ms | 72.1 ms | 61 % |
| H100 NVL | 61.3 s | 34.96 dB | 65 % | 36 % | 78.4 ms | 80.5 ms | 56 % |
| A100 PCIe 40 GB | 87.2 s | 35.00 dB | 88 % | 27 % | 116.9 ms | 118.8 ms | 70 % |
| L40S | 74.3 s | 35.02 dB | 64 % | 28 % | 101.6 ms | 104.7 ms | 70 % |

How to read a column:

| Column | Meaning |
|---|---|
| Train the Gaussians | Time of the 7,000 training steps, as the stage measures it. |
| PSNR | Image quality on the hidden views. The four values agree within 0.07 dB, so each GPU did the same work. |
| GPU busy | Share of the time in which at least one kernel ran on the GPU. In the rest, the GPU waits for the processor, for data or for the next command. For the policy, only the time inside the 30 answers counts. |
| Largest kernel | Share of the busy time in the one kernel with the most time. On each GPU type it is `rasterize_to_pixels_3dgs_bwd_kernel`, the backward pass of the gsplat rasterizer. |
| One answer | Time from the question to the 10 actions. Half of the answers come within the median, 95 of 100 within the 95th percentile. |

The H100 node and the L40S node have the same processor, a Xeon Gold 6442Y. Both show the lowest GPU busy share in training: 65 % and 64 %.
On these two nodes the three training runs also differ most: 58.3 to 65.1 s and 68.8 to 82.2 s.
On the H200 and the A100 node the three runs lie within 0.7 s.

NVIDIA Nsight Compute then read the counters of the GPU in a run of 300 steps. It looked at five calls of the two rasterizer kernels:

| GPU | Backward kernel: compute | Backward kernel: memory | Forward kernel: compute | Forward kernel: memory |
|---|---|---|---|---|
| H200 NVL | 59 % | 0.3 % | 45 % | 0.4 % |
| H100 NVL | 58 % | 0.4 % | 45 % | 0.5 % |
| A100 PCIe 40 GB | 62 % | 0.4 % | 52 % | 0.6 % |
| L40S | 79 % | 2.5 % | 56 % | 3.6 % |

"Compute" is the work of the compute units while the kernel runs, in percent of their peak rate (`sm__throughput`).
"Memory" is the traffic of the GPU memory in percent of its peak rate (`gpu__dram_throughput`).
The backward kernel has two calls in each row and the forward kernel three.

Measure it again, from the repository root:

```bash
# once for each GPU type; CKPT is a checkpoint folder of the table in docs/hub.md
sbatch --constraint=GPU_TYPE --export=ALL,CKPT=CHECKPOINT/STEP real2sim2real/slurms/r2s_gpu_profile.sh
# the table results/gpu_profile.json, and event files for MLflow
$IMV_DATA/real2sim2real/envs/gsplat/bin/python -m real2sim2real.experiments.gpu_profile
# one MLflow run for each job: experiment real2sim2real, run gpu_profile_<GPU>_<job>
${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.track sync --match gpu_profile
```

On one computer with one GPU, `./start profile` runs the stage `splat` and prints the table.

| Where | What |
|---|---|
| `results/gpu_profile/<job>/` | `splat_1.json`, `policy_1.json`: the summary of each run. `*.result.json`: the numbers of the stage itself. `splat_kernel.json`: the kernel table of Nsight Compute. `*_nsight.txt`: the version of Nsight Systems. `machine.json`: GPU, driver, CUDA, PyTorch, gsplat and the commit. |
| `$IMV_DATA/real2sim2real/gpu_profile/<job>/` | The recordings of Nsight Systems (`.nsys-rep`) and Nsight Compute (`.ncu-rep`). Open them with the programs of NVIDIA. |
| `tools/nsight.py` | Makes a summary from a recording. |

Limits: one job on one node for each GPU type. The nodes have different processors, and "GPU busy" depends on the processor.
The installed versions of Nsight Systems differ between the nodes (2024.4.2, 2024.5.1, 2025.6.3).
A V100 gives no numbers: Nsight Systems 2025.6.3 and Nsight Compute cannot read this GPU.
