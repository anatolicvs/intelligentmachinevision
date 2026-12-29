# All results

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

Each row answers one question and links to the file or the page behind the answer.
A range such as 88.6 to 95.8 % is a Wilson interval: the true share lies in it with 95 % confidence.
[`tables.py`](../experiments/tables.py) writes this table from the result files. `python3 real2sim2real/experiments/tables.py --check` tests that both agree.

<!-- table:questions -->
| Question | Answer | Numbers |
| --- | --- | --- |
| Does dense depth help the splat? | Yes. The depth error falls from 3.0 to 1.7 % of the distance. PSNR falls a little, from 35.5 to 35.1 dB | [`recon_synthetic.json`](../results/recon_synthetic.json) |
| Does a public photo scan work without phone sensors? | Yes. COLMAP places 24 of 25 photos, and the scene stays still: 5 µm in 5 s | [`public_scan_kitchen.json`](../results/public_scan_kitchen.json) |
| How many photos does a scene need? | Of a real counter, 17. They give a stable scene in 3 of 3 tries, and 9 photos in 1 of 3 | [Your own photos](your_own_photos.md#how-many-photos-does-a-scene-need) |
| Can the G1 walk while its arms move? | Yes. 0 falls in 100 walks of 20 s, and 0 with 0.3 kg in one hand | [`g1_loco.json`](../results/g1_loco.json) |
| Can the G1 walk, grasp, carry and place? | The script succeeds in 200 of 200 (98.1 to 100.0 %) new layouts | [`g1_expert_tabletop_r2s.json`](../results/g1_expert_tabletop_r2s.json) |
| Does friction alone hold the tin? | Yes. With hand friction 0.02 the G1 lifts it in 0 of 20 tries, with 0.05 in 20 of 20 | [`g1_expert_tabletop_r2s.json`](../results/g1_expert_tabletop_r2s.json) |
| How firmly does TidyBot hold it? | Its pads hold 65 to 86 N before the tin slips. The tin weighs 2.5 N | [`tidybot_grip_bench.json`](../results/tidybot_grip_bench.json) |
| Can TidyBot pick and place by a script? | Yes, in 200 of 200 (98.1 to 100.0 %) new layouts | [`tidybot_expert_synthetic.json`](../results/tidybot_expert_synthetic.json) |
| Does the scene load in Isaac Sim 6.2? | Yes. The NuRec picture reaches 23.1 dB against gsplat | [Viewer and Isaac Sim](viewer_and_isaac_sim.md#does-isaac-sim-show-the-same-picture) |
| Can I watch a splat learn? | Yes, in the browser. One picture takes 12 ms during the training | [Viewer and Isaac Sim](viewer_and_isaac_sim.md#watch-a-splat-learn) |
| Can a robot take a candle off a scanned counter and hold it? | By a script: TidyBot in 186 of 200 (88.6 to 95.8 %), the G1 in 87 of 200 (36.8 to 50.4 %) | [Remove and hold](robots.md#remove-and-hold-on-a-scanned-counter-mip-nerf-360) |
| Can pi0.5 learn pick and place from the script? | In part: TidyBot 62 of 400 (12.3 to 19.4 %), G1 142 of 400 (31.0 to 40.3 %). Without training: 0 of 100 | [pi0.5 LoRA policies](robots.md#pi05-lora-policies) |
| Can pi0.5 learn to take the candle? | The G1 in 144 of 400 (31.4 to 40.8 %). TidyBot hardly: 14 of 400 (2.1 to 5.8 %) | [pi0.5 LoRA policies](robots.md#pi05-lora-policies) |
| Does a video network repair a scan with few photos? | ArtiFixer3D does: +1.3 to +1.5 dB on the kitchen and +1.6 to +1.9 dB on the counter | [ArtiFixer](comparisons.md#artifixer-when-a-generative-fixer-helps) |
| Does a soft-body simulator rank policies like the real robot? | Rope: correlation 0.91 (95 % range 0.53 to 0.97) over 6 policies. T-block: correlation 0.98 (95 % range 0.61 to 1.00) over 4 policies | [Soft bodies](../softbody_eval/README.md) |
| Does a preview in a second simulator find better grasps? | Yes. 99 % of the picks succeed, and 72 % without it | [Preview before the motion](robots.md#preview-before-the-motion) |
| What should the robot do after a failed pick? | Look again and plan anew. The same motion saves 17 of 133 failed picks, a recovery skill 91 | [Recovery](../recovery/README.md) |
| Does practice help with slippery fingers? | Yes. At friction 0.1 the script lifts the tin in 32 of 200 tries. Four trained policies lift it in 800 of 800 | [Reinforcement learning](../rl/README.md) |
<!-- end:questions -->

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

<!-- table:gpu_time -->
| GPU | Train the Gaussians | PSNR | GPU busy | Largest kernel | One answer, median | 95th percentile | GPU busy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H200 NVL | 45.7 s | 35.00 dB | 85 % | 36 % | 68.8 ms | 72.1 ms | 61 % |
| H100 NVL | 61.3 s | 34.96 dB | 65 % | 36 % | 78.4 ms | 80.5 ms | 56 % |
| A100-PCIE-40GB | 87.2 s | 35.00 dB | 88 % | 27 % | 116.9 ms | 118.8 ms | 70 % |
| L40S | 74.3 s | 35.02 dB | 64 % | 28 % | 101.6 ms | 104.7 ms | 70 % |
<!-- end:gpu_time -->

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

<!-- table:gpu_kernels -->
| GPU | Backward kernel: compute | Backward kernel: memory | Forward kernel: compute | Forward kernel: memory |
| --- | --- | --- | --- | --- |
| H200 NVL | 59 % | 0.3 % | 45 % | 0.4 % |
| H100 NVL | 58 % | 0.4 % | 45 % | 0.5 % |
| A100-PCIE-40GB | 62 % | 0.4 % | 52 % | 0.6 % |
| L40S | 79 % | 2.5 % | 56 % | 3.6 % |
<!-- end:gpu_kernels -->

"Compute" is the work of the compute units while the kernel runs, in percent of their peak rate (`sm__throughput`).
"Memory" is the traffic of the GPU memory in percent of its peak rate (`gpu__dram_throughput`).
The backward kernel has two calls in each row and the forward kernel three.

Measure it again, from the repository root:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
GPU=H100                                          # the name of a GPU type in your cluster: `sinfo -o "%f"` lists them
POLICY=$IMV_DATA/pi05_tidybot                     # a pi0.5 policy for the TidyBot, from the Hub
CKPT=$POLICY/main_seed0/9999                      # its first seed, after the last training step
pixi global install huggingface_hub    # only once: the command hf
hf download anatolicvs/pi05-r2s-tidybot-tabletop-lora --include "main_seed0/*" --local-dir $POLICY
sbatch --constraint=$GPU --export=ALL,CKPT=$CKPT real2sim2real/slurms/r2s_gpu_profile.sh    # once for each GPU type

# after the jobs
$IMV_DATA/real2sim2real/envs/gsplat/bin/python -m real2sim2real.experiments.gpu_profile              # recordings -> results/gpu_profile.json
python3 real2sim2real/experiments/tables.py                                                          # -> the two tables above
${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python -m integrations.mlflow_tracking.track sync --match gpu_profile    # -> one MLflow run for each job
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
