# Which tool is better? The comparisons

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

The pipeline picks one tool for each job. These runs compare it with the others.

## Which splat method?

All methods get the same iPhone video. The same 14 photos stay hidden from all of them.

| Method | Needs | PSNR on hidden photos |
|---|---|---|
| 3DGUT + ArtiFixer3D | cameras, more minutes | 34.0 dB |
| Splatfacto (nerfstudio) | cameras, minutes | 31.8 dB |
| 3DGUT | cameras, minutes | 31.4 dB |
| gsplat, our own loop | cameras, a minute | 30.8 dB |
| ReCoSplat | cameras | 25.0 dB |
| ReMemSplat | cameras, rough depth | 24.4 dB |
| Splatfacto, cameras may move | cameras, minutes | 22.9 dB |
| TokenGS, 50 tuning steps on this scene | cameras, rough depth | 22.2 dB |
| ReCoSplat, finds the cameras itself | photos, focal length | 19.5 dB |
| TokenGS | cameras, rough depth | 17.4 dB |
| AnySplat | photos only | 14.6 dB |

Training on the scene itself wins, and the ArtiFixer3D pass adds 2.6 dB to 3DGUT.
[ReCoSplat](../../perception/recosplat/README.md) and [ReMemSplat](../../perception/rememsplat/README.md) need seconds, not minutes. They suit a preview while you still film.
[TokenGS](https://github.com/nv-tlabs/TokenGS) keeps its network frozen and tunes only its notes about this scene. That takes 53 s in total and adds 4.8 dB.
Splatfacto comes from [nerfstudio](https://github.com/nerfstudio-project/nerfstudio). It got worse here when it could move the cameras.
This is one video at 224 x 224 pixels, so do not read it as a general ranking (`results/splat_race.json`).
All rows used an image centre that lies half a pixel off. This holds for the training photos and the hidden photos. The effect is not measured.

TokenGS also gives the ordinary fit a better start. `recon.gsplat` normally starts from the depth maps of the phone.
The table compares that with Gaussians from TokenGS after five tuning steps. Same photos at 480 x 640, same settings, 14 hidden photos.

| Steps of the fit | Start: depth maps | Start: TokenGS |
|---|---|---|
| 250 | 17.7 dB | 27.0 dB |
| 1,000 | 20.0 dB | 28.6 dB |
| 3,000 | 22.7 dB | 29.8 dB |
| 7,000 | 23.2 dB | 29.7 dB |

With TokenGS, 40 s in total give a better picture than 118 s with depth maps alone.
The depth is a different matter. After 250 steps the mean depth error is 0.30 with TokenGS and 0.13 with depth maps.
After 7,000 steps they are close: 0.10 and 0.08. So a robot scene still needs the long fit.
All rows are in [`results/tokengs_start.json`](../results/tokengs_start.json), and `real2sim2real/slurms/r2s_tokengs_start.sh` repeats them.

## Ray tracing or rasterization?

3DGRUT can do both. 3DGUT rasterizes: it projects each Gaussian onto the image plane. 3DGRT follows a ray from each pixel through the Gaussians.

| RTX A6000, 10,000 steps | PSNR on hidden photos | One picture | Training |
|---|---|---|---|
| 3DGUT rasterizes | 30.3 dB | 7 ms | 4 min |
| 3DGRT traces rays | 30.2 dB | 71 ms | 20 min |

The pictures are equally good, so the pipeline trains with 3DGUT. Rays earn their time when light must bend or bounce.
The Playground of 3DGRUT uses them for that: put a glass ball or a mirror into your scan. It needs a GPU with ray-tracing cores.
Drawn again by the render program of 3DGRUT, the 3DGRT checkpoint gives 28.9 dB. We have no explanation for this difference (`results/rays.json`).
These rows used the same shifted image centre as the table of splat methods.

## Does the table stay still in another simulator?

A thing that nobody touches must not move. We load the exported MuJoCo file and wait 5 seconds.

| Simulator | Touch points between two convex parts | Banana moved |
|---|---|---|
| Newton, MuJoCo Warp solver | one (default) | 30.7 mm |
| Newton, MuJoCo Warp solver, `enable_multiccd=True` | up to four | 0.005 mm |
| Newton, XPBD solver | its own contact search | 0.3 mm |

One touch point cannot hold a thing, so it creeps, and no error appears. So repeat this test after every change of simulator, for example to [Newton](https://github.com/newton-physics/newton).
`experiments/newton_scene.py` repeats the test in the environment of Isaac Lab 3.1 (`results/newton_table.json`).

## Which renderer for many worlds?

A policy that learns from pictures needs one picture for each world and step. Isaac Lab 3.1 has a benchmark for that.
It draws a Franka arm in front of a cabinet. The table shows the pictures per second on one RTX A6000, drawing only.

| Worlds, pixels | Newton Warp | OVRTX, full materials |
|---|---|---|
| 256, 128 x 128 | 12,059 | 68,922 |
| 1,024, 128 x 128 | 12,207 | 114,007 |
| 4,096, 128 x 128 | 12,278 | 140,342 |
| 1,024, 256 x 256 | 4,412 | 44,474 |

OVRTX uses the ray tracing cores of the GPU. Newton Warp computes each ray in software, so it also runs on a GPU without such cores.
`real2sim2real/slurms/r2s_isaaclab.sh` runs the benchmark, the coffee demo of [isaaclab_demos](https://github.com/isaac-sim/isaaclab_demos) and the foveated camera example (`results/renderers.json`).

## Do simple contact shapes help the learner?

Applied Intuition [replaces detailed shapes by a few boxes](https://www.appliedintuition.com/research-blog/primitive-simulation-models-for-contact-rich-rl), trains there, and tests in the detailed world.
We ask the same for a scanned kitchen and PPO: four seeds, one hour each on one H200. The test uses the detailed world.

| Shapes that touch | Steps per second | GB for 65,536 worlds | Tins lifted in its own world | Tins lifted in the detailed world |
|---|---|---|---|---|
| All convex parts | 1.24 million | 56 | not trained | not trained |
| Convex parts of the hand only | 1.58 million | 56 | 63 to 87 % | 800 of 800 |
| Boxes, cylinders, capsules | 0.85 million | 27 | 0 % | 0 of 800 |

Fewer touching parts made this scene faster. Boxes halved the memory, but not the time.
In the box world no seed learned to lift, so this run says nothing about transfer from boxes. Fitted boxes change the fingers, and the grasp depends on them.
`experiments/contact_shapes.py` fits the shapes, and `real2sim2real/slurms/r2s_contact_shapes.sh` runs the test (`results/contact_shapes.json`).

## How long does the robot wait for pi0.5?

One robot asks, and one answer holds 10 motions. Nsight Systems shows how much of that time the GPU has no work.

| GPU | One answer | GPU without work |
|---|---|---|
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 62 ms | 30 % |
| NVIDIA H100 NVL | 65 ms | 46 % |
| NVIDIA A100 80GB PCIe | 94 ms | 31 % |
| NVIDIA L40S | 100 ms | 30 % |
| NVIDIA RTX A6000 | 145 ms | 22 % |
| Tesla V100-PCIE-32GB | 1090 ms | not measured |

A faster GPU alone does not remove the waiting part (`results/policy_speed.json`).
`results/industry.json` collects throughput, recovery and deployment numbers from other folders of this repository.

## Which learner for trial and error?

Four learners practise the same lift in the scanned kitchen. Each has four seeds and one hour on one H200.
The test uses 200 new places for each seed. "Slippery" lowers the finger friction from 1.0 to 0.05.

| Learner | Seeds that lift at the end | Tins lifted | Slippery fingers |
|---|---|---|---|
| PPO | 4 of 4 | 800 of 800 | 604 of 800 |
| PPO that stops early | 4 of 4 | 800 of 800 | 331 of 800 |
| TD3 | 2 of 4 | 400 of 800 | 72 of 800 |
| SAC | 1 of 4 | 200 of 800 | 0 of 800 |
| Script, no learning | | 182 of 200 | 188 of 200 |

All 16 runs reached at least 94 % at some point of the training. The test takes the last policy, not the best one.
So SAC and TD3 can learn this lift, but most of their runs lost it again (`results/rl_bench.json`, [`rl_bench/`](../rl_bench/__init__.py)).

## Does pi0.5 need better eyes or more lessons?

On the phone table, pi0.5 learns to carry a bottle to its goal. From the normal camera the bottle is only about 8 of 224 pixels wide.
So we tried two other views. One camera zooms in. The other one is sharp in the middle, like an eye ([`foveate.py`](../foveate.py)).
Then we gave the zoomed camera five times more lessons. Each row has four seeds with 100 new layouts each.

| Camera | Teacher runs | Training steps | Bottles at the goal | 95 % range |
|---|---|---|---|---|
| normal, 60 degrees | 200 | 5,000 | 18 of 400 | 2.9 to 7.0 % |
| like an eye | 200 | 5,000 | 15 of 400 | 2.3 to 6.1 % |
| zoomed, 35 degrees | 200 | 5,000 | 30 of 400 | 5.3 to 10.5 % |
| zoomed, 35 degrees | 1,000 | 10,000 | 63 of 400 | 12.5 to 19.6 % |

The first three ranges overlap, so 200 lessons show no clear winner among the cameras.
The last row is better, and its range lies above the others. It has more lessons and more steps, so we cannot say which of the two helped.
One seed of the first row has 4,000 steps. The teacher succeeds in 159 of 200 and 790 of 1,000 runs, and only these become lessons. All students stay far below it (`results/student_sight.json`).

## Run the comparisons again

`slurms/` holds one script for each table: `r2s_splat_race.sh`, `r2s_tokengs.sh`, `r2s_rays.sh`, `r2s_isaaclab.sh`, `r2s_policy_speed.sh` and `r2s_rl_bench.sh`.
The head of each script lists its variables and its environments. Splatfacto needs `envs/nerfstudio.sh`, TokenGS needs `envs/tokengs.sh`, and Isaac Lab runs in the container `envs/isaaclab.def`.

## ArtiFixer: when a generative fixer helps

A splat from few photos looks fine from the training cameras and breaks between them.
ArtiFixer (NVIDIA, SIGGRAPH 2026) is a video diffusion model that repairs the renders of such a splat.
ArtiFixer3D trains a new splat on the repaired views. ArtiFixer3D+ runs the fixer once more on that splat.
The plugins are `recon.3dgrut` and `refine.artifixer`; the benchmark is `experiments/artifixer_bench.py` and `real2sim2real/slurms/artifixer_bench.sh` (Slurm 26322014, 4 x H200).

| Scene | Train photos | Test frames | 3DGUT base PSNR |
|---|---|---|---|
| Eyeful Tower kitchen (MIT) | 160, rig cameras 16, 18 to 21 | 318, rig camera 17 | 25.44 dB |
| Mip-NeRF 360 counter (no license stated) | 9, farthest camera centres | 30, every 8th photo | 17.99 dB |

Change against the base, mean of seeds 42 and 43, paired by test frame (95 % bootstrap interval over the frames).
Higher PSNR is better; lower LPIPS is better.

| Method | Model | Eyeful PSNR | Eyeful LPIPS | Counter PSNR | Counter LPIPS |
|---|---|---|---|---|---|
| ArtiFixer | 14B | -1.21 [-1.42, -0.98] | -0.068 | +0.87 [+0.42, +1.34] | +0.008 |
| ArtiFixer | 1.3B | +0.46 [+0.35, +0.56] | -0.047 | +0.73 [+0.31, +1.15] | +0.008 |
| ArtiFixer3D | 14B | +1.29 [+1.20, +1.40] | -0.080 | +1.87 [+1.49, +2.27] | -0.012 |
| ArtiFixer3D | 1.3B | +1.48 [+1.37, +1.58] | -0.062 | +1.59 [+1.26, +1.96] | -0.014 |
| ArtiFixer3D+ | 14B | +0.36 [+0.22, +0.50] | -0.117 | +1.38 [+0.87, +1.91] | +0.038 |
| ArtiFixer3D+ | 1.3B | +1.20 [+1.09, +1.30] | -0.083 | +1.33 [+0.88, +1.76] | +0.015 |

Sources: `results/artifixer_bench_eyeful_kitchen.json`, `results/artifixer_bench_mip360_counter.json`, pooled in `results/r2s_summary.json`.

1. The distilled splat (ArtiFixer3D) gains PSNR on both scenes. On the counter its LPIPS change is within noise: both intervals include 0.
2. The per-view fixer of the 14B model lowers PSNR on the kitchen, but it lowers LPIPS too. It paints plausible detail that is not pixel-exact.
3. In PSNR the 1.3B model beats the 14B model on the kitchen and stays within its interval on the counter. In LPIPS the 14B model is better on the kitchen. Its fix stage took 62 to 230 s. The 14B fix stage took 100 to 313 s (`seconds` of the results files, runs with one call).
4. The ArtiFixer weights carry the NVIDIA OneWay Noncommercial License. The license allows sharing under the same terms, for research or evaluation only. The kitchen outputs are in [`artifixer-eyeful-kitchen-outputs`](https://huggingface.co/datasets/anatolicvs/artifixer-eyeful-kitchen-outputs).
