# Which tool is better? The comparisons

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

The pipeline picks one tool for each job. These runs compare it with the others.
A program writes every table from the result file named below it. [The last section](#from-the-log-to-this-page) shows the commands.

## How to read PSNR and LPIPS

Some photos of a scene stay hidden from the method. After the training, the method draws the scene from the places of these photos.
PSNR says how close a drawn picture comes to the hidden photo. It is one number for one photo:

```python
import numpy as np
from PIL import Image

photo   = np.asarray(Image.open("photo.png").convert("RGB")) / 255    # the hidden photo: height x width x 3, colors from 0 to 1
picture = np.asarray(Image.open("drawn.png").convert("RGB")) / 255    # the scene, drawn from the same place in the same size

error = np.mean((picture - photo) ** 2)    # the mean over all pixels, and over red, green and blue
psnr  = -10 * np.log10(error)              # in dB; higher is better
```

| PSNR of one photo | Typical error of a color value, from 0 to 255 |
|---|---|
| 20 dB | 26 |
| 30 dB | 8 |
| 40 dB | 3 |

A table shows the mean of these numbers over all hidden photos. For 14 hidden photos, that is 14 PSNR values, added and divided by 14.
A mean can hide one bad photo. So the tables with single values also show the worst and the best photo.

LPIPS compares two pictures with a neural network (AlexNet). It notices blur that PSNR misses. 0 means equal, so lower is better.

## Which splat method?

All methods get the same iPhone video with 110 photos. Every eighth photo stays hidden from all of them, which makes 14.

<!-- table:splat_race -->
| Method | Needs | PSNR, mean of 14 photos | Worst photo | Best photo |
| --- | --- | --- | --- | --- |
| 3DGUT + ArtiFixer3D | cameras, more minutes | **34.0 dB** | 31.2 dB | 36.2 dB |
| Splatfacto (nerfstudio) | cameras, minutes | **31.8 dB** | 29.1 dB | 34.9 dB |
| 3DGUT | cameras, minutes | **31.4 dB** | 29.7 dB | 34.0 dB |
| gsplat, our own loop | cameras, a minute | **30.8 dB** | 25.0 dB | 34.2 dB |
| ReCoSplat | cameras | **25.0 dB** | 21.5 dB | 29.2 dB |
| ReMemSplat | cameras, rough depth | **24.4 dB** | 22.1 dB | 25.7 dB |
| Splatfacto, cameras may move | cameras, minutes | **22.9 dB** | 22.2 dB | 23.8 dB |
| TokenGS, tuned on this scene | cameras, rough depth | **22.2 dB** | 19.0 dB | 24.9 dB |
| ReCoSplat, finds the cameras itself | photos, focal length | **19.5 dB** | 18.6 dB | 21.5 dB |
| TokenGS | cameras, rough depth | **17.4 dB** | 15.1 dB | 19.3 dB |
| AnySplat | photos only | **14.6 dB** | 13.8 dB | 15.8 dB |
<!-- end:splat_race -->

Numbers from [`results/splat_race.json`](../results/splat_race.json).

Training on the scene itself wins, and the ArtiFixer3D pass improves 3DGUT further.
3DGUT and our gsplat loop look close in the mean. The worst photo tells them apart: gsplat drops to 25.0 dB, and 3DGUT stays near 30 dB.
[ReCoSplat](../../perception/recosplat/README.md) and [ReMemSplat](../../perception/rememsplat/README.md) need seconds, not minutes. They suit a preview while you still film.
[TokenGS](https://github.com/nv-tlabs/TokenGS) keeps its network frozen and tunes only its notes about this scene. That takes 53 s in total.
Splatfacto comes from [nerfstudio](https://github.com/nerfstudio-project/nerfstudio). It got worse here when it could move the cameras.
This is one video at 224 x 224 pixels, so do not read it as a general ranking.
All rows used an image centre that lies half a pixel off. This holds for the training photos and the hidden photos. I did not measure the effect.

TokenGS also gives the ordinary fit a better start. `recon.gsplat` normally starts from the depth maps of the phone.
The table compares that with Gaussians from TokenGS after five tuning steps. Same photos at 480 x 640, same settings, 14 hidden photos.
The depth error compares the drawn distance with the distance that the phone measured. It is in percent of the measured distance.

<!-- table:tokengs_start -->
| Steps of the fit | PSNR, start from depth maps | PSNR, start from TokenGS | Depth error, depth maps | Depth error, TokenGS | Time, depth maps | Time, TokenGS |
| --- | --- | --- | --- | --- | --- | --- |
| 250 | 17.7 dB | 27.0 dB | 13 % | 30 % | 5 s | 40 s |
| 1,000 | 20.0 dB | 28.6 dB | 10 % | 20 % | 15 s | 53 s |
| 3,000 | 22.7 dB | 29.8 dB | 8 % | 12 % | 45 s | 94 s |
| 7,000 | 23.1 dB | 29.7 dB | 8 % | 10 % | 118 s | 180 s |
<!-- end:tokengs_start -->

Numbers from [`results/tokengs_start.json`](../results/tokengs_start.json).

With TokenGS, 40 s in total give a better picture than 118 s with depth maps alone.
The distances are a different matter. After 250 steps, they are 30 % wrong with TokenGS and 13 % with depth maps.
After 7,000 steps both are close. So a robot scene still needs the long fit.
`real2sim2real/slurms/r2s_tokengs_start.sh` repeats all rows.

## Ray tracing or rasterization?

3DGRUT can do both. 3DGUT rasterizes: it projects each Gaussian onto the image plane. 3DGRT follows a ray from each pixel through the Gaussians.

<!-- table:rays -->
| RTX A6000, 10,000 steps | PSNR, mean of 14 photos | Worst photo | Best photo | Time for one picture | Training |
| --- | --- | --- | --- | --- | --- |
| 3DGUT rasterizes | **30.3 dB** | 28.2 dB | 32.3 dB | 7 ms | 4 min |
| 3DGRT traces rays | **30.2 dB** | 27.3 dB | 32.3 dB | 71 ms | 20 min |
<!-- end:rays -->

Numbers from [`results/rays.json`](../results/rays.json).

The pictures are equally good, so the pipeline trains with 3DGUT. Rays earn their time when light must bend or bounce.
The Playground of 3DGRUT uses them for that: put a glass ball or a mirror into your scan. It needs a GPU with ray-tracing cores.
Drawn again by the render program of 3DGRUT, the 3DGRT checkpoint gives 28.9 dB. I have no explanation for this difference.
These rows used the same shifted image centre as the table of splat methods.

## Does the table stay still in another simulator?

A thing that nobody touches must not move. We load the exported MuJoCo file and wait 5 seconds.

<!-- table:newton_table -->
| Solver of Newton | Orange cutter moved | Banana moved | Purple bottle moved |
| --- | --- | --- | --- |
| MuJoCo Warp, one touch point for each pair | 12.7 mm | 30.7 mm | 3.71 mm |
| MuJoCo Warp, up to four | 0.006 mm | 0.005 mm | 0.005 mm |
| XPBD | 0.278 mm | 0.307 mm | 0.254 mm |
<!-- end:newton_table -->

Numbers from [`results/newton_table.json`](../results/newton_table.json).

Two solvers of [Newton](https://github.com/newton-physics/newton) ran here. For the second row, `enable_multiccd=True` allows up to four touch points for each pair.
One touch point cannot hold a thing, so it creeps, and no error appears. So repeat this test after every change of simulator.
[`experiments/newton_scene.py`](../experiments/newton_scene.py) repeats the test in the environment of Isaac Lab 3.1.

## Which renderer for many worlds?

A policy that learns from pictures needs one picture for each world and step. Isaac Lab 3.1 has a benchmark for that.
It draws a Franka arm in front of a cabinet. The table shows the pictures per second on one RTX A6000, drawing only.

<!-- table:renderers -->
| Worlds, pixels | Newton Warp | OVRTX, full materials |
| --- | --- | --- |
| 256, 128 x 128 | 12,059 | 68,922 |
| 1,024, 128 x 128 | 12,207 | 114,007 |
| 4,096, 128 x 128 | 12,278 | 140,342 |
| 1,024, 256 x 256 | 4,412 | 44,474 |
<!-- end:renderers -->

Numbers from [`results/renderers.json`](../results/renderers.json).

OVRTX uses the ray tracing cores of the GPU. Newton Warp computes each ray in software, so it also runs on a GPU without such cores.
`real2sim2real/slurms/r2s_isaaclab.sh` runs the benchmark, the coffee demo of [isaaclab_demos](https://github.com/isaac-sim/isaaclab_demos) and the foveated camera example.

## Do simple contact shapes help the learner?

Applied Intuition [replaces detailed shapes by a few boxes](https://www.appliedintuition.com/research-blog/primitive-simulation-models-for-contact-rich-rl), trains there, and tests in the detailed world.
We ask the same for a scanned kitchen and PPO: four seeds, one hour each on one H200. The test uses the detailed world.

<!-- table:contact_shapes -->
| Shapes that touch | Steps per second | GB for 65,536 worlds | Tins lifted in its own world, each seed | Tins lifted in the detailed world |
| --- | --- | --- | --- | --- |
| convex parts, all touch | 1.24 million | 56 | not trained here | not trained here |
| convex parts, only the hand touches | 1.58 million | 56 | 81 %, 63 %, 87 %, 82 % | 800 of 800 |
| boxes, cylinders and capsules | 0.85 million | 27 | 0 %, 0 %, 0 %, 0 % | 0 of 800 |
<!-- end:contact_shapes -->

Numbers from [`results/contact_shapes.json`](../results/contact_shapes.json).

Fewer touching parts made this scene faster. Boxes halved the memory, but not the time.
In the box world no seed learned to lift, so this run says nothing about transfer from boxes. Fitted boxes change the fingers, and the grasp depends on them.
`experiments/contact_shapes.py` fits the shapes, and `real2sim2real/slurms/r2s_contact_shapes.sh` runs the test.

## How long does the robot wait for pi0.5?

One robot asks, and one answer holds 10 motions. Nsight Systems shows how much of that time the GPU has no work.

<!-- table:policy_speed -->
| GPU | One answer, median of 100 | GPU without work |
| --- | --- | --- |
| NVIDIA RTX PRO 6000 Blackwell Server Edition | 62 ms | 30 % |
| NVIDIA H100 NVL | 65 ms | 46 % |
| NVIDIA A100 80GB PCIe | 94 ms | 31 % |
| NVIDIA L40S | 100 ms | 30 % |
| NVIDIA RTX A6000 | 145 ms | 22 % |
| Tesla V100-PCIE-32GB | 1090 ms | not measured |
<!-- end:policy_speed -->

Numbers from [`results/policy_speed.json`](../results/policy_speed.json).

A faster GPU alone does not remove the waiting part.
[`results/industry.json`](../results/industry.json) collects throughput, recovery and deployment numbers from other folders of this repository.

## Which learner for trial and error?

Four learners practise the same lift in the scanned kitchen. Each has four seeds and one hour on one H200.
The test uses 200 new places for each seed. "Slippery" lowers the finger friction from 1.0 to 0.05.

<!-- table:rl_bench -->
| Learner | Seeds that lift at the end | Tins lifted | Slippery fingers |
| --- | --- | --- | --- |
| PPO | 4 of 4 | 800 of 800 | 604 of 800 |
| PPO that stops early | 4 of 4 | 800 of 800 | 331 of 800 |
| TD3 | 2 of 4 | 400 of 800 | 72 of 800 |
| SAC | 1 of 4 | 200 of 800 | 0 of 800 |
| Script, no learning |  | 182 of 200 | 188 of 200 |
<!-- end:rl_bench -->

Numbers from [`results/rl_bench.json`](../results/rl_bench.json).

All 16 runs reached at least 94 % at some point of the training. The test takes the last policy, not the best one.
So SAC and TD3 can learn this lift, but most of their runs lost it again. The code is in [`rl_bench/`](../rl_bench/__init__.py).

## Does pi0.5 need better eyes or more lessons?

On the phone table, pi0.5 learns to carry a bottle to its goal. From the normal camera the bottle is only about 8 of 224 pixels wide.
So we tried two other views. One camera zooms in. The other one is sharp in the middle, like an eye ([`foveate.py`](../foveate.py)).
Then we gave the zoomed camera five times more lessons. Each row has four seeds with 100 new layouts each.

<!-- table:student_sight -->
| Camera | Teacher runs | Bottles at the goal | Each seed, of 100 | 95 % range |
| --- | --- | --- | --- | --- |
| normal | 200 | 18 of 400 | 3, 6, 2, 7 | 2.9 to 7.0 % |
| normal, zoomed in | 200 | 30 of 400 | 7, 6, 5, 12 | 5.3 to 10.5 % |
| normal, zoomed in | 1,000 | 63 of 400 | 9, 12, 20, 22 | 12.5 to 19.6 % |
| eye | 200 | 15 of 400 | 0, 3, 5, 7 | 2.3 to 6.1 % |
<!-- end:student_sight -->

Numbers from [`results/student_sight.json`](../results/student_sight.json).

The range is a Wilson interval: with 400 trials, the true share lies in it with 95 % confidence.
The three ranges with 200 teacher runs overlap, so they show no clear winner among the cameras.
The row with 1,000 teacher runs is better, and its range lies above the others. It also trained for 10,000 steps instead of 5,000.
So I cannot say which of the two helped. One seed of the first row has 4,000 steps. The teacher succeeds in 159 of 200 and 790 of 1,000 runs, and only these become lessons. All students stay far below it.

## ArtiFixer: when a generative fixer helps

A splat from few photos looks fine from the training cameras and breaks between them.
ArtiFixer (NVIDIA, SIGGRAPH 2026) is a video diffusion model that repairs the renders of such a splat.
ArtiFixer3D trains a new splat on the repaired views. ArtiFixer3D+ runs the fixer once more on that splat.
The plugins are `recon.3dgrut` and `refine.artifixer`; the benchmark is `experiments/artifixer_bench.py` and `real2sim2real/slurms/artifixer_bench.sh` on four H200 GPUs.

| Scene | Train photos | Test frames | 3DGUT base PSNR |
|---|---|---|---|
| Eyeful Tower kitchen (MIT) | 160, rig cameras 16, 18 to 21 | 318, rig camera 17 | 25.44 dB |
| Mip-NeRF 360 counter (no license stated) | 9, farthest camera centres | 30, every 8th photo | 17.99 dB |

The next table shows the change against this base. For each test frame I subtract: PSNR with the method minus PSNR of the base.
The number is the mean of these differences over all test frames, and over two seeds. `+1.29` means 1.29 dB better than the base.
The brackets show how much the mean depends on the choice of frames. I draw the frames again at random, 2,000 times, and 95 % of the means lie inside.

<!-- table:artifixer -->
| Method | Model | Kitchen PSNR, dB | Kitchen LPIPS | Counter PSNR, dB | Counter LPIPS |
| --- | --- | --- | --- | --- | --- |
| ArtiFixer | 14B | -1.21 [-1.42, -0.98] | -0.068 | +0.87 [+0.42, +1.34] | +0.008 |
| ArtiFixer | 1.3B | +0.46 [+0.35, +0.56] | -0.047 | +0.73 [+0.31, +1.15] | +0.008 |
| ArtiFixer3D | 14B | +1.29 [+1.20, +1.40] | -0.080 | +1.87 [+1.49, +2.27] | -0.012 |
| ArtiFixer3D | 1.3B | +1.48 [+1.37, +1.58] | -0.062 | +1.59 [+1.26, +1.96] | -0.014 |
| ArtiFixer3D+ | 14B | +0.36 [+0.22, +0.50] | -0.117 | +1.38 [+0.87, +1.91] | +0.038 |
| ArtiFixer3D+ | 1.3B | +1.20 [+1.09, +1.30] | -0.083 | +1.33 [+0.88, +1.76] | +0.015 |
<!-- end:artifixer -->

Numbers from [`results/r2s_summary.json`](../results/r2s_summary.json).

The values of each single frame are in [`artifixer_bench_eyeful_kitchen.json`](../results/artifixer_bench_eyeful_kitchen.json) and [`artifixer_bench_mip360_counter.json`](../results/artifixer_bench_mip360_counter.json).

1. The distilled splat (ArtiFixer3D) gains PSNR on both scenes. On the counter its LPIPS change is within noise: both intervals include 0.
2. The per-view fixer of the 14B model lowers PSNR on the kitchen, but it lowers LPIPS too. It paints plausible detail that is not pixel-exact.
3. In PSNR the 1.3B model beats the 14B model on the kitchen and stays within its interval on the counter. In LPIPS the 14B model is better on the kitchen. Its fix stage took 62 to 230 s. The 14B fix stage took 100 to 313 s (`seconds` of the results files, runs with one call).
4. The ArtiFixer weights carry the NVIDIA OneWay Noncommercial License. The license allows sharing under the same terms, for research or evaluation only. The kitchen outputs are in [`artifixer-eyeful-kitchen-outputs`](https://huggingface.co/datasets/anatolicvs/artifixer-eyeful-kitchen-outputs).

## From the log to this page

A number takes three steps, and a program does each of them:

| Step | Program | It writes |
|---|---|---|
| 1. Run | a job in `real2sim2real/slurms/`, for example `r2s_splat_race.sh` | a log and a result file in the output folder of the job |
| 2. Collect | [`tutorial_results.py`](../experiments/tutorial_results.py), and [`r2s_report.py`](../experiments/r2s_report.py) for ArtiFixer | `results/NAME.json` |
| 3. Show | [`tables.py`](../experiments/tables.py) | the tables of this page |

This example repeats the first table. Run it from the root of the repository:

```bash
export IMV_DATA="${IMV_DATA:-$HOME/imv_data}"
SCENE=$IMV_DATA/my_scene            # the scene folder with your video
RACE=$IMV_DATA/my_race              # the job writes its pictures and race.json here
sbatch --export=ALL,SCENE=$SCENE,RACE=$RACE real2sim2real/slurms/r2s_splat_race.sh
python3 -m real2sim2real.experiments.tutorial_results --race $RACE/race.json    # after the job: race.json -> results/splat_race.json
python3 real2sim2real/experiments/tables.py                                     # results/*.json -> the tables of this page
python3 real2sim2real/experiments/tables.py --check                             # prints nothing when every table equals its file
```

The other jobs are `r2s_tokengs.sh`, `r2s_rays.sh`, `r2s_isaaclab.sh`, `r2s_policy_speed.sh`, `r2s_rl_bench.sh` and `artifixer_bench.sh`.
The head of each script lists its variables and its environments. Splatfacto needs `envs/nerfstudio.sh`, TokenGS needs `envs/tokengs.sh`, and Isaac Lab runs in the container `envs/isaaclab.def`.
