# Real-to-Sim-to-Real testbed: a phone scan to an interactive MuJoCo scene to robot policies

## 1. Overview

This folder turns a scan of a real table into a physics scene, then trains robot policies in that scene.
Each object of the scan becomes a rigid body. It gets a mesh, convex collision parts, a mass and a friction.
A robot then learns pick and place in the scene from an exterior camera and a wrist camera.
The fingers hold an object by contact friction only: no weld, no attach joint, no suction.

You can try it without an installation: the [browser playground](https://huggingface.co/spaces/anatolicvs/real2sim2real-playground) runs three scenes of this folder live.
Section 2.11 tells how it works.

The file names of the scene follow the public Proxima-1 export of SpAItial.
The capture follows their capture bundle layout.
So you can compare a scene of this testbed with a commercial scene, file by file.
All code and all default models are open: Apache-2.0, MIT or BSD.

| Question | Answer from the runs of this folder |
|---|---|
| Does the metric stage find the world? ([theory](../interactive_math/real2sim2real/04_metric_world.py)) | Synthetic scan: table top at 0.7394 m against 0.74 m, floor tilt 0.01 degrees (`tests/test_pipeline_synthetic.py`) |
| Does dense LiDAR depth help the splat? ([theory](../interactive_math/real2sim2real/05_recon_depth_loss.py)) | Depth error 0.0304 to 0.0168 (AbsRel), image quality 35.45 to 35.15 dB (`results/recon_synthetic.json`, job 26304476) |
| Does a public photo scan work without phone sensors? ([theory](../interactive_math/real2sim2real/21_colmap_sfm.py)) | 24 of 25 photos placed, 0.36 px error; the scene settles with 5 µm drift (`results/public_scan_kitchen.json`, job 26304605) |
| Can the G1 walk while its arms move? ([theory](../interactive_math/real2sim2real/11_g1_walking.py)) | 0 falls in 100 episodes of 20 s, also with 0.3 kg in one hand. Walking error 0.056 m/s (`results/g1_loco.json`, job 26304643) |
| Can the G1 walk, grasp, carry and place? ([theory](../interactive_math/real2sim2real/13_evaluation.py)) | The expert wins 50 of 50 recorded and 200 of 200 held-out seeds, 0 falls (`results/g1_expert_tabletop_r2s.json`) |
| Is the G1 grasp friction alone? ([theory](../interactive_math/real2sim2real/09_friction_grasp.py)) | Hand friction 0.01 or 0.02: the tin never lifts (0 of 20 each). At 0.05 it lifts 20 of 20 (`results/g1_expert_tabletop_r2s.json`) |
| Can a scripted robot pick by friction alone? ([theory](../interactive_math/real2sim2real/10_no_shortcut_audit.py)) | TidyBot succeeds on 50 of 50 recorded and 200 of 200 held-out seeds (`results/tidybot_expert_synthetic.json`). The pads hold 64 to 85 N; the load is 2.45 N (`results/tidybot_grip_bench.json`) |
| Does the scene load in Isaac Sim 6.2? ([theory](../interactive_math/real2sim2real/14_splat_to_usd.py)) | On an L40S both splat formats render; NuRec matches gsplat at 23.09 dB PSNR. Under PhysX the bulldozer moves 15 nm in 5 s (`results/isaac_usd_kitchen.json`, job 26317699) |
| Can you watch a splat learn in a browser? ([theory](../interactive_math/real2sim2real/15_usd_gaussian_schemas.py)) | 3DGRUT trains the garden scene for 4000 steps in a live viser view. A frame takes 12 ms; test PSNR 27.14 dB (`results/live_3dgrut_garden.json`) |
| Can TidyBot take a candle off a scanned counter and hold it? ([theory](../interactive_math/real2sim2real/54_friction_hold.py)) | Mip-NeRF 360 counter scene (section 2.7). Recorded seeds: 49 of 50. Held-out seeds: 186 of 200, Wilson 95 % 0.886 to 0.958. Pad friction 0.02 holds 0 of 20 (`results/mipnerf360_counter_tidybot.json`) |
| Can the G1 take the same candle off and hold it standing? ([theory](../interactive_math/real2sim2real/54_friction_hold.py)) | 18 of 50 recorded and 87 of 200 held-out seeds, Wilson 95 % 0.368 to 0.504, 0 falls (`results/mipnerf360_counter_g1.json`) |
| Can pi0.5 learn the tabletop task from the expert episodes? ([theory](../interactive_math/real2sim2real/64_closed_loop_rollout.py)) | TidyBot LoRA, 4 seeds: 62 of 400 held-out episodes, Wilson 95 % 0.123 to 0.194. G1 LoRA: 142 of 400, Wilson 95 % 0.310 to 0.403. Without training, pi0.5 DROID wins 0 of 100 for each robot (section 2.8) |
| Can pi0.5 learn remove and hold on the scanned counter? ([theory](../interactive_math/real2sim2real/64_closed_loop_rollout.py)) | G1 LoRA: 144 of 400, Wilson 95 % 0.314 to 0.408, near its expert. TidyBot LoRA: 14 of 400, 0.021 to 0.058 (section 2.8) |
| Does a video fixer repair a sparse capture? ([theory](../interactive_math/real2sim2real/36_artifixer3d_distillation.py)) | ArtiFixer3D raises test PSNR over the 3DGUT base. Eyeful kitchen, 160 photos: +1.29 to +1.48 dB. Mip-NeRF 360 counter, 9 photos: +1.59 to +1.87 dB. The per-view fixer alone can lower PSNR (section 2.9) |
| Does a soft-body simulator rank policies like the real robot? ([theory](../interactive_math/real2sim2real/72_sim_real_rank_agreement.py)) | Rope, 6 ACT checkpoints: Pearson r 0.909 against the real counts of the paper, bootstrap 95 % 0.533 to 0.975. T-block, 4 DP checkpoints: 0.982, 0.612 to 0.997 ([`softbody_eval/`](softbody_eval/README.md), job 26327037) |
| Does a preview in a second physics engine choose better grasps? | OpenArm pick, 100 held-out seeds, scene from video: 99.0 %. The default plan gets 72 %. The paired gain is 27 points, 95 % 18 to 36. With a wrong pose, mass and friction: 98.3 % against 76 % (`results/openarm_preview_benchmark.json`, section 2.12) |

<p align="center">
  <img src="assets/chain.png" alt="The real2sim2real chain as tiles. Middle row, real to sim: capture, poses, metric, segment, assets, physics. Bottom row, from right to left: curate and export (scene files), then robot, demos, train and eval (sim to policy). Top row: a branch from metric to recon, refine and an Isaac USD export (appearance)." width="920">
</p>

Start at the camera tile and follow the arrows. The middle row builds the scene; the bottom row runs from right to left. The top row branches off for the appearance; refine is optional.

## 2. Core Architecture

### 2.1 Terms

| Term | Meaning |
|---|---|
| scene | One folder with `manifest.json` and one subfolder for each stage (`core/bundle.py`) |
| stage | One step of the chain: capture, poses, metric, recon, segment, assets, physics, curate, export, robot, demos, train, eval |
| plugin | One tool for one stage: a function `run(scene, out, params) -> dict` (`plugins.yaml`) |
| environment | One Python environment for a group of plugins (`envs.yaml`); the dispatcher starts a worker in it |
| shortcut | Any way to move an object other than contact forces: weld, connect, mocap, applied force, teleport, friction above 2 |

### 2.2 Scene folder

<p align="center">
  <img src="assets/scene_folder.png" alt="The scene folder as tiles: capture, poses, metric, assets and physics folders in the top row; curate and the four export outputs in the bottom row. Under each tile: our file in gray, the Proxima-1 file with the same content in blue." width="920">
</p>

Each tile is one folder of the scene. The gray line names our file; the blue line names the Proxima-1 file with the same content.

| Path | Content | Same name in the Proxima-1 export |
|---|---|---|
| `capture/images/Image_NNNNNN.jpg` | Frames, 1-indexed, no gaps | capture bundle |
| `capture/cameras/per_frame_intrinsics.json` | `fx_px`, `fy_px`, `cx_px`, `cy_px` per frame | capture bundle |
| `capture/cameras/camera_trajectory.json` | `camera_from_world`, OpenCV axes, metres, +Y up | capture bundle |
| `metric/<plugin>/metric_transform.json` | Similarity into the testbed world, scale source, supports | `input_alignment` of `cameras.json` |
| `assets/<plugin>/instances.json` | Objects with mesh, convex parts, pose | `instances.json` |
| `physics/<plugin>/objects_properties.json` | Material, mass, friction | `objects_properties.json` |
| `curate/<plugin>/sim_curation.json` | Movable, Support, Fixed, Excluded; target or distractor | `sim_curation.json` |
| `export/<plugin>/simulation_mujoco/scene.xml` | Free joints, convex parts, elliptic cones | `simulation_mujoco/scene.xml` |
| `export/<plugin>/simulation_urdf/scene_layout.json` | One URDF per object and the layout | `simulation_urdf/scene_layout.json` |
| `export/<plugin>/sim_report.json` | Start penetration, drift and turn after 5 s | `sim_report.json` |
| `export/export.isaac_usd/simulation_isaac_usd/scene.usda` | USD stage in metres, +Z up: splat, rigid bodies, held-out cameras | `simulation_isaac_usd.zip` |

### 2.3 Plugins

<p align="center">
  <img src="assets/run_architecture.png" alt="How a plugin runs: plugins.yaml and envs.yaml feed the registry, the registry feeds the dispatcher, the dispatcher starts the plugin in the core environment or as a worker in the gsplat, seg or artifixer environment (the last one in a container), and the plugin writes into the scene folder." width="920">
</p>

Read from left to right: the dispatcher picks the Python environment of the plugin; only the dispatcher writes `manifest.json`.

| Stage | Plugins | Environment |
|---|---|---|
| capture | `capture.synthetic`, `capture.bundle`, `capture.polycam`, `capture.images` | core |
| poses | `poses.arkit` (core), `poses.colmap` (pycolmap), `poses.lingbot`: network poses, then a checked refinement; `poses.colmap_model`: the shipped COLMAP model of a public scan | core, gsplat, lingbot |
| metric | `metric.gravity_floor` (ARKit + LiDAR), `metric.mono_depth` (Depth Anything 3 metric) | core, gsplat |
| recon | `recon.gsplat`: fixed poses, LiDAR start, dense depth loss, every 8th frame held out; `recon.splat_depth`: the splat depth in every view | gsplat |
| segment | `segment.florence_sam2`: text label to box to mask; `segment.truth` | seg, core |
| assets | `assets.hull`: carved points, support prism, convex hull; `assets.hull_visible`: occlusion-aware carving for cluttered scenes; `assets.r2s2r`: scanned products; `assets.truth` | core |
| physics | `physics.table`, `physics.r2s2r`, `physics.truth` | core |
| curate | `curate.geometric`, `curate.r2s2r`, `curate.truth` | core |
| export | `export.mujoco_urdf`; `export.isaac_usd`: splat as NuRec and ParticleField USD, rigid bodies, cameras (section 5.4) | core |
| qualify | `qualify.r2s2r`: drop, grip and settle tests before a robot may use the scene ([lessons of InSpatio-R2S2R](r2s2r/README.md)) | core |
| robot, demos | `robot.tidybot`, `demos.tidybot_expert`, `robot.g1`, `demos.g1_expert`, `robot.openarm`, `demos.openarm_pick` ([OpenArm from a phone video](openarm/README.md)) | core |
| demos | `demos.tidybot_relook`: physics once, then the same motion under many looks ([same lesson](r2s2r/README.md)) | core |
| demos | `demos.openarm_preview` (section 2.12) | mmp |

The `truth` plugins read the exact answer of a synthetic scene. They give the upper bound of each comparison.

### 2.4 No shortcuts

<p align="center">
  <img src="assets/robot_stack.png" alt="The robot stack: the G1 policy sends a walking command to the learned walking policy, which sets 15 leg and waist targets, and sends 28 arm and hand targets; the TidyBot policy sends base and arm targets through a servo ramp. Both paths end in GuardedSim and then the MuJoCo step." width="920">
</p>

Follow each robot from its policy tile to the dark GuardedSim tile: every physics step of both robots passes it.

`core/audit.py` checks each model and guards each step:

| Check | Where |
|---|---|
| No weld or connect constraint touches an object | `audit_model` |
| No object is a mocap body or has gravity compensation | `audit_model` |
| No actuator drives an object joint; no adhesion actuator | `audit_model` |
| No sliding friction above 2.0 on any geom or contact pair | `audit_model` |
| Object state changes only inside `mj_step`; no force on an object | `GuardedSim.step` |

The rules follow the build playbook of NVlabs/Recova. A test injects each shortcut and checks that the audit finds it.

### 2.5 G1 walking controller

The G1 policy of the mission sends a walking command and arm and finger targets.
A learned controller turns the walking command into leg and waist targets (`robots/g1_loco/`).

| Item | Value |
|---|---|
| Model | `unitree_g1/g1_with_hands.xml` of MuJoCo Menagerie, changed in code through MjSpec |
| Observation | 89 numbers: body velocity, gyro, gravity, command, leg and waist joints, arm joints, last action, gait phase |
| Action | 15 targets: 12 leg joints and 3 waist joints, 50 Hz |
| Training | PPO of MuJoCo Playground, 600 million steps, arms and fingers follow random targets, random hand load 0 to 0.5 kg |
| Command range | Forward -0.5 to 0.8 m/s, sideways 0.3 m/s, turn 0.8 rad/s, 20 % standing |
| Result | 4 seeds, 0 falls each; selected seed: walking error 0.056 m/s, turn error 0.027 rad/s (`results/g1_loco.json`) |
| Pushes | 12 directions, 1.0 to 3.5 m/s, 2,880 pushes for each seed while walking. The selected seed 3 survives 71 %, seed 2 survives 77 % (`robots/g1_loco/push_test.py`, `results/g1_loco_push.json`; [how to choose a seed](../interactive_math/learning/06_choosing_a_policy.py)) |
| Pushes with a force | 0.05 s on the torso, 12 directions, 5 moments of the gait cycle, arms still. Strongest push before a fall while walking: 568, 581, 628 and 571 N for seeds 0 to 3. While standing: 652, 633, 642 and 642 N (`results/g1_loco_push_force.json`) |

The evaluation runs the same model in CPU MuJoCo without pushes or noise. It makes no claim about a real robot.

### 2.6 Benchmark protocol

<p align="center">
  <img src="assets/protocol.png" alt="Four comparisons, one per row: truth plugins against our plugins, measured as shape and mass error in the tests; depth weight 0 against 0.1, measured as PSNR and AbsRel in recon_synthetic.json; pretrained pi0.5 DROID against pi0.5 LoRA, measured as success rate; recorded seeds against held-out seeds, measured as expert success." width="820">
</p>

Read each row from left to right. It shows the reference, what the benchmark compares with it, the measure and the file with the number.

The folder [`benchmarks/omniworld/`](benchmarks/omniworld/README.md) tests the video path against exact truth on 49 game sequences.
COLMAP finds a good camera path in 33 of 49 scenes. The metric stage finishes 38 of 49: it needs a flat floor or table in view.
The plugin `poses.lingbot` finds a good path in 44 of the same 49 scenes.

The folder [`benchmarks/nabla/`](benchmarks/nabla/README.md) compares MuJoCo C, MuJoCo Warp and NablaEngine on exported scenes.
NablaEngine is about 3 times as fast as MuJoCo Warp on scenes with a few objects. MuJoCo C stays the engine of the testbed.

### 2.7 Remove and hold on a scanned counter (Mip-NeRF 360)

<p align="center">
  <img src="assets/mipnerf360_hold.png" alt="The remove-and-hold scenario as tiles: the shipped COLMAP model of the Mip-NeRF 360 counter photos, metric depth, the splat and its depth, Florence-2 and SAM 2.1 masks, occlusion-aware hulls, physics and the MuJoCo export, then the TidyBot branch and the G1 branch with the hold check." width="920">
</p>

Read from left to right: the top row builds the scene from public photos; the bottom row runs each robot.

The task: take the white candle off the kitchen counter and hold it in the air.
A plain pick and place ends with the object on a table. Here the hand alone must carry it, by friction.
The scene comes from the 240 photos of the Mip-NeRF 360 scene `counter` (Barron et al., CVPR 2022).
Its page states no license. So the photos, splat, meshes, demonstrations and trained weights stay out of git and off the Hub. The results files hold numbers only.

| Rule of a success | Value | Reason |
|---|---|---|
| Lifted | Object bottom 0.10 m above the counter top | More than three times the 3 cm that the experts call "lifted" |
| Free | No contact except the hand | Rules out a hidden second support, such as the robot base |
| Two sides | The hand touches the object from two sides | One finger alone cannot hold by friction |
| Removed | Outside the counter top, or carried 0.15 m | Off its support, not only above it |
| Held | 3.0 s in a row, slip below 10 mm | A dropped candle falls 0.10 m in 0.14 s |

| Robot | Scripted expert, held-out seeds | Friction test |
|---|---|---|
| TidyBot | 186 of 200, Wilson 95 % 0.886 to 0.958 | Pad friction 0.02: 0 of 20 |
| G1 | 87 of 200, Wilson 95 % 0.368 to 0.504, 0 falls; most failures are in-hand slip above 10 mm | Hand friction 0.02: 0 of 20 |

Sources: `results/mipnerf360_counter_tidybot.json`, `results/mipnerf360_counter_g1.json`, `results/mipnerf360_counter_scene.json`.
The code is `experiments/mipnerf360_hold.py` (stages `prepare`, `feasibility`, `robot`, `expert`) and `robots/hold.py` (the success rules).
Section 2.8 trains pi0.5 on the expert episodes of this scene.

### 2.8 pi0.5 LoRA policies

Each run trains 4 LoRA seeds of `pi05_base` on the successful expert episodes of one scene. Each seed then runs 100 held-out episodes (seeds 1000 to 1099) in closed loop under `GuardedSim`.
The baseline is `pi05_droid` without training.

| Robot, scene, task | Training data | Successes of seeds 0, 1, 2, 3 (of 100 each) | All seeds, Wilson 95 % | pi0.5 DROID |
|---|---|---|---|---|
| TidyBot, tabletop, pick and place | Expert episodes, 10,000 steps | 5, 18, 29, 10 | 62 of 400, 0.123 to 0.194 | 0 of 100 |
| G1, tabletop, pick and place | Expert episodes, 10,000 steps | 20, 53, 35, 34 | 142 of 400, 0.310 to 0.403 | 0 of 100 |
| TidyBot, counter, remove and hold | 283 episodes, 43,018 frames, 8,000 steps | 0, 2, 6, 6 | 14 of 400, 0.021 to 0.058 | 0 of 100 |
| G1, counter, remove and hold | 148 episodes, 28,173 frames, 8,000 steps | 20, 63, 23, 38 | 144 of 400, 0.314 to 0.408 | 0 of 100 |

Sources: `results/pi05_<robot>_<tag>_seed<s>.json`, `results/pi05_droid_<robot>_<tag>.json`, Slurm jobs 26318537, 26318539, 26326798, 26322020 and 26322022.
`experiments/r2s_report.py` pools the seeds into `results/r2s_summary.json` (tests: `tests/test_r2s_report.py`).

1. The training seed matters as much as the method. The G1 hold seeds range from 20 to 63 of 100.
   So the table gives every seed. The pooled Wilson interval treats all 400 episodes as independent and is too narrow for a new seed.
2. The G1 hold policy reaches 0.36, close to its expert (148 of 400 recorded episodes, 0.37). It learned from the successes only.
3. The TidyBot hold policy stays at 0.035, far below its expert (283 of 300 recorded episodes, 0.94). In 385 of its 400 episodes the candle never lifts (`lifted` in the result rows).
4. pi0.5 DROID never succeeds without training. The DROID data has another robot, other cameras and another action space.

### 2.9 ArtiFixer: when a generative fixer helps

A splat from few photos looks fine from the training cameras and breaks between them.
ArtiFixer (NVIDIA, SIGGRAPH 2026) is a video diffusion model that repairs the renders of such a splat.
ArtiFixer3D trains a new splat on the repaired views. ArtiFixer3D+ runs the fixer once more on that splat.
The plugins are `recon.3dgrut` and `refine.artifixer`; the benchmark is `experiments/artifixer_bench.py` and `slurms/artifixer_bench.sh` (Slurm 26322014, 4 x H200).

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
3. The 1.3B model beats the 14B model on the kitchen and stays within its interval on the counter. Its fix stage took 38 to 230 s. The 14B fix stage took 100 to 313 s (`seconds` of the results files).
4. The ArtiFixer weights carry the NVIDIA OneWay Noncommercial License. The license allows sharing under the same terms, for research or evaluation only. The kitchen outputs are in [`artifixer-eyeful-kitchen-outputs`](https://huggingface.co/datasets/anatolicvs/artifixer-eyeful-kitchen-outputs/tree/c52f0daead80dea14a3c81070e328f7955c68a0f).

### 2.10 Weights and data on the Hub

The trained weights and the recorded demonstrations of this testbed are public on Hugging Face.
Each link below points to one fixed Hub commit. Each repository holds a `backup.json` with the size and SHA-256 of every file.

| Repository | Content | Pinned commit |
|---|---|---|
| [`pi05-r2s-tidybot-tabletop-lora`](https://huggingface.co/anatolicvs/pi05-r2s-tidybot-tabletop-lora/tree/1c45abd1a46ea264e56803cbe6e973e358bdc952) | pi0.5 LoRA, TidyBot tabletop, 4 seeds, step 9999 (section 2.8) | `1c45abd` |
| [`pi05-r2s-g1-tabletop-lora`](https://huggingface.co/anatolicvs/pi05-r2s-g1-tabletop-lora/tree/89f676b81f89e3b1e0a8f99a5b3fd18b38171606) | pi0.5 LoRA, G1 tabletop, 4 seeds, step 9999 (section 2.8) | `89f676b` |
| [`r2s-tidybot-tabletop-demos`](https://huggingface.co/datasets/anatolicvs/r2s-tidybot-tabletop-demos/tree/1d207c077f535b83712dee110995d44da0a44343) | 390 expert episodes, LeRobot v2.1 | `1d207c0` |
| [`r2s-g1-tabletop-demos`](https://huggingface.co/datasets/anatolicvs/r2s-g1-tabletop-demos/tree/eb1bd0cc9a603c306b1f4d4268c0d97fdbbb7522) | 300 expert episodes, LeRobot v2.1 | `eb1bd0c` |
| [`g1-dex3-walking-policy`](https://huggingface.co/anatolicvs/g1-dex3-walking-policy/tree/e3d30c484575912fe974dca29aaad36ace7087ed) | G1 walking controller as ONNX (section 2.5) | `e3d30c4` |
| [`eyeful-kitchen-sparse160-3dgut`](https://huggingface.co/anatolicvs/eyeful-kitchen-sparse160-3dgut/tree/c428c9df63f7fda23892001bb02ac76694ec8a21) | 3DGUT base splat of the Eyeful kitchen (section 2.9) | `c428c9d` |
| [`eyeful-kitchen-sparse160-colmap`](https://huggingface.co/datasets/anatolicvs/eyeful-kitchen-sparse160-colmap/tree/417670a0a8ae7ab2c504a93df202af7086bf9722) | Its 478 photos and the COLMAP model | `417670a` |
| [`artifixer-eyeful-kitchen-outputs`](https://huggingface.co/datasets/anatolicvs/artifixer-eyeful-kitchen-outputs/tree/c52f0daead80dea14a3c81070e328f7955c68a0f) | Repaired views and splats of the kitchen (section 2.9), research or evaluation only | `c52f0da` |
| [`r2s-tabletop-scene`](https://huggingface.co/datasets/anatolicvs/r2s-tabletop-scene/tree/5e4ab247f08053b035508f831563053f81f79216) | The full tabletop scene with both robots | `5e4ab24` |

Fetch one seed at the pinned commit, then check each file against `backup.json`:

```bash
hf download anatolicvs/pi05-r2s-g1-tabletop-lora --revision 89f676b81f89e3b1e0a8f99a5b3fd18b38171606 \
  --include "main_seed1/*" --include backup.json --local-dir pi05_r2s_g1_lora
pixi run --frozen -e publish python tools/hf_backup.py verify pi05_r2s_g1_lora --partial
```

The last line prints the number of checked files and `0 problems`. Without `--include`, drop `--partial`.
The pi0.5 weights derive from Gemma, so the Gemma Terms of Use apply. Each repository holds the terms and the notice.
The Mip-NeRF 360 scenes, and everything made from them, stay off the Hub (section 2.7).

### 2.11 Browser playground

The [playground](https://huggingface.co/spaces/anatolicvs/real2sim2real-playground) is a static page. It has no server.
The visitor picks a robot, a layout and a finger friction. MuJoCo WebAssembly then computes the episode in the browser.

| File | Task |
|---|---|
| `space/runner.py` | Names the three scenes and runs one scripted episode |
| `space/web_data.py` | Packs a scene: physics model, display meshes, motor commands of 30 layouts, success rule |
| `space/web/sim.js` | Runs the physics and applies the success rule in the browser |
| `space/build.py` | Builds the page, checks it for internal data and pushes it |
| `space/playground.sh` | The same steps by hand, with one command each |
| `space/benchmark.py` | Measures the success rate of the TidyBot scene for each friction |

The script plans each layout with the object poses. So the page replays its motor commands and does not plan again.
In the exact OpenArm scene, WebAssembly gives the outcome of native MuJoCo in every tested layout (`tests/test_space.py`).
In the scene from the video it also agrees in all 30 layouts of the page. The arm lifts the tin in 20 of them. In the other 10 the tin is out of reach.

| Finger friction of the TidyBot | Successes, layouts from seed 1000 | Wilson 95 % |
|---|---|---|
| 0.7 (its own) | 189 of 200 | 0.904 to 0.969 |
| 0.2 | 46 of 50 | 0.812 to 0.968 |
| 0.05 | 47 of 50 | 0.838 to 0.979 |
| 0.02 | 0 of 50 | 0.000 to 0.071 |

Source: `results/space_tidybot.json`. This table has the scanned objects, so it is harder than the table of `results/tidybot_expert_synthetic.json`.

#### Update the page by hand

`space/playground.sh` has one short command for each step. It needs pixi and no GPU. Without a command it prints this list.

```bash
real2sim2real/space/playground.sh setup      # once: a small Python environment
real2sim2real/space/playground.sh build      # download the scenes and pack the page, about 2 minutes
real2sim2real/space/playground.sh test       # expected: 7 passed (the browser test needs node)
real2sim2real/space/playground.sh look       # open http://localhost:8000 and run each scene once
export HF_TOKEN=...                          # a Hugging Face token with write access
real2sim2real/space/playground.sh publish    # shows the target and asks before the upload
real2sim2real/space/playground.sh status     # what is online now
```

To publish to your own Space, put its name before the command: `SPACE=name/my-space`.
To undo an update, open the Space, then Files, then History, and restore the earlier commit.

If you have a new scene from the video, do these steps before `build`:

1. Run `tools/submit.sh slurms/r2s_openarm.sh`. It makes the scene on one GPU in about 5 minutes.
2. Run `playground.sh scene RUN_FOLDER`. It tests 50 picks and copies the scene to the release folder. The old scene stays beside it.
3. Write the new numbers into the text of the dataset entry (`$IMV_DATA/hf_backup/items.toml`).
4. Run `playground.sh dataset`. It checks the licenses and private data, asks, and uploads.
5. Run `playground.sh pin REVISION` with the dataset revision that `status` prints.

### 2.12 Preview before the motion

The plugin `demos.openarm_preview` simulates a grasp many times before the arm moves.
The idea comes from the Metamorphysics paper ([arXiv 2612.29337](https://arxiv.org/abs/2612.29337), section III-C).

1. The plugin lists every approach that the arm reaches: turn, tilt and grasp height.
2. It copies the hand, the table and the objects into Metamorphysics, eight times for each approach.
3. Each copy gets its own error in pose, friction and mass.
4. The approach with the best success rate wins. A tie goes to the approach that moves the neighbours least.
5. MuJoCo executes this approach once, under GuardedSim.

| Planner, 100 held-out seeds each | Scene from video | Same, perturbed | True scene | Same, perturbed |
|---|---|---|---|---|
| Default plan (`demos.openarm_pick`) | 72 % | 76 % | 80 % | 80 % |
| First approach of the longer list | 77 % | 83 % | 100 % | 100 % |
| Preview in Metamorphysics | 99.0 % | 98.3 % | 100 % | 100 % |

"Scene from video" comes from an earlier version of the test room.
"Perturbed" gives the planner a wrong pose, with a standard deviation of 5 mm and 0.05 rad. It also changes mass and friction by up to 30 %.
In the true scene the longer list alone gives the gain. In the scene from video the preview adds 22 and 15 points to it.
One pick needs about 104 core seconds of preview, so it fits a choice before the motion.
Both engines are simulators and share the scanned shapes. The test shows a better choice in simulation, not on a real arm.

```bash
bash real2sim2real/envs/mmp.sh
source tools/env.sh
export R2S_ROOT=${R2S_ROOT:-$IMV_DATA/real2sim2real}
OUT=$R2S_ROOT/openarm_preview
$R2S_ROOT/envs/mmp/bin/python -m real2sim2real.openarm.preview_benchmark run --root $R2S_ROOT/openarm_release --out $OUT --seeds 100 200
$R2S_ROOT/envs/mmp/bin/python -m real2sim2real.openarm.preview_benchmark report --out $OUT
```

## 3. Prerequisites

| Item | Value |
|---|---|
| Machine | Linux x86_64; a GPU with compute capability 7.0 or newer for recon, segment, metric.mono_depth and training |
| Tools | `pixi` and `git`; the scripts call `pixi exec uv` |
| Data folder | `$IMV_DATA` (default `~/imv_data`); environments go to `$IMV_DATA/real2sim2real/envs/` |
| Submodules | `third_party/spz`, `third_party/openpi`, `third_party/mujoco_menagerie`, `third_party/vggt` (public scan) |
| openpi | The environment of `slurms/openpi_finetune.sh` with the `pi05_base` and `pi05_droid` checkpoints |
| Viewer and Isaac Sim | `real2sim2real/envs/viewer.sh` (viser, gsplat); the Isaac Sim 6.2 image for `slurms/r2s_isaac_usd.sh` |

## 4. Quickstart

Run each block from the repository root.

1. Build the core environment.

```bash
bash real2sim2real/envs/core.sh
```

2. Run the tests.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl "$IMV_DATA/real2sim2real/envs/core/bin/python" -m pytest real2sim2real/tests -q
```

3. Build a synthetic scene and export it.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl "$IMV_DATA/real2sim2real/envs/core/bin/python" -c "
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
b = SceneBundle('$IMV_DATA/real2sim2real/scenes/quickstart').create()
for p in ['capture.synthetic', 'poses.arkit', 'metric.gravity_floor', 'segment.truth', 'assets.hull',
          'physics.table', 'curate.geometric', 'export.mujoco_urdf']:
    print(p, dispatch.run(b, p))"
```

4. Build the GPU environments.

```bash
bash real2sim2real/envs/gsplat.sh
bash real2sim2real/envs/seg.sh
```

5. Run the public scan on a GPU node.

```bash
tools/submit.sh --export=ALL,STAGES="public_scan" slurms/real2sim2real.sh
```

6. Record demonstrations and build the training data on a CPU node.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
tools/submit.sh --export=ALL,SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s,REPO_ID=r2s/tidybot_tabletop_r2s,N_DEMOS=400 slurms/r2s_pi05_data.sh
```

7. Train four LoRA seeds and evaluate them on a GPU node.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
tools/submit.sh --export=ALL,SCENE=$IMV_DATA/real2sim2real/scenes/tabletop_r2s,REPO_ID=r2s/tidybot_tabletop_r2s,STAGES="train eval droid" slurms/r2s_pi05.sh
```

## 5. API/Interface

### 5.1 Run one plugin

```python
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle

scene = SceneBundle("my_scene")                      # a folder with manifest.json
result = dispatch.run(scene, "recon.gsplat", {"steps": 7000, "depth_weight": 0.1})
scene.stage_dir("recon")                             # output folder of the selected recon plugin
```

The dispatcher records each run in `manifest.json`: plugin, parameters, start and end time, repository commit and result.

### 5.2 Add a plugin

1. Write `run(scene, out, params) -> dict` in a module under `real2sim2real/plugins/`.
2. Write output files only inside `out`.
3. Add one entry to `plugins.yaml`: `name` (stage dot tool), `stage`, `env`, `entry`, `license`, `defaults`.
4. Add the environment to `envs.yaml` if the plugin needs its own packages.

### 5.3 Policy

| Item | Value |
|---|---|
| Config | `pi05_r2s_tidybot_lora` in `policy/openpi_r2s.py`: pi0.5, Gemma 2B with LoRA, action expert with LoRA, no EMA |
| Inputs | Exterior camera, wrist camera (224 x 224), state of 11 numbers, instruction |
| Actions | Base x, y, heading, 7 arm joints (as changes), gripper (absolute), 10 steps per query |
| Data | `policy/to_lerobot.py`: successful episodes only, 10 Hz |
| Rollout | `policy/rollout.py`: one policy server per GPU, `TidyBotEnv.step` under `GuardedSim`, Wilson 95 % interval |
| Baselines | `pi05_droid` without training (`--mode droid`); a LoRA trained in another scene (`EVAL_SCENE`) |

### 5.4 View a splat, and export the scene to Isaac Sim

<p align="center">
  <img src="assets/isaac_usd.png" alt="Tiles: the splat feeds the viewer (viser and gsplat, GPU) and a browser over ssh. The splat and the bodies feed export.isaac_usd, which writes scene.usda in simulation_isaac_usd; CPU tests check it. Isaac Sim 6.2 (GPU) renders it and lets the bodies settle; a report holds PSNR and settle numbers." width="920">
</p>

Read the top row for viewing and the middle row for the export. The dark tile is the CPU test that every export passes.

| Item | What it does | Measured |
|---|---|---|
| `tools/view_splat.py` | viser web viewer; renders a gsplat PLY or a 3DGRUT checkpoint at the browser camera | Kitchen splat, 481,308 Gaussians, 779 x 520: median 4.2 ms per frame on an A100 (`results/view_splat_kitchen.json`) |
| `tools/train_3dgrut_live.py` | Trains 3DGRUT and sends the live model to the browser between steps; TensorBoard to `$TENSORBOARD_ROOT/real2sim2real/<run>` | Garden, 4000 steps in 192 s with the browser open, frame 12 ms; test PSNR 27.14 dB (`results/live_3dgrut_garden.json`) |
| `export.isaac_usd` | Writes `simulation_isaac_usd/`. `scene.usda`: metres, +Z up, physics scene, ground, held-out cameras. `objects.usdc`: rigid bodies. The splat as NuRec USDZ and as `ParticleField3DGaussianSplat` | Kitchen: 56.8 MB NuRec, 113.6 MB ParticleField; float16 position error at most 1.95 mm (`results/isaac_usd_export_kitchen.json`) |
| ParticleField writer | Activated values, float32 | Equal to the Isaac Sim converter `usd_convert_gsplat` 0.1.26, array by array (`results/isaac_usd_converter_oracle_kitchen.json`) |
| `tools/isaac_usd_check.py` | Runs in the Isaac Sim 6.2 image. Renders the held-out cameras, settles the bodies 5 s, then drops one body from 5 cm | L40S: both formats render. Against gsplat: NuRec 23.09 dB, ParticleField 17.39 dB (2 of 3 cameras; the first frame came back black). A100: NuRec 24.87 dB, 3 cameras. PhysX: the bulldozer moves 15 nm in 5 s. After the 5 cm drop it rests again (`results/isaac_usd_kitchen.json`, job 26317699; `results/isaac_usd_kitchen_a100.json`) |

The splat in the stage is static: a body that moves under PhysX shows only its mesh (`show_meshes`).
The training GUI of 3DGRUT (`with_gui=True`) needs a display, and it waits for a click on "Train". The viewers above need neither.

View a scene on a GPU node, then open the page from your laptop through an SSH tunnel:

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
bash real2sim2real/envs/viewer.sh
PYTHONPATH=$PWD "$IMV_DATA/real2sim2real/envs/viewer/bin/python" -m real2sim2real.tools.view_splat \
  "$IMV_DATA/real2sim2real/scenes/kitchen_vggt" --port 8080
```

```bash
NODE=gpu-node-1                 # the GPU node that runs the viewer
LOGIN=you@login.example.org     # your login host
ssh -N -L 8080:$NODE:8080 $LOGIN
```

Then open <http://localhost:8080>. A 3DGRUT checkpoint opens the same way (`.../ckpt_last.pt`); add `--backend 3dgrut` in the 3DGRUT environment.

Train 3DGRUT and watch it learn (3DGRUT container of `real2sim2real/envs/artifixer.sh`, viser from `real2sim2real/envs/viser_py312.sh`):

```bash
IMV_DATA=$(realpath ${IMV_DATA:-$HOME/imv_data})
PYTHONPATH=$PWD:$IMV_DATA/real2sim2real/envs/viser_py312 TENSORBOARD_ROOT=$IMV_DATA/tensorboard \
  TORCH_HOME=$IMV_DATA/real2sim2real/torch_home "$IMV_DATA/real2sim2real/envs/artifixer/bin/python" \
  -m real2sim2real.tools.train_3dgrut_live --run garden_live --port 8080 --up=-y -- \
  --config-name apps/colmap_3dgut.yaml path=$IMV_DATA/real2sim2real/mipnerf360/360_v2/garden \
  out_dir=$IMV_DATA/real2sim2real/3dgrut_runs experiment_name=garden_live dataset.downsample_factor=8 n_iterations=4000 \
  export_ingp.enabled=false +novel_path=null +selected_indices_file=null +train_test_split_file=null \
  +image_path_override=null +num_selected_indices=1000000
```

The COLMAP loader of this fork reads the five `+...` keys (`threedgrut/datasets/__init__.py`, lines 42 to 55). Only its sparse configs set them.

Export a scene and check it in Isaac Sim (the check accepts the Isaac Sim license through `ACCEPT_EULA=Y`):

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
SCENE=$IMV_DATA/real2sim2real/scenes/kitchen_vggt
"$IMV_DATA/real2sim2real/envs/core/bin/python" -c "
from real2sim2real.core import dispatch
from real2sim2real.core.bundle import SceneBundle
print(dispatch.run(SceneBundle('$SCENE'), 'export.isaac_usd', select=False))"
tools/submit.sh --export=ALL,ACCEPT_EULA=Y,SCENE=$SCENE,RESULT=real2sim2real/results/isaac_usd_kitchen.json slurms/r2s_isaac_usd.sh
```

`select=False` keeps `export.mujoco_urdf` as the export that the robot stage reads.

## 6. Verification

| Check | Command or file | Expected |
|---|---|---|
| Unit and chain tests | Quickstart step 2 | All pass; the G1 tests skip without a trained walking policy |
| Shortcut detection | `tests/test_export_audit.py`, `tests/test_tidybot.py` | The audit finds a weld, friction 200, a teleport and an applied force |
| Isaac Sim export | `tests/test_export_isaac_usd.py`, `tests/test_gaussian_data.py` | Values, float16 storage, frames, units, camera projection, physics prims |
| Leak check of the public copy | `.pixi/envs/publish/bin/python tools/public_export.py check real2sim2real` | 0 findings |
| Writing check | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py real2sim2real/README.md` | Exit status 0 |

## 7. Learn the theory

The folder [`interactive_math/real2sim2real/`](../interactive_math/real2sim2real/01_benchmark_map.py) teaches this testbed in marimo notebooks. You drag the numbers inside a formula, and a plot answers. Each formula names its code file and line; each measured number names its results file.
The notebooks 01 to 13 follow the stages of the chain. The others each open up one tool:

| Range | Tools |
|---|---|
| 14, 15 | The USD export to Isaac Sim |
| 20 to 24 | Phone capture, COLMAP, Depth Anything 3, Florence-2, SAM 2.1 |
| 30 to 36 | Gaussian splats, ray tracing, the unscented transform, ArtiFixer |
| 40 to 43 | MuJoCo contact, convex parts, MJCF and URDF, the settle test |
| 50 to 64 | The robots and the policy, built up from everyday examples |

Start with 01. The column "Read first" gives the order: a notebook rests on the ones named there.

| Notebook | What it teaches | Read first |
|---|---|---|
| [01 The benchmark map](../interactive_math/real2sim2real/01_benchmark_map.py) | The chain success as a product of stage rates; the truth swap that isolates one stage | none |
| [02 Cameras and frames](../interactive_math/real2sim2real/02_cameras_frames.py) | Intrinsics, `camera_from_world`, OpenCV and OpenGL axes, ARKit +Y up against +Z up | 01 |
| [03 Poses from photos](../interactive_math/real2sim2real/03_poses_sfm.py) | Reprojection error, triangulation and baseline, the scale that photos cannot give | 02 |
| [04 The metric world](../interactive_math/real2sim2real/04_metric_world.py) | Umeyama Sim(3), RANSAC planes, floor and table height, gravity | 03 |
| [05 Reconstruction in the chain](../interactive_math/real2sim2real/05_recon_depth_loss.py) | PSNR, depth AbsRel, the dense depth loss as a trade-off, held-out frames | 04 |
| [06 Segmentation](../interactive_math/real2sim2real/06_segmentation_masks.py) | Mask IoU, the paste order, the multi-view silhouette check | 04 |
| [07 Assets](../interactive_math/real2sim2real/07_assets_convex.py) | Why MuJoCo needs convex parts, the hidden bottom, the support prism | 06 |
| [08 Physics](../interactive_math/real2sim2real/08_physics_mass_settle.py) | Mass from density and volume, inertia, tipping and sliding | 07 |
| [09 A grasp by friction alone](../interactive_math/real2sim2real/09_friction_grasp.py) | The lift rule, the hand-friction test, the safety factor of the grip | 08 |
| [10 The no-shortcut audit](../interactive_math/real2sim2real/10_no_shortcut_audit.py) | What a shortcut is, why it inflates success, how the guard finds it | 09 |
| [11 The G1 walking controller](../interactive_math/real2sim2real/11_g1_walking.py) | Observation and action, the gait clock, the tracking error | 10 |
| [12 From demonstrations to a policy](../interactive_math/real2sim2real/12_demos_to_policy.py) | The training data, the three baselines, the pilot | 10, 11 |
| [13 Evaluation](../interactive_math/real2sim2real/13_evaluation.py) | Wilson intervals, held-out seeds, seed spread with 4 seeds, how to read the Overview table | 12 |
| [14 From a splat to a USD stage](../interactive_math/real2sim2real/14_splat_to_usd.py) | A Gaussian as data and the frame change into a USD stage | 05, 42 |
| [15 Two Gaussian formats for Isaac Sim](../interactive_math/real2sim2real/15_usd_gaussian_schemas.py) | NuRec volume against ParticleField, float16 position error | 14 |
| [20 ARKit poses and LiDAR depth](../interactive_math/real2sim2real/20_arkit_lidar_capture.py) | What a phone capture delivers: bundle layout, time of flight, millimetre depth | 02 |
| [21 COLMAP structure from motion](../interactive_math/real2sim2real/21_colmap_sfm.py) | Matches and the ratio test, the epipolar constraint, incremental mapping | 03 |
| [22 Depth Anything 3 metric depth](../interactive_math/real2sim2real/22_depth_anything_metric.py) | Canonical depth, focal scaling, the median ratio as scale | 04 |
| [23 Florence-2 phrase grounding](../interactive_math/real2sim2real/23_florence2_grounding.py) | A box written as location tokens, the quantization error | 06 |
| [24 SAM 2.1 masks from a box](../interactive_math/real2sim2real/24_sam2_masks.py) | Mask logits, three candidates, the choice by box IoU | 23 |
| [30 Gaussian splatting](../interactive_math/real2sim2real/30_gaussian_splatting.py) | Project a 3D Gaussian, blend the splats | 05 |
| [31 Ray tracing Gaussian particles](../interactive_math/real2sim2real/31_3dgrt_ray_tracing.py) | 3DGRT: ray hits, hit order, transmittance | 30 |
| [32 The unscented transform of 3DGUT](../interactive_math/real2sim2real/32_3dgut_unscented.py) | Sigma points against linearization for a distorted camera | 30 |
| [33 Why sparse captures fail](../interactive_math/real2sim2real/33_sparse_views.py) | Coverage and distance to the nearest training camera | 30 |
| [34 Flow matching from an opacity-mixed source](../interactive_math/real2sim2real/34_artifixer_opacity_mixing.py) | How ArtiFixer keeps seen regions and fills empty ones | 33 |
| [35 Chunks, KV cache, sinks and drift](../interactive_math/real2sim2real/35_artifixer_autoregressive.py) | The autoregressive rollout of the video fixer | 34 |
| [36 ArtiFixer3D distillation](../interactive_math/real2sim2real/36_artifixer3d_distillation.py) | Generated views back into one splat | 35 |
| [40 MuJoCo soft contact](../interactive_math/real2sim2real/40_mujoco_soft_contact.py) | solref, solimp, the elliptic and pyramidal cone, impratio | 09 |
| [41 Convex hulls and convex parts](../interactive_math/real2sim2real/41_convex_hull_decomposition.py) | Monotone chain, hull volume, CoACD concavity | 07 |
| [42 MJCF and URDF export](../interactive_math/real2sim2real/42_mjcf_urdf_export.py) | Free joints, inertia order, quaternion order | 08 |
| [43 The settle test](../interactive_math/real2sim2real/43_settle_test.py) | 5 s of physics as a scene check: shift, turn, start penetration | 42 |
| [50 Where the robot stands](../interactive_math/real2sim2real/50_where_the_robot_stands.py) | The smallest box of the table top, the reach ring, random layouts | 41 |
| [51 Turning without fear](../interactive_math/real2sim2real/51_rotations_quaternions.py) | Quaternions, slerp, a frame that looks at a point | 02 |
| [52 Moving the hand to a point](../interactive_math/real2sim2real/52_hand_to_point_ik.py) | Jacobian steps, damped least squares, a resting pose | 51 |
| [53 Soft motors](../interactive_math/real2sim2real/53_soft_motors_pd.py) | A servo as spring and damper, the sag of a heavy hand | 52 |
| [54 Holding by friction](../interactive_math/real2sim2real/54_friction_hold.py) | Two fingers, the friction cone, remove and hold | 09 |
| [55 The scripted teacher](../interactive_math/real2sim2real/55_scripted_expert.py) | The expert as a plan of phases; why only good examples count | 53, 54 |
| [56 Learning to walk by trial and error](../interactive_math/real2sim2real/56_ppo_trial_and_error.py) | The reward score card, advantage, the PPO clip | 11 |
| [57 Walking with surprises](../interactive_math/real2sim2real/57_walking_with_surprises.py) | Moving arms, a heavy hand and a push | 56 |
| [58 Practice in many worlds at once](../interactive_math/real2sim2real/58_many_worlds_onnx.py) | Parallel worlds, throughput, export to ONNX with checks | 57 |
| [59 Sim2sim](../interactive_math/real2sim2real/59_sim2sim.py) | The walker in a second simulator | 58 |
| [60 From recorded episodes to a training set](../interactive_math/real2sim2real/60_lerobot_dataset.py) | Frames, changes as actions, a common scale | 12 |
| [61 pi0.5 in one picture](../interactive_math/real2sim2real/61_pi05_picture.py) | A model that sees and reads, and an expert for motion | 60 |
| [62 Flow matching](../interactive_math/real2sim2real/62_flow_matching_chunk.py) | An action chunk drawn out of noise | 61 |
| [63 LoRA](../interactive_math/real2sim2real/63_lora_small_parts.py) | A big model taught with small extra parts | 61 |
| [64 The closed loop](../interactive_math/real2sim2real/64_closed_loop_rollout.py) | Look, act, look again, and count only real successes | 13 |
| [70 Spring-mass soft body](../interactive_math/real2sim2real/70_spring_mass_soft_body.py) | A rope as small masses and springs | 40 |
| [71 Splats follow the springs](../interactive_math/real2sim2real/71_splats_follow_the_springs.py) | How the picture bends with the physics | 30, 70 |
| [72 Sim-real rank agreement](../interactive_math/real2sim2real/72_sim_real_rank_agreement.py) | When you may trust a simulator to pick a policy | 13 |
