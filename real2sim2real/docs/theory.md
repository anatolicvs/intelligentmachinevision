# Learn the theory

[Back to the start](../README.md). The website [intelligentmachinevision.xyz](https://intelligentmachinevision.xyz) shows all chapters.

The folder [`interactive_math/real2sim2real/`](../../interactive_math/real2sim2real/01_benchmark_map.py) teaches this testbed in marimo notebooks. You drag the numbers inside a formula, and a plot answers. Many formulas name their code file and line, and measured numbers name their results file.
The notebooks 01 to 13 follow the stages of the chain. The others each open up one tool:

| Range | Tools |
|---|---|
| 14, 15 | The USD export to Isaac Sim |
| 20 to 27 | Phone capture, COLMAP, Depth Anything 3, Florence-2, SAM 2.1, VGGT, poses for every video frame, photos that vote |
| 30 to 37 | Gaussian splats, ray tracing, the unscented transform, ArtiFixer, predict or fit |
| 40 to 46 | MuJoCo contact, convex parts, MJCF and URDF, the settle test, object poses, touch points, the gate before the robot |
| 50 to 69 | The robots and the policy, built up from everyday examples |
| 70 to 75 | Soft bodies, sim-real ranking, from photos to a pick, typed orders, limits of a large policy |

Start with 01. The column "Read first" gives the order: a notebook rests on the ones named there.

| Notebook | What it teaches | Read first |
|---|---|---|
| [01 The benchmark map](../../interactive_math/real2sim2real/01_benchmark_map.py) | The chain success as a product of stage rates; the truth swap that isolates one stage | none |
| [02 Cameras and frames](../../interactive_math/real2sim2real/02_cameras_frames.py) | Intrinsics, `camera_from_world`, OpenCV and OpenGL axes, ARKit +Y up against +Z up | 01 |
| [03 Poses from photos](../../interactive_math/real2sim2real/03_poses_sfm.py) | Reprojection error, triangulation and baseline, the scale that photos cannot give | 02 |
| [04 The metric world](../../interactive_math/real2sim2real/04_metric_world.py) | Umeyama Sim(3), RANSAC planes, floor and table height, gravity | 03 |
| [05 Reconstruction in the chain](../../interactive_math/real2sim2real/05_recon_depth_loss.py) | PSNR, depth AbsRel, the dense depth loss as a trade-off, held-out frames | 04 |
| [06 Segmentation](../../interactive_math/real2sim2real/06_segmentation_masks.py) | Mask IoU, the paste order, the multi-view silhouette check | 04 |
| [07 Assets](../../interactive_math/real2sim2real/07_assets_convex.py) | Why MuJoCo needs convex parts, the hidden bottom, the support prism | 06 |
| [08 Physics](../../interactive_math/real2sim2real/08_physics_mass_settle.py) | Mass from density and volume, inertia, tipping and sliding | 07 |
| [09 A grasp by friction alone](../../interactive_math/real2sim2real/09_friction_grasp.py) | The lift rule, the hand-friction test, the safety factor of the grip | 08 |
| [10 The no-shortcut audit](../../interactive_math/real2sim2real/10_no_shortcut_audit.py) | What a shortcut is, why it inflates success, how the guard finds it | 09 |
| [11 The G1 walking controller](../../interactive_math/real2sim2real/11_g1_walking.py) | Observation and action, the gait clock, the tracking error | 10 |
| [12 From demonstrations to a policy](../../interactive_math/real2sim2real/12_demos_to_policy.py) | The training data, the three baselines, the pilot | 10, 11 |
| [13 Evaluation](../../interactive_math/real2sim2real/13_evaluation.py) | Wilson intervals, held-out seeds, seed spread with 4 seeds, how to read the Overview table | 12 |
| [14 From a splat to a USD stage](../../interactive_math/real2sim2real/14_splat_to_usd.py) | A Gaussian as data and the frame change into a USD stage | 05, 42 |
| [15 Two Gaussian formats for Isaac Sim](../../interactive_math/real2sim2real/15_usd_gaussian_schemas.py) | NuRec volume against ParticleField, float16 position error | 14 |
| [20 ARKit poses and LiDAR depth](../../interactive_math/real2sim2real/20_arkit_lidar_capture.py) | What a phone capture delivers: bundle layout, time of flight, millimetre depth | 02 |
| [21 COLMAP structure from motion](../../interactive_math/real2sim2real/21_colmap_sfm.py) | Matches and the ratio test, the epipolar constraint, incremental mapping | 03 |
| [22 Depth Anything 3 metric depth](../../interactive_math/real2sim2real/22_depth_anything_metric.py) | Canonical depth, focal scaling, the median ratio as scale | 04 |
| [23 Florence-2 phrase grounding](../../interactive_math/real2sim2real/23_florence2_grounding.py) | A box written as location tokens, the quantization error | 06 |
| [24 SAM 2.1 masks from a box](../../interactive_math/real2sim2real/24_sam2_masks.py) | Mask logits, three candidates, the choice by box IoU | 23 |
| [30 Gaussian splatting](../../interactive_math/real2sim2real/30_gaussian_splatting.py) | Project a 3D Gaussian, blend the splats | 05 |
| [31 Ray tracing Gaussian particles](../../interactive_math/real2sim2real/31_3dgrt_ray_tracing.py) | 3DGRT: ray hits, hit order, transmittance | 30 |
| [32 The unscented transform of 3DGUT](../../interactive_math/real2sim2real/32_3dgut_unscented.py) | Sigma points against linearization for a distorted camera | 30 |
| [33 Why sparse captures fail](../../interactive_math/real2sim2real/33_sparse_views.py) | Coverage and distance to the nearest training camera | 30 |
| [34 Flow matching from an opacity-mixed source](../../interactive_math/real2sim2real/34_artifixer_opacity_mixing.py) | How ArtiFixer keeps seen regions and fills empty ones | 33 |
| [35 Chunks, KV cache, sinks and drift](../../interactive_math/real2sim2real/35_artifixer_autoregressive.py) | The autoregressive rollout of the video fixer | 34 |
| [36 ArtiFixer3D distillation](../../interactive_math/real2sim2real/36_artifixer3d_distillation.py) | Generated views back into one splat | 35 |
| [40 MuJoCo soft contact](../../interactive_math/real2sim2real/40_mujoco_soft_contact.py) | solref, solimp, the elliptic and pyramidal cone, impratio | 09 |
| [41 Convex hulls and convex parts](../../interactive_math/real2sim2real/41_convex_hull_decomposition.py) | Monotone chain, hull volume, CoACD concavity | 07 |
| [42 MJCF and URDF export](../../interactive_math/real2sim2real/42_mjcf_urdf_export.py) | Free joints, inertia order, quaternion order | 08 |
| [43 The settle test](../../interactive_math/real2sim2real/43_settle_test.py) | 5 s of physics as a scene check: shift, turn, start penetration | 42 |
| [50 Where the robot stands](../../interactive_math/real2sim2real/50_where_the_robot_stands.py) | The smallest box of the table top, the reach ring, random layouts | 41 |
| [51 Turning without fear](../../interactive_math/real2sim2real/51_rotations_quaternions.py) | Quaternions, slerp, a frame that looks at a point | 02 |
| [52 Moving the hand to a point](../../interactive_math/real2sim2real/52_hand_to_point_ik.py) | Jacobian steps, damped least squares, a resting pose | 51 |
| [53 Soft motors](../../interactive_math/real2sim2real/53_soft_motors_pd.py) | A servo as spring and damper, the sag of a heavy hand | 52 |
| [54 Holding by friction](../../interactive_math/real2sim2real/54_friction_hold.py) | Two fingers, the friction cone, remove and hold | 09 |
| [55 The scripted teacher](../../interactive_math/real2sim2real/55_scripted_expert.py) | The expert as a plan of phases; why only good examples count | 53, 54 |
| [56 Learning to walk by trial and error](../../interactive_math/real2sim2real/56_ppo_trial_and_error.py) | The reward score card, advantage, the PPO clip | 11 |
| [57 Walking with surprises](../../interactive_math/real2sim2real/57_walking_with_surprises.py) | Moving arms, a heavy hand and a push | 56 |
| [58 Practice in many worlds at once](../../interactive_math/real2sim2real/58_many_worlds_onnx.py) | Parallel worlds, throughput, export to ONNX with checks | 57 |
| [59 Sim2sim](../../interactive_math/real2sim2real/59_sim2sim.py) | The walker in a second simulator | 58 |
| [60 From recorded episodes to a training set](../../interactive_math/real2sim2real/60_lerobot_dataset.py) | Frames, changes as actions, a common scale | 12 |
| [61 pi0.5 in one picture](../../interactive_math/real2sim2real/61_pi05_picture.py) | A model that sees and reads, and an expert for motion | 60 |
| [62 Flow matching](../../interactive_math/real2sim2real/62_flow_matching_chunk.py) | An action chunk drawn out of noise | 61 |
| [63 LoRA](../../interactive_math/real2sim2real/63_lora_small_parts.py) | A big model taught with small extra parts | 61 |
| [64 The closed loop](../../interactive_math/real2sim2real/64_closed_loop_rollout.py) | Look, act, look again, and count only real successes | 13 |
| [70 Spring-mass soft body](../../interactive_math/real2sim2real/70_spring_mass_soft_body.py) | A rope as small masses and springs | 40 |
| [71 Splats follow the springs](../../interactive_math/real2sim2real/71_splats_follow_the_springs.py) | How the picture bends with the physics | 30, 70 |
| [72 Sim-real rank agreement](../../interactive_math/real2sim2real/72_sim_real_rank_agreement.py) | When you may trust a simulator to pick a policy | 13 |
