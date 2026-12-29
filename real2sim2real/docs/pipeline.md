# The pipeline, stage by stage

Paths such as `results/...` start in the folder `real2sim2real/`. [Back to the start](../README.md)

A photo shows color, but a simulator needs shapes, metres, masses and friction.
Each stage adds one missing piece and stores it in its own folder. The next stage reads that folder.

The table follows one real run: a test video of a table with four objects (`results/openarm_video_synthetic.json`).
The video is rendered, so the true size of everything is known. The run took about 3 minutes on one H200.

| Stage | Question | Reads | Adds | In the example run |
|---|---|---|---|---|
| capture | Which pictures do we have? | video, photos or a phone scan | `images/`, a first guess of the lens | 60 frames, 640 x 480 |
| poses | Where was the camera? | pictures | `cameras.json`, `points.npz` | 60 of 60 placed, error 0.51 px |
| metric | How large is a metre, and where is down? | cameras, points, pictures | cameras in metres with +Z up, `depth/` | 1 COLMAP unit = 0.293 m |
| recon | What does the room look like from any side? | cameras, depth, pictures | `splat.ply` | 370,222 Gaussians, 36.1 dB on held-out frames |
| segment | Which pixels belong to which object? | pictures and your words | `masks.npz` | 5 of 5 labels in all 60 frames |
| assets | Which solid shape has each object? | masks, depth, cameras | one mesh and convex part per object | table 0.742 m high, truth 0.740 m |
| physics | How heavy and how slippery is it? | meshes, labels | mass and friction | 5 objects |
| curate | What may move, and what is the goal? | meshes, your target word | roles | 4 movable, 1 target |
| export | Does the scene stand still? | all of the above | `scene.xml`, URDF, settle test | objects move 5.7 µm in 5 s |
| robot | Can the arm reach the target? | `scene.xml` | robot in the scene, `task.json` | target in reach |
| demos | Can it pick by friction alone? | `task.json` | episodes with success or failure | 9 of 10 picks, 1 out of reach |

The depth maps of this run lie half a pixel beside the photos. `recon.splat_depth` now tests this on the photos and corrects it.
With corrected depth maps, the robot picks up the tin in 44 of 50 tries, against 46 before. With slippery pads (friction 0.05) it does so in 43, against 0 before.
The numbers are in `results/openarm_benchmark_video_synthetic_aligned_depth.json`.

## Capture

`capture.images` samples a video evenly or reads a folder of photos. All photos need the same size.
It does not know the lens. So it writes a guess: focal length 1.2 times the long side of the picture.
`capture.bundle` and `capture.polycam` read a phone scan. Such a scan has the lens, the camera path in metres and LiDAR depth.

Good input decides most of the result. Every part of the table must appear in at least three photos from different sides.

## Poses

Two photos show the same corner at different pixels. The shift depends on where the camera stood.
So many shared corners fix the camera path and the 3D position of each corner.

| Plugin | How it finds the path |
|---|---|
| `poses.arkit` | It copies the path that the phone measured. The path is in metres and knows down |
| `poses.colmap` | It matches SIFT corners between all photos. It starts with two photos and adds one after the other. Bundle adjustment then moves cameras and points until the corners land on their pixels |
| `poses.lingbot` | A network predicts the path of a video in time order. Matches and bundle adjustment then refine it |
| `poses.vggt` | A network looks at all photos together and predicts cameras and depth in one pass. A second pass checks the result, then the same refinement runs |

Photos alone cannot tell a doll house from a house. So the path of the last three has a free unit and no "down".

Check `mean_reprojection_error_px` and the number of placed photos. A low error alone proves nothing: a wrong path can fit its own points.

<p align="center">
  <img src="assets/flow_r2s-poses-choice.png" alt="Four pairs of tiles. A phone scan with path and depth goes to poses.arkit. Many photos or a video with much overlap go to poses.colmap. A video that COLMAP cannot solve goes to poses.lingbot. Three to twenty photos from different sides go to poses.vggt." width="620">
</p>

Find your capture on an orange tile and follow its arrow. All four plugins write the same `cameras.json`.

## Metric

`metric.mono_depth` finds the missing unit with Depth Anything 3, a network that guesses depth in metres.

1. Each point of the poses stage has a depth $z$ in free units. The network gives a depth $d$ in metres at the same pixel.
2. The scale is the median over all points: $s = \mathrm{median}(d / z)$. Outliers do not move a median.
3. Each depth map gets its own small correction, so all maps agree with one world.
4. People hold a camera level. So its sideways axis is horizontal in every photo, and up is the direction square to all these axes.
5. RANSAC finds the large flat surfaces. The largest one, usually the table, corrects the up direction.
6. A lower plane becomes the floor at $z = 0$. If no photo shows the floor, your table height sets it.

Check `ratio_mad_rel`. It says how much the single ratios $d/z$ scatter: 5 % in the example run.
The network can still be wrong by one common factor. One length that you measured by hand removes that error (`ruler`, see [Benchmark protocol](results.md#benchmark-protocol)).

With a phone scan, `metric.gravity_floor` does the same without a network. The path is in metres already, and LiDAR shows the floor.

## Recon

`recon.gsplat` describes the room with 3D Gaussians. Each one has a mean (its position), a covariance (its scale and rotation), a color and an opacity.

1. The depth maps give the start: 300,000 points with the color of their pixel.
2. Each step renders one photo and compares it with the real one. The loss is 0.8 L1 + 0.2 (1 - SSIM).
3. A small depth loss keeps the Gaussians on the surfaces.
4. After 7,000 steps, the frames that never took part in training give the PSNR.

The cameras stay fixed. So a wrong camera path shows up here as a blurry splat.

`recon.splat_depth` then renders one depth map for each photo from the splat.
The depth network looks at each photo alone, so two of its maps can disagree about one surface. The splat is one model for all photos.
In the example run the disagreement with the COLMAP points falls from 2.6 % to 1.4 %.

## Segment

`segment.florence_sam2` needs your words, for example "red tin".

1. Florence-2 draws a box around the words in each photo.
2. SAM 2.1 suggests three masks inside the box. The mask that fills the box best wins.
3. Large masks go down first, small ones on top. So the tin wins over the table behind it.

One label stands for one object. Two equal mugs need two different descriptions.

## Assets

`assets.hull_visible` turns masks and depth into closed bodies.

1. Each mask pixel with a depth becomes a 3D point.
2. Every photo votes on every point. A photo that looks through the point votes "not there". A photo that sees another object in front does not vote.
3. The points that at least half of the votes keep form the object.
4. No photo shows the underside. The object rests on the table, so its outline is copied down to the table top.
5. The convex hull closes the shape. Convex shapes make contact fast and stable, but a mug loses its hole.

The table becomes a block from the floor to its top.

## Physics

A photo shows no mass. `physics.table` looks up a word of the label: "tin" means 450 kg/m³ and friction 0.6.
The mass is this density times the volume of the hull. Unknown words get 500 kg/m³ and friction 0.7.
These numbers are estimates. Replace them with a kitchen scale if the mass matters for your task.

## Curate

`curate.geometric` gives each object a role. A wide flat body is a support and stays fixed.
A body under 50 litres is movable, and a larger one is fixed. The label with your target word becomes the target.

## Export

`export.mujoco_urdf` writes the MuJoCo scene and one URDF for each object.
Then it lets the physics run for 5 s without a robot.
A body fails if it moves 5 mm or turns 3 degrees. It also fails if it starts more than 2 mm inside another body.

The export reports a failed test as `all_stable: false`, and the chain goes on. Read this value before you trust a pick.
`qualify.r2s2r` adds stricter drop and grip tests, with PASS or REWORK as the answer.

## Robot and demos

`robot.openarm` places the arm at the side of the table next to the target. The shoulders end 0.25 m above the table top.
Inverse kinematics tests which points of the table the hands reach.
`demos.openarm_pick` moves above the target, goes down, closes the fingers, lifts and holds for 1 s.
A pick counts only if nothing but the gripper touches the object: its fingers or its palm. Section [No shortcuts](#no-shortcuts) explains the guard that checks each physics step.
TidyBot and G1 have their own plugins with the same file layout.

## Train and eval

Successful demonstrations become training data for pi0.5 (see [pi0.5 LoRA policies](robots.md#pi05-lora-policies)). The arm can also learn by trial and error ([`rl/`](../rl/README.md)).
The evaluation uses start positions that never appeared in the training. It reports successes with a Wilson 95 % interval.

## How an error travels

No stage repairs the stage before it. So look at the earliest wrong number first.

| What you see | Probable cause | Where to look |
|---|---|---|
| The poses stage stops, or places few photos | too little overlap | take more photos, or try another poses plugin |
| Blurry splat, double edges | wrong camera path | `cameras.json`, PSNR in `recon/recon.gsplat/metrics.json` |
| Table 1.5 m high, giant mug | wrong scale | `metric_transform.json`; use `ruler` |
| Tilted table, objects much too tall | wrong up direction | `up_source` and `up_correction_deg` in `metric_transform.json`; hold the camera level |
| An object is missing | wrong mask, or the photos disagree about its depth | `segment/.../instances.json`, `assets_report.json` |
| Objects slide or jump in the settle test | hulls overlap | `sim_report.json`, then `mesh_extent_m` in `assets_report.json` |
| Object out of reach | wrong position, or a far target | `reach_map.json` in `robot/robot.openarm/` |

## All plugins
<p align="center">
  <img src="../assets/run_architecture.png" alt="How a plugin runs: plugins.yaml and envs.yaml feed the registry, the registry feeds the dispatcher, the dispatcher starts the plugin in the core environment or as a worker in the gsplat, seg or artifixer environment (the last one in a container), and the plugin writes into the scene folder." width="920">
</p>

Read from left to right: the dispatcher picks the Python environment of the plugin; only the dispatcher writes `manifest.json`.

| Stage | Plugins | Environment |
|---|---|---|
| capture | `capture.synthetic`, `capture.bundle`, `capture.polycam`, `capture.images` | core |
| poses | `poses.arkit` (core), `poses.colmap` (pycolmap), `poses.lingbot`: network poses, then a checked refinement. `poses.vggt`: few photos in any order ([when to use it](../../integrations/vggt/README.md)). `poses.colmap_model`: the shipped COLMAP model of a public scan | core, gsplat, lingbot, vggt |
| metric | `metric.gravity_floor` (ARKit + LiDAR), `metric.mono_depth` (Depth Anything 3 metric) | core, gsplat |
| recon | `recon.gsplat`: fixed poses, LiDAR start, dense depth loss, every 8th frame held out | gsplat |
| recon | `recon.splat_depth`: the splat depth in every view | gsplat |
| recon | `recon.tokengs`: a network predicts the Gaussians and tunes itself on the scene for 50 steps, for a first look | tokengs |
| recon | `recon.3dgrut`: a 3DGUT splat from NVIDIA 3DGRUT | artifixer |
| refine | `refine.artifixer`: ArtiFixer repairs the renders of `recon.3dgrut`, and ArtiFixer3D distills them into a new splat (see [ArtiFixer](comparisons.md#artifixer-when-a-generative-fixer-helps)) | artifixer |
| segment | `segment.florence_sam2`: text label to box to mask; `segment.truth` | seg, core |
| assets | `assets.hull`: carved points, support prism, convex hull; `assets.hull_visible`: occlusion-aware carving for cluttered scenes; `assets.r2s2r`: scanned products; `assets.truth` | core |
| assets | `assets.rest`: repairs the object poses of another assets plugin ([OpenReal2Sim tricks](../openreal2sim/README.md)) | core |
| physics | `physics.table`, `physics.r2s2r`, `physics.truth` | core |
| curate | `curate.geometric`, `curate.r2s2r`, `curate.truth` | core |
| export | `export.mujoco_urdf`; `export.isaac_usd`: splat as NuRec and ParticleField USD, rigid bodies, cameras (see [Isaac Sim](viewer_and_isaac_sim.md)) | core |
| qualify | `qualify.r2s2r`: drop, grip and settle tests before a robot may use the scene ([lessons of InSpatio-R2S2R](../r2s2r/README.md)) | core |
| robot, demos | `robot.tidybot`, `demos.tidybot_expert`, `robot.g1`, `demos.g1_expert`, `robot.openarm`, `demos.openarm_pick` ([OpenArm from a phone video](../openarm/README.md)) | core |
| demos | `demos.tidybot_relook`: physics once, then the same motion under many looks ([same lesson](../r2s2r/README.md)) | core |
| demos | `demos.openarm_preview` (see [Preview before the motion](robots.md#preview-before-the-motion)) | mmp |
| demos | `demos.openarm_recover`: recoveries from failed picks, task and recovery data apart ([recovery](../recovery/README.md)) | core |
| train, eval | `train.dexrl_lift`: a lift policy by trial and error, many copies of the scene on each GPU. `eval.dexrl_lift`: the policy next to the script ([reinforcement learning](../rl/README.md)) | dexrl |

The `truth` plugins read the exact answer of a synthetic scene. They give the upper bound of each comparison.

## No shortcuts

<p align="center">
  <img src="../assets/robot_stack.png" alt="The robot stack: the G1 policy sends a walking command to the learned walking policy, which sets 15 leg and waist targets, and sends 28 arm and hand targets; the TidyBot policy sends base and arm targets through a servo ramp. Both paths end in GuardedSim and then the MuJoCo step." width="920">
</p>

Follow each robot from its policy tile to the dark GuardedSim tile: every physics step of both robots passes it.

`core/audit.py` checks each model and guards each step:

| Check | Where |
|---|---|
| No weld, connect, joint coupling, tendon or flex ties an object. No object is a child of a moving body | `audit_model` |
| No object is a mocap body or has gravity compensation. No free joint has a spring, damping or dry friction | `audit_model` |
| No mocap body has a colliding geom that can push an object | `audit_model` |
| No actuator drives an object through a joint, tendon, site or slider-crank; no adhesion actuator | `audit_model` |
| No sliding friction above 2.0, no contact adhesion, no surface velocity, no wind | `audit_model` |
| Object state changes only inside `mj_step`; no applied force (`xfrc_applied`, `qfrc_applied`) on an object | `GuardedSim.step` |
| The physics fields of the model stay as audited: friction, mass, gravity, poses, gains | `GuardedSim.step` |

The rules follow the build playbook of NVlabs/Recova. A test plants at least one shortcut for each row, and the guard stops it. Three things stay outside the check:

- changes of mesh vertices after the start
- engine plugins and callbacks
- forces on the robot itself, and writes to its state

## Terms

| Term | Meaning |
|---|---|
| scene | One folder with `manifest.json` and one subfolder for each stage (`core/bundle.py`) |
| stage | One step of the chain: capture, poses, metric, recon, refine, segment, assets, physics, curate, export, qualify, robot, demos, train, eval |
| plugin | One tool for one stage: a function `run(scene, out, params) -> dict` (`plugins.yaml`) |
| environment | One Python environment for a group of plugins (`envs.yaml`); the dispatcher starts a worker in it |
| shortcut | Any way to move an object other than contact forces: weld, connect, mocap, applied force, teleport, friction above 2 |

## Scene folder

<p align="center">
  <img src="../assets/scene_folder.png" alt="The scene folder as tiles: capture, poses, metric, assets and physics folders in the top row; curate and the four export outputs in the bottom row. Under each tile: our file in gray, the Proxima-1 file with the same content in blue." width="920">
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

## Run the public kitchen scan

25 public photos of a toy bulldozer on a kitchen table go through the whole chain. They come with the submodule `third_party/vggt`.
Build the two GPU environments once:

```bash
bash real2sim2real/envs/gsplat.sh
bash real2sim2real/envs/seg.sh
```

Then submit the job to a Slurm cluster, from the root of the repository:

```bash
git submodule update --init third_party/vggt    # the photos
sbatch --export=ALL,STAGES="public_scan" real2sim2real/slurms/real2sim2real.sh
```

The scene goes to `$IMV_DATA/real2sim2real/runs/job_NUMBER/public_scan/`, one folder for each stage.
The result of each stage and its time go to [`results/public_scan_kitchen.json`](../results/public_scan_kitchen.json).
