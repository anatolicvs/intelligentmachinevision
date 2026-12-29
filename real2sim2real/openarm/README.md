# OpenArm in your own room: from a phone video to a robot that picks

## 1. Overview

OpenArm is an open-source humanoid arm by Enactic: two arms with seven joints each, a pinch gripper on each arm.
Its makers publish two descriptions of the robot. One is a URDF for ROS 2, the other an MJCF for MuJoCo.
This lesson puts the MuJoCo OpenArm into a room that you film with a phone.
The arm then picks an object from your table, in simulation.

The lesson adds two stages to the testbed of [`real2sim2real/`](../README.md). The stages before them turn a video into a physics scene.
You can swap any stage for another plugin of the same stage. The scene folder is the contract between them.

<p align="center">
  <img src="assets/openarm_chain.png" alt="Top row: your video, frames, poses (COLMAP), metres and up (depth network, GPU), objects (masks and hulls, GPU), scene (MJCF with a settle test). Bottom row from right to left: the OpenArm model (MJCF and URDF), place (riser and shoulder), reach map, pick (friction only), guard (every step), benchmark (Wilson 95 %)." width="920">
</p>

*Read the top row from left to right, then the bottom row from right to left. GPU marks the stages that need a graphics card.*

| Question | Answer from the runs of this folder |
|---|---|
| Do the two robot descriptions agree? | Yes. Over 200 random joint sets per arm, the URDF and MJCF wrist poses differ by under 1e-9. All 14 arm joint limits are equal |
| Does the arm stand at the table without touching it? | Yes. After 2 s with both arms in the ready pose, no robot part touches the scene. The objects move 4.4 µm at most (`results/openarm_truth.json`) |
| How much of the table can it reach? | 37.7 % of a 0.90 m x 0.70 m table top, from one long side. Left arm 32.9 %, right arm 14.7 % (`results/openarm_truth.json`) |
| Can it pick by friction alone? | 46 of 50 picks, Wilson 95 % 0.812 to 0.968; the 4 failures were out of reach. With a hand friction of 0.02 it picks 0 of 50 (`results/openarm_benchmark_openarm_truth.json`) |
| Does a video work as the input? | Yes. The synthetic test video goes through the whole chain on one H200 in about 3 min. The table comes out 0.742 m high (truth 0.74 m). OpenArm picks the tin in 46 of 50 tries, as often as in the exact scene (`results/openarm_benchmark_video_synthetic.json`, section 6) |

### 1.1 Cause and effect

Every stage exists because the next one needs its output. The table says what breaks if you skip it.

| Stage | It exists because | If you skip it |
|---|---|---|
| Frames (`capture.images`) | The next tools read single pictures, not a video file | Nothing downstream can start |
| Poses (`poses.colmap`) | A picture alone does not say where the phone was | The 3D points have no common frame, so no object has a place |
| Metres and up (`metric.mono_depth`) | Photos give shape but no size, and no "down" | The table may be 3 m high or tilted; the robot meets a wrong world |
| Splat and its depth (`recon.gsplat`, `recon.splat_depth`) | One consistent depth for every frame | The object hulls get holes or swallow their neighbours |
| Masks (`segment.florence_sam2`) | The program must know which pixels belong to the mug | The whole room becomes one rigid lump |
| Hulls, mass, roles (`assets.*`, `physics.table`, `curate.geometric`) | A simulator needs a closed convex shape, a mass and a friction per object | Objects fall through the table or weigh nothing |
| Export (`export.mujoco_urdf`) | MuJoCo reads one XML file, and a 5 s settle test checks it | You simulate a scene that falls apart before the robot moves |
| OpenArm stage (`robot.openarm`) | The arm needs a place, a height and options that match its own model | Wrong options make the gripper slip. A wrong height makes the hands start under the table |
| Pick stage (`demos.openarm_pick`) | A scene is only useful if a robot can do the task in it | You do not know if the object is reachable and graspable |
| Guard (`core/audit.py`) | A simulator can move an object by a shortcut, without contact | A "success" can be fake: the object teleports into the hand |

### 1.2 Words used here

| Word | Meaning in everyday words |
|---|---|
| URDF | A text file that lists the parts of a robot and the hinges between them. ROS 2 tools read it |
| xacro | A macro language that writes the URDF for you from building blocks |
| MJCF | The XML file of the MuJoCo simulator: the same robot, plus motors, contact rules and physics options |
| joint | A hinge between two parts. OpenArm has 7 per arm and 2 per gripper |
| forward kinematics | Joint angles in, hand position out |
| inverse kinematics (IK) | Hand position in, joint angles out. A small solver searches for them |
| pose | Where something is and which way it points |
| COLMAP | A program that finds the spot of the camera for each photo, from the photos alone |
| splat | A set of 3D Gaussians: small soft ellipsoids with a color and an opacity. Rendered together, they look like the room from any side |
| hull | The tightest closed shape around an object without dents. Simulators collide such shapes fast |
| settle test | Run the physics for 5 s with no robot. Nothing may move |
| riser | A box under the robot stand. It lifts the shoulders over the table |
| reach map | A grid over the table top. Each point says if an arm can grasp there from above |
| friction | The force that stops a surface from sliding over another. The gripper holds by friction only |
| guard | Code that stops the run if anything moves an object other than contact |
| Wilson interval | A range that holds the true success rate with 95 % confidence, for a count of successes |

## 2. Core Architecture

### 2.1 The two new stages

| Stage | Plugin | Reads | Writes |
|---|---|---|---|
| robot | `robot.openarm` (`plugins/robot_openarm.py:robot`) | `export/*/simulation_mujoco/scene.xml`, `sim_curation.json` | `robot/robot.openarm/`: `scene_openarm.xml`, `meshes/`, `task.json`, `reach_map.json`, `openarm_report.json`, `views/*.png` |
| demos | `demos.openarm_pick` (`plugins/robot_openarm.py:demos`) | `robot/robot.openarm/task.json` | `demos/demos.openarm_pick/demo_stats.json` |

### 2.2 How the arm joins the scene

1. `robot_spec()` loads `v2/pedestal/assembly.xml` and `v2/components/actuators/position.xml` from the submodule `third_party/openarm_mujoco`.
2. It adds one grip site per arm, 0.155 m below the wrist: the centre of the two finger pads.
3. `place_pedestal()` picks the table side nearest the target. It shifts the stand along that side, so the target lies straight ahead of one shoulder.
4. `frame_height()` sets the riser height. The shoulders end 0.25 m above the table top.
5. `compose()` copies the upstream physics options into the scene. These are a 1 ms step, implicitfast, elliptic friction cones, impratio 10 and 3 noslip iterations.
6. The audit checks the composed model. No weld, no glue, no friction above 2.

Step 5 matters. MuJoCo does not pass `<option>` through `attach` (`third_party/openarm_mujoco/v2/components/bimanual_common.xml:62`).
Without it, the scene keeps its own 2 ms step. The vendor tuned the gripper model for 1 ms.

### 2.3 The pick

| Phase | Time | What happens |
|---|---|---|
| ready | 0.5 s | Both hands 0.30 m in front of their shoulders, 0.15 m over the table, fingers open |
| above | 1.5 s | The working hand goes 0.10 m behind the grasp point, along the gripper axis |
| down | 1.0 s | The hand goes to half the height of the object, at most 5 cm above its bottom |
| close | 0.8 s | The finger target goes 0.4 rad past closed, so the fingers squeeze |
| lift and hold | 2.5 s | The hand goes up 0.10 m and holds |

The hand comes to the object along the gripper axis. It starts 0.10 m behind the grasp point, or 0.06 m if 0.10 m is out of reach.
So the open fingers slide around the object and never land on its top.
The IK tries a gripper straight down first, then tilts of 15, 30 and 45 degrees toward the target. A tilt reaches farther.
The lift adds the weight of the object to the gravity feed-forward of the arm. The controller knows the mass from the physics stage.

The stage checks success after 1 s of hold. The object touches only the gripper of the working arm: its fingers or its palm.
Its centre of mass is at least 0.03 m above its start, and within 0.06 m of the grip site.

<p align="center">
  <img src="assets/openarm_pick.png" alt="Five pictures of one pick in the synthetic tabletop scene: ready, above the red tin, down, fingers closed, tin lifted and held." width="920">
</p>

*Read from left to right: one scripted pick of the red tin, seed 0 of the truth scene.*

## 3. Prerequisites

| Item | Value |
|---|---|
| Submodules | `git submodule update --init third_party/openarm third_party/openarm_description third_party/openarm_mujoco` |
| Python | The core environment of the testbed: `bash real2sim2real/envs/core.sh` (CPython 3.12, MuJoCo 4.0.1) |
| GPU stages | `bash real2sim2real/envs/gsplat.sh` and `bash real2sim2real/envs/seg.sh`, one GPU with 24 GB or more |
| URDF test | `pixi` on the path; the test runs `pixi exec uv run --with xacro==2.2.0` (no ROS needed) |
| Data folder | `$IMV_DATA` (default `~/imv_data`). Scenes go to `$IMV_DATA/real2sim2real/scenes/` |

### 3.1 How to film your room

The video is the only input. Its quality decides the quality of the scene.

| Do | Why |
|---|---|
| Walk slowly around the table, once, in 30 to 60 s | COLMAP needs each spot of the table in many frames, from different sides |
| Keep the phone at chest height, tilted down 30 to 45 degrees | The camera sees the table top, the objects and a bit of the floor |
| Show the floor in some frames | The floor sets the height zero. Without it, add `--no-floor` and your table height |
| Use even, bright light; no direct sun on the table | Hard shadows and glare change the colours between frames; the matching then fails |
| Put 3 to 6 objects on the table, at least 5 cm apart | The masks keep each object apart; the arm needs room for its fingers |
| Measure the table height with a tape and note it | With `--no-floor`, `--table-height` sets the floor this far below the table |
| Leave out mirrors, glass tables and moving people | They look different from each side, so COLMAP finds no stable points |

Record in 1080p or 4K, at 30 frames per second. The capture stage keeps 150 frames, evenly spread.

## 4. Quickstart

Run each block from the repository root.

1. Build the truth scene and put OpenArm into it, on a CPU. Expected last line: `{"target_reachable": true, "reach_either": 0.376984126984127, "picks": "10 of 10"}` after about 1 min.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl PYTHONPATH=$PWD "$IMV_DATA/real2sim2real/envs/core/bin/python" -m real2sim2real.openarm.run --truth-scene
```

2. Run the pick benchmark on all cores. Expected: one line per friction, for example `friction upstream 1.0: 46 of 50`. It takes 7 s on 64 cores.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl PYTHONPATH=$PWD "$IMV_DATA/real2sim2real/envs/core/bin/python" -m real2sim2real.openarm.benchmark \
  --scene "$IMV_DATA/real2sim2real/scenes/openarm_truth" --episodes 50
```

3. Make the synthetic test video. Expected: a 60-frame MP4 and a `.truth.json` beside it.

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl PYTHONPATH=$PWD "$IMV_DATA/real2sim2real/envs/core/bin/python" -m real2sim2real.openarm.synthetic_video \
  --out "$IMV_DATA/real2sim2real/videos/tabletop_synthetic.mp4"
```

4. Run the whole chain on a video, on a GPU node. Without `VIDEO`, the job makes the synthetic video itself.

```bash
sbatch real2sim2real/slurms/r2s_openarm.sh
```

5. Run it on your own video. Replace the file name, the labels and the table height with yours.

```bash
sbatch --export=ALL,VIDEO=$HOME/my_room.mp4,LABELS="wooden table|red mug|blue box",TARGET=mug,TABLE_HEIGHT=0.74 \
  real2sim2real/slurms/r2s_openarm.sh
```

On a workstation with a GPU, the same run is one command:

```bash
IMV_DATA=${IMV_DATA:-$HOME/imv_data}
MUJOCO_GL=egl PYTHONPATH=$PWD "$IMV_DATA/real2sim2real/envs/core/bin/python" -m real2sim2real.openarm.run \
  --video "$HOME/my_room.mp4" --labels "wooden table" "red mug" "blue box" --target mug --table-height 0.74
```

Name the table first in `--labels`. The target word must occur in one label.
Choose words that fit only one thing in the room. If a yellow picture hangs on the wall, "yellow block" can match it too.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`openarm-r2s-scenes`](https://huggingface.co/datasets/anatolicvs/openarm-r2s-scenes/tree/a96a337bcddee44bde88b5a423ad82d9f6904fc6) | Both scenes: exact shapes, and rebuilt from the video | 0.04 GB |

Each link points to one fixed commit. Download it, then check the SHA-256 of each file:

```bash
hf download anatolicvs/openarm-r2s-scenes --repo-type dataset --revision a96a337bcddee44bde88b5a423ad82d9f6904fc6 \
  --local-dir openarm_r2s_scenes
```

The check prints the number of files and `0 problems`.
The published video scene is the scene "video" of section 6.
The [browser playground](https://huggingface.co/spaces/anatolicvs/real2sim2real-playground) runs both scenes without an installation.

## 5. API/Interface

### 5.1 Commands

| Command | Does | Output |
|---|---|---|
| `python -m real2sim2real.openarm.run --video FILE.mp4 --labels ... --target WORD` | The whole chain on a video | `real2sim2real/results/openarm_<video name>.json` |
| `python -m real2sim2real.openarm.run --video FILE.mp4 --poses poses.lingbot` | The same chain. A network finds the first camera path. Use it if COLMAP places few frames or the path jumps (GPU) | the same summary |
| `python -m real2sim2real.openarm.run --photos FOLDER --poses poses.vggt --labels ... --target WORD` | The same chain on a few photos ([how many you need](../README.md)). The weights of VGGT are for research and teaching only | `real2sim2real/results/openarm_<folder name>.json` |
| `python -m real2sim2real.openarm.run --truth-scene` | The synthetic scene with exact assets, then OpenArm | `real2sim2real/results/openarm_truth.json` |
| `python -m real2sim2real.openarm.run ... --from-stage robot.openarm` | Only the stages from this plugin on | the same summary |
| `python -m real2sim2real.openarm.benchmark --scene DIR` | 50 picks at five finger frictions | `real2sim2real/results/openarm_benchmark_<scene>.json` |
| `python -m real2sim2real.openarm.synthetic_video --out FILE.mp4` | The test video and its truth | `FILE.mp4`, `FILE.truth.json` |
| `python real2sim2real/openarm/urdf.py DESCRIPTION PRESET OUT.urdf` | The URDF of a preset, without ROS | `OUT.urdf` |
| `python real2sim2real/openarm/figures.py [SCENE]` | The tile figure; with a scene, also the pick strip | `assets/openarm_chain.*`, `assets/openarm_pick.png` |

### 5.2 Parameters of the robot stage (`plugins.yaml`)

| Key | Default | Effect |
|---|---|---|
| `shoulder_above_m` | 0.25 | Shoulder height over the table top. Lower reaches farther over the table; higher sees more |
| `back_m` | 0.16 | Distance of the stand behind the table edge. The base plate reaches 0.127 m forward |
| `reach_step_m` | 0.05 | Grid step of the reach map. The 5 cm map of a 0.9 m x 0.7 m table took 35 s in the truth run |
| `settle_s` | 2.0 | Physics time of the settle test with the robot |

### 5.3 Use the robot in your own code

```python
import mujoco
import numpy as np
from real2sim2real.robots import openarm as O

world = mujoco.MjSpec()
world.attach(O.robot_spec(), prefix=O.PREFIX, frame=world.worldbody.add_frame())  # ArmIK expects this prefix
model = world.compile()                   # pedestal, both arms, 16 servos, grip sites
ik = O.ArmIK(model, "right")
q, ok = ik.solve([0.40, -0.15, 0.60], O.grasp_frame([1.0, 0.0], np.radians(45)), O.REST)
```

## 6. Verification

### 6.1 Benchmark

The pick benchmark: 50 episodes per row. Seed 0 is the scene as built; seeds 1 to 49 move the target by up to 3 cm.
The friction rows are the control. They set the sliding friction of every hand part, from the forearm to the finger tips.
A slippery hand must lose the object; otherwise something other than friction holds it.

| Scene | Hand friction | Picks | Wilson 95 % | Failures | Source |
|---|---|---|---|---|---|
| truth | 1.0 (upstream) | 46 of 50 | 0.812 to 0.968 | 4 out of reach | `results/openarm_benchmark_openarm_truth.json` |
| truth | 0.2 | 46 of 50 | 0.812 to 0.968 | 4 out of reach | same file |
| truth | 0.05 | 46 of 50 | 0.812 to 0.968 | 4 out of reach | same file |
| truth | 0.02 | 0 of 50 | 0.000 to 0.071 | 46 not lifted, 4 out of reach | same file |
| truth | 0.01 | 0 of 50 | 0.000 to 0.071 | 46 not lifted, 4 out of reach | same file |
| video | 1.0 (upstream) | 46 of 50 | 0.812 to 0.968 | 4 out of reach | `results/openarm_benchmark_video_synthetic.json` |
| video | 0.2 | 24 of 50 | 0.348 to 0.615 | 22 not lifted, 4 out of reach | same file |
| video | 0.05 | 0 of 50 | 0.000 to 0.071 | 46 not lifted, 4 out of reach | same file |
| video | 0.02 | 0 of 50 | 0.000 to 0.071 | 46 not lifted, 4 out of reach | same file |
| video | 0.01 | 0 of 50 | 0.000 to 0.071 | 46 not lifted, 4 out of reach | same file |
| video, aligned depth | 1.0 (upstream) | 44 of 50 | 0.762 to 0.944 | 6 out of reach | `results/openarm_benchmark_video_synthetic_aligned_depth.json` |
| video, aligned depth | 0.2 | 43 of 50 | 0.738 to 0.930 | 1 not lifted, 6 out of reach | same file |
| video, aligned depth | 0.05 | 43 of 50 | 0.738 to 0.930 | 1 not lifted, 6 out of reach | same file |
| video, aligned depth | 0.02 | 0 of 50 | 0.000 to 0.071 | 44 not lifted, 6 out of reach | same file |
| video, aligned depth | 0.01 | 0 of 50 | 0.000 to 0.071 | 44 not lifted, 6 out of reach | same file |

The friction rows of the truth scene follow one rule. The pads hold the object while friction times squeeze force exceeds its weight.
The tin weighs 2.45 N. With friction 1.0 the fingers squeeze it with 134 N in total. With 0.05 they squeeze with 78 N (mean of the successful picks, same file).
At 0.05 the friction force is 0.05 x 78 N = 3.9 N: above the weight, so the tin stays.
At 0.02 the fingers would need 123 N, and the gripper does not reach it on a slippery surface. Every pick fails.

With the robot's own pads the three scenes give 46, 46 and 44 of 50 picks.
With slippery pads the scene "video" is worse. At friction 0.2 it gives 24 picks against 46, and at 0.05 none against 46.
Its depth maps cause most of this gap. They lie half a pixel beside the photos, and that changes the hulls.
The scene "video, aligned depth" comes from the same photos, masks and splat, but its depth maps match the photos.
It gives 43 of 50 picks at friction 0.2 and at 0.05. With the old depth maps, the same code gives 23 and 0 (same file).
`recon.splat_depth` tests on the photos which camera matrix fits the splat. So a new run gives aligned depth maps.

### 6.2 The video chain on the synthetic test video

The test video is a hand-held orbit around the synthetic table: 60 frames, 640 x 480, 10 frames per second.
Each wall of the room has its own gray pictures. If all four walls look the same, a pose program can confuse the sides of the room.
Its truth file says: table 0.74 m high, tin 0.07 m wide and 0.12 m tall, 0.25 kg.
The stage numbers come from one run on one H200 (job 26346785). It is the scene "video" of section 6.1.

| Stage | Result | Truth |
|---|---|---|
| poses.colmap | 60 of 60 frames placed, 0.51 px mean error, focal length 467.3 px in 13 s. The camera path is 3.8 mm off (RMS, after alignment) | focal length 467.0 px |
| metric.mono_depth | Floor from the lowest plane | none |
| recon.gsplat | 36.1 dB PSNR, depth AbsRel 0.030, 47 s | none |
| segment.florence_sam2 | All 5 labels found in all 60 frames. 94 % of the tin pixels are on the tin | 5 objects |
| assets.hull_visible | 5 objects, table top at 0.742 m. Tin points 0.092 x 0.082 x 0.127 m; tin hull 0.142 m tall, 0.321 kg | table 0.74 m; tin 0.07 x 0.07 x 0.12 m, 0.25 kg |
| export.mujoco_urdf | 4 movable bodies; they move 5.7 µm at most in the 5 s settle test | none |
| robot.openarm | Target reachable; reach map 34.4 % of the table top | none |
| demos.openarm_pick | 9 of 10 picks; 1 out of reach | none |

The tin hull is taller than the tin. The hull fills the gap between the lowest seen points and the table.
Its volume is 7.1e-4 m3 against 4.6e-4 m3 for the real tin (`assets_report.json` of the scene).
The label word "tin" gives the density of a metal container, 450 kg/m3 (`plugins/segment_assets.py`, `MATERIALS`).
So the hull weighs 0.321 kg, 28 % more than the tin.
The pick still works with the robot's own pads. Their squeeze force (101 N in total) is far above the weight.

One setting of the chain matters for a room video:

| Setting | Without it | With it |
|---|---|---|
| `floor_plane: lowest` of `metric.mono_depth` | The floor is the largest plane, so the stage can take it for the table. In an earlier run the table top landed at 1.39 m (job 26326894) | The lowest plane is the floor; the table top lands at 0.742 m |

### 6.3 Checks

| Check | Command | Expected |
|---|---|---|

## 7. Limits

| Limit | Effect |
|---|---|
| One arm reaches about 0.45 m forward at grasp height | Objects deep on a large table stay out of reach. The reach map shows which ones |
| A script drives the pick; no policy learns it | It proves the scene and the gripper work. A policy (as in `real2sim2real/policy/`) is the next step |
| Hulls are convex | The hull fills a mug handle or a bowl opening |
| Simulation only | No result here says anything about a real OpenArm |
