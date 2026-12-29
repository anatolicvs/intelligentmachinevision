# RoboSplat on the SO-101: One Demonstration Becomes Many through a Gaussian Splat

RoboSplat (RSS 2025) takes one teleoperated demonstration and makes thousands of new ones.
It builds a 3D Gaussian splat of the real scene and edits the splat in 3D.
The robot moves in the splat by forward kinematics, so no physics simulator is in the loop.
This lesson runs the upstream code once, then builds the method again for the SO-101 arm in MuJoCo.
Here the MuJoCo render plays the real world: the policy trains on splat images and runs in MuJoCo.
So every result is an exact closed-loop measurement, with seeds and intervals.
One Slurm job does all of it, from the captures to the result tables.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Paper | S. Yang et al., "Novel Demonstration Generation with Gaussian Splatting Enables Robust One-Shot Manipulation", RSS 2025, [arXiv 2504.13175](https://arxiv.org/abs/2504.13175) |
| Upstream | [RoboSplat](https://github.com/Sage-PhysicalAI/RoboSplat/tree/372c9c735555ea79ffab1361afd4ca20f4ff1105), a plain clone in `third_party/RoboSplat`, commit `372c9c7`, Apache-2.0 (its vendored Inria rasterizer: research only) |
| Renderer of this lesson | [gsplat](https://github.com/nerfstudio-project/gsplat) 1.5.3, Apache-2.0 |
| Robot and task | MuJoCo Playground `SO101PickCube`: lift a cube to a fixed goal 15 cm above the table |
| The one source demonstration | The PPO expert of [`vla/nemotron_vla`](../../vla/nemotron_vla/README.md) at one cube pose, recorded in MuJoCo |
| Pipeline | [`slurms/robosplat.sh`](../../slurms/robosplat.sh): 6 stages on one whole GPU node; [`slurms/robosplat_upstream.sh`](../../slurms/robosplat_upstream.sh): the upstream check |
| Results | [`results/results.md`](results/results.md), [`results/results.json`](results/results.json), figures in [`figures/`](figures/) |

On new cube poses, the policy trained on 200 generated demonstrations succeeds in 36 % of 150 episodes.
The policy trained on 200 real demonstrations succeeds in 31 %. The intervals overlap.
Under a new camera, light, table or object shape, the generated demonstrations give 29 %, 36 %, 22 % and 17 %.
The real demonstrations with 2D augmentation give 15 %, 20 %, 2 % and 5 %.
The one source demonstration with 2D augmentation gives 0 % on every axis.
Section 6 has all rates with their intervals.

### 1.2 The innovation, in simple steps

A policy that sees one demonstration learns one cube pose, one light and one camera.
More real demonstrations cost robot time: about 19 s each in the paper (Tab. 1).
2D augmentation changes the pixels only. It cannot show the cube at a new place with the arm reaching for it.
RoboSplat changes the 3D scene, then renders it. The new images and the new actions agree by construction.

<p align="center">
  <img src="assets/flow_il-robosplat-idea.png" alt="Many views of the scene (here: MuJoCo renders) give a 3D Gaussian splat (splat.py). Each Gaussian gets a label: a robot link, the cube or the background. One source demonstration (collect.py source) gives the key poses in the cube frame: grasp, pre-grasp, lift. For a new cube pose, the key poses move with the cube; inverse kinematics and a robot run (generate.py) give the joint positions q(t) and the actions a(t). The Gaussians of each link move by FK(q(t)) FK(q_rest)^-1, the cube is placed, and it follows the gripper after the grasp. Edits of light, camera and table texture (render.py) give new images. The new images and the actions make a generated demonstration, which trains the policy (train.py)." width="920">
</p>

*The top row edits the 3D scene, the lower row moves the robot. The joints and actions go up into the scene and on to the generated demonstration.*

The steps, one action each:

1. Render many views of the scene with known camera poses.
2. Fit a 3D Gaussian splat to the views.
3. Give each Gaussian a label: one of the 8 robot bodies, the cube, or the background.
4. Record one demonstration: the expert picks the cube at one pose.
5. Find its key poses: the grasp, the pre-grasp above it, the lift.
6. Write the grasp pose in the cube frame. This is the equivariance step: the grasp moves with the cube.
7. Sample a new cube pose. Move the key poses with the cube.
8. Solve inverse kinematics for each key pose. Join them with smooth joint paths.
9. Run the robot alone in physics. Record its joint positions and actions.
10. Move the Gaussians of each link to its new pose. Put the cube Gaussians at the new cube pose.
11. After the gripper closes, move the cube Gaussians with the gripper.
12. Change the light, the camera or the table texture, if the variant asks for it.
13. Render the images. The images and the actions form one new demonstration.

The figure shows the one source demonstration (left column) and six generated demonstrations:

![One demonstration becomes many](figures/one_demo_to_many.png)

*Side camera at the control steps 0, 40 and 120, from top to bottom. Left column: the source demonstration, MuJoCo images.
Columns 2 to 4: splat images of `gen_pose`, a new cube pose. Columns 5 to 7: splat images of `gen_full`.
Each frame of `gen_full` takes each edit of light, camera and table with probability 0.5.*

### 1.3 Source rule

Each number in this file comes from a file in [`results/`](results/) or from a command in section 10.
Each claim about the paper names a line of its arXiv LaTeX source (version 1), for example `L166`.
Each claim about upstream code names the file and the line at commit `372c9c7`.

## 2. Terms

| Term | Meaning here |
|---|---|
| MuJoCo world | `SO101PickCube` in CPU MuJoCo with two fixed cameras. It plays the real world |
| Expert | The PPO policy of `vla/nemotron_vla`. It sees the cube state, not images |
| Source demonstration | The one expert demonstration at cube pose (0.275, 0, 0°) that the method starts from |
| Real demonstration | An expert demonstration with MuJoCo images. It plays a teleoperated demonstration |
| Generated demonstration | A demonstration that this lesson makes: planned actions plus splat images |
| Splat | The trained set of 3D Gaussians: one for the scene (robot and floor), one for the cube |
| Splat image | An image that gsplat renders from the splat |
| MuJoCo image | An image that the MuJoCo renderer makes |
| Gap | The difference between a splat image and a MuJoCo image of the same state: PSNR and LPIPS |
| Edit | A change of the splat before rendering: light, camera pose, table texture |
| 2D augmentation | Random image changes during training: affine warp, brightness, contrast, saturation, colour gains |
| Source | The data of one policy: `one_2d`, `gen_pose`, `gen_full`, `real`, `real_2d`, `mix` (section 3.2) |
| Axis | One test condition of the evaluation: `pose`, `camera`, `lighting`, `table`, `shape` (section 3.3) |
| Episode | One closed-loop run in the MuJoCo world: 300 control steps at 50 Hz |
| Success | The cube centre is within 5 cm of the goal at the last step |
| Wilson interval | A 95 % interval for a success rate from k successes in n episodes |

## 3. Core Architecture

### 3.1 The pipeline

<p align="center">
  <img src="assets/flow_il-robosplat-pipeline.png" alt="Stage 1, world, runs on the CPU in the Playground environment: meta (the action map and scene facts), source (1 expert demonstration), capture (240 scene views and 120 cube views with RGB, depth, body labels and camera poses). Stage 2, data, runs three jobs in parallel: real (440 expert attempts, the successes kept, CPU), plan (480 new cube poses, IK, robot runs, CPU) and splat (the scene on GPU 0, the cube on GPU 1). Stage 3, images, uses all GPUs: render gen_pose (200) and gen_full (400) in shards, the gap of a splat image against a MuJoCo image, and the expert reference episodes on the CPU. Stage 4 trains 36 policies with several processes per GPU. Stage 5 evaluates 5 axes x 50 episodes on all cores with EGL on all GPUs, and in parallel a headlight ablation of the gap. Stage 6 writes results.json and results.md." width="920">
</p>

*Read along the middle row, then down: each arrow joins two stages. The three jobs in frame 2 run in parallel; frame 3 uses all GPUs.*

Two Python environments are necessary. MuJoCo Playground locks its own JAX, torch and MuJoCo.
The splat side needs torch 2.4 with CUDA 12.4 for the gsplat wheel. One process cannot hold both.
The two sides share files only: `.npz` demonstrations, `.pt` splats and policies, `.json` summaries.

| File | Does | Runs in |
|---|---|---|
| [`pins.py`](pins.py) | All settings, seeds and the evaluation protocol, fixed before the first result | both |
| [`cameras.py`](cameras.py) | Look-at camera pose in the MuJoCo convention, pinhole intrinsics, camera jitter | both |
| [`world.py`](world.py) | The MuJoCo world: reset at a cube pose, step, render, light, floor texture, cylinder | Playground env |
| [`collect.py`](collect.py) | The source demonstration, the real demonstrations, the multi-view captures | Playground env |
| [`kinematics.py`](kinematics.py) | Yaw folding, min-jerk paths, damped least-squares IK with a null-space orientation term | both |
| [`generate.py`](generate.py) | One demonstration to many: key poses, IK, robot run, cube attachment | Playground env |
| [`splat.py`](splat.py) | gsplat training with depth loss, link labels, re-posing by FK, edits, the `Scene` renderer | lesson env |
| [`textures.py`](textures.py) | Procedural table textures (checker, stripes, blobs, noise) | both |
| [`render.py`](render.py) | Splat images of the generated demonstrations, the gap, the one-to-many figure | lesson env |
| [`policy.py`](policy.py) | The policy (one network for every source) and temporal ensembling | both |
| [`train.py`](train.py) | Trains one policy on one source, with or without 2D augmentation | lesson env |
| [`evaluate.py`](evaluate.py) | Closed-loop episodes in the MuJoCo world on the 5 axes | Playground env |
| [`report.py`](report.py) | Pooled success rates, Wilson intervals, the tables | either |
| [`launch.py`](launch.py), [`parallel.py`](parallel.py) | Commands over the GPUs of a node; a process pool with one EGL device per worker | either |
| [`upstream/check.py`](upstream/check.py) | The upstream run: `generate_demo.py` on a small grid, Inria rasterizer against gsplat | upstream env |

### 3.2 The six data sources

All policies have the same network, the same training steps and the same seeds. Only the data changes.

| Source | Demonstrations | Images | 2D augmentation |
|---|---|---|---|
| `one_2d` | The one source demonstration | MuJoCo | yes |
| `gen_pose` | 200 generated, new cube poses only | splat, no edits | no |
| `gen_full` | 200 generated (400 in the scaling runs) | splat, each frame takes each edit with probability 0.5 | no |
| `real` | 200 real (expert at new cube poses) | MuJoCo | no |
| `real_2d` | 200 real | MuJoCo | yes |
| `mix` | 100 real + 100 `gen_full` | both | no |

`real` is the upper reference: the method tries to reach it without a robot in the loop.
`real_2d` is the paper's main baseline: real demonstrations plus 2D augmentation (L166).

### 3.3 The evaluation protocol

`pins.py` fixed the protocol before the first policy existed. The protocol did not change after a result.

| Axis | What changes in the MuJoCo world | Episodes |
|---|---|---|
| `pose` | Cube pose: x 0.20 to 0.35 m, y −0.10 to 0.10 m, yaw ±180° | 50 per seed |
| `camera` | Both cameras move: look-at ±3 cm, distance ±10 cm, azimuth ±20°, elevation ±6° | 50 per seed |
| `lighting` | Dark, bright, green, yellow, or red and blue flashing at about 4 Hz, in turn | 50 per seed |
| `table` | One of 5 held-out floor textures, in turn | 50 per seed |
| `shape` | A cylinder of the cube's colour and size takes the place of the cube | 50 per seed |

- Each episode starts from the seed `EVAL_SEED + i`. All policies see the same 50 start states per axis.
- Each axis also samples a new cube pose. So every axis also tests the pose.
- 3 training seeds × 50 episodes give 150 episodes per source and axis.
- A table cell gives the pooled rate and the Wilson interval on the 150 episodes. The range of the 3 seed rates follows in parentheses.

### 3.4 RoboSplat on the SO-101: what maps to what

| Part | RoboSplat (paper, code) | This lesson |
|---|---|---|
| Scene capture | Photos of the real scene | 240 MuJoCo renders at 256 × 256 with depth and body labels |
| Frame alignment | ICP, then a differentiable mask loss (L265-295) | Not needed: MuJoCo gives the exact camera poses |
| Link labels | Distance of each Gaussian to the points of each link (L297-303) | The label of the nearest labelled depth point. A Gaussian farther than 1 cm × (1 + 2 r) drops out (r: distance to the robot in m) |
| Re-posing | `T_fk(q) T_fk(q_rest)⁻¹` per link (L314); SH not rotated in code (`gaussian_util.py:503-524`) | The same transform on means and rotations; SH (degree 3) not rotated, as upstream |
| Key poses | Gripper toggles (`generate_demo.py:42-45`) | Closest approach before the lift (grasp); pre-grasp 4 cm above; lift 5 cm |
| Pose transform | Key poses move with the object; gripper yaw folds by 2-fold symmetry (L739-749) | Grasp pose fixed in the cube frame; cube yaw folds by 4-fold symmetry into ±45° |
| Joint path | mplib planner, run in SAPIEN (`robot_util.py:307-337`) | Own DLS IK, min-jerk joint paths, robot run in MuJoCo physics |
| Grasp | Object follows the end-effector translation (`generate_demo.py:134-142`) | Cube follows the full gripper pose from the close step |
| Lighting edit | Channel scale U(0.3, 1.8), offset U(−0.3, 0.3), noise N(0, 0.1²) (L375-379) | The same formula on the base colour |
| Camera edit | Δr 0.2 m, Δθ = Δφ = 30°, look-at 0.1 m (Tab. 3) | Smaller: distance ±12 cm, azimuth ±25°, elevation ±8°, look-at ±4 cm |
| Appearance edit | COCO images on Gaussian planes (L364-370) | 64 procedural textures on a Gaussian floor plane (no image license) |
| Object type, embodiment | TRELLIS meshes, UR5e Gaussians (L337-359) | The `shape` axis tests an unseen cylinder |
| Policy | ResNet-18 + GPT-2 transformer, 128 × 128, chunk 10, temporal ensembling (L386-398) | Small CNN + spatial softmax + MLP, 128 × 128, chunk 10, temporal ensembling |
| Test | Real Franka, 30 trials per task and setting (L888-893) | MuJoCo, 150 episodes per source and axis, Wilson intervals |

## 4. Prerequisites

| Need | Value |
|---|---|
| GPU | Compute capability 8.0 or higher (A100, L40S, H100, H200), for bf16 training. The run used one node with 4 GPUs |
| CPU | All cores of the node. The pipeline asks Slurm for 96 cores per task |
| Disk | About 30 GB in `$ROBOSPLAT_ROOT` (default `$IMV_DATA/robosplat`). The upstream check writes 215 GB more in `upstream_runs/` |
| Internet | Only for the install. The job runs offline |
| Tools | git, `pixi` (it runs `uv`), EGL for rendering without a display |
| Submodules | `third_party/mujoco_playground`, `third_party/mujoco_menagerie` |
| Clone | `third_party/RoboSplat`, for the upstream check only (section 5, step 5) |
| Other lesson | `vla/nemotron_vla`: its Playground environment and its PPO expert `expert/seed0/model_999.pt` |

## 5. Quickstart

From the repository root:

```bash
# 1. The Playground environment and the expert, one time (internet; see vla/nemotron_vla/README.md, section 5)
bash vla/nemotron_vla/install_env.sh
# 2. The lesson environment and the LPIPS weights, one time (internet)
bash imitation_learning/robosplat/install.sh
# 3. Tests (seconds), in the lesson environment
R=${ROBOSPLAT_ROOT:-$IMV_DATA/robosplat}
env -u PYTHONPATH PYTHONNOUSERSITE=1 $R/venv_lesson/bin/python -m pytest -q imitation_learning/robosplat/tests
# 4. The full run (hours, one whole GPU node)
sbatch slurms/robosplat.sh
# 5. The upstream check, with its own clone and environment
git clone https://github.com/Sage-PhysicalAI/RoboSplat.git third_party/RoboSplat
git -C third_party/RoboSplat checkout 372c9c735555ea79ffab1361afd4ca20f4ff1105
bash imitation_learning/robosplat/upstream/install.sh
sbatch slurms/robosplat_upstream.sh
```

Each stage writes a marker file in `$ROBOSPLAT_ROOT/markers/`. A new job skips the finished stages.
Delete a marker and the stage output to run a stage again.

### Published files

| Repository | Content | Size |
|---|---|---|
| [`so101-robosplat-mujoco`](https://huggingface.co/anatolicvs/so101-robosplat-mujoco) | Trained policies, one folder for each run | 0.15 GB |
| [`so101-robosplat-demos`](https://huggingface.co/datasets/anatolicvs/so101-robosplat-demos) | Demonstrations: MuJoCo renders and splat-generated variants | 15.8 GB |

Download the policies, and the real demonstrations as one part of the data set:

```bash
hf download anatolicvs/so101-robosplat-mujoco --local-dir so101_robosplat_mujoco
hf download anatolicvs/so101-robosplat-demos --repo-type dataset --include "real/*" --local-dir so101_robosplat_demos
```

Without `--include`, the second command gets all 15.8 GB.

## 6. Results

Slurm 26189506 made these numbers in 2 h 17 min on one node with 4 H200 NVL GPUs ([`results/results.md`](results/results.md)).
Each cell gives the success rate in percent on 150 episodes and the 95 % Wilson interval.
The range of the 3 seed rates follows in parentheses.

| Source | `pose` | `camera` | `lighting` | `table` | `shape` |
|---|---|---|---|---|---|
| `one_2d` | 0 [0, 2] (0–0) | 0 [0, 2] (0–0) | 0 [0, 2] (0–0) | 0 [0, 2] (0–0) | 0 [0, 2] (0–0) |
| `gen_pose` | 9 [6, 15] (2–16) | 0 [0, 2] (0–0) | 0 [0, 2] (0–0) | 0 [0, 2] (0–0) | 1 [0, 4] (0–2) |
| `gen_full` | 36 [29, 44] (26–48) | 29 [23, 37] (18–42) | 36 [29, 44] (32–40) | 22 [16, 29] (20–24) | 17 [12, 23] (10–22) |
| `real` | 31 [24, 39] (28–36) | 7 [4, 12] (4–10) | 7 [4, 13] (6–10) | 0 [0, 2] (0–0) | 5 [2, 9] (2–8) |
| `real_2d` | 25 [19, 33] (18–36) | 15 [10, 22] (14–16) | 20 [14, 27] (18–22) | 2 [1, 6] (0–6) | 5 [2, 9] (2–10) |
| `mix` | 23 [17, 30] (18–30) | 8 [5, 13] (4–10) | 9 [6, 15] (4–14) | 9 [6, 15] (6–14) | 5 [3, 10] (4–8) |

- On the `pose` axis, `gen_full` and `real` do not differ: their intervals overlap.
- On the four other axes, `gen_full` has the highest rate. Its interval overlaps the interval of no other source.
- The edits carry this result. `gen_pose` has no edits and gets 0 or 1 % on these four axes.
- The expert sees the cube state. It succeeds in 50 of 50 episodes on `pose` and in 41 of 50 on `shape`.

More demonstrations, on the `pose` axis:

| Demonstrations | `gen_full` | `real` |
|---|---|---|
| 25 | 4 [2, 8] (0–8) | 11 [7, 17] (2–18) |
| 100 | 21 [15, 28] (18–22) | 23 [17, 31] (18–30) |
| 200 | 36 [29, 44] (26–48) | 31 [24, 39] (28–36) |
| 400 | 50 [42, 58] (48–52) | 31 [24, 38] (26–36) |

The rate of `gen_full` grows up to 400 demonstrations, all from the one source demonstration.
The rate of `real` stays at 31 % from 200 to 400 demonstrations.

## 7. The gap between splat images and MuJoCo images

`render gap` puts the splat into the recorded states of 21 episodes.
It compares 5,250 frames of each camera with the MuJoCo images ([`results/results.json`](results/results.json), `gap`).

| Light in the MuJoCo world | Camera | PSNR | LPIPS |
|---|---|---|---|
| Two fixed lights (all results of section 6) | side | 27.0 dB | 0.098 |
| Two fixed lights (all results of section 6) | front | 26.3 dB | 0.105 |
| The fixed lights and MuJoCo's headlight | side | 27.8 dB | 0.047 |
| The fixed lights and MuJoCo's headlight | front | 26.5 dB | 0.067 |

On 30 test views of the resting scene, the splat reaches 37.6 dB.
The headlight moves with the camera. A real camera has no such lamp, so the world turns it off ([`pins.py`](pins.py)).

![MuJoCo images beside splat images](figures/gap_mujoco_vs_splat.png)

*Side camera (left pair) and front camera (right pair). Each pair: the MuJoCo image, then the splat image of the same state.
Top row: the first frame. Bottom row: the gripper carries the cube.*

## 8. The upstream code with gsplat

Slurm 26188918 ran upstream `generate_demo.py` unchanged, one time with its Inria rasterizer and one time with gsplat
([`results/upstream_check.json`](results/upstream_check.json)). Both runs use the same Gaussians and the same seed.

| Check | Result |
|---|---|
| One scene of 370,942 Gaussians, two cameras, 640 × 480 | PSNR 81.1 and 83.0 dB, at most 2 of 255 levels difference |
| Time for one image | Inria 2.1 and 2.2 ms, gsplat 1.6 and 1.5 ms |
| Demonstrations without edits, 18 image sequences | PSNR 78.0 dB or higher, at most 2 levels difference |
| Demonstrations with light or appearance edits, 16 sequences | PSNR 63.3 dB or higher |
| Demonstrations with camera edits, 16 sequences | PSNR 30.9 to 77.0 dB. In each sequence, at most 0.6 % of the pixels differ by more than 8 levels |
| Actions of all 50 sequences | Equal |
| 32 processes on each of 4 H200 NVL GPUs | gsplat 2.33 and Inria 2.20 demonstrations per second |

## 9. API/Interface

Run each command from the repository root. `PG` is the Playground Python, `PL` the lesson Python.

| Command | Output in `$ROBOSPLAT_ROOT` |
|---|---|
| `$PG -m imitation_learning.robosplat.collect meta` | `data/world.json`: action map, ids, the action scale |
| `$PG -m imitation_learning.robosplat.collect source` | `data/source/ep_0000.npz` |
| `$PG -m imitation_learning.robosplat.collect real --n 440 --workers 46` | `data/real/ep_*.npz` (successes), `summary.json` |
| `$PG -m imitation_learning.robosplat.collect capture` | `capture/{scene,cube}.npz`: RGB, depth, labels, camera poses |
| `$PG -m imitation_learning.robosplat.generate plan --n 480 --workers 46` | `data/gen_plan/ep_*.npz`, `summary.json` with the kept list |
| `$PL -m imitation_learning.robosplat.splat train --what scene --steps 15000 --batch 16` | `splat/scene.pt`, `splat/scene.json` |
| `$PL -m imitation_learning.robosplat.render demos --variant full --shard 0 --shards 4` | `data/gen_full/ep_*.npz` |
| `$PL -m imitation_learning.robosplat.render gap --real 20` | `results/gap.json`; `figures/gap_mujoco_vs_splat.png` in the repository |
| `$PL -m imitation_learning.robosplat.train --source gen_full --n 200 --seed 0` | `runs/gen_full_n200_s0/{policy.pt,train.json}` |
| `$PG -m imitation_learning.robosplat.evaluate run --runs RUN_DIR --workers 92` | `RUN_DIR/eval_{axis}.json` |
| `$PL -m imitation_learning.robosplat.report` | `results/results.{json,md}` in the repository |

A demonstration file (`.npz`) holds these arrays for T steps:

| Key | Shape | Meaning |
|---|---|---|
| `q` | (T, 6) | Joint positions; the policy input |
| `action` | (T, 6) | Normalized actions: `ctrl = HOVER + scale · action` |
| `img_side`, `img_front` | (T, 128, 128, 3) uint8 | The two camera images |
| `cube`, `site` | (T, 4, 4) | Cube pose and gripper site pose (world frame) |
| `bodies` | (T, 8, 4, 4) | Poses of the 8 robot bodies, for re-posing the splat |
| `meta` | JSON string | Seed, cube pose, IK residuals, edits |

## 10. Verification

Two environments share the 19 tests. Run them from the repository root:

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
R=${ROBOSPLAT_ROOT:-$IMV_DATA/robosplat}
T="-m pytest -q imitation_learning/robosplat/tests"
env -u PYTHONPATH PYTHONNOUSERSITE=1 $R/venv_lesson/bin/python $T                            # 17 passed, 2 skipped
env -u PYTHONPATH PYTHONNOUSERSITE=1 third_party/mujoco_playground/.venv/bin/python $T       # 18 passed, 1 skipped
```

The lesson environment has no MuJoCo and the Playground environment has no gsplat. Each skipped test runs in the other one.

## 11. What is from upstream and what is ours

| Part | Source |
|---|---|
| The method: one demonstration, splat edits, equivariant pose transform, attachment after the grasp | Paper (L161, L314, L739-749) and upstream `generate_demo.py` |
| Lighting edit formula and its ranges | Paper (L375-379) and upstream `augment_util.py:73-87` |
| `upstream/check.py`: runs upstream `generate_demo.py` unchanged, then gsplat on the same Gaussians | Ours |
| MuJoCo world, captures, splat training with depth loss and labels, re-posing, IK, edits, policy, evaluation | Ours |
| `SO101PickCube`, the SO-101 model | MuJoCo Playground, MuJoCo Menagerie |
| The PPO expert | `vla/nemotron_vla` (ours) |

## 12. Licenses

| Material | License | In git |
|---|---|---|
| Our code in `imitation_learning/robosplat/` | Apache-2.0 (this repository) | Yes |
| RoboSplat code | Apache-2.0 (root `LICENSE`) | No. A plain clone |
| Inria `diff-gaussian-rasterization` (vendored in RoboSplat) | Inria/MPII license: research and evaluation only | No. The upstream check builds it in `$ROBOSPLAT_ROOT` |
| RoboSplat data (`data.zip`, public Google Drive folder) | No license stated | No. Only numbers of the upstream check enter `results/` |
| gsplat 1.5.3 | Apache-2.0 | No. A wheel in the lesson environment |
| LPIPS 0.1.4 (code and linear weights); torchvision 0.19.1 and its AlexNet weights | BSD (package metadata); BSD-3-Clause | No |
| MuJoCo Playground, MuJoCo Menagerie `robotstudio_so101` | Apache-2.0 | Submodule pointers only |
| Splats, demonstrations, policies of this lesson | Trained on our MuJoCo data only: Apache-2.0 | No. `$ROBOSPLAT_ROOT`; a Hub folder holds a copy of the policies |

## 13. Sources

| Source | Used for |
|---|---|
| S. Yang et al., RoboSplat, RSS 2025, [arXiv 2504.13175](https://arxiv.org/abs/2504.13175), LaTeX source v1 | Method, edit ranges, policy, real-robot numbers |
| [RoboSplat](https://github.com/Sage-PhysicalAI/RoboSplat/tree/372c9c735555ea79ffab1361afd4ca20f4ff1105), `data_aug/generate_demo.py`, `data_aug/util/{gaussian_util,augment_util,robot_util}.py` | Upstream behaviour, line references |
| B. Kerbl et al., "3D Gaussian Splatting for Real-Time Radiance Field Rendering", 2023, [arXiv 2308.04079](https://arxiv.org/abs/2308.04079) | Splat model, densification, L1 + SSIM loss |
| V. Ye et al., "gsplat: An Open-Source Library for Gaussian Splatting", JMLR MLOSS, [arXiv 2409.06765](https://arxiv.org/abs/2409.06765) | Rasterizer, `DefaultStrategy` |
| A. Mandlekar et al., "MimicGen: A Data Generation System for Scalable Robot Learning using Human Demonstrations", CoRL 2023, [arXiv 2310.17596](https://arxiv.org/abs/2310.17596) | Segment transform with replay filter (abstract, Sec. 4) |
| Z. Xue et al., "DemoGen: Synthetic Demonstration Generation for Data-Efficient Visuomotor Policy Learning", 2025, [arXiv 2502.16932](https://arxiv.org/abs/2502.16932) | One-demonstration generation on point clouds (abstract) |
| T. Z. Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (ACT), 2023, [arXiv 2304.13705](https://arxiv.org/abs/2304.13705) | Action chunks, temporal ensembling |
| S. Levine et al., "End-to-End Training of Deep Visuomotor Policies", JMLR 2016, [arXiv 1504.00702](https://arxiv.org/abs/1504.00702) | Spatial softmax |
| R. Zhang et al., "The Unreasonable Effectiveness of Deep Features as a Perceptual Metric" (LPIPS), CVPR 2018, [arXiv 1801.03924](https://arxiv.org/abs/1801.03924) | The perceptual image distance |
| E. B. Wilson, "Probable Inference, the Law of Succession, and Statistical Inference", JASA 22 (1927) | The 95 % interval |
