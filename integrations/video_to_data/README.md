# Lesson: From a Video to Robot Data in Small (`integrations/video_to_data/`)

A person shows a task to a camera. A robot with a different hand must do the same task.
[`nvidia-isaac/video_to_data`][up] is a pipeline for this: video in, robot training data out.
This lesson builds each stage of that pipeline in small, on a CPU. It measures each stage against a known answer.

## Overview

### One-page summary

A video shows where a hand and an object are. It does not show forces.
A robot hand has another shape, so the same finger positions do not give the same grip.
The pipeline has to answer one question: which robot motion does to the object what the human did?

The release answers it in three stages and one workflow that joins them.

| Item | Value |
|---|---|
| Repository | [`nvidia-isaac/video_to_data`][up], submodule `third_party/video_to_data` |
| Commit | `1e862a8984bf28474c324c1b49db99b2da7ece80` of 2026-11-12 |
| License | Apache-2.0 for source code, CC BY 4.0 for documentation ([`LICENSE`][license]) |
| Stage 1 | Video ingestion: a vision language model cuts long recordings into clips and indexes them |
| Stage 2 | Reconstruction: depth, object mask, object mesh, object pose and hand pose for each frame |
| Stage 3 | Robotic grounding: retargeting, then reinforcement learning with CHORD in a simulator |
| Output | Robot episodes in the LeRobot layout, for the training of a robot foundation model |
| New idea | CHORD: a reward that compares what contacts can do, not where they are |
| This lesson | Six small stages with the same inputs and outputs. A PPO policy on top (Task 9). 35 tests, numbers in `results/` |
| Upstream runs | FlashCHORD (Warp and JAX): tests, the reward kernels, a short training on one GPU |
| Upstream requirements | Containers, Isaac Sim or a model license for the other stages |

<p align="center">
  <img src="assets/flow_int-video-to-data-stages.png" alt="A video of a person goes through six stages. 1 Cut the clip: upstream a vision language model, here a distance rule. 2 Pixels to 3D: upstream MoGe, SAM2, SAM3D, FoundationPose and a hand tracker, here color markers and depth. 3 Retarget: upstream pink and daqp, here damped least squares. 4 Contact fingerprint: upstream a Warp kernel, here the same math in NumPy. 5 Ground in physics: upstream an RL policy with 250 M steps, here a sweep of one correction, then PPO on 6 outputs. 6 Export: the LeRobot layout, upstream and here. The result is robot data." width="690">
</p>

*Read the top row from left to right, then the lower row from left to right. Each tile names the upstream tool first and the small version of this lesson second.*

### Quick reference

| Stage | Upstream code at the pinned commit | Code of this lesson | What the small version leaves out |
|---|---|---|---|
| 0 Demonstration | A real recording, for example `reconstruction/assets/tissue_box.mp4` | [`demo.py`](demo.py), [`scene.py`](scene.py) | Real images, a real hand, clutter |
| 1 Cut the clip | [`segment_to_atomic.py` L102-L130][seg]; agent in [`video_ingestion_agent/`][via] | [`segment.py`](segment.py) | The language model that finds a task in hours of video |
| 2 Pixels to 3D | [`reconstruction/`][recon], containers with one model each | [`reconstruct.py`](reconstruct.py) | Each network: depth, mask, mesh, pose, hand |
| 3 Retarget | [`hand_kinematics.py` L30-L39][ik] | [`retarget.py`](retarget.py) | A hand with 22 joints, a quadratic program |
| 4 Contact fingerprint | [`wrench.py` L37-L75][wrench], [`contact.py` L120-L165][contact] | [`wrench.py`](wrench.py) | Nothing: the numbers agree with upstream |
| 5 Ground in physics | [`train_flash_sac.py`][train], [`virtual_rigid_object_control.py` L56-L72][voc] | [`ground.py`](ground.py) | The policy and its training |
| 6 Export | [`export_lerobot.py` L5-L16][lerobot] | [`export.py`](export.py) | Camera videos, many episodes |

### Source rule

Each fact about the release has a link to a file at the pinned commit, or names the report.
The report is "Learning Dexterous Manipulation Using Contact Wrench Guidance From Human Demonstration".
Its authors are Zhu, Liu, Jain and others at NVIDIA. [The report][chord-pdf] has the date 2026-08-14.
Each number of this lesson comes from a file in [`results/`](results/) or from a test.

### What runs where

| Part | Result | Evidence |
|---|---|---|
| Lesson, stages 0 to 6 | Ran on a CPU | [`results/results.json`](results/results.json), 31 tests |
| Upstream reward kernels on a CPU | Ran, and agree with the lesson | [`results/upstream_oracle.json`](results/upstream_oracle.json) |
| Upstream FlashCHORD tests on a GPU | Ran: 651 of 706 passed, 55 skipped, 0 failed | [`results/upstream_gpu.json`](results/upstream_gpu.json) |
| Upstream FlashSAC training, short | Ran: 20,000,768 steps in 33 min 22 s | [`results/upstream_gpu.json`](results/upstream_gpu.json) |
| Residual policy with PPO (Task 9) | Ran on 96 CPU cores: 4 rewards and helper plans, 24 seeds each | [`results/residual_ppo_1200it.json`](results/residual_ppo_1200it.json) |
| Upstream reconstruction | Needs Docker: each module is a Docker image | [`reconstruction/README.md`][recon] |
| Upstream training in Isaac Lab | Needs a machine for Isaac Sim, which needs a newer system library than this cluster has | [`README.md`][up-readme] |
| Upstream end-to-end workflow | Needs Docker, the MANO hand models and GR00T | [`docs/e2e_workflow.md`][e2e] |

Task 8 gives the details of each line.

## Core Architecture

### Data flow

| Boundary | Data | Shape | Unit and frame |
|---|---|---|---|
| Camera to stage 2 | Color video | `(57, 240, 320, 3)`, 8 bit | 10 frames each second |
| Camera to stage 2 | Depth video | `(57, 240, 320)`, 16 bit | Steps of 0.5 mm, along the camera axis |
| Camera to stage 2 | Camera matrix and pose | `K (3, 3)`, position `(3,)`, rotation `(3, 3)` | Pixels; world frame; x right, y down, z forward |
| Stage 2 to stage 3 | Keypoints of the hand | `(T, 4, 3)`: thumb, index, middle, wrist | Meters, world frame |
| Stage 2 to stages 4 and 5 | Pose of the box | Position `(T, 3)`, rotation `(T, 3, 3)` | Meters, world frame |
| Stage 1 to stage 5 | Clip | First frame, last frame + 1 | Control steps, 20 each second |
| Stage 3 to stage 5 | Joint targets of the robot | `(T, 6)`: x, y, z, yaw, left pad, right pad | Meters and radians |
| Stage 4 to stage 5 | Contacts of the human | Points and normals `(T, 3, 3)` | Meters, frame of the box, normal into the box |
| Stage 4 to stage 5 | Fingerprint of the human | `(T, 512)` | No unit; the code divides torque by the radius of the box |
| Stage 5 to stage 6 | Episode | State `(T, 13)`, action `(T, 6)` | 20 rows each second |

Upstream uses the same kinds of data at each boundary.
Its hand has 21 keypoints for each side and its reference file has 62 fields ([data card][datacard]).

### Terms

| Term | Meaning |
|---|---|
| Demonstration | One recording of a person who does the task |
| Embodiment | The body of the one who acts: a human hand, a gripper, a robot hand |
| Retargeting | To give the motion of one embodiment to another one |
| Wrench | A force and a torque together: six numbers |
| Friction cone | All forces that a contact can make without a slip |
| Fingerprint | For each of many wrench directions: the best single push of a contact set. The report calls it the support function |
| CWS reward | Contact wrench support reward: it compares two fingerprints |
| Helper | An invisible spring that pulls the object along its reference path. The report calls it the virtual object controller, VOC |
| Curriculum | A plan that makes the task harder step by step. Here: the helper gets weaker |
| Residual | A small correction that a policy adds to the retargeted motion |
| Force closure | The contacts can resist a push and a twist in each direction |

### What a large model does upstream

| Job | Upstream | Here | Consequence |
|---|---|---|---|
| Find the task in a long video | Cosmos3-Nano with a verify and refine loop ([`ingestion.yaml` L10][ingest-cfg]) | The 2 cm rule on one short clip | No search over hours of video |
| Depth of each pixel | MoGe | The depth image of the simulator, plus noise | The noise is Gaussian; real depth errors are not |
| Find the object | Grounding DINO, then SAM2 | A color test on three markers | Works only on this box |
| Shape of the object | SAM3D, a mesh without a scale | The lesson knows the box | No shape error |
| Pose of the object | FoundationPose | Best rigid fit of three points | No texture, no symmetry problem |
| Pose of the hand | A hand tracker with the MANO hand model | Three markers and one fixed offset | The hand does not turn |
| Refine all tracks | Gaussian splats and a slam camera | A moving average | No joint optimization |
| Find the residual | Reinforcement learning, 250,003,456 steps ([experiment file][exp]) | A sweep of 11 values (Task 6); PPO with 1,075,200 steps for each seed (Task 9) | One clip and 6 outputs instead of many clips and 22 joints for each hand |

## Prerequisites

| Item | Value |
|---|---|
| Environment of the lesson | `pai` of this repository: MuJoCo, NumPy, SciPy, pyarrow, matplotlib |
| Other environment | `pora` runs the same tests; it has torch and no pyarrow |
| Environment of Task 9 | Python 3.12 with torch for the CPU, outside the repository: `bash integrations/video_to_data/pipelines/install.sh` ([`requirements.lock.txt`](pipelines/requirements.lock.txt)). It runs every test of the lesson too |
| Hardware for the lesson | One CPU core. All experiments need about 3 minutes (191 s in `results/results.json`) |
| Renderer | EGL, only to make the video again and for one figure |
| Submodule | `git submodule update --init third_party/video_to_data`, only for the three tests against upstream |
| Upstream environment | Python 3.11 with uv, outside the repository. [`slurms/video_to_data_upstream.sh`](../../slurms/video_to_data_upstream.sh) holds the commands |
| GPU for upstream | One GPU with an NVIDIA driver of version 580 or newer ([FlashCHORD README][fc-readme]) |

## Quickstart

Run each command in the root folder of the repository.

1. Run the tests.

   ```bash
   pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q
   ```

   Expected: `29 passed, 3 skipped`. Two parts that skip need torch. The third needs the upstream package.

2. Make the demonstration again. This step is optional: `data/` holds the two files.

   ```bash
   MUJOCO_GL=egl pixi run --frozen -e pai python -m integrations.video_to_data.demo
   ```

3. Run all experiments. The command writes `results/results.json` and the figures.

   ```bash
   MUJOCO_GL=egl pixi run --frozen -e pai python -m integrations.video_to_data.run_experiments
   ```

4. Compare the lesson with the upstream code. This step needs the upstream environment.

   ```bash
   sbatch slurms/video_to_data_upstream.sh
   ```

## Tasks

### Task 1: a video with a known answer

A real video has no answer sheet. Nobody knows the true position of the hand in each frame.
So the lesson makes its own video in a simulator. The simulator knows each position and each force.
A hand with three round fingertips comes down, closes on a box, lifts it, carries it and puts it down.

![Five frames of the synthetic video with the detected keypoints](figures/video_keypoints.png)

**Analogy.** A teacher writes an exam and the answer sheet together. Then each answer of a student has a mark.

**Do.**

```bash
MUJOCO_GL=egl pixi run --frozen -e pai python -m integrations.video_to_data.demo
```

**Observe.** The numbers are in `results/results.json`, key `demo`.

| Quantity | Value |
|---|---|
| Control steps | 113 at 20 Hz |
| Video frames | 57 at 10 Hz, 240 x 320 pixels |
| Lift of the box | 9.9 cm |
| Sideways motion of the box | 15.0 cm |
| Steps with a contact | 73, from step 20 to step 92 |
| Mean grip force | Thumb 4.2 N, index 2.4 N, middle 2.4 N |

`demo_video.npz` is what a camera gives. `demo_truth.npz` is the answer sheet. The later stages read only the video.

**Teach back.** Say which of the two files a real recording also has, and which it does not have.
Expected answer: it has the video. It has no truth file, so no stage can measure its own error.

**Gap check.** A usual belief: "the video shows how hard the fingers press."
Open `demo_video.npz` and look for a force. There is none: forces are only in `demo_truth.npz`.

### Task 2: cut the clip

A long recording has much time in which nothing happens. The pipeline needs the part in which the hand works on the object.
Upstream uses one rule for that. The hand is active when one fingertip is nearer than 2 cm to the object.
A short break does not end the clip.

**Analogy.** A film editor cuts when the actor comes into the room, not when the actor first touches the cup.

**Do.** Read `detect_contact` and `fill_gaps` in [`segment.py`](segment.py). Then run:

```bash
pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q -k "fill_gaps or clip or segment_rules"
```

**Observe.** The numbers are in `results/results.json`, key `segment`.

| Quantity | Value |
|---|---|
| Clip from the 2 cm rule | Steps 4 to 106: 103 steps |
| True contact | 73 steps |
| Overlap of the clip with the true contact (intersection over union) | 0.71 |
| Overlap of a 3 mm rule with the true contact | 0.99 |
| A break of 14 frames | Bridged |
| A break of 15 frames | Not bridged |

The 2 cm rule is a clip rule, not a contact rule. It keeps the approach and the release in the clip.
The test `test_segment_rules_equal_upstream` runs the two upstream functions on 200 random inputs. The lesson gives the same output.

**Teach back.** Say why the clip rule uses 2 cm and the contact rule 3 mm.
Expected answer: the policy must learn to approach and to let go, so the clip is wide. A contact reward must not claim a contact that is not there, so the contact rule is narrow.

**Gap check.** A usual belief: "the rule bridges a break of 15 frames." The report says "up to 15 frames".
The code tests `gap_len < gap_frames` ([`segment_to_atomic.py` L107-L130][seg]). Run `test_fill_gaps_bridges_14_frames_and_not_15`.

### Task 3: from pixels to 3D

A pixel is a direction, not a place. The camera only knows that the point is somewhere on one ray.
The depth tells how far along the ray the point is. Direction and depth together give a point in space.
Three points on a rigid object give its pose.

The camera matrix turns a pixel and its depth into a point. Each later stage needs points in meters, not pixels.

```math
\textcolor{#3078db}{P} = \textcolor{#168874}{z}\,\textcolor{#7d6cc4}{K^{-1}}\,\textcolor{#168874}{(u, v, 1)^{\top}}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P} &\quad \textcolor{#3078db}{\textbf{point}\text{: position in the camera frame, meters}}
\\ \textcolor{#168874}{z} &\quad \textcolor{#168874}{\textbf{depth}\text{: distance along the camera axis}}
\\ \textcolor{#7d6cc4}{K^{-1}} &\quad \textcolor{#7d6cc4}{\textbf{inverse camera matrix}\text{: pixel to ray}}
\\ \textcolor{#168874}{(u, v, 1)^{\top}} &\quad \textcolor{#168874}{\textbf{pixel}\text{: column and row in the image}}
\end{aligned}
```

**Analogy.** A lighthouse keeper sees a ship in one direction. Only with the distance does the keeper know where the ship is.

**Do.** Read `backproject`, `reconstruct` and `fill_hidden` in [`reconstruct.py`](reconstruct.py). Then run step 3 of the Quickstart.

![Path of the box from the video against the truth, and the error for four noise levels](figures/reconstruction_error.png)

**Observe.** Mean of 3 seeds for each depth noise (`results/results.json`, key `reconstruct.by_depth_noise`).

| Depth noise | Keypoint error | Box position error | Box rotation error | Rotation error after the moving average | Position error after the moving average |
|---|---|---|---|---|---|
| 0 mm | 0.56 mm | 0.37 mm | 0.35° | 0.22° | 1.86 mm |
| 2 mm | 0.78 mm | 0.85 mm | 1.24° | 0.64° | 2.01 mm |
| 5 mm | 1.36 mm | 1.85 mm | 2.93° | 1.42° | 2.30 mm |
| 10 mm | 2.44 mm | 3.63 mm | 5.82° | 2.70° | 2.87 mm |

Three more facts from the same key:

- The camera sees the middle fingertip in 11 % of the frames. The index finger hides it. A fixed offset from the index finger fills the gap. The error of the filled point is 0.75 mm at 2 mm noise.
- A shape without a scale gets its true size from a fit to the measured points. The scale error is 0.54 % at 2 mm noise.
- A hand is 50 mm too far along its ray. One shift along the ray brings the error down to 0.37 mm.

The moving average halves the rotation error. It makes the position worse below 10 mm of noise, because an average lags a moving object.

**Teach back.** Say why upstream needs a hand model and a depth network together.
Expected answer: the hand model knows the shape of the hand and the hidden fingers, but not the distance. The depth network knows the distance. A shift along the ray joins the two.

**Gap check.** A usual belief: "smoothing always helps." Compare the columns "Box position error" and "Position error after the moving average" at 0 mm and at 10 mm.

### Task 4: retarget the motion

The gripper of the robot has two flat pads. The human hand has three round fingertips.
Retargeting asks for joint values that put the pads where the fingertips were, frame by frame.
The solver makes many small steps. Each step moves the joints a little toward the targets.

One small step solves a damped least-squares problem. The damping keeps the step small when the error is large.

```math
\textcolor{#3078db}{\Delta q} = \left(\textcolor{#7d6cc4}{J}^{\top}\textcolor{#7d6cc4}{J} + \textcolor{#c05192}{\lambda}\,I\right)^{-1}\textcolor{#7d6cc4}{J}^{\top}\,\textcolor{#bd601c}{e}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\Delta q} &\quad \textcolor{#3078db}{\textbf{joint step}\text{: small change of the six joints}}
\\ \textcolor{#7d6cc4}{J} &\quad \textcolor{#7d6cc4}{\textbf{Jacobian}\text{: how the pads move with the joints}}
\\ \textcolor{#c05192}{\lambda} &\quad \textcolor{#c05192}{\textbf{damping}\text{: grows with the squared error}}
\\ \textcolor{#bd601c}{e} &\quad \textcolor{#bd601c}{\textbf{error}\text{: fingertip target minus pad position}}
\end{aligned}
```

**Analogy.** A person with thick gloves copies a pianist. The glove tips go where the fingertips went, but the keys do not go down.

**Do.** Read `solve_frame` in [`retarget.py`](retarget.py). Then run:

```bash
pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q -k "retarget or jacobian"
```

**Observe.** The numbers are in `results/results.json`, key `retarget`.

| Quantity | Value |
|---|---|
| Error of the two pads against their fingertip targets | 0.29 mm and 0.24 mm |
| Error of the wrist target, which has a weight of 0.1 | 20.0 mm |
| Small steps for each frame | 4.6 mean, 7 at most; the limit is 200 |
| Largest joint speed | 35 % of the speed limit |
| Steps outside the joint limits | 0 |
| Distance between a pad and the box, in the frames where the human holds the box | 8.0 mm mean, 6.7 mm at least |

The retargeting is exact: the pads are within 0.3 mm of the fingertip targets. And the pads do not touch the box.
A fingertip target is the center of a round fingertip with a radius of 9 mm. The point of a pad is on its flat surface.

**Teach back.** Say why the wrist error is 20 mm and why that is acceptable.
Expected answer: the gripper is 2 cm longer than the hand. The wrist and the pads cannot both be right. The weights say that the pads count more.

**Gap check.** A usual belief: "a small retargeting error means that the robot can do the task."
Run `test_retargeted_pads_do_not_touch_the_box`. Then do Task 6.

### Task 5: the fingerprint of a set of contacts

Two grips can look different and do the same thing. Three fingertips and two flat pads both hold a box.
So a good comparison does not ask where the contacts are. It asks what the contacts can do to the object.
A contact can push along its normal and, with friction, a little to the side. A push at a point also turns the object.

A unit force at a contact point gives one wrench. The code divides the torque part by the radius of the object, so both parts have one unit.

```math
\textcolor{#3078db}{w} = \begin{pmatrix}\textcolor{#168874}{f}\\ \textcolor{#168874}{p}\times\textcolor{#168874}{f}\,/\,\textcolor{#7d6cc4}{r_c}\end{pmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{w} &\quad \textcolor{#3078db}{\textbf{wrench}\text{: force and torque of one push}}
\\ \textcolor{#168874}{f} &\quad \textcolor{#168874}{\textbf{unit force}\text{: on the friction cone}}
\\ \textcolor{#168874}{p} &\quad \textcolor{#168874}{\textbf{contact point}\text{: in the frame of the object}}
\\ \textcolor{#7d6cc4}{r_c} &\quad \textcolor{#7d6cc4}{\textbf{radius}\text{: of the ball around the object}}
\end{aligned}
```

The fingerprint asks one question for each of 512 directions. How far can the best single push go in that direction?
Two contact sets with a different number of contacts still give two lists of 512 numbers. That makes them comparable.

```math
\textcolor{#3078db}{\sigma_k} = \max\!\left(0,\ \max_{j}\ \textcolor{#7d6cc4}{b_k}^{\top}\textcolor{#168874}{w_j}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\sigma_k} &\quad \textcolor{#3078db}{\textbf{support}\text{: fingerprint value for direction k}}
\\ \textcolor{#7d6cc4}{b_k} &\quad \textcolor{#7d6cc4}{\textbf{direction}\text{: random unit vector with six numbers}}
\\ \textcolor{#168874}{w_j} &\quad \textcolor{#168874}{\textbf{wrench j}\text{: one unit push of one contact}}
\end{aligned}
```

The reward gives each direction a score between 0 and 1. It takes the mean over the directions that the human covers.
A robot value inside a band of 10 % around the human value gets the full score.

```math
\textcolor{#168874}{r_{cws}} = \frac{1}{\vert A\vert}\sum_{k\in A}\exp\!\left(-\frac{\max(0,(1-\textcolor{#7d6cc4}{\beta})\,\textcolor{#168874}{\sigma^{h}_k}-\textcolor{#3078db}{\sigma^{r}_k})^2+\max(0,\textcolor{#3078db}{\sigma^{r}_k}-(1+\textcolor{#7d6cc4}{\beta})\,\textcolor{#168874}{\sigma^{h}_k})^2}{\textcolor{#bd601c}{v}}\right)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{r_{cws}} &\quad \textcolor{#168874}{\textbf{reward}\text{: 1 when the fingerprints agree}}
\\ \textcolor{#7d6cc4}{\beta} &\quad \textcolor{#7d6cc4}{\textbf{tolerance}\text{: 0.1, a band of 10 percent}}
\\ \textcolor{#168874}{\sigma^{h}_k} &\quad \textcolor{#168874}{\textbf{human fingerprint}\text{: from the video}}
\\ \textcolor{#3078db}{\sigma^{r}_k} &\quad \textcolor{#3078db}{\textbf{robot fingerprint}\text{: from the simulator}}
\\ \textcolor{#bd601c}{v} &\quad \textcolor{#bd601c}{\textbf{variance}\text{: 0.1, width of the kernel}}
\end{aligned}
```

The set A holds the directions with a human value above 0.001. A direction that the robot does not cover gives 0.
This is the form of the released code ([`contact.py` L120-L165][contact]). Equation 3 of the report is different: see "Report against code".

**Analogy.** Two keys with different shapes are equal for a lock when they push the same pins to the same height.

**Do.** Read [`wrench.py`](wrench.py): `cone_edges`, `wrench_matrix`, `support`, `cws_reward`. Then run:

```bash
pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q -k "cone or support or reward or closure or fingerprint"
```

![The contact wrench reward and a location reward when one contact slides around the box](figures/wrench_vs_location.png)

**Observe.** First experiment: a pinch with two contacts, and the second contact slides around the box (`results/results.json`, key `wrench.slide`).

| Distance along the surface | Where | Contact wrench reward | Reward from the place |
|---|---|---|---|
| 0 cm | Same point | 1.00 | 1.00 |
| 2 cm | Same face | 0.95 | 0.78 |
| 2.9 cm | Same face, 1 mm before the corner | 0.89 | 0.59 |
| 3.1 cm | Next face, 1 mm after the corner | 0.64 | 0.57 |

The place reward falls with the distance and does not see the corner. The contact wrench reward stays high on the face and drops at the corner.
At the corner the push turns by 90°. The place changes by 2 mm.

Second experiment: four contact sets against the three fingertips of the human, at step 56 (key `wrench.embodiments`).

| Contact set | Contacts | Contact wrench reward | Reward from the place | Force closure number, exact |
|---|---|---|---|---|
| Human, three fingertips | 3 | 1.00 | 1.00 | 0.011 |
| Robot, two flat pads | 8 | 0.89 | 0.33 | 0.034 |
| Two point contacts | 2 | 0.97 | 0.68 | 0 |
| Robot, one pad only | 4 | 0.59 | 0.00 | 0 |

The two pads touch the box at 8 points, the human at 3. The contact wrench reward is 0.89. The place reward is 0.33.
The lesson code and the upstream kernels agree to 3e-7 on 399,360 fingerprint values of the upstream sample (`results/upstream_oracle.json`).

**Teach back.** Say why the fingerprint can compare 3 contacts with 8 contacts.
Expected answer: each set gives one number for each of the 512 directions. The number of contacts is gone after the maximum.

**Gap check.** A usual belief: "two opposite contacts with friction hold an object."
The row "Two point contacts" has a force closure number of 0. The object can spin about the line through the two points.
The number from 512 sampled directions is 0.047 for that set. So a sampled number can hide a missing direction. Run `test_force_closure_number`.

### Task 6: ground the motion in physics

Physics decides if a motion works. The lesson plays the retargeted motion on the robot in MuJoCo and looks at the box.
Upstream trains a policy that adds a small correction to the retargeted motion. Here the correction is one number: both pads move in by some millimeters.
A helper pulls the box along its reference path while the policy is new. The helper gets weaker step by step: 1, 0.75, 0.5, 0.25, 0.1, 0.05, 0.025, 0.01, 0.

The helper is a spring and a damper between the object and its reference pose. It also carries the weight of the object.

```math
\textcolor{#3078db}{F} = \textcolor{#c05192}{s}\left(\textcolor{#c05192}{k}\,(\textcolor{#168874}{x_{ref}} - x) - \textcolor{#c05192}{d}\,\dot{x} + m\,g\right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{F} &\quad \textcolor{#3078db}{\textbf{helper force}\text{: on the object, not on the robot}}
\\ \textcolor{#c05192}{s} &\quad \textcolor{#c05192}{\textbf{strength}\text{: 1 at the start, 0 at the end}}
\\ \textcolor{#c05192}{k} &\quad \textcolor{#c05192}{\textbf{spring gain}\text{: 50 newtons for each meter}}
\\ \textcolor{#168874}{x_{ref}} &\quad \textcolor{#168874}{\textbf{reference}\text{: object position from the video}}
\\ \textcolor{#c05192}{d} &\quad \textcolor{#c05192}{\textbf{damper gain}\text{: 10 newton seconds for each meter}}
\end{aligned}
```

The two linear gains are the upstream defaults for a rigid object ([`actions_cfg.py` L97-L112][voc-cfg]).
The same formula with a rotation error gives the torque. Its gains are 1 and 0.02 here; upstream has 10 and 0.1.
The box of the lesson has 150 g. With a step of 2 ms, the upstream damper gain makes so light a box shake.

**Analogy.** A parent holds the saddle while a child learns to ride. The bicycle goes straight, and that says nothing about the child.

**Do.** Read `rollout` and `summarize` in [`ground.py`](ground.py). Then run step 3 of the Quickstart, or:

```bash
pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q -k "helper or squeeze"
```

![Robot replay: the retargeted motion alone and with a squeeze of 12 mm](figures/replay_frames.png)

![Animation of the robot replay: left the retargeted motion alone, right with a squeeze of 12 mm](figures/replay.gif)

![Object term, contact term and penalty for each correction, with the helper on and off](figures/grounding_sweep.png)

**Observe.** Four rollouts (`results/results.json`, key `ground`).

| Rollout | Helper | Solved by the rule of the report | Error of the box | Object term | Contact term in the contact frames | Missed contact |
|---|---|---|---|---|---|---|
| Retargeted motion alone | Off | No, 54 % of the clip | 9.64 cm | 0.48 | 0.00 | 0.64 |
| Retargeted motion alone | On | Yes | 0.80 cm | 0.93 | 0.13 | 0.54 |
| With a squeeze of 12 mm | Off | Yes | 0.12 cm | 0.99 | 0.89 | 0.00 |
| One pad pushes, the other is open | On | Yes | 1.02 cm | 0.91 | 0.38 | 0.34 |

Line 2 is the important one. The helper carries the box, the robot holds nothing, and the object term is 0.93.
Only the contact terms see that the grip is missing.

The sweep has 11 corrections and 9 helper strengths (key `ground.choice_by_helper_strength`).

| Question | Object term alone | With the contact terms |
|---|---|---|
| Difference between the best and the worst correction, helper at 1 | 1.6 | 6.8 |
| Correction with the highest reward, helper at 1 | 20 mm | 12 mm |
| Largest contact force with that correction | 14.2 N | 5.0 N |
| Correction with the highest reward, helper at 0.75 or less | 16 mm | 12 mm |
| Largest contact force with that correction | 9.6 N | 5.0 N |
| Does that correction work without the helper? | Yes | Yes |

The whole chain ran for 4 depth noise levels and 3 seeds, 12 runs (key `noise`).

| Reward that picks the correction, helper at 1 | Solved without the helper | Mean error against the true path | Mean of the largest contact force |
|---|---|---|---|
| None: retargeted motion alone | 0 of 12 | 9.65 to 9.69 cm | 0 N |
| Object term alone | 12 of 12 | 0.20 to 0.30 cm | 11.2 to 14.2 N |
| With the contact terms | 12 of 12 | 0.20 to 0.45 cm | 4.3 to 5.0 N |

The human pressed with 4.2 N at the thumb. The contact terms pick 12 mm in 11 of 12 runs and 10 mm in one run. The object term alone picks 20 mm, the largest squeeze, in 11 of 12 runs.

This small problem does not repeat the ablation of the report. Both rewards find a grip that works.
The correction has one number, so a sweep finds the grip with each reward. A policy with many joints has no such sweep.
The measured facts are two. With the helper on, the contact terms give a signal that is 4 times larger. And they pick a grip force near that of the demonstration, not the hardest grip.

**Teach back.** Say why the helper cannot stay on, and why it cannot be off from the start.
Expected answer: with the helper on, the box follows without a grip, so the object term cannot teach a grip. With the helper off, a new policy drops the box at once and gets no reward to learn from.

**Gap check.** A usual belief: "the contact reward makes the robot press as hard as the human."
The fingerprint uses unit forces. It does not know how hard a contact presses.
Look at the figure: the contact term is flat from 12 mm to 20 mm. The penalty for an early contact grows there. The pads touch the box before the human did.

### Task 7: write the episode

A policy learns from many episodes in one file layout. Upstream writes the LeRobot layout, version 3.0.
One episode is a table. Each row holds the state of the robot and the object, and the command of that step.

**Analogy.** A logbook has one line for each watch, and each ship uses the same columns.

**Do.** Read `write_episode` in [`export.py`](export.py). Then run:

```bash
pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q -k export
```

**Observe.** The numbers are in `results/results.json`, key `export`.

| Quantity | Value |
|---|---|
| Rows | 113, at 20 Hz |
| Columns | `observation.state`, `action`, `episode_index`, `frame_index`, `timestamp`, `next.done`, `index`, `task_index` |
| State | 13 numbers: 6 joints, 3 for the box position, 4 for the box quaternion |
| Action | 6 joint targets |
| Files | `data/chunk-000/file-000.parquet` (14,767 bytes), `meta/info.json`, `meta/stats.json`, `meta/tasks.jsonl`, `meta/episodes/chunk-000/file-000.parquet` |

The column names and the folder names are those of [`export_lerobot.py` L445-L459][lerobot-cols]. The lesson writes no camera video.

**Teach back.** Say what the action column holds and why it is not the retargeted motion.
Expected answer: it holds the command that the robot got, with the correction. The retargeted motion alone did not move the box.

**Gap check.** A usual belief: "the dataset holds the human video." It holds robot states and robot commands. The human video was only the source of the reference.

### Task 8: the release on a cluster without containers

The release has three ways to train. Two of them need Isaac Sim. The third, FlashCHORD, needs only Warp, Newton and JAX from PyPI.
So FlashCHORD runs on a cluster that has a GPU and no container runtime.

**Analogy.** You cannot open the factory. You can take one machine to your own bench and test it.

**Do.** Read the install commands in [`slurms/video_to_data_upstream.sh`](../../slurms/video_to_data_upstream.sh). Run step 4 of the Quickstart.

**Observe.** The numbers are in `results/upstream_oracle.json` and `results/upstream_gpu.json`.

| Part of the release | Result here | What a reader needs to run it |
|---|---|---|
| Reward kernels against the lesson, CPU | Largest difference 2.9e-7 on 399,360 fingerprint values. At most 7.2e-7 on 3,730 pairs, for each of the four reward terms | The upstream environment |
| The same on a GPU | Largest difference 2.7e-7 for the fingerprints, 8.5e-7 for the reward terms | One GPU |
| FlashCHORD test suite | 706 tests: 651 passed, 55 skipped, 0 failed, in 612 s | One GPU with a driver of version 580 or newer |
| The 55 skipped tests | They need reference sequences that the repository does not hold | Those sequences; the skip message calls them optional |
| FlashSAC training, short | 20,000,768 steps with 1024 worlds in 33 min 22 s: 9,993 steps each second. Two checkpoints | One GPU with 40 GB |
| Evaluation of the last checkpoint | 1024 worlds, 518 steps: pose error (MPPE) 4.19 cm, success rate 0.42 | The policy file of the training |
| Replay script | Interactive: it opens a viewer and waits for a button | A browser on the port of the viewer |
| Full FlashSAC recipe | Reference: 4096 worlds and 250,003,456 steps | A GPU with 48 GiB, about 2 hours for each sequence (report, appendix) |
| Training in Isaac Lab | Reference: Isaac Sim needs a newer system library than this cluster has | A machine that runs Isaac Sim, with Isaac Lab 2.3.1 |
| Reconstruction modules | Reference: each module is a Docker image that the user builds. One model needs a license click | Docker, the NVIDIA Container Toolkit and the accepted model license |
| End-to-end workflow | Reference: it needs Docker, the MANO hand models and a GR00T checkout | The same, and the MANO license |
| Tests of the video ingestion agent and of `v2d_common` | Reference: the FlashCHORD environment lacks their packages | One more environment for each part |

The short training is a run check, not a repeat of a published number.
It has 8 % of the steps and a quarter of the worlds of the full recipe. So a success rate of 0.42 is no surprise.
The success rate is `chord_sr` in the results file. It counts the worlds with no object failure and no wrist failure.
The object limits in that file are 0.10 m and 0.50 rad.

**Teach back.** Say which of the three training paths runs without Isaac Sim, and what it uses in its place.
Expected answer: FlashCHORD. It uses the Newton physics engine on Warp, and JAX for the learning.

**Gap check.** A usual belief: "a short training shows that the method works."
Look at the success number of the short run and at the number of steps of the published recipe.

### Task 9: learn the residual with PPO

Task 6 finds the correction with a sweep of one number. Upstream trains a policy instead. At each step, the policy adds a small residual to the retargeted motion (CHORD report, Section 3.2 and Appendix B).
Here PPO trains such a policy on the scene of the lesson. The test of the report stays: does the policy lift the box when the helper is gone?

| Part | In this task |
|---|---|
| Observation | 27 numbers. Time, joint error to the reference, box error in position and rotation, hand speed. The next reference step, count and force of the pad contacts, box error 5 steps ahead |
| Action | 6 numbers at each control step (20 Hz), added to the retargeted joint targets. Hand x, y, z up to 2 cm, yaw up to 0.2 rad, each pad up to 12 mm |
| Reward `object` | The keypoint kernel of the box and a small action cost |
| Reward `chord` | The same, plus contact wrench support, missed contact and unintended contact (Task 5). Weights 20, 10, -1, -10 and -0.002 of `ground.WEIGHTS` |
| Helper | `curriculum`: the helper of Task 6 steps from 1 down to 0 in the first 80 % of training. `no helper`: off from the start |
| Policy | Two layers of 128 tanh units. The last layer starts at zero, so the first policy plays the retargeted motion |
| PPO | Clipped objective ([Schulman et al. 2017](https://arxiv.org/abs/1707.06347)), GAE ([Schulman et al. 2015](https://arxiv.org/abs/1506.02438)). Clip 0.2, γ 0.99, λ 0.95, 6 epochs, minibatch 512, Adam at 3e-4, 8 episodes for each iteration |
| Test | No helper, the mean action. Three boxes: nominal, half friction, 1.5 times the mass. Solved: more than 70 % of the clip before a failure (Task 6) |

**Analogy.** The child now rides alone and learns from each fall. The question is what the coach praises: the bicycle on the road, or the grip on the handlebar.

**Do.** Build the environment once, then run the study on one CPU node. Each run takes one core.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
bash integrations/video_to_data/pipelines/install.sh
sbatch slurms/video_to_data_pipelines.sh
```

A short run on a workstation: 2 seeds of each setup, 300 iterations, about 13 minutes on 8 cores.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
env -u PYTHONPATH PYTHONPATH=$PWD $IMV_DATA/video_to_data/pipelines/venv/bin/python \
  -m integrations.video_to_data.pipelines.residual_ppo --out $IMV_DATA/video_to_data/runs/local/residual_ppo.json \
  --seeds 2 --iterations 300 --workers 8
```

Job 26213587 trained 96 policies on one node: 4 setups, 24 seeds each, 1,075,200 environment steps for each seed. An earlier job (26213458) trained 8 seeds of each setup for 300 iterations.
Each cell counts the seeds that lift the box without the helper. The count is the same for all three test boxes.

| Reward | Helper | 300 iterations, 8 seeds | 1200 iterations, 24 seeds | 95 % interval (Wilson), 1200 iterations |
|---|---|---|---|---|
| `object` | curriculum | 0 of 8 | 8 of 24 | 0.18 to 0.53 |
| `chord` | curriculum | 1 of 8 | 23 of 24 | 0.80 to 0.99 |
| `object` | none | 0 of 8 | 4 of 24 | 0.07 to 0.36 |
| `chord` | none | 4 of 8 | 23 of 24 | 0.80 to 0.99 |
| Task 6: retargeted motion alone | none | fails at 54 % of the clip | | |
| Task 6: both pads 12 mm in | none | solved | | |

<p align="center">
  <img src="figures/residual_ppo.png" alt="Left: the share of seeds that lift the box without the helper. With the contact reward, 23 of 24 seeds after 1200 iterations, with or without the helper curriculum. With the object reward alone, 8 of 24 with the curriculum and 4 of 24 without it. Right: the share of the clip before a failure during training. The contact reward without a helper climbs from 0.33 at the start to 0.95 near iteration 450. With the curriculum, the share drops from 0.97 to 0.58 when the helper falls to 0.1, then climbs back to 0.97. The object reward alone stays near 0.52 without a helper and reaches 0.67 with the curriculum." width="900">
</p>

What the numbers say:

1. **The contact terms decide the result.** With them, 46 of 48 seeds lift the box. With the object term alone, 12 of 48 do. The report finds the same order on 60 tasks, as the area under the success curve. It gives 0.918 with the contact terms (Table 1) and 0.774 without them (Table 2).
2. **The helper plan matters less than the reward.** With the contact terms, both plans reach 23 of 24. With the object term alone, the curriculum doubles the count: 8 against 4.
3. **The training budget matters.** At 300 iterations, the curriculum takes the helper away before a grip exists: 1 of 8. In the figure, the share of the clip drops from 0.97 to 0.58 when the helper falls to 0.1. With the contact terms, the policy then learns the grip in about 400 iterations.
4. **The policies hold with half the friction and with 1.5 times the mass.** Each count is the same for the three test boxes.
5. **A policy is less exact than the clean squeeze of Task 6.** The solved policies keep the box keypoints within about 2 cm on average. The 12 mm squeeze keeps them within 0.12 cm. The contact reward is close: 0.53 against 0.57.
6. **Cost.** Each run took about 100 minutes on one hardware thread of a CPU. The 96 runs filled one node for 1 hour 47 minutes.

**Teach back.** Say why a reward on the box alone does not teach the pads to close.
Expected answer: until the pads press, the box slips at the same moment for each small change of the action. So the object term changes little, and no gradient points to a grip. The contact terms reward a touch at the right place before the box moves, so they point to the grip.

**Gap check.** A usual belief: "a curriculum with a helper always makes training easier."
The helper carries the box. A policy that leans on it learns no grip, and it fails when the helper goes. The curriculum needs enough training at each helper strength for the grip to grow.

## API/Interface

| Module | Function | Purpose |
|---|---|---|
| [`scene.py`](scene.py) | `demonstrator_xml`, `robot_xml`, `camera_intrinsics` | The two MuJoCo scenes and the camera |
| [`demo.py`](demo.py) | `run_demo`, `load_video`, `load_truth` | Make and read the demonstration |
| [`segment.py`](segment.py) | `detect_contact`, `fill_gaps`, `clips`, `reference_contacts` | The clip and the contacts of the human |
| [`reconstruct.py`](reconstruct.py) | `reconstruct`, `fill_hidden`, `metric_scale`, `align_along_ray` | Pixels to keypoints and to the pose of the box |
| [`retarget.py`](retarget.py) | `retarget`, `solve_frame`, `GripperKinematics` | Fingertips to joint targets |
| [`wrench.py`](wrench.py) | `support`, `cws_reward`, `missed_contact`, `unintended_contact`, `force_closure`, `epsilon_exact` | Fingerprint and reward terms |
| [`ground.py`](ground.py) | `RobotSim.rollout`, `summarize`, `squeeze` | Physics replay with the helper |
| [`export.py`](export.py) | `write_episode`, `read_episode` | One episode in the LeRobot layout |
| [`pipeline.py`](pipeline.py) | `run` | Stages 1 to 4 in one call |
| [`upstream_oracle.py`](upstream_oracle.py) | `main` | The lesson against the upstream kernels |
| [`upstream_summary.py`](upstream_summary.py) | `main` | The outputs of the Slurm job as one results file |
| [`run_experiments.py`](run_experiments.py) | `main` | All numbers and figures |
| [`pipelines/residual_ppo.py`](pipelines/residual_ppo.py) | `ResidualEnv`, `train`, `evaluate`, `main` | Task 9: PPO learns a residual policy, then a test without the helper |
| [`pipelines/plots.py`](pipelines/plots.py) | `main` | The figure of Task 9 |

## Verification

| Check | Command | Result |
|---|---|---|
| Tests, environment `pai` | `pixi run --frozen -e pai python -m pytest integrations/video_to_data/tests -q` | 29 passed, 3 skipped (torch twice, the upstream package) |
| Tests, environment `pora` | `pixi run --frozen -e pora python -m pytest integrations/video_to_data/tests -q` | 33 passed, 2 skipped (Warp, pyarrow) |
| Tests, environment of Task 9 | `$IMV_DATA/video_to_data/pipelines/venv/bin/python -m pytest integrations/video_to_data/tests -q` | 34 passed, 1 skipped (Warp) |
| Tests, upstream environment | `$PY -m pytest integrations/video_to_data/tests -q`, with `PYTHONPATH` as in the Slurm script | 30 passed, 2 skipped (torch twice); the oracle test runs here |
| Oracle on a CPU | `$PY -m integrations.video_to_data.upstream_oracle --device cpu` | Largest difference 2.9e-7 on 399,360 values |
| Upstream tests and training | `sbatch slurms/video_to_data_upstream.sh` | Slurm 26172242, one A100 with 40 GB, 48 min: 651 passed, 55 skipped; 20,000,768 steps |
| Upstream evaluation | The same script with `PHASES=E` and `RUN` | Slurm 26172509, 3 min: MPPE 4.19 cm |
| Residual PPO (Task 9) | `sbatch slurms/video_to_data_pipelines.sh` | Slurm 26213587, 96 CPU threads, 1 h 47 min. Contact terms: 23 of 24 seeds solve. Object term alone: 8 and 4 of 24 |

### Report against code

| Topic | The report says | The code does | Measured here |
|---|---|---|---|
| Form of the reward | One exponential of the summed squares over all directions (equation 3) | The mean of one exponential for each direction ([`contact.py` L120-L165][contact]) | Pads against fingertips: 0.89 in the code form. The printed form gives exp(-65) |
| Bridged breaks | "Up to 15 frames" (appendix D) | Fewer than 15 frames ([`segment_to_atomic.py` L107-L130][seg]) | 14 bridged, 15 not |
| Friction of the cone | Not given | 0.1 in FlashCHORD ([`tracking.yaml` L64][objective]); 0.5 as the default of the Isaac Lab helper ([`utils.py` L366-L374][torch-utils]) | Pads against fingertips: 0.89 with 0.1 and 0.92 with 0.5 |
| Failure rule | 15 cm or 40° (section 4.1, evaluation) | Training ends an episode at 10 cm or 0.5 rad ([`tracking.yaml`][termination]) | The lesson uses the rule of the report |
| Size of the release | 18 containerized modules ([`README.md`][up-readme]) | 30 module folders with a Dockerfile | A count of the folders |

### Claims of the report

These numbers come from the report. A check needs the full pipeline, the benchmark and many GPU hours.

| Claim | Where in the report |
|---|---|
| A benchmark of 4,739 bimanual tasks from seven datasets | Section 3.3 |
| 82.12 % mean success on 1,831 evaluated tasks; 90.77 % for the whole body | Section 4.1 |
| On 60 tasks: 0.918 success curve area for CHORD, against 0.804 for the best other method | Table 1 |
| Without the contact terms: 0.774. With position rewards only: 0.862 | Table 2 |
| Correlation of about 0.80 between the contact wrench reward and success | Section 4.3 |
| Humanoid with two hands, 12 tasks: 0.925 against 0.217 for position rewards only | Table 3 |
| Real robot: 5 of 5 in four tasks, 3 of 5 in one task | Section 4.5 |
| About 2 hours of training for each sequence on one L40S | Appendix |

### Limits of the lesson

- The keypoints come from colored markers. No stage of the lesson has to find a hand in a real image.
- The object is a box, and the lesson knows its shape. The lesson has no mesh reconstruction.
- The hand does not turn, so one fixed offset stands for the hand model.
- The gripper has 6 joints. The robot hands of the release have 22 joints for each hand.
- The policy of Task 9 trains on one clip. Its test changes the mass and the friction of the box, not the clip.

[up]: https://github.com/nvidia-isaac/video_to_data

[license]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/LICENSE

[up-readme]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/README.md

[e2e]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/docs/e2e_workflow.md

[recon]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/reconstruction/README.md

[via]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/video_ingestion_agent/README.md

[ingest-cfg]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/video_ingestion_agent/configs/ingestion.yaml#L10

[seg]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/scripts/segment_to_atomic.py#L102-L130

[ik]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/source/robotic_grounding/robotic_grounding/retarget/hand_kinematics.py#L30-L39

[wrench]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/src/flash_chord/objectives/wrench.py#L37-L75

[contact]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/src/flash_chord/objectives/contact.py#L120-L165

[objective]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/src/flash_chord/configs/objective/tracking.yaml#L64

[termination]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/src/flash_chord/configs/termination/tracking.yaml

[exp]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/src/flash_chord/configs/experiment/sharpa_flash_sac.yaml

[train]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/scripts/train_flash_sac.py

[fc-readme]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/flash_chord/README.md

[voc]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/source/robotic_grounding/robotic_grounding/tasks/v2d/mdp/actions/virtual_rigid_object_control.py#L56-L72

[voc-cfg]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/source/robotic_grounding/robotic_grounding/tasks/v2d/mdp/actions/actions_cfg.py#L97-L112

[torch-utils]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/source/robotic_grounding/robotic_grounding/tasks/v2d/mdp/utils.py#L366-L374

[lerobot]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/scripts/export_lerobot.py#L5-L16

[lerobot-cols]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/scripts/export_lerobot.py#L445-L459

[datacard]: https://github.com/nvidia-isaac/video_to_data/blob/1e862a8984bf28474c324c1b49db99b2da7ece80/robotic_grounding/source/robotic_grounding/robotic_grounding/assets/human_motion_data/ego_recon/datacard.md

[chord-pdf]: https://nvidia-isaac.github.io/video_to_data/chord/chord.pdf
