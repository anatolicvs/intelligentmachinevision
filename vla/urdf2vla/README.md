# urdf2vla: From a Robot Description to a Fine-Tuned GR00T N1.7, Step by Step

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/anatolicvs/intelligentmachinevision/blob/main/vla/urdf2vla/colab/from_urdf_to_gr00t.ipynb)

urdf2vla reads the URDF of a robot arm and builds a pick-and-place task for it in NVIDIA Isaac Sim.
It records demonstrations with a scripted controller and converts them for NVIDIA GR00T N1.7.
Then it fine-tunes GR00T and measures the success rate in closed loop.
Each step is one command that prints one JSON result, so a person or an agent can chain the steps.
This lesson follows the pipeline from the URDF to the success rate.
Each stage explains one idea and shows the upstream code that does it. It gives a command that you can run and change.

The lesson has three levels. Level A runs on a CPU in minutes. Level B needs an RTX GPU and Isaac Sim.
Level C needs a large GPU for GR00T.

## 1. Overview

### 1.1 One-page summary

| Item | Value |
|---|---|
| Upstream | [momoiorg-repository/urdf2vla](https://github.com/momoiorg-repository/urdf2vla/tree/78a6c1ee459399cab054748b01d70c039dd3b366), Apache-2.0. The submodule `third_party/urdf2vla` stays at `5aff381`. The lesson runs a `git worktree` of `78a6c1e` (origin/main on 2026-12-09, 13 commits later) in the data folder |
| Pins | [`pins.py`](pins.py): upstream, Isaac Lab Arena `b9e37c5`, Isaac Lab `e3f7d9f`, Isaac-GR00T `23ace64`, model and dataset revisions |
| Notebook | [`colab/from_urdf_to_gr00t.ipynb`](colab/from_urdf_to_gr00t.ipynb): the ideas of level A and the training results in the browser. It runs in about one minute on a free CPU runtime |
| Level A (CPU) | [`install_cpu.sh`](install_cpu.sh), [`cpu_lab.py`](cpu_lab.py), [`urdf_lab.py`](urdf_lab.py), [`gr00t_math.py`](gr00t_math.py), [`finger_rule.py`](finger_rule.py). `pytest vla/urdf2vla/tests`: 38 passed. Upstream suite: 101 passed, 3 skipped |
| Level B (RTX GPU) | [`isaac/build_image.sh`](isaac/build_image.sh) builds the Arena image with Singularity. [`isaac/run_project.sh`](isaac/run_project.sh) runs the simulation steps. Job: [`slurms/urdf2vla_isaac.sh`](../../slurms/urdf2vla_isaac.sh) |
| Level C (H200) | [`gr00t_track/install_env.sh`](gr00t_track/install_env.sh), [`gr00t_track/train.sh`](gr00t_track/train.sh) (memory probe, all GPUs), [`gr00t_track/release_check.py`](gr00t_track/release_check.py). Job: [`slurms/urdf2vla_gr00t_train.sh`](../../slurms/urdf2vla_gr00t_train.sh) |
| Results | [`results/`](results/): one JSON file for each run (CPU level, upstream tests, model access, Isaac jobs, training) |

| Result | Value |
|---|---|
| Host steps on 6 robot set-ups (level A) | 5 of 6 pass all four host steps in 1.0 to 63.9 s. The SO-101 without extra fields stops with one question, as designed ([`results/cpu_lab.json`](results/cpu_lab.json)) |
| A wrong inference found on our SO-101 | Upstream takes `wrist_roll` for a finger joint. The arm loses a joint. A two-line rule fixes it; the upstream suite still passes (section 6.3) |
| Release timing in upstream's 50 Franka demonstrations | Every demonstration ends 11 steps after the gripper opens. Native layout (16 steps): learnable. DROID layout (40 steps) without padding: 0 of 50 learnable (section 9.2) |
| GR00T fine-tune on 4 x H200 (level C) | 1.28 million samples in 44 min at 484 samples/s. Loss 1.24 to 0.013. Peak 75.4 of 143.8 GB for each GPU. The frozen vision-language model limits GPU use, not the data (section 11) |

### 1.2 The learning curve

<p align="center">
  <img src="assets/flow_vla-urdf2vla-curve.png" alt="Level A runs on a CPU: 1. read a URDF (links, joints, forward kinematics, Jacobian, inertia); 2. see what urdf2vla infers and what it asks; 3. check that the hand can reach the table with damped least squares IK. Level B needs Isaac Sim on an RTX GPU: 4. URDF to USD in Isaac Lab Arena with physics gates; 5. scripted demonstrations with data gates. Level C needs GR00T on a large GPU: 6. LeRobot v2.1 and the GR00T modality in the native and the DROID layout; 7. inside GR00T N1.7, a VLM and a flow-matching action head; 8. fine-tune on all GPUs with a memory probe and release_check. Level B: 9. closed loop and statistics (Wilson interval, failure names). Level A: 10. serving and agents (ZeroMQ server, JSON contract)." width="840">
</p>

*Read the top row from left to right, then the lower row from right to left. Each frame names the level that a stage needs.*

Level A runs on a CPU. Level B needs Isaac Sim on an RTX GPU.
Level C needs GR00T on a large GPU. Sections 9.2 and 10 also have CPU tests.

### 1.3 Quick reference

| Component | What it does | Code |
|---|---|---|
| URDF tree, FK, Jacobian | Forward kinematics as 4x4 products, the geometric Jacobian | [`urdf_lab.py`](urdf_lab.py) `fk` (line 184), `jacobian` (196) |
| Inertia check | Positive mass, positive definite inertia, triangle inequality | [`urdf_lab.py`](urdf_lab.py) `inertia_issues` (250) |
| Damped least squares IK | The method of upstream `ReachChecker` | [`urdf_lab.py`](urdf_lab.py) `dls_ik` (218); upstream `src/urdf2vla/urdf/reach.py` |
| Finger rule | Upstream rule and the proposed fix | upstream `src/urdf2vla/urdf/analysis.py:146`; [`finger_rule.py`](finger_rule.py), [`urdf_lab.py`](urdf_lab.py) `is_wrist_not_finger` (279) |
| Host steps for many robots | `init` + four host skills, with knobs | [`cpu_lab.py`](cpu_lab.py) |
| Simulation steps | One robot project after the other, inside the Arena image | [`isaac/run_project.sh`](isaac/run_project.sh) |
| Merge collections | Episodes of several projects into one file | [`merge_demos.py`](merge_demos.py) |
| Flow matching, release timing | GR00T training pair, Euler sampler, `gripper_timing` rule | [`gr00t_math.py`](gr00t_math.py) |
| Fine-tune | Memory probe, `torchrun` on all GPUs, `release_check` | [`gr00t_track/train.sh`](gr00t_track/train.sh) |
| Job summaries | Step times, checks, peak GPU memory into JSON | [`isaac/summarize.py`](isaac/summarize.py) |

### 1.4 Source rule

Each number in this file comes from a results file in [`results/`](results/), a test or a named Slurm log.
Statements about upstream behaviour name the upstream file. Upstream's own measurements carry "upstream".
They come from `DEVELOPMENT.md` of upstream commit `78a6c1e` (in Japanese).

## 2. Terms

| Term | Meaning |
|---|---|
| URDF | Unified Robot Description Format: an XML tree of links (rigid bodies) and joints |
| USD | Universal Scene Description: the scene format of Isaac Sim. `import_robot` converts the URDF to USD |
| Isaac Lab Arena | NVIDIA's layer on Isaac Lab that builds an environment from an embodiment, a scene and a task |
| skill | One urdf2vla command, for example `inspect_robot`. Each prints one JSON result |
| status | `ok` (exit 0), `needs_input` (exit 2), `error` (exit 1) |
| gate | A check that must pass before the next step: physics gates in simulation, data gates on the dataset |
| TCP | Tool centre point: the point between the fingers that the controller moves |
| DLS | Damped least squares: an IK step `dq = J^T (J J^T + lambda^2 I)^-1 r` that stays finite near singular poses |
| LeRobot v2.1 | A dataset layout: parquet tables for state and action, MP4 files for the cameras, `meta/` for statistics |
| modality config | A Python file that tells GR00T which state, action, video and language keys to use, and how |
| embodiment | One robot layout in GR00T. A new robot uses the slot `new_embodiment` |
| action horizon | Steps in one action chunk of GR00T: 16 in the urdf2vla layout, 40 in the DROID layout |
| execution horizon | Steps of the chunk that the robot executes before the next call: 16 in upstream `evaluate_vla` |
| flow matching | Training that teaches a network the velocity from noise to data. Inference integrates that velocity |
| `hold_tail` | Repeat the last frame of an episode horizon - 1 times, so that late events can start a training sample |

## 3. Prerequisites and the Three Levels

| Level | Hardware | Software and disk |
|---|---|---|
| A | Any Linux CPU | `uv` (through `pixi exec uv`), Python 3.12, internet for the first install |
| B | NVIDIA RTX GPU with RT cores (L40S, RTX 6000, A6000), 16 GB or more, driver 580 or newer | Singularity CE 4.5. The Isaac Sim 6.2 image of `isaac-sim/` as the base. The Arena image is 13.1 GB; job 26192403 built it in 51 min on 32 CPU cores |
| C | One or more GPUs with 48 GB or more (upstream: one L40S, 41.9 GB peak) | `uv`. Disk: GR00T venv 17 GB, weights and upstream checkpoint 30 GB, dataset 2.9 GB. A Hugging Face token |

Licenses that you must accept yourself, before levels B and C:

- Level B: Isaac Sim starts only after you accept the
  [NVIDIA Isaac Sim Additional Software and Materials License](https://www.nvidia.com/en-us/agreements/enterprise-software/isaac-sim-additional-software-and-materials-license/).
  The scripts never accept it for you. You give `ACCEPT_EULA=Y` on the command line.
  They write `privacy.toml` with every consent false and never set `PRIVACY_CONSENT`.
- Level C: GR00T N1.7 loads `nvidia/Cosmos-Reason2-2B`. Before the download, accept the terms of that model
  on its model page with your own Hugging Face account. The GR00T and Cosmos weights have the NVIDIA Open Model License.

The image, USD files, NVIDIA assets, weights and datasets go to the data folder (`$IMV_DATA/urdf2vla`).
This repository does not redistribute them.

## 4. Quickstart

From the repository root.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
# Level A: upstream worktree, venv, example robots (FANUC CRX-3iA, OpenArm, two-arm Franka)
bash vla/urdf2vla/install_cpu.sh
PY=$IMV_DATA/urdf2vla/venv/bin/python
$PY -m pytest vla/urdf2vla/tests -q                    # 38 passed
$PY -m vla.urdf2vla.cpu_lab                            # results/cpu_lab.json
$PY -m vla.urdf2vla.upstream_tests                     # results/upstream_tests.json

# Level C: GR00T environment, weights, upstream Franka dataset; then fine-tune on all GPUs of one node
bash vla/urdf2vla/gr00t_track/install_env.sh
sbatch slurms/urdf2vla_gr00t_train.sh

# Level B: build the Arena image (CPU job), then run the simulation steps on an RTX node
sbatch slurms/urdf2vla_isaac_image.sh
sbatch --export=ALL,ACCEPT_EULA=Y slurms/urdf2vla_isaac.sh
```

## 5. Stage 1: Read a URDF

A URDF is a tree. Each link is a rigid body with mass, centre of mass, inertia and meshes.
Each joint connects a parent link to a child link. It has a fixed `origin`, an `axis`, a type and limits.
To get the pose of a link, multiply the joint transforms along the path from the root.

urdf2vla needs these facts before it can guess anything about a robot.

[`urdf_lab.py`](urdf_lab.py) writes them out in NumPy:

```text
T(parent -> child) = T_origin(xyz, rpy) * T_motion(axis, q)
T_motion = [[R(axis, q), 0], [0, 1]]  for revolute and continuous joints (Rodrigues)
T_motion = [[I, axis * q], [0, 1]]    for prismatic joints
q_follower = multiplier * q_leader + offset   for mimic joints
```

| Test in [`tests/test_urdf_lab.py`](tests/test_urdf_lab.py) | What it shows |
|---|---|
| `test_fk_matches_upstream` | Our FK equals upstream `analysis.relative_transform` for every link of 5 robots in 5 random poses |
| `test_fk_between_branches` | FK from one finger to the other goes up to the common parent and down again |
| `test_jacobian_matches_finite_differences` | The geometric Jacobian equals finite differences of FK |
| `test_inertia_of_lesson_robots` | Only the SO-101 has an invalid body: `gripper_frame_link`, mass 1e-9 kg and zero inertia |

Upstream does not check the inertia. A zero inertia is legal XML, but a physics engine cannot use it.
Our SO-101 file (`third_party/rua/robots/so101/robot.urdf`, line 293) has one such frame link.
It is a marker for the tool point, so its mass does not matter, but a check must say so.
[`integrations/rua/build_upstream.sh`](../../integrations/rua/build_upstream.sh) downloads this file. Without it, the checks of the SO-101 are skipped.

Try it: change the random seed or the robot list in `test_fk_matches_upstream`, or load your own URDF with `urdf_lab.load`.

## 6. Stage 2: What urdf2vla Infers and What It Asks

### 6.1 The rule: guess only what the URDF fixes

`inspect_robot` reads the URDF (upstream `src/urdf2vla/urdf/analysis.py`). It names the root link and the articulation root.
It also names the arm joints, the gripper joints, the hand link and the front axis. Each guess goes into `inferred` with its evidence.
For a fact that the URDF does not fix, the skill asks a question and stops with `needs_input`.
An example: the URDF of a revolute finger joint does not say which limit opens the hand.

Every value in `generated/robot_config.yaml` carries its source: `urdf`, `user`, `inferred`, `default` or `simready`.
A user change goes into `project.yaml` (`overrides:`) and stays when the skill runs again.

### 6.2 Run the host steps on six set-ups

[`cpu_lab.py`](cpu_lab.py) runs `init` and the four host skills for each robot and writes one JSON file.

```bash
$PY -m vla.urdf2vla.cpu_lab                                    # all six set-ups
$PY -m vla.urdf2vla.cpu_lab --robots so101 --set task.objects='["apple"]' --tag my_try
$PY -m vla.urdf2vla.cpu_lab --robots so101_raw --answer grippers.0.open_position=upper --tag my_answer
```

Measured ([`results/cpu_lab.json`](results/cpu_lab.json)):

| Set-up | Source of the URDF | Result | Time |
|---|---|---|---|
| `franka` | upstream `examples/franka` | all 4 host steps `ok` | 1.8 s |
| `dual_franka` | upstream `examples/dual_franka` (two Panda arms) | all `ok` | 1.9 s |
| `crx3ia` | upstream `examples/crx3ia` (FANUC CRX-3iA, URDF made with xacro) | all `ok` | 21.2 s |
| `openarm` | upstream `examples/openarm` (OpenArm at `8cc96e5`) | all `ok` | 2.1 s |
| `so101_raw` | our SO-101, no extra fields | `needs_input`: "which limit of `gripper` opens?" (candidates `lower`, `upper`) | 1.0 s |
| `so101` | our SO-101 with `gripper_joints: [gripper]` and `open_position: upper` | all `ok` | 63.9 s |

The SO-101 takes longer because the reach check moves the table (section 7).

### 6.3 A wrong guess on the SO-101

Upstream takes a joint for a finger when its name OR its child link's name matches
`finger|knuckle|gripper|jaw|claw|thumb|pinch` (`analysis.py:21` and `:149`).
On the SO-101, the joint `wrist_roll` turns the link `gripper_link`. The child name matches, so `wrist_roll` becomes a finger.

| Inferred key | Upstream rule | With [`finger_rule.py`](finger_rule.py) |
|---|---|---|
| `arms.0.joints` | 4 joints, without `wrist_roll` | 5 joints, with `wrist_roll` |
| `arms.0.ee_link` | `wrist_link` | `gripper_link` |
| `grippers.0.joints` | `gripper`, `wrist_roll` | `gripper` |

Source: [`results/cpu_lab.json`](results/cpu_lab.json) and [`results/cpu_lab_finger_rule_v2.json`](results/cpu_lab_finger_rule_v2.json), robot `so101_raw`.

The proposed rule keeps the upstream rule and adds one exception (`urdf_lab.is_wrist_not_finger`).
The exception applies to a joint whose child name matches but whose own name does not.
Such a joint is a wrist when a lower joint has a finger name and no mimic link.
With the rule, the upstream suite still gives 101 passed and 3 skipped ([`results/upstream_tests.json`](results/upstream_tests.json)). The other four robots infer the same values as before
(`test_finger_rule_v2_changes_nothing_else`).

```bash
$PY -m vla.urdf2vla.finger_rule inspect_robot --project PROJECT     # the upstream CLI with the proposed rule
$PY -m pytest -p vla.urdf2vla.finger_rule $IMV_DATA/urdf2vla/upstream_78a6c1e/tests -q
```

The workaround without a code change is a user field: `gripper_joints: [gripper]` in `project.yaml` (set-up `so101`).

## 7. Stage 3: Can the Hand Reach the Table?

Before any simulation, `configure_task` checks on the host that the hand can reach the work area with the fingers down.
Upstream `ReachChecker` (`src/urdf2vla/urdf/reach.py`) runs damped least squares IK from 9 seeds.
A point counts as reached at 3 mm and 3 degrees (`POS_TOL`, `ANGLE_TOL`, lines 18 to 19).
When points stay out of reach, the table moves toward the robot in 2 cm steps.

One DLS step solves for a joint change that reduces the error `r` (3 position rows, 3 weighted direction rows):

```text
dq = J^T (J J^T + lambda^2 I)^-1 r          lambda = 0.03, rotation rows weighted by 0.2
```

`test_dls_ik_agrees_with_upstream_reach_checker` runs our `dls_ik` and upstream `ReachChecker` on 19 Franka targets.
Both give the same reach decision.

Measured on the SO-101 ([`results/cpu_lab.json`](results/cpu_lab.json), robot `so101`, step `configure_task`):
the table moved 10 cm toward the robot. The centre of the work area is now at x = 0.163 m.
7 points of the work area stay out of reach with the hand straight down, for example (0.16, -0.02, 0.21).
A short arm with a long gripper cannot point straight down at high points. Upstream then warns and asks you
to move the table in `overrides.task` or to use a shorter gripper.

Try it: `--set task.table_center=[0.20,0.0]` (any key of the task section) and compare the warnings.

## 8. Stage 4: URDF to USD and the Physics Gates (Level B)

Level B runs the upstream simulation skills inside the Isaac Lab Arena image. Upstream uses Docker
(`docker/build.sh`, `docker/run.sh`). This lesson builds the same software stack as a Singularity image:

| Layer | Version | How |
|---|---|---|
| Isaac Sim | 6.2.0 (Python 3.12) | the image of `isaac-sim/`, as a writable sandbox |
| Isaac Lab | 3.0.0 at `e3f7d9f` | `uv sync` into `/opt/isaaclab-venv` ([`isaac/build_image.sh`](isaac/build_image.sh) step `lab`) |
| Isaac Lab Arena | `b9e37c5` | step `arena` |
| GR00T client side | Isaac-GR00T `23ace64` (`--no-deps`) | step `client` |
| Tools | git, cmake, gcc 13, uv from conda-forge | [`isaac/toolenv.pixi.toml`](isaac/toolenv.pixi.toml) |

[`isaac/run_project.sh`](isaac/run_project.sh) runs one robot queue on one GPU. It sets `mode: local` in the runtime file,
because there is no Docker inside the image. A small shim ([`isaac/bin/docker`](isaac/bin/docker)) answers the one
`docker exec ... pkill` call of `evaluate_vla`. Each GPU gets its own Kit home and cache.

`import_robot` converts the URDF to USD and runs checks on the result. `launch_sim` builds the Arena environment
and runs the physics gates (upstream `src/urdf2vla/sim/physics_checks.py`):

| Gate | What it proves | Tolerance |
|---|---|---|
| `joint_limits_hold` | Each joint stays in its limits when pushed for 300 steps | 3 mm (prismatic), 0.05 rad (revolute) |
| `grasp_opening` | The open hand is wider than each object | 4 mm of contact penetration |
| `grasp_hold` | An object placed between the fingers stays there when the hand closes and the object is let go | object within 2 cm of the TCP |
| `asset_size` | Each generated object has the catalogue size | 15 % |

Upstream found these gates by failure (upstream `DEVELOPMENT.md`). With 8 solver iterations, the Franka fingers
closed to 23 mm on a 45 mm cube. The URDF Robotiq gripper of the CRX passed its joint limit.

Slurm 26192540 ran eight Franka projects at the same time on one GPU with 97,887 MiB. The peak was 48,721 MiB
([`results/isaac_26192540.json`](results/isaac_26192540.json)):

| Step | Time for each project | Gates that passed |
|---|---|---|
| `import_robot` | 107 to 158 s | 80 of 80 |
| `launch_sim` | 245 to 282 s | 176 of 176 |
| `setup_teleoperation` | 74 to 114 s | 32 of 32 |

## 9. Stage 5 and 6: Demonstrations, Data Gates and the GR00T Format

### 9.1 Scripted demonstrations

`collect_dataset --device scripted` runs a scripted expert (upstream `src/urdf2vla/sim/teleop.py:118`). It reads the object
pose from the simulator. It moves the TCP in 8 phases: above the object, down, close, lift, above the bin, down, open, away.
The differential IK controller of Isaac Lab turns each TCP target into joint targets; those joint targets are the labels.
It saves only successful episodes to `datasets/<name>.hdf5` (format 2: three 256 x 256 cameras, state, action,
TCP pose, object pose). Three gates check the recording (upstream `src/urdf2vla/sim/collect.py:331-339`):

| Gate | What it proves |
|---|---|
| `camera_frames_updated` | No camera image repeats (a frozen renderer) |
| `first_frame_fresh` | The first image already shows the new scene after the reset |
| `label_replay` | Replaying the saved actions moves the arm the same way (free-motion error under the tolerance) |

The eight projects of Slurm 26192540 saved 577 demonstrations from 769 attempts (75 %) in 2.0 to 3.0 hours each.
23 of 24 data gates passed. The replayed labels moved the arm to within 0.0016 rad of the recorded motion.
In one project, `camera_frames_updated` found one frozen camera frame, so that step ended with an error after 52 demonstrations.

The 577 demonstrations are public: [`anatolicvs/urdf2vla-franka-pickplace-577`](https://huggingface.co/datasets/anatolicvs/urdf2vla-franka-pickplace-577).
Their images have black speckles from the renderer. The states, actions and poses are correct.
The fine-tunes in section 11 use the upstream demonstrations, which have clean images.

More data: `COLLECT_TOTAL=N` in [`slurms/urdf2vla_isaac.sh`](../../slurms/urdf2vla_isaac.sh) gives each queue its own
project (`franka@c0`, `franka@c1`, ...) with its own seed. A GPU gets one queue for each 12 GB of memory. [`merge_demos.py`](merge_demos.py) joins the files.
It stops when two files disagree in robot, joint order, cameras or VLA interface (`tests/test_merge_demos.py`).

### 9.2 Release timing: why `hold_tail` exists

Isaac-GR00T takes a training sample only at a step where a full action chunk fits into the episode.
`evaluate_vla` executes the first 16 steps of each chunk. If an episode ends soon after the gripper opens,
no sample has "open" in its first 16 steps. The model then learns to carry the object to the bin and never let go.

```text
last sample start without padding = T - horizon
last sample start with hold_tail  = T - 1          (the last frame repeated horizon - 1 times)
the release is learnable  <=>  release_step - last_start < execution_horizon (16)
```

[`gr00t_math.py`](gr00t_math.py) `release_learnable` is this rule. `test_release_rule_matches_upstream_gripper_timing`
compares it with upstream `gripper_timing` on 300 random episodes and both horizons.

Measured on upstream's 50 Franka demonstrations (`test_upstream_franka_demos_need_hold_tail_for_droid`):
every episode ends 11 steps after the gripper opens.

| Layout | Horizon | Padding | Learnable episodes |
|---|---|---|---|
| urdf2vla native | 16 | none | 50 of 50 |
| DROID | 40 | none | 0 of 50 |
| DROID | 40 | `hold_tail` | 50 of 50 |

Upstream met this failure with its first DROID-layout model: 0/3, then `release_check` 0/10. After `hold_tail`: 10/10
(upstream `DEVELOPMENT.md`, Brev section).

### 9.3 LeRobot v2.1 and the modality file

`convert_dataset` writes LeRobot v2.1 (parquet + H.264 video) and a modality file `urdf2vla_modality_<robot>.py`.
Two layouts exist (upstream `src/urdf2vla/gr00t/convert.py`, `droid.py`):

| Layout | State | Action | Cameras | Horizon |
|---|---|---|---|---|
| native | arm joints + gripper scalar (1 = open) | absolute joint targets + gripper | wrist, left, right | 16 |
| DROID | `eef_9d` (TCP position + first two rows of the rotation matrix), gripper (1 = closed), 7 joints (zero-padded) | the same groups at the next step | wrist + one exterior, 180 x 320 with black side bands | 40 |

The DROID layout lets you start from `nvidia/GR00T-N1.7-DROID` without a new embodiment, also zero-shot.

## 10. Stage 7: GR00T N1.7 Inside

GR00T N1.7 has two parts. A vision-language model reads the camera images and the instruction one time.
A diffusion transformer (the action head) then writes the action chunk in 4 small steps, starting from noise.

| Part | Value (config.json of `nvidia/GR00T-N1.7-DROID`, revision `113eb58`) |
|---|---|
| Vision-language model | `nvidia/Cosmos-Reason2-2B`, features of layer 16 (`select_layer`), width 2048 |
| Action head | DiT, 32 blocks, 32 heads of width 48, adaptive norm (`AlternateVLDiT`, `gr00t/model/modules/dit.py:339`). Odd blocks: self-attention. Even blocks: cross-attention to the VLM. Every fourth block reads the text tokens, the other even blocks read the image tokens |
| Chunk | 40 steps (DROID); 16 in the urdf2vla layout |
| State and action width | padded to 132 |
| Embodiments | up to 32, each with its own state encoder and action decoder |
| Denoising | flow matching, 4 Euler steps at inference, time as 1 of 1000 buckets |

Training (Isaac-GR00T `gr00t/model/gr00t_n1d7/gr00t_n1d7.py`, lines 156 to 263):

```text
s ~ Beta(1.5, 1),  t = (1 - s) * 0.999                 # t = 0 noise, t = 1 data; more samples near noise
x_t = (1 - t) * noise + t * actions                    # a straight line from noise to the true chunk
loss = mean((v_theta(x_t, t, VLM features, state) - (actions - noise))^2)
inference: x <- x + (1/4) * v_theta(x, k/4, ...)  for k = 0, 1, 2, 3
```

[`gr00t_math.py`](gr00t_math.py) writes these lines in NumPy. The tests in [`tests/test_gr00t_math.py`](tests/test_gr00t_math.py) show:

| Test | What it shows |
|---|---|
| `test_time_distribution_prefers_noise` | mean t = 0.4 * 0.999; more than 60 % of the samples have t < 0.5 |
| `test_training_pair_is_a_straight_line` | x_0 = noise, x_1 = actions, constant velocity `actions - noise` |
| `test_euler_reaches_the_chunk_with_the_true_velocity` | with the true velocity, 1, 4 or 10 Euler steps reach the chunk exactly |
| `test_euler_with_an_averaged_velocity_lands_between_two_modes` | with two possible chunks, one step lands at their mean, which is neither |

The upstream fine-tune trains only the projector and the action head. The VLM stays frozen
(`--no-tune-llm --no-tune-visual`, upstream `src/urdf2vla/gr00t/train.py`).

## 11. Stage 8: Fine-Tune on All GPUs of a Node (Level C)

### 11.1 The recipe

| Item | Upstream `train_vla` | This lesson ([`gr00t_track/train.sh`](gr00t_track/train.sh)) |
|---|---|---|
| Base model | `nvidia/GR00T-N1.7-DROID` (one arm) | same, revision `113eb58` |
| Embodiment | `new_embodiment`, native layout | same |
| Trained parts | projector + action head | same |
| GPUs | 1 x L40S | all GPUs of one node (`torchrun --nproc_per_node`) |
| Batch | 32 | the largest batch for each GPU whose peak memory stays at 70 to 80 % of the GPU (probe) |
| Steps | 10,000 (320,000 samples) | `SAMPLES / global batch` |
| Learning rate | 1e-4 | 1e-4 |

### 11.2 The memory probe

A larger batch fills the GPU memory, and fewer steps then train on the same number of samples.
The probe finds the largest batch for each GPU with a peak memory of 70 to 80 % of the GPU.
It runs the real set-up (`torchrun` on all GPUs) for 15 steps with each candidate, smallest first.
`nvidia-smi` samples the memory every second. The script takes the largest batch under `TARGET_MEM_FRAC` (0.80).
It stops when that batch is under `MIN_MEM_FRAC` (0.70) or when no candidate fits.

A probe on each GPU alone (job 26192387) does not predict the peak of a 4-GPU run.
With more than one GPU, Isaac-GR00T uses DeepSpeed ZeRO stage 2 (`gr00t/configs/deepspeed/zero2_config.json`).
ZeRO-2 splits the optimizer state and the gradients over the GPUs.

| Batch for each GPU | 1 GPU alone (jobs 26192387, 26192485) | 4 GPUs with ZeRO-2 (jobs 26192402, 26192485) |
|---|---|---|
| 128 | 62,757 MiB (0.44) | |
| 256 | | 75,437 MiB (0.52) |
| 288 | 114,373 MiB (0.80) | 69,481 MiB (0.48) |
| 320 | 125,369 MiB (0.87) | |
| 448 to 640 | out of memory (job 26192477) | |

H200 with 143,771 MiB, upstream Franka dataset. Source: `probe.json`, `probe_b*.log` and `nvidia_smi.csv` of each run folder.

The two 4-GPU runs also differ in the data loader processes (12 and 24).
The peak does not grow smoothly with the batch. Thus the probe measures and does not extrapolate.
The probe with all 4 GPUs (job 26192498) gives:

| Batch for each GPU | Peak memory | Fraction | In the 70 to 80 % window |
|---|---|---|---|
| 448 | 99,113 MiB | 0.69 | no (under) |
| 512 | 111,285 MiB | 0.77 | yes: the choice |
| 576 | 123,329 MiB | 0.86 | no (over) |

With batch 512 for each GPU, the global batch is 2,048 and 1.28 million samples take 625 steps.

### 11.3 Runs

All runs train on upstream's 50 Franka demonstrations (`umegan/urdf2vla-franka-pickplace` at `08294ab`) with
1.28 million samples, 4 times upstream's 320,000. One file in [`results/`](results/) for each run
([`gr00t_track/summarize_train.py`](gr00t_track/summarize_train.py)).

| Run (job) | Batch for each GPU | Steps | Time | Samples/s (mean of the run) | Loss, first to last |
|---|---|---|---|---|---|
| `franka_b256` (26192402) | 256 | 1,250 | 44 min | 484 | 1.24 to 0.013 |
| `franka_probe2` (26192485) | 288 | 1,112 | 50 min | 427 | 1.24 to 0.015 |
| `franka_fit` (26192498) | 512 | 625 | 43 min | 496 | 1.24 to 0.020 |

All 12 checkpoints are public: [`anatolicvs/gr00t-n1.7-urdf2vla-franka-finetunes`](https://huggingface.co/anatolicvs/gr00t-n1.7-urdf2vla-franka-finetunes).
This command downloads the last checkpoint of `franka_b256` (6.9 GB):

```bash
hf download anatolicvs/gr00t-n1.7-urdf2vla-franka-finetunes \
  --include "franka_b256/checkpoints/checkpoint-1250/*" --exclude "*/global_step*/*" --local-dir runs
```

### 11.4 Where the GPU time goes

A GPU that waits shows a low utilization in `nvidia-smi`. The measurements rule out the data loader
and point to the frozen vision-language model:

| Measurement | Result | Source |
|---|---|---|
| Utilization, mean of the busy samples (every 30 s) | 63 to 69 % (job 26192402) | `nvidia_smi.csv` |
| Utilization every second (`nvidia-smi dmon`) | about 0.8 s of low use in each 2.25 s step | job 26192485 |
| Time that a data worker waited for its next shard, after the start | 0 s (1,152 waits in job 26192402, 196 in job 26192485) | "Wait for shard" lines of `train.log` |
| 12 workers on the network file system, then 24 workers with the dataset in memory | about 510 samples/s both | job 26192402, job 26192485 |
| Batch 256, then 288, for each GPU | the step time grows with the batch, so the samples/s stay the same | `train.log` |
| `py-spy` on the main process of GPU 0, during the forward pass | 91 % in the frozen Qwen3-VL model: 58 % image features, 18.5 % `_get_unpad_data` (flash-attention reads the sequence lengths back to the CPU) | job 26192485 |

The frozen vision-language model runs again for each sample in each step. Its code waits for the CPU
between the GPU kernels. More data workers and a larger batch do not change that.
A higher utilization needs changes in Isaac-GR00T or transformers.
An example: keep the image features in memory when the images do not change.
This lesson runs the upstream code unchanged.

### 11.5 `release_check`

A low loss does not prove that the model opens the gripper. `release_check` (upstream `src/urdf2vla/gr00t/release_check.py`)
asks the trained model at 4 and 10 steps before each recorded release. It passes when at least half of the
answers open the gripper inside the executed 16 steps.

Upstream picks 5 episodes evenly from the training dataset (episodes 0, 12, 24, 36, 49 of 50).
Thus the check asks about scenes that the model saw. It finds a broken release, but it does not prove generalization.
The closed loop of section 12 tests that.

| Run | Checkpoint (step) | Answers that open in time | Result |
|---|---|---|---|
| batch 256 (job 26192402, checks in job 26192499) | 313, 626, 939, 1,250 | 10 of 10 at each step | pass |
| batch 288 (job 26192485) | 278, 556, 834, 1,112 | 10 of 10 at each step | pass |
| batch 512 (job 26192498) | 157, 314, 471, 625 | 10 of 10 at each step | pass |

## 12. Stage 9: Closed Loop and Statistics (Level B + C)

`evaluate_vla` starts the GR00T policy server and the Isaac Sim client on one GPU. Each episode places one object
at a random position; the instruction names it. `--replay` sends the recorded actions instead of a model:
it tests the data path before any training.

A failed episode gets a name (upstream `src/urdf2vla/failures.py`):

| Name | Meaning |
|---|---|
| `never_closed` | The gripper never closed |
| `missed_grasp` | The gripper closed, but the object rose less than 3 cm |
| `never_released` | The gripper lifted the object, but it did not open at the end |
| `released_off_target` | The gripper opened, but the object is not in the bin |

A success rate from n episodes has an uncertainty. Report it with the 95 % Wilson interval
([`vla/vla_lab/benchmark_stats.py`](../vla_lab/benchmark_stats.py) `wilson_interval`). Upstream's Franka 19/20 has the
interval 0.76 to 0.99. Two models differ only when the interval of their difference excludes 0 (`difference_interval`).

This section describes the tools. The measured results of this lesson end at `release_check` (section 11.5).

## 13. Stage 10: Serving and Agents

The policy server is Isaac-GR00T's `run_gr00t_server`. Upstream `src/urdf2vla/gr00t/server.py` first registers the modality file.
The client in the simulator (`client.py`) talks ZeroMQ REQ/REP with msgpack messages, so Isaac Sim needs no GR00T install.
It sends the images, the state and the instruction; the server answers with one action chunk.
The server binds a free port: on upstream's Brev machine, a DCGM process held port 5555.

The CLI contract makes the pipeline usable by an agent:

| Field | Meaning |
|---|---|
| `status` and exit code | `ok` 0, `needs_input` 2, `error` 1 |
| `questions` | `key`, `prompt`, `candidates`, `reason`, `suggestion`: answer with `urdf2vla answer KEY=VALUE` |
| `inferred` | each guess with its evidence |
| `next` | the skills that can run now |
| `data.checks` | gate results as `name: OK` or `name: FAIL` |

`test_cli_contract_exit_codes_and_json` runs `cpu_lab` on two set-ups and checks the exit codes and the JSON fields.
`urdf2vla diagnose` explains a failed step. `urdf2vla doctor` checks the machine: GPU and driver, Docker, CDI, Hugging Face access, port, disk, assets, Python (upstream `src/urdf2vla/doctor.py`).

Upstream commits after `5aff381` that this lesson includes (all in the worktree):

| Commit | Change |
|---|---|
| `85b2026`, `000bf4d`, `329e33d` | UR5: skip a chain of empty root links; keep `base_pose` on `base_link`. Mount the gripper on `tool0`; keep the suggested elbow 8 cm above the table |
| `bf232f2` | `urdf2vla view`: a button saves the slider pose as `robot.default_pose` |
| `65c3e52` | `launch_sim --public-ip` with a bad address gives a JSON error; livestream modes for agents |
| `5b28f92`, `6bc0843`, `8b1e20a`, `a4abb82`, `e9f4f9c` | Brev Launchable and WebRTC streaming documentation |

## 14. Experiments to Try

| Knob | Where | What to look at |
|---|---|---|
| Robot field (`--set robot.KEY=...`) | `cpu_lab.py` | `inferred`, `questions`, `generated/robot_config.yaml` |
| Finger rule | `--finger-rule-v2` | arm joints and hand link of your robot |
| Objects, cameras | `--objects`, `--cameras` | `configure_task` and `configure_camera` warnings |
| Number of demonstrations | `COLLECT_TOTAL` | success of `collect_dataset`, then closed-loop success |
| Padding | `release_learnable(..., padded=False)` | which episodes become unlearnable for horizon 16 and 40 |
| Euler steps | `euler_sample(..., steps=N)` | error for a straight path, and for two modes |
| Batch and samples | `PER_GPU_BATCH`, `SAMPLES`, `PROBE_BATCHES` | memory, samples/s, loss, `release_check` |
| Execution horizon | `evaluate_vla --execution-horizon 8` | success rate and failure names |

## 15. Verification

| Check | Result | Source |
|---|---|---|
| `pytest vla/urdf2vla/tests` | 38 passed, 2026-12-29 | section 4, level A |
| Upstream suite at `78a6c1e`, without and with the finger rule | 101 passed, 3 skipped, both times | [`results/upstream_tests.json`](results/upstream_tests.json) |
| Host steps on six robot set-ups | 5 of 6 pass, the sixth asks one question | [`results/cpu_lab.json`](results/cpu_lab.json) |
| Simulation steps on eight Franka projects | 311 of 312 gates passed | [`results/isaac_26192540.json`](results/isaac_26192540.json) |
| Fine-tunes and `release_check` | 3 runs, 12 checkpoints, all pass | `results/train_*.json` |

### Lessons learned

| Problem | Cause | Fix |
|---|---|---|
| `configure_robot` with the default runtime: "not mounted in container urdf2vla-sim" | Upstream `runtime.yaml` defaults to Docker | [`runtime/cpu.yaml`](runtime/cpu.yaml) with `mode: local` |
| Upstream test `test_openarm_urdf_cameras` failed with OpenArm `HEAD` (`1717c4f`) | OpenArm changed after upstream checked it | Pin OpenArm to `8cc96e5` (2026-11-12) in `pins.py` |
| pytest imported our folder as `urdf2vla` | `vla/urdf2vla/__init__.py` shadowed the upstream package | No `__init__.py` in this folder; modules load as `vla.urdf2vla.*` |
| FK differed from upstream on mimic joints | Upstream `relative_transform` leaves a mimic joint at 0 unless you give its value | The test writes the mimic values out |
| Image build: `--writable` cannot create the bind destination | Singularity needs the destination folder inside a writable sandbox | Create it in the sandbox; use `--home` |
| Image build: `egl-probe` stops with "No CMAKE_C_COMPILER" | The image has no compiler | gcc 13 from conda-forge, `CMAKE_POLICY_VERSION_MINIMUM=3.5` |
| Image build: "Failed to create virtual environment" | The venv existed, but its `python` link points into the image and is not visible from the host | Test for `pyvenv.cfg` instead |
| GR00T in offline mode: `OfflineModeIsEnabled` | transformers 4.57 asks the Hub for `model_info` of the gated VLM when it loads the tokenizer, also offline | Online mode with the token |
| Parallel memory probes: `JSONDecodeError` | Four probes wrote the dataset statistics at the same time | The first probe writes them alone |
| `syntax error near unexpected token` in a running job script | The script file changed while bash was still reading it | Each job runs a copy of its script |
| The first full run (26192402) used 52 % of the GPU memory | The probe range (up to 256) was too small for an H200 | Probe range 448 to 640, window 70 to 80 % |

## 16. What Is from Upstream and What Is Ours

| Part | Origin |
|---|---|
| The pipeline, all skills, gates, converters, the policy server | upstream urdf2vla, run unchanged from a worktree |
| Singularity image build, local runtime on a cluster, per-GPU queues | ours |
| NumPy FK, Jacobian, DLS IK, inertia checks, finger rule | ours, tested against upstream |
| Flow-matching and release-timing code | ours, a NumPy copy of the Isaac-GR00T and upstream lines named in the file |
| Memory probe, multi-GPU fine-tune, merge of collections | ours |
| The 50 Franka demonstrations and the checkpoint `umegan/urdf2vla-franka-gr00t-n1.7` | upstream authors, downloaded at run time |
| The 577 Franka demonstrations and the three fine-tunes of section 11.3 | ours, public on Hugging Face (sections 9.1 and 11.3) |

## 17. Licenses

| Material | License | In git? |
|---|---|---|
| urdf2vla | Apache-2.0 | submodule pointer only; the worktree is in the data folder |
| Isaac Sim 6.2 image, SimReady and Isaac assets | NVIDIA Isaac Sim Additional Software and Materials License | no |
| Isaac Lab, Isaac Lab Arena | BSD-3-Clause and Apache-2.0 | no (inside the image) |
| Isaac-GR00T code | Apache-2.0 | no |
| GR00T N1.7 and Cosmos-Reason2-2B weights | NVIDIA Open Model License | no |
| Upstream dataset and checkpoint | see their model and dataset cards | no |
| Our three fine-tunes | NVIDIA Open Model License | no, on Hugging Face |
| Our 577 demonstrations | Apache-2.0; the images also fall under the NVIDIA Omniverse License Agreement | no, on Hugging Face |
| This folder | Apache-2.0 (repository license) | yes |

## 18. Sources

- urdf2vla at `78a6c1e`: `README.md`, `DEVELOPMENT.md`, `docs/reference.md`, `src/urdf2vla/`.
- Isaac-GR00T at `23ace64`: `gr00t/model/gr00t_n1d7/gr00t_n1d7.py`, `gr00t/experiment/launch_finetune.py`.
- `nvidia/GR00T-N1.7-DROID` `config.json` at `113eb58`.
- R. G. Newcombe (1998), "Interval estimation for the difference between independent proportions: comparison of eleven methods", Statistics in Medicine 17(8), 873-890.
- E. B. Wilson (1927), "Probable inference, the law of succession, and statistical inference", JASA 22(158).
