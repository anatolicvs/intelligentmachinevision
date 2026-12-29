# InternData-N1: vision-language navigation data, a small policy and a benchmark

## Overview

A robot hears "walk past the sofa and stop at the window". It must drive there with its camera as its eyes.
This task is vision-language navigation (VLN).
[InternData-N1](https://huggingface.co/datasets/InternRobotics/InternData-N1) is a large VLN dataset of InternRobotics.
It holds the camera frames, the robot poses and the expert moves of many drives in simulated homes.
[InternNav](https://github.com/InternRobotics/InternNav) is the toolbox of the same group that trains and scores models on it.

This lesson makes the dataset usable in this repository, step by step:

1. Download a 71 GB part of the 7.8 TB dataset at a pinned commit.
2. Read its files without the InternNav package, and check the moves against the poses.
3. Train small policies on some homes and score them on other homes.
4. Switch off the instruction, the camera or the depth, and see what each input is worth.

<p align="center">
  <img src="assets/flow_int-internnav-pipeline.png" alt="install.sh downloads 34 scenes of InternData-N1 from the Hugging Face Hub at a pinned commit and unpacks them. data.py reads the frames, poses, actions and instructions. features.py turns each frame into ResNet-18 numbers and a depth grid on a GPU. bench.py trains small policies on the training scenes and scores them on held-out scenes, also without text, vision or depth. The result files go to results/." width="860">
</p>

*Read from left to right; the dashed frame is the GPU job, the other steps run once on any machine.*

| Term | Meaning in this lesson |
|---|---|
| Episode | One drive: one instruction, a list of frames, one pose and one move for each frame |
| Scene | One simulated home. All episodes of a scene share its rooms |
| Held-out scene | A home that the policy never sees in training. Scores on it show how well the policy generalizes |
| Move (action) | VLN-CE moves: STOP, FORWARD (0.25 m), LEFT (turn 15 degrees), RIGHT (turn 15 degrees) |
| Waypoint | A future position of the robot on the floor, in metres. The robot is the origin: x ahead, y to the left |
| Teacher forcing | The policy sees the true frames and the true previous move of the expert at each step |
| Success proxy | The first STOP of the policy on the expert path lies within 3 m of the goal. A real success needs a simulator |
| Feature | A short list of numbers that a frozen network computes from one image or one sentence |

## Core Architecture

### The data

InternData-N1 has three parts. This lesson uses two of them.

| Part | What is inside | Used here |
|---|---|---|
| VLN-CE | Habitat drives on R2R instructions in Matterport3D homes. Moves are discrete. Five camera heights and tilts for each drive | 23 R2R scenes: 2,030 episodes, 123,093 frames for each camera |
| VLN-PE | The same R2R paths driven in Isaac Sim by a humanoid, a dog robot and a wheeled robot | Only the instruction files |
| VLN-N1 | Smooth camera paths in six home sets, with instructions that a language model rewrote | The 11 Replica scenes, ZED camera |

What the files hold, as read by [`data.py`](data.py):

| Subset | Per frame | Per episode |
|---|---|---|
| VLN-CE R2R | RGB `jpg` 640 x 480, depth `png` in millimetres, 4 x 4 camera pose, the move | The instruction, the length |
| VLN-N1 Replica | 4 x 4 camera pose, 3 x 3 camera matrix | RGB and depth as MP4 (480 x 272, 10 fps), sub-instructions with frame ranges, one summary instruction |

Three facts of the format decide how the code reads it. The tests check each one.

| Fact | Cause | Effect in the code | Test |
|---|---|---|---|
| The move of frame 0 is -1 | The file stores the move that led to each frame | `next_actions()` shifts the list by one and adds STOP, as InternNav does | `test_next_actions_follow_the_internnav_shift` |
| FORWARD moves the camera 0.250 m, LEFT and RIGHT turn it by 15.0 degrees | These are the VLN-CE step sizes | The success proxy can use the poses as a map of the path | `test_real_vlnce_steps_are_25cm_and_15deg` |
| VLN-N1 cameras look along minus z, VLN-CE cameras along plus z | VLN-N1 uses the OpenGL camera, VLN-CE the vision camera | `yaw_and_xy(pose, forward_sign)` takes the sign | `test_real_vln_n1_heading_follows_the_travel_direction` |

### The policies

| Policy | Input | Output | After |
|---|---|---|---|
| `ActionPolicy` | Instruction, RGB features, depth grid, previous move; one step after the other (a GRU) | STOP, FORWARD, LEFT or RIGHT | The Seq2Seq and CMA baselines of VLN-CE (Krantz et al. 2020, arXiv 2004.02857) |
| `WaypointPolicy` | Instruction, RGB features, depth grid, the last two steps | 8 waypoints, one each 0.3 s, 2.4 s ahead | A simple regressor; InternVLA-N1 predicts waypoints with a diffusion head |

Two kinds of frozen features feed them. [`features.py`](features.py) computes them once on a GPU.

| Backbone | Image | Instruction | Why |
|---|---|---|---|
| `resnet18` | ResNet-18 trained on ImageNet: 512 numbers | Words learned from scratch from the training instructions | A small, common start |
| `clip` | CLIP ViT-B/32 image embedding: 512 numbers | CLIP text states: 512 numbers for each token | CLIP has learned from pictures and captions together, so words and views share one space |

### Files of this folder

| File | Content |
|---|---|
| [`install.sh`](install.sh) | Environment, download of the subset at the pinned commit, unpacking |
| [`data.py`](data.py) | Readers for VLN-CE and VLN-N1, pose helpers, waypoints |
| [`features.py`](features.py) | Frozen ResNet-18 or CLIP features, one `.npz` file for each scene |
| [`policy.py`](policy.py) | `ActionPolicy`, `WaypointPolicy`, the vocabulary |
| [`bench.py`](bench.py) | Training, scoring, baselines, merging of result files |
| [`tests/test_internnav.py`](tests/test_internnav.py) | 15 tests |
| [`env/`](env/) | `pyproject.toml` and `uv.lock` of the environment |
| `results/` | `ce_benchmark.json`, `n1_benchmark.json` |
| [`../../slurms/internnav_bench.sh`](../../slurms/internnav_bench.sh) | The GPU job: features, 55 trainings, merge |

## Prerequisites

| Item | Value |
|---|---|
| Account | A Hugging Face account that accepted the license of InternData-N1 on its page. The license form asks for name, e-mail and affiliation |
| Token | `HF_TOKEN` in the environment, or `~/.config/hf/token.env` |
| Disk | 71 GB for the download, 190 GB unpacked, 1.3 GB of features |
| Machine | Linux with `pixi` (it runs `uv`). A GPU for the features (CPU works, slower). The policies also train on a CPU |
| Environment | Python 3.11, torch 2.6.0, torchvision 0.21.0, transformers 4.51.3, PyAV 14.2.0 (`env/uv.lock`) |
| Data folder | `$IMV_DATA` (default `~/imv_data`) |

## Quickstart

Run each command from the repository root.

```bash
# 1. environment, download (71 GB) and unpacking: about 1 h on a fast link
bash integrations/internnav/install.sh

# 2. tests: 15 pass in about 1 minute on a CPU
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
$IMV_DATA/internnav/venv/bin/python -m pytest -q integrations/internnav/tests

# 3. the whole benchmark on a GPU node (Slurm)
sbatch slurms/internnav_bench.sh
```

Without Slurm, run the stages by hand. Each command prints one line for each scene or run.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=$IMV_DATA/internnav/venv/bin/python
X=$IMV_DATA/interndata_n1/extracted
$PY -m integrations.internnav.features ce --src $X/vln_ce_r2r --out $IMV_DATA/internnav/features/ce
$PY -m integrations.internnav.features n1 --src $X/vln_n1_replica_zed --out $IMV_DATA/internnav/features/n1
$PY -m integrations.internnav.bench ce --variants full no_text --seeds 0 1 2
$PY -m integrations.internnav.bench n1 --variants-n1 full --seeds 0 1 2
```

The bench prints lines such as `[ce] full seed 0: acc 0.605 f1 0.450 succ 0.119` and writes `integrations/internnav/results/ce_benchmark.json`.
Training curves go to `$TENSORBOARD_ROOT/internnav/`: `tensorboard --logdir $TENSORBOARD_ROOT/internnav`.

### Watch the training and its versions

The job writes TensorBoard event files, and [MLflow tracking](../mlflow_tracking/README.md) turns them into curves and versions. The experiment is `internnav`. Read `n1/full/seed0/val_ade` first: the mean position error on held-out paths, lower is better.

```bash
export IMV_DATA=${IMV_DATA:-$HOME/imv_data}
PY=${IMV_MLFLOW:-$IMV_DATA/mlflow}/venv/bin/python
$PY -m integrations.mlflow_tracking.track status --match internnav/    # step, loss and remaining time in the terminal
$PY -m integrations.mlflow_tracking.track versions interndata-n1-small-navigation-policies    # weights with their download command
bash integrations/mlflow_tracking/serve.sh    # curves in the browser; stays open until Ctrl+C
```

## API/Interface

### Commands

| Command | Arguments | Output |
|---|---|---|
| `python -m integrations.internnav.features ce\|n1` | `--src`, `--out`, `--settings` (camera of VLN-CE), `--backbone resnet18\|clip`, `--shard K/N`, `--device` | One `.npz` for each scene (and camera) |
| `python -m integrations.internnav.bench ce` | `--variants`, `--seeds`, `--epochs` (25), `--lr` (1e-3), `--save` | `results/ce_benchmark.json` |
| `python -m integrations.internnav.bench n1` | `--variants-n1`, `--seeds` | `results/n1_benchmark.json` |
| `python -m integrations.internnav.bench merge OUT IN...` | Result files of parallel runs | One file with the summary over seeds |

### Variants

| Variant | What changes | Question it answers |
|---|---|---|
| `full` | Nothing | How good is the policy with all inputs? |
| `no_text` | The instruction becomes one empty token | Does the policy use the words? |
| `no_vision` | RGB and depth become zeros | Does the policy look at the room? |
| `no_depth` | Depth becomes zeros (task A) | What does depth add to RGB? |
| `clip_full`, `clip_no_text` | CLIP features for image and words | Do pretrained, aligned features let the words matter? |

### Splits

| Task | Train | Validation (best epoch) | Test |
|---|---|---|---|
| A, VLN-CE R2R | 13 scenes | `D7G3Y4RVNrH`, `GdvgFV5R1Z5`, `HxpKQynjfin`, `YmJkqBEsHnH`, `gZ6f7yhEvPG` | `jh4fc5c5qoQ`, `VVfe2KiqLaN`, `dhjEzFoUFzH`, `Pm6F8kyY3z2`, `XcA2TqTSSAj` |
| B, VLN-N1 Replica | 7 scenes | `apartment_1` | `office_0`, `frl_apartment_4`, `room_0` |

## Results

Each number is the mean of 5 trainings with seeds 0 to 4. The brackets hold the 95 % t-interval over these seeds.
The intervals cover the randomness of training. They do not cover the choice of the test homes.
Sources: [`results/ce_benchmark.json`](results/ce_benchmark.json) and [`results/n1_benchmark.json`](results/n1_benchmark.json).

### Task A: the next move (VLN-CE, 5 held-out homes)

The test set has 327 episodes with 18,411 frames.
Macro F1 is the mean quality over the four moves. The rare STOP counts as much as the frequent FORWARD.
STOP recall is the share of true stops that the policy finds.

| Policy | Accuracy | Macro F1 | Success proxy | STOP recall |
|---|---|---|---|---|
| Always FORWARD (no learning) | 0.623 | 0.192 | 0.000 | 0.00 |
| Repeat the previous expert move | 0.535 | 0.346 | 0.000 | 0.00 |
| `full` | 0.574 [0.529, 0.619] | 0.446 [0.429, 0.462] | 0.246 [0.144, 0.349] | 0.22 |
| `no_text` | 0.626 [0.605, 0.647] | 0.464 [0.454, 0.473] | 0.174 [0.115, 0.234] | 0.14 |
| `no_vision` | 0.559 [0.533, 0.585] | 0.393 [0.381, 0.404] | 0.025 [-0.002, 0.052] | 0.11 |
| `no_depth` | 0.555 [0.514, 0.597] | 0.427 [0.412, 0.443] | 0.221 [0.118, 0.325] | 0.21 |
| `clip_full` | 0.608 [0.561, 0.656] | 0.465 [0.432, 0.498] | 0.193 [0.122, 0.263] | 0.16 |
| `clip_no_text` | 0.617 [0.569, 0.666] | 0.451 [0.437, 0.465] | 0.114 [0.093, 0.134] | 0.09 |

What the table says:

| Observation | Likely reason |
|---|---|
| "Always FORWARD" has 62 % accuracy and never arrives | 62 % of the test moves are FORWARD. Read macro F1 and the success proxy, not accuracy alone |
| The camera matters most. Without it, the success proxy falls from 0.246 to 0.025 | Only the views tell the policy where it is in the home |
| Words show no clear gain with ResNet-18 features: 0.246 with text, 0.174 without, and the intervals overlap | 1,621 training sentences are few to learn word meanings from zero |
| With CLIP features, words raise the success proxy from 0.114 to 0.193. The two intervals overlap by about 0.01 | CLIP already links words and pictures. The next move itself does not get more accurate |
| Depth shows no clear gain in the success proxy | The intervals of `full` and `no_depth` overlap |

Then the camera moves down and tilts, with no new training:

| Policy | Camera | Accuracy | Macro F1 | Success proxy | STOP recall |
|---|---|---|---|---|---|
| `full` | 1.25 m, 0 degrees | 0.574 [0.529, 0.619] | 0.446 [0.429, 0.462] | 0.246 [0.144, 0.349] | 0.22 |
| `full` | 0.60 m, 30 degrees down | 0.514 [0.437, 0.590] | 0.405 [0.371, 0.438] | 0.428 [0.356, 0.499] | 0.71 |
| `clip_full` | 1.25 m, 0 degrees | 0.608 [0.561, 0.656] | 0.465 [0.432, 0.498] | 0.193 [0.122, 0.263] | 0.16 |
| `clip_full` | 0.60 m, 30 degrees down | 0.593 [0.506, 0.680] | 0.427 [0.392, 0.462] | 0.520 [0.445, 0.596] | 0.52 |

The success proxy goes up on the unknown camera, but macro F1 goes down.
The policy says STOP far more often there, and some of these stops fall near the goal.
Read both scores together.

### Task B: the next 8 waypoints (VLN-N1 Replica, 3 held-out homes)

The test set has 17,349 frames.
ADE is the mean distance between the predicted and the true waypoints. FDE is the distance at the last waypoint, 2.4 s ahead.
Lower is better.

| Policy | ADE (m) | FDE (m) |
|---|---|---|
| Stand still | 0.444 | 0.766 |
| Keep the last speed | 0.114 | 0.262 |
| `full` | 0.099 [0.096, 0.103] | 0.206 [0.198, 0.213] |
| `no_text` | 0.077 [0.075, 0.080] | 0.169 [0.164, 0.173] |
| `no_vision` | 0.085 [0.084, 0.086] | 0.201 [0.199, 0.204] |
| `clip_full` | 0.096 [0.093, 0.099] | 0.198 [0.193, 0.203] |
| `clip_no_text` | 0.072 [0.058, 0.087] | 0.156 [0.131, 0.181] |

All policies beat "keep the last speed", so the camera path is not only a straight line.
The policies without text have the lowest mean errors, with ResNet-18 and with CLIP.
A likely reason: only 7 training homes exist, and a sentence can work as a name tag for one path.
The policy then learns the tag, and the tag means nothing in a new home.

## Verification

### Tests

`$IMV_DATA/internnav/venv/bin/python -m pytest -q integrations/internnav/tests` prints `15 passed`.

| Test | Independent computation |
|---|---|
| `test_step_motion_recovers_the_actions_of_a_synthetic_rollout` | Poses built from known moves |
| `test_future_waypoints_in_the_robot_frame` | A straight drive and an explicit rotation of world offsets |
| `test_depth_grid_matches_a_loop` | A Python loop over the cells |
| `test_macro_f1_matches_a_confusion_matrix` | F1 from a confusion matrix |
| `test_stop_success_proxy` | Distances on a straight 5 m path |
| `test_t_interval_matches_the_textbook_quantile` | The t quantile 2.776 for 4 degrees of freedom |
| `test_merge_creates_the_folder_and_writes_strict_json` | Two hand-written run files, one with an infinite distance |
| `test_policy_is_causal_and_ablations_cut_inputs` | A change of future frames leaves past outputs unchanged |
| `test_word_padding_does_not_change_the_output` | One sentence alone and in a batch with a longer one |
| `test_frozen_text_features_path` | CLIP-like token states with and without padding |
| `test_a_tiny_policy_learns_actions_that_only_the_instruction_explains` | Synthetic drives where only the words tell left from right: 100 % with text, 50 % without |
| `test_real_vlnce_steps_are_25cm_and_15deg`, `test_real_vln_n1_heading_follows_the_travel_direction` | The downloaded files (skipped without them) |

### Jobs

One GPU job made all numbers. It used one A100 with 40 GB.

| Item | Value | Source |
|---|---|---|
| Slurm job | 26326956 | `slurms/internnav_bench.sh` |
| Trainings | 55 of 55 finished: 30 for task A, 25 for task B | One result file for each training |
| Features | 16 minutes for the CLIP features. The ResNet-18 features came from job 26326883 in 11 minutes | Job logs |
| Training and scoring | 41 minutes, 4 trainings at a time | Job log |
| GPU load during training | 83 % on average, 6 GB of memory at most | `nvidia-smi` samples each 30 s |

The models are small, so one GPU of any size is enough.
The merge of the result files ran after the job, with `bench merge`.

## Licenses and limits

| Material | Terms | What follows for this repository |
|---|---|---|
| InternData-N1 | The Hub tag says CC BY-SA 4.0; the license form and the README say CC BY-NC-SA 4.0. We follow the stricter one | No commercial use. This repository holds code and numbers only. The trained weights are on the Hub under CC BY-NC-SA 4.0: [`interndata-n1-small-navigation-policies`](https://huggingface.co/anatolicvs/interndata-n1-small-navigation-policies/tree/e5733467c8576480e773584be317cbbc57929d71). The feature files are not published |
| InternNav | MIT | Submodule `third_party/InternNav`; this folder copies no InternNav code |
| CLIP ViT-B/32 | MIT (github.com/openai/CLIP) | Downloaded at run time |
| ResNet-18 weights | torchvision (BSD-3-Clause) | Downloaded at run time |
| Matterport3D scenes | Own terms of use, signed by each user | Needed for a closed-loop test in Habitat. Not downloaded |

| Limit | Effect |
|---|---|
| Offline scores | The policy sees the expert's frames. It never sees the views that its own errors would cause. A closed-loop test in a simulator is the real measure |
| Small subset | 23 of 61 R2R scenes of VLN-CE and 11 Replica scenes. Large models trained on all 7.8 TB reach far more |
| Previous move as input | Under teacher forcing the previous move often equals the next one. Accuracy then rewards copying; the success proxy does not |
| VLN-N1 depth | The depth video has 8 bits and no stated scale: the lesson uses it as relative depth |
