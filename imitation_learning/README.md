# Imitation Learning: teach the SO-101 arm by demonstration

## Overview

You move a simulated robot arm with your keyboard and record what you do.
A neural network then learns to repeat the task alone. You measure how often it succeeds.
When it fails, you learn why, and you fix it with better data or a better model.

This folder is a self-paced lesson for practitioners. It has three labs on one pipeline:
teleoperate, prepare data, train, evaluate, improve.
The material comes from Homework 3 of the ETH Zurich robot learning course 2026.
Its deadline, grading and submission rules are not part of this lesson.

New to the topic? Read [`tutorials/icml2018_il/`](tutorials/icml2018_il/README.md) first.
It explains what imitation learning is, why robotics needs it, and why plain copying fails.

| Lab | Skill you learn | Task in simulation | Target (self-check) |
|---|---|---|---|
| 1. Behavioral cloning | Collect demonstrations; train a policy that predicts action chunks | Pick a cube, move it around an obstacle, drop it in a bin | Success rate 85 % or more on 100 episodes |
| 2. DAgger | Find where the policy fails; add expert data exactly there | The same task; the obstacle now appears in new places | Success rate 85 % or more with the moved obstacle |
| 3. Goal-conditioned policy | One policy for several tasks; the goal is an input | Three cubes; the policy must take the cube of the named color | About 50 % is a strong result |

The targets are the upper thresholds of the original course. Use them to judge your own result.

### What you write, and what is given

| You write | File | Open blocks |
|---|---|---|
| The policy networks | `hw3/model.py` | `ObstaclePolicy`, `MultiTaskPolicy`, the arguments of `build_policy` |
| The training step | `scripts/train.py` | `EPOCHS`, `BATCH_SIZE`, `LR`, the batch step in `train_one_epoch` and `evaluate`, optimizer and scheduler |

A script stops with `NotImplementedError` until you complete these blocks.
All other code is given: simulation, teleoperation, data storage, action computation, evaluation.
The Python package keeps its historical name `hw3`.

### Words

| Word | Meaning in this document |
|---|---|
| lesson root | `imitation_learning/` |
| demonstration | One recorded episode of you doing the task. |
| state | The numbers that the policy sees: gripper position, cube position, obstacle position. |
| action | The change of the state from one step to the next: $`a_t = s_{t+1} - s_t`$. |
| action chunk | A block of the next 16 actions. The policy predicts one chunk per call. |
| policy | The network that maps a state to an action chunk. |
| checkpoint | One saved policy with its normalization numbers: a `.pt` file. |
| success rate (SR) | Share of evaluation episodes in which the cube ends in the bin. |
| out of distribution | A situation that the training data does not contain. |
| store | A `.zarr` folder with recorded arrays. See <https://zarr.readthedocs.io/en/stable/>. |

## Core Architecture

```mermaid
flowchart LR
  K["configure_keys.py<br/>your key map"] --> T["record_teleop_demos.py<br/>you demonstrate"]
  T --> R["Raw store<br/>datasets/raw/.../teleop/"]
  R --> C["compute_actions.py<br/>states -> actions"]
  C --> P["Processed store<br/>datasets/processed/..."]
  P --> TR["train.py<br/>your policy + your loop"]
  TR --> CK["Checkpoint<br/>checkpoints/.../best_model_*.pt"]
  CK --> E["eval.py<br/>success rate"]
  E -- "fails in new situations" --> DG["dagger_eval.py<br/>you take over when it fails"]
  DG --> RD["Raw store<br/>datasets/raw/.../dagger/"]
  RD --> C
```

The loop on the right is the central lesson: evaluate, see the failure, add data there, train again.

### Where each step runs

| Step | Needs | Machine |
|---|---|---|
| `configure_keys.py`, `record_teleop_demos.py`, `dagger_eval.py` | A window and a keyboard (OpenCV window) | A laptop or workstation with a display. The course tested macOS and Ubuntu. |
| `compute_actions.py`, `train.py` | CPU or GPU. Policies under 1M parameters are enough for labs 1 and 2. | Laptop or cluster |
| `eval.py --headless` | A renderer: the simulation opens one at start, also without a window | Cluster with `MUJOCO_GL=egl`, or the laptop |

Copy the folders `datasets/` and `checkpoints/` between the two machines, for example with `rsync`.

### States

The raw store holds the observations of the simulation. You choose the inputs of your policy with `--state-keys`.
A key accepts a column slice, for example `"state_cube[:3]"`.

| Key | Size | Content |
|---|---|---|
| `state_ee_xyz` | 3 | End-effector position (x, y, z). |
| `state_ee_full` | 7 | End-effector position and orientation quaternion (w, x, y, z). |
| `state_joints` | 6 | Joint angles: Rotation, Pitch, Elbow, Wrist_Pitch, Wrist_Roll, Jaw. Evaluation removes the Jaw: 5 values. |
| `state_gripper` | 1 | Gripper (Jaw) opening angle. |
| `state_cube` | 7 | Cube position and quaternion. |
| `state_obstacle` | 3 | Obstacle position. Zero if the scene has no obstacle. |
| `goal_pos` | 3 | Bin center. Needed when the bin moves (lab 3). |

Keys of the multi-cube scene (recorded with `--multicube`):

| Key | Size | Content |
|---|---|---|
| `original_pos_cube_red`, `original_pos_cube_green`, `original_pos_cube_blue` | 7 each | State of each cube: position and quaternion. |
| `state_goal` | 3 | One-hot code of the target color: red, green, blue. |

### Actions

`compute_actions.py` turns recorded states into actions: $`a_t = s_{t+1} - s_t`$.

```math
\textcolor{#3078db}{a_t} = \textcolor{#168874}{s_{t+1}} - \textcolor{#168874}{s_t}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{a_t} &\quad \textcolor{#3078db}{\textbf{action}\text{: what the policy learns to output}}
\\ \textcolor{#168874}{s_{t+1}} &\quad \textcolor{#168874}{\textbf{next state}\text{: recorded state one step later}}
\\ \textcolor{#168874}{s_t} &\quad \textcolor{#168874}{\textbf{current state}\text{: recorded state at step } t}
\end{aligned}
```

| `--action-space` | Action | Trade-off |
|---|---|---|
| `ee` | End-effector position change, 3 values | Simplest to learn. No task here needs a rotation. |
| `ee_full` | Position change and rotation change, 6 values | More general, needs more data. |
| `joints` | Joint angle change, 5 values | No inverse kinematics at run time, hardest to learn. |

Rule of thumb from the course: a more complex action space needs more teleoperation.

### Why action chunks

The policy does not decide one small step at a time. It commits to the next 16 steps.
This hides the pauses and jitter of a human demonstrator, and it makes the motion smooth.
`hw3/dataset.py` builds the training pairs: the state at step $`t`$ and the actions $`t`$ to $`t+15`$.
A chunk never crosses the end of an episode (`build_valid_indices`).

## Prerequisites

| Need | Value |
|---|---|
| On the cluster | pixi default environment: torch, mujoco, zarr, OpenCV, dm-control, pyquaternion (all present) |
| Load pixi | `source /etc/profile.d/modules.sh && module load maxwell pixi` |
| Run a script with pixi | `PYTHONPATH=. pixi run --frozen python scripts/NAME.py` from the lesson root. Without `PYTHONPATH=.` the import of `hw3` fails. |
| On a laptop | `uv venv --python 3.12`, then `source .venv/bin/activate`, then `uv pip install -e .` in this folder. `PYTHONPATH` is then not necessary. |
| Before this lesson | [`robot_control_mdps/`](../robot_control_mdps) (joint control against end-effector control), [`fundamentals/mujoco_basics/`](../fundamentals/mujoco_basics/README.md) |

## Quickstart

Run each command from the lesson root. The commands below use the laptop form (`python ...`).
On the cluster, put `PYTHONPATH=. MUJOCO_GL=egl pixi run --frozen` in front of `python`.

### Lab 1: behavioral cloning

1. Set your keys. The script asks for one key per motion and writes `hw3/keymap.json`.

   ```bash
   python scripts/configure_keys.py
   ```

2. Record 15 to 20 demonstrations. Controls are in the table below.

   ```bash
   python scripts/record_teleop_demos.py
   ```

3. Compute the actions. The output is `datasets/processed/single_cube/processed_ee_xyz.zarr`.

   ```bash
   python scripts/compute_actions.py --action-space ee
   ```

4. Complete the open blocks in `hw3/model.py` (`ObstaclePolicy`) and `scripts/train.py`.
   Start small: an MLP from the state to `chunk_size * action_dim` numbers, with a mean-squared-error loss.

5. Train. Include the obstacle in the state: lab 2 reuses this policy.

   ```bash
   python scripts/train.py --zarr datasets/processed/single_cube/processed_ee_xyz.zarr --policy obstacle --state-keys state_ee_xyz state_gripper "state_cube[:3]" state_obstacle --action-keys action_ee_xyz action_gripper
   ```

6. Watch the policy.

   ```bash
   python scripts/eval.py --checkpoint checkpoints/single_cube/best_model_ee_xyz_obstacle.pt
   ```

7. Measure the success rate without a window: 100 episodes.

   ```bash
   python scripts/eval.py --checkpoint checkpoints/single_cube/best_model_ee_xyz_obstacle.pt --headless --num-episodes 100
   ```

Teleoperation controls (the keys are your choice in step 1; these are the suggestions):

| Action | Suggested key | Effect |
|---|---|---|
| `record` | Space | Start or pause the recording of an episode. |
| `end_episode` | Enter | Save the episode and reset the scene. |
| `reset` | R | Drop the episode and reset the scene. Use it after a mistake. |
| `escape` | ESC | Save and quit. All episodes of the session go into one store. |

How to demonstrate well:

| Rule | Reason |
|---|---|
| Do not stand still while recording. | The recorder writes a step all the time. Idle steps teach the policy to do nothing. |
| Do not end an episode at once after the drop. | The last action chunks need steps after the drop. |
| Move the same way each time. | Two different styles for one situation confuse a policy with one answer. |
| Let the cube fall into the bin. | Success needs the cube inside the bin and below 4 cm. A cube that stays in the gripper does not count. |

Teach-back question: "My policy reaches 40 %. What do I try first?"
Gap check: most failures come from too little data or too few parameters. Watch the failures before you change anything.

### Lab 2: DAgger

The policy only knows the situations of your demonstrations.
Move the obstacle, and the policy meets states it never saw. DAgger adds your corrections in exactly those states.

1. Measure the problem. In 80 % of the episodes, the flag moves the obstacle 8 cm along x.

   ```bash
   python scripts/eval.py --checkpoint checkpoints/single_cube/best_model_ee_xyz_obstacle.pt --adversarial-obstacle --headless --num-episodes 100
   ```

2. Watch several failures without `--headless`. Name the failure: collision, missed grasp, wrong path.

3. Run the policy and take over when it starts to fail. The `record` key switches between policy and you.
   Only your steps go into the store `datasets/raw/single_cube/dagger/`.

   ```bash
   python scripts/dagger_eval.py --checkpoint checkpoints/single_cube/best_model_ee_xyz_obstacle.pt --num-episodes 10
   ```

4. Compute the actions again. The script merges the `teleop` and `dagger` stores.

   ```bash
   python scripts/compute_actions.py --action-space ee
   ```

5. Train again with the command of lab 1. The checkpoint name gets the suffix `_daggerNep`.

6. Repeat steps 1 to 5 until the success rate is high.

Do you need far more than 25 DAgger episodes? Then change the model size or your teleoperation style.
The theory behind this lab, with a measured experiment: [`tutorials/icml2018_il/`](tutorials/icml2018_il/README.md).

Teach-back question: "Why do I record only my corrections, not the whole episode?"
Gap check: the steps of the policy carry the policy's own mistakes. Only expert actions are good labels.

### Lab 3: one policy, three goals

The scene has a red, a green and a blue cube. Each episode names one color.
Cube positions and the bin position change in each episode. The policy gets the goal as an input.

1. Record demonstrations in the multi-cube scene.

   ```bash
   python scripts/record_teleop_demos.py --multicube
   ```

2. Compute the actions.

   ```bash
   python scripts/compute_actions.py --action-space ee --datasets-dir ./datasets/raw/multi_cube
   ```

3. Write `MultiTaskPolicy` in `hw3/model.py`. The same network as in lab 1 is a valid start.

4. Train with all goal inputs.

   ```bash
   python scripts/train.py --zarr datasets/processed/multi_cube/processed_ee_xyz.zarr --policy multitask --state-keys state_ee_xyz state_gripper "original_pos_cube_red[:3]" "original_pos_cube_green[:3]" "original_pos_cube_blue[:3]" state_goal goal_pos --action-keys action_ee_xyz action_gripper
   ```

5. Evaluate.

   ```bash
   python scripts/eval.py --checkpoint checkpoints/multi_cube/best_model_ee_xyz_multitask.pt --multicube --headless --num-episodes 100
   ```

This lab is much harder than labs 1 and 2. More teleoperation helps, but it is the expensive answer.
Think first about what the policy must learn. Example: can the input name the target cube position directly?

Teach-back question: "Why does this policy need `state_goal`, and the policy of lab 1 does not?"

## API/Interface

| Script | Main options | Output |
|---|---|---|
| `scripts/configure_keys.py` | `--output` | `hw3/keymap.json` |
| `scripts/record_teleop_demos.py` | `--multicube`, `--xml`, `--seed` | `datasets/raw/single_cube/teleop/TIME/` or `datasets/raw/multi_cube/teleop/TIME/` |
| `scripts/compute_actions.py` | `--action-space {ee,ee_full,joints}` (required), `--datasets-dir`, `--output` | `datasets/processed/TASK/processed_SPACE.zarr` |
| `scripts/train.py` | `--zarr` (required), `--policy {obstacle,multitask}`, `--chunk-size` (16), `--state-keys`, `--action-keys`, `--seed` (42) | `checkpoints/TASK/best_model_SPACE_POLICY.pt` (best validation loss) |
| `scripts/eval.py` | `--checkpoint` (required), `--headless`, `--num-episodes` (10), `--max-steps` (800), `--adversarial-obstacle`, `--multicube`, `--goal-cube`, `--seed` | Success rate on the terminal |
| `scripts/dagger_eval.py` | `--checkpoint` (required), `--num-episodes` (10), `--max-steps` (500), `--output-dir`, `--keymap` | `datasets/raw/single_cube/dagger/TIME/` |
| `student_eval/run_eval.py` | `--exercise {1,2,3}`, `--checkpoint` | A fixed benchmark: 100 episodes, seed 42. It also writes a signed result file of the original course; you do not need that file. |

| Class or function | File | Role |
|---|---|---|
| `BasePolicy` | `hw3/model.py:12` | Interface of each policy: `compute_loss(state, action_chunk)`, `sample_actions(state)`. |
| `SO100ChunkDataset` | `hw3/dataset.py:173` | Pairs of state and action chunk, normalized. |
| `Normalizer` | `hw3/dataset.py:15` | Mean and standard deviation of states and actions. Saved in the checkpoint. |
| `SO100SimEnv`, `SO100MulticubeSimEnv` | `hw3/sim_env.py:312`, `:401` | The two scenes. |
| `check_success` | `hw3/eval_utils.py:254` | Cube within 5 cm of the bin center (4 cm with three cubes) and below 4 cm height. |

A checkpoint stores the weights, the normalizer, the chunk size, and the state and action keys.
`eval.py` reads them, so the evaluation always uses the inputs of the training.

## Verification

| Check | Command (lesson root, cluster form) | Result on 2026-11-28 |
|---|---|---|
| Dependencies | `pixi run --frozen python -c "import zarr, cv2, dm_control, pyquaternion, torch, mujoco"` | All import. zarr 3.3.0, mujoco 3.5.0. |
| Scripts start | `PYTHONPATH=. MUJOCO_GL=egl pixi run --frozen python scripts/eval.py --help` (same for `train.py`, `dagger_eval.py`, `record_teleop_demos.py`) | Each prints its usage. Without `PYTHONPATH=.`: `ModuleNotFoundError: No module named 'hw3'`. |
| Scenes reset without a window | Both scenes built and reset with `MUJOCO_GL=egl` on `max-wng018` | 0.38 s. Without `MUJOCO_GL`: `an OpenGL platform library has not been loaded`. |
| Obstacle shift of lab 2 | Seed 0, obstacle x in both modes | -0.216 m (training), -0.295 m (`--adversarial-obstacle`) |
| Background experiment | `pixi run --frozen python -m pytest -q tutorials/icml2018_il` | 3 passed |
| Not verified | Training and evaluation from start to end | The open blocks and human demonstrations are the learner's part. No reference solution and no scripted expert exist yet. |

Fixed in this version: the old text named the flag `--adversarial`; the real flag is `--adversarial-obstacle`.
