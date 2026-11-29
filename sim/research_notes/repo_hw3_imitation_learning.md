# Imitation learning homework: code digest of the ETH robot-learning course

> **In one sentence.** This note answers how the imitation learning homework works.
> It follows the code: demonstrations, actions, a chunking policy, evaluation and DAgger data.

| Item | Value |
|---|---|
| Topic | Repository digest of `imitation_learning` (ETH robot-learning course, SO-100/SO-101 arm in MuJoCo) |
| Source | [imitation_learning](../../imitation_learning): [README.md](../../imitation_learning/README.md), [hw3](../../imitation_learning/hw3), [scripts](../../imitation_learning/scripts), [student_eval](../../imitation_learning/student_eval), [so101_gym/assets](../../imitation_learning/so101_gym/assets). The files used: `README.md`, `hw3/*.py`, `scripts/*.py`, `student_eval/run_eval.py`, `so101_gym/assets/*.xml` |
| Compiled | The original note gives no date |
| Read this when | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you look for a file, a signature or a number of the homework code |
| Search words | imitation learning, behaviour cloning, BC, action chunking, teleoperation, zarr, DAgger, HG-DAgger, MuJoCo, SO-100, SO-101, MSE, distribution shift, multitask, normalizer |

## At a glance

1. The homework is a small but complete behaviour-cloning pipeline with three classic failure modes of imitation learning built in. See [section 1](#1-what-this-homework-teaches-concept-map).
2. Teleoperation logs the state at a fixed 10 Hz into a zarr store. See [section 2.2](#22-teleoperation-and-raw-storage).
3. The recorder stores no actions. The script computes them offline as the change between consecutive achieved states. See [section 2.3](#23-action-computation).
4. The policy predicts a chunk of $`H`$ actions and runs it open-loop. This reduces compounding error and costs reactivity. See [section 2.7](#27-evaluation).
5. A success needs the cube to rest on the bin floor. Validation MSE is not the success rate. See [section 2.7](#27-evaluation).
6. The adversarial obstacle distribution is an 8-sigma input shift by design. See [section 1](#1-what-this-homework-teaches-concept-map) and [section 2.1](#21-scene-and-simulator).
7. The DAgger loop is human-gated (HG-DAgger): the recorder keeps only the takeover steps. See [section 2.8](#28-dagger-loop).
8. Several couplings can break a run.
   Examples: `build_policy` arguments, the 6-dim `state_joints`, the missing `--extra-zarr` flag. See [section 2.3](#23-action-computation), [section 2.5](#25-models) and [section 2.6](#26-training).

## Big picture

```mermaid
flowchart LR
    A["Teleoperation: 10 Hz, raw zarr"] --> B["compute_actions.py: delta actions"]
    B --> C["Dataset: normalizer, action chunks"]
    C --> D["Policy: MLP, MSE on the chunk"]
    D --> E["Evaluation: open-loop chunks, success check"]
    E --> F["DAgger: human takeover in adversarial scenes"]
    F --> A
```

## Contents

<!-- toc:start -->

- [At a glance](#at-a-glance)
- [Big picture](#big-picture)
- [How to read this note](#how-to-read-this-note)
- [Words and symbols](#words-and-symbols)
  - [Words](#words)
  - [Symbols](#symbols)
  - [Abbreviations](#abbreviations)
- [1. What this homework teaches (concept map)](#1-what-this-homework-teaches-concept-map)
- [2. Pipeline / architecture as implemented](#2-pipeline--architecture-as-implemented)
  - [2.1 Scene and simulator](#21-scene-and-simulator)
  - [2.2 Teleoperation and raw storage](#22-teleoperation-and-raw-storage)
  - [2.3 Action computation](#23-action-computation)
  - [2.4 Dataset](#24-dataset)
  - [2.5 Models](#25-models)
  - [2.6 Training](#26-training)
  - [2.7 Evaluation](#27-evaluation)
  - [2.8 DAgger loop](#28-dagger-loop)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| "(measured)" | The number comes from running the actual MuJoCo environment of the repository. The versions: `mujoco 3.5.0`, `torch 2.14`, `zarr 3.3`. The run used the pixi environment of the course. |
| (unverified) | The author did not verify the statement. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Source.** | The files of the repository that a section describes. |
| Section 3, section 3.6 and section 5 | The original cites these sections. They do not exist in this note. The citations stay as plain text. |

The original describes its method:

- The author checked every statement about the code against the source files.
- The author executed the reference solutions of section 3 end-to-end.
  - The chain: scripted-expert data, then `compute_actions.py`, then `train.py`, then `eval.py --headless`.
  - The original refers to section 3.6 for the validation log.
- Nothing in the note modifies the homework repository. All experiments ran on a scratchpad copy.
- The note serves the Agile Robots "Senior Robotic Learning Engineer" interview simulation.

| Goal | Read |
|---|---|
| See the whole homework in one page | [Section 1](#1-what-this-homework-teaches-concept-map) |
| Follow the data from the keyboard to the checkpoint | [Section 2.2](#22-teleoperation-and-raw-storage), [section 2.3](#23-action-computation), [section 2.4](#24-dataset), [section 2.6](#26-training) |
| Find the scene, the randomization and the obstacle numbers | [Section 2.1](#21-scene-and-simulator) |
| Understand evaluation and DAgger | [Section 2.7](#27-evaluation), [section 2.8](#28-dagger-loop) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Behaviour cloning | Train a policy to copy the demonstrations. | [Section 1](#1-what-this-homework-teaches-concept-map) |
| Teleoperation | A person drives the arm with the keyboard to record data. | [Section 2.2](#22-teleoperation-and-raw-storage) |
| Mocap body | A MuJoCo body that the keyboard moves. A weld constraint drags the end effector. | [Section 2.1](#21-scene-and-simulator) |
| Delta action | An action that is the change from one state to the next. | [Section 2.3](#23-action-computation) |
| Action chunk | The $`H`$ future actions that the policy predicts from one state. | [Section 2.4](#24-dataset) |
| Open-loop | The policy runs all $`H`$ actions of a chunk, then re-plans. | [Section 2.7](#27-evaluation) |
| Normalizer | An object with the mean and the std of each feature. The checkpoint stores it. | [Section 2.4](#24-dataset) |
| Distribution shift | The test inputs differ from the training inputs. | [Section 1](#1-what-this-homework-teaches-concept-map) |
| Adversarial obstacle mode | An obstacle distribution with a 20% centre zone and two zones at +8 cm and -8 cm. | [Section 2.1](#21-scene-and-simulator) |
| HG-DAgger | Human-gated DAgger: the policy drives and the human takes over. | [Section 2.8](#28-dagger-loop) |
| Takeover | A step under human control during the DAgger loop. | [Section 2.8](#28-dagger-loop) |
| Success rate | The share of evaluation episodes in which the cube rests in the bin. | [Section 2.7](#27-evaluation) |
| Multicube | The scene with three cubes and a goal cube. | [Section 2.1](#21-scene-and-simulator) |
| Harness | The compiled `eval_harness` of the autograder, or the code of `train.py`. | [Section 2.7](#27-evaluation) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`S`$ | State dimension. | [Section 2.4](#24-dataset) |
| $`A`$ | Action dimension. | [Section 2.4](#24-dataset) |
| $`H`$ | Chunk size (`--chunk-size`, default 16). | [Section 2.4](#24-dataset) |
| $`T`$ | Episode length in control steps (10 Hz). | [Section 1](#1-what-this-homework-teaches-concept-map) |
| $`s_t`$ | The state at step $`t`$. | [Section 1](#1-what-this-homework-teaches-concept-map) |
| $`a_t`$ | The action at step $`t`$. | [Section 2.3](#23-action-computation) |
| $`L`$ | The length of an episode. | [Section 2.3](#23-action-computation) |
| $`\otimes`$ | Written (x) in the source: the product in the formula of the relative rotation. | [Section 2.3](#23-action-computation) |
| $`\mathcal{N}`$ | A normal distribution. | [Section 1](#1-what-this-homework-teaches-concept-map) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| BC | behaviour cloning |
| IL | imitation learning |
| EE | end effector |
| MSE | mean squared error |
| SR | success rate |
| std | standard deviation |
| HG-DAgger | human-gated DAgger |

## 1. What this homework teaches (concept map)

> **Plain words.** You collect robot demonstrations, turn them into training pairs and train a policy. Then you test the policy in the simulator and collect more data where it fails.

The homework is a miniature but complete **behaviour-cloning (BC) production pipeline**.
It has the three classic failure modes of imitation learning (IL) built in as exercises.

The pipeline as a diagram:

```mermaid
flowchart TD
    A["Human teleop: 10 Hz, mocap keyboard"] --> B["Raw zarr: states, gripper ctrl, episode boundaries"]
    B --> C["compute_actions.py: action = next state minus state, for each action space"]
    C --> D["Processed zarr: state_(space), action_(space), action_gripper, plus all aux state arrays"]
    D -->|"--state-keys / --action-keys, with slicing a:b"| E["SO100ChunkDataset: Normalizer (mean/std), valid indices t up to end minus H, pairs of state s_t and action chunk a_t to a_t+H"]
    E --> F["ObstaclePolicy / MultiTaskPolicy: MLP, MSE (mean squared error) on the H x A chunk"]
    F --> G["eval.py / eval_harness: chunk executed open-loop, re-plan every H, success = cube resting in bin, 800-step cap"]
    G --> H["dagger_eval.py: policy runs in the ADVERSARIAL obstacle distribution, human intervenes, states + expert ctrl recorded"]
    H -->|"HG-DAgger takeover data (only human-controlled steps)"| A
```

Concepts, and where each one lives in the code:

- **Teleoperation as data collection.**
  - Where: `scripts/record_teleop_demos.py`, `hw3/teleop_utils.py`.
  - The keyboard nudges a MuJoCo mocap body. Each key press changes 1 cm, 10 deg or 0.1 rad (jaw).
  - A weld constraint drags the end effector (EE).
  - The recorder logs data at a fixed 10 Hz, regardless of operator activity.
- **Chunked, append-only dataset storage.**
  - Where: `ZarrEpisodeWriter` (zarr v3, Blosc-zstd, flush every 12 steps).
  - The episode boundaries are a cumulative `meta/episode_ends` array.
  - Discarding an episode truncates the arrays back to the last boundary.
- **Delta action spaces.**
  - Where: `scripts/compute_actions.py`.
  - The script derives the actions offline from consecutive **achieved** states.
  - The three spaces: `ee` (3), `ee_full` (3 + relative-rotation Euler 3), `joints` (5).
  - The gripper action is the recorded jaw **command**, absolute.
- **Feature-wise normalization.**
  - Where: `hw3/dataset.py::Normalizer`.
  - It stores the mean and the standard deviation (std) of each dimension, with a 1e-6 floor.
  - The checkpoint stores this object.
  - The same object de-normalizes the actions at inference.
- **Action chunking.**
  - Where: `SO100ChunkDataset`, `BasePolicy.sample_actions`.
  - The policy predicts $`H`$ future actions from $`s_t`$.
  - It executes all $`H`$ actions open-loop, then re-plans.
  - This reduces compounding error. It costs reactivity.
- **MSE regression policy.**
  - Where: `ObstaclePolicy` (student TODO).
  - The likelihood is a unimodal Gaussian.
  - This is fine when the demonstrations are consistent.
  - Otherwise the policy averages multimodal behaviour.
- **Closed-loop evaluation and success criteria.**
  - Where: `hw3/eval_utils.py::check_success`, `scripts/eval.py`.
  - Val MSE is not the success rate (SR).
  - Success means that the cube **rests on the bin floor**, within 5 cm in xy (4 cm in multicube).
  - An episode lasts up to 800 steps.
  - The autograder runs 100 seeded episodes.
- **Distribution shift by design.**
  - Where: `SO100SimEnv.obstacle_mode="adversarial"`.
  - Training: the obstacle $`x`$ is $`x \sim \mathcal{N}(0, 1\ \text{cm})`$.
  - Adversarial: 20% centre, 40% at +8 cm, 40% at -8 cm. Each has 0.5 cm noise.
  - The result is an $`8\sigma`$ input shift.
- **Human-gated DAgger.**
  - Where: `scripts/dagger_eval.py`.
  - The policy drives. The human takes over when it fails.
  - The recorder keeps only the takeover steps.
  - `compute_actions.py` aggregates this data with the original demos. Then you retrain.
- **Goal-conditioned multitask IL.**
  - Where: `SO100MulticubeSimEnv`, `MultiTaskPolicy`.
  - The scene has three identical cubes and a randomized bin slot.
  - The state holds a goal one-hot and the bin position.
  - The task is harder because the same observation prefix must map to different actions, depending on the goal.
- **Reproducible, tamper-evident evaluation.**
  - Where: `student_eval/run_eval.py` and the compiled `eval_harness`.
  - Input: model code, checkpoint, seed 42 and 100 episodes. Output: a signed `.hwresult` file.
  - The model must be reconstructible from default constructor arguments.

**Why it matters.** For the target role, this is exactly the loop that the job description calls a "data-to-model pipeline".
The loop is "collection -> processing -> training -> evaluation -> targeted re-collection".
It runs at toy scale.
It exposes every coupling between the stages (section 5).

## 2. Pipeline / architecture as implemented

> **Plain words.** Follow one demonstration through the code. A person records it and a script turns it into actions. A policy learns from it. The evaluation tests the policy.

The subsections below give the file paths and the signatures.

### 2.1 Scene and simulator

**Source.** `hw3/sim_env.py`, `so101_gym/assets/*.xml`

> **Plain words.** XML files describe the arm, the cube, the wall and the bin. A Python class resets and steps this scene 10 times each second.

**Arm.** The file is `trs_so_arm100/so_arm100_ee.xml`.

| Fact | Value |
|---|---|
| Actuators | 6 position actuators: `kp=50`, `dampratio=1`, force range $`\pm 3.5`$ |
| Joints | `("Rotation","Pitch","Elbow","Wrist_Pitch","Wrist_Roll","Jaw")` |
| Jaw range | $`[-0.174, 1.75]`$ rad |
| Mocap weld | A weld joins the mocap body `mocap_target` to `ee_site`: `<equality><weld site1="mocap_target_site" site2="ee_site"/>` |
| Base position | World (-0.469, 0.5, 0) |

**Single-cube obstacle scene.** The file is `so100_transfer_cube_obstacle_ee.xml`. The values are for the keyframe `student_start` (measured).

| Object | Pose and size |
|---|---|
| EE | (-0.231, 0.500, 0.115) |
| Cube | (-0.23, 0.40, 0.02); a 4 cm cube; free joint `red_box_joint` |
| Lower wall | Body `obstacle` at (-0.22, 0.45, 0.06); half-extents (0.035, 0.01, 0.06); top at $`z = 0.12`$ |
| Upper wall | Body `upper_obstacle` at $`z = 0.34`$; half-height 0.10; bottom at $`z = 0.24`$ |
| Bin | Body at (-0.2, 0.7, 0.001); walls with a 6 cm half-extent; site `bin_center` at $`z = 0.02`$ above the body |

**The wall stands between the start pose/bin and the cube.**

- The start pose/bin has $`y \ge 0.5`$. The cube has $`y = 0.40`$.
- The only free corridor at the $`x`$ of the wall is the gap $`0.12 \lt z \lt 0.24`$.
- The fingertips must pass this gap twice.
- The fingertips sit 4.1 cm below `ee_site` (measured).

**Multicube scene.** The file is `so100_multicube_ee.xml`.

- The cubes are `red`, `green` and `blue` (free joints `*_box_joint`).
- The keyframe slots are at (-0.20, 0.35/0.45/0.55, 0.02).
- The default bin position is (-0.2, 0.7), with 4.5 cm half-extents.
- The scene has no obstacle.

**`BaseSO100SimEnv`.** This is a dataclass.
`control_hz=10.0` and `sim_dt=0.002` give `substeps=50` (measured).

`reset()` runs these steps:

1. `mj_resetDataKeyframe`.
2. `_apply_scene_reset_randomization()`.
3. `mj_forward`.
4. `set_targets(q)`. The arm ctrl stays frozen at the keyframe pose.
5. Set the mocap pose to the current EE pose.

`step()` runs 50 x `mj_step`.

`get_obs()` returns a dict with these keys:

| Key | Size | Content |
|---|---|---|
| `"joints"` | 6 | |
| `"ee"` | 7 | Position and quaternion (wxyz) |
| `"ee_pos"` | 3 | |
| `"gripper"` | 1 | |
| `"cube"` | 7 | |
| `"obstacle"` | 3 | |
| `"goal_pos"` | 3 | |
| `"cubes"` | 21 | Added by the multicube env |
| `"cubes_xyz"` | 9 | Added by the multicube env |
| `"goal"` | 3 | Added by the multicube env; one-hot |

**`SO100SimEnv` randomization.** The method is `_apply_scene_reset_randomization`.

| Item | Rule |
|---|---|
| Cube | Add noise $`\mathcal{N}(0, 0.006)`$ to xy |
| `obstacle_mode="train"` | Add noise $`\mathcal{N}(0, 0.01)`$ to the $`x`$ of both walls |
| `obstacle_mode="adversarial"` | With probability 0.2: the centre zone (std 0.01). Otherwise: a shift of $`\pm 0.08`$ m (std 0.005) |
| Measured over 300 resets | $`x \in [-0.314, -0.126]`$; zone split 18% / 43% / 39% |

- The code applies the randomization to `model.body_pos`, because the walls are static bodies.
- This is a MuJoCo detail: static body positions live in `MjModel`. Free-joint objects live in `MjData.qpos`.

**`SO100MulticubeSimEnv`.**

- `sample_multicube_layout` builds the layout in three steps:
  1. Permute the 4 slots (3 cube slots and 1 bin slot) with `rng.permutation`.
  2. Add noise $`\mathcal{N}(0, 0.006)`$ to xy.
  3. Rejection-sample until no axis-aligned overlap remains (`multicube_layout_has_overlap`, cube half 0.02, bin half 0.05).
- `set_goal(color)` updates the one-hot.
- `get_cube_state()` returns the **goal** cube, so `check_success` works unchanged.

**`use_mocap=False`.** The code chooses it automatically when the action keys contain `action_joints`.
It disables every weld (`eq_active0[i]=0`).
The position actuators then drive the arm directly.

### 2.2 Teleoperation and raw storage

**Source.** `scripts/record_teleop_demos.py`, `hw3/teleop_utils.py`

> **Plain words.** A person drives the arm with the keyboard. The program saves the state every 0.1 s into a zarr file.

**`BaseCv2TeleopRecorder.run()`.** Each iteration runs these steps:

1. `cv2.waitKeyEx(1)`.
2. `_handle_key`.
3. Sleep, to pace the loop at `dt_ctrl = 0.1 s`.
4. If recording, `_record_step()` logs the state **before** the physics step.
5. 50 x `mj_step`.
6. Render 3 cameras (`left_wrist`, `angle`, `top`).

`main()` instantiates both recorders with `control_hz=10.0`.

**`handle_teleop_key(action_name, data, model, mocap_id, jaw_act_idx)`.**

| Key action | Effect |
|---|---|
| `move_*` | Adds $`\pm 0.01`$ m to `data.mocap_pos[mocap_id, axis]` |
| `rot_*` | Right-multiplies the mocap quaternion by a 10 deg axis rotation |
| `gripper_open/close` | Adds $`\pm 0.10`$ to `data.ctrl[jaw]`, then clips all ctrl to `actuator_ctrlrange` |

All modifications are **in place on MuJoCo arrays** (`data.mocap_pos[...] += ...`, `data.ctrl[:] = np.clip(...)`).

**`ZarrEpisodeWriter`.** The signature is `ZarrEpisodeWriter(path, joint_dim=6, ee_dim=7, cube_dim=7, gripper_dim=1, obstacle_dim=3, flush_every=12)`.
It writes a zarr v3 group with these arrays:

| Array | Shape | Type |
|---|---|---|
| `data/state_joints` | $`(N, 6)`$ | `f4` |
| `data/state_ee` | $`(N, 7)`$ | |
| `data/state_cube` | $`(N, 7)`$ | |
| `data/state_gripper` | $`(N, 1)`$ | |
| `data/action_gripper` | $`(N, 1)`$ | |
| `data/state_obstacle` | $`(N, 3)`$ | |
| `meta/episode_ends` | $`(M,)`$ | `i8` |

- The chunks are `(12, dim)`.
- The compression is Blosc zstd, level 3, shuffle 2.

| Method | Action |
|---|---|
| `append(...)` | Buffers the step |
| `flush()` | Resizes and writes |
| `end_episode()` | Appends the cumulative length |
| `discard_episode()` | Truncates all arrays to the last boundary |

**Single-cube recorder.** `_record_step()` logs these fields:

| Field | Source |
|---|---|
| `joints` | `qpos[6]` |
| `ee` | `(site_xpos, mju_mat2Quat(site_xmat))` |
| `cube` | `qpos[free joint]` |
| `obstacle` | `data.xpos[obstacle body]` |
| `state_gripper` | `qpos[Jaw]` |
| `action_gripper` | `data.ctrl[Jaw]` |

**Limit.** The reset randomization has a small train/eval discrepancy:

- It uses the global `np.random` (unseeded).
- It shifts **only the lower wall**.
- The eval env shifts both walls together.
- At 1 cm std this is immaterial, but it is a small train/eval discrepancy worth knowing.

**Multicube recorder.** `MulticubeZarrWriter` adds these arrays:

- `state_goal` $`(N, 3)`$.
- `goal_pos` $`(N, 3)`$.
- `pos_cube_red/green/blue` $`(N, 7)`$.

It passes `cube_dim=0`, so there is no `state_cube` array.
The `goal_cube_*` keys choose the goal **before** recording.

**Output paths.**

| Data | Path |
|---|---|
| Single-cube teleop | `datasets/raw/single_cube/teleop/<timestamp>/so100_transfer_cube_teleop.zarr` |
| Multicube teleop | `datasets/raw/multi_cube/teleop/<ts>/so100_multicube_teleop.zarr` |
| Single-cube DAgger | `datasets/raw/single_cube/dagger/<ts>/so100_transfer_cube_teleop.zarr` |

### 2.3 Action computation

**Source.** `scripts/compute_actions.py`

> **Plain words.** The script turns recorded states into actions. An action is the change from one achieved state to the next.

**`load_and_merge_zarrs(zarr_paths) -> dict`.**

- It concatenates every `data/*` array over all stores found by `sorted(datasets_dir.rglob("*.zarr"))`.
- So it merges teleop **and** dagger stores automatically.
- It shifts `episode_ends`.
- It counts the stores whose path contains `"dagger"`.

**`select_action_space(action_space, merged) -> (raw_states, action_label, state_label, sa_suffix)`.**

| Action space | Raw states |
|---|---|
| `ee` | `state_ee[:, :3]` |
| `ee_full` | `state_ee` (7) |
| `joints` | `state_joints[:, :5]` (Jaw excluded) |

**`compute_actions_for_episodes(states, episode_ranges, action_fn=None) -> (states, actions, episode_ends, keep_idx)`.**

- For each episode of length $`L`$, it keeps $`L-1`$ transitions.
- The default action is $`a_t = s_{t+1} - s_t`$.
- The alternative `_ee_full_delta` uses the three formulas below the list.

```math
\begin{aligned}
\mathrm{dpos} &= p_{t+1} - p_t
\\ q_{\mathrm{rel}} &= q_{t+1} \otimes \operatorname{conj}(q_t)
\\ \mathrm{deuler} &= \operatorname{quat\_to\_euler}(q_{\mathrm{rel}})
\end{aligned}
```

- The function skips episodes with $`L \lt 2`$.
- `keep_idx` aligns all auxiliary arrays.

**Output.** The path is `datasets/processed/{single_cube|multi_cube}/processed_{ee_xyz|ee_full|joints}.zarr`.
It holds:

- `data/state_<suffix>`.
- `data/action_<suffix>`.
- `data/action_gripper`, which is the recorded jaw ctrl at $`t`$, trimmed.
- Every other raw array, trimmed by `keep_idx`. The script renames `state_ee` to `state_ee_full`. It renames `pos_cube_*` to `original_pos_cube_*`.
- The attrs `action_space`, `action_dim`, `state_key`, `action_key`, `num_episodes`, `num_dagger_episodes`, `num_transitions`, `source_zarrs`.

**Limit.** A consequence of the naming:

- `state_ee_xyz` exists **only** for `--action-space ee`.
- With `joints`, the processed store contains a 5-dim `state_joints`. The script skips the raw 6-dim one as "already written".
- With `ee`, the processed store contains the raw **6-dim** `state_joints`. But `obs_to_state` feeds 5 dims at eval.
- So use `"state_joints[:5]"`.

### 2.4 Dataset

**Source.** `hw3/dataset.py`

> **Plain words.** The dataset cuts each episode into samples. Each sample pairs one normalized state with the next chunk of normalized actions.

```python
@dataclass(frozen=True)
class Normalizer:                       # mean/std per feature, std floored at 1e-6
    state_mean, state_std, action_mean, action_std: np.ndarray
    @classmethod
    def from_data(cls, states, actions) -> "Normalizer"
    def normalize_state(self, state), normalize_action(self, action), denormalize_action(self, action)

def _parse_key_spec(spec: str) -> tuple[str, slice]          # "state_cube[:3]" -> ("state_cube", slice(None,3))
def load_zarr(zarr_path, state_keys=None, action_keys=None) -> (states (N,S) f32, actions (N,A) f32, episode_ends (M,) i64)
def load_and_merge_zarrs(zarr_paths, state_keys=None, action_keys=None) -> same, episode_ends shifted
def build_valid_indices(episode_ends, chunk_size) -> np.ndarray   # for [start,end): start ... end-H inclusive
class SO100ChunkDataset(Dataset):       # __getitem__ -> (state (S,) f32 normalized, action_chunk (H,A) f32 normalized)
```

**Example.** `build_valid_indices([5, 8, 30], H=4)` returns `[0, 1, 8, ..., 26]` (measured).

- The code drops the 3-step middle episode entirely.
- Each episode contributes $`L - H + 1`$ samples.
- Every array is a NumPy array in RAM.
- Normalization happens per sample in `__getitem__` (cheap: a few floats).

### 2.5 Models

**Source.** `hw3/model.py`

> **Plain words.** The policy is a small neural network. It reads the state and writes a chunk of actions. The student writes the missing parts.

```python
class BasePolicy(nn.Module, abc):  __init__(state_dim, action_dim, chunk_size)
    compute_loss(state (B,S), action_chunk (B,H,A)) -> scalar
    sample_actions(state (B,S)) -> (B,H,A)
class ObstaclePolicy(BasePolicy)   # TODO: MLP -> flat H*A -> view(B,H,A), MSE
class MultiTaskPolicy(BasePolicy)  # TODO: goal-conditioned variant
def build_policy(policy_type, *, state_dim, action_dim, chunk_size, d_model, depth) -> BasePolicy
```

- `eval_utils.load_checkpoint` calls `build_policy(policy_type, state_dim=..., action_dim=..., chunk_size=..., d_model=ckpt.get("d_model", 128), depth=ckpt.get("depth", 2))`.
- So `build_policy` **must accept `chunk_size`, `d_model`, `depth`**.
- Unless `train.py` writes `d_model` and `depth` into the checkpoint, the architecture must match those defaults.
- The README additionally requires that the class **default constructor arguments** equal the trained configuration.
- The reason: the compiled autograder harness may construct the class directly.

### 2.6 Training

**Source.** `scripts/train.py`

> **Plain words.** The script trains the policy on the processed data. It keeps the checkpoint with the best validation loss.

**Harness.**

- argparse: `--zarr`, `--policy {obstacle,multitask}`, `--chunk-size 16`, `--state-keys`, `--action-keys`, `--seed 42`.
- `Normalizer.from_data` runs over **all** transitions.
- `SO100ChunkDataset`.
- `random_split` makes a 90/10 split with a seeded generator.
- `DataLoader(num_workers=0)`.
- The checkpoint dict holds `model_state_dict`, `normalizer`, `chunk_size`, `policy_type`, `state_keys`, `action_keys`, `state_dim`, `action_dim`, `val_loss`.
- The script saves the checkpoint on every new best val loss. The path is `checkpoints/{single_cube|multi_cube}/best_model_<space>_<policy>[_dagger<N>ep].pt`.

**Student TODOs.**

- Hyperparameters.
- `train_one_epoch`.
- `evaluate`.
- Optimizer and scheduler.
- `build_policy` kwargs.

**Limit.** A harness bug to know about:

- `main()` reads `args.extra_zarr`, but the parser never defines `--extra-zarr`.
- Running the file unmodified raises `AttributeError`.
- The reference solution adds the flag.

### 2.7 Evaluation

**Source.** `hw3/eval_utils.py`, `scripts/eval.py`, `student_eval/run_eval.py`

> **Plain words.** The evaluation runs the policy in the simulator, one chunk of actions at a time. An episode succeeds when the cube rests in the bin.

**Observations to state.**

- `ZARR_KEY_TO_OBS` maps every state key to an extractor over the obs dict. Example: `original_pos_cube_green -> obs["cubes"][7:14]`.
- `obs_to_state(obs, state_keys)` applies the same `[a:b]` slices as training. It trims `state_joints` to 5.

**`infer_action_chunk(model, normalizer, obs, state_keys, device)`.** The steps:

1. Normalize the state.
2. Run `torch.no_grad(): model.sample_actions(state[None])`.
3. De-normalize row by row.
4. Return an $`(H, A)`$ NumPy array.

**`apply_action(env, action, action_keys)`.**
It walks the action vector in key order and re-expands sliced keys with zeros.
It applies **deltas to the command, not to the state**:

| Action key | Effect |
|---|---|
| `action_ee_xyz` | `mocap_pos += d` |
| `action_ee_full` | `mocap_pos += d[:3]`; `mocap_quat = euler_to_quat(d[3:6]) (x) mocap_quat` |
| `action_joints` | `ctrl[:5] += d` |
| `action_gripper` | `set_gripper(a)` as an **absolute** jaw target |

The `action_ee_full` rule is consistent with the left-multiplied relative rotation used offline.

**`run_episode`.** The steps:

1. `reset`.
2. Loop while `step < max_steps` (800):
   - If the queue is empty, infer a chunk and push all $`H`$ actions.
   - Pop one action.
   - Run `apply_action`.
   - Run `env.step()`.
   - Run `check_success`. A success returns at once.
   - Run the out-of-bounds check. The episode fails if $`z \lt -0.01`$, or $`x`$ is outside $`[-0.6, 0.6]`$, or $`y`$ is outside $`[0.1, 1.1]`$.

There is **no temporal ensembling and no early re-planning**.
Each chunk runs open-loop for $`H`$ control steps (1.6 s at $`H = 16`$).

**`check_success(env, xy_thresh=0.05, z_thresh=0.04)`.** The goal cube must meet two conditions:

- It lies within `xy_thresh` of the `bin_center` site in both axes (0.04 in multicube).
- **And** $`0 \lt z \lt 0.04`$.

The cube centre rests at $`z \approx 0.02`$ on the bin floor.
A cube held in the open air is higher.
So "held above the bin" never counts.

`eval.py` reports `check_wrong_cube_in_bin` as a warning.
How the compiled harness scores it is not visible (unverified).

**CLI of `scripts/eval.py`.**

```text
scripts/eval.py --checkpoint ... [--headless] [--num-episodes N] [--max-steps 800] [--seed S]
[--adversarial-obstacle] [--multicube --goal-cube {red,green,blue,all} --no-shuffle]
```

- The README says `--adversarial`. The actual flag is `--adversarial-obstacle`.
- `--goal-cube all` cycles colours in order.

**`student_eval/run_eval.py`.** The call is `student_eval/run_eval.py --exercise {1,2,3} --checkpoint ex{N}.pt`.

- It imports the compiled `eval_harness` (`.so`). Builds for x86_64 Linux and arm64 macOS ship.
- It runs 100 headless episodes with seed 42.
- It writes a signed `ex{N}_result.hwresult`.

| Exercise | Meaning |
|---|---|
| 2 | "Single-Cube Obstacle (adversarial)" |
| 3 | Multicube |

### 2.8 DAgger loop

**Source.** `scripts/dagger_eval.py`

> **Plain words.** The policy drives the robot in hard scenes. A person takes over when the policy fails. The program saves only the takeover data, for retraining.

**Signature.**

```python
run_dagger_episode(env, model, normalizer, state_keys, action_keys, device, writer, key_to_action, *,
                   max_steps=500, ...) -> (success, n_takeover_steps, aborted, replay)
```

The code always constructs the env with `obstacle_mode="adversarial"`.

**Steps.** Each step does this:

1. Read the key.
2. The `record` key toggles `human_control`. It clears the queued policy actions and marks the episode as recorded.
3. Then one of two branches runs:
   - Human control: log `(joints, ee, cube, gripper, jaw ctrl, obstacle)` **before** the step (identical schema to teleop). Then apply the pressed movement key.
   - Policy control: pop and apply a policy action.
4. Run `env.step()`.
5. Run the success check.

**Rules.**

- Under human control, success starts a 1.7 s (17-step) grace period. The purpose: the grace period keeps the last chunk whole.
- Under policy control, success terminates immediately.
- The code calls `writer.end_episode()` only for episodes that contain takeover data.

| Key | Effect |
|---|---|
| `reset` | Discards the takeover data and **replays the same scenario** by restoring `env.rng.bit_generator.state` |
| Enter | Skips |
| Escape | Discards and quits |

The next `compute_actions.py` run merges the `teleop/` and `dagger/` stores.
It records `num_dagger_episodes`.
`train.py` puts this number in the checkpoint name.

**Method.** This is **human-gated DAgger (HG-DAgger, Kelly et al. 2019)**. It is not Ross et al.'s beta-mixture.

- The learner drives.
- The expert intervenes when it judges the state unsafe/off-distribution.
- HG-DAgger aggregates only the intervention segments.

**Why it matters.** Compared with vanilla DAgger, HG-DAgger needs no expert labels on every visited state.

**Limit.** The aggregated data has a bias toward recovery behaviour from wherever the human happened to intervene.
