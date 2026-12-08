# Lesson 13: two datasets train one policy only when their contract agrees

## Overview

The Sim-to-Real SO-101 path merges simulated and real demonstrations into one training set.
A merge works only when both datasets agree on joint names, units, camera keys, task words, frame rate and index.
A mismatch raises no error: the training runs, and the policy learns from the wrong signal.
This lesson reads the LeRobot v3.0 layout, writes a contract, and checks the course datasets against it.

| Item | Value |
|---|---|
| Sources | Sim-to-Real SO-101, [LeRobot: Background and Community](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/04-lerobot.html): section "How We Used Hugging Face in This Course" |
| | Sim-to-Real SO-101, [Datasets and Models](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/datasets-and-models.html): sections "Datasets" and "Models" |
| | Sim-to-Real SO-101, [Isaac GR00T](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/10-groot.html): section "Hands-On: Run GR00T Post-Training Yourself" |
| | Sim-to-Real SO-101, [Sim Evaluation](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/11-sim-evaluation.html): section "Terminal 2 (`teleop-docker` container) — Evaluation rollout" |
| | Sim-to-Real SO-101, [Operating the SO-101](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/08-operating-so101.html): section "Camera Setup" |
| | Sim-to-Real SO-101, [Strategy 2: Co-Training](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/13-strategy2-cotraining.html): section "What Is Co-Training?" |
| | Sim-to-Real SO-101, [Strategy 3: Cosmos](https://docs.nvidia.com/learning/physical-ai/sim-to-real-so-101/latest/14-strategy3-cosmos.html): section "What Policy Are We Running?" |
| | Isaac for Healthcare, [Data Preparation](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/agentic-workflows/04-data-preparation.html): section "What Happens Under the Hood?" |
| | Isaac for Healthcare, [Build Your Own Workflow](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/agentic-workflows/07-build-your-own-workflow.html): section "Choose Components" |
| | Isaac for Healthcare, [State Machines](https://docs.nvidia.com/learning/physical-ai/getting-started-with-isaac-for-healthcare/latest/training-healthcare-robots-from-scratch/03-data-collection/02-state-machine.html): section "Prepare the Collected Dataset" |
| Data | The tables (no videos) of seven datasets, each pinned to one commit: `check.py fetch --lesson 13`, 11.65 MB (key `download_megabytes`) |
| Your file | [`exercise.py`](exercise.py): 11 functions in 3 tasks and 1 extension |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): a synthetic SO-101 dataset, the contract, the mutations, the dataset folders, the figures |
| Download | [`fetch.py`](fetch.py): standard library only; it checks each file hash and the hash of each folder |
| Time | About 2 hours |
| After this lesson | You can read a v3.0 dataset with pyarrow alone. You can state a data contract and test it. You can find the mismatches between a simulated and a real dataset. |

The NVIDIA pages have no open license. This lesson states their ideas in its own words and cites each page by its URL and section.

```mermaid
flowchart LR
    G[scripted SO-101 demo] --> V3[v3.0 layout: data files and episode index]
    D[course datasets on Hugging Face] --> V3
    V3 -->|Ex 1| E[one table per episode, v2.1]
    V3 -->|Ex 2| C{contract}
    C -->|keeps| M[merge and train]
    C -->|breaks| X[fix first: rename, retag, rebuild the index]
    V3 -->|Ex 3| F[schema diff and camera routes]
```

| Term | Meaning in this lesson |
|---|---|
| episode | One demonstration: the rows from its start to its end |
| v3.0 layout | Many episodes in one data file, plus a table of episodes with the global row index of each one |
| v2.1 layout | One data file for each episode. The GR00T conversion of the course asks for it. |
| index range | `dataset_from_index` to `dataset_to_index`: the global rows of one episode |
| contract | The written rules that every dataset of one training must keep |
| schema diff | The fields where two datasets differ |
| camera key | The name of a camera column, for example `observation.images.ego` |
| task string | The language instruction that each episode carries |

## Prerequisites

| Item | Value |
|---|---|
| Environment | `pai` (pyarrow, NumPy). `check.py` starts it with `pixi run`. |
| Data | `pixi run --frozen -e pora python physical_ai/check.py fetch --lesson 13` on a machine with internet |
| Open datasets | `lerobot/pusht` (MIT) and four `sreetz-nv` datasets with Apache-2.0: in `$IMV_DATA/physical_ai/lesson13/` |
| Datasets without a license tag | `so101_teleop_vials_rack_left` and `..._sim_and_real`: in the private copy `third_party/_web/physical_ai_data/lesson13/` (tests marked `private`) |
| Private copy of the NVIDIA pages | The marker `private` needs it, so the 4 tests of the two datasets above need it too. `check.py cite` and `check.py copycheck` read it. |
| Background | Lesson 12 (a recording repeats a run), [`vla/tutorials/04_groot_dataset_and_tail_padding.py`](../../vla/tutorials/04_groot_dataset_and_tail_padding.py) (the action encodings of GR00T) |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py run --lesson 13
pixi run --frozen -e pai python physical_ai/lesson13_lerobot_data/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 24 open tests.
A task ends when that command reports `DONE`. The second command writes your figures to `figures/quick/exercise/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26043075, 2026-11-30) or from the test that the text names.
The short names stand for the datasets `sreetz-nv/so101_teleop_vials_rack_left` and its variants `_sim_and_real`, `_real_2`, `_real_50`, `_augment_02` and `_cosmos_70`.

### Ex 1: the v3.0 layout

A v3.0 dataset keeps many episodes in one data file. A table of episodes holds the global row range of each one.
So a reader finds an episode by its index range, not by a file name.
The GR00T conversion of the course turns the dataset into the older v2.1 layout: one file for each episode.

**Analogy.** A ship's hold with many crates and one cargo manifest. The manifest says where each crate starts and ends.

**Do.** Fill in `read_v3`, `episode_table` and `split_v21`. Use pyarrow only; the tests read the files a second time with `pyarrow.dataset`.

**Observe.** The synthetic dataset keeps 6 episodes and 1285 rows in 2 data files (key `synthetic`).
Its 6 episode files of the v2.1 layout concatenate to the v3.0 table, bit for bit (key `synthetic.v21_concat_equals_v3`).
`lerobot/pusht` holds 206 episodes and 25,650 rows in one data file (key `datasets.pusht`).
`rack_left` keeps each of its 75 episodes in a file of its own (key `datasets.rack_left`). Both layouts are v3.0.

![Episode lengths of the course datasets](figures/lesson13_lengths.png)

The real demonstrations last longer: 10.56 s on average for `real_50`, against 8.11 s for `rack_left` (keys `datasets.real_50` and `datasets.rack_left`).

**Teach back.** Why does a reader of v3.0 find an episode by its index range and not by its data file?

<details>
<summary>Model answer</summary>

One data file holds many episodes, and one episode can start in the middle of a file.
The index range names the global rows of the episode, whatever file holds them.

</details>

**Gap check.** `pusht` keeps 25,650 rows of 206 episodes at 10 fps. Compute the mean episode length: about 12.45 s (key `datasets.pusht.length_mean_s`).
Then reread "Hands-On: Run GR00T Post-Training Yourself" of the GR00T page: its step 3 converts v3 to v2 with `convert_v3_to_v2.py`.

### Ex 2: the contract

A contract writes down the rules of one training set. They cover frame rate, robot type, cameras, joints, data type, timestamps, index and task words.
The Build Your Own Workflow page calls its environment file "the source of truth". A data contract has the same role.
A test of the contract turns a silent mismatch into a message.

**Analogy.** A customs officer checks each crate against the shipping manifest before the crate goes on the ship.

**Do.** Fill in `recompute_stats` and `validate`. The contract of the simulated vial task is `helpers.SO101_CONTRACT`.
`helpers.mutate` breaks one rule at a time: camera, joint, fps, timestamp, dtype or task.

**Observe.** The synthetic dataset keeps the contract, and each mutation breaks only its own rule (key `synthetic.mutations`).
Your statistics agree with the files `meta/stats.json` that LeRobot wrote (key `stats_max_rel_error`).
The largest relative difference is 3e-05 or less, except `real_2` with 1.56e-04.
The six course datasets against the contract of the simulated task (key `contract`):

![Each dataset against the contract](figures/lesson13_contract.png)

| Dataset | Broken rules | Cause |
|---|---|---|
| `rack_left` | none | The contract comes from this dataset |
| `sim_and_real` | episodes, task | The index names 74 data files that do not exist; the real episodes say "yellow rack" |
| `real_2` | robot type, task | `so_follower` instead of `so101_follower`; "yellow rack" |
| `real_50` | camera, task | Cameras `front` and `wrist`; "yellow rack" |
| `augment_02` | episodes | The index names 74 data files that do not exist |
| `cosmos_70` | episodes | 60 index ranges do not hold the rows of their episode |

Two merged datasets kept the file numbers of `rack_left`, which stores one episode in each file. Their data sits in one file.
In `cosmos_70`, 60 index ranges miss their rows, from episode 85 on (key `index_ranges_cosmos_70`).
Some end up to 16 rows early. Others run up to 53 rows into the next episode.
A reader that trusts these ranges cuts episodes or mixes two of them.

**Teach back.** A merged dataset trains without an error. Name three mismatches that the training never reports.

<details>
<summary>Model answer</summary>

Swapped or renamed cameras, other task words, and stale index ranges.
Each one gives the policy the wrong image, the wrong instruction or a cut episode, and the loss still falls.

</details>

**Gap check.** `sim_and_real` holds 19,603 rows: 18,250 of `rack_left` plus 1,353 of `real_2` (keys `datasets.sim_and_real`, `datasets.rack_left` and `datasets.real_2`).
Check the sum. Then reread "What Happens Under the Hood?" of the Data Preparation page: its converter "detects dimensions and camera keys".

### Ex 3: the schema diff and the route of each camera

A schema diff lists the fields where two datasets differ. A rename map fixes camera keys.
The diff then shows what a rename cannot fix, for example the task words.
A camera map must also agree between training and evaluation. Otherwise each policy input sees the other camera.

**Analogy.** Two maps of one city with different street names. You must translate the names before you plan a route.

**Do.** Fill in `summary`, `schema_diff`, `rename_cameras` and `camera_feeds`.

**Observe.** The diffs against `rack_left` (key `diff_to_rack_left`):

| Dataset | Fields that differ |
|---|---|
| `sim_and_real` | tasks: 1 task string against 2 |
| `real_2` | robot type, tasks |
| `real_50` | cameras, tasks |
| `augment_02`, `cosmos_70` | none |

After the rename `wrist` to `ego` and `front` to `external_D455`, `real_50` differs only in its task words (key `diff_real_50_after_rename`).
The rename follows the camera roles of the Operating page: `wrist` is the gripper camera, `front` the external one.

![The camera behind each policy input](figures/lesson13_cameras.png)

**Source pitfall.** The GR00T page trains with the modality map `front` to `ego` and `wrist` to `external_D455`.
The Sim Evaluation page evaluates with the rename map `external_D455` to `front` and `ego` to `wrist`.
A policy trained as the GR00T page shows then sees the other camera at each input (key `camera_feeds`).
`test_ex3_the_course_camera_maps_swap_the_inputs` shows it. The Sim Evaluation page loads a finished checkpoint and does not show its map.
The Operating page warns that swapped cameras make the policy fail.

**Source pitfall.** The Models table names the co-trained policy "75 sim + 50 real".
The dataset `sim_and_real` holds 80 episodes: 75 simulated and 5 real (`test_ex3_the_five_course_datasets`).
The Co-Training page also speaks of 5 real episodes. And `real_50` holds 49 episodes, not 50 (key `datasets.real_50`).

**Teach back.** Your policy works in simulation and fails on the real arm. Which two fields of the schema diff do you check first?

<details>
<summary>Model answer</summary>

The camera keys with their roles, and the task string.
A policy trained on "place it in the rack" never saw the instruction "place it in the yellow rack".

</details>

**Gap check.** Count the task strings of `sim_and_real` and of `rack_left`: 2 and 1 (key `datasets.sim_and_real.tasks`).
Then reread "Terminal 2 (`teleop-docker` container) — Evaluation rollout" of the Sim Evaluation page and find the instruction of its command.

### Extension: trajectory hashes

The Data Preparation page says that Cosmos re-renders camera streams "while preserving trajectories".
A hash of the action array of each episode shows how many trajectories a dataset holds.

**Do.** Fill in `trajectory_hash` and `distinct_trajectories`. Take the rows of an episode from the column `episode_index`, not from the index range.

**Observe.** `cosmos_70` holds 145 episodes but only 82 distinct action trajectories (key `trajectories.cosmos_70`).
Its 70 Cosmos episodes are 7 trajectories, each 10 times (key `cosmos_extra`): the 7 new trajectories of `augment_02`.
The frames agree: 2,074 extra rows in `augment_02` and 20,740 = 10 x 2,074 in `cosmos_70` (keys `cosmos_extra.frames_augment_02` and `cosmos_extra.frames_cosmos_70`).

![The 70 Cosmos episodes hold 7 trajectories](figures/lesson13_trajectories.png)

So "75 sim + 70 Cosmos-augmented episodes" adds pictures, not motions. A policy sees 7 new motions in 10 lighting conditions.

### Recall questions

Later lessons ask these questions again.

| Question | Lesson that asks again |
|---|---|
| How does a v3.0 reader find the rows of one episode? | Any lesson that trains on LeRobot data |
| Which five fields must two datasets share before a merge? | Lesson 14: real and simulated logs of one arm |
| What does Cosmos change in an episode, and what does it keep? | Lesson 14: the closing table of strategies and gaps |

## Not run here

| NVIDIA page | Step | Why this lesson does not run it |
|---|---|---|
| Sim-to-Real SO-101, LeRobot | Recording on the real arm and uploads to the Hub | No SO-101 and no Hub account on the cluster |
| Sim-to-Real SO-101, Isaac GR00T | `convert_v3_to_v2.py` and GR00T fine-tuning | Our `split_v21` writes the layout; GR00T training needs a GPU of 24 GB or more and a container |
| Sim-to-Real SO-101, Datasets and Models | The videos of the datasets | The contract reads `meta/info.json`; the tables need no video |
| Isaac for Healthcare, State Machines | `convert_hdf5_to_lerobot.py` on recorded HDF5 files | No Isaac Sim recordings here |
| Isaac for Healthcare, Data Preparation | Mimic, the VLM annotator and Cosmos Transfer | Isaac Sim and a GPU model server |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `read_v3(root)` | Ex 1 | `{"info", "tasks", "episodes", "data"}` |
| `episode_table(dataset, episode_index)` | Ex 1 | The pyarrow rows of one episode |
| `split_v21(root, out)` | Ex 1 | The episode files of the v2.1 layout |
| `recompute_stats(table, keys)` | Ex 2 | `{key: {"min", "max", "mean", "std", "count"}}` |
| `validate(root, contract)` | Ex 2 | The broken rules as messages; `[]` if none |
| `summary(dataset)` | Ex 3 | Robot type, fps, cameras, joints, dtype, tasks, counts |
| `schema_diff(a, b)` | Ex 3 | `{field: (value in a, value in b)}` |
| `rename_cameras(info, mapping)` | Ex 3 | A copy of `info.json` with renamed cameras |
| `camera_feeds(modality, rename)` | Ex 3 | `{policy input: (camera in training, camera in evaluation)}` |
| `trajectory_hash(actions)` | Extension | A SHA-256 hex digest |
| `distinct_trajectories(dataset)` | Extension | `{hash: [episode indices]}` |

Public helpers for later lessons. Load them with `course.sibling("13", "helpers")`.

| Name | Contract |
|---|---|
| `make_dataset(root, episodes=6, per_file=4, fps=30, seed=0)` | A synthetic SO-101 dataset in the v3.0 layout |
| `SO101_CONTRACT` | The contract of the simulated vial task |
| `dataset_dir(name)` | The folder of a downloaded dataset |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python physical_ai/check.py run --lesson 13` | Tests `exercise.py` |
| `pixi run --frozen -e pora python physical_ai/check.py show 13 validate` | Prints our solution of one function |
| `pixi run --frozen -e pai python physical_ai/lesson13_lerobot_data/run.py` | Writes the figures and `results.json` of our solution |

## Verification

| Check | Command | Result on 2026-11-30 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 13` | `DONE`: 24 passed in 4.3 s (job 26043075) |
| The scaffold | `pixi run --frozen -e pora python physical_ai/check.py run --lesson 13` | `OPEN`: 24 open, 0 passed, 0 failed (job 26043075) |
| Figures | `pixi run --frozen -e pora python physical_ai/check.py figures --lesson 13` | 4 PNG files and `results.json` (job 26043075) |
| Citations | `pixi run --frozen -e pora python physical_ai/check.py cite --lesson 13` | 11 references, every fact on its page |
| Copy check | `pixi run --frozen -e pora python physical_ai/check.py copycheck --lesson 13` | 0 findings |
| Audit | `pixi run --frozen -e pora python physical_ai/check.py audit --lesson 13` | 0 errors |
| Slurm, CPU | `tools/submit.sh --export=ALL,LESSONS="12 13 14" slurms/physical_ai.sh` | Job 26043075: status 0 |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py physical_ai/lesson13_lerobot_data/README.md` | 0 `long` findings |

| Not tested | Reason |
|---|---|
| The videos and their codecs | The tables are enough for every rule of the contract except image size |
| LeRobot itself | Not in the environment. The tests compare with the statistics files that LeRobot wrote. |
| `real_2` statistics against LeRobot | Its largest relative difference, 1.56e-04, lies above the test bound of 1e-04 |
