# Kaggle notebooks of `physical_ai/`

## Overview

Five notebooks run 14 of the 16 numbered lessons of `physical_ai/` on a Kaggle CPU machine.
Each notebook carries its lesson files, so it needs no clone of a repository.
It runs `run.py` and the tests of each lesson with pinned package versions.
Then it compares each number with the committed `results.json` of the lesson.
Each notebook is ready for a public Kaggle page. The license of the code is Apache-2.0.

```mermaid
flowchart LR
    B[build_notebooks.py] --> N[Notebook: lesson files in writefile cells]
    N --> E[uv environment with pinned versions]
    N --> A[Asset files at pinned commits]
    E --> R[run.py and the tests of each lesson]
    A --> R
    R --> C[harness.compare against the committed results.json]
    C --> J[physical_ai_out/comparison.json]
```

<!-- overview tables of proof.json: start -->
| # | Lesson | Notebook | Kaggle slug | Accelerator | Default run time of the notebook | Proof: values of `results.json` in the full mode |
|---|---|---|---|---|---|---|
| 00 | `lesson00_setup` | none | none | none | none | See "Not on Kaggle". |
| 01 | `lesson01_usd_stage` | `physical_ai_p1_openusd.ipynb` | `physical-ai-openusd-stages-frames` | none | 94 s | 416 values: 416 exact |
| 02 | `lesson02_usd_assets` | `physical_ai_p1_openusd.ipynb` | `physical-ai-openusd-stages-frames` | none | 94 s | 132 values: 132 exact |
| 03 | `lesson03_frames` | `physical_ai_p1_openusd.ipynb` | `physical-ai-openusd-stages-frames` | none | 94 s | 147 values: 141 exact, 6 missing |
| 04 | `lesson04_drop_test` | `physical_ai_p2_newton.ipynb` | `physical-ai-newton-drop-urdf-drives` | none | 277 s to 314 s | 132 values: 131 exact, 1 machine |
| 05 | `lesson05_urdf_to_usd` | `physical_ai_p2_newton.ipynb` | `physical-ai-newton-drop-urdf-drives` | none | 277 s to 314 s | 308 values: 296 to 299 exact, 9 to 12 machine |
| 06 | `lesson06_joint_drives` | `physical_ai_p2_newton.ipynb` | `physical-ai-newton-drop-urdf-drives` | none | 277 s to 314 s | 142 values: 141 exact, 1 machine |
| 07 | `lesson07_sensors` | `physical_ai_p3_sensors.ipynb` | `physical-ai-sensors-synthetic-data-twin` | none | 196 s to 250 s | 189 values: 187 exact, 2 machine |
| 08 | `lesson08_synthetic_data` | `physical_ai_p3_sensors.ipynb` | `physical-ai-sensors-synthetic-data-twin` | none | 196 s to 250 s | 89 values: 85 to 88 exact, 0 to 3 close, 1 machine |
| 09 | `lesson09_grasps` | `physical_ai_p4_so101.ipynb` | `physical-ai-so101-grasps-rl-task` | none | 408 s to 521 s | 351 values: 341 to 350 exact, 0 to 9 close, 1 missing |
| 10 | `lesson10_rl_environment` | `physical_ai_p4_so101.ipynb` | `physical-ai-so101-grasps-rl-task` | none | 408 s to 521 s | 477 values: 451 to 457 exact, 0 to 6 close, 5 known, 15 missing |
| 11 | `lesson11_so101_task` | `physical_ai_p4_so101.ipynb` | `physical-ai-so101-grasps-rl-task` | none | 408 s to 521 s | 148 values: 148 exact |
| 12 | `lesson12_sim_time_ros2` | none | none | none | none | See "Not on Kaggle". |
| 13 | `lesson13_lerobot_data` | `physical_ai_p5_so101_data.ipynb` | `physical-ai-so101-data-actuation-gap` | none | 165 s to 214 s | 213 values: 138 exact, 1 known, 74 missing |
| 14 | `lesson14_actuation_gap` | `physical_ai_p5_so101_data.ipynb` | `physical-ai-so101-data-actuation-gap` | none | 165 s to 214 s | 228 values: 221 to 227 exact, 0 to 3 close, 1 machine, 0 to 3 known |
| 15 | `lesson15_catheter_twin` | `physical_ai_p3_sensors.ipynb` | `physical-ai-sensors-synthetic-data-twin` | none | 196 s to 250 s | 194 values: 186 exact, 8 machine |
<!-- overview tables of proof.json: end -->

The Kaggle account of the slugs is `aytacozkan`.
The default mode of each notebook is `full`. The run time is the time of the complete notebook on the two proof machines.
The builder writes this table from `proof.json` (`build_notebooks.py --readme`).

## Core Architecture

| File | Content |
|---|---|
| `build_notebooks.py` | The builder. It holds the lesson list, the environments, the asset list and the text cells. |
| `harness.py` | The runner that each notebook carries: environment, asset download, lesson run, comparison, report. Standard library only. |
| `requirements/newton.txt` | 48 pinned packages for Python 3.12: lessons 01 to 07, 13 and 15. |
| `requirements/pora.txt` | 56 pinned packages for Python 3.11: lessons 08 to 11 and 14. PyTorch is the CPU build. |
| `physical_ai_p1_openusd.ipynb` to `physical_ai_p5_so101_data.ipynb` | The five notebooks. They hold no output. |
| `proof.json` | The comparison of each proof run with the committed `results.json` files. |
| `tests/test_kaggle_notebooks.py` | The gates: current build, equal files, license, no leak, public metadata. |
| `../../slurms/kaggle_physical_ai.sh` | The proof run: each notebook headless in an empty folder, on 4 cores. |

| Decision | Reason |
|---|---|
| One notebook for each package set, not one for each lesson | Three lessons share one environment. One environment took 6 s to 58 s in the proof runs (the output of each `run.ipynb`). |
| The lesson code runs in a child process with its own `uv` environment | A number of `results.json` needs the package version that made it. The Kaggle image has other versions. |
| The notebook kernel imports only `harness.py` | The harness needs the standard library only. So the Python version of the kernel does not matter. |
| No accelerator | The CPU parts of the lessons pin the device `cpu`. A GPU changes no number. |
| Asset files come from their own repositories at pinned commits | A notebook holds only our own files. Each download has a hash check. |
| The default mode is `full` | Only the full mode gives the numbers of `results.json`. The quick mode uses smaller runs. |

The comparison puts each committed value into one class.

| Class | Meaning |
|---|---|
| `exact` | The value is equal to the committed value. |
| `close` | A float differs by less than 1e-9 of its size. |
| `machine` | The key holds a wall time or a rate (`harness.MACHINE_KEY`). It depends on the machine. |
| `known` | The value differs, and the lesson text in the notebook names the cause. The builder lists these keys (`LESSONS`, key `known`). |
| `different` | The value differs. |
| `missing` | The run did not produce the key. |

## Prerequisites

| Item | Value |
|---|---|
| Builder and tests | The pixi environment `pora` of the repository |
| Proof run | `uv`, `git` and internet (PyPI, GitHub, Hugging Face). The Slurm script installs `uv` when it is missing. |
| Push to Kaggle | The pixi environment `publish` (Kaggle CLI) and a Kaggle token in the environment |
| Working directory | The repository root |

## Quickstart

```bash
pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks           # write the five notebooks
pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --check   # exit 1: a notebook is old
pixi run --frozen -e pora python -m pytest -q physical_ai/kaggle/tests           # the gates
bash slurms/kaggle_physical_ai.sh                                                # proof run on this machine
```

Stage and push one notebook. A push starts a run on Kaggle.

```bash
STAGE="${IMV_DATA:-$HOME/imv_data}/kaggle_staging"
pixi run --frozen -e pora python -m physical_ai.kaggle.build_notebooks --stage "$STAGE"
pixi run --frozen -e publish kaggle kernels push -p "$STAGE/physical-ai-openusd-stages-frames"
pixi run --frozen -e publish kaggle kernels status aytacozkan/physical-ai-openusd-stages-frames
```

## API/Interface

| Builder option | Effect |
|---|---|
| none | Writes the five notebooks. |
| `--check` | Exit 1 when a notebook differs from a new build. |
| `--stage DIR` | Writes `DIR/SLUG/` with the notebook and `kernel-metadata.json` (public, CPU, internet on). |
| `--files` | Prints each carried file: tracked in git, in the course list of `NOTICE`, and its notebooks. |
| `--collect RUNS` | Reads the proof runs below `RUNS` and writes `proof.json`. |
| `--tables` | Prints the tables of this README that come from `proof.json`. |
| `--readme` | Writes those tables into this README, between their marker comments. |
| `--markdown F.md` | Writes the text cells to one file, for the documentation linter. |

| Switch in the first code cell | Values |
|---|---|
| `MODE` (or the variable `PAI_KAGGLE_MODE`) | `full`: the numbers of `results.json`. `quick`: `run.py --quick`, no slow tests, no large download. |
| `TARGET` | `solution`: our solutions. `exercise`: your own `exercise.py` files in `repo/`. |
| `KEEP_ASSETS` | `True` keeps the downloaded asset files in `repo/third_party/`. |
| `PAI_KAGGLE_HEAVY` (variable) | The folder for the environments and the data. Without it, a notebook on Kaggle tries `/kaggle/tmp/physical_ai`, then `/tmp/physical_ai`, then `pai_heavy`. |
| `PAI_KAGGLE_PYTHON_NEWTON`, `PAI_KAGGLE_PYTHON_PORA` (variables) | An interpreter to use in place of a new `uv` environment. |

| Function of `harness.py` | Purpose |
|---|---|
| `heavy_folder(candidates)` | Returns the first folder that the notebook can write to. |
| `make_env(name, python, requirements, root, index_urls)` | Makes the `uv` environment `root/name` and returns its interpreter. |
| `fetch_asset(spec, repo)` | Gets files of a git repository at a pinned commit. It checks Git LFS files against their SHA-256. |
| `run_lesson(repo, lesson, python, quick, target, data, logs)` | Runs `run.py` and the tests. Returns times, test counts and skip reasons. |
| `compare(reference, new, known)` | Compares two `results.json` files. Returns the count of each class. |
| `report(title, mode, rows, diffs, versions, out, seconds)` | Prints the summary table and writes `comparison.json`. |

A notebook writes three things to `physical_ai_out/`: `comparison.json`, the logs, and the new figures and results of each lesson.

## Verification

### Proof runs

Each run executed one notebook with `jupyter nbconvert --execute` in a new, empty folder.
The script `slurms/kaggle_physical_ai.sh` started each run.
Each notebook started without environments, without data and with an empty Warp kernel cache.

| Machine | What it is | Package cache at the start of a notebook |
|---|---|---|
| `slurm` | Slurm job 26172469. The job gives 4 cores to the lesson code, as a Kaggle CPU machine does. | Empty (`COLD=2`): the times hold each package download. |
| `shared` | A shared node with 4 math threads. The lesson code sees each core of the node. | Warm (`COLD=1`): the times hold no package download. |

Each notebook ran on Kaggle on 2026-12-08 in the default mode `full`, on a CPU machine, as version 2.
Source: `kaggle_runs.json`, which holds the result lines of the Kaggle logs.

| Notebook | Kaggle slug | Time for all cells | Lessons | Tests passed | Tests failed | Values exact | Values in the class `different` |
|---|---|---:|---:|---:|---:|---:|---:|
| P1 | `aytacozkan/physical-ai-openusd-stages-frames` | 125 s | 3 | 57 | 0 | 689 of 695 | 0 |
| P2 | `aytacozkan/physical-ai-newton-drop-urdf-drives` | 366 s | 3 | 61 | 0 | 569 of 582 | 0 |
| P3 | `aytacozkan/physical-ai-sensors-synthetic-data-twin` | 245 s | 3 | 53 | 0 | 458 of 472 | 0 |
| P4 | `aytacozkan/physical-ai-so101-grasps-rl-task` | 460 s | 3 | 51 | 0 | 955 of 976 | 0 |
| P5 | `aytacozkan/physical-ai-so101-data-actuation-gap` | 199 s | 2 | 39 | 0 | 365 of 441 | 0 |

Sum: 14 lessons, 261 tests passed, 0 failed. 3,036 of 3,166 committed values are exact, and 0 are in the class `different`.
The other values are in the classes `close`, `machine`, `known` and `missing`, as in the proof runs.
Each run printed `runs and tests passed: True`.

Version 1 of P2 stopped in lesson 05. The name guard of `course.py` took the account name `root` of Kaggle for a private name.
The guard now skips the names of machine accounts. `physical_ai/tests/test_frame.py` holds the test.

<!-- proof tables of proof.json: start -->
| Notebook | Machine | CPU | Mode | Total time | Runs and tests passed |
|---|---|---|---|---|---|
| `p1_openusd` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 93.9 s | yes |
| `p1_openusd` | slurm | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | full | 94.2 s | yes |
| `p1_openusd` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | quick | 63.3 s | yes |
| `p2_newton` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 314.2 s | yes |
| `p2_newton` | slurm | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | full | 277.0 s | yes |
| `p2_newton` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | quick | 275.8 s | yes |
| `p3_sensors` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 249.9 s | yes |
| `p3_sensors` | slurm | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | full | 196.3 s | yes |
| `p3_sensors` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | quick | 199.2 s | yes |
| `p4_so101` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 521.1 s | yes |
| `p4_so101` | slurm | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | full | 407.7 s | yes |
| `p4_so101` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | quick | 304.6 s | yes |
| `p5_so101_data` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 214.2 s | yes |
| `p5_so101_data` | slurm | Intel(R) Xeon(R) CPU E5-2640 v4 @ 2.40GHz | full | 165.2 s | yes |
| `p5_so101_data` | shared | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | quick | 188.1 s | yes |

| Notebook | Machine | Mode | Lesson | `run.py` | Tests: passed, skipped, failed | Time of the tests | Values | Exact | Close | Machine | Known | Different | Missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p1_openusd` | shared | full | 01 | 25.8 s | 16, 0, 0 | 7.8 s | 416 | 416 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | shared | full | 02 | 13.9 s | 22, 0, 0 | 7.9 s | 132 | 132 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | shared | full | 03 | 17.3 s | 19, 3, 0 | 8.1 s | 147 | 141 | 0 | 0 | 0 | 0 | 6 |
| `p1_openusd` | slurm | full | 01 | 22.0 s | 16, 0, 0 | 6.6 s | 416 | 416 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | slurm | full | 02 | 11.7 s | 22, 0, 0 | 6.9 s | 132 | 132 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | slurm | full | 03 | 15.0 s | 19, 3, 0 | 6.8 s | 147 | 141 | 0 | 0 | 0 | 0 | 6 |
| `p1_openusd` | shared | quick | 01 | 9.1 s | 15, 1, 0 | 7.5 s | 416 | 376 | 0 | 0 | 0 | 0 | 40 |
| `p1_openusd` | shared | quick | 02 | 9.1 s | 22, 0, 0 | 8.2 s | 132 | 90 | 0 | 0 | 0 | 12 | 30 |
| `p1_openusd` | shared | quick | 03 | 13.4 s | 19, 3, 0 | 8.1 s | 147 | 139 | 1 | 0 | 0 | 1 | 6 |
| `p2_newton` | shared | full | 04 | 82.5 s | 23, 0, 0 | 38.0 s | 132 | 131 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | shared | full | 05 | 34.8 s | 18, 0, 0 | 18.3 s | 308 | 296 | 0 | 12 | 0 | 0 | 0 |
| `p2_newton` | shared | full | 06 | 103.1 s | 20, 0, 0 | 27.8 s | 142 | 141 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | slurm | full | 04 | 71.5 s | 23, 0, 0 | 32.5 s | 132 | 131 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | slurm | full | 05 | 28.6 s | 18, 0, 0 | 15.1 s | 308 | 299 | 0 | 9 | 0 | 0 | 0 |
| `p2_newton` | slurm | full | 06 | 86.2 s | 20, 0, 0 | 25.1 s | 142 | 141 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | shared | quick | 04 | 80.0 s | 23, 0, 0 | 38.7 s | 132 | 128 | 1 | 1 | 0 | 2 | 0 |
| `p2_newton` | shared | quick | 05 | 29.1 s | 17, 0, 0 | 11.1 s | 308 | 262 | 0 | 9 | 0 | 12 | 25 |
| `p2_newton` | shared | quick | 06 | 81.6 s | 19, 0, 0 | 24.9 s | 142 | 137 | 0 | 1 | 0 | 0 | 4 |
| `p3_sensors` | shared | full | 07 | 22.1 s | 17, 0, 0 | 8.0 s | 189 | 187 | 0 | 2 | 0 | 0 | 0 |
| `p3_sensors` | shared | full | 08 | 30.1 s | 18, 0, 0 | 9.6 s | 89 | 88 | 0 | 1 | 0 | 0 | 0 |
| `p3_sensors` | shared | full | 15 | 86.4 s | 18, 0, 0 | 28.0 s | 194 | 186 | 0 | 8 | 0 | 0 | 0 |
| `p3_sensors` | slurm | full | 07 | 18.7 s | 17, 0, 0 | 6.6 s | 189 | 187 | 0 | 2 | 0 | 0 | 0 |
| `p3_sensors` | slurm | full | 08 | 24.3 s | 18, 0, 0 | 7.8 s | 89 | 85 | 3 | 1 | 0 | 0 | 0 |
| `p3_sensors` | slurm | full | 15 | 70.8 s | 18, 0, 0 | 14.3 s | 194 | 186 | 0 | 8 | 0 | 0 | 0 |
| `p3_sensors` | shared | quick | 07 | 21.9 s | 17, 0, 0 | 8.4 s | 189 | 173 | 0 | 2 | 0 | 14 | 0 |
| `p3_sensors` | shared | quick | 08 | 15.5 s | 18, 0, 0 | 9.5 s | 89 | 46 | 1 | 1 | 0 | 41 | 0 |
| `p3_sensors` | shared | quick | 15 | 86.1 s | 18, 0, 0 | 16.9 s | 194 | 180 | 0 | 8 | 0 | 1 | 5 |
| `p4_so101` | shared | full | 09 | 163.3 s | 16, 1, 0 | 48.2 s | 351 | 341 | 9 | 0 | 0 | 0 | 1 |
| `p4_so101` | shared | full | 10 | 133.8 s | 19, 3, 0 | 127.6 s | 477 | 451 | 6 | 0 | 5 | 0 | 15 |
| `p4_so101` | shared | full | 11 | 4.4 s | 16, 0, 0 | 8.0 s | 148 | 148 | 0 | 0 | 0 | 0 | 0 |
| `p4_so101` | slurm | full | 09 | 116.6 s | 16, 1, 0 | 32.7 s | 351 | 350 | 0 | 0 | 0 | 0 | 1 |
| `p4_so101` | slurm | full | 10 | 105.0 s | 19, 3, 0 | 106.5 s | 477 | 457 | 0 | 0 | 5 | 0 | 15 |
| `p4_so101` | slurm | full | 11 | 3.7 s | 16, 0, 0 | 3.7 s | 148 | 148 | 0 | 0 | 0 | 0 | 0 |
| `p4_so101` | shared | quick | 09 | 47.8 s | 16, 1, 0 | 43.3 s | 351 | 125 | 1 | 0 | 0 | 68 | 157 |
| `p4_so101` | shared | quick | 10 | 92.8 s | 18, 3, 0 | 81.6 s | 477 | 450 | 6 | 0 | 6 | 0 | 15 |
| `p4_so101` | shared | quick | 11 | 4.3 s | 16, 0, 0 | 4.2 s | 148 | 148 | 0 | 0 | 0 | 0 | 0 |
| `p5_so101_data` | shared | full | 13 | 4.1 s | 20, 4, 0 | 4.2 s | 213 | 138 | 0 | 0 | 1 | 0 | 74 |
| `p5_so101_data` | shared | full | 14 | 50.4 s | 19, 0, 0 | 39.9 s | 228 | 221 | 3 | 1 | 3 | 0 | 0 |
| `p5_so101_data` | slurm | full | 13 | 3.2 s | 20, 4, 0 | 3.4 s | 213 | 138 | 0 | 0 | 1 | 0 | 74 |
| `p5_so101_data` | slurm | full | 14 | 45.3 s | 19, 0, 0 | 34.3 s | 228 | 227 | 0 | 1 | 0 | 0 | 0 |
| `p5_so101_data` | shared | quick | 13 | 2.8 s | 20, 4, 0 | 3.8 s | 213 | 15 | 0 | 0 | 1 | 0 | 197 |
| `p5_so101_data` | shared | quick | 14 | 35.5 s | 19, 0, 0 | 39.2 s | 228 | 193 | 3 | 1 | 3 | 28 | 0 |
<!-- proof tables of proof.json: end -->

The quick mode makes smaller runs. So its classes `different` and `missing` show no error.

The committed files of these 14 lessons come from two CPU models (see each `meta.cpu`).
Lessons 01, 02, 03, 07, 08 and 15 ran on an AMD EPYC 9534. The other eight lessons ran on an AMD EPYC 7402.
The proof runs used two Intel models. So the table shows what a new machine changes.

| Finding | Detail |
|---|---|
| Numbers that repeat exactly on both machines | Lessons 01, 02, 03 and 11: each produced value. Lessons 04 to 07 and 15: each value that is not a wall time. |
| Numbers that repeat exactly on one machine | Lessons 09 and 14 on `slurm`, lesson 08 on `shared`: each produced value that is not a wall time. |
| Numbers that depend on the CPU in the last digits | The `close` values. On `slurm`: 3 of lesson 08. On `shared`: 9 of lesson 09, 6 of lesson 10 and 3 of lesson 14. |
| Numbers that depend on the machine | The `machine` values: wall times and rates. |
| Hash seed of lesson 09 | `helpers.reach` seeds its random starts from Python's `hash()`, which changes in each process. Then `reach.ik_complete.random_found` changes too. |
| Check of that seed, 2026-12-08 | Five processes with other seeds gave 97, 98, 98, 99 and 100 of 100. Two processes with seed 0 gave 98. |
| Effect in the notebooks | Each notebook sets `PYTHONHASHSEED=0`. The count is 98 on both machines, equal to the committed value. |
| Known difference of lesson 10 | 5 keys below `extension.ppo`: four results of two PPO runs and the PyTorch version. The mean return is 4.89 and 4.88 here, 4.95 in the committed file. |
| Cause for lesson 10 | The committed run used the CUDA build of PyTorch (`2.15.0+cu132`), the notebook uses the CPU build. The two proof machines differ too. No test isolates each cause. |
| Known difference of lesson 13 | `download_megabytes` is 4.85, not 11.65: the notebook downloads five of the seven datasets. |
| Known difference of lesson 14 | 3 keys `replay_check.max_error_rad_rk4_0p5ms` on `shared`: errors near 1e-10 rad, where the rounding of the CPU shows. On `slurm` they are exact. |
| Missing values of lessons 03, 09 and 10 | 6, 1 and 15 values. Each needs the second interpreter, which holds Isaac Lab 3.0 and rsl_rl 5.5.1. |
| Missing values of lesson 13 | 74 values. They come from two datasets without a license tag. The notebook does not download them. |

### Not on Kaggle

| Part | Reason | Test of the claim |
|---|---|---|
| Lesson 00 (setup) | It measures the four pixi environments of a repository checkout and their package caches. A notebook has no checkout. | None. Its numbers are machine values of the home cluster. |
| Lesson 12 (sim time over ROS 2) | `rclpy` has no wheel on PyPI. The lesson uses ROS 2 Jazzy from RoboStack, a conda channel. | `uv pip install --dry-run rclpy` fails with `rclpy was not found in the package registry`. No test of a conda environment on Kaggle exists. |
| GPU parts of lessons 00, 04, 07 and 15 (`results_gpu.json`) | The `gpu` tests need compute capability 8.0. A Kaggle T4 has 7.5. The committed files come from an A100. | `test_a_kaggle_t4_does_not_meet_the_gpu_rule_of_the_course`. No run of `run.py --gpu` on a T4 exists. |
| Isaac Lab oracle of lessons 03, 09 and 10 | It needs the Isaac Lab 3.0 environment of `integrations/rp1/`: 13 GB on disk. | The notebooks report those tests as skipped: "missing interpreter isaaclab". |
| Stretch S1 (Isaac Lab cart-pole) | It trains in the same 13 GB environment on a GPU. 6 of its 31 tests need training outputs. | No run on a T4 exists. |
| Stretch S2 (Isaac Sim 6.2 image) | A Kaggle notebook cannot run a container image. The image also needs a yes to an NVIDIA license. | None: no pull and no run without the owner. |
| `private` tests | They read a private copy of the NVIDIA pages. The pages have no open license. | The notebooks carry no such copy. |

### License of each file

| Content of a notebook | Origin | License |
|---|---|---|
| The lesson files, the frame (`course.py`, `conftest.py`, `common/plots.py`) and the committed `results.json` files | This repository, tracked in git, not in the course list of `NOTICE` | Apache-2.0 |
| `harness.py` and the two requirement lists | This folder | Apache-2.0 |
| `vla/vla_lab/benchmark_stats.py` (lesson 11) and `reinforcement_learning/rl/ppo_reference.py` (a test oracle of lesson 10) | This repository, tracked in git, not in the course list of `NOTICE` | Apache-2.0 |

| Download at run time | Origin, pinned commit | License |
|---|---|---|
| 70 scene files and one bowl (lesson 01) | `NVlabs/RoboLab`, `dc33838` | Apache-2.0 |
| The TurtleBot3 Lime URDF and its meshes (lesson 05) | `an-robotics/turtlebot3-lime-isaac-sim`, `15eb2f6`; meshes of ROBOTIS | Apache-2.0 |
| The SO-101 arm model (lessons 09, 11, 14) | `google-deepmind/mujoco_menagerie`, `79a68d4`, folder `robotstudio_so101` | Apache-2.0 |
| Tables of five datasets (lesson 13) | `lerobot/pusht` (MIT) and four `sreetz-nv/so101_teleop_vials_rack_left_*` datasets on Hugging Face | MIT, Apache-2.0 |
| 50 logged motions and calibration files (lesson 14) | `isaac-sim2real/sage`, `5b31cfa`; `isaac-sim/Sim-to-Real-SO-101-Workshop`, `ce807d9` | Apache-2.0 |
| Python packages | PyPI and the CPU index of PyTorch | Their own licenses. Ultralytics (AGPL-3.0) is a test oracle of lesson 08. The notebook installs it and holds none of its code. |

`build_notebooks.py --files` prints the row of each carried file. The test `test_each_carried_file_is_our_own_tracked_file` checks the gate.

### Checks

| Check | Command | Result |
|---|---|---|
| Gates | `pixi run --frozen -e pora python -m pytest -q physical_ai/kaggle/tests` | 48 passed on 2026-12-08 |
| Text cells | `build_notebooks.py --markdown F.md`, then the documentation linter on `F.md` | 0 long sentences |
| Python 3.13 wheels | `uv pip compile --python-version 3.13 --only-binary :all:` on both package lists | Both lists resolve (48 and 56 packages). |
| Kernel of the Kaggle CPU image | Notebooks P1 and P4 in the quick mode, with a kernel of Python 3.13.18 and NumPy 2.1.3 | Each run and each test passed (65 s and 334 s, warm environments). |
