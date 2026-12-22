# Kaggle notebooks of `physical_ai/`

## Overview

Five notebooks run 14 of the 16 numbered lessons of `physical_ai/` on a Kaggle CPU machine.
Each notebook tells one story for each lesson. The story shows the problem, the scene or the data, and the method.
Then it runs the method live in the simulator and shows the result and an evaluation.
Each notebook carries its lesson files in a hidden cell, so it needs no clone of a repository.
The story cells run in a Python environment with pinned package versions.
The appendix "Appendix: checks" runs `run.py` and the tests of each lesson.
Then it compares each number with the committed `results.json` of the lesson.
Each notebook is ready for a public Kaggle page. The license of the code is Apache-2.0.

<p align="center">
  <img src="assets/flow_pai-kaggle-notebook.png" alt="stories/NAME.py holds the text and the story code. build_notebooks.py turns it into a notebook. The hidden cells of the notebook carry the lesson files, the uv environment and the asset files. The story cells run %%sim NAME in a harness.Session and show pictures and GIFs of render.py and the lessons. The appendix runs run.py and the tests of each lesson; harness.compare checks the numbers against the committed results.json and writes physical_ai_out/comparison.json." width="920">
</p>

*Read from left to right: the hidden cells feed the story cells (top row) and the appendix that checks each number (lower row).*

<!-- overview tables of proof.json: start -->
| # | Lesson | Notebook | Kaggle slug | Accelerator | Default run time of the notebook | Proof: values of `results.json` in the full mode |
|---|---|---|---|---|---|---|
| 00 | `lesson00_setup` | none | none | none | none | See "Not on Kaggle". |
| 01 | `lesson01_usd_stage` | `physical_ai_p1_openusd.ipynb` | `physical-ai-openusd-stages-frames` | none | 166 s to 179 s | 416 values: 416 exact |
| 02 | `lesson02_usd_assets` | `physical_ai_p1_openusd.ipynb` | `physical-ai-openusd-stages-frames` | none | 166 s to 179 s | 132 values: 132 exact |
| 03 | `lesson03_frames` | `physical_ai_p1_openusd.ipynb` | `physical-ai-openusd-stages-frames` | none | 166 s to 179 s | 147 values: 141 exact, 6 missing |
| 04 | `lesson04_drop_test` | `physical_ai_p2_newton.ipynb` | `physical-ai-newton-drop-urdf-drives` | none | 435 s to 527 s | 132 values: 131 exact, 1 machine |
| 05 | `lesson05_urdf_to_usd` | `physical_ai_p2_newton.ipynb` | `physical-ai-newton-drop-urdf-drives` | none | 435 s to 527 s | 308 values: 297 exact, 11 machine |
| 06 | `lesson06_joint_drives` | `physical_ai_p2_newton.ipynb` | `physical-ai-newton-drop-urdf-drives` | none | 435 s to 527 s | 142 values: 141 exact, 1 machine |
| 07 | `lesson07_sensors` | `physical_ai_p3_sensors.ipynb` | `physical-ai-sensors-synthetic-data-twin` | none | 351 s to 405 s | 189 values: 187 exact, 2 machine |
| 08 | `lesson08_synthetic_data` | `physical_ai_p3_sensors.ipynb` | `physical-ai-sensors-synthetic-data-twin` | none | 351 s to 405 s | 89 values: 88 exact, 1 machine |
| 09 | `lesson09_grasps` | `physical_ai_p4_so101.ipynb` | `physical-ai-so101-grasps-rl-task` | none | 694 s to 894 s | 351 values: 341 exact, 9 close, 1 missing |
| 10 | `lesson10_rl_environment` | `physical_ai_p4_so101.ipynb` | `physical-ai-so101-grasps-rl-task` | none | 694 s to 894 s | 477 values: 451 exact, 6 close, 5 known, 15 missing |
| 11 | `lesson11_so101_task` | `physical_ai_p4_so101.ipynb` | `physical-ai-so101-grasps-rl-task` | none | 694 s to 894 s | 148 values: 148 exact |
| 12 | `lesson12_sim_time_ros2` | none | none | none | none | See "Not on Kaggle". |
| 13 | `lesson13_lerobot_data` | `physical_ai_p5_so101_data.ipynb` | `physical-ai-so101-data-actuation-gap` | none | 411 s to 454 s | 213 values: 138 exact, 1 known, 74 missing |
| 14 | `lesson14_actuation_gap` | `physical_ai_p5_so101_data.ipynb` | `physical-ai-so101-data-actuation-gap` | none | 411 s to 454 s | 228 values: 221 exact, 3 close, 1 machine, 3 known |
| 15 | `lesson15_catheter_twin` | `physical_ai_p3_sensors.ipynb` | `physical-ai-sensors-synthetic-data-twin` | none | 351 s to 405 s | 194 values: 186 exact, 8 machine |
<!-- overview tables of proof.json: end -->

The Kaggle account of the slugs is `aytacozkan`.
The default mode of each notebook is `full`. The run time is the time of the complete notebook on the two proof machines.
The builder writes this table from `proof.json` (`build_notebooks.py --readme`).

## Core Architecture

| File | Content |
|---|---|
| `build_notebooks.py` | The builder. It holds the lesson list, the environments, the asset list, the setup cells and the appendix. |
| `stories/` | One module for each notebook (`p1_openusd.py` to `p5_so101_data.py`): the title, the text cells and the code of the story cells. |
| `harness.py` | The runner that each notebook carries: environment, asset download, `Session` and the cell magic `%%sim`, lesson run, comparison, report. Standard library only. |
| `render.py` | Two CPU cameras for the story cells: rays of MuJoCo (`mj_multiRay`) and the ray tracer of Newton. A Kaggle CPU machine has no OpenGL context. |
| `requirements/newton.txt` | 48 pinned packages for Python 3.12: lessons 01 to 07, 13 and 15. |
| `requirements/pora.txt` | 56 pinned packages for Python 3.11: lessons 08 to 11 and 14. PyTorch is the CPU build. |
| `physical_ai_p1_openusd.ipynb` to `physical_ai_p5_so101_data.ipynb` | The five notebooks. They hold no output. |
| `proof.json` | The comparison of each proof run with the committed `results.json` files. |
| `tests/test_kaggle_notebooks.py` | The gates: current build, hidden plumbing, text rules, equal files, license, no leak, public metadata, the runner. |
| `../../slurms/kaggle_physical_ai.sh` | The proof run: each notebook headless in an empty folder, on 4 cores. |

| Decision | Reason |
|---|---|
| One notebook for each package set, not one for each lesson | Three lessons share one environment. One environment took 6 s to 58 s in the proof runs (the output of each `run.ipynb`). |
| The lesson code runs in a child process with its own `uv` environment | A number of `results.json` needs the package version that made it. The Kaggle image has other versions. |
| The story cells run in a `harness.Session` | The session is one child process of the pinned environment. It keeps its variables from cell to cell, so a story cell reads like normal notebook code. |
| The notebook kernel imports only `harness.py` | The harness needs the standard library only. So the Python version of the kernel does not matter. IPython shows the pictures of a session. |
| Hidden setup cells, checks in an appendix | The reader sees the story first. The cells keep the Kaggle flags `_kg_hide-input` and `_kg_hide-output`. |
| Ray-traced CPU cameras | A Kaggle CPU machine has no OpenGL context for the MuJoCo renderer. One `mj_multiRay` call casts all rays of a frame. |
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
| `--only NAME` | Builds or stages one notebook: a slug or a short name such as `p2_newton`. |

| Switch in the hidden setup cell | Values |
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
| `Session(name, python, repo, data, out)` | A child process of one environment. `run(code)` runs a cell in it and returns the pictures of the cell. |
| `register_sim(sessions)` | Registers the cell magic `%%sim NAME`: the cell runs in `sessions[NAME]`, its pictures show below it. |
| `run_lesson(repo, lesson, python, quick, target, data, logs)` | Runs `run.py` and the tests. Returns times, test counts and skip reasons. |
| `compare(reference, new, known)` | Compares two `results.json` files. Returns the count of each class. |
| `report(title, mode, rows, diffs, versions, out, seconds)` | Prints the summary table and writes `comparison.json`. |

| Name in a story cell | Purpose |
|---|---|
| `show(item, width=None)` | Shows a Matplotlib figure, an RGB array or a PNG file below the cell. |
| `show_gif(frames, fps=20, width=None)` | Writes the frames as a looping GIF and shows it below the cell. |
| `render.MujocoCamera(model, width, height)` | `.render(data, eye, target)` returns an RGB frame of a MuJoCo state, with shadows and a checker floor. |
| `render.NewtonCamera(model, width, height)` | `.render(state, eye, target)` returns an RGB frame of a Newton state from the ray tracer of Newton. |
| `render.caption(frame, text)`, `render.side_by_side(*frames)` | A text line on a frame; frames next to each other. |

| Entry of `stories/NAME.py` | Content |
|---|---|
| `TITLE`, `INTRO` | The heading and the first text cell of the notebook. |
| `md(text)` | A text cell. |
| `sim(env, code)` | A code cell that starts with `%%sim NAME`. `env` is `newton` or `pora`; the cell magic names them `newton` and `mujoco`. |
| `helper(env, code)` | The same, but Kaggle hides the code. The output stays visible. For drawing code, not for the method. |

A notebook writes four things to `physical_ai_out/`: `comparison.json`, the logs and the pictures of the story cells (`shown/`).
The fourth is the new figures and results of each lesson.

## Verification

### Proof runs

Each run executed one notebook with `jupyter nbconvert --execute` in a new, empty folder.
The script `slurms/kaggle_physical_ai.sh` started each run on one shared node, under `taskset` on 4 cores.
A Kaggle CPU machine has 4 cores too.
Each notebook started without environments, without data, without a Warp kernel cache and without a package cache (`COLD=2`).
So the times hold each package download.
The runs of 2026-12-16 are of version 3, the layout with the story cells.

| Machine | What it is |
|---|---|
| `local4` | 4 cores of the shared node, under a normal user account. |
| `root4` | The same, with `USER=root` and `LOGNAME=root`. Kaggle runs each notebook as `root`. |

Version 2 of each notebook ran on Kaggle on 2026-12-08 in the default mode `full`, on a CPU machine.
Version 2 had no story cells: it ran only the checks of the appendix.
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

Kaggle runs each notebook as the account `root`. The name guard of `course.py` skips such machine accounts, so `root` never counts as a private name.
`physical_ai/tests/test_frame.py` holds the test.

<!-- proof tables of proof.json: start -->
| Notebook | Machine | CPU | Mode | Total time | Runs and tests passed |
|---|---|---|---|---|---|
| `p1_openusd` | local4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 179.3 s | yes |
| `p1_openusd` | root4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 166.2 s | yes |
| `p2_newton` | local4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 527.3 s | yes |
| `p2_newton` | root4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 435.2 s | yes |
| `p3_sensors` | local4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 350.6 s | yes |
| `p3_sensors` | root4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 405.2 s | yes |
| `p4_so101` | local4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 894.0 s | yes |
| `p4_so101` | root4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 694.5 s | yes |
| `p5_so101_data` | local4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 454.4 s | yes |
| `p5_so101_data` | root4 | Intel(R) Xeon(R) Silver 4114 CPU @ 2.20GHz | full | 411.1 s | yes |

| Notebook | Machine | Mode | Lesson | `run.py` | Tests: passed, skipped, failed | Time of the tests | Values | Exact | Close | Machine | Known | Different | Missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `p1_openusd` | local4 | full | 01 | 26.2 s | 16, 0, 0 | 10.6 s | 416 | 416 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | local4 | full | 02 | 13.5 s | 22, 0, 0 | 8.9 s | 132 | 132 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | local4 | full | 03 | 20.7 s | 19, 3, 0 | 8.9 s | 147 | 141 | 0 | 0 | 0 | 0 | 6 |
| `p1_openusd` | root4 | full | 01 | 24.7 s | 16, 0, 0 | 8.0 s | 416 | 416 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | root4 | full | 02 | 13.3 s | 22, 0, 0 | 8.5 s | 132 | 132 | 0 | 0 | 0 | 0 | 0 |
| `p1_openusd` | root4 | full | 03 | 17.7 s | 19, 3, 0 | 8.6 s | 147 | 141 | 0 | 0 | 0 | 0 | 6 |
| `p2_newton` | local4 | full | 04 | 57.7 s | 23, 0, 0 | 42.2 s | 132 | 131 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | local4 | full | 05 | 38.0 s | 18, 0, 0 | 18.9 s | 308 | 297 | 0 | 11 | 0 | 0 | 0 |
| `p2_newton` | local4 | full | 06 | 44.0 s | 20, 0, 0 | 30.2 s | 142 | 141 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | root4 | full | 04 | 40.2 s | 23, 0, 0 | 38.1 s | 132 | 131 | 0 | 1 | 0 | 0 | 0 |
| `p2_newton` | root4 | full | 05 | 22.4 s | 18, 0, 0 | 18.9 s | 308 | 297 | 0 | 11 | 0 | 0 | 0 |
| `p2_newton` | root4 | full | 06 | 43.1 s | 20, 0, 0 | 28.2 s | 142 | 141 | 0 | 1 | 0 | 0 | 0 |
| `p3_sensors` | local4 | full | 07 | 13.8 s | 17, 0, 0 | 10.9 s | 189 | 187 | 0 | 2 | 0 | 0 | 0 |
| `p3_sensors` | local4 | full | 08 | 42.9 s | 18, 0, 0 | 11.6 s | 89 | 88 | 0 | 1 | 0 | 0 | 0 |
| `p3_sensors` | local4 | full | 15 | 33.9 s | 18, 0, 0 | 18.5 s | 194 | 186 | 0 | 8 | 0 | 0 | 0 |
| `p3_sensors` | root4 | full | 07 | 11.5 s | 17, 0, 0 | 10.6 s | 189 | 187 | 0 | 2 | 0 | 0 | 0 |
| `p3_sensors` | root4 | full | 08 | 38.2 s | 18, 0, 0 | 12.0 s | 89 | 88 | 0 | 1 | 0 | 0 | 0 |
| `p3_sensors` | root4 | full | 15 | 36.5 s | 18, 0, 0 | 17.5 s | 194 | 186 | 0 | 8 | 0 | 0 | 0 |
| `p4_so101` | local4 | full | 09 | 171.2 s | 16, 1, 0 | 61.2 s | 351 | 341 | 9 | 0 | 0 | 0 | 1 |
| `p4_so101` | local4 | full | 10 | 172.9 s | 19, 3, 0 | 129.5 s | 477 | 451 | 6 | 0 | 5 | 0 | 15 |
| `p4_so101` | local4 | full | 11 | 7.3 s | 16, 0, 0 | 13.6 s | 148 | 148 | 0 | 0 | 0 | 0 | 0 |
| `p4_so101` | root4 | full | 09 | 165.4 s | 16, 1, 0 | 50.2 s | 351 | 341 | 9 | 0 | 0 | 0 | 1 |
| `p4_so101` | root4 | full | 10 | 145.0 s | 19, 3, 0 | 125.8 s | 477 | 451 | 6 | 0 | 5 | 0 | 15 |
| `p4_so101` | root4 | full | 11 | 5.0 s | 16, 0, 0 | 10.4 s | 148 | 148 | 0 | 0 | 0 | 0 | 0 |
| `p5_so101_data` | local4 | full | 13 | 4.4 s | 20, 4, 0 | 7.2 s | 213 | 138 | 0 | 0 | 1 | 0 | 74 |
| `p5_so101_data` | local4 | full | 14 | 59.3 s | 19, 0, 0 | 43.9 s | 228 | 221 | 3 | 1 | 3 | 0 | 0 |
| `p5_so101_data` | root4 | full | 13 | 4.0 s | 20, 4, 0 | 7.3 s | 213 | 138 | 0 | 0 | 1 | 0 | 74 |
| `p5_so101_data` | root4 | full | 14 | 55.4 s | 19, 0, 0 | 42.8 s | 228 | 221 | 3 | 1 | 3 | 0 | 0 |
<!-- proof tables of proof.json: end -->

The committed files of these 14 lessons come from two CPU models (see each `meta.cpu`).
Lessons 01, 02, 03, 07, 08 and 15 ran on an AMD EPYC 9534. The other eight lessons ran on an AMD EPYC 7402.
The proof runs of 2026-12-16 used an Intel Xeon Silver 4114. So the table shows what a new machine changes.

| Finding | Detail |
|---|---|
| Numbers that repeat exactly on both runs | Lessons 01, 02, 03 and 11: each produced value. Lessons 04 to 08 and 15: each value that is not a wall time. |
| Numbers that depend on the CPU in the last digits | The `close` values: 9 of lesson 09, 6 of lesson 10 and 3 of lesson 14. They are the same on both runs. |
| Numbers that depend on the machine | The `machine` values: wall times and rates. |
| Hash seed of lesson 09 | `helpers.reach` seeds its random starts from Python's `hash()`, which changes in each process. Then `reach.ik_complete.random_found` changes too. |
| Check of that seed, 2026-12-08 | Five processes with other seeds gave 97, 98, 98, 99 and 100 of 100. Two processes with seed 0 gave 98. |
| Effect in the notebooks | Each notebook sets `PYTHONHASHSEED=0`. The count is 98 on both runs, equal to the committed value. |
| Known difference of lesson 10 | 5 keys below `extension.ppo`: four results of two PPO runs and the PyTorch version. The mean return is 4.88 here, 4.95 in the committed file. |
| Cause for lesson 10 | The committed run used the CUDA build of PyTorch (`2.15.0+cu132`), the notebook uses the CPU build. |
| Known difference of lesson 13 | `download_megabytes` is 4.85, not 11.65: the notebook downloads five of the seven datasets. |
| Known difference of lesson 14 | 3 keys `replay_check.max_error_rad_rk4_0p5ms`: errors near 1e-10 rad, where the rounding of the CPU shows. |
| Missing values of lessons 03, 09 and 10 | 6, 1 and 15 values. Each needs the second interpreter, which holds Isaac Lab 3.0 and rsl_rl 5.5.1. |
| Missing values of lesson 13 | 74 values. They come from two datasets without a license tag. The notebook does not download them. |

### Not on Kaggle

| Part | Reason | Test of the claim |
|---|---|---|
| Lesson 00 (setup) | It measures the four pixi environments of a repository checkout and their package caches. A notebook has no checkout. | Its numbers are machine values of the home cluster. |
| Lesson 12 (sim time over ROS 2) | `rclpy` has no wheel on PyPI. The lesson uses ROS 2 Jazzy from RoboStack, a conda channel. | `uv pip install --dry-run rclpy` fails with `rclpy was not found in the package registry`. |
| GPU parts of lessons 00, 04, 07 and 15 (`results_gpu.json`) | The `gpu` tests need compute capability 8.0. A Kaggle T4 has 7.5. The committed files come from an A100. | `test_a_kaggle_t4_does_not_meet_the_gpu_rule_of_the_course` |
| Isaac Lab oracle of lessons 03, 09 and 10 | It needs the Isaac Lab 3.0 environment of `integrations/rp1/`: 13 GB on disk. | The notebooks report those tests as skipped: "missing interpreter isaaclab". |
| Stretch S1 (Isaac Lab cart-pole) | It trains in the same 13 GB environment on a GPU. 6 of its 31 tests need training outputs. | The training needs compute capability 8.0 or higher (S1 prerequisites). |
| Stretch S2 (Isaac Sim 6.2 image) | A Kaggle notebook cannot run a container image. The image also needs the acceptance of an NVIDIA license. | `ACCEPT_EULA=Y` gates the pull and the smoke job (S2 README). |
| `private` tests | They read a private copy of the NVIDIA pages. The pages have no open license. | The notebooks carry no such copy. |

### License of each file

| Content of a notebook | Origin | License |
|---|---|---|
| The lesson files, the frame (`course.py`, `conftest.py`, `common/plots.py`) and the committed `results.json` files | This repository, tracked in git, not in the course list of `NOTICE` | Apache-2.0 |
| `harness.py`, `render.py`, the two requirement lists and the story cells of `stories/` | This folder | Apache-2.0 |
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
| Gates | `pixi run --frozen -e pora python -m pytest -q physical_ai/kaggle/tests` | 54 passed on 2026-12-16 |
| Text cells | `test_the_text_has_no_labels_no_em_dash_and_no_private_folder` | No bold lead-in label, no em dash, no private folder. The story text is plain prose for a Kaggle reader, not STE100. |
| Python 3.13 wheels | `uv pip compile --python-version 3.13 --only-binary :all:` on both package lists | Both lists resolve (48 and 56 packages). |
| Kernel of the Kaggle CPU image | Version 2 of notebooks P1 and P4 in the quick mode, with a kernel of Python 3.13.18 and NumPy 2.1.3 | Each run and each test passed (65 s and 334 s, warm environments). |
