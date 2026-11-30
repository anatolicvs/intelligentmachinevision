# Mobile robotics: the Freiburg course as lessons

## Overview

This course part follows "Introduction to Mobile Robotics" of the University of Freiburg, summer term 2023.
Each exercise sheet of the course has one lesson folder here. A lesson teaches the idea, gives you a scaffold to fill in, and tests your code.
Our reference solution and measured figures sit next to the scaffold.

The course slides, sheets, official solutions and frameworks have no license. They stay in the private copy `third_party/_web/freiburg_ss23/` (not in git).
The lessons cite them by file and page. The code reads the course data files from there at run time.

```mermaid
flowchart LR
    S[Slides: lecture deck] --> L[Lesson README: idea, analogy]
    L --> E[exercise.py: you fill in]
    E --> C[check.py run]
    C -->|OPEN or FAIL| E
    C -->|DONE| R[run.py: figures, numbers]
    R --> T[Teach back, gap check]
    T --> N[Next sheet]
```

### Course map

| # | Topic | Lecture decks | Lesson | Deeper lesson in this repository | State |
|---|---|---|---|---|---|
| 00 | Python setup, sampling | 00 | [`sheet00_setup/`](sheet00_setup/README.md) | none | done |
| 01 | Homogeneous transforms, a laser scan | 01, 04 | [`sheet01_transforms/`](sheet01_transforms/README.md) | none | done |
| 02 | Differential drive, control paradigms | 02, 03 | [`sheet02_locomotion/`](sheet02_locomotion/README.md) | none | done |
| 03 | Bayes rule | 05 | [`sheet03_bayes/`](sheet03_bayes/README.md) | none | done |
| 04 | Sampling, odometry motion model | 06 | [`sheet04_sampling_motion/`](sheet04_sampling_motion/README.md) | [`fundamentals/mcl/`](../fundamentals/mcl/README.md) | done |
| 05 | Sensor models | 07 | [`sheet05_sensor_models/`](sheet05_sensor_models/README.md) | [`fundamentals/mcl/`](../fundamentals/mcl/README.md) | done |
| 06 | Discrete filter, particle filter | 08, 09 | [`sheet06_discrete_pf/`](sheet06_discrete_pf/README.md) | [`fundamentals/mcl/`](../fundamentals/mcl/README.md), [`fundamentals/landmark_slam/`](../fundamentals/landmark_slam/README.md) | done |
| 07 | Kalman filter, EKF | 10, 11 | [`sheet07_ekf/`](sheet07_ekf/README.md) | none | done |
| 08 | Occupancy grid mapping | 12 | [`sheet08_mapping/`](sheet08_mapping/README.md) | none | done |
| 09 | FastSLAM | 13, 14 | [`sheet09_fastslam/`](sheet09_fastslam/README.md) | [`fundamentals/landmark_slam/`](../fundamentals/landmark_slam/README.md) | done |
| 10 | ICP scan matching, 2D variants, a reusable `scan_match` | 18 | [`sheet10_icp/`](sheet10_icp/README.md) | [`pora_solutions/ch08/exercises/icp.ipynb`](../pora_solutions/ch08/exercises/icp.ipynb) | done |
| 11 | Path planning (sheet not public; tasks rebuilt from the official solution), convolution, C-space, DWA | 19 | [`sheet11_planning/`](sheet11_planning/README.md) | [`pora_solutions/ch04/exercises/a_star.py`](../pora_solutions/ch04/exercises/a_star.py) | done |
| L15 | Grid-based SLAM with Rao-Blackwellized particle filters: motion and improved proposal, scan matching, selective resampling (no sheet) | 15 | [`lecture15_grid_slam/`](lecture15_grid_slam/README.md) | Reuses sheet 08 grid maps and sheet 10 `scan_match` | done |
| L16 | Graph-based SLAM: sparse pose graphs, robust kernels (no sheet) | 16 | [`lecture16_graph_slam/`](lecture16_graph_slam/README.md) | Extends [`pora_solutions/ch14/pose_graph_slam.ipynb`](../pora_solutions/ch14/pose_graph_slam.ipynb) | done |
| L20 | Markov decision processes, value iteration (no sheet) | 20 | none | [`reinforcement_learning/exercises/ex1_mdp.py`](../reinforcement_learning/exercises/ex1_mdp.py) | covered |

## Core Architecture

| Path | Content |
|---|---|
| `sheetNN_topic/README.md` | The lesson. Each task: idea, analogy, task, observation, teach-back question, gap check. |
| `sheetNN_topic/exercise.py` | Your scaffold. Each task raises `NotImplementedError` until you fill it in. |
| `sheetNN_topic/solution.py` | Our reference solution. Same functions as `exercise.py`. |
| `sheetNN_topic/run.py` | Runs all tasks and writes `figures/*.png` and `figures/results.json`. |
| `sheetNN_topic/tests/` | Tests. They run against `solution.py`, or against `exercise.py` with `MR_TARGET=exercise`. |
| `lectureNN_topic/` | A lecture without a sheet. The same files; we wrote the tasks. |
| [`course.py`](course.py) | Paths into the private copy, the module loader, the target switch. |
| [`conftest.py`](conftest.py) | Test fixture `mod`, marker `private`, and the report "OPEN" for a task that you did not fill in yet. |
| [`check.py`](check.py) | Progress tool: `status`, `run`, `show`. Writes `STATUS.md`. |
| `../slurms/mobile_robotics.sh` | All tests and run scripts on one CPU node. |

| Rule | Reason |
|---|---|
| No text, code or figure of the course goes into a lesson. A lesson states each task in our words, with sheet and page. | The course material has no license. |
| A test that reads a course data file has the marker `private`. | Without the private copy, these tests skip; the others still run. |
| Each number in a lesson comes from `figures/results.json` or a test. | The lessons stay true when the code changes. |

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora`. Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Course copy | `third_party/_web/freiburg_ss23/`: slides in `files/slides/`, sheets in `files/exercises/`, frameworks in `extracted/` |
| PoRA code | Sheets 06, 07, 09 and lectures 15 and 16 need `ch14/slam_utils.py` of PoRA. Get it with `git submodule update --init --depth 1 third_party/pora-exercises`. |
| Background | Python and NumPy. Sheet 00 checks both. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py status
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 00
```

Work order for one sheet:

1. Read the lecture pages that the lesson names.
2. Read the sheet in the private copy.
3. Read the lesson `README.md`.
4. Fill in `exercise.py`.
5. Run `check.py run --sheet NN` until the status is `DONE`.
6. Run `run.py --target exercise` and compare your figures with ours.
7. Answer the teach-back questions without notes.

## API/Interface

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py status` | Lists the open functions of each `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py run [--sheet NN]` | Tests your `exercise.py` files. Writes `mobile_robotics/STATUS.md`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py run --solution` | Tests our solutions. Writes `STATUS_solution.md`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show NN [function]` | Prints our solution of one sheet or one function. |
| `pixi run --frozen -e pora python mobile_robotics/sheetNN_topic/run.py [--target exercise]` | Figures and `results.json` of one lesson. With `--target exercise` it stops at the first open task. Lessons with a long study take `--quick`. Sheets 04, 06, 07, 09 and lectures 15 and 16 then write to `figures/quick/`. Sheets 10 and 11 add `_quick` to each file name. Git ignores both. A quick run never changes the numbers that a README cites. |
| `tools/submit.sh slurms/mobile_robotics.sh` | All lessons on a CPU node. `SHEETS="10 11"` selects lessons. |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

| Status | Meaning |
|---|---|
| `OPEN` | One or more tests stop at `NotImplementedError`. |
| `FAIL` | No test is open, and one or more tests fail. |
| `DONE` | All tests pass. |

## Verification

| Check | Command | Result |
|---|---|---|
| Solutions | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution` | All `DONE` on 2026-11-30. Tests passed, sheets 00 to 11: 8, 16, 20, 10, 29, 15, 22, 13, 18, 14, 37, 27. Lecture 15: 29. Lecture 16: 41. |
| Scaffolds | `pixi run --frozen -e pora python mobile_robotics/check.py run` | All `OPEN`, 0 failed, on 2026-11-30. Open tests, sheets 00 to 11: 7, 13, 19, 10, 27, 15, 21, 13, 18, 14, 27, 25. Lecture 15: 23. Lecture 16: 35. |
| Slurm script | `SHEETS=00 bash slurms/mobile_robotics.sh` on a login node | Status 0 (2026-11-29). |
