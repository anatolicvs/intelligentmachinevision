# Physical AI: the NVIDIA learning paths, rebuilt with open tools

## Overview

NVIDIA teaches robot simulation in nine learning paths ([hub](https://docs.nvidia.com/learning/physical-ai/)).
They cover Isaac Sim, Isaac Lab, Isaac ROS, Newton and Isaac for Healthcare.
Four more paths teach digital twins, OpenUSD scenes, an agent bootcamp and SO-101 sim-to-real.
This course part rebuilds their ideas as tested lessons with open tools.
The tools are OpenUSD (`usd-core`), Newton, Warp, MuJoCo, ROS 2 Jazzy and NumPy.
Each lesson has a scaffold that you fill in, our solution, tests against independent oracles, figures and a `results.json`.
Some steps of the NVIDIA pages need an NVIDIA runtime (Isaac Sim, Kit, Isaac ROS containers, GR00T). Each lesson names the open counterpart of such a step.

<p align="center">
  <img src="assets/flow_pai-lesson-loop.png" alt="Start from an idea and a section of an NVIDIA page. The lesson README explains the idea with an analogy. You fill in exercise.py and run check.py. OPEN or FAIL sends you back to the exercise; DONE lets run.py write the figures and results.json. Then teach the idea back, check for gaps and go to the next lesson." width="920">
</p>

*Read from left to right; the dashed arrow under the row sends an OPEN or FAIL result back to the exercise.*

### Course map

State: `done` when `check.py run --solution --strict` reports `DONE`. The Verification section of each lesson README names the job.

| # | Lesson | Idea | Environment | State |
|---|---|---|---|---|
| 00 | [`lesson00_setup/`](lesson00_setup/README.md) | A simulator number needs the record of what made it | `pora` | done |
| 01 | [`lesson01_usd_stage/`](lesson01_usd_stage/README.md) | Units, axes and layers of a USD stage | `newton` | done |
| 02 | [`lesson02_usd_assets/`](lesson02_usd_assets/README.md) | Assets at scale: kinds, payloads, instances | `newton` | done |
| 03 | [`lesson03_frames/`](lesson03_frames/README.md) | Four numbers of a rotation mean nothing without their order | `newton` | done |
| 04 | [`lesson04_drop_test/`](lesson04_drop_test/README.md) | A cube falls only if the stage says so | `newton` | done |
| 05 | [`lesson05_urdf_to_usd/`](lesson05_urdf_to_usd/README.md) | A joint is one frame written twice | `newton` | done |
| 06 | [`lesson06_joint_drives/`](lesson06_joint_drives/README.md) | A joint drive is a spring and a damper | `newton` | done |
| 07 | [`lesson07_sensors/`](lesson07_sensors/README.md) | Cameras and lidars cast rays | `newton` | done |
| 08 | [`lesson08_synthetic_data/`](lesson08_synthetic_data/README.md) | Check the randomizer, label from IDs, score with AP | `pora` | done |
| 09 | [`lesson09_grasps/`](lesson09_grasps/README.md) | A grasp is a transform; a grasp set beats one grasp | `pora` | done |
| 10 | [`lesson10_rl_environment/`](lesson10_rl_environment/README.md) | An RL environment is a fixed order of small terms | `pora` | done |
| 11 | [`lesson11_so101_task/`](lesson11_so101_task/README.md) | The SO-101 vial task as a contract | `pora` | done |
| 12 | [`lesson12_sim_time_ros2/`](lesson12_sim_time_ros2/README.md) | In software in the loop, the simulator owns the clock | `ros` | done |
| 13 | [`lesson13_lerobot_data/`](lesson13_lerobot_data/README.md) | The SO-101 data contract | `pai` | done |
| 14 | [`lesson14_actuation_gap/`](lesson14_actuation_gap/README.md) | The gap between a simulated and a real SO-101 | `pora` | done |
| 15 | [`lesson15_catheter_twin/`](lesson15_catheter_twin/README.md) | From a CT label volume to a mesh in metres | `pai` | done |

## Core Architecture

| Path | Content |
|---|---|
| `lessonNN_topic/README.md` | The lesson. Each task: the idea, **Analogy.**, **Do.**, **Observe.**, **Teach back.**, **Gap check.** |
| `lessonNN_topic/exercise.py` | Your scaffold. Each task raises `NotImplementedError` until you fill it in. |
| `lessonNN_topic/solution.py` | Our solution. Same functions as `exercise.py`. |
| `lessonNN_topic/helpers.py` | Code that is not a task: scenes, readers, plots |
| `lessonNN_topic/run.py` | Figures and `figures/results.json`. Options `--target exercise`, `--quick`, and `--gpu` where a lesson has a GPU part. |
| `lessonNN_topic/lesson.toml` | Environment, tier, markers, time budget, extra interpreters, forbidden names |
| `lessonNN_topic/refs.toml` | The cited NVIDIA pages: path, page, section, short facts, public URL |
| `lessonNN_topic/fetch.py` | Optional: downloads into `$IMV_DATA/physical_ai/lessonNN/`, standard library only |
| `lessonNN_topic/tests/test_lessonNN*.py` | The tests. A unique file name for each lesson. |
| [`course.py`](course.py) | Paths, lesson metadata, the module loader, the private copy, devices, interpreters, `write_results` |
| [`conftest.py`](conftest.py) | The fixtures `mod`, `lesson` and `rng`, the markers, strict mode, the report `OPEN` |
| [`check.py`](check.py) | `status`, `run`, `show`, `figures`, `cite`, `copycheck`, `audit`, `fetch`, `env` |
| [`common/plots.py`](common/plots.py) | Role colors, `save`, `gif`, `frame_of` |
| [`tests/test_frame.py`](tests/test_frame.py) | The tests of the frame itself |
| `../slurms/physical_ai.sh`, `../slurms/physical_ai_gpu.sh` | All lessons on a CPU node; the `gpu` tests on a GPU node |

| Rule | Reason |
|---|---|
| No NVIDIA text, code, figure or quiz goes into a lesson. A lesson states each idea in its own words, with page and section. | The pages have no open license. `check.py copycheck` looks for shared runs of 12 words and equal code lines. |
| Each number in a README comes from `results.json`, a test or a named Slurm job. | The lessons stay true when the code changes. `check.py audit` checks each named key. |
| Each task has a test against an oracle: a closed form, a second library or a second engine. | A test that compares code with itself proves nothing. |
| A task must not call its own oracle. `lesson.toml` lists the oracle under `[forbid]`. | `check.py run` counts each use as a failed test. |
| CPU code pins the device to `cpu`. It never takes a GPU because one is visible. | Some nodes have GPUs that current wheels cannot use. `check.py run` hides the GPU (`CUDA_VISIBLE_DEVICES=""`). |
| Downloads go to `$IMV_DATA/physical_ai/`. Results files hold no host name and no private path. | The repository is public. `write_results` refuses such strings. |

### Lesson metadata

```toml
# lesson.toml
id = "lesson04_drop_test"        # the folder name
title = "Drop test: a cube falls only if the stage says so"
env = "newton"                   # pixi environment of the tests and run.py
tier = 1
markers = ["gpu"]                # the markers that the tests use
budget_tests_s = 240             # check.py warns above this time

[forbid]                         # function = the modules and names it must not use
resolved_gravity = ["pxr.UsdPhysics"]
```

```toml
# refs.toml: one entry for each cited page
[[ref]]
path = "getting-started-with-newton"        # a folder of the private copy, or a code such as "NEW"
page = "getting-started/setup"
section = "Tested Versions"                 # a heading of the page
facts = ["1.5.x", "12.8"]                   # short facts (8 words or fewer) that occur on the page
used_in = "Ex 1"
url = "https://docs.nvidia.com/learning/physical-ai/getting-started-with-newton/latest/getting-started/setup.html"
```

### Markers and strict mode

| Marker | Needs | Without it | In strict mode (`PAI_STRICT=1`) |
|---|---|---|---|
| `private` | The local copy of the NVIDIA pages, `$IMV_SOURCES/physical_ai/` | skip | fail |
| `data("lessonNN/file")` | A file below `$IMV_DATA/physical_ai/` (`check.py fetch`) | skip | fail |
| `gpu` | A CUDA device with compute capability 8.0 or higher (keyword `min_cc`) | `check.py run` leaves it out; `--gpu` selects it | fail without a device |
| `oracle("name")` | An extra interpreter: `pixi:ENV`, `isaaclab`, `venv:REL` or `PAI_ORACLE_<NAME>` | skip | fail |
| `slow` | Nothing; the test takes more than 60 s | runs; `--quick` leaves it out | runs |

In strict mode every other skip fails too. So `DONE` in strict mode means that every declared test ran.
A public reader without the private copy or the data gets skips, and still reaches `DONE`.
Keep cited facts in `refs.toml` and in constants: only `cite` and `copycheck` need the private copy.

### `results.json`

`course.write_results(lesson, results, sources, ...)` writes the file. `sources` maps a dotted key to the origin of its number.

```json
{"meta": {"lesson": "lesson00_setup", "target": "solution", "date": "2026-11-30", "git": "abc1234",
          "slurm_job": "26040753", "env": "pora", "python": "3.11.18", "device": "cpu",
          "cpu": "the CPU model", "quick": false, "versions": {"newton": "1.8.0"}},
 "sources": {"newton_check": "Newton's own check; test test_ex2_newton_check_passes_on_the_pinned_cpu"},
 "newton_check": {"cold": {"seconds": 72.56}}}
```

## Prerequisites

| Item | Value |
|---|---|
| pixi | Install it from https://pixi.sh. `check.py` runs in the environment `pora` (Python 3.11). |
| Environments | `pora`, `newton`, `ros` and `pai` of `pixi.toml`. `pai` is `newton` plus `pyarrow` and `scikit-image`. Every environment sets `PYTHONNOUSERSITE=1`. |
| Install | `pixi install --frozen -e newton` once for each environment (needs internet). `check.py run` installs a missing one on first use. |
| Data folder | `$IMV_DATA/physical_ai/` (default `~/imv_data/physical_ai/`) for downloads |
| Local copy of the NVIDIA pages | Optional. Only `check.py cite` and `check.py copycheck` read `$IMV_SOURCES/physical_ai/` (default `~/imv_sources/physical_ai/`). |
| Working directory | The repository root |

## Quickstart

```bash
pixi run --frozen -e pora python physical_ai/check.py status
pixi run --frozen -e pora python physical_ai/check.py run --lesson 00
pixi run --frozen -e pora python physical_ai/check.py show 00 drift
```

Work order for one lesson:

1. Read the lesson `README.md` and the NVIDIA page sections that it names.
2. Fill in `exercise.py`.
3. Run `check.py run --lesson NN` until the status is `DONE`.
4. Run `run.py --target exercise` and compare your figures with ours.
5. Answer the teach-back questions without notes.

## API/Interface

### `course.py` (standard library only; every lesson environment imports it)

| Name | Signature | Contract |
|---|---|---|
| `ROOT`, `REPO`, `MIRROR` | paths | `physical_ai/`, the repository root, the private copy |
| `load` | `load(lesson, target=None) -> module` | `exercise.py` or `solution.py` of a lesson (number, folder name or path). Any lesson may load another: `load("05", "solution")`. |
| `sibling` | `sibling(lesson, name) -> module` | Another module of the same lesson, for example `helpers` |
| `target_name` | `target_name(target=None) -> str` | The argument, else `PAI_TARGET`, else `"solution"` |
| `lessons`, `lesson_dir`, `lesson_number` | `lessons(only=None)`, `lesson_dir(x)`, `lesson_number(x)` | Lesson folders and numbers |
| `lesson_meta`, `refs` | `lesson_meta(lesson) -> dict`, `refs(lesson) -> list` | `lesson.toml` with defaults, the entries of `refs.toml` |
| `figures_dir` | `figures_dir(lesson, quick=False, target=None) -> Path` | `figures/`, `figures/quick/`, `.../exercise/` (the last two are git-ignored) |
| `run_parser` | `run_parser(doc, gpu=False) -> ArgumentParser` | The options `--target`, `--quick`, `--gpu` of `run.py` |
| `write_results` | `write_results(lesson, results, sources, *, target, quick, gpu, device, versions) -> Path` | `results.json` or `results_gpu.json` with `meta` and `sources` |
| `lookup` | `lookup(results, "a.b.0") -> value` | A value at a dotted key |
| `versions` | `versions(*dists) -> dict` | Installed versions, `None` for a missing one |
| `data_root`, `data_dir` | `data_dir(lesson=None) -> Path` | `$IMV_DATA/physical_ai/[lessonNN/]` |
| `strict` | `strict() -> bool` | `PAI_STRICT=1` |
| `seed` | `seed(text) -> int` | CRC-32 of a text: the seed of the `rng` fixture |
| `have_private`, `page_path`, `page_url`, `page_entry` | `page_url(path, page) -> str` | The private copy; the public URL from `manifest.json`, else from the URL pattern |
| `cuda_devices`, `have_gpu` | `have_gpu(min_cc=(8, 0)) -> bool` | Visible CUDA devices from `nvidia-smi`; `CUDA_VISIBLE_DEVICES=""` hides them |
| `interpreter` | `interpreter(env, *, install=False, nested=False) -> list or None` | The command that starts Python in an environment |
| `child_env`, `run_python`, `run_json` | `run_json(env, code, *, gpu=False, ...) -> object` | A child process with `PYTHONNOUSERSITE=1`; without `gpu=True` it sees no GPU |
| `forbidden_uses` | `forbidden_uses(file, function, names) -> list` | Uses of forbidden modules in a function and in the functions that it calls |

### `conftest.py`

| Fixture or hook | Effect |
|---|---|
| `mod` | The module under test of the lesson that holds the test file |
| `lesson` | The lesson folder |
| `rng` | `numpy.random.default_rng(course.seed(test name))` |
| Report `OPEN` | A `NotImplementedError` in a test or a fixture becomes a skip with the reason `OPEN: ...` |
| Strict mode | A missing resource fails the test. Any other skip fails too. |

### `check.py`

| Command | Effect |
|---|---|
| `status [--lesson NN]` | Lists the open functions of each `exercise.py` |
| `run [--lesson NN] [--solution] [--strict] [--gpu] [--quick] [-k EXPR] [--json FILE]` | Runs the tests of each lesson in its environment. Without `--lesson` it writes `STATUS.md` or `STATUS_solution.md`. |
| `show NN [function]` | Prints our solution of a lesson or of one function |
| `figures [--lesson NN] [--target T] [--quick] [--gpu]` | Runs `run.py`, lists the new files and checks `results.json` |
| `cite [--lesson NN] [--strict]` | Each `refs.toml` page exists, each fact occurs on it, each section is a heading, the README gives the URL |
| `copycheck [--lesson NN] [--words 12] [--chars 50] [FILE ...]` | Shared runs of words and equal code lines with the private copy |
| `audit [--lesson NN]` | `lesson.toml`, `results.json`, the keys that the README names, links, notebook state, meta labels |
| `fetch [--lesson NN]` | Runs `fetch.py` of each lesson |
| `env [--envs a,b]` | The versions in each lesson environment and the CUDA devices |

| Status | Meaning |
|---|---|
| `OPEN` | One or more tests stop at `NotImplementedError` |
| `FAIL` | No test is open, and one or more tests fail, or a task uses a forbidden name |
| `DONE` | All tests pass |

## Verification

| Check | Command | Result |
|---|---|---|
| Frame tests | `pixi run --frozen -e pora python -m pytest -q physical_ai/tests` | 23 passed (2026-12-23) |
| Lesson 00 | `pixi run --frozen -e pora python physical_ai/check.py run --solution --strict --lesson 00` | `DONE`, 22 tests on the CPU and 2 on the GPU; see [`lesson00_setup/README.md`](lesson00_setup/README.md) |
| Copy-check threshold | `check.py copycheck --words 12` over the READMEs of the other course parts, which copy no NVIDIA text | No finding (2026-11-30). Shorter runs find names, joint lists and zero vectors. |
| Slurm, CPU | `sbatch --export=ALL,LESSONS="00" slurms/physical_ai.sh` | Job 26040868: status 0 |
| Slurm, GPU | `sbatch --export=ALL,LESSONS="00" slurms/physical_ai_gpu.sh` | Job 26040905: status 0; Warp lists `cpu` and `cuda:0` |
