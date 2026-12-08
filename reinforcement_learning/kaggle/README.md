# Kaggle Notebooks of the RL Laboratory

## Overview

This folder makes the experiments of `reinforcement_learning/` reproducible on Kaggle.
Each notebook carries its code in `%%writefile` cells. It needs no clone of this repository.
At its end, each notebook compares its numbers with the numbers of the repository.

Think of a model kit. The box holds each part and the plan.
One part belongs to another maker, thus the box cannot hold it.
The plan tells you where to get that part and how to check it.

| Experiment | Code | Notebook | Kaggle slug | Accelerator | Default run time | Proof |
|---|---|---|---|---|---|---|
| Offline RL on a maze: FQI and CQL, 175 runs, 5 seeds ([lesson](../offline_rl/README.md)) | Ours, a port | `offline_rl_fqi_cql_gridworld.ipynb` | `KAGGLE_USER/offline-rl-fqi-cql-gridworld` | None | 338 s with 4 processes. The default mode is `full`. | `proof/offline_rl_full_amd.json` |
| PPO clip sweep on the SO-100 arm ([lesson](../experiments/README.md), section 13) | Ours, course code at run time | `ppo_so100_clip_and_kl_lab.ipynb`, grid `clip_2m` | `KAGGLE_USER/ppo-so100-clip-and-kl-lab` | None | 413 s with 4 processes for all 6 grids in the mode `quick` | `proof/ppo_quick_amd.json`, `proof/ppo_full_amd.json` |
| Ablation with a fixed learning rate (section 13) | Ours, course code at run time | The same notebook, grid `clip_fixedlr` | The same | None | In the `quick` run | The same |
| PPO with a KL stop, and matched KL targets (main document, stage 3) | Ours, course code at run time | The same notebook, 4 grids | The same | None | In the `quick` run | The same |
| 61 tests: the agent against the PPO paper, the variant, the launcher | Ours, course code at run time | The same notebook, step 4 | The same | None | 25 s | `61 passed` in each proof |
| DQN grid on CartPole (lesson 6 of the launcher) | Ours, course code at run time | The same notebook, step 5 | The same | None | 25 s | It runs. The repository has no result file for it. |
| SAC of exercise 4, 4 update rounds | Course script, completed with our lines | The same notebook, step 6 | The same | None | 38 s | It runs. The repository has no result file for it. |

`KAGGLE_USER` is the name of your Kaggle account. The run times of the last three rows are from the proof `ppo_quick_amd.json`.

These items have no notebook:

| Item | Code | Reason |
|---|---|---|
| Exercise 1: policy iteration and value iteration | Course base | Its 7 blocks are open in the repository. They raise `NotImplementedError`. No result exists. |
| Full single runs of `scripts/train_dqn.py`, `train_ppo.py`, `train_sac.py` | Course base | The repository has no result file for a single run. The PPO notebook trains the same agents through the launcher. |
| `offline_rl/offline_rl_tutorial.ipynb` | Colab copy without a license | Third-party material. The notebook of this folder runs our port. |
| PPO clip grid of 400 iterations | Ours | The grid `clip_2m` has the same seeds. Its first 400 iterations repeat this grid. |
| Comparison with Stable-Baselines3 over 5 seeds | None | The main document gives it as a task for the reader. No script and no result exist. |
| Trained weights of the clip sweep | Ours | No notebook needs weights: each one trains from zero. See the section Models. |

## Core Architecture

```mermaid
flowchart LR
    R["Files of the repository<br/>(ours, Apache-2.0)"] --> B["build_notebooks.py"]
    B --> N["Notebook<br/>%%writefile cells,<br/>no stored output"]
    N --> W["lesson_src/<br/>our files"]
    C["Course repository<br/>one fixed commit,<br/>no license"] -->|download at run time| L
    W --> L["Laboratory folder<br/>in the temporary folder"]
    F["course_fills.json<br/>our lines"] --> L
    L --> T["Tests, grids,<br/>reports"]
    T --> K["compare_results.py<br/>against the numbers<br/>of the repository"]
    K --> O["results/<br/>summary JSON, figures,<br/>progress files"]
```

The offline RL notebook uses only the top row: all its code is ours.
The PPO notebook needs the exercises, the environment and the arm model of the course.
Those files have no license, thus a public notebook cannot carry them. It gets them in three steps:

| Step | What happens | Function in `course_fill.py` |
|---|---|---|
| 1 | Download the course repository at commit `2e089e9`. Keep its RL folder. | `fetch_course` |
| 2 | Complete 3 exercise files. Each entry of `course_fills.json` replaces some lines with our lines. | `apply_fills` |
| 3 | Check two SHA-256 values for each file: the downloaded file and the completed file. | `fill_file` |

`course_fills.json` holds 69 lines of ours in 25 replacements. It holds no comment line of the course.
A test compares the syntax trees: each completed file is the same program as the file of this repository.
The laboratory folder is outside the output folder of the notebook. Thus the output on Kaggle holds no course file.

## Prerequisites

| Need | Value |
|---|---|
| Build, tests and headless runs | The pixi default environment of this repository |
| Push to Kaggle | The pixi environment `publish` with the Kaggle command line tool, and your Kaggle token |
| Internet in the notebook | Only the PPO notebook: it downloads the course repository. It installs `mujoco` 3.5.0 and `gymnasium` 1.2.3 when they are missing. |
| Machine | 4 CPU cores are sufficient. No GPU: one MuJoCo step and one policy call for each step run on one core. |

## Quickstart

1. Build the notebooks and check them.

   ```bash
   # Run from the repository root.
   pixi run --frozen python reinforcement_learning/kaggle/build_notebooks.py
   pixi run --frozen python reinforcement_learning/kaggle/build_notebooks.py --check
   ```

2. Run the tests.

   ```bash
   # Run from the repository root.
   pixi run --frozen python -m pytest -q reinforcement_learning/kaggle/tests
   ```

3. Run one notebook headless on a cluster node, in an empty folder.

   ```bash
   # Run from the repository root.
   tools/submit.sh slurms/kaggle_rl.sh
   NOTEBOOK=ppo_so100_clip_and_kl_lab MODE=quick tools/submit.sh slurms/kaggle_rl.sh
   NOTEBOOK=ppo_so100_clip_and_kl_lab MODE=full GRIDS=all tools/submit.sh --cpus-per-task=40 slurms/kaggle_rl.sh
   ```

4. Make one Kaggle kernel folder for each notebook.

   ```bash
   # Run from the repository root.
   pixi run --frozen python reinforcement_learning/kaggle/build_notebooks.py --stage "$IMV_DATA/kaggle_staging" --user KAGGLE_USER
   ```

5. Push one folder. Kaggle then runs the notebook in its default mode.

   ```bash
   # Run from the repository root.
   pixi run --frozen -e publish kaggle kernels push -p "$IMV_DATA/kaggle_staging/offline-rl-fqi-cql-gridworld"
   pixi run --frozen -e publish kaggle kernels status KAGGLE_USER/offline-rl-fqi-cql-gridworld
   ```

For the `full` mode on Kaggle, open the notebook there and change `MODE` in the first code cell.

## API/Interface

| File | Content |
|---|---|
| `build_notebooks.py` | Builds both notebooks. `--check`, `--markdown DIR`, `--stage DIR --user NAME`. |
| `course_fill.py`, `course_fills.json` | Download the course code and complete 3 exercise files. |
| `grid_pool.py` | Runs the experiments of one or more launcher grids with several processes. |
| `compare_results.py` | Compares result files, progress files and tables with the repository. |
| `reference/ppo_so100_runs.json` | The first 20 rows and one hash for each column of the 48 PPO runs of the repository. |
| `collect_proof.py` | Writes the proof record of one headless run. |
| `stage_model.py`, `model_card.md` | Make the model folder of the 9 policies of the clip sweep. |
| `proof/` | The proof records of 2026-12-08. |
| `tests/test_kaggle_notebooks.py` | 27 tests. |

A notebook reads these variables of the environment. Without them it uses the values of its first code cell.

| Variable | Notebook | Values | Default |
|---|---|---|---|
| `RL_KAGGLE_MODE` | Both | `full`, `quick` | Offline RL: `full`. PPO: `quick`. |
| `RL_KAGGLE_WORKERS` | Both | Number of processes | The number of cores. Offline RL: 8 at most. |
| `RL_KAGGLE_GRIDS` | PPO | `all`, or grid names with commas | `quick`: `all`. `full`: `clip_2m`. |
| `RL_KAGGLE_COURSE` | PPO | Folder with a copy of the course RL folder | Not set: download |

| Mode of the PPO notebook | Seeds | Iterations | Runs |
|---|---|---|---|
| `quick` | 0 | 16 | 13 |
| `full`, grid `clip_2m` | 0, 10, 20 | 1000 | 9 |
| `full`, each of the 5 other grids | 0, 10, 20 | 489 | 3 to 12, 30 in total |

Each notebook writes its results to `results/`:

| File | Notebook | Content |
|---|---|---|
| `offline_rl_results.json` | Offline RL | One row for each run, in the form of the repository file |
| `offline_rl_kaggle_summary.json` | Offline RL | Mode, machine, tests, run time, comparison |
| `ppo_so100_kaggle_summary.json` | PPO | Mode, machine, tests, tables, comparison of each run |
| `runs/*/*/progress.txt` | PPO | One row for each iteration of each run |
| `figures/` | PPO | The curves, the summary tables and the KL report |

## Verification

All runs are from 2026-12-08, headless with `jupyter nbconvert --execute` in an empty folder.
Packages: Python 3.12.14, PyTorch 2.14.0, NumPy 2.4.2, MuJoCo 3.5.0, Gymnasium 1.2.3.
The two rows with Kaggle-like packages use Python 3.13.18, PyTorch 2.15.0 for the CPU and NumPy 2.1.3.
That environment had no MuJoCo and no Gymnasium: the notebook installed them.

| Check | Machine | Result | Record |
|---|---|---|---|
| Tests of this folder | Login node | 27 passed | `pytest -q reinforcement_learning/kaggle/tests` |
| `build_notebooks.py --check` | Login node | Exit 0 | No stored output in a notebook |
| Offline RL, `full` | AMD EPYC 7402, 24 processes | 16 code cells, 0 errors, 74 s. 175 of 175 runs equal: 3650 of 3650 numbers. | Slurm 26172248, `proof/offline_rl_full_amd.json` |
| Offline RL, `full` | Intel Xeon E5-2640 v4, 24 processes | 108 s. 167 of 175 runs have the same return. 2930 of 3650 numbers are equal. | Slurm 26172176, `proof/offline_rl_full_intel.json` |
| Offline RL, `full`, Kaggle-like packages | Intel Xeon E5-2640 v4, 4 processes | 16 code cells, 0 errors, 338 s. 167 of 175 runs have the same return. | Slurm 26172263, `proof/offline_rl_full_4_processes.json` |
| Offline RL, `quick`, 8 runs | Intel Xeon E5-2640 v4, 4 processes | 16 code cells, 0 errors, 55 s. 8 of 8 runs have the same return. | Slurm 26172488, `proof/offline_rl_quick.json` |
| PPO, `quick` | AMD EPYC 7402, 24 processes | 36 code cells, 0 errors, 169 s. 61 tests passed. 13 of 13 runs equal the repository rows 1 to 16. | Slurm 26172249, `proof/ppo_quick_amd.json` |
| PPO, `quick`, Kaggle-like packages | Intel Xeon E5-2640 v4, 4 processes | 36 code cells, 0 errors, 413 s. 61 tests passed. The runs drift from the repository rows after row 0 to 2. | Slurm 26172264, `proof/ppo_quick_4_processes.json` |
| PPO, `full`, all 6 grids | AMD EPYC 7402, 40 processes | 36 code cells, 0 errors, 3229 s. 39 of 39 runs equal the repository runs in each row. The 3 tables are equal: 232 of 232 numbers. | Slurm 26172209, `proof/ppo_full_amd.json` |
| Leak scan of the staged folders | Login node | 0 findings of `public_export.scan` | See the note below |
| Kaggle | None | No push and no run from here. The kernel folders are ready. | None |

Note on the leak scan: one carried test file holds the example path `/data/example/logs`. It is no path of a machine.

Note on the `full` run of the PPO notebook: it started before two last changes of the notebook.
The changes are the run-time text of the first cell and two version numbers in the install cell.
The install cell installs only a missing package, and no package was missing in that run.
The two `quick` proofs used the final notebook.

The 3 tables are the two summary files of `experiments/figures/` and `algorithms/figures/kl_brakes.json`.

What repeats exactly:

| Numbers | Same CPU type as the repository runs (AMD EPYC) | Another CPU type |
|---|---|---|
| Offline RL, 3650 numbers of 175 runs | Equal in each digit. The repository file is from an EPYC 9554 node, the proof from an EPYC 7402 node. | Intel: 80 % equal. 8 of 175 runs get another return. 2 of 35 settings get another mean return. |
| Offline RL, Q-value errors of diverged FQI runs | Equal | Not comparable: one run differs by 992,508. |
| PPO rows of `progress.txt`, 6 digits | Equal in each digit: all 39 runs of the 6 grids, 1000 or 489 rows each | Row 1 is near. Then the runs drift ([lesson](../experiments/README.md), section 10). |
| Means over 3 seeds | Equal | Compare with the seed spread of the tables. |
| Run times | Not equal | Not equal |

No run on Kaggle exists yet, and Kaggle does not promise a CPU type.
Thus expect the right column on Kaggle until a run there shows the left column.

## Models

The grid `clip_2m` gives 9 checkpoints: 3 clip ranges and 3 seeds.
`stage_model.py` makes one model folder from them for a release on Hugging Face. It uploads nothing.

```bash
# Run from the repository root. LAB is a laboratory folder that course_fill.py made.
pixi run --frozen python reinforcement_learning/kaggle/stage_model.py LAB reinforcement_learning/logs/experiments "$IMV_DATA/hf_staging/so100-reach-ppo-clip-sweep"
```

| Item | Fact |
|---|---|
| Content | For each clip range and seed: `model.pt` of 1.3 MB and `progress.txt`. 13 MB in total. |
| Model card | `model_card.md`. The script copies it to `README.md` of the model folder. |
| Loader | The card loads a policy with PyTorch only. No course file is necessary. |
| Proof of the loader | `load_check.json`: 1000 random observations for each checkpoint, largest difference 0 against the agent class of the training. |
| Limit | A policy needs the course environment to run. The model folder holds no environment and no arm model. |

## License

| Item | Rule |
|---|---|
| Code in the notebooks | Apache-2.0. Each notebook says so in its first cell. |
| Files that a notebook carries | Only files of this repository. A test reads the list of course files in `NOTICE` and fails for each of them. |
| Course code | Not in a notebook, not in its output. The PPO notebook downloads it at run time. |
| Offline RL lesson | Our port of a Colab exercise. The Colab states no license. Parts of the maze code come from `justinjfu/diagnosing_qlearning` (MIT). The notebook holds the MIT notice. |
