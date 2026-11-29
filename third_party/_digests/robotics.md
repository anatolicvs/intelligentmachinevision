# robotics

## Overview

Plain words: this repository is a robotics textbook that you can run.
Each book section is one Jupyter notebook. You read the text, then you run the code below it.
Most code uses `gtsam` (factor graphs) and the helper package `gtbook`.

`robotics` is the source of the book "Introduction to Robotics and Perception" (draft).
Frank Dellaert and Seth Hutchinson are the authors (`myst.yml:9-11`).
Each of six robot chapters has the same section order: state, actions, sensing, perception, planning, learning.
Chapters 2 and 3 name section 5 "decision theory" and "decision" (`S25`, `S35`).

| Item | Value | Source |
|---|---|---|
| Upstream | <https://github.com/gtbook/robotics>. CI publishes the book to `www.roboticsbook.org`. | `myst.yml:12`, `.github/workflows/book.yml:93` |
| Checkout | `bf65a5d`, 2026-11-18 | `git -C third_party/robotics log -1` |
| Pin | `7b786c5`, 2026-10-30. The checkout is two commits ahead of the pin. | `git ls-tree HEAD third_party/robotics` |
| License | BSD 3-Clause for code. The prose has no redistribution license. | `LICENSE`, `README.md:5-7` |
| Notebooks | 61 tracked: 43 code notebooks and 18 no-code notebooks. 53 are in the book. | `git ls-files '*.ipynb'`, `_toc.yml`, job 26013600 |
| Digest date | 2026-11-28. This date is also the date of all runs below. | this file |

What runs in this repository, and what does not:

| Part | Status on 2026-11-28 | Evidence |
|---|---|---|
| All 43 code notebooks, CPU only | They pass on Maxwell `maxcpu` nodes, in two runs. | Slurm jobs 26013600 and 26013688, [`slurms/gtbook_notebooks.sh`](../../slurms/gtbook_notebooks.sh) |
| 40 code notebooks without network | They pass in a network namespace that has only the loopback interface. | same jobs, stage `offline` |
| `S53`, `S54`, `S76` | They pass when GitHub, `download.pytorch.org` and Zenodo answer. | same jobs, stage `online` |
| 34 applets | Not tested. They need a browser. | none |
| Book build with `jupyter-book` | Not tested. The venv has no `jupyter-book`. | none |
| `S76` training branch (`use_pretrained = False`) | Not tested. | `S76` cell 57 |
| GPU run | Not tested. The venv has the CPU build of torch. | `runs/26013600/packages.txt` |
| The repo labs of the cross-link table | Not run in this check. The check ran the book notebooks only. | none |

## Terms

| Term | Meaning |
|---|---|
| Notebook | One `.ipynb` file. The checkout tracks 61. |
| Code notebook | A notebook with one or more code cells. |
| No-code notebook | A notebook with text only. The runner reports `no_code`. |
| Runner | `scripts/run_notebooks.py` (upstream). It runs each notebook in a fresh kernel. |
| Executed copy | The notebook copy with new outputs. The runner writes it to the run directory. |
| Venv | The uv environment `/data/dust/group/it/crystalsfirst/aytac/gtbook/venv`. |
| Stage | A notebook group of the Slurm job: `core`, `offline`, `online` or `custom`. |
| Run directory | `/data/dust/group/it/crystalsfirst/aytac/gtbook/runs/` plus the Slurm job id. |
| Checkout | The commit in `third_party/robotics`: `bf65a5d`. |
| Pin | The commit that the superproject records: `7b786c5`. |
| Applet | A standalone HTML laboratory in `applets/`. |
| Cell N | Cell number N of a notebook, counted from 1 over all cells. |
| `gtbook/...` | A file of the installed `gtbook` package, in `lib/python3.13/site-packages/` of the venv. |

## Core Architecture

```mermaid
flowchart TB
    NB["S*.ipynb notebooks (61)"]
    subgraph UP["Upstream path: conda (not used on Maxwell)"]
        ENV[environment.yml: conda env gtbook] --> JB[jupyter-book build]
        TOC[_toc.yml + _config.yml] --> JB
        JB --> HTML[_build/html]
        APP["applets/*.html (34)"] --> HTML
        HTML --> WEB[www.roboticsbook.org]
    end
    subgraph HERE["Path in this repository: uv + Slurm (verified)"]
        VENV["uv venv, Python 3.13.18<br/>gtbook 0.0.41, gtsam 4.3.0, CPU torch"] --> JOB[slurms/gtbook_notebooks.sh]
        JOB --> RUN[scripts/run_notebooks.py]
        RUN --> CORE["stage core: 4 notebooks"]
        RUN --> OFF["stage offline: 58 notebooks, no network"]
        RUN --> ON["stage online: S53, S54, S76"]
        CORE --> OUT["run directory: executed copies,<br/>summary.json, report.tsv"]
        OFF --> OUT
        ON --> OUT
    end
    NB --> JB
    NB --> RUN
    subgraph CH["One robot chapter Sx0 to Sx7"]
        direction LR
        S1[x1 state] --> S2[x2 actions] --> S3[x3 sensing] --> S4[x4 perception] --> S5[x5 planning] --> S6[x6 learning]
    end
```

| Directory | Role |
|---|---|
| repo root | All book notebooks `S00` to `S77`, `intro.ipynb`, `_toc.yml`, `_config.yml`, `myst.yml`, `environment.yml`. |
| `applets/` | 34 standalone HTML laboratories, `index.html` and `README.md`. They run offline in a browser. |
| `scripts/` | `run_notebooks.py` (batch run), `notebooks.mk` (make targets with `conda run`), `s76_ci.py`, applet build files. |
| `tests/` | Tests for the S76 CI helper. |
| `stonehenge/` | NeRF image dataset and `training_rays-100-4.npz` for section 7.6. |
| `Figures0/` to `Figures7/`, `Art/` | Figures and chapter art. `S63` reads three LIDAR scans from `Figures6/lidar/`. |
| `old_intro/` | 6 earlier introduction notebooks. They are not in `_toc.yml`. |
| `.github/workflows/book.yml` | CI: build the conda env, run S76, build the book, deploy. |

## Key Facts

Most code notebooks start with `%pip install -U -q gtbook`. "none" means the notebook has no code cells.
The last column gives the result and the run time of Slurm job 26013600.
`online` marks the three notebooks that download data.

| Chapter | Notebook path | Topic | Libraries used | Job 26013600 |
|---|---|---|---|---|
| Front | `intro.ipynb` | Title page, acknowledgements | gtbook | pass, 0.7 s |
| Front | `S00_preface.ipynb` | Preface | none | no code |
| 1 Introduction | `S10_introduction.ipynb` | Chapter introduction | none | no code |
| 1 Introduction | `S11_models.ipynb` | Models: state, actions, sensors | none | no code |
| 1 Introduction | `S12_reasoning.ipynb` | Reasoning: perception, planning, learning | none | no code |
| 1 Introduction | `S13_math.ipynb` | Probability, linear algebra, optimization | none | no code |
| 2 Trash sorting robot | `S20_sorter_intro.ipynb` | Chapter introduction | none | no code |
| 2 Trash sorting robot | `S21_sorter_state.ipynb` | Discrete priors, PMF, sampling | gtsam, gtbook, numpy, plotly | pass, 5.0 s |
| 2 Trash sorting robot | `S22_sorter_actions.ipynb` | Action costs, expectation | gtsam, gtbook, numpy, pandas, plotly | pass, 1.4 s |
| 2 Trash sorting robot | `S23_sorter_sensing.ipynb` | Binary, multi-valued and Gaussian sensor models | gtsam, gtbook, numpy, plotly, ipywidgets | pass, 4.7 s |
| 2 Trash sorting robot | `S24_sorter_perception.ipynb` | Maximum likelihood, Bayes theorem, MAP | gtsam, gtbook, numpy, pandas, plotly, ipywidgets | pass, 6.3 s |
| 2 Trash sorting robot | `S25_sorter_decision_theory.ipynb` | Minimum expected cost decisions | gtsam, gtbook, numpy, pandas, plotly | pass, 1.3 s |
| 2 Trash sorting robot | `S26_sorter_learning.ipynb` | Estimate a PMF, fit a Gaussian | gtsam, gtbook, numpy, pandas, plotly | pass, 4.8 s |
| 2 Trash sorting robot | `S27_sorter_summary.ipynb` | Summary, history | none | no code |
| 3 Robot vacuum cleaner | `S30_vacuum_intro.ipynb` | Chapter introduction | none | no code |
| 3 Robot vacuum cleaner | `S31_vacuum_state.ipynb` | Discrete state space | gtsam, gtbook | pass, 1.0 s |
| 3 Robot vacuum cleaner | `S32_vacuum_actions.ipynb` | Controlled Markov chains, Bayes nets | gtsam, gtbook | pass, 1.1 s |
| 3 Robot vacuum cleaner | `S33_vacuum_sensing.ipynb` | Dynamic Bayes nets, ancestral sampling | gtsam, gtbook | pass, 0.9 s |
| 3 Robot vacuum cleaner | `S34_vacuum_perception.ipynb` | HMM, factor graphs, max-product, sum-product | gtsam, gtbook, numpy, pandas, plotly | pass, 1.3 s |
| 3 Robot vacuum cleaner | `S35_vacuum_decision.ipynb` | Markov decision processes, value function | gtsam, gtbook, numpy, pandas | pass, 1.2 s |
| 3 Robot vacuum cleaner | `S36_vacuum_RL.ipynb` | Policy iteration, model-based RL, model-free RL (Q-learning) | gtsam, gtbook, numpy | pass, 1.0 s |
| 3 Robot vacuum cleaner | `S37_vacuum_summary.ipynb` | Summary, history | none | no code |
| 4 Warehouse robots in 2D | `S40_logistics_intro.ipynb` | Chapter introduction | none | no code |
| 4 Warehouse robots in 2D | `S41_logistics_state.ipynb` | Continuous state, Gaussian densities, finite elements, samples | gtsam, gtbook, numpy, plotly | pass, 4.5 s |
| 4 Warehouse robots in 2D | `S42_logistics_actions.ipynb` | Omni-wheel kinematics, Jacobian, Gaussian motion model | gtsam, gtbook, numpy, matplotlib | pass, 1.3 s |
| 4 Warehouse robots in 2D | `S43_logistics_sensing.ipynb` | Proximity, range and GPS-like sensors | gtsam, gtbook, numpy, plotly | pass, 4.7 s |
| 4 Warehouse robots in 2D | `S44_logistics_perception.ipynb` | Bayes filter, Markov and Monte Carlo localization, Kalman filter | gtsam, gtbook, numpy, plotly | pass, 23.6 s |
| 4 Warehouse robots in 2D | `S45_logistics_planning.ipynb` | Value iteration in 2D, POMDP | gtbook, numpy, plotly | pass, 5.7 s |
| 4 Warehouse robots in 2D | `S46_logistics_learning.ipynb` | System identification, linear regression, EM | numpy, plotly | pass, 4.1 s |
| 4 Warehouse robots in 2D | `S47_logistics_summary.ipynb` | Summary, history | none | no code |
| 5 Differential-drive robot | `S50_diffdrive_intro.ipynb` | Chapter introduction | none | no code |
| 5 Differential-drive robot | `S51_diffdrive_state.ipynb` | SE(2) pose state, densities over pose | gtsam, gtbook | pass, 0.9 s |
| 5 Differential-drive robot | `S52_diffdrive_actions.ipynb` | Wheel speed to body velocity kinematics | gtsam | pass, 0.8 s |
| 5 Differential-drive robot | `S53_diffdrive_sensing.ipynb` | Pinhole camera, calibration, stereo | gtsam, gtbook, numpy, plotly | pass, 9.0 s, `online` |
| 5 Differential-drive robot | `S54_diffdrive_perception.ipynb` | Convolution, edges, CNN, LeNet-5, segmentation, depth | torch, torchvision, PIL, numpy, matplotlib, gtbook | pass, 43.1 s, `online` |
| 5 Differential-drive robot | `S55_diffdrive_planning.ipynb` | Configuration space, value iteration, potential fields, PRM, RRT | gtsam, numpy, plotly | pass, 5.7 s |
| 5 Differential-drive robot | `S56_diffdrive_learning.ipynb` | Supervised learning, SGD, transformers | torch, pandas, plotly | pass, 19.0 s |
| 5 Differential-drive robot | `S57_diffdrive_summary.ipynb` | Summary, history | none | no code |
| 6 Autonomous vehicles | `S60_driving_intro.ipynb` | Chapter introduction | none | no code |
| 6 Autonomous vehicles | `S61_driving_state.ipynb` | SO(2), SE(2), Lie groups | gtsam | pass, 0.8 s |
| 6 Autonomous vehicles | `S62_driving_actions.ipynb` | Car kinematics | none | no code |
| 6 Autonomous vehicles | `S63_driving_sensing.ipynb` | LIDAR model, real scans, 3D maps | gtsam, gtbook, numpy, plotly | pass, 22.6 s |
| 6 Autonomous vehicles | `S64_driving_perception.ipynb` | ICP, PoseSLAM, SLAM with landmarks | gtsam, gtbook, numpy, plotly, matplotlib | pass, 4.3 s |
| 6 Autonomous vehicles | `S65_driving_planning.ipynb` | Motion primitives, polynomial trajectories, splines | gtbook (pip only) | pass, 0.7 s |
| 6 Autonomous vehicles | `S66_driving_DRL.ipynb` | Deep Q-learning, policy gradient | plotly | pass, 1.0 s |
| 6 Autonomous vehicles | `S67_driving_summary.ipynb` | Summary, history | none | no code |
| 7 Autonomous drones in 3D | `S70_drone_intro.ipynb` | Chapter introduction | none | no code |
| 7 Autonomous drones in 3D | `S71_drone_state.ipynb` | SO(3), SE(3), velocity | gtsam | pass, 0.8 s |
| 7 Autonomous drones in 3D | `S72_drone_actions.ipynb` | Multi-rotor dynamics, forward integration | gtsam, gtbook, numpy, plotly | pass, 12.2 s |
| 7 Autonomous drones in 3D | `S73_drone_sensing.ipynb` | IMU, cameras, stereo projection | gtsam, gtbook, numpy, plotly | pass, 7.7 s |
| 7 Autonomous drones in 3D | `S74_drone_perception.ipynb` | IMU integration, visual SLAM | gtsam, gtbook, numpy, plotly, matplotlib | pass, 5.6 s |
| 7 Autonomous drones in 3D | `S75_drone_planning.ipynb` | Trajectory optimization with factor graphs, cost maps | gtsam, gtbook, numpy, plotly, torch | pass, 13.0 s |
| 7 Autonomous drones in 3D | `S76_drone_learning.ipynb` | NeRF, volume rendering, DVGO voxel grid | torch, gtbook, numpy, pandas, plotly, matplotlib | pass, 64.9 s, `online` |
| 7 Autonomous drones in 3D | `S77_drone_summary.ipynb` | Summary, history | none | no code |
| Not in book | `notebooks.ipynb` | Jupyter Book template page | numpy, matplotlib | pass, 1.1 s |
| Not in book | `old_intro/S11_intro_state.ipynb` | Old intro: state | gtbook (pip only) | pass, 0.6 s |
| Not in book | `old_intro/S12_intro_actions.ipynb` | Old intro: actions | gtbook (pip only) | pass, 0.6 s |
| Not in book | `old_intro/S13_intro_sensing.ipynb` | Old intro: sensing | gtbook (pip only) | pass, 0.6 s |
| Not in book | `old_intro/S14_intro_perception.ipynb` | Old intro: perception | gtbook (pip only) | pass, 0.7 s |
| Not in book | `old_intro/S15_intro_decision.ipynb` | Old intro: planning | gtbook (pip only) | pass, 0.6 s |
| Not in book | `old_intro/S16_intro_learning.ipynb` | Old intro: learning | gtbook (pip only) | pass, 0.6 s |

| Item | Value | Source |
|---|---|---|
| Python | 3.13 upstream. 3.13.18 in the venv. | `environment.yml:5`, `runs/26013600/core/summary.json` |
| Python limit | `gtbook` 0.0.41 needs Python 3.13 or newer. | PyPI metadata `requires_python`, read 2026-11-28 |
| Core packages, upstream | `gtbook>=0.0.41`, `plotly>=5.24.1,<6`, `kaleido>=0.2.1,<1`, `pytorch`, `torchvision`, `timm`, `jupyter-book>=1,<2` | `environment.yml` |
| Packages in the venv | gtbook 0.0.41, gtsam 4.3.0, numpy 2.5.4, torch 2.15.0+cpu, torchvision 0.29.2+cpu, plotly 5.24.1, kaleido 0.2.1, nbclient 0.11.0, pandas 3.1.1 | `runs/26013600/packages.txt` |
| GPU need | None. `S54`, `S56` and `S76` select `cuda` only when it is available. | cell 4 of each notebook |
| Internet need | Only `S53`, `S54` and `S76` download data. | `gtbook/diffdrive.py:47-50`, `gtbook/stonehenge.py:17`, `S54` cells 40 and 48, `S76` cells 49 and 57 |
| Applets | 34: `S21`-`S26`, `S31`-`S36`, `S41`-`S46`, `S51`-`S56`, `S61`-`S64`, `S71`-`S76`. | `ls applets` |
| Sections without applet | Introductions, summaries, `S65`, `S66`. The pin has 33 applets: `S62` is new. | `git ls-tree 7b786c5 applets/` |
| Preface | `S00_preface.ipynb` is in `myst.yml:20`. It is not in `_toc.yml`. | `grep -n S00 _toc.yml myst.yml` |
| Pin and checkout | They differ in 17 files under `applets/` and `scripts/applets/`. No notebook differs. | `git diff --name-only 7b786c5 bf65a5d` |
| Supported robots | No real robot. The notebooks simulate all robots. | notebooks |

## Prerequisites

| Need | Value | Check |
|---|---|---|
| Cluster | DESY Maxwell, partition `maxcpu` | `sinfo -p maxcpu` |
| Tool | The `pixi` module. `pixi exec uv` gives `uv` 0.13.7. | `module load maxwell pixi` |
| Internet | For the install and for the stage `online`. | The nodes `max-wn151` and `max-wng018` had it on 2026-11-28. |
| Graphviz | The program `dot` on the node. `gtbook.display` draws graphs with it. | `/usr/bin/dot`, version 2.44.0 |
| Disk | About 3.5 GB in the group directory. The venv with its packages takes 2.9 GB. | `du -sh /data/dust/group/it/crystalsfirst/aytac/gtbook` |

Cluster rule: use pixi or uv only. Do not use `conda` on Maxwell.

## Quickstart

All commands of steps 1 to 7 ran on 2026-11-28.

1. Create the venv outside the repository.

```bash
source /etc/profile.d/modules.sh
module load maxwell pixi
export GTBOOK=/data/dust/group/it/crystalsfirst/aytac/gtbook
export UV_PYTHON_INSTALL_DIR=$GTBOOK/python UV_CACHE_DIR=$GTBOOK/uv_cache
mkdir -p "$GTBOOK"
pixi exec uv venv --managed-python --python 3.13 "$GTBOOK/venv"
```

2. Install the CPU build of torch first.

```bash
source /etc/profile.d/modules.sh
module load maxwell pixi
export GTBOOK=/data/dust/group/it/crystalsfirst/aytac/gtbook
export UV_PYTHON_INSTALL_DIR=$GTBOOK/python UV_CACHE_DIR=$GTBOOK/uv_cache
pixi exec uv pip install --python "$GTBOOK/venv/bin/python" --index-url https://download.pytorch.org/whl/cpu torch torchvision
```

3. Install `gtbook` and the notebook packages.

```bash
source /etc/profile.d/modules.sh
module load maxwell pixi
export GTBOOK=/data/dust/group/it/crystalsfirst/aytac/gtbook
export UV_PYTHON_INSTALL_DIR=$GTBOOK/python UV_CACHE_DIR=$GTBOOK/uv_cache
pixi exec uv pip install --python "$GTBOOK/venv/bin/python" "gtbook>=0.0.41" "plotly>=5.24.1,<6" "kaleido>=0.2.1,<1" nbclient nbformat ipykernel ipywidgets pandas matplotlib pillow timm graphviz
```

The order of steps 2 and 3 is important. `timm` depends on torch, and step 3 keeps the installed CPU build.
`gtbook/display.py:9` imports `graphviz`, but the `gtbook` package does not declare it. Thus step 3 names it.

4. Submit the job from the repository root.

```bash
cd repository root
sbatch slurms/gtbook_notebooks.sh
```

5. Read the report of a finished job.

```bash
JOB=26013600
column -t -s $'\t' /data/dust/group/it/crystalsfirst/aytac/gtbook/runs/$JOB/report.tsv
grep '^\[gtbook_notebooks\]' logs/gtbook_notebooks_$JOB.out
```

6. Run selected notebooks on an interactive node, without the queue.

```bash
cd repository root
STAGES=custom NOTEBOOKS="S36_vacuum_RL.ipynb S71_drone_state.ipynb" RUN_ID=study_s36 bash slurms/gtbook_notebooks.sh
```

7. Run the same selection through Slurm.

```bash
cd repository root
sbatch --export=ALL,STAGES=custom,NOTEBOOKS="S36_vacuum_RL.ipynb S71_drone_state.ipynb" slurms/gtbook_notebooks.sh
```

Step 7 ran as Slurm job 26013828: 2 passed in 7 s.

8. Open an executed copy to see the outputs.
   Example: `/data/dust/group/it/crystalsfirst/aytac/gtbook/runs/26013600/core/S36_vacuum_RL.ipynb`.
   For interactive work, select `/data/dust/group/it/crystalsfirst/aytac/gtbook/venv/bin/python` as the kernel.
   `jupyter kernelspec list` of the venv shows the kernel `python3`. No run tested interactive use in an editor.

Upstream method, for reference only. It needs `conda`, thus it did not run here.

```bash
cd repository root/third_party/robotics
conda env create -f environment.yml
mkdir -p build
cd build
make -f ../scripts/notebooks.mk -j6 testNotebooks.run CONDA_ENV=gtbook
```

Sources of the upstream method: `environment.yml`, `scripts/notebooks.mk` (`conda run`), `scripts/notebook-validation.md`.
Upstream has no pixi file and no uv file. It has `conda-linux-64.lock`.

## Interface

`slurms/gtbook_notebooks.sh` reads these variables. Give them with `sbatch --export=ALL,NAME=value`.

| Variable | Default | Meaning |
|---|---|---|
| `STAGES` | `core offline online` | Stages to run, in this order. |
| `NOTEBOOKS` | empty | Notebook paths relative to `third_party/robotics`, for the stage `custom`. |
| `WORKERS` | 8 | Notebooks in parallel. Each notebook has its own kernel process. |
| `TIMEOUT` | 300 | Seconds for each cell, as upstream (`_config.yml:13`). |
| `NO_NET` | 1 | 1 removes the network in the stage `offline` (`unshare -rn`). 0 keeps it. |
| `GTBOOK` | `/data/dust/group/it/crystalsfirst/aytac/gtbook` | Data directory outside the repository. |
| `VENV` | `$GTBOOK/venv` | The venv. |
| `OUT_ROOT` | `$GTBOOK/runs` | Parent of the run directories. |
| `RUN_ID` | the Slurm job id | Name of the run directory. |

| Stage | Notebooks | Network |
|---|---|---|
| `core` | `S36`, `S44`, `S55`, `S64` | present |
| `offline` | All tracked notebooks but the `online` three: 58 | removed |
| `online` | `S53`, `S54`, `S76` | present. The job first prints the HTTP status of the four hosts. |
| `custom` | The notebooks in `NOTEBOOKS` | present |

| Output | Content |
|---|---|
| `summary.json` in each stage directory | Runner report: versions, commit, status and seconds of each notebook (`scripts/run_notebooks.py:123`). |
| `*.ipynb` in each stage directory | Executed copies. |
| `*.error.txt` in each stage directory | Traceback of a failed notebook. |
| `report.tsv` | One line for each notebook: stage, status, seconds, failed cell, last error line. |
| `packages.txt` | All package versions of the venv. |
| Exit status | 0: all passed. 1: one or more failed. 2: setup error. 3: the submodule tree changed. |

The kernel working directory is `third_party/robotics` (`scripts/run_notebooks.py:70`).
The job writes nothing there. It compares `git status --porcelain --ignored` before and after the run.

## Book Section to Repo Lab

Each target path exists in this repository (checked 2026-11-28).

| Book section | Topic | Repo lab | What the lab adds |
|---|---|---|---|
| `S35`, `S36` | MDP, policy iteration, Q-learning | [`reinforcement_learning/exercises/ex1_mdp.py`](../../reinforcement_learning/exercises/ex1_mdp.py) (`PolicyIteration` line 5, `ValueIteration` line 143), [`envs/grid_world.py`](../../reinforcement_learning/envs/grid_world.py) | You write policy iteration and value iteration for Cliff Walking, 48 states. |
| `S36` | Q-learning | [`reinforcement_learning/exercises/ex2_dqn.py`](../../reinforcement_learning/exercises/ex2_dqn.py), [`pora_solutions/ch18/exercises/q_learning.py`](../../pora_solutions/ch18/exercises/q_learning.py) | A network replaces the Q table. |
| `S35` | MDP for a robot arm | [`robot_control_mdps/`](../../robot_control_mdps/README.md) | The course homework "Robot Control and MDP" with the `so101_gym` package. |
| `S24` | Bayes theorem, discrete state | [`pora_solutions/ch11/discrete_bayes.ipynb`](../../pora_solutions/ch11/discrete_bayes.ipynb) | A discrete Bayes filter over time. |
| `S44` | Bayes, particle and Kalman filters | [`pora_solutions/ch12/exercises/kalman_filter.ipynb`](../../pora_solutions/ch12/exercises/kalman_filter.ipynb), [`ch12/ekf_ukf_range_bearing.ipynb`](../../pora_solutions/ch12/ekf_ukf_range_bearing.ipynb), [`ch13/exercises/particle_filter_localization.ipynb`](../../pora_solutions/ch13/exercises/particle_filter_localization.ipynb), [`ch13/exercises/ekf_localization.ipynb`](../../pora_solutions/ch13/exercises/ekf_localization.ipynb) | Landmark localization with KF, EKF, UKF and a particle filter. |
| `S44` | Sensor fusion | [`pora_solutions/ch15/exercises/kalman_sensor_fusion.ipynb`](../../pora_solutions/ch15/exercises/kalman_sensor_fusion.ipynb) | A Kalman filter that fuses sensors. |
| `S53` | Pinhole camera, calibration | [`fundamentals/tsdf_mapping/tsdf.py`](../../fundamentals/tsdf_mapping/tsdf.py) (`project`, line 89), [`pora_solutions/ch06/exercises/camera_intrinsics.ipynb`](../../pora_solutions/ch06/exercises/camera_intrinsics.ipynb) | The projection feeds a TSDF map. The exercise calibrates a camera with a chessboard. |
| `S55` | PRM, RRT | [`third_party/pora-exercises/ch04/exercises/rrt.py`](../pora-exercises/ch04/exercises/rrt.py) (`is_free_motion` line 27, `solve` line 86), [`pora_solutions/ch04/prm_star.ipynb`](../../pora_solutions/ch04/prm_star.ipynb), [`NAVIGATION.md`](../NAVIGATION.md) line 318 | RRT with obstacle tests. PRM*. |
| `S64` | ICP, PoseSLAM | [`pora_solutions/ch14/pose_graph_slam.ipynb`](../../pora_solutions/ch14/pose_graph_slam.ipynb), [`_digests/pora/slam.md`](pora/slam.md), [`third_party/plain_slam_ros2`](../plain_slam_ros2/README.md) | Pose-graph SLAM against dead reckoning. A LiDAR SLAM package for ROS 2, with GICP loop detection. |
| `S71`, `S72` | SE(3), dynamics | [`hardware/rebot_b601_dm/kinematics_and_twin.py`](../../hardware/rebot_b601_dm/kinematics_and_twin.py) (`fk_tcp` line 126, `jacobian_6d` line 162) | SE(3) forward kinematics and a 6D Jacobian for a real arm model. |
| `S75` | Trajectory optimization, cost maps | [`perception/nvblox_lab.py`](../../perception/nvblox_lab.py) (`optimize_b601_trajectory_with_esdf`, line 408) | The cost map becomes a 3D distance field. The path is an arm trajectory. |
| `S76` | NeRF, DVGO voxel grid | [`_digests/VLSplat.md`](VLSplat.md), [`_digests/splat_analyzer.md`](splat_analyzer.md), [`third_party/VLSplat`](../VLSplat) | 3D Gaussian splats: a later scene model for new views from images. |

## How to Study with This Book in This Repository

Use one loop for each chapter. The loop follows the Feynman method: explain, do, observe, teach back.

1. Read the plain-words idea in the table below.
2. Run the notebook with step 6 or step 7 of the Quickstart.
3. Open the executed copy and look at each figure.
4. Do the repo lab of the same row.
5. Answer the teach-back question aloud, without the book.
6. Compare your answer with the named cell. A gap in your answer shows what to read again.

The ideas below are our summaries of the named cells. They do not copy the book prose.
Run times come from job 26013600.

| Chapter | Plain-words idea | Run | Repo lab that extends it | Teach-back question |
|---|---|---|---|---|
| 2 Trash sorting robot | A sensor reading changes what the robot believes about the item. Multiply the old belief by the likelihood of the reading, then normalize. Source: `S24` cells 15, 52, 53. | `S24_sorter_perception.ipynb`, 6.3 s | `pora_solutions/ch11/discrete_bayes.ipynb` | Why is a likelihood not a probability distribution over the state? Check: `S24` cell 15. |
| 3 Robot vacuum cleaner | A room has a value: the discounted reward that the robot expects from there. Q-learning learns these values from tried moves alone. Source: `S35` cells 24, 47; `S36` cells 49, 51. | `S36_vacuum_RL.ipynb`, 3.0 s | `reinforcement_learning/exercises/ex1_mdp.py`, then `ex2_dqn.py` | Policy iteration needs the transition model. Which line of `S36` cell 51 replaces the model? |
| 4 Warehouse robots | The robot repeats two steps. It predicts with the motion model. Then it corrects with the measurement. A grid, samples or a Gaussian hold the belief. Source: `S44` cells 12, 14, 28, 64. | `S44_logistics_perception.ipynb`, 36.1 s | `pora_solutions/ch12/exercises/kalman_filter.ipynb`, `ch13/exercises/particle_filter_localization.ipynb` | Which step makes the belief wider, and which step makes it narrower? Check: `S44` cells 19 and 36. |
| 5 Differential-drive robot | Do not search the whole space. Grow a tree from the start toward random points until a branch reaches the goal. Source: `S55` cells 17, 21, 23, 25. | `S55_diffdrive_planning.ipynb`, 18.1 s | `third_party/pora-exercises/ch04/exercises/rrt.py` | The RRT of `S55` cell 25 has no obstacle test. Where do you add it? Check: `rrt.py` line 27. |
| 6 Autonomous vehicles | Analogy (ours): each relative pose measurement is a spring between two poses. A loop closure is a spring between two poses far apart in time. The optimizer finds the poses with the least total stretch. Source: `S64` cells 15, 16, 23, 28. | `S64_driving_perception.ipynb`, 13.5 s | `pora_solutions/ch14/pose_graph_slam.ipynb` | What changes when you remove the loop closure factor `Between(5, 2, ...)` in `S64` cell 28? |
| 7 Autonomous drones | Put the path points in a factor graph. Obstacle factors push points out of costly map cells. Smoothness factors keep neighbor points close. Source: `S75` cells 11, 24, 25, 33. | `S75_drone_planning.ipynb`, 13.0 s | `perception/nvblox_lab.py` line 408 | Why must the cost map be smooth before the optimizer can use it? Check: `S75` cell 16. |

Reading order for the whole book:

| Order | Sections | What they teach | Why first |
|---|---|---|---|
| 1 | 3.5, 3.6 (`S35`, `S36`) | MDP, value iteration, policy iteration, Q-learning | The base for all RL work. |
| 2 | 4.4 (`S44`) | Bayes filter, particle filter, Kalman filter | The base for state estimation on a real robot. |
| 3 | 5.1 to 5.3 (`S51` to `S53`) | Differential-drive kinematics, camera model | Most low-cost mobile robots use this drive. |
| 4 | 5.5 (`S55`) | PRM and RRT path planning | Small code, clear result. |
| 5 | 6.1, 6.3, 6.4 (`S61`, `S63`, `S64`) | SE(2), LIDAR, ICP, PoseSLAM with factor graphs | The core of GTSAM. |
| 6 | 7.1 to 7.5 (`S71` to `S75`) | SE(3), drone dynamics, visual SLAM, trajectory optimization | 3D control and estimation. |
| 7 | 5.4, 5.6, 6.6, 7.6 (`S54`, `S56`, `S66`, `S76`) | CNN, SGD, deep RL theory, NeRF | The deep learning sections. |
| 8 | Chapter 2 | Probability basics | Read only if the probability basics are weak. |

| Target | Result |
|---|---|
| Slurm cluster, headless | All 43 code notebooks pass on Maxwell (jobs 26013600 and 26013688). Outside Colab, 23 notebooks set the plotly renderer to `png`. |
| Desktop browser | The `applets/*.html` laboratories and the `ipywidgets` sliders (`S23`, `S24`) need a browser. Not tested here. |
| Real robot | Not needed. The repo has no hardware code. |

## Verification

| Check | Command or source | Result on 2026-11-28 |
|---|---|---|
| First full run on Slurm | `sbatch slurms/gtbook_notebooks.sh` | Job 26013600, `maxcpu`, node `max-wn151`, 2 min 17 s, exit 0 |
| Stage `core` | job 26013600 | 4 passed, 0 failed, 38 s. `S36` 3.0 s, `S44` 36.1 s, `S55` 18.1 s, `S64` 13.5 s. |
| Stage `offline`, no network | job 26013600 | 40 passed, 18 no code, 0 failed, 29 s |
| Stage `online` | job 26013600 | 3 passed, 0 failed, 65 s. `S53` 9.0 s, `S54` 43.1 s, `S76` 64.9 s. All four hosts gave HTTP 200. |
| Total | `runs/26013600/report.tsv` | 61 notebooks: 43 code notebooks passed, 18 no code, 0 failed |
| Second full run, final script | `sbatch slurms/gtbook_notebooks.sh` | Job 26013688, node `max-wn155`, 2 min 02 s, exit 0. Stage counts as in job 26013600. The probe in the namespace gave HTTP 000. |
| Selected notebooks on Slurm | Quickstart step 7 | Job 26013828, node `max-wn156`, 7 s, exit 0: 2 passed |
| Real outputs | count block below | 474 outputs, 94 PNG images and 0 error outputs in the executed copies |
| Submodule tree | `git status --porcelain --ignored` before and after each job | No change. Log line: `submodule tree unchanged`. |
| No-network run, interactive node | `STAGES=offline RUN_ID=local_offline_probe bash slurms/gtbook_notebooks.sh` on `max-wng018` | The probe in the namespace gave HTTP 000. 40 passed, 18 no code, 98 s. |
| `S53` needs internet | runner in the same namespace, `runs/local_smoke_nonet` | `S53` fails in cell 14: `NameResolutionError` for `raw.githubusercontent.com`. |
| Selected notebooks, interactive node | Quickstart step 6 on `max-wng018` | 2 passed, 3 s |
| Linter | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py third_party/_digests/robotics.md` | 0 long |

Job 26013600 ran the script before we added the namespace probe line. This line is the only later change.
Job 26013688 ran the final script.

Count the outputs of a run:

```bash
JOB=26013600
/data/dust/group/it/crystalsfirst/aytac/gtbook/venv/bin/python - /data/dust/group/it/crystalsfirst/aytac/gtbook/runs/$JOB <<'EOF'
import json, pathlib, sys
outs = [o for stage in ("offline", "online") for p in (pathlib.Path(sys.argv[1]) / stage).rglob("*.ipynb")
        for c in json.loads(p.read_text())["cells"] if c["cell_type"] == "code" for o in c["outputs"]]
print(len(outs), "outputs,", sum("image/png" in o.get("data", {}) for o in outs), "PNG,",
      sum(o["output_type"] == "error" for o in outs), "errors")
EOF
```

What failed or needed a fix:

| Item | Finding |
|---|---|
| Notebooks | No notebook failed. |
| Audit install commands | No run used them. They install `timm` before torch and do not name `graphviz`. Steps 2 and 3 correct both points. |
| Audit download list | It named `S54` and `S76`. `S53` also downloads an image (`S53` cell 14). |
| Upstream record | Upstream validated on macOS arm64 with gtsam 4.3a2 and numpy 2.1.3 (`scripts/notebook-validation.md:13-15`). This run is Linux x86_64 with newer packages. |
| Not tested | Applets, book build, `S76` training branch, GPU run, the repo labs. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| `S53`, `S54` and `S76` depend on outside hosts. Upstream saw HTTP 504 from Zenodo. | Submit `STAGES=online` again later. The other 40 code notebooks do not need these hosts. |
| `S54` and `S76` download weights (about 320 MB). | The job sets `TORCH_HOME` to `$GTBOOK/cache/torch`. A second run reads the weights from there. |
| `S36` cell 41 calls `np.divide` with `where` and without `out`. NumPy 2.5.4 warns about uninitialized memory. | The notebook passes. In your own copy, add `out=np.zeros_like(R_sum)`. |
| `S54` cell 48 prints a `FutureWarning` for `torch.jit.script` and one for `timm.models.layers`. | It passes with torch 2.15.0. Run `STAGES=online` again after a torch update. |
| `gtbook` does not declare `graphviz`. | Keep `graphviz` in the install command. Check that the node has `dot`. |
| `%pip install -U -q gtbook` is in each notebook. It can change the environment. | Use the runner. It replaces that line in the copies it runs (`scripts/run_notebooks.py:20,43`). |
| `S63` reads `Figures6/lidar/*.ply` from the working directory (cells 30, 32, 34). | Run the notebooks in place. Do not move a notebook before a run. |
| The checkout is ahead of the pin. `third_party/REFERENCES.md` shows the pin. | Commit the submodule bump, or reset the checkout to `7b786c5`. No notebook differs. |
| Other jobs of the user filled the job limit. Jobs 26013688 and 26013828 waited 15 and 9 minutes (`QOSMaxJobsPerUserLimit`). | For a fast check, use Quickstart step 6 on an interactive node. |
| `S76` uses `use_pretrained = True`. No run used the train-from-scratch branch. | Set the flag to `False` on a GPU node if you want to train. No run verifies that path. |
| `_config.yml` sets `execute_notebooks: force` with a 300 s cell timeout (`_config.yml:12-13`). | This applies to the book build only. No run here tested the book build. |
| `kaleido` makes the PNG output with a bundled browser. | Keep `kaleido<1` as pinned in `environment.yml`. It works headless and without network. |
| `S62` has no code. `S65` and `S66` hold setup cells only. Deep RL is theory only here. | Read them as text. Take RL coding practice from `pora-exercises` chapter 18. |
| The prose license forbids redistribution and format changes. | Keep digests and notes private. Do not publish copies of the text. |
| The repo size is about 750 MB without `.git` (`Art/`, `stonehenge/`). | Do not copy the repo to a quota-limited home directory. |
