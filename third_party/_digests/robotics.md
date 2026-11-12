# robotics

## Overview

`robotics` is the source of the book "Introduction to Robotics and Perception" (draft).
Frank Dellaert and Seth Hutchinson are the authors.
Upstream URL: `https://github.com/gtbook/robotics.git`. CI publishes the book to `www.roboticsbook.org`.
License: BSD 3-Clause for code (`LICENSE`). The prose has no redistribution license (`README.md`).
The repo holds one Jupyter notebook per book section: 53 in the book, 61 in total.
Each of six robot chapters has the same section order: state, actions, sensing, perception, planning, learning.

## Core Architecture

```mermaid
flowchart LR
    ENV[environment.yml: conda env gtbook] --> NB[S*.ipynb notebooks]
    PKG[pip package gtbook + gtsam] --> NB
    TOC[_toc.yml + _config.yml] --> JB[jupyter-book build]
    NB --> JB
    JB --> HTML[_build/html]
    APP[applets/*.html] --> HTML
    HTML --> WEB[www.roboticsbook.org]
    subgraph One robot chapter Sx0 to Sx7
        direction LR
        S1[x1 state] --> S2[x2 actions] --> S3[x3 sensing] --> S4[x4 perception] --> S5[x5 planning] --> S6[x6 learning]
    end
```

| Directory | Role |
|---|---|
| repo root | All book notebooks `S00` to `S77`, `intro.ipynb`, `_toc.yml`, `_config.yml`, `myst.yml`, `environment.yml`. |
| `applets/` | 33 standalone HTML laboratories, one per section. They run offline in a browser. |
| `scripts/` | `run_notebooks.py` (batch run), `notebooks.mk` (make targets), `s76_ci.py`, applet build files. |
| `tests/` | Tests for the S76 CI helper. |
| `stonehenge/` | NeRF image dataset and `training_rays-100-4.npz` for section 7.6. |
| `Figures0/` to `Figures7/`, `Art/` | Figures and chapter art. |
| `old_intro/` | 6 earlier introduction notebooks. They are not in `_toc.yml`. |
| `.github/workflows/book.yml` | CI: build the conda env, run S76, build the book, deploy. |

## Key Facts

Most code notebooks start with `%pip install -U -q gtbook`. "none" means the notebook has no code cells.

| Chapter | Notebook path | Topic | Libraries used |
|---|---|---|---|
| Front | `intro.ipynb` | Title page, acknowledgements | gtbook |
| Front | `S00_preface.ipynb` | Preface | none |
| 1 Introduction | `S10_introduction.ipynb` | Chapter introduction | none |
| 1 Introduction | `S11_models.ipynb` | Models: state, actions, sensors | none |
| 1 Introduction | `S12_reasoning.ipynb` | Reasoning: perception, planning, learning | none |
| 1 Introduction | `S13_math.ipynb` | Probability, linear algebra, optimization | none |
| 2 Trash sorting robot | `S20_sorter_intro.ipynb` | Chapter introduction | none |
| 2 Trash sorting robot | `S21_sorter_state.ipynb` | Discrete priors, PMF, sampling | gtsam, gtbook, numpy, plotly |
| 2 Trash sorting robot | `S22_sorter_actions.ipynb` | Action costs, expectation | gtsam, gtbook, numpy, pandas, plotly |
| 2 Trash sorting robot | `S23_sorter_sensing.ipynb` | Binary, multi-valued and Gaussian sensor models | gtsam, gtbook, numpy, plotly, ipywidgets |
| 2 Trash sorting robot | `S24_sorter_perception.ipynb` | Maximum likelihood, Bayes theorem, MAP | gtsam, gtbook, numpy, pandas, plotly, ipywidgets |
| 2 Trash sorting robot | `S25_sorter_decision_theory.ipynb` | Minimum expected cost decisions | gtsam, gtbook, numpy, pandas, plotly |
| 2 Trash sorting robot | `S26_sorter_learning.ipynb` | Estimate a PMF, fit a Gaussian | gtsam, gtbook, numpy, pandas, plotly |
| 2 Trash sorting robot | `S27_sorter_summary.ipynb` | Summary, history | none |
| 3 Robot vacuum cleaner | `S30_vacuum_intro.ipynb` | Chapter introduction | none |
| 3 Robot vacuum cleaner | `S31_vacuum_state.ipynb` | Discrete state space | gtsam, gtbook |
| 3 Robot vacuum cleaner | `S32_vacuum_actions.ipynb` | Controlled Markov chains, Bayes nets | gtsam, gtbook |
| 3 Robot vacuum cleaner | `S33_vacuum_sensing.ipynb` | Dynamic Bayes nets, ancestral sampling | gtsam, gtbook |
| 3 Robot vacuum cleaner | `S34_vacuum_perception.ipynb` | HMM, factor graphs, max-product, sum-product | gtsam, gtbook, numpy, pandas, plotly |
| 3 Robot vacuum cleaner | `S35_vacuum_decision.ipynb` | Markov decision processes, value function | gtsam, gtbook, numpy, pandas |
| 3 Robot vacuum cleaner | `S36_vacuum_RL.ipynb` | Policy iteration, model-based RL, model-free RL (Q-learning) | gtsam, gtbook, numpy |
| 3 Robot vacuum cleaner | `S37_vacuum_summary.ipynb` | Summary, history | none |
| 4 Warehouse robots in 2D | `S40_logistics_intro.ipynb` | Chapter introduction | none |
| 4 Warehouse robots in 2D | `S41_logistics_state.ipynb` | Continuous state, Gaussian densities | gtsam, gtbook, numpy, plotly |
| 4 Warehouse robots in 2D | `S42_logistics_actions.ipynb` | Omni-wheel kinematics, Jacobian, Gaussian motion model | gtsam, gtbook, numpy, matplotlib |
| 4 Warehouse robots in 2D | `S43_logistics_sensing.ipynb` | Proximity, range and GPS-like sensors | gtsam, gtbook, numpy, plotly |
| 4 Warehouse robots in 2D | `S44_logistics_perception.ipynb` | Bayes filter, Markov and Monte Carlo localization, Kalman filter | gtsam, gtbook, numpy, plotly |
| 4 Warehouse robots in 2D | `S45_logistics_planning.ipynb` | Value iteration in 2D, POMDP | gtbook, numpy, plotly |
| 4 Warehouse robots in 2D | `S46_logistics_learning.ipynb` | System identification, linear regression, EM | numpy, plotly |
| 4 Warehouse robots in 2D | `S47_logistics_summary.ipynb` | Summary, history | none |
| 5 Differential-drive robot | `S50_diffdrive_intro.ipynb` | Chapter introduction | none |
| 5 Differential-drive robot | `S51_diffdrive_state.ipynb` | SE(2) pose state, densities over pose | gtsam, gtbook |
| 5 Differential-drive robot | `S52_diffdrive_actions.ipynb` | Wheel speed to body velocity kinematics | gtsam |
| 5 Differential-drive robot | `S53_diffdrive_sensing.ipynb` | Pinhole camera, calibration, stereo | gtsam, gtbook, numpy, plotly |
| 5 Differential-drive robot | `S54_diffdrive_perception.ipynb` | Convolution, edges, CNN, LeNet-5, segmentation, depth | torch, torchvision, PIL, numpy, matplotlib, gtbook |
| 5 Differential-drive robot | `S55_diffdrive_planning.ipynb` | Configuration space, potential fields, PRM, RRT | gtsam, numpy, plotly |
| 5 Differential-drive robot | `S56_diffdrive_learning.ipynb` | Supervised learning, SGD, transformers | torch, pandas, plotly |
| 5 Differential-drive robot | `S57_diffdrive_summary.ipynb` | Summary, history | none |
| 6 Autonomous vehicles | `S60_driving_intro.ipynb` | Chapter introduction | none |
| 6 Autonomous vehicles | `S61_driving_state.ipynb` | SO(2), SE(2), Lie groups | gtsam |
| 6 Autonomous vehicles | `S62_driving_actions.ipynb` | Car kinematics | none |
| 6 Autonomous vehicles | `S63_driving_sensing.ipynb` | LIDAR model, real scans, 3D maps | gtsam, gtbook, numpy, plotly |
| 6 Autonomous vehicles | `S64_driving_perception.ipynb` | ICP, PoseSLAM, SLAM with landmarks | gtsam, gtbook, numpy, plotly, matplotlib |
| 6 Autonomous vehicles | `S65_driving_planning.ipynb` | Motion primitives, polynomial trajectories, splines | gtbook (pip only) |
| 6 Autonomous vehicles | `S66_driving_DRL.ipynb` | Deep Q-learning, policy gradient | plotly |
| 6 Autonomous vehicles | `S67_driving_summary.ipynb` | Summary, history | none |
| 7 Autonomous drones in 3D | `S70_drone_intro.ipynb` | Chapter introduction | none |
| 7 Autonomous drones in 3D | `S71_drone_state.ipynb` | SO(3), SE(3), velocity | gtsam |
| 7 Autonomous drones in 3D | `S72_drone_actions.ipynb` | Multi-rotor dynamics, forward integration | gtsam, gtbook, numpy, plotly |
| 7 Autonomous drones in 3D | `S73_drone_sensing.ipynb` | IMU, cameras, stereo projection | gtsam, gtbook, numpy, plotly |
| 7 Autonomous drones in 3D | `S74_drone_perception.ipynb` | IMU integration, visual SLAM | gtsam, gtbook, numpy, plotly, matplotlib |
| 7 Autonomous drones in 3D | `S75_drone_planning.ipynb` | Trajectory optimization with factor graphs, cost maps | gtsam, gtbook, numpy, plotly, torch |
| 7 Autonomous drones in 3D | `S76_drone_learning.ipynb` | NeRF, volume rendering, DVGO voxel grid | torch, gtbook, numpy, pandas, plotly, matplotlib |
| 7 Autonomous drones in 3D | `S77_drone_summary.ipynb` | Summary, history | none |
| Not in book | `notebooks.ipynb` | Jupyter Book template page | numpy, matplotlib |
| Not in book | `old_intro/S11_intro_state.ipynb` | Old intro: state | gtbook (pip only) |
| Not in book | `old_intro/S12_intro_actions.ipynb` | Old intro: actions | gtbook (pip only) |
| Not in book | `old_intro/S13_intro_sensing.ipynb` | Old intro: sensing | gtbook (pip only) |
| Not in book | `old_intro/S14_intro_perception.ipynb` | Old intro: perception | gtbook (pip only) |
| Not in book | `old_intro/S15_intro_decision.ipynb` | Old intro: planning | gtbook (pip only) |
| Not in book | `old_intro/S16_intro_learning.ipynb` | Old intro: learning | gtbook (pip only) |

| Item | Value | Source |
|---|---|---|
| Python | 3.13 | `environment.yml` |
| Core packages | `gtbook>=0.0.41`, `plotly>=5.24.1,<6`, `kaleido>=0.2.1,<1`, `pytorch`, `torchvision`, `timm`, `jupyter-book>=1,<2` | `environment.yml` |
| GPU need | None. S54 and S76 select `cuda` only when it is available. | `S54_diffdrive_perception.ipynb`, `S76_drone_learning.ipynb` |
| Supported robots | No real robot. All robots are simulated in the notebooks. | notebooks |

## Quickstart

1. Create the conda environment. Source: `environment.yml` (env name `gtbook`) and `.github/workflows/book.yml`. The repo gives no explicit `conda` command.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/robotics
conda env create -f environment.yml
conda activate gtbook
```

2. Build the whole book. This step runs every notebook. Source: `.github/workflows/book.yml`.

```bash
jupyter-book clean .
jupyter-book build .
```

3. Run all notebooks in batch without the book build. Source: `scripts/notebook-validation.md`.

```bash
mkdir -p build
cd build
make -f ../scripts/notebooks.mk -j6 testNotebooks.run CONDA_ENV=gtbook
```

4. Run one notebook in batch. Source: `scripts/notebook-validation.md`.

```bash
cd build
make -f ../scripts/notebooks.mk -j6 testNotebooks.run CONDA_ENV=gtbook NOTEBOOK_ARGS='--output build/notebook-retry S76_drone_learning.ipynb'
```

5. In a single notebook, the first cell installs the helper package. Source: every code notebook.

```python
%pip install -U -q gtbook
```

A pixi path is not found in repo. The file `conda-linux-64.lock` is present.
The default of `CONDA_ENV` in `scripts/notebooks.mk` is `gtbook-colab`; the blocks above override it.

## How to Use It for Learning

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
| Slurm cluster, headless | `scripts/notebook-validation.md` reports that all 43 code notebooks pass in batch (on macOS arm64). Outside Colab, 23 notebooks set the plotly renderer to `png`. |
| Desktop browser | The `applets/*.html` laboratories and `ipywidgets` sliders (S23, S24) need a browser. |
| Real robot | Not needed. The repo has no hardware code. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| `S76` downloads rays and a pretrained model from Zenodo. A Zenodo outage stopped a validation run. | Run S76 on a node with internet. Retry later after an HTTP 504. |
| `S54` loads pretrained vision weights. | Run it once on a node with internet to fill the cache. |
| `S76` uses `use_pretrained = True`. The validation did not run the train-from-scratch branch. | Set the flag to `False` on a GPU node if you want to train. Expect an unverified path. |
| `%pip install -U -q gtbook` runs in each notebook. It can change the environment. | Use `scripts/run_notebooks.py`. It removes that line from the copies it runs. |
| `_config.yml` sets `execute_notebooks: force` with a 300 s cell timeout. | Expect a long full build. Build one notebook with `scripts/notebooks.mk` first. |
| `kaleido` makes the PNG output with a bundled browser. | Keep `kaleido<1` as pinned in `environment.yml`. |
| `S62` has no code. `S65` and `S66` hold setup cells only. Deep RL is theory only here. | Read them as text. Take RL coding practice from `pora-exercises` chapter 18. |
| The prose license forbids redistribution and format changes. | Keep digests and notes private. Do not publish copies of the text. |
| The repo size is about 750 MB without `.git` (`Art/`, `stonehenge/`). | Do not copy the repo to a quota-limited home directory. |
