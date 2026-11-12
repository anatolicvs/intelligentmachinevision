# survey-physics-embedded-robot-learning

## Overview

This repository is the living catalog for the review paper "Embedding Physics Priors in Robot Learning: A Survey".
It holds BibTeX files with classification labels, generated tables, figures and standard-library Python tooling. It holds no solver code.
Authors: Piccinini, Schulze, Plebe, Saveriano, Beckers, Gao, Arenz, Zarrouki, Wang, Schäfer, Peters, Betz, Rosati Papini (`CITATION.cff`).
Upstream URL: `https://github.com/TUM-AVS/survey-physics-embedded-robot-learning.git` (clone at commit `1c59576`, 2026-10-07).
License: Apache 2.0 (`LICENSE`).
Paper: arXiv:2609.22319.

## Core Architecture

```mermaid
flowchart TD
    A["bib/*.bib<br/>BibTeX + survey_* label fields<br/>(only source of truth)"] --> B["scripts/validate.py<br/>checks labels against scripts/taxonomy.py"]
    A --> C["scripts/build.py"]
    C --> D["README.md<br/>tables per method family"]
    C --> E["exports/papers.csv<br/>375 rows"]
    C -->|"--figures (needs pdflatex)"| F["figures/*.tex, *.pdf, *.png"]
    C --> G["CONTRIBUTING.md"]
    H["Classification flow"] --> I{"Physics prior of a robotic system?"}
    I -->|no| J["Out of scope"]
    I -->|yes| K["Physics-guided? (inputs, data, representations)"]
    K --> L["Physics-encoded? (architecture, active at inference)"]
    L --> M["Physics-informed? (training loss only)"]
    M --> N["Labels are not exclusive"]
```

| Directory | Role |
|---|---|
| `bib/physics-encoded/` | 8 files, 209 entries: Lagrangian, Hamiltonian, model-structured, neural ODE, hybrid, topology, neural operators, other. |
| `bib/physics-informed/` | 3 files, 52 entries: PINNs, neural operators, other loss and reward functions. |
| `bib/physics-guided/` | 7 files, 36 entries: structured inputs, features and data, geometric, frequency-domain, world representations, diffusion, neural operators. |
| `bib/software.bib`, `surveys.bib`, `background.bib` | 37 software entries, 13 surveys, 28 background entries. |
| `exports/papers.csv` | Flat table: `key,title,year,venue,kind,family,routes,applications,robots,link,code`. |
| `scripts/` | `build.py`, `validate.py`, `catalog.py`, `taxonomy.py`, `figures.py`, `make_contributing.py`. |
| `figures/` | Taxonomy overview, lifecycle, timeline, counts by application and robot. |
| `.github/` | Issue form "Add a paper", pull-request template, `validate.yml` workflow. |

## Key Facts

| Item | Value |
|---|---|
| Problem solved | Find and classify robot-learning methods that embed physics priors. |
| Algorithm | No solver. The method is a classification flow: scope gate, then three sequential yes/no tests (guided, encoded, informed). |
| Catalog size | 375 references: 282 methods, 43 background, 37 software, 13 surveys (output of `scripts/validate.py`). |
| Primary route share | Physics-encoded 202 (72 %), physics-informed 44 (16 %), physics-guided 36 (13 %). |
| Application labels | Control 96, dynamics learning 93, planning and prediction 60, estimation 43. |
| Robot labels | Manipulators 92, vehicles 76, aerial 31, canonical systems 20, soft 19, legged 18, mobile 13. |
| Language | Python (standard library only) and BibTeX. |
| Build system | None. `pyproject.toml`, `Makefile`: not found in repo. |
| Dependencies | Python 3 (CI uses 3.11). `pdflatex` only for `build.py --figures`. |
| GPU need | None. |
| Robots or example systems | None as code. The catalog labels papers by robot platform. |
| Code links | 19 entries have a `code` value. All 19 are software entries. |
| Submodules | None. No `.gitmodules` file. |

## Quickstart

Source: `CONTRIBUTING.md` and `README.md`, section "Contributing".
The validator only reads the catalog. The `-B` option stops Python from writing `__pycache__` into the clone.
This digest ran the command on this node with Python 3.9.25.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/survey-physics-embedded-robot-learning
python3 -B scripts/validate.py
```

Output measured here: `Catalog OK.` and `375 references in 21 files, 282 reviewed methods`.

Regeneration (source: same sections). These commands overwrite `README.md`, `CONTRIBUTING.md` and `exports/papers.csv` in the clone.
This digest did not run them.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/survey-physics-embedded-robot-learning
python3 scripts/build.py
python3 scripts/build.py --figures
```

Query of the CSV (written for this digest, not from the repo; tested here). Output: one line per paper with the label `control` and "Predictive" in the title.

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/survey-physics-embedded-robot-learning
python3 -c "import csv; [print(r['year'], r['family'], r['title'], r['link']) for r in csv.DictReader(open('exports/papers.csv')) if 'control' in r['applications'] and 'Predictive' in r['title']]"
```

## How It Connects to Robot Practice

Taxonomy (source: `README.md`, sections "Taxonomy" and "Table of contents"):

| Route | When the prior acts | Method families in the catalog |
|---|---|---|
| Physics-guided | Data curation, pre-processing, post-processing | Structured inputs, features and training data, geometric learning, frequency-domain learning, world representations, diffusion-based generation, neural operators. |
| Physics-encoded | Training and inference (inside the architecture) | Lagrangian models. Hamiltonian models. Model-structured architectures. Neural ODEs and variational integrators. Hybrid physics-learning (complex subsystems, residual learning, sensor pre-processing). Topology learning. Neural operators. Other (motion planning, bio-inspired, symmetry-aware). |
| Physics-informed | Training only (loss term) | PINNs, physics-informed neural operators, other loss and reward functions. |

Other axes: five prior types (governing equations, conservation and symmetry, geometric and kinematic structure, constitutive models, physical consistency).
Four applications: dynamics learning, planning and prediction, control, estimation.
The survey excludes RL methods that use physics only through RL-specific mechanisms, such as state design or simulator augmentation.

The 10 references below are the selection of this digest for an optimal-control and MPC reader. All rows come from `exports/papers.csv`.

| # | Route / family | Reference | Why it is useful |
|---|---|---|---|
| 1 | Encoded / Lagrangian | [Deep Lagrangian Networks](https://arxiv.org/abs/1907.04490), ICLR 2019 | Base method for learned rigid-body models with Euler-Lagrange structure. |
| 2 | Encoded / Lagrangian | [Context-Aware Deep Lagrangian Networks for MPC](https://doi.org/10.1109/IROS60139.2025.11246292), IROS 2025 | Structured learned model as the prediction model of an MPC. |
| 3 | Encoded / Hamiltonian | [Port-Hamiltonian Neural ODE Networks on Lie Groups](https://doi.org/10.1109/TRO.2024.3428433), T-RO 2024 | Dynamics learning and control on SE(3). |
| 4 | Encoded / neural ODE | [KNODE-MPC](https://doi.org/10.1109/LRA.2022.3144787), RA-L 2022 | Nominal model plus neural ODE inside an MPC for aerial robots. |
| 5 | Encoded / hybrid | [Cautious NMPC with Gaussian Process Dynamics](https://doi.org/10.23919/ECC.2018.8550162), ECC 2018 | Residual GP model in NMPC for miniature race cars. |
| 6 | Encoded / other architectures | [Leveraging Symmetry in RL-based Legged Locomotion Control](https://doi.org/10.1109/IROS58592.2024.10802439), IROS 2024 | Physics prior inside an RL policy for legged robots. |
| 7 | Informed / PINN | [RAMP-Net](https://doi.org/10.1109/ICRA48891.2023.10161410), ICRA 2023 | Robust adaptive MPC for quadrotors with a physics-informed network. |
| 8 | Informed / other loss | [DDAT](https://doi.org/10.15607/rss.2025.xxi.078), RSS 2025 | Diffusion policies that give dynamically admissible trajectories. |
| 9 | Guided / neural operators | [Derivative-Based Koopman Operators for Real-Time Control](https://doi.org/10.1109/TRO.2021.3076581), T-RO 2021 | Linear lifted model for real-time control. |
| 10 | Guided / structured inputs | [Physics-guided neural network and GPU-accelerated NMPC for quadcopter](https://doi.org/10.1007/s00521-022-07783-4), Neural Computing and Applications 2023 | Closest catalog entry to GPU NMPC (compare MPCGPU). |

Position in an autonomy stack: the catalog gives candidates for the prediction model of an MPC.
The same candidates apply to a model-based RL agent.
The software list names differentiable simulators (Brax, Warp, Dojo.jl, nimblephysics) and system-identification libraries (PySINDy, deepSI, SysIdentPy).

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| `python3 scripts/build.py` overwrites tracked files. | Run only `python3 -B scripts/validate.py` in this clone. |
| `README.md` has 94 475 bytes of generated tables. | Query `exports/papers.csv`. Do not read the README tables by eye. |
| The family of an entry and its route can differ. Example: "Physics-Informed Model-Based Reinforcement Learning" is in the Lagrangian file. | Filter on the `routes` column, not on the `family` column. |
| No method entry has a `code` link. | Search for the code of each paper yourself. The catalog links only software entries. |
| The catalog gives labels, not quality scores or benchmark numbers. | Read the paper before you select a method. |
| RL with physics only in rewards, state design or simulators is out of scope. | Use the Banerjee et al. survey that the README names for that topic. |
| The catalog is a living list (44 papers added in October 2026). | Run `git pull` in the clone before a literature search. |
| `build.py --figures` needs `pdflatex`. | Skip the figures. The PNG files are in `figures/`. |
| Vehicles and manipulators dominate (76 and 92 labels). Legged robots have 18 labels. | Expect thin coverage for legged and humanoid control. |
