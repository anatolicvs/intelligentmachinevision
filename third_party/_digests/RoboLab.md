# RoboLab

## Overview

RoboLab is a task-based evaluation benchmark for robot manipulation policies in simulation.
It builds on NVIDIA Isaac Lab and ships 120 benchmark tasks with automated success detection.
NVIDIA (NVlabs) made it; the paper is arXiv 2604.09860 (RSS 2026).
Upstream URL: `https://github.com/NVlabs/RoboLab.git`.
The license is Apache-2.0 (`LICENSE`).
The repo holds no policy training code; a policy runs as a separate server.

## Core Architecture

```mermaid
flowchart LR
    T["robolab/tasks/benchmark: 120 task files"] --> REG["robolab/registrations/droid: auto_register_droid_envs"]
    R["robolab/robots/droid.py: Franka + Robotiq 2F-85"] --> REG
    A["assets/: objects, scenes, backgrounds (USD, Git LFS)"] --> REG
    REG --> ENV["Gymnasium envs in Isaac Lab (AppLauncher)"]
    RUN["policies/pi0_family/run.py"] --> EV["robolab/eval/runner.py: run_evaluation"]
    ENV --> EV
    EV -->|images, proprioception, instruction| CL["policy client (WebSocket)"]
    CL --> SRV["policy server, e.g. OpenPI pi05 (separate env)"]
    SRV -->|action chunk| CL
    CL --> EV
    EV --> OUT["output/FOLDER: episode_results.jsonl, run_N.hdf5, mp4"]
    OUT --> AN["analysis/read_results.py, robolab-dashboard"]
```

| Directory | Role |
|---|---|
| `robolab/core/` | Environments, scenes, observations, actions, events, logging, metrics, replay, export. |
| `robolab/tasks/` | `benchmark/` (120 tasks), `randomize_initial_pose/`, `test_tasks/`, metadata. |
| `robolab/registrations/` | Env registration for `droid`, `droid_jointpos`, `kinova`, and an `example`. |
| `robolab/robots/` | Robot configs: `droid.py`, `franka.py`, `franka_high_pd.py`, `kinova_gen3.py`. |
| `robolab/variations/` | Background, camera and lighting variations. |
| `robolab/eval/` | Evaluation runner, base client, WebSocket transport, summaries. |
| `policies/` | Policy clients: `pi0_family`, `gr00t`, `cosmos3`, `dreamzero`, `volo`, `ai_native`. |
| `examples/` | Runs without a policy: `run_empty.py`, `run_recorded.py`, IK demos. |
| `analysis/`, `dashboard/` | Result scripts and the web dashboard (`robolab-dashboard`). |
| `assets/` | 4.6 GB objects, 890 MB scenes, 279 MB backgrounds, fixtures, materials, robots. |
| `docker/` | Image build on `nvcr.io/nvidia/isaac-lab`. |
| `skills/` | Claude Code skills for scene and task generation. |
| `tests/` | Install-verification suite. |

## Key Facts

| Item | Value |
|---|---|
| Simulator and physics backend | Isaac Sim 5.0 with Isaac Lab 2.2.0 (default). Options: 5.1 with 2.3.2.post1, 6.0.1 with 3.0 beta. PhysX. |
| Learning method and library | None. The repo evaluates policies. It ships clients for π0, π0-FAST, π0.5, PaliGemma, GR00T N1.7, Cosmos3, DreamZero, VoLo. |
| Robots | DROID (Franka + Robotiq 2F-85, benchmark default), Franka Panda, Kinova Gen3 (`robolab/robots/README.md`). |
| Action spaces | DROID: joint position (8-dim), absolute EE IK (8-dim), relative EE IK (7-dim). |
| Tasks | RoboLab-120, for example `BananaInBowlTask`, `RubiksCubeAndBananaTask`, `BlockStackingOrderAgnosticTask`. |
| Datasets | No training dataset. `examples/recorded_data/RubiksCubeAndBananaTask` holds one recorded episode. |
| Python version | 3.11 for Isaac Sim 5; 3.12 for Isaac Sim 6 (`pyproject.toml`: `>=3.11,<3.13`). |
| Main dependencies | `isaaclab==2.2.0`, `isaacsim[all,extscache]==5.0.0`, `torch` (cu128 index), `gymnasium`, `h5py`, `websockets>=14.0`, `fastapi`. |
| GPU need | NVIDIA RTX GPU required; 48 GB or more VRAM recommended (`README.md`). |
| Headless support | Yes. Each run script takes `--headless`. The README recommends it for multi-task runs. |
| Speed | 30 GPU hours per 100 tasks at 1.4 it/s (`README.md`). |

## Quickstart

Run all commands from the repo root.

1. Create the environment (source: `README.md`, "Installation").

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboLab
uv venv --python 3.11
```

2. Install the default Isaac Sim 5.0 stack (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboLab
uv sync --extra isaac50
```

3. Verify the installation (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboLab
uv run pytest tests/
```

4. Run one episode with random actions and no policy (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboLab
OMNI_KIT_ACCEPT_EULA=Y uv run python examples/run_empty.py --headless
```

5. Start the π0.5 server from the separate OpenPI checkout (source: `policies/pi0_family/README.md`).

```bash
XLA_PYTHON_CLIENT_MEM_FRACTION=0.5 uv run scripts/serve_policy.py policy:checkpoint \
    --policy.config=pi05_droid_jointpos \
    --policy.dir=gs://openpi-assets-simeval/pi05_droid_jointpos
```

6. Evaluate π0.5 on one task with 10 parallel envs (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboLab
uv run python policies/pi0_family/run.py --policy pi05 --task BananaInBowlTask --num-envs 10 --headless
```

7. Summarize a run (source: `docs/analysis.md`; `my_previous_run` is the example name from `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboLab
uv run python analysis/read_results.py my_previous_run
```

| Output | Location | Source |
|---|---|---|
| Training command | Not found in repo. | whole repo |
| Policy checkpoints | Not written by this repo. The policy server loads them. | `policies/README.md` |
| Run folder | `output/TIMESTAMP_POLICY/` or the name from `--output-folder-name`. | `docs/policy.md`, `robolab/constants.py` |
| Episode results | `output/FOLDER/episode_results.jsonl`, one JSON object per episode. | `docs/data.md` |
| Episode data | `output/FOLDER/ENV_NAME/run_N.hdf5` with `demo_0` to `demo_{N-1}`. | `docs/data.md` |
| Videos | `INSTRUCTION_RUN_envID.mp4` and `..._viewport.mp4` per env. | `docs/data.md` |
| Resume | Pass the same `--output-folder-name`; the runner skips completed episodes. | `README.md` |
| Experiment tracker | No wandb or TensorBoard code exists. | grep of the repo |

## Sim-to-Real Path

| Item | What the repo gives |
|---|---|
| Embodiment match | The DROID robot config matches the real DROID platform (`robolab/robots/README.md`). |
| Camera match | The 720p wrist camera intrinsics match π0.5 and DreamZero training data. |
| Shared policy setup | The README states that a RoboLab policy setup also works with DROID+ hardware. |
| Real-robot code | Not found in repo. DROID+ is a separate repository (`NVlabs/DroidPlus`). |
| Domain randomization | Background, lighting, camera pose and table variations (`policies/pi0_family/run_*_variation.py`, `robolab/variations/`). |
| Initial pose randomization | `robolab/tasks/randomize_initial_pose/` (uniform 10, 20, 30 cm variants). |
| Data export | `robolab/core/export/lerobot_exporter.py` converts run output to the LeRobot v3 layout. |
| Policy export | Not found in repo. |
| Simulator caveat | The DROID arm runs with high PD gains (400/80) and gravity disabled. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The README requires an NVIDIA RTX GPU. | Run on the L40S nodes. H200 and V100 support: not found in repo. |
| The 48 GB `num_envs` ceiling differs per task (`docs/env_vram_size_guide.md`). | Read that guide before you set `--num-envs`. The guide lists 31 tasks at `num_envs = 100` on an L40. |
| The install step uses `sudo apt install ffmpeg`. | Without root, supply `ffmpeg` through pixi or conda. |
| The repo uses `uv`, not pixi. | Install `uv` in user space, or map `pyproject.toml` extras into a pixi environment. |
| `isaac50`, `isaac51` and `isaac60` conflict. | Install one extra per environment. Set `UV_PROJECT_ENVIRONMENT` for each. |
| Isaac Sim asks for the Omniverse EULA on first start. | Set `OMNI_KIT_ACCEPT_EULA=Y` in the job script. |
| `isaacsim[all,extscache]` comes from `pypi.nvidia.com` and is large. | Run `uv sync` on a node with network access. Put the uv cache on scratch. |
| `franka.py` and `franka_high_pd.py` load USD from `ISAACLAB_NUCLEUS_DIR`. | These robots need network access at run time. The DROID USD is local in `assets/robots/`. |
| The π0 checkpoints come from `gs://openpi-assets-simeval/`. | Download them on a login node before the job. |
| The policy server needs its own environment and GPU memory. | Do not install OpenPI in the RoboLab environment. Run both processes in one job. |
| Assets use Git LFS (`.gitattributes`); the clone is 9.7 GB. | Check that the `.usd` files are real files, not LFS pointers. |
| GUI mode leaks VRAM across environment reloads (`docs/known_issues.md`). | Always pass `--headless` for multi-task runs. |
| Contact dynamics differ between Isaac Sim versions. | Compare results only on one simulator stack. |
| The Docker path needs Docker and access to `nvcr.io`. | Docker needs root. Apptainer support: not found in repo. |
| The dashboard serves on `localhost:8080`. | Forward the port with SSH, or copy `output/` to a workstation. |
