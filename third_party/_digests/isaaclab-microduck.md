# isaaclab-microduck

## Overview

`isaaclab_microduck` holds Isaac Lab 3.0 RL environments for the Microduck biped robot.
Microduck has a mass of about 800 g and 14 Dynamixel XL330 servos.
The git author is `kabilankb`. The repo is an Isaac Lab port of an mjlab stack.
Upstream URL: `https://github.com/kabilankb/isaaclab-microduck.git` (checkout `4310fe0`, 2026-08-30).
License: Apache-2.0 (`LICENSE`, `pyproject.toml`).
The README calls the repo a sim milestone, not a deployable policy.

## Core Architecture

```mermaid
flowchart LR
  M[assets/mjcf<br/>vendored MJCF] --> C[convert_assets.py<br/>needs Isaac Sim]
  C --> U[assets/usd<br/>build artifact, gitignored]
  T[scripts/train.py] --> L[_launcher.py<br/>adds --external_callback]
  L --> I[ISAACLAB_PATH/scripts/reinforcement_learning/rsl_rl/train.py]
  R[tasks/__init__.py<br/>gym.register] --> I
  U --> E[ManagerBasedRLEnv<br/>Newton with MJWarp solver]
  I --> E
  E --> P[rsl_rl PPO]
  P --> O[logs/rsl_rl/experiment/timestamp<br/>model_N.pt and params]
  O --> X[play.py: exported/policy.pt and policy.onnx]
  X --> H[pollen-robotics/microduck runtime<br/>external repo]
```

| Directory | Role |
|---|---|
| `scripts/` | Wrappers `train.py`, `play.py`, `_launcher.py`; `list_envs.py`, `convert_assets.py`, `check_asset_parity.py`, `dump_mjcf_reference.py`, `view_robot.py`, `smoke.sh`. |
| `isaaclab_microduck/tasks/` | Gym registration and task configs: `velocity`, `running`, `ball_kick`, `ball_rally`, `run_parallel`, shared `mdp`. |
| `isaaclab_microduck/agents/` | `rsl_rl_ppo_cfg.py` with one PPO runner config for each task. |
| `isaaclab_microduck/robot/` | `microduck_cfg.py` (articulation and actuator config) and `reference.py`. |
| `isaaclab_microduck/assets/` | `mjcf/` sources, `reference/*.json` MuJoCo ground truth, `paths.py`. |
| `isaaclab_microduck/utils/` | `arrays.py` (`as_torch` bridge for Newton data), teleop helpers. |
| `exts/microduck.policy.player/` | Isaac Sim Kit extension that hot-swaps the policy in a running session. |
| `tests/` | CPU-only config tests. |
| `docs/` | Port notes. `docs/COMMANDS.md` describes an older state of the repo. |

## Key Facts

| Item | Value |
|---|---|
| Simulator and physics backend | Isaac Lab 3.0 on Isaac Sim 6.0.1. Physics: Newton with `MJWarpSolverCfg(iterations=10, ls_iterations=20)`. |
| Timing | 200 Hz physics, 50 Hz control (`decimation=4`). |
| RL algorithm and library | PPO, `rsl-rl-lib==5.0.1` through the Isaac Lab RSL-RL scripts. |
| Robot | Microduck (14 actuated joints, 61D actor observation). |
| Registered tasks | `Isaac-Velocity-Flat-MicroDuck-v0`, `Isaac-Running-Flat-MicroDuck-v0`, `Isaac-BallKick-Flat-MicroDuck-v0`, `Isaac-BallRally-Flat-MicroDuck-v0`, `Isaac-RunParallel-Flat-MicroDuck-v0`. |
| Play twins | Each task has a `-Play-v0` id. |
| Python version | 3.12 only (`>=3.12,<3.13`). |
| Main dependencies | `isaacsim==6.0.1.0`, `isaaclab==6.1.17`, `isaaclab_rl==0.5.7`, `isaaclab_newton==0.13.6`, `newton==1.2.1`, `mujoco-warp==3.8.0.3`, `warp-lang==1.13.0`, `torch==2.10.0`, `rsl-rl-lib==5.0.1`, `better-actuator-models`, `mujoco`, `onnxruntime`. |
| GPU need | NVIDIA GPU with 8 GB VRAM or more. Driver 535 or newer. |
| Host need | 32 GB RAM or more. About 40 GB disk. Linux x86_64. |
| Headless support | `--headless` trains without rendering. `convert_assets.py` forces headless mode. |

## Quickstart

The repo documents a conda environment. A pixi recipe is not found in repo.
`pyproject.toml` is at the repo root. `SETUP.md` step 5 names a subdirectory that has no `pyproject.toml`.

Install (source: `SETUP.md` sections 2 to 6):

```bash
conda create -n env_isaaclab python=3.12 -y
conda activate env_isaaclab
pip install --upgrade pip
pip install "isaacsim[all,extscache]==6.0.1.0" --extra-index-url https://pypi.nvidia.com
git clone https://github.com/isaac-sim/IsaacLab.git
cd IsaacLab && git checkout v3.0.0-beta2
./isaaclab.sh --install
export ISAACLAB_PATH=$PWD
pip install newton==1.2.1 mujoco-warp==3.8.0.3 warp-lang==1.13.0
pip install "better-actuator-models @ git+https://github.com/Rhoban/bam@mjlab_frictionloss"
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/isaaclab-microduck
pip install -e . --no-deps
```

Build the USD assets (source: `SETUP.md` section 6). Do this before the first training run:

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/isaaclab-microduck
python scripts/dump_mjcf_reference.py
python scripts/convert_assets.py --force
python scripts/check_asset_parity.py --model walk
```

Run the smoke test, then train (source: `README.md` "Usage" section 2):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/isaaclab-microduck
python scripts/train.py --task=Isaac-BallKick-Flat-MicroDuck-v0 \
      --num_envs=64 --max_iterations=5 --headless
python scripts/train.py --task=Isaac-BallKick-Flat-MicroDuck-v0 \
      --num_envs=4096 --max_iterations=6000 --headless
```

Play and export (source: `README.md` "Usage" section 3; set `RUN` to the timestamp directory):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/isaaclab-microduck
RUN=$(ls -1 logs/rsl_rl/microduck_ball_kick | tail -n 1)
python scripts/play.py --task=Isaac-BallKick-Flat-MicroDuck-Play-v0 \
      --checkpoint $PWD/logs/rsl_rl/microduck_ball_kick/$RUN/model_5999.pt \
      --num_envs=4 --visualizer rerun
```

| Flag or variable | Purpose |
|---|---|
| `--task`, `--num_envs`, `--max_iterations`, `--headless` | Isaac Lab flags. The wrapper passes all flags through. |
| `--resume --load_run <timestamp> --checkpoint model_5999.pt` | Resume from a checkpoint. |
| `--visualizer rerun`, `newton`, `kit` | Viewer selection. Use commas for more than one. |
| `ISAACLAB_PATH` | Isaac Lab source checkout. The default is `/home/chronos/IsaacLab`. |
| `MICRODUCK_ISAACLAB_LOG_ROOT` | Root for `logs/`. The default is the repo root. |
| `MICRODUCK_ISAACLAB_PYTHON` | Interpreter for `scripts/smoke.sh`. |
| `MICRODUCK_USD_DIR`, `MICRODUCK_MJCF_DIR` | Asset directories. |

| Output | Location |
|---|---|
| Run directory | `logs/rsl_rl/<experiment_name>/<timestamp>/` below the log root. |
| Experiment names | `microduck_velocity`, `microduck_running`, `microduck_ball_kick`, `microduck_ball_rally`, `microduck_run_parallel`. |
| Checkpoints | `model_<iteration>.pt`, each 250 iterations. |
| Resolved config | `params/` in the run directory. |
| Exported policy | `exported/policy.pt`, `exported/policy.onnx`, `exported/policy.onnx.data`. `play.py` writes them. |
| Logger | Not set in the repo configs. The Isaac Lab default applies. |

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| ONNX export | `play.py` writes TorchScript and ONNX to `<run>/exported/`. |
| ONNX weights | `policy.onnx.data` holds the weights. Copy it together with `policy.onnx`. |
| `scripts/export.py` | README "Traps" and `scripts/play.py` name it as the sim2real hand-off. The file is not found in repo. |
| Policy interface | 61 observations in, 14 joint targets out. |
| Domain randomization | Friction, base mass, base COM, joint armature, IMU orientation, velocity pushes, observation noise. |
| Play configs | The `-Play-v0` ids disable domain randomization and observation noise. |
| Actuator model | `IdealPDActuatorCfg` placeholder. The README says the BAM actuator is not yet ported. |
| Missing sim2real parts | The README lists BAM actuator, observation delays and encoder bias as not yet ported. |
| Real-robot code | Not found in repo. The README points to `pollen-robotics/microduck`. |
| Task status | BallKick and BallRally train. The README says locomotion policies converge to standing still. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| Isaac Sim 6.0.1 is a hard dependency (about 40 GB disk, 32 GB RAM). | Put the conda environment and pip cache on a large filesystem. |
| The install pulls wheels from `pypi.nvidia.com` and repos from GitHub. | Run the install on a node with internet. |
| Isaac Sim EULA handling and Omniverse cache paths are not found in repo. | Check the Isaac Sim documentation before the first batch job. |
| `_launcher.py` exits if `ISAACLAB_PATH/scripts` is absent. | Export `ISAACLAB_PATH` in each Slurm job. |
| USD assets are gitignored. Newton builds its physics model from USD. | Run `scripts/convert_assets.py --force` one time on a GPU node. |
| The three `*_backlash` models convert without backlash hinges. | Do not train a backlash task. |
| `physics=newton_mjwarp` stops the run with `ValueError: Unknown preset(s): newton_mjwarp`. | Do not pass this argument. `docs/COMMANDS.md` still shows it. |
| `docs/COMMANDS.md` and `docs/01_scaffold.md` describe an older scaffold state. | Use `README.md` and `SETUP.md`. |
| `simulation_app.close()` exits with status 0 after a failure. | Check that `model_*.pt` exists. Do not trust the Slurm exit code. |
| `BallRally` needs `logs/rsl_rl/microduck_ball_kick/2026-08-29_11-14-48/exported/policy.pt`. | Train and play BallKick first. Then edit `PARTNER_POLICY_PATH` in `rally_env_cfg.py`. |
| `RunParallel` needs an exported velocity policy. | Train and play the velocity task first. |
| `--visualizer kit` and `newton` open windows. The docs use `DISPLAY=:1`. | Use `--headless` for training. Use `--visualizer rerun` and forward port 9090 for viewing. |
| Two Rerun runs on one host clash on port 9090. | Run one Rerun viewer for each node. |
| `smoke.sh` has a hard-coded default interpreter in `/home/chronos`. | Set `MICRODUCK_ISAACLAB_PYTHON` to the conda Python. |
| Runs with few environments give misleading results (README: 4096 passed, 32 failed). | Use `--num_envs=4096` for real runs. |
| `pip install -e . --no-deps` does not install `onnxruntime`. | Install `onnxruntime` separately to validate the ONNX file. |
| V100 support of Isaac Sim 6.0.1 is not found in repo. | Use an L40S or H200 node. |
| wandb | Not used in repo code. `.gitignore` lists `wandb/`. |
