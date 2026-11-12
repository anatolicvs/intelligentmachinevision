# mujoco_playground

## Overview

MuJoCo Playground is a suite of robot environments, RL tasks and hardware workflows in PyTorch.
Google DeepMind maintains it. The README states it is not an officially supported Google product.
Upstream URL: `https://github.com/google-deepmind/mujoco_playground.git` (checkout `6664040`, 2026-11-09).
License: Apache-2.0 (`LICENSE`, `pyproject.toml`).
The package name is `playground`, version 1.0.1.
The older RSS 2025 JAX/MJX suite stays in `rss2025/` as a separate project.

## Core Architecture

```mermaid
flowchart LR
  A[env_registry.py<br/>env id to builder and runner cfg] --> B[reaf-sim flat_scene.build_env]
  M[MJCF from package or mujoco_menagerie] --> B
  B --> C[MuJoCo Warp batched worlds<br/>nworld on one GPU]
  C --> D[RslRlVecEnvWrapper]
  D --> E[rsl_rl OnPolicyRunner PPO]
  E --> F[logdir: model_N.pt and TensorBoard events]
  F --> G[play.py: MuJoCo Studio web viewer]
  F --> H[deploy/run.py: mode sim or mode real]
  H --> I[SO-101 follower arm and wrist camera]
```

| Directory | Role |
|---|---|
| `mujoco_playground/rl/rsl_rl/` | Entry scripts `train.py` and `play.py`, plus public config shims. |
| `mujoco_playground/_src/rl/` | `env_registry.py`, RSL-RL configs, checkpoint reader, vec-env wrapper. |
| `mujoco_playground/tasks/` | Tasks: `dm_control_suite`, `manipulation/pick_cube`, `whole_body/tracking`, `teleop`, `sysid`, `agentic`. |
| `mujoco_playground/robots/` | Robot scenes and devices: `g1`, `so101`, `trossen_wxai`, `yam`. `so101` and `yam` have `real/` drivers. |
| `mujoco_playground/_src/sim/` | Asset loader with `local:`, `mjz:`, `runfile:` and `github:` URI sources. |
| `mujoco_playground/docs/` | RST docs: `rl_training.rst`, `sim2real.rst`, `robots.rst`, `sysid.rst`, `teleop.rst`. |
| `third_party/reaf_sim/` | Vendored `reaf-sim` environment stack (editable install source). |
| `profiling/` | Benchmark suite for training and simulation throughput. |
| `rss2025/` | Legacy JAX/MJX suite with its own `pyproject.toml` and `train-jax-ppo` script. |

## Key Facts

| Item | Value |
|---|---|
| Simulator and physics backend | MuJoCo with MuJoCo Warp. `env_registry.py` sets `impl` to `warp` by default. |
| RL algorithm and library | PPO, `rsl-rl-lib==5.4.2` (`OnPolicyRunner`). |
| Registered RL environments | `CartpoleBalance`, `CartpoleSwingUp`, `CartpoleBalanceVision`, `SO101PickCube`, `SO101PickCubeVision`, `TrossenPickCube`, `TrossenPickCubeVision`, `G1WholeBodyTracking`. |
| Robots | Unitree G1, SO-101, Trossen WXAI, i2rt YAM. |
| Other tasks | `teleop/so101`, `sysid/so101`, `sysid/yam`, `agentic/tabletop_v0`. |
| Python version | `>=3.12,<3.14`. |
| Main dependencies | `torch>=2.7.0,<2.14`, `mujoco[sysid]>=4.0.0`, `mujoco_warp>=4.0.0`, `warp-lang>=1.18.0,<1.18.1`, `reaf>=1.1.2`, `reaf-sim>=1.0.1`, `gdm_robotics`, `absl-py`. |
| RL extra | `rsl-rl-lib==5.4.2`, `tensorboard`, `tensorboardX`, `tensordict`. |
| GPU need | The README gives CPU commands with `nworld` 64. GPU defaults: `nworld` 4096 or 8192. |
| CUDA variants | Default sync uses CUDA 13 wheels. `make sync-cu12` uses the `cu129` torch index. |
| Headless support | Training opens no viewer. `play.py` serves a web viewer (`--gfx=web`). |

## Quickstart

Run all commands from `/data/dust/user/oezkanay/src/ethz-course-2026/third_party/mujoco_playground`.
The repo uses `uv`. A pixi recipe is not found in repo.

Install (source: `README.md` "Local Installation", `Makefile`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mujoco_playground
make sync        # CUDA 13 wheels
make sync-cu12   # use this line as an alternative for NVIDIA driver < 580
make sync-cpu    # use this line as an alternative for CPU only
```

Train the simplest task (source: `mujoco_playground/docs/rl_training.rst`, flags from `rl/rsl_rl/train.py`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mujoco_playground
uv run --extra rl python -m mujoco_playground.rl.rsl_rl.train \
  --env=CartpoleBalance \
  --logdir=/data/dust/user/oezkanay/rslrl_logs/cartpole_balance \
  --wp_kernel_cache_dir=/data/dust/user/oezkanay/wp_kernel_cache
```

Add `--group cu12` after `uv run` on a `make sync-cu12` install (source: `AGENTS.md`).

Train the README task (source: `README.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mujoco_playground
uv run --extra rl python -m mujoco_playground.rl.rsl_rl.train \
  --env=SO101PickCube \
  --logdir=/data/dust/user/oezkanay/rslrl_logs/so101_pick_cube
```

Play a checkpoint (source: `mujoco_playground/docs/rl_training.rst`, `rl/rsl_rl/play.py`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mujoco_playground
uv run --extra rl python -m mujoco_playground.rl.rsl_rl.play \
  --env=CartpoleBalance \
  --resume_path=/data/dust/user/oezkanay/rslrl_logs/cartpole_balance \
  --port=8080
```

| Flag (`train.py`) | Default | Purpose |
|---|---|---|
| `--env` | `SO101PickCube` | Environment id from `env_registry.py`. |
| `--logdir` | `/tmp/rslrl_logs` | Local directory for checkpoints and logs. |
| `--overrides` | none | JSON for runner settings, for example `'{"max_iterations": 2000, "nworld": 2048}'`. |
| `--env_overrides` | none | JSON for environment config arguments. |
| `--device` | `cuda:0` if available | Device or CUDA index. |
| `--resume_path` | none | Checkpoint file. The script loads the actor and re-initializes the critic. |
| `--wp_kernel_cache_dir` | `/tmp/wp_kernel_cache` | Warp kernel cache directory. |
| `--seed` | 0 | Random seed. |

| Output | Location |
|---|---|
| Checkpoints | `<logdir>/model_<iteration>.pt`. `save_interval` is 100 for Cartpole and state PickCube. |
| Logs | TensorBoard event files in `<logdir>`. Only the `tensorboard` logger is accepted. |
| Remote copy | `--remote_logdir` copies checkpoints and logs to a second path. |
| Run length | `max_iterations`: Cartpole 200, PickCube 1000, PickCubeVision 3000, G1 tracking 30000. |

`play.py` accepts a run directory and loads the newest `model_*.pt`.
Multi-GPU command (source: `rl_training.rst`): `uv run --extra rl torchrun --standalone --nnodes=1 --nproc_per_node=2 -m mujoco_playground.rl.rsl_rl.train --env=G1WholeBodyTracking --logdir=/tmp/g1_tracking`.

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| ONNX export | Not found in repo for the PyTorch stack. Only `rss2025/` has ONNX code. |
| Policy format on the robot | `deploy/run.py` loads the RSL-RL `model_*.pt` checkpoint directly. |
| Deployment script | `mujoco_playground/tasks/manipulation/pick_cube/so101/deploy/run.py` with `--mode=sim` or `--mode=real`. |
| Hardware with drivers | SO-101 (Feetech, extra `so101`) and i2rt YAM (SocketCAN, extra `yam`). |
| Hardware without drivers | G1 and Trossen WXAI have `sim/` code only. |
| Domain randomization | `SO101PickCubeVision` randomizes friction, cube size, colors, camera, control delay and sensor bias. |
| G1 tracking noise | `whole_body/tracking/task.py` adds observation noise and velocity pushes. `play: true` disables them. |
| System identification | `tasks/sysid/so101` and `tasks/sysid/yam` fit joint dynamics with `mujoco.sysid`. |
| Teleoperation and logging | `tasks/teleop/so101` records MCAP episodes. `real/view_log.py` replays them in Rerun. |

Deployment command (source: `mujoco_playground/docs/sim2real.rst`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mujoco_playground
uv run --extra so101 --extra rl python -m \
  mujoco_playground.tasks.manipulation.pick_cube.so101.deploy.run \
  --mode=sim --impl=cpp \
  --checkpoint=/data/dust/user/oezkanay/rslrl_logs/so101_pick_cube_vision
```

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The asset loader runs a git sparse checkout of `mujoco_menagerie` at first use. | Run each environment once on a node with internet. Cartpole tasks use a packaged XML. |
| The asset cache is `.local/` in the checkout, or `~/.config/mujoco_playground`. | Set `MUJOCO_PLAYGROUND_LOCAL_DIR` to a shared path. |
| A local `mujoco_menagerie` directory beside the checkout skips the download. | Clone it to `third_party/mujoco_menagerie` if the compute nodes have no internet. |
| `--logdir` and `--wp_kernel_cache_dir` default to `/tmp`. | Set both flags to a persistent path. |
| The default wheels target CUDA 13. `AGENTS.md` ties CUDA 12 to driver `< 580`. | Check the driver with `nvidia-smi`. Use `make sync-cu12` and `--group cu12` if needed. |
| A `uv run` without `--group cu12` on a cu12 install breaks cuDNN. | Add `--group cu12` to each `uv run` command. |
| `uv sync` fetches `mujoco_warp` and `gdm_robotics` from GitHub. | Run the install on a node with internet. |
| `play.py` opens a web viewer and writes no video or score file. | Forward the port with SSH. For numbers, use `python -m profiling.benchmark -f Cartpole`. |
| `G1WholeBodyTracking` needs a motion `.npz` file. | Convert a LAFAN1 CSV with `tasks/whole_body/tracking/csv_to_npz.py`. Download the CSV first. |
| Vision tasks render in each control step. The headless GL setup for them is not found in repo. | Run a short `CartpoleBalanceVision` job first. Tests use `MUJOCO_GL=osmesa`. |
| wandb | Not used by the PyTorch stack. Only `rss2025/` imports it. |
| V100 support of the pinned torch and warp wheels is not found in repo. | Test on an H200 or L40S node first. |
| `rss2025/` is a different project (JAX, Brax, MJX). | Do not mix its environment with the root environment. |
