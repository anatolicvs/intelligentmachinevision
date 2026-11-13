# mjlab-agility

## Overview

`mjlab-agility` is a fork of mjlab (`mujocolab/mjlab`).
The fork adds the Agility Digit V3 humanoid.
mjlab joins the Isaac Lab manager-based API with MuJoCo Warp.
Upstream URL: `https://github.com/nguyenvchuong/mjlab-agility.git` (checkout `c6be1fb`, 2026-03-18).
License: Apache-2.0. `src/mjlab/utils/lab_api/` keeps the Isaac Lab BSD-3-Clause headers.
The package name is `mjlab`, version 1.1.1.
The fork ships one trained Digit V3 run in `logs/` and `wandb/`.

## Verified in This Project (2026-11-12)

| Item | Value |
|---|---|
| Install | `uv` environment in `third_party/mjlab-agility/.venv`: torch 2.9.0+cu128, mujoco 3.5.0, warp-lang 1.12.0. |
| Lock file | `uv.lock` names a MuJoCo development build. `py.mujoco.org` returns HTTP 404 for this build. |
| MuJoCo 4.0.0 | Fails: `mjtEnableBit` has no attribute `mjENBL_MULTICCD`. Thus the install pins mujoco 3.5.0. |
| Install commands | The header of `slurms/mjlab_rl.sh` gives them. |
| Tasks found | `Mjlab-Velocity-Flat-Digit-V3`, `Mjlab-Velocity-Flat-Digit-V3-Load`, `Mjlab-Velocity-Rough-Digit-V3`. |
| Smoke run | Slurm 25766449 on one H200: 256 worlds, 60 PPO iterations, 3 min 38 s. |
| Smoke result | `model_0.pt`, `model_50.pt`, `model_59.pt` and one ONNX file. Mean reward -6.24. |
| Full run | Slurm 25768273 on `hpcgwgpu`: 2048 worlds, 12,000 iterations. Not finished on 2026-11-13. |
| Run directory | `/data/dust/user/oezkanay/mjlab_runs/logs/rsl_rl/digit_velocity_flat/` |

## Core Architecture

```mermaid
flowchart LR
  A[tasks/registry.py<br/>task id to env cfg and RL cfg] --> B[ManagerBasedRlEnv]
  X[asset_zoo/robots/digit_v3<br/>digit.xml and meshes] --> B
  B --> C[MuJoCo Warp<br/>num_envs worlds on GPU]
  C --> D[RslRlVecEnvWrapper]
  D --> E[VelocityOnPolicyRunner<br/>rsl_rl PPO]
  E --> F[logs/rsl_rl/experiment/timestamp<br/>model_N.pt and params]
  E --> G[timestamp.onnx with metadata]
  E --> W[wandb or TensorBoard]
  F --> P[play: native or viser viewer]
```

| Directory | Role |
|---|---|
| `src/mjlab/scripts/` | Entry points: `train.py`, `play.py`, `demo.py`, `list_envs.py`, `nan_viz.py`, `export_scene.py`. |
| `src/mjlab/tasks/` | Task registry and task families `velocity`, `tracking`, `manipulation`. |
| `src/mjlab/tasks/velocity/config/digit_v3/` | The three registered tasks, `env_cfgs.py` and `rl_cfg.py`. |
| `src/mjlab/asset_zoo/robots/digit_v3/` | Digit V3 MJCF, meshes, actuator constants, load variant. |
| `src/mjlab/rl/` | Runner config, `MjlabOnPolicyRunner`, ONNX export and metadata helpers. |
| `src/mjlab/envs/`, `managers/`, `sim/`, `scene/`, `sensor/`, `terrains/` | Core framework. |
| `src/mjlab/viewer/` | Native MuJoCo viewer, viser web viewer, offscreen renderer. |
| `docs/source/` | Sphinx docs: installation, training, randomization, FAQ. |
| `scripts/` | Docker launcher, cloud sweep configs, benchmarks, demos. |
| `logs/rsl_rl/digit_velocity_flat/` | Shipped run `2026-03-16_11-29-21` with `model_11999.pt` and an ONNX file. |
| `wandb/` | Shipped wandb run directory with 255 tracked files. |

## Key Facts

| Item | Value |
|---|---|
| Simulator and physics backend | MuJoCo with MuJoCo Warp. `mujoco-warp` has a git pin at `ebdadbf`. |
| RL algorithm and library | PPO, `rsl-rl-lib==4.0.1`. |
| Registered tasks | `Mjlab-Velocity-Flat-Digit-V3`, `Mjlab-Velocity-Flat-Digit-V3-Load`, `Mjlab-Velocity-Rough-Digit-V3`. |
| Robots | Agility Digit V3 only. `tracking/config` and `manipulation/config` register no task. |
| Python version | `>=3.10,<3.14`. The Dockerfile installs 3.13. |
| Main dependencies | `torch>=2.7.0`, `mujoco>=3.5.0`, `mujoco-warp>=3.5.0`, `warp-lang>=1.12.0.dev`, `tyro>=1.0.1`, `viser>=1.0.24`, `tensordict`, `onnxscript>=0.5.4`, `wandb>=0.22.3`, `tensorboard>=2.20.0`, `torchrunx>=0.3.4`. |
| GPU need | The README requires an NVIDIA GPU for training. The docs recommend CUDA 12.4 or newer. |
| CUDA variants | Extras `cu128` and `cpu` select the torch index. |
| Headless support | `train.py` sets `MUJOCO_GL=egl`. `play.py` selects the viser viewer when `DISPLAY` is not set. |

## Quickstart

Run all commands from `/data/dust/user/oezkanay/src/ethz-course-2026/third_party/mjlab-agility`.
The repo uses `uv`. A pixi recipe is not found in repo.

Install (source: `docs/source/installation.rst` Method 2, `Makefile`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mjlab-agility
uv sync
```

List the tasks (source: `pyproject.toml` `[project.scripts]`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mjlab-agility
uv run list_envs
```

Train the simplest task (source: `README.md`; the logger field is in `src/mjlab/rl/config.py`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mjlab-agility
uv run train Mjlab-Velocity-Flat-Digit-V3 \
  --env.scene.num-envs 2048 \
  --agent.max-iterations 12000 \
  --agent.logger tensorboard
```

The README command has no `--agent.logger` flag. The default logger is `wandb`.

Play the shipped checkpoint (source: `src/mjlab/scripts/play.py`, field `checkpoint_file`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mjlab-agility
uv run play Mjlab-Velocity-Flat-Digit-V3 \
  --checkpoint-file logs/rsl_rl/digit_velocity_flat/2026-03-16_11-29-21/model_11999.pt \
  --viewer viser
```

Check the task without a policy (source: `README.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/mjlab-agility
uv run play Mjlab-Velocity-Flat-Digit-V3 --agent zero
```

| Flag | Default | Purpose |
|---|---|---|
| `--env.scene.num-envs` | task config | Number of parallel worlds. |
| `--agent.max-iterations` | 30000 for Digit tasks | PPO iterations. |
| `--agent.logger` | `wandb` | `wandb` or `tensorboard`. |
| `--agent.upload-model` | true | Upload `.pt` and `.onnx` files to wandb on save. |
| `--agent.resume`, `--agent.load-run`, `--agent.load-checkpoint` | false, `.*`, `model_.*.pt` | Resume from a local run. |
| `--gpu-ids` | `[0]` | GPU list or `all`. More than one GPU starts `torchrunx`. |
| `--video` | false | Record videos to `<run>/videos/train`. |
| `--wandb-run-path` (play) | none | Download the checkpoint from wandb. |

| Output | Location |
|---|---|
| Run directory | `logs/rsl_rl/<experiment_name>/<YYYY-MM-DD_HH-MM-SS>[_run_name]/`, relative to the working directory. |
| Experiment names | `digit_velocity_flat` (flat tasks), `digit_velocity` (rough task). |
| Checkpoints | `model_<iteration>.pt`, each 50 iterations (`save_interval=50`). |
| ONNX | `<timestamp>.onnx` in the run directory. The runner writes it again at each save. |
| Config and source snapshot | `params/env.yaml`, `params/agent.yaml`, `git/commit.txt`, `git/clean.patch`, `snapshot/`. |
| Logs | TensorBoard event file in the run directory, or a wandb run in `wandb/`. |

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| ONNX export | `VelocityOnPolicyRunner.save` exports with `torch.onnx.export`, opset 18, `dynamo=False`. |
| ONNX metadata | `joint_names`, `joint_stiffness`, `joint_damping`, `default_joint_pos`, `command_names`, `observation_names`, `action_scale`, `run_path`. |
| Export failure | The runner prints a warning. Training continues. |
| Domain randomization | `velocity_env_cfg.py` events: `push_robot`, `foot_friction`, `encoder_bias`, `base_com`. |
| Observation noise | Uniform noise on actor observation terms. Each task also has a play config (`play=True`). |
| Load variant | `Mjlab-Velocity-Flat-Digit-V3-Load` fixes a bar between the hands of the robot. |
| Real-robot code | Not found in repo. |
| Target hardware | Agility Digit V3 (model only). A hardware interface is not found in repo. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The default logger is `wandb`. `scripts/run_docker.sh` warns of a blocking wandb prompt. | Add `--agent.logger tensorboard`. As an alternative, set a wandb API key before the job. |
| `play` without `--checkpoint-file` requires `--wandb-run-path`. | Give `--checkpoint-file` for local runs. |
| `uv run demo` calls `Mjlab-Tracking-Flat-Unitree-G1`. This fork does not register that task. | Do not use `demo` as the install check. Use `uv run list_envs`. |
| `demo` also downloads files from `storage.googleapis.com`. | Ignore the demo on compute nodes. |
| The run directory is relative to the working directory. | Start the job from the repo root, or from a scratch directory. |
| `train.py` records `git diff` output and copies modified files. | Run inside the git checkout. Commit changes before a long job. |
| `--gpu-ids` holds indexes into the existing `CUDA_VISIBLE_DEVICES` list. | Keep the default `[0]` for a one-GPU Slurm allocation. |
| `--gpu-ids None` selects the CPU. | Request a GPU in the Slurm job and keep the default. |
| `--video` renders with EGL (`MUJOCO_GL=egl`). The Dockerfile installs `libegl-dev`. | Leave `--video` off if the node has no EGL library. |
| The viser viewer needs a browser. The Dockerfile exposes port 8080. | Forward the port with SSH. |
| `uv sync` fetches `mujoco-warp` from GitHub and wheels from NVIDIA and PyTorch indexes. | Run the install on a node with internet. |
| Tracking code needs a motion file or a wandb registry artifact. | Not applicable here. The fork registers no tracking task. |
| The repo ships 89 MB in `logs/` and 129 MB in `wandb/`. | Keep new runs outside these directories if the checkout must stay clean. |
| Docker is the documented cluster method. Slurm instructions are not found in repo. | Use `uv sync` in user space. No root is necessary. |
| V100 support of the `cu128` torch wheels is not found in repo. | Test on an H200 or L40S node first. |
