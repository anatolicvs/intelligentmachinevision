# xsoma

## Overview

XSoma trains a Unitree G1 velocity-tracking locomotion policy on rough terrain.
It reimplements the Holosoma (Amazon FAR) G1 task in JAX and replaces the learner with a world model.
The author is Nico Bohlinger; the paper is by Nico Bohlinger and Jan Peters (2026).
Upstream URL: `https://github.com/nico-bohlinger/xsoma.git`.
The code license is MIT (`LICENSE`).
The Holosoma-derived task and the bundled G1 MJCF are Apache-2.0; the G1 model derives from Unitree BSD-3-Clause.

## Core Architecture

```mermaid
flowchart LR
    X["assets/g1_29dof.xml"] --> SC["scene.py + terrain.py: one height map per tile"]
    SC --> S["sim.py: 4096 MuJoCo Warp robots"]
    T["task.py: Holosoma rewards, terminations, commands"] --> S
    S -->|1 env step per iteration| B["buffer.py: replay buffer"]
    B --> W["world model fit: 3 batches"]
    B --> P["policy update x2: 48 imagined steps"]
    W --> P
    T -->|exact reward in imagination| P
    P -->|policy| S
    P --> C["log_dir/ckpt/NNNN.npz + .json"]
    C --> E["evaluate.py: 2048 robots, one 20 s episode"]
    E --> R["log_dir/eval.jsonl"]
```

| Directory | Role |
|---|---|
| `train.py` | Entry point. It sets JAX environment defaults and calls `xsoma.train.main`. |
| `xsoma/train.py` | `Config` dataclass, world model, imagination, training loop, checkpoint writer. |
| `xsoma/multi_gpu.py` | `--layout AL`: GPU 0 collects, the other GPUs update the policy. |
| `xsoma/task.py` | Holosoma task in JAX: observations, rewards, terminations, randomization constants. |
| `xsoma/sim.py`, `scene.py`, `terrain.py`, `kin.py` | MuJoCo Warp simulator, scene build, terrain tiles, kinematics. |
| `xsoma/evaluate.py` | Deterministic evaluation of XSoma and converted Holosoma checkpoints. |
| `assets/` | Holosoma G1 29-DoF MJCF. The visual meshes are not in the repo. |
| `docs/holosoma_task.md` | Line-by-line specification of the Holosoma task. |
| `tools/` | Holosoma baseline runner, checkpoint converter, checks, benchmarks, rollout, GIF render. |
| `tests/` | CPU equivalence tests against Holosoma, MuJoCo and the 1-GPU update. |
| `results/` | Evaluation files behind the published numbers. |

## Key Facts

| Item | Value |
|---|---|
| Simulator and physics backend | MuJoCo Warp through MJX (`xsoma/sim.py`, `requirements.txt`). |
| Learning method and library | World model plus policy backprop through 48 imagined steps. No critic. Pure JAX. |
| Robots / tasks / datasets | Unitree G1 29-DoF (`assets/g1_29dof.xml`). Task: Holosoma velocity tracking. Terrain: `mix` or `plane`. No dataset. |
| Reward presets | `fast_sac` (default, Holosoma `g1_29dof_fast_sac`) and `ppo` (Holosoma `g1_29dof`). |
| Python version | 3.11 (`requirements.txt`, `README.md`). |
| Main dependencies | `jax==0.7.2`, `jaxlib==0.7.2`, `jax-cuda12-plugin==0.7.2`, `mujoco==3.17.0`, `mujoco-mjx==3.17.0`, `mujoco-warp==3.17.0`, `warp-lang==1.19.0`, `numpy==2.4.6`. |
| GPU need | 1 or more NVIDIA GPUs with CUDA 12. Published numbers use H100 (95 GB). Minimum VRAM: not found in repo. |
| Headless support | Yes. Training and evaluation do no rendering. Only `tools/render_gif.py` needs OpenGL. |

## Quickstart

Run all commands from the repo root.

1. Install the dependencies (source: `README.md`, "How to run").

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xsoma
pip install -r requirements.txt
```

2. Train on one GPU for 15 minutes (source: `README.md`, `train.py`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xsoma
python train.py --log_dir runs/xsoma
```

3. Train on several GPUs for 5 minutes (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xsoma
python train.py --layout AL --minutes 5 --log_dir runs/xsoma_4gpu
```

4. Evaluate a run again (source: `README.md`, `xsoma/evaluate.py`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xsoma
python -m xsoma.evaluate runs/xsoma
```

5. Run the CPU task test (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xsoma
JAX_PLATFORMS=cpu python tests/test_task_holosoma.py
```

6. Record a rollout of the last checkpoint (source: `README.md`, `tools/rollout.py`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xsoma
python tools/rollout.py ckpt=$(ls runs/xsoma/ckpt/*.npz | tail -1)
```

| Output | Location | Source |
|---|---|---|
| Checkpoints | `<log_dir>/ckpt/NNNN.npz`, one per `--ckpt_minutes` (default 1.0) and one at the end. | `xsoma/train.py` `main` |
| Checkpoint content | EMA policy (`avg/...`) and live policy (`live/...`) as NumPy arrays. | `xsoma/train.py` `save_ckpt` |
| Checkpoint metadata | `<log_dir>/ckpt/NNNN.json` (iteration, times, env steps). | `xsoma/train.py` `save_ckpt` |
| Training log | `<log_dir>/log.jsonl`, one line per 50 iterations (`--log_every`). | `xsoma/train.py` |
| Run config | `<log_dir>/config.json`. | `xsoma/train.py` |
| Evaluation | `<log_dir>/eval.jsonl`. `train.py` evaluates each checkpoint after training (`--eval_n 2048`). | `xsoma/train.py`, `xsoma/evaluate.py` |
| Default `log_dir` | `runs/xsoma`. | `xsoma/train.py` `Config` |
| Experiment tracker | No wandb or TensorBoard code exists in the XSoma trainer. | grep of the repo |

## Sim-to-Real Path

| Item | What the repo gives |
|---|---|
| Mass randomization | Link masses times U[0.9, 1.2]; torso added mass U[-1, 3] kg (`xsoma/task.py`, `xsoma/sim.py`). |
| Friction randomization | Range (0.5, 1.25) in 64 buckets. Training applies it to the soles (`--sole_friction 1`). |
| Actuation randomization | PD gain scales per episode. Action delay of 0 or 1 policy step (`MAX_DELAY`). |
| Pushes | Each 5 to 10 s, a push overwrites the root xy velocity with up to 1 m/s. |
| Observation noise | The actor gets noisy observations; the simulator keeps a clean copy (`xsoma/sim.py` docstring). |
| Terrain | Holosoma `terrain_locomotion_mix` at scale 0.5, one height map per tile. |
| Policy interface | Holosoma observations, actions and PPO layer sizes (`README.md`). |
| Export | NumPy `.npz` checkpoints only. ONNX export: not found in repo. |
| Converter | `tools/holosoma_ckpt.py` converts Holosoma `.pt` to `.npz`. The reverse direction: not found in repo. |
| Real-robot code | Not found in repo. |
| Hardware | Unitree G1 29-DoF model only. The hip-roll motor limit is 88 N·m in the MJCF (`README.md`). |
| Simulator gap | XSoma matches Holosoma on MuJoCo, not on Isaac Sim (`README.md`, "Faithfulness and caveats"). |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The repo has no `pixi.toml`. | Create a Python 3.11 pixi environment. Then run the pip command inside it. |
| The PyPI Warp wheel needs NVIDIA driver 580 or newer (`README.md`). | Run `nvidia-smi` on the node. With an older driver, install `warp_lang-1.19.0+cu12` from the Warp releases. |
| Training needs no download. The collision geometry is all primitives. | Train offline. Skip `tools/download_meshes.sh` unless you render. |
| `tools/download_meshes.sh` fetches 19 MB from GitHub with `curl`. | Run it on a login node. Only `tools/render_gif.py` needs the meshes. |
| The JAX compile cache goes to `~/.cache/xsoma/jax`. | Set `--jax_cache` to a scratch path if the home quota is small. |
| JAX preallocates 90 % of GPU memory (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`). | Request an exclusive GPU. Set the variable lower to share a GPU. |
| The run stops by time (`--minutes 15`), not by iteration count. | Set the Slurm time limit above training time plus compile plus evaluation. |
| `train.py` evaluates all checkpoints after training. | Set `--eval_n 0` to skip it. Run `python -m xsoma.evaluate` later. |
| `--layout AL` uses every visible GPU; GPU 0 collects. | Set `--learners` or `CUDA_VISIBLE_DEVICES` to limit the GPUs. |
| Three GPUs run as fast as four but take two update steps (`README.md`). | Request 2 or 4 GPUs on one node for the best return per GPU. |
| MuJoCo Warp height-map collision fails far from the map centre in float32. | Keep the per-tile height maps of XSoma. Do not merge the terrain into one map. |
| The cuBLAS XLA flag targets Hopper GPUs and is neutral elsewhere (`xsoma/train.py`). | Expect the published speed on H200 only. L40S and V100 results: not found in repo. |
| `tools/render_gif.py` defaults to `MUJOCO_GL=glfw`. | Set `MUJOCO_GL=egl` on a headless node. |
| The Holosoma baselines need a separate Holosoma checkout and environment. | Set `HOLOSOMA` to the checkout. `tools/run_holosoma.sh` sets `WANDB_MODE=disabled`. |
| A policy trained with only noisy actions fails without noise after about 45 minutes. | Keep `--det_share 0.5` (the default). |
