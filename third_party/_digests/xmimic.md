# xmimic

## Overview

XMimic trains one whole-body motion-tracking policy for the Unitree G1 humanoid.
It is a JAX rebuild of the BlinkMimic world-model trainer (SuperMimic method).
The author is Nico Bohlinger; the paper is by Nico Bohlinger and Jan Peters (2026).
Upstream URL: `https://github.com/nico-bohlinger/xmimic.git`.
The code license is MIT (`LICENSE`).
The LAFAN1 motion data and trained checkpoints are CC BY-NC-ND 4.0, non-commercial only (`README.md`).

## Core Architecture

```mermaid
flowchart LR
    D["data/lafan1_g1: 40 LAFAN1 clips"] --> M["motion.py: reference frames and goals"]
    X["assets/g1/scene.xml + meta.json"] --> S["sim.py: 4096 MuJoCo Warp worlds via MJX"]
    M --> S
    S -->|transitions| B["buffer.py: replay buffer on GPU"]
    B --> W["world model fit: 5 batches per iteration"]
    B --> P["policy update: backprop through 32 imagined steps"]
    W --> P
    P -->|EMA policy| S
    P --> C["log_dir/ckpt_NNNNNN.npz"]
    C --> E["evaluate.py: 40 clips x 4 replicas"]
    E --> R["log_dir/eval_jax_r4.csv"]
    C --> Q["tools/rollout_cpu.py: MuJoCo C on CPU"]
```

| Directory | Role |
|---|---|
| `train.py` | Entry point. It sets the XLA defaults and selects the layout. |
| `xmimic/config.py` | All options. Each dataclass field is a `--name value` flag. |
| `xmimic/sim.py`, `mdp.py`, `motion.py`, `kin.py` | Simulator, task (observation, reward, termination), motion library, kinematics. |
| `xmimic/algorithm.py` | Reference training iteration. |
| `xmimic/fast.py`, `fast_nets.py` | Fast learner with bf16 matmuls (default `--learner fast`). |
| `xmimic/single_gpu.py`, `multi_gpu.py` | The `1GPU` layout and the 2 to 4 GPU layouts. |
| `xmimic/runtime.py` | Logging, background checkpoint writer, compile helpers. |
| `xmimic/evaluate.py` | Batched JAX evaluator with the BlinkMimic protocol. |
| `assets/g1/` | G1 scene and metadata. The meshes are not in the repo. |
| `tools/` | Data download, figures, CPU rollout, GIF render, BlinkMimic converter. |
| `tests/` | CPU equivalence tests of the fast learner. |
| `results/` | Evaluation files behind the published numbers. |

## Key Facts

| Item | Value |
|---|---|
| Simulator and physics backend | MuJoCo Warp through MJX (`xmimic/sim.py`). 50 Hz control, 4 substeps of 5 ms. |
| Learning method and library | World model plus policy backprop through imagined rollouts (SuperMimic recipe). Pure JAX. |
| Robots / tasks / datasets | Unitree G1, 29 joints (`assets/g1/meta.json`). Task: track 40 LAFAN1 clips. Dataset: `lvhaidong/LAFAN1_Retargeting_Dataset`. |
| Python version | 3.11 (`requirements.txt`, `README.md`). |
| Main dependencies | `jax==0.7.2`, `jaxlib==0.7.2`, `jax-cuda12-plugin==0.7.2`, `mujoco==3.17.0`, `mujoco-mjx==3.17.0`, `mujoco-warp==3.17.0`, `warp-lang==1.19.0`, `numpy==2.4.6`. |
| GPU need | 1 to 4 NVIDIA GPUs with CUDA 12. Published numbers use H100 NVL. Minimum VRAM: not found in repo. |
| Headless support | Yes. Training and evaluation do no rendering. Only `tools/render_gif.py` needs OpenGL. |

## Quickstart

Run all commands from the repo root.

1. Install the dependencies (source: `README.md`, "How to run").

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xmimic
pip install -r requirements.txt
```

2. Download the 40 clips and the G1 meshes (source: `README.md`, `tools/download_data.sh`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xmimic
bash tools/download_data.sh
```

3. Train on one GPU (source: `README.md`, `train.py`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xmimic
python train.py --log_dir runs/1gpu
```

4. Evaluate all checkpoints of the run (source: `README.md`, `xmimic/evaluate.py`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xmimic
python -m xmimic.evaluate runs/1gpu
```

5. Train on four GPUs (source: `README.md`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xmimic
python train.py --layout AWLP --log_dir runs/awlp
```

6. Play one checkpoint on the CPU (source: `README.md`, `tools/rollout_cpu.py`).

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/xmimic
python tools/rollout_cpu.py runs/awlp/ckpt_002000.npz --out rollout.npz
```

| Output | Location | Source |
|---|---|---|
| Checkpoints | `<log_dir>/ckpt_NNNNNN.npz`, one per 100 iterations (`--ckpt_every`). | `xmimic/runtime.py`, `xmimic/config.py` |
| Checkpoint content | EMA policy (`enc`, `dec`), observation and goal normalizers, JSON metadata. | `xmimic/runtime.py` `export_policy` |
| Training log | `<log_dir>/train_log.csv`, one row per 50 iterations (`--log_every`). | `xmimic/runtime.py` `RunLog` |
| Run config | `<log_dir>/args.json` and `<log_dir>/compile.json`. | `xmimic/single_gpu.py` |
| Evaluation | `<log_dir>/eval_jax_r4.csv`. The script prints the time to target. | `xmimic/evaluate.py` |
| Default `log_dir` | `runs/xmimic`. Default `motion_dir` is `data/lafan1_g1`. | `xmimic/config.py` |
| Experiment tracker | No wandb or TensorBoard code exists. | grep of the repo |

## Sim-to-Real Path

| Item | What the repo gives |
|---|---|
| Domain randomization | Robot geom friction U(0.3, 1.2), torso CoM offset, joint encoder offsets of 0.01 rad (`assets/g1/meta.json`, `xmimic/sim.py`). |
| Friction caveat | The floor keeps friction 1.0, so the randomization acts only in [1.0, 1.2] (`xmimic/sim.py` docstring). |
| Observation noise | Uniform noise on q, qd, angular velocity, gravity and reference orientation (`xmimic/mdp.py` `NOISE`). |
| Reset perturbation | Random pose and velocity offsets at reset (`meta.json` key `dr`). |
| Sim-to-sim check | `tools/rollout_cpu.py` runs the policy in the MuJoCo C simulator on the CPU. |
| Export | NumPy `.npz` checkpoints only. ONNX or TorchScript export: not found in repo. |
| Interop | `tools/xmimic_to_blink.py` converts checkpoints to the BlinkMimic PyTorch format. It needs the BlinkMimic environment. |
| Real-robot code | Not found in repo. |
| Hardware | Unitree G1 model only. Real G1 driver or SDK bridge: not found in repo. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The repo has no `pixi.toml`. | Create a Python 3.11 pixi environment. Then run the pip command inside it. |
| The PyPI Warp wheel needs NVIDIA driver 580 or newer (`README.md`). | Run `nvidia-smi` on the node. With an older driver, install `warp_lang-1.19.0+cu12` from the Warp releases. |
| `tools/download_data.sh` uses `curl` against Hugging Face. | Run it on a login node with network access before the Slurm job. |
| `data/` and `assets/g1/assets/meshes/` are absent in this clone. | Run the download step first. `train.py` reads `data/lafan1_g1`. |
| The JAX compile cache goes to `~/.cache/xmimic/jax`. | Set `JAX_COMPILATION_CACHE_DIR` to a scratch path if the home quota is small. |
| First compile takes 2 to 3 minutes; later runs load in about 20 seconds. | Keep the cache directory between jobs. |
| JAX preallocates 90 % of GPU memory (`XLA_PYTHON_CLIENT_MEM_FRACTION=0.9`). | Request an exclusive GPU. Set the variable lower to share a GPU. |
| Layouts `FP1`, `AL` and `AWL` need CUDA MPS (`nvidia-cuda-mps-control -d`). | Use `1GPU`, `FP`, `ALP` or `AWLP` if the cluster forbids MPS. |
| Multi-GPU layouts expect 2 to 4 GPUs on one node. | Request all GPUs on one node, for example `--gres=gpu:4`. |
| Kernel gains target Hopper GPUs (`README.md`, "Hardware"). | Expect the published speed on H200 only. L40S and V100 results: not found in repo. |
| Default `--iterations 3500` ends the run; `--max_minutes` stops by time. | The paper runs use `--iterations 100000 --max_minutes 6.2`. |
| `njmax 256` overflows a few times per run and drops constraint rows. | Set `--njmax 500` for BlinkMimic parity at about 7 % lower physics speed. |
| `tools/render_gif.py` defaults to `MUJOCO_GL=glfw`. | Set `MUJOCO_GL=egl` on a headless node. |
| Checkpoints derive from LAFAN1 (CC BY-NC-ND 4.0). | Do not use the trained policies commercially. |
| The policy tracks only the 40 training clips. | New motions need new retargeted clips in the same format in `--motion_dir`. |
