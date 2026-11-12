# ml-halo

## Overview

HALO is a perceptive whole-body motion stack for the Unitree G1 humanoid.
Apple wrote it. The paper is "Perceptive Humanoid Motion from Simulation" (arXiv 2611.06908).
Upstream: `https://github.com/apple-aiml-research/ml-halo.git`.
License: Apple sample-code license in `LICENSE` (personal, non-exclusive; no patent grant).
The repo holds data generation, generator training, tracker training and deployment code.
The repo ships no weights, no dataset and no motion clips.

## Core Architecture

```mermaid
flowchart LR
    A[scene_gen: Infinigen + Blender bake] --> C[render: Isaac Sim, OAK-1W fisheye FPV]
    B[motion_gen: Kimodo + motion_check] --> C
    B --> S[specs: g1_qpos.npy, plan.npy]
    C --> D[dataset: parquet + mp4 + meta]
    D --> G[generator: Qwen3.5-2B + DiT, flow matching]
    S --> T1[tracker Phase 1: PPO experts in Isaac Lab]
    T1 --> T2[Phase 2: DAgger distillation]
    T2 --> T3[Phase 3: multi-critic PPO]
    T3 --> O[policy.onnx]
    G -->|150-frame motion plan| R[tracker node, 50 Hz joint targets]
    O --> R
    R --> M[MuJoCo sim-to-sim]
    R --> H[Unitree G1, Jetson Orin NX, TensorRT]
    P[orchestrator: language + image to subtasks] --> G
```

| Directory | Role |
|---|---|
| `datagen/` | Synthetic data pipeline: scenes, motions, renders, stitch. |
| `generator/` | Vision-language motion generator: training and open-loop evaluation. |
| `tracker/training/` | Isaac Lab tasks, three training phases, ONNX export. |
| `tracker/data/` | CSV to NPZ motion conversion and a viewer. |
| `tracker/deploy/` | Python deployment: MuJoCo and real G1. |
| `tracker/deploy_cpp/` | Real-time C++ deployment with TensorRT. |
| `orchestrator/` | Subtask planner on a local MLX model. |
| `system/` | Closed-loop launchers `run_sim.py` and `run_real.py`, ZMQ nodes, web viewer. |
| `assets/` | G1 URDF and MJCF, push box, lab sofa, bedroom scenes. |

## Key Facts

| Item | Value |
|---|---|
| Task solved | Language and egocentric image to whole-body humanoid motion, sim to real. |
| Model / method | Generator: frozen or fine-tuned Qwen3.5-2B plus an 8-layer DiT decoder with flow matching. Tracker: PPO experts, DAgger distillation, multi-critic PPO (rsl_rl). |
| Generator inputs and outputs | Input: one 224x224 RGB image and a text command. Output: 150 frames (5 s), 36 dimensions per frame. |
| Tracker inputs and outputs | Input: `obs` (1, 434), `policy_temporal` (1, 30, 166), optional `student_depth` (1, 1, 48, 84). Output: `actions` (1, 29) joint targets at 50 Hz. |
| Datasets | Self-generated `halo_sit_n50k` (50,000 episodes). LAFAN1 retargeted clips from `lvhaidong/LAFAN1_Retargeting_Dataset`. |
| Python version | Generator 3.10. Tracker and Isaac Lab 3.11. Scene generation 3.11. Motion generation 3.10. |
| Main dependencies | torch cu128 (tracker pins 2.7.0). transformers at commit `c14b7b9d`. flash-linear-attention 0.5.2. Isaac Sim 5.1.0. Isaac Lab 2.3.2. rsl-rl-lib >=5.5.1,<5.6. mujoco >=3.2. Blender 5.2.0. Infinigen `892947be`. Kimodo `58e78189`. |
| GPU need | Generator configs assume 64 GPUs at batch 80. Phase 1: 8192 envs on one GPU. Phase 3: 4 GPUs x 4096 envs. Render: one NVIDIA RTX GPU. |
| Supported robots | Unitree G1 (29 DoF) only. No robot arm. |
| Supported sensors | Luxonis OAK-1W fisheye head camera (`oak1`), Intel RealSense D435i (IR stereo pair), G1 IMU, G1 odometry topic `rt/odommodestate`. |
| Onboard computers | Jetson Orin NX (tracker), Mac mini (generator and orchestrator). |

## Quickstart

Generator install and training (source: `generator/README.md`). Run from `generator/`.

```bash
bash setup.sh
conda activate halo_generator
python scripts/train.py --config configs/qwen3_5_2b_dit_vision_frozen.yaml
```

Outputs go to `training.checkpoint_dir`, default `./checkpoints_qwen2b_dit_vision_frozen`.
`$HALO_OUTPUT_DIR` overrides that directory.

Generator open-loop evaluation (source: `generator/README.md`). Outputs go to `eval_output/`.

```bash
python scripts/eval_openloop.py --checkpoint checkpoints_qwen2b_dit_vision_frozen/best_model.pt \
    --config configs/qwen3_5_2b_dit_vision_frozen.yaml --episode_idx 1004 --max_start_frames 48
```

Tracker install (source: `tracker/training/README.md`). Run from `tracker/`.

```bash
conda create -n tracker python=3.11
conda activate tracker
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 --index-url https://download.pytorch.org/whl/cu128
pip install "setuptools<80" wheel && pip install --no-build-isolation flatdict==4.0.1
pip install isaacsim[all,extscache]==5.1.0 isaaclab[isaacsim,all]==2.3.2 --extra-index-url https://pypi.nvidia.com
pip install "rsl-rl-lib>=5.5.1,<5.6"
pip install -e training/source/halo_tracker
export OMNI_KIT_ACCEPT_EULA=YES
```

Tracker Phase 1 training (source: `tracker/README.md`).

```bash
python training/scripts/rsl_rl/train.py --task Halo-MotionTracking-Robot_Only-PreRL --headless \
    --motion_data_folder data/g1_processed/robot_only/lafan --run_name lafan
```

Checkpoints go to `logs/rsl_rl/motion_tracking_scene_prerl/<timestamp>_<run_name>/model_<iter>.pt`.

MuJoCo sim-to-sim inference (source: `tracker/deploy/README.md`). Run from `tracker/`.

```bash
pip install -e ".[deploy]"
export MUJOCO_GL=egl
cd deploy/g1
python deploy_mujoco.py --config configs/g1_v2_depth.yaml --policy_path ../models/g1/depth_policy.onnx \
    --motion <motion.csv> --headless
```

Data generation, one shard per step (source: `datagen/README.md`). Run from `datagen/`.

```bash
export HALO_S3_ROOT=/data/halo
launch/run_stage.sh scene_gen single --shard 0 --num-shards 300 LIGHT_GAIN=2.0
launch/run_stage.sh gen --shard 0 --num-shards 250
launch/run_stage.sh render --shard 0 --num-shards 250
python -m render.stitch --mode stitch --source-prefix $HALO_S3_ROOT/halo_sit_n50k
```

All data generation outputs go under `$HALO_S3_ROOT`.

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| Supported arms | Not found in repo. The only robot is the Unitree G1 humanoid. |
| Cameras | OAK-1W fisheye for the generator. RealSense D435i for the depth student. |
| Depth on robot | D435i IR pair to LiteAnyStereo (TensorRT) to 84x48 depth. See `tracker/deploy_cpp/docs/depth.md`. |
| Sim-to-real method | System-identified G1 model, explicit PD actuator, latency randomization, domain randomization, depth corruption. |
| Sim-to-sim check | `deploy_mujoco.py` runs the ONNX policy on the identified MJCF model. |
| Real deployment, Python | `tracker/deploy/g1/deploy_real.py` over Ethernet with `unitree_sdk2py` and CycloneDDS 0.10. |
| Real deployment, C++ | `deploy_g1_real` on the Jetson Orin NX with PREEMPT_RT and TensorRT. |
| Closed loop | `system/halo_system/scripts/run_real.py --motiongen --orchestrator --web`. |
| LeRobot integration | No LeRobot dependency. `datagen/render/dataset_writer.py` writes a LeRobot-style `features` block in `meta/info.json`. |
| Data recording on hardware | Not found in repo. |
| Rerun visualization | Not found in repo. The viewer is a web page on port 8090 (`--web`). |
| Safety | Stale-state and NaN guards latch damping. SELECT on the remote is the emergency stop. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| `generator/setup.sh` calls `sudo apt-get` for `libegl1`, `libgl1`, `ffmpeg`. | The script only warns on failure. Supply EGL and ffmpeg from conda-forge or cluster modules. |
| All install paths use conda, not pixi. | Rebuild the environment in pixi from `generator/requirements.txt` and the pins in `setup.sh`. |
| Generator configs assume 64 GPUs and global batch 5120. | Raise `training.accumulation_steps` or lower `data.batch_size`. |
| `data.data_dir` defaults to an `s3://` placeholder. | Set a local directory. Set `streaming_chunk_size: 0`. |
| No dataset ships. | Run the three `datagen` steps first, or stop here. |
| Step 3 render expects the Isaac Lab container `nvcr.io/nvidia/isaac-lab:2.3.0` with Docker. | Use the pip install route in `datagen/README.md`. Point `ISAACLAB_SH` at the stand-in script. |
| The stand-in script path is `/opt/isaaclab.sh`. Step 1 installs Blender to `/opt/blender52`. | Set `BLENDER_DIR`, `INFINIGEN_ROOT`, `INFINIGEN_ENV` and `ISAACLAB_SH` to user paths. |
| Datagen setup scripts run `apt-get` as root. | Pass `--no-setup` to `launch/run_stage.sh`. Install the tools by hand. |
| NVIDIA driver R595 crashes Isaac Sim 5.1. | Check the node driver with `nvidia-smi`. The README names R580. |
| Render needs an NVIDIA RTX GPU. | Choose an RTX-class node. The repo does not name the V100. |
| Isaac Sim asks for the EULA on first launch. | Export `OMNI_KIT_ACCEPT_EULA=YES`. |
| Headless MuJoCo depth camera fails without EGL. | Export `MUJOCO_GL=egl`. Pass `--headless`. |
| Motion generation needs gated `meta-llama/Meta-Llama-3-8B-Instruct`. | Accept the license. Export `HF_TOKEN`. |
| `run_sim.py` runs offline. | Download `Qwen/Qwen3.5-2B` to the Hugging Face cache on a login node first. |
| The orchestrator model runs on MLX, Apple silicon only, 32 GB RAM. | Use the `single_task/` configs on Linux. They keep the orchestrator off. |
| Only `sit_on_chair` has training data from `datagen/`. | Other tasks need data that the repo does not include. |
| Push-box clips need a box trajectory that no tool produces. | Delete the `object_pushbox` entry from `teacher_registry_scene.yaml`. |
| `pip` reports a version conflict between `isaaclab` and `rsl-rl-lib`. | Ignore it. The README calls it expected. |
| The web interface has no authentication. | Keep `--host 127.0.0.1`. Use an SSH tunnel. |
