# physical-ai-studio

## Overview

Physical AI Studio trains, benchmarks and exports robot policies from demonstrations.
Intel Open Edge Platform wrote it. Upstream: `https://github.com/open-edge-platform/physical-ai-studio.git`.
License: Apache-2.0. A paper for the repo itself is not found in repo.
The repo has two parts: the `physicalai-train` library and the Studio web application.
A separate Runtime package (`openvinotoolkit/physicalai`) owns the `physicalai` CLI host and robot deployment.

## Verified in This Project (2026-11-12)

The training library runs on the cluster with `uv`. The Slurm script is `slurms/physicalai_fit.sh`.

| Step | Result |
|---|---|
| Install | `pixi exec uv sync --extra cu128 --extra loggers --frozen --managed-python --python 3.12` in `library/`. 9.7 GB. |
| Versions | torch 2.11.0+cu128, lerobot 0.6.0, physicalai 0.4.1.dev5, physicalai-train 0.3.0. |
| Dataset | `lerobot/pusht`: 206 episodes, 25,650 frames, 10 fps, 96 x 96 image, 2-D state and action. |
| Training | ACT ran 300 steps on an H200 node (Slurm 25766180) and wrote `last.ckpt`. |
| Benchmark | `physicalai benchmark` ran 3 PushT episodes: success 0.0, mean reward 48.8. Expected after 300 steps. |
| Export | `physicalai export --backend onnx` wrote `act.onnx`, `act.onnx.data` and `manifest.json`, 134 MB. |
| Full run | Slurm 25766181, 70,000 steps. Result not available at the time of writing. |

| Failure met | Cause | Fix in the script |
|---|---|---|
| `Cannot reach https://huggingface.co/... offline mode is enabled` | LeRobot asks the Hub for the dataset version, also with a full local cache. | Do not set `HF_HUB_OFFLINE=1`. |
| `OSError: libavutil.so.56` | `torchcodec` needs a system FFmpeg. The nodes have none. | `--data.init_args.video_backend pyav`. |
| No checkpoint after a short run | Lightning saves at the end of an epoch, about 800 steps. | A `ModelCheckpoint` with `every_n_train_steps`. |
| 3.5 minutes before the first step | The datamodule computes quantile statistics for all 206 episodes at each start. | None. Expect the delay. |

The V100 limit applies here too: the cu128 wheel lists `sm_75` as its oldest architecture.

## Core Architecture

```mermaid
flowchart LR
    L[Leader arm] --> UI[Studio UI + FastAPI backend]
    C[Cameras: USB, RealSense, Basler, GenICam, IP] --> UI
    UI -->|teleoperation, record episodes| D[LeRobot v3 dataset]
    HF[Hugging Face LeRobot dataset] --> DM[LeRobotDataModule]
    D --> DM
    DM --> T[Lightning Trainer: physicalai fit]
    T --> CK[last.ckpt]
    CK --> B[physicalai benchmark: PushT, LIBERO, RoboCasa]
    CK --> E[physicalai export: OpenVINO, ONNX, Torch, ExecuTorch]
    E --> IM[InferenceModel]
    IM --> RT[Runtime: physicalai run --config runtime.yaml]
    RT --> F[Follower arm]
```

| Directory | Role |
|---|---|
| `library/src/physicalai/` | `physicalai-train`: data, policies, train, benchmark, export, inference, gyms, CLI subcommands. |
| `library/configs/` | Training and benchmark YAML configs (`physicalai/`, `lerobot/`, `benchmark/`). |
| `library/docs/`, `library/notebooks/` | Library guides and notebooks. |
| `application/backend/` | FastAPI backend: robots, cameras, datasets, training jobs, remote trainer. |
| `application/ui/` | React frontend. |
| `application/docker/` | Docker Compose files and `setup-devices.sh`. |
| `application/cloudformation/` | AWS remote trainer templates. |
| `application/docs/` | User guides: installation, environment setup, recording, training, deployment. |
| `skills/` | Agent skills for users and contributors. |

## Key Facts

| Item | Value |
|---|---|
| Task solved | Imitation learning workflow: record, train, benchmark, export, deploy. |
| Model / method | ACT, Pi0.5, SmolVLA, MolmoAct2, RLDX-1, XR0, Cosmos3. LeRobot wrappers have configs for Diffusion and GR00T. |
| Inputs and outputs | Input: LeRobot dataset (camera images, robot state, task text). Output: Lightning checkpoint and exported policy folder. |
| Datasets in configs | `lerobot/pusht`, `lerobot/aloha_sim_transfer_cube_human`, SO101, ALOHA and DROID configs under `library/configs/physicalai/`. |
| Benchmarks | PushT, LIBERO (`libero_10`), RoboCasa (`atomic_seen`). |
| Python version | Library: >=3.12, <3.15. Backend: >=3.13, <3.14. UI: Node.js v24. |
| Main dependencies | lightning >=2.6.6, lerobot[dataset] ==0.6.0, openvino >=2026.4, peft >=0.20.0, physicalai >=0.4.1.dev0,<0.5, transformers >=5.15.1,<5.16.0 (VLA extras), torch >=2.11,<2.12 (backend), torchcodec ==0.11.1 (backend). |
| GPU need | CPU, Intel XPU or NVIDIA CUDA 12.8. AWS sizing note: ACT and SmolVLA on a 16 GB T4, Pi0.5 on a 48 GB L40S. |
| Supported robots (curated plugins) | SO101 Follower, SO101 Leader, Bimanual SO101 Follower, Bimanual SO101 Leader. |
| | Trossen WidowX AI Follower and Leader. Trossen Bimanual WidowX AI Follower and Leader. |
| | ReBot B601 DM Follower, ReBot B601 RS Follower. |
| | Star Arm 102-LD Leader, Star Arm 102-HD Leader, Star Arm 102-FL Follower. |
| | LeRobot Robot Plugin: robots discovered from LeRobot (the manifest lists no fixed types). |
| Supported cameras | USB camera, Intel RealSense, Basler, GenICam, IP camera. |

## Quickstart

Install the library (source: `README.md`).

```bash
pip install 'physicalai-train[cu128]'
```

Install the library from source (source: `library/README.md`).

```bash
git clone https://github.com/open-edge-platform/physical-ai-studio.git
cd physical-ai-studio/library
uv venv
source .venv/bin/activate
uv sync --extra cu128 --extra all
```

Train, benchmark and export (source: `README.md`). Run from `library/`.

```bash
physicalai fit \
  --config configs/physicalai/act/pusht/default.yaml
physicalai benchmark \
  --config    configs/benchmark/pusht.yaml \
  --policy    physicalai.policies.ACT \
  --ckpt_path experiments/lightning_logs/version_0/checkpoints/last.ckpt
physicalai export \
  --policy     physicalai.policies.ACT \
  --ckpt_path  experiments/lightning_logs/version_0/checkpoints/last.ckpt \
  --backend    openvino \
  --output_dir exports/act
```

Checkpoints go to `library/experiments/lightning_logs/`. The exported policy goes to `library/exports/act`.

Run a policy on a robot from a Runtime project (source: `README.md`).

```bash
physicalai run --config runtime.yaml
```

Start the Studio UI with Docker (source: `README.md`). The UI opens at `http://localhost:7860`.

```bash
git clone https://github.com/open-edge-platform/physical-ai-studio.git
cd physical-ai-studio/application/docker
cp .env.example .env
./setup-devices.sh --cuda
docker compose up -d
```

Start the Studio backend without Docker (source: `application/docs/01-installation.md`). Run from `application/`.

```bash
cd backend
cp .env.example .env
uv run --extra cuda physicalai-studio serve
```

Start the UI (source: `application/docs/01-installation.md`). The UI opens at `http://localhost:3000`.

```bash
cd ui
npm install
npm run start
```

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| Supported arms | SO101, Bimanual SO101, Trossen WidowX AI, Trossen Bimanual WidowX AI, ReBot B601, Star Arm 102. |
| Default plugins | The backend depends on `physicalai-so101-plugin` and `physicalai-trossen-plugin`. Other plugins install from the Plugins page. |
| SO101 setup | The UI has a wizard for motor setup, calibration and verification. |
| Trossen setup | Enter the arm IP addresses. Verify the connection before you save. |
| Cameras | USB, RealSense, Basler, GenICam, IP. The docs use 640 x 480 at 30 FPS. |
| LeRobot integration | `lerobot[dataset]==0.6.0` is a core dependency. Studio imports and records LeRobot v3 datasets. |
| Data recording | Teleoperation with a leader and a follower in the UI. The docs advise 50 episodes or more. |
| Rerun visualization | Not found in repo. The UI shows camera feeds and a robot visualization. |
| Simulation | PushT, LIBERO and RoboCasa gyms. A MuJoCo plugin (`sim-e2e` extra) runs end-to-end tests. |
| Deployment in Studio | Models screen, Run model. Backends: PyTorch and OpenVINO, on GPU or CPU. |
| Deployment runtime | `InferenceModel("./exports/act")` in Python, or `physicalai run` from the Runtime package. |
| Remote training | An SSH trainer host with Docker, or an AWS CloudFormation stack. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| Docker Compose needs root-level Docker. A Slurm node has none. | Use the library CLI on the cluster. Run Studio on the workstation next to the robot. |
| The robot and cameras must attach to the backend host. | Record on the workstation. Copy the LeRobot v3 dataset to the cluster for training. |
| The SSH remote trainer needs passwordless sudo and Docker on the host. | Do not register a Slurm node as a trainer. Submit `physicalai fit` in a batch job. |
| The application trainer accepts only `act`, `pi05` and `smolvla`. | Train MolmoAct2, RLDX-1, XR0 and Cosmos3 with the library CLI. |
| The library needs `ffmpeg`. The docs install it with `sudo apt-get`. | Add `ffmpeg` from conda-forge to the pixi environment. |
| The native backend needs `libusb`, `libgl1` and `libclang-dev` from `apt-get`. | Install the backend only on a machine where you have root. |
| `uv sync` pulls `physicalai` from a pinned git revision. | Give the build node internet access. Or use the PyPI package `physicalai-train`. |
| `[tool.uv]` sets `exclude-newer = "7 days"`. | Expect resolver errors for fresh releases. Use the committed `uv.lock`. |
| The extras `cpu`, `cu128` and `xpu` conflict. | Select exactly one. Use `cu128` on NVIDIA nodes. |
| RoboCasa does not resolve in the main environment. | Run `bash library/scripts/benchmark/install_robocasa.sh`. It makes `.venv-robocasa`. |
| The benchmark and the MuJoCo tests render frames. | Use EGL on a headless node. The docs measured OSMesa near 2 FPS. |
| Pi0.5, SmolVLA and other Hub policies download gated weights. | Export `HF_TOKEN`. Download to the cache on a login node first. |
| Default ACT config sets `accelerator: gpu`, `devices: 1`, `max_steps: 70000`. | Override trainer keys on the command line, for example `--trainer.max_epochs 200`. |
| GPU memory runs out. | Pass `--data.train_batch_size 8`. |
| A PushT policy does not run on a physical robot. | Train on data from your own arm. Write a matching Runtime config. |
| The docs open the UI at `localhost:7860` (Docker) or `localhost:3000` (native). | Use an SSH tunnel if the backend runs on a remote machine. |
| Plugin installation needs a Studio restart. | Restart the backend after each plugin install. |
