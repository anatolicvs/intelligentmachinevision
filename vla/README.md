# URDF-to-VLA Integrated Lab (`vla/`)

This directory brings **end-to-end Vision-Language-Action (VLA) development** into
`intelligentmachinevision`. It rigorously digests
[`third_party/urdf2vla`](https://github.com/momoiorg-repository/urdf2vla/tree/5aff381214fb6ba0682a0ea535d503f8cabf0883) (full digest:
`third_party/_digests/urdf2vla.md`) and
connects it seamlessly with:

- `robot_control_mdps/` — Damped Least Squares (DLS) IK, quintic
  minimum-jerk splines, joint PID torque control, and the SO-100 / SO-101 arm model.
- [`isaac-sim/`](../isaac-sim) — TurtleBot3 Lime URDF (with RealSense D435 optical frame) and
  Isaac Sim 6.2 Singularity conventions. Also Slurm GPU partition rules and macOS Rerun/WebRTC viewing.
- [`imitation_learning/`](../imitation_learning) & `sim/research_notes/03_vla_and_robot_foundation_models.md` — `BasePolicy` action chunking (ACT), rectified flow-matching action experts (GR00T N1.7 / $`\pi_0`$ / SmolVLA), temporal ensembling, and LeRobot v2.1 datasets.
- [`integrations/robodojo/`](../integrations/robodojo) — decoupled policy-server / simulator-client evaluation architecture.
- [`integrations/openpi/`](../integrations/openpi/README.md) — the openpi model itself, opened up step by step: tokens, mask, denoising steps, cache, data path, LoRA probe.
- [`lingbot_vla/`](lingbot_vla/README.md) — LingBot-VLA opened up. One call of the 4.2-billion-weight RoboTwin checkpoint in its steps. Experiments with steps, cameras, prompt and state. A small model with the same parts runs live in a marimo notebook.
- [`nemotron_vla/`](nemotron_vla/README.md) — Nemotron-VLA end to end on one GPU: RADIO and Nemotron features, the upstream MetaWorld result repeated, then the SO-101 arm in MuJoCo with a PPO expert, demonstrations and a VLA server. Measured: why the VLA ignores left and right, and the fix (40/40).
- `third_party/_digests/gr00t-2.md` — GR00T 2 (NVIDIA, 2026-11). Its weights are not public.
  Three of its algorithms run as tested code in [`vla_lab/gr00t2_methods.py`](vla_lab/gr00t2_methods.py).
  They are Bradley-Terry Elo for A/B policy comparison, GRPO advantages with memory, and visual-steering marks.
  Test: `third_party/mujoco_playground/.venv/bin/python -m pytest -q vla/tests/test_gr00t2_methods.py` (12 passed).
- `third_party/_digests/iclr26_vla.md` — "State of VLA Research at ICLR 2026" (M. Reuss, blog post, 2025) and openpi.
  Four claims of the post run as tested lessons: benchmark error bars, action-chunk tokenizers, discrete diffusion decoding, openpi inference.
  Lesson D also runs `pi05_droid` on real DROID frames (open-loop prediction with controls).
  See [Section 6](#6-iclr-2026-vla-lessons-vla_lab--tools).
- `third_party/_digests/compvla.md` — CompVLA (Seoul National University and Microsoft Research Asia, CoRL 2026).
  Each action also holds a stiffness and a virtual displacement. Its weights and its controller are not public.
  The label rule and the control law run as tested code in [`vla_lab/compvla_methods.py`](vla_lab/compvla_methods.py).
  See [Section 7](#7-compvla-lesson-stiffness-as-an-action).

Everything is **GPU-first** and engineered for an **HPC cluster**. **Slurm**
schedules the GPUs, and **Singularity** (`singularity-ce 4.5.1`) replaces Docker.
**Remote viewing on macOS** uses SSH tunnels: Rerun 3D web viewer, Viser `urdf2vla view`,
TensorBoard, and Isaac Sim WebRTC.

---

## 1. End-to-End Architecture (Dual-Track: Immediate Twin + Full Singularity GR00T N1.7)

```mermaid
flowchart LR
    subgraph PROJ["Existing Project Foundations"]
        RCM["robot_control_mdps/<br/>DLS IK, Quintic, PID, SO-100"]
        ISM["isaac-sim/<br/>TurtleBot3 Lime URDF + D435<br/>+ Singularity / macOS Tunnel"]
        IL["imitation_learning/<br/>Action Chunking BasePolicy"]
    end
    subgraph LAB["vla/ Integrated Lab (vla_lab/ + tutorials/01..06)"]
        T1["01–02: URDF Anatomy, ReachChecker,<br/>DROID Cams & Physics Gates"]
        T2["03–04: Scripted HDF5 v2 Collection<br/>-> LeRobot v2.1 + hold_tail Proof"]
        T3["05–06: GPU Flow-Matching vs ACT,<br/>Offline release_check & ZMQ Eval"]
        T1 --> T2 --> T3
    end
    subgraph MAX["Cluster: Singularity + Slurm (Zero Docker)"]
        ARENA["urdf2vla_arena.sif<br/>Isaac Sim 6.2 + Isaac Lab Arena 3.0<br/>(GPU class rtx: L40S|RTX6000|A6000)"]
        GROOT["urdf2vla_gr00t.sif<br/>NVIDIA Isaac GR00T N1.7 (3B)<br/>(GPU with >=44 GB VRAM)"]
        ARENA <-->|"ZMQ 127.0.0.1:port"| GROOT
    end
    subgraph MAC["Remote Viewing on macOS (vla/tools/vla_tunnel.sh)"]
        RR["Rerun 3D Web Viewer (:9100)"]
        VS["urdf2vla view Viser (:8080)"]
        WR["Isaac Sim WebRTC (:8211/:49100)"]
    end
    RCM --> T1
    ISM --> T1
    IL --> T3
    T1 -.->|"singularity_urdf2vla.py"| ARENA
    T2 -.->|"LeRobot v2.1 + modality.json"| GROOT
    T3 --> RR
    ARENA --> WR
    T1 --> VS
```

Why two tracks behind one unified schema?
- **Track 1 — Runnable Tutorials (`vla/tutorials/01..06`):** Runs today on GPU or CPU. Directly imports upstream `third_party/urdf2vla/src` (`urdf.parser`, `urdf.analysis`, `urdf.cameras`, `gr00t.episodes`, `gr00t.droid`, `gr00t.modality`, `failures`). Trains real PyTorch **Flow-Matching VLA** (GR00T N1.7 / $`\pi_0`$ rectified flow DiT) and **ACT Action-Chunking** policies end-to-end. Generates verified LeRobot v2.1 datasets, figures, and Rerun `.rrd` files in minutes.
- **Track 2 — Full Singularity `urdf2vla` + GR00T N1.7 (`vla/singularity/` + `vla/tools/singularity_urdf2vla.py`):** Runs the **unmodified** upstream `third_party/urdf2vla` pipeline (`import_robot` → `collect_dataset` → `convert_dataset` → `train_vla` → `evaluate_vla`). It runs on RTX/48 GB+ GPU nodes and uses Singularity instead of Docker.

---

## 2. Runnable Tutorial Curriculum (`vla/tutorials/`)

| # | Script | Phase & Concepts Explained | Bridges With | Automated Proof (`--test`) |
|---|---|---|---|---|
| 01 | [`01_urdf_anatomy_and_reach.py`](tutorials/01_urdf_anatomy_and_reach.py) | **Phase 1a:** URDF tree parsing, mimic joints, "never guess" questions. Host DLS `ReachChecker` table shifting for long SimReady grippers. DROID 3-cam vs URDF REP 103 camera auto-discovery. | `third_party/urdf2vla`, `isaac-sim/` (`turtlebot3_lime.urdf`), `robot_control_mdps/` (`so100_pos_ctrl.xml`) | Parses Franka (7-DoF), Dual Franka (14-DoF), Lime (6-DoF + D435), SO-100 (5+1-DoF); proves +22 cm gripper shifts table inward ≥ 4 cm. |
| 02 | [`02_control_ik_splines_and_checks.py`](tutorials/02_control_ik_splines_and_checks.py) | **Phase 1b–2a:** DLS IK + quintic minimum-jerk splines + joint PID vs step jumps. `urdf2vla` physics gates: `joint_limits_hold`, `grasp_hold`, `grasp_opening` at 8 vs 32 vs 64 solver iterations, `ik_direction`. | `robot_control_mdps/exercises/ex1.py` & `ex2.py`, `isaac-sim/tutorials/01` | Proves quintic spline cuts peak joint speed vs step jump; untuned `iters=8` fails contact gates while `iters=32/64` pass all checks. |
| 03 | [`03_scripted_collection_and_gates.py`](tutorials/03_scripted_collection_and_gates.py) | **Phase 2:** 8-phase `ScriptedPickPlaceExpert` + `TargetIntegrator` (`max_lead` clamp). Multi-object tabletop (`apple`, `lime`, `pear`, `color_cube` → `klt_bin`), 3-cam DROID RGB, HDF5 v2 (`rot_xyzw`), 3 integrity gates | `urdf2vla/sim/collect.py`, `teleop.py`, `tools/serve_recordings.py` | Collects 40/40 demos; passes `camera_frames_updated`, `first_frame_fresh`, and `label_replay` (`0.0 rad` + bin placement); exports `.rrd`. |
| 04 | [`04_groot_dataset_and_tail_padding.py`](tutorials/04_groot_dataset_and_tail_padding.py) | **Phase 3a:** HDF5 v2 → LeRobot v2.1 + GR00T N1.7 `meta/modality.json` & `urdf2vla_modality_*.py` (both **native** and **DROID `eef_9d`** layouts). Mathematical proof of `hold_tail` fixing `never_released`. | `urdf2vla/gr00t/{convert,modality,droid,episodes}.py`, `physical-ai-studio` | Proves unpadded DROID (`H=40`) FAILS `gripper_timing` (`40/40` unlearnable), padded DROID & native PASS (`0/40`); DROID 6D rotation ortho `< 1e-4`. |
| 05 | [`05_train_vla_flow_matching_vs_act.py`](tutorials/05_train_vla_flow_matching_vs_act.py) | **Phase 3b (GPU-first):** Trains **FlowMatchingVLA** (GR00T / $`\pi_0`$ rectified-flow DiT with $`K=8`$ Euler steps) & **ActionChunkingVLA** (ACT). Uses GR00T relative-arm + absolute-gripper encoding. Live `release_check` ablation. | `imitation_learning/hw3/model.py`, `sim/research_notes/03_vla...md`, `urdf2vla/gr00t/release_check.py` | Both padded VLAs converge & PASS offline `release_check` (`16/16 = 100%`); unpadded `H=36` ablation fails (`0/16 = 0%`) despite low loss! |
| 06 | [`06_closed_loop_vla_eval_and_bridge.py`](tutorials/06_closed_loop_vla_eval_and_bridge.py) | **Phase 4:** Live ZeroMQ REQ/REP policy server (`127.0.0.1`), `--replay` sanity check, `_check_absolute` guard. `H_exec=4/8` & ACT temporal ensembling ablation, `urdf2vla.failures` taxonomy, Rerun `.rrd` export | `urdf2vla/gr00t/{server,client}.py`, `urdf2vla/failures.py`, `integrations/robodojo/` | `--replay` succeeds; FlowMatching ZMQ achieves `75%` (`6/8`) and ACT `100%` (`8/8`) on unseen multi-object spawns; exports 3D `.rrd` + 3-cam strip. **These two results are not distinguishable** with 8 trials each. The 95 % interval of the difference is -12.0 to 59.1 points (`difference_interval(8, 8, 6, 8)`, [Lesson A](#6-iclr-2026-vla-lessons-vla_lab--tools)). |

---

## 3. Quickstart: Run & Verify Immediately

From the repository root:

```bash
# Recommended Python env (already installed: torch, mujoco, pydantic, h5py, pyarrow, rerun-sdk, lerobot):
PY=third_party/mujoco_playground/.venv/bin/python

# 1. Verify BOTH upstream urdf2vla (81 passed) and our integrated vla/ suite:
PYTHONPATH=third_party/urdf2vla/src "$PY" -m pytest -q third_party/urdf2vla/tests
"$PY" -m pytest -q vla/tests

# 2. Run all 6 tutorials end-to-end with automated --test proofs, figures & .rrd exports:
"$PY" vla/tutorials/01_urdf_anatomy_and_reach.py --test
"$PY" vla/tutorials/02_control_ik_splines_and_checks.py --test
"$PY" vla/tutorials/03_scripted_collection_and_gates.py --test
"$PY" vla/tutorials/04_groot_dataset_and_tail_padding.py --test
"$PY" vla/tutorials/05_train_vla_flow_matching_vs_act.py --test
"$PY" vla/tutorials/06_closed_loop_vla_eval_and_bridge.py --test

# (All 6 tutorials and vla/tests ALSO run in the default pixi environment via `pixi run`!)
```

---

## 4. GPU-First Cluster Playbook (Slurm + Singularity)

### GPU Class & VRAM Rules (Verified on Our Cluster)

| Workload | VRAM / Feature Need | GPU Class of `tools/submit.sh` (Marker `# imv-gpu`) | Notes |
|---|---|---|---|
| **Login node (`V100-PCIE-32GB`)** | Host CLI, `urdf2vla view`, pytest, light CPU twin | Interactive (no `sbatch`) | **Never run PyTorch CUDA here** — `torch 2.14+cu130` lacks `sm_70` kernels (`select_device("auto")` guards safely). |
| **VLA Tutorials (`vla/tutorials/01..06` GPU) & ACT/SmolVLA** | Ampere/Ada/Hopper GPU | class `default`: `A100\|L40S\|H100\|H200` | `slurms/vla_pipeline.sh` & `slurms/vla_train_groot.sh` (`ENGINE=vla_lab`). |
| **Isaac Lab Arena 3.0 Sim & Data Collection (`urdf2vla_arena.sif`)** | **RTX ray-tracing**, ≥16 GB VRAM, driver ≥580 | class `rtx`: `L40S\|RTX6000\|A6000` | The driver on our cluster is `580.178.04` (satisfies CUDA 13 / Isaac Sim 6.2). |
| **GR00T N1.7 Fine-Tuning (`urdf2vla_gr00t.sif`)** | **≥44 GB VRAM** (~41.9 GB peak) + **≥75 GB free disk** | class `default` with `--constraint="$IMV_GPU_CONSTRAINT_80GB"` | Each checkpoint is ~24 GB; script verifies VRAM & free disk preflight. |
| **Closed-Loop GR00T + Arena Eval (`evaluate_vla`)** | **RTX** + ~12.4 GB VRAM (co-hosted ZMQ) | class `rtx`: `L40S\|RTX6000\|A6000` | Both `.sif` containers share localhost `127.0.0.1:<free_port>` automatically. |
| **ICLR 2026 VLA Lessons A–D ([Section 6](#6-iclr-2026-vla-lessons-vla_lab--tools))** | Ampere/Ada/Hopper GPU. Lesson D: 17.7 GB VRAM for both openpi checkpoints + 23.3 GB of checkpoints on disk | class `default`: `A100\|L40S\|H100\|H200` | `slurms/vla_iclr26_lessons.sh` & `slurms/vla_openpi_check.sh`. The pixi module of one GPU partition is 0.56.0 and cannot read `pixi.lock` version 7 (job 26014744). The lessons script now tests each pixi and takes one that can (0.83.0). If none can, it stops in the first seconds with a clear message. |

### Singularity Containers (Replacing `third_party/urdf2vla/docker/`)

| Image in `$SIF_DIR` (default `~/containers/`) | Recipe | Upstream Equivalent | Approx. Size |
|---|---|---|---|
| `urdf2vla_arena.sif` | [`singularity/urdf2vla_arena.def`](singularity/urdf2vla_arena.def) | `urdf2vla/isaaclab_arena:b9e37c5` (Isaac Sim 6.2 + Isaac Lab 3.0 + Arena) | ~38 GB |
| `urdf2vla_gr00t.sif` | [`singularity/urdf2vla_gr00t.def`](singularity/urdf2vla_gr00t.def) | `urdf2vla/gr00t:23ace64` (Isaac-GR00T N1.7 + `h5py`/`pydantic`/`pyyaml`) | ~26 GB |

### Submit GPU-First Slurm Jobs

```bash
# Run from the repository root.

# 0. One-time: accept nvidia/Cosmos-Reason2-2B on Hugging Face and log in on a login node:
third_party/mujoco_playground/.venv/bin/hf auth login

# 1. One-time: build Singularity containers (on a node with internet & >= 120 GB scratch):
bash vla/singularity/build_containers.sh all
# or: tools/submit.sh --export=ALL,TARGET=all slurms/vla_build_sif.sh

# 2. Run the full vla/ tutorial pipeline GPU-accelerated (works today without .sif):
tools/submit.sh --partition="$IMV_GPU_PARTITION" --constraint="$IMV_GPU_CONSTRAINT" \
    --export=ALL,MODE=tutorials,NUM_DEMOS=40,EPOCHS=50 slurms/vla_pipeline.sh

# 3. Run upstream urdf2vla Phases 1-3a on Franka inside Singularity on an RTX node:
tools/submit.sh --export=ALL,MODE=urdf2vla,PROJECT=$HOME/vla_projects/franka,NUM_DEMOS=50 \
    slurms/vla_pipeline.sh

# 4. Fine-tune GR00T N1.7 on a >=44 GB GPU (L40S / A100-80GB / H100 / H200):
tools/submit.sh --constraint="${IMV_GPU_CONSTRAINT_80GB:?set it in your site file}" \
    --export=ALL,ENGINE=gr00t,PROJECT=$HOME/vla_projects/franka,DATASET=demos,MAX_STEPS=10000 \
    slurms/vla_train_groot.sh

# 5. Evaluate GR00T N1.7 (or --replay sanity check) in closed-loop Isaac Lab Arena on RTX:
tools/submit.sh --export=ALL,MODE=eval,PROJECT=$HOME/vla_projects/franka,REPLAY=1 slurms/vla_eval_view.sh
tools/submit.sh --export=ALL,MODE=eval,PROJECT=$HOME/vla_projects/franka,MODEL=training/franka_demos/checkpoints/checkpoint-10000 slurms/vla_eval_view.sh
```

> **Tip — Dry-run Singularity dispatch anytime without containers:**
> `third_party/mujoco_playground/.venv/bin/python vla/tools/singularity_urdf2vla.py --dry-run evaluate_vla --project projects/franka --replay --dataset demos`

---

## 5. Viewing Cluster Runs Remotely on macOS

Heavy simulation and VLA training stay on the cluster. Your MacBook opens a thin SSH tunnel via [`tools/vla_tunnel.sh`](tools/vla_tunnel.sh) (fully compatible with [`isaac-sim/tools/macos_tunnel.sh`](../isaac-sim/tools/macos_tunnel.sh)):

| View Mode | Best For | Cluster Slurm Command | macOS Tunnel & URL |
|---|---|---|---|
| **1. Rerun 3D Web Viewer** *(works today!)* | 3D robot arm, TCP trajectory, KLT bin, object path, 3-cam DROID RGB streams, gripper/lift curves | `tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=rerun,RUN_DIR=vla/outputs slurms/vla_eval_view.sh` | `./vla_tunnel.sh <node> rerun` → `http://localhost:9100` |
| **2. Viser (`urdf2vla view`)** *(works today!)* | Interactive 3D URDF joints, TCP axes, collision meshes, DROID camera frustums, answering questions | `tools/submit.sh --partition="$IMV_CPU_PARTITION" --constraint="" --export=ALL,MODE=viser,PROJECT=$HOME/vla_projects/franka slurms/vla_eval_view.sh` | `./vla_tunnel.sh <node> viser` → `http://localhost:8080` |
| **3. Isaac Sim WebRTC LiveStream** | Live RTX viewport for `launch_sim` or keyboard teleop | `tools/submit.sh --export=ALL,MODE=webrtc,PROJECT=$HOME/vla_projects/franka slurms/vla_eval_view.sh` | `./vla_tunnel.sh <node> webrtc` → WebRTC Client `127.0.0.1` |
| **4. TensorBoard** | Loss & reward curves | `pixi run tensorboard --logdir "$HOME/vla_runs" --port 6006` | `./vla_tunnel.sh <node> tensorboard` → `http://localhost:6006` |

---

## 6. ICLR 2026 VLA Lessons (`vla_lab/` + `tools/`)

Source: the blog post "State of VLA Research at ICLR 2026" (M. Reuss) and the one repository that it links, openpi.
Full digest with the paper table (58 sources, code and license of each): `third_party/_digests/iclr26_vla.md`.
Each lesson tests **one claim of the post** with code, tests and a measured number.
All numbers are ours, measured on 2026-11-28 on A100 nodes. First run: Slurm jobs 26014806 and 26014788.
Second run: jobs 26015965 and 26015966 (lesson C, 20,000 steps), 26016177 (real DROID frames), 26016179 (openpi tests with FFmpeg).
The JSON files are in [`figures/iclr26/`](figures/iclr26/).

| Lesson | Library & Tool | Concepts Explained | Claim of the Post | Measured Result |
|---|---|---|---|---|
| **A** | [`vla_lab/benchmark_stats.py`](vla_lab/benchmark_stats.py), [`tools/iclr26_benchmark_ci.py`](tools/iclr26_benchmark_ci.py) | Wilson interval of a success rate, interval of a difference, exact power, trials needed, CALVIN chain length | 99 % vs 98 % on LIBERO does not help | `495/500` vs `490/500` is **not distinguishable**. A 1-point gap near 99 % needs 2,319 trials per policy for 80 % power. 22 tests. |
| **B** | [`vla_lab/action_chunk_tokenizers.py`](vla_lab/action_chunk_tokenizers.py), [`tools/iclr26_action_tokenizers.py`](tools/iclr26_action_tokenizers.py) | 256 bins vs FAST-style DCT + byte-pair merge vs BEAST-style B-spline; the official FAST+ tokenizer on the same chunks | New tokenizers write an action chunk in few tokens | 1 s of UTokyo xArm motion: 70 tokens → 15.8 at error 0.0165 (range 2). Official FAST+: 17.6 tokens, the same error. 30 tests. |
| **C** | [`vla_lab/discrete_diffusion.py`](vla_lab/discrete_diffusion.py), [`tools/iclr26_discrete_diffusion.py`](tools/iclr26_discrete_diffusion.py) | Autoregressive vs masked discrete diffusion decoding; forward passes per chunk; two order rules | A few parallel passes replace one pass per token | Toy task, 32 tokens: random order reaches 98.1 % valid chunks in 12 passes (AR: 98.2 % in 32). "Surest first" needs 24. One pass: 0 %. 13 tests. Longer training does not help "surest first". After 20,000 steps it still has 34 to 39 % valid chunks from 6 to 16 passes. |
| **D** | [`tools/iclr26_openpi_check.py`](tools/iclr26_openpi_check.py), [`tools/openpi_fetch_checkpoint.py`](tools/openpi_fetch_checkpoint.py), [`tools/openpi_fetch_ffmpeg.py`](tools/openpi_fetch_ffmpeg.py) | openpi in a uv environment outside the repository; π0.5 flow matching vs π0-FAST token decoding. FFmpeg 7 libraries for `torchcodec` without root rights | The training code of the top RoboArena policies is public | `pi05_droid`: 82.7 ms per call. `pi0_fast_droid`: 237.4 ms. openpi tests: 58 passed with FFmpeg (57 passed, 1 failed without). The short training test of openpi is not stable here. Of 17 runs, 3 passed, 10 aborted and 4 stalled, with and without FFmpeg. |
| **D, part 2** | [`vla_lab/open_loop_eval.py`](vla_lab/open_loop_eval.py), [`tools/openpi_real_frames.py`](tools/openpi_real_frames.py) | Open-loop action prediction on real robot frames; controls (random-noise images, wrong instruction); trivial baselines; bootstrap interval over episodes | (the same claim: what does the public checkpoint predict on real data?) | `pi05_droid` on 40 DROID episodes, 320 frames: joint velocity error 0.119 (95 % interval 0.108 to 0.131). Random-noise images: 0.230. Wrong instruction: 0.165. Zero action: 0.160. Repeat the last recorded action: 0.131. This is an error, **not a success rate**, and the policy probably saw these episodes in training. 26 tests. |
| **E** | [`tools/libero_eval_client.py`](tools/libero_eval_client.py), [`tools/libero_eval_report.py`](tools/libero_eval_report.py), [`libero_eval/README.md`](libero_eval/README.md) | A real benchmark run: policy server, LIBERO client, Wilson interval against the published rate, repeat with a second seed | A success rate near the ceiling needs error bars | `pi05_libero` on LIBERO: 1,933/2,000 = 96.65 % (95.8 % to 97.4 %). Published: 96.85 %. **Not distinguishable.** Seed 8: 1,932/2,000. 37 tests. |

```bash
# Run from the repository root.
source tools/env.sh

# 1. Tests of lessons A-C on the login node (CPU): 71 passed, 2 skipped (the 2 need `transformers`)
pixi run --frozen python -m pytest -q -p no:cacheprovider \
    vla/tests/test_benchmark_stats.py vla/tests/test_action_chunk_tokenizers.py \
    vla/tests/test_discrete_diffusion.py vla/tests/test_rt_action_tokens.py

# 2. The same tokenizer tests against the official FAST code (openpi environment): 30 passed
"$IMV_DATA/openpi/venv/bin/python" -m pytest -q -p no:cacheprovider \
    vla/tests/test_action_chunk_tokenizers.py

# 3. Tests of lesson D, part 2 (open-loop tables, fetch tools): 22 passed, 4 skipped in pixi; 26 passed in the openpi environment
pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_open_loop_eval.py vla/tests/test_openpi_real_frames.py
"$IMV_DATA/openpi/venv/bin/python" -m pytest -q -p no:cacheprovider \
    vla/tests/test_open_loop_eval.py vla/tests/test_openpi_real_frames.py

# 4. Lessons A, B, C on one GPU node (11 min). One lesson only: --export=ALL,LESSONS=C
tools/submit.sh slurms/vla_iclr26_lessons.sh
#    Lesson C with longer training (6 min): the answer to "does the plateau of 'surest first' stay?"
tools/submit.sh --export=ALL,LESSONS=C,STEPS=20000,SEEDS=1,TAG=tune20k slurms/vla_iclr26_lessons.sh

# 5. Lesson D: FFmpeg setup + openpi tests + speed check + real DROID frames. The script header has the install commands.
tools/submit.sh slurms/vla_openpi_check.sh
#    Real DROID frames only (3 min):
tools/submit.sh --export=ALL,RUN_TESTS=0,RUN_CHECK=0 slurms/vla_openpi_check.sh
```

![Lesson A: error bars of success rates](figures/iclr26/lesson_a_benchmark_ci.png)

![Lesson B: tokens against reconstruction error](figures/iclr26/lesson_b_action_tokenizers.png)

![Lesson C: valid chunks against forward passes](figures/iclr26/lesson_c_discrete_diffusion.png)

![Lesson D, part 2: open-loop error of pi05_droid on real DROID frames, with controls](figures/iclr26/lesson_d_real_frames.png)

> **Lesson A applied to Tutorial 06:** ACT `8/8` vs FlowMatching `6/8`. The 95 % interval of the difference is -12.0 to 59.1 points.
> Eight trials per policy cannot rank the two policies.
>
> **Lesson B found a data trap:** action dimension 3 of the UTokyo xArm data is a roll angle near ±π. The stored value jumps between -π and π in 80 of 102 episodes.
> Wrap the angle before you tokenize it: the B-spline roll error falls from 0.1095 rad to 0.0026 rad.
>
> **Lesson D, part 2, how to read it:** the policy uses the images and the instruction. Each control makes the error larger.
> Over 15 steps it is a little better than "repeat the last recorded action" (0.119 against 0.131). On steps 1 to 8 that baseline is better (0.086 against 0.114).
> The baseline reads the operator's last action, and the policy never sees it. Two samples of the policy are 0.096 apart.
>
> **Not tested:** a success rate of `pi05_droid`. Open-loop error is not a success rate: the robot does not move, so no error builds up.
> We have no DROID frames that the policy did not see, no robot and no DROID simulation.
> For a closed-loop evaluation of `pi05_libero` on LIBERO, see [`libero_eval/README.md`](libero_eval/README.md).

### Lesson E: pi0.5 on LIBERO

Lesson E is the first real benchmark run of this folder: `pi05_libero` on 2,000 LIBERO trials. Full text: [`libero_eval/README.md`](libero_eval/README.md).
Seed 7: 1,933 successes, 96.65 % (95.8 % to 97.4 %). The published 96.85 % is not distinguishable. Seed 8: 1,932 successes.
Training path verified with 1,000 LoRA steps of pi0 on the LIBERO data (Slurm 26018133). This is no trained policy.

```bash
# Run from the repository root.
tools/submit.sh --array=0-3 slurms/vla_libero_eval.sh
pixi run --frozen python vla/tools/libero_eval_report.py --repeat vla/libero_eval/episodes_seed8
```

---

## 7. CompVLA Lesson: Stiffness as an Action

Source: "CompVLA: A Variable Compliance Vision-Language-Action Model for Contact-rich Manipulation" (Kim et al., CoRL 2026).
Paper: `research/compvla_2609.23614.pdf`. Official code: [`third_party/CompVLA`](https://github.com/compvla/CompVLA/tree/8393e22e01ee90cd884c8198a4151c9166aca34e) (Apache-2.0).
Full digest with the claim ledger: `third_party/_digests/compvla.md`.

A position-only action says where the tool goes. It does not say how hard the tool presses.
CompVLA adds a stiffness and a virtual displacement to each action, and a spring-damper controller executes them.
The trained weights and the controller are not public (checked 2026-11-30). This lesson tests the parts that need no weights.
The training of the official model on the released data is in [`integrations/compvla/`](../integrations/compvla/README.md).
All numbers are ours, measured on 2026-11-30 on a CPU. The JSON files are in [`figures/compvla/`](figures/compvla/).

| Check | Library & Tool | Claim of the Paper | Measured Result |
|---|---|---|---|
| **Labels** | [`vla_lab/compvla_methods.py`](vla_lab/compvla_methods.py), [`tools/compvla_lesson.py`](tools/compvla_lesson.py) `labels` | A rule turns the force of a demonstration into stiffness and displacement labels (App. B.2) | Our rule equals the official code on 400 released demonstrations: 100,492 frames, largest difference 0.0. Frames with an active force label: Erase 42.2 %, Pivot 18.1 %. Cup Dispense 68.2 %, Pick and Place 2.2 %. |
| **Control law** | [`vla_lab/compvla_methods.py`](vla_lab/compvla_methods.py), [`tools/compvla_lesson.py`](tools/compvla_lesson.py) `press` | Stiffness and displacement must act together (Table 2) | A 1 kg point mass on a wall, operator force 15 N. Stiff spring to the surface: 0.00 N. Both labels: 14.94 N. Fixed stiffness with the learned displacement: 37.13 N. |
| **Error bars** | [`vla_lab/benchmark_stats.py`](vla_lab/benchmark_stats.py), [`tools/compvla_lesson.py`](tools/compvla_lesson.py) `table` | 67.1 % average success against 54.4 % for the best baseline (Table 1) | Pivot: 44 of 60 against 27 of 60, **distinguishable** (10.8 to 43.6 points). Cup Dispense: 21 of 60 against 30 of 60, **not distinguishable** (-31.4 to 2.6 points). Table 3: 7 of 10 against 4 of 10, not distinguishable. |

```bash
# Run the commands in the root folder of the repository.
# 1. Tests with NumPy only: 29 passed, 3 skipped (the 3 need the official code and pandas)
pixi run --frozen python -m pytest -q -p no:cacheprovider vla/tests/test_compvla_methods.py

# 2. The same tests against the official code in third_party/CompVLA: 32 passed
pixi run --frozen -e pora python -m pytest -q -p no:cacheprovider vla/tests/test_compvla_methods.py

# 3. Error bars of the paper tables and the point mass on a wall (CPU, 20 s)
pixi run --frozen python vla/tools/compvla_lesson.py table press

# 4. The label rule on the released demonstrations (CPU, 3 min).
#    First unzip the four files of the data set into $IMV_DATA/compvla/raw_data/ (link: third_party/CompVLA/README.md).
pixi run --frozen -e pora python vla/tools/compvla_lesson.py labels
```

![CompVLA lesson: steady force of a point mass on a wall for four controllers](figures/compvla/press.png)

![CompVLA lesson: force, stiffness label and displacement label of one released demonstration](figures/compvla/labels.png)

> **How to read the first figure:** a demonstration records the tool on the surface. A stiff spring to that pose is slack: 0.00 N.
> The virtual displacement moves the target 75 mm into the wall. The soft spring of 200 N/m then gives 14.94 N.
> The same displacement with a stiff spring of 500 N/m gives 37.13 N: 2.5 times too much.
>
> **Not tested in this lesson:** a trained policy. The training runs in [`integrations/compvla/`](../integrations/compvla/README.md). Each success rate of the paper needs the robot.
> The point mass is no robot: it has no joints and no rotation.

---

## 8. SketchVLM: a Sketch Between Language and Action

[`sketchvlm.md`](sketchvlm.md) reads SketchVLM (arXiv 2604.22875) for VLA work. A VLM writes strokes on a grid over the image. A person can check the drawing before the robot moves.
The tested example in [`sketch_lab/`](sketch_lab/sketch.py) turns a sketch into waypoints and then into action chunks.

```bash
pixi run --frozen -e pora python -m pytest -q vla/sketch_lab   # 21 passed, 1 skipped
```

