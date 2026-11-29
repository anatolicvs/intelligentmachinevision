# urdf2vla

## Overview

`urdf2vla` is an end-to-end engineering pipeline that takes a robot's **URDF** (single- or dual-arm manipulator with a two-finger gripper) to a **checked pick-and-place environment in NVIDIA Isaac Sim 6.2 / Isaac Lab Arena 3.0**, records multi-camera demonstrations, converts them into **LeRobot v2.1** with NVIDIA **Isaac GR00T N1.7** modality configs, fine-tunes GR00T N1.7, and evaluates the trained Vision-Language-Action (VLA) policy in closed-loop simulation.

| Item | Value |
|---|---|
| Upstream | `https://github.com/momoiorg-repository/urdf2vla.git` |
| Commit | `5aff381` (branch `main`, PR #10) |
| License | Apache-2.0 (`LICENSE`; bundled Franka URDF & meshes Apache-2.0) |
| Documentation | <https://momoiorg-repository.github.io/urdf2vla/> |
| Local submodule | `third_party/urdf2vla/` |
| Project integration | `vla/` (runnable tutorials 01–06, `vla_lab/`, Singularity recipes, Maxwell GPU-first Slurm scripts, macOS remote viewing) |

Design philosophy:

1. **Single source of truth per robot.** End-effector links, arm joints, gripper open/close limits, mimic followers, TCP offset, approach/finger axes, and camera poses live exclusively in `generated/robot_config.yaml` and `generated/cameras.yaml`. Zero robot-specific code is written in simulation, teleoperation, conversion, or evaluation.
2. **Never guess ambiguous physical facts.** Anything the URDF cannot uniquely determine (multiple EE candidates, revolute finger open direction, missing gripper joints, non-`+x` front axis, upright zero pose) stops with `"status": "needs_input"` (exit code 2) and asks structured questions answered via `urdf2vla answer` or the browser viewer (`urdf2vla view`).
3. **Verify every engineering assumption before spending GPU hours.** Every phase runs automated physics, camera, replay, dataset, and checkpoint release checks (`joint_limits_hold`, `grasp_hold`, `grasp_opening`, `camera_frames_updated`, `first_frame_fresh`, `label_replay`, `gripper_timing`, `release_check`).

## Core Architecture

Upstream installs a lightweight host CLI (`pydantic`, `pyyaml`, `huggingface_hub`; optional `[view]` adds `viser`, `yourdfpy`, `trimesh`) and dispatches heavy stages into **two separate Docker containers**:
- **Simulation container (`urdf2vla-sim`):** `IsaacLab-Arena` (`b9e37c5`) / `IsaacLab 3.0.0` / `Isaac Sim 6.2.0` (Python 3.12, PhysX, RTX rendering, ~38 GB).
- **GR00T container (`urdf2vla-gr00t`):** `NVIDIA/Isaac-GR00T` N1.7 (`23ace64`, `/workspace/.venv`, ~26 GB) for dataset conversion, fine-tuning, and ZMQ policy serving.

On the **DESY Maxwell cluster** (EL9 / glibc 2.34, no Docker daemon, `singularity-ce 4.5.1`), `vla/singularity/` and `vla/tools/singularity_urdf2vla.py` run both containers as **Singularity `.sif` images** over localhost ZeroMQ without modifying the submodule.

```mermaid
flowchart LR
    subgraph HOST["Host / Login or Compute Node (Python CLI)"]
        URDF["URDF + project.yaml<br/>+ answers.yaml"]
        P1A["Phase 1a: inspect_robot<br/>configure_robot, configure_task<br/>configure_camera, configure_vla_interface"]
        VIEW["urdf2vla view<br/>(Viser 3D browser :8080)"]
        URDF --> P1A
        P1A -.-> VIEW
    end
    subgraph SIM["Simulation Container (urdf2vla_arena.sif, RTX GPU)"]
        P1B["Phase 1b: import_robot (URDF->USD)<br/>launch_sim (Arena Pick & Place)"]
        P2["Phase 2: setup_teleoperation<br/>collect_dataset / generate_mimic"]
        EVAL["Phase 4 Client: evaluate_vla<br/>(Closed-loop Arena Env + failure taxonomy)"]
        P1B --> P2
    end
    subgraph GROOT["GR00T N1.7 Container (urdf2vla_gr00t.sif, >=44 GB GPU)"]
        P3A["Phase 3a: convert_dataset<br/>HDF5 v2 -> LeRobot v2.1 + modality.json<br/>+ hold_tail padding + gripper_timing"]
        P3B["Phase 3b: train_vla<br/>GR00T N1.7 fine-tune (projector + DiT)<br/>+ offline release_check"]
        SRV["Phase 4 Server: urdf2vla.gr00t.server<br/>(ZeroMQ REQ/REP + msgpack)"]
        P3A --> P3B --> SRV
    end
    P1A --> P1B
    P2 -->|"datasets/demos.hdf5 (format 2)"| P3A
    SRV <-->|"ZMQ 127.0.0.1:port<br/>video + state + lang -> action chunk"| EVAL
```

| Directory in `third_party/urdf2vla/` | Role |
|---|---|
| `src/urdf2vla/urdf/` | Pure-Python URDF XML parser (`parser.py`), SE(3) kinematics (`kinematics.py`), semantic arm/gripper/mimic/EE/TCP analysis (`analysis.py`), pure-Python DLS reach checker (`reach.py`), REP 103 URDF camera discovery (`cameras.py`), STL/OBJ mesh resolver (`meshes.py`), and `package://` URDF normalizer (`normalize.py`). |
| `src/urdf2vla/schema/` | Pydantic schemas with provenance tracking (`urdf`/`user`/`inferred`/`default`/`simready`) and `rot_xyzw` quaternion contract (`robot.py`, `task.py`, `camera.py`, `vla.py`, `teleop.py`, `quat.py`). |
| `src/urdf2vla/skills/` | 13 CLI skill definitions (`robot.py`, `scene.py`, `vla.py`, `sim_decl.py`, `gr00t_decl.py`, `mimic.py`, `evaluate.py`). |
| `src/urdf2vla/sim/` | Isaac Lab 3.0 / Isaac Lab Arena builders (`arena/embodiment.py`, `scene.py`, `task.py`, `build.py`), URDF→USD import & SimReady Robot Assembler attachment (`import_robot.py`), physics gates (`physics_checks.py`), IK pose suggester (`pose_suggest.py`), `TargetIntegrator` & `ScriptedExpert`/`KitKeyboard`/`SocketKeyboard`/`MimicReplay` (`teleop.py`), HDF5 recorder (`collect.py`), and ZMQ eval client (`evaluate.py`). |
| `src/urdf2vla/gr00t/` | HDF5→LeRobot v2.1 converter (`convert.py`), `meta/modality.json` & `NEW_EMBODIMENT` generator (`modality.py`), DROID `eef_9d` + `OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT` converter (`droid.py`), tail padding & `gripper_timing` (`episodes.py`), GR00T N1.7 fine-tune launcher & job packer (`train.py`), offline `release_check.py`, ZMQ server wrapper & client (`server.py`, `client.py`). |
| `src/urdf2vla/runtime/` | `runtime.yaml` loader (`config.py`) and `docker exec` / `local` skill dispatcher (`dispatch.py`). |
| `src/urdf2vla/grippers.py`, `objects.py`, `failures.py` | Verified SimReady gripper specs (`robotiq_2f_85`, `ufactory_xarm`), measured object/container catalog (`apple`, `lime`, `pear`, `color_cube`, `cube`, `klt_bin`, `plastic_tray`), and evaluation failure taxonomy (`never_closed`, `missed_grasp`, `never_released`, `released_off_target`). |
| `examples/` | Ready-to-run projects: `franka` (bundled URDF+meshes), `crx3ia` (FANUC + SimReady Robotiq 2F-85), `dual_franka`, `dual_scorpion`, `openarm`. |
| `docker/` | Upstream `build.sh`, `run.sh`, `Dockerfile.gr00t`, `gr00t_entrypoint.sh`, `brev_setup.sh` (replaced by Singularity in `vla/singularity/`). |

## Complete 13-Skill Pipeline & Connections to This Project

| Phase | Skill | Runtime | Automated Checks | Connected Project Material (`intelligentmachinevision`) |
|---|---|---|---|---|
| 1 | `inspect_robot` | host | Mesh resolution, joint limit/effort sanity, ambiguity questions | `vla/tutorials/01_urdf_anatomy_and_reach.py`, `isaac-sim/` (`turtlebot3_lime.urdf`) |
| 1 | `configure_robot` | host | Provenance-tracked `robot_config.yaml`, normalized `build/robot.urdf`, TCP from collision meshes | `robot_control_mdps/` (SO-100 geometry), `vla/vla_lab/urdf_bridge.py` |
| 1 | `configure_task` | host | Host DLS `ReachChecker` shifts table inward if top-down wrist cannot reach; filters objects wider than gripper | `robot_control_mdps/exercises/ex1.py` (DLS IK), `vla/tutorials/01_urdf_anatomy_and_reach.py` |
| 1 | `configure_camera` | host | URDF REP 103 camera auto-discovery (`optical`=ROS `+z`, else world `+x`) or DROID 3-cam (`wrist`+`left`+`right`, 256×256) | PoRA Ch. 6 (`camera-models`), `isaac-sim/` D435 optical frame, `vla/tutorials/01_urdf_anatomy_and_reach.py` |
| 1 | `import_robot` | sim | 10 checks: `articulation_root`, `all_joints_driven`, `mimic_constraints_off`, `joint_name_match`, `bodies_exist`, `no_nan`, `default_pose_tracking`, `within_limits`, `gripper_motion`, `joint_limits_hold` | `isaac-sim/tutorials/01_lime_physics_and_control.py`, `vla/tutorials/02_control_ik_splines_and_checks.py` |
| 1 | `launch_sim` | sim | `camera_alive`, `camera_not_black`, `camera_mount`, `no_nan`, `object_on_table`, `asset_size`, `grasp_hold`, `grasp_opening` | `isaac-sim/` YCB collider tuning, `vla/tutorials/02_control_ik_splines_and_checks.py` |
| 2 | `configure_vla_interface` | host | Schema validation of `state`/`action` groups (`joint_position` + `gripper_scalar`) and `images` | `sim/research_notes/03_vla_and_robot_foundation_models.md`, `vla/vla_lab/dataset_pipeline.py` |
| 2 | `setup_teleoperation` | sim | `ik_direction:+x/+z/-y`, `action_label` (verifies recorded joint targets match IK-driven motion) | `robot_control_mdps/exercises/ex1.py` & `ex2.py` (IK + quintic + PID), `vla/tutorials/02_control_ik_splines_and_checks.py` |
| 2 | `collect_dataset` | sim | `camera_frames_updated` (0 frozen frames), `first_frame_fresh` (jump ratio < 4.0), `label_replay` (< 0.02 rad free-motion error) | `imitation_learning/`, `vla/tutorials/03_scripted_collection_and_gates.py` |
| 2 | `generate_mimic` | sim | Optional Isaac Lab Mimic multiplication (5–10 source demos → 75/100 Franka, 15/20 Dual Franka, 20/20 OpenArm) | `sim/research_notes/06_simulation_synthetic_data_sim2real.md` |
| 3 | `convert_dataset` | gr00t | `gr00t_loader`, `video_matches:<cam>` (MAE < 6.0), `gripper_timing` (with `hold_tail` padding of `horizon - 1` frames), `eef_9d_rotation` (DROID layout) | `third_party/physical-ai-studio` (LeRobot), `vla/tutorials/04_groot_dataset_and_tail_padding.py` |
| 3 | `train_vla` | gr00t | `finetune_args_valid` (via `tyro`), GPU ≥44 GB & disk ≥72 GB checks, post-train offline `release_check` (pass rate ≥ 50%) | `imitation_learning/hw3/model.py`, `slurms/physicalai_fit.sh`, `vla/tutorials/05_train_vla_flow_matching_vs_act.py` |
| 4 | `evaluate_vla` | host→gr00t+sim | `camera_frames_updated`, `_check_absolute` (catches relative-action misconfig), `--replay` sanity check, 4-class failure taxonomy | `integrations/robodojo/` (policy-server protocol), `vla/tutorials/06_closed_loop_vla_eval_and_bridge.py` |

## Key Facts & Upstream Verified Benchmarks

Measured upstream on a single **NVIDIA L40S (46 GB VRAM, driver 580.196.07)** with Isaac Lab 3.0.0 / Isaac Sim 6.2.0 / GR00T N1.7 (`23ace64`):

| Robot & Setup | Demos (Success / Attempts) | Training (10k steps, batch 32) | Offline `release_check` | Sim Eval (20 eps, `H_exec=16` @ 20 Hz) | HF Model / Dataset |
|---|---|---|---|---|---|
| **FANUC CRX-3iA + SimReady Robotiq 2F-85** (native 3-cam) | 50 / 59 (84.7%, 33 min, 5.5 GB VRAM) | 2 h 40 min, **41.9 GB VRAM**, from `GR00T-N1.7-DROID` | 10/10 | **20/20** (median 174 steps / 8.7 s, 15 mm from target; 10 min, 12.4 GB VRAM) | `umegan/urdf2vla-crx3ia-gr00t-n1.7` |
| **FANUC CRX-3iA + Robotiq 2F-85** (`--layout droid`, 2-cam) | Same 50 demos (×2 exterior cams = 100 eps) | 2 h 08 min, **40.9 GB VRAM** | 10/10 | **19/20** (1 `never_released` on pear) | — |
| **Franka Panda (URDF hand)** (native 3-cam) | 50 / 63 (79.4%, 30 min) | 2 h 42 min, **41.6 GB VRAM**, from `GR00T-N1.7-DROID` | 10/10 | **19/20** (1 `missed_grasp` on pear; median 194 steps / 9.7 s, 18 mm from target; 8 min) | `umegan/urdf2vla-franka-gr00t-n1.7` |
| **Dual Franka** (`examples/dual_franka`, 4-cam) | 8/11 scripted; Mimic 15/20 (0 mm idle hand drift) | Uses `GR00T-N1.7-3B` (2 arms) | — | 8/8 `--replay` | Bundled |
| **OpenArm v2.0** (`examples/openarm`, 3 URDF cams) | 8/10 scripted; Mimic 20/20 (0 mm idle hand drift) | Uses `GR00T-N1.7-3B` | — | 8/8 `--replay` | External URDF |

Resource footprint summary:
- **Training VRAM:** ~42 GB even with LLM (`nvidia/Cosmos-Reason2-2B`, gated on HF) and vision encoder frozen (`--no-tune-llm --no-tune-visual --tune-projector --tune-diffusion-model`). Hard threshold in `train.py`: **≥44 GB**.
- **Checkpoints & Disk:** Each GR00T N1.7 checkpoint is **~24 GB** (~11 GB weights + ~13 GB optimizer state); default `--save-total-limit 2` requires **~72 GB** free during save (`(limit + 1) * 24 GB`). Both containers together use ~64 GB (~38 GB Arena + ~26 GB GR00T); upstream recommends 150–300 GB free disk.

## Engineering Discoveries & Traps (Verified Upstream)

| Discovery | Measured Failure / Symptom | Built-in Fix & Guard in `urdf2vla` |
|---|---|---|
| **GR00T action-window truncation hides gripper release** | Model carries object to bin and **never opens** (0/3 eval) despite training loss dropping to 0.006! GR00T samples only starting steps `0..T-H` (`H=16` native or `40` DROID); if demo ends 13 steps after opening, "open" only appears past step `H_exec=16`. | `hold_tail()` appends `action_horizon - 1` copies of the final frame (open, stationary); checked pre-training by `gripper_timing` and post-training by offline `release_check`. |
| **DROID `video delta_indices=[-15, 0]` wrap-around** | With GR00T default `allow_padding=False`, negative indices in the first 15 steps wrap around to the *end* of the episode (and 15 steps at 20 Hz ≠ 1 s at 15 Hz). | `urdf2vla_droid_modality.py` patches `MODALITY_CONFIGS[DROID]["video"]` to `delta_indices=[0]`. |
| **PhysX `solver_position_iterations=8` lets fingers sink into objects** | Franka prismatic fingers closed to 23 mm on a 45 mm cube; SimReady Robotiq 2F-85 mimic constraints broke under load. | Default `solver_position_iterations = 32` (Franka opens to 44.8 mm); `64` for SimReady Robotiq 2F-85. Verified by `grasp_opening` and `grasp_hold`. |
| **SimReady Robotiq 2F-85 26 N·m max force pushes wrist off-target** | Mimic reaction forces inject ~35 N·m into J4/J5, dragging TCP 4 cm off command. | Cap grip effort to `8.0 N·m` (`grippers.py`), dropping wrist reaction to 1–2 N·m. |
| **Simplified URDF mimic grippers ignore joint limits in Isaac Sim 6.2** | `NewtonMimicAPI` / CRX simplified Robotiq left knuckle rotated to `-1.0/+2.3 rad` past `[0, 0.8]` despite passing open/close test. | `import_robot` disables PhysX mimic constraints for URDF grippers (driving all joints explicitly) and runs torque-push test `joint_limits_hold`; recommends `robot.gripper.simready: robotiq_2f_85`. |
| **Isaac Lab 3.0 quaternion convention switch** | Isaac Lab 3.0 uses `(x, y, z, w)` (`rot_xyzw`), whereas 2.x used `(w, x, y, z)`. | `urdf2vla_format: 2` in HDF5 attrs; rejects format 1 datasets; `accept_legacy_wxyz` warns & converts old YAML configs. |
| **Stale first frame & frozen cameras in headless rendering** | First frame after `env.reset()` shows previous episode; or camera buffer fails to update between steps, silently ruining VLA vision training. | Advance sim+render on startup before first reset; every step checks `camera_frames_updated` (0 identical frames during motion) and `first_frame_fresh` (jump ratio < 4.0). |
| **URDF camera frames sit inside robot link meshes** | OpenArm wrist camera sits 2 cm inside palm → all-black renders (`camera_not_black` fails). | Set `clipping_range[0] = 0.03 m` (`URDF_CLIP_NEAR`) for URDF cameras; compute lateral clearance from STL collision vertices for synthetic `wrist` preset. |
| **SimReady assets use `PhysX=Enabled` variant & instanceable prims** | Default Arena variant `Physics=physics` lacks colliders; Isaac Lab `rigid_props` silently skips instanceable prim children. | Request `{"PhysX": "Enabled"}`, unwrap instances before applying angular damping or `kinematic_enabled`, and measure real bbox offsets (`bottom`) & resting pose (`object_rest.json`) in `launch_sim`. |
| **Round fruit resting pose & replay determinism** | Upright SimReady apple tips over after ~2 s and rolls 10 cm; replaying from settled pose rolls differently by 1–2 cm, breaking open-loop replay. | Measure natural resting orientation once in `launch_sim`; record pre-settle `object_place_pose` in HDF5 `initial_state` so replay reproduces exact settling (10/10). |
| **Relative vs absolute action mismatch at eval time** | If a checkpoint trained with `ActionRepresentation.RELATIVE` returns raw deltas instead of unnormalized absolutes, arm snaps toward `0 rad`. | `_check_absolute()` aborts on call 1 if commanded joints are `< 0.05 rad` while current state is `> 0.2 rad`. |
| **Dual-arm massless common root splits articulation** | Importer creates 2 separate articulations → `Expected 1 prims at '/World/Robot', found 2`. | Require `<inertial>` on the shared root link of dual-arm URDFs. |
| **Isaac Lab `make_env` overwrites PyTorch RNG seed** | Seeding before `make_env()` has no effect on episode reproducibility. | Always call `torch.manual_seed(seed)` *after* `make_env()`. |
| **DCGM `nv-hostengine` occupies port `127.0.0.1:5555`** | Default GR00T ZMQ port collides on cloud/cluster nodes. | `urdf2vla.ports.free_port()` automatically picks the next free TCP port. |

## Cluster Adaptation (DESY Maxwell: Slurm + Singularity + GPU-First)

| Upstream Assumption | Maxwell Cluster Reality | Solution in `vla/` & `slurms/` |
|---|---|---|
| Docker + `nvidia-ctk` (`docker/build.sh`, `docker/run.sh`, `docker exec`) | EL9 (glibc 2.34), no Docker daemon, `singularity-ce 4.5.1-1.el9` installed | Singularity recipes `vla/singularity/urdf2vla_arena.def` & `urdf2vla_gr00t.def`, wrappers `run_sim.sh`/`run_gr00t.sh`, and zero-patch dispatcher `vla/tools/singularity_urdf2vla.py`. |
| Single workstation with 16–48 GB RTX GPU | Heterogeneous Slurm partitions: login node has **V100-32GB** (fails `cu130` & lacks RTX); `allgpu` has `L40S`/`RTX6000`/`A6000` (driver `580.178.04`); `maxgpu`/`hpcgwgpu` have `A100`/`L40S`/`H100`/`H200` | Split Slurm jobs cleanly: **RTX sim & eval** on `--partition=allgpu --constraint="L40S|RTX6000|A6000"`; **GR00T N1.7 training (≥44 GB)** on `--partition=maxgpu --constraint="L40S|A100|H100|H200"` (or `hpcgwgpu`) with live VRAM + CUDA kernel preflight. |
| Local `docker run` named volumes & `$HOME/.cache` | Read-only `.sif` squashfs + shared DUST storage `/data/dust/user/oezkanay/` | Writable cluster caches bound into containers: `/data/dust/user/oezkanay/.cache/{isaac_sim,huggingface,urdf2vla}` and `/data/dust/user/oezkanay/containers/*.sif`. |
| Local GUI / browser (`urdf2vla view`, WebRTC) | Headless compute nodes viewed from remote macOS laptop | `slurms/vla_eval_view.sh` + `vla/tools/vla_tunnel.sh` over SSH (`-L`): Rerun 3D web viewer (`:9100`), Viser `urdf2vla view` (`:8080`), TensorBoard (`:6006`), Isaac Sim WebRTC (`:8211`, `:49100`). |
| Immediate experimentation without waiting 2 h for 64 GB containers | Existing `pixi` + `third_party/mujoco_playground/.venv` work today | Dual-backend `vla/tutorials/01..06`: run immediately via `--backend twin` (real `urdf2vla` URDF analysis/reach/modality/timing + GPU PyTorch Flow-Matching & ACT + MuJoCo/analytical tabletop twin + Rerun `.rrd`), and switch seamlessly to `--backend isaac` / `singularity_urdf2vla.py` once `.sif` containers are built. |

## Verification

| Check | Status | Notes |
|---|---|---|
| Submodule added at `third_party/urdf2vla` | Verified | Commit `5aff381`, upstream `https://github.com/momoiorg-repository/urdf2vla.git`, clean working tree. |
| Upstream `urdf2vla` host test suite | Verified (`81 passed, 9 skipped` in 10.4 s) | Run with `PYTHONPATH=third_party/urdf2vla/src third_party/mujoco_playground/.venv/bin/python -m pytest -q third_party/urdf2vla/tests`. (9 skipped = un-fetched CRX/OpenArm external URDFs, matching upstream `DEVELOPMENT.md`.) |
| `vla/` integrated lab (`vla_lab/`, tutorials `01..06`, `tests/`) | Verified (`7 passed` in both `mujoco_playground/.venv` & default `pixi`; Tutorials `01..06 --test` PASS) | 40/40 scripted demos, LeRobot v2.1 + GR00T `modality.json` & `hold_tail` proof (`0/40` vs `40/40` unlearnable), Flow-Matching (`16/16` `release_check`, `75%` ZMQ closed-loop) vs ACT (`16/16` `release_check`, `100%` closed-loop), unpadded `H=36` ablation (`0/16` `release_check`), Rerun `.rrd` exports. |
| Singularity recipes & Slurm scripts | Syntax & dry-run verified | `bash -n` passes on all scripts; build `.sif` via `sbatch slurms/vla_build_sif.sh` on a node with internet & ≥120 GB scratch. |
