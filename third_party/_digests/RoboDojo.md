# RoboDojo

## Overview

RoboDojo is a benchmark for generalist robot manipulation policies, in simulation and on real robots.
This release is eval-only: simulator client, tasks, configs and result tools (`README.md`).
XPolicyLab is the policy side: 69 policy adapters, the policy server and the wire protocol.
AI MMLab Club operates RoboDojo with academic partners. MMLab@HKU and THU lead XPolicyLab.

| Item | Value |
|---|---|
| Upstream | `https://github.com/RoboDojo-Benchmark/RoboDojo` |
| Repo commit | `f57e163` (2026-10-21), version 0.2.0 (`pyproject.toml`) |
| Submodule `XPolicyLab` | `5d0be14` (2026-10-20), `https://github.com/XPolicyLab/XPolicyLab.git` |
| Submodule `third_party/IsaacLab` | `afca7b0` (2026-04-10), fork `yuechen0614/IsaacLab`, `VERSION` 2.3.2 |
| Submodule `third_party/curobo` | `d17b54c` (2026-05-26), fork `yuechen0614/curobo` |
| Submodule state | All three populated with `git submodule update --init --recursive --depth 1`. No fallback clone. |
| License | RoboDojo: MIT (`LICENSE`). XPolicyLab: Apache-2.0 (`XPolicyLab/LICENSE`). |
| Papers | RoboDojo: arXiv 2607.04434. XPolicyLab: arXiv 2608.09892. |

"Client" means the simulator process. "Server" means the policy process. "Adapter" means one `XPolicyLab/policy/NAME/` directory.

## Verified in This Project (2026-11-12)

The policy-server protocol runs on the cluster without Isaac Sim. The code is in `integrations/robodojo/`.

| Step | Result |
|---|---|
| Missing dependency | `msgpack-numpy` 0.4.8, added to the playground venv with `uv pip install`. |
| Policy server | `serve_policy.py` starts XPolicyLab's `PolicyServer` with `playground_ppo_model.Model`. |
| Client | `so101_client.py` uses XPolicyLab's `WsModelClient` and the episode loop of `demo_policy/deploy.py`. |
| Run | 5 episodes of `SO101PickCube` in CPU MuJoCo: `success_rate` 1.0, `score` 1.0. |
| Latency | 2.1 ms mean for one `get_action` call on the login node. |
| Result file | `/data/dust/user/oezkanay/eval_result/so101/SO101PickCube/20261112_193634/_result.json` |

| Difference from a RoboDojo task | Detail |
|---|---|
| Robot | One SO-101 arm, 5 arm joints and 1 gripper joint. RoboDojo uses two 6-joint arms. |
| Observation | RoboDojo single-arm keys plus `additional_info.policy_obs`, the actor input. No images for the state policy. |
| Action | Joint position increments from the policy. RoboDojo `joint` mode sends absolute targets. |
| Control rate | The playground task rate, not 25 Hz. |
| Score | `0.5 * cube_lifted + 0.5 * success`. RoboDojo defines its staged score for each task. |

Not done: an ACT or SmolVLA adapter, the RoboDojo simulator, training on the RoboDojo dataset.

## Core Architecture

```mermaid
flowchart LR
    HF["Published data on Hugging Face: hdf5, lerobot_v2.1, lerobot_v3.0, real"]
    CONV["XPolicyLab/scripts/transform_lerobot_v30_format.py"]
    TRAIN["policy/NAME/process_data.sh + train.sh"]
    CKPT["policy/NAME/checkpoints/BENCH-CKPT-ENVCFG-ACTION-SEED"]
    SRV["Policy env: setup_policy_server.py, PolicyServer"]
    MODEL["policy/NAME/model.py: class Model"]
    MAIN["Simulator env, Isaac Sim 5.1: src/eval_client/main.py"]
    ENV["eval_env.py: EvalEnv on TaskEnv"]
    LOOP["policy/NAME/deploy.py: eval_one_episode"]
    RES["eval_result/RoboDojo/TASK/POLICY/CONFIG/SEED_INFO/TIME/_result.json"]
    HF --> CONV --> TRAIN --> CKPT --> MODEL
    SRV --> MODEL
    MAIN --> ENV --> LOOP
    LOOP -->|"ws + msgpack: reset, update_obs, get_action"| SRV
    SRV -->|"action chunk: list of dicts"| LOOP
    ENV --> RES --> SUM["scripts/robodojo.sh summarize: _summary.md"]
```

| Directory | Role |
|---|---|
| `scripts/robodojo.sh` | CLI: `doctor`, `eval`, `server`, `client`, `smoke`, `benchmark`, `dimensions`, `summarize`, `tasks`. |
| `scripts/internal/` | `run_policy_eval.sh` (server plus client), `run_policy_server.sh`, `smoke_all_tasks.sh`, `summarize_result.py`, `task_inventory.py`. |
| `scripts/eval_policy.sh` | Starts `main.py`. Restarts on exit codes 99, 134, 139, up to 10 times. |
| `src/eval_client/` | `main.py` (config assembly, resume, restart) and `eval_env.py` (observation, action, score, video). |
| `env/` | `TaskEnv` plus managers: robot, scene, camera, observation, reward, planner (cuRobo), seed. |
| `env_cfg/` | `arx_x5.yml` (top config), `sim/`, `scene/`, `robot/`, `camera/`. |
| `task/RoboDojo/` | `tasks/TASK.py` (success and score rules), `config/TASK.yml` (objects), `config/_task.yml` (episode counts). |
| `XPolicyLab/client_server/ws/` | WebSocket server, client and protocol (`protocol/schemas.py`, `messages.py`, `codec.py`). |
| `XPolicyLab/policy/` | 70 directories: 69 adapters plus `demo_policy`. |
| `XPolicyLab/utils/` | State packing, image codec, checkpoint resolver, env launchers, `debug_env_client.py`. |
| `XPolicyLab/scripts/` | HDF5 to LeRobot converters, `create_policy.sh`, data download. |
| `third_party/`, `docker/` | Isaac Lab, cuRobo (IK and planner), container build on `nvidia/cuda:12.8.1-cudnn-devel-ubuntu22.04`. |

## Key Facts

| Item | Value |
|---|---|
| Simulator | Isaac Sim 5.1.0 (pip), Isaac Lab 2.3.2, PhysX, cuRobo (`scripts/install.sh`). |
| Timing | `dt` 0.004 s, 10 parallel envs (`env_cfg/sim/sim_config.yml`). Control: 25 Hz (`collect_freq` in `env_cfg/arx_x5.yml`). |
| Simulated robots | Dual ARX X5: 6 arm joints plus 1 gripper per arm. A Franka acts as a non-policy support arm in 3 tasks. |
| Real robots | Piper X, Piper, ARX X5 with 18 tasks (`README.md`). The real client code is not found in repo. |
| Cameras | `cam_head`, `cam_left_wrist`, `cam_right_wrist`, RGB 640 x 480 (`env_cfg/camera/template.py`). |
| Dataset formats | HDF5 "xspark v1.0" (523 GB), LeRobot v2.1 (64 GB), LeRobot v3.0 (120 GB). |
| Other bundles | `demo` (1.5 GB, HDF5), `real` (273 GB), `depth` (4.5 TB) (`scripts/RoboDojo/download_data.sh`). |
| LeRobot keys | `observation.state` (14), `action` (14), `observation.images.cam_high`, `.cam_left_wrist`, `.cam_right_wrist`. |
| Data collection | Not found in repo. `_task.yml` only labels each task `datagen` or `teleop`. |
| Metrics | Per episode: `success` and `score` in 0 to 1. Per task: `success_rate`, `score`, `eval_time`. |
| Episodes per task | 50 by default. 25 for 24 listed configs (`task/RoboDojo/config/_task.yml`). `EVAL_NUM` caps the count. |
| Simulator Python | 3.11. `torch==2.7.0` (cu128), `numpy==1.26.0`, `warp-lang==1.11.0`, `websockets==12.0`. |
| XPolicyLab core | Python 3.10 or newer, `websockets>=14.0`, `msgpack`, `msgpack-numpy`, `pydantic>=2.5`, `h5py` (`XPolicyLab/pyproject.toml`). |
| GPU and rendering | NVIDIA GPU, driver 570 or newer, Vulkan for RTX cameras (`docker/README.md`). VRAM: not found in repo. |
| Headless | Yes. `eval_policy.sh` passes `--headless --enable_cameras`. |

Task families (`scripts/internal/task_inventory.py`, lines 25 to 78). 42 base tasks plus 12 `_random` variants give 54 configs.

| Family | Tasks |
|---|---|
| generalization (12, each with a `_random` variant) | `stack_bowls`, `push_T`, `pack_objects_into_box`, `fold_clothes`, `hang_mugs`, `sweep_blocks`, `pour_liquid_into_cup`, `make_toast`, `arrange_largest_number`, `sort_nesting_dolls_by_size`, `store_laptop_and_headphones`, `stack_blocks` |
| memory (6) | `cover_blocks`, `match_and_pick_from_conveyor`, `swap_blocks`, `swap_T`, `press_by_number`, `imitate_sorting_sequence` |
| precision (8) | `fasten_screws`, `plug_in_charger`, `insert_tubes`, `pour_balls_into_vase`, `play_Xylophone`, `deposit_coin`, `insert_key`, `build_tower` |
| long-horizon (8) | `fill_pen_holder`, `classify_objects`, `put_bottles_into_dustbin`, `play_tic_tac_toe`, `fill_egg_holder`, `organize_table`, `make_kong`, `play_stacking_toy` |
| open (8) | `align_blocks`, `general_pickup`, `solve_equation`, `stack_blocks_by_language`, `classify_objects_by_language`, `pick_from_conveyor_by_image`, `store_tools_in_toolbox`, `pour_by_language` |

Adapters that matter to us. Each adapter has `eval.sh`, `deploy.yml`, `deploy.py` and `model.py`.

| Adapter | Upstream code | Training entry | Training data | Environment | Chunk |
|---|---|---|---|---|---|
| `ACT` | `tonyzhaozh/act`, vendored in `detr/` | `process_data.sh`, then `train.sh` (`imitate_episodes.py`) | Raw HDF5 episodes | pip, `torch==2.4.1`, `mujoco==2.3.7` | 50, temporal aggregation |
| `DP` | `real-stanford/diffusion_policy`, vendored | `process_data.sh` (zarr), then `train.sh` | Raw HDF5 episodes | pip, `torch==2.4.1`, `numpy==1.23.5` | Not read |
| `SmolVLA` | `huggingface/lerobot` tag `v0.4.4`, cloned by `install.sh` | `train.sh` (`lerobot-train`) | LeRobot v3.0 | conda, Python 3.10 | `n_action_steps` |
| `Pi_0`, `Pi_05`, `Pi_0_Fast` | OpenPI, vendored in `openpi/` | `process_data.sh`, then `train.sh` (`uv run scripts/train.py`) | LeRobot repo from `process_data.sh` | uv | Not read |
| `MolmoAct2` | Hugging Face `hqfang/MolmoAct2-RoboDojo` | None, eval-only | None | uv, Python 3.11, `transformers==5.14.1` | 25 |
| `demo_policy` | None | Stub | None | XPolicyLab core only | 2 |

Other adapters with a training script (50). I did not read their dependencies; see each `XPolicyLab/policy/NAME/README.md`.

- `A1`, `Abot_M0`, `AHA_WAM`, `Being_H05`, `CloudRobo_WM`, `Dexbotic_DM0`, `Discrete_Forcing`, `DreamZero`, `EgoVLA`, `EventVLA`, `Evo_1`, `FastWAM`, `G05`, `GalaxeaVLA`, `GigaWorldPolicy`, `GO1`, `GR00T_N17`.
- `H_RDT`, `Hy_Embodied_05_VLA`, `InternVLA_A1`, `InternW0_delta`, `KinRT`, `LDA_1B`, `Liber_0_lite`, `Liber_0_preview`, `LingBot_VA`, `LingBot_VLA`, `ME_Brain_1`, `Mem_0`, `ME_U0`, `MM_ABC`, `MoPA`, `OpenDM`, `OpenVLA_OFT`.
- `OpenWAM`, `PatchWAM`, `RDT_1B`, `RISE`, `Spark_0`, `Spirit_v15`, `StarVLA`, `TinyVLA`, `UniWAM`, `ViGAR`, `VPP2`, `WorldScape_Policy_2`, `Xiaomi_Robotics_0`, `Xiaomi_Robotics_1`, `X_VLA`, `X_WAM`.

Eval-only adapters without a training script (12, plus `MolmoAct2`).

- `Awomo05`, `Dexora_1B`, `GPT_6_Astra_Direct_EEF`, `HWM_CogWAM`, `InternVLA_A1_5`, `ME_Dex_1_0`, `Meituan_Robotics_0`, `physicalRSI`, `Rex_M1_preview`, `Simate_beta`, `SimpleMemVLA`, `Spatial_Forcing`.

## Interfaces

The server imports `XPolicyLab.policy.NAME.model` and builds `Model(deploy_cfg)` (`XPolicyLab/setup_policy_server.py`, lines 31 to 32).
`deploy_cfg` is `deploy.yml` merged with `--overrides key=value` pairs.

| `Model` method | Contract | Source |
|---|---|---|
| `__init__(model_cfg)` | Load the checkpoint. Keys: `ckpt_name`, `env_cfg_type`, `action_type`, `task_name`, `seed`, `port`. | `XPolicyLab/CONTRIBUTING.md`, section `model.py` |
| `update_obs(obs)` | Store one observation dictionary. | `XPolicyLab/model_template.py:42` |
| `update_obs_batch(obs_list)` | Store a list. Each item has `env_idx`. | `model_template.py:55` |
| `get_action()` | Return one action chunk: a list of action dictionaries. | `model_template.py:67` |
| `get_action_batch(env_idx_list)` | Return one chunk per environment index. | `model_template.py:76` |
| `reset()` | Clear episode state. It takes no argument. | `model_template.py:85` |

Required adapter files (`XPolicyLab/CONTRIBUTING.md`): `README.md`, `__init__.py`, `eval.sh`, `setup_eval_policy_server.sh`, `setup_eval_env_client.sh`, `deploy.yml`, `deploy.py`, `model.py`.
Required `deploy.yml` keys: `policy_name` (equal to the directory name), `protocol: ws`, `host`, `port`, `bench_name`, `task_name`, `env_cfg_type`, `seed`, `action_type`, `eval_batch`.
`eval_batch: false` forces one simulated environment (`src/eval_client/main.py`, lines 318 to 323).

Wire protocol (`XPolicyLab/client_server/ws/`).

| Layer | Fact | Source |
|---|---|---|
| Transport | WebSocket binary frames at `ws://HOST:PORT`. Serialization: msgpack with `msgpack_numpy`. | `protocol/codec.py:86` |
| Frame fields | `message_type`, `message_id`, `evaluation_id`, `action_case_id`, `trial_id`, `repeat_index`, `step`, `sent_at`, `payload`. | `protocol/schemas.py:42` |
| Message types | `hello`, `prepare_case`, `reset`, `call`, `infer`, `trial_end`, `heartbeat`, `close`, `error`, each with a reply type. | `protocol/messages.py:8` |
| Model call | `call` payload: `func_name` and `obs`. The reply payload holds `result` and `latency_ms`. | `model_server.py:460` |
| Images | The server decodes JPEG colors before the model call. Plain arrays pass unchanged. | `utils/process_data.py:553` |
| Quirks | A tuple arrives as a list. Integer map keys arrive as strings. Arrays are read-only. | `protocol/codec.py:53`, `XPolicyLab/README.md` |

Observation dictionary (`env/observation_manager/obs_manager.py`, lines 95 to 220).

| Key | Content |
|---|---|
| `instruction` | Task text, one string. |
| `vision.cam_head.color`, `vision.cam_left_wrist.color`, `vision.cam_right_wrist.color` | RGB `uint8`, shape (480, 640, 3). `shape` is also present. |
| `state.left_arm_joint_state`, `state.right_arm_joint_state` | 6 joint positions each. |
| `state.left_ee_joint_state`, `state.right_ee_joint_state` | 1 value each: gripper opening, normalized to 0 to 1. |
| `state.left_ee_pose`, `state.right_ee_pose` | 7 values: `[x, y, z, qw, qx, qy, qz]`. Reference frame: not verified. |
| `action.*` | The previous commanded joints, same keys as `state`. |
| `additional_info.frequency`, `data_format_version`, `env_idx` | 25, `v1.0`, environment index. |

Action dictionary (`src/eval_client/eval_env.py`, lines 354 to 466 and 562 to 636).

| Mode | Keys per step | Execution |
|---|---|---|
| `joint` | `left_arm_joint_state` (6), `left_ee_joint_state` (1), `right_arm_joint_state` (6), `right_ee_joint_state` (1) | Absolute joint position targets. The client clips the gripper value to 0 to 1. |
| `ee` | `left_ee_pose` (7), `right_ee_pose` (7), plus both `*_ee_joint_state` | cuRobo solves IK for each pose. A failed IK sends no arm command. |
| Single arm | `arm_joint_state`, `ee_joint_state`, `ee_pose` without a prefix | `validate_action_dict` accepts one arm (`eval_env.py:587`). |

One action takes 10 physics steps: 8 interpolate to the target and 2 hold it (`eval_env.py:475`).
The episode loop is in `policy/NAME/deploy.py` (`demo_policy/deploy.py`, lines 1 to 17).
The loop sends `update_obs` before each action of a chunk. It calls `get_action` after the chunk ends.
An episode ends on success or at `step_lim` actions (800 for `stack_bowls`, `task/RoboDojo/tasks/stack_bowls.py:9`).

Checkpoint reference: `ckpt_name` is a short name, a full run directory name, or a path (`XPolicyLab/utils/checkpoint_resolver.py`).
The short name resolves to `policy/NAME/checkpoints/BENCH-CKPT-ENVCFG-ACTION-SEED/`.
Robot dimensions come from `env_cfg/robot/_robot_info.json` at run time and from `XPolicyLab/utils/robot/_robot_info.json` in `train.sh`.

## Quickstart

Run all commands from `/data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboDojo`.
These commands are the upstream path. They need conda, `apt-get` and Isaac Sim. They do not run on our cluster (see Tier B).

Each comment gives the step number and the source file.

```bash
R=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboDojo
cd $R && bash scripts/install.sh -i                               # 1 install: scripts/install.sh
cd $R && bash scripts/init_assets.sh                              # 2 assets: scripts/init_assets.sh
cd $R && bash scripts/RoboDojo/download_data.sh huggingface demo  # 3 demo data 1.5 GB: download_data.sh
cd $R/XPolicyLab/policy/ACT && bash install.sh                    # 4 ACT env: policy/ACT/README.md
cd $R/XPolicyLab/policy/ACT && bash process_data.sh RoboDojo stack_bowls arx_x5 joint   # 5 convert: ACT/README.md
cd $R/XPolicyLab/policy/ACT && bash train.sh RoboDojo stack_bowls arx_x5 joint 0 0      # 6 train: ACT/train.sh
cd $R && bash scripts/robodojo.sh eval --policy-dir XPolicyLab/policy/ACT --task stack_bowls \
  --ckpt RoboDojo-stack_bowls-arx_x5-joint-0 --action-type joint --policy-env act --eval-num 1   # 7 one task, act = policy conda env: robodojo.sh
cd $R && bash scripts/robodojo.sh benchmark --policy-dir XPolicyLab/policy/ACT \
  --ckpt RoboDojo-stack_bowls-arx_x5-joint-0 --policy-env act --eval-num native --gpu-ids 0,1,2,3   # 8 sweep: scripts/README.md
cd $R && bash scripts/robodojo.sh summarize                       # 9 writes _summary.md: summarize_result.py:47
```

Step 5 reads `data/RoboDojo/stack_bowls/arx_x5/data/episode_0000000.hdf5` (`XPolicyLab/policy/ACT/detr/process_data.py:90`).
The folder layout of the `demo` bundle is not verified. I downloaded no data.

## Integration into Our Pipeline

```mermaid
flowchart LR
    T["SO-101 teleoperation: MCAP or LeRobot v3 episodes"] --> PAS["physical-ai-studio / LeRobot 0.6: ACT, SmolVLA, Pi0.5"]
    RL["MuJoCo Playground PPO: SO101PickCube"] --> RLCK["rsl_rl model_N.pt"]
    RD["RoboDojo LeRobot v3.0 export: dual ARX X5, 14-D"] --> PAS
    RD --> XPL["XPolicyLab train.sh: ACT, DP, SmolVLA"]
    PAS --> CK["LeRobot checkpoint"]
    XPL --> CK2["XPolicyLab checkpoint"]
    CK --> AD["Our adapter: XPolicyLab/policy/LeRobotCkpt/model.py"]
    RLCK --> AD
    CK2 --> SRV["XPolicyLab policy server (cluster GPU, uv venv)"]
    AD --> SRV
    SRV <-->|ws + msgpack| DBG["Tier A: debug_env_client.py, no simulator"]
    SRV <-->|ws + msgpack| OWN["Tier A: our MuJoCo SO-101 client (to write)"]
    SRV <-->|ws + msgpack| ISAAC["Tier B: RoboDojo Isaac Sim client, glibc 2.35 host"]
    ISAAC --> RES["_result.json: success_rate, score"]
    SRV <-->|ws + msgpack| REAL["Real SO-101 client (to write, same protocol)"]
```

| Our asset | Can RoboDojo use it? | What is needed |
|---|---|---|
| Playground RL checkpoint (`model_N.pt`, `SO101PickCube`) | No for RoboDojo tasks. With adapter for the protocol only. | The robot, task and observation vector differ. Write `XPolicyLab/policy/PlaygroundPPO/model.py` that loads the actor. Use it only with our own SO-101 client. |
| ACT or SmolVLA checkpoint trained on SO-101 episodes | No for RoboDojo tasks. With adapter for the protocol. | 6-D single arm against 14-D dual arm. Write `policy/LeRobotCkpt/` (sketch below). Add `so101` to both `_robot_info.json` files. |
| ACT, SmolVLA or Pi0.5 trained by our stack on RoboDojo data | With adapter. | Train on `RoboDojo_lerobot_v30_video`. Write `policy/LeRobotCkpt/model.py`, `deploy.yml`, `deploy.py`. Map `cam_head` to `observation.images.cam_high`. |
| SO-101 embodiment | No. | USD, URDF, `robot_config.yml`, `curobo.yml`, two Python modules, three config entries, new layouts (table below). |
| MCAP and Rerun episodes | No. | Write our own MCAP to LeRobot v3 converter. The XPolicyLab converters accept bimanual HDF5 only. |
| Overhead plus wrist camera setup | With adapter. | The schema allows `cam_head` and `cam_wrist` for one arm (`XPolicyLab/README.md`). Map them in the adapter. |

| Embodiment property | RoboDojo dual ARX X5 | SO-101 | Consequence |
|---|---|---|---|
| Arms | 2, tabletop, 0.6 m apart (`env_cfg/robot/dual_x5.yml`) | 1 | Bimanual tasks are out of reach. Judgment. |
| Arm joints | 6 per arm | 5 | A 7-D pose target is under-determined for 5 joints. Use `joint` mode. Judgment. |
| Gripper | 1 value in 0 to 1, two mimic joints | 1 joint | Rescale the SO-101 gripper value to 0 to 1 in the adapter. |
| Cameras | Head plus 2 wrist cameras, 640 x 480 | Overhead plus 1 wrist camera | Fill or drop the missing camera in the adapter. |
| Control | 25 Hz position targets | 30 FPS in the physical-ai-studio docs | Resample or retrain. Judgment. |

| File that defines a robot | Content |
|---|---|
| `Assets/Robots/NAME/robot_config.yml` | `urdf_path`, `ee_joints`, `ee_link`, `arm_joints_name`, gripper keys, wrist `camera` list (`env/robot_manager/robot_class/x5.py`). |
| `Assets/Robots/NAME/curobo.yml` plus URDF | cuRobo kinematics and collision model (`x5.py:24`). |
| `Assets/Robots/NAME/NAME.usd` | Articulation for Isaac Lab (`env/robot_manager/robot_config/x5.py:11`). |
| `env/robot_manager/robot_class/NAME.py`, `robot_config/NAME.py` | Robot class and `ArticulationCfg` with actuator gains. |
| `env/robot_manager/robot_manager.py`, lines 675 to 690 | `ROBOT_CLASS_REGISTRY` and `ROBOT_CONFIG_REGISTRY` entries. |
| `env_cfg/robot/NAME.yml`, `env_cfg/NAME.yml`, `env_cfg/robot/_robot_info.json` | Placement, top config, `arm_dim` and `ee_dim`. |
| `Assets/Eval_Layout/RoboDojo/CONFIG/SEED/` | Scene layouts per config name (`env/seed_manager/seed_manager.py:33`). |

Feasibility of an SO-101 in RoboDojo: low. This is a judgment.
A script that writes `Assets/Eval_Layout` files is not found in repo. New configs get no layouts.
The object ranges assume the X5 workspace (`xlim: [-0.45, 0.45]` in `stack_bowls.yml`).
`_get_state_keys` returns `joint_state` for one arm, but the client validates `arm_joint_state` (`XPolicyLab/utils/process_data.py:90`).
Keep the SO-101 in MuJoCo Playground. Reuse only the XPolicyLab protocol for it.

### Tier A: value now, without Isaac Sim

All Tier A commands are untested. The permission system denied my closed-loop test run.
64 of 70 `setup_eval_policy_server.sh` files mention conda, also for uv adapters (`policy/Pi_05/setup_eval_policy_server.sh:28`).
We have no conda. Tier A therefore starts the Python entry points directly.

Steps 1 to 6 are in the code block. Each comment gives the step number.

| Step | Action |
|---|---|
| 7 | Train ACT or SmolVLA on that export with `physicalai fit`. State order: left arm 6, left gripper 1, right arm 6, right gripper 1. |
| 8 | Create `XPolicyLab/policy/LeRobotCkpt/` with `bash scripts/create_policy.sh LeRobotCkpt`. |
| 9 | Replace `policy/LeRobotCkpt/model.py` with the adapter sketch below. |
| 10 | Repeat steps 4 and 5 with `policy_name=LeRobotCkpt` and `--policy_name LeRobotCkpt`. |
| 11 | Write an SO-101 client for MuJoCo Playground on the pattern of `XPolicyLab/utils/debug_env_client.py`. Use `WsModelClient`. |
| 12 | Reuse the metric rule in our reports: `success_rate` and a staged `score` (`eval_env.py`, lines 771 to 832). |

```bash
R=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboDojo
V=/data/dust/user/oezkanay/venvs/xpl
module load maxwell pixi                                                    # 1 load pixi
pixi exec uv venv --python 3.11 $V                                          # 2 create the environment
pixi exec uv pip install --python $V/bin/python -e $R/XPolicyLab            # 3 install XPolicyLab core
cd $R/XPolicyLab && PYTHONPATH=$R:$R/XPolicyLab $V/bin/python setup_policy_server.py \
  --config_path policy/demo_policy/deploy.yml --overrides port=18765 host=localhost \
  bench_name=RoboDojo task_name=stack_bowls ckpt_name=demo env_cfg_type=arx_x5 seed=0 \
  policy_name=demo_policy action_type=joint                                 # 4 start the demo policy server
PYTHONPATH=$R:$R/XPolicyLab $V/bin/python $R/XPolicyLab/utils/debug_env_client.py \
  --bench_name RoboDojo --task_name stack_bowls --env_cfg_type arx_x5 --policy_name demo_policy \
  --protocol ws --host localhost --port 18765 --eval_batch false --eval_episode_num 1   # 5 second shell: debug client, zero images
cd $R && ROBO_DOJO_DATA_ROOT=/data/dust/user/oezkanay/robodojo_data \
  bash scripts/RoboDojo/download_data.sh huggingface lerobot_v3.0           # 6 login node: 120 GB export
```

Step 6 note: `download_data.sh` needs `git-lfs`. It skips conda when conda is absent.

### Tier B: full simulation evaluation

Verdict: not feasible on the node I checked with pip, uv or pixi alone. Three verified blockers follow.

| Check | Result | Evidence |
|---|---|---|
| glibc | The node has glibc 2.34 (RHEL 9.8). Isaac Sim pip needs 2.35 or newer. | `ldd --version`; `third_party/IsaacLab/docs/source/setup/installation/pip_installation.rst:10` |
| Wheel tag | `isaacsim_kernel-5.1.0.0-cp311-none-manylinux_2_35_x86_64.whl` is the only Linux x86 wheel. | Index page `https://pypi.nvidia.com/isaacsim-kernel/` |
| uv dry run | uv skips the NVIDIA wheel and selects the PyPI source stub `isaacsim_kernel-5.1.0.0.tar.gz`. | `uv pip install --dry-run isaacsim-kernel==5.1.0` on this node |
| `apt-get`, conda | `install.sh` calls `dpkg -s`, `sudo apt-get` and installs Miniconda. RHEL has no `dpkg`. | `scripts/install.sh`, lines 71 to 114 |
| Vulkan | `nvidia_icd.x86_64.json` exists beside five other ICD files. Set `VK_ICD_FILENAMES` to it. | `ls /usr/share/vulkan/icd.d` on this node |
| GPU | The checked node has V100 GPUs. I did not check A100, L40S, H100 or H200 nodes. | `nvidia-smi -L` |

pixi and uv cannot replace the system glibc for a binary wheel. This is a judgment.
The only route I see on the cluster is a container with glibc 2.35 or newer. `/usr/bin/singularity` exists on this node.
That route breaks the "pixi or uv only" rule. The upstream image needs about 200 GB (`docker/README.md`). Decide before any work.

Proposed uv-only install for a host with glibc 2.35 or newer, for example an Ubuntu 22.04 workstation. All commands are untested.

Each comment gives the step number and the `scripts/install.sh` line. Start a policy server (Tier A step 4) before step 9.

```bash
R=/data/dust/user/oezkanay/src/ethz-course-2026/third_party/RoboDojo
cd $R && pixi exec uv venv --seed --python 3.11 .venv-sim                   # 1 replaces conda, lines 88-114
source $R/.venv-sim/bin/activate                                            # 2
pip install torch==2.7.0 torchvision==0.22.0 torchaudio==2.7.0 \
  --index-url https://download.pytorch.org/whl/cu128                        # 3 line 141
pip install "isaacsim[all,extscache]==5.1.0" --extra-index-url https://pypi.nvidia.com   # 4 line 143
pip install -r $R/scripts/requirements.txt opencv-python-headless==4.11.0.86 pillow matplotlib scikit-learn   # 5 lines 117-119
cd $R/third_party/IsaacLab && OMNI_KIT_ACCEPT_EULA=YES TERM=xterm-256color ./isaaclab.sh --install none   # 6 lines 154-158
cd $R/third_party/curobo && pip install -e ".[cu12]" --no-build-isolation   # 7 line 184, needs cmake and a C++ compiler
pip install numpy==1.26.0 packaging==23.0 typing_extensions==4.12.2 filelock==3.13.1 websockets==12.0 \
  click==8.1.7 psutil==5.9.8 wheel==0.45.1 starlette==0.45.3 scipy==1.15.3 warp-lang==1.11.0 \
  "onnx>=1.18,<1.22" "ipython<9" virtualenv==20.30.0                        # 8 lines 50-65
cd $R && OMNI_KIT_ACCEPT_EULA=YES EVAL_NUM=1 bash scripts/eval_policy.sh --root_dir "$R" \
  --task_name stack_bowls --env_cfg_type arx_x5 --device_id 0 --policy_name demo_policy \
  --port 18765 --host localhost --additional_info ckpt_name=demo,action_type=joint --seed 0   # 9 client: scripts/eval_policy.sh
```
Version conflict to expect: the simulator pins `websockets==12.0`, and XPolicyLab asks for `websockets>=14.0`.
`eval_env.py` holds a websockets compatibility patch (`_patch_websockets_proxy_compat`, line 22). I did not test the pair.
Do not install XPolicyLab with its dependencies into the simulator environment.

### Adapter sketch

Untested. Target file: `XPolicyLab/policy/LeRobotCkpt/model.py`.
The LeRobot calls are the ones in `XPolicyLab/policy/SmolVLA/model.py` (LeRobot `v0.4.4`). I did not check them against LeRobot 0.6.
For a physical-ai-studio export, replace the policy calls with `InferenceModel(path)`, `reset()` and `select_action(obs)`.

```python
import numpy as np, torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors
from XPolicyLab.model_template import ModelTemplate
from XPolicyLab.utils.process_data import get_robot_action_dim_info

class Model(ModelTemplate):
    def __init__(self, model_cfg):                      # deploy.yml + overrides
        self.cfg = dict(model_cfg)
        dims = get_robot_action_dim_info(self.cfg["env_cfg_type"])
        self.arm_dim, self.ee_dim = dims["arm_dim"], dims["ee_dim"]
        prefixes = [""] if len(self.arm_dim) == 1 else ["left_", "right_"]
        self.keys = [(p + "arm_joint_state", p + "ee_joint_state") for p in prefixes]
        self.cam_map = self.cfg["camera_map"]           # {"cam_head": "observation.images.cam_high", ...}
        path = self.cfg["pretrained_path"]              # directory with model.safetensors
        config = PreTrainedConfig.from_pretrained(path)
        self.policy = get_policy_class(config.type).from_pretrained(path, config=config)
        self.policy.to(self.cfg.get("device", "cuda")).eval()
        self.pre, self.post = make_pre_post_processors(config, pretrained_path=path)
        self.n_steps = int(self.cfg.get("actions_per_chunk") or config.n_action_steps)
        self.batch = None

    def update_obs(self, obs):                          # images arrive decoded: (H, W, 3) uint8 RGB
        state = np.concatenate([np.asarray(obs["state"][k], np.float32).ravel()
                                for pair in self.keys for k in pair])
        self.batch = {"observation.state": torch.from_numpy(state)[None],
                      "task": obs.get("instruction") or self.cfg.get("prompt", "")}
        for cam, feature in self.cam_map.items():
            rgb = np.ascontiguousarray(obs["vision"][cam]["color"])
            self.batch[feature] = torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 255.0

    def _unpack(self, vec):                             # one action step -> RoboDojo action dict
        out, i = {}, 0
        for (arm_key, ee_key), a, e in zip(self.keys, self.arm_dim, self.ee_dim):
            out[arm_key] = vec[i:i + a]
            out[ee_key] = np.clip(vec[i + a:i + a + e], 0.0, 1.0)     # gripper must be 0..1
            i += a + e
        return out

    @torch.inference_mode()
    def get_action(self):                               # returns the chunk: list[dict]
        actions = self.policy.predict_action_chunk(self.pre(self.batch))[0, : self.n_steps]
        return [self._unpack(a) for a in self.post(actions).float().cpu().numpy()]

    def reset(self):
        self.policy.reset()
        self.batch = None
```

`deploy.yml` for this adapter adds `pretrained_path`, `camera_map`, `actions_per_chunk` and `device`. Keep `eval_batch: false`.
The sketch omits `update_obs_batch` and `get_action_batch`. Add both before you set `eval_batch: true`.

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| Isaac Sim 5.1 pip needs glibc 2.35. The checked node has 2.34. | Do not start Tier B on the cluster. Use a workstation, or decide on a container. |
| `install.sh` runs `git submodule update --init --remote`. | It moves the submodules past the pinned commits. Keep the commits in Overview. |
| 64 of 70 server launchers and all `utils/run_*_env_client.sh` files need conda. | Call `setup_policy_server.py`, `debug_env_client.py` and `scripts/eval_policy.sh` directly. |
| `scripts/README.md` cites `docs/SPLIT_EVAL.md` and `optimal_8group.txt`. Both are absent. | Read `scripts/robodojo.sh` and `scripts/internal/smoke_all_tasks.sh` for the options. |
| `EVAL_ENV_TYPE=real` calls `src/task_env/real_env_client.py`. That file is absent. | Real-robot evaluation is not in the open release. Write our own SO-101 client. |
| `robodojo.sh eval` defaults to `--action-type ee`. Most adapters use `joint`. | Pass `--action-type joint` for ACT, SmolVLA, Pi0.5 and MolmoAct2. |
| Two JPEG byte formats exist in the HDF5 data. | Decode only with `decode_image_bit` from `XPolicyLab/utils/process_data.py`. |
| The XPolicyLab SmolVLA adapter pins LeRobot `v0.4.4`. We use LeRobot 0.6. | Keep its environment separate. Test checkpoint loading across versions first. |
| `ACT` here is the original ACT code, not the LeRobot ACT. | Checkpoints do not transfer between the two. Use the adapter sketch for LeRobot ACT. |
| `eval_policy.sh` retries crashes up to 10 times. | Trust `_result.json` with `eval_time >= 1`, not the exit code. |
| `third_party/NAVIGATION.md` still says the submodules are empty. | Update lines 48 and 303 of that guide. |
