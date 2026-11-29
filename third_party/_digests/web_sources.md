# Web Sources

This file digests the linked pages. The raw markdown copies are in `third_party/_web/`.

## Source Table

| Source | Type | Local copy | Use it for |
|---|---|---|---|
| [Principles of Robot Autonomy](https://porabook.com/) | Book, 2026, Cambridge University Press | `_web/porabook_*.md`, `pora-exercises/` | The main teaching text. |
| [MuJoCo live viewer](https://live.mujoco.org/?model=github:google-deepmind/mujoco/main/model/welcome/welcome.xml) | Browser simulator | none (JavaScript app) | Look at a model before you train on it. |
| [Seeed reBot Arm for VLA research](https://www.seeedstudio.com/blog/2026/11/09/choose-a-robot-arm-to-buy-for-vla-research-seeed-rebot-arm-is-built-for-it-industrial-precision-with-nvidia-isaac-and-hf-lerobot/) | Vendor blog | none (HTTP 403) | Robot purchase decision. |
| [Isaac Sim 6.2.0 NuRec](https://radiancefields.com/nvidia-isaac-sim-6-2-0-turns-on-gaussian-depth-and-albedo-for-nurec-scenes) | News | `_web/isaac_sim_620_nurec.md` | Gaussian-splat scenes as simulation assets. |
| [Isaac ROS 5.0](https://blogs.nvidia.com/blog/isaac-ros-5-0-agentic-open-source-robotics/) | Vendor blog | `_web/isaac_ros_5.md` | GPU perception on the robot computer. |
| [Isaac ROS Nvblox](https://nvidia-isaac-ros.github.io/repositories_and_packages/isaac_ros_nvblox/index.html) | Documentation | `_web/isaac_ros_nvblox.md` | 3D reconstruction and Nav2 cost maps. |
| [Freiburg Introduction to Mobile Robotics SS16](http://ais.informatik.uni-freiburg.de/teaching/ss16/robotics/index_en.php) | Lecture course | `_web/freiburg_robotics_ss16.md` | Probabilistic robotics, filters, SLAM. |
| [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html) | Documentation | `_web/sb3_ppo.md` | Reference PPO to compare with your own PPO. |
| [Spinning Up: Running Experiments](https://spinningup.openai.com/en/latest/user/running.html) | Documentation | `_web/spinningup_running.md` | Experiment discipline: seeds, grids, logs. |
| [What is Rerun](https://rerun.io/learn/what-is-rerun) | Course article | `_web/rerun_what_is.md` | Log and replay robot data. |
| [Rerun animated URDF example](https://rerun.io/viewer?url=https%3A%2F%2Fapp.rerun.io%2Fversion%2F0.37.1%2Fexamples%2Fanimated_urdf.rrd) | Browser viewer | none (binary `.rrd`) | See a URDF driven by logged joint states. |

## Principles of Robot Autonomy (PoRA)

Authors: Gammelli, Lorenzetti, Luo, Zardini, Pavone. The book comes from the Stanford courses AA174A, AA274A, AA274B and AA203.
The book organizes autonomy as a See, Think, Act loop.
The free PDF is [arXiv 2608.03496](https://arxiv.org/abs/2608.03496).

| Part | Chapter page | Notebook folder |
|---|---|---|
| Getting started | [software](https://porabook.com/book/software/) | none |
| I. Motion planning and control (Act) | [modeling-robot-dynamics](https://porabook.com/book/modeling-robot-dynamics/) | `pora-exercises/ch01` |
| I | [open-loop-control](https://porabook.com/book/open-loop-control/) | `pora-exercises/ch02` |
| I | [closed-loop-control](https://porabook.com/book/closed-loop-control/) | `pora-exercises/ch03` |
| I | [motion-planning](https://porabook.com/book/motion-planning/) | `pora-exercises/ch04` |
| II. Perception (See) | [robot-sensors](https://porabook.com/book/robot-sensors/) | none |
| II | [camera-models](https://porabook.com/book/camera-models/) | `pora-exercises/ch06` |
| II | [stereo-vision](https://porabook.com/book/stereo-vision/) | none |
| II | [classical-perception](https://porabook.com/book/classical-perception/) | `pora-exercises/ch08` |
| II | [deep-learning-perception](https://porabook.com/book/deep-learning-perception/) | `pora-exercises/ch09` |
| II | [object-detection](https://porabook.com/book/object-detection/) | `pora-exercises/ch10` |
| III. Localization and mapping (Think) | [localization-filtering](https://porabook.com/book/localization-filtering/) | `pora-exercises/ch11` |
| III | [approximate-filters](https://porabook.com/book/approximate-filters/) | `pora-exercises/ch12` |
| III | [robot-localization](https://porabook.com/book/robot-localization/) | `pora-exercises/ch13` |
| III | [slam](https://porabook.com/book/slam/) | `pora-exercises/ch14` |
| III | [sensor-fusion](https://porabook.com/book/sensor-fusion/) | `pora-exercises/ch15` |
| IV. Decision making (Think) | [finite-state-machines](https://porabook.com/book/finite-state-machines/) | none |
| IV | [decision-making](https://porabook.com/book/decision-making/) | `pora-exercises/ch17` |
| IV | [reinforcement-learning](https://porabook.com/book/reinforcement-learning/) | `pora-exercises/ch18` |
| IV | [imitation-learning](https://porabook.com/book/imitation-learning/) | none |
| Closing | [prospects](https://porabook.com/book/prospects/) | none |

The chapter numbers come from the notebook folders. The site lists 40 notebooks across 15 chapters.
Lecture recordings: 19 lectures of AA203 and 21 lectures of AA174A, linked from [porabook.com/lectures](https://porabook.com/lectures/).
Each chapter page has an "Ask the Book" assistant. It needs an OpenRouter account or your own API key.

## MuJoCo Live Viewer

The viewer runs MuJoCo as WebAssembly in the browser. It needs no installation and no GPU.
The `model` query parameter takes `github:OWNER/REPO/BRANCH/PATH.xml`. The viewer downloads the mesh files from the same repository.
You can also drop a local model file on the page.
The viewer has no Python API. It cannot run a trained policy network.
These model addresses returned HTTP 200 on 2026-11-12:

| Robot | URL |
|---|---|
| SO-ARM100 (the arm of hw3 and hw4) | <https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/trs_so_arm100/scene.xml> |
| Trossen WidowX AI | <https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/trossen_wxai/scene.xml> |
| Franka Panda | <https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/franka_emika_panda/scene.xml> |
| Unitree Go2 | <https://live.mujoco.org/?model=github:google-deepmind/mujoco_menagerie/main/unitree_go2/scene.xml> |
| Humanoid | <https://live.mujoco.org/?model=github:google-deepmind/mujoco/main/model/humanoid/humanoid.xml> |

## Seeed reBot Arm B601

The Seeed site answers HTTP 403 to automated clients. These facts come from search results on 2026-11-12. Check them on the product page before you buy.

| Item | B601-DM | B601-RS |
|---|---|---|
| Joints | 6 + gripper | 6 + gripper |
| Actuators | Damiao | Robstride quasi-direct-drive |
| Rated payload | 1.5 kg | 2.5 kg |
| Reach | 767 mm with gripper | 754.7 mm |
| Repeatability (vendor claim) | below 0.2 mm | ±0.1 mm |
| Price seen | 1,197 to 1,299 USD | 1,499 to 2,050 USD |
| Software named by the vendor | ROS 2, LeRobot, Isaac Sim | ROS 1, ROS 2, Isaac Sim, LeRobot, Pinocchio |

LeRobot v0.6.0 (July 2026) includes the arm natively, according to Seeed.
Seeed states compatibility with GR00T N1.7 and Isaac Teleop in Isaac simulation. No independent benchmark was found.
The design files are open: [Seeed-Projects/reBot-DevArm](https://github.com/Seeed-Projects/reBot-DevArm).
The Isaac ROS 5.0 blog names the reBot Arm with Jetson Thor as a Seeed reference platform.

## Isaac Sim 6.2.0 and NuRec

| Fact | Detail |
|---|---|
| NuRec scenes | Isaac Sim 6.0 loads Gaussian-splat scenes as USD assets. |
| New default in 6.2.0 | Gaussian accumulated depth and albedo are on for NuRec scenes. |
| Replay | NuRec replay keeps the requested RGB and depth flags. Before, replay gave RGB only. |
| Physics | Newton 1.6.1 with MuJoCo 3.12.0 and Warp 1.17.0. |
| Platform | Kit SDK 110.4.0. Cortex is removed. Ubuntu 22.04 support will end. |

Meaning for practice: a captured real room can give RGB and depth for a simulated camera. This closes part of the visual sim-to-real gap. `VLSplat` in this folder works on the same idea.

## Isaac ROS 5.0 and Nvblox

Full digests: [`isaac_ros_5.md`](isaac_ros_5.md) (the blog) and [`isaac_ros_nvblox.md`](isaac_ros_nvblox.md) (the mapping packages).

| Fact | Detail | Source |
|---|---|---|
| Release | Isaac ROS 5.0 supports ROS Lyrical on Ubuntu 24.04. | blog |
| Agent skills | Setup, manipulation, FoundationStereo fine-tuning, pick and place. | blog |
| FoundationPose | Agent-ready inference library, "up to 5.5x faster" (no baseline given). | blog |
| Environment tool | The blog names Pixi for ROS plus CUDA environments. | blog |
| Platforms | Jetson, x86_64 with NVIDIA GPU, DGX Spark. | nvblox docs |
| Nvblox input | Depth image, color image, pose. Depth camera or 3D LiDAR. | nvblox docs |
| Nvblox output | TSDF reconstruction on the GPU, 2D cost map for Nav2, mesh for RViz. | nvblox docs |
| Nvblox modes | Static, people reconstruction, dynamic reconstruction. | nvblox docs |
| Camera requirement | 30 Hz minimum, jitter within 2 ms. | nvblox docs |

The Isaac ROS nodes need Ubuntu 24.04 with ROS Lyrical: on the Slurm cluster that means a Singularity image.
The core library runs here without a container: `nvblox_torch` on a GPU node (`slurms/nvblox_torch_check.sh`).

## Freiburg Introduction to Mobile Robotics (SS16)

The course has 23 lectures with PDF slides and MP4 recordings, and 11 exercise sheets.
Order of topics: linear algebra, control paradigms, wheeled locomotion, proximity sensors, probabilistic robotics, motion models, sensor models.
Then: discrete filter, particle filter and MCL, Kalman filter, EKF, grid maps.
Last: SLAM, FastSLAM, graph SLAM, 3D mapping, ICP, path planning, exploration.
Use it as the second explanation for PoRA Part III. It follows the book "Probabilistic Robotics".

## Stable-Baselines3 PPO

| Parameter | Default | Meaning |
|---|---|---|
| `n_steps` | 2048 | Rollout length for each environment. |
| `batch_size` | 64 | Minibatch size. |
| `n_epochs` | 10 | Passes over each rollout. |
| `gamma`, `gae_lambda` | 0.99, 0.95 | Discount and GAE trade-off. |
| `clip_range` | 0.2 | Clip of the probability ratio. |
| `ent_coef`, `vf_coef` | 0.0, 0.5 | Loss weights. |
| `max_grad_norm` | 0.5 | Gradient clip. |
| `target_kl` | None | Early stop of the update epochs. |

The documentation says PPO with an MLP policy runs best on CPU. Use `SubprocVecEnv` for parallel environments.
Use SB3 as the control experiment for `reinforcement_learning/exercises/ex3_ppo.py`.

## Spinning Up: Running Experiments

| Rule | Detail |
|---|---|
| One entry point | `python -m spinup.run ALGO --env ENV --exp_name NAME`. |
| Grids | Several values after one flag start one run for each combination. |
| Seeds | Compare algorithms over several seeds, never over one run. |
| Output | Each run writes `progress.txt`, `config.json` and the saved policy. |

Spinning Up is archived and needs old Python. Take the method, not the package.
A Slurm job array gives the same grid over seeds. See `slurms/` in the repository root.

## Rerun

| Fact | Detail |
|---|---|
| What it is | A data layer: log, store, query and visualize multimodal, multi-rate robot data. |
| Data model | Entities (paths), components (typed data), archetypes (drawable bundles). All share timelines. |
| Course loop | Collect, Refine, Train, Deploy. The companion repository is `trossen-oss`. |
| Example data | Bimanual Trossen episodes recorded in MuJoCo, stored as MCAP. |
| Export | A dataset query gives LeRobot training data. |
| Agent skills | `npx skills add rerun-io/rerun`. |
| Animated URDF example | A URDF model that moves from logged joint transforms, version 0.37.1. |

The web viewer opens a `.rrd` file from a URL. Thus a training job on the cluster can write `.rrd` files for later replay.

## Second Batch of Sources (2026-11-12)

| Source | Type | Local copy | Use it for |
|---|---|---|---|
| [SO-101 teleoperation](https://github.com/google-deepmind/mujoco_playground/tree/main/mujoco_playground/tasks/teleop/so101) | Code | `mujoco_playground/mujoco_playground/tasks/teleop/so101/` | Collect demonstrations, simulated or real. |
| [Rerun DROID semantic search](https://rerun.io/examples/robotics/droid_semantic_search) | Example | `_web/rerun_droid_semantic_search.md` | Find moments in episodes by text or image. |
| [Sapiens2 `fast_onnx.py`](https://github.com/rerun-io/examples-monorepo/blob/d2aff79782efda0de2ca4732e1a3e1460aaa34e9/packages/sapiens2-pose/src/sapiens2_pose/api/fast_onnx.py) | Code | `_web/sapiens2_fast_onnx.py` | Low-bit quantization of a vision model in ONNX. |
| [A Decade of Learning-Based Control](https://arxiv.org/abs/2610.29187) | Tutorial paper | `_web/arxiv_2610_29187.md` (abstract) | The theory behind safe learned control. |

### SO-101 teleoperation

| Fact | Detail |
|---|---|
| Command, simulated follower | `python -m mujoco_playground.tasks.teleop.so101.teleop --sim` |
| Command, real follower | `python -m mujoco_playground.tasks.teleop.so101.teleop` |
| Hardware need | A real SO-101 leader arm in both modes. The `--sim` flag replaces only the follower. |
| Episode control | Foot pedal or keys: `a` start or failure, `s` discard, `d` success. |
| Passive leader | Add `--noreset_leader`. Without it, the script drives the leader motors to the home pose. |
| Output | One MCAP file for each episode in `.local/so101_teleop_logs/YYYY/MM/DD/`. `--output_dir` changes it. |
| Step content | Follower joint positions, wrist-camera JPEG, commanded action, raw leader pose, timestamp. |
| Viewer | `python -m mujoco_playground.real.view_log --file=EPISODE.mcap`. `--save=FILE.rrd` writes a Rerun recording. |
| Schema | Simulated and real episodes have the same schema. Policy deploy logs open in the same viewer. |

Teleoperation does not train a policy. It gives demonstrations for imitation learning.
The repository trains with RL: `SO101PickCube` (state) and `SO101PickCubeVision` (wrist camera).

### Rerun DROID semantic search

```mermaid
flowchart LR
    A[prepare_dataset.py: register DROID episodes] --> B[rerun server, port 51234]
    B --> C[ingest.py: read or compute SigLIP-2 frame embeddings]
    C --> D[LanceDB or Qdrant on local disk]
    E[search.py: text or image query] --> D
    D --> F[segment_url deep-link opens the frame in the viewer]
```

| Fact | Detail |
|---|---|
| Environment | Own `uv` project: `uv sync --no-sources --no-dev`. |
| Data | `rerun/droid_sample` on the Hugging Face Hub. The full set is about 3.3 GB. |
| Model | SigLIP-2. Text and image share one vector space. |
| Edge case | Tokenize text with `padding="max_length", max_length=64`. Dynamic padding breaks retrieval. |
| Edge case | DROID has no keyframe markers. `prepare_dataset.py` derives them with `optimize`. |
| Extension point | `VectorStore` in `vector_store.py`. A new backend is one subclass. |

Use for this project: index your own SO-101 episodes and search them, for example "gripper misses the cube".
The example reads `VideoStream` columns of a Rerun dataset. The SO-101 logs hold JPEG frames, thus `ingest.py` needs an adapter.

### Sapiens2 `fast_onnx.py`

| Fact | Detail |
|---|---|
| Function | `quantize_fast_pose(input_path, output_path, calibration)` rewrites an ONNX graph. |
| Backbone linear layers (`MatMul`) | Weights to NVFP4: 4-bit values (`FLOAT4E2M1`) with one FP8 scale for each 16 values. |
| Head convolutions and attention inputs | Weights and activations to FP8 (`FLOAT8E4M3FN`). |
| Calibration | `FastPoseCalibration.input_amax` gives the activation range of each module. |
| Scales | Stored as BF16 scalars and vectors. |
| Model | Sapiens2 human pose estimation, in the `sapiens2-pose` package of `rerun-io/examples-monorepo`. |
| Current state | The local clone (commit `59b2d3a`) has no `sapiens2-pose` package. Sapiens2 pose is now in `posekit.models.sapiens`. |

The file is graph surgery only. The runtime and the GPU that execute FP4 are not named in this file.
Use for this project: the same pattern makes a perception network fast enough for a control loop.
Human pose from video is also an input for motion retargeting (`xmimic`, `ml-halo`).

### A Decade of Learning-Based Control (arXiv 2610.29187)

Authors include Schoellig, Trimpe, Zeilinger, Müller and Zhou. It is the tutorial paper of the CDC invited sessions.
Code and examples: <https://learning-based-control.github.io/tutorial/>. Only the abstract and the tutorial site were read.

| Part of the paper | Maps to |
|---|---|
| Stability and safety guarantees | PoRA closed-loop control, AA203 lectures 10 to 12, `TinySDP`. |
| Dynamics learning for control | System identification for the SO-101, the physics-embedded survey. |
| Direct data-driven control | No repository here. |
| RL, imitation learning, Bayesian optimization | `hw3`, `hw4`, `mujoco_playground`, `physical-ai-studio`. |

Read it between stage 2 and stage 6 of the learning path. It explains when a learned controller can carry a guarantee.

### Rerun LeRobot example

Source: <https://rerun.io/examples/generative-vision/lerobot>. Local copy: `_web/rerun_lerobot_example.md`.
The code is a fork: `rerun-io/lerobot`, branch `alexander/train_viz`. Local clone: `third_party/lerobot-rerun-train-viz`.

| Fact | Detail |
|---|---|
| What it shows | Diffusion policy training on the `lerobot/pusht` dataset, with live plots and evaluation videos in Rerun. |
| Age | Last commit 2024-07-12. It pins `rerun-sdk >=0.17,<0.18` and the old Hydra command line of LeRobot. |
| Training scalars | `train.py:194-199` logs loss, gradient norm, learning rate, update time, data-loading time. |
| Timeline | `rr.set_time_seconds("step", step)`. An `eval_marker` scalar marks each evaluation. |
| Evaluation frames | `eval.py:371` logs each rendered frame as `rr.Image` under `simulated_episode/N`. |
| Layout | `train.py:494` sends a blueprint, thus the viewer opens with plots and videos in place. |
| Dataset viewer | `lerobot/scripts/visualize_dataset.py` logs images, `action/i`, `state/i`, reward, done, success for one episode. |

Do not install this fork. Its command line does not exist in LeRobot 0.6.
Use the pattern, not the code:

| Pattern | Our equivalent |
|---|---|
| Train a policy on `pusht` | `physicalai fit --config configs/physicalai/act/pusht/default.yaml` in `physical-ai-studio/library`. |
| Training scalars in Rerun | `tools/tb_to_rrd.py RUN_DIR` converts the TensorBoard files of a run to `training.rrd`. |
| Evaluation episodes in Rerun | `slurms/playground_view.sh` with `MODE=record`. |
| One episode of a dataset in Rerun | `view_log --save` for SO-101 MCAP files. LeRobot 0.6 has its own dataset viewer. |

### Rerun web viewer JavaScript package

Source: <https://ref.rerun.io/docs/js/stable/web-viewer/index.html>. Local copies: `_web/rerun_web_viewer_*.md`.

| Fact | Detail |
|---|---|
| Package | `@rerun-io/web-viewer` on npm. A React wrapper is `@rerun-io/web-viewer-react`. |
| Entry point | `const viewer = new WebViewer(); await viewer.start(rrd, parentElement, options);` |
| `rrd` argument | A URL of a hosted `.rrd` file, or a gRPC URL of an SDK that called `serve`. `null` gives the welcome screen. |
| Size | Set `width` and `height` in the options. Without them the canvas can show wrong. |
| Version rule | The package version equals the supported SDK version. Since 0.23, a viewer also loads the previous minor version. |
| Published versions | `latest` is 0.43.1. Version 0.42.0 exists and matches our `rerun-sdk` 0.42.0. |
| Methods | `open`, `close`, `stop`, `setTime`, `on`, `off`, `once`, `takeScreenshot`, `saveRecording`, `saveBlueprint`, `overridePanelState`, `toggleFullscreen`. |
| Options | `hideWelcomeScreen`, `allowFullscreen`, `enableHistory`, `manifestUrl`, `fallbackToken`, `width`, `height`. |
| Option names | The camelCase names are from 0.43.0. Older versions use snake_case, for example `hide_welcome_screen`. |
| Browser need | Wasm imports, top-level await and WebGL2 or WebGPU. |

Our use: `tools/serve_recordings.py` serves a page that embeds this viewer and lists every `.rrd` file below a directory.

| Test on 2026-11-12 | Result |
|---|---|
| Load the package from `cdn.jsdelivr.net` | Failed. The CDN answers 403 for the 70 MB Wasm file. |
| Load the package from the local cache (npm tarball) | The Wasm file loads and the viewer starts its renderer. |
| Render in the headless test browser | Failed: no WebGL2 in that browser. A desktop browser was not available for the test. |

### Rerun snippet index

Source: <https://github.com/rerun-io/rerun/blob/latest/docs/snippets/INDEX.md>. Local copy: `_web/rerun_snippets_index.md`.
Eight snippets are in `_web/rerun_snippets/`.

| Section of the index | Rows | Content |
|---|---|---|
| Features | 38 | Catalog server, row and column updates, custom data, dataframe queries, web viewer hosting. |
| Archetypes | 226 | One or more snippets for each of 53 archetypes, in Python, Rust and C++. |
| Views (blueprint) | 46 | 13 view types, for example `Spatial3DView`, `TimeSeriesView`, `DataframeView`. |
| Archetypes (blueprint) | 37 | 25 layout and style types, for example `TimeAxis`, `PlotLegend`, `EyeControls3D`. |

Snippets that matter for the SO-101 pipeline:

| Snippet | What it shows | Use in our pipeline |
|---|---|---|
| `howto/lerobot_export.py` | A Rerun dataset becomes a LeRobot v3 dataset with `rerun_lerobot`. | Episodes to imitation-learning data. This closes the export gap. |
| `howto/serve_web_viewer.py` | `rr.serve_grpc()` then `rr.serve_web_viewer(connect_to=uri)`. | Live view of a running job in a browser. |
| `archetypes/scalars_column_updates.py` | `rr.send_columns` with time columns and `rr.Scalars.columns`. | `tools/tb_to_rrd.py` uses this pattern. |
| `archetypes/transform3d_column_updates.py` | Many transforms in one call. | Joint and end-effector poses of an episode. |
| `archetypes/image_column_updates.py` | Many images in one call. | Wrist-camera frames of an episode. |
| `howto/time_alignment.py`, `howto/dataset_resampling.py` | Align streams with different rates. | Camera at 30 Hz with joints at 50 Hz. |
| `howto/query_videos.py` | Read video streams from a dataset. | Input of the semantic search example. |

Archetypes to use for the arm: `Scalars` (joints, rewards), `EncodedImage` or `VideoStream` (cameras), `Pinhole` (intrinsics).
Also: `Transform3D` (link poses), `Asset3D` or `Mesh3D` (arm meshes), `DepthImage`, `SegmentationImage`, `McapMessage`.

`rerun_lerobot` facts, from PyPI on 2026-11-12:

| Item | Value |
|---|---|
| Package | `rerun-lerobot` 0.3.0, "Convert Rerun RRD recordings into LeRobot v3 datasets". |
| Needs | Python 3.12 or newer, `lerobot[dataset]>=0.6.0,<0.7`, `rerun-sdk[datafusion]>=0.34`. |
| Config | `LeRobotConversionConfig(fps, index_column, action, state, task, videos)`. |
| Column names | Fully qualified, for example `/action/joint_positions:Scalars:scalars`. |
| Video input | `VideoSpec(key, path, video_format="h264")`. The path must hold a `VideoStream`. |

Risk: the SO-101 episode logs hold JPEG frames, not a `VideoStream`. The converter was not tested on them.
