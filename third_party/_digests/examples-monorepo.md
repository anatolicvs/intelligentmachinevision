# examples-monorepo

## Overview

| Item | Value |
|---|---|
| What | A Pixi workspace of computer vision packages that log to Rerun. |
| Author | `pablo vela <pablovela5620@gmail.com>` (`pixi.toml`, `[workspace].authors`). |
| Upstream | `https://github.com/rerun-io/examples-monorepo.git` |
| Commit | `59b2d3a9884076429c7e9623c58ab2dc913969a7` (2026-11-10). |
| License | No root `LICENSE` file: not found in repo. Some packages ship their own license. |
| Size | 44 directories in `packages/`, 9 recipes in `recipes/`, more than 100 environments. |

- The repo holds perception models, SLAM, reconstruction, dataset converters and Rust kernels.
- Each package logs its result as a Rerun recording (`.rrd`) or as a Rerun catalog layer.
- One root `pixi.toml` holds all dependencies, tasks and environments.
- All GPU environments use CUDA 13.0, PyTorch 2.12, TensorRT 11.2.1.2 and `rerun-sdk` 0.42.0.
- The repo has no robot code: no MuJoCo, no URDF, no LeRobot export, no SO-101 support.
- `packages/sapiens2-pose` is absent in this checkout. So is `sapiens2_pose/api/fast_onnx.py`.
- Commit `d2aff79` is not an object in this clone. Sapiens2 pose now lives in `posekit.models.sapiens`.

## Core Architecture

```mermaid
flowchart TD
    subgraph L0["Recipes and native kernels"]
        R["recipes/*-src<br/>MASt3R, DINOv3, Sapiens2, ViPE, Brush"]
        K["Rust and Mojo kernels<br/>tsdf-rs, depth-png, handfit, lietorch-mojo, kornia-staging"]
    end
    subgraph L1["Shared libraries"]
        S["simplecv<br/>video I/O, cameras, RerunTyroConfig"]
        T["trtkit<br/>torch, ONNX Runtime, TensorRT"]
    end
    subgraph L2["Perception models"]
        M["monoprior, zipdepth, prompt-da<br/>depth, normals, multiview"]
        G["sam3, sam2-streaming<br/>segmentation"]
        P["posekit, handtrack<br/>body and hand pose"]
    end
    subgraph L3["Pipelines"]
        SL["mast3r-slam, dpvo, metrictrail, slam-rs, robocap-slam"]
        RC["pysfm, mvs, gauss-surf, gsplat-rust-renderer"]
        HC["mamma, lamp, exo-calib, mv-api, selfcap-*"]
        DS["dataforge, arkitscenes-download, slam-evals, egoexo-forge"]
    end
    O["Rerun output<br/>.rrd file, live viewer, catalog layer"]
    R --> L2
    K --> L3
    S --> L2
    T --> L2
    L2 --> L3
    S --> L3
    L3 --> O
    L2 --> O
```

| Top-level directory or file | Role |
|---|---|
| `packages/` | Own code. One directory per package: module, `tools/`, `tests/`. |
| `recipes/` | Upstream projects, each pinned to one commit, built with rattler-build. |
| `ci/` | `check_gate_line.sh`, `pyrefly_site_args.py`, three repo-structure tests. |
| `pixi.toml` | Workspace, features, tasks, environments. 4550 lines. |
| `pixi.lock` | The locked solve. Use `--frozen` to keep it. |
| `AGENTS.md` | Contributor rules: platforms, package layout, Rerun tools, gotchas. |
| `.agents/skills/` | Agent skills, for example `add-model`. |
| `ruff.toml`, `pyrefly.toml` | Fallback lint and typecheck configuration. |

Pixi workspace organisation (`pixi.toml`, `AGENTS.md`):

| Concept | Fact |
|---|---|
| Platforms | `linux-64`, `linux-aarch64`, `osx-arm64`, `linux-64-cuda13`, `linux-aarch64-cuda13`. |
| CUDA platforms | They carry the virtual packages CUDA 13.0 and glibc 2.35. |
| Shared features | `common` (Rerun, Gradio, simplecv), `cuda`, `catalog-common`, `rerun-prerelease`, `dev`. |
| Package feature | `[feature.NAME]` holds dependencies, `PACKAGE_DIR` and tasks with `cwd = "packages/NAME"`. |
| Environments | `NAME` is the production environment. `NAME-dev` adds ruff, pytest, beartype, pyrefly. |
| Pixi version | `requires-pixi = ">=0.83"`. |
| Channels | `https://prefix.dev/ai-demos`, `https://prefix.dev/conda-forge`. Mojo uses `https://conda.modular.com/max/`. |
| CI | Hosted runners install only the `ci` environment. Authors run `gate` locally. |

Run a package task from the repo root:

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/examples-monorepo
pixi task list -e monoprior
pixi install -e monoprior --frozen
pixi run -e monoprior --frozen monoprior-relative-depth
```

## Package Catalog

GPU need "CUDA 13" means that the environment composes the `cuda` feature.

| Package | What it does | Input -> output | GPU need | Relevance to our purpose |
|---|---|---|---|---|
| `agent-traces` | Converts Claude Code and Codex sessions to recordings. | session transcripts -> `.rrd` | None | None: no robot or vision use |
| `arkitscenes-download` | Downloads ARKitScenes and writes layered recordings. | ARKitScenes -> `.rrd` layers | None | Low: iPhone dataset only |
| `asmk-rs` | Rust port of the ASMK binary-signature helpers. | arrays -> arrays | None | None: build part of mast3r-slam |
| `dataforge` | Downloads, converts, registers and views datasets. | raw datasets, MCAP, mp4 -> `.rrd` layers | None | Medium: MCAP to `.rrd` reference code |
| `depth-png` | Rust lossless 8/16-bit depth PNG codec. | depth array -> PNG bytes | None | Low: depth storage helper |
| `depth-video-viewer` | Custom Rerun 0.42 viewer for depth as AV1 video. | depth frames -> `DepthVideoStream` | Viewer GPU | Low: temporary scaffolding |
| `dpretrieval` | ORB image retrieval for DPVO loop closure. | images -> matches | None | None: build part of dpvo |
| `dpvo` | Deep Patch Visual Odometry with Mojo kernels. | mono video -> camera poses, `.rrd` | CUDA 13 | Low: wrist camera trajectory check |
| `egoexo-forge` | Gradio and Rerun tools for ego/exo human datasets. | HoCap, EgoDex, Assembly101 -> viewer | CUDA 13 | Low: human manipulation dataset viewer |
| `exo-calib` | Calibrates static cameras from human keypoints. | catalog segment with a person -> extrinsics layer | CUDA 13, TensorRT | Low: needs a person, no fiducials |
| `gauss-surf` | Surface-aligned Gaussian splats for ARKitScenes. | catalog layers -> splat, depth, normals | CUDA 13 | Low: ARKitScenes catalog only |
| `gsplat-rust-renderer` | Gaussian-splat viewer and Brush training in Rust. | PLY or COLMAP scene -> splat, viewer | wgpu GPU | Medium: splat of the real scene |
| `handfit` | Native Levenberg-Marquardt hand-pose fit. | 2D keypoints, cameras -> hand pose | None | Low: part of handtrack |
| `handtrack` | MEgATrack hand tracking: DetNet, KeyNet, fit, tracker. | multi-camera head rig video -> hand poses | CUDA 13 | Low: head-rig cameras, not ours |
| `hexels` | Benchmarks Hexels against Brush 3DGS. | datasets, checkpoints -> scores | CUDA 13 | None: rendering benchmark |
| `hexels-mojo` | Hexels CUDA extensions in Mojo. | tensors -> tensors | CUDA GPU | None: build part of hexels |
| `kornia-staging` | Rust code staged for the Kornia organisation. | library | None | None: internal Rust library |
| `lamp` | LAMP multi-camera 3D people tracking. | four synced cameras -> SMPL tracks | CUDA 13 | None: CC-BY-NC, body tracking |
| `lietorch-mojo` | lietorch Lie-group API on Mojo kernels. | tensors -> tensors | CPU or CUDA | Low: dependency of SLAM packages |
| `live-rerun` | Streams OAK H.264/H.265 to Rerun without transcode. | OAK camera -> live viewer, `.rrd` | None | Medium: rig schema, OAK only |
| `mamma` | Streaming multiview SMPL-X body capture. | synced videos -> SMPL-X, `.rrd` | CUDA 13 | Low: gated data, full body |
| `mast3r-slam` | Dense monocular SLAM on MASt3R priors. | mono video -> poses, dense points, TSDF mesh | CUDA 13 | High: scene geometry from one video |
| `metrictrail` | MetricTrail monocular SLAM at metric scale. | mono video -> metric poses, depth, normals | CUDA 13 | Medium: metric scale for real-to-sim |
| `monoprior` | Monocular depth, metric depth, normals, multiview calibration. | image, video, image set -> depth, cameras, `.rrd` | CUDA 13 | High: wrist depth and camera estimate |
| `mv-api` | Full ego/exo pipeline for raw HOCap. | HOCap dataset -> poses, `.rrd` | CUDA 13 | Low: dataset-specific pipeline |
| `mvs` | Multi-view stereo depth with live TSDF mesh. | catalog video and poses -> depth, mesh | CUDA 13, NVDEC | Low: needs ARKit catalog poses |
| `posekit` | One API for detection, pose, segmentation and 3D hands. | video -> boxes, keypoints, masks, hand meshes | CUDA 13 | High: 3D hands from one video |
| `prompt-da` | Prompt Depth Anything depth completion. | RGB and sparse lidar depth -> dense metric depth | CUDA 13 | Low: needs a lidar depth prompt |
| `pysfm` | COLMAP SfM through pycolmap. | images or video -> poses, sparse points, `.rrd` | GPU optional (`use_gpu`) | High: camera intrinsics and scene poses |
| `pyvrs-viewer` | Converts VRS recordings to `.rrd` with AV1. | `.vrs` -> `.rrd` | NVENC optional | None: Meta VRS format |
| `robocap-live` | Live SLAM and hand tracking on a RoboCap. | six cameras and IMU -> Rerun | RK3588 or ONNX Runtime | Low: RoboCap hardware only |
| `robocap-slam` | Multicamera odometry and SLAM with cuVSLAM. | calibrated multi-camera video -> poses | NVIDIA GPU | Low: glibc 2.39 wheel |
| `sam2-streaming` | Vendored SAM 2 fork for frame streaming. | frames and prompts -> masks | CUDA 13 | Medium: bounded-memory mask tracking |
| `sam3` | Text-conditioned SAM3 image and video segmentation. | video and text prompt -> masks, boxes, `.rrd` | CUDA 13 | High: cube masks for success checks |
| `selfcap-curate` | Aligns clocks and calibrates SelfCap episodes. | private catalog episodes -> calibration layers | CUDA 13 | None: private datasets |
| `selfcap-soma` | Fits SOMA body shape and upper-body pose. | catalog keypoints -> body fit | None stated | None: body model fitting |
| `simplecv` | Shared video, camera, rig and Rerun logging utilities. | library | CUDA 13 environment | High: Rerun logging and video helpers |
| `slam-evals` | Ingests VSLAM-LAB benchmarks into a catalog. | benchmark sequences -> `.rrd` layers | None | Low: SLAM benchmark browser |
| `slam-rs` | Visual-inertial odometry with a Rust core. | catalog recordings -> poses | CPU or wgpu | Low: needs IMU and catalog |
| `trtkit` | PyTorch to ONNX to TensorRT export and runtimes. | `torch.nn.Module` or ONNX -> engine, runtime | CUDA 13, TensorRT | High: policy and encoder acceleration |
| `tsdf-rs` | Sparse colour TSDF fusion and marching cubes in Rust. | depth, `K`, pose -> mesh | None | Medium: mesh for MuJoCo assets |
| `vipe-mojo` | ViPE DROID/SLAM kernels in Mojo. | tensors -> tensors | CPU or CUDA | None: build part of metrictrail |
| `vistadream` | Single-image 3D reconstruction to a Gaussian scene. | one image -> Gaussian scene | CUDA 13 | Low: generated scene, no README |
| `zipdepth` | ZipDepth training, evaluation and TensorRT export. | images, pseudo-labels -> checkpoint, engine | CUDA 13 | Medium: fast depth student, MIT |

## Packages That Matter for Our Pipeline

Run all commands from the repo root. Add `--rr-config.headless` on a node without a display.

### simplecv

- Source: `packages/simplecv/README.md`, `simplecv/rerun_log_utils.py`, `AGENTS.md` ("Rerun Tools").
- Install: `pixi install -e simplecv --frozen`.
- Test: `pixi run -e simplecv-dev --frozen tests`.
- API: `RerunTyroConfig` has the fields `save`, `connect`, `serve`, `headless`, `live`, `port`.
- API: `video_io.TorchCodecVideoReader` decodes video on the GPU. `video_encoder.VideoEncoder` writes AV1 or H.265.
- API: `rerun_rig_logger.log_rig_static` and `log_rig_pose_stream` log a camera rig.
- Data: none for the library. Example tasks download from Hugging Face.
- Job (judgment): reuse `RerunTyroConfig` and the rig logger in our MCAP to `.rrd` converter.

### trtkit

- Source: `packages/trtkit/README.md`, `src/trtkit/onnx_export.py`, `src/trtkit/trt_builder.py`.
- Install: `pixi install -e trtkit --frozen`. Test: `pixi run -e trtkit-dev --frozen tests`.
- API: `export_onnx(model, example_inputs, out_path, input_names=..., output_names=...)`.
- API: `ensure_engine(onnx_path, TrtBuildConfig(max_batch_size=..., opt_batch_size=..., precision="fp16"))`.
- API: `TensorRtRuntime(engine_path)` maps a dict of CUDA tensors to a dict of CUDA tensors.
- Writes: engines to `~/.cache/trtkit/trt`. Set `TRTKIT_TRT_CACHE` to change the directory.
- Rule: an engine is valid for one TensorRT version and one GPU compute capability.
- Job (judgment): export the PPO actor and the vision encoder, then run them in the control loop.

### monoprior

- Source: `packages/monoprior/README.md`, `monopriors/apis/metric_depth.py`, `pixi.toml` lines 461-647.
- Run metric depth: `pixi run -e monoprior --frozen monoprior-metric-depth`.
- Run relative depth: `pixi run -e monoprior --frozen monoprior-relative-depth`.
- Run video depth: `pixi run -e monoprior --frozen monoprior-video-depth`.
- Run camera estimate from an image set: `pixi run -e monoprior --frozen monoprior-multiview-calibration`.
- Models: MoGe v1/v2, UniDepth, Depth Anything v1/v2, Video Depth Anything, ZipDepth, VGGT, G3T, DSINE.
- Data: the tasks download examples from `pablovela5620/monoprior-example` on first run.
- `tools/demos/calibrate_synced_videos.py` calibrates synced, uncalibrated videos of a static rig. It has no pixi task.
- Job (judgment): metric depth for the wrist camera, and a first overhead-to-wrist camera estimate.

### sam3

- Source: `packages/sam3/README.md`, `src/sam3/api/video_stream.py`, `pixi.toml` lines 1047-1087.
- Install: `pixi install -e sam3`.
- Run: `pixi run -e sam3 --frozen sam3-video-stream --video-path path/to/video.mp4`.
- Other tasks: `sam3-video-batch`, `sam3-video-chunk`, `sam3-app`, `sam3-annotated-app`.
- Flags: `--prompt` (default `person`), `--max-frames`, `--model-config.dtype`, `--rr-config.*`.
- Data: one video. The checkpoint `facebook/sam3` downloads from Hugging Face at runtime.
- Writes: masks and boxes to Rerun.
- Job (judgment): track the cube in episode videos for success labels and reward checks.

### pysfm

- Source: `packages/pysfm/README.md`, `pysfm/apis/pycolmap_vid_recon.py`, `pixi.toml` lines 1463-1557.
- Run on a video: `pixi run -e pysfm pysfm-vid-recon-demo`.
- Run on images: `pixi run -e pysfm pysfm-sfm-reconstruction-demo`.
- Flags: `--config.video-path`, `--config.num-frames` (100), `--config.camera-model` (`SIMPLE_RADIAL`).
- Data: a monocular video, a multi-camera rig, or an image directory.
- Writes: a COLMAP model in `output/` beside the video, and a recording.
- A task `pysfm-brush-train-kitchen-5k` trains a Brush Gaussian splat from an SfM result.
- Job (judgment): intrinsics and poses of the real workspace for real-to-sim alignment.

### mast3r-slam

- Source: `packages/mast3r-slam/README.md`, `pixi.toml` lines 1914-2080.
- Run: `pixi run -e mast3r-slam --frozen mast3r-slam-example-fast` (224 px).
- Run: `pixi run -e mast3r-slam --frozen mast3r-slam-example-base` (512 px).
- Own video, from `packages/mast3r-slam`: `python tools/mast3r_slam_inference.py base --dataset data/normal-apt-tour.mp4 --img-size 512`.
- First run: builds Mojo kernels, downloads about 1 GB of checkpoints and an example video.
- Writes: camera poses, dense points and a TSDF mesh (`tsdf-rs`) to Rerun.
- Limit: tracking does not recover after it is lost in a new area (README, "Known limitations").
- Job (judgment): dense geometry of the table scene from a phone video.

### posekit

- Source: `packages/posekit/README.md` ("Hands"), `pixi.toml` lines 1108-1340.
- Run WiLoR: `pixi run -e posekit-hands --frozen posekit-video-hands --rr-config.headless --rr-config.save /tmp/hands.rrd wilor tensorrt wilor tensorrt`.
- Flags: `--video-path`, `--fx --fy --cx --cy`, or `--hfov-deg` (default 65 degrees).
- Other tasks: `posekit-video-pose`, `posekit-video-track`, `posekit-hands-app`, `posekit-hands-bench`.
- Data: one video. Weights download at runtime.
- Writes: 2D boxes, 21 hand joints in 3D and hand meshes in the camera frame.
- Roles also include `PromptableSegmenter` (SAM3) and `VideoSegmenter` (SAM2-streaming).
- Job (judgment): hand trajectories from human demonstration videos for retargeting.

## Integration Plan

| Pipeline stage | Package | Concrete use |
|---|---|---|
| Camera calibration (wrist + overhead, hand-eye) | no package | No ChArUco, AprilTag or hand-eye solver exists in the repo. |
| Camera calibration, intrinsics only | `pysfm` | `pysfm-vid-recon-demo` estimates a `SIMPLE_RADIAL` camera from a video. |
| Camera calibration, coarse extrinsics | `monoprior` | `calibrate_synced_videos.py` gives a metric static rig. Judgment: use as a first estimate. |
| Real-scene capture and reconstruction | `mast3r-slam`, `pysfm`, `metrictrail` | Video -> poses and dense geometry. |
| Mesh for sim assets | `tsdf-rs` | `TsdfVolume.integrate` then `extract_mesh`. No MuJoCo export exists. |
| Depth for the wrist camera | `monoprior`, `zipdepth` | MoGe-2 metric depth. ZipDepth is the fast model with a TensorRT export task. |
| Object segmentation and tracking | `sam3`, `sam2-streaming` | Text prompt -> cube masks per frame. |
| Human hand and pose capture | `posekit` | `posekit-video-hands` with WiLoR or EgoHand. |
| Episode logging and visualization in Rerun | `simplecv`, `dataforge` | `RerunTyroConfig`, rig logger. `dataforge/das_ego` reads MCAP. |
| Model export and acceleration | `trtkit` | `export_onnx`, `ensure_engine`, `TensorRtRuntime`. |
| Dataset curation and LeRobot export | no package | No LeRobot code exists. `dataforge` registers `.rrd` layers in a catalog only. |
| Evaluation | no package | `slam-evals` scores SLAM, not policies. |

First 5 steps:

1. Load pixi 0.83.

   ```bash
   module load maxwell pixi
   ```

2. Read the glibc version of a GPU node.

   ```bash
   ldd --version | head -1
   ```

3. Install the `monoprior` environment.

   ```bash
   cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/examples-monorepo
   pixi install -e monoprior --frozen
   ```

4. Run metric depth without a display.

   ```bash
   cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/examples-monorepo
   pixi run -e monoprior --frozen monoprior-metric-depth --rr-config.headless --rr-config.save /tmp/metric_depth.rrd
   ```

5. Build a TensorRT engine from a policy ONNX file.

   ```bash
   cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/examples-monorepo
   ONNX=/tmp/policy.onnx
   pixi run -e trtkit --frozen python -c "from pathlib import Path; from trtkit import TrtBuildConfig, ensure_engine; print(ensure_engine(Path('$ONNX'), TrtBuildConfig(max_batch_size=1, opt_batch_size=1, precision='fp16')))"
   ```

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| The login node has glibc 2.34. The CUDA platforms require glibc 2.35. | Judgment: `pixi install` of a `cuda` environment fails. Test `CONDA_OVERRIDE_GLIBC=2.35`. |
| The TensorRT wheels are `manylinux_2_35` (`pixi.toml` line 14). | Judgment: the TensorRT import can fail on glibc 2.34 after an override. Test the import first. |
| `cuvslam` is a `manylinux_2_39` wheel. | Do not use `robocap-slam` on this cluster. |
| All GPU environments use CUDA 13.0. | Judgment: CUDA 13 does not support Volta. Use A100, L40S, H100 or H200. |
| The default `pixi` is 0.63.2. The workspace requires 0.83. | Run `module load maxwell pixi`. It gives 0.83.0. |
| No display: `rr.spawn()` fails and each `rr.log()` call blocks (`AGENTS.md`). | Pass `--rr-config.headless` and `--rr-config.save` to each Rerun CLI. |
| The `dpvo` README says Rerun fails without `DISPLAY`. | Use the same two flags. |
| Gradio apps bind to `127.0.0.1`. | Use an SSH tunnel. The Rerun web viewer needs HTTPS or localhost. |
| Tasks download data and weights from Hugging Face at runtime. | Run the download tasks on a node with network. Set `HF_HOME` to project storage. |
| `mast3r-slam` and `dpvo` also use `curl` to GitHub. | Run the first task on a node with network. |
| `facebook/sam-3d-body-dinov3` is gated (`posekit` README). | Request access. Then run `hf auth login`. |
| `facebook/sam3` gate status: not found in repo. | Judgment: the model is gated on Hugging Face. Request access first. |
| X-Lens weights are gated and CC-BY-NC (`monopriors/third_party/xlens`). | Do not use them for commercial work. |
| LAMP code and weights are CC-BY-NC 4.0. | Non-commercial use only. |
| Fast-FoundationStereo uses the NVIDIA Source Code License. | Research and non-commercial use only. |
| The vendored DINOv2 model card in `promptda` says CC-BY-NC. | Check the license before commercial use of PromptDA. |
| DINOv3, Sapiens2 and SAM 3D Body use Meta licenses (`recipes/README.md`). | Read each license file in the recipe. |
| MAMMA data and SMPL-X are license-gated. SelfCap data is private. | Do not plan on `mamma`, `selfcap-curate` or `selfcap-soma`. |
| Four recipes declare no license: `asmk-src`, `brush-src`, `hexels-src`, `mast3r-src`. | Read the upstream license before redistribution. |
| A TensorRT engine is locked to one GPU compute capability. | Build one engine per GPU type. Use a cache directory per GPU type. |
| `egohand-fast` uses NVFP4 and needs a Blackwell GPU (`posekit` README). | Use `egohand-fast-bf16` on A100, L40S, H100 and H200. |
| TensorRT dynamic batch fails for ZipDepth-base (`trtkit` README). | Export with `dynamic_batch_max=None`. Build one engine per batch size. |
| Mojo kernels compile "for the local GPU" (`pixi.toml`). | Judgment: build on the GPU type that runs the job. |
| `torchcodec` decodes on NVDEC. `pick_ffmpeg_encoder` prefers NVENC. | Judgment: A100 and H100 have no NVENC. The code then uses `libsvtav1`. |
| The dev environment runs beartype and can be 2 times slower. | Use the production environment for long jobs. |
| Pixi joins a multiline task `cmd` into one line. | Chain commands with `&&`. |
| `rerun server` keeps catalog registrations in memory only. | Keep a script that registers the layers again. |
| An environment is 4-18 GB (`AGENTS.md`). | Put the pixi cache on project storage, not in `$HOME`. |
| `pixi install` writes `.pixi/` into the repo directory. | Accept this, or set a detached environment directory in the pixi configuration. |
| `live-rerun` supports OAK cameras only, with `depthai==2.27.0.0`. | Write a new source in `sources/` for a USB camera. |
| `exo-calib` needs a person in view and a Rerun catalog. | Use a fiducial tool outside this repo for hand-eye calibration. |
| `agent-traces` recordings can hold secrets. | Do not share the converted files. |
