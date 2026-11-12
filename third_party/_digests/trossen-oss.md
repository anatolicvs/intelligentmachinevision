# trossen-oss

## Overview

trossen-oss is a local Rerun pipeline for Trossen bimanual robot episodes.
The pipeline has four stages: collect, refine, train, deploy. Deploy is future work.
Author in `pyproject.toml`: Pablo Vela. The repo sits in the `rerun-io` GitHub organisation.
Upstream: `https://github.com/rerun-io/trossen-oss.git`.
License: MIT OR Apache-2.0. A paper is not found in repo.
The pipeline runs on one machine with the open-source in-memory Rerun catalog.

## Core Architecture

```mermaid
flowchart LR
    HF[HF dataset: trossen-mjwarp-episodes, MCAP] --> P[preprocess: McapReader + lenses + URDF FK]
    U[assets/urdf: robot.urdf, scene.urdf, offsets.json] --> P
    P --> R[outputs/rrds: episode_NNN_data.rrd, episode_NNN_urdf.rrd]
    P --> BL[outputs/robot_data_preprocessing.rbl blueprint]
    R --> REG[register: dataset trossen_oss]
    BL --> REG
    S[rerun server on port 51234] --- REG
    REG --> EN[enrich: quality layer per episode]
    REG --> Q[query: DataFusion DataFrame and SQL]
    Q --> TB[catalog Table entries]
    REG --> TR[train: RerunIterableDataset + DataLoader + MLP]
    TR --> RUN[outputs/train_run.rrd, dataset trossen_oss_runs]
```

| Directory | Role |
|---|---|
| `src/trossen_oss/preprocessing.py` | MCAP to layered RRD files, frame fix, joint scalars, forward kinematics, blueprint. |
| `src/trossen_oss/catalog.py` | Registers each episode as a catalog segment with `base` and `urdf` layers. |
| `src/trossen_oss/enrich.py` | Writes a `quality` layer from the arm-activity query. |
| `src/trossen_oss/query.py` | Cross-episode queries: joint travel per arm, velocity-limit violations. |
| `src/trossen_oss/train.py` | Toy next-joint-state MLP that streams from the catalog. |
| `tools/` | Thin `tyro` command-line entry scripts for each stage. |
| `notebooks/` | `welcome`, `analyze_sql`, `analyze_dataframe` notebooks. |
| `assets/urdf/` | Robot URDF `wxai`, scene URDF `trossen_ai_scene`, meshes, base offsets. |
| `scripts/web_blueprint.py` | Writes a reduced blueprint for the embedded web viewer. |
| `.agents/skills/` | Rerun and DataFusion agent skills used to build the repo. |

## Key Facts

| Item | Value |
|---|---|
| Task solved | Episode ingestion, curation and query for robot data. Training is a toy example. |
| Model / method | Rerun chunk-processing API, Rerun catalog, DataFusion queries, a small MLP (hidden size 64). |
| Inputs | `episode_<n>_proto.mcap` files: four compressed camera videos, joint states, transforms. |
| Outputs | RRD files, a blueprint, catalog tables, a quality verdict per episode, `train_run.rrd`. |
| Datasets | `pablovela5620/trossen-mjwarp-episodes`: 100 bimanual episodes, about 188 MB each. |
| Data origin | The dataset name holds "mjwarp". The repo does not state if the data is simulated. |
| Python version | 3.12 (`>=3.12,<3.13`). |
| Main dependencies | rerun-sdk ==0.33.0 with `catalog` and `datafusion` extras, rerun-notebook ==0.33.0, av >=15,<16, ffmpeg >=8,<9, tyro >=0.9.1,<0.10, pyserde >=0.31.2,<0.32, jaxtyping <0.3. |
| Train dependencies | pytorch >=2.2 CPU build, torchvision CPU build (pixi environment `dataloader`). |
| GPU need | None. Training runs on CPU in about 3 minutes. |
| Supported robots | Trossen bimanual setup with two `wxai` arms (URDF robot name). Each arm has 6 revolute joints and a gripper. |
| Supported sensors | Four cameras: `cam_high`, `cam_low`, left wrist camera, right wrist camera. |
| Camera model in URDF | The meshes `d405_solid.stl` and `camera_mount_d405.stl` point to an Intel RealSense D405 wrist camera. |
| Platforms | `linux-64`, `osx-arm64`, `win-64`. |

## Quickstart

Install and prepare the data (source: `README.md`, `pyproject.toml`). Run from the repo root.

```bash
pixi install
pixi run download
pixi run preprocess
```

`download` puts 10 MCAP files in `data/`. `preprocess` writes `outputs/rrds/*.rrd` and a blueprint.

Start the catalog server (source: `README.md`). Leave this process running.

```bash
pixi run serve
```

Register, enrich, query and train in a second shell (source: `README.md`).

```bash
pixi run register
pixi run enrich
pixi run query
pixi run train
```

| Task | Output |
|---|---|
| `register` | Dataset `trossen_oss` on `rerun+http://127.0.0.1:51234`. |
| `enrich` | `outputs/quality/` RRD files, registered as layer `quality`. |
| `query` | Printed tables, plus catalog Table entries. |
| `train` | `outputs/train_run.rrd`, registered in dataset `trossen_oss_runs`. |

Open the notebooks (source: `README.md`).

```bash
pixi run notebook
```

Run the checks (source: `README.md`).

```bash
pixi run -e dev check-all
pixi run -e dataloader test
```

Inference: not found in repo. The README lists Deploy as future work.

## Sim-to-Real Path

| Topic | What the repo gives |
|---|---|
| Supported arms | Trossen `wxai` arms in a bimanual scene. The repo reads recorded data only. |
| Robot drivers | Not found in repo. No code connects to an arm. |
| Cameras | Four recorded video streams. No camera driver is found in repo. |
| Data recording | Not found in repo. The input is existing MCAP files. |
| Own data | The README says to point `preprocess` at your own MCAP files. Entity paths and joints are configurable. |
| Rerun visualization | Full support: a 3D scene, four camera views, a robot-state table and joint graphs in one blueprint. |
| URDF handling | `UrdfTree` computes forward kinematics. `offsets.json` places the left and right arm bases. |
| Data curation | `enrich` flags low-motion episodes with a right-arm joint-travel cutoff of 6.0 rad. |
| Quality queries | Joint travel per arm. Velocity-limit violations for one joint. |
| LeRobot integration | No LeRobot export yet. The README lists it as future work. |
| LeRobot import skill | `.agents/skills/rerun-lerobot/SKILL.md` shows LeRobot dataset to RRD import. |
| Training from catalog | `RerunIterableDataset` streams joint scalars at 10 Hz into a PyTorch `DataLoader`. |
| Deployment runtime | Not found in repo. |

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| `pixi run serve` blocks its shell. The other tasks need the server. | Start `pixi run serve` in the background in the same Slurm job. |
| The catalog is in memory. A server restart loses every registration. | Run `register` and `enrich` again after each server start. |
| Port 51234 is fixed in the `serve` task. | Run one server per node. Or call `rerun server --port` with a free port and pass `--catalog-url`. |
| The client and the server must share a host: the URL is `127.0.0.1`. | Run all tasks on the same node. |
| `pixi run notebook` starts JupyterLab. | Forward the JupyterLab port with an SSH tunnel. |
| The Rerun viewer needs a display. | Copy the RRD files to a workstation. Or use the notebook viewer through the tunnel. |
| `download` needs internet access to Hugging Face. | Run `pixi run download` on a login node. |
| The full set needs about 35 to 40 GB of disk. | Keep `data/` and `outputs/` on scratch storage. Start with the 10-episode sample. |
| `download` skips the fetch when `data/episode_0_proto.mcap` exists. | Use `pixi run download-all` for all 100 episodes. |
| `num_workers > 0` needs the `spawn` start method. | Keep the default. `train.py` sets `spawn` itself. |
| The `train` task lives in the `dataloader` environment with CPU torch. | Expect a second environment solve on the first `pixi run train`. |
| The `dev` environment skips the torch tests. | Run `pixi run -e dataloader test` for the full suite. |
| The application id must match across recordings, blueprint and layers. | Do not rename `APPLICATION_ID` in `preprocessing.py` after registration. |
| The source MCAP tags camera videos with the wrong frame. | Keep the `CAMERA_IMAGE_PLANE_FRAMES` fix. Adapt the map for your own camera topics. |
| The repo pins Rerun 0.33.0 and uses `rerun.experimental` APIs. | Do not upgrade Rerun without a test run. |
| The MLP predicts the next joint state only. It is not a policy. | Use the repo for data tooling. Train policies in another framework. |
