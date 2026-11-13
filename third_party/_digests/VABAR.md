# VABAR

## Overview

VABAR is the Variational Automation Benchmark for Agentic Robotics, from Berkeley AUTOLAB and NVIDIA.
A robot does one job many times. The shape and the pose of the objects change in a known range.
The benchmark has 6 task classes, 2 levels for each class and 30 seeded instances for each level.
VABAR is a task collection for RoboSimStudio. It is not a fork.
RoboSimStudio runs the tasks on the Newton physics engine.
Each task ships a scripted routine and one or more Graph-as-Policy (GaP) graphs.
Upstream URL: `https://github.com/BerkeleyAutomation/VABAR.git` (checkout `64b594e`, 2026-11-09, "VABAR 1.0 release").
License: Apache-2.0. The robot models keep their own licenses (`NOTICE`, `ASSET_PROVENANCE.md`).
The package name is `vabar`, version 1.0.0. The paper is under review for ICRA 2027.

| Term | Meaning |
|---|---|
| Task class | One job, for example tool hanging. The code name is "suite". |
| Variant | One `.task` document of a suite. The repo has 374 variants. |
| Level | Difficulty tier: L1 or L2. |
| Cell | One task class at one level. The benchmark has 12 cells. |
| Instance | One frozen `(task, episode)` pair of a cell. Each cell has 30 instances. |
| Routine | The scripted solution of a task. It reads the simulator state. |
| Graph | A GaP workflow: `workflow.json` and node scripts. |
| Reference graph | The graph that a person wrote for a cell. The benchmark scores it. |
| Skill | One reusable node bundle for perception, grasp, motion or verification. |

## Core Architecture

```mermaid
flowchart LR
  T[tasks/SUITE<br/>.suite and .task documents] --> V[vabar.install<br/>add_task_root]
  A[assets/<br/>robots, meshes, hulls] --> V
  V --> R[RoboSimStudio<br/>Newton, Warp, MuJoCo Warp]
  B[benchmark/vabar_v1.json<br/>12 cells, 30 instances each] --> C[vabar bench]
  C -->|writes jobs.py| R
  R -->|RGB-D, robot state| G[GaP graph runtime]
  S[robot_skills/ and open-robot-skills<br/>33 skills] --> G
  G -->|SAM 3, GroundingDINO, VLM| P[Perception]
  G -->|cuRobo| M[Motion plan]
  P --> G
  M --> R
  R --> O[outputs/CONFIG/CELL<br/>success, cycle time, video, traces]
```

| Directory | Role |
|---|---|
| `tasks/<suite>/` | One suite: `.suite`, `.task`, `staging.py`, `scenes.py`, `routine.py`, `tools.py`, `assets/`, `graphs/`. |
| `tasks/_shared/scripts/` | Graph node scripts that more than one suite uses. |
| `assets/` | Tool-sorting workcell export and the robot models. |
| `benchmark/` | Frozen instance documents and `vabar_v1.json`. |
| `robot_skills/` | 20 GaP skill bundles for the cable tasks. |
| `vabar/` | CLI, benchmark runner, config loader, routine hook, MPS and warmup helpers. |
| `vabar/configs/` | `default.toml`, `fast.toml`, `paper.toml`. |
| `docs/` | `benchmark.md`, `running_graphs.md`, `VALIDATION.md`, `validation/`. |
| `isaaclab_arena/` | The same benchmark on Isaac Lab Arena. It has its own setup. |
| `tests/` | 10 pytest files for config, MPS, warmup and release checks. |

| Task class | Suite | Variants | Setting | Robot | Level 1 | Level 2 |
|---|---|---|---|---|---|---|
| Tool sorting | `tool_sort` | 71 | Workshop | Franka | Separated tools. | Tools overlap and hide each other. |
| Tool hanging | `tool_hanging` | 13 | Workshop | Franka | One tool, known fixture pose. | Many tools, random poses. |
| Gear meshing | `gear_mesh` | 204 | Assembly | Franka | Two gears. | Three gears. |
| Syringe packing | `syringe_packing` | 64 | Healthcare | Franka, Robotiq gripper | Separated targets. | Clutter, many syringe types. |
| Cable insertion | `usbc_insert` | 6 | Data centre | YAM, two arms | Fixed port, small offset. | Random port pose. |
| Cable routing | `cable_route` | 16 | Data centre | YAM, two arms | 2 to 3 pegs. | 4 to 6 pegs, many turns. |

## Key Facts

| Item | Value |
|---|---|
| Simulator | Newton 1.7.0 through RoboSimStudio. Warp 1.18.0, `mujoco` 3.15.0, `mujoco-warp` 3.15.0. |
| RoboSimStudio pin | `KeplerC/robosimstudio@39b7a6e`: upstream and 9 runtime commits that upstream has not merged. |
| Graph runtime pin | `KeplerC/graph-as-policy@06dd619`. |
| Motion planner | cuRobo `v0.8.0`. |
| Python | `>=3.12`. The package manager is `uv`. |
| Torch | 2.10.0. |
| Renderers | `rtx` (the `ovrtx` path tracer) and `tiled`. Syringe packing uses `tiled` in each config. |
| Perception models | SAM 3 (gated on Hugging Face), GroundingDINO, one VLM. |
| VLM use | Tool sorting reads the bin labels. Some perception skills use the VLM for grounding. |
| Install size | About 12 GB for `uv sync`. The checkout is 321 MB. |
| Submodules | 3, all below `isaaclab_arena/external/`. The Newton path does not need them. |
| Policy types | `routine`, `graph`, `idle`, or a dotted path to your own policy class. |
| Learned policy | Not found in repo. The baselines are graphs and a coding agent. |

### How the benchmark counts success

| Task type | Trial unit | Rule |
|---|---|---|
| Independent objects (tool sorting, tool hanging) | One object | Rate = objects done / objects. |
| Hung tool | One tool | No hand is within the tool radius for 1 s. |
| Sequential task (gear meshing) | One instance | The repo reports subgoals as a diagnostic only. |
| Cycle time | One trial | Simulated time from policy start to the end. The median covers successful trials. |

### Published results

Success rate in percent, N = 30 for each cell. Source: `docs/benchmark.md`.
"Human graph" is the reference graph on Newton, as the paper reports it.
"This release" is the range over repeated runs with `--config fast --limit 30`.
"Claude Code" is a coding agent (Claude Opus 5) with no skill library.
"Auto graph" is a graph that the same model generates with the skill library.

| Task class | Level | Human graph | This release | Claude Code | Auto graph |
|---|---|---|---|---|---|
| Tool sorting | L1 | 47.1 | 72 to 81 | 0.0 | 26.7 |
| Tool sorting | L2 | 33.7 | 57 to 64 | 0.0 | 13.3 |
| Tool hanging | L1 | 86.7 | 98 to 100 | 16.7 | 33.3 |
| Tool hanging | L2 | 81.7 | 83 to 93 | 10.0 | 10.0 |
| Gear meshing | L1 | 100.0 | 98 to 100 | 0.0 | 70.0 |
| Gear meshing | L2 | 90.0 | 89 to 92 | 0.0 | 60.0 |
| Syringe packing | L1 | 87.0 | 87 to 90 | 0.0 | 33.3 |
| Syringe packing | L2 | 63.0 | 47 to 63 | 0.0 | 12.1 |
| Cable insertion | L1 | 86.7 | 100 | 0.0 | 36.7 |
| Cable insertion | L2 | 30.0 | 67 to 80 | 0.0 | 23.3 |
| Cable routing | L1 | 46.7 | 50 to 77 | 3.3 | 36.7 |
| Cable routing | L2 | 46.7 | 40 to 70 | 0.0 | 13.3 |

One run does not fix these numbers. Tool sorting scored 7 of 30 and 13 of 30 on the same settings.

### Cost of one cell

Source: `docs/benchmark.md`, one RTX PRO 6000 (96 GB), `--config fast --limit 30`, warm shader cache.

| Cell | Wall time L1 | Wall time L2 | GPU peak | Workers |
|---|---|---|---|---|
| Tool hanging | 5 to 8 min | 12 to 17 min | 22.5 to 23.6 GB | 2 waves of 8 worlds |
| Gear meshing | 10 to 14 min | 13.7 to 15.0 min | 42.6 to 43.2 GB | 8 |
| Syringe packing | 13 to 14 min | 31 to 35 min | 40 GB | 16 |
| Cable insertion | 16.5 min | 25 to 30 min | 40.2 to 45 GB | 8 |
| Tool sorting | 12 to 14 min | 28 to 37 min | 90 GB | 15 |
| Cable routing | About 16 min | 21 to 23 min | 11.7 to 12.2 GB | 2 waves of 15 worlds |

The `paper` config needs hours for each cell.
On a smaller GPU the runner uses `floor((free GB - shared_gb) / worker_gb)` workers.
A 48 GB GPU runs the full worker count for each cell but tool sorting (6 workers, not 15).

## Quickstart

Run all commands from `/data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR`.
Installed in this project without the RTX renderer. See "Verified in This Project".

Install without the RTX renderer (source: `README.md`, `pyproject.toml` group `rtx`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR
module load maxwell pixi
UV_NO_GROUP=rtx pixi exec uv sync --managed-python --python 3.12
```

List the variants (source: `README.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR
pixi exec uv run python -m vabar list
```

Check that each suite loads (source: `vabar/cli.py`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR
pixi exec uv run python -m vabar probe
```

Run the scripted routine with a video (source: `README.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR
pixi exec uv run python -m vabar run --task tool_hanging/wrenches_level1 --solve routine --record
```

Open the Studio in a browser (source: `README.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR
pixi exec uv run python -m vabar studio --task gear_mesh/gearmesh-easy-pair-01 --port 8080
```

Print the commands of one cell, without a run (source: `README.md`):

```bash
cd /data/dust/user/oezkanay/src/ethz-course-2026/third_party/VABAR
pixi exec uv run python -m vabar bench --cell tool_hanging/L1 --print
```

| Command | Purpose |
|---|---|
| `vabar list` | Print each suite and variant. |
| `vabar run` | Run one solution on the episodes of one task. |
| `vabar studio` | Open one task in the Studio. Drive the arms by hand, run a routine or a graph, record video. |
| `vabar bench` | Run one solution on a frozen cell. |
| `vabar warmup` | Compile the RTX shader cache and the Warp kernels. First run: 5 to 8 min. |
| `vabar probe` | Check that each suite loads on the installed RoboSimStudio. |

| Flag | Purpose |
|---|---|
| `--solve` | `routine`, `graph`, `idle` or a dotted path to a policy class. |
| `--graph` | Graph label, for example `gt`, `gap_perception`, `mate`. |
| `--episodes` | `0:30` or `3,7,11`. |
| `--workers N` | Run episodes in parallel. |
| `--config` | `default`, `fast`, `paper` or a `.toml` file. `VABAR_CONFIG` sets it too. |
| `--set key=value` | Change one config key, for example `clock=free`. |
| `--no-privileged` | Hide the `sim.*` ground-truth tools from the graph. |
| `--perception vision` | Use RGB-D and detectors. |
| `--motion curobo` | Plan collision-free motion. It needs the cuRobo tool bundle. |
| `--bus-timeout 180` | Give a tool request 180 s. The default 30 s stops a cuRobo plan. |
| `--trace-dir DIR` | Keep `dag_trace.json` and `node_data/` for each episode. |
| `--record --record-from-motion` | Keep video and state from the first arm motion. |

### What a graph run needs

| Need | Detail |
|---|---|
| Skill library | `KeplerC/open-robot-skills@b15859a`, as a sibling directory of `VABAR/`. `VABAR_OPEN_ROBOT_SKILLS` gives a different path. |
| Graph runtime checkout | `KeplerC/graph-as-policy@06dd619`, as a sibling directory. |
| cuRobo tool bundle | `uv sync` in `open-robot-skills/tools/curobo` with `CUDA_HOME` set. It compiles CUDA kernels. |
| SAM 3 | Accept the license on Hugging Face. Set `HF_TOKEN`. Without it: `GatedRepoError: 401`. |
| VLM | `GAP_VLM_PROVIDER`, `GAP_VLM_BASE_URL`, `GAP_VLM_API_KEY`, `GAP_VLM_MODEL`. |
| Internet | The models download on first use. The VLM is a remote API. |

The scripted routine needs only `uv sync`.
The `gt` graphs read the simulator state. They help you debug. The benchmark does not score them.

## Fit for This Project

| Question | Answer |
|---|---|
| Does it install on the Maxwell cluster? | Yes, without the RTX renderer. |
| RTX renderer | No. The `ovrtx` wheel has the tag `manylinux_2_35`. The nodes have glibc 2.34. |
| Without RTX | `UV_NO_GROUP=rtx` leaves `ovrtx` out. The `tiled` renderer stays. Each suite builds and resets. |
| Cable cells | Their recipes set `--renderer rtx`. Expect that they do not run on the cluster. |
| Other cells | The default config sets `renderer = "rtx"`. The perception thresholds come from RTX images. Scores can change with `tiled`. |
| GPU memory | An H200 has more memory than each cell needs but tool sorting (90 GB peak). |
| MPS | The `default` config starts a private NVIDIA MPS daemon. Not tested under Slurm. |
| Isaac Lab Arena path | No. It needs Isaac Sim, about 100 GB of disk and Ubuntu 24.04. |
| Relation to `RoboDojo` and `RoboLab` | All three are manipulation benchmarks. VABAR scores programs (graphs). The other two score learned policies. |
| Relation to `mujoco_menagerie` | VABAR takes the Robotiq 2F-85 model from it. |
| Next step | Run one scripted routine with `--record` on the `tiled` renderer. |

## Verified in This Project (2026-11-13)

All checks ran on `max-wng067` (NVIDIA A100 80 GB, glibc 2.34).

| Item | Result |
|---|---|
| Install | `UV_NO_GROUP=rtx pixi exec uv sync --managed-python --python 3.12` passed. `.venv` is 11 GB. |
| Versions | torch 2.10.0+cu128, warp 1.18.0, newton 1.7.0, mujoco 3.15.0. CUDA is available. |
| `vabar probe` | Exit status 1. 5 of 6 suites passed. All 6 suites loaded: 374 variants. |
| `cable_route/weave3` | ok, 195.2 s |
| `gear_mesh/pair` | ok, 84.3 s |
| `tool_hanging/wrenches` | ok, 30.0 s |
| `tool_sort/sort_all` | ok, 61.2 s |
| `usbc_insert/bulkhead` | ok, 86.5 s |
| `syringe_packing/tray_clutter_base` | Failed: `KeyError: "unknown cell 'robosuite_bench'; ..."` |
| Cause of the failure | The probe loads one suite for each process. `tasks/tool_sort/scenes.py` registers the cell `robosuite_bench`. |
| Second cause | `tray_clutter_base` has a binding for `panda` only. The config asks for `panda_robotiq`. The probe takes the first variant. |
| Benchmark variant of that suite | `vabar run --task syringe_packing/tray_pair_both_t00 --solve idle --episodes 0 --max-steps 20` built the scene and ran 20 steps. |
| Step rate of that run | 31 control steps per second, CUDA graph captured. |
| Not tested | A scripted routine, a graph, video recording, the Studio, `vabar bench`, MPS. |

The probe failure is thus a property of the probe and of one base document. It is not a cluster limit.
The idle policy scores 0 of 1. Thus that `vabar run` command has exit status 1.

## Practitioner Notes

| Risk or edge case | What to do |
|---|---|
| A cold install makes the first perception node time out. The episodes then abort. | Run `vabar warmup` first. Do not use `--no-warmup` on a new install. |
| The shader cache takes 2 GB on one GPU, at most 9.6 GB, in `.venv`. | Delete `ovrtx/bin/cache/nv_shadercache` to get the space back. |
| `fast` runs only the first 15 instances. | Add `--limit 30` for a comparison with the paper. |
| Scores change from run to run. | Report a range over repeated runs. |
| The default `--bus-timeout` of 30 s stops a cuRobo plan. The trace shows a failed plan. | Set `--bus-timeout 180`, or 600 for the cable cells. |
| The cable cells need `ROBOSIMSTUDIO_SEGMENTATION_BACKEND=palette`. | Use `vabar bench`. It sets the variable. |
| Three skill names exist in both registries. | The copy in `robot_skills/` wins. GaP prints a warning. |
| The runner stops a worker that makes no progress. It then starts the episode again. | Expect up to 15 min more wall time for a cell. |
| Most failed tool-sorting episodes loop until the step budget ends. | Read the trace in `--trace-dir`. |
| The paper numbers for the cable cells are lower than this release. | The release fixed the graph perception for the benchmark camera rig. See `docs/validation/cable.md`. |
| The README clones `KeplerC` forks, not the `graph-robots` upstream repos. | Use the commits that the README names. |
| Each run directory gets `vabar_config.json`. | Keep it. It holds the resolved config, its sha256 and the VABAR commit. |
