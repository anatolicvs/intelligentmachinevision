# Scripted SpatialClaw-style workflow (`agents/spatialclaw_workflow/`)

## Overview

This folder is a scripted walk through the SpatialClaw workflow. Fixed Python cells stand in for the cells that a language model would write. The scenes, the sensor errors and the baselines are hand-made, so the 8 of 8 result follows from the design.

SpatialClaw (paper) keeps a stateful Python kernel with perception tools. A vision-language model writes one cell per step and sees all earlier outputs. The paper reports 59.9 % average accuracy on 20 spatial reasoning benchmarks, without training (abstract).

[`robotics_kernel.py`](robotics_kernel.py) copies the kernel pattern for 8 pick-and-place scenes. It plans for the MuJoCo model of the reBot-Arm B601-DM in [`hardware/rebot_b601_dm/`](../../hardware/rebot_b601_dm/README.md).

<p align="center">
  <img src="assets/flow_spatialclaw-kernel-turns.png" alt="A hand-made scene (1 of 8) passes the ASTSafetyGuard, whose deny list blocks imports, built-in calls and dunder attributes. The StatefulRoboticsKernel keeps one Python namespace across turns and calls five tools: inspect_candidates() with built-in errors, build_nvblox_esdf() on a NumPy TSDF/ESDF, refine_click3r_target(K=4) as a stub, bispectrum_classify_part() on the upstream SO2onDisk, and plan_b601_grasp() on the MuJoCo model. Turn 1 prints max_depth_unc=0.068m. Turn 2 is a fixed cell: the bispectrum label check, the Click3R stub and the ESDF clearance. Turn 3 returns ReturnAnswer(plan): a plan on the MuJoCo model with IK, the ESDF clearance and one supervisor step." width="920">
</p>

*Read the top row from left to right; the kernel calls the tools below it and reads their output.*

## Core Architecture

The paper (abstract) names two weak points of earlier spatial agents:

1. Single-pass code commits to a full strategy before it sees any intermediate result.
2. Structured tool calls give less freedom to compose operations for each task.

The script compares three interfaces. Each one is a fixed piece of Python code:

| Interface | What the script does | Code in `robotics_kernel.py` |
|---|---|---|
| Rigid JSON tools | One fixed Python function. It takes the first candidate with the target label, at its reported position. It plans with ESDF avoidance. | `_run_rigid_json_tool_baseline` |
| Single-pass code | One fixed cell. It trusts the labels and positions from `inspect_candidates()` and plans without ESDF avoidance. | `_run_single_pass_baseline` |
| SpatialClaw stateful code | Three fixed cells. Cell 2 checks labels with the bispectrum and queries the ESDF. It calls the Click3R step above 20 mm depth uncertainty. | `SpatialClawRoboticsAgent.run_episode` |

The stateful script wins by construction:

| Design choice | Effect | Code |
|---|---|---|
| Cell 2 takes the target label and the selection rule from the scene definition. | No language step can fail. | `SpatialClawRoboticsAgent.run_episode` |
| In the 3 specular scenes, `inspect_candidates()` moves every position by a fixed 77 mm. It also reports a fixed depth uncertainty of 68 mm. | The success test allows 18 mm. Only the Click3R step removes the shift. | `_tool_inspect_candidates`, `run_spatialclaw_robotics_benchmark` |
| In the 3 rotated-part scenes, `inspect_candidates()` swaps the label of each part with a yaw of 45° or more. | An interface that trusts the label can pick the wrong part. | `_tool_inspect_candidates` |
| `refine_click3r_target()` is a stub. It returns the true position plus a fixed offset of about 2 mm. | The $`K=4`$ clicks only scale this offset. | `_tool_refine_click3r_target` |
| `bispectrum_classify_part()` runs the upstream selective $`G`$-bispectrum (`SO2onDisk`) on synthetic 24 × 24 patches. | This step computes real invariants, but on synthetic data. Only the stateful script calls it. | `_tool_bispectrum_classify` |
| `build_nvblox_esdf()` puts 2 synthetic depth images into the NumPy TSDF and ESDF of `fundamentals/tsdf_mapping`. The images show at most one box, the divider wall. | A NumPy map takes the place of nvblox. | `_tool_build_nvblox_esdf` |

## Prerequisites

| Item | Detail |
|---|---|
| Python environment | `third_party/mujoco_playground/.venv`, with MuJoCo, PyTorch and Matplotlib. |
| Repository code | `hardware/rebot_b601_dm` (MuJoCo model, IK, supervisor), `fundamentals/tsdf_mapping` and `perception/`. |
| Submodules | `third_party/reBot-DevArm` (arm model) and `third_party/bispectrum` (`SO2onDisk`). |

## Quickstart

Run the script from the repository root:

```bash
third_party/mujoco_playground/.venv/bin/python agents/spatialclaw_workflow/robotics_kernel.py
```

The script writes [`figures/spatialclaw_agentic_robotics_benchmark.png`](figures/spatialclaw_agentic_robotics_benchmark.png) and [`figures/spatialclaw_summary.json`](figures/spatialclaw_summary.json).

## API/Interface

The kernel gives each cell these tools, plus `np`, `Instruction` and `PlaceBinXYZ` (the dictionary `namespace` in `StatefulRoboticsKernel.__init__`):

| Name | Function |
|---|---|
| `inspect_candidates()` | Returns the candidates with labels, positions and depth uncertainty, including the built-in errors. |
| `build_nvblox_esdf()`, `query_esdf_clearance(point_xyz)` | Build the ESDF of the scene and read the clearance at a point. |
| `refine_click3r_target(obj_id, num_clicks)` | The Click3R stub. |
| `bispectrum_classify_part(wrist_crop)` | Returns the nearest of 4 part prototypes. |
| `plan_b601_grasp(pick_xyz, place_xyz, use_esdf_avoidance)` | Solves IK and plans a path. With avoidance on and a wall in the scene, it optimizes the path against the ESDF. It checks one supervisor step. |
| `show(title, summary)`, `ReturnAnswer(plan)` | Log a summary; end the episode with a plan. |

## Verification

### Results

Source: [`figures/spatialclaw_summary.json`](figures/spatialclaw_summary.json), key `paradigm_comparison`. A task succeeds under three conditions. The script picks the right part. The target error is 18 mm or less. The plan is safe. A safe plan has a valid IK solution, a supervisor pass and more than 15 mm ESDF clearance (`_tool_plan_b601_grasp`).

| Interface | Task success (of 8 scenes) | Safe plans, key `safe_plan_pct` (of 8) | Mean target error |
|---|---|---|---|
| Rigid JSON tools | 2 (S1, S2) | 7 | 66.15 mm |
| Single-pass code | 1 (S1) | 4 | 51.15 mm |
| SpatialClaw stateful code | 8 | 8 | 0.73 mm |

`ASTSafetyGuard` blocked all 3 test snippets of the script (key `ast_guard_blocked_snippets`). It is a deny list, not a sandbox: a cell can still call NumPy file functions such as `np.load`.

### Limits

| Limit | Consequence |
|---|---|
| The clearance test covers the arm, not the fingers. The tool point of the arm model lies 105 mm behind the fingertips. | A "safe" plan can put the fingertips into the floor. In S1 the pick height is 0.10 m, so they end 5 mm below the floor. A real robot needs a target at the fingertips. |
| The supervisor checks one step, at zero speed and with fresh data. | It does not check the full path. |
| Each interface runs one time on each scene. The scenes have fixed errors. | The rates show how the scripts work. They do not predict the success of a language model. |

### Figure

[`figures/spatialclaw_agentic_robotics_benchmark.png`](figures/spatialclaw_agentic_robotics_benchmark.png): panels (a) and (c) show the values of the summary file. Panel (b) shows the target error of each scene, and the summary file keeps only the means. Its 18 mm line is the success threshold of the script.

Panel (d) shows results of the SpatialClaw authors, not of this script. They stand in the section "Expanded Backbone Results" of the [upstream README](https://github.com/NVlabs/SpatialClaw#expanded-backbone-results). The paper itself tests six backbones from the Qwen and Gemma families.

