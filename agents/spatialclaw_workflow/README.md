# Scripted SpatialClaw-style workflow (`agents/spatialclaw_workflow/`)

## Overview

**Status:** scripted demo, not an agent result. No language model runs here. Fixed Python cells stand in for the cells that a model would write. The scenes, the sensor errors and the baselines are hand-made. The 8 of 8 result follows from this design.

SpatialClaw ([paper](../../research/spatialclaw_2606.13673.pdf), [digest](../../third_party/_digests/SpatialClaw.md)) keeps a stateful Python kernel with perception tools. A vision-language model writes one cell per step and sees all earlier outputs. The paper reports 59.9 % average accuracy on 20 spatial reasoning benchmarks, without training (abstract).

[`robotics_kernel.py`](robotics_kernel.py) copies the kernel pattern for 8 pick-and-place scenes. It plans for the MuJoCo model of the reBot-Arm B601-DM in [`hardware/rebot_b601_dm/`](../../hardware/rebot_b601_dm/README.md). No real arm, no camera and no RL or VLA controller take part.

```mermaid
flowchart LR
    SCN["Hand-made scene<br/>(1 of 8)"] --> AST["ASTSafetyGuard<br/>(deny list: imports, built-in calls, dunder attributes)"]
    AST --> KRN["StatefulRoboticsKernel<br/>(one Python namespace across turns)"]
    KRN <--> TOOLS["Tools:<br/>• inspect_candidates() with built-in errors<br/>• build_nvblox_esdf() on a NumPy TSDF/ESDF<br/>• refine_click3r_target(K=4), a stub<br/>• bispectrum_classify_part() on upstream SO2onDisk<br/>• plan_b601_grasp() on the MuJoCo model"]
    KRN -->|"Turn 1 stdout:<br/>max_depth_unc=0.068m"| ADAPT["Turn 2, fixed cell:<br/>bispectrum label check<br/>+ Click3R stub + ESDF clearance"]
    ADAPT -->|"Turn 3: ReturnAnswer(plan)"| EXEC["Plan on the MuJoCo model:<br/>IK + ESDF clearance + one supervisor step"]
```

## Core Architecture

The paper (abstract) names two weak points of earlier spatial agents:

1. Single-pass code commits to a full strategy before it sees any intermediate result.
2. Structured tool calls give less freedom to compose operations for each task.

This folder does not test these points. Each of the three interfaces is a fixed piece of Python code:

| Interface | What the script does | Lines in `robotics_kernel.py` |
|---|---|---|
| Rigid JSON tools | One fixed Python function. It takes the first candidate with the target label, at its reported position. It plans with ESDF avoidance. | 386-396 |
| Single-pass code | One fixed cell. It trusts the labels and positions from `inspect_candidates()` and plans without ESDF avoidance. | 366-383 |
| SpatialClaw stateful code | Three fixed cells. Cell 2 checks labels with the bispectrum and queries the ESDF. It calls the Click3R step above 20 mm depth uncertainty. | 307-363 |

The stateful script wins by construction:

| Design choice | Effect | Lines |
|---|---|---|
| Cell 2 takes the target label and the selection rule from the scene definition. | No language step can fail. | 328-344 |
| In the 3 specular scenes, `inspect_candidates()` moves every position by a fixed 77 mm. It also reports a fixed depth uncertainty of 68 mm. | The success test allows 18 mm. Only the Click3R step removes the shift. | 159-163, 568 |
| In the 3 rotated-part scenes, `inspect_candidates()` swaps the label of each part with a yaw of 45° or more. | An interface that trusts the label can pick the wrong part. | 164-168 |
| `refine_click3r_target()` runs no network. It returns the true position plus a fixed offset of about 2 mm. | The $`K=4`$ clicks only scale this offset. | 190-196 |
| `bispectrum_classify_part()` runs the upstream selective $`G`$-bispectrum (`SO2onDisk`) on synthetic 24 × 24 patches. | This step computes real invariants, but on synthetic data. Only the stateful script calls it. | 180-188, 332 |
| `build_nvblox_esdf()` puts 2 synthetic depth images into the NumPy TSDF and ESDF of `fundamentals/tsdf_mapping`. The images show at most one box, the divider wall. | No nvblox code runs. | 198-211 |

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

The script writes [`figures/spatialclaw_agentic_robotics_benchmark.png`](figures/spatialclaw_agentic_robotics_benchmark.png) and [`figures/spatialclaw_summary.json`](figures/spatialclaw_summary.json). It writes an absolute figure path into the JSON file. Make it relative before a commit.

## API/Interface

The kernel gives each cell these tools, plus `np`, `Instruction` and `PlaceBinXYZ` (lines 141-153):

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

Source: [`figures/spatialclaw_summary.json`](figures/spatialclaw_summary.json), key `paradigm_comparison`. A task succeeds under three conditions (lines 564-571). The script picks the right part. The target error is 18 mm or less. The plan is safe. A safe plan has a valid IK solution, a supervisor pass and more than 15 mm ESDF clearance (line 255).

| Interface | Task success (of 8 scenes) | Safe plans, key `collision_free_pct` (of 8) | Mean target error |
|---|---|---|---|
| Rigid JSON tools | 2 (S1, S2) | 7 | 66.15 mm |
| Single-pass code | 1 (S1) | 4 | 51.15 mm |
| SpatialClaw stateful code | 8 | 8 | 0.73 mm |

`ASTSafetyGuard` blocked all 3 test snippets of the script (key `ast_safety_guard_blocked_3_of_3_exploits`). It is a deny list, not a sandbox: a cell can still call NumPy file functions such as `np.load`.

### Figure

[`figures/spatialclaw_agentic_robotics_benchmark.png`](figures/spatialclaw_agentic_robotics_benchmark.png): panels (a) and (c) show the values of the summary file. Panel (b) shows the target error of each scene, and the summary file keeps only the means. Its 18 mm line is the success threshold of the script (line 568). The figure title says "B601-DM Control", but the script only plans on the MuJoCo model.

Panel (d) does not come from the paper. It shows gains for "Qwen3.8-27B", "Claude Opus 5" and "GPT-6 Astra". The paper tests six other backbones, from the Qwen and Gemma families. The code hard-codes the panel (d) values (lines 646-663). Ignore panel (d).

### Unit test

The test checks two things. The guard blocks `import subprocess`. In scene S8, the fixed cells pick `obj_optimal` with a safe plan. The test passed on 2026-11-30. Run it from the repository root:

```bash
third_party/mujoco_playground/.venv/bin/python -m pytest -q tests/test_integrated_portfolio_suite.py::test_spatialclaw_ast_guard_and_stateful_kernel
```
