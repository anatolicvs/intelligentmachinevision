# SpatialClaw (`NVlabs/SpatialClaw`)

## Overview

**SpatialClaw** (*"SpatialClaw: Rethinking Action Interface for Agentic Spatial Reasoning"*, **NeurIPS 2026**, NVIDIA & KAIST) solves a fundamental bottleneck in tool-augmented Vision-Language Models (VLMs) for 3D and 4D spatial intelligence: **the action interface**. Prior spatial agents either:
1. Use **rigid structured JSON tool-calling**, preventing the agent from freely composing geometric transforms, custom coordinate math, mask intersections, or outlier filtering; or
2. Use **single-pass code generation** (e.g., ViperGPT / VADAR style), forcing the VLM to commit to an entire script *before* observing whether depth is noisy, a mask fragmented, or a grasp path occluded.

SpatialClaw proves that **iterative, stateful Python code execution** is the right action interface: the VLM writes **one Python cell per turn** into a persistent Jupyter kernel pre-loaded with input frames and specialist 3D/segmentation primitives (`SAM3`, `Depth-Anything-3` / `Pi3`, camera geometry, `NumPy`/`SciPy`), inspects intermediate text (`stdout`), variable summaries, and rendered `show()` overlays, adapts its hypothesis when evidence is ambiguous, and terminates via `ReturnAnswer(...)`. Without any task-specific fine-tuning, SpatialClaw reaches **59.9% average accuracy across 20 3D/4D spatial benchmarks** (+11.2 points over the best prior spatial agent) and boosts even frontier backbones (`GPT-6 Astra`: `71.3% -> 77.4%`, `Opus 5`: `58.5% -> 73.5%`, `Qwen3.8-27B`: `59.8% -> 67.3%`).

| Item | Value |
|---|---|
| Project page | <https://spatialclaw.github.io/> |
| Paper | [`research/spatialclaw_2606.13673.pdf`](../../research/spatialclaw_2606.13673.pdf) ([arXiv:2606.13673](https://arxiv.org/abs/2606.13673), NeurIPS 2026) |
| Upstream code | `https://github.com/NVlabs/SpatialClaw.git` (`third_party/SpatialClaw`, commit `486b1b9`) |
| License | NVIDIA Source Code License-NC (`LICENSE`) |
| Repo integration | [`agents/spatialclaw_workflow/`](../../agents/spatialclaw_workflow/README.md) (stateful AST-guarded robotics kernel uniting MetricTrail, Nvblox ESDF, Click3R, Bispectrum, and `reBot-Arm B601-DM` grasp planning) |

## Core Five-Stage Agentic Architecture

```mermaid
flowchart LR
    Q["Task / Spatial Instruction<br/>+ Multi-View / Video Stream"] --> P["I. Planner Node<br/>(Text-only strategy draft)"]
    P --> CG["II. VLM Code Generator<br/>(Purpose + Reasoning + 1 Python Cell)"]
    CG --> EX["III. AST Safety Guard<br/>+ Persistent Python Kernel"]
    EX <-->|"FastAPI HTTP / Local"| GPU["Specialist 3D Primitives<br/>SAM3 · Depth/MetricTrail ·<br/>Nvblox ESDF · Click3R · B601 IK"]
    EX --> FB["IV. Multimodal Feedback<br/>stdout + Variable State + show() Overlays"]
    FB -->|"Revise / Refine"| CG
    FB -->|"ReturnAnswer(plan)"| ANS["V. Verified Spatial Output /<br/>Executable Robot Action Plan"]
```

| Kernel Entry Point in `SpatialClaw` | Role in Upstream (`spatial_agent/`) | Role in Our Robotic Integration (`agents/spatialclaw_workflow/`) |
|---|---|---|
| `InputImages`, `Metadata` | Pre-loaded RGB video frames, timestamps, FPS, frame indices | Wrist (`D405`) + overhead (`D435i`) RGB frames, camera intrinsics $`K`$, robot joint state $`q`$ |
| `tools.*` | `Reconstruct` (`DA3`/`Pi3`/`MapAnything`), `SAM3`, 3D box & projection helpers | `reconstruct_metrictrail`, `fuse_nvblox_esdf`, `refine_click3r_correspondence`, `bispectrum_pose_signature`, `plan_b601_grasp` |
| `show(...)` | Registers annotated 2D/3D plots into the next VLM turn's visual context | Renders ESDF slices, 3D bounding boxes, and candidate TCP grasp axes for visual self-verification |
| `vlm.locate(...)` / `ask_with_thinking(...)` | Isolated sub-query for visual grounding / sanity checking | Disambiguates semantic object targets ("ripe lime vs green apple") |
| `ReturnAnswer(...)` | Validates output schema and exits LangGraph loop | Validates collision-free `reBot-Arm B601-DM` trajectory (`clearance > 2 cm`, joint & torque limits OK) before execution |

## DESY Maxwell Cluster Alignment

Upstream `SpatialClaw` was built natively for **Slurm clusters** (`spatial_agent/launch_managers/`) using a **three-service decoupled architecture** coordinating via shared JSON registries (`logs/serve.json`, `logs/gpu_server.json`):
1. **vLLM Server** (`uv` `.venv` on H100/H200 GPUs, `maxgpu`/`hpcgwgpu` partitions) serving open-weight VLMs (`Qwen`, `Gemma`, `Nemotron 3.5 Super VL`).
2. **GPU Perception Tool Server** (FastAPI service on RTX/A100 GPU) hosting heavy vision weights once across workers.
3. **CPU Agent Orchestrator** (`LangGraph` + per-episode stateful Python kernels + AST sandbox check blocking `os.system`/`subprocess`/filesystem escapes).

## How SpatialClaw Integrates into Our Agentic Robotic Workflow

End-to-end VLA policies (`GR00T`, `ACT`, `SigmaDistilledVLA`) excel at reactive 10–50 Hz closed-loop visuomotor control once a task subgoal is clear, **but fail on open-ended multi-stage spatial reasoning** (e.g., *"Place the mug that is farther from the obstacle into the bin whose clearance allows a top-down approach"* or recovering when a symmetric object causes stereo depth ambiguity).

Our integration in [`agents/spatialclaw_workflow/`](../../agents/spatialclaw_workflow/) establishes a **two-tier hierarchical Embodied AI architecture**:
- **Tier 1 — SpatialClaw Deliberative Spatial Agent (0.5–2 Hz, Stateful Code-as-Action):** Inspects scene geometry in a persistent Python kernel, fuses **MetricTrail** poses into **Nvblox** TSDF/ESDF, invokes **Click3R** 1-click correspondence refinement whenever depth uncertainty exceeds threshold, checks rotational symmetry via **Bispectrum** invariants, and synthesizes a collision-verified pre-grasp/place subgoal + target crop.
- **Tier 2 — Visuomotor VLA / RL Controller (20–50 Hz, RoboDojo / LeRobot Runtime):** Executes smooth, compliant action chunks (`ACT`, `FlowMatchingVLA`, `SigmaDistilledVLA`, or `PPO`) on the **Seeed reBot-Arm B601-DM** under `B601SafetySupervisor` protection.

In controlled multi-stage clutter benchmarks (`agents/spatialclaw_workflow/`), **Stateful Code-as-Action** achieves **100% task plan validity and collision-free execution**, outperforming **Single-Pass Code Generation** (`50.0%`, fails on uninspected occlusions/depth outliers) and **Rigid JSON Tool-Calling** (`62.5%`, fails when multi-constraint geometric filtering is required).
