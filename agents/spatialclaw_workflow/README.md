# SpatialClaw Agentic Robotics Workflow (`agents/spatialclaw_workflow/`)

This package integrates **SpatialClaw** ([`research/spatialclaw_2606.13673.pdf`](../../research/spatialclaw_2606.13673.pdf), [`third_party/SpatialClaw`](../../third_party/_digests/SpatialClaw.md)) as the **Tier-1 deliberative spatial reasoning executive** above our 50 Hz RL/VLA visuomotor controllers on the **Seeed Studio `reBot-Arm B601-DM`**.

```mermaid
flowchart LR
    OBS["Overhead D435i + Wrist D405<br/>+ Instruction"] --> AST["ASTSafetyGuard<br/>(Blocks OS/IO/Dunder Escapes)"]
    AST --> KRN["StatefulRoboticsKernel<br/>(Persistent Python State Across Turns)"]
    KRN <--> TOOLS["3D Robotics Primitives:<br/>• build_nvblox_esdf()<br/>• refine_click3r_target(K=4)<br/>• bispectrum_classify_part()<br/>• plan_b601_grasp()"]
    KRN -->|"Turn 1 stdout:<br/>depth_unc=68mm!"| ADAPT["Turn 2 Adaptation:<br/>Triggers Click3R + Bispectrum<br/>+ ESDF Clearance Filter"]
    ADAPT -->|"Turn 3 ReturnAnswer(plan)"| EXEC["Verified Collision-Free B601-DM<br/>Trajectory + Safety Supervisor"]
```

## Why Stateful Python Code-as-Action Beats JSON Tools & Single-Pass Scripts

1. **Rigid JSON Tool-Calling** cannot compose ad-hoc geometric predicates (e.g., *"pick the L-bracket whose 3D ESDF obstacle clearance exceeds 3 cm and is closest to the bin"*).
2. **Single-Pass Code Generation** commits to an entire manipulation plan *before* observing that specular metal corrupted stereo depth (`sigma_z = 68 mm`) or that a central divider blocks straight-line joint interpolation.
3. **SpatialClaw Stateful Code-as-Action** probes the scene in Turn 1, inspects intermediate `stdout` and `show()` summaries, triggers **Click3R** ($`K=4`$) and **Selective $`G`$-Bispectrum** (`SO2onDisk`) in Turn 2 when ambiguity is detected, and verifies **Nvblox 3D ESDF** arm clearance before `ReturnAnswer(plan)` in Turn 3.

## Run Benchmark

```bash
third_party/mujoco_playground/.venv/bin/python agents/spatialclaw_workflow/robotics_kernel.py
```

Outputs [`figures/spatialclaw_agentic_robotics_benchmark.png`](figures/spatialclaw_agentic_robotics_benchmark.png) and [`figures/spatialclaw_summary.json`](figures/spatialclaw_summary.json).
