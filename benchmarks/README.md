# Unified RL & VLA Scientific Benchmark Suite (`benchmarks/`)

This suite answers three central engineering questions in modern robot learning with **live training, exact FLOP counting, WebSocket wire latency, OOD perturbations, and biomechanical trajectory metrics**:

1. **RL vs. VLA (`RoboDojo` Protocol):** How do on-policy/off-policy RL (`PPO`, `SAC`) compare against action-chunking VLAs (`ACT`, `FlowMatchingVLA` / `GR00T`) when evaluated behind the **exact same `XPolicyLab` wire contract** (`integrations/robodojo/unified_policy_adapter.py`)?
2. **Nemotron-Labs-Sigma Continuous Block Distillation (`SigmaDistilledVLA`):** Can continuous block diffusion trajectory distillation (`NFE = 1, 2, 4, 8, 16`) + **self-speculative consistency gating (`-spec`)** eliminate multi-step VLA denoising latency while preserving grasp accuracy?
3. **RoboLab Competency & Equivariance (`BispectrumActVLA`):** Beyond binary task success, how smooth are policy trajectories (`EE-ISJ`, `Joint-ISJ`, `SPARC` imported directly from `third_party/RoboLab/robolab/core/metrics/trajectory_metrics.py`), and how does **Selective $`G`$-Bispectrum (`SO2onDisk`)** handle unseen `±135°` wrist-camera roll OOD shifts?

## Run Full Training & Evaluation Suite

```bash
third_party/mujoco_playground/.venv/bin/python benchmarks/unified_policy_benchmark.py
```

## Generated Figures & Machine-Readable Results

- [`figures/01_unified_rl_vla_training_and_pareto.png`](figures/01_unified_rl_vla_training_and_pareto.png): RL/VLA training convergence, Nemotron-Sigma `NFE` distillation curve, Latency-vs-OOD-vs-MFLOPs Pareto frontier, and RoboDojo 50 Hz real-time budget verification.
- [`figures/02_robolab_ood_and_smoothness_radar.png`](figures/02_robolab_ood_and_smoothness_radar.png): RoboLab 4-axis OOD perturbation bars (`ID`, `±14 cm Pose`, `8× Glare`, `±135° Camera Roll`), Cartesian `EE-ISJ` jerk reduction from action chunking, `SPARC` spectral smoothness vs. RoboDojo staged score, and full engineering scorecard.
- [`figures/benchmark_results.json`](figures/benchmark_results.json): Complete numerical metrics for every model and OOD split.
