# RoboLab: Scientific VLA Testbed & Motion-Quality Benchmark (`NVlabs/RoboLab`)

## Overview

**RoboLab** (*"RoboLab: A High-Fidelity Simulation Benchmark for Analysis of Task Generalist Policies"*, **RSS 2026**, NVIDIA Research / NVlabs, [`research/robolab_2604.09860.pdf`](../../research/robolab_2604.09860.pdf), [arXiv:2604.09860](https://arxiv.org/abs/2604.09860)) is a rigorous evaluation benchmark built on **NVIDIA Isaac Lab + RTX rendering** to diagnose *why* and *where* generalist Vision-Language-Action (VLA) policies succeed or break. Rather than reporting a single saturated success rate on narrow tabletop tasks, **RoboLab-120** evaluates policies across **120 manipulation tasks**, **~300 physically calibrated objects** (YCB, HOT3D, HOPE, HANDAL, VoMP), **controlled Out-of-Distribution (OOD) perturbation axes**, **composable predicate state machines**, and **biomechanical trajectory-smoothness metrics (`ISJ`, `SPARC`, path length)**.

| Item | Value |
|---|---|
| Upstream repository | `https://github.com/NVlabs/RoboLab.git` (`third_party/RoboLab`, commit `9cce00c`) |
| Paper | [`research/robolab_2604.09860.pdf`](../../research/robolab_2604.09860.pdf) (RSS 2026, arXiv:2604.09860) |
| License | Apache-2.0 (`LICENSE`) |
| Evaluated VLA Families Upstream | $`\pi_0`$, $`\pi_0`$-FAST, $`\pi_{0.5}`$, GR00T N1.7, Cosmos3, DreamZero, VoLo, PaliGemma |
| Default Robot Embodiment | **DROID** (Franka Panda + Robotiq 2F-85 + 720p stereo/wrist intrinsics), plus `franka`, `kinova_gen3`, and BYO-URDF |
| Repo Testbed Integration | [`benchmarks/unified_policy_benchmark.py`](../../benchmarks/unified_policy_benchmark.py) (imports `robolab/core/metrics/trajectory_metrics.py` directly + runs RoboLab's 4-axis OOD perturbation protocol across our RL & VLA models!) |

## Core Architecture & Scientific Evaluation Methodology

```mermaid
flowchart LR
    subgraph SUITE["RoboLab-120 Task & Perturbation Matrix"]
        T120["120 Tasks: Pick/Place, Stack,<br/>Sort, Reorient, Tool Use"]
        VAR["4 Variation Axes:<br/>1. Pose (+/-10, 20, 30 cm)<br/>2. Lighting & Shadows<br/>3. Background / Table Texture<br/>4. Camera Extrinsics / Roll"]
        PRED["Composable Predicate FSM<br/>(hull_check, contact, subtask progress)"]
        T120 --> PRED
        VAR --> PRED
    end
    subgraph POL["Decoupled WebSocket Policy Server"]
        VLA["RL / VLA Policy Under Test:<br/>PPO · SAC · ACT · GR00T Flow ·<br/>SigmaDistilledVLA · BispectrumVLA"]
    end
    subgraph DIAG["Multi-Metric Scientific Diagnostics"]
        SR["Task Success & Subtask Progress"]
        KIN["Biomechanical Smoothness:<br/>Joint ISJ (rad^2/s^5), EE ISJ (m^2/s^5),<br/>SPARC Spectral Arc Length, Path Efficiency"]
        EXP["LeRobot v3 Exporter +<br/>robolab-dashboard (:8080)"]
    end
    PRED <-->|"Images + State + Lang -> Action Chunk"| VLA
    PRED --> SR
    PRED --> KIN --> EXP
```

### 1. Three Language & Behavioral Competency Axes in `RoboLab-120`
1. **Visual Grounding Axis:** Disambiguating target instances among ~300 household/industrial meshes under distractor clutter, color/category prompts, and texture shifts (`robolab/variations/`).
2. **Spatial & Relational Axis:** Executing directional/relational instructions (*"put the banana in the left bowl"*, *"stack blocks order-agnostic"*) verified via 3D convex-hull containment (`robolab/core/task/hull_check.py`) and predicate logic (`predicate_logic.py`).
3. **Procedural & Multi-Stage Axis:** Sequential subtasks tracked by `SubtaskStateMachine` (`subtask_state_machine.py`) and `EventTracker`, separating **reach/grasp failures** from **transport/release failures** rather than collapsing episodes to a binary `0/1`.

### 2. Biomechanical Motion-Quality Metrics (`robolab/core/metrics/trajectory_metrics.py`)
A policy that achieves 80% success in simulation by chattering joints at 20 Hz **destroys real Damiao QDD gearboxes and drops objects on physical hardware (`reBot-Arm B601-DM`)**. RoboLab's `trajectory_metrics.py` (which works in pure NumPy/SciPy without Isaac Sim and is imported directly by our benchmark!) quantifies hardware deployability via three exact metrics:

1. **Integrated Squared Jerk (`ISJ`, Joint & Cartesian):**
   ```math
   \operatorname{ISJ}_{\text{EE}} = \int_0^T \left\|\frac{d^3 \mathbf{p}_{\text{EE}}(t)}{dt^3}\right\|_2^2 dt \quad [\text{m}^2/\text{s}^5], \qquad \operatorname{ISJ}_q = \int_0^T \left\|\dddot{\mathbf{q}}(t)\right\|_2^2 dt \quad [\text{rad}^2/\text{s}^5]
   ```
   Lower ISJ indicates minimum-jerk trajectories (matching quintic splines from PoRA Ch. 2 / `robot_control_mdps/`).
2. **Spectral Arc Length (`SPARC`, Balasubramanian et al., IEEE TBME 2012):**
   Measures the negative arc length of the normalized Fourier magnitude spectrum $`\hat{V}(\omega)`$ of speed $`\|\mathbf{v}(t)\|`$ up to adaptive cutoff $`\omega_c \le 2\pi f_c`$:
   ```math
   \operatorname{SPARC} = -\int_0^{\omega_c} \sqrt{\left(\frac{1}{\omega_c}\right)^2 + \left(\frac{d\hat{V}(\omega)}{d\omega}\right)^2}\, d\omega
   ```
   **Less negative (closer to $`-1.5`$, vs $`-6.0`$ for jerky chattering) = smoother single-peaked bell-shaped velocity profile.**
   *Subtle Upstream Bug Guard (`trajectory_metrics.py:250-256`):* A completely stuck/frozen policy ($`\max_t \|\mathbf{v}(t)\| \lt10^{-6}`$) produces a fake constant arc length $`\approx -0.75`$ that would look "artificially smoother" than a moving arm! RoboLab explicitly gates stationary trajectories to `NaN` so failed episodes never corrupt smoothness averages.
3. **Cartesian Path Length & Geodesic Ratio:** $`L = \sum_{k=0}^{T-2} \|\mathbf{p}_{k+1} - \mathbf{p}_k\|_2`$ compared against straight-line displacement $`\|\mathbf{p}_{T-1} - \mathbf{p}_0\|_2`$.

### 3. Running RoboLab on DESY Maxwell Cluster (Dual-Mode Strategy)

| Execution Mode | Requirements | How It Runs in `intelligentmachinevision` |
|---|---|---|
| **Mode A — Fast Scientific Metrics & Perturbation Harness (Runs Today on CPU/GPU)** | `mujoco_playground/.venv` or `pixi` (`numpy`, `scipy`, `torch`, `mujoco`) | [`benchmarks/unified_policy_benchmark.py`](../../benchmarks/unified_policy_benchmark.py) imports `third_party/RoboLab/robolab/core/metrics/trajectory_metrics.py` directly and evaluates PPO, SAC, ACT, FlowMatchingVLA, `SigmaDistilledVLA`, and `BispectrumActVLA` across Clean + Pose (`±10/20 cm`) + Lighting/Noise + Camera-Roll (`±90°`) perturbations! |
| **Mode B — Full `RoboLab-120` Isaac Lab RTX Evaluation (`L40S` 48 GB)** | Singularity (`isaac60` extra matching Isaac Sim 6.x on EL9) + `--partition=allgpu --constraint="L40S"` | Run inside Singularity (`OMNI_KIT_ACCEPT_EULA=Y`) with `--headless` (`GUI` mode leaks VRAM across env reloads per `docs/known_issues.md`) and forward `robolab-dashboard` `:8080` to macOS over SSH. |
