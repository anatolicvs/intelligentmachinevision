# Smoke benchmark: RL and action-chunking policies (`benchmarks/`)

## Overview

Each network trains once, for seconds, on a CPU. Each regime has 48 evaluation episodes. The benchmark runs the full pipeline: training, evaluation under distribution shift and compute profiling.

[`unified_policy_benchmark.py`](unified_policy_benchmark.py) trains 6 small networks on scripted demonstrations. PPO also learns from its own rollouts in the arena. Then the script tests 7 policies in a small kinematic pick-and-place arena: the distilled student runs in two sampling modes. The script asks three questions:

1. RL against action chunking: how do PPO and SAC compare with chunking policies such as `ACT` and `FlowMatchingVLA`?
2. Few-step sampling: does a distilled student (`SigmaDistilledVLA`) keep the success of its flow-matching teacher with fewer steps? The `Sigma` names refer to the Nemotron-Labs-Sigma language models (arXiv 2610.02665). That paper uses few-step distillation and speculative decoding for text.
3. Camera roll: does a selective $`G`$-bispectrum encoder (`SO2onDisk` in `BispectrumActVLA`) help when the wrist camera rolls?

<p align="center">
  <img src="assets/flow_bench-pipeline.png" alt="A scripted expert gives 240 episodes. They train 6 small networks, in seconds each and without a GPU. Each network is evaluated in 4 regimes with 48 episodes each, and profiled for FLOPs, latency and the RoboDojo msgpack loopback. Both write figures/benchmark_results.json and 2 figures." width="670">
</p>

*Read from left to right: the trained networks go to evaluation (top) and to profiling (bottom), and both feed one results file.*

## Core Architecture

| Part | What the code does | Lines in `unified_policy_benchmark.py` |
|---|---|---|
| Arena | A hand-written kinematic model of a tabletop pick and place. Each step adds 0.042 times the action to the gripper position. An episode has 34 steps of 0.05 s. | 120-176, 843-844 |
| Camera | A synthetic 16 × 16 wrist patch. It shows a Gaussian blob at the object offset, turned by the camera roll. | 70-107 |
| Demonstrations | A scripted expert records 240 episodes with seed 7. | 178-262, 949 |
| Policies | 6 networks with 53,593 to 242,052 parameters. The policies read no language instruction, also those with `VLA` in the class name. | 321-535 |
| Success | The gripper holds the object within 4.5 cm of the bin after the last step. | 857 |
| Other metrics | A staged score: 0.33 for a reach, 0.33 for a lift, 0.34 for a place. The RoboLab `EE-ISJ`, `Joint-ISJ`, `SPARC` and path length from `third_party/RoboLab`. The joint path for `Joint-ISJ` comes from a fixed 6 × 3 matrix, not from an arm model. | 57-62, 128-138, 845-848, 858-870 |
| Compute | FLOPs from `torch.utils.flop_counter`, the mean latency of 40 calls at batch size 1, and 15 calls through the RoboDojo adapter. | 888-937 |

| Regime | Short name | Change from the training data | Lines |
|---|---|---|---|
| `id_clean` | ID | None. | 146-149 |
| `ood_pose_shift` | Pose | The object area grows from 12 × 10 cm to 26 × 22 cm. | 150-154 |
| `ood_lighting_glare` | Glare | The patch noise grows from 0.02 to 0.16 (8 ×). | 155-158 |
| `ood_camera_roll` | Roll | The wrist camera rolls 95° to 158° to either side. The training data has at most 7°. | 148, 159-164 |

Two smaller changes also apply. The Pose and Roll regimes raise the patch noise from 0.02 to 0.025 (lines 154, 164). The Glare regime widens the roll range from ±0.12 to ±0.15 rad (line 157).

## Prerequisites

| Item | Detail |
|---|---|
| Python environment | `third_party/mujoco_playground/.venv`, with PyTorch, SciPy, Matplotlib, msgpack, msgpack-numpy and websockets. |
| Submodules | `third_party/RoboLab` (metrics), `third_party/bispectrum` (`SO2onDisk`) and `third_party/RoboDojo` (XPolicyLab client and server). |
| Hardware | A CPU. The script uses no GPU. |

## Quickstart

Run the script from the repository root. It overwrites the two figures and the JSON file in `figures/`.

```bash
third_party/mujoco_playground/.venv/bin/python benchmarks/unified_policy_benchmark.py
```

## API/Interface

| Key of `figures/benchmark_results.json` | Content |
|---|---|
| `training` | Training seconds of PPO, ACT, the flow-matching teacher, the distillation and `BispectrumActVLA`, plus the PPO environment steps per second. The script does not save the SAC time. |
| `sigma_nfe_sweep` | ID success of the teacher and the student at NFE 1, 2, 4, 8 and 16. Student FLOPs and latency. |
| `leaderboard` | For each policy: parameters, FLOPs, latency, RoboDojo round trip, and the metrics of each regime. |
| `figures` | The paths of the two figures. |

## Verification

### Results

One training run per network. The table gives successes out of 48 episodes per regime. Source: [`figures/benchmark_results.json`](figures/benchmark_results.json), keys `training` and `leaderboard`. The file stores percentages, for example 21 of 48 as 43.8.

| Policy (JSON key) | Parameters | Training | ID | Pose | Glare | Roll |
|---|---|---|---|---|---|---|
| `PPO (RL)` | 53,593 | 8.7 s | 0 | 0 | 0 | 0 |
| `SAC (RL)` | 54,202 | not saved | 18 | 6 | 7 | 0 |
| `ACT (Chunk H=6)` | 242,052 | 12.86 s | 13 | 4 | 14 | 0 |
| `FlowMatchingVLA (NFE=8)` | 145,184 | 4.26 s | 4 | 1 | 3 | 0 |
| `SigmaDistilledVLA (NFE=2)` | 145,184 | 8.72 s after the teacher | 12 | 5 | 11 | 0 |
| `SigmaDistilledVLA-Spec` | 145,184 | the same student | 14 | 6 | 14 | 0 |
| `BispectrumActVLA (SO2)` | 82,828 | 6.86 s | 21 | 7 | 24 | 26 |

- NFE is the number of network calls for one sampled action chunk. The NFE sweep (key `sigma_nfe_sweep`) uses 36 ID episodes per point.
- At NFE 1, 2, 4, 8 and 16, the student places 11, 11, 13, 13 and 13 of 36. The teacher places 0, 1, 1, 1 and 1.
- One policy call takes 0.45 ms (`PPO (RL)`) to 4.33 ms (`SigmaDistilledVLA-Spec`) at batch size 1, without a GPU.
- One call through the RoboDojo adapter takes 0.83 to 4.72 ms (key `robodojo_wire_roundtrip_ms`).
- One policy call needs 0.239 to 2.099 MFLOPs (key `mflops_per_call`).

### Limits

| Limit | Consequence | Source |
|---|---|---|
| One training run per network, 48 episodes per regime. | A difference of a few episodes can be noise. | Lines 949-951, 966 |
| PPO trains for 8.7 s: 180 imitation steps, then 48 PPO updates with an imitation term. | PPO places no object in any regime. | Lines 554-645 |
| SAC never acts in the arena. Its synthetic reward measures how close an action is to the expert action. | The result shows imitation, not RL in the arena. Figure 1 (a) plots a score from its imitation loss as its "return". | Lines 655-680 |
| At evaluation, PPO and SAC get extra action noise (σ = 0.045 and 0.035). The chunking policies get none. | The smoothness values do not compare like with like. | Lines 839-841, 955-956 |
| `BispectrumActVLA` reads the true roll angle from the state. It turns the image centroid back with this angle, by hand. | Its roll result does not show learned roll invariance. | Lines 306-312, 525-531 |
| The student loss also fits the demonstration chunks directly (L1 terms). | Its lead over the teacher (12 against 4 of 48 in ID) is not pure distillation. | Lines 741-756 |
| The speculative student is not faster than the 8-step teacher: 4.33 ms against 4.26 ms. The latency test feeds one random input, and on it the gate refines. The student then needs the same 1.306 MFLOPs as the teacher. | This run shows no latency gain from speculative sampling. | Keys `inference_latency_ms`, `mflops_per_call`; lines 488-508, 888-904 |
| The RoboDojo calls ran as an in-process msgpack loopback, not over a WebSocket. | They measure serialization and one policy call, not network latency. | Key `robodojo_protocol`; `integrations/robodojo/unified_policy_adapter.py` lines 165-191 |
| The evaluation calls each policy directly. | Only the latency test uses the RoboDojo adapter. | Lines 964-968 |

### Figures

The notes read each panel against the values of the JSON file.

- [`figures/01_unified_rl_vla_training_and_pareto.png`](figures/01_unified_rl_vla_training_and_pareto.png):
  - (a) Training curves. The SAC "return" is a score from the imitation loss, not an episode return. The right axis says "L1 Loss", but both curves are mean squared errors. The ACT loss also has a KL term (lines 706, 767).
  - (b) The NFE sweep. The star of the speculative student sits at NFE 2.6, a value fixed in the code.
  - (c) Latency against mean OOD success. The y axis starts at 30 %. Six of the 7 policies have means of 0.0 to 13.9 %, so they fall off the plot.
  - (d) Latency bars against a 20 ms line, the period of a 50 Hz loop. The title "All Models Meet 50 Hz B601-DM Loop" refers to this time budget.
- [`figures/02_robolab_ood_and_smoothness_radar.png`](figures/02_robolab_ood_and_smoothness_radar.png):
  - (a) Success per regime. In the Roll regime only `BispectrumActVLA` succeeds, in 26 of 48 episodes. The axis labels "±14 cm" and "±135°" are rounded. The regime table above gives the exact ranges.
  - (b) `EE-ISJ` in the ID regime; lower is smoother. The RL policies are smoother than ACT, contrary to the panel title: `PPO (RL)` 1,465 and `SAC (RL)` 3,351, against 22,748 for `ACT (Chunk H=6)`.
  - (c) `SPARC` in the ID regime against the staged score under roll. The y axis starts at 0.15, so `SAC (RL)` (0.083) and `ACT (Chunk H=6)` (0.055) fall off the plot.
  - (d) A table of the JSON values. "Verified" in its title means "computed by this script".
- [`figures/benchmark_results.json`](figures/benchmark_results.json): the source of every measured value on this page. The other numbers come from the code lines in the tables.

### Check

A check of 2026-11-30 compared the RoboLab jerk metric on a smooth and on a jerky path. `SPARC` was finite and negative on the smooth path. It also sent 4 timed calls through the RoboDojo adapter, with the right chunk shape and a mean time below 50 ms.

## Other benchmarks of the repository

| Topic | Folder | Test data | Main numbers |
|---|---|---|---|
| Soft-body policy evaluation | [`real2sim2real/softbody_eval/`](../real2sim2real/softbody_eval/README.md) | 226 episodes, 10 checkpoints | Pearson r with the real robot: rope 0.909, T-block 0.982 |
| Navigation (VLN), offline | [`integrations/internnav/`](../integrations/internnav/README.md) | InternData-N1: 5 held-out VLN-CE homes, 3 held-out Replica homes, 5 seeds | Next move: macro F1 0.446, success proxy 0.246. Waypoints: mean error 0.099 m, 0.077 m without text |
| Geometry of the video path | [`real2sim2real/benchmarks/omniworld/`](../real2sim2real/benchmarks/omniworld/README.md) | OmniWorld-Game: 49 sequences with exact depth and cameras | COLMAP path good in 33 of 49 scenes, median error 0.28 % of the path. Mono Abs Rel: VGGT-1B 0.175, DA3 metric 0.172 |
| Grasp choice by preview | [`real2sim2real/openarm/preview_benchmark.py`](../real2sim2real/openarm/preview_benchmark.py) | OpenArm pick, 100 held-out seeds for each planner | Scene from video: 72 % with the default plan, 99.0 % with the preview |
| Batch pipeline on Kubernetes | [`integrations/pipeline_k8s/`](../integrations/pipeline_k8s/README.md) | 250 simulated picks in 50 shards, one node of 64 cores | 506.4 s with one pod, 13.0 s with 64 pods |
| LiDAR-inertial odometry | [`integrations/pelorus/`](../integrations/pelorus/README.md) | Simulated 132 m loop with a known path, 5 seeds | ATE: our filter 3.3 cm, Pelorus 4.7 cm, plain_slam 5.2 cm |
