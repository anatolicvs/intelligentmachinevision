# Smoke benchmark: RL and action-chunking policies (`benchmarks/`)

## Overview

Each network trains once, for seconds, on a CPU. Each regime has 48 evaluation episodes. The benchmark runs the full pipeline: training, evaluation under distribution shift and compute profiling.

[`unified_policy_benchmark.py`](unified_policy_benchmark.py) trains 6 small networks on scripted demonstrations. PPO also learns from its own rollouts in the arena. Then the script tests 7 policies in a small kinematic pick-and-place arena: the distilled student runs in two sampling modes. The script asks three questions:

1. RL against action chunking: how do PPO and SAC compare with chunking policies such as `ACT` and `FlowMatchingVLA`?
2. Few-step sampling: does a distilled student (`SigmaDistilledVLA`) keep the success of its flow-matching teacher with fewer steps? The `Sigma` names refer to the Nemotron-Labs-Sigma language models (arXiv 2610.02665). That paper uses few-step distillation and speculative decoding for text.
3. Camera roll: does a selective $`G`$-bispectrum encoder (`SO2onDisk` in `BispectrumActVLA`) help when the wrist camera rolls?

<p align="center">
  <img src="assets/flow_bench-pipeline.png" alt="A scripted expert gives 240 episodes. They train 6 small networks, in seconds each and without a GPU. Each network is evaluated in 4 regimes with 48 episodes each, and profiled for FLOPs, latency and the round trip through the RoboDojo policy server. Both write figures/benchmark_results.json and 2 figures." width="670">
</p>

*Read from left to right. The trained networks go to evaluation (top) and to profiling (bottom). Both feed one results file.*

## Core Architecture

| Part | What the code does | Code in `unified_policy_benchmark.py` |
|---|---|---|
| Arena | A hand-written kinematic model of a tabletop pick and place. Each step adds 0.042 times the action to the gripper position. An episode has 34 steps of 0.05 s. | `TabletopPickPlaceArena`, `evaluate_policy_across_regimes` |
| Camera | A synthetic 16 × 16 wrist patch. It shows a Gaussian blob at the object offset, turned by the camera roll. | `render_ego_wrist_patch_batch` |
| Demonstrations | A scripted expert records 240 episodes with seed 7. | `expert_action`, `generate_expert_dataset` |
| Policies | 6 networks with 53,593 to 242,052 parameters. The policies read no language instruction, also those with `VLA` in the class name. | The classes from `PPOPolicy` to `BispectrumActVLA` |
| Success | The gripper holds the object within 4.5 cm of the bin after the last step. | `evaluate_policy_across_regimes` |
| Other metrics | A staged score: 0.33 for a reach, 0.33 for a lift, 0.34 for a place. The RoboLab `EE-ISJ`, `Joint-ISJ`, `SPARC` and path length from `third_party/RoboLab`. The joint path for `Joint-ISJ` comes from a fixed 6 × 3 matrix, not from an arm model. | `evaluate_policy_across_regimes`, `TCP_STEP_TO_JOINT_STEP` |
| Compute | FLOPs from `torch.utils.flop_counter`. The mean latency of 40 calls at batch size 1. The mean of 15 round trips through the RoboDojo policy server on localhost. | `profile_model_compute_and_robodojo_ws` |

| Regime | Short name | Change from the training data |
|---|---|---|
| `id_clean` | ID | None. |
| `ood_pose_shift` | Pose | The object area grows from 12 × 10 cm to 26 × 22 cm. |
| `ood_lighting_glare` | Glare | The patch noise grows from 0.02 to 0.16 (8 ×). |
| `ood_camera_roll` | Roll | The wrist camera rolls 95° to 158° to either side. The training data has at most 7°. |

Two smaller changes also apply. The Pose and Roll regimes raise the patch noise from 0.02 to 0.025. The Glare regime widens the roll range from ±0.12 to ±0.15 rad. All ranges stand in `TabletopPickPlaceArena.sample_task_batch`.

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
| `training` | Training seconds of each network, plus the PPO environment steps per second. |
| `sigma_nfe_sweep` | ID success of the teacher and the student at NFE 1, 2, 4, 8 and 16. Student FLOPs and latency. The mean NFE of the speculative student in ID. |
| `leaderboard` | For each policy: parameters, FLOPs, latency, RoboDojo round trip, and the metrics of each regime. |
| `figures` | The paths of the two figures. |

## Verification

### Results

One training run per network. The table gives successes out of 48 episodes per regime. Source: [`figures/benchmark_results.json`](figures/benchmark_results.json), keys `training` and `leaderboard`. The file stores percentages, for example 21 of 48 as 43.8. The script fixes the seeds and uses 4 threads. Two runs on the same machine then give the same successes.

| Policy (JSON key) | Parameters | Training | ID | Pose | Glare | Roll |
|---|---|---|---|---|---|---|
| `PPO (RL)` | 53,593 | 7.6 s | 0 | 0 | 0 | 0 |
| `SAC (RL)` | 54,202 | 2.7 s | 21 | 6 | 8 | 0 |
| `ACT (Chunk H=6)` | 242,052 | 17.5 s | 17 | 5 | 16 | 0 |
| `FlowMatchingVLA (NFE=8)` | 145,184 | 4.7 s | 4 | 1 | 3 | 0 |
| `SigmaDistilledVLA (NFE=2)` | 145,184 | 9.3 s after the teacher | 13 | 4 | 13 | 0 |
| `SigmaDistilledVLA-Spec` | 145,184 | the same student | 14 | 5 | 17 | 0 |
| `BispectrumActVLA (SO2)` | 82,828 | 7.8 s | 22 | 11 | 21 | 28 |

- NFE is the number of network calls for one sampled action chunk. The NFE sweep (key `sigma_nfe_sweep`) uses 36 ID episodes per point.
- At NFE 1, 2, 4, 8 and 16, the student places 9, 11, 15, 16 and 15 of 36. The teacher places 0, 1, 1, 1 and 1.
- One policy call takes 0.37 ms (`PPO (RL)`) to 2.99 ms (`SigmaDistilledVLA-Spec`) at batch size 1, without a GPU.
- The round trip through the RoboDojo policy server takes 2.07 to 4.65 ms (key `robodojo_websocket_roundtrip_ms`). Server and client run on the same machine.
- One policy call needs 0.239 to 2.099 MFLOPs (key `mflops_per_call`).

### Limits

| Limit | Consequence | Code or key |
|---|---|---|
| One training run per network, 48 episodes per regime. The training is sensitive to rounding: with another number of threads, the same seeds give other networks. | One run does not rank the policies. With 1, 4, 8 and 16 threads, ACT places 12, 17, 0 and 3 of 48 in ID. SAC places 21, 21, 7 and 20. | `torch.set_num_threads` in `run_unified_policy_benchmark` |
| PPO trains for 7.6 s: 180 imitation steps, then 48 PPO updates with an imitation term. | PPO places no object in any regime. | `_train_rl_policies` |
| SAC never acts in the arena. Its synthetic reward measures how close an action is to the expert action. | The result shows imitation, not RL in the arena. | `_train_rl_policies` |
| At evaluation, PPO and SAC get extra action noise (σ = 0.045 and 0.035). The chunking policies get none. | The smoothness values do not compare like with like. | `model_specs`, `evaluate_policy_across_regimes` |
| `BispectrumActVLA` reads the true roll angle from the state. It turns the image centroid back with this angle, by hand. | Its roll result does not show learned roll invariance. | `BispectrumEquivariantWristEncoder.forward` |
| The student loss also fits the demonstration chunks directly (L1 terms). | Its lead over the teacher (13 against 4 of 48 in ID) is not pure distillation. | `_train_vla_policies` |
| The speculative student refines most samples: 6.8 network calls on average in ID, of at most 8. | It is slower than the 8-step teacher: 2.99 ms against 2.56 ms. | `sample_speculative`, keys `speculative_mean_nfe_id`, `inference_latency_ms` |
| The evaluation calls each policy directly. | Only the latency test uses the RoboDojo policy server. | `profile_model_compute_and_robodojo_ws` |

### Figures

- [`figures/01_unified_rl_vla_training_and_pareto.png`](figures/01_unified_rl_vla_training_and_pareto.png):
  - (a) Training curves. PPO shows the mean return of its rollouts (left axis). The other networks show their training loss (right axis). The ACT loss also has a KL term.
  - (b) The NFE sweep. The lines use 36 episodes per point. The star of the speculative student uses the 48 episodes of the results table.
  - (c) Latency against the mean success of the three shifted regimes.
  - (d) Latency of a direct call and of a round trip through the policy server. The dotted line is 20 ms, the period of a 50 Hz loop.
- [`figures/02_robolab_ood_and_smoothness_radar.png`](figures/02_robolab_ood_and_smoothness_radar.png):
  - (a) Success per regime. In the Roll regime only `BispectrumActVLA` succeeds, in 28 of 48 episodes.
  - (b) `EE-ISJ` in the ID regime; lower is smoother. The one-step policies are smoother than ACT: `PPO (RL)` 1,401 and `SAC (RL)` 3,339, against 20,104 for `ACT (Chunk H=6)`.
  - (c) `SPARC` in the ID regime against the staged score under roll.
  - (d) Values of the JSON file.

## Other benchmarks of the repository

| Topic | Folder | Test data | Main numbers |
|---|---|---|---|
| Soft-body policy evaluation | [`real2sim2real/softbody_eval/`](../real2sim2real/softbody_eval/README.md) | 226 episodes, 10 checkpoints | Pearson r with the real robot: rope 0.909, T-block 0.982 |
| Navigation (VLN), offline | [`integrations/internnav/`](../integrations/internnav/README.md) | InternData-N1: 5 held-out VLN-CE homes, 3 held-out Replica homes, 5 seeds | Next move: macro F1 0.446, success proxy 0.246. Waypoints: mean error 0.099 m, 0.077 m without text |
| Geometry of the video path | [`real2sim2real/benchmarks/omniworld/`](../real2sim2real/benchmarks/omniworld/README.md) | OmniWorld-Game: 49 sequences with exact depth and cameras | COLMAP path good in 33 of 49 scenes, median error 0.28 % of the path. Mono Abs Rel: VGGT-1B 0.175, DA3 metric 0.172 |
| Grasp choice by preview | [`real2sim2real/openarm/preview_benchmark.py`](../real2sim2real/openarm/preview_benchmark.py) | OpenArm pick, 100 held-out seeds for each planner | Scene from video: 72 % with the default plan, 99.0 % with the preview |
| Batch pipeline on Kubernetes | [`integrations/pipeline_k8s/`](../integrations/pipeline_k8s/README.md) | 250 simulated picks in 50 shards, one node of 64 cores | 506.4 s with one pod, 13.0 s with 64 pods |
| Robot policy on Kubernetes | [`integrations/gpu_serving_k8s/`](../integrations/gpu_serving_k8s/README.md) | simulated robots with a limit of 0.8 s for 95 % of the answers, TensorRT, 100 passes, H200 | 384 robots with one GPU, 1,536 with four GPUs, 0 of 512,587 requests failed |
| Training agent | [`agents/training_agent/`](../agents/training_agent/README.md) | searches of 24 trainings each, then 3 new seeds with 500 new games each, 4 H200 | won games: language model 74.3 % (16 searches), Optuna 67.9 % (8), random 44.3 % (8) |
| LiDAR-inertial odometry | [`integrations/pelorus/`](../integrations/pelorus/README.md) | Simulated 132 m loop with a known path, 5 seeds | ATE: our filter 3.3 cm, Pelorus 4.7 cm, plain_slam 5.2 cm |
