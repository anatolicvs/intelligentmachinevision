# RoboDojo (`XPolicyLab`) Policy Server & Cross-Paradigm Benchmark Bridge (`integrations/robodojo/`)

This package connects our RL (`PPO`, `SAC`) and VLA (`ACT`, `FlowMatchingVLA` / `GR00T`, `SigmaDistilledVLA`, `BispectrumActVLA`) policies to **`third_party/RoboDojo`** (`research/robodojo_2607.04434.pdf` & `research/xpolicylab_2608.09892.pdf`).

## How RoboDojo Solves the RL-vs-VLA Comparison & Real-World Deployment Problem

In robotics research, RL models (`rsl_rl` / `Stable-Baselines3`), imitation transformers (`LeRobot` `ACT`), and foundation VLAs (`GR00T`, `Nemotron-VLA`) normally live in incompatible Python environments with incompatible observation/action shapes. **RoboDojo's `XPolicyLab`** decouples **Policy Inference** from **Environment / Hardware Execution** over a low-latency **WebSocket + `msgpack_numpy` wire contract**:

<p align="center">
  <img src="assets/flow_int-robodojo-bridge.png" alt="The policy server process runs on a GPU, a cluster or an edge computer. RL checkpoints (PPO, SAC) and VLA checkpoints (ACT, GR00T, SigmaDistilled, Bispectrum) go into UnifiedRoboDojoModel with reset(), update_obs() and get_action(). Three clients talk to it in both directions over WebSocket and msgpack_numpy, about 0.8 to 2.5 ms on localhost, with the same wire contract: 1. the plain CPU MuJoCo client so101_client.py, 2. the Isaac Sim, RoboDojo-18 and RoboLab-120 evaluators, 3. the physical robot bridge for the SO-101 or the reBot-Arm B601-DM (ReBotB601PolicyBridge)." width="620">
</p>

*Read from left to right. Each arrow to a client is the same two-way WebSocket link with msgpack_numpy: observations come in, actions go out.*

## Modules in This Directory

| File | Purpose |
|---|---|
| [`playground_ppo_model.py`](playground_ppo_model.py) | Wraps a `mujoco_playground` `rsl_rl` PPO checkpoint (`SO101PickCube` / `SO101PickCubeVision`) in the `XPolicyLab` `Model` contract. |
| [`serve_policy.py`](serve_policy.py) | CLI entry point launching `XPolicyLab`'s `PolicyServer` on `ws://127.0.0.1:19000`. |
| [`so101_client.py`](so101_client.py) | Runs 20+ episodes in plain CPU MuJoCo via `WsModelClient`, computing **Success Rate**, **RoboDojo Staged Score** (`0.5 * lifted + 0.5 * placed`), and **Inference Latency (ms)** into `_result.json`. |
| [`unified_policy_adapter.py`](unified_policy_adapter.py) | Embodiment-agnostic (`SO-101` 5+1 DoF & `reBot-Arm B601-DM` 6+1 DoF) adapter + live in-process WebSocket round-trip benchmark for both single-step RL and $`H`$-step action-chunking VLA policies. |

## Three Workflows for Practitioners

1. **Compare Existing RL & VLA Models Fairly (`benchmarks/unified_policy_benchmark.py`):**
   Every model (`PPO`, `SAC`, `ACT`, `FlowMatchingVLA`, `SigmaDistilledVLA`, `BispectrumActVLA`) is wrapped in `UnifiedRoboDojoModel`, benchmarked over live `PolicyServer <-> WsModelClient` round-trips, and scored on identical staged rewards, OOD shifts, and RoboLab `ISJ`/`SPARC` trajectory smoothness.
2. **Train New Models & Plug In Without Changing Evaluator Code:**
   Train a new RL policy (`slurms/playground_rl.sh`) or VLA policy (`slurms/vla_train_groot.sh` / `slurms/physicalai_fit.sh`), implement a 10-line `policy_fn(obs) -> chunk` wrapper in `UnifiedRoboDojoModel`, and run `so101_client.py` or `benchmarks/unified_policy_benchmark.py`.
3. **Deploy Identical Server to Real `reBot-Arm B601-DM` Hardware:**
   Keep `PolicyServer` running on your GPU workstation or Jetson AGX Thor/Orin; point `hardware/rebot_b601_dm/deploy_bridge.py` (`ReBotB601PolicyBridge.pack_robodojo_obs`) at `ws://HOST:19000` so the exact benchmarked policy drives the Damiao CAN actuators through `B601SafetySupervisor`.
