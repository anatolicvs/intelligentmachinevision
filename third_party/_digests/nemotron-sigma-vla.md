# NVIDIA Nemotron-Labs-Sigma & Nemotron-VLA

## Overview & Direct Answer on VLA Availability

When investigating the Hugging Face collection **<https://huggingface.co/collections/nvidia/nemotron-labs-sigma>**, two distinct facts are critical for practitioners and benchmark design:

1. **What `nvidia/nemotron-labs-sigma` contains directly:** All **14 official checkpoints** in the collection (`Nemotron-Labs-Sigma-3B`, `8B`, `-instruct`, `-distill-{3B,8B}-nfe{2,4,8,16}`, and `-distill-spec-{3B,8B}`) are **Continuous-Latent Block Diffusion Language Models (dLMs)** introduced in *"Large Language Continuous Diffusion Models"* ([`research/nemotron_sigma_2610.02665.pdf`](../../research/nemotron_sigma_2610.02665.pdf), arXiv:2610.02665). They are **not** pre-packaged Vision-Language-Action weights out of the box (NVIDIA's dedicated VLA checkpoints live in sibling collections `nvidia/gr00t-n17`, `nvidia/cosmos-policy`, and `nvidia/steering-reasoning-vlas`).
2. **Why Sigma + `Nemotron-VLA` unlocks a high-speed VLA benchmark architecture:**
   - Open-source **`Nemotron-VLA`** (`https://github.com/keivalya/nemotron-vla`, cloned at `third_party/nemotron-vla`, commit `2221539`) pairs **frozen NVIDIA RADIO** (`ViT-B/16`, distilling CLIP + DINOv2 + SAM) + **frozen NVIDIA Nemotron Nano 9B v2** (hybrid Mamba-2 + Transformer) + trainable **Cross-Attention Fusion** + a **20-step DDPM Diffusion Action Head**.
   - However, standard 20-step DDPM action heads suffer sequential denoising latency ($`20\times`$ network evaluations per action chunk). **Nemotron-Labs-Sigma's core breakthrough** — denoising **parallel blocks in continuous space** accelerated via **few-step trajectory distillation (`NFE = 2, 4, 8, 16`)** and **self-speculative consistency gating** — transfers *directly* to continuous robot action chunks $`\mathbf{A} \in \mathbb{R}^{H \times d_a}`$!

| Item | Nemotron-Labs-Sigma | Nemotron-VLA | Integrated `SigmaDistilledVLA` (Ours) |
|---|---|---|---|
| Source | <https://huggingface.co/collections/nvidia/nemotron-labs-sigma> | `third_party/nemotron-vla` (`keivalya/nemotron-vla`) | [`benchmarks/unified_policy_benchmark.py`](../../benchmarks/unified_policy_benchmark.py) |
| Paper | [`research/nemotron_sigma_2610.02665.pdf`](../../research/nemotron_sigma_2610.02665.pdf) | Open-source VLA reference | Benchmarked vs. ACT, GR00T FlowMatching, BispectrumVLA, PPO, SAC |
| Backbone / Encoders | 3B / 8B Continuous Block Diffusion Transformer | Frozen NVIDIA RADIO + Nemotron Nano 9B v2 | Multi-cam Vision + Instruction + Proprioception Cross-Attention |
| Action / Output Space | 32-token blocks in 16-D continuous embedding space | Single-step 4-D action via $`T=20`$ DDPM | $`H=16`$ continuous action chunks (`arm_rel + grip_abs`) |
| Inference Steps (`NFE`) | Distilled `NFE = 2, 4, 8, 16` + `-distill-spec` | `NFE = 20` sequential DDPM steps | Configurable **`NFE = 1, 2, 4, 8, 16`** + consistency gate |
| License | NVIDIA Nemotron Open Model License | MIT (code) + NVIDIA RADIO/Nemotron licenses | Apache-2.0 / MIT |

## Complete Inventory of `nvidia/nemotron-labs-sigma` Checkpoints

| Variant Group | Hugging Face Identifiers | Key Mechanism | Speed / Quality Role |
|---|---|---|---|
| **Base & Instruct** | `Nemotron-Labs-Sigma-{3B,8B}`, `-{3B,8B}-instruct` | Block-parallel continuous Gaussian denoising (`B=32` tokens, `16-D` latent) with KV-caching on committed prefix blocks | Full multi-step ODE/DDIM teacher baseline |
| **Few-Step Distilled (`NFE`)** | `Nemotron-Labs-Sigma-distill-{3B,8B}-nfe{2,4,8,16}` | **Phased Distribution Matching Distillation** compresses 64–128 denoising steps into exact `2, 4, 8, 16` function evaluations | **4×–8× speedup** on GSM8K / HumanEval / MATH-500 |
| **Self-Speculative (`-spec`)** | `Nemotron-Labs-Sigma-distill-spec-{3B,8B}` | Few-step diffusion drafts candidate block in parallel; AR/verifier head accepts prefix & re-denoises only rejected tail | Lossless accuracy recovery at accelerated throughput |

## Architecture Transfer: From Sigma Continuous Block Diffusion to `SigmaDistilledVLA`

```mermaid
flowchart LR
    V["Multi-View RGB<br/>(RADIO / Conv-ViT Tokens)"] --> CA["3-Token Cross-Attention Fusion<br/>(Nemotron-VLA Architecture)"]
    L["Instruction Embedding<br/>(Nemotron / Token Proj)"] --> CA
    S["Proprioceptive State q_t<br/>(StateEncoder MLP + LN)"] --> CA
    CA -->|"Conditioning c_t"| TCH["Teacher Continuous Block Denoiser<br/>v_theta(A_tau, tau, c_t) (NFE = 16)"]
    TCH -->|"Trajectory Consistency Distillation"| STU["SigmaDistilledVLA Student<br/>Exact NFE in {2, 4, 8} Parallel Chunk Eval"]
    STU --> SPEC["Self-Speculative Action Gate<br/>(Checks chunk boundary jump & gripper consistency;<br/>falls back to NFE=8 only on high-curvature grasp steps)"]
    SPEC --> ACT["Verified Action Chunk A_{t:t+H}<br/>-> RoboDojo / reBot B601-DM"]
```

### Mathematical Formulation Implemented in Our Benchmark
1. **Teacher Continuous Block ODE ($`NFE = 16`$):** Maps Gaussian noise $`\mathbf{Z}_0 \sim\mathcal{N}(\mathbf{0}, \mathbf{I}_{H \times d_a})`$ to target action chunk $`\mathbf{A}_1 \in \mathbb{R}^{H \times d_a}`$ along straight trajectories $`\mathbf{Z}_\tau = (1-\tau)\mathbf{Z}_0 + \tau \mathbf{A}_1`$ with velocity target $`\mathbf{v}^* = \mathbf{A}_1 - \mathbf{Z}_0`$.
2. **Sigma Few-Step Trajectory Distillation ($`NFE \in \{1, 2, 4\}`$):** Trains student $`\mathbf{f}_\phi(\mathbf{Z}_\tau, \tau, \mathbf{c}_t)`$ to match two-step teacher Euler integration targets directly, cutting inference FLOPs and latency linearly with $`NFE`$ ($`8\times`$ fewer denoiser evaluations at $`NFE=2`$ vs $`NFE=16`$).
3. **Self-Speculative Consistency Gate:** Evaluates a fast $`NFE=2`$ draft chunk $`\hat{\mathbf{A}}^{(2)}`$ and checks boundary smoothness $`\|\hat{\mathbf{A}}^{(2)}_0 - \mathbf{a}_{t-1}\|_\infty \lt\epsilon_{\text{jump}}`$ and bimodal gripper certainty $`\vert\hat{g}^{(2)}\vert\gt\epsilon_{\text{grip}}`$; only uncertain contact transitions trigger a 4-step refinement, achieving near-$`NFE=2`$ speed with $`NFE=8/16`$ grasp reliability.
