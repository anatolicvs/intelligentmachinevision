# 03 - Robot Foundation Models, VLAs and Imitation Learning (2023-2026)

Research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
Scope: RT-1 / RT-2 / RT-X, Octo, OpenVLA(-OFT), pi0 / pi0-FAST / pi0.5 / pi*0.6 / pi0.7, GR00T N1 -> N1.7,
Gemini Robotics (1 / On-Device / 1.5 / 2 / On-Device 2), Figure Helix, SmolVLA + LeRobot, ACT, Diffusion Policy,
flow-matching / FAST / VQ action heads, post-training (SFT, LoRA, RLPD, HIL-SERL, RIPT-VLA, iRe-VLA, piRL, GRAPE),
datasets (OXE, DROID, BridgeData V2, AgiBot World, RoboMIND) and benchmarks (LIBERO, RoboCasa, SimplerEnv).
Compiled 2026-09-07 from web sources; every number carries a source in Section 2 or 6. Items that could not be
re-verified in this session are marked "unverified" and listed in Section 7.

---

## 1. Executive summary (10 bullets)

1. **The recipe converged in 2024-2025:** a pretrained VLM backbone (PaliGemma 3B, Llama-2 7B, Eagle/Cosmos 2B, Gemma) +
   a separate action head (flow-matching / diffusion "action expert", 100M-300M params) that emits **action chunks** of
   8-50 steps, run at 10-50 Hz control with a slower 5-10 Hz "System 2" reasoning loop. pi0, GR00T N1, Helix, SmolVLA and
   Gemini Robotics all fit this template.
2. **Action representation moved the needle more than backbone size.** OpenVLA-OFT took OpenVLA from 76.5% to 97.1% on
   LIBERO by switching from 1-token-per-dimension autoregressive decoding to parallel decoding of continuous chunks with an
   L1 loss (26x action-generation throughput). ACT's chunking ablation: 1% -> 44% success in sim going from k=1 to k=100.
3. **Autoregressive VLAs are back via better tokenizers.** FAST (DCT + BPE) compresses a 50-step chunk to ~30-60 tokens
   (about 10x fewer than naive binning), lets pi0-FAST match diffusion pi0 with ~5x less training compute, but decoding stays
   slower than flow matching. Knowledge Insulation (pi0.5) trains the backbone on FAST tokens while stopping action-expert
   gradients: 7.5x fewer training steps than pi0 and better language following.
4. **Diversity beats volume.** "Data Scaling Laws in IL" (40k demos, 15k rollouts): generalization follows a rough power
   law in number of environments and objects; demos per environment saturate quickly; 4 collectors in one afternoon gave
   ~90% success in unseen environments/objects. DROID (564 scenes) beat OXE-trained policies OOD by 17 points; pi0.5 needed
   only ~100 distinct training environments to match a policy trained in the test home.
5. **Co-training with web / vision-language data is the cheapest generalization lever.** RT-2 co-fine-tuning gave ~2x
   generalization over RT-1 and 3x on emergent skills; pi0.5 ablation: removing web data hurts OOD-object generalization
   most, removing cross-embodiment / multi-environment robot data hurts everywhere.
6. **RL post-training now works on real robots and on 7B VLAs.** HIL-SERL (RLPD + human corrections + learned reward
   classifier): ~100% success on 13 contact-rich tasks in 1-2.5 h of on-robot training vs 49.7% for HG-DAgger, 1.8x faster
   cycle time. RIPT-VLA: sparse binary reward + leave-one-out advantage pushes OpenVLA-OFT to 97.5% on LIBERO and rescues a
   1-demo SFT model from 4% to 97%. pi*0.6 (RECAP, advantage conditioning) doubles throughput and halves failures on
   espresso-making, laundry, box assembly.
7. **Open datasets grew from 1e5 to 1e6 episodes:** RT-1 130k episodes -> OXE 1M+ trajectories / 22 embodiments -> AgiBot
   World ~1.0M trajectories / ~3,000 h on 100 robots. Synthetic data is now a first-class layer: GR00T N1 generated 827 h of
   "neural trajectories" from 88 h of teleop and 780k sim trajectories (6,500 h) in 11 h with DexMimicGen.
8. **On-device and small models are viable:** SmolVLA (450M, <30k community episodes) beats ACT and reaches ~78% real-world
   SO-100 success; Gemini Robotics On-Device fine-tunes with 50-100 demos; GR00T N1.7 (3B) runs on Jetson Thor/Orin;
   Helix runs a 7B S2 + 80M S1 on embedded GPUs at 200 Hz.
9. **Evaluation is the bottleneck.** LIBERO is saturated (>97%); the field is moving to SimplerEnv-style real-to-sim
   evaluation (rank-correlation metrics MMRV / Pearson vs real rollouts), RoboCasa/RoboCasa365, and throughput / failure-rate
   metrics from long autonomous runs (pi*0.6: 18 h of espresso, 59 factory boxes).
10. **Industry state (mid-2026):** pi0.7 (Apr 2026, "steerable" generalist distilled from RECAP specialists), Gemini
    Robotics 2 (Jul 2026, whole-body humanoid control, new embodiments in "a few hours, <200 examples"), GR00T N1.7 (Cosmos-
    Reason2-2B backbone, 20k h EgoScale human video), LeRobot hosts pi0/pi0.5/SmolVLA/GR00T N1.7/HIL-SERL under one API.

---

## 2. Key facts with source URLs

### 2.1 Google / Berkeley / Stanford lineage: RT-1 -> RT-2 -> RT-X -> Octo -> OpenVLA -> OpenVLA-OFT

- **RT-1 (Dec 2022).** 130k episodes, 700+ tasks, 13 Everyday Robots mobile manipulators, 17 months of collection. 35M
  params (FiLM-conditioned EfficientNet-B3 + TokenLearner + Transformer), runs at 3 Hz. 97% success on seen tasks, 76% on
  unseen instructions. Actions discretized into 256 bins per dimension. https://robotics-transformer1.github.io/ ,
  https://arxiv.org/abs/2212.06817
- **RT-2 (Jul 2023).** PaLI-X 55B and PaLM-E 12B VLMs co-fine-tuned on web VQA data + ~100k robot episodes; actions emitted
  as text tokens ("1 128 91 241 5 101 127 217" = terminate + 6 DoF deltas + gripper, 256 bins). ~2x generalization over
  baselines, 3x on emergent skills (symbol understanding, reasoning, human recognition), 90% vs 77% on Language-Table.
  Inference 1-3 Hz (55B), ~5 Hz (5B). Co-fine-tuning > fine-tuning on robot data alone. https://robotics-transformer2.github.io/ ,
  https://arxiv.org/abs/2307.15818
- **Open X-Embodiment / RT-X (Oct 2023).** 60 datasets, 22 embodiments, 21 institutions (some summaries say 34 labs),
  1M+ real trajectories, 527 skills, 160,266 tasks. RT-1-X (35M) beats per-dataset baselines by 50% in the small-data
  regime; RT-2-X (55B) shows 3x emergent-skill improvement over RT-2 (e.g. learns "on" vs "near" spatial language from
  other robots' data). https://robotics-transformer-x.github.io/ , https://arxiv.org/abs/2310.08864
- **Octo (May 2024).** Transformer policy with diffusion action head, pretrained on 800k OXE episodes; 27M (Small) and 93M
  (Base) checkpoints; goal-image or language conditioning; fine-tunable to new observation/action spaces.
  https://octo-models.github.io/ , https://arxiv.org/abs/2405.12213
- **OpenVLA (Jun 2024).** 7B: Prismatic VLM = fused DINOv2 + SigLIP encoder -> projector -> Llama-2 7B; trained on 970k OXE
  episodes on 64 A100s for ~15 days. Beats RT-2-X (55B) by 16.5% absolute across 29 tasks; LoRA fine-tuning of 1.4% of
  parameters matches full fine-tuning; eval control loops at 5 Hz (Franka tabletop) and 15 Hz (DROID). 7-D action, 256
  bins, overwriting the 256 least-used Llama tokens. https://openvla.github.io/ , https://arxiv.org/abs/2406.09246
- **OpenVLA-OFT (Feb 2025).** "Optimized Fine-Tuning": parallel decoding (bidirectional attention over empty action
  embeddings), continuous actions + L1 regression, action chunking (K=8 LIBERO, K=25 ALOHA), optional FiLM language
  conditioning (OFT+). LIBERO 4-suite average 97.1% vs 76.5% for standard fine-tuned OpenVLA; 26x action-generation
  throughput and 3x lower latency; enables 25-50 Hz bimanual control on ALOHA. Ablation: dropping the OpenVLA pretrained
  init costs ~5 points. https://openvla-oft.github.io/ , https://arxiv.org/abs/2502.19645

### 2.2 Physical Intelligence: pi0 -> pi0-FAST -> pi0.5 (+ Knowledge Insulation) -> pi*0.6 -> pi0.7

- **pi0 (Oct 2024).** PaliGemma 3B VLM + ~300M flow-matching action expert; outputs 50-step chunks at 50 Hz; pretrained on
  10k+ hours across 7 robot configurations and 68 tasks (plus OXE), then post-trained per task. Tasks: laundry folding,
  table bussing, grocery bagging, box assembly. https://huggingface.co/blog/pi0 , https://www.pi.website/download/pi0.pdf ,
  https://github.com/Physical-Intelligence/openpi
- **FAST / pi0-FAST (Jan 2025).** Frequency-space Action Sequence Tokenization: quantile-normalize -> per-dimension DCT ->
  quantize -> BPE. ~30-60 tokens per chunk (about 10x fewer than binning); pi0-FAST matches pi0 with ~5x less training;
  first generalist policy trained on full DROID that works zero-shot in new labs; FAST+ universal tokenizer trained on 1M
  action sequences. Drawback: autoregressive decoding is slower than flow matching at inference.
  https://www.pi.website/research/fast , https://arxiv.org/abs/2501.09747
- **pi0.5 (Apr 2025).** Co-trained on ~400 h mobile-manipulation data + other-robot data + multi-environment static-robot
  data + web VLM data + verbal-instruction data + subtask labels. Hierarchical inference inside one model: first decode a
  language subtask token sequence, then the 300M flow action expert produces 50 joint-space actions. Cleans kitchens and
  bedrooms in unseen homes (10-15 min tasks). Ablation: removing multi-environment robot data hurts most, cross-embodiment
  data matters everywhere, web data matters most for OOD objects. Performance vs number of training environments rises
  steadily and at ~100 environments approaches a model trained in the test home. https://www.pi.website/blog/pi05 ,
  https://arxiv.org/abs/2504.16054
- **Knowledge Insulation (May 2025).** Train backbone on FAST tokens (next-token prediction) and the continuous action
  expert simultaneously, stop gradients from the expert into the VLM. pi0.5+KI needs 7.5x fewer training steps than pi0
  on bussing; shirt folding ~55% (KI) vs ~50% (joint) vs ~30% (pi0); bussing runtime ~400 s vs ~800 s for pi0-FAST;
  co-training on web data "boosts generalization most". https://www.pi.website/research/knowledge_insulation
- **pi*0.6 / RECAP (Nov 2025).** RL with Experience and Corrections via Advantage-conditioned Policies: value function
  trained on demos + autonomous rollouts + teleoperated interventions; policy conditioned on advantage. Doubles throughput
  and cuts failure rate ~2x on the hardest tasks; ran 18 h of espresso making, folded 50 novel laundry items in a new home,
  assembled/labeled 59 factory boxes. https://arxiv.org/abs/2511.14759 , https://www.pi.website/download/pistar06.pdf
- **pi0.7 (Apr 16 2026).** "Steerable" generalist: conditioned on language, metadata, control modality and visual subgoals
  (from a world model); distills RECAP specialists into one model with equal-or-better performance; ~80% success on
  T-shirt/shorts laundry with 1.5x specialist throughput; cross-embodiment laundry matches first-time expert teleoperators.
  Model size and data hours not disclosed. https://www.pi.website/blog/pi07

### 2.3 NVIDIA Isaac GR00T N1 -> N1.5 -> N1.6 -> N1.7

- **GR00T N1 (Mar 18 2025, GTC).** 2.2B params (1.34B Eagle-2 VLM); dual system: VLM ~10 Hz on L40, flow-matching DiT at
  120 Hz with K=4 denoising steps; embodiment-specific MLP encoders/decoders. Data pyramid: web + human egocentric video
  (Ego4D, EPIC-KITCHENS, Assembly-101), synthetic (827 h of video-model "neural trajectories" generated from 88 h in-house
  GR-1 teleop, ~105k L40-GPU-hours; 780k DexMimicGen sim trajectories = 6,500 h in 11 h), real teleop at the peak. ~50k
  H100-hours pretraining. Sim (100 demos/task): RoboCasa 32.1% vs DP 25.6%, DexMimicGen 66.5% vs 56.1%, GR-1 tabletop
  50.0% vs 32.7%. Real GR-1: 76.8% vs 46.4% (full data); with 10% data 42.6% vs 10.2%. Latent actions from a VQ-VAE make
  action-less video a "LAPA embodiment". https://arxiv.org/abs/2503.14734
- **GR00T N1.5 (Jun 2025).** Eagle 2.5 backbone (better grounding: 40.4 IoU vs 35.5 for Qwen2.5-VL on GR-1 grounding),
  frozen VLM during training, simplified adapter, FLARE future-latent alignment objective, DreamGen synthetic data.
  Model card reports large language-following gains on GR-1 (46.6% -> 93.3%, unverified in session).
  https://github.com/NVIDIA/Isaac-GR00T , https://learnopencv.com/gr00t-n1_5-explained/
- **GR00T N1.6 (published Dec 15 2025; announced around CoRL/GTC DC late 2025).** Internal Cosmos-2B VLM variant (GitHub
  names it Eagle-Block2A-2B-v2), 2x larger DiT (32 vs 16 layers), removes adapter and unfreezes top-4 VLM layers, state-
  relative action chunks; pretraining adds bimanual YAM, AgiBot Genie-1, simulated Galaxea R1 Pro (BEHAVIOR), Unitree G1
  whole-body loco-manipulation via decoupled WBC / GEAR-SONIC. Outperforms N1.5 on sim and real; NVIDIA notes it converges
  faster but overfits without care and that language following / OOD generalization remain hard.
  https://research.nvidia.com/labs/gear/gr00t-n1_6/ , https://github.com/NVlabs/GR00T-WholeBodyControl
- **GR00T N1.7 (2026, GA).** 3B params; Cosmos-Reason2-2B (Qwen3-VL architecture) backbone; 16-layer flow-matching DiT;
  state/action dim 132, action horizon 40; relative EEF action space; +20k h EgoScale human egocentric video in pretraining;
  comparable to N1.6 with better generalization/language following. Fine-tuned checkpoints for LIBERO, DROID, SimplerEnv
  Bridge/Fractal; SO-100 custom-embodiment example; inference on 16 GB+ GPUs incl. Jetson AGX Thor/Orin, TensorRT export;
  fine-tuning needs 40 GB+; LeRobot-v2-style parquet + mp4 + meta/modality.json. https://github.com/NVIDIA/Isaac-GR00T

### 2.4 Google DeepMind Gemini Robotics

- **Gemini Robotics (Mar 2025):** VLA + Gemini Robotics-ER (embodied reasoning) built on Gemini 2.0.
- **Gemini Robotics On-Device (Jun 2025):** first fine-tunable, locally running Gemini VLA; trained on ALOHA, adapted to
  bi-arm Franka FR3 and Apptronik Apollo; adapts with 50-100 demonstrations; SDK with MuJoCo evaluation.
  https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/
- **Gemini Robotics 1.5 / ER 1.5 (Sep 2025):** Motion Transfer for multi-embodiment learning (ALOHA 2, bi-arm Franka,
  Apollo), "thinking" mode interleaving natural-language reasoning with actions, agentic framework where ER orchestrates the
  VLA. https://arxiv.org/abs/2510.03342
- **Gemini Robotics 2 / ER 2 / On-Device 2 (Jul 30 2026):** whole-body humanoid control (Apptronik Apollo 2), dual-arm
  systems (Franka Duo, Dexmate, SO101, Trossen), multi-robot collaboration; reported whole-body task success 45.7-76.3%,
  gripper tasks 74.2-89.6%; new embodiments in "a few hours of adaptation, typically <200 examples"; ASIMOV-Agentic safety
  benchmark. On-Device 2 (Gemma-based) model card: SO101 53.3% vs 6.7% (v1), Dexmate 75.6% vs 33.3%; limitations: no mobile
  / whole-body, weak on high-DoF. https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/ ,
  https://deepmind.google/models/model-cards/gemini-robotics-on-device-2/

### 2.5 Figure Helix (Feb 2025)

- S2: 7B open-weight VLM at 7-9 Hz -> latent; S1: 80M transformer at 200 Hz producing full upper-body targets (wrist poses,
  finger flexion/abduction, torso, head). ~500 h multi-robot, multi-operator teleop (<5% of prior VLA datasets), auto-
  labeled with hindsight VLM prompts; single weight set, runs on two embedded low-power GPUs; claims zero-shot pick of
  thousands of novel household objects. https://www.figure.ai/news/helix

### 2.6 Hugging Face SmolVLA and LeRobot

- **SmolVLA (Jun 2025).** ~450M: SmolVLM2 (SigLIP + SmolLM2) + ~100M flow-matching action expert (hidden size 75% of VLM),
  skips the upper half of VLM layers, 64 visual tokens per frame (PixelShuffle from 1024), alternating cross/self attention.
  Pretrained on 487 community LeRobot datasets, ~10M frames, <30k episodes (SO-100). Beats ACT on LIBERO / Meta-World;
  real SO-100 ~78% after community pretraining (+26.6 points over 51.7% from scratch); async inference ~30% faster task
  completion (9.7 s vs 13.75 s) and 2x throughput (19 vs 9 tasks). https://huggingface.co/blog/smolvla
- **LeRobot.** Dataset v3: chunked parquet (states/actions), chunked mp4 per camera, meta/episodes parquet, stats.json,
  tasks.jsonl. Policies: ACT, Diffusion, VQ-BeT, pi0, pi0-FAST, pi0.5, SmolVLA, GR00T N1.7, HIL-SERL (actor/learner over
  gRPC, reward classifier, gamepad / leader-arm interventions, EE-space bounds), TD-MPC. https://github.com/huggingface/lerobot ,
  https://huggingface.co/blog/lerobot-datasets-v3 , https://huggingface.co/docs/lerobot/hilserl

### 2.7 Action heads and imitation-learning building blocks

- **ACT / ALOHA (Apr 2023).** ~80M params, ResNet-18 x4 cameras (480x640), CVAE with KL weight 10, L1 loss, chunk k=100 at
  50 Hz, temporal ensembling w_i = exp(-m i) with m=0.01; 50 demos (10-20 min) per task; real tasks: slide ziploc 88%,
  slot battery 96%, open cup 84%, thread velcro 20%, prep tape 64%, put on shoe 92%; chunking ablation 1% -> 44% (k=1 ->
  100); ALOHA hardware ~$20k. https://arxiv.org/abs/2304.13705
- **Diffusion Policy (Mar 2023).** DDPM over action chunks; To=2, Tp=16, Ta=8; 100 DDPM training steps, DDIM 10-step
  inference; CNN (U-Net) and Transformer variants; +46.9% average over prior SOTA on 12 tasks / 4 benchmarks; handles
  multimodal action distributions. https://arxiv.org/abs/2303.04137
- **VQ-VLA (ICCV 2025).** VQ action tokenizer trained on >100x more (mostly synthetic) action trajectories; up to +30% on
  long-horizon real tasks; synthetic-to-real action gap is "marginal". https://arxiv.org/abs/2507.01016

### 2.8 Post-training: SFT, RL, preferences

- **RLPD (Feb 2023).** SAC + symmetric 50/50 sampling from offline and online buffers + LayerNorm critics + large critic
  ensembles + high update-to-data ratio, no offline pretraining; ~2.5x improvement on D4RL / Adroit incl. sparse reward.
  https://arxiv.org/abs/2302.02948
- **HIL-SERL (Oct 2024).** RLPD with ImageNet-pretrained ResNet-10 features, binary reward classifier (~200 positive / 1000
  negative frames), 20-30 demos, SpaceMouse interventions that go into both buffers, DQN critic for gripper, impedance
  control; 13 tasks (RAM/SSD/USB insertion, IKEA shelf, dashboard, timing belt, Jenga whipping, pan flipping...); ~100%
  success in 1-2.5 h (timing belt 6 h) vs HG-DAgger 49.7%; cycle time 5.4 s vs 9.6 s. https://arxiv.org/abs/2410.21845
- **iRe-VLA (Jan 2025).** Alternates online RL (only action head trained) with SFT on successful trajectories to keep 7B
  VLA training stable. https://arxiv.org/abs/2501.16664
- **RIPT-VLA (May 2025).** Sparse binary reward, dynamic rollout sampling (skip prompts whose K rollouts all succeed or all
  fail), leave-one-out advantage, PPO-style clipping; OpenVLA-OFT -> 97.5% LIBERO, QueST +21.2%, 1-demo SFT 4% -> 97% in 15
  iterations. https://arxiv.org/abs/2505.17016
- **piRL (Oct 2025).** RL for flow-based VLAs (pi0, pi0.5) via Flow-Noise (denoising as discrete MDP with learnable noise
  for exact log-likelihood) and Flow-SDE (ODE-to-SDE, two-layer MDP); large gains in- and out-of-distribution with
  massively parallel simulation. https://arxiv.org/abs/2510.25889
- **RLinf-VLA (Oct 2025).** Unified RL infra (OpenVLA, OFT; PPO, GRPO; ManiSkill, LIBERO): 98.11% over 130 LIBERO tasks,
  97.66% over 25 ManiSkill tasks; RL policies generalize better than SFT on a real Franka. Related RL4VLA finding: PPO
  beats DPO/GRPO for VLAs. https://arxiv.org/abs/2510.06710
- **GRAPE (Nov 2024).** Trajectory-wise Preference Optimization (TPO) over success/failure trajectories with VLM-proposed
  keypoint constraints: +51.79% in-domain, +58.20% unseen over base VLA; +33.14% over OpenVLA-DPO.
  https://arxiv.org/abs/2411.19309

### 2.9 Datasets, benchmarks, evaluation

- **DROID (Mar 2024).** 76k trajectories, 350 h, 564 scenes, 52 buildings, 86 tasks, 50 collectors, 18 institutions, 12
  months; Franka Panda + Robotiq 2F-85, 2x ZED 2 + wrist ZED Mini, Quest 2 teleop, 15 Hz; co-training +22 points in-dist,
  +17 points OOD vs OXE-trained policies. https://arxiv.org/abs/2403.12945
- **BridgeData V2 (Aug 2023).** 60,096 trajectories, 24 environments, WidowX 250; more data / capacity / skill variety
  improves generalization. https://arxiv.org/abs/2308.12952
- **AgiBot World (Mar 2025).** 1,001,552 trajectories, 2,976 h, 217 tasks, 87 skills, 106 scenes, 100+ AgiBot G1 robots in
  a 4,000 m2 facility (domestic, retail, industrial, restaurant, office), dexterous hands, tactile, human-in-the-loop QA;
  GO-1 (ViLLA latent-action policy) open-sourced Sep 2025; CC BY-NC-SA. https://arxiv.org/abs/2503.06669
- **RoboMIND (Dec 2024 / RSS 2025).** 107k teleop trajectories, 479 tasks, 96 object classes; Franka, UR5e, AgileX dual-arm,
  humanoid with dexterous hands. https://arxiv.org/abs/2412.13877
- **LIBERO (2023).** 130 language-conditioned tasks: Spatial / Object / Goal (10 each) + LIBERO-100 (90 short + 10 long);
  VLA papers report the 4x10 "LIBERO 4-suite" average. https://arxiv.org/abs/2306.03310
- **RoboCasa (Jun 2024).** 120 kitchen scenes, 2,500+ objects, 100 tasks (25 atomic, 75 composite); MimicGen data beats
  human-only; sim co-training improves real performance. https://arxiv.org/abs/2406.02523
- **SimplerEnv (May 2024).** Real-to-sim evaluation for Google Robot (Fractal) and WidowX (Bridge) policies; metrics MMRV
  and Pearson correlation between sim and real success rankings. https://simpler-env.github.io/
- **Data Scaling Laws in IL (Oct 2024).** >40k demos, >15k rollouts; power law in #environments and #objects; demos per
  environment saturate; 4 collectors x 1 afternoon -> ~90% in novel settings. https://arxiv.org/abs/2410.18647

---

## 3. Concepts explained

### 3.1 Behaviour cloning and why chunking matters
BC minimizes E_(o,a)~D[-log pi_theta(a|o)] (Gaussian head -> L2, Laplace head -> L1). Errors compound: with per-step error
epsilon over horizon T the behaviour-cloning bound (Ross & Bagnell 2010) is O(epsilon T^2); DAgger recovers O(epsilon T). **Action chunking** predicts a_{t:t+k} from o_t and executes
several steps open-loop, dividing the number of decisions by k, and also handles non-Markovian, pausing human demos.
ACT ablation: k=1 -> 1%, k=100 -> 44% success in sim. **Temporal ensembling** re-queries every step and averages the
overlapping predictions for the same timestep:  a_hat_t = sum_i w_i a_t^(i) / sum_i w_i,  w_i = exp(-m i), i=0 the
oldest prediction; smaller m incorporates new observations faster (ACT uses m=0.01). Trade-off: chunk length vs
reactivity; OpenVLA-OFT uses K=8 (LIBERO, ~10 Hz) and K=25 (ALOHA, 50 Hz); pi0 uses 50 steps at 50 Hz (1 s).

### 3.2 ACT = CVAE + Transformer
Encoder q(z | a_{t:t+k}, joints) -> z (used only in training); decoder pi(a_{t:t+k} | images, joints, z).
Loss = L1(a, a_hat) + beta KL(q(z|.) || N(0,I)), beta = 10. At test time z = 0 (prior mean), so the policy is
deterministic; the CVAE exists to absorb operator variability so the L1 regression does not average across modes.

### 3.3 Diffusion Policy
Model the conditional action distribution p(A_t | O_t) with DDPM. Training: sample noise level k, epsilon ~ N(0,I),
minimize || epsilon - epsilon_theta(O_t, A_t^0 + epsilon_k, k) ||^2. Sampling: A^{k-1} = alpha_k (A^k - gamma_k
epsilon_theta(O_t, A^k, k) + N(0, sigma_k^2 I)) for k = K..1. Diffusion Policy uses To=2 observation frames, predicts
Tp=16 actions, executes Ta=8 (receding horizon), 100-step DDPM at training, 10-step DDIM at inference (LeRobot notes
DDIM-10 keeps ~95% of DDPM-100 performance on Push-T). Strength: multimodality without mode averaging, stable training.
Cost: iterative denoising latency; hence the shift to flow matching with 4-10 steps.

### 3.4 Flow matching action experts (pi0, GR00T, SmolVLA)
Interpolate A^tau = tau A + (1 - tau) epsilon, epsilon ~ N(0,I), tau in [0,1]; train v_theta(A^tau, o, tau) to predict
the constant velocity u = epsilon - A (pi0 convention) with loss || v_theta - u ||^2. Inference: start at A^0 = noise and
integrate the ODE with Euler steps A^{tau+delta} = A^tau + delta v_theta(A^tau, o, tau); pi0 uses delta = 0.1 (10 steps),
GR00T N1 K=4 steps. pi0 samples tau from a Beta-shaped schedule emphasizing high-noise levels (s = 0.999), which the
authors found important for a 50-step chunk. The expert is a separate small transformer (~300M in pi0, ~100M in SmolVLA)
attending to the VLM's KV cache, so action tokens do not disturb the language stream ("mixture of transformers").

### 3.5 Discrete action tokens: binning, FAST, VQ
- **Binning (RT-2, OpenVLA):** each dimension -> one of 256 uniform bins between the 1st and 99th percentile; 7 tokens per
  timestep; autoregressive decoding of a 50-step chunk costs 350 sequential tokens - too slow, and highly correlated
  consecutive tokens give little learning signal per token.
- **FAST:** per-dimension DCT of the (quantile-normalized) chunk -> scale by gamma and round (drops high-frequency detail)
  -> flatten low-frequency-first across dimensions -> BPE to merge frequent patterns -> ~30-60 tokens per chunk. Invertible
  up to quantization; works as a black box across robots (FAST+ trained on 1M sequences). Training ~5x cheaper than
  diffusion pi0; decoding still autoregressive.
- **VQ (VQ-VLA, VQ-BeT):** learned codebook over action segments; scales with (synthetic) action data; the synthetic-real
  gap in action space is small, so action tokenizers can be pretrained in sim.

### 3.6 Co-fine-tuning, knowledge insulation and data mixtures
RT-2 keeps web VQA examples in the fine-tuning batch so the VLM retains semantics ("co-fine-tuning"). pi0.5's mixture
adds other-robot data, multi-environment data, verbal instructions and subtask labels; the ablation shows the mixture is
compensatory: web data protects OOD-object semantics, cross-embodiment data protects everything. Knowledge Insulation
solves a training-dynamics problem: gradients from the continuous action expert corrupt the VLM's representations, so
train the VLM on discrete FAST tokens (fast, representation-friendly) while stopping the expert's gradient into the VLM;
at inference use only the fast continuous head.

### 3.7 System 1 / System 2 and asynchronous inference
Helix (7B S2 at 7-9 Hz, 80M S1 at 200 Hz), GR00T (VLM ~10 Hz, DiT 120 Hz) and pi0.5 (language subtask, then actions)
split slow semantic reasoning from fast control; S2 emits a latent or a text subtask; S1 consumes it with the latest
proprioception. Asynchronous inference (SmolVLA, openpi) overlaps computation of chunk t+1 with execution of chunk t and
triggers a new inference when the remaining action queue drops below a threshold, hiding 100-500 ms latency of large
models (pi0.5 reported ~485 ms per inference by third parties, unverified).

### 3.8 RL post-training
- **RLPD / HIL-SERL:** SAC objective J = E[Q(s,a) - alpha log pi(a|s)], target y = r + gamma (min_j Q_j(s',a') - alpha log
  pi(a'|s')). Each batch = 50% offline (demos + interventions) + 50% online; LayerNorm in critics; ensembles; high UTD.
  Human interventions are executed on the robot and stored in both buffers, so corrections shape the value function
  instead of being imitated verbatim. Rewards come from a binary classifier; the action space is bounded EE deltas.
- **RIPT-VLA (RLOO-style):** for K rollouts of the same context with rewards r_1..r_K, A_i = r_i - (1/(K-1)) sum_{j != i}
  r_j; contexts whose rollouts all agree are dropped (zero advantage); update with a PPO-clipped objective on the VLA's
  action log-probabilities. GRPO normalizes within a group; RL4VLA reports PPO more reliable than GRPO/DPO for VLAs.
- **Flow policies:** log-likelihoods are intractable; piRL either injects learnable noise into denoising steps (Flow-Noise)
  or converts the ODE to an SDE (Flow-SDE) so that PPO can be applied.
- **RECAP (pi*0.6):** learn V(s) on all experience, compute an advantage for each transition and condition the policy on it
  (an "advantage token"); at deployment condition on high advantage. Data = demos + autonomous rollouts + expert
  interventions, i.e. the same three streams as HIL-SERL but offline at foundation-model scale.
- **Preference optimization (GRAPE):** DPO on whole trajectories: L = -log sigma( beta [ log pi_theta(tau_w)/pi_ref(tau_w)
  - log pi_theta(tau_l)/pi_ref(tau_l) ] ), with trajectory log-probs summed over steps; pairs come from success/failure
  rollouts scored with stage-wise VLM-proposed spatiotemporal constraints.

### 3.9 Data scaling and evaluation
Empirical law: success ~ power law in number of environments and objects; demonstrations per (environment, object) pair
saturate after tens of demos. Practical consequence: spend collection budget on scene / object / lighting diversity and
on cross-site collection (DROID: 564 scenes), not on more demos in one cell. Real-to-sim evaluation (SimplerEnv) uses
visual matching + variant aggregation and validates the simulator by MMRV (mean maximum rank violation) and Pearson
correlation against real rollouts across a set of policies, so sim can be used for CI-style regression testing of VLAs.

---

## 4. Numbers worth remembering

| Item | Number | Source |
|---|---|---|
| RT-1 data / model / rate | 130k episodes, 700+ tasks, 13 robots, 17 months; 35M params; 3 Hz | RT-1 site |
| RT-2 sizes / rate | PaLI-X 55B, PaLM-E 12B; 1-3 Hz (55B), ~5 Hz (5B); ~2x generalization, 3x emergent | RT-2 site |
| Open X-Embodiment | 1M+ trajectories, 22 embodiments, 60 datasets, 21 institutions, 527 skills | OXE site |
| RT-1-X / RT-2-X | +50% vs per-dataset baselines (small data); 3x emergent skills vs RT-2 | OXE site |
| Octo | 800k episodes; 27M / 93M params | Octo paper |
| OpenVLA | 7B; 970k episodes; 64 A100 x 15 days; +16.5% vs RT-2-X on 29 tasks; LoRA 1.4% params | OpenVLA site |
| OpenVLA-OFT | LIBERO 97.1% vs 76.5%; 26x throughput, 3x lower latency; K=8 / K=25 | OFT site |
| pi0 | PaliGemma 3B + 300M expert; 50-step chunk at 50 Hz; 10k+ h, 7 platforms, 68 tasks | HF blog |
| FAST | 30-60 tokens/chunk (~10x compression); ~5x faster training; FAST+ on 1M sequences | pi.website |
| pi0.5 | ~400 h mobile-manip data; ~100 environments to match in-home training; 10-15 min tasks | pi blog |
| KI | 7.5x fewer training steps than pi0; bussing 400 s vs 800 s (pi0-FAST) | pi.website |
| pi*0.6 | 2x throughput, ~2x fewer failures; 18 h espresso, 50 laundry items, 59 boxes | arXiv 2511.14759 |
| pi0.7 | Apr 16 2026; ~80% laundry, 1.5x specialist throughput | pi blog |
| GR00T N1 | 2.2B (1.34B VLM); DiT 120 Hz, K=4; 88 h teleop -> 827 h neural traj.; 780k sim traj. in 11 h; ~50k H100 h | arXiv 2503.14734 |
| GR00T N1 real GR-1 | 76.8% vs 46.4% DP; 10% data: 42.6% vs 10.2% | arXiv 2503.14734 |
| GR00T N1.6 | DiT 32 layers (2x); Dec 15 2025 | NVIDIA GEAR page |
| GR00T N1.7 | 3B; Cosmos-Reason2-2B; 16-layer DiT; horizon 40; 132-D state/action; +20k h EgoScale | GitHub README |
| Gemini Robotics On-Device | Jun 2025; 50-100 demos to adapt | DeepMind blog |
| Gemini Robotics 2 | Jul 30 2026; whole-body 45.7-76.3%; new embodiment <200 examples | DeepMind blog |
| GR On-Device 2 | SO101 53.3% (v1 6.7%); Dexmate 75.6% (v1 33.3%) | model card |
| Helix | S2 7B @ 7-9 Hz; S1 80M @ 200 Hz; ~500 h teleop | figure.ai |
| SmolVLA | 450M; 487 datasets, ~10M frames, <30k episodes; ~78% SO-100 (+26.6); async 30% faster, 2x throughput | HF blog |
| ACT | k=100 @ 50 Hz; m=0.01; beta=10; 50 demos/task; 1% -> 44% chunk ablation; $20k ALOHA | arXiv 2304.13705 |
| Diffusion Policy | To=2, Tp=16, Ta=8; DDPM 100 / DDIM 10; +46.9% on 12 tasks | arXiv 2303.04137 |
| HIL-SERL | 13 tasks; ~100% in 1-2.5 h (belt 6 h) vs 49.7% HG-DAgger; 5.4 s vs 9.6 s cycle | arXiv 2410.21845 |
| RIPT-VLA | OFT -> 97.5% LIBERO; 1 demo: 4% -> 97% in 15 iterations | arXiv 2505.17016 |
| RLinf-VLA | 98.11% on 130 LIBERO tasks; 97.66% on 25 ManiSkill tasks | arXiv 2510.06710 |
| GRAPE | +51.79% in-domain, +58.20% unseen; +33.14% vs OpenVLA-DPO | arXiv 2411.19309 |
| DROID | 76k traj., 350 h, 564 scenes, 86 tasks, 50 collectors, 15 Hz; +22 / +17 points | arXiv 2403.12945 |
| BridgeData V2 | 60,096 traj., 24 environments, WidowX 250 | arXiv 2308.12952 |
| AgiBot World | 1,001,552 traj., 2,976 h, 217 tasks, 87 skills, 106 scenes, 100+ robots | arXiv 2503.06669 |
| RoboMIND | 107k traj., 479 tasks, 96 object classes, 4 embodiments | arXiv 2412.13877 |
| LIBERO / RoboCasa | 130 tasks (4 suites); 120 scenes, 2,500+ objects, 100 tasks | papers |
| Data scaling law | >40k demos, >15k rollouts; power law in envs & objects; ~90% from one afternoon x 4 collectors | arXiv 2410.18647 |

---

## 5. Interview questions with answer hints

1. **Walk me through the architecture of a modern VLA (pi0 / GR00T style). Where do the parameters go and why?**
   Hint: VLM backbone (2-3B) for perception + language, small action expert (100-300M) trained with flow matching, action
   chunk of 8-50 steps, embodiment-specific state/action projectors; separate expert keeps action gradients from harming
   language representations (Knowledge Insulation); System-2 at ~10 Hz, System-1 at 50-200 Hz.
2. **Why did OpenVLA-OFT gain 20 points on LIBERO without changing the backbone?** Hint: parallel decoding + continuous
   L1 regression + chunking (K=8); autoregressive binning is slow (7 tokens/step) and gives weak gradient signal; 26x
   throughput enables 25-50 Hz; pretrained init still worth ~5 points.
3. **Explain action chunking and temporal ensembling, including the formula and its failure mode.** Hint: a_hat_t =
   sum_i exp(-m i) a_t^(i) / sum_i exp(-m i); reduces compounding error (1% -> 44%), but open-loop chunks react late to
   perturbations; ensembling smooths but can average conflicting modes; choose k by control rate x reaction time.
4. **Diffusion vs flow matching vs FAST tokens: when would you pick each?** Hint: diffusion/flow for high-frequency
   dexterous control and multimodality (4-10 denoising steps); FAST when you want cheap autoregressive pretraining (~5x)
   or to reuse LLM infra, accepting slower decoding; hybrid (KI) for the best of both.
5. **Describe the FAST tokenizer step by step and why naive binning fails at 50 Hz.** Hint: quantile normalize -> DCT
   per dim -> quantize -> BPE; 30-60 tokens vs ~350; consecutive binned tokens are near-copies, so next-token loss is
   trivial and the model learns little per token.
6. **Which ablation in pi0.5 would you cite when arguing for a web-data co-training budget?** Hint: removing web data
   hurts OOD-object generalization most; removing multi-environment / cross-embodiment robot data hurts everything; ~100
   environments suffice to match in-home training.
7. **Give the data-scaling law and what it implies for a collection plan.** Hint: success ~ power law in #environments
   and #objects; demos per env saturate; buy diversity (DROID 564 scenes, +17 OOD points), rotate scenes every ~20 min,
   randomize tasks in the GUI, cross-site collectors.
8. **How would you decide between teleop, scripted policies and autonomous rollouts for a new assembly task?** Hint:
   teleop for initial 20-100 demos (ACT: 50/task; Gemini On-Device: 50-100); scripted / MimicGen-style generation for
   scaling (RoboCasa: synthetic beats human-only); autonomous rollouts + interventions once success >30% (HIL-SERL, RECAP).
9. **RLPD: what are the four ingredients and why does symmetric sampling matter?** Hint: 50/50 offline-online batches,
   LayerNorm critic, critic ensemble, high UTD; symmetric sampling keeps demo signal dense early without offline
   pretraining; HIL-SERL adds human interventions into both buffers.
10. **HIL-SERL reached 100% on timing-belt assembly. What made it work, and what are the operational costs?** Hint:
    learned binary reward classifier, EE-space action bounds, impedance control, pretrained visual features, corrections
    not just demos; costs: 1-6 h of supervised robot time per task, reward classifier false positives, reset engineering.
11. **How do you apply RL to a 7B VLA without destroying it?** Hint: LoRA / action-head-only updates (iRe-VLA), sparse
    success reward + leave-one-out advantage + dynamic sampling (RIPT-VLA), PPO clipping (RL4VLA: PPO > GRPO/DPO), SFT
    interleaving; for flow heads use Flow-Noise / Flow-SDE (piRL) to get log-likelihoods.
12. **What is RECAP and how does it relate to HIL-SERL?** Hint: same three data streams (demos, rollouts, interventions),
    but offline value learning + advantage-conditioned policy at foundation-model scale; result 2x throughput, half the
    failures; pi0.7 distills RECAP specialists into one generalist.
13. **Design a preference-optimization loop for a VLA.** Hint: GRAPE TPO: pair success/failure trajectories, DPO loss on
    trajectory log-probs, VLM-generated stage constraints for cheap labels; +33% over step-wise DPO.
14. **Compare LIBERO, RoboCasa and SimplerEnv as evaluation tools.** Hint: LIBERO saturated (>97%), good for regression
    tests; RoboCasa for scene/object diversity with generated data; SimplerEnv for real-to-sim correlation (MMRV, Pearson)
    so sim can gate deployments.
15. **How would you build an evaluation pipeline that predicts real-world success?** Hint: paired sim/real runs per
    policy version, rank correlation targets, throughput and intervention-rate metrics (HIL-SERL, pi*0.6), long
    autonomous soak tests (18 h espresso), A/B across seeds, per-task confidence intervals (50 rollouts -> +/-7 points).
16. **What is the System-1 / System-2 split, and how do you keep the fast loop safe when the slow loop lags?** Hint:
    Helix 7-9 Hz / 200 Hz, GR00T 10 Hz / 120 Hz; S1 keeps executing the last latent with fresh proprioception; watchdog
    on latent age; asynchronous inference with queue threshold.
17. **Explain Knowledge Insulation and the failure it fixes.** Hint: action-expert gradients corrupt the VLM (robot grabs
    trash instead of following "spoon in dish"); train VLM on FAST tokens, stop gradients; 7.5x fewer steps than pi0.
18. **How much real data do you actually need?** Hint: ACT 50 demos/task; Gemini On-Device 50-100; Helix 500 h total;
    GR00T N1 88 h teleop (+827 h generated); pi0 10k+ h; SmolVLA <30k episodes; AgiBot 3,000 h - quality/diversity
    dominates raw hours.
19. **Sketch GR00T N1's data pyramid and where synthetic data paid off.** Hint: web + human video (latent actions via
    VQ-VAE), neural trajectories (video model, 10x augmentation, 105k L40 h), DexMimicGen sim (780k traj. in 11 h), real
    teleop on top; N1 with 10% real data within 3.8 points of DP on full data.
20. **Cross-embodiment: what evidence is there that other robots' data helps?** Hint: RT-1-X +50% small-data; RT-2-X 3x
    emergent; pi0.5 ablation; Gemini 1.5 Motion Transfer; Gemini On-Device 2 adapts to SO101 / Dexmate; but OXE's mixed
    frequencies / action spaces require normalization and per-embodiment heads.
21. **What is the cost structure of pretraining vs fine-tuning a VLA?** Hint: OpenVLA 64 A100 x 15 d; GR00T N1 ~50k H100
    h; LoRA on 1.4% of params matches full FT on one GPU; GR00T fine-tune needs 40 GB+, inference 16 GB.
22. **How would you deploy a 3B VLA on an industrial cell with 20 ms control period?** Hint: S1/S2 decoupling, chunking
    (K x dt must cover inference latency), TensorRT / quantization (OpenVLA 4/8-bit), Jetson Thor for GR00T N1.7, action
    queue + async inference, safety layer (EE bounds, impedance).
23. **Explain the RIPT-VLA advantage estimator and why dynamic sampling matters.** Hint: A_i = r_i - mean of others; all-
    success / all-fail groups carry zero gradient, so resample contexts; only sparse binary reward needed.
24. **How do you assess data value (diversity, redundancy, task relevance) before training?** Hint: scene/object/verb
    counts (DROID de-dup verbs -> 86 tasks), embedding-based coverage, per-environment demo saturation curves from the
    scaling law, held-out influence via ablation mixtures (pi0.5-style), reward-classifier filtering of failures.
25. **LeRobot: what would you standardize on for a data lake, and why?** Hint: LeRobotDataset v3 (chunked parquet + mp4 +
    episode metadata + stats), task strings, modality.json for GR00T; supports ACT / Diffusion / pi0.5 / SmolVLA / GR00T
    N1.7 / HIL-SERL from one format; hub-scale sharding.
26. **Why did RT-2's co-fine-tuning matter and what is its modern equivalent?** Hint: retains VQA data during fine-tuning
    -> emergent symbol/reasoning skills; today pi0.5's mixture and GR00T's frozen-VLM / KI achieve the same retention.
27. **Which numbers show Diffusion Policy is a strong baseline and where it loses to VLAs?** Hint: +46.9% over prior IL
    on 12 tasks; but GR00T N1 beats DP by 6.5-17 points in sim and 30 points on real GR-1, and OFT beats DP on LIBERO;
    DP lacks language grounding and pretraining.
28. **What went wrong in the first generation of VLAs and what fixed it?** Hint: discrete tokens crude and slow (RT-2 1-3
    Hz), no chunking, per-task fine-tunes; fixes: chunking, continuous heads, System-1/2, co-training mixtures, RL post-
    training.
29. **How do you use a simulator for data generation vs for evaluation without fooling yourself?** Hint: generation:
    MimicGen/DexMimicGen, RoboCasa (synthetic > human-only), neural trajectories; evaluation: calibrate with paired real
    runs (SimplerEnv), report correlation, keep a real held-out suite.
30. **What would you measure in a long-duration autonomy test and why?** Hint: throughput (items/hour), failure and
    intervention rate, recovery success, drift over hours (pi*0.6 18 h espresso, 59 boxes); these matter more than
    single-shot success for production.
31. **Give an example of a decision at the collection stage that changed evaluation results.** Hint: DROID's scene-
    rotation protocol -> +17 OOD points; Helix's hindsight VLM auto-labeling -> language following from 500 h; HIL-SERL
    EE-space action bounds -> tractable RL; pi0.5's subtask labels -> hierarchical inference.
32. **Where does egocentric human video fit in?** Hint: GR00T N1 latent actions from Ego4D etc.; N1.7 adds 20k h EgoScale
    with relative-EEF actions to transfer priors; Gemini 1.5 Motion Transfer; cheap diversity but needs retargeting.

---

## 6. Sources

- RT-1 site: https://robotics-transformer1.github.io/ ; paper https://arxiv.org/abs/2212.06817
- RT-2 site: https://robotics-transformer2.github.io/ ; paper https://arxiv.org/abs/2307.15818
- Open X-Embodiment: https://robotics-transformer-x.github.io/ ; https://arxiv.org/abs/2310.08864
- Octo: https://octo-models.github.io/ ; https://arxiv.org/abs/2405.12213
- OpenVLA: https://openvla.github.io/ ; https://arxiv.org/abs/2406.09246
- OpenVLA-OFT: https://openvla-oft.github.io/ ; https://arxiv.org/abs/2502.19645
- pi0: https://huggingface.co/blog/pi0 ; https://www.pi.website/download/pi0.pdf ; https://github.com/Physical-Intelligence/openpi
- FAST: https://www.pi.website/research/fast ; https://arxiv.org/abs/2501.09747
- pi0.5: https://www.pi.website/blog/pi05 ; https://arxiv.org/abs/2504.16054
- Knowledge Insulation: https://www.pi.website/research/knowledge_insulation
- pi*0.6 / RECAP: https://arxiv.org/abs/2511.14759 ; https://www.pi.website/download/pistar06.pdf
- pi0.7: https://www.pi.website/blog/pi07
- GR00T N1: https://arxiv.org/abs/2503.14734 ; GR00T repo (N1.7): https://github.com/NVIDIA/Isaac-GR00T
- GR00T N1.5 explainer: https://learnopencv.com/gr00t-n1_5-explained/ (403 in session; facts from search snippets)
- GR00T N1.6: https://research.nvidia.com/labs/gear/gr00t-n1_6/ ; WBC: https://github.com/NVlabs/GR00T-WholeBodyControl
- Gemini Robotics On-Device: https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/
- Gemini Robotics 1.5: https://arxiv.org/abs/2510.03342
- Gemini Robotics 2: https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/
- Gemini Robotics On-Device 2 model card: https://deepmind.google/models/model-cards/gemini-robotics-on-device-2/
- Figure Helix: https://www.figure.ai/news/helix
- SmolVLA: https://huggingface.co/blog/smolvla
- LeRobot: https://github.com/huggingface/lerobot ; dataset v3: https://huggingface.co/blog/lerobot-datasets-v3 ;
  HIL-SERL guide: https://huggingface.co/docs/lerobot/hilserl
- ACT / ALOHA: https://arxiv.org/abs/2304.13705
- Diffusion Policy: https://arxiv.org/abs/2303.04137
- VQ-VLA: https://arxiv.org/abs/2507.01016
- RLPD: https://arxiv.org/abs/2302.02948
- HIL-SERL: https://arxiv.org/abs/2410.21845
- iRe-VLA: https://arxiv.org/abs/2501.16664
- RIPT-VLA: https://arxiv.org/abs/2505.17016
- piRL: https://arxiv.org/abs/2510.25889
- RLinf-VLA: https://arxiv.org/abs/2510.06710
- GRAPE: https://arxiv.org/abs/2411.19309
- DROID: https://arxiv.org/abs/2403.12945
- BridgeData V2: https://arxiv.org/abs/2308.12952
- AgiBot World: https://arxiv.org/abs/2503.06669 ; https://github.com/OpenDriveLab/Agibot-World
- RoboMIND: https://arxiv.org/abs/2412.13877
- LIBERO: https://arxiv.org/abs/2306.03310
- RoboCasa: https://arxiv.org/abs/2406.02523
- SimplerEnv: https://simpler-env.github.io/ ; https://arxiv.org/abs/2405.05941
- Data Scaling Laws in IL: https://arxiv.org/abs/2410.18647

---

## 7. Uncertainties and things that could not be verified

1. **GR00T N1.6 backbone naming and dates.** NVIDIA's GEAR page says "internal Cosmos-2B VLM variant", the GitHub README
   calls the N1.6 backbone "Eagle-Block2A-2B-v2" and says N1.7 moved to Cosmos-Reason2-2B. Treat both as the same internal
   2B model family. Release reports differ (CoRL/GTC DC announcement late 2025; weights Dec 15 2025; press coverage at
   CES/CVPR 2026); use "published Dec 15 2025". N1.6 parameter count not disclosed.
2. **GR00T N1.5 language-following jump (46.6% -> 93.3%) and grounding IoU (40.4 vs 35.5)** come from search snippets of
   the model card / explainer (page returned 403); label as "reported".
3. **Open X-Embodiment institution count:** paper says 21 institutions; several summaries say 34 labs. Use 21 institutions /
   22 embodiments / 60 datasets.
4. **OpenVLA "~6 Hz on RTX 4090"** is commonly quoted from the paper but not confirmed in this session; verified figures are
   the 5 Hz (Franka tabletop) and 15 Hz (DROID) evaluation loops.
5. **RT-2 "32% -> 62%" generalization** is the commonly cited pair; the RT-2 site only says "approximately 2x".
6. **pi0.5 ablation table values** as extracted (86/83 in-dist, 94/94 OOD for full model) look column-swapped; the
   qualitative ranking (multi-environment > cross-embodiment > web data, web most important for OOD objects) is reliable.
7. **piRL numeric gains** (e.g. pi0 on LIBERO few-shot ~57.6% -> ~97.6%, pi0.5 ~77.1% -> ~98.3%) were not confirmed from the
   abstract; only "significant improvements" is verified.
8. **RIPT-VLA** appears as 97.5% (abstract) and 97.6% (project page) on the LIBERO 4-suite.
9. **HIL-SERL task count:** 13 tasks per the paper summary used here; some secondary sources cite fewer.
10. **Data-scaling-law specifics** (exact number of environments/objects, e.g. 32, and task list) not re-verified; the
    power-law finding, 40k demos / 15k rollouts and the "one afternoon, 4 collectors, ~90%" result are verified.
11. **AgiBot World trajectory count:** 1,001,552 (paper) vs 1,003,672 (GitHub Beta); both ~1.0M.
12. **RoboMIND:** an earlier version reported ~55k trajectories; the RSS 2025 version reports 107k.
13. **pi0.5 inference latency ~485 ms** is from a third-party site (ay-robots.com), unverified.
14. **pi0 flow-matching timestep schedule** (Beta-shaped, s = 0.999) and the 10-step Euler integration are from the pi0
    paper as recalled; not re-fetched in this session.
15. **RLPD hyperparameters** (critic ensemble of 10, UTD 20) are the paper's typical values, not restated in the abstract.
16. No Agile Robots-specific facts are included in this note; nothing here should be presented as company-specific.
