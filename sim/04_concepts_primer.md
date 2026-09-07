# Concepts Primer — Senior Robotic Learning Engineer @ Agile Robots

**Purpose.** A 2–3 hour read covering the concepts, formulas and numbers behind the job: architecting the pipeline that turns raw robot and human data into deployed foundation models. Grounded in the ETH coursework (hw2 control, hw3 imitation learning, hw4 RL) and four CMU 16-831 lectures (L11 advanced RL, L12 MBRL intro, L13 optimal control, L21 sim2real), plus teammate research notes under `sim/research_notes/`. Every number is cited; anything not independently verified is flagged **[unverified]**.

**How to use this.** Read chapters 1–12 once in order, then use it as a reference. Chapter 12 ("connect the dots") is the fastest pre-interview rehearsal of systems-level thinking. Formulas are given so you can derive them, not just recite them.

---

**Contents:** 1. Pipeline as one system · 2. Imitation learning · 3. VLAs & foundation models · 4. RL · 5. Model-based control & MBRL · 6. Data collection · 7. Data valuation & curation · 8. Simulation & sim2real · 9. Evaluation · 10. Deployment & MLOps · 11. Robot control fundamentals · 12. Connect the dots (15 cause-effect chains)

---

## 1. The data-to-model pipeline as one system

The job description lists six pipeline verbs — collection, generation, augmentation, annotation, valuation, evaluation — plus post-training and deployment. They are not independent workstreams; they are stages of one feedback loop, and the central skill the role tests is reasoning about how a decision at one stage propagates to another.

```
        ┌────────────────────────────────────────────────────────────────────────┐
        │                                                                        │
        ▼                                                                        │
 ┌─────────────┐   ┌───────────┐   ┌──────────────┐   ┌───────────────┐   ┌────────────────┐
 │  COLLECTION │──▶│  STORAGE  │──▶│  CURATION /   │──▶│  GENERATION /  │──▶│   TRAINING /    │
 │  teleop,    │   │  MCAP     │   │  VALUATION    │   │  AUGMENTATION  │   │  POST-TRAINING  │
 │  autonomous │   │  (edge)   │   │  dedup,       │   │  sim (MimicGen,│   │  pretrain on    │
 │  rollouts,  │   │  → zarr / │   │  quality      │   │  DexMimicGen), │   │  mixture, SFT,  │
 │  scripted   │   │  LeRobot  │   │  scoring,     │   │  domain rand., │   │  RL post-train  │
 │  policies,  │   │  v3 /     │   │  influence /  │   │  video-model   │   │  (RLPD/HIL-SERL,│
 │  egocentric │   │  RLDS     │   │  coreset,     │   │  generation    │   │  RECAP), KI     │
 │  human video│   │  (train)  │   │  mixture wts. │   │  (DreamGen)    │   │                 │
 └─────────────┘   └───────────┘   └──────┬────────┘   └────────────────┘   └────────┬────────┘
        ▲                                 │                                          │
        │                                 │        ┌─────────────────────────────────┘
        │                                 │        ▼
        │                          ┌──────┴─────────────────┐        ┌──────────────────┐
        │                          │  key decision: what to  │        │   EVALUATION      │
        │                          │  keep / weight / drop   │───────▶│  sim (SimplerEnv, │
        │                          │  (feeds forward AND     │        │  MMRV) + real     │
        │                          │  feeds back from eval)  │        │  (Wilson CI, A/B,  │
        │                          └──────────────────────────┘       │  RoboArena)        │
        │                                                              └────────┬──────────┘
        │                                                                       │
        │                                                              ┌────────▼──────────┐
        │                                                              │   DEPLOYMENT       │
        │                                                              │  export→TensorRT,  │
        │                                                              │  canary, safety     │
        │                                                              │  layer, watchdog    │
        │                                                              └────────┬──────────┘
        │                                                                       │
        │                                                              ┌────────▼──────────┐
        └──────────────────────────────────────────────────────────────│   TELEMETRY /       │
                                                                         │   FLEET FEEDBACK    │
                                                                         │  successes, failures,│
                                                                         │  interventions,      │
                                                                         │  drift, near-misses  │
                                                                         └─────────────────────┘
```

**The key decision at each stage, and how it propagates downstream:**

- **Collection.** Input device, rate, action space (absolute vs. delta), whether wrench is logged, scene/object/operator diversity. *Propagation:* rate and action space fix the deployment latency budget (§12.1); missing wrench logging makes contact failures unexplainable at evaluation; scene diversity (not demo count per scene) buys generalization — DROID's scene rotation bought +17 OOD points, while demos in one scene saturate near 50 per environment-object pair.
- **Storage.** MCAP at the edge (crash-safe, indexed) vs. LeRobotDataset v3/zarr/RLDS for training (chunked, random-access). *Propagation:* a format chosen for one stage but reused blindly at another loses random access or crash-safety.
- **Curation/valuation.** Dedup, mixture weight per source, influence-filtered episodes. *Propagation:* mixture weights shape every later epoch; Re-Mix's domain reweighting beat uniform by 38% and the hand-tuned RT-X mix by 32% — get this wrong and no amount of extra collection fixes it.
- **Generation/augmentation.** Sim/real ratio, camera-pose alignment, "digital cousin" vs. "digital twin" synthetic data. *Propagation:* co-training at ~99% sim gave +38 points real success but camera misalignment alone cost 10–25 points — a collection-stage camera-mount decision determines whether the synthetic-data investment pays off.
- **Training/post-training.** Pretrain/post-train split, mixture weights, RL post-training vs. preference optimization. *Propagation:* what is under-/over-represented in pretraining sets the ceiling for what fine-tuning can recover cheaply.
- **Evaluation.** Trial count, sim calibration (MMRV), blind/paired protocol. *Propagation:* an uncalibrated sim eval gates the wrong model into deployment; a training-set-only eval memorizes and collapses under LIBERO-PRO-style perturbation.
- **Deployment.** Latency budget vs. chunk length, safety-layer independence, canary staging. *Propagation:* if collection-time action rate and chunk length don't cover deployment inference latency, the robot stalls — the central "collection decision breaks deployment" story of this primer (§12.1).
- **Telemetry → back to collection.** Failures, interventions, near-misses, safety-filter activations are the highest-value data for the next collection round. Closing this loop — not any single stage — is what "architect the pipeline" means.

The role's real mandate: **own the contracts between these boxes** (schemas, units, rates, normalization, versioning) and **prioritize engineering investment where it most moves final model performance**.

---

## 2. Imitation learning foundations

### 2.1 Behavior cloning and covariate shift

Behavior cloning (BC) minimizes a supervised loss on expert state-action pairs:

```
min_θ  E_{(s,a)~D}[ −log π_θ(a|s) ]        (Gaussian head → L2; Laplace head → L1)
```

The problem is not the training loss — at test time the policy's own small errors move it into states the expert never demonstrated, and errors compound. Ross & Bagnell (2010) bound BC's cost by **O(ε·T²)** over horizon T (per-step error ε), vs. an interactive method's **O(ε·T)**. This T² vs. T gap is the single most important fact to derive on a whiteboard.

### 2.2 DAgger and its limits

DAgger interleaves rollouts and expert relabeling:

```
π_i = β_i·π* + (1−β_i)·π̂_i
roll out π_i, ask the expert to relabel visited states: D ← D ∪ {(s, π*(s))}
retrain on the aggregated D
```

hw3's Exercise 2 implements **HG-DAgger** (Kelly et al. 2019): a human-gated variant where the learner drives and the human takes over only when it judges the policy unsafe; only the takeover steps are recorded (with a grace period so the last chunk isn't truncated), then merged with the base dataset for retraining (`repo_hw3_imitation_learning.md` §2.8). This differs from Ross et al.'s β-mixture DAgger: no expert label is needed on every visited state (cheaper), but the aggregated data is biased toward *recovery* behavior from wherever the human intervened (narrower coverage than uniform relabeling).

**What DAgger fixes:** the state-distribution mismatch between training and rollout.
**What it does not fix:** a sub-optimal or inconsistent expert, multimodal demonstrations (still averaged by an L2/L1 loss unless the head is generative), the operational cost of an on-call expert, or the safety risk of rolling out a bad policy on real hardware (`02_interview_questions_harvested.md` §3.1).

### 2.3 Action chunking and temporal ensembling

Instead of predicting one action per observation, predict a **chunk** `a_{t:t+H}` from `o_t` and execute several steps open-loop before replanning. This divides the effective number of independent decisions by H, which is why it reduces compounding error — but it also reduces reactivity (the chunk executes "blind" to new observations for H steps).

ACT's own chunking ablation is the number to remember: **1% success at H=1 → 44% at H=100** on a real insertion task (`03_vla_and_robot_foundation_models.md` §2.7). hw3's `SO100ChunkDataset.build_valid_indices` keeps only start indices `t ∈ [start, end−H]` so every training sample has a full chunk — a direct instantiation of the same idea (`repo_hw3_imitation_learning.md` §2.4).

**Temporal ensembling** (ACT) re-queries the policy every step and blends overlapping chunk predictions for the same timestep:

```
â_t = Σ_i w_i · a_t^(i) / Σ_i w_i,     w_i = exp(−m·i)      (i=0 = oldest prediction)
```

Smaller `m` incorporates fresh observations faster; ACT uses `m=0.01`. Trade-off: smoothing across different behavioral modes can slow reaction and, at high injected latency, trigger protective stops (measured in Physical Intelligence's RTC paper). hw3's own `eval.py` runs each chunk fully open-loop with **no temporal ensembling and no early replanning** — a useful contrast with the industrial version.

Action chunking is, formally, **MPC with a receding horizon of H and no replanning until the chunk finishes** (§5.4).

### 2.4 Delta actions and why the gripper is special (grounded in hw3)

hw3's convention: `a_t = s_{t+1} − s_t`, computed offline from recorded states; the rotation delta is `q_rel = q_{t+1} ⊗ q_t*` converted to Euler; the last timestep of each episode is dropped (no successor). Critically, **the gripper action is taken from the recorded control *command*, not the joint *state***, because the jaw's position state saturates on contact (the joint stops moving even though the operator keeps commanding "squeeze harder") — the command carries the intent, the state does not. General lesson: **log both commands and states**; whichever saturates under contact is not the one to derive labels from.

Delta (vs. absolute) actions center the distribution near zero and remove dependence on absolute workspace position, conditioning the MSE/L1 loss well — at the cost of drift under integration over a long open-loop chunk. UMI's variant uses **relative-trajectory actions**: `a_{t+k} = T_t^{-1} T_{t+k}`, poses relative to the *current* EE pose (not a fixed offset), so there is no global-frame-calibration dependence at all.

### 2.5 Goal conditioning and multitask BC

hw3's multicube exercise conditions the policy on a one-hot goal (which colored cube) plus bin position, so the same observation prefix must map to different actions depending on the goal — a miniature of the VLA-scale goal-/language-conditioning problem: negative transfer between tasks, per-task sampling weights, and detecting when the conditioning signal is *ignored* (§3.6).

### 2.6 Multimodality: why MSE regression is not enough

A unimodal Gaussian/L2 head (hw3's `ObstaclePolicy`) is fine when demonstrations are consistent but **averages across modes** when they are not — e.g. an operator sometimes approaches an obstacle left, sometimes right; an L2 loss predicts "straight through the middle," wrong both ways. Three fixes dominate:

- **CVAE (ACT):** encoder `q(z|a_{t:t+H},joints)` used only at training; decoder `π(a_{t:t+H}|images,joints,z)`; loss `L1(a,â) + β·KL(q(z|·)‖N(0,I))`, β=10. At test time z=0 (prior mean), deterministic — the CVAE absorbs operator variability during training so L1 doesn't average across modes.
- **Diffusion Policy:** model `p(A_t|O_t)` with a DDPM: train by sampling noise level k, minimize `‖ε−ε_θ(O_t,A_t^0+ε_k,k)‖²`; sample by iterative denoising. Uses `T_o=2` observation frames, predicts `T_p=16` actions, executes `T_a=8`; 100-step DDPM training, 10-step DDIM inference. Native multimodality; cost is iterative-denoising latency.
- **Flow-matching (pi0, GR00T, SmolVLA):** interpolate `A^τ=τA+(1−τ)ε`, train `v_θ(A^τ,o,τ)` to predict velocity `u=ε−A`, loss `‖v_θ−u‖²`; inference integrates the ODE with Euler steps. pi0 uses 10 steps; GR00T N1's DiT head uses K=4 — fewer steps than DDPM at comparable quality, hence the industry's convergence on flow matching for action heads.

### 2.7 ACT vs. Diffusion Policy vs. flow-matching: when to pick each

| | ACT (CVAE) | Diffusion Policy | Flow matching |
|---|---|---|---|
| Multimodality | via CVAE latent, deterministic at test | native, iterative denoising | native, ODE integration |
| Inference cost | one forward pass | K denoising steps (10–100) | few Euler steps (4–10) |
| Best fit | consistent demos, tight latency | rich multimodal behavior | large VLA backbones — quality + speed |

### 2.8 hw3 → industrial practice

| hw3 (SO-100/SO-101 in MuJoCo) | Industrial equivalent |
|---|---|
| Keyboard teleop → mocap target, fixed 10 Hz | Leader arm / VR / UMI, 15–50 Hz, per-frame timestamps, latency measured |
| `ZarrEpisodeWriter`, chunk 12 rows, Blosc zstd | Diffusion-Policy zarr layout / LeRobot v3 parquet+MP4 shards / MCAP at the edge |
| `discard_episode()` truncates arrays (retake leaves no trace) | Keep every episode, flag `success=False` — DROID kept ~16k failed alongside 76k successful trajectories |
| `a_t = s_{t+1} − s_t`, gripper from ctrl command | Canonical per-embodiment action spec (OXE 7-D EE), UMI relative-trajectory actions |
| `build_valid_indices` sliding-window chunks | `delta_timestamps` windows (LeRobot), H=8–50 |
| DAgger takeover in `dagger_eval.py` | RaC (recovery+correction), verifier-curated rollouts, fleet interventions |
| `eval.py`, 100 seeded episodes, 800-step cap | Sim + real A/B with Wilson CIs, sequential tests (STEP), RoboArena pairwise ranking |

(Full table: `04_data_collection...md` §3.14.)

---

## 3. VLAs and robot foundation models

### 3.1 The architecture that converged (2024–2025)

Nearly every current VLA follows the same template: a pretrained **VLM backbone** (PaliGemma 3B, Llama-2 7B, Eagle/Cosmos ~2B) fused with a smaller **action expert** (100M–300M params) trained with flow matching or diffusion, emitting **action chunks of 8–50 steps** at 10–50 Hz control, with a slower "System 2" language loop underneath at 5–10 Hz (System 1/2 split, §3.7).

### 3.2 Timeline and the numbers that matter

| Model | Date | Key facts |
|---|---|---|
| RT-1 | Dec 2022 | 130k episodes, 700+ tasks, 13 robots; 35M params; 3 Hz; 97% seen / 76% unseen |
| RT-2 | Jul 2023 | PaLI-X 55B co-fine-tuned on web VQA + robot data; ~2× generalization, 3× emergent skills |
| Open X-Embodiment | Oct 2023 | 1M+ trajectories, 22 embodiments, 60 datasets; RT-1-X +50% small-data, RT-2-X 3× emergent |
| OpenVLA | Jun 2024 | 7B (Prismatic VLM: DINOv2+SigLIP → Llama-2 7B); 970k episodes; beats RT-2-X by 16.5% absolute |
| OpenVLA-OFT | Feb 2025 | parallel decoding + continuous L1 chunking; LIBERO 76.5%→97.1%; 26× throughput |
| pi0 | Oct 2024 | PaliGemma 3B + 300M flow expert; 50-step/50 Hz chunks; ~10k h, 7 configs, 68 tasks |
| pi0-FAST | Jan 2025 | DCT+BPE tokenizer, ~30–60 tokens/chunk (~10× compression); 5× cheaper training |
| pi0.5 | Apr 2025 | ~400 h mobile-manip data; ~100 environments ≈ in-home baseline; hierarchical subtask→action |
| pi*0.6 (RECAP) | Nov 2025 | value fn over demos+rollouts+interventions; espresso throughput 5→18+/h |
| pi0.7 | Apr 2026 | steerable generalist distilled from RECAP specialists; cross-embodiment laundry |
| GR00T N1 | Mar 2025 | 2.2B; dual VLM (10 Hz) + DiT (120 Hz, K=4); 827h neural traj. from 88h teleop |
| GR00T N1.7 | 2026 | 3B, Cosmos-Reason2-2B backbone; +20k h EgoScale human video |
| Gemini Robotics 2 | Jul 2026 | whole-body humanoid control; new embodiment in <200 examples |
| Helix (Figure) | Feb 2025 | S2 7B @ 7–9 Hz, S1 80M @ 200 Hz; only ~500 h teleop (<5% of prior VLA datasets) |
| SmolVLA | Jun 2025 | 450M; <30k community episodes; ~78% real SO-100 success |

(Full detail and every source URL: `03_vla_and_robot_foundation_models.md` §2, §4, §6.)

### 3.3 Tokenization: the lever that mattered more than backbone size

OpenVLA-OFT's jump from 76.5%→97.1% on LIBERO came almost entirely from changing the *action representation* — parallel decoding of continuous chunks with an L1 loss, not autoregressive one-token-per-dimension decoding — with **26× action-generation throughput** and **3× lower latency**, on the *same* backbone (`03_vla_and_robot_foundation_models.md` §2.1). Concrete evidence that engineering investment in action representation beats blind scaling.

- **Binning (RT-2, OpenVLA):** 256 uniform bins per action dimension, 7 tokens/timestep; a 50-step chunk needs 350 sequential autoregressive tokens — too slow, and consecutive binned tokens are highly correlated, so each token carries little learning signal.
- **FAST (Physical Intelligence, Jan 2025):** per-dimension DCT of the quantile-normalized chunk → quantize → BPE merge → ~30–60 tokens per chunk (~10× compression vs. binning). Trains ~5× cheaper than diffusion pi0; decoding is still autoregressive so slower than flow matching at inference.
- **Knowledge Insulation (May 2025):** train the VLM backbone on FAST tokens (next-token prediction) while stopping the continuous action expert's gradient from flowing into the VLM. Fixes a training-dynamics problem: gradients from the continuous expert were corrupting the VLM's language representations. Result: **7.5× fewer training steps** than pi0 to reach comparable quality.

### 3.4 Co-training and mixture weights are a collection-plan decision

RT-2's co-fine-tuning kept web VQA examples in the batch to retain semantic grounding — ~2× generalization, 3× emergent-skill gains over robot data alone. pi0.5's ablation is the granular version: **removing web data hurts OOD-object generalization most; removing cross-embodiment/multi-environment robot data hurts everywhere** (`03_vla_and_robot_foundation_models.md` §3.6). This is not a training-time hyperparameter search in isolation — it is a statement about what the *collection* plan needs to cover.

### 3.5 RL post-training of VLAs

RL now works on real robots and on 7B-parameter VLAs:

- **HIL-SERL** (RLPD + human corrections + learned binary reward classifier): ~100% success on 13 contact-rich tasks in 1–2.5 h of on-robot training, vs. 49.7% for HG-DAgger, 1.8× faster cycle time — the number to cite for "how would you close the BC→deployable gap on a contact-rich task."
- **RIPT-VLA**: sparse binary reward + leave-one-out (RLOO-style) advantage; pushes OpenVLA-OFT to 97.5% on LIBERO, rescues a 1-demo SFT model from 4%→97% in 15 iterations.
- **pi*0.6 / RECAP**: a value function trained on demos + autonomous rollouts + teleoperated interventions; the policy is conditioned on advantage rather than filtering out failures — doubles throughput and halves failure rate on the hardest tasks. The *foundation-model-scale, offline* analogue of HIL-SERL's *on-robot, online* recipe (§7.5).

### 3.6 Why VLAs ignore language, and how to test it

VLA policies can learn to ignore the language instruction and act on visual cues alone (Label Studio's survey of 1,228 papers) — instruction augmentation moved one task from 0%→90% by diversifying phrasing during training (`02_interview_questions_harvested.md` §2). **Test:** corrupt the instruction at inference and watch whether the output changes. **Fix:** relabel trajectories with diverse language during curation — a curation-stage fix for a training-stage symptom.

### 3.7 System 1 / System 2 and asynchronous inference

Splitting a slow semantic-reasoning loop from a fast control loop recurs across Helix (7B @ 7–9 Hz / 80M @ 200 Hz), GR00T (VLM ~10 Hz / DiT 120 Hz), and pi0.5 (decode a language subtask sequence, then flow-match 50 joint-space actions). **Asynchronous inference** (SmolVLA, openpi) overlaps computing chunk t+1 with executing chunk t, triggering a new inference call once the remaining queue drops below a threshold — hiding 100–500 ms of model latency behind a 20–50 ms control loop (§10.1–10.2).

---

## 4. RL for robotics

### 4.1 MDPs, dynamic programming, and where hw4 fits

A Markov Decision Process is `(S, A, P, r, γ)`. Value iteration and policy iteration (hw4's first exercise) are the exact tabular solutions when `S`, `A` are small and `P`, `r` are known — the ground truth against which every approximate method (DQN, PPO, SAC) is judged.

### 4.2 DQN

Bellman optimality: `Q*(s,a) = Σ_{s',r} p(s',r|s,a)[r + γ·max_{a'} Q*(s',a')]`.

```
DQN loop:
  a = ε-greedy(Q_φ(s,·)); observe (s,a,s',r); push to replay buffer D
  sample minibatch; target y_i = r_i + γ·max_{a'} Q_{φ⁻}(s'_i, a')   (target network φ⁻, 0 if terminal)
  loss L(φ) = Σ_i (Q_φ(s_i,a_i) − y_i)²; semi-gradient step
  every C steps: φ⁻ ← φ
```

Two stabilizers: the **replay buffer** (breaks temporal correlation, reuses samples) and the **target network** (a slowly moving regression target — without it the bootstrap target moves with every gradient step and training oscillates or diverges) (`lecture_L11_advanced_rl.md` §3.2). **Double DQN** decouples action *selection* (online net) from action *evaluation* (target net) to reduce the `max` operator's overestimation bias: `y_i = r_i + γ·Q_{φ⁻}(s'_i, argmax_{a'} Q_φ(s'_i,a'))`.

ETH hw4 `ex2_dqn_config.py`: `γ=0.99, buffer_size=10000, minimal_size=500, batch_size=64, num_episodes=500, lr=1e-3, ε=0.03, target_update=10, hidden_dim=128`.

### 4.3 Policy gradient and actor-critic

```
J(θ) = E_{τ~p_θ}[ Σ_t r(s_t,a_t) ]
∇J = E_{τ~p_θ}[ R(τ) · Σ_t ∇log π_θ(a_t|s_t) ]                (REINFORCE, log-derivative trick)
```

Because the trajectory-distribution term `p(s_1)·∏ p(s_{t+1}|s_t,a_t)` doesn't depend on θ, the *unknown dynamics drop out of the gradient* — this is why policy gradient is model-free. Variance reduction: replace the full-trajectory return with reward-to-go `Q̂(s_t,a_t)=Σ_{t'≥t} r_{t'}` (causality — actions can't affect past reward) and subtract a state-dependent baseline `b(s_t)` (unbiased, since `E_{a~π}[∇log π(a|s)]=0`).

Actor-critic replaces the Monte-Carlo return with a learned critic and a one-step TD advantage:

```
A_hat(s,a) = r + γ·V_φ(s') − V_φ(s)
```

**GAE** interpolates bias and variance with `λ`:

```
δ_t = r_t + γV(s_{t+1}) − V(s_t)
A_t^GAE = Σ_{l≥0} (γλ)^l · δ_{t+l}          (λ=0 → low-variance biased TD; λ=1 → unbiased high-variance MC)
```

### 4.4 PPO — the workhorse for robot learning

Motivation chain: plain policy gradient is a Euclidean-constrained first-order step, the wrong geometry (Peters & Schaal's LQR example: the vanilla gradient shrinks exploration variance before improving the gain). **NPG** constrains in *policy* space via the Fisher information matrix: `θ' = θ + α·F⁻¹∇J(θ)`. **TRPO** turns the performance-difference identity `J(θ')−J(θ) = E_{τ~p_θ'}[Σ_t γ^t A^{π_θ}(s_t,a_t)]` into an importance-sampled surrogate under a KL trust-region constraint — but solving it needs conjugate-gradient + line search, slow and awkward with shared actor-critic parameters. **PPO** replaces the hard constraint with a clipped surrogate ordinary Adam can optimize over multiple epochs of the same batch:

```
r_t(θ') = π_θ'(a_t|s_t) / π_θ(a_t|s_t)
L^CLIP(θ') = E_t[ min( r_t·A_t,  clip(r_t, 1−ε, 1+ε)·A_t ) ],   ε = 0.2 "works well"
```

**Why min AND clip:** the clipped term alone gives zero gradient when the ratio moves in the *harmful* direction (e.g. `r_t≪1` while `A_t>0` — the new policy made a good action much less likely, and clip would silently accept it). `min` keeps the unclipped, lower value active in exactly those cases, so the gradient still corrects it (`lecture_L11_advanced_rl.md` §2, S21–S22).

ETH hw4 `ex3_ppo_config.py`: `n_steps=2048, mini_batch_size=1024, n_epochs=10, γ=0.99, gae_lambda=0.95, clip_ratio=0.2, entropy_coeff=0.005, lr=3e-4, target_kl=0.01, max_grad_norm=0.5, MLP=[256,128,128]`.

### 4.5 SAC — off-policy, continuous control

```
J(π) = Σ_t E_{(s_t,a_t)~ρ_π}[ r(s_t,a_t) + α·H(π(·|s_t)) ]         (max-entropy objective)
```

Twin critics regress toward `y = r + γ(1−done)[min_i Q_{φ_i'}(s',a') − α·log π_θ(a'|s')]`; the actor minimizes `E[α·log π_θ(a|s) − min_i Q_{φ_i}(s,a)]` via the reparameterization trick through a tanh-squashed Gaussian; temperature α is auto-tuned toward a target entropy `H_target = −dim(A)`. ETH hw4 `ex4_sac_config.py`: `replay_size=1e6, batch_size=1024, γ=0.99, τ=0.005, lrs=3e-4, init_alpha=0.2`.

### 4.6 On-policy vs. off-policy, and the "sample efficiency ≠ wall-clock efficiency" claim

CMU L11's sample-efficiency ordering (most→least efficient): model-based shallow RL > model-based deep RL > off-policy Q-learning > actor-critic > on-policy policy gradient > evolutionary methods. **But: "more efficient does not necessarily mean shorter wall-clock time,"** because sample generation might be extremely cheap (a GPU-parallel simulator). This is *the* practical reason PPO dominates sim-to-real robot learning despite being the least sample-efficient family: with thousands of parallel environments, PPO's fresh-batch requirement is cheap and its stability/parallelism dominate. Where samples are expensive (real hardware), the ranking flips toward off-policy actor-critic (SAC) or model-based methods.

### 4.7 RL fine-tuning of imitation-learned policies

This is the direct bridge between IL (§2) and RL (§4) for the job's "post-training" responsibility. The RLHF template (a frozen reference policy, a reward/preference model, PPO-Clip with a KL penalty to the reference: `reward = r_θ(y|x) − λ_KL·D_KL(π_PPO‖π_base)`) ports directly to robot policies: a BC/VLA checkpoint as the frozen reference, a reward from a success detector or learned classifier, PPO-Clip with a KL anchor to prevent drifting off the demonstration manifold and forgetting pretrained skills (`lecture_L11_advanced_rl.md` §5 Q16). Concrete implementations: **iRe-VLA** alternates online RL (action-head-only) with SFT on successful trajectories to keep a 7B VLA stable; **RIPT-VLA** and **piRL** (Flow-Noise/Flow-SDE tricks to get tractable log-likelihoods for flow-matching action heads) are the flow-policy-specific versions (`03_vla_and_robot_foundation_models.md` §2.8, §3.8).

---

## 5. Model-based control and MBRL

### 5.1 The unifying framing

CMU L12/L13's central claim: **"MBRL is basically optimal control with an unknown model."** Both solve the same constrained trajectory-optimization problem:

```
min_{x_{1:T},u_{1:T}}  Σ_t c_t(x_t,u_t)   s.t.  x_{t+1}=f_t(x_t,u_t),  x_t∈X_t,  u_t∈U_t
```

The only difference is whether `f` is known, identified, or learned. Open-loop trajectory optimization (planning) produces `x_{1:T}, u_{1:T}` handed to a feedback tracker; closed-loop policy optimization finds `u=π(x)` directly (`lecture_L12_mbrl_intro.md` §3.2).

### 5.2 Stability, ISS, and why exponential stability is what you want

Definitions form a hierarchy: **stable** (nearby starts stay nearby forever) ⊂ **asymptotically stable** (+ converges) ⊂ **exponentially stable** (converges at rate `≤α‖x(0)‖e^{−βt}`). For linear systems the last two coincide. Exponential stability implies **Input-to-State Stability (ISS)**: with a bounded disturbance the state converges to an error ball whose size scales with the disturbance bound, rather than diverging — this is why exponential stability, not merely asymptotic, is the industry bar (`lecture_L12_mbrl_intro.md` §3.3).

Worked example: `ẋ=u`, `u=−Kx` (proportional control) gives `V=½xᵀx`, `V̇=−xᵀKx ≤ −2λ_min(K)V`, hence exponentially stable if K≻0. A double integrator `ẍ=u` needs a **derivative** term (`u=−x−2ẋ`, critically damped) — proportional-only control (`u=−x`) gives an undamped oscillator, only marginally stable.

### 5.3 LQR

```
min_u J = ∫₀^∞ (xᵀQx + uᵀRu) dt   s.t.  ẋ = Ax + Bu
u* = −K*x,   K* = R⁻¹BᵀP,   AᵀP + PA + Q − PBR⁻¹BᵀP = 0     (algebraic Riccati equation, P≻0)
```

Under stabilizability of `(A,B)` and detectability of `(A,Q^{1/2})`, `A−BK*` is Hurwitz — LQR is simultaneously *optimal* and *stabilizing*. Discrete-time finite-horizon LQR is a Riccati **backward recursion** returning a full sequence of **feedback gains**, not just an action sequence — this is why an LQR/TVLQR tracker wrapped around a planned trajectory is the standard way to execute an open-loop plan robustly (`lecture_L13_optimal_control.md` §3.4).

### 5.4 MPC, iLQR/DDP, and sampling-based MPC

**MPC** solves an H-step problem at every tick from the current measured state, executes only the first action, and re-solves at t+1 — this is what turns an open-loop plan into feedback (bounds model-error accumulation to one step instead of H). A better terminal cost-to-go `V_t` (from a learned value function, exactly the object hw4's critics estimate) lets you shorten H.

**iLQR/DDP:** affinize dynamics/quadratize cost around the *current trajectory* (not a fixed equilibrium), solve by one Riccati backward pass, then **forward-simulate the resulting feedback law on the real nonlinear dynamics** — this self-corrects linearization error within the same iteration, which is why iLQR is fast and robust. Complexity is *linear in horizon* (vs. cubic-in-horizon for a dense QP). DDP keeps second-order dynamics terms (`∇²f_t`) for quadratic convergence near the optimum; iLQR drops them (Gauss-Newton-like, cheaper).

**Sampling-based MPC (MPPI/CEM/CMA-ES):** sample N control sequences, roll out on the (possibly non-differentiable, possibly learned/neural) dynamics, weight, update the sampling distribution. MPPI weight: `w^(i) = softmax(−C^(i)/λ)`. CMU L13's benchmark number: **8192 samples, H=40, ~80 Hz on a laptop GTX 1660 Ti** (`lecture_L13_optimal_control.md` §4). No gradients needed, embarrassingly GPU-parallel — the natural fit for contact-rich or learned dynamics.

### 5.5 When to prefer MPC/LQR over a learned policy

L12's decision rule, stated as a question: "for this task, which is easiest to learn — the value, the policy, or the model?" For free-space robot motion the rigid-body model is essentially known → model-based control (IK, MPC) wins. For contact-rich insertion, the model (friction, compliance, discontinuities) is hard, but a policy mapping wrench+pose to a small corrective motion can be simple → policy learning (often as a **residual** on top of a model-based controller) wins. **Residual RL** (`u' = π_H(s) + π_θ(s)`, hand-engineered controller plus learned residual, only the residual stored in replay) reached higher return than pure RL within ~3K timesteps on a real Siemens block-insertion rig (`lecture_L12_mbrl_intro.md` §3, S19) — this is the concrete evidence for "don't learn what you can model, learn only the residual."

**CAJun** (hierarchical: RL sets high-level centroidal targets, a QP-based MPC computes ground-reaction forces) beat end-to-end RL on data efficiency (20 min training vs. much more), robustness, and needed "little domain randomization" — because the low-level model-based controller absorbs the exact part of the sim-real gap that RL would otherwise have to learn to survive (`lecture_L21_sim2real.md` §2, S40–41).

---

## 6. Data collection systems

### 6.1 The four teleop families

| Family | Examples | Mechanism | Throughput/cost anchor |
|---|---|---|---|
| Joint-space leader-follower | ALOHA, GELLO | follower tracks leader joint vector 1:1, no IK | ALOHA <$20k station; 50 demos/task in 10–20 min |
| Task-space device | VR controller, spacemouse | device emits SE(3) target, damped-least-squares IK: `Δq = Jᵀ(JJᵀ+λ²I)⁻¹Δx` | spacemouse weak on rotation-heavy contact tasks |
| Hand-held end-effector | UMI | no robot in the loop; SLAM/IMU recovers device SE(3) trajectory | UMI: 1,400 episodes in 12 person-hours (~117/h), $73 BOM |
| Vision/VR hand retargeting | AnyTeleop, Open-TeleVision | optimize `q*=argmin_q Σᵢ‖fᵢ(q)−α·xᵢ‖²+λ‖q−q_prev‖²` | dexterous hands/humanoids |

(Source: `04_data_collection_teleop_egocentric.md` §2.1, §3.1.)

### 6.2 Throughput economics

Industry order-of-magnitude estimates **[industry estimate]**: 20–40 usable episodes/h for simple pick-place, 10–20/h multi-step, 2–4/h hard bimanual; 10–30% QA rejection; cost/episode ≈ `(wage + station + QA overhead) / (rate × (1−rejection))`. At $40/h and 30 usable/h, 50k episodes ≈ $67k labour (`04_data_collection...md` §2.4, §3.13).

### 6.3 Egocentric human data

Human video scales collection without a robot in the loop but introduces an **embodiment gap**: hands vs. grippers, head-mounted vs. fixed cameras, 21-landmark hand tracking vs. 1-DoF grippers. Bridges: HaMeR/MANO or on-device tracking (Aria MPS, Apple Vision Pro) for hand pose, wrist-relative coordinate frames, masking hands/arms in both domains (EgoMimic), matching camera placement between robot and glasses. **EgoMimic's core economic argument: 1 h of Aria hand data + 2 h of robot data beats 3 h of robot data alone (+34–228%)** — this is the number that justifies investing in egocentric collection at all (`04_data_collection...md` §1 bullet 4, §3.8).

### 6.4 Formats and the record/train split

**Record** with an append-only, crash-safe, indexed, multi-schema container (MCAP — default rosbag2 storage since ROS 2 Iron) so a power loss costs seconds, not the session. **Train** from a random-access, chunked, compressed store: zarr (hw3, Diffusion Policy), HDF5 (robomimic), RLDS/tfrecord (OXE, DROID), or **LeRobotDataset v3** (chunked Parquet for low-dim data + concatenated MP4 shards for pixels + relational episode metadata) — v3 replaced v2's one-file-per-episode layout because it hit filesystem/Hub limits at millions of episodes (`04_data_collection...md` §3.10, §2.5). Storage arithmetic: raw 640×480 RGB @30Hz ≈ 100 GB/h/camera; AV1-compressed (LeRobot's default codec) ≈ 0.9 GB/h/camera — a ~110× reduction.

### 6.5 Synchronization

Every sample needs a sensor-native timestamp (not just receive time). Hardware-triggered cameras timestamp at trigger+exposure/2 (mid-exposure for rolling shutter); multi-host rigs use PTP against a grandmaster clock. UMI's alignment rule: **align every stream to the highest-latency stream (usually the camera)**, and measure that latency empirically (QR-code-on-screen timing test), not by assumption. Numerically: at 50 Hz control, a 20 ms label skew is already a full timestep — the policy silently learns to act on the *previous* state (`04_data_collection...md` §3.11).

### 6.6 Quality signals collectible without a policy in the loop

Per-episode telemetry: action-limit saturation rate, log-dimensionless jerk (LDLJ, smoothness), gripper chatter (open/close transitions per second), static/stalling fraction. A 2026 closed-loop QA system (DQAF) scored episodes 0–10 and, with post-episode natural-language operator feedback, raised operator success from 66.7%→93.3% and caught 85.7% of failures (`04_data_collection...md` §2.4, `05_data_valuation_curation.md` §2.5). §7.4 shows how these same signals feed *valuation*, not just QA.

### 6.7 Idle segments and the "do nothing" bias

If an operator pauses for 3 s at 50 Hz, that's 150 near-zero-action frames at nearly the same state; under an MSE loss the policy at that state regresses toward zero velocity, which can manifest as *stalling in deployment* (a mode-averaging failure, not a bug). hw3's README warns of exactly this. Practical filter: flag `t` idle if `‖a_t‖<ε` for ≥k consecutive steps, then down-weight or drop — but keep the first/last few frames of each run so intentional pauses (e.g., right before a grasp) survive (`repo_hw3_imitation_learning.md`, `04_data_collection...md` §3.4).

### 6.8 Should failed episodes be kept?

**Yes, always flag and keep them.** hw3's `discard_episode()` truncates a retake so it leaves no trace — this is the *opposite* of industrial practice. DROID recorded ~16k unsuccessful trajectories alongside 76k successes, kept but excluded from the headline count; failures are the raw material for offline RL, reward-model training, verifiers, and recovery-data generation (RaC) (`04_data_collection...md` §3.6).

---

## 7. Data valuation and curation

### 7.1 The two families of valuation tools

**Counterfactual retraining** (leave-one-out, Data Shapley) directly measures "what would the model do without this sample," but costs hundreds to thousands of retraining runs. **Gradient-based approximations** (influence functions, TracIn, TRAK, DataInf, EK-FAC) cost roughly one extra training run by linearizing the effect instead of retraining (`05_data_valuation_curation.md` §1 bullet 1).

### 7.2 Influence functions

```
θ̂_{ε,z} = argmin_θ (1/n)Σᵢ L(zᵢ,θ) + ε·L(z,θ)
I_up,params(z) = dθ̂_{ε,z}/dε|_{ε=0} = −H⁻¹∇_θL(z,θ̂)                          (H = mean training Hessian)
I_up,loss(z,z_test) = −∇L(z_test)ᵀ H⁻¹ ∇L(z)
removing z:  ΔL(z_test) ≈ −(1/n)·I_up,loss(z,z_test)
```

Never form H explicitly — solve `Hv=∇L(z_test)` via conjugate gradient or LiSSA using Hessian-vector products, with damping since H is indefinite for non-convex nets. **Caveats to state unprompted:** fragile for deep nets (Basu et al. 2021); practically approximates the *proximal Bregman response function*, not true leave-one-out retraining (Bae et al. 2022); and — robotics-specific — **influence on BC loss says nothing about closed-loop success under distribution shift**; you need influence on *return*, not loss (§7.5).

**TracIn** replaces the Hessian with the identity, summing gradient dot products over saved checkpoints weighted by learning rate — cheapest, no Hessian inversion. **TRAK** linearizes the model and randomly projects gradients, ~100× cheaper than comparably accurate retraining-based methods (17 h vs. 125 GPU-days on BERT) — the accuracy/cost sweet spot for curation at scale.

### 7.3 Data Shapley and Beta Shapley

```
ψ_shap(z*) = (1/n) Σ_{j=1}^n Δ_j(z*),    Δ_j(z*) = average marginal contribution at cardinality j
```

Exact computation needs 2ⁿ retrainings; Monte-Carlo needs hundreds to thousands, which is only feasible with a cheap surrogate utility — for robot demos the utility (success rate) requires *rollouts*, making exact Shapley impractical beyond toy scale. This is precisely why CUPID's influence-on-return (§7.5) is the tractable substitute.

### 7.4 Coresets and active learning

**k-center greedy** (2-approximation): iteratively add the point farthest (in feature space) from the current set. **CRAIG/facility-location**: choose a weighted subset whose *gradient* matches the full-dataset gradient — submodular, `(1−1/e)` greedy guarantee. **BALD**: `a(x) = H[y|x,D] − E_θ H[y|x,θ]` — mutual information between label and parameters, isolating *epistemic* disagreement (models disagree) from aleatoric noise (intrinsic ambiguity). Robotics translation: uncertainty = ensemble disagreement of a policy/value function on candidate scenes; diversity = k-center over scene embeddings; the acquisition question is "which environment/object next."

**Caveat that survives every benchmark:** at moderate pruning ratios sophisticated selectors barely beat random; at aggressive ratios, "hard-example" selectors (GraNd, Forgetting) can *underperform* random by over-sampling outliers. Always A/B against random at the same budget.

### 7.5 Robot-specific: from BC-loss influence to closed-loop return

Loss-influence tells you how a demo affects held-out *loss*; it does not tell you how it affects *task success*. **CUPID** (CoRL 2025) closes this gap by combining a REINFORCE-style policy-gradient identity with TRAK-based parameter influence to estimate influence on *return*:

```
Ψ_π-inf(ξ) = dJ(π_θ)/dε = −∇_θJᵀ H_bc⁻¹ ∇_θℓ_traj(ξ)
           = E_τ[ (R(τ)/H) Σ_{(s',a')∈τ} Σ_{(s,a)∈ξ} Ψ_a-inf((s',a'),(s,a)) ]     (R ∈ {−1,+1} from m rollouts)
```

CUPID trains SOTA diffusion policies on RoboMimic with **under 33% of the data**, +38% on a Figure-8 rope task by filtering negative-influence demos. **ATHENA** (2026) scales the same idea to billion-parameter VLAs with a ~313× speedup via Kronecker-structured projections.

**DemInf** (RSS 2025) is the cheap, policy-free alternative: mutual information `I(S;A) = H(A) − H(A|S)` — rewards action *diversity* while penalizing actions unpredictable given the state (noise, hesitation), estimated with a k-NN (KSG) estimator on VAE latents. +5–10% on RoboMimic with no rollouts needed.

### 7.6 RECAP as the industrial closure of this loop

RECAP does not discard failures or filter hard. It trains a value function over *all* experience — demos, autonomous rollouts, expert interventions — labels every action with an advantage, and conditions the VLA on high advantage at inference: "valuation" as a continuous, deployment-fed loop, not a one-time offline filter. Espresso throughput went from 5→18+ successes/h, >90% success sustained over 18 h.

### 7.7 Mixture optimization: Re-Mix

`min_θ max_{α∈Δᵏ} Σᵢ αᵢ·[excess BC loss on domain i]` — Group-DRO on *excess* loss up-weights domains the policy can still improve on, down-weights trivial and hopeless ones. Robotics-specific fixes: normalize actions **per domain** (unnormalized units let one domain dominate — a toy experiment swung a noise domain's weight from 0.943 to 0.158 by normalization convention alone), discretize actions for a comparable cross-entropy loss, and use aggressive early stopping on the reference model (small datasets memorize fast, zeroing the excess-loss signal). Result: +38% over uniform, +32% over the hand-tuned RT-X mixture.

### 7.8 Scaling laws — the number that reframes every collection budget

Diversity beats volume, quantitatively: generalization follows an approximate power law in the **number of distinct environments and objects**, and demos per environment-object pair saturate around **~50**. The recipe — 32 environments × 1 unique object each × 50 demos, collected by 4 people in one afternoon with a UMI rig — achieved **85–92.5% success in unseen environments with unseen objects** (`05_data_valuation_curation.md` §2.5, §3.14). Practical translation: budget collection by *number of distinct scenes/objects*, not by hours, and stop a scene once its per-configuration demo count crosses ~50.

---

## 8. Simulation and synthetic data, sim2real, real2sim

### 8.1 The reality gap, formally

```
G_dyn = E[ D(P_real(·|s,a) ‖ P_sim(·|s,a)) ]           (dynamics gap)
G_perf = | J_sim(π) − J_real(π) |                        (performance gap — what you ultimately care about)
```

**Parametric mismatch:** right structural model `f`, wrong parameters `e` (mass, friction, gains, delays) — fixable by system identification or DR. **Non-parametric mismatch:** `f_sim` omits a term entirely (`f_real = f_sim + d`, e.g. cable drag, deformables) — no value of `e` fixes this; you need a richer simulator, a learned residual model, or online disturbance estimation.

### 8.2 Domain randomization as an approximation of robust control

```
θ* = argmax_θ  E_{e~p(e)} E_{τ~p(τ|θ,e)}[ Σ_t γ^t r_t ]
```

The policy never observes `e`; it optimizes *expected* return over `p(e)`, not the worst case (`max_θ min_e J`) — hence "approximation" of robust control. `p(e)`'s support must cover `e_real` or transfer fails outright; wider `p(e)` trades peak performance for robustness (CAJun's "little domain randomization" is an *advantage* precisely because heavy DR costs performance).

**DR is not data augmentation.** Augmentation perturbs a *fixed labeled dataset* (`(o,y)→(T(o),y)`, label unchanged) to regularize a supervised model. DR perturbs the *MDP itself* — trajectories and rewards change with `e`. ROSIE/GenAug are augmentation (actions/physics unchanged); MimicGen is neither, since it *re-executes* transformed trajectories through the physics engine and filters by success.

Published DR ranges (interview anchors): ABS (Go1 legged locomotion): friction U(0.4,1.1), added mass ±1.5 kg, control delay via ERFI; H2O (H1 humanoid): friction U(0.2,1.1), link mass 0.7–1.3×, gains 0.75–1.25×, **control delay 20–60 ms**, pushes every 5 s at 0.5 m/s.

### 8.3 Automatic domain randomization (ADR)

ADR (OpenAI 2019) grows a per-parameter range only when the policy is already succeeding at its current boundary (buffered performance ≥ threshold → widen; ≤ threshold → shrink), tracked by an **entropy** metric `H(φ) = (1/d)Σᵢ log(φᵢ^H − φᵢ^L)`. Result: a fully scrambled Rubik's cube solved 20% of the time (vs. **0%** for manually tuned DR), after ~13,000 simulated years of training. Takeaway: the *range* is a trained object, not a hand-picked one, given enough compute.

### 8.4 Demo augmentation: ~200 demos into 50,000

**MimicGen** splits a source demo into object-centric subtask segments; for a new object pose it applies the rigid SE(3) transform `T_obj^new · (T_obj^src)⁻¹` to each segment, executes it in the simulator, and keeps the episode only if it succeeds. Result: **<200 human demos → 50,000+ demos across 18 tasks**. **DexMimicGen** extends this to bimanual/dexterous tasks: **60 source demos → 21,000**, real can-sorting **0%→90%**. Physics respects the simulator (unlike augmentation); the generation success rate itself becomes a data-quality knob.

### 8.5 Digital twins vs. digital cousins

A **twin** reproduces one exact real scene (RialTo: 3D scan → Isaac Sim, ~15 min per scene). A **cousin** preserves affordances but not the exact instance (ACDC: caption with GPT-4o, segment, match an asset library, place). Cousins win for *training* robustness — **90% vs. 25% zero-shot sim-to-real on cabinet opening** — because training on a *neighborhood* of the real scene is DR in asset space, while a point-estimate twin overfits. Twins still matter for **evaluation** (SimplerEnv) and RL robustification (RialTo), where matching the exact deployment scene is the goal.

### 8.6 Sim-and-real co-training

The number to memorize: co-training with sim data raised average real-world success **45.3%→81.1% (+38 points)**, best mixing ratio ~**99% sim**. Two critical caveats: **camera-pose misalignment costs 10–25 points**, and — the counterintuitive finding — **photorealism was found not to matter**. Synthetic-data engineering effort should go to task/camera alignment, not rendering quality.

### 8.7 Video world models as a data source (DreamGen)

Pipeline: (1) LoRA-fine-tune a video diffusion model on the robot's own videos; (2) prompt with an initial frame + language to synthesize videos of *new* tasks/environments; (3) label pseudo-actions with an inverse dynamics model; (4) train on these "neural trajectories," optionally mixed with real data. Real humanoid success on unseen behaviors: **0%→43.2%** (seen env), **28.5%** (unseen), from 22 new verbs in 10 new environments. Quality gate: physics-alignment score only ~55–65% — filtering matters, and this method suits *behavior/environment generalization*, not contact-precision tasks.

### 8.8 Contact-rich manipulation transfers worse than locomotion

Locomotion transfers well: small perception gap, simple ground-contact geometry, mature massively-parallel-RL+DR recipes. Manipulation is harder: (a) RGB perception gap (fix: depth/keypoints/splats or SimplerEnv-style visual matching), (b) **simulated contact-force *magnitudes* are unreliable** (fix: force-*direction* features — direction is more dynamics-invariant than magnitude — plus compliance control), (c) object/articulation diversity (fix: cousins, procedural assets, MimicGen), (d) deformables/liquids remain largely out of reach. **IndustReal** shows tight-tolerance peg/gear/connector insertion transfers with 80–100% real success when the simulator models contact well and the policy uses force-aware control — the assembly-relevant case is solvable with the right representation.

### 8.9 Sim-based evaluation: MMRV

Success rate agreement alone is not enough — you need *ranking* agreement between sim and real across policy checkpoints:

```
RankViolation(i,j) = |R_i − R_j| · 1[(R_{S,i}<R_{S,j}) ≠ (R_i<R_j)]
MMRV(R,R_S) = (1/N) Σᵢ max_j RankViolation(i,j)
```

SimplerEnv's numbers: **visual matching** (green-screen background + baked textures + PD system-ID) reaches MMRV **0.056** / Pearson r **0.924**, vs. **0.143** / **0.778** for heavy visual-randomization. Design lesson: **to evaluate, match the real scene as closely as possible; to train, randomize** — opposite strategies for opposite purposes, a common confusion to correct.

### 8.10 System identification: DR around ê

```
ê = argmin_e Σ_t ‖x_real_{t+1} − x_sim_{t+1}(e)‖²          (offline replay error over real logs)
```

Identify `ê` from real logs, then randomize `p(e)` **around ê** rather than nominal CAD values — this shrinks the DR width needed for transfer (CAJun's data shows narrower DR performs better), closing the loop between real2sim identification and sim2real training.

---

## 9. Evaluation science

### 9.1 Success rate is a Bernoulli estimate with wide error bars

With n=20, 16 successes (80%): **Wilson 95% CI is 58–92%**; n=50 gives 67–89%. Two policies 10 points apart cannot be reliably separated at n=50 — posterior `P(B>A)` with a uniform Beta prior is only ~**0.87**. **Wald's interval is wrong** here (can exceed [0,1], zero width at p=0/1); use **Wilson** or a **Beta posterior** (`p|data ~ Beta(k+1,n−k+1)`).

```
Wilson 95% CI:  center = (p̂ + z²/2n)/(1+z²/n),   half-width = z·√(p̂(1−p̂)/n + z²/4n²)/(1+z²/n),   z=1.96
```

**Rule of three:** with zero failures in n trials, the 95% upper bound on the failure probability is ≈3/n — 30 clean trials still allow a 10% true failure rate.

### 9.2 Best-practice protocol (Kress-Gazit et al. 2024, TRI's LBM paper)

Blind A/B with randomized policy order, matched initial conditions via camera-image overlay templates, explicit success criteria plus a sub-goal rubric, complementary metrics (completion time, STL robustness, SPARC smoothness, peak force), Bayesian posteriors instead of naked percentages, a written failure taxonomy. TRI's LBM used **50 real trials per task/policy/condition** as the current rigor bar.

### 9.3 Sequential testing saves trials

**STEP** (TRI, paired sequential testing with strict Type-I control) cuts trial counts by up to **32%** vs. fixed-sample baselines. A 15-point gap needs ~80–100 trials *per arm* for a fixed-sample conclusion; sequential testing (evaluate paired trials one bundle at a time, stop once justified) is the legitimate way to "peek" without p-hacking.

### 9.4 LIBERO-PRO: why a 95% benchmark score can mean nothing

Standard LIBERO reuses training initial conditions; VLAs scoring >90% on LIBERO **collapse to 0.0% under LIBERO-PRO's object/instruction/layout perturbations** — pure memorization. Insist on held-out object positions, instruction paraphrases and layouts before trusting a sim-benchmark number.

### 9.5 Automated real-world evaluation (AutoEval)

Pattern: job queue → policy served at an IP → cell runs N trials → VLM success classifier (PaliGemma fine-tuned on ~1,000 labelled images/task, >95% accuracy) → learned/scripted reset policy (>95%) → video report. Result: **Pearson 0.942 agreement with human evaluation**, >99% less human time, **850 episodes/cell/24 h**. The success classifier and reset policy are themselves models needing their own eval and version control — bias there is bias in every downstream number.

### 9.6 Distributed pairwise ranking (RoboArena)

For heterogeneous multi-site evaluation, pairwise preference ranking scales better than a fixed benchmark: a task-aware Bradley-Terry model (`P(A beats B) = σ(θ_A − θ_B)`) with a Davidson tie term, fit by EM over double-blind A/B episodes — rankings **converge in roughly 100 pairwise comparisons**.

---

## 10. Deployment and MLOps for robots

### 10.1 Latency is fixed at collection time, not just deployment

The chunk length and control rate chosen *at collection time* set the deployment latency budget. pi0.5's inference is ~**97 ms** on a data-center GPU, **44–54 ms** on Jetson AGX Thor with TensorRT FP8/NVFP4 (2.4–2.7× over PyTorch BF16); GR00T N1.5's DiT head on Orin is 300 ms (PyTorch) vs. 173 ms (TensorRT). H=50 at 50 Hz = 1 s of coverage — comfortably above a 100 ms inference time, but only because H and dt were chosen with this budget in mind.

### 10.2 Three generations of latency hiding

1. **Temporal ensembling (ACT):** re-query every step, exponentially weight overlapping chunk predictions. No extra training; can trigger protective stops at high injected delay (per RTC's own measurements).
2. **Async inference (LeRobot):** client keeps an action queue, requests a new chunk when it drops below `g·H`; budget `g·H·dt ≥ δ_model + network + serialization`. ~2× faster task completion with SmolVLA at equal success.
3. **Real-Time Chunking / RTC (Physical Intelligence):** generate the next chunk *during* execution of the current one; freeze the first `d=⌊δ/dt⌋` actions; inpaint the rest with an exponentially decaying soft mask via guidance on the flow velocity (clipped at β=5). No retraining. Throughput stays flat (~1.0 tasks/min) at up to +200 ms injected latency, vs. synchronous dropping to 0.2×.

### 10.3 Export chain and precision ladder

`PyTorch/JAX → SafeTensors → ONNX (pinned opset, dynamic axes, normalization folded in) → TensorRT engine per target (10–30 min build; tied to GPU arch + TRT version) → CUDA-graph inference`. Precision ladder: BF16 → FP8 (Ada+) → NVFP4 (Blackwell/Thor) → INT4 GGUF (tiny models). **Run an accuracy regression after every export step** — action MSE plus a sim success-rate suite; quantization error tends to show up first as drift in the *last* joints of a chunk.

### 10.4 Safety is layered and independent of the policy

1. Action sanitization (NaN check, clamp to limits, rate limit, workspace box, gripper force cap).
2. Runtime safety filter — a **control barrier function QP (CBF-QP)**: minimally modify the commanded action so `h(x)≥0` stays forward-invariant (`ḣ + αh ≥ 0`), without retraining the policy.
3. Force-torque monitoring: abort or switch to compliant hold when contact force exceeds a task threshold.
4. Watchdog: heartbeat between policy server and robot client; if no fresh action arrives, hand over to a fallback controller (hold position with damping, retreat along the last safe path).
5. **Safe-stoppable envelope:** the set of states from which the fallback controller can reach a minimum-risk condition — monitor it at runtime, not just at design time.
6. Hardware E-stop chain, independent of *any* software above (`07_evaluation_deployment_mlops.md` §3.8).

The core principle: **the learned policy is never the last line of defense.**

### 10.5 MLOps loop: registry, canary, rollback

Model registry entries carry code commit, dataset snapshot hash, normalization stats, training config, sim/real eval scores with CIs, and export-engine hashes per hardware target — promotion and rollback become metadata operations, not redeploys. **Canary staging:** 1% (≥10 min) → 5% → 25–50% → 100%, with auto-rollback on p99 latency +20%, error rate +1 pt, or eval-quality drop >5%. **Shadow mode** first: the new policy consumes live observations and its actions are logged and compared, but never executed — a cheap early warning before any canary. For a robot fleet, "traffic" is robots/cells, not requests (`07_evaluation_deployment_mlops.md` §3.9).

### 10.6 CI for policies

Unit tests for data transforms/normalization/chunk assembly/safety clamps → export-equivalence tests (PyTorch vs. ONNX vs. TensorRT action MSE below tolerance) → PR smoke sim-eval (few tasks, fixed seeds, ~10 episodes each) → nightly full sim suite with a Wilson-CI or paired-test regression gate → hardware-in-the-loop on one cell before canary promotion (`07_evaluation_deployment_mlops.md` §3.9).

---

## 11. Robot control fundamentals for precision assembly

### 11.1 Why 7-axis arms and force sensing, formally

Vision localizes parts to roughly 0.5–1 mm at typical working distances; precision assembly (connectors, bearings, PCB components) needs alignment at 0.01–0.1 mm. That residual gap cannot be closed optically — it is closed *by contact*. Cartesian impedance control makes contact an alignment resource instead of a failure mode:

```
τ = Jᵀ(q)[ K(x_d − x) − Dẋ ] + g(q) + C(q,q̇)q̇        (+ feed-forward, + null-space term for the 7th DoF)
```

K is chosen per task direction (stiff along the insertion axis so the robot pushes through, soft laterally so the peg "finds" the hole); D is damping; the external-torque estimate `τ_ext = τ_measured − τ_model` (or a generalized-momentum observer) feeds collision detection and force tracking. **Why 7 axes for a 6-D task:** the redundant DoF gives a null space, `q̇ = J⁺ẋ + (I−J⁺J)q̇₀`, used to keep the elbow clear of fixtures while shaping the arm's apparent inertia without affecting task-space motion.

### 11.2 Inverse kinematics (grounded in hw2)

hw2's `ik_track` (`exercises/ex1.py`) implements damped-least-squares IK on a 6-D task-space Jacobian (position + orientation), iteratively:

```
err = target_pos − current_pos                         (position error; orientation error handled similarly)
J = [jacp; jacr]   (6×nv, via mj_jacSite)
q̇ = Jᵀ(JJᵀ + λI)⁻¹ · weighted_err                        (Damped Least Squares — Levenberg-Marquardt)
q ← q + q̇·dt
```

The damping term `λI` regularizes the pseudo-inverse near kinematic singularities, where `JJᵀ` becomes ill-conditioned and a naive pseudo-inverse would produce huge, unstable joint velocities. `np.linalg.solve` on `(JJᵀ+λI)x=err` is used instead of an explicit inverse for numerical stability — structurally identical to the "task-space device" teleop IK of §6.1.

### 11.3 PID control and quintic trajectory splines (grounded in hw2)

hw2's `pid_control` (`exercises/ex2.py`) computes:

```
P = current error
I = Σ(all past errors) · Δt
D = (error_t − error_{t−1}) / Δt      (zero if only one error in history)
u = Kp·P + Ki·I + Kd·D
```

Consistent with §5.2: a proportional-only controller on a single integrator (`ẋ=u`) is exponentially stable, but on a double integrator (`ẍ=u`, closer to a real joint with inertia) it's only *marginally* stable (undamped oscillation) — the derivative term dissipates energy and gives critical damping. **Integral action removes constant/slowly-varying disturbances** (gravity-model error, cable drag) but **winds up under sustained contact force** — enable it on the free-space approach, disable or clamp it once contact is detected, to avoid winding up against a stiff surface until something slips or breaks.

hw2 also implements **quintic time-scaling** for waypoint interpolation: a 5th-order polynomial `f_s` interpolates `start + (end−start)·f_s(s)` for `s∈[0,1]`, producing continuous position, velocity *and* acceleration at both endpoints (zero boundary velocity/acceleration) — smoother than linear or cubic interpolation, hence the standard choice for waypoint trajectories that must not jerk the arm.

### 11.4 The feedforward term and its link to action chunks

Tracking law: `u = −K_P(x−x_d) − K_D(ẋ−ẋ_d) + ẍ_d`. Without the feedforward `ẍ_d` term, the loop must generate the required acceleration purely from error and lags any moving reference; with it, the error dynamics become homogeneous (`ë + K_D·ė + K_P·e = 0`), so the tracking error converges independent of the reference trajectory (`lecture_L12_mbrl_intro.md` §5, Q8). **This directly explains why a learned policy's action chunk is only executable if the low-level tracker has adequate feedforward and bandwidth** — see §12.2 for the full cause-effect chain.

### 11.5 The MDP framing in hw2's PPO exercise

hw2's `ex3.py` frames arm reaching as an MDP: reward combines dense (`exp(−2·tracking_error)`) and sparse (`+1.0` if error<0.005) terms, observations are transformed into the robot's **base frame** (not world frame) so the policy generalizes across the robot's absolute placement, and actions are normalized `[-1,1]` and linearly mapped to joint ranges. This is a small, concrete instance of the general lesson that **observation-frame choice is a generalization decision made at the environment-design stage**, analogous to OXE's per-embodiment action normalization (§3.4) or UMI's relative-trajectory actions (§2.4).

---

## 12. Connect the dots — 15 systems-level cause-effect chains

The chains an interviewer wants unprompted. Each links a decision at one pipeline stage to a downstream consequence.

1. **Collection rate/action-space → deployment latency budget.** Recording at 10 Hz with delta EE actions fixes the chunk-length/normalization convention; at deployment the chunk must cover inference latency (`H·Δt ≥ T_inf`), so a 1.5 s full-chunk denoise at 10 Hz demands H≥15 to avoid stalling — or forces async/RTC latency hiding designed in from day one (§10.1–10.2, `01_agile_robots_company.md` §3.3).

2. **Missing wrench logging → unexplainable contact failures at evaluation.** If force-torque isn't logged during teleop, a later insertion-task failure cannot be diagnosed as "wrong force" vs. "wrong pose" — the signal needed to separate the hypotheses was never captured (§6, `01_agile_robots_company.md` §5.2 Q11).

3. **Scene/object diversity at collection → generalization ceiling at training, regardless of demo count.** Per-scene demos saturate near ~50 (§7.8); 500 demos in one cell buys almost nothing versus 50 each in 10 cells, because the scaling law is in *environments/objects*, not hours (§3.4, §7.8, §8.6).

4. **Camera-mount consistency at collection → whether synthetic co-training helps or hurts at training.** Co-training at ~99% sim raised real success by 38 points *only* with camera-pose alignment; misalignment alone costs 10–25 points — a rig-build-time decision that determines whether an entire synthetic-data investment pays off (§8.6).

5. **Delta vs. absolute action-space choice → controller-swap fragility at deployment.** If a controller is retuned between collection and deployment, the recorded action space's implicit lag assumptions no longer match — a policy trained under one controller's lag learns to compensate *that specific lag* and misbehaves under a different one (§11.4, `lecture_L12_mbrl_intro.md` §5 Q21).

6. **Whether failures are kept at collection → what post-training methods are possible.** hw3's `discard_episode()` erases retakes; DROID keeps and flags them, because RL post-training (RECAP), reward-model training, and verifier-curated rollouts all *require* labeled failure data — discarding it forecloses these options permanently (§6.8, §3.5–3.6).

7. **Mixture-weight decision at curation → which tasks the model can even attempt.** Re-Mix down-weighted a low-action-quality autonomous source and up-weighted a high-diversity one by 4×; weight by raw episode count instead, and the model over-indexes on the largest, not most informative, source (§7.7).

8. **Data-valuation metric choice → whether curation improves or degrades closed-loop success.** Visual-embedding dedup can delete rare *actions* that look similar to common ones, because it optimizes image-embedding coverage, not action-space coverage — the fix needs trajectory-level (state, action-chunk) embeddings (§7.4–7.5).

9. **Domain-randomization width at generation → training robustness and evaluation validity, simultaneously.** If training and evaluation DR share a distribution, widening DR to improve real transfer also makes sim-eval numbers look worse — a genuinely more robust policy can score lower, unless a held-out `p_eval(e)` is frozen independently of training DR (§8.2, `lecture_L21_sim2real.md` §5 Q19).

10. **Chunk length for training-time compounding-error control → reactivity lost at deployment.** ACT's chunking ablation (1%→44%, H=1→100) shows long chunks help training-time compounding error, but the robot then reacts to a perturbation only every H steps — the choice must be made jointly with control rate and safety-filter design (§2.3, §11.4).

11. **Uncalibrated sim used for evaluation → wrong model promoted to canary.** Without MMRV/Pearson-r validation against real, a sim-only CI gate can promote a policy that exploits unmodeled sim dynamics — evaluation integrity depends on a real2sim calibration step upstream (§8.9, §9.4).

12. **Egocentric retargeting quality at collection → whether human video helps or hurts training.** EgoMimic's +34–228% gain depended on masking and camera-placement matching between domains; skip that and co-training can *hurt* rather than help (§6.3, §3.6).

13. **System-ID quality at the model-based-control layer → whether an RL residual policy is trainable safely.** Residual RL's sample efficiency depends on the base controller `π_H` already reaching the task's neighborhood; a poorly identified controller forces the residual to fight it, weakening the safety case simultaneously (§5.5, `lecture_L12_mbrl_intro.md` §5 Q13).

14. **Telemetry schema at deployment → what the next collection round can prioritize.** Without structured, versioned logging of safety-filter activations, interventions and failure taxonomy, the fleet-feedback loop degrades from "collect where the model fails" (§7.4) back to "collect more of the same" — the highest-leverage curation signal only exists if the deployment schema captures it (§1, §7.4, §10.6).

15. **Post-training KL-anchor strength → whether RL fine-tuning improves or destroys the pretrained policy.** `reward = r_θ − λ_KL·D_KL(π_θ‖π_ref)` with too weak an anchor lets the policy drift and forget pretrained skills on tasks the RL reward doesn't target; too strong an anchor means no improvement — and the right strength depends on how narrow the pretraining mixture was, a genuinely cross-stage tuning decision (§4.7, §7).

---

## Appendix: source map

§1 synthesized across all notes · §2 `repo_hw3_imitation_learning.md`, `02_interview_questions_harvested.md` §3, `04_data_collection...md` · §3 `03_vla_and_robot_foundation_models.md` · §4 `lecture_L11_advanced_rl.md` (+ hw4 configs) · §5 `lecture_L12_mbrl_intro.md`, `lecture_L13_optimal_control.md` · §6 `04_data_collection_teleop_egocentric.md` · §7 `05_data_valuation_curation.md` · §8 `06_simulation_synthetic_data_sim2real.md`, `lecture_L21_sim2real.md` · §9–10 `07_evaluation_deployment_mlops.md` · §11 hw2 `exercises/ex1–3.py`, `01_agile_robots_company.md` §3.1, `lecture_L12_mbrl_intro.md` §5 · §12 synthesis, sources cited inline.

**Company facts** (Agile Robots mission, arm specs, impedance-control framing) come exclusively from `01_agile_robots_company.md`, itself sourced to company pages and press releases; anything marked "unverified" there is not restated here as fact. No claim about Agile Robots' *internal* engineering stack is made — only public job description and company materials are used, per the ground rules.
