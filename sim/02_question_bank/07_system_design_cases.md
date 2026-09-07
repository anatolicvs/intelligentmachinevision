# 07 — System Design Cases: the Data-to-Model Pipeline

Six full case studies for the Senior Robotic Learning Engineer interview at Agile Robots (Munich). Each case is what a 45–60 minute whiteboard round looks like: an open prompt, the clarifying questions a strong candidate asks (with the answers the interviewer would give), a reference architecture, component design, data flow, metrics, failure modes, scaling/cost, a model opening answer, follow-ups, red flags, a "teach yourself" block, and a 10-point rubric. Company facts come from `sim/research_notes/01_agile_robots_company.md`; anything about Agile's *internal* stack is marked **unverified** and must be phrased as a proposal, never as a fact.

**How interviewers probe this area.** The JD's core sentence is "architect the full pipeline that turns raw robot and human data into deployed foundation models". The hiring manager is therefore not testing whether you know what a VLA is; they are testing whether you can draw the whole DAG — collection → ingest/schema → QA/valuation → generation/augmentation → training mixture → evaluation (sim + real) → export/deployment → fleet feedback — and, above all, whether you reason about **couplings between stages**: what a decision at collection (camera pose, whether wrench is logged, operator style, idle segments) does to evaluation numbers three stages later. They will push on numbers (episodes/hour, GB/hour, ms per chunk, trials per confidence interval), on trade-offs (diversity vs volume, twin vs cousin, edge vs remote, RL gain vs safety), and on prioritization ("you have one quarter — what do you build first and why?"). A good structure for any case: (1) 3 minutes of clarifying questions and constraints, (2) draw the end-to-end box diagram before going deep, (3) pick the two components that most move model performance and design them in detail, (4) name the metrics and the failure modes, (5) close with scaling, cost, and what you would build in the first 90 days. Agile-specific hooks to weave in: joint-torque sensing in every axis (Diana 7: 0.5 N force-control accuracy, ±0.05 mm; FR3: 1 kHz FCI), the public data pyramid (real teleop/field data at the base, physical simulation in the middle, human video at the top), the Jetson AGX Thor edge stack (TensorRT, ROS 2, Python→C++), the Gemini Robotics partnership ("deploy → collect → train → iterate" flywheel), Industrial AI Cloud compute, and Cosmos 3 early access for neural-sim evaluation and video augmentation.

---

## Case 1 — End-to-end data-to-model pipeline for a VLA doing precision assembly with force-torque sensing

**Question.** "Design the complete pipeline — from raw data to a policy running on the robot — for a vision-language-action model that does connector insertion and screw seating on our 7-axis torque-sensing arms. Assume 10 cells today, 100 in a year. Draw it, then go deep where you think the leverage is."

**What is being probed.** Whether you can own every stage and name the contracts between them; whether force is treated as a first-class modality; whether you understand the latency/chunking constraint on the edge; whether you think about evaluation as the instrument all other stages are tuned against.

**Clarifying questions a strong candidate asks (and typical answers).**
- Which embodiments and control interfaces? → Diana 7 and FR3 first (7 joint torque sensors, Cartesian impedance control at 1 kHz), Thor later; Agile Hand possible.
- What does "success" mean per task — binary seating, plus force/cycle-time constraints? → Binary success plus peak-force limit and a cycle-time target vs the current scripted cell.
- Is the base model in-house or external (Gemini Robotics-style), and must the infra be model-agnostic? → Both must plug in; infra must be model-agnostic.
- Edge compute per cell? → Jetson AGX Thor class; ROS 2; TensorRT.
- Data sources available? → Teleop (leader arm and VR), scripted cell programs (AgileCore-style skills), field rollouts, sim, some human video.
- Compliance: customer parts/IP, people in video, on-prem vs cloud training? → Assume on-prem/sovereign compute; people may appear in video.

**Reference architecture.**
```
 CELLS (Diana 7 / FR3 / Thor, Jetson Thor, ROS 2)                       TRAINING PLANE (on-prem GPU cluster)
 +-----------------------------------------------+                      +----------------------------------------+
 | cams 3x (30 Hz) | joints+torque 1 kHz | cmds  |  MCAP upload agent   | ingest: schema check, ts sync, calib  |
 | teleop device   | policy node (TRT)   | F/T   | -------------------> | -> LeRobot-v3-style shards (parquet+mp4)|
 | impedance ctrl 1 kHz | safety filter | E-stop |                      | -> catalog (per-episode metadata, QA)  |
 +-----------------------------------------------+                      +-------------------+--------------------+
        ^                    |                                                              |
        | engine + config    | telemetry: success, interventions, peak force, latency        v
        |                    v                                                +----------------------------+
 +------+-------------------------+     +------------------------+           | QA + valuation (Case 2)    |
 | deploy: registry alias -> TRT  |<----| eval: sim twin (MMRV), |<----------| sim/gen data (Case 3)      |
 | engine per Jetson gen, canary  |     | HIL cell, fleet A/B    |           | mixture -> VLA training    |
 +--------------------------------+     +------------------------+           | (VLM + flow action expert) |
                                                                              +----------------------------+
```

**Component-by-component design.**
- *Episode schema (the contract everything hangs on).* Per-stream timestamps in a named clock; camera intrinsics/extrinsics and calibration id; joint position/velocity/torque and estimated external wrench at 1 kHz (logged raw, never only downsampled); **both** the commanded target and the achieved state (hw3 takes the gripper action from `data.ctrl`, not the joint state, because the state saturates when the jaw is blocked — `hw3_imitation_learning/scripts/compute_actions.py`); action-space tag (joint delta / EE delta / impedance target + stiffness); task string, operator id, scene id, success, intervention spans, retake reason, firmware/software versions. Embodiment-agnostic top level, per-embodiment normalization stats.
- *Recording and ingest.* Append-only, crash-safe MCAP at the edge (default rosbag2 storage since ROS 2 Iron); converter to chunked training shards (LeRobot v3 layout: parquet for low-dim streams, AV1/H.264 MP4 per camera, `meta/` with episode offsets and stats). Validate timestamp grid (LeRobot rejects frames off the fps grid by more than `tolerance_s = 1e-4`).
- *Force as modality and label.* Policy inputs: image tokens, proprioception, and a short wrench history window (e.g., last 0.5 s at 50 Hz summarized from the 1 kHz stream). Policy outputs: a chunk of Cartesian targets plus a stiffness selector for the impedance controller, which closes the force loop at 1 kHz. Labels: force-limit violations and "snap" events auto-detected from the wrench stream become success sub-goals.
- *Model.* VLM backbone (2–3B) + flow-matching action expert (100–300M) emitting chunks of H = 30–50 at 50 Hz; separate System-2 (language/subtask, ~5–10 Hz) and System-1 (chunk, 50 Hz) loops; per-embodiment state/action projectors; co-training with web/VQA data to retain semantics.
- *Evaluation.* SimplerEnv-style matched twin for nightly regression (track MMRV vs real), one hardware-in-the-loop cell with automatic success classifier and reset, blind paired A/B with Wilson intervals on real cells (Case 4).
- *Deployment.* Registry → ONNX → TensorRT engine per Jetson generation → containerized ROS 2 inference node → async chunk execution → safety layers below the policy (clamps, force thresholds, watchdog, E-stop chain).
- *Fleet feedback.* Every deployment episode is a candidate training episode: auto-labels (success, interventions, force violations) route failures into DAgger/RaC-style correction collection and into valuation.

**Data flow.** (1) Cell records MCAP at 1 kHz/30 Hz → (2) upload agent ships rotated files → (3) ingest validates and writes shards + catalog rows → (4) QA scores and valuation tags land as catalog columns → (5) training job pins a dataset snapshot hash and mixture weights → (6) checkpoint registered with sim-eval scores → (7) export/equivalence test → (8) shadow → canary → fleet → (9) telemetry and flagged episodes flow back to (3).

**Metrics.** Success rate with Wilson 95 % CI per task family; cycle time vs scripted baseline; peak/mean contact force and force-limit violations per 100 episodes; intervention rate; p50/p95/p99 inference latency and queue-empty rate; sim-real MMRV over checkpoints; data-side: usable episodes/h/cell, QA rejection rate, timestamp skew distribution.

**Failure modes.** Stale state-action pairing (label error ≈ ṡ·δ: a 20 ms skew at 50 Hz is a full step); gripper/state saturation; idle segments baking a "do nothing" bias into MSE/flow heads (hw3 README warning); operator-style bias; camera extrinsics drift after maintenance; chunk not covering inference latency (Agile's July 2026 blog reports ~1.5 s full-chunk denoising on Thor and that MagCache halves denoising iterations; H·Δt must cover T_inf or use async/RTC); quantization drift showing up in the last joints of the chunk; TensorRT engines silently mismatched after a Jetson/TRT upgrade; schema drift across acquired subsidiaries with different stacks.

**Scaling and cost.** Video dominates: one 640×480 RGB stream at 30 Hz is ≈100 GB/h raw, ≈0.9 GB/h at 2 Mbit/s; 100 cells × 3 cameras × 8 h/day ≈ 2.2 TB/day compressed; the 1 kHz wrench stream is ~90 MB/h and free by comparison. Compute: LoRA fine-tuning of a 3B VLA fits one 40 GB+ GPU; full pretraining is cluster-scale (Industrial AI Cloud access). Engineering investment priority: schema + auto-labeling first, HIL eval cell second, valuation third — because evaluation is the instrument every other stage is tuned against.

**Strong answer (opening 3 minutes).** "I would start from the two contracts that everything else depends on: the episode schema and the evaluation protocol. The schema is embodiment-agnostic at the top and carries per-stream timestamps in a named clock, calibration ids, commanded *and* achieved state, and the 1 kHz joint-torque/wrench stream logged raw — on torque-sensing arms force is both an input modality and a label, and the most common mistake I have seen is downsampling or dropping it at collection and then being unable to explain contact failures later. Recording is MCAP at the edge for crash safety, converted to chunked shards for training. On top of that I put QA and valuation as catalog columns, not as deletions, so any model can be traced to its episodes. The model itself is the converged 2025 recipe — VLM backbone plus a flow-matching action expert emitting 50-step chunks at 50 Hz — but the assembly-specific part is that the policy commands impedance targets and a stiffness selector, and the 1 kHz impedance controller closes the force loop below it; that is what absorbs the residual 0.1–1 mm vision error at contact. Evaluation is three-tier: nightly matched-twin sim with MMRV tracked against a policy ladder, one automatic hardware cell, and blind paired A/B on real cells with Wilson intervals; without the CIs a 16/20 vs 13/20 result is noise. Deployment is registry → TensorRT engine per Jetson generation → ROS 2 node with async chunk execution so the chunk covers inference latency, with clamps, force thresholds and a watchdog below the policy. The flywheel closes by auto-labeling every fleet episode and routing failures into correction collection and valuation. If I had one quarter, I would ship schema + auto-labels and the HIL eval cell first, because they de-risk every other decision."

**Follow-ups.**
- *"Your denoise takes 1.5 s per chunk on Thor. What breaks and what do you do?"* → With H = 50 at 50 Hz the chunk is 1 s, so synchronous execution stalls; move to async execution (send a new observation when the queue drops below g·H, budget g·H·Δt ≥ T_inf + network), cut steps (MagCache/consistency distillation, K = 4–10 flow steps), quantize FP8/NVFP4 on Thor (pi0.5: 132 → 49 ms at horizon 10), and keep the impedance controller local so safety never depends on the chunk.
- *"An external model (Gemini Robotics-style) arrives. What changes?"* → Nothing in data/eval infra if it is model-agnostic: same shards, same eval ladder, A/B against in-house; watch latency (cloud vs edge) and data-sharing terms.
- *"Where does human video fit?"* → Top of the pyramid: hand-pose extraction → retarget to Agile Hand kinematics or latent actions → pretraining/co-training; validate on held-out tasks (Case 5).

**Red flags.** Starting with the model architecture instead of the schema/eval; "we'll log everything to CSV"; treating force as an afterthought; no numbers on storage or latency; single-stage answers ("collect more data") with no coupling to evaluation; claiming Agile's internal formats as fact.

**Teach yourself.** Cartesian impedance control: τ = Jᵀ(q)[K(x_d − x) − Dẋ] + g(q) + C(q,q̇)q̇, with K stiff along the insertion axis and soft laterally so the peg "finds" the hole; external torque τ_ext = τ_meas − τ_model feeds collision detection at 1 kHz. Chunking: a policy predicts a_{t:t+H} from o_t; ACT's ablation went 1 % → 44 % from k = 1 to 100; temporal ensembling averages overlapping predictions with w_i = exp(−m·i). Latency condition: H·Δt ≥ T_inf (synchronous) or g·H·Δt ≥ T_inf + T_net (async). Storage arithmetic: 640×480×3 B × 30 Hz = 27.6 MB/s.

**Grading rubric (10 points).** 1 — asks about embodiments, control interface, success definition, compute; 1 — draws the full DAG before diving; 1 — schema with timestamps, calibration, commands+states, wrench at 1 kHz; 1 — force treated as input and label, impedance controller below the policy; 1 — correct model recipe (VLM + action expert, chunking, System 1/2); 1 — three-tier evaluation with CIs and MMRV; 1 — export/engine/async/safety layering; 1 — storage/latency numbers within an order of magnitude; 1 — at least two stage-to-stage couplings named; 1 — prioritized 90-day plan with a reason.

**Difficulty.** Staff (senior candidates should still cover 7/10).

---

## Case 2 — A data valuation and curation loop that decides what to collect next

**Question.** "We have 300k teleop and fleet episodes across five tasks and three arms. Training on everything is slow and the last two data drops did not move real-world success. Design the loop that scores what we have, decides what to keep, and tells the collection team what to record next month."

**What is being probed.** Whether you can name concrete, computable value signals (not "quality"), whether you know that loss-based influence is not closed-loop influence, whether you connect valuation to an acquisition decision with a budget, and whether you validate curation with rollouts rather than validation loss.

**Clarifying questions.** Is there a real or matched-sim eval harness with fixed initial conditions? (→ yes, 50 rollouts/task on real, sim twin exists.) Compute budget for valuation? (→ about two training runs per month.) Are failures kept and labeled? (→ mostly deleted today — first fix.) Cost per episode per source? (→ teleop ≈ €1–10/episode depending on task, fleet rollouts ≈ free but unlabeled, sim ≈ cents.) Is the target generalization across sites/parts or throughput on fixed cells? (→ both, sites first.)

**Reference architecture.**
```
 catalog (episode rows) --> Tier A: policy-free scores   --> Tier B: coverage/redundancy   --> Tier C: policy-in-loop
   metadata, QA cols        saturation, LDLJ jerk,          (state,action-chunk) VAE latents    CUPID/ATHENA influence on
   source, cost/episode     chatter, stall fraction,        Vendi score, k-center gaps,         return (m rollouts), Demo-SCORE,
                            DemInf  I(S;A)                  SemDeDup dup-rate, P/R vs fleet     Re-Mix domain weights
        ^                                                                                              |
        |   collection tickets: (scene, part, operator mix, n_episodes, expected gain, cost)            v
 +------+-----------------------------------------------------------------------+   +-------------------------+
 | acquisition planner: failure clusters from eval + ensemble disagreement       |<--| A/B: curated subset vs  |
 | (BALD-style) + k-center on scene embeddings + cost; marginal-gain tracking    |   | random subset vs full   |
 +-------------------------------------------------------------------------------+   +-------------------------+
```

**Component design.** *Tier A* runs at ingest with no policy: action-limit saturation, log-dimensionless jerk, gripper chatter/s, stall fraction (a 3 s pause at 50 Hz is 150 near-zero actions at one state), per-trajectory DemInf mutual information I(S;A) = H(A) − H(A|S) on VAE latents. *Tier B* embeds (state, action-chunk) windows — not frames — because visual dedup deletes rare recovery actions; reports Vendi score (effective number of distinct samples), k-center coverage gaps, near-duplicate fraction at cosine ≥ 1 − ε, and precision/recall of the training manifold against the fleet's deployment observations (low recall = missing modes). *Tier C* costs about one training run: CUPID-style influence of each demonstration on closed-loop return (TRAK backend, m ≈ 100 sim / 25 real rollouts), Demo-SCORE (tiny classifier trained on rollout success/failure applied to demos), and Re-Mix group-DRO on per-domain *excess* BC loss for mixture weights. *Planner:* cluster eval failures by scene/part/phase, score candidate collection configurations by ensemble disagreement and distance to existing coverage, divide by cost, and emit tickets with an expected-gain estimate that is checked next month. *Never hard-delete*: scores are columns; RECAP-style advantage labels keep failures useful.

**Data flow.** Ingest → Tier A columns → weekly Tier B → monthly Tier C after a base-policy train → planner → tickets → next month's episodes arrive tagged with the ticket id → measured Δ success per ticket closes the loop.

**Metrics.** Δ real success per 1,000 episodes per source (the only number that matters); redundancy fraction; coverage recall vs deployment distribution; Spearman correlation between Tier A/B scores and Tier C influence (cheap proxies should track the expensive one); curated-subset A/B against a random subset of equal size.

**Failure modes.** Influence functions are fragile for deep nets and answer a fine-tuning question, not leave-one-out (Basu 2021, Bae 2022) — use for ranking only; group effects are non-additive; greedy removal shifts the distribution; success-filtered autonomous data looks visually diverse but has poor action quality (Re-Mix down-weighted Kuka in OpenX); validation loss is a poor checkpoint/curation signal (robomimic: best-val-loss checkpoint 50–100 % worse than best-rollout); at moderate pruning ratios many selectors barely beat random — always A/B.

**Scaling and cost.** SemDeDup-style frame dedup is embarrassingly parallel; trajectory VAE + DemInf is hours on one GPU; CUPID ≈ one training run, ATHENA reports ~313× speed-up for billion-parameter VLAs; rollouts are the scarce resource, so budget them explicitly (25 real rollouts/task/month for valuation, the rest for release gating).

**Strong answer.** "I would split valuation into three tiers by cost and wire the cheapest ones to predict the most expensive. Tier A is policy-free and runs at ingest: telemetry quality — saturation, jerk, gripper chatter, stall fraction — and DemInf's mutual information, which rewards diverse actions but penalizes actions unpredictable from state. Tier B is coverage and redundancy on state-action-chunk embeddings, not on images, because two episodes can be visual near-duplicates and contain different recovery behaviours; I report Vendi score, duplicate fraction and recall against the fleet's observation distribution. Tier C is policy-in-the-loop: after each base training I compute CUPID-style influence of demos on closed-loop return using rollouts, and Re-Mix weights per domain — Re-Mix beat hand-tuned RT-X weights by 32 % and a 25 % subset stayed competitive. The planner then turns failure clusters, ensemble disagreement and coverage gaps into collection tickets with a cost and an expected gain, and the scaling-law prior is the default: generalization grows roughly as a power law in distinct environments and objects while demos per configuration saturate around 50 — so tickets buy new part instances, fixtures and lighting, not the 500th insertion in the same cell. Everything is a catalog column; nothing is deleted, because failures are exactly what value functions and reward classifiers need. The loop is only real if the ticket's predicted gain is checked against measured Δ success next month, and if the curated subset beats a random subset of the same size."

**Follow-ups.** *"Write the influence formula you would compute."* → I_up,loss(z, z_test) = −∇L(z_test)ᵀ H⁻¹ ∇L(z); removal ≈ −(1/n)·I; solve H⁻¹v with CG/LiSSA plus damping; for robots replace the test loss with return via the policy-gradient identity (CUPID). *"Two sources have identical Tier B coverage; one is teleop, one is success-filtered rollouts. Which do you weight up?"* → Teleop, unless Tier C says otherwise; success filtering yields low action quality, and Re-Mix's learned weights showed exactly that. *"How do you decide between more demos in a cell and a new cell?"* → Per-configuration saturation curve; beyond ~50 demos per env-object pair the marginal gain is small; DROID's diverse-scene subset beat a 20-scene subset at equal size, and DROID co-training gave +17 OOD points over OXE-only policies.

**Red flags.** "Quality" without a metric; deleting failures; dedup on CLIP frames only; trusting validation loss; no A/B against random; no cost term in the acquisition decision.

**Teach yourself.** Vendi score VS = exp(−Σ λ_i log λ_i) over eigenvalues of K/n (1 ≤ VS ≤ n). Re-Mix: min_θ max_{α∈Δ} Σ_i α_i·mean_{D_i}[−log π_θ(a|s) + log π_ref(a|s)] with per-domain Gaussian action normalization and discretized actions so losses are comparable. BALD a(x) = H[y|x,D] − E_θ H[y|x,θ] keeps only epistemic disagreement. Data scaling law (Lin et al. 2025): 32 environments × 1 object × 50 demos → 85–92.5 % success in unseen rooms with unseen objects.

**Rubric (10).** 1 clarifies eval harness and budget; 1 three cost tiers; 1 policy-free metrics named correctly; 1 trajectory-level (not frame) embeddings; 1 influence-on-return with its caveats; 1 mixture weighting (Re-Mix/DoReMi idea); 1 acquisition planner with cost and expected gain; 1 scaling-law reasoning for diversity; 1 keep-and-label, no deletion; 1 A/B validation against random.

**Difficulty.** Senior/staff.

---

## Case 3 — Synthetic data generation with real-to-sim-to-real for a new customer part

**Question.** "A customer ships a new connector family next month. We have 150 teleop demos on one cell and a CAD file. Design the simulation and synthetic-data pipeline that gets us to a robust insertion policy, and tell me how you would know the sim data is helping rather than hurting."

**What is being probed.** Real-to-sim asset and contact-parameter pipeline; demo augmentation vs RL vs generative video; twin vs cousin; co-training recipe; calibrated sim evaluation; honesty about contact-rich sim-to-real limits.

**Clarifying questions.** Rigid parts only, or cables/deformables? (→ rigid housing, but a wire tail — deformable is out of scope for v1.) Do we have wrench logs from the 150 demos? (→ yes, 1 kHz.) Camera extrinsics known? (→ yes, calibrated.) Simulator preference? (→ Isaac Sim/Lab for NVIDIA stack alignment; MuJoCo/MJWarp for fast contact iteration; both acceptable.) Is there a real eval cell for paired sim/real runs? (→ one cell, ~50 trials/day.)

**Reference architecture.**
```
 CAD + cell scan (photogrammetry / 3DGS) --> USD assets; twin (eval) + cousins (train: swapped fixtures, textures, tolerances)
                 |
 logged wrench + traj --> system ID: e* = argmin_e sum_t ||x_real_t - x_sim_t(e)||^2  -> identify RANGES, then randomize
                 |
      +----------+-------------------------------------------------------------+
      | generators: (a) MimicGen-style SE(3) retargeting of teleop segments    |
      |             (b) RL in sim (IndustReal-style SDF reward, curricula, DR/ADR) -> teacher -> student |
      |             (c) render: Replicator / splats / Cosmos Transfer for photoreal from seg/depth      |
      +----------+-------------------------------------------------------------+
                 v
 shards tagged source=sim, gen_success_rate, e-sample  --> co-train real+sim (~99% sim ratio, cameras matched)
                 v
 gate: paired sim/real ladder (MMRV, Pearson r), real held-out suite, force-limit violations
```

**Component design.** *Assets:* CAD gives geometry and tolerances; a 15-minute scan plus GUI (RialTo-style) gives the cell and articulated fixtures; Gaussian splats give RGB realism without lighting work (SplatSim: 86.25 % zero-shot vs 97.5 % real-trained). *System ID:* fit friction/compliance/controller gains from the logged demos by offline replay error, then randomize inside the identified range — identifying the mean is not enough. *Generator (a)* is the default: split each demo into object-centric segments, transform by T_obj^new·(T_obj^src)⁻¹, re-execute in physics, keep only successes (MimicGen: <200 demos → 50K+; DexMimicGen for bimanual: 60 → 21K, real can-sorting 0 → 90 %). Track generation success rate as a quality knob. *Generator (b)* for the contact phase: RL with SDF rewards and curricula over an impedance controller so contact stiffness mismatch is absorbed by the controller, not the network (IndustReal: pegs 80 %, gears 97.5 %, connectors 100 % real success without adaptation); distill a privileged teacher into a depth/point-cloud student. *Rendering:* photorealism is explicitly not critical for co-training, but camera pose alignment is (misalignment cost 11–25 points). *Co-training:* real demos plus ~99 % sim by count with per-domain normalization; the 2025 recipe reports +38 % average real success (45.3 → 81.1 %).

**Data flow.** CAD/scan → USD twin + N cousins → sysID ranges → generate (a) then (b) → tag and shard → co-train → paired sim/real ladder → promote.

**Metrics.** Generation success rate; coverage of the target initial-state distribution (precision/recall vs real demos); real held-out success with CI; force-limit violations; MMRV and Pearson r of sim vs real over a ladder of ≥5 checkpoints (SimplerEnv reached MMRV 0.056 / r 0.924 with visual matching); ablation of sim volume (co-training paper: 10K → 500 sim demos dropped 67 → 53 %).

**Failure modes.** Simulated contact force *magnitudes* are unreliable — condition on force direction/impedance state, not raw magnitudes; kinematic retargeting of insertion segments without force-aware replay produces "successes" that would jam on hardware; privileged information leaking into sim success labels; twin overfitting (ACDC: cousins 90 % vs twin 25 % zero-shot); camera pose mismatch; deformable wire tail unmodeled; video-model "neural trajectories" with only 55–65 % physics alignment used for precision phases.

**Scaling and cost.** MimicGen-style generation is physics-only and cheap (RoboCasa scaled to 100K+ trajectories; NVIDIA reports 780K trajectories in 11 h); RL robustification ≈ 2 GPU-days per task (RialTo); generative video is the expensive tier (DreamGen: 54 h on 1,500 L40s for 240K clips) and belongs to behaviour/scene diversity, not to 0.05 mm insertion. Benchmark simulators in your own contact-rich, rendered scene — vendor FPS headlines (Genesis 43M vs ~0.29M corrected) do not transfer.

**Strong answer.** "Real-to-sim has two products: a twin for evaluation and cousins for training. From CAD and a 15-minute scan I build the twin in USD; then I identify contact and controller parameters from the wrench logs of the 150 demos by minimizing replay error, and I identify ranges, not points, because the next step is to randomize inside them. Generation is layered by phase: approach and grasp come from MimicGen-style SE(3) retargeting of the human segments re-executed in physics with success filtering; the insertion phase gets RL with SDF rewards over an impedance controller, so the controller absorbs stiffness mismatch and the policy learns compliance strategy rather than force magnitudes, which sim gets wrong. I render with splats and keep camera extrinsics identical to the real cell — the co-training literature shows camera misalignment costs 10–25 points while photorealism barely matters. Sim episodes enter the same shards with a source tag and their generation success rate, and training co-trains real with roughly 99 % sim by count. The gate is a paired sim/real ladder: I run five checkpoints in both and require low MMRV before I trust sim as a regression instrument, and I ablate sim volume to prove marginal value. What I would not do is use video world models for the precision phase; they are for scene and behaviour diversity."

**Follow-ups.** *"The sim policy improved, the real policy got worse."* → Check camera pose first, then sim ratio (99.5–99.9 % degrades), then controller gap via sysID, then privileged-info leakage. *"Twin or cousin?"* → Twin for eval and RL fine-tuning, cousins for training robustness — DR in asset space. *"Where does Cosmos fit?"* → Transfer: photoreal from sim seg/depth keeping exact actions; Predict/neural sim: policy evaluation and video augmentation (Agile has early access to Cosmos 3 for exactly that).

**Red flags.** "Make it photorealistic"; no system ID; trusting sim contact forces; no paired real validation; no source tags in the data lake; quoting simulator FPS as if it were throughput in a contact-rich scene.

**Teach yourself.** DR objective θ* = argmax_θ E_{e∼p(e)} E_τ[Σ γ^t r_t] — expected (not worst-case) return, an approximation of robust control. ADR widens a bound when boundary performance exceeds t_H and tracks entropy H(φ) = (1/d)Σ log(φ_i^H − φ_i^L). MMRV = (1/N)Σ_i max_j |R_i − R_j|·1[sim order ≠ real order]. Reality gap decomposes into dynamics, perception, actuation and design gaps; the performance gap is |J_sim − J_real|.

**Rubric (10).** 1 clarifies rigid/deformable and wrench availability; 1 twin vs cousin roles; 1 sysID from wrench with ranges; 1 MimicGen mechanics and success filtering; 1 force-aware handling of insertion; 1 co-training ratio and camera alignment; 1 source tagging into the same lake; 1 MMRV/paired ladder gate; 1 honest limits (contact forces, deformables, video physics); 1 cost tiers.

**Difficulty.** Senior/staff.

---

## Case 4 — Automatic evaluation and deployment across a fleet

**Question.** "We have 40 cells on three sites running learned insertion policies on Jetson-class hardware. Today a researcher copies a checkpoint by hand and watches ten episodes. Design the system that evaluates every candidate automatically, decides whether it ships, rolls it out safely, and rolls it back."

**What is being probed.** Statistical literacy (what n trials can and cannot show), sim as a calibrated proxy, CI for policies, export/engine management per hardware generation, staged rollout with objective triggers, safety layering independent of the policy, and telemetry that feeds back into data.

**Clarifying questions.** Same embodiment everywhere or mixed? (→ mixed: Diana 7, FR3, Thor; two Jetson generations.) Is there a matched sim twin per task? (→ for 3 of 8 tasks.) What is the current promotion criterion? (→ none written.) Acceptable cost of a failed episode? (→ scrap part, ~seconds of downtime; collisions unacceptable.) Network: cells online? (→ intermittent; deployment must tolerate offline cells.)

**Reference architecture.**
```
 registry (candidate/canary/stable, code+dataset hash+stats+eval+engine hashes)
      |
      v
 CI: unit tests (transforms, clamps) -> export equivalence (PyTorch vs ONNX vs TRT action MSE)
     -> PR smoke sim (fixed seeds) -> nightly full sim suite (twin, MMRV tracked, paired seeds)
     -> HIL cell (AutoEval pattern: job queue, VLM success classifier, reset policy, 50 trials/task)
      |
      v
 fleet rollout: shadow (log, don't execute) -> canary 1 cell (STEP stopping) -> 5 -> 25% -> 100%
      |            auto-rollback = registry alias change; triggers: success lower bound, p99 latency, safety-filter rate
      v
 on-cell stack: TRT engine per Jetson gen -> ROS 2 policy node (async chunks) -> clamps -> CBF-QP / force limits
                -> watchdog -> fallback hold -> PLC/E-stop (never touched by software)
      |
      v
 telemetry: per-episode record (policy id, dataset id, IC id, success, rubric, time, interventions, peak force,
            latency p50/p95/p99, queue-empty rate) -> control charts -> flagged episodes -> curation (Case 2)
```

**Component design.** *Registry entry* = code commit, dataset snapshot hash, normalization stats, training config, sim and real eval with CIs, engine hash per hardware target, safety-limit config, approval record; promotion and rollback are metadata operations. *Export chain:* checkpoint → ONNX (pinned opset, normalization explicit) → TensorRT engine per GPU architecture and TRT version (10–30 min build; rebuild on every Jetson/TRT upgrade) → CUDA graphs; precision ladder BF16 → FP8 → NVFP4 with an action-MSE and sim-success regression after each step. *HIL cell:* success classifier fine-tuned on ~1,000 labeled images per task (>95 % accuracy), learned or scripted reset (>95 %), 850 episodes/24 h per cell reported by AutoEval, Pearson 0.942 vs human evaluation — and the classifier and reset policy are themselves versioned models. *Protocol:* blind paired A/B on shared initial conditions (image-overlay templates), 50 trials/task/condition or a sequential test (STEP, up to 32 % fewer trials), Wilson CIs, failure taxonomy with counts. *Rollout:* shadow mode compares chunk divergence and predicted safety-filter activations; canary by episodes not minutes; rollback triggers written in advance.

**Data flow.** Candidate registered → CI gates → HIL score with CI → human approval → shadow on N cells → canary → staged → telemetry → flagged episodes to curation → next candidate.

**Metrics.** Success lower confidence bound vs stable point estimate; paired win rate; completion time; peak force and force-limit violations; safety-filter activation rate; queue-empty rate; p99 latency; sim-real MMRV drift; time-to-rollback.

**Failure modes.** Deciding on 20 trials (16/20 vs 13/20 has overlapping Wilson CIs, 0.58–0.92 vs 0.43–0.84); p-hacking by stopping a fixed-sample test early; classifier bias becoming bias in every number; memorized benchmarks (LIBERO-PRO: >90 % → 0 % under layout/instruction perturbation); engine built for the wrong Jetson generation; remote inference over a pickled gRPC path exposed on the plant network (LeRobot CVE-2026-25874); canary on one easy cell; temporal ensembling triggering protective stops at high delay.

**Scaling and cost.** One HIL cell ≈ 850 episodes/day, so 8 tasks × 50 trials × 2 policies fits a day; sim suites scale with GPUs; SureSim-style prediction-powered inference gets valid real CIs from mostly sim trials (20–25 % hardware saved); RoboArena-style pairwise ranking converges in ~100 comparisons for many-task, many-site ranking.

**Strong answer.** "The system has three instruments and one rule. The instruments are a nightly matched-twin sim suite with paired seeds and MMRV tracked against real; an automatic hardware cell in the AutoEval pattern — job queue, policy served by id, VLM success classifier, reset policy, videos — and a blind paired A/B protocol on real cells with image-overlay initial conditions and Wilson intervals or a sequential test. The rule is that a policy is promoted by a written criterion on the lower confidence bound, never by watching ten episodes: a 10-point gap at 80 % baseline needs on the order of 200 trials per arm for a fixed test, which is why I pair and stop sequentially. Deployment is a registry alias change on top of a per-hardware TensorRT engine with an equivalence test after every export step; the cell runs the chunk asynchronously with the budget g·H·Δt ≥ latency, and clamps, force thresholds, a watchdog with a hold fallback and the hardware E-stop sit below the policy. Rollout is shadow → canary → staged, with rollback triggers on the success lower bound, p99 latency and safety-filter rate defined before the canary starts. Every episode's telemetry is a dataset row, so evaluation doubles as collection."

**Follow-ups.** *"16/20 vs 13/20 — is the new one better?"* → Not decidable; posterior P(A > B) ≈ 0.85; run paired trials on shared ICs and a sequential test. *"Jetson upgrade next quarter — what breaks?"* → Every engine; rebuild per architecture/TRT version and rerun equivalence tests; keep the PyTorch fallback path. *"Edge or remote inference?"* → Edge for Thor-class (pi0.5 ~49 ms FP8+NVFP4), remote only with watchdog and a hardened transport.

**Red flags.** No confidence intervals; "we'll test on the training layouts"; deployment as scp; no rollback plan; safety inside the policy; not versioning the success classifier.

**Teach yourself.** Wilson interval: centre (p̂ + z²/2n)/(1 + z²/n), half-width z·sqrt(p̂(1−p̂)/n + z²/4n²)/(1 + z²/n). Rule of three: 0 failures in n trials → failure probability ≲ 3/n at 95 %. Sample size for two proportions: n ≈ [z_a·sqrt(2p̄(1−p̄)) + z_b·sqrt(p₁(1−p₁)+p₂(1−p₂))]²/(p₁−p₂)² (80 vs 90 %: ≈199/arm). Async budget g·H·Δt ≥ δ + network; RTC freezes d = floor(δ/Δt) actions and inpaints the rest. CBF-QP: minimally modify the command so ḣ + αh ≥ 0 for barrier h(x) ≥ 0.

**Rubric (10).** 1 clarifies embodiments/hardware generations and cost of failure; 1 registry with dataset hash and engine hashes; 1 export chain with equivalence tests; 1 calibrated sim (MMRV) as gate not verdict; 1 automatic HIL cell with versioned classifier/reset; 1 correct statistics (Wilson, paired, sequential); 1 shadow → canary → staged with pre-written triggers; 1 safety layering below the policy; 1 latency hiding (async/RTC) with numbers; 1 telemetry feeding curation.

**Difficulty.** Senior/staff.

---

## Case 5 — Scalable teleoperation and egocentric human data collection with QA

**Question.** "Design the collection system: robot teleop across our cells and human egocentric data for the dexterous hand. Target 5,000 usable robot episodes per month plus human video, with quality control good enough that the training team stops finding bad data."

**What is being probed.** Device choice by task physics, throughput and cost arithmetic, synchronization and calibration, in-loop QA, labeling, operator management, the human-to-robot embodiment gap, and privacy/IP realities in customer plants.

**Clarifying questions.** Task mix? (→ 60 % contact-rich insertion, 40 % bin picking/handling.) Embodiments? (→ 7-axis arms with parallel grippers; Agile Hand for a subset.) Operator pool? (→ 6 trained, plus new hires.) Do we need force feedback to the operator? (→ desirable for insertion.) Where are humans filmed? (→ lab now, customer lines later — people and IP in frame.)

**Reference architecture.**
```
 STATION A: leader-arm (GELLO/ALOHA-class, joint-space, commands+states+wrench)   -> contact-rich tasks
 STATION B: VR headset/controllers (task-space, diff-IK)                          -> bimanual/humanoid/hand
 STATION C: hand-held UMI-style gripper (SLAM pose, no robot)                     -> in-the-wild reach/approach diversity
 EGO RIG:   Aria/Vision-Pro-class glasses (21-landmark hands @30 Hz, SLAM, gaze) -> hand pose -> retarget to Agile Hand
        |
 sync: hardware-triggered cameras (ts = trigger + exposure/2), PTP grandmaster, per-stream ts + receive ts
        |
 recorder: MCAP, crash-safe; session GUI samples task at random, prompts scene changes (DROID pattern)
        |
 in-loop QA (<1 min): telemetry score 0-10 (saturation, jerk, chatter, stall), VLM subtask progress, feedback to operator
        |
 labels: success/failure kept, retake reason, operator id, scene id, hindsight VLM instructions, crowd paraphrases
        |
 ingest -> shards + catalog -> valuation (Case 2)
```

**Component design.** *Devices:* leader arms for the contact phase because they yield command/state pairs with real contact and no IK, and studies show leader arms and VR beat spacemice on rotation-heavy tasks; hand-held grippers for cheap diversity (UMI: ~117 episodes/person-hour in the wild, 3× spacemouse) but they carry no force feedback and no robot latency — filter by kinematic feasibility and match latency at deployment. *Egocentric:* glasses give 21 hand landmarks per hand at 30 Hz; retarget to the Agile Hand (21 joints, 15–16 DoF) by q* = argmin_q Σ_i ||f_i(q) − α·x_i||² + λ||q − q_prev||²; co-train with masked images in a shared wrist-relative frame (EgoMimic: 1 h human + 2 h robot beat 3 h robot, +34–228 %). *Sync:* align all streams to the highest-latency stream; measure camera latency with on-screen timestamp codes; reject frames off the fps grid. *QA:* DQAF-style scoring with thresholds calibrated from expert percentiles; post-episode feedback raised novice success 66.7 → 93.3 % and caught 85.7 % of failures. *Protocol:* random task sampling and scene-augmentation prompts to stop operators drifting to easy tasks (DROID: 564 scenes, +17 OOD points). *Governance:* consent and face/badge blurring for people in frame, per-customer data terms, on-prem storage; label as unverified whether Agile collects at customer plants today.

**Data flow.** Session GUI → device streams → MCAP → QA score in <1 min → labels → upload → ingest → catalog → valuation tickets adjust next session's task/scene sampling.

**Metrics.** Usable episodes/h/operator (industry benchmarks ~25–40/h tabletop, 2–4/h hard bimanual, 10–30 % rejection — industry estimates); cost per usable episode = (wage + station amortization + QA)/(rate × (1 − rejection)); timestamp skew p99; per-operator quality drift; QA precision/recall vs later training-time failures; language-label consistency (verb vocabulary adherence).

**Failure modes.** Idle segments → "do nothing" bias; gripper state instead of command; stale pairing (label error ≈ ṡ·δ); operator style bias (robomimic PH vs MH changes which algorithms work at all); retakes deleted instead of labeled (DROID kept ~16k failures); hand-held data for insertion (no force); embodiment gap (hands vs grippers, head vs fixed cameras); calibration lost after a camera bump; privacy incidents at customer sites.

**Scaling and cost.** 5,000 usable episodes/month at 30/h and 25 % rejection ≈ 220 operator-hours ≈ 1.5 FTE on tabletop tasks, 5–10× more for hard bimanual; ALOHA-class station <$20k; storage ≈ 1 GB/h/camera compressed vs 100 GB/h raw; egocentric video scales passively (EgoDex: 829 h, 338k demos) but needs retargeting and validation on held-out robot tasks before it earns a mixture weight.

**Strong answer.** "I would match devices to task physics: leader arms for contact-rich insertion because they give me command-and-state pairs with real contact through the torque sensors, VR for bimanual and hand work, and hand-held grippers only for approach and scene diversity, where their throughput wins. The recorder is MCAP with hardware-triggered, PTP-synchronized cameras and per-stream timestamps, because a 20 ms skew at 50 Hz teaches the policy to act on the previous state. QA runs in the loop within a minute — saturation, jerk, chatter, stall fraction, VLM subtask progress — and feeds back to the operator; the published closed-loop system moved novice success from 67 to 93 %. Sessions sample tasks at random and prompt scene changes, since diversity buys more generalization than repeats. Failures are labeled, never deleted. For human data I use glasses-class hand tracking, retarget fingertips to the Agile Hand kinematics, and co-train in a wrist-relative frame; the evidence is that an hour of human data plus two of robot beat three of robot. The operating number is cost per usable episode, tracked per operator and device, and the coupling to remember is that every choice here — device, framing, idle handling — shows up as a mode in the policy three stages later."

**Follow-ups.** *"Why not spacemouse — it is cheapest?"* → Rate control on rotation-heavy contact tasks is slower and less successful in user studies; UMI reported zero successful tossing demos in 15 min with a spacemouse. *"How do you get language labels for 500 h?"* → Hindsight VLM prompts on segmented clips, crowd paraphrases, enforced verb vocabulary, 5 % audit. *"A regression appeared after a new operator joined."* → Per-operator jerk/chatter/stall/duration and action-distribution KL vs the previous batch; ablate their episodes; qualify operators.

**Red flags.** One device for everything; no timestamps or calibration plan; deleting retakes; "we'll smooth the trajectories afterwards"; ignoring privacy; quoting vendor throughput numbers as facts.

**Teach yourself.** hw3 is the miniature: keyboard mocap teleop → `ZarrEpisodeWriter` (`hw3_imitation_learning/hw3/teleop_utils.py`) → a_t = s_{t+1} − s_t (`scripts/compute_actions.py`) → chunk windows with `build_valid_indices` (`hw3/dataset.py`) → DAgger takeover in `scripts/dagger_eval.py`; industry adds sensors, timestamps, video codecs, labels, QA and versioning. Log-dimensionless jerk LDLJ = −ln((T³/v_peak²)∫||d²v/dt²||² dt). Damped least-squares IK for task-space devices: Δq = Jᵀ(JJᵀ + λ²I)⁻¹Δx.

**Rubric (10).** 1 clarifies task mix/embodiments/operators; 1 device choice justified by task physics; 1 sync/calibration design with numbers; 1 crash-safe recording and format split; 1 in-loop QA metrics and feedback; 1 protocol for diversity (random tasks, scene prompts); 1 keep-and-label; 1 egocentric pipeline with retargeting and validation; 1 throughput/cost arithmetic; 1 privacy/IP handling.

**Difficulty.** Senior.

---

## Case 6 — Integrating post-training (RL fine-tuning) into the pipeline safely

**Question.** "Our SFT policy sits at 70 % on a timing-belt-style insertion and cycle time is twice the scripted cell. Research wants RL fine-tuning on the real robot. Design how RL enters the pipeline — data, rewards, safety, evaluation, promotion — without breaking the base model or the arm."

**What is being probed.** Which RL recipe fits which regime (offline advantage conditioning, on-robot sample-efficient RL, RL on a VLA), reward engineering and its failure modes, safety envelopes on a 7 kg arm, catastrophic forgetting and regression gating, and how RL data flows back into the lake without polluting it.

**Clarifying questions.** Is the policy a small diffusion/ACT-style model or a 3B VLA? (→ VLA with flow head; a small task-specific head is acceptable for the first pilot.) Reset automation? (→ partial; belt can be re-tensioned by a fixture.) Intervention interface? (→ leader arm or spacemouse available.) What is the hard constraint? (→ peak force and no collisions; scrap parts tolerated.) Sim available for the task? (→ twin with sysID from Case 3.)

**Reference architecture.**
```
 base SFT VLA (registry: stable)
     |
     +--> stage 0 (offline): value function on demos + fleet rollouts + interventions -> advantage labels
     |        -> advantage-conditioned fine-tune (RECAP-style); no robot time
     +--> stage 1 (sim): PPO/RIPT-style sparse-reward RL on the twin, LoRA / action-head-only updates,
     |        KL-to-reference penalty, held-out task regression gate
     +--> stage 2 (real, HIL-SERL pattern): RLPD actor/learner, 50/50 offline-online batches, LayerNorm critic
              ensembles, high UTD, reward classifier (~200 pos / 1000 neg frames), EE-space action bounds,
              impedance control, human interventions written to BOTH buffers, 1-6 h robot time
     |
 safety: action box + rate limits -> force/torque abort thresholds -> CBF-QP -> watchdog -> E-stop
     |
 eval gate (Case 4): paired A/B vs stable on target task AND held-out tasks/instructions; forgetting check
     |
 lake: RL rollouts tagged source=rl, policy id, reward-classifier version; never mixed untagged into SFT data
```

**Component design.** *Stage 0* uses what the fleet already produces: train V(s) on demos, autonomous rollouts and interventions, label transitions with advantage, condition the policy on an advantage token and ask for high advantage at deployment (π*0.6: ~2× throughput, ~2× fewer failures on espresso/laundry/box assembly). *Stage 1* on the twin: sparse binary success, leave-one-out advantage over K rollouts of the same context, PPO-clipped updates on action log-probs (RIPT-VLA: 1-demo SFT 4 % → 97 %); for flow heads use Flow-SDE/Flow-Noise (πRL) to obtain likelihoods; RL4VLA reports PPO more reliable than GRPO/DPO for VLAs; update only LoRA adapters or the action head, alternate with SFT on successes (iRe-VLA) to keep the backbone stable. *Stage 2* on the real cell: HIL-SERL — SAC target y = r + γ(min_j Q_j(s',a') − α log π(a'|s')), symmetric offline/online sampling, learned reward classifier, bounded EE deltas over impedance control, corrections executed and stored so they shape the value function rather than being imitated verbatim; reported ~100 % on 13 contact-rich tasks in 1–2.5 h (timing belt 6 h) vs 49.7 % for HG-DAgger, cycle time 5.4 s vs 9.6 s. *Safety* is identical to deployment (Case 4) plus tighter force thresholds and an abort-and-reset routine. *Gate:* promotion requires the target-task lower CI bound to exceed stable **and** no regression on held-out tasks and paraphrased instructions.

**Data flow.** Fleet episodes → advantage labels → stage 0 candidate → sim RL → real RL with interventions → eval gate → registry → tagged RL data back to the lake → valuation decides its mixture weight.

**Metrics.** Success and cycle time with CIs; reward-classifier precision/recall against human labels; intervention rate over training hours; force-limit aborts; KL to reference policy; held-out task/language regression; robot hours per point of improvement.

**Failure modes.** Reward hacking on classifier false positives (the classifier's FPR must be below the policy's failure rate or the data degrades); forgetting language following after action-head RL; unbounded exploration on a torque-sensing arm (mitigated by EE-space bounds and impedance control, but tighten thresholds during learning); non-stationary resets and fixture wear; distribution narrowing when RL rollouts flow back untagged; instability from full-parameter RL on a 7B backbone; over-trusting sim RL gains without paired real trials.

**Scaling and cost.** Stage 0 costs GPU time only; stage 1 scales with parallel sim; stage 2 costs 1–6 h of supervised robot time per task plus reset engineering — budget one operator per cell during training; compare against the alternative of 25 DAgger episodes (hw3 scale) or 50–100 more demos.

**Strong answer.** "I would sequence RL by how much robot time it risks. Stage zero costs nothing on hardware: train a value function on everything the fleet already logged — demos, rollouts, interventions — label transitions with advantage and fine-tune the policy conditioned on it; Physical Intelligence reports roughly double throughput and half the failures from exactly this. Stage one is RL on the sysID'd twin with sparse success reward, leave-one-out advantages, PPO clipping and LoRA or action-head-only updates, with a KL penalty to the reference and a held-out regression gate for forgetting. Stage two is on-robot in the HIL-SERL pattern: RLPD with symmetric offline/online batches, LayerNorm critic ensembles and high update-to-data ratio, a binary reward classifier, actions bounded in end-effector space over the impedance controller, and human corrections written to both buffers; the paper reports near-100 % on timing-belt insertion after six hours and cycle times of 5.4 s vs 9.6 s for the imitation baseline. Safety is the same stack as deployment with tighter force thresholds during learning. Promotion is a paired A/B against stable on the target task and a no-regression check on held-out tasks and paraphrases. RL rollouts go back to the lake tagged with source and classifier version so valuation decides their weight — never silently into SFT data."

**Follow-ups.** *"Why not DAgger?"* → HIL-SERL beat HG-DAgger 100 % vs 49.7 % because corrections shape the value function and the policy optimizes cycle time, but DAgger is cheaper when the failure is coverage, not speed (hw3 Exercise 2: ≤25 takeover episodes). *"Write the SAC critic target."* → As in `hw4_reinforcement_learning/exercises/ex4_sac.py`: y = r + γ(1−d)[min(Q1', Q2')(s',a') − α log π(a'|s')], soft target update τ = 0.005, γ = 0.99, α auto-tuned. *"RL on a flow-matching head — how do you get log-probs?"* → Treat denoising as an MDP with learnable noise (Flow-Noise) or convert the ODE to an SDE (Flow-SDE), then PPO.

**Red flags.** "Just run PPO on the robot"; no reward-classifier validation; full-parameter RL on the backbone; no forgetting check; safety only inside the reward; RL data merged untagged.

**Teach yourself.** PPO clipped objective (hw4 `ex3_ppo.py`): L = E[min(r_t·A_t, clip(r_t, 1−ε, 1+ε)·A_t)], ε = 0.2, GAE λ = 0.95, target KL 0.01. RIPT/RLOO advantage: A_i = r_i − (1/(K−1))Σ_{j≠i} r_j; contexts where all K rollouts agree carry zero gradient and are resampled. RLPD's four ingredients: 50/50 sampling, LayerNorm critics, critic ensembles, high UTD. RECAP: V(s) on all experience → advantage token → condition on high advantage at deployment. GRAPE: trajectory-level DPO on success/failure pairs.

**Rubric (10).** 1 clarifies model size, reset, interventions, hard constraints; 1 staged plan by robot-time risk; 1 offline advantage conditioning; 1 sim RL with correct advantage/clipping and adapters; 1 HIL-SERL ingredients correct; 1 reward classifier with validation and its failure mode; 1 safety envelope (bounds, force thresholds, impedance, watchdog); 1 forgetting/held-out gate; 1 tagged data return to the lake; 1 cost comparison vs DAgger/more demos.

**Difficulty.** Staff.

---

## 60-second cheat sheet

1. Draw the DAG first: collection → schema/ingest → QA/valuation → generation → mixture/training → eval (sim + real) → export/deploy → fleet feedback; name one coupling per edge.
2. Schema contract: per-stream timestamps, calibration id, commands **and** states, 1 kHz torque/wrench logged raw, task/operator/scene/success/intervention labels; MCAP at the edge, chunked shards (parquet + MP4) for training.
3. Force is an input and a label; the policy commands impedance targets, the 1 kHz controller closes the force loop: τ = Jᵀ[K(x_d − x) − Dẋ] + g + Cq̇.
4. Chunk must cover latency: H·Δt ≥ T_inf, or async with g·H·Δt ≥ T_inf + T_net; pi0.5 on Thor 132 → 49 ms with FP8/NVFP4; Agile's blog: ~1.5 s/chunk on Thor, MagCache halves denoising iterations.
5. Diversity beats volume: power law in #environments/#objects, ~50 demos per configuration saturate; DROID +17 OOD points from 564 scenes.
6. Valuation tiers: telemetry + DemInf (free) → trajectory-level coverage/dedup (cheap) → influence on return (CUPID ≈ one training run) and Re-Mix weights (+32 % over hand-tuned); always A/B vs a random subset; never delete failures.
7. Sim: twin for eval, cousins for training (90 % vs 25 %); sysID ranges then randomize; MimicGen <200 → 50K; co-train at ~99 % sim with matched cameras (+38 %); gate with MMRV on a paired ladder (0.056 / r 0.924 achievable).
8. Statistics: 16/20 vs 13/20 is undecidable; Wilson CIs; ~200 trials/arm for 80 vs 90 %; pair and stop sequentially (STEP −32 %); rule of three.
9. Deployment: registry alias → engine per Jetson generation with equivalence tests → shadow → canary → staged; safety layers below the policy; rollback is a metadata change.
10. RL post-training by robot-time risk: offline advantage conditioning (π*0.6) → sim RL with LoRA/PPO (RIPT 4 → 97 %) → HIL-SERL on the cell (100 % in 1–6 h, cycle 5.4 vs 9.6 s); reward classifier validated; tagged data back to the lake.

## Sources

- Agile Robots company facts: https://www.agile-robots.com/en/solutions/diana-7/ ; https://franka.de/franka-research-3 ; https://www.agile-robots.com/en/solutions/agile-hand/ ; https://www.agile-robots.com/en/news/detail/a-gentle-introduction-to-agile-robots-and-idealworks-edge-ai-stack-for-maximum-compatibility/ ; https://www.agile-robots.com/en/news/detail/agile-robots-and-google-deepmind-partner-to-bring-intelligence-to-robotics/ ; https://www.agile-robots.com/en/news/detail/simulating-worlds-agile-robots-early-access-to-nvidia-cosmos-3/ ; https://www.agile-robots.com/en/news/detail/agile-robots-is-an-anchor-customer-for-europes-first-industrial-ai-cloud/
- VLAs and post-training: https://arxiv.org/abs/2410.24164 (π0) ; https://www.pi.website/research/knowledge_insulation ; https://arxiv.org/abs/2511.14759 (π*0.6/RECAP) ; https://arxiv.org/abs/2503.14734 (GR00T N1) ; https://arxiv.org/abs/2502.19645 (OpenVLA-OFT) ; https://arxiv.org/abs/2304.13705 (ACT) ; https://arxiv.org/abs/2302.02948 (RLPD) ; https://arxiv.org/abs/2410.21845 (HIL-SERL) ; https://arxiv.org/abs/2505.17016 (RIPT-VLA) ; https://arxiv.org/abs/2510.25889 (πRL) ; https://arxiv.org/abs/2501.16664 (iRe-VLA) ; https://arxiv.org/abs/2411.19309 (GRAPE) ; https://arxiv.org/abs/2510.06710 (RLinf-VLA)
- Data collection: https://arxiv.org/abs/2403.12945 (DROID) ; https://arxiv.org/abs/2402.10329 (UMI) ; https://wuphilipp.github.io/gello_site/ ; https://arxiv.org/abs/2410.24221 (EgoMimic) ; https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation ; https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking ; https://arxiv.org/abs/2605.26349 (DQAF) ; https://arxiv.org/abs/2108.03298 (robomimic) ; https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3 ; https://huggingface.co/blog/lerobot-datasets-v3 ; https://mcap.dev/guides ; https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/ (industry estimate)
- Valuation and curation: https://arxiv.org/abs/1703.04730 (influence functions) ; https://arxiv.org/abs/2006.14651 ; https://arxiv.org/abs/2209.05364 ; https://arxiv.org/abs/2303.14186 (TRAK) ; https://arxiv.org/abs/2506.19121 (CUPID) ; https://arxiv.org/abs/2606.16208 (ATHENA) ; https://arxiv.org/abs/2502.08623 (DemInf) ; https://arxiv.org/abs/2503.03707 (Demo-SCORE) ; https://arxiv.org/abs/2408.14037 (Re-Mix) ; https://arxiv.org/abs/2303.09540 (SemDeDup) ; https://arxiv.org/abs/2410.18647 (Data Scaling Laws) ; https://arxiv.org/abs/2210.02410 (Vendi) ; https://arxiv.org/abs/1906.03671 (BADGE)
- Simulation and sim-to-real: https://arxiv.org/abs/2310.17596 (MimicGen) ; https://arxiv.org/abs/2410.24185 (DexMimicGen) ; https://arxiv.org/abs/2406.02523 (RoboCasa) ; https://arxiv.org/abs/2503.24361 (sim-and-real co-training) ; https://arxiv.org/abs/2410.07408 (ACDC) ; https://arxiv.org/abs/2403.03949 (RialTo) ; https://arxiv.org/abs/2409.10161 (SplatSim) ; https://arxiv.org/abs/2405.05941 (SimplerEnv) ; https://arxiv.org/abs/1910.07113 (ADR) ; https://arxiv.org/abs/2305.17110 (IndustReal) ; https://arxiv.org/abs/2505.12705 (DreamGen) ; https://arxiv.org/abs/2510.20808 (reality-gap survey) ; https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is
- Evaluation, deployment, MLOps: https://arxiv.org/abs/2409.09491 (Kress-Gazit et al.) ; https://arxiv.org/html/2507.05331v1 (TRI LBM) ; https://arxiv.org/abs/2503.10966 (STEP) ; https://arxiv.org/abs/2510.04354 (SureSim) ; https://arxiv.org/html/2503.24278 (AutoEval) ; https://arxiv.org/abs/2506.18123 (RoboArena) ; https://arxiv.org/abs/2510.03827 (LIBERO-PRO) ; https://www.pi.website/research/real_time_chunking ; https://huggingface.co/docs/lerobot/en/async ; https://github.com/huggingface/lerobot/issues/3047 ; https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/ ; https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt ; https://arxiv.org/abs/2607.14488 (CBF-QP safety filter) ; https://mlflow.org/articles/what-is-canary-deployment-ai
- Course anchors: `hw3_imitation_learning/hw3/teleop_utils.py`, `hw3_imitation_learning/scripts/compute_actions.py`, `hw3_imitation_learning/hw3/dataset.py`, `hw3_imitation_learning/scripts/dagger_eval.py`, `hw3_imitation_learning/README.md`, `hw4_reinforcement_learning/exercises/ex3_ppo.py`, `hw4_reinforcement_learning/exercises/ex4_sac.py`, `hw4_reinforcement_learning/exercises/ex4_sac_config.py`, `hw2_robot_control_mdps/exercises/ex1.py` (IK), `hw2_robot_control_mdps/exercises/ex2.py` (PID).

**Unverified items in this file.** Agile's internal data formats, fleet size, whether data is collected at customer plants, and its exact edge inference numbers beyond the July 2026 blog (Xavier → Thor, ~1.5 s/chunk, MagCache) are not public; industry teleop throughput/cost figures (25–40 episodes/h, 10–30 % rejection, €/episode) are vendor estimates; ATHENA, RINSE and DQAF are 2026 preprints; the "1,000 labeled images per task" and "850 episodes/24 h" AutoEval numbers are from the paper's own setup and may not transfer to assembly cells.
