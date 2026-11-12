# System Design Cases: the Data-to-Model Pipeline

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/07_system_design_cases.md](detailed/07_system_design_cases.md).*

**How interviewers probe this area.** A 45-60 minute whiteboard round. Structure every case the same way: (1) about 3 minutes of clarifying questions, (2) draw the whole pipeline before going deep, (3) design the two stages that most move model performance in detail, (4) name metrics and failure modes, (5) close with scale, cost, and what you'd build in the first 90 days.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Case 1. Design the full data-to-model pipeline for a VLA doing connector insertion on torque-sensing arms (10 cells now, 100 next year).](#case1) | Staff |
| 🔥🔥🔥 | [Case 5. Design teleop and egocentric human data collection: 5,000 usable robot episodes per month, with QA good enough that training stops finding bad data.](#case5) | Senior |
| 🔥🔥 | [Case 2. 300k episodes, and the last two data drops didn't move real success. Design a loop that scores data, decides what to keep, and tells collection what to record next.](#case2) | Staff |
| 🔥🔥 | [Case 3. A new connector ships next month. You have 150 teleop demos and a CAD file. Design the sim and synthetic-data pipeline, and prove the sim data helps.](#case3) | Staff |
| 🔥🔥 | [Case 4. 40 cells on 3 sites. Today someone copies a checkpoint by hand and watches ten episodes. Design automatic evaluation, promotion, rollout, and rollback.](#case4) | Staff |
| 🔥🔥 | [Case 6. The SFT policy is at 70% and twice the scripted cycle time. Research wants real-robot RL fine-tuning. Design how RL enters the pipeline safely.](#case6) | Staff |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="case1"></a>

### Case 1. Design the full data-to-model pipeline for a VLA doing connector insertion on torque-sensing arms (10 cells now, 100 next year).

**🔥🔥🔥 Asked constantly** · Staff · Reported: JD core ask

> [!TIP]
> **30-second answer.** Start from two contracts: the episode schema and the evaluation protocol. Schema: per-stream timestamps in one clock, calibration ids, commanded and achieved state, raw 1 kHz torque/wrench. Record MCAP at the edge, convert to chunked training shards, keep QA and valuation as catalog columns. Model: VLM backbone + flow action expert emitting chunks, commanding impedance targets to a 1 kHz controller. Evaluate in three tiers (matched sim with MMRV, one automatic hardware cell, blind paired A/B with intervals). Deploy per-Jetson TensorRT engines with async chunking and safety layers. Close the loop with auto-labeled fleet episodes. First quarter: schema + auto-labels and the hardware eval cell.

> [!NOTE]
> **Picture it.** Designing a factory: agree on the parts spec and the quality check first, then build the machines between them.

**Key points**

- Ask first: embodiments, success definition, edge compute, data sources, on-prem vs cloud.
- Draw the whole DAG before going deep; pick the two stages that move performance most.
- Force is both an input and a label (snap events, force-limit violations).
- Numbers: ~100 GB/h raw per camera, ~2.2 TB/day compressed at 100 cells; chunk must cover inference time.
- Rubric: clarifying Qs · full DAG · schema · force · model recipe · 3-tier eval · deploy/safety · numbers · stage couplings · 90-day plan.

> [!CAUTION]
> **Don't say:** Starting with the model architecture, "log everything to CSV", force as an afterthought, no numbers.

**Follow-ups**

- *Denoising takes 1.5 s per chunk on Thor. What breaks?* → A 50-step chunk at 50 Hz lasts 1 s, so sync execution stalls: go async, cut denoising steps, quantize FP8/NVFP4, keep the impedance loop local.

![The data-to-model loop this role owns](diagrams/pipeline.svg)

*Seven stages and what flows between them. Evaluation (orange) is the instrument every other stage is tuned against, which is why it's worth building first.*

---

<a id="case5"></a>

### Case 5. Design teleop and egocentric human data collection: 5,000 usable robot episodes per month, with QA good enough that training stops finding bad data.

**🔥🔥🔥 Asked constantly** · Senior · Reported: Figure, 1X, BD guides

> [!TIP]
> **30-second answer.** Match devices to task physics: leader arms for contact-rich insertion, VR for bimanual and hand work, hand-held grippers for approach diversity. Record MCAP with hardware-triggered, PTP-synced cameras. Run QA within a minute of each episode (saturation, jerk, chatter, stall, VLM subtask progress) with feedback to the operator. Randomize task order and prompt scene changes. Label failures, never delete. For human data: glasses-based hand tracking, retarget to the robot hand, co-train in a wrist-relative frame. Handle privacy and customer IP.

> [!NOTE]
> **Picture it.** Running a film set: the right camera per shot, one clock for everyone, and a script supervisor checking each take.

**Key points**

- 5,000 usable/month at 30/h and 25% rejection ≈ 220 operator-hours ≈ 1.5 FTE (simple tasks).
- Cost per usable episode, tracked per operator and device, is the operating number.
- Blur faces and badges; per-customer data terms; on-prem storage.

> [!CAUTION]
> **Don't say:** One device for everything, no sync plan, deleting retakes, ignoring privacy.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="case2"></a>

### Case 2. 300k episodes, and the last two data drops didn't move real success. Design a loop that scores data, decides what to keep, and tells collection what to record next.

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Three tiers by cost, with cheap ones checked against expensive ones. Tier A at ingest, no policy: saturation, jerk, chatter, stall fraction, DemInf. Tier B weekly: coverage and redundancy on state-action-chunk embeddings (not frames), Vendi score, recall against deployment data. Tier C monthly: influence on closed-loop return (CUPID) and Re-Mix domain weights. A planner turns failure clusters, model disagreement, and coverage gaps into collection tickets with a cost and an expected gain, checked against measured success next month. Nothing is deleted.

> [!NOTE]
> **Picture it.** A grocery budget: check the cheap labels on everything, taste-test a sample, and restock only what actually improved the meals.

**Key points**

- Only metric that matters: Δ real success per 1,000 episodes per source.
- Always A/B the curated subset against a random subset of the same size.
- Default prior: new environments/objects over more of the same (~50 demos saturate).

> [!CAUTION]
> **Don't say:** "Quality" with no metric, deleting failures, frame-only dedup, trusting validation loss.

---

<a id="case3"></a>

### Case 3. A new connector ships next month. You have 150 teleop demos and a CAD file. Design the sim and synthetic-data pipeline, and prove the sim data helps.

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Build a twin (CAD + a quick scan) for evaluation and cousins for training. Fit contact and controller parameter ranges from the demos' wrench logs, then randomize inside them. Generate approach/grasp with MimicGen-style retargeting (keep only successes); learn the insertion phase with RL and SDF rewards over an impedance controller. Match camera extrinsics exactly. Co-train real + ~99% sim, tag every sim episode with its source. Gate on a paired sim/real ladder of checkpoints (low MMRV) and ablate sim volume.

> [!NOTE]
> **Picture it.** A flight simulator built from the real plane's blueprint, validated against real test flights before pilots rely on it.

**Key points**

- Camera misalignment cost 10-25 points; photorealism barely mattered.
- Condition on force direction, not simulated force magnitude.
- Video world models: for scene diversity, not 0.05 mm insertion.

> [!CAUTION]
> **Don't say:** "Make it photorealistic", no system ID, trusting sim contact forces, no real validation.

---

<a id="case4"></a>

### Case 4. 40 cells on 3 sites. Today someone copies a checkpoint by hand and watches ten episodes. Design automatic evaluation, promotion, rollout, and rollback.

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Three instruments and one rule. Instruments: a nightly matched-sim suite with paired seeds and tracked MMRV; an automatic hardware cell (job queue, success classifier, reset policy); blind paired A/B on real cells with Wilson intervals or sequential tests. Rule: promote by a written criterion on the lower confidence bound, never by watching ten episodes. Deploy via registry alias → per-hardware TensorRT engine with equivalence tests → shadow → canary → staged, with rollback triggers set in advance. Every episode's telemetry becomes a dataset row.

> [!NOTE]
> **Picture it.** A drug approval pipeline: lab tests, a small trial, a bigger trial, with pre-agreed stopping rules.

**Key points**

- AutoEval-style cell: ~850 episodes/day; version the classifier and reset policy too.
- Offline cells: deployment must tolerate intermittent network.
- 80% vs 90% needs ~200 trials per arm for a fixed test: pair and stop sequentially.

> [!CAUTION]
> **Don't say:** No intervals, testing on training layouts, deployment by scp, no rollback plan.

---

<a id="case6"></a>

### Case 6. The SFT policy is at 70% and twice the scripted cycle time. Research wants real-robot RL fine-tuning. Design how RL enters the pipeline safely.

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Sequence by how much robot time it risks. Stage 0 (no robot): train a value function on everything logged and fine-tune with advantage conditioning (RECAP-style). Stage 1 (sim): sparse-reward RL on the twin with leave-one-out advantages and PPO clip, updating only LoRA or the action head, with a KL penalty and a forgetting check. Stage 2 (real): HIL-SERL: half demo/half online batches, LayerNorm critic ensembles, reward classifier, bounded end-effector actions over impedance control, human corrections. Promote only if the target task improves and held-out tasks don't regress. Tag RL data by source.

> [!NOTE]
> **Picture it.** Practice on paper, then the simulator, then supervised real flights with an instructor's hand on the controls.

**Key points**

- HIL-SERL: ~100% on timing-belt insertion after ~6 h; cycle 5.4 s vs 9.6 s.
- Reward classifier false-positive rate must be below the policy's failure rate.
- Compare cost vs 25 DAgger episodes or 50-100 more demos.

> [!CAUTION]
> **Don't say:** "Just run PPO on the robot", full-parameter RL on the backbone, untagged RL data.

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
- Course anchors: `imitation_learning/hw3/teleop_utils.py`, `imitation_learning/scripts/compute_actions.py`, `imitation_learning/hw3/dataset.py`, `imitation_learning/scripts/dagger_eval.py`, `imitation_learning/README.md`, `reinforcement_learning/exercises/ex3_ppo.py`, `reinforcement_learning/exercises/ex4_sac.py`, `reinforcement_learning/exercises/ex4_sac_config.py`, `robot_control_mdps/exercises/ex1.py` (IK), `robot_control_mdps/exercises/ex2.py` (PID).

**Unverified items in this file.** Agile's internal data formats, fleet size, whether data is collected at customer plants, and its exact edge inference numbers beyond the July 2026 blog (Xavier → Thor, ~1.5 s/chunk, MagCache) are not public; industry teleop throughput/cost figures (25–40 episodes/h, 10–30 % rejection, €/episode) are vendor estimates; ATHENA, RINSE and DQAF are 2026 preprints; the "1,000 labeled images per task" and "850 episodes/24 h" AutoEval numbers are from the paper's own setup and may not transfer to assembly cells.
