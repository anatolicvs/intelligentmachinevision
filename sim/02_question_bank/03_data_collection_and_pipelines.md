# Data Collection Systems and Pipelines

Research note references: `research_notes/04_data_collection_teleop_egocentric.md`, `research_notes/07_evaluation_deployment_mlops.md`, `research_notes/repo_hw3_imitation_learning.md`, `research_notes/02_interview_questions_harvested.md`.

## How interviewers probe this area

For a Senior Robotic Learning Engineer, data collection is where systems thinking gets tested hardest: every choice here — device, format, synchronization, retake/QA policy — resurfaces stages later as a training-time artifact or an evaluation-time surprise. Interviewers build scenario prompts ("design a data collection system for a new arm doing precision assembly", "we have 10,000 h teleop + 100 h real rollouts") and grade on whether the candidate reasons end-to-end with quantified trade-offs (episodes/hour, GB/hour, ms of latency) tied to a concrete downstream consequence. The hw3 pipeline (keyboard teleop → zarr → delta actions → chunked dataset → DAgger) is fair game as an anchor — a candidate should map every hw3 component to its production analogue without hand-waving.

---

## Q1. Design a teleoperation system for a new 7-DoF arm doing precision assembly

**Question:** "We're standing up data collection for a new arm doing precision assembly — bolt insertion, connector mating. Which input device and why, and what do you log?"

**What is being probed:** Matching device properties to task properties, not defaulting to a familiar tool.

**Strong answer:** I'd use a joint-space leader-follower device in the GELLO family — under $300 BOM, ~30 min to build, no IK, no singularities. A 12-participant study found it consistently faster than VR and spacemouse on 5 bimanual tasks. That matters for contact-rich insertion specifically: task-space devices route through differential IK, `Δq = J^T(JJ^T+λ²I)^-1 Δx`, which degrades near singularities exactly where precision insertion happens; spacemouse rate control is measurably worse on rotation-heavy tasks (UMI reports zero successful tossing demos in 15 min of spacemouse teleop).

On logging: both state and command are needed. hw3's lesson is exact — gripper action is taken from the ctrl command, not the joint state, because the state saturates ("closed") once the jaw contacts an object while the command keeps encoding squeeze force; state-only logging loses the force-intent signal entirely. For assembly I'd add wrist F/T (separates "touching" from "successful insertion"), per-stream camera timestamps in a named clock, and I'd measure device-to-robot latency on day one rather than assume it — a 20 ms stale state paired with a fresh action is a full step at 50 Hz.

**Follow-ups:**
- Bimanual? → Independent leader-follower pairs (ALOHA); log inter-gripper relative pose so coordination is learnable.
- Validate kinematic equivalence? → Check GELLO's α-scaling reproduces follower workspace reachability at range-of-motion extremes before recording.
- VR instead? → Higher operator workload, usually slower on precision tasks, but higher first-attempt success on dynamic tasks — a real trade-off.

**Red flags:** No task-property justification; assuming any device gives force feedback; ignoring command-vs-state; no latency plan.

**Teach yourself:** Four teleop families: (1) joint-space leader-follower (ALOHA, GELLO) — `q_follower(t)=q_leader(t)`, no IK; (2) task-space (VR, spacemouse) — `Δq=J^T(JJ^T+λ²I)^-1Δx`; (3) hand-held end-effector (UMI) — SLAM-tracked SE(3), no robot present; (4) vision/VR hand retargeting — `argmin_q Σ||f_i(q)−αx_i||²+λ||q−q_prev||²`. Match to task: contact-rich → leader-arm; morphology-agnostic/mobile → VR; in-the-wild scale → hand-held; dexterous hands → retargeting.

**Difficulty:** senior

---

## Q2. What throughput and cost should we plan for?

**Question:** "Plan headcount and budget for 50,000 demonstrations. What numbers, and how do you get to cost/episode?"

**What is being probed:** Realistic throughput numbers and a cost model that accounts for QA rejection.

**Strong answer:** `cost/episode = (wage + amortized station + QA overhead) / (rate × (1−rejection))`. Trained operators: ~20–40 usable episodes/h on tabletop tasks, 10–20/h multi-step, 2–4/h hard bimanual — novices ramp from 8–12/h to 20–40/h over 2–3 weeks; 45-min session limits; 10–30% QA rejection [industry estimate, vendor blogs]. At $40/h and 30 usable/h that's ~$1.33/episode → 50k episodes ≈ $67k; the same wage at 4/h bimanual gives $10/episode, a 7.5x swing from task difficulty alone. ALOHA-class stations are <$20k and amortize across thousands of episodes.

Academic calibration: ALOHA got 50 demos/task in 10–20 min usable data (30–60 min wall clock incl. resets); UMI hit ~117 episodes/person-hour because a hand-held device removes the robot-reset bottleneck entirely — the single biggest throughput lever after device choice, when the task tolerates it.

I'd also budget intervention data (DAgger/RaC) separately — cost is ~one operator per deployed robot, but only corrected seconds are recorded, so cost per *informative* step is far lower than fresh demos.

**Follow-ups:**
- Reduce rejection rate? → Real-time per-episode feedback during collection (DQAF raised success 66.7%→93.3%).
- Novices vs experts? → For a multi-month program, novices are cheaper over the full ramp curve; for a short burst, hire experts.
- New task vs more data on existing task? → New task = fixed setup/QA cost dominates; existing task = the throughput table above.

**Red flags:** One throughput number for all tasks; ignoring QA rejection cost; not separating intervention cost from bulk-demo cost.

**Teach yourself:** Task difficulty moves throughput by 10x (2–4/h vs 20–40/h), which dominates cost far more than wage differences. Hand-held devices post the highest raw throughput by removing robot-reset time, at the cost of needing a kinematic-feasibility filter before use.

**Difficulty:** senior

---

## Q3. Why did ACT chunk 100 actions at 50 Hz, and how does that constrain collection?

**Question:** "ACT predicts action chunks. Why, and what does that mean for how episodes must be collected and structured?"

**What is being probed:** Compounding-error understanding and its data-collection implications.

**Strong answer:** Single-step BC compounds error: every 20 ms decision is a fresh chance to drift off-distribution. Chunking predicts k future actions from one observation, cutting decision frequency by k; on ALOHA's insertion task, success went 1% (k=1) → 44% (k=100). At inference, ACT overlaps chunk predictions and temporally ensembles with `w_i=exp(−m·i)`, i = steps since that prediction, normalized by Σw_i.

Consequence for collection: every training sample needs a full future chunk, so episodes can't be arbitrarily short or cut mid-task. hw3's `build_valid_indices` enforces this — only start indices `t∈[start, end−H]` are kept, so an episode shorter than H is dropped entirely, and the last H−1 potential samples near any episode's end are lost. `dagger_eval.py` mirrors this with a 17-step (1.7 s) grace period after success so the in-flight chunk isn't truncated. Lesson: fix chunk size before setting episode-length policy, and always run a few steps past the success frame.

**Follow-ups:**
- Trade-off of large chunks? → Less reactivity mid-chunk; ACT compensates via temporal ensembling rather than shrinking H.
- Interacts with LeRobot async inference? → Async client requests a new chunk only when the queue drops below `g·H`, trading idle time vs reactivity.
- Same chunk size for fast vs slow tasks? → No — scale H to the task's natural decision frequency.

**Red flags:** No link to compounding error; unaware short episodes get silently dropped; conflating temporal ensembling with plain chunk concatenation.

**Teach yourself:** DAgger-style analysis: naive BC cost grows ~O(T²ε) under covariate shift vs O(Tε) for an on-distribution expert. Chunking reduces independent decision points per unit time, not distribution shift itself (DAgger's job). Ensembling weight: `w_i=exp(−m·i)/Σ_j exp(−m·j)`.

**Difficulty:** senior

---

## Q4. Explain hw3's delta-action convention and why the gripper is different

**Question:** "Actions are `a_t = s_{t+1} − s_t`. Why, and why is the gripper handled differently?"

**What is being probed:** Whether the candidate implemented this (`scripts/compute_actions.py`) and grasps the general command-vs-state principle.

**Strong answer:** `compute_actions.py` derives actions offline from consecutive achieved states: translation `a_t=p_{t+1}−p_t`; rotation `q_rel=q_{t+1}⊗q_t*` converted to Euler. The last step of each episode is dropped (no successor). Deltas center the action distribution near zero and remove absolute-position dependence, keeping MSE well-conditioned; the cost is drift under long open-loop integration, part of why chunking pairs with re-planning.

The gripper is the exception: `action_gripper` is copied from the recorded jaw *control command*, not the joint state, because the joint state saturates on contact (reads "closed", stops changing) while the command keeps encoding increasing squeeze force. Differencing the state would train every successful grasp as "action→0" exactly when the policy needs to squeeze harder — a silent bug invisible in offline MSE but fatal to closed-loop success. General rule: log the command stream alongside achieved state, never assume one reconstructs the other under contact.

**Follow-ups:**
- What breaks if gripper is differenced? → Policy learns to release at contact instead of squeezing; invisible in training loss, shows up only in closed-loop eval.
- UMI's action convention? → Relative trajectory `a_{t+k}=T_t^{-1}T_{t+k}`, frame-invariant, no global calibration needed.
- OXE canonical space? → 7-D EE vector (xyz, rpy, gripper), normalized per dataset — pools 60 datasets cheaply but discards joint-space info.

**Red flags:** Treating gripper action as "same as state"; can't state the quaternion-delta formula.

**Teach yourself:** `a_t^pos=p_{t+1}−p_t`; `q_rel=q_{t+1}⊗q_t^{-1}` → Euler. At inference the predicted delta is inverted and left-multiplied onto the current mocap target, consistent with the offline convention. Any actuator with a nonlinear/saturating command-to-achieved relationship (grippers under contact, motors at stall) needs both signals logged.

**Difficulty:** senior

---

## Q5. What is UMI's trick for deploying data collected without a robot?

**Question:** "UMI collects with a hand-held gripper, no robot present. How does that data end up controlling a real robot, and what are the limits?"

**What is being probed:** Embodiment-gap bridging technique plus honest limitation awareness.

**Strong answer:** UMI is a $73 hand-held gripper with a GoPro (fisheye + mirrors) and IMU; pose comes from offline ORB-SLAM3 (ATE 6.1 mm/3.5°). With no robot at collection time, actions are recorded as a *relative* SE(3) trajectory, `a_{t+k}=T_t^{-1}T_{t+k}` — pose k steps ahead relative to the current gripper pose, not a world frame — so a policy trained on it deploys on any robot able to track that relative trajectory, no shared global calibration required.

Two more pieces close the gap: latency matching — align every stream to the highest-latency stream (usually camera), send actions ahead by measured execution latency (QR-code screen test for camera latency, sinusoid cross-correlation for robot latency); and kinematic-feasibility filtering — discard demos the target robot physically cannot execute.

Limits: no robot dynamics or force feedback at collection time, so contact-rich, force-critical tasks are poorly represented (why leader-arm teleop wins for the Q1 assembly scenario); SLAM needs visual texture; the 780 g gripper mass differs from a lighter real end-effector. UMI's own numbers: 1,400 episodes / 30 locations / 12 person-hours (~117/h), 3x faster than spacemouse — the gain is from removing robot-reset time, not from the relative-action trick itself.

**Follow-ups:**
- Why relative, not absolute SE(3)? → No shared world frame across in-the-wild sessions; relative actions sidestep registration entirely.
- Validate transfer before real hardware? → Sim replay of relative trajectories on the target robot's kinematic model, plus feasibility filtering.
- When combine with leader-arm data? → UMI for reach/approach diversity, leader-arm for the contact/insertion phase.

**Red flags:** "Just recorded poses" with no frame-invariance point; claiming UMI captures force.

**Teach yourself:** `a_{t+k}=T_t^{-1}T_{t+k}` — the standard action-in-moving-frame trick for frame-invariance. Latency compensation: action for logical time t issued at t−ℓ, ℓ measured by cross-correlating a known input against the measured output.

**Difficulty:** senior

---

## Q6. Robot teleop hours vs. egocentric human hours — how do you decide?

**Question:** "Fixed budget: more robot teleop, or egocentric human video? How do you decide?"

**What is being probed:** Marginal-value reasoning and awareness of embodiment-gap bridging, not a binary answer.

**Strong answer:** Not either/or — EgoMimic's result is the sharpest data point: 1 h Aria-glasses hand data + 2 h robot data beat 3 h robot alone, +34–228% depending on task, same total budget. The ceiling on human data is enormous (Ego4D 3,670 h, EgoDex 829 h with full 3D hand tracking) versus what any company collects with robots.

But it only helps if you close two gaps: observation (egocentric camera/human hands vs. robot camera/gripper) and action (21-landmark hand vs. 1-DoF gripper). EgoMimic masks hands/arms out of both domains and mounts the robot camera to approximate the glasses' viewpoint rather than trying to be viewpoint-invariant by brute force. Hand pose comes from on-device tracking (Aria MPS: 21 landmarks/hand, 6-DoF wrist, 30 Hz) or offline estimation (HaMeR → MANO: 45 pose dims + 3 global + 10 shape).

Practically, I'd run a marginal-value ablation (small increments of human hours against a fixed robot baseline) rather than assume EgoMimic's ratio transfers to every task — it's conditional on the masking/retargeting infrastructure being built well. Robot data still buys real contact dynamics and actuator behavior that human data structurally cannot, so for force-critical tasks I'd weight the budget toward robot hours regardless of the general ratio.

**Follow-ups:**
- No time to build masking/retargeting? → Human data's value drops sharply — treat it as visual pretraining signal, not direct action labels.
- Retarget to a 3-finger gripper? → Wrist-relative fingertip targets from MANO/HaMeR or Aria, `argmin_q Σ||f_i(q)−αx_i||²+λ||q−q_prev||²`; pinch aperture → gripper width; validate via sim replay.
- Tesla's reported shift to helmet rigs? → Signal only, press-reported not primary [reported].

**Red flags:** Binary either/or framing; quoting EgoMimic's ratio as universal; no mention of the observation/action gap.

**Teach yourself:** Bridging techniques: masking (hide hands/arms in both domains), wrist-relative frames, matched camera placement, fingertip retargeting via the optimization above. MANO: 15 joints × 3 axis-angle (45) + 3 global + 10 shape params.

**Difficulty:** staff

---

## Q7. Which per-episode quality metrics would you compute automatically?

**Question:** "Design automated QA for a teleop program. What metrics per episode, and what do you do with them?"

**What is being probed:** Going beyond success/fail to a real quality-scoring, closed-loop system.

**Strong answer:** Four cheap, label-free metrics, each mapping to a known failure mode: (1) action-limit saturation — fraction of commands near actuator limits, flags a bad control mapping or an operator fighting the workspace; (2) smoothness via dimensionless jerk, `DJ=(T³/v_peak²)∫||d²v/dt²||²dt`, `LDLJ=−ln(DJ)` — scale/duration-invariant so episodes of different lengths compare; sign convention is inconsistent across sources, so I'd fix and document one; (3) gripper chatter — open/close transitions per second, usually device noise or hesitation; (4) stalling fraction — near-zero-action steps, the automatable version of idle filtering (Q9).

Combine into a 0–10 score with thresholds calibrated per task from a small expert reference set's percentiles, not one global threshold. Close the loop: DQAF (2026) generates natural-language per-episode feedback (43 s latency, mostly overlapped) and, in a 3-operator/30-trial pilot, raised success from 66.7% to 93.3% while cutting errors from 2.0 to 1.0/episode, and caught 85.7% of true failures (24/28) at 2 false positives over 100 episodes — good enough to gate at collection time. Store scores as versioned columns, never overwrite, so a data-valuation stage can query by quality without re-deriving it; track per-operator aggregates over time (feeds Q25's debugging workflow).

**Follow-ups:**
- Auto-reject on score? → Flag for feedback during collection; only exclude from training after human spot-review — a metric can false-positive on legitimately hard motions.
- New task, no reference data? → Collect ~10–20 episodes from the best operator first, derive percentiles from that.
- Risk of gaming the metric? → Don't expose the raw formula to operators; audit metric-vs-actual-success correlation periodically.

**Red flags:** Only success/fail as a signal; no concrete formula; automatic silent rejection with no human loop; one global threshold across tasks.

**Teach yourself:** `LDLJ=−ln[(T³/v_peak²)∫||d²v/dt²||²dt]`. Stalling: idle(t)=1 if `||a_τ||<ε ∀τ∈[t,t+k]` (ε≈2% of per-dim action std, k≈0.5 s). Chatter rate = transitions / episode duration (s).

**Difficulty:** senior

---

## Q8. Should failed episodes be deleted?

**Question:** "An episode fails. Delete or keep, and why?"

**What is being probed:** Understanding that failure data has downstream value beyond BC.

**Strong answer:** Keep it, flag it, record why. DROID kept ~16k unsuccessful trajectories alongside its 76k successes — excluded from the headline BC count, never discarded from storage. The reason: verifiers, reward models and offline RL all need negative examples to train at all; a success-only store forces synthetic negatives, strictly worse than real failures already produced. RaC-style recovery-focused collection needs states genuinely on the way to failing to demonstrate rewind-then-correct behavior — you can't manufacture those without real failures on record.

The only correct place for a strict success filter is a plain-BC training run ("imitate what worked") — apply that as a *dataset view* (a query), not a deletion, so one raw store serves both BC and every failure-aware downstream use. Minimum metadata either way: success flag, operator id, task string, scene id, retake reason, hardware/software version, calibration id — without these, even a kept failure isn't queryable.

**Follow-ups:**
- Storage cost of keeping everything? → Roughly proportional to episode count either way (video dominates); re-collecting failure data later for a verifier costs far more.
- Prevent BC contamination? → Query-time filter on success flag; training jobs pin a filtered snapshot.
- Hardware-fault failure vs task failure? → Separate retake_reason categories; hardware faults are usually excluded from all uses, task/operator failures are the useful category.

**Red flags:** "Delete failures, they're noise"; no mention of verifiers/reward models/offline RL as consumers.

**Teach yourself:** hw3 does the opposite by design: `discard_episode()` truncates the zarr arrays back to the last `episode_ends` boundary, so a retake leaves no trace — fine for a homework-scale clean training set, exactly the pattern to not replicate in production.

**Difficulty:** senior

---

## Q9. How do idle segments hurt training, and how would you filter them?

**Question:** "An operator pauses mid-demo. What does that do to a BC policy, and what's your filter?"

**What is being probed:** Concrete mode-averaging mechanism plus an implementable rule.

**Strong answer:** MSE training converges to the conditional mean of observed actions at similar states. A 3 s pause at 50 Hz is 150 near-zero-action samples at nearly the same state; that mass pulls the learned output toward zero at that state region, so the policy can stall at deployment when it revisits a similar state — hw3's README warns exactly of this "do nothing" bias.

Filter: mark step t idle if `||a_t||<ε` for ≥k consecutive steps, ε relative to per-dimension action std (~2%) so it generalizes across action spaces, k ≈ 0.5 s so brief intentional micro-pauses (settling before a grasp) survive. Drop or down-weight the *interior* of an idle run but keep the first/last few steps — a deliberate stop before a grasp is meaningful signal, not noise. This is the same statistic DQAF calls "stalling fraction," so idle filtering and quality scoring share one computation in a mature pipeline.

**Follow-ups:**
- Task genuinely requires holding still? → Whitelist known hold segments (scripted marker or sub-task boundary annotation) so the blanket rule doesn't misfire.
- Before or after delta actions? → After — compute deltas over the full episode first, then flag on the resulting norms.
- Interacts with chunking? → Down-weighting avoids reworking chunk-window bookkeeping that hard-dropping would require.

**Red flags:** "Just delete pauses" with no threshold rule; blanket-deleting entire idle runs including edges.

**Teach yourself:** MSE under multimodal/ambiguous targets converges to `argmin_a E[||a−a*||²] = E[a*|s]`; a large idle mass at s pulls that conditional mean toward zero even where live behavior should keep moving.

**Difficulty:** senior

---

## Q10. Design a language-annotation pipeline for 500 hours of teleop data

**Question:** "500 hours, no language labels. How do you attach instructions at scale?"

**What is being probed:** Retroactive/hindsight annotation knowledge and the consistency-vs-richness trade-off.

**Strong answer:** Two of the three known patterns, chosen for scale. First, hindsight VLM labelling of segmented clips — Figure's Helix pattern: prompt a VLM "what instruction would you have given the robot to get this action?" over a short clip; zero added operator time, scales purely with compute. Second, for long episodes spanning multiple sub-tasks, hierarchical segmentation: a frontier VLM ingests video + proprioception, generates candidate sub-task descriptions, temporally segments the episode, then diversifies phrasing (object/spatial modifiers only) — the generate→segment→diversify pattern used on Bridge-v2-style trajectories. Crowd instructions per episode (DROID: up to 3/episode) I'd reserve for a small eval/audit subset, not the full 500 h.

The trade-off to actively manage is consistency vs. richness: a task-conditioned policy keys on recurring verbs, so I'd constrain the VLM to a fixed action-verb vocabulary at the segmentation stage and apply diversification only to modifiers, not verbs. I'd sample-audit ~5% of labels against video before trusting the pipeline at scale, and re-audit whenever the labeling model/prompt changes.

**Follow-ups:**
- Consistent mislabeling? → The 5% audit catches it; re-run affected batches after fixing the prompt/model.
- Validate without full human review? → Cross-check instruction-vs-frame similarity with a second VLM or CLIP-style score, flag low-similarity pairs.
- Re-annotate after a model upgrade? → Store labels as versioned columns tied to labeler version, never overwrite; training jobs pin a label version.

**Red flags:** Only one annotation pattern named; no verb-vocabulary constraint (policy ignores conditioning); full human labeling proposed as the primary plan at 500 h scale.

**Teach yourself:** Pattern fit: crowd instructions — highest quality, doesn't scale past a few thousand episodes; hindsight VLM — cheap, scales with compute, needs vocabulary control; hierarchical segmentation — needed when one episode spans multiple sub-tasks.

**Difficulty:** senior

---

## Q11. Failure modes of using autonomous rollouts as training data, and RaC as a mitigation

*(The third JD-named collection mode, scripted/procedural policies, gets its own treatment in Q15 — different risk profile from the self-imitation risk below.)*

**Question:** "You want to bootstrap training data from the policy's own rollouts. What can go wrong, and how does RaC address it?"

**What is being probed:** Self-imitation/distribution-narrowing risk, verifier reliability, and precise understanding of RaC's two-phase structure.

**Strong answer:** Core risk is self-imitation: retraining on the policy's own (filtered) rollouts reinforces its existing style, not just its competence, narrowing dataset diversity across iterations even as episode count grows. Second risk: verifier false positives — if a VLM/success-detector's false-positive rate exceeds the policy's true failure rate, "verifier-accepted" rollouts add confidently-mislabeled negatives disguised as positives.

Mitigations in order: keep a human gate (DAgger/RaC) rather than fully autonomous accept/reject; track the verifier's precision against a held-out human-labeled sample explicitly; enforce a mixing ratio keeping a meaningful fraction of retraining data as original human demos; maintain a fixed, never-autonomously-sourced eval set per iteration so narrowing shows up as a measured success-rate drop, not invisible.

RaC is the sharpest mitigation for long-horizon tasks specifically: on imminent failure, the operator first *rewinds* to a known in-distribution state (recovery segment), then completes the sub-task from there (correction segment) — both recorded and paired. This differs from plain human-gated DAgger, which records takeover data from wherever the policy happened to fail, possibly a hard-to-recover-from state. Aggregated recovery segments teach a general, reusable "return to safety" skill that transfers across different specific failure points — exactly what a long task needs, since per-step error compounds multiplicatively over a long horizon and you can't collect a dedicated correction demo for every possible failure point.

**Follow-ups:**
- Detect distribution narrowing after the fact? → Compare action/state-embedding distribution across iterations (KL or drift metric); shrinking variance is the signature.
- Is plain DAgger immune? → Full DAgger (expert labels every visited state) avoids self-imitation since labels always come from the expert; human-gated DAgger (hw3) intervenes only sometimes, biasing toward recovery from wherever the human intervened — milder, related bias.
- Tag RaC data specially? → Yes — source type (recovery/correction/original demo) in metadata so the mixing ratio and its eval contribution can be controlled and measured.

**Red flags:** "More rollout data is always better"; no verifier-precision tracking; describing RaC without the two-phase recovery-then-correction structure.

**Teach yourself:** Verifier reliability budget: added data helps roughly while `p_fp < p_fail` (verifier false-positive rate below policy's true failure rate). Long-horizon compounding: failure probability grows roughly with horizon length under per-step error; recovery skill breaks this by letting the policy "reset" its effective position rather than needing zero cumulative error.

**Difficulty:** staff

---

## Q12. MCAP vs. zarr vs. LeRobot v3 vs. RLDS — where does each live?

**Question:** "Where does each of these formats actually belong in a production pipeline, and why not use one everywhere?"

**What is being probed:** Recording-time vs. training-time requirements are genuinely different and can't be collapsed.

**Strong answer:** Recording needs append-only, crash-safe, indexed, multi-schema storage without knowing episode length in advance — MCAP's job: mixes ROS/Protobuf/JSON-Schema/FlatBuffers streams in one file, survives crashes mid-write, has been rosbag2's default since ROS 2 Iron (2023). Its weakness: sequential layout, no efficient random access to an arbitrary timestep — fatal for a shuffled training data loader.

Training needs the opposite: chunked, compressed, random-access. zarr (hw3, Diffusion Policy) stores `data/*` arrays + `meta/episode_ends`; hw3's writer uses 12-row chunks, Blosc zstd-3, bit-shuffle. HDF5 (robomimic) is similar but weaker for cloud/parallel writes. RLDS (OXE, DROID) is TFDS/tfrecord-based, sequential, pairs naturally with TF/JAX loaders. LeRobotDataset v3 solves v2's filesystem problem (one file per episode → metadata nightmare at scale) by packing many episodes per Parquet shard and per MP4 shard, plus a relational `meta/episodes/` table and Hub streaming.

Pipeline: record in MCAP at the edge → ingestion validates schema/timestamps/calibration and converts to LeRobot v3 (or zarr) → a separate catalog table (Parquet/Iceberg) holds per-episode metadata and quality scores so metadata queries never touch bulk video/state arrays.

**Follow-ups:**
- Skip MCAP, record directly into zarr/LeRobot? → Loses crash-safety; a mid-write crash on a chunked columnar format under active write risks corrupting or losing the whole episode.
- What does LeRobot `finalize()` do? → Flushes buffered episode metadata, closes Parquet footers — skip it, shards are corrupt; analogous to hw3's `flush()`.
- RLDS↔LeRobot round trip? → Converters exist; RLDS's canonical 7-D EE action is a lossy compression of any richer per-embodiment action, so a round trip can lose joint-space info.

**Red flags:** One format for both recording and training; not knowing MCAP lacks random access.

**Teach yourself:** Recording needs append-only/crash-safe/multi-schema; training needs random-access/chunked/compressed. hw3's zarr layout (`data/*` + `meta/episode_ends`) is the same pattern LeRobot/Diffusion Policy use, minus the video-shard and relational-metadata layer.

**Difficulty:** senior

---

## Q13. Estimate storage for 1,000 h with 3 cameras, and synchronize the rig

**Question:** "Back-of-envelope storage for 1,000 h, 3 cameras — raw and compressed — and how do you keep three cameras and a robot on another host time-aligned?"

**What is being probed:** Correct order-of-magnitude arithmetic tied to a codec decision, plus real hardware-sync knowledge.

**Strong answer:** 640×480 RGB @ 30 Hz = 921.6 kB/frame × 30 ≈ 27.6 MB/s ≈ 100 GB/h/camera raw; 3 cameras × 1,000 h ≈ 300 TB raw. Compressed at ~2 Mbit/s ≈ 0.9 GB/h/camera (~110x smaller) → ≈ 2.7 TB compressed, consistent with LeRobot's own reference (yaak-ai/L2D-v3: 10k episodes ≈ 500 GB). This gap drives the codec choice: LeRobot defaults to AV1/libsvtav1 (yuv420p) for the best throughput/size trade-off, h264 as a fallback. Codec choice really trades size against decode cost and random-access cost via keyframe interval `g`: longer interval compresses better but slows random access (decode must walk back to the nearest keyframe) — a real tuning knob for a training loader doing random-access sampling, not just a compression setting.

On sync: every sample needs the sensor's own capture timestamp in a shared clock, not just receive time. Hardware-triggered global-shutter cameras timestamp at trigger + exposure/2; rolling-shutter at mid-exposure. Multi-host rigs run PTP (IEEE 1588) against a grandmaster (often GNSS), tighter than LAN NTP. Numerically: a skew δ introduces label error ≈ `ṡ·δ`; at 50 Hz, 20 ms skew is a full missed step — the policy learns to act on stale information, a silent lag bug, not an obvious loss spike. LeRobot enforces `tolerance_s=1e-4` against the fps grid; UMI tolerates ≤1/60 s bimanual soft-sync; Humanoid Everyday reports sub-ms sync at 30 Hz across 6 modalities.

**Follow-ups:**
- Higher resolution? → Raw scales ~linearly with pixel count; compressed scales sub-linearly (codecs exploit spatial redundancy better) — re-run the math, don't assume a fixed ratio.
- Non-video data storage cost? → Negligible — kilobytes/s vs. video's tens of MB/s; video dominates the budget.
- Discover a sync bug after the fact? → Cross-correlate a known excitation (commanded sinusoid) against observed trajectory, same technique as latency measurement (Q5/Q16).

**Red flags:** Raw-vs-compressed ratio off by orders of magnitude; only "use NTP" for sync, no mid-exposure convention or `ṡ·δ` argument; not knowing hw3's sim is deterministic and single-clock, so it has no sync problem at all.

**Teach yourself:** `bytes/s = W×H×channels×fps`; 640×480×3×30 ≈ 100 GB/h raw. PTP (IEEE 1588): sub-µs multi-host clock sync against a grandmaster. Label error from skew: first-order Taylor, `ṡ(t)·δ`.

**Difficulty:** senior

---

## Q14. What metadata must accompany every episode?

**Question:** "Beyond raw sensor streams, what metadata is mandatory on every episode, and why each field?"

**What is being probed:** Traceability/debuggability thinking, not just modeling-relevant fields.

**Strong answer:** Task string + stable task id (task-conditioned training, filtering); success flag (BC-view vs. failure-view, Q8); operator id (per-operator quality drift, Q25-style debugging); scene id (measuring/enforcing diversity — DROID's diverse-scenes-beat-a-fixed-20-scene-subset-at-equal-size finding is only actionable with this field); calibration id (any 3D augmentation, point-cloud policy, sim replay, eval reproducibility — without it you can't tell which calibration a given episode's pixels correspond to); hardware/firmware version (a silent firmware update can shift the action-to-motion mapping — without this field a later regression can't be traced to a specific change date); retake reason (hardware fault vs. task failure vs. operator error); fps and clock source (Q13's sync checks); normalization stats, versioned (a policy trained on one normalization and evaluated under another silently breaks with no error).

Design principle: every field exists because a specific downstream consumer needs to query on it — cut anything I can't name a consumer for, since unused metadata still costs schema-maintenance burden and tends to rot. Store as a separate catalog table (Parquet/Iceberg) so metadata queries never touch bulk data, and version dataset *snapshots* (immutable, content-hash-addressed) so a registry links model → snapshot → episode → raw file, and a bad episode traces to every model ever trained on it.

**Follow-ups:**
- What does hw3 have vs. lack? → Task implied by folder path plus one-hot goal for multi-cube; no operator id, no calibration id (sim has none), no retake reason (discard truncates silently).
- Enforce schema completeness? → Automated ingestion-time validation, reject/flag missing required fields, periodic audits per operator/session.
- Calibration changes mid-program? → New calibration id per recalibration; old id stays valid for its episodes — why calibration is per-episode, not a global setting.

**Red flags:** Vague "lots of metadata" with no field-to-use-case link; missing calibration id or firmware version (the two fields most likely to explain a later mystery regression).

**Teach yourself:** Field → consumer mapping is the organizing principle (task id → conditioning; success → BC/failure views; operator id → quality tracking; scene id → diversity; calibration id → 3D/eval; firmware → root-cause; retake reason → failure taxonomy; fps/clock → sync validation; norm stats → train/eval alignment). Dataset versioning: immutable content-hash snapshots (DVC-/lakeFS-style).

**Difficulty:** senior

---

## Q15. When are scripted/procedural demonstrations worth collecting, and what do they cost you?

**Question:** "Besides teleop and autonomous rollouts, the JD calls out scripted policies as a third collection mode. When would you actually use motion-planner or state-machine-generated demos, and what's the catch?"

**What is being probed:** Whether the candidate treats scripted data as a real, distinct lever in the coverage/cost trade-off rather than an afterthought to teleop, and understands its narrowness cost precisely.

**Strong answer:** Scripted policies — a motion planner or hand-written state machine executing a known task in sim (or MimicGen-style transformation of a handful of human demos into many procedurally-varied ones) — are the cheapest way to fill coverage: near-zero marginal cost per episode once the script/transform exists, so they're the right tool for driving up scene/object/pose *count* rather than behavioral *richness*. I'd reach for them specifically to pad the long tail of a distribution — many easy variations of a task teleop already covers well — freeing operator hours for the hard, contact-rich, or genuinely novel cases only a human can demonstrate.

The catch is narrowness: a script encodes one (or a small parameterized family of) motion strategy, so it doesn't capture the natural variability — hesitations, recovery micro-adjustments, varied approach angles — that makes human data generalize. robomimic's finding is the concrete evidence: machine-generated demonstrations behave differently from human demonstrations depending on the downstream algorithm — offline RL and BC don't rank data sources the same way, so "more scripted data" doesn't uniformly help the way more good human data does. It's also the sharpest instance of the real-to-sim-to-real problem: a scripted-in-sim demo is only as good as the sim's fidelity to the deployment scene and dynamics, so I'd treat scripted/sim volume as a coverage multiplier layered on top of a human-demo core, validated by held-out real-world eval, never as a substitute for it.

**Follow-ups:**
- How much of a dataset should be scripted? → Task-dependent; I'd budget it against a marginal-value ablation like Q6's, watching real-eval success rate, not just training loss, since scripted-data gains can look good offline and fail to transfer.
- Scripted data for a real (non-sim) robot? → Same idea via a state machine driving the real arm through known waypoints, cheaper than teleop for one repeated primitive but riskier — no human safety judgment mid-execution.
- How does this interact with autonomous rollouts (Q11)? → Different risk profile: scripted data doesn't self-imitate a learned policy's biases, but it can bake in the scripter's own narrow strategy just as durably; both need a diversity check against the human-demo distribution before being trusted as a large fraction of training data.

**Red flags:** Treating scripted data as strictly worse or strictly interchangeable with teleop data; no mention of the offline-RL-vs-BC sensitivity; missing the sim-fidelity dependency for sim-scripted data.

**Teach yourself:** Coverage vs. richness is the organizing axis for all three JD-named collection modes: teleop (Q1–Q6) buys richness/behavioral fidelity at high per-episode cost; autonomous rollouts (Q11) buy scale but risk self-imitation; scripted policies buy coverage at near-zero marginal cost but risk narrowness and algorithm-dependent transfer (robomimic).

**Difficulty:** senior

---

## 60-second cheat sheet

1. Four teleop families: joint-space leader-follower (GELLO <$300, ALOHA <$20k), task-space (VR/spacemouse via `Δq=J^T(JJ^T+λ²I)^-1Δx`), hand-held end-effector (UMI, SLAM-tracked, no robot), vision/VR hand retargeting. Leader arms and VR beat spacemouse on contact-rich/rotation-heavy tasks.
2. Throughput [industry estimate]: 20–40 usable episodes/h simple, 10–20/h multi-step, 2–4/h hard bimanual; UMI ~117/h in the wild (no robot-reset step); 10–30% QA rejection.
3. hw3's `a_t=s_{t+1}−s_t`: centers/decouples the action distribution from absolute position; rotation via `q_rel=q_{t+1}⊗q_t*`; gripper action always from the *command*, never the state, since state saturates under contact.
4. Action chunking (ACT): 1%→44% success (k=1→100); temporal ensembling `w_i=exp(−m·i)`; short episodes get dropped entirely by chunk-window logic (hw3's `build_valid_indices`), so episode-length policy must account for chunk size.
5. Egocentric human data complements, doesn't replace, robot hours: EgoMimic's 1 h human + 2 h robot beats 3 h robot alone (+34–228%); bridge via masking, wrist-relative frames, matched camera placement, MANO/HaMeR or on-device retargeting.
6. Keep failure data — DROID kept ~16k failures alongside 76k successes for verifiers/reward models/offline RL/RaC; filter to success-only only as a query-time BC view.
7. Idle segments cause MSE mode-averaging toward zero action; filter `||a_t||<ε` for k steps, keep run edges.
8. Autonomous rollouts risk self-imitation and verifier false positives; mitigate with a human gate, tracked verifier precision, a mixing ratio, and a fixed eval set per iteration; RaC's recovery-then-correction pairing is the sharpest fix for long-horizon compounding.
9. Format split: MCAP (append-only, crash-safe, no random access) at the edge; zarr/HDF5/LeRobot v3/RLDS (chunked, random-access, compressed) for training. LeRobot v3 fixed v2's one-file-per-episode filesystem problem.
10. Sync/timestamping is load-bearing: mid-exposure timestamps, PTP across hosts, `tolerance_s=1e-4` (LeRobot); label error ≈ `ṡ·δ` (20 ms skew = a full step at 50 Hz). Video: ~100 GB/h/camera raw, ~0.9 GB/h/camera compressed (~110x); AV1/libsvtav1 is LeRobot's default.
11. Scripted policies (motion planner/state machine in sim, MimicGen-style demo transformation) are the cheapest coverage lever — near-zero marginal cost per episode — but narrow: robomimic shows machine-generated data behaves differently from human data under offline RL vs BC, so scripted volume layers on top of a human-demo core, not in place of it.

## Sources

- ALOHA/ACT: https://arxiv.org/abs/2304.13705 — Mobile ALOHA: https://arxiv.org/abs/2401.02117 ; https://mobile-aloha.github.io/ — ALOHA 2: https://arxiv.org/abs/2405.02292
- GELLO: https://wuphilipp.github.io/gello_site/ ; https://arxiv.org/abs/2309.13037
- UMI: https://arxiv.org/abs/2402.10329 — Fast-UMI: https://arxiv.org/pdf/2510.08022
- DexCap: https://dex-cap.github.io/ ; https://arxiv.org/abs/2403.07788 — Open-TeleVision: https://arxiv.org/pdf/2407.01512 — AnyTeleop: https://arxiv.org/abs/2307.04577
- Device studies: https://arxiv.org/html/2601.13042 ; https://arxiv.org/html/2603.00020
- DROID: https://arxiv.org/abs/2403.12945 ; https://droid-dataset.github.io/ — Open X-Embodiment: https://arxiv.org/abs/2310.08864
- π0: https://arxiv.org/abs/2410.24164 — π0.5: https://www.pi.website/blog/pi05 ; https://arxiv.org/pdf/2504.16054 — Figure Helix: https://www.figure.ai/news/helix
- Ego4D: https://arxiv.org/abs/2110.07058 ; https://ego4d-data.org/ — Ego-Exo4D: https://ai.meta.com/blog/ego-exo4d-video-learning-perception/
- Project Aria MPS: https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking
- EgoDex: https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation ; https://github.com/apple/ml-egodex
- EgoMimic: https://egomimic.github.io/ ; https://arxiv.org/abs/2410.24221 — HaMeR: https://arxiv.org/abs/2312.05251 — Humanoid Everyday: https://arxiv.org/pdf/2510.08807
- robomimic: https://robomimic.github.io/study/ ; https://arxiv.org/abs/2108.03298 — DQAF: https://arxiv.org/html/2605.26349v1
- RaC: https://rac-scaling-robot.github.io/ ; https://arxiv.org/pdf/2509.07953 — ReGuide: https://arxiv.org/pdf/2606.28939 — verifier-curated rollouts: https://arxiv.org/pdf/2606.18247
- VLM annotation: https://arxiv.org/html/2509.22195v1 ; https://arxiv.org/html/2606.10918v1 ; https://arxiv.org/html/2512.20876
- Sync/calibration: https://arxiv.org/html/2607.15889 ; https://arxiv.org/pdf/2602.18164
- LeRobotDataset v3: https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3 ; https://huggingface.co/blog/lerobot-datasets-v3
- LeRobot video encoding: https://huggingface.co/docs/lerobot/en/streaming_video_encoding
- MCAP: https://mcap.dev/guides ; https://foxglove.dev/blog/introducing-the-mcap-file-format
- Format comparison: https://www.trossenrobotics.com/post/robotics-dataset-formats-comparison — Trossen teleop guide: https://www.trossenrobotics.com/post/robot-teleoperation-physical-ai-data-collection
- Tesla operators [reported, secondary]: https://www.heise.de/en/news/Tesla-hires-over-50-people-for-Optimus-training-in-motion-capture-suits-9841052.html ; https://www.eweek.com/news/tesla-optimus-robot-training/
- Throughput/cost benchmarks [industry estimate]: https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/ ; https://claru.ai/training-data/teleoperation ; https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/
- Local sources: `hw3_imitation_learning/scripts/record_teleop_demos.py`, `scripts/compute_actions.py`, `scripts/dagger_eval.py`, `hw3/teleop_utils.py`, `hw3/dataset.py`, `hw3/eval_utils.py`, `README.md`; research notes `04_data_collection_teleop_egocentric.md`, `07_evaluation_deployment_mlops.md` §3.10.

**Unverified/estimate flags:** industry throughput and $/h figures (Q2) are vendor-blog estimates, not measurements; Tesla's 2025 hardware shift (Q6 follow-up) is press-reported, not primary; the LDLJ sign convention (Q7) is inconsistent across sources — state the formula and convention used explicitly; Agile Robots' own specific teleop hardware, formats, and annotation stack were not researched and are not asserted anywhere in this file.
