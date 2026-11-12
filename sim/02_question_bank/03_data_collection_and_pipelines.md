# Data Collection Systems and Pipelines

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/03_data_collection_and_pipelines.md](detailed/03_data_collection_and_pipelines.md).*

**How interviewers probe this area.** Every collection choice (device, format, sync, what you keep) shows up later as a training artifact or an evaluation surprise. Expect scenario prompts ("design data collection for a new arm doing precision assembly") graded on end-to-end reasoning with numbers: episodes per hour, GB per hour, milliseconds of latency.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. Design a teleoperation system for a 7-DoF arm doing precision assembly. Which device, and what do you log?](#q1) | Senior |
| 🔥🔥🔥 | [Q8. An episode fails. Delete it or keep it?](#q8) | Senior |
| 🔥🔥 | [Q2. Plan headcount and cost for 50,000 demonstrations.](#q2) | Senior |
| 🔥🔥 | [Q3. ACT predicts 100-action chunks at 50 Hz. How does chunking constrain how you collect episodes?](#q3) | Senior |
| 🔥🔥 | [Q5. UMI collects data with a hand-held gripper and no robot. How does that end up controlling a real robot?](#q5) | Senior |
| 🔥🔥 | [Q6. Fixed budget: more robot teleop hours or egocentric human video?](#q6) | Staff |
| 🔥🔥 | [Q7. What quality metrics would you compute automatically for every teleop episode?](#q7) | Senior |
| 🔥🔥 | [Q9. An operator pauses mid-demo. What does that do to a policy, and how do you filter it?](#q9) | Senior |
| 🔥🔥 | [Q10. 500 hours of teleop with no language labels. How do you add instructions at scale?](#q10) | Senior |
| 🔥🔥 | [Q11. What goes wrong when you train on the policy's own rollouts, and how does RaC help?](#q11) | Staff |
| 🔥🔥 | [Q12. MCAP vs zarr vs LeRobot v3 vs RLDS: where does each belong?](#q12) | Senior |
| 🔥🔥 | [Q13. Estimate storage for 1,000 hours with 3 cameras, and keep cameras and robot time-aligned.](#q13) | Senior |
| 🔥🔥 | [Q14. What metadata must every episode carry, and why?](#q14) | Senior |
| 🔥🔥 | [Q15. When are scripted or procedural demonstrations worth collecting?](#q15) | Senior |
| 🔥 | [Q4. Why is hw3's gripper action taken from the command and not from the joint state?](#q4) | Senior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. Design a teleoperation system for a 7-DoF arm doing precision assembly. Which device, and what do you log?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Figure, 1X, BD guides

> [!TIP]
> **30-second answer.** A joint-space leader-follower arm (GELLO/ALOHA style): the follower copies the leader's joints, so there's no IK and no singularity trouble right where precise insertion happens, and it's cheap. Log both the commanded action and the achieved state, wrist force-torque, per-camera timestamps in one clock, and measure device-to-robot latency on day one.

> [!NOTE]
> **Picture it.** A puppet that mirrors your arm joint for joint, instead of steering a hand with a joystick.

**Key points**

- Four families: leader-follower, VR/spacemouse (task space via IK), hand-held grippers (UMI), hand-tracking retargeting.
- A 12-person study found leader arms faster than VR and spacemouse.
- Command vs state: the gripper state saturates on contact while the command still encodes squeeze.
- 20 ms stale state + fresh action = a full step wrong at 50 Hz.

> [!CAUTION]
> **Don't say:** Picking a device without reasoning from the task, or logging only the state.

---

<a id="q8"></a>

### Q8. An episode fails. Delete it or keep it?

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** Keep it, flag it, and record why. Reward models, success detectors, offline RL, and recovery training all need real failures. Filter to successes only as a query-time view for plain behavior cloning, never by deleting.

> [!NOTE]
> **Picture it.** A pilot keeps the black box from a bad landing. That's where the lessons are.

**Key points**

- DROID kept ~16k failures alongside 76k successes.
- Minimum metadata: success, operator, task, scene, retake reason, hardware version, calibration id.
- Hardware-fault failures: usually excluded from everything; task failures are the useful kind.

> [!CAUTION]
> **Don't say:** "Delete failures, they're noise."

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q2"></a>

### Q2. Plan headcount and cost for 50,000 demonstrations.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Cost per usable episode = (wage + station cost + QA) / (episodes per hour × (1 − rejection rate)). Throughput depends hugely on task difficulty: 20-40 per hour for simple tabletop tasks, 2-4 per hour for hard bimanual. At $40/h and 30 usable per hour that's about $1.33 per episode, ~$67k for 50k. Task difficulty moves cost ~10×; wage barely matters.

> [!NOTE]
> **Picture it.** Pricing a bakery: cost per loaf depends mostly on how long each loaf takes, not the baker's wage.

**Key points**

- Novices ramp from 8-12/h to 20-40/h over 2-3 weeks; 45-min sessions.
- 10-30% QA rejection (industry estimate).
- Hand-held UMI hit ~117/h because there's no robot to reset.
- Budget intervention (DAgger) data separately: only corrected seconds are recorded.

**Formula**

```text
cost/episode = (wage + station + QA) / (rate × (1 − reject))
```

> [!CAUTION]
> **Don't say:** One throughput number for every task.

---

<a id="q3"></a>

### Q3. ACT predicts 100-action chunks at 50 Hz. How does chunking constrain how you collect episodes?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Every training sample needs a full chunk of future actions, so episodes shorter than the chunk are silently dropped and the last H−1 steps of every episode can't start a sample. Fix chunk size before setting episode-length rules, and keep recording a bit past success.

> [!NOTE]
> **Picture it.** You can't cut a 10-second clip from a 5-second video.

**Key points**

- hw3's `build_valid_indices` keeps only starts t ≤ end − H.
- hw3's DAgger keeps a 1.7 s grace period after success.
- Scale H to the task's natural decision rate.

> [!CAUTION]
> **Don't say:** Not knowing short episodes get dropped.

---

<a id="q5"></a>

### Q5. UMI collects data with a hand-held gripper and no robot. How does that end up controlling a real robot?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** A $73 gripper with a GoPro and IMU records video; offline SLAM recovers its pose. Actions are stored as poses relative to the current gripper pose, so any robot that can follow that relative path can run the policy, with no shared world frame. Latency matching and a kinematic-feasibility filter close the rest.

> [!NOTE]
> **Picture it.** Recording directions as "turn left in 10 m" instead of map coordinates, so they work from any starting point.

**Key points**

- ~117 episodes per person-hour, 3× a spacemouse: the win is no robot resets.
- Limits: no force feedback, SLAM needs texture, 780 g gripper mass.
- Good for reach/approach diversity; leader arms for the contact phase.

**Formula**

```text
a_{t+k} = T_t⁻¹ · T_{t+k}
```

> [!CAUTION]
> **Don't say:** Claiming UMI captures force.

---

<a id="q6"></a>

### Q6. Fixed budget: more robot teleop hours or egocentric human video?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Not either/or. EgoMimic: 1 h of human data + 2 h of robot data beat 3 h of robot data (+34-228%). But only if you close two gaps: what the camera sees (mask hands and arms, match viewpoints) and what the actions mean (retarget hand pose to the gripper). Run your own marginal-value test. For force-critical tasks, keep most of the budget on robot data.

> [!NOTE]
> **Picture it.** Watching cooking videos helps, but you still need to hold the knife yourself.

**Key points**

- Hand pose: 21 landmarks per hand (Aria) or MANO via HaMeR.
- Ego4D 3,670 h, EgoDex 829 h: human data is abundant.
- No masking/retargeting infra yet → use human video as visual pretraining only.

> [!CAUTION]
> **Don't say:** A binary answer, or quoting EgoMimic's ratio as universal.

---

<a id="q7"></a>

### Q7. What quality metrics would you compute automatically for every teleop episode?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Cheap, label-free signals, each tied to a failure: action-limit saturation (bad mapping), jerkiness via log-dimensionless jerk (shaky operator), gripper chatter (device noise, hesitation), and stall fraction (idle time). Combine into a 0-10 score calibrated per task from an expert's episodes, and give feedback to the operator right away.

> [!NOTE]
> **Picture it.** A driving-school app that scores your smoothness and braking after every drive.

**Key points**

- DQAF feedback raised success 66.7% → 93.3% and caught 85.7% of failures.
- Flag, don't silently reject: a human spot-checks before exclusion.
- Store scores as versioned columns; track per operator over time.

**Formula**

```text
LDLJ = −ln( (T³/v_peak²) ∫ ‖d²v/dt²‖² dt )
```

> [!CAUTION]
> **Don't say:** Only success/fail, or one global threshold for all tasks.

---

<a id="q9"></a>

### Q9. An operator pauses mid-demo. What does that do to a policy, and how do you filter it?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** MSE learns the average action at each state. A 3-second pause at 50 Hz adds 150 near-zero actions at almost the same state, pulling the policy toward "do nothing" there, so it stalls at deployment. Mark a step idle if the action norm stays under ~2% of its std for about 0.5 s; drop or down-weight the middle of idle runs but keep their edges.

> [!NOTE]
> **Picture it.** If half your cooking videos show someone standing still, the student learns to stand still at the stove.

**Key points**

- Compute deltas first, then flag on their norms.
- Whitelist deliberate holds (settling before a grasp).
- Same statistic as "stall fraction" in quality scoring.

> [!CAUTION]
> **Don't say:** "Just delete pauses" with no threshold.

---

<a id="q10"></a>

### Q10. 500 hours of teleop with no language labels. How do you add instructions at scale?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Use a VLM to label short clips in hindsight ("what instruction would produce this?"), and for long episodes segment into subtasks first, then describe each. Constrain verbs to a fixed vocabulary so the policy sees consistent commands, and vary only object/location wording. Audit ~5% against video, and version labels by labeler model.

> [!NOTE]
> **Picture it.** Captioning home videos after the fact instead of narrating while filming.

**Key points**

- Crowd-written instructions: highest quality, reserve for eval/audit sets.
- Cross-check instruction-frame similarity with a second model.
- Instruction augmentation moved one task from 0% to 90% (survey).

> [!CAUTION]
> **Don't say:** Proposing full human labeling for 500 h.

---

<a id="q11"></a>

### Q11. What goes wrong when you train on the policy's own rollouts, and how does RaC help?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Self-imitation: retraining on its own filtered rollouts narrows the policy's style and the data's diversity. Plus, if the success detector's false-positive rate beats the policy's true failure rate, you add mislabeled data. Keep a human gate, track detector precision, mix in original demos, and keep a fixed eval set. RaC has the operator rewind to a safe state (recovery) and then finish the task (correction), which teaches a reusable "get back on track" skill.

> [!NOTE]
> **Picture it.** Grading your own homework: you'll keep making the same mistakes and marking them right.

**Key points**

- Watch for shrinking action/state variance across iterations.
- Tag source type (demo / recovery / correction / rollout) in metadata.

> [!CAUTION]
> **Don't say:** "More rollout data is always better."

---

<a id="q12"></a>

### Q12. MCAP vs zarr vs LeRobot v3 vs RLDS: where does each belong?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Recording needs append-only, crash-safe, multi-stream files: MCAP (rosbag2 default). Training needs chunked, compressed, random-access storage: zarr, HDF5, LeRobot v3 (Parquet + MP4 shards), or RLDS for TF/JAX. So: record MCAP at the edge, validate and convert at ingest, keep per-episode metadata in a separate catalog table.

> [!NOTE]
> **Picture it.** A flight recorder (never loses data) vs a library (easy to find any page).

**Key points**

- MCAP has no efficient random access, bad for shuffled loaders.
- LeRobot v3 fixed v2's one-file-per-episode problem.
- Skipping `finalize()`/flush leaves corrupt shards.

> [!CAUTION]
> **Don't say:** One format for both recording and training.

---

<a id="q13"></a>

### Q13. Estimate storage for 1,000 hours with 3 cameras, and keep cameras and robot time-aligned.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** 640×480 RGB at 30 Hz is ~27.6 MB/s, about 100 GB per camera-hour raw: ~300 TB for 3 cameras × 1,000 h. Compressed at ~2 Mbit/s it's ~0.9 GB/h, about 2.7 TB total. For sync: timestamp each frame at capture (mid-exposure) in a shared clock, use PTP across machines, and hardware-trigger cameras where you can.

> [!NOTE]
> **Picture it.** An orchestra needs one conductor: every instrument follows the same beat, not its own watch.

**Key points**

- Label error ≈ velocity × skew: 20 ms at 50 Hz is one full step.
- Keyframe interval trades file size against random-access decode speed.
- LeRobot rejects frames off the fps grid by more than 1e-4 s.

**Formula**

```text
bytes/s = W × H × 3 × fps
```

> [!CAUTION]
> **Don't say:** Being off by orders of magnitude, or "just use NTP".

---

<a id="q14"></a>

### Q14. What metadata must every episode carry, and why?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Each field should have a named consumer: task id (conditioning), success (BC vs failure views), operator id (quality tracking), scene id (diversity), calibration id (3D, eval, replay), hardware/firmware version (tracing regressions), retake reason, fps and clock source (sync checks), and versioned normalization stats. Keep it in a separate catalog, and version dataset snapshots so any model traces back to its episodes.

> [!NOTE]
> **Picture it.** Shipping labels: without the address and tracking number, a package can't be traced when it's lost.

**Key points**

- Calibration id and firmware version explain most "mystery regressions".
- Validate at ingest; reject missing required fields.
- Immutable, content-hashed snapshots (DVC/lakeFS style).

> [!CAUTION]
> **Don't say:** "Lots of metadata" with no link to a use.

---

<a id="q15"></a>

### Q15. When are scripted or procedural demonstrations worth collecting?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** When you need cheap coverage: once a motion planner or state machine exists, each extra episode costs almost nothing, so it's great for many easy variations. The catch is narrowness: one strategy, no human variability or recovery behavior, and sim scripts are only as good as the sim. Use them on top of a core of human demos and check real-world success.

> [!NOTE]
> **Picture it.** Practice drills build volume; real matches build judgment.

**Key points**

- robomimic: machine-generated data ranks differently under BC vs offline RL.
- MimicGen-style transformation of a few human demos is a middle ground.
- Autonomous rollouts risk self-imitation; scripts risk the scripter's narrow strategy.

> [!CAUTION]
> **Don't say:** Treating scripted data as interchangeable with teleop.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q4"></a>

### Q4. Why is hw3's gripper action taken from the command and not from the joint state?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** When the jaw closes on an object the state stops changing (it reads "closed") while the command keeps squeezing harder. Differencing the state would teach the policy "do nothing" exactly when it should squeeze. It's invisible in training loss and only shows up as failed grasps.

> [!NOTE]
> **Picture it.** Judging how hard someone grips a handshake by watching their fingers: they stop moving, the grip doesn't stop.

**Key points**

- Rule: log the command stream alongside the achieved state, always.
- UMI uses relative actions T_t⁻¹·T_{t+k}: no global calibration needed.
- OXE's 7-D end-effector action pools datasets but loses joint-space info.

> [!CAUTION]
> **Don't say:** Treating the gripper action as the same as its state.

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
- Local sources: `imitation_learning/scripts/record_teleop_demos.py`, `scripts/compute_actions.py`, `scripts/dagger_eval.py`, `hw3/teleop_utils.py`, `hw3/dataset.py`, `hw3/eval_utils.py`, `README.md`; research notes `04_data_collection_teleop_egocentric.md`, `07_evaluation_deployment_mlops.md` §3.10.

**Unverified/estimate flags:** industry throughput and $/h figures (Q2) are vendor-blog estimates, not measurements; Tesla's 2025 hardware shift (Q6 follow-up) is press-reported, not primary; the LDLJ sign convention (Q7) is inconsistent across sources — state the formula and convention used explicitly; Agile Robots' own specific teleop hardware, formats, and annotation stack were not researched and are not asserted anywhere in this file.
