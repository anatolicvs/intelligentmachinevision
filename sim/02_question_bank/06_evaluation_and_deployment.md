# Evaluation and Deployment

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/06_evaluation_and_deployment.md](detailed/06_evaluation_and_deployment.md).*

**How interviewers probe this area.** Three flavors: statistics traps ("16/20 vs 13/20, is the first better?"), system-design prompts with a latency budget, and MLOps prompts (canary, registry, rollback). The recurring theme: show how a decision at one stage changes a number at another.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. Two policies: 16/20 vs 13/20 successes. Is the first one better?](#q1) | Senior |
| 🔥🔥🔥 | [Q2. Design a real-world evaluation protocol that can't be gamed by your own training choices.](#q2) | Senior |
| 🔥🔥🔥 | [Q7. The control loop runs at 30 Hz but the model takes 120 ms. How do you make it work?](#q7) | Senior |
| 🔥🔥🔥 | [Q10. Edge vs remote inference for robots: how do you decide?](#q10) | Senior |
| 🔥🔥🔥 | [Q11. Describe your safety layering for a learned policy on a collaborative arm doing assembly.](#q11) | Senior |
| 🔥🔥🔥 | [Q13. Design a canary rollout across a fleet of assembly cells. What must a model-registry entry contain for safe rollback?](#q13) | Staff |
| 🔥🔥 | [Q3. Why is the Wald interval wrong for success rates, and what do you use?](#q3) | Junior |
| 🔥🔥 | [Q4. What is p-hacking in robot evaluation, and how does a sequential test like STEP avoid it?](#q4) | Senior |
| 🔥🔥 | [Q5. How do you make a simulator a trustworthy proxy for real-robot evaluation?](#q5) | Senior |
| 🔥🔥 | [Q6. A VLA scores 95% on LIBERO. What do you tell the team before they celebrate?](#q6) | Senior |
| 🔥🔥 | [Q9. Walk through exporting a trained policy to a Jetson edge device.](#q9) | Senior |
| 🔥🔥 | [Q12. How do you regression-test a robot policy in CI before it touches hardware?](#q12) | Senior |
| 🔥🔥 | [Q14. Which drift signals do you monitor for a deployed policy, and when do you retrain?](#q14) | Senior |
| 🔥 | [Q8. Explain Real-Time Chunking (RTC) in about a minute.](#q8) | Staff |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. Two policies: 16/20 vs 13/20 successes. Is the first one better?

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** Not with confidence. With 20 trials the 95% Wilson intervals are about 58-92% and 43-84%: they overlap a lot. A Bayesian comparison gives roughly an 85% chance the first is better: suggestive, not proof. Next step: paired trials on identical starting conditions, blind and randomized, with a sequential test.

> [!NOTE]
> **Picture it.** Flipping a coin 20 times and getting 13 heads doesn't prove it's biased.

**Key points**

- A 15-point gap at n = 20 happens by chance about 1 time in 6-7.
- Separating 60% vs 80% needs ~81 trials per arm; 80% vs 90% ~199.
- Report: "85% probability A is better", not "A is significantly better".

**Formula**

```text
Wilson: (p̂ + z²/2n ± z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n)
```

> [!CAUTION]
> **Don't say:** "80 beats 65, ship it."

![16/20 vs 13/20: why you can't call it](diagrams/wilson.svg)

*Wilson 95% intervals. With 20 trials each, the intervals overlap across most of their range, so the 15-point gap could be noise. With 100 trials each, they barely overlap. Hover a mark for exact values.*

---

<a id="q2"></a>

### Q2. Design a real-world evaluation protocol that can't be gamed by your own training choices.

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA

> [!TIP]
> **30-second answer.** Fix six things before running anything: a success definition plus a rubric of sub-goals; a fixed set of initial conditions (photo overlays), half in-distribution and half from a declared shift; blind, randomized A/B order; a trial count or sequential stopping rule; secondary metrics (time, peak force, safety-filter triggers); and a failure taxonomy with full logs. Write the promotion rule down before seeing results.

> [!NOTE]
> **Picture it.** A clinical trial: the rules, the placebo, and the success criteria are fixed before anyone sees the data.

**Key points**

- TRI's rigor bar: 50 trials per task, policy, and condition.
- Blind policy ids; ideally a different operator than the developer.
- Shift condition regresses → don't promote; collect targeted data instead.

> [!CAUTION]
> **Don't say:** No blinding, one success number, or a threshold chosen after the results.

---

<a id="q7"></a>

### Q7. The control loop runs at 30 Hz but the model takes 120 ms. How do you make it work?

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA (Jetson latency)

> [!TIP]
> **30-second answer.** The model is ~3.6 control periods slow, so synchronous predict-then-act stalls the robot. Use action chunks: execute the current chunk at the true rate while the next is computed. Options: temporal ensembling (ACT), async chunking (request a new chunk when the queue drops below g·H), or Real-Time Chunking (freeze the actions that will run before the new chunk arrives, inpaint the rest).

> [!NOTE]
> **Picture it.** A relay race: the next runner starts moving before the baton arrives.

**Key points**

- Async budget: g·H·Δt ≥ latency + network. With H=50, Δt=33 ms, g=0.5: ~825 ms, plenty.
- RTC: d = ⌊δ/Δt⌋ ≈ 3 frozen actions here; throughput stays flat up to +200 ms delay.
- Temporal ensembling can average across modes at high delay.

**Formula**

```text
g·H·Δt ≥ T_inference + T_network
```

> [!CAUTION]
> **Don't say:** "Just make the model faster" as the only answer.

![Hiding a 120 ms model inside a 33 ms control loop](diagrams/latency.svg)

*Synchronous: the robot waits 120 ms for every 33 ms of motion, idle about 78% of the time. Async chunking: the next chunk is computed while the current one plays, so after start-up the robot never waits.*

---

<a id="q10"></a>

### Q10. Edge vs remote inference for robots: how do you decide?

**🔥🔥🔥 Asked constantly** · Senior · Reported: MLOps lists

> [!TIP]
> **30-second answer.** Edge: no network dependency, no remote attack surface, but model size is capped by onboard compute. Remote: bigger models, but adds latency, dropped connections, and security risk. Default: keep the safety-critical control loop on the edge; go remote only when model size demands it, with a watchdog and fallback.

> [!NOTE]
> **Picture it.** Your reflexes stay in your spine; hard thinking can happen elsewhere.

**Key points**

- LeRobot's async server pickled Python objects → an RCE (CVE-2026-25874). Never pickle across a network.
- Mixing both = System 1 on the device, System 2 remote.
- Fleet-only VPN, authenticated clients.

> [!CAUTION]
> **Don't say:** No watchdog, or ignoring security.

---

<a id="q11"></a>

### Q11. Describe your safety layering for a learned policy on a collaborative arm doing assembly.

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** The policy is the least trusted part. From policy down to hardware: 1) sanitize actions (NaN check, clamp, rate limit, workspace box); 2) a runtime safety filter (CBF-QP) that minimally changes unsafe commands; 3) force-torque monitoring that aborts or goes compliant; 4) a watchdog that switches to a fallback if actions stop arriving; 5) a hardware E-stop / safety PLC outside software.

> [!NOTE]
> **Picture it.** Onion layers: each one catches what got past the one above.

**Key points**

- Sanitize before the CBF: a NaN can break the QP.
- F/T catches a jammed part while joints look normal.
- Test the watchdog by killing the policy server mid-run at low speed.

**Formula**

```text
CBF: ḣ(x, u) + α·h(x) ≥ 0
```

> [!CAUTION]
> **Don't say:** Relying on the policy's own competence, or only an E-stop.

![Safety layers between a policy and the robot](diagrams/safety.svg)

*Commands flow down through independent layers; each catches a failure the one above it missed. The policy is the least trusted part, and the last layer lives in hardware, outside software.*

---

<a id="q13"></a>

### Q13. Design a canary rollout across a fleet of assembly cells. What must a model-registry entry contain for safe rollback?

**🔥🔥🔥 Asked constantly** · Staff · Reported: MLOps lists

> [!TIP]
> **30-second answer.** Shadow mode first (compute actions, never execute). Then one cell, then a small diverse group, then staged batches, with rollback triggers written in advance: success lower bound below stable, p99 latency over budget, rising safety-filter activations. Canary percentages are cells, not traffic, and soak by episode count. Rollback is a registry alias switch. The entry: code commit, dataset snapshot hash, normalization stats, config, eval scores with intervals, engine hash per hardware, safety config, approval.

> [!NOTE]
> **Picture it.** Testing a new recipe at one restaurant before the whole chain, with the old menu ready to go back.

**Key points**

- Blue-green: two full stacks and an instant cutover, if you have spare cells.
- Active human monitoring during the first stages.
- Without the dataset hash, a field failure can't be traced to its data.

> [!CAUTION]
> **Don't say:** Generic web canary with no robot adaptation.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q3"></a>

### Q3. Why is the Wald interval wrong for success rates, and what do you use?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Wald (p̂ ± z·√(p̂(1−p̂)/n)) breaks exactly where robot evals live: small n and rates near 0 or 100%. 8/10 gives an upper bound above 100%; 10/10 gives zero width. Use Wilson by default, Clopper-Pearson when you need a conservative safety bound, or a Beta posterior when you want "probability B beats A".

> [!NOTE]
> **Picture it.** A ruler that says you're 105% done.

**Key points**

- Rule of three: 0 failures in n trials → failure rate up to ~3/n at 95%.
- 20/20 still allows ~15% true failure rate.
- Posterior with uniform prior: Beta(k+1, n−k+1).

**Formula**

```text
(1 − p)ⁿ = 0.05  ⇒  p ≈ 3/n
```

> [!CAUTION]
> **Don't say:** Treating 20/20 as proof of near-zero failure.

---

<a id="q4"></a>

### Q4. What is p-hacking in robot evaluation, and how does a sequential test like STEP avoid it?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** P-hacking: checking the running success rate every few trials and stopping as soon as it looks good. That inflates false positives far above 5%. A sequential test sets a stopping boundary in advance that accounts for every possible look, so stopping early is legitimate. STEP does this on paired trials and saves up to 32% of trials.

> [!NOTE]
> **Picture it.** Declaring a winner the moment your team leads, instead of at the final whistle.

**Key points**

- Running many comparisons at once? Add Bonferroni (α/m) too.
- Pairing removes scene-difficulty variance: smaller gaps become detectable.

> [!CAUTION]
> **Don't say:** "We watch the live win rate and stop when we're confident."

---

<a id="q5"></a>

### Q5. How do you make a simulator a trustworthy proxy for real-robot evaluation?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Close the gap deliberately (visual matching, system-identified gains), then validate: paired sim/real runs across several policies, measured by ranking agreement (MMRV) not just correlation, because the top two can be swapped while correlation stays high. Then use it efficiently: prediction-powered inference combines many cheap sim trials with a few real ones for a valid real-world interval.

> [!NOTE]
> **Picture it.** You trust a bathroom scale after checking it against a known weight, and again after moving it.

**Key points**

- SureSim-style: 20-25% fewer real trials at the same interval width.
- Recalibrate when hardware, cameras, or assets change.
- Never let an uncalibrated sim gate a deployment.

> [!CAUTION]
> **Don't say:** "We built a sim, so we can evaluate in it."

---

<a id="q6"></a>

### Q6. A VLA scores 95% on LIBERO. What do you tell the team before they celebrate?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Don't update on generalization yet. LIBERO is saturated, and LIBERO-PRO showed that perturbing object positions, starting states, instruction wording, and layout drops >90% models to near 0%: they memorized the eval conditions. Ask for held-out perturbations and a small paired real-robot check before it goes on a roadmap slide.

> [!NOTE]
> **Picture it.** A student who aces last year's exam because they memorized it.

**Key points**

- Benchmarks are still useful for catching regressions.
- Build your own held-out positions, paraphrases, and layouts if none exist.
- Fix at collection time: randomize initial conditions.

> [!CAUTION]
> **Don't say:** Taking one benchmark number at face value.

---

<a id="q9"></a>

### Q9. Walk through exporting a trained policy to a Jetson edge device.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Checkpoint → ONNX (pin the opset, handle normalization explicitly) → a TensorRT engine built for that exact GPU and TensorRT version → lower precision (BF16 → FP8 → NVFP4 on Thor) → CUDA graphs. After every step, run an equivalence test (action error vs PyTorch) and a fixed-seed sim success check.

> [!NOTE]
> **Picture it.** Translating a book: check each translation against the original before printing.

**Key points**

- pi0.5 on Thor: 132 ms (BF16) → 54 ms (FP8) → 49 ms (FP8 + NVFP4).
- Engines must be rebuilt for each Jetson generation or TRT upgrade.
- Quantization error shows up first in the last steps of a chunk.

> [!CAUTION]
> **Don't say:** "Just run trtexec on the checkpoint" with no validation.

---

<a id="q12"></a>

### Q12. How do you regression-test a robot policy in CI before it touches hardware?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Gates from cheap to expensive: unit tests on transforms, normalization, and clamps (every commit); export-equivalence tests; a quick smoke sim eval with fixed seeds per PR; a full nightly sim suite with paired seeds and interval-based gates; then hardware-in-the-loop on one cell. Set every gate's threshold before seeing results.

> [!NOTE]
> **Picture it.** Airport security: quick checks for everyone, deeper checks for fewer people.

**Key points**

- Paired seeds beat comparing two independent intervals.
- Catch stale normalization stats with unit tests.

> [!CAUTION]
> **Don't say:** "We run the eval suite" with no gate structure.

---

<a id="q14"></a>

### Q14. Which drift signals do you monitor for a deployed policy, and when do you retrain?

**🔥🔥 Common** · Senior · Reported: MLOps lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Watch inputs (image and state statistics, calibration drift), outputs (action distribution, chunk divergence), and outcomes (success control charts, intervention rate, safety-filter activations, cycle time, peak force). Retrain or collect targeted data when a pre-agreed threshold trips, a new failure cluster appears, or hardware or firmware changes. Trigger on evidence, not the calendar.

> [!NOTE]
> **Picture it.** A car dashboard: warning lights, not a fixed "service every Tuesday".

**Key points**

- Control charts on per-cell success catch slow degradation.
- Tag episodes with policy id, so drift is attributable.
- A retrain goes through the same CI and canary gates.

> [!CAUTION]
> **Don't say:** Monitoring only aggregate success.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q8"></a>

### Q8. Explain Real-Time Chunking (RTC) in about a minute.

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** RTC starts generating the next chunk while the current one is still executing. The first few actions of the new chunk (the ones that will run before it arrives) are frozen to match the old chunk. The rest are generated by inpainting: a soft mask guides the flow-matching denoiser to stay consistent with the frozen prefix. No retraining: it's a decoding-time change.

> [!NOTE]
> **Picture it.** Continuing someone else's sentence mid-flow so it sounds like one voice.

**Key points**

- Guidance clipped at β = 5 to avoid jerky actions.
- Throughput ~1.0 tasks/min at 0/+100/+200 ms vs sync falling to 0.2.
- Best for large or variable latency (remote or shared servers).

> [!CAUTION]
> **Don't say:** Confusing RTC with async chunking or temporal ensembling.

---

## 60-second cheat sheet

1. **Wilson, not Wald**, for success-rate CIs at n=20-50; Wald can exceed [0,1] or collapse to
   zero width. Rule of three: 0 failures in n trials still allows ~3/n true failure rate.
2. **Bayesian posterior for comparisons**: uniform prior gives Beta(k+1,n-k+1); P(B>A) by Monte
   Carlo — a 10-point gap needs ~100 trials/arm to be confidently resolved.
3. **Pairing + sequential testing (STEP)** saves trials: matched ICs remove scene variance; STEP
   cuts trials up to ~32% with strict Type-I control ("legal peeking").
4. **A real-world eval protocol needs**: success + rubric, IC control via image overlays, blind
   randomized A/B, 50 trials/task/policy/condition as TRI's bar, secondary metrics (time, force,
   smoothness), failure taxonomy, full logging, a pre-committed promotion rule.
5. **Sim as a proxy must be calibrated**: SIMPLER's MMRV (margin-weighted rank violation) + Pearson
   r; LIBERO-PRO drops >90%-scoring VLAs to 0% under perturbation — benchmark saturation is real.
6. **Latency-hiding has three tools**: temporal ensembling (ACT, w_i=exp(-m·i), can blend across
   modes at high delay), async chunking (LeRobot, budget g·H·dt ≥ delta+network), RTC (freeze
   first d=floor(delta/dt) actions, inpaint the rest, flat throughput to +200 ms).
7. **Export chain**: checkpoint → ONNX (pinned opset, explicit normalization) → TensorRT engine
   (hardware- and TRT-version-specific, 10-30 min build) → CUDA graphs; validate with export-
   equivalence MSE and sim-success at every step; quantization drift shows first in the last
   joints of a chunk.
8. **Edge caps model size** (256M 4-bit at 6.6 Hz on Orin; pi0.5 ~44-54 ms on Thor); remote removes
   that cap but adds network dependency and a security surface (gRPC pickle RCE, CVE-2026-25874 —
   never expose a policy server untrusted).
9. **Safety is layered and independent of the policy**: sanitization/clamps → CBF-QP filter
   (h_dot+alpha·h≥0) → force-torque thresholds → watchdog + fallback → hardware E-stop.
10. **MLOps = registry + versioned datasets + CI gates + staged rollout + telemetry**: registry
    links model→dataset→export-artifact→hardware; canary for robots is % of cells (not traffic),
    soaked by episode count; rollback is a routing/alias change, never a redeploy; shadow mode
    (observe, never execute) is the free pre-canary filter.

## Sources

- https://arxiv.org/abs/2409.09491 (Kress-Gazit et al., best practices for policy evaluation)
- https://arxiv.org/html/2507.05331v1 and https://toyotaresearchinstitute.github.io/lbm1/ (TRI LBM)
- https://arxiv.org/abs/2503.10966 (STEP sequential testing)
- https://arxiv.org/abs/2510.04354 (SureSim, prediction-powered inference)
- https://simpler-env.github.io/ and https://arxiv.org/abs/2405.05941 (SIMPLER)
- https://arxiv.org/html/2503.24278 (AutoEval)
- https://arxiv.org/abs/2506.18123 and https://proceedings.mlr.press/v305/atreya25a.html (RoboArena)
- https://arxiv.org/abs/2510.03827 (LIBERO-PRO)
- https://arxiv.org/abs/2603.04356 (RoboCasa365)
- https://www.roboticsproceedings.org/rss19/p016.pdf (ACT / ALOHA, temporal ensembling)
- https://www.pi.website/research/real_time_chunking and https://arxiv.org/html/2506.07339 (RTC)
- https://huggingface.co/docs/lerobot/en/async and https://huggingface.co/blog/async-robot-inference (LeRobot async inference)
- https://github.com/huggingface/lerobot/issues/3047 (gRPC pickle RCE issue)
- https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/ (pi0.5 on Jetson AGX Thor)
- https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt (GR00T TensorRT deployment docs)
- https://arxiv.org/html/2603.03380v1 (LiteVLA-Edge)
- https://www.collabora.com/news-and-blog/blog/2024/12/19/faster-inference-torch.compile-vs-tensorrt/
- https://arxiv.org/abs/2607.14488 (CBF-QP safety filter)
- https://mlflow.org/articles/what-is-canary-deployment-ai (canary deployment)
- https://huggingface.co/blog/lerobot-datasets-v3 (LeRobotDataset v3)
- Course repo: `imitation_learning/hw3/eval_utils.py` (`check_success`, action chunking eval),
  `imitation_learning/hw3/dataset.py` (`Normalizer`) — cited for anchoring, not external
  sources.

*All Agile Robots-specific inferences (e.g., relevance of force-torque monitoring to their
assembly focus) are explicitly labelled unverified where used; no claim about Agile Robots'
internal deployment stack is asserted anywhere above.*
