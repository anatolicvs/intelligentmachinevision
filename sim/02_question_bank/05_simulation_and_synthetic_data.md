# Simulation, Synthetic Data & Sim-to-Real

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/05_simulation_and_synthetic_data.md](detailed/05_simulation_and_synthetic_data.md).*

**How interviewers probe this area.** Simulation is one lever in the data-to-model pipeline, not a hobby. Expect simulator choice, demonstration augmentation, domain randomization, twins vs cousins, sim-based evaluation, and (for this company) contact-rich assembly, always with real figures rather than vague confidence.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q3. Define domain randomization mathematically. What does it approximate, and what does it cost?](#q3) | Senior |
| 🔥🔥🔥 | [Q10. Locomotion sim-to-real is largely solved. Why is contact-rich precision assembly so much harder?](#q10) | Staff |
| 🔥🔥🔥 | [Q14. Your sim-trained policy fails on the real robot (e.g. a quadruped on ice it never saw). Where does sim-to-real break first, and what do you change?](#q14) | Senior |
| 🔥🔥 | [Q1. Isaac Sim/Lab vs MuJoCo/MJX vs ManiSkill3: how do you pick a simulator?](#q1) | Senior |
| 🔥🔥 | [Q2. You have 200 peg-in-hole teleop demos and can't afford 20,000 more. How do you get there? (MimicGen)](#q2) | Senior |
| 🔥🔥 | [Q5. Digital twin or digital cousin? Why does the answer differ for evaluation vs training?](#q5) | Senior |
| 🔥🔥 | [Q7. Explain teacher-student training for sim-to-real. Where does imitation learning show up inside RL?](#q7) | Staff |
| 🔥🔥 | [Q11. What does system identification mean concretely, and where does it stop helping?](#q11) | Senior |
| 🔥🔥 | [Q13. Adding generated sim data raised the sim benchmark but lowered real success. Diagnose it.](#q13) | Staff |
| 🔥 | [Q4. How does Automatic Domain Randomization (ADR) work?](#q4) | Staff |
| 🔥 | [Q6. Would you use Gaussian splatting in the sim-to-real pipeline? For what?](#q6) | Senior |
| 🔥 | [Q8. Build a sim evaluation suite that predicts which of two checkpoints is better on the real robot. How do you know it's trustworthy?](#q8) | Staff |
| 🔥 | [Q9. Could a video generation model replace teleoperation for new behaviors?](#q9) | Staff |
| 🔥 | [Q12. LLMs procedurally generating robot tasks and scenes: what has actually been delivered?](#q12) | Senior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q3"></a>

### Q3. Define domain randomization mathematically. What does it approximate, and what does it cost?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Skild AI

> [!TIP]
> **30-second answer.** Train one policy to maximize the expected return over a distribution of simulator parameters (friction, mass, gains, delays, textures). It approximates robust control, which optimizes the worst case, but only in expectation: no guarantee for a parameter outside the range. Wider ranges make a more conservative, often lower-peak policy.

> [!NOTE]
> **Picture it.** Practicing free throws in wind, rain, and noise so a quiet gym feels easy, but you may lose a bit of peak form.

**Key points**

- Typical ranges: mass ×0.7-1.3, PD gains ×0.75-1.25, delay 20-60 ms.
- Domain randomization changes the MDP; augmentation edits a fixed dataset.
- Too wide: stalled training, or much worse nominal performance.

**Formula**

```text
θ* = argmax_θ E_{e~p(e)} E_τ[ Σ γᵗ r_t ]
```

> [!CAUTION]
> **Don't say:** "Randomize everything as much as possible."

![Domain randomization only covers what's in range](diagrams/dr.svg)

*Training randomizes friction over the shaded range. A real part at μ = 0.8 is inside it, so the policy has effectively seen it. Ice at μ = 0.1 is outside, and randomization gives no protection there: check real values against the range.*

---

<a id="q10"></a>

### Q10. Locomotion sim-to-real is largely solved. Why is contact-rich precision assembly so much harder?

**🔥🔥🔥 Asked constantly** · Staff

> [!TIP]
> **30-second answer.** Legged robots mostly sense themselves (small perception gap) and touch simple ground. Assembly depends on RGB perception (biggest gap), simulated contact force magnitudes are unreliable, tolerances are tighter than asset accuracy, and cables are deformable. Architect around it: the policy commands impedance targets to a 1 kHz force controller, uses depth/keypoints and force direction, RL with SDF-based rewards for insertion, residual human corrections for what sim misses.

> [!NOTE]
> **Picture it.** Walking on a floor vs threading a needle with gloves on.

**Key points**

- ANYmal flat-terrain policy trains in <4 minutes.
- IndustReal: 80% pegs, 97.5% gears, 100% connectors on real hardware.
- Force direction transfers better than magnitude: it's set by geometry.

> [!CAUTION]
> **Don't say:** "Manipulation has more DOF" with no named mechanism.

---

<a id="q14"></a>

### Q14. Your sim-trained policy fails on the real robot (e.g. a quadruped on ice it never saw). Where does sim-to-real break first, and what do you change?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Skild AI · Figure · 1X · BD · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** It breaks where the simulator is least accurate: contact and friction, actuator dynamics and delay, sensor noise, and visuals. Fixes, in order: identify the real parameters (system ID), randomize training around them (domain randomization, especially friction), train a teacher with privileged info and distill a student that adapts from recent history (RMA), and fine-tune with a little real data.

> [!NOTE]
> **Picture it.** Practicing on a clean track, then racing in the rain: the tires (contact) are what fail first.

**Key points**

- Randomize physical parameters per episode, sensor noise per step.
- Check the real value is inside the randomization range; outside it, DR doesn't help.
- Adaptation modules infer the environment online from recent state history.

> [!CAUTION]
> **Don't say:** "Add more domain randomization" with no idea which gap failed.

![Domain randomization only covers what's in range](diagrams/dr.svg)

*Training randomizes friction over the shaded range. A real part at μ = 0.8 is inside it, so the policy has effectively seen it. Ice at μ = 0.1 is outside, and randomization gives no protection there: check real values against the range.*

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q1"></a>

### Q1. Isaac Sim/Lab vs MuJoCo/MJX vs ManiSkill3: how do you pick a simulator?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Decide by what the task needs, not the biggest FPS number. Isaac Sim/Lab: photoreal RTX sensors, USD assets, structured randomization, NVIDIA stack. MuJoCo: mature contact solver, fast iteration, MJX for differentiable JAX, MJWarp for GPU throughput. ManiSkill3: memory-efficient GPU-parallel vision RL. Benchmark in your own scene with contacts and rendering on.

> [!NOTE]
> **Picture it.** Choosing a car by the job (truck, race car, city car), not the top speed on the brochure.

**Key points**

- Genesis claimed 43M FPS; a corrected benchmark found ~0.29M (150× lower).
- Contact-rich insertion: prioritize solver quality and substeps.
- Two simulators in one pipeline risks two drifting sources of truth.

> [!CAUTION]
> **Don't say:** Quoting vendor FPS unqualified.

---

<a id="q2"></a>

### Q2. You have 200 peg-in-hole teleop demos and can't afford 20,000 more. How do you get there? (MimicGen)

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Split each demo into object-centric segments, express the gripper poses relative to the object, and in a new scene transform them to the new object pose. Then execute in simulation through the real controller and keep only the successes. It's re-execution through physics, not a model hallucinating demos. Co-train the generated data with the real demos.

> [!NOTE]
> **Picture it.** Tracing a dance routine relative to your partner, so it still works when they stand somewhere else.

**Key points**

- MimicGen: <200 human demos → 50K+ across 18 tasks.
- DexMimicGen: 60 → 21K; real can-sorting 0% → 90%.
- Needs known rigid object poses; deformables break it.
- Validate insertion segments with force-aware replay.

**Formula**

```text
T_new_segment = T_obj_new · (T_obj_src)⁻¹ · T_src_segment
```

> [!CAUTION]
> **Don't say:** "A generative model makes up demos", or not knowing failures are filtered.

---

<a id="q5"></a>

### Q5. Digital twin or digital cousin? Why does the answer differ for evaluation vs training?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** A twin copies one real scene exactly: use it for evaluation, where any mismatch is just noise. A cousin keeps the same kind of objects and layout but not the exact instance: use many cousins for training, which acts like domain randomization over assets, so the policy doesn't overfit one scene.

> [!NOTE]
> **Picture it.** Rehearse the final exam in the actual exam room (twin), but study in many different rooms (cousins).

**Key points**

- ACDC: cousin-trained 90% zero-shot vs 25% twin-trained on cabinet opening.
- RialTo: a twin from a ~15 min scan.
- A twin breaks as soon as the real cell changes.

> [!CAUTION]
> **Don't say:** Treating twin and cousin as synonyms.

---

<a id="q7"></a>

### Q7. Explain teacher-student training for sim-to-real. Where does imitation learning show up inside RL?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Train a teacher with RL in sim using privileged information the real robot won't have (true friction, mass, exact poses). Then train a student that only sees real sensors and recent history to imitate the teacher. RL finds the behavior; imitation produces the deployable policy. RMA's student learns to infer the hidden parameters from history.

> [!NOTE]
> **Picture it.** A coach with X-ray vision shows the moves; the player learns to make them with normal eyes.

**Key points**

- RialTo: BC 10-40% → 75-91% under perturbations, ~2 GPU-days per task.
- Distillation has covariate shift too: use DAgger-style on-policy relabeling.
- Teacher and student can use different inputs (state vs point clouds).

**Formula**

```text
RMA: min_φ E‖φ(H_t) − μ(e)‖²
```

> [!CAUTION]
> **Don't say:** Confusing it with plain domain randomization.

---

<a id="q11"></a>

### Q11. What does system identification mean concretely, and where does it stop helping?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Replay the same action sequence in sim and real, then fit simulator parameters (friction, gains, masses) to minimize the difference in trajectories. It only fixes parametric mismatch: if the simulator can't represent something at all (cable drag, backlash), no parameter will fix it. Fit a range, not a single value, then randomize within it.

> [!NOTE]
> **Picture it.** Tuning a guitar fixes out-of-tune strings, not a missing string.

**Key points**

- Replay error that plateaus high in specific regimes = missing physics.
- Use diverse trajectories and a held-out validation set.
- Slow drift (wear, heat): periodic recalibration.

**Formula**

```text
e* = argmin_e Σ_t ‖x_real(t) − x_sim(t; e)‖²
```

> [!CAUTION]
> **Don't say:** Conflating system ID with domain randomization.

---

<a id="q13"></a>

### Q13. Adding generated sim data raised the sim benchmark but lowered real success. Diagnose it.

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Check in order of effect size and cost: 1) camera pose mismatch between sim and real (documented 10-25 point cost), 2) the sim-to-real mixing ratio (~99% sim was best; more hurt), 3) task or scene mismatch, 4) controller/dynamics gap (was there any system ID?), 5) privileged information leaking into sim success labels.

> [!NOTE]
> **Picture it.** A flight simulator with the cockpit camera in the wrong spot: great sim scores, confused pilot.

**Key points**

- Camera and PD-gain comparisons are offline config checks.
- Add a mandatory small real-robot gate before promoting any generation change.

> [!CAUTION]
> **Don't say:** Jumping to "add more real data" with no structured diagnosis.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q4"></a>

### Q4. How does Automatic Domain Randomization (ADR) work?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** Each randomization parameter has a range that starts narrow. Sometimes one parameter is pinned at its boundary; if the policy does well there (above a threshold), that boundary widens; if badly, it shrinks. Ranges only grow where the policy already copes, so training never stalls and ends wider than a human would dare.

> [!NOTE]
> **Picture it.** A treadmill that speeds up only when you're comfortably keeping pace.

**Key points**

- OpenAI Rubik's cube: 20% full scrambles vs 0% with manual DR, ~13,000 simulated years.
- Robust to a rubber glove and tied fingers without training on them.
- Independent per parameter: misses combinations that are jointly hard.

**Formula**

```text
H(φ) = (1/d) Σ log(φ_i^high − φ_i^low)
```

> [!CAUTION]
> **Don't say:** "ADR is just random randomization."

---

<a id="q6"></a>

### Q6. Would you use Gaussian splatting in the sim-to-real pipeline? For what?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Yes, for realistic RGB rendering in evaluation and vision-policy training, layered on top of physics. Scan the cell once, attach object splats to physics-driven poses: contacts still come from physics, pixels look real. Lighting is baked in at capture, so moved lights or new objects render wrong.

> [!NOTE]
> **Picture it.** A photoreal skin stretched over the physics skeleton.

**Key points**

- SplatSim: 86.25% zero-shot real success vs 97.5% for real-trained.
- Isaac Sim 5.0 and MJWarp support splat rendering.
- For contact-rich cells the dynamics gap is usually the harder one.

> [!CAUTION]
> **Don't say:** Thinking splatting replaces the physics engine.

---

<a id="q8"></a>

### Q8. Build a sim evaluation suite that predicts which of two checkpoints is better on the real robot. How do you know it's trustworthy?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** Match the real scene rather than randomizing it: green-screen backgrounds, baked textures, system-identified controller gains. Then validate: run several policies in both sim and real and measure ranking agreement with MMRV (penalizes sim picking the wrong winner) alongside Pearson correlation. Re-validate whenever the real cell changes.

> [!NOTE]
> **Picture it.** A weather model is only useful if it predicted the past weeks correctly.

**Key points**

- SimplerEnv: MMRV 0.056 / Pearson 0.924 with visual matching vs 0.143 / 0.778 with randomization.
- Randomize for training, match for evaluation.
- Blind spots: deformables, new camera poses, shadows.

**Formula**

```text
MMRV = (1/N) Σ_i max_j |R_i − R_j| · 1[sim and real disagree on i vs j]
```

> [!CAUTION]
> **Don't say:** "We ran it in sim and it looked fine."

---

<a id="q9"></a>

### Q9. Could a video generation model replace teleoperation for new behaviors?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** Partly. DreamGen fine-tunes a video model on the robot's own videos, prompts it to imagine new behaviors, and labels pseudo-actions with an inverse dynamics model. It got real success on new behaviors from 0% to ~43%. The weak point is physics: only ~55-65% of generated clips are physically plausible, so filtering is essential. Don't use it for precise contact.

> [!NOTE]
> **Picture it.** Learning a dance from AI-generated videos: great for new moves, but some videos have people walking through walls.

**Key points**

- Cost: ~54 h on 1,500 GPUs for 240K samples: the expensive tier.
- Cosmos Transfer is different: photoreal rendering of sim, keeping sim's exact actions.
- Filter with inverse-dynamics confidence and physics checks.

> [!CAUTION]
> **Don't say:** Treating video generation as a drop-in teleop replacement.

---

<a id="q12"></a>

### Q12. LLMs procedurally generating robot tasks and scenes: what has actually been delivered?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** Breadth is real: GenSim went from ~10 seed tasks to 100+ LLM-written tasks and improved transfer by ~25%, but only for pick-and-place. RoboGen stayed sim-only. The bottleneck isn't writing task descriptions, it's generating tasks that are actually solvable and verifiable; RoboCasa's LLM-composed tasks are still at 0-12% success in sim.

> [!NOTE]
> **Picture it.** Brainstorming a thousand recipes is easy; knowing which ones can actually be cooked is the hard part.

**Key points**

- Verify by attempting each task with a strong policy or planner; keep solvable ones.
- Asset generation (Infinigen-Sim) is more mature than task generation.

> [!CAUTION]
> **Don't say:** Citing GenSim/RoboGen as production-ready.

---

## 60-second cheat sheet

1. **MimicGen**: <200 human demos → 50K+ via object-centric SE(3) retargeting + replay + success filtering, not generative hallucination. DexMimicGen: 60→21K, real can-sorting 0%→90%.
2. **RoboCasa scaling**: 28.8% (50 human demos/task) → 47.6% (3,000 generated/task); real co-training 13.6%→24.4%.
3. **Co-training**: sim helps real most when co-trained (~99% sim best) and camera-aligned (10-25 pt cost if misaligned); photorealism explicitly not critical; +38% avg real success (45.3%→81.1%).
4. **DR objective**: `argmax_theta E_{e~p(e)} E_tau[R]` — expected-case approximation of robust control (`max min` is the true version); wider `p(e)` = more conservative. DR ≠ augmentation (DR changes the MDP; augmentation edits a fixed labeled dataset).
5. **ADR**: boundary sampling + performance buffers + threshold-based range expansion; entropy `H=(1/d) sum log(phi_H-phi_L)`; Rubik's cube 20% full-scramble vs 0% manual DR, ~13,000 sim-years.
6. **Twin vs cousin**: twin = exact scene (evaluation, RialTo RL); cousin = affordance-matched, instance-different (IL training robustness, DR in asset space); ACDC 90% (cousin) vs 25% (twin).
7. **RialTo**: ~15 min scan+GUI, 15 real demos, PPO privileged teacher → point-cloud student; BC 10-40% → 75-91% under randomization; ~2 GPU-days/task.
8. **MMRV**: `(1/N) sum_i max_j |R_i-R_j|*1[rank flip]`, lower better, invariant to constant sim-real offset; match (don't randomize) for evaluation; SimplerEnv visual matching 0.056/0.924 vs variant aggregation 0.143/0.778.
9. **Neural trajectories (DreamGen)**: video model + IDM pseudo-actions; 0%→43.2%(seen)/28.5%(unseen) new-behavior real success; physics alignment only 55-65% — filtering is load-bearing.
10. **Contact-rich assembly ≠ locomotion**: RGB perception gap + unreliable simulated force *magnitude* (use direction, depth/keypoints) + tolerances below asset accuracy + deformables largely unsolved; IndustReal (SDF rewards) gets 80-100% real insertion success; architecture fix = policy over impedance/admittance set-points, not raw torque.

---

## Sources

- MimicGen: https://arxiv.org/abs/2310.17596 ; https://mimicgen.github.io/
- DexMimicGen: https://arxiv.org/abs/2410.24185 ; https://dexmimicgen.github.io/
- RoboCasa: https://arxiv.org/abs/2406.02523 ; https://robocasa.ai/ (RoboCasa365 unverified: https://arxiv.org/abs/2603.04356)
- Sim-and-Real Co-Training: https://arxiv.org/abs/2503.24361
- ACDC digital cousins: https://arxiv.org/abs/2410.07408 ; https://digital-cousins.github.io/
- RialTo: https://arxiv.org/abs/2403.03949 ; https://real-to-sim-to-real.github.io/RialTo/
- SplatSim: https://arxiv.org/abs/2409.10161
- SimplerEnv: https://arxiv.org/abs/2405.05941 ; https://simpler-env.github.io/
- ADR / Rubik's cube: https://arxiv.org/abs/1910.07113
- Tobin 2017: https://arxiv.org/abs/1703.06907 ; Peng 2018: https://arxiv.org/abs/1710.06537 ; RMA (numbers unverified, secondary source): https://arxiv.org/abs/2107.04034 ; Rudin et al. 2021: https://proceedings.mlr.press/v164/rudin22a.html
- Reality gap survey (Annual Reviews 2026): https://arxiv.org/abs/2510.20808
- Isaac Sim 5.0 / Isaac Lab 2.2: https://developer.nvidia.com/blog/isaac-sim-and-isaac-lab-are-now-available-for-early-developer-preview/ ; Isaac Lab paper: https://arxiv.org/abs/2511.04831
- MJWarp / MJX / Newton: https://mujoco.readthedocs.io/en/latest/mjwarp/ ; https://github.com/google-deepmind/mujoco_warp ; https://newton-physics.github.io/newton/ (speedup numbers unverified, from project README)
- ManiSkill3: https://arxiv.org/abs/2410.00425 ; Genesis benchmark critique: https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is
- RoboGen: https://arxiv.org/abs/2311.01455 ; GenSim: https://arxiv.org/abs/2310.01361 ; Infinigen-Sim: https://arxiv.org/abs/2505.10755 ; URDFormer: https://arxiv.org/abs/2405.11656 ; Real2Code: https://arxiv.org/abs/2406.08474
- Cosmos WFM: https://arxiv.org/abs/2501.03575 ; Cosmos Transfer: https://nvidianews.nvidia.com/news/nvidia-announces-major-release-of-cosmos-world-foundation-models-and-physical-ai-data-tools
- DreamGen / GR00T-Dreams: https://arxiv.org/abs/2505.12705 ; https://research.nvidia.com/labs/gear/dreamgen ; GR00T N1 blueprint (press claim, unverified): https://nvidianews.nvidia.com/news/nvidia-isaac-gr00t-n1-open-humanoid-robot-foundation-model-simulation-frameworks ; N1.5 (press coverage, unverified): https://www.therobotreport.com/nvidia-cloud-robot-computing-platforms-physical-ai-humanoid-development/
- IndustReal: https://arxiv.org/abs/2305.17110 ; TRANSIC: https://arxiv.org/abs/2405.10315 ; Direction Matters: https://arxiv.org/abs/2602.14174
- ROSIE: https://arxiv.org/abs/2302.11550 ; GenAug: https://arxiv.org/abs/2302.06671 ; CACTI: https://arxiv.org/abs/2212.05711
- Companion note (CMU 16-831 L21 digest): `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L21_sim2real.md`
- Full source detail and uncertainty log: `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/06_simulation_synthetic_data_sim2real.md` (section 7)

**Unverified claims used above:** MJWarp's 152x/313x speedup over MJX (vendor README only, no independent benchmark found; Q1); N1.5's "36 hours vs 3 months" retraining claim (NVIDIA press statement, not independently measured or peer-reviewed; Q9).
