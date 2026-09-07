# Simulation, Synthetic Data & Sim-to-Real

*Question bank 05 of the Senior Robotic Learning Engineer (Agile Robots SE) interview simulation.*

**How interviewers probe this area.** For a role that owns "collection through post-training to on-robot deployment," these questions test whether you treat simulation as one lever in a data-to-model pipeline, not a hobby. Expect a simulator-selection warm-up (Isaac Sim/Lab vs MuJoCo/MJX vs Genesis vs ManiSkill3) that checks whether you've actually profiled a simulator rather than quoted a marketing FPS number; a demo-augmentation question (MimicGen-style) that checks whether you understand the mechanism, not "AI generates demos"; a domain-randomization question wanting the formal objective and its honest cost; a real-to-sim question (twin vs cousin, Gaussian splatting) that probes when photorealism matters and when it doesn't; a sim-evaluation question wanting a named metric (MMRV) instead of "we ran it in sim and it looked fine"; and, given the company's precision-assembly mission, a contact-rich manipulation question where locomotion-style DR doesn't simply transfer. The strongest signal throughout is systems thinking: can you say concretely how a decision at collection/generation time (camera pose, contact model, randomization range) propagates into a training- or evaluation-stage number, with real figures instead of vague confidence.

---

## Q1. Simulator selection for a synthetic-data pipeline

**Question:** "We need a synthetic-data pipeline for a bimanual assembly cell. Isaac Sim/Lab, MuJoCo/MJX, or ManiSkill3/Genesis — how do you actually decide, rather than picking the biggest FPS number?"

**What is being probed:** Real trade-offs (rendering fidelity, contact solver quality, throughput, asset pipeline) vs vendor marketing; awareness that published benchmarks mislead.

**Strong answer:** Isaac Sim/Lab wins when I need RTX sensors, USD assets, Omniverse Replicator for structured DR, and Cosmos Transfer for photoreal video; Isaac Lab 2.2 also ships a joint-friction actuator model built with Hexagon/maxon specifically for sim-to-real parity, which matters for a precision cell. Classic MuJoCo is right for real-time MPC/teleop (mature contact solver, low latency); MJX (JAX port) gives autodiff for gradient-based work; MJWarp gives maximum GPU-parallel throughput (its README claims up to 152x over MJX on locomotion, 313x on manipulation, unverified independently) and now backs Newton (NVIDIA/DeepMind/Disney). ManiSkill3 is strong for vision-based RL specifically: 4.4 GB vs 14.1 GB memory at 128 cartpole envs vs Isaac Lab, 30K+ FPS RGBD on an RTX 4090, and it ships the SIMPLER real-to-sim eval envs directly.

The cautionary tale is Genesis: its "43M FPS" headline came from a minimal Franka scene that took one action then idled >90% of the episode, self-collision off, one substep. An independent corrected benchmark found ~0.29M FPS (150x lower), 3-10x slower than ManiSkill3 on real cube-picking, and ~10x real time with cameras vs ~1,000x for Isaac Lab/ManiSkill3. Lesson: never trust a simulator throughput number not measured in your own scene, with your contacts and rendering on.

**Follow-ups:**
- *Contact-rich insertion instead of pick-and-place?* → Prioritize contact-solver quality and substep count over FPS; IndustReal used Isaac Gym with SDF rewards specifically because naive contact rewards don't shape tight-tolerance insertion.
- *Run two simulators in one pipeline?* → Common (MJX for scale RL, Isaac Sim for photoreal eval), risk is two asset/parameter sources of truth drifting apart.
- *Validate a simulator's contact model?* → System ID against real replay trajectories, then check sim-real rank correlation (SRCC) holds across 2-3 known-different policies before trusting it at scale.

**Red flags:** Quoting vendor FPS unqualified; "Isaac Sim is always better"; not distinguishing MJX (autodiff) from MJWarp (throughput); never run a simulator at scale.

**Teach yourself:** Isaac Sim/Lab = GPU-parallel physics + photoreal RTX rendering + USD assets + sensor sim — bottleneck is perception fidelity/asset diversity. MuJoCo family: mature validated contact solver; MJX trades speed for differentiability; MJWarp trades autodiff for throughput (non-deterministic on GPU). ManiSkill3 (SAPIEN): memory-efficient GPU-parallel vision RL. Throughput depends on scene complexity, substeps, whether contact/rendering are on — reproduce in your own task before trusting a number.

**Difficulty:** senior.

---

## Q2. MimicGen-style demonstration augmentation

**Question:** "You have 200 teleop demos of a peg-in-hole task and can't afford 20,000 more teleop episodes. How do you get there?"

**What is being probed:** Understanding the actual mechanism — object-centric SE(3) retargeting, replay, success filtering — not "AI makes more demos."

**Strong answer:** This is MimicGen: <200 human demos → 50K+ demos across 18 tasks. Split each source demo into object-centric subtask segments; express each segment's end-effector poses relative to the object pose `T_obj_src`; in a new scene with object pose `T_obj_new`, apply the rigid transform `T_obj_new · (T_obj_src)^-1`, splice a short interpolation to the transformed segment start, execute through the real controller in sim, and keep the episode only if it succeeds. This is re-execution through physics, not dataset editing — a bad transform simply fails and is filtered. DexMimicGen extends this to bimanual/dexterous manipulation with synchronized dual-arm transforms: 60 source demos → 21K across 9 tasks/3 embodiments, real can-sorting 0% (4 demos) → 90% (40 generated) on a GR-1.

For peg-in-hole: build/reuse a twin with known object poses; sample the initial-state distribution I actually need at deployment (pose ranges, distractors) rather than a training-convenient one — RoboCasa shows generated-data diversity is bounded by the sampled initial-state distribution; track generation success rate as a data-quality metric; be careful that kinematic retargeting may not respect force/compliance for the insertion segment specifically — validate it separately, possibly with force-aware replay. Finally co-train generated with the 200 real demos rather than training on generated data alone (co-training mixes best around 99% sim).

**Follow-ups:**
- *Non-rigid target object?* → Breaks the transform assumption; deformables/liquids are a flagged limitation across RoboCasa, RialTo, and the co-training paper.
- *How do you know generated data helps the real policy, not just sim?* → Track held-out real validation, not sim success rate — camera misalignment can improve sim metrics while degrading real.
- *What does a collapsing generation success rate signal?* → Widening the pose range past the physically valid regime for the transform assumption.

**Red flags:** "Generative model hallucinates demos"; not knowing failed episodes are filtered; assuming this works for deformables; no real-data validation.

**Teach yourself:** Segment poses relative to `T_obj^src`; retarget by `T_obj^new · (T_obj^src)^-1`; interpolate, execute, filter by success. Requires known rigid object poses; generated diversity = sampled initial-state diversity.

**Difficulty:** senior.

---

## Q3. Domain randomization: formal objective and its cost

**Question:** "Define domain randomization mathematically, say what it approximates, and what it costs."

**What is being probed:** Rigor — the objective, the connection to robust control, the real trade-off (conservatism vs coverage), and DR vs augmentation.

**Strong answer:** DR trains a policy blind to simulator parameters `e` (friction, mass, gains, delays, textures) by maximizing *expected* return over `p(e)`: `theta* = argmax_theta E_{e~p(e)} E_{tau~p(tau|theta,e)}[sum_t gamma^t r_t]`. This approximates robust control, not equals it — classical robust control optimizes worst case, `max_theta min_e J`. Consequence: DR gives good average performance across `p(e)`'s support but no guarantee on a tail-event `e_real`, and wider `p(e)` means more conservative (often lower-peak) policies, since the policy hedges across a distribution.

Distinguish DR from augmentation: augmentation perturbs a *fixed labeled dataset*, `(o,y) -> (T(o),y)`, labels unchanged (ROSIE, GenAug, CACTI); DR perturbs the *generating process* — the MDP's transitions/observations change with `e`, so trajectories and rewards genuinely differ. MimicGen is neither: it re-executes transformed trajectories through real physics and filters by success. Typical ranges: friction ~U(0.2,1.1)×nominal, link mass ×U(0.7,1.3), P/D gains ×U(0.75,1.25), delay U(20,60) ms, periodic pushes; sample physical parameters per-episode, observation noise per-step. I'd always validate `e_real` is inside the support of `p(e)` — DR outside its support is not a safety net.

**Follow-ups:**
- *Concrete DR failure from a support mismatch?* → Friction randomized only in [0.5,1.0] fails on an unexpectedly icy/oily real surface.
- *How do you know a DR range is too wide?* → Stalled training curves, or a nominal-environment success rate much lower than a specialized policy's — the conservatism tax.
- *Why per-episode vs per-step matters?* → Physical parameters are constant within a real episode; sensor noise varies per timestep — mismatching teaches a wrong noise model.

**Red flags:** Can't write the objective; conflates DR with augmentation; "randomize everything as much as possible" with no cost acknowledgment.

**Teach yourself:** DR = expected-case optimization over a randomization distribution, distinct from minimax robust control. Wider `p(e)` → better worst-case coverage, worse average/peak performance, higher-variance gradients. This tension motivates ADR (Q4).

**Difficulty:** senior.

---

## Q4. Automatic Domain Randomization (ADR)

**Question:** "Manual DR failed on the hardest real cases. How does automatic DR fix that, mechanically?"

**What is being probed:** The actual algorithm (boundary sampling, performance buffers, thresholded expansion), not the buzzword.

**Strong answer:** ADR (OpenAI 2019) maintains per-parameter bounds `phi_i^L <= lambda_i <= phi_i^H` for `d` dimensions, grown automatically. Loop: with probability `p_b`, clamp one dimension to a boundary while sampling the rest normally (generates boundary-difficulty episodes); otherwise sample all dimensions uniformly. Store episode performance in a buffer keyed by (dimension, boundary); once a buffer reaches size `m`, compute mean performance: if above threshold `t_H`, push that boundary outward by `Delta` (harder); if below `t_L`, pull inward. Track difficulty by entropy `H(phi) = (1/d) sum_i log(phi_i^H - phi_i^L)`.

Why it beats manual DR: ranges only grow where the policy already copes, so training never stalls on an impossible distribution, and the final range is wider than a human would dare set. Result: OpenAI's Rubik's cube policy (~13,000 simulated years) solved a full scramble 20% of the time and half-scrambles 60%, robust to a rubber glove, tied fingers, a blanket, pen pokes — none trained on explicitly. Manual DR got 0% on the full scramble. Bonus: because the policy was recurrent, its hidden state implicitly adapted online to the unknown `e` within an episode — "learning to adapt" (Q7) emerging for free.

**Follow-ups:**
- *What does ADR entropy tell you operationally?* → A curriculum-difficulty dashboard metric; plateauing entropy with continued reward gains can mean the current randomization has saturated.
- *Would ADR discover correlated-parameter difficulty?* → No — factorized/independent per dimension, can't find a jointly-hard region that looks fine on each marginal.
- *Cost vs manual DR?* → Meaningfully more compute (13,000 sim-years) but a better final policy.

**Red flags:** "ADR = arbitrary randomization"; can't describe boundary sampling; doesn't know the Rubik's cube result.

**Teach yourself:** ADR is a curriculum over `p(e)` using boundary-conditioned rollouts as the probe and a threshold rule to grow/shrink each range independently — "add difficulty only once mastered," applied to a randomization-range hyperparameter.

**Difficulty:** staff.

---

## Q5. Digital twins vs digital cousins for real-to-sim

**Question:** "Twin or cousin for our cell — and why would the answer differ between 'evaluate my policy' and 'train a robust policy'?"

**What is being probed:** Real-to-sim serves two purposes with opposite fidelity requirements.

**Strong answer:** A twin reproduces one specific real scene exactly — RialTo: a Polycam/ARCode/NeRFStudio scan plus ~15 minutes of GUI work to separate objects and add joints. A cousin preserves geometric/semantic affordances without the exact instance — ACDC builds these from one RGB image: caption with GPT-4o, segment with GroundedSAM-v2, lift to point clouds with DepthAnything-v2, match to BEHAVIOR-1K assets by CLIP category then DINOv2 similarity, place/rescale/de-penetrate.

For *evaluation*, use the twin: SimplerEnv matches the real scene as closely as possible (green-screen, baked textures, PD system ID) because any extra mismatch is just evaluation noise; RialTo needs the same scene to distill teacher into student. For *training robustness*, use the cousin — training on one twin gives a point estimate the policy can overfit to; a cousin (or family of cousins) is DR in asset space, giving a neighborhood around the real scene. ACDC's number: cousin-trained 90% zero-shot real success on cabinet opening vs 25% for twin-trained, and cousin policies degrade gracefully with DINOv2 distance to the real object while twin policies collapse sharply outside their exact instance. Rule: twins for evaluation and scene-specific RL (RialTo); cousins — plural — for the bulk of IL training data.

**Follow-ups:**
- *Cost of building a cousin?* → Off-the-shelf perception models chained together; cheap relative to a physics-RL run; bottleneck is asset-library coverage.
- *What breaks a twin fastest?* → Any change to the real cell (arrangement, lighting, moved fixture) — it's a point estimate.
- *Cousins for evaluation too?* → Not for trusted rankings (loses SimplerEnv's fidelity); fine as a robustness stress-test suite, separate from the primary oracle.

**Red flags:** Treats twin/cousin as synonyms; assumes photorealism (not affordance match) is what makes cousins work.

**Teach yourself:** Twin = point estimate (evaluation, scene-specific RL). Cousin = affordance-matched, instance-different (IL training robustness) — DR applied to asset generation, same logic as Q3/Q4 one level up.

**Difficulty:** senior.

---

## Q6. Gaussian splatting in the data pipeline

**Question:** "Would you use Gaussian splatting in the sim-to-real pipeline, and for what specifically?"

**What is being probed:** Currency and a realistic (not hype-driven) sense of what 3DGS buys and where it breaks.

**Strong answer:** Yes, for RGB rendering fidelity in evaluation and vision-policy training, layered on top of physics, not instead of it. 3DGS represents a scene as anisotropic Gaussians with opacity and view-dependent color, rasterized in real time; scan the cell once, attach robot/object splats to physics-driven poses, so contacts still come from physics while rendering is photoreal. SplatSim does this: 86.25% zero-shot real success for a splat-trained policy vs 97.5% for real-trained — a smaller visual gap than texture-randomized rendering, at a fraction of real-data cost. Isaac Sim 5.0's NuRec/3DGUT and MJWarp's batch renderer now support splat rendering natively.

Caveats: lighting is baked in at capture time — no correct shadows/specular when you introduce a new object or move a light; deformables need extra machinery beyond vanilla 3DGS; splats are a rendering primitive, not a contact primitive, so system ID still matters as much as ever. For a contact-rich assembly cell, the dynamics gap is usually the harder one, so I'd budget splatting effort proportional to how vision-gated the task is.

**Follow-ups:**
- *Vs heavier visual randomization?* → For evaluation, SimplerEnv shows matched/baked textures beat heavy randomization (MMRV 0.056 vs 0.143); for training-time robustness, randomization/cousins still win.
- *Novel object not in the scan?* → No cast-shadow interaction with existing geometry, no splat representation unless scanned/inserted separately.
- *Robustness to lighting changes?* → No — lighting is baked; needs a re-scan or a different renderer with parametrized lights.

**Red flags:** Thinks splatting replaces the physics engine; no awareness of baked lighting.

**Teach yourself:** Scene = `{mu_k, Sigma_k, alpha_k, c_k(theta)}` per Gaussian, splatted and alpha-composited — fast, unlike NeRF's per-ray MLP. In the pipeline it replaces the *renderer* only; poses still come from rigid/articulated-body simulation.

**Difficulty:** senior.

---

## Q7. Learning to adapt: RMA and privileged teacher-student

**Question:** "Walk me through teacher-student for sim-to-real, and where imitation learning shows up inside an otherwise-RL pipeline."

**What is being probed:** The "learning to adapt" (adaptive-control) branch of sim-to-real, and recognizing IL as the distillation step nested inside RL.

**Strong answer:** Train a privileged teacher `pi(x, e)` via PPO in sim, with direct access to ground-truth `e` (mass, friction, contact state) unavailable on the real robot. Distill into a deployable student `pi_s(x, H_t)` using only real-observable history `H_t`, via imitation learning (supervised regression or DAgger-style online distillation against the teacher). This is exactly where IL enters an RL-centric pipeline: RL provides the training signal (privileged exploration finds good behavior), IL produces the deployment artifact (student imitates, no reward at deployment).

RMA (2021) is a specific instance: the student learns an adaptation module regressing a latent `z_hat = phi(H_t)` matching the teacher's `z = mu(e)`, base policy frozen — so the student infers the environment online rather than learning new control from scratch. RialTo applies the same pattern to manipulation: PPO privileged-state teacher under pose/distractor/disturbance randomization, distilled into a point-cloud student, lifting BC 10-40% → 91%/77%/75% success under those perturbations, ~2 GPU-days per task. This decouples what the policy needs to know (privileged, sim-only) from what it can observe at deployment, pushing the gap-closing burden onto a supervised step that's easier to debug than end-to-end robustness under partial observation.

**Follow-ups:**
- *Why not train the student directly with RL under partial observation?* → POMDP credit assignment/exploration is much harder; teacher-student decomposes it into RL-with-privilege + supervised distillation, generally more sample-efficient.
- *What breaks distillation specifically?* → Covariate shift between teacher-rollout and student-rollout states (classic IL problem, cf. DAgger in `hw3_imitation_learning/`); fix with on-policy relabeling.
- *Must modalities match between teacher and student?* → No — RMA teacher uses full state, student uses proprioceptive history; RialTo teacher uses privileged state, student uses point clouds.

**Red flags:** Confuses teacher-student with plain DR; doesn't know RialTo/RMA or gets the information-flow direction backwards.

**Teach yourself:** Teacher `pi(x,e)` (RL, privileged); student `pi_s(x,H_t)` (IL, deployable). RMA: `min_phi E[||phi(H_t) - mu(e)||^2]`, base policy frozen. This is the "learning to adapt" branch of sim-to-real, combinable with domain randomization.

**Difficulty:** staff.

---

## Q8. Sim-based evaluation and MMRV

**Question:** "Build a sim-based evaluation suite that reliably predicts which of two VLA checkpoints does better on the real robot. How, and how do you know it's trustworthy?"

**What is being probed:** A real evaluation-correlation metric, and the counterintuitive rule that evaluation wants fidelity while training wants diversity.

**Strong answer:** SimplerEnv's approach: *match*, don't randomize. Green-screen the real background, bake real textures, average arm color, run PD-gain system ID (simulated annealing, 3 rounds) against real trajectories. Across >1,500 paired sim/real evals (RT-1, RT-1-X, RT-2-X, Octo on Google-Robot/WidowX), this gives MMRV 0.056 / Pearson r 0.924 (Google-Robot average) vs 0.143/0.778 for heavy visual randomization.

The metric is MMRV (mean maximum rank violation), not raw correlation: `RankViolation(i,j) = |R_i - R_j| * 1[(R_{S,i}<R_{S,j}) != (R_i<R_j)]`; `MMRV = (1/N) sum_i max_j RankViolation(i,j)`, in [0,1], lower better. It's invariant to a constant sim-real offset (sim uniformly harder is fine) but heavily penalizes sim telling you to ship the wrong checkpoint. Pearson is scale-blind and outlier-dominated; report both, trust MMRV for go/no-go. Operationally: a nightly SimplerEnv-style regression suite against a matched twin, tracking MMRV over checkpoint history, with periodic real spot-checks to catch drift as the sim environment silently decorrelates from a changing real cell.

**Follow-ups:**
- *Why not just track sim success rate over time?* → Can trend up while real stagnates if sim has drifted from real; MMRV against real spot-checks catches that.
- *What real regime does this fail to predict?* → Rigid objects only, fixed cameras, no shadows — deformables, novel camera poses, lighting robustness are out of scope.
- *Catching novel distribution shift before it happens?* → SimplerEnv's own texture-perturbation test correctly predicted Octo-Base's higher texture-sensitivity vs RT-1-X; build a probe-perturbation library as a standing check.

**Red flags:** "Just run more sim episodes and average"; doesn't distinguish eval-time matching from train-time randomization; can't write the MMRV formula.

**Teach yourself:** Formula above. Design principle: randomize for training coverage, match for evaluation fidelity — you're measuring a ranking, not building robustness.

**Difficulty:** staff.

---

## Q9. Generative video / world models as a data source

**Question:** "Could a video generation model replace teleoperation for new behaviors? Where does it work, where does it break?"

**What is being probed:** Currency on "neural trajectory" generation (DreamGen/GR00T-Dreams, Cosmos), with a critical eye on the real weak point.

**Strong answer:** It's a real source for behavior/environment generalization, with a known weak point: physics fidelity. DreamGen's pipeline: (1) LoRA-fine-tune a video model (WAN 2.1 14B, rank-4) on the robot's own teleop video (2,884 GR1 trajectories); (2) prompt with an initial frame + new instruction to synthesize video of a new behavior/environment never teleoperated; (3) label pseudo-actions via an inverse dynamics model, `a_t = IDM(o_t, o_{t+1})`; (4) train the policy on these "neural trajectories," optionally mixed with real. Result: real GR1 success on new behaviors went 0% → 43.2% (seen env) / 28.5% (unseen), 22 new verbs, 10 environments; NVIDIA's GR00T-Dreams retrained N1→N1.5 in 36 hours vs an estimated ~3 months of collection (press claim, unverified).

The weak point: DreamGen Bench's physics-alignment score is only ~55-65% (vs 77% instruction-following) — a real fraction of generated trajectories violate physical plausibility, so VLM/IDM-confidence filtering is load-bearing, not optional. I would not use this for contact-precision tasks where exact contact dynamics is the thing being learned; use it for behavioral/environmental coverage, relying on real or physics-accurate sim data for contact-critical segments. Cost is real too: 54 hours on 1,500 L40 GPUs for 240K samples — order 10^5 GPU-hours, the expensive tier of the data-generation stack. Cosmos Transfer is a different tool: converts a simulator's own segmentation/depth/pose renders into photoreal video while keeping the simulator's exact ground-truth actions — sim-to-photoreal rendering, not action synthesis, and it composes with MimicGen-style generation rather than competing.

**Follow-ups:**
- *Catching a bad pseudo-action before it poisons training?* → IDM confidence thresholds, physics-alignment VLM scoring, held-out real-only baseline comparison.
- *Does log-linear scaling hold forever?* → Only tested to 240K samples; re-validate past that, especially once the fine-tuned video model's novelty saturates.
- *When is Cosmos Transfer the wrong tool?* → When you need new behavior coverage, not just better rendering of behavior the simulator can already execute.

**Red flags:** Treats video generation as a drop-in teleoperation replacement; unaware pseudo-actions come from an IDM, not the video model; no mention of the physics-alignment weak point.

**Teach yourself:** Neural trajectory = generated video + IDM/LAM pseudo-actions. Chain of trust: video plausibility → action-labeling accuracy → filtering; DreamGen's own benchmark shows plausibility (~55-65%) is the current bottleneck.

**Difficulty:** staff.

---

## Q10. Contact-rich assembly sim-to-real (the company-relevant case)

**Question:** "Locomotion sim-to-real is largely solved — ANYmal trains in minutes and transfers reliably. Why is contact-rich precision assembly so much harder, and how would you architect around it?"

**What is being probed:** The specific mechanisms that make manipulation harder than locomotion, tied directly to Agile Robots' force-sensing precision-assembly mission.

**Strong answer:** Locomotion transfers well because proprioception has a small perception gap (measured directly), contacts are with simple ground geometry, and massively parallel RL + DR + terrain curricula are mature — Rudin et al. trained a flat-terrain ANYmal policy in <4 minutes, rough terrain in ~20. None of that holds for precision assembly. The perception gap is on RGB specifically — the highest-gap modality; the 2026 reality-gap survey (arXiv 2510.20808) recommends depth/keypoints and velocity-based over position-based control. Simulated contact *force magnitudes* are unreliable, so a 2026 paper ("Direction Matters") argues force *direction* is a more dynamics-invariant feature — directly actionable for a force-torque pipeline. Tight tolerances often sit below simulated asset geometric accuracy and naive contact-solver precision, so reward shaping needs care — IndustReal uses simulation-aware updates and SDF-based rewards with sampling-based curricula, reporting real success 80%/97.5%/100% (pegs/gears/connectors), transferring end-to-end without further real adaptation. Deformables and liquids remain largely unsolved across RoboCasa, the co-training paper, and RialTo alike.

Architecturally: (1) have the policy command impedance/admittance set-points to a fast (1 kHz) low-level force controller rather than raw torque end-to-end, so contact-stiffness mismatch is absorbed by the controller — the "learning higher-level policies" pattern (e.g. CAJun for locomotion); (2) prefer depth/keypoints and force-direction features over RGB/force-magnitude; (3) reserve RL-in-sim with SDF rewards (IndustReal) for the core insertion behavior, human-correction residual policies (TRANSIC, FurnitureBench) for what sim gets wrong; (4) treat deformable subtasks as real-data-only until real-to-sim tooling matures.

**Follow-ups:**
- *Why does force direction transfer better than magnitude?* → Simulated stiffness/friction coefficients are approximate, so magnitude is unreliable, but direction is mostly determined by contact geometry, which sim gets right.
- *A concrete reward-shaping mistake that breaks insertion RL?* → Sparse binary success gives no gradient near-but-not-quite-inserted; SDF-based dense rewards fix it (IndustReal's key contribution).
- *TRANSIC's human-correction residual in a full pipeline?* → A bridge: sim handles the bulk, a human corrects online where sim fails, correction becomes training signal; residual magnitude diagnoses where the sim model is worst.

**Red flags:** "Manipulation is just harder, more DOF" with no named mechanism; no awareness this is the company's core technical mission; no mention of impedance/force control.

**Teach yourself:** 2026 reality-gap survey checklist: model every task-relevant variable; *reduce* the gap (sysID, residual models, real-to-sim, low-gap modalities); *overcome* the rest (DR over an estimated range, adaptation, asymmetric actor-critic + distillation, co-training); train at scale; monitor SRCC continuously, watching for high sim performance with low SRCC — the sign the policy is exploiting a sim artifact.

**Difficulty:** staff.

---

## Q11. System identification and its limits

**Question:** "What does system identification mean concretely in a sim-to-real pipeline, and where does it stop being useful?"

**What is being probed:** Precision — the objective being minimized, and the parametric/non-parametric mismatch distinction (the limit of sysID).

**Strong answer:** SysID fits simulator parameters `e` to minimize discrepancy between simulated and real rollouts of the *same* executed action sequence — offline replay error: `e* = argmin_e sum_t ||x_real_t - x_sim_t(e)||^2`. SimplerEnv applies this narrowly to the arm controller (PD gains via simulated annealing over 3 rounds, `L_sysid = L_transl + L_rot`); Isaac Sim 5.0 adds a joint-friction actuator model developed with Hexagon/maxon specifically for parity.

The limit: sysID only closes the *parametric* gap (some `e*` makes `P_sim(.|e*) ~ P_real`), nothing for *non-parametric* mismatch — phenomena the model class can't represent at all (cable drag, unmodeled deformables, backlash beyond the actuator model). No parameter fitting fixes a model-class problem; you need a residual model, adaptation (Q7), or real fine-tuning. Second pitfall: fitting a *mean* parameter isn't enough — real friction varies across workspace and wear, so the right target is often a *range* consistent with observed variability, then randomize training within that measured range. SysID and DR compose (evidence-based `p(e)`), they don't substitute.

**Follow-ups:**
- *Detecting non-parametric mismatch vs needing better sysID?* → Replay error plateaus and stays large after convergence, especially concentrated in specific regimes (e.g. fast contact transitions) — a missing model term, not a wrong value.
- *Overfitting sysID to a small trajectory set?* → Fits idiosyncrasies rather than true dynamics; mitigate with a diverse fitting set and held-out validation.
- *Online sysID during deployment?* → Yes for slowly varying parameters (wear, thermal drift) via periodic recalibration; RMA-style adaptation is the fast-timescale analogue.

**Red flags:** Conflates sysID with DR; can't state what's minimized or over what data; no parametric/non-parametric distinction.

**Teach yourself:** `e* = argmin_e sum_t ||x_real_t - x_sim_t(e)||^2` over matched real/sim rollouts. Reduces parametric mismatch only. Right combination: sysID → credible range for `p(e)`, then randomize within it.

**Difficulty:** senior.

---

## Q12. Procedural task and scene generation with LLMs — hype vs delivered results

**Question:** "LLMs procedurally generating robot tasks and scenes — what has it actually delivered, and where's the bottleneck?"

**What is being probed:** Calibration — separating genuine results from unscaled demos, and correctly identifying the bottleneck (verification, not generation).

**Strong answer:** GenSim (ICLR 2024): ~10 seed Ravens/CLIPort tasks → 100+ LLM-written tasks; multitask policies pretrained on them transfer better to unseen long-horizon real tasks, +25% over baselines — real, measured, but scoped to pick-and-place. RoboGen (ICML 2024): full propose-generate-learn cycle, but simulation-only, no real deployment reported. RoboCasa's own LLM-guided composite tasks are still at 0-12% success even in sim, vs much higher on atomic tasks — telling you the bottleneck isn't generating task *descriptions*, it's generating and verifying tasks that are actually solvable at the proposed difficulty.

The pattern: LLM generation is good at breadth (many plausible task/scene combinations, cheaply), weak at guaranteeing quality/solvability without a downstream verification loop. Infinigen-Sim (procedural articulated assets across 12 categories with correct physics) is a more mature, complementary piece — asset generation is a narrower, more checkable problem than full task generation. URDFormer/Real2Code predict URDF/articulation code from a single image, useful for fast sim population but limited by single-view ambiguity. My take: use LLM task generation for breadth in low-stakes pretraining-scale RL, not unverified for tasks that gate a production evaluation suite.

**Follow-ups:**
- *How would you verify generated tasks?* → Attempt with a strong policy or scripted/motion-planning baselines; keep only tasks solved at some non-trivial rate — mirrors MimicGen's filtering, one level up at the task-definition level.
- *What does RoboCasa's 0-12% composite success tell you?* → Either genuinely too-hard tasks or subtly unsolvable ones (wrong preconditions) — needs per-task diagnosis, which is the argument for verification.
- *Asset generation vs task generation maturity?* → Asset generation is more mature — geometric/physical validity is more checkable than semantic task solvability.

**Red flags:** Cites GenSim/RoboGen as production-ready without caveats; unaware of RoboCasa's 0-12% number; doesn't identify verification as the bottleneck.

**Teach yourself:** Pipeline: propose (LLM writes descriptions) → generate (populate assets, write success criteria) → learn/verify (run a policy, check success). Bottleneck is generate→verify, addressed by success-based filtering analogous to MimicGen.

**Difficulty:** senior.

---

## Q13. Diagnosing sim data that helps sim but hurts real

**Question:** "Sim-augmented policy's sim benchmark went up; real success went down after adding the generated data. Diagnose it."

**What is being probed:** Systems-level debugging — enumerating concrete, checkable hypotheses in priority order, not "check the data quality."

**Strong answer:** In the order I'd actually test: (1) Camera-pose misalignment — the co-training paper's largest documented effect, costing 10-25 points (67%→56%, 95%→70% in their ablations); cheapest to verify, so first. (2) Sampling-ratio miscalibration — best mixing was ~99% sim/1% real in that paper, but pushing further (99.5-99.9%) degraded performance, so I'd sweep the ratio rather than assume more sim is strictly better. (3) Task/scene misalignment — generic prior sim data helps less than task-aware cousins matched to the real object set/layout. (4) Controller/dynamics gap — unidentified PD gains or actuator models in the generation pipeline teach action distributions that don't match real dynamics; check whether generation did any system ID at all. (5) Privileged-information leakage — if MimicGen-style success filtering relied on privileged sim state (exact pose) not recoverable from real observations, the dataset is biased toward trajectories a real-observation-only policy can't execute; look for suspiciously precise blind actions with no visible correction behavior.

I'd triage in that order because camera pose and mixing ratio are fast, high-effect-size checks; the rest need deeper investigation. The meta-lesson: a decision at collection/generation time is invisible in the sim benchmark but fully visible in real success, which is why the pipeline needs real-validation gates, not just sim-metric gates, before a generation-pipeline change ships.

**Follow-ups:**
- *Which of these are offline checks, before touching hardware?* → Camera-pose and controller/PD-gain comparisons are config-level, offline; task-distribution alignment partially offline (compare object/scene statistics); real validation is still ultimately required.
- *One automated gate to add?* → A mandatory small real-robot validation batch before any generation-pipeline change is promoted to the full training set.
- *How would privileged leakage show up in the data?* → Suspiciously precise blind insertions with no search/correction behavior visible.

**Red flags:** Jumps to "add more real data" without structured diagnosis; skips camera-pose misalignment (the largest documented effect); "more sim data is unambiguously good."

**Teach yourself:** Enumerate pipeline stages between generation and deployment (camera calibration, controller match, scene/task distribution, success-labeling validity, mixing ratio); check each independently, prioritized by known effect size and check cost. The instance of "systems-level thinking": a data-generation-stage change is only validated by its deployment-stage effect.

**Difficulty:** staff.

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

**Unverified claims used above:** MJWarp's 152x/313x speedup over MJX (vendor README only, no independent benchmark found); RMA's specific success percentages (73.5%/76.2%/52.1%, secondary summary); RoboCasa365 task/scene/hour counts (single unconfirmed 2026 listing); GR00T's "780K trajectories in 11 hours" and N1.5's "36 hours vs 3 months" (NVIDIA press statements, not independently measured or peer-reviewed).
