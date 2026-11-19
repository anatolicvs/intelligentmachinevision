# Imitation Learning & Vision-Language-Action Models

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/01_imitation_learning_and_vla.md](detailed/01_imitation_learning_and_vla.md).*

**How interviewers probe this area.** Interviewers check three things here: can you explain *why* copying demonstrations drifts and what DAgger does about it; can you place an architecture choice (chunking, diffusion vs flow vs tokens, VLM + action expert) on the speed/quality trade-off with real numbers; and can you connect a data-collection decision to a result several stages later. Citing an ablation beats naming a model.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. Behavior cloning drifts at test time. Why, and what does DAgger fix (and not fix)?](#q1) | Senior |
| 🔥🔥🔥 | [Q2. What does action chunking buy you, what does it cost, and is open-loop chunk execution realistic?](#q2) | Senior |
| 🔥🔥🔥 | [Q4. Draw a pi0 / GR00T-style VLA. Where do the parameters live, and why is it split that way?](#q4) | Senior |
| 🔥🔥🔥 | [Q13. You have 10,000 hours of teleop data and 100 hours of real autonomous rollouts. How do you train one policy?](#q13) | Senior |
| 🔥🔥 | [Q3. Diffusion policy vs flow matching vs FAST tokens: when would you pick each?](#q3) | Senior |
| 🔥🔥 | [Q6. Your goal-conditioned policy may be ignoring the goal. What makes goal conditioning hard and how do you check?](#q6) | Senior |
| 🔥🔥 | [Q7. Why does mixing web data into robot training help a robot policy? What's the modern version?](#q7) | Senior |
| 🔥🔥 | [Q8. A 7B VLA is at 60% on an insertion task. Design RL fine-tuning on the real robot. Why does naive RL fail?](#q8) | Staff |
| 🔥🔥 | [Q9. The brake light predicts braking better than the road does. What is causal confusion and how do you prevent it?](#q9) | Senior |
| 🔥🔥 | [Q10. Why use delta actions (a_t = s_{t+1} − s_t) instead of absolute targets, and why is the gripper different?](#q10) | Senior |
| 🔥🔥 | [Q11. Budget: 500 more demos in your 3 environments, or 100 each in 5 new ones?](#q11) | Staff |
| 🔥🔥 | [Q14. When would you learn a world model instead of a policy directly?](#q14) | Senior |
| 🔥 | [Q5. OpenVLA-OFT went from 76.5% to 97.1% on LIBERO without changing the backbone. What changed?](#q5) | Staff |
| 🔥 | [Q12. Design the post-training loop for a VLA on a new assembly task with only 50 demos.](#q12) | Staff |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. Behavior cloning drifts at test time. Why, and what does DAgger fix (and not fix)?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Skild AI

> [!TIP]
> **30-second answer.** Behavior cloning only ever sees states the expert visited. At test time the robot makes a small mistake, lands somewhere new, makes a bigger mistake, and snowballs. DAgger fixes this by letting the robot drive, asking the expert to label the states the robot actually reached, and retraining on those.

> [!NOTE]
> **Picture it.** Learning to drive only from videos of perfect driving. The first time you drift toward the curb you've never seen what recovery looks like, so you drift more.

**Key points**

- Error bound: BC grows like **O(εT²)** over horizon T; DAgger brings it to **O(εT)**.
- DAgger fixes one thing: the mismatch between training states and test states.
- It does **not** fix a bad or inconsistent expert, multimodal demos, the cost of an on-call expert, or the safety of running a half-trained policy on hardware.
- In practice teams use **HG-DAgger**: the human only takes over when the robot is about to fail (what hw3's `dagger_eval.py` does).

**Formula**

```text
BC cost ≤ O(ε·T²)    DAgger cost ≤ O(ε·T)
```

> [!CAUTION]
> **Don't say:** Calling DAgger "just collecting more data", or saying it solves imitation learning with no caveats.

**Follow-ups**

- *Why is HG-DAgger data biased?* → It's mostly recovery behavior from wherever the human chose to step in, not a uniform sample of states.
- *No robot yet, cold start?* → Broader first teleop pass, a scripted or sim expert, or augmentation before DAgger is practical.

![Why behavior cloning drifts, and what DAgger adds](diagrams/dagger.svg)

*Left: trained only on the expert's states, each small error lands the policy somewhere new, and the error snowballs (∝ T²). Right: DAgger lets the policy drive, asks the expert for the right action in the states it actually reached, and retrains, keeping error ∝ T.*

---

<a id="q2"></a>

### Q2. What does action chunking buy you, what does it cost, and is open-loop chunk execution realistic?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Figure AI

> [!TIP]
> **30-second answer.** Chunking predicts the next k actions from one observation. Fewer decisions means fewer chances to drift, and it can copy human pauses a one-step policy can't. The cost is reactivity: while a chunk plays out, the robot is blind. Real systems re-predict every step and blend overlapping chunks (temporal ensembling), unlike hw3's play-16-then-replan setup.

> [!NOTE]
> **Picture it.** Reading a whole phrase ahead when you speak instead of one word at a time: smoother, but you can't react mid-phrase if someone interrupts.

**Key points**

- **ACT ablation:** 1% success with k=1 → 44% with k=100, all else equal.
- hw3 plays all 16 actions open-loop at 10 Hz: **1.6 s blind** to an obstacle that moves.
- Temporal ensembling: query every step, weight older predictions with w_i = exp(−m·i).
- Typical chunk sizes: OFT 8 (LIBERO) / 25 (ALOHA); pi0 50 steps at 50 Hz.

**Formula**

```text
a_{t:t+k} = π(o_t)     â_t = Σ w_i·a_t^(i) / Σ w_i,  w_i = exp(−m·i)
```

> [!CAUTION]
> **Don't say:** Describing chunking only as "predicting several actions" without the compounding-error reason, or not knowing it costs reactivity.

**Follow-ups**

- *Add ensembling to hw3?* → Keep a buffer of predictions per timestep, infer every step, weighted average: k× more forward passes.

![Open-loop chunks vs temporal ensembling](diagrams/chunk.svg)

*Top: hw3 plays each 8-step chunk blind, then re-plans. Bottom: ACT predicts a chunk every step; at any timestep (here t = 10) several overlapping predictions exist and are blended with weights exp(−m·i), keeping chunking's smoothness without going blind.*

---

<a id="q4"></a>

### Q4. Draw a pi0 / GR00T-style VLA. Where do the parameters live, and why is it split that way?

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** A big pretrained vision-language model (2-7B) understands the scene and instruction. A small action expert (100-300M, flow or diffusion) reads the VLM's features and emits an action chunk. They're split because a 3B model can't run at control rate, and because gradients from the action head can damage the VLM's knowledge.

> [!NOTE]
> **Picture it.** A manager who decides "pick up the red cup" a few times a second, and a fast hand that makes the tiny corrections 100 times a second.

**Key points**

- **Two clocks:** slow "System 2" (~7-10 Hz) and fast "System 1" (50-200 Hz).
- The fast loop uses fresh joint readings with a slightly stale semantic latent.
- Per-robot projector layers at the edges keep the shared backbone embodiment-agnostic.
- pi0.5 Knowledge Insulation stops action-head gradients from corrupting the backbone.

> [!CAUTION]
> **Don't say:** Calling a VLA "just a bigger BC policy", or not knowing why the action expert is separate.

**Follow-ups**

- *Why not run the whole model at control rate?* → A model small enough for 200 Hz loses the language grounding that makes VLAs generalize.

![Anatomy of a pi0 / GR00T-style VLA](diagrams/vla.svg)

*A big vision-language backbone runs slowly and decides what to do; a small action expert reads its features plus fresh joint readings and emits action chunks fast; a 1 kHz impedance controller below turns targets into torques.*

---

<a id="q13"></a>

### Q13. You have 10,000 hours of teleop data and 100 hours of real autonomous rollouts. How do you train one policy?

**🔥🔥🔥 Asked constantly** · Senior · Reported: Skild AI · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Pretrain on the big teleop set for broad skills, then post-train on the rollouts, which match the deployment distribution. Filter rollouts by success, or better, weight them by advantage so failures still teach something. First make sure both sources share the same action space, controller, and normalization. Hold out real rollout episodes as the eval set.

> [!NOTE]
> **Picture it.** Years of textbook practice, then a few weeks of on-the-job experience that you study most closely.

**Key points**

- Rollouts are on-policy: they show what the robot actually does, including its mistakes.
- Options: success-filtered BC, advantage-weighted regression / IQL, or a value-conditioned policy (RECAP-style).
- Watch for controller or firmware differences between the two sources: relabel or normalize per source.
- Tune the mixture ratio by ablation on the held-out real set.

> [!CAUTION]
> **Don't say:** Throwing everything into one pot with no weighting, or no check that the action spaces match.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q3"></a>

### Q3. Diffusion policy vs flow matching vs FAST tokens: when would you pick each?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** All three exist because good actions are often multimodal and plain regression averages the modes into a bad action. Diffusion denoises in many small steps (accurate, slow). Flow matching learns a straight-line path from noise to action, so 4-10 steps are enough; it's the default for fast dexterous control. FAST turns action chunks into a few discrete tokens so an LLM head can emit them; training is about 5× cheaper, decoding is slower.

> [!NOTE]
> **Picture it.** Three ways to draw a curve: sculpt it slowly from noise (diffusion), slide straight to it (flow), or spell it out in shorthand letters (tokens).

**Key points**

- **Diffusion Policy:** 100 training steps, ~10 DDIM steps at inference.
- **Flow matching** (pi0, GR00T, SmolVLA): 4 (GR00T) to 10 (pi0) Euler steps.
- **FAST:** normalize → DCT per dimension → quantize → BPE: a 50-step chunk becomes ~30-60 tokens instead of ~350.
- **Knowledge Insulation (pi0.5):** train the backbone on FAST tokens, keep a flow head for inference: 7.5× fewer training steps.

**Formula**

```text
flow: A^τ = τ·A + (1−τ)·ε,   loss ‖v_θ(A^τ, o, τ) − (ε − A)‖²
```

> [!CAUTION]
> **Don't say:** Treating diffusion and flow matching as the same thing, or not knowing FAST is a tokenizer, not a model.

**Follow-ups**

- *Why does 256-bin tokenization fail at high frequency?* → 7 tokens per step × 50 steps = 350 sequential tokens, and consecutive tokens are near-duplicates, so the learning signal is weak.

---

<a id="q6"></a>

### Q6. Your goal-conditioned policy may be ignoring the goal. What makes goal conditioning hard and how do you check?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** If the goal signal is a small part of the input, plain MSE training can win by predicting the average action across all goals, which is goal-blind. To check, corrupt or shuffle the goal at eval time. If success doesn't change, the policy isn't using it. Also check which cube actually went in the bin, not just whether one did.

> [!NOTE]
> **Picture it.** A waiter who brings the most popular dish no matter what you order. He's right often enough to look fine on average.

**Key points**

- Failure mode: learning E[a|s] (the goal-average) instead of π(a|s,g).
- Test: permute the one-hot goal (or instruction) and watch per-goal success.
- Fixes: stronger conditioning (FiLM), balance per-goal sampling, weight the goal signal.
- Larger chunks make it worse: the policy commits longer before rechecking the goal.

> [!CAUTION]
> **Don't say:** "Just concatenate the goal" with no awareness of averaging, or treating any cube in the bin as success.

---

<a id="q7"></a>

### Q7. Why does mixing web data into robot training help a robot policy? What's the modern version?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Fine-tuning a VLM only on robot episodes narrows its general knowledge. Keeping web image-text examples in every batch acts as a regularizer, so the model still knows what a "dog" or "on top of" means. RT-2 did this and roughly doubled generalization. Today it's a designed data mixture (pi0.5) plus protecting the backbone's gradients.

> [!NOTE]
> **Picture it.** A new hire who keeps reading the news while learning the job, so they don't forget how the wider world works.

**Key points**

- **RT-2:** ~2× generalization, ~3× emergent skills vs RT-1.
- **pi0.5 ablation:** removing web data hurts new-object generalization; removing other-robot data hurts everywhere.
- Pick ratios by removing one component at a time on a fixed held-out eval.
- Too much web data dilutes robot learning; it's a regularizer, not the goal.

> [!CAUTION]
> **Don't say:** "More data helps" with no mechanism, or treating it as one on/off switch.

---

<a id="q8"></a>

### Q8. A 7B VLA is at 60% on an insertion task. Design RL fine-tuning on the real robot. Why does naive RL fail?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Naive RL needs far too many real rollouts and its noisy gradients can wreck what SFT learned. Use the HIL-SERL recipe: off-policy SAC with half the batch from demos and interventions and half from online data, stable critics, a learned success classifier as reward, bounded end-effector actions over impedance control, and human corrections. Only update a small head or LoRA adapters on the 7B model.

> [!NOTE]
> **Picture it.** You don't retrain a surgeon from scratch. You coach the last 40% with supervised practice and guardrails.

**Key points**

- **HIL-SERL:** ~100% on contact-rich tasks in 1-2.5 h of robot time vs 49.7% for HG-DAgger; 1.8× faster cycles.
- Reward: binary classifier from ~200 positive / 1,000 negative frames.
- **RIPT-VLA:** leave-one-out advantage, PPO clip: 1-demo SFT from 4% to 97%.
- Safety: EE-space bounds, impedance control, force-spike stop, small exploration noise.

**Formula**

```text
RIPT advantage: A_i = r_i − mean_{j≠i}(r_j)
```

> [!CAUTION]
> **Don't say:** Vanilla PPO on the full model with a hand-written dense reward, and no safety bounds.

---

<a id="q9"></a>

### Q9. The brake light predicts braking better than the road does. What is causal confusion and how do you prevent it?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Behavior cloning learns correlations, not causes. A signal caused by the expert's decision (the brake light) predicts the action perfectly in training, so the policy keys off it and fails when it breaks. Fixes: drop out suspicious features or history, collect interventional (DAgger) data, and ablate inputs to see what the policy relies on.

> [!NOTE]
> **Picture it.** Learning that umbrellas cause rain because they always appear together.

**Key points**

- Different from covariate shift: that's wrong states; this is wrong features even in-distribution.
- More history can make it worse: more confounded signal to shortcut on.
- Same test as "does the VLA ignore language?": corrupt the input, see if behavior changes.

> [!CAUTION]
> **Don't say:** Confusing it with covariate shift, or only proposing more data.

---

<a id="q10"></a>

### Q10. Why use delta actions (a_t = s_{t+1} − s_t) instead of absolute targets, and why is the gripper different?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Deltas are centered near zero and don't depend on where the episode started, so they normalize well. A small error nudges the arm instead of teleporting it somewhere wrong. The gripper stays absolute because it's basically open or closed, and its state saturates on contact while the command still says "squeeze".

> [!NOTE]
> **Picture it.** Giving directions as "two steps left" rather than GPS coordinates: easier to learn, and a small mistake stays small.

**Key points**

- Rotation deltas compose with quaternions: q_rel = q_{t+1} ⊗ conj(q_t), never Euler subtraction.
- Training and inference must share the same reference frame, or you get silent drift.
- Delta from achieved state vs commanded state matters under contact or controller lag.

> [!CAUTION]
> **Don't say:** Treating the action space as a minor detail.

---

<a id="q11"></a>

### Q11. Budget: 500 more demos in your 3 environments, or 100 each in 5 new ones?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Five new environments, for a generalist policy. Success follows roughly a power law in the number of distinct environments and objects, and demos per environment saturate fast (around 50). The exception: if you only ever deploy in those 3 cells, check the saturation curve first; more in-distribution data may be right.

> [!NOTE]
> **Picture it.** Learning a language: 5 conversations with 5 different people beats 500 with the same friend.

**Key points**

- "Data Scaling Laws in IL": 4 people, one afternoon, 32 environments → ~90% in unseen scenes.
- **DROID:** 564 scenes beat OXE-trained policies by 17 points out-of-distribution.
- Measure it: plot success vs demos-per-environment and find the knee.

> [!CAUTION]
> **Don't say:** "More data is always better" with no evidence, or missing the fixed-cell exception.

---

<a id="q14"></a>

### Q14. When would you learn a world model instead of a policy directly?

**🔥🔥 Common** · Senior · Reported: Skild AI · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** When you want to plan, evaluate policies "in imagination", or use lots of action-free video. A world model predicts what happens next given an action, so one model can serve many tasks. The price is model error: a planner will exploit its mistakes, so you need short horizons, uncertainty penalties, or real checks.

> [!NOTE]
> **Picture it.** Learning how the world reacts (physics) versus memorizing one route. Physics transfers to new routes; a route doesn't.

**Key points**

- Good fit: sample-expensive tasks, planning, evaluation (e.g. Cosmos-style neural simulators).
- Policies are faster at run time: one forward pass, no planning.
- Model exploitation: the optimizer finds actions the model wrongly rates as great.

> [!CAUTION]
> **Don't say:** Saying world models are strictly better, without the model-bias cost.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q5"></a>

### Q5. OpenVLA-OFT went from 76.5% to 97.1% on LIBERO without changing the backbone. What changed?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** Three changes to how actions are produced: predict the whole chunk in one parallel pass instead of token by token, output continuous actions with an L1 loss instead of 256 bins, and chunking. The lesson: action representation and control-loop engineering moved success more than model size.

> [!NOTE]
> **Picture it.** Same brain, better hands: the upgrade was the output format, not the thinking.

**Key points**

- Parallel decoding alone: **26× throughput, 3× lower latency**.
- Dropping the pretrained init costs only ~5 points: the backbone matters less than the action head.
- Same pattern elsewhere: ACT chunking 1%→44%, FAST ~5× cheaper training.
- Senior move: audit the action head and inference pipeline before buying a bigger backbone.

> [!CAUTION]
> **Don't say:** Quoting the number without knowing what changed, or assuming a bigger backbone did it.

---

<a id="q12"></a>

### Q12. Design the post-training loop for a VLA on a new assembly task with only 50 demos.

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** 1) SFT with chunking (expect 30-70%). 2) Evaluate with enough trials for a real interval and build a failure taxonomy. 3a) Failures clustered in one state region → HG-DAgger there. 3b) Diffuse, contact-rich failures → RL fine-tuning (HIL-SERL). 4) Sim-vs-real check if you have a sim. 5) Deploy with logging so every episode becomes next round's data.

> [!NOTE]
> **Picture it.** A doctor doesn't order every test. The diagnosis (failure taxonomy) decides the treatment (DAgger vs RL vs more data).

**Key points**

- The type of data you collect next comes from the failure taxonomy, not a fixed plan.
- n=5 rollouts: one lucky episode swings the rate 20 points.
- DAgger for narrow, human-safe failure states; RL when success is easier to check than to demonstrate.

> [!CAUTION]
> **Don't say:** Stages with no data flowing between them, or jumping to RL without diagnosing.

---

## 60-second cheat sheet

1. BC: `O(eps*T^2)`; DAgger: `O(eps*T)`. DAgger fixes state-distribution mismatch only — not
   expert quality, multimodality, or hardware-rollout safety.
2. Chunking: ACT ablation 1% (k=1) -> 44% (k=100). Ensembling: `a_hat_t = sum_i exp(-m*i)*a_t^(i)
   / sum_i exp(-m*i)`. hw3's `eval.py` is fully open-loop per chunk, no ensembling — pedagogical.
3. Diffusion Policy: DDPM 100 / DDIM 10 steps, +46.9% over prior SOTA. Flow matching (pi0/GR00T/
   SmolVLA): straight-line target, 4-10 Euler steps, faster than diffusion.
4. FAST: quantile-normalize -> DCT -> quantize -> BPE -> ~30-60 tokens/chunk (~10x fewer than
   256-bin); ~5x cheaper training than diffusion pi0.
5. OpenVLA-OFT: parallel decoding + continuous L1 + chunking took LIBERO 76.5% -> 97.1%, 26x
   throughput — action representation moved the number more than backbone scale did.
6. VLA template: VLM backbone (2-3B) + action expert (100-300M, flow matching) on the VLM's KV
   cache; System-2 ~10 Hz semantic loop, System-1 50-200 Hz control loop.
7. Co-training/Knowledge Insulation: RT-2 web co-training gave ~2x generalization, 3x emergent
   skills; pi0.5 ablation: web -> OOD-object gen, cross-embodiment/multi-env -> everywhere; KI
   needs 7.5x fewer training steps than pi0.
8. RL post-training works: HIL-SERL ~100% on 13 tasks in 1-2.5 h vs 49.7% HG-DAgger; RIPT-VLA
   (`A_i = r_i - mean_{j!=i} r_j`) takes OpenVLA-OFT to 97.5% LIBERO, rescues 1-demo SFT 4% -> 97%.
9. Data scaling law: success ~ power law in #environments/#objects, not raw demo count; demos per
   environment saturate; diversity beats volume in one cell (DROID: +17 OOD points, 564 scenes).
10. Action-space design (hw3): delta actions (`a_t=s_{t+1}-s_t`) normalize better and bound
    compounding error vs absolute targets; gripper stays absolute (bimodal, no drift benefit).

---

## Sources

- pi0/openpi: https://huggingface.co/blog/pi0 ; FAST: https://arxiv.org/abs/2501.09747 ; pi0.5:
  https://arxiv.org/abs/2504.16054 ; Knowledge Insulation: https://www.pi.website/research/knowledge_insulation ;
  pi*0.6/RECAP: https://arxiv.org/abs/2511.14759
- OpenVLA: https://openvla.github.io/ , https://arxiv.org/abs/2406.09246 ; OpenVLA-OFT:
  https://openvla-oft.github.io/ , https://arxiv.org/abs/2502.19645
- RT-1: https://arxiv.org/abs/2212.06817 ; RT-2: https://arxiv.org/abs/2307.15818 ; Open
  X-Embodiment: https://arxiv.org/abs/2310.08864
- GR00T N1: https://arxiv.org/abs/2503.14734 ; repo: https://github.com/NVIDIA/Isaac-GR00T
- Figure Helix: https://www.figure.ai/news/helix ; SmolVLA: https://huggingface.co/blog/smolvla
- ACT/ALOHA: https://arxiv.org/abs/2304.13705 ; Diffusion Policy: https://arxiv.org/abs/2303.04137
- RLPD: https://arxiv.org/abs/2302.02948 ; HIL-SERL: https://arxiv.org/abs/2410.21845 ; iRe-VLA:
  https://arxiv.org/abs/2501.16664 ; RIPT-VLA: https://arxiv.org/abs/2505.17016 ; RLinf-VLA/RL4VLA:
  https://arxiv.org/abs/2510.06710
- DROID: https://arxiv.org/abs/2403.12945 ; Data Scaling Laws in IL: https://arxiv.org/abs/2410.18647
- LIBERO: https://arxiv.org/abs/2306.03310 ; SimplerEnv: https://arxiv.org/abs/2405.05941
- Causal Confusion in Imitation Learning: https://arxiv.org/pdf/1905.11979
- Ross & Bagnell / DAgger cost bounds: research note 02 (Ross & Bagnell 2010/2011)
- VLA data survey (LIBERO-PRO, coreset, language-ignoring): https://labelstud.io/blog/vla-robot-data-problem/
- hw3 code (this repo): `imitation_learning/scripts/record_teleop_demos.py`,
  `scripts/compute_actions.py`, `scripts/dagger_eval.py`, `scripts/train.py`, `scripts/eval.py`,
  `hw3/dataset.py`, `hw3/model.py`, `hw3/eval_utils.py`, `hw3/sim_env.py`, `README.md`

**Unverified claims used above:** applying the diversity-over-volume data-scaling law specifically
to Agile Robots' precision-assembly cells (Question 11) is an extrapolation from general-purpose
manipulation results, not an Agile-Robots-specific finding, flagged as such in that answer. All
other numeric claims trace to the sources above and to
`research_notes/03_vla_and_robot_foundation_models.md` and `research_notes/repo_hw3_imitation_learning.md`.
