# Imitation Learning and Vision-Language-Action Models

Interviewers in this area probe three things at once: whether you can derive the failure mode of
behaviour cloning from first principles (covariate shift, the O(eps T^2) bound, what DAgger fixes
and what it doesn't), whether you can place an architecture choice (action chunking, diffusion vs
flow matching vs discrete tokens, VLM backbone + action expert) on the cost/latency/generalization
curve with real numbers, and whether you can reason across pipeline stages — how a decision at
collection (chunk size, delta-action convention, which demonstrations you keep) shows up stages
later as a success-rate number or a specific evaluation failure. Expect at least one question
anchored in a codebase you've actually touched (here, ETH hw3's SO-100 pipeline) to test whether
your fluency is genuine or memorized, and pressure on "what actually moves the number" over
architecture trivia — citing an ablation (OpenVLA-OFT's 76.5% -> 97.1%, ACT's 1% -> 44% chunking
result) beats naming a model.

---

### Question 1

**Question:** "Behavior cloning compounds errors at test time — walk me through why, give me the
bound, and tell me exactly what DAgger fixes and what it doesn't."

**What is being probed:** whether covariate shift is understood mathematically, not just as a
buzzword, and whether the candidate knows DAgger's real limitations (a common follow-up trap).

**Strong answer:** BC minimizes a supervised loss on expert state-action pairs,
`min_theta E_{(s,a)~D}[-log pi_theta(a|s)]` (L2/L1 for continuous actions), over the *expert's*
state distribution `d_pi*`. At test time the policy's own small per-step error `eps` pushes it into
states the expert never visited, where it errs more, pushing it further off-manifold — a positive
feedback loop. Ross & Bagnell (2010) bound BC's cost at `O(eps*T^2)` over horizon `T`: an error at
step `t` can compound over the remaining `T-t` steps, integrated across `T` steps gives a quadratic
term. DAgger breaks the loop by training on the policy's own visited states: roll out
`pi_i = beta_i*pi* + (1-beta_i)*pi_hat_i`, query the expert for the correct action at every visited
state, aggregate `D <- D U {(s,pi*(s))}`, retrain — cost drops to `O(eps*T)`. It fixes state-
distribution mismatch specifically. It does not fix a suboptimal/inconsistent expert (it just
imitates that expert more faithfully everywhere), multimodal demonstrations (one visited state, one
relabeled action, still assumes unimodality), the cost of an on-call expert, or safety — you're
deliberately rolling out an under-trained policy on hardware. Production teams use HG-DAgger (Kelly
et al. 2019) instead: a human intervenes only when the policy is about to fail, not on every
visited state — exactly what `hw3/scripts/dagger_eval.py` implements (`human_control` toggle, only
takeover steps recorded, merged back via `compute_actions.py`), trading full coverage for safety.

**Follow-ups:**
- "Why is HG-DAgger's data biased?" -> skewed toward recovery behaviour from wherever the human
  intervened, not a uniform sample of the visited distribution.
- "Cold start, no hardware yet?" -> broader initial teleop coverage, cheap-to-query scripted/sim
  experts, or more demos + augmentation before DAgger is viable.

**Red flags:** describing DAgger as "just collecting more data"; not being able to state the
O(eps*T) vs O(eps*T^2) bound or explain qualitatively why T^2 arises; claiming DAgger "solves"
imitation learning with no caveats about safety or multimodality.

**Teach yourself:** `eps` = per-step action-mismatch probability vs the expert. BC cost <=
`O(eps*T^2)` (drift compounds); DAgger cost <= `O(eps*T)` (on-policy relabeling removes the
mismatch by construction).

**Difficulty:** senior.

---

### Question 2

**Question:** "hw3 uses a chunk size of 16 at 10 Hz and evaluates open-loop, re-planning every 16
steps with no temporal ensembling. Explain what action chunking buys you, what it costs you, and
whether hw3's evaluation setup is realistic for a production deployment."

**What is being probed:** whether the candidate can connect a specific repo detail
(`SO100ChunkDataset`, `eval.py`'s "push all H actions, pop one, re-plan when empty") to the general
chunking/temporal-ensembling literature, and reason about the reactivity trade-off with numbers.

**Strong answer:** Chunking predicts `a_{t:t+k}` from a single observation `o_t` instead of one
action at a time. Two benefits: it shrinks the *effective* decision horizon by a factor of k,
directly attacking the O(eps*T^2) compounding bound (fewer independent decision points, fewer
chances to drift), and it lets the policy represent non-Markovian, temporally extended behaviour
(a human pause mid-demo) that a single-step Markov policy can't. ACT's ablation is the number to
cite: 1% (k=1) to 44% (k=100) in sim, everything else held fixed. The cost is reactivity: hw3's
`eval.py` pushes all `H=16` actions into a queue and executes them fully open-loop before
re-planning — 1.6 s at 10 Hz where the policy is blind to the obstacle's actual position under the
adversarial distribution once the chunk has started. Production systems (ACT, pi0) instead use
*temporal ensembling*: re-query every step, keep a window of overlapping chunk predictions for the
same timestep, blend with `a_hat_t = sum_i w_i a_t^(i) / sum_i w_i`, `w_i = exp(-m*i)` — restoring
per-step reactivity while keeping chunking's stability. hw3's setup is a reasonable *pedagogical*
simplification (isolates the effect of chunk size cleanly) but not representative of a deployed
system: with the adversarial obstacle shifting +-8 cm, a mid-chunk shift the policy hasn't seen
since its last observation is exactly the failure mode DAgger's takeover data patches, and larger
`H` makes that patch less effective because the policy commits further before it can react. The
right lever in hw3 is `--chunk-size`: smaller chunks trade compounding-error protection for
reactivity to the adversarial wall.

**Follow-ups:**
- "Chunk size for DAgger collection vs deployment?" -> checkpoint fixes it, but expect DAgger
  takeover episodes to be shorter and more frequent than autonomous rollouts.
- "Add temporal ensembling to hw3's eval loop?" -> buffer of chunk predictions per absolute
  timestep, infer every step, weight and average — costs k x more forward passes.

**Red flags:** describing chunking only as "predicting multiple actions" without the horizon/
compounding-error argument; not knowing there's a reactivity cost at all; treating hw3's open-loop
eval as if it were how real systems are deployed.

**Teach yourself:** `a_{t:t+k} = pi_theta(o_t)`; execute `h<=k`, replan. Ensembling:
`a_hat_t = sum_i w_i a_t^(i) / sum_i w_i`, `w_i = exp(-m*i)`. Typical K: OFT 8 (LIBERO)/25 (ALOHA);
pi0 50 steps at 50 Hz.

**Difficulty:** senior.

---

### Question 3

**Question:** "Compare diffusion policies, flow-matching action experts, and FAST-style discrete
tokens. When would you actually pick each for a new robot program?"

**What is being probed:** depth beyond name-dropping — understanding the training/inference
mechanics of each and being able to make a defensible engineering trade-off.

**Strong answer:** All three solve the same problem — the action distribution given an observation
is multimodal, and plain MSE regression averages across modes into a useless "average" action —
at different costs. Diffusion Policy trains a denoiser `eps_theta(o,A^k,k)` with DDPM loss
`||eps - eps_theta(o, A^0+eps_k, k)||^2`, samples by iterative denoising; 100 training steps but
only 10-step DDIM at inference (~95% of full performance). Flow matching (pi0, GR00T, SmolVLA)
trains a velocity field `v_theta(A^tau,o,tau)` to match `u = eps-A` along a straight interpolation
`A^tau = tau*A + (1-tau)*eps`, then integrates an ODE with as few as 4 (GR00T) to 10 (pi0) Euler
steps — fewer steps than diffusion because the target is a straight-line field, not a curved score
— making it the default for high-frequency dexterous control where you need multimodality and low
latency. FAST takes the opposite bet: quantile-normalize, DCT per action dimension, quantize, BPE
— compressing a 50-step chunk to ~30-60 tokens (vs ~350 for naive binning) — decoded
autoregressively through the VLM's existing LLM head. Pick FAST to reuse LLM infra and get ~5x
cheaper pretraining (pi0-FAST vs diffusion pi0), or for a single tokenizer that generalizes
zero-shot (FAST+, 1M sequences); you pay with slower autoregressive decoding. Knowledge Insulation
is the 2025-2026 hybrid: train the backbone on FAST tokens (representation-friendly) while
stopping the flow expert's gradients from corrupting it, deploy only the continuous head at
inference — 7.5x fewer training steps than pi0 for comparable or better performance.

**Follow-ups:**
- "Why does 256-bin discretization fail at high frequency?" -> 7 tokens/timestep, autoregressive,
  350 sequential tokens for a 50-step chunk; consecutive binned tokens are near-duplicates, weak
  learning signal.
- "Why fewer integration steps for flow vs diffusion?" -> straight-line target field is smoother
  than the diffusion score, so a coarse Euler solver tracks it well.

**Red flags:** conflating diffusion and flow matching as "the same thing"; not knowing FAST is a
tokenizer, not a model; claiming discrete tokens are strictly worse without acknowledging the
5x training-cost and infra-reuse argument.

**Teach yourself:** Flow matching: `A^tau=tau*A+(1-tau)*eps`, loss `||v_theta(A^tau,o,tau)-u||^2`,
`u=eps-A`; inference `A^{tau+delta}=A^tau+delta*v_theta`. FAST: quantile-normalize -> per-dim DCT
-> quantize -> BPE -> ~30-60 tokens/chunk.

**Difficulty:** senior.

---

### Question 4

**Question:** "Draw me the architecture of a pi0- or GR00T-style VLA. Where do the parameters live
and why is it split that way?"

**What is being probed:** systems-level understanding of the now-standard VLA template, including
*why* the split exists (not just that it does).

**Strong answer:** The converged recipe is a pretrained VLM backbone (PaliGemma 3B for pi0,
Eagle/Cosmos ~2B for GR00T, Llama-2 7B for OpenVLA) doing perception and language grounding, plus a
small, separate action expert — 100-300M params, typically a flow-matching or diffusion head —
attending to the VLM's KV cache ("mixture of transformers") and emitting an 8-50-step action chunk.
Two clocks run at different rates: a slow "System 2" semantic loop (VLM, ~7-10 Hz: GR00T's VLM ~10
Hz, Helix's S2 7-9 Hz) and a fast "System 1" control loop (DiT/expert, 50-200 Hz: GR00T's DiT 120
Hz with K=4 denoising steps, Helix's S1 200 Hz). Two reasons for the split. First, latency: a 2-7B
VLM forward pass can't run at control rate, so "what should I be doing" (slow, semantic) is
decoupled from "execute this now" (fast, low-level), and the fast loop consumes the latest
proprioception against a stale-but-recent semantic latent. Second, training dynamics: gradients
from the action expert corrupt the VLM's representations if unconstrained — pi0.5's Knowledge
Insulation stops those gradients, trains the backbone on discrete FAST tokens, and reserves the
continuous expert as an inference-only add-on, needing 7.5x fewer training steps for the same or
better outcome. Embodiment-specific projectors (MLP encoders/decoders per robot's state/action
dimensionality) sit at the boundary so the shared backbone stays embodiment-agnostic. This is why a
VLA reasons and acts simultaneously: "which cup is dirty" doesn't need to run at 50 Hz, but the
wrist correction that avoids the counter does.

**Follow-ups:**
- "S2 lags one control cycle?" -> S1 keeps executing the last latent with fresh proprioception; a
  watchdog on latent age plus async inference hides 100-500 ms of VLM latency.
- "Why not run the whole model at control rate?" -> a model small enough for 50-200 Hz loses most
  of the semantic/language grounding that gives VLAs their generalization edge.

**Red flags:** describing a VLA as "just a bigger BC policy"; not knowing why the action expert is
kept separate from the backbone; unable to name the two different operating frequencies.

**Teach yourself:** VLA = VLM backbone (2-3B) + action expert (100-300M, flow/diffusion) reading the
VLM's KV cache, emitting an 8-50-step chunk. System-2 (semantic, ~10 Hz) / System-1 (control,
50-200 Hz) split.

**Difficulty:** senior/staff.

---

### Question 5

**Question:** "OpenVLA-OFT jumped from 76.5% to 97.1% on the LIBERO 4-suite average without
changing the backbone at all. What actually changed, and why does each change matter?"

**What is being probed:** whether the candidate can dissect an ablation into its component causes
rather than citing the headline number, and whether "action representation > model scale" is
understood as a general principle.

**Strong answer:** Three changes, stacked. First, parallel decoding: standard OpenVLA generates
actions autoregressively, one binned token per action dimension per timestep; bidirectional
attention over empty "action" embedding slots instead predicts the whole chunk in one forward
pass, giving 26x throughput and 3x lower latency alone. Second, continuous actions with an L1 loss
replace 256-bin-per-dimension discretization: binning is lossy and gives weak training signal
because consecutive binned tokens in a smooth trajectory are near-duplicates. Third, action
chunking (K=8 LIBERO, K=25 ALOHA) attacks the same compounding-error problem as in Question 2. An
ablation shows dropping the OpenVLA pretrained init costs only ~5 points — the backbone matters,
but far less than the action-representation changes; 76.5% to ~92% comes from decoding+chunking+
continuous-loss, the last points from pretraining and FiLM conditioning (OFT+). The general lesson
— the answer to "what actually improves success rate" across this literature — is that action
representation and control-loop engineering have moved success rates more than backbone scale has
(ACT's 1%->44% chunking result, this 76.5%->97.1% result, FAST's 5x-cheaper-training result). A
senior engineer audits the action head and inference pipeline before reaching for a bigger backbone.

**Follow-ups:**
- "Why does 26x throughput matter beyond speed?" -> it's what makes 25-50 Hz bimanual control on
  ALOHA feasible; slow action generation caps max control frequency regardless of chunk size.
- "Transfers to hw3's MLP policy?" -> chunking/continuous regression already apply; parallel-vs-
  autoregressive is moot since hw3 has no discrete tokenization.

**Red flags:** citing the 76.5% -> 97.1% number without being able to name what changed; assuming
the gain came from a bigger or better backbone; not connecting this to the general
"representation > scale" pattern the interviewer is fishing for.

**Teach yourself:** OpenVLA-OFT = parallel bidirectional decoding + continuous L1 regression +
chunking (K=8/25) + optional FiLM conditioning. Net: 97.1% vs 76.5% LIBERO, 26x throughput, 3x
lower latency; pretrained-init ablation costs ~5 points.

**Difficulty:** staff.

---

### Question 6

**Question:** "hw3's multicube exercise adds a goal one-hot and bin position to the state, and the
policy has to map the *same* observation prefix to different actions depending on the goal. What
makes goal-conditioned imitation learning hard, and how would you diagnose a policy that's ignoring
the goal signal?"

**What is being probed:** hands-on understanding of goal/language conditioning, negative transfer,
and a concrete diagnostic method — anchored directly in `SO100MulticubeSimEnv` / `MultiTaskPolicy`.

**Strong answer:** In hw3's multicube env, three cubes sit in fixed slots and the bin slot is
randomized; the state includes a 3-dim one-hot goal and the bin position, and `MultiTaskPolicy`
must map an identical observation prefix to different action chunks depending purely on that
one-hot. Hard for two reasons. First, if the goal is a small fraction of the input dimensionality,
a policy trained with plain MSE can find a lower-loss solution that mostly ignores it and predicts
close to the *average* action across goals — negative transfer via mode-averaging, structurally the
same failure as unimodal-loss heads averaging multimodal demonstrations. Second, correctness-vs-
loss mismatch: a policy that predicts the population-average trajectory when the goal token is
noisy can still get a good MSE while being functionally goal-blind at critical decision points
(right after grasp). To diagnose: corrupt or permute the goal one-hot at eval time and see whether
success rate changes — if it doesn't, the policy learned a goal-independent policy that got lucky
on averaging, the same check Label-Studio's VLA survey recommends for testing whether a model
attends to language at all. Concretely for hw3: run `eval.py --multicube --goal-cube red/green/blue`
on the same seeds and compare per-goal success and, more diagnostically, which cube actually ends
up in the bin (`check_wrong_cube_in_bin`) — a policy that puts the wrong cube in the bin at a high
rate while reporting "success" is goal-blind and the aggregate metric hides it. Fixes: up-weight or
repeat the goal signal, condition earlier layers more strongly (FiLM-style), and balance the
per-goal sampling ratio so no goal dominates the loss.

**Follow-ups:**
- "Why does larger chunk size worsen goal-conditioning?" -> commits further before the next
  goal-related observation is consulted, so a wrong decision compounds over more steps.
- "'Red' is 3x more common than 'blue' in demos?" -> resample per-goal or add a per-goal loss
  weight; otherwise the policy overfits the majority goal and blue transfers worse.

**Red flags:** treating goal conditioning as "just concatenate the goal to the input" with no
awareness of the averaging failure mode; not proposing a concrete corruption/ablation diagnostic;
confusing "success rate" (cube ends up in *a* bin) with "correct goal achieved" (the *right* cube).

**Teach yourself:** Goal-conditioned BC: `pi_theta(a|s,g)`; failure mode is learning `E[a|s]`
(goal-marginal average) when `g` is weak/under-weighted. Diagnostic: corrupt/permute `g` at eval
and check per-goal, not just aggregate, correctness.

**Difficulty:** senior.

---

### Question 7

**Question:** "RT-2's co-fine-tuning on web VQA data gave roughly 2x generalization and 3x
emergent-skill improvement over RT-1. Why does mixing in non-robot data help a *robot* policy, and
what's the modern equivalent of this trick?"

**What is being probed:** understanding of why co-training works mechanistically, and awareness
that the technique has evolved (Knowledge Insulation, pi0.5's data mixture) rather than staying
static.

**Strong answer:** A VLM's language and visual-semantic representations are built from web-scale
data; naive fine-tuning purely on ~100k robot episodes tends to overwrite or "catastrophically
narrow" those representations toward the robot task's distribution — better at demo-vocabulary
pick-and-place, worse at general grounding ("dog" -> the actual dog in frame; "on" vs "near"). RT-2
kept web VQA examples *in the fine-tuning batch itself* rather than a separate robot-only phase:
~2x generalization on average, ~3x on emergent skills, 90% vs 77% on Language-Table. The mechanism
is regularization toward the pretraining manifold — every gradient step still sees examples
requiring the general representation, so it can't collapse onto robot-specific shortcuts. The
modern equivalent is richer but the same idea: pi0.5's mixture combines web VLM data, other-robot
cross-embodiment data, multi-environment static-robot data, verbal instructions and subtask labels;
their ablation is the number worth citing — removing web data hurts OOD-*object* generalization
most, removing cross-embodiment/multi-environment robot data hurts *everywhere* — the components
are compensatory, each protecting a different axis. Knowledge Insulation adds a training-dynamics
fix on top: keep the co-training benefit but stop the action-expert's gradients from corrupting the
backbone, needing 7.5x fewer training steps than pi0 for equal-or-better performance. The modern
answer isn't "add web data" as one lever — it's designing a compensatory mixture and protecting the
backbone's gradients, a systems decision, not a collection one.

**Follow-ups:**
- "How to decide the mixture ratio?" -> ablate by removing one component at a time on a fixed
  held-out eval (pi0.5's method), start from published ratios (pi0's OXE ~9.1%) as a prior.
- "Risk of too much web data?" -> dilutes robot-specific learning and slows convergence if
  over-weighted; it's a regularizer, not the primary objective.

**Red flags:** describing co-training as simply "more data helps"; not being able to name which
specific generalization axis each mixture component protects; unaware that this is now a
compensatory *mixture design* problem rather than a single on/off lever.

**Teach yourself:** Co-fine-tuning keeps source-domain (web) examples in every training batch
alongside target-domain (robot) examples, regularizing toward general representations. pi0.5
ablation: web -> OOD-object generalization; cross-embodiment/multi-env -> generalization broadly.

**Difficulty:** senior.

---

### Question 8

**Question:** "You've SFT'd a 7B VLA to 60% success on a contact-rich insertion task. The team
wants to close the gap with RL post-training on the real robot. Design the loop, and tell me why
naive RL on a 7B model usually fails."

**What is being probed:** practical RL-post-training knowledge (HIL-SERL, RIPT-VLA, RLPD
ingredients) and understanding of *why* RL is unstable on large pretrained policies specifically.

**Strong answer:** Naive on-policy RL on a full 7B VLA fails for two compounding reasons: sample
inefficiency (RL needs orders of magnitude more interaction than SFT, and rollouts cost wall-clock
time and wear), and catastrophic forgetting (unconstrained gradients from a sparse reward can
destroy the representations behind the 60% SFT baseline). Following HIL-SERL: RLPD-style SAC
(`J = E[Q(s,a) - alpha*log pi(a|s)]`) with symmetric 50/50 sampling from an offline buffer (demos +
interventions) and an online buffer, keeping demo signal dense without separate pretraining;
LayerNorm critics plus an ensemble for off-policy stability; a learned binary reward classifier
(~200 positive/1000 negative frames) rather than hand-shaped reward, since insertion success is
easy to label but hard to shape analytically; bounded EE-space actions with impedance control.
Human interventions go into *both* buffers, so corrections shape the value function rather than
being imitated verbatim. HIL-SERL reports ~100% success on contact-rich tasks in 1-2.5 h of
on-robot training vs 49.7% for HG-DAgger, 1.8x faster cycle time — the target number to cite. For
the VLA-specific stability problem — updating 7B without destroying it — either restrict RL to a
small action head/LoRA (iRe-VLA alternates online RL of the head with periodic SFT) or use a
sparse-reward leave-one-out estimator like RIPT-VLA: `A_i = r_i - mean_{j!=i}(r_j)`, drop
zero-advantage contexts, PPO-clip — took OpenVLA-OFT to 97.5% LIBERO and a 1-demo SFT model from
4% to 97% in 15 iterations. RL4VLA: PPO beats GRPO/DPO for VLAs.

**Follow-ups:**
- "Reward classifier without a simulator?" -> label a few hundred positive/negative frames from
  real/teleop rollouts, retrain periodically as failure modes shift.
- "Safety guardrails for real-hardware RL?" -> EE-space bounds, impedance control, force-spike
  hard-stop, small exploration noise near the SFT policy.

**Red flags:** proposing vanilla PPO on the full model with a hand-written dense reward; not
mentioning safety bounds for real-hardware RL; being unaware that RL post-training is now a
standard, working step (treating it as speculative) rather than citing the HIL-SERL/RIPT-VLA
results.

**Teach yourself:** SAC: `J = E[r + alpha*H(pi)]`. HIL-SERL: 50/50 offline/online sampling,
LayerNorm critics, ensembles, reward classifier, EE-bounded actions. RIPT-VLA advantage:
`A_i = r_i - mean_{j!=i}(r_j)`; drop zero-advantage groups; PPO clip.

**Difficulty:** staff.

---

### Question 9

**Question:** "A demonstrator's brake light predicts braking better than the road ahead does — the
policy learns to key off the brake light instead of the actual driving-relevant cues. How does this
happen in imitation learning, and how do you prevent it?"

**What is being probed:** understanding of causal confusion in IL (Causal Confusion in Imitation
Learning, de Haan et al. 2019) beyond the standard covariate-shift story — a different, subtler
failure mode interviewers use to check depth.

**Strong answer:** Plain BC is purely correlational: it fits `p(a|s)` with no notion of which parts
of `s` causally determine `a` versus which are merely correlated because both are downstream of the
expert's decision. The brake light is the classic case: the expert's decision to brake causes both
the light and the braking action, so in training data the light is a near-perfect, low-noise
predictor of the action — better than the causally relevant obstacle. A policy trained with more
state can shortcut on this confound, then fail catastrophically exactly where confound and true
cause diverge (the light is broken; in a robotic analogue, a state variable informative only
because it's derived from the expert's own prior action). De Haan et al. show that *more history*
often makes this worse, since it hands the model more confounded signal to shortcut on. Fixes:
history/feature dropout (mask information the policy shouldn't causally depend on); DAgger-style
interventional data, since querying the expert at states the policy actually visits breaks the
artificial correlation; targeted feature ablation before training; auditing what the model attends
to rather than trusting a high training-set fit. In a VLA context this maps onto "why VLAs ignore
language" — a visual shortcut can correlate with the correct action without language being
causally used, why Label Studio's audit (corrupt the instruction, check if output changes) is a
causal-confusion test in disguise.

**Follow-ups:**
- "Different from covariate shift?" -> covariate shift is distribution mismatch (right features,
  wrong test-time states); causal confusion is feature selection (wrong features, even in-dist).
- "Test hw3's `ObstaclePolicy` for it?" -> zero `state_obstacle` at eval; if success rate doesn't
  collapse, the policy may key off a spuriously correlated feature instead.

**Red flags:** conflating causal confusion with covariate shift; no concrete mitigation beyond
"collect more data"; not recognizing the analogy to VLA language-grounding failures.

**Teach yourself:** BC fits `p(a|s)` correlationally; features that are *effects* of the expert's
decision (not causes) can be spuriously predictive in-distribution, catastrophic OOD. Mitigations:
history/feature dropout, interventional (DAgger) data, feature-ablation audits.

**Difficulty:** senior.

---

### Question 10

**Question:** "hw3 derives actions offline as `a_t = s_{t+1} - s_t` (with a relative-rotation
variant for `ee_full`) rather than using the raw absolute commanded action. Why design the action
space this way, and what breaks if you get it wrong?"

**What is being probed:** whether the candidate understands action-space design as a first-order
engineering decision (not an afterthought), grounded in the exact hw3 code path.

**Strong answer:** hw3's `compute_actions.py` computes delta actions from consecutive *achieved*
states rather than logging the raw commanded signal, for `ee`/`ee_full` (`dpos = p_{t+1}-p_t`,
rotation `q_rel = q_{t+1} (x) conj(q_t)` converted to Euler) and `joints` (raw joint delta). Three
reasons this matters. First, normalization: a delta-action distribution is naturally zero-centered
and roughly unimodal per dimension, which plays well with `Normalizer`'s mean/std standardization
and an MSE objective — absolute positions have a much wider, task-position-dependent range that's
harder to normalize consistently across episodes with different start poses. Second, compounding-
error robustness: a small delta prediction perturbs the trajectory by a bounded amount rather than
teleporting the end-effector to a wrong absolute location, directly reducing the practical impact
of `eps` in the O(eps*T^2) bound from Question 1. Third, a subtle bug class: `apply_action` in
`hw3/eval_utils.py` applies deltas to the *command* (`mocap_pos += d`), not the achieved state — if
training-time delta computation and eval-time application don't share a reference frame, you get
silent drift that shows up only as a lower success rate, not a crash. The repo documents exactly
this kind of gotcha: raw teleop resets shift only the lower obstacle wall while eval-time
randomization shifts both walls together, immaterial at 1 cm std but the general shape of bugs
action-space/randomization mismatches produce. This is also why hw3 keeps `action_gripper`
*absolute* rather than delta: mixing it into the delta convention would let the gripper target
drift with accumulated normalization error instead of tracking a clean open/close signal.

**Follow-ups:**
- "Why is the gripper action absolute?" -> naturally bimodal (open/closed); an absolute target
  avoids drift across a long episode and is easier to imitate than deltas toward a binary goal.
- "Deltas from commanded vs achieved states?" -> under tracking error (contact, controller lag)
  the recorded action wouldn't reflect physical reality, mismatching inference-time observations.

**Red flags:** treating action-space choice as a minor implementation detail; not recognizing that
absolute vs delta interacts with normalization and compounding error; missing why the gripper is a
deliberate exception to the delta convention.

**Teach yourself:** `a_t = s_{t+1}-s_t` (achieved-state difference), applied at inference as
`command_{t+1} = command_t + a_hat_t` — training and inference must share the reference frame.
Rotation deltas compose via `q_rel = q_{t+1}*conj(q_t)`, not Euler subtraction.

**Difficulty:** senior (junior candidates often haven't thought about action-space design at all).

---

### Question 11

**Question:** "You have a fixed budget: either collect 500 more demonstrations in your existing 3
environments, or collect 100 demonstrations each in 5 new environments. Which do you pick, and
what's your evidence?"

**What is being probed:** the "diversity beats volume" data-scaling finding and whether the
candidate can reason about a collection-budget trade-off with a cited empirical result rather than
intuition alone — this is the "what actually improves success rate" question in disguise.

**Strong answer:** Take the 5-new-environments option; the evidence is the empirical data-scaling
law from "Data Scaling Laws in Imitation Learning" (>40k demos, >15k rollouts): success rate
follows a rough power law in the *number of environments and objects*, not raw demo count, and
demos *per* environment saturate quickly — the 500th demo in an already-seen environment is worth
far less than the first demo in a new one. 4 collectors working one afternoon across diverse
settings got ~90% success in unseen environments/objects, a result you can't get by piling more
demos into existing cells. Corroborated elsewhere: DROID's 564 scenes beat OXE-trained policies by
17 points OOD; pi0.5 needed only ~100 distinct training environments to approach a policy trained
directly in the test home. Concretely: if the existing 3 environments are near their per-
environment saturation point (check a learning curve — success vs demos/environment, look for the
knee, commonly cited around 500-1,000 demos/task), the 500-in-3 option is nearly wasted spend,
while 100-in-5 buys coverage on the axis the power law says matters. Caveat: if the deployment
target is *only* those 3 environments (a fixed cell, not a generalist policy), the calculus flips —
in-distribution volume is the right lever. The real answer is conditional: generalist deployment
favors diversity by the power law; fixed-cell deployment needs the saturation curve checked first.

**Follow-ups:**
- "Measure the saturation point?" -> plot success vs demos/environment on held-out eval; find
  where marginal slope drops near zero.
- "Does this generalize to a fixed Agile Robots-style assembly cell?" -> unverified for Agile
  Robots specifically; the general pattern (diversity within the cell beats repeat count past the
  knee) should transfer but needs validating with the team's own learning curves.

**Red flags:** picking "more demos, more data is always better" without citing evidence; not being
able to state the power-law finding or a concrete number (DROID's 17-point OOD gap, the ~90%
one-afternoon result); failing to note the fixed-cell exception.

**Teach yourself:** Success ~ power law in number of environments/objects; demos per environment
saturate after tens-to-low-hundreds. For generalist policies, spend budget on scene/object/lighting
diversity and cross-site collection over repeat volume in one cell.

**Difficulty:** staff.

---

### Question 12

**Question:** "Design the post-training loop for a VLA that will be fine-tuned on a new precision-
assembly task with only 50 initial demonstrations. Walk me through the stages, and tell me what data
each stage produces for the next."

**What is being probed:** end-to-end systems thinking across the whole data-to-model pipeline —
the core competency the JD calls out — using the concrete building blocks covered above rather than
abstract description.

**Strong answer:** Stage 1, seed SFT: 50 teleop demos is in the same ballpark as ACT's per-task
demo count (50/task) and Gemini On-Device's fine-tuning regime (50-100), so a first SFT pass on a
pretrained VLA (frozen or LoRA'd backbone, action head fine-tuned) with chunking and continuous
regression is the right start — expect 30-70% success, not production-ready. Stage 2, evaluate and
characterize failures: run enough seeded episodes for a Wilson CI (at n=20, 16/20 is only a 58-92%
CI; need ~50+ for a tight enough interval to compare checkpoints), and build a failure taxonomy,
not just a scalar — this decides whether the next stage is more data, DAgger, or RL. Stage 3a, if
failures cluster near a specific state region (approach-to-contact): run HG-DAgger exactly like
`hw3/scripts/dagger_eval.py` — policy drives, human intervenes at the failure region, only takeover
segments recorded and merged via `compute_actions.py`-style aggregation, retrain. Stage 3b, if
failures are diffuse or contact-rich (assembly insertion): move to RL post-training per Question 8
— HIL-SERL-style RLPD with a learned reward classifier and EE-bounded actions, since success/
failure is easy to label from images but hard to shape analytically. Both feed the same loop: more
data -> retrain -> re-evaluate. Stage 4, before deployment: sim-to-real correlation check if a
simulator exists (SimplerEnv-style paired rollouts, rank correlation via MMRV/Pearson) so future
iterations can be partially validated in sim; otherwise rely on the Stage 2 real-hardware suite as
the gate. Stage 5, deploy with monitoring: log every production episode back into the training
schema, closing the loop so autonomous rollouts become the next round's DAgger/RL data. The key
systems point: the *type* of data collected next (more demos vs takeover vs RL rollouts) is chosen
from the Stage 2 failure taxonomy, not decided up front — collecting more of the same data for a
distribution-shift failure wastes budget, and running RL for a simple coverage gap wastes
engineering time a data-diversity fix would have solved more cheaply.

**Follow-ups:**
- "DAgger vs RL budget split?" -> DAgger for narrow, identifiable failure states a human can
  safely intervene on; RL for continuous failure regions or where success is easier to verify than
  to demonstrate precisely.
- "Skip Stage 2's CI, eyeball 5 rollouts?" -> at n=5 one lucky/unlucky episode swings the observed
  rate by 20 points — can't tell a real regression from noise.

**Red flags:** listing pipeline stages with no data flow between them; jumping straight to "add RL"
without a failure taxonomy; ignoring statistical uncertainty in the evaluation numbers; no mention
of feeding production data back into collection.

**Teach yourself:** Loop: collect -> derive actions/schema -> curate -> train (SFT, then DAgger or
RL based on a failure taxonomy) -> evaluate (sim + real gate with CIs) -> deploy with production
logging -> feed back into collection. Stage-3 choice is set by *what kind* of failure Stage 2
reveals, not fixed in advance.

**Difficulty:** staff.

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
- hw3 code (this repo): `hw3_imitation_learning/scripts/record_teleop_demos.py`,
  `scripts/compute_actions.py`, `scripts/dagger_eval.py`, `scripts/train.py`, `scripts/eval.py`,
  `hw3/dataset.py`, `hw3/model.py`, `hw3/eval_utils.py`, `hw3/sim_env.py`, `README.md`

**Unverified claims used above:** applying the diversity-over-volume data-scaling law specifically
to Agile Robots' precision-assembly cells (Question 11) is an extrapolation from general-purpose
manipulation results, not an Agile-Robots-specific finding, flagged as such in that answer. All
other numeric claims trace to the sources above and to
`research_notes/03_vla_and_robot_foundation_models.md` and `research_notes/repo_hw3_imitation_learning.md`.
