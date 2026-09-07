# Evaluation and Deployment

*Question bank 06 — Senior Robotic Learning Engineer interview simulation, Agile Robots SE.*

## How interviewers probe this area

For a role whose mission is "own the path to reliable, automatic deployment," interviewers rarely
ask textbook ML questions — they ask you to design something and defend the numbers. Expect three
flavors: **statistics traps** ("you ran 20 trials and got 16/20 vs 13/20 — is the first policy
better?") that test whether you reach for a Wilson interval or a Bayesian posterior instead of
eyeballing a percentage; **systems-design prompts** ("design a real-time inference system on
Jetson AGX with a 10 ms budget at 20 Hz") that test whether you can reason about a latency budget
end to end; and **MLOps prompts** ("canary vs. blue-green for a robot fleet," "what goes in a model
registry entry") that test whether you have shipped anything to production robots. A recurring
theme: interviewers reward candidates who trace how a decision at one pipeline stage (what initial
conditions you evaluate on, how you chunk actions, how you stage a rollout) has a *quantified*
effect at another (model performance, evaluation validity, fleet safety) — exactly the "systems-
level thinking" the job description names.

---

### Q1. You ran 20 trials each on two policies: 16/20 (80%) vs. 13/20 (65%). Is the first policy better?

**What is being probed:** Whether the candidate treats a success rate as a point estimate with
uncertainty rather than a fact.

**Strong answer:** Not with confidence. Success is Bernoulli, so p_hat = k/n carries sampling
noise shrinking only as 1/sqrt(n). The Wilson 95% interval (the right default — Wald breaks at
these n, see Q3) gives roughly [58%, 92%] for 16/20 and [43%, 84%] for 13/20 — heavy overlap. A
cleaner statement is the Bayesian posterior: with a uniform Beta(1,1) prior, p|data ~
Beta(k+1,n-k+1); Monte Carlo over both posteriors gives P(A>B) around 0.85 — suggestive, not
conclusive. Kress-Gazit et al. (arXiv 2409.09491) report a comparable case: 15/18 vs. 11/17 gives
only ~11% probability the second policy is better.

What I'd actually do: switch to a paired design — same initial conditions, randomized blind order
("bundles") — which removes scene-difficulty variance and lets a sequential test (TRI's STEP,
arXiv 2503.10966) use the data far more efficiently, cutting trials up to ~32% vs. fixed-sample
baselines. Rule of thumb: resolving a 15-point gap at 80% power needs on the order of 80-100
trials per arm under a frequentist two-proportion test. If this comparison is gating a canary
promotion, 20 trials is a screening result, not a promotion decision.

**Follow-ups:**
- *Why can't you just call 80% vs. 65% done?* CIs overlap; a 15-point gap at n=20 is well within
  noise alone (~1 in 6-7 chance).
- *Only 20 trials available — what do you report?* Pair on identical ICs and state the posterior
  ("85% probability A is better") rather than claiming significance.
- *How does STEP change the trial count needed?* It evaluates paired bundles sequentially with a
  pre-specified error boundary, so stopping early when evidence crosses it is valid — unlike
  stopping a fixed-sample test early.

**Red flags:** "80% beat 65%, ship it" with no interval; computes Wald and doesn't notice it can
exceed 1; conflates "not significant" with "equal."

**Teach yourself:** Wilson score interval: center = (p_hat + z²/2n)/(1+z²/n), half-width =
z·sqrt(p_hat(1-p_hat)/n + z²/4n²)/(1+z²/n), z=1.96 for 95%. Sample size for two proportions
(alpha=0.05, power=0.8): n/arm = [z_a·sqrt(2·p_bar(1-p_bar)) + z_b·sqrt(p1(1-p1)+p2(1-p2))]²/
(p1-p2)². Anchors: 60% vs 80% needs ~81/arm; 80% vs 90% needs ~199/arm.

**Difficulty:** senior

---

### Q2. Design a real-world evaluation protocol for a new insertion policy before it replaces the deployed one.

**What is being probed:** Can the candidate specify a rigorous, ungameable protocol end to end —
the "held-out scenes, blind A/B, frozen seeds, pre-registered metric" pattern interviewers ask for.

**Strong answer:** Six pieces, fixed before any trial runs. (1) **Success predicate + rubric**:
binary success plus sub-goals (grasped, aligned, inserted) so partial progress is measured, not
just pass/fail (Kress-Gazit et al., arXiv 2409.09491). (2) **Initial-condition control**: a fixed
set of N_IC layouts captured as reference photos, aligned via camera-overlay before each trial, IC
id logged per episode; sample half in-distribution and half from a declared shift (new tolerance,
lighting, distractor) to report generalization separately. (3) **Blind randomized A/B**: opaque
policy ids, randomized order within a bundle — the single biggest defense against operator bias
(RoboArena serves policies from remote IPs for this reason). (4) **Trial count / stopping rule**:
50/task/policy/condition is TRI's rigor bar (arXiv 2507.05331); I'd instead pre-commit to a paired
sequential test (STEP) to stop as soon as evidence is clear. (5) **Secondary metrics**: completion
time, peak insertion force (first-class for assembly, not an afterthought), safety-filter
activations. (6) **Failure taxonomy + full logging** of observations/actions/latencies, so the
run doubles as candidate DAgger data if the policy underperforms.

Critically, the *promotion rule* is written down before results come in: e.g. "promote only if the
paired-test lower bound on the success-rate difference is positive at 95%, on both in-distribution
and shifted conditions, with no increase in peak force or safety-filter activations." Setting the
bar after seeing the numbers is how protocols get gamed.

**Follow-ups:**
- *Shift condition regresses but in-distribution improves?* Do not promote; collect targeted data
  for the shift condition — a collection-stage fix, not a threshold-lowering exercise.
- *How do you stop operators biasing which policy "wins"?* Blind ids, randomized order, ideally a
  different operator for evaluation than for development.
- *Photos vs. a physical jig for ICs?* Photos are cheap and cover many layouts; reserve jigs for
  the few highest-stakes safety-critical conditions.

**Red flags:** No blinding; a single success number with no rubric; threshold set after seeing
data; no initial-condition matching at all.

**Teach yourself:** See Q1 for the statistics. This maps onto hw3's `check_success` in
`hw3_imitation_learning/hw3/eval_utils.py` (binary success predicate for sim rollouts) — the
real-world protocol adds the machinery (blinding, IC photos, force thresholds) a physical robot
demands.

**Difficulty:** senior

---

### Q3. Why is the Wald interval wrong for success rates, and what do you use instead?

**What is being probed:** Basic statistical hygiene — does the candidate know *why* the naive
formula breaks, not just that a better one exists.

**Strong answer:** Wald, p_hat ± z·sqrt(p_hat(1-p_hat)/n), breaks exactly where robot evaluation
lives: small n, p near 0 or 1. 8/10 gives [0.55, 1.05] — exceeds 1. 10/10 gives zero width at 1.0,
implying certainty from ten trials. I use Wilson as the default (stays in [0,1], good small-sample
coverage; formula in Q1). For a conservative, exact bound — useful for a safety case — I'd use
Clopper-Pearson, which inverts the binomial CDF; for k=n its lower bound is alpha^(1/n), connecting
to the "rule of three": zero failures in n trials gives a 95% upper bound of about 3/n on the true
failure probability. 30 clean trials still allow ~10% true failure rate; 100 clean trials allow
~3%. For decision-making I actually prefer the Bayesian route: uniform-prior posterior Beta(k+1,
n-k+1), sampled to get P(B beats A) directly — a number a program manager can act on, unlike a CI.

**Follow-ups:**
- *When Clopper-Pearson over Wilson?* When you need a provably conservative bound for a go/no-go
  safety decision.
- *20/20 successes — what does the rule of three say?* True failure rate could still be ~15%
  (3/20) at 95% confidence — a weak safety claim.
- *Effect of pairing on this?* Doesn't change the marginal CI, but lets you use a more powerful
  paired/sequential test on the *difference*, which is usually the real question.

**Red flags:** Reports p_hat alone; uses Wald without noticing invalidity; treats 20/20 as proof
of near-zero failure rate.

**Teach yourself:** Rule of three derives from solving (1-p)^n = alpha for the upper bound on p at
alpha=0.05: -ln(0.05) ≈ 3, so p ≈ 3/n.

**Difficulty:** junior

---

### Q4. What is p-hacking in robot policy evaluation, and how does a sequential test like STEP avoid it?

**What is being probed:** Understanding why "stop the eval once it looks good" is invalid, and a
specific field-used fix.

**Strong answer:** P-hacking here: you plan 50 trials/policy, check the running rate every 10, and
stop as soon as it looks favorable. A fixed-sample test's Type-I guarantee (e.g. 5%) holds only at
the pre-committed n; repeated peeking and stopping at the first favorable look inflates the
effective false-positive rate well above 5%. STEP (arXiv 2503.10966) fixes this properly: paired
binary trials, blind order, evaluated after each bundle, with a pre-allocated Type-I error budget
across all possible looks (Wald-SPRT-style boundary) — so stopping when evidence crosses the
boundary is valid "peeking." Reported result: up to 32% fewer trials than a fixed-sample baseline
at the same error control. TRI's LBM evaluation additionally applies Bonferroni correction
(alpha/m) when running m pairwise comparisons at once. This matters most when trials are
expensive — sequential testing lets you stop a costly real-robot comparison as soon as the answer
is clear, instead of p-hacking or running a wastefully large fixed sample.

**Follow-ups:**
- *Failure mode of eyeballing a live dashboard?* Teams stop the moment a policy "looks" better,
  systematically overestimating win rates across many internal comparisons over time.
- *How does pairing amplify the benefit?* It removes IC-difficulty variance, so the same trial
  budget resolves smaller true gaps — sequential stopping saves trials on top of that.
- *Bonferroni vs. sequential — need both?* Yes, when running m sequential comparisons at once:
  correct each boundary for m in addition to the within-comparison sequential correction.

**Red flags:** "We watch the live win rate and stop when confident," without recognizing this
inflates false positives.

**Teach yourself:** A valid sequential test defines a likelihood-ratio boundary (or alpha-spending
function) in advance that accounts for stopping at any interim point, keeping *overall* Type-I
error at alpha regardless of when you stop — unlike naive peeking at a fixed-sample test.

**Difficulty:** senior

---

### Q5. How would you make a simulator a trustworthy proxy for real-robot evaluation?

**What is being probed:** Real-to-sim validation methodology — building a sim isn't enough, it
must be *validated* against real outcomes with a specific metric.

**Strong answer:** Three ingredients. First, close the gap deliberately: SIMPLER (arXiv
2405.05941) overlays sim assets on real backgrounds (green-screening, texture matching) and fits
controller gains via system identification on a few real trajectories, so the same action produces
matched motion in sim and reality. Second, validate quantitatively — run paired real/sim episodes
across policies and check *rank* agreement, not just absolute agreement: SIMPLER's MMRV
(margin-weighted rank violation, formula below) reported alongside Pearson r, because Pearson can
be high while the ranking of the top-2 candidates is flipped — the failure mode that actually
breaks a promotion decision. Third, use the validated sim efficiently: SureSim (arXiv 2510.04354)
applies prediction-powered inference — many cheap sim trials plus a small paired sim+real set
estimate the sim's bias, correcting the sim-only mean into a valid CI on real performance, saving
20-25% of real hardware trials at equal CI width. A simulator that isn't calibrated this way is
worse than useless for gating deployment — it misleads silently. I'd never let sim gate a canary
promotion without an up-to-date MMRV/Pearson-r validation against held-out real trials, refreshed
whenever assets or hardware change.

**Follow-ups:**
- *Is AutoEval's 0.942 Pearson the same claim as SIMPLER's?* No — AutoEval validates an automated
  *real-world* evaluation cell against human judgment (arXiv 2503.24278), not a simulator against
  reality; both are calibration exercises with different proxies.
- *High Pearson but useless for promotion — how?* Top-2 candidates close in sim score with flipped
  real ranking; Pearson won't flag it, MMRV will.
- *How often to re-calibrate?* Whenever hardware, camera setup, or asset set changes materially.

**Red flags:** Treats "we built a sim" as equivalent to "we can evaluate in sim"; no validation
metric mentioned; conflates visual realism with dynamics fidelity.

**Teach yourself:** MMRV(i,j) = |S_real,i - S_real,j| · 1[sim and real disagree on the ranking of
i,j]; MMRV = (1/N)·sum_i max_j RankViolation(i,j). Zero when sim never inverts a rank that
matters, weighted by how large the real-world gap actually is.

**Difficulty:** senior

---

### Q6. A VLA scores 95% on LIBERO. What do you tell the team before they celebrate?

**What is being probed:** Skepticism about benchmark scores, specifically the LIBERO-PRO failure
mode — a recent, citable example of benchmark gaming.

**Strong answer:** Don't update beliefs about generalization yet. LIBERO (4 suites × 10 tasks) is
saturated at the top (several VLAs >90-97%), and LIBERO-PRO (arXiv 2510.03827) shows why that's
suspicious: perturbing object positions, initial states, instruction phrasing ("messy tokens"),
and layout drops >90%-scoring models to 0.0% — evidence of memorization of evaluation conditions,
not task understanding. Before believing 95%, I'd ask: are the eval ICs disjoint from anything
memorizable from training? Is there an explicit held-out generalization split (Q2's
in-distribution/shift split)? Does the number correlate with even a small paired real-robot sample
(Q5)? This connects to collection: RoboCasa365 (arXiv 2603.04356, 365 tasks, 2,500 kitchens,
500K+ trajectories) is built at much larger scale partly because smaller fixed benchmarks like
LIBERO get saturated and gamed — scale and diversity in the benchmark itself is part of the fix. A
95% LIBERO number should trigger a request for LIBERO-PRO-style perturbed numbers before it goes
into a roadmap slide, and should never gate a canary promotion alone.

**Follow-ups:**
- *No LIBERO-PRO available internally — how do you build the same defense?* Construct held-out
  object positions, paraphrased instructions, and novel layouts as a mandatory second split.
- *Are benchmarks useless then?* No — useful for regression testing (catch a policy getting
  *worse*), just don't over-interpret absolute numbers as generalization claims.
- *Connection to data collection?* Demos from a small fixed layout set narrow both training and
  eval distributions — the fix is IC randomization at collection time.

**Red flags:** Takes a single benchmark number at face value; no known example of benchmark
gaming; conflates a high score with a good policy.

**Teach yourself:** "Messy tokens" perturbation (paraphrasing instructions, same semantics) tests
whether success depends on exact phrasing matching training data — a common, underappreciated
memorization failure in language-conditioned policies.

**Difficulty:** senior

---

### Q7. Give the latency budget for a 30 Hz policy loop where the model takes 120 ms. How do you make this work?

**What is being probed:** Core deployment engineering — you cannot always make the model faster;
know the specific mechanisms used to hide latency exceeding the control period.

**Strong answer:** dt ≈ 33 ms, model = 120 ms (~3.6× dt). Synchronous execution (predict, execute
one action, block) is a non-starter: idle fraction = delta/(s·dt), the robot would visibly pause.
Fix: action chunking — the model predicts a horizon H, the controller executes at the true rate
while the next chunk computes in parallel. Three mechanisms: (1) **Temporal ensembling (ACT)**:
query every step, blend overlapping-chunk predictions with w_i = exp(-m·i); free but can average
across behavioral modes and trigger protective stops at high delay (RTC paper). (2) **Async
(LeRobot)**: client sends a new observation when queue length drops to g·H; budget condition
g·H·dt ≥ delta + network + serialization. With H=50, dt=33 ms, g=0.5, budget ≈ 825 ms — a 120 ms
model fits comfortably. (3) **RTC (Physical Intelligence, arXiv 2506.07339)**: next chunk
generated during current execution; first d=floor(delta/dt) actions frozen to match the previous
chunk, rest inpainted via a soft-mask on flow-matching guidance (clipped at beta=5). Here d =
floor(0.12/0.033) ≈ 3. RTC keeps throughput flat (~1.0 tasks/min at +0/+100/+200 ms) vs. sync
dropping to 0.2 at +200 ms. For this case I'd start with async chunking (H≈50, g≈0.5-0.6) as the
simplest fit, reserving RTC for large or variable delay.

**Follow-ups:**
- *20 ms extra network latency?* Still within the ~825 ms budget at these settings, but I'd
  recheck the inequality explicitly rather than assume.
- *What breaks temporal ensembling at high delay?* Blending chunks from different times can
  average across different decision modes, producing out-of-distribution actions — RTC's paper
  reports this triggers protective stops.
- *Tradeoff of increasing H?* Hides more latency but increases staleness of the earliest chunk
  actions and inference compute per chunk.

**Red flags:** "Just make the model faster" as the only fix; no knowledge of action chunking;
can't reason about the budget inequality numerically.

**Teach yourself:** Notation: dt = period, H = chunk length, s = execution horizon, delta = model
latency, d = floor(delta/dt). Sync idle fraction = delta/(s·dt). Async budget: g·H·dt ≥ delta +
network + serialization.

**Difficulty:** senior

---

### Q8. Explain Real-Time Chunking (RTC) in about a minute.

**What is being probed:** Depth on the most sophisticated 2025-era latency-hiding mechanism —
signals the candidate has kept up with recent deployment literature.

**Strong answer:** RTC (arXiv 2506.07339) solves latency hiding differently from async chunking or
temporal ensembling: it starts generating the *next* chunk while the current one is still
executing, using inference time as useful compute instead of dead time. The first d =
floor(delta/dt) actions of the new chunk are frozen — forced to match what the previous chunk
already committed to, since they'll execute before the new chunk fully arrives anyway. The
remainder is generated via inpainting: a soft mask, 1 on the frozen prefix, decaying exponentially
through the middle, 0 past H-s, blends guidance into the flow-matching denoising process at each
Euler step (n=5 in pi0-style implementations), with guidance strength clipped by beta=5 to avoid
jerky, out-of-distribution actions. No retraining needed — it's a decoding-time modification.
Result: throughput stays flat under injected latency (~1.0 tasks/min at 0, +100, +200 ms) vs.
synchronous dropping to 1.0/0.5/0.2. I'd reach for RTC when latency is large or variable — a
shared inference server under load, a network hop to a remote policy server — rather than fixed
and well-characterized delay, where async chunking alone is simpler and sufficient.

**Follow-ups:**
- *Why "inpainting"?* Like image inpainting fills a masked region conditioned on the surroundings,
  RTC generates the unfrozen chunk portion conditioned on the frozen prefix.
- *What does the beta clip prevent?* Unclipped guidance can push the denoising trajectory outside
  the training distribution, producing jerky or unsafe motion; beta=5 caps how hard it pushes.
- *Does RTC generalize beyond flow-matching?* As described, no — it relies on flow-matching's
  iterative Euler-step denoising; doesn't directly apply to single-forward-pass deterministic
  policies.

**Red flags:** Confuses RTC with async chunking or temporal ensembling; can't explain "frozen
prefix"; no mention of the throughput numbers.

**Teach yourself:** Soft mask for d ≤ i < H-s: c_i = (H-s-i)/(H-s-d+1), W_i =
c_i·(e^{c_i}-1)/(e-1); W_i=1 for i<d, W_i=0 for i≥H-s.

**Difficulty:** staff

---

### Q9. Walk through exporting a trained policy to run on a Jetson edge device.

**What is being probed:** Concrete, ordered knowledge of the export pipeline and the discipline of
validating each step, not just "we use TensorRT."

**Strong answer:** Five stages, accuracy-checked at every one. (1) Trained checkpoint, optionally
to SafeTensors. (2) Export to ONNX with the opset pinned and dynamic axes declared; normalization
handled explicitly (folded into the graph or shipped as `stats.json`) — a silent normalization
mismatch is one of the most common "subtly wrong" export bugs. (3) Build a TensorRT engine per
target — engines are tied to GPU architecture *and* TRT version, so this isn't a one-time step;
every Jetson revision or TRT upgrade needs a rebuild. Jetson AI Lab's pi0.5-on-Thor pipeline
reports a 10-30 min `trtexec` build. (4) Choose precision: BF16 baseline, FP8 on Ada+, NVFP4 on
Blackwell (Thor), INT4 GGUF via llama.cpp for tiny models (LiteVLA-Edge, 256M params, 150 ms/6.6
Hz on Orin). (5) Compile to CUDA graphs for the final inference path. At every step: an
export-equivalence test (action MSE, PyTorch vs. exported, gated below tolerance) plus a
behavioral check (fixed-seed sim success suite) — quantization error tends to show up first as
drift in the last joints of a chunk (cumulative error over the horizon), which aggregate MSE can
hide. Concrete payoff: pi0.5 goes 132 ms (BF16) → 54 ms (FP8, 2.4×) → 49 ms (FP8+NVFP4, 2.7×) on
Thor; GR00T's DiT head goes 300 ms → 173 ms (1.73×) on Orin.

**Follow-ups:**
- *Skip ONNX and go PyTorch → TensorRT directly?* `torch.compile` gets similar speed on LLM-style
  workloads but doesn't serialize an engine (recompiles per process); ONNX is the portable,
  TensorRT-native intermediate.
- *Forgot to pin the ONNX opset?* The model can fail to load or silently execute different op
  semantics on a runtime built against a different opset.
- *Why last-joint drift first?* Errors compound across the action horizon; timesteps furthest from
  the conditioning observation accumulate the most.

**Red flags:** "Just run trtexec on the checkpoint"; no validation of exported correctness;
doesn't know engines need rebuilding per device/TRT version.

**Teach yourself:** Precision ladder: BF16 → FP8 (Ada+) → NVFP4 (Blackwell) → INT4 GGUF (tiny
models). Always pair export with equivalence + behavioral regression tests.

**Difficulty:** senior

---

### Q10. Edge vs. remote inference — how do you decide, and what does each cost operationally?

**What is being probed:** Tradeoff reasoning across model size, network reliability, and security.

**Strong answer:** Edge removes the network hop entirely — no 10-20 ms LAN round-trip, no network
dependency, no remote attack surface — but caps model size to onboard compute: 256M-param 4-bit at
150 ms/6.6 Hz on Orin; pi0.5 at ~44-54 ms on Thor. So edge caps the deployable model unless you
buy the newest edge hardware. Remote inference (a policy server, robot as thin client) removes that
cap but introduces two new failure classes to engineer around: latency/reliability (network RTT,
serialization, dropped connections — must be covered by the watchdog/fallback layer, Q13) and
security — LeRobot's async PolicyServer/RobotClient uses gRPC and, per the research note, pickles
Python objects, which led to a documented RCE (CVE-2026-25874); a policy server exposed on an
untrusted network is a remote-code-execution risk, not just a latency risk. My default: edge
inference for the safety-critical control loop (graceful degradation, no network dependency),
remote only where model size genuinely requires it — in which case watchdog/fallback and network
security become first-class deployment requirements, not afterthoughts.

**Follow-ups:**
- *Fallback if the remote server becomes unreachable mid-task?* Watchdog detects the missing
  heartbeat within a few control periods and hands off to the fallback controller.
- *Mix edge and remote?* Yes — maps to System-1/System-2 architectures (fast reactive on-device,
  slower deliberative model remote), split is task-dependent.
- *Keep a remote server secure without disabling remote inference?* Network segmentation
  (fleet-only VPN, no public exposure), avoid pickle deserialization of untrusted input,
  authenticate the client.

**Red flags:** Picks one option without discussing the tradeoff; no mention of the security
implication; no watchdog/fallback for remote inference.

**Teach yourself:** Core axis: model-capacity-vs-dependency-surface — edge trades capacity for
zero dependency/attack surface, remote trades the reverse.

**Difficulty:** senior

---

### Q11. Describe your safety layering for a learned policy on a collaborative arm doing assembly work.

**What is being probed:** Safety as defense-in-depth independent of the policy's own competence —
critical given Agile Robots' stated force-moment-sensing/precision-assembly focus.

**Strong answer:** The policy is the *least* trusted component, never the last line of defense.
Five layers, policy to hardware: (1) **Action sanitization**: NaN/inf check, clamp to
position/velocity/acceleration limits, rate-limit consecutive commands, workspace box, gripper
force cap. (2) **Runtime safety filter (CBF-QP)**: minimally modifies the commanded action so
h_dot + alpha·h ≥ 0 stays satisfied for barrier functions h(x)≥0 covering joint, torque, and
collision constraints — works on *any* policy without retraining (arXiv 2607.14488, demonstrated
on a 7-DoF arm and a 19-DoF humanoid). (3) **Force-torque monitoring**: abort or switch to
compliant hold when contact forces exceed a task threshold — the layer most directly tied to
assembly work, independent of whether the policy "knows" it's over-forcing. (4) **Watchdog**:
heartbeat between server and client; missing action within a timeout hands off to a fallback
controller (hold-with-damping, or retreat along the last safe path). (5) **Hardware E-stop/safety
PLC**, entirely independent of software. Principle: each layer independently testable, each
catching a failure the layer above missed.

**Follow-ups:**
- *Why not rely on the CBF-QP filter alone?* It assumes well-formed input; a NaN or wild
  out-of-range action can break the optimization itself — sanitization must run first.
- *Example where F/T monitoring catches something the safety filter wouldn't?* A part jammed
  during insertion — joints look nominal while contact force spikes.
- *Test the watchdog without risking hardware?* Deliberately kill the policy server mid-episode in
  a controlled, low-speed test and verify the fallback engages within the expected timeout.

**Red flags:** Treats the policy's own competence as the safety mechanism; mentions only an
E-stop; can't explain the CBF-QP filter mathematically.

**Teach yourself:** CBF-QP: h(x)≥0 defines the safe set; h_dot(x,u)+alpha·h(x)≥0 is a convex
constraint on u; the filter solves a QP for the action closest to the policy's proposal subject to
this constraint. Generalizes to joint, torque, and collision constraints as additional convex
constraints in the same QP.

**Difficulty:** senior

---

### Q12. How do you regression-test a robot policy in CI, before it's ever allowed near real hardware?

**What is being probed:** A genuine CI/CD gate sequence for policies, adapted from standard
software CI to a stochastic, physically-deployed system.

**Strong answer:** Five gates, increasing in cost, decreasing in frequency. (1) **Unit tests** on
deterministic pieces: data transforms, normalization (like hw3's `Normalizer` in
`hw3_imitation_learning/hw3/dataset.py`), chunk assembly, action-sanitization clamps — run on
every commit, seconds. (2) **Export-equivalence tests**: PyTorch vs. ONNX vs. TensorRT action MSE
below tolerance — catches export/quantization regressions before any device. (3) **PR-level smoke
sim eval**: a few tasks, fixed seeds, ~10 episodes each — catches gross regressions in minutes. (4)
**Nightly full sim suite**: complete task set, fixed seeds, gated by a Wilson-CI comparison or,
more sensitively, a paired test on identical seeds between candidate and stable (same pairing
argument as Q1). (5) **Hardware-in-the-loop on one physical cell** before canary — the only gate
that catches sim/real gap issues (Q5, Q6); should use the same blind-A/B, matched-IC protocol as
Q2 at smaller scale. Every gate's threshold is set before seeing results on a new policy — a gate
whose bar moves after a bad run defeats the purpose of having a gate.

**Follow-ups:**
- *Why is a paired test better than comparing two independent Wilson CIs?* Pairing removes
  between-scene difficulty variance, giving a more sensitive test at the same trial count.
- *Concrete normalization bug unit tests catch?* Stale action stats applied to a newly-retrained
  model, silently shifting every predicted action.
- *Why keep HIL as the last, rarest gate?* It's the most expensive (physical cell, operator, real
  time); reserve it for candidates that already cleared the cheap gates.

**Red flags:** Only "we run the eval suite" with no gate structure; no export-equivalence testing;
no distinction between PR smoke tests and the nightly suite.

**Teach yourself:** Fast/cheap gates first (data, export), slow/expensive gates last (sim suite,
HIL) — each targets a failure class unique to learned robot policies.

**Difficulty:** senior

---

### Q13. Design a canary rollout plan for deploying an updated policy across a fleet of assembly cells, and explain what a model-registry entry must contain to make rollback safe.

**What is being probed:** The core MLOps system-design question for this role: staged rollout with
explicit stopping rules, plus the registry discipline that makes rollback a metadata operation
rather than a redeploy.

**Strong answer:** Adapt MLflow's staged canary (1% → 5% → 25-50% → 100%, soak, auto-rollback) but
change what "percentage" means: fraction of physical cells, not traffic; soak by *episode count*,
not wall-clock minutes (a mostly-idle cell under time-based soaking generates little signal).
Stages: (1) **Shadow mode** on all cells — new policy consumes live observations, actions logged
and compared to the running policy, never executed; zero-risk pre-filter watching chunk
divergence, predicted safety-filter activations, and latency under real load. (2) **Canary on one
cell**, STEP-style sequential stopping against that cell's recent history, roll back the instant
the boundary indicates regression. (3) **A small group of cells** spanning real task/IC diversity
(not just "the next 5 alphabetically"), watching for regressions that only appear at multi-cell
scale (policy-server contention). (4) **Staged fleet rollout** in gated batches. Auto-rollback
triggers: success-rate lower bound below the stable policy's, latency p99 exceeding budget (tight
margin — a regression here can violate the chunk budget from Q7, not just feel "slow"),
safety-filter activation rate rising, queue-empty rate rising (async chunking starving toward
synchronous). Given the physical hazard of assembly work, I'd require active human monitoring
during the single-cell and small-group stages — a deliberate deviation from pure software canary.

Rollback must be a *routing change*, not a redeploy: the registry holds `stable`/`canary` aliases
per artifact, and rollback flips which alias a cell's robot client points to, completing in
seconds. A registry entry needs: code commit hash, dataset-snapshot hash (so a bad episode found
later traces to every model trained on it), normalization stats, training config, sim/real eval
scores *with CIs* (not point estimates alone), export-engine hashes per hardware target (a
TensorRT engine built for Orin must never be served to a Thor cell), safety-limit configuration,
and an approval record. Promotion and rollback become pure metadata operations on this registry.

**Follow-ups:**
- *Canary vs. blue-green for a robot fleet?* Canary gradually shifts a growing cell fraction with
  continuous monitoring; blue-green runs both fully in parallel and cuts over at once — use
  blue-green when spare cells exist and you want a clean instant cutover.
- *Rollback trigger fires during the small-group stage — roll back the whole fleet?* No, just
  those cells; rollback is per-cell routing, cells not yet promoted were never at risk.
- *Skip the dataset-snapshot hash — what breaks?* You can't trace a field failure six weeks later
  back to the training data that caused it, blocking root-cause analysis.

**Red flags:** Generic software canary with no physical-robot adaptation (no episode-based soak,
no human-monitoring consideration); registry described as "just stores the model file"; no
mention of hardware-specific export hashes.

**Teach yourself:** MLflow staging (1% ≥10 min → 5% → 25-50% → 100%, rollback on error +1pt, p99
latency +20%, eval score -5%) is the generic template; the robot adaptation swaps traffic-% for
cell-%, time-soak for episode-soak, and adds safety-specific triggers. A registry's entire value is
the *links* it maintains — model→dataset→episodes→raw logs, model→export artifact→hardware —
without which "what changed" during an incident is manual archaeology.

**Difficulty:** staff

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
- Course repo: `hw3_imitation_learning/hw3/eval_utils.py` (`check_success`, action chunking eval),
  `hw3_imitation_learning/hw3/dataset.py` (`Normalizer`) — cited for anchoring, not external
  sources.

*All Agile Robots-specific inferences (e.g., relevance of force-torque monitoring to their
assembly focus) are explicitly labelled unverified where used; no claim about Agile Robots'
internal deployment stack is asserted anywhere above.*
