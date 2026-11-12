# Data Valuation and Curation

**How interviewers probe this area.** This is the JD's "develop methods and metrics to assess data
quality and value... and use them to guide what gets collected, kept, or discarded" made concrete.
Interviewers ask you to (a) write the core formula for at least one valuation method and explain
each term, (b) reason about cost under a fixed budget — every method here trades statistical
fidelity for compute, (c) connect an offline metric (loss, influence, diversity score) to what
actually matters for a robot: closed-loop success under distribution shift, and (d) show you know
these methods can mislead — non-convex Hessians, visual dedup deleting rare actions, coresets losing
to random sampling. A weak candidate recites method names; a strong one says "cheap signals first,
expensive rollout-grounded signals only where they change a decision, always validate against a
random-subset baseline." Expect at least one system-design question layered on top of the
definitional ones.

**Hands-on practice:** `03_coding_exercises/ex08_data_valuation_curation` drills the Vendi score,
k-center greedy coreset selection, near-dup detection, TracIn-style influence, and active-learning
acquisition — almost every formula referenced below.

---

## Q1. Write the influence function of a training point on a test loss and explain each term.

**Probed:** whether you understand the math, not just the name.

**Strong answer:** θ̂ = argmin_θ (1/n)Σᵢ L(zᵢ,θ). Up-weighting z by ε and Taylor-expanding gives
parameter influence I_up,params(z) = −H⁻¹∇_θL(z,θ̂), H = (1/n)Σᵢ∇²_θL(zᵢ,θ̂). Loss influence:
I_up,loss(z,z_test) = −∇L(z_test)ᵀH⁻¹∇L(z). Read right-to-left: ∇L(z) is the direction up-weighting z
would push θ; H⁻¹ turns that gradient into an actual step (curvature-aware); the dot product with
the test gradient projects the step onto test loss. Removing z (ε=−1/n): ΔL(z_test) ≈ −(1/n)I_up,loss.
Never form H — solve Hv=∇L(z_test) with CG or LiSSA (Hessian-vector products only), add damping λI
because H is indefinite for non-convex nets. Cost ≈ (#queries)×(IHVP solves), roughly one extra
training run for a robot-scale dataset — the budget CUPID (Q7) targets.

**Follow-ups:** Why damping? — H not PSD off a convex minimum. Cheaper alternative? — TracIn/TRAK
(Q3). What does "ε=−1/n" assume? — linearity; breaks for correlated groups (Q2).

**Red flags:** can't state the formula; confuses IF with a gradient dot product (that's TracIn);
says "retrain n times" (that's leave-one-out).

**Teach yourself:** first-order sensitivity of an optimization solution to its data (implicit
function theorem); classical analogue is Cook's distance. Koh & Liang (2017) generalized to deep
nets. Basu et al. (2021): fragile in deep nets. Bae et al. (2022): what you compute approximates the
*proximal Bregman response function*, not true leave-one-out retraining — fine for ranking, not for
predicting exact retraining outcomes.

**Difficulty:** senior.

---

## Q2. Why can influence functions mislead for a deep robot policy, and what would you trust them for?

**Probed:** responsible use of the tool, plus the loss-vs-closed-loop-success gap.

**Strong answer:** Four general failure modes: (1) non-convex H needs damping and is sensitive to
weight decay and choice of test point (Basu 2021). (2) IF approximates the PBRF, not leave-one-out
(Bae 2022). (3) single-point influences don't sum linearly for groups — removing correlated
near-duplicates has diminishing joint effect vs. the naive sum. (4) cost scales with query count ×
IHVP solves; LLM-scale work needed EK-FAC + TF-IDF pre-filtering (Grosse et al. 2023) to reach 52B
params. The robotics-specific issue matters most: **BC-loss influence says nothing about closed-loop
success** — a demo can reduce held-out action MSE while hurting rollout success, because BC loss
doesn't see the distribution shift the policy meets at test time. Robomimic (arXiv 2108.03298) shows
exactly this gap: best-validation-loss checkpoints were 50–100% worse than best-rollout checkpoints
— the course's hw3 checkpoint-selection setup shows the same pattern on the SO-100 arm. Practical
rule: use plain IF only for cheap triage (mislabel/outlier detection); pair any curation decision
touching policy quality with a rollout-grounded signal (CUPID's performance influence, or
Demo-SCORE).

**Follow-ups:** Sanity-check before trusting a ranking? — retrain on top-k vs bottom-k, compare to
actual rollout gap. Cheapest robotics alternative with zero gradients? — DemInf (Q6). Does weight
decay help? — yes, per Basu et al.

**Red flags:** treats IF output as ground truth; no PBRF caveat; removes a large bottom-tail with no
retrain-and-verify step.

**Teach yourself:** the recurring pattern in this whole topic — a cheap proxy (BC loss, visual
similarity, validation perplexity) correlates with but isn't identical to the expensive ground truth
(rollout success, action similarity, downstream accuracy). Always name the ground truth your metric
proxies for and check the correlation periodically.

**Difficulty:** senior/staff.

---

## Q3. Compare TracIn, TRAK, and EK-FAC influence: what each approximates, cost, when to use which.

**Probed:** breadth across gradient-based attribution and cost-aware judgment.

**Strong answer:** **TracIn** (Pruthi et al. 2020): H≈identity, sums learning-rate-weighted gradient
dot products over saved checkpoints — TracInCP(z,z′)=Σᵢηᵢ∇L(θ_{tᵢ},z)·∇L(θ_{tᵢ},z′). Cheapest
(gradients only), needs checkpoints, sensitive to which ones were kept; self-influence is a strong
mislabel detector. **TRAK** (Park et al. 2023): linearize the model output and randomly project
gradients (Johnson–Lindenstrauss), φ(z)=Pᵀ∇_θf(z;θ*); attribution is a kernel-regression-style
one-step-Newton expression averaged over a few independently trained models. ~100× cheaper than
retraining-based methods at comparable accuracy (17h vs 125 GPU-days for BERT attribution); best
accuracy/cost point for curation — CUPID and ATHENA build on it. **EK-FAC influence** (Grosse et al.
2023, Anthropic): keeps the Hessian but factorizes it block-diagonally per layer (Gᵢ≈Aᵢ⊗Sᵢ), refits
eigenvalues, then (G+λI)⁻¹v is a cheap eigenspace rescaling; with TF-IDF pre-filtering and batched
queries, scales to 52B params — best when you need per-layer structure and many queries against one
model.

**Follow-ups:** Why does TRAK need multiple models? — averages out linearization error from a single
trajectory (measured by the linear datamodeling score). What's DataInf? — closed-form Sherman–
Morrison swap for LoRA gradients, cheaper still, error grows with layer width — good for LoRA, bad
for full fine-tuning. What does "influence gets sparse at scale" mean? — a handful of sequences
dominate at 52B, but influence still collapses when key-phrase word order flips.

**Red flags:** treats the three as interchangeable; can't say what each drops from full influence
functions.

**Teach yourself:** all three approximate H⁻¹∇L differently — identity (TracIn) → Kronecker-factored
(EK-FAC) → randomly-projected linearization (TRAK) → closed-form rank-one (DataInf) — a spectrum
from cheapest/crudest to most structured/expensive.

**Difficulty:** senior.

---

## Q4. Define the Data Shapley value. Why is exact computation impossible, and what does Beta Shapley change?

**Probed:** game-theoretic literacy and cost/variance trade-off judgment.

**Strong answer:** Utility U(S) = model quality trained on subset S (rollout success rate for
robots). Marginal contribution at cardinality j: Δⱼ(z*) = average of U(S∪{z*})−U(S) over random
size-(j−1) subsets S. **Data Shapley** (Ghorbani & Zou, ICML 2019): ψ_shap(z*)=(1/n)Σⱼ Δⱼ(z*) —
equal weight per cardinality; the unique value satisfying linearity, null player, symmetry,
efficiency (Σψ=U(D)). Exact needs 2ⁿ trainings; Monte-Carlo needs hundreds–thousands. Only feasible
with a cheap surrogate utility (KNN-Shapley is exact in O(n log n)) or tiny datasets — for robot
demos, utility requires rollouts, so exact/MC Shapley is impractical beyond toy scale, which is why
CUPID's influence-on-return exists as the tractable substitute. **Beta Shapley** (Kwon & Zou, AISTATS
2022) drops efficiency for a semivalue with Beta(α,β)-shaped cardinality weights;
(α,β)=(1,1)=Data Shapley. Motivation: Var(Δⱼ)~O(j²ζ₁/n), so large-j marginal contributions are noisy
— clean vs. noisy points become indistinguishable past roughly j≈150/200 in the paper's experiments.
Beta(16,1) concentrates on small cardinalities (highest signal-to-noise), wins on noisy-label
detection; Beta(1,β) large β → leave-one-out. Practical framing: theoretically clean but
computationally out of reach with rollouts — use on a cheap offline surrogate utility, cross-validate
against real retrains.

**Follow-ups:** LOO vs Shapley? — LOO is just Δₙ, cheap but samples one cardinality, ignores
interactions. When does Beta(16,1) hurt? — if you care about large-subset behavior. How does
KNN-Shapley get O(n log n)? — recursive closed form from bounded k-NN-set changes, a model-specific
trick.

**Red flags:** confuses Shapley with influence functions; claims exact computation is feasible.

**Teach yourself:** cooperative game theory — treat each point as a "player," model utility as
"value." Efficiency is the fairness axiom forcing the average over all cardinalities (hence the
cost); Beta Shapley buys lower variance by giving up that guarantee, usually the right trade for a
ranking task.

**Difficulty:** senior/staff.

---

## Q5. Budget: ~2 extra training runs, 5,000 teleop demos for a diffusion policy. How do you value them?

**Probed:** translating theory into a budget-constrained plan (JD: "prioritize engineering
investment").

**Strong answer:** Two runs = exactly one CUPID pass. (1) Train once on all 5,000 demos (run #1,
also the production candidate). (2) Roll out m≈100 sim / 25 real, record R(τ)∈{−1,+1}. (3) Compute
CUPID performance influence Ψ_π-inf per demo with a TRAK backend (≈ one training run's worth of
gradient work, not a second full run) — ranks demos by contribution to closed-loop success, not BC
loss. (4) Drop the negative-influence tail (CUPID reports SOTA diffusion policies with <33% of
RoboMimic data this way), use run #2 to retrain and verify on fresh rollouts — never trust the
ranking without this step, since influence estimates are noisy with only ~25–100 rollouts. If even
one CUPID pass is unaffordable, substitute DemInf's mutual-information score (no training run at
all, +5–10% reported on RoboMimic) as a policy-free first pass, and spend the freed run-budget on an
A/B against random subsampling at the same size — that comparison is what actually proves the
curation step was worth it. Cheap telemetry/smoothness checks (spectral arc length, joint-limit
saturation) go first, free, before any run-budget is spent.

**Follow-ups:** Rollouts are noisy (m=25)? — only the ranking matters, not absolute values; average
over batches if possible. 10 runs instead of 2? — small ablation grid (drop bottom 10/20/30%), pick
the empirical elbow. Failure mode of skipping retrain-and-verify? — ships a dataset that looks
better by the proxy but is equal/worse on held-out rollouts.

**Red flags:** proposes retraining 5,000 times; stays in BC-loss land with no rollouts; no
verification step.

**Teach yourself:** general budgeting heuristic — cheap policy-free signals first (near-free),
expensive rollout-grounded signals last (spent only where they change what ships), every decision
validated against a random-subset baseline at the same size.

**Difficulty:** senior.

---

## Q6. Explain DemInf's mutual-information demonstration score and its failure modes.

**Probed:** a lightweight, policy-free quality metric plus honest limitation-awareness.

**Strong answer:** DemInf (Hejna et al., RSS 2025): I(S;A)=H(A)−H(A|S). H(A) rewards action
diversity; H(A|S) penalizes state-conditioned unpredictability (noise, hesitation). High MI = varied
but state-consistent behavior — exactly what BC wants to learn. Estimated with the KSG k-NN
estimator on VAE latents of (state,action) pairs, k averaged over {5,6,7} (InfoNCE/MINE need orders
of magnitude more samples than a 50–300-demo dataset provides). Trajectory score:
S(τ)=(1/T)Σₜ î(sₜ,aₜ). Reported: +5–10% on RoboMimic, wins on real ALOHA/Franka when used to filter
low scorers. Failure modes to flag unprompted: (1) assumes every demo is a success — run only on
pre-filtered successes; (2) greedy — pruning changes the distribution the next score is computed
against; (3) VAE embedding quality caps the estimate; (4) can reward "predictable but useless" —
e.g. a long consistent pause has low H(A|S) but no task value. Pair with a success filter and a
smoothness check; reserve rollout-grounded methods (CUPID, Demo-SCORE) for the final pass.

**Follow-ups:** Why VAE latents not raw states? — KSG's sample complexity scales badly with raw
dimensionality. Detecting the "useless pause" case? — cross-check against a static-fraction metric.
Cost vs CUPID? — much cheaper, no gradients/Hessian/training run at all.

**Red flags:** confuses MI with correlation; no success pre-filter mentioned; misses the greedy
drift issue.

**Teach yourself:** I(X;Y)=H(X)−H(X|Y), symmetric, captures nonlinear dependence unlike correlation.
A constant-action demo also gets I(S;A)=0 (H(A)=0), which is why the score rewards useful diversity,
not just consistency.

**Difficulty:** senior.

---

## Q7. How does CUPID connect one demonstration to a policy's closed-loop return?

**Probed:** the deepest synthesis question — chaining policy gradients and influence functions,
mirroring the JD's cross-stage systems reasoning.

**Strong answer:** CUPID (Agia et al., CoRL 2025) starts from: BC-loss influence doesn't measure
what matters — effect on rollout return J(π_θ). Define
Ψ_π-inf(ξ) = dJ(π_θ)/dε = −∇_θJᵀH_bc⁻¹∇_θℓ_traj(ξ) — same H_bc⁻¹∇ℓ_traj(ξ) object as Q1, computed
with a TRAK backend. The new piece is ∇_θJ, expanded via the REINFORCE/policy-gradient identity over
m rollouts τ with binary return R(τ)∈{−1,+1}: ∇_θJ ≈ E_τ[R(τ)∇_θ log π_θ(τ)]. Substituting gives a
return-weighted sum of pointwise **action influences** between rollout state-actions (s′,a′) and
demo state-actions (s,a):

Ψ_π-inf(ξ) = E_τ[(R(τ)/H) Σ_{(s′,a′)∈τ} Σ_{(s,a)∈ξ} Ψ_a-inf((s′,a′),(s,a))],

with Ψ_a-inf = −∇_θ log π_θ(a′|s′)ᵀH_bc⁻¹∇_θℓ(s,a;π_θ) — literally Q1's influence formula, with the
"test point" swapped for a rollout state-action. A demo pushing toward actions from successful
rollouts and away from failed ones gets positive influence. Practically: filter negative-Ψ_π-inf
demos; prioritize new collection toward high-positive-influence behaviors given observed failure
modes. Cost ≈ one training run + m=100 (sim)/25 (real) rollouts; CUPID reports SOTA diffusion
policies with <33% of RoboMimic data, +38% on a Figure-8 rope task.

**Follow-ups:** Why binary return? — robot tasks are naturally success/failure at episode level, no
reward shaping needed. Variance with 25 real rollouts? — high on absolute values, ranking usually
stable enough to act on. How does ATHENA scale this to VLAs? — Kronecker-structured projections +
rank-r truncated Hessian inverse, ~313× faster, 50%/66.7% (sim/real) of demos match full-data
fine-tuning over 50 tasks.

**Red flags:** can't connect the policy-gradient term to the influence term; thinks CUPID retrains
per demo; treats it as purely offline (no rollouts).

**Teach yourself:** the influence machinery answers "how does up-weighting z change any
differentiable scalar of θ" — plug in held-out loss (plain IF), a single log-probability
(TracIn-style), or expected rollout return via the policy-gradient identity (CUPID). The
policy-gradient identity is the same REINFORCE estimator from RL (hw4's PPO material); CUPID's move
is chaining it onto influence functions instead of directly updating θ.

**Difficulty:** staff.

---

## Q8. Why does Re-Mix normalize actions per domain and discretize them before Group-DRO, and what did the learned weights reveal about OpenX?

**Probed:** practical engineering judgment scaling an LLM-data technique (DoReMi) to heterogeneous
robot data.

**Strong answer:** DoReMi (Xie et al. 2023): train a small reference model on the uniform mixture,
then a proxy with Group-DRO maximizing worst-domain *excess loss* (proxy − reference); excess loss
measures "learnable headroom," up-weighting domains still improvable, down-weighting both trivial
and hopeless ones. Re-Mix (Hejna, Bhateja, Jiang, Pertsch, Sadigh, 2024) applies the same objective —
min_θ max_{α∈Δᵏ} Σᵢαᵢ[(1/|Dᵢ|)Σ_{(s,a)∈Dᵢ}(−log π_θ(a|s)+log π_ref(a|s))] — but needed three fixes
for robot data. (1) **Per-domain Gaussian action normalization**: raw action scales differ (inches
vs. meters); unnormalized loss magnitude lets one domain dominate — the paper's toy experiment: a
noise domain gets α=0.943 with bounds normalization vs. correctly α=0.158 with Gaussian. (2)
**Discretize actions, use cross-entropy** instead of continuous L2/diffusion loss — continuous
losses are upper bounds not comparable in scale across domains; binned cross-entropy is directly
comparable. (3) **Aggressive early stopping on the reference model** — 10–100k-demo datasets are
memorized fast, which would zero out excess loss and destroy the DRO signal. Results: +38% over
uniform, +32% over hand-tuned human RT-X weights (human weights only beat uniform by 6%). Learned
weights: Toto (multi-modal pouring) up-weighted >4×; Kuka (autonomous, success-filtered, lower
action quality) down-weighted, along with trivially easy domains; a 25% Re-Mix subset trains
competitive policies.

**Follow-ups:** Kuka result implication? — visual diversity and action quality are separate axes;
Re-Mix caught this by operating on BC loss, not visual embeddings. Why not just normalize and keep
continuous loss? — diffusion losses still aren't comparable across domains on a likelihood scale
even after magnitude normalization. Validation before shipping a mixture? — train on
learned/uniform/hand-tuned, evaluate all three with the same rollout protocol.

**Red flags:** "just weight by dataset size"; no idea why normalization/discretization/early
stopping matter.

**Teach yourself:** Group-DRO optimizes worst-case group loss; the excess-loss trick turns "worst
absolute loss" (would fixate on the hardest domain forever) into "worst remaining headroom" (stops
once a domain is exhausted).

**Difficulty:** staff.

---

## Q9. Design a dedup stage for a 2M-episode robot dataset: embedding, threshold, what to keep.

**Probed:** systems design applied to a concrete curation problem.

**Strong answer:** Two passes, since a single visual embedding misses sequential/action structure.
**Pass 1 — frame-level SemDeDup**: embed frames (CLIP/DINO), k-means with cluster count scaling
~sqrt(dataset size) (SemDeDup used 50k clusters for LAION-440M), within each cluster compute
pairwise cosine similarity, above threshold (similarity ≥ 1−ε; larger ε is more aggressive since it
admits more pairs as duplicates — on LAION-440M ε=0.03 already flags 50% of images as having a
near-duplicate vs. only 30% at the tighter ε=0.00095) keep the
*least*-prototypical member (lowest similarity to centroid — counterintuitive but correct, since the
most-prototypical member is the most redundant), drop the rest. LAION prior: 50% removed for
~0.47pp ImageNet loss and 2× training speed; robot camera streams from a fixed workcell likely have a
*higher* duplicate rate. **Pass 2 — trajectory-level dedup on (state, action-chunk) VAE embeddings**
(same latent as DemInf): the Re-Mix authors' key caveat — two episodes can be visual near-duplicates
while containing different recovery behaviors, so frame-level dedup alone would delete the
informative recovery episode as a "duplicate." Log dedup rate per source (operator/scripted
policy/autonomous rollout) — an unexpectedly high rate flags a collection-process problem, not just
a curation win. Never ship without validation: A/B "deduped set" vs. "random subset of the same
size" on a fixed rollout protocol.

**Follow-ups:** Why keep the least-, not most-, prototypical member? — most-prototypical is by
definition most redundant. What's D4 and would you add it? — MinHash → SemDeDup → SSL-prototype
removal for further diversification; ~20% efficiency, up to +2% at 6.7B scale — worth a third pass
if compute allows. Interaction with Re-Mix weighting? — dedup first, then compute mixture weights on
deduped data so excess-loss isn't distorted by near-duplicate over-representation.

**Red flags:** only frame-level dedup; keeps the centroid/most-typical member instead; no A/B
validation.

**Teach yourself:** cluster in embedding space, keep the least-central member — a general
diversification trick that works only when "similar embedding" correlates with "redundant training
signal," which fails exactly at the visual/action gap in robot data.

**Difficulty:** senior.

---

## Q10. State the "diversity beats volume" recipe from the IL data scaling laws paper, with numbers.

**Probed:** retention of a landmark quantitative result that shapes collection budgeting.

**Strong answer:** Lin/Hu et al. (ICLR 2025 oral): UMI gripper + Diffusion Policy, sweeps of 1–32
objects (fixed env) and 1–32 environments (fixed object), 120 demos/pair in the sweeps, >40k demos
and >15k rollouts total. Generalization to new objects/environments follows approximately a power
law in the *number of distinct* environments/objects, not total demo count; within one
environment-object pair, performance saturates past ~50 demos. Recipe: 32 environments, one unique
object per environment, ~50 demos per pair — 4 people, one afternoon, UMI. Result: 85.0/92.5/87.5/
90.0% success (Pour Water/Mouse Arrangement/Fold Towels/Unplug Charger) in *unseen* environments with
*unseen* objects. Systems implication: budget collection by number of distinct
environments/objects, not hours; per-configuration demo cap (~50 as a prior, re-estimate per task);
redirect freed budget to new configurations, not more demos of an existing scene. Directly answers
the JD's "prioritize engineering investment": new scenes >> more demos of an existing scene once
past ~50.

**Follow-ups:** Re-deriving the ~50-demo saturation for a new task? — small internal sweep (10/25/
50/100 demos), find the knee. Does this say anything about demo *quality*? — no, it's a coverage
result; combine with DemInf/smoothness filtering within each bucket. Consistency with π0.5? — yes,
π0.5's mobile-manipulation coverage saturates around ~100 distinct training environments, same
breadth-over-depth direction.

**Red flags:** cites "more diverse is better" with no numbers; confuses this with a quality-scoring
method.

**Teach yourself:** the IL analogue of compute-optimal (Chinchilla-style) scaling laws — here the
split is between breadth (environments/objects) and depth (demos per setting); depth saturates fast,
breadth keeps paying off in the studied regime.

**Difficulty:** senior.

---

## Q11. Define diversity, coverage, and redundancy metrics for a robot dataset — which would you dashboard?

**Probed:** operationalizing the JD's "diversity, coverage, redundancy, task relevance" into
computable numbers.

**Strong answer:** **Diversity** (reference-free): Vendi Score (Friedman & Dieng, TMLR 2023) —
kernel matrix K (Kᵢᵢ=1, CLIP/DINO/VAE-latent kernel), eigenvalues λᵢ of K/n,
VS=exp(−Σᵢλᵢlogλᵢ) — "effective number of distinct samples," 1≤VS≤n. O(n³) naively; use Nyström or
per-cluster at scale. **Coverage** (reference-based): improved precision/recall (Kynkäänniemi et al.
2019) via k-NN manifold balls — precision = fraction of candidate samples inside the reference
manifold (fidelity), recall = fraction of reference samples inside the candidate manifold (coverage).
Right tool for comparing sim data (candidate) to real deployment data (reference): low recall =
missing real modes, low precision = unrealistic sim samples. **Redundancy**: fraction with a
near-duplicate at cosine ≥1−ε (SemDeDup's own statistic), or VS/n. **Task relevance**: cheapest —
retrieval similarity against a language task description; mid-cost — VLM-based per-episode subtask-
progress/anomaly classifier (Siemens DQAF: subtask index, completion %, rationale, anomaly flag);
most accurate and expensive — influence against target-task rollouts (CUPID/ATHENA). Dashboard
choice: redundancy rate + per-source Vendi score continuously (cheap, catches collection-process
regressions like a stuck scripted policy immediately); precision/recall vs. real data and
task-relevance scoring as periodic batch jobs (before each training run).

**Follow-ups:** Why is embedding diversity alone insufficient for robot data? — dominated by nuisance
visual factors unless task-aware, ignores action structure. Low precision, high recall on sim data
tells you what? — sim covers real modes but generates unrealistic samples — fix simulator fidelity,
don't just collect more real data.

**Red flags:** uses "diversity" and "coverage" interchangeably; no redundancy or relevance metric
proposed.

**Teach yourself:** the precision/recall-for-distributions decomposition (fidelity vs. coverage)
recurs in GAN evaluation, dataset-shift detection, and sim-to-real validation (course L21 material's
SIMPLER-style paired sim/real checks).

**Difficulty:** junior/senior.

---

## Q12. When does a coreset selector lose to random sampling, and what's the catch in "5% coreset recovers 85–90% of performance"?

**Probed:** benchmark skepticism — this exact figure circulates on the interview circuit (cited via
a Label Studio blog on VLA data problems) and tests whether you'll push on methodology.

**Strong answer:** k-center greedy, CRAIG (submodular facility location on gradients), GLISTER
(bilevel on validation likelihood), Moderate coreset (distance to class centroid), GraNd/Forgetting
(hard-example) all approximate the full dataset's training signal with a subset. Benchmark evidence
(DeepCore, 2025 coreset survey) shows two patterns: at *moderate* pruning (50–70% kept), many
selectors barely beat random; at *aggressive* pruning (5–10%), hard-example selectors can
*underperform* random because they over-sample outliers/mislabeled points. Geometry methods
(k-center, CRAIG) hold up better at aggressive ratios but are slower — k-center greedy costs
O(|D|·k) distance evaluations (slowest in DeepCore benchmarks); GraNd's own selection cost is
substantial (~125 min CIFAR-scale, ~1.5 GPU-days ImageNet-1K on one A6000). On the 85–90% figure: I'd
want the methodology — which selector, upper-bound reference, and crucially whether it was
benchmarked against random at the *same* 5% budget. If random gets close too, the coreset framing is
doing less work than it sounds like. I'd cite it as a plausible headline but always run the random
control, and expect the gap to scale with how redundant the original dataset was — highly redundant
data (Q9) is exactly where an intelligent selector should beat random by a wide margin.

**Follow-ups:** First coreset method to try for robot demos? — Moderate coreset: cheap,
architecture-agnostic, avoids both failure modes. Submodular greedy guarantee? — (1−1/e)≈0.63;
CRAIG and BatchBALD both qualify. Embedding choice risk for CRAIG/k-center on robot data? — visual
coreset can silently discard rare actions, same as Q9.

**Red flags:** repeats 85–90% uncritically; can't name a method beyond "k-means"; unaware
hard-example selection can underperform random.

**Teach yourself:** always ask "compared to what baseline, at what budget, does it include plain
random at the same size?" — random is a genuinely strong baseline because smart selectors introduce
their own biases that sometimes cost more than they gain.

**Difficulty:** senior.

---

## Q13. You can afford 500 new teleop episodes next week. How do you decide what to collect?

**Probed:** translating active-learning theory into a concrete collection decision (JD: "design
scalable systems for collecting robot-generated data").

**Strong answer:** "Label" = an expensive demo/rollout; the decision is which environment/object/
scenario the next session should cover, not which existing unlabeled point to label. Combine two
signals (BADGE's insight — want both). **Uncertainty/disagreement**: ensemble/bootstrapped-value-
function disagreement on candidate scenes — the robotics analogue of BALD,
a(x)=H[y|x,D]−E_θH[y|x,θ], isolating epistemic uncertainty (model hasn't seen enough there) from
aleatoric (task is inherently ambiguous, e.g. multi-modal grasps) — spend budget closing epistemic
gaps. **Diversity/coverage**: k-center over scene embeddings, or BADGE directly — hallucinated
last-layer gradient gₓ=(p−e_ŷ)⊗h(x), norm encodes uncertainty, direction encodes content; seed
k-means++ on {gₓ} for a diverse, uncertain 500 with no extra hyperparameters. Weight against the Q10
scaling-law finding: new environments have far higher marginal value than more demos in an existing
one, so "cover a new environment/object" should dominate the acquisition function over "add to a
scene we already have" even before scoring uncertainty — coverage gaps are close to a free lunch.

**Follow-ups:** Disagreement without a full ensemble? — MC-dropout or a bootstrapped value/success
head, cheaper. Fixed workcells only, can't add new scenes? — shift target to
new object/fixture/lighting configs, diversity term does more work. Avoiding noise-chasing? —
cross-check disagreement against telemetry/smoothness red flags.

**Red flags:** pure uncertainty sampling with no diversity term (picks near-duplicate "hard"
scenes); ignores the scaling-law steer toward new environments.

**Teach yourself:** active learning's central tension is exploitation-of-uncertainty vs.
exploration-of-diversity; nearly every modern method (BADGE, BatchBALD) combines both, since either
alone collapses to a degenerate strategy.

**Difficulty:** senior.

---

## Q14. 0.31% corrupted episodes yield 98–99% backdoor success. How do you defend a curation pipeline?

**Probed:** security/robustness awareness on curation pipelines ingesting multi-operator or
external teleop data.

**Strong answer:** This figure (from a VLA data survey, cited via a secondary Label Studio summary —
direction plausible, exact number not independently re-verified) illustrates a general property:
gradient descent will happily fit a rare but perfectly consistent trigger→wrong-action pattern, and
aggregate BC loss on the clean 99.69% looks completely normal throughout training — corruption is
invisible to loss curves. Layered defense: **provenance/integrity** — every episode signed with
operator ID, session, hardware/firmware version, timestamp, so a compromised batch can be traced and
quarantined wholesale rather than searched for after the fact. **Statistical anomaly detection** —
self-influence (TracIn's own-gradient dot product, or Q1's IF applied to itself) flags corrupted
episodes, since an artificial trigger pattern tends to be unusually easy for the model to memorize;
DemInf-style MI can flag anomalously "too consistent" trigger-response pairs. **Slice-wise
evaluation** — track rollout success by operator/session/time window, not just an aggregate, so a
bad batch shows up as an anomalous slice instead of being averaged away. **Redundant collection** —
more than one operator/method per high-stakes scenario so no single source dominates. This connects
to the JD's cross-stage ownership: provenance has to be designed into *collection*, not bolted on at
curation time, since you can't retroactively attribute an episode that was never tagged.

**Follow-ups:** Would embedding dedup (Q9) catch this? — only incidentally, if poisoned episodes are
near-duplicates of each other; not a designed-for-purpose defense. Would self-influence catch it
before rollout eval? — often yes, corrupted episodes show up as self-influence outliers early.
Cost of mandatory signed provenance? — key-management overhead, can't accept anonymous crowdsourced
data — a reasonable trade for a company running its own fleet.

**Red flags:** dismisses the risk as unrealistic; proposes only aggregate-metric monitoring (exactly
what the attack evades).

**Teach yourself:** any signal built on aggregate statistics is blind to a small, consistent
adversarial subset by construction — you need outlier-consistency detectors (self-influence) or
fine-grained slicing (per-operator) that a concentrated bad batch can't hide inside.

**Difficulty:** staff.

---

## Q15. Physical Intelligence's RECAP keeps failed rollouts instead of discarding them. Walk through the mechanism and contrast it with hard filtering.

**Probed:** understanding the industry alternative to filter-based curation — using all experience
via a value function.

**Strong answer:** π*0.6/RECAP (Nov 2025): collect demos, deploy, log *everything* — autonomous
rollouts (success and failure) and expert interventions — train a **value function** over the
combined pool estimating expected future return per state-action, label every action with its
**advantage**, condition the VLA on advantage and ask for high-advantage actions at inference.
Explicit philosophy: "models generalize best when provided with a lot of data" — failures are kept
and labeled, not deleted, because a failure plus its correction is informative about what *not* to
do, which a successes-only hard-filtered dataset never sees. Results: espresso throughput 5→18+
successes/hour (3.5×), >90% success over 18h across 59 factory boxes, failure rate cut ≥2×. Contrast
with hard filtering (Demo-SCORE's classifier drop, CUPID's negative-influence filter): simpler and
cheaper (smaller dataset), but discards recovery information and requires the filter itself to be
trustworthy (Q2's proxy concern) — a wrong filtering call deletes data permanently. RECAP keeps
everything and changes *how* the model uses it, more robust to individual valuation errors, but
needs a live deployment loop and a maintained value function — heavier infrastructure, realistic
only once fleet-scale deployment exists. Maturity framing: early program (mostly teleop demos) → hard
filtering with cheap proxies is right; once a fleet generates deployment experience at scale →
advantage-conditioning becomes viable and strictly more data-efficient, since it stops discarding
the informative half of experience.

**Follow-ups:** What must the value function train on? — demos + rollouts + interventions together;
demos-only gives no failure signal. Relation to π0.5's ~100-environment finding? — different axis:
π0.5 is collection-time breadth for OOD generalization; RECAP is post-deployment use of experience —
a mature pipeline needs both. Risk of a miscalibrated value function early on? — the VLA could chase
a biased advantage signal; validate the value function against real rollout outcomes continuously.

**Red flags:** "just uses more data" with no advantage mechanism explained; doesn't recognize this
needs fleet-scale infrastructure.

**Teach yourself:** the curation-side echo of on-policy RL / DAgger-style aggregation (hw3's
HG-DAgger): train on the distribution the policy actually visits, including mistakes, using a value
estimate to say which of its own actions were good — richer supervision than a binary keep/discard
decision.

**Difficulty:** staff.

---

## 60-second cheat sheet

1. **Influence function:** I(z,z_test)=−∇L(z_test)ᵀH⁻¹∇L(z); removal ΔL≈−(1/n)I. Approximates the PBRF (Bae 2022), fragile in deep nets (Basu 2021).
2. **TracIn/TRAK/EK-FAC:** identity-Hessian checkpoint sums / randomly-projected one-step Newton / Kronecker-factored Gauss-Newton — TRAK is the best accuracy/cost point for curation.
3. **Data Shapley:** ψ=(1/n)Σⱼ Δⱼ, unique fair value, exact needs 2ⁿ trainings. Beta Shapley drops efficiency, weights small cardinalities (Beta(16,1)) where Var(Δⱼ)~O(j²ζ₁/n) is lowest.
4. **CUPID:** connects BC-loss influence to closed-loop return via the policy-gradient identity; <33% of RoboMimic data → SOTA; m≈100 sim/25 real rollouts, cost ≈ one training run.
5. **DemInf:** I(S;A)=H(A)−H(A|S), KSG k-NN on VAE latents, policy-free, +5–10% on RoboMimic; assumes success, greedy, rewards useless pauses.
6. **Re-Mix:** Group-DRO on excess loss + per-domain Gaussian action normalization + discretized cross-entropy + reference early stopping; +38% over uniform, +32% over hand-tuned RT-X.
7. **SemDeDup/D4:** cluster embeddings, keep least-prototypical member; 50% of LAION removed for ~0.5pp loss. Visual dedup can delete rare *actions* — dedup on (state,action-chunk) too.
8. **Data scaling laws:** power-law-ish in #environments/objects, not total demos; saturates ~50 demos/pair; 32 envs × 1 object × 50 demos → 85–92.5% success on unseen scenes.
9. **Coresets/AL:** k-center greedy (2-approx), CRAIG/BatchBALD (submodular, 1−1/e), BADGE (k-means++ on hallucinated gradients). Random is a strong baseline — always A/B against it.
10. **Industry closes the loop with rollouts:** RECAP advantage-conditions on all experience instead of hard-filtering (espresso 5→18+/h); validation loss is an unreliable proxy for rollout success (robomimic: 50–100% worse).

---

## Sources

- Koh & Liang 2017 — https://arxiv.org/abs/1703.04730
- Basu, Pope, Feizi 2021 — https://arxiv.org/abs/2006.14651
- Bae et al. 2022 — https://arxiv.org/abs/2209.05364
- Pruthi et al. 2020 (TracIn) — https://arxiv.org/abs/2002.08484
- Park et al. 2023 (TRAK) — https://arxiv.org/abs/2303.14186 , https://gradientscience.org/trak/
- Grosse et al. 2023 (EK-FAC) — https://arxiv.org/abs/2308.03296
- Kwon et al. 2024 (DataInf) — https://arxiv.org/abs/2310.00902
- Ghorbani & Zou 2019 (Data Shapley) — https://proceedings.mlr.press/v97/ghorbani19c/ghorbani19c.pdf
- Kwon & Zou 2022 (Beta Shapley) — https://proceedings.mlr.press/v151/kwon22a/kwon22a.pdf
- DeepCore — https://github.com/PatrickZH/DeepCore ; coreset survey 2025 — https://arxiv.org/pdf/2505.17799
- Sener & Savarese 2018 — https://github.com/ozansener/active_learning_coreset
- Moderate coreset — https://github.com/tmllab/2023_ICLR_Moderate-DS
- GLISTER — https://ar5iv.labs.arxiv.org/html/2012.10630
- BADGE — https://arxiv.org/abs/1906.03671
- BatchBALD — https://proceedings.neurips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html
- SemDeDup — https://arxiv.org/abs/2303.09540
- D4 — https://arxiv.org/abs/2308.12284
- DoReMi — https://arxiv.org/abs/2305.10429
- Re-Mix — https://arxiv.org/abs/2408.14037 , https://github.com/jhejna/remix
- robomimic study — https://arxiv.org/abs/2108.03298 , https://robomimic.github.io/study/
- Belkhale, Cui, Sadigh 2023 — https://arxiv.org/abs/2306.02437
- DemInf — https://arxiv.org/abs/2502.08623 , https://github.com/jhejna/demonstration-information
- Demo-SCORE — https://arxiv.org/abs/2503.03707
- CUPID — https://arxiv.org/abs/2506.19121 , https://cupid-curation.github.io/
- Data Scaling Laws — https://arxiv.org/abs/2410.18647 , https://data-scaling-laws.github.io/
- RINSE (2026) — https://arxiv.org/abs/2604.23000
- ATHENA (2026) — https://arxiv.org/abs/2606.16208
- Siemens DQAF (2026) — https://arxiv.org/abs/2605.26349
- Green-VLA / DataQA (2026) — https://arxiv.org/abs/2602.00919
- Vendi Score — https://arxiv.org/abs/2210.02410
- Improved precision/recall — https://github.com/kynkaat/improved-precision-and-recall-metric
- Physical Intelligence π*0.6 / RECAP — https://www.pi.website/blog/pistar06 , https://arxiv.org/abs/2511.14759
- Physical Intelligence π0.5 — https://www.pi.website/blog/pi05
- VLA data survey / coreset & poisoning numbers (secondary summary) — https://labelstud.io/blog/vla-robot-data-problem/

**Unverified:** the "0.31% corrupted episodes → 98–99% backdoor success" and "5% coreset recovers
85–90% of performance" figures come via a Label Studio blog summarizing a VLA data survey, not a
primary-source re-read — treat direction as plausible, exact numbers as approximate. No Agile
Robots-specific data-curation practices are claimed anywhere in this document.
