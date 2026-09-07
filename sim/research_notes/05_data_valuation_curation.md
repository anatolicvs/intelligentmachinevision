# 05 — Data Valuation and Curation for Robot Policies and ML Models

Research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
Scope: influence functions, Shapley-style valuation, TracIn/TRAK, coreset selection, active learning,
dataset distillation, embedding-based dedup, data-mixture optimization, demonstration quality for
imitation learning, coverage/diversity/redundancy metrics, data scaling laws, and how curation loops
are run at scale in industry. Compiled 2026-09-07 from web sources (URLs in Sections 2 and 6).
Anything not directly confirmed from a primary source is labeled "unverified" in Section 7.

---

## 1. Executive summary (10 bullets)

1. **Data valuation answers "what would the model do without this sample?"** The two dominant tool
   families are *counterfactual retraining* (leave-one-out, Data Shapley, datamodels) and
   *gradient-based approximations* (influence functions, TracIn, TRAK, DataInf, EK-FAC). The latter
   cost roughly one extra training run; the former cost hundreds to thousands of runs.
2. **Influence functions estimate the effect of up-weighting a training point via a
   Hessian-inverse-vector product** (Koh & Liang 2017). They are fragile for deep non-convex nets
   (Basu et al. 2021) and actually approximate the *proximal Bregman response function*, not true
   leave-one-out retraining (Bae et al. 2022) — but that is still good enough for ranking, mislabel
   detection and curation.
3. **For robot policies, loss-influence is not enough; you need influence on closed-loop return.**
   CUPID (CoRL 2025) links each demonstration to policy success by combining REINFORCE-style
   policy gradients with TRAK-based parameter influence, and trains state-of-the-art diffusion
   policies on RoboMimic with under 33% of the data. ATHENA (June 2026) scales the same idea to
   billion-parameter VLAs with a ~313x speed-up.
4. **Cheap, policy-free quality signals exist and work surprisingly well:** DemInf (RSS 2025) scores
   demonstrations by their contribution to the mutual information I(S;A) = H(A) − H(A|S) estimated
   with a k-NN (KSG) estimator on VAE latents; smoothness metrics (spectral arc length, jerk) and
   telemetry checks (joint-limit saturation, gripper chatter, stalls) catch bad teleop episodes at
   collection time.
5. **Diversity beats volume in imitation learning.** Data Scaling Laws (Lin et al., ICLR 2025 oral):
   generalization follows an approximate power law in the number of environments and objects; ~50
   demos per environment-object pair saturate; 32 environments x 1 object x 50 demos, collected by
   4 people in one afternoon with UMI, gives 85–92% success on unseen objects in unseen rooms.
6. **Mixture weights matter as much as filtering.** Re-Mix (Hejna et al. 2024) adapts DoReMi's
   group-DRO on *excess* BC loss to robot data (per-domain Gaussian action normalization,
   discretized actions, aggressive early stopping) and beats uniform weighting by 38% and the
   hand-tuned RT-X mix by 32%; a 25% Re-Mix subset of Bridge/OpenX trains competitive policies.
7. **Semantic dedup is the cheapest large win at web scale:** SemDeDup removes 50% of LAION-440M
   with ~0.5 pp ImageNet zero-shot loss and halves training time; D4 (MinHash → SemDeDup → SSL
   prototypes) gives ~20% compute savings and up to +2% downstream for 6.7B LLMs. Caveat for
   robotics: visual-embedding dedup ignores actions.
8. **Coreset and active-learning selectors are proxies for the same objective** — cover the
   distribution while preferring informative points: k-center greedy (2-approx to k-center), CRAIG
   (submodular facility location on gradients), GLISTER (bilevel on validation loss), Moderate
   coreset (median distance to class centroid), BALD/BatchBALD (mutual information with parameters),
   BADGE (k-means++ on hallucinated last-layer gradients). Random selection remains a strong
   baseline at moderate pruning ratios.
9. **Industry closes the loop with rollouts, not just offline scores.** Physical Intelligence's
   π*0.6/RECAP labels *all* experience (demos, autonomous rollouts, expert interventions) with a
   learned value function and conditions the VLA on advantage rather than discarding failures
   (espresso throughput 5 → 18+/h, >90% success over 18 h). Tesla's data engine uses fleet
   triggers + shadow mode to mine rare cases. Google DeepMind trained Gemini Robotics on thousands
   of hours from an ALOHA-2 fleet collected over 12 months.
10. **Systems view for the interview:** the collection decision (which environments/objects,
    which operators) sets the diversity ceiling; curation (dedup, quality filtering, mixture
    weights) sets the effective sample efficiency; and evaluation rollouts are both the ground
    truth for valuation (CUPID, Demo-SCORE) and the most expensive resource — so budget them and
    feed their labels back into the next collection round.

---

## 2. Key facts with source URLs

### 2.1 Influence functions and gradient-based attribution
- Koh & Liang (ICML 2017) introduce influence functions for ML with only gradient and
  Hessian-vector-product oracle access; I_up,params(z) = −H^{-1} ∇_θ L(z, θ̂).
  https://arxiv.org/abs/1703.04730 , https://proceedings.mlr.press/v70/koh17a.html
- Basu, Pope, Feizi (ICLR 2021) "Influence Functions in Deep Learning Are Fragile": accurate for
  shallow nets, often erroneous for deep nets; weight decay improves estimates; accuracy varies
  strongly by test point. https://arxiv.org/abs/2006.14651
- Bae et al. (NeurIPS 2022) "If Influence Functions are the Answer, Then What is the Question?":
  practical IF estimates match the proximal Bregman response function (PBRF), not
  leave-one-out retraining — still useful for finding influential/mislabeled examples.
  https://arxiv.org/abs/2209.05364
- Pruthi et al. (NeurIPS 2020) TracIn: sum over checkpoints of learning-rate-weighted gradient dot
  products; Hessian replaced by identity; layer cherry-picking for scale.
  https://arxiv.org/abs/2002.08484
- Park, Georgiev, Ilyas, Leclerc, Madry (ICML 2023) TRAK: linearize model output, random
  Gaussian projection (Johnson–Lindenstrauss), 2–3 orders of magnitude cheaper than comparably
  effective methods; BERT attribution in 17 h vs 125 GPU-days for retraining-based methods;
  evaluated with the linear datamodeling score (LDS).
  https://arxiv.org/abs/2303.14186 , https://gradientscience.org/trak/ , https://github.com/MadryLab/trak
- Grosse et al. (Anthropic, 2023) scale influence functions to 810M/6.4B/22B/52B LLMs with EK-FAC,
  TF-IDF pre-filtering and query batching; influence is sparse, becomes more abstract with scale,
  and collapses when key-phrase order is flipped. https://arxiv.org/abs/2308.03296
- Kwon et al. (ICLR 2024) DataInf: closed-form inverse of (λI + rank-one) terms by swapping
  inversion and averaging; orders of magnitude faster on RoBERTa-large, Llama-2-13B-chat,
  Stable Diffusion v1.5 with LoRA. https://arxiv.org/abs/2310.00902 , https://github.com/ykwon0407/DataInf

### 2.2 Shapley-style valuation
- Ghorbani & Zou (ICML 2019) Data Shapley: average marginal contribution across all cardinalities.
  https://proceedings.mlr.press/v97/ghorbani19c/ghorbani19c.pdf , https://github.com/amiratag/DataShapley
- Kwon & Zou (AISTATS 2022) Beta Shapley: drop the efficiency axiom → semivalue with
  Beta(α,β)-shaped cardinality weights; Beta(16,1) emphasizes small subsets and wins on noisy-label
  detection (verified from the PDF: Eq. 3–5 and Fig. 1–3; signal-to-noise of marginal
  contributions decays with cardinality as Var ~ O(j²ζ₁/n)).
  https://proceedings.mlr.press/v151/kwon22a/kwon22a.pdf

### 2.3 Coresets, active learning, distillation
- DeepCore library/benchmark (Guo, Zhao, Bai 2022) groups methods into geometry (CD, Herding,
  k-Center Greedy), uncertainty (least confidence, entropy, margin), error/loss (Forgetting,
  GraNd), decision boundary (Cal, DeepFool), gradient matching (CRAIG, GradMatch), bilevel
  (GLISTER) and submodular (Graph Cut, Facility Location). https://github.com/PatrickZH/DeepCore
- 2025 coreset survey: Random/Forgetting/GradMatch/Herding/CRAIG are cheapest; k-Center Greedy and
  DeepFool much slower; GraNd costs 125 min on CIFAR-scale and ~1.5 days on ImageNet-1K on one
  RTX A6000. https://arxiv.org/pdf/2505.17799
- Sener & Savarese (ICLR 2018): active learning as k-center; greedy gives a 2-approximation.
  https://github.com/ozansener/active_learning_coreset
- Moderate coreset (Xia et al., ICLR 2023): keep samples whose distance to the class centroid is
  closest to the class median. https://github.com/tmllab/2023_ICLR_Moderate-DS
- GLISTER (Killamsetty et al., AAAI 2021): bilevel subset selection maximizing validation
  log-likelihood. https://ar5iv.labs.arxiv.org/html/2012.10630
- BADGE (Ash et al., ICLR 2020): k-means++ seeding on hallucinated last-layer gradients;
  no hyper-parameters. https://arxiv.org/abs/1906.03671
- BatchBALD (Kirsch et al., NeurIPS 2019): joint mutual information of a batch with parameters,
  submodular, greedy (1−1/e). https://proceedings.neurips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html
- Dataset distillation surveys: families = meta-model matching, gradient matching, trajectory
  matching, distribution matching; scalability to ImageNet-1K/21K is the current frontier.
  https://arxiv.org/abs/2502.05673 , https://github.com/Guang000/Awesome-Dataset-Distillation

### 2.4 Dedup and mixtures
- SemDeDup (Abbas et al. 2023): CLIP embeddings, k-means with 50,000 clusters (LAION) / 11,000
  (C4, OPT-125M last-token embedding); in each near-duplicate group keep the item with the
  *lowest* cosine similarity to the centroid; 50% of LAION has a duplicate at ε=0.03 and 30% at
  ε=0.00095; removing 50% costs ~0.47 pp ImageNet and halves training time; C4: 10–15% less
  compute for equal performance. https://arxiv.org/abs/2303.09540 , https://ar5iv.labs.arxiv.org/html/2303.09540
- D4 (Tirumala et al. 2023): MinHash → SemDeDup → SSL prototypes; 20% efficiency gain and up to
  +2% average accuracy over 16 tasks at 6.7B; smart repetition of curated data beats fresh random
  data. https://arxiv.org/abs/2308.12284
- DoReMi (Xie et al., NeurIPS 2023): 280M proxy with Group DRO sets domain weights for an 8B model;
  on The Pile, +6.5 pp average few-shot accuracy and baseline accuracy reached with 2.6x fewer
  steps. https://arxiv.org/abs/2305.10429
- Re-Mix (Hejna, Bhateja, Jiang, Pertsch, Sadigh 2024): verified from PDF — Bridge V2 split into 32
  scene domains (50k demos), RT-X mix = 11 OpenX datasets (350k demos); ResNet-50 encoder, discrete
  MLP head for the reference/DRO model, diffusion head for final policies, 400k steps on TPUs;
  10 trials/task, 500+ real trials; Re-Mix +38% over uniform and +32% over human RT-X weights;
  human weights only +6% over uniform; Toto up-weighted >4x, Kuka and Cable-Routing down-weighted;
  25% subsets keep competitive performance. https://arxiv.org/abs/2408.14037 , https://github.com/jhejna/remix

### 2.5 Demonstration quality and curation for imitation learning
- Mandlekar et al. (CoRL 2021) robomimic study: 6 algorithms, 5 sim + 3 real tasks; PH = 200 demos
  from one operator, MH = 300 demos from six operators; lessons: history (BC-RNN/HBC) helps, best
  validation-loss checkpoint is 50–100% worse than best rollout checkpoint, removing the wrist
  camera costs 10–45%, removing pixel-shift augmentation drops Can from 73.3% to 26.7%, offline RL
  (BCQ/CQL/IRIS) struggles on human data, quality and size matter more for Square/Transport.
  https://arxiv.org/abs/2108.03298 , https://robomimic.github.io/study/
- Belkhale, Cui, Sadigh (NeurIPS 2023) "Data Quality in Imitation Learning": formalize quality via
  *action divergence* and *transition diversity* through the lens of distribution shift.
  https://arxiv.org/abs/2306.02437
- Hejna et al. (RSS 2025) DemInf: per-trajectory average pointwise MI, KSG k-NN estimator on VAE
  latents with k ∈ {5,6,7}; +5–10% on RoboMimic and wins on real ALOHA/Franka; InfoNCE/MINE have
  higher variance on 50–300-demo datasets. https://arxiv.org/abs/2502.08623 , https://github.com/jhejna/demonstration-information
- Chen et al. (2025) Demo-SCORE: train on all demos → roll out several checkpoints → train a
  tiny success/failure classifier (2 hidden layers x 8 units, cross-validated across checkpoints)
  → drop demos the classifier flags; +15–35% success. https://arxiv.org/abs/2503.03707
- Agia et al. (CoRL 2025) CUPID: performance influence Ψ_π-inf via policy-gradient identity, TRAK
  backend; m=100 sim / 25 real rollouts; <33% of data yields SOTA diffusion policies; +38% on
  Figure-8 rope task; ≥90% on Transport MH with 33% data. https://arxiv.org/abs/2506.19121 ,
  https://cupid-curation.github.io/ , https://github.com/agiachris/cupid
- Lin/Hu et al. (ICLR 2025 oral) Data Scaling Laws: UMI + Diffusion Policy; 32 objects, 32
  environments, 120 demos each in the scaling sweeps; >40k demos, >15k rollouts; recipe = 32
  env-object pairs x 50 demos; success 85.0/92.5/87.5/90.0% (Pour Water / Mouse Arrangement / Fold
  Towels / Unplug Charger) in unseen environments with unseen objects.
  https://arxiv.org/abs/2410.18647 , https://data-scaling-laws.github.io/
- Kulkarni, Dhar, Cui (Apr 2026) RINSE smoothness metrics: Spectral Arc Length and
  Trajectory-Envelope Distance; +16% success with 1/6 of RoboMimic data; +20% with half the data on
  a real robot; Spearman ρ ≥ 0.89 with learned domain weights. https://arxiv.org/abs/2604.23000
- Xu et al. (Jun 2026) ATHENA: Kronecker-structured projections + rank-r random truncated Hessian
  inverse; ~313x faster influence for billion-parameter VLAs; 50% (sim) / 66.7% (real) of demos
  match full-data fine-tuning over 50 tasks. https://arxiv.org/abs/2606.16208
- Narayanan et al. (Siemens, May 2026) DQAF: per-episode telemetry metrics (action-range
  saturation, log-dimensionless jerk, gripper chatter, static fraction) fused with VLM subtask
  progress and an LLM feedback generator; Unitree G1 + Meta Quest hand tracking; pilot with 3
  novice operators on 2 tasks. https://arxiv.org/abs/2605.26349

### 2.6 Diversity / coverage metrics
- Vendi Score (Friedman & Dieng, TMLR 2023): exp of Shannon entropy of the eigenvalues of the
  trace-normalized kernel matrix; reference-free; = 1 if all identical, = n if all orthogonal.
  https://arxiv.org/abs/2210.02410
- Improved Precision/Recall (Kynkäänniemi et al., NeurIPS 2019): k-NN manifold membership test;
  precision = fidelity, recall = coverage. https://github.com/kynkaat/improved-precision-and-recall-metric
- Green-VLA (Feb 2026) DataQA pipeline: multi-stage episode filtering (missing cameras/frames,
  length, motion-activity thresholds), visual diversity via DINOv3 features, state-space diversity
  via Frobenius norm of the state covariance. https://arxiv.org/abs/2602.00919

### 2.7 Industry practice
- Physical Intelligence π*0.6 / RECAP (Nov 2025): value function over demos + autonomous rollouts +
  interventions; advantage-conditioned VLA; espresso 5 → 18+ successes/h (3.5x), >90% success
  during 18 h; 59 factory boxes; failure rates cut 2x or more.
  https://www.pi.website/blog/pistar06 , https://arxiv.org/abs/2511.14759
- Physical Intelligence π0.5: ~400 h mobile-manipulation data; performance approaches an
  in-distribution baseline after about 100 training environments; web data gives the largest OOD
  boost. https://www.pi.website/blog/pi05
- Google DeepMind Gemini Robotics (2025): thousands of hours of teleop from a fleet of ALOHA 2
  robots over 12 months, thousands of tasks. https://arxiv.org/html/2503.20020v1
- Tesla data engine: fleet triggers + shadow mode + retrain + OTA; "over 200 triggers" reported
  (secondary sources). https://kargarisaac.medium.com/active-learning-data-selection-data-auto-labeling-and-simulation-in-autonomous-driving-part-4-dc985e2c83f9 ,
  https://arxiv.org/html/2401.12888v1
- NVIDIA NeMo Curator (per Pebblous report citing NVIDIA blogs): embedding dedup/clustering of
  20M hours of video in two weeks on Blackwell GPUs. https://blog.pebblous.ai/report/robot-data-curation-closed-loop-gap/en/

---

## 3. Concepts explained

### 3.1 Influence functions (Koh & Liang 2017)
Setup: θ̂ = argmin_θ (1/n) Σ_i L(z_i, θ). Up-weight one training point z by ε:
θ̂_{ε,z} = argmin (1/n) Σ_i L(z_i, θ) + ε L(z, θ). A first-order expansion gives

- **Parameter influence:** I_up,params(z) = dθ̂_{ε,z}/dε |_{ε=0} = −H_θ̂^{-1} ∇_θ L(z, θ̂),
  with H_θ̂ = (1/n) Σ_i ∇²_θ L(z_i, θ̂).
- **Loss influence on a test point:** I_up,loss(z, z_test) = −∇_θ L(z_test, θ̂)^T H_θ̂^{-1} ∇_θ L(z, θ̂).
- **Removing z** corresponds to ε = −1/n, so ΔL(z_test) ≈ −(1/n) I_up,loss(z, z_test).

Computation: never form H. Solve H v = ∇L(z_test) with conjugate gradient or the LiSSA stochastic
recursion using Hessian-vector products (one extra backward pass each), then take dot products with
per-example gradients. Add damping λI because H is indefinite for non-convex nets.

Practical caveats: (i) non-convexity makes H^{-1} ill-defined — estimates are fragile for deep nets,
depend on weight decay and on which test point you probe (Basu 2021); (ii) what you actually get is
the PBRF — the response of the model when it is *fine-tuned* from θ̂ with a proximity penalty (Bae
2022), which is fine for ranking and mislabel detection but not for predicting retraining outcomes;
(iii) group effects are non-additive: summing single-point influences over a large subset over- or
under-estimates the real effect of removing it; (iv) cost scales with the number of test points x
IHVP solves; for a robot dataset of thousands of demos and a diffusion policy the cost is comparable
to a training run (CUPID authors say exactly this).

### 3.2 TracIn (Pruthi 2020)
Drop the Hessian, trace the optimizer instead. With checkpoints θ_{t_1..t_C} and learning rates η_i:
TracInCP(z, z') = Σ_{i=1}^{C} η_i ∇L(θ_{t_i}, z) · ∇L(θ_{t_i}, z').
Intuition: how much did every SGD step that visited z reduce the loss on z'? Self-influence
TracIn(z, z) is a strong mislabel/outlier detector. Cheap (gradients only) but needs saved
checkpoints and is sensitive to which checkpoints are used.

### 3.3 TRAK (Park et al. 2023)
Linearize the model output f (for classification the logit margin log(p/(1−p))) around the trained
weights and randomly project gradients: φ(z) = P^T ∇_θ f(z; θ*), P ∈ R^{p x k} Gaussian.
Stack training features into Φ; the attribution of training point i for target z is
τ(z)_i = φ(z)^T (Φ^T Φ)^{-1} φ(z_i) · (1 − p_i), averaged over M independently trained models.
Interpretation: a kernel-regression / one-step-Newton estimate in the projected gradient space
(the "after kernel"). Evaluated by the linear datamodeling score (LDS, correlation between
predicted and actual re-training outcomes on random subsets). Reported ~100x cheaper than methods
of comparable accuracy. CUPID and ATHENA use TRAK-style estimators for robot policies.

### 3.4 EK-FAC influence for LLMs (Grosse et al. 2023)
Replace H by the Gauss-Newton Hessian G and approximate it block-diagonally per layer with K-FAC,
G_l ≈ A_l ⊗ S_l (covariance of layer inputs ⊗ covariance of output gradients). EK-FAC keeps the
Kronecker eigenbasis but re-fits the eigenvalues to the true gradient variances, then
(G + λI)^{-1} v is a cheap eigen-space rescaling. Together with TF-IDF pre-filtering of candidate
training sequences and batching many queries, this scales to 52B parameters. Findings: influence is
sparse (a handful of sequences dominate), larger models are influenced by semantically related
reasoning rather than keyword overlap, and influence collapses when the word order of a key phrase is
flipped — a reminder that influence tracks surface statistics as much as "understanding".

### 3.5 DataInf (Kwon et al. 2024)
For a layer with per-example gradients v_i (small when using LoRA), approximate
(λI + (1/n) Σ_i v_i v_i^T)^{-1} ≈ (1/n) Σ_i (λI + v_i v_i^T)^{-1} = (1/n) Σ_i (1/λ)(I − v_i v_i^T /(λ + ‖v_i‖²)).
The swap of "inverse of average" to "average of inverses" is exact in rank-one form
(Sherman–Morrison), so influence becomes a closed-form sum of dot products. The approximation
error grows with layer width, which is why it is a good match for parameter-efficient fine-tuning
(LoRA adapters of a VLA) and less so for full fine-tuning.

### 3.6 Data Shapley and Beta Shapley
Let U(S) be the utility (e.g. validation accuracy, or robot success rate) of a model trained on
subset S. Marginal contribution at cardinality j:
Δ_j(z*) = (1/C(n−1, j−1)) Σ_{S ⊆ D\{z*}, |S| = j−1} [U(S ∪ {z*}) − U(S)].
- **Data Shapley:** ψ_shap(z*) = (1/n) Σ_{j=1}^{n} Δ_j(z*) — equal weight on every cardinality;
  unique value satisfying linearity, null player, symmetry, efficiency (Σ ψ = U(D)).
- **Leave-one-out:** Δ_n(z*) = U(D) − U(D \ {z*}); Cook's distance is the squared-norm analogue.
- **Beta Shapley:** drop efficiency → semivalue ψ_semi(z*) = (1/n) Σ_j C(n−1, j−1) w(j) Δ_j(z*)
  with w^{(n)}_{α,β}(j) = n · Beta(j+β−1, n−j+α) / Beta(α, β). (α,β) = (1,1) recovers Data Shapley;
  α ≥ β = 1 (e.g. Beta(16,1)) emphasizes small cardinalities where the signal-to-noise ratio of Δ_j
  is highest (Var(Δ_j) ~ O(j² ζ₁ / n), and clean vs noisy points become indistinguishable for
  j > ~150 out of 200 in the paper's experiments); Beta(1,β) with large β approaches LOO.
- **Cost:** exact computation needs 2^n trainings; Monte-Carlo permutation sampling needs on the
  order of hundreds to thousands of re-trainings, so it is only feasible with cheap surrogate
  utilities (KNN-Shapley is exact in O(n log n) for a k-NN utility) or for small demo sets. For
  robot demos the utility (success rate) requires rollouts, which makes exact Shapley impractical
  beyond toy scales — CUPID's influence-on-return is the tractable substitute.

### 3.7 Coreset selection
Goal: choose S ⊂ D, |S| = k, such that training on S approximates training on D.
- **k-center greedy (Sener & Savarese 2018):** iteratively add x* = argmax_{x ∈ D\S} min_{s ∈ S} d(x, s)
  in feature space; 2-approximation to the NP-hard k-center problem; cost O(|D| · k) distance
  evaluations, which is why it is the slowest method in DeepCore-style benchmarks; ignores labels.
- **CRAIG (Mirzasoleiman et al. 2020):** find S and weights γ minimizing
  Σ_i min_{j ∈ S} ‖∇ℓ_i − ∇ℓ_j‖ — the full gradient is approximated by a weighted subset gradient;
  this is a facility-location problem, submodular, so greedy gets a (1 − 1/e) guarantee; γ_j = size
  of the cluster assigned to j; in practice uses last-layer gradients per class.
- **GLISTER (Killamsetty et al. 2021):** bilevel: argmax_{|S| ≤ k} Σ_{val} log p(y | x; θ*(S)) with
  θ*(S) = argmin_θ Σ_{S} L; a one-step Taylor approximation of the inner problem turns the outer
  problem into a greedy selection that is robust to label noise and class imbalance.
- **Moderate coreset (Xia et al. 2023):** score = distance to class centroid in embedding space;
  keep points whose score is closest to the class median — drops both redundant easy points near
  the centre and outliers far away; embarrassingly cheap and transfers across architectures.
- **Submodular selection:** facility location F(S) = Σ_i max_{j ∈ S} sim(i, j), graph cut, log-det
  (DPP-like); all admit greedy (1 − 1/e) with lazy evaluation.
- **Caveat:** benchmark evidence (DeepCore, later surveys) shows that at moderate pruning
  ratios many selectors barely beat random sampling, and at aggressive ratios "hard-example"
  selectors (GraNd, Forgetting) can underperform random because they over-sample outliers.
  For robot data the embedding choice (visual features vs. state-action features) decides what
  "coverage" means — visual coresets can throw away rare *actions*.

### 3.8 Active learning
- **Uncertainty:** entropy H[p(y|x)], margin p₁ − p₂, least confidence 1 − p₁.
- **BALD:** a(x) = H[y | x, D] − E_{θ ~ p(θ|D)} H[y | x, θ] — the mutual information between the label
  and the parameters; the second term removes aleatoric noise so BALD prefers points where models
  *disagree* rather than points that are intrinsically ambiguous; estimated with MC-dropout or
  ensembles.
- **BatchBALD:** I[y_1, …, y_B ; θ] for the whole batch; submodular → greedy (1 − 1/e); avoids
  picking B near-identical high-BALD points.
- **BADGE:** for each unlabeled x compute the hallucinated last-layer gradient with the predicted
  label ŷ = argmax p: g_x = (p − e_ŷ) ⊗ h(x) (softmax minus one-hot, outer product with the
  penultimate feature); its norm encodes uncertainty and its direction encodes content; seed
  k-means++ on {g_x} to pick B points — diverse *and* uncertain with no hyper-parameters.
- **Robotics translation:** "labels" are expensive demonstrations or rollouts. Uncertainty =
  ensemble disagreement of the policy or of a value function on candidate states/scenes;
  diversity = k-center over scene embeddings; the acquisition target is "which environment/object
  should the next teleop session cover" (cf. the scaling-law finding that new environments are
  worth more than more demos in the same environment).

### 3.9 Dataset distillation (context only)
Synthesize a tiny dataset whose training dynamics match the full dataset: gradient matching
(match ∇θ L on synthetic vs real per step), trajectory matching (match parameter trajectories over
many steps), distribution matching (match feature moments, no bilevel), meta-model matching
(unroll training and back-propagate through it). Strong on CIFAR/ImageNet subsets, still immature at
ImageNet-1K/21K scale; no established results for sequential robot demonstrations (the bilevel cost
with rollouts-based utility is prohibitive), so treat it as a research direction, not a tool.

### 3.10 Semantic dedup and diversification
- **SemDeDup:** embed (CLIP for images, last-token OPT-125M for text) → k-means (50k clusters on
  LAION-440M, 11k on C4) → within each cluster compute pairwise cosine similarity → in each group
  with similarity ≥ 1 − ε keep the example with the lowest similarity to the centroid, drop the
  rest. 50% of LAION images have a semantic duplicate at ε = 0.03; removing 50% costs ~0.47 pp
  ImageNet zero-shot and halves training time. For text the gain is smaller (10–15% compute).
- **D4:** MinHash exact-ish dedup → SemDeDup → SSL prototypes (remove the most prototypical
  members of each k-means cluster to diversify) → 20% efficiency and up to +2% downstream at
  6.7B; repeating a curated subset beats adding random fresh data in the data-constrained regime.
- **Robotics caveat (Re-Mix authors):** visual embeddings do not capture the sequential/action
  structure; two episodes can be visual near-duplicates while containing different recovery
  behaviours, and an autonomous "success-filtered" dataset can be visually diverse but have poor
  action quality. Dedup on (state, action-chunk) embeddings or on trajectory-level VAE latents
  (as in DemInf) rather than on frames.

### 3.11 Data mixture optimization: DoReMi → Re-Mix
DoReMi: train a small reference model on the uniform mixture, then a proxy model with Group DRO
that maximizes the worst-domain *excess loss* ℓ_proxy − ℓ_ref; α is updated by exponentiated
gradient each step and averaged; the averaged α re-weights the data for the large model.
Re-Mix objective (verified, Eq. 3 of the paper):
min_θ max_{α ∈ Δ^k} Σ_{i=1}^{k} α_i [ (1/|D_i|) Σ_{(s,a) ∈ D_i} ( −log π_θ(a|s) + log π_ref(a|s) ) ].
Excess loss up-weights domains the policy *can still improve on* and down-weights both trivial
domains (easy to fit) and hopeless ones (high loss for both). Robotics fixes: (1) Gaussian-normalize
actions *per domain* — otherwise units/ranges make loss magnitudes incomparable (toy experiment:
bounds normalization gives the noise domain α = 0.943, Gaussian gives it 0.158); (2) discretize
actions via binning so the loss is a proper cross-entropy rather than an L2/diffusion upper bound
that is not comparable across domains; (3) aggressive early stopping on the reference model because
10–100k-demo datasets are memorized quickly, which would zero out the excess loss. Results: +38%
over uniform, +32% over human RT-X weights; Toto (multi-modal pouring actions) up-weighted >4x;
Kuka (autonomous, success-filtered, lower action quality) down-weighted; 25% subsets remain
competitive.

### 3.12 Demonstration quality for imitation learning
- **What matters (robomimic):** operator skill (PH > MH), history-dependence, wrist camera,
  random-crop augmentation, and — crucially for evaluation design — checkpoint selection by
  rollouts (the best-validation-loss checkpoint is 50–100% worse than the best rollout checkpoint).
- **Belkhale et al. formalization:** a dataset is high quality if it keeps the learned policy in
  distribution; two axes are *action divergence* (expert multi-modality/noise the policy cannot
  match at a state) and *transition diversity* (stochasticity of dynamics that spreads the state
  distribution).
- **DemInf:** I(S;A) = H(A) − H(A|S). H(A) rewards *diverse* actions (coverage), H(A|S) penalizes
  actions that are unpredictable given the state (noise, hesitation, operator idiosyncrasy).
  Trajectory score S(τ) = (1/T) Σ_t î(s_t, a_t) using the KSG k-NN estimator on VAE latents
  (k = 5,6,7 averaged) because InfoNCE/MINE need orders of magnitude more samples. Limitations:
  greedy (removing demos changes the distribution), assumes every demo is a success, can reward
  predictable-but-useless pauses.
- **Demo-SCORE:** use online rollouts as ground truth; a classifier that separates successful from
  failed *rollouts* transfers to demos and flags those that look like failures. Needs rollouts but
  no Hessians; +15–35%.
- **CUPID:** action influence Ψ_a-inf((s',a'),(s,a)) = −∇_θ log π_θ(a'|s')^T H_bc^{-1} ∇_θ ℓ(s,a; π_θ);
  performance influence Ψ_π-inf(ξ) = dJ(π_θ)/dε = −∇_θ J^T H_bc^{-1} ∇_θ ℓ_traj(ξ), expanded with the
  policy-gradient identity into E_τ[ (R(τ)/H) Σ_{(s',a') ∈ τ} Σ_{(s,a) ∈ ξ} Ψ_a-inf ] with returns
  R ∈ {−1, +1} from m rollouts. Filter demos with negative Ψ_π-inf; select new demos with the
  highest. High variance with few rollouts, but only the ranking matters. Cost ≈ one training run.
- **Smoothness / telemetry (2026):** spectral arc length, log-dimensionless jerk
  LDLJ = log(T³/v_max² ∫‖x⃛‖² dt), gripper chatter rate, static fraction, joint-limit saturation —
  all computable at collection time with no policy in the loop.

### 3.13 Coverage, diversity, redundancy metrics
- **Embedding spread:** mean pairwise distance, trace of the embedding covariance, or the Frobenius
  norm of the robot-state covariance (Green-VLA); cheap, but dominated by nuisance factors
  (lighting) unless the embedding is task-aware.
- **Vendi score:** with kernel matrix K (K_ii = 1) and eigenvalues λ_i of K/n,
  VS = exp(−Σ_i λ_i log λ_i) = "effective number of distinct samples"; 1 ≤ VS ≤ n; reference-free;
  the kernel choice (CLIP/DINO for images, VAE latents for trajectories) defines the notion of
  diversity. Cost O(n³) naive; use Nyström or per-cluster computation at scale.
- **Precision/recall for distributions:** with k-NN radius manifolds, f(φ, Φ) = 1 iff some
  φ' ∈ Φ has ‖φ − φ'‖ ≤ ‖φ' − NN_k(φ', Φ)‖; precision = fraction of generated/candidate samples
  inside the reference manifold (fidelity), recall = fraction of reference samples inside the
  candidate manifold (coverage). Use it to compare a synthetic/sim dataset (candidate) against
  real deployment data (reference): low recall = missing modes; low precision = unrealistic
  samples.
- **Redundancy:** fraction of samples with a near-duplicate at cosine ≥ 1 − ε (SemDeDup's
  statistic), or the ratio VS/n.
- **Task relevance:** VLM-based subtask progress and anomaly flags per episode (DQAF: structured
  output (subtask index, completion %, rationale, anomaly)); retrieval scores against a language
  description of the target task; CUPID/ATHENA influence against target-task rollouts is the
  strongest but most expensive relevance signal.

### 3.14 Data scaling laws for imitation learning (Lin et al. 2025)
Single-task Diffusion Policy trained from UMI hand-held gripper data. Sweeps: 1–32 objects in one
environment, 1–32 environments with one object, and joint; 120 demos per object/environment in the
sweeps. Findings: (1) generalization to new objects, new environments, or both scales approximately
as a power law in the number of objects/environments (fits and correlation coefficients reported per
figure); (2) beyond ~50 demos per environment-object pair, extra demos in the same setting add
little; (3) the recommended recipe — many environments, a single unique object per environment, ~50
demos each — yields 85–92.5% success in 8 unseen evaluation environments with unseen objects from
one afternoon of collection by four people. Systems implication: budget collection *by number of
distinct environments/objects*, not by hours, and use curation to stop redundant same-scene demos
early.

### 3.15 Curation loops at scale (industry)
- **Physical Intelligence (RECAP):** collect demos → deploy → log autonomous rollouts and expert
  interventions → train a value function on all of it → label actions with advantage → condition
  the VLA on "high advantage" at inference. No hard filtering: "models generalize best when
  provided with a lot of data", so failures are kept and labeled. π0.5 shows the coverage side:
  ~100 distinct homes brings a mobile manipulator close to in-distribution performance.
- **Google DeepMind:** fleet-scale teleop (ALOHA 2, 12 months, thousands of hours, thousands of
  tasks) co-trained with web/VQA/embodied-reasoning data; recent Siemens work uses Gemini models
  as the VLM judge for episode quality.
- **Tesla:** fleet "triggers" (rule/model-based detectors, reported at 200+) mine rare
  scenarios; shadow mode compares the candidate model with the driver; snapshots are labeled,
  models retrained and pushed OTA — the canonical trigger → collect → label → train → deploy loop.
- **NVIDIA:** NeMo Curator does embedding-based dedup/clustering of video at 20M-hour scale for
  Cosmos/GR00T; note (Pebblous) that this is preprocessing, not closed-loop, execution-feedback
  curation.
- **Open-source tooling:** HuggingFace `score_lerobot_episodes` for episodic checks (visual
  clarity, motion artifacts, robot health, idle time) — cited in the Siemens paper.

---

## 4. Numbers worth remembering

| Quantity | Value | Source |
|---|---|---|
| Koh & Liang removal correction | ΔL(z_test) ≈ −(1/n)·I_up,loss | arXiv 1703.04730 |
| Beta Shapley recommended prior | Beta(16,1); Beta(1,1) = Data Shapley | AISTATS 2022 |
| Marginal-contribution variance growth | O(j² ζ₁ / n) with cardinality j | Beta Shapley Thm 1 |
| TRAK vs retraining on BERT | 17 h vs 125 GPU-days | gradientscience.org/trak |
| EK-FAC influence largest model | 52B parameters | arXiv 2308.03296 |
| GraNd selection cost | 125 min (CIFAR-scale), ~1.5 GPU-days ImageNet-1K on one A6000 | arXiv 2505.17799 |
| k-center greedy guarantee | 2-approximation | Sener & Savarese 2018 |
| Greedy submodular guarantee | 1 − 1/e ≈ 0.63 | CRAIG / BatchBALD |
| SemDeDup LAION clusters / dup rate | 50,000 clusters; 50% dup at ε = 0.03 | arXiv 2303.09540 |
| SemDeDup LAION pruning | −50% data, −0.47 pp ImageNet, 2x faster | arXiv 2303.09540 |
| D4 at 6.7B | ~20% efficiency, up to +2% avg over 16 tasks | arXiv 2308.12284 |
| DoReMi | 280M proxy → 8B; +6.5 pp few-shot; 2.6x fewer steps | arXiv 2305.10429 |
| Re-Mix vs uniform / human | +38% / +32%; human vs uniform only +6% | arXiv 2408.14037 |
| Re-Mix domains | Bridge V2: 32 scene domains (50k demos); RT-X: 11 datasets (350k demos) | arXiv 2408.14037 |
| Re-Mix eval | 10 trials/task, >500 real trials; 25% subset competitive | arXiv 2408.14037 |
| robomimic datasets | PH 200 demos (1 operator); MH 300 demos (6 operators) | arXiv 2108.03298 |
| robomimic checkpoint gap | best-val-loss ckpt 50–100% worse than best rollout ckpt | robomimic.github.io/study |
| robomimic augmentation | Can: 73.3% → 26.7% without pixel-shift random crop | robomimic.github.io/study |
| DemInf | KSG k ∈ {5,6,7}; +5–10% on RoboMimic | arXiv 2502.08623 |
| Demo-SCORE | +15–35% success; 2x8 MLP classifier | arXiv 2503.03707 |
| CUPID | <33% of data → SOTA; m = 100 (sim) / 25 (real) rollouts; +38% Figure-8 | arXiv 2506.19121 |
| ATHENA (2026) | ~313x faster influence; 50% sim / 66.7% real demos match full data; 50 tasks | arXiv 2606.16208 |
| RINSE (2026) | +16% with 1/6 data (RoboMimic); +20% with 1/2 data (real) | arXiv 2604.23000 |
| Scaling laws sweep | 32 objects, 32 environments, 120 demos each | arXiv 2410.18647 |
| Scaling laws recipe | 32 env-object pairs x 50 demos; 4 collectors, one afternoon | arXiv 2410.18647 |
| Scaling laws results | 85.0 / 92.5 / 87.5 / 90.0% success on 4 tasks, unseen env + objects | arXiv 2410.18647 |
| Scaling laws scale | >40,000 demos, >15,000 rollouts, 8 unseen eval environments | data-scaling-laws.github.io |
| π0.5 coverage | ~100 environments ≈ in-distribution baseline; ~400 h mobile data | pi.website/blog/pi05 |
| π*0.6 RECAP | espresso 5 → 18+/h (3.5x); >90% over 18 h; 59 boxes; 2x fewer failures | pi.website/blog/pistar06 |
| Gemini Robotics data | ALOHA 2 fleet, 12 months, thousands of hours | arXiv 2503.20020 |
| Tesla triggers | "over 200" (secondary sources) | Kargar / survey 2401.12888 |
| NVIDIA NeMo Curator | 20M h video in 2 weeks (Blackwell) vs ~3.4 CPU-years | Pebblous citing NVIDIA blog |
| Vendi score range | 1 (all identical) … n (all orthogonal) | arXiv 2210.02410 |

---

## 5. Interview questions with answer hints

1. **Write down the influence of a training point on a test loss and explain each term.**
   I_up,loss(z, z_test) = −∇L(z_test)^T H^{-1} ∇L(z). H^{-1}∇L(z) is the parameter change from
   up-weighting z; the dot product with the test gradient projects it onto the test loss. Removing z
   multiplies by −1/n. Compute H^{-1}v with CG/LiSSA using HVPs and a damping term.

2. **Why can influence functions be misleading for a deep policy network?**
   Non-convex H (needs damping), fragility with depth and weight decay (Basu 2021), they answer the
   PBRF question rather than leave-one-out (Bae 2022), single-point influences do not add up for
   groups, and — in robotics — influence on BC loss says nothing about closed-loop success under
   distribution shift. Use them for ranking and pair them with rollouts (CUPID/Demo-SCORE).

3. **Compare TracIn, TRAK and EK-FAC influence: assumptions, cost, when to use which.**
   TracIn: identity Hessian, sum over checkpoints, needs saved checkpoints, cheapest. TRAK: one-step
   Newton in a randomly projected gradient space, needs a few models, ~100x cheaper than
   retraining-based; best accuracy/cost trade-off for curation. EK-FAC: Kronecker-factored
   Gauss-Newton with corrected eigenvalues, scales to 52B, best when you want per-layer structure
   and many queries against one model.

4. **What is the Data Shapley value and why is exact computation impossible? What does Beta
   Shapley change?** ψ = (1/n) Σ_j Δ_j — average marginal contribution over all cardinalities;
   exact needs 2^n trainings; Monte-Carlo needs hundreds–thousands. Beta Shapley drops the
   efficiency axiom and re-weights cardinalities with Beta(α,β); Beta(16,1) concentrates on small
   subsets where marginal contributions have high signal-to-noise (variance grows ~ j²).

5. **How would you value 5,000 teleop demonstrations for a diffusion policy with a fixed compute
   budget of ~2 training runs?** Train once; run m ≈ 100 sim / 25 real rollouts; compute CUPID
   performance influence with TRAK (cost ≈ one training run); drop the bottom tail, retrain. If no
   rollouts are affordable, use DemInf or smoothness metrics (policy-free) as a first pass.

6. **Explain DemInf's mutual-information score and its failure modes.**
   I(S;A) = H(A) − H(A|S): reward action diversity, penalize state-conditioned unpredictability;
   per-trajectory average pointwise MI via KSG k-NN on VAE latents (k = 5–7). Failure modes:
   assumes all demos succeed; rewards predictable but useless pauses; greedy removal shifts the
   distribution; VAE embedding quality bounds the estimate.

7. **How does CUPID connect a demonstration to closed-loop return?**
   dJ/dε = −∇J^T H^{-1} ∇ℓ_traj(ξ); expand ∇J with the log-derivative trick over rollouts τ with
   R(τ) ∈ {−1,+1}, giving a return-weighted sum of action influences between rollout state-actions
   and demo state-actions. Filter negative-influence demos; select positive ones from new
   collection.

8. **Why does Re-Mix normalize actions per domain and discretize them before DRO?**
   Loss magnitudes must be comparable across domains for group-DRO; unnormalized ranges (inches vs
   meters, different speeds) let one domain dominate (toy: α_noise = 0.943 with bounds
   normalization vs 0.158 with Gaussian). Continuous L2/diffusion losses are upper bounds sensitive
   to outliers; cross-entropy on binned actions is comparable. Early stopping prevents the
   reference model from memorizing small datasets and zeroing the excess loss.

9. **What did Re-Mix's learned weights reveal about OpenX?**
   Toto (multi-modal pouring actions) up-weighted >4x; Kuka (autonomous, success-filtered, low
   action quality) down-weighted; trivial domains (Cable Routing without gripper actions, Jaco with
   3 actions) down-weighted; human RT-X weights only beat uniform by 6% while Re-Mix beat them by
   32%.

10. **Design a dedup stage for a 2M-episode robot dataset. What embedding, what threshold, what
    do you keep?** Two passes: frame/scene-level SemDeDup (CLIP/DINO, k-means with ~sqrt-scale
    cluster count, ε ≈ 0.03–0.1, keep the least-prototypical member) to kill visual redundancy;
    trajectory-level dedup on (state, action-chunk) VAE latents so recovery behaviours are not
    removed. Log dup-rate per source; verify with a small policy-training A/B, since visual
    dedup can delete rare actions.

11. **Diversity beat quantity in Lin et al. 2025 — state the recipe and the numbers.**
    32 environments, one unique object each, 50 demos per pair, UMI, Diffusion Policy; power-law
    scaling in #environments/#objects; saturation beyond ~50 demos per pair; 85–92.5% success in
    unseen rooms with unseen objects; 4 collectors, one afternoon; >40k demos / >15k rollouts
    behind the study.

12. **How would that scaling law change your data-collection plan for a precision-assembly cell?**
    Vary what matters for generalization (part instances, fixtures, lighting, cable routing) rather
    than repeating the same insertion 500 times; set a per-configuration demo cap (~50 as a prior,
    re-estimate with a held-out sweep); allocate the freed budget to new configurations and to
    evaluation rollouts.

13. **Define Vendi score, precision and recall for distributions; when would you use each?**
    Vendi = exp(entropy of eigenvalues of K/n) = effective number of distinct samples,
    reference-free (dataset diversity dashboards). Precision/recall with k-NN manifolds compare a
    candidate set against a reference (sim vs real coverage: low recall = missing real modes; low
    precision = unrealistic sim samples).

14. **What is BADGE and why does it need no hyper-parameters?**
    Hallucinated last-layer gradient g_x = (p − e_ŷ) ⊗ h(x); k-means++ seeding over g_x picks
    points that are both high-norm (uncertain) and far apart (diverse); batch size is the only
    input.

15. **BALD vs entropy — what is the difference, and how would you apply BALD to choosing the next
    teleop scene?** Entropy includes aleatoric noise; BALD = H[y|x,D] − E_θ H[y|x,θ] keeps only
    epistemic disagreement. In robotics: ensemble/value-function disagreement over candidate
    scenes/objects; use BatchBALD or k-center to avoid redundant picks.

16. **When does a coreset selector lose to random sampling?**
    At aggressive pruning ratios hard-example methods (GraNd, Forgetting) over-sample outliers;
    geometry methods depend on the embedding; benchmarks (DeepCore) show random is a strong
    baseline at moderate ratios. Always A/B against random with the same budget.

17. **What is the difference between CRAIG, GLISTER and Moderate coreset in one sentence each?**
    CRAIG: weighted facility-location on gradients so the subset gradient matches the full
    gradient. GLISTER: bilevel — pick the subset that maximizes validation likelihood after one
    inner step. Moderate: keep points at median distance from the class centroid.

18. **Explain SemDeDup's numbers and the caveat for text vs images.**
    LAION: 50% removed at ε=0.03 with ~0.47 pp loss and 2x speed; text (C4): only 10–15%
    compute saved because near-duplicates are rarer after MinHash; D4 adds SSL-prototype
    diversification to reach ~20% and up to +2%.

19. **How does DoReMi pick domain weights and why does a 280M proxy transfer to 8B?**
    Group DRO on excess loss vs a reference model, exponentiated-gradient updates on α, averaged
    weights; excess loss measures "learnable headroom", which is a property of the data more than
    of model size — +6.5 pp few-shot and 2.6x faster at 8B.

20. **Describe Demo-SCORE and contrast it with CUPID.**
    Demo-SCORE trains a tiny success/failure classifier on rollouts across checkpoints and applies it
    to demos (+15–35%), no gradients/Hessians; CUPID attributes return to demos through influence
    (finer-grained, handles spurious correlations, costs ≈ a training run).

21. **How does Physical Intelligence turn deployment experience into training signal without
    throwing away failures?** RECAP: value function trained on demos + autonomous rollouts + expert
    interventions; each action labeled with advantage; VLA conditioned on the advantage indicator
    and asked for high-advantage actions at inference; espresso throughput 3.5x, failures halved.

22. **What quality checks would you run on every teleop episode before it enters the dataset?**
    Telemetry: joint-limit saturation rate, log-dimensionless jerk / spectral arc length, gripper
    chatter, static fraction, episode length, missing frames/cameras; semantics: VLM subtask
    progress + anomaly flags; success label; operator feedback within seconds (Siemens DQAF).
    Store scores as metadata for later reweighting rather than hard-deleting.

23. **How do influence-based methods scale to VLAs?**
    ATHENA (2026): exploit Kronecker structure of linear-layer gradients for projections, rank-r
    random truncated Hessian inverse; ~313x faster; 50%/66.7% of demos match full-data fine-tuning
    across 50 tasks. DataInf-style closed forms fit LoRA adapters.

24. **Give a systems-level example of a collection decision that silently breaks evaluation.**
    Success-filtering autonomous rollouts (Kuka in OpenX) yields visually diverse but low-quality
    actions; a visual-dedup or coverage metric will rate it highly while Re-Mix down-weights it;
    evaluation on a held-out split from the same source hides the problem — always evaluate with
    fresh rollouts on the target robot.

25. **You have 20 GPUs for a week; the dataset is 300k episodes; the team wants 'the best 30%'.
    Plan it.** Day 1: telemetry + success filters, frame-level SemDeDup (~10–30% removed). Day 2:
    trajectory-level VAE + DemInf ranking per task. Day 3–5: train base policy, run sim rollouts,
    CUPID/ATHENA influence ranking; Re-Mix for domain weights. Day 6–7: A/B the 30% subset vs
    random 30% vs full on the same rollout protocol; ship the weights and scores as dataset
    metadata.

26. **Why did robomimic conclude that validation loss is a bad checkpoint selector, and what does
    that imply for a curation pipeline?** Best-validation-loss checkpoints were 50–100% worse than
    the best rollout checkpoint; offline metrics are weakly correlated with closed-loop success, so
    any valuation signal should ultimately be validated by rollouts — which is what CUPID,
    Demo-SCORE and RECAP do.

---

## 6. Sources list

- Koh & Liang 2017 — https://arxiv.org/abs/1703.04730
- Basu et al. 2021 — https://arxiv.org/abs/2006.14651
- Bae et al. 2022 — https://arxiv.org/abs/2209.05364
- Pruthi et al. 2020 (TracIn) — https://arxiv.org/abs/2002.08484
- Park et al. 2023 (TRAK) — https://arxiv.org/abs/2303.14186 , https://gradientscience.org/trak/
- Grosse et al. 2023 (EK-FAC influence) — https://arxiv.org/abs/2308.03296
- Kwon et al. 2024 (DataInf) — https://arxiv.org/abs/2310.00902
- Ghorbani & Zou 2019 (Data Shapley) — https://proceedings.mlr.press/v97/ghorbani19c/ghorbani19c.pdf
- Kwon & Zou 2022 (Beta Shapley) — https://proceedings.mlr.press/v151/kwon22a/kwon22a.pdf
- DeepCore — https://github.com/PatrickZH/DeepCore ; coreset survey 2025 — https://arxiv.org/pdf/2505.17799
- Sener & Savarese 2018 — https://github.com/ozansener/active_learning_coreset
- Moderate coreset — https://github.com/tmllab/2023_ICLR_Moderate-DS
- GLISTER — https://ar5iv.labs.arxiv.org/html/2012.10630
- BADGE — https://arxiv.org/abs/1906.03671
- BatchBALD — https://proceedings.neurips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html
- Dataset distillation survey — https://arxiv.org/abs/2502.05673
- SemDeDup — https://arxiv.org/abs/2303.09540
- D4 — https://arxiv.org/abs/2308.12284
- DoReMi — https://arxiv.org/abs/2305.10429
- Re-Mix — https://arxiv.org/abs/2408.14037
- robomimic study — https://arxiv.org/abs/2108.03298 , https://robomimic.github.io/study/
- Belkhale et al. 2023 — https://arxiv.org/abs/2306.02437
- DemInf — https://arxiv.org/abs/2502.08623
- Demo-SCORE — https://arxiv.org/abs/2503.03707
- CUPID — https://arxiv.org/abs/2506.19121 , https://cupid-curation.github.io/
- Data Scaling Laws — https://arxiv.org/abs/2410.18647 , https://data-scaling-laws.github.io/
- RINSE smoothness metrics 2026 — https://arxiv.org/abs/2604.23000
- ATHENA 2026 — https://arxiv.org/abs/2606.16208
- Siemens DQAF 2026 — https://arxiv.org/abs/2605.26349
- Green-VLA / DataQA 2026 — https://arxiv.org/abs/2602.00919
- Vendi score — https://arxiv.org/abs/2210.02410
- Improved precision/recall — https://github.com/kynkaat/improved-precision-and-recall-metric
- π*0.6 RECAP — https://www.pi.website/blog/pistar06 , https://arxiv.org/abs/2511.14759
- π0.5 — https://www.pi.website/blog/pi05
- Gemini Robotics — https://arxiv.org/html/2503.20020v1
- Tesla data engine (secondary) — https://kargarisaac.medium.com/active-learning-data-selection-data-auto-labeling-and-simulation-in-autonomous-driving-part-4-dc985e2c83f9 , https://arxiv.org/html/2401.12888v1
- Pebblous industry report — https://blog.pebblous.ai/report/robot-data-curation-closed-loop-gap/en/

---

## 7. Uncertainties and things that could not be verified

- **Power-law exponents in Lin et al. 2025:** the paper reports fits and correlation coefficients
  in figure legends; the exact exponents were not extracted here. Say "approximately a power law"
  and quote the 32/50/85–92% numbers instead.
- **Tesla trigger count and mileage:** "over 200 triggers" and "9 billion supervised miles by early
  2026" come from secondary blogs/surveys, not from Tesla primary sources — label unverified.
- **NVIDIA NeMo Curator throughput (20M h in two weeks):** reported via the Pebblous report citing
  NVIDIA blog posts; not checked against the NVIDIA post directly.
- **Gemini Robotics curation details:** only the fleet/duration facts are from the paper; nothing
  public describes DeepMind's internal filtering thresholds.
- **DataInf error bound:** described qualitatively (grows with layer width); the exact bound
  statement was not re-derived from the paper.
- **DeepCore's "random is a strong baseline" conclusion** is stated from memory of the benchmark's
  discussion; the direction is right, but exact accuracy tables were not re-checked.
- **SCIZOR and DataMIL** (cited by the Siemens paper as progress-prediction/redundancy curation
  and datamodel-based trajectory influence) could not be fetched — the search budget was exhausted;
  descriptions are from the citing paper only.
- **ATHENA and RINSE are 2026 preprints** (June and April 2026); numbers are from the abstracts and
  have not been independently replicated.
- **Data Shapley original 2019 experiments** were not re-read; the definition was verified via the
  Beta Shapley paper's preliminaries.
- No Agile Robots-specific data practices are claimed anywhere in this note; nothing in the
  sources describes the company's internal pipeline.
