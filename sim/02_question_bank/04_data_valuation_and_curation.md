# Data Valuation and Curation

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/04_data_valuation_and_curation.md](detailed/04_data_valuation_and_curation.md).*

**How interviewers probe this area.** Be ready to write one valuation formula and explain every term, reason about cost under a fixed budget, connect an offline score to closed-loop success, and say when these methods mislead. The winning pattern: cheap signals first, expensive rollout-based signals only where they change a decision, always compared against a random subset of the same size.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q10. "Diversity beats volume": state the data scaling law for imitation learning, with numbers.](#q10) | Senior |
| 🔥🔥 | [Q1. Write the influence function of a training point on a test loss, and explain each term.](#q1) | Senior |
| 🔥🔥 | [Q2. Why can influence functions mislead for a deep robot policy? What would you trust them for?](#q2) | Senior |
| 🔥🔥 | [Q5. You can afford ~2 extra training runs and have 5,000 teleop demos. How do you value them?](#q5) | Senior |
| 🔥🔥 | [Q9. Design a dedup stage for a 2M-episode robot dataset.](#q9) | Senior |
| 🔥🔥 | [Q11. Define diversity, coverage, redundancy, and task relevance metrics for a robot dataset.](#q11) | Senior |
| 🔥🔥 | [Q12. "A 5% coreset recovers 85-90% of performance." When does a coreset lose to random sampling?](#q12) | Senior |
| 🔥🔥 | [Q13. You can afford 500 new teleop episodes next week. How do you decide what to collect?](#q13) | Senior |
| 🔥🔥 | [Q15. Physical Intelligence's RECAP keeps failed rollouts. How does it work, and how is it different from filtering?](#q15) | Staff |
| 🔥 | [Q3. TracIn vs TRAK vs EK-FAC influence: what does each approximate, and when do you use which?](#q3) | Senior |
| 🔥 | [Q4. What is Data Shapley? Why can't you compute it exactly, and what does Beta Shapley change?](#q4) | Staff |
| 🔥 | [Q6. Explain DemInf's mutual-information score and its failure modes.](#q6) | Senior |
| 🔥 | [Q7. How does CUPID connect one demonstration to the policy's closed-loop return?](#q7) | Staff |
| 🔥 | [Q8. Re-Mix learns mixture weights for robot datasets. Why normalize and discretize actions per domain first?](#q8) | Staff |
| 🔥 | [Q14. 0.31% of corrupted episodes can give a 98-99% backdoor. How do you defend the curation pipeline?](#q14) | Staff |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q10"></a>

### Q10. "Diversity beats volume": state the data scaling law for imitation learning, with numbers.

**🔥🔥🔥 Asked constantly** · Senior

> [!TIP]
> **30-second answer.** Generalization to new objects and environments grows roughly as a power law in the number of distinct environments and objects, not total demos. Within one environment-object pair, performance saturates around 50 demos. Recipe from the paper: 32 environments × 1 object × ~50 demos gave 85-92.5% success in unseen places with unseen objects, collected by 4 people in an afternoon.

> [!NOTE]
> **Picture it.** You learn a city faster by walking 30 different streets once than one street 30 times.

**Key points**

- Budget by distinct configurations, not hours.
- Re-estimate the knee per task with a small sweep (10/25/50/100).
- Consistent with pi0.5 saturating around ~100 training environments.

> [!CAUTION]
> **Don't say:** "More diverse is better" with no numbers.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q1"></a>

### Q1. Write the influence function of a training point on a test loss, and explain each term.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** It estimates how the test loss would change if you up-weighted one training example, without retraining. ∇L(z) is the direction that example pushes the weights; the inverse Hessian turns that push into an actual step given the loss curvature; the dot product with the test gradient projects that step onto the test loss. In practice you never form H; you solve Hv = ∇L(test) with conjugate gradients or LiSSA, plus damping.

> [!NOTE]
> **Picture it.** Asking "how much would my exam score change if I'd studied this one flashcard a bit more?" without re-studying.

**Key points**

- Removing z changes test loss by about −(1/n)·I.
- Damping λI because H isn't positive-definite for deep nets.
- Cost ≈ roughly one extra training run at robot-dataset scale.

**Formula**

```text
I(z, z_test) = −∇L(z_test)ᵀ · H⁻¹ · ∇L(z)
```

> [!CAUTION]
> **Don't say:** Confusing it with a plain gradient dot product (that's TracIn).

---

<a id="q2"></a>

### Q2. Why can influence functions mislead for a deep robot policy? What would you trust them for?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** For deep nets the Hessian needs damping and results are fragile; they approximate a local fine-tuning response, not true leave-one-out; group effects don't add up; and it's expensive. The robot-specific catch: a demo can lower action MSE while hurting closed-loop success, because training loss never sees test-time drift. Use plain influence for cheap triage (mislabels, outliers); for decisions, use rollout-grounded signals.

> [!NOTE]
> **Picture it.** A practice test that doesn't cover the real exam's hardest section.

**Key points**

- robomimic: best-validation-loss checkpoints were 50-100% worse than best-rollout ones.
- Sanity check: retrain on top-k vs bottom-k and compare real rollouts.
- Always name what your cheap metric is a proxy for, and check the correlation.

> [!CAUTION]
> **Don't say:** Treating influence scores as ground truth and deleting a big bottom tail.

---

<a id="q5"></a>

### Q5. You can afford ~2 extra training runs and have 5,000 teleop demos. How do you value them?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Run 1: train on everything (also your production candidate) and roll it out (~100 sim / 25 real). Compute CUPID-style influence of each demo on closed-loop success with a TRAK backend. Drop the negative-influence tail. Run 2: retrain and verify with fresh rollouts, and compare against a random subset of the same size. Free checks (jerk, saturation) go first.

> [!NOTE]
> **Picture it.** Test a recipe, taste it, figure out which ingredient ruined it, then cook again to confirm.

**Key points**

- CUPID: SOTA diffusion policies with <33% of RoboMimic data.
- If even that's too expensive: DemInf (no training at all).
- Never trust the ranking without the retrain-and-verify step.

> [!CAUTION]
> **Don't say:** Retraining 5,000 times, or staying in BC-loss land with no rollouts.

---

<a id="q9"></a>

### Q9. Design a dedup stage for a 2M-episode robot dataset.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Two passes. Frame-level: embed frames (CLIP/DINO), cluster, and within clusters drop near-duplicates, keeping the least typical member. Trajectory-level: embed (state, action-chunk) windows, because two visually identical episodes can contain different recovery behavior you must keep. Log dedup rate per source, and A/B the deduped set against a random subset of the same size.

> [!NOTE]
> **Picture it.** Clearing duplicate photos without deleting the one where someone actually did something different.

**Key points**

- LAION: removing 50% cost ~0.5 pp accuracy and halved training time.
- Fixed workcells likely have even higher duplication.
- A high dedup rate from one source flags a collection problem.

> [!CAUTION]
> **Don't say:** Frame-level dedup only, or keeping the most typical member.

---

<a id="q11"></a>

### Q11. Define diversity, coverage, redundancy, and task relevance metrics for a robot dataset.

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Diversity: Vendi score, the "effective number of distinct samples" from a similarity kernel. Coverage: precision/recall between distributions (does your data cover the real deployment modes?). Redundancy: fraction of samples with a near-duplicate. Relevance: cheap text-retrieval similarity, a VLM progress classifier, or influence on target-task rollouts.

> [!NOTE]
> **Picture it.** A playlist: how many different songs (diversity), does it include your favorite genres (coverage), how many repeats (redundancy), does it fit the party (relevance)?

**Key points**

- Dashboard continuously: redundancy + per-source Vendi (catches a stuck scripted policy fast).
- Batch before training: coverage vs real data, relevance.
- Sim data with low precision, high recall = covers real modes but looks unrealistic.

**Formula**

```text
Vendi = exp(−Σ λ_i log λ_i),  λ = eigenvalues of K/n
```

> [!CAUTION]
> **Don't say:** Using "diversity" and "coverage" interchangeably.

---

<a id="q12"></a>

### Q12. "A 5% coreset recovers 85-90% of performance." When does a coreset lose to random sampling?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Ask: compared to random at the same 5%? At moderate pruning many selectors barely beat random; at aggressive pruning, hard-example selectors can do worse than random because they over-pick outliers and mislabels. Geometry methods (k-center, facility location) hold up better but are slow. Always run the random control.

> [!NOTE]
> **Picture it.** A "smart" shortlist that's no better than drawing names from a hat unless you check.

**Key points**

- Submodular greedy guarantee: (1 − 1/e) ≈ 0.63.
- First try for robot demos: a cheap, moderate coreset.
- Visual coresets can drop rare actions.

> [!CAUTION]
> **Don't say:** Repeating the headline number uncritically.

---

<a id="q13"></a>

### Q13. You can afford 500 new teleop episodes next week. How do you decide what to collect?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Combine uncertainty and diversity. Uncertainty: where an ensemble of policies or value heads disagrees (the model hasn't seen enough there). Diversity: cover gaps in scene/object embedding space (k-center, BADGE). And follow the scaling law: new environments and objects are worth far more than more of what you have.

> [!NOTE]
> **Picture it.** Study the topics you're unsure about, spread across the whole syllabus, not ten versions of one question.

**Key points**

- BALD isolates model uncertainty from inherent task ambiguity.
- Cheaper disagreement: MC-dropout or a bootstrapped success head.
- Fixed cells only? Vary objects, fixtures, lighting instead.

**Formula**

```text
BALD: H[y|x,D] − E_θ H[y|x,θ]
```

> [!CAUTION]
> **Don't say:** Pure uncertainty sampling that picks near-duplicate hard scenes.

---

<a id="q15"></a>

### Q15. Physical Intelligence's RECAP keeps failed rollouts. How does it work, and how is it different from filtering?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Log everything: demos, successful and failed rollouts, and human interventions. Train a value function on all of it, label each action with its advantage (better or worse than expected), and condition the policy on advantage, asking for high-advantage actions at run time. Filtering is simpler but throws away what failures teach and depends on the filter being right.

> [!NOTE]
> **Picture it.** Instead of hiding bad game tape, the coach labels every play good or bad and trains on all of it.

**Key points**

- pi*0.6: espresso 5 → 18+ successes/hour, failures cut ≥2×.
- Needs fleet-scale deployment and a maintained value function.
- Early program: filter with cheap proxies. Fleet scale: advantage-conditioning.

> [!CAUTION]
> **Don't say:** "It just uses more data" with no advantage mechanism.

---

## 🔥 Deep cut

*Role-specific or senior/staff depth. Rarer, but it's what separates strong candidates.*

<a id="q3"></a>

### Q3. TracIn vs TRAK vs EK-FAC influence: what does each approximate, and when do you use which?

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** All approximate H⁻¹∇L differently. TracIn assumes H = identity and sums gradient dot products over saved checkpoints: cheapest, good for spotting mislabels. TRAK linearizes the model and randomly projects gradients, averaged over a few models: best accuracy per cost for curation. EK-FAC keeps a Kronecker-factored Hessian per layer: scales to huge models with many queries.

> [!NOTE]
> **Picture it.** Three ways to estimate a route: straight-line distance, a rough map, a detailed map.

**Key points**

- TRAK: ~100× cheaper than retraining-based methods at comparable accuracy.
- CUPID and ATHENA build on TRAK.
- DataInf: closed form for LoRA gradients.

> [!CAUTION]
> **Don't say:** Treating the three as interchangeable.

---

<a id="q4"></a>

### Q4. What is Data Shapley? Why can't you compute it exactly, and what does Beta Shapley change?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** Shapley gives each data point its average marginal contribution to model quality across all subsets: the unique "fair" value. Exact needs 2ⁿ trainings, and for robots each "quality" means rollouts, so it's impractical beyond toys. Beta Shapley re-weights toward small subsets, where contributions are less noisy, giving up exact fairness for lower variance.

> [!NOTE]
> **Picture it.** Splitting a team bonus by how much each person adds to every possible team.

**Key points**

- KNN-Shapley is exact in O(n log n) but only for a k-NN surrogate.
- Leave-one-out is one cardinality only; ignores interactions.
- Beta(16,1) is good at spotting noisy labels.

**Formula**

```text
ψ(z) = (1/n) Σ_j E_{|S|=j−1}[ U(S ∪ {z}) − U(S) ]
```

> [!CAUTION]
> **Don't say:** Confusing Shapley with influence functions, or claiming exact is feasible.

---

<a id="q6"></a>

### Q6. Explain DemInf's mutual-information score and its failure modes.

**🔥 Deep cut** · Senior

> [!TIP]
> **30-second answer.** It scores demos by I(S;A) = H(A) − H(A|S): high when actions are diverse overall but predictable from the state, which is exactly what BC can learn from. It's estimated with a k-NN estimator on VAE latents, needs no policy, and adds +5-10% on RoboMimic. Watch out: it assumes demos succeeded, pruning is greedy, the VAE limits it, and a long consistent pause can score well while being useless.

> [!NOTE]
> **Picture it.** A good teacher is consistent (same situation, same move) but covers lots of situations.

**Key points**

- Run only on success-filtered demos.
- Pair with a stall/static-fraction check.
- Much cheaper than CUPID: no gradients or training.

**Formula**

```text
I(S; A) = H(A) − H(A | S)
```

> [!CAUTION]
> **Don't say:** Confusing mutual information with correlation.

---

<a id="q7"></a>

### Q7. How does CUPID connect one demonstration to the policy's closed-loop return?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** It replaces "effect on test loss" with "effect on expected return". The return gradient comes from the policy-gradient identity over real rollouts with success/failure labels. Plugging that into the influence formula gives, for each demo, whether it pushes the policy toward the actions of successful rollouts or failed ones.

> [!NOTE]
> **Picture it.** Crediting each practice drill by whether it made you do the moves you did in games you won.

**Key points**

- Cost ≈ one training run + ~100 sim / 25 real rollouts.
- Filter negative-influence demos; collect more of what has positive influence.
- ATHENA scales it to VLAs: ~313× faster.

**Formula**

```text
Ψ(ξ) = −∇_θJᵀ · H⁻¹ · ∇_θ ℓ(ξ),   ∇_θJ ≈ E_τ[ R(τ)·∇_θ log π_θ(τ) ]
```

> [!CAUTION]
> **Don't say:** Thinking CUPID retrains per demo, or that it's purely offline.

---

<a id="q8"></a>

### Q8. Re-Mix learns mixture weights for robot datasets. Why normalize and discretize actions per domain first?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** It up-weights domains where the model still has learnable headroom (excess loss over a reference model). Robot datasets use different units and scales, so without per-domain normalization one dataset dominates the loss. Continuous losses aren't comparable across domains; binned cross-entropy is. And the reference model must be stopped early or it memorizes and zeroes the signal.

> [!NOTE]
> **Picture it.** Comparing students' improvement, not their raw scores, and making sure all tests are graded on the same scale.

**Key points**

- +38% over uniform weights, +32% over hand-tuned RT-X weights.
- Learned weights down-weighted Kuka (success-filtered, lower action quality).
- A 25% Re-Mix subset trained competitive policies.

> [!CAUTION]
> **Don't say:** "Just weight by dataset size."

---

<a id="q14"></a>

### Q14. 0.31% of corrupted episodes can give a 98-99% backdoor. How do you defend the curation pipeline?

**🔥 Deep cut** · Staff

> [!TIP]
> **30-second answer.** Training loss looks normal, so aggregate metrics won't catch it. Layers: signed provenance per episode (operator, session, hardware, time) so a bad batch can be quarantined; outlier detection with self-influence (planted triggers are unusually easy to memorize); per-operator and per-session evaluation slices; and more than one source for high-stakes scenarios.

> [!NOTE]
> **Picture it.** One poisoned ingredient in a huge batch: you need to trace where every ingredient came from.

**Key points**

- The 0.31% figure comes via a survey summary: direction plausible, number approximate.
- Provenance has to be designed into collection, not added later.

> [!CAUTION]
> **Don't say:** Dismissing the risk, or only watching aggregate metrics.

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
