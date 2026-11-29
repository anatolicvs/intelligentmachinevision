# Data valuation and curation for robot policies and ML models

> **In one sentence.** This note answers how to measure the value of each training sample.
> It also shows how to curate data for robot policies and ML models: dedup, filter, weight and collect.

| Item | Value |
|---|---|
| Topic | Valuation: influence functions, Shapley-style valuation, TracIn/TRAK. Selection: coreset selection, active learning, dataset distillation. Curation: embedding-based dedup, data-mixture optimization, demonstration quality for imitation learning. Metrics: coverage/diversity/redundancy metrics, data scaling laws. Practice: curation loops at scale in industry |
| Source | Web sources. The URLs are in [section 2](#2-key-facts-with-source-urls) and [section 6](#6-sources-list) |
| Compiled | 2026-09-07 |
| Read this when | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you must choose, filter or weight training data for a robot policy |
| Search words | data valuation, curation, influence function, Data Shapley, TracIn, TRAK, coreset, active learning, dedup, SemDeDup, DoReMi, Re-Mix, CUPID, DemInf, scaling laws |

## At a glance

1. Data valuation answers "what would the model do without this sample?" Gradient-based methods cost about one extra training run, retraining methods hundreds to thousands.
   See [section 1](#1-executive-summary).
2. Influence functions use an inverse-Hessian-vector product. They are fragile for deep nets, but good enough for ranking and mislabel detection.
   See [section 3.1](#31-influence-functions-koh--liang-2017).
3. For robot policies, loss influence is not enough: you need influence on the closed-loop return. CUPID trains state-of-the-art diffusion policies with under 33% of the data.
   See [CUPID](#cupid-influence-on-return).
4. Cheap signals without a policy work well: the DemInf mutual information, smoothness metrics and telemetry checks.
   See [DemInf](#deminf-mutual-information-score) and [smoothness metrics](#smoothness-and-telemetry-metrics-2026).
5. Diversity beats volume: about 50 demos for each environment-object pair saturate.
   Many environments with one object each give 85% to 92.5% success in unseen rooms.
   See [section 3.14](#314-data-scaling-laws-for-imitation-learning-lin-et-al-2025).
6. Mixture weights matter as much as filtering. Re-Mix beats uniform weights by 38% and the hand-tuned RT-X mix by 32%.
   See [section 3.11](#311-data-mixture-optimization-doremi-to-re-mix).
7. Semantic dedup is the cheapest large win at web scale. Visual-embedding dedup ignores actions, so dedup robot data on state-action or trajectory embeddings.
   See [section 3.10](#310-semantic-dedup-and-diversification).
8. At moderate pruning ratios, many coreset selectors barely beat random sampling. Always A/B against random with the same budget.
   See [section 3.7](#37-coreset-selection) and [Q16](#q16-when-a-coreset-selector-loses-to-random).
9. Industry closes the loop with rollouts. Evaluation rollouts are the ground truth for valuation and the most expensive resource.
   See [section 3.15](#315-curation-loops-at-scale-industry) and [section 1](#1-executive-summary).

## Big picture

```mermaid
flowchart LR
    A["Collection: environments, objects, operators. Sets the diversity ceiling"] --> B["Curation: dedup, quality filtering, mixture weights. Sets the sample efficiency"]
    B --> C["Policy training"]
    C --> D["Evaluation rollouts: the most expensive resource"]
    D -->|"ground truth"| E["Valuation: influence, CUPID, Demo-SCORE"]
    E -->|"filter and weight demos"| B
    D -->|"labels feed the next round"| A
```

## Contents

<!-- toc:start -->

- [At a glance](#at-a-glance)
- [Big picture](#big-picture)
- [How to read this note](#how-to-read-this-note)
- [Words and symbols](#words-and-symbols)
  - [Words](#words)
  - [Symbols](#symbols)
  - [Abbreviations](#abbreviations)
- [1. Executive summary](#1-executive-summary)
- [2. Key facts with source URLs](#2-key-facts-with-source-urls)
  - [2.1 Influence functions and gradient-based attribution](#21-influence-functions-and-gradient-based-attribution)
  - [2.2 Shapley-style valuation](#22-shapley-style-valuation)
  - [2.3 Coresets, active learning, distillation](#23-coresets-active-learning-distillation)
  - [2.4 Dedup and mixtures](#24-dedup-and-mixtures)
  - [2.5 Demonstration quality and curation for imitation learning](#25-demonstration-quality-and-curation-for-imitation-learning)
  - [2.6 Diversity / coverage metrics](#26-diversity--coverage-metrics)
  - [2.7 Industry practice](#27-industry-practice)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 Influence functions (Koh & Liang 2017)](#31-influence-functions-koh--liang-2017)
  - [3.2 TracIn (Pruthi 2020)](#32-tracin-pruthi-2020)
  - [3.3 TRAK (Park et al. 2023)](#33-trak-park-et-al-2023)
  - [3.4 EK-FAC influence for LLMs (Grosse et al. 2023)](#34-ek-fac-influence-for-llms-grosse-et-al-2023)
  - [3.5 DataInf (Kwon et al. 2024)](#35-datainf-kwon-et-al-2024)
  - [3.6 Data Shapley and Beta Shapley](#36-data-shapley-and-beta-shapley)
  - [3.7 Coreset selection](#37-coreset-selection)
  - [3.8 Active learning](#38-active-learning)
  - [3.9 Dataset distillation](#39-dataset-distillation)
  - [3.10 Semantic dedup and diversification](#310-semantic-dedup-and-diversification)
  - [3.11 Data mixture optimization: DoReMi to Re-Mix](#311-data-mixture-optimization-doremi-to-re-mix)
  - [3.12 Demonstration quality for imitation learning](#312-demonstration-quality-for-imitation-learning)
  - [3.13 Coverage, diversity, redundancy metrics](#313-coverage-diversity-redundancy-metrics)
  - [3.14 Data scaling laws for imitation learning (Lin et al. 2025)](#314-data-scaling-laws-for-imitation-learning-lin-et-al-2025)
  - [3.15 Curation loops at scale (industry)](#315-curation-loops-at-scale-industry)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
- [5. Interview questions with answer hints](#5-interview-questions-with-answer-hints)
- [6. Sources list](#6-sources-list)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| unverified | The original labels anything that a primary source does not directly confirm as "unverified". [Section 7](#7-uncertainties-and-things-that-could-not-be-verified) lists these points. |
| "verified from the PDF", "verified" | The author checked the statement against the paper itself: the PDF, an equation or a figure. |
| (secondary sources) | The fact comes from secondary blogs or surveys, not from a primary source. |
| **Check.** | A statement that the original marks as verified from the PDF. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short restatement of a long answer hint. It adds no fact. |
| Q1 to Q26 | The interview questions of [section 5](#5-interview-questions-with-answer-hints), with the numbers of the original. |
| Section numbers | The section numbers of the original note. |
| Names such as TRAK, CUPID, CLIP | Names of methods, models and datasets. The tables do not expand them. |

| Goal | Read |
|---|---|
| Get the main points in five minutes | [Section 1](#1-executive-summary), [section 4](#4-numbers-worth-remembering) |
| Understand the valuation methods and their formulas | [Section 3.1](#31-influence-functions-koh--liang-2017) to [section 3.6](#36-data-shapley-and-beta-shapley) |
| Plan data collection and curation for a robot policy | [Section 3.10](#310-semantic-dedup-and-diversification), [section 3.11](#311-data-mixture-optimization-doremi-to-re-mix), [section 3.12](#312-demonstration-quality-for-imitation-learning), [section 3.14](#314-data-scaling-laws-for-imitation-learning-lin-et-al-2025), [section 3.15](#315-curation-loops-at-scale-industry) |
| Prepare for the interview | [Section 5](#5-interview-questions-with-answer-hints), [section 7](#7-uncertainties-and-things-that-could-not-be-verified) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Data valuation | A measure of how much one training sample changes the model. | [Section 1](#1-executive-summary) |
| Demo | Short for demonstration: an example episode that an operator records, for example by teleop. | [Section 2.5](#25-demonstration-quality-and-curation-for-imitation-learning) |
| Rollout | One run of the trained policy, in simulation or on the real robot. | [Demo-SCORE](#demo-score-rollout-classifier) |
| Influence function | A first-order estimate of how up-weighting one training point changes the parameters or a test loss. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| Proximal Bregman response function | The response of a model that is fine-tuned from the trained weights with a proximity penalty. Practical influence estimates match it. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| Hessian-vector product | The product of the Hessian with a vector, without forming the Hessian. Each costs one extra backward pass. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| Damping | The term $`\lambda I`$ that the method adds to $`H`$, because $`H`$ is indefinite for non-convex nets. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| Self-influence | The TracIn score of a sample on itself. A strong mislabel and outlier detector. | [Section 3.2](#32-tracin-pruthi-2020) |
| Linear datamodeling score | The correlation between predicted and actual retraining outcomes on random subsets. | [Section 3.3](#33-trak-park-et-al-2023) |
| Utility | The performance of a model trained on a subset, for example validation accuracy or robot success rate. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| Marginal contribution | The utility gain when one sample joins a subset of a given size. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| Cardinality | The size of a subset. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| Semivalue | A Shapley-style value without the efficiency axiom. Beta Shapley is one. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| Leave-one-out | Remove one sample, retrain, and compare the utility. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| Coreset | A small subset such that training on it approximates training on the full dataset. | [Section 3.7](#37-coreset-selection) |
| Submodular objective | A selection objective for which greedy selection has a $`(1 - 1/e)`$ guarantee. | [Section 3.7](#37-coreset-selection) |
| Facility location | A submodular objective: each point counts its most similar selected point. | [Section 3.7](#37-coreset-selection) |
| Active learning | Choose which new samples to label next. For robots, a label is a demonstration or a rollout. | [Section 3.8](#38-active-learning) |
| Aleatoric noise | Noise of points that are intrinsically ambiguous. BALD removes it. | [Section 3.8](#38-active-learning) |
| Epistemic disagreement | Disagreement between models about a point. BALD keeps only this part. | [Section 3.8](#38-active-learning) |
| Hallucinated gradient | The last-layer gradient that BADGE computes with the predicted label. | [Section 3.8](#38-active-learning) |
| Dataset distillation | Synthesize a tiny dataset whose training dynamics match the full dataset. | [Section 3.9](#39-dataset-distillation) |
| Semantic dedup | Remove the near-duplicates in an embedding space. Keep one example of each group. | [Section 3.10](#310-semantic-dedup-and-diversification) |
| SSL prototypes | The D4 step that removes the most prototypical members of each k-means cluster. | [Section 3.10](#310-semantic-dedup-and-diversification) |
| Excess loss | The loss of the trained model minus the loss of the reference model. | [Section 3.11](#311-data-mixture-optimization-doremi-to-re-mix) |
| Group DRO | A min-max training: the domain weights maximize the weighted excess loss, and the model minimizes it. | [Section 3.11](#311-data-mixture-optimization-doremi-to-re-mix) |
| Mixture weights | The weight of each data domain in the training mix. Also called domain weights. | [Section 3.11](#311-data-mixture-optimization-doremi-to-re-mix) |
| Action divergence | Expert multi-modality or noise that the policy cannot match at a state. | [Section 3.12](#312-demonstration-quality-for-imitation-learning) |
| Transition diversity | Stochasticity of the dynamics that spreads the state distribution. | [Section 3.12](#312-demonstration-quality-for-imitation-learning) |
| Performance influence | The CUPID score: the effect of one demonstration on the closed-loop return. | [CUPID](#cupid-influence-on-return) |
| Spectral arc length, LDLJ | Smoothness metrics of a trajectory. They need no policy. | [Smoothness metrics](#smoothness-and-telemetry-metrics-2026) |
| Vendi score | The "effective number of distinct samples" of a dataset, from 1 to $`n`$. | [Vendi score](#vendi-score) |
| Precision and recall for distributions | Precision is the share of candidate samples inside the reference manifold (fidelity). Recall is the share of reference samples inside the candidate manifold (coverage). | [Precision and recall](#precision-and-recall-for-distributions) |
| Data scaling law | Generalization grows approximately as a power law in the number of environments and objects. | [Section 3.14](#314-data-scaling-laws-for-imitation-learning-lin-et-al-2025) |
| Advantage conditioning | RECAP labels each action with its advantage and asks the VLA for high-advantage actions. | [Section 3.15](#315-curation-loops-at-scale-industry) |
| Trigger | A rule-based or model-based detector that mines rare scenarios from the fleet. | [Section 3.15](#315-curation-loops-at-scale-industry) |
| Shadow mode | Tesla compares the candidate model with the driver. | [Section 3.15](#315-curation-loops-at-scale-industry) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`\hat{\theta}`$ | The trained parameters: the minimizer of the average training loss. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`z`$, $`z_{\text{test}}`$ | A training point, a test point. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`n`$ | The number of training points or samples. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`\epsilon`$ | The extra weight on one training point. In SemDeDup: the threshold, a similarity of $`1 - \epsilon`$ or more marks a duplicate. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`L`$, $`\ell`$ | A loss. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`H`$, $`H_{\hat{\theta}}`$ | The Hessian of the average training loss. $`H_{\text{bc}}`$ is the Hessian in the CUPID formulas. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`H`$ in $`R(\tau)/H`$ | The note does not define it. | [CUPID](#cupid-influence-on-return) |
| $`H(A)`$, $`I(S; A)`$ | The entropy of the actions, the mutual information of states and actions. | [DemInf](#deminf-mutual-information-score) |
| $`I_{\text{up,params}}`$, $`I_{\text{up,loss}}`$ | The parameter influence and the loss influence of up-weighting a point. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`\lambda`$ | The damping weight in $`\lambda I`$. In the Vendi score, $`\lambda_i`$ are eigenvalues. | [Section 3.1](#31-influence-functions-koh--liang-2017) |
| $`\eta_i`$, $`\theta_{t_i}`$ | The learning rate and the parameters at checkpoint $`i`$. | [Section 3.2](#32-tracin-pruthi-2020) |
| $`\phi(z)`$, $`\Phi`$, $`P`$ | TRAK: the projected gradient of $`z`$, the stack of training features, the Gaussian projection. | [Section 3.3](#33-trak-park-et-al-2023) |
| $`G`$, $`A_l`$, $`S_l`$ | The Gauss-Newton Hessian and its two Kronecker factors for layer $`l`$. | [Section 3.4](#34-ek-fac-influence-for-llms-grosse-et-al-2023) |
| $`v_i`$ | The per-example gradient of a layer. | [Section 3.5](#35-datainf-kwon-et-al-2024) |
| $`U(S)`$ | The utility of a model trained on subset $`S`$. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`\Delta_j(z^*)`$ | The marginal contribution of $`z^*`$ at cardinality $`j`$. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`\psi`$ | A data value: $`\psi_{\text{shap}}`$ for Data Shapley, $`\psi_{\text{semi}}`$ for Beta Shapley. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`\alpha`$, $`\beta`$ | The parameters of the Beta weights. In DoReMi and Re-Mix, $`\alpha`$ holds the domain weights. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`\zeta_1`$ | A term of the variance bound of Beta Shapley (Thm 1). The note does not define it. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`\mathcal{D}`$, $`\mathcal{D}_i`$ | The dataset, the data of domain $`i`$. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`S`$ | A subset of the data. In $`I(S; A)`$: the states. | [Section 3.6](#36-data-shapley-and-beta-shapley) |
| $`k`$ | The coreset size. Also the TRAK projection size, the number of domains and the number of neighbors in k-NN. | [Section 3.7](#37-coreset-selection) |
| $`\gamma_j`$ | The CRAIG weight of $`j`$: the size of the cluster assigned to $`j`$. | [Section 3.7](#37-coreset-selection) |
| $`g_x`$, $`\hat{y}`$, $`h(x)`$ | BADGE: the hallucinated gradient, the predicted label, the penultimate feature. | [Section 3.8](#38-active-learning) |
| $`\pi_\theta`$, $`\pi_{\text{ref}}`$ | The policy under training, the reference policy. | [Section 3.11](#311-data-mixture-optimization-doremi-to-re-mix) |
| $`\Delta^k`$ | The set of possible weight vectors over $`k`$ domains. | [Section 3.11](#311-data-mixture-optimization-doremi-to-re-mix) |
| $`\tau`$, $`\xi`$ | A rollout, a demonstration. In TRAK, $`\tau(z)_i`$ is the attribution score. | [CUPID](#cupid-influence-on-return) |
| $`\Psi_{a\text{-inf}}`$, $`\Psi_{\pi\text{-inf}}`$ | The CUPID action influence and performance influence. | [CUPID](#cupid-influence-on-return) |
| $`J`$, $`R(\tau)`$, $`m`$ | The closed-loop return of the policy, the return of one rollout in $`\{-1, +1\}`$, the number of rollouts. | [CUPID](#cupid-influence-on-return) |
| $`T`$, $`v_{\max}`$, $`\dddot{x}`$ | The length of a trajectory, the maximum speed, the jerk. | [Smoothness metrics](#smoothness-and-telemetry-metrics-2026) |
| $`K`$, $`\mathrm{VS}`$ | The kernel matrix, the Vendi score. | [Vendi score](#vendi-score) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| BC | behavior cloning |
| CG | conjugate gradient |
| CPU | central processing unit |
| dedup | deduplication |
| demo | demonstration |
| DPP | determinantal point process |
| DRO | distributionally robust optimization |
| EK-FAC | eigenvalue-corrected Kronecker-factored approximate curvature |
| GPU | graphics processing unit |
| HVP | Hessian-vector product |
| IF | influence function |
| IHVP | inverse-Hessian-vector product |
| K-FAC | Kronecker-factored approximate curvature |
| k-NN | k-nearest-neighbor |
| LDLJ | log-dimensionless jerk |
| LDS | linear datamodeling score |
| LLM | large language model |
| LoRA | low-rank adaptation |
| LOO | leave-one-out |
| MC | Monte Carlo |
| MH | multi-human (robomimic data from six operators) |
| MI | mutual information |
| ML | machine learning |
| MLP | multilayer perceptron |
| OOD | out-of-distribution |
| OTA | over-the-air |
| PBRF | proximal Bregman response function |
| PH | proficient-human (robomimic data from one operator) |
| pp | percentage points |
| RL | reinforcement learning |
| SGD | stochastic gradient descent |
| sim | simulation |
| SOTA | state-of-the-art |
| SSL | self-supervised learning |
| teleop | teleoperation |
| TF-IDF | term frequency-inverse document frequency |
| TPU | tensor processing unit |
| UMI | Universal Manipulation Interface |
| VAE | variational autoencoder |
| VLA | vision-language-action model |
| VLM | vision-language model |
| VQA | visual question answering |
| VS | Vendi score |

## 1. Executive summary

> **Plain words.** Not every training sample helps the model. Measure which samples help, then filter, weight and collect data by that measure.

1. **Data valuation answers "what would the model do without this sample?"** Two tool families dominate:
   - *Counterfactual retraining*: leave-one-out, Data Shapley, datamodels. The cost is hundreds to thousands of runs.
   - *Gradient-based approximations*: influence functions, TracIn, TRAK, DataInf, EK-FAC (eigenvalue-corrected Kronecker-factored approximate curvature). The cost is roughly one extra training run.
2. **Influence functions estimate the effect of up-weighting a training point via a Hessian-inverse-vector product** (Koh & Liang 2017).
   - They are fragile for deep non-convex nets (Basu et al. 2021).
   - They approximate the *proximal Bregman response function*, not true leave-one-out retraining (Bae et al. 2022).
   - That is still good enough for ranking, mislabel detection and curation.
3. **For robot policies, loss-influence is not enough. You need influence on closed-loop return.**
   - CUPID (CoRL 2025) links each demonstration (demo) to policy success.
   - It does this by combining REINFORCE-style policy gradients with TRAK-based parameter influence.
   - CUPID trains state-of-the-art diffusion policies on RoboMimic with under 33% of the data.
   - ATHENA (June 2026) scales the same idea to billion-parameter vision-language-action models (VLAs). The speed-up is about 313x.
4. **Cheap, policy-free quality signals exist and work surprisingly well.**
   - DemInf (RSS 2025) scores demos by their contribution to the mutual information $`I(S; A) = H(A) - H(A \mid S)`$.
   - DemInf estimates the mutual information with a k-nearest-neighbor (k-NN) estimator (KSG) on variational autoencoder (VAE) latents.
   - Smoothness metrics (spectral arc length, jerk) catch bad teleoperation (teleop) episodes at collection time.
   - Telemetry checks (joint-limit saturation, gripper chatter, stalls) catch them at collection time too.
5. **Diversity beats volume in imitation learning.** Data Scaling Laws (Lin et al., ICLR 2025 oral):
   - Generalization follows an approximate power law in the number of environments and objects.
   - About 50 demos for each environment-object pair saturate.
   - 32 environments x 1 object x 50 demos give 85% to 92% success on unseen objects in unseen rooms.
   - 4 people collected these demos in one afternoon with the Universal Manipulation Interface (UMI).
6. **Mixture weights matter as much as filtering.** Re-Mix (Hejna et al. 2024):
   - Re-Mix adapts the group distributionally robust optimization (group-DRO) of DoReMi to robot data.
   - The group-DRO works on the *excess* behavior cloning (BC) loss.
   - The adaptations: per-domain Gaussian action normalization, discretized actions, aggressive early stopping.
   - Re-Mix beats uniform weighting by 38% and the hand-tuned RT-X mix by 32%.
   - A 25% Re-Mix subset of Bridge/OpenX trains competitive policies.
7. **Semantic deduplication (dedup) is the cheapest large win at web scale.**
   - SemDeDup removes 50% of LAION-440M. The ImageNet zero-shot loss is about 0.5 percentage points (pp), and the training time halves.
   - D4 is a pipeline: MinHash, then SemDeDup, then self-supervised learning (SSL) prototypes.
   - D4 gives about 20% compute savings and up to +2% downstream for 6.7B large language models (LLMs).
   - Caveat for robotics: visual-embedding dedup ignores actions.
8. **Coreset and active-learning selectors are proxies for the same objective.** The objective: cover the distribution while preferring informative points.
   - k-center greedy: a 2-approximation to k-center.
   - CRAIG: submodular facility location on gradients.
   - GLISTER: bilevel on validation loss.
   - Moderate coreset: median distance to class centroid.
   - BALD/BatchBALD: mutual information with parameters.
   - BADGE: k-means++ on hallucinated last-layer gradients.
   - Random selection remains a strong baseline at moderate pruning ratios.
9. **Industry closes the loop with rollouts, not only offline scores.**
   - Physical Intelligence's $`\pi^{*}_{0.6}`$ / RECAP labels *all* experience with a learned value function.
   - "All experience" means demos, autonomous rollouts and expert interventions.
   - It conditions the VLA on advantage rather than discarding failures.
   - Results: espresso throughput from 5 to 18+ per hour, more than 90% success over 18 h.
   - Tesla's data engine uses fleet triggers + shadow mode to mine rare cases.
   - Google DeepMind trained Gemini Robotics on thousands of hours from an ALOHA-2 fleet collected over 12 months.
10. **Systems view for the interview.**
    - The collection decision sets the diversity ceiling. The decision: which environments/objects, which operators.
    - Curation (dedup, quality filtering, mixture weights) sets the effective sample efficiency.
    - Evaluation rollouts are the ground truth for valuation (CUPID, Demo-SCORE).
    - Evaluation rollouts are also the most expensive resource.
    - So budget them and feed their labels back into the next collection round.

## 2. Key facts with source URLs

### 2.1 Influence functions and gradient-based attribution

> **Plain words.** These methods use gradients to estimate how much one training sample changed the model.

- **Koh & Liang (ICML 2017): influence functions.**
  - They introduce influence functions for machine learning (ML).
  - The method needs only gradient and Hessian-vector-product oracle access.
  - Rule: $`I_{\text{up,params}}(z) = -H^{-1} \nabla_\theta L(z, \hat{\theta})`$.
  - Sources: [arXiv 1703.04730](https://arxiv.org/abs/1703.04730), [PMLR v70 koh17a](https://proceedings.mlr.press/v70/koh17a.html).
- **Basu, Pope, Feizi (ICLR 2021): "Influence Functions in Deep Learning Are Fragile".**
  - Influence functions are accurate for shallow nets.
  - They are often erroneous for deep nets.
  - Weight decay improves the estimates.
  - The accuracy varies strongly by test point.
  - Source: [arXiv 2006.14651](https://arxiv.org/abs/2006.14651).
- **Bae et al. (NeurIPS 2022): "If Influence Functions are the Answer, Then What is the Question?".**
  - Practical influence-function (IF) estimates match the proximal Bregman response function (PBRF).
  - They do not match leave-one-out retraining.
  - They are still useful for finding influential/mislabeled examples.
  - Source: [arXiv 2209.05364](https://arxiv.org/abs/2209.05364).
- **Pruthi et al. (NeurIPS 2020): TracIn.**
  - TracIn sums learning-rate-weighted gradient dot products over checkpoints.
  - The identity replaces the Hessian.
  - It cherry-picks layers for scale.
  - Source: [arXiv 2002.08484](https://arxiv.org/abs/2002.08484).
- **Park, Georgiev, Ilyas, Leclerc, Madry (ICML 2023): TRAK.**
  - TRAK linearizes the model output.
  - TRAK uses a random Gaussian projection (Johnson-Lindenstrauss).
  - TRAK is 2 to 3 orders of magnitude cheaper than comparably effective methods.
  - BERT attribution takes 17 h. Retraining-based methods take 125 GPU-days.
  - The evaluation uses the linear datamodeling score (LDS).
  - Sources: [arXiv 2303.14186](https://arxiv.org/abs/2303.14186), [gradientscience.org/trak](https://gradientscience.org/trak/), [GitHub MadryLab/trak](https://github.com/MadryLab/trak).
- **Grosse et al. (Anthropic, 2023): EK-FAC influence for LLMs.**
  - They scale influence functions to 810M/6.4B/22B/52B LLMs.
  - The tools are EK-FAC, term frequency-inverse document frequency (TF-IDF) pre-filtering and query batching.
  - Influence is sparse.
  - Influence becomes more abstract with scale.
  - Influence collapses when the order of the key phrase flips.
  - Source: [arXiv 2308.03296](https://arxiv.org/abs/2308.03296).
- **Kwon et al. (ICLR 2024): DataInf.**
  - DataInf gives a closed-form inverse of $`(\lambda I + \text{rank-one})`$ terms. It swaps inversion and averaging.
  - It is orders of magnitude faster on RoBERTa-large, Llama-2-13B-chat and Stable Diffusion v1.5 with low-rank adaptation (LoRA).
  - Sources: [arXiv 2310.00902](https://arxiv.org/abs/2310.00902), [GitHub ykwon0407/DataInf](https://github.com/ykwon0407/DataInf).

### 2.2 Shapley-style valuation

> **Plain words.** Treat the samples as the players of one team. Give each sample its average share of the team result.

- **Ghorbani & Zou (ICML 2019): Data Shapley.**
  - The value is the average marginal contribution across all cardinalities.
  - Sources: [PMLR v97 ghorbani19c PDF](https://proceedings.mlr.press/v97/ghorbani19c/ghorbani19c.pdf), [GitHub amiratag/DataShapley](https://github.com/amiratag/DataShapley).
- **Kwon & Zou (AISTATS 2022): Beta Shapley.**
  - Drop the efficiency axiom. The result is a semivalue.
  - The cardinality weights of the semivalue have the shape of $`\operatorname{Beta}(\alpha, \beta)`$.
  - $`\operatorname{Beta}(16, 1)`$ emphasizes small subsets and wins on noisy-label detection.
  - **Check.** Verified from the PDF:
    - Eq. 3 to 5 and Fig. 1 to 3.
    - The signal-to-noise of marginal contributions decays with cardinality as $`\operatorname{Var} \sim O(j^2 \zeta_1 / n)`$.
  - Source: [PMLR v151 kwon22a PDF](https://proceedings.mlr.press/v151/kwon22a/kwon22a.pdf).

### 2.3 Coresets, active learning, distillation

> **Plain words.** Train on a small, well-chosen part of the data. Or choose which new samples to label next.

- **DeepCore library/benchmark (Guo, Zhao, Bai 2022).** DeepCore groups the methods into these families:
  - Geometry: CD, Herding, k-Center Greedy.
  - Uncertainty: least confidence, entropy, margin.
  - Error/loss: Forgetting, GraNd.
  - Decision boundary: Cal, DeepFool.
  - Gradient matching: CRAIG, GradMatch.
  - Bilevel: GLISTER.
  - Submodular: Graph Cut, Facility Location.
  - Source: [GitHub PatrickZH/DeepCore](https://github.com/PatrickZH/DeepCore).
- **2025 coreset survey.**
  - Random/Forgetting/GradMatch/Herding/CRAIG are cheapest.
  - k-Center Greedy and DeepFool are much slower.
  - GraNd costs 125 min on CIFAR-scale and about 1.5 days on ImageNet-1K on one RTX A6000.
  - Source: [arXiv 2505.17799 PDF](https://arxiv.org/pdf/2505.17799).
- **Sener & Savarese (ICLR 2018).**
  - They treat active learning as k-center.
  - Greedy gives a 2-approximation.
  - Source: [GitHub ozansener/active_learning_coreset](https://github.com/ozansener/active_learning_coreset).
- **Moderate coreset (Xia et al., ICLR 2023).**
  - Keep samples whose distance to the class centroid is closest to the class median.
  - Source: [GitHub tmllab/2023_ICLR_Moderate-DS](https://github.com/tmllab/2023_ICLR_Moderate-DS).
- **GLISTER (Killamsetty et al., AAAI 2021).**
  - Bilevel subset selection that maximizes the validation log-likelihood.
  - Source: [ar5iv 2012.10630](https://ar5iv.labs.arxiv.org/html/2012.10630).
- **BADGE (Ash et al., ICLR 2020).**
  - k-means++ seeding on hallucinated last-layer gradients.
  - No hyper-parameters.
  - Source: [arXiv 1906.03671](https://arxiv.org/abs/1906.03671).
- **BatchBALD (Kirsch et al., NeurIPS 2019).**
  - Joint mutual information of a batch with parameters.
  - Submodular, greedy $`(1 - 1/e)`$.
  - Source: [NeurIPS 2019 abstract](https://proceedings.neurips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html).
- **Dataset distillation surveys.**
  - Families: meta-model matching, gradient matching, trajectory matching, distribution matching.
  - Scalability to ImageNet-1K/21K is the current frontier.
  - Sources: [arXiv 2502.05673](https://arxiv.org/abs/2502.05673), [GitHub Guang000/Awesome-Dataset-Distillation](https://github.com/Guang000/Awesome-Dataset-Distillation).

### 2.4 Dedup and mixtures

> **Plain words.** Remove near-copies. Then choose how much each data source counts in the training mix.

- **SemDeDup (Abbas et al. 2023).**
  - Embeddings: CLIP embeddings.
  - Clustering: k-means with 50,000 clusters (LAION) / 11,000 (C4, OPT-125M last-token embedding).
  - In each near-duplicate group, keep the item with the *lowest* cosine similarity to the centroid.
  - 50% of LAION has a duplicate at $`\epsilon = 0.03`$ and 30% at $`\epsilon = 0.00095`$.
  - Removing 50% costs about 0.47 pp ImageNet and halves training time.
  - C4: 10% to 15% less compute for equal performance.
  - Sources: [arXiv 2303.09540](https://arxiv.org/abs/2303.09540), [ar5iv 2303.09540](https://ar5iv.labs.arxiv.org/html/2303.09540).
- **D4 (Tirumala et al. 2023).**
  - Pipeline: MinHash, then SemDeDup, then SSL prototypes.
  - 20% efficiency gain and up to +2% average accuracy over 16 tasks at 6.7B.
  - Smart repetition of curated data beats fresh random data.
  - Source: [arXiv 2308.12284](https://arxiv.org/abs/2308.12284).
- **DoReMi (Xie et al., NeurIPS 2023).**
  - A 280M proxy with Group DRO sets domain weights for an 8B model.
  - On The Pile: +6.5 pp average few-shot accuracy.
  - On The Pile: the model reaches the baseline accuracy with 2.6x fewer steps.
  - Source: [arXiv 2305.10429](https://arxiv.org/abs/2305.10429).
- **Re-Mix (Hejna, Bhateja, Jiang, Pertsch, Sadigh 2024).** Verified from PDF:
  - Bridge V2 split into 32 scene domains (50k demos).
  - The RT-X mix is 11 OpenX datasets (350k demos).
  - ResNet-50 encoder.
  - Discrete multilayer perceptron (MLP) head for the reference/DRO model.
  - Diffusion head for final policies.
  - 400k steps on tensor processing units (TPUs).
  - 10 trials for each task, 500+ real trials.
  - Re-Mix: +38% over uniform and +32% over human RT-X weights.
  - Human weights: only +6% over uniform.
  - Toto up-weighted more than 4x. Kuka and Cable-Routing down-weighted.
  - 25% subsets keep competitive performance.
  - Sources: [arXiv 2408.14037](https://arxiv.org/abs/2408.14037), [GitHub jhejna/remix](https://github.com/jhejna/remix).

### 2.5 Demonstration quality and curation for imitation learning

> **Plain words.** Some demos teach the robot well and others teach it bad habits. These works tell them apart.

- **Mandlekar et al. (CoRL 2021): robomimic study.**
  - Scope: 6 algorithms, 5 simulation (sim) + 3 real tasks.
  - PH (proficient-human): 200 demos from one operator.
  - MH (multi-human): 300 demos from six operators.
  - Lesson: history (BC-RNN/HBC) helps.
  - Lesson: the best validation-loss checkpoint is 50% to 100% worse than the best rollout checkpoint.
  - Lesson: removing the wrist camera costs 10% to 45%.
  - Lesson: removing pixel-shift augmentation drops Can from 73.3% to 26.7%.
  - Lesson: offline reinforcement learning (RL) (BCQ/CQL/IRIS) struggles on human data.
  - Lesson: quality and size matter more for Square/Transport.
  - Sources: [arXiv 2108.03298](https://arxiv.org/abs/2108.03298), [robomimic study page](https://robomimic.github.io/study/).
- **Belkhale, Cui, Sadigh (NeurIPS 2023): "Data Quality in Imitation Learning".**
  - They formalize quality via *action divergence* and *transition diversity*.
  - They do this through the lens of distribution shift.
  - Source: [arXiv 2306.02437](https://arxiv.org/abs/2306.02437).
- **Hejna et al. (RSS 2025): DemInf.**
  - Score: per-trajectory average pointwise mutual information (MI).
  - Estimator: KSG k-NN estimator on VAE latents with $`k \in \{5, 6, 7\}`$.
  - Results: +5% to 10% on RoboMimic, and wins on real ALOHA/Franka.
  - InfoNCE/MINE have higher variance on datasets of 50 to 300 demos.
  - Sources: [arXiv 2502.08623](https://arxiv.org/abs/2502.08623), [GitHub jhejna/demonstration-information](https://github.com/jhejna/demonstration-information).
- **Chen et al. (2025): Demo-SCORE.** The steps:
  1. Train on all demos.
  2. Roll out several checkpoints.
  3. Train a tiny success/failure classifier: 2 hidden layers x 8 units, cross-validated across checkpoints.
  4. Drop the demos that the classifier flags.
  - Result: +15% to 35% success.
  - Source: [arXiv 2503.03707](https://arxiv.org/abs/2503.03707).
- **Agia et al. (CoRL 2025): CUPID.**
  - Performance influence $`\Psi_{\pi\text{-inf}}`$ via a policy-gradient identity, with a TRAK backend.
  - Rollouts: $`m = 100`$ in sim / 25 real.
  - Less than 33% of the data yields state-of-the-art (SOTA) diffusion policies.
  - +38% on the Figure-8 rope task.
  - 90% or more on Transport MH with 33% data.
  - Sources: [arXiv 2506.19121](https://arxiv.org/abs/2506.19121), [CUPID project page](https://cupid-curation.github.io/), [GitHub agiachris/cupid](https://github.com/agiachris/cupid).
- **Lin/Hu et al. (ICLR 2025 oral): Data Scaling Laws.**
  - Setup: UMI + Diffusion Policy.
  - Scaling sweeps: 32 objects, 32 environments, 120 demos each.
  - Totals: more than 40k demos, more than 15k rollouts.
  - Recipe: 32 environment-object pairs x 50 demos.
  - Success in unseen environments with unseen objects:
    - Pour Water: 85.0%.
    - Mouse Arrangement: 92.5%.
    - Fold Towels: 87.5%.
    - Unplug Charger: 90.0%.
  - Sources: [arXiv 2410.18647](https://arxiv.org/abs/2410.18647), [Data Scaling Laws project page](https://data-scaling-laws.github.io/).
- **Kulkarni, Dhar, Cui (Apr 2026): RINSE smoothness metrics.**
  - Metrics: Spectral Arc Length and Trajectory-Envelope Distance.
  - +16% success with 1/6 of RoboMimic data.
  - +20% with half the data on a real robot.
  - Spearman $`\rho \ge 0.89`$ with learned domain weights.
  - Source: [arXiv 2604.23000](https://arxiv.org/abs/2604.23000).
- **Xu et al. (Jun 2026): ATHENA.**
  - Kronecker-structured projections + a random truncated Hessian inverse of rank $`r`$.
  - About 313x faster influence for billion-parameter VLAs.
  - 50% (sim) / 66.7% (real) of demos match full-data fine-tuning over 50 tasks.
  - Source: [arXiv 2606.16208](https://arxiv.org/abs/2606.16208).
- **Narayanan et al. (Siemens, May 2026): DQAF.**
  - Per-episode telemetry metrics: action-range saturation, log-dimensionless jerk, gripper chatter, static fraction.
  - DQAF fuses these metrics with vision-language model (VLM) subtask progress and an LLM feedback generator.
  - Hardware: Unitree G1 + Meta Quest hand tracking.
  - Pilot with 3 novice operators on 2 tasks.
  - Source: [arXiv 2605.26349](https://arxiv.org/abs/2605.26349).

### 2.6 Diversity / coverage metrics

> **Plain words.** These metrics say how varied a dataset is.

- **Vendi Score (Friedman & Dieng, TMLR 2023).**
  - Definition: exp of the Shannon entropy of the eigenvalues of the trace-normalized kernel matrix.
  - Reference-free.
  - The score is 1 if all are identical and $`n`$ if all are orthogonal.
  - Source: [arXiv 2210.02410](https://arxiv.org/abs/2210.02410).
- **Improved Precision/Recall (Kynkäänniemi et al., NeurIPS 2019).**
  - k-NN manifold membership test.
  - Precision means fidelity. Recall means coverage.
  - Source: [GitHub kynkaat/improved-precision-and-recall-metric](https://github.com/kynkaat/improved-precision-and-recall-metric).
- **Green-VLA (Feb 2026): DataQA pipeline.**
  - Multi-stage episode filtering: missing cameras/frames, length, motion-activity thresholds.
  - Visual diversity via DINOv3 features.
  - State-space diversity via the Frobenius norm of the state covariance.
  - Source: [arXiv 2602.00919](https://arxiv.org/abs/2602.00919).

### 2.7 Industry practice

> **Plain words.** Companies collect robot data at fleet scale. They feed the results of real runs back into training.

- **Physical Intelligence** $`\pi^{*}_{0.6}`$ / **RECAP (Nov 2025).**
  - Value function over demos + autonomous rollouts + interventions.
  - Advantage-conditioned VLA.
  - Espresso: from 5 to 18+ successes per hour (3.5x), more than 90% success during 18 h.
  - 59 factory boxes.
  - Failure rates cut 2x or more.
  - Sources: [pi.website blog pistar06](https://www.pi.website/blog/pistar06), [arXiv 2511.14759](https://arxiv.org/abs/2511.14759).
- **Physical Intelligence** $`\pi_{0.5}`$.
  - About 400 h of mobile-manipulation data.
  - Performance approaches an in-distribution baseline after about 100 training environments.
  - Web data gives the largest out-of-distribution (OOD) boost.
  - Source: [pi.website blog pi05](https://www.pi.website/blog/pi05).
- **Google DeepMind Gemini Robotics (2025).**
  - Thousands of hours of teleop from a fleet of ALOHA 2 robots over 12 months, thousands of tasks.
  - Source: [arXiv 2503.20020v1](https://arxiv.org/html/2503.20020v1).
- **Tesla data engine.**
  - Loop: fleet triggers + shadow mode + retrain + over-the-air (OTA).
  - "over 200 triggers" reported (secondary sources).
  - Sources: [Medium article by kargarisaac, part 4](https://kargarisaac.medium.com/active-learning-data-selection-data-auto-labeling-and-simulation-in-autonomous-driving-part-4-dc985e2c83f9), [arXiv 2401.12888v1](https://arxiv.org/html/2401.12888v1).
- **NVIDIA NeMo Curator (per Pebblous report citing NVIDIA blogs).**
  - Embedding dedup/clustering of 20M hours of video in two weeks on Blackwell GPUs.
  - Source: [Pebblous report](https://blog.pebblous.ai/report/robot-data-curation-closed-loop-gap/en/).

## 3. Concepts explained

### 3.1 Influence functions (Koh & Liang 2017)

> **Plain words.** Give one training sample a little more weight. Then measure how far the model and its test loss move.

**Setup.** The trained parameters minimize the average training loss:

```math
\hat{\theta} = \arg\min_\theta \frac{1}{n} \sum_i L(z_i, \theta)
```

Up-weight one training point $`z`$ by $`\epsilon`$:

```math
\hat{\theta}_{\epsilon, z} = \arg\min \frac{1}{n} \sum_i L(z_i, \theta) + \epsilon L(z, \theta)
```

**Rule.** A first-order expansion gives three results.

**Parameter influence:**

```math
I_{\text{up,params}}(z) = \left. \frac{d\hat{\theta}_{\epsilon, z}}{d\epsilon} \right\rvert_{\epsilon = 0} = -H_{\hat{\theta}}^{-1} \nabla_\theta L(z, \hat{\theta}), \qquad H_{\hat{\theta}} = \frac{1}{n} \sum_i \nabla_\theta^2 L(z_i, \hat{\theta})
```

**Loss influence on a test point:**

```math
I_{\text{up,loss}}(z, z_{\text{test}}) = -\nabla_\theta L(z_{\text{test}}, \hat{\theta})^\top H_{\hat{\theta}}^{-1} \nabla_\theta L(z, \hat{\theta})
```

**Removing** $`z`$ corresponds to $`\epsilon = -1/n`$, so:

```math
\Delta L(z_{\text{test}}) \approx -\frac{1}{n} I_{\text{up,loss}}(z, z_{\text{test}})
```

| Symbol | Meaning |
|---|---|
| $`\hat{\theta}`$ | The parameters that minimize the average training loss. |
| $`z`$ | One training point. |
| $`\epsilon`$ | The weight that the training point $`z`$ gets on top. |
| $`z_{\text{test}}`$ | A test point. |

**Steps.** The computation:

1. Never form $`H`$.
2. Solve $`H v = \nabla L(z_{\text{test}})`$ with conjugate gradient or the LiSSA stochastic recursion.
   - Both use Hessian-vector products.
   - Each Hessian-vector product costs one extra backward pass.
3. Take dot products with per-example gradients.
4. Add damping $`\lambda I`$, because $`H`$ is indefinite for non-convex nets.

**Limit.** Practical caveats:

1. **Non-convexity** makes $`H^{-1}`$ ill-defined.
   - Estimates are fragile for deep nets.
   - Estimates depend on weight decay and on which test point you probe (Basu 2021).
2. **What you get is the PBRF** (Bae 2022).
   - The PBRF is the response of the model when it is *fine-tuned* from $`\hat{\theta}`$ with a proximity penalty.
   - That is fine for ranking and mislabel detection.
   - That is not fine for predicting retraining outcomes.
3. **Group effects are non-additive.**
   - Summing single-point influences over a large subset over- or under-estimates the real effect of removing it.
4. **Cost** scales with the number of test points x inverse-Hessian-vector-product (IHVP) solves.
   - For a robot dataset of thousands of demos and a diffusion policy, the cost is comparable to a training run.
   - The CUPID authors say exactly this.

### 3.2 TracIn (Pruthi 2020)

> **Plain words.** Replay the training. Add up how much each training step on one sample helped another sample.

**Idea.** Drop the Hessian. Trace the optimizer instead.

**Rule.** With checkpoints $`\theta_{t_1}, \dots, \theta_{t_C}`$ and learning rates $`\eta_i`$:

```math
\operatorname{TracInCP}(z, z') = \sum_{i=1}^{C} \eta_i \, \nabla L(\theta_{t_i}, z) \cdot \nabla L(\theta_{t_i}, z')
```

**Intuition.** How much did every stochastic gradient descent (SGD) step that visited $`z`$ reduce the loss on $`z'`$?

**Why it matters.** Self-influence $`\operatorname{TracIn}(z, z)`$ is a strong mislabel/outlier detector.

**Limit.** TracIn is cheap (gradients only).
But it needs saved checkpoints.
It is sensitive to the choice of checkpoints.

### 3.3 TRAK (Park et al. 2023)

> **Plain words.** Shrink each gradient to a short vector. Then compare the training samples with the target in that small space.

**Steps.**

1. Linearize the model output $`f`$ around the trained weights.
   - For classification, $`f`$ is the logit margin $`\log(p / (1 - p))`$.
2. Randomly project the gradients: $`\phi(z) = P^\top \nabla_\theta f(z; \theta^*)`$.
   - The projection $`P \in \mathbb{R}^{p \times k}`$ is Gaussian.
3. Stack the training features into $`\Phi`$.
4. Compute the attribution of training point $`i`$ for target $`z`$. The formula is below the list.
5. Average over $`M`$ independently trained models.

```math
\tau(z)_i = \phi(z)^\top (\Phi^\top \Phi)^{-1} \phi(z_i) \cdot (1 - p_i)
```

**Interpretation.** A kernel-regression / one-step-Newton estimate in the projected gradient space (the "after kernel").

**Evaluation.** The linear datamodeling score (LDS).
The LDS is the correlation between predicted and actual re-training outcomes on random subsets.

**Numbers.** Reported about 100x cheaper than methods of comparable accuracy.

**Why it matters.** CUPID and ATHENA use TRAK-style estimators for robot policies.

### 3.4 EK-FAC influence for LLMs (Grosse et al. 2023)

> **Plain words.** Replace the huge curvature matrix by small blocks, one for each layer. Then the inverse is cheap.

**Steps.**

1. Replace $`H`$ by the Gauss-Newton Hessian $`G`$.
2. Approximate $`G`$ block-diagonally per layer with Kronecker-factored approximate curvature (K-FAC): $`G_l \approx A_l \otimes S_l`$.
3. EK-FAC keeps the Kronecker eigenbasis.
4. EK-FAC re-fits the eigenvalues to the true gradient variances.
5. Then $`(G + \lambda I)^{-1} v`$ is a cheap eigen-space rescaling.

| Symbol | Meaning |
|---|---|
| $`A_l`$ | Covariance of layer inputs |
| $`S_l`$ | Covariance of output gradients |

**Numbers.** This scales to 52B parameters, together with two more tools:

- TF-IDF pre-filtering of candidate training sequences.
- Batching many queries.

**Findings.**

- Influence is sparse: a handful of sequences dominate.
- Semantically related reasoning, not keyword overlap, influences larger models.
- Influence collapses when the word order of a key phrase flips.
- This is a reminder that influence tracks surface statistics as much as "understanding".

### 3.5 DataInf (Kwon et al. 2024)

> **Plain words.** Invert many tiny matrices with a formula and average the results. Do not invert one large matrix.

**Rule.** For a layer with per-example gradients $`v_i`$ (small when using LoRA), approximate:

```math
\left( \lambda I + \frac{1}{n} \sum_i v_i v_i^\top \right)^{-1} \approx \frac{1}{n} \sum_i \left( \lambda I + v_i v_i^\top \right)^{-1} = \frac{1}{n} \sum_i \frac{1}{\lambda} \left( I - \frac{v_i v_i^\top}{\lambda + \lVert v_i \rVert^2} \right)
```

**Idea.** The swap of "inverse of average" to "average of inverses" is exact in rank-one form (Sherman-Morrison).
So influence becomes a closed-form sum of dot products.

**Limit.** The approximation error grows with layer width.

**Use it when.** Because of this error, the fit depends on the kind of fine-tuning:

- A good match: parameter-efficient fine-tuning (LoRA adapters of a VLA).
- Less so: full fine-tuning.

### 3.6 Data Shapley and Beta Shapley

> **Plain words.** Add one sample to many different subsets of the data. The value of the sample is the average gain that it brings.

**Setup.** Let $`U(S)`$ be the utility of a model trained on subset $`S`$.
Examples of a utility: validation accuracy, or robot success rate.

**Rule.** Marginal contribution at cardinality $`j`$:

```math
\Delta_j(z^*) = \frac{1}{\binom{n-1}{j-1}} \sum_{S \subseteq \mathcal{D} \setminus \{z^*\},\ \lvert S \rvert = j-1} \left[ U(S \cup \{z^*\}) - U(S) \right]
```

**Data Shapley.** Equal weight on every cardinality:

```math
\psi_{\text{shap}}(z^*) = \frac{1}{n} \sum_{j=1}^{n} \Delta_j(z^*)
```

- It is the unique value that satisfies linearity, null player, symmetry and efficiency.
- Efficiency: $`\sum \psi = U(\mathcal{D})`$.

**Leave-one-out.**

```math
\Delta_n(z^*) = U(\mathcal{D}) - U(\mathcal{D} \setminus \{z^*\})
```

Cook's distance is the squared-norm analogue.

**Beta Shapley.** Drop efficiency. The result is a semivalue:

```math
\psi_{\text{semi}}(z^*) = \frac{1}{n} \sum_j \binom{n-1}{j-1}\, w(j)\, \Delta_j(z^*) \quad \text{with} \quad w^{(n)}_{\alpha,\beta}(j) = n \cdot \frac{\operatorname{Beta}(j+\beta-1,\ n-j+\alpha)}{\operatorname{Beta}(\alpha, \beta)}
```

| Setting | Effect |
|---|---|
| $`(\alpha, \beta) = (1, 1)`$ | Recovers Data Shapley. |
| $`\alpha \ge \beta = 1`$, for example $`\operatorname{Beta}(16, 1)`$ | Emphasizes small cardinalities, where the signal-to-noise ratio of $`\Delta_j`$ is highest. |
| $`\operatorname{Beta}(1, \beta)`$ with large $`\beta`$ | Approaches leave-one-out (LOO). |

Why the signal-to-noise ratio is highest at small cardinalities:

- $`\operatorname{Var}(\Delta_j) \sim O(j^2 \zeta_1 / n)`$.
- Clean vs noisy points become indistinguishable for $`j`$ above about 150 out of 200 in the paper's experiments.

**Cost.**

- Exact computation needs $`2^n`$ trainings.
- Monte-Carlo permutation sampling needs on the order of hundreds to thousands of re-trainings.
- So it is only feasible with cheap surrogate utilities or for small demo sets.
- A cheap surrogate: KNN-Shapley is exact in $`O(n \log n)`$ for a k-NN utility.
- For robot demos the utility (success rate) requires rollouts.
- That makes exact Shapley impractical beyond toy scales.
- CUPID's influence-on-return is the tractable substitute.

### 3.7 Coreset selection

> **Plain words.** Keep a small subset that stands for the full dataset. Training on the subset must give about the same model.

**Problem.** Choose $`S \subset \mathcal{D}`$ with $`\lvert S \rvert = k`$, such that training on $`S`$ approximates training on $`\mathcal{D}`$.

**k-center greedy (Sener & Savarese 2018).** Iteratively add this point, in feature space:

```math
x^* = \arg\max_{x \in \mathcal{D} \setminus S} \min_{s \in S} d(x, s)
```

- It is a 2-approximation to the NP-hard k-center problem.
- The cost is $`O(\lvert \mathcal{D} \rvert \cdot k)`$ distance evaluations.
- That cost is why it is the slowest method in DeepCore-style benchmarks.
- It ignores labels.

**CRAIG (Mirzasoleiman et al. 2020).** Find $`S`$ and weights $`\gamma`$ that minimize:

```math
\sum_i \min_{j \in S} \lVert \nabla \ell_i - \nabla \ell_j \rVert
```

- A weighted subset gradient approximates the full gradient.
- This is a facility-location problem.
- The problem is submodular, so greedy gets a $`(1 - 1/e)`$ guarantee.
- $`\gamma_j`$ is the size of the cluster assigned to $`j`$.
- In practice, CRAIG uses last-layer gradients per class.

**GLISTER (Killamsetty et al. 2021).** A bilevel problem:

```math
\arg\max_{\lvert S \rvert \le k} \sum_{\text{val}} \log p(y \mid x; \theta^*(S)) \quad \text{with} \quad \theta^*(S) = \arg\min_\theta \sum_{S} L
```

- A one-step Taylor approximation of the inner problem turns the outer problem into a greedy selection.
- The greedy selection is robust to label noise and class imbalance.

**Moderate coreset (Xia et al. 2023).**

- The score is the distance to the class centroid in embedding space.
- Keep points whose score is closest to the class median.
- This drops both redundant easy points near the centre and outliers far away.
- It is embarrassingly cheap and transfers across architectures.

**Submodular selection.**

- Facility location: $`F(S) = \sum_i \max_{j \in S} \operatorname{sim}(i, j)`$.
- Graph cut.
- Log-det, which is like a determinantal point process (DPP).
- All admit greedy $`(1 - 1/e)`$ with lazy evaluation.

**Limit.** Caveat:

- Benchmark evidence (DeepCore, later surveys): at moderate pruning ratios many selectors barely beat random sampling.
- At aggressive ratios "hard-example" selectors (GraNd, Forgetting) can underperform random.
- The reason: they over-sample outliers.
- For robot data the embedding choice decides what "coverage" means.
- The embedding choice: visual features vs. state-action features.
- Visual coresets can throw away rare *actions*.

### 3.8 Active learning

> **Plain words.** Ask for the label that teaches the model the most. Do not ask for many labels of the same kind.

**Uncertainty.**

| Score | Formula |
|---|---|
| Entropy | $`H[p(y \mid x)]`$ |
| Margin | $`p_1 - p_2`$ |
| Least confidence | $`1 - p_1`$ |

**BALD.**

```math
a(x) = H[y \mid x, \mathcal{D}] - \mathbb{E}_{\theta \sim p(\theta \mid \mathcal{D})} H[y \mid x, \theta]
```

- This is the mutual information between the label and the parameters.
- The second term removes aleatoric noise.
- So BALD prefers points where models *disagree* rather than points that are intrinsically ambiguous.
- Estimated with Monte Carlo (MC) dropout or ensembles.

**BatchBALD.** $`I[y_1, \dots, y_B ; \theta]`$ for the whole batch.

- Submodular, so greedy gets $`(1 - 1/e)`$.
- It avoids picking $`B`$ near-identical high-BALD points.

**BADGE.**

1. For each unlabeled $`x`$, compute the hallucinated last-layer gradient $`g_x`$ with the predicted label $`\hat{y} = \arg\max p`$. The formula is below the list.
2. Seed k-means++ on $`\{g_x\}`$ to pick $`B`$ points.

```math
g_x = (p - e_{\hat{y}}) \otimes h(x)
```

- The formula: softmax minus one-hot, outer product with the penultimate feature.
- Its norm encodes uncertainty and its direction encodes content.
- The result: diverse *and* uncertain with no hyper-parameters.

**Robotics translation.**

- "labels" are expensive demonstrations or rollouts.
- Uncertainty is the ensemble disagreement of the policy or of a value function on candidate states/scenes.
- Diversity is k-center over scene embeddings.
- The acquisition target is "which environment/object should the next teleop session cover".
- Compare the scaling-law finding: new environments are worth more than more demos in the same environment.

### 3.9 Dataset distillation

**Scope.** Context only.

> **Plain words.** Make a tiny artificial dataset that trains a model like the full dataset does.

**Idea.** Synthesize a tiny dataset whose training dynamics match the full dataset.

| Family | What it matches |
|---|---|
| Gradient matching | Match $`\nabla_\theta L`$ on synthetic vs real per step. |
| Trajectory matching | Match parameter trajectories over many steps. |
| Distribution matching | Match feature moments, no bilevel. |
| Meta-model matching | Unroll training and back-propagate through it. |

**Limit.**

- Strong on CIFAR/ImageNet subsets, still immature at ImageNet-1K/21K scale.
- No established results for sequential robot demonstrations.
- The reason: the bilevel cost with rollouts-based utility is prohibitive.
- So treat it as a research direction, not a tool.

### 3.10 Semantic dedup and diversification

> **Plain words.** Find the samples that mean the same thing. Keep one sample of each group.

**SemDeDup.** The steps:

1. Embed: CLIP for images, last-token OPT-125M for text.
2. Run k-means: 50k clusters on LAION-440M, 11k on C4.
3. Within each cluster, compute pairwise cosine similarity.
4. In each group with a similarity of $`1 - \epsilon`$ or more, keep the example with the lowest similarity to the centroid.
5. Drop the rest.

**Numbers for SemDeDup.**

- 50% of LAION images have a semantic duplicate at $`\epsilon = 0.03`$.
- Removing 50% costs about 0.47 pp ImageNet zero-shot and halves training time.
- For text the gain is smaller (10% to 15% compute).

**D4.** The steps:

1. MinHash exact-ish dedup.
2. SemDeDup.
3. SSL prototypes: remove the most prototypical members of each k-means cluster to diversify.

**Numbers for D4.**

- 20% efficiency and up to +2% downstream at 6.7B.
- Repeating a curated subset beats adding random fresh data in the data-constrained regime.

**Limit.** Robotics caveat (Re-Mix authors):

- Visual embeddings do not capture the sequential/action structure.
- Two episodes can be visual near-duplicates while containing different recovery behaviours.
- An autonomous "success-filtered" dataset can be visually diverse but have poor action quality.
- Dedup on (state, action-chunk) embeddings or on trajectory-level VAE latents (as in DemInf) rather than on frames.

### 3.11 Data mixture optimization: DoReMi to Re-Mix

> **Plain words.** Some data sources teach more than others. Give more weight to the sources that the model can still learn from.

**DoReMi.** The steps:

1. Train a small reference model on the uniform mixture.
2. Train a proxy model with Group DRO. It maximizes the worst-domain *excess loss* $`\ell_{\text{proxy}} - \ell_{\text{ref}}`$.
3. At each step, update the domain weights $`\alpha`$ by exponentiated gradient. Average them.
4. Use the averaged $`\alpha`$ to re-weight the data for the large model.

**Rule.** The Re-Mix objective (verified, Eq. 3 of the paper):

```math
\min_\theta \max_{\alpha \in \Delta^k} \sum_{i=1}^{k} \alpha_i \left[ \frac{1}{\lvert \mathcal{D}_i \rvert} \sum_{(s,a) \in \mathcal{D}_i} \left( -\log \pi_\theta(a \mid s) + \log \pi_{\text{ref}}(a \mid s) \right) \right]
```

| Symbol | Meaning |
|---|---|
| $`\alpha_i`$ | The weight of domain $`i`$. The vector $`\alpha`$ lies in $`\Delta^k`$. |
| $`\mathcal{D}_i`$ | The state-action pairs of domain $`i`$. |
| $`\pi_\theta`$ | The policy under training. |
| $`\pi_{\text{ref}}`$ | The reference policy. |

**Why it matters.** Excess loss up-weights domains that the policy *can still improve on*.
It down-weights two kinds of domain:

- Trivial domains, which are easy to fit.
- Hopeless domains, which have a high loss for both.

**Robotics fixes.** Three fixes:

1. Gaussian-normalize the actions *per domain*. Otherwise units and ranges make the loss magnitudes incomparable.
   - Toy experiment: bounds normalization gives the noise domain $`\alpha = 0.943`$.
   - Gaussian normalization gives it $`\alpha = 0.158`$.
2. Discretize the actions via binning. Then the loss is a proper cross-entropy.
   - The alternative is an L2/diffusion upper bound.
   - That bound is not comparable across domains.
3. Stop the reference model early and aggressively.
   - The reference model memorizes datasets of 10 to 100k demos quickly.
   - That would zero out the excess loss.

**Numbers.** The results:

- +38% over uniform.
- +32% over human RT-X weights.
- Toto (multi-modal pouring actions): up-weighted more than 4x.
- Kuka (autonomous, success-filtered, lower action quality): down-weighted.
- 25% subsets remain competitive.

### 3.12 Demonstration quality for imitation learning

> **Plain words.** Some demos teach a robot well. Others teach bad habits. Several signals tell them apart.

#### Robomimic: what matters

These factors matter in the robomimic study:

- Operator skill (PH ranks above MH).
- History-dependence.
- The wrist camera.
- Random-crop augmentation.
- Checkpoint selection by rollouts. This is crucial for evaluation design.

**Numbers.** The best-validation-loss checkpoint is 50% to 100% worse than the best rollout checkpoint.

#### Belkhale et al.: quality of a dataset

**Idea.** A dataset is high quality if it keeps the learned policy in distribution.

Two axes:

- *Action divergence*: expert multi-modality or noise that the policy cannot match at a state.
- *Transition diversity*: stochasticity of the dynamics that spreads the state distribution.

#### DemInf: mutual-information score

**Rule.** The mutual information of states and actions:

```math
I(S; A) = H(A) - H(A \mid S)
```

- $`H(A)`$ rewards *diverse* actions (coverage).
- $`H(A \mid S)`$ penalizes actions that are unpredictable given the state. Examples: noise, hesitation, operator idiosyncrasy.

**Rule.** The trajectory score:

```math
S(\tau) = \frac{1}{T} \sum_t \hat{i}(s_t, a_t)
```

The score uses the KSG k-NN estimator on VAE latents ($`k = 5, 6, 7`$ averaged).
The reason: InfoNCE and MINE need orders of magnitude more samples.

**Limit.** The limitations:

- It is greedy: removing demos changes the distribution.
- It assumes every demo is a success.
- It can reward predictable-but-useless pauses.

#### Demo-SCORE: rollout classifier

**Idea.** Use online rollouts as ground truth.
A classifier separates successful *rollouts* from failed *rollouts*.
It transfers to demos and flags those that look like failures.
It needs rollouts but no Hessians.

**Numbers.** The gain is +15% to 35%.

#### CUPID: influence on return

**Rule.** The action influence:

```math
\Psi_{a\text{-inf}}\big((s', a'), (s, a)\big) = -\nabla_\theta \log \pi_\theta(a' \mid s')^\top H_{\text{bc}}^{-1} \nabla_\theta \ell(s, a; \pi_\theta)
```

The performance influence:

```math
\Psi_{\pi\text{-inf}}(\xi) = \frac{dJ(\pi_\theta)}{d\epsilon} = -\nabla_\theta J^\top H_{\text{bc}}^{-1} \nabla_\theta \ell_{\text{traj}}(\xi)
```

The policy-gradient identity expands it into:

```math
\mathbb{E}_\tau \left[ \frac{R(\tau)}{H} \sum_{(s', a') \in \tau} \sum_{(s, a) \in \xi} \Psi_{a\text{-inf}} \right]
```

The returns are $`R \in \{-1, +1\}`$, from $`m`$ rollouts.

**Steps.** How to use the score:

- Filter the demos with negative $`\Psi_{\pi\text{-inf}}`$.
- Select new demos with the highest $`\Psi_{\pi\text{-inf}}`$.

**Limit.** The variance is high with few rollouts, but only the ranking matters.

**Numbers.** The cost is about one training run.

#### Smoothness and telemetry metrics (2026)

These metrics need no policy in the loop.
All are computable at collection time:

- Spectral arc length.
- Log-dimensionless jerk (LDLJ). The formula is below the list.
- Gripper chatter rate.
- Static fraction.
- Joint-limit saturation.

```math
\mathrm{LDLJ} = \log\left( \frac{T^3}{v_{\max}^2} \int \lVert \dddot{x} \rVert^2 \, dt \right)
```

### 3.13 Coverage, diversity, redundancy metrics

> **Plain words.** These numbers say how varied a dataset is and how many near-copies it holds.

#### Embedding spread

- Measures: mean pairwise distance, trace of the embedding covariance, or the Frobenius norm of the robot-state covariance (Green-VLA).
- The measures are cheap.
- Nuisance factors (lighting) dominate them, unless the embedding is task-aware.

#### Vendi score

**Rule.**

```math
\mathrm{VS} = \exp\left( -\sum_i \lambda_i \log \lambda_i \right), \qquad 1 \le \mathrm{VS} \le n
```

| Symbol | Meaning |
|---|---|
| $`K`$ | The kernel matrix, with $`K_{ii} = 1`$. |
| $`\lambda_i`$ | The eigenvalues of $`K/n`$. |
| $`\mathrm{VS}`$ | The "effective number of distinct samples". |

- The score is reference-free.
- The kernel choice defines the notion of diversity: CLIP/DINO for images, VAE latents for trajectories.

**Limit.** The cost is $`O(n^3)`$ naive. Use Nyström or per-cluster computation at scale.

#### Precision and recall for distributions

**Rule.** With k-NN radius manifolds:

```math
f(\phi, \Phi) = 1 \quad \text{iff some } \phi' \in \Phi \text{ has } \lVert \phi - \phi' \rVert \le \lVert \phi' - \operatorname{NN}_k(\phi', \Phi) \rVert
```

- Precision: the fraction of generated/candidate samples inside the reference manifold. It measures fidelity.
- Recall: the fraction of reference samples inside the candidate manifold. It measures coverage.

**Use it when.** You compare a synthetic/sim dataset (candidate) against real deployment data (reference).

- Low recall means missing modes.
- Low precision means unrealistic samples.

#### Redundancy

- The fraction of samples with a near-duplicate at cosine $`\ge 1 - \epsilon`$ (the statistic of SemDeDup).
- Or the ratio $`\mathrm{VS}/n`$.

#### Task relevance

- VLM-based subtask progress and anomaly flags for each episode. DQAF gives a structured output: subtask index, completion %, rationale, anomaly.
- Retrieval scores against a language description of the target task.
- CUPID/ATHENA influence against target-task rollouts is the strongest relevance signal. It is also the most expensive.

### 3.14 Data scaling laws for imitation learning (Lin et al. 2025)

> **Plain words.** A robot learns more from many different places and objects than from many demos of one setup.

**Setup.** A single-task Diffusion Policy, trained from UMI hand-held gripper data.

**Sweeps.**

- 1 to 32 objects in one environment.
- 1 to 32 environments with one object.
- Both together (joint).
- 120 demos for each object/environment in the sweeps.

**Findings.**

1. Generalization to new objects, new environments, or both scales approximately as a power law in the number of objects/environments. The paper reports fits and correlation coefficients for each figure.
2. Beyond about 50 demos for each environment-object pair, extra demos in the same setting add little.
3. The recommended recipe yields 85% to 92.5% success in 8 unseen evaluation environments with unseen objects.
   - The recipe: many environments, a single unique object for each environment, about 50 demos each.
   - The data came from one afternoon of collection by four people.

**Why it matters.** The systems implication:

- Budget collection *by number of distinct environments/objects*, not by hours.
- Use curation to stop redundant same-scene demos early.

### 3.15 Curation loops at scale (industry)

> **Plain words.** Companies run a loop. They collect data, train, deploy, and then use the results of the runs to choose the next data.

- **Physical Intelligence (RECAP).** The loop:
  1. Collect demos.
  2. Deploy.
  3. Log autonomous rollouts and expert interventions.
  4. Train a value function on all of it.
  5. Label the actions with advantage.
  6. At inference, condition the VLA on "high advantage".
  - There is no hard filtering: "models generalize best when provided with a lot of data". So the method keeps and labels the failures.
  - $`\pi_{0.5}`$ shows the coverage side: about 100 distinct homes brings a mobile manipulator close to in-distribution performance.
- **Google DeepMind.** Fleet-scale teleop: ALOHA 2, 12 months, thousands of hours, thousands of tasks.
  - The teleop data is co-trained with web/VQA/embodied-reasoning data (VQA: visual question answering).
  - Recent Siemens work uses Gemini models as the VLM judge for episode quality.
- **Tesla.** Fleet "triggers" mine rare scenarios. Triggers are rule-based or model-based detectors, reported at 200+.
  - Shadow mode compares the candidate model with the driver.
  - Tesla labels the snapshots, retrains the models and pushes them over the air (OTA).
  - The canonical loop: trigger, collect, label, train, deploy.
- **NVIDIA.** NeMo Curator does embedding-based dedup/clustering of video at 20M-hour scale for Cosmos/GR00T.
  - Note (Pebblous): this is preprocessing. It is not closed-loop, execution-feedback curation.
- **Open-source tooling.** HuggingFace `score_lerobot_episodes` runs episodic checks: visual clarity, motion artifacts, robot health, idle time. The Siemens paper cites it.

## 4. Numbers worth remembering

> **Plain words.** The key figures of the methods in this note. Each row has its source.

| Quantity | Value | Source |
|---|---|---|
| Koh & Liang removal correction | $`\Delta L(z_{\text{test}}) \approx -\frac{1}{n} I_{\text{up,loss}}`$ | arXiv 1703.04730 |
| Beta Shapley recommended prior | $`\operatorname{Beta}(16, 1)`$. $`\operatorname{Beta}(1, 1)`$ = Data Shapley | AISTATS 2022 |
| Marginal-contribution variance growth | $`O(j^2 \zeta_1 / n)`$ with cardinality $`j`$ | Beta Shapley Thm 1 |
| TRAK vs retraining on BERT | 17 h vs 125 GPU-days | gradientscience.org/trak |
| EK-FAC influence largest model | 52B parameters | arXiv 2308.03296 |
| GraNd selection cost | 125 min (CIFAR-scale), about 1.5 GPU-days ImageNet-1K on one A6000 | arXiv 2505.17799 |
| k-center greedy guarantee | 2-approximation | Sener & Savarese 2018 |
| Greedy submodular guarantee | $`1 - 1/e \approx 0.63`$ | CRAIG / BatchBALD |
| SemDeDup LAION clusters / duplicate rate | 50,000 clusters. 50% duplicates at $`\epsilon = 0.03`$ | arXiv 2303.09540 |
| SemDeDup LAION pruning | 50% less data, 0.47 pp ImageNet loss, 2x faster | arXiv 2303.09540 |
| D4 at 6.7B | About 20% efficiency, up to +2% average over 16 tasks | arXiv 2308.12284 |
| DoReMi | 280M proxy to 8B. +6.5 pp few-shot. 2.6x fewer steps | arXiv 2305.10429 |
| Re-Mix vs uniform / human | +38% / +32%. Human vs uniform only +6% | arXiv 2408.14037 |
| Re-Mix domains | Bridge V2: 32 scene domains (50k demos). RT-X: 11 datasets (350k demos) | arXiv 2408.14037 |
| Re-Mix eval | 10 trials for each task, more than 500 real trials. 25% subset competitive | arXiv 2408.14037 |
| robomimic datasets | PH 200 demos (1 operator). MH 300 demos (6 operators) | arXiv 2108.03298 |
| robomimic checkpoint gap | Best-validation-loss checkpoint 50% to 100% worse than best rollout checkpoint | robomimic.github.io/study |
| robomimic augmentation | Can: from 73.3% to 26.7% without pixel-shift random crop | robomimic.github.io/study |
| DemInf | KSG $`k \in \{5, 6, 7\}`$. +5% to 10% on RoboMimic | arXiv 2502.08623 |
| Demo-SCORE | +15% to 35% success. 2x8 MLP classifier | arXiv 2503.03707 |
| CUPID | Less than 33% of data gives SOTA. $`m = 100`$ (sim) / 25 (real) rollouts. +38% Figure-8 | arXiv 2506.19121 |
| ATHENA (2026) | About 313x faster influence. 50% sim / 66.7% real demos match full data. 50 tasks | arXiv 2606.16208 |
| RINSE (2026) | +16% with 1/6 data (RoboMimic). +20% with 1/2 data (real) | arXiv 2604.23000 |
| Scaling laws sweep | 32 objects, 32 environments, 120 demos each | arXiv 2410.18647 |
| Scaling laws recipe | 32 environment-object pairs x 50 demos. 4 collectors, one afternoon | arXiv 2410.18647 |
| Scaling laws results | 85.0 / 92.5 / 87.5 / 90.0% success on 4 tasks, unseen environments + objects | arXiv 2410.18647 |
| Scaling laws scale | More than 40,000 demos, more than 15,000 rollouts, 8 unseen eval environments | data-scaling-laws.github.io |
| $`\pi_{0.5}`$ coverage | About 100 environments: about equal to the in-distribution baseline. About 400 h mobile data | pi.website/blog/pi05 |
| $`\pi^{*}_{0.6}`$ RECAP | Espresso from 5 to 18+ per hour (3.5x). More than 90% over 18 h. 59 boxes. 2x fewer failures | pi.website/blog/pistar06 |
| Gemini Robotics data | ALOHA 2 fleet, 12 months, thousands of hours | arXiv 2503.20020 |
| Tesla triggers | "over 200" (secondary sources) | Kargar / survey 2401.12888 |
| NVIDIA NeMo Curator | 20M h video in 2 weeks (Blackwell) vs about 3.4 CPU-years | Pebblous citing NVIDIA blog |
| Vendi score range | From 1 (all identical) to $`n`$ (all orthogonal) | arXiv 2210.02410 |

## 5. Interview questions with answer hints

> **Plain words.** 26 practice questions. Each has a hint that lists the points of a good answer.

#### Q1. Influence of a training point on a test loss

**Question.** Write down the influence of a training point on a test loss and explain each term.

**Short answer.** The influence is a dot product. It joins the test gradient with the parameter change that up-weighting the point causes.

**Hint.** The formula:

```math
I_{\text{up,loss}}(z, z_{\text{test}}) = -\nabla L(z_{\text{test}})^\top H^{-1} \nabla L(z)
```

- $`H^{-1} \nabla L(z)`$ is the parameter change from up-weighting $`z`$.
- The dot product with the test gradient projects it onto the test loss.
- Removing $`z`$ multiplies the influence by $`-1/n`$.
- Compute $`H^{-1} v`$ with conjugate gradient (CG) or LiSSA. Use Hessian-vector products (HVPs) and a damping term.

#### Q2. Why influence functions mislead for deep policies

**Question.** Why can influence functions be misleading for a deep policy network?

**Short answer.** The estimates are fragile. They answer a different question than leave-one-out retraining. Influence on the BC loss says nothing about closed-loop success.

**Hint.**

- $`H`$ is non-convex, so it needs damping.
- The estimates are fragile with depth and weight decay (Basu 2021).
- They answer the PBRF question rather than the leave-one-out question (Bae 2022).
- Single-point influences do not add up for groups.
- In robotics, influence on BC loss says nothing about closed-loop success under distribution shift.
- Use them for ranking. Pair them with rollouts (CUPID/Demo-SCORE).

#### Q3. TracIn, TRAK and EK-FAC compared

**Question.** Compare TracIn, TRAK and EK-FAC influence: assumptions, cost, when to use which.

**Hint.**

| Method | Assumptions | Cost | Use it when |
|---|---|---|---|
| TracIn | Identity Hessian. Sum over checkpoints. | Cheapest. Needs saved checkpoints. | |
| TRAK | One-step Newton in a randomly projected gradient space. | Needs a few models. About 100x cheaper than retraining-based methods. | You want the best accuracy/cost trade-off for curation. |
| EK-FAC | Kronecker-factored Gauss-Newton with corrected eigenvalues. | Scales to 52B. | You want per-layer structure and many queries against one model. |

#### Q4. Data Shapley and Beta Shapley

**Question.** What is the Data Shapley value and why is exact computation impossible? What does Beta Shapley change?

**Short answer.** Data Shapley averages the marginal contribution of a sample over all subset sizes. Exact computation needs $`2^n`$ trainings. Beta Shapley weights the subset sizes unequally.

**Hint.** The Data Shapley value:

```math
\psi = \frac{1}{n} \sum_j \Delta_j
```

- It is the average marginal contribution over all cardinalities.
- Exact computation needs $`2^n`$ trainings. Monte-Carlo needs hundreds to thousands.
- Beta Shapley drops the efficiency axiom. It re-weights the cardinalities with $`\operatorname{Beta}(\alpha, \beta)`$.
- $`\operatorname{Beta}(16, 1)`$ concentrates on small subsets. There the marginal contributions have a high signal-to-noise ratio (the variance grows about as $`j^2`$).

#### Q5. Valuing 5,000 teleop demonstrations

**Question.** How would you value 5,000 teleop demonstrations for a diffusion policy? You have a fixed compute budget of about 2 training runs.

**Short answer.** Train once. Score the demos with CUPID, using rollouts. Drop the worst demos. Retrain.

**Hint.** The steps:

1. Train once.
2. Run $`m \approx 100`$ sim / 25 real rollouts.
3. Compute the CUPID performance influence with TRAK. The cost is about one training run.
4. Drop the bottom tail. Retrain.

If no rollouts are affordable, use DemInf or smoothness metrics (policy-free) as a first pass.

#### Q6. DemInf score and its failure modes

**Question.** Explain DemInf's mutual-information score and its failure modes.

**Hint.**

- The score is $`I(S; A) = H(A) - H(A \mid S)`$.
- It rewards action diversity. It penalizes state-conditioned unpredictability.
- It is a per-trajectory average pointwise MI, from a KSG k-NN estimator on VAE latents ($`k = 5`$ to $`7`$).

Failure modes:

- It assumes all demos succeed.
- It rewards predictable but useless pauses.
- Greedy removal shifts the distribution.
- The VAE embedding quality bounds the estimate.

#### Q7. CUPID from demonstration to return

**Question.** How does CUPID connect a demonstration to closed-loop return?

**Short answer.** CUPID asks how a demo changes the return of the policy. It sums action influences, weighted by the return of rollouts.

**Hint.** The performance influence:

```math
\frac{dJ}{d\epsilon} = -\nabla J^\top H^{-1} \nabla \ell_{\text{traj}}(\xi)
```

- Expand $`\nabla J`$ with the log-derivative trick over rollouts $`\tau`$ with $`R(\tau) \in \{-1, +1\}`$.
- The result is a return-weighted sum of action influences. The sum runs between rollout state-actions and demo state-actions.
- Filter the demos with negative influence.
- Select positive ones from new collection.

#### Q8. Why Re-Mix normalizes and discretizes actions

**Question.** Why does Re-Mix normalize actions per domain and discretize them before DRO?

**Short answer.** Group-DRO compares losses across domains. Per-domain normalization and binned actions make the losses comparable.

**Hint.**

- Loss magnitudes must be comparable across domains for group-DRO.
- Unnormalized ranges (inches vs meters, different speeds) let one domain dominate.
- Toy example: $`\alpha_{\text{noise}} = 0.943`$ with bounds normalization vs $`0.158`$ with Gaussian.
- Continuous L2/diffusion losses are upper bounds that are sensitive to outliers.
- Cross-entropy on binned actions is comparable.
- Early stopping prevents the reference model from memorizing small datasets and zeroing the excess loss.

#### Q9. What the Re-Mix weights reveal about OpenX

**Question.** What did Re-Mix's learned weights reveal about OpenX?

**Hint.**

- Toto (multi-modal pouring actions): up-weighted more than 4x.
- Kuka (autonomous, success-filtered, low action quality): down-weighted.
- Trivial domains are down-weighted: Cable Routing without gripper actions, Jaco with 3 actions.
- Human RT-X weights beat uniform by only 6%. Re-Mix beat them by 32%.

#### Q10. Dedup stage for 2M episodes

**Question.** Design a dedup stage for a 2M-episode robot dataset. What embedding, what threshold, what do you keep?

**Short answer.** Dedup twice. Dedup scenes to remove visual copies. Dedup trajectories so that recovery behaviours stay.

**Hint.** Two passes:

1. Frame/scene-level SemDeDup, to kill visual redundancy.
   - Embedding: CLIP/DINO.
   - Clustering: k-means with about a sqrt-scale cluster count.
   - Threshold: $`\epsilon \approx 0.03`$ to $`0.1`$.
   - Keep the least-prototypical member.
2. Trajectory-level dedup on (state, action-chunk) VAE latents, so that it does not remove recovery behaviours.

Then:

- Log the dup-rate for each source.
- Verify with a small policy-training A/B, since visual dedup can delete rare actions.

#### Q11. Recipe of Lin et al. 2025

**Question.** Diversity beat quantity in Lin et al. 2025. State the recipe and the numbers.

**Hint.**

- Recipe: 32 environments, one unique object each, 50 demos for each pair, UMI, Diffusion Policy.
- Power-law scaling in the number of environments/objects.
- Saturation beyond about 50 demos for each pair.
- 85% to 92.5% success in unseen rooms with unseen objects.
- 4 collectors, one afternoon.
- More than 40k demos and more than 15k rollouts are behind the study.

#### Q12. Scaling law for a precision-assembly cell

**Question.** How would that scaling law change your data-collection plan for a precision-assembly cell?

**Short answer.** Vary what matters for generalization. Do not repeat one setup. Cap the demos for each configuration.

**Hint.**

- Vary what matters for generalization: part instances, fixtures, lighting, cable routing.
- Do not repeat the same insertion 500 times.
- Set a demo cap for each configuration. Use about 50 as a prior. Re-estimate it with a held-out sweep.
- Allocate the freed budget to new configurations and to evaluation rollouts.

#### Q13. Vendi score, precision and recall

**Question.** Define Vendi score, precision and recall for distributions. When would you use each?

**Hint.**

- Vendi = exp(entropy of the eigenvalues of $`K/n`$) = effective number of distinct samples.
  - It is reference-free.
  - Use it for dataset diversity dashboards.
- Precision/recall with k-NN manifolds compare a candidate set against a reference.
  - Use it for sim vs real coverage.
  - Low recall = missing real modes.
  - Low precision = unrealistic sim samples.

#### Q14. BADGE and its missing hyper-parameters

**Question.** What is BADGE and why does it need no hyper-parameters?

**Hint.**

- The hallucinated last-layer gradient is $`g_x = (p - e_{\hat{y}}) \otimes h(x)`$.
- k-means++ seeding over $`g_x`$ picks points that are both high-norm (uncertain) and far apart (diverse).
- The batch size is the only input.

#### Q15. BALD versus entropy

**Question.** What is the difference between BALD and entropy? How would you apply BALD to choose the next teleop scene?

**Hint.**

- Entropy includes aleatoric noise.
- BALD $`= H[y \mid x, \mathcal{D}] - \mathbb{E}_\theta H[y \mid x, \theta]`$ keeps only the epistemic disagreement.
- In robotics, use the ensemble/value-function disagreement over candidate scenes/objects.
- Use BatchBALD or k-center to avoid redundant picks.

#### Q16. When a coreset selector loses to random

**Question.** When does a coreset selector lose to random sampling?

**Hint.**

- At aggressive pruning ratios, hard-example methods (GraNd, Forgetting) over-sample outliers.
- Geometry methods depend on the embedding.
- Benchmarks (DeepCore) show that random is a strong baseline at moderate ratios.
- Always A/B against random with the same budget.

#### Q17. CRAIG, GLISTER and Moderate coreset

**Question.** What is the difference between CRAIG, GLISTER and Moderate coreset in one sentence each?

**Hint.**

| Method | In one sentence |
|---|---|
| CRAIG | Weighted facility-location on gradients, so that the subset gradient matches the full gradient. |
| GLISTER | Bilevel: pick the subset that maximizes the validation likelihood after one inner step. |
| Moderate coreset | Keep the points at median distance from the class centroid. |

#### Q18. SemDeDup numbers for text and images

**Question.** Explain SemDeDup's numbers and the caveat for text vs images.

**Hint.**

- LAION: 50% removed at $`\epsilon = 0.03`$, with about 0.47 pp loss and 2x speed.
- Text (C4): only 10% to 15% compute saved, because near-duplicates are rarer after MinHash.
- D4 adds SSL-prototype diversification. It reaches about 20% and up to +2%.

#### Q19. DoReMi weights and the 280M proxy

**Question.** How does DoReMi pick domain weights and why does a 280M proxy transfer to 8B?

**Short answer.** DoReMi weights each domain by its excess loss over a reference model. The weights transfer because excess loss depends more on the data than on the model size.

**Hint.**

- Group DRO on the excess loss vs a reference model.
- Exponentiated-gradient updates on $`\alpha`$. Averaged weights.
- The excess loss measures "learnable headroom". It is a property of the data more than of model size.
- The result at 8B: +6.5 pp few-shot and 2.6x faster.

#### Q20. Demo-SCORE versus CUPID

**Question.** Describe Demo-SCORE and contrast it with CUPID.

**Hint.**

| Method | How it works | Properties |
|---|---|---|
| Demo-SCORE | Trains a tiny success/failure classifier on rollouts across checkpoints. Applies it to demos. | +15% to 35%. No gradients or Hessians. |
| CUPID | Attributes return to demos through influence. | Finer-grained. Handles spurious correlations. Costs about a training run. |

#### Q21. Physical Intelligence and failures

**Question.** How does Physical Intelligence turn deployment experience into training signal without throwing away failures?

**Short answer.** RECAP keeps the failures. It labels every action with its advantage. RECAP conditions the VLA on high advantage.

**Hint.** RECAP:

- Train a value function on demos + autonomous rollouts + expert interventions.
- Label each action with advantage.
- Condition the VLA on the advantage indicator. Ask for high-advantage actions at inference.
- Results: espresso throughput 3.5x, failures halved.

#### Q22. Quality checks for each teleop episode

**Question.** What quality checks would you run on every teleop episode before it enters the dataset?

**Hint.**

- Telemetry: joint-limit saturation rate, log-dimensionless jerk / spectral arc length, gripper chatter, static fraction, episode length, missing frames/cameras.
- Semantics: VLM subtask progress + anomaly flags.
- Success label.
- Operator feedback within seconds (Siemens DQAF).
- Store the scores as metadata for later reweighting. Do not hard-delete.

#### Q23. Influence methods for VLAs

**Question.** How do influence-based methods scale to VLAs?

**Hint.**

- ATHENA (2026) exploits the Kronecker structure of linear-layer gradients for projections.
- It uses a random truncated Hessian inverse of rank $`r`$.
- It is about 313x faster. 50%/66.7% of demos match full-data fine-tuning across 50 tasks.
- DataInf-style closed forms fit LoRA adapters.

#### Q24. A collection decision that breaks evaluation silently

**Question.** Give a systems-level example of a collection decision that silently breaks evaluation.

**Short answer.** Success-filtering gives diverse-looking but poor actions. Offline checks miss it. Fresh rollouts on the target robot catch it.

**Hint.**

- Success-filtering autonomous rollouts (Kuka in OpenX) yields visually diverse but low-quality actions.
- A visual-dedup or coverage metric rates it highly. Re-Mix down-weights it.
- Evaluation on a held-out split from the same source hides the problem.
- Always evaluate with fresh rollouts on the target robot.

#### Q25. Plan for the best 30 percent of 300k episodes

**Question.** You have 20 GPUs for a week. The dataset is 300k episodes. The team wants 'the best 30%'. Plan it.

**Hint.** The plan:

1. **Day 1.**
   - Telemetry and success filters.
   - Frame-level SemDeDup (about 10% to 30% removed).
2. **Day 2.** Trajectory-level VAE and DemInf ranking for each task.
3. **Days 3 to 5.**
   - Train the base policy.
   - Run sim rollouts.
   - Rank by CUPID/ATHENA influence.
   - Use Re-Mix for domain weights.
4. **Days 6 to 7.**
   - A/B the 30% subset vs random 30% vs full, on the same rollout protocol.
   - Ship the weights and scores as dataset metadata.

#### Q26. Validation loss as a checkpoint selector

**Question.** Why did robomimic conclude that validation loss is a bad checkpoint selector? What does that imply for a curation pipeline?

**Hint.**

- The best-validation-loss checkpoints were 50% to 100% worse than the best rollout checkpoint.
- Offline metrics correlate weakly with closed-loop success.
- So rollouts should ultimately validate any valuation signal.
- That is what CUPID, Demo-SCORE and RECAP do.

## 6. Sources list

> **Plain words.** Where each fact of this note comes from.

| Source | Links |
|---|---|
| Koh & Liang 2017 | [arXiv 1703.04730](https://arxiv.org/abs/1703.04730) |
| Basu et al. 2021 | [arXiv 2006.14651](https://arxiv.org/abs/2006.14651) |
| Bae et al. 2022 | [arXiv 2209.05364](https://arxiv.org/abs/2209.05364) |
| Pruthi et al. 2020 (TracIn) | [arXiv 2002.08484](https://arxiv.org/abs/2002.08484) |
| Park et al. 2023 (TRAK) | [arXiv 2303.14186](https://arxiv.org/abs/2303.14186), [gradientscience.org/trak](https://gradientscience.org/trak/) |
| Grosse et al. 2023 (EK-FAC influence) | [arXiv 2308.03296](https://arxiv.org/abs/2308.03296) |
| Kwon et al. 2024 (DataInf) | [arXiv 2310.00902](https://arxiv.org/abs/2310.00902) |
| Ghorbani & Zou 2019 (Data Shapley) | [PMLR v97 ghorbani19c PDF](https://proceedings.mlr.press/v97/ghorbani19c/ghorbani19c.pdf) |
| Kwon & Zou 2022 (Beta Shapley) | [PMLR v151 kwon22a PDF](https://proceedings.mlr.press/v151/kwon22a/kwon22a.pdf) |
| DeepCore | [GitHub PatrickZH/DeepCore](https://github.com/PatrickZH/DeepCore) |
| Coreset survey 2025 | [arXiv 2505.17799 PDF](https://arxiv.org/pdf/2505.17799) |
| Sener & Savarese 2018 | [GitHub ozansener/active_learning_coreset](https://github.com/ozansener/active_learning_coreset) |
| Moderate coreset | [GitHub tmllab/2023_ICLR_Moderate-DS](https://github.com/tmllab/2023_ICLR_Moderate-DS) |
| GLISTER | [ar5iv 2012.10630](https://ar5iv.labs.arxiv.org/html/2012.10630) |
| BADGE | [arXiv 1906.03671](https://arxiv.org/abs/1906.03671) |
| BatchBALD | [NeurIPS 2019 abstract](https://proceedings.neurips.cc/paper_files/paper/2019/hash/95323660ed2124450caaac2c46b5ed90-Abstract.html) |
| Dataset distillation survey | [arXiv 2502.05673](https://arxiv.org/abs/2502.05673) |
| SemDeDup | [arXiv 2303.09540](https://arxiv.org/abs/2303.09540) |
| D4 | [arXiv 2308.12284](https://arxiv.org/abs/2308.12284) |
| DoReMi | [arXiv 2305.10429](https://arxiv.org/abs/2305.10429) |
| Re-Mix | [arXiv 2408.14037](https://arxiv.org/abs/2408.14037) |
| robomimic study | [arXiv 2108.03298](https://arxiv.org/abs/2108.03298), [robomimic study page](https://robomimic.github.io/study/) |
| Belkhale et al. 2023 | [arXiv 2306.02437](https://arxiv.org/abs/2306.02437) |
| DemInf | [arXiv 2502.08623](https://arxiv.org/abs/2502.08623) |
| Demo-SCORE | [arXiv 2503.03707](https://arxiv.org/abs/2503.03707) |
| CUPID | [arXiv 2506.19121](https://arxiv.org/abs/2506.19121), [CUPID project page](https://cupid-curation.github.io/) |
| Data Scaling Laws | [arXiv 2410.18647](https://arxiv.org/abs/2410.18647), [Data Scaling Laws project page](https://data-scaling-laws.github.io/) |
| RINSE smoothness metrics 2026 | [arXiv 2604.23000](https://arxiv.org/abs/2604.23000) |
| ATHENA 2026 | [arXiv 2606.16208](https://arxiv.org/abs/2606.16208) |
| Siemens DQAF 2026 | [arXiv 2605.26349](https://arxiv.org/abs/2605.26349) |
| Green-VLA / DataQA 2026 | [arXiv 2602.00919](https://arxiv.org/abs/2602.00919) |
| Vendi score | [arXiv 2210.02410](https://arxiv.org/abs/2210.02410) |
| Improved precision/recall | [GitHub kynkaat/improved-precision-and-recall-metric](https://github.com/kynkaat/improved-precision-and-recall-metric) |
| $`\pi^{*}_{0.6}`$ RECAP | [pi.website blog pistar06](https://www.pi.website/blog/pistar06), [arXiv 2511.14759](https://arxiv.org/abs/2511.14759) |
| $`\pi_{0.5}`$ | [pi.website blog pi05](https://www.pi.website/blog/pi05) |
| Gemini Robotics | [arXiv 2503.20020v1](https://arxiv.org/html/2503.20020v1) |
| Tesla data engine (secondary) | [Medium article by kargarisaac, part 4](https://kargarisaac.medium.com/active-learning-data-selection-data-auto-labeling-and-simulation-in-autonomous-driving-part-4-dc985e2c83f9), [arXiv 2401.12888v1](https://arxiv.org/html/2401.12888v1) |
| Pebblous industry report | [Pebblous report](https://blog.pebblous.ai/report/robot-data-curation-closed-loop-gap/en/) |

## 7. Uncertainties and things that could not be verified

> **Plain words.** The note does not prove these points. Treat them with care.

- **Power-law exponents in Lin et al. 2025.**
  - The paper reports fits and correlation coefficients in figure legends.
  - This note does not extract the exact exponents.
  - Say "approximately a power law". Quote the 32/50/85 to 92% numbers instead.
- **Tesla trigger count and mileage.**
  - "over 200 triggers" and "9 billion supervised miles by early 2026" come from secondary blogs/surveys.
  - They do not come from Tesla primary sources.
  - Label them unverified.
- **NVIDIA NeMo Curator throughput (20M h in two weeks).**
  - The Pebblous report gives it. The report cites NVIDIA blog posts.
  - The note did not check it against the NVIDIA post directly.
- **Gemini Robotics curation details.**
  - Only the fleet/duration facts are from the paper.
  - Nothing public describes the internal filtering thresholds of DeepMind.
- **DataInf error bound.**
  - The note describes it qualitatively (it grows with layer width).
  - The note did not re-derive the exact bound statement from the paper.
- **The conclusion of DeepCore that "random is a strong baseline".**
  - The note states it from memory of the discussion in the benchmark.
  - The direction is right, but exact accuracy tables were not re-checked.
- **SCIZOR and DataMIL.**
  - The Siemens paper cites them as progress-prediction/redundancy curation and datamodel-based trajectory influence.
  - The note could not fetch them, because the search budget ran out.
  - The descriptions are from the citing paper only.
- **ATHENA and RINSE are 2026 preprints (June and April 2026).**
  - The numbers are from the abstracts.
  - They lack independent replication.
- **Data Shapley original 2019 experiments.**
  - The note did not re-read them.
  - The note verified the definition via the preliminaries of the Beta Shapley paper.
- **Agile Robots-specific data practices.**
  - This note claims no such practice anywhere.
  - Nothing in the sources describes the internal pipeline of the company.
