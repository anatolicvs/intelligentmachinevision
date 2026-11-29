# Research notes: start here

> **In one sentence.** Twelve notes hold the research behind the interview simulation: company facts, lecture digests, methods, numbers and practice questions.

## Overview

Each note answers one question. Pick the note in the table below, then use its "At a glance" list and its "Contents" list.

```mermaid
flowchart LR
    C["01 Company and role"] --> Q["02 Harvested interview questions"]
    L11["L11 Advanced RL"] --> RL["RL and control"]
    L12["L12 Model-based RL"] --> RL
    L13["L13 Optimal control"] --> RL
    L21["L21 Sim2real"] --> S["06 Simulation and synthetic data"]
    H["hw3 Imitation learning repo"] --> V["03 VLA and foundation models"]
    D4["04 Data collection"] --> D5["05 Data valuation and curation"]
    D5 --> E["07 Evaluation and deployment"]
    V --> E
    S --> E
    RL --> Q
    E --> Q
```

## Notes

<!-- index:notes:start -->

| Note | In one sentence | Read this when |
|---|---|---|
| [Agile Robots SE: company research for the interview](01_agile_robots_company.md) | This note answers what Agile Robots SE is and how to prepare for its Senior Robotic Learning Engineer interview. | You prepare for the Agile Robots interview. You need the company facts, the AI strategy, the concepts to explain or practice questions. |
| [Senior robot learning interviews: harvested questions and loop structures](02_interview_questions_harvested.md) | This note answers how senior robot-learning interview loops run and which questions they ask. | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you look for a harvested question, a loop structure or a number to quote |
| [Robot foundation models, VLAs and imitation learning (2023 to 2026)](03_vla_and_robot_foundation_models.md) | This note answers how modern robot foundation models turn images and language into robot actions. | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you look up a VLA, an action head, a post-training method, a dataset or a number. |
| [Data collection at scale: teleoperation, egocentric human data, rollouts, formats and sync](04_data_collection_teleop_egocentric.md) | This note answers how to produce, judge, store and synchronise raw robot and human data before it reaches post-training. | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you need a number, a device, a format or a sync rule for robot data collection |
| [Data valuation and curation for robot policies and ML models](05_data_valuation_curation.md) | This note answers how to measure the value of each training sample. | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you must choose, filter or weight training data for a robot policy |
| [Simulation, synthetic data and sim-to-real for robot learning](06_simulation_synthetic_data_sim2real.md) | This note answers how simulation and generated data can train, robustify and evaluate robot policies for real robots. | You prepare the "Data Generation" and "Model Evaluation" parts of the Senior Robotic Learning Engineer interview simulation |
| [Evaluation, deployment and MLOps for learned robot policies](07_evaluation_deployment_mlops.md) | This note answers two questions: how to test a robot policy with honest statistics, and how to deploy it. | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you need a number, a test or a deployment step for a learned robot policy |
| [Advanced model-free RL algorithms: CMU 16-831 lecture 11 digest](lecture_L11_advanced_rl.md) | This note answers how the main model-free reinforcement learning (RL) algorithms work and how they relate. | You prepare for interview questions on model-free RL. Or you must pick an RL algorithm for a robot task |
| [Model-based RL and control basics: CMU 16-831 lecture 12 digest](lecture_L12_mbrl_intro.md) | This note answers what model-based RL is, how it combines with model-free RL, and which control basics it needs. | You need the control basics behind model-based RL. Or you prepare interview answers that link control theory to robot learning ([section 5](lecture_L12_mbrl_intro.md#5-interview-questions-derivable-from-this-lecture), [section 6](lecture_L12_mbrl_intro.md#6-connection-to-the-agile-robots-role)) |
| [Optimal control and MPC: CMU 16-831 lecture 13 digest](lecture_L13_optimal_control.md) | This note answers how a robot can make decisions when it knows its dynamics model. | You prepare MPC, LQR, iLQR or MPPI questions for the interview simulation. Or you need the classical-control counterpart of the learned-policy material. |
| [Sim2real and robot simulators: CMU 16-831 lecture L21 digest](lecture_L21_sim2real.md) | This note answers why robot learning uses simulators and how three methods close the gap to reality. | You prepare for the Agile Robots interview and need simulators, sim2real, domain randomization, teacher-student learning or hierarchical control. Or you need a DR range of ABS or H2O |
| [Imitation learning homework: code digest of the ETH robot-learning course](repo_hw3_imitation_learning.md) | This note answers how the imitation learning homework works. | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you look for a file, a signature or a number of the homework code |

<!-- index:notes:end -->

## How every note is built

| Part | What it gives you |
|---|---|
| In one sentence | The question that the note answers. |
| Header table | Topic, source, compile date, when to read it, and search words. |
| At a glance | Six to nine takeaways. Each one links to its section. |
| Big picture | A diagram of how the topics of the note connect. |
| Contents | Links to each section. |
| How to read this note | The markers, such as [reconstructed] or unverified, and reading paths. |
| Words and symbols | The terms, the symbols of the formulas and the abbreviations. |
| Sections | The original sections with their original numbers. Other files cite "section 3.4", so the numbers stay. |

Labels inside a section:

| Label | Meaning |
|---|---|
| Plain words | Our restatement in everyday words. It adds no fact. |
| Source | The slide, the paper or the file that a fact comes from. |
| Rule | A formula or a law. |
| Steps | A procedure, one action in each step. |
| Limit | Where a method fails. |
| Question, Short answer, Answer, Hint | The parts of a practice question. |

## How to search

| Goal | Do this |
|---|---|
| Find a term in all notes | Use the term index below. Each row links to the notes that explain the term. |
| Find an abbreviation | Use the abbreviation index below. |
| Find a word in the text | `grep -rn -i "trust region" sim/research_notes/` from the repository root. |
| Find a section | Open the note. Use its "Contents" list, or the outline button of the GitHub file view. |

## Math in these notes

The notes use the two math forms that render both on GitHub and in the VS Code preview.

| Form | Write | Example |
|---|---|---|
| Inline math | A dollar, a backtick, LaTeX, a backtick, a dollar | $`\pi_\theta(a_t \mid s_t)`$ |
| Display math | A fenced block with the word `math` | See below. |

```math
\nabla_\theta J(\theta) = \mathbb{E}_{\tau \sim p_\theta}\left[ R(\tau) \sum_t \nabla_\theta \log \pi_\theta(a_t \mid s_t) \right]
```

The plain `$...$` form breaks on GitHub: Markdown removes `_`, `*` and `\{` before the math renderer sees them.
Money therefore uses `USD`, not a dollar sign.

## Verification

Run these commands from the repository root.

| Check | Command | Pass |
|---|---|---|
| Math, headings, links, tables | `python3 tools/notes_check.py check sim/research_notes/*.md` | 0 errors |
| Unit tests of the checker | `python3 -m unittest discover -s tools/tests` | All tests pass |
| Sentence length (80 % ASD-STE100) | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py sim/research_notes/*.md` | Exit status 0 |
| Index tables up to date | `python3 tools/notes_index.py --check` | Exit status 0 |

After you edit a note, write its contents list and the indexes again:

```bash
cd repository root
python3 tools/notes_check.py toc sim/research_notes/*.md
python3 tools/notes_index.py
```

The math check needs Node.js. It uses the KaTeX and MathJax copies that VS Code Server installs. To use other copies, set `NOTES_NODE_PATH` to their `node_modules` directory.

## Term index

<!-- index:terms:start -->

| Term | Explained in |
|---|---|
| Action chunk | [note 01](01_agile_robots_company.md#33-action-chunking-diffusion-policies-and-edge-latency), [note 03](03_vla_and_robot_foundation_models.md#31-behaviour-cloning-and-why-chunking-matters), [note 04](04_data_collection_teleop_egocentric.md#33-action-chunking-and-temporal-ensembling-alohaact), [note 07](07_evaluation_deployment_mlops.md#36-action-chunking-temporal-ensembling-async-inference-rtc), [L13](lecture_L13_optimal_control.md#q16-mpc-versus-a-learned-policy-and-how-to-combine-them), [hw3](repo_hw3_imitation_learning.md#24-dataset) |
| Action chunking | [note 02](02_interview_questions_harvested.md#32-action-chunking-and-temporal-ensembling) |
| Action divergence | [note 05](05_data_valuation_curation.md#312-demonstration-quality-for-imitation-learning) |
| Action expert | [note 03](03_vla_and_robot_foundation_models.md#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| Active learning | [note 05](05_data_valuation_curation.md#38-active-learning) |
| Actor-critic method | [L11](lecture_L11_advanced_rl.md#s6-taxonomy-of-mfrl) |
| Adaptation module | [L21](lecture_L21_sim2real.md#s35-rma-student-learning-in-latent-space) |
| Adaptive control | [L12](lecture_L12_mbrl_intro.md#s35-adaptive-control-recipe), [L21](lecture_L21_sim2real.md#s30-key-idea-of-learning-to-adapt) |
| ADR entropy | [note 06](06_simulation_synthetic_data_sim2real.md#33-automatic-domain-randomization-adr) |
| Advantage | [L11](lecture_L11_advanced_rl.md#35-actor-critic) |
| Advantage conditioning | [note 03](03_vla_and_robot_foundation_models.md#38-rl-post-training), [note 05](05_data_valuation_curation.md#315-curation-loops-at-scale-industry) |
| Adversarial obstacle mode | [hw3](repo_hw3_imitation_learning.md#21-scene-and-simulator) |
| Affinize | [L13](lecture_L13_optimal_control.md#s26-to-s28-sqp) |
| Agile Hand | [note 01](01_agile_robots_company.md#25-products) |
| Agile ONE | [note 01](01_agile_robots_company.md#25-products) |
| AgileCore, AgileAI | [note 01](01_agile_robots_company.md#25-products) |
| AI flywheel | [note 01](01_agile_robots_company.md#34-the-ai-flywheel-and-what-it-implies-for-evaluation) |
| Aleatoric noise | [note 05](05_data_valuation_curation.md#38-active-learning) |
| Algebraic Riccati equation | [L12](lecture_L12_mbrl_intro.md#s38-lqr) |
| Ansatz | [L13](lecture_L13_optimal_control.md#s16-to-s18-standard-lqr-warm-up) |
| Asymptotically stable | [L12](lecture_L12_mbrl_intro.md#33-stability-definitions) |
| Async inference | [note 07](07_evaluation_deployment_mlops.md#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| Asynchronous inference | [note 03](03_vla_and_robot_foundation_models.md#37-system-1--system-2-and-asynchronous-inference) |
| Automatic domain randomization | [note 06](06_simulation_synthetic_data_sim2real.md#33-automatic-domain-randomization-adr) |
| Backward pass, forward pass | [L13](lecture_L13_optimal_control.md#38-ilqr-with-explicit-backward-pass) |
| Baseline | [L11](lecture_L11_advanced_rl.md#34-policy-gradient-theorem-and-reinforce) |
| Behaviour cloning | [note 02](02_interview_questions_harvested.md#31-behaviour-cloning-covariate-shift-and-dagger), [note 03](03_vla_and_robot_foundation_models.md#31-behaviour-cloning-and-why-chunking-matters), [hw3](repo_hw3_imitation_learning.md#1-what-this-homework-teaches-concept-map) |
| Beta posterior | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Binning | [note 03](03_vla_and_robot_foundation_models.md#35-discrete-action-tokens-binning-fast-vq) |
| Bradley-Terry model | [note 07](07_evaluation_deployment_mlops.md#34-distributed-pairwise-ranking) |
| Bryson's rule | [L13](lecture_L13_optimal_control.md#q14-choosing-q-and-r-and-stabilizing-conditions) |
| Canary | [note 07](07_evaluation_deployment_mlops.md#39-mlops-for-robot-policies) |
| Cardinality | [note 05](05_data_valuation_curation.md#36-data-shapley-and-beta-shapley) |
| Cartesian impedance control | [note 01](01_agile_robots_company.md#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Certainty equivalence | [L13](lecture_L13_optimal_control.md#35-stochastic-lqr) |
| Clip band | [L11](lecture_L11_advanced_rl.md#s21-ppo-clipped-objective) |
| Clipped objective | [note 02](02_interview_questions_harvested.md#33-policy-gradient-ppo-gae) |
| Clopper-Pearson interval | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Closed-loop policy | [L12](lecture_L12_mbrl_intro.md#s11-open-loop-versus-closed-loop) |
| Co-fine-tuning, co-training | [note 03](03_vla_and_robot_foundation_models.md#36-co-fine-tuning-knowledge-insulation-and-data-mixtures) |
| Co-training | [note 04](04_data_collection_teleop_egocentric.md#22-human-and-egocentric-data), [note 06](06_simulation_synthetic_data_sim2real.md#22-demonstration-augmentation-and-large-simulated-datasets) |
| Compact Letter Display | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Coreset | [note 02](02_interview_questions_harvested.md#38-data-valuation), [note 05](05_data_valuation_curation.md#37-coreset-selection) |
| Cosmos 3 | [note 01](01_agile_robots_company.md#28-ai-research-compute-partnerships-publications) |
| Cost-to-go, terminal cost, value function | [L13](lecture_L13_optimal_control.md#s12-mpc-properties) |
| Covariate shift | [note 02](02_interview_questions_harvested.md#31-behaviour-cloning-covariate-shift-and-dagger), [L21](lecture_L21_sim2real.md#algorithm-of-the-privileged-teacher-and-the-student) |
| Critically damped | [L12](lecture_L12_mbrl_intro.md#34-worked-examples) |
| DAgger | [note 02](02_interview_questions_harvested.md#31-behaviour-cloning-covariate-shift-and-dagger) |
| Damping | [note 05](05_data_valuation_curation.md#31-influence-functions-koh--liang-2017) |
| Data augmentation | [note 06](06_simulation_synthetic_data_sim2real.md#32-domain-randomization-dr-as-robust-control), [L21](lecture_L21_sim2real.md#34-dr-vs-data-augmentation) |
| Data poisoning | [note 02](02_interview_questions_harvested.md#23-domain-numbers-used-in-questions) |
| Data pyramid | [note 01](01_agile_robots_company.md#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| Data scaling law | [note 03](03_vla_and_robot_foundation_models.md#39-data-scaling-and-evaluation), [note 05](05_data_valuation_curation.md#314-data-scaling-laws-for-imitation-learning-lin-et-al-2025) |
| Data Shapley | [note 02](02_interview_questions_harvested.md#38-data-valuation) |
| Data valuation | [note 01](01_agile_robots_company.md#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd), [note 05](05_data_valuation_curation.md#1-executive-summary) |
| Dataset distillation | [note 05](05_data_valuation_curation.md#39-dataset-distillation) |
| Deadly triad | [note 02](02_interview_questions_harvested.md#34-off-policy-actor-critic-sac-dqn-deadly-triad) |
| Delta action | [note 04](04_data_collection_teleop_egocentric.md#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from), [hw3](repo_hw3_imitation_learning.md#23-action-computation) |
| Delta dynamics network | [L12](lecture_L12_mbrl_intro.md#310-iterative-residual-policy) |
| Demo | [note 05](05_data_valuation_curation.md#25-demonstration-quality-and-curation-for-imitation-learning) |
| Demo augmentation | [note 06](06_simulation_synthetic_data_sim2real.md#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| Denoising iteration | [note 01](01_agile_robots_company.md#33-action-chunking-diffusion-policies-and-edge-latency) |
| Diana 7, Thor series | [note 01](01_agile_robots_company.md#25-products) |
| Diffusion Policy | [note 03](03_vla_and_robot_foundation_models.md#33-diffusion-policy) |
| Digital cousin | [note 06](06_simulation_synthetic_data_sim2real.md#38-digital-twins-vs-digital-cousins) |
| Digital twin | [note 06](06_simulation_synthetic_data_sim2real.md#38-digital-twins-vs-digital-cousins) |
| Dimensionless jerk | [note 04](04_data_collection_teleop_egocentric.md#35-smoothness-chatter-and-action-smoothing) |
| Distribution shift | [hw3](repo_hw3_imitation_learning.md#1-what-this-homework-teaches-concept-map) |
| Domain randomisation | [note 02](02_interview_questions_harvested.md#37-domain-randomisation-system-identification-real-to-sim-to-real) |
| Domain randomization | [note 06](06_simulation_synthetic_data_sim2real.md#32-domain-randomization-dr-as-robust-control), [L21](lecture_L21_sim2real.md#s23-key-idea-of-domain-randomization) |
| Drift | [note 07](07_evaluation_deployment_mlops.md#39-mlops-for-robot-policies) |
| Dynamics model | [L12](lecture_L12_mbrl_intro.md#31-dynamics-models-and-the-rlcontrol-objective) |
| Egocentric data | [note 04](04_data_collection_teleop_egocentric.md#38-egocentric-human-data-and-the-embodiment-gap) |
| Egocentric video | [note 01](01_agile_robots_company.md#36-human-and-egocentric-data) |
| Elites | [L13](lecture_L13_optimal_control.md#s37-cem) |
| Embodiment | [note 03](03_vla_and_robot_foundation_models.md#open-x-embodiment--rt-x-oct-2023) |
| Embodiment gap | [note 04](04_data_collection_teleop_egocentric.md#38-egocentric-human-data-and-the-embodiment-gap) |
| Epistemic disagreement | [note 05](05_data_valuation_curation.md#38-active-learning) |
| Equilibrium | [L12](lecture_L12_mbrl_intro.md#s39-linearization) |
| Excess loss | [note 05](05_data_valuation_curation.md#311-data-mixture-optimization-doremi-to-re-mix) |
| Expectile regression | [note 02](02_interview_questions_harvested.md#35-offline-rl-choices-bc-td3bc-iql-cql) |
| Exponentially stable | [L12](lecture_L12_mbrl_intro.md#33-stability-definitions) |
| Extrinsics latent | [L21](lecture_L21_sim2real.md#rma-phases-as-equations) |
| Facility location | [note 05](05_data_valuation_curation.md#37-coreset-selection) |
| Facility-location coreset | [note 01](01_agile_robots_company.md#52-questions-with-answer-hints) |
| Failure taxonomy | [note 02](02_interview_questions_harvested.md#39-evaluation-statistics), [note 07](07_evaluation_deployment_mlops.md#32-real-world-protocol-design) |
| Fallback controller | [note 07](07_evaluation_deployment_mlops.md#38-safety-envelopes-watchdogs-fallback-controllers) |
| FAST tokenizer | [note 03](03_vla_and_robot_foundation_models.md#35-discrete-action-tokens-binning-fast-vq) |
| Feedback gain | [L13](lecture_L13_optimal_control.md#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics) |
| Feedback linearization | [L12](lecture_L12_mbrl_intro.md#s41-feedback-linearization) |
| Feedforward term | [L12](lecture_L12_mbrl_intro.md#s36-trajectory-tracking), [L13](lecture_L13_optimal_control.md#36-general-lqr-with-cross-term-linear-cost-terms-and-affine-dynamics) |
| Fisher information matrix | [L11](lecture_L11_advanced_rl.md#s15-npg-the-fix) |
| Flow matching | [note 03](03_vla_and_robot_foundation_models.md#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| Foundation model, VLA | [note 01](01_agile_robots_company.md#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| Franka Research 3 | [note 01](01_agile_robots_company.md#26-franka-emika-acquisition-2023-and-consequences) |
| Friction cone | [L21](lecture_L21_sim2real.md#s40-cajun-centroidal-rl-and-a-qp-based-mpc) |
| Gaussian splatting | [note 06](06_simulation_synthetic_data_sim2real.md#39-gaussian-splatting-for-real-to-sim-rendering) |
| Gemini Robotics | [note 01](01_agile_robots_company.md#28-ai-research-compute-partnerships-publications) |
| Generalized advantage estimation | [L11](lecture_L11_advanced_rl.md#generalized-advantage-estimation) |
| Generation success rate | [note 06](06_simulation_synthetic_data_sim2real.md#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| Grandmaster | [note 04](04_data_collection_teleop_egocentric.md#311-synchronisation-and-time-stamping) |
| Gripper chatter | [note 04](04_data_collection_teleop_egocentric.md#35-smoothness-chatter-and-action-smoothing) |
| Ground reaction force | [L21](lecture_L21_sim2real.md#s40-cajun-centroidal-rl-and-a-qp-based-mpc) |
| Group DRO | [note 05](05_data_valuation_curation.md#311-data-mixture-optimization-doremi-to-re-mix) |
| Hallucinated gradient | [note 05](05_data_valuation_curation.md#38-active-learning) |
| Hand-held end-effector | [note 04](04_data_collection_teleop_egocentric.md#31-the-four-teleop-families-and-what-signal-each-produces) |
| Harness | [hw3](repo_hw3_imitation_learning.md#27-evaluation) |
| Hessian-vector product | [note 05](05_data_valuation_curation.md#31-influence-functions-koh--liang-2017) |
| HG-DAgger | [hw3](repo_hw3_imitation_learning.md#28-dagger-loop) |
| Higher-level policy | [note 06](06_simulation_synthetic_data_sim2real.md#35-learning-higher-level-policies) |
| Hindsight labelling | [note 04](04_data_collection_teleop_egocentric.md#37-language-and-retroactive-annotation) |
| Hover | [L12](lecture_L12_mbrl_intro.md#s26-the-2-d-drone-planar-quadrotor) |
| Human intervention | [note 03](03_vla_and_robot_foundation_models.md#38-rl-post-training) |
| Hurwitz matrix | [L12](lecture_L12_mbrl_intro.md#s37-linear-systems) |
| hw3 | [note 04](04_data_collection_teleop_egocentric.md#314-mapping-the-eth-hw3-pipeline-to-industrial-practice) |
| Hybrid force/position control | [note 01](01_agile_robots_company.md#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Identifiability | [L21](lecture_L21_sim2real.md#35-learning-to-adapt-and-adaptive-control) |
| Idle segment | [note 04](04_data_collection_teleop_egocentric.md#34-idle-segments-stalling-and-the-do-nothing-bias) |
| Importance sampling | [note 02](02_interview_questions_harvested.md#36-reward-shaping-and-importance-sampling), [L11](lecture_L11_advanced_rl.md#37-importance-sampling-and-the-trust-region-approximation) |
| Industrial AI Cloud | [note 01](01_agile_robots_company.md#28-ai-research-compute-partnerships-publications) |
| Influence function | [note 02](02_interview_questions_harvested.md#38-data-valuation), [note 05](05_data_valuation_curation.md#31-influence-functions-koh--liang-2017) |
| Initial condition | [note 07](07_evaluation_deployment_mlops.md#32-real-world-protocol-design) |
| Input-to-state stability | [L12](lecture_L12_mbrl_intro.md#s33-uncertainty-and-input-to-state-stability) |
| Integral control | [L12](lecture_L12_mbrl_intro.md#s34-integral-control) |
| Interview loop | [note 02](02_interview_questions_harvested.md#1-executive-summary) |
| Intrinsics, extrinsics | [note 04](04_data_collection_teleop_egocentric.md#312-multi-camera-calibration) |
| Knowledge Insulation | [note 03](03_vla_and_robot_foundation_models.md#36-co-fine-tuning-knowledge-insulation-and-data-mixtures) |
| L1 adaptive control | [L21](lecture_L21_sim2real.md#datt-dynamics-and-the-l1-estimate) |
| Latency budget | [note 07](07_evaluation_deployment_mlops.md#37-deployment-stack-and-latency-budget) |
| Leader-follower | [note 04](04_data_collection_teleop_egocentric.md#31-the-four-teleop-families-and-what-signal-each-produces) |
| Learning to adapt | [note 06](06_simulation_synthetic_data_sim2real.md#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| Leave-one-out | [note 05](05_data_valuation_curation.md#36-data-shapley-and-beta-shapley) |
| Leave-one-out advantage | [note 03](03_vla_and_robot_foundation_models.md#38-rl-post-training) |
| Leave-one-out value | [note 02](02_interview_questions_harvested.md#38-data-valuation) |
| LeRobotDataset v3 | [note 07](07_evaluation_deployment_mlops.md#26-mlops-and-data-infrastructure) |
| Leveling | [note 02](02_interview_questions_harvested.md#21-loop-structures-senior-level) |
| Line search | [L13](lecture_L13_optimal_control.md#38-ilqr-with-explicit-backward-pass) |
| Linear datamodeling score | [note 05](05_data_valuation_curation.md#33-trak-park-et-al-2023) |
| Linearization | [L12](lecture_L12_mbrl_intro.md#s39-linearization) |
| Lyapunov function | [L12](lecture_L12_mbrl_intro.md#s32-lyapunov-methods) |
| MagCache | [note 01](01_agile_robots_company.md#33-action-chunking-diffusion-policies-and-edge-latency) |
| Marginal contribution | [note 05](05_data_valuation_curation.md#36-data-shapley-and-beta-shapley) |
| Maximum-entropy objective | [L11](lecture_L11_advanced_rl.md#310-sac) |
| MCAP | [note 07](07_evaluation_deployment_mlops.md#26-mlops-and-data-infrastructure) |
| Mixture weights | [note 05](05_data_valuation_curation.md#311-data-mixture-optimization-doremi-to-re-mix) |
| Mocap body | [hw3](repo_hw3_imitation_learning.md#21-scene-and-simulator) |
| Model exploitation | [L13](lecture_L13_optimal_control.md#q17-sampling-based-mpc-with-a-learned-model) |
| Model registry | [note 07](07_evaluation_deployment_mlops.md#39-mlops-for-robot-policies) |
| Model-based RL | [L12](lecture_L12_mbrl_intro.md#32-the-unified-optimal-control-and-mbrl-problem) |
| Model-free RL | [L11](lecture_L11_advanced_rl.md#34-policy-gradient-theorem-and-reinforce), [L12](lecture_L12_mbrl_intro.md#s4-recap-of-the-rl-objective) |
| Momentum observer | [note 01](01_agile_robots_company.md#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Multicube | [hw3](repo_hw3_imitation_learning.md#21-scene-and-simulator) |
| Natural gradient | [L11](lecture_L11_advanced_rl.md#s15-npg-the-fix) |
| Neural trajectories | [note 03](03_vla_and_robot_foundation_models.md#gr00t-n1-mar-18-2025-gtc) |
| Neural trajectory | [note 06](06_simulation_synthetic_data_sim2real.md#311-video-world-models-as-data-dreamgen) |
| Non-parametric mismatch | [note 06](06_simulation_synthetic_data_sim2real.md#31-the-reality-gap-formally), [L21](lecture_L21_sim2real.md#31-dynamics-with-an-uncertainty-parameter) |
| Normalizer | [hw3](repo_hw3_imitation_learning.md#24-dataset) |
| Null space | [note 01](01_agile_robots_company.md#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Off-policy | [L11](lecture_L11_advanced_rl.md#39-ddpg) |
| Offline replay error | [note 06](06_simulation_synthetic_data_sim2real.md#36-system-identification) |
| Offline RL | [note 02](02_interview_questions_harvested.md#35-offline-rl-choices-bc-td3bc-iql-cql) |
| On-policy | [L11](lecture_L11_advanced_rl.md#q1-taxonomy-of-model-free-rl-and-when-to-pick-each-family) |
| Open-loop | [note 03](03_vla_and_robot_foundation_models.md#31-behaviour-cloning-and-why-chunking-matters), [hw3](repo_hw3_imitation_learning.md#27-evaluation) |
| Open-loop plan | [L12](lecture_L12_mbrl_intro.md#s11-open-loop-versus-closed-loop) |
| Open-loop planning | [L13](lecture_L13_optimal_control.md#s7-trajectory-optimization-versus-policy-optimization) |
| p-hacking | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Paired design | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Parametric mismatch | [note 06](06_simulation_synthetic_data_sim2real.md#31-the-reality-gap-formally), [L21](lecture_L21_sim2real.md#31-dynamics-with-an-uncertainty-parameter) |
| Performance gap | [note 06](06_simulation_synthetic_data_sim2real.md#31-the-reality-gap-formally) |
| Performance influence | [note 05](05_data_valuation_curation.md#cupid-influence-on-return) |
| Performance-difference identity | [L11](lecture_L11_advanced_rl.md#36-performance-difference-identity) |
| Physical AI | [note 01](01_agile_robots_company.md#1-executive-summary) |
| Physics-based simulator | [L21](lecture_L21_sim2real.md#s6-physics-based-and-data-driven-simulators) |
| Policy-gradient method | [L11](lecture_L11_advanced_rl.md#s6-taxonomy-of-mfrl) |
| Polyak averaging | [L11](lecture_L11_advanced_rl.md#39-ddpg) |
| Potential-based shaping | [note 02](02_interview_questions_harvested.md#36-reward-shaping-and-importance-sampling) |
| Precision and recall for distributions | [note 05](05_data_valuation_curation.md#precision-and-recall-for-distributions) |
| Precision ladder | [note 07](07_evaluation_deployment_mlops.md#37-deployment-stack-and-latency-budget) |
| Prediction-powered inference | [note 07](07_evaluation_deployment_mlops.md#33-simulated-evaluation-as-a-proxy) |
| Privileged factors | [L12](lecture_L12_mbrl_intro.md#s21-example-3-mfrl-conditioned-on-or-augmented-by-a-model) |
| Privileged information | [L21](lecture_L21_sim2real.md#s32-to-s34-locomotion-with-a-privileged-teacher) |
| Privileged teacher | [L21](lecture_L21_sim2real.md#s30-key-idea-of-learning-to-adapt) |
| Privileged teacher-student | [note 06](06_simulation_synthetic_data_sim2real.md#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| Probability ratio | [L11](lecture_L11_advanced_rl.md#s21-ppo-clipped-objective) |
| Project deep-dive | [note 02](02_interview_questions_harvested.md#1-executive-summary) |
| Proprioceptive history | [L21](lecture_L21_sim2real.md#s32-to-s34-locomotion-with-a-privileged-teacher) |
| Proximal Bregman response function | [note 05](05_data_valuation_curation.md#31-influence-functions-koh--liang-2017) |
| Pseudo-action | [note 06](06_simulation_synthetic_data_sim2real.md#311-video-world-models-as-data-dreamgen) |
| Rank violation | [note 06](06_simulation_synthetic_data_sim2real.md#310-sim-based-evaluation-metrics-simplerenv) |
| Reach-avoid value network | [L21](lecture_L21_sim2real.md#s36-abs-variant-the-student-predicts-rays) |
| Real-Time Chunking | [note 07](07_evaluation_deployment_mlops.md#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| Real-to-sim | [note 02](02_interview_questions_harvested.md#37-domain-randomisation-system-identification-real-to-sim-to-real) |
| Real-to-sim evaluation | [note 03](03_vla_and_robot_foundation_models.md#39-data-scaling-and-evaluation) |
| Real-to-sim-to-real | [note 01](01_agile_robots_company.md#35-real-to-sim-to-real-and-procedural-generation), [note 06](06_simulation_synthetic_data_sim2real.md#25-real-to-sim-digital-twins-cousins-gaussian-splatting) |
| Real2sim | [L21](lecture_L21_sim2real.md#37-real-to-sim-system-identification) |
| Reality gap | [note 06](06_simulation_synthetic_data_sim2real.md#31-the-reality-gap-formally) |
| Receding horizon | [L13](lecture_L13_optimal_control.md#32-mpc-and-receding-horizon-control) |
| Relative trajectory | [note 04](04_data_collection_teleop_egocentric.md#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from) |
| Reparameterization trick | [L11](lecture_L11_advanced_rl.md#310-sac) |
| Replay buffer | [L11](lecture_L11_advanced_rl.md#32-dqn) |
| Residual | [L12](lecture_L12_mbrl_intro.md#s15-champion-level-drone-racing) |
| Residual RL | [L11](lecture_L11_advanced_rl.md#q15-algorithm-choice-for-2-hours-of-real-robot-time) |
| Retake | [note 04](04_data_collection_teleop_egocentric.md#36-retakes-success-labels-and-failure-data) |
| Retargeting | [note 01](01_agile_robots_company.md#36-human-and-egocentric-data), [note 04](04_data_collection_teleop_egocentric.md#31-the-four-teleop-families-and-what-signal-each-produces) |
| Reward-to-go | [L11](lecture_L11_advanced_rl.md#34-policy-gradient-theorem-and-reinforce) |
| Riccati recursion | [L13](lecture_L13_optimal_control.md#34-standard-discrete-time-lqr) |
| Robust adaptive control | [L21](lecture_L21_sim2real.md#s30-key-idea-of-learning-to-adapt) |
| Robust control | [note 06](06_simulation_synthetic_data_sim2real.md#32-domain-randomization-dr-as-robust-control), [L21](lecture_L21_sim2real.md#33-domain-randomization-as-robust-control) |
| Rollout | [note 05](05_data_valuation_curation.md#demo-score-rollout-classifier) |
| Rubric | [note 02](02_interview_questions_harvested.md#22-rubric-language), [note 07](07_evaluation_deployment_mlops.md#32-real-world-protocol-design) |
| Rule of three | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Safe-stoppable envelope | [note 07](07_evaluation_deployment_mlops.md#38-safety-envelopes-watchdogs-fallback-controllers) |
| Safety filter | [note 07](07_evaluation_deployment_mlops.md#38-safety-envelopes-watchdogs-fallback-controllers), [L12](lecture_L12_mbrl_intro.md#s22-example-4-mfrl-filteredguidedguarded-by-model-based-control) |
| Sample efficiency | [L11](lecture_L11_advanced_rl.md#s11-sample-efficiency-spectrum) |
| SE(3) transform | [note 06](06_simulation_synthetic_data_sim2real.md#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| Self-influence | [note 05](05_data_valuation_curation.md#32-tracin-pruthi-2020) |
| Semantic dedup | [note 05](05_data_valuation_curation.md#310-semantic-dedup-and-diversification) |
| Semivalue | [note 05](05_data_valuation_curation.md#36-data-shapley-and-beta-shapley) |
| Sequential test | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Shadow mode | [note 05](05_data_valuation_curation.md#315-curation-loops-at-scale-industry), [note 07](07_evaluation_deployment_mlops.md#39-mlops-for-robot-policies) |
| Shard | [note 04](04_data_collection_teleop_egocentric.md#25-formats-sync-calibration) |
| Sim-to-real correlation coefficient | [note 06](06_simulation_synthetic_data_sim2real.md#310-sim-based-evaluation-metrics-simplerenv) |
| Sim2real | [L21](lecture_L21_sim2real.md#22-why-sim2real-is-useful-but-challenging) |
| Single integrator, double integrator | [L12](lecture_L12_mbrl_intro.md#s30-single-integrator) |
| Snippet | [note 02](02_interview_questions_harvested.md#7-uncertainties-and-things-that-could-not-be-verified) |
| Soak time | [note 07](07_evaluation_deployment_mlops.md#1-executive-summary) |
| Spectral arc length, LDLJ | [note 05](05_data_valuation_curation.md#smoothness-and-telemetry-metrics-2026) |
| SSL prototypes | [note 05](05_data_valuation_curation.md#310-semantic-dedup-and-diversification) |
| Stabilizable, detectable | [L13](lecture_L13_optimal_control.md#s19-time-invariant-and-infinite-horizon-lqr) |
| Stable | [L12](lecture_L12_mbrl_intro.md#33-stability-definitions) |
| Stalling fraction | [note 04](04_data_collection_teleop_egocentric.md#34-idle-segments-stalling-and-the-do-nothing-bias) |
| Student policy | [L21](lecture_L21_sim2real.md#s30-key-idea-of-learning-to-adapt) |
| Submodular objective | [note 05](05_data_valuation_curation.md#37-coreset-selection) |
| Success rate | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic), [hw3](repo_hw3_imitation_learning.md#27-evaluation) |
| Surrogate objective | [L11](lecture_L11_advanced_rl.md#37-importance-sampling-and-the-trust-region-approximation) |
| System 1, System 2 | [note 03](03_vla_and_robot_foundation_models.md#37-system-1--system-2-and-asynchronous-inference) |
| System ID | [note 01](01_agile_robots_company.md#35-real-to-sim-to-real-and-procedural-generation) |
| System identification | [note 06](06_simulation_synthetic_data_sim2real.md#36-system-identification), [L12](lecture_L12_mbrl_intro.md#s7-what-if-we-know-the-transition-dynamics) |
| Takeover | [note 04](04_data_collection_teleop_egocentric.md#39-autonomous-rollouts-scripted-policies-and-interventions-as-data), [hw3](repo_hw3_imitation_learning.md#28-dagger-loop) |
| Target network | [L11](lecture_L11_advanced_rl.md#32-dqn) |
| Task-space device | [note 04](04_data_collection_teleop_egocentric.md#31-the-four-teleop-families-and-what-signal-each-produces) |
| Teleoperation | [note 02](02_interview_questions_harvested.md#23-domain-numbers-used-in-questions), [hw3](repo_hw3_imitation_learning.md#22-teleoperation-and-raw-storage) |
| Teleoperation (teleop) | [note 04](04_data_collection_teleop_egocentric.md#31-the-four-teleop-families-and-what-signal-each-produces) |
| Telescoping | [L11](lecture_L11_advanced_rl.md#36-performance-difference-identity) |
| Temperature | [L11](lecture_L11_advanced_rl.md#310-sac), [L13](lecture_L13_optimal_control.md#s36-mppi) |
| Temporal ensemble | [note 02](02_interview_questions_harvested.md#32-action-chunking-and-temporal-ensembling) |
| Temporal ensembling | [note 01](01_agile_robots_company.md#33-action-chunking-diffusion-policies-and-edge-latency), [note 03](03_vla_and_robot_foundation_models.md#31-behaviour-cloning-and-why-chunking-matters), [note 04](04_data_collection_teleop_egocentric.md#33-action-chunking-and-temporal-ensembling-alohaact), [note 07](07_evaluation_deployment_mlops.md#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| TensorRT engine | [note 07](07_evaluation_deployment_mlops.md#37-deployment-stack-and-latency-budget) |
| Terrain curriculum | [L21](lecture_L21_sim2real.md#q21-the-automatic-terrain-curriculum) |
| Tier tag | [note 02](02_interview_questions_harvested.md#83-what-changed-in-the-question-bank) |
| Time-optimal control | [L12](lecture_L12_mbrl_intro.md#s10-the-unified-problem) |
| Trajectory optimization | [L13](lecture_L13_optimal_control.md#31-finite-horizon-trajectory-optimization) |
| Transition diversity | [note 05](05_data_valuation_curation.md#312-demonstration-quality-for-imitation-learning) |
| Trigger | [note 05](05_data_valuation_curation.md#315-curation-loops-at-scale-industry) |
| Trust region | [L11](lecture_L11_advanced_rl.md#s17-why-the-identity-is-both-useful-and-useless), [L13](lecture_L13_optimal_control.md#q13-trust-region-in-sqp) |
| Utility | [note 05](05_data_valuation_curation.md#36-data-shapley-and-beta-shapley) |
| Value-based method | [L11](lecture_L11_advanced_rl.md#s6-taxonomy-of-mfrl) |
| Variant aggregation | [note 06](06_simulation_synthetic_data_sim2real.md#1-executive-summary) |
| Vendi score | [note 05](05_data_valuation_curation.md#vendi-score) |
| Verifier-curated rollouts | [note 04](04_data_collection_teleop_egocentric.md#39-autonomous-rollouts-scripted-policies-and-interventions-as-data) |
| Vision-language model (VLM) | [note 03](03_vla_and_robot_foundation_models.md#1-executive-summary) |
| Vision-language-action model (VLA) | [note 03](03_vla_and_robot_foundation_models.md#1-executive-summary) |
| Visual matching | [note 06](06_simulation_synthetic_data_sim2real.md#26-sim-based-evaluation), [note 07](07_evaluation_deployment_mlops.md#33-simulated-evaluation-as-a-proxy) |
| Wald interval | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Wall-clock time | [L11](lecture_L11_advanced_rl.md#s11-sample-efficiency-spectrum) |
| Warm start | [L13](lecture_L13_optimal_control.md#32-mpc-and-receding-horizon-control) |
| Watchdog | [note 07](07_evaluation_deployment_mlops.md#38-safety-envelopes-watchdogs-fallback-controllers) |
| Wilson interval | [note 02](02_interview_questions_harvested.md#39-evaluation-statistics) |
| Wilson score interval | [note 07](07_evaluation_deployment_mlops.md#31-success-rate-as-a-statistic) |
| Wrench | [note 01](01_agile_robots_company.md#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |

<!-- index:terms:end -->

## Abbreviation index

<!-- index:abbr:start -->

| Abbreviation | Full form | Used in |
|---|---|---|
| 3C | Computers, communications and consumer electronics | [note 01](01_agile_robots_company.md) |
| 3DGS | 3D Gaussian splatting | [note 06](06_simulation_synthetic_data_sim2real.md) |
| A2C | Advantage actor-critic | [L11](lecture_L11_advanced_rl.md) |
| A3C | Asynchronous advantage actor-critic | [L11](lecture_L11_advanced_rl.md) |
| ABI | application binary interface | [note 07](07_evaluation_deployment_mlops.md) |
| ABS | Agile But Safe | [L11](lecture_L11_advanced_rl.md), [L21](lecture_L21_sim2real.md) |
| AC | Actor-critic | [L11](lecture_L11_advanced_rl.md) |
| ACT | Action Chunking with Transformers | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| ADMM | alternating direction method of multipliers | [L13](lecture_L13_optimal_control.md) |
| ADR | automatic domain randomization | [note 02](02_interview_questions_harvested.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| AE | Automation Engineering (thyssenkrupp AE) | [note 01](01_agile_robots_company.md) |
| AG | Aktiengesellschaft (German stock corporation) | [note 01](01_agile_robots_company.md) |
| AGV | Automated guided vehicle | [note 01](01_agile_robots_company.md) |
| AMR | Autonomous mobile robot | [note 01](01_agile_robots_company.md) |
| ANN | approximate nearest neighbour | [note 02](02_interview_questions_harvested.md) |
| AO-RRT | asymptotically optimal RRT | [L13](lecture_L13_optimal_control.md) |
| APAC | Asia-Pacific | [note 01](01_agile_robots_company.md) |
| API | application programming interface | [note 03](03_vla_and_robot_foundation_models.md) |
| AR | autoregressive / augmented reality | [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| AR, VR | Augmented reality, virtual reality | [note 01](01_agile_robots_company.md) |
| ARE | algebraic Riccati equation | [L12](lecture_L12_mbrl_intro.md) |
| ATE | absolute trajectory error | [note 04](04_data_collection_teleop_egocentric.md) |
| AWR | advantage-weighted regression | [note 02](02_interview_questions_harvested.md) |
| BC | behaviour cloning | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md), [L11](lecture_L11_advanced_rl.md), [L13](lecture_L13_optimal_control.md), [hw3](repo_hw3_imitation_learning.md) |
| BC-RNN | behaviour cloning with a recurrent neural network | [note 04](04_data_collection_teleop_egocentric.md) |
| BD | Boston Dynamics | [note 02](02_interview_questions_harvested.md) |
| BF16 | bfloat16, a 16-bit floating-point format | [note 07](07_evaluation_deployment_mlops.md) |
| BOM | bill of materials | [note 04](04_data_collection_teleop_egocentric.md) |
| BPE | byte-pair encoding | [note 03](03_vla_and_robot_foundation_models.md) |
| BSP | Board support package | [note 01](01_agile_robots_company.md) |
| CAD | Computer-aided design | [note 01](01_agile_robots_company.md), [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| CAJun | continuous adaptive jumping with a learned centroidal controller / Continuous Adaptive Jumping using a Learned Centroidal Controller | [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| CBF | control barrier function | [note 07](07_evaluation_deployment_mlops.md), [L12](lecture_L12_mbrl_intro.md) |
| CBF-QP | control barrier function quadratic program | [note 07](07_evaluation_deployment_mlops.md) |
| CC BY-NC-SA | Creative Commons Attribution-NonCommercial-ShareAlike | [note 03](03_vla_and_robot_foundation_models.md) |
| CDF | cumulative distribution function | [note 07](07_evaluation_deployment_mlops.md) |
| CEM | cross-entropy method | [L13](lecture_L13_optimal_control.md) |
| CEO | Chief executive officer | [note 01](01_agile_robots_company.md) |
| CG | conjugate gradient | [note 05](05_data_valuation_curation.md), [L11](lecture_L11_advanced_rl.md) |
| CI | Continuous integration / confidence interval / confidence interval; in section 3.9 and Q20 also continuous integration | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 07](07_evaluation_deployment_mlops.md), [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| CI/CD | continuous integration and continuous delivery | [note 02](02_interview_questions_harvested.md) |
| CMA-ES | covariance matrix adaptation evolution strategy | [L13](lecture_L13_optimal_control.md) |
| CMU | Carnegie Mellon University | [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| CNN | convolutional neural network | [note 02](02_interview_questions_harvested.md) |
| COM | center of mass | [L12](lecture_L12_mbrl_intro.md) |
| CoM | center of mass | [L21](lecture_L21_sim2real.md) |
| CoRL | Conference on Robot Learning | [note 03](03_vla_and_robot_foundation_models.md), [note 07](07_evaluation_deployment_mlops.md) |
| CPU | central processing unit | [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| CQL | Conservative Q-Learning | [note 02](02_interview_questions_harvested.md) |
| CRF | constant rate factor | [note 04](04_data_collection_teleop_egocentric.md) |
| CVAE | conditional variational autoencoder | [note 03](03_vla_and_robot_foundation_models.md) |
| CVE | Common Vulnerabilities and Exposures | [note 07](07_evaluation_deployment_mlops.md) |
| D4PG | Distributed distributional DDPG | [L11](lecture_L11_advanced_rl.md) |
| D4RL | Datasets for Deep Data-Driven Reinforcement Learning | [note 03](03_vla_and_robot_foundation_models.md) |
| DAG | Directed acyclic graph | [note 01](01_agile_robots_company.md) |
| DAgger | Dataset Aggregation | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| DARE | discrete-time algebraic Riccati equation | [L13](lecture_L13_optimal_control.md) |
| DART | Disturbances for Augmenting Robot Trajectories | [L13](lecture_L13_optimal_control.md) |
| DATT | Deep Adaptive Trajectory Tracking | [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| DCT | discrete cosine transform | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md) |
| DDIM | denoising diffusion implicit model | [note 03](03_vla_and_robot_foundation_models.md) |
| DDP | differential dynamic programming | [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| DDPG | Deep Deterministic Policy Gradient | [L11](lecture_L11_advanced_rl.md) |
| DDPM | denoising diffusion probabilistic model | [note 03](03_vla_and_robot_foundation_models.md) |
| DDQN | Double DQN | [L11](lecture_L11_advanced_rl.md) |
| dedup | deduplication | [note 05](05_data_valuation_curation.md) |
| demo | demonstration | [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| DiT | diffusion transformer | [note 03](03_vla_and_robot_foundation_models.md), [note 07](07_evaluation_deployment_mlops.md) |
| DJ | dimensionless jerk | [note 04](04_data_collection_teleop_egocentric.md) |
| DLR | German Aerospace Center (Deutsches Zentrum für Luft- und Raumfahrt) / German Aerospace Center | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md) |
| DMD-MPC | dynamic mirror descent MPC | [L13](lecture_L13_optimal_control.md) |
| DNN | deep neural network | [L13](lecture_L13_optimal_control.md) |
| DoF | Degrees of freedom | [note 01](01_agile_robots_company.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| DP | Diffusion Policy / dynamic programming | [note 03](03_vla_and_robot_foundation_models.md), [L13](lecture_L13_optimal_control.md) |
| DPO | direct preference optimization | [note 03](03_vla_and_robot_foundation_models.md) |
| DPP | determinantal point process | [note 05](05_data_valuation_curation.md) |
| DQN | Deep Q-Network | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [L11](lecture_L11_advanced_rl.md), [L13](lecture_L13_optimal_control.md) |
| DR | domain randomisation | [note 02](02_interview_questions_harvested.md), [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| DRO | distributionally robust optimization | [note 05](05_data_valuation_curation.md) |
| DSL | domain-specific language | [note 06](06_simulation_synthetic_data_sim2real.md) |
| DVC | Data Version Control | [note 07](07_evaluation_deployment_mlops.md) |
| E-stop | emergency stop | [note 07](07_evaluation_deployment_mlops.md) |
| E2E | end-to-end | [L21](lecture_L21_sim2real.md) |
| EE | end-effector | [note 04](04_data_collection_teleop_egocentric.md), [hw3](repo_hw3_imitation_learning.md) |
| EE, EEF | end effector | [note 03](03_vla_and_robot_foundation_models.md) |
| EK-FAC | eigenvalue-corrected Kronecker-factored approximate curvature | [note 05](05_data_valuation_curation.md) |
| EM | expectation-maximization | [note 07](07_evaluation_deployment_mlops.md) |
| EMF | electromagnetic field | [note 04](04_data_collection_teleop_egocentric.md) |
| env | Environment | [L11](lecture_L11_advanced_rl.md) |
| env, envs | environment, environments | [note 06](06_simulation_synthetic_data_sim2real.md) |
| ER | embodied reasoning (Gemini Robotics-ER) | [note 03](03_vla_and_robot_foundation_models.md) |
| ERFI | external random force injection | [L21](lecture_L21_sim2real.md) |
| F/T | force-torque | [note 07](07_evaluation_deployment_mlops.md), [L21](lecture_L21_sim2real.md) |
| FAANG | Facebook, Amazon, Apple, Netflix, Google | [note 02](02_interview_questions_harvested.md) |
| FAST | Frequency-space Action Sequence Tokenization | [note 03](03_vla_and_robot_foundation_models.md) |
| FCI | Franka Control Interface | [note 01](01_agile_robots_company.md) |
| FiLM | feature-wise linear modulation | [note 03](03_vla_and_robot_foundation_models.md) |
| FP3 | Franka Production 3 | [note 01](01_agile_robots_company.md) |
| FP4, FP8 | 4-bit and 8-bit floating point | [note 01](01_agile_robots_company.md) |
| FP8 | 8-bit floating point | [note 07](07_evaluation_deployment_mlops.md) |
| FPS | frames per second | [note 02](02_interview_questions_harvested.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| fps | frames per second | [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| FQI | Fitted Q-iteration | [L11](lecture_L11_advanced_rl.md) |
| FR3 | Franka Research 3 | [note 01](01_agile_robots_company.md) |
| FT | fine-tuning | [note 03](03_vla_and_robot_foundation_models.md) |
| GA | general availability | [note 03](03_vla_and_robot_foundation_models.md) |
| GAE | Generalized Advantage Estimation | [note 02](02_interview_questions_harvested.md), [L11](lecture_L11_advanced_rl.md) |
| GD | gradient descent | [L13](lecture_L13_optimal_control.md) |
| GNSS | global navigation satellite system | [note 04](04_data_collection_teleop_egocentric.md) |
| GPU | Graphics processing unit | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| GRF | ground reaction force | [L21](lecture_L21_sim2real.md) |
| GRPO | group relative policy optimization | [note 03](03_vla_and_robot_foundation_models.md) |
| GT | ground truth | [note 04](04_data_collection_teleop_egocentric.md) |
| GTC | GPU Technology Conference | [note 03](03_vla_and_robot_foundation_models.md) |
| GUI | graphical user interface | [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| H2O | Human2Humanoid | [L21](lecture_L21_sim2real.md) |
| HDF5 | Hierarchical Data Format version 5 | [note 04](04_data_collection_teleop_egocentric.md) |
| HER | hindsight experience replay | [note 02](02_interview_questions_harvested.md), [L11](lecture_L11_advanced_rl.md) |
| HF | Hugging Face | [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| HG-DAgger | human-gated DAgger | [note 03](03_vla_and_robot_foundation_models.md), [hw3](repo_hw3_imitation_learning.md) |
| HIL | hardware-in-the-loop | [note 07](07_evaluation_deployment_mlops.md) |
| HIL-SERL | human-in-the-loop sample-efficient robotic RL | [note 03](03_vla_and_robot_foundation_models.md) |
| HJB | Hamilton-Jacobi-Bellman (equation) | [L12](lecture_L12_mbrl_intro.md) |
| HQ | Headquarters | [note 01](01_agile_robots_company.md) |
| HR | Human resources | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md) |
| HRB | Handelsregister B (German commercial register, section B) | [note 01](01_agile_robots_company.md) |
| HRI | Human-robot interaction | [note 01](01_agile_robots_company.md) |
| HVP | Hessian-vector product | [note 05](05_data_valuation_curation.md) |
| i.i.d. | independent and identically distributed | [L13](lecture_L13_optimal_control.md) |
| IC | initial condition | [note 07](07_evaluation_deployment_mlops.md) |
| ICLR | International Conference on Learning Representations | [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md) |
| ICML | International Conference on Machine Learning | [L11](lecture_L11_advanced_rl.md) |
| ID, sysID | system identification | [L12](lecture_L12_mbrl_intro.md) |
| IDM | inverse dynamics model | [note 06](06_simulation_synthetic_data_sim2real.md) |
| IF | influence function | [note 05](05_data_valuation_curation.md) |
| IHVP | inverse-Hessian-vector product | [note 05](05_data_valuation_curation.md) |
| IK | inverse kinematics | [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L21](lecture_L21_sim2real.md) |
| IL | Imitation learning | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 06](06_simulation_synthetic_data_sim2real.md), [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md), [hw3](repo_hw3_imitation_learning.md) |
| iLQR | iterative LQR / iterative linear quadratic regulator | [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| IMU | Inertial measurement unit | [note 01](01_agile_robots_company.md), [note 04](04_data_collection_teleop_egocentric.md), [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| INT4 | 4-bit integer | [note 07](07_evaluation_deployment_mlops.md) |
| INT8 | 8-bit integer | [note 02](02_interview_questions_harvested.md) |
| IoU | intersection over union | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md) |
| IP | Intellectual property | [note 01](01_agile_robots_company.md) |
| IQL | Implicit Q-Learning | [note 02](02_interview_questions_harvested.md) |
| IRP | Iterative Residual Policy | [L12](lecture_L12_mbrl_intro.md) |
| IS | importance sampling | [note 02](02_interview_questions_harvested.md) |
| ISS | input-to-state stability | [L12](lecture_L12_mbrl_intro.md) |
| JD | Job description | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md) |
| K-FAC | Kronecker-factored approximate curvature | [note 05](05_data_valuation_curation.md) |
| k-NN | k-nearest-neighbor | [note 05](05_data_valuation_curation.md) |
| KI | Knowledge Insulation | [note 03](03_vla_and_robot_foundation_models.md) |
| KKT | Karush-Kuhn-Tucker | [L13](lecture_L13_optimal_control.md) |
| KL | Kullback-Leibler | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [L11](lecture_L11_advanced_rl.md), [L13](lecture_L13_optimal_control.md) |
| KPI | Key performance indicator | [note 01](01_agile_robots_company.md) |
| KV | key-value | [note 03](03_vla_and_robot_foundation_models.md) |
| LAN | local area network | [note 07](07_evaluation_deployment_mlops.md) |
| LBM | Large Behavior Model | [note 07](07_evaluation_deployment_mlops.md) |
| LDLJ | log-dimensionless-jerk | [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md) |
| LDS | linear datamodeling score | [note 05](05_data_valuation_curation.md) |
| LiDAR | Light detection and ranging | [note 01](01_agile_robots_company.md) |
| LLM | Large language model | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md) |
| LM | Language model | [L11](lecture_L11_advanced_rl.md) |
| LOO | leave-one-out | [note 05](05_data_valuation_curation.md) |
| LoRA | low-rank adaptation | [note 03](03_vla_and_robot_foundation_models.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| LQG | linear-quadratic-Gaussian control | [L13](lecture_L13_optimal_control.md) |
| LQR | Linear-quadratic regulator | [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| LR | learning rate | [note 02](02_interview_questions_harvested.md) |
| lr | Learning rate | [L11](lecture_L11_advanced_rl.md) |
| LSTM | long short-term memory | [note 06](06_simulation_synthetic_data_sim2real.md) |
| LWR | Light-Weight Robot (DLR) | [note 01](01_agile_robots_company.md) |
| MADDPG | Multi-agent DDPG | [L11](lecture_L11_advanced_rl.md) |
| mAP | mean average precision | [note 02](02_interview_questions_harvested.md) |
| MBRL | Model-based RL / model-based reinforcement learning | [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| MC | Monte Carlo | [note 05](05_data_valuation_curation.md) |
| MDP | Markov decision process | [note 03](03_vla_and_robot_foundation_models.md), [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| MFRL | Model-free RL / model-free reinforcement learning | [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| MH | Multi-Human / multi-human (robomimic data from six operators) | [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md) |
| MI | mutual information | [note 05](05_data_valuation_curation.md) |
| MIAC | model identification adaptive control | [L12](lecture_L12_mbrl_intro.md) |
| MJX | MuJoCo XLA | [note 02](02_interview_questions_harvested.md), [L21](lecture_L21_sim2real.md) |
| ML | Machine learning | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 05](05_data_valuation_curation.md) |
| MLE | ML engineer | [note 02](02_interview_questions_harvested.md) |
| MLOps | Machine learning operations | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 07](07_evaluation_deployment_mlops.md) |
| MLP | multilayer perceptron | [note 03](03_vla_and_robot_foundation_models.md), [note 05](05_data_valuation_curation.md), [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| MMRV | mean maximum rank violation | [note 03](03_vla_and_robot_foundation_models.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md) |
| MoU | Memorandum of understanding | [note 01](01_agile_robots_company.md) |
| MPC | model predictive control | [note 06](06_simulation_synthetic_data_sim2real.md), [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| MPM | Material Point Method | [L21](lecture_L21_sim2real.md) |
| MPPI | model predictive path integral | [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| MPSC | multi-producer single-consumer | [note 04](04_data_collection_teleop_egocentric.md) |
| MRAC | model reference adaptive control | [L12](lecture_L12_mbrl_intro.md) |
| MSE | mean squared error | [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L21](lecture_L21_sim2real.md), [hw3](repo_hw3_imitation_learning.md) |
| NASA-TLX | NASA Task Load Index | [note 04](04_data_collection_teleop_egocentric.md) |
| NeurIPS | Conference on Neural Information Processing Systems | [L11](lecture_L11_advanced_rl.md) |
| NMS | non-maximum suppression | [note 02](02_interview_questions_harvested.md) |
| NN | nearest neighbour | [note 02](02_interview_questions_harvested.md) |
| npd | nats per dimension | [note 06](06_simulation_synthetic_data_sim2real.md) |
| NPG | Natural policy gradient | [L11](lecture_L11_advanced_rl.md) |
| NVFP4 | NVIDIA 4-bit floating-point format | [note 07](07_evaluation_deployment_mlops.md) |
| ODE | ordinary differential equation | [note 03](03_vla_and_robot_foundation_models.md), [L12](lecture_L12_mbrl_intro.md) |
| OEE | Overall equipment effectiveness | [note 01](01_agile_robots_company.md) |
| OEM | Original equipment manufacturer | [note 01](01_agile_robots_company.md) |
| OFT | Optimized Fine-Tuning | [note 03](03_vla_and_robot_foundation_models.md) |
| ONNX | Open Neural Network Exchange | [note 07](07_evaluation_deployment_mlops.md) |
| OOD | out-of-distribution | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md) |
| OOM | out of memory | [note 07](07_evaluation_deployment_mlops.md) |
| OTA | over-the-air | [note 05](05_data_valuation_curation.md) |
| OU | Ornstein-Uhlenbeck | [L11](lecture_L11_advanced_rl.md) |
| OXE | Open X-Embodiment | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md) |
| P, PD, PI, PID | proportional, proportional-derivative, proportional-integral, proportional-integral-derivative (control) | [L12](lecture_L12_mbrl_intro.md) |
| P25, P75, P90 | The 25th, 75th and 90th percentile | [note 01](01_agile_robots_company.md) |
| p50, p95, p99 | 50th, 95th and 99th percentile | [note 07](07_evaluation_deployment_mlops.md) |
| PBRF | proximal Bregman response function | [note 05](05_data_valuation_curation.md) |
| PCB | Printed circuit board | [note 01](01_agile_robots_company.md), [L12](lecture_L12_mbrl_intro.md) |
| PD | proportional-derivative | [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| PETS | probabilistic ensembles with trajectory sampling | [L13](lecture_L13_optimal_control.md) |
| PG | Policy gradient | [L11](lecture_L11_advanced_rl.md) |
| PH | Proficient-Human / proficient-human (robomimic data from one operator) | [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md) |
| PI | Physical Intelligence | [note 04](04_data_collection_teleop_egocentric.md) |
| PID | proportional-integral-derivative | [note 02](02_interview_questions_harvested.md), [L21](lecture_L21_sim2real.md) |
| PLC | Programmable logic controller | [note 01](01_agile_robots_company.md), [note 07](07_evaluation_deployment_mlops.md) |
| PMLR | Proceedings of Machine Learning Research | [note 07](07_evaluation_deployment_mlops.md) |
| PMP | Pontryagin maximum principle | [L12](lecture_L12_mbrl_intro.md) |
| PnP | Perspective-n-Point | [note 04](04_data_collection_teleop_egocentric.md) |
| pp | percentage points | [note 05](05_data_valuation_curation.md) |
| PPO | Proximal Policy Optimization | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 06](06_simulation_synthetic_data_sim2real.md), [L11](lecture_L11_advanced_rl.md), [L21](lecture_L21_sim2real.md) |
| PR | pull request | [note 07](07_evaluation_deployment_mlops.md) |
| PSD | positive semidefinite | [L13](lecture_L13_optimal_control.md) |
| PTP | Precision Time Protocol | [note 02](02_interview_questions_harvested.md), [note 04](04_data_collection_teleop_egocentric.md) |
| QA | quality assurance | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| QP | quadratic program | [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| QR-DQN | Quantile regression DQN | [L11](lecture_L11_advanced_rl.md) |
| R&D | Research and development | [note 01](01_agile_robots_company.md) |
| RAG | Retrieval-augmented generation | [note 01](01_agile_robots_company.md) |
| RCE | remote code execution | [note 07](07_evaluation_deployment_mlops.md) |
| RECAP | RL with Experience and Corrections via Advantage-conditioned Policies | [note 03](03_vla_and_robot_foundation_models.md) |
| RGB | Red, green, blue (a colour camera) / red-green-blue | [note 01](01_agile_robots_company.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| RGBD | RGB plus depth / color images plus depth | [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| RK4 | fourth-order Runge-Kutta integration | [L12](lecture_L12_mbrl_intro.md) |
| RL | Reinforcement learning | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| RLDS | Reinforcement Learning Datasets | [note 02](02_interview_questions_harvested.md), [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| RLHF | Reinforcement learning from human feedback | [L11](lecture_L11_advanced_rl.md) |
| RLOO | REINFORCE leave-one-out | [note 03](03_vla_and_robot_foundation_models.md) |
| RLPD | RL with prior data | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md) |
| RMA | Rapid Motor Adaptation | [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L21](lecture_L21_sim2real.md) |
| ROS | Robot Operating System | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 04](04_data_collection_teleop_egocentric.md), [L21](lecture_L21_sim2real.md) |
| RRT | rapidly-exploring random tree | [L13](lecture_L13_optimal_control.md) |
| RS | research scientist | [note 02](02_interview_questions_harvested.md) |
| RSS | Robotics: Science and Systems | [note 03](03_vla_and_robot_foundation_models.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md) |
| RT | Robotics Transformer | [note 03](03_vla_and_robot_foundation_models.md) |
| RTC | Real-Time Chunking | [note 07](07_evaluation_deployment_mlops.md) |
| RTT | round-trip time | [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| S1, S2 | System 1, System 2 | [note 03](03_vla_and_robot_foundation_models.md) |
| SAC | Soft Actor-Critic | [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [L11](lecture_L11_advanced_rl.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| SafeDPA | Safe Deep Policy Adaptation | [L12](lecture_L12_mbrl_intro.md) |
| SCP | sequential convex programming | [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| SDE | stochastic differential equation | [note 03](03_vla_and_robot_foundation_models.md) |
| SDF | signed distance field | [note 06](06_simulation_synthetic_data_sim2real.md) |
| SDG | synthetic data generation | [note 06](06_simulation_synthetic_data_sim2real.md) |
| SDK | Software development kit | [note 01](01_agile_robots_company.md) |
| SE | Societas Europaea (European company); in "SE Asia": South-East Asia | [note 01](01_agile_robots_company.md) |
| SEO | search engine optimisation | [note 02](02_interview_questions_harvested.md) |
| SFT | supervised fine-tuning | [note 03](03_vla_and_robot_foundation_models.md) |
| SGD | stochastic gradient descent | [note 02](02_interview_questions_harvested.md), [note 05](05_data_valuation_curation.md), [L11](lecture_L11_advanced_rl.md) |
| sim | simulation | [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| SIPCOT | State Industries Promotion Corporation of Tamil Nadu | [note 01](01_agile_robots_company.md) |
| SISO | single-input single-output | [L12](lecture_L12_mbrl_intro.md) |
| SLAM | simultaneous localization and mapping | [note 02](02_interview_questions_harvested.md), [note 04](04_data_collection_teleop_egocentric.md) |
| SLO | service level objective | [note 02](02_interview_questions_harvested.md) |
| SOTA | state of the art | [note 03](03_vla_and_robot_foundation_models.md), [note 05](05_data_valuation_curation.md) |
| SPARC | spectral arc length | [note 07](07_evaluation_deployment_mlops.md) |
| SPRT | sequential probability ratio test | [note 07](07_evaluation_deployment_mlops.md) |
| SQP | sequential quadratic programming | [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md) |
| SR | success rate | [note 04](04_data_collection_teleop_egocentric.md), [hw3](repo_hw3_imitation_learning.md) |
| SRCC | sim-to-real correlation coefficient | [note 06](06_simulation_synthetic_data_sim2real.md) |
| SSL | self-supervised learning | [note 05](05_data_valuation_curation.md) |
| STAR | Situation, Task, Action, Result | [note 02](02_interview_questions_harvested.md) |
| std | Standard deviation | [L11](lecture_L11_advanced_rl.md), [hw3](repo_hw3_imitation_learning.md) |
| STL | Signal Temporal Logic | [note 07](07_evaluation_deployment_mlops.md) |
| SVP, VP | Senior vice president, vice president | [note 01](01_agile_robots_company.md) |
| SWE | Software engineer | [note 01](01_agile_robots_company.md) |
| sys-ID | system identification | [L21](lecture_L21_sim2real.md) |
| sysID, system ID | system identification | [note 06](06_simulation_synthetic_data_sim2real.md) |
| TCN | temporal convolutional network | [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| TD | Temporal difference | [L11](lecture_L11_advanced_rl.md) |
| TD3 | Twin Delayed DDPG | [L11](lecture_L11_advanced_rl.md) |
| TD3+BC | TD3 (Twin Delayed Deep Deterministic policy gradient) plus a BC term | [note 02](02_interview_questions_harvested.md) |
| teleop | teleoperation | [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md) |
| TF | TensorFlow | [note 04](04_data_collection_teleop_egocentric.md) |
| TF-IDF | term frequency-inverse document frequency | [note 05](05_data_valuation_curation.md) |
| TFDS | TensorFlow Datasets | [note 04](04_data_collection_teleop_egocentric.md), [note 07](07_evaluation_deployment_mlops.md) |
| TFLOPS | Tera floating-point operations per second | [note 01](01_agile_robots_company.md) |
| TMC | truncated Monte-Carlo | [note 02](02_interview_questions_harvested.md) |
| TO | trajectory optimization | [L13](lecture_L13_optimal_control.md) |
| TPO | Trajectory-wise Preference Optimization | [note 03](03_vla_and_robot_foundation_models.md) |
| TPU | tensor processing unit | [note 05](05_data_valuation_curation.md), [L21](lecture_L21_sim2real.md) |
| TRI | Toyota Research Institute | [note 01](01_agile_robots_company.md), [note 07](07_evaluation_deployment_mlops.md), [L12](lecture_L12_mbrl_intro.md) |
| TRPO | Trust Region Policy Optimization | [L11](lecture_L11_advanced_rl.md) |
| TRT | TensorRT | [note 07](07_evaluation_deployment_mlops.md) |
| TUM | Technical University of Munich | [note 01](01_agile_robots_company.md) |
| TVLQR | time-varying LQR | [L13](lecture_L13_optimal_control.md) |
| UMI | Universal Manipulation Interface | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md) |
| URDF | Unified Robot Description Format | [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| USD | Universal Scene Description | [note 06](06_simulation_synthetic_data_sim2real.md), [L21](lecture_L21_sim2real.md) |
| UTC | Coordinated Universal Time | [note 04](04_data_collection_teleop_egocentric.md) |
| UTD | update-to-data ratio | [note 03](03_vla_and_robot_foundation_models.md) |
| UW | University of Washington | [L12](lecture_L12_mbrl_intro.md) |
| VAE | variational autoencoder | [note 05](05_data_valuation_curation.md) |
| VarAgg | variant aggregation | [note 06](06_simulation_synthetic_data_sim2real.md) |
| VIO | visual-inertial odometry | [L12](lecture_L12_mbrl_intro.md) |
| VisMatch | visual matching | [note 06](06_simulation_synthetic_data_sim2real.md) |
| ViT | Vision Transformer | [note 02](02_interview_questions_harvested.md) |
| VLA | Vision-language-action model / Vision-Language-Action | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md), [L11](lecture_L11_advanced_rl.md), [L12](lecture_L12_mbrl_intro.md), [L13](lecture_L13_optimal_control.md), [L21](lecture_L21_sim2real.md) |
| VLM | Vision-language model | [note 01](01_agile_robots_company.md), [note 02](02_interview_questions_harvested.md), [note 03](03_vla_and_robot_foundation_models.md), [note 04](04_data_collection_teleop_egocentric.md), [note 05](05_data_valuation_curation.md), [note 06](06_simulation_synthetic_data_sim2real.md), [note 07](07_evaluation_deployment_mlops.md) |
| VQ | vector quantization | [note 03](03_vla_and_robot_foundation_models.md) |
| VQ-VAE | vector-quantized variational autoencoder | [note 03](03_vla_and_robot_foundation_models.md) |
| VQA | visual question answering | [note 03](03_vla_and_robot_foundation_models.md), [note 05](05_data_valuation_curation.md) |
| VR | virtual reality | [note 02](02_interview_questions_harvested.md), [note 04](04_data_collection_teleop_egocentric.md), [L21](lecture_L21_sim2real.md) |
| VS | Vendi score | [note 05](05_data_valuation_curation.md) |
| VSOP | Virtual stock option plan | [note 01](01_agile_robots_company.md) |
| WBC | whole-body control | [note 03](03_vla_and_robot_foundation_models.md) |
| WFM | world foundation model | [note 06](06_simulation_synthetic_data_sim2real.md) |
| WSJ | The Wall Street Journal | [note 01](01_agile_robots_company.md) |
| XLA | Accelerated Linear Algebra | [L21](lecture_L21_sim2real.md) |
| YoY | year over year | [note 02](02_interview_questions_harvested.md) |

<!-- index:abbr:end -->
