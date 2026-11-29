# Senior robot learning interviews: harvested questions and loop structures

> **In one sentence.** This note answers how senior robot-learning interview loops run and which questions they ask.
> It gives 105 questions with answer hints, plus the concepts and numbers behind them.

| Item | Value |
|---|---|
| Topic | Real interview questions and loop structures for robot-learning, robotics-ML, embodied-AI, machine learning (ML) engineering and data-engineering roles. Companies: Skild AI, Tesla (Optimus / Autopilot), Figure AI, Physical Intelligence, NVIDIA (GEAR / Isaac), Waymo, Google DeepMind. Also Covariant, Intrinsic, Boston Dynamics / RAI Institute, Agile Robots and general senior ML loops |
| Source | Web research: 30 web searches and 17 pages fetched in full, listed in [section 6](#6-sources-list). A second sweep of 10 searches and 7 fetches is in [section 8](#8-addendum-of-2026-09-10-frequency-sweep-and-question-bank-update). Cross-reference: [07_evaluation_deployment_mlops.md](07_evaluation_deployment_mlops.md) |
| Compiled | Date of research: 2026-09-07. Addendum: 2026-09-10 |
| Read this when | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you look for a harvested question, a loop structure or a number to quote |
| Search words | interview, question bank, loop, system design, deep-dive, rubric, behaviour cloning, DAgger, PPO, VLA, sim-to-real, coreset, Wilson, Skild, Agile Robots |

## At a glance

1. **The senior loop is uniform across companies.** Recruiter screen, phone screen, 4 to 6 onsite rounds, then a debrief. See [section 1](#1-executive-summary) and [section 2.1](#21-loop-structures-senior-level).
2. **Robot-learning companies ask scenario questions, not textbook quizzes.** Skild AI's published prompts are the best public sample.
   See [section 1](#1-executive-summary) and [section 5](#5-harvested-and-derived-interview-questions-with-answer-hints).
3. **The project deep-dive is the deciding round.** NVIDIA weights the project portfolio at 17%. See [section 1](#1-executive-summary).
4. **Senior and staff differ by scope, not by round count.** See [section 2.2](#22-rubric-language).
5. **ML coding is NumPy-first.** Examples: a discounted return in one reverse pass, batch norm in NumPy. See [section 5, category J](#j-python-and-software-engineering).
6. **Data is the interview theme of 2025 to 2026.** Topics: diversity vs volume, failure data, coresets, data poisoning.
   See [section 2.3](#23-domain-numbers-used-in-questions) and [section 5, category E](#e-data-curation-and-valuation).
7. **Interviewers test evaluation rigour explicitly.** 16 successes in 20 trials give a Wilson 95% interval of 58 to 92%. See [section 3.9](#39-evaluation-statistics).
8. **Each question has a marker for its origin.** [H] harvested, [S] from a snippet, [D] derived by us. See [section 5](#5-harvested-and-derived-interview-questions-with-answer-hints).
9. **Agile Robots-specific data is thin and third-party only.** Treat it as unverified anecdotes. See [section 7](#7-uncertainties-and-things-that-could-not-be-verified).

## Big picture

```mermaid
flowchart TD
    A["Sources: prep sites, Glassdoor snippets, papers (sections 2 and 6)"] --> B["Loop structures and rubric language (section 2)"]
    A --> C["105 interview questions, marked H, S or D (section 5)"]
    D["Concepts: what a strong answer must contain (section 3)"] --> C
    E["Domain numbers used in questions (sections 2.3 and 4)"] --> C
    F["Uncertainties: what the note could not verify (section 7)"] -->|"qualifies"| A
    C --> G["Question bank update: tier tags and added questions (section 8)"]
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
  - [2.1 Loop structures, senior level](#21-loop-structures-senior-level)
  - [2.2 Rubric language](#22-rubric-language)
  - [2.3 Domain numbers used in questions](#23-domain-numbers-used-in-questions)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 Behaviour cloning, covariate shift and DAgger](#31-behaviour-cloning-covariate-shift-and-dagger)
  - [3.2 Action chunking and temporal ensembling](#32-action-chunking-and-temporal-ensembling)
  - [3.3 Policy gradient, PPO, GAE](#33-policy-gradient-ppo-gae)
  - [3.4 Off-policy actor-critic (SAC), DQN, deadly triad](#34-off-policy-actor-critic-sac-dqn-deadly-triad)
  - [3.5 Offline RL choices (BC, TD3+BC, IQL, CQL)](#35-offline-rl-choices-bc-td3bc-iql-cql)
  - [3.6 Reward shaping and importance sampling](#36-reward-shaping-and-importance-sampling)
  - [3.7 Domain randomisation, system identification, real-to-sim-to-real](#37-domain-randomisation-system-identification-real-to-sim-to-real)
  - [3.8 Data valuation](#38-data-valuation)
  - [3.9 Evaluation statistics](#39-evaluation-statistics)
  - [3.10 System-design frame for the data-to-model pipeline](#310-system-design-frame-for-the-data-to-model-pipeline)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
- [5. Harvested and derived interview questions with answer hints](#5-harvested-and-derived-interview-questions-with-answer-hints)
  - [A. Imitation learning](#a-imitation-learning)
  - [B. VLA / robot foundation models](#b-vla--robot-foundation-models)
  - [C. Reinforcement learning](#c-reinforcement-learning)
  - [D. Data collection and teleoperation](#d-data-collection-and-teleoperation)
  - [E. Data curation and valuation](#e-data-curation-and-valuation)
  - [F. Simulation and sim-to-real](#f-simulation-and-sim-to-real)
  - [G. Evaluation](#g-evaluation)
  - [H. Deployment and MLOps](#h-deployment-and-mlops)
  - [I. System design](#i-system-design)
  - [J. Python and software engineering](#j-python-and-software-engineering)
  - [K. Behavioural and leadership](#k-behavioural-and-leadership)
  - [L. Cross-team collaboration](#l-cross-team-collaboration)
- [6. Sources list](#6-sources-list)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)
- [8. Addendum of 2026-09-10: frequency sweep and question-bank update](#8-addendum-of-2026-09-10-frequency-sweep-and-question-bank-update)
  - [8.1 Method and purpose](#81-method-and-purpose)
  - [8.2 Findings](#82-findings)
  - [8.3 What changed in the question bank](#83-what-changed-in-the-question-bank)
  - [8.4 Sources of the addendum](#84-sources-of-the-addendum)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| [H] | Harvested verbatim or near-verbatim from the cited source. |
| [S] | From a search snippet of a page that the author could not fetch. |
| [D] | Derived by us from the job description (JD) and course material. |
| "derived" | Not directly quoted from a source. Written by us from the job description plus course material. |
| (snippet), (snippet only) | The page returned HTTP 403/429. The content comes from search-result snippets only. |
| "reported, not read" | The content comes from a search-result snippet, not from the page. See [section 7](#7-uncertainties-and-things-that-could-not-be-verified). |
| unverified | The note did not verify the claim against a primary source. |
| third-party | The facts come from review sites, not from the company. |
| "verified by formula" | The Wilson formula of [section 3.9](#39-evaluation-statistics) gives the same interval. |
| 🔥🔥🔥, 🔥🔥, 🔥 | The tier tags of the question bank. See [section 8.3](#83-what-changed-in-the-question-bank). |
| Q1 to Q105, A to L | The question numbers and the categories of the original note. The short title after each number is ours. It adds no fact. |
| IL Q13, RL Q16, LC11 and similar IDs | The IDs in the question bank files of section 8.3. They are not the Q numbers of section 5. |
| **Question.** | The question of the original, with its marker and its source in brackets. |
| **Hint.** | The answer hint of the original. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Source.** | The page or the snippet that a block comes from. |

The original describes its method:

- The note serves the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
- The author ran 30 web searches with varied phrasing. Several searches included "2025" or "2026".
- The author fetched 17 pages in full.
- Glassdoor, techinterview.net and dataford pages returned HTTP 403/429.
  - Their content comes from search-result snippets only.
  - The note marks this content "(snippet)".
- The note marks everything that is not a direct quote of a source as "derived".
- The date of research is 2026-09-07.
- The evaluation statistics and the deployment numbers are consistent with [note 07](07_evaluation_deployment_mlops.md).
  - Wilson CI for 16/20 successes: 58 to 92%.
  - pi0.5 inference: about 97 ms on a data-center GPU.

| Goal | Read |
|---|---|
| Learn how the interview loop runs | [Section 1](#1-executive-summary), [section 2.1](#21-loop-structures-senior-level), [section 4](#4-numbers-worth-remembering) |
| Learn what the interviewers judge | [Section 2.2](#22-rubric-language), [section 3.10](#310-system-design-frame-for-the-data-to-model-pipeline) |
| Practise questions by topic | [Section 5](#5-harvested-and-derived-interview-questions-with-answer-hints): [A](#a-imitation-learning), [C](#c-reinforcement-learning), [E](#e-data-curation-and-valuation), [G](#g-evaluation), [I](#i-system-design), [K](#k-behavioural-and-leadership) |
| Revise the theory behind the answers | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) to [section 3.10](#310-system-design-frame-for-the-data-to-model-pipeline) |
| Judge how far to trust a fact | [Section 7](#7-uncertainties-and-things-that-could-not-be-verified), [section 6](#6-sources-list) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Interview loop | The sequence of interview rounds for one candidate. | [Section 1](#1-executive-summary) |
| Project deep-dive | A round in which the candidate presents an own project in depth. | [Section 1](#1-executive-summary) |
| Leveling | The decision between senior and staff. Waymo makes it at the end of the loop. | [Section 2.1](#21-loop-structures-senior-level) |
| Rubric | The criteria that interviewers use to judge a candidate. | [Section 2.2](#22-rubric-language) |
| Snippet | The short text that a search engine shows for a page. | [Section 7](#7-uncertainties-and-things-that-could-not-be-verified) |
| Teleoperation | A person drives the robot to record demonstrations. | [Section 2.3](#23-domain-numbers-used-in-questions) |
| Behaviour cloning | Supervised learning on expert state-action pairs. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| Covariate shift | The policy's own errors move it into states that the expert never visited. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| DAgger | Roll out a mix of the expert and the learned policy. The expert relabels the visited states. Retrain. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| Action chunking | Predict several future actions from one observation. Execute some, then replan. | [Section 3.2](#32-action-chunking-and-temporal-ensembling) |
| Temporal ensemble | ACT averages overlapping chunk predictions with exponential weights. | [Section 3.2](#32-action-chunking-and-temporal-ensembling) |
| Clipped objective | The PPO objective that clips the probability ratio. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| Deadly triad | Function approximation, bootstrapping and off-policy data together. | [Section 3.4](#34-off-policy-actor-critic-sac-dqn-deadly-triad) |
| Offline RL | Reinforcement learning from a fixed data set. | [Section 3.5](#35-offline-rl-choices-bc-td3bc-iql-cql) |
| Expectile regression | The regression that IQL uses to fit the value. | [Section 3.5](#35-offline-rl-choices-bc-td3bc-iql-cql) |
| Potential-based shaping | A reward bonus of the form that preserves the optimal policy. | [Section 3.6](#36-reward-shaping-and-importance-sampling) |
| Importance sampling | Estimate an expectation under one distribution with samples from another. | [Section 3.6](#36-reward-shaping-and-importance-sampling) |
| Domain randomisation | Train over randomised simulator parameters. | [Section 3.7](#37-domain-randomisation-system-identification-real-to-sim-to-real) |
| Real-to-sim | Scan objects, calibrate cameras and kinematics, identify contact parameters. Then validate with paired sim/real trials. | [Section 3.7](#37-domain-randomisation-system-identification-real-to-sim-to-real) |
| Leave-one-out value | The change in value when you remove one example from the data set. | [Section 3.8](#38-data-valuation) |
| Data Shapley | The gain from adding one example, weighted over all subsets of the rest of the data set. | [Section 3.8](#38-data-valuation) |
| Influence function | An estimate of how one training example changes the loss on a test example. | [Section 3.8](#38-data-valuation) |
| Coreset | A weighted subset whose gradient or loss approximates the full set. | [Section 3.8](#38-data-valuation) |
| Wilson interval | A confidence interval for a success rate. | [Section 3.9](#39-evaluation-statistics) |
| Failure taxonomy | A list of failure types, so that the success number explains itself. | [Section 3.9](#39-evaluation-statistics) |
| Data poisoning | Corrupted episodes in the training data that give a backdoor. | [Section 2.3](#23-domain-numbers-used-in-questions) |
| Tier tag | A tag for how often interviewers ask a question. | [Section 8.3](#83-what-changed-in-the-question-bank) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`O(\cdot)`$ | The order of growth of a cost. | [Section 1](#1-executive-summary) |
| $`\theta`$ | The policy parameters. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| $`\pi_\theta(a \mid s)`$ | The policy: the probability of action $`a`$ in state $`s`$. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| $`\mathcal{D}`$ | The data set. In section 3.8, $`n`$ is its size. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| $`\epsilon`$ | In section 3.1: the per-step error of BC. In section 3.3: the PPO clip range. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| $`T`$ | The horizon. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| $`\pi^*`$, $`\hat{\pi}_i`$, $`\beta_i`$ | The expert, the learned policy of DAgger iteration $`i`$ and the mixing weight. | [Section 3.1](#31-behaviour-cloning-covariate-shift-and-dagger) |
| $`a_{t:t+k}`$, $`o_t`$, $`h`$ | The predicted action chunk, the observation and the number of executed actions. | [Section 3.2](#32-action-chunking-and-temporal-ensembling) |
| $`w_i`$, $`m`$ | The temporal-ensemble weight and the constant in its exponent. | [Section 3.2](#32-action-chunking-and-temporal-ensembling) |
| $`J`$ | The objective of policy gradient. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`A(s, a)`$, $`A_t`$ | The advantage. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`r_t`$ | In the PPO ratio: the probability ratio. In $`\delta_t`$: the reward at step $`t`$. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`\gamma`$ | The discount factor. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`\lambda`$ | In section 3.3: the GAE parameter. In section 3.5: the TD3+BC weight on $`Q`$. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`\delta_t`$ | The one-step term that GAE sums. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`V`$, $`Q`$ | The state value and the action value. In section 3.8, $`V(\cdot)`$ is the value of a data set. | [Section 3.3](#33-policy-gradient-ppo-gae) |
| $`\alpha`$ | In section 3.4: the SAC entropy weight. In section 3.5: the TD3+BC constant 2.5 and the CQL penalty weight. | [Section 3.4](#34-off-policy-actor-critic-sac-dqn-deadly-triad) |
| $`\mathcal{H}`$ | The entropy. | [Section 3.4](#34-off-policy-actor-critic-sac-dqn-deadly-triad) |
| $`y`$ | The target of the value update. | [Section 3.4](#34-off-policy-actor-critic-sac-dqn-deadly-triad) |
| $`\tau`$ | In section 3.5: the expectile level of IQL. In section 3.7: a trajectory. | [Section 3.5](#35-offline-rl-choices-bc-td3bc-iql-cql) |
| $`u`$, $`\mathbf{1}(\cdot)`$ | The difference $`Q - V`$ and the indicator. | [Section 3.5](#35-offline-rl-choices-bc-td3bc-iql-cql) |
| $`\beta`$ | In section 3.5: the factor in the IQL weight. In section 3.1, $`\beta_i`$ is the DAgger mixing weight. | [Section 3.5](#35-offline-rl-choices-bc-td3bc-iql-cql) |
| $`F`$, $`\Phi`$ | The shaping reward and the potential. | [Section 3.6](#36-reward-shaping-and-importance-sampling) |
| $`p`$, $`q`$ | In section 3.6: two distributions. In section 3.9, $`p`$ is the observed success rate. | [Section 3.6](#36-reward-shaping-and-importance-sampling) |
| $`\xi`$, $`p(\xi)`$ | The randomised parameters and their distribution. | [Section 3.7](#37-domain-randomisation-system-identification-real-to-sim-to-real) |
| $`R`$ | The return. | [Section 3.7](#37-domain-randomisation-system-identification-real-to-sim-to-real) |
| $`\phi_i`$, $`S`$ | The Shapley value of example $`i`$ and a subset of the data set. | [Section 3.8](#38-data-valuation) |
| $`I`$, $`z`$, $`H`$ | The influence, a training example and the training Hessian. | [Section 3.8](#38-data-valuation) |
| $`n`$, $`z`$ | In section 3.9: the number of trials and the constant 1.96 of the 95% interval. | [Section 3.9](#39-evaluation-statistics) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| ACT | Action Chunking with Transformers |
| ADR | automatic domain randomization |
| ANN | approximate nearest neighbour |
| AWR | advantage-weighted regression |
| BC | behaviour cloning |
| BD | Boston Dynamics |
| CI | confidence interval |
| CI/CD | continuous integration and continuous delivery |
| CNN | convolutional neural network |
| CQL | Conservative Q-Learning |
| DAgger | Dataset Aggregation |
| DCT | discrete cosine transform |
| DLR | German Aerospace Center |
| DQN | Deep Q-Network |
| DR | domain randomisation |
| FAANG | Facebook, Amazon, Apple, Netflix, Google |
| FPS | frames per second |
| GAE | Generalized Advantage Estimation |
| GPU | graphics processing unit |
| HER | hindsight experience replay |
| HR | human resources |
| IL | imitation learning |
| INT8 | 8-bit integer |
| IoU | intersection over union |
| IQL | Implicit Q-Learning |
| IS | importance sampling |
| JD | job description |
| KL | Kullback-Leibler |
| LLM | large language model |
| LR | learning rate |
| mAP | mean average precision |
| MJX | MuJoCo XLA |
| ML | machine learning |
| MLE | ML engineer |
| MLOps | machine learning operations |
| NMS | non-maximum suppression |
| NN | nearest neighbour |
| OOD | out-of-distribution |
| OXE | Open X-Embodiment |
| PID | proportional-integral-derivative |
| PPO | Proximal Policy Optimization |
| PTP | Precision Time Protocol |
| QA | quality assurance |
| RL | reinforcement learning |
| RLDS | Reinforcement Learning Datasets |
| RLPD | RL with prior data |
| ROS | Robot Operating System |
| RS | research scientist |
| SAC | Soft Actor-Critic |
| SEO | search engine optimisation |
| SGD | stochastic gradient descent |
| SLAM | simultaneous localization and mapping |
| SLO | service level objective |
| STAR | Situation, Task, Action, Result |
| TD3+BC | TD3 (Twin Delayed Deep Deterministic policy gradient) plus a BC term |
| TMC | truncated Monte-Carlo |
| UMI | Universal Manipulation Interface |
| ViT | Vision Transformer |
| VLA | Vision-Language-Action |
| VLM | Vision-Language Model |
| VR | virtual reality |
| YoY | year over year |

## 1. Executive summary

> **Plain words.** Senior robot-learning interviews follow one pattern. They ask real scenarios, a project deep-dive, and questions on data, evaluation and deployment.

1. **The senior loop is remarkably uniform across companies.** The steps:
   - Recruiter screen (30 min).
   - Technical phone screen (45 to 60 min).
   - 4 to 6 onsite rounds of 45 to 60 min each. The rounds: coding, machine learning (ML) coding, ML system design, project deep-dive, and 1 to 2 behavioural/leadership rounds.
   - Debrief, with the leveling decided at the end.
   - Waymo, NVIDIA, Skild AI, Intrinsic and Covariant all fit this template.
   - Total time: 2 to 8 weeks.
     - Figure: about 2 weeks.
     - Waymo: 4 to 6.
     - Tesla: 4 to 8.
     - DeepMind: 6 to 7.
     - RAI Institute: about 71 days.
2. **Robot-learning companies ask scenario questions, not textbook quizzes.** Skild AI's published prompts are the best public sample:
   - "10,000 h teleop + 100 h real rollouts -> one policy"
   - "BC compounds errors: what does DAgger fix and not fix"
   - "quadruped on ice it never saw in sim"
   - "world model vs policy"
   - "sparse reward before reward shaping"
3. **The project deep-dive is the deciding round.**
   - Skild says it "separates mid candidates and strong ones".
   - NVIDIA weights the project portfolio at 17% and system design at 25%.
   - Boston Dynamics runs a 4-hour onsite around a project presentation plus two live-coding sessions.
4. **Rubric language recurs.** The recurring terms:
   - "ownership": Amazon. NVIDIA: "depth of ownership - having actually driven a research arc end-to-end".
   - "impact": "quantify impact", "high-impact, long-duration projects".
   - "systems thinking" / "scope": "define the problem, not just solve the one handed to you".
   - "trade-offs defended against workload and business constraints".
   - "production readiness".
5. **Senior vs staff differ by scope, not by round count.**
   - Senior: "complete production service". The senior candidate converts vague requirements into service level objectives (SLOs). The senior candidate proposes a safe phased rollout.
   - Staff: "platform, domain or multi-team capability", "challenges the boundary and identifies the highest-leverage problem". The staff candidate plans migration/adoption.
   - This maps directly to the Agile Robots job description (JD): "own how collection ... evaluation fit together", "prioritize engineering investment".
6. **ML coding is NumPy-first.**
   - Waymo: tokenise 3-D trajectories with NumPy and predict the next step. Also batch-norm in NumPy.
   - Tesla: vectorised Conv2D, attention with a backward pass, suffix sums over waypoints.
   - Skild: discounted return in one reverse pass, $`O(n)`$.
   - Coding is "Google-style: one harder question rather than two simpler ones" (Waymo).
7. **Data is the interview theme of 2025 to 2026.** The Label Studio survey of 1,228 Vision-Language-Action (VLA) papers states "data, not architecture, not compute, is the binding constraint". Interviewers ask about:
   - Diversity vs volume. The marginal value of episodes falls after about 500 to 1,000 demos per task.
   - Failure data.
   - Language relabelling.
   - Coresets. A 5% coreset recovers 85 to 90%.
   - Data poisoning. 0.31% corrupted episodes give 98 to 99% backdoor success.
8. **Interviewers test evaluation rigour explicitly.**
   - NVIDIA asks "design an evaluation protocol that doesn't get gamed by your own training-time choices".
   - Pinterest-style question: "accuracy is low, what do you do first".
   - The strong answer cites confidence intervals, blind A/B and failure taxonomies.
9. **Deployment questions come with numbers attached.**
   - "multi-modal policy on Jetson AGX, 10 ms end-to-end at 20 Hz sensor updates"
   - "22 M-parameter ViT at 30 FPS within a 50 ms budget"
   - Strong answers talk TensorRT/INT8 (8-bit integer), asynchronous action chunk execution, watchdogs and canaries.
10. **Agile Robots-specific data is thin and third-party only.**
    - Glassdoor snippets report "straight technical interview, no HR first" and "technical questions about robotics and Python".
    - Glassdoor snippets also report an average of 26 days, difficulty 2.9/5 and 44% positive.
    - Indeed reports about 2 weeks and "easy".
    - Treat these as unverified anecdotes. The simulation should rely on the JD, not on these.

## 2. Key facts with source URLs

> **Plain words.** Each block below holds facts about one company, one rubric or one data set. Each block names its source link.

### 2.1 Loop structures, senior level

> **Plain words.** What the interview looks like at each company, step by step.

#### Skild AI loop

**Tracks.** Robot-learning and infra.

**Steps.**

1. Recruiter screen, 30 min. Topics: "why robotics, why Skild, which track".
2. Technical phone screen, 45 to 60 min.
3. Problem session in a shared doc, 60 min.
4. Coding, 45 to 60 min.
5. Project talk, 45 to 60 min.
6. Design/infra round, 60 min.
7. Team and leadership chats, 30 to 45 min each.

**Taste bar.** "whether the thing works and whether you can say precisely why"

**Source.** [techinterview.org Skild AI guide](https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/)

#### Waymo loop

**Role.** Senior and staff ML.

**Steps.**

1. Recruiter screen.
2. Coding screen, medium to hard.
3. Recruiter prep call.
4. Final loop: 5 to 6 rounds of 45 to 60 min. The rounds:
   - Coding.
   - ML coding.
   - ML system design.
   - Two behavioural rounds.
   - One leadership-focused round.

**Numbers.** The process takes 4 to 6 weeks.

**Leveling.** "loop is the same for senior and staff, leveling decided at the end".
Staff requires "leadership on high-impact, long-duration projects involving cross-team coordination".

**Source.** [Exponent: Waymo interview process](https://www.tryexponent.com/blog/waymo-interview-process) and [Exponent: machine learning interview guide](https://www.tryexponent.com/blog/machine-learning-interview-guide)

#### NVIDIA ML engineer loop

**Steps.**

1. Online assessment, 60 to 90 min.
2. ML depth rounds, 45 to 60 min.
3. Project portfolio deep-dive, 60 min (panel).
4. System design, 45 to 60 min.
5. Values, 45 min.

**Numbers.** The process takes 4 to 6 weeks (up to 10).

**Weights.**

| Round | Weight |
|---|---|
| ML depth | 25% |
| System design | 25% |
| Coding | 17% |
| Portfolio | 17% |
| Behavioural | 17% |

**Source.** [interview101 NVIDIA ML engineer](https://www.interview101.com/interviews/nvidia/machine-learning-engineer)

#### NVIDIA research scientist loop

- 8 rounds, including a research talk.
- Criteria: "depth of ownership", "demo/prototype mindset", "intellectual honesty about limitations".

**Source.** [CleverPrep NVIDIA research scientist](https://www.cleverprep.com/companies/nvidia/research-scientist)

#### Intrinsic loop

**Role.** ML roles.

**Steps.**

1. Screen, 30 to 45 min.
2. Technical, 60 min.
3. ML deep dive, 60 min. Topics: model evaluation, production challenges.
4. System design, 60 min.
5. Research discussion, 45 to 60 min.

**Answer format.** STAR (Situation, Task, Action, Result) answers of 60 to 90 s with metrics.

**Source.** [Scoutify Intrinsic interview](https://scoutify.com/companies/intrinsicrobotics/interview/)

#### Covariant loop

**Steps.**

1. Recruiter call.
2. Director interview.
3. "LC medium tech screen followed by three on site interviews with practice case study and debugging session"

<!-- ste-lint: off -->
**Style.** "really into imitation learning ... ML models are very simple, so domain questions lean towards simple practical solutions"
<!-- ste-lint: on -->

**Source.** [teamblind post on Covariant](https://www.teamblind.com/post/interview-at-covariant-ai-THkQP2O0)

**Glassdoor snippet.**

- System design, 45 min.
- Problem-solving coding, 45 min. Example: "write code for a robot cell with multiple conveyors".

**Source.** [Glassdoor Covariant interview questions](https://www.glassdoor.com/Interview/covariant-ai-Interview-Questions-E2594976.htm)

#### Boston Dynamics loop

**Source.** (snippet) [Glassdoor Boston Dynamics software engineer](https://www.glassdoor.com/Interview/Boston-Dynamics-Software-Engineer-Interview-Questions-EI_IE261553.0,15_KO16,33.htm)

**Steps.**

1. Human resources (HR) screen.
2. Hiring-manager call (behavioural plus light technical).
3. 4-hour onsite with a project presentation and two live-coding interviews.

**Numbers.** Difficulty 3.3/5. Time: 21 days.

#### RAI Institute loop

**Source.** (snippet) [Glassdoor Boston Dynamics AI Institute](https://www.glassdoor.com/Interview/Boston-Dynamics-AI-Institute-Interview-Questions-E8742645.htm)

**Numbers.** Average 71 days. Difficulty 2.25/5.

#### Google DeepMind research engineer loop

**Source.** (snippet) [IGotAnOffer DeepMind research engineer](https://igotanoffer.com/en/advice/google-deepmind-research-engineer-interview)

**Steps.**

1. Recruiter call (research vs applied track).
2. Hiring manager.
3. 2 to 3 skills calls with peers.
4. Behavioural round with a people partner.

**Content.** Presentation plus "textbook-like quizzes". Topics: random variable, float storage, encapsulation, linked lists.

**Numbers.** The process takes 6 to 7 weeks.

#### Tesla loop

**Source.** (snippet) [Final Round AI Tesla interview process](https://www.finalroundai.com/blog/tesla-interview-process)

**Numbers.** 5 to 6 rounds over 4 to 8 weeks. Glassdoor difficulty 3.9/5.

#### Figure AI loop

**Source.** (snippet) [Glassdoor Figure AI robotic engineer](https://www.glassdoor.com/Interview/Figure-AI-Robotic-Engineer-Interview-Questions-EI_IE9642582.0,9_KO10,26.htm)

| Fact | Value |
|---|---|
| Time | About 2 weeks |
| Feedback | "feedback given immediately" |
| Interviewers | Staff engineers from "Never Fall" and integration teams |
| Topics | Actuators/motors (uncalibrated motor swap), sim-to-real, ACT (Action Chunking with Transformers), real-time control loops |
| Difficulty | 4/5 |

#### Agile Robots (Germany) loop

**Source.** (snippet, third-party) [Glassdoor Agile Robots Germany](https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm)

- Style: "straight technical interview", "technical questions about robotics and python", background vs position.
- 9 reported interviews. Time: 26 days.
- Difficulty 2.9/5. Positive: 44.4%.

**Indeed.** 3 reviews, "easy", about 2 weeks.

**Source.** [Indeed Agile Robots interviews](https://de.indeed.com/cmp/Agile-Robots-Se/interviews)

### 2.2 Rubric language

> **Plain words.** The words that interviewers use to judge senior and staff candidates.

#### System-design rubric by level

- Five stable system-design dimensions:
  - Problem framing.
  - Architecture coherence.
  - Depth and trade-offs.
  - Production readiness.
  - "ownership through communication".
- Senior:
  - "converts vague requirements into workloads and SLOs"
  - "defines degradation, recovery, observability, and operational ownership"
  - "proposes a safe phased rollout"
- Staff:
  - "challenges the boundary and identifies the highest-leverage problem"
  - "balances technical, product, organizational, and multi-year costs"
  - "plans migration, adoption, ownership, and evolution"

**Source.** [PracHub system design rubric by level](https://prachub.com/resources/system-design-interview-rubric-by-level-mid-level-vs-senior-vs-staff)

#### Staff interview language

- "define the problem, not just solve the one handed to them"
- "navigate ambiguity and drive alignment"
- "quantify impact"
- "turn complexity into a direction other people can follow"

**Source.** [IGotAnOffer staff software engineer interview](https://igotanoffer.com/en/advice/staff-software-engineer-interview)

#### Amazon rubric

- "Ownership" and "Deliver Results" dominate engineering loops.
- The bar rises at L6+: "broader scope of impact", "company-wide thinking".

**Source.** [Exponent Amazon leadership principles interview](https://www.tryexponent.com/blog/amazon-leadership-principles-interview)

#### ML system design rubric

- "structured reasoning and clear tradeoffs rather than one correct architecture"
- A strong candidate "scopes the problem, starts simple, justifies each choice against latency, cost, and data constraints".
- 6 steps of about 8 min in 45 to 55 min.

**Source.** [Exponent ML system design interview guide](https://www.tryexponent.com/blog/machine-learning-system-design-interview-guide)

#### Five separate exams

<!-- ste-lint: off -->
"Treat the loop as five separate exams, not one ... 'I'd use a transformer here' is a great answer in the breadth round and a red flag in the system-design round".
<!-- ste-lint: on -->

**Source.** [grokkingml ML interview formats](https://grokkingml.com/ml-interview-formats.html)

### 2.3 Domain numbers used in questions

> **Plain words.** Figures from papers and guides that interview questions use.

#### pi0 data

- About 10,000 h of robot data.
- 7 robot configurations.
- 68 tasks.
- 903 M timesteps, of which 9.1% are open-source (Open X-Embodiment, OXE).
- Pre-training, then post-training on curated data.

**Source.** [pi0 paper](https://www.pi.website/download/pi0.pdf). Numbers via [phospho: understanding pi0](https://blog.phospho.ai/understanding-p0-by-physical-intelligence-a-vision-language-action-flow-model-for-general-robot-control/).

#### Teleoperation throughput, hardware and datasets

**Throughput.**

| Interface | Episodes per hour |
|---|---|
| ALOHA 2 | 10 to 30 |
| UMI (Universal Manipulation Interface) | 20 to 60 |
| VR (virtual reality) rigs | 10 to 25 |
| Exoskeletons | 5 to 15 |

**Hardware.**

| Item | Cost |
|---|---|
| ALOHA 2 | About USD 15 to 20k |
| UMI rig | About USD 500 |
| Quest 3 rig | About USD 500 |
| Vision Pro rig | About USD 3.5k |

**Datasets.**

| Dataset | Size |
|---|---|
| OXE | About 1M+ episodes, 22+ robot types |
| DROID | About 76k |
| BridgeData V2 | About 60k |
| RH20T | About 110k |

<!-- ste-lint: off -->
**Quote.** "Marginal value of additional episodes declines sharply once a dataset covers a task at roughly 500-1,000 demonstrations, while the marginal value of new task types remains high."
<!-- ste-lint: on -->

**Source.** [evsint embodied AI data collection](https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/)

#### VLA data survey

- 1,228 papers (Feb 2023 to Jun 2026).
- LIBERO appears in more than 300 papers.
- LIBERO-PRO scores drop "from ~95 % to below 30 %" under perturbation.
- A 5% coreset recovers 85 to 90%.
- 0.31% corrupted episodes give 98 to 99% backdoor success.
- Instruction augmentation moved one task from 0% to 90%.

**Source.** [Label Studio VLA robot data problem](https://labelstud.io/blog/vla-robot-data-problem/)

#### Skild AI funding and Dyna Robotics claims

- Skild AI reported a USD 1.4B round (Jan 2026) at a USD 14B valuation (as stated by techinterview.org; unverified here).
- Dyna Robotics DYNA-2: reported pre-training on more than 1,000,000 h of egocentric human video, with no robot data. (snippet; unverified)

## 3. Concepts explained

> **Plain words.** Each concept below lists what a strong answer must contain.

### 3.1 Behaviour cloning, covariate shift and DAgger

> **Plain words.** Copy the expert. The copy drifts into places that the expert never showed. The expert then relabels those places.

**Idea.** Behaviour cloning (BC) minimises the supervised loss on expert state-action pairs. For example:

```math
\min_\theta \mathbb{E}_{(s,a) \sim \mathcal{D}}\left[ -\log \pi_\theta(a \mid s) \right]
```

For continuous actions, an L2 or L1 loss also works.

**Problem.** Covariate shift:

- At test time the policy's own small errors move it into states that the expert never visited.
- The per-step error $`\epsilon`$ then compounds.
- Ross & Bagnell (2010) bound the cost of BC by $`O(\epsilon T^2)`$ over the horizon $`T`$.
- An interactive method achieves $`O(\epsilon T)`$.

**Steps of DAgger.** Dataset Aggregation (DAgger) works as follows:

1. Roll out the mixture $`\pi_i`$ of the expert $`\pi^*`$ and the learned policy $`\hat{\pi}_i`$. The formula is below the list.
2. Ask the expert to relabel the visited states.
3. Aggregate the data: $`\mathcal{D} \leftarrow \mathcal{D} \cup \{(s, \pi^*(s))\}`$.
4. Retrain.

```math
\pi_i = \beta_i \pi^* + (1 - \beta_i) \hat{\pi}_i
```

**What DAgger fixes.** The state-distribution mismatch.

**Limit.** What DAgger does not fix:

- A sub-optimal or inconsistent expert.
- Multimodal demonstrations.
- The cost of an on-call expert.
- It can be unsafe to roll out a bad policy on hardware.

### 3.2 Action chunking and temporal ensembling

> **Plain words.** Plan a few steps ahead. Run the first few steps. Then plan again.

**Steps.**

1. Predict the chunk $`a_{t:t+k}`$ from the observation $`o_t`$.
2. Execute the first $`h \le k`$ actions.
3. Replan.

**Why it matters.**

- Fewer decisions per episode shrink the effective horizon. This means less compounding.
- Chunking handles non-Markovian pauses in human demos.

**Temporal ensemble.** ACT averages overlapping predictions with these weights:

```math
w_i = \exp(-m i)
```

Here $`w_0`$ is the weight of the oldest prediction.

**Limit.** The trade-off: reactivity and jerk at chunk boundaries.
Real-time variants execute chunks asynchronously. This hides the inference latency.

### 3.3 Policy gradient, PPO, GAE

> **Plain words.** Make good actions more likely. Do not change the policy too far in one update.

**Rule.** Policy gradient:

```math
\nabla J = \mathbb{E}\left[ \nabla \log \pi_\theta(a \mid s)\, A(s, a) \right]
```

**Rule.** Proximal Policy Optimization (PPO) uses a clipped objective with the ratio $`r_t`$:

```math
\begin{aligned}
r_t &= \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}
\\ L^{\text{CLIP}} &= \mathbb{E}_t\left[ \min\left( r_t A_t,\ \operatorname{clip}(r_t, 1 - \epsilon, 1 + \epsilon)\, A_t \right) \right]
\end{aligned}
```

**Numbers.** $`\epsilon`$ is typically 0.1 to 0.2.

**Rule.** Generalized Advantage Estimation (GAE):

```math
\begin{aligned}
A_t &= \sum_{l \ge 0} (\gamma \lambda)^l \delta_{t+l}
\\ \delta_t &= r_t + \gamma V(s_{t+1}) - V(s_t)
\end{aligned}
```

The parameter $`\lambda`$ trades bias (low) for variance (high).

| Symbol | Meaning |
|---|---|
| $`r_t`$ in the ratio | The probability ratio of the new and the old policy |
| $`r_t`$ in $`\delta_t`$ | The reward at step $`t`$ |

### 3.4 Off-policy actor-critic (SAC), DQN, deadly triad

> **Plain words.** Reuse old data to learn, and keep the policy random enough to explore. Learning from old data can become unstable.

**Rule.** Soft Actor-Critic (SAC) maximises reward plus an entropy bonus:

```math
\sum_t \mathbb{E}\left[ r(s_t, a_t) + \alpha\, \mathcal{H}(\pi(\cdot \mid s_t)) \right]
```

The soft value and the target:

```math
\begin{aligned}
V(s) &= \mathbb{E}_{a \sim \pi}\left[ Q(s, a) - \alpha \log \pi(a \mid s) \right]
\\ y &= r + \gamma V(s')
\end{aligned}
```

SAC tunes $`\alpha`$ automatically toward a target entropy.

**Rule.** Deep Q-Network (DQN) target. DQN uses a replay buffer and a slowly updated target network:

```math
y = r + \gamma \max_{a'} Q_{\text{target}}(s', a')
```

**Idea.** The deadly triad is the combination of three parts:

- Function approximation.
- Bootstrapping.
- Off-policy data.

**Mitigations.** The mitigations of the deadly triad:

- Target networks.
- Replay.
- Clipped double-Q.
- Gradient clipping.
- Smaller step sizes.

### 3.5 Offline RL choices (BC, TD3+BC, IQL, CQL)

> **Plain words.** Offline reinforcement learning (RL) learns from a fixed data set. The learner must not trust Q-values for actions that the data never shows.

**Problem.** The max over actions in the Bellman backup exploits Q errors on out-of-distribution (OOD) actions.

**TD3+BC.**

```math
\begin{aligned}
\pi &= \arg\max \mathbb{E}\left[ \lambda\, Q(s, \pi(s)) - (\pi(s) - a)^2 \right]
\\ \lambda &= \alpha / \operatorname{mean} \lvert Q \rvert
\end{aligned}
```

The value is $`\alpha = 2.5`$.

**IQL.** Implicit Q-Learning (IQL) fits $`V`$ by expectile regression:

```math
L = \mathbb{E}\left[ \lvert \tau - \mathbf{1}(u \lt 0) \rvert\, u^2 \right], \qquad u = Q - V
```

The expectile level is $`\tau \approx 0.7`$ to $`0.9`$.
Then IQL trains advantage-weighted BC with this weight:

```math
\exp\left( \beta (Q - V) \right)
```

IQL never queries unseen actions.

**CQL.** Conservative Q-Learning (CQL) adds a penalty. The penalty pushes down Q on non-dataset actions:

```math
\alpha\, \mathbb{E}_s\left[ \log \sum_a \exp Q(s, a) - \mathbb{E}_{a \sim \mathcal{D}}[Q(s, a)] \right]
```

**Use it when.** Two practical cases:

- Partial observability calls for history or frame stacking.
- A changed controller means action re-labelling or per-controller normalisation. Do this before any offline RL.

### 3.6 Reward shaping and importance sampling

> **Plain words.** A bonus reward can guide learning. Only one kind of bonus is safe. Reweighting samples fixes a mismatch, but can blow up.

**Rule.** Potential-based shaping preserves the optimal policy (Ng et al. 1999):

```math
F(s, s') = \gamma \Phi(s') - \Phi(s)
```

**Limit.** Any other shaping can change the optimum.

**Rule.** Importance sampling (IS):

```math
\mathbb{E}_p[f] = \mathbb{E}_q\left[ f(x) \frac{p(x)}{q(x)} \right]
```

**Limit.** The variance explodes when $`p/q`$ is heavy-tailed.
Hence the fixes: weighted or per-decision IS, and clipping. This is exactly why PPO clips.

### 3.7 Domain randomisation, system identification, real-to-sim-to-real

> **Plain words.** Train in many slightly wrong simulators, so that the real world looks like one more variant.

**Rule.** Domain randomisation (DR) trains over randomised parameters $`\xi`$:

```math
\max_\theta \mathbb{E}_{\xi \sim p(\xi)} \mathbb{E}_\tau[R]
```

The parameters $`\xi`$ are friction, mass, motor gains, latency, textures and lighting.

- Adaptive DR widens the ranges as competence grows.
- Real rollouts close the loop by fitting $`p(\xi)`$.

**Limit.** Sim breaks first where it models contact and actuation worst:

- Friction cones.
- Compliance.
- Delays.
- Sensor noise.

**Steps.** Real-to-sim:

1. Scan objects.
2. Calibrate cameras and kinematics.
3. Identify contact parameters.
4. Validate with paired sim/real trials (SIMPLER-style ranking agreement). Do this before trusting sim as an evaluator.

### 3.8 Data valuation

> **Plain words.** Ask how much each training example is worth. Remove it, or weigh it, and see what changes.

**Rule.** Leave-one-out value of example $`i`$:

```math
V(\mathcal{D}) - V(\mathcal{D} \setminus \{i\})
```

**Rule.** Data Shapley:

```math
\phi_i = \sum_{S \subset \mathcal{D} \setminus \{i\}} \frac{\lvert S \rvert!\, (n - \lvert S \rvert - 1)!}{n!} \left[ V(S \cup \{i\}) - V(S) \right]
```

The exact value is exponential. Use Monte-Carlo/TMC (truncated Monte-Carlo).

**Rule.** Influence function (Koh & Liang 2017), with $`H`$ the training Hessian:

```math
I(z, z_{\text{test}}) = -\nabla L(z_{\text{test}})^\top H^{-1} \nabla L(z)
```

Approximate it with LiSSA, Arnoldi or EK-FAC.

**Coresets.** Pick a weighted subset whose gradient or loss approximates the full set. Methods:

- k-center greedy.
- Submodular facility location.
- Gradient matching.

**Cheap proxies that interviewers accept:**

- Embedding-space coverage and nearest-neighbour redundancy.
- Per-task counts.
- Success/failure labels.
- Operator-quality scores.
- Ablations by removing slices.

### 3.9 Evaluation statistics

> **Plain words.** A success rate from few trials is uncertain. Give an interval, not a single number.

**Idea.** The success rate is a Bernoulli estimate.

**Rule.** Wilson 95% interval, with $`z = 1.96`$:

```math
\frac{ p + \dfrac{z^2}{2n} \pm z \sqrt{ \dfrac{p(1-p)}{n} + \dfrac{z^2}{4n^2} } }{ 1 + \dfrac{z^2}{n} }
```

**Numbers.**

| Result | Wilson 95% interval |
|---|---|
| 16/20 | 58 to 92% |
| 40/50 | 67 to 89% |

This matches [note 07](07_evaluation_deployment_mlops.md).

**Steps.** To compare policies:

1. Use paired, blind, randomised-order trials on matched initial conditions.
2. Use Beta posteriors or sequential tests.
3. Keep a failure taxonomy, so that the number explains itself.

### 3.10 System-design frame for the data-to-model pipeline

> **Plain words.** Walk through the pipeline from the problem to the fleet, and say where it breaks.

**Steps.** The frame, from first stage to last:

| Step | Stage | Content |
|---|---|---|
| 1 | Frame the problem | Task family, success metric, latency/safety constraints |
| 2 | Data sources | Teleop, autonomous rollouts, scripted, human video, sim |
| 3 | Ingestion and schema | Episode store, versioned, time-synchronised |
| 4 | Curation/valuation | |
| 5 | Training | Pre-train / post-train |
| 6 | Evaluation | Sim gate, hardware gate with confidence intervals (CIs) |
| 7 | Deployment | Export, edge runtime, canary, monitoring, rollback |
| 8 | Feedback | Fleet data back to collection |

**Why it matters.** A senior answer names three things:

- The bottleneck stage.
- The SLOs.
- What breaks downstream when an upstream decision changes.

## 4. Numbers worth remembering

> **Plain words.** The figures to know by heart. Each row names where the figure comes from.

| Quantity | Value | Source |
|---|---|---|
| Durations: recruiter screen / technical rounds / design round | 30 / 45 to 60 / 60 min | Skild, Waymo, NVIDIA guides |
| Typical onsite loop | 4 to 6 rounds, 45 to 60 min each | Waymo (Exponent), grokkingml |
| Time-to-offer: Figure / Waymo / Tesla / DeepMind / RAI Institute | 2 wk / 4 to 6 wk / 4 to 8 wk / 6 to 7 wk / 71 d | Glassdoor snippets, Exponent, IGotAnOffer |
| Agile Robots reported hiring time, difficulty, positive share (third-party) | 26 days, 2.9/5, 44.4% | Glassdoor snippet |
| NVIDIA ML engineer (MLE) weights: ML depth / system design / coding / portfolio / behavioural | 25/25/17/17/17% | interview101 |
| ML system design steps within 45 to 55 min | 8 x about 8 min | Exponent |
| Recommended STAR answer length with a metric | 60 to 90 s | scoutify (Intrinsic) |
| BC vs DAgger cost bounds | $`O(\epsilon T^2)`$ vs $`O(\epsilon T)`$ | Ross & Bagnell 2010/2011 |
| PPO clip range | $`\epsilon = 0.1`$ to $`0.2`$ | index.dev, standard |
| TD3+BC weight | $`\alpha = 2.5`$ | Fujimoto & Gu 2021 |
| pi0 pre-training data | About 10,000 h, 7 configs, 68 tasks, 903 M steps, 9.1% OXE | pi0 paper via phospho |
| Teleop throughput by interface | 10 to 60 episodes/h | evsint guide |
| Knee of the per-task data curve | 500 to 1,000 demos/task | evsint guide |
| Data distillation result cited in VLA survey | 5% coreset: 85 to 90% | Label Studio |
| Poisoning fraction and backdoor success | 0.31%: 98 to 99% | Label Studio |
| LIBERO to LIBERO-PRO under perturbation | From about 95% to less than 30% | Label Studio (note 07 cites 0% in a stricter variant) |
| Size and growth of VLA literature | 1,228 papers, 5x year over year (YoY) | Label Studio |
| Wilson 95% confidence interval (CI) for 80% success at $`n = 20`$ | 16/20: 58 to 92% | note 07, verified by formula |
| NVIDIA deployment prompts | 10 ms at 20 Hz; 22 M ViT at 30 FPS in 50 ms | interview101 |
| pi0.5 inference on data-center GPU | About 97 ms | note 07 |

## 5. Harvested and derived interview questions with answer hints

> **Plain words.** Each question carries a marker. The marker tells you where the question comes from. The hint lists what a strong answer holds.

| Marker | Meaning |
|---|---|
| [H] | Harvested verbatim or near-verbatim from the cited source |
| [S] | From a search snippet of a page that we could not fetch |
| [D] | Derived by us from the JD and course material |

### A. Imitation learning

#### Q1. Why behaviour cloning compounds errors and what DAgger fixes

**Question.** [H] "Behavior cloning compounds errors at test time. Explain why, and explain what DAgger actually fixes and what it doesn't." (Skild)

**Hint.**

- Covariate shift.
- $`T^2`$ vs $`T`$ bounds.
- Needs an interactive expert.
- Does not fix multimodality or expert quality.
- Unsafe rollouts on hardware.

#### Q2. Combining teleoperation data and real rollouts

**Question.** [H] "You have 10,000 hours of teleoperation data and 100 hours of real robot rollouts. How do you combine them to train one policy?" (Skild)

**Hint.**

- Pre-train on teleop.
- Post-train on rollouts, with success filtering or advantage weighting (IQL/AWR, advantage-weighted regression).
- Reweight the mixture.
- Check action-space and controller consistency.
- Hold out real-rollout episodes for evaluation.

#### Q3. Action chunking and why it helps

**Question.** [S] Explain Action Chunking Transformers and why chunking helps. (Figure AI snippet)

**Hint.**

- Horizon reduction.
- Non-Markovian demos.
- Temporal ensembling.
- Reactivity trade-off.

#### Q4. Diffusion policy, ACT and flow-matching heads

**Question.** [D] Diffusion policy vs ACT vs flow-matching heads: when would you pick each?

**Hint.**

- Multimodal action distributions.
- Inference steps vs latency (pi0 uses 10 flow steps).
- Training stability.

#### Q5. Brake light and causal confusion

**Question.** [D] A demonstrator's brake light predicts braking better than the road does. How do you stop the policy from learning that? (from "Causal Confusion in Imitation Learning")

**Hint.**

- History dropout.
- Causal masking.
- Interventional data.
- DAgger.

#### Q6. Demonstrations per task before more is wasteful

**Question.** [D] How many demonstrations per task do you need before collecting more is wasteful?

**Hint.**

- 500 to 1,000 knee.
- Diversity of tasks/scenes beats volume.
- Measure with learning curves.

#### Q7. Failed teleop episodes

**Question.** [D] Should failed teleop episodes be discarded?

**Hint.**

- No.
- Recovery segments.
- Failure-aware labels.
- Retry-supervised value learning.
- Filtered BC.
- Keep them versioned with a quality label.

#### Q8. Goal-conditioned multitask imitation learning

**Question.** [D] Goal-conditioned multitask imitation learning (IL) (hw3), with these points:

- Language vs goal-image conditioning.
- Negative transfer.
- Per-task sampling weights.
- How to detect that language is ignored.

#### Q9. Operator style and mode dithering

**Question.** [D] Operators differ in style; the policy dithers between modes. Fix?

**Hint.**

- Generative heads.
- Operator-ID conditioning.
- Filtering by quality score.
- Larger chunks.

#### Q10. RGB, depth and point clouds for precision assembly

**Question.** [D] RGB vs depth vs point cloud observations for precision assembly.

**Hint.**

- Point clouds help geometry generalisation.
- RGB helps texture/semantic cues.
- Calibration burden.
- Cite ablations.

### B. VLA / robot foundation models

#### Q11. The recipe of pi0

**Question.** [D] Walk through pi0's recipe and what each piece buys.

**Hint.**

- Vision-Language Model (VLM) backbone plus action expert.
- Flow matching.
- 50 Hz chunks.
- About 10k h, 7 configs, 68 tasks.
- Pre-train, then post-train.

#### Q12. Pre-training vs post-training data

**Question.** [D] Pre-training vs post-training data: what should differ?

**Hint.**

- Breadth/diversity vs curated high-quality fluent demos.
- Mixture weights.
- Avoid over-fitting to the post-training slice.

#### Q13. Cross-embodiment training

**Question.** [D] Cross-embodiment training with different action dimensions and control rates.

**Hint.**

- Pad to the maximum dimension.
- Per-embodiment normalisation and tokens.
- Resample to a common rate.

#### Q14. Why VLAs ignore language

**Question.** [H] "Why do VLAs ignore language and how would you test it?" (Label Studio finding)

**Hint.**

- Corrupt the instruction and watch the outputs.
- Relabel trajectories with diverse language (cheap fix).

#### Q15. Discrete action tokens vs continuous heads

**Question.** [D] Discrete action tokens vs continuous heads: trade-offs.

**Hint.**

- 256-bin discretisation is lossy and slow.
- DCT-style (discrete cosine transform) compression.
- Continuous heads need a generative objective.

#### Q16. World model instead of a policy

**Question.** [H] "When would you learn a world model instead of a policy directly, and what does that buy you?" (Skild)

**Hint.**

- Planning.
- Evaluation in imagination.
- Reuse of action-free video.
- Cost: model bias.

#### Q17. Force-torque modality for a pre-trained VLA

**Question.** [D] Adding a force-torque modality to a pre-trained VLA for insertion tasks.

**Hint.**

- New encoder and tokens.
- Aligned logging.
- Curriculum from vision-only.
- Guard against modality collapse.

#### Q18. Why not to trust LIBERO scores

**Question.** [D] LIBERO scores are 95%; why do you not trust them?

**Hint.**

- LIBERO-PRO perturbations collapse the scores.
- Memorisation.
- Need held-out layouts, objects, instructions.

#### Q19. In-context learning from one video

**Question.** [D] In-context learning from one video (Skild S1 / DYNA-2 claims): what would you verify before betting a roadmap on it?

**Hint.**

- Reported, not verified.
- Check retrieval vs weights.
- Check failure modes.
- Check latency.
- Check evaluation independence.

### C. Reinforcement learning

#### Q20. PPO clipped objective

**Question.** [H] "Explain PPO's clipped objective and why it is needed." (index.dev)

**Hint.**

- Ratio, clip, min.
- It prevents destructive updates.
- Pair it with GAE.

#### Q21. On-policy vs off-policy, SAC vs PPO

**Question.** [H] On-policy vs off-policy; SAC vs PPO for a real robot. (index.dev)

**Hint.**

- Sample efficiency vs stability.
- SAC's entropy term.
- PPO with thousands of GPU sim envs.

#### Q22. Deadly triad and its mitigations

**Question.** [H] "What is the deadly triad and how do you mitigate it?" (index.dev)

#### Q23. Offline grasp policy for Optimus

**Question.** [S] Offline grasp policy for Optimus from logs with partial observability and a changed controller.
Choices: BC, IQL, CQL or TD3+BC.
Which constraint blocks out-of-distribution (OOD) exploitation? (InterviewSense/Tesla snippet)

**Hint.**

- See [section 3.5](#35-offline-rl-choices-bc-td3bc-iql-cql).
- History encoding.
- Action relabelling first.

#### Q24. Sparse reward before reward shaping

**Question.** [H] "Your reward is sparse and the robot never stumbles into success. Walk me through your options before you reach for reward shaping." (Skild)

**Hint.**

- Demos plus RL (RLPD, RL with prior data).
- HER (hindsight experience replay).
- Curriculum and resets.
- Exploration bonuses.
- Sub-goal decomposition.
- Then potential-based shaping.

#### Q25. Reward for speed limits

**Question.** [H] "Design an RL reward for speed limits." (Tesla/PracHub)

**Hint.**

- Potential-based shaping.
- Constraint as cost with a Lagrangian.
- Avoid reward hacking.

#### Q26. Importance sampling estimators

**Question.** [H] "Explain and derive importance sampling estimators." (Tesla/PracHub)

**Hint.**

- See [section 3.6](#36-reward-shaping-and-importance-sampling).

#### Q27. GAE lambda on a contact-rich task

**Question.** [D] GAE $`\lambda`$: bias-variance and how you would tune it on a contact-rich task.

#### Q28. Collapse of RL fine-tuning of an IL policy

**Question.** [D] RL fine-tuning of an IL policy collapses in the first 1,000 steps. Why and what do you change?

**Hint.**

- Critic warm-up.
- KL/BC regulariser (KL: Kullback-Leibler).
- 50/50 offline-online sampling.
- Small learning rate (LR).

#### Q29. When model-based RL pays off

**Question.** [D] When is model-based RL worth it (L12, [lecture L12 digest](lecture_L12_mbrl_intro.md))?

**Hint.**

- Sample cost dominates.
- Planning needed.
- Model bias and horizon.

### D. Data collection and teleoperation

#### Q30. Teleop data-collection system for 50 robots

**Question.** [D] Design a teleop data-collection system for 50 robots at 10 to 60 episodes/h each.

**Hint.**

- Interface choice.
- Time sync.
- Quality assurance (QA) at episode level.
- Storage schema.
- Throughput dashboard.

#### Q31. Leader-follower arms, VR tracking and handheld UMI

**Question.** [D] Leader-follower arms vs VR hand tracking vs handheld UMI for force-sensitive assembly.

**Hint.**

- Latency.
- Haptic feedback.
- Kinematic mismatch.
- Cost (USD 500 to USD 20k).
- Operator fatigue.

#### Q32. Egocentric human video and no robot data

**Question.** [D] A million hours of egocentric human video and zero robot data: what can you train?

**Hint.**

- Visual/world-model pre-training.
- Hand-to-gripper retargeting.
- Then small robot post-training.

#### Q33. A 40 ms drift between cameras and joint states

**Question.** [D] Cameras and joint states drift by 40 ms: what breaks and how do you fix it?

**Hint.**

- Chunk alignment.
- Hardware timestamps.
- PTP (Precision Time Protocol).
- Per-episode sync checks.

#### Q34. Episode-level quality feedback to operators

**Question.** [H] Episode-level quality feedback to operators during collection (arXiv 2605.26349).

**Hint.**

- Online metrics (smoothness, pauses, success).
- Immediate feedback loops.

#### Q35. Storage format for episodes

**Question.** [D] Storage format for episodes (zarr chunking as in hw3, RLDS/LeRobot): chunk size, compression, random access for training, versioning.

#### Q36. Diversified collection protocol

**Question.** [H] "Diversified collection protocol was the single most important factor for generalization." What do you vary? (survey snippet)

**Hint.**

- Lighting.
- Backgrounds.
- Distractors.
- Object instances.
- Initial poses.
- Operators.

#### Q37. Scripted policies and autonomous rollouts

**Question.** [D] Bootstrapping with scripted policies and autonomous rollouts: how to keep data quality up.

#### Q38. Controller firmware changes mid-project

**Question.** [D] Controller firmware changes mid-project: how does the schema and the dataset survive?

### E. Data curation and valuation

#### Q39. Metrics for diversity, coverage, redundancy and relevance

**Question.** [D] Define metrics for diversity, coverage, redundancy and task relevance for a robot dataset (JD).

**Hint.**

- Embedding coverage.
- Nearest-neighbour (NN) redundancy.
- Per-task/per-scene counts.
- Relevance via validation-loss influence.

#### Q40. Selecting a coreset

**Question.** [H] A 5% coreset recovers 85 to 90% of performance: how would you select it? (Label Studio)

**Hint.**

- k-center greedy.
- Submodular selection.
- Gradient matching.
- Validate by retraining.

#### Q41. Influence functions

**Question.** [D] Influence functions: formula, cost, approximations, and where they mislead.

#### Q42. Data Shapley, leave-one-out or influence

**Question.** [D] Data Shapley vs leave-one-out vs influence: pick one for a 100k-episode dataset.

#### Q43. Active learning for next week

**Question.** [D] Active learning: which 500 episodes do you collect next week?

**Hint.**

- Uncertainty/disagreement on rollouts.
- Coverage gaps.
- Failure clusters.

#### Q44. Near-duplicate demonstrations

**Question.** [D] Near-duplicate demos inflate metrics: detection and policy.

#### Q45. Weighting in-house and open-source data

**Question.** [D] Weighting in-house vs open-source data (pi0: 9.1% OXE): how to set and test weights.

#### Q46. Verifying provenance against poisoning

**Question.** [H] 0.31% corrupted episodes give a 98 to 99% backdoor: how do you verify provenance? (Label Studio)

**Hint.**

- Signed episodes.
- Operator IDs.
- Anomaly detection.
- Slice-wise evaluation.

#### Q47. Criteria for forgetting outdated data

**Question.** [H] "How do you determine criteria for forgetting outdated data, updating models, evaluating performance?" (Waymo ML coding)

**Hint.**

- Staleness vs value.
- Hardware-version tags.
- Re-weighting.

### F. Simulation and sim-to-real

#### Q48. Quadruped on ice

**Question.** [H] "Train a quadruped to walk on ice it never saw in simulation. Where does sim-to-real break first, and what do you change?" (Skild)

**Hint.**

- Friction/contact.
- Actuator latency.
- Domain randomisation (DR) on friction.
- System ID.
- Privileged teacher-student.
- Real-world adaptation.

#### Q49. Domain-randomisation parameters and ranges

**Question.** [H] Which domain-randomisation parameters, what ranges, and how do you avoid over-randomising? (Skild rubric)

**Hint.**

- List the parameters.
- Automatic domain randomization (ADR).
- Measure real transfer per parameter.

#### Q50. Real-to-sim-to-real for a new assembly cell

**Question.** [D] Real-to-sim-to-real for a new assembly cell: steps and validation.

#### Q51. Isaac Sim vs MuJoCo

**Question.** [D] Isaac Sim vs MuJoCo for synthetic data and RL.

**Hint.**

- GPU-parallel envs and rendering vs contact fidelity and speed.
- MJX (MuJoCo XLA).
- Asset pipeline.

#### Q52. Procedural task and scene generation

**Question.** [D] Procedural task and scene generation: how do you know it improves the real policy?

#### Q53. Can sim rank policies

**Question.** [D] Can sim rank policies for you?

**Hint.**

- Paired sim/real trials.
- Ranking agreement ([note 07](07_evaluation_deployment_mlops.md)).

#### Q54. Modelling other agents in simulation

**Question.** [H] "Model other agents in simulation." (Tesla/PracHub)

**Hint.**

- Behaviour models.
- Distributions.
- Adversarial cases.

#### Q55. Contact model for insertion tasks

**Question.** [D] Contact model choice for insertion tasks (NVIDIA GEAR simulation role).

**Hint.**

- Soft vs rigid.
- Solver iterations.
- Time step.

### G. Evaluation

#### Q56. New policy 16/20 vs old policy 14/20

**Question.** [D] New policy 16/20 vs old 14/20: is it better?

**Hint.**

- Wilson CI 58 to 92%.
- Paired design.
- Sequential test.
- More trials or a Bayesian posterior.

#### Q57. Evaluation protocol that cannot be gamed

**Question.** [H] "Design an evaluation protocol that doesn't get gamed by your own training-time choices." (NVIDIA research scientist, RS)

**Hint.**

- Held-out tasks/scenes.
- Blind A/B.
- Frozen seeds.
- Pre-registered metric.

#### Q58. Blind A/B with matched initial conditions

**Question.** [D] Blind A/B with matched initial conditions: how do you enforce them on hardware?

#### Q59. Failure taxonomy that engineers act on

**Question.** [D] Build a failure taxonomy that engineers act on.

#### Q60. Offline metrics vs online success

**Question.** [H] Separate offline metrics from online success and explain how they relate. (buildml)

#### Q61. Low accuracy: what to do first

**Question.** [H] "Your model's accuracy is low. What do you do first?" (Pinterest)

**Hint.**

- Check data and labels before the model.
- Slice the error.

#### Q62. Debugging a non-converging model

**Question.** [H] Debugging a non-converging model (index.dev).

**Hint.**

- Environment.
- Reward scale.
- Gradients.

#### Q63. Learned success detector for hardware evaluation

**Question.** [D] Automated hardware evaluation with a learned success detector: risks and checks.

### H. Deployment and MLOps

#### Q64. Real-time inference on Jetson AGX

<!-- ste-lint: off -->
**Question.** [H] "Design a real-time inference system for a multi-modal robotics policy ... on Jetson AGX ... 10 ms latency end-to-end with 20 Hz sensor updates." (NVIDIA)
<!-- ste-lint: on -->

**Hint.**

- TensorRT.
- INT8.
- Pinned memory.
- Async chunk execution.
- Priority threads.
- Watchdog.

#### Q65. Optimising a 22 M-parameter ViT on Jetson AGX

**Question.** [H] "22 M-parameter ViT, 30 FPS, 50 ms budget on Jetson AGX: optimisation strategy." (NVIDIA)

#### Q66. Canary vs blue-green for a robot fleet

**Question.** [H] Canary vs blue-green for a robot fleet. (DataCamp)

**Hint.**

- One cell first.
- Automatic rollback on a success-rate drop.

#### Q67. Drift metrics for a deployed policy

**Question.** [H] Which drift metrics do you monitor for a deployed policy? (DataCamp)

**Hint.**

- Input stats.
- Action distributions.
- Safety-filter activations.
- Success control charts.

#### Q68. CI/CD with hardware-in-the-loop gates

**Question.** [D] CI/CD (continuous integration and continuous delivery) for models with hardware-in-the-loop gates.

#### Q69. Model versioning, registry and rollback

**Question.** [H] Model versioning, registry and rollback in a shared team. (DataCamp)

#### Q70. Safety layer between policy and robot

**Question.** [D] Safety layer between policy and robot: limits, force thresholds, watchdog.

#### Q71. Automatic retraining trigger

**Question.** [H] When does a retraining trigger fire automatically? (DataCamp)

#### Q72. Edge vs cloud inference

**Question.** [H] Edge vs cloud inference trade-offs for robots. (DataCamp)

### I. System design

#### Q73. Data-to-model pipeline for a precision-assembly VLA

**Question.** [D] Design the full data-to-model pipeline for a precision-assembly VLA (JD).

**Hint.**

- See [section 3.10](#310-system-design-frame-for-the-data-to-model-pipeline).
- Name the bottleneck and the SLOs.

#### Q74. Retrieving similar driving scenes

<!-- ste-lint: off -->
**Question.** [H] "Design a system to retrieve similar driving scenes from a massive video database" for training-set construction. (Waymo)
<!-- ste-lint: on -->

**Hint.**

- Embeddings.
- Approximate nearest neighbour (ANN) index.
- Metadata filters.
- Dedup.

#### Q75. ML experiment tracking and analysis platform

**Question.** [H] "Design an ML experiment tracking and analysis platform." (Waymo)

#### Q76. Scalable robot fleet training

**Question.** [H] "Scalable robot fleet training system." (index.dev)

**Hint.**

- Collection on robots.
- Central learner.
- Rollout scheduling.

#### Q77. GPU throughput bottleneck in parallel simulation

**Question.** [H] Parallel simulation envs with a GPU throughput bottleneck: find and fix it. (Skild infra)

#### Q78. Resumable training after node failure

**Question.** [H] Make training runs resumable after node failure. (Skild infra)

#### Q79. Pick-and-place workcell design

**Question.** [S] Design a pick-and-place workcell: sensor suite and layout. (Intrinsic snippet)

#### Q80. Code for a robot cell with multiple conveyors

**Question.** [S] Write code for a robot cell with multiple conveyors. (Covariant snippet)

**Hint.**

- State machine.
- Timing.
- Fault handling.

#### Q81. Where to spend the next two engineer-quarters

**Question.** [D] Where do you spend the next two engineer-quarters: collection, sim, curation or eval?

**Hint.**

- Answer with the expected model-performance delta per stage (JD prioritisation).

### J. Python and software engineering

#### Q82. Discounted return in one reverse pass

**Question.** [H] Discounted return in one reverse pass, $`O(n)`$. (Skild)

#### Q83. Conv2D in NumPy and parameter counts

**Question.** [H] "Implement and vectorize NumPy Conv2D"; "Compute Conv2D parameter counts". (Tesla)

#### Q84. Batch normalization in NumPy

**Question.** [H] "Implement batch normalization using NumPy." (Waymo)

#### Q85. Tokenizing 3D trajectories

**Question.** [H] "Given 3D trajectory data, tokenize positions with numpy and predict next step." (Waymo)

#### Q86. Attention and Transformer with backward pass

**Question.** [H] "Implement attention and Transformer with backward pass." (Tesla)

#### Q87. Memory leak in an RL replay buffer

**Question.** [H] Debug a memory leak in an RL replay buffer. (index.dev)

#### Q88. NaNs in training

**Question.** [H] Handle NaNs in training. (index.dev)

**Hint.**

- Clipping.
- LR.
- Init.
- Asserts.

#### Q89. Suffix sums over waypoints

**Question.** [H] "Compute suffix sums over waypoints"; "nearest index within threshold after walking distances". (Tesla)

#### Q90. Priority queue and ring buffer

**Question.** [H] Priority queue for prioritised replay; ring buffer for trajectories. (index.dev)

#### Q91. Production Python expectations

**Question.** [D] Production Python expectations: typing, tests, packaging, profiling; when C++ is needed.

### K. Behavioural and leadership

#### Q92. Most impactful project

**Question.** [H] "Walk through your most impactful project: technical challenge and team structure?" (Waymo)

#### Q93. Conflict with a partner team

**Question.** [H] "Describe conflict with a partner team and the resolution." (Waymo)

#### Q94. Convincing someone to change their mind

**Question.** [H] "Time you convinced someone to change their mind?" (Waymo)

#### Q95. Project owned end-to-end

**Question.** [H] "Tell me about a project you owned end-to-end. What were the hardest decisions?" (NVIDIA)

#### Q96. Wrong initial hypothesis

**Question.** [H] "Your initial hypothesis was wrong. How did you investigate and adjust?" (NVIDIA)

#### Q97. Pushing back on a request

**Question.** [H] "Time you had to push back on a request because the work wasn't ready?" (NVIDIA)

#### Q98. Technical debt vs a deadline

**Question.** [H] Balancing technical debt with a deadline. (DataCamp)

#### Q99. Why robotics and why this company

**Question.** [H] "Why robotics, why this company, which track fits you?" (Skild recruiter screen)

### L. Cross-team collaboration

#### Q100. Translating research into a demo or product feature

**Question.** [H] "Time you worked with an engineering team to translate research into a demo or product feature." (NVIDIA)

#### Q101. Stakeholder expectations when performance misses

**Question.** [H] Managing stakeholder expectations when performance misses. (DataCamp)

#### Q102. Explaining RL to non-technical stakeholders

**Question.** [H] Explain RL to non-technical stakeholders. (index.dev)

#### Q103. Motor swapped for an uncalibrated one

**Question.** [S] What happens when a motor is swapped for an uncalibrated one? (Figure AI snippet)

**Hint.**

- Data drift.
- Action mismatch.
- Re-identification.
- Talk to the hardware team early.

#### Q104. Working with junior and senior engineers

**Question.** [H] Working with junior vs senior engineers. (Waymo)

#### Q105. Mentoring interns

**Question.** [H] Mentoring interns: what worked and what did not. (NVIDIA)

## 6. Sources list

> **Plain words.** All sources of this note, in one numbered list. A mark such as "snippet only" means that we read only a search-result snippet.

1. [techinterview.org Skild AI interview guide](https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/)
2. [Exponent Waymo interview process](https://www.tryexponent.com/blog/waymo-interview-process)
3. [Exponent machine learning interview guide](https://www.tryexponent.com/blog/machine-learning-interview-guide)
4. [Exponent ML system design interview guide](https://www.tryexponent.com/blog/machine-learning-system-design-interview-guide)
5. [grokkingml ML interview formats](https://grokkingml.com/ml-interview-formats.html)
6. [interview101 NVIDIA ML engineer](https://www.interview101.com/interviews/nvidia/machine-learning-engineer)
7. [CleverPrep NVIDIA research scientist](https://www.cleverprep.com/companies/nvidia/research-scientist)
8. [Scoutify Intrinsic interview](https://scoutify.com/companies/intrinsicrobotics/interview/)
9. [teamblind Covariant AI interview](https://www.teamblind.com/post/interview-at-covariant-ai-THkQP2O0)
10. [teamblind how to get into physical AI](https://www.teamblind.com/post/how-to-get-into-physical-ai-m0m1dbki)
11. [PracHub Tesla machine learning engineer](https://prachub.com/companies/tesla/positions/machine-learning-engineer)
12. [index.dev reinforcement learning engineer questions](https://www.index.dev/interview-questions/reinforcement-learning-engineer)
13. [DataCamp MLOps interview questions](https://www.datacamp.com/blog/mlops-interview-questions)
14. [PracHub system design rubric by level](https://prachub.com/resources/system-design-interview-rubric-by-level-mid-level-vs-senior-vs-staff)
15. [IGotAnOffer staff software engineer interview](https://igotanoffer.com/en/advice/staff-software-engineer-interview)
16. [Exponent Amazon leadership principles interview](https://www.tryexponent.com/blog/amazon-leadership-principles-interview)
17. [Label Studio VLA robot data problem](https://labelstud.io/blog/vla-robot-data-problem/)
18. [evsint embodied AI data collection](https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/)
19. [pi0 paper](https://www.pi.website/download/pi0.pdf)
20. [phospho understanding pi0](https://blog.phospho.ai/understanding-p0-by-physical-intelligence-a-vision-language-action-flow-model-for-general-robot-control/)
21. [Glassdoor Agile Robots Germany](https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm) (snippet only)
22. [Indeed Agile Robots interviews](https://de.indeed.com/cmp/Agile-Robots-Se/interviews) (snippet only)
23. [Glassdoor Figure AI robotic engineer](https://www.glassdoor.com/Interview/Figure-AI-Robotic-Engineer-Interview-Questions-EI_IE9642582.0,9_KO10,26.htm) (snippet only)
24. [Glassdoor Covariant interview questions](https://www.glassdoor.com/Interview/covariant-ai-Interview-Questions-E2594976.htm) (snippet only)
25. [Glassdoor Boston Dynamics software engineer](https://www.glassdoor.com/Interview/Boston-Dynamics-Software-Engineer-Interview-Questions-EI_IE261553.0,15_KO16,33.htm) (snippet only)
26. [Glassdoor Boston Dynamics AI Institute](https://www.glassdoor.com/Interview/Boston-Dynamics-AI-Institute-Interview-Questions-E8742645.htm) (snippet only)
27. [IGotAnOffer DeepMind research engineer](https://igotanoffer.com/en/advice/google-deepmind-research-engineer-interview) (snippet only)
28. [Final Round AI Tesla interview process](https://www.finalroundai.com/blog/tesla-interview-process) (snippet only)
29. [InterviewSense Tesla data collection operator Optimus](https://www.interviewsense.org/opportunities/tesla-data-collection-operator-optimus-full-time-dallas-eiq600/) (snippet only)
30. [NVIDIA jobs 893379496073](https://jobs.nvidia.com/careers/job/893379496073) (GEAR simulation role, snippet)
31. [arXiv 2605.26349](https://arxiv.org/pdf/2605.26349) (episode-level teleop data quality feedback)
32. [arXiv 1905.11979](https://arxiv.org/pdf/1905.11979) (Causal Confusion in Imitation Learning)
33. [arXiv 2412.07057](https://arxiv.org/pdf/2412.07057) (interactive IL provably beating BC; $`T^2`$ vs $`T`$ bounds)
34. [buildml Substack data science interview guide](https://buildml.substack.com/p/data-science-interview-guide-cracking)
35. [Board Infinity Agile Robots interview preparation guide](https://www.boardinfinity.com/blog/agile-robots-interview-preparation-guide/) (snippet only; generic)
36. [07_evaluation_deployment_mlops.md](07_evaluation_deployment_mlops.md) (teammate note; Wilson CI, pi0.5 latency, SIMPLER/LIBERO-PRO)

## 7. Uncertainties and things that could not be verified

> **Plain words.** These claims are weak or unchecked. Each item says why.

- **Sites that returned HTTP 403/429.** Glassdoor, techinterview.net, dataford, tealhq, nodeflair and interviewquery all returned HTTP 403/429.
  - Their content here comes only from search-result snippets.
  - The search engine may have paraphrased it.
  - Therefore these items are "reported, not read":
    - The Figure AI topics (ACT, sim-to-real, uncalibrated motor).
    - The Tesla Optimus offline-RL prompt.
    - The Agile Robots anecdotes.
- **Agile Robots interview facts.**
  - The facts:
    - No HR first.
    - 26 days, 2.9/5, 44.4% positive.
    - Indeed "easy", about 2 weeks.
    - "ownership, communication, curiosity, team fit" from boardinfinity.
  - Their quality: third-party, small-sample (3 to 9 reviews) and partly generic search engine optimisation (SEO) content.
  - The DLR (German Aerospace Center) spin-off / founded-2018 claim appeared in a search summary. Confirm it with the [company research note](01_agile_robots_company.md) before use in the simulation.
  - We found no kununu content.
- **Physical Intelligence, 1X, Apptronik, Agility, Franka, Dyna, Google DeepMind robotics.** They have no publicly harvestable interview question banks.
  - We derived the questions for them from their published work (pi0 numbers) or generic ML loops.
  - The techinterview.net "Pi-0 interview guide" exists. We could not fetch it.
- **Skild AI funding (USD 1.4B, USD 14B) and Dyna DYNA-2 (1 M h human video).** These are single-source claims from interview-prep or news pages. We did not verify them against primary announcements.
- **Label Studio numbers.** The numbers: 5% coreset, 0.31% poisoning, LIBERO-PRO from about 95% to less than 30%.
  - They are that blog's summary of individual papers.
  - [note 07](07_evaluation_deployment_mlops.md) cites a stricter LIBERO-PRO result (drop to 0%).
  - Both are plausible for different perturbation levels. Quote them with the source named.
- **Teleop throughput and cost figures.** They come from one vendor guide (evsint). We did not cross-check them against a second source. Treat them as order-of-magnitude.
- **NVIDIA MLE round weights and compensation.** They come from a single prep site. The weights are that site's estimate, not NVIDIA's rubric.
- **The generic "5-round loop".** It is well supported (Exponent, grokkingml, Waymo, NVIDIA, Intrinsic).
  - European mid-size robotics companies often run shorter loops.
  - Agile Robots reports point to 2 to 4 weeks and a direct technical first round.
  - The simulation should not assume a FAANG-length (Facebook, Amazon, Apple, Netflix, Google) process.

## 8. Addendum of 2026-09-10: frequency sweep and question-bank update

> **Plain words.** A second search round counted which topics interviewers ask most often. It then added the missing topics to the question banks.

### 8.1 Method and purpose

**Method.** 10 web searches and 7 full-page fetches on 2026-09-10. They covered:

- Generic robotics-engineer lists.
- Computer-vision lists.
- ML and deep-learning lists.
- A 2026 guide to AI-robotics company loops.
- Robotics-perception prep material.

**Purpose.** Rank the existing question banks by how often interviewers ask each topic. Find the frequently asked topics that the banks were missing.

### 8.2 Findings

#### Generic robotics lists

**Source.** MentorCruise, 40 questions. The most frequent topics:

| Topic | Count |
|---|---|
| Sensors and sensing | 9 |
| Path planning and navigation | 7 |
| Control incl. proportional-integral-derivative (PID) and feedback loops | 7 |
| ML/AI in robotics | 7 |
| Robot Operating System (ROS) and hardware-software integration | 6 |
| Arms, end-effectors and kinematics | 6 |
| Testing and validation | 5 |
| Sensor fusion and Kalman filters | 4 |

- Final Round AI's 25 add project deep-dives, safety and reliability, debugging, simulation, and kinematics/dynamics.
- Counts are topic tallies inside one list, not cross-company statistics.

#### Computer-vision lists

**Source.** MentorCruise (40).

| Topic | Count |
|---|---|
| Neural networks and convolutional neural networks (CNNs) | 8 |
| Evaluation and optimization | 6 |
| Fundamentals | 6 |
| Feature extraction and matching | 5 |
| Image processing | 5 |

These topics recur across 365 Data Science, Codefinity, and GeeksforGeeks:

- One- vs two-stage detection.
- Intersection over union (IoU).
- Non-maximum suppression (NMS).
- Mean average precision (mAP).
- Augmentation.
- Transfer learning.
- Inference optimization.

#### ML lists

**Source.** Exponent, "top 10 most often".

| Topic | Company |
|---|---|
| Gradient descent | OpenAI |
| Linear vs logistic regression | Google |
| Overfitting | Pinterest |
| Bias-variance | |
| An evaluation framework | Meta |
| A recommender | Spotify |
| Inference batching | Anthropic |
| Large language model (LLM) evaluation | Snap |
| k-means | |
| CNN architecture | Nvidia |

The deep-learning list:

| Topic | Company |
|---|---|
| Batch norm in NumPy | Apple |
| A 2D convolution | Meta |
| Mini-batch vs stochastic gradient descent (SGD) | Snap |

#### AI-robotics companies in 2026

**Source.** techinterview.org on Figure, 1X, Boston Dynamics.

**Loop.**

1. Recruiter screen.
2. Python/NumPy/PyTorch coding.
3. A domain round (control, perception, planning, or learning).
4. Robotics system design.
5. A project walkthrough.
6. Behavioral round.

**Recurring probes.**

- Sim-to-real and domain randomization.
- Safety architecture.
- Coordinate transforms and perception.
- Motion/task planning.
- Hardware-software integration.

**Design prompts.**

- "your sim-to-real workflow"
- "a humanoid that picks an item off a shelf"
- "a teleoperation data-collection system for behavior cloning"
- "safety architecture for a home humanoid"
- "over-the-air updates for a robot fleet"

#### Robot-learning data sizes

**Source.** SVRC practical guide (single source). Minimum viable dataset per task, roughly:

| Method | Demonstrations |
|---|---|
| ACT | 50 |
| Diffusion Policy | 100 to 200 |
| VLA fine-tuning | 20 to 50 |

### 8.3 What changed in the question bank

> **Plain words.** The question banks got one simple shape and a tag for how often interviewers ask each question.

**Folder.** [`02_question_bank/`](../02_question_bank/)

**Shape and order.**

- We simplified every question into one shape: 30-second answer, an everyday picture, key points, formula, what not to say, follow-ups.
- Each question has a tier tag.
- Each bank lists the most-asked questions first.
- Original question numbers stay as IDs.
- The originals stay in [`02_question_bank/detailed/`](../02_question_bank/detailed/).

| Tag | Tier |
|---|---|
| 🔥🔥🔥 | Asked constantly |
| 🔥🔥 | Common |
| 🔥 | Deep cut |

**Added questions.** We added 44 questions for gaps:

- New banks:
  - [`11_ml_and_deep_learning_basics.md`](../02_question_bank/11_ml_and_deep_learning_basics.md) (13).
  - [`12_computer_vision_and_perception.md`](../02_question_bank/12_computer_vision_and_perception.md) (16, incl. Kalman filters and simultaneous localization and mapping (SLAM)).
- Imitation learning (IL) Q13 (10,000 h teleop + 100 h rollouts, Skild) and Q14 (world model vs policy, Skild).
- RL Q16 (sparse reward, Skild).
- Sim Q14 (where sim-to-real breaks first, Skild/Figure/1X/BD).
- Eval Q14 (drift monitoring and retraining triggers, DataCamp).
- Behavioral Q15 (tech debt vs deadline, DataCamp).
- Control Q15 (uncalibrated motor swap, Figure AI), Q16 (motion planning), Q17 (ROS 2).
- Live coding LC11 to LC16 (discounted returns, batch norm, conv2d, attention with backward pass, IoU + NMS, k-means).

**Tier assignment.** The rules are in the table. It is a judgment call from these sources, not a measured frequency.

| Tag | Rule |
|---|---|
| 🔥🔥🔥 | Harvested verbatim at a robot-learning company ([section 5](#5-harvested-and-derived-interview-questions-with-answer-hints), [H]), or present in the generic lists' most frequent topics |
| 🔥🔥 | Typical for the role |
| 🔥 | Senior/staff depth |

### 8.4 Sources of the addendum

**Sources (2026-09-10).**

- [MentorCruise robotics questions](https://mentorcruise.com/questions/robotics/) and [MentorCruise computer-vision questions](https://mentorcruise.com/questions/computervision/)
- [Final Round AI robotics engineer interview questions](https://www.finalroundai.com/blog/robotics-engineer-interview-questions)
- [Exponent top machine learning interview questions](https://www.tryexponent.com/blog/top-machine-learning-interview-questions) and [Exponent top deep learning interview questions](https://www.tryexponent.com/blog/top-deep-learning-interview-questions)
- [techinterview.org interviewing AI-robotics companies 2026](https://www.techinterview.org/post/3233475397/interviewing-ai-robotics-companies-2026-figure-1x-boston-dynamics/)
- [GitHub BarisYazici ml_robotics_interview_prep](https://github.com/BarisYazici/ml_robotics_interview_prep)
- [365 Data Science computer vision interview questions](https://365datascience.com/career-advice/job-interview-tips/computer-vision-interview-questions/), [Codefinity top 25 computer vision questions](https://codefinity.com/blog/Top-25-Questions-and-Answers-for-Computer-Vision-Engineer-Interview) and [GeeksforGeeks non-maximum suppression](https://www.geeksforgeeks.org/computer-vision/what-is-non-maximum-suppression/)
- [roboticscenter.ai imitation learning for robots](https://www.roboticscenter.ai/en/blog/imitation-learning-robots) (demo counts; single source)
