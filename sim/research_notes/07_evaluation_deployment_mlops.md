# Evaluation, deployment and MLOps for learned robot policies

> **In one sentence.** This note answers two questions: how to test a robot policy with honest statistics, and how to deploy it.
> It also covers the safety layers, the rollout to a fleet and the data pipeline.

| Item | Value |
|---|---|
| Topic | Real-world and simulated evaluation protocols, statistics for success rates and regression testing of policies. On-robot deployment (export, edge inference, latency hiding, safety), MLOps for robot fleets, data-pipeline infrastructure and production-Python expectations |
| Source | Web research: papers, documentation and blogs. [Section 6](#6-sources) lists every link |
| Compiled | Date of research: 2026-09-07 |
| Read this when | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you need a number, a test or a deployment step for a learned robot policy |
| Search words | success rate, Wilson, STEP, MMRV, SIMPLER, AutoEval, RoboArena, LIBERO-PRO, chunking, RTC, TensorRT, CBF-QP, canary, MLOps |

## At a glance

1. A success rate from 20 to 50 trials has wide error bars. Use a Wilson interval or a Beta posterior, not the Wald interval. See [section 3.1](#31-success-rate-as-a-statistic).
2. A 10-point gap needs about 100 trials per arm for a 95%-style conclusion. Paired designs and sequential tests such as STEP save trials.
   See [section 3.1](#31-success-rate-as-a-statistic) and [section 2.1](#21-evaluation-protocol-and-statistics).
3. A fair real-world test is a blind A/B test with matched initial conditions, rubrics and a failure taxonomy. See [section 3.2](#32-real-world-protocol-design).
4. A simulator is a valid proxy only if calibrated against paired real runs. MMRV and Pearson r quantify the sim/real agreement. See [section 3.3](#33-simulated-evaluation-as-a-proxy).
5. Standard sim benchmarks can mislead: models above 90% on LIBERO drop to 0% under perturbation. See [section 2.2](#22-benchmarks-and-automated-evaluation).
6. Deployment is a latency-budget problem. Action chunks, async inference and Real-Time Chunking hide the model latency.
   See [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) and [section 3.7](#37-deployment-stack-and-latency-budget).
7. Safety comes in layers between the policy and the hardware. The last layer is a hardware E-stop chain that software never touches. See [section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers).
8. MLOps for robots means a registry, versioned datasets, eval gates, a staged rollout and telemetry. The rollout starts in shadow mode, then goes to a canary. See [section 3.9](#39-mlops-for-robot-policies).
9. Raw logs go to MCAP, curated data to LeRobotDataset v3, and batch jobs to Ray Data. See [section 3.10](#310-data-pipeline-infrastructure).

## Big picture

```mermaid
flowchart LR
    A["Data pipeline: MCAP logs, LeRobotDataset v3, Ray Data"] --> B["Training: policy checkpoint"]
    B --> C["Evaluation: real protocol and statistics"]
    S["Simulated evaluation: SIMPLER, SureSim"] --> C
    B --> D["Export: ONNX, TensorRT, accuracy regression"]
    C --> E["Registry and eval gates"]
    D --> E
    E --> F["Rollout: shadow mode, canary, fleet"]
    F --> G["Telemetry, drift, flagged failures"]
    G --> A
    D --> H["On-robot runtime: chunking, async, RTC"]
    H --> I["Safety layers: clamps, CBF-QP, watchdog, E-stop"]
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
  - [2.1 Evaluation protocol and statistics](#21-evaluation-protocol-and-statistics)
  - [2.2 Benchmarks and automated evaluation](#22-benchmarks-and-automated-evaluation)
  - [2.3 Latency hiding and inference architecture](#23-latency-hiding-and-inference-architecture)
  - [2.4 Edge inference numbers](#24-edge-inference-numbers)
  - [2.5 Safety](#25-safety)
  - [2.6 MLOps and data infrastructure](#26-mlops-and-data-infrastructure)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 Success rate as a statistic](#31-success-rate-as-a-statistic)
  - [3.2 Real-world protocol design](#32-real-world-protocol-design)
  - [3.3 Simulated evaluation as a proxy](#33-simulated-evaluation-as-a-proxy)
  - [3.4 Distributed pairwise ranking](#34-distributed-pairwise-ranking)
  - [3.5 Automated real-world evaluation](#35-automated-real-world-evaluation)
  - [3.6 Action chunking, temporal ensembling, async inference, RTC](#36-action-chunking-temporal-ensembling-async-inference-rtc)
  - [3.7 Deployment stack and latency budget](#37-deployment-stack-and-latency-budget)
  - [3.8 Safety envelopes, watchdogs, fallback controllers](#38-safety-envelopes-watchdogs-fallback-controllers)
  - [3.9 MLOps for robot policies](#39-mlops-for-robot-policies)
  - [3.10 Data-pipeline infrastructure](#310-data-pipeline-infrastructure)
  - [3.11 Production Python expectations](#311-production-python-expectations)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
  - [4.1 Statistics numbers](#41-statistics-numbers)
  - [4.2 Evaluation method and benchmark numbers](#42-evaluation-method-and-benchmark-numbers)
  - [4.3 Latency hiding and remote inference numbers](#43-latency-hiding-and-remote-inference-numbers)
  - [4.4 Edge inference numbers](#44-edge-inference-numbers)
  - [4.5 MLOps and data numbers](#45-mlops-and-data-numbers)
- [5. Interview questions with answer hints](#5-interview-questions-with-answer-hints)
- [6. Sources](#6-sources)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| general practice, general knowledge | The statement is general engineering practice or general knowledge. No fetched source supports it. |
| unverified | The author did not verify the statement. |
| not fetched | The research could not fetch the page. Search snippets or general knowledge are the basis. |
| computed | In a Source column: the author computed the value. Standard textbook statistics are the basis. |
| textbook | In a Source column: standard textbook statistics. |
| reproduced numerically | The author recomputed a value of a paper. The label **Check.** marks these values. |
| (standard reading) | In a symbol table: our reading of a symbol that the note does not define. It is the usual meaning in statistics. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short restatement of a long answer. It adds no fact. |
| Q1 to Q30 | The interview questions of section 5, in the original order. |
| 2.1 to 2.6, 4.1 to 4.5 | Subsections of this rewrite. Sections 2.1 to 2.6 are the topic groups of the original section 2. Sections 4.1 to 4.5 split the one table of the original section 4 by topic. |

The original describes its basis:

- Everything in the note is one of three things:
  - (a) taken from the cited sources,
  - (b) standard textbook statistics,
  - (c) explicitly labelled as general practice / unverified.
- Numbers were cross-checked where two sources existed.

| Goal | Read |
|---|---|
| Decide whether policy A beats policy B | [Section 3.1](#31-success-rate-as-a-statistic), [section 4.1](#41-statistics-numbers), [Q1](#q1-is-16-of-20-better-than-13-of-20), [Q30](#q30-real-trial-budget-for-a-10-point-gain) |
| Design a real or a simulated evaluation | [Section 3.2](#32-real-world-protocol-design), [section 3.3](#33-simulated-evaluation-as-a-proxy), [section 3.5](#35-automated-real-world-evaluation), [section 2.2](#22-benchmarks-and-automated-evaluation) |
| Put a policy on the robot, fast and safe | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc), [section 3.7](#37-deployment-stack-and-latency-budget), [section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers), [section 2.4](#24-edge-inference-numbers) |
| Run a fleet: rollout, data and code | [Section 3.9](#39-mlops-for-robot-policies), [section 3.10](#310-data-pipeline-infrastructure), [section 3.11](#311-production-python-expectations), [section 2.6](#26-mlops-and-data-infrastructure) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Success rate | The share of trials in which the policy succeeds. Each trial is a Bernoulli outcome. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Wilson score interval | The recommended default CI for a success rate. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Wald interval | The simple CI for a success rate. It fails for small trial counts and for rates near 0 or 1. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Clopper-Pearson interval | An exact, conservative CI. It inverts the binomial CDF. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Rule of three | With 0 failures in n trials, the 95% upper bound on the failure probability is about 3/n. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Beta posterior | The distribution of the success rate after the trials, with a uniform prior. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Paired design | Both policies run on the same initial condition. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Sequential test | A test that evaluates paired trials one bundle at a time and stops at a decision. | [Section 3.1](#31-success-rate-as-a-statistic) |
| p-hacking | Stopping a fixed-sample test early when it looks significant. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Compact Letter Display | A display of the results of many pairwise comparisons. TRI uses it. | [Section 3.1](#31-success-rate-as-a-statistic) |
| Initial condition | The start layout of a trial. An image overlay in the camera view matches it. | [Section 3.2](#32-real-world-protocol-design) |
| Rubric | A list of sub-goals that measures partial progress. | [Section 3.2](#32-real-world-protocol-design) |
| Failure taxonomy | A list of failure modes with counts and video links. | [Section 3.2](#32-real-world-protocol-design) |
| Prediction-powered inference | Many sim trials plus a small paired set of real and sim trials give a valid CI on real performance. | [Section 3.3](#33-simulated-evaluation-as-a-proxy) |
| Visual matching | Overlay simulated assets on real backgrounds and match textures. | [Section 3.3](#33-simulated-evaluation-as-a-proxy) |
| Bradley-Terry model | A model of the probability that policy A beats policy B. | [Section 3.4](#34-distributed-pairwise-ranking) |
| Action chunk | A sequence of future actions that the policy predicts at one time. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| Temporal ensembling | The ACT method: a weighted average of overlapping chunk predictions. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| Async inference | The client executes queued actions while the server computes the next chunk. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| Real-Time Chunking | The RTC method: freeze the first actions and inpaint the rest of the next chunk. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| Latency budget | The sum of the times of all stages from camera to safety filter. | [Section 3.7](#37-deployment-stack-and-latency-budget) |
| Precision ladder | The number formats from BF16 down to INT4, each for its hardware. | [Section 3.7](#37-deployment-stack-and-latency-budget) |
| TensorRT engine | The compiled model for one GPU architecture and one TRT version. | [Section 3.7](#37-deployment-stack-and-latency-budget) |
| Safety filter | The CBF-QP layer that minimally changes the commanded acceleration to keep the constraints. | [Section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |
| Watchdog | A heartbeat check. It hands over to the fallback controller when no fresh action arrives. | [Section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |
| Fallback controller | The controller that holds position with damping, or retreats along the last safe path. | [Section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |
| Safe-stoppable envelope | The set of states from which the fallback controller reaches a minimum-risk condition. | [Section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |
| Model registry | The store of policy artifacts with aliases candidate, canary and stable. | [Section 3.9](#39-mlops-for-robot-policies) |
| Shadow mode | The new policy gets live observations. The system logs its actions and never executes them. | [Section 3.9](#39-mlops-for-robot-policies) |
| Canary | A rollout to a small share of the robots or cells first. | [Section 3.9](#39-mlops-for-robot-policies) |
| Soak time | The time or the number of episodes that a rollout stage runs before the next stage. | [Section 1](#1-executive-summary) |
| Drift | A shift of the image embeddings or of the action distribution in production. | [Section 3.9](#39-mlops-for-robot-policies) |
| MCAP | An indexed multimodal log container for raw robot logs. | [Section 2.6](#26-mlops-and-data-infrastructure) |
| LeRobotDataset v3 | The LeRobot dataset format with chunked Parquet, concatenated MP4 and `meta/`. | [Section 2.6](#26-mlops-and-data-infrastructure) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`p`$ | The success probability of a policy. | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`k`$ | The number of successes. | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`n`$ | The number of trials. In RTC: the number of Euler steps. | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`\hat{p}`$ | The estimated success rate $`k/n`$. | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`z`$ | The z-value of the interval: 1.96 for 95%. | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`\alpha`$ | The error level of a test, for example 0.05. In section 3.8 it is the constant of the barrier condition (standard reading). | [Section 3.1](#31-success-rate-as-a-statistic), [section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |
| $`p_A`$, $`p_B`$ | The success probabilities of policies A and B. | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`p_1`$, $`p_2`$ | The success rates of the two arms in the sample-size formula. | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`\bar{p}`$ | The mean of $`p_1`$ and $`p_2`$ (standard reading). | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`z_a`$, $`z_b`$ | The normal z-values for the two-sided $`\alpha`$ and for the power (standard reading). | [Section 3.1](#31-success-rate-as-a-statistic) |
| $`m`$ | In section 3.1: the number of pairwise tests. In ACT: the rate of the exponential weights. | [Section 1](#1-executive-summary), [section 3.1](#31-success-rate-as-a-statistic) |
| $`r`$ | Pearson correlation of two sets of scores, for example sim and real. | [Section 1](#1-executive-summary) |
| $`N_{\text{IC}}`$ | The number of initial-condition layouts. | [Section 3.2](#32-real-world-protocol-design) |
| $`S_{r,i}`$, $`S_{s,i}`$ | The real score and the sim score of policy $`i`$. | [Section 3.3](#33-simulated-evaluation-as-a-proxy) |
| $`N`$ | In MMRV: the number of policies (standard reading). In section 3.5: the number of trials. | [Section 3.3](#33-simulated-evaluation-as-a-proxy) |
| $`\sigma`$ | The sigmoid function (standard reading). | [Section 3.4](#34-distributed-pairwise-ranking) |
| $`\theta_A`$ | The score of policy $`A`$ in the Bradley-Terry model (standard reading). | [Section 3.4](#34-distributed-pairwise-ranking) |
| $`\tau_t`$, $`\psi`$, $`\nu_t`$ | Task difficulty, policy-task offsets, task-bucket probabilities. | [Section 3.4](#34-distributed-pairwise-ranking) |
| $`dt`$ | The controller period. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`H`$ | The chunk length. | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`s`$ | The execution horizon: the number of actions that the robot executes before it uses the next chunk. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`\delta`$ | The inference time. | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`d`$ | The delay in steps, $`\lfloor \delta / dt \rfloor`$. | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`g`$ | The `chunk_size_threshold` of LeRobot async: the fraction of the chunk below which the client sends a new observation. | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`w_i`$ | The weight of the ACT temporal ensemble. $`w_0`$ is on the oldest prediction. | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`K`$ | The number of recent chunks that temporal ensembling keeps. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`W_i`$, $`c_i`$ | The soft mask of RTC and its helper value. | [Section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`\beta`$ | The guidance clip of RTC (5). | [Section 1](#1-executive-summary), [section 3.6](#36-action-chunking-temporal-ensembling-async-inference-rtc) |
| $`h(x)`$ | The barrier function of the safety filter. The constraint is $`h(x) \ge 0`$. | [Section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |
| $`T_{\text{wd}}`$ | The watchdog timeout. | [Section 3.8](#38-safety-envelopes-watchdogs-fallback-controllers) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| ABI | application binary interface |
| ACT | Action Chunking with Transformers |
| BF16 | bfloat16, a 16-bit floating-point format |
| CBF | control barrier function |
| CBF-QP | control barrier function quadratic program |
| CDF | cumulative distribution function |
| CI | confidence interval; in section 3.9 and Q20 also continuous integration |
| CoRL | Conference on Robot Learning |
| CVE | Common Vulnerabilities and Exposures |
| DAgger | Dataset Aggregation |
| DiT | Diffusion Transformer |
| DoF | degrees of freedom |
| DVC | Data Version Control |
| EM | expectation-maximization |
| E-stop | emergency stop |
| F/T | force-torque |
| FP8 | 8-bit floating point |
| fps | frames per second |
| GPU | graphics processing unit |
| HF | Hugging Face |
| HIL | hardware-in-the-loop |
| IC | initial condition |
| ICLR | International Conference on Learning Representations |
| IK | inverse kinematics |
| INT4 | 4-bit integer |
| LAN | local area network |
| LBM | Large Behavior Model |
| LLM | large language model |
| MLOps | machine learning operations |
| MMRV | Mean Maximum Rank Violation |
| MSE | mean squared error |
| NVFP4 | NVIDIA 4-bit floating-point format |
| ONNX | Open Neural Network Exchange |
| OOM | out of memory |
| p50, p95, p99 | 50th, 95th and 99th percentile |
| PLC | programmable logic controller |
| PMLR | Proceedings of Machine Learning Research |
| PR | pull request |
| QA | quality assurance |
| QP | quadratic program |
| RCE | remote code execution |
| RL | reinforcement learning |
| RLDS | Reinforcement Learning Datasets |
| RSS | Robotics: Science and Systems |
| RTC | Real-Time Chunking |
| RTT | round-trip time |
| SPARC | spectral arc length |
| SPRT | sequential probability ratio test |
| STL | Signal Temporal Logic |
| TFDS | TensorFlow Datasets |
| TRI | Toyota Research Institute |
| TRT | TensorRT |
| VLA | Vision-Language-Action model |
| VLM | Vision-Language Model |

## 1. Executive summary

> **Plain words.** Judge a robot policy with honest statistics. Run it fast and safe on the robot. Roll it out in small steps.

1. **Success rate is a Bernoulli estimate with wide error bars at typical trial counts.**
   - With $`n = 20`$ trials and 16 successes (80%), the Wilson 95% confidence interval (CI) is from 58% to 92%.
   - With $`n = 50`$ the CI is from 67% to 89%.
   - At $`n = 50`$, the data cannot separate two policies that differ by 10 points.
   - In that case, the posterior $`P(B \gt A)`$ is about 0.87 with a uniform prior.
   - Reference points for rigour: Kress-Gazit et al. (Toyota Research Institute, TRI) and the Large Behavior Model (LBM) paper.
   - The LBM paper has 1,800 real trials, 47,000 sim rollouts and 50 rollouts/task/policy/condition.
2. **The best-practice protocol of the field** (Kress-Gazit et al. 2024; TRI LBM 2025) has these parts:
   - A blind A/B test with randomized policy order.
   - Matched initial conditions, enforced by camera-image overlay templates.
   - Explicit success criteria and rubrics of sub-goals.
   - Complementary metrics: Signal Temporal Logic (STL) robustness, spectral arc length (SPARC) smoothness, completion time.
   - Bayesian posteriors (Beta with uniform prior) or sequential tests (STEP) instead of naked percentages.
   - A written failure taxonomy.
3. **Sequential testing saves trials.**
   - TRI's STEP ([arXiv 2503.10966](https://arxiv.org/abs/2503.10966)) is a paired sequential test with strict Type-I control.
   - STEP cuts evaluation trials by up to 32% compared with fixed-sample baselines.
   - SureSim ([arXiv 2510.04354](https://arxiv.org/abs/2510.04354)) uses prediction-powered inference with paired sim/real trials.
   - SureSim saves 20% to 25% of hardware effort at equal CI width.
4. **Simulation is a valid proxy only if calibrated.**
   - SIMPLER (1,500 paired sim/real episodes, 2 embodiments) introduced the Mean Maximum Rank Violation (MMRV) and Pearson $`r`$.
   - Both metrics quantify how well the sim ranking and the real ranking agree.
   - AutoEval uses real WidowX cells, a Vision-Language Model (VLM) success detector and a learned reset policy.
   - AutoEval reaches Pearson 0.942 and MMRV 0.015 against human evaluation.
   - AutoEval uses more than 99% less human time and runs 850 episodes in 24 h.
   - LIBERO-PRO shows why standard sim benchmarks can mislead.
   - Vision-Language-Action (VLA) models at more than 90% on LIBERO drop to 0% under perturbation.
   - The perturbations change objects, instructions or layouts. The drop shows memorization, not understanding.
5. **Distributed pairwise evaluation scales better than fixed benchmarks.**
   - RoboArena (Conference on Robot Learning, CoRL 2025) ranks generalist policies with a task-aware Bradley-Terry model.
   - It uses double-blind A/B episodes at 7 institutions on DROID.
   - Rankings converge in roughly 100 pairwise comparisons.
6. **Deployment is a latency-budget problem.**
   - pi0.5 model inference takes about 97 ms on a data center GPU.
   - It takes 44 to 54 ms on Jetson AGX Thor with TensorRT FP8/NVFP4 (2.4x to 2.7x over PyTorch BF16).
   - The GR00T N1.5 Diffusion Transformer (DiT) head runs on Jetson AGX Orin. It takes 300 ms in PyTorch and 173 ms in TensorRT.
   - A 256M-param 4-bit VLA runs at 150 ms (6.6 Hz) on Orin.
   - Chunks hide this latency: $`H = 50`$ actions at 50 Hz are 1 s.
7. **Latency hiding has three generations:**
   - Action Chunking with Transformers (ACT) temporal ensembling: exponential weights over overlapping chunks, $`w_i = \exp(-m i)`$.
   - LeRobot async inference: gRPC PolicyServer and RobotClient.
     - The client sends a new observation when the queue drops below $`g H`$.
     - Task completion is about 2x faster with SmolVLA.
   - Physical Intelligence's Real-Time Chunking (RTC): inpainting with a frozen prefix of $`d = \lfloor \delta / dt \rfloor`$ actions.
     - It uses an exponentially decaying soft mask and a guidance clip $`\beta = 5`$.
     - RTC keeps throughput flat at +200 ms injected latency. Synchronous execution drops to 0.2x there.
8. **Safety comes in layers and does not depend on the policy:**
   - Joint, velocity, torque and workspace limits, enforced in a control barrier function quadratic program (CBF-QP) or a clamp layer.
   - Force-torque thresholds.
   - A watchdog. It triggers a fallback controller (safe-stop to a minimum-risk condition) when actions stop arriving.
   - A hardware emergency stop (E-stop) chain that software never touches.
9. **MLOps for robots = registry + versioned datasets + eval gates + staged rollout + telemetry.** MLOps is machine learning operations.
   - Canary recipe: 1%, then 5%, then 25% to 50%, then 100%, with soak times.
   - Auto-rollback triggers:
     - 99th-percentile (p99) latency up by 20%,
     - error rate up by 1 pt,
     - or a quality-metric drop of more than 5%.
   - Rollback is a routing change, not a redeploy.
   - For robots the "traffic" is robots/cells.
   - Shadow mode means running the new policy on live observations without executing its actions.
10. **Data infrastructure:**
    - Raw logs in MCAP (Foxglove).
    - Curated datasets in LeRobotDataset v3 (chunked Parquet + concatenated MP4 + meta/).
    - Object storage.
    - Ray Data for video-heavy batch processing.
    - Airflow, Prefect or Flyte for orchestration:
      - Flyte if Kubernetes-native and multi-team.
      - Prefect for small Python-strong teams.
    - VLM auto-labelling plus human rubrics.

## 2. Key facts with source URLs

> **Plain words.** Each block below is one paper, one tool or one benchmark. It lists the facts and the source link.

### 2.1 Evaluation protocol and statistics

> **Plain words.** These papers tell you how to run a fair test and how to read the numbers.

#### Kress-Gazit et al. (2024)

**What it is.** "Robot Learning as an Empirical Science: Best Practices for Policy Evaluation", arXiv 2409.09491 (2024).
The authors are Kress-Gazit, Hashimoto, Kuppuswamy, Shah, Horgan, Richardson, Feng and Burchfiel.

**What it recommends.**

- Report the success criteria.
- Report the number of evaluations.
- Report the timing (A/B, sessions, days).
- Report the initial conditions (image overlays).
- Report the train-vs-eval initial-condition (IC) relationship.
- Use metrics beyond success: rubrics, Signal Temporal Logic robustness, SPARC smoothness.
- Use a Bayesian Beta posterior with uniform prior.
- Use a failure-mode taxonomy with counts.

**Example.** 15/18 against 11/17 gives only about 11% probability that the second policy is better.

**Check.** Reproduced numerically below, in [section 3.1](#31-success-rate-as-a-statistic): 0.112.

**Source.** [arXiv 2409.09491](https://arxiv.org/abs/2409.09491)

#### TRI Large Behavior Models (2025)

**What it is.** "A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation", arXiv 2507.05331 (2025).

| Fact | Value |
|---|---|
| Tasks | 29 |
| Rollouts and trials | More than 47,000 sim rollouts, 1,800 real trials |
| Rollouts for each task, policy and condition | 50 real rollouts, 200 sim rollouts |
| Bundles | Blind randomized "test bundles" |
| Initial conditions | Image overlays |
| Sequential test | Wald-style, with a 5% Type-I bound and Bonferroni correction |
| Plots | Bayesian violin plots instead of CIs |
| Comparison display | Compact Letter Display |
| Data need after finetuning | Finetuned LBMs need less than 30% of the from-scratch data (SetBreakfastTable: 15%) |
| Rubric QA discrepancy | 6.25% |

**Source.** [arXiv 2507.05331](https://arxiv.org/html/2507.05331v1) and [TRI LBM page](https://toyotaresearchinstitute.github.io/lbm1/)

#### TRI STEP (policy comparison)

**What it is.** "Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal Stopping" (STEP), arXiv 2503.10966.

- The test uses paired binary trials.
- The test is sequential, with strict Type-I control.
- It needs up to 32% fewer trials than the baselines.
- It saved more than 160 sim rollouts in a multi-task study.

**Source.** [arXiv 2503.10966](https://arxiv.org/abs/2503.10966)

#### TRI Medium post

**What it is.** The TRI Medium post "Statistical Thinking for Robot Policy Evaluation".
The page returned 403 on fetch. Only search snippets show the content.
The snippets cover: STEP, blind A/B, visualization guidance.

**Source.** [TRI Medium post](https://medium.com/toyotaresearch/statistical-thinking-for-robot-policy-evaluation-from-rigorous-a-b-testing-to-effective-0ae886fbd68d)

#### SureSim

**What it is.** "Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators", arXiv 2510.04354.

- It uses prediction-powered inference.
- Paired sim/real evaluations correct the simulator bias.
- It gives non-asymptotic CIs on the mean performance.
- It saves 20% to 25% of the hardware effort.
- The tests cover a diffusion policy and a multitask-finetuned pi0.

**Source.** [arXiv 2510.04354](https://arxiv.org/abs/2510.04354)

### 2.2 Benchmarks and automated evaluation

> **Plain words.** These benchmarks and tools test policies in simulation, in robot cells and across labs.

#### SIMPLER (2024)

**What it is.** "Evaluating Real-World Robot Manipulation Policies in Simulation" (CoRL 2024), arXiv 2405.05941.

| Fact | Value |
|---|---|
| Episodes | About 1,500 paired sim/real episodes |
| Robots | Google Robot and WidowX |
| Policies | RT-1, RT-1-X, RT-2-X, Octo-Base/Small |
| Matching | Visual matching (green-screening and texture matching) and variant aggregation |
| System identification | On a few real trajectories |
| Metrics | MMRV and Pearson $`r`$ |

**Source.** [SIMPLER page](https://simpler-env.github.io/) and [arXiv 2405.05941](https://arxiv.org/abs/2405.05941)

#### AutoEval (2025)

**What it is.** AutoEval (CoRL 2025), arXiv 2503.24278.

| Fact | Value |
|---|---|
| Robot | WidowX 250 |
| Camera | Logitech C920 at 256x256 |
| Cells | Three Bridge-AutoEval cells |
| Tasks | 5: drawer open/close, eggplant to sink/basket, cloth fold |
| Success detector | PaliGemma finetuned on about 1,000 labelled images/task (more than 95% accuracy) |
| Reset | OpenVLA finetuned on 50 to 100 demos, or scripted (more than 95%) |
| Policies and trials | 6 policies x 50 trials/task |
| Agreement with human evaluation | Pearson 0.942, MMRV 0.015 |
| Human time | More than 99% less |
| Speed | About 42 eval steps/min |
| Volume | 850 episodes in 24 h |
| Comparison | SIMPLER is inconsistent on cloth |

**Source.** [arXiv 2503.24278](https://arxiv.org/html/2503.24278)

#### RoboArena (2025)

**What it is.** RoboArena (CoRL 2025, PMLR 305:336-364), arXiv 2506.18123.

| Fact | Value |
|---|---|
| Platform | DROID |
| Scale | 7 institutions, 7 policies |
| Episodes | More than 600 pairwise episodes in the headline (4,284 episodes total in the HTML version) |
| Data for each episode | Progress 0 to 100, binary preference, language rationale |
| Model | Task-aware Bradley-Terry with Davidson tie term |
| Fit | EM (expectation-maximization) with clipped Newton updates |
| Blinding | Double-blind: remote IPs serve the policies |
| Convergence | The ranking converges in about 100 comparisons |

**Source.** [arXiv 2506.18123](https://arxiv.org/abs/2506.18123) and [PMLR 305](https://proceedings.mlr.press/v305/atreya25a.html)

#### LIBERO and LIBERO-PRO

**LIBERO.** It has four suites (Spatial, Object, Goal, LIBERO-10) with 10 tasks each.
The common protocol is 50 rollouts per task with different seeds.
Some papers use 10 seeds, which gives 100 rollouts/suite.

**LIBERO-PRO** (arXiv 2510.03827) perturbs objects, initial states, instructions ("messy tokens") and layouts.
This drops models above 90% to 0.0%.

**Source.** [arXiv 2510.03827](https://arxiv.org/abs/2510.03827)

#### RoboCasa365 (2026)

**What it is.** RoboCasa365 (ICLR 2026), arXiv 2603.04356.
Its purpose: multitask, pretraining and lifelong-learning evaluation.

| Fact | Value |
|---|---|
| Tasks | 365 |
| Kitchens | 2,500 |
| Objects | More than 3,200 |
| Interactable fixtures | 456, in 12 categories |
| Demos | More than 600 h human and more than 1,600 h synthetic |
| Trajectories | 500K+ |

**Source.** [arXiv 2603.04356](https://arxiv.org/abs/2603.04356)

### 2.3 Latency hiding and inference architecture

> **Plain words.** The model is slow and the robot must keep moving. These methods hide the wait.

#### ACT temporal ensembling (2023)

**What it is.** ACT temporal ensembling (Zhao et al., RSS 2023).

- The weights are $`w_i = \exp(-m i)`$.
- The weight $`w_0`$ sits on the oldest prediction.
- A smaller $`m`$ incorporates new observations faster.
- It needs no extra training. It needs extra inference compute.

**Source.** [RSS 2023 paper p016](https://www.roboticsproceedings.org/rss19/p016.pdf)

#### Real-Time Chunking (RTC)

**What it is.** Physical Intelligence, "Real-Time Execution of Action Chunking Flow Policies" (RTC), arXiv 2506.07339.

| Fact | Value |
|---|---|
| Mobile remote inference | 139 ms = 97 model + 21 network + 11 resize + 9.7 other |
| Static robot | 108 ms |
| Chunk | 50 actions = 1 s |
| Settings | $`H = 50`$, $`dt = 20`$ ms, $`n = 5`$ Euler steps (97 ms with RTC vs 76 ms plain) |
| Local area network (LAN) | Adds 10 to 20 ms |
| Injected latency | +0, +100, +200 ms ($`d`$ about 6, 11, 16) |
| Real experiments | 480 real episodes, 28 h |
| Kinetix sim | 12 tasks, $`H = 8`$, 2,048 rollouts/point, $`d \in \{0, \dots, 4\}`$ |
| BID baseline | $`N = 32`$, $`K = 3`$. It underperforms at 2.3x latency. |
| Temporal ensembling | It triggers protective stops at high delay. |
| Match-lighting | It works at more than 300 ms delay, 20% faster than sync. |

**Source.** [pi.website RTC page](https://www.pi.website/research/real_time_chunking) and [arXiv 2506.07339 (HTML)](https://arxiv.org/html/2506.07339)

#### LeRobot async inference

**What it is.** A PolicyServer and a RobotClient that talk over gRPC.

| Fact | Value |
|---|---|
| `actions_per_chunk` | Default 50 (typical 10 to 50) |
| `chunk_size_threshold` $`g`$ | Default 0.7 (0.5 to 0.6 recommended in the docs) |
| Aggregation on overlaps | Weighted average |
| Speed | About 2x faster completion with SmolVLA at equal success |
| gRPC against REST | gRPC is about 5x faster |
| Round-trip time (RTT) | Sub-100 ms RTT on a LAN with an RTX 4090 |
| Memory at inference | pi0 needs 14 GB, SmolVLA about 2 GB |
| Synchronous ACT | On a 2021 MacBook it shows about 100 ms spikes (about 3 frames at 30 fps) |
| Security note | The gRPC path pickles Python objects. This led to CVE-2026-25874 (remote code execution (RCE) via unsafe deserialization). |

**Limit.** Do not expose policy servers on untrusted networks.

**Source.** [LeRobot async docs](https://huggingface.co/docs/lerobot/en/async), [HF blog on async inference](https://huggingface.co/blog/async-robot-inference) and [LeRobot issue 3047](https://github.com/huggingface/lerobot/issues/3047)

#### openpi remote inference

- The server command is `scripts/serve_policy.py --env=[DROID|ALOHA|LIBERO]`.
- The default port is 8000.
- The client call `WebsocketClientPolicy(host, port).infer(obs)` returns `(action_horizon, action_dim)`.
- Resize images on the client side (224x224 uint8) to save bandwidth.
- The server normalizes the state.

**Source.** [openpi remote_inference.md](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md)

### 2.4 Edge inference numbers

> **Plain words.** These blocks give the speed of big policies on robot computers. A smaller time means a shorter wait.

#### pi0.5 on Jetson AGX Thor (Jetson AI Lab)

**What it is.** Jetson AI Lab runs pi0.5 on Jetson AGX Thor (128 GB unified memory, Blackwell) with an action horizon of 10.

| Setup | Total / model time | Factor |
|---|---|---|
| PyTorch BF16 | About 132 ms / 128 ms | |
| TensorRT FP8 | About 54 ms / 53 ms | 2.4x |
| FP8 + NVFP4 on large language model (LLM) layers | About 49 ms / 48 ms | 2.7x |

**Pipeline.**

1. JAX.
2. SafeTensors.
3. ONNX (ModelOpt quantization).
4. trtexec engine (10 to 30 min build).
5. CUDA-graph inference.

- The WebSocket server runs on 0.0.0.0:8000.
- The weights are about 6 GB.

**Source.** [Jetson AI Lab openpi on Thor](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/)

#### NVIDIA forum timings

**What it is.** A forum post with hand-written CUDA kernels. The post does not state the precision.

| Model | Device | Time |
|---|---|---|
| pi0.5 | Thor | 44 ms (23 Hz) |
| pi0.5 | RTX 5090 | 17.6 ms (57 Hz) |
| GR00T N1.6, $`T = 50`$ | Thor | 45 ms |
| GR00T N1.6, $`T = 50`$ | RTX 5090 | 13.1 ms (76 Hz) |

**Source.** [NVIDIA forum thread](https://forums.developer.nvidia.com/t/real-time-inference-on-thor-rtx-pi0-5-gr00t-n1-6-1-7-thor-23-hz-rtx-5090-50-80hz/368788)

#### Isaac GR00T TensorRT docs

- The export covers only the DiT action head. The backbone stays in PyTorch.
- Orin cannot build the backbone engine on TensorRT (TRT) 10.3.
- The docs recommend BF16. FP8 needs Ada+.

| Device | PyTorch | TensorRT |
|---|---|---|
| RTX 5090 | 58 ms | 31 ms |
| H100 | 77 ms | 36 ms |
| RTX 4090 | 82 ms | 43 ms |
| Jetson Orin | 300 ms | 173 ms (1.73x) |

**Source.** [GR00T TensorRT docs](https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt)

#### LiteVLA-Edge

**What it is.** LiteVLA-Edge, arXiv 2603.03380.

| Fact | Value |
|---|---|
| Size | 256M params (SmolVLM-256M) |
| Format | Q4_K_M GGUF via llama.cpp CUDA |
| Placement | All 42 layers on the GPU |
| Time | 150.5 ms $`\pm`$ 0.13 ms |
| Rate | 6.6 Hz on a Jetson AGX Orin 64 GB |
| Table of the paper | OpenVLA 7B about 5 Hz on RTX 4090 |
| Table of the paper | EdgeVLA about 1B, about 10 Hz on A100 |

**Source.** [arXiv 2603.03380](https://arxiv.org/html/2603.03380v1)

#### Export runtime comparison (Collabora, Medium)

- TensorRT is the fastest on NVIDIA.
- torch.compile reaches similar speed on LLMs. It recompiles per process (no engine serialization).
- ONNX Runtime is the portability option across vendors.
- TorchScript is legacy for PyTorch 2.x.

**Source.** [Collabora blog](https://www.collabora.com/news-and-blog/blog/2024/12/19/faster-inference-torch.compile-vs-tensorrt/)

### 2.5 Safety

> **Plain words.** A learned policy can ask for a bad move. These papers describe filters and monitors that stop it.

#### CBF-QP constraint enforcement

**What it is.** "Safe Execution of RL Policies via Acceleration-based CBF-QP Constraint Enforcement" (arXiv 2607.14488).

- A runtime Quadratic Program (QP) filter with control barrier functions (CBF).
- It enforces joint position, velocity, torque and collision constraints on any policy without retraining.
- The tests cover a 7-DoF arm and a 19-DoF humanoid. DoF means degrees of freedom.

**Source.** [arXiv 2607.14488](https://arxiv.org/abs/2607.14488)

#### Safe-stoppability monitors

**What it is.** "Learning Safe-Stoppability Monitors for Humanoid Robots" (arXiv 2603.22703).

- The safe-stoppable envelope is the set of states from which a fallback controller reaches a minimum-risk condition.
- The fallback controller reaches it without falls, forbidden collisions or joint-limit violations.

**Source.** [arXiv 2603.22703](https://arxiv.org/html/2603.22703)

### 2.6 MLOps and data infrastructure

> **Plain words.** These tools store the data, move it, and roll out new policies in steps.

#### MLflow canary guide

- Canary stages: 1% (at least 10 min), then 5%, then 25% to 50%, then 100%.
- Rollback triggers:
  - error rate up by 1 pt,
  - p99 latency up by 20%,
  - GPU out-of-memory (OOM),
  - eval score down by 5%.
- Rollback is a routing change.
- The registry is the single source of truth for stable vs canary.

**Source.** [MLflow canary article](https://mlflow.org/articles/what-is-canary-deployment-ai)

#### LeRobotDataset v3

| Path | Content |
|---|---|
| `meta/` | `info.json`, `stats.json`, `tasks.jsonl`, `episodes/` (parquet) |
| `data/` | Chunked Parquet with many episodes per file |
| `videos/<camera>/<chunk>/file.mp4` | Concatenated videos |

- The one-file-per-episode layout of v2 hit filesystem and hub limits at millions of episodes.
- `StreamingLeRobotDataset` streams from the Hub.

**Source.** [HF blog on LeRobotDataset v3](https://huggingface.co/blog/lerobot-datasets-v3)

#### RLDS (Open X-Embodiment, Octo)

- RLDS stores episodes of steps in TFDS/tfrecord shards.
- Round-trip converters to LeRobot v3 exist.

**Source.** [kindly.fyi blog on RLDS and LeRobot v3](https://www.kindly.fyi/blog/importing-and-exporting-robot-datasets-lerobot-v3-rlds-open-x-embodiment)

#### MCAP and Foxglove

- MCAP is an indexed multimodal log container. A summary index allows instant seeking.
- A fleet agent uploads rotated short recordings.
- Rerun is a code-first visualisation tool.
- SDKs convert MCAP to LeRobot format (joint logs up to 200 Hz plus multiple cameras).

**Source.** [Foxglove: RViz vs Foxglove vs Rerun](https://foxglove.dev/robotics/rviz-vs-foxglove-vs-rerun) and [Trossen robotics data pipeline tools](https://www.trossenrobotics.com/post/robotics-data-pipeline-tools-mcap-vs-lerobot-vs-openpi)

#### Ray Data

- It is Arrow-based.
- It reads Parquet, Lance, images and video.
- It supports Delta Lake and Iceberg.
- Robotics companies use it to process MCAP logs.

**Source.** [Ray Data docs](https://docs.ray.io/en/latest/data/data.html)

#### Orchestration comparison (2026)

| Tool | Fit |
|---|---|
| Flyte | Kubernetes-native, typed, multi-team ML platforms |
| Prefect | Pythonic, dynamic, small teams |
| Airflow | Mature batch ETL ecosystem |

**Source.** [mlai.qa comparison](https://mlai.qa/blog/prefect-vs-metaflow-vs-flyte-vs-airflow-mlops-2026/)

#### Production Python stack (2026)

- uv (lockfile committed).
- Ruff (check + format).
- mypy, pyright, ty.
- pytest.
- `pyproject.toml` is the single source of truth.
- py-spy, cProfile, line_profiler for profiling.

**Source.** [KDnuggets Python project setup 2026](https://www.kdnuggets.com/python-project-setup-2026-uv-ruff-ty-polars)

## 3. Concepts explained

> **Plain words.** This section explains the ideas behind the facts of section 2. It covers statistics, test design, simulation, latency, safety, MLOps and code.

### 3.1 Success rate as a statistic

> **Plain words.** A success rate comes from a few trials. A few trials leave a wide band of doubt around the number.

An episode outcome is Bernoulli($`p`$).
With $`k`$ successes in $`n`$ trials, the estimate is $`\hat{p} = k/n`$.

**Wald interval.**

```math
\hat{p} \pm z \sqrt{\frac{\hat{p}(1 - \hat{p})}{n}}
```

Do not use it for small $`n`$ or for $`p`$ near 0 or 1.
For 8/10 it gives 0.55 to 1.05, which exceeds 1.
For 10/10 it gives a zero-width interval.

**Wilson score interval** (recommended default). Use $`z = 1.96`$ for 95%.

```math
\begin{aligned}
\text{center} &= \frac{\hat{p} + \dfrac{z^2}{2n}}{1 + \dfrac{z^2}{n}}
\\ \text{half-width} &= \frac{z \sqrt{\dfrac{\hat{p}(1 - \hat{p})}{n} + \dfrac{z^2}{4n^2}}}{1 + \dfrac{z^2}{n}}
\end{aligned}
```

**Clopper-Pearson** (exact, conservative). Invert the binomial cumulative distribution function (CDF).
For $`k = n`$ the lower bound is $`(\alpha / 2)^{1/n}`$.

**Rule of three.** With 0 failures in $`n`$ trials, the 95% upper bound on the failure probability is about $`3/n`$.

| Trials without failure | Upper bound on the failure probability |
|---|---|
| $`n = 30`$ | 10% |
| $`n = 100`$ | 3% |

**Bayesian posterior** (Kress-Gazit, TRI). With a uniform prior, the posterior is a Beta distribution:

```math
p \mid \text{data} \sim \text{Beta}(k + 1, n - k + 1)
```

Compare two policies with $`P(p_B \gt p_A)`$.
Compute it by Monte Carlo over the two posteriors.

**Check.** Reproduced values:

| Comparison | Probability |
|---|---|
| $`P(11/17 \gt 15/18)`$ | 0.112 |
| $`P(40/50 \gt 35/50)`$ | 0.873 |
| $`P(45/50 \gt 40/50)`$ | 0.914 |
| $`P(90/100 \gt 80/100)`$ | 0.975 |

**Lesson.** A 10-point gap needs about 100 trials per arm to reach a 95%-style conclusion. 50 per arm does not.

**Frequentist sample size** for two proportions ($`\alpha = 0.05`$ two-sided, power 0.8):

```math
n_{\text{per arm}} = \frac{\left[ z_a \sqrt{2 \bar{p}(1 - \bar{p})} + z_b \sqrt{p_1 (1 - p_1) + p_2 (1 - p_2)} \right]^2}{(p_1 - p_2)^2}
```

| Symbol | Meaning |
|---|---|
| $`p_1`$, $`p_2`$ | The success rates of the two arms. |
| $`\bar{p}`$ | The mean of $`p_1`$ and $`p_2`$ (standard reading; the note does not define it). |
| $`z_a`$, $`z_b`$ | The normal z-values for the two-sided $`\alpha`$ and for the power (standard reading; the note does not define them). |

| Success rates | $`n`$ per arm |
|---|---|
| 60% against 80% | About 81 |
| 80% against 90% | About 199 |
| 70% against 80% | About 293 |
| 60% against 90% | About 31 |

**Paired designs** beat independent designs.
Run both policies on the same initial condition (RoboArena, TRI bundles).
Analyse the discordant pairs (McNemar-style) or use a paired sequential test.
Pairing removes the variance of initial-condition difficulty.

**Sequential tests** (STEP, Wald sequential probability ratio test (SPRT) family).
Evaluate paired trials one bundle at a time.
Stop as soon as the test reaches a decision.
The Type-I error stays bounded by design.
This is legal "peeking".
Stopping a fixed-sample test early when it looks significant is p-hacking.

**Multiple comparisons.** With $`m`$ pairwise tests at $`\alpha`$, use Bonferroni ($`\alpha / m`$) or report a Compact Letter Display.
TRI did both at 95%.

### 3.2 Real-world protocol design

> **Plain words.** Write the test down before you run it. Make it fair, make it blind, and record everything.

What a senior engineer specifies:

1. **Task definition.**
   - Give an unambiguous success predicate.
   - Add a sub-goal rubric (grasped, lifted, inserted, no collision).
   - The rubric measures partial progress, not only binary success.
2. **Initial-condition control.**
   - Capture a set of $`N_{\text{IC}}`$ layouts as photos.
   - Before each trial, the evaluator aligns the scene to an image overlay in the camera view (TRI, Kress-Gazit).
   - Store the IC id with every episode.
   - Sample ICs from the training distribution for in-distribution numbers.
   - Sample ICs from a declared shift (new object, lighting, distractors) for generalization.
3. **Blind A/B.**
   - Load the policies by opaque id.
   - Randomize the order within a bundle.
   - The evaluators do not know which policy is which (RoboArena serves policies from remote IPs).
4. **Trial counts.**
   - 50 per task/policy/condition (TRI) is the current rigorous bar.
   - 20 to 30 is common but only detects large gaps.
   - 10 is anecdotal.
   - Use STEP to stop early.
5. **Complementary metrics.**
   - Completion time.
   - STL robustness (signed distance to specification satisfaction).
   - SPARC smoothness (more negative = jerkier).
   - Intervention count.
   - Safety-filter activations.
   - Peak force from the force-torque sensor.
6. **Failure taxonomy** with counts and video links. Treat a change in the failure mix as progress.
7. **Log everything** (observations, actions, chunk ids, latencies).
   An evaluation then doubles as a dataset for offline analysis and DAgger-style correction.

### 3.3 Simulated evaluation as a proxy

**Source.** SIMPLER, SureSim, LIBERO, RoboCasa.

> **Plain words.** A simulator can stand in for the real robot only if you check that it ranks policies the same way.

**MMRV.** For policies $`i`$, $`j`$ with real scores $`S_r`$ and sim scores $`S_s`$, define:

```math
\begin{aligned}
\text{RankViolation}(i, j) &= \lvert S_{r,i} - S_{r,j} \rvert \cdot \mathbf{1}\left[ (S_{s,i} \lt S_{s,j}) \ne (S_{r,i} \lt S_{r,j}) \right]
\\ \text{MMRV} &= \frac{1}{N} \sum_i \max_j \text{RankViolation}(i, j)
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`S_{r,i}`$ | The real score of policy $`i`$. |
| $`S_{s,i}`$ | The sim score of policy $`i`$. |
| $`\mathbf{1}[\cdot]`$ | The indicator: 1 if the condition holds, else 0. |
| $`N`$ | The number of policies (standard reading; the note does not define it). |

- MMRV penalizes rank flips in proportion to the real-world margin. 0 is perfect.
- Report it alongside Pearson $`r`$ (linear agreement of absolute values).

**Visual matching + system identification** close the gap.

- Overlay simulated assets on real backgrounds.
- Match textures.
- Fit controller gains on a few real trajectories, so that the same action produces the same end-effector motion.

**Prediction-powered inference (SureSim).**

1. Run many cheap sim trials.
2. Run a small paired set of real and sim trials.
3. Estimate the sim bias from the paired set.
4. Correct the sim mean.
5. Get a valid CI on the real performance.

The reported saving is 20% to 25% of the hardware trials.

**Benchmark caveat (LIBERO-PRO).** If the evaluation ICs are the training ICs, 90%+ can be memorization.
Always include held-out object positions, instruction paraphrases and layouts.

**RoboCasa365** is the current scale reference for sim pretraining and evaluation.
It has 365 tasks, 2,500 kitchens and more than 2,200 h of demonstrations.

### 3.4 Distributed pairwise ranking

**Source.** RoboArena.

> **Plain words.** Let evaluators pick the better of two policies. Many such picks give a ranking.

**Rule.** Bradley-Terry:

```math
P(A \text{ beats } B) = \sigma(\theta_A - \theta_B)
```

| Symbol | Meaning |
|---|---|
| $`\theta_A`$ | The score of policy $`A`$ (standard reading; the note does not define it). |
| $`\sigma`$ | The sigmoid function (standard reading; the note does not define it). |
| $`\tau_t`$ | The task difficulty of task $`t`$. |
| $`\psi`$ | The policy-task offsets. |
| $`\nu_t`$ | The task-bucket probabilities. |

RoboArena extends Bradley-Terry with $`\tau_t`$, $`\psi`$, $`\nu_t`$ and a Davidson tie term.
It fits the model by EM.

**Why it matters.**

- Preferences carry information that progress scores miss.
- Evaluators often give equal progress but a clear preference for smoother motion.
- Convergence in about 100 comparisons makes it practical for an internal "policy arena" across cells or sites.

### 3.5 Automated real-world evaluation

**Source.** AutoEval.

> **Plain words.** A cell runs trials by itself. A model judges success and another model resets the scene.

**Pattern.**

1. A job queue holds the evaluation jobs.
2. A server at an IP serves the policy.
3. The cell runs $`N`$ trials.
4. A VLM success classifier labels each trial. It is PaliGemma finetuned on about 1,000 labelled images per task, with more than 95% accuracy.
5. A learned or scripted reset policy resets the scene (more than 95%).
6. The system writes a report with videos.

**Numbers.**

- Pearson 0.942 with human-run evaluation.
- More than 99% less human time.
- 850 episodes per day per cell.

**Why it matters.** The reset policy and the success classifier are themselves models.
They need their own eval and versioning.
Bias in the classifier is bias in every downstream number.

### 3.6 Action chunking, temporal ensembling, async inference, RTC

> **Plain words.** The model needs time to think. While it thinks, the robot must keep moving. Chunks of future actions fill the gap.

**Notation.**

| Symbol | Meaning |
|---|---|
| $`dt`$ | The controller period. |
| $`H`$ | The chunk length. |
| $`s`$ | The execution horizon: the number of actions that the robot executes before it uses the next chunk. |
| $`\delta`$ | The inference time. |
| $`d`$ | The delay in steps. |

```math
d = \lfloor \delta / dt \rfloor
```

**Synchronous.** Predict $`H`$ actions, execute $`s`$ of them, then block for $`\delta`$.
The idle fraction is $`\delta / (s \, dt)`$.
Example: $`H = 50`$, $`s = 25`$, $`dt = 20`$ ms and $`\delta = 100`$ ms give 100/500 = 20% idle, with visible pauses.

**Temporal ensembling (ACT).**

- Query at every step.
- Keep all predictions for time $`t`$ from the last $`K`$ chunks.
- Average them with these weights:

```math
a_t = \frac{\sum_i w_i \, a_t^{(i)}}{\sum_i w_i}, \qquad w_i = \exp(-m i)
```

- The weight $`w_0`$ sits on the oldest prediction.
- It smooths the motion. It averages across possibly different modes.
- Per the RTC paper, it can trigger protective stops at high delay.

**Async (LeRobot).**

- The client keeps an action queue.
- When the queue length is $`\le g H`$, the client sends the newest observation.
- The server returns a chunk.
- The client aggregates overlapping actions (replace or weighted blend).

The budget condition:

```math
g H \, dt \ge \delta + \text{network} + \text{serialization}
```

- Example: $`H = 50`$, $`dt = 33`$ ms and $`g = 0.5`$ give a budget of about 825 ms. A 100 to 200 ms policy is safe.
- $`g \to 0`$ degenerates to synchronous. $`g \to 1`$ sends an observation at every step.

**RTC (Physical Intelligence).**

- RTC generates the next chunk during the execution of the current one.
- RTC freezes the first $`d`$ actions to the previous chunk. They execute before the new chunk arrives.
- RTC inpaints the rest with a soft mask $`W_i`$.

The soft mask:

```math
W_i =
\begin{cases}
1 & i \lt d
\\ \text{exponentially decaying} & d \le i \lt H - s
\\ 0 & i \ge H - s
\end{cases}
```

In the decaying range:

```math
c_i = \frac{H - s - i}{H - s - d + 1}, \qquad W_i = c_i \, \frac{e^{c_i} - 1}{e - 1}
```

- RTC adds guidance to the flow velocity at each of the $`n`$ Euler steps.
- It clips the guidance at $`\beta = 5`$. A higher $`\beta`$ gives jerky, out-of-distribution actions.
- RTC needs no retraining.

Throughput in tasks/min at each injected latency:

| Injected latency | RTC | Synchronous |
|---|---|---|
| +0 ms | About 1.0 | 1.0 |
| +100 ms | About 1.0 | 0.5 |
| +200 ms | About 1.0 | 0.2 |

### 3.7 Deployment stack and latency budget

> **Plain words.** Shrink the model step by step so it runs fast on the robot. Test after each step. Then add up the time of each stage.

**Export chain.**

1. A PyTorch or JAX checkpoint.
2. (Optional) SafeTensors.
3. ONNX. Pin the opset. Declare the dynamic axes. Fold the normalization in, or ship it as `stats.json`.
4. A TensorRT engine for each target.
5. CUDA-graph inference.

Notes on the TensorRT engine:

- An engine depends on the GPU architecture and the TRT version.
- Rebuild on every Jetson or TRT upgrade.
- The build takes 10 to 30 min for pi0.5.

**Precision ladder.**

| Precision | Use |
|---|---|
| BF16 | Baseline |
| FP8 | On Ada or newer |
| NVFP4 | On Blackwell (Thor) |
| INT4 GGUF via llama.cpp | For tiny models |

**Accuracy regression.** Always run an accuracy regression after every export step.
The regression has two parts: action mean squared error (MSE) on a fixed validation set, and a sim success-rate suite.
Quantization errors show up as drift in the last joints of the chunk first.

**Example.** Latency budget for a 30 Hz policy loop on a 1 kHz joint controller:

| Stage | Time |
|---|---|
| Camera capture and resize | 5 to 10 ms |
| Encode and serialize | 2 to 5 ms |
| Network (LAN) | 7 to 20 ms |
| Model | 50 to 130 ms |
| Decode and safety filter | 1 to 2 ms |

- Chunking (async or RTC) must cover whatever exceeds $`dt`$.
- The low-level loop runs independently at 500 to 1,000 Hz (general practice; vendor-specific).
- It interpolates between chunk waypoints.

### 3.8 Safety envelopes, watchdogs, fallback controllers

> **Plain words.** Put several guards between the policy and the hardware. The last guard does not use software.

**Layers,** from policy to hardware:

1. **Action sanitization.**
   - NaN check.
   - Clamp to joint position, velocity and acceleration limits.
   - Rate limit between consecutive actions.
   - Workspace box.
   - Gripper force cap.
2. **Runtime safety filter (CBF-QP).**
   - Minimally modify the commanded acceleration, so that the barrier constraints $`h(x) \ge 0`$ stay satisfied ($`\dot{h} + \alpha h \ge 0`$).
   - It enforces joint, torque and collision constraints without retraining the policy.
3. **Force-torque monitoring.**
   - Abort or switch to a compliant hold when contact forces exceed a task threshold.
   - This is particularly relevant for insertion and assembly.
4. **Watchdog.**
   - A heartbeat runs between the policy server and the robot client.
   - Hand over to the fallback controller in two cases.
   - Case 1: no fresh action arrives within $`T_{\text{wd}}`$ (typically a few control periods, general practice).
   - Case 2: the queue empties.
   - The fallback controller holds position with damping, or retreats along the last safe path.
5. **Safe-stoppable envelope.**
   - Keep the state in the set from which the fallback controller can reach the minimum-risk condition.
   - The humanoid paper formalizes this. For arms it is "decelerate to zero velocity without collision".
6. **Hardware safety programmable logic controller (PLC) and E-stop chain.**
   - It is independent of any software above.
   - Collaborative operation modes and biomechanical force/pressure limits come from ISO 10218 / ISO/TS 15066.
   - This research did not fetch them (see uncertainties in [section 7](#7-uncertainties-and-things-that-could-not-be-verified)).

### 3.9 MLOps for robot policies

> **Plain words.** Treat each policy like a released product. Record where it came from. Test it. Roll it out in small steps. Watch it.

**Model registry** (MLflow-style aliases: candidate, canary, stable).

- Every artifact records:
  - the code commit,
  - the dataset version hash,
  - the normalization stats,
  - the training config,
  - the sim-eval scores,
  - the export engine hashes per hardware target.
- Promotion and rollback are metadata operations.

**Dataset versioning.**

- Content hashes address immutable dataset snapshots (DVC- or lakeFS-style; not fetched, general knowledge).
- The training job pins a snapshot id.
- The registry links model, dataset, episodes and raw MCAP files.
- So you can trace a bad episode to every model trained on it.

**CI for policies.** Here CI means continuous integration, not a confidence interval.

- (a) Unit tests for data transforms, normalization, chunk assembly and safety clamps.
- (b) An export-equivalence test: PyTorch vs ONNX vs TensorRT action MSE below a tolerance.
- (c) A smoke sim eval on every pull request (PR) (few tasks, fixed seeds, about 10 episodes each).
- (d) A nightly full sim suite with fixed seeds and a Wilson-CI regression gate.
  - The gate fails if the new lower bound is below the stable policy's point estimate.
  - Or use a paired test on identical seeds.
- (e) Hardware-in-the-loop on one cell before promotion to canary.

**Rollout.**

1. Shadow mode first. The new policy receives live observations. The system logs its actions and compares them with the executing policy. It never executes them.
2. Then a canary on 1 robot/cell for a defined number of episodes, with STEP-style stopping.
3. Then a staged fleet rollout with auto-rollback on success-rate, latency p99, safety-filter activation rate and queue-empty rate.

**Telemetry.**

- Per-episode records: policy id, dataset id, IC id, success, rubric, completion time, interventions.
- Inference latency histograms (p50, p95, p99).
- Queue depth, network RTT, safety-filter activations, peak forces.
- Per-day success-rate control charts.
- Drift detectors on image embeddings (lighting, camera shift) and on the action distribution.

**Closing the loop.**

- Flagged failures and interventions go back to the data pipeline as candidate DAgger/correction data.
- The data-valuation stage decides what to keep.

### 3.10 Data-pipeline infrastructure

> **Plain words.** Robot logs flow from the robot to storage, then to clean training files. Jobs on top of the files prepare the data for training.

**Pipeline.**

1. Raw robot logs in MCAP: cameras, joints at up to 200 Hz, force-torque (F/T), events.
2. An upload agent sends them.
3. Object storage keeps them (S3-compatible; on-prem MinIO is common; unverified for Agile Robots).
4. An ingestion job validates schema, timestamps and calibration. It writes LeRobotDataset v3 shards (Parquet + MP4 + meta).
5. Catalog tables (Parquet or Iceberg/Delta) hold per-episode metadata, quality scores, embeddings and labels.
6. Ray Data jobs do distributed video decode, embedding, dedup and curation.
7. Training reads the shards directly or streams them.

**Orchestration.** Airflow, Prefect or Flyte.

**Message queue.** Kafka, NATS or Redis streams (general practice), for upload and job events.

**Labelling.**

- Automated labels: VLM success and rubric labels as in AutoEval, tracking and segmentation models.
- Human rubric review in Foxglove or a labelling tool.
- Store labels as versioned columns. Never overwrite them.

### 3.11 Production Python expectations

> **Plain words.** Python code for the robot must be reproducible, typed, tested and fast where speed counts.

- `pyproject.toml` is the single config.
- uv with a committed lockfile.
- Ruff for lint + format.
- mypy or pyright in strict mode on public modules.
- Typed configs (dataclasses/pydantic).
- pytest with fixtures, parametrization and property tests for transforms.
- Structured logging with ids (episode, policy, chunk).
- Profiling with py-spy (sampling, production-safe), cProfile, line_profiler, torch.profiler and nsys for GPU.
- asyncio for I/O-bound servers (camera streams, gRPC/websocket handlers). CPU-heavy work goes in processes or C++.
- C++ bindings via pybind11 or nanobind for hot loops, with zero-copy NumPy views. Hot loops: 1 kHz interpolation, F/T filtering, inverse kinematics (IK).
- Shared memory or Arrow for inter-process frames.
- Packaging as wheels with pinned CUDA/TRT application binary interface (ABI).

## 4. Numbers worth remembering

> **Plain words.** A cheat sheet of the numbers that you may need to recall. The Source column names the source. [Section 6](#6-sources) lists the links.

### 4.1 Statistics numbers

| Quantity | Value | Source |
|---|---|---|
| Wilson 95% CI, 16/20 = 80% | 0.58 to 0.92 | computed |
| Wilson 95% CI, 40/50 = 80% | 0.67 to 0.89 | computed |
| Wilson 95% CI, 80/100 = 80% | 0.71 to 0.87 | computed |
| Wilson half-width at $`p = 0.8`$, for $`n`$ = 10/30/50/100/200 | 0.23/0.14/0.11/0.08/0.055 | computed |
| Clopper-Pearson lower bound, 20/20 successes | 0.83 | computed |
| Rule of three, 0 failures in $`n`$ | Failure probability $`\le 3/n`$ | textbook |
| $`P(11/17 \gt 15/18)`$, uniform prior | 0.112 (paper says about 11%) | Kress-Gazit; computed |
| $`P(45/50 \gt 40/50)`$, uniform prior | 0.914 | computed |
| $`n`$ per arm, 60% vs 80%, $`\alpha = 0.05`$, power 0.8 | about 81 | computed |
| $`n`$ per arm, 80% vs 90% | about 199 | computed |

### 4.2 Evaluation method and benchmark numbers

| Quantity | Value | Source |
|---|---|---|
| TRI LBM real trials / sim rollouts | 1,800 / more than 47,000; 50 real and 200 sim per task-policy-condition | arXiv 2507.05331 |
| TRI LBM data efficiency after finetuning | Less than 30% of from-scratch data; 15% on SetBreakfastTable | arXiv 2507.05331 |
| STEP trial savings | Up to 32% vs baselines | arXiv 2503.10966 |
| SureSim hardware savings | 20% to 25% | arXiv 2510.04354 |
| SIMPLER paired episodes | About 1,500; 2 embodiments | simpler-env.github.io |
| AutoEval vs human | Pearson 0.942, MMRV 0.015, more than 99% less human time, 850 episodes/24 h | arXiv 2503.24278 |
| AutoEval success classifier | PaliGemma, about 1,000 labelled images/task, more than 95% | arXiv 2503.24278 |
| RoboArena | 7 institutions, 7 policies, more than 600 pairwise episodes (4,284 total), converges at about 100 comparisons | arXiv 2506.18123 |
| LIBERO protocol | 4 suites x 10 tasks; 50 rollouts/task common | arXiv 2510.03827 and others |
| LIBERO-PRO collapse | From more than 90% to 0.0% under perturbation | arXiv 2510.03827 |
| RoboCasa365 | 365 tasks, 2,500 kitchens, more than 600 h human + more than 1,600 h synthetic | arXiv 2603.04356 |

### 4.3 Latency hiding and remote inference numbers

| Quantity | Value | Source |
|---|---|---|
| pi0.5 remote inference breakdown | 139 ms mobile (97 model + 21 net + 11 resize + 9.7 other); 108 ms static | pi.website RTC |
| pi0.5 chunk | $`H = 50`$ at 50 Hz = 1 s; $`n = 5`$ flow steps | arXiv 2506.07339 |
| RTC guidance clip | $`\beta = 5`$ | arXiv 2506.07339 |
| RTC throughput vs sync at +200 ms | 1.0 vs 0.2 tasks/min | pi.website RTC |
| LeRobot async defaults | `actions_per_chunk` 50; $`g = 0.7`$ default, 0.5 to 0.6 recommended; about 2x faster completion | HF docs/blog |
| LeRobot memory | pi0 14 GB; SmolVLA about 2 GB | HF docs |

### 4.4 Edge inference numbers

| Quantity | Value | Source |
|---|---|---|
| pi0.5 on Jetson Thor | 132 ms (BF16), then 54 ms (FP8), then 49 ms (FP8 + NVFP4, 2.7x); horizon 10 | Jetson AI Lab |
| pi0.5 on Thor / RTX 5090 (custom kernels) | 44 ms (23 Hz) / 17.6 ms (57 Hz) | NVIDIA forum |
| GR00T DiT head on Orin, PyTorch to TRT | From 300 ms to 173 ms | GR00T docs |
| GR00T DiT head on RTX 4090, PyTorch to TRT | From 82 ms to 43 ms | GR00T docs |
| GR00T DiT head on H100, PyTorch to TRT | From 77 ms to 36 ms | GR00T docs |
| LiteVLA-Edge on Orin | 256M params, 4-bit, 150.5 ms, 6.6 Hz | arXiv 2603.03380 |
| TensorRT engine build (pi0.5) | 10 to 30 min, per GPU arch and TRT version | Jetson AI Lab |

### 4.5 MLOps and data numbers

| Quantity | Value | Source |
|---|---|---|
| Canary stages | 1% (at least 10 min), then 5%, then 25% to 50%, then 100% | MLflow |
| Canary rollback triggers | Error up 1 pt, p99 latency up 20%, eval score down 5% | MLflow |
| LeRobot v3 change | Many episodes per Parquet/MP4 file; v2 = one file per episode | HF blog |
| MCAP joint logging | Up to 200 Hz plus multiple cameras | Trossen guide |

## 5. Interview questions with answer hints

> **Plain words.** Thirty practice questions. Each one has hints for the answer.

#### Q1. Is 16 of 20 better than 13 of 20?

**Question.** You ran 20 trials each and got 16/20 vs 13/20. Is the first policy better?

**Short answer.** Not yet. The evidence is too weak for a conclusion.

**Hint.**

- The Wilson CIs overlap heavily: 0.58 to 0.92 against 0.43 to 0.84.
- The posterior $`P(A \gt B)`$ is roughly 0.85 with a uniform prior.
- This is not a conclusion.
- Propose paired trials on shared ICs and a sequential test (STEP).
- Estimate that a 15-point gap needs on the order of 80 to 100 trials per arm.

#### Q2. Design an evaluation protocol for an insertion policy

**Question.** Design a real-world evaluation protocol for a new insertion policy before it replaces the deployed one.

**Hint.**

- Define success and a rubric.
- Use $`N_{\text{IC}}`$ layouts with image overlays.
- Run a blind A/B test with randomized order in bundles.
- Use 50 trials per condition or STEP stopping.
- Test in-distribution plus declared shifts.
- Use completion time and peak force as secondary metrics.
- Keep a failure taxonomy.
- Log everything.
- Decide a promotion rule in advance.

#### Q3. Why the Wald interval fails for success rates

**Question.** Why is Wald's interval wrong for success rates and what do you use?

**Hint.**

- It exceeds $`[0, 1]`$.
- It has zero width at 0 or 100%.
- Use Wilson or Clopper-Pearson, or a Beta posterior.

#### Q4. The rule of three

**Question.** Explain the rule of three.

**Hint.**

- 0 failures in $`n`$ trials give a 95% upper bound of about $`3/n`$ on the failure probability.
- 30 clean trials still allow a 10% failure rate.

#### Q5. P-hacking and STEP

**Question.** What is p-hacking in robot evaluation and how does STEP avoid it?

**Hint.**

- Stopping a fixed-sample test when it looks good inflates the Type-I error.
- Sequential tests pre-allocate error across looks, so stopping early is valid.
- STEP reports up to 32% fewer trials.

#### Q6. A simulator as a trustworthy proxy

**Question.** How would you make a simulator a trustworthy proxy for real success?

**Hint.**

- Use SIMPLER visual matching + system identification.
- Validate with paired sim/real episodes.
- Report MMRV and Pearson $`r`$.
- Then use prediction-powered inference (SureSim) to get real-world CIs from mostly sim trials.

#### Q7. MMRV in words

**Question.** Write MMRV in words and explain what it captures that Pearson $`r`$ does not.

**Hint.**

- MMRV is the average over policies of the worst margin-weighted rank flip.
- Pearson can be high while the top-2 ordering is wrong.

#### Q8. A VLA with 95 percent on LIBERO

**Question.** A VLA scores 95% on LIBERO. What do you tell the team?

**Hint.**

- LIBERO-PRO shows a collapse to 0% under object, instruction or layout perturbation.
- Insist on held-out ICs, paraphrases and distractors before you believe generalization.

#### Q9. An automated evaluation cell

**Question.** How would you build an automated evaluation cell?

**Hint.** The AutoEval pattern:

- A job queue.
- A policy served at an IP.
- A VLM success classifier, trained on about 1,000 images per task and validated at more than 95%.
- A learned or scripted reset, at more than 95%.
- Video reports.
- Version the classifier and the reset policy like models.
- Measure agreement with humans (Pearson 0.94 reported).

#### Q10. Pairwise ranking or success rates

**Question.** When would you use pairwise preference ranking instead of success rates?

**Hint.**

- Use it for many heterogeneous tasks and sites.
- RoboArena's task-aware Bradley-Terry converges in about 100 comparisons.
- It captures quality differences that binary success misses.

#### Q11. A 30 Hz loop with a 120 ms model

**Question.** Give the latency budget for a 30 Hz policy loop with a 120 ms model.

**Short answer.** The loop cannot run synchronously. Chunk the actions, and cover the delay with async inference or RTC.

**Hint.**

- Chunk with $`H = 30`$ to 50.
- Async: choose $`g`$ so that $`g H \, dt`$ covers 120 ms + network (about 20 ms) + serialization.
- Or use RTC with $`d = \lfloor 0.12 / 0.033 \rfloor = 3`$ frozen actions.

#### Q12. Temporal ensembling and its failure mode

**Question.** Explain temporal ensembling and its failure mode.

**Hint.**

- It uses exponential weights over overlapping chunk predictions: $`w_i = \exp(-m i)`$.
- It averages across modes and can slow the reaction.
- The RTC paper reports protective stops at high delay.

#### Q13. RTC in one minute

**Question.** Explain RTC in one minute.

**Hint.**

- Generate the next chunk during execution.
- Freeze the first $`d`$ actions.
- Inpaint the rest with an exponentially decaying soft mask, via guidance on the flow velocity, clipped at $`\beta = 5`$.
- It needs no retraining.
- Throughput stays flat up to +200 ms.

#### Q14. The chunk size threshold of LeRobot async

**Question.** What does `chunk_size_threshold` do in LeRobot async and how do you tune it?

**Hint.**

- It is the fraction $`g`$ of the chunk below which the client sends a new observation.
- $`g = 0`$ gives synchronous execution. $`g = 1`$ sends an observation at every step.
- The docs recommend 0.5 to 0.6.
- Plot the queue size. Lower the fps if the queue empties.

#### Q15. Export a policy to a Jetson

**Question.** Walk through exporting a policy to a Jetson.

**Hint.** The steps:

1. SafeTensors.
2. ONNX (pinned opset, dynamic axes, normalization handled explicitly).
3. A TensorRT engine for each device and TRT version (10 to 30 min).
4. CUDA graphs.

Then:

- Use BF16 first. Use FP8/NVFP4 where supported.
- Run equivalence tests on action MSE and on sim success.
- Expect 1.7x to 2.7x speedups (GR00T Orin 300 ms to 173 ms, pi0.5 Thor 132 ms to 49 ms).

#### Q16. What stays in PyTorch on an Orin

**Question.** Which components would you keep in PyTorch on an Orin and why?

**Hint.**

- The GR00T docs export only the DiT head.
- TRT 10.3 on Orin cannot build the backbone.
- Measure end-to-end.

#### Q17. Edge or remote inference

**Question.** Edge vs remote inference: how do you decide?

**Hint.**

- On-device inference removes 10 to 20 ms of LAN time and the network failure modes.
- It limits the model size. Orin runs a 256M 4-bit model at 6.6 Hz. Thor runs pi0.5 at 23 Hz.
- Remote inference allows bigger models. It needs watchdogs.
- Never expose pickle-over-gRPC servers (CVE-2026-25874).

#### Q18. Safety layers for a cobot arm

**Question.** Describe your safety layering for a learned policy on a cobot arm.

**Hint.**

- Clamps and rate limits.
- A CBF-QP filter for joint, torque and collision constraints.
- F/T thresholds.
- A heartbeat watchdog with a fallback safe-stop.
- A hardware E-stop.
- The policy is never the last line.

#### Q19. The safe-stoppable envelope

**Question.** What is a safe-stoppable envelope?

**Hint.**

- It is the set of states from which the fallback controller reaches a minimum-risk condition.
- The fallback controller reaches it without collision or limit violation.
- Monitor it at runtime.

#### Q20. Regression tests in CI

**Question.** How do you regression-test a policy in CI?

**Hint.**

- Unit tests for transforms and clamps.
- Export-equivalence tests.
- A PR smoke sim eval with fixed seeds.
- A nightly full sim suite with a paired or Wilson-CI gate against the stable policy.
- A hardware-in-the-loop (HIL) cell before canary.

#### Q21. Shadow mode

**Question.** What is shadow mode for a robot and what do you measure?

**Hint.**

- The new policy consumes live observations. The system logs its actions and does not execute them.
- Compare the chunk divergence, the predicted safety-filter activations and the latency.
- It is a cheap early warning before canary.

#### Q22. Canary rollout for assembly cells

**Question.** Design a canary rollout for a fleet of assembly cells.

**Hint.**

- Go from 1 cell to a few cells to all.
- Soak by episodes, not minutes.
- Use STEP-style stopping.
- Auto-rollback on the success-rate lower bound, the p99 latency and the safety-filter rate.
- Rollback is a registry alias change.

#### Q23. Contents of a registry entry

**Question.** What must a model-registry entry contain for a robot policy?

**Hint.** The entry holds:

- the code commit,
- the dataset snapshot hash,
- the normalization stats,
- the training config,
- sim/real eval with CIs,
- export engine hashes per hardware,
- the safety-limit config,
- the approval record.

#### Q24. Drift detection in production

**Question.** How do you detect drift in production?

**Hint.**

- Image-embedding shift (lighting, camera move).
- Action-distribution shift.
- Success-rate control charts per cell.
- Safety-filter and queue-empty rates.
- Intervention counts.
- Route flagged episodes back into curation.

#### Q25. Why LeRobot moved to chunked shards

**Question.** Why did LeRobot move from one file per episode to chunked shards?

**Hint.**

- Filesystem and hub limits appear at millions of episodes.
- v3 concatenates episodes into Parquet + MP4 with offsets in `meta/`.
- This enables streaming.

#### Q26. MCAP and Parquet in the pipeline

**Question.** MCAP vs Parquet: where does each live in your pipeline?

**Hint.**

- MCAP holds raw multimodal time-indexed logs (fast seeking, fleet upload).
- Parquet and LeRobot v3 hold curated training shards and catalog tables.
- Ray Data runs the conversion and embedding jobs.

#### Q27. Airflow, Prefect or Flyte

**Question.** Airflow, Prefect or Flyte for the data-to-model pipeline?

**Hint.**

- Flyte: if you are Kubernetes-native with typed, cached, multi-team tasks.
- Prefect: for a small Python-strong team.
- Airflow: if a mature batch-ETL ecosystem already exists.
- Keep the DAG code testable either way.

#### Q28. Production-grade Python

**Question.** What does "production-grade Python" mean to you?

**Hint.**

- pyproject + uv lockfile.
- Ruff.
- Strict typing on public APIs.
- pytest with property tests.
- Structured logging.
- py-spy profiling.
- asyncio only for I/O.
- C++ via nanobind or pybind11 for kHz loops, with zero-copy.

#### Q29. A collection decision that hurt evaluation

**Question.** A decision at collection time hurt evaluation: give an example.

**Hint.**

- Collecting demos only from a fixed layout produced a policy that memorizes (LIBERO-PRO effect).
- Evaluation on training ICs looked great.
- The canary on shifted layouts failed.
- The fix: IC randomization at collection, plus held-out IC sets at evaluation.

#### Q30. Real trial budget for a 10-point gain

**Question.** A new policy must be at least 10 points better than an 80% baseline. How many real trials would you budget to show this?

**Hint.**

- About 200 per arm for a fixed test at 80% power.
- STEP or paired designs can cut that by roughly a third.
- Use sim + prediction-powered inference to pre-screen.

## 6. Sources

> **Plain words.** All the links of this note in one list, each with a short label.

- [arXiv 2409.09491](https://arxiv.org/abs/2409.09491) (Kress-Gazit et al., best practices)
- [arXiv 2507.05331 (HTML)](https://arxiv.org/html/2507.05331v1) and [TRI LBM page](https://toyotaresearchinstitute.github.io/lbm1/) (TRI LBM)
- [arXiv 2503.10966](https://arxiv.org/abs/2503.10966) (STEP)
- [TRI Medium post](https://medium.com/toyotaresearch/statistical-thinking-for-robot-policy-evaluation-from-rigorous-a-b-testing-to-effective-0ae886fbd68d) (TRI Medium, not fetched)
- [arXiv 2510.04354](https://arxiv.org/abs/2510.04354) (SureSim)
- [SIMPLER page](https://simpler-env.github.io/) and [arXiv 2405.05941](https://arxiv.org/abs/2405.05941) (SIMPLER)
- [arXiv 2503.24278 (HTML)](https://arxiv.org/html/2503.24278) and [PMLR v305 zhou25a](https://proceedings.mlr.press/v305/zhou25a.html) (AutoEval)
- [arXiv 2506.18123](https://arxiv.org/abs/2506.18123) and [PMLR v305 atreya25a](https://proceedings.mlr.press/v305/atreya25a.html) (RoboArena)
- [arXiv 2510.03827](https://arxiv.org/abs/2510.03827) (LIBERO-PRO)
- [arXiv 2603.04356](https://arxiv.org/abs/2603.04356) (RoboCasa365)
- [RSS 2023 paper p016](https://www.roboticsproceedings.org/rss19/p016.pdf) (ACT / ALOHA)
- [pi.website RTC page](https://www.pi.website/research/real_time_chunking) and [arXiv 2506.07339 (HTML)](https://arxiv.org/html/2506.07339) (RTC)
- [LeRobot async docs](https://huggingface.co/docs/lerobot/en/async) and [HF blog on async inference](https://huggingface.co/blog/async-robot-inference) (LeRobot async)
- [LeRobot issue 3047](https://github.com/huggingface/lerobot/issues/3047) (pickle RCE issue)
- [openpi remote_inference.md](https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md) (openpi)
- [Jetson AI Lab openpi on Thor](https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/) (pi0.5 on Thor)
- [NVIDIA forum thread](https://forums.developer.nvidia.com/t/real-time-inference-on-thor-rtx-pi0-5-gr00t-n1-6-1-7-thor-23-hz-rtx-5090-50-80hz/368788)
- [GR00T TensorRT docs](https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt) (GR00T TensorRT)
- [arXiv 2603.03380 (HTML)](https://arxiv.org/html/2603.03380v1) (LiteVLA-Edge)
- [Collabora blog](https://www.collabora.com/news-and-blog/blog/2024/12/19/faster-inference-torch.compile-vs-tensorrt/)
- [arXiv 2607.14488](https://arxiv.org/abs/2607.14488) (CBF-QP safety filter)
- [arXiv 2603.22703 (HTML)](https://arxiv.org/html/2603.22703) (safe-stoppability)
- [MLflow canary article](https://mlflow.org/articles/what-is-canary-deployment-ai) (canary)
- [HF blog on LeRobotDataset v3](https://huggingface.co/blog/lerobot-datasets-v3) (LeRobotDataset v3)
- [kindly.fyi blog on RLDS and LeRobot v3](https://www.kindly.fyi/blog/importing-and-exporting-robot-datasets-lerobot-v3-rlds-open-x-embodiment) (RLDS round trip)
- [Foxglove: RViz vs Foxglove vs Rerun](https://foxglove.dev/robotics/rviz-vs-foxglove-vs-rerun) and [Trossen robotics data pipeline tools](https://www.trossenrobotics.com/post/robotics-data-pipeline-tools-mcap-vs-lerobot-vs-openpi) (MCAP)
- [Ray Data docs](https://docs.ray.io/en/latest/data/data.html) (Ray Data)
- [mlai.qa comparison](https://mlai.qa/blog/prefect-vs-metaflow-vs-flyte-vs-airflow-mlops-2026/) (orchestration)
- [KDnuggets Python project setup 2026](https://www.kdnuggets.com/python-project-setup-2026-uv-ruff-ty-polars) (Python tooling)

## 7. Uncertainties and things that could not be verified

> **Plain words.** These points are open. Check each one before you rely on it.

| Claim | Why it is open |
|---|---|
| TRI Medium post | It returned HTTP 403. Search snippets and the LBM paper represent its content. They describe the same method (STEP, blind A/B). |
| RoboArena episode counts | The abstract reports ">600 pairwise episodes". The HTML body reports 4,284 episodes. The note quotes both. |
| RoboArena Bradley-Terry extension formula | The note paraphrases it from the fetched summary. Check it against Appendix B before you quote it verbatim. |
| MMRV formula | The note writes it from the SIMPLER paper as recalled. It matches the fetched description (margin-weighted rank violations, per-policy max, mean over policies). Verify the exact indicator form before use in a slide. |
| ACT chunk size and temporal-ensembling default | $`k = 100`$ at 50 Hz and the default $`m = 0.01`$ come from memory of the ACT paper. The note did not re-fetch them. Two secondary sources confirm the weight formula itself. |
| LIBERO protocol | Sources disagree between 50 rollouts per task and 10 seeds per task (100 per suite). Both conventions exist in the literature. |
| NVIDIA forum Thor and RTX 5090 numbers | They do not state the precision. They do not state whether the timings include preprocessing. Treat them as best-case kernel timings. |
| ISO 10218 / ISO/TS 15066 details | The note could not fetch the details (collaborative modes, force/pressure limits): 403. It mentions them as general knowledge only. It quotes no numeric limits. |
| lakeFS and DVC | The note could not fetch the pages. The dataset-versioning descriptions are general knowledge. The note labels them as such. |
| Low-level controller rates (500 to 1,000 Hz), watchdog timeouts, message-queue choices | They are general engineering practice. No specific vendor document is the source. |
| Agile Robots | Nothing in this note asserts any fact about the internal stack of Agile Robots. The assembly and force-torque emphasis is an inference from the job description. Label it "unverified" if you use it in the simulation. |
