# Simulation, synthetic data and sim-to-real for robot learning

> **In one sentence.** This note answers how simulation and generated data can train, robustify and evaluate robot policies for real robots.

| Item | Value |
|---|---|
| Topic | Simulation, synthetic data generation and sim-to-real for robot learning. Covered: synthetic and simulation-based data pipelines, real-to-sim-to-real, procedural task and scene generation, generative models as data, sim-based evaluation |
| Source | 28 web searches and about 32 page fetches. The fetches: arXiv HTML and abstract pages, project pages, NVIDIA press releases, MuJoCo docs, Stone Tao's Genesis benchmark critique. Companion note: [lecture L21 digest](lecture_L21_sim2real.md) (CMU 16-831 L21) |
| Compiled | September 2026 |
| Read this when | You prepare the "Data Generation" and "Model Evaluation" parts of the Senior Robotic Learning Engineer interview simulation |
| Search words | sim-to-real, sim2real, domain randomization, ADR, sysID, MimicGen, co-training, digital cousin, digital twin, Gaussian splatting, SimplerEnv, MMRV, DreamGen, Isaac Lab, MJWarp |

## At a glance

1. **Demo augmentation is the cheapest synthetic-data lever.**
   MimicGen turned fewer than 200 human demos into 50K+ demos across 18 tasks.
   See [section 1](#1-executive-summary) and [section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting).
2. **Co-train sim data with real data.**
   Task-aware sim data lifted average real success from 45.3% to 81.1%. Camera alignment matters, photorealism does not.
   See [section 2.2](#22-demonstration-augmentation-and-large-simulated-datasets).
3. **Digital cousins beat digital twins for training.**
   Cousins reached 90% against 25% zero-shot on cabinet opening. Twins still matter for evaluation.
   See [section 3.8](#38-digital-twins-vs-digital-cousins).
4. **Domain randomization approximates robust control.**
   Automatic domain randomization widens a range only where the policy already copes.
   See [section 3.2](#32-domain-randomization-dr-as-robust-control) and [section 3.3](#33-automatic-domain-randomization-adr).
5. **Judge a sim evaluation by its ranking of policies.**
   The mean maximum rank violation (MMRV) penalizes flipped orders. Visual matching reaches an MMRV of 0.056 in SimplerEnv.
   See [section 3.10](#310-sim-based-evaluation-metrics-simplerenv).
6. **Video world models are a new data source.**
   DreamGen labels generated robot videos with pseudo-actions. Physics alignment of 55 to 65% is the weak link.
   See [section 3.11](#311-video-world-models-as-data-dreamgen).
7. **Benchmark a simulator in your own scene.**
   The Genesis headline of 43M FPS fell to about 0.29M FPS in a corrected benchmark.
   See [section 2.1](#21-simulators-and-gpu-parallel-frameworks).
8. **Contact-rich manipulation transfers worse than locomotion.**
   The fix is representation, not only fidelity: depth, force direction, compliance.
   See [section 3.12](#312-sim-to-real-for-manipulation-vs-locomotion).

## Big picture

```mermaid
flowchart TD
    GAP["Reality gap between sim and real (section 3.1)"]
    GAP --> DR["Domain randomization approximates robust control (section 3.2)"]
    GAP --> ADAPT["Learning to adapt, like adaptive control (section 3.4)"]
    GAP --> HL["Higher-level policies over a controller (section 3.5)"]
    GAP --> SYSID["System identification (section 3.6)"]
    DR --> ADR["Automatic domain randomization (section 3.3)"]
    SYSID -->|"identify a range, then randomize"| DR
    SIM["Simulation in the data pipeline (section 1)"] --> MULT["Demo multiplier: MimicGen (section 3.7)"]
    SIM --> ROB["Robustness amplifier: RialTo, ACDC cousins (section 3.8)"]
    SIM --> EVAL["Evaluation oracle: SimplerEnv, MMRV (section 3.10)"]
    SIM --> VID["Bridge to generated video: DreamGen (section 3.11)"]
    ROB -->|"cousins are DR in asset space"| DR
    MULT --> INFRA["Same dataset, valuation and evaluation infrastructure"]
    ROB --> INFRA
    EVAL --> INFRA
    VID --> INFRA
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
  - [2.1 Simulators and GPU-parallel frameworks](#21-simulators-and-gpu-parallel-frameworks)
  - [2.2 Demonstration augmentation and large simulated datasets](#22-demonstration-augmentation-and-large-simulated-datasets)
  - [2.3 Procedural and generative task and scene generation](#23-procedural-and-generative-task-and-scene-generation)
  - [2.4 Domain randomization, ADR, system identification](#24-domain-randomization-adr-system-identification)
  - [2.5 Real-to-sim: digital twins, cousins, Gaussian splatting](#25-real-to-sim-digital-twins-cousins-gaussian-splatting)
  - [2.6 Sim-based evaluation](#26-sim-based-evaluation)
  - [2.7 Generative world and video models as data](#27-generative-world-and-video-models-as-data)
  - [2.8 Visual data augmentation with generative models](#28-visual-data-augmentation-with-generative-models)
  - [2.9 Contact-rich assembly sim-to-real](#29-contact-rich-assembly-sim-to-real)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 The reality gap, formally](#31-the-reality-gap-formally)
  - [3.2 Domain randomization (DR) as robust control](#32-domain-randomization-dr-as-robust-control)
  - [3.3 Automatic domain randomization (ADR)](#33-automatic-domain-randomization-adr)
  - [3.4 Learning to adapt (adaptive control) and privileged teacher-student](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student)
  - [3.5 Learning higher-level policies](#35-learning-higher-level-policies)
  - [3.6 System identification](#36-system-identification)
  - [3.7 Demo augmentation with MimicGen (SE(3) retargeting)](#37-demo-augmentation-with-mimicgen-se3-retargeting)
  - [3.8 Digital twins vs digital cousins](#38-digital-twins-vs-digital-cousins)
  - [3.9 Gaussian splatting for real-to-sim rendering](#39-gaussian-splatting-for-real-to-sim-rendering)
  - [3.10 Sim-based evaluation metrics (SimplerEnv)](#310-sim-based-evaluation-metrics-simplerenv)
  - [3.11 Video world models as data (DreamGen)](#311-video-world-models-as-data-dreamgen)
  - [3.12 Sim-to-real for manipulation vs locomotion](#312-sim-to-real-for-manipulation-vs-locomotion)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
- [5. Interview questions with answer hints](#5-interview-questions-with-answer-hints)
- [6. Sources list](#6-sources-list)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| (verify in paper) | The number comes from secondary sources. Check it in the paper before you quote it. |
| (verify ID) | The arXiv ID needs a check. Section 7 says that the author wrote it from memory. |
| unverified | Treat the claim as unverified. Section 7 gives the reason. |
| Section 7 | It flags each claim that the author read only from a secondary source. It also lists other claims that the author could not verify. |
| L21, L21 slide N | The CMU 16-831 lecture L21 deck and one of its slides. The [lecture L21 digest](lecture_L21_sim2real.md) covers it. |
| "text in double quotes" | The source's own words. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our restatement of the hints of a question. It adds no fact. |
| Q1 to Q26 | The interview questions of section 5, in the original order. |

The original describes its method:

- The author ran 28 web searches and about 32 page fetches in September 2026.
- The author cross-checked the numbers against the primary paper where possible.
- Section 7 flags anything that the author read only from a secondary source.
- The companion note, the [lecture L21 digest](lecture_L21_sim2real.md), covers the lecture framing in detail.
- This note adds the data-generation and evaluation literature.
- This note reuses the three-method taxonomy of the companion note:

| Method | Control analogue |
|---|---|
| Domain randomization | Robust control |
| Learning to adapt | Adaptive control |
| Higher-level policies | Abstraction |

| Goal | Read |
|---|---|
| Get the main results fast | [Section 1](#1-executive-summary), [section 4](#4-numbers-worth-remembering) |
| Prepare for the interview | [Section 5](#5-interview-questions-with-answer-hints), then [section 4](#4-numbers-worth-remembering) |
| Understand how to cross the reality gap | [Section 3.1](#31-the-reality-gap-formally) to [section 3.6](#36-system-identification), [section 3.12](#312-sim-to-real-for-manipulation-vs-locomotion) |
| Build a synthetic data pipeline or a sim evaluation | [Section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) to [section 3.11](#311-video-world-models-as-data-dreamgen), [section 2.1](#21-simulators-and-gpu-parallel-frameworks) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Reality gap | The difference between the simulator and the real world. | [Section 3.1](#31-the-reality-gap-formally) |
| Parametric mismatch | Some unknown parameter values make the simulator match the real dynamics. | [Section 3.1](#31-the-reality-gap-formally) |
| Non-parametric mismatch | No parameter values make the simulator match. Examples: cable drag, backlash. | [Section 3.1](#31-the-reality-gap-formally) |
| Performance gap | The difference between the return of a policy in sim and in the real world. | [Section 3.1](#31-the-reality-gap-formally) |
| Domain randomization | Train one policy over many random simulator parameters. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| Robust control | Control that optimizes the worst case over the parameters. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| Data augmentation | Perturb a fixed labeled dataset. The labels and the physics stay the same. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| Automatic domain randomization | A curriculum that widens a randomization range when the policy copes at its boundary. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| ADR entropy | The mean log width of the randomization ranges, in nats per dimension. The progress metric of ADR. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| Privileged teacher-student | A teacher learns with the true simulator state. A student learns to copy it from history or sensors. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| Learning to adapt | The policy infers the simulator parameters, or a latent, from its history. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| Higher-level policy | A learned policy that gives set-points or residuals to a model-based controller. | [Section 3.5](#35-learning-higher-level-policies) |
| System identification | Tune the simulator parameters until replayed rollouts match the real rollouts. | [Section 3.6](#36-system-identification) |
| Offline replay error | The error between real and simulated rollouts of the same action sequence. | [Section 3.6](#36-system-identification) |
| Demo augmentation | Generate many new demos from a few human demos. | [Section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| SE(3) transform | A rigid transform of a pose in 3D. | [Section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| Generation success rate | The share of generated episodes that succeed. Only those episodes stay in the data. | [Section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| Co-training | Training on a mix of sim data and real data. | [Section 2.2](#22-demonstration-augmentation-and-large-simulated-datasets) |
| Real-to-sim-to-real | Build a simulation from a scan of a real scene, train in it, then deploy on the real robot. | [Section 2.5](#25-real-to-sim-digital-twins-cousins-gaussian-splatting) |
| Digital twin | A simulated copy of one real scene. | [Section 3.8](#38-digital-twins-vs-digital-cousins) |
| Digital cousin | A simulated scene with the geometric and semantic affordances of the real scene, but not the exact instance. | [Section 3.8](#38-digital-twins-vs-digital-cousins) |
| Gaussian splatting | A scene made of many anisotropic Gaussians with opacity and color, rasterized in real time. | [Section 3.9](#39-gaussian-splatting-for-real-to-sim-rendering) |
| Visual matching | Make the sim scene look like the real one: green-screen background, baked textures, averaged arm colors. | [Section 2.6](#26-sim-based-evaluation) |
| Variant aggregation | Heavy visual randomization in a sim evaluation. | [Section 1](#1-executive-summary) |
| Rank violation | A pair of policies whose order flips between sim and real, weighted by the real margin. | [Section 3.10](#310-sim-based-evaluation-metrics-simplerenv) |
| Sim-to-real correlation coefficient | The survey's name for the Pearson correlation between sim and real performance. | [Section 3.10](#310-sim-based-evaluation-metrics-simplerenv) |
| Neural trajectory | A generated video with pseudo-actions, used as training data. | [Section 3.11](#311-video-world-models-as-data-dreamgen) |
| Pseudo-action | An action label that a model infers from two consecutive video frames. | [Section 3.11](#311-video-world-models-as-data-dreamgen) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`M_{\text{real}}`$, $`M_{\text{sim}}(e)`$ | The real and the simulated MDP. | [Section 3.1](#31-the-reality-gap-formally) |
| $`S`$, $`A`$ | The states and the actions of the MDP. | [Section 3.1](#31-the-reality-gap-formally) |
| $`r`$ | The reward. In sections 1, 3.10 and 4 it is the Pearson correlation. | [Section 3.1](#31-the-reality-gap-formally) |
| $`P`$, $`O`$ | The transition model and the observation model. | [Section 3.1](#31-the-reality-gap-formally) |
| $`e`$ | The simulator parameters: mass, friction, gains, delays, textures, lighting. | [Section 3.1](#31-the-reality-gap-formally) |
| $`e^*`$ | The parameter value that makes the simulator match the real system. | [Section 3.1](#31-the-reality-gap-formally) |
| $`G_{\text{dyn}}`$, $`G_{\text{perc}}`$, $`G_{\text{perf}}`$ | The dynamics gap, the perception gap and the performance gap. | [Section 3.1](#31-the-reality-gap-formally) |
| $`D`$ | A divergence between two distributions. | [Section 3.1](#31-the-reality-gap-formally) |
| $`J_{\text{sim}}(\pi)`$, $`J_{\text{real}}(\pi)`$ | The return of the policy $`\pi`$ in sim and in the real world. | [Section 3.1](#31-the-reality-gap-formally) |
| $`p(e)`$ | The randomization distribution of the parameters. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| $`\theta`$, $`\theta^*`$ | The policy parameters and the optimal policy parameters. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| $`\tau`$ | A trajectory. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| $`\gamma`$ | The discount factor. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| $`U(a, b)`$ | A uniform distribution between $`a`$ and $`b`$. | [Section 3.2](#32-domain-randomization-dr-as-robust-control) |
| $`\lambda_i`$ | The randomized parameter $`i`$. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`\phi_i^L`$, $`\phi_i^H`$ | The lower and the upper bound of parameter $`i`$. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`d`$ | The number of randomized parameters. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`p_b`$ | The probability of boundary sampling. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`\mathcal{D}_i^{L \text{ or } H}`$ | The performance buffer of one boundary of parameter $`i`$. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`m`$ | The buffer size. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`\bar{p}`$ | The mean performance in a buffer. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`t_L`$, $`t_H`$ | The lower and the upper performance threshold. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`\Delta`$ | The step of a boundary change. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`H(\phi)`$ | The ADR entropy. | [Section 3.3](#33-automatic-domain-randomization-adr) |
| $`\pi(x, e)`$ | The teacher policy, with the true $`e`$. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`\pi_s(x, H_t)`$ | The student policy, with the history. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`x`$ | The input of the policy. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`H_t`$ | The history of the last $`N`$ observations and actions. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`o_t`$, $`a_t`$ | The observation and the action at step $`t`$. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`N`$ | The history length. In section 3.10 it is the number of policies. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`z`$, $`\hat{z}`$ | A latent and its estimate. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`\hat{d}`$ | The estimated disturbance. | [Section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student) |
| $`\pi_m`$, $`\pi_{\text{RL}}`$ | The model-based controller and the RL policy. | [Section 3.5](#35-learning-higher-level-policies) |
| $`x^{\text{real}}_t`$, $`x^{\text{sim}}_t(e)`$ | The real and the simulated state at step $`t`$. | [Section 3.6](#36-system-identification) |
| $`L_{\text{sysid}}`$, $`L_{\text{transl}}`$, $`L_{\text{rot}}`$ | The system identification loss and its translation and rotation parts. | [Section 3.6](#36-system-identification) |
| $`\tau_1, \dots, \tau_K`$ | The segments of a source demo. | [Section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| $`T_{\text{obj}}^{\text{src}}`$, $`T_{\text{obj}}^{\text{new}}`$ | The object pose in the source demo and in the new scene. | [Section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| $`R_i`$, $`R_{S,i}`$ | The real and the simulated success of policy $`i`$. | [Section 3.10](#310-sim-based-evaluation-metrics-simplerenv) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| 3DGS | 3D Gaussian splatting |
| ADR | automatic domain randomization |
| AR | autoregressive |
| BC | behavior cloning |
| CAD | computer-aided design |
| CPU | central processing unit |
| DAgger | Dataset Aggregation |
| demo | demonstration |
| DR | domain randomization |
| DSL | domain-specific language |
| env, envs | environment, environments |
| FPS | frames per second |
| GPU | graphics processing unit |
| GUI | graphical user interface |
| IDM | inverse dynamics model |
| IL | imitation learning |
| LLM | large language model |
| LoRA | low-rank adaptation |
| LSTM | long short-term memory |
| MDP | Markov decision process |
| MMRV | mean maximum rank violation |
| MPC | model predictive control |
| npd | nats per dimension |
| PD | proportional-derivative |
| PPO | Proximal Policy Optimization |
| QP | quadratic program |
| RGB | red-green-blue |
| RGBD | RGB plus depth |
| RL | reinforcement learning |
| SDF | signed distance field |
| SDG | synthetic data generation |
| sim | simulation |
| SRCC | sim-to-real correlation coefficient |
| sysID, system ID | system identification |
| TCN | temporal convolutional network |
| teleop | teleoperation |
| URDF | Unified Robot Description Format |
| USD | Universal Scene Description |
| VarAgg | variant aggregation |
| VisMatch | visual matching |
| VLA | vision-language-action |
| VLM | vision-language model |
| WFM | world foundation model |

## 1. Executive summary

> **Plain words.** Simulation can multiply demos, make policies more robust, judge policies and connect to generated video. The 10 points below give the key results.

1. **Demo augmentation.** It is the cheapest, most proven synthetic-data lever for imitation learning.
   - MimicGen turned fewer than 200 human demos into 50K+ demos across 18 tasks. It re-targets object-centric trajectory segments with SE(3) transforms.
   - DexMimicGen extended MimicGen to bimanual and dexterous robots. It turned 60 source demos into 21K.
   - DexMimicGen gains: more than 70 percentage points on average on 9 tasks. Real can-sorting went from 0% to 90%.
   - RoboCasa scaling curve: 28.8% with 50 human demos/task, 47.6% with 3,000 generated demos/task. This is the number to quote.
2. **Co-training.** Sim data helps real robots most when it is co-trained with real data and aligned in task and camera. It does not help most when it is photorealistic.
   - The 2025 co-training recipe reports +38% average real-world success (45.3% to 81.1%).
   - The gain comes from adding "task-aware digital cousin" sim data.
   - The best mixing ratio is about 99% sim.
   - Camera-pose misalignment costs 10 to 25 points.
   - The paper explicitly finds that photorealism is not critical.
3. **Cousins versus twins.** Digital cousins beat digital twins for robustness.
   - ACDC turns a single red-green-blue (RGB) image into an interactive scene from BEHAVIOR-1K assets. It uses GPT-4o, GroundedSAM, DepthAnything and DINOv2 matching.
   - Zero-shot sim-to-real on cabinet opening: 90% for cousins, 25% for twins.
   - The reason: cousins train the policy on a distribution, not on a point estimate.
4. **Real-to-sim-to-real.** For robustification it is practical at about 15 minutes of scan and graphical user interface (GUI) work for each scene.
   - The RialTo pipeline starts with a Polycam scan. Then it builds an articulated twin in Isaac Sim.
   - Next comes the "inverse distillation" of 15 real demos. Then PPO (Proximal Policy Optimization) trains a privileged teacher. A point-cloud student follows.
   - Behavior cloning (BC) reaches 10% to 40% robustness. RialTo reaches 91% under pose randomization, 77% under distractors and 75% under disturbances.
   - The cost is about 2 GPU-days (graphics processing unit days) for each task.
5. **Domain randomization and ADR.** Domain randomization (DR) is an approximation of robust control. Automatic domain randomization (ADR) is a curriculum on the randomization range.
   - OpenAI's ADR expands the bounds of a parameter when the performance at the boundary exceeds a threshold.
   - The entropy of the range distribution is the progress metric.
   - The resulting policy solved a fully scrambled Rubik's cube 20% of the time. It solved half-scrambles 60% of the time.
   - This came after about 13,000 simulated years.
   - Manually tuned DR achieved 0% on the full scramble.
6. **Sim-based evaluation.** It is credible if you measure ranking consistency, not only success rate.
   - SimplerEnv (CoRL 2024) introduced MMRV (mean maximum rank violation). Lower is better. It reports MMRV alongside the Pearson coefficient $`r`$.
   - "Visual matching" uses a green-screen real background, baked textures and PD (proportional-derivative) system identification. On Google-Robot tasks it reaches MMRV 0.056 and $`r = 0.924`$.
   - Heavy visual randomization ("variant aggregation") reaches MMRV 0.143 and $`r = 0.778`$.
7. **Video world models.** They are now a real data source, with known caveats.
   - DreamGen fine-tunes WAN 2.1 with LoRA (low-rank adaptation) on 2,884 GR1 trajectories.
   - It generates "neural trajectories" with pseudo-actions from an inverse dynamics model (IDM).
   - Real humanoid success on new behaviors went from 0% to 43.2% in seen environments and to 28.5% in unseen environments.
   - Scaling is log-linear in the number of neural trajectories.
   - The cost was 54 hours on 1,500 L40 GPUs for 240K samples.
   - NVIDIA productized DreamGen as GR00T-Dreams. GR00T N1 became N1.5 after retraining in 36 hours, instead of about 3 months of collection.
8. **Simulator throughput.** Benchmark each throughput claim in your own contact-rich, rendered scene.
   - The Genesis headline is 43M FPS (frames per second). It came from a minimal Franka scene with one action and then idling, self-collision off and one substep.
   - A corrected benchmark gave about 0.29M FPS. It found Genesis 3 to 10x slower than ManiSkill3 on cube picking.
   - With cameras, Genesis dropped to about 10x real time. Isaac Lab and ManiSkill3 reach about 1,000x.
   - ManiSkill3 reports 30K+ FPS RGBD (RGB plus depth) on an RTX 4090. It uses 2 to 3x less GPU memory than Isaac Lab.
   - MJWarp (MuJoCo on NVIDIA Warp) reports up to 152x (locomotion) and 313x (manipulation) over MJX.
   - MJWarp now backs both MJX and NVIDIA's Newton engine.
9. **Contact-rich manipulation.** It transfers worse than locomotion. The fix is representation, not only fidelity.
   - The 2026 Annual Reviews survey recommends these measures:
     - depth or keypoints over RGB
     - velocity control over position control
     - quasi-static regimes
     - asymmetric actor-critic plus distillation
     - monitoring the sim-to-real correlation coefficient (SRCC)
   - IndustReal shows that peg, gear and connector insertion with reinforcement learning (RL) transfers with 80% to 100% real success.
   - This holds when the simulator models contact and the policy uses force-aware control.
10. **Pipeline takeaway for the role.** Treat simulation as four things:
    - (a) a demo multiplier (MimicGen-style)
    - (b) a robustness amplifier (RialTo/ACDC-style RL or cousin diversity)
    - (c) an evaluation oracle (SimplerEnv-style with MMRV tracking)
    - (d) a bridge to generative video data

    Wire each of the four into the same dataset, valuation and evaluation infrastructure.
    The reason: the model stage then measures the effect of each decision at the collection stage.
    Examples of such decisions: camera pose, object diversity.

## 2. Key facts with source URLs

> **Plain words.** The simulators, datasets and papers of the field. Each block gives the key facts and the links.

### 2.1 Simulators and GPU-parallel frameworks

> **Plain words.** The simulation engines and frameworks. Many of them run many simulations in parallel on a GPU.

#### Isaac Sim 5.0 and Isaac Lab 2.2 (SIGGRAPH, Aug 2025)

| Feature | Fact |
|---|---|
| Extensions | Open-sourced on GitHub |
| NuRec and 3DGUT | 3D Gaussian reconstruction, exported to USD (Universal Scene Description) |
| Replicator writer | Optimized as Cosmos Transfer input |
| Also in the release | MobilityGen |
| Also in the release | OmniSensor USD schema for RTX sensors |
| Actuator model | Joint-friction model built with Hexagon Robotics and maxon "for simulation-to-real parity" |
| Isaac Lab 2.2 | Adds GR00T-Mimic bimanual synthetic motion generation |
| Isaac Lab 2.2 | Adds Fabric integration |
| Isaac Lab 2.2 | Adds an open policy-evaluation framework with Lightwheel |

**Source.** [NVIDIA developer blog](https://developer.nvidia.com/blog/isaac-sim-and-isaac-lab-are-now-available-for-early-developer-preview/)

#### Isaac Lab paper (Nov 2025)

- The paper is arXiv 2511.04831. Isaac Lab is the successor to Isaac Gym and Orbit.
- Features: GPU-parallel physics, photorealistic rendering, actuator models, multi-frequency sensors, data collection, multi-agent envs.
- Plan: "upcoming integration with the differentiable, GPU-accelerated Newton physics engine".
- The GitHub repository has a 3.0 beta in 2026.

**Source.** [arXiv 2511.04831](https://arxiv.org/abs/2511.04831), [IsaacLab on GitHub](https://github.com/isaac-sim/IsaacLab)

#### Omniverse Replicator

- Replicator has tutorials for synthetic data generation (SDG).

**Source.** [Replicator scene-based SDG tutorial](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/replicator_tutorials/tutorial_replicator_scene_based_sdg.html)

#### MuJoCo MJX, MJWarp and Newton

| Item | Fact |
|---|---|
| MJX | JAX port. Autodiff, multi-device. |
| MJWarp origin | Warp implementation by DeepMind and NVIDIA |
| MJWarp precision | Single precision |
| MJWarp determinism | Non-deterministic on GPU |
| MJWarp autodiff | No autodiff |
| MJWarp rendering | Batch rendering, including Gaussian splats |
| MJWarp assets | Per-world asset randomization |
| Docs advice | MJWarp for at least 2048 worlds |
| Docs advice | MJX for autodiff |
| Docs advice | Classic C MuJoCo for real-time model predictive control (MPC) and teleop |
| README claim | Up to 152x (locomotion) and 313x (manipulation) over MJX on an RTX 4090 |
| Newton | From NVIDIA, DeepMind and Disney Research. It uses MJWarp as a primary solver. |

**Source.** [MJWarp docs](https://mujoco.readthedocs.io/en/latest/mjwarp/), [mujoco_warp on GitHub](https://github.com/google-deepmind/mujoco_warp), [Newton docs](https://newton-physics.github.io/newton/)

#### ManiSkill3 (ICLR 2025)

| Fact | Value |
|---|---|
| Base | SAPIEN-based, GPU-parallel simulation and rendering |
| Speed | "up to 30,000+ FPS" RGBD and segmentation on an RTX 4090 |
| Memory | Cartpole with 128 envs uses 4.4 GB, against 14.1 GB for Isaac Lab |
| Heterogeneous simulation | Different objects and articulations in each env |
| Task domains | 12 |
| Real2sim | Ships SIMPLER real2sim envs |
| Correlation | Reports 0.9284 on Octo/RT-1-X |

**Source.** [arXiv 2410.00425](https://arxiv.org/abs/2410.00425), [ManiSkill on GitHub](https://github.com/haosulab/ManiSkill)

#### Genesis

| Fact | Value |
|---|---|
| Headline | "43M FPS on an RTX 4090" |
| Headline scene | A minimal Franka scene |
| Corrected benchmark | About 0.29M FPS (150x lower), by ManiSkill author Stone Tao |
| Why the headline was too high | The original took one action, then idled more than 90% of the time |
| Why the headline was too high | The original also had self-collisions disabled and 1 physics substep |
| Cube picking | Genesis was 3 to 10x slower than ManiSkill3 |
| With cameras enabled | About 10x real time, against about 1,000x for Isaac Lab and ManiSkill3 |

**Source.** [Stone Tao on Substack](https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is), [GitHub issue 181](https://github.com/Genesis-Embodied-AI/genesis-world/issues/181)

#### Habitat 3.0 (Meta)

- Habitat 3.0 is a simulator for humanoid avatars and robots.
- Tasks: Social Rearrangement and Social Navigation.
- Policies collaborate with unseen humanoids and humans.

**Source.** [arXiv 2310.13724](https://arxiv.org/abs/2310.13724)

#### BEHAVIOR-1K and OmniGibson

- 1,000 everyday activities, taken from a human survey.
- 50 scenes and 9,000+ annotated objects.
- Rigid, deformable and liquid simulation.

**Source.** [arXiv 2403.09227](https://arxiv.org/abs/2403.09227)

### 2.2 Demonstration augmentation and large simulated datasets

> **Plain words.** Methods that turn a few human demos into many, and the datasets that result.

#### MimicGen (CoRL 2023)

| Fact | Value |
|---|---|
| Scale | Fewer than 200 human demos became 50K+ demos on 18 tasks |
| Method | See [section 3.7](#37-demo-augmentation-with-mimicgen-se3-retargeting) |
| Other robots | 10 Panda demos became 1,000 demos for Sawyer, IIWA and UR5e |
| Quality | 200 generated and 200 human demos give comparable BC performance on Square D0 |
| Real robot | A real coffee task from 100 generated demos |

**Limit.** MimicGen needs object poses. It handles rigid objects only. The generation success rate varies.

**Source.** [arXiv 2310.17596](https://arxiv.org/abs/2310.17596), [MimicGen project page](https://mimicgen.github.io/)

#### DexMimicGen (ICRA 2025)

| Fact | Value |
|---|---|
| Scale | 60 source demos became 21K demos on 9 tasks and 3 embodiments |
| Embodiments | Dual Panda with grippers, dual Panda with dexterous hands, Fourier GR-1 |
| Subtask types | Parallel, coordination, sequential |
| Gains | More than 70 points on average |
| Real can sorting | 0% (4 source demos) to 90% (40 generated demos) on a GR-1 with Inspire hands |

**Source.** [arXiv 2410.24185](https://arxiv.org/abs/2410.24185), [DexMimicGen project page](https://dexmimicgen.github.io/)

#### RoboCasa (RSS 2024)

| Fact | Value |
|---|---|
| Scenes | 120 kitchen scenes |
| Objects | 2,509 objects in 153 categories (mostly text-to-3D) |
| Tasks | 100 tasks: 25 atomic and 75 composite tasks guided by a large language model (LLM) |
| Trajectories | 100K+ trajectories (1,250 human + MimicGen-generated) |
| Numbers | Scaling and real co-training numbers are in [section 4](#4-numbers-worth-remembering) |
| Composite tasks | 0% to 12% success |

**Source.** [arXiv 2406.02523](https://arxiv.org/abs/2406.02523), [robocasa.ai](https://robocasa.ai/)

#### RoboCasa365 (Feb 2026)

- 365 tasks, 2,500+ scenes, 2,200+ hours of demos.

**Source.** [arXiv 2603.04356](https://arxiv.org/abs/2603.04356)

#### Sim-and-Real Co-Training (2025)

| Fact | Value |
|---|---|
| Real demos | 50 for each task (Panda) or 20 (GR-1) |
| Sim demos | 10K MimicGen / 1K DexMimicGen demos for each task |
| Sim data source | "task-aware digital cousins" built in RoboCasa |
| Gain | +38% average real success |
| Best ratio | About 99% sim |
| What matters | Camera alignment and sim volume |
| What does not matter | Photorealism |

The numbers are in [section 4](#4-numbers-worth-remembering).

**Source.** [arXiv 2503.24361](https://arxiv.org/abs/2503.24361)

#### NVIDIA GR00T blueprint (GTC, Mar 2025)

- 780,000 synthetic trajectories ("6,500 hours, or nine continuous months, of human demonstration data").
- NVIDIA generated them in 11 hours.
- Combining synthetic and real data improved GR00T N1 by 40% against real data only.

**Source.** [NVIDIA newsroom](https://nvidianews.nvidia.com/news/nvidia-isaac-gr00t-n1-open-humanoid-robot-foundation-model-simulation-frameworks)

### 2.3 Procedural and generative task and scene generation

> **Plain words.** Programs and language models that build new tasks, scenes and objects for the simulator.

#### RoboGen (ICML 2024)

- It runs a propose-generate-learn cycle.
- An LLM proposes tasks and populates scenes from asset databases.
- The LLM decomposes each task into subtasks. It picks RL, motion planning or trajectory optimization for each subtask.
- It is simulation only. There is no real-robot deployment.

**Source.** [arXiv 2311.01455](https://arxiv.org/abs/2311.01455)

#### GenSim (ICLR 2024)

- About 10 seed tasks became 100+ LLM-written Ravens/CLIPort tasks.
- Modes: goal-directed and exploratory.
- Multitask policies pretrained on generated tasks transfer better to unseen long-horizon real tasks (+25% over baselines).
- Limit: pick-and-place only.

**Source.** [arXiv 2310.01361](https://arxiv.org/abs/2310.01361), [GenSim project page](https://gen-sim.github.io/)

#### Infinigen Indoors (CVPR 2024)

- Blender procedural indoor assets.
- A constraint domain-specific language (DSL) and a solver for the layout.
- Export to Omniverse and Unreal.

**Source.** [arXiv 2406.11824](https://arxiv.org/abs/2406.11824)

#### Infinigen-Sim (2025)

- Procedural generators for 12 articulated categories.
- The assets carry physical properties and export to robotics simulators.
- Uses: segmentation, RL generalization and sim-to-real imitation learning (IL).

**Source.** [arXiv 2505.10755](https://arxiv.org/abs/2505.10755)

#### URDFormer and Real2Code

- One approach predicts a URDF (Unified Robot Description Format) file from an image.
  - It uses a transformer with synthetic image-URDF pairs as training data.
  - It works from a single view and gives coarse articulation parameters.
- The other approach uses LLM code generation for articulated objects.

**Source.** [URDFormer, arXiv 2405.11656](https://arxiv.org/abs/2405.11656), [Real2Code, arXiv 2406.08474](https://arxiv.org/abs/2406.08474)

### 2.4 Domain randomization, ADR, system identification

> **Plain words.** Papers that make a policy survive the gap by varying the simulator, and papers that measure the gap.

#### Tobin et al. (2017)

- An object detector trained only on randomized non-realistic renders localizes to about 1.5 cm on the real robot.

**Source.** [arXiv 1703.06907](https://arxiv.org/abs/1703.06907)

#### Peng et al. (2018)

- Dynamics randomization. A Fetch arm pushes a puck.
- The policies transfer without real training.

**Source.** [arXiv 1710.06537](https://arxiv.org/abs/1710.06537)

#### OpenAI Rubik's cube and ADR (2019)

| Fact | Value |
|---|---|
| Real success | 20% full-scramble and 60% half-scramble, against 0% for manual DR |
| Training | About 13,000 simulated years |
| Robustness | Robust to a rubber glove, tied fingers, a blanket and pokes, without training on them |
| Policy | A recurrent policy shows emergent meta-learning |

**Source.** [arXiv 1910.07113](https://arxiv.org/abs/1910.07113), [HTML version on ar5iv](https://ar5iv.labs.arxiv.org/html/1910.07113)

#### Learning to walk in minutes (Rudin et al., CoRL 2021)

- Thousands of ANYmal instances run on one GPU.
- A flat-terrain policy takes less than 4 min. An uneven-terrain policy takes about 20 min.

**Source.** [PMLR v164](https://proceedings.mlr.press/v164/rudin22a.html)

#### RMA (2021)

- RMA uses a base policy and an adaptation module. The module regresses a latent from the proprioceptive history.
- Secondary sources cite 73.5% success. The privileged expert has 76.2%. The policy without adaptation has 52.1%. (verify in paper)

**Source.** [arXiv 2107.04034](https://arxiv.org/abs/2107.04034)

#### Reality gap survey (Annual Reviews 2026)

- The survey is arXiv 2510.20808.
- Taxonomy of gap sources: dynamics, perception and sensing, actuation and control, system design.
- Two kinds of solution: "reduce the gap" and "overcome the gap".
- Metrics: SRCC and offline replay error.
- It gives a practitioner recipe and pitfalls.

**Source.** [arXiv 2510.20808](https://arxiv.org/abs/2510.20808)

### 2.5 Real-to-sim: digital twins, cousins, Gaussian splatting

> **Plain words.** Methods that turn a real scene into a simulated one.

#### RialTo (2024)

| Fact | Value |
|---|---|
| Twin source | Isaac Sim twin from Polycam, ARCode or NeRFStudio scans |
| GUI | Separates objects and adds joints. About 14 min 40 s of active work in the user study. |
| Real demos | 15 for each task |
| Method | Inverse distillation. A PPO privileged teacher, then a point-cloud student. |
| Tasks | 8: dish rack, book shelf, mug shelf, drawer, cabinet, toaster, cup-to-trash, sink-to-rack |
| Results | BC 0% to 40%, against RialTo 75% to 91% under perturbations |
| Cost | About 2 GPU-days for each task |
| Limit | Rigid and articulated objects only. Quasi-static only. |

**Source.** [arXiv 2403.03949](https://arxiv.org/abs/2403.03949), [RialTo project page](https://real-to-sim-to-real.github.io/RialTo/)

#### ACDC (CoRL 2024)

- See the summary in [section 1](#1-executive-summary).
- 10,000 programmatic sim demos.
- Cousin policies degrade gracefully with the DINOv2 distance to the real cabinet. Twin policies collapse.

**Source.** [arXiv 2410.07408](https://arxiv.org/abs/2410.07408), [digital-cousins project page](https://digital-cousins.github.io/)

#### SplatSim (2024)

- Gaussian splats serve as the rendering primitive on top of a physics simulator.
- Zero-shot real success: 86.25% on average. Policies trained on real data reach 97.5%.
- Related work: RL-GSBridge, and soft-body real-to-sim evaluation with splats.

**Source.** [SplatSim, arXiv 2409.10161](https://arxiv.org/abs/2409.10161), [RL-GSBridge, arXiv 2409.20291](https://arxiv.org/abs/2409.20291), [soft-body evaluation, arXiv 2511.04665](https://arxiv.org/abs/2511.04665)

### 2.6 Sim-based evaluation

> **Plain words.** Using the simulator to predict how policies do in the real world.

#### SimplerEnv and SIMPLER (CoRL 2024)

| Fact | Value |
|---|---|
| Scale | More than 1,500 paired sim and real evaluations |
| Setups | Google Robot and WidowX/Bridge |
| Policies | RT-1 (three checkpoints), RT-1-X, RT-2-X, Octo-Base, Octo-Small |
| Visual matching | Green-screen real background, texture baking, averaged arm colors |
| System identification | PD system identification (simulated annealing, 3 rounds) against real trajectories |
| MMRV and Pearson, pick coke can | 0.031 and 0.976 |
| MMRV and Pearson, move near | 0.111 and 0.855 |
| MMRV and Pearson, open/close drawer | 0.027 and 0.942 |
| Correct prediction | Octo-Base is more texture-sensitive than RT-1-X |

**Limit.** The limitations: rigid objects, fixed cameras, no shadows, manual asset curation.

**Source.** [arXiv 2405.05941](https://arxiv.org/abs/2405.05941), [SimplerEnv project page](https://simpler-env.github.io/), [SimplerEnv on GitHub](https://github.com/simpler-env/SimplerEnv)

#### Related 2025 real-to-sim evaluation

- REALM benchmark: [arXiv 2512.19562](https://arxiv.org/abs/2512.19562).
- AutoEval (autonomous real-world evaluation): [arXiv 2503.24278](https://arxiv.org/abs/2503.24278).

### 2.7 Generative world and video models as data

> **Plain words.** Video generators that make new robot experience.

#### Cosmos WFM platform (Jan 2025)

- Parts: curation pipeline, tokenizers, guardrails.
- Diffusion world foundation models (WFMs): 7B and 14B. Autoregressive WFMs: 4B and 12B.
- Data: 20M hours of video became 100M clips.
- The weights are open.

**Source.** [arXiv 2501.03575](https://arxiv.org/abs/2501.03575)

#### Cosmos Predict, Transfer and Reason (Mar 2025)

- Transfer maps segmentation, depth, lidar, pose and edge conditioning to photoreal video (sim-to-photoreal SDG).
- Listed adopters include 1X, Agility, Figure, Skild AI, Waabi.

**Source.** [NVIDIA newsroom](https://nvidianews.nvidia.com/news/nvidia-announces-major-release-of-cosmos-world-foundation-models-and-physical-ai-data-tools)

#### DreamGen and GR00T-Dreams (May 2025)

| Fact | Value |
|---|---|
| Result | 22 new verbs in 10 new environments, from single-task, single-environment teleop data |
| DreamGen Bench, RoboCasa | Instruction following 77.1%, physics alignment 55.3% |
| DreamGen Bench, GR1 | Instruction following 72.3%, physics alignment 64.9% |
| Model of the bench scores | Fine-tuned WAN 2.1 |
| N1 to N1.5 | 36 h |

**Source.** [arXiv 2505.12705](https://arxiv.org/abs/2505.12705), [NVIDIA DreamGen page](https://research.nvidia.com/labs/gear/dreamgen), [gr00t-dreams on GitHub](https://github.com/nvidia/gr00t-dreams), [The Robot Report](https://www.therobotreport.com/nvidia-cloud-robot-computing-platforms-physical-ai-humanoid-development/)

#### UniSim (ICLR 2024)

- An action-conditioned and text-conditioned video diffusion model.
- Training data: internet video, robotics data and navigation data.
- A vision-language model (VLM) planner and a low-level policy train purely in the learned simulator. They transfer zero-shot to a real robot.
- Limitations: hallucination and compute.

**Source.** [arXiv 2310.06114](https://arxiv.org/abs/2310.06114)

#### RoboDreamer

- A compositional video world model, factorized by language primitives.
- It targets unseen object and action combinations.
- The arXiv ID needs a check (verify ID).

**Source.** [arXiv 2404.12377](https://arxiv.org/abs/2404.12377)

#### Genie 3 (Aug 2025)

- Real-time interactive worlds at 24 fps and 720p, with consistency over minutes.
- SIMA 2 trained inside Genie worlds (Nov 2025).

**Source.** [DeepMind blog](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/)

### 2.8 Visual data augmentation with generative models

> **Plain words.** Edit the pictures of existing demos so that one demo looks like many.

#### ROSIE (2023)

- OWL-ViT gives open-vocabulary masks.
- Imagen Editor inpaints new objects, backgrounds and distractors into RT-1 episodes. The actions stay unchanged.
- The policies solve unseen tasks. They are more robust to distractors.

**Source.** [arXiv 2302.11550](https://arxiv.org/abs/2302.11550)

#### GenAug (2023)

- RGBD augmentation: distractors, textures, object classes, table and background.
- It preserves depth, so the labels stay valid.
- It uses 10 demos and gives +40% generalization.
- Fetch drawer closing: 60%, against 1% on 100 unseen backgrounds.

**Source.** [arXiv 2302.06671](https://arxiv.org/abs/2302.06671), [GenAug project page](https://genaug.github.io/)

#### CACTI (2022)

- A 4-stage framework: collect, augment, represent, imitate.
- One policy for 10 real kitchen tasks.
- 18 sim tasks times 100 layouts.

**Source.** [arXiv 2212.05711](https://arxiv.org/abs/2212.05711)

### 2.9 Contact-rich assembly sim-to-real

> **Plain words.** Work that moves assembly skills with much contact, such as insertion, from simulation to real robots.

This group is the most relevant to precision assembly.

#### IndustReal (RSS 2023)

- RL in Isaac Gym with simulation-aware policy updates, signed-distance-field (SDF) rewards and sampling-based curricula.
- The robot detects, grasps, transports and inserts end to end on real hardware, without adaptation.
- The numbers are in [section 4](#4-numbers-worth-remembering).
- AutoMate and IndustReal also exist in Isaac Lab.

**Source.** [arXiv 2305.17110](https://arxiv.org/abs/2305.17110), [NVIDIA blog on assembly in Isaac Lab](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/)

#### TRANSIC (CoRL 2024)

- A sim policy plus human online correction gives a residual policy.
- The task is the FurnitureBench square table. It has four phases: Stabilize, Reach-and-Grasp, Insert, Screw.

**Source.** [arXiv 2405.10315](https://arxiv.org/abs/2405.10315)

#### Direction Matters (2026)

- Force direction serves as a dynamics-invariant feature. The reason: simulated force magnitudes are unreliable.

**Source.** [arXiv 2602.14174](https://arxiv.org/abs/2602.14174)

## 3. Concepts explained

> **Plain words.** The ideas behind the facts of section 2, one idea for each subsection.

### 3.1 The reality gap, formally

**Source.** The L21 deck ([lecture L21 digest](lecture_L21_sim2real.md)) and the 2026 reality-gap survey.

> **Plain words.** The simulator is a copy of the world with errors. The reality gap measures how large the errors are.

**Rule.** Write the real and the simulated Markov decision process (MDP) like this:

```math
\begin{aligned}
M_{\text{real}} &= (S, A, P_{\text{real}}, O_{\text{real}}, r)
\\ M_{\text{sim}}(e) &= (S, A, P_{\text{sim}}(\cdot \mid e), O_{\text{sim}}(\cdot \mid e), r)
\end{aligned}
```

| Symbol | Meaning |
|---|---|
| $`e`$ | The simulator parameters: mass, friction, gains, delays, textures, lighting. |
| $`P`$ | The transition model. |
| $`O`$ | The observation model. |

Following the L21 deck, there are two kinds of mismatch:

| Mismatch | Meaning | Examples |
|---|---|---|
| **Parametric** | $`P_{\text{sim}}(\cdot \mid e^*) \approx P_{\text{real}}`$ holds for some $`e^*`$ that you do not know. | |
| **Non-parametric** | No $`e`$ makes the two models equal. | Unmodeled aerodynamics, cable drag, deformables, backlash. |

**Gaps in the 2026 survey.** The survey defines three gaps.

- The dynamics gap:

```math
G_{\text{dyn}} = \mathbb{E}\left[ D\left( P_{\text{real}}(\cdot \mid s, a) \,\Vert\, P_{\text{sim}}(\cdot \mid s, a) \right) \right]
```

- The perception gap $`G_{\text{perc}}`$, defined over the observation models.
- The performance gap, defined next.

```math
G_{\text{perf}} = \lvert J_{\text{sim}}(\pi) - J_{\text{real}}(\pi) \rvert
```

**Why it matters.** In practice you want a low $`G_{\text{perf}}`$.
For evaluation, you want a high correlation of $`J_{\text{sim}}`$ and $`J_{\text{real}}`$ across policies.

### 3.2 Domain randomization (DR) as robust control

> **Plain words.** Train in many slightly different simulators. The policy then copes with the real one.

**Idea.** Randomize $`e \sim p(e)`$. Train one policy without access to $`e`$.

```math
\theta^* = \arg\max_\theta \; \mathbb{E}_{e \sim p(e)} \, \mathbb{E}_{\tau \sim p(\tau \mid \theta, e)} \left[ \sum_t \gamma^t r_t \right]
```

**Why it is robust control.** The rule optimizes the expected return over $`p(e)`$.
Classical robust control is worst case: $`\max_\theta \min_e J`$.
Hence DR is "an approximation of robust control".

**Numbers.** Rules of thumb from the ABS/H2O tables in L21:

| Item | Setting |
|---|---|
| Friction | $`U(0.2\text{-}0.4, 1.1)`$ |
| Link mass | $`\times U(0.7, 1.3)`$ |
| P/D gains | $`\times U(0.75, 1.25)`$ |
| Control delay | $`U(20, 60)`$ ms |
| Torque noise | No range given |
| Pushes | Every few seconds |
| Sampling | Per episode for physical parameters, per step for observation noise |

**Limit.** The wider $`p(e)`$ is, the more conservative the policy becomes.
CAJun cites "little domain randomization" as an advantage of hierarchical control.

**DR versus data augmentation** (L21 slide 26).

| Property | Data augmentation | Domain randomization |
|---|---|---|
| What it perturbs | A fixed labeled dataset: $`(o, y) \to (T(o), y)`$ | The generating process, which is the MDP |
| Effect | It regularizes a supervised model. | Rewards and trajectories change with $`e`$. |

- ROSIE, GenAug and CACTI are augmentation. The actions stay the same. The physics stays the same.
- MimicGen is neither of the two. It re-executes transformed trajectories in the simulator and filters them by success.
- So MimicGen respects the physics.

### 3.3 Automatic domain randomization (ADR)

**Source.** OpenAI, 2019.

> **Plain words.** Start with a narrow range of simulator settings. Widen a range only when the policy already copes with its edge.

**Idea.** ADR keeps a factorized uniform distribution with a bound pair for each parameter:

```math
\phi_i^L \le \lambda_i \le \phi_i^H, \quad i = 1, \dots, d
```

**Steps.** The training loop:

1. With probability $`p_b`$, pick a dimension $`i`$. Clamp $`\lambda_i`$ to one boundary: $`\phi_i^L`$ or $`\phi_i^H`$.
2. Otherwise, sample all $`\lambda \sim U(\phi^L, \phi^H)`$.
3. Store the performance of the episode in the buffer $`\mathcal{D}_i^{L \text{ or } H}`$.
4. When a buffer reaches size $`m`$, compute the mean performance $`\bar{p}`$.
5. If $`\bar{p} \ge t_H`$, push that boundary outward by $`\Delta`$. This makes training harder.
6. If $`\bar{p} \le t_L`$, pull that boundary inward by $`\Delta`$.
7. Track the difficulty with the **ADR entropy**, in nats per dimension.

```math
H(\phi) = \frac{1}{d} \sum_i \log\left( \phi_i^H - \phi_i^L \right)
```

**Randomized groups.**

| Group | Parameters |
|---|---|
| Simulator physics | Friction, gravity, mass, damping |
| Custom physics | Actuator latency, backlash |
| Observation noise | Correlated and uncorrelated |
| Vision | Lighting, materials, camera pose |

**Why it beat manual DR.**

- The range grows only where the policy can already cope. Training never stalls on an impossible distribution.
- The final range is far wider than a human would dare to set.
- Manual DR reached 0% real full-scramble success. ADR reached 20%.

**Emergent meta-learning.** The hidden state of the long short-term memory (LSTM) network adapts online.
So the policy identifies the current $`e`$ implicitly.
This is the "learning to adapt" idea of [section 3.4](#34-learning-to-adapt-adaptive-control-and-privileged-teacher-student), without an explicit encoder.

### 3.4 Learning to adapt (adaptive control) and privileged teacher-student

> **Plain words.** First train a teacher that sees the hidden simulator settings. Then train a student that guesses them from what it has seen.

**Idea.** Train the teacher $`\pi(x, e)`$ in simulation with the true $`e`$.
Then train a student $`\pi_s(x, H_t)`$ by imitation.
The student infers $`e`$ (or a latent $`z`$) from the history $`H_t`$:

```math
H_t = (o_{t-N}, a_{t-N}, \dots, o_{t-1}, a_{t-1})
```

**Examples.**

- RMA regresses the latent: $`\hat{z} = \phi(H_t)`$. The base policy stays frozen.
- Lee et al. 2020 use a temporal convolutional network (TCN) over the proprioceptive history.
- DATT estimates a disturbance $`\hat{d}`$ with L1 adaptive control.
- RialTo uses the same pattern for manipulation. PPO trains a teacher on privileged state. A point-cloud student learns from it by distillation.

**Combination.** You can combine DR and adaptation. The result is "robust adaptive control".

### 3.5 Learning higher-level policies

> **Plain words.** Let the network give set-points. A classical controller then does the fast low-level work.

**Use it when.** The low-level dynamics are the mismatched part.

**Idea.** Let RL output set-points or residuals for a model-based controller: $`\pi_m(x, \pi_{\text{RL}}(x))`$.

**Example.** CAJun uses centroidal RL and MPC based on a quadratic program (QP), for ground reaction forces.
It needs 20 min of training and little DR.

**Assembly analogue.** RL or IL runs over an impedance or admittance controller.

- The policy commands a target pose and a stiffness.
- The controller closes the force loop at 1 kHz.
- So the controller absorbs the contact stiffness mismatch. The network does not.

### 3.6 System identification

> **Plain words.** Replay the same actions in the simulator and on the robot. Then tune the simulator until the two paths match.

**Rule.** Minimize the discrepancy between simulated and real rollouts of the *same* action sequence. This is the offline replay error.

```math
e^* = \arg\min_e \sum_t \lVert x^{\text{real}}_t - x^{\text{sim}}_t(e) \rVert^2
```

**Example.** SimplerEnv does this for the arm controller only.

- It optimizes the PD stiffness and damping.
- The loss is $`L_{\text{sysid}} = L_{\text{transl}} + L_{\text{rot}}`$, on demonstration trajectories.
- The optimizer: simulated annealing, 3 rounds.

**Other facts.**

- Isaac Sim 5.0 adds a joint-friction actuator model, developed with Hexagon and maxon.
- Sampling-based system ID with active exploration is the 2025 locomotion variant.

**Limit.** The pitfall: identifying the *mean* parameter is not enough.
Identify the *range*. Then randomize within it ("DR over estimated parameter distributions").

### 3.7 Demo augmentation with MimicGen (SE(3) retargeting)

> **Plain words.** Take one recorded demo. Shift each piece of it to fit the new position of the object. Keep only the runs that succeed.

**Idea.** MimicGen moves the pieces of a source demo with a rigid SE(3) transform.

**Steps.** Start from a source demo $`\tau = (\tau_1, \dots, \tau_K)`$.

1. Split the demo into object-centric subtasks.
2. Express the end-effector poses of each segment relative to the relevant object pose $`T_{\text{obj}}^{\text{src}}`$.
3. In a new scene with object pose $`T_{\text{obj}}^{\text{new}}`$, transform each segment. The rigid SE(3) transform is below the list.
4. Add a short interpolation from the current end-effector pose to the start of the transformed segment.
5. Let the controller execute the segment in sim.
6. Keep the episode only if the task succeeds.

```math
T_{\text{obj}}^{\text{new}} \left( T_{\text{obj}}^{\text{src}} \right)^{-1}
```

**Why it matters.** The consequences:

- You must know the object poses (from sim or from perception).
- Only rigid objects work.
- The generation success rate becomes a data-quality knob.
- The generated distribution is exactly as diverse as the *initial-state distribution you sample*.
- This is why RoboCasa and the co-training paper emphasize object and scene diversity.

**Extension.** DexMimicGen adds two-arm coordination.
It applies the same transform to both arms.
It synchronizes the execution in coordination subtasks.

### 3.8 Digital twins vs digital cousins

> **Plain words.** A twin is a copy of one real scene. A cousin is a similar scene that is not the same.

| Property | Digital twin | Digital cousin |
|---|---|---|
| What it is | It reproduces one real scene. | It preserves geometric and semantic affordances, but not the exact instance. |
| Example | RialTo: scan + GUI | ACDC |

**Steps.** The ACDC pipeline for a cousin:

1. Caption the image with GPT-4o.
2. Segment it with GroundedSAM-v2.
3. Lift the segments to point clouds with Depth-Anything-v2.
4. Match BEHAVIOR-1K assets by CLIP category, then by DINOv2 similarity.
5. Place the assets at the centroids.
6. Rescale them.
7. De-penetrate them.

**Why it matters.** Cousins won 90% vs 25%.
The reason: the policy trains on a *neighbourhood* of the real scene, i.e. DR in asset space.

**Where twins still matter.** Twins still matter for evaluation (SimplerEnv) and for RL robustification (RialTo).

### 3.9 Gaussian splatting for real-to-sim rendering

> **Plain words.** Render the scan of a real scene as a cloud of soft blobs. The renders look real, and the physics engine still handles contacts.

**Idea.** 3D Gaussian splatting (3DGS) represents a scene as anisotropic Gaussians.
The Gaussians have opacity and spherical-harmonic color.
The renderer rasterizes them in real time.

**Example.** SplatSim attaches robot-link and object splats to the poses of the physics simulator.

- The RGB renders are photoreal.
- The contacts come from the physics engine.
- Result: 86.25% zero-shot real success, against 97.5% for a policy trained on real data.

**Why it matters.** Isaac Sim 5.0 (NuRec/3DGUT) and the batch renderer of MJWarp both support splat rendering.
This makes "scan the cell once, train RGB policies at scale" feasible.

**Limit.**

- The splats bake in static lighting.
- There are no shadows from new objects.
- Deformables need extra machinery. The paper 2511.04665 handles soft bodies.

### 3.10 Sim-based evaluation metrics (SimplerEnv)

> **Plain words.** A good simulator puts the policies in the same order as the real world does. MMRV counts how badly it mixes up the order.

**Rule.** Let $`R_i`$ be the real success of policy $`i`$.
Let $`R_{S,i}`$ be its simulated success.
A rank violation is a pair whose ordering flips. The real-world margin weights it.

```math
\begin{aligned}
\operatorname{RankViolation}(i, j) &= \lvert R_i - R_j \rvert \cdot \mathbf{1}\left[ (R_{S,i} \lt R_{S,j}) \ne (R_i \lt R_j) \right]
\\ \operatorname{MMRV}(R, R_S) &= \frac{1}{N} \sum_{i=1}^{N} \max_{1 \le j \le N} \operatorname{RankViolation}(i, j)
\end{aligned}
```

**Why it matters.**

- MMRV lies in $`[0, 1]`$. Lower is better.
- MMRV is invariant to a constant sim-real offset. Sim can be uniformly harder.
- MMRV penalizes wrong *decisions*.
- Pearson $`r`$ measures the linear fit. It is scale-blind. Two extreme policies can dominate it.
- Report both.

**Numbers.** SimplerEnv, Google Robot average:

| Method | MMRV | Pearson $`r`$ |
|---|---|---|
| Visual matching | 0.056 | 0.924 |
| Variant aggregation | 0.143 | 0.778 |

**Design lesson.** To *evaluate*, match the real scene as closely as possible.
To *train*, randomize.

**In the survey.** The survey calls the Pearson version SRCC.
It warns that high sim performance with low SRCC is the dangerous regime.

### 3.11 Video world models as data (DreamGen)

> **Plain words.** Teach a video generator what the robot looks like. Ask it for videos of new tasks. Then guess the actions behind each video.

**Steps.** The pipeline:

1. LoRA-fine-tune a video model (WAN 2.1 14B, rank 4) on the videos of the target robot.
2. Prompt the model with an initial frame and language. It synthesizes videos of new tasks and environments.
3. Label pseudo-actions with an inverse dynamics model (IDM), $`a_t = \operatorname{IDM}(o_t, o_{t+1})`$, or with a latent action model (LAPA).
4. Train the visuomotor policy on the neural trajectories. You can mix in real data.

**Quality gates.**

- DreamGen Bench scores instruction following and physics alignment with VLM judges.
- Physics alignment (55 to 65%) is the weak link.
- So filtering and IDM confidence matter.

**Numbers.** Scaling is log-linear in the number of neural trajectories (tested to 240K).

**Cosmos Transfer.** It plays a different role.
It makes *simulator* renders photoreal from segmentation or depth conditioning.
It keeps the simulator-exact actions.

### 3.12 Sim-to-real for manipulation vs locomotion

> **Plain words.** Walking transfers well from simulation. Handling objects transfers worse. The causes are vision, contact, the variety of objects and soft materials.

**Why locomotion transfers well.**

- Proprioception has a small perception gap.
- The contacts are with the ground, which has simple geometry.
- Massive parallel RL, DR and terrain curricula are mature. Examples: ANYmal in 20 min, ABS/H2O.

**Why manipulation is harder.** The four causes, with the fixes that the note gives:

- (a) Perception gap on RGB. Fix: depth, keypoints, splats, or SimplerEnv-style matching.
- (b) Contact-rich dynamics with unreliable simulated force magnitudes. Fix: force-aware control, compliance, force *direction* features, quasi-static regimes.
- (c) Object diversity and articulation. Fix: cousins, procedural articulated assets, MimicGen.
- (d) Deformables and liquids. They remain largely out of reach. RoboCasa, co-training and RialTo all list them as limitations.

**Example.** IndustReal shows that tight-tolerance insertion is feasible in Isaac Gym with SDF rewards and curricula.

## 4. Numbers worth remembering

> **Plain words.** The figures to know by heart, each with its source.

| Quantity | Value | Source |
|---|---|---|
| MimicGen scale | Fewer than 200 human demos to 50K+ demos, 18 tasks | [arXiv 2310.17596](https://arxiv.org/abs/2310.17596) |
| MimicGen scale | 10 Panda demos to 1K demos on Sawyer/IIWA/UR5e | [arXiv 2310.17596](https://arxiv.org/abs/2310.17596) |
| DexMimicGen scale | 60 source demos to 21K demos, 9 tasks, 3 embodiments | [arXiv 2410.24185](https://arxiv.org/abs/2410.24185) |
| DexMimicGen gains | Drawer Cleanup 0.7% to 76.0% | [arXiv 2410.24185](https://arxiv.org/abs/2410.24185) |
| DexMimicGen gains | Tray Lift 3.3% to 88.7% | [arXiv 2410.24185](https://arxiv.org/abs/2410.24185) |
| DexMimicGen gains | Real can sorting 0% to 90% | [arXiv 2410.24185](https://arxiv.org/abs/2410.24185) |
| RoboCasa scaling | 28.8% (50 human demos/task) to 47.6% (3K generated demos/task) | [arXiv 2406.02523](https://arxiv.org/abs/2406.02523) |
| RoboCasa scaling | Real co-training 13.6% to 24.4% | [arXiv 2406.02523](https://arxiv.org/abs/2406.02523) |
| RoboCasa assets | 120 scenes, 2,509 objects / 153 categories, 100 tasks, 100K+ trajectories | [arXiv 2406.02523](https://arxiv.org/abs/2406.02523) |
| Co-training recipe | +38% average | [arXiv 2503.24361](https://arxiv.org/abs/2503.24361) |
| Co-training recipe | 45.3% to 81.1% | [arXiv 2503.24361](https://arxiv.org/abs/2503.24361) |
| Co-training recipe | About 99% sim ratio is best | [arXiv 2503.24361](https://arxiv.org/abs/2503.24361) |
| Co-training recipe | Camera misalignment: -11 to -25 pts | [arXiv 2503.24361](https://arxiv.org/abs/2503.24361) |
| Co-training recipe | 10K to 500 sim demos: 67% to 53% | [arXiv 2503.24361](https://arxiv.org/abs/2503.24361) |
| ACDC | 90% (cousins) vs 25% (twin) zero-shot | [arXiv 2410.07408](https://arxiv.org/abs/2410.07408) |
| ACDC | 10K sim demos | [arXiv 2410.07408](https://arxiv.org/abs/2410.07408) |
| RialTo | 15 real demos, about 15 min twin build | [arXiv 2403.03949](https://arxiv.org/abs/2403.03949) |
| RialTo | BC 10% to 40%, lifted to 91% (pose), 77% (distractors) and 75% (disturbances) | [arXiv 2403.03949](https://arxiv.org/abs/2403.03949) |
| RialTo | About 2 GPU-days/task | [arXiv 2403.03949](https://arxiv.org/abs/2403.03949) |
| SplatSim | 86.25% zero-shot vs 97.5% real-trained | [arXiv 2409.10161](https://arxiv.org/abs/2409.10161) |
| SimplerEnv | More than 1,500 paired evals | [arXiv 2405.05941](https://arxiv.org/abs/2405.05941) |
| SimplerEnv | VisMatch MMRV 0.056 / $`r`$ 0.924 vs VarAgg 0.143 / 0.778 | [arXiv 2405.05941](https://arxiv.org/abs/2405.05941) |
| ADR Rubik's cube | 20% full scramble, 60% half; manual DR 0% | [arXiv 1910.07113](https://arxiv.org/abs/1910.07113) |
| ADR Rubik's cube | About 13,000 sim-years | [arXiv 1910.07113](https://arxiv.org/abs/1910.07113) |
| ADR Rubik's cube | Entropy 0.479 npd (nats per dimension) for the best policy | [arXiv 1910.07113](https://arxiv.org/abs/1910.07113) |
| Tobin 2017 DR | 1.5 cm localization accuracy from random textures only | [arXiv 1703.06907](https://arxiv.org/abs/1703.06907) |
| Rudin 2021 | ANYmal flat-terrain policy in less than 4 min, rough terrain in about 20 min, on one GPU | CoRL 2021 |
| Learning to Fly in Seconds (L21) | 1,284 M steps/s, 8,192 envs, about 6,420x Flightmare | L21 slide 17 |
| Learning to Fly in Seconds (L21) | Policy in 18 s on M1 | L21 slide 17 |
| DreamGen | 0% to 43.2% on new behaviors (seen env) / 28.5% (unseen env) | [arXiv 2505.12705](https://arxiv.org/abs/2505.12705) |
| DreamGen | 22 verbs, 10 envs | [arXiv 2505.12705](https://arxiv.org/abs/2505.12705) |
| DreamGen | RoboCasa 49.59% to 57.61% | [arXiv 2505.12705](https://arxiv.org/abs/2505.12705) |
| DreamGen | 54 h on 1,500 L40s for 240K samples | [arXiv 2505.12705](https://arxiv.org/abs/2505.12705) |
| GR00T blueprint | 780K trajectories in 11 h = 6,500 h of human demos | NVIDIA newsroom Mar 2025 |
| GR00T blueprint | +40% vs real-only | NVIDIA newsroom Mar 2025 |
| GR00T N1 to N1.5 | Retrained in 36 h vs about 3 months of collection | Robot Report May 2025 |
| Cosmos | 20M h video to 100M clips | [arXiv 2501.03575](https://arxiv.org/abs/2501.03575) |
| Cosmos | Diffusion 7B/14B, AR 4B/12B | [arXiv 2501.03575](https://arxiv.org/abs/2501.03575) |
| ManiSkill3 | 30K+ FPS RGBD on RTX 4090 | [arXiv 2410.00425](https://arxiv.org/abs/2410.00425) |
| ManiSkill3 | 4.4 GB vs 14.1 GB (Isaac Lab) at 128 cartpole envs | [arXiv 2410.00425](https://arxiv.org/abs/2410.00425) |
| Genesis | 43M FPS headline vs about 0.29M FPS corrected | Stone Tao 2024 |
| Genesis | 3 to 10x slower than ManiSkill3 on cube pick | Stone Tao 2024 |
| Genesis | About 10x real time with cameras | Stone Tao 2024 |
| MJWarp | Up to 152x (locomotion) / 313x (manipulation) over MJX on RTX 4090 | mujoco_warp README/PyPI |
| GenAug | 10 demos | [arXiv 2302.06671](https://arxiv.org/abs/2302.06671) |
| GenAug | +40% generalization | [arXiv 2302.06671](https://arxiv.org/abs/2302.06671) |
| GenAug | Fetch drawer 60% vs 1% on 100 unseen backgrounds | [arXiv 2302.06671](https://arxiv.org/abs/2302.06671) |
| GenSim | About 10 seed tasks became 100+ tasks | [arXiv 2310.01361](https://arxiv.org/abs/2310.01361) |
| GenSim | +25% on unseen long-horizon real tasks | [arXiv 2310.01361](https://arxiv.org/abs/2310.01361) |
| IndustReal pegs | 80% success, 88.3% engagement | [arXiv 2305.17110](https://arxiv.org/abs/2305.17110) |
| IndustReal gears | 97.5% success, 100% engagement | [arXiv 2305.17110](https://arxiv.org/abs/2305.17110) |
| IndustReal connectors | 100% success, 100% engagement | [arXiv 2305.17110](https://arxiv.org/abs/2305.17110) |
| BEHAVIOR-1K | 1,000 activities, 50 scenes, 9,000+ objects | [arXiv 2403.09227](https://arxiv.org/abs/2403.09227) |
| Genie 3 | 24 fps, 720p, minutes of consistency | DeepMind blog Aug 2025 |

## 5. Interview questions with answer hints

> **Plain words.** 26 practice questions. Each has hints that point to the facts of sections 2 to 4.

#### Q1. From 200 demos to 20,000

**Question.** "You have 200 teleop demos of a peg-in-hole task. How do you get to 20,000 without 100x the teleop budget?"

**Short answer.** Multiply the demos with MimicGen-style retargeting in a twin of the cell. Then co-train with real data.

**Hint.**

- Use MimicGen-style object-centric SE(3) retargeting in a twin of the cell.
- Sample the initial-state distribution that you need (pose ranges, distractors).
- Execute the segments and filter by success.
- Track the generation success rate as a data-quality metric.
- Then co-train real and generated data at a ratio of about 99:1 sim. Validate on real.
- Mention DexMimicGen if the task is bimanual.
- Mention that contact-rich insertion segments may need force-aware replay rather than pure kinematic retargeting.

#### Q2. Sim data helps the sim policy but hurts the real policy

**Question.** "Sim data made the sim policy better but the real policy worse. Diagnose."

**Hint.** Check these causes:

- Camera-pose misalignment. Co-training paper: 67 to 56 / 95 to 70.
- Task or scene misalignment. Prior data helps less than task-aware cousins.
- A sampling ratio that is too high. 99.5% to 99.9% degrades.
- A controller gap. Use SimplerEnv-style PD system identification.
- Sim success labels that leak privileged information.

#### Q3. Digital twin or digital cousin

**Question.** "Digital twin or digital cousin, and when?"

**Hint.**

- Use a twin for evaluation (SimplerEnv) and for RL fine-tuning (RialTo).
- Use cousins for training robustness (ACDC: 90 vs 25%).
- Cousins are DR in asset space.
- Build cousins from a single image with GPT-4o, GroundedSAM, DepthAnything and DINOv2 matching to an asset library.

#### Q4. Domain randomization defined

**Question.** "Define domain randomization formally and say what it approximates."

**Hint.**

- The objective is the expected return over $`e \sim p(e)`$. The policy is blind to $`e`$.
- DR approximates robust control: expected return against worst case.
- The support of $`p(e)`$ must cover $`e_{\text{real}}`$.
- Wider ranges cost performance.

#### Q5. How ADR widens a range

**Question.** "How does ADR decide when to widen a randomization range?"

**Hint.**

- Boundary sampling with probability $`p_b`$.
- Buffers of size $`m`$.
- Thresholds $`t_L`$ and $`t_H`$.
- Step $`\Delta`$.
- Entropy $`\tfrac{1}{d} \sum \log(\phi_H - \phi_L)`$.
- Result: 20% against 0% full-scramble real success, compared with manual DR.

#### Q6. Domain randomization versus data augmentation

**Question.** "Domain randomization vs data augmentation: are they the same thing?"

**Short answer.** No. Augmentation changes a fixed dataset. DR changes the MDP.

**Hint.**

- Augmentation perturbs a fixed labeled dataset. The labels stay unchanged.
- DR perturbs the MDP. Trajectories and rewards change.
- ROSIE and GenAug are augmentation.
- MimicGen re-executes in physics.

#### Q7. MMRV versus Pearson correlation

**Question.** "What is MMRV and why not just report Pearson correlation?"

**Hint.**

- Give the formula ([section 3.10](#310-sim-based-evaluation-metrics-simplerenv)).
- MMRV weights ranking flips by the real-world margin. It is invariant to a constant sim-real offset.
- Pearson is scale-blind. Outliers can dominate it.
- SimplerEnv: 0.056/0.924 vs 0.143/0.778.

#### Q8. Sim evaluation that predicts real rankings

**Question.** "You need a sim evaluation that predicts real rankings for VLA checkpoints. What do you match and what do you randomize?"

**Hint.**

- Match the real scene for evaluation: green-screen background, baked textures, arm color averaging, PD system ID.
- Randomize for training.
- Validate with paired real evals (more than 1,500 in SimplerEnv).
- Check that the sim predicts *novel* shifts (arm texture test).

#### Q9. Why assembly is harder than locomotion

**Question.** "Locomotion sim-to-real works; why is assembly harder?"

**Short answer.** Four causes make assembly harder: perception, contact forces, tolerances and deformables.

**Hint.** Causes:

- Perception gap on RGB.
- Unreliable simulated contact force magnitudes.
- Tolerances below asset accuracy.
- Deformables.

**Hint.** Fixes:

- Depth, keypoints, splats.
- Compliance control, with the policy over impedance targets.
- Force-direction features.
- SDF rewards and curricula (IndustReal).
- Human correction residuals (TRANSIC).

#### Q10. Privileged teacher-student pipeline

**Question.** "Explain the privileged teacher-student pipeline and where imitation learning enters."

**Hint.**

- Train a teacher $`\pi(x, e)`$ with PPO on privileged sim state.
- Train a student $`\pi_s(x, \text{history})`$ by IL (DAgger-style).
- Deploy the student.
- RMA regresses a latent instead of actions.
- RialTo distills to a point-cloud student.

#### Q11. RL on top of a model-based controller

**Question.** "When would you put RL on top of a model-based controller rather than end-to-end?"

**Hint.**

- Use it when the low-level dynamics are the mismatched part.
- Example: CAJun (20 min training, little DR).
- In assembly: RL over impedance/admittance set-points.

#### Q12. System identification and its limit

**Question.** "What is system identification in this context and what is its limit?"

**Hint.**

- Minimize the replay error over $`e`$.
- Example: the PD annealing of SimplerEnv.
- Identify ranges, then randomize.
- You cannot identify non-parametric mismatch away. Use residual models or adaptation.

#### Q13. The RialTo pipeline in 15 minutes

**Question.** "Real-to-sim in 15 minutes: what does the RialTo pipeline look like and what does it buy?"

**Hint.** The pipeline:

1. Scan the scene (Polycam).
2. Use a GUI for objects and joints.
3. Run inverse distillation of 15 demos.
4. Train a PPO teacher and a point-cloud student, with pose, distractor and disturbance randomization.

**Hint.** What it buys:

- BC 10% to 40% becomes 75% to 91%.
- The cost is 2 GPU-days per task.
- Limit: rigid objects and quasi-static tasks only.

#### Q14. Gaussian splatting in the data pipeline

**Question.** "Would you use Gaussian splatting in the data pipeline?"

**Hint.**

- Yes, for RGB policies and evaluation.
- Evidence: SplatSim 86.25% zero-shot, Isaac Sim 5.0 NuRec/3DGUT, MJWarp splat rendering.
- Caveats: baked lighting, no cast shadows for new objects, deformables need extra work.

#### Q15. Isaac Lab, MJWarp or ManiSkill3

**Question.** "How would you decide between Isaac Lab, MuJoCo/MJWarp and ManiSkill3 for a synthetic data pipeline?"

**Hint.**

| Tool | Choose it for |
|---|---|
| Isaac Lab | RTX sensors, USD assets, Replicator SDG, Cosmos Transfer writer, actuator models |
| MJWarp / MJX | Open-source contact-rich physics at scale. MJWarp for throughput, MJX for autodiff. |
| ManiSkill3 | Memory-efficient visual RL and SIMPLER envs |

- Benchmark in *your* scene with contact and rendering, not with vendor microbenchmarks.
- The lesson comes from Genesis.

#### Q16. What was wrong with the Genesis benchmark

**Question.** "What was wrong with the Genesis 43M FPS benchmark?"

**Hint.**

- The flaws: one action, then idle; self-collision off; 1 substep; sleeping bodies; no rendering.
- The corrected figure is about 0.29M FPS.
- With cameras it runs at about 10x real time.

#### Q17. Neural trajectories and their failure modes

**Question.** "Explain neural trajectories and the failure modes of using video models as data."

**Hint.**

- DreamGen has 4 stages. An IDM gives pseudo-actions.
- Physics alignment is about 55% to 65%, so you must filter.
- Scaling is log-linear.
- Cost: 54 h on 1,500 L40s for 240K samples.
- Failure modes: hallucinated physics and action noise.
- Use the data for behavior and environment generalization, not for contact precision.

#### Q18. Cosmos Transfer versus Cosmos Predict

**Question.** "Cosmos Transfer vs Cosmos Predict: which one belongs in a sim data pipeline?"

**Hint.**

- Transfer converts segmentation, depth or edge renders to photoreal video. It keeps the simulator-exact actions. Isaac Sim 5.0 has a Replicator writer for it.
- Predict generates futures from images or text. It needs action labeling.

#### Q19. Is generated data worth keeping

**Question.** "How would you measure whether generated data is worth keeping?"

**Hint.**

- Generation success rate.
- Coverage of the target initial-state distribution.
- Per-episode influence on real validation success.
- MMRV between sim and real on a policy ladder.
- Ablate the sim volume (10K to 500 demos: 67% to 53%).

#### Q20. What LLM task generation delivered

**Question.** "Procedural task generation with LLMs: what has it actually delivered?"

**Hint.**

- GenSim: 100+ tasks and +25% real transfer for pick-and-place.
- RoboGen: propose-generate-learn, without real deployment.
- RoboCasa: LLM-guided composite tasks are still at 0% to 12% success.
- The bottleneck is the verification of generated tasks and assets.

#### Q21. Simulation-ready articulated assets

**Question.** "How do you get simulation-ready articulated assets for a new product line?"

**Hint.** Sources of assets:

- Infinigen-Sim procedural generators (12 categories).
- URDFormer or Real2Code from images (single-view limits).
- Scan + GUI (RialTo).
- CAD, if available.

**Hint.** After that: annotate joint limits and dynamics. Randomize within tolerances.

#### Q22. Checklist of the reality-gap survey

**Question.** "What does the 2026 reality-gap survey recommend as a checklist?"

**Hint.**

- Model all task-relevant variables.
- Reduce the gap:
  - sysID
  - residual models
  - real-to-sim
  - low-gap modalities such as depth and velocity control
- Overcome the rest:
  - DR over estimated ranges
  - adaptation
  - asymmetric actor-critic + distillation
  - co-training
- Use massive parallel training.
- Monitor SRCC.
- Pitfalls:
  - privileged info in rewards
  - hidden low-level filters
  - control-frequency mismatch
  - battery/thermal drift

#### Q23. The number that convinced you

**Question.** "Give the number that convinced you sim data helps a real generalist policy."

**Hint.** Candidates:

- Co-training: +38% (45.3% to 81.1%).
- RoboCasa: 13.6% to 24.4% real.
- GR00T: +40% with 780K synthetic trajectories.
- DexMimicGen: 0% to 90% real can sorting.
- ACDC: 90% vs 25%.

#### Q24. Simulation in the evaluation of a deployed model

**Question.** "What is the role of simulation in evaluation of a deployed model, beyond training?"

**Hint.**

- A nightly SimplerEnv-style regression on a matched twin, with MMRV tracked over checkpoints.
- Canary tasks with real paired evals.
- Distribution-shift probes (textures, distractors) that the sim predicted correctly in SimplerEnv.

#### Q25. Collection decisions and evaluation results

**Question.** "How does a decision at collection time (say, camera placement) propagate to evaluation results?"

**Hint.**

- Sim data only helps when the camera poses roughly match the real ones (co-training).
- So the collection spec must define camera extrinsics that the twin reproduces.
- Otherwise the MMRV of the sim evaluation degrades and the training data becomes misaligned.

#### Q26. Compute and time budget

**Question.** "How much compute and time should a synthetic data run cost, and how do you budget it?"

**Hint.**

- MimicGen-style generation is CPU/GPU-cheap (physics only).
- RialTo needs about 2 GPU-days per task of RL.
- DreamGen video generation is the expensive tier: order $`10^5`$ GPU-hours for 240K clips.
- Budget by the measured marginal real-world success per generated episode.

## 6. Sources list

> **Plain words.** All links of the note, grouped by topic.

- MimicGen: [arXiv 2310.17596](https://arxiv.org/abs/2310.17596), [project page](https://mimicgen.github.io/)
- DexMimicGen: [arXiv 2410.24185](https://arxiv.org/abs/2410.24185), [project page](https://dexmimicgen.github.io/)
- RoboCasa: [arXiv 2406.02523](https://arxiv.org/abs/2406.02523), [robocasa.ai](https://robocasa.ai/)
- RoboCasa365: [arXiv 2603.04356](https://arxiv.org/abs/2603.04356)
- Sim-and-Real Co-Training: [arXiv 2503.24361](https://arxiv.org/abs/2503.24361)
- ACDC digital cousins: [arXiv 2410.07408](https://arxiv.org/abs/2410.07408), [project page](https://digital-cousins.github.io/)
- RialTo: [arXiv 2403.03949](https://arxiv.org/abs/2403.03949), [project page](https://real-to-sim-to-real.github.io/RialTo/)
- SplatSim: [arXiv 2409.10161](https://arxiv.org/abs/2409.10161)
- RL-GSBridge: [arXiv 2409.20291](https://arxiv.org/abs/2409.20291)
- Soft-body real-to-sim evaluation: [arXiv 2511.04665](https://arxiv.org/abs/2511.04665)
- SimplerEnv:
  - [arXiv 2405.05941](https://arxiv.org/abs/2405.05941)
  - [project page](https://simpler-env.github.io/)
  - [GitHub](https://github.com/simpler-env/SimplerEnv)
- ADR / Rubik's cube:
  - [arXiv 1910.07113](https://arxiv.org/abs/1910.07113)
  - [HTML version on ar5iv](https://ar5iv.labs.arxiv.org/html/1910.07113)
- Tobin 2017: [arXiv 1703.06907](https://arxiv.org/abs/1703.06907)
- Peng 2018: [arXiv 1710.06537](https://arxiv.org/abs/1710.06537)
- RMA: [arXiv 2107.04034](https://arxiv.org/abs/2107.04034)
- Rudin 2021: [PMLR v164](https://proceedings.mlr.press/v164/rudin22a.html)
- Reality gap survey: [arXiv 2510.20808](https://arxiv.org/abs/2510.20808)
- Isaac Sim 5.0 and Isaac Lab 2.2:
  - [NVIDIA developer blog](https://developer.nvidia.com/blog/isaac-sim-and-isaac-lab-are-now-available-for-early-developer-preview/)
  - Isaac Lab paper: [arXiv 2511.04831](https://arxiv.org/abs/2511.04831)
  - Replicator SDG: [tutorial](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/replicator_tutorials/tutorial_replicator_scene_based_sdg.html)
- MJWarp, MJX and Newton:
  - [MJWarp docs](https://mujoco.readthedocs.io/en/latest/mjwarp/)
  - [MJX docs](https://mujoco.readthedocs.io/en/stable/mjx.html)
  - [mujoco_warp on GitHub](https://github.com/google-deepmind/mujoco_warp)
  - [Newton docs](https://newton-physics.github.io/newton/)
- ManiSkill3: [arXiv 2410.00425](https://arxiv.org/abs/2410.00425)
- Genesis critique:
  - [Stone Tao on Substack](https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is)
  - [GitHub issue 181](https://github.com/Genesis-Embodied-AI/genesis-world/issues/181)
- Habitat 3.0: [arXiv 2310.13724](https://arxiv.org/abs/2310.13724)
- BEHAVIOR-1K: [arXiv 2403.09227](https://arxiv.org/abs/2403.09227)
- RoboGen: [arXiv 2311.01455](https://arxiv.org/abs/2311.01455)
- GenSim: [arXiv 2310.01361](https://arxiv.org/abs/2310.01361)
- Infinigen Indoors: [arXiv 2406.11824](https://arxiv.org/abs/2406.11824)
- Infinigen-Sim: [arXiv 2505.10755](https://arxiv.org/abs/2505.10755)
- URDFormer: [arXiv 2405.11656](https://arxiv.org/abs/2405.11656)
- Real2Code: [arXiv 2406.08474](https://arxiv.org/abs/2406.08474)
- Cosmos:
  - [arXiv 2501.03575](https://arxiv.org/abs/2501.03575)
  - [NVIDIA newsroom](https://nvidianews.nvidia.com/news/nvidia-announces-major-release-of-cosmos-world-foundation-models-and-physical-ai-data-tools)
- DreamGen and GR00T-Dreams:
  - [arXiv 2505.12705](https://arxiv.org/abs/2505.12705)
  - [NVIDIA DreamGen page](https://research.nvidia.com/labs/gear/dreamgen)
  - [gr00t-dreams on GitHub](https://github.com/nvidia/gr00t-dreams)
  - GR00T N1 blueprint numbers: [NVIDIA newsroom](https://nvidianews.nvidia.com/news/nvidia-isaac-gr00t-n1-open-humanoid-robot-foundation-model-simulation-frameworks)
  - N1.5: [The Robot Report](https://www.therobotreport.com/nvidia-cloud-robot-computing-platforms-physical-ai-humanoid-development/)
- UniSim: [arXiv 2310.06114](https://arxiv.org/abs/2310.06114)
- Genie 3: [DeepMind blog](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/)
- ROSIE: [arXiv 2302.11550](https://arxiv.org/abs/2302.11550)
- GenAug: [arXiv 2302.06671](https://arxiv.org/abs/2302.06671), [project page](https://genaug.github.io/)
- CACTI: [arXiv 2212.05711](https://arxiv.org/abs/2212.05711)
- IndustReal: [arXiv 2305.17110](https://arxiv.org/abs/2305.17110)
- TRANSIC: [arXiv 2405.10315](https://arxiv.org/abs/2405.10315)
- Direction Matters: [arXiv 2602.14174](https://arxiv.org/abs/2602.14174)
- NVIDIA assembly blog: [Isaac Lab sim-to-real for industrial assembly](https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/)
- CMU 16-831 L21 digest: [lecture L21 digest](lecture_L21_sim2real.md)

## 7. Uncertainties and things that could not be verified

> **Plain words.** Claims that the author could not confirm, with the reason for each.

- **MimicGen "200 generated vs 200 human" numbers (79% vs 84%).**
  - The author read them from a summary of the project page.
  - Check the direction and the exact values against the paper's table before quoting.
  - The qualitative claim (comparable performance) is in the abstract.
- **RoboCasa dataset decomposition.** The count is 1,250 human demos + MimicGen-generated to reach 100K+.
  - It comes from the paper page summary.
  - The author did not confirm the exact generated count.
- **RoboCasa365 (365 tasks, 2,500+ scenes, 2,200+ hours).**
  - It comes from a single 2026 listing.
  - It was not cross-checked.
- **RMA success rates (73.5% / 76.2% / 52.1%).** They come from a secondary summary, not from the paper text.
- **MJWarp speedups (152x / 313x over MJX).**
  - They come from the project's own README/PyPI text.
  - The author found no independent benchmarks.
- **Isaac Sim 5.0 "0.1 mm grasp precision".**
  - It appeared only in a third-party news article (neurohive).
  - It is not in NVIDIA's release notes.
  - Treat it as unverified.
- **GR00T N1.5 "93.3% vs 46.6% language following" and the "36 hours vs 3 months" claim.**
  - They come from NVIDIA press materials via The Robot Report.
  - The note has no independent measurement of them.
- **GR00T "780K trajectories in 11 hours / +40%".** It is NVIDIA's own press statement. There is no paper-level detail on task or baseline.
- **DreamGen "10x effective data expansion".**
  - It appears only in a LearnOpenCV article, not on NVIDIA's DreamGen page.
  - The summary omits it.
- **RoboDreamer arXiv ID (2404.12377).** The author wrote it from memory. Check it.
- **Rudin et al. environment count (4,096).**
  - It is from memory of the paper.
  - The fetched sources only confirm "thousands" and the 4/20-minute timings.
- **Genie 3 / SIMA 2 robotics claims.**
  - They come from DeepMind blog posts and press coverage.
  - No peer-reviewed robot-transfer result exists yet.
- **Cosmos 3 (June 2026 technical report).**
  - The author saw it only as a title in search results.
  - The author did not read its content.
- **Company-specific.**
  - Nothing in this note asserts anything about Agile Robots' internal simulation stack.
  - The assembly-focused framing (force-torque sensing, precision assembly) follows the job brief only.
