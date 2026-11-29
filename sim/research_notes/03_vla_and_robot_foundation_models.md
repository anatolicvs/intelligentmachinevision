# Robot foundation models, VLAs and imitation learning (2023 to 2026)

> **In one sentence.** This note answers how modern robot foundation models turn images and language into robot actions.
> It covers the models, the action heads, post-training, datasets, benchmarks and the numbers to remember.

| Item | Value |
|---|---|
| Topic | Robot foundation models, vision-language-action models (VLAs) and imitation learning, 2023 to 2026. The full scope is in [How to read this note](#how-to-read-this-note). |
| Source | Web sources. Each number carries a source in [section 2](#2-key-facts-with-source-urls) or [section 6](#6-sources). |
| Compiled | 2026-09-07, from web sources |
| Read this when | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you look up a VLA, an action head, a post-training method, a dataset or a number. |
| Search words | VLA, vision-language-action, pi0, pi-star, OpenVLA, GR00T, Gemini, action chunking, flow matching, FAST tokenizer, Diffusion Policy, RECAP, HIL-SERL, LIBERO, Open X-Embodiment |

## At a glance

1. Modern VLAs share one recipe: a pretrained vision-language backbone and a small action expert that emits action chunks.
   See [section 1](#1-executive-summary) and [section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla).
2. The action representation moved the needle more than backbone size. OpenVLA-OFT took OpenVLA from 76.5% to 97.1% on LIBERO.
   See [OpenVLA-OFT](#openvla-oft-feb-2025).
3. Action chunking reduces compounding error. ACT ablation in sim: success rose from 1% to 44% when the chunk grew from 1 to 100 steps.
   See [section 3.1](#31-behaviour-cloning-and-why-chunking-matters).
4. Better tokenizers such as FAST bring autoregressive VLAs back. Knowledge Insulation trains the backbone on FAST tokens and stops the action-expert gradients.
   See [section 3.5](#35-discrete-action-tokens-binning-fast-vq) and [section 3.6](#36-co-fine-tuning-knowledge-insulation-and-data-mixtures).
5. Diversity beats volume: success follows a rough power law in the number of environments and objects. Demos for each environment saturate.
   See [section 3.9](#39-data-scaling-and-evaluation).
6. Co-training with web data is the cheapest generalization lever. In the pi0.5 ablation, removing web data hurts out-of-distribution objects most.
   See [section 3.6](#36-co-fine-tuning-knowledge-insulation-and-data-mixtures).
7. RL post-training now works on real robots and on 7B VLAs: HIL-SERL, RIPT-VLA and RECAP. See [section 3.8](#38-rl-post-training).
8. LIBERO has reached saturation (more than 97%). The field moves to real-to-sim evaluation and to throughput metrics from long runs.
   See [section 2.9](#29-datasets-benchmarks-evaluation) and [section 3.9](#39-data-scaling-and-evaluation).
9. Several claims stay open, for example the pi0.5 ablation values and the piRL gains. See [section 7](#7-uncertainties-and-things-that-could-not-be-verified).

## Big picture

```mermaid
flowchart TD
    W["Web vision-language data"] --> P["Pretraining and co-training (2, 3.6)"]
    R["Robot datasets: OXE, DROID, AgiBot World (2.9)"] --> P
    S["Synthetic data: sim, neural trajectories (2.3)"] --> P
    B["Pretrained VLM backbone"] --> V["VLA policy (2.1 to 2.6)"]
    H["Action head: flow matching, diffusion or tokens (3.3 to 3.5)"] --> V
    P --> V
    V --> T["Post-training: SFT, LoRA, RL, preferences (2.8, 3.8)"]
    V --> D["Deployment: System 2 slow, System 1 fast, async inference (3.7)"]
    T --> E["Evaluation: LIBERO, RoboCasa, SimplerEnv, long runs (3.9)"]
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
  - [2.1 Google, Berkeley and Stanford lineage: RT-1, RT-2, RT-X, Octo, OpenVLA, OpenVLA-OFT](#21-google-berkeley-and-stanford-lineage-rt-1-rt-2-rt-x-octo-openvla-openvla-oft)
  - [2.2 Physical Intelligence: pi0 to pi0.7 and Knowledge Insulation](#22-physical-intelligence-pi0-to-pi07-and-knowledge-insulation)
  - [2.3 NVIDIA Isaac GR00T N1 to N1.7](#23-nvidia-isaac-gr00t-n1-to-n17)
  - [2.4 Google DeepMind Gemini Robotics](#24-google-deepmind-gemini-robotics)
  - [2.5 Figure Helix (Feb 2025)](#25-figure-helix-feb-2025)
  - [2.6 Hugging Face SmolVLA and LeRobot](#26-hugging-face-smolvla-and-lerobot)
  - [2.7 Action heads and imitation-learning building blocks](#27-action-heads-and-imitation-learning-building-blocks)
  - [2.8 Post-training: SFT, RL, preferences](#28-post-training-sft-rl-preferences)
  - [2.9 Datasets, benchmarks, evaluation](#29-datasets-benchmarks-evaluation)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 Behaviour cloning and why chunking matters](#31-behaviour-cloning-and-why-chunking-matters)
  - [3.2 ACT: CVAE + Transformer](#32-act-cvae--transformer)
  - [3.3 Diffusion Policy](#33-diffusion-policy)
  - [3.4 Flow matching action experts (pi0, GR00T, SmolVLA)](#34-flow-matching-action-experts-pi0-gr00t-smolvla)
  - [3.5 Discrete action tokens: binning, FAST, VQ](#35-discrete-action-tokens-binning-fast-vq)
  - [3.6 Co-fine-tuning, knowledge insulation and data mixtures](#36-co-fine-tuning-knowledge-insulation-and-data-mixtures)
  - [3.7 System 1 / System 2 and asynchronous inference](#37-system-1--system-2-and-asynchronous-inference)
  - [3.8 RL post-training](#38-rl-post-training)
  - [3.9 Data scaling and evaluation](#39-data-scaling-and-evaluation)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
- [5. Interview questions with answer hints](#5-interview-questions-with-answer-hints)
- [6. Sources](#6-sources)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| "unverified" | The original could not re-verify the item in its session. [Section 7](#7-uncertainties-and-things-that-could-not-be-verified) lists these items. |
| "403 in session; facts from search snippets" | The page returned the error 403 in the session. The facts come from search snippets. |
| "as recalled", "not re-fetched in this session" | The original took the fact from memory of the paper. It did not load the source again. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short restatement of the hint of a question. It adds no fact. |
| **Hint.** | The answer hint of the original. |
| Q1 to Q32 | The interview questions of [section 5](#5-interview-questions-with-answer-hints), with the numbers of the original. |
| Groups in section 4 | Our split of the one table of the original into groups. Each row of the original stays. |
| pi\*0.6, pi-star 0.6 | One model. A heading holds plain text only, so the headings write pi-star 0.6. |

The original describes its scope and its method:

- It is a research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
- Models:
  - RT-1 / RT-2 / RT-X, Octo, OpenVLA(-OFT).
  - pi0 / pi0-FAST / pi0.5 / pi\*0.6 / pi0.7.
  - GR00T N1 to N1.7.
  - Gemini Robotics (1 / On-Device / 1.5 / 2 / On-Device 2).
  - Figure Helix, SmolVLA + LeRobot.
- Imitation learning and action heads: ACT, Diffusion Policy, flow-matching / FAST / VQ action heads.
- Post-training: SFT, LoRA, RLPD, HIL-SERL, RIPT-VLA, iRe-VLA, piRL, GRAPE.
- Datasets: OXE, DROID, BridgeData V2, AgiBot World, RoboMIND.
- Benchmarks: LIBERO, RoboCasa, SimplerEnv.
- The author compiled the note on 2026-09-07 from web sources.
- Every number carries a source in section 2 or section 6.
- Items that the author could not re-verify in the session carry the mark "unverified". Section 7 lists them.

| Goal | Read |
|---|---|
| Explain the architecture of a modern VLA | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla), [section 3.5](#35-discrete-action-tokens-binning-fast-vq), [section 3.7](#37-system-1--system-2-and-asynchronous-inference), [Q1](#q1-architecture-of-a-modern-vla) |
| Learn the model lineages | [Section 2.1](#21-google-berkeley-and-stanford-lineage-rt-1-rt-2-rt-x-octo-openvla-openvla-oft), [section 2.2](#22-physical-intelligence-pi0-to-pi07-and-knowledge-insulation), [section 2.3](#23-nvidia-isaac-gr00t-n1-to-n17), [section 2.4](#24-google-deepmind-gemini-robotics) |
| Learn post-training with RL and preferences | [Section 2.8](#28-post-training-sft-rl-preferences), [section 3.8](#38-rl-post-training), [Q11](#q11-rl-on-a-7b-vla) |
| Revise before the interview | [Section 4](#4-numbers-worth-remembering), [section 5](#5-interview-questions-with-answer-hints), [section 7](#7-uncertainties-and-things-that-could-not-be-verified) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Vision-language-action model (VLA) | A model that turns images and language into robot actions. | [Section 1](#1-executive-summary) |
| Vision-language model (VLM) | A pretrained model of images and text. A VLA uses it as its backbone. | [Section 1](#1-executive-summary) |
| Action expert | A separate small network that outputs the actions, for example by flow matching. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| Action chunk | A block of future actions that the policy predicts at once. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| Open-loop | The robot executes several steps of a chunk without a new prediction. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| Temporal ensembling | Average the overlapping chunk predictions for the same timestep. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| Behaviour cloning | Train a policy to copy the demonstrated actions. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| Diffusion Policy | A policy that removes noise from an action chunk step by step. | [Section 3.3](#33-diffusion-policy) |
| Flow matching | Train a network to predict the velocity between noise and action. Integrate it at inference. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| Binning | Map each action dimension to one of 256 bins, one token each. | [Section 3.5](#35-discrete-action-tokens-binning-fast-vq) |
| FAST tokenizer | Compress an action chunk to about 30 to 60 tokens with DCT and BPE. | [Section 3.5](#35-discrete-action-tokens-binning-fast-vq) |
| Co-fine-tuning, co-training | Keep web data or other data in the training batch of the robot task. | [Section 3.6](#36-co-fine-tuning-knowledge-insulation-and-data-mixtures) |
| Knowledge Insulation | Train the VLM on FAST tokens and stop the action-expert gradients into the VLM. | [Section 3.6](#36-co-fine-tuning-knowledge-insulation-and-data-mixtures) |
| System 1, System 2 | The fast control part and the slow reasoning part of a model. | [Section 3.7](#37-system-1--system-2-and-asynchronous-inference) |
| Asynchronous inference | Compute the next chunk while the robot executes the current chunk. | [Section 3.7](#37-system-1--system-2-and-asynchronous-inference) |
| Embodiment | One robot type. OXE pools data of 22 embodiments. | [Open X-Embodiment](#open-x-embodiment--rt-x-oct-2023) |
| Neural trajectories | Training data that a video model generates (GR00T N1). | [GR00T N1](#gr00t-n1-mar-18-2025-gtc) |
| Human intervention | A human takes over the robot during a run. The data goes into the training buffers. | [Section 3.8](#38-rl-post-training) |
| Leave-one-out advantage | The reward of one rollout minus the mean reward of the other rollouts. | [Section 3.8](#38-rl-post-training) |
| Advantage conditioning | The policy gets the advantage as an input. At deployment it gets a high advantage. | [Section 3.8](#38-rl-post-training) |
| Real-to-sim evaluation | Test real-robot policies in sim. Check the sim ranking against the real ranking. | [Section 3.9](#39-data-scaling-and-evaluation) |
| Data scaling law | Success follows a power law in the number of environments and objects. | [Section 3.9](#39-data-scaling-and-evaluation) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`k`$ | The chunk length of ACT. In Diffusion Policy: the noise level. | [Section 1](#1-executive-summary) |
| $`K`$ | The chunk length of OpenVLA-OFT. Also the number of denoising steps (GR00T N1, Diffusion Policy) and the number of rollouts (RIPT-VLA). | [OpenVLA-OFT](#openvla-oft-feb-2025) |
| $`m`$ | The weight parameter of temporal ensembling. | [ACT and ALOHA](#act-and-aloha-apr-2023) |
| $`w_i`$ | The weight of prediction $`i`$ in temporal ensembling. | [ACT and ALOHA](#act-and-aloha-apr-2023) |
| $`T_o`$, $`T_p`$, $`T_a`$ | Observation frames, predicted actions and executed actions of Diffusion Policy. | [Diffusion Policy](#diffusion-policy-mar-2023) |
| $`o`$, $`o_t`$ | The observation (at time $`t`$). | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`a`$, $`a_t`$ | The action (at time $`t`$). | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`\pi_\theta`$ | The policy with the parameters $`\theta`$. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`\mathcal{D}`$ | The dataset of demonstrations. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`\epsilon`$ | In section 3.1: the error for each step. In sections 3.3 and 3.4: Gaussian noise. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`T`$ | The horizon. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`\hat{a}_t`$ | The ensembled action for timestep $`t`$. | [Section 3.1](#31-behaviour-cloning-and-why-chunking-matters) |
| $`z`$ | The latent code of the ACT CVAE. | [Section 3.2](#32-act-cvae--transformer) |
| $`\beta`$ | In ACT: the KL weight (10). In GRAPE: the factor in the DPO loss. | [Section 3.2](#32-act-cvae--transformer) |
| $`A_t`$, $`O_t`$ | The action chunk and the observations of Diffusion Policy. | [Section 3.3](#33-diffusion-policy) |
| $`\epsilon_\theta`$ | The network that predicts the noise. | [Section 3.3](#33-diffusion-policy) |
| $`\alpha_k`$, $`\gamma_k`$, $`\sigma_k`$ | The coefficients of sampling step $`k`$. | [Section 3.3](#33-diffusion-policy) |
| $`\tau`$ | In section 3.4: the interpolation level. In section 3.8: a trajectory. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| $`A`$, $`A^\tau`$ | The action chunk and its interpolation with noise. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| $`v_\theta`$, $`u`$ | The predicted velocity and the target velocity. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| $`\delta`$ | The step size of the Euler integration. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| $`s`$ | In section 3.4: the parameter of the pi0 schedule (0.999). In section 3.8: the state. | [Section 3.4](#34-flow-matching-action-experts-pi0-gr00t-smolvla) |
| $`\gamma`$ | In FAST: the scale factor before rounding. In section 3.8: the discount factor. | [Section 3.5](#35-discrete-action-tokens-binning-fast-vq) |
| $`Q`$, $`Q_j`$, $`V(s)`$ | The action value, critic $`j`$ of the ensemble, the state value. | [Section 3.8](#38-rl-post-training) |
| $`\alpha`$ | The weight of the log-probability term in the SAC objective. | [Section 3.8](#38-rl-post-training) |
| $`A_i`$, $`r_i`$ | The advantage and the reward of rollout $`i`$ (RIPT-VLA). | [Section 3.8](#38-rl-post-training) |
| $`\tau_w`$, $`\tau_l`$, $`\pi_{\text{ref}}`$ | The two trajectories of a preference pair and the reference policy. | [Section 3.8](#38-rl-post-training) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| ACT | Action Chunking with Transformers |
| API | application programming interface |
| BC | behaviour cloning |
| BPE | byte-pair encoding |
| CC BY-NC-SA | Creative Commons Attribution-NonCommercial-ShareAlike |
| CI | continuous integration |
| CoRL | Conference on Robot Learning |
| CVAE | conditional variational autoencoder |
| D4RL | Datasets for Deep Data-Driven Reinforcement Learning |
| DAgger | Dataset Aggregation |
| DCT | discrete cosine transform |
| DDIM | denoising diffusion implicit model |
| DDPM | denoising diffusion probabilistic model |
| DiT | diffusion transformer |
| DoF | degrees of freedom |
| DP | Diffusion Policy |
| DPO | direct preference optimization |
| DQN | Deep Q-Network |
| EE, EEF | end effector |
| ER | embodied reasoning (Gemini Robotics-ER) |
| FAST | Frequency-space Action Sequence Tokenization |
| FiLM | feature-wise linear modulation |
| FT | fine-tuning |
| GA | general availability |
| GPU | graphics processing unit |
| GRPO | group relative policy optimization |
| GTC | GPU Technology Conference |
| GUI | graphical user interface |
| HF | Hugging Face |
| HG-DAgger | human-gated DAgger |
| HIL-SERL | human-in-the-loop sample-efficient robotic RL |
| IL | imitation learning |
| IoU | intersection over union |
| KI | Knowledge Insulation |
| KL | Kullback-Leibler |
| KV | key-value |
| LLM | large language model |
| LoRA | low-rank adaptation |
| MDP | Markov decision process |
| MLP | multilayer perceptron |
| MMRV | mean maximum rank violation |
| ODE | ordinary differential equation |
| OFT | Optimized Fine-Tuning |
| OOD | out of distribution |
| OXE | Open X-Embodiment |
| PPO | proximal policy optimization |
| QA | quality assurance |
| RECAP | RL with Experience and Corrections via Advantage-conditioned Policies |
| RL | reinforcement learning |
| RLOO | REINFORCE leave-one-out |
| RLPD | RL with prior data |
| RSS | Robotics: Science and Systems |
| RT | Robotics Transformer |
| S1, S2 | System 1, System 2 |
| SAC | soft actor-critic |
| SDE | stochastic differential equation |
| SFT | supervised fine-tuning |
| SOTA | state of the art |
| TPO | Trajectory-wise Preference Optimization |
| UTD | update-to-data ratio |
| VLA | vision-language-action model |
| VLM | vision-language model |
| VQ | vector quantization |
| VQA | visual question answering |
| VQ-VAE | vector-quantized variational autoencoder |
| WBC | whole-body control |

## 1. Executive summary

> **Plain words.** Today's robot models use a big pretrained model of pictures and words. A small second part then outputs the next few robot moves at once.

1. **The recipe converged in 2024 to 2025.** The recipe has these parts:
   - A pretrained vision-language model (VLM) backbone: PaliGemma 3B, Llama-2 7B, Eagle/Cosmos 2B or Gemma.
   - A separate action head: a flow-matching or diffusion "action expert" with 100M to 300M params.
   - The action head emits **action chunks** of 8 to 50 steps.
   - Control runs at 10 to 50 Hz, with a slower "System 2" reasoning loop at 5 to 10 Hz.
   - pi0, GR00T N1, Helix, SmolVLA and Gemini Robotics all fit this template.
2. **Action representation moved the needle more than backbone size.**
   - OpenVLA-OFT took OpenVLA from 76.5% to 97.1% on LIBERO. The cause was a switch of the action decoding:
     - Before: autoregressive decoding with 1 token for each dimension.
     - After: parallel decoding of continuous chunks with an L1 loss.
   - The switch also gave 26x action-generation throughput.
   - ACT stands for Action Chunking with Transformers. Its chunking ablation: success in sim rose from 1% to 44% when $`k`$ went from 1 to 100.
3. **Autoregressive vision-language-action models (VLAs) are back via better tokenizers.**
   - FAST (Frequency-space Action Sequence Tokenization) combines a discrete cosine transform (DCT) with byte-pair encoding (BPE).
   - FAST compresses a 50-step chunk to about 30 to 60 tokens. This is about 10x fewer than naive binning.
   - pi0-FAST matches diffusion pi0 with about 5x less training compute.
   - Decoding stays slower than flow matching.
   - Knowledge Insulation (pi0.5) trains the backbone on FAST tokens and stops the action-expert gradients.
   - The result: 7.5x fewer training steps than pi0, and better language following.
4. **Diversity beats volume.**
   - "Data Scaling Laws in IL" (IL: imitation learning) used 40k demos and 15k rollouts.
   - Generalization follows a rough power law in the number of environments and objects.
   - Demos per environment saturate quickly.
   - 4 collectors in one afternoon gave about 90% success in unseen environments/objects.
   - DROID (564 scenes) beat policies trained on Open X-Embodiment (OXE) data. The gain was 17 points out of distribution (OOD).
   - pi0.5 needed only about 100 distinct training environments to match a policy trained in the test home.
5. **Co-training with web / vision-language data is the cheapest generalization lever.**
   - RT-2 co-fine-tuning gave about 2x generalization over RT-1, and 3x on emergent skills.
   - pi0.5 ablation, web data: removing it hurts OOD-object generalization most.
   - pi0.5 ablation, cross-embodiment / multi-environment robot data: removing it hurts everywhere.
6. **Reinforcement learning (RL) post-training now works on real robots and on 7B VLAs.**
   - HIL-SERL (human-in-the-loop sample-efficient robotic RL) combines RL with prior data (RLPD), human corrections and a learned reward classifier.
   - HIL-SERL reached about 100% success on 13 contact-rich tasks.
   - HIL-SERL needed 1 to 2.5 h of on-robot training. Human-gated DAgger (HG-DAgger) reached 49.7%. The cycle time was 1.8x faster.
   - RIPT-VLA uses a sparse binary reward and a leave-one-out advantage. It pushes OpenVLA-OFT to 97.5% on LIBERO.
   - RIPT-VLA also rescues a 1-demo supervised fine-tuning (SFT) model from 4% to 97%.
   - pi\*0.6 (RECAP, advantage conditioning) doubles throughput and halves failures on espresso-making, laundry and box assembly.
7. **Open datasets grew from 1e5 to 1e6 episodes.**
   - RT-1: 130k episodes.
   - OXE: 1M+ trajectories, 22 embodiments.
   - AgiBot World: about 1.0M trajectories, about 3,000 h on 100 robots.
   - Synthetic data is now a first-class layer.
   - GR00T N1 generated 827 h of "neural trajectories" from 88 h of teleop.
   - GR00T N1 also generated 780k sim trajectories (6,500 h) in 11 h with DexMimicGen.
8. **On-device and small models are viable.**
   - SmolVLA (450M, less than 30k community episodes) beats ACT. It reaches about 78% real-world SO-100 success.
   - Gemini Robotics On-Device fine-tunes with 50 to 100 demos.
   - GR00T N1.7 (3B) runs on Jetson Thor/Orin.
   - Helix runs a 7B S2 (System 2) and an 80M S1 (System 1) on embedded GPUs at 200 Hz.
9. **Evaluation is the bottleneck.**
   - LIBERO has reached saturation (more than 97%).
   - The field is moving to SimplerEnv-style real-to-sim evaluation. Its metrics are rank-correlation measures against real rollouts: MMRV (mean maximum rank violation) and Pearson.
   - The field is also moving to RoboCasa/RoboCasa365.
   - It also moves to throughput and failure-rate metrics from long autonomous runs. Example from pi\*0.6: 18 h of espresso, 59 factory boxes.
10. **Industry state (mid-2026).**
    - pi0.7 (Apr 2026): a "steerable" generalist, distilled from RECAP specialists.
    - Gemini Robotics 2 (Jul 2026): whole-body humanoid control. It adds new embodiments in "a few hours, <200 examples".
    - GR00T N1.7: a Cosmos-Reason2-2B backbone and 20k h of EgoScale human video.
    - LeRobot hosts pi0/pi0.5/SmolVLA/GR00T N1.7/HIL-SERL under one application programming interface (API).

## 2. Key facts with source URLs

### 2.1 Google, Berkeley and Stanford lineage: RT-1, RT-2, RT-X, Octo, OpenVLA, OpenVLA-OFT

#### RT-1 (Dec 2022)

> **Plain words.** The first model of this lineage. It learned from 130k robot episodes. It picks one of 256 bins for each action dimension.

| Fact | Value |
|---|---|
| Episodes | 130k |
| Tasks | 700+ |
| Robots | 13 Everyday Robots mobile manipulators |
| Collection time | 17 months |
| Size | 35M params |
| Architecture | FiLM-conditioned EfficientNet-B3 + TokenLearner + Transformer |
| Control rate | 3 Hz |
| Success on seen tasks | 97% |
| Success on unseen instructions | 76% |
| Action coding | Discretized into 256 bins per dimension |

**Source.** [RT-1 project page](https://robotics-transformer1.github.io/), [arXiv 2212.06817](https://arxiv.org/abs/2212.06817)

#### RT-2 (Jul 2023)

> **Plain words.** A large model trained on web data and on robot data. It writes each action as text.

| Fact | Value |
|---|---|
| Models | PaLI-X 55B and PaLM-E 12B (VLMs) |
| Training | Co-fine-tuned on web visual question answering (VQA) data + about 100k robot episodes |
| Action output | Text tokens. "1 128 91 241 5 101 127 217" = terminate + 6 degrees of freedom (DoF) deltas + gripper. 256 bins. |
| Generalization | About 2x over baselines |
| Emergent skills | 3x (symbol understanding, reasoning, human recognition) |
| Language-Table | 90% vs 77% |
| Inference rate | 1 to 3 Hz (55B), about 5 Hz (5B) |
| Finding | Co-fine-tuning beats fine-tuning on robot data alone |

**Source.** [RT-2 project page](https://robotics-transformer2.github.io/), [arXiv 2307.15818](https://arxiv.org/abs/2307.15818)

#### Open X-Embodiment / RT-X (Oct 2023)

> **Plain words.** Many labs pooled their robot data. The pool trains the RT-1-X and RT-2-X models.

| Fact | Value |
|---|---|
| Datasets | 60 |
| Embodiments | 22 |
| Institutions | 21 (some summaries say 34 labs) |
| Real trajectories | 1M+ |
| Skills | 527 |
| Tasks | 160,266 |
| RT-1-X (35M) | Beats per-dataset baselines by 50% in the small-data regime |
| RT-2-X (55B) | 3x emergent-skill improvement over RT-2 |
| Example of the gain | Learns "on" vs "near" spatial language from other robots' data |

**Source.** [RT-X project page](https://robotics-transformer-x.github.io/), [arXiv 2310.08864](https://arxiv.org/abs/2310.08864)

#### Octo (May 2024)

> **Plain words.** A transformer policy with a diffusion head that writes the actions. It comes in 27M and 93M sizes.

| Fact | Value |
|---|---|
| Architecture | Transformer policy with diffusion action head |
| Pretraining data | 800k OXE episodes |
| Checkpoints | 27M (Small) and 93M (Base) |
| Conditioning | Goal image or language |
| Fine-tuning | Possible for new observation/action spaces |

**Source.** [Octo project page](https://octo-models.github.io/), [arXiv 2405.12213](https://arxiv.org/abs/2405.12213)

#### OpenVLA (Jun 2024)

> **Plain words.** A 7B model that turns images and text into action tokens. It overwrites the 256 least-used Llama tokens with its action bins.

| Fact | Value |
|---|---|
| Size | 7B |
| Architecture | Prismatic VLM: fused DINOv2 + SigLIP encoder, then a projector, then Llama-2 7B |
| Training data | 970k OXE episodes |
| Training compute | 64 A100s for about 15 days |
| Versus RT-2-X (55B) | Beats it by 16.5% absolute across 29 tasks |
| LoRA (low-rank adaptation) fine-tuning | 1.4% of parameters matches full fine-tuning |
| Control loop in evaluation | 5 Hz (Franka tabletop), 15 Hz (DROID) |
| Action | 7-D, 256 bins, overwriting the 256 least-used Llama tokens |

**Source.** [OpenVLA project page](https://openvla.github.io/), [arXiv 2406.09246](https://arxiv.org/abs/2406.09246)

#### OpenVLA-OFT (Feb 2025)

> **Plain words.** A fine-tuning recipe for OpenVLA. It writes all actions of a chunk in one pass, as continuous numbers.

| Fact | Value |
|---|---|
| Name | "Optimized Fine-Tuning" |
| Decoding | Parallel (bidirectional attention over empty action embeddings) |
| Actions | Continuous actions + L1 regression |
| Action chunking | $`K = 8`$ for LIBERO, $`K = 25`$ for ALOHA |
| Option | FiLM language conditioning (OFT+) |
| LIBERO 4-suite average | 97.1% vs 76.5% for standard fine-tuned OpenVLA |
| Throughput | 26x action-generation throughput |
| Latency | 3x lower |
| Control rate | Enables 25 to 50 Hz bimanual control on ALOHA |
| Ablation | Dropping the OpenVLA pretrained init costs about 5 points |

**Source.** [OpenVLA-OFT project page](https://openvla-oft.github.io/), [arXiv 2502.19645](https://arxiv.org/abs/2502.19645)

### 2.2 Physical Intelligence: pi0 to pi0.7 and Knowledge Insulation

#### pi0 (Oct 2024)

> **Plain words.** A 3B vision-language model plus a flow-matching action expert of about 300M. The expert writes 50 steps at once.

| Fact | Value |
|---|---|
| Backbone | PaliGemma 3B VLM |
| Action expert | About 300M, flow-matching |
| Output | 50-step chunks at 50 Hz |
| Pretraining | 10k+ hours across 7 robot configurations and 68 tasks (plus OXE) |
| Post-training | Per task |
| Tasks | Laundry folding, table bussing, grocery bagging, box assembly |

**Source.** [Hugging Face blog on pi0](https://huggingface.co/blog/pi0), [pi0 paper PDF](https://www.pi.website/download/pi0.pdf), [openpi on GitHub](https://github.com/Physical-Intelligence/openpi)

#### FAST and pi0-FAST (Jan 2025)

> **Plain words.** FAST turns an action chunk into a few tokens. It compresses the chunk before the model reads or writes it.

**Steps.** FAST stands for Frequency-space Action Sequence Tokenization. The pipeline:

1. Quantile-normalize the actions.
2. Apply a DCT to each dimension.
3. Quantize.
4. Apply BPE.

| Fact | Value |
|---|---|
| Tokens for each chunk | About 30 to 60 (about 10x fewer than binning) |
| Training cost | pi0-FAST matches pi0 with about 5x less training |
| Zero-shot result | First generalist policy trained on full DROID that works zero-shot in new labs |
| FAST+ | Universal tokenizer trained on 1M action sequences |
| Drawback | Autoregressive decoding is slower than flow matching at inference |

**Source.** [FAST research page](https://www.pi.website/research/fast), [arXiv 2501.09747](https://arxiv.org/abs/2501.09747)

#### pi0.5 (Apr 2025)

> **Plain words.** One model decodes a language subtask first. Then the action expert writes the actions.

**Co-training data.** pi0.5 trains on all of these together:

- About 400 h of mobile-manipulation data.
- Other-robot data.
- Multi-environment static-robot data.
- Web VLM data.
- Verbal-instruction data.
- Subtask labels.

**Steps.** Hierarchical inference inside one model:

1. Decode a language subtask token sequence.
2. The 300M flow action expert produces 50 joint-space actions.

| Fact | Value |
|---|---|
| Tasks | Cleans kitchens and bedrooms in unseen homes (10 to 15 min tasks) |
| Ablation: multi-environment robot data | Removing it hurts most |
| Ablation: cross-embodiment data | Matters everywhere |
| Ablation: web data | Matters most for OOD objects |
| Number of training environments | Performance rises steadily. At about 100 environments it approaches a model trained in the test home. |

**Source.** [pi0.5 blog](https://www.pi.website/blog/pi05), [arXiv 2504.16054](https://arxiv.org/abs/2504.16054)

#### Knowledge Insulation (May 2025)

> **Plain words.** Train the backbone on tokens. Train the action expert on continuous actions. Keep the expert from changing the backbone.

**Idea.** Train the backbone on FAST tokens (next-token prediction). Train the continuous action expert at the same time. Stop the gradients from the expert into the VLM.

| Fact | Value |
|---|---|
| Training steps | pi0.5+KI needs 7.5x fewer than pi0 on bussing |
| Shirt folding | About 55% (KI), about 50% (joint), about 30% (pi0) |
| Bussing runtime | About 400 s vs about 800 s for pi0-FAST |
| Web data | Co-training on web data "boosts generalization most" |

**Source.** [Knowledge Insulation research page](https://www.pi.website/research/knowledge_insulation)

#### pi-star 0.6 and RECAP (Nov 2025)

> **Plain words.** The policy learns from demos, from its own runs and from human corrections. It also reads a score that says how good an action is.

**Idea.** The model pi\*0.6 (pi-star 0.6 in the headings) uses RECAP.
RECAP stands for RL with Experience and Corrections via Advantage-conditioned Policies.

- A value function trains on demos, autonomous rollouts and teleoperated interventions.
- The policy conditions on advantage.

| Fact | Value |
|---|---|
| Throughput and failure rate | Doubles throughput and cuts failure rate about 2x on the hardest tasks |
| Espresso making | Ran 18 h |
| Laundry | Folded 50 novel laundry items in a new home |
| Factory boxes | Assembled/labeled 59 |

**Source.** [arXiv 2511.14759](https://arxiv.org/abs/2511.14759), [pistar06 PDF](https://www.pi.website/download/pistar06.pdf)

#### pi0.7 (Apr 16 2026)

> **Plain words.** One generalist model does the work of many specialists. You steer it with language and other inputs.

| Fact | Value |
|---|---|
| Type | "Steerable" generalist |
| Conditioning | Language, metadata, control modality and visual subgoals (from a world model) |
| Training | Distills RECAP specialists into one model with equal-or-better performance |
| T-shirt/shorts laundry | About 80% success with 1.5x specialist throughput |
| Cross-embodiment laundry | Matches first-time expert teleoperators |
| Not disclosed | Model size and data hours |

**Source.** [pi0.7 blog](https://www.pi.website/blog/pi07)

### 2.3 NVIDIA Isaac GR00T N1 to N1.7

#### GR00T N1 (Mar 18 2025, GTC)

> **Plain words.** A 2.2B model with two parts. A vision-language part reads the scene. A fast flow-matching part writes the actions.

| Fact | Value |
|---|---|
| Size | 2.2B params (1.34B Eagle-2 VLM) |
| Design | Dual system |
| VLM rate | About 10 Hz on L40 |
| Action part | Flow-matching diffusion transformer (DiT) at 120 Hz with $`K = 4`$ denoising steps |
| Encoders and decoders | Embodiment-specific multilayer perceptrons (MLPs) |
| Pretraining compute | About 50k H100-hours |
| Latent actions | A VQ-VAE makes action-less video a "LAPA embodiment" |

**Data pyramid.** From the base to the peak:

- Web data and human egocentric video (Ego4D, EPIC-KITCHENS, Assembly-101).
- Synthetic data:
  - 827 h of video-model "neural trajectories", generated from 88 h of in-house GR-1 teleop, about 105k L40-GPU-hours.
  - 780k DexMimicGen sim trajectories = 6,500 h, generated in 11 h.
- Real teleop at the peak.

**Numbers.** Results, GR00T N1 vs a baseline:

| Setting | Result |
|---|---|
| Sim, 100 demos/task: RoboCasa | 32.1% vs Diffusion Policy (DP) 25.6% |
| Sim, 100 demos/task: DexMimicGen | 66.5% vs 56.1% |
| Sim, 100 demos/task: GR-1 tabletop | 50.0% vs 32.7% |
| Real GR-1, full data | 76.8% vs 46.4% |
| Real GR-1, 10% data | 42.6% vs 10.2% |

**Source.** [arXiv 2503.14734](https://arxiv.org/abs/2503.14734)

#### GR00T N1.5 (Jun 2025)

> **Plain words.** An update of N1 with a better backbone. The VLM stays frozen during training.

| Fact | Value |
|---|---|
| Backbone | Eagle 2.5, with better grounding: 40.4 intersection over union (IoU) vs 35.5 for Qwen2.5-VL on GR-1 grounding |
| VLM | Frozen during training |
| Adapter | Simplified |
| Objective | FLARE future-latent alignment |
| Synthetic data | DreamGen |
| Language following | The model card reports large gains on GR-1: 46.6% to 93.3% (unverified in session) |

**Source.** [Isaac-GR00T on GitHub](https://github.com/NVIDIA/Isaac-GR00T), [GR00T N1.5 explained](https://learnopencv.com/gr00t-n1_5-explained/)

#### GR00T N1.6 (Dec 15 2025)

> **Plain words.** An update with a larger action transformer. The top layers of the VLM are unfrozen.

| Fact | Value |
|---|---|
| Dates | Published Dec 15 2025. Announced around CoRL/GTC DC late 2025. |
| VLM | Internal Cosmos-2B VLM variant (GitHub names it Eagle-Block2A-2B-v2) |
| DiT | 2x larger (32 vs 16 layers) |
| Adapter | Removed |
| VLM layers | Top-4 unfrozen |
| Action chunks | State-relative |
| Pretraining additions | Bimanual YAM, AgiBot Genie-1, simulated Galaxea R1 Pro (BEHAVIOR) |
| Pretraining additions: whole-body | Unitree G1 whole-body loco-manipulation via decoupled whole-body control (WBC) / GEAR-SONIC |
| Result | Outperforms N1.5 on sim and real |
| NVIDIA notes | It converges faster but overfits without care. Language following and OOD generalization remain hard. |

**Source.** [GR00T N1.6 page](https://research.nvidia.com/labs/gear/gr00t-n1_6/), [GR00T-WholeBodyControl on GitHub](https://github.com/NVlabs/GR00T-WholeBodyControl)

#### GR00T N1.7 (2026, GA)

> **Plain words.** A 3B update with a new backbone. It adds 20k h of human egocentric video to pretraining.

| Fact | Value |
|---|---|
| Size | 3B params |
| Backbone | Cosmos-Reason2-2B (Qwen3-VL architecture) |
| DiT | 16-layer flow-matching |
| Dimensions | State/action dim 132, action horizon 40 |
| Action space | Relative end-effector (EEF) |
| Pretraining data | +20k h EgoScale human egocentric video |
| Versus N1.6 | Comparable, with better generalization/language following |
| Fine-tuned checkpoints | LIBERO, DROID, SimplerEnv Bridge/Fractal |
| Custom embodiment | SO-100 example |
| Inference | On 16 GB+ GPUs, including Jetson AGX Thor/Orin. TensorRT export. |
| Fine-tuning | Needs 40 GB+ |
| Data format | LeRobot-v2-style parquet + mp4 + `meta/modality.json` |

**Source.** [Isaac-GR00T on GitHub](https://github.com/NVIDIA/Isaac-GR00T)

### 2.4 Google DeepMind Gemini Robotics

#### Gemini Robotics (Mar 2025)

> **Plain words.** A VLA with a separate embodied-reasoning model. Both build on Gemini 2.0.

| Fact | Value |
|---|---|
| Parts | VLA + Gemini Robotics-ER (embodied reasoning) |
| Base | Gemini 2.0 |

#### Gemini Robotics On-Device (Jun 2025)

> **Plain words.** A Gemini VLA that runs locally. You can fine-tune it.

| Fact | Value |
|---|---|
| Claim | First fine-tunable, locally running Gemini VLA |
| Training | ALOHA |
| Adapted to | Bi-arm Franka FR3 and Apptronik Apollo |
| Adaptation | 50 to 100 demonstrations |
| Tools | SDK with MuJoCo evaluation |

**Source.** [DeepMind blog on On-Device](https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/)

#### Gemini Robotics 1.5 / ER 1.5 (Sep 2025)

> **Plain words.** The reasoning model orchestrates the VLA. The VLA can reason in language between actions.

| Fact | Value |
|---|---|
| Multi-embodiment learning | Motion Transfer (ALOHA 2, bi-arm Franka, Apollo) |
| "Thinking" mode | Interleaves natural-language reasoning with actions |
| Agentic framework | ER orchestrates the VLA |

**Source.** [arXiv 2510.03342](https://arxiv.org/abs/2510.03342)

#### Gemini Robotics 2 / ER 2 / On-Device 2 (Jul 30 2026)

> **Plain words.** An update for whole-body humanoid control and for several dual-arm systems.

| Fact | Value |
|---|---|
| Whole-body humanoid control | Apptronik Apollo 2 |
| Dual-arm systems | Franka Duo, Dexmate, SO101, Trossen |
| Collaboration | Multi-robot |
| Reported whole-body task success | 45.7% to 76.3% |
| Reported gripper task success | 74.2% to 89.6% |
| New embodiments | "a few hours of adaptation, typically <200 examples" |
| Safety | ASIMOV-Agentic safety benchmark |
| On-Device 2 (Gemma-based) model card | SO101 53.3% vs 6.7% (v1). Dexmate 75.6% vs 33.3%. |
| On-Device 2 limitations | No mobile / whole-body, weak on high-DoF |

**Source.** [Gemini Robotics 2 blog](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/), [On-Device 2 model card](https://deepmind.google/models/model-cards/gemini-robotics-on-device-2/)

### 2.5 Figure Helix (Feb 2025)

> **Plain words.** Two parts. A slow 7B VLM outputs a latent. A fast 80M transformer turns it into upper-body targets.

| Fact | Value |
|---|---|
| S2 | 7B open-weight VLM at 7 to 9 Hz, outputs a latent |
| S1 | 80M transformer at 200 Hz |
| S1 output | Full upper-body targets: wrist poses, finger flexion/abduction, torso, head |
| Data | About 500 h of multi-robot, multi-operator teleop (less than 5% of prior VLA datasets) |
| Labels | Auto-labeled with hindsight VLM prompts |
| Weights | Single weight set |
| Hardware | Runs on two embedded low-power GPUs |
| Claim | Zero-shot pick of thousands of novel household objects |

**Source.** [Figure Helix announcement](https://www.figure.ai/news/helix)

### 2.6 Hugging Face SmolVLA and LeRobot

#### SmolVLA (Jun 2025)

> **Plain words.** A small VLA of about 450M params. It learned from community robot data.

| Fact | Value |
|---|---|
| Size | About 450M |
| VLM | SmolVLM2 (SigLIP + SmolLM2) |
| Action expert | About 100M, flow-matching, hidden size 75% of the VLM |
| VLM layers | Skips the upper half |
| Visual tokens | 64 per frame (PixelShuffle from 1024) |
| Attention | Alternating cross/self |
| Pretraining data | 487 community LeRobot datasets, about 10M frames, less than 30k episodes (SO-100) |
| Versus ACT | Beats ACT on LIBERO / Meta-World |
| Real SO-100 result | About 78% after community pretraining (+26.6 points over 51.7% from scratch) |
| Async inference: time | About 30% faster task completion (9.7 s vs 13.75 s) |
| Async inference: throughput | 2x (19 vs 9 tasks) |

**Source.** [Hugging Face blog on SmolVLA](https://huggingface.co/blog/smolvla)

#### LeRobot dataset format and policies

> **Plain words.** LeRobot stores robot data in one format. It hosts many policies.

**Dataset v3.** The parts:

- Chunked parquet files for states/actions.
- Chunked mp4 files, one set per camera.
- A `meta/episodes` parquet.
- `stats.json`.
- `tasks.jsonl`.

**Policies.** LeRobot offers these:

- ACT.
- Diffusion.
- VQ-BeT.
- pi0, pi0-FAST, pi0.5.
- SmolVLA.
- GR00T N1.7.
- HIL-SERL, with these parts:
  - An actor/learner pair over gRPC.
  - A reward classifier.
  - Gamepad / leader-arm interventions.
  - End-effector (EE) space bounds.
- TD-MPC.

**Source.** [LeRobot on GitHub](https://github.com/huggingface/lerobot), [LeRobot dataset v3 blog](https://huggingface.co/blog/lerobot-datasets-v3), [HIL-SERL docs](https://huggingface.co/docs/lerobot/hilserl)

### 2.7 Action heads and imitation-learning building blocks

#### ACT and ALOHA (Apr 2023)

> **Plain words.** A model that predicts a whole chunk of future moves at once. It learned from 50 demos for each task.

| Fact | Value |
|---|---|
| Size | About 80M params |
| Vision | ResNet-18 x4 cameras (480x640) |
| Generative model | Conditional variational autoencoder (CVAE) with Kullback-Leibler (KL) weight 10 |
| Loss | L1 |
| Action chunk | $`k = 100`$ at 50 Hz |
| Temporal ensembling | $`w_i = \exp(-m i)`$ with $`m = 0.01`$ |
| Demonstrations | 50 (10 to 20 min) per task |
| Chunking ablation | 1% to 44% ($`k = 1`$ to $`k = 100`$) |
| Hardware | ALOHA hardware about USD 20k |

**Numbers.** Real-task success:

| Task | Success |
|---|---|
| Slide ziploc | 88% |
| Slot battery | 96% |
| Open cup | 84% |
| Thread velcro | 20% |
| Prep tape | 64% |
| Put on shoe | 92% |

**Source.** [arXiv 2304.13705](https://arxiv.org/abs/2304.13705)

#### Diffusion Policy (Mar 2023)

> **Plain words.** Start from noise and clean it step by step into an action chunk. This can handle several good ways to act.

| Fact | Value |
|---|---|
| Method | Denoising diffusion probabilistic model (DDPM) over action chunks |
| Horizons | $`T_o = 2`$, $`T_p = 16`$, $`T_a = 8`$ |
| Training | 100 DDPM steps |
| Inference | Denoising diffusion implicit model (DDIM), 10 steps |
| Variants | CNN (U-Net) and Transformer |
| Result | +46.9% average over prior state of the art (SOTA) on 12 tasks / 4 benchmarks |
| Property | Handles multimodal action distributions |

**Source.** [arXiv 2303.04137](https://arxiv.org/abs/2303.04137)

#### VQ-VLA (ICCV 2025)

> **Plain words.** A tokenizer that turns actions into codes from a learned codebook. More data made it better.

| Fact | Value |
|---|---|
| Tokenizer | VQ action tokenizer |
| Training data | More than 100x more (mostly synthetic) action trajectories |
| Gain | Up to +30% on long-horizon real tasks |
| Synthetic-to-real action gap | "marginal" |

**Source.** [arXiv 2507.01016](https://arxiv.org/abs/2507.01016)

### 2.8 Post-training: SFT, RL, preferences

#### RLPD (Feb 2023)

> **Plain words.** Learn online while you also reuse offline data. Take half of each batch from each source.

**Ingredients.**

- Soft Actor-Critic (SAC).
- Symmetric 50/50 sampling from offline and online buffers.
- LayerNorm critics.
- Large critic ensembles.
- High update-to-data ratio.
- No offline pretraining.

**Numbers.** About 2.5x improvement on D4RL / Adroit, including sparse reward.

**Source.** [arXiv 2302.02948](https://arxiv.org/abs/2302.02948)

#### HIL-SERL (Oct 2024)

> **Plain words.** A robot learns with RL, and a human corrects it during the run. A classifier tells it when a task succeeded.

**Ingredients.**

- RLPD with ImageNet-pretrained ResNet-10 features.
- A binary reward classifier (about 200 positive / 1000 negative frames).
- 20 to 30 demos.
- SpaceMouse interventions that go into both buffers.
- A Deep Q-Network (DQN) critic for the gripper.
- Impedance control.

| Fact | Value |
|---|---|
| Tasks | 13 (RAM/SSD/USB insertion, IKEA shelf, dashboard, timing belt, Jenga whipping, pan flipping...) |
| Success | About 100% in 1 to 2.5 h (timing belt 6 h) |
| HG-DAgger | 49.7% |
| Cycle time | 5.4 s vs 9.6 s |

**Source.** [arXiv 2410.21845](https://arxiv.org/abs/2410.21845)

#### iRe-VLA (Jan 2025)

> **Plain words.** Switch between two kinds of training. This keeps the training of a big VLA stable.

| Fact | Value |
|---|---|
| Method | Alternates online RL (the action head is the only part that trains) with SFT on successful trajectories |
| Goal | Keep 7B VLA training stable |

**Source.** [arXiv 2501.16664](https://arxiv.org/abs/2501.16664)

#### RIPT-VLA (May 2025)

> **Plain words.** Run each prompt several times. Compare each run with the others. Skip prompts where all runs give the same result.

**Ingredients.**

- A sparse binary reward.
- Dynamic rollout sampling: skip prompts whose $`K`$ rollouts all succeed or all fail.
- A leave-one-out advantage.
- Proximal Policy Optimization (PPO) style clipping.

| Fact | Value |
|---|---|
| OpenVLA-OFT | To 97.5% on LIBERO |
| QueST | +21.2% |
| 1-demo SFT | 4% to 97% in 15 iterations |

**Source.** [arXiv 2505.17016](https://arxiv.org/abs/2505.17016)

#### piRL (Oct 2025)

> **Plain words.** RL for VLAs that write actions by flow matching. Two variants turn the denoising into a decision process that RL can train.

| Fact | Value |
|---|---|
| Target | Flow-based VLAs (pi0, pi0.5) |
| Flow-Noise | Denoising as a discrete Markov decision process (MDP) with learnable noise, for exact log-likelihood |
| Flow-SDE | ODE-to-SDE (ordinary to stochastic differential equation), two-layer MDP |
| Result | Large gains in- and out-of-distribution with massively parallel simulation |

**Source.** [arXiv 2510.25889](https://arxiv.org/abs/2510.25889)

#### RLinf-VLA (Oct 2025)

> **Plain words.** One shared code base for RL on VLAs. RL policies generalize better than SFT policies on a real Franka.

| Fact | Value |
|---|---|
| Scope | Unified RL infra: OpenVLA, OFT; PPO, GRPO (group relative policy optimization); ManiSkill, LIBERO |
| LIBERO | 98.11% over 130 tasks |
| ManiSkill | 97.66% over 25 tasks |
| Real Franka | RL policies generalize better than SFT |
| Related finding (RL4VLA) | PPO beats DPO (direct preference optimization) and GRPO for VLAs |

**Source.** [arXiv 2510.06710](https://arxiv.org/abs/2510.06710)

#### GRAPE (Nov 2024)

> **Plain words.** Rank whole successful and failed trajectories. Train the VLA to prefer the successful ones.

| Fact | Value |
|---|---|
| Method | Trajectory-wise Preference Optimization (TPO) over success/failure trajectories |
| Constraints | VLM-proposed keypoint constraints |
| In-domain | +51.79% over base VLA |
| Unseen | +58.20% over base VLA |
| Versus OpenVLA-DPO | +33.14% |

**Source.** [arXiv 2411.19309](https://arxiv.org/abs/2411.19309)

### 2.9 Datasets, benchmarks, evaluation

#### DROID (Mar 2024)

> **Plain words.** A large robot dataset from many scenes and many collectors. Co-training on it beats OXE-trained policies.

| Fact | Value |
|---|---|
| Trajectories | 76k |
| Duration | 350 h |
| Scenes | 564 |
| Buildings | 52 |
| Tasks | 86 |
| Collectors | 50 |
| Institutions | 18 |
| Collection time | 12 months |
| Robot | Franka Panda + Robotiq 2F-85 |
| Cameras | 2x ZED 2 + wrist ZED Mini |
| Teleoperation | Quest 2 |
| Rate | 15 Hz |
| Co-training vs OXE-trained policies | +22 points in-distribution, +17 points OOD |

**Source.** [arXiv 2403.12945](https://arxiv.org/abs/2403.12945)

#### BridgeData V2 (Aug 2023)

> **Plain words.** A dataset of WidowX 250 robot runs. More data, more capacity and more skill variety help generalization.

| Fact | Value |
|---|---|
| Trajectories | 60,096 |
| Environments | 24 |
| Robot | WidowX 250 |
| Finding | More data / capacity / skill variety improves generalization |

**Source.** [arXiv 2308.12952](https://arxiv.org/abs/2308.12952)

#### AgiBot World (Mar 2025)

> **Plain words.** A dataset of about 1M trajectories from more than 100 robots in one facility.

| Fact | Value |
|---|---|
| Trajectories | 1,001,552 |
| Duration | 2,976 h |
| Tasks | 217 |
| Skills | 87 |
| Scenes | 106 |
| Robots | 100+ AgiBot G1 |
| Facility | 4,000 m2 (domestic, retail, industrial, restaurant, office) |
| Hardware | Dexterous hands, tactile |
| Quality control | Human-in-the-loop quality assurance (QA) |
| GO-1 | ViLLA latent-action policy, open-sourced Sep 2025 |
| License | CC BY-NC-SA |

**Source.** [arXiv 2503.06669](https://arxiv.org/abs/2503.06669)

#### RoboMIND (Dec 2024 / RSS 2025)

> **Plain words.** A teleoperation dataset from several robot types.

| Fact | Value |
|---|---|
| Trajectories | 107k teleop |
| Tasks | 479 |
| Object classes | 96 |
| Robots | Franka, UR5e, AgileX dual-arm, humanoid with dexterous hands |

**Source.** [arXiv 2412.13877](https://arxiv.org/abs/2412.13877)

#### LIBERO (2023)

> **Plain words.** A benchmark of 130 tasks that a robot follows from text. VLA papers report the average of four suites.

| Fact | Value |
|---|---|
| Tasks | 130 language-conditioned |
| Suites | Spatial / Object / Goal (10 tasks each) |
| LIBERO-100 | 90 short + 10 long |
| Reporting | VLA papers report the 4x10 "LIBERO 4-suite" average |

**Source.** [arXiv 2306.03310](https://arxiv.org/abs/2306.03310)

#### RoboCasa (Jun 2024)

> **Plain words.** A simulated kitchen benchmark. Generated data beats human-only data.

| Fact | Value |
|---|---|
| Kitchen scenes | 120 |
| Objects | 2,500+ |
| Tasks | 100 (25 atomic, 75 composite) |
| Data finding | MimicGen data beats human-only |
| Sim co-training | Improves real performance |

**Source.** [arXiv 2406.02523](https://arxiv.org/abs/2406.02523)

#### SimplerEnv (May 2024)

> **Plain words.** Test real-robot policies in simulation. Check that the sim ranking matches the real ranking.

| Fact | Value |
|---|---|
| Purpose | Real-to-sim evaluation for Google Robot (Fractal) and WidowX (Bridge) policies |
| Metrics | MMRV and Pearson correlation between sim and real success rankings |

**Source.** [SimplerEnv project page](https://simpler-env.github.io/)

#### Data Scaling Laws in IL (Oct 2024)

> **Plain words.** More kinds of environments and objects help more than more demos in the same place.

| Fact | Value |
|---|---|
| Demos | More than 40k |
| Rollouts | More than 15k |
| Power law | In the number of environments and the number of objects |
| Demos per environment | Saturate |
| Collection effort | 4 collectors x 1 afternoon gives about 90% in novel settings |

**Source.** [arXiv 2410.18647](https://arxiv.org/abs/2410.18647)

## 3. Concepts explained

### 3.1 Behaviour cloning and why chunking matters

> **Plain words.** Behaviour cloning copies the demonstrator. Small mistakes pile up over time. Predicting a chunk of steps at once means fewer decisions.

**Rule.** Behaviour cloning (BC) minimizes the negative log-likelihood of the demonstrated action:

```math
\mathbb{E}_{(o, a) \sim \mathcal{D}}\left[ -\log \pi_\theta(a \mid o) \right]
```

| Policy head | Resulting loss |
|---|---|
| Gaussian | L2 |
| Laplace | L1 |

**Limit.** Errors compound. The per-step error is $`\epsilon`$ and the horizon is $`T`$. The bounds:

| Method | Bound |
|---|---|
| Behaviour cloning (Ross & Bagnell 2010) | $`O(\epsilon T^2)`$ |
| DAgger (Dataset Aggregation), which recovers | $`O(\epsilon T)`$ |

**Action chunking.**

- The policy predicts $`a_{t:t+k}`$ from $`o_t`$.
- It executes several steps open-loop.
- This divides the number of decisions by $`k`$.
- It also handles non-Markovian, pausing human demos.

**Numbers.** ACT ablation: in sim, success is 1% at $`k = 1`$ and 44% at $`k = 100`$.

**Temporal ensembling.** The policy re-queries at every step. It averages the overlapping predictions for the same timestep:

```math
\hat{a}_t = \frac{\sum_i w_i\, a_t^{(i)}}{\sum_i w_i}, \qquad w_i = \exp(-m i)
```

| Symbol | Meaning |
|---|---|
| $`a_t^{(i)}`$ | A prediction for timestep $`t`$ |
| $`i`$ | Index of the prediction. $`i = 0`$ is the oldest prediction. |
| $`m`$ | Weight parameter. A smaller $`m`$ incorporates new observations faster. ACT uses $`m = 0.01`$. |

**Limit.** The trade-off is chunk length against reactivity. Chunk lengths in use:

| Model | Chunk | Rate |
|---|---|---|
| OpenVLA-OFT on LIBERO | $`K = 8`$ | About 10 Hz |
| OpenVLA-OFT on ALOHA | $`K = 25`$ | 50 Hz |
| pi0 | 50 steps | 50 Hz (1 s) |

### 3.2 ACT: CVAE + Transformer

> **Plain words.** The model has a hidden code that absorbs how operators differ. It uses the code in training only. At test time the code is zero.

**Parts.**

| Part | Form | Note |
|---|---|---|
| Encoder | $`q(z \mid a_{t:t+k}, \text{joints})`$ gives $`z`$ | Used only in training |
| Decoder | $`\pi(a_{t:t+k} \mid \text{images}, \text{joints}, z)`$ | |

**Rule.** The loss, with $`\beta = 10`$:

```math
L = L_1(a, \hat{a}) + \beta\, D_{\mathrm{KL}}\left( q(z \mid \cdot) \,\Vert\, \mathcal{N}(0, I) \right)
```

**Steps at test time.** Set $`z = 0`$ (the prior mean). So the policy is deterministic.

**Why it matters.** The CVAE exists to absorb operator variability. So the L1 regression does not average across modes.

### 3.3 Diffusion Policy

> **Plain words.** Start from noise and clean it step by step into an action chunk. This keeps several good ways to act apart.

**Idea.** Model the conditional action distribution $`p(A_t \mid O_t)`$ with DDPM.

**Rule.** Training: sample a noise level $`k`$ and $`\epsilon \sim \mathcal{N}(0, I)`$. Minimize:

```math
\left\lVert \epsilon - \epsilon_\theta(O_t, A_t^0 + \epsilon_k, k) \right\rVert^2
```

**Rule.** Sampling, for $`k = K, \ldots, 1`$:

```math
A^{k-1} = \alpha_k \left( A^k - \gamma_k\, \epsilon_\theta(O_t, A^k, k) + \mathcal{N}(0, \sigma_k^2 I) \right)
```

**Numbers.** The settings of Diffusion Policy:

| Setting | Value |
|---|---|
| Observation frames | $`T_o = 2`$ |
| Predicted actions | $`T_p = 16`$ |
| Executed actions | $`T_a = 8`$ (receding horizon) |
| Training | 100-step DDPM |
| Inference | 10-step DDIM |

LeRobot notes that DDIM-10 keeps about 95% of the DDPM-100 performance on Push-T.

**Why it matters.** It gives multimodality without mode averaging. Training is stable.

**Limit.** The cost is the latency of iterative denoising. Hence the shift to flow matching with 4 to 10 steps.

### 3.4 Flow matching action experts (pi0, GR00T, SmolVLA)

> **Plain words.** Draw a straight line from noise to the action. Teach the network the speed along that line. At run time, follow the line in a few small steps.

**Rule.** Interpolate between the action $`A`$ and noise:

```math
A^\tau = \tau A + (1 - \tau)\, \epsilon, \qquad \epsilon \sim \mathcal{N}(0, I), \qquad \tau \in [0, 1]
```

Train $`v_\theta(A^\tau, o, \tau)`$ to predict the constant velocity $`u = \epsilon - A`$ (pi0 convention). The loss:

```math
\left\lVert v_\theta - u \right\rVert^2
```

| Symbol | Meaning |
|---|---|
| $`A^\tau`$ | The interpolation between the action and the noise |
| $`\tau`$ | The interpolation level, from 0 to 1 |
| $`v_\theta`$ | The velocity that the network predicts |
| $`u`$ | The constant target velocity |

**Steps of inference.**

1. Start at $`A^0`$ = noise.
2. Integrate the ODE with Euler steps.

```math
A^{\tau + \delta} = A^\tau + \delta\, v_\theta(A^\tau, o, \tau)
```

**Numbers.** The number of steps:

| Model | Steps |
|---|---|
| pi0 | $`\delta = 0.1`$ (10 steps) |
| GR00T N1 | $`K = 4`$ steps |

**Details.**

- pi0 samples $`\tau`$ from a Beta-shaped schedule that emphasizes high-noise levels ($`s = 0.999`$).
- The authors found this schedule important for a 50-step chunk.
- The expert is a separate small transformer: about 300M in pi0, about 100M in SmolVLA.
- The expert attends to the VLM's key-value (KV) cache.
- So the action tokens do not disturb the language stream ("mixture of transformers").

### 3.5 Discrete action tokens: binning, FAST, VQ

> **Plain words.** A robot action can become a short list of tokens. Binning makes long lists. FAST and VQ make short lists.

#### Binning (RT-2, OpenVLA)

- Each dimension becomes one of 256 uniform bins between the 1st and 99th percentile.
- This gives 7 tokens for each timestep.
- Autoregressive decoding of a 50-step chunk costs 350 sequential tokens. This is too slow.
- Highly correlated consecutive tokens give little learning signal per token.

#### FAST tokenizer steps and properties

**Steps.**

1. Take the per-dimension DCT of the (quantile-normalized) chunk.
2. Scale by $`\gamma`$ and round. This drops high-frequency detail.
3. Flatten the result, low-frequency first across dimensions.
4. Apply BPE to merge frequent patterns.

**Numbers.** About 30 to 60 tokens for each chunk.

**Properties.**

- Invertible up to quantization.
- Works as a black box across robots (FAST+ trained on 1M sequences).
- Training is about 5x cheaper than for diffusion pi0.
- Decoding is still autoregressive.

#### VQ codebooks (VQ-VLA, VQ-BeT)

- A learned codebook over action segments.
- It scales with (synthetic) action data.
- The synthetic-real gap in action space is small. So you can pretrain action tokenizers in sim.

### 3.6 Co-fine-tuning, knowledge insulation and data mixtures

> **Plain words.** Keep web data in training, so the model keeps its meaning. Do not let the action expert damage the language part.

**RT-2.** It keeps web VQA examples in the fine-tuning batch. So the VLM retains semantics ("co-fine-tuning").

**pi0.5 mixture.** It adds other-robot data, multi-environment data, verbal instructions and subtask labels. The ablation shows that the mixture is compensatory:

- Web data protects OOD-object semantics.
- Cross-embodiment data protects everything.

**Knowledge Insulation.**

- **Problem.** It solves a training-dynamics problem. Gradients from the continuous action expert corrupt the VLM's representations.
- **Idea.** Train the VLM on discrete FAST tokens (fast, representation-friendly). Stop the expert's gradient into the VLM.
- **Steps.** At inference, use only the fast continuous head.

### 3.7 System 1 / System 2 and asynchronous inference

> **Plain words.** One slow part thinks about meaning. One fast part moves the robot. A big model can compute the next chunk while the robot still runs the last one.

Three systems split slow semantic reasoning from fast control:

| System | Slow part | Fast part |
|---|---|---|
| Helix | 7B S2 at 7 to 9 Hz | 80M S1 at 200 Hz |
| GR00T | VLM at about 10 Hz | DiT at 120 Hz |
| pi0.5 | Language subtask | Actions |

- S2 emits a latent or a text subtask.
- S1 consumes it with the latest proprioception.

**Asynchronous inference (SmolVLA, openpi).**

- It overlaps the computation of chunk $`t+1`$ with the execution of chunk $`t`$.
- It triggers a new inference when the remaining action queue drops below a threshold.
- This hides the 100 to 500 ms latency of large models.
- Third parties reported about 485 ms per inference for pi0.5, unverified.

### 3.8 RL post-training

> **Plain words.** A policy can improve from its own runs and from human corrections. Each method below changes how the policy learns from them.

#### RLPD and HIL-SERL objective

**Rule.** The SAC objective and the target:

```math
\begin{aligned}
J &= \mathbb{E}\left[ Q(s, a) - \alpha \log \pi(a \mid s) \right]
\\ y &= r + \gamma \left( \min_j Q_j(s', a') - \alpha \log \pi(a' \mid s') \right)
\end{aligned}
```

**Steps.** How the training runs:

- Each batch is 50% offline (demos + interventions) and 50% online.
- The critics use LayerNorm and ensembles.
- The update-to-data ratio (UTD) is high.
- Human interventions run on the robot. They go into both buffers.
- So corrections shape the value function. The policy does not imitate them verbatim.
- Rewards come from a binary classifier.
- The action space holds bounded EE deltas.

#### RIPT-VLA advantage (RLOO-style)

RLOO means REINFORCE leave-one-out.

**Rule.** For $`K`$ rollouts of the same context with rewards $`r_1, \ldots, r_K`$:

```math
A_i = r_i - \frac{1}{K-1} \sum_{j \ne i} r_j
```

- The method drops contexts whose rollouts all agree (zero advantage).
- The update uses a PPO-clipped objective on the VLA's action log-probabilities.
- GRPO normalizes within a group.
- RL4VLA reports that PPO is more reliable than GRPO/DPO for VLAs.

#### Flow policies and RL

- The log-likelihoods of flow policies are intractable.
- piRL uses one of two fixes, so that you can apply PPO:
  - Flow-Noise: inject learnable noise into the denoising steps.
  - Flow-SDE: convert the ODE to an SDE.

#### RECAP method

**Source.** RECAP is the method of pi\*0.6. See [section 2.2](#pi-star-06-and-recap-nov-2025).

**Steps.**

1. Learn $`V(s)`$ on all experience.
2. Compute an advantage for each transition.
3. Condition the policy on the advantage (an "advantage token").
4. At deployment, condition on high advantage.

The data: demos + autonomous rollouts + expert interventions. These are the same three streams as in HIL-SERL, but offline at foundation-model scale.

#### Preference optimization with GRAPE

**Rule.** DPO on whole trajectories:

```math
L = -\log \sigma\left( \beta \left[ \log \frac{\pi_\theta(\tau_w)}{\pi_{\text{ref}}(\tau_w)} - \log \frac{\pi_\theta(\tau_l)}{\pi_{\text{ref}}(\tau_l)} \right] \right)
```

| Symbol | Meaning |
|---|---|
| $`\tau_w`$, $`\tau_l`$ | The two trajectories of a pair. The loss makes $`\tau_w`$ more likely relative to $`\tau_l`$. |
| $`\pi_{\text{ref}}`$ | The reference policy |
| $`\sigma`$ | The sigmoid function |

- The method sums the trajectory log-probs over steps.
- The pairs come from success/failure rollouts.
- Stage-wise VLM-proposed spatiotemporal constraints score the rollouts.

### 3.9 Data scaling and evaluation

> **Plain words.** Spend the collection budget on variety. More demos in one place help little.

**Rule.** The empirical law:

- Success is roughly a power law in the number of environments and objects.
- Demonstrations per (environment, object) pair saturate after tens of demos.

**Why it matters.** Spend the collection budget on these:

- Scene / object / lighting diversity.
- Cross-site collection (DROID: 564 scenes).
- Do not spend it on more demos in one cell.

**Real-to-sim evaluation (SimplerEnv).**

- It uses visual matching + variant aggregation.
- It validates the simulator with MMRV (mean maximum rank violation) and Pearson correlation. The comparison is against real rollouts across a set of policies.
- So sim can serve for continuous integration (CI) style regression testing of VLAs.

## 4. Numbers worth remembering

#### Numbers: RT-1 to OpenVLA-OFT

| Quantity | Value | Source |
|---|---|---|
| RT-1 data | 130k episodes, 700+ tasks, 13 robots, 17 months | RT-1 site |
| RT-1 model | 35M params | RT-1 site |
| RT-1 rate | 3 Hz | RT-1 site |
| RT-2 sizes | PaLI-X 55B, PaLM-E 12B | RT-2 site |
| RT-2 rate | 1 to 3 Hz (55B), about 5 Hz (5B) | RT-2 site |
| RT-2 generalization | About 2x generalization, 3x emergent | RT-2 site |
| Open X-Embodiment | 1M+ trajectories, 22 embodiments, 60 datasets, 21 institutions, 527 skills | OXE site |
| RT-1-X vs per-dataset baselines | +50% (small data) | OXE site |
| RT-2-X vs RT-2 | 3x emergent skills | OXE site |
| Octo data | 800k episodes | Octo paper |
| Octo size | 27M / 93M params | Octo paper |
| OpenVLA size | 7B | OpenVLA site |
| OpenVLA training | 970k episodes; 64 A100 x 15 days | OpenVLA site |
| OpenVLA vs RT-2-X | +16.5% on 29 tasks | OpenVLA site |
| OpenVLA LoRA | 1.4% params | OpenVLA site |
| OpenVLA-OFT on LIBERO | 97.1% vs 76.5% | OFT site |
| OpenVLA-OFT speed | 26x throughput, 3x lower latency | OFT site |
| OpenVLA-OFT chunk | $`K = 8`$ / $`K = 25`$ | OFT site |

#### Numbers: pi0 to pi0.7

| Quantity | Value | Source |
|---|---|---|
| pi0 size | PaliGemma 3B + 300M expert | HF blog |
| pi0 output | 50-step chunk at 50 Hz | HF blog |
| pi0 data | 10k+ h, 7 platforms, 68 tasks | HF blog |
| FAST tokens | 30 to 60 tokens/chunk (about 10x compression) | pi.website |
| FAST training | About 5x faster training | pi.website |
| FAST+ | Trained on 1M sequences | pi.website |
| pi0.5 data | About 400 h mobile-manip data | pi blog |
| pi0.5 environments | About 100 environments to match in-home training | pi blog |
| pi0.5 tasks | 10 to 15 min tasks | pi blog |
| KI training steps | 7.5x fewer training steps than pi0 | pi.website |
| KI bussing | 400 s vs 800 s (pi0-FAST) | pi.website |
| pi\*0.6 gain | 2x throughput, about 2x fewer failures | arXiv 2511.14759 |
| pi\*0.6 runs | 18 h espresso, 50 laundry items, 59 boxes | arXiv 2511.14759 |
| pi0.7 date | Apr 16 2026 | pi blog |
| pi0.7 result | About 80% laundry, 1.5x specialist throughput | pi blog |

#### Numbers: GR00T N1 to N1.7

| Quantity | Value | Source |
|---|---|---|
| GR00T N1 size | 2.2B (1.34B VLM) | arXiv 2503.14734 |
| GR00T N1 DiT | 120 Hz, $`K = 4`$ | arXiv 2503.14734 |
| GR00T N1 data | 88 h teleop to 827 h neural traj.; 780k sim traj. in 11 h | arXiv 2503.14734 |
| GR00T N1 compute | About 50k H100 h | arXiv 2503.14734 |
| GR00T N1 real GR-1 | 76.8% vs 46.4% DP; 10% data: 42.6% vs 10.2% | arXiv 2503.14734 |
| GR00T N1.6 | DiT 32 layers (2x); Dec 15 2025 | NVIDIA GEAR page |
| GR00T N1.7 model | 3B; Cosmos-Reason2-2B; 16-layer DiT | GitHub README |
| GR00T N1.7 dimensions | Horizon 40; 132-D state/action | GitHub README |
| GR00T N1.7 data | +20k h EgoScale | GitHub README |

#### Numbers: Gemini Robotics and Helix

| Quantity | Value | Source |
|---|---|---|
| Gemini Robotics On-Device date | Jun 2025 | DeepMind blog |
| Gemini Robotics On-Device adaptation | 50 to 100 demos to adapt | DeepMind blog |
| Gemini Robotics 2 date | Jul 30 2026 | DeepMind blog |
| Gemini Robotics 2 whole-body success | 45.7% to 76.3% | DeepMind blog |
| Gemini Robotics 2 new embodiment | Fewer than 200 examples | DeepMind blog |
| GR On-Device 2, SO101 | 53.3% (v1 6.7%) | model card |
| GR On-Device 2, Dexmate | 75.6% (v1 33.3%) | model card |
| Helix S2 | 7B @ 7 to 9 Hz | figure.ai |
| Helix S1 | 80M @ 200 Hz | figure.ai |
| Helix data | About 500 h teleop | figure.ai |

#### Numbers: SmolVLA, ACT and Diffusion Policy

| Quantity | Value | Source |
|---|---|---|
| SmolVLA size | 450M | HF blog |
| SmolVLA data | 487 datasets, about 10M frames, fewer than 30k episodes | HF blog |
| SmolVLA real SO-100 | About 78% (+26.6) | HF blog |
| SmolVLA async | 30% faster, 2x throughput | HF blog |
| ACT chunk | $`k = 100`$ @ 50 Hz | arXiv 2304.13705 |
| ACT ensembling | $`m = 0.01`$ | arXiv 2304.13705 |
| ACT KL weight | $`\beta = 10`$ | arXiv 2304.13705 |
| ACT demos | 50 demos/task | arXiv 2304.13705 |
| ACT chunk ablation | 1% to 44% | arXiv 2304.13705 |
| ACT hardware | USD 20k ALOHA | arXiv 2304.13705 |
| Diffusion Policy horizons | $`T_o = 2`$, $`T_p = 16`$, $`T_a = 8`$ | arXiv 2303.04137 |
| Diffusion Policy steps | DDPM 100 / DDIM 10 | arXiv 2303.04137 |
| Diffusion Policy result | +46.9% on 12 tasks | arXiv 2303.04137 |

#### Numbers: post-training methods

| Quantity | Value | Source |
|---|---|---|
| HIL-SERL tasks | 13 tasks | arXiv 2410.21845 |
| HIL-SERL success | About 100% in 1 to 2.5 h (belt 6 h) vs 49.7% HG-DAgger | arXiv 2410.21845 |
| HIL-SERL cycle time | 5.4 s vs 9.6 s | arXiv 2410.21845 |
| RIPT-VLA on LIBERO | OFT to 97.5% | arXiv 2505.17016 |
| RIPT-VLA 1-demo | 1 demo: 4% to 97% in 15 iterations | arXiv 2505.17016 |
| RLinf-VLA on LIBERO | 98.11% on 130 LIBERO tasks | arXiv 2510.06710 |
| RLinf-VLA on ManiSkill | 97.66% on 25 ManiSkill tasks | arXiv 2510.06710 |
| GRAPE gain | +51.79% in-domain, +58.20% unseen | arXiv 2411.19309 |
| GRAPE vs OpenVLA-DPO | +33.14% | arXiv 2411.19309 |

#### Numbers: datasets and benchmarks

| Quantity | Value | Source |
|---|---|---|
| DROID | 76k traj., 350 h, 564 scenes, 86 tasks, 50 collectors, 15 Hz | arXiv 2403.12945 |
| DROID co-training | +22 / +17 points | arXiv 2403.12945 |
| BridgeData V2 | 60,096 traj., 24 environments, WidowX 250 | arXiv 2308.12952 |
| AgiBot World | 1,001,552 traj., 2,976 h, 217 tasks, 87 skills, 106 scenes, 100+ robots | arXiv 2503.06669 |
| RoboMIND | 107k traj., 479 tasks, 96 object classes, 4 embodiments | arXiv 2412.13877 |
| LIBERO | 130 tasks (4 suites) | papers |
| RoboCasa | 120 scenes, 2,500+ objects, 100 tasks | papers |
| Data scaling law: size | More than 40k demos, more than 15k rollouts | arXiv 2410.18647 |
| Data scaling law: shape | Power law in environments and objects | arXiv 2410.18647 |
| Data scaling law: collection | About 90% from one afternoon x 4 collectors | arXiv 2410.18647 |

## 5. Interview questions with answer hints

#### Q1. Architecture of a modern VLA

**Question.** Walk me through the architecture of a modern VLA (pi0 / GR00T style). Where do the parameters go and why?

**Short answer.** A big VLM sees and reads. A small action expert writes the actions.

**Hint.**

- VLM backbone (2 to 3B) for perception + language.
- Small action expert (100 to 300M) trained with flow matching.
- Action chunk of 8 to 50 steps.
- Embodiment-specific state/action projectors.
- A separate expert keeps action gradients from harming language representations (Knowledge Insulation).
- System-2 at about 10 Hz, System-1 at 50 to 200 Hz.

#### Q2. Why OpenVLA-OFT gained 20 points on LIBERO

**Question.** Why did OpenVLA-OFT gain 20 points on LIBERO without changing the backbone?

**Short answer.** It changed how the model decodes and trains actions: in parallel, as continuous values, in chunks.

**Hint.**

- Parallel decoding + continuous L1 regression + chunking ($`K = 8`$).
- Autoregressive binning is slow (7 tokens/step) and gives weak gradient signal.
- 26x throughput enables 25 to 50 Hz.
- The pretrained init is still worth about 5 points.

#### Q3. Action chunking and temporal ensembling

**Question.** Explain action chunking and temporal ensembling, including the formula and its failure mode.

**Short answer.** Chunking predicts many steps at once. Temporal ensembling averages overlapping predictions. The failure modes: a late reaction to perturbations, and an average of conflicting modes.

**Hint.** The formula:

```math
\hat{a}_t = \frac{\sum_i \exp(-m i)\, a_t^{(i)}}{\sum_i \exp(-m i)}
```

- Reduces compounding error (1% to 44%).
- Open-loop chunks react late to perturbations.
- Ensembling smooths, but it can average conflicting modes.
- Choose $`k`$ by control rate x reaction time.

#### Q4. Diffusion, flow matching or FAST tokens

**Question.** Diffusion vs flow matching vs FAST tokens: when would you pick each?

**Short answer.** Use diffusion or flow for fast, dexterous control. Use FAST tokens for cheap pretraining. Use the hybrid (KI) for both.

**Hint.**

- Diffusion/flow for high-frequency dexterous control and multimodality (4 to 10 denoising steps).
- FAST when you want cheap autoregressive pretraining (about 5x) or to reuse large language model (LLM) infra. You accept slower decoding.
- Hybrid (KI) for the best of both.

#### Q5. The FAST tokenizer and why binning fails

**Question.** Describe the FAST tokenizer step by step and why naive binning fails at 50 Hz.

**Short answer.** Binning needs about 350 tokens for a chunk. FAST needs 30 to 60.

**Hint.** The FAST steps:

1. Quantile-normalize.
2. DCT per dimension.
3. Quantize.
4. BPE.

Why binning fails:

- 30 to 60 tokens with FAST, against about 350 with binning.
- Consecutive binned tokens are near-copies.
- So the next-token loss is trivial.
- The model learns little per token.

#### Q6. The pi0.5 ablation for a web-data budget

**Question.** Which ablation in pi0.5 would you cite when arguing for a web-data co-training budget?

**Short answer.** The one that shows what web data protects: out-of-distribution objects.

**Hint.**

- Removing web data hurts OOD-object generalization most.
- Removing multi-environment / cross-embodiment robot data hurts everything.
- About 100 environments suffice to match in-home training.

#### Q7. The data-scaling law and a collection plan

**Question.** Give the data-scaling law and what it implies for a collection plan.

**Short answer.** Buy diversity, not more demos in one place.

**Hint.**

- Success is roughly a power law in the number of environments and the number of objects.
- Demos per environment saturate.
- Buy diversity: DROID 564 scenes, +17 OOD points.
- Rotate scenes about every 20 min.
- Randomize tasks in the graphical user interface (GUI).
- Use cross-site collectors.

#### Q8. Teleop, scripted policies or autonomous rollouts

**Question.** How would you decide between teleop, scripted policies and autonomous rollouts for a new assembly task?

**Short answer.** Start with teleop. Scale with generated data. Add autonomous rollouts once success is above 30%.

**Hint.**

| Method | Use it when | Evidence |
|---|---|---|
| Teleop | For the initial 20 to 100 demos | ACT: 50/task; Gemini On-Device: 50 to 100 |
| Scripted / MimicGen-style generation | For scaling | RoboCasa: synthetic beats human-only |
| Autonomous rollouts + interventions | Once success is more than 30% | HIL-SERL, RECAP |

#### Q9. RLPD ingredients and symmetric sampling

**Question.** RLPD: what are the four ingredients and why does symmetric sampling matter?

**Short answer.** The four ingredients: 50/50 batches, LayerNorm critics, critic ensembles and a high update-to-data ratio.
The 50/50 batches keep the demo signal dense early.

**Hint.**

- The four ingredients: 50/50 offline-online batches, LayerNorm critic, critic ensemble, high UTD.
- Symmetric sampling keeps the demo signal dense early, without offline pretraining.
- HIL-SERL adds human interventions into both buffers.

#### Q10. HIL-SERL on timing-belt assembly

**Question.** HIL-SERL reached 100% on timing-belt assembly. What made it work, and what are the operational costs?

**Short answer.** A reward classifier, bounded actions, impedance control, visual features and human corrections made it work. The costs are robot time, false positives and resets.

**Hint.**

- What made it work:
  - A learned binary reward classifier.
  - EE-space action bounds.
  - Impedance control.
  - Pretrained visual features.
  - Corrections, not only demos.
- Costs:
  - 1 to 6 h of supervised robot time for each task.
  - Reward classifier false positives.
  - Reset engineering.

#### Q11. RL on a 7B VLA

**Question.** How do you apply RL to a 7B VLA without destroying it?

**Short answer.** Change little of the model, use sparse rewards, and keep SFT in the loop.

**Hint.**

- LoRA / action-head-only updates (iRe-VLA).
- Sparse success reward + leave-one-out advantage + dynamic sampling (RIPT-VLA).
- PPO clipping (RL4VLA: PPO beats GRPO/DPO).
- SFT interleaving.
- For flow heads, use Flow-Noise / Flow-SDE (piRL) to get log-likelihoods.

#### Q12. RECAP and HIL-SERL

**Question.** What is RECAP and how does it relate to HIL-SERL?

**Short answer.** RECAP uses the same three data streams as HIL-SERL. It learns the value offline and at larger scale.

**Hint.**

- Same three data streams (demos, rollouts, interventions).
- But offline value learning + advantage-conditioned policy at foundation-model scale.
- Result: 2x throughput, half the failures.
- pi0.7 distills RECAP specialists into one generalist.

#### Q13. A preference-optimization loop for a VLA

**Question.** Design a preference-optimization loop for a VLA.

**Short answer.** Pair success and failure trajectories. Apply a DPO loss on the trajectory log-probs.

**Hint.**

- GRAPE TPO: pair success/failure trajectories.
- DPO loss on trajectory log-probs.
- VLM-generated stage constraints for cheap labels.
- +33% over step-wise DPO.

#### Q14. LIBERO, RoboCasa and SimplerEnv

**Question.** Compare LIBERO, RoboCasa and SimplerEnv as evaluation tools.

**Short answer.** LIBERO is for regression tests, RoboCasa is for diversity, and SimplerEnv is for real-to-sim correlation.

**Hint.**

| Benchmark | Use |
|---|---|
| LIBERO | Saturated (more than 97%). Good for regression tests. |
| RoboCasa | Scene/object diversity with generated data. |
| SimplerEnv | Real-to-sim correlation (MMRV, Pearson). Sim can gate deployments. |

#### Q15. An evaluation pipeline that predicts real success

**Question.** How would you build an evaluation pipeline that predicts real-world success?

**Short answer.** Pair sim and real runs. Track rank correlation, throughput and intervention rate over long runs.

**Hint.**

- Paired sim/real runs per policy version.
- Rank correlation targets.
- Throughput and intervention-rate metrics (HIL-SERL, pi\*0.6).
- Long autonomous soak tests (18 h espresso).
- A/B across seeds.
- Per-task confidence intervals (50 rollouts give plus or minus 7 points).

#### Q16. The System-1 and System-2 split

**Question.** What is the System-1 / System-2 split, and how do you keep the fast loop safe when the slow loop lags?

**Short answer.** The fast loop keeps running on the last latent while the slow loop catches up.

**Hint.**

- Helix 7 to 9 Hz / 200 Hz, GR00T 10 Hz / 120 Hz.
- S1 keeps executing the last latent with fresh proprioception.
- A watchdog on latent age.
- Asynchronous inference with a queue threshold.

#### Q17. Knowledge Insulation

**Question.** Explain Knowledge Insulation and the failure it fixes.

**Short answer.** It stops the action-expert gradients from corrupting the VLM.

**Hint.**

- Action-expert gradients corrupt the VLM. Example: the robot grabs trash instead of following "spoon in dish".
- Train the VLM on FAST tokens. Stop the gradients.
- 7.5x fewer steps than pi0.

#### Q18. How much real data you need

**Question.** How much real data do you actually need?

**Short answer.** The models in the table use from 50 demos for each task to 10k+ hours.
Quality and diversity matter more than raw hours.

**Hint.**

| Model | Data |
|---|---|
| ACT | 50 demos/task |
| Gemini On-Device | 50 to 100 |
| Helix | 500 h total |
| GR00T N1 | 88 h teleop (+827 h generated) |
| pi0 | 10k+ h |
| SmolVLA | Fewer than 30k episodes |
| AgiBot | 3,000 h |

Quality/diversity dominates raw hours.

#### Q19. The GR00T N1 data pyramid

**Question.** Sketch GR00T N1's data pyramid and where synthetic data paid off.

**Short answer.** Web and human video form the base. Generated and sim data fill the middle. Real teleop sits on top.
With 10% of the real data, N1 comes within 3.8 points of DP on full data.

**Hint.**

- Web + human video (latent actions via VQ-VAE).
- Neural trajectories (video model, 10x augmentation, 105k L40 h).
- DexMimicGen sim (780k traj. in 11 h).
- Real teleop on top.
- N1 with 10% real data is within 3.8 points of DP on full data.

#### Q20. Evidence for cross-embodiment transfer

**Question.** Cross-embodiment: what evidence is there that other robots' data helps?

**Short answer.** Several models gain from other robots' data. Mixed frequencies and action spaces need care.

**Hint.**

- RT-1-X: +50% in the small-data regime.
- RT-2-X: 3x emergent skills.
- The pi0.5 ablation.
- Gemini 1.5 Motion Transfer.
- Gemini On-Device 2 adapts to SO101 / Dexmate.
- But OXE's mixed frequencies / action spaces require normalization and per-embodiment heads.

#### Q21. Cost of pretraining and fine-tuning a VLA

**Question.** What is the cost structure of pretraining vs fine-tuning a VLA?

**Short answer.** Pretraining needs many GPUs. LoRA fine-tuning can run on one GPU.

**Hint.**

| Item | Cost |
|---|---|
| OpenVLA pretraining | 64 A100 x 15 d |
| GR00T N1 pretraining | About 50k H100 h |
| LoRA on 1.4% of params | Matches full fine-tuning (FT) on one GPU |
| GR00T fine-tuning | Needs 40 GB+ |
| GR00T inference | 16 GB |

#### Q22. Deploying a 3B VLA with a 20 ms control period

**Question.** How would you deploy a 3B VLA on an industrial cell with 20 ms control period?

**Short answer.** Split the fast and slow loops. Let the chunk cover the inference latency.

**Hint.**

- S1/S2 decoupling.
- Chunking: $`K \times dt`$ must cover the inference latency.
- TensorRT / quantization (OpenVLA 4/8-bit).
- Jetson Thor for GR00T N1.7.
- Action queue + async inference.
- Safety layer (EE bounds, impedance).

#### Q23. The RIPT-VLA advantage estimator

**Question.** Explain the RIPT-VLA advantage estimator and why dynamic sampling matters.

**Short answer.** The method compares each rollout with the mean of the others. Groups with equal results give no gradient.

**Hint.**

- The advantage: $`A_i = r_i - \text{mean of others}`$.
- All-success / all-fail groups carry zero gradient, so resample contexts.
- The method needs only a sparse binary reward.

#### Q24. Assessing data value before training

**Question.** How do you assess data value (diversity, redundancy, task relevance) before training?

**Short answer.** Count scenes, objects and verbs. Measure coverage. Test mixtures by ablation.

**Hint.**

- Scene/object/verb counts (DROID de-dup verbs: 86 tasks).
- Embedding-based coverage.
- Per-environment demo saturation curves from the scaling law.
- Held-out influence via ablation mixtures (pi0.5-style).
- Reward-classifier filtering of failures.

#### Q25. LeRobot for a data lake

**Question.** LeRobot: what would you standardize on for a data lake, and why?

**Short answer.** Standardize on LeRobotDataset v3. One format serves many policies.

**Hint.**

- LeRobotDataset v3 (chunked parquet + mp4 + episode metadata + stats).
- Task strings.
- `modality.json` for GR00T.
- It supports ACT / Diffusion / pi0.5 / SmolVLA / GR00T N1.7 / HIL-SERL from one format.
- Hub-scale sharding.

#### Q26. RT-2 co-fine-tuning and its modern equivalent

**Question.** Why did RT-2's co-fine-tuning matter and what is its modern equivalent?

**Short answer.** It kept the web knowledge of the VLM. Today's mixtures keep it too.

**Hint.**

- RT-2 retains VQA data during fine-tuning. This leads to emergent symbol/reasoning skills.
- Today pi0.5's mixture and GR00T's frozen-VLM / KI achieve the same retention.

#### Q27. Diffusion Policy as a baseline

**Question.** Which numbers show Diffusion Policy is a strong baseline and where it loses to VLAs?

**Short answer.** It is strong against earlier imitation learning (IL). VLAs beat it in sim, on real GR-1 and on LIBERO.

**Hint.**

- It gains +46.9% over prior IL on 12 tasks.
- But GR00T N1 beats DP by 6.5 to 17 points in sim and 30 points on real GR-1.
- OFT beats DP on LIBERO.
- DP lacks language grounding and pretraining.

#### Q28. Problems of the first generation of VLAs

**Question.** What went wrong in the first generation of VLAs and what fixed it?

**Short answer.** Tokens were crude and slow. Chunking, continuous heads and better training fixed that.

**Hint.** What went wrong:

- Discrete tokens were crude and slow (RT-2 1 to 3 Hz).
- No chunking.
- Per-task fine-tunes.

The fixes:

- Chunking.
- Continuous heads.
- System-1/2.
- Co-training mixtures.
- RL post-training.

#### Q29. A simulator for data and for evaluation

**Question.** How do you use a simulator for data generation vs for evaluation without fooling yourself?

**Short answer.** Use sim to generate data. For evaluation, calibrate it against real runs.

**Hint.**

- Generation: MimicGen/DexMimicGen, RoboCasa (synthetic beats human-only), neural trajectories.
- Evaluation: calibrate with paired real runs (SimplerEnv).
- Report the correlation.
- Keep a real held-out suite.

#### Q30. Measures for a long-duration autonomy test

**Question.** What would you measure in a long-duration autonomy test and why?

**Short answer.** Measure throughput, failures, interventions, recovery and drift. They matter more than single-shot success.

**Hint.**

- Throughput (items/hour).
- Failure and intervention rate.
- Recovery success.
- Drift over hours (pi\*0.6: 18 h espresso, 59 boxes).
- These matter more than single-shot success for production.

#### Q31. A collection decision that changed evaluation

**Question.** Give an example of a decision at the collection stage that changed evaluation results.

**Short answer.** Scene rotation, auto-labeling, action bounds and subtask labels each changed the results.

**Hint.**

| Decision | Effect |
|---|---|
| DROID's scene-rotation protocol | +17 OOD points |
| Helix's hindsight VLM auto-labeling | Language following from 500 h |
| HIL-SERL EE-space action bounds | Tractable RL |
| pi0.5's subtask labels | Hierarchical inference |

#### Q32. Egocentric human video

**Question.** Where does egocentric human video fit in?

**Short answer.** It adds cheap diversity. It needs retargeting.

**Hint.**

- GR00T N1 latent actions from Ego4D etc.
- N1.7 adds 20k h EgoScale with relative-EEF actions to transfer priors.
- Gemini 1.5 Motion Transfer.
- Cheap diversity, but needs retargeting.

## 6. Sources

- RT-1: [site](https://robotics-transformer1.github.io/), [paper](https://arxiv.org/abs/2212.06817)
- RT-2: [site](https://robotics-transformer2.github.io/), [paper](https://arxiv.org/abs/2307.15818)
- Open X-Embodiment: [site](https://robotics-transformer-x.github.io/), [paper](https://arxiv.org/abs/2310.08864)
- Octo: [site](https://octo-models.github.io/), [paper](https://arxiv.org/abs/2405.12213)
- OpenVLA: [site](https://openvla.github.io/), [paper](https://arxiv.org/abs/2406.09246)
- OpenVLA-OFT: [site](https://openvla-oft.github.io/), [paper](https://arxiv.org/abs/2502.19645)
- pi0: [Hugging Face blog](https://huggingface.co/blog/pi0), [paper PDF](https://www.pi.website/download/pi0.pdf), [openpi on GitHub](https://github.com/Physical-Intelligence/openpi)
- FAST: [research page](https://www.pi.website/research/fast), [paper](https://arxiv.org/abs/2501.09747)
- pi0.5: [blog](https://www.pi.website/blog/pi05), [paper](https://arxiv.org/abs/2504.16054)
- Knowledge Insulation: [research page](https://www.pi.website/research/knowledge_insulation)
- pi\*0.6 / RECAP: [paper](https://arxiv.org/abs/2511.14759), [pistar06 PDF](https://www.pi.website/download/pistar06.pdf)
- pi0.7: [blog](https://www.pi.website/blog/pi07)
- GR00T N1: [paper](https://arxiv.org/abs/2503.14734). GR00T repo (N1.7): [Isaac-GR00T on GitHub](https://github.com/NVIDIA/Isaac-GR00T)
- GR00T N1.5 explainer: [learnopencv](https://learnopencv.com/gr00t-n1_5-explained/) (403 in session; facts from search snippets)
- GR00T N1.6: [NVIDIA GEAR page](https://research.nvidia.com/labs/gear/gr00t-n1_6/). WBC: [GR00T-WholeBodyControl on GitHub](https://github.com/NVlabs/GR00T-WholeBodyControl)
- Gemini Robotics On-Device: [DeepMind blog](https://deepmind.google/blog/gemini-robotics-on-device-brings-ai-to-local-robotic-devices/)
- Gemini Robotics 1.5: [paper](https://arxiv.org/abs/2510.03342)
- Gemini Robotics 2: [DeepMind blog](https://deepmind.google/blog/gemini-robotics-2-brings-whole-body-intelligence-to-robots/)
- Gemini Robotics On-Device 2 model card: [model card](https://deepmind.google/models/model-cards/gemini-robotics-on-device-2/)
- Figure Helix: [announcement](https://www.figure.ai/news/helix)
- SmolVLA: [Hugging Face blog](https://huggingface.co/blog/smolvla)
- LeRobot: [LeRobot on GitHub](https://github.com/huggingface/lerobot). Dataset v3: [blog](https://huggingface.co/blog/lerobot-datasets-v3). HIL-SERL guide: [docs](https://huggingface.co/docs/lerobot/hilserl)
- ACT / ALOHA: [paper](https://arxiv.org/abs/2304.13705)
- Diffusion Policy: [paper](https://arxiv.org/abs/2303.04137)
- VQ-VLA: [paper](https://arxiv.org/abs/2507.01016)
- RLPD: [paper](https://arxiv.org/abs/2302.02948)
- HIL-SERL: [paper](https://arxiv.org/abs/2410.21845)
- iRe-VLA: [paper](https://arxiv.org/abs/2501.16664)
- RIPT-VLA: [paper](https://arxiv.org/abs/2505.17016)
- piRL: [paper](https://arxiv.org/abs/2510.25889)
- RLinf-VLA: [paper](https://arxiv.org/abs/2510.06710)
- GRAPE: [paper](https://arxiv.org/abs/2411.19309)
- DROID: [paper](https://arxiv.org/abs/2403.12945)
- BridgeData V2: [paper](https://arxiv.org/abs/2308.12952)
- AgiBot World: [paper](https://arxiv.org/abs/2503.06669), [Agibot-World on GitHub](https://github.com/OpenDriveLab/Agibot-World)
- RoboMIND: [paper](https://arxiv.org/abs/2412.13877)
- LIBERO: [paper](https://arxiv.org/abs/2306.03310)
- RoboCasa: [paper](https://arxiv.org/abs/2406.02523)
- SimplerEnv: [site](https://simpler-env.github.io/), [paper](https://arxiv.org/abs/2405.05941)
- Data Scaling Laws in IL: [paper](https://arxiv.org/abs/2410.18647)

## 7. Uncertainties and things that could not be verified

> **Plain words.** These claims are open. The author could not check them, or the sources disagree.

1. **GR00T N1.6 backbone naming and dates.**
   - NVIDIA's GEAR page says "internal Cosmos-2B VLM variant".
   - The GitHub README calls the N1.6 backbone "Eagle-Block2A-2B-v2". It says N1.7 moved to Cosmos-Reason2-2B.
   - Treat both as the same internal 2B model family.
   - Release reports differ: CoRL/GTC DC announcement late 2025; weights Dec 15 2025; press coverage at CES/CVPR 2026.
   - Use "published Dec 15 2025".
   - Not disclosed: the N1.6 parameter count.
2. **GR00T N1.5 language-following jump (46.6% to 93.3%) and grounding IoU (40.4 vs 35.5).**
   - They come from search snippets of the model card / explainer (page returned 403).
   - Label them as "reported".
3. **Open X-Embodiment institution count.**
   - The paper says 21 institutions. Several summaries say 34 labs.
   - Use 21 institutions / 22 embodiments / 60 datasets.
4. **OpenVLA "~6 Hz on RTX 4090".**
   - Sources commonly quote this figure from the paper. This session did not confirm it.
   - The verified figures are the 5 Hz (Franka tabletop) and 15 Hz (DROID) evaluation loops.
5. **RT-2 "32% -> 62%" generalization.**
   - It is the commonly cited pair.
   - The RT-2 site only says "approximately 2x".
6. **pi0.5 ablation table values.**
   - As extracted: 86/83 in-dist, 94/94 OOD for the full model. They look column-swapped.
   - The qualitative ranking is reliable: multi-environment ranks above cross-embodiment, which ranks above web data. Web data is most important for OOD objects.
7. **piRL numeric gains.**
   - Examples: pi0 on LIBERO few-shot from about 57.6% to about 97.6%, pi0.5 from about 77.1% to about 98.3%.
   - The abstract does not confirm them.
   - Verified: only "significant improvements".
8. **RIPT-VLA.** It appears as 97.5% (abstract) and 97.6% (project page) on the LIBERO 4-suite.
9. **HIL-SERL task count.** 13 tasks per the paper summary used here. Some secondary sources cite fewer.
10. **Data-scaling-law specifics.**
    - Not re-verified: the exact number of environments/objects (for example 32) and the task list.
    - Verified: the power-law finding, and 40k demos / 15k rollouts.
    - Verified: the "one afternoon, 4 collectors, ~90%" result.
11. **AgiBot World trajectory count.** 1,001,552 (paper) vs 1,003,672 (GitHub Beta). Both are about 1.0M.
12. **RoboMIND.** An earlier version reported about 55k trajectories. The RSS 2025 version reports 107k.
13. **pi0.5 inference latency of about 485 ms.** It is from a third-party site (ay-robots.com), unverified.
14. **pi0 flow-matching timestep schedule.**
    - The schedule is Beta-shaped, with $`s = 0.999`$. The integration uses 10 Euler steps.
    - Both are from the pi0 paper as recalled. They were not re-fetched in this session.
15. **RLPD hyperparameters.** A critic ensemble of 10 and UTD 20. They are the paper's typical values. The abstract does not restate them.
16. **No company-specific facts.** This note includes no Agile Robots-specific facts. Do not present anything here as company-specific.
