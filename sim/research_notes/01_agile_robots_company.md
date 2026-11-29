# Agile Robots SE: company research for the interview

> **In one sentence.** This note answers what Agile Robots SE is and how to prepare for its Senior Robotic Learning Engineer interview.
> It covers the company facts, the products, the AI strategy, the concepts to explain and practice questions.

| Item | Value |
|---|---|
| Topic | Agile Robots SE: company research for the Senior Robotic Learning Engineer interview |
| Source | Web search (about 50 queries). Cross-checked against primary sources: company press releases, Wikipedia, TechCrunch, The Robot Report, heise, thyssenkrupp/IG Metall coverage, Bloomberg-via-TNW, Glassdoor snippets. [Section 6](#6-sources-list) lists each URL. |
| Compiled | Research date: 2026-09-07 |
| Read this when | You prepare for the Agile Robots interview. You need the company facts, the AI strategy, the concepts to explain or practice questions. |
| Search words | Franka Emika, FR3, Diana 7, Agile ONE, impedance control, data pyramid, data valuation, action chunking, Gemini Robotics, Cosmos, salary, interview |

## At a glance

1. **Who.** Agile Robots SE is a Munich robotics company, founded in 2018 as a DLR spin-off. Its house style is joint-torque sensing and compliant control.
   See [section 1](#1-executive-summary) and [section 2.1](#21-founding-founders-legal-form).
2. **Scale.** Revenue was about EUR 200M in 2024 and about EUR 300M in 2025. The target for 2026 is about EUR 600M.
   See [section 2.3](#23-revenue-and-headcount).
3. **Money.** The Series C of 2021 brought USD 220M, led by SoftBank Vision Fund 2. A round of about USD 800M was in early talks in Jun 2026.
   See [section 2.2](#22-funding-and-valuation).
4. **Growth by acquisitions.** The deals include Franka Emika, idealworks, BÄR Automation, audEERING, thyssenkrupp Automation Engineering and XNG. With Franka, Agile owns the FR3 research arm.
   See [section 2.6](#26-franka-emika-acquisition-2023-and-consequences) and [section 2.7](#27-other-acquisitions).
5. **Products.** Diana 7 and Thor arms, the Agile Hand, the Agile ONE humanoid, AgileCore software and idealworks mobile robots.
   See [section 2.5](#25-products).
6. **AI strategy.** Compute in the Industrial AI Cloud, Gemini Robotics with Google DeepMind, and NVIDIA Cosmos 3. A data pyramid of real data, simulation and video feeds the models.
   See [section 2.8](#28-ai-research-compute-partnerships-publications) and [section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd).
7. **Concepts to explain.** Impedance control closes the gap between vision and precision assembly. The action chunk must cover the inference latency on the edge computer.
   See [section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) and [section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency).
8. **Interview.** Glassdoor reports about 26 days and a difficulty of about 3/5. Section 5 decodes the job description and gives 20 questions with hints.
   See [section 5.1](#51-jd-decoded-line-by-line) and [section 5.2](#52-questions-with-answer-hints).
9. **Open points.** Funding totals, headcounts and some dates differ between the sources.
   See [section 7](#7-uncertainties-and-things-that-could-not-be-verified).

## Big picture

```mermaid
flowchart TD
    A["Agile Robots SE: DLR spin-off, 2018"] --> B["Acquisitions: Franka, idealworks, BAER, Krause, XNG, audEERING"]
    B --> C["Products: arms, Agile Hand, Agile ONE, AMRs, AgileCore"]
    C --> D["Torque sensing: contact-rich data"]
    D --> E["Data pyramid: real data, simulation, video"]
    E --> F["Training: Industrial AI Cloud, Gemini Robotics"]
    F --> G["Edge deployment: Jetson Thor, action chunks"]
    G --> H["Fleet data: the AI flywheel"]
    H --> E
    E --> I["The role: one pipeline from collection to evaluation"]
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
  - [2.1 Founding, founders, legal form](#21-founding-founders-legal-form)
  - [2.2 Funding and valuation](#22-funding-and-valuation)
  - [2.3 Revenue and headcount](#23-revenue-and-headcount)
  - [2.4 Locations](#24-locations)
  - [2.5 Products](#25-products)
  - [2.6 Franka Emika acquisition (2023) and consequences](#26-franka-emika-acquisition-2023-and-consequences)
  - [2.7 Other acquisitions](#27-other-acquisitions)
  - [2.8 AI research, compute, partnerships, publications](#28-ai-research-compute-partnerships-publications)
  - [2.9 Open roles in the AI Research (and Development) group](#29-open-roles-in-the-ai-research-and-development-group)
  - [2.10 Interview process, culture, pay](#210-interview-process-culture-pay)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 Force-moment sensing and image processing for intelligent precision assembly](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly)
  - [3.2 The data pyramid and the pipeline stages of the JD](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd)
  - [3.3 Action chunking, diffusion policies and edge latency](#33-action-chunking-diffusion-policies-and-edge-latency)
  - [3.4 The AI flywheel and what it implies for evaluation](#34-the-ai-flywheel-and-what-it-implies-for-evaluation)
  - [3.5 Real-to-sim-to-real and procedural generation](#35-real-to-sim-to-real-and-procedural-generation)
  - [3.6 Human and egocentric data](#36-human-and-egocentric-data)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
- [5. Job description decoded, then harvested/derived interview questions with answer hints](#5-job-description-decoded-then-harvestedderived-interview-questions-with-answer-hints)
  - [5.1 JD decoded line by line](#51-jd-decoded-line-by-line)
  - [5.2 Questions with answer hints](#52-questions-with-answer-hints)
  - [5.3 Likely interview format](#53-likely-interview-format)
- [6. Sources list](#6-sources-list)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| Text in double quotes | The words of the source, verbatim. A dollar sign in a quote stays as in the source. Outside quotes, money is USD or EUR. |
| "unverified", "not verified" | The research could not verify the claim. [Section 7](#7-uncertainties-and-things-that-could-not-be-verified) collects these points. |
| "reportedly", "reported" | A source reports the figure. The note does not claim more than the report. |
| "Inferred" | The interview format of [section 5.3](#53-likely-interview-format) is an inference, not a report. |
| "derived market estimate" | The senior pay band of EUR 95K to EUR 130K comes from public market data, not from the company. |
| "(low reliability)" | The source is weak. The note uses it only as a pointer. |
| See section 7 | The sources disagree on this point. The note flags the conflict at the place and collects it in [section 7](#7-uncertainties-and-things-that-could-not-be-verified). |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Key phrase.** | The wording of the original heading, in full. |
| J1 to J9 | The lines of the job description in [section 5.1](#51-jd-decoded-line-by-line). Our numbering, in the order of the original. |
| Q1 to Q20 | The questions of [section 5.2](#52-questions-with-answer-hints), with the numbers of the original. |

Real employee names appear only as quoted public spokespeople (CEO, SVP Ops).
Do **not** reuse them as interviewer personas.

| Goal | Read |
|---|---|
| A five-minute brief before the interview | [At a glance](#at-a-glance), [section 1](#1-executive-summary), [section 4](#4-numbers-worth-remembering) |
| Facts with their source URLs | [Section 2](#2-key-facts-with-source-urls), [section 6](#6-sources-list) |
| Technical talking points | [Section 3](#3-concepts-explained) |
| Interview practice | [Section 5.1](#51-jd-decoded-line-by-line), [section 5.2](#52-questions-with-answer-hints), [section 5.3](#53-likely-interview-format) |
| What is not certain | [Section 7](#7-uncertainties-and-things-that-could-not-be-verified) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Physical AI | The label of Agile Robots for itself: a "Physical AI" robotics company. In plain words: AI that acts through robots. | [Section 1](#1-executive-summary) |
| Cartesian impedance control | A control law that makes the arm act like a spring (stiffness) and a damper around a target pose. | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Wrench | Force and torque together. The robot estimates the external wrench from its torque sensors. | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Hybrid force/position control | Some directions follow a position, the other directions follow a force. A selection matrix splits them. | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Null space | The joint motions of a redundant arm that do not move the task. A 7-axis arm has one for a 6-D task. | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Momentum observer | An alternative way to estimate the external torque. | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| Data pyramid | Real robot data at the base, physical simulation in the middle, video and image data at the top. | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| Data valuation | Choosing the mixture weights of the data sources and which episodes to keep. | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| Facility-location coreset | A subset of the data chosen so that each item has a similar item in the subset. | [Section 5.2](#52-questions-with-answer-hints) |
| Foundation model, VLA | A large policy trained on a mixture of data sources. A VLA takes vision and language and outputs actions. | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| Action chunk | A block of future actions that the policy outputs at once. | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| Denoising iteration | One forward pass of a diffusion or flow head. The latency grows with the number of iterations. | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| Temporal ensembling | A method that smooths the boundaries between action chunks. | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| MagCache | A method that halves the denoising iterations, in the edge AI blog of Agile. | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| AI flywheel | The loop deploy, collect, train, iterate. | [Section 3.4](#34-the-ai-flywheel-and-what-it-implies-for-evaluation) |
| Real-to-sim-to-real | Rebuild the real cell and parts in simulation, generate data there, and use it on the real robot. | [Section 3.5](#35-real-to-sim-to-real-and-procedural-generation) |
| System ID | Identify contact parameters, such as friction and compliance, from logged data. | [Section 3.5](#35-real-to-sim-to-real-and-procedural-generation) |
| Egocentric video | Video from the view of the person who does the task. | [Section 3.6](#36-human-and-egocentric-data) |
| Retargeting | Map human hand motion to the kinematics of the robot hand. | [Section 3.6](#36-human-and-egocentric-data) |
| Industrial AI Cloud | The compute centre of Deutsche Telekom and NVIDIA in Munich. Agile Robots is an anchor customer. | [Section 2.8](#28-ai-research-compute-partnerships-publications) |
| Gemini Robotics | The robot foundation models of Google DeepMind. | [Section 2.8](#28-ai-research-compute-partnerships-publications) |
| Cosmos 3 | A learned world model of NVIDIA. It generates environments and video futures. It is not a physics engine. | [Section 2.8](#28-ai-research-compute-partnerships-publications) |
| Diana 7, Thor series | The 7-axis and the 6-axis robot arms of Agile Robots. | [Section 2.5](#25-products) |
| Agile Hand | The dexterous hand of Agile Robots: five fingers, 21 joints. | [Section 2.5](#25-products) |
| Agile ONE | The industrial humanoid of Agile Robots. | [Section 2.5](#25-products) |
| AgileCore, AgileAI | The control software of Agile Robots, and its natural-language task programming. | [Section 2.5](#25-products) |
| Franka Research 3 | The 7-DoF research arm of Franka Robotics: the de-facto standard academic research arm. | [Section 2.6](#26-franka-emika-acquisition-2023-and-consequences) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`\tau`$ | Joint torque | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`\tau_{\text{ext}}`$ | The estimate of the external torque | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`q`$, $`\dot{q}`$ | Joint positions and joint velocities | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`x`$, $`x_d`$ | The pose and the desired pose | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`J`$, $`J^{+}`$ | The Jacobian and its pseudo-inverse | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`K`$ (section 3.1) | The stiffness matrix, chosen per task direction | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`D`$ | The damping | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`g(q)`$ | Gravity compensation | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`C(q, \dot{q})`$ | The Coriolis and centrifugal term | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`S`$, $`I`$ | The selection matrix and the identity matrix | [Section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly) |
| $`s`$, $`w_s`$ | A data source and its mixture weight | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| $`\mathcal{D}_s`$ | The data of source $`s`$ | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| $`o`$, $`l`$, $`a`$ | Observation, language instruction, action | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| $`\pi_\theta`$ | The policy with the parameters $`\theta`$ | [Section 3.2](#32-the-data-pyramid-and-the-pipeline-stages-of-the-jd) |
| $`a_{t:t+H}`$, $`H`$ | An action chunk and its length in control steps | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| $`K`$ (section 3.3) | The number of denoising iterations | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| $`T_{\text{inf}}`$, $`T_{\text{pass}}`$ | The inference latency and the time of one forward pass | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| $`\Delta t`$ | The control period | [Section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency) |
| $`\operatorname{sim}(i, j)`$ | The similarity of the items $`i`$ and $`j`$ | [Section 5.2](#52-questions-with-answer-hints) |
| $`\epsilon`$ | The distance threshold for a near duplicate | [Section 5.2](#52-questions-with-answer-hints) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| 3C | Computers, communications and consumer electronics |
| ACT | Action Chunking with Transformers |
| AE | Automation Engineering (thyssenkrupp AE) |
| AG | Aktiengesellschaft (German stock corporation) |
| AGV | Automated guided vehicle |
| AMR | Autonomous mobile robot |
| APAC | Asia-Pacific |
| AR, VR | Augmented reality, virtual reality |
| BSP | Board support package |
| CAD | Computer-aided design |
| CEO | Chief executive officer |
| CI | Continuous integration |
| DAG | Directed acyclic graph |
| DLR | German Aerospace Center (Deutsches Zentrum für Luft- und Raumfahrt) |
| DoF | Degrees of freedom |
| FCI | Franka Control Interface |
| FP3 | Franka Production 3 |
| FP4, FP8 | 4-bit and 8-bit floating point |
| FR3 | Franka Research 3 |
| GPU | Graphics processing unit |
| HQ | Headquarters |
| HR | Human resources |
| HRB | Handelsregister B (German commercial register, section B) |
| HRI | Human-robot interaction |
| IL | Imitation learning |
| IMU | Inertial measurement unit |
| IP | Intellectual property |
| JD | Job description |
| KPI | Key performance indicator |
| LiDAR | Light detection and ranging |
| LLM | Large language model |
| LWR | Light-Weight Robot (DLR) |
| ML | Machine learning |
| MLOps | Machine learning operations |
| MoU | Memorandum of understanding |
| OEE | Overall equipment effectiveness |
| OEM | Original equipment manufacturer |
| P25, P75, P90 | The 25th, 75th and 90th percentile |
| PCB | Printed circuit board |
| PLC | Programmable logic controller |
| R&D | Research and development |
| RAG | Retrieval-augmented generation |
| RGB | Red, green, blue (a colour camera) |
| RL | Reinforcement learning |
| ROS | Robot Operating System |
| SDK | Software development kit |
| SE | Societas Europaea (European company); in "SE Asia": South-East Asia |
| SIPCOT | State Industries Promotion Corporation of Tamil Nadu |
| SVP, VP | Senior vice president, vice president |
| SWE | Software engineer |
| TFLOPS | Tera floating-point operations per second |
| TRI | Toyota Research Institute |
| TUM | Technical University of Munich |
| UMI | Universal Manipulation Interface |
| VLA | Vision-language-action model |
| VLM | Vision-language model |
| VSOP | Virtual stock option plan |
| WSJ | The Wall Street Journal |

## 1. Executive summary

> **Plain words.** Agile Robots builds robot arms, hands and humanoids. It grows by buying companies. It trains robot AI with large compute and partner models.

1. **Who they are.**
   - Agile Robots SE (Chinese name 思灵机器人) is a Munich-headquartered "Physical AI" robotics company.
   - Founded in 2018 as a spin-off of the DLR (German Aerospace Center) Institute of Robotics and Mechatronics.
   - Founders: Dr. Zhaopeng Chen (CEO) and Peter Meusel, with a founding group of about 10 DLR experts.
   - The house style is DLR heritage: joint-torque sensing in every axis, compliant/impedance control, dexterous hands.
2. **Scale.**
   - Revenue in 2024: about EUR 200M. It reportedly doubled every year since founding.
   - Revenue in 2025: about EUR 300M. Target for 2026: about EUR 600M.
   - Target for break-even: within 2 to 3 years.
   - Headcount grew from about 2,300 (mid-2025) to 2,500+ (Nov 2025) to 3,200+ (mid-2026).
   - The mid-2026 count comes after absorbing about 650 thyssenkrupp Automation Engineering staff.
   - "20,000+ robotic solutions installed worldwide" is the current boilerplate. It was "10,000+" until mid-2025.
3. **Money.** The funding history:
   - Pre-A, Jul 2019: Hillhouse, Sequoia China, Tinavi, Linear.
   - 2020: more than USD 130M raised.
   - **Series C, 9 Sep 2021: USD 220M, led by SoftBank Vision Fund 2.** The valuation was above USD 1B ("Germany's first robotics unicorn").
   - Other Series C investors: Chimera (Abu Dhabi), GL Ventures, Sequoia China, Linear Capital.
   - Strategic Series C investors: Xiaomi, Foxconn Industrial Internet, Midas.
   - Bloomberg, 2 Jun 2026: early talks for a round of about USD 800M. SoftBank: more than USD 300M.
4. **Product stack.**
   - **Arms.**
     - Diana 7: 7-axis, 7 kg, 923 mm, torque sensors in all 7 joints, 0.5 N force-control accuracy, ±0.05 mm.
     - Thor series: 6-axis, 3/7/12/20 kg.
     - Yu 5 Industrial cobot.
     - Franka Research 3 (FR3) / Production 3 (via Franka Robotics).
   - **Hands.** Agile Hand: 5 modular fingers, 21 joints, 15 to 16 DoF, 1.5 kg, 10 N fingertip force, 1 kHz.
     - DoF: degrees of freedom.
   - **Humanoid.** **Agile ONE**, launched 19 Nov 2025: 174 cm, 69 kg, 40 DoF, 20 kg payload, 2 m/s.
   - **Mobile.** idealworks iw.hub autonomous mobile robots (AMRs; 850+ at BMW). BÄR Automation automated guided vehicles (AGVs).
   - **Software.** **AgileCore** and **AgileAI** (LLM/VLM natural-language task programming).
     - LLM: large language model. VLM: vision-language model.
   - Medical robotics is a side line.
5. **Franka Emika (2 Nov 2023).**
   - Agile bought the insolvent Munich cobot pioneer (about 100 staff; reported: more than EUR 30M).
   - The purchase came after "irreconcilable shareholder differences".
   - New name: Franka Robotics. Production moved to Agile's Kaufbeuren plant.
   - The 1,000th FR3 shipped in Feb 2025.
   - **Consequence for this role.** Agile owns the de-facto standard academic research arm (FR3, libfranka, 1 kHz FCI, the Franka Control Interface).
   - This is a direct pipe into the imitation-learning research community and its datasets/tooling.
6. **Acquisition-driven growth.** The acquisitions:
   - BÄR Automation: Sep 2023.
   - idealworks (BMW spin-off): majority in Oct 2023, 100% in Sep 2025.
   - Franka Emika: Nov 2023.
   - audEERING (voice AI): Mar 2025.
   - thyssenkrupp Automation Engineering: signed 24 Nov 2025, closed 1 Apr 2026. It is now "Krause Automation" in Bremen, with about 650 staff and 10 sites.
   - XNG Automation (Bengaluru): majority in Aug 2026.
   - The CEO says ">12" acquisitions in total.
   - **Strategy.** Buy shop-floor/plant-engineering know-how and customer access. Then layer AI on top.
7. **AI strategy = data + compute + partner models.**
   - **Compute.** Anchor customer (4 Nov 2025) of the Deutsche Telekom/NVIDIA Industrial AI Cloud in Munich.
   - The cloud: up to 10,000 Blackwell graphics processing units (GPUs), more than 1,000 DGX B200, more than EUR 1B.
   - The purpose is to train "robotic foundation models".
   - **Google DeepMind partnership, 24 Mar 2026.** Fine-tune and deploy Gemini Robotics models on Agile ONE, FR3, Diana 7, Thor and Agile Hand.
   - The partnership has an explicit "AI flywheel": deploy, collect, train, iterate.
   - **NVIDIA Cosmos 3.** Early access (Jun 2026) for neural-simulation policy evaluation and video augmentation/data curation.
8. **Publicly stated data pyramid** for Agile ONE:
   - Base: real-world teleoperation and field data.
   - Middle: physical simulation.
   - Top: video/image-derived (human) data.
   - Brain: a "slow thinking" planner, a "fast thinking" reactive layer, and low-level high-frequency control.
   - This maps one-to-one onto the pipeline of the job description (JD): collection, generation, augmentation, valuation, evaluation.
9. **Deployment reality (Jul 2026 engineering blog).**
   - Edge stack: NVIDIA Jetson AGX Xavier to AGX Thor (128 GB, up to 2,070 FP4 TFLOPS).
   - Software: Yocto board support package (BSP), TensorRT + Isaac ROS NITROS, Python prototyping to C++ production, Bazel, ROS 2 Jazzy.
   - Reported numbers:
     - A VLM runs at less than 10 tok/s on Xavier.
     - On Thor, a manipulation task completes in 2:37 min, with 1.5 s full-chunk denoising.
     - MagCache halves the denoising iterations.
   - Expect interview questions about action chunking vs. inference latency.
10. **Interview/culture signal.**
    - Glassdoor: 3.5/5 (41 reviews), 60% would recommend.
    - Interviews: about 26 days on average, difficulty about 3/5, about 45 to 50% positive.
    - One report describes a direct technical interview (robotics + Python) without an HR pre-screen.
    - Recurring cons: "chaotic management", unclear processes, high turnover, "fast and dirty".
    - The mandate of this role is to architect the pipeline. For such a role, that immaturity is the opportunity, and the thing to probe.

## 2. Key facts with source URLs

### 2.1 Founding, founders, legal form

> **Plain words.** A research-institute spin-off from 2018 that became a European company (SE) in 2024.

- **Founders and origin.**
  - Founded 2018 as a DLR spin-off (Institute of Robotics and Mechatronics, Oberpfaffenhofen/Wessling).
  - Founders: Dr. Zhaopeng Chen (CEO) and Peter Meusel. The founding group: "ten experts from DLR".
  - Chen's background:
    - He did his doctorate at DLR.
    - He was deputy director of DLR's modular dexterous robotics lab.
    - He co-developed a widely cited humanoid hand.
    - Earlier, he co-founded Wessling Robotics with Meusel.
  - **Source.** [Wikipedia](https://en.wikipedia.org/wiki/Agile_Robots_SE), [Agile Robots: about us](https://www.agile-robots.com/en/about-us/), [HSG Capital: founder spotlight](https://www.hsgcap.com/article/founder-spotlight-zhaopeng-chen-agile-robots/)
- **Early HQ and pre-A round.**
  - In 2019, the early HQ was Gilching (next to DLR).
  - Pre-A round: 31 Jul 2019. Investors: Hillhouse, Sequoia, Tinavi, Linear Venture.
  - The product then already had the name AgileCore.
  - Plus: force-controlled arms descending from DLR's LWR (Light-Weight Robot) line.
  - **Source.** [Agile Robots: pre-A round](https://agile-robots.com/pre-a-round-of-financing)
- **Legal form.**
  - Agile Robots AG (HRB 241039) converted to **Agile Robots SE**, effective 22 Mar 2024.
  - The reason: to "simplify operations across borders".
  - **Source.** [Agile Robots: becomes an SE](https://www.agile-robots.com/en/news/detail/agile-robots-becomes-an-se/), [North Data: HRB 292066](https://www.northdata.com/Agile%20Robots%20SE,%20M%C3%BCnchen/HRB%20292066)
- **Mission wording used in JDs.**

<!-- ste-lint: off -->
> "bridge the gap between AI and robotics… state-of-the-art force-moment-sensing and world-leading image-processing technology… user-friendly and affordable robotic solutions that enable intelligent precision assembly."
<!-- ste-lint: on -->

- **Company page.** "By combining artificial intelligence and robotics, we help industries and services reach new levels of excellence."
- **Source of both quotes.** [Agile Robots: about us](https://www.agile-robots.com/en/about-us/)

### 2.2 Funding and valuation

> **Plain words.** The big round was Series C in 2021. TechCrunch puts the total above USD 270M. A larger round is in talks.

- **Series C, 9 Sep 2021.**
  - Amount: USD 220M, led by SoftBank Vision Fund 2.
  - Other investors: Chimera Investments (Abu Dhabi Royal Group), GL Ventures, Sequoia China, Linear Capital.
  - Strategic investors: Xiaomi Group, Foxconn Industrial Internet, Midas.
  - Raised in 2020: more than USD 130M.
  - Valuation: more than USD 1B.
  - **Source.** [PR Newswire: Series C](https://www.prnewswire.com/news-releases/agile-robots-announces-the-completion-of-series-c-financing-led-by-softbank-vision-fund-2-301373152.html), [Agile Robots: Series C](https://www.agile-robots.com/en/news/detail/series-c-financing-led-by-softbank-vision-fund-2/)
- **2023 press release.** It lists these investors: SoftBank, Foxconn, Chimera, Hillhouse, Linear Capital, Sequoia, Temasek.
  - **Source.** [Agile Robots: Franka Emika acquisition](https://www.agile-robots.com/en/news/detail/agile-robots-ag-acquires-robotics-specialist-franka-emika/)
- **TechCrunch, 24 Mar 2026.** Total raised: "over \$270 million".
  - **Source.** [TechCrunch](https://techcrunch.com/2026/03/24/agile-robots-becomes-the-latest-robotics-company-to-partner-with-google-deepmind/)
- **Bloomberg via TNW, 2 Jun 2026.**
  - Early talks for a round of about USD 800M (about EUR 700M).
  - SoftBank: more than USD 300M.
  - The company has 3,200+ employees across Germany, China, India.
  - **Source.** [TNW](https://thenextweb.com/news/softbank-agile-robots-800m-funding-talks), [Dealroom](https://dealroom.co/news/130905-softbank-in-early-talks-to-back-800m-agile-robots-round/)

### 2.3 Revenue and headcount

> **Plain words.** Revenue grows fast: about EUR 200M in 2024, about EUR 300M in 2025. The staff count grows too.

- **2024 figures, with the Nov 2025 headcount.**
  - Revenue in 2024: about EUR 200M (Sacra: EUR 199M).
  - Revenue doubled year-on-year.
  - R&D spend in Germany in 2024: EUR 80M+.
  - Lab space in Munich: 10,000 m².
  - Employees: 2,500+ from 60 countries (Nov 2025).
  - **Source.** [Agile Robots: anchor customer of the Industrial AI Cloud](https://www.agile-robots.com/en/news/detail/agile-robots-is-an-anchor-customer-for-europes-first-industrial-ai-cloud/), [Sacra](https://sacra.com/c/agile-robots/)
- **WSJ interview, reported by onvista/dpa, 3 Aug 2026.**
  - Revenue in 2025: about EUR 300M.
  - Target for 2026: about EUR 600M.
  - Break-even in 2 to 3 years.
  - Acquisitions: ">a dozen".
  - Customers: Foxconn and Tata Electronics (iPhone supply chain).
  - **Source.** [onvista](https://www.onvista.de/news/2026/08-03-blatt-roboter-startup-agile-robots-will-umsatz-verdoppeln-0-20-26538858), [automationspraxis](https://automationspraxis.industrie.de/ki/agile-robots-setzt-beim-humanoid-rennen-auf-fabrikerfahrung/)
- **R&D staff (Apr 2026).** 1,500+ R&D specialists.
  - **Source.** [Manufacturing Dive](https://www.manufacturingdive.com/news/agile-robots-new-sectors-acquisition-thyssenkrupp-automation-engineering/817200/)

### 2.4 Locations

> **Plain words.** Sites in Germany, the USA, China and India. Some sites are HQ, some are plants.

| Country | Site | What is there |
|---|---|---|
| Germany | Munich | HQ, R&D, production. The new global HQ in Sendling opened 4 Jun 2025, with Bavarian MP Söder and DLR CEO present. |
| Germany | Kaufbeuren | A 2,700 m² plant, opened 2022. Planned: 2,500 robots/yr and plus 60 hires. It builds Diana 7, Yu 5 Industrial and Franka robots. |
| Germany | Gemmingen | BÄR Automation |
| Germany | Bremen | Krause Automation |
| USA | Palo Alto | Regional HQ |
| China | Beijing | Regional HQ, production, R&D |
| China | Shanghai | Office, production |
| China | Shenzhen | Production |
| China | Chongqing | Office |
| India | Bengaluru | Regional HQ. XNG. |
| India | Chennai | Production since 2024. Inauguration of the Irungattukottai SIPCOT plant: Jun 2025. |

The company page says: "Over 15 production sites worldwide."

**Source.** [Agile Robots: production plants](https://www.agile-robots.com/en/about-us/production-plants), [Agile Robots: global HQ in Munich](https://www.agile-robots.com/en/news/detail/smart-robotics-made-in-bavaria-agile-robots-opens-global-headquarters-in-munich/), [Agile Robots: Kaufbeuren site](https://www.agile-robots.com/en/news/detail/agile-robots-ag-presents-the-production-site-in-kaufbeuren-germany/)

### 2.5 Products

**Source.** Specs from company pages.

> **Plain words.** The company sells arms, a hand, a humanoid, software and mobile robots.

#### Diana 7 arm

| Spec | Value |
|---|---|
| Axes | 7 |
| Payload | 7 kg |
| Reach | 923 mm |
| Pose repeatability | ±0.05 mm |
| Sensors | Torque sensors in all seven axes |
| Force-control accuracy | 0.5 N |
| Kinematics | Anthropomorphic |
| Teaching | Teach-by-guiding |
| Deployed in | Automotive and 3C |

**Source.** [Agile Robots: Diana 7](https://www.agile-robots.com/en/solutions/diana-7/)

#### Thor series arms

All Thor arms have 6 axes. The figures are in the order of the source.

| Model | Figures | Note |
|---|---|---|
| Thor 3 | 600 mm, ±0.03 mm, 1.8 m/s | APAC only |
| Thor 7 | 900 mm, ±0.03 mm, 3.1 m/s | |
| Thor 7 Pro | | Force sensors, 0.5 N |
| Thor 12 | 1,300 mm, ±0.05 mm, 3.7 m/s | |
| Thor 20 | 1,700 mm, 0.1 mm, 2.8 m/s | IP54 wrist, "coming soon" |

The joint speed is up to 440°/s.

**Source.** [Agile Robots: Thor series](https://www.agile-robots.com/en/solutions/thor-series/)

#### Agile Hand

- Five identical modular fingers.
- 21 joints. 15 or 16 DoF. 1.5 kg.
- 10 N active fingertip force. 360°/s joint velocity.
- Torque + position sensors in every actuated joint.
- 1 kHz proprietary bus.
- ISO 9409-1-50-4-M6 flange.
- C++/Python/ROS API.

**Source.** [Agile Robots: Agile Hand](https://www.agile-robots.com/en/solutions/agile-hand/)

#### Franka Research 3 arm

- 7 DoF. 3 kg. 855 mm. Less than ±0.1 mm.
- 7 joint torque sensors.
- FCI at 1 kHz.
- Software: libfranka (C++), franka_ros, ROS 2, MATLAB/Simulink.
- Three access levels: Desk / RIDE / FCI.

**Source.** [Franka Research 3](https://franka.de/franka-research-3), [Franka docs](https://frankarobotics.github.io/docs/)

#### Agile ONE humanoid

- Announced 19 Nov 2025.
- Figures: 174 cm, 69 kg, 40 DoF, 21 joints per hand, 20 kg payload, 2 m/s.
- Sensors:
  - 360° LiDAR
  - four RGB + fisheye cameras
  - proximity sensors
  - joint force-torque
  - tactile fingertips
  - IMU
- Chest display and "eye rings".
- Series production from early 2026 in Bavaria.
- NVIDIA compute.
- Hannover Messe 2026 featured a smaller **Agile ONE S** R&D variant.

**Source.** [Agile Robots: Agile ONE launch](https://www.agile-robots.com/en/news/detail/agile-robots-launches-humanoid-robot-for-industry-agile-one/), [heise](https://www.heise.de/en/news/Munich-robotics-company-Agile-Robots-showcases-its-first-humanoid-robot-11087280.html), [humanoid.press](https://humanoid.press/database/database-agile-one/), [Agile Robots: Hannover Messe 2026](https://www.agile-robots.com/en/news/detail/humanoid-agile-one-embodies-physical-ai-at-hannover-messe-2026/)

#### AgileCore and AgileAI software

- Vendor-agnostic control of robots, cameras, grippers, AMRs, PLCs.
- KPI dashboards (OEE, cycle time).
- An SDK for custom skills.
- AgileAI offers:
  - Natural-language task programming ("Load the CNC machine with the metal block").
  - RAG-based integration guidance.
  - "self-optimization" from continuous data collection.

**Source.** [Agile Robots: AgileCore](https://www.agile-robots.com/en/solutions/agilecore/)

#### Mobile robotics (idealworks)

- idealworks iw.hub (underride AMR), AnyFleet, iw.sim, iw.os.
- 850+ iw.hubs across BMW plants.

**Source.** [idealworks: acquisition by Agile Robots](https://idealworks.com/en/agile-robots-acquisition-bmw-group-spinoff-idealworks/)

### 2.6 Franka Emika acquisition (2023) and consequences

> **Plain words.** Agile bought a failed Munich robot-arm maker in 2023. It now makes the arm that many research labs use.

- **The takeover.**
  - Franka Emika: founded 2016, Munich. Products: Panda/FR3/FP3.
  - It filed for insolvency in late summer 2023, citing "irreconcilable shareholder differences", after it failed to raise follow-on funding.
  - Agile Robots announced the takeover on 2 Nov 2023, with creditors' committee approval.
  - Agile retained about 100 staff.
  - Handelsblatt reported more than EUR 30M.
- **Complications reported at the time.**
  - Sale of about 700 patents, weeks before the filing.
  - The administrator sought a reversal. Shareholders obtained preliminary injunctions.
  - Munich prosecutors were investigating Franka Emika for subsidy fraud (pre-acquisition matters).
  - **Source.** [The Robot Report](https://www.therobotreport.com/agile-robots-acquires-franka-emika/), [Munich Startup](https://www.munich-startup.de/en/95730/agile-robots-takes-over-franka-emika/), [Agile Robots: Franka Emika acquisition](https://www.agile-robots.com/en/news/detail/agile-robots-ag-acquires-robotics-specialist-franka-emika/)
- **Since then.**
  - Renamed Franka Robotics. Production moved to Kaufbeuren.
  - Production of the 1,000th FR3: 13 Feb 2025.
  - Quote: "significantly increased production capacity and improved profitability".
  - Research users named by Agile include Google DeepMind, Meta, TRI, Stanford, MIT.
  - Mobile FR3 Duo dual-arm platform: on show in 2026.
  - **Source.** [Agile Robots: 1,000th Franka Research 3](https://www.agile-robots.com/en/news/detail/franka-robotics-celebrates-production-of-1000th-franka-research-3-robot/), [heise: learnable robotics](https://www.heise.de/en/news/Agile-Robots-Learnable-robotics-for-research-and-industry-11265509.html)

### 2.7 Other acquisitions

> **Plain words.** Agile buys other companies, often a majority stake.

- **BÄR Automation, idealworks, audEERING.**
  - BÄR Automation: majority, Sep 2023.
  - idealworks: majority in Oct 2023, 100% on 16 Sep 2025.
  - audEERING: majority, Mar 2025.
  - **Source.** [Agile Robots: BÄR Automation](https://www.agile-robots.com/en/news/detail/agile-robots-acquires-majority-share-in-baer-automation/), [idealworks: acquisition by Agile Robots](https://idealworks.com/en/agile-robots-acquisition-bmw-group-spinoff-idealworks/), [Agile Robots: audEERING](https://www.agile-robots.com/en/news/detail/audeering-leading-specialist-for-ai-supported-audio-analysis-joins-agile-robots/)
- **thyssenkrupp Automation Engineering.**
  - Signed 24 Nov 2025. Closed 1 Apr 2026.
  - About 650 staff. 10 sites in Europe/North America.
  - Revenue in 2024: three-digit-million EUR.
  - Renamed Krause Automation. Origin: Johann A. Krause Maschinenfabrik, Bremen, 1950.
  - Bremen keeps more than 160 jobs under a site guarantee. But 421 previously decided cuts still applied.
  - Focus: powertrain assembly lines. New fields: hydrogen, medtech, shipbuilding.
  - **Source.** [automationspraxis](https://automationspraxis.industrie.de/news/agile-robots-uebernimmt-thyssenkrupp-automation-engineering/), [Agile Robots: closing of the acquisition](https://www.agile-robots.com/en/news/detail/agile-robots-closes-acquisition-of-thyssenkrupp-automation-engineering/), [Weser-Kurier](https://www.weser-kurier.de/bremen/stadtteil-blumenthal/agile-robots-aus-muenchen-robotikriese-uebernimmt-bremer-standort-doc8585p54gpsi1k8hoj634)
- **XNG Automation.**
  - Bengaluru, about 200 staff, integrator for Bosch/Toyota.
  - Majority stake, 3 Aug 2026.
  - **Source.** [Agile Robots: investment in XNG Automation](https://www.agile-robots.com/en/news/detail/agile-robots-se-grows-in-india-with-investment-in-xng-automation/)
- **Bharat Forge MoU.**
  - It covers AI-driven automation for India/SE Asia.
  - The press-release PDF has the date 7 Jan 2025. Media coverage has the date Jan 2026. See [section 7](#7-uncertainties-and-things-that-could-not-be-verified).
  - **Source.** [Bharat Forge press release (PDF)](https://www.bharatforge.com/assets/pdf/press-release/Final_WIP_Bharat-Forge-and-Agile-Robots_07.01.2025.pdf)

### 2.8 AI research, compute, partnerships, publications

> **Plain words.** Agile uses big NVIDIA compute, works with Google DeepMind, and tests in simulated worlds.

#### Industrial AI Cloud (Deutsche Telekom and NVIDIA)

- Location: Munich.
- Size: more than EUR 1B, up to 10,000 Blackwell GPUs, more than 1,000 DGX B200 systems.
- Effect: plus 50% German AI compute.
- Agile Robots is an anchor customer (4 Nov 2025). The aim is to "train our foundation model".
- Agile ONE pressed the power-on button on 4 Feb 2026, with Vice-Chancellor Klingbeil present.

**Source.** [Agile Robots: anchor customer](https://www.agile-robots.com/en/news/detail/agile-robots-is-an-anchor-customer-for-europes-first-industrial-ai-cloud/), [Agile Robots: Agile ONE powers up](https://www.agile-robots.com/en/news/detail/agile-one-powers-up-europes-largest-ai-factory/), [The Decoder](https://the-decoder.com/10000-nvidia-blackwell-gpus-set-to-increase-germanys-ai-capacity-by-50-percent/)

#### Google DeepMind partnership (24 Mar 2026)

- Integration of Gemini Robotics foundation models into Agile ONE, FR3, Diana 7, Thor, Agile Hand.
- The loop is iterative: "deployment, data collection, model training, iteration".
- Sectors: electronics, automotive, data centers, logistics.
- Quote from DeepMind's Carolina Parada.

**Source.** [Agile Robots: partnership with Google DeepMind](https://www.agile-robots.com/en/news/detail/agile-robots-and-google-deepmind-partner-to-bring-intelligence-to-robotics/), [The Robot Report](https://www.therobotreport.com/agile-robots-deploy-google-deepmind-foundation-models-humanoid/)

#### NVIDIA Cosmos 3 early access (1 Jun 2026)

- Cosmos 3 is a learned world model. It generates environments to test and validate policies.
- Platforms: Thor single/dual-arm, Thor 3, FR3 dual-arm.
- Agile explores the Video Augmentation Skill and automated data curation.

**Source.** [Agile Robots: early access to NVIDIA Cosmos 3](https://www.agile-robots.com/en/news/detail/simulating-worlds-agile-robots-early-access-to-nvidia-cosmos-3/)

#### Edge AI stack blog (24 Jul 2026)

- The details are in [section 1](#1-executive-summary), item 9.

**Source.** [Agile Robots: edge AI stack](https://www.agile-robots.com/en/news/detail/a-gentle-introduction-to-agile-robots-and-idealworks-edge-ai-stack-for-maximum-compatibility/)

#### Robotik Challenge 2025

- Venue and date: ARENA2036, Stuttgart, 10 Apr 2025.
- Task: a wire-harness task (insert five 0.13 to 1.5 mm² wires into four Nano-MQS connectors, cable ties).
- Result: solved in 2:25 min. Only team under the 3-minute target.
- Award: "economic efficiency".
- Setup: two Diana 7, 2D cameras with ring lights, force-torque sensing, AgileCore, and a BÄR AGV.

**Source.** [Agile Robots: Robotics Challenge 2025](https://www.agile-robots.com/en/news/detail/agile-robots-solves-robotics-challenge-2025-the-fastest-and-wins-award-for-economic-efficiency/)

#### LensDFF paper (2025)

- Title: LensDFF: Language-enhanced Sparse Feature Distillation for Efficient Few-Shot Dexterous Manipulation.
- A publication with the CEO as co-author. arXiv 2503.03890, Mar 2025.
- Authors: Q. Feng, D. S. Martinez Lema, J. Feng, Z. Chen, A. Knoll.
- Link to TUM and Agile Robots. The fetched abstract does not show the affiliations.

**Source.** [arXiv 2503.03890](https://arxiv.org/abs/2503.03890)

#### Open source

- A GitHub org exists: [github.com/agile-robots](https://github.com/agile-robots).
- The edge AI post mentions contributions to `bazel-public-registry` and custom TensorRT builds.
- Franka Robotics maintains `libfranka` and `franka_ros`: [libfranka](https://github.com/frankarobotics/libfranka).
- The search found no public robot-learning dataset or model release by Agile Robots.

### 2.9 Open roles in the AI Research (and Development) group

**Source.** Job boards, 2025 to 2026: [Imagine job board](https://jobs.joinimagine.com/companies/agile-robots-2/jobs/69126097-senior-ai-research-engineer-m-w-d-foundation-models), [Agile Robots on Personio](https://agile-robots-se.jobs.personio.de/?language=en), [startup.jobs](https://startup.jobs/company/agile-robots-se)

> **Plain words.** The job ads show which skills the AI group wants.

**Titles seen:**

- Senior Robotic Learning Engineer
- Robot Learning Engineer – VLA & Foundation Models
- (Senior) AI Engineer – Embodied AI & Learning from Egocentric Videos
- (Senior) Robotic Software Engineer – Teleoperation & Robotic Data Collection
- Senior AI Research Engineer – Foundation Models / Learning-Based Robotics
- (Senior) Robotics AI Engineer
- (Senior) ML Research Engineer Robotics
- Senior AI Researcher (LLMs, audEERING, Munich/Berlin)

**What the Foundation-Models JD asks for:**

- Vision/language-conditioned policies via imitation learning, diffusion or transformer architectures.
- Analysis of failures under distribution shift.
- Ownership of "end-to-end learning pipelines from data through validation".
- Beneficial: distributed/GPU-cluster training, world models, real-robot validation, publications.

**What the egocentric-video JD asks for:** teleoperation-interface curiosity and Isaac Sim / MuJoCo / Unity / Unreal.

**Benefits boilerplate:** EUR 100/month net corporate benefits, rooftop terrace, 60+ nationalities.

### 2.10 Interview process, culture, pay

**Source.** Glassdoor snippets. Kununu, Reddit and Blind were inaccessible.

> **Plain words.** Staff like their colleagues. They criticise the management and the missing processes.

**Glassdoor "Agile Robots (Germany)".**

- Ratings: 3.5/5 from 41 reviews. 60% recommend.
- Sub-scores: work-life 3.6, culture 3.0, career 3.2.
- Interviews: 22 to 23 reviews, average **26 days**, difficulty **2.9 to 3.0/5**, **44 to 50% positive**.
- One review: "no first interview with HR; straight technical interview… robotics and Python… background and its relationship with the position."
- One negative review: the interview started late. The interviewer was "sarcastic and dismissive".
- Pros: nice colleagues, international, good for juniors.
- Cons: chaotic management, no clear processes, high turnover, "fast and dirty".
  - On turnover, an older review says: "more than half of the 1000 employees are less than 6 months".

**Source.** [Glassdoor: interview questions](https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm), [Glassdoor: reviews](https://www.glassdoor.com/Reviews/Agile-Robots-Germany-Reviews-E5315115.htm)

**Pay (Munich).**

| Quantity | Value |
|---|---|
| Agile Robots Munich salaries on Glassdoor | 107 salaries across 52 titles |
| "Robotics Engineer" salary range | EUR 53K to EUR 66K, median EUR 56K (junior-skewed) |
| Munich market: Senior ML Engineer, average | EUR 90K |
| Senior ML Engineer, 25th percentile | About EUR 77K to EUR 79.5K |
| Senior ML Engineer, 75th percentile | About EUR 118K to EUR 126.5K |
| Senior ML Engineer, 90th percentile | About EUR 157K |
| Munich market: Senior Robotics Engineer, average | EUR 90K (EUR 63K to EUR 92.5K) |
| levels.fyi: Senior SWE Munich, median | EUR 99.8K (EUR 85K to EUR 121.5K) |
| SalaryExpert: senior robotics | EUR 113K |
| SalaryExpert: senior ML | EUR 130K |

**Source.**

- [Glassdoor: Agile Robots Munich salaries](https://www.glassdoor.com/Salary/Agile-Robots-Germany-Munich-Salaries-EI_IE5315115.0,20_IL.21,27_IC4990924.htm)
- [Glassdoor: senior ML engineer salaries in Munich](https://www.glassdoor.com/Salaries/munich-bavaria-senior-machine-learning-engineer-salary-SRCH_IL.0,14_IC4990924_KO15,47.htm)
- [levels.fyi: senior software engineer in Munich](https://www.levels.fyi/t/software-engineer/levels/senior/locations/munich-deu)
- [SalaryExpert: robotics engineer in Munich](https://www.salaryexpert.com/salary/job/robotics-engineer/germany/munich)

## 3. Concepts explained

What a candidate must be able to talk about fluently.

### 3.1 Force-moment sensing and image processing for intelligent precision assembly

**Key phrase.** "Force-moment sensing + image processing = intelligent precision assembly"

> **Plain words.** A camera finds a part to about 1 mm. Assembly needs 0.1 mm or less. The robot closes the gap by feeling the contact and giving way.

The company's entire pitch rests on one systems argument.

**Problem.**

- Vision localizes parts to roughly 0.5 to 1 mm at typical working distances.
- The factors: camera calibration, lens distortion, lighting, part tolerances.
- Precision assembly needs alignment at 0.01 to 0.1 mm. Examples: connectors, bearings, PCB components, wire harnesses.
- Optics cannot close that residual uncertainty. **Contact** closes it.

**Idea.**

- Joint torque sensors in every axis (Diana 7, FR3, Agile Hand) let the robot estimate the external wrench and comply.
- Contact then becomes an **alignment resource** instead of a failure mode.
- In the DLR/Franka tradition, the implementation is **Cartesian impedance control**.

**Rule.** The Cartesian impedance control law:

```math
\tau = J^\top(q) \left[ K (x_d - x) - D \dot{x} \right] + g(q) + C(q, \dot{q})\, \dot{q}
```

The law can add an optional feed-forward term and an optional null-space term for the 7th DoF.

| Symbol | Meaning |
|---|---|
| $`K`$ | The stiffness matrix, chosen per task direction. It is stiff along the insertion axis and soft laterally, so the peg "finds" the hole. |
| $`D`$ | The damping. |
| $`g`$ | Gravity compensation. |
| $`J`$ | The Jacobian. |

**External torque.** The estimate of the external torque:

```math
\tau_{\text{ext}} = \tau_{\text{measured}} - \tau_{\text{model}}
```

An alternative is a momentum observer.
The estimate feeds collision detection (reaction at 1 kHz on FR3) and force-tracking.

**Hybrid force/position control.** It uses a selection matrix $`S`$.

- Position-controlled directions get $`S`$.
- Force-controlled directions get $`(I - S)`$.

"0.5 N force control accuracy" means that the closed-loop contact-force tracking error is about 0.5 N.
This is enough to feel a connector snap or a screw seating.

**Why 7 axes.** With a 6-D task, one redundant DoF gives a null space:

```math
\dot{q} = J^{+} \dot{x} + (I - J^{+} J)\, \dot{q}_0
```

The null space has two uses:

- It keeps elbows away from fixtures and humans.
- It shapes the apparent inertia of the arm.

This is why every Agile arm meant for assembly (Diana 7, FR3) is 7-axis.
The general-purpose Thor line is 6-axis.

**Why it matters.** For a learning engineer the point is: **force is an input modality and a label**.

- Log torque streams (1 kHz) alongside images and actions.
- Policies conditioned on wrench history generalize better on contact-rich tasks.
- Evaluation must include force limits, not only success rate.

### 3.2 The data pyramid and the pipeline stages of the JD

**Key phrase.** The JD lists "collection, generation, augmentation, annotation, valuation, evaluation".

> **Plain words.** Real robot data is the best and costs the most. Simulation is cheap but differs from reality. Video is plentiful but has no robot actions.

**Idea.** Agile's public data pyramid for Agile ONE has three levels:

| Level | Data | Properties |
|---|---|---|
| Base | Real robot data: teleoperation, autonomous rollouts, fleet/field data | Highest fidelity. Includes contact dynamics. Most expensive. |
| Middle | Physical simulation (Isaac Sim / MuJoCo) | Cheap. Perfectly labeled. Sim-to-real gap in contact and visuals. |
| Top | Video and image data, including human egocentric video | Largest volume. No robot actions, so it needs retargeting, latent-action or hand-tracking labels. |

Cosmos 3 sits between the middle and the top level.
It is a learned world model that generates plausible video futures for policy evaluation and augmentation.
It is not a physics engine.

**Rule.** Train a robot foundation model / vision-language-action model (VLA) as a mixture.
Minimize this sum over sources $`s`$ with mixture weights $`w_s`$:

```math
\sum_s w_s \cdot \mathbb{E}_{(o,l,a) \sim \mathcal{D}_s}\left[ -\log \pi_\theta(a \mid o, l) \right]
```

**Data valuation.** "Data valuation" is choosing $`w_s`$ and which episodes to keep. The criteria:

- Coverage/diversity: embedding-space entropy or facility-location coreset.
- Redundancy: near-duplicate trajectory removal.
- Task relevance: weight by downstream eval gain.
- Influence-style estimates: approximate $`\Delta`$ eval loss when removing a group.

**Why it matters.** This is the mental model of the hiring manager.
**A decision at the collection stage changes what evaluation can measure and what the model can learn.**
The decisions: which sites, which operators, which camera rig, whether to log wrench.
The role exists to own those couplings.

### 3.3 Action chunking, diffusion policies and edge latency

**Source.** The 2:37 min and 1.5 s numbers of the edge AI blog. See [section 1](#1-executive-summary), item 9.

> **Plain words.** The robot plays a block of future actions while the policy computes the next block. The block must last longer than the computation.

**Idea.**

- Modern imitation-learning (IL) policies output an **action chunk** $`a_{t:t+H}`$ rather than a single action.
  - The policies: ACT, Diffusion Policy, VLAs in the style of $`\pi_0`$.
- The executor plays the chunk at control rate while the policy computes the next chunk.

**Rule.** Diffusion/flow heads need $`K`$ denoising iterations. Each iteration is a forward pass. So the inference latency is:

```math
T_{\text{inf}} \approx K \cdot T_{\text{pass}}
```

**Numbers.** Agile's blog reports about 1.5 s per full-chunk denoise on Jetson AGX Thor.
It also reports that MagCache cuts iterations by about 50%.

**Rule.** The systems constraint: the chunk must cover the latency.
Here $`\Delta t`$ is the control period.

```math
H \cdot \Delta t \ge T_{\text{inf}}
```

Otherwise the robot stalls.

Asynchronous receding-horizon execution with temporal ensembling smooths chunk boundaries.

**Steps.** Three ways to cut the latency:

1. Push $`K`$ down: fewer steps, consistency/flow-matching distillation.
2. Quantize: FP8/FP4 on Thor.
3. Move inference to C++/TensorRT.

These are exactly the "Python prototyping → C++ productionization" path that Agile describes.

**Why it matters.** A VLM backbone at less than 10 tok/s on Xavier is the reason for the layer split:

- The "slow thinking" planner runs at low rate.
- The "fast" layer and the 1 kHz impedance controller run underneath.

### 3.4 The AI flywheel and what it implies for evaluation

> **Plain words.** The fleet collects data, the team trains, the robots get the new model, and the loop repeats. The loop needs automatic labels and automatic tests.

**Source.** DeepMind partnership language: deploy, collect operational data, train, iterate.

**Conditions.** The "AI flywheel" works only if:

- (a) Fleet data is auto-annotated (success/failure, intervention flags, force violations).
- (b) Evaluation is automatic and comparable across sim, neural-sim (Cosmos), and on-robot A/B runs.
- (c) Regression suites gate the deployment.

**Expect questions on:**

- How to define an eval that predicts on-robot success. The measure: correlation between sim success and real success across policy checkpoints.
- How to keep a fleet of heterogeneous embodiments (Diana 7, Thor, FR3, Agile Hand, Agile ONE) in one data schema.

### 3.5 Real-to-sim-to-real and procedural generation

> **Plain words.** Scan the real cell and rebuild it in simulation. Randomize it, check it against the real world, and only then make data at scale.

The assembly customers of Agile ship **specific** parts. The steps of real-to-sim:

1. Scan the cell and the parts. Use photogrammetry/3D Gaussian splatting for visuals and CAD for geometry.
2. Identify contact parameters (friction, compliance) from logged wrench data (system ID).
3. Randomize poses, lighting, textures and tolerances procedurally in Isaac Sim/MuJoCo.
4. Validate with a sim-vs-real gap metric before generating at scale.

The company's own Cosmos work suggests that it also uses generative video augmentation for visual diversity.
The real action labels stay.

### 3.6 Human and egocentric data

> **Plain words.** People can show a task with their own hands. The robot learns from filmed human hands.

**Source.** A separate Agile JD ("Learning from Egocentric Videos", AR/VR devices, hand tracking) shows that Agile collects human demonstrations without robots.

**Steps.** The pipeline:

1. Egocentric video.
2. Hand/pose estimation.
3. Retarget to the Agile Hand kinematics (21 joints, 15 to 16 DoF).
4. Pretrain visuomotor representations or latent-action models.
5. Co-train with robot data.

**Why it matters.** The dexterous hand with per-joint torque sensing is the reason that egocentric data is attractive.
Human hands are the natural demonstrator.

## 4. Numbers worth remembering

> **Plain words.** Keep these figures in mind for the interview. Section 2 gives the details and the URLs.

| Item | Value | Source |
|---|---|---|
| Founded | 2018, DLR spin-off (Munich/Gilching) | Wikipedia, company |
| Series C | USD 220M, 9 Sep 2021, SoftBank Vision Fund 2 lead, valuation above USD 1B | PR Newswire |
| Total raised | More than USD 270M (TechCrunch, Mar 2026); new round of about USD 800M in talks (Jun 2026) | TechCrunch, Bloomberg/TNW |
| Revenue | About EUR 200M (2024), about EUR 300M (2025), about EUR 600M target (2026) | company, WSJ via onvista |
| R&D spend | EUR 80M+ in Germany (2024); 1,500+ R&D staff | company, Manufacturing Dive |
| Employees | 2,300+ (mid-2025), then 2,500+ (Nov 2025), then 3,200+ (mid-2026) | company, Bloomberg |
| Robots installed | 10,000+ (Feb to Jun 2025), then 20,000+ (from Nov 2025) | company |
| Kaufbeuren plant | 2,700 m², opened 2022, planned 2,500 robots/yr | company |
| Munich HQ | Sendling, opened 4 Jun 2025; 10,000 m² lab space | company |
| Diana 7 | 7 axes, 7 kg, 923 mm, ±0.05 mm, 0.5 N force accuracy | company |
| Thor series | 6 axes; 3/7/12/20 kg; up to 1,700 mm; ±0.03 to 0.1 mm | company |
| Agile Hand | 5 fingers, 21 joints, 15 to 16 DoF, 1.5 kg, 10 N fingertip, 1 kHz | company |
| FR3 | 7 DoF, 3 kg, 855 mm, less than ±0.1 mm, FCI 1 kHz; 1,000th unit Feb 2025 | franka.de, company |
| Agile ONE | 174 cm, 69 kg, 40 DoF, 21 joints/hand, 20 kg, 2 m/s; launched 19 Nov 2025 | company, heise |
| Franka Emika deal | 2 Nov 2023; about 100 staff; more than EUR 30M (Handelsblatt) | Robot Report |
| thyssenkrupp AE | Signed 24 Nov 2025, closed 1 Apr 2026; about 650 staff; 10 sites | company, automationspraxis |
| idealworks | 850+ iw.hubs at BMW; 100% owned since 16 Sep 2025 | idealworks |
| Industrial AI Cloud | Munich; up to 10,000 Blackwell GPUs; more than 1,000 DGX B200; more than EUR 1B | the-decoder, TechCrunch |
| DeepMind partnership | 24 Mar 2026; Gemini Robotics on Agile ONE, FR3, Diana 7, Thor, Agile Hand | company, Robot Report |
| Edge stack | Jetson AGX Xavier to AGX Thor (128 GB, 2,070 FP4 TFLOPS); 1.5 s/chunk denoise; MagCache: minus 50% | company blog |
| Robotik Challenge 2025 | 2:25 min wire-harness assembly, two Diana 7 | company |
| Glassdoor | 3.5/5 (41 reviews); 60% recommend; interview 26 days, difficulty about 3/5, about 45 to 50% positive | Glassdoor |
| Munich senior pay (Senior ML Eng) | Average EUR 90K. P25 to P75 about EUR 77K to EUR 126K. P90 about EUR 157K. | Glassdoor |
| Munich senior pay (levels.fyi) | Senior SWE median about EUR 100K | levels.fyi |

## 5. Job description decoded, then harvested/derived interview questions with answer hints

> **Plain words.** First: what each line of the job ad tells you, and the proof to bring. Then 20 practice questions with hints.

### 5.1 JD decoded line by line

What the hiring manager wants to hear, and the evidence to bring.

#### J1. Architect the full pipeline

**JD line.** "Architect the full pipeline… collection through post-training to on-robot deployment."

**Wants.** Someone who has **owned** more than one stage.
The person can draw the whole DAG (directed acyclic graph) and name the contracts between stages.

```mermaid
flowchart LR
    A["Ingest"] --> B["Schema"]
    B --> C["Dedupe / valuation"]
    C --> D["Sim / gen"]
    D --> E["Train"]
    E --> F["Eval"]
    F --> G["Deploy"]
    G --> H["Fleet feedback"]
```

**Evidence.** A diagram of a pipeline you built, with:

- Data volumes.
- Storage format (e.g. zarr/LeRobot-style episodic stores).
- Throughput.
- The one decision that most moved model performance.

#### J2. System architecture and engineering priorities

**JD line.** System architecture / "prioritize engineering investment where it most improves model performance."

**Wants.** Ablation-driven prioritization, not feature lists.

**Evidence.**

<!-- ste-lint: off -->
"we measured that doubling teleop data on task X gave +6 pts success but adding wrench inputs gave +15 pts, so we re-instrumented the rigs first."
<!-- ste-lint: on -->

#### J3. Model evaluation and deployment

**JD line.** Model evaluation & deployment, sim and real, "reliable, automatic deployment."

**Wants.**

- Eval that predicts field success.
- CI for policies.
- Canary/rollback on robots.
- Latency budgets.

**Evidence.**

- An eval harness with fixed seeds/scenes.
- A sim-vs-real correlation number.
- A deployment pipeline (containerized TensorRT/C++ inference on Jetson, ROS 2).
- An incident you caught with a regression suite.

#### J4. Data valuation and curation

**JD line.** Data valuation & curation (diversity, coverage, redundancy, task relevance).

**Wants.** Concrete metrics, and proof that they drove collection decisions.

**Evidence.**

- Embedding-based coverage maps.
- Near-duplicate pruning ratio.
- Coreset/active-learning loop.
- Influence-style scoring.
- A before/after model result.

#### J5. Data generation

**JD line.** Data generation (sim, real-to-sim-to-real, procedural tasks/scenes, generative models).

**Wants.** Honest sim-to-real numbers and the gap-closing tricks.

**Evidence.**

- Isaac Sim/MuJoCo asset pipeline.
- Domain randomization ranges.
- System-ID of contact parameters from logged torque data.
- Cosmos/video-augmentation experience.
- A measured real-world success delta from synthetic data.

#### J6. Data collection

**JD line.** Data collection (teleop, autonomous rollouts, scripted policies; egocentric video, demonstrations).

**Wants.** Rigs that scale and stay in calibration. Operator throughput. Auto-labeling.

**Evidence.**

- Teleop stack (VR/leader-arm/UMI-style).
- Episodes/hour/operator.
- Timestamp sync across cameras + 1 kHz torque.
- Schema versioning.
- Human-video retargeting to a multi-finger hand.

#### J7. Cross-team collaboration

**JD line.** Cross-team collaboration.

**Wants.** Translation of research asks into production systems across research, robotics and infra.
This happens inside a company that acquired six firms with different stacks.

**Evidence.** A story of aligning the data request of a research team with the constraints of a plant deployment.
The constraints: safety, cycle time, IT.

#### J8. Essential requirements

**JD line.** Essential:

- 5+ years, ownership across stages.
- IL/VLA/foundation models/RL.
- Production Python (C++ plus).
- Systems thinking.

**Evidence.**

- Name the models you trained (ACT/Diffusion Policy/VLA fine-tunes).
- Name the C++ inference path you shipped.
- Give one "decision at stage A changed outcome at stage B" example.

#### J9. Beneficial requirements

**JD line.** Beneficial:

- Isaac Sim/MuJoCo.
- Active learning, coresets, influence functions.
- Egocentric/AR-VR/hand tracking/teleop.
- Large-scale pipelines.
- Serving/edge/MLOps.

Prepare one crisp sentence per bullet.
Agile's own stack is NVIDIA-centric (Jetson, TensorRT, Isaac ROS, Cosmos).
So Isaac Sim fluency scores higher than MuJoCo here, while MuJoCo is the fast-iteration tool.

### 5.2 Questions with answer hints

#### Q1. Why Agile Robots and not a pure humanoid startup

**Question.** "Why Agile Robots and not a pure humanoid startup?"

**Hint.** Cite the argument of the CEO:

- 20,000+ deployed systems.
- Plant-engineering acquisitions (Krause/thyssenkrupp AE, BÄR, XNG).
- Real production data from Foxconn/Tata/BMW.

The argument means that the data flywheel has real inputs.
Plus: torque-sensing hardware makes contact-rich data first-class.

#### Q2. What intelligent precision assembly means technically

**Question.** "What does 'intelligent precision assembly' mean technically?"

**Hint.**

- Vision gets you to about 1 mm.
- Contact plus impedance control gets you to 0.05 mm.
- Write the impedance law. It is in [section 3.1](#31-force-moment-sensing-and-image-processing-for-intelligent-precision-assembly).
- Say why 7 axes.

#### Q3. Data schema for a fleet of robots

**Question.** "Design the data schema for a fleet of Diana 7, Thor, FR3, Agile Hand and Agile ONE."

**Hint.**

- Use an embodiment-agnostic episode format. Version it.
- Fields of the format:
  - Per-stream timestamps.
  - Camera intrinsics/extrinsics.
  - Joint state.
  - Wrench at 1 kHz.
  - Action space tags.
  - Task/language labels.
  - Outcome and intervention flags.
- Normalize per embodiment.
- Store as chunked arrays (zarr-like) with a metadata index.

#### Q4. How to decide what to collect next

**Question.** "How do you decide what to collect next?"

**Hint.**

- Inputs for the decision:
  - A coverage map in a foundation-model embedding space.
  - Failure clustering from eval.
  - Uncertainty/ensemble disagreement for active learning.
  - Cost per episode per source.
- Commit to a monthly loop with a measurable target.

#### Q5. A formula-level definition of data value

<!-- ste-lint: off -->
**Question.** "Give a formula-level definition of data value you would actually compute."
<!-- ste-lint: on -->

**Hint.**

- Leave-one-group-out $`\Delta(\text{eval success})`$. Approximate it by influence scores or by cheap proxy models.
- Facility-location coreset objective: $`\max \sum_i \max_{j \in S} \operatorname{sim}(i, j)`$.
- Report redundancy as the fraction of episodes within $`\epsilon`$ of a neighbor.

#### Q6. Denoising latency against the controller rate

**Question.** "Your policy denoises a chunk in 1.5 s on Jetson; the controller runs at 1 kHz. What breaks?"

**Hint.** The constraint is $`H \cdot \Delta t \ge T_{\text{inf}}`$. See [section 3.3](#33-action-chunking-diffusion-policies-and-edge-latency).

- Use asynchronous execution and temporal ensembling.
- Reduce $`K`$ (MagCache/distillation).
- Use FP8/FP4 and C++/TensorRT.
- Keep the impedance controller local for safety.

#### Q7. Proving that a simulated eval predicts real success

**Question.** "How would you prove a simulated eval predicts real success?"

**Hint.**

- Run $`N`$ checkpoints in both. Report the rank correlation.
- Calibrate per task.
- Use neural sim (Cosmos) for visual edge cases. Use physics sim for contact.
- Treat sim eval as a gate, not a verdict.

#### Q8. Real-to-sim for a new customer connector

**Question.** "Real-to-sim for a new customer connector: walk me through it."

**Hint.** The steps:

1. CAD + scanned textures.
2. Tolerance-aware randomization.
3. Contact parameter ID from logged wrench.
4. Compare insertion-force curves, sim vs. real.
5. Then procedural task variants.

Target a measured real delta.

#### Q9. Value from human egocentric video

**Question.** "How do you get value out of human egocentric video?"

**Hint.** The steps:

1. Hand-pose extraction.
2. Retarget to Agile Hand (21 joints).
3. Pretraining or latent actions.
4. Co-train with a small robot set.

Validate on held-out tasks. Note the unlabeled-action problem.

#### Q10. Automatic deployment pipeline on robots

**Question.** "Automatic deployment on robots: what's the pipeline?"

**Hint.** The steps:

1. Model registry.
2. Export/quantize.
3. TensorRT engine build per Jetson generation (Xavier vs Thor).
4. Containerized inference node (ROS 2).
5. Shadow mode/canary on one cell.
6. Automated regression on fixed tasks.
7. Rollback.

Enforce safety limits below the policy.

#### Q11. A collection decision that hurt evaluation later

**Question.** "A decision at collection that hurt evaluation later — real example?"

**Hint.**

- Example: not logging wrench or gripper current made contact failures unexplainable.
- Example: operator style bias in teleop skewed the policy.
- Explain the fix and the metric change.

#### Q12. Integrating external foundation models

**Question.** "How would you integrate Gemini Robotics-style external foundation models with an in-house model?"

**Hint.**

- Keep data/eval infra model-agnostic.
- Fine-tune per embodiment.
- A/B against in-house.
- Watch data-sharing terms and latency (cloud vs. edge).

#### Q13. Collision detection with torque sensing

**Question.** "Diana 7's torque sensing — how does the controller detect a collision?"

**Hint.**

- Estimate the external torque via the dynamic model residual or a generalized momentum observer.
- Set a threshold per joint.
- Add a reflex strategy.
- Run a 1 kHz loop.

#### Q14. Evaluating a VLA beyond success rate

**Question.** "How do you evaluate a VLA beyond success rate?"

**Hint.**

- Success by task family.
- Force-limit violations.
- Cycle time vs. spec.
- Intervention rate.
- Robustness to distribution shift.
- Calibration under language variations.

#### Q15. First 90 days

**Question.** "Which parts of the pipeline would you build first in your first 90 days?"

**Hint.**

- Unify the episode schema and auto-labeling.
- Stand up an automatic on-robot eval cell.
- Then valuation.
- The reason: evaluation is the instrument. You tune every other stage against it.

#### Q16. Acquisitions and your role

**Question.** "What do you know about our acquisitions and why do they matter to your role?"

**Hint.**

| Acquisition | Why it matters |
|---|---|
| Franka | Research ecosystem + FR3 in universities |
| idealworks | Fleet software and simulation (iw.sim) |
| Krause | Shop-floor data at OEMs |
| audEERING | Voice HRI for Agile ONE |

#### Q17. Risks of training on customer production data

**Question.** "What are the risks of training on customer production data?"

**Hint.** Name these risks:

- IP/contract terms.
- Privacy (people in video).
- On-prem/sovereign compute (Industrial AI Cloud).
- Data lineage.
- Opt-out handling.

#### Q18. A sim-to-real failure

**Question.** "Tell us about a sim-to-real failure."

**Hint.** Bring one with numbers. Explain how contact dynamics or the visual gap caused it, and what closed it.

#### Q19. Team turnover and unclear process

**Question.** "How do you handle high team turnover and unclear process?"

**Hint.**

- Acknowledge the public reviews tactfully.
- Propose lightweight design docs, data contracts and an eval-first culture as stabilizers.

#### Q20. Expected compensation

**Question.** "Expected compensation?"

**Hint.**

- The Munich senior robotics-ML band from public data is roughly EUR 95K to EUR 130K base.
- The Glassdoor entries of Agile skew junior (EUR 53K to EUR 66K for Robotics Engineer).
- So anchor on market and scope (pipeline ownership).
- Ask about VSOP/bonus.

### 5.3 Likely interview format

**Source.** Inferred. See [section 7](#7-uncertainties-and-things-that-could-not-be-verified).

> **Plain words.** Expect several rounds, from an HR call to a team-fit talk. Prepare one pipeline that you can present in 15 minutes.

**From reports.**

- About 26 days end-to-end.
- Difficulty about 3/5.
- Sometimes no HR pre-screen.

For a senior on-site role, expect 3 to 5 stages:

1. Recruiter/HR screen (30 min).
2. Hiring-manager technical deep-dive (60 min).
3. Coding or take-home in Python, with discussion.
4. A system/pipeline-design and past-work presentation.
5. A leadership/team-fit conversation.

Possibly an on-site day in Munich-Sendling.

Prepare a 15-minute walkthrough of one pipeline you owned end-to-end.

## 6. Sources list

> **Plain words.** All sources of the note, in three groups: company, press and third party, jobs and reviews and pay.

**Company.**

- [Agile Robots: about us](https://www.agile-robots.com/en/about-us/)
- [Agile Robots: production plants](https://www.agile-robots.com/en/about-us/production-plants)
- [Agile Robots: solutions](https://www.agile-robots.com/en/solutions/)
- [Agile Robots: Diana 7](https://www.agile-robots.com/en/solutions/diana-7/)
- [Agile Robots: Thor series](https://www.agile-robots.com/en/solutions/thor-series/)
- [Agile Robots: Agile Hand](https://www.agile-robots.com/en/solutions/agile-hand/)
- [Agile Robots: AgileCore](https://www.agile-robots.com/en/solutions/agilecore/)
- [Agile Robots: news](https://www.agile-robots.com/en/news/)
- [Agile Robots: Agile ONE launch](https://www.agile-robots.com/en/news/detail/agile-robots-launches-humanoid-robot-for-industry-agile-one/)
- [Agile Robots: partnership with Google DeepMind](https://www.agile-robots.com/en/news/detail/agile-robots-and-google-deepmind-partner-to-bring-intelligence-to-robotics/)
- [Agile Robots: anchor customer of the Industrial AI Cloud](https://www.agile-robots.com/en/news/detail/agile-robots-is-an-anchor-customer-for-europes-first-industrial-ai-cloud/)
- [Agile Robots: Agile ONE powers up](https://www.agile-robots.com/en/news/detail/agile-one-powers-up-europes-largest-ai-factory/)
- [Agile Robots: early access to NVIDIA Cosmos 3](https://www.agile-robots.com/en/news/detail/simulating-worlds-agile-robots-early-access-to-nvidia-cosmos-3/)
- [Agile Robots: edge AI stack](https://www.agile-robots.com/en/news/detail/a-gentle-introduction-to-agile-robots-and-idealworks-edge-ai-stack-for-maximum-compatibility/)
- [Agile Robots: Physical AI, digital intelligence, physical results](https://www.agile-robots.com/en/news/detail/physical-ai-digital-intelligence-physical-results/)
- [Agile Robots: Hannover Messe 2026](https://www.agile-robots.com/en/news/detail/humanoid-agile-one-embodies-physical-ai-at-hannover-messe-2026/)
- [Agile Robots: closing of the thyssenkrupp acquisition](https://www.agile-robots.com/en/news/detail/agile-robots-closes-acquisition-of-thyssenkrupp-automation-engineering/)
- [Agile Robots: investment in XNG Automation](https://www.agile-robots.com/en/news/detail/agile-robots-se-grows-in-india-with-investment-in-xng-automation/)
- [Agile Robots: global HQ in Munich](https://www.agile-robots.com/en/news/detail/smart-robotics-made-in-bavaria-agile-robots-opens-global-headquarters-in-munich/)
- [Agile Robots: Kaufbeuren site](https://www.agile-robots.com/en/news/detail/agile-robots-ag-presents-the-production-site-in-kaufbeuren-germany/)
- [Agile Robots: 1,000th Franka Research 3](https://www.agile-robots.com/en/news/detail/franka-robotics-celebrates-production-of-1000th-franka-research-3-robot/)
- [Agile Robots: Franka Emika acquisition](https://www.agile-robots.com/en/news/detail/agile-robots-ag-acquires-robotics-specialist-franka-emika/)
- [Agile Robots: Robotics Challenge 2025](https://www.agile-robots.com/en/news/detail/agile-robots-solves-robotics-challenge-2025-the-fastest-and-wins-award-for-economic-efficiency/)
- [Agile Robots: becomes an SE](https://www.agile-robots.com/en/news/detail/agile-robots-becomes-an-se/)
- [Agile Robots: pre-A round](https://agile-robots.com/pre-a-round-of-financing)
- [Franka Research 3](https://franka.de/franka-research-3)
- [idealworks: acquisition by Agile Robots](https://idealworks.com/en/agile-robots-acquisition-bmw-group-spinoff-idealworks/)

**Press and third party.**

- [Wikipedia](https://en.wikipedia.org/wiki/Agile_Robots_SE)
- [PR Newswire: Series C](https://www.prnewswire.com/news-releases/agile-robots-announces-the-completion-of-series-c-financing-led-by-softbank-vision-fund-2-301373152.html)
- [TechCrunch: Google DeepMind partnership](https://techcrunch.com/2026/03/24/agile-robots-becomes-the-latest-robotics-company-to-partner-with-google-deepmind/)
- [The Robot Report: Franka Emika acquisition](https://www.therobotreport.com/agile-robots-acquires-franka-emika/)
- [The Robot Report: Agile ONE launch](https://www.therobotreport.com/agile-robots-launches-agile-one-industrial-humanoid/)
- [The Robot Report: Google DeepMind foundation models](https://www.therobotreport.com/agile-robots-deploy-google-deepmind-foundation-models-humanoid/)
- [Munich Startup](https://www.munich-startup.de/en/95730/agile-robots-takes-over-franka-emika/)
- [heise: first humanoid](https://www.heise.de/en/news/Munich-robotics-company-Agile-Robots-showcases-its-first-humanoid-robot-11087280.html)
- [heise: learnable robotics](https://www.heise.de/en/news/Agile-Robots-Learnable-robotics-for-research-and-industry-11265509.html)
- [automationspraxis: thyssenkrupp Automation Engineering](https://automationspraxis.industrie.de/news/agile-robots-uebernimmt-thyssenkrupp-automation-engineering/)
- [automationspraxis: humanoid race](https://automationspraxis.industrie.de/ki/agile-robots-setzt-beim-humanoid-rennen-auf-fabrikerfahrung/)
- [Weser-Kurier](https://www.weser-kurier.de/bremen/stadtteil-blumenthal/agile-robots-aus-muenchen-robotikriese-uebernimmt-bremer-standort-doc8585p54gpsi1k8hoj634)
- [Manufacturing Dive](https://www.manufacturingdive.com/news/agile-robots-new-sectors-acquisition-thyssenkrupp-automation-engineering/817200/)
- [onvista](https://www.onvista.de/news/2026/08-03-blatt-roboter-startup-agile-robots-will-umsatz-verdoppeln-0-20-26538858)
- [TNW](https://thenextweb.com/news/softbank-agile-robots-800m-funding-talks)
- [The Decoder](https://the-decoder.com/10000-nvidia-blackwell-gpus-set-to-increase-germanys-ai-capacity-by-50-percent/)
- [TechCrunch: Nvidia and Deutsche Telekom](https://techcrunch.com/2025/11/04/nvidia-deutsche-telekom-strike-e1b-partnership-for-a-data-center-in-munich/)
- [Sacra](https://sacra.com/c/agile-robots/)
- [HSG Capital: founder spotlight](https://www.hsgcap.com/article/founder-spotlight-zhaopeng-chen-agile-robots/)
- [humanoid.press](https://humanoid.press/database/database-agile-one/)
- [humanoid.guide](https://humanoid.guide/product/agile-one/)
- [Bharat Forge press release (PDF)](https://www.bharatforge.com/assets/pdf/press-release/Final_WIP_Bharat-Forge-and-Agile-Robots_07.01.2025.pdf)
- [arXiv 2503.03890](https://arxiv.org/abs/2503.03890)
- [enkiai: AI 2026 strategy](https://enkiai.com/ai-market-intelligence/agile-robots-ai-2026-strategy-for-physical-ai-dominance/) (low reliability)

**Jobs, reviews and pay.**

- [Agile Robots on Personio](https://agile-robots-se.jobs.personio.de/?language=en)
- [Imagine job board: Senior AI Research Engineer](https://jobs.joinimagine.com/companies/agile-robots-2/jobs/69126097-senior-ai-research-engineer-m-w-d-foundation-models)
- [Imagine job board: Senior AI Researcher](https://jobs.joinimagine.com/companies/agile-robots-2/jobs/50406939-senior-ai-researcher-m-f-d)
- [Glassdoor: interview questions](https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm)
- [Glassdoor: reviews](https://www.glassdoor.com/Reviews/Agile-Robots-Germany-Reviews-E5315115.htm)
- [Glassdoor: Agile Robots Munich salaries](https://www.glassdoor.com/Salary/Agile-Robots-Germany-Munich-Salaries-EI_IE5315115.0,20_IL.21,27_IC4990924.htm)
- [Glassdoor: senior ML engineer salaries in Munich](https://www.glassdoor.com/Salaries/munich-bavaria-senior-machine-learning-engineer-salary-SRCH_IL.0,14_IC4990924_KO15,47.htm)
- [levels.fyi: senior software engineer in Munich](https://www.levels.fyi/t/software-engineer/levels/senior/locations/munich-deu)
- [SalaryExpert: robotics engineer in Munich](https://www.salaryexpert.com/salary/job/robotics-engineer/germany/munich)

## 7. Uncertainties and things that could not be verified

> **Plain words.** A list of figures and claims that conflict, come from weak sources, or that the research could not check.

- **Kununu, Reddit, Blind, LinkedIn.** These sites blocked the crawler.
  - The crawler could not retrieve a Kununu score or Reddit/Blind interview reports.
  - Glassdoor detail pages returned 403.
  - The note uses only search-snippet figures (reviews count, %, days, difficulty).
  - The stage-by-stage interview format in [section 5.3](#53-likely-interview-format) is an inference, not a report.
- **Total funding.**
  - TechCrunch says ">\$270M".
  - Sacra estimates USD 270M to USD 380M. This includes an unverified USD 30M Foxconn follow-on in Apr 2022.
  - The onvista/WSJ summary said "\$1.5B raised to date". This is inconsistent with all other sources. Treat it as unverified.
  - Post-2021 valuation: undisclosed.
- **Series C date.**
  - 9 Sep 2021 (press release).
  - The "May 2025 Series C" of the enkiai page is wrong. That page also mislabels other dates. This note uses it only as a pointer.
- **Headcount.**
  - Company boilerplate: 2,300, then 2,500, then 3,200+.
  - Revelio: 975 in Dec 2025, 662 in Jul 2026. The Revelio figures appear to count the German SE entity only.
  - The Franka Robotics "~117 employees" figure is from a data aggregator.
- **Installed base.**
  - "10,000+" (Feb to Jun 2025) jumped to "20,000+" (Nov 2025).
  - Probably a change in counting (subsidiaries/AMRs). Not verified.
- **Franka Emika insolvency month.**
  - The Robot Report says September 2023. Munich Startup says August 2023.
  - The deal value ">€30M" is a Handelsblatt report. Neither party confirmed it.
  - The research could not verify two outcomes: the sale reversal of about 700 patents, and the prosecutor investigation.
- **Bharat Forge MoU date.**
  - The press-release PDF has the date 7 Jan 2025 (also in its filename).
  - The coverage of YourStory/Whalesbook/enkiai has the date January 2026.
  - One of them is a year typo.
- **Tamil Nadu plant investment.** ₹300 crore (Business Standard, Jun 2025) vs. ₹475 crore, about USD 57M (enkiai). The page is not fetchable.
- **Agile ONE.**
  - Battery about 3 h and price about USD 100K are third-party estimates. humanoid.press marks them "not officially published".
  - "one of Europe's largest real-world industrial datasets" has no published size.
  - The "unveiled at Hannover Messe April 2026" of Wikipedia refers to the trade-fair showcase. The launch was 19 Nov 2025.
- **Agile Hand joint count.** The solutions page says 21 joints (15/16 DoF). An Automatica listing says 20 joints.
- **Current role of Peter Meusel.**
  - The Nov 2022 Kaufbeuren release quotes him as CEO (likely co-CEO then).
  - Current title: unverified.
  - The title of Rory Sexton moves in three steps:
    - VP Operations (2023 to 2024).
    - SVP Operations (Nov 2025).
    - Executive Director (Aug 2026).
- **AgileCore release date "June 2023" and Thor 20 availability.** They come from low-reliability or "coming soon" sources.
- **Publications.**
  - The research could tie only LensDFF (arXiv 2503.03890) to the CEO as co-author. The fetched abstract did not show affiliations.
  - Search summaries attributed a hybrid position/force "pushing" assembly skill and a visual-haptic residual-RL paper to "Agile Robots AG". Status: not verified.
  - The search found no Agile Robots dataset, model or robot-learning code release.
  - The GitHub org exists, but the research did not inspect its contents.
- **Layoffs.**
  - None found at Agile Robots itself.
  - The 421 job cuts at Bremen predate the takeover (decided by thyssenkrupp).
  - Franka restructuring: nothing found.
- **Medical robotics.** Tinavi (orthopedics; also a 2019 investor) and Remebot (neurosurgery) collaborations appear in the WSJ/onvista summary only.
- **Salary.**
  - The "USD 70,000–130,000" figure on a job-board mirror looks like an aggregator estimate, not the number of the company.
  - The senior band of EUR 95K to EUR 130K in [section 5.2](#52-questions-with-answer-hints) is a derived market estimate.
- **Chinese operations.**
  - The snippet of the agile-robots.cn site lists additional cities: Changsha, Chongqing, Harbin, Kunshan, Shenzhen, Zhengzhou.
  - Only Beijing, Shanghai, Shenzhen, Chongqing appear on the English site.
