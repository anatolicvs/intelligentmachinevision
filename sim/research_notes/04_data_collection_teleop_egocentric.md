# Data collection at scale: teleoperation, egocentric human data, rollouts, formats and sync

> **In one sentence.** This note answers how to produce, judge, store and synchronise raw robot and human data before it reaches post-training.

| Item | Value |
|---|---|
| Topic | Data collection for robot learning: teleoperation hardware, egocentric human data, autonomous rollouts and interventions, data quality, formats, synchronisation and calibration |
| Source | Primary papers, project pages, Hugging Face (HF) and LeRobot docs, industry write-ups. The URLs are in [section 6](#6-sources-list). Local hw3 code: [record_teleop_demos.py](../../imitation_learning/scripts/record_teleop_demos.py), [compute_actions.py](../../imitation_learning/scripts/compute_actions.py), [dagger_eval.py](../../imitation_learning/scripts/dagger_eval.py), [teleop_utils.py](../../imitation_learning/hw3/teleop_utils.py), [dataset.py](../../imitation_learning/hw3/dataset.py), [README.md](../../imitation_learning/README.md) |
| Compiled | 2026-09-07 |
| Read this when | You prepare for the Agile Robots "Senior Robotic Learning Engineer" interview simulation. Or you need a number, a device, a format or a sync rule for robot data collection |
| Search words | teleoperation, leader-follower, ALOHA, GELLO, UMI, egocentric, EgoMimic, DROID, Open X-Embodiment, LeRobot, MCAP, zarr, DAgger, data quality, synchronisation |

## At a glance

1. **Four device families.** Teleop hardware has converged on leader-follower arms, task-space devices, hand-held end-effectors and hand retargeting.
   See [section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces).
2. **Throughput is the product.** UMI collected about 117 episodes/h in the wild. Trained operators give about 25 to 40 usable episodes/h on tabletop tasks [industry estimate].
   See [section 1](#1-executive-summary) and [section 3.13](#313-throughput-economics).
3. **Scale of foundation-model data.** $`\pi_0`$ pre-trained on about 10,000 h. Figure's Helix used only about 500 h of teleop.
   See [section 2.3](#23-large-robot-datasets-and-fleets).
4. **Human video scales without a robot.** EgoMimic: 1 h of hand data plus 2 h of robot data beats 3 h of robot data.
   See [section 3.8](#38-egocentric-human-data-and-the-embodiment-gap).
5. **Deployment becomes data.** DAgger, RaC and verifier-curated rollouts need a verifier or a human gate. Without one, they narrow the distribution.
   See [section 3.9](#39-autonomous-rollouts-scripted-policies-and-interventions-as-data).
6. **Quality is measurable per episode.** Score saturation, jerk, gripper chatter and stalling. Keep failed episodes and label them.
   See [section 3.5](#35-smoothness-chatter-and-action-smoothing) and [section 3.6](#36-retakes-success-labels-and-failure-data).
7. **Formats split by stage.** Record in MCAP. Train from zarr, HDF5, RLDS or LeRobot v3.
   See [section 3.10](#310-formats-and-the-recording-to-training-split).
8. **Sync is a design decision.** Align every stream to the highest-latency stream. At 50 Hz, a 20 ms skew is a full step.
   See [section 3.11](#311-synchronisation-and-time-stamping).
9. **hw3 is a miniature of industry.** Industry adds real sensors, per-frame timestamps, video encoding, labels, QA scoring and dataset versioning.
   See [section 3.14](#314-mapping-the-eth-hw3-pipeline-to-industrial-practice).

## Big picture

```mermaid
flowchart LR
    A["Teleoperation: leader arms, VR, UMI, hand retargeting"] --> R["Recording: MCAP, timestamps, sync"]
    R --> Q["Per-episode QA: saturation, jerk, chatter, stalling"]
    Q -->|"feedback to operators"| A
    R --> C["Training formats: zarr, HDF5, RLDS, LeRobot v3"]
    H["Egocentric human data: Ego4D, EgoDex, Aria"] --> B["Bridges: hand pose, masking, retargeting"]
    B --> C
    L["Language labels: crowd, hindsight VLM"] --> C
    C --> P["Policy training"]
    P --> D["Rollouts and interventions: DAgger, RaC, verifier"]
    D --> C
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
  - [2.1 Teleoperation frameworks](#21-teleoperation-frameworks)
  - [2.2 Human and egocentric data](#22-human-and-egocentric-data)
  - [2.3 Large robot datasets and fleets](#23-large-robot-datasets-and-fleets)
  - [2.4 Data quality practices](#24-data-quality-practices)
  - [2.5 Formats, sync, calibration](#25-formats-sync-calibration)
- [3. Concepts explained](#3-concepts-explained)
  - [3.1 The four teleop families and what signal each produces](#31-the-four-teleop-families-and-what-signal-each-produces)
  - [3.2 Actions: absolute vs delta vs relative-trajectory, and where the gripper signal comes from](#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from)
  - [3.3 Action chunking and temporal ensembling (ALOHA/ACT)](#33-action-chunking-and-temporal-ensembling-alohaact)
  - [3.4 Idle segments, stalling and the do-nothing bias](#34-idle-segments-stalling-and-the-do-nothing-bias)
  - [3.5 Smoothness, chatter and action smoothing](#35-smoothness-chatter-and-action-smoothing)
  - [3.6 Retakes, success labels and failure data](#36-retakes-success-labels-and-failure-data)
  - [3.7 Language and retroactive annotation](#37-language-and-retroactive-annotation)
  - [3.8 Egocentric human data and the embodiment gap](#38-egocentric-human-data-and-the-embodiment-gap)
  - [3.9 Autonomous rollouts, scripted policies and interventions as data](#39-autonomous-rollouts-scripted-policies-and-interventions-as-data)
  - [3.10 Formats and the recording to training split](#310-formats-and-the-recording-to-training-split)
  - [3.11 Synchronisation and time-stamping](#311-synchronisation-and-time-stamping)
  - [3.12 Multi-camera calibration](#312-multi-camera-calibration)
  - [3.13 Throughput economics](#313-throughput-economics)
  - [3.14 Mapping the ETH hw3 pipeline to industrial practice](#314-mapping-the-eth-hw3-pipeline-to-industrial-practice)
- [4. Numbers worth remembering](#4-numbers-worth-remembering)
- [5. Interview questions with answer hints](#5-interview-questions-with-answer-hints)
- [6. Sources list](#6-sources-list)
- [7. Uncertainties and things that could not be verified](#7-uncertainties-and-things-that-could-not-be-verified)

<!-- toc:end -->

## How to read this note

| Mark | Meaning |
|---|---|
| [unverified] | No primary source backs the statement. In section 7 it also marks values that the fetched docs did not confirm. |
| [industry estimate] | A number from data-vendor blogs. Treat it as an order of magnitude, not as a measurement. |
| [estimate] | The short form of [industry estimate] in the tables of section 4. |
| [reported, not primary], [reported] | The claim comes from press reports, not from the company. |
| [secondary] | The value comes from a secondary summary, not from the primary source. |
| [ambiguous] | Summaries read the value in different ways. |
| **Plain words.** | Our restatement in everyday words. It adds no fact. |
| **Short answer.** | Our short form of a long hint. It adds no fact. |
| Q1 to Q28 | The interview questions of section 5, with the numbers of the original. |
| **Hint.** | The answer hints of the original. They are hints, not full answers. |

The original states its provenance:

- The note serves the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
- The scope: how to produce, judge, store and synchronise raw robot and human data before it ever reaches post-training.
- The author compiled it on 2026-09-07 from primary papers, project pages, HF/LeRobot docs and industry write-ups.
- Anything that no primary source backs carries the mark [unverified] or [industry estimate].

| Goal | Read |
|---|---|
| Get the whole note fast | [Section 1](#1-executive-summary), [section 4](#4-numbers-worth-remembering) |
| Choose a teleop device | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces), [section 2.1](#21-teleoperation-frameworks), [Q1](#q1-teleop-system-for-a-7-dof-arm), [Q27](#q27-umi-or-leader-arm-for-insertion) |
| Plan formats, storage and sync | [Section 3.10](#310-formats-and-the-recording-to-training-split), [section 3.11](#311-synchronisation-and-time-stamping), [section 2.5](#25-formats-sync-calibration), [Q13](#q13-where-each-format-lives), [Q14](#q14-storage-for-1000-h) |
| Prepare the interview | [Section 5](#5-interview-questions-with-answer-hints), [section 7](#7-uncertainties-and-things-that-could-not-be-verified) |

## Words and symbols

### Words

| Term | Meaning | Where |
|---|---|---|
| Teleoperation (teleop) | A person drives the robot to record demonstrations. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| Leader-follower | The follower arm copies the joint angles of the leader arm that the operator moves. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| Task-space device | A device that gives a target pose for the end-effector: a VR controller, a spacemouse. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| Hand-held end-effector | A gripper that a person carries. No robot is in the loop (UMI). | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| Retargeting | Mapping human hand keypoints onto a robot hand. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| Delta action | The action is the change from one state to the next. | [Section 3.2](#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from) |
| Relative trajectory | Poses relative to the current end-effector pose (UMI). | [Section 3.2](#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from) |
| Action chunk | A block of future actions that the policy predicts from one observation. | [Section 3.3](#33-action-chunking-and-temporal-ensembling-alohaact) |
| Temporal ensembling | The average of overlapping chunk predictions for one step, with exponential weights. | [Section 3.3](#33-action-chunking-and-temporal-ensembling-alohaact) |
| Idle segment | A run of near-zero actions while the operator pauses. | [Section 3.4](#34-idle-segments-stalling-and-the-do-nothing-bias) |
| Stalling fraction | The share of idle steps, used as a QA score (DQAF). | [Section 3.4](#34-idle-segments-stalling-and-the-do-nothing-bias) |
| Dimensionless jerk | A smoothness measure that does not depend on scale or duration. | [Section 3.5](#35-smoothness-chatter-and-action-smoothing) |
| Gripper chatter | Open/close transitions of the gripper per second. | [Section 3.5](#35-smoothness-chatter-and-action-smoothing) |
| Retake | A new recording of an episode. hw3 discards the old one. Industry keeps and labels it. | [Section 3.6](#36-retakes-success-labels-and-failure-data) |
| Hindsight labelling | A VLM writes the instruction after the clip exists. | [Section 3.7](#37-language-and-retroactive-annotation) |
| Egocentric data | Video from a camera that a person wears, for example glasses. | [Section 3.8](#38-egocentric-human-data-and-the-embodiment-gap) |
| Embodiment gap | Human hands and cameras differ from robot grippers and cameras. | [Section 3.8](#38-egocentric-human-data-and-the-embodiment-gap) |
| Co-training | Training on a mix of two data sources, for example human and robot data. | [Section 2.2](#22-human-and-egocentric-data) |
| Takeover | A human takes control during DAgger. The recorder keeps only those steps. | [Section 3.9](#39-autonomous-rollouts-scripted-policies-and-interventions-as-data) |
| Verifier-curated rollouts | Policy runs that a verifier accepts, kept as training data. | [Section 3.9](#39-autonomous-rollouts-scripted-policies-and-interventions-as-data) |
| Shard | One file that holds many episodes (LeRobot v3). | [Section 2.5](#25-formats-sync-calibration) |
| Grandmaster | The reference clock of PTP. | [Section 3.11](#311-synchronisation-and-time-stamping) |
| Intrinsics, extrinsics | Intrinsics: focal, principal point, distortion of a camera. Extrinsics: the placement of the camera. | [Section 3.12](#312-multi-camera-calibration) |
| hw3 | The ETH imitation learning homework: an SO-101 arm in MuJoCo. | [Section 3.14](#314-mapping-the-eth-hw3-pipeline-to-industrial-practice) |

### Symbols

| Symbol | Meaning | Where |
|---|---|---|
| $`q`$ | Joint vector of a robot. In section 3.2, $`q_t`$ is the orientation quaternion at step $`t`$. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`\alpha`$ | A scale: GELLO link lengths, human fingertip positions. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`T^{\text{des}}_{\text{ee}}`$ | The SE(3) target pose of the end-effector. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`J`$ | The Jacobian in the damped least-squares IK step. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`\Delta q`$, $`\Delta x`$ | Change of the joints, change of the task-space target. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`\lambda`$ | Damping of the IK step, or weight of the smoothness prior in retargeting. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`f_i`$, $`x_i`$ | Forward kinematics of robot fingertip $`i`$, human fingertip $`i`$ relative to the wrist. | [Section 3.1](#31-the-four-teleop-families-and-what-signal-each-produces) |
| $`s_t`$, $`a_t`$ | State and action at step $`t`$. | [Section 3.2](#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from) |
| $`\otimes`$ | The product in the relative-rotation formula. | [Section 3.2](#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from) |
| $`T_t`$ | The pose of the hand-held device at step $`t`$ (UMI). | [Section 3.2](#32-actions-absolute-vs-delta-vs-relative-trajectory-and-where-the-gripper-signal-comes-from) |
| $`k`$ | Chunk length (ACT). In section 3.4: the number of consecutive idle steps. | [Section 3.3](#33-action-chunking-and-temporal-ensembling-alohaact) |
| $`H`$ | Chunk length (hw3, $`\pi_0`$). | [Section 3.3](#33-action-chunking-and-temporal-ensembling-alohaact) |
| $`o_t`$ | Observation at step $`t`$. | [Section 3.3](#33-action-chunking-and-temporal-ensembling-alohaact) |
| $`w_i`$, $`m`$ | Weight of prediction $`i`$ in temporal ensembling. $`m`$ controls how fast new observations enter. | [Section 3.3](#33-action-chunking-and-temporal-ensembling-alohaact) |
| $`\varepsilon`$ | Threshold on the action size for an idle step. | [Section 3.4](#34-idle-segments-stalling-and-the-do-nothing-bias) |
| $`T`$, $`v_{\text{peak}}`$ | Duration and peak speed of a movement. | [Section 3.5](#35-smoothness-chatter-and-action-smoothing) |
| $`\ell_{\text{cam}}`$ | Camera latency. | [Section 3.11](#311-synchronisation-and-time-stamping) |
| $`\delta`$, $`\dot{s}`$ | Time by which a state is stale, rate of change of the state. | [Section 3.11](#311-synchronisation-and-time-stamping) |
| $`K`$ | Camera intrinsics. | [Section 3.12](#312-multi-camera-calibration) |
| $`AX = XB`$ | The hand-eye calibration equation for wrist cameras. | [Section 3.12](#312-multi-camera-calibration) |
| $`n`$ | Raw count of a task-robot pair. $`\pi_0`$ weights it as $`n^{0.43}`$. | [Section 2.3](#23-large-robot-datasets-and-fleets) |
| $`\pi_0`$, $`\pi_{0.5}`$ | Robot foundation models of Physical Intelligence. | [Section 2.3](#23-large-robot-datasets-and-fleets) |

### Abbreviations

| Abbreviation | Full form |
|---|---|
| ACT | Action Chunking with Transformers |
| ATE | absolute trajectory error |
| BC | behaviour cloning |
| BC-RNN | behaviour cloning with a recurrent neural network |
| BOM | bill of materials |
| CRF | constant rate factor |
| DAgger | Dataset Aggregation |
| DJ | dimensionless jerk |
| DoF | degrees of freedom |
| EE | end-effector |
| EMF | electromagnetic field |
| fps | frames per second |
| GNSS | global navigation satellite system |
| GT | ground truth |
| GUI | graphical user interface |
| HDF5 | Hierarchical Data Format version 5 |
| HF | Hugging Face |
| IK | inverse kinematics |
| IL | imitation learning |
| IMU | inertial measurement unit |
| KL | Kullback-Leibler |
| LDLJ | log-dimensionless-jerk |
| LLM | large language model |
| MH | Multi-Human |
| MPSC | multi-producer single-consumer |
| MSE | mean squared error |
| NASA-TLX | NASA Task Load Index |
| OOD | out-of-distribution |
| OXE | Open X-Embodiment |
| PH | Proficient-Human |
| PI | Physical Intelligence |
| PnP | Perspective-n-Point |
| PTP | Precision Time Protocol |
| QA | quality assurance |
| RL | reinforcement learning |
| RLDS | Reinforcement Learning Datasets |
| ROS | Robot Operating System |
| RTT | round-trip time |
| SLAM | simultaneous localization and mapping |
| SR | success rate |
| TF | TensorFlow |
| TFDS | TensorFlow Datasets |
| UMI | Universal Manipulation Interface |
| UTC | Coordinated Universal Time |
| VLA | vision-language-action |
| VLM | vision-language model |
| VR | virtual reality |

## 1. Executive summary

> **Plain words.** Collect robot data fast and cheaply. Check the quality of each episode. Store the data in a format that fits each stage of the pipeline.

1. **Teleop hardware has converged on four families.**
   - (a) Joint-space leader-follower arms: ALOHA (bimanual station, less than USD 20k) and GELLO (leader, less than USD 300).
   - (b) Task-space devices: virtual reality (VR) controllers and headsets, 3D spacemouse.
   - (c) Hand-held "robot-free" end-effectors: the Universal Manipulation Interface, UMI (GoPro and a USD 73 gripper, ORB-SLAM3 pose).
   - (d) Vision and VR hand retargeting for dexterous hands and humanoids: AnyTeleop, Open-TeleVision on Apple Vision Pro.
   - User studies consistently show that leader arms and VR beat the spacemouse on speed and success for contact-rich / rotation-heavy tasks.
2. **Throughput is the product that matters.**
   - ALOHA collected 50 demos for each task in 10 to 20 min of data (30 to 60 min wall clock).
   - UMI collected 1,400 in-the-wild episodes in 12 person-hours (about 117/h). UMI was 3x faster than spacemouse teleop.
   - Industry benchmarks for trained operators [industry estimate]:
     - About 25 to 40 usable episodes/h on tabletop tasks.
     - 2 to 4 episodes/h for hard bimanual tasks.
     - 10% to 30% quality-assurance (QA) rejection.
3. **Foundation-model data scale.**
   - $`\pi_0`$ pre-trained on about 10,000 h and 903M timesteps, across 7 robot configs and 68 tasks.
   - Open X-Embodiment (OXE) is about 9.1% of the $`\pi_0`$ mixture. The per-task weights are $`n^{0.43}`$.
   - Figure's Helix used only about 500 h of multi-robot, multi-operator teleop. Its instructions come from hindsight labelling with a vision-language model (VLM).
   - DROID: 76k successful trajectories, 350 h, 564 scenes. 50 collectors worked on 18 identical Franka platforms.
   - OXE: 1M+ trajectories, 22 embodiments, 60 datasets.
4. **Egocentric human data is the passively scalable source.**
   - Ego4D: 3,670 h.
   - Ego-Exo4D: 1,286 h. Aria glasses give 21-landmark hand tracking at 30 Hz, gaze and simultaneous localization and mapping (SLAM).
   - EgoDex: 829 h, 338k demos, 194 tasks. It has 3D hand tracking from Apple Vision Pro.
   - EgoMimic: 1 h of Aria hand data plus 2 h of robot data beats 3 h of robot data alone.
   - The EgoMimic gain: +34% to +228%.
   - Tesla reportedly moved Optimus collection from mocap suits plus VR to helmet and backpack camera rigs in 2025. The goal was to scale faster.
5. **Autonomous rollouts and interventions are the second-largest lever after teleop.**
   - These methods turn deployment into data:
     - Dataset Aggregation (DAgger)-style takeover (hw3 Exercise 2).
     - RaC "recovery + correction" pairs.
     - Verifier-curated rollouts.
     - Guided self-improvement.
   - They need a success verifier or a human gate. Without one, they narrow the distribution.
6. **Data quality is measurable per episode.**
   - The metrics: action-limit saturation, log-dimensionless-jerk smoothness, gripper chatter rate, stalling fraction.
   - A 2026 closed-loop QA system (DQAF) scored episodes from 0 to 10. It caught 85.7% of failures.
   - With post-episode natural-language feedback, DQAF raised operator success from 66.7% to 93.3%.
   - robomimic showed that operator proficiency changes which algorithms work at all. The two cases: Proficient-Human (PH), 200 demos from one expert, and Multi-Human (MH), 300 demos from 6 mixed operators.
7. **Idle segments, retakes and gripper commands vs states are the classic gotchas.**
   - The hw3 README warns that standing still bakes a "do nothing" bias into policies trained with mean squared error (MSE).
   - hw3 takes the gripper action from the control command, not from the state. The reason: the state never shows the squeezing force.
   - DROID excluded about 16k unsuccessful episodes from the headline count but kept them.
8. **Formats split by pipeline stage.**
   - Live recording: MCAP/rosbag2 (append-only, crash-safe, indexed, heterogeneous schemas).
   - Training: zarr (hw3, Diffusion Policy: `data/*` and `meta/episode_ends`).
   - Training: HDF5 (robomimic).
   - Training: RLDS/TFRecord (OXE, DROID).
   - Training: LeRobotDataset v3 (parquet shards, AV1/H.264 MP4 shards, relational episode metadata, Hub streaming).
9. **Synchronisation is a first-class design decision.**
   - UMI aligns every stream to the highest-latency stream (usually the camera). It measures camera latency with on-screen QR timestamps.
   - LeRobot rejects frames whose timestamp deviates from the fps grid by more than `tolerance_s = 1e-4`.
   - Hardware-triggered cameras timestamp at trigger plus half exposure.
   - Precision Time Protocol (PTP) against a grandmaster clock is the standard for multi-host rigs.
10. **The ETH hw3 pipeline is a faithful miniature of industry.** The pipeline, in order: keyboard teleop, zarr, delta actions, sliding-window chunks, DAgger.
    - Same zarr layout as Diffusion Policy.
    - Same delta convention: $`a_t = s_{t+1} - s_t`$.
    - Same retake: "discard = rollback to last episode end".
    - Same chunk-boundary care.
    - Industry adds real sensors, per-frame timestamps, video encoding, calibration/operator/task metadata, language labels, QA scoring and dataset versioning.

## 2. Key facts with source URLs

> **Plain words.** This section lists the systems, datasets and practices of the note. Each block gives the numbers of one item and the link to its source.

### 2.1 Teleoperation frameworks

> **Plain words.** One block for each teleop system: what it is, its numbers, its source.

#### ALOHA and ACT (2023)

**What it is.** A bimanual leader-follower station. The operator puppeteers the robot in joint space.
ACT stands for Action Chunking with Transformers.

| Fact | Value |
|---|---|
| Arm prices | WidowX leaders USD 3,300, ViperX followers about USD 5,600 each |
| Total cost | Less than USD 20k |
| Cameras | 4 Logitech C922x webcams at 480x640 |
| Rate | 50 Hz |
| Demonstrations for each task | 50 (100 for thread-velcro) |
| Data for each task | 10 to 20 min of data, 30 to 60 min wall clock |
| Episode length | 400 to 700 steps (8 to 14 s) |
| Action chunk | $`k = 100`$ |
| Success | 1% at $`k = 1`$, 44% at $`k = 100`$ |

**Source.** [arXiv 2304.13705](https://arxiv.org/abs/2304.13705)

#### Mobile ALOHA (2024)

**What it is.** ALOHA on an AgileX Tracer base (USD 7,000). The operator teleoperates the base through a tether at the operator's waist.

| Fact | Value |
|---|---|
| Total cost | USD 32k |
| Battery | 1.26 kWh, 14 kg |
| Payload | 1.5 kg |
| Cameras | 3 cameras (2 wrist, 1 top), 480x640 at 50 Hz |
| Demonstrations for each task | 50 (20 for Cook Shrimp, High Five) |
| Co-training | With 825 static-ALOHA demos over 12 tasks |
| Call Elevator | 95% vs 0% without co-training |
| Action chunk | 45 |

**Source.** [arXiv 2401.02117](https://arxiv.org/abs/2401.02117), [mobile-aloha.github.io](https://mobile-aloha.github.io/)

#### ALOHA 2 (2024)

**What it is.** An upgrade for ergonomics and robustness. The hardware is fully open-sourced.

**Source.** [arXiv 2405.02292](https://arxiv.org/abs/2405.02292)

#### GELLO (2023)

**What it is.** A scaled, kinematically equivalent, 3D-printed leader. It outputs joint positions.

| Fact | Value |
|---|---|
| Scale | $`\alpha = 0.5`$ for UR5 |
| Servos | Dynamixel XL-330, about USD 35 each |
| Cost and build | Less than USD 300 bill of materials (BOM), about 30 min assembly |
| Robots | Franka, UR5, xArm7 |
| User study | 12 participants on 5 bimanual tasks. Consistently faster than VR controllers and spacemouse. |
| Success (secondary summary) | 0.92 vs 0.72 VR vs 0.63 spacemouse |

**Source.** [GELLO project page](https://wuphilipp.github.io/gello_site/), [arXiv 2309.13037](https://arxiv.org/abs/2309.13037)

#### UMI (2024)

**What it is.** A hand-held gripper. The pose comes from ORB-SLAM3 visual-inertial tracking. The gripper width comes from fiducials.

| Fact | Value |
|---|---|
| Hardware | GoPro Hero 9, 155 degree fisheye, side mirrors |
| IMU | An inertial measurement unit (IMU), muxed into the MP4 |
| Gripper weight | 780 g |
| Cost | USD 73 BOM plus USD 298 GoPro kit |
| Absolute trajectory error (ATE) | 6.1 mm / 3.5 degrees |
| Inter-gripper error | 10.1 mm / 0.8 degrees |
| Data | 1,400 cup episodes in 30 locations in 12 person-hours |
| Speed | 3x faster than spacemouse. 48% to 64% of bare-hand speed. |
| Spacemouse | 0 successful tossing demos in 15 min |

**Source.** [arXiv 2402.10329](https://arxiv.org/abs/2402.10329)

#### Fast-UMI and FastUMI-100K (2024 to 2025)

**What it is.**

- A UMI variant. It uses RealSense T265 6-DoF (degrees of freedom) tracking instead of offline SLAM.
- A 100k-episode UMI-style dataset.

**Source.** [arXiv 2510.08022](https://arxiv.org/pdf/2510.08022)

#### DexCap (2024)

**What it is.** A capture rig: mocap gloves, wrist trackers, a chest rack and a mini-PC in a backpack.

| Fact | Value |
|---|---|
| Fingers | Rokoko electromagnetic field (EMF) mocap gloves. The tracking is occlusion-proof. |
| Wrists | One RealSense T265 for each wrist, for 6-DoF |
| Chest rack | RGB-D LiDAR camera plus 3 SLAM cams |
| Compute | Mini-PC in a backpack |
| Battery | About 40 min for each session |

**Source.** [dex-cap.github.io](https://dex-cap.github.io/), [arXiv 2403.07788](https://arxiv.org/abs/2403.07788)

#### Open-TeleVision (2024)

**What it is.** An Apple Vision Pro streams the head, hand and wrist poses. The robot head has an active stereo RGB camera with 2 to 3 DoF. The camera follows the operator's head.

| Fact | Value |
|---|---|
| Robots | Unitree H1 (multi-finger hands) and Fourier GR-1 (grippers) |
| Tasks | 4 long-horizon tasks |

**Source.** [arXiv 2407.01512](https://arxiv.org/pdf/2407.01512)

#### AnyTeleop (NVIDIA, 2023)

**What it is.** Vision-based (single or multi camera) hand-arm teleop with retargeting. It works in IsaacGym, SAPIEN and on real robots. It is open-sourced.

**Source.** [arXiv 2307.04577](https://arxiv.org/abs/2307.04577)

#### Meta Quest, OPEN TEACH, BEAVR and vr-teleop-kit

**What it is.** Open-source Quest-based teleop. It uses differential inverse kinematics (diff-IK) and LeRobot teleoperator plug-ins.

**Source.** [OPEN TEACH](https://open-teach.github.io/), [arXiv 2508.09606v1](https://arxiv.org/html/2508.09606v1), [vr-teleop-kit on GitHub](https://github.com/Dream-Machines-Robotics/vr-teleop-kit)

#### DROID rig

**What it is.** The collection rig of DROID.

| Fact | Value |
|---|---|
| Arm and gripper | Franka Panda, Robotiq 2F-85 |
| Cameras | 2x ZED 2, plus a wrist ZED Mini |
| Controller | Meta Quest 2 controllers |
| Rate | 15 Hz |
| More facts | See [section 2.3](#23-large-robot-datasets-and-fleets) |

**Source.** [arXiv 2403.12945](https://arxiv.org/abs/2403.12945)

#### Device studies (2025 to 2026)

| Study result | Detail |
|---|---|
| VR vs SpaceMouse | No difference on static tasks. VR is significantly better on dynamic / rotation-heavy tasks. VR has a lower workload. |
| Gamepad / 3D-mouse vs VR controller | The gamepad / 3D-mouse is faster on completion time. VR has a higher first-attempt success and a higher NASA Task Load Index (NASA-TLX) load. |

**Source.** [arXiv 2601.13042](https://arxiv.org/html/2601.13042), [arXiv 2603.00020](https://arxiv.org/html/2603.00020)

### 2.2 Human and egocentric data

> **Plain words.** Video of people gives scenes and hand motion at scale, without a robot. This part lists the main human datasets and tools.

#### Ego4D

| Fact | Value |
|---|---|
| Content | 3,670 h of daily-life egocentric video |
| Scale | 931 camera wearers, 74 locations, 9 countries |
| Extra data | Parts with audio, 3D meshes, gaze, stereo, multi-cam |

**Source.** [arXiv 2110.07058](https://arxiv.org/abs/2110.07058), [ego4d-data.org](https://ego4d-data.org/)

#### Ego-Exo4D

| Fact | Value |
|---|---|
| Scale | 1,286 h, 740 participants, 13 cities, 123 scenes |
| Cameras | Aria glasses (ego) plus up to 4 exo cameras |
| Sensors | 7-channel audio, IMU, two grayscale SLAM cams, gaze, head pose, point clouds |
| Body pose | The largest manual egocentric body-pose ground truth (GT) |

**Source.** [Meta AI blog on Ego-Exo4D](https://ai.meta.com/blog/ego-exo4d-video-learning-perception/)

#### Project Aria MPS hand tracking

| Fact | Value |
|---|---|
| Landmarks | 21 for each hand |
| Transform | 6-DoF wrist-to-device |
| Normals | Wrist and palm normals |
| Rate | 30 Hz |
| Input | The SLAM cameras |

**Source.** [Project Aria hand tracking docs](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking)

#### EgoDex (Apple, 2025)

| Fact | Value |
|---|---|
| Video | 829 h of 1080p/30 Hz egocentric video, 90M frames |
| Content | 338k demonstrations, 194 tabletop tasks |
| Tracking | 3D hand and finger tracking, recorded on-device on Apple Vision Pro (multi-camera plus SLAM) |

**Source.** [Apple research page](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation), [ml-egodex on GitHub](https://github.com/apple/ml-egodex)

#### EgoMimic (2024)

| Fact | Value |
|---|---|
| Hardware | Aria glasses and low-cost bimanual arms |
| Method | Co-training on masked human and robot images in a shared frame |
| Result | 2 h robot plus 1 h hand data beats ACT with 3 h robot data |
| Gain | +34% to +228% over robot-only |

**Source.** [egomimic.github.io](https://egomimic.github.io/), [arXiv 2410.24221](https://arxiv.org/abs/2410.24221)

#### HaMeR (2023)

| Fact | Value |
|---|---|
| Model | A ViT-H transformer. It regresses the MANO pose $`\theta`$, the shape $`\beta`$ and the camera. |
| Use | Works egocentric and third-person, under occlusion and with gloves |
| Role | An annotation pipeline for hand-joint labels |
| MANO pose size | 15 joints $`\times`$ 3 axis-angle = 45 dims (+3 global) |
| MANO shape size | 10 shape params |

**Source.** [arXiv 2312.05251](https://arxiv.org/abs/2312.05251)

#### Humanoid Everyday (2025)

| Fact | Value |
|---|---|
| Scale | 10.3k trajectories, more than 3M frames, 260 tasks in 7 categories |
| Sensors | RGB, depth, LiDAR, tactile, IMU, joint torques |
| Sync | Synchronised at 30 Hz with sub-ms timestamping |
| Extras | Language annotations, a cloud evaluation platform |

**Source.** [arXiv 2510.08807](https://arxiv.org/pdf/2510.08807)

#### Tesla Optimus collection

- 2024 job posts asked for "data collection operators" in mocap suits plus VR headsets.
  - Pay: USD 25.25 to USD 48/h.
  - Work: walking 7+ h/day, carrying up to 30 lb.
  - Height: 5'7" to 5'11".
  - Hires: 50+ reported.
- 2025 press reports (Business Insider, relayed by others) say Tesla moved to helmet plus backpack rigs. [reported, not primary]
  - The rigs have five cameras and 30 to 40 lb device packs.
  - The aim: to scale collection.

**Source.** [heise.de](https://www.heise.de/en/news/Tesla-hires-over-50-people-for-Optimus-training-in-motion-capture-suits-9841052.html), [eWeek](https://www.eweek.com/news/tesla-optimus-robot-training/)

### 2.3 Large robot datasets and fleets

> **Plain words.** These are the big datasets and models. Each block gives the size and the key facts of one dataset or model.

#### DROID

| Fact | Value |
|---|---|
| Successful data | 76k successful trajectories (about 350 h) |
| Coverage | 564 scenes in 52 buildings, 86 verbs |
| People | 50 collectors, 13 institutions |
| Platforms | 18 identical platforms |
| Duration | 12 months |
| Rate | 15 Hz |
| Unsuccessful data | DROID also collected about 16k unsuccessful trajectories (excluded from the headline) |
| Instructions | Up to 3 crowd-sourced instructions for each episode (tasq.ai) |
| Collection graphical user interface (GUI) | It samples the task at random. It prompts scene augmentations: nudge the base, move or re-calibrate the cameras, change the lighting. |
| Calibration | 1,417 calibrated camera viewpoints |
| Co-training | +22% in-distribution, +17% out-of-distribution (OOD) |
| Scene diversity | The diverse-scene subset beats the 20-scene subset at equal size |
| Format and license | RLDS, CC-BY 4.0 |

**Source.** [arXiv 2403.12945](https://arxiv.org/abs/2403.12945), [droid-dataset.github.io](https://droid-dataset.github.io/)

#### Open X-Embodiment (OXE)

| Fact | Value |
|---|---|
| Scale | 1M+ trajectories, 22 embodiments, 21 institutions, 60 datasets |
| Content | 527 skills, 160,266 tasks |
| Format | RLDS tfrecords |
| Action | Canonical 7-D end-effector (EE) action (xyz, rpy, gripper). Normalised per dataset, de-normalised per embodiment. |
| Camera | One canonical camera for each dataset, resized |
| Results | RT-1-X +50% mean success on small datasets. RT-2-X about 3x on emergent skills. |

**Source.** [arXiv 2310.08864](https://arxiv.org/abs/2310.08864)

#### pi0

| Fact | Value |
|---|---|
| Scale | 903M timesteps, about 10,000 h |
| Coverage | 7 robot configs, 68 tasks |
| Mixture | 90.9% proprietary (106M single-arm, 797M dual-arm) plus 9.1% open (OXE, Bridge v2, DROID) |
| Weights | $`n^{0.43}`$ for each task-robot pair |
| Actions | 50 Hz, chunk $`H = 50`$ |
| Post-training | 5 h (simple) to 100+ h (complex) for each task |

**Source.** [arXiv 2410.24164](https://arxiv.org/abs/2410.24164)

#### pi0.5

| Fact | Value |
|---|---|
| Mobile-manipulation subset | About 400 h |
| Generalisation | It grows with the number of distinct training environments. About 100 environments approaches a model trained in the test homes. |

**Source.** [Physical Intelligence blog on pi0.5](https://www.pi.website/blog/pi05), [arXiv 2504.16054](https://arxiv.org/pdf/2504.16054)

#### Figure Helix

| Fact | Value |
|---|---|
| Teleop data | About 500 h (less than 5% of prior vision-language-action (VLA) datasets), multi-robot, multi-operator |
| Auto-labeling VLM prompt | "What instruction would you have given the robot to get the action seen in this video?" |
| S1 | 80M params at 200 Hz over 35 DoF |
| S2 | 7B VLM at 7 to 9 Hz |

**Source.** [figure.ai/news/helix](https://www.figure.ai/news/helix)

#### Fleet sizes

Fleet sizes at Physical Intelligence (PI), Figure and Tesla are **not disclosed in primary sources**. See [section 7](#7-uncertainties-and-things-that-could-not-be-verified).

### 2.4 Data quality practices

> **Plain words.** Good data needs a measured quality, a clean recording path and a clear label for each episode.

#### robomimic study

| Fact | Value |
|---|---|
| Proficient-Human | 200 demos from one experienced operator |
| Multi-Human | 300 demos from 6 operators in "better/okay/worse" pairs (50 each) |
| Result on human data | History-aware BC-RNN wins |
| Result on mixed quality | Offline reinforcement learning (RL) struggles with mixed-quality human data |

**Source.** [robomimic study](https://robomimic.github.io/study/), [arXiv 2108.03298](https://arxiv.org/abs/2108.03298)

#### DQAF closed-loop QA (2026)

**What it is.** A closed-loop quality-assurance (QA) system. See [section 3.5](#35-smoothness-chatter-and-action-smoothing) for the metrics.

| Fact | Value |
|---|---|
| Per-episode metrics | Action-range saturation, LDLJ (log-dimensionless-jerk) smoothness, gripper chatter (transitions/s), stalling fraction |
| Score | DQAF weights the metrics into a 0 to 10 score |
| Thresholds | Calibrated for each task from expert demos by percentiles |
| Feedback | Feedback written by a large language model (LLM): what / where / how |
| Failure detection | 85.7% failure recall (24/28), 2 false positives on 100 episodes |
| Pilot | 3 operators x 30 trials |
| Pilot success | 93.3% vs 66.7% |
| Pilot quality | 8.8 vs 8.2 |
| Pilot errors | 1.0 vs 2.0 errors/episode |
| Latency | 43 s (20 s overlapped) |
| Human review | 15 s/episode |

**Source.** [arXiv 2605.26349v1](https://arxiv.org/html/2605.26349v1)

#### Trossen SDK practice

- Recording uses a lock-free multi-producer single-consumer (MPSC) queue and a drain thread.
- Messages are protobuf: `JointState`, `RawImage`, `Odometry2D`. They carry monotonic and UTC timestamps.
- Export goes to LeRobot v2.
- The advice: "measure latency rather than assume it".
- The data has deliberate variation in object pose, lighting and operator style.

**Source.** [Trossen Robotics post](https://www.trossenrobotics.com/post/robot-teleoperation-physical-ai-data-collection)

#### Industry throughput and cost benchmarks

**Source.** Vendor blogs. [industry estimate]

| Quantity | Value |
|---|---|
| Simple pick-place | 20 to 40 demos/h |
| Multi-step | 10 to 20 demos/h |
| Hard bimanual | 2 to 4 demos/h |
| Novices | 8 to 12/h, then 25 to 40/h after 2 to 3 weeks |
| Session limit | 45 min |
| QA rejection | 10% to 30% |
| Simple programs | USD 15 to 30/h |
| Labour cost | USD 40/h all-in x 30 usable/h gives 50k episodes at about USD 67k labour |
| ALOHA-class station | About USD 20k |

Links: [dexset.ai](https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/), [claru.ai](https://claru.ai/training-data/teleoperation), [evsint.com](https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/)

#### VLM annotation

Gemini 2.5 Pro pipelines decompose Bridge-v2 trajectories into hierarchical subtask / motion / action language. The relabelling has three stages:

1. Generate sub-task descriptions.
2. Segment temporally.
3. Diversify the instructions with object / spatial attributes.

**Source.** [arXiv 2509.22195v1](https://arxiv.org/html/2509.22195v1), [arXiv 2606.10918v1](https://arxiv.org/html/2606.10918v1), [arXiv 2512.20876](https://arxiv.org/html/2512.20876)

#### Autonomous and intervention data

- RaC: the human rewinds the robot to an in-distribution state. Then the human gives a correction segment. This pairs recovery with correction.
- ReGuide uses guided rollouts as self-improvement data.
- Verifier-curated rollouts replace demos.

**Source.** [rac-scaling-robot.github.io](https://rac-scaling-robot.github.io/), [arXiv 2606.28939](https://arxiv.org/pdf/2606.28939), [arXiv 2606.18247](https://arxiv.org/pdf/2606.18247)

### 2.5 Formats, sync, calibration

> **Plain words.** Record in a format that survives a crash. Train from a format that reads fast. Keep every clock in step.

#### LeRobotDataset v3

**Version.** lerobot 0.4.0 or later.

| Path or feature | Content |
|---|---|
| `meta/info.json` | Schema, fps, codebase_version, path templates |
| Other meta files | `meta/stats.json`, `meta/tasks.jsonl` |
| `meta/episodes/` | Chunked parquet with lengths, tasks, offsets |
| `data/` | Parquet shards with many episodes per file |
| `videos/<camera>/` | MP4 shards with many episodes per file |
| `StreamingLeRobotDataset` | Streams from the Hub |
| `delta_timestamps` | Windows |
| `finalize()` | You must call it |
| Converter | From v2.1 (one file per episode) |

**Numbers.** Reference dataset yaak-ai/L2D-v3: 10k episodes, about 500 GB.

**Source.** [LeRobotDataset v3 docs](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3), [Hugging Face blog](https://huggingface.co/blog/lerobot-datasets-v3)

#### LeRobot video and timestamps

| Setting | Value |
|---|---|
| `vcodec` | `libsvtav1` (AV1) by default |
| `pix_fmt` | `yuv420p` |
| Keyframe interval | `g` |
| Other setting | CRF (constant rate factor) |
| Allowed codecs | h264, hevc, libsvtav1 |
| `tolerance_s` | `1e-4` (the default timestamp tolerance) |

**Source.** [LeRobot streaming video encoding docs](https://huggingface.co/docs/lerobot/en/streaming_video_encoding), [lerobot issue 367](https://github.com/huggingface/lerobot/issues/367)

#### MCAP

- A modular container for heterogeneous timestamped data.
- ROS1, ROS2, Protobuf, JSON-Schema and FlatBuffers can live in one file.
- It is append-only with crash recovery.
- It has indexed seeking and embedded schemas.
- It is the default rosbag2 storage since ROS 2 Iron (May 2023).

**Source.** [mcap.dev guides](https://mcap.dev/guides), [Foxglove blog](https://foxglove.dev/blog/introducing-the-mcap-file-format)

#### RLDS

A DeepMind spec and toolchain on TensorFlow Datasets (TFDS). It uses tfrecord serialisation. OXE and DROID use it.

**Source.** [arXiv 2310.08864v9](https://arxiv.org/html/2310.08864v9)

#### Format comparison

Record in MCAP. Convert to HDF5, RLDS, zarr or LeRobot for training. The sequential message layout of MCAP lacks random access to timesteps.

**Source.** [Trossen Robotics comparison](https://www.trossenrobotics.com/post/robotics-dataset-formats-comparison), [forge on GitHub](https://github.com/arpitg1304/forge)

#### Sync and calibration

- A microcontroller sends a hardware trigger. Exposure starts on the rising edge. The timestamp is the trigger time plus half the exposure.
- A Precision Time Protocol (PTP) grandmaster (for example, a global navigation satellite system (GNSS) clock) serves all sensors and computers.
- Rolling-shutter cameras get mid-exposure timestamps.
- DROID ships intrinsics and extrinsics for 1,417 viewpoints.

**Source.** [arXiv 2607.15889](https://arxiv.org/html/2607.15889), [arXiv 2602.18164](https://arxiv.org/pdf/2602.18164)

## 3. Concepts explained

> **Plain words.** This section explains how teleop devices, actions, chunks, quality filters and human video turn into robot training data.

### 3.1 The four teleop families and what signal each produces

> **Plain words.** Each teleop device gives a different signal. The signal can be joint angles, a hand pose or fingertip positions.

#### Family 1: Joint-space leader-follower (ALOHA, GELLO, SO-101 leader)

> **Plain words.** The follower arm copies the joint angles of the leader arm.

**Rule.** The follower tracks the joint vector of the leader:

```math
q_{\text{follower target}}(t) = q_{\text{leader}}(t)
```

GELLO scales the link lengths by $`\alpha`$ but keeps the joint angles identical. So the mapping is the identity in joint space.

**Pros.** No IK, no singularities, intuitive, cheap, high bandwidth, natural for bimanual work.

**Cons.**

- One leader for each robot morphology.
- The operator feels no contact forces unless the device is bilateral.
- Hard for humanoids and hands.

#### Family 2: Task-space devices (VR controllers and headsets, spacemouse, haptic devices)

> **Plain words.** The device gives a target pose for the hand of the robot. A solver turns that pose into joint motion.

**Rule.** The device emits an SE(3) target $`T^{\text{des}}_{\text{ee}}(t)`$. A differential IK step turns it into joint changes (damped least squares):

```math
\Delta q = J^\top \left( J J^\top + \lambda^2 I \right)^{-1} \Delta x
```

**Pros.** Morphology-agnostic, cheap.

**Cons.**

- IK failures near singularities.
- Latency.
- Spacemouse rate control is slow on rotation-heavy tasks (user studies above, see [section 2.1](#21-teleoperation-frameworks)).

#### Family 3: Hand-held end-effectors (UMI, Fast-UMI, DexCap)

> **Plain words.** A person moves a tool by hand. No robot is present. A tracker records the motion of the tool.

**Idea.** No robot is in the loop. The "action" is the SE(3) trajectory of the hand-held device. SLAM and an IMU recover it (UMI). A T265 tracker recovers it (Fast-UMI, DexCap).

**Pros.** Highest throughput, in-the-wild diversity, human-speed motion.

**Cons.**

- Observation and embodiment gap.
- Kinematic infeasibility on the target robot. UMI filters demos by reachability.
- SLAM needs texture.
- No robot latency is present at collection. You must match the latency at deployment.

#### Family 4: Vision and VR hand retargeting (AnyTeleop, Open-TeleVision, DexCap to DexIL)

> **Plain words.** The system maps the fingertips of a human hand onto the fingers of a robot hand.

**Rule.** Map the human hand keypoints onto a dexterous hand. Solve for the robot joints $`q^*`$. The second term is a smoothness prior.

```math
q^* = \arg\min_q \sum_i \lVert f_i(q) - \alpha x_i \rVert^2 + \lambda \lVert q - q_{\text{prev}} \rVert^2
```

| Symbol | Meaning |
|---|---|
| $`f_i`$ | Forward kinematics of robot fingertip $`i`$ |
| $`x_i`$ | The human fingertip $`i`$, relative to the wrist |
| $`\alpha`$ | A scale |

Open-TeleVision closes the perceptual loop with a head-following stereo camera.

### 3.2 Actions: absolute vs delta vs relative-trajectory, and where the gripper signal comes from

> **Plain words.** An action can be a target, a change, or a pose relative to the current pose. For the gripper, record the command and not only the state.

#### The hw3 convention

**Steps.**

1. Compute $`a_t = s_{t+1} - s_t`$ offline from the recorded states.
2. In the 6-D EE space, the translation delta is a subtraction. The rotation delta is $`q_{\text{rel}} = q_{t+1} \otimes q_t^*`$, converted to Euler angles.
3. Drop the last step of each episode. It has no successor.
4. Rebuild `episode_ends`.
5. Take the gripper action from the recorded control command, not from the joint state.

**Why it matters.** The state saturates when the cube blocks the jaw. The command still encodes the squeeze. The general lesson: record commands and states.

#### UMI relative trajectory

**Rule.** Poses are relative to the current EE pose:

```math
a_{t+k} = T_t^{-1} T_{t+k}
```

- This needs no global frame calibration. It is robust to base placement.
- UMI makes proprioception relative too.
- For bimanual coordination, UMI adds the inter-gripper relative pose.

#### OXE canonicalisation

- OXE maps everything to a 7-D EE vector (xyz, rpy, gripper).
- OXE normalises the vector per dataset and de-normalises it per embodiment.
- This is the cheapest way to pool 60 datasets. It discards joint-space information.

#### Why deltas

- They centre the action distribution near zero.
- They remove the dependence on the absolute workspace position.
- They make the MSE loss well conditioned.
- The downside is drift under integration. It happens if the policy runs open-loop for long chunks.

### 3.3 Action chunking and temporal ensembling (ALOHA/ACT)

> **Plain words.** The policy predicts a block of future actions at once. So it decides less often. At run time it blends overlapping blocks.

**Idea.** A chunked policy predicts $`a_{t:t+k}`$ from $`o_t`$.
At 50 Hz with $`k = 100`$, the effective decision horizon shrinks 100x.
This is why the success of ACT on the insertion task went from 1% ($`k = 1`$) to 44% ($`k = 100`$).

**Rule.** At inference, ACT overlaps the chunks.
It averages the predictions for step $`t`$ that it made at different times.
The weight of the prediction with index $`i`$ is:

```math
w_i = \exp(-m i)
```

- $`i = 0`$ is the most recent prediction.
- $`m`$ controls how fast the average takes in new observations.
- Divide by $`\sum_i w_i`$ to normalise.

**Example.** In hw3, `build_valid_indices` keeps only the start indices $`t \in [\text{start}, \text{end} - H]`$. So every training sample has a full chunk. This is why the README says not to end episodes early.

### 3.4 Idle segments, stalling and the do-nothing bias

> **Plain words.** A pause in a demo teaches the robot to stand still. Remove most of the pause.

**Problem.** Suppose that an operator pauses for 3 s at 50 Hz.
Then the data holds 150 near-zero actions at almost the same state.
Under an MSE objective, the policy at that state regresses to about zero velocity.
It can stall in deployment (a mode-averaging failure).

**Steps.** The practical filter:

1. Mark step $`t`$ as idle if $`\lVert a_t \rVert \lt \varepsilon`$ for at least $`k`$ consecutive steps. Example: $`\varepsilon`$ is 2% of the per-dim action std. $`k`$ is 0.5 s worth of steps.
2. Drop or down-weight the idle steps.
3. Keep the first and last few steps of each run. Then intentional stops survive (for example, before a grasp).

DQAF's "stalling fraction" is the same statistic. DQAF uses it as a QA score.

### 3.5 Smoothness, chatter and action smoothing

> **Plain words.** A smooth movement has little jerk. A gripper that flips open and closed is usually noise. Fix the noise at the device first.

#### Dimensionless jerk

**Rule.** For a movement of duration $`T`$ with peak speed $`v_{\text{peak}}`$:

```math
\begin{aligned}
\mathrm{DJ} &= \frac{T^3}{v_{\text{peak}}^2} \int \left\lVert \frac{d^2 v}{dt^2} \right\rVert^2 dt
\\ \mathrm{LDLJ} &= -\ln(\mathrm{DJ})
\end{aligned}
```

- Higher LDLJ means smoother in the standard definition. Some papers flip the sign.
- The measure is scale- and duration-invariant. So it can compare episodes of different length.

#### Gripper chatter

- Gripper chatter is the number of binarised open/close transitions divided by the episode duration (s).
- High chatter is usually device noise or operator hesitation. It teaches the policy to oscillate.

#### Smoothing

Smoothing means low-pass filtering, Savitzky-Golay filtering, or commanding the follower through a filtered target. It trades away high-frequency intent (contact transitions, quick regrasps).

The preferred order:

1. Fix the device (spring compensation, deadbands, better encoders).
2. Filter at recording, with a documented cutoff.
3. Rely on chunking and temporal ensembling at inference. Do not smooth the training targets after the fact.

### 3.6 Retakes, success labels and failure data

> **Plain words.** Do not throw failed runs away. Keep them and label them.

- hw3's `discard_episode()` truncates the zarr arrays back to the last `episode_ends` value. So a retake never leaves a trace.
- Industry practice is the opposite: keep everything and label it.
- DROID recorded about 16k unsuccessful trajectories next to 76k successes.
- Failures are useful for offline RL, reward models, verifiers and recovery data (RaC).

The minimum per-episode labels:

- Success flag.
- Operator id.
- Task string.
- Scene id.
- Retake reason.
- Hardware/software version.
- Calibration id.

### 3.7 Language and retroactive annotation

> **Plain words.** Adding a language label later is cheap. Making all labels consistent is hard.

**Idea.** Language labels are cheap to add after the fact and expensive to get consistent. There are three patterns:

1. Crowd instructions for each episode. In DROID, up to 3 for each episode, from different workers.
2. Hindsight VLM labelling of segmented clips (the Helix prompt in [section 2.3](#23-large-robot-datasets-and-fleets)).
3. Hierarchical subtask segmentation with a frontier VLM, using video plus proprioception. Then instruction diversification.

**Why it matters.** Consistency matters more than richness. The same verb should describe the same behaviour across the dataset. Task-conditioned policies key on it.

### 3.8 Egocentric human data and the embodiment gap

> **Plain words.** Human video shows many scenes and objects. But a human hand differs from a robot gripper, so the data needs a bridge.

**Problem.** Human video gives nearly unlimited scenes, objects and hand-object priors at human speed.
The observation differs: hands vs grippers, head-mounted vs fixed cameras.
The action differs: 21-landmark hands vs 1-DoF grippers.

**Idea.** The bridges:

- Hand pose from HaMeR/MANO or on-device tracking (Aria MPS, Vision Pro).
- Wrist-relative coordinate frames.
- Masking hands and arms in both domains (EgoMimic).
- Matching the camera placement (EgoMimic mounts the robot camera like the glasses).
- Retargeting fingertip positions for dexterous hands.

**Why it matters.** The EgoMimic result is the core economic argument: 1 h human plus 2 h robot beats 3 h robot.

### 3.9 Autonomous rollouts, scripted policies and interventions as data

> **Plain words.** A policy can produce its own data. A human or a verifier must decide which of it to keep.

- **Scripted policies.** Examples: motion-planner or state-machine demos in sim, and MimicGen-style transformation of a few human demos.
  - They are the cheapest way to fill coverage.
  - They are narrow and can be less "human-like".
  - robomimic showed that machine-generated data behaves differently from human data under offline RL vs behaviour cloning (BC).
- **DAgger / takeover** (hw3 Exercise 2).
  - The pipeline records only human-controlled steps, plus a grace period so the last chunk is complete.
  - Merge the new data with the base dataset and retrain.
  - This is the minimal viable intervention pipeline.
- **RaC.**
  - On imminent failure, the operator rewinds to a familiar state (recovery).
  - Then the operator completes the sub-task (correction), then terminates.
  - The result is a balanced recovery/correction mixture. It breaks the imitation-learning plateau on long-horizon tasks.
- **Verifier-curated rollouts.**
  - Run the policy. Keep the episodes that a verifier accepts (VLM, success detector or task-specific check). Retrain.
  - The verifier needs a false-positive rate below the failure rate of the policy. Otherwise the data degrades.
  - Always mix with human data to avoid distribution narrowing.

### 3.10 Formats and the recording to training split

> **Plain words.** Record in a format that survives a power cut. Train from a format that reads fast and takes little space.

**Record.** Use an append-only, crash-safe, indexed, schema-carrying container (MCAP).

- An unplanned power cut then loses seconds, not the session.
- Every stream keeps its own clock.

**Train.** Use a random-access, chunked, compressed store.

| Format | Notes |
|---|---|
| zarr | hw3: chunk = 12 rows, Blosc zstd level 3 with bit-shuffle. Supports append, partial reads, object storage and parallel writes. |
| HDF5 | Similar to zarr but weaker for cloud / parallel writes. |
| LeRobot v3 | Parquet shards (memory-mapped / streamed) for low-dim data. MP4 shards for pixels. |
| RLDS / tfrecord | Sequential. Pairs naturally with TF/JAX loaders. |

**Storage arithmetic.**

| Quantity | Value |
|---|---|
| One 640x480 RGB stream at 30 Hz, raw | 921.6 kB/frame x 30 = 27.6 MB/s, about 100 GB/h |
| The same stream at 2 Mbit/s AV1/H.264 | About 0.9 GB/h (about 110x smaller) |
| DROID scale: 350 h with 3 cameras | Low-TB range compressed. About 100 TB raw. |

- Video codecs trade decode CPU and random-access cost (keyframe interval `g`) against size.
- AV1 (`libsvtav1`) is the LeRobot default. The reason: it gave the best training throughput/size trade-off. h264 is a fallback.

**Metadata that must travel with the data.**

- fps.
- Feature schema.
- Normalisation stats.
- Task strings.
- Episode offsets.
- Calibration.
- Operator id.
- Device firmware.
- Timestamps in a named clock.

### 3.11 Synchronisation and time-stamping

> **Plain words.** Every sample needs a time from a known clock. All streams must line up in time before training.

**Timestamps.**

- Every sample should carry the timestamp of the sensor in a known clock, plus the receive time.
- Hardware-triggered global-shutter cameras stamp at trigger + exposure/2.
- Rolling-shutter cameras stamp at mid-exposure.
- Multi-host rigs run PTP (IEEE 1588) against a grandmaster.

**Steps.** The alignment rule of UMI:

1. Align every stream to the highest-latency stream (usually the camera).
2. Send actions ahead by the measured execution latency.
3. Measure the camera latency by filming a screen that shows QR-encoded timestamps. The formula is below the list.
4. Measure the robot latency by cross-correlating sinusoidal commands and measured positions.

```math
\ell_{\text{cam}} = t_{\text{receive}} - t_{\text{display}} - t_{\text{refresh}}
```

**Why it matters.** The numeric effect:

- If the state paired with an action is stale by $`\delta`$, the label error is about $`\dot{s} \, \delta`$.
- At 50 Hz, a 20 ms skew is a full step. The policy learns to act on the previous state.
- The LeRobot check `tolerance_s = 1e-4` rejects frames whose timestamps do not sit on the fps grid.
- The bimanual soft-sync of UMI tolerates at most 1/60 s.
- Humanoid Everyday reports sub-ms timestamping at 30 Hz.

**Limit.** hw3 has none of this, because MuJoCo is deterministic and single-clock (fixed `dt = 1/control_hz`, `substeps = round(dt_ctrl/sim_dt)`).
The first thing that a real-robot version adds is a per-frame timestamp array.

### 3.12 Multi-camera calibration

> **Plain words.** Calibration tells you where each camera sits and how it sees. Some methods need it. Others do not.

- Intrinsics $`K`$ (focal, principal point, distortion) belong to each camera.
- Extrinsics come from hand-eye calibration: $`AX = XB`$ for wrist cameras. Static cameras use board-based Perspective-n-Point (PnP).
- DROID stores calibration for 1,417 viewpoints. It deliberately re-positions and re-calibrates cameras during collection. This creates viewpoint diversity.

**Use it when.** Calibration is optional at train time for policies that consume raw pixels. It is mandatory for:

- Any 3D augmentation.
- Point-cloud policies.
- Sim replay (real-to-sim).
- Evaluation reproducibility.

### 3.13 Throughput economics

> **Plain words.** Divide the cost of one operator hour by the number of good episodes in that hour.

**Rule.**

```math
\text{cost per usable episode} = \frac{\text{wage} + \text{amortised station} + \text{QA overhead}}{\text{episodes per hour} \times (1 - \text{rejection rate})}
```

**Example.**

- With USD 40/h all-in and 30 usable episodes/h, the cost is about USD 1.33/episode.
- So 50k episodes cost about USD 67k labour (dexset figure). [industry estimate]
- With 4 usable bimanual episodes/h, the same wage gives USD 10/episode.

**Why it matters.** Interventions (RaC/DAgger) cost about one operator for each deployed robot. They record only the corrected seconds. So their cost for each informative step is far lower.

### 3.14 Mapping the ETH hw3 pipeline to industrial practice

> **Plain words.** The hw3 exercise is a small copy of an industrial data pipeline. This table puts each stage next to its industrial counterpart.

| Stage | hw3 (SO-101 in MuJoCo) | Industrial counterpart |
|---|---|---|
| Input device | Keyboard keymap driving a mocap EE target. Keys: `record`, `end_episode`, `reset`, `escape`. | Leader arm (SO-101 leader, GELLO, ALOHA), VR headset, UMI. Same start/stop/discard semantics in a GUI. |
| Loop timing | Fixed 50 Hz (10 Hz multi-cube), `time.sleep` to hold `dt`, deterministic sim | 15 to 50 Hz control, per-frame timestamps from each sensor, latency measured and matched |
| Observations | Privileged state only: joints (6), EE pos+quat (7), cube (7), gripper (1), obstacle (3), goal | Multi-camera video (AV1/H.264), proprioception, force/torque, tactile. Privileged state only in sim. |
| Writer | `ZarrEpisodeWriter`: `data/*` arrays + `meta/episode_ends`, chunk 12 rows, Blosc zstd-3 bit-shuffle, buffered flush every 12 steps | Diffusion-Policy zarr replay buffer (same layout), LeRobot v3 parquet + MP4 shards, or MCAP at the edge with offline conversion |
| Retake | `discard_episode()` resizes arrays back to the last episode end | Keep the episode, flag `success=False`, store the reason. Use it for verifiers / offline RL. |
| Actions | `compute_actions.py`: $`a_t = s_{t+1} - s_t`$ (xyz, xyz+euler, or 5 joints), gripper from the ctrl command, drop the last step | Delta or absolute joint/EE targets from the leader/VR command stream. Canonical action spec for each embodiment (OXE), relative trajectories (UMI). |
| Dataset | `SO100ChunkDataset`: sliding window of $`H`$ actions, mean/std `Normalizer` | `delta_timestamps` windows in LeRobot, chunk $`H`$ = 50 to 100, per-feature `stats.json` |
| Coverage growth | DAgger takeover in `dagger_eval.py` (records only human steps + grace period) | RaC recovery+correction, verifier-curated rollouts, fleet interventions |
| Labels | Task implied by the dataset folder. One-hot goal for multi-cube. | Task strings (`tasks.jsonl`), hindsight VLM labels, subtask segmentation, operator/scene ids |
| Evaluation | `eval.py`: success threshold, 100 episodes, 800-step cap | Sim + real A/B evaluation, leaderboards, cloud eval platforms |

## 4. Numbers worth remembering

> **Plain words.** This table lists the key numbers of the note, each with its source.

#### Numbers for teleop systems

| Quantity | Value | Source |
|---|---|---|
| ALOHA station cost, cameras, rate | Less than USD 20k; 4x 480x640 webcams; 50 Hz | [2304.13705](https://arxiv.org/abs/2304.13705) |
| ALOHA demos and time | 50 demos/task = 10 to 20 min data, 30 to 60 min wall clock; episodes 8 to 14 s | [2304.13705](https://arxiv.org/abs/2304.13705) |
| ACT chunking effect | 1% ($`k = 1`$) to 44% ($`k = 100`$) | [2304.13705](https://arxiv.org/abs/2304.13705) |
| Mobile ALOHA cost, base, co-train set | USD 32k; AgileX Tracer USD 7k; 825 static demos over 12 tasks; Call Elevator 0% to 95% | [2401.02117](https://arxiv.org/abs/2401.02117) |
| GELLO | Less than USD 300; about 30 min build; $`\alpha = 0.5`$ for UR5; faster than VR and spacemouse (12 users, 5 tasks) | [gello_site](https://wuphilipp.github.io/gello_site/) |
| UMI hardware | GoPro Hero 9 + 155 degree fisheye; gripper 780 g; USD 73 BOM + USD 298 camera kit | [2402.10329](https://arxiv.org/abs/2402.10329) |
| UMI tracking accuracy | ATE 6.1 mm / 3.5 degrees; inter-gripper 10.1 mm / 0.8 degrees | [2402.10329](https://arxiv.org/abs/2402.10329) |
| UMI throughput | 1,400 episodes / 30 locations / 12 person-hours (about 117/h); 3x spacemouse; bimanual soft-sync at most 1/60 s | [2402.10329](https://arxiv.org/abs/2402.10329) |

#### Numbers for robot datasets and models

| Quantity | Value | Source |
|---|---|---|
| DROID data | 76k successes (+ about 16k failures), 350 h, 564 scenes, 86 verbs | [2403.12945](https://arxiv.org/abs/2403.12945) |
| DROID rig and people | 50 collectors, 18 platforms, 15 Hz, 1,417 viewpoints | [2403.12945](https://arxiv.org/abs/2403.12945) |
| DROID co-training gains | +22% / +17% | [2403.12945](https://arxiv.org/abs/2403.12945) |
| OXE | 1M+ trajectories, 22 embodiments, 60 datasets, 527 skills, 160,266 tasks; RT-1-X +50%, RT-2-X about 3x | [2310.08864](https://arxiv.org/abs/2310.08864) |
| $`\pi_0`$ data | About 10,000 h, 903M steps, 7 configs, 68 tasks, 9.1% open data | [2410.24164](https://arxiv.org/abs/2410.24164) |
| $`\pi_0`$ weights, rate, chunk, post-training | Weights $`n^{0.43}`$, 50 Hz, $`H = 50`$, post-train 5 to 100+ h/task | [2410.24164](https://arxiv.org/abs/2410.24164) |
| $`\pi_{0.5}`$ | About 400 h mobile manipulation; about 100 environments, about equal to the in-domain baseline | [pi.website/blog/pi05](https://www.pi.website/blog/pi05) |
| Helix data | About 500 h teleop (less than 5% of prior VLA sets) | [figure.ai/news/helix](https://www.figure.ai/news/helix) |
| Helix S1 and S2 | S1 200 Hz / 80M / 35 DoF; S2 7 to 9 Hz / 7B | [figure.ai/news/helix](https://www.figure.ai/news/helix) |

#### Numbers for human data and operators

| Quantity | Value | Source |
|---|---|---|
| Tesla operator pay | USD 25.25 to USD 48/h; 7+ h walking/day; 30 lb loads; 50+ hires (2024) | [heise](https://www.heise.de/en/news/Tesla-hires-over-50-people-for-Optimus-training-in-motion-capture-suits-9841052.html) |
| Ego4D / Ego-Exo4D | 3,670 h, 931 wearers, 74 locations / 1,286 h, 740 participants, 13 cities | [2110.07058](https://arxiv.org/abs/2110.07058), [Meta blog](https://ai.meta.com/blog/ego-exo4d-video-learning-perception/) |
| Aria hand tracking | 21 landmarks/hand, 6-DoF wrist, 30 Hz | [projectaria docs](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking) |
| EgoDex | 829 h, 90M frames, 338k demos, 194 tasks, 1080p/30 Hz | [Apple ML](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation) |
| EgoMimic | 1 h hand + 2 h robot beats 3 h robot; +34% to +228% | [egomimic.github.io](https://egomimic.github.io/) |
| Humanoid Everyday | 10.3k trajectories, more than 3M frames, 260 tasks, 30 Hz sub-ms sync | [2510.08807](https://arxiv.org/pdf/2510.08807) |
| robomimic | PH 200 (1 operator) vs MH 300 (6 operators, 3 skill tiers) | [robomimic study](https://robomimic.github.io/study/) |
| DQAF QA | 85.7% failure recall; 93.3% vs 66.7% success with feedback; 43 s/episode (20 s overlapped); human 15 s | [2605.26349](https://arxiv.org/html/2605.26349v1) |

#### Numbers for cost and throughput

| Quantity | Value | Source |
|---|---|---|
| Operator throughput (industry) | 20 to 40/h simple, 10 to 20/h multi-step, 2 to 4/h hard bimanual; 10% to 30% rejection; 45-min sessions | [dexset](https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/), [claru](https://claru.ai/training-data/teleoperation), [evsint](https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/) [estimate] |
| Cost example (industry) | USD 40/h x 30 usable/h gives 50k episodes at about USD 67k | [dexset](https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/) [estimate] |

#### Numbers for formats and storage

| Quantity | Value | Source |
|---|---|---|
| LeRobot v3 | Parquet + MP4 shards, `finalize()`, streaming; L2D-v3 10k episodes about 500 GB; `tolerance_s=1e-4`; default AV1 (`libsvtav1`), `yuv420p` | [HF docs](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3) |
| Raw video rate | 640x480x3 at 30 Hz = 27.6 MB/s, about 100 GB/h for each camera; about 0.9 GB/h at 2 Mbit/s | arithmetic |
| MCAP | Default rosbag2 storage since ROS 2 Iron (2023); append-only, indexed, multi-schema | [mcap.dev](https://mcap.dev/guides), [foxglove](https://foxglove.dev/blog/introducing-the-mcap-file-format) |
| hw3 writer | 50 Hz, zarr v3, chunk 12 rows, Blosc zstd-3 shuffle=2 | hw3 code/README |
| hw3 demos and DAgger | 15 to 20 demos give about 70% success rate (SR); at most 25 DAgger episodes suggested | hw3 code/README |

## 5. Interview questions with answer hints

> **Plain words.** Twenty-eight practice questions. Each question has hints, not a full answer.

#### Q1. Teleop system for a 7-DoF arm

**Question.** Design a teleop data-collection system for a new 7-DoF arm doing precision assembly. Which input device and why?

**Hint.**

- Use a leader arm for the bulk of the data: GELLO-class, less than USD 300, joint-space, no IK, fast.
- Use VR for morphology-agnostic / bimanual mobile cases.
- A spacemouse is the wrong tool for rotation-heavy contact tasks (studies show lower success/speed).
- Record commands and states, force/torque, all camera timestamps.
- Measure latency before day one.

#### Q2. Throughput and cost planning

**Question.** What throughput and cost should we plan for?

**Hint.**

- Trained operators: 25 to 40 usable episodes/h on tabletop tasks, 2 to 4/h for hard bimanual tasks.
- QA rejection: 10% to 30%.
- Cost for each episode: $`(\text{wage} + \text{station} + \text{QA}) / (\text{rate} \times (1 - \text{rejection}))`$.
- An ALOHA-class station costs about USD 20k.
- UMI collects about 117 episodes/person-hour in the wild.

#### Q3. Why ACT chunks 100 actions

**Question.** Why did ACT chunk 100 actions at 50 Hz, and how does that constrain data collection?

**Hint.**

- Compounding error: 1% to 44%.
- Temporal ensembling: $`w_i = \exp(-m i)`$.
- Episodes must not end before the last full chunk (`build_valid_indices` of hw3, the DAgger grace period).

#### Q4. Delta actions and the gripper in hw3

**Question.** Explain the hw3 action $`a_t = s_{t+1} - s_t`$ and why hw3 treats the gripper differently.

**Hint.**

- Deltas centre the distribution and remove the dependence on the absolute position.
- The rotation delta comes from $`q_{t+1} \otimes q_t^*`$.
- The gripper state saturates on contact. So the command carries the squeeze intent.
- The general rule: log commands.

#### Q5. UMI and data without a robot

**Question.** What is the trick of UMI for deploying data that people collect without a robot?

**Hint.**

- Relative SE(3) trajectory actions.
- Latency matching to the slowest stream.
- Actions sent ahead by the execution latency.
- Fisheye + mirrors for implicit stereo.
- Kinematic-feasibility filtering.

**Limit.** Texture-dependent SLAM and gripper mass.

#### Q6. Robot hours or human hours

**Question.** How would you decide between robot teleop hours and egocentric human hours?

**Hint.**

- Evidence: EgoMimic (1 h human + 2 h robot beats 3 h robot), EgoDex 829 h.
- Human data buys scenes, objects and priors.
- Robot data buys embodiment and contact fidelity.
- Bridge the two with masking, wrist-relative frames and matched camera placement.
- Measure the marginal value of each hour with ablations.

#### Q7. Automatic quality metrics

**Question.** Which per-episode quality metrics would you compute automatically?

**Hint.**

- Action-limit saturation.
- LDLJ smoothness.
- Gripper chatter/s.
- Stalling fraction.
- Path-length ratio vs expert.
- Success/duration.
- Calibrate the thresholds from expert percentiles for each task.
- Close the loop with feedback to the operators (DQAF: 66.7% to 93.3%).

#### Q8. Deleting failed episodes

**Question.** Should we delete failed episodes?

**Short answer.** No. Flag them and keep them.

**Hint.**

- DROID kept about 16k failed episodes.
- Uses: verifiers, reward models, offline RL, recovery data.
- Success-filter only for plain BC.

#### Q9. Idle segments

**Question.** How do idle segments hurt and how do you filter them?

**Hint.**

- MSE mode-averaging to zero action.
- Filter: $`\lVert a_t \rVert \lt \varepsilon`$ for $`k`$ steps.
- Keep the edges of each run.
- The hw3 README has a warning.

#### Q10. Language annotation for 500 h

**Question.** Design the language annotation pipeline for 500 h of teleop.

**Hint.**

- The Helix hindsight prompt on segmented clips.
- DROID crowd instructions (up to 3/episode).
- A Gemini-class VLM for hierarchical subtask segmentation, with proprioception.
- Enforce a verb vocabulary.
- Sample-audit 5%.

#### Q11. Failure modes of autonomous rollouts

**Question.** What are the failure modes of using autonomous rollouts as training data?

**Hint.**

- Failure modes: distribution narrowing / self-imitation, verifier false positives, silent drift of the policy style.
- Fixes: a human gate (DAgger/RaC), a verifier precision budget, mixing ratios, hold-out evaluation for each iteration.

#### Q12. RaC against naive DAgger

**Question.** Describe RaC and why it beats naive DAgger for long-horizon tasks.

**Hint.**

- Pair recovery (rewind to an in-distribution state) with correction (finish the sub-task). Then terminate.
- The result is a balanced skill mixture.
- It breaks imitation-learning (IL) plateaus.

#### Q13. Where each format lives

**Question.** MCAP vs zarr vs LeRobot v3 vs RLDS: where does each live?

**Hint.**

- MCAP at the edge: append-only, crash-safe, multi-schema, indexed.
- zarr, HDF5, LeRobot and RLDS for training: random access, chunked, compressed.
- LeRobot v3 solved the one-file-per-episode filesystem problem. It uses parquet/MP4 shards, relational episode metadata and Hub streaming.

#### Q14. Storage for 1,000 h

**Question.** Estimate the storage for 1,000 h with 3 cameras.

**Hint.**

- Raw: 100 GB/h/camera at 640x480/30 Hz gives 300 TB raw.
- Compressed: about 1 GB/h/camera at 2 Mbit/s gives about 3 TB.
- Choose the codec (AV1 is the default in LeRobot) and the keyframe interval against the decode cost for random access.

#### Q15. Timestamps on a multi-camera rig

**Question.** How do you timestamp and synchronise a multi-camera rig with a robot on another host?

**Hint.**

- Hardware trigger.
- Timestamp at trigger + exposure/2 (mid-exposure).
- PTP grandmaster.
- Log the sensor times and the receive times.
- Align to the highest-latency stream.
- Tolerance checks (LeRobot 1e-4 s).
- Quantify the skew as the label error $`\dot{s} \, \delta`$.

#### Q16. Measuring teleop latency

**Question.** How would you measure and compensate teleop latency?

**Hint.**

- QR-code screen test for the camera latency.
- Sinusoid cross-correlation for the robot latency.
- Half-RTT (half the round-trip time) for proprioception.
- Shift the actions ahead at inference.
- Report the ms numbers in the dataset card.

#### Q17. Metadata for every episode

**Question.** What metadata must accompany every episode?

**Hint.**

- Task string + id.
- Success.
- Operator id.
- Scene id.
- Calibration id.
- Hardware/firmware versions.
- fps.
- Clock source.
- Retake reason.
- Control mode.
- Normalisation stats in `stats.json`.

#### Q18. DROID task sampling and augmentation

**Question.** Why did DROID force random task sampling and periodic scene augmentations?

**Hint.**

- It prevents collectors from drifting to easy tasks.
- It adds viewpoint, lighting and scene diversity (1,417 viewpoints).
- The diverse-scene subset beat a 20-scene subset at equal size.
- Co-training gains: +22% / +17%.

#### Q19. Lesson of robomimic PH vs MH

**Question.** What is the lesson of robomimic PH vs MH?

**Hint.**

- Operator proficiency and the mixture change which algorithms work.
- History-aware BC-RNN is better on human data.
- Offline RL is brittle to mixed-quality human data.
- Qualify the operators and track per-operator stats.

#### Q20. Mixture weighting in pi0

**Question.** Explain the mixture weighting $`n^{0.43}`$ of $`\pi_0`$ and why you would not train on the raw counts.

**Hint.**

- Over-represented task-robot pairs dominate.
- Sub-linear weighting keeps long-tail tasks.
- Also, OXE is only 9.1% of the mixture.
- Post-training needs 5 to 100+ h for each task.

#### Q21. Figure 500 h against pi0 10,000 h

**Question.** Compare the roughly 500 h of Figure with the roughly 10,000 h of $`\pi_0`$. What does it imply?

**Hint.**

- Quality and consistency + hindsight labels vs breadth.
- Single embodiment vs 7 configs + OXE.
- Choose by target generality.
- Label the evaluation regime of every claim.

#### Q22. Retargeting a human hand to a 3-finger gripper

**Question.** How would you retarget human hand data to a 3-finger industrial gripper?

**Hint.**

- Use MANO/HaMeR or Aria 21-landmark tracking.
- Use wrist-relative fingertip targets.
- Optimise $`\arg\min \sum \lVert f_i(q) - \alpha x_i \rVert^2 + \lambda \lVert q - q_{\text{prev}} \rVert^2`$.
- Map the pinch aperture to the gripper width.
- Validate with human-vs-robot replay in sim.

#### Q23. Mobile manipulator or humanoid

**Question.** What is different about collecting for a mobile manipulator or humanoid?

**Hint.**

- Mobile ALOHA: waist-tethered base.
- Whole-body teleop.
- Open-TeleVision: head-following stereo.
- Co-training with static data (Call Elevator 0% to 95%).
- Sync of the base odometry with the arm and camera clocks.

#### Q24. From hw3 to production

**Question.** Map the ETH hw3 pipeline to what you would build in production.

**Hint.**

- The table of [section 3.14](#314-mapping-the-eth-hw3-pipeline-to-industrial-practice) gives the map.
- Same zarr layout as Diffusion Policy, same delta actions, same retake semantics.
- Add sensors, per-frame timestamps, video encoding, labels, calibration, QA, versioning.

#### Q25. Regression after a new operator

**Question.** A model regression appeared after a new operator joined. How do you debug it through the data pipeline?

**Hint.**

- Per-operator quality metrics (jerk, chatter, stall, duration).
- Success rates.
- Action distribution drift (Kullback-Leibler (KL) divergence vs previous batch).
- Retake rate.
- Ablate the episodes of the operator.
- Feedback and qualification.

#### Q26. Deciding what to collect next

**Question.** How do you decide what to collect next?

**Hint.**

- Failure-mode clustering from evals.
- Coverage gaps by task, scene and object.
- Marginal-gain experiments (hours vs success).
- Value estimates from influence/coreset methods.
- The DROID finding: scene diversity beats volume.

#### Q27. UMI or leader arm for insertion

**Question.** Hand-held (UMI) vs leader-arm data for an assembly line with force-sensitive insertion: which and why?

**Hint.**

- UMI lacks force feedback and robot dynamics.
- Leader arms give command/state pairs with real contact.
- Hybrid: UMI for reach/approach diversity, leader arm for the contact phase.
- Kinematic-feasibility filtering.

#### Q28. Finalizing a LeRobot dataset

**Question.** What does `finalize()` of LeRobot do and why does it matter?

**Hint.**

- It flushes buffered episode metadata and closes the parquet writers (footers).
- Without it, the shards are corrupt. The hw3 `flush()` on exit is analogous.
- Design writers to be crash-safe (MCAP) or checkpointed.

## 6. Sources list

> **Plain words.** All links of the note in one place. First the papers and project pages, then formats and tools, then press, then local files.

#### Primary papers and project pages

| Topic | Links |
|---|---|
| ALOHA / ACT | [arXiv abs 2304.13705](https://arxiv.org/abs/2304.13705), [arXiv html 2304.13705](https://arxiv.org/html/2304.13705) |
| Mobile ALOHA | [arXiv 2401.02117](https://arxiv.org/abs/2401.02117), [mobile-aloha.github.io](https://mobile-aloha.github.io/) |
| ALOHA 2 | [arXiv 2405.02292](https://arxiv.org/abs/2405.02292) |
| GELLO | [project page](https://wuphilipp.github.io/gello_site/), [arXiv 2309.13037](https://arxiv.org/abs/2309.13037), secondary summary: [emergentmind](https://www.emergentmind.com/topics/gello-controller) |
| UMI | [arXiv abs 2402.10329](https://arxiv.org/abs/2402.10329), [arXiv html 2402.10329v3](https://arxiv.org/html/2402.10329v3) |
| Fast-UMI / FastUMI-100K | [arXiv 2510.08022](https://arxiv.org/pdf/2510.08022) |
| DexCap | [dex-cap.github.io](https://dex-cap.github.io/), [arXiv 2403.07788](https://arxiv.org/abs/2403.07788) |
| Open-TeleVision | [arXiv 2407.01512](https://arxiv.org/pdf/2407.01512) |
| AnyTeleop | [arXiv 2307.04577](https://arxiv.org/abs/2307.04577) |
| OPEN TEACH, BEAVR, vr-teleop-kit | OPEN TEACH: [open-teach.github.io](https://open-teach.github.io/). BEAVR: [arXiv 2508.09606v1](https://arxiv.org/html/2508.09606v1). vr-teleop-kit: [GitHub](https://github.com/Dream-Machines-Robotics/vr-teleop-kit) |
| Device studies | [arXiv 2601.13042](https://arxiv.org/html/2601.13042), [arXiv 2603.00020](https://arxiv.org/html/2603.00020) |
| DROID | [arXiv abs 2403.12945](https://arxiv.org/abs/2403.12945), [arXiv html 2403.12945v2](https://arxiv.org/html/2403.12945v2), [droid-dataset.github.io](https://droid-dataset.github.io/) |
| Open X-Embodiment | [arXiv abs 2310.08864](https://arxiv.org/abs/2310.08864), [arXiv html 2310.08864v9](https://arxiv.org/html/2310.08864v9) |
| $`\pi_0`$ | [arXiv abs 2410.24164](https://arxiv.org/abs/2410.24164), [arXiv html 2410.24164v4](https://arxiv.org/html/2410.24164v4) |
| $`\pi_{0.5}`$ | [pi.website blog](https://www.pi.website/blog/pi05), [arXiv 2504.16054](https://arxiv.org/pdf/2504.16054) |
| Figure Helix | [figure.ai/news/helix](https://www.figure.ai/news/helix) |
| Ego4D | [arXiv 2110.07058](https://arxiv.org/abs/2110.07058), [ego4d-data.org](https://ego4d-data.org/) |
| Ego-Exo4D | [Meta AI blog](https://ai.meta.com/blog/ego-exo4d-video-learning-perception/) |
| Project Aria MPS hand tracking | [Project Aria docs](https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking) |
| EgoDex | [Apple research page](https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation), [arXiv 2505.11709](https://arxiv.org/abs/2505.11709), [ml-egodex on GitHub](https://github.com/apple/ml-egodex) |
| EgoMimic | [egomimic.github.io](https://egomimic.github.io/), [arXiv 2410.24221](https://arxiv.org/abs/2410.24221) |
| HaMeR | [arXiv 2312.05251](https://arxiv.org/abs/2312.05251) |
| Humanoid Everyday | [arXiv 2510.08807](https://arxiv.org/pdf/2510.08807), [humanoideveryday.github.io](https://humanoideveryday.github.io/) |
| robomimic | [robomimic study](https://robomimic.github.io/study/), [arXiv 2108.03298](https://arxiv.org/abs/2108.03298) |
| DQAF (closing the loop in teleoperation) | [arXiv 2605.26349v1](https://arxiv.org/html/2605.26349v1) |
| RaC | [rac-scaling-robot.github.io](https://rac-scaling-robot.github.io/), [arXiv 2509.07953](https://arxiv.org/pdf/2509.07953) |
| ReGuide, verifier-curated rollouts | ReGuide: [arXiv 2606.28939](https://arxiv.org/pdf/2606.28939). Verifier-curated rollouts: [arXiv 2606.18247](https://arxiv.org/pdf/2606.18247) |
| VLM annotation | [arXiv 2509.22195v1](https://arxiv.org/html/2509.22195v1), [arXiv 2606.10918v1](https://arxiv.org/html/2606.10918v1), [arXiv 2512.20876](https://arxiv.org/html/2512.20876) |
| Sync/calibration datasets | [arXiv 2607.15889](https://arxiv.org/html/2607.15889), [arXiv 2602.18164](https://arxiv.org/pdf/2602.18164) |

#### Formats and tooling

| Topic | Links |
|---|---|
| LeRobotDataset v3 | Docs: [LeRobotDataset v3 docs](https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3). Blog: [Hugging Face blog](https://huggingface.co/blog/lerobot-datasets-v3). Porting: [porting datasets v3](https://huggingface.co/docs/lerobot/en/porting_datasets_v3) |
| LeRobot video encoding | [streaming video encoding docs](https://huggingface.co/docs/lerobot/en/streaming_video_encoding), [lerobot issue 367](https://github.com/huggingface/lerobot/issues/367) |
| MCAP | [mcap.dev guides](https://mcap.dev/guides), [Foxglove blog](https://foxglove.dev/blog/introducing-the-mcap-file-format), evaluation: [MCAP evaluation PDF](https://mcap.dev/files/evaluation.pdf) |
| Format comparison | [Trossen Robotics comparison](https://www.trossenrobotics.com/post/robotics-dataset-formats-comparison), forge converter: [forge on GitHub](https://github.com/arpitg1304/forge) |
| Trossen teleop guide | [Trossen Robotics post](https://www.trossenrobotics.com/post/robot-teleoperation-physical-ai-data-collection) |

#### Industry and press (secondary; numbers labelled as estimates)

| Topic | Links |
|---|---|
| Tesla operators | [heise.de](https://www.heise.de/en/news/Tesla-hires-over-50-people-for-Optimus-training-in-motion-capture-suits-9841052.html), [Interesting Engineering](https://interestingengineering.com/culture/tesla-paying-to-train-optimus-robot), 2025 shift: [eWeek](https://www.eweek.com/news/tesla-optimus-robot-training/) |
| Throughput/cost benchmarks | [dexset.ai](https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/), [claru.ai](https://claru.ai/training-data/teleoperation), [evsint.com](https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/), [dataxpower.com](https://www.dataxpower.com/blog/humanoid-robot-data-collection-cost) |
| Helix press | [The Robot Report](https://www.therobotreport.com/figure-humanoid-robots-demonstrate-helix-model-household-chores/) |

#### Local sources

The hw3 code:

- [`imitation_learning/scripts/record_teleop_demos.py`](../../imitation_learning/scripts/record_teleop_demos.py)
- [`scripts/compute_actions.py`](../../imitation_learning/scripts/compute_actions.py)
- [`scripts/dagger_eval.py`](../../imitation_learning/scripts/dagger_eval.py)
- [`hw3/teleop_utils.py`](../../imitation_learning/hw3/teleop_utils.py) (`ZarrEpisodeWriter`)
- [`hw3/dataset.py`](../../imitation_learning/hw3/dataset.py) (`SO100ChunkDataset`, `build_valid_indices`, `Normalizer`)
- [`README.md`](../../imitation_learning/README.md)

## 7. Uncertainties and things that could not be verified

> **Plain words.** Some numbers in this note are not firm. Each item below says which number is open and why.

1. **Fleet sizes** at Physical Intelligence, Figure and Tesla.
   - Primary sources do not publish them. Do not quote a number.
   - The only primary statements are "7 robot configurations" for $`\pi_0`$ and "multi-robot, multi-operator" for Helix. [unverified]
2. **The 2025 shift of Tesla** from mocap suits/VR to helmet + backpack camera rigs (five cameras, 30 to 40 lb packs).
   - It comes from press reports that cite insiders (Business Insider via eWeek and others).
   - It does not come from Tesla. [reported]
3. **Operator throughput and USD/h figures.**
   - The figures:
     - 20 to 40 demos/h.
     - 8 to 12/h, then 25 to 40/h after 2 to 3 weeks.
     - 45-min sessions.
     - 10% to 30% rejection.
     - USD 15 to 30/h.
     - USD 67k for 50k episodes.
   - They come from data-vendor blogs (dexset, claru, evsint, DataX).
   - Treat them as order-of-magnitude industry estimates, not measurements. [industry estimate]
4. **GELLO success rates 0.92 / 0.72 / 0.63.**
   - They come from a secondary summary (emergentmind).
   - The project page confirms only "consistently faster completion times" vs VR and spacemouse. [secondary]
5. **DROID "18".**
   - One summary reads it as 18 robots. Another reads it as 18 labs, across 13 institutions.
   - Check the phrasing of the paper itself before you quote it. [ambiguous]
6. **LeRobot default shard sizes** (MB for each parquet/MP4 file) and the AV1 CRF/keyframe defaults.
   - The docs that the research fetched did not confirm them.
   - The docs confirm only the codec (`libsvtav1`), the pixel format (`yuv420p`) and `tolerance_s = 1e-4`. [unverified]
7. **Ego4D hours.**
   - The arXiv title says "3,000 hours". The CVPR/journal versions say "3,600".
   - The dataset site and most citations say 3,670 h (931 wearers, 74 locations).
   - Quote 3,670 with the caveat that the paper title rounds down.
8. $`\pi_0`$ **timestep accounting.**
   - The paper reports 903M timesteps of proprietary data. Elsewhere it reports 906M (106M single-arm + 797M dual-arm).
   - The 3M discrepancy is likely rounding/filtering.
   - Quote "~900M timesteps ≈ 10k h".
9. **LDLJ sign convention.**
   - The standard definition (Balasubramanian et al.) makes smoother motion give a higher LDLJ.
   - The DQAF summary describes "higher = jerkier". So they likely negate it.
   - State the formula and the convention that you use.
10. **Agile Robots specifics** (their teleop hardware, data formats, fleet, annotation stack).
    - The research did not cover them. Do not assert them.
    - Use only what other research notes support with sources.
11. **AnyTeleop, DexCap, Open-TeleVision throughput** (episodes/hour).
    - The sources that the research fetched do not report it.
    - Quote no numbers for them.
