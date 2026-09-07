# 04 — Data Collection at Scale: Teleoperation, Egocentric Human Data, Autonomous Rollouts, Formats and Sync

Research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
Scope: how raw robot and human data is produced, judged, stored and synchronised before it ever reaches post-training.
Compiled 2026-09-07 from primary papers, project pages, HF/LeRobot docs and industry write-ups (URLs in Section 6). Anything not backed by a primary source is marked **[unverified]** or **[industry estimate]**.

---

## 1) Executive summary (10 bullets)

1. **Teleop hardware has converged on four families**: (a) joint-space leader–follower arms (ALOHA <$20k bimanual station, GELLO <$300 leader), (b) task-space devices (VR controllers/headsets, 3D spacemouse), (c) hand-held "robot-free" end-effectors (UMI: GoPro + $73 gripper, ORB-SLAM3 pose), (d) vision/VR hand retargeting for dexterous hands and humanoids (AnyTeleop, Open-TeleVision on Apple Vision Pro). User studies consistently show leader arms and VR beat spacemouse on speed and success for contact-rich / rotation-heavy tasks.
2. **Throughput is the product that matters**: ALOHA collected 50 demos per task in 10–20 min of data (30–60 min wall clock); UMI collected 1,400 in-the-wild episodes in 12 person-hours (~117/h) and was 3x faster than spacemouse teleop; industry benchmarks for trained operators are ~25–40 usable episodes/h on tabletop tasks, 2–4/h for hard bimanual tasks, with 10–30% QA rejection **[industry estimate]**.
3. **Foundation-model data scale**: π0 pre-trained on ~10,000 h / 903M timesteps across 7 robot configs and 68 tasks (OXE ≈ 9.1% of the mixture, per-task weights n^0.43); Figure's Helix used only ~500 h of multi-robot, multi-operator teleop with VLM hindsight-labelled instructions; DROID = 76k successful trajectories / 350 h / 564 scenes by 50 collectors on 18 identical Franka platforms; OXE = 1M+ trajectories, 22 embodiments, 60 datasets.
4. **Egocentric human data is the passively scalable source**: Ego4D 3,670 h, Ego-Exo4D 1,286 h (Aria glasses: 21-landmark hand tracking at 30 Hz, gaze, SLAM), EgoDex 829 h / 338k demos / 194 tasks with 3D hand tracking from Apple Vision Pro; EgoMimic showed 1 h of Aria hand data + 2 h robot data beats 3 h of robot data alone (+34–228%). Tesla reportedly moved Optimus collection from mocap suits + VR to helmet/backpack camera rigs in 2025 to scale faster.
5. **Autonomous rollouts and interventions are the second-largest lever after teleop**: DAgger-style takeover (hw3 Exercise 2), RaC "recovery + correction" pairs, verifier-curated rollouts and guided self-improvement all turn deployment into data; they need a success verifier or a human gate or they narrow the distribution.
6. **Data quality is measurable per episode**: action-limit saturation, log-dimensionless-jerk smoothness, gripper chatter rate, stalling fraction; a 2026 closed-loop QA system (DQAF) scored episodes 0–10, caught 85.7% of failures and raised operator success from 66.7% to 93.3% with post-episode natural-language feedback. robomimic showed operator proficiency (PH 200 demos from one expert vs MH 300 demos from 6 mixed operators) changes which algorithms work at all.
7. **Idle segments, retakes and gripper commands vs states are the classic gotchas**: hw3's README warns that standing still bakes a "do nothing" bias into MSE policies; hw3 takes the gripper *action* from the control command (not the state) because the state never shows the squeezing force; DROID excluded ~16k unsuccessful episodes from the headline count but kept them.
8. **Formats split by pipeline stage**: MCAP/rosbag2 (append-only, crash-safe, indexed, heterogeneous schemas) for live recording; zarr (hw3, Diffusion Policy: `data/*` + `meta/episode_ends`), HDF5 (robomimic), RLDS/TFRecord (OXE, DROID) and LeRobotDataset v3 (parquet shards + AV1/H.264 MP4 shards + relational episode metadata, Hub streaming) for training.
9. **Synchronisation is a first-class design decision**: UMI aligns every stream to the highest-latency stream (usually the camera) and measures camera latency with on-screen QR timestamps; LeRobot rejects frames whose timestamp deviates from the fps grid by more than `tolerance_s = 1e-4`; hardware-triggered cameras timestamp at trigger + half exposure; PTP against a grandmaster clock is the standard for multi-host rigs.
10. **The ETH hw3 pipeline (keyboard teleop → zarr → delta actions → sliding-window chunks → DAgger) is a faithful miniature of industry**: same zarr layout as Diffusion Policy, same `a_t = s_{t+1} − s_t` delta convention, same "discard = rollback to last episode end" retake, same chunk-boundary care; what industry adds is real sensors, per-frame timestamps, video encoding, calibration/operator/task metadata, language labels, QA scoring and dataset versioning.

---

## 2) Key facts with source URLs

### 2.1 Teleoperation frameworks

| System | What it is | Hard numbers | Source |
|---|---|---|---|
| **ALOHA / ACT** (2023) | Bimanual leader–follower (WidowX leaders $3,300, ViperX followers ~$5,600 each), puppeteering in joint space | <$20k total; 4 Logitech C922x webcams at 480x640; 50 Hz; 50 demos/task (100 for thread-velcro) = 10–20 min of data, 30–60 min wall clock; episodes 400–700 steps (8–14 s); chunk k=100; success 1% at k=1 → 44% at k=100 | https://arxiv.org/abs/2304.13705 |
| **Mobile ALOHA** (2024) | ALOHA on AgileX Tracer base ($7,000), base teleoperated by tethering the operator's waist | $32k total; 1.26 kWh / 14 kg battery; 1.5 kg payload; 3 cameras (2 wrist, 1 top) 480x640 @ 50 Hz; 50 demos/task (20 for Cook Shrimp, High Five); co-training with 825 static-ALOHA demos over 12 tasks; Call Elevator 95% vs 0% without co-training; chunk 45 | https://arxiv.org/abs/2401.02117 , https://mobile-aloha.github.io/ |
| **ALOHA 2** (2024) | Ergonomics/robustness upgrade, fully open-sourced hardware | — | https://arxiv.org/abs/2405.02292 |
| **GELLO** (2023) | Scaled, kinematically equivalent 3D-printed leader (α=0.5 for UR5), Dynamixel XL-330 servos (~$35 each), outputs joint positions | <$300 BOM, ~30 min assembly; Franka/UR5/xArm7; 12-participant study on 5 bimanual tasks: consistently faster than VR controllers and spacemouse (secondary summary: success 0.92 vs 0.72 VR vs 0.63 spacemouse) | https://wuphilipp.github.io/gello_site/ , https://arxiv.org/abs/2309.13037 |
| **UMI** (2024) | Hand-held gripper, GoPro Hero 9 + 155° fisheye + side mirrors, IMU muxed into MP4; ORB-SLAM3 visual-inertial pose; gripper width from fiducials | Gripper 780 g, $73 BOM + $298 GoPro kit; ATE 6.1 mm / 3.5°; inter-gripper 10.1 mm / 0.8°; 1,400 cup episodes in 30 locations in 12 person-hours; 3x faster than spacemouse; 48–64% of bare-hand speed; spacemouse: 0 successful tossing demos in 15 min | https://arxiv.org/abs/2402.10329 |
| **Fast-UMI / FastUMI-100K** (2024–25) | UMI variant with RealSense T265 6-DoF tracking instead of offline SLAM; 100k-episode UMI-style dataset | — | https://arxiv.org/pdf/2510.08022 |
| **DexCap** (2024) | Rokoko EMF mocap gloves (occlusion-proof finger tracking) + RealSense T265 per wrist for 6-DoF; chest rack with RGB-D LiDAR camera + 3 SLAM cams; mini-PC in backpack | ~40 min battery per session | https://dex-cap.github.io/ , https://arxiv.org/abs/2403.07788 |
| **Open-TeleVision** (2024) | Apple Vision Pro streams head/hand/wrist poses; robot head has active stereo RGB camera with 2–3 DoF that follows the operator's head | Unitree H1 (multi-finger hands) and Fourier GR-1 (grippers); 4 long-horizon tasks | https://arxiv.org/pdf/2407.01512 |
| **AnyTeleop** (NVIDIA, 2023) | Vision-based (single/multi camera) hand–arm teleop with retargeting; works in IsaacGym, SAPIEN and real | open-sourced | https://arxiv.org/abs/2307.04577 |
| **Meta Quest / OPEN TEACH / BEAVR / vr-teleop-kit** | Open-source Quest-based teleop with diff-IK and LeRobot teleoperator plug-ins | — | https://open-teach.github.io/ , https://arxiv.org/html/2508.09606v1 , https://github.com/Dream-Machines-Robotics/vr-teleop-kit |
| **DROID rig** | Franka Panda + Robotiq 2F-85, 2x ZED 2 + wrist ZED Mini, Meta Quest 2 controllers, 15 Hz | see 2.3 | https://arxiv.org/abs/2403.12945 |
| **Device studies** (2025–26) | VR vs SpaceMouse: no difference on static tasks, VR significantly better on dynamic/rotation-heavy tasks, lower workload; gamepad/3D-mouse faster than VR controller on completion time but VR higher first-attempt success and higher NASA-TLX load | — | https://arxiv.org/html/2601.13042 , https://arxiv.org/html/2603.00020 |

### 2.2 Human / egocentric data

- **Ego4D**: 3,670 h daily-life egocentric video, 931 camera wearers, 74 locations, 9 countries; parts with audio, 3D meshes, gaze, stereo, multi-cam. https://arxiv.org/abs/2110.07058 , https://ego4d-data.org/
- **Ego-Exo4D**: 1,286 h, 740 participants, 13 cities, 123 scenes; Aria glasses ego + up to 4 exo cameras; 7-channel audio, IMU, two grayscale SLAM cams, gaze, head pose, point clouds; largest manual egocentric body-pose GT. https://ai.meta.com/blog/ego-exo4d-video-learning-perception/
- **Project Aria MPS hand tracking**: 21 landmarks per hand, 6-DoF wrist-to-device transform, wrist/palm normals, 30 Hz, from the SLAM cameras. https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking
- **EgoDex (Apple, 2025)**: 829 h of 1080p/30 Hz egocentric video, 90M frames, 338k demonstrations, 194 tabletop tasks; 3D hand + finger tracking recorded on-device on Apple Vision Pro (multi-camera + SLAM). https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation , https://github.com/apple/ml-egodex
- **EgoMimic (2024)**: Aria glasses + low-cost bimanual arms; co-training on masked human/robot images in a shared frame; 2 h robot + 1 h hand > ACT with 3 h robot; +34–228% over robot-only. https://egomimic.github.io/ , https://arxiv.org/abs/2410.24221
- **HaMeR (2023)**: ViT-H transformer regressing MANO pose θ, shape β and camera; works egocentric/third-person, under occlusion and with gloves; used as an annotation pipeline for hand-joint labels; MANO pose is 15 joints × 3 axis-angle = 45 dims (+3 global) and 10 shape params. https://arxiv.org/abs/2312.05251
- **Humanoid Everyday (2025)**: 10.3k trajectories, >3M frames, 260 tasks in 7 categories; RGB/depth/LiDAR/tactile/IMU/joint torques synchronised at 30 Hz with sub-ms timestamping; language annotations; cloud evaluation platform. https://arxiv.org/pdf/2510.08807
- **Tesla Optimus collection**: 2024 job posts for "data collection operators" in mocap suits + VR headsets, $25.25–$48/h, walking 7+ h/day carrying up to 30 lb, height 5'7"–5'11"; 50+ hires reported. 2025 press reports (Business Insider, relayed by others) say Tesla moved to helmet + backpack rigs with five cameras and 30–40 lb device packs to scale collection — **[reported, not primary]**. https://www.heise.de/en/news/Tesla-hires-over-50-people-for-Optimus-training-in-motion-capture-suits-9841052.html , https://www.eweek.com/news/tesla-optimus-robot-training/

### 2.3 Large robot datasets and fleets

- **DROID**: 76k successful trajectories (~350 h), 564 scenes in 52 buildings, 86 verbs, 50 collectors, 13 institutions, 18 identical platforms, 12 months; 15 Hz; ~16k unsuccessful trajectories also collected (excluded from headline); up to 3 crowd-sourced instructions per episode (tasq.ai); GUI samples task at random and prompts scene augmentations (nudge base, move/re-calibrate cameras, change lighting); 1,417 calibrated camera viewpoints; co-training: +22% in-distribution, +17% OOD; diverse-scene subset beats 20-scene subset at equal size; RLDS, CC-BY 4.0. https://arxiv.org/abs/2403.12945 , https://droid-dataset.github.io/
- **Open X-Embodiment**: 1M+ trajectories, 22 embodiments, 21 institutions, 60 datasets, 527 skills, 160,266 tasks; RLDS tfrecords; canonical 7-D EE action (xyz, rpy, gripper) normalised per dataset and de-normalised per embodiment; one canonical camera per dataset resized; RT-1-X +50% mean success on small datasets, RT-2-X ~3x on emergent skills. https://arxiv.org/abs/2310.08864
- **π0**: 903M timesteps ≈ 10,000 h; 7 robot configs, 68 tasks; mixture 90.9% proprietary (106M single-arm, 797M dual-arm) + 9.1% open (OXE, Bridge v2, DROID); weights n^0.43 per task–robot; 50 Hz actions, chunk H=50; post-training 5 h (simple) to 100+ h (complex) per task. https://arxiv.org/abs/2410.24164
- **π0.5**: mobile-manipulation subset ≈ 400 h; generalisation grows with number of distinct training environments, ~100 environments approaches a model trained in the test homes. https://www.pi.website/blog/pi05 , https://arxiv.org/pdf/2504.16054
- **Figure Helix**: ~500 h teleop (<5% of prior VLA datasets), multi-robot multi-operator; auto-labeling VLM prompted "What instruction would you have given the robot to get the action seen in this video?"; S1 80M params at 200 Hz over 35 DoF, S2 7B VLM at 7–9 Hz. https://www.figure.ai/news/helix
- Fleet sizes at PI, Figure and Tesla are **not disclosed in primary sources**; see Section 7.

### 2.4 Data quality practices

- **robomimic study**: Proficient-Human = 200 demos from one experienced operator; Multi-Human = 300 demos from 6 operators in "better/okay/worse" pairs (50 each); history-aware BC-RNN wins on human data; offline RL struggles with mixed-quality human data. https://robomimic.github.io/study/ , https://arxiv.org/abs/2108.03298
- **DQAF closed-loop QA (2026)**: per-episode metrics = action-range saturation, LDLJ smoothness, gripper chatter (transitions/s), stalling fraction, weighted into a 0–10 score; task thresholds calibrated from expert demos by percentiles; LLM-written feedback (what/where/how); 85.7% failure recall (24/28), 2 false positives on 100 episodes; pilot with 3 operators x 30 trials: 93.3% vs 66.7% success, quality 8.8 vs 8.2, 1.0 vs 2.0 errors/episode; 43 s latency (20 s overlapped); human review 15 s/episode. https://arxiv.org/html/2605.26349v1
- **Trossen SDK practice**: lock-free MPSC queue + drain thread for recording; protobuf JointState/RawImage/Odometry2D with monotonic + UTC timestamps; export to LeRobot v2; "measure latency rather than assume it"; deliberate variation in object pose, lighting, operator style. https://www.trossenrobotics.com/post/robot-teleoperation-physical-ai-data-collection
- **Industry throughput/cost benchmarks** (vendor blogs, **[industry estimate]**): 20–40 demos/h simple pick-place, 10–20/h multi-step, 2–4/h hard bimanual; novices 8–12/h → 25–40/h after 2–3 weeks; 45-min session limits; 10–30% QA rejection; $15–30/h simple programs; $40/h all-in x 30 usable/h → 50k episodes ≈ $67k labour; ALOHA-class station ~$20k. https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/ , https://claru.ai/training-data/teleoperation , https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/
- **VLM annotation**: Gemini 2.5 Pro pipelines decompose Bridge-v2 trajectories into hierarchical subtask/motion/action language; three-stage relabelling (generate sub-task descriptions → temporally segment → diversify instructions with object/spatial attributes). https://arxiv.org/html/2509.22195v1 , https://arxiv.org/html/2606.10918v1 , https://arxiv.org/html/2512.20876
- **Autonomous/intervention data**: RaC = human rewinds the robot to an in-distribution state then provides a correction segment, pairing recovery + correction; ReGuide uses guided rollouts as self-improvement data; verifier-curated rollouts replace demos. https://rac-scaling-robot.github.io/ , https://arxiv.org/pdf/2606.28939 , https://arxiv.org/pdf/2606.18247

### 2.5 Formats, sync, calibration

- **LeRobotDataset v3** (lerobot ≥ 0.4.0): `meta/info.json` (schema, fps, codebase_version, path templates), `meta/stats.json`, `meta/tasks.jsonl`, `meta/episodes/` (chunked parquet with lengths, tasks, offsets), `data/` parquet shards with many episodes per file, `videos/<camera>/` MP4 shards with many episodes per file; `StreamingLeRobotDataset` from the Hub; `delta_timestamps` windows; must call `finalize()`; converter from v2.1 (one file per episode). Reference dataset yaak-ai/L2D-v3: 10k episodes ≈ 500 GB. https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3 , https://huggingface.co/blog/lerobot-datasets-v3
- **LeRobot video/timestamps**: default `vcodec=libsvtav1` (AV1), `pix_fmt=yuv420p`, keyframe interval `g` and CRF; allowed codecs h264/hevc/libsvtav1; `tolerance_s=1e-4` default timestamp tolerance. https://huggingface.co/docs/lerobot/en/streaming_video_encoding , https://github.com/huggingface/lerobot/issues/367
- **MCAP**: modular container for heterogeneous timestamped data; ROS1/ROS2/Protobuf/JSON-Schema/FlatBuffers in one file; append-only with crash recovery; indexed seeking; embedded schemas; default rosbag2 storage since ROS 2 Iron (May 2023). https://mcap.dev/guides , https://foxglove.dev/blog/introducing-the-mcap-file-format
- **RLDS**: DeepMind spec + toolchain on TFDS, tfrecord serialisation, used by OXE and DROID. https://arxiv.org/html/2310.08864v9
- **Format comparison**: record in MCAP, convert to HDF5/RLDS/zarr/LeRobot for training; MCAP's sequential message layout lacks random access to timesteps. https://www.trossenrobotics.com/post/robotics-dataset-formats-comparison , https://github.com/arpitg1304/forge
- **Sync/calibration**: hardware trigger from a microcontroller, exposure starts on rising edge, timestamp = trigger time + half exposure; PTP grandmaster (e.g., GNSS) for all sensors/computers; mid-exposure timestamps for rolling-shutter cameras; DROID ships intrinsics/extrinsics for 1,417 viewpoints. https://arxiv.org/html/2607.15889 , https://arxiv.org/pdf/2602.18164

---

## 3) Concepts explained

### 3.1 The four teleop families and what signal each produces

1. **Joint-space leader–follower (ALOHA, GELLO, SO-101 leader)**. The follower tracks the leader's joint vector: `q_follower_target(t) = q_leader(t)` (GELLO scales link lengths by α but keeps joint angles identical, so the mapping is the identity in joint space). Pros: no IK, no singularities, intuitive, cheap, high bandwidth, natural for bimanual. Cons: one leader per robot morphology; operator feels no contact forces unless bilateral; hard for humanoids/hands.
2. **Task-space devices (VR controllers/headsets, spacemouse, haptic devices)**. The device emits an SE(3) target `T_ee^des(t)`; a differential IK step turns it into joints: `Δq = J^T (J J^T + λ² I)^{-1} Δx` (damped least squares). Pros: morphology-agnostic, cheap; cons: IK failures near singularities, latency, spacemouse rate control is slow on rotation-heavy tasks (user studies above).
3. **Hand-held end-effectors (UMI, Fast-UMI, DexCap)**. No robot in the loop; the "action" is the SE(3) trajectory of the hand-held device recovered by SLAM/IMU (UMI) or a T265 tracker (Fast-UMI, DexCap). Pros: highest throughput, in-the-wild diversity, human-speed motion; cons: observation/embodiment gap, kinematic infeasibility on the target robot (UMI filters demos by reachability), SLAM needs texture, no robot latency present at collection → must be matched at deployment.
4. **Vision/VR hand retargeting (AnyTeleop, Open-TeleVision, DexCap → DexIL)**. Human hand keypoints are mapped onto a dexterous hand by solving `q* = argmin_q Σ_i ||f_i(q) − α·x_i||² + λ||q − q_prev||²` where `f_i` is the forward kinematics of robot fingertip i, `x_i` the human fingertip relative to the wrist, α a scale, and the second term a smoothness prior. Open-TeleVision closes the perceptual loop with a head-following stereo camera.

### 3.2 Actions: absolute vs delta vs relative-trajectory, and where the gripper signal comes from

- **hw3 convention**: `a_t = s_{t+1} − s_t` computed offline from recorded states; for the 6-D EE space the translation delta is subtracted and the rotation delta is `q_rel = q_{t+1} ⊗ q_t^*` converted to Euler; the last step of each episode is dropped (no successor); `episode_ends` is rebuilt. The **gripper action is taken from the recorded control command, not the joint state**, because the state saturates when the jaw is blocked by the cube while the command continues to encode the squeeze — a general lesson: record commands and states.
- **UMI relative trajectory**: `a_{t+k} = T_t^{-1} T_{t+k}` — poses relative to the current EE pose, so no global frame calibration and robustness to base placement; proprioception is also relative (and the inter-gripper relative pose for bimanual coordination).
- **OXE canonicalisation**: everything mapped to a 7-D EE vector (xyz, rpy, gripper), normalised per dataset, de-normalised per embodiment — the cheapest way to pool 60 datasets but it discards joint-space information.
- **Why deltas**: they centre the action distribution near zero, remove the dependence on absolute workspace position and make the MSE loss well conditioned; the downside is drift under integration if the policy is run open-loop for long chunks.

### 3.3 Action chunking and temporal ensembling (ALOHA/ACT)

A chunked policy predicts `a_{t:t+k}` from `o_t`; at 50 Hz with k=100 the effective decision horizon shrinks 100x, which is why ACT's success on the insertion task went from 1% (k=1) to 44% (k=100). At inference ACT overlaps chunks and averages the predictions for step t made at different times with `w_i = exp(−m·i)` (i=0 for the most recent prediction; m controls how fast new observations are incorporated), normalised by `Σ w_i`. In hw3, `build_valid_indices` keeps only start indices `t ∈ [start, end − H]` so every training sample has a full chunk — this is why the README says not to end episodes early.

### 3.4 Idle segments, stalling and the "do nothing" bias

If an operator pauses for 3 s at 50 Hz, 150 near-zero actions are recorded at almost the same state. Under an MSE objective the policy at that state regresses to ~0 velocity and can stall in deployment (a mode-averaging failure). Practical filter: mark step t idle if `||a_t|| < ε` for at least `k` consecutive steps (e.g., ε = 2% of the per-dim action std, k = 0.5 s worth of steps), then drop or down-weight those steps, but keep the first/last few of each run so that intentional stops (e.g., before a grasp) survive. DQAF's "stalling fraction" is the same statistic used as a QA score.

### 3.5 Smoothness, chatter and action smoothing

- **Dimensionless jerk** for a movement of duration T with peak speed `v_peak`: `DJ = (T³ / v_peak²) ∫ ||d²v/dt²||² dt`, `LDLJ = −ln(DJ)` (higher = smoother in the standard definition; some papers flip the sign). It is scale- and duration-invariant, so it can compare episodes of different length.
- **Gripper chatter** = number of binarised open/close transitions divided by episode duration (s). High chatter is usually device noise or operator hesitation and teaches the policy to oscillate.
- **Smoothing** (low-pass, Savitzky–Golay, or simply commanding the follower through a filtered target) trades away high-frequency intent (contact transitions, quick regrasps). Preferred order: fix the device (spring compensation, deadbands, better encoders), then filter at recording with a documented cutoff, and rely on chunking/temporal ensembling at inference rather than post-hoc smoothing of training targets.

### 3.6 Retakes, success labels and failure data

hw3's `discard_episode()` truncates the zarr arrays back to the last `episode_ends` value, i.e., a retake never leaves a trace. Industry practice is the opposite: keep everything, label it. DROID recorded ~16k unsuccessful trajectories next to 76k successes; failures are useful for offline RL, reward models, verifiers and recovery data (RaC). Minimum per-episode labels: success flag, operator id, task string, scene id, retake reason, hardware/software version, calibration id.

### 3.7 Language and retroactive annotation

Language labels are cheap to add after the fact and expensive to get consistent. Three patterns: (1) crowd instructions per episode (DROID: up to 3 per episode from different workers), (2) hindsight VLM labelling of segmented clips (Helix prompt above), (3) hierarchical subtask segmentation with a frontier VLM using video + proprioception, then instruction diversification. Consistency matters more than richness: the same verb should describe the same behaviour across the dataset because task-conditioned policies key on it.

### 3.8 Egocentric human data and the embodiment gap

Human video gives ~unlimited scenes, objects and hand-object priors at human speed, but the observation (hands vs grippers, head-mounted vs fixed cameras) and action (21-landmark hands vs 1-DoF grippers) differ. Bridges: hand pose from HaMeR/MANO or on-device tracking (Aria MPS, Vision Pro), wrist-relative coordinate frames, masking hands/arms in both domains (EgoMimic), matching camera placement (EgoMimic mounts the robot camera like the glasses), and retargeting fingertip positions for dexterous hands. EgoMimic's result — 1 h human + 2 h robot > 3 h robot — is the core economic argument.

### 3.9 Autonomous rollouts, scripted policies and interventions as data

- **Scripted policies** (motion-planner or state-machine demos in sim, MimicGen-style transformation of a few human demos) are the cheapest way to fill coverage, but they are narrow and can be less "human-like" — robomimic showed machine-generated data behaves differently from human data under offline RL vs BC.
- **DAgger / takeover** (hw3 Exercise 2): only human-controlled steps are recorded, plus a grace period so the last chunk is complete; merge with the base dataset and retrain. This is the minimal viable intervention pipeline.
- **RaC**: on imminent failure the operator rewinds to a familiar state (recovery) and then completes the sub-task (correction), then terminates — a balanced recovery/correction mixture that breaks the imitation-learning plateau on long-horizon tasks.
- **Verifier-curated rollouts**: run the policy, keep episodes a verifier (VLM, success detector, or task-specific check) accepts, retrain. Requires a verifier whose false-positive rate is below the policy's failure rate or the data degrades; always mix with human data to avoid distribution narrowing.

### 3.10 Formats and the recording→training split

- **Record** with an append-only, crash-safe, indexed, schema-carrying container (MCAP) so an unplanned power cut loses seconds, not the session, and every stream keeps its own clock.
- **Train** from a random-access, chunked, compressed store. zarr (hw3: chunk = 12 rows, Blosc zstd level 3 with bit-shuffle) supports append, partial reads, object storage and parallel writes; HDF5 is similar but weaker for cloud/parallel writes; LeRobot v3 uses parquet shards (memory-mapped/streamed) for low-dim data and MP4 shards for pixels; RLDS/tfrecord is sequential and pairs naturally with TF/JAX loaders.
- **Storage arithmetic**: one 640x480 RGB stream at 30 Hz is 921.6 kB/frame x 30 = 27.6 MB/s ≈ 100 GB/h raw; at 2 Mbit/s AV1/H.264 it is ≈ 0.9 GB/h (~110x smaller). DROID-scale 350 h with 3 cameras therefore lands in the low-TB range compressed but would be ~100 TB raw. Video codecs trade decode CPU and random-access cost (keyframe interval g) against size; AV1 (libsvtav1) is LeRobot's default because it gave the best training throughput/size trade-off, with h264 as a fallback.
- **Metadata that must travel with the data**: fps, feature schema, normalisation stats, task strings, episode offsets, calibration, operator id, device firmware, timestamps in a named clock.

### 3.11 Synchronisation and time-stamping

- Every sample should carry the sensor's own timestamp in a known clock, plus the receive time. Hardware-triggered global-shutter cameras stamp at trigger + exposure/2; rolling-shutter cameras at mid-exposure; multi-host rigs run PTP (IEEE 1588) against a grandmaster.
- **Alignment rule (UMI)**: align every stream to the *highest-latency* stream (usually the camera) and send actions ahead by the measured execution latency; measure camera latency by filming a screen showing QR-encoded timestamps (`ℓ_cam = t_receive − t_display − t_refresh`), robot latency by cross-correlating sinusoidal commands and measured positions.
- **Why it matters numerically**: if the state paired with an action is stale by δ, the label error is ≈ `ṡ·δ`; at 50 Hz a 20 ms skew is a full step, i.e., the policy learns to act on the previous state. LeRobot's `tolerance_s = 1e-4` check rejects frames whose timestamps do not sit on the fps grid; UMI's bimanual soft-sync tolerates ≤ 1/60 s; Humanoid Everyday reports sub-ms timestamping at 30 Hz.
- hw3 has none of this because MuJoCo is deterministic and single-clock (fixed `dt = 1/control_hz`, `substeps = round(dt_ctrl/sim_dt)`); the first thing a real-robot version adds is a per-frame timestamp array.

### 3.12 Multi-camera calibration

Intrinsics `K` (focal, principal point, distortion) per camera; extrinsics by hand–eye calibration (`AX = XB` for wrist cameras, board-based PnP for static cameras); DROID stores calibration for 1,417 viewpoints and deliberately re-positions and re-calibrates cameras during collection to create viewpoint diversity. For policies that consume raw pixels calibration is optional at train time but mandatory for any 3D augmentation, point-cloud policies, sim replay (real-to-sim) and evaluation reproducibility.

### 3.13 Throughput economics

`cost per usable episode = (wage + amortised station + QA overhead) / (episodes_per_hour x (1 − rejection_rate))`. With $40/h all-in, 30 usable episodes/h → ~$1.33/episode, so 50k episodes ≈ $67k labour (dexset figure) **[industry estimate]**; with 4 usable bimanual episodes/h the same wage gives $10/episode. Interventions (RaC/DAgger) cost ~one operator per deployed robot but only record the corrected seconds, so their cost per *informative* step is far lower.

### 3.14 Mapping the ETH hw3 pipeline to industrial practice

| Stage | hw3 (SO-101 in MuJoCo) | Industrial counterpart |
|---|---|---|
| Input device | keyboard keymap driving a mocap EE target; `record`/`end_episode`/`reset`/`escape` keys | leader arm (SO-101 leader, GELLO, ALOHA), VR headset, UMI; same start/stop/discard semantics in a GUI |
| Loop timing | fixed 50 Hz (10 Hz multi-cube), `time.sleep` to hold `dt`, deterministic sim | 15–50 Hz control, per-frame timestamps from each sensor, latency measured and matched |
| Observations | privileged state only: joints (6), EE pos+quat (7), cube (7), gripper (1), obstacle (3), goal | multi-camera video (AV1/H.264), proprioception, force/torque, tactile; privileged state only in sim |
| Writer | `ZarrEpisodeWriter`: `data/*` arrays + `meta/episode_ends`, chunk 12 rows, Blosc zstd-3 bit-shuffle, buffered flush every 12 steps | Diffusion-Policy zarr replay buffer (same layout), LeRobot v3 parquet + MP4 shards, or MCAP at the edge with offline conversion |
| Retake | `discard_episode()` resizes arrays back to last episode end | keep the episode, flag `success=False`, store reason; use for verifiers/offline RL |
| Actions | `compute_actions.py`: `a_t = s_{t+1} − s_t` (xyz, xyz+euler, or 5 joints), gripper from ctrl command; drop last step | delta or absolute joint/EE targets from the leader/VR command stream; canonical action spec per embodiment (OXE), relative trajectories (UMI) |
| Dataset | `SO100ChunkDataset` sliding window of H actions, mean/std `Normalizer` | `delta_timestamps` windows in LeRobot, chunk H=50–100, per-feature `stats.json` |
| Coverage growth | DAgger takeover in `dagger_eval.py` (records only human steps + grace period) | RaC recovery+correction, verifier-curated rollouts, fleet interventions |
| Labels | task implied by dataset folder; one-hot goal for multi-cube | task strings (`tasks.jsonl`), hindsight VLM labels, subtask segmentation, operator/scene ids |
| Evaluation | `eval.py` success threshold, 100 episodes, 800-step cap | sim + real A/B evaluation, leaderboards, cloud eval platforms |

---

## 4) Numbers worth remembering

| Item | Number | Source |
|---|---|---|
| ALOHA station cost / cameras / rate | <$20k; 4x 480x640 webcams; 50 Hz | 2304.13705 |
| ALOHA demos and time | 50 demos/task = 10–20 min data, 30–60 min wall clock; episodes 8–14 s | 2304.13705 |
| ACT chunking effect | 1% (k=1) → 44% (k=100) | 2304.13705 |
| Mobile ALOHA cost / base / co-train set | $32k; AgileX Tracer $7k; 825 static demos over 12 tasks; Call Elevator 0% → 95% | 2401.02117 |
| GELLO | <$300; ~30 min build; α=0.5 for UR5; faster than VR and spacemouse (12 users, 5 tasks) | gello_site |
| UMI hardware | GoPro Hero 9 + 155° fisheye; gripper 780 g; $73 BOM + $298 camera kit | 2402.10329 |
| UMI tracking accuracy | ATE 6.1 mm / 3.5°; inter-gripper 10.1 mm / 0.8° | 2402.10329 |
| UMI throughput | 1,400 episodes / 30 locations / 12 person-hours (~117/h); 3x spacemouse; bimanual soft-sync ≤ 1/60 s | 2402.10329 |
| DROID | 76k successes (+~16k failures), 350 h, 564 scenes, 86 verbs, 50 collectors, 18 platforms, 15 Hz, 1,417 viewpoints; +22%/+17% | 2403.12945 |
| OXE | 1M+ trajectories, 22 embodiments, 60 datasets, 527 skills, 160,266 tasks; RT-1-X +50%, RT-2-X ~3x | 2310.08864 |
| π0 | ~10,000 h, 903M steps, 7 configs, 68 tasks, 9.1% open data, weights n^0.43, 50 Hz, H=50, post-train 5–100+ h/task | 2410.24164 |
| π0.5 | ~400 h mobile manipulation; ~100 environments ≈ in-domain baseline | pi.website/blog/pi05 |
| Helix | ~500 h teleop (<5% of prior VLA sets); S1 200 Hz/80M/35 DoF; S2 7–9 Hz/7B | figure.ai/news/helix |
| Tesla operator pay | $25.25–$48/h; 7+ h walking/day; 30 lb loads; 50+ hires (2024) | heise |
| Ego4D / Ego-Exo4D | 3,670 h, 931 wearers, 74 locations / 1,286 h, 740 participants, 13 cities | 2110.07058, Meta blog |
| Aria hand tracking | 21 landmarks/hand, 6-DoF wrist, 30 Hz | projectaria docs |
| EgoDex | 829 h, 90M frames, 338k demos, 194 tasks, 1080p/30 Hz | Apple ML |
| EgoMimic | 1 h hand + 2 h robot > 3 h robot; +34–228% | egomimic.github.io |
| Humanoid Everyday | 10.3k trajectories, >3M frames, 260 tasks, 30 Hz sub-ms sync | 2510.08807 |
| robomimic | PH 200 (1 operator) vs MH 300 (6 operators, 3 skill tiers) | robomimic study |
| DQAF QA | 85.7% failure recall; 93.3% vs 66.7% success with feedback; 43 s/episode (20 s overlapped); human 15 s | 2605.26349 |
| Operator throughput (industry) | 20–40/h simple, 10–20/h multi-step, 2–4/h hard bimanual; 10–30% rejection; 45-min sessions | dexset, claru, evsint [estimate] |
| Cost example (industry) | $40/h x 30 usable/h → 50k episodes ≈ $67k | dexset [estimate] |
| LeRobot v3 | parquet + MP4 shards, `finalize()`, streaming; L2D-v3 10k episodes ≈ 500 GB; `tolerance_s=1e-4`; default AV1 (libsvtav1), yuv420p | HF docs |
| Raw video rate | 640x480x3 @ 30 Hz = 27.6 MB/s ≈ 100 GB/h per camera; ~0.9 GB/h at 2 Mbit/s | arithmetic |
| MCAP | default rosbag2 storage since ROS 2 Iron (2023); append-only, indexed, multi-schema | mcap.dev, foxglove |
| hw3 writer | 50 Hz, zarr v3, chunk 12 rows, Blosc zstd-3 shuffle=2, 15–20 demos → ~70% SR, ≤25 DAgger episodes suggested | hw3 code/README |

---

## 5) Interview questions with answer hints

1. **Design a teleop data-collection system for a new 7-DoF arm doing precision assembly. Which input device and why?** Hint: leader arm (GELLO-class, <$300, joint-space, no IK, fast) for the bulk; VR for morphology-agnostic/bimanual mobile cases; spacemouse is the wrong tool for rotation-heavy contact tasks (studies show lower success/speed). Record commands *and* states, force/torque, all camera timestamps; measure latency before day one.
2. **What throughput and cost should we plan for?** Hint: trained operators 25–40 usable episodes/h on tabletop tasks, 2–4/h for hard bimanual; 10–30% QA rejection; cost/episode = (wage + station + QA)/(rate x (1−rejection)); ALOHA-class station ~$20k; UMI ~117 episodes/person-hour in the wild.
3. **Why did ACT chunk 100 actions at 50 Hz, and how does that constrain data collection?** Hint: compounding error (1% → 44%); temporal ensembling `w_i = exp(−m i)`; episodes must not be cut before the last full chunk (hw3's `build_valid_indices`, DAgger grace period).
4. **Explain hw3's `a_t = s_{t+1} − s_t` and why the gripper is handled differently.** Hint: deltas centre the distribution and remove absolute-position dependence; rotation delta via `q_{t+1} ⊗ q_t^*`; gripper state saturates on contact so the command carries the squeeze intent — general rule: log commands.
5. **What is UMI's trick for deploying data collected without a robot?** Hint: relative SE(3) trajectory actions, latency matching to the slowest stream, actions sent ahead by execution latency, fisheye + mirrors for implicit stereo, kinematic-feasibility filtering; limits: texture-dependent SLAM, gripper mass.
6. **How would you decide between robot teleop hours and egocentric human hours?** Hint: EgoMimic (1 h human + 2 h robot > 3 h robot), EgoDex 829 h; human data buys scenes/objects/priors, robot data buys embodiment/contact fidelity; bridge with masking, wrist-relative frames, matched camera placement; measure marginal value per hour with ablations.
7. **Which per-episode quality metrics would you compute automatically?** Hint: action-limit saturation, LDLJ smoothness, gripper chatter/s, stalling fraction, path-length ratio vs expert, success/duration; thresholds calibrated from expert percentiles per task; feedback loop to operators (DQAF: 66.7% → 93.3%).
8. **Should failed episodes be deleted?** Hint: no — flag and keep (DROID kept ~16k); uses: verifiers, reward models, offline RL, recovery data; only success-filter for plain BC.
9. **How do idle segments hurt and how do you filter them?** Hint: MSE mode-averaging to zero action; `||a_t|| < ε` for k steps; keep run edges; hw3 README warning.
10. **Design the language annotation pipeline for 500 h of teleop.** Hint: Helix hindsight prompt on segmented clips; DROID crowd instructions (up to 3/episode); Gemini-class VLM hierarchical subtask segmentation with proprioception; enforce a verb vocabulary; sample-audit 5%.
11. **What are the failure modes of using autonomous rollouts as training data?** Hint: distribution narrowing/self-imitation, verifier false positives, silent drift of the policy's style; fixes: human gate (DAgger/RaC), verifier precision budget, mixing ratios, hold-out eval per iteration.
12. **Describe RaC and why it beats naive DAgger for long-horizon tasks.** Hint: pair recovery (rewind to in-distribution state) with correction (finish sub-task) then terminate; balanced skill mixture; breaks IL plateaus.
13. **MCAP vs zarr vs LeRobot v3 vs RLDS — where does each live?** Hint: MCAP at the edge (append-only, crash-safe, multi-schema, indexed); zarr/HDF5/LeRobot/RLDS for training (random access, chunked, compressed); LeRobot v3 solved the one-file-per-episode filesystem problem with parquet/MP4 shards + relational episode metadata + Hub streaming.
14. **Estimate storage for 1,000 h with 3 cameras.** Hint: 100 GB/h/camera raw at 640x480/30 Hz → 300 TB raw; ~1 GB/h/camera at 2 Mbit/s → ~3 TB; choose codec (AV1 default in LeRobot) and keyframe interval against decode cost for random access.
15. **How do you timestamp and synchronise a multi-camera rig with a robot on another host?** Hint: hardware trigger, timestamp at trigger + exposure/2 (mid-exposure), PTP grandmaster, log sensor and receive times, align to the highest-latency stream, tolerance checks (LeRobot 1e-4 s), quantify skew as `ṡ·δ` label error.
16. **How would you measure and compensate teleop latency?** Hint: QR-code screen test for camera latency, sinusoid cross-correlation for robot latency, half-RTT for proprioception; shift actions ahead at inference; report ms numbers in the dataset card.
17. **What metadata must accompany every episode?** Hint: task string + id, success, operator id, scene id, calibration id, hardware/firmware versions, fps, clock source, retake reason, control mode, normalisation stats in `stats.json`.
18. **Why did DROID force random task sampling and periodic scene augmentations?** Hint: prevents collectors drifting to easy tasks; viewpoint/lighting/scene diversity (1,417 viewpoints); diverse-scene subset beat a 20-scene subset at equal size; +22%/+17% co-training gains.
19. **What is the lesson of robomimic PH vs MH?** Hint: operator proficiency and mixture change which algorithms work; history-aware BC-RNN better on human data; offline RL brittle to mixed-quality human data; qualify operators and track per-operator stats.
20. **Explain π0's mixture weighting n^0.43 and why you would not train on the raw counts.** Hint: over-represented task–robot pairs dominate; sub-linear weighting keeps long-tail tasks; also OXE only 9.1% of mixture; post-training needs 5–100+ h per task.
21. **How does Figure's ~500 h compare to π0's ~10,000 h and what does it imply?** Hint: quality/consistency + hindsight labels vs breadth; single embodiment vs 7 configs + OXE; choose by target generality; label every claim's evaluation regime.
22. **How would you retarget human hand data to a 3-finger industrial gripper?** Hint: MANO/HaMeR or Aria 21-landmark tracking; wrist-relative fingertip targets; optimisation `argmin Σ||f_i(q) − αx_i||² + λ||q − q_prev||²`; map pinch aperture to gripper width; validate with human-vs-robot replay in sim.
23. **What is different about collecting for a mobile manipulator or humanoid?** Hint: Mobile ALOHA waist-tethered base, whole-body teleop, Open-TeleVision head-following stereo; co-training with static data (Call Elevator 0% → 95%); sync of base odometry with arm/camera clocks.
24. **Map the ETH hw3 pipeline to what you would build in production.** Hint: Section 3.14 table — same zarr layout as Diffusion Policy, same delta actions, same retake semantics; add sensors, per-frame timestamps, video encoding, labels, calibration, QA, versioning.
25. **A model regression appeared after a new operator joined. How do you debug it through the data pipeline?** Hint: per-operator quality metrics (jerk, chatter, stall, duration), success rates, action distribution drift (KL vs previous batch), retake rate; ablate the operator's episodes; feedback/qualification.
26. **How do you decide what to collect next?** Hint: failure-mode clustering from evals, coverage gaps by task/scene/object, marginal-gain experiments (hours vs success), value estimates from influence/coreset methods; DROID's finding that scene diversity beats volume.
27. **Hand-held (UMI) vs leader-arm data for an assembly line with force-sensitive insertion — which and why?** Hint: UMI lacks force feedback and robot dynamics; leader arms give command/state pairs with real contact; hybrid: UMI for reach/approach diversity, leader arm for contact phase; kinematic-feasibility filtering.
28. **What does LeRobot's `finalize()` do and why does it matter?** Hint: flushes buffered episode metadata and closes parquet writers (footers); without it shards are corrupt — analogous to hw3's `flush()` on exit; design writers to be crash-safe (MCAP) or checkpointed.

---

## 6) Sources list

Primary papers / project pages
- ALOHA / ACT: https://arxiv.org/abs/2304.13705 ; https://arxiv.org/html/2304.13705
- Mobile ALOHA: https://arxiv.org/abs/2401.02117 ; https://mobile-aloha.github.io/
- ALOHA 2: https://arxiv.org/abs/2405.02292
- GELLO: https://wuphilipp.github.io/gello_site/ ; https://arxiv.org/abs/2309.13037 ; secondary summary https://www.emergentmind.com/topics/gello-controller
- UMI: https://arxiv.org/abs/2402.10329 ; https://arxiv.org/html/2402.10329v3
- Fast-UMI / FastUMI-100K: https://arxiv.org/pdf/2510.08022
- DexCap: https://dex-cap.github.io/ ; https://arxiv.org/abs/2403.07788
- Open-TeleVision: https://arxiv.org/pdf/2407.01512
- AnyTeleop: https://arxiv.org/abs/2307.04577
- OPEN TEACH: https://open-teach.github.io/ ; BEAVR: https://arxiv.org/html/2508.09606v1 ; vr-teleop-kit: https://github.com/Dream-Machines-Robotics/vr-teleop-kit
- Device studies: https://arxiv.org/html/2601.13042 ; https://arxiv.org/html/2603.00020
- DROID: https://arxiv.org/abs/2403.12945 ; https://arxiv.org/html/2403.12945v2 ; https://droid-dataset.github.io/
- Open X-Embodiment: https://arxiv.org/abs/2310.08864 ; https://arxiv.org/html/2310.08864v9
- π0: https://arxiv.org/abs/2410.24164 ; https://arxiv.org/html/2410.24164v4
- π0.5: https://www.pi.website/blog/pi05 ; https://arxiv.org/pdf/2504.16054
- Figure Helix: https://www.figure.ai/news/helix
- Ego4D: https://arxiv.org/abs/2110.07058 ; https://ego4d-data.org/
- Ego-Exo4D: https://ai.meta.com/blog/ego-exo4d-video-learning-perception/
- Project Aria MPS hand tracking: https://facebookresearch.github.io/projectaria_tools/docs/data_formats/mps/hand_tracking
- EgoDex: https://machinelearning.apple.com/research/egodex-learning-dexterous-manipulation ; https://arxiv.org/abs/2505.11709 ; https://github.com/apple/ml-egodex
- EgoMimic: https://egomimic.github.io/ ; https://arxiv.org/abs/2410.24221
- HaMeR: https://arxiv.org/abs/2312.05251
- Humanoid Everyday: https://arxiv.org/pdf/2510.08807 ; https://humanoideveryday.github.io/
- robomimic: https://robomimic.github.io/study/ ; https://arxiv.org/abs/2108.03298
- DQAF (closing the loop in teleoperation): https://arxiv.org/html/2605.26349v1
- RaC: https://rac-scaling-robot.github.io/ ; https://arxiv.org/pdf/2509.07953
- ReGuide: https://arxiv.org/pdf/2606.28939 ; verifier-curated rollouts: https://arxiv.org/pdf/2606.18247
- VLM annotation: https://arxiv.org/html/2509.22195v1 ; https://arxiv.org/html/2606.10918v1 ; https://arxiv.org/html/2512.20876
- Sync/calibration datasets: https://arxiv.org/html/2607.15889 ; https://arxiv.org/pdf/2602.18164

Formats and tooling
- LeRobotDataset v3 docs: https://huggingface.co/docs/lerobot/en/lerobot-dataset-v3 ; blog: https://huggingface.co/blog/lerobot-datasets-v3 ; porting: https://huggingface.co/docs/lerobot/en/porting_datasets_v3
- LeRobot video encoding: https://huggingface.co/docs/lerobot/en/streaming_video_encoding ; https://github.com/huggingface/lerobot/issues/367
- MCAP: https://mcap.dev/guides ; https://foxglove.dev/blog/introducing-the-mcap-file-format ; evaluation: https://mcap.dev/files/evaluation.pdf
- Format comparison: https://www.trossenrobotics.com/post/robotics-dataset-formats-comparison ; forge converter: https://github.com/arpitg1304/forge
- Trossen teleop guide: https://www.trossenrobotics.com/post/robot-teleoperation-physical-ai-data-collection

Industry / press (secondary; numbers labelled as estimates)
- Tesla operators: https://www.heise.de/en/news/Tesla-hires-over-50-people-for-Optimus-training-in-motion-capture-suits-9841052.html ; https://interestingengineering.com/culture/tesla-paying-to-train-optimus-robot ; 2025 shift: https://www.eweek.com/news/tesla-optimus-robot-training/
- Throughput/cost benchmarks: https://dexset.ai/blogs/teleoperation-data-collection-robot-learning-complete-2026/ ; https://claru.ai/training-data/teleoperation ; https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/ ; https://www.dataxpower.com/blog/humanoid-robot-data-collection-cost
- Helix press: https://www.therobotreport.com/figure-humanoid-robots-demonstrate-helix-model-household-chores/

Local sources
- hw3 code: `hw3_imitation_learning/scripts/record_teleop_demos.py`, `scripts/compute_actions.py`, `scripts/dagger_eval.py`, `hw3/teleop_utils.py` (`ZarrEpisodeWriter`), `hw3/dataset.py` (`SO100ChunkDataset`, `build_valid_indices`, `Normalizer`), `README.md`.

---

## 7) Uncertainties and things that could not be verified

- **Fleet sizes** at Physical Intelligence, Figure and Tesla are not published in primary sources; do not quote a number. π0's "7 robot configurations" and Helix's "multi-robot, multi-operator" are the only primary statements. **[unverified]**
- **Tesla's 2025 shift** from mocap suits/VR to helmet + backpack camera rigs (five cameras, 30–40 lb packs) comes from press reports citing insiders (Business Insider via eWeek and others), not from Tesla. **[reported]**
- **Operator throughput and $/h figures** (20–40 demos/h, 8–12 → 25–40/h after 2–3 weeks, 45-min sessions, 10–30% rejection, $15–30/h, $67k for 50k episodes) come from data-vendor blogs (dexset, claru, evsint, DataX). Treat as order-of-magnitude industry estimates, not measurements. **[industry estimate]**
- **GELLO success rates 0.92 / 0.72 / 0.63** were taken from a secondary summary (emergentmind); the project page confirms only "consistently faster completion times" vs VR and spacemouse. **[secondary]**
- **DROID "18"**: one summary reads it as 18 robots, another as 18 labs, across 13 institutions; the paper's own phrasing should be checked before quoting. **[ambiguous]**
- **LeRobot default shard sizes** (MB per parquet/MP4 file) and the AV1 CRF/keyframe defaults were not confirmed from the docs fetched; only the codec (`libsvtav1`), pixel format (`yuv420p`) and `tolerance_s = 1e-4` are confirmed. **[unverified]**
- **Ego4D hours**: the arXiv title says "3,000 hours" and the CVPR/journal versions "3,600"; the dataset site and most citations say 3,670 h (931 wearers, 74 locations). Quote 3,670 with the caveat that the paper title rounds down.
- **π0 timestep accounting**: the paper reports 903M timesteps of proprietary data and elsewhere 906M (106M single-arm + 797M dual-arm); the 3M discrepancy is likely rounding/filtering. Quote "~900M timesteps ≈ 10k h".
- **LDLJ sign convention**: the standard definition (Balasubramanian et al.) makes smoother motion → higher LDLJ; the DQAF summary describes "higher = jerkier", so they likely negate it. State the formula and the convention you use.
- **Agile Robots specifics** (their teleop hardware, data formats, fleet, annotation stack) were not researched here and must not be asserted; use only what other research notes support with sources.
- **AnyTeleop, DexCap, Open-TeleVision throughput** (episodes/hour) are not reported in the sources fetched; no numbers should be quoted for them.
