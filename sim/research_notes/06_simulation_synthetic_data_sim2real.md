# Research note 06: Simulation, synthetic data generation and sim-to-real for robot learning

- Purpose: background for the "Data Generation" and "Model Evaluation" parts of the Senior Robotic Learning Engineer interview simulation (synthetic and simulation-based data pipelines, real-to-sim-to-real, procedural task/scene generation, generative models as data, sim-based evaluation).
- Method: 28 web searches + ~32 page fetches (arXiv HTML/abstract pages, project pages, NVIDIA press releases, MuJoCo docs, Stone Tao's Genesis benchmark critique), September 2026. Numbers were cross-checked against the primary paper where possible; anything read only from a secondary source is flagged in section 7.
- Companion note: `lecture_L21_sim2real.md` (CMU 16-831 L21 digest) covers the lecture framing in detail; this note reuses its three-method taxonomy (domain randomization ~ robust control, learning to adapt ~ adaptive control, higher-level policies ~ abstraction) and adds the data-generation and evaluation literature.

---

## 1. Executive summary (10 bullets)

1. **Demo augmentation is the cheapest, most proven synthetic-data lever for imitation learning.** MimicGen turned fewer than 200 human demos into 50K+ demos across 18 tasks by re-targeting object-centric trajectory segments with SE(3) transforms; DexMimicGen extended it to bimanual/dexterous (60 source demos -> 21K, average gains >70 percentage points on 9 tasks, real can-sorting 0% -> 90%). RoboCasa's scaling curve (28.8% with 50 human demos/task -> 47.6% with 3,000 generated demos/task) is the number to quote.
2. **Sim data helps real robots most when co-trained with real data and aligned in task/camera, not when it is photorealistic.** The 2025 co-training recipe reports +38% average real-world success (45.3% -> 81.1%) from adding "task-aware digital cousin" sim data; best mixing ratio is ~99% sim, camera-pose misalignment costs 10-25 points, and photorealism is explicitly found not critical.
3. **Digital cousins beat digital twins for robustness.** ACDC (single RGB image -> interactive scene from BEHAVIOR-1K assets via GPT-4o + GroundedSAM + DepthAnything + DINOv2 matching) reports 90% vs 25% zero-shot sim-to-real on cabinet opening because cousins train the policy on a distribution rather than a point estimate.
4. **Real-to-sim-to-real for robustification is practical at ~15 minutes of scan/GUI work per scene.** RialTo (Polycam scan -> articulated twin in Isaac Sim -> "inverse distillation" of 15 real demos -> PPO with a privileged teacher -> point-cloud student) lifts robustness from 10-40% (BC) to 91%/77%/75% under pose randomization/distractors/disturbances, at ~2 GPU-days per task.
5. **Domain randomization is an approximation of robust control; automatic DR (ADR) is a curriculum on the randomization range.** OpenAI's ADR expands per-parameter bounds when boundary performance exceeds a threshold; entropy of the range distribution is the progress metric; the resulting policy solved a fully scrambled Rubik's cube 20% of the time (60% for half-scrambles) after ~13,000 simulated years, while manually tuned DR achieved 0% on the full scramble.
6. **Sim-based evaluation is credible if you measure ranking consistency, not just success rate.** SimplerEnv (CoRL 2024) introduced MMRV (mean maximum rank violation, lower is better) alongside Pearson r; with "visual matching" (green-screen real background + baked textures + PD system identification) it reaches MMRV 0.056 / r 0.924 on Google-Robot tasks vs 0.143 / 0.778 for heavy visual randomization ("variant aggregation").
7. **Video world models are now a real data source, with known caveats.** DreamGen (WAN 2.1 fine-tuned with LoRA on 2,884 GR1 trajectories) generates "neural trajectories" with pseudo-actions from an IDM: real humanoid success on new behaviors went 0% -> 43.2% (seen environments) and 28.5% (unseen); scaling is log-linear in the number of neural trajectories; cost was 54 hours on 1,500 L40 GPUs for 240K samples. NVIDIA productized it as GR00T-Dreams (N1 -> N1.5 retrained in 36 hours instead of ~3 months of collection).
8. **Simulator throughput claims must be benchmarked in your own contact-rich, rendered scene.** Genesis' 43M FPS headline came from a minimal Franka scene with one action then idling, self-collision off and one substep; a corrected benchmark gave ~0.29M FPS and 3-10x slower than ManiSkill3 on cube picking; with cameras Genesis dropped to ~10x real time vs ~1,000x for Isaac Lab/ManiSkill3. ManiSkill3 reports 30K+ FPS RGBD on an RTX 4090 with 2-3x less GPU memory than Isaac Lab; MJWarp (MuJoCo on NVIDIA Warp) reports up to 152x (locomotion) / 313x (manipulation) over MJX and now backs both MJX and NVIDIA's Newton engine.
9. **Contact-rich manipulation transfers worse than locomotion, and the fix is representation, not just fidelity.** The 2026 Annual Reviews survey recommends depth/keypoints over RGB, velocity over position control, quasi-static regimes, asymmetric actor-critic + distillation, and monitoring the sim-to-real correlation coefficient (SRCC); IndustReal shows RL peg/gear/connector insertion transfers with 80-100% real success when the simulator models contact and the policy uses force-aware control.
10. **Pipeline-level takeaway for the role:** treat simulation as (a) a demo multiplier (MimicGen-style), (b) a robustness amplifier (RialTo/ACDC-style RL or cousin diversity), (c) an evaluation oracle (SimplerEnv-style with MMRV tracking), and (d) a bridge to generative video data; wire each into the same dataset, valuation and evaluation infrastructure so that a decision at the collection stage (e.g. camera pose, object diversity) is measured at the model stage.

---

## 2. Key facts with source URLs

### 2.1 Simulators and GPU-parallel frameworks
- **Isaac Sim 5.0 / Isaac Lab 2.2 (SIGGRAPH, Aug 2025)**: extensions open-sourced on GitHub; NuRec + 3DGUT for 3D Gaussian reconstruction exported to USD; Replicator writer optimized as **Cosmos Transfer** input; MobilityGen; OmniSensor USD schema for RTX sensors; joint-friction actuator model built with Hexagon Robotics and maxon "for simulation-to-real parity"; Isaac Lab 2.2 adds GR00T-Mimic bimanual synthetic motion generation, Fabric integration, and an open policy-evaluation framework with Lightwheel. https://developer.nvidia.com/blog/isaac-sim-and-isaac-lab-are-now-available-for-early-developer-preview/
- **Isaac Lab paper (arXiv 2511.04831, Nov 2025)**: successor to Isaac Gym/Orbit; GPU-parallel physics, photorealistic rendering, actuator models, multi-frequency sensors, data collection, multi-agent envs; "upcoming integration with the differentiable, GPU-accelerated Newton physics engine". https://arxiv.org/abs/2511.04831 ; https://github.com/isaac-sim/IsaacLab (3.0 beta in 2026)
- **Omniverse Replicator** SDG tutorials: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/replicator_tutorials/tutorial_replicator_scene_based_sdg.html
- **MuJoCo MJX / MJWarp / Newton**: MJX = JAX port (autodiff, multi-device); MJWarp = Warp implementation by DeepMind + NVIDIA (single precision, non-deterministic on GPU, no autodiff, batch rendering incl. Gaussian splats, per-world asset randomization); docs recommend MJWarp for >= 2048 worlds, MJX for autodiff, classic C MuJoCo for real-time MPC/teleop; README claims up to 152x (locomotion) / 313x (manipulation) over MJX on an RTX 4090. Newton (NVIDIA + DeepMind + Disney Research) uses MJWarp as a primary solver. https://mujoco.readthedocs.io/en/latest/mjwarp/ ; https://github.com/google-deepmind/mujoco_warp ; https://newton-physics.github.io/newton/
- **ManiSkill3 (ICLR 2025)**: SAPIEN-based, GPU-parallel simulation + rendering; "up to 30,000+ FPS" RGBD + segmentation on an RTX 4090; cartpole with 128 envs uses 4.4 GB vs 14.1 GB for Isaac Lab; heterogeneous simulation (different objects/articulations per env); 12 task domains; ships SIMPLER real2sim envs and reports 0.9284 correlation on Octo/RT-1-X. https://arxiv.org/abs/2410.00425 ; https://github.com/haosulab/ManiSkill
- **Genesis**: headline "43M FPS on an RTX 4090" is for a minimal Franka scene; the corrected benchmark by ManiSkill author Stone Tao gives ~0.29M FPS (150x lower) because the original took one action then idled >90% of the time with self-collisions disabled and 1 physics substep; on cube picking Genesis was 3-10x slower than ManiSkill3; with cameras enabled ~10x real time vs ~1,000x for Isaac Lab/ManiSkill3. https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is ; GitHub issue: https://github.com/Genesis-Embodied-AI/genesis-world/issues/181
- **Habitat 3.0** (Meta): simulator for humanoid avatars + robots; Social Rearrangement and Social Navigation tasks; policies collaborating with unseen humanoids/humans. https://arxiv.org/abs/2310.13724
- **BEHAVIOR-1K / OmniGibson**: 1,000 everyday activities from a human survey, 50 scenes, 9,000+ annotated objects; rigid, deformable and liquid simulation. https://arxiv.org/abs/2403.09227

### 2.2 Demonstration augmentation and large simulated datasets
- **MimicGen (CoRL 2023)**: <200 human demos -> 50K+ demos, 18 tasks (method in 3.7); 10 Panda demos -> 1,000 demos for Sawyer/IIWA/UR5e; 200 generated vs 200 human demos give comparable BC performance on Square D0; real coffee task from 100 generated demos. Limitations: needs object poses, rigid objects, variable generation success rate. https://arxiv.org/abs/2310.17596 ; https://mimicgen.github.io/
- **DexMimicGen (ICRA 2025)**: 60 source demos -> 21K across 9 tasks and 3 embodiments (dual Panda + grippers, dual Panda + dexterous hands, Fourier GR-1); parallel / coordination / sequential subtask types; gains >70 points on average; real can sorting 0% (4 source demos) -> 90% (40 generated) on a GR-1 with Inspire hands. https://arxiv.org/abs/2410.24185 ; https://dexmimicgen.github.io/
- **RoboCasa (RSS 2024)**: 120 kitchen scenes, 2,509 objects / 153 categories (mostly text-to-3D), 100 tasks (25 atomic + 75 LLM-guided composite), 100K+ trajectories (1,250 human + MimicGen-generated); scaling and real co-training numbers in section 4; composite tasks 0-12%. https://arxiv.org/abs/2406.02523 ; https://robocasa.ai/ . **RoboCasa365 (Feb 2026)**: 365 tasks, 2,500+ scenes, 2,200+ hours of demos. https://arxiv.org/abs/2603.04356
- **Sim-and-Real Co-Training (2025)**: 50 real demos/task (Panda) or 20 (GR-1) plus 10K MimicGen / 1K DexMimicGen demos per task from "task-aware digital cousins" built in RoboCasa; +38% average real success; best ratio ~99% sim; camera alignment and sim volume matter, photorealism does not (numbers in section 4). https://arxiv.org/abs/2503.24361
- **NVIDIA GR00T blueprint (GTC, Mar 2025)**: 780,000 synthetic trajectories ("6,500 hours, or nine continuous months, of human demonstration data") generated in 11 hours; combining synthetic + real improved GR00T N1 by 40% vs real only. https://nvidianews.nvidia.com/news/nvidia-isaac-gr00t-n1-open-humanoid-robot-foundation-model-simulation-frameworks

### 2.3 Procedural / generative task and scene generation
- **RoboGen (ICML 2024)**: propose-generate-learn cycle; LLM proposes tasks, populates scenes from asset databases, decomposes into subtasks and picks RL / motion planning / trajectory optimization per subtask; simulation only, no real-robot deployment. https://arxiv.org/abs/2311.01455
- **GenSim (ICLR 2024)**: ~10 seed tasks -> 100+ LLM-written Ravens/CLIPort tasks; goal-directed and exploratory modes; multitask policies pretrained on generated tasks transfer better to unseen long-horizon real tasks (+25% over baselines); pick-and-place only. https://arxiv.org/abs/2310.01361 ; https://gen-sim.github.io/
- **Infinigen Indoors (CVPR 2024)**: Blender procedural indoor assets + constraint DSL and solver for layout; export to Omniverse/Unreal. https://arxiv.org/abs/2406.11824 . **Infinigen-Sim (2025)**: procedural generators for 12 articulated categories with physical properties exported to robotics simulators; used for segmentation, RL generalization and sim-to-real IL. https://arxiv.org/abs/2505.10755
- **URDFormer / Real2Code**: image -> URDF prediction (transformer trained on synthetic image-URDF pairs; single-view, coarse articulation parameters) vs LLM code generation for articulated objects. https://arxiv.org/abs/2405.11656 ; https://arxiv.org/abs/2406.08474

### 2.4 Domain randomization, ADR, system identification
- **Tobin et al. 2017**: object detector trained only on randomized non-realistic renders localizes to ~1.5 cm on the real robot. https://arxiv.org/abs/1703.06907
- **Peng et al. 2018**: dynamics randomization, Fetch arm pushing a puck, policies transfer without real training. https://arxiv.org/abs/1710.06537
- **OpenAI Rubik's cube / ADR (2019)**: 20% full-scramble / 60% half-scramble real success vs 0% for manual DR; ~13,000 simulated years; robust to rubber glove, tied fingers, blanket and pokes without training on them; recurrent policy shows emergent meta-learning. https://arxiv.org/abs/1910.07113 (HTML: https://ar5iv.labs.arxiv.org/html/1910.07113)
- **Learning to walk in minutes (Rudin et al., CoRL 2021)**: thousands of ANYmal instances on one GPU; flat terrain policy in <4 min, uneven terrain in ~20 min. https://proceedings.mlr.press/v164/rudin22a.html
- **RMA (2021)**: base policy + adaptation module regressing a latent from proprioceptive history; secondary sources cite 73.5% success vs 76.2% for the privileged expert and 52.1% without adaptation (verify in paper). https://arxiv.org/abs/2107.04034
- **Reality gap survey (Annual Reviews 2026, arXiv 2510.20808)**: taxonomy of gap sources (dynamics, perception/sensing, actuation/control, system design), "reduce the gap" vs "overcome the gap" solutions, SRCC / offline replay error metrics, practitioner recipe and pitfalls. https://arxiv.org/abs/2510.20808

### 2.5 Real-to-sim (digital twins, cousins, Gaussian splatting)
- **RialTo (2024)**: Isaac Sim twin from Polycam/ARCode/NeRFStudio scans; GUI for separating objects and adding joints (~14 min 40 s active work in the user study); 15 real demos/task; inverse distillation; PPO privileged teacher -> point-cloud student; 8 tasks (dish rack, book shelf, mug shelf, drawer, cabinet, toaster, cup-to-trash, sink-to-rack); BC 0-40% vs RialTo 75-91% under perturbations; ~2 GPU-days per task; rigid/articulated, quasi-static only. https://arxiv.org/abs/2403.03949 ; https://real-to-sim-to-real.github.io/RialTo/
- **ACDC (CoRL 2024)**: see summary; 10,000 programmatic sim demos; cousin policies degrade gracefully with DINOv2 distance to the real cabinet while twin policies collapse. https://arxiv.org/abs/2410.07408 ; https://digital-cousins.github.io/
- **SplatSim (2024)**: Gaussian splats as rendering primitive on top of a physics sim; zero-shot real success 86.25% average vs 97.5% for policies trained on real data. https://arxiv.org/abs/2409.10161 ; related: RL-GSBridge https://arxiv.org/abs/2409.20291 ; soft-body real-to-sim evaluation with splats https://arxiv.org/abs/2511.04665

### 2.6 Sim-based evaluation
- **SimplerEnv / SIMPLER (CoRL 2024)**: >1,500 paired sim/real evaluations on Google Robot + WidowX/Bridge with RT-1 (three checkpoints), RT-1-X, RT-2-X, Octo-Base/Small; visual matching (green-screen real background, texture baking, averaged arm colors) plus PD system identification (simulated annealing, 3 rounds) against real trajectories; per-task MMRV/Pearson: pick coke can 0.031/0.976, move near 0.111/0.855, open/close drawer 0.027/0.942; correctly predicted that Octo-Base is more texture-sensitive than RT-1-X; limitations: rigid objects, fixed cameras, no shadows, manual asset curation. https://arxiv.org/abs/2405.05941 ; https://simpler-env.github.io/ ; https://github.com/simpler-env/SimplerEnv
- Related 2025 real-to-sim evaluation: REALM benchmark https://arxiv.org/abs/2512.19562 ; AutoEval (autonomous real-world evaluation) https://arxiv.org/abs/2503.24278

### 2.7 Generative world/video models as data
- **Cosmos WFM platform (Jan 2025)**: curation pipeline, tokenizers, diffusion WFMs (7B, 14B), autoregressive WFMs (4B, 12B), guardrails; 20M hours of video -> 100M clips; open weights. https://arxiv.org/abs/2501.03575 . **Cosmos Predict / Transfer / Reason (Mar 2025)**: Transfer maps segmentation/depth/lidar/pose/edge conditioning to photoreal video (sim-to-photoreal SDG); adopters listed include 1X, Agility, Figure, Skild AI, Waabi. https://nvidianews.nvidia.com/news/nvidia-announces-major-release-of-cosmos-world-foundation-models-and-physical-ai-data-tools
- **DreamGen / GR00T-Dreams (May 2025)**: 22 new verbs in 10 new environments from single-task, single-environment teleop data; DreamGen Bench instruction-following / physics alignment 77.1% / 55.3% (RoboCasa) and 72.3% / 64.9% (GR1) for fine-tuned WAN 2.1. https://arxiv.org/abs/2505.12705 ; https://research.nvidia.com/labs/gear/dreamgen ; https://github.com/nvidia/gr00t-dreams ; N1 -> N1.5 in 36 h: https://www.therobotreport.com/nvidia-cloud-robot-computing-platforms-physical-ai-humanoid-development/
- **UniSim (ICLR 2024)**: action/text-conditioned video diffusion trained on internet video + robotics + navigation data; VLM planner and low-level policy trained purely in the learned simulator transfer zero-shot to a real robot; limitations: hallucination and compute. https://arxiv.org/abs/2310.06114
- **RoboDreamer**: compositional video world model factorized by language primitives for unseen object/action combinations. https://arxiv.org/abs/2404.12377 (verify ID). **Genie 3 (Aug 2025)**: real-time interactive worlds at 24 fps, 720p, consistency over minutes; SIMA 2 trained inside Genie worlds (Nov 2025). https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/

### 2.8 Visual data augmentation with generative models
- **ROSIE (2023)**: OWL-ViT open-vocabulary masks + Imagen Editor inpainting of new objects/backgrounds/distractors into RT-1 episodes, actions unchanged; policies solve unseen tasks and are more robust to distractors. https://arxiv.org/abs/2302.11550
- **GenAug (2023)**: RGBD augmentation (distractors, textures, object classes, table/background) preserving depth so labels stay valid; 10 demos; +40% generalization; Fetch drawer closing 60% vs 1% on 100 unseen backgrounds. https://arxiv.org/abs/2302.06671 ; https://genaug.github.io/
- **CACTI (2022)**: 4-stage collect / augment / represent / imitate framework; one policy for 10 real kitchen tasks; 18 sim tasks x 100 layouts. https://arxiv.org/abs/2212.05711

### 2.9 Contact-rich assembly sim-to-real (most relevant to precision assembly)
- **IndustReal (RSS 2023)**: RL in Isaac Gym with simulation-aware policy updates, signed-distance-field rewards and sampling-based curricula; end-to-end detect-grasp-transport-insert on real hardware without adaptation (numbers in section 4). https://arxiv.org/abs/2305.17110 ; AutoMate/IndustReal in Isaac Lab: https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/
- **TRANSIC (CoRL 2024)**: sim policy + human online correction -> residual policy; FurnitureBench square table split into Stabilize / Reach-and-Grasp / Insert / Screw. https://arxiv.org/abs/2405.10315
- **Direction Matters (2026)**: force direction as a dynamics-invariant feature because simulated force magnitudes are unreliable. https://arxiv.org/abs/2602.14174

---

## 3. Concepts explained

### 3.1 The reality gap, formally
Write the real and simulated MDPs as `M_real = (S, A, P_real, O_real, r)` and `M_sim(e) = (S, A, P_sim(.|e), O_sim(.|e), r)` with `e` the simulator parameters (mass, friction, gains, delays, textures, lighting). Following the L21 deck: **parametric mismatch** means `P_sim(.|e*) ~ P_real` for some `e*` you do not know; **non-parametric mismatch** means no `e` makes them equal (unmodeled aerodynamics, cable drag, deformables, backlash). The 2026 survey defines a dynamics gap `G_dyn = E[ D(P_real(.|s,a) || P_sim(.|s,a)) ]`, a perception gap `G_perc` over observation models, and the **performance gap** `G_perf = | J_sim(pi) - J_real(pi) |`. Practically you want low `G_perf` and, for evaluation, high correlation of `J_sim` and `J_real` across policies.

### 3.2 Domain randomization (DR) as robust control
Randomize `e ~ p(e)` and train a single policy without access to `e`:
```
theta* = argmax_theta  E_{e ~ p(e)}  E_{tau ~ p(tau | theta, e)} [ sum_t gamma^t r_t ]
```
This optimizes the *expected* return over `p(e)` (classical robust control is worst case, `max_theta min_e J`), hence "an approximation of robust control". Rules of thumb from the ABS/H2O tables in L21: friction U(0.2-0.4, 1.1), link mass x U(0.7, 1.3), P/D gains x U(0.75, 1.25), control delay U(20, 60) ms, torque noise, pushes every few seconds; per-episode sampling for physical parameters, per-step for observation noise. Cost: the wider `p(e)`, the more conservative the policy (CAJun cites "little domain randomization" as an advantage of hierarchical control).

**DR vs data augmentation** (L21 slide 26): augmentation perturbs a fixed labeled dataset `(o, y) -> (T(o), y)` and regularizes a supervised model; DR perturbs the *generating process* (the MDP), so rewards and trajectories change with `e`. ROSIE/GenAug/CACTI are augmentation (actions unchanged, physics unchanged); MimicGen is neither: it *re-executes* transformed trajectories in the simulator and filters by success, so physics is respected.

### 3.3 Automatic domain randomization (ADR)
ADR (OpenAI 2019) maintains a factorized uniform distribution with per-parameter bounds `phi_i^L <= lambda_i <= phi_i^H`, `i = 1..d`. Training loop:
1. With probability `p_b`, pick a dimension `i` and clamp `lambda_i` to one boundary (`phi_i^L` or `phi_i^H`); otherwise sample all `lambda ~ U(phi^L, phi^H)`.
2. Store the episode's performance in the buffer `D_i^{L or H}`.
3. When a buffer reaches size `m`, compute mean performance `p_bar`: if `p_bar >= t_H`, push that boundary outward by `Delta` (harder); if `p_bar <= t_L`, pull it inward by `Delta`.
4. Track difficulty by the **ADR entropy** `H(phi) = (1/d) * sum_i log(phi_i^H - phi_i^L)` in nats per dimension.
Randomized groups: simulator physics (friction, gravity, mass, damping), custom physics (actuator latency, backlash), observation noise (correlated and uncorrelated), vision (lighting, materials, camera pose). Why it beat manual DR: the range only grows where the policy can already cope, so training never stalls on an impossible distribution, and the final range is far wider than a human would dare to set (manual DR: 0% real full-scramble success vs 20% for ADR). Emergent meta-learning: the LSTM hidden state adapts online, so the policy identifies the current `e` implicitly, which is the "learning to adapt" idea below without an explicit encoder.

### 3.4 Learning to adapt (adaptive control) and privileged teacher-student
Train `pi(x, e)` in sim with the true `e`, then a student `pi_s(x, H_t)` that infers `e` (or a latent `z`) from history `H_t = (o_{t-N}, a_{t-N}, ..., o_{t-1}, a_{t-1})` by imitation. RMA regresses the latent (`z_hat = phi(H_t)`, base policy frozen); Lee et al. 2020 use a TCN over proprioceptive history; DATT estimates a disturbance `d_hat` with L1 adaptive control. RialTo uses the same pattern for manipulation: PPO on a privileged state teacher, distilled into a point-cloud student. Both DR and adaptation can be combined ("robust adaptive control").

### 3.5 Learning higher-level policies
When low-level dynamics are the mismatched part, let RL output set-points or residuals for a model-based controller (`pi_m(x, pi_RL(x))`). CAJun: centroidal RL + QP-based MPC for ground reaction forces, 20 min training, little DR. In assembly the analogue is RL/IL over an impedance or admittance controller: the policy commands a target pose and stiffness, the controller closes the force loop at 1 kHz, so contact stiffness mismatch is absorbed by the controller rather than the network.

### 3.6 System identification
Minimize the discrepancy between simulated and real rollouts of the *same* action sequence: `e* = argmin_e sum_t || x_real_t - x_sim_t(e) ||^2` (offline replay error). SimplerEnv does this for the arm controller only: it optimizes PD stiffness/damping with `L_sysid = L_transl + L_rot` on demonstration trajectories via simulated annealing (3 rounds). Isaac Sim 5.0 adds a joint-friction actuator model developed with Hexagon/maxon. Sampling-based system ID with active exploration is the 2025 locomotion variant. Pitfall: identifying the *mean* parameter is not enough; identify the *range* and then randomize within it ("DR over estimated parameter distributions").

### 3.7 Demo augmentation with MimicGen (SE(3) retargeting)
Given a source demo `tau = (tau_1, ..., tau_K)` split into object-centric subtasks, each segment's end-effector poses are expressed relative to the relevant object pose `T_obj^src`. In a new scene with object pose `T_obj^new`, the segment is transformed by `T_obj^new (T_obj^src)^{-1}` (a rigid SE(3) transform), a short interpolation connects the current end-effector pose to the transformed segment start, the controller executes it in sim, and the episode is kept only if the task succeeds. Consequences: object poses must be known (sim or perception), rigid objects only, generation success rate becomes a data-quality knob, and the generated distribution is exactly as diverse as the *initial-state distribution you sample*, which is why RoboCasa/co-training emphasize object and scene diversity. DexMimicGen adds two-arm coordination by applying the same transform to both arms and synchronizing execution in coordination subtasks.

### 3.8 Digital twins vs digital cousins
A twin reproduces one real scene (RialTo: scan + GUI). A cousin preserves geometric and semantic affordances but not the exact instance (ACDC: caption with GPT-4o, segment with GroundedSAM-v2, lift to point clouds with Depth-Anything-v2, match BEHAVIOR-1K assets by CLIP category then DINOv2 similarity, place at centroids, rescale, de-penetrate). Cousins won 90% vs 25% because the policy is trained on a *neighbourhood* of the real scene, i.e. DR in asset space. Twins still matter for evaluation (SimplerEnv) and for RL robustification (RialTo).

### 3.9 Gaussian splatting for real-to-sim rendering
3DGS represents a scene as anisotropic Gaussians with opacity and spherical-harmonic color, rasterized in real time. SplatSim attaches robot-link and object splats to the physics simulator's poses so RGB renders are photoreal while contacts come from the physics engine; 86.25% zero-shot real success vs 97.5% real-trained. Isaac Sim 5.0 (NuRec/3DGUT) and MJWarp's batch renderer both support splat rendering, which makes "scan the cell once, train RGB policies at scale" feasible. Limits: static lighting baked into splats, no shadows from new objects, deformables need extra machinery (2511.04665 handles soft bodies).

### 3.10 Sim-based evaluation metrics (SimplerEnv)
Let `R_i` be real success of policy `i` and `R_{S,i}` its simulated success. A rank violation is a pair whose ordering flips, weighted by the real-world margin:
```
RankViolation(i, j) = |R_i - R_j| * 1[ (R_{S,i} < R_{S,j}) != (R_i < R_j) ]
MMRV(R, R_S)       = (1/N) * sum_{i=1..N} max_{1<=j<=N} RankViolation(i, j)
```
MMRV in [0, 1], lower is better, and it is invariant to a constant sim-real offset (sim can be uniformly harder) while penalizing wrong *decisions*. Pearson `r` measures linear fit but is scale-blind and can be dominated by two extreme policies; report both. SimplerEnv's numbers: visual matching MMRV 0.056 / r 0.924 vs variant aggregation 0.143 / 0.778 (Google Robot average). Design lesson: to *evaluate*, match the real scene as closely as possible; to *train*, randomize. The survey calls the Pearson version SRCC and warns that high sim performance with low SRCC is the dangerous regime.

### 3.11 Video world models as data (DreamGen)
Pipeline: (1) LoRA-fine-tune a video model (WAN 2.1 14B, rank 4) on the target robot's videos; (2) prompt with an initial frame + language to synthesize videos of new tasks/environments; (3) label pseudo-actions with an inverse dynamics model `a_t = IDM(o_t, o_{t+1})` or a latent action model (LAPA); (4) train the visuomotor policy on the neural trajectories (optionally mixed with real). Quality gates: DreamGen Bench scores instruction following and physics alignment with VLM judges; physics alignment (55-65%) is the weak link, so filtering and IDM confidence matter. Scaling is log-linear in neural trajectories (tested to 240K). Cosmos Transfer plays a different role: it makes *simulator* renders photoreal from segmentation/depth conditioning, keeping simulator-exact actions.

### 3.12 Sim-to-real for manipulation vs locomotion
Locomotion transfers well because proprioception has a small perception gap, contacts are with the ground (simple geometry), and massive parallel RL + DR + terrain curricula are mature (ANYmal in 20 min; ABS/H2O). Manipulation is harder: (a) perception gap on RGB (fix: depth, keypoints, splats, or SimplerEnv-style matching), (b) contact-rich dynamics with unreliable simulated force magnitudes (fix: force-aware control, compliance, force *direction* features, quasi-static regimes), (c) object diversity and articulation (fix: cousins, procedural articulated assets, MimicGen), (d) deformables and liquids remain largely out of reach (RoboCasa, co-training and RialTo all list them as limitations). IndustReal shows tight-tolerance insertion is feasible in Isaac Gym with SDF rewards and curricula.

---

## 4. Numbers worth remembering

| Item | Number | Source |
|---|---|---|
| MimicGen scale | <200 human demos -> 50K+ demos, 18 tasks; 10 Panda demos -> 1K demos on Sawyer/IIWA/UR5e | arXiv 2310.17596 |
| DexMimicGen scale | 60 source demos -> 21K demos, 9 tasks, 3 embodiments | arXiv 2410.24185 |
| DexMimicGen gains | Drawer Cleanup 0.7% -> 76.0%; Tray Lift 3.3% -> 88.7%; real can sorting 0% -> 90% | arXiv 2410.24185 |
| RoboCasa scaling | 28.8% (50 human demos/task) -> 47.6% (3K generated demos/task); real co-training 13.6% -> 24.4% | arXiv 2406.02523 |
| RoboCasa assets | 120 scenes, 2,509 objects / 153 categories, 100 tasks, 100K+ trajectories | arXiv 2406.02523 |
| Co-training recipe | +38% avg; 45.3% -> 81.1%; ~99% sim ratio best; camera misalignment -11 to -25 pts; 10K -> 500 sim demos: 67% -> 53% | arXiv 2503.24361 |
| ACDC | 90% (cousins) vs 25% (twin) zero-shot; 10K sim demos | arXiv 2410.07408 |
| RialTo | 15 real demos, ~15 min twin build, BC 10-40% -> 91% pose / 77% distractors / 75% disturbances; ~2 GPU-days/task | arXiv 2403.03949 |
| SplatSim | 86.25% zero-shot vs 97.5% real-trained | arXiv 2409.10161 |
| SimplerEnv | >1,500 paired evals; VisMatch MMRV 0.056 / r 0.924 vs VarAgg 0.143 / 0.778 | arXiv 2405.05941 |
| ADR Rubik's cube | 20% full scramble, 60% half; manual DR 0%; ~13,000 sim-years; entropy 0.479 npd for best policy | arXiv 1910.07113 |
| Tobin 2017 DR | 1.5 cm localization accuracy from random textures only | arXiv 1703.06907 |
| Rudin 2021 | ANYmal flat-terrain policy <4 min, rough terrain ~20 min on one GPU | CoRL 2021 |
| Learning to Fly in Seconds (L21) | 1,284 M steps/s, 8,192 envs, ~6,420x Flightmare; policy in 18 s on M1 | L21 slide 17 |
| DreamGen | 0% -> 43.2% (new behaviors, seen env) / 28.5% (unseen env); 22 verbs, 10 envs; RoboCasa 49.59% -> 57.61%; 54 h on 1,500 L40s for 240K samples | arXiv 2505.12705 |
| GR00T blueprint | 780K trajectories in 11 h = 6,500 h of human demos; +40% vs real-only | NVIDIA newsroom Mar 2025 |
| GR00T N1 -> N1.5 | retrained in 36 h vs ~3 months of collection | Robot Report May 2025 |
| Cosmos | 20M h video -> 100M clips; diffusion 7B/14B, AR 4B/12B | arXiv 2501.03575 |
| ManiSkill3 | 30K+ FPS RGBD on RTX 4090; 4.4 GB vs 14.1 GB (Isaac Lab) at 128 cartpole envs | arXiv 2410.00425 |
| Genesis | 43M FPS headline vs ~0.29M FPS corrected; 3-10x slower than ManiSkill3 on cube pick; ~10x real time with cameras | Stone Tao 2024 |
| MJWarp | up to 152x (locomotion) / 313x (manipulation) over MJX on RTX 4090 | mujoco_warp README/PyPI |
| GenAug | 10 demos; +40% generalization; Fetch drawer 60% vs 1% on 100 unseen backgrounds | arXiv 2302.06671 |
| GenSim | ~10 -> 100+ tasks; +25% on unseen long-horizon real tasks | arXiv 2310.01361 |
| IndustReal | pegs 80%/88.3%, gears 97.5%/100%, connectors 100%/100% (success/engagement) | arXiv 2305.17110 |
| BEHAVIOR-1K | 1,000 activities, 50 scenes, 9,000+ objects | arXiv 2403.09227 |
| Genie 3 | 24 fps, 720p, minutes of consistency | DeepMind blog Aug 2025 |

---

## 5. Interview questions with answer hints

1. **"You have 200 teleop demos of a peg-in-hole task. How do you get to 20,000 without 100x the teleop budget?"** Hint: MimicGen-style object-centric SE(3) retargeting in a twin of the cell; sample the initial-state distribution you actually need (pose ranges, distractors); execute and filter by success; track generation success rate as a data-quality metric; then co-train real + generated at a ~99:1 sim ratio and validate on real. Mention DexMimicGen if bimanual, and that contact-rich insertion segments may need force-aware replay rather than pure kinematic retargeting.
2. **"Sim data made the sim policy better but the real policy worse. Diagnose."** Hint: camera-pose misalignment (co-training paper: 67 -> 56 / 95 -> 70), task/scene misalignment (prior data helps less than task-aware cousins), sampling ratio too high (99.5-99.9% degrades), controller gap (SimplerEnv-style PD system identification), or sim success labels that leak privileged information.
3. **"Digital twin or digital cousin, and when?"** Hint: twin for evaluation (SimplerEnv, RialTo RL fine-tuning), cousins for training robustness (ACDC 90 vs 25%); cousins are DR in asset space; build cousins from a single image with GPT-4o/GroundedSAM/DepthAnything/DINOv2 matching to an asset library.
4. **"Define domain randomization formally and say what it approximates."** Hint: expected return over `e ~ p(e)`, policy blind to `e`; approximation of robust control (expected vs worst case); support of `p(e)` must cover `e_real`; wider ranges cost performance.
5. **"How does ADR decide when to widen a randomization range?"** Hint: boundary sampling with probability `p_b`, buffers of size `m`, thresholds `t_L`/`t_H`, step `Delta`, entropy `(1/d) sum log(phi_H - phi_L)`; 20% vs 0% full-scramble real success against manual DR.
6. **"Domain randomization vs data augmentation: are they the same thing?"** Hint: no; augmentation perturbs a fixed labeled dataset (labels unchanged), DR perturbs the MDP (trajectories and rewards change); ROSIE/GenAug are augmentation, MimicGen re-executes in physics.
7. **"What is MMRV and why not just report Pearson correlation?"** Hint: give the formula; MMRV weights ranking flips by real-world margin and is invariant to a constant sim-real offset; Pearson is scale-blind and can be dominated by outliers; SimplerEnv 0.056/0.924 vs 0.143/0.778.
8. **"You need a sim evaluation that predicts real rankings for VLA checkpoints. What do you match and what do you randomize?"** Hint: match for evaluation (green-screen background, baked textures, arm color averaging, PD system ID), randomize for training; validate with paired real evals (>1,500 in SimplerEnv); check that the sim predicts *novel* shifts (arm texture test).
9. **"Locomotion sim-to-real works; why is assembly harder?"** Hint: perception gap on RGB, unreliable simulated contact force magnitudes, tolerances below asset accuracy, deformables; fixes: depth/keypoints/splats, compliance control with policy over impedance targets, force-direction features, SDF rewards and curricula (IndustReal), human correction residuals (TRANSIC).
10. **"Explain the privileged teacher-student pipeline and where imitation learning enters."** Hint: teacher `pi(x, e)` via PPO with privileged sim state, student `pi_s(x, history)` via IL (DAgger-style), deploy the student; RMA regresses a latent instead of actions; RialTo distills to a point-cloud student.
11. **"When would you put RL on top of a model-based controller rather than end-to-end?"** Hint: when low-level dynamics are the mismatched part; CAJun (20 min training, little DR); in assembly: RL over impedance/admittance set-points.
12. **"What is system identification in this context and what is its limit?"** Hint: minimize replay error over `e`; SimplerEnv's PD annealing; identify ranges, then randomize; non-parametric mismatch cannot be identified away, use residual models or adaptation.
13. **"Real-to-sim in 15 minutes: what does the RialTo pipeline look like and what does it buy?"** Hint: scan (Polycam), GUI for objects/joints, inverse distillation of 15 demos, PPO teacher + point-cloud student with pose/distractor/disturbance randomization; BC 10-40% -> 75-91%; 2 GPU-days per task; rigid, quasi-static only.
14. **"Would you use Gaussian splatting in the data pipeline?"** Hint: yes for RGB policies and evaluation (SplatSim 86.25% zero-shot; Isaac Sim 5.0 NuRec/3DGUT; MJWarp splat rendering); caveats: baked lighting, no cast shadows for new objects, deformables need extra work.
15. **"How would you decide between Isaac Lab, MuJoCo/MJWarp and ManiSkill3 for a synthetic data pipeline?"** Hint: Isaac Lab for RTX sensors, USD assets, Replicator SDG, Cosmos Transfer writer, actuator models; MJWarp/MJX for open-source contact-rich physics at scale (MJWarp for throughput, MJX for autodiff); ManiSkill3 for memory-efficient visual RL and SIMPLER envs; benchmark in *your* scene with contact and rendering, not vendor microbenchmarks (Genesis lesson).
16. **"What was wrong with the Genesis 43M FPS benchmark?"** Hint: one action then idle, self-collision off, 1 substep, sleeping bodies, no rendering; corrected ~0.29M FPS; with cameras ~10x real time.
17. **"Explain neural trajectories and the failure modes of using video models as data."** Hint: DreamGen 4 stages, IDM pseudo-actions, physics alignment ~55-65% so filtering is required, log-linear scaling, 54 h on 1,500 L40s for 240K samples; hallucinated physics and action noise; use as behavior/environment generalization data, not for contact-precision.
18. **"Cosmos Transfer vs Cosmos Predict: which one belongs in a sim data pipeline?"** Hint: Transfer converts segmentation/depth/edge renders to photoreal video while keeping simulator-exact actions (Isaac Sim 5.0 has a Replicator writer for it); Predict generates futures from images/text and needs action labeling.
19. **"How would you measure whether generated data is worth keeping?"** Hint: generation success rate, coverage of the target initial-state distribution, per-episode influence on real validation success, MMRV between sim and real on a policy ladder, ablate sim volume (10K -> 500 demos: 67% -> 53%).
20. **"Procedural task generation with LLMs: what has it actually delivered?"** Hint: GenSim 100+ tasks and +25% real transfer for pick-and-place; RoboGen propose-generate-learn without real deployment; RoboCasa's LLM-guided composite tasks still at 0-12% success; the bottleneck is verification of generated tasks and assets.
21. **"How do you get simulation-ready articulated assets for a new product line?"** Hint: Infinigen-Sim procedural generators (12 categories), URDFormer/Real2Code from images (single-view limits), scan + GUI (RialTo), or CAD if available; annotate joint limits and dynamics; randomize within tolerances.
22. **"What does the 2026 reality-gap survey recommend as a checklist?"** Hint: model all task-relevant variables, reduce the gap (sysID, residual models, real-to-sim, low-gap modalities such as depth and velocity control), overcome the rest (DR over estimated ranges, adaptation, asymmetric actor-critic + distillation, co-training), massive parallel training, monitor SRCC; pitfalls: privileged info in rewards, hidden low-level filters, control-frequency mismatch, battery/thermal drift.
23. **"Give the number that convinced you sim data helps a real generalist policy."** Hint: co-training +38% (45.3% -> 81.1%), RoboCasa 13.6% -> 24.4% real, GR00T +40% with 780K synthetic trajectories, DexMimicGen 0% -> 90% real can sorting, ACDC 90% vs 25%.
24. **"What is the role of simulation in evaluation of a deployed model, beyond training?"** Hint: nightly SimplerEnv-style regression on a matched twin with MMRV tracked over checkpoints, canary tasks with real paired evals, distribution-shift probes (textures, distractors) that sim predicted correctly in SimplerEnv.
25. **"How does a decision at collection time (say, camera placement) propagate to evaluation results?"** Hint: sim data only helps when camera poses roughly match real (co-training), so the collection spec must define camera extrinsics that the twin reproduces; otherwise the sim evaluation's MMRV degrades and training data becomes misaligned.
26. **"How much compute and time should a synthetic data run cost, and how do you budget it?"** Hint: MimicGen-style generation is CPU/GPU-cheap (physics only); RialTo ~2 GPU-days per task of RL; DreamGen video generation is the expensive tier (order 10^5 GPU-hours for 240K clips); budget by measured marginal real-world success per generated episode.

---

## 6. Sources list
- MimicGen: https://arxiv.org/abs/2310.17596 ; https://mimicgen.github.io/
- DexMimicGen: https://arxiv.org/abs/2410.24185 ; https://dexmimicgen.github.io/
- RoboCasa: https://arxiv.org/abs/2406.02523 ; https://robocasa.ai/ ; RoboCasa365: https://arxiv.org/abs/2603.04356
- Sim-and-Real Co-Training: https://arxiv.org/abs/2503.24361
- ACDC digital cousins: https://arxiv.org/abs/2410.07408 ; https://digital-cousins.github.io/
- RialTo: https://arxiv.org/abs/2403.03949 ; https://real-to-sim-to-real.github.io/RialTo/
- SplatSim: https://arxiv.org/abs/2409.10161 ; RL-GSBridge: https://arxiv.org/abs/2409.20291 ; soft-body real-to-sim eval: https://arxiv.org/abs/2511.04665
- SimplerEnv: https://arxiv.org/abs/2405.05941 ; https://simpler-env.github.io/ ; https://github.com/simpler-env/SimplerEnv
- ADR / Rubik's cube: https://arxiv.org/abs/1910.07113 ; https://ar5iv.labs.arxiv.org/html/1910.07113
- Tobin 2017: https://arxiv.org/abs/1703.06907 ; Peng 2018: https://arxiv.org/abs/1710.06537 ; RMA: https://arxiv.org/abs/2107.04034 ; Rudin 2021: https://proceedings.mlr.press/v164/rudin22a.html
- Reality gap survey: https://arxiv.org/abs/2510.20808
- Isaac Sim 5.0 / Isaac Lab 2.2: https://developer.nvidia.com/blog/isaac-sim-and-isaac-lab-are-now-available-for-early-developer-preview/ ; Isaac Lab paper: https://arxiv.org/abs/2511.04831 ; Replicator SDG: https://docs.isaacsim.omniverse.nvidia.com/5.1.0/replicator_tutorials/tutorial_replicator_scene_based_sdg.html
- MJWarp / MJX / Newton: https://mujoco.readthedocs.io/en/latest/mjwarp/ ; https://mujoco.readthedocs.io/en/stable/mjx.html ; https://github.com/google-deepmind/mujoco_warp ; https://newton-physics.github.io/newton/
- ManiSkill3: https://arxiv.org/abs/2410.00425 ; Genesis critique: https://stoneztao.substack.com/p/the-new-hyped-genesis-simulator-is ; https://github.com/Genesis-Embodied-AI/genesis-world/issues/181
- Habitat 3.0: https://arxiv.org/abs/2310.13724 ; BEHAVIOR-1K: https://arxiv.org/abs/2403.09227
- RoboGen: https://arxiv.org/abs/2311.01455 ; GenSim: https://arxiv.org/abs/2310.01361 ; Infinigen Indoors: https://arxiv.org/abs/2406.11824 ; Infinigen-Sim: https://arxiv.org/abs/2505.10755 ; URDFormer: https://arxiv.org/abs/2405.11656 ; Real2Code: https://arxiv.org/abs/2406.08474
- Cosmos: https://arxiv.org/abs/2501.03575 ; https://nvidianews.nvidia.com/news/nvidia-announces-major-release-of-cosmos-world-foundation-models-and-physical-ai-data-tools
- DreamGen / GR00T-Dreams: https://arxiv.org/abs/2505.12705 ; https://research.nvidia.com/labs/gear/dreamgen ; https://github.com/nvidia/gr00t-dreams ; GR00T N1 blueprint numbers: https://nvidianews.nvidia.com/news/nvidia-isaac-gr00t-n1-open-humanoid-robot-foundation-model-simulation-frameworks ; N1.5: https://www.therobotreport.com/nvidia-cloud-robot-computing-platforms-physical-ai-humanoid-development/
- UniSim: https://arxiv.org/abs/2310.06114 ; Genie 3: https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/
- ROSIE: https://arxiv.org/abs/2302.11550 ; GenAug: https://arxiv.org/abs/2302.06671 ; https://genaug.github.io/ ; CACTI: https://arxiv.org/abs/2212.05711
- IndustReal: https://arxiv.org/abs/2305.17110 ; TRANSIC: https://arxiv.org/abs/2405.10315 ; Direction Matters: https://arxiv.org/abs/2602.14174 ; NVIDIA assembly blog: https://developer.nvidia.com/blog/bridging-the-sim-to-real-gap-for-industrial-robotic-assembly-applications-using-nvidia-isaac-lab/
- CMU 16-831 L21 digest: `/data/dust/user/oezkanay/src/ethz-course-2026/sim/research_notes/lecture_L21_sim2real.md`

---

## 7. Uncertainties and things that could not be verified
- **MimicGen "200 generated vs 200 human" numbers (79% vs 84%)** were read from a summary of the project page; the direction and exact values should be checked against the paper's table before quoting. The qualitative claim (comparable performance) is in the abstract.
- **RoboCasa dataset decomposition** (1,250 human demos + MimicGen-generated to reach 100K+) is from the paper page summary; the exact generated count was not confirmed.
- **RoboCasa365 (365 tasks, 2,500+ scenes, 2,200+ hours)** comes from a single 2026 listing; not cross-checked.
- **RMA success rates (73.5% / 76.2% / 52.1%)** come from a secondary summary, not the paper text.
- **MJWarp speedups (152x / 313x over MJX)** are from the project's own README/PyPI text; independent benchmarks were not found.
- **Isaac Sim 5.0 "0.1 mm grasp precision"** appeared only in a third-party news article (neurohive) and is not in NVIDIA's release notes; treat as unverified.
- **GR00T N1.5 "93.3% vs 46.6% language following"** and the "36 hours vs 3 months" claim are from NVIDIA press materials via The Robot Report; not independently measured.
- **GR00T "780K trajectories in 11 hours / +40%"** is NVIDIA's own press statement (no paper-level detail on task or baseline).
- **DreamGen "10x effective data expansion"** appears only in a LearnOpenCV article, not on NVIDIA's DreamGen page; omitted from the summary.
- **RoboDreamer arXiv ID (2404.12377)** was written from memory and should be checked.
- **Rudin et al. environment count (4,096)** is from memory of the paper; the fetched sources only confirm "thousands" and the 4/20-minute timings.
- **Genie 3 / SIMA 2 robotics claims** are from DeepMind blog posts and press coverage; no peer-reviewed robot-transfer result exists yet.
- **Cosmos 3 (June 2026 technical report)** was seen only as a title in search results; its content was not read.
- Company-specific: nothing in this note asserts anything about Agile Robots' internal simulation stack; the assembly-focused framing (force-torque sensing, precision assembly) follows the job brief only.
