# 07 - Evaluation, Deployment and MLOps for Learned Robot Policies

Research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
Scope: real-world and simulated evaluation protocols, statistics for success rates, regression
testing of policies, on-robot deployment (export, edge inference, latency hiding, safety), MLOps
for robot fleets, data-pipeline infrastructure, and production-Python expectations.
Everything below is either (a) taken from the cited sources, (b) standard textbook statistics,
or (c) explicitly labelled as general practice / unverified. Numbers were cross-checked where
two sources existed. Date of research: 2026-09-07.

---

## 1. Executive summary (10 bullets)

1. **Success rate is a Bernoulli estimate with wide error bars at typical trial counts.** With
   n = 20 trials and 16 successes (80 %), the Wilson 95 % CI is 58-92 %. With n = 50 it is 67-89 %.
   Two policies that differ by 10 points cannot be separated at n = 50 (posterior P(B > A) about
   0.87 with a uniform prior). Kress-Gazit et al. (TRI) and the LBM paper (1,800 real trials,
   47,000 sim rollouts, 50 rollouts/task/policy/condition) are the reference points for rigour.
2. **The field's best-practice protocol** (Kress-Gazit et al. 2024; TRI LBM 2025) is: blind
   A/B with randomized policy order, matched initial conditions enforced by camera-image overlay
   templates, explicit success criteria, rubrics of sub-goals, complementary metrics (STL
   robustness, SPARC smoothness, completion time), Bayesian posteriors (Beta with uniform prior)
   or sequential tests (STEP) instead of naked percentages, and a written failure taxonomy.
3. **Sequential testing saves trials.** TRI's STEP (arXiv 2503.10966) is a paired sequential
   test with strict Type-I control that cuts evaluation trials by up to 32 % vs. fixed-sample
   baselines; SureSim (arXiv 2510.04354) uses prediction-powered inference with paired sim/real
   trials to save 20-25 % of hardware effort at equal CI width.
4. **Simulation is a valid proxy only if calibrated.** SIMPLER (1,500 paired sim/real episodes,
   2 embodiments) introduced MMRV + Pearson r to quantify sim/real ranking agreement; AutoEval
   (real WidowX cells, VLM success detector + learned reset policy) achieves Pearson 0.942 and
   MMRV 0.015 vs. human evaluation with >99 % less human time, 850 episodes/24 h.
   LIBERO-PRO shows why standard sim benchmarks can mislead: VLAs at >90 % on LIBERO drop to
   0 % under object/instruction/layout perturbation (memorization, not understanding).
5. **Distributed pairwise evaluation scales better than fixed benchmarks.** RoboArena (CoRL
   2025) ranks generalist policies with a task-aware Bradley-Terry model over double-blind A/B
   episodes at 7 institutions on DROID; rankings converge in roughly 100 pairwise comparisons.
6. **Deployment is a latency-budget problem.** pi0.5 model inference is about 97 ms on a data
   center GPU; 44-54 ms on Jetson AGX Thor with TensorRT FP8/NVFP4 (2.4-2.7x over PyTorch BF16);
   GR00T N1.5 DiT head on Jetson AGX Orin is 300 ms PyTorch vs. 173 ms TensorRT. A 256M-param
   4-bit VLA runs at 150 ms / 6.6 Hz on Orin. Chunks (H = 50 at 50 Hz = 1 s) hide this latency.
7. **Latency hiding has three generations:** ACT temporal ensembling (exponential weights over
   overlapping chunks, w_i = exp(-m i)), LeRobot async inference (gRPC PolicyServer/RobotClient,
   send a new observation when the queue drops below g*H, about 2x faster task completion with
   SmolVLA), and Physical Intelligence's Real-Time Chunking (inpainting with a frozen prefix of
   d = floor(delta/dt) actions, exponentially decaying soft mask, guidance clip beta = 5), which
   keeps throughput flat at +200 ms injected latency where synchronous drops to 0.2x.
8. **Safety is layered and independent of the policy:** joint/velocity/torque/workspace limits
   enforced in a CBF-QP or clamp layer, force-torque thresholds, a watchdog that triggers a
   fallback controller (safe-stop to a minimum-risk condition) when actions stop arriving, and a
   hardware E-stop chain that software never touches.
9. **MLOps for robots = registry + versioned datasets + eval gates + staged rollout + telemetry.**
   Canary recipe: 1 % -> 5 % -> 25-50 % -> 100 % with soak times, auto-rollback on p99 latency
   +20 %, error rate +1 pt, or quality-metric drop >5 %; rollback is a routing change, not a
   redeploy. For robots the "traffic" is robots/cells, and shadow mode means running the new
   policy on live observations without executing its actions.
10. **Data infrastructure:** raw logs in MCAP (Foxglove), curated datasets in LeRobotDataset v3
    (chunked Parquet + concatenated MP4 + meta/), object storage, Ray Data for video-heavy
    batch processing, Airflow/Prefect/Flyte for orchestration (Flyte if Kubernetes-native and
    multi-team, Prefect for small Python-strong teams), VLM auto-labelling plus human rubrics.

---

## 2. Key facts with source URLs

**Evaluation protocol and statistics**
- Kress-Gazit, Hashimoto, Kuppuswamy, Shah, Horgan, Richardson, Feng, Burchfiel, "Robot Learning
  as an Empirical Science: Best Practices for Policy Evaluation", arXiv 2409.09491 (2024).
  Recommends: report success criteria, number of evaluations, timing (A/B, sessions, days),
  initial conditions (image overlays), train-vs-eval IC relationship; metrics beyond success:
  rubrics, Signal Temporal Logic robustness, SPARC smoothness; Bayesian Beta posterior with
  uniform prior; failure-mode taxonomy with counts. Example: 15/18 vs 11/17 gives only about
  11 % probability that the second policy is better (reproduced numerically below: 0.112).
  https://arxiv.org/abs/2409.09491
- TRI, "A Careful Examination of Large Behavior Models for Multitask Dexterous Manipulation",
  arXiv 2507.05331 (2025): 29 tasks, >47,000 sim rollouts, 1,800 real trials; 50 real rollouts
  per task/policy/condition, 200 sim rollouts; blind randomized "test bundles"; image-overlay
  initial conditions; sequential test (Wald-style) with 5 % Type-I bound and Bonferroni
  correction; Bayesian violin plots instead of CIs; Compact Letter Display; finetuned LBMs need
  <30 % of the from-scratch data (SetBreakfastTable: 15 %), rubric QA discrepancy 6.25 %.
  https://arxiv.org/html/2507.05331v1  and  https://toyotaresearchinstitute.github.io/lbm1/
- TRI, "Is Your Imitation Learning Policy Better than Mine? Policy Comparison with Near-Optimal
  Stopping" (STEP), arXiv 2503.10966: paired binary trials, sequential, strict Type-I control,
  up to 32 % fewer trials than baselines, >160 sim rollouts saved in a multi-task study.
  https://arxiv.org/abs/2503.10966
- TRI Medium post "Statistical Thinking for Robot Policy Evaluation" (403 on fetch; content
  known only through search snippets): STEP, blind A/B, visualization guidance.
  https://medium.com/toyotaresearch/statistical-thinking-for-robot-policy-evaluation-from-rigorous-a-b-testing-to-effective-0ae886fbd68d
- SureSim, "Reliable and Scalable Robot Policy Evaluation with Imperfect Simulators", arXiv
  2510.04354: prediction-powered inference, paired sim/real evaluations correct simulator bias,
  non-asymptotic CIs on mean performance, saves 20-25 % hardware effort; tested on diffusion
  policy and multitask-finetuned pi0. https://arxiv.org/abs/2510.04354

**Benchmarks and automated evaluation**
- SIMPLER / "Evaluating Real-World Robot Manipulation Policies in Simulation" (CoRL 2024), arXiv
  2405.05941: about 1,500 paired sim/real episodes, Google Robot + WidowX, RT-1, RT-1-X, RT-2-X,
  Octo-Base/Small; visual matching (green-screening + texture matching) and variant aggregation;
  system identification on a few real trajectories; metrics MMRV and Pearson r.
  https://simpler-env.github.io/  https://arxiv.org/abs/2405.05941
- AutoEval (CoRL 2025), arXiv 2503.24278: WidowX 250, Logitech C920 at 256x256, three
  Bridge-AutoEval cells, 5 tasks (drawer open/close, eggplant to sink/basket, cloth fold);
  success detector = PaliGemma finetuned on about 1,000 labelled images/task (>95 % accuracy);
  reset = OpenVLA finetuned on 50-100 demos or scripted (>95 %); 6 policies x 50 trials/task;
  Pearson 0.942, MMRV 0.015 vs human; >99 % less human time; about 42 eval steps/min; 850
  episodes in 24 h; SIMPLER inconsistent on cloth. https://arxiv.org/html/2503.24278
- RoboArena (CoRL 2025, PMLR 305:336-364), arXiv 2506.18123: DROID platform, 7 institutions,
  7 policies, >600 pairwise episodes in the headline (4,284 episodes total in the HTML version);
  per episode: progress 0-100, binary preference, language rationale; task-aware Bradley-Terry
  with Davidson tie term fit by EM with clipped Newton updates; double-blind via policies served
  from remote IPs; ranking converges in about 100 comparisons.
  https://arxiv.org/abs/2506.18123  https://proceedings.mlr.press/v305/atreya25a.html
- LIBERO: four suites (Spatial, Object, Goal, LIBERO-10), 10 tasks each; common protocol is 50
  rollouts per task with different seeds (some papers: 10 seeds -> 100 rollouts/suite).
  LIBERO-PRO (arXiv 2510.03827): perturbing objects, initial states, instructions ("messy
  tokens") and layouts drops >90 % models to 0.0 %. https://arxiv.org/abs/2510.03827
- RoboCasa365 (ICLR 2026), arXiv 2603.04356: 365 tasks, 2,500 kitchens, >3,200 objects, 456
  interactable fixtures in 12 categories, >600 h human + >1,600 h synthetic demos, 500K+
  trajectories; built for multitask, pretraining and lifelong-learning evaluation.
  https://arxiv.org/abs/2603.04356

**Latency hiding and inference architecture**
- ACT temporal ensembling (Zhao et al., RSS 2023): weights w_i = exp(-m i), w_0 on the oldest
  prediction, smaller m = faster incorporation of new observations; no extra training, extra
  inference compute. https://www.roboticsproceedings.org/rss19/p016.pdf
- Physical Intelligence, "Real-Time Execution of Action Chunking Flow Policies" (RTC), arXiv
  2506.07339: mobile remote inference 139 ms = 97 model + 21 network + 11 resize + 9.7 other;
  static robot 108 ms; chunk 50 actions = 1 s; H = 50, dt = 20 ms, n = 5 Euler steps (97 ms
  with RTC vs 76 ms plain); LAN adds 10-20 ms; injected +0/+100/+200 ms (d about 6/11/16);
  480 real episodes, 28 h; Kinetix sim, 12 tasks, H = 8, 2,048 rollouts/point, d in {0..4};
  BID baseline (N = 32, K = 3) underperforms at 2.3x latency; temporal ensembling triggers
  protective stops at high delay; match-lighting works at >300 ms delay, 20 % faster than sync.
  https://www.pi.website/research/real_time_chunking  https://arxiv.org/html/2506.07339
- LeRobot async inference: PolicyServer + RobotClient over gRPC; actions_per_chunk default 50
  (typical 10-50), chunk_size_threshold g default 0.7 (0.5-0.6 recommended in docs), weighted
  average aggregation on overlaps; about 2x faster completion with SmolVLA at equal success;
  gRPC about 5x faster than REST, sub-100 ms RTT on LAN with RTX 4090; pi0 needs 14 GB at
  inference, SmolVLA about 2 GB; sync ACT on a 2021 MacBook shows about 100 ms spikes (about 3
  frames at 30 fps). Security note: the gRPC path pickles Python objects, which led to
  CVE-2026-25874 (RCE via unsafe deserialization) - do not expose policy servers on untrusted
  networks. https://huggingface.co/docs/lerobot/en/async
  https://huggingface.co/blog/async-robot-inference
  https://github.com/huggingface/lerobot/issues/3047
- openpi remote inference: `scripts/serve_policy.py --env=[DROID|ALOHA|LIBERO]`, default port
  8000, `WebsocketClientPolicy(host, port).infer(obs)` returns (action_horizon, action_dim);
  resize images client-side (224x224 uint8) to save bandwidth; state normalized server-side.
  https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md

**Edge inference numbers**
- Jetson AI Lab, pi0.5 on Jetson AGX Thor (128 GB unified memory, Blackwell): action horizon 10,
  PyTorch BF16 about 132 ms total / 128 ms model; TensorRT FP8 about 54/53 ms (2.4x); FP8 +
  NVFP4 on LLM layers about 49/48 ms (2.7x); pipeline JAX -> SafeTensors -> ONNX (ModelOpt
  quantization) -> trtexec engine (10-30 min build) -> CUDA-graph inference; WebSocket server on
  0.0.0.0:8000; weights about 6 GB. https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/
- NVIDIA forum (hand-written CUDA kernels, precision unspecified): pi0.5 44 ms / 23 Hz on Thor,
  17.6 ms / 57 Hz on RTX 5090; GR00T N1.6 T=50: 45 ms Thor, 13.1 ms RTX 5090 (76 Hz).
  https://forums.developer.nvidia.com/t/real-time-inference-on-thor-rtx-pi0-5-gr00t-n1-6-1-7-thor-23-hz-rtx-5090-50-80hz/368788
- Isaac GR00T TensorRT docs: only the DiT action head is exported (backbone stays PyTorch;
  Orin cannot build the backbone engine on TRT 10.3); BF16 recommended, FP8 needs Ada+;
  PyTorch vs TRT: RTX 5090 58 -> 31 ms, H100 77 -> 36 ms, RTX 4090 82 -> 43 ms, Jetson Orin
  300 -> 173 ms (1.73x). https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt
- LiteVLA-Edge (arXiv 2603.03380): 256M params (SmolVLM-256M), Q4_K_M GGUF via llama.cpp CUDA,
  all 42 layers on GPU, 150.5 ms +- 0.13 ms, 6.6 Hz on Jetson AGX Orin 64 GB; table: OpenVLA 7B
  about 5 Hz on RTX 4090, EdgeVLA about 1B about 10 Hz on A100. https://arxiv.org/html/2603.03380v1
- Export-runtime comparison (Collabora, Medium): TensorRT fastest on NVIDIA; torch.compile
  reaches similar speed on LLMs but recompiles per process (no engine serialization); ONNX
  Runtime is the portability option across vendors; TorchScript is legacy for PyTorch 2.x.
  https://www.collabora.com/news-and-blog/blog/2024/12/19/faster-inference-torch.compile-vs-tensorrt/

**Safety**
- "Safe Execution of RL Policies via Acceleration-based CBF-QP Constraint Enforcement" (arXiv
  2607.14488): runtime QP filter with control barrier functions enforces joint position,
  velocity, torque and collision constraints on any policy without retraining; 7-DoF arm and
  19-DoF humanoid. https://arxiv.org/abs/2607.14488
- "Learning Safe-Stoppability Monitors for Humanoid Robots" (arXiv 2603.22703): safe-stoppable
  envelope = states from which a fallback controller reaches a minimum-risk condition without
  falls, forbidden collisions or joint-limit violations. https://arxiv.org/html/2603.22703

**MLOps and data infrastructure**
- MLflow canary guide: 1 % (>=10 min) -> 5 % -> 25-50 % -> 100 %; rollback on error rate +1 pt,
  p99 latency +20 %, GPU OOM, eval score -5 %; rollback = routing change; registry as single
  source of truth for stable vs canary. https://mlflow.org/articles/what-is-canary-deployment-ai
- LeRobotDataset v3: meta/ (info.json, stats.json, tasks.jsonl, episodes/ parquet), data/
  chunked Parquet with many episodes per file, videos/<camera>/<chunk>/file.mp4 concatenated;
  v2's one-file-per-episode hit filesystem/hub limits at millions of episodes;
  StreamingLeRobotDataset streams from the Hub. https://huggingface.co/blog/lerobot-datasets-v3
- RLDS (Open X-Embodiment, Octo): episodes of steps in TFDS/tfrecord shards; round-trip
  converters to LeRobot v3 exist. https://www.kindly.fyi/blog/importing-and-exporting-robot-datasets-lerobot-v3-rlds-open-x-embodiment
- MCAP / Foxglove: indexed multimodal log container with a summary index for instant seeking;
  fleet agent uploads rotated short recordings; Rerun is code-first visualisation; SDKs convert
  MCAP to LeRobot format (joint logs up to 200 Hz plus multiple cameras).
  https://foxglove.dev/robotics/rviz-vs-foxglove-vs-rerun
  https://www.trossenrobotics.com/post/robotics-data-pipeline-tools-mcap-vs-lerobot-vs-openpi
- Ray Data: Arrow-based, reads Parquet/Lance/images/video, Delta Lake and Iceberg support,
  used by robotics companies to process MCAP logs. https://docs.ray.io/en/latest/data/data.html
- Orchestration 2026 comparisons: Flyte = Kubernetes-native, typed, multi-team ML platforms;
  Prefect = Pythonic, dynamic, small teams; Airflow = mature batch ETL ecosystem.
  https://mlai.qa/blog/prefect-vs-metaflow-vs-flyte-vs-airflow-mlops-2026/
- Production Python 2026 stack: uv (lockfile committed), Ruff (check + format), mypy/pyright/ty,
  pytest, pyproject.toml single source of truth, py-spy/cProfile/line_profiler for profiling.
  https://www.kdnuggets.com/python-project-setup-2026-uv-ruff-ty-polars

---

## 3. Concepts explained

### 3.1 Success rate as a statistic

An episode outcome is Bernoulli(p). With k successes in n trials, p_hat = k/n.

- **Wald interval** p_hat +- z sqrt(p_hat(1-p_hat)/n): do not use for small n or p near 0/1
  (8/10 gives 0.55-1.05, which exceeds 1; 10/10 gives a zero-width interval).
- **Wilson score interval** (recommended default):
  center = (p_hat + z^2/2n) / (1 + z^2/n),
  half-width = z sqrt(p_hat(1-p_hat)/n + z^2/4n^2) / (1 + z^2/n), z = 1.96 for 95 %.
- **Clopper-Pearson** (exact, conservative): invert the binomial CDF; for k = n the lower bound is
  (alpha/2)^(1/n). Rule of three: with 0 failures in n trials the 95 % upper bound on the failure
  probability is about 3/n (n = 30 -> 10 %, n = 100 -> 3 %).
- **Bayesian posterior** (Kress-Gazit, TRI): with a uniform prior, p | data ~ Beta(k+1, n-k+1).
  Compare two policies with P(p_B > p_A) by Monte Carlo over the two posteriors. Reproduced
  values: P(11/17 > 15/18) = 0.112; P(40/50 > 35/50) = 0.873; P(45/50 > 40/50) = 0.914;
  P(90/100 > 80/100) = 0.975. Lesson: a 10-point gap needs about 100 trials per arm to reach
  a 95 %-style conclusion; 50 per arm does not.
- **Frequentist sample size** for two proportions (alpha = 0.05 two-sided, power 0.8):
  n per arm = [z_a sqrt(2 p_bar(1-p_bar)) + z_b sqrt(p1(1-p1) + p2(1-p2))]^2 / (p1-p2)^2.
  60 % vs 80 %: about 81 per arm; 80 % vs 90 %: about 199; 70 % vs 80 %: about 293;
  60 % vs 90 %: about 31.
- **Paired designs** beat independent designs: run both policies on the same initial condition
  (RoboArena, TRI bundles); analyse discordant pairs (McNemar-style) or a paired sequential test.
  Pairing removes the variance of initial-condition difficulty.
- **Sequential tests** (STEP, Wald SPRT family): evaluate paired trials one bundle at a time and
  stop as soon as a decision is reached, while the Type-I error is bounded by design. This is
  legal "peeking"; stopping a fixed-sample test early when it looks significant is p-hacking.
- **Multiple comparisons:** with m pairwise tests at alpha, use Bonferroni (alpha/m) or report a
  Compact Letter Display; TRI did both at 95 %.

### 3.2 Real-world protocol design (what a senior engineer specifies)

1. Task definition with an unambiguous success predicate and a sub-goal rubric (grasped, lifted,
   inserted, no collision) so that partial progress is measured, not only binary success.
2. Initial-condition control: a set of N_IC layouts captured as photos; the evaluator aligns the
   scene to an image overlay in the camera view before each trial (TRI, Kress-Gazit). Store the
   IC id with every episode. Sample ICs from the training distribution for in-distribution
   numbers, and from a declared shift (new object, lighting, distractors) for generalization.
3. Blind A/B: policies loaded by opaque id; order randomized within a bundle; evaluators do not
   know which is which (RoboArena serves policies from remote IPs).
4. Trial counts: 50 per task/policy/condition (TRI) is the current rigorous bar; 20-30 is common
   but only detects large gaps; 10 is anecdotal. Use STEP to stop early.
5. Complementary metrics: completion time, STL robustness (signed distance to specification
   satisfaction), SPARC smoothness (more negative = jerkier), intervention count, safety-filter
   activations, peak force from the force-torque sensor.
6. Failure taxonomy with counts and video links; treat a change in failure mix as progress.
7. Log everything (observations, actions, chunk ids, latencies) so an evaluation doubles as a
   dataset for offline analysis and DAgger-style correction.

### 3.3 Simulated evaluation as a proxy (SIMPLER, SureSim, LIBERO, RoboCasa)

- **MMRV.** For policies i, j with real scores S_r and sim scores S_s, define
  RankViolation(i,j) = |S_r,i - S_r,j| * 1[(S_s,i < S_s,j) != (S_r,i < S_r,j)],
  MMRV = (1/N) sum_i max_j RankViolation(i,j). It penalizes rank flips proportionally to the
  real-world margin; 0 is perfect. Report alongside Pearson r (linear agreement of absolute
  values).
- **Visual matching + system identification** close the gap: overlay simulated assets on real
  backgrounds, match textures, and fit controller gains on a few real trajectories so the same
  action produces the same end-effector motion.
- **Prediction-powered inference (SureSim).** Run many cheap sim trials and a small paired set
  of real+sim trials; estimate the sim bias from the paired set, correct the sim mean, and get a
  valid CI on real performance. Reported saving: 20-25 % of hardware trials.
- **Benchmark caveat (LIBERO-PRO).** If evaluation ICs are the training ICs, 90 %+ can be
  memorization. Always include held-out object positions, instruction paraphrases and layouts.
- **RoboCasa365** is the current scale reference for sim pretraining/eval: 365 tasks, 2,500
  kitchens, >2,200 h of demonstrations.

### 3.4 Distributed pairwise ranking (RoboArena)

Bradley-Terry: P(A beats B) = sigma(theta_A - theta_B). RoboArena extends it with task
difficulty tau_t, policy-task offsets psi, task-bucket probabilities nu_t and a Davidson tie term,
fit by EM. Preferences carry information that progress scores miss (evaluators often give equal
progress but a clear preference for smoother motion). Convergence in about 100 comparisons makes
it practical for an internal "policy arena" across cells or sites.

### 3.5 Automated real-world evaluation (AutoEval)

Pattern: job queue -> policy served at an IP -> cell runs N trials -> VLM success classifier
(PaliGemma finetuned on about 1,000 labelled images per task, >95 % accuracy) -> learned or
scripted reset policy (>95 %) -> report with videos. Result: Pearson 0.942 with human-run
evaluation, >99 % less human time, 850 episodes per day per cell. The engineering lesson: the
reset policy and the success classifier are themselves models that need their own eval and
versioning; bias in the classifier is bias in every downstream number.

### 3.6 Action chunking, temporal ensembling, async inference, RTC

Notation: controller period dt, chunk length H, execution horizon s (actions executed before the
next chunk is used), inference time delta, delay in steps d = floor(delta/dt).

- **Synchronous:** predict H, execute s, then block for delta. Idle fraction = delta/(s dt).
  Example: H = 50, s = 25, dt = 20 ms, delta = 100 ms -> 100/500 = 20 % idle, visible pauses.
- **Temporal ensembling (ACT):** query every step, keep all predictions for time t from the last
  K chunks, a_t = sum_i w_i a_t^(i) / sum_i w_i with w_i = exp(-m i), w_0 the oldest. Smooths but
  averages across possibly different modes and, per the RTC paper, can trigger protective stops
  at high delay.
- **Async (LeRobot):** the client keeps an action queue; when queue length <= g * H it sends the
  newest observation; the server returns a chunk; overlapping actions are aggregated (replace or
  weighted blend). Budget condition: g * H * dt >= delta + network + serialization. With
  H = 50, dt = 33 ms, g = 0.5 the budget is about 825 ms, so a 100-200 ms policy is safe.
  g -> 0 degenerates to synchronous; g -> 1 sends an observation every step.
- **RTC (Physical Intelligence):** the next chunk is generated during execution of the current
  one; the first d actions are frozen to the previous chunk (they will execute before the new
  chunk arrives) and the rest are inpainted with a soft mask W_i = 1 for i < d, exponentially
  decaying for d <= i < H - s, 0 for i >= H - s, with c_i = (H - s - i)/(H - s - d + 1) and
  W_i = c_i (e^{c_i} - 1)/(e - 1). Guidance is added to the flow velocity at each of n Euler
  steps, clipped by beta = 5 (higher beta gives jerky, out-of-distribution actions). No
  retraining. Throughput stays about 1.0 tasks/min at +0/+100/+200 ms vs 1.0/0.5/0.2 for sync.

### 3.7 Deployment stack and latency budget

Export chain: PyTorch/JAX checkpoint -> (optional) SafeTensors -> ONNX (opset pinned, dynamic
axes declared, normalization folded in or shipped as stats.json) -> TensorRT engine per target
(engines are tied to GPU architecture and TRT version; rebuild on every Jetson/TRT upgrade;
10-30 min build for pi0.5) -> CUDA-graph inference. Precision ladder: BF16 baseline, FP8 on Ada or
newer, NVFP4 on Blackwell (Thor), INT4 GGUF via llama.cpp for tiny models. Always run an
accuracy regression (action MSE on a fixed validation set and a sim success-rate suite) after
every export step; quantization errors show up as drift in the last joints of the chunk first.

Latency budget example for a 30 Hz policy loop on a 1 kHz joint controller: camera capture and
resize 5-10 ms, encode/serialize 2-5 ms, network (LAN) 7-20 ms, model 50-130 ms, decode and
safety filter 1-2 ms. Whatever exceeds dt must be covered by chunking (async or RTC).
The low-level loop runs independently at 500-1,000 Hz (general practice; vendor-specific) and
interpolates between chunk waypoints.

### 3.8 Safety envelopes, watchdogs, fallback controllers

Layers, from policy to hardware:
1. Action sanitization: NaN check, clamp to joint position/velocity/acceleration limits, rate
   limit between consecutive actions, workspace box, gripper force cap.
2. Runtime safety filter (CBF-QP): minimally modify the commanded acceleration so barrier
   constraints h(x) >= 0 stay satisfied (h_dot + alpha h >= 0); enforces joint, torque and
   collision constraints without retraining the policy.
3. Force-torque monitoring: abort or switch to compliant hold when contact forces exceed a task
   threshold; particularly relevant for insertion/assembly.
4. Watchdog: heartbeat between policy server and robot client; if no fresh action arrives within
   T_wd (typically a few control periods, general practice) or the queue empties, hand over to
   the fallback controller (hold position with damping, or retreat along the last safe path).
5. Safe-stoppable envelope: keep the state in the set from which the fallback controller can
   reach the minimum-risk condition (the humanoid paper formalizes this; for arms it is
   "decelerate to zero velocity without collision").
6. Hardware safety PLC / E-stop chain, independent of any software above. Collaborative
   operation modes and biomechanical force/pressure limits come from ISO 10218 / ISO/TS 15066
   (not fetched in this research; see uncertainties).

### 3.9 MLOps for robot policies

- **Model registry** (MLflow-style aliases: candidate, canary, stable): every artifact records
  code commit, dataset version hash, normalization stats, training config, sim-eval scores,
  export engine hashes per hardware target. Promotion and rollback are metadata operations.
- **Dataset versioning:** immutable dataset snapshots addressed by content hash (DVC- or
  lakeFS-style; not fetched, general knowledge); the training job pins a snapshot id; the
  registry links model -> dataset -> episodes -> raw MCAP files, so a bad episode can be traced
  to every model trained on it.
- **CI for policies:** (a) unit tests for data transforms, normalization, chunk assembly,
  safety clamps; (b) export-equivalence test (PyTorch vs ONNX vs TensorRT action MSE below a
  tolerance); (c) smoke sim eval on every PR (few tasks, fixed seeds, ~10 episodes each);
  (d) nightly full sim suite with fixed seeds and a Wilson-CI regression gate (fail if the new
  lower bound is below the stable policy's point estimate, or use a paired test on identical
  seeds); (e) hardware-in-the-loop on one cell before promotion to canary.
- **Rollout:** shadow mode first (new policy receives live observations, its actions are logged
  and compared to the executing policy, never executed); then canary on 1 robot/cell for a
  defined number of episodes with STEP-style stopping; then staged fleet rollout with
  auto-rollback on success-rate, latency p99, safety-filter activation rate, queue-empty rate.
- **Telemetry:** per-episode records (policy id, dataset id, IC id, success, rubric, completion
  time, interventions), inference latency histograms (p50/p95/p99), queue depth, network RTT,
  safety-filter activations, peak forces; per-day success-rate control charts; drift detectors on
  image embeddings (lighting, camera shift) and on the action distribution.
- **Closing the loop:** flagged failures and interventions are routed back to the data pipeline
  as candidate DAgger/correction data; the data-valuation stage decides what to keep.

### 3.10 Data-pipeline infrastructure

Raw robot logs (MCAP: cameras, joints at up to 200 Hz, F/T, events) -> upload agent -> object
storage (S3-compatible; on-prem MinIO is common; unverified for Agile Robots) -> ingestion job
validates schema, timestamps, calibration, and writes LeRobotDataset v3 shards (Parquet +
MP4 + meta) -> catalog tables (Parquet or Iceberg/Delta) hold per-episode metadata, quality
scores, embeddings and labels -> Ray Data jobs do distributed video decode, embedding, dedup,
curation -> training reads shards directly or streams. Orchestration with Airflow/Prefect/Flyte;
message queue (Kafka/NATS/Redis streams, general practice) for upload and job events. Labelling:
automated (VLM success/rubric labels as in AutoEval, tracking/segmentation models) plus human
rubric review in Foxglove or a labelling tool; store labels as versioned columns, never overwrite.

### 3.11 Production Python expectations

pyproject.toml as the single config; uv with a committed lockfile; Ruff for lint + format;
mypy or pyright in strict mode on public modules; typed configs (dataclasses/pydantic); pytest
with fixtures, parametrization and property tests for transforms; structured logging with ids
(episode, policy, chunk); profiling with py-spy (sampling, production-safe), cProfile,
line_profiler, torch.profiler and nsys for GPU; asyncio for I/O-bound servers (camera streams,
gRPC/websocket handlers) with CPU-heavy work in processes or C++; C++ bindings via pybind11 or
nanobind for hot loops (1 kHz interpolation, F/T filtering, IK) with zero-copy NumPy views;
shared memory or Arrow for inter-process frames; packaging as wheels with pinned CUDA/TRT ABI.

---

## 4. Numbers worth remembering

| Quantity | Value | Source |
|---|---|---|
| Wilson 95 % CI, 16/20 = 80 % | 0.58-0.92 | computed |
| Wilson 95 % CI, 40/50 = 80 % | 0.67-0.89 | computed |
| Wilson 95 % CI, 80/100 = 80 % | 0.71-0.87 | computed |
| Wilson half-width at p = 0.8: n = 10/30/50/100/200 | 0.23/0.14/0.11/0.08/0.055 | computed |
| Clopper-Pearson lower bound, 20/20 successes | 0.83 | computed |
| Rule of three, 0 failures in n | failure prob <= 3/n | textbook |
| P(11/17 > 15/18), uniform prior | 0.112 (paper says about 11 %) | Kress-Gazit; computed |
| P(45/50 > 40/50), uniform prior | 0.914 | computed |
| n per arm, 60 % vs 80 %, alpha 0.05, power 0.8 | about 81 | computed |
| n per arm, 80 % vs 90 % | about 199 | computed |
| TRI LBM real trials / sim rollouts | 1,800 / >47,000; 50 real and 200 sim per task-policy-condition | arXiv 2507.05331 |
| TRI LBM data efficiency after finetuning | <30 % of from-scratch data; 15 % on SetBreakfastTable | arXiv 2507.05331 |
| STEP trial savings | up to 32 % vs baselines | arXiv 2503.10966 |
| SureSim hardware savings | 20-25 % | arXiv 2510.04354 |
| SIMPLER paired episodes | about 1,500; 2 embodiments | simpler-env.github.io |
| AutoEval vs human | Pearson 0.942, MMRV 0.015, >99 % less human time, 850 episodes/24 h | arXiv 2503.24278 |
| AutoEval success classifier | PaliGemma, about 1,000 labelled images/task, >95 % | arXiv 2503.24278 |
| RoboArena | 7 institutions, 7 policies, >600 pairwise episodes (4,284 total), converges at about 100 comparisons | arXiv 2506.18123 |
| LIBERO protocol | 4 suites x 10 tasks; 50 rollouts/task common | arXiv 2510.03827 and others |
| LIBERO-PRO collapse | >90 % -> 0.0 % under perturbation | arXiv 2510.03827 |
| RoboCasa365 | 365 tasks, 2,500 kitchens, >600 h human + >1,600 h synthetic | arXiv 2603.04356 |
| pi0.5 remote inference breakdown | 139 ms mobile (97 model + 21 net + 11 resize + 9.7 other); 108 ms static | pi.website RTC |
| pi0.5 chunk | H = 50 at 50 Hz = 1 s; n = 5 flow steps | arXiv 2506.07339 |
| RTC guidance clip | beta = 5 | arXiv 2506.07339 |
| RTC throughput vs sync at +200 ms | 1.0 vs 0.2 tasks/min | pi.website RTC |
| LeRobot async defaults | actions_per_chunk 50; g = 0.7 default, 0.5-0.6 recommended; about 2x faster completion | HF docs/blog |
| LeRobot memory | pi0 14 GB; SmolVLA about 2 GB | HF docs |
| pi0.5 on Jetson Thor | 132 ms BF16 -> 54 ms FP8 -> 49 ms FP8+NVFP4 (2.7x), horizon 10 | Jetson AI Lab |
| pi0.5 on Thor / RTX 5090 (custom kernels) | 44 ms (23 Hz) / 17.6 ms (57 Hz) | NVIDIA forum |
| GR00T DiT head PyTorch -> TRT | Orin 300 -> 173 ms; RTX 4090 82 -> 43 ms; H100 77 -> 36 ms | GR00T docs |
| LiteVLA-Edge on Orin | 256M params, 4-bit, 150.5 ms, 6.6 Hz | arXiv 2603.03380 |
| TensorRT engine build (pi0.5) | 10-30 min, per GPU arch and TRT version | Jetson AI Lab |
| Canary stages | 1 % (>=10 min) -> 5 % -> 25-50 % -> 100 % | MLflow |
| Canary rollback triggers | error +1 pt, p99 latency +20 %, eval score -5 % | MLflow |
| LeRobot v3 change | many episodes per Parquet/MP4 file; v2 = one file per episode | HF blog |
| MCAP joint logging | up to 200 Hz plus multiple cameras | Trossen guide |

---

## 5. Interview questions with answer hints

1. **You ran 20 trials each and got 16/20 vs 13/20. Is the first policy better?**
   Hint: Wilson CIs 0.58-0.92 vs 0.43-0.84 overlap heavily; posterior P(A > B) is roughly 0.85
   with a uniform prior. Not a conclusion; propose paired trials on shared ICs and a sequential
   test (STEP), and estimate that a 15-point gap needs on the order of 80-100 trials per arm.
2. **Design a real-world evaluation protocol for a new insertion policy before it replaces the
   deployed one.** Hint: define success + rubric, N_IC layouts with image overlays, blind A/B
   with randomized order in bundles, 50 trials per condition or STEP stopping, in-distribution
   plus declared shifts, completion time and peak force as secondary metrics, failure taxonomy,
   full logging; decide a promotion rule in advance.
3. **Why is Wald's interval wrong for success rates and what do you use?** Hint: exceeds [0,1],
   zero width at 0 or 100 %; use Wilson or Clopper-Pearson, or a Beta posterior.
4. **Explain the rule of three.** Hint: 0 failures in n trials gives a 95 % upper bound of about
   3/n on the failure probability; 30 clean trials still allow a 10 % failure rate.
5. **What is p-hacking in robot evaluation and how does STEP avoid it?** Hint: stopping a
   fixed-sample test when it looks good inflates Type-I error; sequential tests pre-allocate error
   across looks so stopping early is valid; STEP reports up to 32 % fewer trials.
6. **How would you make a simulator a trustworthy proxy for real success?** Hint: SIMPLER visual
   matching + system identification, validate with paired sim/real episodes, report MMRV and
   Pearson r, then use prediction-powered inference (SureSim) to get real-world CIs from mostly
   sim trials.
7. **Write MMRV in words and explain what it captures that Pearson r does not.** Hint: average
   over policies of the worst margin-weighted rank flip; Pearson can be high while the top-2
   ordering is wrong.
8. **A VLA scores 95 % on LIBERO. What do you tell the team?** Hint: LIBERO-PRO shows collapse to
   0 % under object/instruction/layout perturbation; insist on held-out ICs, paraphrases and
   distractors before believing generalization.
9. **How would you build an automated evaluation cell?** Hint: AutoEval pattern: job queue,
   policy served at an IP, VLM success classifier trained on about 1,000 images per task and
   validated >95 %, learned/scripted reset >95 %, video reports; version the classifier and
   reset policy like models; measure agreement with humans (Pearson 0.94 reported).
10. **When would you use pairwise preference ranking instead of success rates?** Hint: many
    heterogeneous tasks and sites; RoboArena's task-aware Bradley-Terry converges in about 100
    comparisons and captures quality differences that binary success misses.
11. **Give the latency budget for a 30 Hz policy loop with a 120 ms model.** Hint: cannot run
    synchronously; chunk with H = 30-50, async with g such that g H dt covers 120 ms + network
    (about 20 ms) + serialization, or RTC with d = floor(0.12/0.033) = 3 frozen actions.
12. **Explain temporal ensembling and its failure mode.** Hint: exponential weights over
    overlapping chunk predictions, w_i = exp(-m i); averages across modes and can slow reaction,
    and the RTC paper reports protective stops at high delay.
13. **Explain RTC in one minute.** Hint: generate the next chunk during execution; freeze the
    first d actions; inpaint the rest with an exponentially decaying soft mask via guidance on
    the flow velocity, clipped at beta = 5; no retraining; flat throughput up to +200 ms.
14. **What does chunk_size_threshold do in LeRobot async and how do you tune it?** Hint: fraction
    g of the chunk below which a new observation is sent; 0 -> synchronous, 1 -> every step;
    docs recommend 0.5-0.6; plot queue size and lower fps if the queue empties.
15. **Walk through exporting a policy to a Jetson.** Hint: SafeTensors -> ONNX (pinned opset,
    dynamic axes, normalization handled explicitly) -> TensorRT engine per device/TRT version
    (10-30 min) -> CUDA graphs; BF16 first, FP8/NVFP4 where supported; equivalence tests on
    action MSE and sim success; expect 1.7-2.7x speedups (GR00T Orin 300 -> 173 ms, pi0.5 Thor
    132 -> 49 ms).
16. **Which components would you keep in PyTorch on an Orin and why?** Hint: GR00T docs export
    only the DiT head because TRT 10.3 on Orin cannot build the backbone; measure end-to-end.
17. **Edge vs remote inference: how do you decide?** Hint: on-device removes 10-20 ms LAN and
    network failure modes but limits model size (Orin runs 256M 4-bit at 6.6 Hz; Thor runs pi0.5
    at 23 Hz); remote allows bigger models but needs watchdogs, and pickle-over-gRPC servers
    must never be exposed (CVE-2026-25874).
18. **Describe your safety layering for a learned policy on a cobot arm.** Hint: clamps and rate
    limits, CBF-QP filter for joint/torque/collision constraints, F/T thresholds, heartbeat
    watchdog with fallback safe-stop, hardware E-stop; the policy is never the last line.
19. **What is a safe-stoppable envelope?** Hint: set of states from which the fallback controller
    reaches a minimum-risk condition without collision or limit violation; monitor it at runtime.
20. **How do you regression-test a policy in CI?** Hint: unit tests for transforms and clamps,
    export-equivalence tests, PR smoke sim eval with fixed seeds, nightly full sim suite with a
    paired or Wilson-CI gate against the stable policy, HIL cell before canary.
21. **What is shadow mode for a robot and what do you measure?** Hint: new policy consumes live
    observations, actions logged not executed; compare chunk divergence, predicted safety-filter
    activations, latency; cheap early warning before canary.
22. **Design a canary rollout for a fleet of assembly cells.** Hint: 1 cell -> few cells ->
    all; soak by episodes not minutes; STEP-style stopping; auto-rollback on success-rate lower
    bound, p99 latency, safety-filter rate; rollback is a registry alias change.
23. **What must a model-registry entry contain for a robot policy?** Hint: code commit, dataset
    snapshot hash, normalization stats, training config, sim/real eval with CIs, export engine
    hashes per hardware, safety-limit config, approval record.
24. **How do you detect drift in production?** Hint: image-embedding shift (lighting, camera
    move), action-distribution shift, success-rate control charts per cell, safety-filter and
    queue-empty rates, intervention counts; route flagged episodes back into curation.
25. **Why did LeRobot move from one file per episode to chunked shards?** Hint: filesystem and
    hub limits at millions of episodes; v3 concatenates episodes into Parquet + MP4 with offsets
    in meta/, enabling streaming.
26. **MCAP vs Parquet: where does each live in your pipeline?** Hint: MCAP for raw multimodal
    time-indexed logs (fast seeking, fleet upload), Parquet/LeRobot v3 for curated training
    shards and catalog tables; Ray Data for the conversion and embedding jobs.
27. **Airflow, Prefect or Flyte for the data-to-model pipeline?** Hint: Flyte if Kubernetes-native
    with typed, cached, multi-team tasks; Prefect for a small Python-strong team; Airflow if a
    mature batch-ETL ecosystem already exists; keep DAG code testable either way.
28. **What does "production-grade Python" mean to you?** Hint: pyproject + uv lockfile, Ruff,
    strict typing on public APIs, pytest with property tests, structured logging, py-spy
    profiling, asyncio only for I/O, C++ via nanobind/pybind11 for kHz loops with zero-copy.
29. **A decision at collection time hurt evaluation: give an example.** Hint: collecting demos
    only from a fixed layout produced a policy that memorizes (LIBERO-PRO effect); evaluation on
    training ICs looked great, canary on shifted layouts failed; fix = IC randomization at
    collection plus held-out IC sets at evaluation.
30. **How many real trials would you budget to show a new policy is at least 10 points better
    than an 80 % baseline?** Hint: about 200 per arm for a fixed test at 80 % power; STEP or
    paired designs can cut that by roughly a third; use sim + prediction-powered inference to
    pre-screen.

---

## 6. Sources

- https://arxiv.org/abs/2409.09491 (Kress-Gazit et al., best practices)
- https://arxiv.org/html/2507.05331v1 and https://toyotaresearchinstitute.github.io/lbm1/ (TRI LBM)
- https://arxiv.org/abs/2503.10966 (STEP)
- https://medium.com/toyotaresearch/statistical-thinking-for-robot-policy-evaluation-from-rigorous-a-b-testing-to-effective-0ae886fbd68d (TRI Medium, not fetched)
- https://arxiv.org/abs/2510.04354 (SureSim)
- https://simpler-env.github.io/ and https://arxiv.org/abs/2405.05941 (SIMPLER)
- https://arxiv.org/html/2503.24278 and https://proceedings.mlr.press/v305/zhou25a.html (AutoEval)
- https://arxiv.org/abs/2506.18123 and https://proceedings.mlr.press/v305/atreya25a.html (RoboArena)
- https://arxiv.org/abs/2510.03827 (LIBERO-PRO)
- https://arxiv.org/abs/2603.04356 (RoboCasa365)
- https://www.roboticsproceedings.org/rss19/p016.pdf (ACT / ALOHA)
- https://www.pi.website/research/real_time_chunking and https://arxiv.org/html/2506.07339 (RTC)
- https://huggingface.co/docs/lerobot/en/async and https://huggingface.co/blog/async-robot-inference (LeRobot async)
- https://github.com/huggingface/lerobot/issues/3047 (pickle RCE issue)
- https://github.com/Physical-Intelligence/openpi/blob/main/docs/remote_inference.md (openpi)
- https://www.jetson-ai-lab.com/tutorials/openpi_on_thor/ (pi0.5 on Thor)
- https://forums.developer.nvidia.com/t/real-time-inference-on-thor-rtx-pi0-5-gr00t-n1-6-1-7-thor-23-hz-rtx-5090-50-80hz/368788
- https://nvidia-isaac-gr00t.mintlify.app/deployment/tensorrt (GR00T TensorRT)
- https://arxiv.org/html/2603.03380v1 (LiteVLA-Edge)
- https://www.collabora.com/news-and-blog/blog/2024/12/19/faster-inference-torch.compile-vs-tensorrt/
- https://arxiv.org/abs/2607.14488 (CBF-QP safety filter)
- https://arxiv.org/html/2603.22703 (safe-stoppability)
- https://mlflow.org/articles/what-is-canary-deployment-ai (canary)
- https://huggingface.co/blog/lerobot-datasets-v3 (LeRobotDataset v3)
- https://www.kindly.fyi/blog/importing-and-exporting-robot-datasets-lerobot-v3-rlds-open-x-embodiment (RLDS round trip)
- https://foxglove.dev/robotics/rviz-vs-foxglove-vs-rerun and https://www.trossenrobotics.com/post/robotics-data-pipeline-tools-mcap-vs-lerobot-vs-openpi (MCAP)
- https://docs.ray.io/en/latest/data/data.html (Ray Data)
- https://mlai.qa/blog/prefect-vs-metaflow-vs-flyte-vs-airflow-mlops-2026/ (orchestration)
- https://www.kdnuggets.com/python-project-setup-2026-uv-ruff-ty-polars (Python tooling)

---

## 7. Uncertainties and things that could not be verified

- The TRI Medium post returned HTTP 403; its content is represented only through search
  snippets and the LBM paper, which describe the same method (STEP, blind A/B).
- RoboArena reports ">600 pairwise episodes" in the abstract and 4,284 episodes in the HTML
  body; both are quoted. The exact Bradley-Terry extension formula is paraphrased from the
  fetched summary and should be checked against Appendix B before quoting verbatim.
- The MMRV formula is written from the SIMPLER paper as recalled and matches the fetched
  description (margin-weighted rank violations, per-policy max, mean over policies); verify the
  exact indicator form before use in a slide.
- ACT chunk size k = 100 at 50 Hz and the m = 0.01 default for temporal ensembling are from
  memory of the ACT paper, not re-fetched; the weight formula itself is confirmed by two
  secondary sources.
- LIBERO protocol: sources disagree between 50 rollouts per task and 10 seeds per task (100 per
  suite); both conventions exist in the literature.
- NVIDIA forum Thor/RTX 5090 numbers do not state precision or whether preprocessing is
  included; treat as best-case kernel timings.
- ISO 10218 / ISO/TS 15066 details (collaborative modes, force/pressure limits) could not be
  fetched (403); mentioned as general knowledge only, no numeric limits quoted.
- lakeFS and DVC pages could not be fetched; dataset-versioning descriptions are general
  knowledge and are labelled as such.
- Low-level controller rates (500-1,000 Hz), watchdog timeouts, and message-queue choices are
  general engineering practice, not sourced to a specific vendor document.
- Nothing in this note asserts any fact about Agile Robots' internal stack; the assembly and
  force-torque emphasis is an inference from the job description and must be labelled
  "unverified" if used in the simulation.
