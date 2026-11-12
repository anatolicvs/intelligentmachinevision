# 02 - Harvested Interview Questions for Senior Robot Learning / Embodied AI Roles

Research note for the Agile Robots "Senior Robotic Learning Engineer" interview simulation.
Scope: real interview questions and loop structures reported for robot-learning, robotics-ML,
embodied-AI, ML-engineering and data-engineering roles at Skild AI, Tesla (Optimus / Autopilot),
Figure AI, Physical Intelligence, NVIDIA (GEAR / Isaac), Waymo, Google DeepMind, Covariant,
Intrinsic, Boston Dynamics / RAI Institute, Agile Robots and general senior ML loops.
Method: 30 web searches (varied phrasing, several with "2025"/"2026"), 17 pages fetched in full;
Glassdoor, techinterview.net and dataford pages returned HTTP 403/429, so their content is taken
from search-result snippets only and is marked "(snippet)". Everything not directly quoted from a
source is marked "derived" (written by us from the job description plus course material).
Date of research: 2026-09-07.

Cross-reference: evaluation statistics and deployment numbers are consistent with
`07_evaluation_deployment_mlops.md` (Wilson CI for 16/20 successes = 58-92 %; pi0.5 inference
about 97 ms on a data-center GPU).

---

## 1. Executive summary (10 bullets)

1. **The senior loop is remarkably uniform across companies:** recruiter screen (30 min) ->
   technical phone screen (45-60 min) -> 4-6 onsite rounds of 45-60 min each (coding, ML coding,
   ML system design, project deep-dive, 1-2 behavioural/leadership) -> debrief with leveling
   decided at the end. Waymo, NVIDIA, Skild AI, Intrinsic and Covariant all fit this template;
   total time 2-8 weeks (Figure ~2 weeks, Waymo 4-6, Tesla 4-8, DeepMind 6-7, RAI Institute ~71 days).
2. **Robot-learning companies ask scenario questions, not textbook quizzes.** Skild AI's published
   prompts are the best public sample: "10,000 h teleop + 100 h real rollouts -> one policy",
   "BC compounds errors: what does DAgger fix and not fix", "quadruped on ice it never saw in sim",
   "world model vs policy", "sparse reward before reward shaping".
3. **The project deep-dive is the deciding round.** Skild says it "separates mid candidates and
   strong ones"; NVIDIA weights the project portfolio at 17 % and system design at 25 %; Boston
   Dynamics runs a 4-hour onsite around a project presentation plus two live-coding sessions.
4. **Rubric language recurs:** "ownership" (Amazon, NVIDIA "depth of ownership - having actually
   driven a research arc end-to-end"), "impact" ("quantify impact", "high-impact, long-duration
   projects"), "systems thinking" / "scope" ("define the problem, not just solve the one handed to
   you"), "trade-offs defended against workload and business constraints", "production readiness".
5. **Senior vs staff differ by scope, not by round count.** Senior = "complete production
   service", converts vague requirements into SLOs, proposes a safe phased rollout. Staff =
   "platform, domain or multi-team capability", "challenges the boundary and identifies the
   highest-leverage problem", plans migration/adoption. This maps directly to the Agile Robots JD
   ("own how collection ... evaluation fit together", "prioritize engineering investment").
6. **ML coding is NumPy-first:** Waymo (tokenise 3-D trajectories with NumPy and predict the next
   step; batch-norm in NumPy), Tesla (vectorised Conv2D, attention with backward pass, suffix sums
   over waypoints), Skild (discounted return in one reverse pass, O(n)). Coding is "Google-style:
   one harder question rather than two simpler ones" (Waymo).
7. **Data is the interview theme of 2025-2026.** The Label Studio survey of 1,228 VLA papers states
   "data, not architecture, not compute, is the binding constraint"; interviewers ask about
   diversity vs volume (marginal value of episodes falls after ~500-1,000 demos per task), failure
   data, language relabelling, coresets (5 % coreset recovers 85-90 %) and data poisoning (0.31 %
   corrupted episodes -> 98-99 % backdoor success).
8. **Evaluation rigour is tested explicitly:** NVIDIA asks "design an evaluation protocol that
   doesn't get gamed by your own training-time choices"; Pinterest-style "accuracy is low, what
   do you do first"; the strong answer cites confidence intervals, blind A/B and failure taxonomies.
9. **Deployment questions come with numbers attached:** "multi-modal policy on Jetson AGX, 10 ms
   end-to-end at 20 Hz sensor updates", "22 M-parameter ViT at 30 FPS within a 50 ms budget";
   strong answers talk TensorRT/INT8, asynchronous action chunk execution, watchdogs and canaries.
10. **Agile Robots-specific data is thin and third-party only:** Glassdoor snippets report "straight
    technical interview, no HR first", "technical questions about robotics and Python", average
    26 days, difficulty 2.9/5, 44 % positive; Indeed reports ~2 weeks and "easy". Treat as
    unverified anecdotes; the simulation should rely on the JD, not on these.

---

## 2. Key facts with source URLs

**Loop structures (senior level)**

- Skild AI (robot-learning + infra tracks): recruiter screen 30 min ("why robotics, why Skild,
  which track"), technical phone screen 45-60 min, 60-min problem session in shared doc, coding
  45-60 min, project talk 45-60 min, design/infra round 60 min, team + leadership chats 30-45 min
  each. Taste bar: "whether the thing works and whether you can say precisely why".
  https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/
- Waymo (senior/staff ML): recruiter screen, medium-to-hard coding screen, recruiter prep call,
  final loop 5-6 rounds of 45-60 min (coding, ML coding, ML system design, two behavioural, one
  leadership-focused); 4-6 weeks; "loop is the same for senior and staff, leveling decided at the
  end"; staff requires "leadership on high-impact, long-duration projects involving cross-team
  coordination". https://www.tryexponent.com/blog/waymo-interview-process and
  https://www.tryexponent.com/blog/machine-learning-interview-guide
- NVIDIA ML engineer: online assessment 60-90 min, ML depth rounds 45-60 min, project portfolio
  deep-dive 60 min (panel), system design 45-60 min, values 45 min; 4-6 weeks (up to 10). Weights:
  ML depth 25 %, system design 25 %, coding 17 %, portfolio 17 %, behavioural 17 %.
  https://www.interview101.com/interviews/nvidia/machine-learning-engineer
- NVIDIA research scientist: 8 rounds incl. research talk; criteria "depth of ownership",
  "demo/prototype mindset", "intellectual honesty about limitations".
  https://www.cleverprep.com/companies/nvidia/research-scientist
- Intrinsic (ML roles): screen 30-45 min, technical 60, ML deep dive 60 (model evaluation,
  production challenges), system design 60, research discussion 45-60; STAR answers 60-90 s with
  metrics. https://scoutify.com/companies/intrinsicrobotics/interview/
- Covariant: recruiter call, director interview, "LC medium tech screen followed by three on site
  interviews with practice case study and debugging session"; "really into imitation learning ...
  ML models are very simple, so domain questions lean towards simple practical solutions".
  https://www.teamblind.com/post/interview-at-covariant-ai-THkQP2O0 ; Glassdoor snippet: system
  design 45 min + problem-solving coding 45 min, "write code for a robot cell with multiple
  conveyors". https://www.glassdoor.com/Interview/covariant-ai-Interview-Questions-E2594976.htm
- Boston Dynamics (snippet): HR screen, hiring-manager call (behavioural + light technical),
  4-hour onsite with project presentation and two live-coding interviews; difficulty 3.3/5, 21
  days. https://www.glassdoor.com/Interview/Boston-Dynamics-Software-Engineer-Interview-Questions-EI_IE261553.0,15_KO16,33.htm
- RAI Institute (snippet): average 71 days, difficulty 2.25/5.
  https://www.glassdoor.com/Interview/Boston-Dynamics-AI-Institute-Interview-Questions-E8742645.htm
- Google DeepMind research engineer (snippet): recruiter call (research vs applied track), hiring
  manager, 2-3 skills calls with peers, behavioural with people partner; 6-7 weeks; presentation
  plus "textbook-like quizzes" (random variable, float storage, encapsulation, linked lists).
  https://igotanoffer.com/en/advice/google-deepmind-research-engineer-interview
- Tesla (snippet): 5-6 rounds over 4-8 weeks; Glassdoor difficulty 3.9/5.
  https://www.finalroundai.com/blog/tesla-interview-process
- Figure AI (snippet): ~2 weeks, "feedback given immediately", staff engineers from "Never Fall"
  and integration teams; topics: actuators/motors (uncalibrated motor swap), sim-to-real, ACT,
  real-time control loops; difficulty 4/5. https://www.glassdoor.com/Interview/Figure-AI-Robotic-Engineer-Interview-Questions-EI_IE9642582.0,9_KO10,26.htm
- Agile Robots (Germany) (snippet, third-party): "straight technical interview", "technical
  questions about robotics and python", background vs position; 9 reported interviews, 26 days,
  difficulty 2.9/5, 44.4 % positive.
  https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm ;
  Indeed: 3 reviews, "easy", ~2 weeks. https://de.indeed.com/cmp/Agile-Robots-Se/interviews

**Rubric language**

- Five stable system-design dimensions: problem framing, architecture coherence, depth and
  trade-offs, production readiness, "ownership through communication". Senior: "converts vague
  requirements into workloads and SLOs", "defines degradation, recovery, observability, and
  operational ownership", "proposes a safe phased rollout". Staff: "challenges the boundary and
  identifies the highest-leverage problem", "balances technical, product, organizational, and
  multi-year costs", "plans migration, adoption, ownership, and evolution".
  https://prachub.com/resources/system-design-interview-rubric-by-level-mid-level-vs-senior-vs-staff
- Staff interviews: "define the problem, not just solve the one handed to them", "navigate
  ambiguity and drive alignment", "quantify impact", "turn complexity into a direction other
  people can follow". https://igotanoffer.com/en/advice/staff-software-engineer-interview
- Amazon: "Ownership" and "Deliver Results" dominate engineering loops; bar rises at L6+
  ("broader scope of impact", "company-wide thinking").
  https://www.tryexponent.com/blog/amazon-leadership-principles-interview
- ML system design: "structured reasoning and clear tradeoffs rather than one correct
  architecture"; strong candidate "scopes the problem, starts simple, justifies each choice
  against latency, cost, and data constraints"; 6 steps of ~8 min in 45-55 min.
  https://www.tryexponent.com/blog/machine-learning-system-design-interview-guide
- "Treat the loop as five separate exams, not one ... 'I'd use a transformer here' is a great
  answer in the breadth round and a red flag in the system-design round".
  https://grokkingml.com/ml-interview-formats.html

**Domain numbers used in questions**

- pi0: about 10,000 h of robot data, 7 robot configurations, 68 tasks; 903 M timesteps of which
  9.1 % open-source (OXE); pre-training then post-training on curated data.
  https://www.pi.website/download/pi0.pdf (numbers via https://blog.phospho.ai/understanding-p0-by-physical-intelligence-a-vision-language-action-flow-model-for-general-robot-control/)
- Teleoperation throughput (episodes/hour): ALOHA 2 10-30, UMI 20-60, VR rigs 10-25,
  exoskeletons 5-15; hardware: ALOHA 2 ~$15-20 k, UMI ~$500 rig, Quest 3 rig ~$500, Vision Pro
  rig ~$3.5 k. Datasets: OXE ~1 M+ episodes / 22+ robot types, DROID ~76 k, BridgeData V2 ~60 k,
  RH20T ~110 k. "Marginal value of additional episodes declines sharply once a dataset covers a
  task at roughly 500-1,000 demonstrations, while the marginal value of new task types remains
  high." https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/
- VLA data survey: 1,228 papers (Feb 2023-Jun 2026); LIBERO in >300 papers; LIBERO-PRO scores
  drop "from ~95 % to below 30 %" under perturbation; 5 % coreset recovers 85-90 %; 0.31 % corrupted
  episodes -> 98-99 % backdoor success; instruction augmentation moved one task 0 % -> 90 %.
  https://labelstud.io/blog/vla-robot-data-problem/
- Skild AI reported $1.4 B round (Jan 2026) at $14 B valuation (as stated by techinterview.org;
  unverified here). Dyna Robotics DYNA-2 reported pre-trained on >1,000,000 h of egocentric
  human video with no robot data (snippet; unverified).

---

## 3. Concepts explained (what a strong answer must contain)

### 3.1 Behaviour cloning, covariate shift and DAgger
BC minimises the supervised loss on expert state-action pairs, e.g.
`min_theta E_{(s,a)~D}[ -log pi_theta(a|s) ]` (or an L2/L1 loss on continuous actions).
At test time the policy's own small errors move it into states the expert never visited; the
per-step error eps then compounds: Ross & Bagnell (2010) bound BC's cost by `O(eps * T^2)` over
horizon T, whereas an interactive method achieves `O(eps * T)`. DAgger: roll out
`pi_i = beta_i * pi* + (1 - beta_i) * pi_hat_i`, ask the expert to relabel visited states,
aggregate `D <- D U {(s, pi*(s))}`, retrain. What DAgger fixes: the state-distribution mismatch.
What it does not fix: a sub-optimal or inconsistent expert, multimodal demonstrations, the cost
of an on-call expert, and it can be unsafe to roll out a bad policy on hardware.

### 3.2 Action chunking and temporal ensembling
Predict `a_{t:t+k}` from `o_t`, execute the first h <= k actions, replan. Fewer decisions per
episode shrink the effective horizon (less compounding) and handle non-Markovian pauses in human
demos. ACT's temporal ensemble averages overlapping predictions with `w_i = exp(-m * i)` (w_0 =
oldest prediction). Trade-off: reactivity and jerk at chunk boundaries; real-time variants execute
chunks asynchronously so inference latency is hidden.

### 3.3 Policy gradient, PPO, GAE
Policy gradient: `grad J = E[ grad log pi_theta(a|s) * A(s,a) ]`.
PPO clipped objective with ratio `r_t = pi_theta(a_t|s_t) / pi_theta_old(a_t|s_t)`:
`L_CLIP = E_t[ min( r_t * A_t, clip(r_t, 1-eps, 1+eps) * A_t ) ]`, eps typically 0.1-0.2.
GAE: `A_t = sum_{l>=0} (gamma*lambda)^l * delta_{t+l}` with
`delta_t = r_t + gamma*V(s_{t+1}) - V(s_t)`; lambda trades bias (low) for variance (high).

### 3.4 Off-policy actor-critic (SAC), DQN, deadly triad
SAC maximises `sum_t E[ r(s_t,a_t) + alpha * H(pi(.|s_t)) ]`; soft value
`V(s) = E_{a~pi}[ Q(s,a) - alpha * log pi(a|s) ]`, target `y = r + gamma * V(s')`; alpha is
auto-tuned toward a target entropy. DQN target `y = r + gamma * max_a' Q_target(s',a')` with a
replay buffer and a slowly updated target network. Deadly triad = function approximation +
bootstrapping + off-policy data; mitigations: target networks, replay, clipped double-Q,
gradient clipping, smaller step sizes.

### 3.5 Offline RL choices (BC, TD3+BC, IQL, CQL)
Problem: the max over actions in the Bellman backup exploits Q errors on out-of-distribution
actions. TD3+BC: `pi = argmax E[ lambda * Q(s,pi(s)) - (pi(s) - a)^2 ]`, `lambda = alpha / mean|Q|`,
alpha = 2.5. IQL: fit `V` by expectile regression `L = E[ |tau - 1(u<0)| * u^2 ]`, `u = Q - V`,
tau ~ 0.7-0.9, then advantage-weighted BC `exp(beta * (Q - V))` - never queries unseen actions.
CQL adds a penalty `alpha * E_s[ log sum_a exp Q(s,a) - E_{a~D}[Q(s,a)] ]` that pushes down Q on
non-dataset actions. Partial observability calls for history/frame stacking; a changed controller
means action re-labelling or per-controller normalisation before any offline RL.

### 3.6 Reward shaping and importance sampling
Potential-based shaping `F(s,s') = gamma * Phi(s') - Phi(s)` preserves the optimal policy
(Ng et al. 1999); any other shaping can change the optimum. Importance sampling
`E_p[f] = E_q[ f(x) * p(x)/q(x) ]`; variance explodes when p/q is heavy-tailed, hence weighted or
per-decision IS and clipping (which is exactly why PPO clips).

### 3.7 Domain randomisation, system identification, real-to-sim-to-real
Train `max_theta E_{xi~p(xi)} E_tau[ R ]` over randomised parameters xi (friction, mass, motor
gains, latency, textures, lighting). Adaptive DR widens ranges as competence grows; real rollouts
close the loop by fitting p(xi). Sim breaks first where contact and actuation are modelled worst:
friction cones, compliance, delays, sensor noise. Real-to-sim: scan objects, calibrate cameras and
kinematics, identify contact parameters, then validate with paired sim/real trials (SIMPLER-style
ranking agreement) before trusting sim as an evaluator.

### 3.8 Data valuation
Leave-one-out value `V(D) - V(D \ {i})`; Data Shapley
`phi_i = sum_{S subset D\{i}} |S|! (n-|S|-1)! / n! * [ V(S U {i}) - V(S) ]` (exact is exponential,
use Monte-Carlo/TMC). Influence function (Koh & Liang 2017):
`I(z, z_test) = - grad L(z_test)^T H^-1 grad L(z)`, with H the training Hessian; approximate with
LiSSA/Arnoldi/EK-FAC. Coresets: pick a weighted subset whose gradient/loss approximates the full
set (k-center greedy, submodular facility location, gradient matching). Cheap proxies that
interviewers accept: embedding-space coverage and nearest-neighbour redundancy, per-task counts,
success/failure labels, operator-quality scores, ablations by removing slices.

### 3.9 Evaluation statistics
Success rate is a Bernoulli estimate. Wilson 95 % interval:
`( p + z^2/(2n) +/- z * sqrt( p(1-p)/n + z^2/(4n^2) ) ) / (1 + z^2/n)`, z = 1.96. For 16/20 this
is 58-92 %; for 40/50 it is 67-89 % (matches note 07). Compare policies with paired, blind,
randomised-order trials on matched initial conditions; use Beta posteriors or sequential tests;
keep a failure taxonomy so the number explains itself.

### 3.10 System-design frame for the data-to-model pipeline
Frame the problem (task family, success metric, latency/safety constraints) -> data sources
(teleop, autonomous rollouts, scripted, human video, sim) -> ingestion and schema (episode store,
versioned, time-synchronised) -> curation/valuation -> training (pre-train / post-train) ->
evaluation (sim gate, hardware gate with CIs) -> deployment (export, edge runtime, canary,
monitoring, rollback) -> feedback (fleet data back to collection). A senior answer names the
bottleneck stage, the SLOs and what breaks downstream when an upstream decision changes.

---

## 4. Numbers worth remembering

| Number | Meaning | Source |
|---|---|---|
| 30 / 45-60 / 60 min | recruiter screen / technical rounds / design round durations | Skild, Waymo, NVIDIA guides |
| 4-6 rounds, 45-60 min each | typical onsite loop | Waymo (Exponent), grokkingml |
| 2 wk / 4-6 wk / 4-8 wk / 6-7 wk / 71 d | Figure / Waymo / Tesla / DeepMind / RAI Institute time-to-offer | Glassdoor snippets, Exponent, IGotAnOffer |
| 26 days, 2.9/5, 44.4 % | Agile Robots reported hiring time, difficulty, positive share (third-party) | Glassdoor snippet |
| 25/25/17/17/17 % | NVIDIA MLE weights: ML depth / system design / coding / portfolio / behavioural | interview101 |
| 8 x ~8 min | ML system design steps within 45-55 min | Exponent |
| 60-90 s | recommended STAR answer length with a metric | scoutify (Intrinsic) |
| O(eps T^2) vs O(eps T) | BC vs DAgger cost bounds | Ross & Bagnell 2010/2011 |
| eps = 0.1-0.2 | PPO clip range | index.dev, standard |
| alpha = 2.5 | TD3+BC weight | Fujimoto & Gu 2021 |
| ~10,000 h, 7 configs, 68 tasks, 903 M steps, 9.1 % OXE | pi0 pre-training data | pi0 paper via phospho |
| 10-60 episodes/h | teleop throughput by interface | evsint guide |
| 500-1,000 demos/task | knee of the per-task data curve | evsint guide |
| 5 % coreset -> 85-90 % | data distillation result cited in VLA survey | Label Studio |
| 0.31 % -> 98-99 % | poisoning fraction -> backdoor success | Label Studio |
| ~95 % -> <30 % | LIBERO -> LIBERO-PRO under perturbation | Label Studio (note 07 cites 0 % in a stricter variant) |
| 1,228 papers, 5x YoY | size and growth of VLA literature | Label Studio |
| 16/20 -> 58-92 % | Wilson 95 % CI for 80 % success at n = 20 | note 07, verified by formula |
| 10 ms at 20 Hz; 22 M ViT at 30 FPS in 50 ms | NVIDIA deployment prompts | interview101 |
| ~97 ms | pi0.5 inference on data-center GPU | note 07 |

---

## 5. Harvested and derived interview questions with answer hints

Legend: [H] harvested verbatim or near-verbatim from the cited source; [S] from a search snippet
of a page that could not be fetched; [D] derived by us from the JD and course material.

### A. Imitation learning
1. [H] "Behavior cloning compounds errors at test time. Explain why, and explain what DAgger
   actually fixes and what it doesn't." (Skild) - covariate shift, T^2 vs T bounds, needs an
   interactive expert, does not fix multimodality/expert quality, unsafe rollouts on hardware.
2. [H] "You have 10,000 hours of teleoperation data and 100 hours of real robot rollouts. How do
   you combine them to train one policy?" (Skild) - pre-train on teleop, post-train on rollouts
   with success filtering or advantage weighting (IQL/AWR), reweight mixture, check action-space
   and controller consistency, hold out real-rollout episodes for evaluation.
3. [S] Explain Action Chunking Transformers and why chunking helps. (Figure AI snippet) -
   horizon reduction, non-Markovian demos, temporal ensembling, reactivity trade-off.
4. [D] Diffusion policy vs ACT vs flow-matching heads: when would you pick each? - multimodal
   action distributions, inference steps vs latency (pi0 uses 10 flow steps), training stability.
5. [D] A demonstrator's brake light predicts braking better than the road does. How do you stop the
   policy from learning that? (from "Causal Confusion in Imitation Learning") - history dropout,
   causal masking, interventional data, DAgger.
6. [D] How many demonstrations per task do you need before collecting more is wasteful? -
   500-1,000 knee; diversity of tasks/scenes beats volume; measure with learning curves.
7. [D] Should failed teleop episodes be discarded? - no: recovery segments, failure-aware
   labels, retry-supervised value learning, filtered BC; keep them versioned with a quality label.
8. [D] Goal-conditioned multitask IL (hw3): language vs goal-image conditioning, negative
   transfer, per-task sampling weights, how to detect that language is ignored.
9. [D] Operators differ in style; the policy dithers between modes. Fix? - generative heads,
   operator-ID conditioning, filtering by quality score, larger chunks.
10. [D] RGB vs depth vs point cloud observations for precision assembly - point clouds help
    geometry generalisation, RGB helps texture/semantic cues; calibration burden; cite ablations.

### B. VLA / robot foundation models
11. [D] Walk through pi0's recipe and what each piece buys. - VLM backbone + action expert, flow
    matching, 50 Hz chunks, ~10 k h / 7 configs / 68 tasks, pre-train then post-train.
12. [D] Pre-training vs post-training data: what should differ? - breadth/diversity vs curated
    high-quality fluent demos; mixture weights; avoid over-fitting to the post-training slice.
13. [D] Cross-embodiment training with different action dimensions and control rates. - pad to
    max dimension, per-embodiment normalisation and tokens, resample to a common rate.
14. [H] "Why do VLAs ignore language and how would you test it?" (Label Studio finding) - corrupt
    the instruction and watch outputs; relabel trajectories with diverse language (cheap fix).
15. [D] Discrete action tokens vs continuous heads: trade-offs. - 256-bin discretisation is
    lossy and slow; DCT-style compression; continuous heads need a generative objective.
16. [H] "When would you learn a world model instead of a policy directly, and what does that buy
    you?" (Skild) - planning, eval in imagination, reuse of action-free video; cost = model bias.
17. [D] Adding a force-torque modality to a pre-trained VLA for insertion tasks. - new encoder
    and tokens, aligned logging, curriculum from vision-only, guard against modality collapse.
18. [D] LIBERO scores are 95 %; why do you not trust them? - LIBERO-PRO perturbations collapse
    scores; memorisation; need held-out layouts, objects, instructions.
19. [D] In-context learning from one video (Skild S1 / DYNA-2 claims): what would you verify
    before betting a roadmap on it? - reported, not verified; check retrieval vs weights, failure
    modes, latency, and evaluation independence.

### C. Reinforcement learning
20. [H] "Explain PPO's clipped objective and why it is needed." (index.dev) - ratio, clip,
    min, prevents destructive updates; pair with GAE.
21. [H] On-policy vs off-policy; SAC vs PPO for a real robot. (index.dev) - sample efficiency
    vs stability; SAC's entropy term; PPO with thousands of GPU sim envs.
22. [H] "What is the deadly triad and how do you mitigate it?" (index.dev)
23. [S] Offline grasp policy for Optimus from logs with partial observability and a changed
    controller: BC, IQL, CQL or TD3+BC, and which constraint blocks OOD exploitation?
    (InterviewSense/Tesla snippet) - see 3.5; history encoding; action relabelling first.
24. [H] "Your reward is sparse and the robot never stumbles into success. Walk me through your
    options before you reach for reward shaping." (Skild) - demos + RL (RLPD), HER, curriculum
    and resets, exploration bonuses, sub-goal decomposition, then potential-based shaping.
25. [H] "Design an RL reward for speed limits." (Tesla/PracHub) - potential-based shaping,
    constraint as cost with Lagrangian, avoid reward hacking.
26. [H] "Explain and derive importance sampling estimators." (Tesla/PracHub) - see 3.6.
27. [D] GAE lambda: bias-variance and how you would tune it on a contact-rich task.
28. [D] RL fine-tuning of an IL policy collapses in the first 1,000 steps. Why and what do you
    change? - critic warm-up, KL/BC regulariser, 50/50 offline-online sampling, small LR.
29. [D] When is model-based RL worth it (L12)? - sample cost dominates, planning needed;
    model bias and horizon.

### D. Data collection and teleoperation
30. [D] Design a teleop data-collection system for 50 robots at 10-60 episodes/h each. -
    interface choice, time sync, QA at episode level, storage schema, throughput dashboard.
31. [D] Leader-follower arms vs VR hand tracking vs handheld UMI for force-sensitive assembly.
    - latency, haptic feedback, kinematic mismatch, cost ($500-$20 k), operator fatigue.
32. [D] A million hours of egocentric human video and zero robot data: what can you train? -
    visual/world-model pre-training, hand-to-gripper retargeting, then small robot post-training.
33. [D] Cameras and joint states drift by 40 ms: what breaks and how do you fix it? - chunk
    alignment, hardware timestamps, PTP, per-episode sync checks.
34. [H] Episode-level quality feedback to operators during collection (arXiv 2605.26349) -
    online metrics (smoothness, pauses, success), immediate feedback loops.
35. [D] Storage format for episodes (zarr chunking as in hw3, RLDS/LeRobot): chunk size,
    compression, random access for training, versioning.
36. [H] "Diversified collection protocol was the single most important factor for
    generalization." What do you vary? (survey snippet) - lighting, backgrounds, distractors,
    object instances, initial poses, operators.
37. [D] Bootstrapping with scripted policies and autonomous rollouts: how to keep data quality up.
38. [D] Controller firmware changes mid-project: how does the schema and the dataset survive?

### E. Data curation and valuation
39. [D] Define metrics for diversity, coverage, redundancy and task relevance for a robot
    dataset (JD). - embedding coverage, NN redundancy, per-task/per-scene counts, relevance via
    validation-loss influence.
40. [H] A 5 % coreset recovers 85-90 % of performance: how would you select it? (Label Studio)
    - k-center greedy, submodular, gradient matching; validate by retraining.
41. [D] Influence functions: formula, cost, approximations, and where they mislead.
42. [D] Data Shapley vs leave-one-out vs influence: pick one for a 100 k-episode dataset.
43. [D] Active learning: which 500 episodes do you collect next week? - uncertainty/disagreement
    on rollouts, coverage gaps, failure clusters.
44. [D] Near-duplicate demos inflate metrics: detection and policy.
45. [D] Weighting in-house vs open-source data (pi0: 9.1 % OXE): how to set and test weights.
46. [H] 0.31 % corrupted episodes give a 98-99 % backdoor: how do you verify provenance? (Label
    Studio) - signed episodes, operator IDs, anomaly detection, slice-wise evaluation.
47. [H] "How do you determine criteria for forgetting outdated data, updating models, evaluating
    performance?" (Waymo ML coding) - staleness vs value, hardware-version tags, re-weighting.

### F. Simulation and sim-to-real
48. [H] "Train a quadruped to walk on ice it never saw in simulation. Where does sim-to-real break
    first, and what do you change?" (Skild) - friction/contact, actuator latency; DR on friction,
    system ID, privileged teacher-student, real-world adaptation.
49. [H] Which domain-randomisation parameters, what ranges, and how do you avoid over-
    randomising? (Skild rubric) - list parameters, ADR, measure real transfer per parameter.
50. [D] Real-to-sim-to-real for a new assembly cell: steps and validation.
51. [D] Isaac Sim vs MuJoCo for synthetic data and RL. - GPU-parallel envs and rendering vs
    contact fidelity and speed; MJX; asset pipeline.
52. [D] Procedural task and scene generation: how do you know it improves the real policy?
53. [D] Can sim rank policies for you? - paired sim/real trials, ranking agreement (note 07).
54. [H] "Model other agents in simulation." (Tesla/PracHub) - behaviour models, distributions,
    adversarial cases.
55. [D] Contact model choice for insertion tasks (NVIDIA GEAR simulation role) - soft vs rigid,
    solver iterations, time step.

### G. Evaluation
56. [D] New policy 16/20 vs old 14/20: is it better? - Wilson CI 58-92 %, paired design,
    sequential test, more trials or a Bayesian posterior.
57. [H] "Design an evaluation protocol that doesn't get gamed by your own training-time
    choices." (NVIDIA RS) - held-out tasks/scenes, blind A/B, frozen seeds, pre-registered metric.
58. [D] Blind A/B with matched initial conditions: how do you enforce them on hardware?
59. [D] Build a failure taxonomy that engineers act on.
60. [H] Separate offline metrics from online success and explain how they relate. (buildml)
61. [H] "Your model's accuracy is low. What do you do first?" (Pinterest) - check data and
    labels before the model; slice the error.
62. [H] Debugging a non-converging model (index.dev) - environment, reward scale, gradients.
63. [D] Automated hardware evaluation with a learned success detector: risks and checks.

### H. Deployment and MLOps
64. [H] "Design a real-time inference system for a multi-modal robotics policy ... on Jetson
    AGX ... 10 ms latency end-to-end with 20 Hz sensor updates." (NVIDIA) - TensorRT, INT8,
    pinned memory, async chunk execution, priority threads, watchdog.
65. [H] "22 M-parameter ViT, 30 FPS, 50 ms budget on Jetson AGX: optimisation strategy." (NVIDIA)
66. [H] Canary vs blue-green for a robot fleet. (DataCamp) - one cell first, automatic rollback
    on success-rate drop.
67. [H] Which drift metrics do you monitor for a deployed policy? (DataCamp) - input stats,
    action distributions, safety-filter activations, success control charts.
68. [D] CI/CD for models with hardware-in-the-loop gates.
69. [H] Model versioning, registry and rollback in a shared team. (DataCamp)
70. [D] Safety layer between policy and robot: limits, force thresholds, watchdog.
71. [H] When does a retraining trigger fire automatically? (DataCamp)
72. [H] Edge vs cloud inference trade-offs for robots. (DataCamp)

### I. System design
73. [D] Design the full data-to-model pipeline for a precision-assembly VLA (JD). - see 3.10;
    name the bottleneck and the SLOs.
74. [H] "Design a system to retrieve similar driving scenes from a massive video database" for
    training-set construction. (Waymo) - embeddings, ANN index, metadata filters, dedup.
75. [H] "Design an ML experiment tracking and analysis platform." (Waymo)
76. [H] "Scalable robot fleet training system." (index.dev) - collection on robots, central
    learner, rollout scheduling.
77. [H] Parallel simulation envs with a GPU throughput bottleneck: find and fix it. (Skild infra)
78. [H] Make training runs resumable after node failure. (Skild infra)
79. [S] Design a pick-and-place workcell: sensor suite and layout. (Intrinsic snippet)
80. [S] Write code for a robot cell with multiple conveyors. (Covariant snippet) - state machine,
    timing, fault handling.
81. [D] Where do you spend the next two engineer-quarters: collection, sim, curation or eval?
    - answer with expected model-performance delta per stage (JD prioritisation).

### J. Python and software engineering
82. [H] Discounted return in one reverse pass, O(n). (Skild)
83. [H] "Implement and vectorize NumPy Conv2D"; "Compute Conv2D parameter counts". (Tesla)
84. [H] "Implement batch normalization using NumPy." (Waymo)
85. [H] "Given 3D trajectory data, tokenize positions with numpy and predict next step." (Waymo)
86. [H] "Implement attention and Transformer with backward pass." (Tesla)
87. [H] Debug a memory leak in an RL replay buffer. (index.dev)
88. [H] Handle NaNs in training. (index.dev) - clipping, LR, init, asserts.
89. [H] "Compute suffix sums over waypoints"; "nearest index within threshold after walking
    distances". (Tesla)
90. [H] Priority queue for prioritised replay; ring buffer for trajectories. (index.dev)
91. [D] Production Python expectations: typing, tests, packaging, profiling; when C++ is needed.

### K. Behavioural and leadership
92. [H] "Walk through your most impactful project: technical challenge and team structure?" (Waymo)
93. [H] "Describe conflict with a partner team and the resolution." (Waymo)
94. [H] "Time you convinced someone to change their mind?" (Waymo)
95. [H] "Tell me about a project you owned end-to-end. What were the hardest decisions?" (NVIDIA)
96. [H] "Your initial hypothesis was wrong. How did you investigate and adjust?" (NVIDIA)
97. [H] "Time you had to push back on a request because the work wasn't ready?" (NVIDIA)
98. [H] Balancing technical debt with a deadline. (DataCamp)
99. [H] "Why robotics, why this company, which track fits you?" (Skild recruiter screen)

### L. Cross-team collaboration
100. [H] "Time you worked with an engineering team to translate research into a demo or
     product feature." (NVIDIA)
101. [H] Managing stakeholder expectations when performance misses. (DataCamp)
102. [H] Explain RL to non-technical stakeholders. (index.dev)
103. [S] What happens when a motor is swapped for an uncalibrated one? (Figure AI snippet) -
     data drift, action mismatch, re-identification; talk to hardware team early.
104. [H] Working with junior vs senior engineers. (Waymo)
105. [H] Mentoring interns: what worked and what did not. (NVIDIA)

---

## 6. Sources list

1. https://www.techinterview.org/post/3233477142/skild-ai-interview-guide/
2. https://www.tryexponent.com/blog/waymo-interview-process
3. https://www.tryexponent.com/blog/machine-learning-interview-guide
4. https://www.tryexponent.com/blog/machine-learning-system-design-interview-guide
5. https://grokkingml.com/ml-interview-formats.html
6. https://www.interview101.com/interviews/nvidia/machine-learning-engineer
7. https://www.cleverprep.com/companies/nvidia/research-scientist
8. https://scoutify.com/companies/intrinsicrobotics/interview/
9. https://www.teamblind.com/post/interview-at-covariant-ai-THkQP2O0
10. https://www.teamblind.com/post/how-to-get-into-physical-ai-m0m1dbki
11. https://prachub.com/companies/tesla/positions/machine-learning-engineer
12. https://www.index.dev/interview-questions/reinforcement-learning-engineer
13. https://www.datacamp.com/blog/mlops-interview-questions
14. https://prachub.com/resources/system-design-interview-rubric-by-level-mid-level-vs-senior-vs-staff
15. https://igotanoffer.com/en/advice/staff-software-engineer-interview
16. https://www.tryexponent.com/blog/amazon-leadership-principles-interview
17. https://labelstud.io/blog/vla-robot-data-problem/
18. https://www.evsint.com/embodied-ai-data-collection-teleoperation-sim-to-real-2026/
19. https://www.pi.website/download/pi0.pdf
20. https://blog.phospho.ai/understanding-p0-by-physical-intelligence-a-vision-language-action-flow-model-for-general-robot-control/
21. https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm (snippet only)
22. https://de.indeed.com/cmp/Agile-Robots-Se/interviews (snippet only)
23. https://www.glassdoor.com/Interview/Figure-AI-Robotic-Engineer-Interview-Questions-EI_IE9642582.0,9_KO10,26.htm (snippet only)
24. https://www.glassdoor.com/Interview/covariant-ai-Interview-Questions-E2594976.htm (snippet only)
25. https://www.glassdoor.com/Interview/Boston-Dynamics-Software-Engineer-Interview-Questions-EI_IE261553.0,15_KO16,33.htm (snippet only)
26. https://www.glassdoor.com/Interview/Boston-Dynamics-AI-Institute-Interview-Questions-E8742645.htm (snippet only)
27. https://igotanoffer.com/en/advice/google-deepmind-research-engineer-interview (snippet only)
28. https://www.finalroundai.com/blog/tesla-interview-process (snippet only)
29. https://www.interviewsense.org/opportunities/tesla-data-collection-operator-optimus-full-time-dallas-eiq600/ (snippet only)
30. https://jobs.nvidia.com/careers/job/893379496073 (GEAR simulation role, snippet)
31. https://arxiv.org/pdf/2605.26349 (episode-level teleop data quality feedback)
32. https://arxiv.org/pdf/1905.11979 (Causal Confusion in Imitation Learning)
33. https://arxiv.org/pdf/2412.07057 (interactive IL provably beating BC; T^2 vs T bounds)
34. https://buildml.substack.com/p/data-science-interview-guide-cracking
35. https://www.boardinfinity.com/blog/agile-robots-interview-preparation-guide/ (snippet only; generic)
36. `07_evaluation_deployment_mlops.md` (teammate note; Wilson CI, pi0.5 latency, SIMPLER/LIBERO-PRO)

---

## 7. Uncertainties and things that could not be verified

- **Glassdoor, techinterview.net, dataford, tealhq, nodeflair, interviewquery** all returned
  HTTP 403/429; their content here comes only from search-result snippets and may be paraphrased
  by the search engine. The Figure AI topics (ACT, sim-to-real, uncalibrated motor), the Tesla
  Optimus offline-RL prompt and the Agile Robots anecdotes are therefore "reported, not read".
- **Agile Robots interview facts** (no HR first, 26 days, 2.9/5, 44.4 % positive, Indeed "easy",
  ~2 weeks, "ownership, communication, curiosity, team fit" from boardinfinity) are third-party,
  small-sample (3-9 reviews) and partly generic SEO content. The DLR spin-off / founded-2018
  claim appeared in a search summary and should be confirmed by the company research note before
  use in the simulation. No kununu content was found.
- **Physical Intelligence, 1X, Apptronik, Agility, Franka, Dyna, Google DeepMind robotics** have
  no publicly harvestable interview question banks; questions for them are derived from their
  published work (pi0 numbers) or generic ML loops. The techinterview.net "Pi-0 interview guide"
  exists but could not be fetched.
- **Skild AI funding ($1.4 B, $14 B) and Dyna DYNA-2 (1 M h human video)** are single-source
  claims from interview-prep or news pages; not verified against primary announcements.
- **Label Studio numbers** (5 % coreset, 0.31 % poisoning, LIBERO-PRO ~95 % -> <30 %) are that
  blog's summary of individual papers; note 07 cites a stricter LIBERO-PRO result (drop to 0 %).
  Both are plausible for different perturbation levels; quote with the source named.
- **Teleop throughput and cost figures** come from one vendor guide (evsint) and were not
  cross-checked against a second source; treat as order-of-magnitude.
- **NVIDIA MLE round weights and compensation** come from a single prep site; the weights are that
  site's estimate, not NVIDIA's rubric.
- **The generic "5-round loop"** is well supported (Exponent, grokkingml, Waymo, NVIDIA, Intrinsic),
  but European mid-size robotics companies often run shorter loops (Agile Robots reports point to
  2-4 weeks and a direct technical first round); the simulation should not assume a FAANG-length
  process.

---

## 8. Addendum (2026-09-10): frequency sweep and question-bank update

Method: 10 web searches and 7 full-page fetches on 2026-09-10 covering generic robotics-engineer lists,
computer-vision lists, ML and deep-learning lists, a 2026 guide to AI-robotics company loops, and
robotics-perception prep material. Purpose: rank the existing question banks by how often each topic
is asked, and find frequently asked topics the banks were missing.

**Findings**

- **Generic robotics lists** (MentorCruise, 40 questions): the most frequent topics are sensors and sensing (9),
  path planning and navigation (7), control incl. PID and feedback loops (7), ML/AI in robotics (7), ROS and
  hardware-software integration (6), arms, end-effectors and kinematics (6), testing and validation (5), sensor
  fusion and Kalman filters (4). Final Round AI's 25 add project deep-dives, safety and reliability, debugging,
  simulation, and kinematics/dynamics. Counts are topic tallies inside one list, not cross-company statistics.
- **Computer-vision lists** (MentorCruise, 40): neural networks and CNNs (8), evaluation and optimization (6),
  fundamentals (6), feature extraction and matching (5), image processing (5). One- vs two-stage detection, IoU,
  NMS, mAP, augmentation, transfer learning, and inference optimization recur across 365 Data Science,
  Codefinity, and GeeksforGeeks.
- **ML lists** (Exponent "top 10 most often"): gradient descent (OpenAI), linear vs logistic regression (Google),
  overfitting (Pinterest), bias-variance, an evaluation framework (Meta), a recommender (Spotify), inference
  batching (Anthropic), LLM evaluation (Snap), k-means, CNN architecture (Nvidia). Deep-learning list: batch norm
  in NumPy (Apple), a 2D convolution (Meta), mini-batch vs SGD (Snap).
- **AI-robotics companies, 2026** (techinterview.org on Figure, 1X, Boston Dynamics): loop = recruiter screen,
  Python/NumPy/PyTorch coding, a domain round (control, perception, planning, or learning), robotics system
  design, a project walkthrough, behavioral. Recurring probes: sim-to-real and domain randomization, safety
  architecture, coordinate transforms and perception, motion/task planning, hardware-software integration.
  Design prompts: "your sim-to-real workflow", "a humanoid that picks an item off a shelf", "a teleoperation
  data-collection system for behavior cloning", "safety architecture for a home humanoid", "over-the-air updates
  for a robot fleet".
- **Robot-learning data sizes** (SVRC practical guide, single source): minimum viable dataset per task roughly 50
  demos for ACT, 100-200 for Diffusion Policy, 20-50 for VLA fine-tuning.

**What changed in `02_question_bank/`**

- Every question simplified into one shape (30-second answer, an everyday picture, key points, formula, what not
  to say, follow-ups) and tagged 🔥🔥🔥 asked constantly / 🔥🔥 common / 🔥 deep cut. Each bank is ordered
  most-asked first; original question numbers are kept as IDs. Originals preserved in `02_question_bank/detailed/`.
- 44 questions added for gaps: new banks `11_ml_and_deep_learning_basics.md` (13) and
  `12_computer_vision_and_perception.md` (16, incl. Kalman filters and SLAM); IL Q13 (10,000 h teleop + 100 h
  rollouts, Skild) and Q14 (world model vs policy, Skild); RL Q16 (sparse reward, Skild); Sim Q14 (where
  sim-to-real breaks first, Skild/Figure/1X/BD); Eval Q14 (drift monitoring and retraining triggers, DataCamp);
  Behavioral Q15 (tech debt vs deadline, DataCamp); Control Q15 (uncalibrated motor swap, Figure AI), Q16
  (motion planning), Q17 (ROS 2); live coding LC11-LC16 (discounted returns, batch norm, conv2d, attention with
  backward pass, IoU + NMS, k-means).
- Tier assignment: 🔥🔥🔥 if harvested verbatim at a robot-learning company (section 5, [H]) or present in the
  generic lists' most frequent topics; 🔥🔥 if typical for the role; 🔥 for senior/staff depth. A judgment call
  from these sources, not a measured frequency.

**Sources (2026-09-10)**

- https://mentorcruise.com/questions/robotics/ ; https://mentorcruise.com/questions/computervision/
- https://www.finalroundai.com/blog/robotics-engineer-interview-questions
- https://www.tryexponent.com/blog/top-machine-learning-interview-questions ; https://www.tryexponent.com/blog/top-deep-learning-interview-questions
- https://www.techinterview.org/post/3233475397/interviewing-ai-robotics-companies-2026-figure-1x-boston-dynamics/
- https://github.com/BarisYazici/ml_robotics_interview_prep
- https://365datascience.com/career-advice/job-interview-tips/computer-vision-interview-questions/ ; https://codefinity.com/blog/Top-25-Questions-and-Answers-for-Computer-Vision-Engineer-Interview ; https://www.geeksforgeeks.org/computer-vision/what-is-non-maximum-suppression/
- https://www.roboticscenter.ai/en/blog/imitation-learning-robots (demo counts; single source)
