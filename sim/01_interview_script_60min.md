# 60-Minute On-Site Technical Interview — Senior Robotic Learning Engineer, Agile Robots SE (Munich)

*A minute-by-minute simulation. Interviewer lines are verbatim. Candidate talking points, branch points, model answers (collapsed), and per-segment scoring anchors follow each exchange. Company facts come from `00_role_and_company_brief.md` and `research_notes/01_agile_robots_company.md`; anything about Agile Robots' internal stack is phrased as a proposal and marked **unverified**. Questions are cross-referenced to `02_question_bank/` (as `QB0x Qn` or `QB07 Case n`) and to `03_coding_exercises/` (as `ex0n`).*

---

## 1. How to use this script

**Where the answers live (updated 2026-09-10).** The question banks in `02_question_bank/` are now plain-language and ordered most-asked first, with the same IDs used below (QB01 Q2, QB07 Case 1, and so on). The full long-form model answers and rubrics are unchanged in `02_question_bank/detailed/`. Start from `02_question_bank/00_most_asked_index.md`, or open `05_interview_field_guide.html` in a browser for flashcards and diagrams.

**Solo, with a timer (first pass, no notes).** Print the agenda table. Start a 60-minute countdown. Read each interviewer line aloud, then answer *aloud* — full sentences, at the pace you would use in the room — before opening any `<details>` block. Do not read the model answer first; the point of the first pass is to discover which answers you can produce under pressure and which you only recognize. Record yourself (phone audio is enough). For the live-coding segment, open `03_coding_exercises/ex09_evaluation_statistics/exercise.py` in an editor with the README closed, and type.

**With a friend playing interviewer (second pass).** Give the friend this file; they read the interviewer lines, follow the branch points ("if the candidate says X, probe with Y"), keep time strictly, and fill in the scoring anchors at the end of each segment without discussing them mid-interview. They do not need robotics background: the branch points and the "what the interviewer is listening for" lines tell them exactly what to probe. Ask them to interrupt you at the stated timestamps even mid-sentence — real panels do.

**Rules for both modes.**
1. Speak every answer aloud. Silent rehearsal overestimates fluency by a wide margin.
2. No notes on the first pass. On later passes you may keep one index card with numbers (Wilson 16/20 ≈ 58–92%; ≈199 trials/arm for 80% vs 90%; ACT 1% → 44%; 100 GB/h raw per camera; 1.5 s per chunk denoise on Thor).
3. Time is the interviewer's, not yours. If you overrun a segment in the solo pass, cut yourself off and move on; note the overrun in the debrief.
4. After each pass, fill in the debrief template (section 6) honestly and pick *one* failure pattern from section 7 to fix before the next pass.
5. Re-run with the variant segments in section 5 so you do not memorize one script.

**What "senior" sounds like here.** The job description's core sentence is "architect the full pipeline that turns raw robot and human data into deployed foundation models." Every segment below rewards the same three habits: naming a coupling between pipeline stages (a collection decision that changed an evaluation number), attaching a number with its uncertainty, and stating a trade-off you actually paid for.

---

## 2. Cast

Both interviewers are **fictional composites**. Any resemblance to a real Agile Robots employee is coincidental; do not look them up.

**Dr. Henrike Stadlmayr — Head of AI Research & Development (hiring manager).** Mechanical-engineering PhD, spent years on torque-controlled arms before moving into learning. She runs the first half (framing, experience deep-dive, one conceptual block) and the system-design case. Style: warm for ninety seconds, then relentless about *decisions* — she interrupts timelines with "what was the decision?" and answers with "how do you know?" She keeps a visible list of the six JD responsibilities and ticks them as she hears evidence. She dislikes name-dropping without an ablation and notices instantly when force/torque is missing from an answer about assembly. Her private question for every candidate: "Would this person make my collection, sim, and deployment leads *agree* on one schema and one eval, or add a fourth opinion?"

**Rafael Okonkwo-Lindqvist — Senior Robot Learning Engineer (would be a peer).** Trains and ships the policies; owns the evaluation cell. He runs the remaining technical blocks and the live-coding segment. Style: quieter, code-first, asks "what breaks?" more than "what is?" He watches how the candidate reads a stub before typing, whether they narrate edge cases (terminal states, episode boundaries, n = 0), and whether they reach for the Wilson interval unprompted. He has a mental list of subtle bugs from his own past year (gripper state versus command, cross-episode delta leaks, a TensorRT engine built for the wrong Jetson generation) and probes for whether the candidate has met them. His private question: "Would I trust this person's number in a promotion decision without re-running it?"

**Room and format.** Meeting room in the Munich HQ; whiteboard; a laptop with the coding stub ready and screen-shared to a monitor. No HR pre-screen preceded this (consistent with the small-sample Glassdoor reports in the company note — **unverified** as a general pattern). Both interviewers score independently and debrief within an hour.

---

## 3. Agenda

| Time | Segment | Lead | What is being scored |
|---|---|---|---|
| 00:00–03:00 | Welcome and role framing | Stadlmayr | Calibration only (no score); candidate's 60-second self-introduction |
| 03:00–13:00 | Experience deep-dive: multi-stage pipeline ownership | Stadlmayr | Ownership, cross-stage coupling, quantified impact, honesty |
| 13:00–28:00 | Technical concepts: IL/VLA, RL, data valuation, simulation | Okonkwo-Lindqvist (blocks A, B), Stadlmayr (blocks C, D) | Depth with numbers; formulas; failure modes; systems reasoning |
| 28:00–43:00 | System-design case: the data-to-model pipeline for a precision-assembly VLA | Stadlmayr, with Okonkwo-Lindqvist probing | Whole-DAG thinking, force as a modality, evaluation as the instrument, prioritization |
| 43:00–55:00 | Live coding: `ex09` evaluation statistics (Wilson interval, required trials; talk-through of the comparison test) | Okonkwo-Lindqvist | Correctness under time, edge cases narrated, statistics tied to robot-eval reality |
| 55:00–60:00 | Candidate questions and close | Both | Quality of questions (not scored numerically; noted in debrief) |

Interviewers keep the clock. A candidate who is still talking at a boundary is stopped politely; the unfinished thought is *not* penalized, the inability to compress is.

---

## 4. Full dialogue script

### Segment 1 — 00:00–03:00 — Welcome and role framing

**[00:00] Stadlmayr:** "Thanks for coming to Sendling. I'm Henrike, I lead AI R&D; Rafael trains and ships the policies and runs our evaluation cell, so he will be the one asking you to write code later. Here is how the hour goes: I'll ask about something you owned end-to-end, we'll do a few technical topics, then a design problem at the whiteboard, then twenty minutes with the laptop, and we keep the last five for your questions. We interrupt — it's not rudeness, it's the clock. Before we start: in about a minute, who are you, and what is the one pipeline decision you are proudest of?"

**Candidate talking points (60 seconds, rehearse to the second):**
- Name, years, the two or three pipeline *stages* you have owned (not "worked on"): e.g. "I've owned collection rigs and the eval harness, and I've shipped the deployment path for the last two policy generations."
- One sentence per stage naming the artifact: the schema, the harness, the export chain.
- The one decision: a collection- or instrumentation-stage choice that measurably moved a model or eval number, with the number ("adding wrench logging turned an unexplainable 30% failure cluster into a diagnosable one and the next iteration went from 58% to 74%").
- Close with why *this* role: the connective-tissue mandate across collection, generation, valuation, evaluation and deployment on torque-sensing arms.

**Branch points.**
- If the candidate runs past ninety seconds → **Stadlmayr:** "Hold that — I'll come back to it. Which of those stages did you *own*, meaning you were the person paged when it broke?"
- If the intro is a list of models trained with no pipeline stage → **Stadlmayr:** "Good. And on the data side — who decided what got collected and how it was evaluated?"

<details>
<summary>Model 60-second introduction</summary>

"I'm a robot learning engineer with about seven years across autonomous driving perception pipelines and, for the last four, manipulation. In my current role I own three things end-to-end: the teleoperation and logging stack for two arm types, the evaluation harness we gate releases on, and the export path that puts policies on Jetson-class edge devices. The decision I'm proudest of is unglamorous: I re-instrumented our rigs to log 1 kHz joint torque and the commanded gripper signal alongside images, because a third of our insertion failures were unexplainable from vision and position alone. That single collection-stage change turned failure triage from guesswork into force-curve diagnosis, and the next model iteration moved from 58% to 74% success on the held-out set — with a Wilson interval, since it was fifty trials. That coupling — what you log bounds what you can later evaluate and learn — is the reason this role, which is explicitly about how collection, generation, valuation and evaluation fit together on torque-sensing arms, is the one I want."
</details>

**Scoring (calibration only, not entered on the sheet):** note whether the candidate names stages owned, attaches a number, and finishes within 90 seconds. These three observations set the interviewer's prior for segment 2.

---

### Segment 2 — 03:00–13:00 — Experience deep-dive: multi-stage pipeline ownership

*Primary source: QB08 Q1 (owning a pipeline across stages), QB08 Q7 (post-mortem), QB08 Q2 (prioritization). Stadlmayr leads; Okonkwo-Lindqvist takes notes and asks one probe.*

**[03:00] Stadlmayr:** "Take the project you just mentioned — or a better one — and walk me through it from data to deployment. I'm not interested in the timeline. I want the *hardest decision*, what you knew when you made it, and what it cost. You have about four minutes before I start interrupting."

**Candidate talking points (STAR, weighted to Action and Result):**
- *Situation* in two sentences with scale: episodes, hours, cells, embodiments, success rate at the start.
- *Task*: what you personally owned; who else owned the adjacent stages.
- *Action*: the diagnosis (coverage map, failure taxonomy, ablation), the one lever, and what you deliberately did *not* do (e.g. did not collect more of the same data; did not change the architecture).
- *Result*: the number, its uncertainty (n, CI), calendar time, and the honest cost (two weeks of paused feature work; storage growth).
- *Coupling sentence*: "a decision at stage A changed what stage B could measure."

**Branch points (Stadlmayr interrupts at or before 07:00).**
- If the candidate narrates chronologically → "Stop. What was the decision? Name the moment you could have chosen differently."
- If the candidate quotes a success rate without n → "How many trials was that? What interval would you put on it?" (Listening for Wilson or at least "n = 50, so roughly ±10 points".)
- If the candidate claims ownership of everything → "Who owned the teleop rig? Who owned the export? What did *you* personally write?"
- If the candidate says "we collected more data" as the fix → "More of the same distribution, or a different one? How did you know which?"
- If force/torque never appears in an assembly story → **Okonkwo-Lindqvist:** "Did you log torque or gripper current on that rig? If not, how did you distinguish 'closed on air' from 'closed on a misaligned part'?"
- If the candidate mentions C++ production code → **Okonkwo-Lindqvist:** "What exactly ran in C++ — the inference node, the interpolation loop, or the whole stack? What did you hand off to Python?" (Overclaiming here is worse than candor.)

**[08:00] Stadlmayr:** "Now the mirror image. Give me a real case where a decision *you* made at collection or instrumentation time hurt you later — at training or evaluation. What did it cost, and what changed afterwards?"

**Candidate talking points:** a blameless, written post-mortem with a checklist outcome; the lesson generalized ("observability at stage A bounds diagnosability at stage B"); a second instance where the checklist caught something.

**Branch point.** If the candidate cannot produce a failure → "Everyone who has shipped has one. Take thirty seconds." A candidate with no failure story scores at most 3 on honesty.

**[10:30] Stadlmayr:** "Last one here. You join us with one quarter and three engineers. On the table: better teleop tooling, a synthetic-data pipeline, and a data-valuation system. How do you decide — not what do you pick, how do you decide?"

**Candidate talking points (QB08 Q2):** refuse to decide from the couch; one cheap diagnostic per candidate in the first two weeks (success-vs-episode-count curve for collection; sim-vs-real rank correlation for sim; near-duplicate fraction for curation); commit to the steepest slope; a pre-agreed kill criterion for the sim pilot ("rank correlation below 0.6 pauses it").

<details>
<summary>Model answer — the end-to-end story (four minutes)</summary>

"The project was an insertion-and-seating policy for a parallel-gripper arm on an electronics sub-assembly. When I took it over we had about 2,000 teleop episodes at roughly 15 usable episodes per operator-hour, a behaviour-cloning policy with 16-step action chunks at 10 Hz, and success plateaued at 62% on held-out layouts for three months while episode count doubled. I owned collection, the dataset pipeline and the eval harness; a colleague owned the model, and the controls team owned the low-level impedance loop.

The hardest decision was to *stop collecting* for three weeks. The team's instinct — and my manager's — was more teleop. I built two diagnostics instead. First, a coverage map in the vision encoder's embedding space plus a facility-location coreset: 80% of episodes sat in three of twelve pose bins. Second, a failure taxonomy over 100 held-out rollouts: a third of failures were contact failures — misjudged insertion depth, early gripper closure — that neither vision nor joint position could explain, because the rig logged only positions and RGB. So the decision had two halves: re-instrument the rig to log 1 kHz joint torque and the *commanded* gripper signal rather than the achieved jaw state, which saturates on contact; and re-weight collection toward the nine under-covered bins, deliberately not adding volume to the covered ones.

The cost was real: three weeks of paused collection, a schema migration that broke two downstream scripts, and roughly 90 MB per hour of extra torque data per cell, which is nothing next to the 100 GB per hour a raw camera produces. The result: with only 20% more data, success went from 62% to 81% — that is 40 of 50 trials, so the Wilson 95% interval is about 67–89%, and the improvement was confirmed on a paired A/B against the old checkpoint on the same initial conditions. The contact-failure cluster became diagnosable from force curves, which is what let the modeling side add a short wrench-history input.

What I'd do differently: log torque from day one. Storage is cheap; recollection is not. The missing modality, not the modeling, cost the most calendar time — and that became a standing checklist item for every new task family: confirm the observation space contains the signal that would explain the likely failure modes before scaling collection."
</details>

<details>
<summary>Model answer — the post-mortem (90 seconds)</summary>

"Same program, earlier. I signed off on a teleop protocol that let operators choose tasks freely, because it was faster to onboard. Six weeks later the dataset was 70% the two easiest tasks, and the policy's per-task success on the hard insertion was 30 points below the pooled number that everyone was quoting. The pooled metric hid it; a collection-protocol decision had become an evaluation blind spot. The fix was a session GUI that samples tasks at random and prompts scene changes — the DROID pattern — plus per-condition reporting in the harness so a pooled rate can never again hide a failing stratum. The written post-mortem ended with two checklist items: 'stratify every eval by condition' and 'never let operators choose the task distribution.' The second item later caught a new operator drifting to easy layouts within a week rather than six."
</details>

<details>
<summary>Model answer — one quarter, three engineers (90 seconds)</summary>

"I would not decide from the couch. Two weeks of diagnostics, one per candidate, then commit. For teleop tooling: the success-versus-episode-count curve on our top tasks — if we're still on the steep part, below the few-hundred-demos-per-configuration knee the data-scaling-law work reports, collection wins automatically; past it, tooling has diminishing returns. For synthetic data: a small real-to-sim pilot on one task with a paired sim/real ladder of five checkpoints and a rank-agreement metric — if MMRV is bad, sim is a research bet this quarter, not a scaling lever. For curation: the near-duplicate fraction on state-action-chunk embeddings — above roughly a quarter of the set, dedup is nearly free money because we're already paying to store and train on it. Last time I ran this, we were past the knee on the top tasks but under-covered on a dozen long-tail ones with about 25% redundancy, so: one engineer on dedup and coverage, one on targeted long-tail collection, and a four-week sim pilot with a written kill criterion agreed up front. I refuse to fund three parallel bets with no measurement."
</details>

**Scoring anchors — Segment 2 (enter on sheet as "Experience / ownership").**
- **5** — Owned two or more stages with named artifacts; a single crisp decision with a before/after number and its uncertainty; the coupling sentence appears unprompted; a genuine failure with a written checklist outcome; force/torque treated as first-class without prompting; prioritization by diagnostic with a kill criterion.
- **4** — As above but one element needs a probe (e.g. the CI appears only when asked; force appears only when asked).
- **3** — Real ownership of one stage; decision identifiable but the number is vague or unqualified; failure story is generic; prioritization is reasonable but has no measurement plan.
- **2** — Timeline narration; contributions to a team effort presented as ownership; "collect more data" as the fix; no failure story.
- **1** — Cannot identify a decision; numbers appear fabricated or shift under probing; overclaims C++/production scope that collapses under one follow-up.

---

### Segment 3 — 13:00–28:00 — Technical concepts

*Four blocks of roughly 3.5–4 minutes. Okonkwo-Lindqvist runs A and B, Stadlmayr runs C and D. Each block opens with a textbook check and pivots within a minute to "put a number on it" and "what breaks downstream." One combined scoring anchor set at the end.*

#### Block A — 13:00–17:00 — Imitation learning, chunking, and edge latency (QB01 Q1–Q2, QB06 Q7, QB07 Case 1 follow-up)

**[13:00] Okonkwo-Lindqvist:** "Quick calibration first. Behaviour cloning compounds errors — give me the bound and say what DAgger fixes and what it does not. Thirty seconds."

**Listening for:** BC cost `O(ε·T²)` under covariate shift, DAgger `O(ε·T)`; DAgger fixes state-distribution mismatch only — not a suboptimal or inconsistent expert, not multimodality, not the safety of rolling out an under-trained policy on hardware; HG-DAgger as the production variant.

**[13:45] Okonkwo-Lindqvist:** "Now the real question. Our public engineering blog on the edge stack reports about 1.5 seconds per full action-chunk denoise on a Jetson AGX Thor, and that a caching trick roughly halves the denoising iterations. The impedance controller under the policy runs at 1 kHz. What breaks, and what do you do about it — in order of what you'd try first?"

**Branch points.**
- If the answer is only "make the model faster" → "Suppose you can't. The chunk is 50 steps at 50 Hz. Now what?"
- If the candidate proposes temporal ensembling → "What does ensembling do at high delay when consecutive chunks disagree about *which* way to go around an obstacle?"
- If the candidate says "run the policy in the cloud" → "What happens to the arm when the link drops mid-insertion?"
- If safety is never mentioned → "Where does force limiting live in your answer?"

<details>
<summary>Model answer — Block A</summary>

"Bound: with per-step error ε, BC's expected cost is O(ε·T²) because a mistake at step t pushes the policy off the expert's state distribution for the remaining T − t steps; DAgger, by relabeling the states the policy actually visits with the expert's action, gets O(ε·T). DAgger fixes exactly one thing, the state-distribution mismatch. It does not fix a bad or inconsistent expert — it imitates that expert more faithfully everywhere — it does not resolve multimodal demonstrations, and it requires rolling out an immature policy, which on hardware is a safety and wear cost; that's why production loops are human-gated, like hw3's `dagger_eval.py` recording only takeover steps.

On the latency question: write the constraint first. Synchronous chunk execution needs H·Δt ≥ T_inf. With H = 50 at 50 Hz the chunk covers one second and inference takes 1.5 — the robot stalls for half a second every chunk, and worse, the first action of each new chunk was computed from an observation 1.5 s old. In order: first, asynchronous execution — request the next chunk when the queue drops below g·H, with the budget g·H·Δt ≥ T_inf plus transport; at g = 0.5 that's 25 steps or 0.5 s of slack, which still does not cover 1.5 s, so second, cut the denoising cost: the caching trick halves iterations, a flow-matching head with 4–10 Euler steps or a consistency-distilled head cuts further, and FP8/NVFP4 on Thor — published pi0.5 numbers on Thor go from about 132 ms in BF16 to about 49 ms with FP8 plus NVFP4. Third, if latency remains large or variable, real-time chunking: freeze the first d = floor(δ/Δt) actions of the new chunk to match what the old chunk already committed and inpaint the rest, which keeps throughput flat under 100–200 ms of injected delay in Physical Intelligence's experiments. Temporal ensembling is the wrong tool at large delay — it averages across chunks computed from different times and can blend behavioural modes into an out-of-distribution action.

The thing that must not move is the safety boundary: the 1 kHz impedance controller stays local and closes the force loop on the torque sensors regardless of whether a chunk arrives; a watchdog hands off to a hold-with-damping fallback if the queue starves. Latency is a policy problem; force limiting is never a policy problem."
</details>

#### Block B — 17:00–21:00 — RL post-training on a real arm (QB01 Q8, QB02 Q9, Q14, QB07 Case 6)

**[17:00] Okonkwo-Lindqvist:** "You've fine-tuned a 3-billion-parameter VLA to 60% on a connector insertion. Research wants to close the gap with RL on the real robot. Design the loop, and tell me why naive RL on a model that size usually destroys it."

**Branch points.**
- If the candidate proposes PPO on the full model with a hand-shaped reward → "Where does the reward come from for 'connector seated'? And what happens to language following after a thousand steps?"
- If no safety envelope is described → "The arm is a 7 kg-payload torque-sensing arm. What bounds exploration?"
- If the answer is fluent → "Write me the SAC critic target on the board, and tell me which network each term reads from."
- If the candidate cannot name a number → "Roughly how much robot time should this take if it works?"

<details>
<summary>Model answer — Block B</summary>

"Naive RL fails for two compounding reasons. Sample inefficiency — on-policy RL needs orders of magnitude more interaction than SFT, and every rollout costs wall-clock and wear. And a cold critic: initializing off-policy RL with a randomly initialized value function means early actor updates chase an uninformative critic and can walk a good 60% policy into the ground within the first few hundred to few thousand steps; on a large pretrained backbone that also means forgetting the language grounding.

I would sequence by robot-time risk. Stage zero costs no hardware: train a value function on everything the fleet already logged — demos, autonomous rollouts, interventions — label transitions with advantage, and fine-tune conditioned on it; that is the RECAP-style recipe and Physical Intelligence reports roughly double throughput from it. Stage one is RL in a system-identified twin with sparse binary success, leave-one-out advantages over K rollouts of the same context — A_i = r_i − mean of the other r_j — PPO clipping, updates restricted to LoRA adapters or the action head, and a KL penalty to the reference; RIPT-VLA took a 1-demo SFT model from 4% to 97% this way. Stage two is on the real cell in the HIL-SERL pattern: RLPD — symmetric 50/50 sampling from an offline buffer of demos and interventions and an online buffer, LayerNorm critic ensembles, high update-to-data ratio — a learned binary reward classifier trained on a few hundred positive and a thousand negative frames rather than a hand-shaped reward, actions bounded in end-effector space on top of the impedance controller, and human corrections written to both buffers so they shape the value function rather than being imitated verbatim. Published numbers are around 100% on contact-rich tasks in one to a few hours of robot time versus about 50% for human-gated DAgger, with faster cycle times.

Critic target, as in hw4's SAC: y = r + γ(1 − d)[min(Q₁′, Q₂′)(s′, a′) − α log π(a′|s′)], where a′ is sampled from the *current* actor and the Q values come from the *target* critics; twin critics and the min fight overestimation, α is auto-tuned toward a target entropy of −dim(A). Promotion requires the target-task lower confidence bound to beat the stable policy *and* no regression on held-out tasks and paraphrased instructions; RL rollouts go back into the lake tagged with source and classifier version, never silently into SFT data."
</details>

#### Block C — 21:00–24:30 — Data valuation with a budget (QB04 Q1, Q2, Q5)

**[21:00] Stadlmayr:** "Write on the board the influence of one training point on a test loss, and tell me what each term means. Then: you have 5,000 teleop demonstrations for a diffusion policy and compute for about two extra training runs. How do you value them, and what would you *not* trust the result for?"

**Branch points.**
- If the candidate writes a gradient dot product → "That's TracIn. Where did the Hessian go?"
- If the candidate proposes retraining per demo → "That's 5,000 runs. You have two."
- If the answer stays in loss space → "Does lower held-out action loss mean higher closed-loop success? Give me the evidence either way."
- If the candidate never mentions a random baseline → "How do you know the curation did anything?"

<details>
<summary>Model answer — Block C</summary>

"Koh and Liang: I_up,loss(z, z_test) = −∇L(z_test)ᵀ H⁻¹ ∇L(z). Reading right to left: ∇L(z) is the direction up-weighting z would push the parameters; H⁻¹ turns that gradient into an actual curvature-aware step; the dot product with the test gradient projects the step onto the test loss. Removing z corresponds to ε = −1/n, so ΔL ≈ −(1/n)·I. Never form H — solve H v = ∇L(z_test) with conjugate gradient or LiSSA using Hessian-vector products, and add damping because H is indefinite off a convex minimum. Cost is roughly one extra training run's worth of gradient work — which is exactly my two-run budget.

Two runs equals one CUPID pass. Run one: train on all 5,000; it is also the production candidate. Roll out about 100 episodes in sim or 25 on the real cell, recording binary return. Compute CUPID's performance influence — the same H⁻¹∇ℓ object, but with the test-loss gradient replaced by ∇_θ J via the policy-gradient identity over those rollouts — with a TRAK backend, which is about a training run of gradient work. Drop the negative-influence tail; CUPID reports state-of-the-art diffusion policies with under a third of the RoboMimic data. Run two: retrain on the curated set and verify on *fresh* rollouts against a random subset of the same size — that comparison is what proves curation did anything, because the DeepCore benchmarks show selectors barely beating random at moderate pruning. Before spending either run, free signals go first: saturation, jerk, stall fraction, and DemInf's mutual information as a policy-free filter.

What I would not trust it for: predicting exact retraining outcomes — Bae et al. show influence approximates a proximal Bregman response, fine for ranking, not for point predictions; group effects, because influences over near-duplicates don't add; and anything where BC loss stands in for success — robomimic found the best-validation-loss checkpoint 50–100% worse than the best-rollout checkpoint. So influence in loss space is triage for mislabels and outliers; any decision touching policy quality pairs with a rollout-grounded signal."
</details>

#### Block D — 24:30–28:00 — Simulation and sim-to-real for contact-rich assembly (QB05 Q10, Q13, Q8)

**[24:30] Stadlmayr:** "Locomotion sim-to-real is largely solved — quadrupeds train in minutes and transfer. Why is contact-rich precision assembly so much harder, and — the part I care about — how would you know your synthetic data is helping the real policy rather than hurting it?"

**Branch points.**
- If the answer is "more degrees of freedom" → "Name a mechanism. What specifically does the simulator get wrong at the moment of contact?"
- If the candidate says "make it photorealistic" → "The co-training literature says photorealism barely matters. What matters instead?"
- If the candidate proposes training on a single digital twin → "What did the digital-cousins result show about twins?"
- If "we ran it in sim and it looked fine" → "Name the metric."

<details>
<summary>Model answer — Block D</summary>

"Locomotion transfers because proprioception has a tiny perception gap, contacts are with simple ground geometry, and parallel RL with domain randomization and terrain curricula is mature. Assembly breaks each assumption. The perception gap is on RGB, the highest-gap modality — so prefer depth, keypoints and force features. Simulated contact force *magnitudes* are unreliable because stiffness and friction are approximate, while force *direction* is set by contact geometry, which sim gets right — so condition on direction and impedance state, not raw magnitude. Tolerances of 0.05 mm sit below asset geometric accuracy and naive solver precision, so sparse success gives no gradient near-but-not-inserted; IndustReal's SDF-based dense rewards with curricula got 80–100% real insertion success. Deformables — the wire tail on a connector — remain largely unsolved. Architecturally, the policy commands impedance set-points and a stiffness selector to the 1 kHz controller so the controller absorbs stiffness mismatch; the network learns the compliance strategy, not the force magnitudes.

How I'd know sim helps: three gates. First, system identification from the logged wrench of the real demos — fit e* = argmin_e Σ_t ‖x_real,t − x_sim,t(e)‖² over replayed trajectories, and identify *ranges*, then randomize inside them. Second, a paired sim/real ladder: run at least five checkpoints in both and compute MMRV — the mean over policies of the maximum margin-weighted rank violation, |R_i − R_j| times an indicator that sim and real disagree on the order — alongside Pearson r; SimplerEnv reached about 0.056 and 0.92 with visual matching versus 0.14 and 0.78 with heavy randomization. Low MMRV means sim can *rank* candidates even if it is uniformly harder. Third, ablate sim volume on a held-out real suite; the co-training paper's best mixture was around 99% sim by count with cameras aligned, and camera misalignment alone cost 10–25 points. If real success drops while sim rises, check camera pose first, then mixture ratio, then controller gap, then privileged-information leakage in the success filter. Twins are for evaluation; cousins — affordance-matched, instance-different scenes — are for training: the cousins result was 90% zero-shot versus 25% for a single twin."
</details>

**Scoring anchors — Segment 3 (enter as "Technical depth"; average the four blocks, note the weakest).**
- **5** — Formulas correct and unprompted (bound, latency inequality, SAC target, influence, MMRV); every block ends in a systems consequence; numbers with sources; names what each tool cannot do.
- **4** — Formulas correct; one block needs a probe to reach the systems consequence; numbers mostly right.
- **3** — Concepts correct but generic; one formula wrong or missing; treats one tool (ensembling, photorealism, influence) as a universal fix.
- **2** — Name-dropping without mechanism; cannot write the SAC target or the influence formula; no safety boundary in Block A or B.
- **1** — Conflates diffusion and flow matching as identical, DAgger with "more data," domain randomization with augmentation; proposes PPO on the full backbone with a hand-shaped reward; no numbers survive probing.

---

### Segment 4 — 28:00–43:00 — System-design case: the data-to-model pipeline for a precision-assembly VLA

*Source: QB07 Case 1, with the Case 2 and Case 4 rubrics as probes. Stadlmayr leads at the whiteboard; Okonkwo-Lindqvist asks the deployment and evaluation probes. Internal time plan: 28:00–30:00 clarifying questions; 30:00–34:00 draw the DAG; 34:00–40:00 two deep dives; 40:00–43:00 follow-ups.*

**[28:00] Stadlmayr:** "Whiteboard. Design the complete pipeline, from raw data to a policy running on the arm, for a vision-language-action model that does connector insertion and screw seating on our 7-axis torque-sensing arms. Ten cells today, a hundred in a year. Draw the whole thing first, then go deep where you think the leverage is. You have fifteen minutes; I'll push."

**Clarifying questions a strong candidate asks in the first two minutes (with the answers Stadlmayr gives):**
- Which embodiments and control interface? → "Diana 7 and FR3 first — seven joint torque sensors, Cartesian impedance at 1 kHz — Thor later; the Agile Hand possible."
- What is success — binary seating, or seating within a force limit and a cycle time? → "Binary success plus a peak-force limit and a cycle-time target against the scripted cell."
- Base model in-house or external, and must the infrastructure be model-agnostic? → "Both must plug in. Model-agnostic."
- Edge compute per cell? → "Jetson AGX Thor class, ROS 2, TensorRT."
- Data sources available? → "Teleop with leader arms and VR, scripted cell programs, field rollouts, simulation, some human video."
- Compliance — customer parts, people in frame, on-prem training? → "Assume on-prem compute; people may appear in video."

**What the interviewers watch for at the board (in order):** (1) the full DAG before any deep dive — collection → ingest/schema → QA/valuation → generation → mixture/training → evaluation (sim + real) → export/deploy → fleet feedback; (2) whether the episode schema is treated as the contract everything hangs on; (3) force as an input *and* a label; (4) evaluation described as the instrument the other stages are tuned against; (5) at least two stage-to-stage couplings named unprompted; (6) a prioritized first quarter with a reason.

**Branch points and probes.**
- [30:00] If the candidate starts with the model architecture → **Stadlmayr:** "Park the model. What is the contract between collection and training?"
- [33:00] If the schema omits commanded versus achieved state → **Okonkwo-Lindqvist:** "Your gripper joint reads 'closed' whether it's on air or on a misaligned part. Which signal do you store as the action?"
- [35:00] If wrench is "downsampled to 50 Hz for storage" → **Stadlmayr:** "What does it cost to keep it at 1 kHz, and what do you lose if you don't?"
- [37:00] **Okonkwo-Lindqvist:** "Say the evaluation part again slowly. Three tiers — what does each one *decide*, and what is the metric that connects sim to real?"
- [39:00] **Stadlmayr:** "Storage. Ten cells, three cameras, eight hours a day. Order of magnitude?"
- [40:00] **Okonkwo-Lindqvist:** "Your denoise is 1.5 seconds per chunk on Thor. Where in your diagram does that bite?" (Expect the Block A answer compressed to thirty seconds.)
- [41:00] **Stadlmayr:** "A Gemini Robotics-style external model arrives next quarter. What changes in your diagram?"
- [42:00] **Stadlmayr:** "You have one quarter. What ships first and why?"

<details>
<summary>Model answer — opening three minutes at the board</summary>

"Let me draw the whole loop first, then go deep on two contracts. Left to right: cells — cameras at 30 Hz, joints and torque at 1 kHz, commands, the teleop device, the policy node, the impedance controller, the safety filter — recording to MCAP at the edge because it is append-only and crash-safe; an upload agent; an ingest stage that validates schema and timestamp grids and writes chunked training shards plus a catalog table of per-episode metadata; QA and valuation as catalog columns; a generation branch — twin and cousins, system ID, retargeted demos, RL over the impedance controller; the training mixture into a VLM backbone with a flow-matching action expert; a three-tier evaluation; a registry-driven export to a TensorRT engine per Jetson generation; shadow, canary, fleet; and telemetry from every deployment episode flowing back into ingest. Two arrows carry most of the value: the schema arrow from collection into everything, and the evaluation arrow feeding back into what gets collected and generated.

The schema is embodiment-agnostic at the top and carries per-stream timestamps in a named clock, calibration id, camera intrinsics and extrinsics, joint position, velocity and torque plus the estimated external wrench at 1 kHz logged raw, *both* the commanded target and the achieved state — the gripper action comes from the command because the jaw state saturates on contact — an action-space tag, task string, operator and scene ids, success, intervention spans, retake reason, firmware versions. On torque-sensing arms force is both an input modality — a short wrench-history window — and a label: force-limit violations and snap events auto-detected from the wrench stream become success sub-goals. The policy commands Cartesian targets and a stiffness selector; the 1 kHz impedance loop closes force below it, which is what absorbs the residual half-millimetre vision error at contact.

Evaluation is three instruments: a nightly matched-twin sim suite with paired seeds and MMRV tracked against a real ladder; one automatic hardware cell with a versioned success classifier and reset; and blind, paired A/B on production cells with Wilson intervals or a sequential test. Without the intervals a 16-of-20 versus 13-of-20 result is noise. Deployment is a registry alias change on top of an engine per hardware target with an equivalence test after every export step; the cell executes chunks asynchronously so the chunk covers inference latency; clamps, force thresholds, a watchdog and the E-stop chain sit below the policy.

If I had one quarter I would ship the schema with auto-labels and the hardware evaluation cell first, because evaluation is the instrument every other stage is tuned against, and the schema is what lets five embodiments and six acquired stacks feed one model."
</details>

<details>
<summary>Model answers — the probes</summary>

*Storage:* "One 640×480 RGB stream at 30 Hz is 27.6 MB/s, about 100 GB per hour raw; at 2 Mbit/s compressed it's about 0.9 GB per hour. Ten cells × three cameras × eight hours is roughly 22 GB a day compressed, 2.2 TB a day at a hundred cells. The 1 kHz wrench stream is about 90 MB per hour — free by comparison, which is why downsampling it is a false economy: you lose the contact transients that explain failures and the 1 kHz collision signal you might want as a label."

*Three evaluation tiers:* "Sim decides which checkpoints earn robot time — it's a ranking instrument, so the metric is MMRV plus Pearson r on a paired ladder, refreshed whenever assets or hardware change. The hardware cell decides promotion to canary — fifty trials per task and condition or a sequential test, with a failure taxonomy so the run doubles as correction data. Fleet A/B decides rollout — paired initial conditions, blind policy ids, and a promotion rule written before the first trial: lower confidence bound on the difference positive, no increase in peak force or safety-filter activations."

*External model:* "Nothing in data or evaluation infrastructure changes if it is model-agnostic — same shards, same ladder, same A/B against in-house. What I'd watch: latency and where inference runs, because a cloud hop changes the async budget and the watchdog becomes load-bearing; per-embodiment projectors and normalization; and data-sharing terms, since every fleet episode becomes training data for someone."

*1.5 s per chunk:* "It bites at the policy node. Synchronous execution needs H·Δt ≥ T_inf and a 50-step chunk at 50 Hz is one second. So: async with g·H·Δt ≥ T_inf plus transport, fewer denoising steps and FP8/NVFP4 on Thor, real-time chunking if delay stays large or variable — and the impedance loop stays local so safety never depends on the chunk."
</details>

**Scoring anchors — Segment 4 (enter as "System design"; use the QB07 Case 1 ten-point rubric as a checklist and map 9–10 → 5, 7–8 → 4, 5–6 → 3, 3–4 → 2, ≤2 → 1).** Rubric items: asks about embodiments, control interface, success definition, compute; draws the full DAG before diving; schema with timestamps, calibration, commands *and* states, wrench at 1 kHz; force as input and label with the impedance controller below the policy; correct model recipe (VLM + action expert, chunking, System 1/2); three-tier evaluation with CIs and MMRV; export/engine/async/safety layering; storage and latency numbers within an order of magnitude; at least two stage-to-stage couplings named; prioritized 90-day plan with a reason. A senior candidate should still reach 7/10.

---

### Segment 5 — 43:00–55:00 — Live coding: evaluation statistics (`ex09_evaluation_statistics`)

*Exercise chosen because evaluation is the instrument every other stage is tuned against, and because a twelve-minute slot fits the README's own "load-bearing piece" — `wilson_interval` and `required_trials` typed live, the comparison test talked through. The stub is `03_coding_exercises/ex09_evaluation_statistics/exercise.py`; tests run with `SIM_IMPL=exercise python test_exercise.py`.*

**[43:00] Okonkwo-Lindqvist (exact prompt):** "Screen's shared, the stub is open. Scenario: you just got fifty real-robot trials of a new insertion policy — forty successes. The policy in production got thirty-five of fifty. Is the new one actually better, or is that noise? Implement `wilson_interval` and `required_trials` first — signatures and return dataclasses are in the file, match them. Then, if there's time, `two_proportion_z_test`; if not, talk me through it. Narrate as you go — I'm listening for the edge cases more than the final number. Twelve minutes."

**What he watches for, in order:**
1. Reads the dataclass and the docstring *before* typing; notices `WilsonInterval(p_hat, lower, upper, z)` and the clip to [0, 1].
2. Reaches for Wilson, not Wald, unprompted — and can say why Wald breaks at n = 10–50 (8/10 → [0.55, 1.05], exceeds 1; 10/10 → zero width).
3. Guards `n <= 0` and `successes` out of range with a message, not a bare assert.
4. For `required_trials`: states monotonicity, uses exponential-then-binary search rather than misremembering a closed form; treats successes as the continuous `p_hat · n` and says so.
5. Runs the tests, reads a failure calmly, fixes it.
6. Answers the scenario with numbers and a *decision*, not a p-value alone.

**Branch points.**
- [46:00] If the candidate types the Wald formula → "Try it on ten out of ten in your head." (Watch for self-correction; a correction without prompting is a 5, with prompting a 4, none a 2.)
- [48:00] If `required_trials` is derived as `z²p(1−p)/hw²` → "Is that exact? What does the test compare against?" (Acceptable if labeled an approximation of the Wilson-consistent answer.)
- [50:00] If tests pass early → "Now the z-test. And then: given 40/50 versus 35/50, what do you *tell the team*?"
- [52:00] If the candidate has not run the tests → "Run them."
- [53:00] Talk-through probe: "How would you implement the sequential stopping rule, and what's the danger of checking the interval after every single trial from trial one?"

<details>
<summary>Model solution (verified against the exercise's test suite; only the three live functions shown)</summary>

```python
def wilson_interval(successes: int, n: int, z: float = 1.96) -> WilsonInterval:
    if n <= 0:
        raise ValueError(f"n must be > 0, got {n}")
    if not 0 <= successes <= n:
        raise ValueError(f"successes must be in [0, {n}], got {successes}")
    p_hat = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p_hat + z2 / (2.0 * n)) / denom
    half = z * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denom
    return WilsonInterval(p_hat=p_hat, lower=max(0.0, center - half),
                          upper=min(1.0, center + half), z=z)


def required_trials(p_hat: float, half_width: float, z: float = 1.96) -> int:
    if half_width <= 0.0:
        raise ValueError("half_width must be > 0")

    def hw(n: int) -> float:  # planning-time half-width, successes = p_hat * n (continuous)
        z2 = z * z
        denom = 1.0 + z2 / n
        return z * math.sqrt(p_hat * (1.0 - p_hat) / n + z2 / (4.0 * n * n)) / denom

    n = 1
    while hw(n) > half_width:          # exponential search: hw is monotone decreasing in n
        n *= 2
    lo, hi = max(1, n // 2), n         # hw(lo) > target (unless lo == 1), hw(hi) <= target
    while lo < hi:                     # binary search for the smallest n
        mid = (lo + hi) // 2
        if hw(mid) <= half_width:
            hi = mid
        else:
            lo = mid + 1
    return lo


def two_proportion_z_test(successes_a: int, n_a: int,
                          successes_b: int, n_b: int) -> TwoProportionZTest:
    p_a, p_b = successes_a / n_a, successes_b / n_b
    p_pool = (successes_a + successes_b) / (n_a + n_b)
    se = math.sqrt(p_pool * (1.0 - p_pool) * (1.0 / n_a + 1.0 / n_b))
    if se == 0.0:                      # both arms identical at 0% or 100%
        return TwoProportionZTest(p_a=p_a, p_b=p_b, z_stat=0.0, p_value=1.0)
    z_stat = (p_a - p_b) / se
    p_value = 2.0 * (1.0 - _standard_normal_cdf(abs(z_stat)))
    return TwoProportionZTest(p_a=p_a, p_b=p_b, z_stat=z_stat, p_value=p_value)
```

Sanity values the candidate should quote while typing: 8/10 → Wilson [0.49, 0.94]; 16/20 → [0.58, 0.92]; 40/50 → [0.67, 0.89]; 35/50 → [0.56, 0.81]; `required_trials(0.8, 0.05)` → 245, `required_trials(0.8, 0.10)` → 60; z-test 40/50 vs 35/50 → z ≈ 1.15, p ≈ 0.25.
</details>

<details>
<summary>Model answer — "what do you tell the team?" and the sequential-rule talk-through</summary>

"Forty of fifty is 80% with a Wilson interval of roughly 67–89%; thirty-five of fifty is 70% with 56–81%. They overlap heavily. The pooled two-proportion test gives z ≈ 1.15, p ≈ 0.25; a percentile bootstrap on the difference gives a 95% interval of about −6 to +26 points with roughly a 15% chance the new policy is not better; a uniform-prior Beta posterior puts P(new > old) around 0.87. So: suggestive, not a promotion decision. Resolving a ten-point gap at this baseline needs on the order of two hundred trials per arm as a fixed-sample test — 80% versus 90% is about 199 per arm at 80% power. What I'd actually recommend is a paired, blind A/B on shared initial conditions, which removes scene-difficulty variance, with a sequential stopping rule so we stop as soon as the evidence is clear instead of burning two hundred trials on a close call, and per-condition reporting, because a pooled 80% can hide 100% on the easy layout and 40% on the cluttered one.

Sequential rule: after each trial past a minimum count, recompute the Wilson interval on the running successes and stop with 'above' if the lower bound exceeds the threshold or 'below' if the upper bound is under it. The danger of checking from trial one is spurious early stops — a two-trial interval is trivially wide but a lucky run of successes at n = 5 can already clear a low threshold — so `min_trials` is not cosmetic. The properly calibrated version pre-allocates the Type-I budget across looks, as TRI's STEP does; the Wilson version is an auditable approximation. Either way the rule is fixed *before* the first trial; stopping a fixed-sample test when it looks good is p-hacking."
</details>

**Scoring anchors — Segment 5 (enter as "Coding").**
- **5** — Both functions correct and tested within ten minutes; Wilson unprompted with the Wald failure explained; edge cases guarded and narrated; z-test written or fully talked through; the scenario answered with intervals, a trial-count estimate, and a paired/sequential recommendation.
- **4** — Both functions correct after one self-caught bug; one edge case needs a prompt; scenario answer has intervals but a vaguer recommendation.
- **3** — `wilson_interval` correct, `required_trials` approximate or unfinished but the search idea is stated; tests run; scenario answer mentions uncertainty without numbers.
- **2** — Wald formula defended after the 10/10 probe; no tests run; "80 beat 70, ship it."
- **1** — Cannot produce a working interval; ignores the dataclass contract; no narration.

---

### Segment 6 — 55:00–60:00 — Candidate questions and close

**[55:00] Stadlmayr:** "That's our side. Five minutes are yours — what do you want to know?"

**Pick two or three, in this priority (from the brief's list of eight):**
1. "Which stage — collection, curation, generation, or evaluation — is the current bottleneck on model performance, and how do you know?" (Tests whether the measurement culture exists; their answer tells you what you would inherit.)
2. "Is there a shared episode schema across Diana 7, Thor, FR3, the Agile Hand and Agile ONE today, or is that part of what this role would build?"
3. "What does 'automatic deployment' mean in practice right now — is there a canary or rollback mechanism on production cells?"
4. "How is force/torque data treated today — logged and time-synchronized as a first-class modality, or is that a gap?"
5. "How does this role relate to the Foundation Models, Egocentric Video, and Teleoperation & Data Collection roles the group is also hiring — coordinating, or a peer with a different focus?"

**What the interviewers note.** Questions that ask about their measurement, schema, and deployment reality are the questions of someone who will do the job; questions about title, remote work or headcount are fine but belong to HR. A candidate who asks nothing, or only "what's the tech stack," is noted as a mild negative. Do not open compensation here; if asked, anchor on a researched Munich range for senior ML/robotics (roughly €95–130K base per public aggregator data, **unverified**) and ask about VSOP/bonus structure.

**[59:00] Stadlmayr:** "Thank you. We debrief today; you'll hear from us within a week, and if we move forward the next step is a half-day on-site with the collection and deployment leads."

**Candidate's close (twenty seconds):** restate the one coupling from segment 2, thank them, and ask when to expect feedback if it was not stated. No pitch.

<details>
<summary>Model interviewer answers to the top two candidate questions (as this fictional panel would give them; internal-stack details are hypothetical)</summary>

*Bottleneck:* "Honestly, evaluation. We can collect faster than we can tell whether a checkpoint is better, and sim and real disagree more than we'd like on the contact tasks. That's the first thing this role would own."

*Schema:* "Partial. The arms that came out of the same lineage share most of a format; the acquired stacks and the humanoid do not. Unifying it without forcing anyone off their tools is a large part of year one."
</details>

---

## 5. Variant segments (re-run the simulation with different emphasis)

Each variant replaces segment 3 and the segment-4 case, and optionally the coding exercise. Keep segments 1, 2 and 6 unchanged; they are the same interview.

### Variant B — RL-heavy

- **Segment 3 (13:00–28:00).** Block A: policy/value iteration and *why stochasticity makes the optimal path conservative*, tied to domain randomization (QB02 Q1, `ex01` follow-up Q3). Block B: PPO — write the clipped surrogate, explain why `min` and `clip` are both needed, then GAE's λ for contact-rich insertion versus free-space reach (QB02 Q6–Q8). Block C: SAC — tanh log-prob correction, what breaks without it, target entropy for a 6-DoF arm, UTD ratio from the hw4 config (QB02 Q9–Q11). Block D: why RL fine-tuning of an IL policy collapses in the first ~1,000 steps and RLPD's four ingredients (QB02 Q14).
- **Segment 4 case.** QB07 Case 6 — integrating RL post-training into the pipeline safely, staged by robot-time risk; probes: reward-classifier false-positive rate versus policy failure rate, forgetting gate, tagged data return.
- **Coding.** `ex03_ppo_losses_and_gae` (GAE with `not_terminal` masking on *both* terms, clipped losses) or `ex04_sac_losses` (squashed-Gaussian log-prob, target critics, alpha loss sign). Both are 15–25 minutes; in a 12-minute slot do `compute_gae` plus `clipped_surrogate_loss` and talk through the rest.
- **What changes in scoring.** "Technical depth" anchors weight formula correctness and sign discipline; "System design" uses the Case 6 rubric.

### Variant C — Data-engineering-heavy

- **Segment 3.** Block A: teleop device choice for precision assembly and what to log — command *and* state, wrench, per-stream timestamps (QB03 Q1, Q4). Block B: storage arithmetic for 1,000 h with three cameras and rig synchronization — PTP, mid-exposure timestamps, label error ≈ ṡ·δ (QB03 Q13). Block C: recording versus training formats — MCAP at the edge, chunked shards for training, why not one format everywhere (QB03 Q12, QB09 Q8). Block D: automated per-episode QA metrics and the keep-versus-delete decision on failures (QB03 Q7–Q9).
- **Segment 4 case.** QB07 Case 5 — scalable teleoperation and egocentric collection with QA for 5,000 usable episodes a month; probes: cost per usable episode, operator drift, privacy at customer sites, retargeting human hands to a 21-joint hand.
- **Coding.** `ex10_data_pipeline_episodes` — `validate_episode_schema`, `compute_actions` with correct episode boundaries (the cross-episode delta leak is the trap), `filter_idle_segments`; talk through `resample_to_rate` and `merge_stores`. Pair with QB09 LC1 (`build_valid_indices`) if time remains.
- **What changes in scoring.** Weight the schema/traceability and throughput arithmetic; a candidate who cannot say why a gripper action comes from the command rather than the state scores at most 3.

### Variant D — Simulation and synthetic-data-heavy

- **Segment 3.** Block A: simulator selection by profiling, not vendor FPS (QB05 Q1). Block B: MimicGen-style augmentation mechanics — object-centric SE(3) retargeting, re-execution through physics, success filtering; what a collapsing generation success rate signals (QB05 Q2). Block C: domain randomization's objective and cost versus augmentation; ADR's boundary sampling and entropy (QB05 Q3–Q4). Block D: twins versus cousins, Gaussian splatting's baked-lighting limit, teacher–student distillation (QB05 Q5–Q7).
- **Segment 4 case.** QB07 Case 3 — real-to-sim-to-real for a new customer connector with 150 demos and a CAD file; probes: system ID *ranges* from wrench logs, force-aware handling of the insertion phase, the diagnosis when sim goes up and real goes down (QB05 Q13).
- **Coding.** `ex06_dagger_loop` (relabel with the *expert's* action, warm-start on the full aggregated set, HG-DAgger's gated logging) or `ex01_mdp_policy_value_iteration` with the slip-chance follow-up as the sim-to-real bridge; `ex08_data_valuation_curation`'s `coverage` function is a 5-minute add-on that frames "does sim data cover the real distribution."
- **What changes in scoring.** "Technical depth" anchors weight honesty about contact-force magnitudes, deformables, and the physics-alignment weakness of video world models; "System design" uses the Case 3 rubric.

---

## 6. Debrief template, scoring sheet, and decision rule

Each interviewer completes the sheet **independently within thirty minutes**, before any discussion. The hiring manager then runs a fifteen-minute debrief in the order below. This mirrors how senior robotics loops actually decide: written evidence first, calibration second, a rule that was agreed before the interview third.

### Scoring sheet

| Dimension | Segment | Weight | Score (1–5) | Evidence (one line, quote the candidate) |
|---|---|---|---|---|
| Experience / multi-stage ownership | 2 | 0.25 | | |
| Technical depth (IL/VLA, RL, valuation, sim) | 3 | 0.20 | | |
| System design (whole-DAG, force, eval as instrument) | 4 | 0.25 | | |
| Coding (correctness, edge cases, statistics tied to reality) | 5 | 0.15 | | |
| Systems-level coupling (named unprompted, any segment) | all | 0.10 | | |
| Communication and honesty (numbers hold under probing; failures owned) | all | 0.05 | | |
| **Weighted total** | | 1.00 | | |

**Also record (not scored):** the three best candidate questions; any **veto flag** (below); JD responsibilities for which *no* evidence was heard (tick list: architecture, evaluation & deployment, valuation & curation, generation, collection, cross-team); a one-line level estimate (senior / strong senior / staff-adjacent).

### Veto flags (any one → No Hire regardless of total)
- A number that changed materially under probing, or a claimed result the candidate could not explain.
- Safety placed inside the learned policy with no independent layer below it, maintained after the probe.
- Overclaimed ownership (C++/production/deployment) that collapsed under one follow-up.
- Dismissive or defensive reaction to the organizational-ambiguity question if it was asked.

### Decision rule
1. **Strong Hire:** weighted total ≥ 4.2, no dimension below 3, System design ≥ 4, no veto flag. Recommend leveling above the posted title if Experience and System design are both 5.
2. **Hire:** weighted total ≥ 3.5, no dimension below 2, System design ≥ 3, no veto flag.
3. **No Hire:** anything else.
4. **Disagreement rule:** if the two interviewers differ by more than one point on any dimension, each reads their evidence line aloud and the *lower* score stands unless the other can point to a specific candidate statement that refutes it. Averages are not used to paper over a real disagreement.
5. **The bar-raiser question**, asked out loud at the end: "Would this person raise the average of the AI R&D group on the axis this role exists for — making collection, simulation, evaluation and deployment agree on one schema and one number?" If either interviewer says no with a reason, the outcome is at most Hire and the reason is recorded for the next-round interviewers.

### Debrief order (fifteen minutes)
1. Totals and vetoes read out, no discussion (1 min).
2. Disagreements resolved per rule 4 (5 min).
3. Evidence gaps: which JD responsibilities were never demonstrated; decide whether the next round must cover them (4 min).
4. Decision and level; write two sentences the recruiter can send the candidate as feedback, one strength and one specific gap (5 min).

### Self-debrief (solo pass)
Score yourself on the sheet using the recording. Then answer in writing: Which segment did I overrun? Which formula did I reach for and fail to finish? Where did I say "we" when I meant "I," and where the reverse? Which number did I quote without its n? Pick one item from section 7 to fix before the next pass.

---

## 7. Common failure patterns in senior loops, and how to recover mid-interview

1. **Timeline narration instead of a decision.** Symptom: the interviewer interrupts with "what was the decision?" Recovery: stop, say "the decision was X, at moment Y, and the alternative was Z," then give the number. Do not resume the story.

2. **Bare success rates.** Symptom: "we got to 80%." Recovery, unprompted, in the same breath: "forty of fifty, Wilson interval about 67 to 89, confirmed on a paired A/B." If you already said the bare number, add the interval before the next question — interviewers reward self-correction almost as much as getting it right first.

3. **Single-stage depth with no coupling.** Symptom: a beautiful modeling answer with no mention of what data produced it or how it was evaluated. Recovery: end every answer with one sentence of the form "and the reason that mattered upstream/downstream was …". If you notice three answers in a row without one, insert it explicitly: "let me connect that to collection."

4. **Force and torque missing from an assembly answer.** On torque-sensing arms this reads as not having done contact-rich work. Recovery: when any assembly task is mentioned, say where the impedance controller sits and what the wrench stream is used for — input, label, safety — within the first minute.

5. **Feature lists instead of ablations.** Symptom: "we'd use coresets, active learning, influence functions, and domain randomization." Recovery: pick one, give its formula or mechanism, its cost, the before/after you measured, and what it cannot do. One tool with a number beats four names.

6. **Sim-only success stories.** Symptom: the sim number is quoted, the real number is not. Recovery: volunteer the gap — "sim said 90, real said 71 on fifty trials; the gap was contact stiffness and we closed half of it with system-identified ranges." Honest gaps are a positive signal at this company; overselling sim is a red flag in the brief.

7. **Overclaiming production or C++ scope.** Symptom: "I built the C++ stack" followed by hesitation on what ran where. Recovery: be precise before the probe — "the inference node and the 1 kHz interpolation loop were C++; training, config and orchestration were Python; I wrote the interpolation loop and reviewed the node." Candor here is scored higher than breadth.

8. **Freezing on a formula.** Symptom: silence at the board on the influence function or the SAC target. Recovery: write what you know — the shape ("gradient, inverse Hessian, gradient"; "reward plus discounted min of target critics minus alpha log-prob") — say which term you are unsure of, and move on. Partial structure with a named uncertainty scores 3–4; silence scores 1–2; a confident wrong formula scores 1.

9. **Coding without reading the stub.** Symptom: a return type that doesn't match the dataclass, discovered by the test. Recovery: "let me re-read the contract" out loud, fix it, run the tests again. Then narrate one edge case you *did* guard so the interviewer's last impression is discipline, not the miss.

10. **Defending the Wald interval.** Symptom: "it's the standard formula." Recovery the instant "ten out of ten" is mentioned: "zero width at n = 10 is absurd — switching to Wilson." Do not argue.

11. **Treating the design case as a model-architecture question.** Symptom: the first five minutes are about backbones and action heads. Recovery when parked: draw the full DAG in ninety seconds, label the schema arrow and the evaluation feedback arrow, then say which two boxes you'll detail and why.

12. **Reacting to the "chaotic process" question as an attack.** Recovery: acknowledge the sourced signal, explain it structurally (six acquisitions, tripled headcount), and propose the lightest structure that pays for itself — a shared schema, one trusted eval, blameless post-mortems — without disparaging the existing team.

13. **Running out the clock on questions.** Symptom: "no, I think you covered everything." Recovery: always have the bottleneck question ready; it is the one question that simultaneously shows you understand the job and tells you whether you want it.

14. **Losing composure after a bad segment.** A weak block-C answer does not decide the loop; the design case and the coding segment are still ahead and carry 40% of the weight. Recovery: take a breath, ask for the next question, and score the segment honestly in your own head as a 2 — then make the next one a 4. Interviewers debrief on the whole hour, and a visible recovery is itself evidence of seniority.

---

*Word of caution on facts: product specifications (Diana 7: 7 axes, ±0.05 mm, 0.5 N force-control accuracy; FR3: 1 kHz FCI; Agile Hand: 21 joints), the Jetson Xavier → Thor edge stack with ~1.5 s per chunk and the iteration-halving cache, the Google DeepMind partnership, Industrial AI Cloud anchor-customer status, and Cosmos 3 early access are sourced in the company research note. Everything the fictional interviewers say about Agile's* current *internal schema, evaluation cell, bottlenecks or deployment mechanism is invented for the simulation and must not be repeated as fact in a real interview — ask, do not assert.*
