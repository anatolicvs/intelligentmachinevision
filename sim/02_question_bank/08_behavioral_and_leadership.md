# Behavioral and Leadership — Senior Robotic Learning Engineer @ Agile Robots

**How interviewers probe this area.** For a role that "architects the full pipeline" and "prioritizes engineering investment," behavioral rounds test the same systems judgment as the technical rounds, just applied to people, time, and organizational constraints. Across loops harvested from Waymo, NVIDIA, Skild AI and Boston Dynamics (`02_interview_questions_harvested.md` §5.K–L), the recurring rubric words are "ownership" (did you drive something end-to-end, not just contribute), "impact" (can you quantify what changed), "systems thinking" (does a decision at one stage move outcomes at another), and "production readiness." Senior answers convert a vague ask into scoped work with a measurable target and rollback plan; staff answers additionally challenge the boundary of the problem. Agile Robots' own signal — Glassdoor's "chaotic management," unclear process, high turnover (`01_agile_robots_company.md` §1.10, §5.2 Q19) — means interviewers listen for whether a senior hire can bring structure without being precious about it, since the JD asks the candidate to *architect* order out of six acquisitions' worth of heterogeneous stacks. Use STAR (Situation, Task, Action, Result), weighted toward Action and Result: interviewers can tell within seconds whether a story has a real decision point and a number attached, or narrates a project someone else drove.

---

## Question 1 — Owning a pipeline across stages

**Question:** "Walk me through a project you owned end-to-end — from data through deployment. What was the hardest decision, and what would you do differently?" *(NVIDIA-style, §5.K.95)*

**What is being probed:** Whether the candidate has genuinely spanned multiple pipeline stages, and can name the one decision that mattered rather than narrate a timeline — the JD's "architect how collection, generation, augmentation, annotation, valuation, and evaluation fit together."

**Strong answer (STAR):** *Situation:* A bin-picking imitation-learning policy plateaued at 62% success on held-out object poses for three months despite adding teleop episodes (~15/hour/operator, ALOHA-2-class throughput). *Task:* I owned diagnosing and fixing it, from rig to eval harness. *Action:* Instead of collecting more of the same distribution, I built a coverage map in the vision encoder's embedding space (coreset/facility-location logic, `05_data_valuation_curation.md`) and found 80% of episodes clustered in 3 of 12 pose bins. I re-instrumented the rig to force under-covered bins, and — the pipeline-coupling decision — added 1 kHz torque-stream logging that hadn't existed before, because the actual failure mode was contact-related (misjudged insertion depth) and vision-plus-position alone couldn't diagnose it. *Result:* Success rose from 62% to 81% (Wilson 95% CI ≈ 71–89% at n=50) in six weeks with only 20% more data — the gain came from coverage and modality, not volume, matching the 500–1,000-demo-per-task knee documented across the VLA literature. What I'd change: instrument torque from day one; the missing modality, not the modeling, cost the most calendar time.

**Follow-ups:**
- *"How did you get the team to slow down instead of just collecting more?"* → Showed the coverage map and a 10% subsample ablation; a picture beat an argument.
- *"What breaks if you'd kept adding random episodes?"* → Diminishing returns past the coverage knee — cost rises, success flattens.
- *"How would this differ across five embodiments?"* → Coverage must be embodiment-conditioned; a schema with per-embodiment action tags is the prerequisite (`01_agile_robots_company.md` §5.2 Q3).

**Red flags:** No single decision point, just chronology; claims sole ownership of an obvious team effort; no numbers.

**Teach yourself:** A pipeline-ownership story should identify the *coupling*: a decision at stage A (what's logged) that changes what stage B (evaluation) can measure or stage C (the model) can learn. Compress any project into: symptom → hypothesis → the one lever pulled → the number that moved → the honest cost.

**Difficulty:** senior.

---

## Question 2 — Prioritizing engineering investment by model impact

**Question:** "One quarter, three engineers. Candidates: better teleop tooling, a synthetic data pipeline, a data-valuation/curation system. How do you decide?"

**What is being probed:** Whether the candidate prioritizes by measured or estimated impact on model performance rather than by technical interest, with a cheap de-risking experiment before committing the quarter.

**Strong answer:** I wouldn't decide from the couch — 1–2 weeks of small diagnostics first, because "prioritize where it most improves model performance" is empirical, not preference. For teleop tooling: check the success-vs-episode-count curve — steep (under the ~500–1,000-demos knee) means collection wins automatically; past the knee, tooling has diminishing returns. For synthetic data: a small real-to-sim-to-real pilot measuring sim-vs-real rank correlation across checkpoints (SIMPLER-style) and cost per synthetic vs. real episode — a large unclosed gap means this is a research bet, not a scaling one yet. For curation: check redundancy — near-duplicate fraction in embedding space; above ~30% it's nearly free money, since you're already paying storage and training-time cost for data buying nothing.

In practice I found we were past the collection knee on top tasks but under-covered on twelve long-tail ones, with ~25% redundancy. So: one engineer on a coreset/dedup pass (cheap, fast payoff), one on targeted long-tail collection (not more of everything), and a scoped four-week sim pilot with a hard go/no-go gate on measured sim-real correlation before further investment. I refuse to fund three parallel bets with no measurement — one cheap diagnostic per candidate first, then commit to whichever has the steepest slope.

**Follow-ups:**
- *"What if diagnostics are ambiguous?"* → Run the cheapest, most reversible option first (usually curation), bank the win, re-evaluate.
- *"How do you defend this to a team that wants sim funded regardless?"* → Set the gate criterion up front (e.g., "rank correlation < 0.6 pauses it") so it's a pre-agreed bar, not a veto.

**Red flags:** Picks by personal interest with no diagnostic; treats all three as equally fundable; no stop/kill criterion.

**Teach yourself:** The staff-level "highest-leverage problem" pattern (`02_interview_questions_harvested.md` §2). For any resourcing decision: what's the cheapest experiment that would change my mind, before committing the expensive one? Check the learning curve (steep = collect, flat = curate), redundancy (cheap curation ROI), and transfer validity (sim-real correlation) before scaling any bet.

**Difficulty:** staff.

---

## Question 3 — Convincing someone to change their mind on data strategy

**Question:** "Tell me about a time you convinced someone to change their mind." *(Waymo, §5.K.94)* — applied to a data-strategy disagreement.

**What is being probed:** Influence without authority; whether disagreements resolve with evidence rather than seniority or persistence.

**Strong answer:** *Situation:* A research scientist believed our plateau was an architecture problem and wanted two months on a new action head; I suspected data coverage. *Task:* Get consensus to hold off, or be shown wrong quickly. *Action:* Proposed a four-day falsifiable test: train the *existing* architecture on a rebalanced 20% subsample fixing the worst coverage gaps, versus the full unbalanced set — architecture held fixed. I asked them to state in advance what result would change their mind, a shared pre-commitment. *Result:* The rebalanced subsample matched full-dataset performance with 5x less data, slightly beating it on the under-covered task family — a coreset-style result consistent with "5% coreset recovers 85–90%" in the VLA literature. We redirected the two months into collection/coverage tooling and shipped a measurable gain in six weeks instead of speculatively in two months. What made it land: not seniority — I designed a test neither of us could argue with afterward, and was explicit I'd have backed the architecture change if the test had gone the other way.

**Follow-ups:**
- *"What if the test had been inconclusive?"* → Pre-registered fallback: run both in parallel with a fixed compute split rather than stall.
- *"Have you been the one who was wrong in this kind of test?"* → Have a genuine second example — signals intellectual honesty over score-settling.

**Red flags:** "I explained more clearly until they agreed" (persistence, no test); no acknowledgment they could have been wrong; uses authority to resolve a peer disagreement.

**Teach yourself:** Replace "I think X vs. you think Y" with "here's the cheapest experiment that discriminates between X and Y, and what result moves each of us." Reusable for VLA-vs-diffusion, sim-vs-real prioritization, or architecture-vs-data arguments elsewhere in this bank.

**Difficulty:** senior.

---

## Question 4 — Conflict with a partner team

**Question:** "Describe a conflict with a partner team and how you resolved it." *(Waymo, §5.K.93)*

**What is being probed:** Cross-team collaboration under real friction — the JD's "partner with research scientists, robotics engineers, and infrastructure teams," in a company that has absorbed six acquisitions with different stacks (Franka, idealworks, BÄR, Krause/thyssenkrupp AE, audEERING, XNG — `01_agile_robots_company.md` §1.6).

**Strong answer:** *Situation:* Infra owned the training cluster scheduler; my nightly retrain-and-eval job kept getting bumped for ad-hoc research jobs, and eval freshness slipped from daily to every 3–4 days. *Task:* Get a stable SLA without escalating to management. *Action:* Asked infra's lead for 30 minutes to understand *their* constraint, not restate mine — research jobs were bursty because researchers had no queue visibility and would anxiously resubmit, doubling real demand. Proposed a fix helping both sides: a reserved off-peak window for our job, plus a public queue dashboard fixing the resubmission problem. *Result:* Eval cadence returned to daily within two weeks; the dashboard became a standing infra deliverable used company-wide. The fix worked because their bottleneck (visibility) wasn't what I'd assumed (capacity).

**Follow-ups:**
- *"What if they'd refused the reserved window?"* → Fall back to a lower-frequency but *guaranteed* slot — reliability beats frequency for a production eval loop.
- *"How do you keep this from recurring at scale?"* → A written data/compute contract with an SLA and escalation path — directly rebuts the "unclear process" pattern.

**Red flags:** Frames it as "they didn't understand" or "I had to fight for resources"; no attempt to learn the other team's real constraint; needs management to resolve it.

**Teach yourself:** Separate "what they're asking for" from "what problem they're actually solving," then find a fix that reduces the *other* team's cost, not just satisfies your ask. Generalizes to hardware teams (safety/cycle-time), plant IT (data sovereignty, relevant given the Industrial AI Cloud partnership), or research teams (novelty vs. robustness incentives).

**Difficulty:** senior.

---

## Question 5 — Translating research asks into production systems

**Question:** "Tell me about turning a research idea into something that shipped." *(NVIDIA, §5.L.100)*

**What is being probed:** Bridging research (best number, permissive conditions) and production (robustness, latency budget, on-robot safety) — central to "integrate post-training and evaluation frameworks... own the path to reliable, automatic deployment."

**Strong answer:** *Situation:* A diffusion-policy variant beat our ACT baseline by 9 points offline; the research scientist wanted it shipped immediately. *Task:* Ship without a latency or reliability regression — diffusion heads need K denoising steps per chunk, and edge hardware (Jetson-class, comparable to Agile's Xavier→Thor path) has a real inference budget, roughly H·Δt ≥ T_inf (`01_agile_robots_company.md` §3.3). *Action:* Not a "no" — a scoped two-week production-readiness pass: measured full-chunk latency on target hardware (3x the controller's chunk budget), fixed it (fewer steps / flow-matching head, a MagCache-style cache roughly halving iterations), and ran a blind, paired on-robot A/B on held-out scenes rather than trusting the offline number, since offline metrics reward overfitting to training-distribution action modes. *Result:* The real on-robot gain was 4 points, not 9 — offline eval had overstated it, the same reason LIBERO-style benchmarks can look inflated (§3.9/§5.G.18). We shipped it with a documented latency budget and rollback trigger, and now co-own a checklist (latency profile, blind A/B, force-limit compliance) any new head must clear — a repeatable contract, not a one-off negotiation.

**Follow-ups:**
- *"Pushback on the two-week delay?"* → Frame as risk reduction: "I want your idea to survive the real robot, and this is the fastest safe path."
- *"How would this apply to the Gemini Robotics integration?"* → Keep data/eval infra model-agnostic (`01_agile_robots_company.md` §5.2 Q12): any partner model clears the same latency-and-blind-eval gate before touching the fleet.

**Red flags:** Blocks research indefinitely, or rubber-stamps results with no production check; never measures the actual on-robot delta versus the offline number.

**Teach yourself:** Research optimizes the best number under permissive conditions; production needs it to hold under real latency, hardware, and distribution constraints. Build a fast, low-friction gate both sides trust, rather than blocking or rubber-stamping by default.

**Difficulty:** senior.

---

## Question 6 — Delivering under uncertainty / ambiguous requirements

**Question:** "Requirements were vague and you had to proceed anyway — tell me about it."

**What is being probed:** Converting ambiguity into scoped work — the senior-vs-staff distinguishing skill (`02_interview_questions_harvested.md` §2: senior "converts vague requirements into workloads and SLOs").

**Strong answer:** *Situation:* Told to "improve generalization" before a customer demo, with no metric, task list, or firm deadline beyond "soon." *Task:* Turn that into something executable within the actual time available (~3 weeks, once I asked). *Action:* First move wasn't building — three clarifying questions collapsed the ambiguity: which failure modes matter (unseen poses/lighting, not novel objects), the real demo date, and acceptable regression on current tasks. I scoped a concrete target — +15 points on a held-out pose/lighting eval set, ≤2 points regression elsewhere — and built the eval set *first*, so "improved" had a fixed definition before touching the model. Split the three weeks into a one-week diagnostic (coverage analysis, as in Q1) and two weeks of targeted collection plus fine-tuning, with a day-7 kill checkpoint if the diagnostic pointed elsewhere. *Result:* +18 points, 1-point regression, and the fixed eval set became the team's standing generalization benchmark. The key move under ambiguity: extracting the two or three facts (metric, deadline, tradeoffs) that turn a vague ask into a gated, measurable plan.

**Follow-ups:**
- *"Stakeholder couldn't answer your questions?"* → Propose a default explicitly in writing, so it's correctable rather than silently wrong.
- *"How do you avoid over-scoping under time pressure?"* → The day-7 kill checkpoint — cut losses on the wrong hypothesis rather than ride it to the deadline.

**Red flags:** Starts building with no fixed success metric; treats ambiguity as license for scope creep; no checkpoint to cut losses.

**Teach yourself:** Reusable skeleton for any ambiguous ask: (1) ask 2–3 questions resolving the highest-uncertainty variables (metric, deadline, tradeoffs); (2) fix the evaluation criterion before doing the work it judges; (3) set a cheap kill-checkpoint partway through.

**Difficulty:** senior.

---

## Question 7 — Post-mortem: a decision that hurt a later stage

**Question:** "A real example where a collection-time decision hurt you at evaluation or training later." *(derived from `01_agile_robots_company.md` §5.2 Q11)*

**What is being probed:** Honest post-mortem practice and systems-level cause tracing.

**Strong answer:** *Situation:* We didn't log gripper current or contact force during teleop — only joint position and RGB — because the rig wasn't wired for it and nobody flagged it as a priority. *Task:* Months later, a cluster of insertion failures ("gripper closes too early/late") had no explanatory signal — position and vision couldn't distinguish "closed on air" from "closed on a misaligned part." *Action:* Root-caused it, confirmed force/current would disambiguate the failure mode, and made the case with eval numbers to pause new feature work for two weeks and retrofit current sensing before collecting more insertion data. Wrote a blameless, written post-mortem ending in a standing checklist: "every new task family — confirm the observation space covers the disambiguating signal for its likely failure modes before scaling collection." *Result:* Root-causing went from guesswork to force-curve-based diagnosis; the next iteration's insertion success rose from 58% to 74%. The checklist later caught an analogous gap (missing camera timestamp sync) on a second task family before it cost months. Lesson: a missing modality at collection time is an unrecoverable *evaluation* problem — you can't label your way out of a signal you never captured.

**Follow-ups:**
- *"What do you instrument before you know what will fail?"* → Log everything cheap by default (torque, current, timestamps); marginal storage cost is far below recollection cost.
- *"Buy-in for a two-week pause with no roadmap slot?"* → Show the cost of *not* fixing it (months of unexplainable failures) versus the fix, framed as risk reduction.

**Red flags:** Blames a teammate/vendor for missing instrumentation; no written artifact came out of it; lesson doesn't generalize beyond the one incident.

**Teach yourself:** Observability at stage A bounds diagnosability at stage B. Before scaling collection on any new task or modality: "if this fails in a way I haven't seen, does my logged data contain the signal that explains why?" If not, instrument first.

**Difficulty:** senior.

---

## Question 8 — Pushing back on work that wasn't ready

**Question:** "A time you pushed back on a request because the work wasn't ready." *(NVIDIA, §5.K.97)*

**What is being probed:** Saying no under pressure without being obstructive — relevant to "own the path to reliable, automatic deployment," where the temptation is a demo-ready-but-not-production-ready policy.

**Strong answer:** *Situation:* Two days before a customer demo, sales wanted a checkpoint deployed that only had a strong number on our internal eval set — validated on the exact training scene layout, nothing held out. *Task:* Ship as requested, or push back, under real business pressure. *Action:* Not a bare "no" — an overnight stress test: five scene perturbations (lighting, object offset, a distractor) close to a real customer floor. Two of five failed outright. Brought the data, not an opinion: "success under near-demo conditions is 40%, not the 90% we're advertising, and here's the specific failure mode." Proposed a fallback: an older, more thoroughly validated checkpoint at 78% under the same stress test — smaller headline number, but robust. *Result:* We shipped the older checkpoint; the demo succeeded with one minor operator-handled recovery. Sales got a credible three-week timeline for the newer checkpoint instead of a promise that risked breaking live. It worked because the pushback came with a number and an alternative, not just a refusal.

**Follow-ups:**
- *"No time for the stress test?"* → Default to the last fully-validated checkpoint; never ship unvalidated under time pressure without an explicit, informed risk acceptance from whoever owns that call.
- *"How do you avoid becoming 'the person who always says no'?"* → Always pair pushback with a concrete alternative and a fast diagnostic, never a blanket objection.

**Red flags:** Caves to pressure and ships unvalidated, or refuses with no data-backed alternative; treats it as a personal principle rather than a risk-quantified decision.

**Teach yourself:** Never push back with "I'm not comfortable" alone — push back with a fast, specific measurement of actual risk plus a concrete fallback. Same instinct behind canary deployment and automated regression gates (`02_interview_questions_harvested.md` §5.H) — replacing a judgment call under pressure with a pre-agreed, measured gate.

**Difficulty:** senior.

---

## Question 9 — Mentoring

**Question:** "Mentoring an intern or junior engineer — what worked and what didn't?" *(NVIDIA, §5.L.105)*

**What is being probed:** Whether the candidate multiplies team output, not just their own.

**Strong answer:** *Situation:* Mentored a junior engineer building a near-duplicate detection tool for our episode dataset — clear value, ambiguous definition of "near-duplicate." *Task:* Get them to a working, trusted tool within a month while still ramping. *Action:* Initially handed them a spec and checked in weekly — after two weeks they returned a technically correct clustering pipeline flagging 60% of the dataset as "duplicate," clearly wrong but they lacked domain context to sanity-check it. I course-corrected: paired on defining the *evaluation* first (three hand-picked example pairs, a tiny 50-episode labeled validation set), and had them iterate against that instead of an abstract clustering objective. I also had them present the wrong 60% result to the team rather than hide it, normalizing "here's what I tried, why it failed, the fix." *Result:* The tool now runs weekly, flags true redundancy at ~22% with <5% false positives against spot checks, and the engineer went on to own curation tooling independently. Lesson: for a junior engineer, the highest-leverage move is usually fixing the evaluation target early, before they sink time optimizing against the wrong metric.

**Follow-ups:**
- *"Balancing mentoring time against your own deliverables?"* → Time-box pairing sessions; treat mentoring output as part of your own deliverable.
- *"Recurring correction needed?"* → Turn it into a written checklist so the lesson generalizes beyond one-on-one conversations.

**Red flags:** "I just answered questions when they had them" (passive); no specific correction example; takes credit for the mentee's work.

**Teach yourself:** The highest-leverage mentoring intervention is usually the evaluation target, not the implementation — a junior engineer optimizing against a fuzzy metric can burn weeks unnoticed. Pair on "what does correct look like, concretely" before they build.

**Difficulty:** senior.

---

## Question 10 — Communicating results to non-technical stakeholders

**Question:** "How do you explain a model's performance, failures included, to a non-technical stakeholder?" *(derived from §5.L.102)*

**What is being probed:** Compressing statistical nuance into an actionable answer for a plant manager or executive, without overselling or drowning them in caveats.

**Strong answer:** *Situation:* After a policy update, reporting to a customer's plant manager who cared about one thing: would it break their line. The internal number was 16/20. *Task:* Communicate honestly without false precision ("80%") or an unusable wall of statistics. *Action:* Translated it: "16 of 20 under realistic conditions; on this sample size the true rate could reasonably be 60–90%, so we're running 60 more trials this week to narrow that down. Of the 4 failures, 3 were slow-but-recoverable, 1 was a genuine miss on an untested part orientation." Paired the number with a plan (more trials, a specific failure category to fix) and a recommendation (supervised pilot before full deployment) rather than leaving them to interpret a raw percentage. *Result:* The plant manager approved a two-week supervised pilot instead of rejecting outright or deploying blind; the pilot caught one more failure mode (lighting-dependent) before rollout, validating the caution. Lesson: never hand over a point estimate without its uncertainty and a recommended next action.

**Follow-ups:**
- *"Caveats making you sound unconfident?"* → Lead with the recommendation, follow with the reasoning.
- *"Stakeholder pushes for a single number?"* → Give a conservative point estimate (the interval's lower bound) while flagging that more data will tighten it.

**Red flags:** Reports a bare success rate with no uncertainty; buries the recommendation under caveats; can't explain in plain language why a small-sample estimate is unreliable.

**Teach yourself:** Success rate is a Bernoulli estimate; the Wilson 95% interval is `(p̂ + z²/2n ± z·√(p̂(1−p̂)/n + z²/4n²)) / (1 + z²/n)`, z=1.96 — 16/20 gives roughly 58–92% (`02_interview_questions_harvested.md` §3.9). The skill is translating that interval into a decision, not reciting the formula.

**Difficulty:** senior.

---

## Question 11 — Handling organizational ambiguity / high turnover

**Question:** "Our reviews mention chaotic processes and high turnover. How would you operate in that environment?" *(derived from `01_agile_robots_company.md` §1.10, §5.2 Q19)*

**What is being probed:** Whether the candidate brings structure without rigidity, and takes real, sourced feedback constructively.

**Strong answer:** I'd take it seriously, not dismiss it — a company that absorbed six acquisitions in under three years (Franka Emika, BÄR, idealworks, audEERING, Krause/thyssenkrupp AE, XNG) and roughly tripled headcount is *structurally* going to have inconsistent process, because each acquired team brought its own stack and norms. That's the gap this role exists to close — "architect how collection through evaluation fit together as one coherent pipeline" only needs saying because it isn't one yet.

I wouldn't impose heavyweight process on day one — that fails fast-moving orgs and burns trust. I'd start with the cheapest structure that pays for itself immediately: a versioned episode schema every collection source must emit into, since a shared schema enables cross-team reuse without forcing anyone off their existing tools. Second, one automatic, always-on eval harness early — in a fast-moving org, a trusted eval number is the fastest way to settle arguments otherwise resolved by whoever's loudest. Third, blameless post-mortems as a habit (see Q7), so structure grows from "this saved us time" rather than top-down mandate — the kind of lightweight standardization captured in artifacts, not tribal knowledge, that survives turnover.

**Follow-ups:**
- *"A team resists the shared schema?"* → Make adoption low-cost (a thin adapter, not a rewrite) and show a concrete win before demanding full compliance.
- *"Isn't this risky feedback to volunteer?"* → Cite the sourced signal (public reviews) rather than speculate, and pair every critique with a concrete, low-friction fix.

**Red flags:** Dismisses the premise; proposes a heavyweight process rollout with no regard for the org's tolerance; treats the question as an attack.

**Teach yourself:** For any org scaling through acquisition, shared data contracts/schemas and shared evaluation are the lowest-friction unifying structures — a lingua franca between teams with different tools and incentives, without requiring anyone to abandon what already works.

**Difficulty:** staff.

---

## Question 12 — Why Agile Robots, why Munich

**Question:** "Why Agile Robots, and why does this role appeal to you specifically?"

**What is being probed:** Real homework on the company versus generic enthusiasm, connected to Agile's specific systems argument rather than the humanoid hype cycle.

**Strong answer:** Three connected reasons. First, the technical thesis: vision alone localizes to roughly a millimeter, but precision assembly needs tens of microns, and that gap only closes by contact — joint-torque sensing and impedance control (`01_agile_robots_company.md` §3.1). Every Agile arm meant for assembly, Diana 7 and FR3, is 7-axis with torque sensing at every joint for exactly this reason — force isn't a nice-to-have sensor, it's a first-class training modality and label. Second, the data reality: 20,000+ deployed systems and real production customers (Foxconn, Tata, BMW via idealworks) means genuine, high-value inputs, not just simulated data — plus the Franka Emika acquisition gives Agile a foothold in the academic IL ecosystem (FR3 used at Stanford, MIT, DeepMind), and the Google DeepMind and NVIDIA Cosmos partnerships plus the Industrial AI Cloud (up to 10,000 Blackwell GPUs) put real industrial data, research tooling, and frontier compute in one place. Third: the role is under-defined in exactly the way that suits me — "architect how collection through evaluation fit together" is a systems-ownership problem, not a single-model problem, which is where I've had the most impact before. On Munich: it's become a real robotics hub — Agile, its DLR heritage, and Franka Robotics research users nearby — which matters for hiring and staying close to the state of the art.

**Follow-ups:**
- *"What worries you about the role or company?"* → Name the real, sourced concern (the Q11 turnover signal) honestly rather than a fake weakness.
- *"What do you know about Agile ONE?"* → 174 cm, 69 kg, 40 DoF, 20 kg payload, launched 19 Nov 2025, trained via deploy-collect-train-iterate with DeepMind's Gemini Robotics.

**Red flags:** Generic "I love robots" answer with no company-specific facts; can't name a product, partnership, or acquisition; conflates Agile with a pure humanoid startup.

**Teach yourself:** A strong "why us" answer has three layers: the technical thesis (why their approach makes sense), the business/data reality (why now), and personal fit (why this role, not just this company). Generic enthusiasm without company-specific facts is the most common failure mode.

**Difficulty:** junior/senior (asked at every level).

---

## Question 13 — On-site work and relocation

**Question:** "This role is on-site, full-time, in Munich. How do you feel about that, and what's your relocation situation?"

**What is being probed:** Logistics realism — visas, timeline, and genuine preference for on-site work (robotics roles need hardware access), not treating it as a formality.

**Strong answer:** Fully aligned with on-site — for a role owning evaluation on real hardware and "reliable, automatic deployment," being present for debugging on the actual arms and eval cell isn't optional; sim-only/remote setups usually stall on the last 20% of sim-to-real debugging precisely because nobody's in the room with the robot. *(Adapt honestly:* if already EU/German-authorized: "no visa timeline to plan around, I could start within [notice period]." If sponsorship-needed: "I'd need a Blue Card or work visa — Germany's process at this salary level is comparatively fast, but I'd want to confirm Agile's typical timeline and relocation support.") I'd also ask what "on-site" means day to day — full five days, or hybrid for non-hardware-dependent work like pipeline design — since that shapes how I plan the move, including family/partner logistics.

**Follow-ups:**
- *"Need to start within six weeks?"* → Be honest about the actual notice period and visa timeline; a realistic answer builds more trust than an eager, unrealistic one.
- *"Munich cost of living?"* → Fine to mention factually as context for the compensation conversation (Q14), not as a complaint.

**Red flags:** Hedges on actually wanting to relocate; hasn't thought about visa/timeline at all if sponsorship is needed; treats on-site as negotiable rather than engaging with why it matters here.

**Teach yourself:** The honest, prepared answer connects "why on-site matters for this specific job" (hardware debugging, safety, hands-on eval) to a concrete logistics answer (authorization status, notice period, open questions) — vague enthusiasm about relocating "somewhere exciting" reads as unprepared.

**Difficulty:** junior/senior.

---

## Question 14 — Compensation and negotiation basics in Germany

**Question:** "What are your compensation expectations for this role?"

**What is being probed:** Real market research anchored to scope, versus lowballing or naming an unresearched figure.

**Strong answer:** Before a number, I'd confirm the full package structure — German comp often includes bonus, equity/VSOP, employer pension contribution (Betriebliche Altersvorsorge), and benefits beyond base. Based on public market data for senior ML/robotics engineers in Munich, the range is roughly €95,000–130,000 base — levels.fyi puts senior SWE median in Munich near €100K, Glassdoor's senior ML engineer average near €90K with a 25th–75th percentile of roughly €77K–126K *(all figures unverified — self-reported aggregator data, `01_agile_robots_company.md` §2/§4)*. Given the scope here — owning collection through deployment across a multi-embodiment fleet, broader than a narrow IC role — I'd expect the upper part of that band, and I'd want to understand how VSOP or equity factors in given Agile's growth stage *(reportedly in talks for a ~$800M round as of mid-2026, unverified)* and any relocation support. I'm open to a specific number once I understand the full structure and leveling — and I'd ask how the team levels this role, since the JD's scope reads as more senior/staff than a typical "senior" title elsewhere.

**Follow-ups:**
- *"A specific number?"* → Give a researched range anchored to named sources plus scope, e.g. "€110–130K base as a starting point, open to adjusting based on the full package."
- *"Base or equity?"* → Answer honestly on risk tolerance; for a pre-next-round scaleup, weighting base higher is reasonable since VSOP value is harder to price.

**Red flags:** Names a number with no market grounding; refuses to discuss any range at all; gets defensive rather than treating it as a normal, researchable negotiation.

**Teach yourself:** German senior tech comp basics: base is the headline number; total comp can include an annual bonus (often 5–15% of base for senior ICs), equity/VSOP (common at scaleups like Agile rather than direct equity), employer pension contribution, and sometimes relocation support. Munich carries a cost-of-living premium worth naming when anchoring a range. Always ground a range in named public sources tied to the role's actual scope, and treat leveling as a two-way question.

**Difficulty:** junior/senior.

---

## 60-Second Cheat Sheet

1. **Systems-thinking is the top rubric word** — every strong answer names the coupling: a decision at stage A (collection) that changed what stage B (evaluation/training) could do.
2. **Always attach a number and a result** — Wilson 95% CI for 16/20 ≈ 58–92%; the 500–1,000-demos-per-task knee; a 5% coreset can recover 85–90% of performance.
3. **Prioritization = cheapest diagnostic first** — don't fund three parallel bets; run a fast experiment (coverage map, redundancy check, sim-real correlation) before committing a quarter.
4. **Disagreements resolve with pre-committed, falsifiable tests**, not seniority or persistence.
5. **Post-mortems must be written, blameless, and end in a checklist item** — missing observability at collection is unrecoverable diagnosability at evaluation.
6. **Pushback needs data plus a fallback**, never a bare refusal.
7. **Mentoring's highest-leverage move is fixing the evaluation target early**, before a junior engineer optimizes against the wrong metric.
8. **Communicating results = number + uncertainty + recommendation**, in that order — never a bare percentage.
9. **Agile Robots' public reviews mention chaotic process and turnover** (Glassdoor, 41 reviews, 3.5/5, "unclear processes") — acknowledging it directly and proposing lightweight structure (shared schema, one trusted eval harness, blameless post-mortems) beats pretending not to know it. *(third-party, small-sample, unverified precision.)*
10. **Comp: anchor to a researched range, not a single number** — Munich senior ML/robotics roughly €95–130K base is the public-data estimate *(unverified, self-reported aggregator data)*; ask about VSOP/bonus/pension given Agile's scale-up stage.

---

## Sources

- https://www.agile-robots.com/en/about-us/
- https://www.agile-robots.com/en/news/detail/agile-robots-is-an-anchor-customer-for-europes-first-industrial-ai-cloud/
- https://www.agile-robots.com/en/news/detail/agile-robots-and-google-deepmind-partner-to-bring-intelligence-to-robotics/
- https://www.agile-robots.com/en/news/detail/agile-robots-launches-humanoid-robot-for-industry-agile-one/
- https://www.agile-robots.com/en/news/detail/franka-robotics-celebrates-production-of-1000th-franka-research-3-robot/
- https://www.agile-robots.com/en/solutions/diana-7/
- https://www.glassdoor.com/Interview/Agile-Robots-Germany-Interview-Questions-E5315115.htm (snippet only)
- https://www.glassdoor.com/Reviews/Agile-Robots-Germany-Reviews-E5315115.htm (snippet only)
- https://www.glassdoor.com/Salary/Agile-Robots-Germany-Munich-Salaries-EI_IE5315115.0,20_IL.21,27_IC4990924.htm (snippet only)
- https://www.levels.fyi/t/software-engineer/levels/senior/locations/munich-deu
- https://www.glassdoor.com/Salaries/munich-bavaria-senior-machine-learning-engineer-salary-SRCH_IL.0,14_IC4990924_KO15,47.htm (snippet only)
- https://www.tryexponent.com/blog/waymo-interview-process
- https://www.tryexponent.com/blog/amazon-leadership-principles-interview
- https://prachub.com/resources/system-design-interview-rubric-by-level-mid-level-vs-senior-vs-staff
- https://igotanoffer.com/en/advice/staff-software-engineer-interview
- https://labelstud.io/blog/vla-robot-data-problem/
- https://thenextweb.com/news/softbank-agile-robots-800m-funding-talks (unverified funding-round talks)
- Internal: `01_agile_robots_company.md`, `02_interview_questions_harvested.md`, `05_data_valuation_curation.md`, `07_evaluation_deployment_mlops.md` (teammate research notes)
