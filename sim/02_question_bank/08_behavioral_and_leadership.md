# Behavioral and Leadership

*Simplified and re-ordered by how often each question is asked (updated 2026-09-10). Question numbers are stable IDs: the interview script's references (e.g. "QB01 Q2") still point to the same questions. The full technical answers, with every source, are preserved in [detailed/08_behavioral_and_leadership.md](detailed/08_behavioral_and_leadership.md).*

**How interviewers probe this area.** Behavioral rounds test the same systems judgment as the technical rounds, applied to people, time, and organizations. The rubric words that keep recurring: ownership, impact, systems thinking, production readiness. Use STAR (Situation, Task, Action, Result), spend most of the time on Action and Result, and attach a number.

**Legend:** 🔥🔥🔥 asked constantly · 🔥🔥 common · 🔥 deep cut · 🆕 added in the 2026-09-10 update. Answer shape: say the answer in one sentence, explain why, put a number on it, name the trade-off. See [00_most_asked_index.md](00_most_asked_index.md) for the cross-topic study order.

## Study order (most asked first)

| How often | Question | Level |
|---|---|---|
| 🔥🔥🔥 | [Q1. Walk me through a project you owned end to end, from data to deployment. What was the hardest decision?](#q1) | Senior |
| 🔥🔥🔥 | [Q3. Tell me about a time you convinced someone to change their mind.](#q3) | Senior |
| 🔥🔥🔥 | [Q4. Describe a conflict with a partner team and how you resolved it.](#q4) | Senior |
| 🔥🔥🔥 | [Q5. Tell me about turning a research idea into something that shipped.](#q5) | Senior |
| 🔥🔥🔥 | [Q7. Your first hypothesis was wrong, or a collection decision hurt you later. How did you find out and fix it?](#q7) | Senior |
| 🔥🔥🔥 | [Q8. Tell me about pushing back on a request because the work wasn't ready.](#q8) | Senior |
| 🔥🔥🔥 | [Q12. Why Agile Robots, and why this role?](#q12) | Junior |
| 🔥🔥 | [Q2. One quarter, three engineers: better teleop tooling, a synthetic-data pipeline, or data curation. How do you decide?](#q2) | Staff |
| 🔥🔥 | [Q6. Requirements were vague and you had to proceed anyway. What did you do?](#q6) | Senior |
| 🔥🔥 | [Q9. Mentoring an intern or junior engineer: what worked and what didn't?](#q9) | Senior |
| 🔥🔥 | [Q10. How do you explain model performance, including failures, to a non-technical stakeholder?](#q10) | Senior |
| 🔥🔥 | [Q11. Reviews mention chaotic processes and high turnover. How would you operate in that environment?](#q11) | Staff |
| 🔥🔥 | [Q13. This role is on-site in Munich. How do you feel about that, and what's your relocation situation?](#q13) | Junior |
| 🔥🔥 | [Q14. What are your compensation expectations?](#q14) | Junior |
| 🔥🔥 | [Q15. How do you balance technical debt against a deadline?](#q15) | Senior |

---

## 🔥🔥🔥 Asked constantly

*Shows up in most robotics/ML loops or was reported verbatim at robot-learning companies.*

<a id="q1"></a>

### Q1. Walk me through a project you owned end to end, from data to deployment. What was the hardest decision?

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA · Waymo

> [!TIP]
> **30-second answer.** Pick one story with a real decision point, where a choice at one stage (what you logged, how you collected) changed a result at another stage (success rate, an eval number). Tell it in under two minutes with numbers, and say what you'd do differently.

> [!NOTE]
> **Picture it.** A detective story: symptom, hypothesis, the one clue you chased, the outcome.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** bin-picking policy stuck at 62% on held-out poses for 3 months despite more teleop.
- **T:** own the diagnosis and fix, rig to eval.
- **A:** coverage map showed 80% of episodes in 3 of 12 pose bins; re-targeted collection and added 1 kHz torque logging because failures were contact-related.
- **R:** 62% → 82% (41/50, CI ≈ 69-90%) in six weeks with only 20% more data. Would log torque from day one.

> [!CAUTION]
> **Don't say:** A timeline with no decision, no numbers, or claiming a team effort as solo work.

**Follow-ups**

- *How did you get the team to stop collecting more of the same?* → Showed the coverage map and a 10% subsample ablation. A picture beat an argument.

---

<a id="q3"></a>

### Q3. Tell me about a time you convinced someone to change their mind.

**🔥🔥🔥 Asked constantly** · Senior · Reported: Waymo

> [!TIP]
> **30-second answer.** Show that you resolved it with a test both sides agreed to in advance, not with seniority or persistence, and that you would have changed your own mind if the result had gone the other way.

> [!NOTE]
> **Picture it.** Instead of arguing about who's faster, agree on the race and run it.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** a scientist wanted two months on a new action head; you suspected data coverage.
- **A:** four-day test: same architecture on a rebalanced 20% subsample vs the full set; both wrote down in advance what result would change their mind.
- **R:** the rebalanced subset matched the full set with 5× less data; the two months went to coverage tooling.

> [!CAUTION]
> **Don't say:** "I explained it more clearly until they agreed."

---

<a id="q4"></a>

### Q4. Describe a conflict with a partner team and how you resolved it.

**🔥🔥🔥 Asked constantly** · Senior · Reported: Waymo

> [!TIP]
> **30-second answer.** Show that you first understood the other team's real constraint, then found a fix that lowered their cost too, without escalating.

> [!NOTE]
> **Picture it.** Two neighbors fighting over a fence usually just need a gate.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** your nightly retrain-and-eval kept getting bumped from the shared cluster; eval freshness slipped to every 3-4 days.
- **A:** 30 minutes with the infra lead: researchers had no queue visibility and re-submitted jobs, doubling demand. Proposed a reserved off-peak slot plus a public queue dashboard.
- **R:** daily evals within two weeks; the dashboard became a company-wide tool.

> [!CAUTION]
> **Don't say:** "They didn't understand" or "I had to fight for resources".

---

<a id="q5"></a>

### Q5. Tell me about turning a research idea into something that shipped.

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA

> [!TIP]
> **30-second answer.** Not a "no" and not a rubber stamp: a short, scoped production-readiness pass. Measure latency on target hardware, fix it, run a blind on-robot A/B instead of trusting the offline number, then ship with a latency budget and a rollback trigger. Turn it into a reusable checklist.

> [!NOTE]
> **Picture it.** A prototype car still has to pass crash tests before it's sold.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** a diffusion head beat the ACT baseline by 9 points offline.
- **A:** chunk latency was 3× the budget; fewer steps + caching fixed it; blind paired on-robot A/B.
- **R:** real gain was 4 points, not 9. Shipped with a rollback trigger; the checklist now applies to every new head.

> [!CAUTION]
> **Don't say:** Blocking research indefinitely, or never measuring the on-robot delta.

---

<a id="q7"></a>

### Q7. Your first hypothesis was wrong, or a collection decision hurt you later. How did you find out and fix it?

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA

> [!TIP]
> **30-second answer.** Tell a blameless post-mortem: what you missed, how you traced it, the fix, and the written artifact (a checklist) that prevents it next time. The lesson: a signal you never logged can't be recovered later.

> [!NOTE]
> **Picture it.** If the flight recorder wasn't on, you'll never know why the plane shook.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** teleop logged joints and RGB only, no gripper current or contact force.
- **T:** months later, insertion failures ("closes too early/late") had no explanatory signal.
- **A:** proved force would disambiguate; paused two weeks to retrofit sensing; wrote a checklist: confirm the observation space covers each task's likely failure modes before scaling.
- **R:** 58% → 74%; the checklist later caught missing camera sync on another task.

> [!CAUTION]
> **Don't say:** Blaming someone else, or a lesson that doesn't generalize.

---

<a id="q8"></a>

### Q8. Tell me about pushing back on a request because the work wasn't ready.

**🔥🔥🔥 Asked constantly** · Senior · Reported: NVIDIA

> [!TIP]
> **30-second answer.** Push back with a fast measurement and an alternative, never a bare refusal.

> [!NOTE]
> **Picture it.** "Not that bridge, it failed the load test. Take this one, it's slower but safe."

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** two days before a customer demo, sales wanted a checkpoint validated only on the training layout.
- **A:** overnight stress test with 5 realistic perturbations: 40% under near-demo conditions, not 90%. Offered an older checkpoint at 78% under the same test.
- **R:** the demo succeeded; sales got a credible 3-week timeline for the new one.

> [!CAUTION]
> **Don't say:** Caving, or refusing without data.

---

<a id="q12"></a>

### Q12. Why Agile Robots, and why this role?

**🔥🔥🔥 Asked constantly** · Junior · Reported: Asked everywhere

> [!TIP]
> **30-second answer.** Three layers. The technical thesis: vision gets you to about a millimeter, precision assembly needs hundredths, and joint-torque sensing plus impedance control closes that gap, which is why force is a first-class data modality here. The data reality: 20,000+ installed systems, real production customers, Franka's research platform, and partnerships with Google DeepMind and NVIDIA plus serious compute. Personal fit: the role is about making collection, simulation, curation, evaluation, and deployment work as one system.

> [!NOTE]
> **Picture it.** Why this orchestra: the instruments (torque-sensing arms), the audience (real factories), and the part only you can play.

**Model story** *(worked example: swap in your own story and numbers)*

- Name products: Diana 7, FR3, Agile Hand, Agile ONE, AgileCore.
- Munich: DLR heritage, Franka Robotics, a real robotics hub.
- Have a sincere "what worries you" answer ready.

> [!CAUTION]
> **Don't say:** "I love robots" with no company-specific facts.

---

## 🔥🔥 Common

*Regularly asked for robot-learning roles; expect several of these.*

<a id="q2"></a>

### Q2. One quarter, three engineers: better teleop tooling, a synthetic-data pipeline, or data curation. How do you decide?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Don't decide from opinion. Spend 1-2 weeks on cheap diagnostics: the success-vs-episodes learning curve (steep → collect more), redundancy in the dataset (high → curation is nearly free money), and a small sim-to-real correlation pilot (low → sim is still a research bet). Then fund whichever has the steepest measured slope, with kill criteria agreed in advance.

> [!NOTE]
> **Picture it.** Test-drive before you buy the fleet.

**Model story** *(worked example: swap in your own story and numbers)*

- Example split: one engineer on dedup/coreset, one on targeted long-tail collection, a 4-week sim pilot with a go/no-go gate.
- If ambiguous: do the cheapest, most reversible option first.

> [!CAUTION]
> **Don't say:** Picking by personal interest, or funding three bets with no measurement.

---

<a id="q6"></a>

### Q6. Requirements were vague and you had to proceed anyway. What did you do?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Ask the two or three questions that remove the most uncertainty (metric, deadline, acceptable trade-offs), fix the evaluation before building, and set a kill checkpoint partway through.

> [!NOTE]
> **Picture it.** Before building a house for "a family", ask how many people and what the budget is.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** "improve generalization before the demo", no metric, no date.
- **A:** found out: unseen poses and lighting mattered, ~3 weeks. Built the held-out eval set first. One week of diagnosis, two of targeted collection, a day-7 kill checkpoint.
- **R:** +18 points with 1 point of regression; the eval set became the team benchmark.

> [!CAUTION]
> **Don't say:** Building before defining success.

---

<a id="q9"></a>

### Q9. Mentoring an intern or junior engineer: what worked and what didn't?

**🔥🔥 Common** · Senior · Reported: NVIDIA · Waymo

> [!TIP]
> **30-second answer.** Show a real correction: what you tried, why it didn't work, what you changed. The best lever is usually fixing the evaluation target early, before they optimize the wrong thing.

> [!NOTE]
> **Picture it.** Show someone where the finish line is before they start running.

**Model story** *(worked example: swap in your own story and numbers)*

- **S:** a junior engineer building near-duplicate detection flagged 60% of the data as duplicates.
- **A:** paired on defining evaluation first (hand-picked pairs, a 50-episode labeled set); had them present the failed result to normalize learning out loud.
- **R:** tool runs weekly at ~22% true redundancy, <5% false positives; they now own curation tooling.

> [!CAUTION]
> **Don't say:** "I answered questions when they had them."

---

<a id="q10"></a>

### Q10. How do you explain model performance, including failures, to a non-technical stakeholder?

**🔥🔥 Common** · Senior

> [!TIP]
> **30-second answer.** Number + uncertainty + recommendation, in plain words, leading with the recommendation. "16 of 20 in realistic conditions; the true rate is probably 60-90%, so we're running 60 more trials. 3 of 4 failures were slow but recovered. I recommend a supervised two-week pilot."

> [!NOTE]
> **Picture it.** A weather forecast: "70% chance of rain, bring an umbrella", not the atmospheric equations.

**Model story** *(worked example: swap in your own story and numbers)*

- If they want one number, give the conservative end of the range.
- Categorize failures by consequence, not by model internals.

> [!CAUTION]
> **Don't say:** A bare percentage, or burying the recommendation in caveats.

---

<a id="q11"></a>

### Q11. Reviews mention chaotic processes and high turnover. How would you operate in that environment?

**🔥🔥 Common** · Staff

> [!TIP]
> **30-second answer.** Take it seriously without being dismissive. A company that absorbed many acquisitions will have inconsistent processes: that's why this role exists. Start with the cheapest structure that pays off right away: a versioned episode schema every source emits into, one trusted always-on evaluation harness, and blameless post-mortems. Structure that saves time gets adopted; mandates don't.

> [!NOTE]
> **Picture it.** Building shared roads between towns before rewriting every town's traffic laws.

**Model story** *(worked example: swap in your own story and numbers)*

- Make adoption cheap: a thin adapter, not a rewrite.
- A trusted eval number settles arguments that are otherwise won by whoever is loudest.
- Cite the public signal; pair every critique with a fix.

> [!CAUTION]
> **Don't say:** Denying the premise, or proposing a heavy process rollout.

---

<a id="q13"></a>

### Q13. This role is on-site in Munich. How do you feel about that, and what's your relocation situation?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Say why on-site matters for this job (debugging on real arms and the eval cell), then give concrete logistics: work authorization (EU/German, or Blue Card needed), notice period, and questions about relocation support and how many days are on-site.

> [!NOTE]
> **Picture it.** You can't tune a piano over video call.

**Model story** *(worked example: swap in your own story and numbers)*

- Be honest about notice period and visa timeline.
- Mention family logistics if relevant.

> [!CAUTION]
> **Don't say:** Hedging on actually wanting to move.

---

<a id="q14"></a>

### Q14. What are your compensation expectations?

**🔥🔥 Common** · Junior

> [!TIP]
> **30-second answer.** Confirm the full package first (base, bonus, VSOP/equity, pension, relocation). Then give a researched range tied to scope: public data puts senior ML/robotics roles in Munich around €95-130K base (self-reported aggregator data). Because the scope reaches senior/staff, aim for the upper part of the band and ask how the role is leveled.

> [!NOTE]
> **Picture it.** Know the market price before you name your number.

**Model story** *(worked example: swap in your own story and numbers)*

- Typical senior bonus 5-15% of base.
- VSOP is harder to value pre-funding round; weighting base is reasonable.
- Ask about leveling: it's a two-way question.

> [!CAUTION]
> **Don't say:** A number with no grounding, or refusing to discuss a range.

---

<a id="q15"></a>

### Q15. How do you balance technical debt against a deadline?

**🔥🔥 Common** · Senior · Reported: MLOps lists · 🆕 added 2026-09-10

> [!TIP]
> **30-second answer.** Make the debt explicit and priced: what it costs per week and what breaks if it stays. Take on debt deliberately when the deadline really matters, write it down with an owner and a payback date, and never take it in safety, data integrity, or evaluation, where it compounds silently.

> [!NOTE]
> **Picture it.** A credit card is fine for an emergency, not for rent every month.

**Model story** *(worked example: swap in your own story and numbers)*

- Timebox a cleanup right after the milestone.
- Protect schemas and eval: debt there corrupts everything downstream.

> [!CAUTION]
> **Don't say:** "We never take on debt" or "we'll fix it later" with no plan.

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
