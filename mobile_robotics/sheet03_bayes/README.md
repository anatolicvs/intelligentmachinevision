# Sheet 03: Bayes rule

## Overview

A sensor model says how likely an observation is for each state. A robot needs the other direction: how likely each state is after the observation.
Bayes rule turns one into the other. It weighs each state by its prior.
When a state is rare, a good witness or a good sensor can still be wrong most of the time. This sheet shows it with numbers.
Our lesson then checks every number a second way: it simulates many cases and counts.

| Item | Value |
|---|---|
| Sheet | `sheet03.pdf`, pages 1 and 2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture | `05-prob-intro.pdf`: p9 (conditional probability), p14-15 (Bayes formula, normalization), p18 (causal and diagnostic). Also p20-24 (door example, recursive update, pitfall), p30 (actions), p34-35 (Bayes filter). |
| Official solution | `files/exercises/solutions/03/sheet03sol.pdf`, pages 1 to 6 (private) |
| Your file | [`exercise.py`](exercise.py): 7 functions to fill in |
| Our solution | [`solution.py`](solution.py). Numbers of the sheet and plots: [`helpers.py`](helpers.py). |
| Deeper lesson | None. The same update as text: `third_party/_digests/pora/localization-filtering.md:11`. Next step, a Bayes filter over many states: `pora_solutions/ch11/discrete_bayes.ipynb` (a 1D hallway with doors, world in cell 2). |
| Time | About 1.5 hours |
| After this sheet | You can apply Bayes rule with a prior, predict with an action, and check a posterior by simulation. You can spot the base-rate fallacy. |

Ex 2 is one step of the Bayes filter (05-prob-intro p34-35). Ex 1 is the same step without the action.

```mermaid
flowchart LR
    P["Prior P(x0)"] -->|"action u: sum over x0 of P(x1 given u, x0) P(x0)"| B["Prediction P(x1 given u)"]
    B -->|"reading z: multiply by P(z given x1), normalize"| Q["Posterior P(x1 given z, u)"]
```

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Private course copy | Not needed. No test reads it. You need it only to read the sheet and the slides. |
| Background | Sheet 00 (seeded samples, standard error). Conditional probability $P(x\mid y)=P(x,y)/P(y)$ (05-prob-intro p9). |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 03
pixi run --frozen -e pora python mobile_robotics/sheet03_bayes/run.py --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 10 open tests.
The second command writes your figures with the suffix `_exercise` into `figures/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1a and 1b: the taxi witness and the base rate (sheet03.pdf p1)

The witness names the right colour in 75 % of the cases, for blue and for green taxis. That number answers one question: what does the witness say if the taxi is blue?
The court needs the other direction: is the taxi blue if the witness says "blue"? Bayes rule turns one into the other (05-prob-intro p14).
It needs the share of blue taxis: the base rate.

$$
P(b\mid \text{"b"})=\frac{P(\text{"b"}\mid b)\,P(b)}{P(\text{"b"}\mid b)\,P(b)+P(\text{"b"}\mid g)\,P(g)}
\qquad
\text{(a)}\ \frac{0.75\cdot0.1}{0.75\cdot0.1+0.25\cdot0.9}=\frac{0.075}{0.3}=0.25,
\qquad
\text{(b)}\ \frac{0.75\cdot0.3}{0.75\cdot0.3+0.25\cdot0.7}=\frac{0.225}{0.4}=0.5625
$$

Counts show the same result without a formula. Take 1000 accidents with the base rate of (a):

| Real colour | Witness says "blue" | Witness says "green" |
|---|---|---|
| Blue (100 taxis) | 75 | 25 |
| Green (900 taxis) | 225 | 675 |

The witness says "blue" 300 times. Only 75 of these taxis are blue: 25 %. The green taxis are so many that their 25 % of errors outnumber the blue taxis.
The answer "75 %" ignores the base rate. That error is the base-rate fallacy. The answer 0.75 is right only for a base rate of 0.5.

**Analogy.** A smoke alarm in a kitchen beeps for most fires and also for burnt toast. Most beeps come from toast, because toast is common and fire is rare.

**Do.** Fill in `bayes_rule`, `natural_frequencies` and `taxi_posterior`.
Trap: a statement "green" has the likelihood $(1-r,\ r)$ over (blue, green), not $(r,\ 1-r)$.

**Observe.** From [`figures/results.json`](figures/results.json): (a) 0.25 and (b) 0.5625.
With (b) the base rate is 0.3. Then 225 of 400 "blue" statements are right, so now the witness is more likely right than wrong.
A "blue" statement makes blue the more likely colour only above the base rate $1-0.75=0.25$ (`base_rate`: posterior 0.5 there). At a base rate of 0.01 the posterior is 0.0294.

![Posterior against the base rate for three witnesses; points (a) and (b)](figures/sheet03_base_rate.png)

![Natural frequencies: of 1000 taxis, the ones that the witness calls blue](figures/sheet03_natural_frequencies.png)

**Teach back.** A test for a rare illness is right in 99 % of the cases. 1 person in 10,000 has the illness. Is a positive test 99 % sure? Answer with counts.

**Gap check.** If the answer does not come, reread 05-prob-intro p14-15 and p18 (causal and diagnostic reasoning). Then fill in the count table for 1,000,000 people.

**Course pitfall.** The official solution prints 0.5626 for (b) (solution 03 p2). The exact value is $0.225/0.4=0.5625=9/16$.
The title of the official solution reads "Exercise 4 solutions" (solution 03 p1). That is the number of this sheet in the 2016 course.

### Ex 1c: a second witness who is right half of the time (sheet03.pdf p1)

The second witness is right in 50 % of the cases. He says "green" as often for blue taxis as for green taxis.
So his statement has the same likelihood for both colours.
Bayes rule multiplies both colours by 0.5, and the normalization removes the factor again:

$$
P(b\mid \text{"b"},\text{"g"}_2)=\frac{0.5\cdot P(b\mid\text{"b"})}{0.5\cdot P(b\mid\text{"b"})+0.5\cdot P(g\mid\text{"b"})}=P(b\mid\text{"b"})=0.5625 .
$$

This step needs one assumption: the two witnesses are independent given the colour (05-prob-intro p22, Markov assumption).

**Analogy.** You ask a coin for a second opinion. Heads or tails, you know as much as before.

**Do.** Call `taxi_posterior` with two statements. Trap: do not average the two reliabilities. Each statement enters on its own.

**Observe.** (c) gives 0.5625, the value of (b). `test_ex1_the_base_rate_decides` checks it on 20 random base rates and witnesses.
The same test shows that the order of the witnesses does not change the result.

**Teach back.** Why must the witnesses be independent given the colour? What changes if they talked to each other before the trial?

**Gap check.** If the answer does not come, reread 05-prob-intro p21-23 (combining evidence, second measurement).

**Course pitfall.** The official solution points to "slide 20" and "slide 21" of lecture 5 (solution 03 p3). These are the slide numbers of the 2016 deck.
In the SS23 deck, the recursive update is on 05-prob-intro p22. The product form $\eta\prod_i P(z_i\mid x)\,P(x)$ of the 2016 slide 20 is not in the SS23 deck (2016 copy: `third_party/_web/freiburg_ss16/pdf/slides/05-prob-intro.pdf` p20).

### Ex 2: the vacuum robot (sheet03.pdf p1-2)

Now the state can change. The robot first acts (it cleans), then it senses.
The action moves probability from "dirty" to "clean". The reading then weighs both states, as in Ex 1.
The sheet does not say what cleaning does to a clean floor. We assume, as solution 03 p5 does, that it stays clean. With $q=P(x_0=\text{clean})$:

$$
\text{prediction (05-prob-intro p30):}\quad \bar P(d)=0.3\,(1-q),\qquad \bar P(c)=0.7\,(1-q)+q
$$

$$
\text{correction:}\quad P(x_1=d\mid z=c)=\frac{0.3\cdot0.3\,(1-q)}{0.3\cdot0.3\,(1-q)+0.9\,\big(0.7\,(1-q)+q\big)}=\frac{0.09\,(1-q)}{0.72+0.18\,q}
$$

(a) We know nothing about the floor, so we take the least informative prior $q=0.5$. Then $P=0.045/0.81=1/18\approx0.0556$.
(b) The derivative is $-0.081/(0.72+0.18q)^2<0$, so the posterior falls as $q$ grows. The lower bound comes from $q=1$, a floor that is surely clean: $P=0$.
The upper bound comes from $q=0$, a floor that is surely dirty: $P=0.125$.

**Analogy.** You wash a cup and look at it in poor light. It looks clean. Your certainty depends on three things.
They are: how dirty the cup was, how well you wash, and how well you see.

**Do.** Fill in `vacuum_posterior_dirty`. Trap: a forgotten prediction step. Bayes rule on the prior alone gives 0.25 for $q=0.5$ (`trap_no_prediction_step_q0.5`), not 0.0556.

**Observe.** From `results.json` (`posteriors`, `vacuum_curve`): $q=0.5$ gives 0.05556, $q=0$ gives 0.125, $q=1$ gives 0.
At $q=0.5$ the prediction alone says "dirty" with 0.15. The reading "clean" lowers that to 0.0556.

![Ex 2: posterior against the prior q, with the Monte Carlo results](figures/sheet03_vacuum.png)

**Teach back.** Why does a surely clean floor give the lower bound, and not a surely dirty floor?

**Gap check.** If the answer does not come, reread 05-prob-intro p30 and p34-35. Then compute the prediction for $q=0$ and $q=1$ by hand.

### All posteriors again by counting (our check, Monte Carlo)

A probability is a long-run share. Draw many accidents or floors, keep the cases that match the observations, and count.
The share approaches the Bayes posterior. Its error falls like $\sqrt{p(1-p)/n}$, with $n$ the number of kept cases (sheet 00, Ex 3).

**Analogy.** An opinion poll. Ask enough people, and the share in the sample comes close to the share in the country.

**Do.** Fill in `monte_carlo_taxi` and `monte_carlo_vacuum`. Use `np.random.default_rng(seed)`.
Trap: divide by the number of kept cases, not by all draws.

**Observe.** From `results.json` (`posteriors`): 10 seeds with 1,000,000 draws each. The interval is the 95 % interval of the mean over the seeds.

| Posterior | Exact | Monte Carlo mean | 95 % interval | Kept cases per seed |
|---|---|---|---|---|
| Ex 1a | 0.25 | 0.24986 | 0.24941 to 0.25031 | 299,871 |
| Ex 1b | 0.5625 | 0.56261 | 0.56215 to 0.56307 | 399,787 |
| Ex 1c | 0.5625 | 0.56315 | 0.56248 to 0.56383 | 199,870 |
| Ex 2a, $q=0.5$ | 0.055556 | 0.055476 | 0.055287 to 0.055665 | 810,068 |
| Ex 2a, $q=0$ | 0.125 | 0.124883 | 0.124619 to 0.125146 | 720,030 |
| Ex 2b, $q=1$ | 0 | 0 | 0 to 0 | 899,959 |

Each exact value lies inside its interval. The spread over the seeds matches the standard error: for (a), 0.00072 over the seeds against 0.00079 from the formula.
The tests use 400,000 draws and allow 5 standard errors. For a random seed, a correct solution fails one such check with a probability of $5.7\times10^{-7}$.

**Teach back.** Why does (c) keep only half as many cases as (b)? What does that do to its error?

**Gap check.** If the answer does not come, reread the standard error in sheet 00, Ex 3.

### Lecture extension (05-prob-intro p24): one measurement, counted again and again

Ex 1c needs independent witnesses. Lecture 05 shows what happens when a filter breaks that rule (05-prob-intro p24).
One weak measurement favours $x_2$: $P(z\mid x_2)=0.09$ against $P(z\mid x_1)=0.07$. The prior favours $x_1$: $P(x_1)=0.99$.
Each re-use of the same measurement multiplies the odds of $x_2$ by $9/7$. After enough re-uses $x_2$ wins, but no new information came in:

$$
\frac{P(x_2\mid z,\dots,z)}{P(x_1\mid z,\dots,z)}=\frac{0.01}{0.99}\Big(\frac{9}{7}\Big)^{n}>1
\iff n>\frac{\ln 99}{\ln(9/7)}=18.28 .
$$

**Analogy.** One rumour, told 19 times, is still one rumour.

**Do.** Fill in `repeated_measurements`.

**Observe.** From `results.json` (`deck05_p24`): $P(x_2)$ is 0.482 after 18 updates and 0.545 after 19. The plot on 05-prob-intro p24 crosses at the same place.

![P(x1) and P(x2) after n integrations of the same measurement](figures/sheet03_repeated_measurements.png)

**Teach back.** A robot puts the same laser scan into its belief 20 times. What goes wrong?

**Gap check.** If the answer does not come, reread the Markov assumption on 05-prob-intro p22.

## Our numbers against the official solution

| Item | Official solution | Ours, exact | Ours, Monte Carlo (10 seeds) |
|---|---|---|---|
| Ex 1a | 0.25 (solution 03 p2) | 0.25 | 0.24986 (0.24941 to 0.25031) |
| Ex 1b | 0.5626 (solution 03 p2) | 0.5625 | 0.56261 (0.56215 to 0.56307) |
| Ex 1c | No change from (b) (solution 03 p2-4) | 0.5625 | 0.56315 (0.56248 to 0.56383) |
| Ex 2a, $q=0.5$ | 0.0556 (solution 03 p6) | 0.055556 | 0.055476 (0.055287 to 0.055665) |
| Ex 2a, $q=0$ | 0.125 (solution 03 p6) | 0.125 | 0.124883 (0.124619 to 0.125146) |
| Ex 2b | $q=1$ gives the minimum 0 (solution 03 p6) | 0 at $q=1$; the posterior falls with $q$ | 0 |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `bayes_rule(prior, likelihood)` | Ex 1, Ex 2 | normalized posterior over the states |
| `natural_frequencies(prior_blue, reliability, n_taxis=1000)` | Ex 1a | dict of 4 expected counts |
| `taxi_posterior(prior_blue, statements)` | Ex 1a-c | $P(\text{blue}\mid\text{statements})$; statements: list of `(reliability, "blue" or "green")` |
| `monte_carlo_taxi(prior_blue, statements, n, seed)` | Ex 1 check | `(share of blue taxis, kept cases)` |
| `vacuum_posterior_dirty(prior_clean, p_cleaned=0.7, p_zc_dirty=0.3, p_zc_clean=0.9)` | Ex 2 | $P(x_1=\text{dirty}\mid z=\text{clean})$; works on arrays |
| `monte_carlo_vacuum(prior_clean, n, seed, ...)` | Ex 2 check | `(share of dirty floors, kept cases)` |
| `repeated_measurements(prior_x1, p_z_x1, p_z_x2, n)` | Lecture extension | $P(x_2)$ after 0 to n updates, shape (n + 1,) |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 03` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 03 taxi_posterior` | Prints our solution of `taxi_posterior`. |
| `pixi run --frozen -e pora python mobile_robotics/sheet03_bayes/run.py` | Writes the figures and `results.json` of our solution (about 3 s). |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 03` | `DONE`: 10 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 03` | `OPEN`: 10 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet03_bayes/run.py` | 4 PNG files and `results.json` |
