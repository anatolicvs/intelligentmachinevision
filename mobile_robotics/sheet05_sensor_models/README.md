# Sheet 05: Sensor models

## Overview

A sensor model answers one question: how likely is this reading if the robot stands here?
Exercise 1 uses two cell towers that measure the distance to a phone. Is the phone at home or at the university?
Exercise 2 is on paper: the model of a sensor that measures range and bearing to a known landmark.
We check the paper result in code: it must integrate to 1, and sampled readings must follow it.

| Item | Value |
|---|---|
| Sheet | `sheet05.pdf` p1-2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture | `05-prob-intro` p14-16 (Bayes rule); `07-sensor-models` p5-6 (independent readings), p33-35 (landmark model, forward and inverse model) |
| Official solution | `files/exercises/solutions/05/sheet05sol.pdf`, 6 pages, dated 2021 (private) |
| Your file | [`exercise.py`](exercise.py): 5 functions to fill in |
| Our solution | [`solution.py`](solution.py); plots and checks in [`helpers.py`](helpers.py) |
| Deeper lesson | [`fundamentals/mcl/`](../../fundamentals/mcl/README.md), stage 4: the beam and likelihood-field models of a laser scanner |
| Time | About 90 minutes |
| After this sheet | You can write a likelihood, tell it from a density, add a prior, and handle the wrap of an angle. |

```mermaid
flowchart LR
    M["place m or pose x"] --> H["expected reading:<br/>distance, bearing"]
    H --> L["likelihood p(z given m):<br/>product of normal densities"]
    Z["reading z"] --> L
    L --> P["Bayes rule with a prior:<br/>p(m given z)"]
    L --> C["checks: integral over z = 1,<br/>samples follow the density"]
```

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Earlier sheets | Sheet 03: Bayes rule. [Sheet 04](../sheet04_sampling_motion/README.md): normal densities with a variance. |
| Private course copy | Optional. One test reads the official solution text and skips without it. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 05
pixi run --frozen -e pora python mobile_robotics/sheet05_sensor_models/run.py --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 15 open tests.
The second command writes your figures with the suffix `_exercise` into `figures/`. It takes about 10 seconds.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1a: home or university?

Each tower reports a distance with Gaussian noise. For a candidate place $m$, tower $i$ expects the distance $\lVert m - x_i \rVert$.
The density of the reading $d_i$ around that distance measures the fit. The towers measure independently, so the densities multiply (L07 p5-6).
Without a prior, Bayes rule makes the posterior proportional to this likelihood (L05 p14-16).

$$p(z \mid m) = \prod_{i=0}^{1} \mathcal{N}\big(d_i;\ \lVert m - x_i \rVert,\ \sigma_i^2\big), \qquad x_0 = (12, 4),\ x_1 = (5, 7),\ \sigma_0^2 = 1,\ \sigma_1^2 = 1.5$$

**Analogy.** Two people shout how far away you are. Each one is a bit off. The place that fits both answers best wins.

**Do.** Fill in `likelihood(m)`. It must work for one place (2,) and for an array of places (..., 2).
Trap: the sheet gives variances (sheet05.pdf p1). `normal_pdf(e, var)` takes a variance; `scipy.stats.norm.pdf` takes a standard deviation.

**Observe.** From [`figures/results.json`](figures/results.json), key `ex1`:

| Place | Expected $d_0$ | Density tower 0 ($d_0 = 3.9$) | Expected $d_1$ | Density tower 1 ($d_1 = 4.5$) | $p(z \mid m)$ |
|---|---:|---:|---:|---:|---:|
| university $m_0 = (10, 8)$ | 4.472 | 0.3387 | 5.099 | 0.2890 | 0.09789 |
| home $m_1 = (6, 3)$ | 6.083 | 0.0368 | 4.123 | 0.3107 | 0.01145 |

The university explains the readings 8.55 times better. With equal priors for the two places, the posterior is 0.895 for the university.

**Teach back.** Home fits tower 1 better than the university does. Why does the university still win by a factor of 8.6?

**Gap check.** Reread L07 p5-6. Then compute the density of tower 0 at home by hand: the error is 2.18 standard deviations.

### Ex 1b: the likelihood surface; is it a density?

Fix the readings and move $m$ over the map: that gives the likelihood surface.
For one fixed place $m$, $p(z \mid m)$ is a density over the readings $z = (d_0, d_1)$: its integral over $z$ is 1.
Over the places $m$ nothing forces the integral to be 1. A likelihood is a score for $m$, not a distribution of $m$ (L07 p35).

**Analogy.** A teacher gives each essay a score out of 10. The scores of all essays need not add up to 10.

**Do.** Fill in `likelihood_grid(xs, ys)`. Trap: `np.meshgrid(xs, ys)` gives arrays with one row for each $y$. So `Z[j, i]` belongs to `(xs[i], ys[j])`.

**Observe.** Our numbers (`results.json`, key `ex1`):

| Check | Value |
|---|---:|
| Integral over the readings $z$, at the university and at home | 1.0000, 1.0000 |
| Integral over the places $m$, boxes of half width 25 m and 40 m | 1.9242, 1.9242 |
| Largest likelihood, $1/(2\pi\sqrt{\sigma_0^2\sigma_1^2})$ | 0.12995 |
| Places with this likelihood: both circles meet | (8.108, 3.746) and (9.500, 6.993) |
| Likelihood at the towers $x_0$, $x_1$ | 2.5e-6, 1.5e-7 |

![The likelihood surface in 3D and from above, with the two circles](figures/sheet05_likelihood.png)

The surface has two ridges: the circles of radius $d_i$ around the towers. The peaks sit where the circles cross.
The university lies 1.1 m from one crossing, home 2.2 m from the other.

**Teach back.** Double the variance of tower 0. Does the integral over $z$ change? Does the integral over $m$ change?

**Gap check.** Reread L07 p35: the forward model $p(z \mid x, m)$ is a density in $z$. Bayes rule turns it into a density in $m$.

### Ex 1c: a prior

Bayes rule weighs the likelihood with the prior and divides by the total (L05 p14-16).
With the prior 0.7 for home and 0.3 for the university, the posterior of each place is:

$$p(m_i \mid z) = \frac{p(z \mid m_i)\, p(m_i)}{\sum_j p(z \mid m_j)\, p(m_j)}, \qquad p(z) = 0.09789 \cdot 0.3 + 0.01145 \cdot 0.7 = 0.03738$$

**Analogy.** A friend is at home 7 evenings in 10. A strong clue for the university can still beat that habit.

**Do.** Fill in `posterior(likelihoods, prior)`. A place with prior 0 must get the posterior 0.

**Observe.** $p(\text{home} \mid z) = 0.2143$ and $p(\text{university} \mid z) = 0.7857$ (`results.json`).
The prior odds for home are 7:3 = 2.33. The likelihood ratio for the university is 8.55. So the posterior odds are 3.67 for the university.

**Teach back.** Which prior for home makes both places equally likely?

**Gap check.** Set $p_h L_h = (1 - p_h) L_u$. The answer is $p_h = L_u / (L_u + L_h) = 0.895$.

**Course pitfall.** The sheet asks to "recalculate the likelihoods" with the prior (sheet05.pdf p1). A prior does not change a likelihood.
The official solution computes posteriors (solution 05 p4), as we do.
It also mixes roundings: eq. (18) uses 0.0114 and eq. (22) uses 0.01147; the exact value is 0.011445.
Eq. (25) on p5 writes $p(d_0, d_1 \mid m_0)\,p(m_1)$ for the second term; it must be $m_1$. Eq. (26) is right.

### Ex 2: a range-bearing sensor model (pen and paper)

The sensor measures the range $z_r$ and the bearing $z_b$ to landmark $l$, and it knows the identity of $l$.
Both errors are Gaussian and independent (sheet05.pdf p1-2). The model compares the reading with the reading of a perfect sensor (L07 p34).

**Derivation.** Pose $x = (x, y, \theta)$, landmark $l = (l_x, l_y)$. A perfect sensor reads

$$\hat r = \sqrt{(l_x - x)^2 + (l_y - y)^2}, \qquad \hat b = \operatorname{atan2}(l_y - y,\ l_x - x) - \theta.$$

The real sensor reads $z_r = \hat r + \varepsilon_r$ and $z_b = \operatorname{wrap}(\hat b + \varepsilon_b)$ with $\varepsilon_r \sim \mathcal N(0, \sigma_r^2)$, $\varepsilon_b \sim \mathcal N(0, \sigma_b^2)$.
The two errors are independent, so the density factors: $p(z \mid x, l) = p(z_r \mid x, l)\, p(z_b \mid x, l)$.
The range factor is $\mathcal N(z_r - \hat r;\ 0, \sigma_r^2)$.
The bearing lives on a circle. Its exact density is the wrapped normal $\sum_k \mathcal N(z_b - \hat b + 2\pi k;\ 0, \sigma_b^2)$.
For $\sigma_b \ll \pi$ only the nearest term counts:

$$p(z \mid x, l) \approx \mathcal N\big(z_r - \hat r;\ 0, \sigma_r^2\big)\cdot\mathcal N\big(\operatorname{wrap}(z_b - \hat b);\ 0, \sigma_b^2\big), \qquad \operatorname{wrap}(a) \in [-\pi, \pi).$$

Over $z_r \geq 0$ and $z_b \in [-\pi, \pi)$, this approximation integrates to $\Phi(\hat r / \sigma_r)\,\operatorname{erf}\big(\pi / (\sqrt2\,\sigma_b)\big)$.
Both factors are 1 to many digits for a small noise. The wrapped normal integrates to $\Phi(\hat r / \sigma_r)$.

**Analogy.** A clock face. The hands at 11:55 and at 0:05 are 10 minutes apart, not 11 hours and 50 minutes.

**Do.** Fill in `expected_measurement(x, landmark)` and `range_bearing_likelihood(z, x, landmark, var_r, var_b)`.
Trap: a bearing error of $2\pi - 0.01$ is an error of 0.01. Wrap the difference.

**Observe.** Checks at the pose $(1, 2, 0.5)$ and the landmark $(4, 6)$: $\hat r = 5$, $\hat b = 0.4273$ (`results.json`, key `ex2`).
Each row samples 200,000 readings from the model with [`helpers.sample_range_bearing`](helpers.py).

| $\sigma_r$ (m) | $\sigma_b$ (rad) | Integral over $z$ | Predicted | Wrapped normal | Mean $\log p$ of samples | Exact for a normal | KS p, bearing |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0.2 | 0.1 | 1.000000 | 1.000000 | 1.000000 | 1.0765 ± 0.0022 | 1.0741 | 0.83 |
| 0.5 | 1.0 | 0.998320 | 0.998320 | 1.000000 | -2.1404 ± 0.0022 | -2.1447 | 0.38 |
| 0.5 | 2.0 | 0.883770 | 0.883770 | 1.000000 | -2.6814 ± 0.0018 | -2.8379 | 0.0 |

![Sampled readings against the derived density, for a small and a large bearing noise](figures/sheet05_range_bearing.png)

| Observation | Why |
|---|---|
| For $\sigma_b = 0.1$ rad the model is a density: integral 1, samples agree within one standard error. | The tails beyond $\pm\pi$ hold less than $10^{-200}$ of the mass. |
| For $\sigma_b = 2$ rad the integral drops to 0.884, exactly as predicted. | The normal puts mass beyond $\pm\pi$; the wrap folds it back. Only the wrapped normal stays exact. |
| Landmark behind the robot, reading $-\pi + 0.01$: our density 7.918, without the wrap 0.0. | Without the wrap the error looks like $2\pi - 0.01$ rad (test `test_ex2_a_bearing_error_across_pi_is_small`). |

**Teach back.** You turn and shift the robot and the landmark together. Why must the density stay the same?

**Gap check.** Reread L07 p34 lines 2-4. The test `test_ex2_the_density_does_not_change_when_robot_and_landmark_move_together` checks 50 random cases.

**Course pitfall.** L07 p34 line 4 evaluates the density at $\hat\alpha - \alpha$ with no wrap. Solution 05 p6 eq. (34) takes the shorter arc, $\min(|\Delta|, 2\pi - |\Delta|)$, as we do.

## Our numbers against the official solution

| Quantity | Ours | Official solution 05 | Agree? |
|---|---:|---|---|
| $p(z \mid \text{university})$ | 0.09789 | 0.0979 (p2) | Yes |
| $p(z \mid \text{home})$ | 0.011445 | 0.0114 (p2, eq. 15; p4, eq. 18); 0.01147 (p4, eq. 22) | Yes to 3 digits; eq. 22 is off in the 4th digit |
| $p(z)$ with the prior 0.7 / 0.3 | 0.03738 | 0.0374 (p4) | Yes |
| $p(\text{university} \mid z)$ | 0.7857 | 0.786 (p4) | Yes |
| $p(\text{home} \mid z)$ | 0.2143 | 0.214 (p4) | Yes |
| Is $p(z \mid m)$ a density over $m$? | No: the integral is 1.924 | No; normalization needs $p(m)$ and $p(z)$ (p4) | Yes; we add the number |
| Plot grid | 0.05 m steps, $x \in [0, 18]$, $y \in [-2, 14]$ | 0.5 m steps, $x \in [3, 15)$, $y \in [-5, 15)$ (p3) | Not a result |
| Ex 2 model | Product of two normal densities, bearing error wrapped | The same (p5-6, eq. 27-35) | Yes; we add the integral and sample checks |

A private test (`test_official_solution_numbers_match_ours`) finds our rounded values in the official solution text.

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `likelihood(m, towers, d, var)` | Ex 1a | $p(z \mid m)$, shape `m.shape[:-1]` |
| `likelihood_grid(xs, ys)` | Ex 1b | `Z` of shape `(len(ys), len(xs))` |
| `posterior(likelihoods, prior)` | Ex 1c | Posterior over the places, sum 1 |
| `expected_measurement(x, landmark)` | Ex 2 | $(\hat r, \hat b)$, bearing in $[-\pi, \pi)$ |
| `range_bearing_likelihood(z, x, landmark, var_r, var_b)` | Ex 2 | $p(z \mid x, l)$ |

| Given in `helpers.py` | Use |
|---|---|
| `normal_pdf(e, var)` | Density of $\mathcal N(0, \mathrm{var})$; the second argument is a variance. |
| `wrapped_normal_pdf`, `sample_range_bearing`, `circle_intersections`, `integrate_2d` | Checks of `run.py` and the tests |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 05` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 05 range_bearing_likelihood` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/sheet05_sensor_models/run.py` | Writes 2 PNG files and `results.json` (10 s). |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 05` | `DONE`: 15 passed, 0 failed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 05` | `OPEN`: 15 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet05_sensor_models/run.py` | 2 PNG files and `results.json` |
| Style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet05_sensor_models/README.md` | Exit status 0 |
