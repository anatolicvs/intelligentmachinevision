# Sheet 04: Sampling and the odometry motion model

## Overview

A filter needs normal random numbers. A computer gives uniform random numbers.
This sheet turns uniform numbers into normal numbers in three ways and times them.
Then the normal numbers move a robot pose with noise: the odometry motion model.
The last task is on paper: the circle that a robot drives with constant velocities.

| Item | Value |
|---|---|
| Sheet | `sheet04.pdf` p1-3, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture | `06-motion-models`: odometry model p11-13, densities p15, samplers p20-22, `sample_motion_model` p24, velocity model p29-36, rejection sampling p42-43 |
| Official solution | `files/exercises/solutions/04/sheet04sol.pdf`, 12 pages (private) |
| Your file | [`exercise.py`](exercise.py): 9 functions to fill in |
| Our solution | [`solution.py`](solution.py); plots and checks in [`helpers.py`](helpers.py) |
| Deeper lesson | [`fundamentals/mcl/`](../../fundamentals/mcl/README.md), stages 1 and 2: KS tests at $10^6$ samples, the pose density and its Jacobian |
| Time | About 2 hours |
| After this sheet | You can make normal samples from uniform ones and time them. You can sample the odometry model and find the circle of a velocity command. |

```mermaid
flowchart LR
    U["uniform numbers<br/>rng.random, rng.uniform"] --> A["Ex 1a: half the sum of 12"]
    U --> B["Ex 1b: rejection"]
    U --> C["Ex 1c: Box-Muller"]
    A --> N["normal samples N(mu, var)"]
    B --> N
    C --> N
    N --> T["Ex 1d: timeit"]
    N --> M["Ex 2a: sample_motion_model"]
    M --> S["Ex 2b, 2c: 5000 poses"]
    V["velocities v, w"] --> K["Ex 3: circle center"]
    P["two poses"] --> K
```

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Earlier sheets | [Sheet 00](../sheet00_setup/README.md): seeded generators, mean and standard error. Sheet 03: Bayes rule. |
| Private course copy | Optional. One test reads the official solution text and skips without it. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 04
pixi run --frozen -e pora python mobile_robotics/sheet04_sampling_motion/run.py --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN`: 27 open tests, 2 passed.
The second command writes your figures with the suffix `_exercise` into `figures/`. It takes about 10 seconds.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1a-c: three normal samplers

A uniform number on $[a, b]$ falls anywhere in the interval with equal chance. Three recipes turn such numbers into normal numbers.
The sum of many independent numbers is nearly normal. One uniform on $[-\sigma, \sigma]$ has variance $\sigma^2/3$.
Twelve of them have variance $4\sigma^2$, so half their sum has variance $\sigma^2$ (L06 p22).
Rejection sampling throws darts into a box around the density and keeps the darts under the curve (L06 p42-43).
Box-Muller turns two uniforms into one exact normal number (sheet04.pdf p1).

$$x = \mu + \tfrac{1}{2}\sum_{i=1}^{12} \mathrm{rand}(-\sigma, \sigma), \qquad x = \mu + \sigma\cos(2\pi u_1)\sqrt{-2\ln u_2}, \quad u_1, u_2 \sim U(0, 1]$$

**Analogy.** Twelve dice: the sum is bell-shaped. But it never goes below 12 or above 72.

**Do.** Fill in `sample_normal_twelve`, `sample_normal_rejection` and `sample_normal_boxmuller`.
The third argument is the variance $\sigma^2$ (sheet04.pdf p1), not $\sigma$.
Use only `rng.random` and `rng.uniform`. A test passes you a generator that has no other method.
Trap: `rng.random()` can return 0.0, and $\ln 0 = -\infty$. Use `1 - rng.random()`.

**Observe.** 10 seeds of 100,000 samples, $\mu = 0$, $\sigma^2 = 1$ (source: [`figures/results.json`](figures/results.json), key `samplers`).
"Tail" counts the samples beyond $4\sigma$ in one draw of 2,000,000.

| Sampler | Mean | Variance | Excess kurtosis | KS p-value: mean (min) | Largest $\lvert x \rvert$ | Tail beyond $4\sigma$ |
|---|---:|---:|---:|---:|---:|---:|
| sum of 12 uniforms | 0.0014 ± 0.0026 | 0.9977 ± 0.0033 | -0.107 ± 0.013 | 0.11 (0.022) | 4.67 | 1.6e-5 |
| rejection, box $\pm 5\sigma$ | 0.0015 ± 0.0032 | 0.9977 ± 0.0054 | -0.002 ± 0.017 | 0.50 (0.058) | 4.78 | 6.6e-5 |
| Box-Muller | 0.0005 ± 0.0027 | 0.9984 ± 0.0037 | -0.010 ± 0.014 | 0.75 (0.10) | 4.95 | 7.2e-5 |
| exact values | 0 | 1 | normal 0; sum of 12: -0.1 | 0.5 for a perfect sampler | sum of 12: at most 6 | normal 6.3e-5; sum of 12: 1.7e-5 |

| Observation | Why |
|---|---|
| The sum of 12 has 3.7 times less mass beyond $4\sigma$ than a normal (exact values). | Its support ends at $\pm 6\sigma$. Its exact excess kurtosis is $-6/(5 \cdot 12) = -0.1$. |
| Its KS p-values are already low at $10^5$ samples: mean 0.11, not 0.5. | Its largest CDF gap to the normal is 0.0024 (deep lesson, stage 1). A KS test at $10^6$ samples rejects it there. |
| The rejection box cuts the tails beyond $5\sigma$. | They hold $5.7 \cdot 10^{-7}$ of the mass. The sampler keeps one proposal in four: 0.2507 exactly. |

![Histograms of the three samplers and their tails on a log scale](figures/sheet04_samplers.png)

**Teach back.** Why does half the sum of 12 uniforms on $[-\sigma, \sigma]$ have the variance $\sigma^2$, and not $12\sigma^2$?

**Gap check.** Reread L06 p22. The variance of $U(a, b)$ is $(b - a)^2 / 12$. Variances of independent numbers add.

### Ex 1d: timing with timeit

`timeit` runs a statement many times and returns the total time. Other programs can only slow a run down.
So the minimum over several runs is the best estimate of the cost. We time two cases: one sample per call, and 200,000 samples per call.

**Analogy.** A lap on a race track. The fastest lap shows the car. The slow laps show the traffic.

**Do.** Fill in `time_samplers` with `timeit.repeat`. Time the three samplers, `np.random.normal` (the function that the sheet names) and `Generator.normal`.

**Observe.** Machine `node-6360`, Intel Xeon Silver 4114 CPU @ 2.20 GHz, Python 3.11.18, NumPy 2.4.6. Minimum of 7 runs (`results.json`, key `timing`).

| Sampler | µs per call, 1 sample | ns per sample, 200,000 per call | Ratio |
|---|---:|---:|---:|
| sum of 12 uniforms | 8.22 | 109.2 | 75 |
| rejection | 17.43 | 106.6 | 164 |
| Box-Muller | 10.63 | 45.5 | 234 |
| `np.random.normal` | 1.22 | 31.8 | 38 |
| `Generator.normal` | 1.18 | 17.3 | 68 |

| Observation | Why |
|---|---|
| One call costs 1 to 17 µs, whatever the sampler does. | Python and NumPy overhead per call dominates one sample. |
| Vectorized, Box-Muller is the fastest of ours: 45.5 ns per sample. | It needs 2 uniforms per sample. The sum of 12 needs 12, rejection about 8. |
| `Generator.normal` beats all: 17.3 ns per sample. | It uses a ziggurat method in compiled code: the tables `ki_double` and `wi_double` in `numpy/random/lib/libnpyrandom.a`. |

![Time per call and per sample, log scale](figures/sheet04_timing.png)

**Teach back.** A particle filter needs 3 normal numbers for each of 1,000 particles at each step. Do you call the sampler 3,000 times or once?

**Gap check.** Read the Python documentation of `timeit.repeat`. Then compare the two columns of the table.

**Course pitfall.** The sheet asks for the mean and the variance as inputs (sheet04.pdf p1). The official functions take the standard deviation (solution 04 p2).
The official plot uses `plt.hist(..., normed=True)` (solution 04 p3). Matplotlib 3.1 removed `normed`; use `density=True`.

### Ex 2a: the odometry motion model

The robot reports each motion as three parts: turn $\delta_{rot1}$, drive $\delta_{trans}$, turn $\delta_{rot2}$ (L06 p11).
The true motion differs from the report. Each part gets a normal error. Its standard deviation grows with the size of the motion (L06 p13).
The sampler draws one possible true motion and applies it to the pose (L06 p24).

$$\hat\delta_{rot1} = \delta_{rot1} + \varepsilon_{\alpha_1|\delta_{rot1}| + \alpha_2\delta_{trans}}, \quad \hat\delta_{trans} = \delta_{trans} + \varepsilon_{\alpha_3\delta_{trans} + \alpha_4(|\delta_{rot1}| + |\delta_{rot2}|)}, \quad \hat\delta_{rot2} = \delta_{rot2} + \varepsilon_{\alpha_1|\delta_{rot2}| + \alpha_2\delta_{trans}}$$

$$x' = x + \hat\delta_{trans}\cos(\theta + \hat\delta_{rot1}), \qquad y' = y + \hat\delta_{trans}\sin(\theta + \hat\delta_{rot1}), \qquad \theta' = \theta + \hat\delta_{rot1} + \hat\delta_{rot2}$$

The subscript of $\varepsilon$ is a standard deviation: `sample(b)` of L06 p22 draws with standard deviation $b$.

**Analogy.** A person walks blindfolded: turn, walk, turn. A small error in the first turn moves the end point far to the side.

**Do.** Fill in `sample_motion_model(rng, x, u, alpha, sampler)`. It must work for one pose (3,) and for many poses (N, 3).
Trap 1: the sheet orders $u = (\delta_{r1}, \delta_{r2}, \delta_t)$ (sheet04.pdf p1). The motion runs rot1, trans, rot2.
Trap 2: the slide gives standard deviations. Your samplers take variances, so pass the square.

**Observe.** With $\alpha = 0$ the model moves the sheet pose $(2, 4, 0)$ exactly to $(2, 5, \pi/2)$ (test).
For 200,000 samples, the recovered motion parts have the standard deviations of L06 p24 within 2 % (test `test_ex2a_motion_parameters_have_the_l06_p24_standard_deviations`).

**Teach back.** With $\alpha_2 = 0.1$, a drive of 1 m adds 0.1 rad to the spread of both turns. Why does a long drive make the turns less certain?

**Gap check.** Reread L06 p13 and p24. Then compare the order of $u$ on p24 with the order of the motion on p11.

### Ex 2b: the same input, again and again

Each call draws new noise, so each call returns another pose. Many calls give a cloud of poses, not one pose.
The noise-free motion is the most likely motion. But the mean of the cloud is not the noise-free pose: the cloud bends back.

**Analogy.** Throw a ball at a target many times. You hit near it, rarely on it, and never twice on the same spot.

**Do.** Nothing to fill in. Run the test `test_ex2b_two_calls_with_the_same_input_give_different_poses`.
It also checks that the same seed repeats the same pose.

**Observe.** The noise-free end pose is $(2, 5)$. The mean of the cloud is $(2.000, 4.9675)$ over 20 seeds; the exact mean is 4.9675 (next task).
A turn error $\varepsilon$ shortens the forward step by the factor $\cos\varepsilon < 1$.

**Teach back.** Why is the mean of the cloud 3.3 cm closer to the start than the noise-free pose?

**Gap check.** For $\varepsilon \sim N(0, s^2)$: $E[\cos\varepsilon] = e^{-s^2/2}$. With $s = 0.257$ that is 0.9675.

### Ex 2c: 5000 samples, the banana

The sheet evaluates the model 5000 times for $x_t = (2, 4, 0)$, $u = (\pi/2, 0, 1)$ and $\alpha = (0.1, 0.1, 0.01, 0.01)$ (sheet04.pdf p2).
The first turn has the standard deviation $0.1 \cdot \pi/2 + 0.1 \cdot 1 = 0.257$ rad. The drive has only 0.026 m.
So the cloud is an arc of radius 1 m around the start: a banana (L06 p17).

Ours: the exact spread follows from $E[\cos a] = \cos m\, e^{-s_1^2/2}$ and $E[\cos 2a] = \cos 2m\, e^{-2 s_1^2}$ for $a \sim N(m, s_1^2)$:

$$\mathrm{Var}(x') = (t^2 + s_t^2)\,\tfrac{1 + \cos 2m\, e^{-2s_1^2}}{2} - t^2\cos^2 m\, e^{-s_1^2}, \qquad m = \theta + \delta_{rot1},\ t = \delta_{trans}$$

$\mathrm{Var}(y')$ is the same with $\sin$ and $1 - \cos 2m \ldots$. [`helpers.banana_moments`](helpers.py) computes both.

**Analogy.** A compass needle of 1 m length. A wobble of the needle draws an arc, not a blob.

**Do.** Fill in `evaluate_motion_model`. Then run `run.py`: it draws the plot.

**Observe.** 20 seeds of 5000 samples (`results.json`, key `motion`):

| Noise $\alpha$ | std of $x'$ (m) | exact | std of $y'$ (m) | exact | mean of $y'$ (m) |
|---|---:|---:|---:|---:|---:|
| sheet: (0.1, 0.1, 0.01, 0.01) | 0.2488 ± 0.0027 | 0.2489 | 0.0516 ± 0.0007 | 0.0516 | 4.9675 |
| official code: (0.05, 0.05, 0.01, 0.01) | 0.1275 ± 0.0014 | 0.1275 | 0.0280 ± 0.0003 | 0.0280 | 4.9918 |

![5000 samples for the sheet noise and for the noise of the official code](figures/sheet04_motion_samples.png)

The left cloud spans about 1.2 m to 2.9 m in $x$. The right cloud is half as wide.

**Teach back.** Halve $\alpha_1$ and $\alpha_2$. Why does the width of the banana halve, but its depth shrink to a quarter?

**Gap check.** The depth is $1 - \cos\varepsilon \approx \varepsilon^2/2$: quadratic in the turn error. The width is $\sin\varepsilon \approx \varepsilon$.

**Course pitfall.** The official code sets `a = [0.05, 0.05, 0.01, 0.01]` (solution 04 p6). Its figure (p8) shows this narrower cloud, from about 1.6 m to 2.45 m.
The sheet asks for $\alpha = (0.1, 0.1, 0.01, 0.01)$ (sheet04.pdf p2). A private test checks the official text.

### Ex 3: the circle of the velocity model (pen and paper)

A robot with constant $v$ and $\omega \neq 0$ drives on a circle (L06 p29).
(a) asks for the center from the velocities. (b) and (c) find it from two poses alone, without the velocities.
L06 p34-36 then computes $v$ and $\omega$ from two poses.

**Derivation (a).** Integrate $\dot x = v\cos\theta$, $\dot y = v\sin\theta$, $\dot\theta = \omega$:

$$x(t) = x + \tfrac{v}{\omega}\big(\sin(\theta + \omega t) - \sin\theta\big), \qquad y(t) = y - \tfrac{v}{\omega}\big(\cos(\theta + \omega t) - \cos\theta\big)$$

With $c = \big(x - \tfrac{v}{\omega}\sin\theta,\ y + \tfrac{v}{\omega}\cos\theta\big)$ this reads $x(t) - c_x = \tfrac{v}{\omega}\sin(\theta + \omega t)$ and $y(t) - c_y = -\tfrac{v}{\omega}\cos(\theta + \omega t)$.
So the distance to $c$ is $|v/\omega|$ at all times: $c$ is the center. The signed radius $\lambda = v/\omega$ puts $c$ left of the heading for $\omega > 0$.

**Derivation (b).** Both positions lie on the circle: $|p - c| = |p' - c|$. All such points form the perpendicular bisector of the chord $p p'$.
It passes the midpoint $\tfrac12(p + p')$. The vector $(y - y',\ x' - x)$ is orthogonal to the chord $(x' - x,\ y' - y)$: their dot product is 0. So

$$c = \tfrac12\begin{pmatrix} x + x' \\ y + y' \end{pmatrix} + \mu\begin{pmatrix} y - y' \\ x' - x \end{pmatrix}, \qquad \mu \in \mathbb{R}.$$

**Derivation (c).** From (a), $c - p = \lambda(-\sin\theta, \cos\theta)$ is orthogonal to the heading $(\cos\theta, \sin\theta)$. Put (b) into $(c - p)\cdot(\cos\theta, \sin\theta) = 0$:

$$\Big(\tfrac{x' - x}{2} + \mu(y - y')\Big)\cos\theta + \Big(\tfrac{y' - y}{2} + \mu(x' - x)\Big)\sin\theta = 0 \;\Rightarrow\; \mu = \frac12\,\frac{(x - x')\cos\theta + (y - y')\sin\theta}{(y - y')\cos\theta - (x - x')\sin\theta}$$

The denominator is 0 only when the chord is parallel to the heading: a straight motion, $\omega = 0$.

**Analogy.** Two points on a roundabout. The center lies on the line that is equally far from both. The direction of your car tells you where on that line.

**Do.** Fill in `circle_center_from_velocities` (a), `mu_from_poses` (c) and `circle_center_from_poses` (b).
The tests drive 300 random arcs, both turn directions, with the start headings 0, $\pi$, $\pm\pi/2$.

**Observe.** Over 2004 random arcs, the two centers differ by at most $4.4 \cdot 10^{-15}$ m (`results.json`, key `circle`).

![An arc, its chord, the bisector and both centers](figures/sheet04_circle.png)

**Teach back.** Why does the direction of the start heading fix $\mu$, while the end heading $\theta'$ does not enter (c)?

**Gap check.** Reread L06 p32-35. Draw the chord, the bisector and the line from $p$ orthogonal to the heading.

**Course pitfall.** Solution 04 p12 divides by $\sin\theta$. Its derivation does not hold for $\theta = 0$ or $\pi$; the formula still does (our dot product needs no division).
L06 p36 computes $v = \tfrac{\Delta\theta}{\Delta t} r^*$ with $r^* \geq 0$ and an unwrapped $\Delta\theta$. A right turn with $v = 1$, $\omega = -0.5$ gives $v = -1.0$.
An arc across the angle $\pm\pi$ with $\omega = 0.5$ gives $\omega = -5.78$. [`helpers.velocities_from_poses`](helpers.py) wraps $\Delta\theta$ and uses the signed radius: $(1.0, -0.5)$ and $(0.5, 0.5)$.
Sheet04.pdf p2 points to "page 30" for the circle. In the SS23 deck the circle is on p29; p30 shows the velocity noise.

## Our numbers against the official solution

| Quantity | Ours | Official solution 04 | Agree? |
|---|---|---|---|
| Sampler input | Variance, as sheet04.pdf p1 asks | Standard deviation (p2) | No: **Course pitfall** of Ex 1d |
| Rejection box | $\pm 5\sigma$; accepts 0.2507 of the proposals | $\pm 5\sigma$ (p2) | Yes |
| Timing | Table of Ex 1d, 5 samplers, 2 modes | A script that prints µs per call (p2); no numbers in the PDF | Nothing to compare |
| Ex 2b answer | A new pose at each call; most likely: no noise; cloud mean $y'$ = 4.9675 | A new pose at each call; most likely: no noise (p4) | Yes; we add the mean |
| Ex 2c noise | $\alpha = (0.1, 0.1, 0.01, 0.01)$: std of $x'$ 0.2488 m | `a = [0.05, 0.05, 0.01, 0.01]` (p6); figure (p8): $x$ from about 1.6 to 2.45 m | No: **Course pitfall** of Ex 2c |
| Ex 2c with the official noise | std of $x'$ 0.1275 m, $\pm 3.5$ std = 1.55 to 2.45 m | Figure (p8) | Yes |
| Ex 3 formulas | (1), (2) and $\mu$ hold on 2004 random arcs | Hand-written proofs (p10-12) | Yes; the p12 proof divides by $\sin\theta$ |
| Slide references | L06 p22 (12 uniforms), p42-43 (rejection), p24 (model) | "slide 19", "slide 25", "slide 27" (p2, p5) | Other numbering. The SS23 PDF pages are ours. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `sample_normal_twelve(rng, mu, var, n=1)` | Ex 1a | `(n,)` samples of $N(\mu, \sigma^2)$ |
| `sample_normal_rejection(rng, mu, var, n=1)` | Ex 1b | `(n,)` samples; `var = 0` gives `mu` |
| `sample_normal_boxmuller(rng, mu, var, n=1)` | Ex 1c | `(n,)` samples |
| `time_samplers(rng, n_calls, n_vector, repeat)` | Ex 1d | `{name: {"per_call_us", "vectorized_ns_per_sample"}}` for 5 names |
| `sample_motion_model(rng, x, u, alpha, sampler)` | Ex 2a | New pose(s), shape of `x`; `u = (rot1, rot2, trans)` |
| `evaluate_motion_model(rng, x, u, alpha, n, sampler)` | Ex 2c | `(n, 3)` poses |
| `circle_center_from_velocities(x, v, w)` | Ex 3a | Center `(2,)` |
| `mu_from_poses(x, x_next)` | Ex 3c | $\mu$ |
| `circle_center_from_poses(x, x_next)` | Ex 3b | Center `(2,)` |

| Code we reuse | Where |
|---|---|
| `velocity_circle_center`, `circle_center_from_poses` (Ex 3a, 3b of our solution) | [`fundamentals/mcl/motion.py`](../../fundamentals/mcl/motion.py) |
| `irwin_hall_cdf`, `rejection_acceptance_rate` (tests, `run.py`) | [`fundamentals/mcl/sampling.py`](../../fundamentals/mcl/sampling.py) |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 04` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 04 sample_motion_model` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/sheet04_sampling_motion/run.py [--quick]` | Writes 4 PNG files and `results.json` (10 s). `--quick` writes to `figures/quick/` (2 s). |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 04` | `DONE`: 29 passed, 0 failed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 04` | `OPEN`: 2 passed, 27 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet04_sampling_motion/run.py` | 4 PNG files and `results.json` on `node-6360` |
| Style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet04_sampling_motion/README.md` | Exit status 0 |
