# Sheet 00: Python setup

## Overview

This sheet checks your tools before the robotics starts. You write one function, plot it and draw random numbers.
The random numbers matter most: every filter of this course (particle filter, MCL, FastSLAM) runs on them.

| Item | Value |
|---|---|
| Sheet | `sheet00.pdf`, pages 1 and 2 |
| Lecture | None. The sheet prepares lecture 05 (probability) and lecture 06 (sampling). |
| Official solution | `files/exercises/solutions/00/myfirstscript.py` (course copy) |
| Your file | [`exercise.py`](exercise.py): 5 functions to fill in |
| Our solution | [`solution.py`](solution.py) |
| Time | About 30 minutes |
| After this sheet | You can plot a function, draw seeded samples and judge a sample mean with its standard error. |

<p align="center">
  <img src="assets/flow_mr-s00-workflow.png" alt="Read the task in this README, fill in exercise.py and run check.py run --sheet 00. OPEN or FAIL sends you back to exercise.py; DONE lets you run run.py --target exercise. Compare the result with figures/ and solution.py, then answer the teach-back questions." width="920">
</p>

*Read from left to right; the arrow under the row sends an OPEN or FAIL result back to exercise.py.*

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Local course copy | Optional for this sheet. One test reads it and skips without it. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 00
pixi run --frozen -e pora python mobile_robotics/sheet00_setup/run.py --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 7 open tests.
The second command writes your figures with the suffix `_exercise` into `figures/`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1: a function in a script

A Python function takes inputs and returns one value. NumPy functions such as `np.cos` work on one number and on a whole array.
So one definition of $f(x)=\cos(x)\,e^{x}$ serves both cases.

**Analogy.** A recipe card: you write it one time, and you use it for one cake or for a hundred.

**Do.** Fill in `f(x)` in `exercise.py`. Use `np.cos` and `np.exp`, not `math.cos`: the `math` module fails on arrays.

**Observe.** `check.py` runs `test_ex1_f_at_known_points`: $f(0)=1$, $f(\pi)=-e^{\pi}\approx-23.14$, $f(\pi/2)=0$.

**Teach back.** Why does `math.cos(np.array([0.0, 1.0]))` fail, but `np.cos` of the same array works?

**Gap check.** If you cannot say it, look up "vectorized operation" in the NumPy documentation.

### Ex 2: plot and save

A plot is a set of points joined by lines. More points give a smoother curve.
On $[-2\pi, 2\pi]$ the factor $e^{x}$ grows from 0.002 to 535, so the right end dominates the picture.

**Analogy.** A photo of a mountain range from far away. The highest peak sets the scale, and the hills on the left look flat.

**Do.** Fill in `plot_f(path, n)`: `np.linspace` with both ends, then `plt.plot`, `fig.savefig(path)` and `plt.close(fig)`.

**Observe.** Our run: the minimum of $f$ is -35.89 and the maximum is 535.49 on the interval.

![f(x) = cos(x) exp(x) on [-2 pi, 2 pi]](figures/sheet00_f.png)

**Teach back.** The curve crosses zero at $\pm\pi/2$ and $\pm 3\pi/2$. Which factor of $f$ decides that, and which factor decides the height?

**Gap check.** If the left part of your plot looks flat, that is correct. Plot $\log\lvert f(x)\rvert$ to see the left part.

### Ex 3: random numbers, means and seeds

A sample mean is itself random. Its typical error is the standard error: $\sigma/\sqrt{n}$.
With $\sigma=2$ and $n=100{,}000$ that is 0.0063. A uniform sample on $[0,10]$ has $\sigma=10/\sqrt{12}=2.887$.
A seed fixes the sequence of random numbers, so a run repeats exactly.

**Analogy.** A survey of 100,000 people gives a result close to the truth. A second survey gives a slightly different number. The seed is a recording of one survey: you can play it again.

**Do.** Fill in `draw_samples`, `sample_stats` and `plot_histograms`. Take both samples from one generator: `np.random.default_rng(seed)`.

**Observe.** Our run with seed 123 (source: [`figures/results.json`](figures/results.json)):

| Sample | Mean | True mean | Standard error | Distance in standard errors | Std | True std |
|---|---|---|---|---|---|---|
| Normal | 5.0026 | 5 | 0.0063 | 0.4 | 1.9996 | 2 |
| Uniform | 5.0191 | 5 | 0.0091 | 2.1 | 2.8879 | 2.8868 |

A distance of 2.1 standard errors is normal: about 1 run in 28 gives that much or more.
The tests allow 5 standard errors, so a correct sampler fails them in fewer than 1 run in a million.

![Histograms of the two samples with their true densities](figures/sheet00_histograms.png)

**Teach back.** You need the mean of a normal sample to 0.001 precision with $\sigma=2$. How many samples do you need?

**Gap check.** The answer is about $(2/0.001)^2 = 4$ million. If you got another number, reread the standard-error formula above.

**Course pitfall.** The official solution seeds the global state with `np.random.seed(123)`.
Any other code that draws from `np.random` then changes your sequence. A `Generator` object (`default_rng`) keeps its own state.
The two methods give different numbers for the same seed. Do not compare your numbers with the official ones digit by digit.

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `f(x)` | Ex 1 | $\cos(x)e^{x}$, a number or an array |
| `plot_f(path, n=400)` | Ex 2 | `(x, y)`; writes a PNG file |
| `draw_samples(n=100_000, seed=123)` | Ex 3a, 3b, 3e | `(normal, uniform)` arrays |
| `sample_stats(samples)` | Ex 3c | `(mean, std)` as floats, std with `ddof=0` |
| `plot_histograms(normal, uniform, path, bins=100)` | Ex 3d | nothing; writes a PNG file |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 00` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 00 f` | Prints our solution of `f`. |
| `pixi run --frozen -e pora python mobile_robotics/sheet00_setup/run.py` | Writes the figures and `results.json` of our solution. |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python -m pytest -q mobile_robotics/sheet00_setup` | 8 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 00` | `OPEN`: 1 passed, 7 open |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet00_setup/run.py` | 2 PNG files and `results.json` |
