# Sheet 06: Discrete filter and particle filter

## Overview

Two ways to hold a belief about the robot's position. Exercise 1 keeps one probability for each cell of a 1D world.
Exercise 2 keeps a set of particles: each particle is one guess of the pose $(x, y, \theta)$.
You write the three steps of a particle filter: move the particles, weight them, resample them.
Then the filter runs on the course landmark data, and on simulated data in the same format with ground truth.

| Item | Value |
|---|---|
| Sheet | `sheet06.pdf` p1-2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture | `08-discrete` p4 (discrete Bayes filter); `09-pf-mcl` p16 (weight), p20-22 (particle filter), p24-25 (stochastic universal sampling); `06-motion-models` p24 |
| Official solution | `files/exercises/solutions/06/sheet06sol.pdf`, 7 pages, dated 2020, and the notebook `Bayes_filter.ipynb` (both private) |
| Framework and data | `extracted/pf_framework/`: `particle_filter.py`, `world.dat` (9 landmarks), `sensor_data.dat` (331 steps) |
| Your file | [`exercise.py`](exercise.py): 6 functions to fill in |
| Our solution | [`solution.py`](solution.py); the filter loop, readers, simulator and plots in [`helpers.py`](helpers.py) |
| Deeper lesson | [`fundamentals/mcl/`](../../fundamentals/mcl/README.md), stages 5 and 6: four resampling schemes, $n_{eff}$ gating, map-based MCL, kidnapping |
| Time | About 3 hours |
| After this sheet | You can run a discrete Bayes filter with walls. You can write a particle filter and judge it without ground truth. |

```mermaid
flowchart LR
    S["particles<br/>(global start)"] --> A["Ex 2a: move<br/>odometry + noise"]
    A --> B["Ex 2b: weight<br/>range-only p(z given x)"]
    B --> C["Ex 2c: resample<br/>stochastic universal sampling"]
    C -->|next step| A
    C --> E["mean pose"]
    E --> R["course data: residuals<br/>simulated data: error to the truth"]
```

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Earlier sheets | [Sheet 04](../sheet04_sampling_motion/README.md): the odometry motion model. [Sheet 05](../sheet05_sensor_models/README.md): likelihoods of a landmark reading. |
| Private course copy | Needed for the course data (1 test, 4 rows of the study). Without it, these skip; the simulated data still runs. |
| Repository code | Readers and simulator of [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md): `course_data.py`, `simulator.py` |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 06
pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py --target exercise --workers 8
```

The first command tests your `exercise.py`. At the start it reports `OPEN`: 21 open tests, 1 passed.
The second command runs 240 filters (about 2 CPU minutes) and writes your figures with the suffix `_exercise`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1: a discrete Bayes filter in a world with walls

The world has 20 cells; the robot starts in the 10th cell, index 9. A forward command moves it 0, 1 or 2 cells with 0.25, 0.5, 0.25.
Backward is the mirror image. The action update sums over all cells the robot could come from (L08 p4, lines 9-11):

$$Bel'(x) = \sum_{x'} P(x \mid u, x')\, Bel(x'), \qquad P[j, i] = P(x_t = j \mid x_{t-1} = i, u)$$

The wall rules of the sheet (sheet06.pdf p1) equal one simple rule: the wall stops the robot.
From the second-to-last cell, "two cells" would pass the wall. So it ends in the last cell: $0.5 + 0.25 = 0.75$. From the last cell every move ends there: 1.0.

**Analogy.** Sand poured along a gutter with a closed end. The sand spreads with each step and piles up at the end.

**Do.** Fill in `transition_matrix`, `predict` and `run_discrete_filter`. Each column of $P$ must sum to 1.
Trap: the sheet counts cells from 1, Python from 0. The hint of the sheet puts the 1 at index 9.

**Observe.** From [`figures/results.json`](figures/results.json), key `ex1`:

| Belief | Largest cell (index) | Mean index | Mass in the last cell |
|---|---|---:|---:|
| after 9 forward commands | 19, the wall: 0.4073 | 17.573 | 0.4073 |
| after all 12 commands | 15: 0.2050 | 14.573 | 0.0064 |

![Belief after each command, and the final belief](figures/sheet06_discrete.png)

| Observation | Why |
|---|---|
| Each backward command moves the mean by exactly 1 cell: 17.573 to 14.573. | The left wall is far away. The mean move is $0.5 \cdot 1 + 0.25 \cdot 2 = 1$. |
| The 9 forward commands move the mean by 8.573, not 9. | The right wall stops the robot: it eats 0.427 cells of motion. |
| Every belief sums to 1 within $10^{-12}$. | Each column of $P$ sums to 1. The test also compares with 400,000 simulated robots. |

**Teach back.** After 9 forward commands, 0.41 of the belief sits in the last cell. Why does the next backward command not move all of it?

**Gap check.** Reread L08 p4. Then write down column 19 of $P$ for a backward command.

**Course pitfall.** The `main()` of solution 06 p3 plots the belief BEFORE each command. No plot shows the final belief after 12 commands.
Its last plot shows the belief after 11 commands: peak at index 16, not 15 (dashed line in our figure).
The notebook `Bayes_filter.ipynb` cell 1 stores a 1-element array in one array element. NumPy 2.4 (environment `pora`) raises `ValueError`.
With that one line changed in a scratch copy, the notebook gives our final belief exactly: largest difference 0.0.

### Ex 2a: move the particles

Each particle moves by the odometry reading plus its own noise (L06 p24). The noise is $\alpha = (0.1, 0.1, 0.05, 0.05)$ (sheet06.pdf p2).
The motion model is the proposal of the particle filter (L09 p26). It spreads the particles where the robot could be.

**Analogy.** A search team in fog. Each searcher walks the reported route, but each one drifts a bit differently.

**Do.** Fill in `sample_motion_model(rng, odometry, particles, alpha)` for all particles at once, without a Python loop.
Trap: the data file orders the odometry `r1 t r2`. Sheet 04 ordered it (rot1, rot2, trans).

**Observe.** With $\alpha = 0$ each particle moves exactly. For 200,000 particles the motion parts have the L06 p24 standard deviations within 2 % (tests).

**Teach back.** Why must each particle draw its own noise? What happens if all particles share one noise draw?

**Gap check.** Reread L09 p26 and sheet 04, Ex 2.

### Ex 2b: weight the particles

The weight of a particle is target over proposal. Here that is the likelihood of the readings at the particle (L09 p16 and p22).
The filter uses only the ranges (sheet06.pdf p2). Readings are independent, so their densities multiply:

$$w_i \propto \prod_{k} \mathcal N\big(r_k;\ \lVert l_k - (x_i, y_i) \rVert,\ \sigma_r^2\big), \qquad \sigma_r = 0.2\ \text{m}, \qquad \sum_i w_i = 1$$

**Analogy.** A lottery with one ticket per searcher. Searchers whose position fits the distances to the landmarks get more tickets.

**Do.** Fill in `eval_sensor_model`. Add log densities and subtract the largest before `exp`.
Trap: a product of a few small densities is 0.0 for every particle far from the truth. Then you divide 0 by 0.

**Observe.** The tests compare the weights with `scipy.stats.norm.pdf` products. Particles 100 m away still get finite weights. A step without readings gives equal weights.

**Teach back.** The bearings are in the data, but the filter ignores them. Which part of the pose do the ranges alone fix slowly?

**Gap check.** Reread L09 p16, then sheet 05, Ex 2: the range factor of $p(z \mid x, l)$.

**Course pitfall.** Sheet06.pdf p2 points to "slide 15" for the weight. In the SS23 deck the weight $w = \alpha\, p(z \mid x)$ is on p16; p15 shows only particles.
The official code cites "slide 27" and "slide 33" for the motion and sensor models (solution 06 p4-5). In the SS23 decks they are L06 p24 and L07 p34.

### Ex 2c: resample by stochastic universal sampling

Resampling draws $N$ new particles; particle $i$ gets about $N w_i$ copies (L09 p23).
Stochastic universal sampling uses ONE random number $u_1 \in (0, 1/N]$ and $N$ pointers $1/N$ apart (L09 p25):

$$u_j = u_1 + \tfrac{j - 1}{N}, \qquad \text{pick } i \text{ with } c_{i-1} < u_j \leq c_i, \qquad c_i = \sum_{k \leq i} w_k$$

So particle $i$ gets $\lfloor N w_i \rfloor$ or $\lceil N w_i \rceil$ copies, and never 0 copies by bad luck when $N w_i \geq 1$.

**Analogy.** A roulette wheel with $N$ equally spaced pointers. You spin it once, not $N$ times.

**Do.** Fill in `resample_particles(rng, particles, weights)`. `np.searchsorted` on the cumulative weights does the loop of L09 p25 in one call.

**Observe.** The tests check 200 random weight vectors: every count is the floor or the ceiling of $N w_i$.
With equal weights every particle survives exactly once. Over 2,000 runs the mean count matches $N w_i$.

**Teach back.** With equal weights, how many particles does multinomial resampling lose on average? And stochastic universal sampling?

**Gap check.** Reread L09 p24-25. The deep lesson measures 63 % kept for multinomial resampling (stage 5).

### Ex 2: the whole filter on the course data and on simulated data

`helpers.run_particle_filter` holds the loop of the framework: uniform start in $[-1, 12] \times [0, 10]$, 1,000 particles, resampling at every step.
The course data has no ground truth. We judge a run by its residuals: the readings minus the readings expected at the mean pose.
The filter never uses the bearings, so the bearing residuals are a held-out check of the heading.
The simulator of [`fundamentals/landmark_slam/simulator.py`](../../fundamentals/landmark_slam/simulator.py) writes runs in the course format, plus the true poses.

**Analogy.** A weather forecast without the real weather. You still check that the forecast explains the measurements.

**Do.** Run `run.py`. It runs each row 30 times with other seeds; a simulated seed also draws a new world.
A course run converged if the range residuals of its last 50 steps have an RMS below 0.3 m.
A simulated run counts as converged when its position error stays below 0.5 m over the last 50 steps.

**Observe.** Course data, 30 seeds per row (`results.json`, key `ex2`):

| Start | Particles | Converged (95 % CI) | Range residual RMS | Bearing residual RMS (held out) | Seconds per run |
|---|---:|---:|---:|---:|---:|
| global | 300 | 6/30 (10-37 %) | 0.104 m | 0.069 rad | 0.17 |
| global | 1,000 (framework) | 21/30 (52-83 %) | 0.104 m | 0.070 rad | 0.35 |
| global | 3,000 | 28/30 (79-98 %) | 0.104 m | 0.069 rad | 0.66 |
| known, (0, 0, 0) | 1,000 | 30/30 (89-100 %) | 0.104 m | 0.069 rad | 0.34 |

Residuals: medians over the converged runs. A failed run had a range residual RMS of at least 0.77 m (1,000 particles).
Converged runs end at $(5.042, 4.947)$ m and 1.594 rad. Odometry alone from $(0, 0, 0)$ ends at $(5.053, 4.940)$ m.
After step 50, the filter path stays a median 0.12 m from that odometry path.

![Two runs on the course data: one converges, one locks onto a wrong place](figures/sheet06_pf_course.png)

Simulated data, 30 seeds per row. Each seed draws a new world and noise: 321 to 327 steps, noise 0.1 m and 0.05 rad.

| Start | Particles | Converged (95 % CI) | Position RMSE, last 50 steps: median (10-90 %) | Heading RMSE | Converged at step (median) |
|---|---:|---:|---:|---:|---:|
| global | 300 | 9/30 (17-48 %) | 0.041 m | 3.0° | 62 |
| global | 1,000 | 16/30 (36-70 %) | 0.038 m (0.032-0.057) | 3.0° | 79 |
| global | 3,000 | 26/30 (70-95 %) | 0.037 m (0.031-0.051) | 2.9° | 10.5 |
| known (true start) | 1,000 | 30/30 (89-100 %) | 0.038 m (0.032-0.056) | 3.0° | 0 |

![Position error over the steps for 300, 1000 and 3000 particles, and one converged run](figures/sheet06_pf_simulated.png)

| Observation | Why |
|---|---|
| With the framework's 1,000 particles, 9 of 30 course runs lock onto a wrong place. | After the first steps few particles stand near the truth. Resampling at every step kills the others. |
| 3,000 particles fix most runs; a known start fixes all. | Global localization needs particles near the truth early. Tracking needs only a few. |
| Converged runs agree: 0.104 m range residual, the noise that the deep FastSLAM lesson fits (0.10 m). | The filter explains the data as well as the noise allows. |
| The held-out bearing residual is 0.069 rad; the data noise is 0.05 rad. | A heading error of about 3° adds to it. The simulation measures 3.0° directly. |
| On simulated data the converged error is 0.038 m, with any particle count. | Once converged, the noise sets the error, not $N$. |

**Teach back.** On the course data, a global start fails in 9 of 30 runs. Why does a known start never fail?

**Gap check.** Reread L09 p26-34. Then read stage 6 of the deep lesson: random particles rescue a lost filter.

**Course pitfall.** The framework `particle_filter.py` is Python 2: `print "..."` (lines 165, 168) and `len(...)/2` (line 176).
`python particle_filter.py` (sheet06.pdf p2) stops with a `SyntaxError` under Python 3. Our loop is in `helpers.py`.
The notebook `Bayes_filter.ipynb` cell 4 resamples with a function that loops over the global `n`, not its argument. Its generator has no seed, so its printed list does not repeat.

## Our numbers against the official solution

| Quantity | Ours | Official | Agree? |
|---|---|---|---|
| Ex 1 final belief | Peak 0.2050 at index 15, mean index 14.573 | Notebook, scratch run with one NumPy 2 change: the same 20 numbers, largest difference 0.0 | Yes |
| Ex 1 belief after 9 forward | 0.4073 in the last cell | Notebook: the same, largest difference 0.0 | Yes |
| Ex 1 sum of the belief | 1 within $10^{-12}$ | The PDF prints the sum after each step (p3) | Yes |
| Ex 1 plotted belief | After 12 commands | The PDF code plots after 11 commands (p3) | No: **Course pitfall** of Ex 1 |
| Ex 2a noise | $\alpha = (0.1, 0.1, 0.05, 0.05)$, standard deviations as L06 p24 | The same (p4) | Yes |
| Ex 2b weights | Product of range densities, $\sigma_r = 0.2$, computed in logs | The same product, computed directly (p5-6) | Yes; ours stays finite far from the landmarks |
| Ex 2c resampling | Stochastic universal sampling, $u_1 \in (0, 1/N]$ | The same loop, $u_1 \in [0, 1/N)$ (p6-7) | Yes |
| Ex 2 result | Converged runs end at (5.042, 4.947) m, 1.594 rad | No number in the solution | Nothing to compare |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `transition_matrix(direction, n_cells=20)` | Ex 1 | $P$, shape `(n, n)`; columns sum to 1 |
| `predict(bel, direction)` | Ex 1 | The belief after one command |
| `run_discrete_filter(commands, n_cells, start)` | Ex 1 | Beliefs, shape `(len(commands) + 1, n)` |
| `sample_motion_model(rng, odometry, particles, alpha)` | Ex 2a | New particles `(N, 3)`; `odometry = (r1, t, r2)` |
| `eval_sensor_model(ids, ranges, particles, landmarks, sigma_r)` | Ex 2b | Weights `(N,)`, sum 1 |
| `resample_particles(rng, particles, weights)` | Ex 2c | `(N, 3)` particles |

| Given in `helpers.py` | Use |
|---|---|
| `load_course()`, `simulate(seed)` | The course data (private) or a simulated run, both read by the course reader |
| `run_particle_filter(m, data, n_particles, seed, start_pose)` | The framework loop with your functions |
| `mean_pose`, `errors`, `residuals`, `dead_reckoning`, `converged_at` | Estimates and checks |

| Code we reuse | Where |
|---|---|
| `sample_motion_model_odometry` (Ex 2a), `systematic` (Ex 2c) | [`fundamentals/mcl/motion.py`](../../fundamentals/mcl/motion.py), [`fundamentals/mcl/resampling.py`](../../fundamentals/mcl/resampling.py) |
| `read_world`, `read_sensor_data`, `simulate` | [`fundamentals/landmark_slam/course_data.py`](../../fundamentals/landmark_slam/course_data.py), [`simulator.py`](../../fundamentals/landmark_slam/simulator.py) |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 06` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 06 eval_sensor_model` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py --workers 8` | 240 filter runs, 3 PNG files and `results.json` (20 s with 8 workers). |
| `pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py --quick` | 5 seeds per row instead of 30; writes to `figures/quick/`. |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 06` | `DONE`: 22 passed, 0 failed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 06` | `OPEN`: 1 passed, 21 open, 0 failed |
| Study | `pixi run --frozen -e pora python mobile_robotics/sheet06_discrete_pf/run.py --workers 8` | 240 runs in 18 s on an interactive node; 3 PNG files and `results.json` |
| Official notebook | Scratch copy of cells 0-2, one line changed for NumPy 2 | Final belief equal to ours, largest difference 0.0 |
| Style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet06_discrete_pf/README.md` | Exit status 0 |
