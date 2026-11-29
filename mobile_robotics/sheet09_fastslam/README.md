# Sheet 09: FastSLAM 1.0

## Overview

SLAM estimates the robot path and the landmark map together. FastSLAM splits this large problem.
Particles guess the path. If a particle knew its path, each landmark would be a small, separate problem (deck 14 p17-18).
So each particle keeps one 2x2 EKF per landmark (deck 14 p20). You write the three steps of the filter: sample, update and weigh, resample.

$$
p(x_{1:t}, l_{1:M} \mid z_{1:t}, u_{1:t}) = p(x_{1:t} \mid z_{1:t}, u_{1:t}) \prod_{i=1}^{M} p(l_i \mid x_{1:t}, z_{1:t})
$$

The factorization is on deck 14 p12-13 and p18. The deck credits it to Murphy (1999).

| Item | Value |
|---|---|
| Sheet | `sheet09.pdf`, pages 1 and 2, in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Algorithm listing | `files/exercises/download/fastSLAM_algorithm.pdf`, 4 pages (private; the text is an image, render it) |
| Lecture decks | `13-slam` p14-19 (SLAM, state), p47 (EKF-SLAM cost). `14-slam-landmark_fastslam` p12-19 (factorization), p20-24 (FastSLAM), p26-29 (cost). `09-pf-mcl` p22-25 (particle filter, resampling). `06-motion-models` p24 (sampler). |
| Official solution | `files/exercises/solutions/09/sheet09sol.pdf`, 6 pages (private) |
| Course framework | `extracted/fastSLAM_framework/`: `fastslam.py` (Python 2, not run here), the data `world.dat`, `sensor_data.dat` |
| Your file | [`exercise.py`](exercise.py): 6 functions to fill in |
| Our solution | [`solution.py`](solution.py). Where a task is one function of the deep lesson, it imports that function. |
| Helpers (no task) | [`helpers.py`](helpers.py): particle set, data, filter loop, simulator, metrics, plots |
| Deeper lesson in this repository | [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md): FastSLAM 1.0 against EKF-SLAM, 6,900 measured runs, 37 tests. Particles, noise, path degeneracy, cost, data association. |
| Time | About 2 hours, then the deep lesson |
| After this sheet | You can write FastSLAM 1.0 and explain each step's difference to the particle filter of sheet 06. |

```mermaid
flowchart TD
    S["particle set at t-1<br/>N x (pose, one 2x2 EKF per landmark, log weight)"] --> A["(a) sample_motion_model<br/>each pose moves with its own odometry noise"]
    A --> R{"for each reading<br/>(id j, range, bearing)"}
    R -->|"landmark j new"| I["(b) init_landmark<br/>mu = h^-1(z, x), Sigma = H^-1 Q_t H^-T"]
    R -->|"landmark j seen"| U["(b) update_landmark<br/>EKF update, log w += log N(z - z_hat; 0, Q)"]
    I --> C["(c) resample_particles<br/>stochastic universal sampling, copy the maps"]
    U --> C
    C --> S2["particle set at t"]
```

**Noise names.** Sheet 09 calls the measurement noise $Q_t$ (sheet09.pdf p2, eq. (2)), as the algorithm listing does.
Sheet 07 and decks 10-11 call the measurement noise $R_t$ and the motion noise $Q_t$. The table in [`../sheet07_ekf/README.md`](../sheet07_ekf/README.md) lists all sources.
In this lesson $Q_t$ is the reading noise and $Q = H\Sigma H^\top + Q_t$ the covariance of the predicted reading. The code says `meas_cov`.

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Private course copy | Optional. One test and part 2 of `run.py` read the course data. Without the copy they skip. |
| Background | The particle filter of sheet 06 (deck 09) and the EKF of sheet 07 (deck 11). |
| Reused code | `fundamentals/landmark_slam/`: the model functions, the sampler, SUS, the reader, the simulator, the metrics. See the header of [`helpers.py`](helpers.py). |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 09
pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py --target exercise --quick
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 14 open tests.
The second command runs your filter on the course data and on simulated runs, 5 seeds each. It writes figures with the suffix `_exercise`.
Without `--quick`, `run.py` uses 20 seeds on the course data and 50 simulated runs (about 1 minute).

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
Sheet 09 also asks for each task: how is this step different from the particle filter for localization? Each task gives our short answer.

### (a) Sample the motion

Each particle is one guess of the path. In each step it moves by the odometry plus its own noise (deck 06 p24).
The noise is a standard deviation that grows with the motion:

$$
\sigma_{rot1} = \alpha_1|\delta_{rot1}| + \alpha_2\delta_{trans}, \qquad
\sigma_{trans} = \alpha_3\delta_{trans} + \alpha_4(|\delta_{rot1}| + |\delta_{rot2}|), \qquad
\sigma_{rot2} = \alpha_1|\delta_{rot2}| + \alpha_2\delta_{trans}
$$

The sheet sets $\alpha = (0.1, 0.1, 0.05, 0.05)$ (sheet09.pdf p1, eq. (1)).

**Analogy.** A hundred people follow the same directions: "turn a bit, walk 10 cm". Each person slips a little differently.

**Do.** Fill in `sample_motion_model(poses, u, alpha, rng)`. Draw all noise from `rng`.
The trap: here the $\alpha$ terms give standard deviations (deck 06 p24, solution 09 p2). Thrun's book uses the same letters for variances.

**Observe.** `test_a_the_three_noise_terms_have_the_sheet_standard_deviations` moves 40,000 particles one step.
It recovers each particle's noisy turn, drive and turn from its move. All three spreads match the formulas within 3 %. The variance form fails this test.
Our solution imports `sample_motion` from `fundamentals/landmark_slam/models.py` line 54.

Our answer to the sheet question: the sampler is the same as in the particle filter of sheet 06. Solution 09 p2 says the same.
The difference is what a particle carries. The motion moves the pose. The map of the particle stays: landmarks do not move.

**Teach back.** Why can the motion step leave all landmark EKFs of a particle unchanged?

**Gap check.** Reread deck 14 p21 (action update) and Stage 1 of the deep lesson.

### (b) Update the landmark EKFs and the weights

A particle knows its own pose. Given the path, the landmarks are independent of each other (deck 14 p17).
So each particle updates each landmark alone, with a 2x2 EKF. A new landmark starts where the reading puts it (algorithm p2, lines 7-9):

$$
\mu_j = h^{-1}(z_t, x_t), \qquad H = \frac{\partial h}{\partial l}\bigg|_{\mu_j}, \qquad \Sigma_j = H^{-1} Q_t H^{-\top}
$$

A known landmark gets the EKF update of algorithm p4, lines 12-17. The reading also weighs the particle (line 18):

$$
Q = H\Sigma_j H^\top + Q_t, \qquad K = \Sigma_j H^\top Q^{-1}, \qquad
w^{[k]} \leftarrow w^{[k]}\,\mathcal{N}(z_t - \hat z;\ 0,\ Q)
$$

The sheet sets $Q_t = \mathrm{diag}(1.0, 0.1)$: range variance 1 m², bearing variance 0.1 rad² (sheet09.pdf p2, eq. (2)).
A new landmark multiplies every weight by the same constant $p_0$ (line 10). The constant cancels when you normalize the weights.

**Analogy.** Each particle is a surveyor with a private notebook. A new point starts a new page. A reading that fits the notebook raises the surveyor's credibility.

**Do.** Fill in `init_landmark`, `update_landmark` and `eval_sensor_model`. The code keeps $\log w$, so a product of many small numbers does not underflow.
Three traps. Wrap the bearing difference. Use $Q$, not $Q_t$ alone, in the weight. Do not change the weights for a new landmark.
Solution 09 p3 sets every weight to 1 at the start of a step. That is correct only because the filter resamples at every step.

**Observe.** `test_b_maps_and_weights_equal_the_landmark_slam_lesson` feeds the same poses and readings to your function and to `FastSLAM1.update` of the deep lesson.
The maps agree to $10^{-10}$ and the log weights to $10^{-8}$. `test_b_a_new_landmark_starts_where_the_reading_says` checks $H\Sigma_j H^\top = Q_t$.

Our answer to the sheet question: the localization filter of sheet 06 only weighs (deck 09 p22). It uses a known map and the reading noise alone.
FastSLAM also updates the map of each particle. Its weight uses $Q = H\Sigma H^\top + Q_t$: the landmark itself is uncertain, so the same reading tells less.

**Teach back.** A particle sees a landmark for the first time. Why does its weight not change? What would go wrong if the weight used $Q_t$ alone later?

**Gap check.** Reread deck 14 p22-24 and algorithm p2-4. Stage 2 of the deep lesson measures the $Q_t$-alone mistake: the error barely changes, but the NEES rises.

**Course pitfall.** The framework stub sets $Q_t = \mathrm{diag}(0.1, 0.1)$ (`fastslam.py` lines 102-103). The sheet (p2, eq. (2)) and solution 09 p3 set $\mathrm{diag}(1.0, 0.1)$.
On the course data, the sheet value gives a landmark RMSE of 0.275 ± 0.150 m. The stub gives 0.321 ± 0.215 m (20 seeds).
Neither is the noise of the data. Stage 0 of the deep lesson fits 0.10 m and 0.05 rad.

### (c) Resample

The weights say which particles explain the readings. Resampling draws a new set with one random number (deck 09 p25):
$u_1 \sim U(0, N^{-1}]$, then $u_{j+1} = u_j + N^{-1}$. Each pointer picks the particle whose slice of the cumulative weights it hits.
A particle with weight $w$ gets $\lfloor Nw \rfloor$ or $\lceil Nw \rceil$ copies. In FastSLAM each copy brings its whole map.

**Analogy.** A wheel of fortune with N pointers at equal spacing, spun once. A wide slice catches several pointers. A thin slice may catch none.

**Do.** Fill in `stochastic_universal_sampling(weights, rng)` and `resample_particles(particles, rng)`.
Traps: draw one random number, not N; copy the arrays of the drawn particles; set all new log weights equal.

**Observe.** Four tests check the draw. Equal weights keep every particle once. The copy counts are floor or ceiling of $Nw$.
The mean count over 4000 draws is $Nw$. The copies do not share memory.
Our solution imports `low_variance_resample` from `fundamentals/landmark_slam/fastslam.py` line 35.

Our answer to the sheet question: the draw is the same as in sheet 06 (solution 09 p6). Two things differ.
A copy copies a map of $M$ landmarks, so a step costs $O(NM)$ (deck 14 p26). A tree of shared landmarks costs $O(N\log M)$ (p27-29).
And each resampling step loses lines of descent. Soon all particles share one old path and one old map (path degeneracy).

**Teach back.** Why does resampling hurt the old part of the map more than the current pose?

**Gap check.** Reread deck 09 p23-25 and deck 14 p26-29. The deep lesson measures the degeneracy (Stage 6) and the cost (Stage 7).

**Course pitfall.** Deck 09 p25 draws $u_1$ from $(0, 1/N]$. Solution 09 p5 draws it from $[0, 1/N)$ (`np.random.uniform(0, step)`).
With $u_1 = 0$ exactly, its loop picks the first particle even if its weight is 0. A double gives $u_1 = 0$ with a chance of about $10^{-16}$, so this is a detail.

### The whole filter: course data and simulated runs

The three tasks run in the loop of the framework (`fastslam.py` lines 194-206): sample, update and weigh, estimate, resample.
The course data has true landmarks (`world.dat`) but no true poses. The simulator of the deep lesson adds true poses.

**Analogy.** A flight simulator and a real flight. The real flight shows whether the plane lands. Only the simulator shows the exact error at every second.

**Do.** Run `pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py --target exercise`.

**Observe.** Cross-check: in this loop, the three tasks of our solution give exactly the numbers of `FastSLAM1` (deep lesson).
The test uses simulated seed 0, 323 steps and N = 100, with the same seed for both filters.
The largest difference of poses, landmark means, covariances and estimates is 0.0 (source: [`figures/results.json`](figures/results.json), key `cross_check`).

Course data, 331 steps, 1212 readings, N = 100, 20 seeds, mean ± standard deviation over the seeds (key `course`):

| Measurement noise $Q_t$ | Landmark RMSE, weighted estimate [m] | Landmark RMSE, particle with the largest weight [m] | Mean $n_{eff}$ (of 100) | End pose $(x, y, \theta)$ |
|---|---:|---:|---:|---|
| Sheet: $\mathrm{diag}(1.0, 0.1)$ | 0.275 ± 0.150 | 0.603 ± 0.380 | 99.4 | (5.053, 4.904, 1.580) |
| Framework stub: $\mathrm{diag}(0.1, 0.1)$ | 0.321 ± 0.215 | 0.528 ± 0.371 | 98.7 | (5.150, 4.831, 1.553) |

The deep lesson measured 0.295 ± 0.230 m over 50 seeds with the sheet noise (Stage 0). Our 20 seeds agree.

Simulated runs with true poses, 50 seeds, N = 100, filter noise = simulator noise (key `simulated`):

| Measure | This lesson, 50 runs | Deep lesson, Stage 5, 200 runs |
|---|---:|---:|
| ATE [m] | 0.588 ± 0.413 (median 0.491) | 0.500 ± 0.349 |
| Landmark RMSE [m] | 0.559 ± 0.465 (median 0.464) | 0.470 ± 0.355 |
| Runs with ATE above 1 m | 18 % | not reported |
| Mean $n_{eff}$ (of 100) | 64.9 | not reported |
| Time per step | 1.3 ms (Slurm job 26025295) | 0.47 ms (another Slurm node and code path) |

The mean ATE differs by 0.09 m. The standard error of the difference is about 0.06 m, so the two agree within 1.5 standard errors.

![FastSLAM on the course data and on simulated run 0](figures/sheet09_runs.png)

Left: on the course data every true landmark lies inside its 95 % ellipse. The ellipses are long: the sheet's range noise has a standard deviation of 1 m.
Right: simulated seed 0, one of the 18 % of the runs above 1 m. The path and the map turned together, and the tiny ellipses miss the true landmarks.

| Observation | Why |
|---|---|
| With the sheet noise, $n_{eff}$ stays at 99.4 of 100. The weights are almost flat. | $Q_t = \mathrm{diag}(1.0, 0.1)$ is 40 to 100 times the noise variance of the data. A reading then says almost nothing about the pose. |
| The weighted map beats the particle with the largest weight: 0.275 m against 0.603 m. | With flat weights, the largest weight is close to a random pick. The mean of 100 maps cancels part of their errors. |
| With matched noise, $n_{eff}$ falls to 64.9, and both maps have the same error (0.559 m). | The weights now select. Resampling merges the old paths, so all particles carry the same old map. |
| Some runs fail with a small, confident map (right panel). | FastSLAM 1.0 draws poses from the motion model and ignores the reading of the step. The deep lesson measures the over-confidence: median pose NEES 500 for N = 100. |

**Teach back.** With the sheet noise, why is the map of the best particle worse than the weighted mean of all maps? Would that still hold with the matched noise?

**Gap check.** Stage 5 of the deep lesson compares FastSLAM with EKF-SLAM on 200 runs. Stage 6 shows the merge of the paths.

**Course pitfall.** Sheet09.pdf p1-2 asks three times for the difference to the filter of "Exercise sheet 7". In SS23 the particle filter is sheet 06 (sheet06.pdf, Ex 2).
The official solution of sheet 09 carries the title "Exercise 10 solutions" (solution 09 p1).

## Our numbers against the official solution

The official solution gives code and three short answers, but no numbers of a run.

| Item | Official solution | Ours | Agreement |
|---|---|---|---|
| (a) $\alpha$ | (0.1, 0.1, 0.05, 0.05) as standard deviations (solution 09 p1-2) | `ALPHA_SHEET09`, the same form | Same |
| (a) answer | The particle filter samples the same way (solution 09 p2) | Same sampler; the map stays | Same |
| (b) $Q_t$ | $\mathrm{diag}(1.0, 0.1)$ (solution 09 p3) | `MEAS_COV_SHEET09` | Same |
| (b) new landmark | Mean from the reading, $\Sigma = H^{-1}Q_tH^{-\top}$, weight unchanged (solution 09 p3) | Same | Same |
| (b) weight | $\mathcal{N}(\delta; 0, H S H^\top + Q_t)$, a product over the readings, then normalized (solution 09 p3-4) | Same, as a sum of logarithms | Same |
| (b) answer | Weight as in the particle filter, plus the landmark EKF update (solution 09 p4) | Same, plus $Q$ instead of $Q_t$ | Same |
| (c) SUS | Start pointer in $[0, 1/N)$ (solution 09 p5) | $(0, 1/N]$, as deck 09 p25 | Course pitfall (c) |
| (c) answer | The particle filter resamples the same way (solution 09 p6) | Same draw; plus the $O(NM)$ copy and path degeneracy | Ours adds two points |
| Whole filter on the course data | No numbers | Landmark RMSE 0.275 ± 0.150 m (20 seeds) | Deep lesson: 0.295 ± 0.230 m |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `sample_motion_model(poses, u, alpha, rng)` | (a) | New poses (N, 3) |
| `init_landmark(poses, z, meas_cov)` | (b) | `(mu (N, 2), sigma (N, 2, 2))` |
| `update_landmark(poses, mu, sigma, z, meas_cov)` | (b) | `(mu, sigma, log weight factor (N,))` |
| `eval_sensor_model(particles, ids, z, meas_cov=MEAS_COV_SHEET09)` | (b) | Nothing; changes `particles` in place |
| `stochastic_universal_sampling(weights, rng)` | (c) | Parent indices (N,) |
| `resample_particles(particles, rng)` | (c) | A new `helpers.Particles` |

| Name in `helpers.py` | Purpose |
|---|---|
| `Particles`, `new_particles(n_particles, n_landmarks, pose)` | The particle set: poses, landmark means and covariances, `seen`, log weights |
| `normalized_weights(logw)`, `effective_sample_size(logw)` | Weights that sum to 1; $n_{eff} = 1/\sum w^2$ |
| `run_fastslam(m, steps, n_landmarks, n_particles, alpha, meas_cov, seed)` | The filter loop with the task functions of module `m` |
| `estimate(particles)` | Weighted pose; landmark means and mixture covariances |
| `load_course_data()`, `simulate(seed, n_landmarks, alpha_scale)` | Course data (private); simulated runs with true poses |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 09` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 09 update_landmark` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py` | Writes the figure and `results.json` of our solution (about 1 minute). |
| `pixi run --frozen -e pora python -m pytest -q fundamentals/landmark_slam` | The 37 tests of the deep lesson. |

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 09` | `DONE`: 14 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 09` | `OPEN`: 14 open, 0 failed |
| Figures | `pixi run --frozen -e pora python mobile_robotics/sheet09_fastslam/run.py` | 1 PNG file and `results.json`. 66 s on an interactive node, 44 s in the Slurm job. |
| Slurm | `tools/submit.sh --export=ALL,SHEETS="07 08 09" slurms/mobile_robotics.sh` | Job 26025295 on a CPU node: `DONE` 14 passed, `run.py` status 0. The JSON values equal the interactive run to a relative $6 \times 10^{-14}$. |
| Writing style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet09_fastslam/README.md` | 0 `long` findings |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

| Not tested | Reason |
|---|---|
| The course framework `fastslam.py` | Python 2 (`print` statements at lines 181 and 184) and untrusted. This lesson is a new program. |
| True poses of the course data | They do not exist. Part 2 of `run.py` scores the landmarks against `world.dat`. |
| Unknown correspondences, EKF-SLAM, the landmark tree | Not on the sheet. The deep lesson covers the first two (Stages 5 and 8). Nobody built the tree. |
