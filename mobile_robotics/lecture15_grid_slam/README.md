# Lecture 15: grid-based SLAM with Rao-Blackwellized particle filters

## Overview

A robot without landmarks can still map and localize at the same time. Each particle keeps one guess of the whole path and one grid map built along that path.
With a known path, the map is easy: sheet 08 maps with known poses. So the particle filter only has to guess the path (deck p5-8).
This lesson builds that filter. Then it adds the lecture's three improvements: a scan matcher, a better proposal and fewer resampling steps.

```math
p(x_{1:t}, m \mid z_{1:t}, u_{0:t-1}) \;=\; \underbrace{p(x_{1:t} \mid z_{1:t}, u_{0:t-1})}_{\text{path: particle filter}} \;\cdot\; \underbrace{p(m \mid x_{1:t}, z_{1:t})}_{\text{map: mapping with known poses}}
```

The deck calls this factorization Rao-Blackwellization and credits it to Murphy, 1999 (p6).

| Item | Value |
|---|---|
| Sheet | None. The course has no exercise sheet for lecture 15. We wrote the 5 tasks from the deck. |
| Lecture | `15-slam-gridrbpf.pdf` (45 pages) in the private copy `third_party/_web/freiburg_ss23/files/slides/`. Grid SLAM p5-9, scan matching p11-22, improved proposal p24-30. Selective resampling p32-36, real data p37-43. |
| Official solution | None. We compare with the paper behind the deck: Grisetti, Stachniss, Burgard, IEEE Transactions on Robotics 23(1), 2007 ([authors' PDF](https://www.ipb.uni-bonn.de/wp-content/papercite-data/pdf/grisetti07tro.pdf)). Deck p45 cites its ICRA 2005 version. |
| Your file | [`exercise.py`](exercise.py): 8 functions in 5 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): two worlds, the simulator, the particle set, the filter loop, the proposal points, metrics, plots |
| Reused code | Sheet 08 grid maps ([`sheet08_mapping/`](../sheet08_mapping/README.md)), sheet 10 `scan_match` ([`sheet10_icp/`](../sheet10_icp/README.md)), sheet 06 motion sampler, sheet 09 resampling, `fundamentals/mcl/motion.py`, `fundamentals/landmark_slam/metrics.py` |
| Deeper lesson | None. Related: [`fundamentals/mcl/`](../../fundamentals/mcl/README.md) Stage 5 (the $`n_{eff}`$ rule for localization) and [`fundamentals/landmark_slam/`](../../fundamentals/landmark_slam/README.md) Stage 6 (path degeneracy). |
| Time | About 4 hours |
| After this lesson | You can write a grid RBPF. You can explain why the improved proposal needs fewer particles, and when the lecture's shortcut fails. |

One step of one particle:

```mermaid
flowchart TD
    P["particle i at t-1: pose x, map m, log weight"] --> G["guess = x (+) u (odometry)"]
    G --> S{"Task 3: scan matcher in map m"}
    S -->|fails| M["Task 2: draw x_t from the motion model; weight += log p(z | x_t, m)"]
    S -->|"x*"| K["Task 4: K points around the maximum; Gaussian N(mu, Sigma); draw x_t; weight += log(eta dV)"]
    L["Task 1: p(z | x, m) in the particle's own map"] -.-> M
    L -.-> K
    M --> U["map m += scan at x_t (sheet 08)"]
    K --> U
    U --> R{"Task 5: n_eff < N/2?"}
    R -->|yes| C["resample: copy poses and maps"]
    R -->|no| N["next step"]
    C --> N
```

| Term | Meaning in this lesson |
|---|---|
| Particle | One guess of the whole path and the grid map built along it (deck p8) |
| Map | The log odds of each 0.1 m cell (sheet 08) |
| Proposal | The distribution from which a particle draws its next pose |
| Motion proposal | The odometry motion model $`p(x_t \mid x_{t-1}, u)`$ (deck p5-9) |
| Improved proposal | $`p(x_t \mid x_{t-1}, m, z_t, u) \propto p(z_t \mid x_t, m)\, p(x_t \mid x_{t-1}, u)`$ (deck p25) |
| Weight | The importance weight $`w_t^{(i)}`$ of particle $`i`$; the code keeps $`\log w`$ |
| $`n_{eff}`$ | The number of effective particles, $`1/\sum_i (\tilde w^{(i)})^2`$ (deck p34) |
| Scan matcher | It finds the pose where the scan fits the map best (deck p12); here ICP of sheet 10 |
| Loop closure | The robot sees the start area again and can correct its drift |
| Hypothesis | A line of descent; resampling removes lines (deck p33) |
| ATE | Position RMSE of the path of the best particle; the filter knows the start pose |
| Max error | The largest position error along that path |

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Background | Sheet 06 (particle filter), sheet 08 (grid maps), sheet 10 (ICP) |
| PoRA code | The helpers import `ch14/slam_utils.py` of PoRA. Get it with `git submodule update --init --depth 1 third_party/pora-exercises`. |
| Private course copy | Optional. No test reads it. The README cites the deck by page. |
| Data | None. Two simulated worlds with ground truth; [`helpers.py`](helpers.py) builds them. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 15
pixi run --frozen -e pora python mobile_robotics/lecture15_grid_slam/run.py --target exercise --quick --workers 8
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 23 open tests.
The second command runs your filter on 3 seeds and writes into `figures/quick/` (not in git).
The full study has 620 filter runs. On a Slurm cluster: `tools/submit.sh --export=ALL,SHEETS="15" slurms/mobile_robotics.sh`.
On one machine with many cores: `pixi run --frozen -e pora python mobile_robotics/lecture15_grid_slam/run.py --workers 32`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26033783, 2026-11-30, 20 seeds), or from the test that the text names.

The simulated robot drives a ring of 4 m corridors around a block (`loop_world`). It makes 220 steps of 0.3 m and ends in its first corridor.
Three corridors have door niches and wall columns. The top corridor has smooth walls: for about 10 m the scan cannot tell the position along it.
The laser has 120 beams over 360 degrees and a range of 3.5 m, as in sheet 08. The odometry noise follows deck 06 p13 with $`\alpha = (0.05, 0.05, 0.1, 0.02)`$.
So one straight step has a heading error of 0.021 rad and a distance error of 0.03 m (standard deviations).

### Task 1: the weight of a particle is the likelihood of the scan in its own map

Each particle survives in proportion to how well the scan fits its own map (deck p8).
We use the beam endpoint model, as the paper does (PDF p5). Put the end point of each beam into the map. Measure its distance $`d_k`$ to the closest occupied cell.

```math
\log p(z_t \mid x_t, m) \;=\; \sum_{k:\; r_k < r_{\max}} \log\!\Bigl( z_{hit}\, \mathcal N(d_k;\, 0, \sigma_{hit}^2) \;+\; \frac{z_{rand}}{r_{\max}} \Bigr),
\qquad \sigma_{hit} = 0.1\ \text{m},\; z_{hit} = 0.9,\; z_{rand} = 0.1
```

The distance field comes from a Euclidean distance transform. The end point reads it by bilinear interpolation between the four closest cell centers. So the likelihood changes smoothly with the pose.

**Analogy.** Each particle throws the end points of the scan onto its own map, like darts. Darts that land on walls score; darts in open space score little.

**Do.** Fill in `distance_field` and `scan_log_likelihood`. Make the second one work for many poses at once: Task 4 calls it for 343 poses. Traps: the distance transform measures the distance to the closest `False` entry, so pass the free cells as `True`. The center of cell `(row, col)` has the fractional index `(row, col)`, so a world point needs `- 0.5`.

**Observe.** In the true map, the true pose wins against six shifted poses in 71 of 74 steps. Each shift is 10 cm or 0.05 rad.
`test_task1_likelihood_equals_our_second_implementation` compares with a loop over the beams to $`10^{-10}`$.
`test_task1_per_beam_term_equals_the_likelihood_field_of_the_mcl_lesson` compares the per-beam term with `LikelihoodFieldModel` of [`fundamentals/mcl/`](../../fundamentals/mcl/README.md).

**Teach back.** Why does each particle compute the likelihood in its own map, not in one shared map?

**Gap check.** Reread deck p8 and the likelihood field of deck 07 (sensor models). Then compute $`p`$ for one beam that ends 0.1 m from a wall.

### Task 2: the RBPF with the motion proposal

The plain filter draws each new pose from the motion model and weighs it with Task 1. Then it maps with the known pose (deck p5-9).
When the proposal is the motion model, the weight update is the observation likelihood alone:

```math
x_t^{(i)} \sim p(x_t \mid x_{t-1}^{(i)}, u_t), \qquad w_t^{(i)} = w_{t-1}^{(i)}\; p\bigl(z_t \mid x_t^{(i)}, m_{t-1}^{(i)}\bigr), \qquad m_t^{(i)} = \text{integrate}\bigl(m_{t-1}^{(i)}, x_t^{(i)}, z_t\bigr)
```

The derivation in our words. The chain rule splits the posterior into the path term and the map term of deck p6.
The map term does not need the odometry: given the poses, the readings alone decide the map. The path term grows by the motion model times the likelihood of the new reading under the particle's map.
`test_derivation_rao_blackwellization_by_enumeration` checks all three statements on a world of 5 cells (32 maps, 16 paths) by listing every case.

**Analogy.** Hikers in fog, each with a private sketch map. Each one takes a step with its own slip, then compares the view with the sketch. The sketch gets the new view only after the comparison.

**Do.** Fill in `motion_proposal_step`. Use `helpers.pf.sample_motion_model` (sheet 06) and `mapping.integrate_scan` (sheet 08) in the local window of each particle.
Trap 1: weigh first, then map. A map that already holds the scan agrees with it at any pose.
Trap 2: weigh only with the beams shorter than `match_range` (3.0 m). A beam near the end of the 3.5 m range sees a wall piece that no particle has mapped yet.
A particle that lags behind puts that end point onto a wall it already mapped and wins. In the smooth corridor nothing else fixes the position along the walls, so this bias adds up.

**Observe.** The frontier bias, 20 seeds, median ATE:

| Filter | Beams that weigh: shorter than 3.0 m | Beams that weigh: all hits |
|---|---|---|
| Motion proposal, $`N=30`$, loop | 0.160 m; 16 of 20 runs succeed | 0.503 m; 0 of 20 runs succeed |
| Improved proposal, $`N=15`$, loop | 0.193 m; 16 of 20 runs succeed | 0.821 m; 0 of 20 runs succeed |
| Improved proposal, $`N=15`$, corridor | 0.246 m; 9 of 20 runs succeed | 1.684 m; 0 of 20 runs succeed |

`test_task2_weigh_in_the_old_map_then_map_with_known_poses` checks the order. Each gain equals the likelihood in the map before the step. Each new map equals sheet 08 `integrate_scan` on the whole grid.
`test_task2_samples_have_the_motion_model_spread` checks the three spreads of 1000 new poses against deck 06 p13 within 12 %.

**Teach back.** Your filter weighs after it maps. What happens to the weights, and why?

**Gap check.** Reread deck p8-9 and p21. Then write the weight of a particle for the motion proposal from the general importance weight.

### Task 3: scan matching in the map of a particle

The scan matcher finds the pose where the scan fits the map best, near a guess (deck p12):

```math
\hat x_t = \operatorname*{argmax}_{x_t} \Bigl\{ p(z_t \mid x_t, \hat m_{t-1}) \cdot p(x_t \mid u_{t-1}, \hat x_{t-1}) \Bigr\}
```

Our matcher is the point-to-line ICP of sheet 10. The reference points are the centers of the occupied cells near the guess. It starts at the odometry guess, so the second factor enters only through the start.
It reports a failure in three cases. It has fewer than 20 points. Its RMSE is above 0.1 m. It jumps more than 0.5 m or 0.3 rad from the guess. The paper then falls back on the motion model (Algorithm 1, PDF p6).

**Analogy.** Lay a transparent sheet with the new scan over the map. Slide and turn it until the dots lie on the walls.

**Do.** Fill in `scan_match_pose`. Return the guess and `False` on a failure. Trap: the result of `scan_match` is the robot pose itself, because the reference points are in world coordinates.

**Observe.** The basin in the true map of the loop world, 40 random steps for each start offset:

| Start offset | Matches accepted | Within 3 cm and 10 mrad | Median position error |
|---|---|---|---|
| 0.1 m, 0.05 rad | 34 of 40 | 20 of 40 | 0.027 m |
| 0.2 m, 0.1 rad | 36 of 40 | 17 of 40 | 0.047 m |
| 0.3 m, 0.15 rad | 28 of 40 | 16 of 40 | 0.125 m |
| 0.5 m, 0.2 rad | 23 of 40 | 6 of 40 | 0.351 m |

Even from a start 0.1 m away, only 20 of 40 matches end within 3 cm and 10 mrad. ICP slides along the walls. So Task 4 does not trust $`x^*`$ itself. It searches the maximum of its own target, starting at $`x^*`$.

**Teach back.** Deck p12 multiplies the likelihood by the motion model. Where does our filter use that second factor?

**Gap check.** Reread deck p12-15 and the ICP stages of sheet 10.

### Task 4: the improved proposal and its weight

The best proposal draws the new pose from the motion model AND the scan (deck p25):

```math
p(x_t \mid x_{t-1}^{(i)}, m^{(i)}, z_t, u_t) \;=\; \frac{p(z_t \mid x_t, m^{(i)})\; p(x_t \mid x_{t-1}^{(i)}, u_t)}{\int p(z_t \mid x', m^{(i)})\; p(x' \mid x_{t-1}^{(i)}, u_t)\, dx'}
```

The deck approximates it by a Gaussian from $`K`$ points $`x_j`$ around the maximum (p27-28). The same points give the weight (p29):

```math
\eta^{(i)} = \sum_{j=1}^{K} \tau(x_j), \qquad
\mu^{(i)} = \frac{1}{\eta^{(i)}} \sum_{j=1}^{K} x_j\, \tau(x_j), \qquad
\Sigma^{(i)} = \frac{1}{\eta^{(i)}} \sum_{j=1}^{K} (x_j - \mu^{(i)})(x_j - \mu^{(i)})^\top \tau(x_j), \qquad
w_t^{(i)} = w_{t-1}^{(i)}\, \eta^{(i)}\, \Delta V
```

Here $`\tau(x) = p(z_t \mid x, m^{(i)})\, p(x \mid x_{t-1}^{(i)}, u)`$ is the target of the paper (eq. 15-17, PDF p4). The deck sets the motion factor to one constant $`c`$ (p26).
$`\eta\,\Delta V`$ with the cell volume $`\Delta V`$ of the points is a Riemann sum of the integral in the denominator. That integral is the weight of deck p29.

Where to put the $`K`$ points is ours: neither the deck nor the paper fixes it. `helpers.proposal_points` searches the maximum with a coarse box and measures the curvature with a 27-point stencil. Then it puts $`7^3=343`$ points on the principal axes, one standard deviation apart.
A fixed box with 1 cm steps does not fit this target. In the corridor with columns its standard deviation is 3 mm across the corridor and 23 mm along it.

**Analogy.** The motion proposal shoots in the dark and keeps the lucky shots. The improved proposal first looks where the target is, then shoots only there.

**Do.** Fill in `gaussian_from_samples` and `improved_proposal_step`. Build the target as a function of points and give it to `helpers.proposal_points`.
Trap 1: compute the distance field of the map before the scan enters it, as in Task 2. Trap 2: the weight needs $`\log\Delta V`$, else the failure branch and the Gaussian branch do not compare.

**Observe.** The proposal at three places of the loop world, true map, standard deviations (x m, y m, heading rad):

| Place | Motion model | Improved, paper form | Improved, deck form | Mean error: paper, deck | $`\log(\eta\,\Delta V)`$ against Monte Carlo |
|---|---|---|---|---|---|
| corridor with columns (step 25) | (0.0289, 0.0042, 0.0214) | (0.0233, 0.0031, 0.0070) | (0.0396, 0.0114, 0.0074) | 0.016 m, 0.005 m | 88.97 against 88.98 |
| smooth corridor (step 140) | (0.0332, 0.0057, 0.0239) | (0.0313, 0.0031, 0.0072) | (0.0423, 0.0114, 0.0073) | 0.025 m, 0.322 m | 83.41 against 83.45 |
| corner (step 76) | (0.0059, 0.0336, 0.0241) | (0.0036, 0.0227, 0.0080) | (0.0130, 0.0349, 0.0095) | 0.005 m, 0.037 m | 51.40 against 51.46 |

The Monte Carlo column averages $`p(z \mid x_s, m)`$ over 40,000 draws $`x_s`$ of the motion model. That is an independent estimate of the same integral.
`test_task4_weight_approximates_the_marginal_likelihood` repeats this check in the room of sheet 08 (tolerance 0.15).
`test_task4_improved_samples_are_closer_than_motion_samples` draws 30 new poses with both proposals. Over 20 seeds, their RMS distance to the truth is 0.0127 m (improved) against 0.0233 m (motion). In heading it is 0.0091 rad against 0.0165 rad.

![The new poses of each proposal at three places](figures/l15_proposal.png)

In the corridor with columns and at the corner, the paper form keeps the new poses near the true pose. Most lie within 5 cm. The motion model spreads them up to 10 cm along the direction of travel.
In the smooth corridor the robot drives toward $`-x`$. There the deck form's poses lie about 32 cm behind the true pose (mean error 0.322 m). The paper form's poses stay within about 10 cm.

**Teach back.** In the smooth corridor the scan says nothing about the position along the walls. What decides the position of the new pose there, for the paper form and for the deck form?

**Gap check.** Reread deck p25-30. Then compare deck p28 with eq. 15-17 of the paper (PDF p4).

**Course pitfall.** Deck p26-28 replace the motion model on the region $`L = \{x \mid p(z \mid x, m) > \epsilon\}`$ by one constant. So $`\mu`$ and $`\Sigma`$ come from the scan alone.
The paper of 2007 keeps the motion model in $`\mu`$, $`\Sigma`$ and $`\eta`$ (eq. 15-17, PDF p4). It says that its earlier version used the constant (PDF p3).
It reports the reason in Sec. VI-D (PDF p9). With a 4 m laser in a corridor, the old version mapped correctly in 50 % of the runs. The new version did so in 100 %.
Our corridor study shows the same effect, see "The whole filter" below. The deck form also ignores the odometry in the weight. In `test_task4_deck_form_ignores_the_odometry_and_the_paper_form_does_not`, one particle contradicts its odometry by 8 cm. The deck form gives both particles the same weight (a difference of 1.5e-6). The paper form takes 17.7 nats from that particle.

**Course pitfall.** The index of the odometry changes inside the deck. P6 and p12 write $`u_{0:t-1}`$ and $`p(x_t \mid u_{t-1}, \hat x_{t-1})`$; p25-29 write $`p(x_t \mid x_{t-1}, u_t)`$.
The paper uses $`u_{t-1}`$ throughout (eq. 9, PDF p3). Both mean the odometry between the last pose and the new one.

### Task 5: selective resampling

Resampling copies good particles and drops bad ones. Each drop also ends a line of descent, so the filter forgets alternatives (deck p32-33).
The deck resamples only when the number of effective particles falls below $`N/2`$ (p34-35; the paper too, PDF p5):

```math
n_{eff} = \frac{1}{\sum_{i=1}^{N} \bigl(\tilde w^{(i)}\bigr)^2}, \qquad \tilde w^{(i)} = \frac{w^{(i)}}{\sum_j w^{(j)}}, \qquad \text{resample if } n_{eff} < N/2
```

$`n_{eff}`$ is $`N`$ for equal weights and 1 when one particle has all the weight.

**Analogy.** A tournament with an elimination after every game loses good players to bad luck. A tournament that eliminates only after clear defeats keeps them.

**Do.** Fill in `effective_sample_size` and `resample_if_needed`. Use the stochastic universal sampling of sheet 09.
Traps: subtract the largest log weight before `exp`. Copy the maps of the parents. Set all log weights to 0 after a resampling.

**Observe.** The depletion experiment of `run.py` has 30 particles, each its own hypothesis. Each step adds noise to the log weights, so the weights carry no information. 200 trials, 40 steps:

| Noise of the log weights per step | Hypotheses left, resampling at every step | Hypotheses left, $`n_{eff} < N/2`$ | Resampling steps with the rule | Share lost at the first resampling: every step, rule |
|---|---|---|---|---|
| 0.1 | 12.44 | 29.68 | 0.0 of 40 | 3.8 %, 30.0 % |
| 0.25 | 7.26 | 13.49 | 2.3 of 40 | 9.7 %, 36.2 % |
| 0.5 | 4.09 | 4.46 | 9.0 of 40 | 19.5 %, 38.4 % |

With little noise the rule keeps more hypotheses. With much noise it resamples often anyway, and each resampling then drops more.
Deck p32: with a loss of 25 % per frame, the filter remembers only 4 steps in the worst case. With resampling at every step, none of our 600 trials fell to one hypothesis within 40 steps.
In the SLAM runs the filter remembered more. At the loop closure, all particles share one ancestor some steps back (median of 20 runs):

| Filter | Steps back to one common ancestor |
|---|---|
| Improved proposal, $`n_{eff}`$ rule, $`N=15`$ | 12.0 |
| Improved proposal, resampling at every step, $`N=15`$ | 16.5 |
| Motion proposal, $`N=30`$ | 7.0 |

In our runs the rule does not lengthen this memory. The weights of the SLAM runs vary a lot from step to step (figure below).

![n_eff of three filters on one run, and the depletion experiment](figures/l15_neff.png)

Left, run seed 0: with the motion proposal ($`N=30`$) the median of $`n_{eff}/N`$ over the steps is 0.31. With the improved proposal ($`N=15`$, resampling at every step) it is 0.77. The weights of one step differ less (deck p24-26).
With the rule, the weights add up between resampling steps. The median falls to 0.59, and the filter resamples on 71 of 220 steps.
Right: the depletion experiment at noise 0.25. The rule keeps all 30 hypotheses for the first 5 steps. Then it loses them more slowly than resampling at every step.

**Teach back.** Why do weights without information still remove hypotheses? Why does the $`n_{eff}`$ rule help less when the noise is large?

**Gap check.** Reread deck p32-36. Then compare with Stage 5 of [`fundamentals/mcl/`](../../fundamentals/mcl/README.md).

### The whole filter: the loop study and the corridor study

`run.py` runs every filter on the same 20 simulated runs of each world (paired). A run succeeds when the path of the best particle never leaves the true path by more than 0.5 m.

Loop world, base odometry noise. The filters `motion` and `improved` resample at every step. The `_neff` filters resample when $`n_{eff} < N/2`$. `improved_deck` is the deck form with that rule.

| Filter | N | Loop closed (95 % interval) | ATE m, median (10-90 %) | Max error m, median | Map precision, median | Resampling steps, median | ms per step |
|---|---|---|---|---|---|---|---|
| `odometry` | 1 | 0 of 20 (0.00-0.16) | 2.777 (1.525-4.653) | 4.71 | 0.24 | 0 of 220 | 0.5 |
| `motion` | 10 | 4 of 20 (0.08-0.42) | 0.441 (0.178-1.002) | 0.78 | 0.49 | 220 of 220 | 8.4 |
| `motion` | 30 | 16 of 20 (0.58-0.92) | 0.160 (0.118-0.234) | 0.36 | 0.83 | 220 of 220 | 24.9 |
| `motion` | 100 | 13 of 20 (0.43-0.82) | 0.183 (0.106-0.438) | 0.38 | 0.80 | 220 of 220 | 85.5 |
| `motion` | 300 | 14 of 20 (0.48-0.85) | 0.197 (0.100-0.288) | 0.42 | 0.85 | 220 of 220 | 252.8 |
| `motion_neff` | 30 | 13 of 20 (0.43-0.82) | 0.214 (0.143-0.474) | 0.42 | 0.76 | 206 of 220 | 24.8 |
| `motion_neff` | 100 | 12 of 20 (0.39-0.78) | 0.215 (0.132-0.317) | 0.43 | 0.83 | 215 of 220 | 85.5 |
| `improved` | 5 | 13 of 20 (0.43-0.82) | 0.192 (0.137-0.374) | 0.44 | 0.79 | 220 of 220 | 25.0 |
| `improved` | 15 | 13 of 20 (0.43-0.82) | 0.169 (0.103-0.364) | 0.33 | 0.84 | 220 of 220 | 74.1 |
| `improved` | 30 | 15 of 20 (0.53-0.89) | 0.167 (0.097-0.371) | 0.36 | 0.87 | 220 of 220 | 148.7 |
| `improved_neff` | 1 | 2 of 20 (0.03-0.30) | 0.602 (0.246-1.055) | 1.15 | 0.44 | 0 of 220 | 5.2 |
| `improved_neff` | 5 | 13 of 20 (0.43-0.82) | 0.210 (0.110-0.316) | 0.43 | 0.82 | 50 of 220 | 25.1 |
| `improved_neff` | 15 | 16 of 20 (0.58-0.92) | 0.193 (0.128-0.316) | 0.43 | 0.84 | 75 of 220 | 74.6 |
| `improved_neff` | 30 | 15 of 20 (0.53-0.89) | 0.183 (0.123-0.358) | 0.42 | 0.85 | 84 of 220 | 149.0 |
| `improved_deck` | 15 | 0 of 20 (0.00-0.16) | 2.582 (2.123-3.524) | 4.64 | 0.69 | 75 of 220 | 71.8 |

Loop world, odometry noise times 2 (each $`\alpha`$ doubled):

| Filter | N | Loop closed (95 % interval) | ATE m, median (10-90 %) | Max error m, median | Map precision, median | Resampling steps, median | ms per step |
|---|---|---|---|---|---|---|---|
| `odometry` | 1 | 0 of 20 (0.00-0.16) | 5.509 (3.100-9.161) | 9.16 | 0.19 | 0 of 220 | 0.5 |
| `motion` | 30 | 1 of 20 (0.01-0.24) | 0.610 (0.303-1.030) | 1.18 | 0.43 | 220 of 220 | 25.2 |
| `motion` | 100 | 0 of 20 (0.00-0.16) | 0.539 (0.356-0.809) | 1.12 | 0.64 | 220 of 220 | 86.3 |
| `motion` | 300 | 0 of 20 (0.00-0.16) | 0.620 (0.371-0.846) | 1.15 | 0.65 | 220 of 220 | 254.6 |
| `improved_neff` | 1 | 2 of 20 (0.03-0.30) | 0.642 (0.258-1.305) | 1.31 | 0.49 | 0 of 220 | 5.4 |
| `improved_neff` | 5 | 1 of 20 (0.01-0.24) | 0.450 (0.301-0.771) | 0.99 | 0.70 | 56 of 220 | 26.2 |
| `improved_neff` | 15 | 2 of 20 (0.03-0.30) | 0.428 (0.285-0.823) | 0.85 | 0.69 | 82 of 220 | 78.0 |
| `improved_neff` | 30 | 4 of 20 (0.08-0.42) | 0.607 (0.214-0.939) | 1.17 | 0.67 | 94 of 220 | 156.9 |

Corridor world (30 m, smooth walls in the middle 16 m, out and back):

| Filter | N | Loop closed (95 % interval) | ATE m, median (10-90 %) | Max error m, median | Map precision, median | Resampling steps, median | ms per step |
|---|---|---|---|---|---|---|---|
| `odometry` | 1 | 0 of 20 (0.00-0.16) | 2.358 (1.399-3.998) | 5.69 | 0.32 | 0 of 181 | 0.3 |
| `improved_neff` | 1 | 4 of 20 (0.08-0.42) | 0.359 (0.129-0.970) | 0.74 | 0.86 | 0 of 181 | 6.3 |
| `improved_neff` | 15 | 9 of 20 (0.26-0.66) | 0.246 (0.112-0.487) | 0.57 | 0.94 | 54 of 181 | 86.2 |
| `improved_deck` | 1 | 0 of 20 (0.00-0.16) | 0.953 (0.463-1.616) | 1.94 | 0.91 | 0 of 181 | 6.1 |
| `improved_deck` | 15 | 0 of 20 (0.00-0.16) | 3.372 (2.304-4.277) | 5.04 | 0.89 | 46 of 181 | 92.3 |

![Success rate, ATE and map precision against the number of particles](figures/l15_study.png)

![Maps of the best particle on one run](figures/l15_maps.png)

![The corridor: paper form against deck form](figures/l15_corridor.png)

| Observation | Numbers (loop world unless named) |
|---|---|
| Odometry alone breaks the map | Median ATE 2.777 m, map precision 0.24; with doubled noise 5.509 m |
| The improved proposal needs fewer particles | 5 particles close the loop in 13 of 20 runs. The motion proposal needs 30 for 16 of 20; 10 give 4 of 20. |
| Per step, an improved particle costs about 6 motion particles | 5 improved particles take 25.0 ms per step, 30 motion particles 24.9 ms. Both close 13 and 16 of 20 loops. |
| More particles do not push the success above about 80 % | All particles share the drift of the smooth corridor. Before the loop closes, at most 1.65 hypotheses of its end survive (mean). |
| With doubled odometry noise both proposals fail mostly | Motion: 0 of 20 with 300 particles, median ATE 0.620 m. Improved, $`n_{eff}`$ rule: 2 of 20 with 15 particles, 0.428 m. |
| The $`n_{eff}`$ rule resamples less | 75 of 220 steps (median, $`N=15`$) instead of 220; success 16 of 20 against 13 of 20, the intervals overlap |
| The deck form fails where the scan has no position information | Loop: 0 of 20, median ATE 2.582 m. Corridor: 0 of 20 with 15 particles (3.372 m), 0 of 20 with 1 particle (0.953 m) |
| In the corridor, more particles make the deck form worse | Median ATE 0.953 m with 1 particle, 3.372 m with 15. The paper form improves: 0.359 m and 0.246 m. |
| The deck form's corridor map is too short | Run seed 0, 15 particles: its path turns at about x = 23 m instead of 28.5 m (corridor figure) |

**Teach back.** With the base odometry, the motion proposal works with few particles in our world. Name the condition of deck p26 that our world does not meet, and the change that makes it fail.

**Gap check.** Reread deck p21 and p37-44. Then read Sec. VI-B to VI-D of the paper (PDF p7-9).

## Our numbers against the official solution

Lecture 15 has no sheet and no official solution. The deck shows real runs without numbers that we can repeat. We compare with the statements of the deck and the paper.

| Statement | Source | Ours |
|---|---|---|
| Without scan matching, FastSLAM needs 500 to 2000 particles and often fails | Deck p21 | Base noise: the motion proposal succeeds in 16 of 20 runs with 30 particles. Doubled noise: 0 of 20 with 300 particles. Here the condition of deck p26 holds only in part. The scan narrows the heading 3-fold, the position along a corridor hardly (Task 4 table). |
| The improved proposal needs about one order of magnitude fewer particles | Deck p44; paper Table II (PDF p8): 8 against 40 on the Intel data | 5 against 30 particles for a similar success (13 and 16 of 20). At the same time per step (25 ms) they close 13 and 16 of 20 loops. |
| Without the motion model in the proposal, 50 % correct maps; with it, 100 % | Paper Sec. VI-D (PDF p9), corridor, 4 m laser | Corridor, 15 particles: 0 of 20 against 9 of 20; median ATE 3.372 m against 0.246 m |
| Resample only when $`n_{eff} < N/2`$; then resampling is rare | Deck p35; paper PDF p5 | 75 of 220 steps (median, 15 particles). The paper (PDF p9) reports a nearly constant $`n_{eff}`$ in known areas; ours falls below $`N/2`$ about every third step. |
| Adaptive resampling helps with nested loops (curves MIT and MIT-2) | Paper Fig. 7 (PDF p8) | One loop: 16 of 20 against 13 of 20, intervals overlap. The depletion experiment shows the effect for small weight noise. |
| 25 % loss per frame gives a memory of only 4 steps in the worst case | Deck p32 | 19.5 % loss at the first resampling (noise 0.5): after 40 steps 4.09 hypotheses survive. With resampling at every step no trial fell to one. |
| Intel Research Lab: 15 particles, four times faster than real time | Deck p37 | Not comparable: no real data. Ours: 74.6 ms per step with 15 particles, one CPU core. |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `distance_field(logodds, resolution, threshold=0.0, cap=1.0)` | 1 | Distance (m) of each cell center to the closest occupied cell, at most `cap` |
| `scan_log_likelihood(dist, geometry, poses, ranges, angles, max_range=3.5, ...)` | 1 | $`\log p(z \mid x, m)`$ for each pose, shape `(P,)` |
| `motion_proposal_step(particles, u, ranges, angles, rng, alpha, max_range, match_range)` | 2 | The log weight gains `(N,)`; changes `particles` in place |
| `scan_match_pose(logodds, geometry, ranges, angles, guess, max_range=3.0)` | 3 | `(pose, ok)` |
| `gaussian_from_samples(points, log_target)` | 4 | `(mu, cov, log_eta)` |
| `improved_proposal_step(particles, u, ranges, angles, rng, alpha, use_motion=True, ...)` | 4 | `ok (N,)`: the scan matcher worked; changes `particles` in place |
| `effective_sample_size(logw)` | 5 | $`n_{eff}`$ |
| `resample_if_needed(particles, rng, threshold=0.5)` | 5 | `(particle set, parent indices or None)` |

| Helper in `helpers.py` | Use |
|---|---|
| `loop_world()`, `corridor_world()`, `simulate_run(world, seed, alpha)` | The worlds and runs with ground truth (true poses, odometry, scans) |
| `ParticleSet`, `new_particle_set(...)` | Poses `(N, 3)`, maps `(N, rows, cols)`, log weights `(N,)` |
| `local_window(geometry, pose)` | The cells that one scan can reach, and their geometry |
| `log_pose_density(x_next, u, x_prev, alpha)` | $`\log p(x_t \mid x_{t-1}, u)`$ over the pose (from `fundamentals/mcl/motion.py`) |
| `proposal_points(log_target, center)` | The $`K=343`$ points around the maximum of a target, and $`\Delta V`$ |
| `run_rbpf(m, run, variant, n_particles, seed)` | The filter loop with your functions: path, map, $`n_{eff}`$, resampling, errors |
| `MATCH_RANGE`, `MAX_RANGE`, `ALPHA`, `SIGMA_HIT` | 3.0 m, 3.5 m, the odometry noise, 0.1 m |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 15` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 15 improved_proposal_step` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/lecture15_grid_slam/run.py --quick --workers 8` | A short study with 3 seeds into `figures/quick/`. |
| `tools/submit.sh --export=ALL,SHEETS="15" slurms/mobile_robotics.sh` | Tests and the full study on one Slurm CPU node with 32 workers. |

## Verification

| Check | Command | Result |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 15` | `DONE`: 29 passed, 0 failed (also in the Slurm job) |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 15` | `OPEN`: 6 passed, 23 open, 0 failed |
| Full study | `tools/submit.sh --export=ALL,SHEETS="15" slurms/mobile_robotics.sh` | Slurm job 26033783, 2026-11-30: 620 filter runs in about 5 minutes with 32 workers; 5 PNG files and `results.json` |
| Short study | `tools/submit.sh --export=ALL,SHEETS="15",QUICK=1 slurms/mobile_robotics.sh` | Slurm job 26033748: 30 runs in 23 s; writes `figures/quick/` |
| Writing | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/lecture15_grid_slam/README.md` | Exit status 0 |
| Public rules | `pixi run --frozen -e pora python tools/public_export.py check mobile_robotics/lecture15_grid_slam` | 0 findings |

| Not done | Reason |
|---|---|
| Real laser data (for example the Intel Research Lab log of deck p37) | Not in this lesson. The simulated worlds give ground truth for every number. A real log needs a fetch step and a license check; lecture 16 shows the pattern. |
| Map comparison by eye ("topologically correct", paper PDF p8) | We use the largest path error instead, with a 0.5 m limit. |
| Memory-sharing maps (DP-SLAM, deck p45) | Not in the deck's tasks. Each particle here copies its whole map. |
