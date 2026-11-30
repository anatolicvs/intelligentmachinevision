# Sheet 10: ICP scan matching

## Overview

A robot drives, and its odometry drifts. Its laser scanner is precise. Scan matching aligns two scans and so measures the true motion.
ICP (iterative closest point) works in a loop. It guesses the pairs of points, computes the best motion and repeats.
This sheet fills in the parts of the loop. The extension turns it into `scan_match`, a 2D scan matcher that the grid-SLAM lesson (lecture 15) will import.

| Item | Value |
|---|---|
| Sheet | `sheet10.pdf` p1 in the private copy `third_party/_web/freiburg_ss23/files/exercises/` |
| Lecture | `18-icp`: motivation p2-3, closed form p6-10, ICP loop p12-13, the four stages p15, variants p16-35 |
| Official solution | `files/exercises/solutions/10/sheet10sol.pdf` p1-5 and `ex10.zip` (private) |
| Framework | `extracted/icp_framework/code/` (private): an ICP loop without matching, and a point-set generator |
| Your file | [`exercise.py`](exercise.py): 6 functions to fill in |
| Our solution | [`solution.py`](solution.py); data, simulator and plots in [`helpers.py`](helpers.py) |
| Deeper lesson | 3D ICP on the Stanford bunny: [`pora_solutions/ch08/exercises/icp.ipynb`](../../pora_solutions/ch08/exercises/icp.ipynb), notes [`pora_solutions/_notes/ch08-icp.md`](../../pora_solutions/_notes/ch08-icp.md). This lesson does not repeat it. |
| Time | About 3 hours. Ex 1: 30 minutes. Ex 2 and Ex 3: 1 hour. Extension: 90 minutes. |
| After this sheet | You can pair points, solve the rigid motion with the SVD, guard against reflections and match 2D LiDAR scans. |
| Used by | [`lecture15_grid_slam/`](../lecture15_grid_slam/README.md): it imports `scan_match` from our `solution.py` |

```mermaid
flowchart LR
    S[1 Select points of the current scan] --> A[3 Pair each point with its closest reference point]
    A --> R[4 Reject pairs: distance or trimmed]
    R --> W[2 Weight the pairs]
    W --> M[Solve the motion: SVD or point-to-line]
    M --> P[Move the current scan]
    P --> E{Error still falls?}
    E -->|yes| A
    E -->|no| O[Output the pose]
```

The numbers 1 to 4 are the four stages of deck `18-icp` p15. Our `scan_match` gives all pairs the same weight.

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Earlier sheets | Sheet 01 (2D rotations and homogeneous transforms) |
| Private course copy | Optional. Two tests read it and skip without it. All other tests use our own data. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 10
pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py --quick --target exercise
```

The first command tests your `exercise.py`. At the start it reports `OPEN`: 10 tests pass (helpers, maths checks, private copy), 27 tests are open.
The second command writes your figures with the suffix `_exercise` into `figures/`. It stops at the first task that you did not fill in.
Our full study runs on a CPU node: `tools/submit.sh --export=ALL,SHEETS="10" slurms/mobile_robotics.sh`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.

### Ex 1: why ICP, and one choice for each stage

Odometry is noisy, so a map from raw odometry smears (deck p2-3). A laser scan is much more precise.
Scan matching aligns the new scan with an earlier scan or with the map (deck p3). The aligned pose corrects the odometry.
With known pairs, the motion has a closed form (deck p7-10). The pairs are unknown, so ICP guesses them and iterates (deck p11-13).
ICP converges only from a start that is close enough (deck p12). The four stages of deck p15 decide speed, robustness and the basin of convergence (deck p16).

Our answer, for a robot with a 2D LiDAR and grid-based or graph-based SLAM:

| Stage (deck p15) | Our choice | Reason | Our measurement (extension) |
|---|---|---|---|
| 1 Point subsets (p18-22) | All points; normal-space sampling in long corridors | A 2D scan has only a few hundred points. A corridor has few points that fix the motion along it. | Office: all points 866 of 1500 successes, uniform 60 points 815. Corridor: normal-space 25 of 60, uniform 9 of 60 at 0.5 m start error. |
| 2 Weighting (p24) | Equal weights after rejection | Trimming already removes the worst pairs. The range noise is the same for each beam in our simulation. | No variant: `scan_match` has no weights. |
| 3 Data association (p26-30) | Closest point (KD-tree), point-to-line error | Walls are lines. Points may slide along a wall without cost (p30). | Point-to-line, trimmed: 12.9 iterations on average. Point-to-point, trimmed: 33.8. |
| 4 Rejection (p32-34) | Trimmed: keep the best 80 % of the pairs | Two scans overlap only in part. A fixed distance threshold also rejects good pairs after a bad start. | Overlap 0.69 to 0.99 of the points. Point-to-line: 866 successes with trimming, 561 with a 0.5 m threshold, 304 without rejection. |

The official solution makes other choices: graph-based SLAM with a 3D scanner (solution 10 p1-2).
It picks feature-based sampling, weights by distance or landmark type, closest compatible points and rejection of whole regions.
It also names TEASER++ and MAC as robust registration methods (solution 10 p2).

**Analogy.** Two transparent sheets with drawings of the same room. You slide and turn the top sheet until the walls cover each other.

**Do.** No code. Write your own four choices before you read ours. Name a sensor and a SLAM method, as the sheet asks.

**Observe.** The last column of the table. The extension below explains each number.

**Teach back.** Why does a fixed distance threshold fail for a loop closure, and what does trimmed rejection assume instead?

**Gap check.** Reread deck `18-icp` p32-34 and solution 10 p2 (the paragraph on rejection).

**Course pitfall.** `sheet10.pdf` p1 shows the four stages "on slide 12". In the SS23 deck they are on p15; p12 shows the ICP loop.

### Ex 2: closest-point matching as a re-ordering

With unknown pairs, ICP must guess the partner of each point. The sheet asks for a re-ordering of P (`sheet10.pdf` p1).
Column $j$ of the result is the partner of $x_j$, and each point of P appears exactly once. That is a permutation.
Our rule follows the official solution (solution 10 p2-3): take the closest free pair, fix it, repeat.

$$(j^\ast, i^\ast) = \arg\min_{j,\,i\ \text{free}} \lVert x_j - p_i \rVert, \qquad \text{partner}(x_{j^\ast}) = p_{i^\ast}$$

A point of X can lose its nearest point of P to a closer pair. It then gets the nearest point that is still free.

**Analogy.** Couples at a dance. The two people who stand closest pair up first. The last ones take the people who remain.

**Do.** Fill in `closest_point_matching(X, P)`. Raise `ValueError` for sets of different shape.
Trap: "for each $x$ its nearest $p$" can use one $p$ twice. That is no re-ordering.

**Observe.** Our generator follows the idea of the framework's generator (`misc_tools.py`, private), in our own code.
It makes an L of 16 points and adds noise with std 0.05. It shifts the L by (1, 1) and turns it by 10 and 110 degrees.
P1 and P2 keep the order. P3 and P4 hold the same points in a random order. Source: [`figures/results.json`](figures/results.json), keys `sheet`, `matchers`.

| Run | Result |
|---|---|
| ICP with our matching on P3 (10 deg) | 300 of 300 seeds aligned (95 % interval of the rate: 98.7 to 100 %); median RMSE to the true partners 0.066 |
| ICP with our matching on P4 (110 deg) | 300 of 300 seeds aligned; median RMSE 0.066 |
| Seed 0, RMSE per iteration | P3: 5.53, 3.55, 0.053, then flat. P4: 12.74, 3.09, 0.053, then flat. |
| ICP without matching, seed 0 | P3 ends at RMSE 2.39, P4 at 4.52: the shuffled pairs are wrong |
| Known pairs (P1, P2), one step | RMSE 0.053 for both |

"Aligned" means an RMSE to the true partners below 0.2, three times the noise floor.

![Shuffled L sets before and after ICP with greedy matching](figures/sheet10_sheet_sets.png)

The matching rule decides the basin of convergence. We turned P3 by 0 to 180 degrees, 100 seeds for each angle:

| Matching | Aligned sets |
|---|---|
| Greedy re-ordering (ours, the sheet's rule) | 100 % at every angle from 0 to 180 degrees |
| Optimal assignment, smallest sum of distances (SciPy) | 100 % up to 120 degrees, 0 % from 130 degrees |
| Nearest neighbour, one point may serve many (no re-ordering) | 59 % at 0 degrees, at most 12 % from 10 degrees, 0 % from 70 degrees |

The nearest-neighbour runs fail although the angle is 0. The start shift of 1.4 m exceeds the point spacing of 1 m.
In four failed runs that we inspected, ICP stopped 0.5 m off along the long leg. One or two points of P served two points of X.
These results hold for this L of 16 points. A shape with symmetry can trap each rule.

![Success rate against the rotation of the shuffled set, three matching rules](figures/sheet10_matchers.png)

**Teach back.** Why can the greedy re-ordering give a point of X a partner that is not its nearest point?

**Gap check.** Reread deck `18-icp` p11-13 and p26-27, and solution 10 p2-3.

**Course pitfall.** The framework (`icp_framework.py`, private) names the third output of `np.linalg.svd` V. Then it multiplies U by the transpose of that output.
NumPy returns $V^\top$ as its third output, so the product is $UV$, not the $UV^\top$ of deck p10.
For known pairs it still works. In all 600 sets with known pairs (P1 and P2, 300 seeds), the third output is a reflection.
A reflection matrix is symmetric, so both products agree (key `svd_forms.known_pairs`).
With greedy matching it fails. We re-implemented each formula and ran ICP on our sets (300 seeds, key `svd_forms`):

| SVD step | P3 aligned (10 deg) | P4 aligned (110 deg) | First step a reflection |
|---|---|---|---|
| $R = U\,\mathrm{diag}(1, \det UV^\top)\,V^\top$ (ours) | 300 | 300 | 0 and 0 |
| $R = UV^\top$, no guard (deck p10 as printed) | 121 | 121 | 300 and 300 |
| `U @ V.T` with the third output (framework) | 283 | 0 | 300 and 300 |
| The same, plus the official fix: negate the last column of the third output (solution 10 p3-4) | 291 | 47 | 0 and 0 |

With the true pairs, the first step of the unguarded formula is never a reflection (0 of 300).
The 95 % intervals: 121 of 300 is 35 to 46 %, and 283 of 300 is 91 to 96 %. 47 of 300 is 12 to 20 %.
The counts of the framework forms depend on the sign rules of LAPACK. They come from NumPy 2.4.6 in `pora`.

### Ex 3: equal centred sets give R = I

If the two centred sets are equal, the best motion has no rotation. The sheet asks for a proof that the SVD formula then gives $R = I$ (`sheet10.pdf` p1).
The deck gives the formula without proof (deck p10). We prove the claim, and we show where it needs full rank.

Notation of deck p6-10: $x'_i = x_i - \mu_x$, $p'_i = p_i - \mu_p$, $W = \sum_i x'_i p'^{\top}_i = U \Sigma V^\top$, $R = UV^\top$.

**Step 1: the error.** For a rotation $R$, $\lVert R p'\rVert = \lVert p'\rVert$. Expand the centred error:

$$\sum_i \lVert x'_i - R p'_i \rVert^2 = \sum_i \left(\lVert x'_i\rVert^2 + \lVert p'_i\rVert^2\right) - 2\,\mathrm{tr}\!\left(R\,W^\top\right)$$

So the best rotation maximizes $\mathrm{tr}(R W^\top)$.

**Step 2: W is symmetric and positive semi-definite.** With $X' = P'$: $W = \sum_i p'_i p'^{\top}_i$.
Then $W^\top = W$, and $z^\top W z = \sum_i (p'^{\top}_i z)^2 \ge 0$ for each vector $z$.

**Step 3: the bound.** Write $W = Q \Lambda Q^\top$ with orthonormal $q_k$ and $\lambda_k \ge 0$. For each orthogonal $R$:

$$\mathrm{tr}(R W) = \sum_k \lambda_k\, q_k^\top R\, q_k \le \sum_k \lambda_k = \mathrm{tr}(W)$$

The inequality holds because $q_k^\top R q_k \le \lVert q_k \rVert \lVert R q_k \rVert = 1$. $R = I$ reaches the bound, so $R = I$ is optimal.

**Step 4: uniqueness.** Equality needs $R q_k = q_k$ for each $k$ with $\lambda_k > 0$.
If $W$ has full rank, all $\lambda_k > 0$, and $R = I$ is the only optimum.

**Step 5: the SVD view (solution 10 p4-5).** $W = Q \Lambda Q^\top$ is itself an SVD with $U = V = Q$. Then $R = UV^\top = QQ^\top = I$.
For full rank, each SVD gives the same product $UV^\top$, so the code must return $I$.

**Step 6: the rank-deficient case.** In 2D all points on one line, or in 3D on one plane, make $W$ singular.
Then the SVD is not unique. Example: $W = \mathrm{diag}(1, 0)$ has the SVD $U = I$, $V = \mathrm{diag}(1, -1)$, and $UV^\top$ is a reflection.
The determinant guard flips the last singular direction and gives $I$ again. For 3D points on one line, each rotation about the line is optimal.

**Analogy.** A key that already sits straight in its lock. The best turn is no turn.

**Do.** Fill in `rigid_transform_svd(X, P, guard=True)`. It must work for 2D and 3D sets.
Trap: `np.linalg.svd` returns $V^\top$ as its third output, so $R$ is `U @ Vt`, not `U @ Vt.T`.

**Observe.** Our check of $X' = P'$: the largest entry of $|R - I|$ is $6.7 \cdot 10^{-16}$ in 2D and $7.3 \cdot 10^{-15}$ in 3D.
Each value covers 500 random sets, with and without the guard (key `ex3_and_reflection`).
The tests also check the bound of step 3 with 500 random rotations, and the example of step 6.

**Teach back.** Why does the proof need $W$ to have full rank, and what does the guard do when it has not?

**Gap check.** Reread deck `18-icp` p8-10 and solution 10 p4-5. Arun, Huang and Blostein (1987) treat the reflection case in detail.

**Course pitfall.** Solution 10 p4-5 concludes $R = I$ from "the SVD equals the EVD" for each positive semi-definite $W$.
That holds only for full rank. Deck p10 states the condition ($\mathrm{rank}\,W = 3$); the solution drops it.

**Course pitfall.** `sheet10.pdf` p1 points to "slides 5-7" for the formulas. In the SS23 deck they are on p6 and p8-10.
Deck p10 also prints $y'_i$ for $p'_i$ in the minimal error, and it drops the factor $1/N_p$ of p6.
Our test checks the corrected form: $N_p\,E_{\min} = \sum_i (\lVert x'_i\rVert^2 + \lVert p'_i\rVert^2) - 2\sum_k \sigma_k$.

### Extension: 2D ICP variants and the reflection case

The sheet's sets have equal size and full overlap. Real scans have neither. Two scans from nearby poses see partly different walls.
We simulate a 2D LiDAR in a 14 m x 9 m office. It has 271 beams over 270 degrees, a range of 10 m and a range noise of 0.01 m (std).
The second pose lies up to 1 m and 30 degrees from the first. 0.69 to 0.99 of the points overlap (median 0.90).
ICP starts from the true pose plus an error. The error has a rotation of 0 to 90 degrees and a shift of 0 to 1 m.
Each of the 50 error cells has 30 seeds.
A run succeeds if the final error is below 0.05 m and below 1 degree.

Point-to-line ICP (deck p30) uses the unit normal $n_i$ of the reference wall at $q_i$. One linearized step solves:

$$\min_{\delta x, \delta y, \delta\theta} \sum_i \Big( n_i^\top (p_i - q_i) + n_{i,x}\,\delta x + n_{i,y}\,\delta y + (n_{i,y}\,p_{i,x} - n_{i,x}\,p_{i,y})\,\delta\theta \Big)^2$$

Trimmed rejection (deck p34) keeps the best 80 % of the pairs. Normal-space sampling (deck p18-21) bins the normal angles and takes points from each bin in turn.

**Analogy.** Point-to-point pins each dot to one dot. Point-to-line lets a dot slide along its wall, like a bead on a wire.

**Do.** Fill in `point_to_line_step`, `reject_pairs`, `select_points` and `scan_match`. Then run `run.py --quick --target exercise`.
Traps: compute the normals in the reference scan. Put the new step on the left: `pose = compose(step, pose)`.
Stop when the error stops falling (deck p13). Trimmed pairs can flip between two sets, so the step never gets small.

**Observe.** 1500 runs for each variant (key `office`). Times are medians on one core of a CPU node.

| Variant | Successes (95 % interval) | At zero start error | Mean iterations | Median time | Median error of successes |
|---|---|---|---|---|---|
| Point-to-point, no rejection (the sheet's ICP) | 42: 2.8 % (2.1 to 3.8) | 1 of 30 | 25.8 | 18.8 ms | 31 mm, 0.26 deg |
| Point-to-point, distance 0.5 m | 328: 21.9 % (19.8 to 24.0) | 30 of 30 | 14.1 | 9.4 ms | 8.9 mm, 0.24 deg |
| Point-to-point, trimmed | 806: 53.7 % (51.2 to 56.2) | 29 of 30 | 33.8 | 24.2 ms | 5.4 mm, 0.18 deg |
| Point-to-line, no rejection | 304: 20.3 % (18.3 to 22.4) | 14 of 30 | 9.6 | 9.2 ms | 4.6 mm, 0.10 deg |
| Point-to-line, distance 0.5 m | 561: 37.4 % (35.0 to 39.9) | 28 of 30 | 9.0 | 7.5 ms | 5.0 mm, 0.16 deg |
| Point-to-line, trimmed (`scan_match` default) | 866: 57.7 % (55.2 to 60.2) | 30 of 30 | 12.9 | 10.8 ms | 2.5 mm, 0.04 deg |
| Point-to-line, trimmed, uniform 60 points | 815: 54.3 % (51.8 to 56.8) | 30 of 30 | 10.2 | 8.4 ms | 3.9 mm, 0.05 deg |
| Point-to-line, trimmed, normal-space 60 points | 606: 40.4 % (37.9 to 42.9) | 30 of 30 | 9.3 | 6.0 ms | 5.5 mm, 0.11 deg |

Trimmed point-to-line and trimmed point-to-point differ by 4 points of success rate, and their intervals touch.
The clear gains of point-to-line are fewer iterations and a smaller final error.

The start rotation sets the basin. Point-to-line with trimming succeeds in 100 % of the runs at 0 degrees and 87 % at 30 degrees.
It falls to 30 % at 60 degrees and 8 % at 90 degrees. Averaged over all rotations, the shift matters less: 62 % at 0 m, 56 % at 1 m.
A 0.5 m distance threshold fails for large shifts. Point-to-point with this threshold succeeds in 11 % of the runs at 1 m.

![Success rate against the start rotation and the start shift, six variants](figures/sheet10_basin.png)

![One scan pair: the start, point-to-point without rejection, point-to-line with trimming](figures/sheet10_example_match.png)

In the office, normal-space sampling loses to uniform sampling. It gives rare normals, often noisy normals at corners, a large share.
Deck p20-21 claims an advantage on smooth walls with sparse features. We tested that in a 30 m corridor with four door niches (key `corridor`, 60 seeds, 5 degrees start rotation):

| Start shift | All points | Uniform, 30 points | Normal-space, 30 points |
|---|---|---|---|
| 0 m | 36 of 60 | 20 of 60 | 30 of 60 |
| 0.5 m | 13 of 60 | 9 of 60 | 25 of 60 |
| 1 m | 8 of 60 | 5 of 60 | 14 of 60 |

At 0.5 m the 95 % intervals do not overlap: normal-space 30 to 54 %, uniform 8 to 26 %.
The median error along the corridor at 0.5 m: 0.121 m (all points), 0.121 m (uniform), 0.063 m (normal-space).
The niche walls fix the motion along the corridor. Normal-space sampling keeps them; trimming of all points often drops them.

![Sampling in the office and in the corridor](figures/sheet10_sampling.png)

The reflection case (deck p10 has no guard). We drew 200 sets of 12 points near one line, with noise in both sets.
Without the guard, $R = UV^\top$ has $\det R = -1$ in 94 of 200 sets (40 to 54 %). With the guard: 0 of 200.
The largest rotation error with the guard is 0.83 degrees.
A mirrored set gives $\det R = -1$ without the guard and $+1$ with it. Tests check both cases.

**Teach back.** Why does point-to-line need fewer iterations than point-to-point on walls, and what can it not see in a long corridor?

**Gap check.** Reread deck `18-icp` p16-34. For the reflection case, reread solution 10 p3.

## Our numbers against the official solution

The official solution gives no numbers. The table compares its statements with our measurements.

| Item | Official solution | Ours |
|---|---|---|
| Ex 1, four stages | Graph-based SLAM, 3D scanner: feature sampling, weights by distance or landmark, closest compatible points, region rejection (p1-2) | 2D LiDAR: all points, equal weights, closest point with point-to-line error, trimmed rejection; measured above |
| Ex 2, matching rule | Closest pair first; the last pairs can be poor matches (p2-3) | Same rule in our code. P3 and P4 aligned in 300 of 300 seeds each, with the determinant guard |
| Ex 2, reflection | Negate the last column of the third SVD output if $\det R < 0$ (p3-4) | That form aligns P3 in 291 and P4 in 47 of 300 seeds. Our guard: 300 and 300. See the Course pitfall of Ex 2. |
| Ex 3, proof | SVD equals EVD for a symmetric positive semi-definite $W$, so $R = I$ (p4-5) | Trace bound with full rank; a counterexample for rank-deficient $W$; numeric error at most $7.3 \cdot 10^{-15}$ |
| Robust registration | TEASER++ and MAC as further reading (p2) | Not tested here |

**Course pitfall.** Solution 10 p1 has the heading "Exercise 11 solutions", although it solves sheet 10.
Its code uses `np.Inf` (p3). NumPy 2 removed this name; `pora` has NumPy 2.4.6, so the line fails there.

## API/Interface

| Function | Task | Returns |
|---|---|---|
| `closest_point_matching(X, P)` | Ex 2 | P re-ordered, shape (2, N): column j is the partner of `X[:, j]` |
| `rigid_transform_svd(X, P, guard=True)` | Ex 3 | `(R, t)` with $x_i \approx R p_i + t$, 2D or 3D, columns are points |
| `icp(X, P, do_matching=True, iterations=10)` | given | `helpers.SheetICPResult`: moved set, last pairs, accumulated `R`, `t`, RMSE list |
| `point_to_line_step(src, dst, normals)` | extension | `(step, JtJ)`: step `(dx, dy, dtheta)` and the 3 x 3 matrix $J^\top J$ |
| `reject_pairs(distances, method, max_distance=0.5, keep_fraction=0.8)` | extension | Boolean mask; method `none`, `distance` or `trimmed` |
| `select_points(normals, n, method, bins=18, rng=None)` | extension | Sorted indices; method `all`, `uniform` or `normal_space` |
| `scan_match(reference, current, initial_pose=(0, 0, 0), ...)` | extension | `helpers.ScanMatchResult` |

`scan_match` is the interface for later lessons:

| Argument | Default | Meaning |
|---|---|---|
| `reference` | required | Points (N, 2) in the reference frame: an earlier scan or map points |
| `current` | required | Points (M, 2) in the current sensor frame |
| `initial_pose` | `(0, 0, 0)` | Guess `(x, y, theta)` of the current frame in the reference frame, for example from odometry |
| `metric` | `"point_to_line"` | Or `"point_to_point"` (the SVD step) |
| `rejection` | `"trimmed"` | Or `"distance"` (`max_distance`, m) or `"none"`; `keep_fraction` = 0.8 |
| `sampling` | `"all"` | Or `"uniform"`, `"normal_space"` with `n_samples` points (default M // 4) |
| `max_iterations`, `tolerance`, `patience` | 50, 1e-5, 3 | Stop when a step is below `tolerance` (m and rad), or the RMSE did not fall for `patience` iterations |
| `k_normals`, `seed` | 7, 0 | Neighbours for the normals; seed of the sampler |

| Result field | Meaning |
|---|---|
| `pose` | `(x, y, theta)` with `reference ≈ R(theta) current + (x, y)`: the pose with the lowest RMSE |
| `iterations`, `converged` | Iterations run; `True` if a stop rule fired before `max_iterations` |
| `rmse`, `inlier_fraction` | RMSE (m) and share of the kept pairs at the final pose |
| `hessian` | $J^\top J$ (3 x 3) at the final pose. Divided by the range noise variance, it approximates the information matrix. |
| `history` | RMSE of the kept pairs at the start of each iteration |

```python
from mobile_robotics import course

icp = course.load(course.ROOT / "sheet10_icp", "solution")
result = icp.scan_match(reference_points, current_points, initial_pose=odometry_guess)
x, y, theta = result.pose
```

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 10` | Tests `exercise.py` |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 10 scan_match` | Prints our `scan_match` |
| `pixi run --frozen -e pora python mobile_robotics/sheet10_icp/run.py --quick` | The studies with few seeds, outputs with the suffix `_quick` |
| `tools/submit.sh --export=ALL,SHEETS="10" slurms/mobile_robotics.sh` | Tests and the full study on a CPU node |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 10` | `DONE`: 37 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 10` | `OPEN`: 10 passed, 27 open, 0 failed |
| Full study | `tools/submit.sh --export=ALL,SHEETS="10 11" slurms/mobile_robotics.sh` | Job 26025317 on a CPU node: `DONE`, 37 passed; `run.py --workers 32` in 10 s |
| README style | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/sheet10_icp/README.md` | Exit status 0: 0 long, 0 passive |
| Figures | `figures/` | 5 PNG files and `results.json` |
