# ch08-icp

Notebook: `pora_solutions/ch08/exercises/icp.ipynb` (Problem 2 of chapter 8).
Chapter files: `third_party/_digests/pora/classical-perception.md` and `third_party/_web/pora/classical-perception.md`.
All formulas are from Section 8.2.2, "Point Cloud Registration", and its Algorithm 3.

## The idea

Two scans show the same bunny from two camera positions. Registration finds the rotation and the translation that put one scan on the other.
Two things are unknown at the same time: the pose, and which point belongs to which. That makes the problem hard.
ICP guesses one, then solves the other. It pairs each source point with its closest target point.
Then it computes the one rigid motion that fits these pairs best, and moves the source.
The move makes the pairs better, so ICP repeats the two steps until the error stops changing.
ICP only slides downhill into the nearest valley. Thus it needs a start that is already approximately correct. RANSAC gives that start.

| Term | Meaning in this note |
|---|---|
| source | The partial scan `bun045.ply`, 40 097 points. This cloud moves. The book calls it $`P`$. |
| target | The full bunny `bun_zipper.ply`, 35 947 points. This cloud stays. The book calls it $`Q`$. |
| downsampled clouds | One point per 1 cm voxel: 371 source points and 795 target points. |
| pair | One source point and its closest target point. The book says "correspondence". |
| pose | The 4 x 4 matrix `T` with a rotation `R` and a translation `t`. |
| start | The pose from RANSAC, `T` of cell 14. It is random. Each run gives another start. |
| published pose | The pose of `bun045.ply` in the file `bun.conf` of the Stanford archive. See "Verification". |

```mermaid
flowchart LR
    A[source and target] --> B[downsample, FPFH features]
    B --> C[RANSAC: start T]
    C --> D[pair each source point with its closest target point]
    D --> E[SVD step: best R and t for these pairs]
    E --> F[move the source]
    F --> G{error change < tolerance?}
    G -- no --> D
    G -- yes --> H[final pose]
```

## Blocks

### Block 0: `nearest_neighbor` (Exercise 2.3)

| Item | Content |
|---|---|
| What the exercise asks | For each point of `src`, find the closest point of `dst`. Return the distance and the row index of that point. Use `sklearn.neighbors.NearestNeighbors`. |
| Approach | Make `NearestNeighbors(n_neighbors=1, radius=radius)`. Call `fit(dst)`. Call `kneighbors(src, return_distance=True)`. The given `return` line flattens the two `(Na, 1)` arrays. |
| Key formula | $`q_i^* = \arg\min_{q \in Q} \lVert R p_i + t - q \rVert`$, the closest point of Equation 8.7. |
| Chapter section | Section 8.2.2, Algorithm 3, "Step 1: Find correspondences". The text after the algorithm gives the cost: $`O(NM)`$ naive, $`O(N \log M)`$ with a KD-tree. |

Step 1 pairs each moved source point with its closest target point. These pairs enter Equation 8.7.

```math
\textcolor{#168874}{q_i^*} = \arg\min_{q \in \textcolor{#168874}{Q}} \lVert \textcolor{#3078db}{R} \textcolor{#168874}{p_i} + \textcolor{#3078db}{t} - q \rVert
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{q_i^*} &\quad \textcolor{#168874}{\textbf{partner}\text{: closest target point of source point i}}
\\ \textcolor{#168874}{Q} &\quad \textcolor{#168874}{\textbf{target cloud}\text{: the scan that stays fixed}}
\\ \textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: current guess of the source rotation}}
\\ \textcolor{#168874}{p_i} &\quad \textcolor{#168874}{\textbf{source point}\text{: point i of the moving scan}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{translation}\text{: current guess of the source shift}}
\end{aligned}
```

`fit` builds the search tree on the cloud that you search in. `kneighbors` takes the points that ask.
`kneighbors` does not use `radius`. Only `radius_neighbors` uses it. Thus each source point gets a partner, also a point with no true partner.

Common mistakes:

| Mistake | Effect | Seen in |
|---|---|---|
| The code fits the tree on `src` and asks with `dst`. | The indices point into the wrong cloud. `icp` stops with a shape error (371 against 795 points). | `mutation_test.py` |
| The code expects that `radius` rejects far pairs. | The function rejects no pair. The basic ICP has no outlier rejection. | sklearn behavior, checked against brute force |
| The code returns the `(Na, 1)` arrays in `icp` without `ravel`. | `dst[:m, indices]` gets one dimension too many. The given `return` line prevents this. | Shape check |

### Block 1: the loop of `icp` (Exercise 2.3)

| Item | Content |
|---|---|
| What the exercise asks | Write the ICP loop with `nearest_neighbor()` and `best_fit_transform()`. Stop after `max_iterations`, or when $`\lvert e_t - e_{t-1} \rvert \lt\tau`$. |
| Approach | Five steps per iteration, as in the notebook text. See the table below. |
| Key formula | Error of Equation 8.7 and the closed-form SVD step of Equations 8.8 and 8.9. See below. |
| Chapter section | Section 8.2.2, Algorithm 3. |

Equation 8.7 sums the squared distances of all pairs for one pose. ICP looks for the pose with the smallest sum.

```math
E(R, t) = \sum_{i=1}^{\textcolor{#7d6cc4}{N}} \left\lVert \textcolor{#3078db}{R} \textcolor{#168874}{p_i} + \textcolor{#3078db}{t} - \textcolor{#168874}{q_i^*} \right\rVert^2 \qquad (8.7)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{number of pairs}\text{: one pair per source point}}
\\ \textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: turns each source point}}
\\ \textcolor{#168874}{p_i} &\quad \textcolor{#168874}{\textbf{source point}\text{: point i of the moving scan}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{translation}\text{: shifts each source point}}
\\ \textcolor{#168874}{q_i^*} &\quad \textcolor{#168874}{\textbf{partner}\text{: closest target point of the pair}}
\end{aligned}
```

For fixed pairs, Equations 8.8 and 8.9 give the best pose in closed form. They center both clouds and use one SVD.

```math
\textcolor{#168874}{\bar{p}} = \frac{1}{N} \sum_i p_i, \quad \textcolor{#168874}{\bar{q}} = \frac{1}{N} \sum_i q_i^*, \quad \textcolor{#168874}{H} = \sum_i (p_i - \bar{p})(q_i^* - \bar{q})^T = U \Sigma V^T, \quad \textcolor{#3078db}{R} = V U^T, \quad \textcolor{#3078db}{t} = \bar{q} - R \bar{p} \qquad (8.8, 8.9)
```

```math
% legend
\begin{aligned}
\textcolor{#168874}{\bar{p}} &\quad \textcolor{#168874}{\textbf{source centroid}\text{: mean of the source points}}
\\ \textcolor{#168874}{\bar{q}} &\quad \textcolor{#168874}{\textbf{target centroid}\text{: mean of the partner points}}
\\ \textcolor{#168874}{H} &\quad \textcolor{#168874}{\textbf{cross-covariance}\text{: how the centered pairs line up}}
\\ \textcolor{#3078db}{R} &\quad \textcolor{#3078db}{\textbf{rotation}\text{: best rotation for these pairs}}
\\ \textcolor{#3078db}{t} &\quad \textcolor{#3078db}{\textbf{translation}\text{: moves the rotated source centroid to the target centroid}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/12_icp_procrustes.py`](../../interactive_math/robotics/12_icp_procrustes.py).

| Step | Notebook text | Code |
|---|---|---|
| 1 | Find the closest target point for each source point. | `distances, indices = nearest_neighbor(src_pts, dst[:m, :].T, knn_radius)`, then `matched = dst[:m, indices].T` |
| 2 | Find the `T` that maps the source points on their partners. | `T_step, _, _ = best_fit_transform(src_pts, matched)` |
| 3 | Apply `T` to the source. | `src = np.dot(T_step, src)` |
| 4 | Compute the average error for this transformation. | `mean_error = np.mean(np.linalg.norm(src[:m, :].T - matched, axis=1))` |
| 5 | Stop when the error change is below the tolerance. | `if np.abs(prev_error - mean_error) < tolerance: break`, then `prev_error = mean_error` |

Why the steps work:

- The arrays `src` and `dst` have the shape `(m+1, N)`: one column per point, last row 1. The two helper functions want `(N, m)`. Thus the code uses `src[:m, :].T`.
- `matched` has one row per source point. Row `k` is the partner of source point `k`. Thus the two arrays of step 2 have equal length, although the clouds have 371 and 795 points.
- `T_step` is a small correction for the current source, not the full pose. Step 3 adds it to all earlier corrections because `src` keeps moving.
- The lines after the block compute the full pose: `best_fit_transform(A, src)` compares the original points with the moved points. That pose contains `init_pose`.
- Each of the two steps cannot make $`E`$ larger. New pairs are the closest points. The SVD step is the optimum for fixed pairs. This is the monotonic decrease of Section 8.2.2.

Two differences between the notebook and the book:

- The book stops on $`E`$, a sum of squared distances. The notebook stops on the average distance. The solution follows the notebook.
- The notebook gives `prev_error = 0`, the book gives $`E_{\text{prev}} = \infty`$. With 0, the first iteration cannot stop the loop unless the error is below the tolerance.

The classic variant of step 4 uses `np.mean(distances)`, the distances of step 1 before the move.
Both variants are correct. In 6 starts the classic variant ran 0 or 1 iteration longer. The poses differed by 0.14 deg and 0.18 mm at most (`check_stop_iteration.py`).

With `tolerance=1e-5` the loop of cell 21 stopped after 7 to 16 of the 20 iterations in 6 starts.

Common mistakes (start error 6.86 mm; the solution reaches 1.70 mm from this start):

| Mistake | Effect | Seen in |
|---|---|---|
| `best_fit_transform(matched, src_pts)`: the wrong direction. | The source moves away from the target. Error 2019 mm. | `mutation_test.py` |
| `dst[:m, :Na]` in place of `dst[:m, indices]`: pairs by row number. | The pairs are random. Error 100 mm. | `mutation_test.py` |
| No `src = np.dot(T_step, src)`. | The source never moves. The result is the start: 6.86 mm. | `mutation_test.py` |
| Each iteration applies `T_step` to the original points `A`. | Each step replaces the pose and does not accumulate it. Error 30 mm. | `mutation_test.py` |
| The code passes `src.T` and `dst.T` with the row of ones to the helper functions. | The points have 4 coordinates. `best_fit_transform` returns a 5 x 5 matrix. `np.dot` stops with a shape error. | `mutation_test.py` |

### Block 2: robust ICP with open3d (Exercise 2.4)

| Item | Content |
|---|---|
| What the exercise asks | Call the ICP registration of open3d with the point-to-point estimation and a maximum number of iterations. The result must be `reg_p2p`. |
| Approach | `o3d.pipelines.registration.registration_icp(source, target, threshold, T, TransformationEstimationPointToPoint(), ICPConvergenceCriteria(max_iteration=max_iterations))`. |
| Key formula | The same Equations 8.7 to 8.9. The sum of Equation 8.7 takes only pairs with a distance below `threshold`. |
| Chapter section | Section 8.2.2, last paragraph: outlier rejection discards point pairs with distances that exceed a threshold. |

Why these arguments:

- `source` and `target` are the full clouds. Cell 27 applies the result to `pcd`, which is `source`. The downsampled clouds give a worse pose (see below).
- `T` is the start from RANSAC, the same start as for the basic ICP. Thus the two results are comparable.
- `TransformationEstimationPointToPoint()` is the SVD step of the book. The exercise text asks for it.
- `ICPConvergenceCriteria(max_iteration=3000)` sets only the limit. open3d also stops when fitness and RMSE change by less than `1e-6` (relative).

Read the two printed numbers this way:

| Number | Meaning | Value in the run |
|---|---|---|
| `fitness` | Share of source points that have a partner within `threshold`. | 1.0 |
| `inlier_rmse` | Root mean square distance of these pairs. | 0.55 to 0.56 mm |

What makes Exercise 2.4 better than Exercise 2.3 on this data (`check_why_robust_is_better.py`, 4 starts):

| Clouds | Threshold | Error to the published pose (RMS over all source points) |
|---|---|---|
| Full, point spacing 1.0 mm | 1 cm (cell 27) | 0.30 to 0.37 mm |
| Full | none | 0.30 to 0.37 mm, almost the same poses |
| Downsampled, point spacing 6.5 mm | 1 cm | 1.01 to 1.33 mm |
| Downsampled | none | 1.01 to 1.38 mm |

The threshold changes almost nothing here. At the start, 0.31 % of the source points or fewer are farther than 1 cm from the target.
The gain comes from the point density. A partner in the downsampled target is up to some millimeters away from the true surface point.
The threshold matters when a scan contains points that the other cloud does not have at all. The notebook calls this noise and outliers.

Common mistakes (same start, solution 0.30 mm):

| Mistake | Effect | Seen in |
|---|---|---|
| `registration_icp(target, source, ...)`: the wrong order of the clouds. | The result maps the target on the source. Cell 27 applies it to the source. Error 85 mm. | `mutation_test.py` |
| `source_down, target_down` in place of the full clouds. | Error 1.22 mm in place of 0.30 mm. | `mutation_test.py` |
| `np.eye(4)` in place of `T`. | On this data open3d still reaches 0.33 mm. Do not rely on it: Section 8.2.2 says that the result is highly sensitive to the start. | `mutation_test.py` |
| `max_iterations` passed as a positional argument of `registration_icp`. | open3d expects the estimation object there and raises a `TypeError`. | `mutation_test.py` |

## Verification

"Done when" in `third_party/TEACHING.md`, section 6, step C7: "Your ICP aligns the two bunny point clouds."
The check scripts are in `pora_solutions/_notes/_review/ch08-icp/`. Each script takes the code from the notebook file.
Run them from the repository root, for example:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch08-icp/check_icp.py
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch08-icp/check_ground_truth.py
```

The reference for the bunny is independent of ICP. The Stanford archive `bunny.tar.gz` contains the file `bunny/data/bun.conf`.
Its line for the source is `bmesh bun045.ply -0.0520211 -0.000383981 -0.0109223 0.00548449 -0.294635 -0.0038555 0.955586`.
These are a translation and a quaternion. The two `.ply` files of the exercise have the same `sha1sum` as the files in the archive.
The file does not state the direction of the quaternion. The script tests the two directions on the data: 26.46 mm against 0.518 mm mean distance. It keeps the inverse quaternion.
Archive address: `http://graphics.stanford.edu/pub/3Dscanrep/bunny.tar.gz` (downloaded 2026-11-17, not stored in the repository).

"Error to the published pose" is the RMS distance between `T p` and `T_published p` over all 40 097 source points.
"6 starts" means 6 RANSAC results with `o3d.utility.random.seed(0)` to `seed(5)`. The seed did not always give the same start in another process. Read the ranges as examples.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook run (`run-one`), 3 runs | `"ok": true` | `"ok": true`, 3 of 3 blocks filled, each run | Yes |
| Diff against the upstream notebook | Changes only between the markers | Cells 19 and 27 differ. Outside the markers they are identical. 3 start and 3 end markers. | Yes |
| `nearest_neighbor` against brute force `argmin`, 300 x 500 random points | Same indices, distance error < 1e-12 | All indices equal, error 0.0 | Yes |
| `nearest_neighbor` against `scipy.spatial.cKDTree.query` | Same indices and distances | Same, error 0.0 | Yes |
| `nearest_neighbor` output shapes | `(300,)` and `(300,)` | `(300,)` and `(300,)` | Yes |
| Given SVD step against `scipy` `Rotation.align_vectors` (Kabsch) | Rotation difference < 1e-7 | 3.3e-16 | Yes |
| `icp` on a known answer: target moved by 7.5 deg and 7 mm, same points, no start | Rotation error < 1e-6 deg, translation error < 1e-9 m | 0.0 deg, 9.1e-17 m | Yes |
| `icp` result is a rigid pose | $`R^T R = I`$, $`\det R = 1`$, last row `0 0 0 1` | Deviation 2.6e-16, determinant 1.000000 | Yes |
| `icp` with the exact pose as `init_pose` | Returns that pose, error < 1e-9 | 4.4e-16 | Yes |
| `icp` with `max_iterations=1` at the optimum | Does not move, error < 1e-9 | 4.4e-16 | Yes |
| Book error $`E`$ (Equation 8.7) per iteration, 40 iterations | No increase (Section 8.2.2) | Largest step below 1e-17 (round-off). Example: from 1.49e-2 down to 4.13e-3. | Yes |
| `icp`, 300 iterations, against open3d point-to-point ICP without threshold, same clouds, same start | Same pose: < 0.01 deg, < 0.01 mm | 0.0 deg, 8.7e-12 mm | Yes |
| RMSE of that `icp` result against `inlier_rmse` of open3d | Relative difference < 1e-6 | 0.00335249 against 0.00335249 | Yes |
| Published pose aligns the two files | Mean distance source to target < 1 mm | 0.518 mm | Yes |
| Basic ICP (cell 21) against its start, 6 starts | Lower $`E`$, lower mean distance, closer to the published pose, each start | True for each start. Error to the published pose: start 5.94 to 8.30 mm, basic ICP 0.89 to 1.95 mm. | Yes |
| open3d ICP (cell 27), 6 starts | Fitness > 0.99, RMSE < 1 mm, > 95 % of the points within 2 mm | Fitness 1.0000, RMSE 0.546 to 0.559 mm, 100 % | Yes |
| open3d ICP (cell 27) against the published pose, 6 starts | < 0.5 deg and < 0.5 mm, each start | 0.11 to 0.32 deg, 0.28 to 0.37 mm | Yes |
| open3d ICP closer to the published pose than the basic ICP, 6 starts | True for each start | True for each start | Yes |
| The executed notebook run itself (`check_executed_run.py`) | Each stage closer to the published pose | Start 6.39 mm, basic ICP 1.52 mm, open3d 0.33 mm | Yes |
| open3d ICP gives the same pose for all 6 starts | < 0.1 deg, < 0.1 mm (my first guess) | 0.32 to 0.45 deg, 0.49 to 0.63 mm in 4 runs of the 6 starts | No |

About the one failed check: the limit was a guess, and the guess was wrong. The limit stays as written.
`check_o3d_spread.py` repeats the 6 runs with a strict stop rule. The poses still differ by 0.21 deg and 0.35 mm.
The starts end in several close local minima. Section 8.2.2 says that ICP reaches a local minimum only.
Each of these poses is within 0.37 mm of the published pose. The published pose itself leaves a mean distance of 0.518 mm between the scans.
Thus the spread is below the noise of the scan. It is a property of ICP, not a defect of the solution.

Not verified: the widget plots of the notebook. The executed copy stores widget views, not PNG images.
`check_icp.py` draws the same clouds with the same view angles into `stages.png`. I inspected that image.

## What to look at in the output

The numbers change from run to run because RANSAC is random. The pattern stays.

| Where | What shows success |
|---|---|
| Cell 4 | `(40097, 3)`: the source has 40 097 points. |
| Cell 14 | A 4 x 4 matrix `T` with last row `0 0 0 1`. The rotation was 28.8 to 33.1 deg in 6 starts. |
| Cell 16 | The two bunnies overlap approximately. The outlines show an offset of some millimeters. |
| Cells 21 and 24 | The offset is smaller. The notebook text accepts a source that lies inside the target surface. |
| Cell 27, first line | `fitness=1.000000e+00` and `inlier_rmse` near `5.5e-04` (0.55 mm). |
| Cell 27, matrix | Translation near `(-0.052, -0.0003, -0.011)`. Rotation near 34.3 deg about the y axis. The published pose has 34.28 deg and `(-0.0520, -0.0004, -0.0109)`. |
| Cell 27, plot | The two colors mix on the full surface. No offset at the outlines. |

The table gives the mean distance from each source point to the closest target point.
The ranges come from the 6 starts and from the executed run. `stages.png` shows one start.

| Stage | Mean distance | Points within 2 mm |
|---|---|---|
| No registration | 27.8 mm | 9 % |
| RANSAC start | 2.1 to 5.1 mm | 5 to 57 % |
| Basic ICP (cell 21) | 0.66 to 1.00 mm | 95 to 100 % |
| open3d ICP (cell 27) | 0.52 mm | 100 % |

`error_curve.png` shows the error of the basic ICP per iteration. It falls fast in the first iterations and never rises.

One fact looks wrong but is correct. On the downsampled clouds the basic ICP reaches a lower $`E`$ than the open3d pose (4.15e-3 against 4.47e-3).
The basic ICP minimizes exactly this $`E`$, with partners that are up to 6.5 mm apart. The lowest $`E`$ on coarse clouds is not the true pose.

## Run time

| Item | Time |
|---|---|
| Notebook with `run-one` | 6.7 to 9.0 s (3 runs) |
| `check_icp.py` | 30 s |
| `mutation_test.py` | 10 s |
| `check_ground_truth.py`, `check_why_robust_is_better.py` | Some minutes each on a loaded machine (not timed) |
| `check_o3d_spread.py` | More than 10 minutes on a loaded machine: 6 runs that use all 3000 iterations |

## Link to the SO-101 pipeline

`third_party/TEACHING.md` lists this step as "Depth camera work, later": the RGB policy of the SO-101 does not use ICP.
With a depth camera, the same call aligns a scanned table scene with the simulation geometry. Start it from the hand-eye calibration. The residual then measures the calibration error.
