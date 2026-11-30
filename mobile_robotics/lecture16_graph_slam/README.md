# Lecture 16: graph-based SLAM

## Overview

A robot drives, measures its motion and sometimes recognizes a place it saw before.
Each measurement ties two poses together. Graph-based SLAM collects all these ties in a graph and moves the poses until the ties agree best.
This lesson builds the solver: the edge error, the sparse system, the loop, robust kernels and sparsity.

| Item | Value |
|---|---|
| Sheet | None. The course has no exercise sheet for lecture 16. We wrote the 5 tasks from the deck. |
| Lecture | `16-graph-slam.pdf` in the private copy `third_party/_web/freiburg_ss23/files/slides/`: pose graph p16-21, least squares p22-28, examples p29-35. `15-slam-gridrbpf.pdf` shows the Intel run (p37-38) and the MIT run (p41-43) as grid maps. |
| Official solution | None. We compare with PoRA code, with an independent solver (SciPy) and with the Freiburg tutorial (Grisetti et al. 2010). |
| Your file | [`exercise.py`](exercise.py): 14 functions in 5 tasks |
| Our solution | [`solution.py`](solution.py) |
| Helpers (no task) | [`helpers.py`](helpers.py): g2o reader, data sets, simulator, trajectory error, plots |
| Deeper lesson | None. The earlier version in this repository is [`pora_solutions/ch14/pose_graph_slam.ipynb`](../../pora_solutions/ch14/pose_graph_slam.ipynb). The table below lists what this lesson adds. |
| Time | About 4 hours |
| After this lesson | You can solve a sparse pose graph, read a g2o data set and protect a map against false loop closures. |

```mermaid
flowchart LR
    F[Front end: odometry, place recognition] -->|edges z, Omega| G[Pose graph]
    G --> E[Task 1: error e and Jacobians A, B]
    E --> S[Task 2: sparse H, b; fix one pose]
    S --> D[Solve H dx = -b]
    D --> U[x = x + dx, wrap angles]
    U --> T{Task 3: cost still falls?}
    T -->|yes| E
    T -->|no| M[Map from the poses]
    K[Task 4: kernel weights] -.-> S
    P[Task 5: sparsity, ordering] -.-> D
```

The front end builds the graph, and the back end optimizes it (`16-graph-slam` p15). This lesson is the back end.

| Term | Meaning in this lesson |
|---|---|
| Pose, node | $x_i=(x_i, y_i, \theta_i)$: the robot pose at time $i$; one node of the graph |
| Edge | A tie between nodes $i$ and $j$: measurement $z_{ij}$ (pose of $j$ seen from $i$), information matrix $\Omega_{ij}$ |
| Odometry edge | An edge from pose $i$ to pose $i+1$ (deck p18) |
| Loop closure | An edge between poses far apart in time: the robot saw the same place twice (deck p19-21) |
| False loop closure | A loop closure between two places that only look alike |
| $\chi^2$ | $\sum_k e_k^\top\Omega_k e_k$: the cost (deck p21, p26) |
| Anchor | The one pose that stays fixed |
| ATE | Absolute trajectory error: RMSE of the positions after a rigid fit to the truth |

What this lesson adds to the PoRA notebook (cell c8, `pose_graph_optimize`):

| PoRA `pose_graph_slam.ipynb` | This lesson |
|---|---|
| Jacobians by finite differences | Analytic Jacobians, tested against finite differences |
| Dense $J$ and $W$, `np.linalg.lstsq` | Sparse $H$, $b$ assembly with `scipy.sparse`, `spsolve` |
| One loop closure from the first to the last pose | Hundreds of loop closures; public graphs with up to 20,687 edges |
| 10 fixed iterations, fixed damping | Gauss-Newton and Levenberg-Marquardt with a stop rule |
| No outliers | False loop closures; Huber, Cauchy and Geman-McClure kernels |
| ATE aligned at the first pose | ATE after a rigid fit over all poses |

## Prerequisites

| Item | Value |
|---|---|
| Environment | pixi environment `pora` (NumPy, SciPy, Matplotlib, pytest). Install pixi (https://pixi.sh). |
| Working directory | The repository root |
| Background | Lecture 01 (homogeneous transforms) and sheet 07 (Jacobians of the EKF) |
| PoRA code | Needed: [`helpers.py`](helpers.py) imports `ch14/slam_utils.py` of PoRA. Get it with `git submodule update --init --depth 1 third_party/pora-exercises`. |
| Public data sets | Optional. `run.py --fetch` downloads them into the data folder below. Tests that need them skip without them. |
| Private course copy | Optional. One test checks that deck 16 is there. |

The public data sets (2D pose graphs in g2o text format). Folder: `$IMV_DATA/mobile_robotics/datasets/pose_graphs_g2o/`, with the default `IMV_DATA=~/imv_data`. The variable `MR_POSE_GRAPHS` moves it.

| Name | File | Poses | Edges | Bytes | Source |
|---|---|---|---|---|---|
| `intel` | `carlone/input_INTEL_g2o.g2o` | 1228 | 1483 | 216,371 | Intel Research Lab, Seattle (raw data D. Hähnel), from [L. Carlone's data set page](https://lucacarlone.mit.edu/datasets/) |
| `mit` | `carlone/input_MITb_g2o.g2o` | 808 | 827 | 121,424 | MIT Killian Court, same page; same bytes as SE-Sync `data/MIT.g2o` |
| `m3500` | `carlone/input_M3500_g2o.g2o` | 3500 | 5453 | 727,872 | Manhattan world M3500 (Olson et al. 2006), same page |
| `m3500_sesync` | `se_sync/manhattan.g2o` | 3500 | 5453 | 594,668 | [SE-Sync repository](https://github.com/david-m-rosen/SE-Sync), `data/`, commit `9b631b6` |
| `csail` | `se_sync/CSAIL.g2o` | 1045 | 1172 | 127,618 | MIT CSAIL building, SE-Sync `data/` |
| `city10000` | `se_sync/city10000.g2o` | 10000 | 20687 | 1,750,622 | SE-Sync `data/`; the repository does not name its origin |
| `ais2klinik` | `se_sync/ais2klinik.g2o` | 15115 | 16727 | 2,236,921 | SE-Sync `data/`; the repository does not name its origin |

| Data fact | Value |
|---|---|
| License | No license for the data files. The Carlone page asks for a citation of Carlone and Censi, IEEE T-RO 30(2), 2014. The SE-Sync LGPL-3.0 covers its C++ and MATLAB code. We keep the files outside git. |
| Checks | [`helpers.py`](helpers.py) stores the sha256 of each file. A test compares them. |
| Initial guess | The `VERTEX_SE2` lines. CSAIL and the SE-Sync M3500 have none: the reader then chains the odometry edges. |
| Two M3500 files | Same measurements, different $\Omega$. Carlone's file gives $44.72\,I$ to 5317 of 5453 edges. So their $\chi^2$ values differ. |
| Odd edges | MIT stores 20 loop closures backwards ($j<i$). ais2klinik has a gap in its odometry chain. |

## Quickstart

```bash
pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 16
pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py --fetch
pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py --target exercise --quick --workers 8
```

The first command tests your `exercise.py`. At the start it reports `OPEN` with 35 open tests.
The second command downloads the missing data sets. The third command writes your figures with the suffix `_exercise`.
Our full study runs on one CPU node: `tools/submit.sh --export=ALL,SHEETS="16" slurms/mobile_robotics.sh`.

## Tasks

Each task has six parts: the idea, an analogy, a task, an observation, a teach-back question and a gap check.
All numbers come from [`figures/results.json`](figures/results.json) (Slurm job 26025304, 2026-11-29), or from the test that the text names.

### Task 1: the error of one edge and its Jacobians

An edge says where node $j$ should be, seen from node $i$. The current poses predict another place. The error is the measured pose seen from the predicted pose.
With $X_i$, $X_j$, $Z_{ij}$ as homogeneous transforms and $R_i$, $R_z$ as rotations of $\theta_i$, $\theta_z$:

$$
e_{ij}=\mathrm{t2v}\!\left(Z_{ij}^{-1}X_i^{-1}X_j\right)=
\begin{bmatrix}R_z^\top\!\left(R_i^\top(t_j-t_i)-t_z\right)\\ \mathrm{wrap}(\theta_j-\theta_i-\theta_z)\end{bmatrix}
$$

The derivation of the Jacobians in our words. The translation part is linear in $t_i$ and $t_j$, so their derivatives are the matrices in front of them.
$\theta_i$ enters only through $R_i^\top$. $\theta_j$ does not enter the translation part. The angle part is linear, and the wrap only adds a constant $2\pi k$.

$$
A_{ij}=\frac{\partial e_{ij}}{\partial x_i}=\begin{bmatrix}-R_z^\top R_i^\top & R_z^\top\frac{\partial R_i^\top}{\partial\theta_i}(t_j-t_i)\\ 0\quad 0 & -1\end{bmatrix},\qquad
B_{ij}=\frac{\partial e_{ij}}{\partial x_j}=\begin{bmatrix}R_z^\top R_i^\top & 0\\ 0\quad 0 & 1\end{bmatrix},\qquad
\frac{\partial R^\top}{\partial\theta}=\begin{bmatrix}-\sin\theta & \cos\theta\\ -\cos\theta & -\sin\theta\end{bmatrix}
$$

The same error and Jacobians are eq. 30, 32 and 33 of the Freiburg tutorial (Grisetti et al. 2010, PDF p10).

**Analogy.** A spring between two nodes. The measurement is its rest length; the error is the stretch of the spring. The deck uses masses and springs too (p8).

**Do.** Fill in `wrap_angle`, `edge_error` and `edge_jacobians`. Make them work on arrays of shape `(..., 3)`, so one call handles all edges. Trap: wrap the angle error. Two headings near $+\pi$ and $-\pi$ are close, not $2\pi$ apart.

**Observe.** Over 1000 random edges our Jacobians differ from central finite differences by at most 2.3e-9.
Our error equals the PoRA residual `se2_rel_residual(se2_between(xi, xj), z)` ([`slam_utils.py`](../../pora_solutions/ch14/slam_utils.py)) to 3.6e-15.

**Teach back.** Why does no entry of $B_{ij}$ depend on $\theta_j$?

**Gap check.** Reread deck p21 and p26. Then derive $\partial(R^\top v)/\partial\theta$ for a fixed vector $v$ on paper.

**Course pitfall.** Deck p26 writes the error as $e_i(x)=z_i-f_i(x)$. The arrow of $e_{ij}$ on deck p21 points from the measurement to $x_j$, which is $f(x)-z$.
The sign does not matter: if $e$ and $J$ both flip, $H=J^\top\Omega J$ and $b=J^\top\Omega e$ stay the same. Two other details of p26 do matter with g2o data.
We evaluated the slide form at our Intel optimum ($\chi^2$ = 215.83):

| Form of the error | $\chi^2$ at the Intel optimum |
|---|---|
| Ours, g2o form (tutorial eq. 30) | 215.83 |
| Deck p26 as a plain difference, $\Omega$ rotated by $R_z$ into its frame | 215.83 |
| Deck p26, $\Omega$ of the g2o file used as given | 152,368,054 |
| Deck p26 without the angle wrap (3 edges cross $\pm\pi$) | 17,518 |

The tutorial has the same split: its eq. 3 writes $z-\hat z$ (PDF p5), its eq. 30 the g2o form (PDF p10).

### Task 2: the sparse system, the anchor, one Gauss-Newton step

Linearize each error at the current poses: $e_k(x+\Delta x)\approx e_k+J_k\Delta x$. The sum of the squared linear errors is a quadratic in $\Delta x$.
Its minimum solves $H\Delta x=-b$ (deck p27 lists these steps; tutorial eq. 15, PDF p5). Each edge touches only two nodes, so it adds to four blocks of $H$ and two blocks of $b$:

$$
H_{[ii]}\mathrel{+}=A^\top\Omega A,\quad H_{[ij]}\mathrel{+}=A^\top\Omega B,\quad H_{[ji]}\mathrel{+}=B^\top\Omega A,\quad H_{[jj]}\mathrel{+}=B^\top\Omega B,\quad
b_{[i]}\mathrel{+}=A^\top\Omega e,\quad b_{[j]}\mathrel{+}=B^\top\Omega e
$$

No edge sees where the whole map lies. A rigid motion of all poses changes no error, so $H$ has three zero eigenvalues.
We fix one pose: we delete its block row and its block column. The tutorial gives this method and the identity-block method (PDF p6).

**Analogy.** Each spring pushes only on its own two nodes. $H$ is a table of who pushes whom, and most entries stay empty.

**Do.** Fill in `edge_chi2`, `build_system`, `solve_step`, `apply_step` and `gauss_newton_step`. Collect all blocks as `(row, column, value)` lists and let `coo_matrix(...).tocsc()` sum them. Trap: without the anchor, `spsolve` gets a singular matrix.

**Observe.**

| Check | Result |
|---|---|
| Smallest eigenvalues of $H$ over the largest, 100 poses | -1.1e-16, -4.4e-17, 4.5e-18, then 1.3e-4: three zeros, the gauge |
| Exact measurements and angles, positions moved by Gaussian noise of 0.5 m, 300 poses: error after one step | 3.9e-14 m |
| One step from the odometry guess, 300 poses, 449 edges: $\chi^2$ | 440,482 before, 1,969 after |
| $H$ and $b$ against $J^\top W J$ and $J^\top W e$ with $J$ by finite differences | equal (test `test_task2_H_and_b_equal_J_T_Omega_J_and_J_T_Omega_e`) |

**Teach back.** Why does one Gauss-Newton step reach the exact answer when all angles are already right?

**Gap check.** Reread deck p27-28. If the answer does not come, write $e_{ij}$ for fixed angles and look at how it depends on $t_i$, $t_j$.

### Task 3: the Gauss-Newton and Levenberg-Marquardt loops

Repeat the step until the cost stops falling. Gauss-Newton (GN) accepts every step, even one that raises $\chi^2$.
Levenberg-Marquardt (LM) solves $(H+\lambda\,\mathrm{diag}(H))\Delta x=-b$. It compares the real decrease with the decrease that the quadratic model promised (the gain ratio).
It accepts the step only if the cost falls. It adapts $\lambda$ after each try (Madsen, Nielsen and Tingleff 2004, Algorithm 3.16, PDF p15).
Our stop rule: the relative decrease of one accepted step is at most $10^{-6}$, or 100 linear solves.

**Analogy.** GN is a hiker who fits a bowl to the ground and jumps to its bottom. LM is a careful hiker: after a jump uphill, the next jump is shorter.

**Do.** Fill in `optimize`. Return the poses and a log with the cost after each accepted step. Trap: LM must not move when the cost rises; GN must move every time.

**Observe.** All runs start from the initial guess of the file. Times are wall times of one CPU core.

| Data set | Poses | Edges | $\chi^2$ start | GN $\chi^2$ end | GN steps | GN time (s) | LM $\chi^2$ after at most 100 solves | LM solves |
|---|---|---|---|---|---|---|---|---|
| `intel` | 1228 | 1483 | 5.15e6 | 215.83 | 6 | 0.085 | 18,025 (stopped) | 100 |
| `mit` | 808 | 827 | 4.41e9 | 770.66 | 19 | 0.164 | 30,468 (stopped) | 100 |
| `m3500` | 3500 | 5453 | 2.57e6 | 137.913 | 6 | 0.367 | 137.913 | 26 |
| `m3500_sesync` | 3500 | 5453 | 2.33e10 | 3549.04 | 5 | 0.330 | 3549.04 | 29 |
| `csail` | 1045 | 1172 | 2.22e6 | 40.555 | 4 | 0.046 | 40.555 | 18 |
| `city10000` | 10000 | 20687 | 6.54e8 | 511.985 | 7 | 2.626 | 511.985 | 10 |
| `ais2klinik` | 15115 | 16727 | 1.30e6 | 172.816 | 6 | 0.875 | 172.835 (stopped) | 100 |

![chi2 after each accepted step on the public graphs, and the two parts of chi2 on Intel](figures/l16_chi2.png)

| Observation | Numbers |
|---|---|
| GN goes uphill first on Intel | $\chi^2$ rises from 5.15e6 to 1.60e8 in step 1. Step 1 cuts the angle part from 163,618 to 916; the translation part grows 32-fold. Steps 2-4 fix the positions (right plot). |
| LM refuses that step | With 1000 solves allowed, LM reaches 215.83 on Intel after 595 solves (9.2 s). GN needs 6 steps (0.085 s). |
| MIT has more than one minimum | GN ends at 770.66. LM with $\lambda_0=1$ ends at 462.25 after 464 solves. Both points have a gradient near zero (max 2.0e-4 and 9.1e-5). |
| Simulated graphs, 1000 poses, 20 seeds | ATE 1.82 m (10-90 %: 1.49-2.41) from odometry, 0.047 m (0.043-0.049) after GN, in 4 or 5 steps |
| $\chi^2$ per degree of freedom | 0.999 (0.975-1.027) on our simulator, which knows its noise. The public graphs give 0.016 (`city10000`) to 12.8 (`mit`): their $\Omega$ do not match the real noise. |
| An independent solver agrees | SciPy `least_squares` (MINPACK, numerical Jacobian) reaches our $\chi^2$ to a relative 1e-8 on a 40-pose graph (test `test_task3_matches_scipy_least_squares`). |

![The six public graphs before (odometry guess) and after Gauss-Newton](figures/l16_datasets.png)

**Teach back.** On Intel, the first GN step raises $\chi^2$ 31-fold, yet GN finishes first. Why does that step help, and why does LM refuse it?

**Gap check.** Reread deck p27. Then find the part of $e_{ij}$ that is linear in the angles (Task 1). Find the part that needs correct angles.

### Task 4: robust kernels against false loop closures

A false loop closure is a spring hooked to the wrong place. With squared errors its pull grows with its stretch, so a few false springs bend the whole map.
A robust kernel $\rho(s)$ of the squared error $s=e^\top\Omega e$ grows slower than $s$.
Iteratively reweighted least squares (IRLS) keeps the Gauss-Newton step. It multiplies each $\Omega_k$ by the weight $w_k=\rho'(s_k)$ at the current poses.

| Kernel | $\rho(s)$ | $w=\rho'(s)$ | Pull $2w\sqrt{s}$ of a far edge |
|---|---|---|---|
| `l2` | $s$ | $1$ | $2\sqrt{s}$: grows |
| `huber` | $s$ if $s\le\delta^2$, else $2\delta\sqrt{s}-\delta^2$ | $1$ or $\delta/\sqrt{s}$ | $2\delta$: constant |
| `cauchy` | $\delta^2\ln(1+s/\delta^2)$ | $1/(1+s/\delta^2)$ | about $2\delta^2/\sqrt{s}$ |
| `gm` (Geman-McClure) | $\delta^2 s/(\delta^2+s)$ | $\left(\delta^2/(\delta^2+s)\right)^2$ | about $2\delta^4/s^{3/2}$ |

The pull is the length of $\partial\rho/\partial r$ for the whitened error $r=L^\top e$ with $\Omega=LL^\top$, so $s=\lVert r\rVert^2$.

The Huber and Cauchy forms match g2o (`g2o/core/robust_kernel_impl.cpp`, lines 60-74 and 86-93). We use $\delta=2.80$: $\delta^2$ is the 95 % quantile of $\chi^2$ with 3 degrees of freedom.

**Analogy.** A jury that listens less to a witness whose story disagrees with all the others.

**Do.** Fill in `robust_cost` and `robust_weight`, then pass the weights into `build_system` inside `optimize`. Trap: the weight is $d\rho/ds$, not $d\rho/d\sqrt{s}$, and $\delta$ is in units of $\sqrt{s}$.

**Observe.** Simulated graphs: 500 poses, 20 seeds, false loop closures added as a fraction of the true ones. ATE in m: median (10-90 %).

| False loop closures | L2 | Huber | Cauchy | Geman-McClure |
|---|---|---|---|---|
| 0 % (0) | 0.065 (0.060-0.072) | 0.065 (0.060-0.072) | 0.065 (0.061-0.072) | 0.072 (0.066-0.082) |
| 5 % (22) | 3.57 (3.18-4.12) | 0.357 (0.285-0.481) | 0.065 (0.060-0.073) | 0.072 (0.066-0.082) |
| 10 % (45) | 4.14 (3.71-4.59) | 1.12 (0.66-2.67) | 0.066 (0.060-0.075) | 0.072 (0.066-0.082) |
| 20 % (90) | 4.72 (4.32-4.94) | 3.87 (3.07-4.37) | 0.068 (0.061-0.075) | 0.072 (0.066-0.082) |
| 40 % (180) | 4.92 (4.68-5.21) | 4.68 (4.30-5.00) | 0.076 (0.068-0.090) | 0.072 (0.066-0.082) |

Cauchy gives every false loop closure a weight below 0.1 in all 20 runs. It keeps 98.2 % (median) of the true ones above 0.5.
Geman-McClure keeps only 83.6 % of the true ones above 0.5. That costs it 7 mm of ATE on a clean graph.

![ATE against false loop closures; Cauchy weights at the end; Intel with false loop closures](figures/l16_robust.png)

On the real Intel graph the kernels fail from the odometry guess. Distance to the clean optimum in m, median of 5 seeds:

| False loop closures | L2 | Huber | Cauchy | Geman-McClure | Cauchy, start at the clean optimum | Geman-McClure, start at the clean optimum |
|---|---|---|---|---|---|---|
| 5 % (13) | 7.45 | 4.30 | 1.97 | 0.64 (1 of 5 diverged) | 0.11 | 0.062 |
| 10 % (26) | 8.72 | 4.97 | 3.43 | 1.45 (2 of 5 diverged) | 0.57 | 0.062 |
| 20 % (51) | 9.78 | 8.93 | 4.93 | 1.65 (3 of 5 diverged) | 1.77 | 0.062 |

Two lessons follow. First, the odometry guess of Intel is far off. The true loop closures also start with huge errors, so the kernel cannot tell them apart.
Second, many weak Cauchy pulls still add up (last column of the kernel table). Geman-McClure fades faster and holds the clean optimum from a good start.

![A simulated graph: odometry guess, GN result, and L2 against Cauchy with false loop closures](figures/l16_simulated.png)

**Teach back.** Why does Huber fail at 20 % false loop closures while Cauchy does not?

**Gap check.** Deck p26 assumes a zero-mean Gaussian error. Ask what a false loop closure does to that assumption. Then compare the last column of the kernel table.

### Task 5: sparsity

Each edge fills four 3x3 blocks of $H$. So $H$ stores $9\,(n+2p)$ numbers, with $n$ nodes and $p$ distinct node pairs.
The tutorial states the same count in blocks: "twice the number of constraints plus the number of nodes" (PDF p5).
The fill $9(n+2p)/(3n)^2$ falls like $1/n$. A sparse solver works on the nonzeros. But its factor fills in, and the order of the poses decides how much.

**Analogy.** A phone bill lists only the calls you made, not every pair of people in the city.

**Do.** Fill in `hessian_nnz`, `solve_dense` and `factor_nnz`. Trap: `splu` wants a CSC matrix without the anchor block.

**Observe.**

| Data set | Poses | Stored entries of $H$ | Fill of $H$ | Entries of the LU factors: pose order | Entries of the LU factors: COLAMD |
|---|---|---|---|---|---|
| `intel` | 1228 | 37,746 | 0.28 % | 1,119,088 | 79,539 |
| `mit` | 808 | 22,158 | 0.38 % | 80,628 | 59,874 |
| `m3500` | 3500 | 129,654 | 0.12 % | 9,515,212 | 627,585 |
| `csail` | 1045 | 30,483 | 0.31 % | 1,156,792 | 87,796 |
| `city10000` | 10000 | 462,366 | 0.051 % | not run | 4,294,281 |
| `ais2klinik` | 15115 | 437,121 | 0.021 % | not run | 1,455,419 |

The predicted count `hessian_nnz` equals the stored count on all data sets.
MIT has only 20 loop closures, so the pose order is almost as good as COLAMD there.

| Simulated poses | Sparse solve (s) | Dense solve (s) | LU entries: pose order | LU entries: COLAMD |
|---|---|---|---|---|
| 500 | 0.0072 | 0.106 | 984,436 | 130,878 |
| 1000 | 0.0173 | 0.683 | 4,141,722 | 322,666 |
| 2000 | 0.0502 | 4.62 | 14,184,820 | 812,692 |
| 4000 | 0.178 | not run | 52,959,920 | 2,347,932 |
| 16000 | 1.48 | not run | not run | 14,217,010 |

From 500 poses on, the dense time grows like $n^{2.72}$ and the sparse time like $n^{1.57}$.
At 2000 poses one dense solve takes 92 times longer than one sparse solve.

![H of a 200-pose graph, its factor in pose order and in COLAMD order, and the time of one solve](figures/l16_sparsity.png)

**Teach back.** Why does the pose (time) order fill the factor of a graph with long loops? Why not with few loops?

**Gap check.** Deck p30 shows sparse pose adjustment as a video. Read the "twice the number of constraints" sentence on tutorial PDF p5, then count the blocks of one edge yourself.

## Our numbers against the official solution

Lecture 16 has no sheet and no official solution. The deck gives no numbers for the 2D graphs. We compare with the sources below.

| Check | Other source | Their statement or number | Ours |
|---|---|---|---|
| Error and Jacobians | Grisetti et al. 2010, eq. 30, 32, 33 (PDF p10) | The same formulas | Finite differences agree to 2.3e-9 |
| Residual | PoRA `slam_utils.py:49` `se2_rel_residual` | Used by the notebook | Equal to 3.6e-15 |
| Blocks of $H$ | Tutorial PDF p5 | Twice the constraints plus the nodes | Equal on all 7 data sets |
| Minimum on a small graph | SciPy `least_squares`, MINPACK | Its own $\chi^2$ | Relative difference below 1e-8 |
| 3D graph, poor start | Deck p32: 2200 nodes, 8600 constraints, "LU & variants fail" | A 3D case | Not comparable (3D). Our 2D trouble came from the start: MIT minima, slow LM, failed kernels (Task 3, Task 4). |
| Sign of the error | Deck p21 against deck p26 | Opposite signs | Same step; see the course pitfall in Task 1 |

## API/Interface

| Function in `exercise.py` | Task | Returns |
|---|---|---|
| `wrap_angle(a)` | 1 | Angles in $[-\pi,\pi)$ |
| `edge_error(xi, xj, z)` | 1 | $e$, shape `(..., 3)` |
| `edge_jacobians(xi, xj, z)` | 1 | `(A, B)`, each shape `(..., 3, 3)` |
| `edge_chi2(x, graph)` | 2 | $s_k=e_k^\top\Omega_k e_k$, shape `(m,)` |
| `build_system(x, graph, weights=None)` | 2 | `(H, b)`: sparse `(3n, 3n)` and `(3n,)` |
| `solve_step(H, b, anchor=0, damping=0.0)` | 2 | $\Delta x$, shape `(n, 3)`, zero at the anchor |
| `apply_step(x, dx)` | 2 | $x+\Delta x$ with wrapped angles |
| `gauss_newton_step(x, graph, anchor=0, weights=None)` | 2 | The new poses |
| `optimize(graph, x0=None, method="gn", kernel="l2", delta=1.0, ...)` | 3, 4 | `(x, log)`; `log` has `cost`, `chi2`, `iterations`, `seconds`, `converged`, `stop` |
| `robust_cost(s, kernel, delta)` | 4 | $\rho(s)$ |
| `robust_weight(s, kernel, delta)` | 4 | $w=\rho'(s)$ |
| `hessian_nnz(n_poses, i, j)` | 5 | The predicted number of stored entries of $H$ |
| `solve_dense(H, b, anchor=0)` | 5 | $\Delta x$ from `np.linalg.solve` |
| `factor_nnz(H, anchor=0, ordering="COLAMD")` | 5 | Entries of $L$ plus $U$ of `splu` |

| Helper in `helpers.py` | Use |
|---|---|
| `PoseGraph` | `poses`, `i`, `j`, `z`, `info`, `truth`, `kind` (0 odometry, 1 loop closure, 2 false loop closure) |
| `read_g2o(path)`, `write_g2o(graph, path)` | g2o text files with `VERTEX_SE2` and `EDGE_SE2` lines |
| `load_dataset(name)`, `fetch_dataset(name)`, `DATASETS` | The public graphs, with sizes and sha256 |
| `simulate_manhattan(n_poses, seed)` | A grid walk with odometry, loop closures and ground truth (idea of Olson et al. 2006) |
| `add_false_loops(graph, count, seed)` | Adds false loop closures with the $\Omega$ of true ones |
| `ate_rmse(est, truth)` | ATE after a rigid fit |

| Command | Effect |
|---|---|
| `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 16` | Tests `exercise.py`. |
| `pixi run --frozen -e pora python mobile_robotics/check.py show 16 edge_jacobians` | Prints our solution of one function. |
| `pixi run --frozen -e pora python mobile_robotics/lecture16_graph_slam/run.py --quick --workers 8` | A short study with 5 seeds. |
| `tools/submit.sh --export=ALL,SHEETS="16" slurms/mobile_robotics.sh` | Tests and the full study on one CPU node, 32 workers. |

Plain `sbatch` works too with your own options, for example `sbatch -p cpu slurms/mobile_robotics.sh`.

## Verification

| Check | Command | Result on 2026-11-29 |
|---|---|---|
| Our solution | `pixi run --frozen -e pora python mobile_robotics/check.py run --solution --sheet 16` | `DONE`: 41 passed |
| The scaffold | `pixi run --frozen -e pora python mobile_robotics/check.py run --sheet 16` | `OPEN`: 6 passed, 35 open, 0 failed |
| Without the data sets | `MR_POSE_GRAPHS` set to an empty folder, then `pytest` | 3 tests skip, the rest pass |
| Full study | `tools/submit.sh --export=ALL,SHEETS="16" slurms/mobile_robotics.sh` | Job 26025304, 161 s with 32 workers: 5 PNG files and `results.json` |
| Writing | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py mobile_robotics/lecture16_graph_slam/README.md` | Exit status 0 |

| Source | Use in this lesson |
|---|---|
| Grisetti, Kümmerle, Stachniss, Burgard, "A Tutorial on Graph-Based SLAM", IEEE Intelligent Transportation Systems Magazine 2(4):31-43, 2010 ([PDF](http://www2.informatik.uni-freiburg.de/~stachnis/pdf/grisetti10titsmag.pdf)) | Error, Jacobians, $H$ and $b$, the anchor, the block count |
| Madsen, Nielsen, Tingleff, "Methods for Non-Linear Least Squares Problems", 2nd edition, DTU, 2004 ([PDF](https://www2.imm.dtu.dk/pubdb/edoc/imm3215.pdf)) | The damping update of LM (Algorithm 3.16) |
| g2o, `g2o/core/robust_kernel_impl.cpp` ([GitHub](https://github.com/RainerKuemmerle/g2o)) | Huber and Cauchy kernels |
| Carlone and Censi, IEEE T-RO 30(2):475-492, 2014; Olson et al. 2006 | The citations that the data set page asks for |
