# Digest: Ergodic Control and the MurpheyLab Sandbox

## 1. One-page summary

Plain words: a normal controller drives the robot to one goal.
An ergodic controller drives the robot so that it shares its time out over a room.
Each region gets a share of the time that equals its share of a target density `q`.
The paper calls this "time-averaged statistics match spatial statistics" (page 28).

Analogy (ours): a mail carrier has one hour and a map of the mail volume of each street.
A good route spends the minutes of each street in proportion to its mail.

| Item | Value |
|---|---|
| Paper | Sun et al., "Ergodic Control and Controlled Diffusion for Robot Learning: Review and Tutorial", arXiv 2609.13295 v1, 9 Sep 2026 |
| Local copy | [`research/ergodic_control_2609.13295.pdf`](../../research/ergodic_control_2609.13295.pdf), 203 PDF pages |
| Page numbers in this digest | The printed page number. PDF page = printed page + 5. |
| Sandbox | [`third_party/ergodic-control-sandbox`](../ergodic-control-sandbox), commit `c8b7f60` (2026-10-27), six notebooks |
| Sandbox license | GPL-3.0 (`LICENSE`, `README.md` section "Copyright and License") |
| Our code | [`fundamentals/ergodic_control/`](../../fundamentals/ergodic_control/): written from the paper equations, no notebook code |
| Our lesson | [`fundamentals/ergodic_control/README.md`](../../fundamentals/ergodic_control/README.md) |
| Slurm job | [`slurms/ergodic_control.sh`](../../slurms/ergodic_control.sh) |

The paper states one recipe with four choices (Figure 4.1, page 40).

```mermaid
flowchart LR
  A["Task space<br/>rectangle or manifold<br/>(section 4.1)"] --> B["Target distribution q<br/>grid, density or samples<br/>(section 4.2)"]
  B --> C["Ergodic metric D<br/>Fourier, kernel, MMD, KL, Sinkhorn<br/>(section 4.3)"]
  C --> D["Control optimization<br/>NLP, iLQR, SMC, HEDAC<br/>(section 4.4)"]
  D --> E["Trajectory s(t)"]
  E -->|"time average, equation (3.3)"| C
```

What each part of the paper gives:

| Chapter | Pages | Content | Use for this repository |
|---|---|---|---|
| 2 | 10-22 | Toy example "rectangle game" and BoxGPT: what data makes learning correct and efficient | Motivation for data collection |
| 3 | 23-38 | Definitions: controlled diffusion, ergodic system, ergodic metric, ergodic control | Section 2 and section 5 of this digest |
| 4 | 39-80 | Numerical recipes: five metrics, four control methods | Sections 3 and 4; our code |
| 5 | 81-103 | Safety, robustness, time and energy, curved spaces, multi-agent, when not to use it | Section 6 |
| 6 | 104-124 | Applications: information gathering, active perception, manipulation, human-robot interaction | Our search experiment follows section 6.1 |
| 7 | 125-142 | Closed-loop data collection for perception learning | Section 5 |
| 8 | 143-158 | Maximum-diffusion reinforcement learning | Section 5 |
| 9 | 159-165 | Open challenges | Section 6 |

## 2. Words and symbols

| Term | Meaning | Source |
|---|---|---|
| State space, task space | The robot state `s` lives in the state space. A map `h` gives the task-space point `x = h(s)`. | Section 3.2.1, page 26; section 4.1, page 39 |
| Target distribution `q(x)` | The density that says where the robot must spend its time. | Definition 3.3, page 27 |
| Trajectory empirical distribution `p_s(t, x)` | The time average of a Dirac delta at the robot position. | Definition 3.2, equation (3.3), page 27 |
| Controlled diffusion | To generate controls so that `p_s` converges weakly to `q`. | Definition 3.3, equations (3.4) to (3.6), page 27 |
| Ergodic system | A system for which time averages along the trajectory equal averages under `q`. | Definition 3.4, equation (3.8), page 28 |
| Ergodic metric `D` | A nonnegative number that is zero only if the two distributions are equal. | Definition 3.5, equations (3.11), (3.12), page 29 |
| Ergodic control | Find the controls that minimize `D(p_s, q)` under the dynamics. | Definition 3.6, equation (3.13), page 30 |
| SMC | Spectral multiscale coverage: the closed-form controller. | Section 4.4.3, page 67 |
| HEDAC | Heat equation driven area coverage. | Section 4.4.4, page 70 |

The trajectory empirical distribution is the central object:

$$p_s(t, x) = \frac{1}{t} \int_0^t \delta\big(x - h(s(\tau))\big)\, d\tau \qquad \text{(3.3)}$$

Symbols of the Fourier metric (section 4.3.1). The notebooks swap `c_k` and `phi_k`; we use the paper symbols.

| Symbol | Meaning | Equation |
|---|---|---|
| `f_k(x)` | Cosine basis function with index vector `k` | (4.1) |
| `h_k` | Normalizer: the L2 norm of the cosine product | (4.2) |
| `c_k` | Coefficient of the target `q` | (4.3) |
| `phi_k` | Coefficient of the trajectory | (4.5), (4.6) |
| `lambda_k` | Weight of coefficient `k` | (4.7) |
| `D` | The metric | (4.7) |

## 3. The ergodic metric in Fourier (Sobolev) form

Plain words: write the target and the path as two lists of cosine coefficients. Compare the lists.
Low frequencies (large shapes) get a large weight. High frequencies (fine detail) get a small weight.

Task space: the rectangle `[0, L_1] x ... x [0, L_n]` (page 44).

$$f_k(x) = \frac{1}{h_k} \prod_{i=1}^{n} \cos\Big(\frac{k_i \pi}{L_i} x_i\Big) \quad \text{(4.1)} \qquad h_k = \sqrt{\prod_{i=1}^{n} \begin{cases} L_i & k_i = 0 \\ L_i / 2 & k_i > 0 \end{cases}} \quad \text{(4.2)}$$

$$c_k = \int_X f_k(x)\, q(x)\, dx \quad \text{(4.3)} \qquad \phi_k = \frac{1}{T} \int_0^T f_k\big(s(t)\big)\, dt \quad \text{(4.6)}$$

$$D(P_s, Q) = \sum_{k \in K} \lambda_k (\phi_k - c_k)^2, \qquad \lambda_k = (1 + \lVert k \rVert^2)^{-\frac{d+1}{2}} \quad \text{(4.7)}$$

| Fact | Source |
|---|---|
| The Dirac delta has no L2 norm. It has a norm in a negative Sobolev space. | Pages 42-43 |
| The Sobolev norm also counts smoothness, so it is robust against high-frequency noise. | Page 43 |
| The metric is smooth, so gradient methods work. | Page 45 |
| The delta makes `phi_k` a time integral of `f_k` along the path: no space integral. | Equation (4.6), page 45 |
| The coefficients rebuild the density: `q(x) = sum_k c_k f_k(x)`. | Equation (4.4), page 44 |
| The number of coefficients sets the detail that the metric and the trajectory can show. | Figure 4.2, page 46 |
| Cost of one evaluation: `O(T prod_i K_i)`. Linear in the horizon, exponential in the dimension. | Page 46 |
| The paper calls the cost enough for real-time use in 2D or 3D. | Page 46 |

The paper lists five metrics (Table 4.1, page 43). `M`: trajectory points. `N`: target samples. `d`: dimension.

| Metric | Target given as | Time | Dimension scaling | Domain | Main limit |
|---|---|---|---|---|---|
| Fourier, (4.7) | Grid or samples | `O(M K^d)` | Exponential | Bounded rectangle | Domain and dimension |
| Kernelized, (4.11) | Normalized density | `O(M^2 d)` | Linear | Any domain with a kernel | Needs a normalized density |
| MMD, (4.21) | Samples | `O((M^2 + M N) d)` | Linear | Any domain with a kernel | Local optima |
| KL with Stein gradient, (4.35) | Score function | `O(M^2 d)` | Linear | Euclidean, extensions for manifolds | Needs an accurate score function |
| Sinkhorn, (4.47) | Grid or samples | `O(L (M^2 + M N) d)` | Linear | Any domain with a kernel | High cost |

## 4. The control methods of the tutorial

```mermaid
flowchart TD
  Q["Ergodic control problem (3.13)"] --> P1["Incremental generation<br/>one step at a time (page 31)"]
  Q --> P2["Trajectory optimization<br/>whole horizon, iterated (page 31)"]
  P1 --> SMC["SMC (4.73), (4.76)<br/>Fourier metric, integrators"]
  P1 --> HED["HEDAC (4.86), (4.87)<br/>heat equation, obstacles"]
  P2 --> ILQR["iLQR (4.54), (4.56)<br/>any smooth dynamics"]
  P2 --> NLP["NLP (4.48)<br/>explicit constraints"]
  ILQR --> KER["with kernel metric (4.57)<br/>also on Lie groups"]
```

### 4.1 Closed form: spectral multiscale coverage (SMC)

Plain words: look at which cosine shapes the path has visited too little. Move in the direction that fixes that fastest.

$$B(t) = \sum_{k} \lambda_k \big(\phi_k(t) - c_k\big) \nabla f_k\big(s(t)\big) \quad \text{(4.74)} \qquad \phi_k(t) = \frac{1}{t}\int_0^t f_k\big(s(\tau)\big)\, d\tau \quad \text{(4.72)}$$

$$\text{first order } (\dot x = u):\ u^* = -u_{max} \frac{B}{\lVert B \rVert} \quad \text{(4.73)} \qquad \text{second order } (\ddot x = u):\ u^* = -u_{max} \frac{c\, v + B}{\lVert c\, v + B \rVert} \quad \text{(4.76)}$$

| Fact | Source |
|---|---|
| SMC is for the Fourier metric and for first-order and second-order integrators. | Page 67 |
| The cost is the time derivative of the metric at the end of a short horizon. The horizon goes to zero. | Equation (4.71), pages 67-68 |
| `phi_k` has a recursive update, so the cost of a step does not grow with time. | Equation (4.77), page 68 |
| Second view: the law minimizes the part of the second time derivative that depends on the dynamics. | Pages 68-69 |
| The same derivation gives a closed-form law for the kernel metric. | Equations (4.78) to (4.80), pages 69-70 |
| The cosine basis gives zero-Neumann walls: the robot stays inside the rectangle. | Page 72 |
| SMC can make spurious repulsive forces where the coverage error is negative. | Page 72 |
| Equation (4.74) prints `phi_k(s(t))`. The text and (4.72) define `phi_k(t)`. We use `phi_k(t)`. | Page 68; our reading |

### 4.2 Trajectory optimization with iLQR

Plain words: take a complete path. Compute for each point how the metric changes if the point moves.
Solve one LQR problem for the best small change of all controls. Repeat.

$$\dot z = A(t) z + B(t) v,\quad A = \nabla_s f,\ B = \nabla_u f \quad \text{(4.49), (4.50)}$$

$$v^* = \arg\min_v \int_0^T a(t)^\top z + b(t)^\top v + \lVert z \rVert_Q^2 + \lVert v \rVert_R^2 \, dt \quad \text{(4.54)} \qquad a(t) = \frac{2}{T} \sum_k \lambda_k (\phi_k - c_k) \nabla f_k\big(s(t)\big) \quad \text{(4.56)}$$

| Fact | Source |
|---|---|
| The ergodic metric is not a time integral of a running cost, so the standard iLQR cost does not fit. | Page 62 |
| The directional derivative of the metric still exists; it gives `a(t)`. | Equation (4.55), page 62 |
| `Q` and `R` are user parameters that regulate the size of the step. | Page 61 |
| The Riccati equation solves (4.54). The result is a descent direction for the controls. | Page 61 |
| Step size: fixed and small, or a backtracking line search. | Pages 61-62 |
| The same LQR problem serves the kernel (4.57), MMD (4.58), KL (4.59) and Sinkhorn metrics. | Page 63 |
| The iteration is equal to flow matching under dynamics constraints. | Equations (4.60) to (4.70), pages 64-67 |

### 4.3 Heat equation driven area coverage (HEDAC)

Plain words: put heat where visits are missing. Let it spread in the free space. Walk uphill.

$$e(x, t) = (K_\sigma * q)(x) - c_\sigma(x, t) \quad \text{(4.83)} \qquad c_\sigma(x, t) = \frac{1}{N t} \sum_{i=1}^{N} \int_0^t K_\sigma\big(x - s_i(\tau)\big)\, d\tau \quad \text{(4.85)}$$

$$k \Delta \psi - \psi + \mu = 0 \quad \text{(4.87)} \qquad \mu = \max(e, 0)^2 \quad \text{(4.88)} \qquad \mu = q \exp(-c_\sigma) \quad \text{(4.89)} \qquad n \cdot \nabla \psi = 0 \text{ on walls} \quad \text{(4.90)}$$

| Fact | Source |
|---|---|
| `k` sets how far the heat spreads: one parameter for global or local behavior. | Page 72 |
| Both source terms are not negative, so over-covered regions do not repel the robot. | Page 72 |
| The cosine functions of SMC are eigenfunctions of the Laplacian on a rectangle. This links SMC and HEDAC. | Page 72 |
| Finite differences give a sparse linear system. Factorize the matrix once (LU), then solve at each step. | Equations (4.91) to (4.95), page 73 |
| Holes in the domain with the same wall condition act as obstacles. | Page 74 |
| The paper recommends finite elements for curved walls. | Equations (4.96) to (4.101), pages 74-75 |
| HEDAC fits first-order dynamics best; other robots need a tracking layer. | Page 77 |
| Sign: (4.86) prints `s' = -grad psi`. With (4.87), `psi` is largest where coverage is missing. | Page 71; our reading |
| The notebook code moves along `+grad psi` (cell 7). Our test confirms that `+grad psi` lowers the metric. | `hedac_ergodic_control.ipynb` cell 7; `test_hedac_moves_up_the_potential` |

### 4.4 The kernel ergodic metric

Plain words: replace the cosines by a bump function between pairs of path points.
One term pushes the path points apart. One term pulls them to places where `q` is high.

$$D(P_s, Q) = \frac{1}{T^2} \int_0^T\!\!\int_0^T K\big(s(t), s(t')\big)\, dt\, dt' - \frac{2}{T} \int_0^T q\big(s(t)\big)\, dt \quad \text{(4.11)} \qquad K_{\alpha,\theta}(x, x') = \alpha \exp\Big(-\frac{\lVert x - x' \rVert^2}{\theta}\Big) \quad \text{(4.12)}$$

| Fact | Source |
|---|---|
| It comes from the squared L2 distance with the Dirac delta relaxed to a kernel. | Equations (4.8) to (4.11), pages 47-48 |
| First term alone: uniform coverage. Second term alone: the path sits on the maxima of `q`. | Pages 48-49, Figure 4.3 |
| No space integral: linear in the dimension, quadratic in the horizon. | Page 48 |
| It needs a differentiable and normalized density, and it is more open to local maxima. | Page 49 |
| Kernels extend to SO(3) and SE(3) with one derivation. | Page 49 |
| iLQR gradient for this metric. | Equation (4.57), page 63 |
| MMD is the same form for a target given as samples. | Equations (4.21) to (4.23), page 52 |

### 4.5 The Lie-group version

Plain words: a rotation has no x and y. A kernel needs only a distance between two rotations.

| Fact | Source |
|---|---|
| Fourier methods need a rectangle; end-effector poses live on Lie groups such as SO(3) and SE(3). | Pages 93, 96 |
| The kernel metric handles Lie groups; the paper reports orders of magnitude less compute than spectral methods. | Section 5.4.2, page 96 |
| MMD works from samples on any domain, with lower efficiency than the kernel metric. | Page 96 |
| A tensor-train form extends the Fourier metric to end-effector poses. | Page 96 (Shetty et al., 2022) |
| Section 5.4.2 has no equation. The notebook is the only place that shows the SO(3) formulas. | `kernel_ergodic_control_SO3.ipynb` cells 5 to 9 |
| Notebook: first-order dynamics on SO(3), a two-mode Gaussian target, 600 steps of 0.05 s, iLQR from `lqrax`. | Cells 4, 5, 9 |
| Laplace-Beltrami eigenfunctions extend the spectral methods to meshes and point clouds. | Section 5.4.1, pages 94-95 |

### 4.6 How the paper chooses a method

| Method | Good for | Weak point | Source |
|---|---|---|---|
| NLP, (4.48) | Constraints, highly nonlinear systems, ergodicity as a constraint | Cost, initialization, local optima | Pages 75-76 |
| iLQR | Full horizon with feasible dynamics, few iterations | Needs smooth dynamics; hard constraints | Page 76 |
| SMC | Fast online control with little compute | No horizon; integrator dynamics only | Pages 76-77 |
| HEDAC | Online coverage, irregular walls, obstacles, moving targets | Cost grows with grid size and dimension; first-order dynamics | Page 77 |

## 5. The link to controlled diffusion and robot learning

| Claim of the paper | Source |
|---|---|
| Diffusion learning turns a simple distribution into a complex one by iteration. Controlled diffusion does the same to a robot trajectory. | Pages 7, 26; Figure 3.1, page 30 |
| Two views: generate the trajectory step by step, or refine the whole trajectory. | Pages 30-31 |
| Robot data is sequential and correlated, so it breaks the i.i.d. assumption of learning methods. | Page 6 |
| A higher sampling rate on the same path adds redundant points; it does not fix the statistics. | Pages 19-20, Figure 2.9 |
| Ergodicity gives three invariances: no enumeration of states, no fixed order, same form for many robots. | Pages 31-32 |
| Ergodic search is not myopic: more time where information is dense, some time everywhere. | Page 32 |
| Time averages along an ergodic trajectory equal averages over samples of `q` (Birkhoff). | Equation (3.14), page 33 |
| Ergodicity alone does not make far samples independent; that needs mixing. | Remark 3.3, page 29 |
| PAC-Bayes bounds assume i.i.d. data, (7.21). Ergodicity makes the empirical risk converge to the population risk, (7.29). | Pages 137, 139-140 |
| Ergodicity does not remove the dependence of consecutive samples. | Page 139 |
| Perception learning: a CVAE gives an entropy map; ergodic control covers it; reported gains over random walk and greedy. | Pages 140-142 |
| Reinforcement learning: MaxDiff RL rewards `log det C[s]`, the local spread of the state trajectory. | Equation (8.24), page 152 |
| The maximum-entropy state process is an ergodic Markov chain; gradient covariance decays with time distance. | Equations (8.36), (8.39), pages 155-157 |
| Ergodic control sets the stationary distribution explicitly. MaxDiff RL sets it through reward and temperature. | Page 157 |
| iLQR for ergodic control equals flow matching under dynamics constraints. | Pages 64-67 |
| Third view of control as inference: the density of the state evolves linearly (Liouville, Koopman). | Equations (3.18), (3.25), pages 34-37 |

Our reading: the paper proves the long-run match of statistics, not independence of nearby samples.
Our experiment E1 shows the size of the gap.
The lesson compares each path with the metric of the same number of independent samples.

## 6. Limits

| Limit | Source |
|---|---|
| Convergence is weak convergence of measures, not pointwise convergence of densities. | Remark 3.2, page 29 |
| Full ergodicity needs infinite time. For a time or energy budget, use the metric as a constraint. | Pages 89-90, equation (5.22) |
| Fourier metric: rectangles only, and exponential cost in the dimension. | Table 4.1 page 43; page 93 |
| Kernel methods: quadratic cost in the horizon, a problem for long runs. | Pages 48, 164 |
| SMC: not optimal over a horizon; spurious repulsion; integrators only. | Pages 72, 77 |
| iLQR and NLP: local optima; many local minima with equal ergodicity exist. | Pages 76, 83 |
| Ergodic controllers can drive into unsafe states. A safety filter (5.3), (5.4) costs ergodicity. | Pages 81-82 |
| Disturbances can prevent coverage in a time limit. | Page 84 |
| Do not use it when the order of actions decides success (assembly, handoff, deadlines). | Section 5.6, pages 101-103 |
| The paper does not say where the target distribution comes from; it names this an open challenge. | Section 9.1, pages 159-161 |
| A good match to `q` does not show that `q` is the best data distribution for learning. | Page 160 |

## 7. Method table: paper, notebook, cost, our code

`K`: coefficients for each dimension. `T`: time steps. `n`: free grid cells. "Ours": [`fundamentals/ergodic_control/`](../../fundamentals/ergodic_control/).

| Method | Equations, pages | Notebook, cells | Cost and assumptions | Our code |
|---|---|---|---|---|
| Fourier ergodic metric | (4.1) to (4.7), pages 44-45 | `ergodic_metric.ipynb`, 2 to 15 | `O(T K^d)`; rectangle; target as grid, density or samples | `metric.py` `FourierBasis`; 13 tests |
| SMC, first-order integrator | (4.73), (4.74), (4.77), pages 67-68 | `smc_ergodic_control.ipynb`, 3 and 6 | `O(K^d)` for each step; bounded speed; no horizon | `smc.py` `SmcController` |
| SMC, second-order integrator | (4.75), (4.76), page 68 | none (the notebook has first order only) | Same; weight `c` needs tuning | `smc.py`; sweep of `c` in experiment E5 |
| SMC, differential drive | none (page 77 asks for "additional techniques") | none | Heading law, no proof | `systems.py` `LimeDiffDrive.steer` (ours) |
| iLQR with the Fourier metric | (4.49) to (4.56), pages 60-62 | `ilqr_ergodic_control.ipynb`, 2 to 11 | One LQR solve for each iteration, `O(T)`; smooth dynamics; local optimum | `trajopt.py` `ergodic_ilqr`; LQR solver from `fundamentals/closed_loop/lqr.py` |
| iLQR for a differential-drive robot | Same equations | `ilqr_ergodic_control.ipynb`, 12 to 16 | Same; sensitive to the first guess | `trajopt.py` with `LimeDiffDrive` |
| HEDAC, finite differences | (4.82) to (4.95), pages 70-73 | `hedac_ergodic_control.ipynb`, 3, 6, 7 | One sparse LU factorization, one solve for each step; first-order dynamics | `hedac.py` `Hedac`; obstacles from the Lime occupancy grid |
| HEDAC, finite elements | (4.96) to (4.101), pages 74-75 | none | Mesh and FEM solver | Not implemented |
| Kernel ergodic metric | (4.8) to (4.12), (4.57), pages 47-49, 63 | `kernel_ergodic_control.ipynb`, 2 to 11 | `O(T^2 d)`; normalized differentiable density | Not implemented; the notebook runs |
| Kernel metric on SO(3) | Section 5.4.2, page 96 (no equation) | `kernel_ergodic_control_SO3.ipynb`, 5 to 9 | JAX, jaxlie, lqrax | Not implemented; the notebook runs |
| MMD, KL with Stein gradient, Sinkhorn | (4.21), (4.35), (4.47), pages 50-59 | none | See Table 4.1 | Not implemented |
| Nonlinear programming | (4.48), page 60 | none | General solver; explicit constraints | Not implemented |
| Safety, robustness, time and energy, multi-agent | Chapter 5, pages 81-101 | none | - | Not implemented |

Numbers of the notebooks (facts about their setup, read from the cells):

| Notebook | Setup |
|---|---|
| `smc_ergodic_control.ipynb` | Unit square, 20 coefficients for each dimension, steps of 0.01 s, 10,000 steps, speed 0.2 m/s (cells 5, 6) |
| `ilqr_ergodic_control.ipynb` | Steps of 0.1 s, 100 steps, 100 iterations with a small step. First guess: a spiral (cells 8, 11). |
| `ilqr_ergodic_control.ipynb`, differential drive | First guess: constant speed 0.2 and turn rate 1.2 (cell 14) |
| `hedac_ergodic_control.ipynb` | Grid 100 x 100, `k` = 0.001, agent radius 0.05 m. Steps of 0.01 s, 5,000 steps. Target from an image (cells 5, 7). |
| `kernel_ergodic_control_SO3.ipynb` | Steps of 0.05 s, 600 steps, two-mode Gaussian target on SO(3) (cells 4, 9) |

## 8. Run report of the sandbox

Runner: [`fundamentals/ergodic_control/verify_upstream.py`](../../fundamentals/ergodic_control/verify_upstream.py) (nbclient, no change of the notebooks).
Environment: uv environment `/data/dust/group/it/crystalsfirst/aytac/ergodic/venv` (Python 3.12, outside the repository).
Output: `/data/dust/group/it/crystalsfirst/aytac/ergodic/runs/upstream_<job>/` (executed copies and `report.json`).

| Notebook | Job 26015262, node `max-wn155` | Runtime | Needs |
|---|---|---:|---|
| `ergodic_metric.ipynb` | pass, 11/11 code cells | 2.2 s | NumPy, SciPy, Matplotlib |
| `smc_ergodic_control.ipynb` | pass, 7/7 | 52.7 s | ffmpeg for the video of cell 9 |
| `ilqr_ergodic_control.ipynb` | pass, 12/12 | 10.5 s | tqdm |
| `hedac_ergodic_control.ipynb` | pass, 8/8 | 37.9 s | Network: cell 5 loads `airplane.png` from `raw.githubusercontent.com`; plotly; ffmpeg |
| `kernel_ergodic_control.ipynb` | pass, 9/9 | 10.8 s | JAX on CPU |
| `kernel_ergodic_control_SO3.ipynb` | pass, 8/8 | 15.4 s | JAX, jaxlie, lqrax, plotly |

| Problem in the first run (login node) | First error | Fix |
|---|---|---|
| No ffmpeg on the node | `smc` cell 9 and `hedac` cell 10: `RuntimeError: Requested MovieWriter (ffmpeg) not available` | Package `imageio-ffmpeg`; link its binary as `venv/bin/ffmpeg` |
| matplotlib 3.11.2 | `hedac` cell 9: `ValueError: Invalid value of type 'builtins.tuple' received for the 'color' property of scatter.line` | Install `matplotlib<3.11` (3.10.9) |

The sandbox has no requirements file. The table above is the tested set of packages.
The image `airplane.png` is also in the clone (`notebooks/target_object_images/`), but cell 5 loads it from the network.

## 9. What we measured with our code

Source: Slurm job 26015262 (2026-11-28), file [`ergodic_results.json`](../../fundamentals/ergodic_control/figures/ergodic_results.json).
The file holds the statistics of 710 runs. The paths of the figures are in `ergodic_results.paths.npz`.
The lesson README has all tables. Metric: Fourier metric times the room area, 100 coefficients.

| Experiment | Result (mean +- std) |
|---|---|
| E0, independent samples | The metric falls as `1/N`: slope -1.05 in a log-log plot (10 seeds). |
| E1, empty 6 m x 5 m room, 180 s, 10 seeds, single integrator | SMC 0.0057 +- 0.0037; HEDAC 0.0056 +- 0.0049; iLQR 0.0007 +- 0.0004 |
| E1, baselines, single integrator | Lawnmower 0.308 +- 0.124; random walk 0.451 +- 0.340; greedy peak 0.512 +- 0.159 |
| E1, Lime differential drive | SMC 0.0076 +- 0.0063; HEDAC 0.0074 +- 0.0107; iLQR 0.0100 +- 0.0112; iLQR with SMC start 0.0029 +- 0.0028 |
| E1, paired on the seed | Each ergodic method is below each baseline in 10 of 10 seeds. Both integrators: iLQR is below SMC in 10 of 10 seeds. |
| E1, compute | SMC: 0.04 ms for each step. HEDAC: 1.2 ms for each step. iLQR: 3.7 s to 6.8 s for each plan. |
| E2, Lime room with obstacles, blocked steps | HEDAC 0.8 % (single integrator), 2.2 % (Lime); SMC 29.7 % and 20.3 % |
| E3, search, perfect sensor, 20 seeds: mean time to detect | HEDAC 51.3 +- 4.4 s; HEDAC with exp source 35.1 +- 7.4 s; lawnmower 88.4 +- 17.8 s |
| E3, search, detection rate 0.5 per second | HEDAC 72.6 +- 6.5 s; HEDAC with exp source 68.1 +- 11.0 s; lawnmower 150.7 +- 9.8 s |
| E3, perfect sensor, probability of a detection in 400 s | HEDAC 0.957; HEDAC with exp source 1.000; lawnmower 1.000 |

What the numbers say about the claims of the paper:

| Claim of the paper | Our evidence |
|---|---|
| SMC is orders of magnitude cheaper than trajectory optimization (page 76). | 0.03 s for a 180 s path against 3.8 s for one iLQR plan: a factor of about 100. |
| iLQR optimizes a fixed horizon; SMC does not (pages 76-77). | iLQR reaches a metric 8 times lower than SMC at 180 s. |
| iLQR is sensitive to local optima (pages 76, 83). | The Lime with a simple first guess: 0.0100 +- 0.0112. With an SMC first guess: 0.0029 +- 0.0028. |
| HEDAC handles internal obstacles; SMC needs a rectangle (pages 72, 77). | Blocked steps 0.8 % against 29.7 %. |
| Ergodic search is not myopic and covers each region in the limit (page 32). | HEDAC finds the object sooner than the lawnmower in 20 of 20 seeds. It still has 4.3 % of the belief unseen after 400 s. |
| An ergodic path equals independent samples in its statistics (page 33). | SMC after 900 steps: 0.0057. 900 independent samples: 0.0011. The gap is a factor of 5. |

## 10. Origin of each part

| Part | Origin |
|---|---|
| Equations and page numbers of this digest | The paper PDF, read page by page |
| Cell numbers and setup numbers of the notebooks | The clone at commit `c8b7f60` |
| Code in `fundamentals/ergodic_control/` | Ours, from the equations. No notebook code (GPL-3.0). |
| Analogies, the normalized metric, the `1/N` reference, the differential-drive law, the search model | Ours |
| Reading of the sign of (4.86) and of the argument of (4.74) | Ours; the sign has a test |

## 11. Not done

| Item | State |
|---|---|
| Kernel, MMD, KL and Sinkhorn metrics; SO(3); NLP; FEM; chapter 5 extensions | Not implemented by us |
| Chapters 7 and 8 (CVAE data collection, MaxDiff RL) | Read and summarized in section 5. No code. |
| Isaac Sim or MuJoCo run of the Lime | Not done. The lesson uses a kinematic model with the `lime_lab` limits. |
| Arm end-effector coverage | Not done |
| Number-for-number comparison of our controllers with the notebook outputs | Not done |
