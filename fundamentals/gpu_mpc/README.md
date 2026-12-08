# Lesson: MPC on the GPU with Preconditioned Conjugate Gradient (`fundamentals/gpu_mpc/`)

Source of the method: the MPCGPU paper of Adabag, Atal, Gerard and Plancher (ICRA 2024).
Its title is "MPCGPU: Real-Time Nonlinear Model Predictive Control through Preconditioned Conjugate Gradient on the GPU", [arXiv 2309.08079](https://arxiv.org/abs/2309.08079), version 3.
Source of the code: `A2R-Lab/MPCGPU`, commit `3a55f78` (2026-10-12), MIT license, in the submodule [`third_party/MPCGPU`](https://github.com/A2R-Lab/MPCGPU/tree/3a55f78f1c942b81130347290e4150591144ee22).
Source of the preconditioner: Bu and Plancher, [arXiv 2309.06427](https://arxiv.org/abs/2309.06427), version 2.
Its title is "Symmetric Stair Preconditioning of Linear Systems for Parallel Trajectory Optimization".
Digest of the source: `third_party/_digests/MPCGPU.md`.
Lesson before this one: [`fundamentals/iterative_mpc/README.md`](../iterative_mpc/README.md). This lesson solves the car problem of that lesson again.
"The paper" in this lesson means the MPCGPU paper. "Upstream" means the source repository at the commit above.

## 1. Overview

### 1.1 One-page summary

A model predictive controller solves one optimization problem in each control cycle.
Most of the time goes into one linear system. The usual tool is a sparse factorization on the CPU.
A factorization runs step after step, so many cores do not help much.

MPCGPU changes the linear algebra so that a GPU can do it.
It removes the step from the system and keeps only the multipliers. One multiplier vector belongs to each knot.
That smaller system has a chain form: each knot touches only its two neighbors.
Conjugate gradient solves it with products and sums only. Each knot computes its part at the same time.
A good preconditioner and a warm start keep the number of iterations small.

Analogy (ours): a long line of people must agree on a number.
Each person talks only to the two neighbors. All people talk at the same time, round after round.
A factorization is one clerk who walks down the line and back.
The clerk needs one walk. The line needs many rounds, but each round is short, and all people work.

The lesson has seven stages. Stages 1 to 6 are NumPy code that we wrote from the equations.
Stage 7 and section 13 use the upstream CUDA code on a real GPU.

| Stage | Idea | File | Paper and upstream |
|---|---|---|---|
| 1. One linear system | The best step and the model together are one system: the KKT system. | [`lq.py`](lq.py) | Equation 4, `include/common/kkt.cuh:29` |
| 2. Schur complement | Remove the step. Keep the multipliers. The matrix becomes a chain of blocks. | [`schur.py:105`](schur.py) | Equations 5 to 7, `include/pcg/linsys_setup.cuh:141` |
| 3. Conjugate gradient | Solve with products and sums only. | [`pcg.py:56`](pcg.py) | Algorithm 1, `GBD-PCG/include/pcg.cuh:79` |
| 4. Preconditioner | A cheap copy of the inverse halves the iterations. | [`pcg.py:42`](pcg.py) | Equation 8, `include/pcg/linsys_setup.cuh:11` |
| 5. Way back | Compute the step from the multipliers. Try eight step sizes. | [`schur.py:133`](schur.py), [`car.py:100`](car.py) | Section IV-C, `include/common/dz.cuh:5` |
| 6. The car | The car of the last lesson, without a QP solver. | [`car.py`](car.py) | none |
| 7. The GPU | One CUDA block for each knot. One wait for each solver step. | none | Algorithm 2, `include/common/sqp.cuh:75` |

Measured on 2026-12-08. The NumPy numbers come from [`figures/gpu_mpc_results.json`](figures/gpu_mpc_results.json).
The GPU numbers come from [`figures/mpcgpu_upstream_results.json`](figures/mpcgpu_upstream_results.json), Slurm job 26171347, host `node-907f`.
Section 14 has all tables.

| Question | Answer |
|---|---|
| Does the chain system give the same step as the full system? | Yes. Largest difference `1.6e-15` for the car problem. |
| Does our code build the same matrix as the GPU? | Yes. Largest relative difference `9.2e-8` for one system of the arm task. |
| How many iterations does plain CG need for the car? | 126 for 156 unknowns, to a residual of `1e-6`. |
| What does the block-Jacobi preconditioner save? | 126 becomes 71. |
| What does the symmetric stair preconditioner save? | 71 becomes 36. The same factor of 2 holds for all three test systems. |
| What does a warm start save? | Inside one cycle: 34 becomes 16. After a shift of the plan: 34 becomes 31. |
| What does a warm start save on the arm task? | The GPU start value needs 13 iterations. A zero start needs 168, above the limit of 167. |
| Is the result of the GPU an exact solve? | No. At the stop the residual is 19 % and the error is 2.3 %. |
| Is the car step the same as the QP step of the last lesson? | Yes, without limits: difference `1e-10`. With limits the plans differ. |
| How fast is the GPU solve? | 64 knots, A100: 25 microseconds median for PCG, 272 for QDLDL on the CPU. |

![The car lap, and the CG iterations for each preconditioner](figures/06_car_lap.png)

### 1.2 Quick reference

| Component | What it does | Our code | Upstream code |
|---|---|---|---|
| Horizon problem | Holds cost blocks, model blocks and defects of one solver step | [`lq.py:27`](lq.py) `LqProblem` | `include/common/kkt.cuh:29` `generate_kkt_submatrices` |
| KKT system | Dense reference solve for step and multipliers | [`lq.py:98`](lq.py) `solve_kkt_dense` | none: upstream never builds it |
| Schur system | Builds the block rows of the multiplier system | [`schur.py:105`](schur.py) `schur_system` | `include/pcg/linsys_setup.cuh:141`, kernel at `:583` |
| Chain matrix | Stores three blocks for each knot and multiplies | [`schur.py:27`](schur.py) `BlockTridiagonal` | `GBD-PCG/include/utils.cuh:64` `bdmv` |
| Preconditioner | Builds block Jacobi and symmetric stair | [`pcg.py:36`](pcg.py), [`pcg.py:42`](pcg.py) | `include/pcg/linsys_setup.cuh:11` `complete_SS_Pinv_blockrow` |
| CG loop | Solves the multiplier system | [`pcg.py:56`](pcg.py) `pcg` | `GBD-PCG/include/pcg.cuh:79`, loop at `:220` |
| Stop rule | Ends the loop on `eta` or on the residual | [`pcg.py:80`](pcg.py) | `GBD-PCG/include/pcg.cuh:318` |
| Way back | Computes the step from the multipliers | [`schur.py:133`](schur.py) `recover_step` | `include/common/dz.cuh:5` `compute_dz_kernel` |
| Line search | Tries eight step sizes on a merit function | [`car.py:100`](car.py) `line_search` | `include/common/merit.cuh:23`, pick at `include/common/sqp.cuh:293` |
| Solver step | Chains the parts and adapts the regularization | [`car.py:161`](car.py) `PcgMpc.solve` | `include/common/sqp.cuh:75` `sqpSolve` |
| Control loop | Solves, simulates, shifts the plan | [`car.py:227`](car.py) `run_lap` | `include/mpcsim.cuh:162` `simulateMPC` |
| CPU baseline | Factors the same Schur system on the CPU | `numpy.linalg.solve` in the tests | `include/qdldl/sqp.cuh:28` `QdldlBackend` |
| GPU fixture | Reads one real system that the GPU wrote | [`fixture.py:77`](fixture.py) `load` | `include/common/sqp.cuh:237`, flag `-DDUMP_KKT` |
| Result collector | Reads the output of the upstream programs | [`upstream_results.py:86`](upstream_results.py) | `examples/icra_pick_place.cu` |

### 1.3 Source rule

Upstream has the MIT license (`third_party/MPCGPU/LICENSE`).
We wrote each file of this lesson from the equations of the two papers. The lesson holds no upstream file.
The file [`data/iiwa_schur_n64.npz`](data/iiwa_schur_n64.npz) holds numbers that an upstream program wrote on our GPU.
Each statement about upstream names a file and a line of commit `3a55f78`.
Each number has one of four sources: the paper, a results file, a test or a named Slurm log.
Section 18 lists what is from the paper, from upstream and from us.

## 2. Terms

### 2.1 Words

| Term | Meaning in this lesson |
|---|---|
| Knot | One point in time of the plan. A horizon with N steps has N+1 knots. Upstream counts knots. |
| Guess | The states and inputs that the solver has before a step |
| Step | The change of the guess that one solve computes |
| Defect | How far the guess breaks the model at one knot |
| Multiplier | The price of one model equation. One vector for each knot. |
| KKT system | The linear system for step and multipliers together |
| Schur system | The linear system for the multipliers only |
| Block row | The rows of the Schur system that belong to one knot |
| Preconditioner | A cheap matrix near the inverse of the Schur matrix |
| Cold start | CG starts from zero |
| Warm start | CG starts from the multipliers of the last solve |
| Merit | One number for a trial: cost plus a price for defects |
| Cycle | One control period: measure, plan, apply the first input |
| Solver step | One linear system and one line search. A cycle can hold several. |

### 2.2 Symbols

| Symbol | Meaning | Size for the car | Size for the arm |
|---|---|---|---|
| $`N`$ | steps of the horizon | 25 | 63 |
| $`n`$ | size of one state | 6 | 14 |
| $`m`$ | size of one input | 2 | 7 |
| $`\delta z`$ | step: all state and input changes | 206 | 1,337 |
| $`\lambda`$ | multipliers | 156 | 896 |
| $`G`$ | cost blocks $`Q_0, R_0, \dots, Q_N`$ on the diagonal | 206 x 206 | 1,337 x 1,337 |
| $`C`$ | model blocks: identity, $`-A_k`$, $`-B_k`$ | 156 x 206 | 896 x 1,337 |
| $`g`$, $`c`$ | cost gradient and defects of the guess | 206, 156 | 1,337, 896 |
| $`M`$ | Schur matrix $`C G^{-1} C^T`$ | 156 x 156 | 896 x 896 |
| $`b`$ | right side $`C G^{-1} g - c`$ | 156 | 896 |
| $`\theta_k`$, $`\phi_k`$ | diagonal block and neighbor block of $`M`$ | 6 x 6 | 14 x 14 |
| $`P`$ | preconditioner. The paper writes $`\Phi^{-1}`$. | 156 x 156 | 896 x 896 |
| $`\eta`$ | $`r^T P r`$, the number that the CG loop tests | 1 | 1 |
| $`\rho`$ | regularization that upstream adds to the cost blocks | none | `1e-3` to 10 |

The paper writes $`S = -M`$ and $`\gamma = -b`$. Both forms have the same solution $`\lambda`$.
We keep the positive matrix $`M`$, because CG needs a positive definite matrix.

### 2.3 Abbreviations

| Short form | Long form |
|---|---|
| MPC, NMPC | model predictive control, nonlinear MPC |
| QP | quadratic program |
| SQP | sequential quadratic programming: solve a chain of QPs |
| KKT | Karush-Kuhn-Tucker, the conditions for the best point |
| CG, PCG | conjugate gradient, preconditioned CG |
| GBD-PCG | the PCG of the paper for block-tridiagonal systems on a full GPU grid |
| QDLDL | a sparse LDL factorization for the CPU, the baseline of the paper |
| CTE | cross-track error |

## 3. Core Architecture

One solver step of MPCGPU on the GPU. The numbers in brackets are upstream files and lines.

```mermaid
flowchart TD
    X["guess: states, inputs, multipliers<br/>on the GPU"] --> K
    subgraph PRE["kernel group 1: one CUDA block for each knot"]
        K["cost blocks, model blocks, defects<br/>(kkt.cuh:29)"] --> S["block rows of S and gamma,<br/>stair preconditioner<br/>(linsys_setup.cuh:583)"]
    end
    S --> P
    subgraph LIN["kernel group 2: one launch over the full grid"]
        P["GBD-PCG: products, sums,<br/>neighbor exchange<br/>(pcg.cuh:79)"]
    end
    P --> D
    subgraph POST["kernel group 3"]
        D["step from the multipliers<br/>(dz.cuh:5)"] --> M8["8 trials of the line search<br/>on 8 streams<br/>(merit.cuh:23)"]
    end
    M8 --> W["one wait of the CPU<br/>(sqp.cuh:287)"]
    W --> A{"a trial lowers<br/>the merit?"}
    A -- yes --> U["take the best step size,<br/>lower rho<br/>(sqp.cuh:318)"]
    A -- no --> R["raise rho, keep the guess<br/>(sqp.cuh:312)"]
    U --> X
    R --> X
```

The NumPy code of this lesson has the same parts, one function for each box.

```mermaid
flowchart LR
    A["car_problem<br/>car.py:43"] --> B["schur_system<br/>schur.py:105"]
    B --> C["symmetric_stair<br/>pcg.py:42"]
    C --> D["pcg<br/>pcg.py:56"]
    D --> E["recover_step<br/>schur.py:133"]
    E --> F["line_search<br/>car.py:100"]
    F --> G["apply_step<br/>car.py:86"]
    G -. "next solver step:<br/>multipliers as start value" .-> A
```

| Property | MPCGPU on the GPU | This lesson in NumPy |
|---|---|---|
| Number type | `float`, 32 bit | 64 bit; 32 bit in experiment E4 |
| Parallel unit | one CUDA block for each knot | one `einsum` over all knots |
| Stop rule of CG | $`\eta`$ below a tolerance | residual below `1e-6`; $`\eta`$ rule in E4 |
| Regularization | $`\rho`$ on the cost blocks, adapted in each step | none |
| Limits | none in the solve; optional barrier cost terms | none in the solve; the loop cuts the first input |
| Robot | Kuka iiwa14 arm, 14 states, 7 inputs | kinematic bicycle car, 6 states, 2 inputs |

## 4. Prerequisites

| Item | Value |
|---|---|
| NumPy lesson | The pixi environment `pora` of this repository: NumPy, SciPy, CVXPY, Matplotlib, pytest |
| Lesson before | [`fundamentals/iterative_mpc`](../iterative_mpc/README.md): the car model, the cost and the path |
| Upstream build | Linux, an NVIDIA GPU with cooperative launch, a CUDA toolkit with `nvcc`, CMake, Python 3.11 or newer |
| GPU that we used | NVIDIA A100 (compute capability 8.0) and Tesla V100 (7.0), CUDA 12.8 |
| Submodules | `git -C third_party/MPCGPU submodule update --init --recursive` |

## 5. Quickstart

Run each command in the root folder of the repository.

The tour of the method on the CPU, about 2 seconds:

```bash
pixi run --frozen -e pora python -m fundamentals.gpu_mpc.demo
```

The tests, about 40 seconds:

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc
```

All measurements and figures of the NumPy code, about 30 seconds:

```bash
pixi run --frozen -e pora python -m fundamentals.gpu_mpc.experiments
```

The upstream programs on a GPU, about 50 minutes for five horizons:

```bash
tools/submit.sh slurms/mpcgpu_demo.sh
```

Section 13 explains the GPU run step by step.

## 6. Stage 1: one linear system

The solver has a guess for the states and inputs of the horizon. The guess is not the best plan.
The solver asks one question: which change of the guess lowers the cost and keeps the model true?
For a quadratic cost and a linear model the answer is the solution of one linear system.

**Analogy (ours).** A group plans a hike with a budget.
Each person wants a different route: that is the cost. The budget is a rule that must hold: that is the model.
The group finds the best route and, with it, a price for the rule.
The price says how much better the route gets if the rule gives way a little.

**Equations.** The problem of one solver step, in changes of the guess (paper, section III-A, equation 3).

```math
\min_{\textcolor{#3078db}{\delta z}} \; \tfrac{1}{2}\, \textcolor{#3078db}{\delta z}^T \textcolor{#c05192}{G}\, \textcolor{#3078db}{\delta z} + \textcolor{#c05192}{g}^T \textcolor{#3078db}{\delta z} \qquad \text{subject to} \qquad \textcolor{#7d6cc4}{C}\, \textcolor{#3078db}{\delta z} + \textcolor{#bd601c}{c} = 0
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\delta z} &\quad \textcolor{#3078db}{\textbf{step}\text{: change of all states and inputs}}
\\ \textcolor{#c05192}{G} &\quad \textcolor{#c05192}{\textbf{cost blocks}\text{: one block for each knot}}
\\ \textcolor{#c05192}{g} &\quad \textcolor{#c05192}{\textbf{cost gradient}\text{: slope of the cost at the guess}}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{model blocks}\text{: the linear model of each step}}
\\ \textcolor{#bd601c}{c} &\quad \textcolor{#bd601c}{\textbf{defect}\text{: how far the guess breaks the model}}
\end{aligned}
```

The best step and the multipliers solve the KKT system (paper, equation 4).
The first row says that the cost slope and the prices are in balance. The second row is the model.

```math
\begin{bmatrix} \textcolor{#c05192}{G} & \textcolor{#7d6cc4}{C}^T \\ \textcolor{#7d6cc4}{C} & 0 \end{bmatrix} \begin{bmatrix} -\textcolor{#3078db}{\delta z} \\ \textcolor{#3078db}{\lambda} \end{bmatrix} = \begin{bmatrix} \textcolor{#c05192}{g} \\ \textcolor{#bd601c}{c} \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{G} &\quad \textcolor{#c05192}{\textbf{cost blocks}\text{: block diagonal, cheap to invert}}
\\ \textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{model blocks}\text{: each row touches two knots}}
\\ \textcolor{#3078db}{\delta z} &\quad \textcolor{#3078db}{\textbf{step}\text{: the first unknown}}
\\ \textcolor{#3078db}{\lambda} &\quad \textcolor{#3078db}{\textbf{multipliers}\text{: one price vector for each knot}}
\\ \textcolor{#bd601c}{c} &\quad \textcolor{#bd601c}{\textbf{defect}\text{: start state error, then one for each step}}
\end{aligned}
```

The order of the unknowns is $`z = (x_0, u_0, x_1, u_1, \dots, x_N)`$.
The defect of knot 0 is $`x_0`$ minus the measured state. The defect of knot $`k+1`$ is $`x_{k+1} - f(x_k, u_k)`$.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k "kkt or pack"
```

**Observe.** Experiment E1, [`experiments.py`](experiments.py) `e1_systems`, for the car problem with 25 steps.

| Quantity | Value |
|---|---:|
| Unknowns of the step | 206 |
| Unknowns of the multipliers | 156 |
| Size of the KKT matrix | 362 x 362 |
| Entries of the KKT matrix that are not zero | 1,370 of 131,044 |
| Smallest eigenvalue of the KKT matrix | -0.30 |
| Model error of the step from the dense solve | `2.1e-15` |

The KKT matrix is almost empty: 1 % of its entries are not zero.
It has negative eigenvalues. So CG cannot solve it. Stage 2 repairs that.

![Left: the KKT matrix. Right: the Schur matrix of the same problem.](figures/01_kkt_and_schur.png)

**Teach back.**

| Question | Answer |
|---|---|
| Why is the step not $`-G^{-1} g`$? | That step ignores the model. The term $`C^T \lambda`$ bends it back onto the model. |
| What does a large multiplier at one knot mean? | The model equation of that knot costs much. A small break there would lower the cost much. |
| Which second method confirms the dense solve? | The null-space method. Test `test_kkt_step_equals_null_space_solution`. |
| How large is the KKT system of the arm with 64 knots? | 2,233 unknowns: 1,337 for the step and 896 for the multipliers. |

**Gap check.**

| Gap | Fact |
|---|---|
| Limits | This system has equations only. A limit such as a largest steering angle is not in it. |
| Positive cost blocks | Each block of $`G`$ must be positive definite. Upstream adds $`\rho`$ to make it so. |
| One step | The system gives one step for one linear model. A nonlinear problem needs many steps. |

## 7. Stage 2: the Schur complement

The KKT system has two unknowns, the step and the multipliers.
$`G`$ is block diagonal, so its inverse is cheap: invert each small block.
Solve the first row for the step and put the result into the second row.
The multipliers stay as the only unknown.

**Analogy (ours).** Ten shops and one price for each shop.
Each shop sets its stock when it knows its own price and the price of the next shop.
So you first agree on the ten prices. Then each shop sets its stock alone.
The prices are the hard part. The stock is one small formula for each shop.

**Equations.** The Schur system and the way back (paper, equation 5, with $`M = -S`$ and $`b = -\gamma`$).

```math
\underbrace{\textcolor{#7d6cc4}{C}\, \textcolor{#c05192}{G^{-1}}\, \textcolor{#7d6cc4}{C}^T}_{\textcolor{#7d6cc4}{M}} \; \textcolor{#3078db}{\lambda} = \underbrace{\textcolor{#7d6cc4}{C}\, \textcolor{#c05192}{G^{-1}} g - c}_{\textcolor{#168874}{b}}, \qquad \textcolor{#3078db}{\delta z} = -\textcolor{#c05192}{G^{-1}} \left( g - \textcolor{#7d6cc4}{C}^T \textcolor{#3078db}{\lambda} \right)
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{C} &\quad \textcolor{#7d6cc4}{\textbf{model blocks}\text{: couple each knot to the next}}
\\ \textcolor{#c05192}{G^{-1}} &\quad \textcolor{#c05192}{\textbf{inverse cost blocks}\text{: one small inverse for each knot}}
\\ \textcolor{#7d6cc4}{M} &\quad \textcolor{#7d6cc4}{\textbf{Schur matrix}\text{: positive definite chain of blocks}}
\\ \textcolor{#3078db}{\lambda} &\quad \textcolor{#3078db}{\textbf{multipliers}\text{: the only unknown that stays}}
\\ \textcolor{#168874}{b} &\quad \textcolor{#168874}{\textbf{right side}\text{: what the multipliers must balance}}
\\ \textcolor{#3078db}{\delta z} &\quad \textcolor{#3078db}{\textbf{step}\text{: follows from the multipliers}}
\end{aligned}
```

$`M`$ has a chain form. Block row $`k+1`$ needs only the numbers of knots $`k`$ and $`k+1`$ (paper, equations 6 and 7).
So each knot can build its own block row, and no knot waits for another.

```math
\textcolor{#7d6cc4}{\theta_k} = \textcolor{#7d6cc4}{A_k}\, \textcolor{#c05192}{Q_k^{-1}}\, \textcolor{#7d6cc4}{A_k}^T + \textcolor{#7d6cc4}{B_k}\, \textcolor{#c05192}{R_k^{-1}}\, \textcolor{#7d6cc4}{B_k}^T + \textcolor{#c05192}{Q_{k+1}^{-1}}, \qquad \textcolor{#7d6cc4}{\phi_k} = -\textcolor{#7d6cc4}{A_k}\, \textcolor{#c05192}{Q_k^{-1}}
```

```math
% legend
\begin{aligned}
\textcolor{#7d6cc4}{\theta_k} &\quad \textcolor{#7d6cc4}{\textbf{diagonal block}\text{: block } (k+1, k+1) \text{ of } M}
\\ \textcolor{#7d6cc4}{A_k} &\quad \textcolor{#7d6cc4}{\textbf{state matrix}\text{: next state against this state}}
\\ \textcolor{#c05192}{Q_k^{-1}} &\quad \textcolor{#c05192}{\textbf{inverse state cost}\text{: of knot } k}
\\ \textcolor{#7d6cc4}{B_k} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: next state against this input}}
\\ \textcolor{#c05192}{R_k^{-1}} &\quad \textcolor{#c05192}{\textbf{inverse input cost}\text{: of step } k}
\\ \textcolor{#7d6cc4}{\phi_k} &\quad \textcolor{#7d6cc4}{\textbf{neighbor block}\text{: block } (k+1, k) \text{ of } M}
\end{aligned}
```

Block $`(0, 0)`$ of $`M`$ is $`Q_0^{-1}`$. The block above the diagonal is the transpose of the block below it.
Upstream stores three blocks for each knot: left, middle, right (`GBD-PCG/include/utils.cuh:64`).
Our class `BlockTridiagonal` uses the same storage in its `strips` array.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k "schur or matvec or regularization or fixture_our_schur"
```

**Observe.** Experiment E1 and the fixture tests.

| Quantity | Value |
|---|---:|
| Size of the Schur matrix of the car | 156 x 156 |
| Entries that are not zero | 1,208 of 24,336 |
| Smallest eigenvalue | `4.0e-4` (positive) |
| Largest difference between the step of the Schur path and of the KKT solve | `1.6e-15` |
| Our blocks against the dense definition $`C G^{-1} C^T`$ | below `1e-12` (test) |
| Our diagonal blocks against the blocks that the GPU wrote, arm task | `9.2e-8` relative |

The last row is the strongest check of this lesson.
The GPU wrote its matrix $`S`$ for one solve of the arm task into a file.
Our formula gives the same blocks to 7 digits, which is the limit of 32-bit numbers.

**Teach back.**

| Question | Answer |
|---|---|
| Why is $`M`$ positive definite when the KKT matrix is not? | $`M = C G^{-1} C^T`$ with a positive $`G^{-1}`$ and a $`C`$ of full row rank. |
| Why does block row $`k+1`$ touch only two knots? | Model equation $`k+1`$ holds only $`x_k`$, $`u_k`$ and $`x_{k+1}`$. |
| What must the cost have for this to work? | One block for each knot. A cost that couples two knots breaks the block form of $`G`$. |
| How much smaller is the system? | Car: 156 unknowns in place of 362. Arm: 896 in place of 2,233. |

**Gap check.**

| Gap | Fact |
|---|---|
| File name | Upstream writes `mpc_G.bin`. The file holds $`G^{-1}`$, because the code inverts in place first. We found that by test. |
| Signs | Upstream stores $`-\theta`$ and $`-\phi`$ and a negative preconditioner. The two signs cancel in the CG step size. |
| Regularization | Upstream adds $`\rho`$ to the cost blocks before the inverse (`linsys_setup.cuh:328` to `:335`). The fixture holds the result. |
| Symmetry | Rounding makes $`\theta`$ a little asymmetric. Upstream and we average it with its transpose. |

## 8. Stage 3: conjugate gradient

A factorization changes the matrix. Conjugate gradient never does.
It needs only the product of the matrix with a vector, and two sums over all numbers.
The product has the chain form: each knot reads its own vector block and the blocks of its two neighbors.
So all knots compute at the same time. This is the reason for the whole method.

**Analogy (ours).** You search the lowest point of a long valley in fog.
A simple walker goes straight downhill and zigzags between the walls.
CG remembers its last direction. Each new direction keeps what the old ones won.
So it never has to repair an old direction.

**Equations.** One iteration of the loop (paper, algorithm 1). $`P`$ is the preconditioner of stage 4. Without it, $`P`$ is the identity.

```math
\begin{aligned}
\textcolor{#c05192}{\alpha} &= \frac{\textcolor{#bd601c}{\eta}}{\textcolor{#3078db}{p}^T M \textcolor{#3078db}{p}}, \qquad & \textcolor{#3078db}{\lambda} &\leftarrow \textcolor{#3078db}{\lambda} + \textcolor{#c05192}{\alpha}\, \textcolor{#3078db}{p}, \qquad & \textcolor{#bd601c}{r} &\leftarrow \textcolor{#bd601c}{r} - \textcolor{#c05192}{\alpha}\, M \textcolor{#3078db}{p}
\\ \textcolor{#bd601c}{\eta'} &= \textcolor{#bd601c}{r}^T \textcolor{#c05192}{P}\, \textcolor{#bd601c}{r}, \qquad & \textcolor{#3078db}{p} &\leftarrow \textcolor{#c05192}{P}\, \textcolor{#bd601c}{r} + \frac{\textcolor{#bd601c}{\eta'}}{\textcolor{#bd601c}{\eta}}\, \textcolor{#3078db}{p}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{step size}\text{: how far to go along } p}
\\ \textcolor{#bd601c}{\eta} &\quad \textcolor{#bd601c}{\textbf{size of the residual}\text{: the loop tests it}}
\\ \textcolor{#3078db}{p} &\quad \textcolor{#3078db}{\textbf{search direction}\text{: new slope plus old direction}}
\\ \textcolor{#3078db}{\lambda} &\quad \textcolor{#3078db}{\textbf{multipliers}\text{: the present answer}}
\\ \textcolor{#bd601c}{r} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: } b - M\lambda \text{, what is still wrong}}
\\ \textcolor{#c05192}{P} &\quad \textcolor{#c05192}{\textbf{preconditioner}\text{: cheap copy of the inverse}}
\end{aligned}
```

The speed of CG depends on the spread of the eigenvalues of $`P M`$.
The spread $`\kappa`$ is the largest eigenvalue divided by the smallest.
The error falls at least by a fixed factor in each iteration (Nocedal and Wright, Numerical Optimization, 2006, chapter 5).

```math
\| \textcolor{#bd601c}{e_i} \|_M \;\le\; 2 \left( \frac{\sqrt{\textcolor{#7d6cc4}{\kappa}} - 1}{\sqrt{\textcolor{#7d6cc4}{\kappa}} + 1} \right)^{\textcolor{#7d6cc4}{i}} \| \textcolor{#bd601c}{e_0} \|_M
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{e_i} &\quad \textcolor{#bd601c}{\textbf{error}\text{: answer after } i \text{ iterations minus solution}}
\\ \textcolor{#7d6cc4}{\kappa} &\quad \textcolor{#7d6cc4}{\textbf{spread}\text{: largest over smallest eigenvalue}}
\\ \textcolor{#7d6cc4}{i} &\quad \textcolor{#7d6cc4}{\textbf{iteration count}\text{: number of products with } M}
\end{aligned}
```

The norm $`\lVert e \rVert_M`$ is the energy norm, $`\sqrt{e^T M e}`$.
A spread 4 times smaller halves the iterations for the same error. Stage 4 uses that.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k "cg or start_at"
```

**Observe.** Experiment E2: start value zero, stop at a relative residual of `1e-6`, no preconditioner.

| System | Unknowns | Spread of $`M`$ | CG iterations |
|---|---:|---:|---:|
| Random problem, 30 steps, 6 states | 186 | 336 | 85 |
| Car, 25 steps, 6 states | 156 | 752 | 126 |
| Arm, 63 steps, 14 states, from the GPU | 896 | `2.0e7` | 3,470 |

Plain CG is not good enough. The arm system needs 4 times more iterations than it has unknowns.
In exact arithmetic CG ends after at most one iteration for each unknown.
Rounding breaks that rule when the spread is large.

Our loop and `scipy.sparse.linalg.cg` need the same number of iterations, within one (test `test_cg_equals_scipy_cg_and_direct_solve`).

**Teach back.**

| Question | Answer |
|---|---|
| Which two operations does one iteration need? | Products with $`M`$ and $`P`$, and two sums over all numbers. |
| Why can each knot compute its part of the product alone? | The product of block row $`k`$ reads only the blocks $`k-1`$, $`k`$ and $`k+1`$. |
| What must the knots share in each iteration? | The two sums. Upstream waits for the full grid at each sum (`pcg.cuh:232`, `:306`). |
| What does the factorization have that CG lacks? | A fixed amount of work. The work of CG depends on the matrix and on the start value. |

**Gap check.**

| Gap | Fact |
|---|---|
| Exact end | The rule "at most one iteration for each unknown" holds in exact arithmetic only. |
| Solve time | The time of CG changes from solve to solve. The paper names this as future work (section VI). |
| Symmetric positive definite | CG needs it for $`M`$ and for $`P`$. A wrong sign or an asymmetric block breaks the loop. |

## 9. Stage 4: the preconditioner

CG is slow when the eigenvalues of the matrix lie far apart.
A preconditioner $`P`$ is a matrix that is cheap to apply and close to $`M^{-1}`$.
CG then works on $`P M`$, which is close to the identity.
On a GPU, $`P`$ has one more duty. Its product must have the same chain form as the product with $`M`$.

**Analogy (ours).** A map with a wrong scale in one direction shows a round hill as a long ridge.
A walker on the ridge zigzags. Stretch the map back and the hill is round again.
Then straight downhill is the right direction.

**Equations.** Write $`M = D + O`$ (Bu and Plancher, section IV; paper, equation 8).

```math
\textcolor{#c05192}{P_{\text{Jacobi}}} = \textcolor{#7d6cc4}{D}^{-1}, \qquad \textcolor{#c05192}{P_{\text{stair}}} = \textcolor{#7d6cc4}{D}^{-1} - \textcolor{#7d6cc4}{D}^{-1}\, \textcolor{#7d6cc4}{O}\, \textcolor{#7d6cc4}{D}^{-1}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{P_{\text{Jacobi}}} &\quad \textcolor{#c05192}{\textbf{block Jacobi}\text{: each diagonal block inverted alone}}
\\ \textcolor{#7d6cc4}{D} &\quad \textcolor{#7d6cc4}{\textbf{diagonal part}\text{: the blocks } Q_0^{-1} \text{ and } \theta_k}
\\ \textcolor{#c05192}{P_{\text{stair}}} &\quad \textcolor{#c05192}{\textbf{symmetric stair}\text{: adds the neighbor blocks}}
\\ \textcolor{#7d6cc4}{O} &\quad \textcolor{#7d6cc4}{\textbf{neighbor part}\text{: the blocks } \phi_k \text{ and } \phi_k^T}
\end{aligned}
```

Block $`(k+1, k)`$ of the stair preconditioner is $`-\theta_k^{-1} \phi_k\, \theta_{k-1}^{-1}`$.
It needs the inverse diagonal blocks of two neighbors. So upstream needs one exchange between the knots (`linsys_setup.cuh:617`).
The stair preconditioner is again a chain of blocks. Its product costs the same as the product with $`M`$.

Why does it help? Let $`\mu`$ be an eigenvalue of $`D^{-1/2} O D^{-1/2}`$. It measures how strongly neighbor knots couple.
The identity below follows from $`P_{\text{stair}} M = I - (D^{-1} O)^2`$. We derived it and the test confirms it.

```math
\text{eigenvalues of } \textcolor{#c05192}{P_{\text{Jacobi}}} M: \; 1 + \textcolor{#7d6cc4}{\mu}, \qquad \text{eigenvalues of } \textcolor{#c05192}{P_{\text{stair}}} M: \; 1 - \textcolor{#7d6cc4}{\mu}^2
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{P_{\text{Jacobi}}} &\quad \textcolor{#c05192}{\textbf{block Jacobi}\text{: eigenvalues between 0 and 2}}
\\ \textcolor{#7d6cc4}{\mu} &\quad \textcolor{#7d6cc4}{\textbf{coupling}\text{: between -1 and 1, in pairs } \pm\mu}
\\ \textcolor{#c05192}{P_{\text{stair}}} &\quad \textcolor{#c05192}{\textbf{symmetric stair}\text{: eigenvalues between 0 and 1}}
\end{aligned}
```

The values $`\mu`$ come in pairs $`+\mu`$ and $`-\mu`$, because each block couples only to its neighbors.
Block Jacobi maps a pair to two eigenvalues, $`1 + \mu`$ and $`1 - \mu`$. The stair form maps both to one value.
The spread falls by the factor $`(1 + \mu_{\max})^2`$, which is close to 4.
Bu and Plancher prove that the eigenvalues lie in the range from 0 to 1 (theorem 4.3).

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k "preconditioner or stair or spectrum"
```

**Observe.** Experiment E2: start value zero, stop at a relative residual of `1e-6`.

| System | $`\mu_{\max}`$ | Spread: none | Jacobi | stair | Iterations: none | Jacobi | stair |
|---|---:|---:|---:|---:|---:|---:|---:|
| Random, 186 unknowns | 0.957 | 336 | 45.4 | 11.9 | 85 | 42 | 22 |
| Car, 156 unknowns | 0.995 | 752 | 387 | 97.1 | 126 | 71 | 36 |
| Arm, 896 unknowns | 1.000 | `2.0e7` | `1.0e5` | `2.5e4` | 3,470 | 692 | 346 |

The spread of Jacobi divided by the spread of stair is 3.83, 3.99 and 4.00.
The value $`(1 + \mu_{\max})^2`$ is 3.83, 3.98 and 4.00. The identity holds.
The stair preconditioner needs 52 %, 51 % and 50 % of the Jacobi iterations.
Bu and Plancher report 51 to 68 % fewer iterations than Jacobi for their three problems (section V).
Their best case is better than ours, and their problems and tolerance differ from ours.

![Eigenvalues of P M for the car and for the arm](figures/02_spectrum.png)

![Residual of each CG iteration](figures/03_convergence.png)

A finer time step makes the system harder. A longer horizon at the same step does not, after a point.
Experiment E3, car problem, stair preconditioner:

| Change | Steps 10 | 25 | 50 | 100 | 150 or 200 |
|---|---:|---:|---:|---:|---:|
| Longer horizon, step 0.2 s | 22 | 36 | 47 | 61 | 61 (150 steps) |
| Finer step, horizon 5 s | 17 | 36 | 66 | 130 | 260 (200 steps) |

![CG iterations against the number of steps](figures/04_horizon.png)

**Teach back.**

| Question | Answer |
|---|---|
| Why not use $`M^{-1}`$ itself as $`P`$? | It needs the full solve. With it, CG ends in one iteration (test `test_exact_preconditioner_needs_one_iteration_and_eta_is_the_energy_error`). |
| What does the stair form cost more than Jacobi? | Two more block products for each knot and iteration, and one exchange at the build. |
| Why does the stair form halve the iterations? | The spread falls by 4, and CG needs about the square root of the spread. |
| When does the number of iterations grow with N? | When the time step gets finer. Then the coupling $`\mu_{\max}`$ moves to 1. |

**Gap check.**

| Gap | Fact |
|---|---|
| Upstream detail | Upstream adds $`\rho`$ to the position half of each $`\theta`$ before the inverse (`linsys_setup.cuh:529`). With that, our blocks equal the GPU blocks to `8.7e-7`. |
| Iteration count is not time | The stair product is more work. On a GPU both products run in parallel, so the count decides. |
| Limit of 4 | No preconditioner of this family gets below a quarter of the Jacobi spread. |

Drag the numbers in [`interactive_math/robotics/20_pcg_mpc.py`](../../interactive_math/robotics/20_pcg_mpc.py): the horizon, the time step and the tolerance, with the spread κ and the iterations of the three preconditioners.

## 10. Stage 5: the way back and the line search

The multipliers are not the plan. One small formula for each knot gives the step.
The step is right for the linear model only. The true model is nonlinear.
So the solver tries several lengths of the step and keeps the best one.

**Analogy (ours).** A map says: go 100 m north to the peak.
The map is right near you only. So you look at 100 m, 50 m, 25 m and so on.
You go to the point that is the highest in the terrain. Eight friends can check the eight points at the same time.

**Equations.** The way back, knot by knot (paper, equation 5; `include/common/dz.cuh:5`).

```math
\textcolor{#3078db}{\delta x_k} = -\textcolor{#c05192}{Q_k^{-1}} \left( q_k - \textcolor{#3078db}{\lambda_k} + A_k^T \textcolor{#3078db}{\lambda_{k+1}} \right), \qquad \textcolor{#3078db}{\delta u_k} = -\textcolor{#c05192}{R_k^{-1}} \left( r_k + B_k^T \textcolor{#3078db}{\lambda_{k+1}} \right)
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\delta x_k} &\quad \textcolor{#3078db}{\textbf{state change}\text{: of knot } k}
\\ \textcolor{#c05192}{Q_k^{-1}} &\quad \textcolor{#c05192}{\textbf{inverse state cost}\text{: already known from stage 2}}
\\ \textcolor{#3078db}{\lambda_k} &\quad \textcolor{#3078db}{\textbf{multiplier}\text{: of this knot}}
\\ \textcolor{#3078db}{\lambda_{k+1}} &\quad \textcolor{#3078db}{\textbf{multiplier}\text{: of the next knot}}
\\ \textcolor{#3078db}{\delta u_k} &\quad \textcolor{#3078db}{\textbf{input change}\text{: of step } k}
\\ \textcolor{#c05192}{R_k^{-1}} &\quad \textcolor{#c05192}{\textbf{inverse input cost}\text{: already known from stage 2}}
\end{aligned}
```

The line search scores each trial with a merit function (paper, section IV-C; `include/common/merit.cuh:23`).

```math
\text{merit}(\textcolor{#c05192}{\alpha}) = \textcolor{#168874}{J}\!\left( z + \textcolor{#c05192}{\alpha}\, \textcolor{#3078db}{\delta z} \right) + \textcolor{#c05192}{\mu} \sum_k \left| \textcolor{#bd601c}{c_k}\!\left( z + \textcolor{#c05192}{\alpha}\, \textcolor{#3078db}{\delta z} \right) \right|
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{\alpha} &\quad \textcolor{#c05192}{\textbf{step size}\text{: 1, 1/2, 1/4, ... 1/128}}
\\ \textcolor{#168874}{J} &\quad \textcolor{#168874}{\textbf{cost}\text{: of the trial plan}}
\\ \textcolor{#3078db}{\delta z} &\quad \textcolor{#3078db}{\textbf{step}\text{: from the way back}}
\\ \textcolor{#c05192}{\mu} &\quad \textcolor{#c05192}{\textbf{defect price}\text{: 10 in upstream}}
\\ \textcolor{#bd601c}{c_k} &\quad \textcolor{#bd601c}{\textbf{defect}\text{: of the true model at knot } k}
\end{aligned}
```

Upstream runs the eight trials on eight streams and then waits one time (`include/common/sqp.cuh:185`, `:287`).
No trial is better: upstream raises $`\rho`$ by the factor 1.2 and keeps the guess (`sqp.cuh:312`).
A trial is better: upstream takes it and lowers $`\rho`$ (`sqp.cuh:318`).

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k "schur_path or line_search or fixture_our_step"
```

**Observe.**

| Quantity | Value | Source |
|---|---:|---|
| Step of Schur path and CG against the dense KKT step, all three preconditioners | below `1e-8` | test `test_schur_path_equals_kkt_solution` |
| Our step against the step that the GPU wrote, arm task | `4.8e-5` relative | test `test_fixture_our_step_equals_the_gpu_step` |
| Step size that the GPU took in the saved solve | 1/32 | `figures/gpu_mpc_results.json`, E4 |
| Share of full steps in the car lap, 1 solver step for each cycle | 92 % | E6 |

**Teach back.**

| Question | Answer |
|---|---|
| Why is the way back parallel? | The formula of knot $`k`$ reads only $`\lambda_k`$ and $`\lambda_{k+1}`$. |
| Why does the merit hold the defect and not only the cost? | A plan that breaks the model can have any low cost. The price $`\mu`$ blocks that. |
| Why eight trials at the same time? | The eight trials do not depend on each other. On the GPU they cost the time of one. |
| What does the solver do when all trials fail? | It raises $`\rho`$. A larger $`\rho`$ gives a shorter and safer step. |

**Gap check.**

| Gap | Fact |
|---|---|
| Paper and code | The paper lists nine step sizes down to 1/256 (section IV-C). The code uses eight, down to 1/128 (`sqp.cuh:106`). |
| Our loop | Our car code has no $`\rho`$. When all trials fail, it keeps the guess. That happens in 10 of 532 solver steps (E6). |
| Sign | Upstream stores the step with the opposite sign and uses negative step sizes (`sqp.cuh:318`). |

## 11. Stage 6: the car of the iterative MPC lesson

The lesson [`fundamentals/iterative_mpc`](../iterative_mpc/README.md) gives its problem to a QP solver.
This stage takes the same car, the same cost and the same linear models.
It solves them with stages 2 to 5 in place of the QP solver.
Two things differ, and both are on purpose.

**The limits are not in this solve.**
The Schur method needs equations. A limit is not an equation.
So this stage has no speed limit, no input limit, no rate limit and no lane.
The loop cuts the first input to the actuator limits before the car gets it.
The plan does not know that cut.

MPCGPU itself treats limits in two ways.
The paper has no limits in its solver and names them as future work (section VI).
The present upstream code can add barrier terms to the cost (`include/common/settings.cuh:133` to `:139`).
The pick-and-place builds set these three weights to 0 (`tools/build.py`, function `icra_flags`).
Upstream says that the task does not enforce joint limits (`third_party/MPCGPU/README.md`, line 61).

**The state is larger.**
The cost of the car has a term for the change of the input, $`u_k - u_{k-1}`$.
That term couples two knots. Then $`G`$ is not block diagonal, and stage 2 fails.
The repair: the last input becomes part of the state, and the change of the input becomes the new input.

**Analogy (ours).** A driver who must turn the wheel slowly cares about where the wheel is now.
So "where the wheel is" belongs to the description of the car, next to position and speed.
What the driver decides is only how far to turn it in this step.

**Equations.** The larger state and its model.

```math
\textcolor{#3078db}{s_k} = \begin{bmatrix} x_k \\ u_{k-1} \end{bmatrix}, \qquad \textcolor{#3078db}{v_k} = u_k - u_{k-1}, \qquad \textcolor{#3078db}{s_{k+1}} = \begin{bmatrix} \textcolor{#7d6cc4}{A_k} & \textcolor{#7d6cc4}{B_k} \\ 0 & I \end{bmatrix} \textcolor{#3078db}{s_k} + \begin{bmatrix} \textcolor{#7d6cc4}{B_k} \\ I \end{bmatrix} \textcolor{#3078db}{v_k}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{s_k} &\quad \textcolor{#3078db}{\textbf{larger state}\text{: car state and last input}}
\\ \textcolor{#3078db}{v_k} &\quad \textcolor{#3078db}{\textbf{new input}\text{: the change of the input}}
\\ \textcolor{#7d6cc4}{A_k} &\quad \textcolor{#7d6cc4}{\textbf{state matrix}\text{: of the car, from the last lesson}}
\\ \textcolor{#7d6cc4}{B_k} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: of the car, from the last lesson}}
\end{aligned}
```

The larger state has 6 numbers: x, y, speed, heading, last acceleration, last steering angle.
The cost is again one block for each knot.
The QP of the last lesson has no factor 1/2 in its cost. So each of our cost blocks is 2 times a weight.
The problem fixes the start state. So the cost block of knot 0 changes the multipliers and never the step.
We give knot 0 the cost of a normal knot. Then the shifted multipliers of the last cycle are a good start value.

**Do.**

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k "car or warm_start or first_knot"
```

**Observe.** Experiment E5: one cycle, start 0.3 m beside the path, guess from the reference.

| Quantity | Value |
|---|---:|
| Largest state difference to the QP of the last lesson, limits set wide | `9.8e-11` m |
| Largest input difference | `1.4e-10` |
| Cost of both plans | 122.239 |
| Largest steering angle of the plan | 0.859 rad (limit of the car: 0.38 rad) |
| Largest steering rate of the plan | 4.29 rad/s (limit of the car: 0.52 rad/s) |
| Largest acceleration of the plan | 0.769 m/s^2 (limit of the car: 1.0 m/s^2) |

Without limits the two methods give the same plan to 10 digits.
The reference solver is Clarabel through CVXPY, with limits that are too wide to act.
With the real limits the plans differ: this plan asks for 2.3 times the steering angle that the car has.

Experiment E6: one lap of the track at 1.0 m/s. CG stops at a relative residual of `1e-6`.

| Quantity | 1 solver step for each cycle | 3 solver steps for each cycle | Last lesson, QP with limits |
|---|---:|---:|---:|
| Reached the goal | yes | yes | yes |
| Lap time | 35.8 s | 35.8 s | 35.6 s |
| RMS cross-track error | 0.0835 m | 0.0815 m | 0.0798 m |
| Largest cross-track error | 0.382 m | 0.381 m | 0.379 m |
| Linear systems | 179 | 532 | 178 QPs |
| Cycles where the first input was over a limit | 1.7 % | 1.7 % | 0 % (limits in the plan) |

The column of the last lesson comes from `fundamentals/iterative_mpc/figures/iterative_mpc_results.json`, key `E8_frames`, world frame.
The lap is easy for the car, so the missing limits cost little here: 3 cuts in 179 cycles.
A harder track or an obstacle needs the limits in the plan. This method does not have them.

Mean CG iterations for one linear system of the lap, for each preconditioner and each start value:

| Linear system | Start | None | Jacobi | Stair |
|---|---|---:|---:|---:|
| First of a cycle, after the shift of the plan | cold | 120.1 | 66.9 | 34.0 |
| First of a cycle, after the shift of the plan | warm | 108.5 | 60.5 | 31.3 |
| Second and third of a cycle | cold | 120.0 | 66.9 | 34.0 |
| Second and third of a cycle | warm | 48.2 | 30.6 | 15.6 |

The warm start helps much inside a cycle and little after a shift.
Inside a cycle the guess moves little, so the old multipliers are almost right: the start residual is 0.06 %.
After a shift the start residual is 15 %. CG must still win 5 of the 6 digits.
MPCGPU runs several solver steps for each cycle and stops CG early. Both choices favor the warm start.

**Teach back.**

| Question | Answer |
|---|---|
| Why does the last input join the state? | The rate cost couples two knots. With the larger state each cost block belongs to one knot. |
| Why does the cost block of knot 0 not change the step? | The problem fixes the start state. The solver has its change before the solve. Test `test_first_knot_weight_changes_the_multipliers_and_not_the_step`. |
| Why is a cut of the first input not a limit in the plan? | The plan after the first step still assumes the large input. So the plan and the car differ. |
| When does the warm start save most? | When the guess moves little between two solves, and when CG stops early. |

**Gap check.**

| Gap | Fact |
|---|---|
| No limits | No speed limit, input limit, rate limit, lane or obstacle. The lesson before has all of them. |
| No regularization | The car cost is positive definite at each knot. So this code needs no $`\rho`$. |
| Tight tolerance | We stop CG at `1e-6` so that the step equals the QP step. MPCGPU stops much earlier (stage 7). |
| Kinematic car only | The lap uses the bicycle model as the plant. The MuJoCo car of the last lesson did not run here. |

## 12. Stage 7: the GPU

Stages 1 to 6 show what MPCGPU computes. This stage shows how the GPU code does it, and what one real solve looks like.

**Analogy (ours).** A kitchen with 64 cooks at one long table.
Each cook has a small board of his own and reads the plates of the two neighbors.
A bell rings when all cooks must look up at the same time. Fewer bells mean a faster kitchen.

**How upstream maps the method to the GPU** (paper, section IV-B, algorithm 2).

| Method part | GPU form | Upstream |
|---|---|---|
| One knot | One CUDA block. Its threads do the small matrix products. | `GBD-PCG/include/pcg.cuh:79` |
| Blocks of $`M`$ and $`P`$ for one knot | Copied one time into the shared memory of the block | `pcg.cuh:130` |
| Vector blocks of the two neighbors | Read from device memory before each product | `GBD-PCG/include/utils.cuh:11` |
| The two sums of an iteration | Each block writes its part. All blocks wait. Each block adds the parts. | `pcg.cuh:232`, `:306` |
| The full CG loop | One kernel launch for all iterations, as a cooperative launch | `include/pcg/sqp.cuh:58` |
| One solver step | Three groups of kernels in a queue and one wait of the CPU | `include/common/sqp.cuh:174` to `:202`, `:287` |
| Repeat of the queue | A CUDA graph replays the three groups | `sqp.cuh:205` to `:219` |

The paper states the same: three kernels in a queue and one synchronization (section IV).

**The stop rule.** Upstream does not test the residual. It tests $`\eta`$ (`pcg.cuh:318`).

```math
\textcolor{#bd601c}{\eta} = \textcolor{#bd601c}{r}^T \textcolor{#c05192}{P}\, \textcolor{#bd601c}{r} \;<\; \textcolor{#7d6cc4}{\epsilon_{\text{abs}}} + \textcolor{#7d6cc4}{\epsilon_{\text{rel}}}\, \textcolor{#bd601c}{\eta_0}
```

```math
% legend
\begin{aligned}
\textcolor{#bd601c}{\eta} &\quad \textcolor{#bd601c}{\textbf{tested number}\text{: residual, weighted by } P}
\\ \textcolor{#bd601c}{r} &\quad \textcolor{#bd601c}{\textbf{residual}\text{: } b - M\lambda}
\\ \textcolor{#c05192}{P} &\quad \textcolor{#c05192}{\textbf{preconditioner}\text{: close to the inverse of } M}
\\ \textcolor{#7d6cc4}{\epsilon_{\text{abs}}} &\quad \textcolor{#7d6cc4}{\textbf{absolute tolerance}\text{: 5e-5 for 64 knots}}
\\ \textcolor{#7d6cc4}{\epsilon_{\text{rel}}} &\quad \textcolor{#7d6cc4}{\textbf{relative tolerance}\text{: 0 in the task builds}}
\\ \textcolor{#bd601c}{\eta_0} &\quad \textcolor{#bd601c}{\textbf{first value}\text{: } \eta \text{ before the loop}}
\end{aligned}
```

With $`P = M^{-1}`$, $`\eta`$ equals $`e^T M e`$: the squared error in the energy norm.
So $`\eta`$ is close to the error that CG makes small, and it costs no extra product.
It is not the residual. A small $`\eta`$ can go with a large residual when the spread is large.

**Do.** The fixture tests repeat one GPU solve on the CPU:

```bash
pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc -k fixture
```

**Observe.** Experiment E4: linear solve number 3,000 of the pick-and-place task with 64 knots.
The fixture holds the matrix, the preconditioner, the start value and the result of the GPU.
Our CG runs with the GPU matrices, the GPU start value and the GPU stop rule.

| Quantity | Start value of the GPU | GPU result | Our CG, 64 bit | Our CG, 32 bit |
|---|---:|---:|---:|---:|
| CG iterations | none | not saved | 13 | 13 |
| Relative residual | 0.513 | 0.186 | 0.186 | 0.187 |
| Relative error in the energy norm | 0.047 | 0.023 | 0.023 | 0.023 |
| Relative difference to the GPU multipliers | none | 0 | `4.6e-5` | `1.6e-4` |

Our loop reaches the result of the GPU to 4 digits. So our loop and the GPU loop are the same algorithm.
The solve is rough on purpose: the residual is still 19 %, the error 2.3 %.
The line search then judges the step on the true model, so a rough step does no harm.
From a zero start the same rule needs 168 iterations. The limit for 64 knots is 167.
So the warm start is not an extra here. Without it this solve does not finish.

![eta, residual and error of each CG iteration for the real system](figures/05_stop_rule.png)

A solve to a residual of `1e-6` needs 344 iterations with the stair preconditioner in 64 bit.
In 32 bit the residual stays above `1.7e-3` for 400 iterations: rounding sets a floor.

**Teach back.**

| Question | Answer |
|---|---|
| Why does each CUDA block copy its matrix blocks into shared memory? | The loop reads them in each iteration. Shared memory is faster than device memory. |
| What must cross between CUDA blocks in each iteration? | The vector blocks of the neighbors and the parts of the two sums. |
| Why is one kernel launch for the whole loop important? | Each launch and each wait of the CPU costs time. One solve has tens of iterations. |
| Why can the solver stop CG at a residual of 19 %? | The step is only a direction. The line search checks it on the true model. |

**Gap check.**

| Gap | Fact |
|---|---|
| One saved solve | Experiment E4 is one solve of 101,145. Other solves need 0 to 167 iterations (section 14). |
| Iteration count of the GPU | The dump holds the result and not the count. Our loop needs 13 with the same rule. |
| Residual test | Upstream has an optional true-residual test (`PCG_TRUE_EXIT_CHECK_PERIOD`, `pcg.cuh:200`). The task builds do not use it. |
| Hardware | Cooperative launch needs all CUDA blocks on the GPU at the same time. Upstream checks that (`pcg.cuh:48`). |

## 13. How to use MPCGPU

We ran each command of this section. The Slurm script [`slurms/mpcgpu_demo.sh`](../../slurms/mpcgpu_demo.sh) holds them in one file.
Run each command in `third_party/MPCGPU` unless the text says another folder.

### 13.1 Build

1. Get the nested submodules. Run this command in the root folder of the repository.

   ```bash
   git -C third_party/MPCGPU submodule update --init --recursive
   ```

2. Make a Python environment for the build tool. It needs Python 3.11 or newer.

   ```bash
   source tools/env.sh
   pixi exec uv venv --python 3.12 "$IMV_DATA/mpcgpu/venv"
   pixi exec uv pip install --python "$IMV_DATA/mpcgpu/venv/bin/python" -r third_party/MPCGPU/requirements-dev.txt
   ```

3. Build QDLDL, the CPU baseline. Run this and the next commands in `third_party/MPCGPU`.

   ```bash
   cmake -S qdldl -B qdldl/build -DQDLDL_FLOAT=true -DQDLDL_LONG=false
   cmake --build qdldl/build --parallel 1
   ```

4. Build one program. The build tool prints the path of the program.

   ```bash
   PY="$IMV_DATA/mpcgpu/venv/bin/python"
   "$PY" tools/build.py pcg --knots 64 --profile correctness --arch sm_80 --nvcc "$(command -v nvcc)"
   ```

| Argument | Values | Meaning |
|---|---|---|
| Target | `pcg`, `qdldl` | The figure-eight tracking demo with one of the two linear solvers |
| Target | `icra-pcg`, `icra-qdldl` | The pick-and-place task of the paper |
| `--knots` | 32, 64, 128, 256, 512 | The horizon. It is a compile-time constant. |
| `--profile` | `correctness`, `timing` | Without timers, or with the timers of the solver |
| `--arch` | `sm_70`, `sm_80`, ... | `sm_` and the compute capability of your GPU without the dot |
| `--extra` | compiler flags | Any setting of `include/common/settings.cuh` |

The script reads the compute capability from `nvidia-smi --query-gpu=compute_cap`.
One build needs about 50 seconds and one compiler process. Upstream asks for one compiler at a time.
The build writes only into `build/`, `tmp/` and `qdldl/build/`. Git ignores all three in the clone.

### 13.2 Run

The figure-eight demo. Arguments: the reference prefix, then the output prefix.

```bash
export LD_LIBRARY_PATH="$PWD/qdldl/build/out:$LD_LIBRARY_PATH"
EXE=$("$PY" tools/build.py pcg --knots 64 --profile correctness --arch sm_80 --nvcc "$(command -v nvcc)")
mkdir -p tmp/results
"$EXE" examples/trajfiles/0_0 tmp/results/fig8
```

The pick-and-place task. Arguments: `--out`, `--trials`, `--reference`, `--tol`.

```bash
EXE=$("$PY" tools/build.py icra-pcg --knots 64 --profile correctness --arch sm_80 --nvcc "$(command -v nvcc)")
"$EXE" --out tmp/icra/pcg-N64 --trials 2
"$PY" tools/icra_report.py tmp/icra/pcg-N64
```

### 13.3 Read the output

The demo prints four lines. This is the output of job 26171347:

```text
config: KNOT_POINTS=64 TIMESTEP=0.01 SIMULATION_PERIOD=2000 CONST_UPDATE_FREQ=1 exit_tol=5e-05
STATE_HASH 1b639b4b98f4387e
RESULT offsets=1202 mean=0.028809 max=0.064192 final=0.009248
trace: 0.0006 0.0074 0.0048 0.0101 ...
```

| Field | Meaning |
|---|---|
| `SIMULATION_PERIOD` | Control period in microseconds: 2,000 is 500 Hz |
| `exit_tol` | The absolute tolerance on $`\eta`$ |
| `STATE_HASH` | A hash of the final state. The same hash means the same run, bit for bit. |
| `offsets` | Rows of the reference that the run tracked |
| `mean`, `max`, `final` | Distance between the end effector and its target, in meters |
| `trace` | The same distance at 21 points of the run |

The V100 and the A100 gave the same hash for this demo. The saved matrices of section 13.7 are also the same, byte for byte.

The pick-and-place program writes `summary.json` into the `--out` folder.

| Key | Meaning |
|---|---|
| `l2_error_m` | Mean, largest and final tracking error |
| `sqp.mean_iters` | Solver steps for each control cycle |
| `sqp.rho_exits` | Cycles that ended because $`\rho`$ reached its upper limit |
| `linsys.solves` | Number of linear systems |
| `linsys.mean_pcg_iters`, `max_pcg_iters` | CG iterations for each linear system |
| `linsys.pcg_max_iter_exits` | Linear systems that hit the iteration limit |
| `timing_us.linsys`, `timing_us.sqp` | Time of one linear solve and of one cycle, timing builds only |
| `deterministic` | True when all trials gave the same hash |

A timing build stops each cycle on the wall clock. So its trials can differ, and the program returns status 3.
That status is not a failure of the solver.

### 13.4 Change the reference

A reference is two files with one prefix (`docs/api.md`, line 12).

| File | Columns | Content |
|---|---|---|
| `PREFIX_traj.csv` | 21 | Joint reference: 7 angles, 7 speeds, 7 torques |
| `PREFIX_eepos.traj` | 6 | End-effector target: x, y, z and three zeros |

Give another prefix as the first argument. We ran the demo with `examples/trajfiles/0_1` on the V100:

```bash
"$EXE" examples/trajfiles/0_1 tmp/results/ref01
```

```text
STATE_HASH 7f751d68659e95e8
RESULT offsets=2402 mean=0.022604 max=0.039536 final=0.019340
```

The build target `ee-from-joints` computes the second file from the first (`examples/icra/README.md`, line 17). We did not run it.

### 13.5 Change the solver settings

| Setting | Where | Default of the task builds |
|---|---|---|
| Horizon | `--knots` of the build tool | 64 |
| CG tolerance | `--tol` of the task program | `2.5e-6` (32 knots), `5e-5` (64), `1e-4` (larger) |
| CG iteration limit | `--extra="-DPCG_MAX_ITER=100"` | 173, 167, 167, 118, 67 for 32 to 512 knots |
| Solver steps for each cycle | `--extra="-DSQP_MAX_ITER=10"` | 20 |
| Time for one cycle | `--extra="-DSQP_MAX_TIME_US=1000"` | 2,000 microseconds |
| Regularization | `-DRHO_INIT`, `-DRHO_MAX`, `-DRHO_FACTOR` | `1e-3`, 10, 1.2 |
| Cost weights | `-DEE_COST`, `-DQD_COST`, `-DU_COST` | 1, `1e-4`, `1e-3` for 64 knots |
| Barrier weights for limits | `-DQ_LIM_COST`, `-DVEL_LIM_COST`, `-DCTRL_LIM_COST` | 0, 0, 0 |
| Save one linear system | `--extra="-DDUMP_KKT -DDUMP_KKT_AT_SOLVE=3000"` and `MPCGPU_DUMP_DIR` | off |

The sources are `examples/icra_pick_place.cu` line 34, `include/common/settings.cuh` and `tools/build.py`.
We ran the task with a larger CG tolerance on the V100, 64 knots, correctness build:

```bash
"$EXE" --tol 1e-4 --out tmp/icra/pcg-N64-tol1e-4
```

| CG tolerance | Mean error | Largest error | Mean CG iterations | Linear systems | Cycles that ended on $`\rho`$ |
|---|---:|---:|---:|---:|---:|
| `5e-5` (default) | 0.0639 m | 0.277 m | 6.61 | 101,145 | 476 |
| `1e-4` | 0.0677 m | 0.254 m | 6.37 | 99,145 | 764 |

A looser tolerance saves few iterations here and gives more cycles that end on $`\rho`$.

### 13.6 Change the robot

Upstream ships one robot, the Kuka iiwa14. The build compiles the robot into the program.
The file `include/dynamics/iiwa/grid.cuh` holds its dynamics. The tool GRiD writes that file from `tools/iiwa14.urdf`.
`make regen` runs the generator (`tools/regen_grid.py`). Upstream says: do not edit the generated file by hand (`docs/development.md`, line 27).
Upstream names new robots as out of scope for this repository and points to its successor GATO (`README.md`, line 22).
We did not build MPCGPU for a second robot.
To learn the method on another system, use the NumPy code.
The function `car_problem` in [`car.py`](car.py) shows each block that a new system must give.

### 13.7 Save one linear system and compare it with NumPy

```bash
DUMP=tmp/dump/N64
mkdir -p "$DUMP"
EXE=$("$PY" tools/build.py icra-pcg --knots 64 --profile correctness --arch sm_80 --nvcc "$(command -v nvcc)" \
      --extra="-DDUMP_KKT -DDUMP_KKT_AT_SOLVE=3000" --output "$PWD/build/correctness/dump-icra-pcg-14x64-float.exe")
MPCGPU_DUMP_DIR="$DUMP" "$EXE" --out "$DUMP/run" > "$DUMP/run.log"
```

Then run this command in the root folder of the repository. It writes the fixture of this lesson:

```bash
pixi run --frozen -e pora python -m fundamentals.gpu_mpc.fixture third_party/MPCGPU/tmp/dump/N64 --gpu "NVIDIA A100-PCIE-40GB" --job 26171347
```

## 14. Measured results

### 14.1 Our NumPy code

Source: [`figures/gpu_mpc_results.json`](figures/gpu_mpc_results.json), written by [`experiments.py`](experiments.py) on host `node-2076`.
The iteration counts and errors repeat exactly. The times depend on the machine.

| Experiment | Result |
|---|---|
| E1 | The Schur path and the dense KKT solve give the same step: difference `1.6e-15`. |
| E2 | Iterations none / Jacobi / stair: car 126 / 71 / 36, arm 3,470 / 692 / 346. |
| E2 | The spread of Jacobi over the spread of stair equals $`(1 + \mu_{\max})^2`$: 3.83, 3.99, 4.00. |
| E3 | Finer time step: the stair iterations grow from 17 to 260 for 10 to 200 steps. |
| E4 | Our CG repeats one GPU solve: 13 iterations, difference `4.6e-5`. |
| E5 | The car step equals the QP step without limits: difference `1e-10`. |
| E6 | The car drives the lap: error 0.0835 m. Warm start inside a cycle: 34.0 becomes 15.6 iterations. |

Time of the NumPy code (E7). These times show the cost of teaching code. They are not a result of MPCGPU.

| Operation | Car, 156 unknowns | Arm, 896 unknowns |
|---|---:|---:|
| Build the Schur system | 0.33 ms | 0.42 ms |
| Build the stair preconditioner | 0.12 ms | 1.1 ms |
| CG | 2.2 ms for 36 iterations | 1.6 ms for 13 iterations |
| One CG iteration | 60 microseconds | 126 microseconds |
| Dense direct solve for comparison | 3.3 ms (KKT) | 21 ms (Schur) |

### 14.2 The upstream programs on the GPU

Source: [`figures/mpcgpu_upstream_results.json`](figures/mpcgpu_upstream_results.json), written by [`upstream_results.py`](upstream_results.py).
Run: Slurm job 26171347 of `slurms/mpcgpu_demo.sh`, host `node-907f`, NVIDIA A100-PCIE-40GB, AMD EPYC 75F3, CUDA 12.8.
Other jobs share the node. Upstream asks for a quiet machine for timing. So read the times as a range.

Figure-eight demo, 64 knots, correctness builds (step 3 of the script):

| Linear solver | Rows tracked | Mean error | Largest error | Final error | State hash |
|---|---:|---:|---:|---:|---|
| PCG on the GPU | 1,202 | 0.0288 m | 0.0642 m | 0.0092 m | `1b639b4b98f4387e` |
| QDLDL on the CPU | 1,202 | 0.0294 m | 0.0649 m | 0.0109 m | `1edefb5a47bcafb8` |

The upstream test `test_tracking` asks for a mean from 0.02 to 0.05 m and a largest error below 0.08 m.

Pick-and-place task, correctness builds, 2 trials each (step 4). All pairs of trials gave the same hash.

| Knots | Solver | Mean error | Largest error | Solver steps for each cycle | Linear systems | Mean CG iterations | Systems at the iteration limit | Upstream check |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 32 | PCG | 0.0453 m | 0.126 m | 19.7 | 102,428 | 6.46 | 92 (limit 173) | failed: `goals_visited` |
| 32 | QDLDL | 0.0330 m | 0.238 m | 20.0 | not counted | none | none | passed |
| 64 | PCG | 0.0639 m | 0.277 m | 19.4 | 101,145 | 6.61 | 198 (limit 167) | passed |
| 64 | QDLDL | 0.0551 m | 0.325 m | 20.0 | not counted | none | none | passed |
| 128 | PCG | 0.0106 m | 0.055 m | 17.0 | 88,445 | 6.31 | 467 (limit 167) | passed |
| 128 | QDLDL | 0.0178 m | 0.145 m | 20.0 | not counted | none | none | passed |
| 256 | PCG | 0.0112 m | 0.055 m | 16.9 | 88,181 | 6.92 | 1,797 (limit 118) | passed |
| 256 | QDLDL | 0.0177 m | 0.149 m | 20.0 | not counted | none | none | passed |
| 512 | PCG | did not run | | | | | | |
| 512 | QDLDL | 0.0176 m | 0.149 m | 20.0 | not counted | none | none | passed |

Two rows need a note.
With 32 knots the PCG run misses the first goal by 0.2 mm.
Its closest approach is 0.0502 m, and the check asks for 0.05 m.
With 512 knots the PCG program stops at the first launch on the A100.
Its message is `GPUassert: too many blocks in cooperative launch include/pcg/linsys_setup.cuh 674`.
A cooperative launch needs all 512 CUDA blocks on the GPU at the same time. The A100 does not have room for them.

Timing builds, 3 trials each (step 4). Time of one linear solve in microseconds.

| Knots | PCG mean | PCG median | PCG 10 % to 90 % | QDLDL mean | QDLDL median | Ratio of the means | Ratio of the medians | Paper, figure 4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 96.5 | 25.4 | 18.0 to 227.8 | 146.0 | 144.8 | 1.5 | 5.7 | 1.0 |
| 64 | 80.7 | 25.0 | 17.6 to 217.2 | 273.2 | 271.6 | 3.4 | 10.9 | 1.5 |
| 128 | 74.3 | 20.9 | 17.9 to 135.9 | 526.5 | 526.8 | 7.1 | 25.2 | 1.9 |
| 256 | 88.5 | 21.8 | 18.6 to 149.5 | 1,029.9 | 1,029.7 | 11.6 | 47.3 | 3.6 |
| 512 | did not run | | | 2,042.9 | 2,042.1 | none | none | 3.3 |

The last column is the average speedup of the paper, as upstream lists it in `tools/icra_tables.py`.
The time of QDLDL doubles with the horizon. The time of PCG stays near 21 to 25 microseconds at the median.
The mean of PCG is 3 to 4 times its median. A few solves run to the iteration limit and cost more than 1 millisecond.

What one control cycle of 2 ms holds, from the same timing runs:

| Knots | Solver steps in one cycle: PCG | QDLDL | Mean error: PCG | QDLDL | Mean CG iterations |
|---:|---:|---:|---:|---:|---:|
| 32 | 6.10 | 5.00 | 0.0407 m | 0.0331 m | 9.76 |
| 64 | 6.33 | 3.33 | 0.0619 m | 0.0560 m | 7.28 |
| 128 | 5.80 | 2.00 | 0.0105 m | 0.0180 m | 6.22 |
| 256 | 4.96 | 1.00 | 0.0109 m | 0.0179 m | 6.54 |
| 512 | did not run | 0 | none | 0.9158 m | none |

With 512 knots one QDLDL solve needs 2,043 microseconds. That is more than the cycle.
No solver step ends in time, and the arm loses its reference: mean error 0.92 m.
This is the case that the paper wants to solve. We could not run the PCG side of it on our GPU.

Numbers that need each single solve (raw files `trial_*_linsys_times.result` and `trial_*_pcg_iters.result`):

| Knots | PCG solves 10 times faster than the fastest QDLDL solve | PCG solves slower than the slowest QDLDL solve | PCG solves with 0 iterations | Time for each CG iteration | Fixed time of a PCG solve |
|---:|---:|---:|---:|---:|---:|
| 32 | 0 % | 1.2 % | 33 % | 8.1 microseconds | 17.5 microseconds |
| 64 | 64 % | 2.0 % | 43 % | 8.7 microseconds | 17.3 microseconds |
| 128 | 82 % | 0.5 % | 53 % | 9.0 microseconds | 18.1 microseconds |
| 256 | 87 % | 0.0 % | 54 % | 10.7 microseconds | 18.7 microseconds |

The last two columns are a line fit of the solve time against the iteration count.
A third to a half of all solves need 0 iterations: the warm start is already below the tolerance.
One CG iteration costs about 9 microseconds for 32 to 128 knots. So the GPU does hide the horizon length.

### 14.3 Side by side

The two columns answer different questions. Do not divide one by the other.

| Quantity | Our NumPy code on a CPU | Upstream on the A100 |
|---|---|---|
| System | Arm task, 64 knots, 896 unknowns, one saved solve | Arm task, 64 knots, all solves of 3 trials |
| Number type | 64 bit | 32 bit |
| CG iterations for the saved solve | 13 | not saved |
| Mean CG iterations of a run | none | 7.28 in the timing run, 6.61 in the correctness run |
| Time of one CG solve | 1.6 ms (13 iterations) | 25 microseconds median, 81 mean |
| Time of one CG iteration | 126 microseconds | 8.7 microseconds, plus 17 fixed |
| Time of the direct solve | 21 ms, dense, NumPy | 272 microseconds, sparse, QDLDL on the CPU |
| What the number shows | The algorithm is right. | The algorithm is fast on a GPU. |

![Time of one linear solve and speedup, upstream programs on the A100](figures/07_upstream_gpu.png)

## 15. Paper claims and what we measured

The paper used an RTX 4090 and an i9-12900K with the code of 2023 (section V-A).
We used an A100 and an EPYC 75F3 on a shared node with the code of commit `3a55f78`.
Upstream documents that the present code needs fewer CG iterations than the code of the paper (`docs/speedup-attribution.md`).

| Claim of the paper | Where | Paper | We measured | Result |
|---|---|---|---|---|
| PCG is faster than QDLDL on average | Abstract, figure 4 | 1.0, 1.5, 1.9, 3.6, 3.3 times for 32 to 512 knots | 1.5, 3.4, 7.1, 11.6 times for 32 to 256 knots | Holds, and by more. See the two notes below. |
| A majority of PCG solves is 10 times faster | Section V-B, 128 knots | 65 % of solves, against the fastest QDLDL solve | 82 % with 128 knots, 64 % with 64 knots, 0 % with 32 knots | Holds from 64 knots |
| QDLDL time with 128 knots | Section V-B | 280 to 305 microseconds | 517 to 534 microseconds (1 % to 99 %) | Our CPU is 1.8 times slower |
| The slowest PCG solve is 2.5 times slower than the slowest QDLDL solve | Section V-B, 128 knots | 2.5 times | 1.1 times | Holds |
| 10 % of PCG solves are 2 times slower than QDLDL | Section V-B, 128 knots | 10 % | 1.1 % above 2 times the QDLDL median | Holds |
| 8 solver steps in a cycle of 2 ms with 128 knots | Section V-C | 8 | 5.8 with PCG | Not reached on our hardware |
| At least 4 solver steps in 2 ms with 128 knots, for each linear solver | Section V-C | 4 or more | 5.8 with PCG, 2.0 with QDLDL | Holds for PCG only |
| 512 knots at 1 kHz | Abstract, section V-C | yes | PCG with 512 knots did not start on the A100 | Not tested |
| Three kernels in a queue, one synchronization | Section IV | stated | `sqp.cuh:174` to `:202` and one wait at `:287` | Confirmed in the code |
| Symmetric stair preconditioner | Section IV-A, equation 8 | stated | Our blocks equal the GPU blocks to `8.7e-7` | Confirmed by test |
| Warm start of the multipliers | Section IV | stated | 13 iterations warm, 168 cold, for one saved solve | Confirmed by test |
| Step sizes of the line search | Section IV-C | 9 values, down to 1/256 | The code has 8 values, down to 1/128 (`sqp.cuh:106`) | Paper and code differ |
| Limits | Section VI | future work | The code has optional barrier costs; the task sets them to 0 | Confirmed in the code |

Two notes on the first row.
Our CPU is slower than the CPU of the paper. With the QDLDL time of the paper, about 290 microseconds, the ratio for 128 knots is 3.9 and not 7.1.
The code is also not the code of the paper. Upstream measured 2.0, 3.8, 7.2, 11.5 and 21.0 times on an RTX 5090 with this code (`docs/icra-replication.md`).
Our ratios for 64 to 256 knots are within 12 % of those values.

## 16. API/Interface

| Call | Purpose |
|---|---|
| `lq.LqProblem(Q, R, q, r, A, B, c)` | The numbers of one horizon problem |
| `lq.solve_kkt_dense(problem)` | Dense reference: returns the step and the multipliers |
| `lq.random_problem(steps, n, m, seed)` | A random problem with positive definite costs |
| `schur.schur_system(problem, rho=0.0, inverses=None)` | Returns the chain matrix, the right side and the inverse cost blocks |
| `schur.BlockTridiagonal(diagonal, lower)` | Chain matrix with `matvec`, `strips`, `dense`, `astype` |
| `schur.recover_step(problem, system, lam)` | The step from the multipliers |
| `pcg.block_jacobi(matrix)`, `pcg.symmetric_stair(matrix)` | The two preconditioners |
| `pcg.pcg(matrix, rhs, preconditioner, x0, abs_tol, rel_tol, max_iter, stop)` | CG. `stop="eta"` is the rule of upstream, `stop="residual"` the rule of textbooks. |
| `pcg.preconditioned_spectrum(matrix, preconditioner)` | Eigenvalues of $`P M`$, for small systems |
| `car.car_problem(x0, ref, x_guess, u_guess, u_last, config, wheelbase)` | The car problem with the larger state |
| `car.PcgMpc(vehicle, config, preconditioner, rel_tol, sqp_iterations)` | The controller. `solve(x0, ref)` returns a `CarPlan`. |
| `car.run_lap(mpc, track, start, target_speed, count=False)` | One lap with the bicycle model |
| `fixture.load()` | The saved GPU system: problem, GPU matrices, start value, GPU result |
| `upstream_results.collect(run_dir, host)` | The numbers of one run of the Slurm script |

Variables of [`slurms/mpcgpu_demo.sh`](../../slurms/mpcgpu_demo.sh):

| Variable | Default | Meaning |
|---|---|---|
| `NVCC` | `nvcc` on `PATH`, then `$CUDA_HOME/bin/nvcc` | The CUDA compiler |
| `MPCGPU_VENV` | `$IMV_DATA/mpcgpu/venv` | The Python environment of the build tool |
| `KNOTS` | `"32 64 128 256 512"` | Horizons of the pick-and-place runs |
| `TIMING` | 1 | 0 skips the timing builds |
| `TRIALS` | 3 | Repeats of each timing run |
| `GATES` | 1 | 0 skips the upstream GPU tests |
| `OUT` | `$IMV_DATA/mpcgpu/runs/JOB` | Output folder |

## 17. Verification

| Check | Command | Result |
|---|---|---|
| Tests of this lesson | `pixi run --frozen -e pora python -m pytest -q fundamentals/gpu_mpc` | 35 passed, 1 skipped without a GPU; 36 passed with `MPCGPU_EXE` on a Tesla V100 |
| Upstream tests without GPU | `python -m pytest test/test_host.py -q`, step 2 of the Slurm script | 21 passed (job 26171347) |
| Upstream tests on the GPU | `tools/run_gates.sh`, step 6 of the Slurm script | 54 passed, 1 failed (job 26171347). The failed test imports `pinocchio`. The import fails: `liburdfdom_sensor.so.4.0` is not on the node. |
| Text rules | `python3 ~/.agents/skills/writing-ste100/scripts/ste_lint.py fundamentals/gpu_mpc/README.md` | exit status 0 |
| Formula cards | `python3 tools/formula_check.py check fundamentals/gpu_mpc/README.md` | 0 errors |
| No private names | `pixi run --frozen -e pora python tools/public_export.py check fundamentals/gpu_mpc slurms/mpcgpu_demo.sh` | 0 findings |

What each group of tests compares:

| Tests | Our code | Second computation |
|---|---|---|
| Stage 1 | Dense KKT solve | Null-space method with `scipy.linalg.null_space` |
| Stage 2 | Block formulas of $`M`$ and $`b`$ | Dense product $`C G^{-1} C^T`$ |
| Stage 3 | `pcg` | `scipy.sparse.linalg.cg` and `numpy.linalg.solve` |
| Stage 4 | Stair blocks, spectrum | Dense definition, dense eigenvalues |
| Stage 5 | Schur path with CG | Dense KKT solve |
| Stage 6 | Car step | Clarabel through CVXPY on the QP of the last lesson |
| Stage 7 | Schur blocks, preconditioner, CG result, step | The files that the upstream program wrote on the GPU |

### What did not run, and what the tests do not cover

| Item | State |
|---|---|
| A second robot in MPCGPU | Did not run. Upstream ships the iiwa14 only. |
| PCG with 512 knots | Did not run. The A100 refuses the cooperative launch of 512 CUDA blocks (section 14.2). |
| One upstream GPU test | `test_independent_model_oracle` failed at the import of `pinocchio`. A system library is not on the node. |
| The hardware of the paper | Did not run. We have no RTX 4090. Our times are from an A100 on a shared node. |
| The 100 trials of the paper | Did not run. We ran 2 trials for correctness and 3 for timing. |
| The GPU test of this lesson | Skips without the variable `MPCGPU_EXE`. With it, the test passed on a Tesla V100. |
| Limits in the car plan | Not part of the method. The lap cuts the first input only. |
| The MuJoCo car of the last lesson | Did not run with this controller. |
| `make regen`, `ee-from-joints` | Did not run. |

## 18. What is from the paper, from upstream and from us

| Item | Source |
|---|---|
| KKT system, Schur complement, block formulas, PCG loop | The paper, sections III and IV, equations 4 to 8, algorithm 1 |
| Symmetric stair preconditioner and its range of eigenvalues | Bu and Plancher, section IV, theorem 4.3 |
| Bound on the CG error | Nocedal and Wright, Numerical Optimization, 2006, chapter 5 |
| GPU layout, stop rule, regularization, line search values | Upstream code, with file and line in each place |
| Numbers of sections 13 and 14.2 | Upstream programs that we built and ran |
| All Python files of this lesson | Ours, written from the equations |
| The identities $`1 + \mu`$ and $`1 - \mu^2`$ | Our derivation, confirmed by test |
| The larger state for the rate cost, the free cost block of knot 0 | Ours |
| The car, its cost and its path | [`fundamentals/iterative_mpc`](../iterative_mpc/README.md) |
| All analogies | Ours |
