# ch03-linear-mpc

Solved notebook: `pora_solutions/ch03/exercises/linear_mpc.ipynb` (Problem 4 of chapter 3, one block).
Sources: the notebook text, the raw chapter `third_party/_web/pora/closed-loop-control.md`, the digest `third_party/_digests/pora/closed-loop-control.md`.

## The idea

Model predictive control (MPC) is "plan a few steps, do one step, plan again".
At each time step the controller measures the state. It then solves a small optimization problem for the next $`N`$ steps.
The problem holds a cost (how bad is a plan?) and rules (the model, the state limits, the input limit).
The controller applies only the first input of the plan. It discards the other inputs and solves again at the next step.
The plan stops after $`N`$ steps, so the terminal cost $`\boldsymbol{x}_N^{\top} Q_f \boldsymbol{x}_N`$ must stand for all the cost after the horizon.
The notebook shows that the solution of the discrete-time algebraic Riccati equation (DARE) is the correct terminal cost matrix.

```mermaid
flowchart LR
    M["Measure the state x_t"] --> S["solve_mpc: plan N steps<br/>cost + rules, Eq. 3.55"]
    S --> F["Apply only the first input u_0<br/>Eq. 3.53"]
    F --> P["System: x_(t+1) = A x_t + B u_0<br/>Eq. 3.54"]
    P --> M
    S -.-> D["Discard u_1 ... u_(N-1)"]
```

The system is a double integrator with a time step of 1: position $`x_1`$, velocity $`x_2`$, acceleration $`u`$.
MPC uses this model to predict the states of each plan.

```math
\boldsymbol{x}_{k+1} = \textcolor{#7d6cc4}{A}\textcolor{#3078db}{\boldsymbol{x}_k} + \textcolor{#7d6cc4}{B}\textcolor{#3078db}{\boldsymbol{u}_k}, \qquad \textcolor{#7d6cc4}{A} = \begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}, \qquad \textcolor{#7d6cc4}{B} = \begin{bmatrix} 0 \\ 1 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{\boldsymbol{x}_k} &\quad \textcolor{#3078db}{\textbf{state}\text{: position and velocity at step }k}
\\ \textcolor{#3078db}{\boldsymbol{u}_k} &\quad \textcolor{#3078db}{\textbf{input}\text{: acceleration at step }k}
\\ \textcolor{#7d6cc4}{A} &\quad \textcolor{#7d6cc4}{\textbf{system matrix}\text{: keeps the velocity, adds it to the position}}
\\ \textcolor{#7d6cc4}{B} &\quad \textcolor{#7d6cc4}{\textbf{input matrix}\text{: adds the input to the velocity}}
\end{aligned}
```

| Symbol | Value in the notebook | Meaning |
|---|---|---|
| $`A`$, $`B`$ | In the formula above | The model $`\boldsymbol{x}_{k+1} = A\boldsymbol{x}_k + B\boldsymbol{u}_k`$ |
| $`Q`$, $`R`$ | $`I`$, $`10`$ | State cost and input cost. An input is 10 times as expensive as a state error. |
| $`N`$, $`T`$ | 3, 20 | Horizon of one plan, number of closed-loop steps |
| $`\boldsymbol{x}_l`$, $`\boldsymbol{x}_u`$ | $`(-6, -5)`$, $`(1, 5)`$ | State limits. The limit $`x_1 \le 1`$ is a wall on the right. |
| $`r_u`$ | 1 | Input limit $`\lvert u \rvert \le 1`$ |
| $`\boldsymbol{x}_0`$ | $`(-5.5, 3)`$ | Start: far left, with a speed of 3 toward the wall |

## Blocks

### Block 0: `solve_mpc`

| Item | Content |
|---|---|
| What the exercise asks | Build `cost` and `constraints` for CVXPY: quadratic stage and terminal cost, dynamics, state limits, input limit, initial condition, terminal constraint. |
| Approach | Translate Equation 3.55 line by line. Start `cost` with the terminal cost. Start `constraints` with $`\boldsymbol{x}_0 = \boldsymbol{x}_t`$. Loop over $`k = 0, \ldots, N-1`$ for the stage cost, the dynamics and the input limit. Loop over $`k = 0, \ldots, N`$ for the state limits. Add the terminal constraint only if $`r_N`$ is finite. |
| Key formula | Section 3.4.2, Equation 3.55 with the cost of Equation 3.57: $`\min\; \boldsymbol{x}_N^{\top} Q_f \boldsymbol{x}_N + \sum_{k=0}^{N-1} \left(\boldsymbol{x}_k^{\top} Q \boldsymbol{x}_k + \boldsymbol{u}_k^{\top} R \boldsymbol{u}_k\right)`$ subject to $`\boldsymbol{x}_{k+1} = A\boldsymbol{x}_k + B\boldsymbol{u}_k`$, $`\boldsymbol{x}_k \in \mathcal{X}`$, $`\boldsymbol{u}_k \in \mathcal{U}`$, $`\boldsymbol{x}_N \in \mathcal{X}_f`$, $`\boldsymbol{x}_0 = \boldsymbol{x}_t`$. |
| Common mistake 1 | You forget the initial condition $`\boldsymbol{x}_0 = \boldsymbol{x}_t`$. The solver then chooses its own start state, and the plan ignores the measurement. |
| Common mistake 2 | You loop the state limits only to $`N-1`$, or you leave out the terminal cost. The last state $`\boldsymbol{x}_N`$ is then free or free of cost. |
| Common mistake 3 | You write the dynamics as an assignment, for example `x[k+1] = A @ x[k] + ...`. CVXPY needs a constraint with `==` in the list. |
| Common mistake 4 | You write the input limit as `u_cvx[k] <= r_u` only. The lower limit $`-r_u`$ is then missing, and the solver can brake harder than $`-r_u`$. |
| Common mistake 5 | You use `x.T @ Q @ x`. CVXPY cannot prove that this is convex and raises `DCPError`. Use `cvx.quad_form(x, Q)`, as the hint says. |

The block writes this problem for CVXPY: Equation 3.55 with the cost of Equation 3.57.
The solver returns the cheapest plan that obeys all rules.

```math
\begin{aligned}
\min\; & \boldsymbol{x}_N^{\top} \textcolor{#c05192}{Q_f} \boldsymbol{x}_N + \sum_{k=0}^{\textcolor{#7d6cc4}{N}-1} \left(\boldsymbol{x}_k^{\top} \textcolor{#c05192}{Q} \boldsymbol{x}_k + \boldsymbol{u}_k^{\top} \textcolor{#c05192}{R} \boldsymbol{u}_k\right)
\\ \text{subject to}\; & \boldsymbol{x}_{k+1} = A\boldsymbol{x}_k + B\boldsymbol{u}_k, \quad \boldsymbol{x}_k \in \mathcal{X}, \quad \boldsymbol{u}_k \in \mathcal{U}, \quad \boldsymbol{x}_N \in \textcolor{#7d6cc4}{\mathcal{X}_f}, \quad \boldsymbol{x}_0 = \textcolor{#168874}{\boldsymbol{x}_t}
\end{aligned}
```

```math
% legend
\begin{aligned}
\textcolor{#c05192}{Q_f} &\quad \textcolor{#c05192}{\textbf{terminal cost matrix}\text{: weights the last state, stands for later cost}}
\\ \textcolor{#7d6cc4}{N} &\quad \textcolor{#7d6cc4}{\textbf{horizon}\text{: steps that one plan looks ahead}}
\\ \textcolor{#c05192}{Q} &\quad \textcolor{#c05192}{\textbf{state cost}\text{: price of a state error}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input cost}\text{: price of input effort}}
\\ \textcolor{#7d6cc4}{\mathcal{X}_f} &\quad \textcolor{#7d6cc4}{\textbf{terminal set}\text{: where the last planned state must lie}}
\\ \textcolor{#168874}{\boldsymbol{x}_t} &\quad \textcolor{#168874}{\textbf{measured state}\text{: the plan starts here}}
\end{aligned}
```

Drag the numbers in [`interactive_math/robotics/16_mpc.py`](../../interactive_math/robotics/16_mpc.py).

How the six items of the notebook map to the code:

| Item in notebook cell 2 | Line in the block | Equation |
|---|---|---|
| 1. Quadratic running cost and terminal cost | `cvx.quad_form(x_cvx[N], Q_f)` and, in the loop, `cvx.quad_form(x_cvx[k], Q) + cvx.quad_form(u_cvx[k], R)` | 3.56, 3.57 |
| 2. Dynamics, $`k = 0, \ldots, N-1`$ | `x_cvx[k + 1] == A @ x_cvx[k] + B @ u_cvx[k]` | 3.50 |
| 3. State limits, $`k = 0, \ldots, N`$ | `x_cvx[k] <= x_upper`, `x_cvx[k] >= x_lower` | 3.51 |
| 4. Input limit, $`k = 0, \ldots, N-1`$ | `cvx.norm_inf(u_cvx[k]) <= r_u` | 3.51 |
| 5. Initial condition | `x_cvx[0] == x0` | 3.55, last line |
| 6. Terminal constraint | `cvx.norm_inf(x_cvx[N]) <= r_N`, only for a finite `r_N` | 3.55, set $`\mathcal{X}_f`$ |

Two details of the code:

- The state limits use one constraint for each row `x_cvx[k]`. The single line `x_cvx <= x_upper` gives the same result.
  CVXPY 1.9.3 then prints a warning about its canonicalization backend, because the line broadcasts a vector over a matrix.
- The block skips the terminal constraint when `r_N` is `np.inf`. A rule that removes no plan does not belong in the list.
  A version that always adds the constraint also works here. CVXPY 1.9.3 with OSQP accepts the infinite bound and prints the same costs.
- CVXPY selects the OSQP solver for this problem. The check script records this fact.

### Answers to the questions of the notebook

The notebook has no cell for the answers. Compare your own answers with these.

**Exercise 4.2: why does each plan differ from the closed-loop trajectory?**

The model is exact and there is no noise, so a disturbance is not the cause. The short horizon is the cause.
Each plan sees only 3 steps. The terminal cost $`Q_f = Q`$ values the state $`\boldsymbol{x}_N`$ like one more stage, not like the whole future.
At the next step the horizon moves one step forward. The solver sees a new step, and the old plan is no longer the best one.

| Step | Plan made at $`t = 0`$ | Closed loop |
|---|---|---|
| Inputs $`u_0, u_1, u_2`$ | $`-0.975,\ -0.551,\ -0.134`$ | $`-0.975,\ -1.000,\ -0.663`$ |
| State at step 2 | $`(-0.475,\ 1.475)`$ | $`(-0.475,\ 1.025)`$ |
| State at step 3 | $`(1.000,\ 1.341)`$ | $`(0.551,\ 0.363)`$ |

The first plan ends at $`(1.000, 1.341)`$: on the wall, with a speed of 1.341 toward it.
From this state the next position is $`1 + 1.341 = 2.341`$ for every input. The plan ends in a dead end.
The plan does not see this, because the plan stops at step 3. This is the short-sighted behavior of Section 3.4.2 ("Implementation challenges").
The second solve sees one more step and brakes with the full input $`u_1 = -1`$, not with the planned $`-0.551`$.
The largest distance between a planned state and the reached state is 0.978.

**Exercise 4.3: what changes with the DARE terminal cost, and why is the cost lower?**

The plans and the closed loop now agree. The largest distance is $`2 \cdot 10^{-5}`$, which is the solver tolerance.
The DARE solution $`P`$ (Equation 3.22) gives the exact optimal cost of the infinite-horizon LQR problem from a state: $`\boldsymbol{x}^{\top} P \boldsymbol{x}`$.
With $`Q_f = P`$, the cost of a plan is "3 stage costs + the exact cost of all later steps".
This equals the cost of the infinite-horizon problem, if no limit is active after step 3.
Here the input is at its limit only at steps 0 and 1, so the condition holds.
Each plan is then the start of the one optimal infinite plan, and the next solve only continues it.
The cost is lower (79.29 against 80.07) because the controller now solves the real problem of the exercise.
With $`Q_f = Q`$ the controller undervalues the future. It brakes less at step 0 ($`-0.975`$ against $`-1`$) and comes closer to the wall (0.983 against 0.819).
One plan with $`N = 60`$ confirms it. Its first 20 steps cost 79.288, the same as the closed loop with $`N = 3`$ and $`Q_f = P`$.

For this system, the DARE (Equation 3.22) has the solution $`P`$ below.
Equation 3.23 turns $`P`$ into the LQR gain $`K`$.

```math
\textcolor{#3078db}{P} = \begin{bmatrix} 3.815 & 4.869 \\ 4.869 & 13.704 \end{bmatrix}, \qquad \textcolor{#c05192}{K} = (\textcolor{#c05192}{R} + B^{\top} \textcolor{#3078db}{P} B)^{-1} B^{\top} \textcolor{#3078db}{P} A = \begin{bmatrix} 0.205 & 0.784 \end{bmatrix}
```

```math
% legend
\begin{aligned}
\textcolor{#3078db}{P} &\quad \textcolor{#3078db}{\textbf{DARE solution}\text{: }\boldsymbol{x}^{\top} P \boldsymbol{x}\text{ is the optimal cost from }\boldsymbol{x}}
\\ \textcolor{#c05192}{K} &\quad \textcolor{#c05192}{\textbf{LQR gain}\text{: optimal input }\boldsymbol{u} = -K\boldsymbol{x}\text{ without limits}}
\\ \textcolor{#c05192}{R} &\quad \textcolor{#c05192}{\textbf{input cost}\text{: price of input effort}}
\end{aligned}
```

With $`P`$ from `scipy.linalg.solve_discrete_are`, Equation 3.23 gives $`K_2 = 0.78352`$, which rounds to 0.784.

Drag the numbers in [`interactive_math/robotics/15_lqr.py`](../../interactive_math/robotics/15_lqr.py).

Limit of this result: $`\boldsymbol{x}^{\top} P \boldsymbol{x}`$ is the cost-to-go without limits.
If a limit is active after step $`N`$, $`P`$ is too optimistic. The plans then differ from the closed loop again.

**Exercise 4.4: how does the cost change with the horizon** when $`\boldsymbol{x}_N = 0`$?

| Horizon $`N`$ | First problem | Closed-loop cost, `solve_mpc` | Closed-loop cost, SLSQP reference |
|---|---|---|---|
| 3 (notebook value) | infeasible | inf | inf |
| 4 | infeasible | inf | inf |
| 5 | feasible | 79.5686 | 79.5690 |
| 6 | feasible | 79.3336 | 79.3342 |
| 7 | feasible | 79.2929 | 79.2937 |
| 8 | feasible | 79.2880 | 79.2892 |
| 10 | feasible | 79.2884 | 79.2889 |
| 12 | feasible | 79.2884 | 79.2889 |
| No terminal constraint, $`N = 3`$, $`Q_f = P`$ | feasible | 79.2883 | 79.2889 |

1. With $`N = 3`$ the notebook prints `Failed to find initial feasible solution` and `Cost = inf`. This is the correct result, not an error.
   The position after 3 steps is $`x_{3,1} = 3.5 + 2u_0 + u_1 \ge 3.5 - 3 = 0.5`$. The origin is out of reach.
2. The same calculation for $`N = 4`$ gives $`x_{4,1} = 6.5 + 3u_0 + 2u_1 + u_2 \ge 0.5`$. The shortest feasible horizon is $`N = 5`$.
3. From $`N = 5`$ on, the cost falls when the horizon grows. From $`N = 7`$ on it prints as 79.29, the cost without terminal constraint.
4. The cost is never below that value in this sweep. That value is the optimum of the long problem ($`N = 60`$).
5. Reason: the optimal LQR motion reaches the origin only in the limit. A short deadline forces more input, and $`R = 10`$ makes input expensive.

The higher cost buys a guarantee. A plan that ends at the origin can continue with $`u = 0`$ and stay there.
The next problem therefore has a feasible solution. This is persistent feasibility (Section 3.4.2).
The sweep confirms it: for each $`N`$ from 5 to 12, all 20 problems of the closed loop are feasible.

## Verification

Check script: `pora_solutions/_notes/_review/ch03-linear-mpc/check_linear_mpc.py`. It executes the code cells of the solved notebook.
It compares them with references that do not use CVXPY: Riccati formulas, `scipy.optimize.minimize` (SLSQP) and `scipy.optimize.linprog`.
Run it from the repository root:

```bash
# Run from the repository root.
.pixi/envs/pora/bin/python pora_solutions/_notes/_review/ch03-linear-mpc/check_linear_mpc.py
```

Result: `31 of 31 checks pass`.

| Check | Expected | Got | Pass |
|---|---|---|---|
| Notebook runs with `run-one` | `"ok": true`, 1 of 1 block filled | `"ok": true`, `"filled": 1` | Yes |
| Text outside the block equals upstream `third_party/pora-exercises` | identical | identical | Yes |
| Done when (TEACHING.md, A10): DARE cost is below the cost with $`Q_f = Q`$ | True | 79.2883 < 80.0718 | Yes |
| Closed-loop costs against the lesson table in `fundamentals/closed_loop/README.md` | 80.07 and 79.29 | 80.07 and 79.29 | Yes |
| $`Q_f = P`$, no active limit: every $`u_k = -K\boldsymbol{x}_k`$ (Eq. 3.23) | max error < 1e-5 | 1.3e-11 | Yes |
| $`Q_f = P`$, no active limit: optimal cost is $`\boldsymbol{x}_0^{\top} P \boldsymbol{x}_0`$ (Eq. 3.22) | 0.307241 | 0.307241 | Yes |
| $`Q_f = Q`$, no active limit: $`u_k = -K_k\boldsymbol{x}_k`$ from the Riccati recursion (Eq. 3.19, 3.20) | max error < 1e-5 | 1.3e-11 | Yes |
| $`Q_f = Q`$, no active limit: optimal cost is $`\boldsymbol{x}_0^{\top} P_0 \boldsymbol{x}_0`$ | 0.300277 | 0.300277 | Yes |
| Start $`(-5.5, 3)`$, $`N = 3`$, $`Q_f = Q`$: inputs against SLSQP | $`[-0.9747, -0.5506, -0.1341]`$ | $`[-0.9747, -0.5506, -0.1341]`$ | Yes |
| Same problem: optimal cost against SLSQP | 67.5110 | 67.5110 | Yes |
| Start $`(-5.5, 3)`$, $`N = 3`$, $`Q_f = P`$: inputs against SLSQP | $`[-1.0, -1.0, -0.6808]`$ | $`[-1.0, -1.0, -0.6808]`$ | Yes |
| Same problem: optimal cost against SLSQP | 79.2889 | 79.2882 | Yes |
| The plan obeys the dynamics and $`\boldsymbol{x}_0 = \boldsymbol{x}_t`$, $`Q_f = Q`$ and $`Q_f = P`$ | residual < 1e-6 | 2.0e-07 and 2.5e-08 | Yes |
| 4.2 closed-loop cost: notebook print, own loop, SLSQP closed loop | 80.07, 80.0719 | 80.07, 80.0718 | Yes |
| 4.3 closed-loop cost: notebook print, own loop, SLSQP closed loop | 79.29, 79.2889 | 79.29, 79.2883 | Yes |
| All 21 states and 20 inputs obey the limits, $`Q_f = Q`$ | overshoot < 1e-4 | 4.5e-05 (max $`x_1`$ 0.983, max $`\lvert u \rvert`$ 1.00004) | Yes |
| All 21 states and 20 inputs obey the limits, $`Q_f = P`$ | overshoot < 1e-4 | 4.7e-05 (max $`x_1`$ 0.819, max $`\lvert u \rvert`$ 1.00005) | Yes |
| All 20 problems are feasible, $`Q_f = Q`$ and $`Q_f = P`$ | 20 times `optimal` | 20 times `optimal` | Yes |
| 4.2: plan and closed loop differ for $`Q_f = Q`$ | distance above 0.1 | 0.978 | Yes |
| 4.3: plan and closed loop agree for $`Q_f = P`$ | distance < 1e-3 | 2.1e-05 | Yes |
| DARE closed loop against the first 20 steps of one $`N = 60`$ plan | 79.2884 | 79.2883 | Yes |
| Closed loop with $`Q_f = Q`$ is worse than that optimum | above 79.2884 | 80.0718 | Yes |
| 4.4: notebook print for $`N = 3`$ | `Failed to find initial feasible solution`, `Cost = inf` | the same two lines | Yes |
| 4.4: smallest reachable $`x_{3,1}`$ with $`\lvert u \rvert \le 1`$ | 0.5 (by hand), above 0 | 0.500 | Yes |
| 4.4: horizons 1 to 10 with a feasible first problem, against `linprog` | $`[5, 6, 7, 8, 9, 10]`$ | $`[5, 6, 7, 8, 9, 10]`$ | Yes |
| 4.4: closed-loop costs for $`N = 5, \ldots, 12`$ against the SLSQP closed loop | difference < 2e-3 | max difference 1.2e-03 | Yes |
| 4.4: cost does not rise with the horizon, SLSQP reference | no rise above 1e-6 | 79.5690, 79.3342, 79.2937, 79.2892, then 79.2889 | Yes |
| 4.4: cost does not rise with the horizon, `solve_mpc` | no rise above 2e-3 | 79.5686, 79.3336, 79.2929, 79.2880, 79.2881, 79.2884 | Yes |
| 4.4: cost with $`\boldsymbol{x}_N = 0`$ is never below the cost without it, SLSQP reference | at least 79.2889 | min 79.2889 | Yes |
| 4.4: a long horizon recovers the DARE cost | 79.29 | $`N = 12`$: 79.29 | Yes |

The first two rows come from the `run-one` command and from a cell-by-cell comparison with the upstream notebook.
The lesson row compares with numbers of our own lesson code, which solves the same problem with CVXPY. It is not an independent reference.
The table merges some lines of the script, so it has fewer rows than 31.

Accuracy of the solver. OSQP is an iterative solver, and CVXPY runs it with its default tolerances.
Two effects follow, and the tolerances of the checks state them openly:

| Effect | Size | Consequence |
|---|---|---|
| An input passes its limit. | $`\lvert u \rvert = 1.00005`$, overshoot $`4.7 \cdot 10^{-5}`$ | The limit check uses the tolerance 1e-4, not 1e-5. |
| A closed-loop cost is a little too low. | up to $`1.2 \cdot 10^{-3}`$ below the SLSQP reference | The cost checks use the tolerance 2e-3. The exact DARE cost is 79.2889, not 79.2883. |

The first version of the script used the tolerances 1e-5 and 1e-4 for these checks, and three checks failed.
The SLSQP closed loop shows that the differences are solver error and not an error in the block.
The printed costs 80.07 and 79.29 are correct to both decimals.

## What to look at in the output

Executed copy: `pora_solutions/_executed/ch03/exercises/linear_mpc.ipynb`.
Plots as PNG: `pora_solutions/_notes/_review/ch03-linear-mpc/plot_4_2_Qf_equals_Q.png` and `plot_4_3_DARE.png` (the check script writes them).

In each plot, the blue line is the closed loop. Each thin red line with stars is one plan. The dashed black lines are the limits.

| Output | What you must see | Why it shows success |
|---|---|---|
| Cell 5, print | `Q_f = Q: Cost = 80.07` | The loop ran all 20 steps with a feasible problem. |
| Cell 5, left plot | Red lines leave the blue line. The first one ends at $`(1.0, 1.34)`$ on the wall. | The plans are short-sighted. The closed loop does not follow them. |
| Cell 5, right plot | $`u`$ starts at $`-0.975`$, then $`-1.0`$, then rises to 0. It stays inside $`\pm 1`$. | The input limit holds. The controller brakes too little at step 0. |
| Cell 7, print | `DARE: Cost = 79.29` | The cost is lower than 80.07. This is the "Done when" criterion. |
| Cell 7, left plot | The red stars lie on the blue line. The blue line turns at $`x_1 = 0.82`$, away from the wall. | Plan and closed loop agree. The terminal cost stands for the whole future. |
| Cell 7, right plot | $`u`$ is $`-1.0`$ at steps 0 and 1, then $`-0.68`$, then rises to 0. | The controller brakes with the full input first. Only these two steps touch a limit. |
| Cell 9, print | `Failed to find initial feasible solution` and `Terminal constraint: Cost = inf`. No plot. | No plan reaches the origin in 3 steps. Change `N` to 5 or more in your own copy. |

Try in your own copy, cell 9: `N = 5` gives the cost 79.57, `N = 6` gives 79.33 and `N = 10` gives 79.29.

## Run time

| Run | Time |
|---|---|
| `tools/pora_check.py --work pora_solutions run-one ch03/exercises/linear_mpc.ipynb`, three runs | 5.8 s, 7.2 s and 13.2 s |
| Same command with the inline plot backend (see below), two runs | 31.3 s and 12.5 s |
| `check_linear_mpc.py`, two runs | 39 s and 53 s |

The notebook has no training. It uses the CPU only. Each closed loop solves 20 small quadratic programs.

The notebook times are the `seconds` value of the tool. The script times are wall-clock times. All times change with the load of the node.

The tool sets `MPLBACKEND=Agg` by default. The executed copy then has the printed costs but no plot.
This command keeps the plots in the executed copy. The last run of this unit used it, so the executed copy has both plots.

```bash
# Run from the repository root.
MPLBACKEND=module://matplotlib_inline.backend_inline .pixi/envs/pora/bin/python tools/pora_check.py --work pora_solutions run-one ch03/exercises/linear_mpc.ipynb --timeout 3000
```

## Link to the SO-101 pipeline

The SO-101 pipeline does not run MPC (digest `closed-loop-control.md`, table "Use in Our Project").
The link is the receding horizon (TEACHING.md, step A10). An ACT policy predicts a chunk of actions, executes a part and predicts again.
Judgment of the digest: treat the chunk length as the horizon $`N`$. A shorter executed part gives more feedback.
